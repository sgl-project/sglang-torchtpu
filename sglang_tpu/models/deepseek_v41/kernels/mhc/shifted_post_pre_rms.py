# SPDX-License-Identifier: Apache-2.0

"""V4.1 single-pass shifted mHC with BF16 RMS output and separate FP32 gates."""

import functools
import math
from collections.abc import Callable
from enum import StrEnum
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class PostPreTuning(NamedTuple):
    token_tile: int
    mix_group: int
    collapse_columns: int
    vmem_limit_bytes: int


class PostPreEpilogue(NamedTuple):
    """Work fused into the same call after the boundary's single token tile.

    ``start(in_refs, out_refs, scratch_refs)`` issues the epilogue's DMAs at
    kernel entry (``overlap``: after the tile's input copies, before the mix
    weight's); ``run(value_ref, in_refs, out_refs, scratch_refs)`` runs after
    the tile (``overlap``: before the gate projection), with ``value_ref`` the
    VMEM [T, D] bf16 value, RMS-normed when ``norm_weight`` is given. ``*_refs``
    follow ``inputs`` / ``out_shapes`` / ``scratch_shapes``; ``start`` touches
    only the epilogue's refs. Single tile only: T <= 128 (``_token_tile``).
    """

    inputs: tuple
    in_specs: tuple
    out_shapes: tuple
    out_specs: tuple
    scratch_shapes: tuple
    start: Callable[..., Any]
    run: Callable[..., Any]
    overlap: bool = False


class EngramPhase(NamedTuple):
    """The Engram gate of the layer this boundary feeds, applied to the updated
    residual R' before the collapse (SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM):

        gate[t, j] = sigmoid(ssqrt(<R'_j * weight_j, key_j> * rstd(R'_j)
                                   * rstd(key_j) / sqrt(D)))
        R''_j = bf16(R'_j + gate[t, j] * value)

    rstd over D per (token, stream); ssqrt the signed square root with
    magnitude clamped at ``clamp_value`` (-0.0 counts as negative). ``kv``
    [T, (M + 1) * D] BF16 holds the M keys then the value; ``weight`` [M, D]
    F32 is q_weight * k_weight; ``keep`` [T] F32 is 1 on rows that skip the
    gate (image tokens). Where R' is already the residual (no post in the
    program), the caller passes the identity post: post 0, comb I, any finite
    sublayer rows (exact).
    """

    kv: jax.Array
    weight: jax.Array
    keep: jax.Array
    eps: float
    clamp_value: float


class GateInputMode(StrEnum):
    """HBM DMA control or compiler-managed VMEM input windows."""

    HBM = "hbm"
    COMPILER = "compiler"


def pack_mix_weight(fn: jax.Array) -> jax.Array:
    """Pack FP32 [24,20480] as three BF16 components in [20480,128]."""
    assert fn.shape == (24, 20480) and fn.dtype == jnp.float32
    high = _truncate_bf16(fn)
    middle = _truncate_bf16(fn - high)
    low = fn - high - middle
    parts = jnp.concatenate([high, middle, low]).astype(jnp.bfloat16)
    return jnp.pad(parts.T, ((0, 0), (0, 128 - parts.shape[0])))


def _truncate_bf16(values: jax.Array) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(values, jnp.uint32) & jnp.uint32(4294901760)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def is_supported_shape(t: int, m: int, d: int) -> bool:
    return t > 0 and t % 16 == 0 and m == 4 and d == 5120


_RESIDUAL_ALIAS_LOGGED: set = set()


def _residual_alias(flat: jax.Array, rows_in: int, width: int) -> dict:
    """SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS: at decode shapes (rows_in, padded to
    16, at most VMEM_SEAM_MAX_ROWS), write the updated residual into the incoming
    residual's HBM buffer (input 1 -> output 0). Without it XLA can place the small
    output in VMEM and evict it with a separate copy right after the call. Each
    tile is read before its rows are written, so the update is the same bytes in
    place (bitwise). Larger (prefill) residuals never fit VMEM: left unaliased, so
    a caller that keeps the old residual pays no extra HBM copy there."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS.get():
        return {}
    used = -(-rows_in // 16) * 16 <= VMEM_SEAM_MAX_ROWS
    if (rows_in, used) not in _RESIDUAL_ALIAS_LOGGED:
        _RESIDUAL_ALIAS_LOGGED.add((rows_in, used))
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=mhc_residual_alias rows=%d used=%s", rows_in, used
        )
    if not used:
        return {}
    assert flat.shape == (rows_in, width)
    return {1: 0}


def _token_tile(t: int) -> int:
    """Tokens per pipelined tile: 32-token mix groups, else 16 (T % 32 != 0)."""
    for tile in (128, 96, 32, 80, 48, 16):
        if t % tile == 0:
            return tile
    raise ValueError(f"T={t} is not a multiple of 16")


def _engram_token_tile(t: int) -> int:
    """Token tile with the Engram phase. Up to 128 rows, one tile. Past that the
    kv tiles ((M + 1) * D BF16 per row) do not fit three-deep beside 128-row tiles
    in the 50 MiB limit, so the first of 64, 32, 48, 80 and 16 rows (in that
    order) that divides T."""
    if t <= 128:
        return t
    for tile in (64, 32, 48, 80, 16):
        if t % tile == 0:
            return tile
    raise ValueError(f"T={t} is not a multiple of 16")


def _engram_input_copies(xh, rh, kvh, x_slot, residual_slot, kv_slot, sems, rows):
    """A tile's input DMAs with the Engram phase: the sublayer output, the
    residual and the kv rows."""
    return (
        pltpu.make_async_copy(xh.at[rows, :], x_slot, sems.at[0]),
        pltpu.make_async_copy(rh.at[rows, :], residual_slot, sems.at[1]),
        pltpu.make_async_copy(kvh.at[rows, :], kv_slot, sems.at[2]),
    )


def _signed_sqrt(dot: jax.Array, clamp_value: float) -> jax.Array:
    """engram_host.signed_sqrt: the sign bit decides, so -0.0 is negative."""
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), clamp_value))
    negative = jax.lax.bitcast_convert_type(dot, jnp.int32) < 0
    return jnp.where(negative, -magnitude, magnitude)


def shifted_post_pre_rms(
    x: jax.Array,
    flat: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    *,
    rms_eps: float = 1e-20,
    hc_pre_eps: float = 1e-06,
    hc_sinkhorn_eps: float = 1e-06,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    gate_input_mode: GateInputMode = GateInputMode.HBM,
    constrain_activations_to_hbm: bool = True,
    unpinned_seam_inputs: bool = False,
    norm_weight: jax.Array | None = None,
    norm_eps: float = 1e-06,
    unpadded_gates: bool = False,
    early_prep: bool = False,
    epilogue: PostPreEpilogue | None = None,
    logical_rows: int | None = None,
    single_tile: bool = False,
    engram: EngramPhase | None = None,
) -> tuple[jax.Array, ...]:
    """Update residuals and collapse with incoming pre; predict gates separately.

    TPU7x: M=4, D=5120, positive local T divisible by 16 (by 32 uses 32-token
    mix groups; otherwise 16-token groups, e.g. T=240 in 80-token tiles).
    Activations are BF16; gates are FP32. Weight is packed BF16 [20480,128].
    Three-component mixing and BF16 residual/collapse rounding are retained;
    streamed square sums change the reference reduction order.

    Returns:
        (residual [T,M*D], next_post [T,M,1], next_comb [T,M,M],
        value [T,D], next_pre [T,M]). Value includes RMSNorm when
        norm_weight [D] is supplied. Other keyword arguments are JIT-static.
        ``unpadded_gates`` emits the gates T tokens wide instead of padded to a
        multiple of 128 (T <= 1024), so that between layers the [T,M] views
        are transposes of the next call's [M,T] gate inputs, not slices.
        ``early_prep`` builds tile 0's gate coefficients while the first
        activation tiles are still in flight instead of after they land.
        ``epilogue`` (single-tile T only) fuses more work after the tile; its
        outputs follow the five above.
        ``logical_rows`` (SGLANG_TPU_DSV41_MHC_SIX_ROWS): the activations and
        gates hold that many (even, not a multiple of 16) unpadded rows. The
        kernel DMAs them whole into VMEM staging and runs the same padded
        single tile on zero-filled rows, so residual, value and gates come back
        ``logical_rows`` tall without wrapper pads or slices. Epilogue outputs
        stay at the padded tile.
        ``unpinned_seam_inputs`` leaves ``x`` and the HBM-mode gates unconstrained,
        so XLA can hand over a producer's VMEM output instead of evicting it
        to HBM right before the call (an exposed copy at decode sizes).
        ``single_tile`` runs all rows as one token tile (no pipelining), past
        ``_token_tile``'s 128 rows, for an epilogue at wide decode buckets.
        ``engram`` (EngramPhase) gates R' with the next layer's Engram before
        the collapse, so the residual, value and gates are those of R''.
        Compiler-managed gate inputs only; no logical_rows or epilogue.
    """
    rows_in, d = x.shape
    logical = logical_rows is not None
    if logical:
        assert logical_rows == rows_in and rows_in % 2 == 0 and rows_in % 16
        t = -(-rows_in // 16) * 16
    else:
        t = rows_in
    # single_tile (SGLANG_TPU_DSV41_MHC_QA_WIDE_ROWS): the whole batch as one
    # token tile past _token_tile's 128, so an epilogue can follow it.
    if single_tile:
        token_tile = t
    elif engram is not None:
        token_tile = _engram_token_tile(t)
    else:
        token_tile = _token_tile(t)
    num_tiles = t // token_tile
    input_buffers = min(3, num_tiles)
    output_buffers = min(2, num_tiles)
    # Early stores shorten the drain for batches that fit in the input buffers.
    early_output = num_tiles <= input_buffers
    assert not logical or num_tiles == 1, "logical_rows needs a single tile"
    m = pre.shape[-1]
    width = m * d
    parts = 3
    info = pltpu.get_tpu_info()
    assert info.chip_version == pltpu.ChipVersion.TPU_7X, "Requires TPU7x"
    mixes = m * (m + 2)
    assert is_supported_shape(t, m, d)
    gate_tokens = (t + 127) // 128 * 128
    tuning = PostPreTuning(
        token_tile, 32 if token_tile % 32 == 0 else 16, 256, 50 * 1024 * 1024
    )
    tile, group, columns = (
        tuning.token_tile,
        tuning.mix_group,
        tuning.collapse_columns,
    )
    assert flat.shape == (rows_in, width) and pre.shape == (rows_in, m)
    assert post.shape in ((rows_in, m), (rows_in, m, 1))
    assert comb.shape == (rows_in, m, m)
    assert x.dtype == flat.dtype == jnp.bfloat16
    assert post.dtype == comb.dtype == pre.dtype == jnp.float32
    assert weight.shape == (width, 128) and weight.dtype == jnp.bfloat16
    assert scale.shape == (3,) and base.shape == (mixes,)
    assert scale.dtype == base.dtype == jnp.float32
    gate_input_mode = GateInputMode(gate_input_mode)
    norm_args = () if norm_weight is None else (norm_weight,)
    assert epilogue is None or num_tiles == 1, "an epilogue needs a single tile"
    if norm_weight is not None:
        assert norm_weight.shape == (d,)
        assert norm_weight.dtype in (jnp.bfloat16, jnp.float32)
    if engram is not None:
        assert gate_input_mode == GateInputMode.COMPILER
        assert epilogue is None and not logical
        assert engram.kv.shape == (rows_in, (m + 1) * d)
        assert engram.kv.dtype == jnp.bfloat16
        assert engram.weight.shape == (m, d) and engram.weight.dtype == jnp.float32
        assert engram.keep.shape == (rows_in,) and engram.keep.dtype == jnp.float32

    def kernel(
        xh,
        rh,
        poh,
        ch,
        ph,
        wh,
        norm_refs,
        epilogue_in,
        engram_in,
        yh,
        vh,
        mh,
        sh,
        epilogue_out,
        output_y,
        output_v,
        output_sems,
        input_x,
        input_residual,
        input_sems,
        gate_scratch,
        norm_weight_scratch,
        wr,
        coeff,
        acts,
        sbuf,
        norm_square,
        sems,
        projection_buf,
        epilogue_scratch,
        stage,
        engram_scratch,
    ):
        if epilogue is not None and not epilogue.overlap:
            epilogue.start(epilogue_in, epilogue_out, epilogue_scratch)
        if gate_input_mode == GateInputMode.HBM:
            por, cr, pr = gate_scratch
            pairs = [(poh, por), (ch, cr), (ph, pr), (wh, wr)]
        else:
            por, cr, pr = (poh, ch, ph)
            pairs = [(wh, wr)]
        norm_work_refs = norm_refs
        if norm_weight is not None:
            pairs.insert(-1, (norm_refs[0], norm_weight_scratch[0]))
            norm_work_refs = norm_weight_scratch
        copies = [pltpu.make_async_copy(*p, sems.at[i]) for i, p in enumerate(pairs)]
        copies[-1] = _qa_overlap_mix_copy(
            copies[-1], epilogue, output_v, epilogue_in, epilogue_out, epilogue_scratch
        )
        for copy in copies[:-1]:
            copy.start()

        def load_gate(ref, tile_index):
            if logical:
                # Unpadded gates: zero tokens past logical_rows, as the padded
                # path's zero rows.
                gate = ref[...]
                return jnp.pad(
                    gate, ((0, 0),) * (gate.ndim - 1) + ((0, tile - rows_in),)
                )
            if tile % 128 == 0:
                return ref[..., pl.ds(tile_index * tile, tile)]
            # A 96-token tile may cross two 128-lane windows.
            start = tile_index * tile
            aligned = start // 128 * 128
            first = ref[..., pl.ds(aligned, 128)]
            second = ref[..., pl.ds(jnp.minimum(aligned + 128, gate_tokens - 128), 128)]
            pair = jnp.concatenate([first, second], axis=first.ndim - 1)
            return pltpu.roll(pair, (256 - start % 128) % 256, axis=pair.ndim - 1)[
                ..., :tile
            ]

        def prepare(tile_index, slot):
            # Map tokens to block diagonals; accumulate BF16 parts low to high.
            post_tile = load_gate(por, tile_index)
            comb_tile = load_gate(cr, tile_index)
            for ri in range(tile // group):
                diagonal = jnp.eye(group, dtype=jnp.float32)

                p = post_tile[:, ri * group : (ri + 1) * group]
                c = comb_tile[:, :, ri * group : (ri + 1) * group]
                cf = jnp.concatenate(
                    [
                        jnp.concatenate(
                            [p[j : j + 1, :] * diagonal]
                            + [c[i, j : j + 1, :] * diagonal for i in range(m)],
                            axis=1,
                        )
                        for j in range(m)
                    ],
                    axis=0,
                )
                pieces = []
                for part in range(parts):
                    bf = cf.astype(jnp.bfloat16)
                    pieces.append(bf)
                    cf = cf - bf.astype(jnp.float32)
                coeff[slot, ri, :, :] = jnp.concatenate(pieces[::-1], axis=1)

        def finish_projection(projected):
            pt = projected.T
            return pt[:mixes] + pt[mixes : 2 * mixes] + pt[2 * mixes : 3 * mixes]

        def store_vector(values, output, start):
            if tile % 128 == 0:
                output[:, pl.ds(start, tile)] = values
                return
            # Preserve adjacent tiles when this write crosses a lane window.
            block = start // 128 * 128
            offset = start % 128
            pair = jnp.pad(values, ((0, 0), (0, 256 - tile)))
            positioned = pltpu.roll(pair, offset, axis=1)
            lane = jnp.arange(128)
            mask = (lane >= offset) & (lane < offset + tile)
            output[:, pl.ds(block, 128)] = jnp.where(
                mask[None, :], positioned[:, :128], output[:, pl.ds(block, 128)]
            )

            @pl.when(offset + tile > 128)
            def second():
                mask = lane + 128 < offset + tile
                output[:, pl.ds(block + 128, 128)] = jnp.where(
                    mask[None, :],
                    positioned[:, 128:],
                    output[:, pl.ds(block + 128, 128)],
                )

        def store_projection(projected, tile_index):
            store_vector(finish_projection(projected), mh, tile_index * tile)

        if tile % 128 != 0:
            mh[...] = jnp.zeros((mixes, gate_tokens), jnp.float32)
            sh[...] = jnp.zeros((1, gate_tokens), jnp.float32)
        projection_buf[...] = jnp.zeros((tile, 128), dtype=jnp.float32)

        def input_copies(tile_index):
            slot = tile_index % input_buffers
            rows = pl.ds(tile_index * tile, tile)
            if logical:
                return (
                    pltpu.make_async_copy(xh, stage[0], input_sems.at[slot, 0]),
                    pltpu.make_async_copy(rh, stage[1], input_sems.at[slot, 1]),
                )
            if engram is None:
                return (
                    pltpu.make_async_copy(
                        xh.at[rows, :], input_x.at[slot], input_sems.at[slot, 0]
                    ),
                    pltpu.make_async_copy(
                        rh.at[rows, :], input_residual.at[slot], input_sems.at[slot, 1]
                    ),
                )
            return _engram_input_copies(
                xh,
                rh,
                engram_in[0],
                input_x.at[slot],
                input_residual.at[slot],
                engram_scratch[0].at[slot],
                input_sems.at[slot],
                rows,
            )

        def output_copy(tile_index, component):
            slot = tile_index % output_buffers
            rows = pl.ds(tile_index * tile, tile)
            source = (output_y, output_v)[component]
            target = (yh, vh)[component]
            if logical:
                return pltpu.make_async_copy(
                    stage[2 + component], target, output_sems.at[slot, component]
                )
            return pltpu.make_async_copy(
                source.at[slot], target.at[rows, :], output_sems.at[slot, component]
            )

        def start_output(tile_index, component):
            if logical:
                # Keep the logical rows of the finished tile for the output DMA.
                source = (output_y, output_v)[component].at[tile_index % output_buffers]
                stage[2 + component][...] = source[pl.ds(0, rows_in), :]
            output_copy(tile_index, component).start()

        def fill_logical_inputs(slot):
            for staged, buffer in ((stage[0], input_x), (stage[1], input_residual)):
                target = buffer.at[slot]
                target[pl.ds(0, rows_in), :] = staged[...]
                target[pl.ds(rows_in, tile - rows_in), :] = jnp.zeros(
                    (tile - rows_in, target.shape[1]), target.dtype
                )

        def output_copies(tile_index):
            return tuple(output_copy(tile_index, component) for component in range(2))

        def engram_group(ri, xr, rr, kvr, yr, vr, pre_tile, keep_tile, slot):
            # Phase 1: R' (the post) and per stream the
            # full-D sums the gate needs; phase 2: R'' in place, then the
            # boundary's collapse, square sums and norm on R''.
            r = pl.ds(ri * group, group)
            gate_weight = engram_in[1]
            acts[:group, :] = xr[r, :]
            for i in range(m):
                acts[pl.ds((i + 1) * group, group), :] = rr[r, pl.ds(i * d, d)]
            c = jnp.pad(
                coeff[slot, ri, :, :], ((0, 0), (0, -parts * (m + 1) * group % 256))
            )
            for ec in range(d // columns):
                a = acts[:, pl.ds(ec * columns, columns)]
                rhs = jnp.pad(
                    jnp.concatenate([a] * parts, axis=0),
                    ((0, -parts * (m + 1) * group % 256), (0, 0)),
                )
                result = jax.lax.dot(c, rhs, preferred_element_type=jnp.float32).astype(
                    jnp.bfloat16
                )
                for j in range(m):
                    yr[r, pl.ds(j * d + ec * columns, columns)] = result[
                        j * group : (j + 1) * group, :
                    ]
            updated = yr
            keep = keep_tile[:, ri * group : (ri + 1) * group].T > 0
            gates = []
            for j in range(m):
                h_sq = jnp.zeros((group, 128), jnp.float32)
                k_sq = jnp.zeros((group, 128), jnp.float32)
                dot = jnp.zeros((group, 128), jnp.float32)
                for ec in range(d // columns):
                    cols = pl.ds(j * d + ec * columns, columns)
                    h = updated[r, cols].astype(jnp.float32)
                    key = kvr[r, cols].astype(jnp.float32)
                    hw = h * gate_weight[pl.ds(j, 1), pl.ds(ec * columns, columns)]
                    for k in range(columns // 128):
                        lanes = slice(k * 128, (k + 1) * 128)
                        h_sq = h_sq + h[:, lanes] * h[:, lanes]
                        k_sq = k_sq + key[:, lanes] * key[:, lanes]
                        dot = dot + hw[:, lanes] * key[:, lanes]
                rstd = jax.lax.rsqrt(
                    jnp.sum(h_sq, axis=1, keepdims=True) / d + engram.eps
                ) * jax.lax.rsqrt(jnp.sum(k_sq, axis=1, keepdims=True) / d + engram.eps)
                score = jnp.sum(dot, axis=1, keepdims=True) * rstd * d**-0.5
                gate = jax.nn.sigmoid(_signed_sqrt(score, engram.clamp_value))
                gates.append(jnp.where(keep, 0.0, gate))
            residual_squares = jnp.zeros((group, 128), jnp.float32)
            value_squares = jnp.zeros((group, 128), jnp.float32)
            for ec in range(d // columns):
                value = kvr[r, pl.ds(m * d + ec * columns, columns)].astype(jnp.float32)
                terms = []
                for j in range(m):
                    cols = pl.ds(j * d + ec * columns, columns)
                    bf = (
                        updated[r, cols].astype(jnp.float32) + gates[j] * value
                    ).astype(jnp.bfloat16)
                    yr[r, cols] = bf
                    for k in range(columns // 128):
                        q = bf[:, k * 128 : (k + 1) * 128].astype(jnp.float32)
                        residual_squares = residual_squares + q * q
                    terms.append(
                        pre_tile[j : j + 1, ri * group : (ri + 1) * group].T
                        * bf.astype(jnp.float32)
                    )
                value_bf16 = functools.reduce(jnp.add, terms).astype(jnp.bfloat16)
                vr[r, pl.ds(ec * columns, columns)] = value_bf16
                if norm_weight is not None:
                    value_f32 = value_bf16.astype(jnp.float32)
                    for lane_group in range(columns // 128):
                        chunk = value_f32[:, lane_group * 128 : (lane_group + 1) * 128]
                        value_squares = value_squares + chunk * chunk
            if norm_weight is not None:
                norm_square[0][r, :] = jnp.sum(value_squares, axis=1, keepdims=True)
            sbuf[r, :] = jnp.sum(residual_squares, axis=1, keepdims=True)
            if norm_weight is not None:
                _rms_norm_inplace(
                    vr.at[pl.ds(ri * group, group), :],
                    norm_work_refs[0],
                    norm_square[0][pl.ds(ri * group, group), :],
                    columns=columns,
                    eps=norm_eps,
                )

        def run_tile(tile_index, xr, rr, yr, vr, kvr=None):
            previous_projected = projection_buf[...]

            if not early_prep:

                @pl.when(tile_index == 0)
                def wait_gates():
                    for copy in copies[:-1]:
                        copy.wait()
                    prepare(0, 0)

            pre_tile = load_gate(pr, tile_index)
            slot = tile_index % 2
            if engram is not None:
                keep_tile = load_gate(engram_in[2], tile_index)
            for ri in range(tile // group):
                if engram is not None:
                    engram_group(ri, xr, rr, kvr, yr, vr, pre_tile, keep_tile, slot)
                    continue
                r = pl.ds(ri * group, group)
                acts[:group, :] = xr[r, :]
                for i in range(m):
                    acts[pl.ds((i + 1) * group, group), :] = rr[r, pl.ds(i * d, d)]
                # Accumulate squares from the rounded residual in column order.
                residual_squares = jnp.zeros((group, 128), jnp.float32)
                c = jnp.pad(
                    coeff[slot, ri, :, :], ((0, 0), (0, -parts * (m + 1) * group % 256))
                )
                value_squares = jnp.zeros((group, 128), jnp.float32)
                for ec in range(d // columns):
                    cs = pl.ds(ec * columns, columns)
                    a = acts[:, cs]
                    rhs = jnp.pad(
                        jnp.concatenate([a] * parts, axis=0),
                        ((0, -parts * (m + 1) * group % 256), (0, 0)),
                    )
                    result = jax.lax.dot(
                        c, rhs, preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)
                    for j in range(m):
                        yr[r, pl.ds(j * d + ec * columns, columns)] = result[
                            j * group : (j + 1) * group, :
                        ]
                    terms = []
                    for j in range(m):
                        bf = result[j * group : (j + 1) * group, :]
                        for k in range(columns // 128):
                            q = bf[:, k * 128 : (k + 1) * 128].astype(jnp.float32)
                            residual_squares = residual_squares + q * q
                        terms.append(
                            pre_tile[j : j + 1, ri * group : (ri + 1) * group].T
                            * bf.astype(jnp.float32)
                        )
                    value_bf16 = functools.reduce(jnp.add, terms).astype(jnp.bfloat16)
                    vr[r, pl.ds(ec * columns, columns)] = value_bf16
                    if norm_weight is not None:
                        value_f32 = value_bf16.astype(jnp.float32)
                        for lane_group in range(columns // 128):
                            chunk = value_f32[
                                :, lane_group * 128 : (lane_group + 1) * 128
                            ]
                            value_squares = value_squares + chunk * chunk
                if norm_weight is not None:
                    norm_square[0][r, :] = jnp.sum(value_squares, axis=1, keepdims=True)
                sbuf[r, :] = jnp.sum(residual_squares, axis=1, keepdims=True)
                if norm_weight is not None:
                    _rms_norm_inplace(
                        vr.at[pl.ds(ri * group, group), :],
                        norm_work_refs[0],
                        norm_square[0][pl.ds(ri * group, group), :],
                        columns=columns,
                        eps=norm_eps,
                    )
            if early_output:
                start_output(tile_index, 0)
                start_output(tile_index, 1)
            prepare(
                jnp.minimum(tile_index + 1, num_tiles - 1),
                (tile_index + 1) % 2,
            )

            @pl.when(tile_index == 0)
            def wait_weight():
                copies[-1].wait()

            projection_buf[...] = jax.lax.dot(
                yr[...], wr[...], preferred_element_type=jnp.float32
            )
            store_projection(previous_projected, jnp.maximum(tile_index - 1, 0))
            store_vector(sbuf[...].T, sh, tile_index * tile)

        for index in range(input_buffers):
            for copy in input_copies(index):
                copy.start()
            if index == 0:
                copies[-1].start()
        if early_prep:
            for copy in copies[:-1]:
                copy.wait()
            prepare(0, 0)

        def body(tile_index, unused):
            for copy in input_copies(tile_index):
                copy.wait()
            if logical:
                fill_logical_inputs(tile_index % input_buffers)
            if num_tiles > output_buffers:

                @pl.when(tile_index >= output_buffers)
                def wait_output_slot():
                    for copy in output_copies(tile_index - output_buffers):
                        copy.wait()

            slot = tile_index % input_buffers
            output_slot = tile_index % output_buffers
            run_tile(
                tile_index,
                input_x.at[slot],
                input_residual.at[slot],
                output_y.at[output_slot],
                output_v.at[output_slot],
                **({} if engram is None else {"kvr": engram_scratch[0].at[slot]}),
            )
            if not early_output:
                for component in range(2):
                    start_output(tile_index, component)
            if num_tiles > input_buffers:

                @pl.when(tile_index + input_buffers < num_tiles)
                def prefetch():
                    for copy in input_copies(tile_index + input_buffers):
                        copy.start()

            return unused

        jax.lax.fori_loop(0, num_tiles, body, None)
        if epilogue is not None and not epilogue.overlap:
            epilogue.run(output_v.at[0], epilogue_in, epilogue_out, epilogue_scratch)
        for index in range(num_tiles - output_buffers, num_tiles):
            for copy in output_copies(index):
                copy.wait()
        store_projection(projection_buf[...], num_tiles - 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # The kernel only DMAs x (and HBM-mode gates), so they can live anywhere.
    seam = pl.BlockSpec(memory_space=pl.ANY) if unpinned_seam_inputs else hbm
    gate_args = (post.reshape(rows_in, m).T, comb.transpose(1, 2, 0), pre.T)
    engram_args = ()
    if engram is not None:
        gate_args += (engram.keep[None, :],)
    if gate_tokens != t and not logical:
        # load_gate reads whole 128-lane windows, including the final
        # partial window. Make those reads valid on the logical VMEM shape.
        gate_args = tuple(
            jnp.pad(gate, ((0, 0),) * (gate.ndim - 1) + ((0, gate_tokens - t),))
            for gate in gate_args
        )
    if gate_input_mode == GateInputMode.HBM:
        gate_spec = seam
        if not unpinned_seam_inputs:
            gate_args = tuple(
                pltpu.with_memory_space_constraint(gate, pltpu.HBM)
                for gate in gate_args
            )
        gate_scratch_shapes = tuple(
            pltpu.VMEM(gate.shape, gate.dtype) for gate in gate_args
        )
    else:
        gate_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
        gate_scratch_shapes = ()
    epilogue_in = () if epilogue is None else tuple(epilogue.inputs)
    if engram is not None:
        kv = engram.kv
        if constrain_activations_to_hbm:
            kv = pltpu.with_memory_space_constraint(kv, pltpu.HBM)
        engram_args = (kv, engram.weight, gate_args[-1])
        gate_args = gate_args[:-1]
    residual, value, mix_values, square, epilogue_results = pl.pallas_call(
        kernel,
        in_specs=[seam, hbm, gate_spec, gate_spec, gate_spec, hbm]
        + [tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in norm_args)]
        + [() if epilogue is None else tuple(epilogue.in_specs)]
        + [() if engram is None else (hbm, gate_spec, gate_spec)],
        out_specs=[hbm, hbm]
        + [pl.BlockSpec(memory_space=pltpu.VMEM)] * 2
        + [() if epilogue is None else tuple(epilogue.out_specs)],
        out_shape=[jax.ShapeDtypeStruct((rows_in, k), flat.dtype) for k in (width, d)]
        + [jax.ShapeDtypeStruct((k, gate_tokens), jnp.float32) for k in (mixes, 1)]
        + [() if epilogue is None else tuple(epilogue.out_shapes)],
        scratch_shapes=[
            pltpu.VMEM((output_buffers, tile, width), jnp.bfloat16),
            pltpu.VMEM((output_buffers, tile, d), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((output_buffers, 2)),
            pltpu.VMEM((input_buffers, tile, d), jnp.bfloat16),
            pltpu.VMEM((input_buffers, tile, width), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((input_buffers, 2 + int(engram is not None))),
            gate_scratch_shapes,
            tuple(pltpu.VMEM(arg.shape, arg.dtype) for arg in norm_args),
            pltpu.VMEM(weight.shape, weight.dtype),
            pltpu.VMEM(
                (2, tile // group, m * group, parts * (m + 1) * group), jnp.bfloat16
            ),
            pltpu.VMEM(((m + 1) * group, d), jnp.bfloat16),
            pltpu.VMEM((tile, 1), jnp.float32),
            (pltpu.VMEM((tile, 1), jnp.float32),) if norm_weight is not None else (),
            pltpu.SemaphoreType.DMA(
                (len(gate_scratch_shapes) + 1 + int(norm_weight is not None),)
            ),
            pltpu.VMEM((tile, 128), jnp.float32),
            () if epilogue is None else tuple(epilogue.scratch_shapes),
            (
                tuple(
                    pltpu.VMEM((rows_in, k), jnp.bfloat16) for k in (d, width, width, d)
                )
                if logical
                else ()
            ),
            (
                ()
                if engram is None
                else (pltpu.VMEM((input_buffers, tile, (m + 1) * d), jnp.bfloat16),)
            ),
        ],
        input_output_aliases=_residual_alias(flat, rows_in, width),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=tuning.vmem_limit_bytes,
            allow_input_fusion=(False, False, False, False, False, False)
            + (False,) * len(norm_args)
            + (False,) * len(epilogue_in)
            + (False,) * len(engram_args),
        ),
    )(
        pltpu.with_memory_space_constraint(x, pltpu.HBM)
        if constrain_activations_to_hbm and not unpinned_seam_inputs
        else x,
        pltpu.with_memory_space_constraint(flat, pltpu.HBM)
        if constrain_activations_to_hbm
        else flat,
        *gate_args,
        pltpu.with_memory_space_constraint(weight, pltpu.HBM),
        tuple(pltpu.with_memory_space_constraint(arg, pltpu.HBM) for arg in norm_args),
        epilogue_in,
        engram_args,
    )
    new_pre, new_post, new_comb = _pre_gates(
        mix_values,
        square,
        scale,
        base,
        hidden_size=d,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        tokens=rows_in if unpadded_gates and gate_tokens <= 1024 else None,
    )
    return (
        residual,
        new_post[:rows_in, :, None],
        new_comb[:rows_in],
        value,
        new_pre[:rows_in],
        *epilogue_results,
    )


def _rms_norm_inplace(value_ref, weight_ref, square, *, columns: int, eps: float):
    """Normalize a BF16 token group in VMEM using column fragments."""
    _, width = value_ref.shape
    inverse_rms = jax.lax.rsqrt(square / width + eps)
    for column in range(width // columns):
        cs = pl.ds(column * columns, columns)
        part = value_ref[:, cs].astype(jnp.float32)
        weight = weight_ref[cs].astype(jnp.float32)[None, :]
        value_ref[:, cs] = (part * inverse_rms * weight).astype(value_ref.dtype)


def _pre_gates(
    mix: jax.Array,
    square: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    *,
    hidden_size: int,
    rms_eps: float = 1e-20,
    hc_pre_eps: float = 1e-06,
    hc_sinkhorn_eps: float = 1e-06,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    tokens: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """FP32 gates from logits [M*(M+2),T] and square sums [1,T]; hidden_size=D.

    ``tokens`` (single-block T only) keeps the first ``tokens`` gate columns.
    """
    mixes, t = mix.shape
    m = math.isqrt(mixes + 1) - 1
    assert m > 0 and mixes == m * (m + 2), "Expected M*(M+2) mix logits"
    block = t if t <= 1024 else math.gcd(t, 1024)
    assert t > 0 and block % 128 == 0 and (t % block == 0), (
        "Gate token count must be a positive multiple of 128"
    )
    assert hidden_size > 0, "hidden_size must be positive"
    assert square.shape == (1, t) and scale.shape == (3,) and (base.shape == (mixes,))
    assert mix.dtype == square.dtype == scale.dtype == base.dtype == jnp.float32
    if not isinstance(sinkhorn_repeat, int) or sinkhorn_repeat < 1:
        raise ValueError("sinkhorn_repeat must be a positive static integer")
    width = t if tokens is None else tokens
    assert width == t or (block == t and 0 < width < t)

    def gate_kernel(mr, sr, scr, br, pre_out, post_out, comb_out):
        mixed = mr[...] * jax.lax.rsqrt(sr[...] / (m * hidden_size) + rms_eps)
        scales = scr[...][:, None]
        bias = br[...][:, None]
        pre_logits = mixed[:m, :] * scales[:1, :] + bias[:m, :]
        pre_mix = jax.nn.sigmoid(pre_logits) + hc_pre_eps
        post_logits = mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :]
        post_mix = jax.nn.sigmoid(post_logits) * hc_post_mult_value
        comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(
            m, m, block
        )
        comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_sinkhorn_eps
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps
        )
        for _ in range(sinkhorn_repeat - 1):
            comb_mix = comb_mix / (
                jnp.sum(comb_mix, axis=1, keepdims=True) + hc_sinkhorn_eps
            )
            comb_mix = comb_mix / (
                jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps
            )
        pre_out[...] = pre_mix[..., :width]
        post_out[...] = post_mix[..., :width]
        comb_out[...] = comb_mix[..., :width]

    pre, post, comb = pl.pallas_call(
        gate_kernel,
        grid=(t // block,),
        in_specs=[
            pl.BlockSpec((mixes, block), lambda i: (0, i)),
            pl.BlockSpec((1, block), lambda i: (0, i)),
            pl.BlockSpec((3,), lambda i: (0,)),
            pl.BlockSpec((mixes,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((m, min(block, width)), lambda i: (0, i)),
            pl.BlockSpec((m, min(block, width)), lambda i: (0, i)),
            pl.BlockSpec((m, m, min(block, width)), lambda i: (0, 0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(shape, jnp.float32)
            for shape in ((m, width), (m, width), (m, m, width))
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(mix, square, scale, base)
    return (pre.T, post.T, comb.transpose(2, 0, 1))


# Row counts served unpadded under SGLANG_TPU_DSV41_MHC_SIX_ROWS: the ones
# validated bitwise on device -- the c4 verify buckets 6/12/24 (1/2/4 requests x
# 6 rows) and 18; with SGLANG_TPU_DSV41_MHC_SIX_ROWS_40 also the 40-row DSpark
# draft seams of the T48 decode bucket (shifted and qa seams). Every other count
# keeps the padded path until it is validated too.
SIX_ROWS_VALIDATED = frozenset({6, 12, 18, 24})
SIX_ROWS_10 = 10
SIX_ROWS_40 = 40
_SIX_ROWS_LOGGED: set = set()


def six_rows_mode(rows: int, path: str = "shifted") -> bool:
    """SGLANG_TPU_DSV41_MHC_SIX_ROWS: serve a seam of ``rows`` unpadded
    (logical_rows) when ``rows`` is in SIX_ROWS_VALIDATED (each even, not a
    multiple of 16, and one kernel tile once padded). Logs the decision once
    per (path, rows) while the flag is on."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.get():
        return False
    padded = -(-rows // 16) * 16
    admitted = (
        rows in SIX_ROWS_VALIDATED
        or (rows == SIX_ROWS_10 and tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.get())
        or (rows == SIX_ROWS_40 and tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_40.get())
    )
    used = (
        admitted
        and rows % 2 == 0
        and rows % 16 != 0
        and padded <= 128
        and _token_tile(padded) == padded
    )
    key = (path, rows, used)
    if key not in _SIX_ROWS_LOGGED:
        _SIX_ROWS_LOGGED.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41][mhc_six_rows] path=%s rows=%d used=%s", path, rows, used
        )
    return used


# SGLANG_TPU_DSV41_DECODE_VMEM_SEAM: seams up to this many (16-padded) rows take
# x unpinned. Matches the o-proj's DECODE_TILE: an unpinned seam without the
# o-proj's VMEM headroom only moves the copies.
VMEM_SEAM_MAX_ROWS = 64
_VMEM_SEAM_LOGGED: set = set()


def vmem_seam_mode(rows: int, path: str = "shifted") -> bool:
    """SGLANG_TPU_DSV41_DECODE_VMEM_SEAM: whether a seam of ``rows`` (the
    kernel's x rows) runs with ``unpinned_seam_inputs``. Logs the decision once
    per (path, rows) while the flag is on."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.get():
        return False
    used = -(-rows // 16) * 16 <= VMEM_SEAM_MAX_ROWS
    key = (path, rows)
    if key not in _VMEM_SEAM_LOGGED:
        _VMEM_SEAM_LOGGED.add(key)
        import logging

        logging.getLogger(__name__).info(
            "decode_vmem_seam used=%s rows=%d path=%s", used, rows, path
        )
    return used


def _shifted_jax(
    y: jax.Array,
    residual: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    packed: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    norm_weight: jax.Array,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    t = residual.shape[0]
    rows = -(-t // 16) * 16
    six_rows = six_rows_mode(t, "shifted")
    if rows != t and not six_rows:
        # Zero rows stay finite (rsqrt(0 + eps) * 0) and are sliced off.
        y, residual, post, comb, pre = (
            jnp.pad(a, ((0, rows - t),) + ((0, 0),) * (a.ndim - 1))
            for a in (y, residual, post, comb, pre)
        )
    outs = shifted_post_pre_rms(
        y,
        residual,
        post,
        comb,
        packed,
        scale,
        base,
        pre,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_sinkhorn_eps=hc_eps,
        sinkhorn_repeat=sinkhorn_iters,
        norm_eps=norm_eps,
        gate_input_mode=GateInputMode.COMPILER,
        unpadded_gates=True,
        early_prep=_early_prep(rows),
        logical_rows=t if six_rows else None,
        unpinned_seam_inputs=vmem_seam_mode(t if six_rows else rows, "shifted"),
    )
    return outs if rows == t or six_rows else tuple(o[:t] for o in outs)


def _engram_seam_jax(
    y: jax.Array,
    residual: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    packed: jax.Array,
    scale: jax.Array,
    base: jax.Array,
    pre: jax.Array,
    norm_weight: jax.Array,
    kv: jax.Array,
    gate_weight: jax.Array,
    keep: jax.Array,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    engram_eps: float,
    clamp_value: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """_shifted_jax with the next layer's Engram gate on R' (EngramPhase): post
    + Engram gate + next pre (collapse, RMSNorm, gates) in one call."""
    t = residual.shape[0]
    rows = -(-t // 16) * 16
    if rows != t:
        # Zero rows stay finite (zero keys and value: gate 1/2 of zero) and are
        # sliced off.
        y, residual, post, comb, pre, kv, keep = (
            jnp.pad(a, ((0, rows - t),) + ((0, 0),) * (a.ndim - 1))
            for a in (y, residual, post, comb, pre, kv, keep)
        )
    outs = shifted_post_pre_rms(
        y,
        residual,
        post,
        comb,
        packed,
        scale,
        base,
        pre,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_sinkhorn_eps=hc_eps,
        sinkhorn_repeat=sinkhorn_iters,
        norm_eps=norm_eps,
        gate_input_mode=GateInputMode.COMPILER,
        unpadded_gates=True,
        early_prep=_early_prep(rows),
        unpinned_seam_inputs=vmem_seam_mode(rows, "engram"),
        engram=EngramPhase(kv, gate_weight, keep, engram_eps, clamp_value),
    )
    return outs if rows == t else tuple(o[:t] for o in outs)


class _QaBeforeMixCopy(NamedTuple):
    """The mix-weight copy of an ``overlap`` epilogue: ``start`` issues the
    epilogue's DMAs first, ``wait`` runs the epilogue before the projection."""

    copy: Any
    epilogue: PostPreEpilogue
    value_ref: Any
    refs: tuple

    def start(self):
        self.epilogue.start(*self.refs)
        self.copy.start()

    def wait(self):
        self.epilogue.run(self.value_ref, *self.refs)
        self.copy.wait()


def _qa_overlap_mix_copy(copy, epilogue, output_v, *refs):
    # Hooked through the mix copy (started after the input copies, waited before
    # the projection) so that, flag off, the kernel body keeps its source lines.
    if epilogue is None or not epilogue.overlap:
        return copy
    return _QaBeforeMixCopy(copy, epilogue, output_v.at[0], refs)


# SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE: at this many rows and above the seam builds
# tile 0's gate coefficients after its activations land. Same results.
LATE_PREP_MIN_ROWS = 2048


def _early_prep(rows: int) -> bool:
    """Whether the seam call prepares tile 0's gates early (read at trace time)."""
    if rows < LATE_PREP_MIN_ROWS:
        return True
    from sglang_tpu.envs import envs as tpu_envs

    return not tpu_envs.SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE.get()
