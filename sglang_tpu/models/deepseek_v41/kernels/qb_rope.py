# SPDX-License-Identifier: Apache-2.0
"""Q-B projection and interleaved RoPE for integration into the model.

Each token tile's rows are read and lane-expanded once, in the first head
window, alongside the qr quantization; later windows reuse the expanded
coefficients from VMEM.

Every block size comes from a ``QBRopeConfig`` (tuning table or
``default_config``). The FP8 qr encoding and RoPE coefficients of a whole
token segment stay resident in VMEM, so long inputs run as several segments,
each writing its rows of one aliased output.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.dsv4.rope import LANE as _LANE
from sglang_tpu.dsv4.rope import _cos_sin_lanes, _lane_gather, cos_sin_rows
from sglang_tpu.pallas_export import get_tpu_generation


# Ported from vllm-torchtpu eb69bae8, kernels/attention_preprocessing/qb_rope.py.
@dataclasses.dataclass(frozen=True)
class QBRopeConfig:
    """Block sizes of ``qb_rope.fused_qb_rope``; see its validity rules.

    ``segment_tokens=None`` lets the wrapper pick the largest token segment
    whose resident VMEM fits ``vmem_limit_bytes``.
    """

    token_block: int
    head_block: int = 16
    output_slots: int = 8
    quant_fragment: int = 64
    post_fragment: int = 32
    segment_tokens: int | None = None
    vmem_limit_bytes: int = 60 * 1024 * 1024


QB_ROPE_TUNING = {
    (7, 2048, 1280, 32768): QBRopeConfig(token_block=512),
    # quant_fragment must divide token_block: 64 does not divide 288.
    (7, 288, 1280, 32768): QBRopeConfig(
        token_block=288, head_block=8, output_slots=4, quant_fragment=32
    ),
}


def _quantize_rows(x):
    # Match apply_tpu_fp8_linear's per-row activation scale, including tiny rows.
    values = x.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(values), axis=-1, keepdims=True) / 448, 1e-12)
    return (values / scale).astype(jnp.float8_e4m3fn), scale


# The resident FP8 qr encoding has (32, 128) tiles: every dynamic row offset
# stored into it (token tiles, quantization fragments) must be a multiple of 32.
_ROW_ALIGN = 32
_BF16_ROW_TILE = 16  # rows of one BF16 (16, 128) tile
# Headroom over the ``vmem_bytes`` estimate when a resident-head call asks only
# for what it needs.
_VMEM_MARGIN = 8 * 1024 * 1024
# Head pairs a resident head holds.
QB_RESIDENT_HEAD_PAIRS = 4
# Largest one-tile call that takes the resident head.
RESIDENT_WEIGHT_MAX_TOKENS = 64


def _qb_rope_kernel(
    qr_ref,
    weight_hbm,
    scale_ref,
    rope_rows_ref,
    *refs,
    head_dim,
    tb,
    pairs,
    quant_fragment,
    post_fragment,
    token_offset,
    aliased,
    last_rows,
    real_rows=None,
    resident_head=False,
    head_offset=0,
    pair=None,
):
    """``head_offset``: the first output head's column block in ``weight_hbm`` and
    ``scale_ref`` (the chip-pair split's half; 0 = all heads). ``resident_head``:
    a VMEM input holds window 0's first head pairs (from ``head_offset``).

    ``pair`` = (mate, half, own, real, total head pairs) (SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED): the
    chip-pair split in one call. Each core's ``qr`` / ``rope_rows`` hold its own
    ``own`` (16, zero-padded) rows; the core copies them into its 2 * own row tile
    at ``half * own`` and sends them to the same rows of the mate's tile (both
    cores then hold both cores' rows, as ``chip_pair.pair_gather_rows`` would
    build). Each head pair's ``real`` rows of this core go to this core's output
    and the mate's ``real`` rows to the same columns of the mate's output (each
    output: [real, all heads, head_dim], no outside slice). A barrier puts both
    cores in this call before any DMA reaches the mate."""
    head_ref = None
    if resident_head:
        head_ref, *refs = refs
    if aliased:
        refs = refs[1:]  # the aliased input is read and written as the output
    if pair is not None:
        *refs, row_send, row_recv, out_send, out_recv = refs
    (
        out_hbm,
        encoded_ref,
        row_scale_ref,
        coeff_ref,
        even_ref,
        odd_ref,
        obuf_ref,
        sems,
        weight_ref,
        weight_sems,
        *row_pads,
    ) = refs
    window, tile = pl.program_id(0), pl.program_id(1)
    windows, tiles = pl.num_programs(0), pl.num_programs(1)
    slots = obuf_ref.shape[0]
    step = window * tiles + tile
    last = windows * tiles * pairs - 1
    tail_start = head_dim - _LANE
    out_words = out_hbm.bitcast(jnp.uint32)  # [tokens, heads/2, head_dim]
    token_start = pl.multiple_of(tile * tb, tb)  # within this segment
    products = (even_ref, odd_ref)
    if pair is not None:
        mate, half, own, real, total = pair
        peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
        mine0 = pl.multiple_of(half * own, own)
        # Output DMAs of ``real`` rows: whole 8-row tiles, then the remainder from
        # a tile boundary (a DMA of more than 8 rows must be a multiple of 8).
        pair_parts = [(0, real)]
        if real > 8 and real % 8:
            pair_parts = [(0, real // 8 * 8), (real // 8 * 8, real % 8)]

        def pair_col(g):
            return head_offset // 2 + (g // pairs // tiles) * pairs + g % pairs

        # A ragged row slice of the (8, 128)-tiled output buffer needs a static start
        # (Mosaic), so each DMA is built for a static half ``h`` and runs under
        # pl.when(half == h).
        def pair_local(g, row0, size, h):
            slot = g % slots
            return pltpu.make_async_copy(
                obuf_ref.at[slot, pl.ds(h * own + row0, size)],
                out_words.at[pl.ds(row0, size), pair_col(g), :],
                sems.at[slot],
            )

        def pair_remote(g, row0, size, h):
            # This core's head pair g for the mate's rows, into the same columns of
            # the mate's output; the mate's same-size copies retire ``out_recv``.
            slot = g % slots
            return pltpu.make_async_remote_copy(
                obuf_ref.at[slot, pl.ds((1 - h) * own + row0, size)],
                out_words.at[pl.ds(row0, size), pair_col(g), :],
                out_send.at[slot],
                out_recv,
                **peer,
            )

    def weight_copy(w, pair):
        """Head pair ``pair`` of window ``w`` into half ``w % 2`` of the buffer."""
        columns = pl.ds(
            pl.multiple_of(
                (head_offset + (w * pairs + pair) * 2) * head_dim, 2 * head_dim
            ),
            2 * head_dim,
        )
        return pltpu.make_async_copy(
            weight_hbm.at[:, columns],
            weight_ref.at[w % 2, pair],
            weight_sems.at[w % 2, pair],
        )

    # Weights stream per head pair on their own DMA priority, so row loads and
    # output copies (priority 0) never queue behind them. Window 0 is issued
    # up front (past the pairs the resident head holds); window w+1 is issued
    # pair by pair during window w's first tile.
    head_pairs = 0 if head_ref is None else head_ref.shape[1] // (2 * head_dim)

    @pl.when(step == 0)
    def prologue():
        if pair is not None:
            pl.semaphore_signal(pltpu.get_barrier_semaphore(), 1, **peer)

        def issue(p, _):
            weight_copy(0, p).start(priority=1)

        jax.lax.fori_loop(head_pairs, pairs, issue, None)

    @pl.when(window == 0)
    def prepare_rows():
        qr_rows, rope_rows = qr_ref, rope_rows_ref
        if pair is not None:
            qr_rows, rope_rows = row_pads
            sources = ((qr_rows, qr_ref), (rope_rows, rope_rows_ref))
            for pad_ref, src_ref in sources:
                pad_ref[pl.ds(mine0, own), :] = src_ref[...]
            # No row DMA reaches the mate before it is in this call.
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), 1)
            sends = [
                pltpu.make_async_remote_copy(
                    src_ref,
                    pad_ref.at[pl.ds(mine0, own)],
                    row_send.at[i],
                    row_recv.at[i],
                    **peer,
                )
                for i, (pad_ref, src_ref) in enumerate(sources)
            ]
            for send in sends:
                send.start()
            for send in sends:
                send.wait_send()
                send.wait_recv()  # the mate's same-size rows, into ours
        elif real_rows is not None:
            # Zero the tile's rows past the real tokens, as the wrapper's pad would.
            qr_rows, rope_rows = row_pads
            for pad_ref, src_ref in ((qr_rows, qr_ref), (rope_rows, rope_rows_ref)):
                pad_ref[:real_rows, :] = src_ref[...]
                pad_ref[real_rows:, :] = jnp.zeros(
                    (tb - real_rows, pad_ref.shape[1]), pad_ref.dtype
                )

        def quantize_fragment(fragment, _):
            start = pl.multiple_of(fragment * quant_fragment, quant_fragment)
            rows = pl.ds(start, quant_fragment)
            cached = pl.ds(token_start + start, quant_fragment)
            encoded, scale = _quantize_rows(qr_rows[rows, :])
            encoded_ref[cached, :] = encoded
            row_scale_ref[cached, :] = scale

        jax.lax.fori_loop(0, tb // quant_fragment, quantize_fragment, None)
        cos_lanes, sin_lanes = _cos_sin_lanes(
            rope_rows[...], rotary_dim=64, inverse=False
        )
        coeff_ref[0, pl.ds(token_start, tb), :] = cos_lanes
        coeff_ref[1, pl.ds(token_start, tb), :] = sin_lanes * jnp.where(
            jnp.arange(_LANE) % 2 == 0, -1.0, 1.0
        )

    def copy(g, size=tb, row0=0):
        """Output DMA of rows [row0, row0 + size) of global pair g (dst matters for start)."""
        t, q = g // pairs, g % pairs
        start = pl.multiple_of(token_offset + (t % tiles) * tb, _ROW_ALIGN) + row0
        return pltpu.make_async_copy(
            obuf_ref.at[g % slots, pl.ds(row0, size)],
            out_words.at[pl.ds(start, size), (t // tiles) * pairs + q, :],
            sems.at[g % slots],
        )

    # A ragged last tile copies its whole 8-row tiles, then the remainder from a
    # tile boundary: a single DMA of more than 8 rows that is not a multiple of 8
    # does not compile (Mosaic), one of fewer than 8 from a tile start does.
    whole = last_rows // 8 * 8
    last_parts = [(0, last_rows)]
    if last_rows % 8 and whole:
        last_parts = [(0, whole), (whole, last_rows - whole)]

    def dma(g, action):
        """Start or wait pair g's output DMA (a ragged last tile copies fewer rows)."""
        if pair is not None:
            for h in (0, 1):

                @pl.when(half == h)
                def _(h=h):
                    for row0, size in pair_parts:
                        local = pair_local(g, row0, size, h)
                        remote = pair_remote(g, row0, size, h)
                        if action == "start":
                            local.start()
                            remote.start()
                        else:
                            local.wait()
                            remote.wait_send()

            return
        if last_rows == tb:
            getattr(copy(g), action)()
            return
        last = (g // pairs) % tiles == tiles - 1

        @pl.when(last)
        def _():
            for row0, size in last_parts:
                getattr(copy(g, size, row0), action)()

        @pl.when(jnp.logical_not(last))
        def _():
            getattr(copy(g), action)()

    def reclaim(*targets):
        """Wait for the DMAs that last used the slots of pairs ``targets``."""
        for g in targets:

            @pl.when(g - slots >= 0)
            def _(g=g):
                dma(g - slots, "wait")

    def matmul(pair, parity):
        """FP32 products of this step's head pair into its parity buffer."""

        # Later tiles of a window find its weights already resident.
        @pl.when(tile == 0)
        def _():
            @pl.when(window + 1 < windows)
            def _():
                weight_copy(window + 1, pair).start(priority=1)

            if head_ref is None:
                weight_copy(window, pair).wait()
            else:
                streamed = jnp.logical_or(window > 0, pair >= head_pairs)
                pl.when(streamed)(weight_copy(window, pair).wait)

        tokens = pl.ds(token_start, tb)

        def project(weights):
            for half in range(2):
                products[parity][half] = jnp.dot(
                    encoded_ref[tokens, :],
                    weights[:, pl.ds(half * head_dim, head_dim)],
                    preferred_element_type=jnp.float32,
                )

        if head_ref is None:
            project(weight_ref.at[window % 2, pair])
        else:
            resident = jnp.logical_and(window == 0, pair < head_pairs)
            columns = pl.ds(
                pl.multiple_of(
                    jnp.minimum(pair, head_pairs - 1) * 2 * head_dim, 2 * head_dim
                ),
                2 * head_dim,
            )
            pl.when(resident)(lambda: project(head_ref.at[:, columns]))
            pl.when(jnp.logical_not(resident))(
                lambda: project(weight_ref.at[window % 2, pair])
            )

    def post(g, parity):
        """Scale, round, rotate and pack global pair g, then start its DMA."""
        valid = g >= 0
        g = jnp.maximum(g, 0)  # step 0's "previous pair": compute on safe rows
        t, q = g // pairs, g % pairs
        rows0 = pl.multiple_of((t % tiles) * tb, _ROW_ALIGN)
        head0 = ((t // tiles) * pairs + q) * 2
        slot = g % slots
        source = products[parity]
        for f in range(tb // post_fragment):
            local = pl.ds(f * post_fragment, post_fragment)
            tokens = pl.ds(rows0 + f * post_fragment, post_fragment)
            halves = []
            for half in range(2):
                columns = pl.ds(
                    pl.multiple_of((head_offset + head0 + half) * head_dim, head_dim),
                    head_dim,
                )
                projected = source[half, local, :] * row_scale_ref[tokens, :]
                projected = (projected * scale_ref[columns][None, :]).astype(
                    jnp.bfloat16
                )
                tail = projected[:, -_LANE:].astype(jnp.float32)
                partner = _lane_gather(tail, jnp.arange(_LANE) ^ 1)
                rotated = (
                    tail * coeff_ref[0, tokens, :] + partner * coeff_ref[1, tokens, :]
                ).astype(jnp.bfloat16)
                halves.append(
                    (
                        projected[:, :-_LANE].astype(jnp.float32),
                        rotated.astype(jnp.float32),
                    )
                )
            (low_plain, low_tail), (high_plain, high_tail) = halves
            # Values are already BF16-rounded, so the FP32->BF16 pack is exact.
            obuf_ref[slot, local, pl.ds(0, tail_start)] = pltpu.pack_elementwise(
                [low_plain, high_plain], packed_dtype=jnp.bfloat16
            )
            obuf_ref[slot, local, pl.ds(tail_start, _LANE)] = pltpu.pack_elementwise(
                [low_tail, high_tail], packed_dtype=jnp.bfloat16
            )

        @pl.when(valid)
        def _():
            dma(g, "start")

    first = step * pairs  # global index of this step's pair 0

    # Prologue: pair 0's matmul beside the previous step's last (odd) pair.
    reclaim(first - 1)
    matmul(0, 0)
    post(first - 1, 1)

    def body(k, _):
        odd = 2 * k + 1
        reclaim(first + odd - 1, first + odd)
        matmul(odd, 1)  # beside the even pair before it
        post(first + odd - 1, 0)
        matmul(odd + 1, 0)  # beside the odd pair
        post(first + odd, 1)

    jax.lax.fori_loop(0, (pairs - 2) // 2, body, None)
    reclaim(first + pairs - 2)
    matmul(pairs - 1, 1)
    post(first + pairs - 2, 0)

    @pl.when(step == windows * tiles - 1)
    def finish():
        reclaim(last)
        post(last, 1)
        for back in range(slots):
            dma(last - back, "wait")
        if pair is not None:
            # The mate's head pairs for this core's rows, into this output.
            for g in range(total):
                for row0, size in pair_parts:
                    pair_remote(g, row0, size, 0).wait_recv()


def vmem_bytes(
    config: QBRopeConfig,
    segment,
    rank,
    heads,
    head_dim=512,
    width=None,
    row_pads=False,
):
    """Upper estimate of one segment call's VMEM (lane/sublane padding included);
    ``row_pads``: the call zero-pads its rows in VMEM scratch."""
    tb, hb = config.token_block, config.head_block
    resident = segment * (rank + 4 * _LANE + 2 * 4 * _LANE)  # FP8 qr, row scale, coeff
    weights = 2 * rank * hb * head_dim  # FP8 window, double-buffered
    qr_tiles = 2 * tb * rank * 2
    products = 2 * 2 * tb * head_dim * 4
    out_slots = config.output_slots * tb * head_dim * 4
    rope_rows = 2 * tb * _LANE * 4  # double-buffered input tile
    scales = (width or heads * head_dim) * 4
    pads = tb * (rank * 2 + _LANE * 4) if row_pads else 0
    return (
        resident + weights + qr_tiles + products + out_slots + rope_rows + scales + pads
    )


def _largest_divisor(n, cap, multiple):
    for d in range(min(n, cap) // multiple * multiple, 0, -multiple):
        if n % d == 0:
            return d
    return None


def default_config(tokens: int, rank: int, heads: int) -> QBRopeConfig:
    """Shape-derived block sizes; ``tokens`` must already be a multiple of 32."""
    tb = tokens if tokens <= 512 else _largest_divisor(tokens, 512, _ROW_ALIGN)
    quant_fragment = _largest_divisor(tb or 0, 64, _ROW_ALIGN)
    assert tb is not None and quant_fragment is not None  # 32 always divides
    hb = next(h for h in (16, 8, 4) if heads % h == 0)
    while hb > 4 and heads // hb * (tokens // tb) < 2:
        hb //= 2
    pairs_total = heads // 2 * (tokens // tb)
    return QBRopeConfig(
        token_block=tb,
        head_block=hb,
        output_slots=max(2, min(8, pairs_total)),
        quant_fragment=quant_fragment,
        post_fragment=32,
    )


def select_config(tokens: int, rank: int, width: int, heads: int) -> QBRopeConfig:
    tuned = QB_ROPE_TUNING.get((get_tpu_generation(), tokens, rank, width))
    return tuned or default_config(tokens, rank, heads)


def check_config(config: QBRopeConfig, segment: int, heads: int) -> None:
    tb, hb = config.token_block, config.head_block
    problems = []
    if tb <= 0 or tb % _ROW_ALIGN or segment % tb:
        problems.append(f"token_block {tb} must be a multiple of 32 dividing {segment}")
    if config.post_fragment % 8 or tb % config.post_fragment:
        problems.append("post_fragment must be a multiple of 8 dividing token_block")
    if config.quant_fragment % _ROW_ALIGN or tb % config.quant_fragment:
        problems.append("quant_fragment must be a multiple of 32 dividing token_block")
    if hb <= 0 or heads % hb or hb % 4:
        problems.append(f"head_block {hb} must be a multiple of 4 dividing {heads}")
    steps = heads // max(hb, 1) * (segment // max(tb, 1))
    if steps < 2:
        problems.append("the grid needs at least two steps")
    if not 2 <= config.output_slots <= steps * hb // 2:
        problems.append("output_slots must cover 2..total head pairs")
    if problems:
        raise ValueError("Invalid QBRopeConfig: " + "; ".join(problems))


def _segment_tokens(config, tokens, rank, heads, head_dim, width=None):
    if config.segment_tokens is not None:
        if tokens % config.segment_tokens or config.segment_tokens % config.token_block:
            raise ValueError(
                "segment_tokens must divide tokens and be tiled by token_block"
            )
        return config.segment_tokens
    segment = tokens
    while (
        vmem_bytes(config, segment, rank, heads, head_dim, width)
        > config.vmem_limit_bytes
    ):
        smaller = _largest_divisor(
            tokens, segment - config.token_block, config.token_block
        )
        if smaller is None:
            raise ValueError("No token segment fits the VMEM limit; lower token_block")
        segment = smaller
    return segment


def _segment_call(
    qr,
    weight,
    weight_scale,
    rope_rows,
    out,
    *,
    config,
    offset,
    segment,
    head_dim,
    out_tokens,
    heads=None,
    head_offset=None,
    real_rows=None,
    head=None,
    pair_ids=None,
    pair_real=None,
):
    """``real_rows``: ``qr`` / ``rope_rows`` hold that many rows of one tile, zero-padded
    to it in VMEM. ``head``: window 0's first weight columns, read from VMEM.
    ``pair_ids`` ([2] i32: chip-mate, half) / ``pair_real``: the fused chip-pair
    split (``_qb_rope_kernel``'s ``pair``): ``qr`` holds this core's 16 rows, the
    one 32-row tile both cores' rows, the output [pair_real, 2 * heads, head_dim]."""
    tokens, rank = qr.shape
    heads = heads or weight.shape[1] // head_dim
    tb, hb = config.token_block, config.head_block
    tiles, first_tile = segment // tb, offset // tb
    last_tile = first_tile + tiles - 1
    rotary_dim = rope_rows.shape[1]

    # Row inputs are only read in the first window; keep their block index
    # fixed afterwards so the pipeline does not fetch them again.
    def rows(h, t, *_):
        return (jnp.where(h == 0, first_tile + t, last_tile), 0)

    once = pl.Buffered(buffer_count=1)
    row_block = tb if real_rows is None else real_rows
    if pair_ids is not None:
        if tiles != 1 or offset or out is not None or tb != 2 * tokens:
            raise ValueError("the fused chip pair needs one tile of both cores' rows")
        row_block = tokens
    in_specs = [
        pl.BlockSpec((row_block, rank), rows),
        pl.BlockSpec(memory_space=pltpu.HBM),  # streamed per head pair
        # The previous step's last pair may belong to the previous window.
        pl.BlockSpec(weight_scale.shape, lambda h, t, *_: (0,), once),
        pl.BlockSpec((row_block, rotary_dim), rows),
    ]
    row_pads = (
        ()
        if real_rows is None and pair_ids is None
        else (
            pltpu.VMEM((tb, rank), qr.dtype),
            pltpu.VMEM((tb, rotary_dim), rope_rows.dtype),
        )
    )
    operands = [qr, weight, weight_scale, rope_rows]
    vmem_limit = config.vmem_limit_bytes
    out_shape = jax.ShapeDtypeStruct((out_tokens, heads, head_dim), jnp.bfloat16)
    if head is not None:
        in_specs.append(pl.BlockSpec(head.shape, lambda h, t, *_: (0, 0), once))
        operands.append(head)
        # XLA stages the head into VMEM ahead of the call only if it fits beside
        # the call's scoped VMEM, so ask for what the call needs.
        vmem_limit = min(
            vmem_limit - head.size * head.dtype.itemsize,
            vmem_bytes(
                config,
                segment,
                rank,
                heads,
                head_dim,
                weight.shape[1],
                real_rows is not None or pair_ids is not None,
            )
            + _VMEM_MARGIN,
        )
        # The output DMAs address a u32 head-pair view of an HBM buffer; with the
        # smaller scoped VMEM, XLA could otherwise place the output in VMEM.
        out_shape = pltpu.HBM((out_tokens, heads, head_dim), jnp.bfloat16)
    aliases = {}
    prefetch = 0 if head_offset is None and pair_ids is None else 1
    pair_scratch = ()
    collective = {}
    if pair_ids is not None:
        from sglang_tpu.kernels.chip_pair import CHIP_PAIR_COLLECTIVE_ID

        pair_scratch = (
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((config.output_slots,)),
            pltpu.SemaphoreType.DMA,
        )
        # The output DMAs address a u32 view of an HBM buffer: keep it in HBM.
        out_shape = pltpu.HBM((pair_real, 2 * heads, head_dim), jnp.bfloat16)
        collective = dict(collective_id=CHIP_PAIR_COLLECTIVE_ID)
    if out is not None:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        operands.append(out)
        aliases = {len(operands) - 1 + prefetch: 0}
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=prefetch,
        grid=(heads // hb, tiles),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((segment, rank), jnp.float8_e4m3fn),
            pltpu.VMEM((segment, 1), jnp.float32),
            pltpu.VMEM((2, segment, _LANE), jnp.float32),
            pltpu.VMEM((2, tb, head_dim), jnp.float32),
            pltpu.VMEM((2, tb, head_dim), jnp.float32),
            pltpu.VMEM((config.output_slots, tb, head_dim), jnp.uint32),
            pltpu.SemaphoreType.DMA((config.output_slots,)),
            pltpu.VMEM((2, hb // 2, rank, 2 * head_dim), weight.dtype),
            pltpu.SemaphoreType.DMA((2, hb // 2)),
            *row_pads,
            *pair_scratch,
        ),
    )
    last_rows = min(tb, out_tokens - (offset + segment - tb))
    kernel = functools.partial(
        _qb_rope_kernel,
        head_dim=head_dim,
        tb=tb,
        pairs=hb // 2,
        quant_fragment=config.quant_fragment,
        post_fragment=config.post_fragment,
        token_offset=offset,
        aliased=out is not None,
        last_rows=last_rows,
        real_rows=real_rows,
        resident_head=head is not None,
    )
    if pair_ids is not None:
        inner = kernel
        own, total = tokens, heads // 2

        def kernel(scalars, *refs):
            inner(
                *refs,
                head_offset=scalars[0],
                pair=(scalars[1], scalars[2], own, pair_real, total),
            )

        ids = jnp.asarray(pair_ids, jnp.int32).reshape(2)
        operands = [jnp.stack([ids[1] * heads, ids[0], ids[1]])] + operands
    elif head_offset is not None:
        inner = kernel

        def kernel(offset_ref, *refs):
            inner(*refs, head_offset=offset_ref[0])

        operands = [jnp.asarray(head_offset, jnp.int32).reshape(1)] + operands
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=out_shape,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit,
            **collective,
        ),
        name=f"qb_rope_t{tb}_h{hb}_s{config.output_slots}"
        + ("_pair" if pair_ids is not None else ""),
    )(*operands)


def fused_qb_rope(
    qr: jax.Array,
    weight: jax.Array,
    weight_scale: jax.Array,
    rope_rows: jax.Array,
    *,
    head_dim: int = 512,
    config: QBRopeConfig | None = None,
    exact_rows: bool = False,
    any_rows: bool = False,
    heads: int | None = None,
    head_offset: jax.Array | None = None,
    head: jax.Array | None = None,
    pair_ids: jax.Array | None = None,
    pair_real: int | None = None,
    pair_flat: bool = False,
) -> jax.Array:
    """Return BF16 Q[tokens, heads, head_dim] for normalized BF16 ``qr``.

    ``weight`` is FP8 ``[rank, heads*head_dim]`` in the canonical (k, n)
    layout with one FP32 scale per column. ``rope_rows`` is the per-step
    ``[tokens, rotary_dim]`` FP32 rows of the model's
    packed cos/sin cache. Token counts that are not a multiple of 32 are
    zero-padded internally; ``exact_rows`` writes only the real rows instead of
    slicing a padded result (same values, one copy fewer). Without ``any_rows``
    that needs a multiple of 8 tokens; with it, a ragged last tile copies its
    whole 8-row tiles and then the remainder, so every token count is exact.

    ``heads`` / ``head_offset`` (chip-pair split): project only ``heads`` (even)
    heads starting at the traced head index ``head_offset`` (even: the weight
    stream moves head pairs) of the full ``weight``
    and ``weight_scale``, with no copy of either; each output column is the same
    full-K dot, scale and RoPE as in the whole projection.

    ``head`` (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD) is a copy of the projected
    heads' first ``head_columns(...)`` weight columns (from ``head_offset``). A
    one-tile call of at most ``RESIDENT_WEIGHT_MAX_TOKENS`` rows reads them as a
    VMEM input, which XLA can stage while earlier ops run, instead of starting
    with their weight DMAs; such a call also zero-pads 16-row-aligned rows in VMEM
    instead of an XLA pad. Other calls ignore ``head``. Same values either way.
    """
    _check_projection_shapes(qr, weight, weight_scale)
    if head_dim <= 0 or weight.shape[1] % head_dim or head_dim % _LANE:
        raise ValueError("Q-B output width must be a multiple of a 128-lane head")
    if pair_ids is not None:
        return _fused_pair(
            qr,
            weight,
            weight_scale,
            rope_rows,
            pair_ids,
            pair_real,
            head_dim,
            config,
            head,
            **({"flat": True} if pair_flat else {}),
        )
    tokens, rank = qr.shape
    if rope_rows.shape != (tokens, 64) or rope_rows.dtype != jnp.float32:
        raise ValueError("Expected one FP32 row of 64 rotary coefficients per token")
    width = weight.shape[1]
    if heads is not None and not (0 < heads <= width // head_dim and heads % 2 == 0):
        raise ValueError("heads must be an even count within the weight's heads")
    heads = heads or width // head_dim
    if (head_offset is None) != (heads == width // head_dim):
        raise ValueError("a head subset needs head_offset, and head_offset a subset")
    padded = -(-tokens // _ROW_ALIGN) * _ROW_ALIGN
    if config is None:
        config = select_config(padded, rank, heads * head_dim, heads)
    segment = _segment_tokens(config, padded, rank, heads, head_dim, width)
    check_config(config, segment, heads)
    one_tile = config.token_block == segment == padded
    resident = head is not None
    if head is not None:
        _check_head(head, weight, heads * head_dim, head_dim)
        resident = (
            one_tile
            and padded <= RESIDENT_WEIGHT_MAX_TOKENS
            and config.head_block * head_dim >= head.shape[1]
        )
        _log_resident_head(tokens, heads, resident)
        if not resident:
            head = None
    # A resident-head call pads its one tile's rows in VMEM (BF16 tiles: 16 rows);
    # with QB_ROPE_VMEM_ROW_PAD any one-tile call does (T144: no XLA pads to 160).
    real_rows = None
    if padded != tokens:
        in_vmem = head is not None or (one_tile and _vmem_row_pad())
        if in_vmem and tokens % _BF16_ROW_TILE == 0:
            real_rows = tokens
        else:
            qr = jnp.pad(qr, ((0, padded - tokens), (0, 0)))
            rope_rows = jnp.pad(rope_rows, ((0, padded - tokens), (0, 0)))
    weight_scale = weight_scale.reshape(-1)
    # Output DMAs move whole (8, 128) tiles of rows, unless any_rows
    # (SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS) lets the last DMA copy a partial tile.
    out_tokens = tokens if exact_rows and (tokens % 8 == 0 or any_rows) else padded
    if exact_rows and any_rows and tokens % 8:
        _log_any_rows(tokens)
    out = None
    for offset in range(0, padded, segment):
        out = _segment_call(
            qr,
            weight,
            weight_scale,
            rope_rows,
            out,
            config=config,
            offset=offset,
            segment=segment,
            head_dim=head_dim,
            out_tokens=out_tokens,
            heads=heads,
            head_offset=head_offset,
            real_rows=real_rows,
            head=head,
        )
    assert out is not None
    return out if out_tokens == tokens else out[:tokens]


# Rows per core of the fused chip pair: a multiple of PAIR_OWN_ROWS up to
# PAIR_OWN_ROWS_MAX (the pair tile, twice that, stays one token tile in VMEM).
PAIR_OWN_ROWS = 16
PAIR_OWN_ROWS_MAX = 112


def _fused_pair(
    qr,
    weight,
    weight_scale,
    rope_rows,
    pair_ids,
    real,
    head_dim,
    config,
    head=None,
    flat=False,
):
    """The fused chip-pair split (``fused_qb_rope(pair_ids=, pair_real=)``):
    ``qr`` / ``rope_rows`` are this core's rows zero-padded to 16, ``real`` <= 16 of
    them real; each core projects its half of the heads (``pair_ids[1]``) of both
    cores' rows and the result is this core's [real, all heads, head_dim], as
    ``chip_pair.pair_gather_rows`` + ``fused_qb_rope(heads=half)`` +
    ``chip_pair.pair_swap_columns`` + ``[:real]`` would give, bit for bit."""
    tokens, rank = qr.shape
    width = weight.shape[1]
    all_heads = width // head_dim
    if isinstance(real, bool) or not isinstance(real, int):
        raise ValueError("the fused chip pair needs pair_real, the real row count")
    if (
        tokens % PAIR_OWN_ROWS
        or not PAIR_OWN_ROWS <= tokens <= PAIR_OWN_ROWS_MAX
        or not 0 < real <= tokens
        or all_heads % 4
    ):
        raise ValueError(
            f"the fused chip pair takes a multiple of {PAIR_OWN_ROWS} rows per core "
            f"up to {PAIR_OWN_ROWS_MAX}, an even head half"
        )
    if rope_rows.shape != (tokens, 64) or rope_rows.dtype != jnp.float32:
        raise ValueError("Expected one FP32 row of 64 rotary coefficients per token")
    heads = all_heads // 2
    both = 2 * tokens
    if config is None:
        config = select_config(both, rank, heads * head_dim, heads)
    segment = _segment_tokens(config, both, rank, heads, head_dim, width)
    check_config(config, segment, heads)
    if not config.token_block == segment == both:
        raise ValueError("the fused chip pair needs one 32-row token tile")
    if head is not None:
        # This half's resident-head copy (qb_rope_head), read for window 0's first
        # head pairs as in the per-rank call; an unusable head is ignored.
        _check_head(head, weight, heads * head_dim, head_dim)
        resident = both <= RESIDENT_WEIGHT_MAX_TOKENS and (
            config.head_block * head_dim >= head.shape[1]
        )
        _log_resident_head(real, heads, resident)
        if not resident:
            head = None
    if flat:
        return _fused_pair_flat(
            qr,
            weight,
            weight_scale.reshape(-1),
            rope_rows,
            pair_ids,
            real,
            head_dim,
            config,
            head,
        )
    return _segment_call(
        qr,
        weight,
        weight_scale.reshape(-1),
        rope_rows,
        None,
        config=config,
        offset=0,
        segment=segment,
        head_dim=head_dim,
        out_tokens=both,
        heads=heads,
        pair_ids=pair_ids,
        pair_real=real,
        head=head,
    )


def _qb_rope_pair_flat_kernel(
    scalars_ref,  # SMEM [3] i32: this half's first head, the chip-mate, this half
    qr_ref,  # VMEM [own, rank] bf16: this core's rows, zero past real
    weight_hbm,  # HBM [rank, all heads * head_dim] fp8
    scale_ref,  # VMEM [all heads * head_dim] f32
    rope_ref,  # VMEM [own, 64] f32
    *refs,
    head_dim,
    pairs,
    staged,
    quant_fragment,
    real,
):
    """``_qb_rope_kernel``'s fused chip pair (``pair``) for its one 32-row tile, as
    one grid-less call (SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT
    434e0e4802): every head pair's dots run beside the previous pair's epilogue
    in one branch-free loop body; the loops split where the weights' source
    (resident head -> streamed) and the output-slot reuse change. The
    arithmetic, the row exchange and the output DMAs are ``_qb_rope_kernel``'s."""
    head_ref = None
    if staged:
        head_ref, *refs = refs
    (
        out_hbm,  # HBM [real, all heads, head_dim] bf16
        encoded_ref,  # [2 own, rank] fp8
        row_scale_ref,  # [2 own, 1] f32
        coeff_ref,  # [2, 2 own, 128] f32
        products_ref,  # [2, 2, 2 own, head_dim] f32: [parity, head of the pair]
        obuf_ref,  # [slots, 2 own, head_dim] u32
        weight_ref,  # [pairs - staged, rank, 2 head_dim] fp8: the streamed pairs
        qr_pad,  # [2 own, rank] bf16
        rope_pad,  # [2 own, 64] f32
        weight_sems,  # DMA [pairs - staged]
        out_sems,  # DMA [slots]
        row_send,  # DMA [2]
        row_recv,  # DMA [2]
        out_send,  # DMA [slots]
        out_recv,  # DMA
    ) = refs
    own = qr_ref.shape[0]
    slots = obuf_ref.shape[0]
    tail_start = head_dim - _LANE
    head_offset, mate, half = scalars_ref[0], scalars_ref[1], scalars_ref[2]
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine0 = pl.multiple_of(half * own, own)
    out_words = out_hbm.bitcast(jnp.uint32)  # [real, all heads / 2, head_dim]
    pair_parts = [(0, real)]
    if real > 8 and real % 8:
        pair_parts = [(0, real // 8 * 8), (real // 8 * 8, real % 8)]

    def weight_copy(p):
        columns = pl.ds(
            pl.multiple_of((head_offset + 2 * p) * head_dim, 2 * head_dim),
            2 * head_dim,
        )
        return pltpu.make_async_copy(
            weight_hbm.at[:, columns],
            weight_ref.at[p - staged],
            weight_sems.at[p - staged],
        )

    # As _qb_rope_kernel's pair_local / pair_remote: a ragged row slice of the
    # output buffer needs a static start, so each is built for a static half.
    def pair_local(p, row0, size, h):
        slot = p % slots
        return pltpu.make_async_copy(
            obuf_ref.at[slot, pl.ds(h * own + row0, size)],
            out_words.at[pl.ds(row0, size), head_offset // 2 + p, :],
            out_sems.at[slot],
        )

    def pair_remote(p, row0, size, h):
        slot = p % slots
        return pltpu.make_async_remote_copy(
            obuf_ref.at[slot, pl.ds((1 - h) * own + row0, size)],
            out_words.at[pl.ds(row0, size), head_offset // 2 + p, :],
            out_send.at[slot],
            out_recv,
            **peer,
        )

    def dma(p, action):
        for h in (0, 1):

            @pl.when(half == h)
            def _(h=h):
                for row0, size in pair_parts:
                    local = pair_local(p, row0, size, h)
                    remote = pair_remote(p, row0, size, h)
                    if action == "start":
                        local.start()
                        remote.start()
                    else:
                        local.wait()
                        remote.wait_send()

    pl.semaphore_signal(pltpu.get_barrier_semaphore(), 1, **peer)
    # Weights stream on their own DMA priority, so row loads and output copies
    # (priority 0) never queue behind them.
    for p in range(staged, pairs):
        weight_copy(p).start(priority=1)

    sources = ((qr_pad, qr_ref), (rope_pad, rope_ref))
    for pad_ref, src_ref in sources:
        pad_ref[pl.ds(mine0, own), :] = src_ref[...]
    # No row DMA reaches the mate before it is in this call.
    pl.semaphore_wait(pltpu.get_barrier_semaphore(), 1)
    sends = [
        pltpu.make_async_remote_copy(
            src_ref,
            pad_ref.at[pl.ds(mine0, own)],
            row_send.at[i],
            row_recv.at[i],
            **peer,
        )
        for i, (pad_ref, src_ref) in enumerate(sources)
    ]
    for send in sends:
        send.start()
    for send in sends:
        send.wait_send()
        send.wait_recv()  # the mate's same-size rows, into ours

    rows = 2 * own
    for start in range(0, rows, quant_fragment):
        fragment = pl.ds(start, quant_fragment)
        encoded, scale = _quantize_rows(qr_pad[fragment, :])
        encoded_ref[fragment, :] = encoded
        row_scale_ref[fragment, :] = scale
    cos_lanes, sin_lanes = _cos_sin_lanes(rope_pad[...], rotary_dim=64, inverse=False)
    coeff_ref[0] = cos_lanes
    coeff_ref[1] = sin_lanes * jnp.where(jnp.arange(_LANE) % 2 == 0, -1.0, 1.0)

    def matmul(p, streamed):
        if streamed:
            weight_copy(p).wait()
            weights = weight_ref.at[p - staged]
        else:
            columns = pl.multiple_of(p * 2 * head_dim, 2 * head_dim)
            weights = head_ref.at[:, pl.ds(columns, 2 * head_dim)]
        for h in range(2):
            products_ref[p % 2, h] = jnp.dot(
                encoded_ref[...],
                weights[:, pl.ds(h * head_dim, head_dim)],
                preferred_element_type=jnp.float32,
            )

    def post(p):
        """Scale, round, rotate and pack pair p, then start its DMAs."""
        head0 = 2 * p
        halves = []
        for h in range(2):
            columns = pl.ds(
                pl.multiple_of((head_offset + head0 + h) * head_dim, head_dim),
                head_dim,
            )
            projected = products_ref[p % 2, h] * row_scale_ref[...]
            projected = (projected * scale_ref[columns][None, :]).astype(jnp.bfloat16)
            tail = projected[:, -_LANE:].astype(jnp.float32)
            partner = _lane_gather(tail, jnp.arange(_LANE) ^ 1)
            rotated = (tail * coeff_ref[0] + partner * coeff_ref[1]).astype(
                jnp.bfloat16
            )
            halves.append(
                (projected[:, :-_LANE].astype(jnp.float32), rotated.astype(jnp.float32))
            )
        (low_plain, low_tail), (high_plain, high_tail) = halves
        # Values are already BF16-rounded, so the FP32->BF16 pack is exact.
        slot = p % slots
        obuf_ref[slot, :, pl.ds(0, tail_start)] = pltpu.pack_elementwise(
            [low_plain, high_plain], packed_dtype=jnp.bfloat16
        )
        obuf_ref[slot, :, pl.ds(tail_start, _LANE)] = pltpu.pack_elementwise(
            [low_tail, high_tail], packed_dtype=jnp.bfloat16
        )
        dma(p, "start")

    def steps(first, last, streamed, reuse):
        """Pairs [first, last): each one's dots beside the previous pair's
        epilogue; ``reuse``: the previous pair's slot was used before."""

        def step(p, _):
            if reuse:
                dma(p - 1 - slots, "wait")
            matmul(p, streamed)
            post(p - 1)

        if first < last:
            jax.lax.fori_loop(first, last, step, None)

    matmul(0, staged == 0)
    steps(1, staged, False, False)
    steps(max(staged, 1), slots + 1, True, False)
    steps(slots + 1, pairs, True, True)
    if pairs - 1 >= slots:
        dma(pairs - 1 - slots, "wait")
    post(pairs - 1)
    for p in range(max(pairs - slots, 0), pairs):
        dma(p, "wait")
    # The mate's head pairs for this core's rows, into this output.
    for p in range(pairs):
        for row0, size in pair_parts:
            pair_remote(p, row0, size, 0).wait_recv()


def _fused_pair_flat(
    qr, weight, weight_scale, rope_rows, pair_ids, real, head_dim, config, head
):
    """``_fused_pair`` as one grid-less ``_qb_rope_pair_flat_kernel`` call; same
    values, bit for bit."""
    from sglang_tpu.kernels.chip_pair import CHIP_PAIR_COLLECTIVE_ID

    own, rank = qr.shape
    width = weight.shape[1]
    heads = width // head_dim // 2  # this half's
    pairs = heads // 2
    staged = 0 if head is None else head.shape[1] // (2 * head_dim)
    assert (head is None) == (staged == 0), "a head holds at least one pair"
    slots = config.output_slots
    if not (staged <= slots < pairs and (2 * own) % config.quant_fragment == 0):
        raise ValueError("the flat chip pair needs staged <= output_slots < pairs")
    rows = 2 * own
    dma = pltpu.SemaphoreType.DMA
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    scratch = (
        pltpu.VMEM((rows, rank), jnp.float8_e4m3fn),
        pltpu.VMEM((rows, 1), jnp.float32),
        pltpu.VMEM((2, rows, _LANE), jnp.float32),
        pltpu.VMEM((2, 2, rows, head_dim), jnp.float32),
        pltpu.VMEM((slots, rows, head_dim), jnp.uint32),
        pltpu.VMEM((pairs - staged, rank, 2 * head_dim), weight.dtype),
        pltpu.VMEM((rows, rank), qr.dtype),
        pltpu.VMEM((rows, rope_rows.shape[1]), rope_rows.dtype),
        dma((pairs - staged,)),
        dma((slots,)),
        dma((2,)),
        dma((2,)),
        dma((slots,)),
        dma,
    )
    # Scratch and VMEM inputs (lane/sublane padding included) plus the margin;
    # the head is staged by XLA beside the call.
    need = (
        (pairs - staged) * rank * 2 * head_dim
        + rows * (rank + 4 * _LANE + 2 * 4 * _LANE)
        + (4 + slots) * rows * head_dim * 4
        + rows * (rank * 2 + _LANE * 4)
        + width * 4  # the scale
        + 2 * own * (rank * 2 + _LANE * 4)  # the qr / rope input blocks
    )
    if need > config.vmem_limit_bytes:
        raise ValueError(
            f"the flat chip pair needs {need} B of VMEM, over the config's "
            f"{config.vmem_limit_bytes}"
        )
    vmem_limit = min(config.vmem_limit_bytes, need + _VMEM_MARGIN)
    operands = [qr, weight, weight_scale, rope_rows]
    in_specs = [vmem, pl.BlockSpec(memory_space=pltpu.HBM), vmem, vmem]
    if head is not None:
        operands.append(head)
        in_specs.append(vmem)
    ids = jnp.asarray(pair_ids, jnp.int32).reshape(2)
    kernel = functools.partial(
        _qb_rope_pair_flat_kernel,
        head_dim=head_dim,
        pairs=pairs,
        staged=staged,
        quant_fragment=config.quant_fragment,
        real=real,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch,
        ),
        out_shape=pltpu.HBM((real, 2 * heads, head_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit, collective_id=CHIP_PAIR_COLLECTIVE_ID
        ),
        name=f"qb_rope_pair_flat_s{slots}_h{staged}",
    )(jnp.stack([ids[1] * heads, ids[0], ids[1]]), *operands)


@functools.cache
def _log_any_rows(tokens: int) -> None:
    # Engagement, once per traced token count (SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS).
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=qb_rope_any_rows tokens=%d used=True", tokens
    )


def head_columns(rank: int, heads: int, head_dim: int = 512) -> int:
    """Width of ``fused_qb_rope``'s ``head`` for ``heads`` projected heads: the
    first head pairs of the one-tile (decode) configuration's first window."""
    window = default_config(_ROW_ALIGN, rank, heads).head_block * head_dim
    return min(window, QB_RESIDENT_HEAD_PAIRS * 2 * head_dim)


def _vmem_row_pad() -> bool:
    """SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD, read when the call traces."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD.get())


def _check_head(head, weight, width, head_dim):
    """``width``: the projected heads' columns (heads * head_dim)."""
    if (
        head.ndim != 2
        or head.shape[0] != weight.shape[0]
        or head.dtype != weight.dtype
        or not 0 < head.shape[1] <= width
        or head.shape[1] % (2 * head_dim)
    ):
        raise ValueError(
            f"head must be a {weight.dtype} [{weight.shape[0]}, k * {2 * head_dim}] "
            "prefix of the projected heads' weight columns"
        )


@functools.cache
def _log_resident_head(tokens: int, heads: int, used: bool) -> None:
    # Engagement, once per traced shape (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD).
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=qb_rope_resident_head tokens=%d heads=%d used=%s",
        tokens,
        heads,
        used,
    )


def _check_projection_shapes(qr, weight, scale):
    """Validate nonempty activations and canonical per-channel FP8 weights."""
    if qr.ndim != 2 or weight.ndim != 2 or qr.shape[0] == 0:
        raise ValueError("Use non-empty rank-2 activations and weights")
    if qr.dtype != jnp.bfloat16 or weight.dtype != jnp.float8_e4m3fn:
        raise ValueError("Use BF16 activations and FP8 E4M3FN weights")
    if qr.shape[1] != weight.shape[0]:
        raise ValueError("Weight input dimension must match the activation width")
    if scale.shape not in ((weight.shape[1],), (1, weight.shape[1])):
        raise ValueError("Use one weight scale per output column")
    if scale.dtype != jnp.float32:
        raise ValueError("Weight scales must be FP32")


def project_q(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    positions: jax.Array,
    table: jax.Array,
) -> jax.Array:
    return fused_qb_rope(
        x, weight, scale.reshape(-1), cos_sin_rows(table, positions), exact_rows=True
    )


def project_q_any_rows(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    positions: jax.Array,
    table: jax.Array,
) -> jax.Array:
    """``project_q`` with exact rows for any token count
    (SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS); registered as its own op."""
    return fused_qb_rope(
        x,
        weight,
        scale.reshape(-1),
        cos_sin_rows(table, positions),
        exact_rows=True,
        any_rows=True,
    )


def project_q_head(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    positions: jax.Array,
    table: jax.Array,
    head: jax.Array,
) -> jax.Array:
    """``project_q`` reading the first head pairs from ``head``
    (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD); registered as its own op."""
    return fused_qb_rope(
        x,
        weight,
        scale.reshape(-1),
        cos_sin_rows(table, positions),
        exact_rows=True,
        head=head,
    )


def project_q_any_rows_head(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    positions: jax.Array,
    table: jax.Array,
    head: jax.Array,
) -> jax.Array:
    """``project_q_any_rows`` with the resident head; registered as its own op."""
    return fused_qb_rope(
        x,
        weight,
        scale.reshape(-1),
        cos_sin_rows(table, positions),
        exact_rows=True,
        any_rows=True,
        head=head,
    )


# SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the four projections above on the forward's
# shared ``rope_rows`` ([T, 64] FP32, ``cos_sin_rows(table, positions)``) instead
# of ``(positions, table)``; each registered as its own op.


def project_q_from_rows(
    x: jax.Array, weight: jax.Array, scale: jax.Array, rows: jax.Array
) -> jax.Array:
    """``project_q(x, weight, scale, positions, table)`` given
    ``rows = cos_sin_rows(table, positions)``."""
    return fused_qb_rope(x, weight, scale.reshape(-1), rows, exact_rows=True)


def project_q_any_rows_from_rows(
    x: jax.Array, weight: jax.Array, scale: jax.Array, rows: jax.Array
) -> jax.Array:
    """``project_q_any_rows`` given the rows."""
    return fused_qb_rope(
        x, weight, scale.reshape(-1), rows, exact_rows=True, any_rows=True
    )


def project_q_head_from_rows(
    x: jax.Array, weight: jax.Array, scale: jax.Array, rows: jax.Array, head: jax.Array
) -> jax.Array:
    """``project_q_head`` given the rows."""
    return fused_qb_rope(x, weight, scale.reshape(-1), rows, exact_rows=True, head=head)


def project_q_any_rows_head_from_rows(
    x: jax.Array, weight: jax.Array, scale: jax.Array, rows: jax.Array, head: jax.Array
) -> jax.Array:
    """``project_q_any_rows_head`` given the rows."""
    return fused_qb_rope(
        x,
        weight,
        scale.reshape(-1),
        rows,
        exact_rows=True,
        any_rows=True,
        head=head,
    )
