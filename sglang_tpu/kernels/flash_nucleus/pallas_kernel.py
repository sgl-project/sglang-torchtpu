# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas TPU LM-head projection + FlashNucleus lane-parallel monoid.

Computes ``x @ W`` and accumulates the 128-lane online softmax + top-``K_lane``
monoid (plus optional shifted Threefry-2x32-20 online Gumbel-max) tile by tile
inside VMEM, avoiding ``[B, V]`` HBM logit materialization.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.typing import DTypeLike

from sglang_tpu.kernels.flash_nucleus.kernel import (
    DEFAULT_K_LANE,
    LANE_WIDTH,
    LOG2E,
    NEG_INF,
    SUBLANE_WIDTH,
    ShardMonoid,
    _apply_logit_postprocess,
)
from sglang_tpu.kernels.sharded_quaternary_sampling import (
    INT32_MAX,
    gumbel_from_uniform,
    threefry2x32_uniform,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

# Keep double-buffered weight DMA tiles within 1/16 of per-core VMEM, and cap
# estimated kernel scratch at 70% so Mosaic retains 30% compiler headroom.
_WEIGHT_TILE_VMEM_DIVISOR = 16
_VMEM_BUDGET_FRACTION = 0.70
_VMEM_LIMIT_FRACTION = 0.875
_DEFAULT_VMEM_BYTES = 64 * 1024 * 1024


def tpu_vmem_capacity_bytes() -> int:
    """Query per-core TPU VMEM capacity (works on live TPU and CPU export)."""
    info = get_tpu_info_or_none()
    if info is None:
        return _DEFAULT_VMEM_BYTES
    return int(info.vmem_capacity_bytes)


def is_pallas_supported(
    hidden_size: int,
    vocab_size: int,
    weight_dtype: DTypeLike,
    *,
    x_dtype: DTypeLike | None = None,
) -> bool:
    """Hard support envelope for the fused Pallas LM-head + monoid kernel."""
    bf16 = jnp.dtype(jnp.bfloat16)
    if jnp.dtype(weight_dtype) != bf16:
        return False
    if x_dtype is not None and jnp.dtype(x_dtype) != bf16:
        return False
    return (
        hidden_size >= LANE_WIDTH
        and hidden_size % LANE_WIDTH == 0
        and vocab_size >= LANE_WIDTH
        and vocab_size % LANE_WIDTH == 0
    )


def _est_vmem_bytes(
    b_m: int,
    b_v: int,
    b_k: int,
    hidden_size: int,
    weight_itemsize: int = 2,
    k_lane: int = DEFAULT_K_LANE,
) -> int:
    """Analytic VMEM estimate for double-buffered tiles, stripes, and monoid scratch."""
    weight_2x = 2 * b_v * b_k * weight_itemsize
    x_2x = 2 * b_m * b_k * weight_itemsize
    # Account for accumulator + partial tile (3D) plus live stripe buffers.
    acc_and_stripes = (4 if b_k < hidden_size else 3) * b_m * b_v * 4
    inv_seed_and_tmp = b_m * LANE_WIDTH * 4 * (6 + 4)
    monoid_scratch = b_m * LANE_WIDTH * 4 * (5 + 2 * k_lane)
    out_2x = 2 * b_m * LANE_WIDTH * 4 * (5 + 2 * k_lane)
    return weight_2x + x_2x + acc_and_stripes + inv_seed_and_tmp + monoid_scratch + out_2x


def select_block_sizes(
    batch_size: int,
    hidden_size: int,
    vocab_size: int,
    weight_itemsize: int = 2,
    k_lane: int = DEFAULT_K_LANE,
    vmem_capacity_bytes: int | None = None,
) -> tuple[int, int, int]:
    """Derive ``(b_m, b_v, b_k)`` from shapes and per-core VMEM capacity."""
    vmem_bytes = (
        _DEFAULT_VMEM_BYTES if vmem_capacity_bytes is None else vmem_capacity_bytes
    )
    max_weight_tile_bytes = max(
        LANE_WIDTH * LANE_WIDTH * weight_itemsize,
        vmem_bytes // _WEIGHT_TILE_VMEM_DIVISOR,
    )
    b_v = LANE_WIDTH
    for cand_bv in (1024, 512, 256, 128):
        if vocab_size % cand_bv == 0:
            b_v = cand_bv
            break

    max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (b_v * weight_itemsize))
    b_k = LANE_WIDTH
    k_units = hidden_size // LANE_WIDTH
    for u in range(min(k_units, max_bk // LANE_WIDTH), 0, -1):
        if k_units % u == 0:
            b_k = u * LANE_WIDTH
            break

    # Prefer b_v=512 if b_v=1024 forced a tiny b_k (< 512) while 512 gives >= 2x b_k.
    if b_v == 1024 and b_k < 512 and vocab_size % 512 == 0:
        alt_max_bk = max(LANE_WIDTH, max_weight_tile_bytes // (512 * weight_itemsize))
        for u in range(min(k_units, alt_max_bk // LANE_WIDTH), 0, -1):
            if k_units % u == 0:
                if u * LANE_WIDTH >= 2 * b_k:
                    b_v = 512
                    b_k = u * LANE_WIDTH
                break

    vmem_budget = int(vmem_bytes * _VMEM_BUDGET_FRACTION)
    max_needed = max(SUBLANE_WIDTH, ((batch_size + 7) // 8) * 8)
    max_fit_bm = SUBLANE_WIDTH
    for cand_bm in (512, 256, 128, 64, 32, 16, 8):
        if (
            _est_vmem_bytes(cand_bm, b_v, b_k, hidden_size, weight_itemsize, k_lane)
            <= vmem_budget
        ):
            max_fit_bm = cand_bm
            break

    if max_needed <= max_fit_bm:
        b_m = max_needed
    else:
        n_blocks = (max_needed + max_fit_bm - 1) // max_fit_bm
        b_m = min(
            max_fit_bm,
            (((max_needed + n_blocks - 1) // n_blocks + 7) // 8) * 8,
        )
    return b_m, b_v, b_k


def flash_nucleus_shard_pallas(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    num_padding: int,
    *,
    weight_transposed: bool,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
) -> ShardMonoid:
    """Fused Pallas LM-head projection + lane-parallel certified monoid."""
    if k_lane < 1:
        raise ValueError(f"k_lane must be >= 1, got {k_lane}")
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if soft_cap is not None and soft_cap <= 0.0:
        raise ValueError(f"soft_cap must be > 0, got {soft_cap}")

    batch_size, hidden_size = x.shape
    vocab_size = weight.shape[1] if weight_transposed else weight.shape[0]
    if not (0 <= num_padding < vocab_size):
        raise ValueError(
            f"num_padding must be in [0, {vocab_size}), got {num_padding}"
        )
    valid_limit = vocab_size - num_padding

    vmem_capacity = tpu_vmem_capacity_bytes()
    vmem_limit = int(vmem_capacity * _VMEM_LIMIT_FRACTION)
    eff_bm, eff_bv, eff_bk = select_block_sizes(
        batch_size,
        hidden_size,
        vocab_size,
        weight.dtype.itemsize,
        k_lane=k_lane,
        vmem_capacity_bytes=vmem_capacity,
    )

    b_pad = ((batch_size + eff_bm - 1) // eff_bm) * eff_bm
    pad_m = b_pad - batch_size
    x_in = jnp.pad(x, ((0, pad_m), (0, 0))) if pad_m else x
    inv_pad = (
        jnp.pad(inv_temp, ((0, pad_m),), constant_values=1.0) if pad_m else inv_temp
    )
    inv_2d = jnp.repeat(inv_pad[:, None], LANE_WIDTH, axis=1)

    s0_2d: jax.Array | None = None
    s1_2d: jax.Array | None = None
    if with_gumbel:
        if seed0 is None or seed1 is None:
            raise ValueError("with_gumbel=True requires seed0 and seed1")
        s0_p = jnp.pad(seed0, ((0, pad_m),), constant_values=0) if pad_m else seed0
        s1_p = jnp.pad(seed1, ((0, pad_m),), constant_values=0) if pad_m else seed1
        s0_2d = jnp.repeat(s0_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)
        s1_2d = jnp.repeat(s1_p[:, None], LANE_WIDTH, axis=1).astype(jnp.uint32)

    num_m = b_pad // eff_bm
    num_v = vocab_size // eff_bv
    num_k = hidden_size // eff_bk
    n_stripes = eff_bv // LANE_WIDTH
    k_tot = k_lane * LANE_WIDTH
    dot_dims = (
        (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    )
    is_2d = num_k == 1
    has_tail_padding = num_padding > 0

    def _monoid_body(z, m_i, v_i, inv_ref, outs_refs, scratch_refs, seed_refs):
        m_out, l_out, th_out, cv_out, ci_out = outs_refs[:5]
        m_l_ref, l_l_ref, r_ref, vs_ref, is_ref = scratch_refs[:5]
        gv_out, gi_out = outs_refs[5:7] if with_gumbel else (None, None)
        gv_ref, gi_ref = scratch_refs[5:7] if with_gumbel else (None, None)
        s0_ref, s1_ref = seed_refs if with_gumbel else (None, None)

        z = _apply_logit_postprocess(z, scale=scale, soft_cap=soft_cap)
        inv_t = inv_ref[...]
        lane_iota = lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 1)
        base_v = v_i * eff_bv
        neg_inf = jnp.full((eff_bm, LANE_WIDTH), NEG_INF, dtype=jnp.float32)

        @pl.when(v_i == 0)
        def _init():
            m_l_ref[...] = neg_inf
            l_l_ref[...] = jnp.zeros((eff_bm, LANE_WIDTH), dtype=jnp.float32)
            r_ref[...] = neg_inf
            for s in range(k_lane):
                vs_ref[s, :, :] = neg_inf
                is_ref[s, :, :] = jnp.full((eff_bm, LANE_WIDTH), -1, dtype=jnp.int32)
            if with_gumbel:
                gv_ref[...] = neg_inf
                gi_ref[...] = jnp.zeros((eff_bm, LANE_WIDTH), dtype=jnp.int32)

        def _update_tile(*, padded: bool) -> None:
            m_lane = m_l_ref[...]
            l_lane = l_l_ref[...]
            r_rem = r_ref[...]
            vs = [vs_ref[s, :, :] for s in range(k_lane)]
            ids = [is_ref[s, :, :] for s in range(k_lane)]
            g_val = g_id = s0 = s1 = row_iota = None
            if with_gumbel:
                g_val = gv_ref[...]
                g_id = gi_ref[...]
                s0 = s0_ref[...]
                s1 = s1_ref[...]
                row_iota = (
                    m_i * eff_bm
                    + lax.broadcasted_iota(jnp.int32, (eff_bm, LANE_WIDTH), 0)
                ).astype(jnp.uint32)

            stripes, s_ids, s_valid = [], [], []
            tile_m = neg_inf
            for st in range(n_stripes):
                local_id = base_v + st * LANE_WIDTH + lane_iota
                sc = z[:, st * LANE_WIDTH : (st + 1) * LANE_WIDTH] * inv_t
                if padded:
                    is_val = local_id < valid_limit
                    sc = jnp.where(is_val, sc, neg_inf)
                    s_valid.append(is_val)
                stripes.append(sc)
                s_ids.append(local_id)
                tile_m = jnp.maximum(tile_m, sc)

            m_new = jnp.maximum(m_lane, tile_m)
            l_acc = l_lane * jnp.exp2((m_lane - m_new) * LOG2E)
            # Keep Gumbel scores shifted by m_new so O(1) noise never loses
            # precision at small temperature or large logit offsets.
            if with_gumbel:
                g_val = g_val + (m_lane - m_new)
            for st in range(n_stripes):
                term = jnp.exp2((stripes[st] - m_new) * LOG2E)
                if padded:
                    term = jnp.where(s_valid[st], term, jnp.float32(0.0))
                l_acc = l_acc + term

            for st in range(n_stripes):
                cv, ci = stripes[st], s_ids[st]
                if with_gumbel:
                    u = threefry2x32_uniform(s0, s1, ci.astype(jnp.uint32), row_iota)
                    gv = (cv - m_new) + gumbel_from_uniform(u)
                    if padded:
                        gv = jnp.where(s_valid[st], gv, neg_inf)
                    g_gt = gv > g_val
                    g_val = jnp.where(g_gt, gv, g_val)
                    g_id = jnp.where(g_gt, ci, g_id)
                for slot in range(k_lane):
                    gt = cv > vs[slot]
                    nv = jnp.where(gt, vs[slot], cv)
                    ni = jnp.where(gt, ids[slot], ci)
                    vs[slot] = jnp.where(gt, cv, vs[slot])
                    ids[slot] = jnp.where(gt, ci, ids[slot])
                    cv, ci = nv, ni
                r_rem = jnp.maximum(r_rem, cv)

            m_l_ref[...] = m_new
            l_l_ref[...] = l_acc
            r_ref[...] = r_rem
            for slot in range(k_lane):
                vs_ref[slot, :, :] = vs[slot]
                is_ref[slot, :, :] = ids[slot]
            if with_gumbel:
                gv_ref[...] = g_val
                gi_ref[...] = g_id

        if not has_tail_padding:
            _update_tile(padded=False)
        else:
            tile_unpadded = (base_v + eff_bv) <= valid_limit

            @pl.when(tile_unpadded)
            def _fast_unpadded():
                _update_tile(padded=False)

            @pl.when(~tile_unpadded)
            def _tail_padded():
                _update_tile(padded=True)

        @pl.when(v_i == num_v - 1)
        def _fin():
            m_new = m_l_ref[...]
            l_acc = l_l_ref[...]
            m_row = jnp.max(m_new, axis=-1, keepdims=True)
            l_row = jnp.sum(
                jnp.where(
                    l_acc > 0.0,
                    l_acc * jnp.exp2((m_new - m_row) * LOG2E),
                    jnp.float32(0.0),
                ),
                axis=-1,
                keepdims=True,
            )
            th_row = jnp.max(r_ref[...], axis=-1, keepdims=True)
            m_out[...] = jnp.broadcast_to(m_row, (eff_bm, LANE_WIDTH))
            l_out[...] = jnp.broadcast_to(l_row, (eff_bm, LANE_WIDTH))
            th_out[...] = jnp.broadcast_to(th_row, (eff_bm, LANE_WIDTH))
            for slot in range(k_lane):
                cv_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = vs_ref[
                    slot, :, :
                ]
                ci_out[:, slot * LANE_WIDTH : (slot + 1) * LANE_WIDTH] = is_ref[
                    slot, :, :
                ]
            if with_gumbel:
                # Re-align each lane's shifted Gumbel winner to the row max m_row.
                g_val = gv_ref[...] + (m_new - m_row)
                gm = jnp.max(g_val, axis=-1, keepdims=True)
                gw = jnp.min(
                    jnp.where(g_val == gm, gi_ref[...], jnp.int32(INT32_MAX)),
                    axis=-1,
                    keepdims=True,
                )
                gv_out[...] = jnp.broadcast_to(gm, (eff_bm, LANE_WIDTH))
                gi_out[...] = jnp.broadcast_to(gw, (eff_bm, LANE_WIDTH))

    n_in = 5 if with_gumbel else 3
    n_out = 7 if with_gumbel else 5

    def _kernel(*refs):
        x_r, w_r, inv_r = refs[:3]
        seed_refs = refs[3:5] if with_gumbel else ()
        outs_refs = refs[n_in : n_in + n_out]
        rem = refs[n_in + n_out :]
        part = lax.dot_general(
            x_r[...], w_r[...], dot_dims, preferred_element_type=jnp.float32
        )
        m_i, v_i = pl.program_id(0), pl.program_id(1)
        if is_2d:
            _monoid_body(part, m_i, v_i, inv_r, outs_refs, rem, seed_refs)
            return
        acc_r, scratch_refs = rem[0], rem[1:]
        k_i = pl.program_id(2)

        @pl.when(k_i == 0)
        def _z0():
            acc_r[...] = part

        @pl.when((k_i > 0) & (k_i < num_k - 1))
        def _za():
            acc_r[...] = acc_r[...] + part

        @pl.when(k_i == num_k - 1)
        def _zl():
            _monoid_body(
                acc_r[...] + part,
                m_i,
                v_i,
                inv_r,
                outs_refs,
                scratch_refs,
                seed_refs,
            )

    row_idx = (lambda m, v: (m, 0)) if is_2d else (lambda m, v, k: (m, 0))
    if is_2d:
        x_spec = pl.BlockSpec((eff_bm, hidden_size), lambda m, v: (m, 0))
        w_spec = (
            pl.BlockSpec((hidden_size, eff_bv), lambda m, v: (0, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, hidden_size), lambda m, v: (v, 0))
        )
    else:
        x_spec = pl.BlockSpec((eff_bm, eff_bk), lambda m, v, k: (m, k))
        w_spec = (
            pl.BlockSpec((eff_bk, eff_bv), lambda m, v, k: (k, v))
            if weight_transposed
            else pl.BlockSpec((eff_bv, eff_bk), lambda m, v, k: (v, k))
        )

    in_specs = [
        x_spec,
        w_spec,
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
    ]
    args: list[jax.Array] = [x_in, weight, inv_2d]
    out_shapes = [
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.float32),
        jax.ShapeDtypeStruct((b_pad, k_tot), jnp.int32),
    ]
    out_specs = [
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
        pl.BlockSpec((eff_bm, k_tot), row_idx),
    ]
    scratch_shapes = ([] if is_2d else [pltpu.VMEM((eff_bm, eff_bv), jnp.float32)]) + [
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.float32),
        pltpu.VMEM((k_lane, eff_bm, LANE_WIDTH), jnp.int32),
    ]
    if with_gumbel:
        in_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        args.extend([s0_2d, s1_2d])
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.float32),
                jax.ShapeDtypeStruct((b_pad, LANE_WIDTH), jnp.int32),
            ]
        )
        out_specs.extend(
            [
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
                pl.BlockSpec((eff_bm, LANE_WIDTH), row_idx),
            ]
        )
        scratch_shapes.extend(
            [
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.float32),
                pltpu.VMEM((eff_bm, LANE_WIDTH), jnp.int32),
            ]
        )

    grid = (num_m, num_v) if is_2d else (num_m, num_v, num_k)
    dim_sem = (
        ("parallel", "arbitrary") if is_2d else ("parallel", "arbitrary", "arbitrary")
    )
    outs = pl.pallas_call(
        _kernel,
        out_shape=out_shapes,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_limit,
        ),
        name=(
            f"flash_nucleus_{'2d' if is_2d else '3d'}"
            f"_{'wt' if weight_transposed else 'vh'}"
            f"_bm{eff_bm}_bv{eff_bv}_bk{eff_bk}_kl{k_lane}_g{int(with_gumbel)}"
            f"_p{int(has_tail_padding)}"
        ),
    )(*args)

    m_s = outs[0][:batch_size, 0]
    l_s = outs[1][:batch_size, 0]
    th_s = outs[2][:batch_size, 0]
    cv_s = outs[3][:batch_size]
    ci_s = outs[4][:batch_size]
    gid_s = jnp.min(
        jnp.where(
            (cv_s[:, :LANE_WIDTH] == m_s[:, None]) & (ci_s[:, :LANE_WIDTH] >= 0),
            ci_s[:, :LANE_WIDTH],
            jnp.int32(INT32_MAX),
        ),
        axis=-1,
    )
    gid_s = jnp.where(gid_s == jnp.int32(INT32_MAX), jnp.int32(0), gid_s)
    if with_gumbel:
        gv_s = outs[5][:batch_size, 0]
        gi_s = outs[6][:batch_size, 0]
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s
