# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decode MoE layer of one TP rank, all-reduce included, in one pallas_call.

For DeepSeek-V3-style MoE layers served with MoE tensor parallelism (every
rank holds all E experts with I = moe_intermediate_size / n columns each, and
its slice of the shared expert), at decode row counts (ROW_BUCKETS). From the
routing table to the layer's bf16 [N, D] output, summed over the n ranks
inside the kernel, so no XLA all-reduce follows:

  1. all_reduce.prologue (barrier signal to every rank);
  2. the shared expert's weight DMAs start;
  3. routing table: wtab [N, E] f32 from the caller, row r holding token r's
     routing weight in each expert's column (0 elsewhere and for rows >=
     n_valid);
  4. the experts any row picked go VMEM -> SMEM and are compacted by a
     branch-free scan; the first _NUM_BUFFERS of them then start their weight
     DMAs, and the shared expert's weights are waited for;
  5. x quantized to FP8 twice, each copy by the rule its matmuls follow with
     this kernel off: per row with quantize_block for the shared expert (its
     linears run xla_quantized_matmul), per 512-column block with bf16
     scales for the routed experts (they run gmm_v2); this rank's slice of
     the shared expert (the usual TP path's bf16 roundings);
  6. the routed experts, streamed through a ring of _NUM_BUFFERS weight slots
     with each gate_up matmul issued one expert ahead; gate_up and its SiLU
     as gmm_v2 computes them: one partial product per 512-column block,
     scaled and summed in bf16;
  7. bf16(bf16(shared) + bf16(bf16(routed) * routed_scale)), the usual TP
     path's combine, all-reduced by all_reduce.epilogue in place of the store.

Rows >= n_valid come out exactly +0; n_valid also picks the all-reduce path,
which sets how many rows travel (all_reduce: zero, fold, trim, full).

Packed MXFP4 weights (uint8, two FP4 codes per byte along K, ``perm_k``-reordered
in 256-code groups) and compact uint8 E5M2 shift scales of
``mxfp4_scale_shape(K, N)`` run W4A8 (``e4m3fn`` x ``e5m2`` MXU, f32 accumulate)
using the per-row ``sxq`` activation copy: each 256-code group widens
``F4 -> e5m2`` and adds its shifted exponent in one 8-sublane-aligned ``uint32``
add, with one per-expert scalar folded into the row scale (exact on all nonzero
FP4 codes; ``+/-0.0`` shifts to ``+/-2**-15`` of the block scale).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.moe.pallas.moe_tp_decode import (
    MXFP4_PERM_GROUP,
    all_reduce,
    mxfp4_scale_shape,
    mxfp4_shift_e5m2,
    permute_mxfp4_last,
)

FP8 = jnp.float8_e4m3fn
E5M2 = jnp.float8_e5m2
U8 = jnp.uint8
F4 = jnp.float4_e2m1fn
FP8_MAX = float(jnp.finfo(FP8).max)
ROW_BUCKETS = (16, 32, 64)
PAIR = 128
_MXFP4_BLOCK = 32
_MXFP4_PACKING = 2
_MXFP4_U32_PACKING = 8  # FP4 codes per uint32
# VMEM limit = need x headroom (Mosaic temporaries), refused above a fraction
# of the capacity so neighbouring XLA ops keep room.
VMEM_HEADROOM = 1.25
VMEM_FRACTION = 0.75
# Output columns per second-matmul chunk; bounds the live f32 result.
_N_CHUNK = 512
# gmm_v2's activation quantization block: one scale per row per this many
# columns of x (its quant_block_size).
_Q_BLOCK = 512
# Weight ring depth. One slot holds the expert whose first matmul is in
# flight, so num_buffers - 2 transfers run ahead of compute. Packed MXFP4 slots
# are half FP8's size, so 8 slots fit in less VMEM and keep the MXU fed.
_NUM_BUFFERS = 6
_MXFP4_NUM_BUFFERS = 8


def quantize_block(data, axis, target_dtype):
    """Scale and quantize `data` along `axis` by its abs max (floating targets)."""
    abs_max = jnp.max(jnp.abs(data), axis=axis, keepdims=True)
    dtype_max = jnp.finfo(target_dtype).max.astype(jnp.float32)
    dtype_min = jnp.finfo(target_dtype).min.astype(jnp.float32)
    scale = abs_max / dtype_max
    scale = jnp.where(scale == 0, 1.0, scale)
    data_q = (data / scale).clip(dtype_min, dtype_max).astype(target_dtype)
    return data_q, scale


def _swiglu(gate, up, swiglu_limit):
    """silu(gate) * up, with gate <= limit and |up| <= limit when clamped."""
    if swiglu_limit is not None:
        gate = jnp.minimum(gate, swiglu_limit)
        up = jnp.clip(up, -swiglu_limit, swiglu_limit)
    return jax.nn.silu(gate), up


def exact_in_bf16(value: float) -> bool:
    """True if `value` is a bf16 number, so bf16 and f32 products agree."""
    rounded = np.asarray(value, dtype=jnp.bfloat16).astype(np.float32)
    return float(rounded) == float(value)


def _mxfp4_matmul(lhs_q, w_u32, s_ref, n0: int, cols: int, row_scale, slot=None):
    """``lhs_q`` (FP8, ``perm_k``) @ MXFP4 ``w_u32`` columns ``[n0, n0 + cols)`` in f32."""
    k_dim, kb, n1 = lhs_q.shape[1], lhs_q.shape[1] // _MXFP4_BLOCK, n0 + cols
    lead = () if slot is None else (slot,)
    sw = s_ref.shape[-1]
    acc = None
    for k in range(0, k_dim, _Q_BLOCK):
        ck = min(_Q_BLOCK, k_dim - k)
        bk0, bk1 = k // _MXFP4_BLOCK, (k + ck) // _MXFP4_BLOCK
        w_sl = slice(k // _MXFP4_U32_PACKING, (k + ck) // _MXFP4_U32_PACKING)
        w_f8 = pltpu.bitcast(w_u32[(*lead, w_sl, slice(n0, n1))], F4).astype(E5M2)
        if sw != w_u32.shape[-1]:
            s_parts, c = [], n0
            while c < n1:
                c0, r0 = c % sw, (c // sw) * kb
                take = min(sw - c0, n1 - c)
                s_parts.append(
                    s_ref[(*lead, slice(r0 + bk0, r0 + bk1), slice(c0, c0 + take))]
                )
                c += take
            s_raw = s_parts[0] if len(s_parts) == 1 else jnp.concatenate(s_parts, 1)
        else:
            s_raw = s_ref[(*lead, slice(bk0, bk1), slice(n0, n1))]
        part = jnp.matmul(
            lhs_q[:, k : k + ck],
            mxfp4_shift_e5m2(w_f8, s_raw),
            preferred_element_type=jnp.float32,
        )
        acc = part if acc is None else acc + part
    return acc * row_scale


def _weight_scratch(m, h, i, shared_inter, lanes, is_mxfp4):
    """(shape, dtype) of the format-dependent VMEM scratch, in scratch order:
    one ring slot's w13, w2, s13, s2; the shared expert's w13, s13, w2, s2;
    the FP8 activation copies sxq, xq, xs."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    if is_mxfp4:
        wd, sd, pack = U8, U8, _MXFP4_PACKING
        s_sh = mxfp4_scale_shape
        # Routed and shared share per-row sxq; xq and xs shrink to one tile each.
        act = (((m, h), FP8), ((1, lanes), FP8), ((1, 1, lanes), bf16))
    else:
        wd, sd, pack = FP8, f32, 1
        s_sh = lambda _k, n, allow_fold=True: (1, n)
        act = (((m, h), FP8),) * 2 + (((h // _Q_BLOCK, m, lanes), bf16),)
    slot = (
        ((h // pack, 2 * i), wd),
        ((i // pack, h), wd),
        (s_sh(h, 2 * i, allow_fold=False), sd),
        (s_sh(i, h, allow_fold=True), sd),
    )
    shared = (
        ((h // pack, 2 * shared_inter), wd),
        (s_sh(h, 2 * shared_inter, allow_fold=False), sd),
        ((shared_inter // pack, h), wd),
        (s_sh(shared_inter, h, allow_fold=True), sd),
    )
    return slot, shared, act


def _vmem_plan(m, h, i, num_experts, shared_inter, info, spec, *, is_mxfp4: bool):
    """(need_bytes, vmem_limit_bytes), or None if the limit would exceed
    VMEM_FRACTION of the capacity. Whole-array blocks (grid=()), tiles padded."""
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    f32, bf16 = jnp.float32, jnp.bfloat16
    slot, shared, act = _weight_scratch(m, h, i, shared_inter, info.num_lanes, is_mxfp4)
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # wtab
        + sum(t(*buffer) for buffer in shared + act)
        + 2 * t((m, h), f32)  # owner, shared
        + t((1, e_pad), jnp.int32)  # hits_v
    )
    slot_bytes = sum(t(*buffer) for buffer in slot)
    nb = _MXFP4_NUM_BUFFERS if is_mxfp4 else _NUM_BUFFERS
    need = fixed + nb * slot_bytes + all_reduce.vmem_bytes(spec, info)
    limit = int(need * VMEM_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def kernel_name(
    experts,
    m,
    h,
    i,
    shared_inter,
    n_ranks,
    swiglu_limit=None,
    *,
    is_mxfp4: bool = False,
) -> str:
    clamp = "" if swiglu_limit is None else f"-l_{swiglu_limit:g}".replace(".", "_")
    fmt = "-mxfp4" if is_mxfp4 else ""
    nb = _MXFP4_NUM_BUFFERS if is_mxfp4 else _NUM_BUFFERS
    return (
        f"moe_tp_decode-e_{experts}-m_{m}-h_{h}-i_{i}-fs_{shared_inter}"
        f"-nb_{nb}-n_{n_ranks}{clamp}{fmt}"
    )


def can_use_moe_tp_decode(
    x,
    wtab,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    *,
    n_ranks: int,
    exp_scales=None,
) -> bool:
    """Trace-time admission; False means the caller keeps its own path.

    Hardware (a TPU with one TensorCore per device and an FP8 x FP8 MXU, or
    e4m3fn x e5m2 MXU for packed MXFP4), shapes, dtypes, the all-reduce geometry
    and the VMEM plan. The routing table's contents are the caller's to get
    right.
    """
    info = pltpu.get_tpu_info()
    is_mxfp4 = w13.dtype == U8
    if info.num_cores != 1 or not info.is_matmul_supported(
        FP8, E5M2 if is_mxfp4 else FP8
    ):
        return False
    if x.ndim != 2 or wtab.ndim != 2:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or shared_w13.ndim != 2 or shared_w2.ndim != 2:
        return False
    pack = _MXFP4_PACKING if is_mxfp4 else 1
    m, h = x.shape
    experts, i_raw, _ = w2.shape
    i = i_raw * pack
    num_experts, fs = wtab.shape[1], shared_w2.shape[0] * pack
    if m not in ROW_BUCKETS or wtab.shape != (m, num_experts) or experts != num_experts:
        return False
    inter_align = MXFP4_PERM_GROUP if is_mxfp4 else info.num_lanes
    shared_align = MXFP4_PERM_GROUP if is_mxfp4 else PAIR
    if (
        i <= 0
        or i % inter_align
        or h % _N_CHUNK
        or h % _Q_BLOCK
        or fs <= 0
        or fs % shared_align
    ):
        return False
    if x.dtype != jnp.bfloat16 or wtab.dtype != jnp.float32:
        return False
    slot, sh_spec, _ = _weight_scratch(m, h, i, fs, info.num_lanes, is_mxfp4)
    want_routed = [
        ((experts, 1, 1, sh[-1]) if dt == jnp.float32 else (experts, *sh), dt)
        for sh, dt in slot
    ]
    want_shared = [((sh[-1],) if dt == jnp.float32 else sh, dt) for sh, dt in sh_spec]
    tensors = (w13, w2, s13, s2, shared_w13, shared_s13, shared_w2, shared_s2)
    if any(
        (t.shape, t.dtype) != want
        for t, want in zip(tensors, want_routed + want_shared, strict=True)
    ):
        return False
    if is_mxfp4 and (
        exp_scales is None
        or exp_scales.shape != (2 * experts + 2,)
        or exp_scales.dtype != jnp.float32
    ):
        return False
    if not all_reduce.supported(n_ranks, m, h, info):
        return False
    spec = all_reduce.make_spec(n_ranks, m, h)
    return (
        _vmem_plan(m, h, i, num_experts, fs, info, spec, is_mxfp4=is_mxfp4) is not None
    )


def _quantize_blocks(x, q_ref, scale_ref):
    """x [m, h] bf16 to FP8 in q_ref as gmm_v2 quantizes its LHS: per row per
    _Q_BLOCK columns, scale = block amax / FP8 max and its inverse (0 for an
    all-zero block) in bf16, x * inverse in bf16, no clip (as
    moe_dense_expert._quantize). Block k's scales go to scale_ref[k] as an
    [m, lanes] plane, so each read is one contiguous tile."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK]
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0, 1 / scale)
        q_ref[:, k : k + _Q_BLOCK] = (block * inv).astype(FP8)
        scale_ref[k // _Q_BLOCK] = jnp.broadcast_to(scale, (m, lanes))


def _shared_expert(
    xq_ref, xs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, out_ref, swiglu_limit
):
    """This rank's slice of the shared expert into out_ref (f32), as
    xla_quantized_matmul twice on x already quantized by quantize_block
    (xq_ref, row scales xs): f32 dot, x scale then weight scale; the usual TP
    path's bf16 roundings between the projections; the down projection stays
    f32."""
    shared_inter = sw2_ref.shape[0]
    gu = jnp.dot(xq_ref[...], sw13_ref[...], preferred_element_type=jnp.float32)
    gu = (gu * xs * ss13_ref[...]).astype(jnp.bfloat16).astype(jnp.float32)
    silu, up = _swiglu(gu[:, :shared_inter], gu[:, shared_inter:], swiglu_limit)
    act = silu.astype(jnp.bfloat16).astype(jnp.float32) * up
    act_q, act_scale = quantize_block(
        act.astype(jnp.bfloat16), axis=1, target_dtype=FP8
    )
    y = jnp.dot(act_q, sw2_ref[...], preferred_element_type=jnp.float32)
    out_ref[...] = y * act_scale * ss2_ref[...]


def _combine(routed_sum, shared_sum, routed_scale):
    """The usual TP path's combine, roundings included:
    bf16(bf16(shared) + bf16(bf16(routed) * scale)), f32 arithmetic between the
    roundings (routed_scale is exact in bf16)."""
    routed = routed_sum.astype(jnp.bfloat16).astype(jnp.float32)
    scaled = (routed * routed_scale).astype(jnp.bfloat16).astype(jnp.float32)
    shared = shared_sum.astype(jnp.bfloat16).astype(jnp.float32)
    return (shared + scaled).astype(jnp.bfloat16)


def _kernel(
    meta_ref,
    x_ref,
    wtab_ref,
    w1_hbm,
    w2_hbm,
    s1_hbm,
    s2_hbm,
    sw13_hbm,
    ss13_hbm,
    sw2_hbm,
    ss2_hbm,
    out_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    sw13_ref,
    ss13_ref,
    sw2_ref,
    ss2_ref,
    sxq_ref,
    xq_ref,
    xs_ref,
    owner_ref,
    shared_ref,
    hits_v_ref,
    hits_s_ref,
    active_ids_ref,
    ring_sem,
    shared_sem,
    hit_sem,
    *ar_scr,
    local_experts,
    routed_scale,
    swiglu_limit,
    ar_spec,
    is_mxfp4,
    exp_scales_ref=None,
):
    all_reduce.prologue(ar_spec)
    m, h = x_ref.shape
    i = w2_hbm.shape[1] * (_MXFP4_PACKING if is_mxfp4 else 1)
    nb = _MXFP4_NUM_BUFFERS if is_mxfp4 else _NUM_BUFFERS
    n_valid = meta_ref[0]
    rank = meta_ref[1]

    # The shared slice does not depend on routing: load it first.
    shared_copies = (
        pltpu.make_async_copy(sw13_hbm, sw13_ref, shared_sem.at[0]),
        pltpu.make_async_copy(ss13_hbm, ss13_ref, shared_sem.at[1]),
        pltpu.make_async_copy(sw2_hbm, sw2_ref, shared_sem.at[2]),
        pltpu.make_async_copy(ss2_hbm, ss2_ref, shared_sem.at[3]),
    )
    for copy in shared_copies:
        copy.start()

    hit = jnp.any(wtab_ref[...] != 0, axis=0, keepdims=True)
    hits_v_ref[...] = jnp.where(hit, 1, 0).astype(jnp.int32)
    hit_copy = pltpu.make_async_copy(hits_v_ref, hits_s_ref, hit_sem.at[0])
    hit_copy.start()
    hit_copy.wait()

    def transfers(step):
        # Active expert `step`'s weights and scales into ring slot step % nb.
        e, slot = active_ids_ref[step], step % nb
        return [
            pltpu.make_async_copy(w1_hbm.at[e], w1_ref.at[slot], ring_sem.at[slot, 0]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_ref.at[slot], ring_sem.at[slot, 1]),
            pltpu.make_async_copy(
                s1_hbm.at[e] if is_mxfp4 else s1_hbm.at[e, 0],
                s1_ref.at[slot],
                ring_sem.at[slot, 2],
            ),
            pltpu.make_async_copy(
                s2_hbm.at[e] if is_mxfp4 else s2_hbm.at[e, 0],
                s2_ref.at[slot],
                ring_sem.at[slot, 3],
            ),
        ]

    def compact(e, count):
        # Appends expert e to active_ids_ref if any row picked it. The store
        # is unconditional, so the loop body has no branch: count <= e, a
        # later hit overwrites the entry, and no read touches one >= count.
        hit = hits_s_ref[0, e] != 0
        active_ids_ref[count] = e
        return count + hit.astype(jnp.int32)

    count = lax.fori_loop(0, local_experts, compact, jnp.int32(0))

    def prime(step):
        @pl.when(step < count)
        def start():
            for copy in transfers(step):
                copy.start()

    # The first nb active experts start their weight copies.
    for s in range(nb):
        prime(jnp.int32(s))

    # The shared expert's copies started at entry. Waiting for them here,
    # before the zeroing and the x quantization, leaves no DMA wait between
    # those steps and the shared expert's matmuls.
    for copy in shared_copies:
        copy.wait()

    # Zeroing and x quantization follow the compaction, so the first weight
    # copies are already in flight while they run. x is quantized twice on
    # purpose, each copy as its matmuls quantize it with this kernel off: per
    # row for the shared expert (xla_quantized_matmul), per _Q_BLOCK columns
    # for the routed experts (gmm_v2).
    owner_ref[...] = jnp.zeros((m, h), jnp.float32)
    sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
    sxq_ref[...] = sxq
    if is_mxfp4:
        fs = sw2_ref.shape[0] * _MXFP4_PACKING
        gu = _mxfp4_matmul(
            sxq_ref,
            sw13_ref.bitcast(jnp.uint32),
            ss13_ref,
            0,
            2 * fs,
            sxs * exp_scales_ref[2 * local_experts],
        )
        silu, up = _swiglu(gu[:, :fs], gu[:, fs:], swiglu_limit)
        act_q, act_s = quantize_block(
            (silu * up).astype(jnp.bfloat16), axis=1, target_dtype=FP8
        )
        sw2_u32 = sw2_ref.bitcast(jnp.uint32)
        for n in range(0, h, _N_CHUNK):
            shared_ref[:, n : n + _N_CHUNK] = _mxfp4_matmul(
                act_q,
                sw2_u32,
                ss2_ref,
                n,
                _N_CHUNK,
                act_s * exp_scales_ref[2 * local_experts + 1],
            )
        w1_u32 = w1_ref.bitcast(jnp.uint32)
        w2_u32 = w2_ref.bitcast(jnp.uint32)
    else:
        _shared_expert(
            sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref, swiglu_limit
        )
        _quantize_blocks(x_ref[...], xq_ref, xs_ref)

    expert_columns = lax.broadcasted_iota(jnp.int32, wtab_ref.shape, 1)
    lanes = xs_ref.shape[-1]

    def gate_up(step):
        slot = step % nb
        if is_mxfp4:
            # Guard step == count on the dropped trailing prefetch against OOB.
            ex = jnp.where(
                step < count,
                active_ids_ref[jnp.minimum(step, local_experts - 1)],
                jnp.int32(0),
            )
            return _mxfp4_matmul(
                sxq_ref, w1_u32, s1_ref, 0, 2 * i, sxs * exp_scales_ref[ex], slot=slot
            )
        # gmm_v2's quantized matmul: one partial product per _Q_BLOCK rows of
        # w1, rounded to bf16, times its x block's scales and then the weight
        # scales in bf16, summed in bf16 (moe_dense_expert's pattern).
        w_scale = s1_ref[slot].astype(jnp.bfloat16)
        acc = jnp.zeros((m, 2 * i), jnp.bfloat16)
        for k in range(0, h, _Q_BLOCK):
            part = jnp.matmul(
                xq_ref[:, k : k + _Q_BLOCK],
                w1_ref[slot, k : k + _Q_BLOCK, :],
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            part *= jnp.concatenate([xs_ref[k // _Q_BLOCK]] * (2 * i // lanes), axis=1)
            part *= w_scale
            acc += part
        return acc

    def finish(step, slot, acc1):
        e = active_ids_ref[step]
        # Each row's routing weight for expert e (column e of the routing
        # table, 0 for rows that did not pick it).
        coeff = jnp.sum(
            jnp.where(expert_columns == e, wtab_ref[...], 0.0),
            axis=1,
            keepdims=True,
        )
        # gmm_v2's fused SiLU, on the bf16 gate_up result.
        silu, up = _swiglu(acc1[:, :i], acc1[:, i:], swiglu_limit)
        act = silu * up
        # Mask, not multiply: a padded row with non-finite hidden would give
        # NaN * 0 = NaN. Rows this expert does not own contribute exactly 0.
        mid = jnp.where(coeff != 0, act.astype(jnp.float32) * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        if is_mxfp4:
            row_s2 = ms * exp_scales_ref[local_experts + e]
            for n in range(0, h, _N_CHUNK):
                owner_ref[:, n : n + _N_CHUNK] += _mxfp4_matmul(
                    mq, w2_u32, s2_ref, n, _N_CHUNK, row_s2, slot=slot
                )
            return
        for n in range(0, h, _N_CHUNK):
            acc2 = jnp.matmul(
                mq,
                w2_ref[slot, :, n : n + _N_CHUNK],
                preferred_element_type=jnp.float32,
            )
            owner_ref[:, n : n + _N_CHUNK] += (
                acc2 * s2_ref[slot, :, n : n + _N_CHUNK] * ms
            )

    @pl.when(count > 0)
    def run_experts():
        # The prime loop after the compaction started the first nb experts'
        # copies.
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def expert_body(step, acc1):
            nxt = step + 1

            @pl.when(nxt < count)
            def wait_next():
                for copy in transfers(nxt):
                    copy.wait()

            # Issued before this expert's elementwise chain so the MXU and VPU
            # overlap. On the last step it reads a stale slot; the result is
            # dropped.
            acc1_next = gate_up(nxt)
            finish(step, step % nb, acc1)

            # This expert's slot is free once its second matmul has read it.
            @pl.when(step + nb < count)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        lax.fori_loop(0, count, expert_body, gate_up(jnp.int32(0)))

    # Outside pl.when(count > 0): every rank must take part in the exchange
    # (its peers wait for its chunks), consume the barrier signals sent at
    # entry and write out_ref.
    all_reduce.epilogue(
        ar_spec,
        rank,
        n_valid,
        _combine(owner_ref[...], shared_ref[...], routed_scale),
        out_ref,
        ar_scr,
    )


@functools.partial(jax.jit, static_argnames=("routed_scale", "swiglu_limit", "n_ranks"))
def moe_tp_decode(
    x,
    wtab,
    n_valid,
    rank,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    *,
    routed_scale: float,
    swiglu_limit: float | None,
    n_ranks: int,
    exp_scales=None,
):
    """The layer's bf16 [N, D] output, summed over the n_ranks TP ranks.

    Args:
      x: [N, D] bf16 hidden states (the same on every rank).
      wtab: [N, E] f32 routing table: token r's routing weight in each picked
        expert's column, 0 elsewhere and in rows >= n_valid.
      n_valid: int32 scalar, rows [0, n_valid) are real tokens; the same on
        every rank.
      rank: int32 scalar, this device's index in the 1-D mesh of n_ranks.
      w13, w2: [E, D, 2I] / [E, I, D] fp8, this rank's columns of every
        routed expert ([gate | up] for w13).
      s13, s2: [E, 1, 1, 2I] / [E, 1, 1, D] f32 per-output-channel scales.
      shared_w13, shared_w2: [D, 2Fs] / [Fs, D] fp8, this rank's slice of the
        shared expert; shared_s13, shared_s2: [2Fs] / [D] f32 scales.
      Packed MXFP4 (uint8) weights halve their K axis (``perm_k``-reordered,
        ``w13``/``shared_w13`` also ``perm_n``-reordered per gate/up half), take
        compact uint8 E5M2 shift scales of ``mxfp4_scale_shape(K, N)``, and
        require ``exp_scales`` of shape ``[2 * E + 2]`` f32
        (``[w1, w2, shared_w1, shared_w2]`` per-expert exponent scalars).
      routed_scale: routed_scaling_factor, exact in bf16.
      swiglu_limit: SwiGLU clamp (gate <= limit, |up| <= limit) or None.
      n_ranks: TP ranks.

    Returns:
      bf16(sum over ranks of each rank's shared + routed_scale * routed),
      the same on every rank, rows >= n_valid exactly +0.

    Callers check can_use_moe_tp_decode first, call this under shard_map
    over the 1-D mesh (one call per rank), and run the all-reduce self-test
    once at start-up: a wrong rank hangs the kernel.
    """
    if not exact_in_bf16(routed_scale):
        raise ValueError(f"routed_scale {routed_scale!r} is not exact in bf16")
    is_mxfp4 = w13.dtype == U8
    pack = _MXFP4_PACKING if is_mxfp4 else 1
    m, h = x.shape
    experts, i_raw, _ = w2.shape
    i = i_raw * pack
    num_experts = wtab.shape[1]
    shared_inter = shared_w2.shape[0] * pack
    info = pltpu.get_tpu_info()
    ar_spec = all_reduce.make_spec(n_ranks, m, h)
    plan = _vmem_plan(
        m, h, i, num_experts, shared_inter, info, ar_spec, is_mxfp4=is_mxfp4
    )
    if plan is None:
        raise ValueError("moe_tp_decode does not fit VMEM; check can_use_moe_tp_decode")
    _, limit = plan
    nb = _MXFP4_NUM_BUFFERS if is_mxfp4 else _NUM_BUFFERS
    slot, shared, act = _weight_scratch(m, h, i, shared_inter, info.num_lanes, is_mxfp4)
    # Lane-dense routing table; padded expert columns are 0, so never hit.
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    wtab = wtab.astype(jnp.float32)
    if e_pad != num_experts:
        wtab = jnp.pad(wtab, ((0, 0), (0, e_pad - num_experts)))
    meta = jnp.stack(
        [
            jnp.asarray(n_valid, jnp.int32).reshape(()),
            jnp.asarray(rank, jnp.int32).reshape(()),
        ]
    )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    if is_mxfp4:
        if exp_scales is None:
            raise ValueError("Packed MXFP4 moe_tp_decode requires exp_scales")
        x = permute_mxfp4_last(x)
        # Keep the full scale tables in HBM so XLA does not hoist all E experts
        # into VMEM before each layer (only active experts DMA into the ring).
        s13, s2 = (pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (s13, s2))
    common_kw = dict(
        local_experts=experts,
        routed_scale=float(routed_scale),
        swiglu_limit=None if swiglu_limit is None else float(swiglu_limit),
        ar_spec=ar_spec,
        is_mxfp4=is_mxfp4,
    )
    body = (
        (lambda m_r, es_r, *r: _kernel(m_r, *r, exp_scales_ref=es_r, **common_kw))
        if is_mxfp4
        else functools.partial(_kernel, **common_kw)
    )
    prefetch = (meta, exp_scales) if is_mxfp4 else (meta,)
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((m, h), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(prefetch),
            in_specs=[vmem, vmem, *[hbm] * 8],
            out_specs=vmem,
            scratch_shapes=[
                *(pltpu.VMEM((nb, *shape), dtype) for shape, dtype in slot),
                *(pltpu.VMEM(shape, dtype) for shape, dtype in shared + act),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.VMEM((1, e_pad), jnp.int32),
                pltpu.SMEM((1, e_pad), jnp.int32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.DMA((1,)),
                *all_reduce.scratch_shapes(ar_spec),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=limit, collective_id=all_reduce.COLLECTIVE_ID
        ),
        name=kernel_name(
            experts, m, h, i, shared_inter, n_ranks, swiglu_limit, is_mxfp4=is_mxfp4
        ),
    )(
        *prefetch,
        x,
        wtab,
        w13,
        w2,
        s13,
        s2,
        shared_w13,
        shared_s13 if is_mxfp4 else shared_s13.reshape(1, 2 * shared_inter),
        shared_w2,
        shared_s2 if is_mxfp4 else shared_s2.reshape(1, h),
    )
