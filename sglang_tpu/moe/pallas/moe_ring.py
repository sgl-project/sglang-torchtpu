# SPDX-License-Identifier: Apache-2.0
"""MoE ring kernel: the routed-expert part of an MoE layer for small batches.

Where it sits among the MoE paths (`--moe-runner-backend`):

  pallas_tpu_fused_decode:
    one kernel for the whole MoE block: routing, routed experts, shared expert
    and the cross-rank all-reduce (fused_moe_decode, moe_tp_decode).
  pallas_tpu (default), per fused-MoE call:
    the cost model below prefers it (EP = 1 or EP > 1): this kernel;
    otherwise: gmm_v2.

For a small token batch (each touched local expert gets only a few rows), the
time goes to reading each touched expert's weights from HBM, not to the matmuls.
gmm_v2 reads them one tile at a time. This kernel:

  * keeps `slots + 1` expert-sized buffers in VMEM and always has the next
    `slots - 1` experts' weights being copied in while it computes, so the
    copies overlap each other and the compute;
  * reads each touched expert once and runs it on all T rows: an fp8 row tile
    of the MXU holds 32 rows, so a dense pass costs little more than a
    gathered one and needs no per-expert row list, gather or scatter. Each
    row's output is weighted by its routing weight to that expert, which is
    0 for rows not routed to it;
  * pipelines the expert loop by one stage (gate/up of expert i next to down
    of expert i - 1) so the MXU weight pushes of one overlap the vector work of
    the other;
  * adds each expert's weighted output into an f32 [T, H] buffer that stays in
    VMEM, so nothing goes back to HBM between the two matmuls.

Routing needs no XLA ops: the kernel lists the hit experts itself from the
top-k ids in SMEM, after starting the copies of token 0's first experts
(which are hit for sure).

The dense pass's vector work grows with T x H, so where the cost model puts it
above gathering (_prefers_dense), above _DENSE_MAX_TOKENS tokens, or when its
deeper ring does not fit VMEM, moe_ring runs the gathered-row kernel instead:
XLA groups the (token, expert) pairs by expert (`_route`) and the kernel runs
each expert only on its own rows, gathered into row tiles of 8, 16 or 32.

Each (token, expert) output is bit-identical to gmm_v2's: the same input
quantization (per row, per 512 columns), bf16 partial sums and clamped SiLU.
Only the final f32 sum runs in expert order rather than top-k order (and a
token routed twice to one expert gets the sum of its two weights once).
"""

import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.moe.pallas.gmm_v2 import _FP32_MOE_SCALES
from sglang_tpu.moe.pallas.moe_tp_decode.all_reduce import tiled_bytes
from sglang_tpu.moe.pallas.moe_tp_decode.kernel import (
    _Q_BLOCK,
    VMEM_FRACTION,
    VMEM_HEADROOM,
)

_FP8_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
# Weights copied ahead: slots - 1 experts in flight while the kernel computes;
# the dense kernel's ring holds slots + 1 (the expert in gate/up and the one in
# down), the gathered-row kernel's slots.
_SLOTS = 4
# Deeper ring for high-batch gathered-row decode / MTP verify calls
# (T >= _HIGH_BATCH_MIN_TOKENS): keeping 7 experts' copies in flight instead of
# 3 hides more HBM DMA latency when many distinct experts are hit.
_HIGH_BATCH_SLOTS = 8
_HIGH_BATCH_MIN_TOKENS = 16
# From this many tokens in the gathered-row kernel, run the hit experts in one
# expert-id-ordered loop instead of one loop per tile size so larger-tile
# experts interleave among copy-bound 8-row experts.
_INTERLEAVE_MIN_TOKENS = 64
# DMAs per expert's w1 / w2 (split along their leading weight dim).
_W1_CHUNKS = 2
_W2_CHUNKS = 1
# The dense kernel (every hit expert on all T rows) is only considered up to
# this many tokens: the range its cost model was read and timed in. Below it
# _prefers_dense decides by shape. At E 288, H 4096, n 256, top-8 this cap
# decides, not the model, which would take the dense kernel up to T = 104. Timed
# there on tpu7x with the routing of a speculative verify (the rows of a request
# share most experts), the dense kernel is 1.12x at T = 96 and 0.88x at T = 128.
_DENSE_MAX_TOKENS = 96
# _prefers_dense takes the dense kernel up to this multiple of the gathered-row
# kernel's cycles. The model assumes uniform routing, the worst case for the
# dense kernel: skewed or repeated routing leaves fewer hit experts with more
# rows each, which only the gathered-row kernel pays for. At the shape above,
# T = 96, the model's uniform ratio is 0.99x against the timed 1.12x.
_DENSE_UNIFORM_SLACK = 1.05
# Row-tile sizes of the gathered-row kernel. It runs one expert on a fixed-size
# batch of rows (a "row tile"): it gathers the rows routed to that expert into a
# small buffer and runs both matmuls on it. The buffer shape must be static, so
# the size is picked from this list by how many rows the expert has:
#   1-8 rows: one 8-row tile; 9-16 rows: one 16-row tile;
#   more: ceil(rows / 32) tiles of 32 rows.
# A tile's unused rows repeat its last real row and are not added to the output.
_TILE_ROWS = (8, 16, 32)
# _route switches between 1D bit-packed sort and [p, p] pairwise compare for
# ordering the p = T * k pairs: pairwise compare is faster below 192 pairs on
# tpu7x, while 1D unstable lax.sort avoids O(p^2) one-hot scatter from p >= 192.
_ROUTE_SORT_MAX_SMALL_PAIRS = 0
_ROUTE_SORT_MIN_LARGE_PAIRS = 192


def _dense_vmem_need(
    tokens: int, hidden: int, n: int, slots: int, info: pltpu.TpuInfo
) -> int:
    """VMEM bytes of every buffer the dense kernel holds, padded to Mosaic
    tiles.

    Args:
      tokens: T, rows of x.
      hidden: H, model width.
      n: expert width on this rank (w1 is [H, 2n], w2 is [n, H]).
      slots: slots - 1 experts are copied ahead; the ring holds slots + 1.
      info: the TPU's lane and sublane counts.
    """
    b = functools.partial(tiled_bytes, info=info)
    nq = hidden // _Q_BLOCK
    lanes = info.num_lanes
    ring = (slots + 1) * (
        b((hidden, 2 * n), jnp.float8_e4m3fn)  # w1
        + b((n, hidden), jnp.float8_e4m3fn)  # w2
        + b((1, 2 * n), jnp.float32)  # w1 scale
        + b((1, hidden), jnp.float32)  # w2 scale
    )
    rows = (
        2 * b((tokens, hidden), jnp.bfloat16)  # x in, out
        + b((tokens, hidden), jnp.float8_e4m3fn)  # quantized x
        + b((tokens, hidden), jnp.float32)  # accumulator
        + b((nq, tokens, lanes), jnp.float32)  # x block scales
        + b((tokens, n), jnp.bfloat16)  # first expert's gate/up output
        + 2 * b((tokens, lanes), jnp.float32)  # ids and weights for the vector unit
        # what Mosaic keeps of one expert's dense down output and its weighted
        # form between the MXU and the accumulator
        + 2 * b((tokens, hidden), jnp.float32)
    )
    return ring + rows


def _rows_vmem_need(
    tokens: int,
    hidden: int,
    n: int,
    slots: int,
    tile_rows: tuple[int, ...],
    info: pltpu.TpuInfo,
) -> int:
    """VMEM bytes of every buffer the gathered-row kernel holds, padded to
    Mosaic tiles.

    Args:
      tokens: T, rows of x.
      hidden: H, model width.
      n: expert width on this rank (w1 is [H, 2n], w2 is [n, H]).
      slots: weight ring depth.
      tile_rows: the row-tile sizes; the gather buffers hold the largest.
      info: the TPU's lane and sublane counts.
    """
    b = functools.partial(tiled_bytes, info=info)
    nq = hidden // _Q_BLOCK
    lanes = info.num_lanes
    ring = slots * (
        b((hidden, 2 * n), jnp.float8_e4m3fn)  # w1
        + b((n, hidden), jnp.float8_e4m3fn)  # w2
        + b((1, 2 * n), jnp.float32)  # w1 scale
        + b((1, hidden), jnp.float32)  # w2 scale
    )
    rows = (
        2 * b((tokens, hidden), jnp.bfloat16)  # x in, out
        + 2 * b((tokens, hidden), jnp.float32)  # quantized x, accumulator
        + b((nq, tokens, lanes), jnp.float32)  # x block scales
        + b((max(tile_rows), hidden), jnp.float32)  # one tile's gathered rows
        + b((nq, max(tile_rows), lanes), jnp.float32)  # and their block scales
    )
    return ring + rows


def _fits(need: int, info: pltpu.TpuInfo) -> bool:
    """moe_tp_decode's rule: VMEM_HEADROOM times the planned bytes must stay
    within VMEM_FRACTION of the capacity."""
    return int(need * VMEM_HEADROOM) <= int(info.vmem_capacity_bytes * VMEM_FRACTION)


def _dense(
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    slots: int,
    info: pltpu.TpuInfo,
    global_num_experts: int | None = None,
) -> bool:
    """Whether moe_ring runs the dense kernel for these shapes: at most
    _DENSE_MAX_TOKENS tokens, its VMEM plan fits (its ring holds one expert more
    than the gathered-row kernel's, which wide experts may not leave room for)
    and the cost model does not put it above the gathered-row kernel."""
    return (
        tokens <= _DENSE_MAX_TOKENS
        and _fits(_dense_vmem_need(tokens, hidden, n, slots, info), info)
        and _prefers_dense(tokens, topk, num_experts, hidden, n, global_num_experts)
    )


def _vmem_limit(need: int, info: pltpu.TpuInfo) -> int:
    """The VMEM limit in bytes of a kernel that plans `need` bytes, by
    moe_tp_decode's rule: VMEM_HEADROOM times the plan."""
    return min(int(need * VMEM_HEADROOM), info.vmem_capacity_bytes)


def _narrow_tile_rows(tile_rows: tuple[int, ...], tokens: int) -> tuple[int, ...]:
    """Drop row-tile sizes strictly larger than the smallest one covering `tokens`."""
    kept = tuple(r for r in tile_rows if r < tokens)
    cap = next((r for r in tile_rows if r >= tokens), None)
    return kept + (cap,) if cap is not None else tile_rows


def fit_moe_ring(
    tokens: int,
    hidden: int,
    two_n: int,
    *,
    slots: int = _SLOTS,
    tile_rows: tuple[int, ...] = _TILE_ROWS,
) -> bool:
    """Whether the kernel can run these shapes: aligned, bit-compatible with
    gmm_v2, and within VMEM. There is no token cap of its own; the VMEM limit
    bounds the tokens (the row buffers grow with tokens * hidden)."""
    info = pltpu.get_tpu_info()
    n = two_n // 2
    # _down quantizes its lhs as one block, which is gmm_v2's rule only for
    # n <= _Q_BLOCK; wider experts would not match gmm_v2.
    if hidden % _Q_BLOCK or n % info.num_lanes or n > _Q_BLOCK or tokens < 1:
        return False
    # The gathered-row kernel is the fallback for every shape and the smaller
    # plan: where it does not fit, neither does the dense kernel.
    eff_tile_rows = _narrow_tile_rows(tuple(tile_rows), tokens)
    return _fits(_rows_vmem_need(tokens, hidden, n, slots, eff_tile_rows, info), info)


def _route(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    num_experts: int,
    tile_rows: tuple[int, ...] = _TILE_ROWS,
    interleave: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Groups the (token, expert) pairs by expert and lists the hit experts by
    tile size, in XLA, before the kernel.

    Every token has k pairs, one per expert it was routed to. The kernel wants
    them listed expert by expert, so that one expert's rows are contiguous, and
    it runs the hit experts one tile size at a time (see _TILE_ROWS).

    Args:
      topk_ids: int [T, k]. Expert id of each pair. Ids outside [0, E) are
        padding: they are listed after every real pair and never read.
      topk_weights: [T, k]. Routing weight of each pair.
      num_experts: E.
      tile_rows: row-tile sizes, see _TILE_ROWS.
      interleave: list the hit experts by id only, not by tile size first
        (see _INTERLEAVE_MIN_TOKENS). `ends` is computed the same either way.

    Returns:
      counts: int32 [E]. Number of pairs of each expert.
      offsets: int32 [E]. Where each expert's pairs start in the list.
      tok: int32 [T * k]. Token of each pair, in list order (by expert, then by
        the pair's original position).
      wt: f32 [T * k]. Routing weight of each pair, in list order.
      active: int32 [E]. Ids of the hit experts: first those whose pair count
        takes the smallest tile size, then the next size, and so on; by id
        within a size. Entries past the last hit expert are never read.
      ends: int32 [len(tile_rows)]. Where each tile size's experts end in
        `active`; the last entry is the number of hit experts.
    """
    tokens, k = topk_ids.shape
    p = tokens * k
    ids = topk_ids.reshape(p).astype(jnp.int32)
    valid = (ids >= 0) & (ids < num_experts)
    key = jnp.where(valid, ids, num_experts)
    expert = jnp.arange(num_experts, dtype=jnp.int32)
    counts = jnp.sum(
        (key[:, None] == expert[None, :]).astype(jnp.int32),
        axis=0,
    )
    # Scan-free exclusive prefix sum keeping E on the 128-lane minor axis.
    offsets = jnp.sum(
        (key[:, None] < expert[None, :]).astype(jnp.int32),
        axis=0,
    )
    slot = jnp.arange(p, dtype=jnp.int32)
    weights = topk_weights.reshape(p).astype(jnp.float32)
    if p <= _ROUTE_SORT_MAX_SMALL_PAIRS or p >= _ROUTE_SORT_MIN_LARGE_PAIRS:
        slot_bits = max(1, (max(p, 1) - 1).bit_length())
        if num_experts.bit_length() + slot_bits < 31:
            packed_key = jnp.left_shift(key, jnp.int32(slot_bits)) | slot
            packed_sorted, wt = jax.lax.sort(
                (packed_key, weights),
                dimension=0,
                is_stable=False,
                num_keys=1,
            )
            sorted_slot = jnp.bitwise_and(
                packed_sorted, jnp.int32((1 << slot_bits) - 1)
            )
        else:
            _, sorted_slot, wt = jax.lax.sort(
                (key, slot, weights),
                dimension=0,
                is_stable=False,
                num_keys=2,
            )
        if k > 0 and (k & (k - 1)) == 0:
            tok = jnp.right_shift(sorted_slot, jnp.int32(k.bit_length() - 1))
        else:
            tok = (sorted_slot // k).astype(jnp.int32)
    else:
        before = (key[None, :] < key[:, None]) | (
            (key[None, :] == key[:, None]) & (slot[None, :] < slot[:, None])
        )
        row = jnp.sum(before, axis=1, dtype=jnp.int32)
        hit = row[None, :] == slot[:, None]
        tok = jnp.sum(jnp.where(hit, (slot // k)[None, :], 0), axis=1, dtype=jnp.int32)
        wt = jnp.sum(jnp.where(hit, weights[None, :], 0.0), axis=1)
    # Tile-size class of each expert: 0 = not hit, c = uses tile_rows[c - 1]
    # (counts above the largest size stay in the last class). Keep E on the
    # minor axis ([C, E]) to avoid [E, C] 128-lane padding.
    lows = jnp.asarray((0,) + tuple(tile_rows[:-1]), jnp.int32)
    size_class = jnp.sum(counts[None, :] > lows[:, None], axis=0, dtype=jnp.int32)
    classes = jnp.arange(1, len(tile_rows) + 1, dtype=jnp.int32)
    hit_expert = size_class > 0
    ends = jnp.sum(
        hit_expert[None, :] & (size_class[None, :] <= classes[:, None]),
        axis=1,
        dtype=jnp.int32,
    )
    if interleave:
        order = jnp.where(hit_expert, 1, 2) * num_experts
    else:
        order = jnp.where(hit_expert, size_class, len(tile_rows) + 1) * num_experts
    order = order + expert
    place = jnp.sum(order[None, :] < order[:, None], axis=1, dtype=jnp.int32)
    active = jnp.sum(
        jnp.where(place[None, :] == expert[:, None], expert[None, :], 0),
        axis=1,
        dtype=jnp.int32,
    )
    return (
        counts.astype(jnp.int32),
        offsets.astype(jnp.int32),
        tok,
        wt,
        active,
        ends.astype(jnp.int32),
    )


def _pack_route_meta(
    counts: jax.Array,
    offsets: jax.Array,
    tok: jax.Array,
    wt: jax.Array,
    active: jax.Array,
    ends: jax.Array,
) -> tuple[jax.Array, tuple[int, int, int, int, int, int]]:
    """Pack the 6 routing arrays into one contiguous 1D int32 SMEM operand so
    XLA issues one VMEM->SMEM copy instead of six serialized copies."""
    wt_i32 = jax.lax.bitcast_convert_type(wt.astype(jnp.float32), jnp.int32)
    parts = (tok, wt_i32, counts, offsets, active, ends)
    offs = []
    pos = 0
    for arr in parts:
        offs.append(pos)
        pos += arr.size
    return jnp.concatenate(parts, axis=0), tuple(offs)


def _gate_up(
    xq: jax.Array,
    xs: list[jax.Array],
    w_ref: jax.Array,
    s_row: jax.Array,
    *,
    limit: float | None,
) -> jax.Array:
    """First matmul of one expert on the rows, then the activation.

    Computes x @ w1 the way gmm_v2 does, so the result is bit-identical. The H
    input columns are split into blocks of _Q_BLOCK (512). Each block's fp8 x
    fp8 product is rounded to bf16, multiplied by that block's x scale and by
    the weight's per-column scale, and the blocks are summed in bf16. The 2n
    outputs are a gate half and an up half; the result is
    silu(min(gate, limit)) * clip(up, -limit, limit).

    Args:
      xq: fp8 [M, H]. The rows, already quantized.
      xs: H / 512 arrays, f32 [M, lanes]. Each row's scale for each block,
        repeated across one lane group.
      w_ref: VMEM fp8 [H, 2n]. The expert's gate/up weights.
      s_row: f32 [1, 2n]. Their per-column scales.
      limit: SiLU clamp limit, or None for no clamp.

    Returns:
      bf16 [M, n].
    """
    m, h = xq.shape
    two_n = w_ref.shape[1]
    n = two_n // 2
    lanes = xs[0].shape[1]
    sdt = jnp.float32 if _FP32_MOE_SCALES else jnp.bfloat16
    acc = jnp.zeros((m, two_n), jnp.bfloat16)
    for b in range(h // _Q_BLOCK):
        part = jax.lax.dot_general(
            xq[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK].astype(jnp.float8_e4m3fn),
            w_ref[pl.ds(b * _Q_BLOCK, _Q_BLOCK), :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        sc = jnp.concatenate([xs[b]] * (two_n // lanes), axis=1)
        acc = acc + (part.astype(sdt) * sc.astype(sdt) * s_row.astype(sdt)).astype(
            jnp.bfloat16
        )
    gate, up = acc[:, :n], acc[:, n:]
    if limit is not None:
        gate = jnp.minimum(gate, limit)
        up = jnp.clip(up, -limit, limit)
    return (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(
        jnp.bfloat16
    )


def _down(mid: jax.Array, w_ref: jax.Array, s_row: jax.Array) -> jax.Array:
    """Second matmul of one expert on a block of rows: mid @ w2.

    gmm_v2 quantizes a matmul's input to fp8 with one scale per row per 512
    columns (its lhs_quant_block_size). Here each row gets a single scale over
    all n columns, which is the same thing only while n <= 512. fit_moe_ring
    refuses wider experts, so this is never called with n > 512. gmm_v2 also
    adds + 0 at the end (turning -0.0 into +0.0); both kernels only add this
    result, times a weight, into a +0-initialised f32 accumulator, where -0.0
    and +0.0 add the same, so that add is left out.

    Args:
      mid: bf16 [M, n]. Output of _gate_up.
      w_ref: VMEM fp8 [n, H]. The expert's down weights.
      s_row: f32 [1, H]. Their per-column scales.

    Returns:
      bf16 [M, H].
    """
    sdt = jnp.float32 if _FP32_MOE_SCALES else jnp.bfloat16
    scale = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / _FP8_MAX
    inv = jnp.where(scale == 0, 0, 1 / scale)
    part = jax.lax.dot_general(
        (mid * inv).astype(jnp.float8_e4m3fn),
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    return (part.astype(sdt) * scale.astype(sdt) * s_row.astype(sdt)).astype(
        jnp.bfloat16
    )


def _dense_kernel(
    ids_ref: jax.Array,  # SMEM int32 [T, k]. Expert of each (token, top-k slot) pair.
    idv_ref: jax.Array,  # VMEM int32 [T, k]. The same ids, for the vector unit.
    wtv_ref: jax.Array,  # VMEM f32 [T, k]. Routing weight of each pair.
    x_ref: jax.Array,  # VMEM bf16 [T, H]. Input rows.
    w1_hbm: jax.Array,  # HBM fp8 [E, H, 2n]. Gate/up weights.
    s1_hbm: jax.Array,  # HBM f32 [E, 1, 1, 2n]. Their per-column scales.
    w2_hbm: jax.Array,  # HBM fp8 [E, n, H]. Down weights.
    s2_hbm: jax.Array,  # HBM f32 [E, 1, 1, H]. Their per-column scales.
    o_ref: jax.Array,  # VMEM [T, H], x's dtype. Output rows.
    w1_buf: jax.Array,  # VMEM fp8 [slots + 1, H, 2n]. Ring: w1 of the experts in flight.
    s1_buf: jax.Array,  # VMEM f32 [slots + 1, 1, 2n]. Ring: their w1 scales.
    w2_buf: jax.Array,  # VMEM fp8 [slots + 1, n, H]. Ring: their w2.
    s2_buf: jax.Array,  # VMEM f32 [slots + 1, 1, H]. Ring: their w2 scales.
    sems: jax.Array,  # DMA semaphores [slots + 1, w1_chunks + w2_chunks + 2], one per copy.
    xq_ref: jax.Array,  # VMEM fp8 [T, H]. x quantized to fp8.
    xs_ref: jax.Array,  # VMEM f32 [nq, T, lanes]. x's scale per row per block.
    acc_ref: jax.Array,  # VMEM f32 [T, H]. Sum of weight * expert output.
    mid_ref: jax.Array,  # VMEM bf16 [T, n]. Gate/up output of the first hit expert.
    hit_ref: jax.Array,  # SMEM int32 [E + 1]. 1 if an expert has a pair (E: out of range).
    active_ref: jax.Array,  # SMEM int32 [E + 1]. Ids of the hit experts in ring order.
    *,
    limit: float | None,  # SiLU clamp limit, or None.
    slots: int,  # slots - 1 experts copied ahead; the ring holds slots + 1.
    w1_chunks: int,  # DMAs per expert's w1.
    w2_chunks: int,  # DMAs per expert's w2.
):
    """Dense kernel body (see _dense for when it runs). In the shapes: T
    tokens, k experts per token, E experts, H model width, n expert width,
    nq = H / 512 quantization blocks.

    Every hit expert runs on all T rows (an fp8 row tile of the MXU holds 32
    rows, so this costs little more than a gathered tile); each row's output
    is weighted by its routing weight to that expert, 0 for rows not routed to
    it. So nothing is gathered or scattered and no pair list is built. An expert
    that is inf or nan on a row not routed to it would still reach that row
    (0 * nan): finite weights and scales with the clamped SiLU rule it out.

    Ring order: token 0's first slots - 1 distinct experts (hit for sure: their
    copies start before anything else), then the other hit experts by id.
    The ring has slots + 1 buffers and keeps slots - 1 experts' copies in
    flight. The loop is software-pipelined by one stage: pass i runs gate/up
    of expert i and down of expert i - 1, two independent chains the
    scheduler interleaves (one's MXU weight pushes with the other's vector
    work), so expert i - 1's buffer is still in use during pass i.
    """
    t, h = x_ref.shape
    k = ids_ref.shape[1]
    num_experts, _, two_n = w1_hbm.shape
    n = two_n // 2
    nq = h // _Q_BLOCK
    lanes = xs_ref.shape[-1]
    h1 = h // w1_chunks
    n2 = n // w2_chunks
    ring = slots + 1
    pre_max = min(slots - 1, k)

    def weight_copies(e: jax.Array, slot: int | jax.Array) -> list:
        """The DMAs that copy expert e's weights and scales from HBM into ring
        slot `slot`: w1 in w1_chunks pieces, its scale, w2 in w2_chunks pieces,
        its scale. Each has its own semaphore."""
        out = []
        for c in range(w1_chunks):
            out.append(
                pltpu.make_async_copy(
                    w1_hbm.at[e, pl.ds(c * h1, h1), :],
                    w1_buf.at[slot, pl.ds(c * h1, h1), :],
                    sems.at[slot, c],
                )
            )
        out.append(
            pltpu.make_async_copy(
                s1_hbm.at[e, 0], s1_buf.at[slot], sems.at[slot, w1_chunks]
            )
        )
        for c in range(w2_chunks):
            out.append(
                pltpu.make_async_copy(
                    w2_hbm.at[e, pl.ds(c * n2, n2), :],
                    w2_buf.at[slot, pl.ds(c * n2, n2), :],
                    sems.at[slot, w1_chunks + 1 + c],
                )
            )
        out.append(
            pltpu.make_async_copy(
                s2_hbm.at[e, 0],
                s2_buf.at[slot],
                sems.at[slot, w1_chunks + 1 + w2_chunks],
            )
        )
        return out

    def valid(e):
        return (e >= 0) & (e < num_experts)

    # 1. Token 0's first distinct valid experts: start their copies now.
    npre = jnp.int32(0)
    seen = []  # (id, started) of token 0's earlier slots
    for j in range(k):
        e = ids_ref[0, j]
        ok = valid(e) & (npre < pre_max)
        for pe, started in seen:
            ok = ok & ~(started & (pe == e))

        @pl.when(ok)
        def _(e=e, s=npre):
            active_ref[s] = e
            for cp in weight_copies(e, s):
                cp.start()

        seen.append((e, ok))
        npre = npre + ok.astype(jnp.int32)
    # The m-th started expert (m < npre), as scalars for the pass over experts.
    firsts = [active_ref[m] for m in range(pre_max)]

    # x quantized once, as gmm_v2 quantizes each lhs block (bf16 scale and
    # inverse, no clip), while the first experts' weights are in flight. Rows
    # with no valid pair get 0 input and scale: every expert runs on every
    # row, so this keeps their output exactly 0 even where x is inf or nan
    # (rows never mix, so other rows are unaffected either way).
    idv = idv_ref[...]
    live = jnp.any((idv >= 0) & (idv < num_experts), axis=1, keepdims=True)
    for b in range(nq):
        blk = x_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK]
        scale = jnp.max(jnp.abs(blk), axis=1, keepdims=True) / _FP8_MAX
        scale = jnp.where(live, scale, 0)
        inv = jnp.where(scale == 0, 0, 1 / scale)
        xq_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK] = jnp.where(
            live, blk * inv, 0
        ).astype(jnp.float8_e4m3fn)
        xs_ref[b] = jnp.broadcast_to(scale.astype(jnp.float32), (t, lanes))
    acc_ref[...] = jnp.zeros_like(acc_ref)

    # Hit experts: mark, then list them by id after token 0's.
    def zero(e, c):
        hit_ref[e] = jnp.int32(0)
        return c

    jax.lax.fori_loop(0, num_experts + 1, zero, 0, unroll=8)

    def mark(tt, c):
        for j in range(k):
            e = ids_ref[tt, j]
            hit_ref[jnp.where(valid(e), e, num_experts)] = jnp.int32(1)
        return c

    jax.lax.fori_loop(0, t, mark, 0)

    def scan(e, nu):
        started = jnp.bool_(False)
        for m, pe in enumerate(firsts):
            started = started | ((m < npre) & (pe == e))
        active_ref[nu] = e
        return nu + ((hit_ref[e] > 0) & ~started).astype(jnp.int32)

    n_u = jax.lax.fori_loop(0, num_experts, scan, npre, unroll=8)

    for s in range(slots - 1):

        @pl.when((s >= npre) & (s < n_u))
        def _(s=s):
            for cp in weight_copies(active_ref[s], s):
                cp.start()

    def start_ahead(i):
        """Starts the copies of hit expert i + slots - 1, if there is one."""

        @pl.when(i + slots - 1 < n_u)
        def _():
            nxt = i + slots - 1
            for cp in weight_copies(active_ref[nxt], nxt % ring):
                cp.start()

    def wait(i):
        for cp in weight_copies(active_ref[i], i % ring):
            cp.wait()

    def gate_up(i):
        b = i % ring
        return _gate_up(
            xq_ref[...],
            [xs_ref[q] for q in range(nq)],
            w1_buf.at[b],
            s1_buf[b],
            limit=limit,
        )

    def down(i, hmid):
        """Down of hit expert i, added into acc_ref with each row's routing
        weight to it."""
        b = i % ring
        e = active_ref[i]
        coef = jnp.sum(
            jnp.where(idv_ref[...] == e, wtv_ref[...], 0.0), axis=1, keepdims=True
        )
        y = _down(hmid, w2_buf.at[b], s2_buf[b]).astype(jnp.float32)
        acc_ref[...] += y * coef

    @pl.when(n_u > 0)
    def _():
        start_ahead(0)
        wait(0)
        mid_ref[...] = gate_up(0)

    def body(i, hmid):
        start_ahead(i)
        wait(i)
        nxt = gate_up(i)
        down(i - 1, hmid)
        return nxt

    last = jax.lax.fori_loop(1, n_u, body, mid_ref[...])

    @pl.when(n_u > 0)
    def _():
        down(n_u - 1, last)

    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _rows_kernel(
    meta_ref: jax.Array,  # SMEM int32 [2 * T * k + 3 * E + len(exec_tiles)]. Packed routing metadata.
    x_ref: jax.Array,  # VMEM bf16 [T, H]. Input rows.
    w1_hbm: jax.Array,  # HBM fp8 [E, H, 2n]. Gate/up weights.
    s1_hbm: jax.Array,  # HBM f32 [E, 1, 1, 2n]. Their per-column scales.
    w2_hbm: jax.Array,  # HBM fp8 [E, n, H]. Down weights.
    s2_hbm: jax.Array,  # HBM f32 [E, 1, 1, H]. Their per-column scales.
    o_ref: jax.Array,  # VMEM [T, H], x's dtype. Output rows.
    w1_buf: jax.Array,  # VMEM fp8 [slots, H, 2n]. Ring: w1 of the experts in flight.
    s1_buf: jax.Array,  # VMEM f32 [slots, 1, 2n]. Ring: their w1 scales.
    w2_buf: jax.Array,  # VMEM fp8 [slots, n, H]. Ring: their w2.
    s2_buf: jax.Array,  # VMEM f32 [slots, 1, H]. Ring: their w2 scales.
    sems: jax.Array,  # DMA semaphores [slots, w1_chunks + w2_chunks + 2], one per copy.
    xq_ref: jax.Array,  # VMEM f32 [T, H]. x quantized to fp8 values.
    xs_ref: jax.Array,  # VMEM f32 [nq, T, lanes]. x's scale per row per block.
    acc_ref: jax.Array,  # VMEM f32 [T, H]. Sum of weight * expert output.
    xg_ref: jax.Array,  # VMEM f32 [R, H]. One row tile gathered from xq_ref.
    xsg_ref: jax.Array,  # VMEM f32 [nq, R, lanes]. That tile's block scales.
    *,
    limit: float | None,  # SiLU clamp limit, or None.
    slots: int,  # Weight ring depth.
    w1_chunks: int,  # DMAs per expert's w1.
    w2_chunks: int,  # DMAs per expert's w2.
    exec_tiles: tuple[tuple[int, bool], ...],  # (tile_rows, multi) per class.
    meta_offsets: tuple[int, int, int, int, int, int],  # (tok, wt, counts, offsets, active, ends).
    interleave: bool = False,  # One id-ordered loop, tile size picked per expert.
):
    """Gathered-row kernel body (when the dense one does not run). In the
    shapes: T tokens, k experts per token, E experts, H model width, n expert
    width, nq = H / 512 quantization blocks, R = max(tm for tm, _ in exec_tiles)."""
    t, h = x_ref.shape
    num_experts, _, two_n = w1_hbm.shape
    n = two_n // 2
    nq = h // _Q_BLOCK
    lanes = xs_ref.shape[-1]
    h1 = h // w1_chunks
    n2 = n // w2_chunks
    tok_off, wt_off, counts_off, offsets_off, active_off, ends_off = meta_offsets
    assert tok_off == 0

    def weight_copies(i: int | jax.Array, slot: int | jax.Array) -> list:
        """The DMAs that copy the i-th hit expert's weights and scales from HBM
        into ring slot `slot`: w1 in w1_chunks pieces, its scale, w2 in
        w2_chunks pieces, its scale. Each has its own semaphore."""
        e = meta_ref[active_off + i]
        out = []
        for c in range(w1_chunks):
            out.append(
                pltpu.make_async_copy(
                    w1_hbm.at[e, pl.ds(c * h1, h1), :],
                    w1_buf.at[slot, pl.ds(c * h1, h1), :],
                    sems.at[slot, c],
                )
            )
        out.append(
            pltpu.make_async_copy(
                s1_hbm.at[e, 0], s1_buf.at[slot], sems.at[slot, w1_chunks]
            )
        )
        for c in range(w2_chunks):
            out.append(
                pltpu.make_async_copy(
                    w2_hbm.at[e, pl.ds(c * n2, n2), :],
                    w2_buf.at[slot, pl.ds(c * n2, n2), :],
                    sems.at[slot, w1_chunks + 1 + c],
                )
            )
        out.append(
            pltpu.make_async_copy(
                s2_hbm.at[e, 0],
                s2_buf.at[slot],
                sems.at[slot, w1_chunks + 1 + w2_chunks],
            )
        )
        return out

    # active lists the hit experts one tile class after another; ends[k] is
    # where class k's experts end, and the last one is the number of hit experts.
    ends = [meta_ref[ends_off + k] for k in range(len(exec_tiles))]
    n_u = ends[-1]

    # The first slots - 1 hit experts' copies start before the loop.
    for s in range(slots - 1):

        @pl.when(s < n_u)
        def _(s=s):
            for cp in weight_copies(s, s):
                cp.start()

    # x quantized once, as gmm_v2 quantizes each lhs block (bf16 scale and
    # inverse, no clip), while the first experts' weights are in flight.
    for b in range(nq):
        blk = x_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK]
        scale = jnp.max(jnp.abs(blk), axis=1, keepdims=True) / _FP8_MAX
        inv = jnp.where(scale == 0, 0, 1 / scale)
        xq_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK] = (
            (blk * inv).astype(jnp.float8_e4m3fn).astype(jnp.float32)
        )
        xs_ref[b] = jnp.broadcast_to(scale.astype(jnp.float32), (t, lanes))
    acc_ref[...] = jnp.zeros_like(acc_ref)

    def run_expert_tile(
        slot: jax.Array, base: jax.Array, rem: jax.Array, tm: int
    ) -> None:
        """Runs one row tile of the expert in ring slot `slot`: gathers pairs
        base .. base + min(rem, tm) - 1 of the pair list into a tm-row buffer,
        runs gate/up, the activation and down on it, and adds each real row's
        output times its routing weight into acc_ref. `rem` is how many of the
        expert's pairs are left from `base`; rows past it repeat the last pair
        and are not added."""
        for j in range(tm):
            tj = meta_ref[base + jnp.minimum(j, rem - 1)]
            xg_ref[pl.ds(j, 1), :] = xq_ref[pl.ds(tj, 1), :]
            for b in range(nq):
                xsg_ref[b, pl.ds(j, 1), :] = xs_ref[b, pl.ds(tj, 1), :]
        hmid = _gate_up(
            xg_ref[0:tm, :],
            [xsg_ref[b, 0:tm, :] for b in range(nq)],
            w1_buf.at[slot],
            s1_buf[slot],
            limit=limit,
        )
        y = _down(hmid, w2_buf.at[slot], s2_buf[slot]).astype(jnp.float32)
        for j in range(tm):

            @pl.when(j < rem)
            def _(j=j):
                tj = meta_ref[base + j]
                wt = jax.lax.bitcast_convert_type(
                    meta_ref[base + (wt_off + j)], jnp.float32
                )
                acc_ref[pl.ds(tj, 1), :] += y[j : j + 1, :] * wt

    def run_expert(
        slot: jax.Array, off: jax.Array, cnt: jax.Array, tm: int, multi: bool
    ) -> None:
        if multi:

            def more(r, c2):
                run_expert_tile(slot, off + r * tm, cnt - r * tm, tm)
                return c2

            jax.lax.fori_loop(0, pl.cdiv(cnt, tm), more, 0)
        else:
            run_expert_tile(slot, off, cnt, tm)

    def ring_step(i: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        slot = i % slots

        @pl.when(i + slots - 1 < n_u)
        def _():
            nxt = i + slots - 1
            for cp in weight_copies(nxt, nxt % slots):
                cp.start()

        for cp in weight_copies(i, slot):
            cp.wait()
        e = meta_ref[active_off + i]
        return slot, meta_ref[offsets_off + e], meta_ref[counts_off + e]

    def ring_loop(lo: jax.Array, hi: jax.Array, tm: int, multi: bool) -> None:
        """Runs hit experts lo..hi-1, all of one tile size tm."""

        def body(i, carry):
            slot, off, cnt = ring_step(i)
            run_expert(slot, off, cnt, tm, multi)
            return carry

        jax.lax.fori_loop(lo, hi, body, 0)

    if interleave:
        lows = (0,) + tuple(tm for tm, _ in exec_tiles[:-1])

        def body(i, carry):
            slot, off, cnt = ring_step(i)
            for k, (tm, multi) in enumerate(exec_tiles):
                in_class = cnt > lows[k]
                if k < len(exec_tiles) - 1:
                    in_class = jnp.logical_and(in_class, cnt <= tm)

                @pl.when(in_class)
                def _(tm=tm, multi=multi):
                    run_expert(slot, off, cnt, tm, multi)

            return carry

        jax.lax.fori_loop(0, n_u, body, 0)
    else:
        lo = jnp.int32(0)
        for k, (tm, multi) in enumerate(exec_tiles):
            ring_loop(lo, ends[k], tm, multi=multi)
            lo = ends[k]
    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def moe_ring(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    clamp_limit: float | None,
    *,
    slots: int = _SLOTS,
    w1_chunks: int = _W1_CHUNKS,
    w2_chunks: int = _W2_CHUNKS,
    tile_rows: tuple[int, ...] = _TILE_ROWS,
    global_num_experts: int | None = None,
    interleave: bool | None = None,
) -> jax.Array:
    """The routed-expert output of one MoE call: sum over each token's k experts
    of weight * expert(x).

    Args:
      x: bf16 [T, H]. Input rows.
      topk_ids: int [T, k]. Experts of each token; ids outside [0, E) add nothing.
      topk_weights: [T, k]. Their routing weights.
      w1: fp8 [E, H, 2n]. Gate/up weights.
      w1_scale: f32 [E, 1, 1, 2n]. Their per-column scales.
      w2: fp8 [E, n, H]. Down weights.
      w2_scale: f32 [E, 1, 1, H]. Their per-column scales.
      clamp_limit: SiLU clamp limit, or None.
      slots: slots - 1 experts are copied ahead.
      w1_chunks: DMAs per expert's w1 (split along H).
      w2_chunks: DMAs per expert's w2 (split along n).
      tile_rows: row-tile sizes of the gathered-row kernel (see _dense and
        _TILE_ROWS).
      global_num_experts: experts across all EP ranks, for the choice between
        the two kernels (_dense). None means all of them are local.
      interleave: run gathered-row hit experts in one id-ordered loop; None
        means T >= _INTERLEAVE_MIN_TOKENS.

    Returns:
      [T, H], x's dtype.
    """
    tokens, hidden = x.shape
    num_experts, _, two_n = w1.shape
    n = two_n // 2
    k = topk_ids.shape[1]
    assert slots >= 2 and hidden % w1_chunks == 0 and n % w2_chunks == 0
    assert list(tile_rows) == sorted(set(tile_rows)) and min(tile_rows) >= 1
    tile_rows = _narrow_tile_rows(tuple(tile_rows), tokens)
    info = pltpu.get_tpu_info()
    s1 = w1_scale.astype(jnp.float32)
    s2 = w2_scale.astype(jnp.float32)
    nq = hidden // _Q_BLOCK
    lanes = info.num_lanes
    dense = _dense(tokens, k, num_experts, hidden, n, slots, info, global_num_experts)
    if dense:
        need = _dense_vmem_need(tokens, hidden, n, slots, info)
    else:
        need = _rows_vmem_need(tokens, hidden, n, slots, tile_rows, info)
    assert _fits(need, info), "moe_ring does not fit VMEM; check fit_moe_ring first"
    limit = _vmem_limit(need, info)
    nsem = w1_chunks + w2_chunks + 2
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    if not dense:
        if len(tile_rows) == 1 and tokens <= tile_rows[0]:
            if tokens * k <= tile_rows[0]:
                route_tile_rows = tile_rows
                exec_tiles = ((tile_rows[0], False),)
            else:
                route_tile_rows = (tile_rows[0], tile_rows[0])
                exec_tiles = ((tile_rows[0], False), (tile_rows[0], True))
        else:
            route_tile_rows = tile_rows
            exec_tiles = tuple(
                (tm, i == len(tile_rows) - 1) for i, tm in enumerate(tile_rows)
            )
        if interleave is None:
            interleave = tokens >= _INTERLEAVE_MIN_TOKENS
        interleave = bool(interleave) and len(exec_tiles) > 1
        counts, offsets, tok, wt, active, ends = _route(
            topk_ids, topk_weights, num_experts, route_tile_rows, interleave=interleave
        )
        meta, meta_offsets = _pack_route_meta(counts, offsets, tok, wt, active, ends)
        max_tile = max(tile_rows)
        return pl.pallas_call(
            functools.partial(
                _rows_kernel,
                limit=clamp_limit,
                slots=slots,
                w1_chunks=w1_chunks,
                w2_chunks=w2_chunks,
                exec_tiles=exec_tiles,
                meta_offsets=meta_offsets,
                interleave=interleave,
            ),
            out_shape=jax.ShapeDtypeStruct((tokens, hidden), x.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[vmem, hbm, hbm, hbm, hbm],
                out_specs=vmem,
                scratch_shapes=[
                    pltpu.VMEM((slots, hidden, two_n), jnp.float8_e4m3fn),
                    pltpu.VMEM((slots, 1, two_n), jnp.float32),
                    pltpu.VMEM((slots, n, hidden), jnp.float8_e4m3fn),
                    pltpu.VMEM((slots, 1, hidden), jnp.float32),
                    pltpu.SemaphoreType.DMA((slots, nsem)),
                    pltpu.VMEM((tokens, hidden), jnp.float32),
                    pltpu.VMEM((nq, tokens, lanes), jnp.float32),
                    pltpu.VMEM((tokens, hidden), jnp.float32),
                    pltpu.VMEM((max_tile, hidden), jnp.float32),
                    pltpu.VMEM((nq, max_tile, lanes), jnp.float32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=limit),
            name=(
                f"moe_ring_{tokens}x{k}_{num_experts}x{hidden}x{two_n}_s{slots}"
                + ("_il" if interleave else "")
            ),
        )(meta, x, w1, s1, w2, s2)
    ids = topk_ids.astype(jnp.int32)
    return pl.pallas_call(
        functools.partial(
            _dense_kernel,
            limit=clamp_limit,
            slots=slots,
            w1_chunks=w1_chunks,
            w2_chunks=w2_chunks,
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[vmem, vmem, vmem, hbm, hbm, hbm, hbm],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((slots + 1, hidden, two_n), jnp.float8_e4m3fn),
                pltpu.VMEM((slots + 1, 1, two_n), jnp.float32),
                pltpu.VMEM((slots + 1, n, hidden), jnp.float8_e4m3fn),
                pltpu.VMEM((slots + 1, 1, hidden), jnp.float32),
                pltpu.SemaphoreType.DMA((slots + 1, nsem)),
                pltpu.VMEM((tokens, hidden), jnp.float8_e4m3fn),
                pltpu.VMEM((nq, tokens, lanes), jnp.float32),
                pltpu.VMEM((tokens, hidden), jnp.float32),
                pltpu.VMEM((tokens, n), jnp.bfloat16),
                pltpu.SMEM((num_experts + 1,), jnp.int32),
                pltpu.SMEM((num_experts + 1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=limit),
        name=f"moe_ring_{tokens}x{k}_{num_experts}x{hidden}x{two_n}_s{slots}",
    )(
        ids,
        ids,
        topk_weights.astype(jnp.float32),
        x,
        w1,
        s1,
        w2,
        s2,
    )


# Cost model: TensorCore cycles of one call on tpu7x, for this kernel
# (_dense_cycles, _rows_cycles) and for the gmm_v2 path it replaces
# (_gmm_cycles). Only their differences matter (_prefers_dense, prefers_ring).
# The numbers are read from compiled schedules; only the stalls of moe_ring's
# row passes are fitted to timings. Each is explained where it is used. PR #2468's
# description links the write-up of how they were read and how to re-derive
# them, which is needed after changing _dense_kernel, _rows_kernel, _route,
# _TILE_ROWS or _SLOTS, or when gmm_v2 or the compiler changes.

# The model counts work in the blocks the hardware moves:
#   VMEM tile: 4096 bytes ([8, 128] f32 or int32, [16, 128] bf16, [32, 128] fp8).
#   row block: one row of 128 columns.
_VMEM_TILE_BYTES = 4096
_ROW_BLOCK_COLUMNS = 128

# XLA's DMA model for tpu7x (kGhostfish in dma_latency_model.cc): a copy takes a
# latency plus its bytes at a bandwidth.
_HBM_BYTES_PER_CYCLE = 1688
_HBM_TO_VMEM_LATENCY = 692
_VMEM_TO_HBM_LATENCY = 594
_SMEM_BYTES_PER_CYCLE = 32
_VMEM_TO_SMEM_LATENCY = 578
_HBM_TO_SMEM_LATENCY = 722


class _Tpu7xInfo(NamedTuple):
    """The pltpu.TpuInfo fields _dense reads, for tpu7x: the cost model must
    decide without a TPU at hand (unit tests run it on CPU hosts)."""

    num_lanes: int = 128
    num_sublanes: int = 8
    vmem_capacity_bytes: int = 64 << 20


def _vmem_tiles(num_bytes: int) -> int:
    return pl.cdiv(num_bytes, _VMEM_TILE_BYTES)


def _expected_experts_with_rows(
    tokens: int,
    topk: int,
    num_experts: int,
    global_num_experts: int | None = None,
) -> list[float]:
    """Expected number of local experts routed c of the tokens, c = 0..tokens,
    under uniform routing: what the trace-time choice assumes, since the real
    routing is only known at run time.

    Args:
      tokens: T, input token count.
      topk: k, distinct experts picked per token across all EP ranks.
      num_experts: local experts stored on this rank.
      global_num_experts: total experts across all EP ranks. None means EP = 1
        (every expert is local, so global_num_experts == num_experts).
    """
    total_experts = global_num_experts or num_experts
    p = min(1.0, topk / total_experts)
    return [
        num_experts * math.comb(tokens, c) * p**c * (1.0 - p) ** (tokens - c)
        for c in range(tokens + 1)
    ]


def _output_cycles(tokens: int, hidden: int) -> float:
    """moe_ring's epilogue: 171 cycles plus 0.72 per VMEM tile of x to cast the
    [tokens, hidden] output to bf16, which XLA then copies to HBM."""
    return (
        171
        + 0.72 * _vmem_tiles(2 * tokens * hidden)
        + _VMEM_TO_HBM_LATENCY
        + 2 * tokens * hidden / _HBM_BYTES_PER_CYCLE
    )


def _dense_cycles(
    experts_with_rows: Sequence[float], tokens: int, hidden: int, n: int
) -> float:
    """Cycles of one dense-kernel call in which experts_with_rows[c] experts
    have c rows each; only how many experts are hit matters.

    Args:
      experts_with_rows: see _expected_experts_with_rows.
      tokens: T, at most _DENSE_MAX_TOKENS.
      hidden: H, model width.
      n: expert width on this rank.
    """
    experts_hit = sum(experts_with_rows[1:])
    weight_bytes = 3 * hidden * n  # one expert: w1 [H, 2n] + w2 [n, H], fp8
    copy = weight_bytes / _HBM_BYTES_PER_CYCLE
    # Before the kernel XLA copies the ids into SMEM (one 128-word row per
    # token) and the ids, weights and x into VMEM, the copies overlapping.
    inputs = _HBM_TO_SMEM_LATENCY + 4 * tokens * 128 / _SMEM_BYTES_PER_CYCLE
    # One pass of the loop (gate/up of one expert next to down of the previous
    # one). Its schedule, read from the LLO of the compiled kernel at 45 shapes
    # (T 2 to 96, hidden 2048 to 8192, width 128 to 512), is 145 cycles, plus
    # 0.70 per VMEM tile of the expert's weights (their MXU pushes), plus 2.07
    # per f32 vreg of the down output (8 rows x 128 columns), within 14%. The
    # gate/up epilogue hides under the rest at every width. Timed, a pass
    # takes 388 cycles more (it issues and waits for the copies) and 1.07 times
    # that (stalls the schedule does not show).
    down_vregs = pl.cdiv(tokens, 8) * (hidden // _ROW_BLOCK_COLUMNS)
    run = 388 + 1.07 * (145 + 0.70 * _vmem_tiles(weight_bytes) + 2.07 * down_vregs)
    # The copies stream back to back from the kernel's start (token 0's
    # experts' copies start before the routing scan, which they hide), an
    # expert costs the longer of its copy and its pass, and the last expert's
    # pass follows its copy.
    last = min(1.0, experts_hit) * (_HBM_TO_VMEM_LATENCY + run)
    return inputs + experts_hit * max(run, copy) + last + _output_cycles(tokens, hidden)


def _rows_cycles(
    experts_with_rows: Sequence[float],
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    pass_stalls: float = 1.0,
) -> float:
    """Cycles of one gathered-row call (_route's XLA ops included) in which
    experts_with_rows[c] experts have c rows each.

    The kernel's cycle counts below were read from the compiled kernel: its
    schedule (the LLO dump) has one bundle of instructions per cycle, so the
    cycles of one pass of a loop are its bundles. They were read for 7 weight
    shapes (96 to 288 experts, hidden 2048 to 8192, width 128 to 512), 2 to 256
    tokens and top-k 8 and 16, and each "cycles per block" is the least-squares
    slope over those kernels. It is not a whole number because one cycle issues
    several instructions (up to 3 vector loads, 2 stores, 4 ALU and 2 MXU
    operations): the 256 row blocks of an 8-row tile at hidden 4096 take 204
    cycles. pass_stalls scales the passes of the loop over experts, for stalls
    the schedule does not show.
    """
    pairs = tokens * topk
    x_tiles = _vmem_tiles(2 * tokens * hidden)  # x, bf16 [T, H]
    weight_bytes = 3 * hidden * n  # one expert: w1 [H, 2n] + w2 [n, H], fp8
    weight_tiles = _vmem_tiles(weight_bytes)
    row_blocks = hidden // _ROW_BLOCK_COLUMNS  # in one row of x
    copy = weight_bytes / _HBM_BYTES_PER_CYCLE
    experts_hit = sum(experts_with_rows[1:])
    # XLA before the kernel. _route and the op calls around it: 4003 cycles,
    # plus 10.2 per VMEM tile of the experts x experts compare that orders the
    # hit experts, plus 5.76 per tile of the pairs x pairs compares that order
    # the pairs (int32, 1024 compares per tile). The last one is the 4096-pair
    # count; it overstates 2048 pairs by 7k cycles.
    compares_per_tile = _VMEM_TILE_BYTES // 4
    route = (
        4003
        + 10.2 * pl.cdiv(num_experts * num_experts, compares_per_tile)
        + 5.76 * pl.cdiv(pairs * pairs, compares_per_tile)
    )
    # Meanwhile XLA copies both scale arrays and x into VMEM.
    scale_bytes = 4 * num_experts * (2 * n + hidden) + 2 * tokens * hidden
    scales = _HBM_TO_VMEM_LATENCY + scale_bytes / _HBM_BYTES_PER_CYCLE
    # counts, offsets, tok, active, ends and wt go to SMEM, counted one copy
    # after another.
    smem = (
        6 * _VMEM_TO_SMEM_LATENCY
        + 4 * (3 * num_experts + 2 * pairs) / _SMEM_BYTES_PER_CYCLE
    )
    # Kernel prologue: 514 cycles, plus 3.06 per tile of x to quantize it and
    # zero the accumulator.
    prologue = 514 + 3.06 * x_tiles
    # One expert's weights. The copies in flight share the bandwidth, so in the
    # loop an expert costs the longer of its copy and its row tiles; the first
    # expert's copy also pays the latency, less the prologue it overlaps.
    first_copy = min(1.0, experts_hit) * max(
        0.0, _HBM_TO_VMEM_LATENCY + copy - prologue
    )
    # One row tile through one expert, by tile size: (cycles, plus per row
    # block of the tile, plus per VMEM tile of the expert's weights). The row
    # blocks are the gather and the add into the accumulator; a weight tile is
    # one MXU operand.
    tile_cycles = {8: (933, 0.80, 0.99), 16: (1235, 0.93, 0.99), 32: (1703, 1.08, 0.85)}
    # A padding row skips its add: 9 cycles plus 0.75 per row block.
    row_add = 9 + 0.75 * row_blocks
    # An expert of the last tile size also runs its tile loop's 181 cycles.
    tile_loop = 181
    experts = 0.0
    for rows_routed, count in enumerate(experts_with_rows):
        if rows_routed == 0 or count == 0:
            continue
        rows = next((r for r in _TILE_ROWS if rows_routed <= r), _TILE_ROWS[-1])
        tiles = pl.cdiv(rows_routed, rows)
        const, per_row_block, per_weight_tile = tile_cycles[rows]
        run = tiles * (
            const + per_row_block * rows * row_blocks + per_weight_tile * weight_tiles
        )
        run -= (tiles * rows - rows_routed) * row_add
        if rows == _TILE_ROWS[-1]:
            run += tile_loop
        experts += count * max(pass_stalls * run, copy)
    output = _output_cycles(tokens, hidden)
    return max(route, scales) + smem + prologue + first_copy + experts + output


def _prefers_dense(
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    global_num_experts: int | None = None,
) -> bool:
    """Whether the dense kernel's modelled cycles are at most
    _DENSE_UNIFORM_SLACK times the gathered-row kernel's, uniform routing."""
    ewr = _expected_experts_with_rows(tokens, topk, num_experts, global_num_experts)
    # The dense passes are modelled with their timed stalls, so the gathered-row
    # ones are too: 1.1 times their schedule, from calls of 64 to 256 tokens
    # that they, not the weight copies, bound. prefers_ring leaves it out, as
    # its gmm_v2 cycles are plain schedule counts.
    rows = _rows_cycles(ewr, tokens, topk, num_experts, hidden, n, pass_stalls=1.1)
    return _dense_cycles(ewr, tokens, hidden, n) <= _DENSE_UNIFORM_SLACK * rows


def _gmm_cycles(
    experts_hit: float,
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    global_num_experts: int | None = None,
) -> float:
    """Cycles of the gmm_v2 path for one call that hits experts_hit local experts.

    gmm_v2 runs two kernels (gate/up, then down). Each scans all the local
    experts' groups, then runs one step per (expert, row tile) over this rank's
    owned rows. The cycle counts were read from their compiled schedules the
    same way as in _rows_cycles.
    """
    total_experts = global_num_experts or num_experts
    pairs = tokens * topk
    owned_pairs = pairs * num_experts / total_experts
    # gmm_v2's row tile: x_sorted's leading dim (pairs) rounded up to a power
    # of two, 16 to 128 rows. Only owned_pairs rows belong to this rank's
    # experts, so gmm_v2 visits ceil(owned_pairs / tile_rows) row tiles.
    tile_rows = min(128, max(16, 1 << (pairs - 1).bit_length()))
    tiles = max(1, math.ceil(owned_pairs / tile_rows))
    steps = experts_hit + tiles - 1 if experts_hit > 0 else 0.0
    # XLA / SparseCore around the two kernels gathers the owned rows and adds
    # the results back: 3387 cycles, plus 3.27 per VMEM tile of the sorted rows
    # (bf16 [owned_pairs, H]): 2 to gather them and 1.1 to combine the output.
    # From 512 pairs XLA gathers in loops whose trip counts depend on the data;
    # 13.4 per tile is their static count and the roughest number here.
    sorted_row_tiles = _vmem_tiles(2 * math.ceil(owned_pairs) * hidden)
    total = 3387 + (3.27 if pairs < 512 else 13.4) * sorted_row_tiles
    # dma.general, which moves the row tiles, in XLA's DMA model.
    strided_latency, strided_bytes_per_cycle = 2796, 343
    # Per kernel: one step's cycles as (constant, per VMEM tile of the step's
    # weights, per tile row, per VMEM tile of the bf16 [tile_rows, H] side of
    # the row tile); its straight-line cycles; the bytes of one step's weights,
    # of a row tile coming in and of one going out.
    kernels = (
        (  # gate/up: [tile_rows, H] in, [tile_rows, n] out
            (578, 1.12, 2.27, 0.40),
            150,
            2 * hidden * n,
            2 * tile_rows * hidden,
            2 * tile_rows * n,
        ),
        (  # down: [tile_rows, n] in, [tile_rows, H] out
            (687, 0.51, -0.21, 2.28),
            135,
            hidden * n,
            2 * tile_rows * n,
            2 * tile_rows * hidden,
        ),
    )
    for step_cycles, fixed, weight_bytes, in_bytes, out_bytes in kernels:
        const, per_weight_tile, per_row, per_row_tile = step_cycles
        step = (
            const
            + per_weight_tile * _vmem_tiles(weight_bytes)
            + per_row * tile_rows
            + per_row_tile * _vmem_tiles(2 * tile_rows * hidden)
        )
        # The group scan: the group sizes come to SMEM, then 37 cycles per
        # expert and 17 per step.
        scan = (
            _HBM_TO_SMEM_LATENCY
            + 4 * num_experts / _SMEM_BYTES_PER_CYCLE
            + 37 * num_experts
            + 17 * steps
        )
        # A step starts the next step's weight copy 110 cycles in and waits for
        # its own 240 cycles in, so a copy has one step plus 130 cycles.
        weight_copy = _HBM_TO_VMEM_LATENCY + weight_bytes / _HBM_BYTES_PER_CYCLE
        weight_wait = weight_copy + steps * max(0.0, weight_copy - step - 130)
        # The first row tile in and the last one out are waited for in full. A
        # later tile comes in during the step before it; a tile goes out while
        # the next tile's steps run, which is not counted.
        row_in = strided_latency + in_bytes / strided_bytes_per_cycle
        row_out = strided_latency + out_bytes / strided_bytes_per_cycle
        row_wait = row_in + row_out + (tiles - 1) * max(0.0, row_in - step)
        total += fixed + scan + steps * step + weight_wait + row_wait
    return total


def ring_cost_cycles(
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    global_num_experts: int | None = None,
) -> float:
    """Modelled cycles of one moe_ring call under uniform routing, for the
    kernel _dense picks on tpu7x."""
    ewr = _expected_experts_with_rows(tokens, topk, num_experts, global_num_experts)
    if _dense(
        tokens,
        topk,
        num_experts,
        hidden,
        n,
        _SLOTS,
        _Tpu7xInfo(),
        global_num_experts,
    ):
        return _dense_cycles(ewr, tokens, hidden, n)
    return _rows_cycles(ewr, tokens, topk, num_experts, hidden, n)


def gmm_cost_cycles(
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    global_num_experts: int | None = None,
) -> float:
    """Modelled cycles of the gmm_v2 path for the same call under uniform routing."""
    ewr = _expected_experts_with_rows(tokens, topk, num_experts, global_num_experts)
    return _gmm_cycles(
        num_experts - ewr[0],
        tokens,
        topk,
        num_experts,
        hidden,
        n,
        global_num_experts,
    )


def prefers_ring(
    tokens: int,
    topk: int,
    num_experts: int,
    hidden: int,
    n: int,
    global_num_experts: int | None = None,
) -> bool:
    """Whether the model puts this call's moe_ring cycles under its gmm_v2 cycles."""
    return ring_cost_cycles(
        tokens, topk, num_experts, hidden, n, global_num_experts
    ) < gmm_cost_cycles(tokens, topk, num_experts, hidden, n, global_num_experts)


def maybe_moe_ring(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    *,
    activation_name: str,
    no_combine: bool,
    expert_group_offset: int | jax.Array = 0,
    global_num_experts: int = 0,
    w_quant_bits: int,
) -> jax.Array | None:
    """The ring kernel's output for a fused-MoE call it covers, else None.

    Covers bf16 tokens, unbiased FP8 experts with per-channel scales and the
    clamped SiLU, where the kernel fits VMEM (fit_moe_ring) and the cost model
    puts it under gmm_v2 (prefers_ring). Under expert parallelism,
    expert_group_offset is this rank's first global expert id (an int or a
    traced scalar): pairs routed to other ranks' experts contribute nothing
    here, and the caller's reduction over the EP group sums the ranks."""
    if not activation_name.startswith("silu_and_mul_clamp:"):
        return None
    clamp_limit = float(activation_name.split(":", 1)[1])
    tokens, hidden = hidden_states.shape
    num_experts, w1_k, two_n = w1.shape
    total_experts = global_num_experts or num_experts
    if (
        no_combine
        or w_quant_bits
        or w1_bias is not None
        or w2_bias is not None
        or w1_scale is None
        or w2_scale is None
        or hidden_states.dtype != jnp.bfloat16
        or w1.dtype != jnp.float8_e4m3fn
        or w2.dtype != jnp.float8_e4m3fn
        or w1_k != hidden
        or w2.shape != (num_experts, two_n // 2, hidden)
        or w1_scale.shape != (num_experts, 1, 1, two_n)
        or w2_scale.shape != (num_experts, 1, 1, hidden)
        or not fit_moe_ring(tokens, hidden, two_n)
        or not prefers_ring(
            tokens,
            topk_ids.shape[1],
            num_experts,
            hidden,
            two_n // 2,
            global_num_experts=total_experts,
        )
    ):
        return None
    slots = _ring_slots(
        tokens,
        hidden,
        two_n,
        topk=topk_ids.shape[1],
        num_experts=num_experts,
        global_num_experts=total_experts,
    )
    return moe_ring(
        hidden_states,
        topk_ids.astype(jnp.int32) - expert_group_offset,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        clamp_limit,
        slots=slots,
        global_num_experts=total_experts,
    )


def _ring_slots(
    tokens: int,
    hidden: int,
    two_n: int,
    *,
    topk: int | None = None,
    num_experts: int | None = None,
    global_num_experts: int | None = None,
) -> int:
    """Ring depth for a call: _HIGH_BATCH_SLOTS for T >= _HIGH_BATCH_MIN_TOKENS
    when that deeper ring fits VMEM without forcing the dense kernel off, else _SLOTS."""
    if (
        _HIGH_BATCH_SLOTS > _SLOTS
        and tokens >= _HIGH_BATCH_MIN_TOKENS
        and fit_moe_ring(tokens, hidden, two_n, slots=_HIGH_BATCH_SLOTS)
    ):
        if topk is not None and num_experts is not None:
            info = pltpu.get_tpu_info()
            n = two_n // 2
            if _dense(
                tokens, topk, num_experts, hidden, n, _SLOTS, info, global_num_experts
            ) and not _dense(
                tokens,
                topk,
                num_experts,
                hidden,
                n,
                _HIGH_BATCH_SLOTS,
                info,
                global_num_experts,
            ):
                return _SLOTS
        return _HIGH_BATCH_SLOTS
    return _SLOTS
