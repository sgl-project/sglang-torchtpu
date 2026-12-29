# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/fused_moe/v2/layer.py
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
"""Serving layer for the fused expert-parallel MoE kernel.

fused_ep_moe_v2 wraps the kernel builder in a shard_map over the
expert-parallel mesh axis: quantize, dispatch, kernel, combine.
"""

import functools
import logging
import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax

from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.moe.pallas.fused_moe_v2.host import q4_dest_ranges
from sglang_tpu.moe.pallas.fused_moe_v2.host import (
    HIDDEN_LANE_BLOCK,
    MAX_ROUTING_BLOCK,
    QB4,
    ROWBLK,
    U32_SUBLANE_TILE,
    GatheredPairs,
    RoutingTables,
    ShardRoutingTables,
    WeightFormat,
    act_scale_slab_rows,
    align_up,
    build_routing_tables,
    build_routing_tables_sharded,
    expert_visit_list,
    fp4_scale_rows,
    local_slab_rows,
    pair_block_hist,
    pow2_shift,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_token_gather,
    shard_transport_tables_in_blocks,
    smem_budget,
    token_gather_window_rows,
    weight_form,
    weight_format_of_dtype,
)
from sglang_tpu.moe.pallas.fused_moe_v2.kernel import (
    Q4_DISPATCH_FOLD,
    build_combine_kernel,
    build_fused_ep_moe_kernel,
    combine_prefetch_bytes,
    combine_step_tokens,
    combine_tables_fit,
    decode_rows_int4_fp8,
    encode_rows_int4,
    rowquant_fp8,
)
from sglang_tpu.moe.pallas.fused_moe_v2.preprocessing import PreprocessTopology
from sglang_tpu.moe.pallas.fused_moe_v2.router_ops import (
    finalize_normalized_router,
    normalized_router_block_rows,
    pallas_select,
    select_finalize_normalized_router,
)
from sglang_tpu.moe.pallas.fused_moe_v2.token_parallel import (
    TokenReplicaLayout,
    replica_wire_rows,
)

logger = get_logger(__name__)

# The scoring functions the router can apply to the gate logits. These
# mirror the `scoring_func` branches in python/sglang/srt/layers/moe/topk.py.
SCORING_FNS = ("softmax", "sigmoid", "sqrtsoftplus")


def _apply_scoring_fn(logits, scoring_fn, *, specialize_softplus=False):
    """Gate logits -> f32 routing scores."""
    scores = logits.astype(jnp.float32)
    if scoring_fn == "softmax":
        return jax.nn.softmax(scores, axis=-1)
    if scoring_fn == "sigmoid":
        return jax.nn.sigmoid(scores)
    if scoring_fn == "sqrtsoftplus":
        if specialize_softplus:
            return jnp.sqrt(
                jnp.maximum(scores, jnp.float32(0))
                + jnp.log1p(jnp.exp(-jnp.abs(scores)))
            )
        return jnp.sqrt(jax.nn.softplus(scores))
    raise NotImplementedError(
        f"the fused EP MoE router scores with {SCORING_FNS}; got {scoring_fn!r}"
    )


def _row_routes(scores, gate_l):
    """Per-token `[rows, 1]` mask: True iff the row has a finite score and logit.

    `gate_l` is checked too: under sigmoid/sqrtsoftplus a `-inf` logit scores a
    finite `0`, so replica padding (`token_layout.split(..., fill_value=-jnp.inf)`)
    would otherwise pass the score check.
    """
    return jnp.any(jnp.isfinite(scores), axis=-1, keepdims=True) & jnp.any(
        jnp.isfinite(gate_l), axis=-1, keepdims=True
    )


# Largest (lookups x mirror sublanes) one-hot the scale lookup builds; above
# it the 2-D gather stays (only the DSpark draft envelope, 720 x 264, is
# measured).
_ONEHOT_SCALE_MAX_CELLS = 1 << 19


def _lookup_row_scales(arrival_scales, scl, shift):
    """``arrival_scales[scl >> shift, scl & (scale_lanes - 1)]``, bit for bit.

    For small mirrors the gather lowers to slow scalar reads, so the row is
    picked by a one-hot matmul instead. An f32 matmul would spread one NaN of
    the table over a whole column (0 * NaN = NaN), and unwritten mirror
    entries can be NaN, so the matmul runs on the f32 bit pattern split into
    two 16-bit halves: each is an exact small integer in f32, a one-hot row
    picks it exactly at HIGHEST precision, and the lane is selected in
    integers. NaN payloads, infinities, -0.0 and denormals come back intact.
    """
    scale_rows, scale_lanes = arrival_scales.shape
    sub = jnp.right_shift(scl, shift)
    lane = scl & (scale_lanes - 1)
    if (
        arrival_scales.dtype != jnp.float32
        or scl.size * scale_rows > _ONEHOT_SCALE_MAX_CELLS
    ):
        return arrival_scales[sub, lane]
    shape = scl.shape
    sub, lane = sub.reshape(-1), lane.reshape(-1)
    raw = lax.bitcast_convert_type(arrival_scales, jnp.uint32)
    halves = jnp.concatenate(
        [(raw >> 16).astype(jnp.float32), (raw & 0xFFFF).astype(jnp.float32)], axis=1
    )
    hit = (sub[:, None] == jnp.arange(scale_rows, dtype=sub.dtype)[None]).astype(
        jnp.float32
    )
    picked = jnp.dot(hit, halves, precision=lax.Precision.HIGHEST).astype(jnp.uint32)
    word = (picked[:, :scale_lanes] << 16) | picked[:, scale_lanes:]
    keep = lane[:, None] == jnp.arange(scale_lanes, dtype=lane.dtype)[None]
    word = jnp.sum(jnp.where(keep, word, jnp.uint32(0)), axis=1, dtype=jnp.uint32)
    return lax.bitcast_convert_type(word, jnp.float32).reshape(shape)


# The standard logging.Logger has no info_once; log each shape once.
@functools.lru_cache(maxsize=None)
def _log_combine_over_smem(t_local, topk):
    logger.info(
        "fused EP MoE v2: the combine tables for t_local=%d, topk=%d take %d "
        "bytes, over the %d-byte SMEM budget; using the XLA combine",
        t_local,
        topk,
        combine_prefetch_bytes(t_local, topk),
        smem_budget(),
    )


def _combine_arrivals(
    arrivals,
    arrival_scales,
    pos,
    mirror_pos,
    topk_weights,
    out_dtype,
    fuse_scales=False,
    q4=False,
):
    """Combine arrivals [rows, lane blocks, 128] into [t_local, hidden].

    Two tables index two different objects, so each owns its own clamp.
    `pos` is the arrival ROW: a row of `arrivals`, and on the kernel path
    below it is a DMA address. `mirror_pos` is a position in the wire's scale
    mirror, sublane * tile_m + offset, because a transport can only address
    the mirror a sublane at a time and a sublane holds tile_m f32 whatever is
    written in it -- so a whole source TILE's scales are one sublane and the
    mirror position is NOT the arrival row. The position is flat, so it reads
    the same f32 however the mirror's rows are grouped: above a lane block the
    kernel stores and returns a sublane as several rows of 128 lanes
    (host.mirror_rows_per_tile), and the shape here is whatever it returned.

    Where the kernel path applies (kernel.combine_step_tokens, and the pos
    and coef tables fit SMEM: kernel.combine_tables_fit) the row gather and
    the weighted sum are one Mosaic call: XLA answers `arrivals[rows]` with a
    SparseCore gather whose output is in HBM at any size, so the rows are
    written out and read straight back before the sum sees them. Below the
    token threshold the gather is not offloaded and there is no round trip to
    remove, so the fused XLA epilogue below stays; it also stays where the
    tables would overflow SMEM.

    Both paths fold the arrival row's scale and the router weight into one
    coefficient over K * t_local values, so each of the K * t_local * hidden
    elements is multiplied once rather than twice.

    ``fuse_scales`` (kernel path only) looks the scales up and forms the
    coefficients inside the kernel, as the push dispatch's combine does: no
    XLA gather of the scale mirror. Same f32 products.
    """
    t_local, topk = pos.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    scale_rows, scale_lanes = arrival_scales.shape
    hidden = lane_blocks * lanes
    # A gather clamps an out-of-range index to the last one; a DMA does not,
    # and a sublane index clamped on its own would pair the last sublane with
    # the wrong lane. Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    shift = pow2_shift(scale_lanes, "the mirror's lane count")
    scl = jnp.minimum(mirror_pos, scale_rows * scale_lanes - 1)
    step_tokens = combine_step_tokens(t_local)
    if fuse_scales and step_tokens and combine_tables_fit(t_local, topk):
        combine = build_combine_kernel(
            fuse_scales=True,
            q4=q4,
            t_local=t_local,
            topk=topk,
            hidden=hidden,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
        )
        return combine(arrivals, arrival_scales, scl, topk_weights, rows)
    row_scales = _lookup_row_scales(arrival_scales, scl, shift)
    coef = row_scales * topk_weights.astype(jnp.float32)
    if step_tokens and combine_tables_fit(t_local, topk):
        combine = build_combine_kernel(
            t_local=t_local,
            topk=topk,
            hidden=hidden,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
        )
        return combine(arrivals, coef, rows)
    if step_tokens:
        _log_combine_over_smem(t_local, topk)
    rows_fp8 = arrivals[pos.T.reshape(-1)]  # f8 [K*t, lane blocks, 128]
    coef_k = coef.T.reshape(-1)  # k-major [K*t_local]
    terms = []
    for k in range(topk):
        slot_rows = lax.slice(
            rows_fp8, (k * t_local, 0, 0), ((k + 1) * t_local, lane_blocks, lanes)
        )
        slot_coef = lax.slice(coef_k, (k * t_local,), ((k + 1) * t_local,))
        terms.append(slot_rows.astype(jnp.float32) * slot_coef[:, None, None])
    return sum(terms).astype(out_dtype).reshape(t_local, hidden)


def _exchange_layout(t_local, topk, e_total, quantized):
    """Lane-aligned (scale offset, count offset, payload width) in int32 words.

    The payload carries selected IDs, optional activation scales and expert counts
    in one all-gather. Tail padding keeps spare-slot layouts lane-aligned."""
    idx = align_up(t_local * topk, HIDDEN_LANE_BLOCK)
    scale = align_up(t_local, HIDDEN_LANE_BLOCK) if quantized else 0
    return idx, idx + scale, align_up(idx + scale + e_total, HIDDEN_LANE_BLOCK)


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], row-scale bits [t], counts [E].

    The router weight stays local: the destination combine applies it in f32
    from its own copy, so the wire never carries it.
    """
    scale_at, count_at, width = layout
    parts = [pairs, jnp.zeros((scale_at - pairs.size,), jnp.int32)]
    if scale_bits is not None:
        parts += [
            scale_bits,
            jnp.zeros((count_at - scale_at - scale_bits.size,), jnp.int32),
        ]
    parts += [counts, jnp.zeros((width - count_at - counts.size,), jnp.int32)]
    return jnp.concatenate([p for p in parts if p.size])


def _unpack_routing_exchange(exchange, layout, t_local, topk, e_total):
    """Inverse of _pack_routing_exchange over the gathered [ep, width] rows.

    Returns the gathered pairs [ep, t*K], the row-scale BIT PATTERNS [T] (the
    scale slab wants them as int32, so nothing is bitcast back) and the
    [ep, e_total] count table. The bits are None where the payload has none.
    """
    scale_at, count_at, _ = layout
    ep = exchange.shape[0]
    pairs = lax.slice(exchange, (0, 0), (ep, t_local * topk))
    scale_bits = (
        None
        if scale_at == count_at
        else lax.slice(exchange, (0, scale_at), (ep, scale_at + t_local)).reshape(-1)
    )
    counts = lax.slice(exchange, (0, count_at), (ep, count_at + e_total))
    return pairs, scale_bits, counts


def _to_slots(topk_idx, expert_slot, row_base, *, onehot=False):
    """Selected global ids [rows, K] -> slots under an [experts, R] table.

    Row r's selection of e takes replica (row_base + r) mod (replicas of e),
    so a replicated expert's rows split evenly over its copies within every
    step. Positions are kept, so the k combine terms keep their order.

    `onehot` reads the selected expert's table row through one one-hot
    matmul instead of two gathers: XLA offloads a small gather to the
    SparseCore and the TensorCore waits for it, while this is one small dot.
    Same values: each output is one table entry (< 2**24) times 1.0 at
    HIGHEST precision.
    """
    experts, replicas = expert_slot.shape
    n_rep = jnp.sum(expert_slot >= 0, axis=1, dtype=jnp.int32)
    e = jnp.clip(topk_idx, 0, experts - 1)
    token = row_base + lax.broadcasted_iota(jnp.int32, topk_idx.shape, 0)
    # Replica selection balances token rows, not ICI distance or local-rank
    # locality; placement remains the caller's responsibility.
    if not onehot:
        replica = lax.rem(token, jnp.take(n_rep, e, axis=0))
        flat = e * replicas + replica
        return jnp.take(expert_slot.reshape(-1), flat, axis=0)
    hit = (e.reshape(-1, 1) == jnp.arange(experts, dtype=jnp.int32)).astype(jnp.float32)
    rows = jnp.concatenate([n_rep[:, None], expert_slot], axis=1).astype(jnp.float32)
    picked = jnp.dot(hit, rows, precision=lax.Precision.HIGHEST).astype(jnp.int32)
    replica = lax.rem(token.reshape(-1), picked[:, 0])
    slot = jnp.sum(
        jnp.where(
            replica[:, None] == jnp.arange(replicas, dtype=jnp.int32), picked[:, 1:], 0
        ),
        axis=1,
    )
    return slot.reshape(topk_idx.shape).astype(jnp.int32)


def _relabel_expert_ids_to_mesh_order(topk_idx, *, g_local, mesh_ep_ranks):
    """Map selected experts from EP-rank order to device-mesh order.

    vLLM numbers contiguous expert blocks by EP rank, while the Mosaic remote
    DMA kernel addresses peers by their position in the device-id-ordered JAX
    mesh. ``mesh_ep_ranks[i]`` names the EP rank at mesh index ``i``.

    Apply the permutation after top-k selection. Reordering the full router
    logits before selection materializes a ``[tokens, experts]`` gather at the
    Torch/JAX boundary, and can also change which expert wins an exact tie.
    Here only the ``[tokens, topk]`` integer IDs move; the selected weights keep
    the arithmetic and tie behavior of the unpermuted router.
    """
    if mesh_ep_ranks is None:
        return topk_idx
    ep = len(mesh_ep_ranks)
    if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
        raise ValueError(
            f"mesh_ep_ranks must be a permutation of range({ep}); got {mesh_ep_ranks}"
        )
    owning_rank = topk_idx // g_local
    mesh_block = jnp.zeros_like(topk_idx)
    for mesh_index, ep_rank in enumerate(mesh_ep_ranks):
        mesh_block = jnp.where(
            owning_rank == ep_rank, jnp.int32(mesh_index), mesh_block
        )
    return mesh_block * g_local + topk_idx % g_local


def _unpermute_load_to_ep_rank_order(counts, *, g_local, mesh_ep_ranks):
    """Reorder a ``[e_total]`` slot-count vector from mesh order to EP-rank order."""
    if mesh_ep_ranks is None:
        return counts
    ep = len(mesh_ep_ranks)
    if tuple(mesh_ep_ranks) == tuple(range(ep)):
        return counts
    inv = [mesh_ep_ranks.index(r) for r in range(ep)]
    return counts.reshape(ep, g_local)[jnp.asarray(inv, dtype=jnp.int32)].reshape(-1)


# Local tokens at or above which the activation all-gather is enqueued ahead
# of the slab scatters. Measured, not chosen: +2.80% at t_local 2048 and
# -0.01 / -7.81 / -1.92 / -1.94% at 1024 / 256 / 64 / 32, because the scatters
# lose ~90 us of cover to buy a ~129 us hoist and only the largest shape's
# plan is long enough to pay for it.
AGQ_MIN_LOCAL_TOKENS = 1024

# Per-config cache of the shard_map'd MoE callable; a fresh shard_map
# body would re-trace the whole kernel for every hidden layer.
_LAYER_SM_CACHE = {}
_LAYER_SM_CACHE_LOCK = threading.Lock()

# How routed rows reach their experts' shards; see fused_ep_moe_v2.
DISPATCHES = ("all_gather", "push")


def _check_dispatch(
    dispatch,
    *,
    push_options,
    shared_expert,
    shared_limit,
    stage,
    routed,
    gather_positions,
):
    """The push knobs to forward, after refusing what the dispatch cannot run."""
    if dispatch not in DISPATCHES:
        raise ValueError(f"dispatch must be one of {DISPATCHES}; got {dispatch!r}")
    if dispatch == "all_gather":
        if push_options or shared_expert is not None or shared_limit is not None:
            raise ValueError('push_options and the shared expert need dispatch="push"')
        return None
    if stage != "fused" or routed is not None or gather_positions is not None:
        raise ValueError('dispatch="push" runs the fused stage only')
    # Imported here: the push package imports this module.
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import PUSH_OPTIONS

    options = dict(push_options or {})
    unknown = sorted(set(options) - set(PUSH_OPTIONS))
    if unknown:
        raise ValueError(f"unknown push_options {unknown}; known: {PUSH_OPTIONS}")
    return options


def fused_ep_moe_v2(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    gating,
    w1_bias=None,
    w2_bias=None,
    *,
    topk,
    renormalize,
    mesh,
    capacity,
    block=None,
    ragged_stride=None,
    weight_format=WeightFormat.FP8,
    rhs_qb=None,
    act_fn="silu",
    rank=None,
    mesh_ep_ranks=None,
    sharded_plan=False,
    agq_min_local_tokens=AGQ_MIN_LOCAL_TOKENS,
    scoring_fn="softmax",
    score_bias=None,
    hash_topk_ids=None,
    expert_slot=None,
    expert_load=None,
    routed_scaling_factor=1.0,
    token_replica_groups=None,
    logical_intermediate_size=None,
    stage="fused",
    routed=None,
    gather_positions=None,
    preprocess_topology: PreprocessTopology | None = None,
    dispatch="all_gather",
    push_options=None,
    shared_expert=None,
    shared_limit=None,
    shared_rows=None,
    combine_fuse_scales=False,
    gather_device_order=False,
    x_scale=None,
):
    """Run fused EP MoE with all-gather or push dispatch.

    Inputs: x [T, H], gating [T, E_logical], w1 [E_physical, H, 2I],
    w2 [E_physical, I, H], sharded on the EP mesh axis. Returns [T, H].
    FP8/INT8 scales are per output channel; FP4 scales are per contraction
    block (rhs_qb), either grouped by expert or row-padded flat tables using
    host.fp4_scale_rows. BF16 requires both scales to be None.
    Optional w1_bias/w2_bias are [E_physical, 1, 2I/H].

    score_bias ([E_logical] replicated or [T, E_logical] sharded) affects
    selection only. hash_topk_ids [T, topk] replaces selection, while routing
    weights still come from gating. act_fn selects a fused activation.
    block must divide local routing pairs; ragged_stride must cover the
    no-drop bound. sharded_plan changes plan construction only.
    agq_min_local_tokens sets the local token threshold for hoisting the
    activation all-gather ahead of slab scatters (all_gather dispatch).

    token_replica_groups splits duplicate token rows within TP groups and
    restores their order afterward. mesh_ep_ranks maps mesh indices to EP
    ranks without reordering the full gating tensor.

    stage="route" returns local (q, weights, payload); stage="compute"
    consumes routed=(q_g, weights, payload). gather_positions maps mesh
    indices to blocks of q_g. stage="fused" performs the complete layer.

    expert_slot [E_logical, R] maps logical IDs to physical weight slots;
    replicas are selected by global row modulo replica count. expert_load
    [E_physical] returns (output, old_load + step_counts), for fused stage
    only. Weights and scales must already be in physical-slot order.

    dispatch="push" supports the fused stage only and takes explicit
    push_options from push_fused_moe.PUSH_OPTIONS. Optional replicated FP8
    shared_expert=(w13, s13, w2, s2) appends a separate shared output.

    shared_rows [T, H] (all-gather dispatch, fused stage) is added to the
    output; it is tied to the row all-gather, so the caller's shared expert that
    made it runs while the rows are on the wire. Same bits as adding it after.
    combine_fuse_scales (all-gather dispatch) forms the combine's coefficients
    inside its kernel (_combine_arrivals); same bits.
    gather_device_order (all-gather dispatch, fused stage) gathers the rows in
    device-id order and indexes them through gather_positions; same bits.
    x_scale [T, 1] f32 (all-gather dispatch, fused stage, FP8 activations) says
    ``x`` is already per-row FP8 with these scales, so the layer ships it as is
    instead of quantizing; the output is bf16.
    See README.md for placement, padding and caller-owned state contracts."""
    push_kw = _check_dispatch(
        dispatch,
        push_options=push_options,
        shared_expert=shared_expert,
        shared_limit=shared_limit,
        stage=stage,
        routed=routed,
        gather_positions=gather_positions,
    )
    if push_kw is not None:
        if shared_rows is not None or x_scale is not None:
            raise ValueError('shared_rows and x_scale need dispatch="all_gather"')
        from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import fused_ep_moe_push

        return fused_ep_moe_push(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating,
            w1_bias,
            w2_bias,
            topk=topk,
            renormalize=renormalize,
            mesh=mesh,
            capacity=capacity,
            block=block,
            ragged_stride=ragged_stride,
            weight_format=weight_format,
            rhs_qb=rhs_qb,
            act_fn=act_fn,
            rank=rank,
            mesh_ep_ranks=mesh_ep_ranks,
            sharded_plan=sharded_plan,
            scoring_fn=scoring_fn,
            score_bias=score_bias,
            hash_topk_ids=hash_topk_ids,
            routed_scaling_factor=routed_scaling_factor,
            token_replica_groups=token_replica_groups,
            logical_intermediate_size=logical_intermediate_size,
            preprocess_topology=preprocess_topology,
            expert_slot=expert_slot,
            expert_load=expert_load,
            shared_expert=shared_expert,
            shared_limit=shared_limit,
            **push_kw,
        )
    form = weight_form(weight_format)
    rhs_qb = QB4 if rhs_qb is None else int(rhs_qb)
    # The weights themselves, against the format they were named as. This
    # validated only that the SCALES matched, which was largely
    # self-limiting while fp8 and fp4 were the whole table: four-bit weights
    # stream as packed u32 words, so a wrong format name died on the
    # ref-level bitcast or on a shape mismatch soon after. int8 and bf16
    # declare IDENTICAL slab shapes and differ only in element size, one
    # byte against two, so naming one and passing the other is a half-slab
    # read with correct-looking shapes all the way down. This is the
    # documented public entry, so the check belongs where the operands come
    # in rather than only in the serving adapter above it.
    for name, w in (("w1", w1), ("w2", w2)):
        actual = weight_format_of_dtype(w.dtype)
        if actual != weight_format:
            raise ValueError(
                f"weight format {weight_format!r} takes "
                f"{jnp.dtype(form.weight_dtype).name} expert weights and "
                f"{name} is {jnp.dtype(w.dtype).name}"
                f"{f', which is the {actual!r} form' if actual else ''}"
            )
    if form.has_scales != (w1_scale is not None):
        raise ValueError(
            f"weight format {weight_format!r} carries "
            f"{form.scale_layout} weight scales and w1_scale is "
            f"{'present' if w1_scale is not None else 'absent'}"
        )
    if (w1_scale is None) != (w2_scale is None):
        raise ValueError("both weight scales are supplied together or neither is")
    T, hidden = x.shape
    e_total = w1.shape[0]
    inter = w1.shape[2] // 2
    # Where the weight scales' layout is fixed: [E, N] per output channel,
    # [E, blocks, N] per contraction block, which is what the kernel's own
    # operands are. The scales are constants of the weights, so whatever
    # prepares the weights gives them that shape once; a reshape here would
    # instead stand between the parameter and the kernel call on every call,
    # and it is a layout change rather than free. A table carrying a
    # loader's singleton axes is refused rather than reshaped.
    #
    # The four-bit tables also come in one more form, the row-padded flat
    # [E * rows, N] of host.fp4_scale_rows: a 2-D device buffer has only one
    # layout, so unlike the 3-D table it cannot be stored in a layout the
    # kernel then has to undo on every call. Both tables take the same form.
    pad_scale_rows = (
        form.has_scales
        and form.scale_layout == "per_contraction_block"
        and w1_scale.ndim == 2
    )
    if pad_scale_rows:
        for name, s, k, n in (
            ("w1_scale", w1_scale, hidden, 2 * inter),
            ("w2_scale", w2_scale, inter, hidden),
        ):
            want = (e_total * fp4_scale_rows(k, rhs_qb, padded=True), n)
            if tuple(s.shape) != want:
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the row-padded "
                    f"flat per_contraction_block form {want} the kernel "
                    "takes"
                )
    elif form.has_scales:
        ndim = 3 if form.scale_layout == "per_contraction_block" else 2
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            if s.ndim != ndim or s.shape[0] != e_total or s.shape[-1] != n:
                want = (e_total, "blocks", n) if ndim == 3 else (e_total, n)
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the "
                    f"{form.scale_layout} form {want} the kernel "
                    f"takes"
                )
    (ax,) = mesh.axis_names
    ep = mesh.shape[ax]
    if mesh_ep_ranks is not None:
        mesh_ep_ranks = tuple(int(rank) for rank in mesh_ep_ranks)
        if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
            raise ValueError(
                "mesh_ep_ranks must be a permutation of "
                f"range({ep}); got {mesh_ep_ranks}"
            )
    if stage not in ("fused", "route", "compute"):
        raise ValueError(f"stage must be fused, route or compute; got {stage!r}")
    if (routed is not None) != (stage == "compute"):
        raise ValueError('routed is passed exactly when stage == "compute"')
    has_shared_rows = shared_rows is not None
    if has_shared_rows and (stage != "fused" or shared_rows.shape != x.shape):
        raise ValueError(
            f"shared_rows must be [T, H] {tuple(x.shape)} on the fused stage; got "
            f"{tuple(shared_rows.shape)} on {stage!r}"
        )
    has_x_scale = x_scale is not None
    if has_x_scale and (
        stage != "fused"
        or not form.quantized_activations
        or x.dtype != jnp.float8_e4m3fn
        or x_scale.shape != (x.shape[0], 1)
    ):
        raise ValueError(
            "x_scale needs FP8 activations, an FP8 x and [T, 1] scales on the fused "
            f"stage; got x {x.dtype}, x_scale {tuple(x_scale.shape)} on {stage!r}"
        )
    out_dtype = jnp.bfloat16 if has_x_scale else x.dtype
    if gather_positions is not None:
        gather_positions = tuple(int(i) for i in gather_positions)
        if stage != "compute" or tuple(sorted(gather_positions)) != tuple(range(ep)):
            raise ValueError(
                "gather_positions must be a permutation of "
                f"range({ep}) on the compute stage; got {gather_positions}"
            )
    # Mesh indices in device-id order: XLA's TPU all-gather runs slower over a
    # group whose order does not follow the device ids (a permuted rank map).
    gather_order = None
    if gather_device_order and stage == "fused" and preprocess_topology is None:
        ids = [int(d.id) for d in mesh.devices.reshape(-1)]
        order = tuple(sorted(range(ep), key=ids.__getitem__))
        if order != tuple(range(ep)):
            gather_order = order
            gather_positions = tuple(order.index(r) for r in range(ep))
    g_local = e_total // ep
    # Global experts the router scores; without a layout, one slot each.
    e_router = gating.shape[1] if expert_slot is not None else e_total
    if T % ep or gating.shape != (T, e_router):
        raise ValueError(
            "input and gating rows must agree and partition evenly over EP"
        )
    token_layout = TokenReplicaLayout.create(
        ep=ep,
        input_rows=T // ep,
        groups=token_replica_groups,
        row_alignment=U32_SUBLANE_TILE,
    )
    t_local = token_layout.local_rows
    # route pads its outputs to these rows, which the torch op's fake can size
    # without a guard on the token count; compute drops the padding again.
    t_wire = replica_wire_rows(T // ep, len(token_layout.groups[0]), U32_SUBLANE_TILE)
    T = ep * t_local
    P = jax.sharding.PartitionSpec
    stride_bound = ragged_stride_bound(T, topk, e_total, capacity)
    if ragged_stride is None:
        ragged_stride = stride_bound
    if block is None:
        block = routing_block(t_local, topk)
    if ragged_stride % capacity != 0:
        raise ValueError(
            f"ragged_stride must be a multiple of capacity {capacity}; got "
            f"{ragged_stride}. Pass {stride_bound}."
        )
    if ragged_stride < stride_bound:
        raise ValueError(
            f"ragged_stride {ragged_stride} is below the no-drop bound "
            f"{stride_bound}, so one shard's slab could bleed into the "
            f"next. Pass {stride_bound} or more."
        )
    has_w1_bias = w1_bias is not None
    has_w2_bias = w2_bias is not None
    has_score_bias = score_bias is not None
    has_hash_ids = hash_topk_ids is not None
    has_expert_slot = expert_slot is not None
    if scoring_fn not in SCORING_FNS:
        raise ValueError(f"scoring_fn must be one of {SCORING_FNS}; got {scoring_fn!r}")
    if has_score_bias and score_bias.shape not in (
        (e_router,),
        (gating.shape[0], e_router),
    ):
        raise ValueError(
            f"score_bias must be one value per global expert, [{e_router}], "
            f"or one such row per token; got {tuple(score_bias.shape)}"
        )
    row_bias = score_bias is not None and score_bias.ndim == 2
    if has_expert_slot and (
        expert_slot.ndim != 2
        or expert_slot.shape[0] != e_router
        or expert_slot.dtype != jnp.int32
        or e_total < e_router
    ):
        raise ValueError(
            f"expert_slot must be i32 [{e_router}, replicas] over {e_total} "
            f"slots; got {jnp.dtype(expert_slot.dtype).name}"
            f"{tuple(expert_slot.shape)}"
        )
    has_expert_load = expert_load is not None
    if has_expert_load:
        if stage != "fused":
            raise ValueError("expert_load is accumulated by the fused stage only")
        if expert_load.shape != (e_total,) or expert_load.dtype != jnp.int32:
            raise ValueError(
                f"expert_load must be i32 [{e_total}], one count per physical "
                f"slot; got {jnp.dtype(expert_load.dtype).name}"
                f"{tuple(expert_load.shape)}"
            )
    if has_hash_ids:
        if hash_topk_ids.shape != (x.shape[0], topk):
            raise ValueError(
                f"hash_topk_ids must be one expert id per token slot, "
                f"[{x.shape[0]}, {topk}]; got {tuple(hash_topk_ids.shape)}"
            )
        if not jnp.issubdtype(hash_topk_ids.dtype, jnp.integer):
            raise ValueError(
                "hash_topk_ids are expert ids and must be an integer dtype; "
                f"got {jnp.dtype(hash_topk_ids.dtype).name}"
            )
    one_commit = tpu_envs.SGLANG_TPU_FUSED_EP_MOE_ONE_COMMIT.get()
    fence_quantized_input = tpu_envs.SGLANG_TPU_FUSED_EP_MOE_FENCE_QUANTIZED_INPUT.get()
    q4_ranges = None
    q4_hosts = tpu_envs.SGLANG_TPU_FUSED_EP_MOE_XHOST_FP4.get()
    if q4_hosts:
        # Device ids number the hosts' devices in contiguous blocks.
        ids = [int(d.id) for d in mesh.devices.reshape(-1)]
        if (
            combine_fuse_scales
            and stage == "fused"
            and combine_step_tokens(t_local)
            and sorted(ids) == list(range(ep))
            and ep % q4_hosts == 0
        ):
            q4_ranges = q4_dest_ranges([i // (ep // q4_hosts) for i in ids])
        if q4_ranges is None:
            logging.getLogger(__name__).warning(
                "fused EP MoE: 4-bit cross-host rows need two hosts contiguous in "
                "mesh order, the fused stage and the fused-scale kernel combine; "
                "off (device ids %s)",
                ids,
            )
    dispatch_q4 = tpu_envs.SGLANG_TPU_FUSED_EP_MOE_DISPATCH_INT4.get()
    if dispatch_q4 and not (
        stage == "fused" and form.quantized_activations and hidden % 768 == 0
    ):
        logging.getLogger(__name__).warning(
            "fused EP MoE: 4-bit dispatch rows need the fused stage, fp8 rows and "
            "hidden % 768 == 0; off"
        )
        dispatch_q4 = 0
    kfn = build_fused_ep_moe_kernel(
        lhs_q4=dispatch_q4 == 1,
        q4_ranges=q4_ranges,
        one_commit=one_commit,
        push_rotate=tpu_envs.SGLANG_TPU_FUSED_EP_MOE_PUSH_ROTATE.get(),
        early_push=tpu_envs.SGLANG_TPU_FUSED_EP_MOE_EARLY_PUSH.get(),
        weight_ring=tpu_envs.SGLANG_TPU_FUSED_EP_MOE_WEIGHT_RING.get(),
        g_local=g_local,
        capacity=capacity,
        hidden=hidden,
        inter=inter,
        ep=ep,
        ragged_rows_alloc=ragged_stride,
        weight_format=weight_format,
        rhs_qb=rhs_qb,
        act_fn=act_fn,
        has_w1_bias=has_w1_bias,
        has_w2_bias=has_w2_bias,
        pad_scale_rows=pad_scale_rows,
        logical_intermediate_size=logical_intermediate_size,
    )
    q4_ranges = kfn.q4_ranges

    layout = _exchange_layout(t_local, topk, e_total, form.quantized_activations)
    wire_width = _exchange_layout(t_wire, topk, e_total, form.quantized_activations)[-1]

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, bias iterator)."""
        # The scales come before the gating logits and the biases after
        # them, which is the operand order the scaled formats have always
        # had: a format that supplies no scales drops them out of the middle
        # rather than moving anything that stayed.
        operands = iter(scales_gating_biases)
        if pad_scale_rows:
            # [G * rows, N] -> [G, rows, N]: whole sublane tiles per expert,
            # so this is a bitcast of the operand rather than a relayout.
            w1s_l = next(operands).reshape(
                g_local, fp4_scale_rows(hidden, rhs_qb, padded=True), 2 * inter
            )
            w2s_l = next(operands).reshape(
                g_local, fp4_scale_rows(inter, rhs_qb, padded=True), hidden
            )
        else:
            w1s_l = next(operands) if form.has_scales else None
            w2s_l = next(operands) if form.has_scales else None
        gate_l = next(operands)
        hash_l = next(operands) if has_hash_ids else None
        score_bias_l = next(operands) if has_score_bias else None
        expert_slot_l = next(operands) if has_expert_slot else None
        expert_load_l = next(operands) if has_expert_load else None
        return (
            w1s_l,
            w2s_l,
            gate_l,
            hash_l,
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            operands,
        )

    def quantize_local(x_l, rank_l, gate_l, hash_l, x_scale_l=None):
        """Split this shard's rows out of a replica group and quantize them
        (``x_scale_l``: the rows arrive quantized with these scales).

        Returns the split gate and hash ids, the wire rows [t_local, lane
        blocks, 128] and their row scale (None where unquantized).
        """
        # This shard's index arrives as data, not from `lax.axis_index`: that
        # lowers to `partition-id`, which the SPMD partitioner rejects when
        # torch_tpu recompiles this module through its jax.export bridge.
        me = rank_l[0, 0]
        x_l = token_layout.split(x_l, me)
        gate_l = token_layout.split(gate_l, me, fill_value=-jnp.inf)
        if hash_l is not None:
            hash_l = token_layout.split(hash_l, me)
        if len(token_layout.groups[0]) > 1 and form.quantized_activations:
            # Slicing fused into rowquant changes BF16 rounding on TPU.
            # Keep this boundary only for quantized replicated inputs.
            x_l = lax.optimization_barrier(x_l)
        if dispatch_q4:
            # Lossy int4 words; rows that arrive as FP8 are dequantized first.
            rows = x_l.astype(jnp.float32)
            if x_scale_l is not None:
                rows = rows * token_layout.split(x_scale_l, me)
            words, rs = encode_rows_int4(rows)
            return gate_l, hash_l, words, jnp.abs(rs) * (1.0 / Q4_DISPATCH_FOLD)
        if x_scale_l is not None:
            if fence_quantized_input:
                # One copy of the rows for every reader, not a re-quantize per layout.
                x_l = lax.optimization_barrier(x_l)
            q_l, row_scale_l = x_l, token_layout.split(x_scale_l, me)
        elif form.quantized_activations:
            q_l, row_scale_l = rowquant_fp8(x_l.astype(jnp.bfloat16))
        else:
            # The rows go on the wire as they arrived. There is no scale to
            # carry, so nothing downstream builds or ships one.
            q_l, row_scale_l = x_l.astype(jnp.bfloat16), None
        q_l = q_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        return gate_l, hash_l, q_l, row_scale_l

    def select_local(gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l):
        """Top-k, router weights, and this shard's routing payload.

        Returns the router weights [t_local, topk], the flat routing payload
        _pack_routing_exchange builds, and the local pair blocks and their
        histogram the routing plan reads alongside the gathered payload.
        """
        me = rank_l[0, 0]
        if row_bias:
            score_bias_l = token_layout.split(score_bias_l, me)
        select_rows = MAX_ROUTING_BLOCK
        while t_local % select_rows:
            select_rows //= 2
        normalized_rows = normalized_router_block_rows(
            gate_l,
            topk=topk,
            scoring_fn=scoring_fn,
            renormalize=renormalize,
            has_bias=score_bias_l is not None,
            has_hash=hash_l is not None,
        )
        scores = _apply_scoring_fn(
            gate_l, scoring_fn, specialize_softplus=normalized_rows is not None
        )
        if normalized_rows is not None:
            select_rows = normalized_rows
        # A placed layer maps logical ids to slots between selection and
        # finalization (`_to_slots`), so it takes the unfused route: the
        # fused finalize writes the invalid-id sentinel, which `_to_slots`
        # would clip onto a real expert's slot.
        fused_finalize = (
            normalized_rows is not None
            and expert_slot_l is None
            and (
                mesh_ep_ranks is None
                or tuple(mesh_ep_ranks) == tuple(range(len(mesh_ep_ranks)))
            )
        )
        # Mask invalid IDs only after remapping: the sentinel is not an expert.
        if fused_finalize:
            assert score_bias_l is not None
            topk_weights, topk_idx, row_routes = select_finalize_normalized_router(
                scores + score_bias_l.astype(jnp.float32),
                scores,
                gate_l,
                scale=routed_scaling_factor,
                invalid_id=e_total,
            )
        else:
            if hash_l is not None:
                # The selection was made by the caller's table, so the selector
                # does not run at all; the weights are still the scores at the
                # selected ids, which is the only thing the selector would have
                # contributed here.
                topk_idx = hash_l.astype(jnp.int32)
                topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
            elif score_bias_l is None:
                topk_weights, topk_idx = pallas_select(
                    scores, topk=topk, block_rows=select_rows
                )
            else:
                # Selection is based on (scores + score_bias_l); the weights come
                # from the scores.
                topk_weights, topk_idx = pallas_select(
                    scores + score_bias_l.astype(jnp.float32),
                    topk=topk,
                    block_rows=select_rows,
                    weight_scores=scores,
                    normalize=normalized_rows is not None,
                )
            if expert_slot_l is not None:
                # Selection ran on global ids; only now do they become slots. A
                # replicated expert's rows split over its copies by global row
                # (see _to_slots).
                topk_idx = _to_slots(topk_idx, expert_slot_l, me * t_local)
            topk_idx = _relabel_expert_ids_to_mesh_order(
                topk_idx, g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
            )
            # A row of scores carrying no real value routes nowhere. It was
            # dropped by arithmetic accident: the selector gives every slot of
            # such a row a large negative sentinel, and the renormalization below
            # divided by their sum, which OVERFLOWED float32 to -inf and so
            # returned exactly zero. That outcome is a property of the
            # accumulation dtype and the association order, not of the design --
            # a wider accumulator, a reassociating compiler pass, or a different
            # renormalization would silently turn such a row from dropped into
            # routed at full weight to expert zero. Mask it explicitly instead.
            # gate_l is checked too: under sigmoid/sqrtsoftplus a -inf logit scores
            # a finite 0, so replica padding would otherwise pass the score check.
            if normalized_rows is not None:
                topk_weights, topk_idx, row_routes = finalize_normalized_router(
                    gate_l,
                    topk_weights,
                    topk_idx,
                    scale=routed_scaling_factor,
                    invalid_id=e_total,
                )
            else:
                row_routes = _row_routes(scores, gate_l)
                if renormalize:
                    denom = jnp.maximum(topk_weights.sum(axis=-1, keepdims=True), 1e-20)
                    topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
                if routed_scaling_factor != 1.0:
                    topk_weights = topk_weights * jnp.float32(routed_scaling_factor)
                topk_weights = jnp.where(row_routes, topk_weights, 0.0)
                topk_idx = jnp.where(row_routes, topk_idx, jnp.int32(e_total))
        # A count of the masked rows would be the other half of this: an
        # incident today is degraded output against a completely clean log.
        # It is not added here because the only in-trace channel for it,
        # jax.debug.print, makes the program refuse to lower for TPU from a
        # host, which is how this repository verifies that a change served
        # the same program. A counter belongs in a metrics channel outside
        # the trace.
        # One all-gather carries the indices, the row scales where the rows
        # were quantized, and the per-expert pair counts the routing plan
        # would otherwise exchange in a collective of its own.
        local_blocks = topk_idx.astype(jnp.int32).reshape(
            t_local * topk // block, block
        )
        block_hist = pair_block_hist(local_blocks, e_total)
        scale_bits_l = (
            None
            if row_scale_l is None
            else (
                lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
        )
        packed = _pack_routing_exchange(
            local_blocks.reshape(-1), scale_bits_l, block_hist.sum(axis=0), layout
        )
        return topk_weights, packed, local_blocks, block_hist, row_routes

    def compute_local(
        q_g,
        exchange,
        local_blocks,
        block_hist,
        topk_weights,
        row_routes,
        rank_l,
        w1_l,
        w2_l,
        w1s_l,
        w2s_l,
        bias_it,
        out_dtype,
        expert_load_l=None,
    ):
        """Plan, kernel and combine over the gathered rows and payload."""
        if dispatch_q4 == 2:
            q_g = decode_rows_int4_fp8(q_g, axis=1)
        me = rank_l[0, 0]
        pairs_g, scale_bits_g, rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )
        # The step's rows per physical slot in EP-rank order, summed over every
        # source rank: identical on every shard, so the accumulator stays
        # replicated.
        updated_load = (
            None
            if expert_load_l is None
            else expert_load_l
            + _unpermute_load_to_ep_rank_order(
                rows_by_dest.sum(axis=0).astype(jnp.int32),
                g_local=g_local,
                mesh_ep_ranks=mesh_ep_ranks,
            )
        )
        gathered = GatheredPairs(
            expert_blocks=pairs_g.reshape(T * topk // block, block),
            local_blocks=local_blocks,
            block_hist=block_hist,
            rows_by_dest=rows_by_dest,
            n_tokens=T,
            topk=topk,
        )

        plan_kw = dict(
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            tile_m=capacity,
            shard_stride=ragged_stride,
        )
        if sharded_plan:
            routing = build_routing_tables_sharded(
                None, me, gathered=gathered, **plan_kw
            )
        else:
            routing = build_routing_tables(pairs_g.reshape(T, topk), **plan_kw)
        block_tables = shard_transport_tables_in_blocks(
            routing, me, e_total=e_total, ep=ep, expert_major=one_commit
        )
        row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=ep)
        # Both slab tables scatter onto this shard's own slab. The rows of
        # the other shards are dropped where they are computed rather than
        # built into a replicated slab and sliced away afterwards.
        slab_row = local_slab_rows(routing, me, shard_stride=ragged_stride)
        # The two slab scatters and the activation all-gather are offloaded to
        # the SAME SparseCore. Ordering the scatters behind the collective
        # enqueues it 129 us earlier and costs them the cover they had; that
        # trade measures +2.80% at 2048 local tokens and negative at every
        # smaller shape, so it is taken only where the routing plan in front
        # of the collective is longer than the scatters behind it. Same bits
        # either way; only the queue moves.
        if not use_split_sc and t_local >= agq_min_local_tokens:
            slab_row, q_g = lax.optimization_barrier((slab_row, q_g))
        merged_scale_bits = None
        if use_split_sc:
            from sglang_tpu.moe.pallas.fused_moe_v2.scatter import scatter_pair

            token_gather, merged_scale_bits = scatter_pair(
                slab_row,
                jnp.repeat(cast(jax.Array, scale_bits_g), topk),
                ragged_stride,
                act_scale_slab_rows(ragged_stride) * HIDDEN_LANE_BLOCK,
                topk,
            )
        else:
            token_gather = shard_token_gather(
                routing, me, shard_stride=ragged_stride, rows=slab_row
            )
        if gather_positions is not None:
            # The rows were gathered in another order than the mesh's, so
            # token t -- row t % t_local of shard t // t_local -- sits in the
            # block of that shard's gather position. Only this index into
            # q_g moves; the plan, the pushes and the combine stay in mesh
            # order.
            src = token_gather // t_local
            token_gather = jnp.asarray(gather_positions, jnp.int32)[src] * t_local + (
                token_gather - src * t_local
            )
        # The kernel DMA-aligns each logical expert window down by as much as
        # 127 int32 rows and always copies a full fixed window. Pad after the
        # scatter (rather than enlarging its destination) so the off-shard
        # sentinel remains out of range and cannot write a live padding row.
        token_gather = jnp.pad(token_gather, (0, token_gather_window_rows(capacity)))
        # The activation row scale, scattered onto the slab row each routed
        # pair computes on. It exists only where the rows were quantized.
        #
        # The slab is built flat and handed over in the dense lane-block
        # view, which is the same bytes in the same order and so costs
        # nothing. A column would cost a copy of the whole slab: [rows, 1]
        # is padded out to a full lane block on the way to the kernel, and
        # that copy is the largest single piece of glue above a thousand
        # rows. The kernel rebuilds the column a tile at a time instead.
        #
        # The scatter runs the length of the view rather than of the slab.
        # Those extra elements are past the slab's last row, so a pair the
        # rebase sent past the end lands on one of them instead of being
        # dropped; nothing reads them, and the slab's own rows are the same
        # either way.
        if form.quantized_activations:
            scale_bits = jnp.repeat(cast(jax.Array, scale_bits_g), topk)
            scale_rows = act_scale_slab_rows(ragged_stride)
            scale_slab = lax.bitcast_convert_type(
                merged_scale_bits
                if merged_scale_bits is not None
                else (
                    jnp.zeros((scale_rows * HIDDEN_LANE_BLOCK,), jnp.int32)
                    .at[slab_row]
                    .add(scale_bits, mode="drop")
                ),
                jnp.float32,
            ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
        else:
            scale_slab = None
        expert_rows, slab_base = shard_expert_slabs(routing, me, e_total=e_total, ep=ep)
        recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_total, ROWBLK)
        # The bias tables are per expert and per output channel on every
        # weight format, so they take one layout: [G, N].
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        # The empty experts drop out of the visit list, so an empty
        # expert's weight slab never streams. How MANY are visited is a
        # row of the count table rather than its own reduction, so this
        # builder's second value is not read; it leaves the program with
        # the rest of the dead code, and its own test still sees it.
        visit, _ = expert_visit_list(expert_rows, g_local)
        # One pass builds every count the kernel needs, still spread over
        # the expert-parallel axis; the kernel's scalar core closes them.
        counts = shard_count_vector(
            routing, expert_rows, me, e_total=e_total, ep=ep, q4_ranges=q4_ranges
        )

        # The kernel takes four of the seven transport tables and one of the
        # three push tables. The two totals are rows of `counts`, and three
        # more are the same array as one already here -- push_src is the
        # commit offset, push_len is the commit length, and the receive row
        # offset is the push destination in rows -- so each goes over once and
        # the kernel derives the rest. Every table shipped is another blocking
        # HBM->SMEM DMA at the head of the kernel, and the prefetch also has to
        # fit in 1 MB of SMEM.
        kernel_tables = (*block_tables[:3], block_tables[5], row_tables[0])
        arrivals, arrival_scales = kfn(
            kernel_tables,
            token_gather,
            expert_rows,
            slab_base,
            q_g,
            scale_slab,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            w1b_k,
            w2b_k,
            recv_rows=recv_rows,
            visit=visit,
            counts=counts,
            rank=rank_l,
        )

        # The destination's own table: one arrival row per selection slot.
        pos = (
            cast(ShardRoutingTables, routing).pos
            if sharded_plan
            else lax.dynamic_slice(
                cast(RoutingTables, routing).arrival_row,
                (me * t_local, 0),
                (t_local, topk),
            )
        )
        mirror_pos = (
            cast(ShardRoutingTables, routing).mirror_pos
            if sharded_plan
            else lax.dynamic_slice(
                cast(RoutingTables, routing).mirror_row,
                (me * t_local, 0),
                (t_local, topk),
            )
        )
        combined = _combine_arrivals(
            arrivals,
            arrival_scales,
            pos,
            mirror_pos,
            topk_weights,
            out_dtype,
            fuse_scales=combine_fuse_scales,
            q4=q4_ranges is not None,
        )
        # A row that routed nowhere read arrival rows nobody wrote; its weight is
        # zero, but zero times an unwritten NaN is not.
        combined = jnp.where(row_routes, combined, jnp.zeros_like(combined))
        out = token_layout.restore(combined, ax)
        return out if updated_load is None else (out, updated_load)

    from sglang_tpu.moe.pallas.fused_moe_v2.preprocessing import (
        supports_activation_gather,
    )
    from sglang_tpu.moe.pallas.fused_moe_v2.scatter import can_scatter_pair

    use_split_sc = (
        preprocess_topology is not None
        and stage == "fused"
        and weight_format == WeightFormat.FP4
        and supports_activation_gather(t_local * hidden)
        and can_scatter_pair(
            T * topk,
            ragged_stride,
            act_scale_slab_rows(ragged_stride) * HIDDEN_LANE_BLOCK,
        )
    )

    def local_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """One shard's half of the layer: route, dispatch, kernel, combine."""
        shared_l = x_scale_l = None
        if has_x_scale:
            *scales_gating_biases, x_scale_l = scales_gating_biases
        if has_shared_rows:
            *scales_gating_biases, shared_l = scales_gating_biases
        (
            w1s_l,
            w2s_l,
            gate_l,
            hash_l,
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            bias_it,
        ) = unpack_operands(scales_gating_biases)
        gate_l, hash_l, q_l, row_scale_l = quantize_local(
            x_l, rank_l, gate_l, hash_l, x_scale_l
        )
        if use_split_sc:
            from jax.experimental.compute_on import compute_on

            from sglang_tpu.moe.pallas.fused_moe_v2.topology_all_gather import (
                all_gather,
            )

            q_g = all_gather(
                q_l, ax, (preprocess_topology.masks, preprocess_topology.wire_map)
            )
            with jax.named_scope("moe_early_ag_route"):
                topk_weights, packed, local_blocks, block_hist, row_routes = (
                    select_local(
                        gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
                    )
                )
            with jax.named_scope("moe_metadata_ag"):
                exchange = compute_on(
                    lambda p: lax.all_gather(p, ax, axis=0, tiled=True),
                    compute_type="tpu_sparsecore",
                    out_memory_spaces=jax.memory.Space.Device,
                    compiler_options={"sparse_core_config": {"core_ids": [0]}},
                )(packed).reshape(ep, layout[-1])
        else:
            q_g = lax.all_gather(
                q_l,
                ax,
                axis=0,
                tiled=True,
                axis_index_groups=None if gather_order is None else [gather_order],
            )
            if shared_l is not None:
                # The shared rows are due when the gathered rows are, so their
                # producer is scheduled while the all-gather is in flight.
                q_g, shared_l = lax.optimization_barrier((q_g, shared_l))
            topk_weights, packed, local_blocks, block_hist, row_routes = select_local(
                gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
            )
            exchange = lax.all_gather(packed, ax, axis=0, tiled=True).reshape(
                ep, layout[-1]
            )
        out = compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            out_dtype,
            expert_load_l,
        )
        if shared_l is None:
            return out
        if expert_load_l is not None:
            return out[0] + shared_l, out[1]
        return out + shared_l

    def route_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """stage="route": the wire rows, router weights and payload."""
        del w1_l, w2_l
        _, _, gate_l, hash_l, score_bias_l, expert_slot_l, _, _ = unpack_operands(
            scales_gating_biases
        )
        gate_l, hash_l, q_l, row_scale_l = quantize_local(x_l, rank_l, gate_l, hash_l)
        topk_weights, packed, *_ = select_local(
            gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l
        )
        pad = t_wire - t_local
        q_l = jnp.pad(q_l, ((0, pad), (0, 0), (0, 0)))
        topk_weights = jnp.pad(topk_weights, ((0, pad), (0, 0)))
        packed = jnp.pad(packed, (0, wire_width - layout[-1]))
        return q_l, topk_weights, packed[None, :]

    def compute_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases_routed):
        """stage="compute": the layer from route's outputs, rows gathered."""
        *scales_gating_biases, q_g, topk_weights, packed = scales_gating_biases_routed
        w1s_l, w2s_l, _, _, _, _, _, bias_it = unpack_operands(scales_gating_biases)
        # Every block of q_g carries route's padding rows; drop them so token
        # t sits at row t of the mesh-order layout the kernel indexes.
        q_g = q_g.reshape(ep, t_wire, *q_g.shape[1:])[:, :t_local].reshape(
            ep * t_local, *q_g.shape[1:]
        )
        topk_weights = topk_weights[:t_local]
        packed = packed[:, : layout[-1]]
        exchange = lax.all_gather(packed, ax, axis=0, tiled=True).reshape(
            ep, layout[-1]
        )
        local_blocks = packed[0, : t_local * topk].reshape(
            t_local * topk // block, block
        )
        block_hist = pair_block_hist(local_blocks, e_total)
        # select_local sends every pair of a row that routes nowhere to
        # e_total, so the payload carries row_routes without another operand.
        row_routes = jnp.any(
            local_blocks.reshape(t_local, topk) != e_total, axis=-1, keepdims=True
        )
        return compute_local(
            q_g,
            exchange,
            local_blocks,
            block_hist,
            topk_weights,
            row_routes,
            rank_l,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            bias_it,
            x_l.dtype,
        )

    # The biases ride the same expert-axis sharding as the weights they
    # belong to, so no shard ever holds a bias for an expert it does not own.
    bias_args = tuple(b for b in (w1_bias, w2_bias) if b is not None)
    scale_args = (w1_scale, w2_scale) if form.has_scales else ()
    # `rank` rides the mesh axis so each shard reads its own index out of it.
    # A caller that is going through torch_tpu MUST pass it as a real operand:
    # an arange built here is a constant of the traced function, and sharding a
    # jit-internal constant compiles to `dynamic-slice(constant, partition-id)`
    # -- which XLA then refuses when the module is recompiled for one device
    # ("partitionId instruction is not supported for SPMD partitioning").
    # Under plain `jax.jit` with a mesh the constant form is fine, so the
    # default keeps the device tests and any JAX-native caller working.
    if rank is None:
        rank = jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1)
    # The score bias is the one operand that is NOT sharded on the mesh axis:
    # it is indexed by GLOBAL expert id and every shard scores the full
    # expert set, so `P()` hands each shard the whole [e_total] vector.
    # Sharding it would give each shard a 1/ep slice of the experts and
    # silently bias the wrong ones. A per-token bias rides with the gating
    # rows instead.
    score_bias_args = (score_bias,) if has_score_bias else ()
    hash_args = (hash_topk_ids,) if has_hash_ids else ()
    # Replicated for the same reason: it is indexed by global expert id.
    expert_slot_args = (expert_slot,) if has_expert_slot else ()
    expert_load_args = (expert_load,) if has_expert_load else ()
    in_specs = (
        (P(ax),) * (5 + len(scale_args) + len(hash_args))
        + (P(ax) if row_bias else P(),) * len(score_bias_args)
        + (P(),) * (len(expert_slot_args) + len(expert_load_args))
        + (P(ax),) * len(bias_args)
    )
    args = (
        (x, rank, w1, w2)
        + scale_args
        + (gating,)
        + hash_args
        + score_bias_args
        + expert_slot_args
        + expert_load_args
        + bias_args
    )
    if routed is not None:
        args += tuple(routed)
        in_specs += (P(ax),) * len(routed)
    if has_shared_rows:
        args += (shared_rows,)
        in_specs += (P(ax),)
    if has_x_scale:
        args += (x_scale,)
        in_specs += (P(ax),)
    NS = jax.sharding.NamedSharding
    args = tuple(jax.device_put(a, NS(mesh, sp)) for a, sp in zip(args, in_specs))
    # local_fn closes over config-static values only -- the per-call data
    # are the shard_map arguments -- so this key is exact.
    key = (
        mesh,
        T,
        hidden,
        e_total,
        inter,
        topk,
        bool(renormalize),
        capacity,
        block,
        ragged_stride,
        weight_format,
        rhs_qb,
        act_fn,
        mesh_ep_ranks,
        token_layout,
        bool(sharded_plan),
        int(agq_min_local_tokens),
        preprocess_topology if use_split_sc else None,
        x.dtype,
        w1.dtype,
        w2.dtype,
        form.has_scales and w1_scale.dtype,
        pad_scale_rows,
        gating.dtype,
        has_w1_bias and w1_bias.dtype,
        has_w2_bias and w2_bias.dtype,
        scoring_fn,
        has_score_bias and cast(jax.Array, score_bias).dtype,
        row_bias,
        has_hash_ids and hash_topk_ids.dtype,
        has_expert_slot and tuple(cast(jax.Array, expert_slot).shape),
        has_expert_load,
        float(routed_scaling_factor),
        stage,
        gather_positions,
        logical_intermediate_size,
        has_shared_rows,
        bool(combine_fuse_scales),
        q4_ranges,
        has_x_scale,
    )
    body, out_specs = {
        "fused": (local_fn, (P(ax), P()) if has_expert_load else P(ax)),
        "route": (route_fn, (P(ax),) * 3),
        "compute": (compute_fn, P(ax)),
    }[stage]
    sm = _LAYER_SM_CACHE.get(key)
    if sm is None:
        with _LAYER_SM_CACHE_LOCK:
            sm = _LAYER_SM_CACHE.get(key)
            if sm is None:
                sm = jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )
                _LAYER_SM_CACHE[key] = sm
    return sm(*args)
