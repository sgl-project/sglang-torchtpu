# SPDX-License-Identifier: Apache-2.0
"""VMEM Pallas routing-metadata fusion for the K512 push fused EP MoE prologue.

Fuses the per-rank routing metadata steps that follow top-k selection:
- logical-to-physical slot lookup (``_to_slots`` via 128-lane VPERM, avoiding
  the float32 ``Precision.HIGHEST`` one-hot matmul),
- ``topk_weights`` renormalization, routed scaling, and ``row_routes`` masking,
- on non-wide shapes (``block % 128 == 0``), per-block histogram
  (``block_hist``), total expert counts (``counts[E]``), and routing-exchange
  payload packing (``_pack_routing_exchange``) in the same VMEM Pallas call.

On ``wide_pairs`` shapes (e.g. 1024/2048-row extend where ``build_local_ranks``
builds counts and ranked payload words), runs the lean slot-lookup + weight
renorm Pallas call so no duplicate histogram is computed.

Gated behind ``SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS=1`` (default off) and
``SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS`` (default 192).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANE = 128
SUBLANE = 8
MAX_SLOT_BANKS = 8


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def routing_meta_pallas_enabled() -> bool:
    """Whether ``SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS`` is enabled."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.get())


def routing_meta_pallas_min_rows() -> int:
    """Minimum per-rank row count for Pallas routing metadata fusion."""
    from sglang_tpu.envs import envs as tpu_envs

    val = int(tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS.get() or 0)
    return max(val, 1)


def routing_meta_pallas_applies(
    *,
    t_local: int,
    topk: int,
    e_total: int,
    block: int,
    has_hash_weights: bool,
    expert_slot_shape: tuple[int, ...] | None,
    mesh_ep_ranks: tuple[int, ...] | None,
    ep: int,
    wide_pairs: bool,
    has_row_scale: bool,
) -> bool:
    """Whether the Pallas routing-metadata prologue applies to this step."""
    if not routing_meta_pallas_enabled():
        return False
    if t_local < routing_meta_pallas_min_rows() or t_local <= 0:
        return False
    if not (1 <= topk <= LANE):
        return False
    if e_total <= 0 or e_total % LANE != 0 or (e_total // LANE) > MAX_SLOT_BANKS:
        return False
    if has_hash_weights:
        return False
    if expert_slot_shape is not None and tuple(expert_slot_shape) != (e_total, 1):
        return False
    if mesh_ep_ranks is not None and tuple(mesh_ep_ranks) != tuple(range(ep)):
        return False
    if wide_pairs:
        # On wide_pairs, build_local_ranks already owns histogram + payload words;
        # the Pallas prologue pays when it replaces the _to_slots matmul.
        return expert_slot_shape == (e_total, 1)
    return (
        has_row_scale
        and block >= LANE
        and block % LANE == 0
        and (t_local * topk) % block == 0
    )


def _lane_gather_2d(operand_2d: jax.Array, indices_2d: jax.Array) -> jax.Array:
    """Per-row 128-lane VPERM lookup ``operand_2d[r, indices_2d[r, l]]``."""
    coords = indices_2d[..., None]
    dnums = lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(1,),
        start_index_map=(1,),
        operand_batching_dims=(0,),
        start_indices_batching_dims=(0,),
    )
    return lax.gather(
        operand_2d,
        coords,
        dimension_numbers=dnums,
        slice_sizes=(1, 1),
        unique_indices=False,
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _map_slot_banks(
    slot_rows: tuple[jax.Array, ...], raw_id: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Map one [1, 128] row of logical expert ids through 128-lane slot banks."""
    valid_slot = raw_id >= 0
    safe_id = jnp.where(valid_slot, raw_id, jnp.int32(0))
    bank = safe_id >> 7
    lane_idx = safe_id & jnp.int32(LANE - 1)
    looked = [_lane_gather_2d(s, lane_idx) for s in slot_rows]
    mapped = looked[-1]
    for b_idx in range(len(looked) - 2, -1, -1):
        mapped = jnp.where(bank == b_idx, looked[b_idx], mapped)
    return valid_slot, mapped


def _renorm_weights_vmem(
    scores_all: jax.Array,
    routed_all: jax.Array,
    *,
    rows_pad: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> jax.Array:
    w_all = scores_all
    if renormalize:
        s_sum = _lane_gather_2d(scores_all, jnp.zeros((rows_pad, LANE), jnp.int32))
        for k in range(1, topk):
            s_sum = s_sum + _lane_gather_2d(
                scores_all, jnp.full((rows_pad, LANE), k, jnp.int32)
            )
        denom = jnp.maximum(s_sum, jnp.float32(1e-20))
        w_all = w_all / jnp.where(routed_all, denom, jnp.float32(1.0))
    if routed_scaling_factor != 1.0:
        w_all = w_all * jnp.float32(routed_scaling_factor)
    return jnp.where(routed_all, w_all, jnp.float32(0.0))


@functools.cache
def _build_packed_kernel(
    rows: int,
    topk: int,
    e_total: int,
    block: int,
    scale_at: int,
    count_at: int,
    width: int,
    renormalize: bool,
    routed_scaling_factor: float,
    interpret: bool,
):
    rows_pad = _align_up(rows, SUBLANE)
    n_banks = e_total // LANE
    n_pair_rows = scale_at // LANE
    n_pair_rows_pad = _align_up(n_pair_rows, SUBLANE)
    rows_per_block = block // LANE
    n_blocks = (rows * topk) // block
    n_blocks_pad = _align_up(n_blocks, SUBLANE)
    n_scale_rows = (count_at - scale_at) // LANE
    n_scale_rows_pad = _align_up(n_scale_rows, SUBLANE)
    n_width_rows = width // LANE
    n_width_rows_pad = _align_up(n_width_rows, SUBLANE)
    scale_row_off = scale_at // LANE
    count_row_off = count_at // LANE
    vmem_bytes = (8 << 20) if rows_pad <= 2048 else (16 << 20)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def kernel(
        pairs_in_vmem,     # [n_pair_rows_pad, 128] int32
        scores_in_vmem,    # [rows_pad, 128] f32
        routed_in_vmem,    # [rows_pad, 128] int32
        slot_vmem,         # [8, 128] int32
        scales_in_vmem,    # [n_scale_rows_pad, 128] int32
        weights_out_vmem,  # [rows_pad, 128] f32
        packed_out_vmem,   # [n_width_rows_pad, 128] int32
        bhist_out_vmem,    # [n_blocks_pad, e_total] int32
    ):
        lane_base = jnp.arange(LANE, dtype=jnp.int32)[None, :]
        bank_lanes = tuple(lane_base + jnp.int32(b * LANE) for b in range(n_banks))

        scores_all = scores_in_vmem[...]
        routed_all = routed_in_vmem[...] != 0
        weights_out_vmem[...] = _renorm_weights_vmem(
            scores_all,
            routed_all,
            rows_pad=rows_pad,
            topk=topk,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )

        packed_out_vmem[...] = jnp.zeros((n_width_rows_pad, LANE), jnp.int32)
        bhist_out_vmem[...] = jnp.zeros((n_blocks_pad, e_total), jnp.int32)
        slot_rows = tuple(slot_vmem[pl.ds(b, 1), :] for b in range(n_banks))
        totals = [jnp.zeros((1, LANE), jnp.int32) for _ in range(n_banks)]

        for blk_i in range(n_blocks):
            blk_counts = [jnp.zeros((1, LANE), jnp.int32) for _ in range(n_banks)]
            for sub in range(rows_per_block):
                p = blk_i * rows_per_block + sub
                raw_id = pairs_in_vmem[pl.ds(p, 1), :]
                valid_slot, mapped = _map_slot_banks(slot_rows, raw_id)
                is_unrouted_real = raw_id == jnp.int32(-1)
                out_pair = jnp.where(
                    valid_slot,
                    mapped,
                    jnp.where(is_unrouted_real, jnp.int32(e_total), jnp.int32(0)),
                )
                packed_out_vmem[pl.ds(p, 1), :] = out_pair

                hist_id = jnp.where(valid_slot, mapped, jnp.int32(e_total))
                bcast = jnp.broadcast_to(hist_id, (LANE, LANE)).T
                for b in range(n_banks):
                    blk_counts[b] = blk_counts[b] + jnp.sum(
                        (bcast == bank_lanes[b]).astype(jnp.int32),
                        axis=0,
                        keepdims=True,
                    )
            for b in range(n_banks):
                bhist_out_vmem[pl.ds(blk_i, 1), pl.ds(b * LANE, LANE)] = blk_counts[b]
                totals[b] = totals[b] + blk_counts[b]

        for sr_i in range(n_scale_rows):
            packed_out_vmem[pl.ds(scale_row_off + sr_i, 1), :] = scales_in_vmem[
                pl.ds(sr_i, 1), :
            ]
        for b in range(n_banks):
            packed_out_vmem[pl.ds(count_row_off + b, 1), :] = totals[b]

    return pl.pallas_call(
        kernel,
        grid=(),
        in_specs=[vmem, vmem, vmem, vmem, vmem],
        out_specs=[vmem, vmem, vmem],
        out_shape=[
            jax.ShapeDtypeStruct((rows_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((n_width_rows_pad, LANE), jnp.int32),
            jax.ShapeDtypeStruct((n_blocks_pad, e_total), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"dsv41_moe_routing_meta_packed_r{rows}_b{block}",
    )


@functools.cache
def _build_slots_weights_kernel(
    rows: int,
    topk: int,
    e_total: int,
    renormalize: bool,
    routed_scaling_factor: float,
    interpret: bool,
):
    rows_pad = _align_up(rows, SUBLANE)
    n_banks = e_total // LANE
    n_pair_rows = _align_up(rows * topk, LANE) // LANE
    n_pair_rows_pad = _align_up(n_pair_rows, SUBLANE)
    vmem_bytes = (8 << 20) if rows_pad <= 2048 else (16 << 20)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def kernel(
        pairs_in_vmem,     # [n_pair_rows_pad, 128] int32
        scores_in_vmem,    # [rows_pad, 128] f32
        routed_in_vmem,    # [rows_pad, 128] int32
        slot_vmem,         # [8, 128] int32
        weights_out_vmem,  # [rows_pad, 128] f32
        pairs_out_vmem,    # [n_pair_rows_pad, 128] int32
    ):
        scores_all = scores_in_vmem[...]
        routed_all = routed_in_vmem[...] != 0
        weights_out_vmem[...] = _renorm_weights_vmem(
            scores_all,
            routed_all,
            rows_pad=rows_pad,
            topk=topk,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )

        pairs_out_vmem[...] = jnp.zeros((n_pair_rows_pad, LANE), jnp.int32)
        slot_rows = tuple(slot_vmem[pl.ds(b, 1), :] for b in range(n_banks))
        for p in range(n_pair_rows):
            raw_id = pairs_in_vmem[pl.ds(p, 1), :]
            valid_slot, mapped = _map_slot_banks(slot_rows, raw_id)
            is_unrouted_real = raw_id == jnp.int32(-1)
            pairs_out_vmem[pl.ds(p, 1), :] = jnp.where(
                valid_slot,
                mapped,
                jnp.where(is_unrouted_real, jnp.int32(e_total), jnp.int32(0)),
            )

    return pl.pallas_call(
        kernel,
        grid=(),
        in_specs=[vmem, vmem, vmem, vmem],
        out_specs=[vmem, vmem],
        out_shape=[
            jax.ShapeDtypeStruct((rows_pad, LANE), jnp.float32),
            jax.ShapeDtypeStruct((n_pair_rows_pad, LANE), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"dsv41_moe_routing_meta_slots_r{rows}",
    )


def _prepare_common_inputs(
    topk_ids: jax.Array,
    topk_scores: jax.Array,
    row_routes: jax.Array,
    expert_slot: jax.Array | None,
    *,
    rows: int,
    topk: int,
    e_total: int,
    n_pair_rows_pad: int,
):
    rows_pad = _align_up(rows, SUBLANE)
    n_banks = e_total // LANE
    clipped = jnp.clip(topk_ids.astype(jnp.int32), 0, e_total - 1)
    masked_ids = jnp.where(row_routes, clipped, jnp.int32(-1)).reshape(-1)
    pad_p = n_pair_rows_pad * LANE - masked_ids.size
    pairs_in = (
        jnp.pad(masked_ids, (0, pad_p), constant_values=jnp.int32(-2))
        if pad_p
        else masked_ids
    ).reshape(n_pair_rows_pad, LANE)
    scores_in = jnp.pad(
        topk_scores.astype(jnp.float32),
        ((0, rows_pad - rows), (0, LANE - topk)),
    )
    routed_1d = row_routes.astype(jnp.int32)
    if rows_pad != rows:
        routed_1d = jnp.pad(routed_1d, ((0, rows_pad - rows), (0, 0)))
    routed_in = jnp.broadcast_to(routed_1d, (rows_pad, LANE))
    slot_flat = (
        jnp.arange(e_total, dtype=jnp.int32)
        if expert_slot is None
        else expert_slot.astype(jnp.int32).reshape(e_total)
    )
    slot_in = jnp.pad(
        slot_flat.reshape(n_banks, LANE),
        ((0, MAX_SLOT_BANKS - n_banks), (0, 0)),
    )
    return pairs_in, scores_in, routed_in, slot_in


def pallas_routing_meta_packed(
    topk_ids: jax.Array,
    topk_scores: jax.Array,
    row_routes: jax.Array,
    expert_slot: jax.Array | None,
    scale_bits: jax.Array,
    *,
    e_total: int,
    block: int,
    layout: tuple[int, int, int],
    renormalize: bool,
    routed_scaling_factor: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """One-call VMEM Pallas routing metadata for non-wide push MoE shapes.

    Returns ``(topk_weights, packed, local_blocks, block_hist)`` matching
    ``layer_k512.select_local`` bit-exactly on all int32 outputs and within
    1-2 ULP on float32 ``topk_weights``.
    """
    rows, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    scale_at, count_at, width = layout
    n_pair_rows = scale_at // LANE
    n_pair_rows_pad = _align_up(n_pair_rows, SUBLANE)
    n_scale_rows = (count_at - scale_at) // LANE
    n_scale_rows_pad = _align_up(n_scale_rows, SUBLANE)
    n_width_rows = width // LANE
    n_blocks = (rows * topk) // block

    pairs_in, scores_in, routed_in, slot_in = _prepare_common_inputs(
        topk_ids,
        topk_scores,
        row_routes,
        expert_slot,
        rows=rows,
        topk=topk,
        e_total=e_total,
        n_pair_rows_pad=n_pair_rows_pad,
    )
    pad_s = n_scale_rows_pad * LANE - rows
    scales_in = (
        jnp.pad(scale_bits.astype(jnp.int32), (0, pad_s))
        if pad_s
        else scale_bits.astype(jnp.int32)
    ).reshape(n_scale_rows_pad, LANE)

    call = _build_packed_kernel(
        rows,
        topk,
        int(e_total),
        int(block),
        int(scale_at),
        int(count_at),
        int(width),
        bool(renormalize),
        float(routed_scaling_factor),
        bool(interpret),
    )
    weights_pad, packed_2d, bhist_pad = call(
        pairs_in, scores_in, routed_in, slot_in, scales_in
    )
    topk_weights = weights_pad[:rows, :topk]
    packed = packed_2d[:n_width_rows, :].reshape(width)
    local_blocks = packed[: rows * topk].reshape(n_blocks, block)
    block_hist = bhist_pad[:n_blocks, :]
    return topk_weights, packed, local_blocks, block_hist


def pallas_routing_meta_slots_weights(
    topk_ids: jax.Array,
    topk_scores: jax.Array,
    row_routes: jax.Array,
    expert_slot: jax.Array | None,
    *,
    e_total: int,
    renormalize: bool,
    routed_scaling_factor: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """One-call VMEM Pallas slot-lookup + weight renorm for ``wide_pairs`` shapes.

    Returns ``(topk_weights, pairs)`` where ``pairs`` is flat int32
    ``[rows * topk]`` ready for ``build_local_ranks``.
    """
    rows, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    n_pair_rows = _align_up(rows * topk, LANE) // LANE
    n_pair_rows_pad = _align_up(n_pair_rows, SUBLANE)

    pairs_in, scores_in, routed_in, slot_in = _prepare_common_inputs(
        topk_ids,
        topk_scores,
        row_routes,
        expert_slot,
        rows=rows,
        topk=topk,
        e_total=e_total,
        n_pair_rows_pad=n_pair_rows_pad,
    )
    call = _build_slots_weights_kernel(
        rows,
        topk,
        int(e_total),
        bool(renormalize),
        float(routed_scaling_factor),
        bool(interpret),
    )
    weights_pad, pairs_2d = call(pairs_in, scores_in, routed_in, slot_in)
    topk_weights = weights_pad[:rows, :topk]
    pairs = pairs_2d[:n_pair_rows, :].reshape(-1)[: rows * topk]
    return topk_weights, pairs
