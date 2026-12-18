# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/experimental/push_fused_moe/layer.py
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
"""Push routed activations into expert slabs and combine their outputs.

The push build run for every format (see the package's fused_ep_moe_push).
K32Z takes the same tables, exchange and combine; only its expert FFN (the
K32Z kernel body and its shift-table operands) differs."""

import functools
import threading
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax

from sglang_tpu._logging import get_logger
from sglang_tpu.fp8_swiglu_mlp import (
    fp8_swiglu_down,
    fp8_swiglu_gate_up,
    fp8_swiglu_mlp,
    fp8_swiglu_mlp_k_shards,
)
from sglang_tpu.fp8_swiglu_mlp import is_supported as shared_expert_fused
from sglang_tpu.moe.pallas.fused_moe_v2 import host as _host
from sglang_tpu.moe.pallas.fused_moe_v2.host import (
    BLOCK_FP4_FORMATS,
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
    fp4_scale_rows,
    k32z_table_geometry,
    local_slab_rows,
    pair_block_hist,
    ragged_stride_bound,
    routing_block,
    shard_count_vector,
    shard_expert_slabs,
    shard_push_tables_in_rows,
    shard_transport_tables_in_blocks,
    weight_form,
    weight_format_of_dtype,
)
from sglang_tpu.moe.pallas.fused_moe_v2.kernel import (
    combine_step_tokens,
    mesh_id_axis,
    rowquant_fp8,
    rowquant_fp8_with_absmax,
)
from sglang_tpu.moe.pallas.fused_moe_v2.layer import (
    SCORING_FNS,
    _apply_scoring_fn,
    _combine_arrivals,
    _exchange_layout,
    _relabel_expert_ids_to_mesh_order,
    _row_routes,
    _to_slots,
    _unpack_routing_exchange,
    _unpermute_load_to_ep_rank_order,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.host import (
    build_routing_tables_sharded,
    local_sort_activations,
    local_sort_tokens,
    push_dispatch_segments,
    push_dispatch_tables,
    routing_pairs_from_tables,
    run_tables,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.kernel import (
    DECODE_VMEM_FOLD_TOKENS,
    DECODE_VMEM_MAX_BYTES,
    DECODE_VMEM_TOKENS,
    SMALL_RUNG_UNIT,
    build_combine_decode_chunked_kernel,
    build_combine_decode_kernel,
    build_combine_decode_vmem_kernel,
    build_combine_fs_kernel,
    build_push_moe_kernel,
    decode_chunk_tokens,
    decode_combine_applies,
    decode_vmem_bytes,
    fold_scaled_add,
    fs_combine_chunk,
    ladder_with_small_rung,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.plan_kernel_k512 import (
    LANES,
    build_exchange_rows_tables,
    build_exchange_rows_tables_split,
    build_local_ranks,
    build_pair_rows,
    build_pair_tables,
    build_push_tables,
    pair_tables_apply,
    pair_tables_v2_on,
    wide_pad_pairs,
    wide_pair_tables_apply,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.routing import prepare_routing
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.routing_meta import (
    pallas_routing_meta_packed,
    pallas_routing_meta_slots_weights,
    routing_meta_pallas_applies,
    routing_meta_pallas_enabled,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.sc_dispatch import (
    sc_dispatch_chunk_2core,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.tc_exchange_k512 import (
    build_tc_exchange_all_gather,
    build_tc_exchange_all_gather_rows,
)
from sglang_tpu.moe.pallas.fused_moe_v2.router_ops import pallas_select
from sglang_tpu.moe.pallas.fused_moe_v2.token_parallel import TokenReplicaLayout

logger = get_logger(__name__)

_SHARED_INOP_LOGGED: set = set()


def _log_shared_inop(rows: int, kernel: str, split: bool) -> None:
    """Once per (rows, kernel, split), at lowering: the in-op shared expert ran
    inside this op (scope moe_shared_expert), as the fused Pallas kernel
    (fp8_swiglu_mlp.SHARED_EXPERT_TUNING shapes) or as XLA matmuls."""
    key = (rows, kernel, split)
    if key not in _SHARED_INOP_LOGGED:
        _SHARED_INOP_LOGGED.add(key)
        logger.info(
            "[dsv41] site=fused_ep_shared_inop rows=%d used=True kernel=%s split=%s",
            rows,
            kernel,
            split,
        )


_SHARED_ABSMAX_LOGGED: set = set()


def _log_shared_absmax_reuse(t_local: int, used: bool) -> None:
    """Once per (t_local, used), at lowering: whether the in-op shared expert's
    x quant took the routed rowquant's row absmax instead of reducing x again
    (shared_absmax_reuse)."""
    key = (t_local, used)
    if key not in _SHARED_ABSMAX_LOGGED:
        _SHARED_ABSMAX_LOGGED.add(key)
        logger.info(
            "[dsv41] site=shared_absmax_reuse used=%s t_local=%d", used, t_local
        )


_LOGGED_PATHS: set = set()
# fp8_linear._quantize_activation_per_row's floor on the per-row activation scale.
SERVING_ACT_SCALE_FLOOR = 1e-12


def _wide_pad_buckets(spec) -> tuple[int, ...]:
    """wide_pad's buckets: a comma-separated string (the env) or ints."""
    if isinstance(spec, str):
        return tuple(int(b) for b in spec.replace(" ", "").split(",") if b)
    return tuple(int(b) for b in spec or ())


def _log_path(t_local: int, path: str, used: bool) -> None:
    """Trace-time record, once per (t_local, path), of which push build serves a
    compiled bucket, so a serving log shows engagement per bucket."""
    key = (int(t_local), path, bool(used))
    if key not in _LOGGED_PATHS:
        _LOGGED_PATHS.add(key)
        logger.info(
            "push MoE path: t_local=%d %s %s",
            key[0],
            path,
            "USED" if used else "not used",
        )


_SMALL_RUNG_LOGGED: set = set()


def _log_small_rung(t_local: int, small_rung: int, max_rows: int, used: bool) -> None:
    """Trace-time record, once per (t_local, small_rung, max_rows, used), of
    whether a compiled bucket's push kernel runs the small decode rung
    (SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG, gated to steps of at most
    max_rows rows per rank)."""
    key = (int(t_local), int(small_rung), int(max_rows), bool(used))
    if key not in _SMALL_RUNG_LOGGED:
        _SMALL_RUNG_LOGGED.add(key)
        logger.info(
            "[moe] site=push_small_rung used=%s t_local=%d rung=%d max_rows=%d",
            key[3],
            key[0],
            key[1],
            key[2],
        )


_TRIMS_LOGGED: set = set()
_STAGING_LOGGED: set = set()


def _resolve_hbm_staging(hbm_staging, t_local: int) -> bool:
    """The op's hbm_staging, turned off for push buckets below
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS (same values, one hop less)."""
    from sglang_tpu.envs import envs as tpu_envs

    staged = bool(hbm_staging)
    min_rows = int(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS.get())
    if staged and min_rows and int(t_local) < min_rows:
        staged = False
        if int(t_local) not in _STAGING_LOGGED:
            _STAGING_LOGGED.add(int(t_local))
            logger.info("[moe] site=push_hbm_staging t=%d staged=False", int(t_local))
    return staged


_EP_MAJOR_LOGGED: set = set()


def _log_ep_major(t_local: int) -> None:
    if int(t_local) not in _EP_MAJOR_LOGGED:
        _EP_MAJOR_LOGGED.add(int(t_local))
        logger.info("[moe] site=push_tables_ep_major t=%d used=True", int(t_local))


def _ep_major_tables(tables, g_local: int, ep: int, t_local: int):
    """The kernel's five [g_local, ep] transport tables as [ep, g_local]
    (tables_ep_major): same values, transposed for SMEM's lane padding, for
    the routing paths without a table kernel (which stores them so itself)."""
    _log_ep_major(t_local)
    if len(tables) != 5 or any(
        t.size != g_local * ep or (t.ndim == 2 and t.shape != (g_local, ep))
        for t in tables
    ):
        raise ValueError(
            f"ep-major transport tables: expected five [{g_local}, {ep}] tables, got "
            f"{[tuple(t.shape) for t in tables]}"
        )
    return tuple(t.reshape(g_local, ep).T for t in tables)


def _log_decode_trims(t_local: int, parts: dict) -> None:
    """Trace-time record, once per (t_local, parts), of which decode trims a
    compiled bucket runs."""
    key = (int(t_local),) + tuple(parts.values())
    if key not in _TRIMS_LOGGED:
        _TRIMS_LOGGED.add(key)
        logger.info(
            "push_decode_trims used=%s t=%d skip=%s fold=%s cumsum=%s payload_rows=%s",
            any(parts.values()),
            key[0],
            parts["skip"],
            parts["fold"],
            parts["cumsum"],
            parts["payload_rows"],
        )


def _decode_trims(
    *,
    t_local,
    decode_skip_rows,
    decode_combine,
    has_fold,
    wide_pairs,
    split_shared,
    pair_kernel_runs,
):
    """The decode trims one step of an op built with decode_trims runs. Every
    one is bit-exact; each is a trace-time branch keyed by the op's decode_trims.

    - skip: the one-pass decode combine fetches and sums only routed rows. At
      the padded push buckets only: at a full bucket it costs more than it
      saves (bench 4.16 -> 5.01 us at 16 of 16 live).
    - fold: the skipping decode combine also applies the in-op shared add
      (the full-loop kernel would have to mask every row, which lost at t48).
    - cumsum: the local sort's segment ends as one masked sum (non-wide sort).
    - payload_rows: the split exchange copies payload rows 0..1 into VMEM for
      the pair kernel."""
    one_pass = bool(decode_combine and decode_combine_applies(t_local))
    return dict(
        skip=one_pass and t_local in decode_skip_rows,
        fold=one_pass and t_local in decode_skip_rows and has_fold,
        cumsum=not wide_pairs,
        payload_rows=bool(split_shared and pair_kernel_runs),
    )


# The standard logging.Logger has no warning_once; log each clamp once.
@functools.lru_cache(maxsize=None)
def _warn_sc_prepush_clamped(n_pre, g_local):
    logger.warning(
        "push fused EP MoE: sc_prepush %d exceeds the %d experts per shard; using %d",
        n_pre,
        g_local,
        g_local,
    )


# light_prepush applies from this many local slots up: the heavy experts it
# takes off the pre-push need visits to arrive in (at DP16 the 9-slot kernel
# lost ~20 us a call with it while the 25-slot kernel held its time).
LIGHT_PREPUSH_MIN_SLOTS = 16


def _pack_routing_exchange(pairs, scale_bits, counts, layout):
    """The flat i32 payload: pairs [t*K], row-scale bits [t], counts [E],
    zero-padded to the layout's width."""
    scale_at, count_at, width = layout
    # Padded in place rather than concatenated with zero arrays: XLA keeps
    # those zeros as HBM constants that the concatenation reads back.
    parts = [jnp.pad(pairs, (0, scale_at - pairs.size))]
    if scale_bits is not None:
        parts.append(jnp.pad(scale_bits, (0, count_at - scale_at - scale_bits.size)))
    parts.append(jnp.pad(counts, (0, width - count_at - counts.size)))
    return jnp.concatenate(parts)


def decode_chunked_combine() -> bool:
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED: combine 64 < t_local < 256
    steps in the chunked one-pass decode combine (default off)."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.get())


def nowhere_no_gather_on() -> bool:
    """SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER: replace the per-row
    ``jnp.take_along_axis`` gather + ``jnp.argmax`` in
    ``_nowhere_slots_read_a_routed_row`` with a pure-VPU backwards select chain
    (0 ``stablehlo.gather``, 0 ``stablehlo.reduce``; bit-exact)."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.get())


def _nowhere_slots_read_a_routed_row(
    pos, mirror_pos, topk_idx, e_total, *, no_gather: bool = False
):
    """[t, topk] arrival rows with each nowhere slot (id e_total) of a routed
    row pointed at the row's first routed slot. Its weight is zero, and a
    written row times zero is zero, where an unwritten one may be NaN."""
    routed = topk_idx < e_total
    if no_gather:
        k = topk_idx.shape[1]

        def fill(table):
            acc = table[:, 0]
            for c in range(k - 1, -1, -1):
                acc = jnp.where(routed[:, c], table[:, c], acc)
            return jnp.where(routed, table, acc[:, None])

        return fill(pos), fill(mirror_pos)
    first = jnp.argmax(routed, axis=1)[:, None]

    def fill(table):
        return jnp.where(routed, table, jnp.take_along_axis(table, first, axis=1))

    return fill(pos), fill(mirror_pos)


def w1_trim_on() -> bool:
    """SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM, for the layer cache key."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM.get())


def w1_trim_columns(weight_format, inter, logical_intermediate_size) -> int:
    """The push kernel's w1_trim: the logical intermediate size when the env is
    on and the build streams padded FP4 gate/up columns it never reads, else 0."""
    if not (
        w1_trim_on()
        and weight_format in BLOCK_FP4_FORMATS
        and logical_intermediate_size is not None
        and int(logical_intermediate_size) < inter
    ):
        return 0
    return int(logical_intermediate_size)


def decode_vmem_applies(t_local: int, arrivals, arrival_scales, out_dtype) -> bool:
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM serves this decode step: env on, a
    bucket in kernel.DECODE_VMEM_TOKENS, the served 128-lane mirror row, and the
    staged buffers within DECODE_VMEM_MAX_BYTES. Logged once per t_local."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM.get():
        return False
    recv_rows, lane_blocks, _ = arrivals.shape
    sublanes, mirror_lanes = arrival_scales.shape
    used = (
        t_local in DECODE_VMEM_TOKENS
        and mirror_lanes == HIDDEN_LANE_BLOCK
        and decode_vmem_bytes(
            t_local=t_local,
            recv_rows=recv_rows,
            lane_blocks=lane_blocks,
            sublanes=sublanes,
            mirror_lanes=mirror_lanes,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
        )
        <= DECODE_VMEM_MAX_BYTES
    )
    _log_path(t_local, "decode_combine_vmem", used)
    return used


def decode_vmem_fold_applies(
    t_local: int, arrivals, arrival_scales, out_dtype, fold
) -> bool:
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD serves this decode step's
    XLA epilogue + _fold: env on, a fold given, a bucket in
    kernel.DECODE_VMEM_FOLD_TOKENS, bf16 out, the served 128-lane mirror row and
    the staged buffers within DECODE_VMEM_MAX_BYTES. Logged once per t_local."""
    from sglang_tpu.envs import envs as tpu_envs

    if fold is None or not tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD.get():
        return False
    recv_rows, lane_blocks, _ = arrivals.shape
    sublanes, mirror_lanes = arrival_scales.shape
    used = (
        t_local in DECODE_VMEM_FOLD_TOKENS
        and out_dtype == jnp.bfloat16
        and mirror_lanes == HIDDEN_LANE_BLOCK
        and decode_vmem_bytes(
            t_local=t_local,
            recv_rows=recv_rows,
            lane_blocks=lane_blocks,
            sublanes=sublanes,
            mirror_lanes=mirror_lanes,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            fold=True,
        )
        <= DECODE_VMEM_MAX_BYTES
    )
    _log_path(t_local, "decode_combine_vmem_fold", used)
    return used


def decode_chunked_spread() -> bool:
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_SPREAD, read when the layer traces."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_SPREAD.get())


def _spread_unrouted_slots(
    pos, mirror_pos, row_routes, arrival_rows, scale_rows, mirror_lanes
):  # fmt: skip
    """[t, topk] tables with slot j of an unrouted row pointed at arrival row
    j % arrival_rows and scale row j % scale_rows: distinct addresses, where the
    unrouted slots otherwise share one. These rows may read unwritten rows; the
    combine's caller zeroes them (the jnp.where on row_routes, or _fold's keep)."""
    t, k = pos.shape
    j = jnp.arange(t * k, dtype=pos.dtype).reshape(t, k)
    routed = row_routes.reshape(t, 1)
    spread_m = jnp.remainder(j, scale_rows).astype(mirror_pos.dtype) * mirror_lanes
    return (
        jnp.where(routed, pos, jnp.remainder(j, arrival_rows)),
        jnp.where(routed, mirror_pos, spread_m),
    )


def decode_chunked_min_rows() -> int:
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS: the fewest rows a
    shard for which the chunked combine is used (default 128)."""
    from sglang_tpu.envs import envs as tpu_envs

    return int(tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS.get())


def decode_chunked_applies(t_local: int) -> bool:
    """The chunked decode combine serves this step: env on, at least the row
    floor, and a chunk size that divides the step."""
    return (
        decode_chunked_combine()
        and t_local >= decode_chunked_min_rows()
        and bool(decode_chunk_tokens(t_local))
    )


def _combine_arrivals_fs(
    arrivals,
    arrival_scales,
    pos,
    mirror_pos,
    topk_weights,
    out_dtype,
    decode=True,
    fold=None,
    routes=None,
    skip_unrouted=False,
    fold_decode=False,
    strict_bf16=False,
):
    """v2's `_combine_arrivals`, with the arrival-scale lookup done inside the
    combine kernel (see kernel._build_combine_fs_kernel) where that kernel
    applies, the one-pass decode combine (kernel._build_combine_decode_kernel)
    at decode sizes where `decode`, and v2's XLA epilogue everywhere else.

    `fold` = (keep [t_local] bool, addend [t_local, hidden], scale) returns
    kernel.fold_scaled_add(combined zeroed where not keep, addend, scale)
    instead, inside the fs kernel where it applies, and inside the decode
    combine with `fold_decode` and `skip_unrouted`.

    `skip_unrouted` (decode combine only): tokens outside `routes` [t_local]
    bool (fold's keep where given) fetch nothing and come out zero; the other
    paths still read them, and their rows are left for the caller to zero."""
    # FP4_BQ: an XLA fold rounds to BF16 explicitly (_fold_bf16); the Pallas
    # combine kernels write BF16 outputs, so their roundings are real.
    fold_fn = _fold_bf16 if strict_bf16 else _fold
    t_local, topk = pos.shape
    recv_rows, lane_blocks, lanes = arrivals.shape
    mirror_sublanes, tile_m = arrival_scales.shape
    # A DMA does not clamp an out-of-range index the way a gather does.
    # Neither position is ever negative.
    rows = jnp.minimum(pos, recv_rows - 1)
    scl = jnp.minimum(mirror_pos, mirror_sublanes * tile_m - 1)
    _log_path(
        t_local, "decode_combine", bool(decode and decode_combine_applies(t_local))
    )
    if decode and decode_combine_applies(t_local):
        # The trims' kwargs only when on, so the default build keeps its memo key.
        trims = {}
        if skip_unrouted:
            trims["skip_unrouted"] = True
        if fold is not None and fold_decode and skip_unrouted:
            trims["out_scale"] = fold[2]
        combine = build_combine_decode_kernel(
            t_local=t_local,
            topk=topk,
            mirror_lanes=tile_m,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            **trims,
        )
        operands = (arrivals, arrival_scales, scl, topk_weights, rows)
        if not trims and decode_vmem_applies(
            t_local, arrivals, arrival_scales, out_dtype
        ):
            # SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM: the same result, rows read
            # from the receive buffer staged whole in VMEM.
            combine = build_combine_decode_vmem_kernel(
                t_local=t_local,
                topk=topk,
                mirror_lanes=tile_m,
                lane_blocks=lane_blocks,
                wire_dtype=arrivals.dtype,
                out_dtype=out_dtype,
            )
        if not trims:
            combined = combine(*operands)
            return combined if fold is None else fold_fn(combined, *fold)
        if fold is not None:
            keep = fold[0]
        elif routes is not None:
            keep = routes
        else:
            keep = jnp.ones((t_local,), jnp.bool_)
        if "out_scale" in trims:
            return combine(*operands, keep=keep, addend=fold[1])
        combined = combine(*operands, keep=keep)
        return combined if fold is None else fold_fn(combined, *fold)
    if decode and decode_chunked_combine():
        chunked = decode_chunked_applies(t_local)
        _log_path(t_local, "decode_combine_chunked", chunked)
        if chunked:
            combine = build_combine_decode_chunked_kernel(
                t_local=t_local,
                topk=topk,
                mirror_lanes=tile_m,
                lane_blocks=lane_blocks,
                wire_dtype=arrivals.dtype,
                out_dtype=out_dtype,
            )
            combined = combine(arrivals, arrival_scales, scl, topk_weights, rows)
            return combined if fold is None else fold_fn(combined, *fold)
    # v2's step rule keeps its COMBINE_MIN_TOKENS floor; the fs kernel tiles
    # by its own chunk.
    if combine_step_tokens(t_local) and fs_combine_chunk(t_local, topk):
        combine = build_combine_fs_kernel(
            t_local=t_local,
            topk=topk,
            hidden=lane_blocks * lanes,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            out_scale=None if fold is None else fold[2],
        )
        operands = (arrivals, arrival_scales, scl, topk_weights, rows)
        return combine(*operands, *(() if fold is None else fold[:2]))
    if decode and decode_vmem_fold_applies(
        t_local, arrivals, arrival_scales, out_dtype, fold
    ):
        # Replaces exactly the XLA epilogue + _fold below, rounded as XLA rounds it.
        combine = build_combine_decode_vmem_kernel(
            t_local=t_local,
            topk=topk,
            mirror_lanes=tile_m,
            lane_blocks=lane_blocks,
            wire_dtype=arrivals.dtype,
            out_dtype=out_dtype,
            fold=True,
        )
        keep, addend, scale = fold
        return combine(
            arrivals, arrival_scales, scl, topk_weights, rows, keep, addend, scale
        )
    combined = _combine_arrivals(
        arrivals, arrival_scales, pos, mirror_pos, topk_weights, out_dtype
    )
    return combined if fold is None else fold_fn(combined, *fold)


def bf16_round(x):
    """x rounded to BF16 values, as f32: lax.reduce_precision on f32, which XLA
    keeps even where excess precision lets it drop a BF16 convert (the served
    torch_tpu export does not set xla_allow_excess_precision=false). FP4_BQ's
    XLA arithmetic rounds through this wherever the default path rounds to BF16."""
    return lax.reduce_precision(x.astype(jnp.float32), exponent_bits=8, mantissa_bits=7)


def bq_router_scores(logits, scoring_fn):
    """FP4_BQ's routing scores (f32 holding BF16 values), as the default path's
    TPU router (topk.biased_topk_impl on BF16 gate logits) forms them:
    torch_tpu lowers softplus on a BF16 input as BF16 exp then BF16 log1p (no
    f32 promotion; x strictly above torch's threshold 20 passes through), and
    the square root in BF16. Each of those BF16 roundings is explicit
    (bf16_round). The f32 correction bias is added to these for selection, and
    the selected experts' weights are these, renormalized in f32."""
    if scoring_fn != "sqrtsoftplus":
        raise NotImplementedError(
            f"FP4_BQ routes with sqrtsoftplus, not {scoring_fn!r}"
        )
    x = bf16_round(logits)
    softplus = jnp.where(x > 20.0, x, bf16_round(jnp.log1p(bf16_round(jnp.exp(x)))))
    return bf16_round(jnp.sqrt(softplus))


def _fold_bf16(combined, keep, addend, scale):
    """FP4_BQ's _fold with every BF16 rounding of the default path explicit
    (bf16_round): the combined routed output, its product with the routed
    scale, and the sum with the BF16 shared output."""
    combined = jnp.where(keep[:, None], bf16_round(combined), 0.0)
    scaled = bf16_round(combined * bf16_round(jnp.float32(scale)))
    return bf16_round(bf16_round(addend) + scaled).astype(addend.dtype)


def _fold(combined, keep, addend, scale):
    """`_combine_arrivals_fs`'s `fold` on a combined output."""
    combined = jnp.where(keep[:, None], combined, jnp.zeros_like(combined))
    return fold_scaled_add(combined, addend, scale)


def _repeat_bits(bits, repeats):
    """jnp.repeat(bits, repeats) for i32 `bits` [n] as one one-hot matmul
    over the four bytes of each word.

    XLA spells the repeat as a [n, repeats] broadcast (one word in each
    128-lane row) and then flattens it; this builds the lane-dense
    [n / 128, 128 * repeats] result directly. Exact for any bit pattern: each
    output is one byte (< 256, exact in bf16) times 1.0, summed with zeros in
    f32.
    """
    (n_in,) = bits.shape
    lanes = HIDDEN_LANE_BLOCK
    n = align_up(n_in, lanes)
    bits = jnp.pad(bits, (0, n - n_in))
    shifts = 8 * jnp.arange(4, dtype=jnp.int32)[:, None, None]
    planes = (
        jnp.right_shift(bits.reshape(1, n // lanes, lanes), shifts) & 255
    ).reshape(4 * n // lanes, lanes)
    spread = (
        jnp.arange(lanes * repeats, dtype=jnp.int32)[None, :] // repeats
        == jnp.arange(lanes, dtype=jnp.int32)[:, None]
    ).astype(jnp.bfloat16)
    out = jnp.dot(
        planes.astype(jnp.bfloat16), spread, preferred_element_type=jnp.float32
    ).astype(jnp.int32)
    out = out.reshape(4, n // lanes, lanes * repeats)
    word = out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)
    return word.reshape(n * repeats)[: n_in * repeats]


# Up to this many routed pairs (decode-sized steps) the scale slab is built on
# the TensorCore (_scale_slab_onehot); above it the SparseCore scatter stays.
ONEHOT_SCALE_SLAB_MAX_PAIRS = 4096


def _scale_slab_onehot(slab_row, scale_bits, scale_rows):
    """``zeros([scale_rows * 128]).at[slab_row].add(scale_bits, mode="drop")``
    as one one-hot matmul, returned as the f32 [scale_rows, 128] slab.

    Exact for any bit pattern on every row the expert kernel reads, because each
    routed pair lands on a slab row of its own: row r = 128 * hi + lo, an
    [4 * scale_rows, n] operand holds each pair's four bit-pattern bytes on its
    hi row and an [n, 128] one-hot picks its lo lane, so every output is one
    byte (< 256, exact in bf16) times 1.0 summed with zeros in f32. Rows past
    the slab (routing_pairs_from_tables' off-shard sentinel) match no hi row
    and drop. host.local_slab_rows instead sends every off-shard pair below
    this shard to the sink row `shard_stride`, inside the slab's spare
    sublane: there the byte sums carry and differ from the scatter-add's
    (equally meaningless) sum, which is harmless only because nothing reads
    that row (host.act_scale_slab_rows). plan_kernel_k512._build_pair_tables builds the
    same slab in-kernel by the same argument. On the SparseCore the scatter delays the
    pre-push queued behind it; here it is one small matmul in VMEM.
    """
    lanes = HIDDEN_LANE_BLOCK
    (n,) = slab_row.shape
    hi = slab_row // lanes
    lo = slab_row % lanes
    shifts = 8 * jnp.arange(4, dtype=jnp.int32)
    planes = jnp.right_shift(scale_bits[None, :], shifts[:, None]) & 255  # [4, n]
    on_row = hi[None, :] == jnp.arange(scale_rows, dtype=jnp.int32)[:, None]
    a = jnp.where(on_row[None], planes[:, None, :], 0)
    a = a.astype(jnp.bfloat16).reshape(4 * scale_rows, n)
    b = (lo[:, None] == jnp.arange(lanes, dtype=jnp.int32)[None, :]).astype(
        jnp.bfloat16
    )
    out = jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.int32)
    out = out.reshape(4, scale_rows, lanes)
    word = out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)
    return lax.bitcast_convert_type(word, jnp.float32)


_LAYER_SM_CACHE = {}
_LAYER_SM_CACHE_LOCK = threading.Lock()


# Kernel schedule options (push kernel.py) a push step with at least
# `large_schedule_min_rows` rows per rank takes. Every one leaves the output bits
# unchanged; at t_local 2048 with skewed routing they cut the expert kernel ~11%
# (per-source receive semaphores, per-tile early return, own rows read in place).
# Steps of at most this many rows per rank (decode buckets) take small_rung;
# larger steps fill whole tiles, so the extra rung would only grow the program.
SMALL_RUNG_MAX_ROWS = 64

LARGE_SCHEDULE = dict(early_ship=2, defer_push=True, run_sems=8, self_direct=True)


def large_schedule_options(t_local, min_rows, ep=8):
    """LARGE_SCHEDULE when 0 < min_rows <= t_local, else no options. Its
    per-source-group run semaphores need ep split into power-of-two groups
    of run_sems; below that (ep = 1: a core's local partial) they are off,
    as layer.py's recipe does."""
    if not (min_rows and t_local >= min_rows):
        return {}
    opts = dict(LARGE_SCHEDULE)
    groups = opts["run_sems"]
    if ep % groups or (ep // groups) & (ep // groups - 1):
        opts["run_sems"] = 0
    return opts


def fused_ep_moe_push(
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
    scoring_fn="softmax",
    score_bias=None,
    hash_topk_ids=None,
    routed_scaling_factor=1.0,
    token_replica_groups=None,
    logical_intermediate_size=None,
    preprocess_topology=None,
    sc_prepush=2,
    hash_topk_weights=None,
    axis_name=None,
    tc_exchange=False,
    height_rungs_override=0,
    small_rung=0,
    small_rung_max_rows=SMALL_RUNG_MAX_ROWS,
    tables_ep_major=False,
    wide_pad="",
    tail_barrier=True,
    onehot_slots=False,
    hbm_staging=False,
    dispatch_ahead=1,
    matmul_scale_repeat=False,
    exchange_row_gather=False,
    bf16_sort_counts=False,
    slim_prepush_barrier=False,
    fused_dispatch_meta=False,
    table_kernel=False,
    exchange_tables=False,
    kernel_plan_tables=False,
    light_prepush=0,
    single_barrier=False,
    early_scale_scatter=0,
    split_exchange=False,
    onehot_scale_slab=False,
    pair_kernel=False,
    wide_pair_kernel=False,
    decode_combine=True,
    large_schedule_min_rows=0,
    decode_trims=False,
    decode_skip_rows=(),
    fuse_metadata=True,
    expert_slot=None,
    expert_load=None,
    shared_expert=None,
    shared_limit=None,
    shared_output_scale=None,
    shared_absmax_reuse=False,
    weight_offset=None,
    bq_tile_k=None,
    shared_k_shards=0,
    return_routing=False,
    x_scale=None,
    out_dtype=None,
):
    """Push implementation of fused_ep_moe_v2's fused stage.

    Operands, placement and return values follow fused_ep_moe_v2.
    preprocess_topology is accepted for compatibility and ignored.

    Dispatch and scheduling options:
    - sc_prepush: initial visit positions pushed by SparseCore (>=1,
      clamped to local experts); dispatch_ahead: TensorCore run-ahead.
    - tc_exchange: remote-DMA routing exchange; exchange_row_gather also
      gathers sorted activations and requires tc_exchange.
    - height_rungs_override: tile ladder size (0 selects the default);
      small_rung: a decode rung below the ladder (rows; 0 off), emitted only
      for steps of at most small_rung_max_rows rows per rank;
      small_rung_max_rows: that gate (default SMALL_RUNG_MAX_ROWS);
      tail_barrier, single_barrier and slim_prepush_barrier control barriers.
    - hbm_staging: stage result tiles in the HBM contribution slab.
    - onehot_slots, matmul_scale_repeat and bf16_sort_counts replace index
      operations with equivalent one-hot/matmul forms.
    - fused_dispatch_meta: build dispatch counts with the segments;
      table_kernel: fuse table construction; exchange_tables runs it inside
      the exchange; kernel_plan_tables also supplies routing-plan tables.
    - light_prepush (1 or 2): visit light experts first.
    - early_scale_scatter: release scale scatter before the shared expert
      (1), or before both the shared expert and SparseCore pre-push (2).
    - split_exchange (with exchange_tables, exchange_row_gather and the
      in-op shared expert on its unfused path): run the shared expert's
      gate_up while the routing exchange's rows are in flight
      (plan_kernel_k512.build_exchange_rows_tables_split).
    - onehot_scale_slab: build the activation scale slab of a step with at
      most ONEHOT_SCALE_SLAB_MAX_PAIRS routed pairs on the TensorCore.
    - pair_kernel (with exchange_tables and kernel_plan_tables): build a
      decode-sized step's per-pair tables and scale slab in one kernel
      (plan_kernel_k512.build_pair_tables); wide_pair_kernel: build a larger
      step's per-pair tables and local sort in two kernels
      (plan_kernel_k512.build_pair_rows, build_local_ranks).
    - decode_combine (default on): combine a step of at most
      kernel.COMBINE_TOKENS tokens a shard in the one-pass decode kernel.
    - decode_trims (bit-exact; see _decode_trims): the decode combine skips
      unrouted rows at the t_local buckets in decode_skip_rows and folds the
      in-op shared add; the local sort's segment ends are one masked sum;
      the split exchange copies the pair kernel's two payload rows.
    - fuse_metadata allows routing metadata fusion in its measured envelope.
    - shared_absmax_reuse: the in-op shared expert's x quant (unfused path)
      takes the routed rowquant's bf16 row absmax of the same rows instead of
      reducing x again; its own scale math is kept, so it is bit-exact.
    - weight_offset (i32 [1], replicated): the weight and scale tables hold
      more experts per shard than the gating routes (several layers stacked,
      local_expert_moe.stack_layers); local expert e is read in place at
      table row weight_offset + e. The routed experts are then gating's
      columns; no expert_slot, expert_load or biases.
    - x_scale (f32 [T, 1], sharded on the EP axis, optional): pre-quantized
      per-row activation scales paired with float8_e4m3fn ``x``; skips
      ``rowquant_fp8`` inside ``quantize_local`` and emits ``out_dtype``
      (default bf16). Requires unsplit token rows and no in-op shared expert.

    Routing input: the routed top-k ids of a row must be distinct (the local
    sort's count path assumes it). "Nowhere" (id e_total) fills only a whole
    row (a padding row), except with hash_topk_weights: then any slot may
    route nowhere with weight 0 (a caller masking picks per slot, e.g. layout
    2's local partial). hash_topk_weights (with hash_topk_ids) are used as
    the top-k weights as given: no scoring, renormalisation or routed scaling.

    The optional replicated FP8 shared_expert runs while pre-push is in
    flight; its output is returned separately, last. The caller owns the
    static expert layout and load accumulator."""
    if early_scale_scatter not in (0, 1, 2):
        raise ValueError(f"early_scale_scatter is 0, 1 or 2; got {early_scale_scatter}")
    dispatch_ahead = int(dispatch_ahead)
    if dispatch_ahead < 1:
        raise ValueError(f"dispatch_ahead must be >= 1; got {dispatch_ahead}")
    if shared_limit is not None and shared_expert is None:
        raise ValueError("shared_limit requires shared_expert")
    decode_trims = bool(decode_trims)
    decode_skip_rows = tuple(sorted(int(r) for r in decode_skip_rows))
    del preprocess_topology
    form = weight_form(weight_format)
    rhs_qb = QB4 if rhs_qb is None else int(rhs_qb)
    for name, w in (("w1", w1), ("w2", w2)):
        # Against the format's own element type: K32Z's weights are float4
        # like FP4's, which weight_format_of_dtype names FP4.
        actual = weight_format_of_dtype(w.dtype)
        if jnp.dtype(w.dtype) != jnp.dtype(form.weight_dtype):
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
    has_expert_slot = expert_slot is not None
    has_expert_load = expert_load is not None
    # The weight tables' experts: e_total unless the tables are a stack read
    # at weight_offset, where the routed experts are the gating's columns.
    e_weights = e_total
    has_weight_offset = weight_offset is not None
    if has_weight_offset:
        e_total = gating.shape[1]
        if (
            has_expert_slot
            or has_expert_load
            or w1_bias is not None
            or w2_bias is not None
            or e_weights < e_total
            or weight_offset.size != 1
            or not jnp.issubdtype(weight_offset.dtype, jnp.integer)
        ):
            raise ValueError(
                f"weight_offset reads {e_total} routed experts out of "
                f"{e_weights}-expert tables, with one integer offset and no "
                "expert_slot, expert_load or biases"
            )
    has_shared = shared_expert is not None
    if has_shared and (len(shared_expert) != 4 or shared_limit is None):
        raise ValueError("shared_expert is (w13, s13, w2, s2) with a shared_limit")
    if (bq_tile_k is not None) != (weight_format == WeightFormat.FP4_BQ):
        raise ValueError("bq_tile_k (gmm_v2's two k tiles) is set exactly for FP4_BQ")
    if bq_tile_k is not None:
        bq_tile_k = (int(bq_tile_k[0]), int(bq_tile_k[1]))
    shared_k_shards = int(shared_k_shards)
    return_routing = bool(return_routing)
    if shared_k_shards and (
        not has_shared
        or shared_output_scale is None
        or tuple(shared_expert[3].shape) != (shared_k_shards, hidden)
        or shared_expert[2].shape[0] % shared_k_shards
    ):
        raise ValueError(
            "shared_k_shards takes the folded in-op shared expert with its down "
            f"weight quantized per K shard: s2 [{shared_k_shards}, {hidden}]"
        )
    if shared_output_scale is not None and not has_shared:
        raise ValueError(
            "shared_output_scale scales the routed output for a shared add"
        )
    # In-op (folded) shared expert: quantize its activations with the serving
    # dense FP8 linear's floored scale, as the TP1 shared expert it replaces does.
    shared_scale_floor = (
        SERVING_ACT_SCALE_FLOOR if shared_output_scale is not None else None
    )
    # Global experts the router scores; without a layout, one slot each.
    e_logical = gating.shape[1] if has_expert_slot else e_total
    if has_expert_slot and (
        expert_slot.ndim != 2
        or expert_slot.shape[0] != e_logical
        or expert_slot.dtype != jnp.int32
        or e_total < e_logical
    ):
        raise ValueError(
            f"expert_slot must be i32 [{e_logical}, replicas] over {e_total} "
            f"slots; got {jnp.dtype(expert_slot.dtype).name}"
            f"{tuple(expert_slot.shape)}"
        )
    if has_expert_load and (
        expert_load.shape != (e_total,) or expert_load.dtype != jnp.int32
    ):
        raise ValueError(
            f"expert_load must be i32 [{e_total}], one count per physical slot; "
            f"got {jnp.dtype(expert_load.dtype).name}{tuple(expert_load.shape)}"
        )
    inter = w1.shape[2] // 2
    pad_scale_rows = (
        form.has_scales
        and form.scale_layout == "per_contraction_block"
        and w1_scale.ndim == 2
    )
    # K32Z's shift tables come flat only, [E * rows, cols] uint8, whole u8
    # sublane tiles per expert (so the per-expert view is a bitcast). The
    # gate/up field width is whatever the table's columns say it is.
    k32z_gate_up_bits = None
    # How its FFN body walks the output chunks (host.k32z_push_roll_plan),
    # keyed below like every other build choice.
    k32z_ffn_roll = None
    k32z_roll_from = 0
    # Its scale mirrors' lane unit (host.K32Z_MIRROR_UNIT): at the 128-row
    # tiles this build runs, one tile's scales are one 128-lane sublane, the
    # mirror every K512 table and combine kernel here is written for.
    mirror_unit = 0
    k32z_rungs = None
    if form.scale_layout == "column_shift":
        cols1 = w1_scale.shape[-1] if w1_scale.ndim == 2 else -1
        k32z_gate_up_bits = (cols1 * 8) // (2 * inter) if inter else 0
        mirror_unit = _host.K32Z_MIRROR_UNIT
        if _host.mirror_lanes(capacity, mirror_unit) != capacity:
            raise ValueError(
                f"K32Z push runs tiles of at most {mirror_unit} rows, one mirror "
                f"sublane each; got capacity {capacity}"
            )
        k32z_rungs = (
            None
            if tuple(_host.K32Z_RUNGS) == _host.K32Z_DEFAULT_RUNGS
            else tuple(_host.K32Z_RUNGS)
        )
        geo = k32z_table_geometry(hidden, inter, k32z_gate_up_bits)
        for name, s, want in (
            ("w1_scale", w1_scale, (e_weights * geo.rows1, geo.cols1)),
            ("w2_scale", w2_scale, (e_weights * geo.rows2, geo.cols2)),
        ):
            if tuple(s.shape) != want or jnp.dtype(s.dtype) != jnp.dtype(jnp.uint8):
                raise ValueError(
                    f"{name} {jnp.dtype(s.dtype).name}{tuple(s.shape)} is not the "
                    f"flat K32Z shift table uint8{want} the kernel takes"
                )
    elif pad_scale_rows:
        for name, s, k, n in (
            ("w1_scale", w1_scale, hidden, 2 * inter),
            ("w2_scale", w2_scale, inter, hidden),
        ):
            want = (e_weights * fp4_scale_rows(k, rhs_qb, padded=True), n)
            if tuple(s.shape) != want:
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the row-padded "
                    f"flat per_contraction_block form {want} the kernel takes"
                )
    elif form.has_scales:
        ndim = 3 if form.scale_layout == "per_contraction_block" else 2
        for name, s, n in (
            ("w1_scale", w1_scale, 2 * inter),
            ("w2_scale", w2_scale, hidden),
        ):
            if s.ndim != ndim or s.shape[0] != e_weights or s.shape[-1] != n:
                raise ValueError(
                    f"{name} layout {tuple(s.shape)} is not the "
                    f"{form.scale_layout} form the kernel takes"
                )
    if axis_name is None:
        (ax,) = mesh.axis_names
    elif axis_name in mesh.axis_names:
        # The other axes hold independent copies (a local op inside a program
        # over more devices): the kernels address peers along `ax` only.
        ax = axis_name
    else:
        raise ValueError(
            f"axis_name {axis_name!r} is not a mesh axis {mesh.axis_names}"
        )
    ep = mesh.shape[ax]
    if mesh_ep_ranks is not None:
        mesh_ep_ranks = tuple(int(r) for r in mesh_ep_ranks)
        if tuple(sorted(mesh_ep_ranks)) != tuple(range(ep)):
            raise ValueError(
                f"mesh_ep_ranks must be a permutation of range({ep}); got "
                f"{mesh_ep_ranks}"
            )
    g_local = e_total // ep
    # Experts per shard in the weight tables (g_local unless weight_offset).
    w_local = e_weights // ep
    if T % ep or gating.shape != (T, e_logical):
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
    T = ep * t_local
    if bq_tile_k is not None and routing_meta_pallas_enabled():
        # FP4_BQ routes with the default path's precision (bq_router_scores and
        # BF16 router weights); the Pallas routing-metadata prologue would
        # recompute those weights.
        raise ValueError(
            "SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS cannot run with the FP4_BQ "
            "format (bq_tile_k)"
        )
    has_x_scale = x_scale is not None
    if has_x_scale:
        if not form.quantized_activations:
            raise ValueError("pre-quantized x_scale requires quantized activations")
        if jnp.dtype(x.dtype) != jnp.dtype(jnp.float8_e4m3fn):
            raise ValueError(
                f"pre-quantized x_scale requires float8_e4m3fn x, got {x.dtype}"
            )
        if x_scale.shape != (x.shape[0], 1) or jnp.dtype(x_scale.dtype) != jnp.dtype(
            jnp.float32
        ):
            raise ValueError(
                f"x_scale must be float32 [{x.shape[0]}, 1]; got "
                f"{jnp.dtype(x_scale.dtype).name}{tuple(x_scale.shape)}"
            )
        if len(token_layout.groups[0]) != 1:
            raise ValueError("pre-quantized x_scale requires unsplit token rows")
        if has_shared:
            raise ValueError(
                "pre-quantized x_scale cannot be combined with in-op shared_expert"
            )
    resolved_out_dtype = (
        x.dtype
        if not has_x_scale
        else (jnp.bfloat16 if out_dtype is None else jnp.dtype(out_dtype))
    )
    P = jax.sharding.PartitionSpec
    stride_bound = ragged_stride_bound(T, topk, e_total, capacity)
    if ragged_stride is None:
        ragged_stride = stride_bound
    if block is None:
        block = routing_block(t_local, topk)
    wide_pairs = bool(
        wide_pair_kernel
        and exchange_tables
        and kernel_plan_tables
        and wide_pair_tables_apply(t_local, topk, block)
    )
    # wide_pad: steps between the pair kernel and the wide path's whole-1024
    # tiles (T96 / T144) run the wide kernels on pairs padded with
    # nowhere pairs to `wide_n`, in 128-pair blocks; the tables are cut back.
    wide_n, wide_block = t_local * topk, block
    if (
        t_local in _wide_pad_buckets(wide_pad)
        and wide_pair_kernel
        and exchange_tables
        and kernel_plan_tables
    ):
        padded = wide_pad_pairs(t_local, topk) if not wide_pairs else None
        if padded is not None:
            wide_pairs, wide_n, wide_block = True, padded, LANES
        _log_path(t_local, "wide_pad_pairs", padded is not None)
    if ragged_stride % capacity != 0 or ragged_stride < stride_bound:
        raise ValueError(
            f"ragged_stride {ragged_stride} must be a multiple of capacity "
            f"{capacity} and at least the no-drop bound {stride_bound}"
        )
    has_w1_bias = w1_bias is not None
    has_w2_bias = w2_bias is not None
    has_score_bias = score_bias is not None
    has_hash_ids = hash_topk_ids is not None
    if scoring_fn not in SCORING_FNS:
        raise ValueError(f"scoring_fn must be one of {SCORING_FNS}; got {scoring_fn!r}")
    if has_score_bias and score_bias.shape not in (
        (e_logical,),
        (gating.shape[0], e_logical),
    ):
        raise ValueError(
            f"score_bias must be one value per global expert, [{e_logical}], "
            f"or one such row per token; got {tuple(score_bias.shape)}"
        )
    row_bias = score_bias is not None and score_bias.ndim == 2
    if has_hash_ids and (
        hash_topk_ids.shape != (x.shape[0], topk)
        or not jnp.issubdtype(hash_topk_ids.dtype, jnp.integer)
    ):
        raise ValueError(
            f"hash_topk_ids must be integer expert ids [{x.shape[0]}, {topk}]; "
            f"got {hash_topk_ids.dtype}{tuple(hash_topk_ids.shape)}"
        )
    # Precomputed top-k weights beside the precomputed ids (a caller that routed
    # over a larger expert set, e.g. one core's local partial of a layer whose
    # top-k ran over all experts): used as given, no scoring, renormalisation or
    # routed scaling here. A pair routed nowhere (id e_total) carries nothing.
    has_hash_weights = hash_topk_weights is not None
    nowhere_no_gather = has_hash_weights and nowhere_no_gather_on()
    if has_hash_weights and (
        not has_hash_ids
        or hash_topk_weights.shape != (x.shape[0], topk)
        or not jnp.issubdtype(hash_topk_weights.dtype, jnp.floating)
    ):
        raise ValueError(
            f"hash_topk_weights needs hash_topk_ids and must be float [{x.shape[0]}, {topk}]; "
            f"got {hash_topk_weights.dtype}{tuple(hash_topk_weights.shape)}"
        )
    # Visit positions [0, n_pre) go out on the SparseCore before the kernel;
    # at least one, so the kernel always starts on rows that have landed.
    n_pre = int(sc_prepush)
    if n_pre < 1:
        raise ValueError(f"sc_prepush must be >= 1; got {sc_prepush}")
    if n_pre > g_local:
        _warn_sc_prepush_clamped(n_pre, g_local)
        n_pre = g_local
    tc_exchange = bool(tc_exchange)
    exchange_row_gather = bool(exchange_row_gather)
    if kernel_plan_tables and not (table_kernel and sharded_plan):
        raise ValueError("kernel_plan_tables needs table_kernel and sharded_plan")
    if exchange_tables and not (table_kernel and exchange_row_gather):
        raise ValueError("exchange_tables needs table_kernel and exchange_row_gather")
    light_prepush = int(light_prepush)
    if light_prepush not in (0, 1, 2):
        raise ValueError(f"light_prepush is 0, 1 or 2; got {light_prepush}")
    if light_prepush and not table_kernel:
        raise ValueError("light_prepush orders the visits in the table kernel")
    if g_local < LIGHT_PREPUSH_MIN_SLOTS:
        light_prepush = 0
    if exchange_row_gather and not tc_exchange:
        raise ValueError(
            "exchange_row_gather needs the TensorCore exchange (tc_exchange)"
        )
    height_rungs_override = int(height_rungs_override)
    small_rung = int(small_rung)
    small_rung_max_rows = int(small_rung_max_rows)
    if small_rung < 0 or not 0 <= height_rungs_override < SMALL_RUNG_UNIT:
        raise ValueError(
            f"small_rung must be >= 0 and height_rungs_override in "
            f"[0, {SMALL_RUNG_UNIT}); got {small_rung}, {height_rungs_override}"
        )
    if small_rung_max_rows < 0:
        raise ValueError(f"small_rung_max_rows must be >= 0; got {small_rung_max_rows}")
    # K32Z emits its own rung ladder (host.k32z_tile_height_rungs) and takes no
    # override: the decode rung is a K512 ladder option, off for K32Z builds.
    if small_rung and t_local <= small_rung_max_rows and k32z_gate_up_bits is None:
        height_rungs_override += int(small_rung) * SMALL_RUNG_UNIT
    if small_rung:
        # Engaged only when the rung changes the kernel's ladder (a rung equal
        # to the default first rung, or not a whole ROWBLK below it, does not).
        rungs = height_rungs_override % SMALL_RUNG_UNIT
        _log_small_rung(
            t_local,
            small_rung,
            small_rung_max_rows,
            ladder_with_small_rung(capacity, height_rungs_override)
            != ladder_with_small_rung(capacity, rungs),
        )
    tail_barrier = bool(tail_barrier)
    # ep 1 ships every tile from VMEM (push kernel: no HBM -> HBM self-hop).
    hbm_staging = _resolve_hbm_staging(hbm_staging, t_local) and ep > 1
    # Every window past the last visit position issues the same program.
    dispatch_ahead = min(dispatch_ahead, g_local)
    w1_trim = w1_trim_columns(weight_format, inter, logical_intermediate_size)
    if k32z_gate_up_bits is not None:
        # How the K32Z bodies walk their chunks, from this build's slab
        # (host.k32z_push_roll_plan; no per-bucket settings); keyed below like
        # the rest.
        k32z_ffn_roll, k32z_roll_from = _host.k32z_push_roll_plan(
            ragged_stride, ep, g_local, hidden, inter
        )
    kfn = build_push_moe_kernel(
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
        push_tokens=t_local,
        sc_prepush=n_pre,
        height_rungs_override=height_rungs_override,
        tail_barrier=tail_barrier,
        hbm_staging=hbm_staging,
        dispatch_ahead=dispatch_ahead,
        single_barrier=bool(single_barrier),
        **large_schedule_options(t_local, large_schedule_min_rows, ep),
        # Only when on, so every default build keeps its memo key and name.
        **({"w1_trim": w1_trim} if w1_trim else {}),
        # Only when on, so every default build keeps its memo key and name.
        **({"tables_ep_major": True} if tables_ep_major else {}),
        **({"weight_offset": True} if has_weight_offset else {}),
        **({"bq_tile_k": bq_tile_k} if bq_tile_k is not None else {}),
        # K32Z's FFN body; passed only for K32Z, so other builds keep their key.
        **(
            {}
            if k32z_gate_up_bits is None
            else {
                "k32z_gate_up_bits": k32z_gate_up_bits,
                "k32z_ffn_roll": k32z_ffn_roll,
                "k32z_roll_from": k32z_roll_from,
                "mirror_unit": mirror_unit,
                # Read at trace time; None where it is the default ladder.
                "k32z_rungs": k32z_rungs,
            }
        ),
    )
    if w1_trim_on():
        _log_path(t_local, "w1_trim", bool(w1_trim))

    layout = _exchange_layout(t_local, topk, e_total, form.quantized_activations)
    if wide_n != t_local * topk:
        # The padded words fill the pair section; scales and counts follow it.
        grow = wide_n - layout[0]
        layout = (wide_n, layout[1] + grow, layout[2] + grow)
    # compute_local's pair-kernel branch, given the exchange-table payload.
    pair_kernel_runs = bool(
        not wide_pairs
        and kernel_plan_tables
        and pair_kernel
        and form.quantized_activations
        and pair_tables_apply(
            t_local, topk, layout[0], act_scale_slab_rows(ragged_stride)
        )
    )

    def exchange_all_gather(packed, rank_l):
        """The routing exchange all-gather of the flat i32 payload."""
        if tc_exchange:
            return build_tc_exchange_all_gather(
                ep=ep, width=packed.size, single_barrier=bool(single_barrier)
            )(packed, rank_l[0, 0])
        return lax.all_gather(packed, ax, axis=0, tiled=True)

    def unpack_operands(scales_gating_biases):
        """(w1 scale, w2 scale, gate, hash ids, score bias, slot table, load
        accumulator, shared expert, bias iterator)."""
        operands = iter(scales_gating_biases)
        if pad_scale_rows:
            # [G * rows, N] -> [G, rows, N]: whole sublane tiles per expert,
            # so this is a bitcast of the operand rather than a relayout.
            w1s_l = next(operands).reshape(
                w_local, fp4_scale_rows(hidden, rhs_qb, padded=True), 2 * inter
            )
            w2s_l = next(operands).reshape(
                w_local, fp4_scale_rows(inter, rhs_qb, padded=True), hidden
            )
        elif k32z_gate_up_bits is not None:
            # The same for the K32Z shift tables: whole u8 sublane tiles.
            geo = k32z_table_geometry(hidden, inter, k32z_gate_up_bits)
            w1s_l = next(operands).reshape(w_local, geo.rows1, geo.cols1)
            w2s_l = next(operands).reshape(w_local, geo.rows2, geo.cols2)
        else:
            w1s_l = next(operands) if form.has_scales else None
            w2s_l = next(operands) if form.has_scales else None
        gate_l = next(operands)
        hash_l = next(operands) if has_hash_ids else None
        hash_w_l = next(operands) if has_hash_weights else None
        score_bias_l = next(operands) if has_score_bias else None
        expert_slot_l = next(operands) if has_expert_slot else None
        expert_load_l = next(operands) if has_expert_load else None
        shared_l = tuple(next(operands) for _ in range(4)) if has_shared else None
        return (
            w1s_l,
            w2s_l,
            gate_l,
            (hash_l, hash_w_l),
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            shared_l,
            operands,
        )

    def quantize_local(
        x_l, rank_l, gate_l, hash_l, want_absmax=False, x_scale_l=None
    ):
        """v2's: split this shard's rows out of a replica group, quantize.
        `want_absmax` also returns the rows' bf16 absmax the quant reduced.
        When `x_scale_l` is supplied, `x_l` is already per-row float8_e4m3fn
        and `rowquant_fp8` is skipped."""
        me = rank_l[0, 0]
        if x_scale_l is not None:
            gate_l = token_layout.split(gate_l, me, fill_value=-jnp.inf)
            if hash_l is not None:
                hash_l = token_layout.split(hash_l, me)
            q_l = x_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
            return gate_l, hash_l, q_l, x_scale_l, None
        x_l = token_layout.split(x_l, me)
        gate_l = token_layout.split(gate_l, me, fill_value=-jnp.inf)
        if hash_l is not None:
            hash_l = token_layout.split(hash_l, me)
        if len(token_layout.groups[0]) > 1 and form.quantized_activations:
            # Slicing fused into rowquant changes BF16 rounding on TPU.
            # Keep this boundary only for quantized replicated inputs.
            x_l = lax.optimization_barrier(x_l)
        rows_bf16 = x_l.astype(jnp.bfloat16)
        absmax_l = None
        if want_absmax:
            q_l, row_scale_l, absmax_l = rowquant_fp8_with_absmax(rows_bf16)
        elif form.quantized_activations:
            q_l, row_scale_l = rowquant_fp8(rows_bf16)
        else:
            q_l, row_scale_l = rows_bf16, None
        q_l = q_l.reshape(t_local, hidden // HIDDEN_LANE_BLOCK, HIDDEN_LANE_BLOCK)
        return gate_l, hash_l, q_l, row_scale_l, absmax_l

    def select_local(
        gate_l, hash_l, score_bias_l, row_scale_l, expert_slot_l, rank_l, hash_w_l=None
    ):
        """v2's: top-k, router weights, and this shard's routing payload."""
        me = rank_l[0, 0]
        if row_bias:
            score_bias_l = token_layout.split(score_bias_l, me)
        if bq_tile_k is not None:
            # FP4_BQ: the default path's router precision (bq_router_scores).
            scores = bq_router_scores(gate_l, scoring_fn)
        else:
            scores = _apply_scoring_fn(gate_l, scoring_fn)
        select_rows = MAX_ROUTING_BLOCK
        while t_local % select_rows:
            select_rows //= 2
        use_routing_meta_pallas = routing_meta_pallas_applies(
            t_local=t_local,
            topk=topk,
            e_total=e_total,
            block=block,
            has_hash_weights=hash_w_l is not None,
            expert_slot_shape=(
                None if expert_slot_l is None else tuple(expert_slot_l.shape)
            ),
            mesh_ep_ranks=mesh_ep_ranks,
            ep=ep,
            wide_pairs=wide_pairs,
            has_row_scale=row_scale_l is not None,
        )
        if routing_meta_pallas_enabled():
            _log_path(t_local, "moe_routing_meta_pallas", use_routing_meta_pallas)
        slot_nowhere = None
        if hash_l is not None:
            topk_idx = hash_l.astype(jnp.int32)
            if hash_w_l is not None:
                # Per-slot nowhere: a logical id e_logical (= e_total unplaced).
                # Mapped to slot 0 until restored below, and weighed 0.
                slot_nowhere = topk_idx >= e_logical
                topk_idx = jnp.where(slot_nowhere, 0, topk_idx)
                topk_weights = jnp.where(
                    slot_nowhere, 0.0, hash_w_l.astype(jnp.float32)
                )
            else:
                topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
            if expert_slot_l is not None and not use_routing_meta_pallas:
                topk_idx = _to_slots(
                    topk_idx, expert_slot_l, me * t_local, onehot=onehot_slots
                )
        elif score_bias_l is None:
            topk_weights, topk_idx = pallas_select(
                scores, topk=topk, block_rows=select_rows
            )
        else:
            topk_weights, topk_idx = pallas_select(
                scores + score_bias_l.astype(jnp.float32),
                topk=topk,
                block_rows=select_rows,
                weight_scores=scores,
            )
        if use_routing_meta_pallas:
            row_routes = _row_routes(scores, gate_l)
            scale_bits_l = (
                None
                if row_scale_l is None
                else lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
            if not wide_pairs:
                topk_weights, packed, local_blocks, block_hist = (
                    pallas_routing_meta_packed(
                        topk_idx,
                        topk_weights,
                        row_routes,
                        expert_slot_l,
                        scale_bits_l,
                        e_total=e_total,
                        block=block,
                        layout=layout,
                        renormalize=renormalize,
                        routed_scaling_factor=routed_scaling_factor,
                    )
                )
                return topk_weights, packed, local_blocks, block_hist, row_routes, None
            topk_weights, pairs = pallas_routing_meta_slots_weights(
                topk_idx,
                topk_weights,
                row_routes,
                expert_slot_l,
                e_total=e_total,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
            )
            local_blocks = pairs.reshape(t_local * topk // block, block)
            local_ranks = build_local_ranks(
                (
                    pairs
                    if wide_n == pairs.size
                    else jnp.pad(
                        pairs, (0, wide_n - pairs.size), constant_values=e_total
                    )
                ),
                e_total=e_total,
                topk=topk,
                block=wide_block,
                **({} if wide_n == pairs.size else {"t_local": t_local}),
            )
            block_hist, counts, pairs = None, local_ranks[0], local_ranks[3]
            packed = _pack_routing_exchange(pairs, scale_bits_l, counts, layout)
            return topk_weights, packed, local_blocks, block_hist, row_routes, local_ranks
        if expert_slot_l is not None and hash_l is None:
            topk_idx = _to_slots(
                topk_idx, expert_slot_l, me * t_local, onehot=onehot_slots
            )
        topk_idx = _relabel_expert_ids_to_mesh_order(
            topk_idx, g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
        )
        if slot_nowhere is not None:
            # A pick routed nowhere stays nowhere (the relabel and the slot map
            # would make it a duplicate of a real expert).
            topk_idx = jnp.where(slot_nowhere, jnp.int32(e_total), topk_idx)
        # A row carrying no real score routes nowhere (see v2).
        row_routes = _row_routes(scores, gate_l)
        if slot_nowhere is not None:
            # So does one whose every pick is nowhere, whatever its gating: it
            # has no arrival row to read.
            row_routes = row_routes & jnp.any(~slot_nowhere, axis=-1, keepdims=True)
        if renormalize and hash_w_l is None and bq_tile_k is not None:
            # The default path's denominator (topk.biased_topk_impl).
            denom = topk_weights.sum(axis=-1, keepdims=True) + jnp.float32(1e-20)
            topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
        elif renormalize and hash_w_l is None:
            denom = jnp.maximum(topk_weights.sum(axis=-1, keepdims=True), 1e-20)
            topk_weights = topk_weights / jnp.where(row_routes, denom, 1.0)
        if routed_scaling_factor != 1.0 and hash_w_l is None:
            topk_weights = topk_weights * jnp.float32(routed_scaling_factor)
        if bq_tile_k is not None:
            # FP4_BQ: the default path's combine takes BF16 router weights
            # (fp8_moe.apply_tpu_fp8_moe); its routed scale is applied to the
            # combined output (shared_output_scale), not here.
            topk_weights = bf16_round(topk_weights)
        topk_weights = jnp.where(row_routes, topk_weights, 0.0)
        topk_idx = jnp.where(row_routes, topk_idx, jnp.int32(e_total))
        local_blocks = topk_idx.astype(jnp.int32).reshape(
            t_local * topk // block, block
        )
        pairs = local_blocks.reshape(-1)
        if wide_pairs:
            # (counts, seg_start, row map, payload words); the payload carries
            # each pair's rank with its expert, for build_pair_rows.
            local_ranks = build_local_ranks(
                (
                    pairs
                    if wide_n == pairs.size
                    else jnp.pad(
                        pairs, (0, wide_n - pairs.size), constant_values=e_total
                    )
                ),
                e_total=e_total,
                topk=topk,
                block=wide_block,
                **({} if wide_n == pairs.size else {"t_local": t_local}),
            )
            block_hist, counts, pairs = None, local_ranks[0], local_ranks[3]
        else:
            local_ranks = None
            block_hist = pair_block_hist(local_blocks, e_total)
            counts = block_hist.sum(axis=0)
        scale_bits_l = (
            None
            if row_scale_l is None
            else (
                lax.bitcast_convert_type(
                    row_scale_l[:, 0].astype(jnp.float32), jnp.int32
                )
            )
        )
        packed = _pack_routing_exchange(pairs, scale_bits_l, counts, layout)
        return topk_weights, packed, local_blocks, block_hist, row_routes, local_ranks

    def compute_local(
        q_sorted,
        seg_start,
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
        pre_tables=None,
        x_l=None,
        shared_fn=None,
        exchange_slab=None,
        trims=None,
        weight_offset_l=None,
    ):
        """Dispatch tables, SparseCore pre-push, plan, kernel and combine.

        `pre_tables`, where the exchange kernel already built them, are
        build_push_tables' outputs; `shared_fn(x_l)`, the shared expert (or
        what is left of it), computed between the pre-push and the kernel."""
        me = rank_l[0, 0]
        pairs_g, scale_bits_g, rows_by_dest = _unpack_routing_exchange(
            exchange, layout, t_local, topk, e_total
        )
        # The step's rows per physical slot, summed over every source rank:
        # identical on every shard, so the accumulator stays replicated.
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
        with jax.named_scope("moe_dispatch_tables"):
            runs = run_tables(rows_by_dest)
            shard_tables = None
            if pre_tables is not None:
                seg, dmeta, visit, counts_sc, *shard_tables = pre_tables
            elif table_kernel:
                seg, dmeta, visit, counts_sc, *shard_tables = build_push_tables(
                    rows_by_dest,
                    seg_start,
                    me,
                    ep=ep,
                    n_pre=n_pre,
                    tile_m=capacity,
                    light_prepush=light_prepush,
                    **({"ep_major": True} if tables_ep_major else {}),
                )
            elif fused_dispatch_meta:
                seg, dmeta, _, visit, counts_sc = push_dispatch_tables(
                    runs[3],
                    runs[2],
                    rows_by_dest,
                    me,
                    seg_start,
                    e_total=e_total,
                    ep=ep,
                    n_pre=n_pre,
                )
            else:
                seg, dmeta, visit_all = push_dispatch_segments(
                    runs[3],
                    runs[2],
                    rows_by_dest,
                    me,
                    seg_start,
                    e_total=e_total,
                    ep=ep,
                )
                recv_by_e = dmeta[g_local + 1 : 2 * g_local + 1]
                S = ep * g_local
                seg_n = jnp.bitwise_and(seg[:S], 65535).reshape(g_local, ep)
                seg_remote = (jnp.arange(ep)[None, :] != me).astype(jnp.int32)
                visit = lax.dynamic_slice(visit_all, (me, 0), (1, g_local)).reshape(
                    g_local
                )
                # Rows landing here at each pre-pushed visit position.
                vis_s = visit[:n_pre]
                hit_s = (
                    vis_s[:, None] == jnp.arange(g_local, dtype=jnp.int32)[None, :]
                ) & (vis_s[:, None] >= 0)
                rows_at_v = jnp.sum(jnp.where(hit_s, recv_by_e[None, :], 0), axis=1)
                # The kernel waits only the remote rows IT sends: positions >= n_pre.
                n_rem_tc = (
                    jnp.sum(seg_n[n_pre:] * seg_remote).astype(jnp.int32).reshape(1)
                )
                dmeta = jnp.concatenate(
                    [dmeta[: 2 * g_local + 1], n_rem_tc, dmeta[2 * g_local + 2 :]]
                )
                # SparseCore core c pushes the positions v with v % 2 == c.
                counts_sc = jnp.stack(
                    [
                        jnp.sum(rows_at_v[0:n_pre:2]),
                        jnp.sum(rows_at_v[1:n_pre:2]),
                        jnp.sum(seg_n[0:n_pre:2] * seg_remote),
                        jnp.sum(seg_n[1:n_pre:2] * seg_remote),
                    ]
                ).astype(jnp.int32)
        # Compute the pre-push operands before the routing plan, so XLA
        # launches the SparseCore dispatch ahead of it and the two overlap.
        # The plan reads pairs_g, so it follows the barrier either way; the
        # run tables only add a layout copy at it (`slim_prepush_barrier`).
        barriered_runs = () if slim_prepush_barrier else tuple(runs)
        # The shared expert's rows come out of the same barrier as the
        # pre-push operands, so it cannot be scheduled ahead of them.
        shared_x = (x_l,) if shared_fn is not None else ()
        (
            q_sorted,
            seg,
            counts_sc,
            dmeta,
            visit,
            pairs_g,
            scale_bits_g,
            *rest,
        ) = lax.optimization_barrier(
            (q_sorted, seg, counts_sc, dmeta, visit, pairs_g, scale_bits_g)
            + shared_x
            + barriered_runs
        )
        shared_x, barriered_runs = rest[: len(shared_x)], rest[len(shared_x) :]
        if not slim_prepush_barrier:
            runs = barriered_runs
        slab = sc_dispatch_chunk_2core(
            q_sorted,
            seg,
            counts_sc,
            ep=ep,
            g_local=g_local,
            v0=0,
            v1=n_pre,
            slab_rows=ragged_stride,
            name=f"moe_sc_prepush_2c_s{n_pre}",
            rank=me,
        )
        shared_out = ()
        if shared_fn is not None:
            with jax.named_scope("moe_shared_expert"):
                shared_out = (shared_fn(*shared_x),)
        plan_kw = dict(
            e_total=e_total,
            ep=ep,
            t_local=t_local,
            block=block,
            tile_m=capacity,
            shard_stride=ragged_stride,
        )
        gathered = None
        # The wide path's payload carries ranked words, not expert ids.
        if sharded_plan and not wide_pairs:
            gathered = GatheredPairs(
                expert_blocks=pairs_g.reshape(T * topk // block, block),
                local_blocks=local_blocks,
                block_hist=block_hist,
                rows_by_dest=rows_by_dest,
                n_tokens=T,
                topk=topk,
            )
        pair_tables = None
        routing_inputs = None
        routing = None
        pair_slab = None
        scale_rows = act_scale_slab_rows(ragged_stride)
        _pair = bool(
            not wide_pairs
            and kernel_plan_tables
            and pair_kernel
            and exchange_slab is not None
            and form.quantized_activations
            and pair_tables_apply(t_local, topk, layout[0], scale_rows)
        )
        _log_path(t_local, "wide_pair_kernel", wide_pairs)
        _log_path(t_local, "pair_kernel", _pair)
        if wide_pairs:
            # The per-pair lookups, from the payload's ranked pairs.
            assert shard_tables is not None
            pos_k, mirror_k, slab_row = build_pair_rows(
                exchange_slab,
                *shard_tables[4],
                me,
                ep=ep,
                t_local=t_local,
                topk=topk,
                e_total=e_total,
                shard_stride=ragged_stride,
                **({} if wide_n == t_local * topk else {"n_pairs": wide_n}),
            )
            pair_tables = (pos_k, mirror_k)
        elif (
            kernel_plan_tables
            and pair_kernel
            and exchange_slab is not None
            and form.quantized_activations
            and pair_tables_apply(t_local, topk, layout[0], scale_rows)
        ):
            # The per-pair lookups and the scale slab, from the payload.
            assert shard_tables is not None
            pos_k, mirror_k, pair_slab = build_pair_tables(
                exchange_slab,
                *shard_tables[4],
                me,
                ep=ep,
                t_local=t_local,
                topk=topk,
                block=block,
                e_total=e_total,
                scale_rows=scale_rows,
            )
            pair_tables = (pos_k, mirror_k)
            slab_row = None
        elif kernel_plan_tables:
            # The table kernel built the plan's small tables; only the
            # per-pair lookups are left.
            assert shard_tables is not None
            pair_tables = routing_pairs_from_tables(
                me,
                gathered,
                *shard_tables[4],
                e_total=e_total,
                ep=ep,
                t_local=t_local,
                block=block,
                shard_stride=ragged_stride,
            )
            slab_row = pair_tables[2]
        elif sharded_plan and shard_tables is None:
            # The sharded plan's consumer inputs, through the fused routing
            # metadata (routing.prepare_routing) where it admits the shape.
            assert gathered is not None
            routing_inputs = prepare_routing(
                me, gathered, tuple(runs), fuse_metadata=fuse_metadata, **plan_kw
            )
            slab_row = routing_inputs.slab_row
        else:
            if sharded_plan:
                routing = build_routing_tables_sharded(me, gathered, runs, **plan_kw)
            else:
                routing = build_routing_tables(pairs_g.reshape(T, topk), **plan_kw)
            # Both slab tables scatter onto this shard's own slab. The rows of
            # the other shards are dropped where they are computed rather than
            # built into a replicated slab and sliced away afterwards.
            slab_row = local_slab_rows(routing, me, shard_stride=ragged_stride)
        # Keep the scale-slab scatter (a SparseCore offload) behind the
        # pre-push on the SparseCore queue. The shared expert joins here, so
        # the expert kernel, which reads the slab, cannot start before it.
        # The pair kernel's finished slab takes the slab rows' place.
        slab_in = slab_row if pair_slab is None else pair_slab
        if early_scale_scatter == 2:
            # Nor behind the pre-push: the scatter may take the SparseCore
            # first; the light pre-push still lands under the shared expert.
            slab_in, scale_bits_g = lax.optimization_barrier((slab_in, scale_bits_g))
        elif early_scale_scatter:
            # The shared expert joins after the scatter instead (below), so
            # the scatter's SparseCore work can run under it.
            slab_in, scale_bits_g, slab = lax.optimization_barrier(
                (slab_in, scale_bits_g, slab)
            )
        else:
            slab_in, scale_bits_g, slab, *shared_out = lax.optimization_barrier(
                (slab_in, scale_bits_g, slab) + shared_out
            )
        # The activation row scale, scattered onto the slab row each routed
        # pair computes on (v2's scale slab; see there).
        if form.quantized_activations and pair_slab is not None:
            scale_slab = slab_in
        elif form.quantized_activations:
            slab_row = slab_in
            scale_bits = (
                _repeat_bits(cast(jax.Array, scale_bits_g), topk)
                if matmul_scale_repeat
                else jnp.repeat(cast(jax.Array, scale_bits_g), topk)
            )
            _onehot = bool(
                onehot_scale_slab and slab_row.size <= ONEHOT_SCALE_SLAB_MAX_PAIRS
            )
            _log_path(t_local, "onehot_scale_slab", _onehot)
            if _onehot:
                scale_slab = _scale_slab_onehot(slab_row, scale_bits, scale_rows)
            else:
                scale_slab = lax.bitcast_convert_type(
                    jnp.zeros((scale_rows * HIDDEN_LANE_BLOCK,), jnp.int32)
                    .at[slab_row]
                    .add(scale_bits, mode="drop"),
                    jnp.float32,
                ).reshape(scale_rows, HIDDEN_LANE_BLOCK)
        else:
            scale_slab = None
        if early_scale_scatter and shared_out and scale_slab is not None:
            scale_slab, slab, *shared_out = lax.optimization_barrier(
                (scale_slab, slab) + tuple(shared_out)
            )
        if shard_tables is not None:
            kernel_tables, expert_rows, slab_base, counts, _ = shard_tables
        elif routing_inputs is not None:
            kernel_tables = routing_inputs.kernel_tables
            expert_rows = routing_inputs.expert_rows
            slab_base = routing_inputs.slab_base
            counts = routing_inputs.counts
        else:
            assert routing is not None
            block_tables = shard_transport_tables_in_blocks(
                routing, me, e_total=e_total, ep=ep
            )
            row_tables = shard_push_tables_in_rows(routing, me, e_total=e_total, ep=ep)
            expert_rows, slab_base = shard_expert_slabs(
                routing, me, e_total=e_total, ep=ep
            )
            counts = shard_count_vector(
                routing, expert_rows, me, e_total=e_total, ep=ep
            )
            kernel_tables = (*block_tables[:3], block_tables[5], row_tables[0])
        if tables_ep_major and shard_tables is None:
            # The table kernels already stored them ep-major (no XLA copies).
            kernel_tables = _ep_major_tables(kernel_tables, g_local, ep, t_local)
        elif tables_ep_major:
            if any(t.shape != (ep, g_local) for t in kernel_tables):
                raise ValueError(
                    "ep-major transport tables: the table kernel stored "
                    f"{[tuple(t.shape) for t in kernel_tables]}, not [{ep}, {g_local}]"
                )
            _log_ep_major(t_local)
        recv_rows = align_up(t_local * topk + (ROWBLK - 1) * e_total, ROWBLK)
        w1b_k = next(bias_it).reshape(g_local, 2 * inter) if has_w1_bias else None
        w2b_k = next(bias_it).reshape(g_local, hidden) if has_w2_bias else None
        arrivals, arrival_scales = kfn(
            kernel_tables,
            expert_rows,
            slab_base,
            q_sorted,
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
            dispatch=(seg, dmeta),
            slab=slab,
            weight_offset=weight_offset_l,
        )

        # The destination's own table: one arrival row per selection slot.
        if pair_tables is not None:
            pos, mirror_pos = pair_tables[0], pair_tables[1]
        elif routing_inputs is not None:
            pos, mirror_pos = routing_inputs.pos, routing_inputs.mirror_pos
        elif sharded_plan:
            pos = cast(ShardRoutingTables, routing).pos
            mirror_pos = cast(ShardRoutingTables, routing).mirror_pos
        else:
            pos = lax.dynamic_slice(
                cast(RoutingTables, routing).arrival_row,
                (me * t_local, 0),
                (t_local, topk),
            )
            mirror_pos = lax.dynamic_slice(
                cast(RoutingTables, routing).mirror_row,
                (me * t_local, 0),
                (t_local, topk),
            )
        if has_hash_weights:
            if nowhere_no_gather:
                _log_path(t_local, "nowhere_no_gather", True)
            pos, mirror_pos = _nowhere_slots_read_a_routed_row(
                pos,
                mirror_pos,
                local_blocks.reshape(t_local, topk),
                e_total,
                no_gather=nowhere_no_gather,
            )
        # A row that routed nowhere read arrival rows nobody wrote; its weight is
        # zero, but zero times an unwritten NaN is not: such rows are zeroed.
        fold = None
        if shared_output_scale is not None:
            if shared_out[0].dtype != out_dtype:
                raise ValueError(
                    f"the shared output is {shared_out[0].dtype}, the routed "
                    f"{jnp.dtype(out_dtype).name}: the folded add takes one dtype"
                )
            # The shared expert ran on the shard's own rows, the combine's
            # only when no replica group splits them.
            if len(token_layout.groups[0]) != 1:
                raise ValueError("the folded shared add needs unsplit token rows")
            fold = (row_routes.reshape(-1), shared_out[0], shared_output_scale)
            shared_out = ()
        if (
            decode_combine
            and decode_chunked_spread()
            and decode_chunked_applies(t_local)
        ):
            _log_path(t_local, "decode_combine_chunked_spread", True)
            pos, mirror_pos = _spread_unrouted_slots(
                pos,
                mirror_pos,
                row_routes,
                arrivals.shape[0],
                arrival_scales.shape[0],
                arrival_scales.shape[1],
            )
        trim_kw = {}
        if trims is not None and trims["skip"]:
            trim_kw.update(routes=row_routes.reshape(-1), skip_unrouted=True)
        if trims is not None and trims["fold"]:
            trim_kw["fold_decode"] = True
        combined = _combine_arrivals_fs(
            arrivals,
            arrival_scales,
            pos,
            mirror_pos,
            topk_weights,
            out_dtype,
            decode=decode_combine,
            fold=fold,
            **trim_kw,
            **({"strict_bf16": True} if bq_tile_k is not None else {}),
        )
        if fold is None:
            combined = jnp.where(row_routes, combined, jnp.zeros_like(combined))
        out = token_layout.restore(combined, ax)
        outs = (out,) + (() if updated_load is None else (updated_load,))
        outs += tuple(shared_out)
        return outs if len(outs) > 1 else out

    def local_fn(x_l, rank_l, w1_l, w2_l, *scales_gating_biases):
        """One shard's half of the layer: route, dispatch, kernel, combine."""
        x_scale_l = None
        if has_x_scale:  # the last operand
            *scales_gating_biases, x_scale_l = scales_gating_biases
        weight_offset_l = None
        if has_weight_offset:
            *scales_gating_biases, weight_offset_l = scales_gating_biases
        (
            w1s_l,
            w2s_l,
            gate_l,
            (hash_l, hash_w_l),
            score_bias_l,
            expert_slot_l,
            expert_load_l,
            shared_l,
            bias_it,
        ) = unpack_operands(scales_gating_biases)
        # The shared expert quantizes x_l itself; the routed rowquant reduces
        # the same rows only when the split is the identity and x is bf16.
        reuse_absmax = bool(
            shared_absmax_reuse
            and shared_l is not None
            and form.quantized_activations
            and len(token_layout.groups[0]) == 1
            and x_l.dtype == jnp.bfloat16
            and not shared_expert_fused(x_l, *shared_l)
        )
        if shared_absmax_reuse:
            _log_shared_absmax_reuse(t_local, reuse_absmax)
        gate_l, hash_l, q_l, row_scale_l, absmax_l = quantize_local(
            x_l, rank_l, gate_l, hash_l, want_absmax=reuse_absmax, x_scale_l=x_scale_l
        )
        if hash_w_l is not None:
            hash_w_l = token_layout.split(hash_w_l, rank_l[0, 0])
        topk_weights, packed, local_blocks, block_hist, row_routes, local_ranks = (
            select_local(
                gate_l,
                hash_l,
                score_bias_l,
                row_scale_l,
                expert_slot_l,
                rank_l,
                hash_w_l=hash_w_l,
            )
        )
        pre_tables = None
        exchange_slab = None
        shared_in, shared_fn = x_l, None
        # On its unfused path the shared expert splits around the exchange.
        split_shared = (
            split_exchange
            and exchange_row_gather
            and exchange_tables
            and shared_l is not None
            and not shared_k_shards
            and not shared_expert_fused(x_l, *shared_l)
        )
        trims = None
        if decode_trims:
            trims = _decode_trims(
                t_local=t_local,
                decode_skip_rows=decode_skip_rows,
                decode_combine=decode_combine,
                has_fold=shared_output_scale is not None,
                wide_pairs=wide_pairs,
                split_shared=split_shared,
                pair_kernel_runs=pair_kernel_runs,
            )
            _log_decode_trims(t_local, trims)
        if shared_l is not None:
            assert shared_limit is not None
            w13, s13, w2, s2 = shared_l
            floor_kw = (
                {}
                if shared_scale_floor is None
                else {"scale_floor": shared_scale_floor}
            )
            # Only the first (x) quant: down quantizes the SwiGLU output.
            x_kw = {} if absmax_l is None else {"x_absmax": absmax_l}
            _log_shared_inop(
                int(x_l.shape[0]),
                "pallas" if shared_expert_fused(x_l, *shared_l) else "xla",
                bool(split_shared),
            )
            if split_shared:
                shared_fn = functools.partial(fp8_swiglu_down, w2=w2, s2=s2, **floor_kw)
            elif shared_k_shards:
                # The down projection's K shards, as the TP-sharded layer has them.
                shared_fn = functools.partial(
                    fp8_swiglu_mlp_k_shards,
                    w13=w13,
                    s13=s13,
                    w2=w2,
                    s2=s2,
                    limit=shared_limit,
                    **floor_kw,
                    **x_kw,
                )
            else:
                shared_fn = functools.partial(
                    fp8_swiglu_mlp,
                    w13=w13,
                    s13=s13,
                    w2=w2,
                    s2=s2,
                    limit=shared_limit,
                    **floor_kw,
                    **x_kw,
                )
        cumsum_kw = {}
        if trims is not None and trims["cumsum"]:
            cumsum_kw["masked_cumsum"] = True
        if exchange_row_gather:
            # The sorted rows are copied by the exchange kernel itself.
            if wide_pairs:
                # The row map: build_local_ranks' scatter form of `tok`.
                _, seg_start, tok, _ = local_ranks
            else:
                with jax.named_scope("moe_early_qsort"):
                    tok, seg_start = local_sort_tokens(
                        local_blocks.reshape(-1),
                        block_hist.sum(axis=0),
                        e_total=e_total,
                        topk=topk,
                        bf16_counts=bf16_sort_counts,
                        **cumsum_kw,
                    )
            table_kw = dict(
                ep=ep,
                width=layout[-1],
                n_rows=tok.shape[0],
                count_at=layout[1],
                e_total=e_total,
                n_pre=n_pre,
                tile_m=capacity,
                light_prepush=light_prepush,
                single_barrier=bool(single_barrier),
                scatter_rows=wide_pairs,
            )
            if tables_ep_major:
                # The table kernel stores the transport tables ep-major itself.
                table_kw["ep_major"] = True
            if split_shared:
                if trims is not None and trims["payload_rows"]:
                    table_kw["pair_rows_out"] = True
                start, done = build_exchange_rows_tables_split(**table_kw)
                handle = start(packed, rank_l[0, 0], q_l, tok)
                # The shared expert's gate_up runs while the rows are in flight.
                shared_in, handle = lax.optimization_barrier((shared_in, handle))
                with jax.named_scope("moe_shared_expert"):
                    shared_in = fp8_swiglu_gate_up(
                        shared_in, w13, s13, limit=shared_limit, **floor_kw, **x_kw
                    )
                shared_in, handle = lax.optimization_barrier((shared_in, handle))
                exchange, q_sorted, *pre_tables, exchange_slab = done(
                    handle, q_l, seg_start
                )
            elif exchange_tables:
                exchange, q_sorted, *pre_tables, exchange_slab = (
                    build_exchange_rows_tables(**table_kw)(
                        packed, rank_l[0, 0], q_l, tok, seg_start
                    )
                )
            else:
                exchange, q_sorted = build_tc_exchange_all_gather_rows(
                    ep=ep,
                    width=layout[-1],
                    n_rows=tok.shape[0],
                    single_barrier=bool(single_barrier),
                )(packed, rank_l[0, 0], q_l, tok)
            exchange = exchange.reshape(ep, layout[-1])
        else:
            # Issue the routing exchange before the local sort, so the sort
            # runs on the TensorCore while the exchange is in flight.
            my_counts = block_hist.sum(axis=0)
            packed, q_l, local_blocks, my_counts = lax.optimization_barrier(
                (packed, q_l, local_blocks, my_counts)
            )
            exchange = exchange_all_gather(packed, rank_l).reshape(ep, layout[-1])
            with jax.named_scope("moe_early_qsort"):
                q_sorted, seg_start = local_sort_activations(
                    local_blocks.reshape(-1),
                    my_counts,
                    q_l,
                    e_total=e_total,
                    topk=topk,
                    bf16_counts=bf16_sort_counts,
                    **cumsum_kw,
                )
        exchange, q_sorted, seg_start = lax.optimization_barrier(
            (exchange, q_sorted, seg_start)
        )
        out = compute_local(
            q_sorted,
            seg_start,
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
            resolved_out_dtype,
            expert_load_l,
            pre_tables,
            shared_in,
            shared_fn,
            exchange_slab,
            trims,
            weight_offset_l,
        )
        if not return_routing:
            return out
        # The routing this call ran: ids in mesh order (e_total where a row
        # routes nowhere) and the combine's weights, [t_local, topk] each.
        routing = (
            local_blocks.reshape(t_local, topk).astype(jnp.int32),
            topk_weights.astype(jnp.float32),
        )
        return (out if isinstance(out, tuple) else (out,)) + routing

    bias_args = tuple(b for b in (w1_bias, w2_bias) if b is not None)
    scale_args = (w1_scale, w2_scale) if form.has_scales else ()
    # `rank` rides the mesh axis so each shard reads its own index out of it;
    # see v2 for why a torch_tpu caller must pass it as a real operand.
    if rank is None:
        rank = jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1)
    score_bias_args = (score_bias,) if has_score_bias else ()
    hash_args = ((hash_topk_ids,) if has_hash_ids else ()) + (
        (hash_topk_weights,) if has_hash_weights else ()
    )
    # Replicated like the score bias: indexed by global expert / slot id.
    expert_slot_args = (expert_slot,) if has_expert_slot else ()
    expert_load_args = (expert_load,) if has_expert_load else ()
    # Replicated: every shard holds the whole shared expert.
    shared_args = () if shared_expert is None else tuple(shared_expert)
    # Replicated, last before optional x_scale (local_fn pops them off the end).
    weight_offset_args = (weight_offset,) if has_weight_offset else ()
    x_scale_args = (x_scale,) if has_x_scale else ()
    in_specs = (
        (P(ax),) * (5 + len(scale_args) + len(hash_args))
        # A per-token score bias rides with the gating rows.
        + (P(ax) if row_bias else P(),) * len(score_bias_args)
        + (P(),) * (len(expert_slot_args) + len(expert_load_args) + len(shared_args))
        + (P(ax),) * len(bias_args)
        + (P(),) * len(weight_offset_args)
        + (P(ax),) * len(x_scale_args)
    )
    args = (
        (x, rank, w1, w2)
        + scale_args
        + (gating,)
        + hash_args
        + score_bias_args
        + expert_slot_args
        + expert_load_args
        + shared_args
        + bias_args
        + weight_offset_args
        + x_scale_args
    )
    NS = jax.sharding.NamedSharding
    args = tuple(jax.device_put(a, NS(mesh, sp)) for a, sp in zip(args, in_specs))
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
        has_hash_ids and cast(jax.Array, hash_topk_ids).dtype,
        has_hash_weights and cast(jax.Array, hash_topk_weights).dtype,
        has_expert_slot and tuple(cast(jax.Array, expert_slot).shape),
        has_expert_load,
        float(routed_scaling_factor),
        logical_intermediate_size,
        n_pre,
        tc_exchange,
        height_rungs_override,
        tail_barrier,
        bool(onehot_slots),
        hbm_staging,
        dispatch_ahead,
        bool(matmul_scale_repeat),
        exchange_row_gather,
        bool(bf16_sort_counts),
        bool(slim_prepush_barrier),
        bool(fused_dispatch_meta),
        bool(table_kernel),
        bool(exchange_tables),
        bool(kernel_plan_tables),
        has_shared and tuple((a.shape, a.dtype) for a in shared_args),
        float(shared_limit) if has_shared and shared_limit is not None else False,
        int(light_prepush),
        bool(single_barrier),
        int(early_scale_scatter),
        bool(split_exchange),
        bool(onehot_scale_slab),
        bool(pair_kernel),
        bool(wide_pair_kernel),
        bool(decode_combine),
        bool(fuse_metadata),
    )
    # Options added after the key above: appended only when on, so every
    # default build keeps its key.
    if decode_trims:
        key += (("decode_trims", decode_skip_rows),)
    if k32z_gate_up_bits is not None:
        key += (
            (
                "k32z",
                k32z_gate_up_bits,
                k32z_ffn_roll,
                k32z_roll_from,
                mirror_unit,
                k32z_rungs,
            ),
        )
    if decode_combine and decode_chunked_combine():
        key += (("decode_chunked", decode_chunked_min_rows()),)
        if decode_chunked_spread():
            key += (("decode_chunked_spread", True),)
    if shared_output_scale is not None:
        key += (("shared_output_scale", float(shared_output_scale)),)
    if shared_absmax_reuse:
        key += (("shared_absmax_reuse", True),)
    if w1_trim:
        key += (("w1_trim", True),)
    if tables_ep_major:
        key += (("tables_ep_major", True),)
    if wide_n != t_local * topk:
        key += (("wide_pad", wide_n),)
    if has_weight_offset:
        key += (("weight_offset", e_weights),)
    if has_x_scale:
        key += (("x_scale", jnp.dtype(resolved_out_dtype)),)
    if nowhere_no_gather:
        key += (("nowhere_no_gather", True),)
    # The large schedule changes the kernel's arguments (early ship, deferred
    # push, run semaphores), so a cached closure must not cross it.
    large = large_schedule_options(t_local, large_schedule_min_rows, ep)
    if large:
        key += (("large_schedule", tuple(sorted(large.items()))),)
    if pair_tables_v2_on():
        key += (("pair_tables_v2", True),)
    if bq_tile_k is not None:
        key += (("bq_tile_k", bq_tile_k),)
    if shared_k_shards:
        key += (("shared_k_shards", shared_k_shards),)
    if return_routing:
        if len(token_layout.groups[0]) != 1:
            raise ValueError("return_routing needs unsplit token rows")
        key += (("return_routing", True),)
    returns_shared = has_shared and shared_output_scale is None
    out_specs = (
        (P(ax),)
        + ((P(),) if has_expert_load else ())
        + ((P(ax),) * returns_shared)
        + ((P(ax), P(ax)) if return_routing else ())
    )
    out_specs = out_specs if len(out_specs) > 1 else out_specs[0]
    sm = _LAYER_SM_CACHE.get(key)
    if sm is None:
        with _LAYER_SM_CACHE_LOCK:
            sm = _LAYER_SM_CACHE.get(key)
            if sm is None:
                body = local_fn
                if len(mesh.axis_names) > 1:

                    def body(*a):
                        with mesh_id_axis(ax):
                            return local_fn(*a)

                sm = jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                )
                _LAYER_SM_CACHE[key] = sm
    return sm(*args)
