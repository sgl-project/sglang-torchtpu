"""Aggregate-conserving per-rank host RAM budgeting for asymmetric TPU HiCache.

Upstream's explicit-size HiCache preflight divides ``available_host_memory_bytes()
- HICACHE_HOST_MEMORY_RESERVE_BYTES`` equally across ``ranks_per_host()``. On
single-host TPU topologies with asymmetric per-rank KV layouts -- notably PP8
prefill and opaque PP-peer TP8 decode where rank 7 owns a BF16 ``DRAFT_SWA``
sidecar (30 KiB/tok vs 10--12 KiB/tok on ranks 0--6) -- equal splitting rejects
rank 7 even when the 8-rank aggregate fits comfortably inside the host cgroup.

This module redistributes a host-local process group's aggregate share across
its member ranks in proportion to each rank's planned HiCache byte footprint
while preserving two invariants:

1. **Strict per-group aggregate conservation**: using the minimum sampled
   per-rank headroom across the host-local group ``G`` (``|G| <= ranks_per_host()``),
   ``sum_{r in G} rank_budget_r <= min_{r in G}(plain_r) * |G|`` holds across
   every branch (weighted, homogeneous, zero/overflow fallback, negative
   headroom), keeping every disjoint group strictly within its own
   ``|G| / ranks_per_host()`` host headroom share.
2. **Homogeneous bit-exactness**: when every rank in ``G`` has the same planned
   byte weight and identical sampled headroom (or when single-host distributed
   preconditions are not met), each rank keeps its equal share unchanged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _split_hybrid_swa_hicache_size,
)
from sglang.srt.mem_cache.pool_host.base import (
    host_memory_budget_plain_hugetlb,
    host_memory_budget_scope,
    ranks_per_host,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan
from sglang_tpu.tpu_dma_hicache import is_tpu_dma_hicache_backend, page_major_tensors
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool

logger = logging.getLogger(__name__)

# Sentinels strictly inside signed int64 for CPU Gloo all_reduce collectives.
_INT64_MAX = (1 << 63) - 1
_MAX_TOKEN_SENTINEL = (1 << 62) - 1

# Layout mode tags exchanged in estimate_pp_hicache_weight_bytes().
_LAYOUT_INVALID = 0
_LAYOUT_NON_SPLIT = 1  # Dense MHA or TpuUnifiedSWAKVPool (uniform token capacity)
_LAYOUT_SPLIT_SWA = 2  # Split SWAKVPool (independent full + SWA token capacities)


@dataclasses.dataclass(frozen=True)
class _BudgetWeightHint:
    local_weight: int
    group: Any


# Baseline equal-share (plain_per_rank, pool_per_rank) sampled once on entry to
# TpuSRTPlatform.get_hicache_explicit_size_context() before any pool allocates.
# Only populated when no outer weight hint was already applied, and consumed on
# first re-partition so a snapshot can never be double-spent across nested calls.
_explicit_budget_snapshot: ContextVar[tuple[int, int] | None] = ContextVar(
    "tpu_hicache_explicit_budget_snapshot", default=None
)
# Optional pre-computed (local_weight, group) registered by a caller (e.g. PP
# prefill build_kv_cache) before auto_size_hicache enters the explicit-size
# context, so every pool built inside that context (full, swa, draft sidecars)
# shares the weighted budget.
_explicit_budget_weight_hint: ContextVar[_BudgetWeightHint | None] = ContextVar(
    "tpu_hicache_explicit_budget_weight_hint", default=None
)


def _is_host_local_group(group: Any) -> tuple[bool, int]:
    """Return ``(is_local, group_size)`` when ``group`` is strictly single-host.

    Only single-node topologies (``nnodes == 1``) guarantee that all members of
    ``group`` share the same physical host cgroup. Requiring
    ``1 < group_size <= ranks_per_host()`` also keeps sub-host groups (such as
    DP replicas on one host) strictly within their own disjoint share.
    """
    if group is None or not (dist.is_available() and dist.is_initialized()):
        return False, 1
    try:
        group_size = dist.get_world_size(group)
    except (RuntimeError, ValueError):
        return False, 1
    if group_size <= 1:
        return False, group_size
    try:
        nnodes = get_parallel().nnodes
    except (RuntimeError, ValueError):
        return False, group_size
    if nnodes != 1:
        return False, group_size
    local_ranks = ranks_per_host()
    if group_size > local_ranks:
        return False, group_size
    return True, group_size


def redistribute_host_memory_budget(
    plain_per_rank: int,
    pool_per_rank: int,
    local_weight: int,
    *,
    group: Any,
) -> tuple[int, int]:
    """Redistribute a host-local group's aggregate HiCache budget by rank weight.

    Args:
        plain_per_rank: Equal-share plain RAM bytes for this rank
            (``(available_host_memory_bytes - 10 GiB) // ranks_per_host``).
        pool_per_rank: Equal-share hugetlb pool bytes for this rank.
        local_weight: Planned HiCache host allocation bytes (or uniform-unit
            bytes-per-token) for this rank. Must satisfy
            ``0 < local_weight <= INT64_MAX // group_size`` on every rank in
            ``group`` to enable weighting; out-of-range values on any rank
            cause all ranks to fall back uniformly to ``(min_plain, min_pool)``
            without diverging before the collectives or overflowing int64 SUM.
        group: Host-local CPU ``torch.distributed.ProcessGroup``.

    Returns:
        ``(rank_plain, rank_pool)`` in bytes. Strictly satisfies
        ``sum_{r in G} rank_plain_r <= min_{r in G}(plain_per_rank_r) * |G|``
        and ``sum_{r in G} rank_pool_r <= min_{r in G}(pool_per_rank_r) * |G|``
        on every branch (weighted, homogeneous, fallback, negative headroom).
    """
    is_local, group_size = _is_host_local_group(group)
    if not is_local:
        return plain_per_rank, pool_per_rank

    # Keep every guard before the collectives strictly rank-uniform so no rank
    # can diverge and hang. Bounding each rank's summand by
    # INT64_MAX // group_size makes signed int64 SUM overflow impossible.
    max_safe_weight = _INT64_MAX // group_size
    raw_weight = int(local_weight)
    local_valid = 1 if 0 < raw_weight <= max_safe_weight else 0
    safe_weight = raw_weight if local_valid else 0
    safe_plain = max(
        -_MAX_TOKEN_SENTINEL, min(int(plain_per_rank), _MAX_TOKEN_SENTINEL)
    )
    safe_pool = max(-_MAX_TOKEN_SENTINEL, min(int(pool_per_rank), _MAX_TOKEN_SENTINEL))

    mins = torch.tensor(
        [safe_plain, safe_pool, safe_weight, local_valid],
        dtype=torch.int64,
        device="cpu",
    )
    dist.all_reduce(mins, op=dist.ReduceOp.MIN, group=group)
    weight_sum = torch.tensor([safe_weight], dtype=torch.int64, device="cpu")
    dist.all_reduce(weight_sum, op=dist.ReduceOp.SUM, group=group)

    min_plain = int(mins[0].item())
    min_pool = int(mins[1].item())
    min_weight = int(mins[2].item())
    all_valid = int(mins[3].item())
    sum_weight = int(weight_sum[0].item())

    # Invalid weight on any rank, or homogeneous ranks (every rank equals
    # min_weight iff min_weight * group_size == sum_weight): return the common
    # group minimum so strict conservation holds even if local cgroup samples
    # drifted across ranks, while identical snapshots remain bit-exact.
    if (
        all_valid == 0
        or min_weight <= 0
        or sum_weight <= 0
        or min_weight * group_size == sum_weight
    ):
        return min_plain, min_pool

    # Integer floor division over Python bigints guarantees:
    #   sum_r ((group_budget * w_r) // sum_w) <= group_budget
    # and when sum_w <= group_budget, every rank satisfies rank_budget_r >= w_r.
    group_plain = min_plain * group_size
    group_pool = min_pool * group_size
    rank_plain = (
        (group_plain * safe_weight) // sum_weight if min_plain > 0 else min_plain
    )
    rank_pool = (group_pool * safe_weight) // sum_weight if min_pool > 0 else min_pool
    logger.info(
        "HiCache explicit-size preflight weighted share: %.1f GiB -> %.1f GiB "
        "(rank weight %.2f GB / group %.2f GB across %d local ranks, "
        "group budget %.1f GiB).",
        plain_per_rank / 1024**3,
        rank_plain / 1024**3,
        safe_weight / 1e9,
        sum_weight / 1e9,
        group_size,
        group_plain / 1024**3,
    )
    return rank_plain, rank_pool


@contextlib.contextmanager
def explicit_hicache_budget_context() -> Iterator[None]:
    """Host-memory preflight scope for explicit-size TPU DMA HiCache builds.

    Snapshots ``host_memory_budget_plain_hugetlb()`` once, optionally
    redistributes it across the host-local group using a pre-registered weight
    hint (for PP prefill builds whose draft sidecars allocate after
    ``create_tree_cache``), and exposes the baseline snapshot (only when no
    hint was applied) so an inner stack builder (such as opaque PP-peer decode)
    can re-partition the same snapshot once peer shapes are resolved.
    """
    baseline = host_memory_budget_plain_hugetlb()
    hint = _explicit_budget_weight_hint.get()
    hint_token = _explicit_budget_weight_hint.set(None)
    # Only expose the un-weighted baseline for inner re-partitioning when no
    # outer hint is already redistributing this scope.
    snap_token = _explicit_budget_snapshot.set(baseline if hint is None else None)
    try:
        if hint is not None:
            budget = redistribute_host_memory_budget(
                baseline[0], baseline[1], hint.local_weight, group=hint.group
            )
        else:
            budget = baseline
        with host_memory_budget_scope(budget):
            yield
    finally:
        _explicit_budget_snapshot.reset(snap_token)
        _explicit_budget_weight_hint.reset(hint_token)


@contextlib.contextmanager
def redistributed_explicit_budget_scope(
    *, local_weight: int, group: Any
) -> Iterator[None]:
    """Re-partition the active explicit-size snapshot for an asymmetric stack.

    No-op when called outside ``explicit_hicache_budget_context()`` so
    standalone tests that build host pools directly keep upstream behavior.
    Consumes the snapshot while active so nested callers cannot double-spend
    the same baseline budget.
    """
    baseline = _explicit_budget_snapshot.get()
    if baseline is None:
        yield
        return
    # Clear the snapshot immediately so a second inner call cannot re-spend
    # the uncharged baseline; restore on exit only to None (single-use).
    _explicit_budget_snapshot.set(None)
    budget = redistribute_host_memory_budget(
        baseline[0], baseline[1], local_weight, group=group
    )
    with host_memory_budget_scope(budget):
        yield


def _pool_bytes_per_token(pool: Any, page_size: int) -> int | None:
    """Host bytes per token from a device pool's real padded page tensors.

    Returns ``0`` when the pool is legitimately absent (``None`` or
    ``layer_num == 0``), and ``None`` when a present pool (``layer_num > 0``)
    cannot be inspected so callers propagate invalidity instead of silently
    under-weighting that rank.
    """
    if pool is None or getattr(pool, "layer_num", 0) <= 0:
        return 0
    if page_size <= 0:
        return None
    try:
        tensors = page_major_tensors(pool)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    if not tensors:
        return None
    page_bytes = sum(int(np.prod(t.shape[1:])) * t.element_size() for t in tensors)
    bpt = page_bytes // page_size
    return bpt if bpt > 0 else None


def _draft_bytes_per_token(
    hicache_draft_plan: HiCacheDraftPlan | None,
    mtp_draft_device_pools: tuple[Any, ...],
    page_size: int,
) -> tuple[int, int, int, int] | None:
    """Return ``(mtp_full_bpt, mtp_swa_bpt, sidecar_full_bpt, sidecar_swa_bpt)``.

    Returns ``None`` if any present draft sub-pool fails geometry inspection,
    so the caller triggers coordinated fallback across all ranks instead of
    computing an incomplete weight.
    """
    mtp_full_bpt = 0
    mtp_swa_bpt = 0
    sidecar_full_bpt = 0
    sidecar_swa_bpt = 0

    for pool in mtp_draft_device_pools or ():
        full_sub = getattr(pool, "full_kv_pool", None)
        if full_sub is not None and getattr(full_sub, "layer_num", 0) > 0:
            bpt = _pool_bytes_per_token(full_sub, page_size)
            if bpt is None:
                return None
            mtp_full_bpt += bpt
        swa_sub = getattr(pool, "swa_kv_pool", None)
        if swa_sub is not None and getattr(swa_sub, "layer_num", 0) > 0:
            bpt = _pool_bytes_per_token(swa_sub, page_size)
            if bpt is None:
                return None
            if getattr(pool, "swa_uses_full_indices", False):
                sidecar_full_bpt += bpt
            else:
                mtp_swa_bpt += bpt

    if (
        hicache_draft_plan is not None
        and hicache_draft_plan.mode == HiCacheDraftMode.SIDECAR
    ):
        for pool in getattr(hicache_draft_plan, "device_pools", ()) or ():
            if isinstance(pool, SWAKVPool):
                full_sub = getattr(pool, "full_kv_pool", None)
                if full_sub is not None and getattr(full_sub, "layer_num", 0) > 0:
                    bpt = _pool_bytes_per_token(full_sub, page_size)
                    if bpt is None:
                        return None
                    sidecar_full_bpt += bpt
                swa_sub = getattr(pool, "swa_kv_pool", None)
                if swa_sub is not None and getattr(swa_sub, "layer_num", 0) > 0:
                    bpt = _pool_bytes_per_token(swa_sub, page_size)
                    if bpt is None:
                        return None
                    sidecar_swa_bpt += bpt
            elif getattr(pool, "follows_target_swa_ids", False):
                if getattr(pool, "layer_num", 0) > 0:
                    bpt = _pool_bytes_per_token(pool, page_size)
                    if bpt is None:
                        return None
                    sidecar_swa_bpt += bpt
            elif getattr(pool, "layer_num", 0) > 0:
                bpt = _pool_bytes_per_token(pool, page_size)
                if bpt is None:
                    return None
                sidecar_full_bpt += bpt

    return mtp_full_bpt, mtp_swa_bpt, sidecar_full_bpt, sidecar_swa_bpt


def estimate_pp_hicache_weight_bytes(
    *,
    token_to_kv_pool: Any = None,
    page_size: int,
    hicache_draft_plan: HiCacheDraftPlan | None,
    mtp_draft_device_pools: tuple[Any, ...] | None = None,
    pp_group: Any,
    tp_worker: Any = None,
) -> int:
    """Estimate this PP stage's planned explicit-size HiCache host bytes.

    Executes exactly one unconditional fixed-shape CPU ``all_reduce(MIN)``
    across ``pp_group`` regardless of local pool layout or inspection failures,
    so heterogeneous or failing stages can never cause a collective shape
    mismatch or hang. If any stage fails inspection or stages disagree on
    layout mode, every rank returns ``0`` and falls back together.

    Args:
        token_to_kv_pool: Optional stage-local device KV pool. When omitted and
            ``tp_worker`` is provided, acquired inside the protected inspection
            block so rank-local attribute errors cannot skip the collective.
        page_size: Physical KV page size in tokens.
        hicache_draft_plan: Speculative draft HiCache plan for this stage
            (empty on non-last stages that do not own draft KV).
        mtp_draft_device_pools: Optional stage-local MTP draft device pools
            (acquired from ``tp_worker.model_runner`` inside the protected
            block when omitted).
        pp_group: Host-local PP CPU process group.
        tp_worker: Optional stage-local TP worker owning ``model_runner``.

    Returns:
        Positive rank weight in exact planned host bytes matching
        ``TpuDMAHostKVPool._init_pages`` page rounding, or ``0`` when
        inspection fails or layouts disagree across stages.
    """
    memory = get_memory()
    local_mode = _LAYOUT_INVALID
    local_full = _MAX_TOKEN_SENTINEL
    local_swa = _MAX_TOKEN_SENTINEL
    ratio_full = 0
    ratio_swa = 0
    ratio_base = 0
    full_bpt = 0
    swa_bpt = 0
    base_bpt = 0
    mtp_full_bpt = 0
    mtp_swa_bpt = 0
    sidecar_full_bpt = 0
    sidecar_swa_bpt = 0

    try:
        if tp_worker is not None and (
            token_to_kv_pool is None or mtp_draft_device_pools is None
        ):
            model_runner = getattr(tp_worker, "model_runner", None)
            if token_to_kv_pool is None:
                token_to_kv_pool = getattr(model_runner, "token_to_kv_pool", None)
            if mtp_draft_device_pools is None:
                mtp_draft_device_pools = tuple(
                    getattr(model_runner, "mtp_draft_device_pools", ()) or ()
                )
        mtp_pools = tuple(mtp_draft_device_pools or ())
        draft_bpts = _draft_bytes_per_token(hicache_draft_plan, mtp_pools, page_size)
        if draft_bpts is not None:
            mtp_full_bpt, mtp_swa_bpt, sidecar_full_bpt, sidecar_swa_bpt = draft_bpts
            if isinstance(token_to_kv_pool, SWAKVPool) and not isinstance(
                token_to_kv_pool, TpuUnifiedSWAKVPool
            ):
                full_pool = token_to_kv_pool.full_kv_pool
                swa_pool = token_to_kv_pool.swa_kv_pool
                inspected_full = _pool_bytes_per_token(full_pool, page_size)
                inspected_swa = _pool_bytes_per_token(swa_pool, page_size)
                if (
                    inspected_full is not None
                    and inspected_swa is not None
                    and (inspected_full > 0 or inspected_swa > 0)
                ):
                    full_bpt = inspected_full
                    swa_bpt = inspected_swa
                    # Pre-compute ratio-derived capacities only for present,
                    # positive-BPT pools before the collective so no pool
                    # attribute is dereferenced after synchronization.
                    if full_bpt > 0:
                        ratio_full = round(full_pool.size * memory.hicache_ratio)
                    if swa_bpt > 0:
                        ratio_swa = round(swa_pool.size * memory.hicache_ratio)
                    if memory.hicache_size > 0:
                        if full_bpt > 0 and swa_bpt > 0:
                            full_gb, swa_gb = _split_hybrid_swa_hicache_size(
                                memory.hicache_size,
                                full_kv_pool=full_pool,
                                swa_kv_pool=swa_pool,
                                swa_fraction=memory.hicache_swa_fraction,
                            )
                        elif full_bpt > 0:
                            full_gb, swa_gb = float(memory.hicache_size), 0.0
                        else:
                            full_gb, swa_gb = 0.0, float(memory.hicache_size)
                        if full_bpt > 0 and full_gb > 0:
                            local_full = min(
                                int(full_gb * 1e9 // full_bpt), _MAX_TOKEN_SENTINEL
                            )
                        if swa_bpt > 0 and swa_gb > 0:
                            local_swa = min(
                                int(swa_gb * 1e9 // swa_bpt), _MAX_TOKEN_SENTINEL
                            )
                    local_mode = _LAYOUT_SPLIT_SWA
            else:
                inspected_base = _pool_bytes_per_token(token_to_kv_pool, page_size)
                if inspected_base is not None and inspected_base > 0:
                    base_bpt = inspected_base
                    ratio_base = round(token_to_kv_pool.size * memory.hicache_ratio)
                    if memory.hicache_size > 0:
                        local_full = min(
                            int(memory.hicache_size * 1e9 // base_bpt),
                            _MAX_TOKEN_SENTINEL,
                        )
                    local_mode = _LAYOUT_NON_SPLIT
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "HiCache PP weight inspection failed on local stage; advertising "
            "invalid layout for coordinated fallback: %s",
            exc,
        )
        local_mode = _LAYOUT_INVALID

    # Single unconditional CPU collective across all PP ranks: encodes both
    # min(mode) and max(mode) (via -mode) plus MIN-synced fixed-GB token counts.
    sync_vec = torch.tensor(
        [-local_mode, local_mode, local_full, local_swa],
        dtype=torch.int64,
        device="cpu",
    )
    dist.all_reduce(sync_vec, op=dist.ReduceOp.MIN, group=pp_group)
    max_mode = -int(sync_vec[0].item())
    min_mode = int(sync_vec[1].item())
    synced_full = int(sync_vec[2].item())
    synced_swa = int(sync_vec[3].item())

    # Require every stage to succeed and agree on the same layout mode.
    if min_mode <= _LAYOUT_INVALID or min_mode != max_mode:
        return 0

    if min_mode == _LAYOUT_SPLIT_SWA:
        if memory.hicache_size > 0:
            full_target = (
                synced_full if synced_full != _MAX_TOKEN_SENTINEL else ratio_full
            )
            swa_target = synced_swa if synced_swa != _MAX_TOKEN_SENTINEL else ratio_swa
        else:
            full_target = ratio_full
            swa_target = ratio_swa

        # Match TpuDMAHostKVPool._init_pages page rounding (+1 padding page).
        full_tokens = (full_target // page_size + 1) * page_size if full_bpt > 0 else 0
        swa_tokens = (swa_target // page_size + 1) * page_size if swa_bpt > 0 else 0
        sidecar_full_tokens = (
            (full_tokens // page_size + 1) * page_size
            if full_tokens > 0 and sidecar_full_bpt > 0
            else 0
        )
        sidecar_swa_tokens = (
            (swa_tokens // page_size + 1) * page_size
            if swa_tokens > 0 and sidecar_swa_bpt > 0
            else 0
        )
        return (
            full_tokens * (full_bpt + mtp_full_bpt)
            + swa_tokens * (swa_bpt + mtp_swa_bpt)
            + sidecar_full_tokens * sidecar_full_bpt
            + sidecar_swa_tokens * sidecar_swa_bpt
        )

    # _LAYOUT_NON_SPLIT (dense MHA or unified SWA): compute exact page-rounded
    # host bytes so unequal rank-local ratio capacities are weighted faithfully.
    base_target = (
        synced_full
        if memory.hicache_size > 0 and synced_full != _MAX_TOKEN_SENTINEL
        else ratio_base
    )
    base_tokens = (base_target // page_size + 1) * page_size
    sidecar_bpt = sidecar_full_bpt + sidecar_swa_bpt
    sidecar_tokens = (
        (base_tokens // page_size + 1) * page_size if sidecar_bpt > 0 else 0
    )
    return (
        base_tokens * (base_bpt + mtp_full_bpt + mtp_swa_bpt)
        + sidecar_tokens * sidecar_bpt
    )


@contextlib.contextmanager
def pp_hicache_budget_weight_context(
    *,
    enable_hierarchical_cache: bool,
    tp_worker: Any,
    page_size: int,
    hicache_draft_plan: HiCacheDraftPlan | None,
) -> Iterator[None]:
    """Attach this PP stage's HiCache byte weight for explicit-size preflight.

    Must wrap the caller's entry into ``explicit_hicache_budget_context()``
    (i.e. outer context sets the weight hint before ``auto_size_hicache``
    opens ``platform.get_hicache_explicit_size_context()``). No-op unless
    single-host PP > 1 with explicit-size TPU DMA HiCache is active
    (rank-uniform config guards ensure all PP stages enter or skip together).
    """
    if not enable_hierarchical_cache:
        yield
        return
    try:
        memory = get_memory()
        parallel = get_parallel()
    except (RuntimeError, ValueError):
        yield
        return
    if (
        not is_tpu_dma_hicache_backend(memory.hicache_io_backend)
        or memory.hicache_host_memory_fraction is not None
        or getattr(parallel, "dcp_enabled", False)
    ):
        yield
        return
    try:
        pp_group = parallel.pp_group.cpu_group
    except (AttributeError, RuntimeError, ValueError):
        yield
        return
    is_local, _ = _is_host_local_group(pp_group)
    if not is_local:
        yield
        return

    local_weight = estimate_pp_hicache_weight_bytes(
        tp_worker=tp_worker,
        page_size=page_size,
        hicache_draft_plan=hicache_draft_plan,
        pp_group=pp_group,
    )
    token = _explicit_budget_weight_hint.set(
        _BudgetWeightHint(local_weight=local_weight, group=pp_group)
    )
    try:
        yield
    finally:
        _explicit_budget_weight_hint.reset(token)
