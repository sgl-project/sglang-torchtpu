from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.pool_host.base import (
    host_budget_share_scope,
    host_memory_budget_from_plain_hugetlb,
    host_memory_budget_plain_hugetlb,
    host_memory_budget_scope,
    ranks_per_host,
)
from sglang.srt.mem_cache.pool_host.common import (
    get_allocator_class_from_storage,
    get_allocator_type,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_context, get_memory, get_parallel

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan

logger = logging.getLogger(__name__)

# Page rounding, allocator metadata and staging buffers are outside the device
# byte counts the ratio is derived from.
_ALLOCATION_SLACK_FRACTION = 0.05

# Leaf pools; a pool wrapping sub-pool views is sized by its views.
_SIZEABLE_POOLS: tuple[type, ...] = (
    MHATokenToKVPool,
    MLATokenToKVPool,
    MiniMaxSparseKVPool,
)


def register_sizeable_pool(pool_cls: type) -> None:
    """Register a device KV pool class so downstream backends can opt into
    HiCache auto-sizing without editing the built-in tuple."""
    global _SIZEABLE_POOLS
    if pool_cls not in _SIZEABLE_POOLS:
        _SIZEABLE_POOLS = (*_SIZEABLE_POOLS, pool_cls)


def _sub_pool_views(pool) -> list:
    """The token KV views a pool wraps; empty for a pool that is its own view."""
    router = pool.layer_router
    views = [router.view(sub_pool.name) for sub_pool in router.sub_pools()]
    return [] if len(views) == 1 and views[0] is pool else views


def _pool_bytes(pool) -> int:
    views = _sub_pool_views(pool)
    if views:
        return sum(_pool_bytes(view) for view in views)
    return _leaf_bytes(pool)


def _leaf_bytes(pool) -> int:
    sizes = getattr(pool, "host_capacity_bytes", None)
    if sizes is None:
        sizes = pool.get_kv_size_bytes()
    return sum(sizes) if isinstance(sizes, tuple) else sizes


def _follows_window(draft) -> bool:
    """Whether a sidecar draft follows the target's sliding-window slots."""
    return draft.layer_router.sub_pool(
        IdSpaceKind.SLIDING_WINDOW
    ) is not None or isinstance(draft, DeepSeekV4TokenToKVPool)


def _window_view(target):
    """The target's sliding-window view; None for a target without one."""
    if target.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        return target.layer_router.view(IdSpaceKind.SLIDING_WINDOW)
    return getattr(target, "swa_kv_pool", None)


def _draft_bytes(target, draft) -> int:
    if _follows_window(draft):
        # Match sidecar construction: only SWA drafts follow target SWA slots.
        target = _window_view(target)
        draft = draft.swa_kv_pool
    # A sidecar has one host slot per target slot, however few slots the draft has.
    return _pool_bytes(draft) * target.size // draft.size


def _estimate_hicache_bytes(
    params: CacheInitParams, draft_plan: HiCacheDraftPlan | None
) -> int:
    """Device bytes whose host mirrors scale with the HiCache ratio."""
    # Every token KV view the pool routes to, and the recurrent state beside it.
    pool = params.token_to_kv_pool_allocator.get_kvcache()
    if not (isinstance(pool, _SIZEABLE_POOLS) or _sub_pool_views(pool)):
        raise ValueError(
            f"HiCache auto-sizing does not support {type(pool).__name__}; "
            "set --hicache-ratio or --hicache-size explicitly."
        )
    total = _pool_bytes(pool)
    if params.req_to_token_pool.holds_state_slots:
        total += _leaf_bytes(params.token_to_kv_pool_allocator.state.pool)
    drafts = params.mtp_draft_device_pools
    if draft_plan is not None and draft_plan.mode == "sidecar":
        drafts = draft_plan.device_pools
    return total + sum(_draft_bytes(pool, draft) for draft in drafts)


def _fixed_size_slot_ratio(pool, size: float, *, window: bool) -> float:
    """Host slots per device slot of a target view when --hicache-size is
    ``size`` bytes: --hicache-swa-fraction of it goes to the window view when
    set, and the rest is split by device bytes."""
    total = _pool_bytes(pool)
    fraction = get_memory().hicache_swa_fraction
    window_view = _window_view(pool)
    if fraction is None or window_view is None:
        return size / total
    window_bytes = _pool_bytes(window_view)
    if window:
        return size * fraction / window_bytes
    return size * (1 - fraction) / (total - window_bytes)


def _fixed_size_need(
    params: CacheInitParams, draft_plan: HiCacheDraftPlan | None
) -> int:
    """Host bytes this rank's pools take under --hicache-size, padding pages aside.

    The size covers the target pools. A sidecar draft sits beside it with one
    host slot per host slot of the target view it follows, so it grows by the
    host slots that view gets for each of its device slots. A stage whose slots
    another stage caps (sync_fixed_hicache_size) takes less than this.
    """
    size = get_memory().hicache_size * 1e9
    need = size
    if draft_plan is not None and draft_plan.mode == "sidecar":
        pool = params.token_to_kv_pool_allocator.get_kvcache()
        for draft in draft_plan.device_pools:
            need += _draft_bytes(pool, draft) * _fixed_size_slot_ratio(
                pool, size, window=_follows_window(draft)
            )
    return int(need)


def _host_need(need: int) -> int:
    """The need of every rank on this rank's host, this rank included."""
    parallel = get_parallel()
    needs = torch.zeros(parallel.nnodes, dtype=torch.int64)
    needs[parallel.node_rank] = need
    torch.distributed.all_reduce(
        needs,
        op=torch.distributed.ReduceOp.SUM,
        group=parallel.world_group.cpu_group,
    )
    return int(needs[parallel.node_rank])


@contextmanager
def _fixed_size_shares(params: CacheInitParams, draft_plan: HiCacheDraftPlan | None):
    """Split the host budget among pipeline stages by need for --hicache-size.

    Every stage gets the same size for its target pools, but only a stage with
    a sidecar draft builds one beside them. An equal split of the host budget
    would cap the size of all stages by that one stage.
    """
    if (
        params is None
        or get_memory().hicache_size <= 0
        or not torch.distributed.is_initialized()
        or get_parallel().pp_size <= 1
    ):
        yield
        return
    need = _fixed_size_need(params, draft_plan)
    # One collective before any pool is built: PP stages own different pool
    # counts, so a per-pool collective could deadlock.
    host_need = _host_need(need)
    logger.info(
        "HiCache host budget: this rank's pools need up to %.2f GB of the "
        "%.2f GB its host's ranks need; it gets that share (%.1f%%) of the host "
        "budget.",
        need / 1e9,
        host_need / 1e9,
        100 * need / host_need,
    )
    with host_budget_share_scope(need, host_need):
        yield


@contextmanager
def auto_size_hicache(
    params: CacheInitParams, draft_plan: HiCacheDraftPlan | None, *, enabled: bool
):
    """Budget host pools together and reduce the default HiCache ratio to fit.

    Resolution nulls the fraction for an explicit --hicache-ratio/--hicache-size.
    """
    fraction = get_memory().hicache_host_memory_fraction
    if not enabled:
        yield
        return
    if fraction is None:
        with (
            _fixed_size_shares(params, draft_plan),
            current_platform.get_hicache_explicit_size_context(),
        ):
            yield
        return
    requested = get_memory().hicache_ratio
    device_bytes = _estimate_hicache_bytes(params, draft_plan)
    kvcache_device = getattr(
        params.token_to_kv_pool_allocator.get_kvcache(), "device", None
    )
    allocator = get_allocator_class_from_storage(get_allocator_type())
    plain_budget, hugetlb_budget = host_memory_budget_plain_hugetlb(
        allocator, kvcache_device, auto_size=True
    )
    budget = int(
        host_memory_budget_from_plain_hugetlb(
            plain_budget, hugetlb_budget, allocator, kvcache_device
        )
        * fraction
    )
    ratio = min(requested, budget * (1 - _ALLOCATION_SLACK_FRACTION) / device_bytes)
    # One collective before any pool is built: PP stages own different pool
    # counts, so a per-pool collective could deadlock.
    if torch.distributed.is_initialized():
        value = torch.tensor([ratio], dtype=torch.float64)
        torch.distributed.all_reduce(
            value,
            op=torch.distributed.ReduceOp.MIN,
            group=get_parallel().world_group.cpu_group,
        )
        ratio = value.item()
    if ratio <= 0:
        raise ValueError(
            "No host memory is left for HiCache after the 10 GiB reserve; "
            "set --hicache-ratio or --hicache-size explicitly."
        )
    get_context().override("hicache.auto_size", hicache_ratio=ratio)
    logger.info(
        "HiCache auto-sizing: ratio %.3f -> %.3f; %.1f GiB host memory per rank "
        "(fraction %.2f, %d ranks on this host), host pools %.1f GiB.",
        requested,
        ratio,
        budget / 1024**3,
        fraction,
        ranks_per_host(),
        device_bytes * ratio / 1024**3,
    )
    with host_memory_budget_scope(
        (int(plain_budget * fraction), int(hugetlb_budget * fraction))
    ):
        yield
