# SPDX-License-Identifier: Apache-2.0
"""Poll the HiCache ready counts every N-th idle step instead of every step.

Why: ``UnifiedRadixCache.check_hicache_events`` runs once per scheduler step and,
     on the DSv4.1 host tier, its only real work is the TP ready-count reduce:
     the acks it would retire are produced by transfers that are idle on most
     decode steps. Measured on AX-2 c16 (T-528 vs T-544, same host type, full
     60-min windows): ``sched_get_next`` is 279 vs 172 us at bs 1 and 305 vs 199
     at bs 2, a +105 us shift at every batch size, one call per step; the bs1
     cycle is 3514 vs 3316 us. At ~41 us per 1% of p90 1/ITL that poll alone is
     ~2.6% of p90.
How: REPLACE ``check_hicache_events`` for the single-group, host-pool-only cache
     (what SGLANG_TPU_DSV41_HICACHE builds). A step runs the full poll when it is
     due by ``SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE`` or when the last poll agreed
     that a transfer was outstanding; otherwise it only submits queued backups
     and returns, issuing no collective.

     Every rank must decide alike or the ranks enter different collectives. Two
     facts make that so, and neither is new:
     - the step counter. Every rank calls this once per scheduler step, in the
       same order; today's unconditional reduce already hangs if that is untrue,
       so ``count % stride`` is as agreed as the reduce it gates.
     - the busy flag. It is one lane of that reduce (``hicache_async_ready_counts``
       sends ``-busy`` and the MIN gives every rank ``max(busy)``), so the ranks
       read one agreed value, never their own queues, which may diverge
       (``writing_check``: "ongoing_write_through can diverge across ranks").

     What a skipped step gives up is ack retirement, which no consumer waits on:
     a load-back's consuming forward gates on the engine event through the
     whole-batch counter (``TpuDMAHybridCacheController.start_loading``,
     ``CompiledForwardShim.wait_for_hicache_reload``), not on ``loading_check``;
     retirement only drops the tree locks afterwards. Queued backups are still
     submitted every step (``flush_pending_backups`` stays outside the gate), so
     nothing is submitted later than today either. The delay is bounded by
     stride steps and ends as soon as one poll reports work outstanding.
Upstream PR or issue: not filed; CUDA and NPU poll every step.
Remove when: core polls HiCache events on an event set by the transfer threads.
"""

from __future__ import annotations

import dataclasses
import logging
import weakref
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# cache -> steps seen since install. Incremented on every call, skipped or not.
_steps: "weakref.WeakKeyDictionary[UnifiedRadixCache, int]" = (
    weakref.WeakKeyDictionary()
)
# cache -> rank-agreed countdown of immediate polls needed after a rank-agreed
# backup or load-back submission. Because deferred_ready_counts is 1-step
# deferred, 2 consecutive polls are required after a submission while idle:
# poll #1 launches the async reduce carrying the new work; poll #2 consumes it,
# retires ready acks within 2 steps, and latches agreed_busy=True if still active.
_polls_needed: "weakref.WeakKeyDictionary[UnifiedRadixCache, int]" = (
    weakref.WeakKeyDictionary()
)
# One line when a cache first gates a step, so a window can show the flag engaged.
_logged: set = set()


def mark_submitted(cache: "UnifiedRadixCache") -> None:
    """Record a rank-agreed backup or load-back submission so the next 2 steps
    poll immediately instead of waiting up to 2*stride-1 steps."""
    if _polls_needed.get(cache, 0) < 2:
        _polls_needed[cache] = 2


def _eligible(cache: "UnifiedRadixCache") -> bool:
    """Whether this cache's poll may be gated.

    The DSv4.1 host tier only: one rank group, one stage, a host pool and no L3
    storage. Storage adds queues this gate does not reason about (prefetch
    deadlines vote on their own schedule), the buffer pipeline flushes writes
    inside the poll, and the external linker has its own collective.
    """
    from sglang_tpu import hicache_async_ready_counts

    return (
        cache.linker is None
        and cache.cache_controller is not None
        and cache.buffer_pipeline is None
        and not cache.enable_storage
        and cache.pp_size == 1
        and cache.tp_world_size > 1
        # The busy lane this gate reads is produced by the deferred reduce.
        and hicache_async_ready_counts.installed(cache)
    )


def _stride() -> int:
    from sglang_tpu.envs import envs as tpu_envs

    return max(1, tpu_envs.SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE.get())


def install(cache_cls: Optional[type] = None) -> None:
    """Wrap ``UnifiedRadixCache.check_hicache_events`` with the stride gate."""
    if cache_cls is None:
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache as cache_cls,
        )

    orig_check = cache_cls.check_hicache_events
    if getattr(orig_check, "_tpu_poll_stride", False):
        return
    orig_reset = cache_cls.reset

    def check_hicache_events(self) -> None:
        stride = _stride()
        if stride <= 1 or not _eligible(self):
            _polls_needed.pop(self, None)
            return orig_check(self)

        from sglang_tpu import hicache_async_ready_counts

        count = _steps.get(self, 0) + 1
        _steps[self] = count
        needed = _polls_needed.get(self, 0)
        if (
            needed > 0
            or count % stride == 0
            or hicache_async_ready_counts.agreed_busy(self)
        ):
            if needed > 0:
                if needed <= 1:
                    _polls_needed.pop(self, None)
                else:
                    _polls_needed[self] = needed - 1
            return orig_check(self)

        # Skipped: no collective, no ack retirement. Backups still go out now,
        # so nothing is submitted later than on the ungated path.
        self.flush_pending_backups()
        if id(self) not in _logged:
            _logged.add(id(self))
            logger.info(
                "[dsv41] site=hicache_poll_stride used=True stride=%d", stride
            )

    def reset(self) -> None:
        _steps.pop(self, None)
        _polls_needed.pop(self, None)
        orig_reset(self)

    orig_record_wt = getattr(cache_cls, "_record_write_through_pending", None)
    if orig_record_wt is not None and not getattr(
        orig_record_wt, "_tpu_poll_stride", False
    ):
        def _record_write_through_pending(self, *args, **kwargs):
            res = orig_record_wt(self, *args, **kwargs)
            if _stride() > 1 and _eligible(self):
                mark_submitted(self)
            return res

        _record_write_through_pending._tpu_poll_stride = True
        cache_cls._record_write_through_pending = _record_write_through_pending

    orig_load_back = getattr(cache_cls, "load_back", None)
    if orig_load_back is not None and not getattr(
        orig_load_back, "_tpu_poll_stride", False
    ):
        def load_back(self, *args, **kwargs):
            ok = orig_load_back(self, *args, **kwargs)
            if ok and _stride() > 1 and _eligible(self):
                mark_submitted(self)
            return ok

        load_back._tpu_poll_stride = True
        cache_cls.load_back = load_back

    orig_evict = getattr(cache_cls, "evict", None)
    if orig_evict is not None and not getattr(orig_evict, "_tpu_poll_stride", False):
        def evict(self, params):
            res = orig_evict(self, params)
            if _stride() <= 1 or not _eligible(self):
                return res
            requested = getattr(params, "num_tokens", 0)
            evicted = getattr(res, "num_tokens_evicted", requested)
            if requested <= 0 or evicted >= requested:
                return res
            from sglang_tpu import hicache_async_ready_counts

            if (
                _polls_needed.get(self, 0) > 0
                or hicache_async_ready_counts.agreed_busy(self)
                or hicache_async_ready_counts.has_pending(self)
            ):
                # Synchronously drain deferred ready counts (2 polls: launch fresh
                # reduce of current ready acks + consume it to release lock_refs)
                # identically on every TP rank (evict is @rank_consensus).
                _polls_needed.pop(self, None)
                orig_check(self)
                orig_check(self)
                remaining = requested - evicted
                if dataclasses.is_dataclass(params):
                    retry_params = dataclasses.replace(params, num_tokens=remaining)
                else:
                    retry_params = type(params)(**{**vars(params), "num_tokens": remaining})
                more = orig_evict(self, retry_params)
                if hasattr(res, "add"):
                    res.add(more)
                else:
                    res.num_tokens_evicted += getattr(more, "num_tokens_evicted", 0)
            return res

        evict._tpu_poll_stride = True
        cache_cls.evict = evict

    check_hicache_events._tpu_poll_stride = True
    cache_cls.check_hicache_events = check_hicache_events
    cache_cls.reset = reset
