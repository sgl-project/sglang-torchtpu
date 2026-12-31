# SPDX-License-Identifier: Apache-2.0
"""Keep decoding while a large HiCache load-back copies host KV to the device.

Why: a prefill whose prefix hits host memory is admitted with its load-back
     queued, and its forward waits on the BatchGateCounter until every page has
     landed. The scheduler runs nothing else in that time, so every running
     decode stalls for the whole copy: 3-5 s for the 0.5-1.1M-token host hits of
     a GLM-5.3-Flash AgentX run at 32 concurrent requests.
How: AROUND PrefillAdder.should_defer. When a candidate's host hit is at least
     SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_MIN_TOKENS, requests are decoding and
     the adder's check_prefill pricing would admit it, start its load-back
     into the radix tree without a request (UnifiedRadixCache.load_back with
     req=None) and copy it in slices of
     SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_SLICE_PAGES pages
     (TpuDMAHybridCacheController.start_loading_in_slices): one copy of the
     whole prefix held up every decode step until it landed. Admit nothing
     more until loading_check has retired the load on every rank. Requests
     admitted earlier in the pass still run; after that only decode batches
     run, and the candidate is admitted as a device hit once its load has
     landed. Nothing is admitted while the copy is in flight: the loaded nodes
     already carry device pages, so any match on them would read pages the
     DMA has not written yet.
Upstream PR or issue: none.
Remove when: core admission overlaps a host load-back with decode steps.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)


@dataclass
class _InFlightLoad:
    node_id: Any
    tokens: int
    start_s: float
    deferred_passes: int = 0


# The tree cache attribute that holds its in-flight overlapped load.
_IN_FLIGHT_ATTR = "_tpu_overlapped_load_back"


def _overlappable_cache(tree_cache) -> bool:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang_tpu.tpu_dma_hybrid_cache_controller import (
        TpuDMAHybridCacheController,
    )

    return (
        isinstance(tree_cache, UnifiedRadixCache)
        and isinstance(tree_cache.cache_controller, TpuDMAHybridCacheController)
        and tree_cache.buffer_pipeline is None
        and tree_cache.linker is None
    )


def _single_stage_aggregated() -> bool:
    from sglang.srt.runtime_context import get_disagg, get_parallel

    return get_parallel().pp_size == 1 and get_disagg().disaggregation_mode == "null"


def _admission_would_fit(adder, req) -> bool:
    """add_one_req's check_prefill pricing of ``req``, so a load does not take
    device room running decodes are budgeted, for a request refused anyway."""
    total_tokens, state_slots = adder._prefill_charge(req)
    if not adder.memory_budget.state_slots_fit(state_slots):
        return False
    fits, _ = adder._check_prefill_budget(
        req,
        extend_input_len=(
            len(req.full_untruncated_fill_ids) - req.prefix_len - req.host_hit_length
        ),
        total_tokens=total_tokens,
        state_slots=state_slots,
        window_host_hit_lengths=req.window_host_hit_lengths,
        chunk_limit=adder.rem_chunk_tokens,
        host_hit_tokens=req.host_hit_length,
    )
    return fits


def _should_start(adder, req, min_tokens: int) -> bool:
    running = adder.running_batch
    return (
        req.host_hit_length >= min_tokens
        and running is not None
        and not running.is_empty()
        # A load an earlier candidate of this pass queued must reach its batch.
        and not adder.tree_cache.cache_controller.load_queue
        # Requests retracted for this candidate are only worth it if it runs now.
        and not adder.preempt_list
        and _single_stage_aggregated()
        and _admission_would_fit(adder, req)
    )


def _log(message: str, *args) -> None:
    from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() == 0:
        logger.info(message, *args)


def defer_admission_behind_load_back(original, adder, req) -> bool:
    if original(adder, req):
        return True
    min_tokens = envs.SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_MIN_TOKENS.get()
    tree_cache = adder.tree_cache
    if min_tokens <= 0 or not _overlappable_cache(tree_cache):
        return False

    in_flight: Optional[_InFlightLoad] = getattr(tree_cache, _IN_FLIGHT_ATTR, None)
    if in_flight is not None:
        # loading_check retires an ack once it has landed on every rank, so
        # every rank sees the same answer here.
        if in_flight.node_id in tree_cache.ongoing_load_back:
            in_flight.deferred_passes += 1
            return True
        setattr(tree_cache, _IN_FLIGHT_ATTR, None)
        _log(
            "HiCache load-back of %d tokens overlapped %d admission passes: "
            "landed after %.0f ms",
            in_flight.tokens,
            in_flight.deferred_passes,
            (time.monotonic() - in_flight.start_s) * 1e3,
        )

    if not _should_start(adder, req, min_tokens):
        return False
    if not tree_cache.load_back(req.best_match_node, req=None):
        # Not loadable now (no device room, or a node pinned by another
        # load-back): admission takes it on its own path.
        return False
    tree_cache.cache_controller.start_loading_in_slices(
        envs.SGLANG_TPU_HICACHE_OVERLAP_LOAD_BACK_SLICE_PAGES.get()
    )
    setattr(
        tree_cache,
        _IN_FLIGHT_ATTR,
        _InFlightLoad(req.best_match_node, req.host_hit_length, time.monotonic()),
    )
    return True


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.schedule_policy.PrefillAdder.should_defer",
            defer_admission_behind_load_back,
            HookType.AROUND,
        ),
    ]
