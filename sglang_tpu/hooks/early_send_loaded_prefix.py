# SPDX-License-Identifier: Apache-2.0
"""Early-send the HiCache-loaded part of a PD prefill cached prefix once the
batch's load-backs have landed.

Why: in a batch that starts a load-back, the cached-prefix early send stops before
     the pages the load-back fills (early_send_load_back.py), so the loaded part
     waits for the post-forward send although the forward gates on those loads
     anyway.
How: AROUND Scheduler.run_batch: after the original launches the forward, a PD
     prefill rank waits for the build's load-backs and early-sends the rest of each
     cached prefix. The forward's input gate (CompiledForwardShim) has normally
     landed them already, so the wait costs nothing. Only the DMA HiCache
     controllers count: their load event covers the finished copy, while the
     torch_tpu controller defers its scatter to a commit that runs with the
     forward. Staging, PP and a cache linker keep the post-forward send. Register
     before any AROUND hook on run_batch that must observe this send: the first
     registered AROUND hook is the innermost.
Upstream PR or issue: none; it relies on the TPU-only early-send clips in
     sglang_tpu/prefill_early_send.py.
Remove when: core sends a cached prefix once its load-backs land.
"""

from __future__ import annotations


def send_loaded_prefix_after_launch(original, scheduler, batch, *args, **kwargs):
    result = original(scheduler, batch, *args, **kwargs)
    if _loaded_prefix_sendable(scheduler, batch):
        for req in batch.reqs:
            _send_cached_prefix(scheduler, req)
    return result


def _loaded_prefix_sendable(scheduler, batch) -> bool:
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_parallel

    if (
        scheduler.disaggregation_mode != DisaggregationMode.PREFILL
        or not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get()
        or batch.hicache_consumer_index < 0
        or scheduler.enable_staging
        or get_parallel().pp_size > 1
    ):
        return False
    tree_cache = scheduler.tree_cache
    # A cache linker numbers its own loads; the index is not the controller's.
    if isinstance(tree_cache, UnifiedRadixCache) and tree_cache.linker is not None:
        return False
    return _load_backs_landed(
        cache_controller=tree_cache.cache_controller,
        consumer_index=batch.hicache_consumer_index,
    )


def _load_backs_landed(*, cache_controller, consumer_index) -> bool:
    """Wait for the batch's load-backs; False if the controller cannot tell."""
    from sglang_tpu.tpu_dma_cache_controller import TpuDMAHiCacheController
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    if not isinstance(
        cache_controller, (TpuDMAHiCacheController, TpuDMAHybridCacheController)
    ):
        return False
    event = cache_controller.layer_done_counter.events[consumer_index]
    if event is not None:
        event.synchronize()
    return True


def _send_cached_prefix(scheduler, req) -> None:
    from sglang_tpu.prefill_early_send import tpu_clip_cached_prefix_send_end

    if req.pending_bootstrap:
        return
    # prefix_len counts the loaded host hits, all device-resident once landed.
    cached_end = req.prefix_len
    if (
        cached_end <= req.start_send_idx
        or cached_end % scheduler.token_to_kv_pool_allocator.page_size != 0
    ):
        return
    if scheduler.enable_overlap:
        # The previous forward may still write pages this prefix matched.
        cached_end = tpu_clip_cached_prefix_send_end(scheduler, req, cached_end)
        if cached_end <= req.start_send_idx:
            return
    scheduler.send_kv_chunk(req, last_chunk=False, end_idx=cached_end)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            send_loaded_prefix_after_launch,
            HookType.AROUND,
        ),
    ]
