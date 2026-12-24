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
    from sglang_tpu.prefill_early_send import tpu_hicache_loads_land_by_launch

    result = original(scheduler, batch, *args, **kwargs)
    if tpu_hicache_loads_land_by_launch(scheduler, batch):
        _wait_for_load_backs(
            cache_controller=scheduler.tree_cache.cache_controller,
            consumer_index=batch.hicache_consumer_index,
        )
        for req in batch.reqs:
            _send_cached_prefix(scheduler, req)
    return result


def _wait_for_load_backs(*, cache_controller, consumer_index) -> None:
    event = cache_controller.layer_done_counter.events[consumer_index]
    if event is not None:
        event.synchronize()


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
