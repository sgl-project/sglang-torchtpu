# SPDX-License-Identifier: Apache-2.0
"""Keep the PD prefill cached-prefix early send in batches that start a HiCache
load-back.

Why: run_batch passes allow_send=False for every request in a batch whose build
     started a load-back, because a request can match pages the load-back has
     committed to the radix tree before its copy lands. TPU already stops each
     early send before those pages (tpu_clip_hicache_load_send_end, called inside
     the method), so the skip only delays the prefix that is already in HBM.
How: AROUND SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk
     turns allow_send back on when the build lists the full-attention pages its
     load-backs fill (hicache_load_page_ids) and PP is off; a non-last send reads
     only full-attention pages. Under PP an earlier microbatch's forward may still
     write matched pages that neither that list nor the overlap clip covers.
Upstream PR or issue: none.
Remove when: core keeps the early send for pages outside a pending load-back.
"""

from __future__ import annotations


def keep_early_send_during_load_back(
    original, scheduler, req, *args, allow_send=True, **kwargs
):
    hicache_load_page_ids = kwargs.get(
        "hicache_load_page_ids", args[0] if args else None
    )
    if not allow_send and hicache_load_page_ids is not None:
        from sglang.srt.runtime_context import get_parallel

        allow_send = get_parallel().pp_size == 1
    return original(scheduler, req, *args, allow_send=allow_send, **kwargs)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.disaggregation.prefill.SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk",
            keep_early_send_during_load_back,
            HookType.AROUND,
        ),
    ]
