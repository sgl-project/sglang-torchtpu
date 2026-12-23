# SPDX-License-Identifier: Apache-2.0
"""Admit an encoder-replay hit whole when its extend fits beside the replay rows.

Why: with --enable-encoder-swa-bounded-replay a prefix hit's first chunk also
     runs up to 128 replay rows, so PrefillAdder lowers the hit's chunk limit by
     replay_len (1024 -> 896 with page 256). The fits-whole check compares the
     page-ceiled extend against that off-page limit, so a hit with 769-896 new
     tokens (ceiled 1024 > 896) was split into a 768-token chunk plus a second
     step although its rows fit one step; under DP lockstep every rank pays it.
How: the exact-chunk-fill path already compares and bills the raw extend.
     AROUND PrefillAdder._select_prefill_admission turns exact_chunk_fill on for
     one call when a replay hit's raw extend fits the reduced limit (and any
     per-request chunk_tokens_cap) but its ceiled extend does not, and keeps the
     result only if it admits the request whole (a tighter budget cap that still
     splits it falls back to core's chunk on the cut grid). AROUND PrefillAdder._update_prefill_budget turns it on
     while billing a replay hit, so the compute budgets (rem_chunk_tokens,
     rem_input_tokens, rem_dllm_tokens) take the rows the step runs; the KV
     budgets still reserve page-ceiled tokens. Without replay rows both hooks
     call core unchanged.
With SGLANG_TPU_RAW_CHUNK_BILLING=1 both hooks apply to every admission, not only
replay hits: TPU bills the compute budget page-ceiled (exact_chunk_fill is gfx95
only), so a pass runs out of chunk budget with up to a page per request unexecuted. The
chunk cut itself stays core's, on the page or SGLANG_TPU_CHUNK_GRID (the exact-fill
cut is only kept when it admits the request whole), so continuation boundaries stay
on that grid; KV reservations are page-ceiled either way.
Upstream PR or issue: none.
Remove when: core compares and bills the raw extend beside replay rows.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)
_engaged_logged = False


def _all_requests(adder) -> bool:
    """SGLANG_TPU_RAW_CHUNK_BILLING, on chunked prefill with a radix cache only.
    Without a radix cache, ignore-EOS requests take add_one_req_ignore_eos, and
    dLLM prefill cuts at rem_dllm_tokens; both cut at the raw remainder (no page
    floor), so raw billing there would unalign the cut."""
    global _engaged_logged
    on = (
        envs.SGLANG_TPU_RAW_CHUNK_BILLING.get()
        and adder.dllm_config is None
        and adder.rem_chunk_tokens is not None
        and not getattr(adder.tree_cache, "disable", True)
    )
    if on and not _engaged_logged:
        _engaged_logged = True
        logger.info("raw chunk billing engaged for every prefill admission")
    return on


@contextmanager
def _exact_chunk_fill(adder):
    saved = adder.exact_chunk_fill
    adder.exact_chunk_fill = True
    try:
        yield
    finally:
        adder.exact_chunk_fill = saved


def admit_fitting_replay_hit_whole(original, adder, req, **kwargs):
    if (
        adder.exact_chunk_fill
        or adder.dllm_config is not None
        or adder.rem_chunk_tokens is None
    ):
        return original(adder, req, **kwargs)
    prefix_len = req.prefix_len + kwargs["host_hit_length"]
    replay_len = adder._replay_len(req, prefix_len)
    if not replay_len and not _all_requests(adder):
        return original(adder, req, **kwargs)
    extend_len = len(req.full_untruncated_fill_ids) - prefix_len
    chunk_limit = adder.rem_chunk_tokens - replay_len
    if kwargs.get("chunk_tokens_cap") is not None:
        # Core applies the per-request cap (dynamic chunking) after the budget.
        chunk_limit = min(chunk_limit, kwargs["chunk_tokens_cap"])
    if not extend_len <= chunk_limit < adder.ceil_paged_tokens(extend_len):
        # Core already admits it whole, or it does not fit either way.
        return original(adder, req, **kwargs)
    with _exact_chunk_fill(adder):
        admission = original(adder, req, **kwargs)
    if getattr(admission, "is_chunked", False):
        # A budget cap below the chunk limit splits it: keep core's grid-floored chunk.
        return original(adder, req, **kwargs)
    return admission


def bill_replay_hit_raw_extend(original, adder, *args, **kwargs):
    if adder.exact_chunk_fill:
        return original(adder, *args, **kwargs)
    all_requests = _all_requests(adder)
    if not (kwargs.get("replay_len") or all_requests):
        return original(adder, *args, **kwargs)
    with _exact_chunk_fill(adder):
        result = original(adder, *args, **kwargs)
    if all_requests and adder.new_chunked_req is not None:
        # Core sets new_chunked_req before billing it. Page-ceiled billing leaves
        # less than a grid step after a grid-floored cut; raw billing can leave more
        # when a lower budget limit cut the chunk, and the scheduler tracks one
        # partial request, so the pass ends here (as with chunk_tokens_cap).
        adder.rem_chunk_tokens = 0
    return result


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType

    adder = "sglang.srt.managers.schedule_policy.PrefillAdder"
    return [
        (
            f"{adder}._select_prefill_admission",
            admit_fitting_replay_hit_whole,
            HookType.AROUND,
        ),
        (
            f"{adder}._update_prefill_budget",
            bill_replay_hit_raw_extend,
            HookType.AROUND,
        ),
    ]
