# SPDX-License-Identifier: Apache-2.0
"""Admission pricing of shortest-prefill-first's hold-back (SGLANG_TPU_SPF_ADMISSION_RESERVE).

Core's SchedulePolicy.shortest_prefill_chunk_limit shortens a resumed chunked
request to reserve room for shorter waiting requests, charging each one
ceil_page(uncached tokens) plus the encoder-SWA replay rows of a cached prefix
(PrefillAdder._replay_len, sglang#46063). Admission spends it differently: a
replay hit is billed its raw extend plus the replay rows
(sglang_tpu/hooks/replay_chunk_fit.py), less than core's page-ceiled charge,
and prefill_max_requests counts the chunked request, so a reserve for more
than prefill_max_requests - 1 requests can never be used (that room is wasted
every pass). This prices the reserve the way admission will spend it, so it
only holds room that can be taken.

With SGLANG_TPU_SPF_HOLDBACK_FIX=1 as well,
this is the pricing sglang_tpu/spf_holdback.py backs off from: refusals the
reserve cannot price (the attention-work cap, request slots, memory) still
escape.
"""

from __future__ import annotations

import logging
from typing import Optional

from sglang.srt.model_executor import encoder_swa_replay
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang_tpu.chunk_grid import reserve_grid
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)
_engaged = False


def enabled() -> bool:
    return envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.get()


def admission_replay_rows(req, prefix_len: int) -> int:
    """Replay rows admission charges ``req`` on ``prefix_len`` cached tokens.

    The same composition as PrefillAdder._replay_len (a unit test pins them
    equal), so the reserve and admission cannot drift apart.
    """
    if (
        get_exec().features.enable_encoder_swa_bounded_replay
        and encoder_swa_replay.resets_swa_window(req)
    ):
        return encoder_swa_replay.replay_len(prefix_len)
    return 0


def _ceil_page(tokens: int, page_size: int) -> int:
    return -(-tokens // page_size) * page_size


def cached_prefix(policy, req) -> int:
    """The cached span core's _shortest_prefill_work subtracts."""
    return max(
        req.num_matched_prefix_tokens,
        policy.tree_cache.staged_storage_prefix_end(req.cache_request_handle),
    )


def admission_charge(policy, req, page_size: int) -> int:
    """Prefill budget admission bills ``req`` when it is admitted whole.

    A replay hit is billed its raw extend plus the replay rows
    (sglang_tpu/hooks/replay_chunk_fit.py); any other request its page-ceiled
    extend. dLLM admission skips replay_chunk_fit, so there a replay hit may
    need a page more than this, as under core's charge.
    """
    work = policy._shortest_prefill_work(req)
    replay = admission_replay_rows(req, cached_prefix(policy, req))
    if replay:
        return work + replay
    return _ceil_page(work, page_size)


def _hold(
    policy, chunked_req, waiting_queue, budget: int, page_size: int, processed_tokens
) -> tuple[list, int]:
    """The requests held room for, in SPF order, and the tokens reserved.

    Core's shortest_prefill_chunk_limit loop with admission's charges, stopping
    at prefill_max_requests - 1 reservers (the chunked request takes a slot).
    """
    if budget < 2 * page_size:
        return [], 0
    aging = policy.shortest_prefill_aging_factor
    remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
    chunked_waited = max(0, processed_tokens - chunked_req.arrival_processed_tokens)
    chunked_rank = remaining - aging * chunked_waited
    pmr = get_schedule().prefill_max_requests
    held = []
    reserved = 0
    for req in waiting_queue:
        if pmr is not None and len(held) + 1 >= pmr:
            break
        charge = admission_charge(policy, req, page_size)
        if (
            policy._shortest_prefill_rank(req, processed_tokens) >= chunked_rank
            or reserved + charge > budget - page_size
        ):
            break
        reserved += charge
        held.append(req)
    return held, reserved


def held_requests(
    policy, chunked_req, waiting_queue, budget: int, page_size: int, processed_tokens
) -> list:
    """The requests the admission reserve holds room for (spf_holdback's held set)."""
    return _hold(
        policy, chunked_req, waiting_queue, budget, page_size, processed_tokens
    )[0]


def chunk_limit(
    policy,
    chunked_req,
    waiting_queue,
    budget: int,
    page_size: int,
    *,
    processed_tokens: int,
    **kwargs,
) -> Optional[int]:
    """Core's shortest_prefill_chunk_limit with admission charges and a pmr bound.

    Same signature as core's, so spf_holdback can wrap it. ``waiting_queue`` is
    in SPF order, as core's caller leaves it. Returns None when nothing is
    reserved (the chunk keeps the whole budget).
    """
    global _engaged
    if not _engaged:
        _engaged = True
        logger.info(
            "SGLANG_TPU_SPF_ADMISSION_RESERVE=1: SPF hold-back priced as admission "
            "spends it (replay rows, at most prefill_max_requests - 1 reservers)"
        )
    _, reserved = _hold(
        policy, chunked_req, waiting_queue, budget, page_size, processed_tokens
    )
    if not reserved:
        return None
    # The cut grid keeps continuation boundaries allocator-compatible.
    grid = reserve_grid(page_size)
    return (budget - reserved) // grid * grid
