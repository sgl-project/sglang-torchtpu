# SPDX-License-Identifier: Apache-2.0
"""Shortest-remaining-first prefill (SGLANG_TPU_SRPT_PREFILL).

Why: at high concurrency the chunked prompt keeps the rank's chunk slot until it
     finishes, so every shorter prompt that does not fit beside it waits out its
     whole prefill (sglang_tpu/srpt_prefill.py has the rule).
How: pass-through unless SGLANG_TPU_SRPT_PREFILL=1 (with SGLANG_PREFILL_SPF=1).
  * AROUND Scheduler.init_schedule_policy attaches the scheduler to its policy
    and sets shortest-prefill aging to 0 (the order is pure remaining work).
  * AROUND SchedulePolicy.calc_priority plans the pass once the waiting
    requests are matched: the order (overdue request first, then remaining
    tokens, ties by arrival), the chunked request's limit, and whether it goes
    back to the queue (Scheduler.requeue_partial_prefill, before core resumes
    it, and only when no launched step carries it).
  * AROUND SchedulePolicy.shortest_prefill_chunk_limit returns the plan's limit
    (0 parks the chunked request: PrefillAdder.park_chunked_req), in place of
    core's hold-back and the SPF hold-back hooks (SGLANG_TPU_SPF_HOLDBACK_FIX /
    SGLANG_TPU_SPF_ADMISSION_RESERVE, which this bypasses). Registered after
    attn_work_cap, so it is outer to it.
  * AROUND Scheduler._prefill_admission_candidates hands the adder the requeued requests
    to pass over when they do not fit beside the chunked request.
  * AROUND Scheduler._get_new_batch_prefill_raw updates the per-request guard
    accounting after the pass and logs the counters.
Upstream PR or issue: none.
Remove when: core schedules prefill shortest-remaining-first with a chunk slot
     that can change hands.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang_tpu import spf_admission_reserve, spf_holdback
from sglang_tpu import srpt_prefill as sp
from sglang_tpu.chunk_grid import reserve_grid
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_STATE = "_srpt_prefill_state"
_SCHED = "_srpt_prefill_scheduler"
_LOG_EVERY_PASSES = 4000
_LOG_EVERY_S = 30.0  # also on time, so a short or quiet run reports its counters
# The state of the pass being planned (one scheduler per process); the adder
# hook reads it, as the adder does not know its scheduler.
_active: Optional[sp.RankState] = None


def _state(scheduler) -> sp.RankState:
    st = getattr(scheduler, _STATE, None)
    if st is None:
        check_config(scheduler)
        st = sp.RankState(cfg=sp.Config.from_env())
        setattr(scheduler, _STATE, st)
        logger.info(
            "SGLANG_TPU_SRPT_PREFILL=1: shortest-remaining-first prefill %s", st.cfg
        )
    return st


def check_config(scheduler) -> None:
    """Refuse the configurations the release path does not support."""
    problems = []
    if not envs.SGLANG_PREFILL_SPF.get():
        problems.append("needs SGLANG_PREFILL_SPF=1")
    if envs.SGLANG_DP_ATTN_WORK_CAP.get() > 0:
        problems.append(
            "not with SGLANG_DP_ATTN_WORK_CAP (the plan does not price token pairs)"
        )
    if (
        str(getattr(scheduler, "disaggregation_mode", "null"))
        .lower()
        .endswith(("prefill", "decode"))
    ):
        problems.append("not with PD disaggregation")
    for attr, what in (
        ("dllm_config", "diffusion LLM"),
        ("enable_hierarchical_cache", "the hierarchical cache"),
        ("enable_lora", "LoRA"),
        ("dynamic_chunk_sizer", "the dynamic chunk sizer"),
        ("enable_priority_scheduling", "priority scheduling"),
        ("uocr_runtime", "uOCR"),
        ("enable_hisparse", "HiSparse"),
    ):
        if getattr(scheduler, attr, None):
            problems.append(f"not with {what}")
    if scheduler.tree_cache.supports_mamba():
        problems.append("not with a mamba tree")
    if not scheduler.chunked_prefill_size or scheduler.chunked_prefill_size <= 0:
        problems.append("needs chunked prefill")
    if get_parallel().pp_size > 1:
        problems.append("not with pipeline parallelism")
    if problems:
        raise ValueError("SGLANG_TPU_SRPT_PREFILL=1: " + "; ".join(problems))
    if spf_holdback.enabled() or spf_admission_reserve.enabled():
        logger.info(
            "SGLANG_TPU_SRPT_PREFILL=1 replaces the SPF hold-back: "
            "SGLANG_TPU_SPF_HOLDBACK_FIX / SGLANG_TPU_SPF_ADMISSION_RESERVE are bypassed"
        )


def releasable(req) -> bool:
    """Whether a chunked request may go back to the queue mid-prefill: one
    whose state outside the KV row and the tree would be lost is only held."""
    return (
        req.resumable_by_reprefill
        and not req.return_logprob
        and req.session is None
        and req.input_embeds is None
        and not req.return_routed_experts
        and not req.return_indexer_topk
        and not req.return_hidden_states
        and not req.return_pooled_hidden_states
        and req.session_id is None
        and not req.skip_radix_cache_insert
        and req.multimodal_inputs is None
        and req.beam_group is None
    )


def _waiter_item(policy, req, page: int, released: bool) -> sp.Item:
    return sp.Item(
        rid=req.rid,
        rem=policy._shortest_prefill_work(req),
        charge=admission_charge(policy, req, page),
        arrival=req.time_stats.wait_queue_entry_time,
        replay=spf_admission_reserve.admission_replay_rows(
            req, req.num_matched_prefix_tokens
        ),
        released=released,
    )


def _holder_item(req) -> sp.Item:
    return sp.Item(
        rid=req.rid,
        rem=len(req.full_untruncated_fill_ids) - req.prefix_len,
        charge=0,
        arrival=req.time_stats.wait_queue_entry_time,
    )


def _pass_budget(scheduler, running_batch) -> int:
    """The prefill budget the pass's adder starts with: the chunk and the input
    budget, each less the mixed decode rows (PrefillAdder.__init__)."""
    mixed = scheduler._mixed_decode_tokens(len(running_batch.reqs))
    return max(
        0, min(scheduler.chunked_prefill_size, scheduler.max_prefill_tokens) - mixed
    )


def admission_charge(policy, req, page: int) -> int:
    """Compute budget admission bills ``req`` when admitted whole: with
    SGLANG_TPU_RAW_CHUNK_BILLING every admission bills its raw extend plus any
    encoder replay rows (hooks/replay_chunk_fit.py); else as the admission reserve
    prices it (raw only for replay hits, page-ceiled otherwise)."""
    if not envs.SGLANG_TPU_RAW_CHUNK_BILLING.get():
        return spf_admission_reserve.admission_charge(policy, req, page)
    return policy._shortest_prefill_work(
        req
    ) + spf_admission_reserve.admission_replay_rows(
        req, spf_admission_reserve.cached_prefix(policy, req)
    )


def plan_prefill_pass(original, policy, waiting_queue, running_batch, *args, **kwargs):
    order = original(policy, waiting_queue, running_batch, *args, **kwargs)
    scheduler = getattr(policy, _SCHED, None)
    if scheduler is None or not sp.enabled():
        return order
    st = _state(scheduler)
    cfg = st.cfg
    now = time.perf_counter()
    page = scheduler.page_size
    by_rid = {r.rid: r for r in order}
    holder_req = scheduler.chunked_req
    holder = _holder_item(holder_req) if holder_req is not None else None
    waiters = [_waiter_item(policy, r, page, r.rid in st.released) for r in order]
    partials = ([holder] if holder is not None else []) + [
        w for w in waiters if w.released
    ]
    overdue = sp.select_overdue(
        holder,
        partials,
        waiters,
        streak=st.streak,
        displaced_s=st.displaced_s,
        now=now,
        cfg=cfg,
    )
    plan_kwargs = dict(
        budget=_pass_budget(scheduler, running_batch),
        page=page,
        grid=reserve_grid(page),
        pmr=get_schedule().prefill_max_requests,
        displace_max_frac=cfg.displace_max_frac,
        now=now,
        aged_tau_s=cfg.aged_key_tau_s,
    )
    # After a park that admitted nobody (memory refused the prompt it was for)
    # the holder runs this pass with the whole budget and its request slot, as
    # an overdue holder does: no park, no displacement.
    recover = st.park_wasted and holder is not None
    if recover:
        overdue = holder
        st.counters["park_recover"] = st.counters.get("park_recover", 0) + 1
    plan = sp.plan_pass(holder, waiters, overdue=overdue, **plan_kwargs)
    if plan.release_holder:
        blocked = None
        if not releasable(holder_req):
            blocked = "not_releasable"
        elif cfg.retain_max_tokens > 0 and (
            holder_req.prefix_len
            + sum(r.retained_prefix_depth for r in scheduler.waiting_queue)
            > cfg.retain_max_tokens
        ):
            blocked = "retain_bound"
        if blocked is not None:
            # The holder keeps its slot: plan as if nothing could displace it.
            st.counters[blocked] += 1
            plan_kwargs["displace_max_frac"] = 0.0
            plan = sp.plan_pass(holder, waiters, overdue=None, **plan_kwargs)
            st.pending_release = None
        elif holder_req.inflight_steps == 0 and (
            cfg.release_mode == "auto" or st.pending_release == holder_req.rid
        ):
            scheduler.requeue_partial_prefill(holder_req)
            st.released.add(holder_req.rid)
            st.counters["release"] += 1
            st.pending_release = None
            by_rid[holder_req.rid] = holder_req
            # Back in the queue at its place in the plan's order (not behind longer
            # ones, and behind the prompt it was released for).
            okw = dict(now=now, aged_tau_s=cfg.aged_key_tau_s)
            key = sp.order_key(holder, **okw)
            keys = {w.rid: sp.order_key(w, **okw) for w in waiters}
            at = next(
                (
                    n
                    for n, rid in enumerate(plan.order)
                    if n > 0 and keys.get(rid, key) > key
                ),
                len(plan.order),
            )
            plan.order.insert(at, holder_req.rid)
            holder_req = None
        else:
            # A launched step still carries it (or two_pass): it runs no chunk
            # this pass and goes back on the next, if still displaced.
            plan.holder_limit = 0
            st.pending_release = holder_req.rid
            st.counters["park_for_release"] += 1
            if plan.overdue is not None:
                # The overdue request waits for the slot: it must not end the pass.
                plan.skip_on_misfit.add(plan.overdue)
    else:
        st.pending_release = None

    st.counters["passes"] += 1
    st.counters["holder_shortened"] += plan.holder_shortened
    st.counters["holder_displaced"] += plan.holder_displaced
    st.counters["aged_reorder"] += plan.aged_reorder
    if plan.overdue is not None and not recover:
        aged = overdue is not None and overdue.rid not in {p.rid for p in partials}
        st.counters["aged" if aged else "guard"] += 1
    st.plan = plan
    st.plan_holder = holder_req.rid if holder_req is not None else None
    global _active
    _active = st

    # A permutation of the (possibly grown) waiting queue in plan order.
    seen = set()
    new_order = []
    for rid in plan.order:
        req = by_rid.get(rid)
        if req is not None and rid not in seen:
            seen.add(rid)
            new_order.append(req)
    new_order.extend(r for r in scheduler.waiting_queue if r.rid not in seen)
    return new_order


def srpt_chunk_limit(
    original, policy, chunked_req, waiting_queue, budget, page_size, **kwargs
):
    scheduler = getattr(policy, _SCHED, None)
    if scheduler is None or not sp.enabled():
        return original(policy, chunked_req, waiting_queue, budget, page_size, **kwargs)
    st = _state(scheduler)
    if st.plan is not None and st.plan_holder == chunked_req.rid:
        return st.plan.holder_limit
    return None


def srpt_candidates(original, scheduler, adder, *args, **kwargs):
    st = _active
    if st is not None and st.plan is not None:
        adder.skip_on_misfit_rids = set(st.plan.skip_on_misfit)
    return original(scheduler, adder, *args, **kwargs)


def account_prefill_pass(original, scheduler, *args, **kwargs):
    result = original(scheduler, *args, **kwargs)
    st = getattr(scheduler, _STATE, None)
    if st is None or st.plan is None:
        return result
    new_batch = result[0] if isinstance(result, tuple) else None
    # Mixed chunk appends the running decoders to the batch: not admissions.
    decoding = set(map(id, getattr(new_batch, "decoding_reqs", None) or ()))
    admitted = [
        r
        for r in (new_batch.reqs if new_batch is not None else ())
        if id(r) not in decoding
    ]
    progressed = {r.rid for r in admitted if r.extend_len > 0}
    for r in admitted:
        if r.rid in st.released:
            st.counters["resumed"] += 1
            if r.retained_prefix_shortfall > 0:
                st.counters["resume_shortfall"] += 1
                st.counters["resume_shortfall_tokens"] += r.retained_prefix_shortfall
                r.retained_prefix_shortfall = 0
            st.released.discard(r.rid)
    st.park_wasted = (
        st.plan.holder_limit == 0
        and not st.plan.release_holder
        and st.plan_holder is not None
        and not admitted
    )
    if st.park_wasted:
        st.counters["park_wasted"] = st.counters.get("park_wasted", 0) + 1
    partials = [r.rid for r in scheduler.waiting_queue if r.rid in st.released]
    if scheduler.chunked_req is not None:
        partials.append(scheduler.chunked_req.rid)
    st.note_progress(partials, progressed, time.perf_counter())
    st.plan = None
    st.plan_holder = None
    global _active
    _active = None
    now = time.perf_counter()
    if (
        st.counters["passes"] % _LOG_EVERY_PASSES == 1
        or now - st.last_log_s >= _LOG_EVERY_S
    ):
        st.last_log_s = now
        logger.info(
            "[srpt_prefill] %s", " ".join(f"{k}={v}" for k, v in st.counters.items())
        )
    return result


def attach_scheduler(original, scheduler, *args, **kwargs):
    result = original(scheduler, *args, **kwargs)
    if sp.enabled():
        setattr(scheduler.policy, _SCHED, scheduler)
        scheduler.policy.shortest_prefill_aging_factor = 0.0
    return result


def hook_specs() -> list[tuple]:
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    policy = "sglang.srt.managers.schedule_policy"
    return [
        (f"{scheduler}.init_schedule_policy", attach_scheduler, HookType.AROUND),
        (f"{policy}.SchedulePolicy.calc_priority", plan_prefill_pass, HookType.AROUND),
        (
            f"{policy}.SchedulePolicy.shortest_prefill_chunk_limit",
            srpt_chunk_limit,
            HookType.AROUND,
        ),
        (
            f"{scheduler}._prefill_admission_candidates",
            srpt_candidates,
            HookType.AROUND,
        ),
        (
            f"{scheduler}._get_new_batch_prefill_raw",
            account_prefill_pass,
            HookType.AROUND,
        ),
    ]
