# SPDX-License-Identifier: Apache-2.0
"""Per-request host stage timestamps (SGLANG_TPU_STAGE_TIMER, sglang_tpu/stage_timer.py).

Why: a request's time from its HTTP body to its first prefill window grows
     with the prompt (about 0.26 ms a thousand tokens on K3 AgentX), and the
     server logs nothing between the two; the stages need timestamps to be
     attributed.
How: only with SGLANG_TPU_STAGE_TIMER set (otherwise none of these hooks is
     registered). BEFORE http_server.launch_server adds an ASGI middleware
     (the body's last chunk); BEFORE OpenAIServingChat.handle_request and
     AFTER ._process_messages stamp the HTTP request; BEFORE
     TokenizedGenerateReqInput.wrap_pickle_fields stamps the send and hangs
     the stamps on its time_stats, whose pickled state (AROUND
     ReqTimeStatsBase.__getstate__ / __setstate__) carries them; BEFORE
     Scheduler.handle_generate_request, AFTER Req.__init__,
     Req.init_next_round_input, ScheduleBatch.init_new and
     ScheduleBatch.prepare_for_extend stamp the scheduler stages. The K3
     worker and prefill program stamp the page starts and the dispatch
     themselves, and TP0 logs the line.
Upstream seam issue: not filed (sglang's request time stats keep per-process
     perf_counter times only).
Remove when: sglang records these stages with comparable clocks.
"""

from __future__ import annotations

from typing import Any

from sglang_tpu import stage_timer


def add_stage_middleware(*args, **kwargs) -> None:
    """BEFORE http_server.launch_server."""
    from sglang.srt.entrypoints import http_server

    app = http_server.app
    if not getattr(app.state, "k3_stage_timer", False):
        app.add_middleware(stage_timer.StageTimerMiddleware)
        app.state.k3_stage_timer = True


def stamp_parsed(*args, **kwargs) -> None:
    """BEFORE OpenAIServingChat.handle_request."""
    found = stage_timer.current()
    if found is not None:
        found.setdefault("parsed", stage_timer.now())


def stamp_rendered(result: Any, *args, **kwargs) -> Any:
    """AFTER OpenAIServingChat._process_messages."""
    found = stage_timer.current()
    if found is not None:
        found.setdefault("rendered", stage_timer.now())
    return result


def stamp_sent(obj: Any, *args, **kwargs) -> None:
    """BEFORE TokenizedGenerateReqInput.wrap_pickle_fields."""
    found = stage_timer.current()
    time_stats = getattr(obj, "time_stats", None)
    if found is None or time_stats is None:
        return None
    found.setdefault("sent", stage_timer.now())
    try:
        setattr(time_stats, stage_timer.CARRY_ATTR, dict(found))
    except (AttributeError, TypeError):
        pass
    return None


def carry_getstate(original, time_stats: Any, *args, **kwargs):
    """AROUND ReqTimeStatsBase.__getstate__."""
    state = original(time_stats, *args, **kwargs)
    carried = getattr(time_stats, stage_timer.CARRY_ATTR, None)
    if carried and isinstance(state, dict):
        state = dict(state)
        state[stage_timer.CARRY_ATTR] = dict(carried)
    return state


def carry_setstate(original, time_stats: Any, state: Any, *args, **kwargs):
    """AROUND ReqTimeStatsBase.__setstate__."""
    carried = None
    if isinstance(state, dict) and stage_timer.CARRY_ATTR in state:
        state = dict(state)
        carried = state.pop(stage_timer.CARRY_ATTR)
    result = original(time_stats, state, *args, **kwargs)
    if carried:
        setattr(time_stats, stage_timer.CARRY_ATTR, carried)
    return result


def stamp_sched_recv(scheduler: Any, recv_req: Any, *args, **kwargs) -> None:
    """BEFORE Scheduler.handle_generate_request."""
    stage_timer.mark(getattr(recv_req, "rid", None), "sched_recv")
    return None


def adopt_carried(result: Any, req: Any, *args, **kwargs) -> Any:
    """AFTER Req.__init__: the HTTP stages its time_stats carried."""
    carried = getattr(kwargs.get("time_stats"), stage_timer.CARRY_ATTR, None)
    stage_timer.adopt(getattr(req, "rid", None), carried)
    return result


def stamp_prefix_match(result: Any, req: Any, *args, **kwargs) -> Any:
    """AFTER Req.init_next_round_input."""
    stage_timer.mark(getattr(req, "rid", None), "prefix_match")
    return result


def stamp_admitted(batch: Any, *args, **kwargs) -> Any:
    """AFTER ScheduleBatch.init_new."""
    for req in getattr(batch, "reqs", None) or ():
        stage_timer.mark(req.rid, "admitted")
    return batch


def stamp_req_to_token(result: Any, batch: Any, *args, **kwargs) -> Any:
    """AFTER ScheduleBatch.prepare_for_extend."""
    for req in getattr(batch, "reqs", None) or ():
        stage_timer.mark(req.rid, "r2t")
    return result


def hook_specs() -> list[tuple]:
    if not stage_timer.ON:
        return []
    from sglang.srt.plugins.hook_registry import HookType

    chat = "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat"
    stats = "sglang.srt.observability.req_time_stats.ReqTimeStatsBase"
    batch = "sglang.srt.managers.schedule_batch"
    return [
        (
            "sglang.srt.entrypoints.http_server.launch_server",
            add_stage_middleware,
            HookType.BEFORE,
        ),
        (f"{chat}.handle_request", stamp_parsed, HookType.BEFORE),
        (f"{chat}._process_messages", stamp_rendered, HookType.AFTER),
        (
            "sglang.srt.managers.io_struct.TokenizedGenerateReqInput.wrap_pickle_fields",
            stamp_sent,
            HookType.BEFORE,
        ),
        (f"{stats}.__getstate__", carry_getstate, HookType.AROUND),
        (f"{stats}.__setstate__", carry_setstate, HookType.AROUND),
        (
            "sglang.srt.managers.scheduler.Scheduler.handle_generate_request",
            stamp_sched_recv,
            HookType.BEFORE,
        ),
        (f"{batch}.Req.__init__", adopt_carried, HookType.AFTER),
        (f"{batch}.Req.init_next_round_input", stamp_prefix_match, HookType.AFTER),
        (f"{batch}.ScheduleBatch.init_new", stamp_admitted, HookType.AFTER),
        (
            f"{batch}.ScheduleBatch.prepare_for_extend",
            stamp_req_to_token,
            HookType.AFTER,
        ),
    ]
