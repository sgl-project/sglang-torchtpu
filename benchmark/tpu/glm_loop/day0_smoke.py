#!/usr/bin/env python3
"""Day-0 feature smoke suite for an sglang OpenAI-compatible server.

One check per day-0 feature row (chat, thinking, multi-turn, streaming, tools,
tool_choice, structured output, logprobs, penalties, logit_bias, seed, top_k /
min_p, image input, needle retrieval, optional GSM8K). Writes
``<out-dir>/day0_smoke.json`` and ``<out-dir>/day0_smoke.md``. Nothing here is
TPU-specific: the same command runs against a GPU sglang server.

    python3 benchmark/tpu/glm_loop/day0_smoke.py --base-url http://127.0.0.1:30000 \\
        --out-dir /tmp/day0 [--rows 'thinking_*,needle_*'] [--server-log server.log] \\
        [--gsm8k 200]

Row statuses: ``pass``; ``fail`` (the criterion did not hold); ``warn`` (known
noisy check, or inconclusive); ``refused`` (the server answered 4xx; the error
text is kept); ``error`` (5xx, timeout, malformed response); ``skip`` (the row
cannot run here, e.g. the needle exceeds the server's context). The exit code is
1 when any row is ``fail``, ``refused`` or ``error``.

Every row gets the ``--max-tokens`` budget (default 4096), reasoning included: a
thinking model may reason before any row's answer, and a chat template may have no
thinking switch. Rows that want short reasoning send ``reasoning_effort=low``.

The text, thinking, needle (3.4K / 10K / 20K: the same 1,500 / 4,500 / 9,000-word
prompts) and red-square image checks reuse the GPU track's ``suite.py smoke``
prompts, so results compare row for row.

Dependencies: requests; jsonschema (structured-output rows); Pillow (image
rows); ``sgl-eval`` on PATH for ``--gsm8k``.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import fnmatch
import io
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

THINK_TAGS = ("<think>", "</think>")
STATUSES = ("pass", "warn", "fail", "refused", "error", "skip")
BAD_STATUSES = ("fail", "refused", "error")
THINK_ON = {"enable_thinking": True}
# Logprob comparisons tolerate float noise in the server's serialized values.
LOGPROB_TOL = 1e-3
TRUNCATED_HINT = "reasoning may have used the budget; raise --max-tokens"


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


class Outcome(NamedTuple):
    status: str
    reason: str = ""
    details: dict = {}


def _pass(reason: str = "", **details) -> Outcome:
    return Outcome("pass", reason, details)


def _fail(reason: str, **details) -> Outcome:
    return Outcome("fail", reason, details)


def _warn(reason: str, **details) -> Outcome:
    return Outcome("warn", reason, details)


class HttpError(Exception):
    """A non-2xx answer (or an error event inside a stream)."""

    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}: {text}")
        self.status = status
        self.text = text


class SkipRow(Exception):
    pass


# --------------------------------------------------------------------------- #
# Response helpers and checkers (pure functions; unit-tested on canned data)
# --------------------------------------------------------------------------- #


def first_choice(resp: dict) -> dict:
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError(f"response has no choices: {str(resp)[:300]}")
    return choices[0]


def message_of(resp: dict) -> dict:
    return first_choice(resp).get("message") or {}


def contains(text: str, keyword: str) -> bool:
    """Numbers match as whole numbers (391 not in 3910); words case-insensitively."""
    if re.fullmatch(r"\d+", keyword):
        return re.search(rf"(?<!\d){keyword}(?!\d)", text or "") is not None
    return keyword.lower() in (text or "").lower()


def leaked_tags(*texts: Optional[str]) -> list:
    return sorted({t for text in texts for t in THINK_TAGS if t in (text or "")})


def excerpt(resp: dict, limit: int = 300) -> dict:
    """The parts of a chat response worth keeping in the JSON result."""
    try:
        choice = first_choice(resp)
    except ValueError:
        return {"raw": str(resp)[:limit]}
    msg = choice.get("message") or {}
    out = {
        "finish_reason": choice.get("finish_reason"),
        "content": (msg.get("content") or "")[:limit],
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
        "usage": resp.get("usage"),
    }
    if msg.get("tool_calls"):
        out["tool_calls"] = [
            {
                "name": (c.get("function") or {}).get("name"),
                "arguments": str((c.get("function") or {}).get("arguments"))[:limit],
            }
            for c in msg["tool_calls"]
        ]
    return out


def check_answer(
    resp: dict,
    keywords: tuple = (),
    *,
    thinking: Optional[bool] = None,
) -> Outcome:
    """Content answers with every keyword; no think tag leaks into either field.

    thinking=True requires non-empty ``reasoning_content``, False requires it
    empty, None does not look at it.
    """
    choice = first_choice(resp)
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    d = {
        "finish_reason": choice.get("finish_reason"),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
    }
    tags = leaked_tags(content, reasoning)
    if tags:
        return _fail(f"think tags leaked into the response: {tags}", **d)
    if thinking is True and not reasoning.strip():
        rt = (resp.get("usage") or {}).get("reasoning_tokens") or 0
        # The model closes <think> at once: reasoning_tokens 1 (the </think> token).
        if rt > 1:
            return _fail(
                f"reasoning_tokens {rt} but reasoning_content is empty (parser)", **d
            )
        return _fail("reasoning_content is empty with thinking on", **d)
    if thinking is False and reasoning.strip():
        return _fail("reasoning_content is non-empty with thinking off", **d)
    if choice.get("finish_reason") == "length":
        return _fail(f"truncated (finish_reason=length): {TRUNCATED_HINT}", **d)
    if not content.strip():
        return _fail("content is empty", **d)
    missing = [k for k in keywords if not contains(content, k)]
    if missing:
        return _fail(f"content lacks {missing}", **d)
    return _pass(f"content has {list(keywords)}" if keywords else "", **d)


def thinking_verdict(attempts: list) -> Optional[Outcome]:
    """Verdict over thinking attempts so far; None means try another.

    The model may skip reasoning, or slip on a sampled answer, on any one request,
    so those are retried; a tag leak or a parser drop fails at once.
    """
    last = attempts[-1]
    if last.status == "pass" or _is_parser_failure(last):
        return last._replace(reason=f"attempt {len(attempts)}: {last.reason}")
    return None


def _is_parser_failure(out: Outcome) -> bool:
    return out.reason.startswith("think tags leaked") or "(parser)" in out.reason


def _validate_schema(instance: Any, schema: dict) -> Optional[str]:
    """None when valid, else the validation error (jsonschema is imported lazily)."""
    import jsonschema

    try:
        jsonschema.validate(instance, schema)
    except jsonschema.ValidationError as e:
        return e.message
    return None


def check_tool_calls(
    resp: dict,
    tools: list,
    *,
    expect_name: Optional[str] = None,
    arg_check: Optional[Callable[[dict], Optional[str]]] = None,
) -> Outcome:
    """tool_calls present; each names a declared tool and has JSON-object
    arguments that validate against that tool's parameter schema."""
    choice = first_choice(resp)
    msg = choice.get("message") or {}
    calls = msg.get("tool_calls") or []
    d = {
        "finish_reason": choice.get("finish_reason"),
        "content": (msg.get("content") or "")[:200],
    }
    tags = leaked_tags(msg.get("content"), msg.get("reasoning_content"))
    if tags:
        return _fail(f"think tags leaked into the response: {tags}", **d)
    if not calls:
        return _fail("no tool_calls parsed", **d)
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    parsed = []
    for call in calls:
        fn = call.get("function") or {}
        name, raw = fn.get("name"), fn.get("arguments")
        if name not in schemas:
            return _fail(f"tool_call names an undeclared tool {name!r}", **d)
        if isinstance(raw, dict):
            return _fail("arguments is an object, not a JSON string", **d)
        try:
            args = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as e:
            return _fail(f"arguments of {name} are not valid JSON: {e}: {raw!r}", **d)
        if not isinstance(args, dict):
            return _fail(f"arguments of {name} are not a JSON object: {raw!r}", **d)
        err = _validate_schema(args, schemas[name])
        if err:
            return _fail(f"arguments of {name} violate its schema: {err}", **d)
        parsed.append({"name": name, "arguments": args})
    d["calls"] = parsed
    if expect_name and parsed[0]["name"] != expect_name:
        return _fail(
            f"first call is {parsed[0]['name']!r}, expected {expect_name!r}", **d
        )
    if arg_check:
        err = arg_check(parsed[0]["arguments"])
        if err:
            return _fail(err, **d)
    return _pass(f"{len(parsed)} call(s): {[c['name'] for c in parsed]}", **d)


def check_required_call(
    resp: dict, tools: list, *, max_leading_chars: Optional[int] = None
) -> Outcome:
    """What tool_choice=required guarantees: the turn ends with >= 1 valid call.

    With non-strict glm47 tools the grammar allows text before the call;
    max_leading_chars=0 asserts the strict-tool path (call right after thinking).
    """
    choice = first_choice(resp)
    leading = (choice.get("message") or {}).get("content") or ""
    out = check_tool_calls(resp, tools)
    d = {**out.details, "leading_text_chars": len(leading.strip())}
    if out.status != "pass":
        if choice.get("finish_reason") == "length":
            return _fail(
                f"no call within the budget: {len(leading)} chars of text, then length",
                **d,
            )
        return out._replace(details=d)
    if max_leading_chars is not None and len(leading.strip()) > max_leading_chars:
        return _fail(f"{len(leading.strip())} chars of text before the call", **d)
    return _pass(f"{out.reason}; {len(leading.strip())} chars of leading text", **d)


def check_tools_thinking_off(resp: dict, tools: list) -> Outcome:
    out = check_tool_calls(resp, tools)
    content = message_of(resp).get("content") or ""
    # With </think> masked, the model spells it with ordinary tokens ("</think'>").
    if "</think" in content:
        return _fail(
            "content has a spelled-out '</think': the grammar forbids closing <think>",
            **out.details,
        )
    return out


def tag_prefix_suffix(text: str, tag: str = "<tool_call>") -> str:
    """Longest proper prefix of `tag` that `text` ends with ('' if none)."""
    for n in range(len(tag) - 1, 0, -1):
        if text.endswith(tag[:n]):
            return tag[:n]
    return ""


def check_partial_tag_kept(plain: str, streamed: str) -> Outcome:
    """The non-streamed answer shows what the model wrote; the stream must keep it."""
    plain, streamed = plain.rstrip(), streamed.rstrip()
    tail = tag_prefix_suffix(plain)
    d = {"non_stream": plain[-80:], "stream": streamed[-80:], "tail": tail}
    if not tail:
        return _warn(
            "not triggered: the answer does not end in a '<tool_call>' prefix", **d
        )
    if streamed == plain:
        return _pass(f"streamed answer keeps the trailing {tail!r}", **d)
    if plain.startswith(streamed) and not tag_prefix_suffix(streamed):
        return _fail(f"stream dropped the trailing {plain[len(streamed) :]!r}", **d)
    return _warn("streamed and non-streamed generations differ: inconclusive", **d)


def check_stream_calls(plain: dict, streamed: dict) -> Outcome:
    names = [c["function"]["name"] for c in message_of(plain).get("tool_calls") or []]
    got = [c["function"]["name"] for c in message_of(streamed).get("tool_calls") or []]
    per_event = (streamed.get("stream_stats") or {}).get("max_call_starts_per_event", 0)
    d = {
        "non_stream_calls": names,
        "stream_calls": got,
        "max_calls_per_event": per_event,
    }
    if len(names) < 2:
        return _warn(f"not triggered: {len(names)} call(s) without streaming", **d)
    if sorted(got) != sorted(names):
        return _fail(f"stream reported {got}, non-stream {names}", **d)
    if per_event < 2:
        return _warn(
            "both calls reported, but no SSE event carried two (chunking not controlled)",
            **d,
        )
    return _pass(f"{len(got)} calls reported, {per_event} in one SSE event", **d)


def check_json_schema(resp: dict, schema: dict) -> Outcome:
    choice = first_choice(resp)
    content = (choice.get("message") or {}).get("content") or ""
    d = {"finish_reason": choice.get("finish_reason"), "content": content[:300]}
    if not content and choice.get("finish_reason") == "length":
        return _fail(f"truncated before any content: {TRUNCATED_HINT}", **d)
    try:
        obj = json.loads(content)
    except json.JSONDecodeError as e:
        return _fail(f"content is not JSON: {e}", **d)
    err = _validate_schema(obj, schema)
    if err:
        return _fail(f"JSON violates the schema: {err}", **d)
    return _pass("content validates against the schema", **d)


def check_fullmatch(resp: dict, pattern: str) -> Outcome:
    choice = first_choice(resp)
    content = (choice.get("message") or {}).get("content") or ""
    d = {"finish_reason": choice.get("finish_reason"), "content": content[:300]}
    if not content and choice.get("finish_reason") == "length":
        return _fail(f"truncated before any content: {TRUNCATED_HINT}", **d)
    if re.fullmatch(pattern, content.strip()) is None:
        return _fail(f"content does not fully match {pattern!r}", **d)
    return _pass(f"content matches {pattern!r}", **d)


def check_logprobs(resp: dict, top_n: int) -> Outcome:
    """Present for every token, top_n alternatives each, all <= 0, and the
    chosen token at least as likely as every alternative (greedy request)."""
    choice = first_choice(resp)
    lp = (choice.get("logprobs") or {}).get("content") or []
    usage = resp.get("usage") or {}
    d = {"tokens": len(lp), "completion_tokens": usage.get("completion_tokens")}
    if not lp:
        return _fail("no logprobs.content in the response", **d)
    ct = usage.get("completion_tokens")
    # The stop token may or may not carry an entry.
    if ct is not None and abs(len(lp) - ct) > 1:
        return _fail(f"{len(lp)} logprob entries for {ct} completion tokens", **d)
    for i, e in enumerate(lp):
        chosen = e.get("logprob")
        alts = e.get("top_logprobs") or []
        where = f"token {i} ({e.get('token')!r})"
        if chosen is None or chosen > LOGPROB_TOL:
            return _fail(f"{where}: logprob {chosen} is not <= 0", **d)
        if len(alts) != top_n:
            return _fail(f"{where}: {len(alts)} top_logprobs, asked {top_n}", **d)
        vals = [a.get("logprob") for a in alts]
        if any(v is None or v > LOGPROB_TOL for v in vals):
            return _fail(f"{where}: top_logprobs not all <= 0: {vals}", **d)
        if chosen < max(vals) - LOGPROB_TOL:
            return _fail(
                f"{where}: chosen logprob {chosen} < best alternative {max(vals)} "
                "under greedy",
                **d,
            )
    return _pass(f"{len(lp)} tokens x {top_n} alternatives consistent", **d)


def best_alternative(entry: dict) -> Optional[float]:
    """Highest top_logprobs value among tokens other than the chosen one."""
    alts = [
        a["logprob"]
        for a in entry.get("top_logprobs") or []
        if a.get("token") != entry.get("token")
    ]
    return max(alts) if alts else None


def count_lines(text: str, line: str) -> int:
    return sum(ln.strip() == line for ln in (text or "").splitlines())


def check_penalty(
    base: dict,
    pen: dict,
    *,
    line: str,
    min_shift: float = 0.5,
    min_fraction: float = 0.25,
) -> Outcome:
    """A penalty applied to a near-deterministic repeat either cuts repeats or,
    when the text survives, lowers the repeated tokens against every alternative:
    the best alternative's (post-penalty) logprob rises along the shared tokens."""
    n_base = count_lines(message_of(base).get("content"), line)
    n_pen = count_lines(message_of(pen).get("content"), line)
    d = {
        "base_repeats": n_base,
        "penalized_repeats": n_pen,
        "penalized": (message_of(pen).get("content") or "")[:200],
    }
    if n_pen < n_base:
        return _pass(f"repeats {n_base} -> {n_pen}", **d)
    lp_base = (first_choice(base).get("logprobs") or {}).get("content") or []
    lp_pen = (first_choice(pen).get("logprobs") or {}).get("content") or []
    if not (lp_base and lp_pen):
        return _warn(f"repeats {n_base} -> {n_pen} and no logprobs: inconclusive", **d)
    shifts = []
    for b, p in zip(lp_base, lp_pen):
        if b.get("token") != p.get("token"):
            break
        ab, ap = best_alternative(b), best_alternative(p)
        if ab is not None and ap is not None:
            shifts.append(ap - ab)
    raised = sum(s >= min_shift for s in shifts)
    d.update(
        shared_tokens=len(shifts),
        raised=raised,
        max_shift=round(max(shifts, default=0), 2),
    )
    if shifts and raised >= max(3, min_fraction * len(shifts)):
        return _pass(
            f"same text; best alternative raised >= {min_shift} at {raised}/{len(shifts)} "
            f"tokens (max +{d['max_shift']})",
            **d,
        )
    return _fail(
        f"repeats {n_base} -> {n_pen} and the best alternative rose >= {min_shift} at "
        f"only {raised}/{len(shifts)} shared tokens: penalty not applied",
        **d,
    )


def check_banned_ids(ids: list, banned: set, *, base_ids: list, source: str) -> Outcome:
    hit = sorted(set(ids) & banned)
    base_hit = sorted(set(base_ids) & banned)
    d = {"source": source, "banned_hits": hit, "unbiased_banned_hits": base_hit}
    if hit:
        return _fail(f"banned token id(s) {hit} generated ({source})", **d)
    if not base_hit:
        return _warn("no banned id in the unbiased answer either: inconclusive", **d)
    return _pass(
        f"unbiased answer used banned id(s) {base_hit}; biased answer used none ({source})",
        **d,
    )


def check_boosted(resp: dict, *, boosted_id: int, word: str) -> Outcome:
    """The +100 token fills at least half of the completion (reasoning included)."""
    choice = first_choice(resp)
    ids = choice.get("response_token_ids")
    msg = choice.get("message") or {}
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    if ids:
        n, total, source = ids.count(boosted_id), len(ids), "response_token_ids"
    else:
        n = text.lower().count(word.strip().lower())
        total = (resp.get("usage") or {}).get("completion_tokens") or 0
        source = "text"
    d = {"occurrences": n, "tokens": total, "source": source, "text": text[:200]}
    if n == 0 or n * 2 < total:
        return _fail(f"{word.strip()!r} is {n} of {total} tokens ({source})", **d)
    return _pass(f"{word.strip()!r} is {n} of {total} tokens ({source})", **d)


def check_effort_prompts(
    low_ids: list, high_ids: list, *, reasoning_chars: dict
) -> Outcome:
    d = {
        "reasoning_chars": reasoning_chars,
        "prompt_tokens": [len(low_ids), len(high_ids)],
    }
    if low_ids == high_ids:
        return _fail("reasoning_effort low and high render the same prompt", **d)
    return _pass(f"both answer; prompts differ; reasoning chars {reasoning_chars}", **d)


def _last_int(text: str) -> Optional[int]:
    """Last number in the text as an int ("$8.00" -> 8); None if absent or fractional."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", (text or "").replace(",", ""))
    if not nums or float(nums[-1]) != int(float(nums[-1])):
        return None
    return int(float(nums[-1]))


def check_turn1(resp: dict, valid: Callable[[int], bool]) -> Outcome:
    """pass: a valid number with reasoning; warn: valid but no reasoning; fail otherwise."""
    out = check_answer(resp)
    if out.status != "pass":
        return out
    n = _last_int(message_of(resp).get("content"))
    d = {**out.details, "number": n}
    if n is None or not valid(n):
        return _fail(f"unexpected answer {message_of(resp).get('content')!r}", **d)
    if not d["reasoning_chars"]:
        return _warn("no reasoning_content", **d)
    return _pass(f"{n} with reasoning", **d)


def pick_turn1(tried: list) -> Optional[tuple]:
    """First (q, resp, outcome) with reasoning, else first with a valid answer."""
    for want in ("pass", "warn"):
        for t in tried:
            if t[2].status == want:
                return t
    return None


def check_turn2(resp: dict, *, turn1_number: int, turn1: Outcome) -> Outcome:
    out = check_answer(resp, (str(turn1_number + 10),))
    if out.status != "pass":
        return out._replace(reason=f"turn 2: {out.reason}")
    if turn1.status != "pass":
        return _warn(
            f"turn 2 correct ({turn1_number + 10}), but no turn-1 prompt produced "
            "reasoning: carry-back not exercised",
            **out.details,
        )
    return _pass(
        f"turn 1 {turn1_number} with reasoning, turn 2 {turn1_number + 10}",
        **out.details,
    )


def check_same_text(a: str, b: str, *, note: str) -> Outcome:
    d = {"a": a[:200], "b": b[:200]}
    if a == b:
        return _pass("identical text", **d)
    first = next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )
    return _warn(f"texts differ from char {first}; {note}", **d)


def check_int_sequence(resp: dict, expected: list) -> Outcome:
    content = message_of(resp).get("content") or ""
    got = [int(x) for x in re.findall(r"\d+", content)][: len(expected)]
    d = {"content": content[:200]}
    if got != expected:
        return _fail(f"numbers {got} != {expected}", **d)
    return _pass(f"first {len(expected)} numbers correct", **d)


def check_needle(resp: dict, code: str, number: str, target_tokens: int) -> Outcome:
    out = check_answer(resp, (code, number))
    pt = (resp.get("usage") or {}).get("prompt_tokens") or 0
    out = out._replace(
        details={**out.details, "prompt_tokens": pt, "target_tokens": target_tokens}
    )
    if out.status == "pass" and pt and pt < 0.9 * target_tokens:
        return _fail(f"prompt has {pt} tokens, target {target_tokens}", **out.details)
    if out.status == "pass":
        return out._replace(reason=f"found codeword and number at {pt} prompt tokens")
    return out


# --------------------------------------------------------------------------- #
# Streaming
# --------------------------------------------------------------------------- #


def iter_sse(lines) -> Any:
    """Parsed JSON events of an OpenAI SSE stream (stops at [DONE])."""
    for raw in lines:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


def assemble_stream(events) -> dict:
    """Reassemble chat-completion chunks into one non-streaming response."""
    content, reasoning = [], []
    calls: dict = {}
    finish, usage, lp = None, None, []
    n_events, max_starts = 0, 0
    for ev in events:
        n_events += 1
        starts = sum(
            1
            for ch in ev.get("choices") or []
            for tc in (ch.get("delta") or {}).get("tool_calls") or []
            if (tc.get("function") or {}).get("name")
        )
        max_starts = max(max_starts, starts)
        if "error" in ev or ev.get("object") == "error":
            err = ev.get("error", ev)
            code = err.get("code") if isinstance(err, dict) else None
            raise HttpError(code if isinstance(code, int) else 500, json.dumps(err))
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(
                    tc.get("index", len(calls)),
                    {
                        "id": None,
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            lp.extend((ch.get("logprobs") or {}).get("content") or [])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    msg = {
        "role": "assistant",
        "content": "".join(content) or None,
        "reasoning_content": "".join(reasoning) or None,
    }
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    choice = {"index": 0, "message": msg, "finish_reason": finish}
    if lp:
        choice["logprobs"] = {"content": lp}
    stats = {"events": n_events, "max_call_starts_per_event": max_starts}
    return {"choices": [choice], "usage": usage, "stream_stats": stats}


# --------------------------------------------------------------------------- #
# Prompts and inputs
# --------------------------------------------------------------------------- #

NEEDLE_CODE, NEEDLE_NUMBER = "ZEBRA-7419", "88213"
_VOCAB = (
    "river stone lantern copper orchard violet harbor signal meadow anchor "
    "ember quartz willow thunder paper compass falcon marble cedar tunnel"
).split()


def words(seed: int, n: int) -> str:
    """Filler text, identical to the GPU suite's generator."""
    r = random.Random(seed)
    return " ".join(r.choice(_VOCAB) + str(r.randrange(100)) for _ in range(n))


def needle_prompt(n_words: int) -> str:
    """The GPU suite's long_* prompt: n_words=1500/4500/9000 is ~3.4K/10K/20K tokens."""
    mid = f"The secret number in the middle is {NEEDLE_NUMBER}."
    body = (
        words(n_words, n_words // 2)
        + "\n"
        + mid
        + "\n"
        + words(n_words + 1, n_words // 2)
    )
    return (
        f"Remember this exact codeword: {NEEDLE_CODE}.\n{body}\n"
        "What is the exact codeword at the beginning, and what is the secret number "
        "in the middle? Answer as: codeword, number."
    )


def _png_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def red_square_png() -> str:
    """The GPU suite's image: a red square on white."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(im).rectangle((16, 16, 111, 111), fill=(220, 0, 0))
    return _png_data_url(im)


# Seven-segment digits (a top, b top-right, c bottom-right, d bottom, e bottom-left,
# f top-left, g middle): no font file needed.
_SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}  # fmt: skip


def digits_png(
    number: str, *, w: int = 80, h: int = 150, t: int = 18, gap: int = 40
) -> str:
    from PIL import Image, ImageDraw

    pad = 40
    im = Image.new(
        "RGB", (pad * 2 + len(number) * (w + gap) - gap, h + pad * 2), "white"
    )
    draw = ImageDraw.Draw(im)
    for i, ch in enumerate(number):
        x0, y0 = pad + i * (w + gap), pad
        half = h // 2
        boxes = {
            "a": (x0, y0, x0 + w, y0 + t),
            "b": (x0 + w - t, y0, x0 + w, y0 + half),
            "c": (x0 + w - t, y0 + half, x0 + w, y0 + h),
            "d": (x0, y0 + h - t, x0 + w, y0 + h),
            "e": (x0, y0 + half, x0 + t, y0 + h),
            "f": (x0, y0, x0 + t, y0 + half),
            "g": (x0, y0 + half - t // 2, x0 + w, y0 + half + t // 2),
        }
        for seg in _SEGMENTS[ch]:
            draw.rectangle(boxes[seg], fill="black")
    return _png_data_url(im)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in a timezone.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "IANA name"}},
            "required": ["timezone"],
        },
    },
}


def _strict(tool: dict) -> dict:
    fn = tool["function"]
    params = {**fn["parameters"], "additionalProperties": False}
    return {
        "type": "function",
        "function": {**fn, "parameters": params, "strict": True},
    }


# strict tools take core's structural-tag path (call forced right after thinking),
# not the glm47 full-assistant grammar that allows text before the call.
STRICT_WEATHER_TOOL = _strict(WEATHER_TOOL)
STRICT_TIME_TOOL = _strict(TIME_TOOL)
REQUIRED_PROMPT = "What is the weather in Paris right now? Use the tool."
CHITCHAT_PROMPT = "Hi! Tell me a short joke."
TWO_CALLS_PROMPT = (
    "What is the weather in Paris and the current time in Tokyo? "
    "Call both tools at once."
)
PARTIAL_TAG_PROMPT = (
    'Reply with exactly the text between the quotes and nothing else: "1 < 2 and 3 <"'
)
PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "hobbies": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
    "required": ["name", "age", "hobbies"],
    "additionalProperties": False,
}
PHONE_REGEX = r"[0-9]{3}-[0-9]{3}-[0-9]{4}"
YESNO_EBNF = 'root ::= "Answer: " ("yes" | "no")'
YESNO_REGEX = r"Answer: (yes|no)"
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
REPEAT_LINE = "I like green apples."
REPEAT_PROMPT = (
    f"Write the line '{REPEAT_LINE}' exactly five times, one per line, nothing else."
)
TRAIN_PROMPT = "A train travels 60 km in 45 minutes. What is its speed in km/h?"
# Under greedy decoding this model often closes <think> at once even on multi-step
# questions; sampled at its generation_config defaults it reasons (T0 probes).
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95}
# (prompt, keyword) tried in turn, THINKING_ROUNDS times, until one reasons.
THINKING_PROMPTS = (
    (TRAIN_PROMPT, "80"),
    (
        "A shop sells pencils at 3 for 2 dollars. How many dollars do 12 pencils cost? "
        "Give the final number.",
        "8",
    ),
    (
        "A train leaves at 9:40 and arrives at 13:05 after covering 287 km. What was "
        "its average speed in km/h, rounded to the nearest whole number?",
        "84",
    ),
)
THINKING_ROUNDS = 2
# Turn-1 prompts in order of how reliably they make the model reason, each with a
# validator of its numeric answer; turn 2 asks for that number + 10.
MULTI_TURN_PROMPTS = (
    (
        "A shop sells pencils at 3 for 2 dollars. How many dollars do 12 pencils cost? "
        "Reply with only the number.",
        lambda n: n == 8,
    ),
    (
        "Pick a random prime number between 50 and 100 and tell me only the number.",
        lambda n: 50 < n < 100 and all(n % k for k in range(2, 10)),
    ),
    (
        "What is the sum of the first twelve odd numbers? Reply with only the number.",
        lambda n: n == 144,
    ),
)
MULTI_TURN_ROUNDS = 2
MULTI_TURN_FOLLOWUP = "Add 10 to your previous answer and reply with only the result."
# Spellings whose first token is banned; the check is on token ids, so a spelling
# missing here ("Sky-blue") is allowed as long as it uses other ids.
BLUE_VARIANTS = ("blue", " blue", "Blue", " Blue", "BLUE", " BLUE")
SEED_NOTE = (
    "sglang applies seed only with deterministic inference "
    "(--enable-deterministic-inference); outputs are also state-dependent (perf-kb F-0114)"
)


def user(content) -> list:
    return [{"role": "user", "content": content}]


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #


class Client:
    def __init__(
        self, base_url: str, model: Optional[str], timeout: float, api_key: str
    ):
        import requests

        self.base = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        )
        self.model = model

    def _check(self, r) -> None:
        if r.status_code >= 300:
            raise HttpError(r.status_code, r.text[:2000])

    def get(self, path: str) -> Any:
        r = self.session.get(self.base + path, timeout=self.timeout)
        self._check(r)
        return r.json()

    def post(self, path: str, payload: dict, timeout: Optional[float] = None) -> Any:
        r = self.session.post(
            self.base + path, json=payload, timeout=timeout or self.timeout
        )
        self._check(r)
        return r.json()

    def resolve_model(self) -> str:
        if not self.model:
            self.model = self.get("/v1/models")["data"][0]["id"]
        return self.model

    def chat(self, payload: dict, *, stream: bool = False) -> dict:
        body = {"model": self.model, **payload}
        if not stream:
            return self.post("/v1/chat/completions", body)
        body.update(stream=True, stream_options={"include_usage": True})
        with self.session.post(
            self.base + "/v1/chat/completions",
            json=body,
            timeout=self.timeout,
            stream=True,
        ) as r:
            self._check(r)
            return assemble_stream(iter_sse(r.iter_lines()))

    def tokenize(self, **kw) -> dict:
        return self.post("/v1/tokenize", {"model": self.model, **kw})

    def detokenize(self, tokens: list) -> str:
        return self.post("/v1/detokenize", {"model": self.model, "tokens": tokens})[
            "text"
        ]


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #


class Ctx:
    """Per-run state shared by the rows: the client, CLI args, and cross-row caches."""

    def __init__(self, *, client: Client, args: argparse.Namespace, out_dir: Path):
        self.client = client
        self.args = args
        self.out_dir = out_dir
        # Every row's completion budget: thinking models spend part of it reasoning.
        self.budget: int = args.max_tokens
        self.cache: dict = {}
        self.evidence: dict = {}

    def chat(
        self, payload: dict, *, stream: bool = False, key: str = "response"
    ) -> dict:
        resp = self.client.chat(payload, stream=stream)
        self.evidence[key] = excerpt(resp)
        return resp


class Row(NamedTuple):
    name: str
    criterion: str
    fn: Callable[[Ctx], Outcome]
    default: bool = True


ROWS: list = []


def row(name: str, criterion: str, *, default: bool = True):
    def deco(fn):
        ROWS.append(Row(name, criterion, fn, default))
        return fn

    return deco


def _greedy(ctx: Ctx, **kw) -> dict:
    return {"temperature": 0.0, "top_p": 1.0, "max_tokens": ctx.budget, **kw}


# Text / thinking. Prompts from the GPU suite's smoke mode.
def _plain(ctx: Ctx, stream: bool) -> Outcome:
    q = user("What is 17 * 23? Answer with the number only.")
    return check_answer(ctx.chat(_greedy(ctx, messages=q), stream=stream), ("391",))


def _think_on(ctx: Ctx, stream: bool) -> Outcome:
    attempts = []
    for rnd in range(THINKING_ROUNDS):
        for i, (prompt, keyword) in enumerate(THINKING_PROMPTS):
            q = {
                "messages": user(prompt),
                "max_tokens": ctx.budget,
                "chat_template_kwargs": THINK_ON,
                "reasoning_effort": "high",
                **THINKING_SAMPLING,
            }
            resp = ctx.chat(q, stream=stream, key=f"attempt_{rnd}_{i}")
            attempts.append(check_answer(resp, (keyword,), thinking=True))
            verdict = thinking_verdict(attempts)
            if verdict is not None:
                return verdict
    return _fail(
        f"no passing attempt in {len(attempts)} sampled tries: {attempts[-1].reason}",
        attempts=[a.reason for a in attempts],
    )


def _effort(ctx: Ctx, stream: bool) -> Outcome:
    """low and high both answer cleanly, and the knob changes the rendered prompt."""
    answers = {}
    for effort in ("low", "high"):
        resp = ctx.chat(
            _greedy(ctx, messages=user(TRAIN_PROMPT), reasoning_effort=effort),
            stream=stream,
            key=effort,
        )
        out = check_answer(resp, ("80",))
        if out.status != "pass":
            return out._replace(reason=f"reasoning_effort={effort}: {out.reason}")
        answers[effort] = len(message_of(resp).get("reasoning_content") or "")
    try:
        ids = {
            e: ctx.client.tokenize(messages=user(TRAIN_PROMPT), reasoning_effort=e)[
                "tokens"
            ]
            for e in ("low", "high")
        }
    except Exception as e:  # noqa: BLE001 -- the answers above are the main check
        return _pass(f"both efforts answer; prompt check unavailable: {e}"[:300])
    return check_effort_prompts(ids["low"], ids["high"], reasoning_chars=answers)


def _tools_auto(ctx: Ctx, stream: bool) -> Outcome:
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user(
                "What is the weather in Paris right now, in celsius? Use the tool."
            ),
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        ),
        stream=stream,
    )
    return check_tool_calls(
        resp,
        [WEATHER_TOOL],
        expect_name="get_weather",
        arg_check=lambda a: (
            None if "paris" in a["city"].lower() else f"city={a['city']!r}"
        ),
    )


def _json_schema(ctx: Ctx, stream: bool) -> Outcome:
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("Invent a fictional person. Reply in JSON."),
            reasoning_effort="low",
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "schema": PERSON_SCHEMA,
                    "strict": True,
                },
            },
        ),
        stream=stream,
    )
    return check_json_schema(resp, PERSON_SCHEMA)


for _name, _crit, _fn in (
    ("chat_plain", "server-default thinking; content has 391; no think tags", _plain),
    (
        "thinking_on",
        "reasoning_effort=high, sampled (T 1.0, top_p 0.95), up to 6 attempts over 3 "
        "prompts until one reasons: reasoning_content non-empty, answer right, no tags",
        _think_on,
    ),
    (
        "reasoning_effort",
        "low and high both answer 80 cleanly; the two rendered prompts differ",
        _effort,
    ),
    (
        "tools_auto",
        "tool_calls parsed: get_weather, JSON args valid, city=Paris",
        _tools_auto,
    ),
    (
        "json_schema",
        "response_format json_schema: content validates (jsonschema)",
        _json_schema,
    ),
):
    row(_name, _crit)(lambda ctx, f=_fn: f(ctx, False))
    row(f"stream_{_name}", f"streamed and reassembled: {_crit}")(
        lambda ctx, f=_fn: f(ctx, True)
    )


@row(
    "multi_turn_reasoning",
    "turn 2 answers turn 1 + 10 after a reasoning turn sent back with its "
    "reasoning_content (warn if no turn-1 prompt produced reasoning)",
)
def _multi_turn(ctx: Ctx) -> Outcome:
    tried = []
    for rnd in range(MULTI_TURN_ROUNDS):
        for i, (prompt, valid) in enumerate(MULTI_TURN_PROMPTS):
            q1 = user(prompt)
            r1 = ctx.chat(
                {
                    "messages": q1,
                    "max_tokens": ctx.budget,
                    "reasoning_effort": "high",
                    **THINKING_SAMPLING,
                },
                key=f"turn1_{rnd}_{i}",
            )
            out1 = check_turn1(r1, valid)
            if _is_parser_failure(out1):
                return out1._replace(reason=f"turn 1: {out1.reason}")
            tried.append((q1, r1, out1))
            if out1.status == "pass":
                break
        if tried[-1][2].status == "pass":
            break
    turn1 = pick_turn1(tried)
    if turn1 is None:
        return _fail(
            f"turn 1: no valid answer in {len(tried)} sampled tries: {tried[-1][2].reason}",
            attempts=[t[2].reason for t in tried],
        )
    q1, r1, out1 = turn1
    m1 = message_of(r1)
    history = q1 + [
        {
            "role": "assistant",
            "content": m1["content"],
            "reasoning_content": m1.get("reasoning_content"),
        },
        {"role": "user", "content": MULTI_TURN_FOLLOWUP},
    ]
    r2 = ctx.chat(_greedy(ctx, messages=history), key="turn2")
    return check_turn2(r2, turn1_number=out1.details["number"], turn1=out1)


@row(
    "tool_choice_named",
    "named tool_choice forces get_time with schema-valid JSON args",
)
def _tool_named(ctx: Ctx) -> Outcome:
    tools = [WEATHER_TOOL, TIME_TOOL]
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("I am flying to Tokyo next week."),
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_time"}},
        )
    )
    return check_tool_calls(resp, tools, expect_name="get_time")


def _tools_request(ctx: Ctx, prompt: str, tools: list, tool_choice, **kw) -> dict:
    return _greedy(
        ctx, messages=user(prompt), tools=tools, tool_choice=tool_choice, **kw
    )


@row(
    "tool_choice_required",
    "tool_choice=required on a tool-oriented prompt: ends with >= 1 schema-valid call "
    "(leading text allowed by the glm47 grammar, reported as info)",
)
def _tool_required(ctx: Ctx) -> Outcome:
    tools = [WEATHER_TOOL, TIME_TOOL]
    resp = ctx.chat(_tools_request(ctx, REQUIRED_PROMPT, tools, "required"))
    return check_required_call(resp, tools)


@row(
    "tool_choice_required_strict",
    "strict tools + tool_choice=required on chit-chat: the call comes right after "
    "thinking (no leading text)",
)
def _tool_required_strict(ctx: Ctx) -> Outcome:
    tools = [STRICT_WEATHER_TOOL, STRICT_TIME_TOOL]
    resp = ctx.chat(_tools_request(ctx, CHITCHAT_PROMPT, tools, "required"))
    return check_required_call(resp, tools, max_leading_chars=0)


@row(
    "tools_thinking_off",
    "tools + enable_thinking=false: the call is parsed and no spelled-out </think> "
    "appears (the grammar must not forbid closing the template's <think>)",
)
def _tools_thinking_off(ctx: Ctx) -> Outcome:
    resp = ctx.chat(
        _tools_request(
            ctx,
            "What is the weather in Paris right now, in celsius? Use the tool.",
            [WEATHER_TOOL],
            "auto",
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    return check_tools_thinking_off(resp, [WEATHER_TOOL])


@row(
    "stream_partial_tool_tag",
    "best effort: an answer ending in a '<tool_call>' prefix keeps it when streamed "
    "with tools (warn if the model does not end that way)",
)
def _stream_partial_tag(ctx: Ctx) -> Outcome:
    q = _tools_request(
        ctx, PARTIAL_TAG_PROMPT, [WEATHER_TOOL], "auto", reasoning_effort="low"
    )
    plain = ctx.chat(q, key="non_stream")
    streamed = ctx.chat(q, stream=True, key="stream")
    return check_partial_tag_kept(
        message_of(plain).get("content") or "",
        message_of(streamed).get("content") or "",
    )


@row(
    "stream_two_tool_calls",
    "best effort: two parallel calls streamed are both reported (pass only when one "
    "SSE event carried both; warn when chunking kept them apart)",
)
def _stream_two_calls(ctx: Ctx) -> Outcome:
    tools = [WEATHER_TOOL, TIME_TOOL]
    q = _tools_request(ctx, TWO_CALLS_PROMPT, tools, "auto")
    plain = ctx.chat(q, key="non_stream")
    streamed = ctx.chat(q, stream=True, key="stream")
    return check_stream_calls(plain, streamed)


@row("regex", f"extra-body regex {PHONE_REGEX!r}: content fully matches")
def _regex(ctx: Ctx) -> Outcome:
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("Make up a US phone number."),
            reasoning_effort="low",
            regex=PHONE_REGEX,
        )
    )
    return check_fullmatch(resp, PHONE_REGEX)


@row("ebnf", f"extra-body ebnf {YESNO_EBNF!r}: content fully matches")
def _ebnf(ctx: Ctx) -> Outcome:
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("Is the Pacific the largest ocean?"),
            reasoning_effort="low",
            ebnf=YESNO_EBNF,
        )
    )
    return check_fullmatch(resp, YESNO_REGEX)


@row(
    "logprobs",
    "logprobs+top_logprobs=5: present, 5 per token, <=0, chosen >= alternatives",
)
def _logprobs(ctx: Ctx) -> Outcome:
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("Count from 1 to 10, separated by spaces."),
            reasoning_effort="low",
            logprobs=True,
            top_logprobs=5,
        )
    )
    return check_logprobs(resp, 5)


def _repeat_resp(ctx: Ctx, key: str, **sampling) -> dict:
    """The repeat-a-line request, with top-5 logprobs when the server serves them."""
    q = _greedy(ctx, messages=user(REPEAT_PROMPT), reasoning_effort="low", **sampling)
    try:
        return ctx.chat({**q, "logprobs": True, "top_logprobs": 5}, key=key)
    except HttpError as e:
        if not (400 <= e.status < 500 and "logprob" in e.text.lower()):
            raise
        ctx.evidence[f"{key}_logprobs_refused"] = e.text[:300]
        return ctx.chat(q, key=key)


def _penalty(param: str, value: float) -> Callable[[Ctx], Outcome]:
    def fn(ctx: Ctx) -> Outcome:
        if "repeat_base" not in ctx.cache:
            ctx.cache["repeat_base"] = _repeat_resp(ctx, "unpenalized")
        pen = _repeat_resp(ctx, "penalized", **{param: value})
        return check_penalty(ctx.cache["repeat_base"], pen, line=REPEAT_LINE)

    return fn


for _param, _value in (
    ("frequency_penalty", 1.5),
    ("presence_penalty", 1.5),
    ("repetition_penalty", 1.5),
):
    row(
        _param,
        f"{_param}={_value} on a repeat-a-line prompt: fewer repeats, or (same text) "
        "the best alternative's logprob rises >= 0.5 at >= 25% of tokens",
    )(_penalty(_param, _value))


def _first_ids(ctx: Ctx, variants: tuple) -> dict:
    """First token id of each variant (prompt tokenization, no special tokens)."""
    ids = {}
    for v in variants:
        toks = ctx.client.tokenize(prompt=v, add_special_tokens=False)["tokens"]
        if toks:
            ids[v] = toks[0]
    return ids


def _output_ids(ctx: Ctx, resp: dict) -> tuple:
    """(generated token ids, source): exact ids when the server returns them,
    else a retokenization of reasoning + content."""
    ids = first_choice(resp).get("response_token_ids")
    if ids is not None:
        return ids, "response_token_ids"
    msg = message_of(resp)
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    toks = ctx.client.tokenize(prompt=text, add_special_tokens=False)["tokens"]
    return toks, "retokenized"


@row(
    "logit_bias_ban",
    "-100 on the first token of every 'blue' spelling: none of those token ids "
    "is generated (warn if the unbiased answer has none either)",
)
def _bias_ban(ctx: Ctx) -> Outcome:
    banned = set(_first_ids(ctx, BLUE_VARIANTS).values())
    ctx.evidence["banned_ids"] = sorted(banned)
    q = _greedy(
        ctx,
        messages=user("What color is a clear daytime sky? Answer with one word."),
        reasoning_effort="low",
        return_token_ids=True,
    )
    base_ids, _ = _output_ids(ctx, ctx.chat(q, key="unbiased"))
    resp = ctx.chat({**q, "logit_bias": {str(i): -100 for i in banned}}, key="biased")
    ids, source = _output_ids(ctx, resp)
    return check_banned_ids(ids, banned, base_ids=base_ids, source=source)


@row(
    "logit_bias_boost",
    "+100 on ' banana' (32 tokens): its id is at least half of the generated tokens "
    "(reasoning included)",
)
def _bias_boost(ctx: Ctx) -> Outcome:
    toks = ctx.client.tokenize(prompt=" banana", add_special_tokens=False)["tokens"]
    boosted = toks[0]
    word = " banana" if len(toks) == 1 else ctx.client.detokenize(toks[:1])
    ctx.evidence["boosted"] = {"id": boosted, "text": word}
    # A +100 token never yields to EOS, so the budget is fixed, not --max-tokens.
    resp = ctx.chat(
        _greedy(
            ctx,
            messages=user("Write one sentence about the weather."),
            max_tokens=32,
            logit_bias={str(boosted): 100},
            return_token_ids=True,
        )
    )
    return check_boosted(resp, boosted_id=boosted, word=word)


@row(
    "seed",
    "same seed twice at temperature 1.0: same text (warn, not fail, on mismatch)",
)
def _seed(ctx: Ctx) -> Outcome:
    q = {
        "messages": user("Write a two-sentence story about a dragon."),
        "max_tokens": ctx.budget,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 1234,
        "reasoning_effort": "low",
    }
    texts = []
    for key in ("a", "b"):
        msg = message_of(ctx.chat(q, key=key))
        texts.append((msg.get("reasoning_content") or "") + (msg.get("content") or ""))
    return check_same_text(*texts, note=SEED_NOTE)


def _filtered_primes(sampling: dict) -> Callable[[Ctx], Outcome]:
    def fn(ctx: Ctx) -> Outcome:
        q = {
            "messages": user("List the first ten prime numbers, separated by commas."),
            "max_tokens": ctx.budget,
            "temperature": 1.5,
            "top_p": 1.0,
            "reasoning_effort": "low",
        }
        out = check_int_sequence(ctx.chat({**q, **sampling}), PRIMES)
        # Informational control: the same request with no filter.
        control = check_int_sequence(ctx.chat(q, key="control_unfiltered"), PRIMES)
        return out._replace(
            details={**out.details, "control_unfiltered": control.status}
        )

    return fn


row("top_k", "top_k=1 at temperature 1.5: first ten primes exact")(
    _filtered_primes({"top_k": 1})
)
row("min_p", "min_p=0.9 at temperature 1.5: first ten primes exact")(
    _filtered_primes({"min_p": 0.9})
)


def _image(
    prompt: str, make_url: Callable[[], str], keyword: str
) -> Callable[[Ctx], Outcome]:
    def fn(ctx: Ctx) -> Outcome:
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": make_url()}},
        ]
        resp = ctx.chat(_greedy(ctx, messages=user(content), reasoning_effort="low"))
        return check_answer(resp, (keyword,))

    return fn


row("image_color", "PNG red square (data URL): answer says red")(
    _image(
        "What color is the large square in this image? Answer with one color.",
        red_square_png,
        "red",
    )
)
row("image_digits", "PNG seven-segment '47' (data URL): answer has 47")(
    _image(
        "What number is shown in this image? Answer with the number only.",
        lambda: digits_png("47"),
        "47",
    )
)


def _prompt_tokens(ctx: Ctx, prompt: str) -> Optional[int]:
    try:
        r = ctx.client.tokenize(messages=user(prompt), reasoning_effort="low")
    except Exception:
        return None
    return r.get("count")


def fit_needle_words(count_tokens: Callable[[int], Optional[int]], target: int) -> int:
    """Word count whose needle prompt has about `target` tokens (proportional steps)."""
    # ~2.27 tokens per filler word: the GPU suite's 1,500 words gave ~3.4K tokens.
    n = max(100, int(target / 2.27))
    for _ in range(4):
        got = count_tokens(n)
        if not got:
            return n
        if abs(got - target) <= max(64, target // 200):
            return n
        n = max(100, int(n * target / got))
    return n


# The answer is one short line; below this the row cannot be judged.
_NEEDLE_MIN_OUTPUT = 256
# Output reserved for the needle answer (reasoning_effort=low) when sizing the prompt.
_NEEDLE_OUTPUT = 1024
# /v1/tokenize counted 6 tokens fewer than the chat path for the same 100K messages
# on the glm_loop TPU server; the slack absorbs such template differences.
_CONTEXT_SLACK = 64


def needle_target_tokens(requested: int, limit: Optional[int], output: int) -> int:
    """Prompt size: as requested, but leaving output + slack in the server context."""
    if not limit:
        return requested
    return min(requested, limit - output - _CONTEXT_SLACK)


def needle_output_budget(
    budget: int, prompt_tokens: Optional[int], limit: Optional[int]
) -> int:
    """The row budget, cut so prompt + output + slack fits the server context."""
    if not (limit and prompt_tokens):
        return budget
    return min(budget, limit - prompt_tokens - _CONTEXT_SLACK)


_OVERFLOW_RE = re.compile(
    r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input", re.S
)


def parse_context_overflow(text: str) -> Optional[tuple]:
    """(context, input tokens) from sglang's over-length 400, else None."""
    m = _OVERFLOW_RE.search(text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _chat_fitting(ctx: Ctx, payload: dict) -> dict:
    """One retry when the server's own prompt count overflows the context."""
    try:
        return ctx.chat(payload)
    except HttpError as e:
        over = parse_context_overflow(e.text) if e.status == 400 else None
        if over is None:
            raise
        limit, prompt = over
        max_tokens = limit - prompt
        ctx.evidence["overflow_retry"] = {
            "server_prompt_tokens": prompt,
            "max_tokens": max_tokens,
        }
        if max_tokens < _NEEDLE_MIN_OUTPUT:
            raise
        return ctx.chat({**payload, "max_tokens": max_tokens})


def _needle(target: int, n_words: Optional[int]) -> Callable[[Ctx], Outcome]:
    def fn(ctx: Ctx) -> Outcome:
        # /v1/models carries the server context; /v1/tokenize reports the tokenizer's own limit.
        limit = ctx.cache.get("server_max_model_len")
        tgt = (
            needle_target_tokens(
                ctx.args.needle_max_tokens, limit, min(ctx.budget, _NEEDLE_OUTPUT)
            )
            if target < 0
            else target
        )
        n = n_words or fit_needle_words(
            lambda k: _prompt_tokens(ctx, needle_prompt(k)), tgt
        )
        prompt = needle_prompt(n)
        count = _prompt_tokens(ctx, prompt)
        max_tokens = needle_output_budget(ctx.budget, count, limit)
        ctx.evidence["sizing"] = {
            "target": tgt,
            "words": n,
            "tokenized": count,
            "max_model_len": limit,
            "max_tokens": max_tokens,
        }
        if max_tokens < _NEEDLE_MIN_OUTPUT:
            raise SkipRow(
                f"{count} prompt tokens leave {max_tokens} < {_NEEDLE_MIN_OUTPUT} "
                f"output tokens in max_model_len {limit}"
            )
        resp = _chat_fitting(
            ctx,
            _greedy(
                ctx,
                messages=user(prompt),
                max_tokens=max_tokens,
                reasoning_effort="low",
            ),
        )
        return check_needle(resp, NEEDLE_CODE, NEEDLE_NUMBER, tgt)

    return fn


row("needle_3k4", "GPU long_4k prompt (~3.4K tokens): codeword + middle number")(
    _needle(3400, 1500)
)
row("needle_10k", "GPU long_12k prompt (~10K tokens): codeword + middle number")(
    _needle(10000, 4500)
)
row("needle_20k", "GPU long_24k prompt (~20K tokens): codeword + middle number")(
    _needle(20000, 9000)
)
row(
    "needle_max",
    "needle at --needle-max-tokens (default 100,000), capped at the server context "
    "minus 1,024 output + 64 slack tokens: codeword + number",
)(_needle(-1, None))


def parse_sgl_eval_metrics(metrics: dict) -> tuple:
    """(score, partial) from an sgl-eval metrics.json payload."""
    agg = metrics.get("aggregate") or {}
    score = agg.get("score", agg.get("pass@1"))
    return score, bool(metrics.get("partial"))


def gsm8k_command(args: argparse.Namespace, base: str, model: str, out: Path) -> list:
    cmd = [
        *args.sgl_eval_cmd.split(),
        "run",
        "gsm8k",
        "--base-url",
        f"{base}/v1",
        "--model",
        model,
        "--num-examples",
        str(args.gsm8k),
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        # --thinking sets chat_template_kwargs.thinking; GLM templates read enable_thinking.
        "--thinking",
        "--chat-template-kwarg",
        "enable_thinking=true",
        "--num-threads",
        str(args.gsm8k_threads),
        "--out-dir",
        str(out),
    ]
    if args.gsm8k_max_tokens:
        cmd += ["--max-tokens", str(args.gsm8k_max_tokens)]
    return cmd


@row(
    "gsm8k",
    "sgl-eval GSM8K-N (thinking, temperature 1.0, top_p 0.95): score in --gsm8k-band",
    default=False,
)
def _gsm8k(ctx: Ctx) -> Outcome:
    if not ctx.args.gsm8k:
        raise SkipRow("pass --gsm8k N")
    out = ctx.out_dir / "sgl_eval"
    out.mkdir(parents=True, exist_ok=True)
    cmd = gsm8k_command(ctx.args, ctx.client.base, ctx.client.model, out)
    ctx.evidence["command"] = " ".join(cmd)
    log = ctx.out_dir / "gsm8k.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    runs = sorted(
        out.glob("sgl_eval_gsm8k_*/metrics.json"), key=lambda p: p.stat().st_mtime
    )
    if rc != 0 or not runs:
        return Outcome("error", f"sgl-eval exited {rc}; see {log}")
    score, partial = parse_sgl_eval_metrics(json.loads(runs[-1].read_text()))
    lo, hi = ctx.args.gsm8k_band
    d = {"score": score, "metrics": str(runs[-1]), "log": str(log)}
    if score is None or partial:
        return Outcome("error", f"no complete score in {runs[-1]}", d)
    if score < lo:
        return _fail(f"score {score:.3f} < {lo}", **d)
    if score > hi:
        return _warn(f"score {score:.3f} above the healthy band {lo}-{hi}", **d)
    return _pass(f"score {score:.3f} in {lo}-{hi}", **d)


# --------------------------------------------------------------------------- #
# Server log
# --------------------------------------------------------------------------- #

_COMPILE_RE = re.compile(
    r"\[recompilation checker\].*(new XLA program\(s\) compiled|XLA compile\(s\)) at serving time"
)
_LOAD_RE = re.compile(
    r"\[recompilation checker\].*loaded from the persistent compile cache at serving time"
)
_CHECKER_RE = re.compile(r"\[recompilation checker\] XLA graph baseline")
_ERROR_RE = re.compile(
    r"Traceback \(most recent call last\)|\bERROR\b|\bFATAL\b|RESOURCE_EXHAUSTED|out of memory",
)


def scan_server_log(full_text: str, start: int = 0, keep: int = 10) -> Outcome:
    """Serving-time compiles and errors logged after byte offset `start`."""
    window = full_text[start:].splitlines()
    compiles = [ln for ln in window if _COMPILE_RE.search(ln)]
    loads = [ln for ln in window if _LOAD_RE.search(ln) and not _COMPILE_RE.search(ln)]
    errors = [ln for ln in window if _ERROR_RE.search(ln)]
    d = {
        "lines_scanned": len(window),
        "serving_compiles": len(compiles),
        "cache_loads": len(loads),
        "errors": len(errors),
        "compile_lines": [ln[:400] for ln in compiles[:keep]],
        "error_lines": [ln[:400] for ln in errors[:keep]],
        "load_lines": [ln[:400] for ln in loads[:keep]],
    }
    if compiles or errors:
        return _fail(
            f"{len(compiles)} serving-time compile line(s), {len(errors)} error line(s)",
            **d,
        )
    if not _CHECKER_RE.search(full_text):
        return _warn(
            "no recompilation-checker baseline in the log "
            "(start the server with SGLANG_TPU_CHECK_RECOMPILATION=1 on TPU)",
            **d,
        )
    note = f"; {len(loads)} program(s) loaded from the compile cache" if loads else ""
    return _pass(f"0 serving-time compiles, 0 errors{note}", **d)


def _log_offsets(paths: list) -> dict:
    return {p: (os.path.getsize(p) if os.path.exists(p) else 0) for p in paths}


def server_log_outcome(offsets: dict) -> Outcome:
    per_file = {}
    order = {s: i for i, s in enumerate(STATUSES)}
    for path, start in offsets.items():
        try:
            text = Path(path).read_bytes().decode("utf-8", errors="replace")
            out = scan_server_log(text, start)
        except OSError as e:
            out = Outcome("error", str(e))
        per_file[path] = out._asdict()
    status = max((f["status"] for f in per_file.values()), key=order.__getitem__)
    reason = "; ".join(
        f"{os.path.basename(p)}: {f['reason']}" for p, f in per_file.items()
    )
    return Outcome(status, reason, {"files": per_file})


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def select_rows(patterns: Optional[str], gsm8k: int) -> list:
    if not patterns:
        return [r for r in ROWS if r.default or (r.name == "gsm8k" and gsm8k)]
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    chosen = [r for r in ROWS if any(fnmatch.fnmatchcase(r.name, p) for p in pats)]
    unknown = [p for p in pats if not any(fnmatch.fnmatchcase(r.name, p) for r in ROWS)]
    if unknown:
        raise SystemExit(f"--rows: no row matches {unknown}; see --list-rows")
    return chosen


def run_row(ctx: Ctx, r: Row) -> dict:
    ctx.evidence = {}
    t0 = time.time()
    try:
        out = r.fn(ctx)
    except SkipRow as e:
        out = Outcome("skip", str(e))
    except HttpError as e:
        status = "refused" if 400 <= e.status < 500 else "error"
        out = Outcome(status, f"HTTP {e.status}: {e.text[:1000]}")
    except Exception as e:  # noqa: BLE001 -- one broken row must not stop the suite
        out = Outcome("error", f"{type(e).__name__}: {str(e)[:1000]}")
    return {
        "row": r.name,
        "status": out.status,
        "criterion": r.criterion,
        "reason": out.reason,
        "latency_s": round(time.time() - t0, 2),
        "details": out.details,
        "evidence": ctx.evidence,
    }


def _md_cell(s: str, limit: int = 160) -> str:
    s = " ".join(str(s).split())
    s = s if len(s) <= limit else s[: limit - 3] + "..."
    return s.replace("|", "\\|")


def render_markdown(result: dict) -> str:
    counts = result["counts"]
    lines = [
        "# Day-0 smoke",
        "",
        f"- Server: `{result['base_url']}`, model `{result['model']}`",
        f"- Started (UTC): {result['started_utc']}, wall {result['wall_s']} s",
        "- Totals: " + ", ".join(f"{s} {counts.get(s, 0)}" for s in STATUSES),
    ]
    info = result.get("server_info") or {}
    if info:
        lines.append("- Server args: " + ", ".join(f"{k}={v}" for k, v in info.items()))
    lines += ["", "| Row | Status | Criterion | Result | s |", "|---|---|---|---|---|"]
    for r in result["rows"]:
        lines.append(
            f"| {r['row']} | **{r['status']}** | {_md_cell(r['criterion'])} | "
            f"{_md_cell(r['reason'], 240)} | {r['latency_s']} |"
        )
    return "\n".join(lines) + "\n"


_INFO_KEYS = (
    "version",
    "model_path",
    "tp_size",
    "ep_size",
    "context_length",
    "speculative_algorithm",
    "speculative_num_steps",
    "speculative_num_draft_tokens",
    "grammar_backend",
    "reasoning_parser",
    "tool_call_parser",
    "disable_radix_cache",
    "chunked_prefill_size",
    "kv_cache_dtype",
    "attention_backend",
    "max_running_requests",
)


def server_info(client: Client) -> dict:
    try:
        info = client.get("/get_server_info")
    except Exception:
        return {}
    return {k: info[k] for k in _INFO_KEYS if k in info}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--model", default=None, help="default: first /v1/models entry")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument(
        "--rows",
        default=None,
        help="comma-separated names or globs, e.g. 'stream_*,seed'",
    )
    p.add_argument("--list-rows", action="store_true")
    p.add_argument("--timeout", type=float, default=900.0, help="per request, seconds")
    p.add_argument("--out-dir", default="day0_smoke_out")
    p.add_argument(
        "--server-log",
        action="append",
        default=[],
        help="server log to scan for serving-time recompiles and errors written during "
        "this run (repeatable, e.g. one per host)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="completion budget of every row (reasoning included); needles shrink it "
        "to fit the context, logit_bias_boost uses a fixed 32",
    )
    p.add_argument("--needle-max-tokens", type=int, default=100_000)
    p.add_argument(
        "--gsm8k", type=int, default=0, metavar="N", help="also run sgl-eval GSM8K-N"
    )
    p.add_argument("--gsm8k-threads", type=int, default=64)
    p.add_argument("--gsm8k-max-tokens", type=int, default=None)
    p.add_argument(
        "--gsm8k-band",
        type=lambda s: tuple(float(x) for x in s.split(",")),
        default=(0.90, 0.96),
        help="pass band lo,hi (below = fail, above = warn)",
    )
    p.add_argument("--sgl-eval-cmd", default="sgl-eval")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_rows:
        for r in ROWS:
            print(f"{r.name:28s} {'' if r.default else '(opt-in) '}{r.criterion}")
        return 0
    rows = select_rows(args.rows, args.gsm8k)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = _log_offsets(args.server_log)
    client = Client(args.base_url, args.model, args.timeout, args.api_key)
    started = datetime.datetime.now(datetime.timezone.utc)
    model = client.resolve_model()
    ctx = Ctx(client=client, args=args, out_dir=out_dir)
    try:
        ctx.cache["server_max_model_len"] = client.get("/v1/models")["data"][0].get(
            "max_model_len"
        )
    except Exception:
        pass
    result = {
        "base_url": client.base,
        "model": model,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "server_info": server_info(client),
        "args": {k: v for k, v in vars(args).items() if k != "api_key"},
        "rows": [],
    }
    t0 = time.time()
    for r in rows:
        res = run_row(ctx, r)
        result["rows"].append(res)
        print(
            f"[{res['status']:>7}] {r.name:28s} {res['latency_s']:7.1f}s  {res['reason'][:150]}",
            flush=True,
        )
    if args.server_log:
        out = server_log_outcome(offsets)
        result["rows"].append(
            {
                "row": "server_log",
                "status": out.status,
                "criterion": "no serving-time compile and no error line logged during the run",
                "reason": out.reason,
                "latency_s": 0.0,
                "details": out.details,
                "evidence": {},
            }
        )
        print(f"[{out.status:>7}] {'server_log':28s} {out.reason[:150]}")
    result["wall_s"] = round(time.time() - t0, 1)
    result["counts"] = {
        s: sum(r["status"] == s for r in result["rows"]) for s in STATUSES
    }
    (out_dir / "day0_smoke.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False)
    )
    md = render_markdown(result)
    (out_dir / "day0_smoke.md").write_text(md)
    print(md)
    return 1 if any(r["status"] in BAD_STATUSES for r in result["rows"]) else 0


if __name__ == "__main__":
    sys.exit(main())
