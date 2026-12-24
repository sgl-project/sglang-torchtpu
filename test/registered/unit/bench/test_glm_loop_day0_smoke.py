"""benchmark/tpu/glm_loop/day0_smoke.py: the day-0 feature smoke suite's checkers,
stream reassembly, server-log scan and row runner, on canned responses (no server)."""

import base64
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

TOOL = Path(__file__).resolve().parents[4] / "benchmark/tpu/glm_loop/day0_smoke.py"
_spec = importlib.util.spec_from_file_location("day0_smoke", TOOL)
smoke = importlib.util.module_from_spec(_spec)
sys.modules["day0_smoke"] = smoke
_spec.loader.exec_module(smoke)


def _resp(
    content=None,
    reasoning=None,
    finish="stop",
    tool_calls=None,
    usage=None,
    logprobs=None,
):
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    choice = {"index": 0, "message": msg, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    return {"choices": [choice], "usage": usage or {}}


def _call(name, arguments):
    return {
        "id": "c0",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class TestAnswerChecks(CustomTestCase):
    def test_thinking_contract(self):
        ok = smoke.check_answer(_resp("80 km/h", "60 / 0.75"), ("80",), thinking=True)
        self.assertEqual(ok.status, "pass")
        cases = {
            "leaked tag": _resp("</think>80 km/h", "60 / 0.75"),
            "empty reasoning": _resp("80 km/h", ""),
            "truncated": _resp("80 km/h", "60 / 0.75", finish="length"),
            "wrong answer": _resp("75 km/h", "60 / 0.75"),
        }
        for name, resp in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    smoke.check_answer(resp, ("80",), thinking=True).status, "fail"
                )
        self.assertEqual(
            smoke.check_answer(_resp("391", "x"), ("391",), thinking=False).status,
            "fail",
        )

    def test_numbers_match_whole(self):
        self.assertEqual(smoke.check_answer(_resp("3910"), ("391",)).status, "fail")
        self.assertEqual(
            smoke.check_answer(_resp("It is 391."), ("391",)).status, "pass"
        )


class TestToolCallChecks(CustomTestCase):
    tools = [smoke.WEATHER_TOOL, smoke.TIME_TOOL]

    def test_valid_call_passes(self):
        resp = _resp(
            tool_calls=[_call("get_weather", '{"city": "Paris", "unit": "celsius"}')]
        )
        out = smoke.check_tool_calls(resp, self.tools, expect_name="get_weather")
        self.assertEqual(out.status, "pass", out.reason)

    def test_invalid_calls_fail(self):
        cases = {
            "no calls": _resp("I cannot call tools."),
            "not JSON": [_call("get_weather", "{'city': 'Paris'}")],
            "schema violation": [
                _call("get_weather", '{"city": "Paris", "unit": "kelvin"}')
            ],
            "missing required": [_call("get_time", "{}")],
            "undeclared tool": [_call("get_stock", '{"ticker": "X"}')],
            # OpenAI's schema makes arguments a JSON string, never an object.
            "object arguments": [_call("get_weather", {"city": "Paris"})],
        }
        for name, case in cases.items():
            resp = case if isinstance(case, dict) else _resp(tool_calls=case)
            with self.subTest(name):
                self.assertEqual(
                    smoke.check_tool_calls(resp, self.tools).status, "fail"
                )

    def test_named_choice_must_match(self):
        resp = _resp(tool_calls=[_call("get_weather", '{"city": "Tokyo"}')])
        out = smoke.check_tool_calls(resp, self.tools, expect_name="get_time")
        self.assertEqual(out.status, "fail")


class TestStructuredChecks(CustomTestCase):
    def test_json_schema(self):
        good = json.dumps({"name": "Ada", "age": 36, "hobbies": ["chess"]})
        self.assertEqual(
            smoke.check_json_schema(_resp(good), smoke.PERSON_SCHEMA).status, "pass"
        )
        for bad in (
            json.dumps({"name": "Ada", "age": 36, "hobbies": ["chess"], "x": 1}),
            json.dumps({"name": "Ada", "age": "36", "hobbies": ["chess"]}),
            "```json\n" + good + "\n```",
        ):
            with self.subTest(bad):
                self.assertEqual(
                    smoke.check_json_schema(_resp(bad), smoke.PERSON_SCHEMA).status,
                    "fail",
                )

    def test_regex_and_ebnf_fullmatch(self):
        self.assertEqual(
            smoke.check_fullmatch(_resp("555-123-4567"), smoke.PHONE_REGEX).status,
            "pass",
        )
        self.assertEqual(
            smoke.check_fullmatch(_resp("Call 555-123-4567"), smoke.PHONE_REGEX).status,
            "fail",
        )
        self.assertEqual(
            smoke.check_fullmatch(_resp("Answer: yes"), smoke.YESNO_REGEX).status,
            "pass",
        )


def _lp(token, logprob, alts):
    return {
        "token": token,
        "logprob": logprob,
        "top_logprobs": [{"token": t, "logprob": v} for t, v in alts],
    }


class TestLogprobChecks(CustomTestCase):
    def _alts(self, best=-0.1):
        return [("a", best), ("b", -2.0), ("c", -3.0)]

    def test_consistent_passes(self):
        lp = [_lp("1", -0.1, self._alts()), _lp(" 2", -0.0, self._alts(0.0))]
        resp = _resp("1 2", logprobs=lp, usage={"completion_tokens": 2})
        self.assertEqual(smoke.check_logprobs(resp, 3).status, "pass")

    def test_violations_fail(self):
        cases = {
            "missing": _resp("1", usage={"completion_tokens": 1}),
            "wrong top count": _resp(
                "1",
                logprobs=[_lp("1", -0.1, self._alts()[:2])],
                usage={"completion_tokens": 1},
            ),
            "positive": _resp(
                "1",
                logprobs=[_lp("1", 0.5, self._alts())],
                usage={"completion_tokens": 1},
            ),
            "chosen below alternative": _resp(
                "1",
                logprobs=[_lp("1", -1.0, self._alts())],
                usage={"completion_tokens": 1},
            ),
            "entries vs tokens": _resp(
                "1",
                logprobs=[_lp("1", -0.1, self._alts())],
                usage={"completion_tokens": 5},
            ),
        }
        for name, resp in cases.items():
            with self.subTest(name):
                self.assertEqual(smoke.check_logprobs(resp, 3).status, "fail")


# Real responses of the glm_loop TP16 MTP server (trimmed): see "_source" in the file.
TPU = json.loads(
    (Path(__file__).parent / "glm_loop_day0_smoke_fixtures.json").read_text()
)


def _without_logprobs(resp):
    return {
        "choices": [{k: v for k, v in resp["choices"][0].items() if k != "logprobs"}],
        "usage": resp["usage"],
    }


class TestPenaltyCheck(CustomTestCase):
    """On a near-deterministic repeat the greedy text survives a working penalty;
    the effect shows in the post-penalty logprobs of the alternatives."""

    def test_tpu_penalties_pass(self):
        for name in ("presence", "frequency", "repetition"):
            with self.subTest(name):
                out = smoke.check_penalty(
                    TPU["penalty_none"], TPU[f"penalty_{name}"], line=smoke.REPEAT_LINE
                )
                self.assertEqual(out.status, "pass", out.reason)

    def test_ignored_penalty_fails(self):
        out = smoke.check_penalty(
            TPU["penalty_none"], TPU["penalty_none"], line=smoke.REPEAT_LINE
        )
        self.assertEqual(out.status, "fail")

    def test_same_text_without_logprobs_is_inconclusive(self):
        base = _without_logprobs(TPU["penalty_none"])
        pen = _without_logprobs(TPU["penalty_presence"])
        out = smoke.check_penalty(base, pen, line=smoke.REPEAT_LINE)
        self.assertEqual(out.status, "warn")


class TestLogitBiasChecks(CustomTestCase):
    banned = {12197, 6303, 10326, 8696, 63868, 55516}

    def test_other_spelling_of_banned_word_passes(self):
        """TPU answer "Sky-blue" under the ban: its ids are not the banned ones."""
        out = smoke.check_banned_ids(
            [16454, 34156, 154827],
            self.banned,
            base_ids=[10326, 154827],
            source="response_token_ids",
        )
        self.assertEqual(out.status, "pass", out.reason)

    def test_banned_id_fails_and_no_effect_warns(self):
        self.assertEqual(
            smoke.check_banned_ids(
                [10326], self.banned, base_ids=[10326], source="x"
            ).status,
            "fail",
        )
        self.assertEqual(
            smoke.check_banned_ids([1], self.banned, base_ids=[2], source="x").status,
            "warn",
        )

    def test_boost_counts_reasoning(self):
        """TPU: all 16 boosted tokens landed in reasoning_content, content empty."""
        out = smoke.check_boosted(TPU["bias_boost"], boosted_id=42851, word=" banana")
        self.assertEqual(out.status, "pass", out.reason)
        ids = {"response_token_ids": [42851] * 3 + [7] * 5}
        resp = {"choices": [{**TPU["bias_boost"]["choices"][0], **ids}], "usage": {}}
        self.assertEqual(
            smoke.check_boosted(resp, boosted_id=42851, word=" banana").status, "fail"
        )

    def test_seed_mismatch_is_warn(self):
        self.assertEqual(smoke.check_same_text("a b", "a b", note="").status, "pass")
        self.assertEqual(smoke.check_same_text("a b", "a c", note="").status, "warn")


class TestReasoningRows(CustomTestCase):
    def test_multi_turn_tpu_pair(self):
        prime = smoke.MULTI_TURN_PROMPTS[1][1]
        t1 = smoke.check_turn1(TPU["multi_turn_t1"], prime)
        self.assertEqual(t1.status, "pass", t1.reason)
        t2 = smoke.check_turn2(TPU["multi_turn_t2"], turn1_number=67, turn1=t1)
        self.assertEqual(t2.status, "pass", t2.reason)

    def test_turn1_without_reasoning_only_warns(self):
        """TPU: on an easy turn 1 the model may close <think> at once."""
        t1 = smoke.check_turn1(_resp("144", None), smoke.MULTI_TURN_PROMPTS[2][1])
        self.assertEqual(t1.status, "warn")
        t2 = smoke.check_turn2(_resp("154"), turn1_number=144, turn1=t1)
        self.assertEqual(t2.status, "warn")
        self.assertEqual(
            smoke.check_turn2(_resp("150"), turn1_number=144, turn1=t1).status, "fail"
        )

    def test_effort_prompts_must_differ(self):
        self.assertEqual(
            smoke.check_effort_prompts([1, 2], [1, 3], reasoning_chars={}).status,
            "pass",
        )
        self.assertEqual(
            smoke.check_effort_prompts([1, 2], [1, 2], reasoning_chars={}).status,
            "fail",
        )

    def test_budget_truncation_is_named(self):
        """TPU: regex at 64 tokens spent all of them reasoning, content empty."""
        cut = _resp("", "Let me think about a phone number format", finish="length")
        out = smoke.check_fullmatch(cut, smoke.PHONE_REGEX)
        self.assertEqual(out.status, "fail")
        self.assertIn("--max-tokens", out.reason)
        ok = smoke.check_fullmatch(TPU["regex_ok"], smoke.PHONE_REGEX)
        self.assertEqual(ok.status, "pass")

    def test_needle_max_fits_the_servers_own_count(self):
        """TPU: /v1/tokenize counted 100,051 tokens, the chat path 100,057, and
        prompt + 1,325 output overflowed the 101,376 context by 6."""
        self.assertEqual(
            smoke.parse_context_overflow(TPU["needle_overflow_400"]), (101_376, 100_057)
        )
        self.assertEqual(smoke.needle_target_tokens(100_000, 101_376, 1024), 100_000)
        self.assertEqual(smoke.needle_target_tokens(200_000, 101_376, 1024), 100_288)
        out = smoke.needle_output_budget(4096, 100_051, 101_376)
        self.assertLessEqual(100_057 + out, 101_376)
        self.assertEqual(smoke.needle_output_budget(4096, 3371, 101_376), 4096)
        self.assertEqual(smoke.needle_output_budget(4096, None, None), 4096)

    def test_overflow_400_retries_with_the_servers_count(self):
        class _Ctx:
            evidence = {}
            sent = []

            def chat(self, payload):
                self.sent.append(payload["max_tokens"])
                if len(self.sent) == 1:
                    raise smoke.HttpError(400, TPU["needle_overflow_400"])
                return {"ok": True}

        ctx = _Ctx()
        self.assertEqual(smoke._chat_fitting(ctx, {"max_tokens": 1325}), {"ok": True})
        self.assertEqual(ctx.sent, [1325, 101_376 - 100_057])


class TestThinkingAttempts(CustomTestCase):
    """The model may skip reasoning on any one request (TPU: train prompt at
    reasoning_effort=high, reasoning_tokens 1); only parser failures fail at once."""

    def _attempt(self, resp, keyword):
        return smoke.check_answer(resp, (keyword,), thinking=True)

    def test_skipped_reasoning_is_retried(self):
        attempts = [self._attempt(TPU["thinking_skipped"], "80")]
        self.assertIsNone(smoke.thinking_verdict(attempts))
        attempts.append(self._attempt(TPU["thinking_reasoned"], "8"))
        self.assertEqual(smoke.thinking_verdict(attempts).status, "pass")

    def test_multi_turn_prefers_a_reasoned_turn1(self):
        pencils = smoke.MULTI_TURN_PROMPTS[0][1]
        wrong = smoke.check_turn1(_resp("12", "x"), pencils)
        bare = smoke.check_turn1(_resp("$8.00", None), pencils)
        good = smoke.check_turn1(TPU["thinking_reasoned"], pencils)
        self.assertEqual(
            [wrong.status, bare.status, good.status], ["fail", "warn", "pass"]
        )
        tried = [("q", "r0", wrong), ("q", "r1", bare), ("q", "r2", good)]
        self.assertEqual(smoke.pick_turn1(tried)[1], "r2")
        self.assertEqual(smoke.pick_turn1(tried[:2])[1], "r1")
        self.assertIsNone(smoke.pick_turn1(tried[:1]))

    def test_parser_failures_fail_at_once(self):
        leak = _resp("<think>hmm</think> 80", None)
        dropped = _resp("80", None, usage={"reasoning_tokens": 57})
        for name, resp in (("leak", leak), ("dropped", dropped)):
            with self.subTest(name):
                verdict = smoke.thinking_verdict([self._attempt(resp, "80")])
                self.assertEqual(verdict.status, "fail")


class TestToolChoiceRows(CustomTestCase):
    """glm47 lets text come before the call under required (core grammar, same on GPU
    and upstream); required only guarantees the turn ends with a call."""

    tools = [smoke.WEATHER_TOOL, smoke.TIME_TOOL]

    def test_required_passes_with_leading_text_as_info(self):
        for name, chars in (
            ("required_tool_prompt", 0),
            ("required_text_then_call", 139),
        ):
            with self.subTest(name):
                out = smoke.check_required_call(TPU[name], self.tools)
                self.assertEqual(out.status, "pass", out.reason)
                self.assertEqual(out.details["leading_text_chars"], chars)

    def test_required_greedy_loop_fails(self):
        """TPU rev 3 at T=0 on "Hi! Tell me a short joke.": EOS masked until a call,
        the model spelled '</think'>' and repeated the joke until length."""
        out = smoke.check_required_call(TPU["required_greedy_loop"], self.tools)
        self.assertEqual(out.status, "fail")
        self.assertIn("no call within the budget", out.reason)

    def test_strict_rejects_leading_text(self):
        strict = [smoke.STRICT_WEATHER_TOOL, smoke.STRICT_TIME_TOOL]
        self.assertTrue(strict[0]["function"]["strict"])
        out = smoke.check_required_call(
            TPU["required_text_then_call"], strict, max_leading_chars=0
        )
        self.assertEqual(out.status, "fail")
        ok = smoke.check_required_call(
            TPU["required_tool_prompt"], strict, max_leading_chars=0
        )
        self.assertEqual(ok.status, "pass", ok.reason)

    def test_thinking_off_spelled_close_fails(self):
        call = TPU["required_tool_prompt"]["choices"][0]["message"]["tool_calls"]
        spelled = _resp("Let me check.\n</think'>\n", None, tool_calls=call)
        self.assertEqual(
            smoke.check_tools_thinking_off(spelled, [smoke.WEATHER_TOOL]).status, "fail"
        )
        self.assertEqual(
            smoke.check_tools_thinking_off(
                TPU["required_tool_prompt"], [smoke.WEATHER_TOOL]
            ).status,
            "pass",
        )

    def test_partial_tag_kept(self):
        """F3 CPU repro: a streamed "hello <" ends as content ''."""
        self.assertEqual(smoke.tag_prefix_suffix("hello <tool_"), "<tool_")
        self.assertEqual(smoke.tag_prefix_suffix("a < b"), "")
        plain = "1 < 2 and 3 <"
        self.assertEqual(smoke.check_partial_tag_kept(plain, plain).status, "pass")
        self.assertEqual(
            smoke.check_partial_tag_kept(plain, "1 < 2 and 3 ").status, "fail"
        )
        self.assertEqual(
            smoke.check_partial_tag_kept("1 < 2.", "1 < 2.").status, "warn"
        )
        self.assertEqual(
            smoke.check_partial_tag_kept(plain, "Sure: 1 <").status, "warn"
        )

    def _sse(self, groups):
        """One SSE event per group of tool-call deltas."""
        events = [{"choices": [{"delta": {"tool_calls": g}}]} for g in groups]
        events.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        return smoke.assemble_stream(events)

    def _delta(self, i, name, args):
        return {
            "index": i,
            "id": f"c{i}",
            "function": {"name": name, "arguments": args},
        }

    def test_two_calls_in_one_event(self):
        """Upstream #50615: one chunk with two whole calls loses the second."""
        w = self._delta(0, "get_weather", '{"city": "Paris"}')
        t = self._delta(1, "get_time", '{"timezone": "Asia/Tokyo"}')
        plain = _resp("", None, tool_calls=[w, t])
        together = self._sse([[w, t]])
        self.assertEqual(together["stream_stats"]["max_call_starts_per_event"], 2)
        self.assertEqual(smoke.check_stream_calls(plain, together).status, "pass")
        self.assertEqual(
            smoke.check_stream_calls(plain, self._sse([[w], [t]])).status, "warn"
        )
        self.assertEqual(
            smoke.check_stream_calls(plain, self._sse([[w]])).status, "fail"
        )


class TestStreamAssembly(CustomTestCase):
    def test_reassembles_reasoning_content_and_tool_args(self):
        chunks = [
            {
                "choices": [
                    {"delta": {"role": "assistant", "reasoning_content": "Think"}}
                ]
            },
            {"choices": [{"delta": {"reasoning_content": "ing."}}]},
            {"choices": [{"delta": {"content": "Calling."}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c0",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"ci',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": 'ty": "Paris"}'}}
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"completion_tokens": 9}},
        ]
        sse = [f"data: {json.dumps(c)}".encode() for c in chunks] + [
            b"",
            b"data: [DONE]",
        ]
        resp = smoke.assemble_stream(smoke.iter_sse(sse))
        msg = resp["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Thinking.")
        self.assertEqual(msg["content"], "Calling.")
        self.assertEqual(
            msg["tool_calls"][0]["function"]["arguments"], '{"city": "Paris"}'
        )
        self.assertEqual(resp["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(resp["usage"], {"completion_tokens": 9})

    def test_error_event_raises_with_status(self):
        ev = [{"object": "error", "message": "grammar not supported", "code": 400}]
        with self.assertRaises(smoke.HttpError) as cm:
            smoke.assemble_stream(ev)
        self.assertEqual(cm.exception.status, 400)


class TestServerLogScan(CustomTestCase):
    """The scan parses the recompilation checker's log lines, a cross-file contract."""

    @classmethod
    def setUpClass(cls):
        from sglang_tpu.compilation import recompilation_checker as rc

        def line(**kw):
            event = rc.RecompileEvent(context="DECODE b8", sites=None, **kw)
            return "[2026-11-25 10:00:00 TP0] " + rc._format_event(event, warn_ms=1000)

        cls.heavy = line(durations_ms=(4000,), total_ms=4000, load_count=0, heavy=True)
        cls.cheap = line(durations_ms=(30,), total_ms=30, load_count=0, heavy=False)
        cls.load = line(durations_ms=(), total_ms=0, load_count=2, heavy=False)
        cls.baseline = "[recompilation checker] XLA graph baseline: 10 cached programs"

    def test_compiles_and_errors_fail(self):
        for name, bad in (
            ("heavy", self.heavy),
            ("cheap", self.cheap),
            ("traceback", "Traceback (most recent call last):"),
        ):
            with self.subTest(name):
                out = smoke.scan_server_log(f"{self.baseline}\n{bad}\n")
                self.assertEqual(out.status, "fail")

    def test_cache_loads_pass_and_offset_excludes_boot(self):
        boot = f"{self.baseline}\n{self.heavy}\n"
        out = smoke.scan_server_log(boot + self.load + "\n", start=len(boot))
        self.assertEqual(out.status, "pass", out.reason)
        self.assertEqual(out.details["cache_loads"], 1)

    def test_missing_checker_warns(self):
        self.assertEqual(smoke.scan_server_log("serving\n").status, "warn")


class TestInputs(CustomTestCase):
    def test_needle_word_fit_converges(self):
        # A fake tokenizer: 2.4 tokens per word plus 60 template tokens.
        n = smoke.fit_needle_words(lambda k: int(2.4 * k) + 60, 100_000)
        self.assertLess(abs(int(2.4 * n) + 60 - 100_000), 600)
        prompt = smoke.needle_prompt(n)
        self.assertIn(smoke.NEEDLE_CODE, prompt)
        self.assertIn(smoke.NEEDLE_NUMBER, prompt)

    def test_digits_png_shows_47(self):
        from PIL import Image

        url = smoke.digits_png("47", w=80, h=150, t=18, gap=40)
        im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L")
        pad, w, gap, h = 40, 80, 40, 150

        def seg_on(digit, x, y):
            return im.getpixel((pad + digit * (w + gap) + x, pad + y)) < 128

        # '4' has no top bar but a middle bar; '7' the opposite.
        self.assertFalse(seg_on(0, w // 2, 5))
        self.assertTrue(seg_on(0, w // 2, h // 2))
        self.assertTrue(seg_on(1, w // 2, 5))
        self.assertFalse(seg_on(1, w // 2, h // 2))

    def test_gsm8k_command_and_metrics(self):
        args = smoke.parse_args(["--gsm8k", "200"])
        cmd = smoke.gsm8k_command(args, "http://h:30000", "m", Path("/o"))
        # GLM chat templates read enable_thinking; sgl-eval's --thinking sets `thinking`.
        self.assertIn("enable_thinking=true", cmd)
        self.assertEqual(cmd[cmd.index("--temperature") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "0.95")
        self.assertEqual(
            smoke.parse_sgl_eval_metrics(
                {"aggregate": {"score": 0.93, "pass@1": 0.93}}
            ),
            (0.93, False),
        )
        self.assertEqual(
            smoke.parse_sgl_eval_metrics(
                {"aggregate": {"score": 0.5}, "partial": True}
            ),
            (0.5, True),
        )


class _FakeServer(BaseHTTPRequestHandler):
    """Answers 391 (plain or streamed) and refuses any request carrying a regex."""

    log_path = None
    max_tokens_seen: list = []

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": "fake", "max_model_len": 4096}]})
        else:
            self._send(200, {"speculative_algorithm": "NEXTN", "ignored": 1})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.max_tokens_seen.append(req.get("max_tokens"))
        if "regex" in req:
            with open(self.log_path, "a") as f:
                f.write(
                    "[recompilation checker] 1 cheap XLA compile(s) at serving time [x]\n"
                )
            self._send(
                400,
                {"object": "error", "message": "grammar backend is none", "code": 400},
            )
        elif req.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "3"}}]},
                {"choices": [{"delta": {"content": "91"}, "finish_reason": "stop"}]},
            ]
            body = (
                "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                + "data: [DONE]\n\n"
            )
            self._send(200, body.encode(), "text/event-stream")
        else:
            self._send(
                200, _resp("391", usage={"prompt_tokens": 9, "completion_tokens": 2})
            )


class TestRunnerEndToEnd(CustomTestCase):
    def test_rows_statuses_outputs_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server-w0.log"
            boot = (
                "[recompilation checker] XLA graph baseline: 3 cached programs\n"
                "[recompilation checker] 1 cheap XLA compile(s) at serving time [warmup]\n"
            )
            log.write_text(boot)
            clean = Path(tmp) / "server-w1.log"
            clean.write_text(boot)
            _FakeServer.log_path = log
            _FakeServer.max_tokens_seen = []
            server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                rc = smoke.main(
                    [
                        "--base-url", f"http://127.0.0.1:{server.server_port}/v1",
                        "--rows", "chat_plain,stream_chat_plain,regex",
                        "--out-dir", tmp,
                        "--server-log", str(log),
                        "--server-log", str(clean),
                        "--max-tokens", "1234",
                        "--timeout", "10",
                    ]
                )  # fmt: skip
            finally:
                server.shutdown()
            result = json.loads((Path(tmp) / "day0_smoke.json").read_text())
            statuses = {r["row"]: r["status"] for r in result["rows"]}
            self.assertEqual(
                statuses,
                {
                    "chat_plain": "pass",
                    "stream_chat_plain": "pass",
                    "regex": "refused",
                    # Only the compile logged during the run counts.
                    "server_log": "fail",
                },
            )
            self.assertIn("grammar backend is none", result["rows"][2]["reason"])
            files = result["rows"][3]["details"]["files"]
            self.assertEqual(files[str(log)]["details"]["serving_compiles"], 1)
            self.assertEqual(files[str(clean)]["status"], "pass")
            # The verdict names every log, not only the worst one.
            self.assertIn(
                "server-w1.log: 0 serving-time compiles", result["rows"][3]["reason"]
            )
            self.assertEqual(set(_FakeServer.max_tokens_seen), {1234})
            self.assertEqual(result["server_info"], {"speculative_algorithm": "NEXTN"})
            self.assertIn(
                "| regex | **refused** |", (Path(tmp) / "day0_smoke.md").read_text()
            )
            self.assertEqual(rc, 1)


class TestCli(CustomTestCase):
    def test_runs_standalone_without_sglang(self):
        """The TPU and GPU runners call the file directly, outside the repo's packages."""
        out = subprocess.run(
            [sys.executable, "-I", str(TOOL), "--list-rows"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertIn("needle_max", out)
        self.assertIn("(opt-in)", out)


if __name__ == "__main__":
    unittest.main()
