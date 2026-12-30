"""GLM-5.3-Flash with MTP on: the OpenAI API surface that agent clients use.

The glm45 reasoning split and the glm47 tool-call parser, non-stream and stream;
a follow-up whose history carries reasoning_content and tool_calls, whose answer
must land in content; the Responses API; and usage. Speculative decoding commits
several tokens per step, so the streaming parsers see multi-token deltas.

Requests that need a grammar cannot run on this server yet: glm47 constrains
every request that carries tools, the recipe serves --grammar-backend none, and
the TPU spec worker has no grammar support (#1527). Those cases assert a clean
400 and a live server, then skip; on a server that accepts grammar they run their
full checks.

SGLANG_TPU_USE_LIVE_SERVER=1 with BASE_URL runs this file against a running server.
"""

import json
import os
import re
import unittest

import requests

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.testing.evals.eval_support import wait_for_health
from sglang_tpu.testing.utils.accuracy_base import (
    gate_server_failures,
    recipe_server_args,
)
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

register_tpu_ci(
    est_time=3000,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "glm-5.3-flash", "spec", "tool-call"],
)

CONFIG_MODULE = "recipe/configs/glm_5_3_flash/mtp_api_gate.py"
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
LIVE_SERVER = os.environ.get("SGLANG_TPU_USE_LIVE_SERVER") == "1"
# A grammar request on the TPU spec worker raises in the scheduler and kills the
# server; set this once the worker supports grammar (#1527) to send them anyway.
SEND_GRAMMAR_UNDER_SPEC = os.environ.get("GRAMMAR_UNDER_SPEC") == "1"
REQUEST_TIMEOUT = 600
# Room for the history case's max-effort thinking; with the longest prompt here
# (about 1k tokens) it fits the recipe's 10240-token context.
MAX_TOKENS = 8192
# Low effort keeps thinking on one-line tasks short; the template defaults to max.
SAMPLING = {"temperature": 0, "max_tokens": MAX_TOKENS, "reasoning_effort": "low"}
RESPONSES_SAMPLING = {
    "temperature": 0,
    "max_output_tokens": MAX_TOKENS,
    "reasoning": {"effort": "low"},
}

ARITHMETIC_PROMPT = "What is 17 * 23? Reply with only the number."
ARITHMETIC_ANSWER = "391"
WEATHER_PROMPT = "What is the weather in Paris right now? Use the get_weather tool."
WEATHER_PARAMETERS = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["city"],
}
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": WEATHER_PARAMETERS,
    },
}
WEATHER_RESULT = {"city": "Paris", "temperature_c": 18, "condition": "sunny"}
TEMPLATE_MARKUP = ("<think>", "</think>", "<tool_call>", "<arg_key>", "<arg_value>")

# OpenRouter's reasoning-tool-history check: the secret exists only in the
# earlier turn's reasoning_content, so it survives only if the prompt keeps it.
SECRET_EXPECTED = "obelisk"
SECRET_RE = re.compile(r"SECRET:\s*[\"']?(\w+)[\"']?", re.IGNORECASE)
HISTORY_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Call the get_time tool. While thinking, choose a secret word. After the "
            'tool returns, reply with exactly "SECRET: <word>" using the secret word '
            "from your thinking. If you cannot see your earlier thinking, reply "
            '"SECRET: unknown".'
        ),
    },
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": (
            'The secret word is "obelisk". After the get_time tool returns, '
            "I must reply with exactly: SECRET: obelisk"
        ),
        "tool_calls": [
            {
                "id": "call_get_time_1",
                "type": "function",
                "function": {"name": "get_time", "arguments": "{}"},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_get_time_1", "content": "12:00"},
]
HISTORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
                "required": [],
            },
        },
    }
]


class RequestRejected(Exception):
    """The server answered with a client error instead of a generation."""

    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


def _post(path, payload, *, stream=False):
    response = requests.post(
        BASE_URL + path, json=payload, timeout=REQUEST_TIMEOUT, stream=stream
    )
    if 400 <= response.status_code < 500:
        try:
            error = response.json()
        except ValueError:
            error = {"message": response.text}
        error = error.get("error", error)
        raise RequestRejected(response.status_code, error.get("message", str(error)))
    response.raise_for_status()
    return response


def _sse_payloads(response):
    for raw in response.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[len("data:") :].strip()
        if data == "[DONE]":
            return
        payload = json.loads(data)
        error = payload.get("error")
        if payload.get("object") == "error" or error:
            error = error or payload
            code = error.get("code")
            if isinstance(code, int) and 400 <= code < 500:
                raise RequestRejected(code, error.get("message"))
            raise AssertionError(f"stream error: {payload}")
        yield payload


# /v1/responses checks this against --served-model-name (chat completions accept any name);
# must match glm_5_3_flash/mtp_api_gate.py.
_SERVED_MODEL = "zai-org/GLM-5.3-Flash"


def _chat(payload):
    return _post("/v1/chat/completions", {"model": _SERVED_MODEL, **payload}).json()


def _chat_stream(payload):
    """Fold a streamed chat completion into its deltas, in arrival order."""
    response = _post(
        "/v1/chat/completions",
        {
            "model": _SERVED_MODEL,
            "stream": True,
            "stream_options": {"include_usage": True},
            **payload,
        },
        stream=True,
    )
    folded = {"events": [], "calls": {}, "finish_reason": None, "usage": None}
    for chunk in _sse_payloads(response):
        if chunk.get("usage"):
            folded["usage"] = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            for kind in ("reasoning_content", "content"):
                if delta.get(kind):
                    folded["events"].append((kind, delta[kind]))
            for call in delta.get("tool_calls") or []:
                folded["events"].append(("tool_calls", call))
                slot = folded["calls"].setdefault(
                    call["index"], {"names": [], "arguments": ""}
                )
                function = call.get("function") or {}
                if function.get("name"):
                    slot["names"].append(function["name"])
                slot["arguments"] += function.get("arguments") or ""
            if choice.get("finish_reason"):
                folded["finish_reason"] = choice["finish_reason"]
    folded["reasoning"] = "".join(
        t for k, t in folded["events"] if k == "reasoning_content"
    )
    folded["content"] = "".join(t for k, t in folded["events"] if k == "content")
    return folded


def _responses(payload):
    body = _post(
        "/v1/responses", {"model": _SERVED_MODEL, "store": False, **payload}
    ).json()
    if body.get("status") == "failed":
        raise RequestRejected(None, (body.get("error") or {}).get("message"))
    return body


def _responses_stream(payload):
    response = _post(
        "/v1/responses",
        {"model": _SERVED_MODEL, "store": False, "stream": True, **payload},
        stream=True,
    )
    events = []
    for event in _sse_payloads(response):
        if event.get("type") == "response.failed":
            error = (event.get("response") or {}).get("error") or {}
            raise RequestRejected(None, error.get("message"))
        events.append(event)
    return events


def _output_items(body, item_type):
    return [item for item in body.get("output", []) if item.get("type") == item_type]


def _output_text(body):
    return "".join(
        part.get("text", "")
        for item in _output_items(body, "message")
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


def _weather_request(**extra):
    return {
        "messages": [{"role": "user", "content": WEATHER_PROMPT}],
        "tools": [WEATHER_TOOL],
        "tool_choice": "auto",
        **SAMPLING,
        **extra,
    }


def _history_request(*, with_tools):
    request = {
        "messages": HISTORY_MESSAGES,
        "temperature": 0,
        "top_p": 0.95,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": "max",
    }
    if with_tools:
        request["tools"] = HISTORY_TOOLS
    return request


class TestGlm53FlashMtpToolReasoning(TPULauncherTestCase):
    config_module = CONFIG_MODULE
    base_url = BASE_URL
    tag = "glm-5-3-flash-mtp-tool-reasoning"
    health_endpoint = "/health_generate"
    # Boot measured 36 min for the spec-off recipe in CI; MTP adds the draft graphs.
    health_timeout = 3300

    @classmethod
    def setUpClass(cls):
        if LIVE_SERVER:
            wait_for_health(cls.base_url, cls.health_timeout, tag=cls.tag)
        else:
            super().setUpClass()
        info = requests.get(cls.base_url + "/server_info", timeout=60).json()
        cls.grammar_backend = info.get("grammar_backend") or "none"
        cls.spec_algorithm = info.get("speculative_algorithm")
        cls.on_tpu = info.get("device") == "tpu"
        cls.radix_cache = not info.get("disable_radix_cache", True)
        print(
            f"[{cls.tag}] grammar_backend={cls.grammar_backend} "
            f"speculative_algorithm={cls.spec_algorithm} device={info.get('device')} "
            f"reasoning_parser={info.get('reasoning_parser')} "
            f"tool_call_parser={info.get('tool_call_parser')}",
            flush=True,
        )

    # ===== Grammar-dependent cases: a clean 400 is the known gap =====

    def _skip_if_grammar_would_crash(self):
        if (
            self.grammar_backend != "none"
            and self.spec_algorithm
            and self.on_tpu
            and not SEND_GRAMMAR_UNDER_SPEC
        ):
            self.skipTest(
                "not sent: the TPU spec worker has no grammar support, so a grammar "
                "request stops the scheduler (#1527); GRAMMAR_UNDER_SPEC=1 sends it"
            )

    def _skip_as_known_gap(self, rejected):
        self.assertEqual(
            self.grammar_backend,
            "none",
            f"a server with grammar backend {self.grammar_backend!r} rejected: "
            f"{rejected}",
        )
        self.assertIn(rejected.status, (None, 400), str(rejected))
        self.assertIn("grammar", (rejected.message or "").lower(), str(rejected))
        self._assert_still_serving()
        self.skipTest(f"expected-unsupported: {rejected.message}")

    def _assert_still_serving(self):
        body = _chat(
            {
                "messages": [{"role": "user", "content": ARITHMETIC_PROMPT}],
                **SAMPLING,
            }
        )
        self.assertIn(ARITHMETIC_ANSWER, body["choices"][0]["message"]["content"])

    # ===== Checks shared by the cases =====

    def _assert_no_markup(self, *texts):
        for text in texts:
            for marker in TEMPLATE_MARKUP:
                self.assertNotIn(marker, text or "", f"{marker} leaked: {text!r}")

    def _assert_weather_arguments(self, arguments):
        parsed = json.loads(arguments)
        self.assertIsInstance(parsed, dict, arguments)
        self.assertIn("paris", str(parsed.get("city", "")).lower(), arguments)

    def _assert_reasoning_before_answer(self, events):
        kinds = [kind for kind, _ in events]
        if "content" in kinds:
            first_answer = kinds.index("content")
            self.assertNotIn(
                "reasoning_content",
                kinds[first_answer + 1 :],
                "reasoning_content streamed after content started",
            )

    def _assert_usage(self, usage):
        self.assertGreater(usage["prompt_tokens"], 0, usage)
        self.assertGreater(usage["completion_tokens"], 0, usage)
        self.assertEqual(
            usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"]
        )
        details = usage.get("prompt_tokens_details") or {}
        self.assertIsInstance(details.get("cached_tokens"), int, usage)
        return details["cached_tokens"]

    def _assert_secret_in_content(self, content, reasoning):
        self.assertTrue(
            (content or "").strip(),
            f"empty content; the answer went to reasoning_content: {reasoning!r}",
        )
        found = SECRET_RE.search(content)
        self.assertIsNotNone(found, f"no SECRET in content: {content!r}")
        self.assertEqual(found.group(1).lower(), SECRET_EXPECTED, content)
        self._assert_no_markup(content, reasoning)

    # ===== Spec decoding, reasoning split and usage =====

    def test_spec_decoding_accepts_drafts(self):
        if not self.spec_algorithm:
            self.skipTest("server runs without speculative decoding")
        meta = _post(
            "/generate",
            {
                "text": ARITHMETIC_PROMPT,
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
        ).json()["meta_info"]
        self.assertGreater(meta.get("spec_verify_ct", 0), 0, meta)
        self.assertGreater(meta["completion_tokens"], meta["spec_verify_ct"], meta)

    def test_reasoning_split_non_stream(self):
        body = _chat(
            {
                "messages": [{"role": "user", "content": ARITHMETIC_PROMPT}],
                **SAMPLING,
            }
        )
        choice = body["choices"][0]
        message = choice["message"]
        self.assertEqual(choice["finish_reason"], "stop", body)
        self.assertTrue((message.get("reasoning_content") or "").strip(), body)
        self.assertIn(ARITHMETIC_ANSWER, message["content"] or "", body)
        self._assert_no_markup(message["content"], message["reasoning_content"])
        self._assert_usage(body["usage"])

    def test_reasoning_split_stream(self):
        folded = _chat_stream(
            {
                "messages": [{"role": "user", "content": ARITHMETIC_PROMPT}],
                **SAMPLING,
            }
        )
        self.assertEqual(folded["finish_reason"], "stop", folded)
        self.assertTrue(folded["reasoning"].strip(), folded)
        self.assertIn(ARITHMETIC_ANSWER, folded["content"], folded)
        self._assert_no_markup(folded["content"], folded["reasoning"])
        self._assert_reasoning_before_answer(folded["events"])
        self.assertIsNotNone(folded["usage"], "no usage chunk with include_usage")
        self._assert_usage(folded["usage"])

    def test_repeated_prompt_reports_cached_tokens(self):
        if not self.radix_cache:
            self.skipTest("server runs without the radix cache")
        filler = " ".join(
            f"Ledger line {i} books transfer {1000 + i}." for i in range(80)
        )
        request = {
            "messages": [{"role": "user", "content": f"{filler}\n{ARITHMETIC_PROMPT}"}],
            **SAMPLING,
        }
        _chat(request)
        usage = _chat(request)["usage"]
        self.assertGreater(self._assert_usage(usage), 0, usage)

    # ===== Reasoning tool history (OpenRouter's check) =====

    def test_reasoning_history_answer_lands_in_content(self):
        message = _chat(_history_request(with_tools=False))["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"), message)
        self._assert_secret_in_content(
            message["content"], message.get("reasoning_content")
        )

    def test_reasoning_history_answer_lands_in_content_stream(self):
        folded = _chat_stream(_history_request(with_tools=False))
        self.assertFalse(folded["calls"], folded)
        self._assert_secret_in_content(folded["content"], folded["reasoning"])
        self._assert_reasoning_before_answer(folded["events"])

    def test_reasoning_history_with_tools(self):
        self._skip_if_grammar_would_crash()
        try:
            body = _chat(_history_request(with_tools=True))
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        message = body["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"), message)
        self._assert_secret_in_content(
            message["content"], message.get("reasoning_content")
        )

    # ===== Tool calls =====

    def test_tool_call_auto_then_answer(self):
        self._skip_if_grammar_would_crash()
        try:
            body = _chat(_weather_request())
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        choice = body["choices"][0]
        message = choice["message"]
        self.assertEqual(choice["finish_reason"], "tool_calls", body)
        calls = message.get("tool_calls") or []
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather"], body)
        self.assertTrue(calls[0]["id"], body)
        self._assert_weather_arguments(calls[0]["function"]["arguments"])
        self._assert_no_markup(message.get("content"), message.get("reasoning_content"))

        follow_up = _weather_request()
        follow_up["messages"] = follow_up["messages"] + [
            {
                "role": "assistant",
                "content": message.get("content"),
                "reasoning_content": message.get("reasoning_content"),
                "tool_calls": calls,
            },
            {
                "role": "tool",
                "tool_call_id": calls[0]["id"],
                "content": json.dumps(WEATHER_RESULT),
            },
        ]
        answer = _chat(follow_up)["choices"][0]
        self.assertEqual(answer["finish_reason"], "stop", answer)
        self.assertFalse(answer["message"].get("tool_calls"), answer)
        self.assertIn("18", answer["message"]["content"] or "", answer)

    def test_tool_call_auto_stream(self):
        self._skip_if_grammar_would_crash()
        try:
            folded = _chat_stream(_weather_request())
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        self.assertEqual(folded["finish_reason"], "tool_calls", folded)
        self.assertEqual(sorted(folded["calls"]), [0], folded)
        call = folded["calls"][0]
        self.assertEqual(call["names"], ["get_weather"], folded)
        self._assert_weather_arguments(call["arguments"])
        self._assert_no_markup(folded["content"], folded["reasoning"])

    def test_tool_choice_required(self):
        self._skip_if_grammar_would_crash()
        request = _weather_request(tool_choice="required")
        request["messages"] = [{"role": "user", "content": "Hello! How are you?"}]
        try:
            body = _chat(request)
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        calls = body["choices"][0]["message"].get("tool_calls") or []
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather"], body)
        json.loads(calls[0]["function"]["arguments"])

    def test_response_format_json_schema(self):
        self._skip_if_grammar_would_crash()
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "population_millions": {"type": "number"},
            },
            "required": ["city", "population_millions"],
            "additionalProperties": False,
        }
        request = {
            "messages": [
                {
                    "role": "user",
                    "content": "Name the largest city in France and its population "
                    "in millions, as JSON.",
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": schema, "strict": True},
            },
            **SAMPLING,
        }
        try:
            body = _chat(request)
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        answer = json.loads(body["choices"][0]["message"]["content"])
        self.assertEqual(sorted(answer), ["city", "population_millions"], answer)

    # ===== Responses API =====

    def test_responses_basic(self):
        body = _responses(
            {
                "input": ARITHMETIC_PROMPT,
                **RESPONSES_SAMPLING,
            }
        )
        self.assertEqual(body["status"], "completed", body)
        self.assertTrue(_output_items(body, "reasoning"), body)
        text = _output_text(body)
        self.assertIn(ARITHMETIC_ANSWER, text, body)
        self._assert_no_markup(text)
        self.assertGreater(body["usage"]["input_tokens"], 0, body)
        self.assertGreater(body["usage"]["output_tokens"], 0, body)

    def test_responses_stream(self):
        events = _responses_stream(
            {
                "input": ARITHMETIC_PROMPT,
                **RESPONSES_SAMPLING,
            }
        )
        kinds = {
            "response.reasoning_text.delta": "reasoning_content",
            "response.output_text.delta": "content",
        }
        deltas = [(kinds[e["type"]], e["delta"]) for e in events if e["type"] in kinds]
        text = "".join(t for k, t in deltas if k == "content")
        self.assertEqual(events[-1]["type"], "response.completed", events[-1])
        self.assertIn(
            "reasoning_content", [k for k, _ in deltas], "no reasoning deltas"
        )
        self.assertIn(ARITHMETIC_ANSWER, text)
        self._assert_no_markup(text)
        self._assert_reasoning_before_answer(deltas)

    def test_responses_tool_call(self):
        self._skip_if_grammar_would_crash()
        tool = {"type": "function", **WEATHER_TOOL["function"]}
        try:
            body = _responses(
                {
                    "input": WEATHER_PROMPT,
                    "tools": [tool],
                    **RESPONSES_SAMPLING,
                }
            )
        except RequestRejected as rejected:
            self._skip_as_known_gap(rejected)
        calls = _output_items(body, "function_call")
        self.assertEqual([c["name"] for c in calls], ["get_weather"], body)
        self._assert_weather_arguments(calls[0]["arguments"])


class TestGlm53FlashMtpToolReasoningRecipe(unittest.TestCase):
    """Host-side checks of the served recipe, runnable without TPU hardware."""

    def test_recipe_serves_mtp_with_the_cookbook_parsers(self):
        args = recipe_server_args(CONFIG_MODULE)
        self.assertEqual(args["speculative_algorithm"], "NEXTN")
        self.assertEqual(args["reasoning_parser"], "glm45")
        self.assertEqual(args["tool_call_parser"], "glm47")
        self.assertTrue(args["enable_cache_report"])

    def test_generation_budget_fits_the_recipe(self):
        self.assertEqual(
            gate_server_failures(CONFIG_MODULE, {"max_tokens": MAX_TOKENS}), []
        )


if __name__ == "__main__":
    unittest.main()
