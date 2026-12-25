"""Kimi-K3.1 tool calls and structured output on TPU, on its real weights cut to four layers.

The kimi_k3 tool-call parser constrains every chat request that carries tools
with an XGrammar structural tag, so a server without a grammar backend answers
each of them with a 400. This file serves kimi_k3_1/four_layer.py (server.py's
path, XGrammar included, at one host's size) and checks:

* each constrained request generates only tokens its grammar admits: the test
  compiles the same grammar against the same tokenizer and replays the output
  ids through a matcher, and a request that stopped on its own must have ended
  the grammar;
* the OpenAI surface: tool_choice required and a named tool, with and without
  parallel calls, streamed and not, finish with tool_calls and calls that name a
  declared tool with arguments its schema admits; the streamed call is the
  non-streamed one; response_format json_schema finishes with JSON its schema
  admits; tool_choice none and auto are answered with a 200;
* constrained requests run in batches beside plain ones: a plain greedy request
  returns the same tokens before and after them, and a second round of the same
  traffic compiles no heavy program.

The four-layer model's text is meaningless: left alone it writes response text,
or whitespace inside JSON, until max_tokens and never completes a call. The
constrained requests therefore carry a logit_bias that steers its choice among
the tokens the grammar admits (close the empty response, close the call index,
take the JSON punctuation), so each grammar runs to its end. The bias picks
nothing the grammar would refuse, and the replay above still checks every token.
"""

import json
import os
import re
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.recompilation_gate import (
    check_no_serving_recompilation,
    fetch_recompilation_snapshot,
)
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

register_tpu_ci(
    est_time=1800,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "tool-call", "grammar"],
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmark.tpu.recipe.configs.kimi_k3_1 import four_layer  # noqa: E402

CONFIG_MODULE = "recipe/configs/kimi_k3_1/four_layer.py"
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
TIMEOUT = 600
MAX_TOKENS = 384
# The response channel opens in the prompt, so the grammar starts at once.
NO_THINKING = {"chat_template_kwargs": {"thinking": False}}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "enum": ["Paris", "Tokyo", "Lima"]},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}
CLOCK = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time in a time zone.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"zone": {"type": "string", "enum": ["UTC", "JST"]}},
            "required": ["zone"],
            "additionalProperties": False,
        },
    },
}
TOOLS = [WEATHER, CLOCK]
SCHEMAS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
MESSAGES = [{"role": "user", "content": "What is the weather in Paris in celsius?"}]
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Paris", "Tokyo", "Lima"]},
        "sky": {"type": "string", "enum": ["clear", "cloudy"]},
    },
    "required": ["city", "sky"],
    "additionalProperties": False,
}
PHONE_REGEX = r"[0-9]{3}-[0-9]{3}-[0-9]{4}"


def steering(tokenizer) -> tuple[dict, dict]:
    """logit_bias maps that make the meaningless model finish each grammar.

    Tool calls: <|close|> first, so the optional response before the tools
    section closes empty and a parallel tools section closes after one call; the
    special <|sep|>, as a <|sep|> spelled in text ends in the token '><', which
    starts the next marker in text where <|close|> cannot follow; then '"', which
    ends the call index (digits otherwise repeat until max_tokens). JSON: the
    punctuation that ends each whitespace run in the object. The biases dwarf any
    logit.
    """

    def token(text: str) -> str:
        ids = tokenizer.encode(text, allowed_special="all")
        assert len(ids) == 1, f"{text!r} is {ids}, not one token"
        return str(ids[0])

    calls = {token("<|close|>"): 2e4, token("<|sep|>"): 1e4, token('"'): 1e4}
    json_object = {token(c): 1e4 for c in ('"', ":", ",", "}")}
    return calls, json_object


def schema_failures(arguments: dict, schema: dict) -> list[str]:
    """What in arguments the (flat, enum-only) schema does not admit."""
    failures = [f"missing {key}" for key in schema["required"] if key not in arguments]
    for key, value in arguments.items():
        allowed = schema["properties"].get(key)
        if allowed is None:
            failures.append(f"undeclared {key}")
        elif "enum" in allowed and value not in allowed["enum"]:
            failures.append(f"{key}={value!r} not in {allowed['enum']}")
    return failures


def call_failures(tool_calls: list, allowed_names: set) -> list[str]:
    failures = []
    for call in tool_calls:
        name = call["function"]["name"]
        if name not in allowed_names:
            failures.append(f"called {name!r}, not one of {sorted(allowed_names)}")
            continue
        try:
            arguments = json.loads(call["function"]["arguments"])
        except json.JSONDecodeError as error:
            failures.append(f"{name} arguments are not JSON: {error}")
            continue
        failures += [f"{name}: {f}" for f in schema_failures(arguments, SCHEMAS[name])]
    return failures


def _post(path: str, body: dict, *, stream: bool = False) -> requests.Response:
    return requests.post(BASE_URL + path, json=body, timeout=TIMEOUT, stream=stream)


def chat(**body) -> dict:
    response = _post(
        "/v1/chat/completions",
        {
            "messages": MESSAGES,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            **NO_THINKING,
            **body,
        },
    )
    assert response.status_code == 200, f"HTTP {response.status_code}: {response.text}"
    return response.json()["choices"][0]


def constrained(kind: str, value: str, bias: dict | None) -> dict:
    return {"max_new_tokens": MAX_TOKENS, kind: value} | (
        {"logit_bias": bias} if bias else {}
    )


def generate(sampling: dict, text: str = "My phone number is") -> dict:
    response = _post(
        "/generate",
        {"text": text, "sampling_params": {"temperature": 0, **sampling}},
    )
    assert response.status_code == 200, f"HTTP {response.status_code}: {response.text}"
    return response.json()


class GrammarReplay:
    """The server's grammar backend over the model's tokenizer, in the test process."""

    def __init__(self, model_path: str, revision: str):
        from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
        from sglang.srt.hf_transformers.config import get_config
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        self.tokenizer = get_tokenizer(
            model_path, trust_remote_code=True, revision=revision
        )
        # As the scheduler builds it: the model's vocabulary and EOS ids.
        text_config = get_config(
            model_path, trust_remote_code=True, revision=revision
        ).text_config
        eos = text_config.eos_token_id
        self.backend = XGrammarGrammarBackend(
            self.tokenizer,
            vocab_size=text_config.vocab_size,
            model_eos_token_ids=eos if isinstance(eos, list) else [eos],
        )

    def failures(self, kind: str, value: str, output_ids, finish_reason) -> list[str]:
        """Tokens of output_ids the grammar rejects, and a stop before its end."""
        dispatch = {
            "json_schema": self.backend.dispatch_json,
            "regex": self.backend.dispatch_regex,
            "structural_tag": self.backend.dispatch_structural_tag,
        }[kind]
        matcher = dispatch(value).matcher
        for position, token in enumerate(output_ids):
            if matcher.is_terminated():
                return [f"token {token} at {position} follows the grammar's end"]
            if not matcher.accept_token(token):
                text = self.tokenizer.decode(output_ids[: position + 1])
                return [f"token {token} at {position} rejected after {text!r}"]
        # A stop the client asked for nothing about: EOS, which the mask admits
        # only where the grammar may end.
        if finish_reason.get("type") == "stop" and not matcher.is_terminated():
            stops = self.backend._tokenizer_info.stop_token_ids
            if not any(matcher.accept_token(token) for token in stops):
                return [f"stopped ({finish_reason}) where the grammar cannot end"]
        return []


class TestKimiK31FourLayerTools(TPULauncherTestCase):
    config_module = CONFIG_MODULE
    base_url = BASE_URL
    runtime_envs = {"SGLANG_TPU_CHECK_RECOMPILATION": "1"}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.replay = GrammarReplay(four_layer.MODEL_PATH, four_layer.MODEL_REVISION)
        cls.steer_calls, cls.steer_json = steering(cls.replay.tokenizer)
        cls.plain = generate({"max_new_tokens": 32}, text="The capital of France is")

    def test_tool_choice_required_and_named(self):
        cases = {
            "required": ("required", {"get_weather", "get_time"}),
            "named": (
                {"type": "function", "function": {"name": "get_time"}},
                {"get_time"},
            ),
        }
        for label, (tool_choice, names) in cases.items():
            for parallel in (False, True):
                with self.subTest(case=label, parallel_tool_calls=parallel):
                    choice = chat(
                        tools=TOOLS,
                        tool_choice=tool_choice,
                        parallel_tool_calls=parallel,
                        logit_bias=self.steer_calls,
                    )
                    calls = choice["message"].get("tool_calls") or []
                    print(
                        f"[{label} parallel={parallel}] {choice['finish_reason']}: {calls}"
                    )
                    self.assertEqual(choice["finish_reason"], "tool_calls")
                    self.assertTrue(calls)
                    if not parallel:
                        self.assertEqual(len(calls), 1)
                    self.assertEqual(call_failures(calls, names), [])

    def test_tool_choice_none_and_auto(self):
        none = chat(tools=TOOLS, tool_choice="none")
        self.assertFalse(none["message"].get("tool_calls"))
        auto = chat(tools=TOOLS, tool_choice="auto")
        print(f"[auto] {auto['finish_reason']}: {auto['message']}")
        self.assertEqual(
            call_failures(auto["message"].get("tool_calls") or [], set(SCHEMAS)), []
        )

    def test_streamed_tool_call(self):
        request = {
            "tools": TOOLS,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "logit_bias": self.steer_calls,
        }
        response = _post(
            "/v1/chat/completions",
            {
                "messages": MESSAGES,
                "temperature": 0,
                "max_tokens": MAX_TOKENS,
                "stream": True,
                **NO_THINKING,
                **request,
            },
            stream=True,
        )
        self.assertEqual(response.status_code, 200, response.text)
        calls: dict[int, dict] = {}
        finish = None
        for line in response.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            choice = json.loads(line[len(b"data: ") :])["choices"][0]
            finish = choice.get("finish_reason") or finish
            for delta in choice["delta"].get("tool_calls") or []:
                call = calls.setdefault(
                    delta["index"], {"function": {"name": "", "arguments": ""}}
                )
                function = delta.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
        print(f"[stream] {finish}: {calls}")
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(len(calls), 1)
        self.assertEqual(call_failures(list(calls.values()), set(SCHEMAS)), [])
        # Greedy, so the same request unstreamed makes the same call.
        whole = chat(**request)["message"]["tool_calls"]
        self.assertEqual(
            [
                (c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in whole
            ],
            [
                (c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in calls.values()
            ],
        )

    def test_response_format_json_schema(self):
        choice = chat(
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": ANSWER_SCHEMA},
            },
            logit_bias=self.steer_json,
        )
        print(
            f"[json_schema] {choice['finish_reason']}: {choice['message']['content']!r}"
        )
        self.assertEqual(choice["finish_reason"], "stop")
        answer = json.loads(choice["message"]["content"])
        self.assertEqual(schema_failures(answer, ANSWER_SCHEMA), [])

    def constrained_cases(self) -> dict:
        from sglang.srt.entrypoints.openai.protocol import Tool
        from sglang.srt.function_call.kimik3_structural_tag import (
            get_kimik3_structural_tag,
        )

        tag = get_kimik3_structural_tag(
            [Tool(**tool) for tool in TOOLS], tool_choice="required"
        ).model_dump_json(by_alias=True)
        return {
            "regex": ("regex", PHONE_REGEX, None),
            "json_schema": ("json_schema", json.dumps(ANSWER_SCHEMA), self.steer_json),
            "structural_tag": ("structural_tag", tag, self.steer_calls),
        }

    def test_every_generated_token_is_admitted(self):
        """The served mask, checked token by token against a fresh matcher."""
        cases = self.constrained_cases()
        with ThreadPoolExecutor(len(cases) + 3) as pool:
            served = {
                label: pool.submit(generate, constrained(kind, value, bias))
                for label, (kind, value, bias) in cases.items()
            }
            # Plain requests in the same batches.
            plain = [
                pool.submit(generate, {"max_new_tokens": 48}, f"Count to {i}:")
                for i in range(3)
            ]
            results = {label: future.result() for label, future in served.items()}
            for future in plain:
                future.result()
        for label, (kind, value, _) in cases.items():
            with self.subTest(case=label):
                result = results[label]
                meta = result["meta_info"]
                print(f"[{label}] {meta['finish_reason']}: {result['text']!r}")
                self.assertEqual(meta["finish_reason"]["type"], "stop")
                self.assertEqual(
                    self.replay.failures(
                        kind, value, result["output_ids"], meta["finish_reason"]
                    ),
                    [],
                )
        self.assertRegex(results["regex"]["text"], f"^{PHONE_REGEX}$")

    def test_zz_plain_output_unchanged_and_no_steady_state_compiles(self):
        """Runs last: the same requests again compile nothing heavy.

        A batch's programs depend on how many requests share it, and concurrent
        requests batch differently from run to run, so every request goes alone:
        a first pass loads or compiles its programs, the second must not compile.
        """
        for repeat in range(2):
            if repeat:
                baseline = {BASE_URL: fetch_recompilation_snapshot(BASE_URL)}
            for kind, value, bias in self.constrained_cases().values():
                generate(constrained(kind, value, bias))
            self.test_tool_choice_required_and_named()
        failures = check_no_serving_recompilation(
            BASE_URL, baseline=baseline, only_heavy=True, fail_on_cache_load=False
        )
        self.assertEqual(failures, [])
        again = generate({"max_new_tokens": 32}, text="The capital of France is")
        self.assertEqual(again["output_ids"], self.plain["output_ids"])
        self.assertTrue(re.search(r"\S", again["text"]) or again["output_ids"])


if __name__ == "__main__":
    unittest.main()
