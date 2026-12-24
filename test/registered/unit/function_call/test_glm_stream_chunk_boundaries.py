"""Streamed GLM tool calls must not depend on how the output is chunked.

The `glm` and `glm47` cases of upstream's per-parser harness
(sgl-project/sglang#50609, test_streaming_chunk_boundaries.py), kept to the
GLM parsers because this tree registers a different parser set. The same
two-call model output is streamed three ways: one call per chunk, both calls in
one chunk, and one token per chunk. The client must receive both calls, each
name once and the full arguments, with no tool-call markup in the content.
"""

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import json
import re
import unittest
from collections import defaultdict
from typing import List, Tuple

import msgspec

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    Function,
    Tool,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="get_weather",
            description="Get the current weather in a city",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        ),
    ),
    Tool(
        type="function",
        function=Function(
            name="get_time",
            description="Get the current time in a timezone",
            parameters={
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        ),
    ),
]

EXPECTED_CALLS = [
    ("get_weather", {"city": "Paris", "unit": "celsius"}),
    ("get_time", {"timezone": "UTC"}),
]

MODES = ("one_call_per_chunk", "both_calls_in_one_chunk", "one_token_per_chunk")


class Sample(msgspec.Struct, frozen=True):
    """The model output for EXPECTED_CALLS, in one parser's format."""

    calls: Tuple[str, str]
    prefix: str = ""
    separator: str = ""
    suffix: str = ""
    # Markers that are a single token in the model's vocabulary.
    special_tokens: Tuple[str, ...] = ()

    def text(self) -> str:
        return self.prefix + self.separator.join(self.calls) + self.suffix

    def one_call_per_chunk(self) -> List[str]:
        first, second = self.calls
        return [self.prefix + first, self.separator + second + self.suffix]

    def both_calls_in_one_chunk(self) -> List[str]:
        return [self.text()]

    def one_token_per_chunk(self) -> List[str]:
        # Text between special tokens is split per character, which covers
        # every way a tokenizer can split it.
        if not self.special_tokens:
            return list(self.text())
        tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(map(re.escape, tokens)) + ")"
        chunks = []
        for part in re.split(pattern, self.text()):
            chunks.extend([part] if part in self.special_tokens else list(part))
        return chunks


def _calls(call: str, arg: str = "", arg_sep: str = "") -> Tuple[str, str]:
    """EXPECTED_CALLS rendered with the `call` template.

    `call` can use {i}, {name}, {args_json}, and {args}: each argument rendered
    with the `arg` template ({k}, {v}), joined by `arg_sep`.
    """
    return tuple(
        call.format(
            i=i,
            name=name,
            args_json=json.dumps(args),
            args=arg_sep.join(arg.format(k=k, v=v) for k, v in args.items()),
        )
        for i, (name, args) in enumerate(EXPECTED_CALLS)
    )


_ARG_TAGS = (
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
)

SAMPLES = {
    "glm": Sample(
        calls=_calls(
            "<tool_call>{name}\n{args}</tool_call>",
            "<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n",
        ),
        separator="\n",
        special_tokens=_ARG_TAGS,
    ),
    # zai-org/GLM-4.7
    "glm47": Sample(
        calls=_calls(
            "<tool_call>{name}{args}</tool_call>",
            "<arg_key>{k}</arg_key><arg_value>{v}</arg_value>",
        ),
        special_tokens=_ARG_TAGS,
    ),
}

_REQUEST = ChatCompletionRequest(
    model="test",
    messages=[{"role": "user", "content": "Weather in Paris and the time in UTC?"}],
    tools=TOOLS,
)


def _stream(parser_name: str, chunks: List[str]):
    """Feed chunks through the parser as the chat server does for a stream.

    Returns the streamed content and, per tool index, the names sent and the
    concatenated arguments.
    """
    parser = FunctionCallParser(tools=TOOLS, tool_call_parser=parser_name)
    results = [parser.parse_stream_chunk(chunk) for chunk in chunks]
    results.append(parser.parse_stream_end())

    content = "".join(text for text, _ in results)
    names, arguments = defaultdict(list), defaultdict(str)
    for _, calls in results:
        for call in calls:
            if call.name:
                names[call.tool_index].append(call.name)
            arguments[call.tool_index] += call.parameters

    # The server sends the arguments of the last call that were not streamed.
    flush = OpenAIServingChat._check_for_unstreamed_tool_args(
        None,
        parser,
        content={"meta_info": {"id": "chatcmpl-test"}},
        request=_REQUEST,
        index=0,
        created=0,
    )
    if flush:
        delta = json.loads(flush[len("data: ") :])["choices"][0]["delta"]
        for call in delta["tool_calls"]:
            arguments[call["index"]] += call["function"]["arguments"]
    return content, names, arguments


class TestStreamingChunkBoundaries(CustomTestCase):
    def test_glm47_eos_chunk_boundaries(self):
        first, second = SAMPLES["glm47"].calls
        for text in (
            "hello",
            "hello <",
            "hello <tool_",
            first,
            first + second,
            "Checking:" + first,
        ):
            normal, calls = FunctionCallParser(TOOLS, "glm47").parse_non_stream(text)
            expected = [(call.name, json.loads(call.parameters)) for call in calls]
            chunks = [
                [text[i : i + size] for i in range(0, len(text), size)]
                for size in (1, 2, 3, 7, len(text))
            ]
            chunks.extend([text[:cut], text[cut:]] for cut in range(len(text) + 1))
            for parts in chunks:
                with self.subTest(text=text, parts=parts):
                    content, names, arguments = _stream("glm47", parts)
                    self.assertEqual(content, normal)
                    actual = [
                        (names[i][0], json.loads(arguments[i])) for i in sorted(names)
                    ]
                    self.assertEqual(actual, expected)
                    self.assertTrue(all(len(name) == 1 for name in names.values()))

    def test_glm47_eos_does_not_repeat_or_expose_active_calls(self):
        first = SAMPLES["glm47"].calls[0]
        for text in ("hello", "hello <", first, first[:20], first[:-14]):
            parser = FunctionCallParser(TOOLS, "glm47")
            normal, calls = parser.parse_stream_chunk(text)
            tail, end_calls = parser.parse_stream_end()
            self.assertEqual(normal + tail, text if "<tool_call>" not in text else "")
            self.assertEqual(end_calls, [])
            self.assertEqual(parser.parse_stream_end(), ("", []))

    def test_samples_parse_without_streaming(self):
        for name, sample in SAMPLES.items():
            with self.subTest(parser=name):
                parser = FunctionCallParser(tools=TOOLS, tool_call_parser=name)
                content, calls = parser.parse_non_stream(sample.text())
                self.assertEqual(content.strip(), "")
                self.assertEqual(
                    [(c.name, json.loads(c.parameters)) for c in calls],
                    EXPECTED_CALLS,
                )

    def _check_stream(self, parser_name: str, chunks: List[str]):
        content, names, arguments = _stream(parser_name, chunks)
        self.assertEqual(content.strip(), "", "tool-call text leaked into content")
        self.assertEqual(sorted(arguments), list(range(len(EXPECTED_CALLS))))
        received = [
            (names.get(i), json.loads(arguments[i] or "{}")) for i in sorted(arguments)
        ]
        self.assertEqual(received, [([name], args) for name, args in EXPECTED_CALLS])


def _make_test(parser_name: str, mode: str):
    def test(self):
        self._check_stream(parser_name, getattr(SAMPLES[parser_name], mode)())

    return test


for _name in SAMPLES:
    for _mode in MODES:
        _test_name = "test_{}_{}".format(re.sub(r"\W", "_", _name), _mode)
        setattr(TestStreamingChunkBoundaries, _test_name, _make_test(_name, _mode))


if __name__ == "__main__":
    unittest.main()
