# SPDX-License-Identifier: Apache-2.0
"""Unit tests for early HTTP 200 header flushing on disaggregated Prefill streams."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from sglang.srt.entrypoints.openai.serving_chat import _ClosingStreamingResponse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks.prefill_streaming_headers import _early_prefill_stream_headers

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeWire:
    def headers(self):
        return None


class _FakeChatWire:
    def new_response(self, request, created):
        return _FakeWire()


class _FakeServingChat:
    def __init__(self, mode: str, *, gate: asyncio.Event | None = None, fail=False):
        self.chat_wire = _FakeChatWire()
        self.tokenizer_manager = SimpleNamespace(
            server_args=SimpleNamespace(disaggregation_mode=mode),
            create_abort_task=lambda req: None,
        )
        self._gate = gate
        self._fail = fail
        self.original_called = False
        self.closed = False

    async def _generate_chat_stream(self, adapted_request, request, raw_request, wire):
        try:
            if self._gate is not None:
                await self._gate.wait()
            if self._fail:
                raise ValueError("context length exceeded")
            yield 'data: {"choices": []}\n\n'
            yield "data: [DONE]\n\n"
        finally:
            self.closed = True

    async def _original(self, adapted_request, request, raw_request):
        self.original_called = True
        return "ORIGINAL_RESULT"


def test_early_stream_headers_env_defaults_disabled():
    assert tpu_envs.SGLANG_TPU_PREFILL_EARLY_STREAM_HEADERS.default is False


def test_prefill_flushes_comment_frame_before_engine_finishes():
    async def run():
        gate = asyncio.Event()
        serving = _FakeServingChat("prefill", gate=gate)
        req = SimpleNamespace(logprobs=False)
        adapted = SimpleNamespace(return_logprob=False)

        t0 = time.monotonic()
        resp = await _early_prefill_stream_headers(
            _FakeServingChat._original, serving, adapted, req, None
        )
        assert isinstance(resp, _ClosingStreamingResponse)
        assert not serving.original_called
        assert time.monotonic() - t0 < 0.05

        it = resp.body_iterator
        first = await asyncio.wait_for(it.__anext__(), timeout=0.1)
        assert first == ": prefill-accepted\n\n"

        # Engine stream is still blocked on gate; releasing it drains normally.
        gate.set()
        rest = [chunk async for chunk in it]
        assert rest == ['data: {"choices": []}\n\n', "data: [DONE]\n\n"]
        assert serving.closed

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "logprobs", "return_logprob"),
    [
        ("decode", False, False),
        ("null", False, False),
        ("prefill", True, False),
        ("prefill", False, True),
    ],
)
def test_falls_back_to_original_for_non_prefill_or_logprobs(
    mode, logprobs, return_logprob
):
    async def run():
        serving = _FakeServingChat(mode)
        req = SimpleNamespace(logprobs=logprobs)
        adapted = SimpleNamespace(return_logprob=return_logprob)

        res = await _early_prefill_stream_headers(
            _FakeServingChat._original, serving, adapted, req, None
        )
        assert res == "ORIGINAL_RESULT"
        assert serving.original_called

    asyncio.run(run())


def test_prefill_validation_error_after_early_headers_yields_sse_error():
    async def run():
        serving = _FakeServingChat("prefill", fail=True)
        req = SimpleNamespace(logprobs=False)
        adapted = SimpleNamespace(return_logprob=False)

        resp = await _early_prefill_stream_headers(
            _FakeServingChat._original, serving, adapted, req, None
        )
        chunks = [chunk async for chunk in resp.body_iterator]
        assert chunks[0] == ": prefill-accepted\n\n"
        assert "context length exceeded" in chunks[1]
        assert chunks[-1] == "data: [DONE]\n\n"
        assert serving.closed

    asyncio.run(run())
