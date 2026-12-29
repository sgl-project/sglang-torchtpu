# SPDX-License-Identifier: Apache-2.0
"""Flush HTTP 200 headers immediately for disaggregated Prefill chat streams.

Why:
    ``OpenAIServingChat._handle_streaming_request`` awaits the first engine
    chunk (``await generator.__anext__()``) before returning a
    ``StreamingResponse``. On disaggregated Prefill, no chunk arrives until the
    entire prefill + KV transfer completes and round-trips through
    DetokenizerManager. Under pipelined ``SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1``,
    Decode starts streaming tokens 0.5-2.0s before Prefill sends its HTTP 200
    headers, so routers awaiting both upstream headers (such as MiniLB) buffer
    Decode's early tokens in TCP and deliver them in one burst (inflating TTFT
    and dropping short-decode ITL measurements).
How:
    AROUND hook on
    ``sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._handle_streaming_request``.
    When ``disaggregation_mode == "prefill"`` and logprobs are not requested,
    returns ``_ClosingStreamingResponse`` immediately and emits a standard SSE
    comment frame (``: prefill-accepted\\n\\n``) so the ASGI server flushes HTTP
    200 headers before awaiting the engine stream. Decode still validates and
    returns HTTP 400 on invalid requests before the router commits HTTP 200.
Upstream PR or issue:
    Pending upstream seam for early-header streaming on disaggregated Prefill
    in ``OpenAIServingChat._handle_streaming_request``.
Remove when:
    Upstream ``OpenAIServingChat._handle_streaming_request`` skips the
    pre-header ``__anext__()`` wait on disaggregated Prefill (or exposes a
    supported seam).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)


async def _early_prefill_stream_headers(
    original_fn: Callable,
    self: Any,
    adapted_request: Any,
    request: Any,
    raw_request: Any,
) -> Any:
    server_args = getattr(getattr(self, "tokenizer_manager", None), "server_args", None)
    if getattr(server_args, "disaggregation_mode", None) != "prefill":
        return await original_fn(self, adapted_request, request, raw_request)
    if getattr(request, "logprobs", False) or getattr(
        adapted_request, "return_logprob", False
    ):
        return await original_fn(self, adapted_request, request, raw_request)

    from sglang.srt.entrypoints.openai.serving_chat import _ClosingStreamingResponse

    wire_response = self.chat_wire.new_response(request, created=int(time.time()))
    generator = self._generate_chat_stream(
        adapted_request, request, raw_request, wire=wire_response
    )

    async def stream_with_early_headers():
        try:
            # A standard SSE comment flushes HTTP 200 headers immediately on
            # ASGI servers (uvicorn/h11/httptools) that buffer headers until
            # the first body frame, while remaining a no-op for SSE parsers.
            yield ": prefill-accepted\n\n"
            async for chunk in generator:
                yield chunk
        except ValueError as e:
            logger.warning(
                "Prefill streaming validation error after early headers: %s", e
            )
            payload = {
                "error": {
                    "message": str(e),
                    "type": "invalid_request_error",
                    "code": 400,
                }
            }
            yield f"data: {json.dumps(payload)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            await generator.aclose()

    return _ClosingStreamingResponse(
        stream_with_early_headers(),
        media_type="text/event-stream",
        headers=wire_response.headers() or None,
        background=self.tokenizer_manager.create_abort_task(adapted_request),
    )


def hook_specs() -> list[tuple[str, Callable, HookType]]:
    return [
        (
            "sglang.srt.entrypoints.openai.serving_chat."
            "OpenAIServingChat._handle_streaming_request",
            _early_prefill_stream_headers,
            HookType.AROUND,
        ),
    ]
