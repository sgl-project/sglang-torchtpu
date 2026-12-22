# SPDX-License-Identifier: Apache-2.0
"""Coalesce RaidenKVManager._drain_engine() across batched poller passes.

Why: ``poll_and_all_reduce`` (and ``DecodeTransferQueue.publish_pending_metadata``
     when ``polls is None``) polls each room's receiver/sender in a loop.
     Without batching, ``RaidenKVManager._drain_engine()`` acquires
     ``_drain_lock`` and polls Raiden's native engine ``O(M + N)`` times per
     decode/prefill step even though one drain populates completion sets for
     every room owned by the manager.
How: ``HookType.AROUND`` on ``_poll_with_failure_injection``,
     ``_poll_with_failure_injection_pp``, and
     ``DecodeTransferQueue.publish_pending_metadata`` enters
     ``batch_drain_scope()`` so each ``RaidenKVManager`` drains once per pass.
Upstream PR or issue: none.
Remove when: core provides a manager-level pre-poll hook before iterating over
             ``pollers`` in ``poll_and_all_reduce``.
"""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.plugins.hook_registry import HookType

_TARGETS = (
    "sglang.srt.disaggregation.utils._poll_with_failure_injection",
    "sglang.srt.disaggregation.utils._poll_with_failure_injection_pp",
    "sglang.srt.disaggregation.decode.DecodeTransferQueue.publish_pending_metadata",
)

_batch_drain_scope = None


def with_batch_drain(original_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    global _batch_drain_scope
    if _batch_drain_scope is None:
        from sglang_tpu.disaggregation.raiden.conn import batch_drain_scope

        _batch_drain_scope = batch_drain_scope
    with _batch_drain_scope():
        return original_fn(*args, **kwargs)


def hook_specs() -> list[tuple[str, Any, HookType]]:
    return [(target, with_batch_drain, HookType.AROUND) for target in _TARGETS]
