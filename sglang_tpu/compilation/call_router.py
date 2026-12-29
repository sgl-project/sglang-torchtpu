"""A process-wide router offered every direct_compile call before it runs.

``CompiledFunction.__call__`` and ``warmup_async`` hand ``router(compiled, kind,
args, kwargs)`` the call first; NOT_ROUTED leaves it as it was, anything else is
the call's result. No router (the default) routes nothing.
SGLANG_TPU_DSV41_COMMIT_IN_VERIFY installs one
(models/deepseek_v41/commit_in_verify.py). Kept apart from direct_compile so code
without TorchTPU can import it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

NOT_ROUTED = object()
# One slot, read by every compiled call: None, or the router.
ROUTER: list = [None]


def set_router(router: Callable[..., Any] | None) -> None:
    ROUTER[0] = router
