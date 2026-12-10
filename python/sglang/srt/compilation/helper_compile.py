"""``maybe_compile``: ``torch.compile`` for free-standing tensor helpers (not model
forwards), unless the platform leaves helpers eager.

It replaces ``@torch.compile(dynamic=..., disable=<platform>)`` on module-level
helpers: ``PlatformCapabilities.eager_helpers`` decides, at decoration time,
whether a helper is compiled. Replace only a decorator whose ``disable=``
already covers every platform that sets ``eager_helpers``; elsewhere that
platform would stop compiling it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import torch

__all__ = ["maybe_compile"]

F = TypeVar("F", bound=Callable[..., Any])


def maybe_compile(
    fn: F | None = None,
    *,
    dynamic: bool | None = None,
    backend: str | Callable | None = None,
    disable: bool = False,
    **options: Any,
) -> F | Callable[[F], F]:
    """``torch.compile`` a helper unless ``disable`` is set or the platform has
    ``eager_helpers``.

    Works as ``@maybe_compile(dynamic=True)`` or ``maybe_compile(fn, dynamic=True)``.
    Defaults match ``torch.compile``'s, so ``dynamic=None`` is automatic-dynamic.
    """

    def decorator(target: F) -> F:
        if disable:
            return target
        from sglang.srt.platforms import current_platform

        if current_platform.capabilities.eager_helpers:
            return target
        kwargs = dict(options)
        if backend is not None:
            kwargs["backend"] = backend
        return torch.compile(target, dynamic=dynamic, **kwargs)

    return decorator if fn is None else decorator(fn)
