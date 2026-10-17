"""How a platform compiles free-standing tensor helpers (not model forwards).

``maybe_compile`` replaces ``@torch.compile(dynamic=..., disable=<platform>)`` on
module-level helpers: the platform's ``HelperCompilePolicy`` decides, at
decoration time, whether and how the helper is compiled. A policy may leave a
helper eager, so replace only a decorator whose ``disable=`` already covers every
platform whose policy does; elsewhere that platform would stop compiling it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import torch

__all__ = [
    "DEFAULT_HELPER_COMPILE_POLICY",
    "HelperCompilePolicy",
    "WarmupArgsFactory",
    "maybe_compile",
]

F = TypeVar("F", bound=Callable[..., Any])
WarmupArgsFactory = Callable[[Any], tuple[Any, ...]]


class HelperCompilePolicy:
    """Compiles standalone tensor helpers; the base reproduces in-tree behaviour.

    Platforms override this through ``SRTPlatform.get_helper_compile_policy()``.
    """

    def compile_helper(
        self,
        fn: F,
        *,
        dynamic: bool | None,
        backend: str | Callable | None,
        options: Mapping[str, Any],
    ) -> F:
        """Compile a helper, as ``@torch.compile(...)`` with these arguments does."""
        kwargs = dict(options)
        if backend is not None:
            kwargs["backend"] = backend
        return torch.compile(fn, dynamic=dynamic, **kwargs)

    def compile_static_helper(
        self,
        fn: F,
        *,
        warmup: WarmupArgsFactory | None,
        model: torch.nn.Module | None,
        uses_rng: bool,
    ) -> F:
        """Compile a fixed-shape helper with an optional warmup-input recipe.

        Platforms without ahead-of-time helper compilation run it eagerly.
        """
        return fn


DEFAULT_HELPER_COMPILE_POLICY = HelperCompilePolicy()


def maybe_compile(
    fn: F | None = None,
    *,
    dynamic: bool | None = None,
    backend: str | Callable | None = None,
    disable: bool = False,
    **options: Any,
) -> F | Callable[[F], F]:
    """``torch.compile`` a helper unless ``disable`` is set or the platform declines.

    Works as ``@maybe_compile(dynamic=True)`` or ``maybe_compile(fn, dynamic=True)``.
    Defaults match ``torch.compile``'s, so ``dynamic=None`` is automatic-dynamic.
    """

    def decorator(target: F) -> F:
        if disable:
            return target
        from sglang.srt.platforms import current_platform

        return current_platform.get_helper_compile_policy().compile_helper(
            target, dynamic=dynamic, backend=backend, options=options
        )

    return decorator if fn is None else decorator(fn)
