# SPDX-License-Identifier: Apache-2.0
"""Build the slot-only part of an attention backend's next metadata ahead of time.

A spec step's draft and verify metadata needs the device sequence lengths for
its rows, and reading them waits for the forward still on the device. The part
that depends only on the request slots (page tables) can be built and uploaded
before that read, while the device is busy. A backend registers how; the spec
worker calls ``prepare`` right before the forward whose rows it cannot build yet.
"""

import contextlib
import itertools
import threading
from typing import Any, Callable, Dict, Optional

import torch

_PREPARERS: Dict[type, Callable[..., None]] = {}
_PREPARER_CACHE: Dict[type, Optional[Callable[..., None]]] = {}
# The open validation scope (SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO), or None.
_SCOPE: list = [None]
_SCOPE_TOKENS = itertools.count(1)
_NULL_SCOPE = contextlib.nullcontext()


def register(backend_cls: type, prepare: Callable[..., None]) -> None:
    _PREPARERS[backend_cls] = prepare
    _PREPARER_CACHE.clear()


def prepare(
    attn_backend: Any,
    req_pool_indices_cpu: torch.Tensor,
    *,
    reuse: bool = False,
    kv_len_bound: int | None = None,
) -> None:
    """Let ``attn_backend`` build its next forward's slot tables for these host slots.

    The backend's next metadata build consumes them, or rebuilds if its slots differ.
    ``reuse``: keep tables built earlier in the same step for the same slots.
    ``kv_len_bound``: host upper bound on every row's KV length after the forward.
    No-op unless SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA and the backend registered.
    """
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host3_fast_enabled

    if not tpu_envs.SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA.get():
        return
    if host3_fast_enabled():
        btype = type(attn_backend)
        preparer = _PREPARER_CACHE.get(btype)
        if preparer is None and btype not in _PREPARER_CACHE:
            for cls in btype.__mro__:
                preparer = _PREPARERS.get(cls)
                if preparer is not None:
                    break
            _PREPARER_CACHE[btype] = preparer
        if preparer is not None:
            if kv_len_bound is None:
                preparer(attn_backend, req_pool_indices_cpu, reuse=reuse)
            else:
                preparer(
                    attn_backend,
                    req_pool_indices_cpu,
                    reuse=reuse,
                    kv_len_bound=kv_len_bound,
                )
        return
    for cls in type(attn_backend).__mro__:
        preparer = _PREPARERS.get(cls)
        if preparer is not None:
            extra = {} if kv_len_bound is None else {"kv_len_bound": kv_len_bound}
            preparer(attn_backend, req_pool_indices_cpu, reuse=reuse, **extra)
            return


@contextlib.contextmanager
def _shared_validation_ctx():
    _SCOPE[0] = {"token": next(_SCOPE_TOKENS), "thread": threading.get_ident()}
    try:
        yield
    finally:
        _SCOPE[0] = None


def shared_validation():
    """One spec step's back-to-back prepares (draft, then target backend), between
    which nothing writes the page table: a backend may reuse the page-start
    validation an earlier prepare in the scope did (validation_scope()).

    No-op unless SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO, off the main thread,
    or inside an open scope."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        not tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO.get()
        or threading.current_thread() is not threading.main_thread()
        or _SCOPE[0] is not None
    ):
        # Off, off the scheduler's (main) thread, or nested: no scope (each
        # prepare validates on its own); never touches an open scope.
        return _NULL_SCOPE
    return _shared_validation_ctx()


def validation_scope() -> Optional[dict]:
    """The open shared_validation() scope's memo dict ("token": unique per scope),
    or None outside one (or on another thread than the one that opened it)."""
    scope = _SCOPE[0]
    if scope is None or scope["thread"] != threading.get_ident():
        return None
    return scope
