"""Hooks of the L2 extension into decode DRAM: the lifecycle wrappers listed in
``_patch_targets``; core itself is unchanged (why, and when to remove them:
patches.py).

The decode builds its slab with its transfer manager and takes no further
part: its agent thread serves the prefills (decode_slab.py).

Installed only with SGLANG_ENABLE_PREFILL_L2_EXTENSION=1;
startup_validation.py refuses the settings the extension does not support.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
from sglang_tpu.disaggregation.l2_extension.decode_slab import build_decode_slab
from sglang_tpu.disaggregation.l2_extension.startup_validation import (
    validate_engine_args,
)

_is_installed = False


def _decode_init_kv_manager(upstream: Callable, queue: DecodePreallocQueue) -> Any:
    """Wraps ``DecodePreallocQueue._init_kv_manager``: refuse unsupported
    settings before the manager exists, then lend the slab over its channel."""
    validate_engine_args(role="decode", scheduler=queue.scheduler)
    manager = upstream(queue)
    slab = build_decode_slab(
        scheduler=queue.scheduler,
        channel=manager.l2_extension_channel,
        lockstep=RankLockstep.of(queue.scheduler),
    )
    slab.start()
    return manager


def _patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    return ((DecodePreallocQueue, "_init_kv_manager", _decode_init_kv_manager),)


def _wrap(owner: Any, name: str, impl: Callable) -> None:
    upstream = getattr(owner, name)

    @functools.wraps(upstream)
    def wrapper(*args, **kwargs):
        return impl(upstream, *args, **kwargs)

    setattr(owner, name, wrapper)


def install() -> None:
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    for owner, name, impl in _patch_targets():
        _wrap(owner, name, impl)
