# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2 verify megakernel: the candidate source layer's
publication top-2048 issued after its record gather and consumed after the next
call (SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER, with PUBLISH_TOPK_SLICE).

The 1M source layer (20) ranks its block scores twice on the SparseCore: its own
top-512 (which its record gather and MK 20-23 need) and the top-2048 it publishes
for layers 24-36. With PUBLISH_TOPK_SLICE the top-2048 sits outside any
conditional, but in serving XLA issued it ahead of the top-512, which queued
behind it, and the first consumer's candidate metadata (a SparseCore call that
reads the published blocks) ran before MK 20-23, so the TensorCore waited for the
top-2048 there anyway: -1.4 us instead of -12..-17 (Perf Lab A-1217, T-373).

With the flag, ``l2_verify_mk._index_entry`` arms a `Pending` around a leading
index layer's attention prepare; the candidate source's select takes it and runs
``indexer.select_deferred``, which returns the top-2048's operands instead of
issuing it. After the layer's record gather the hook calls `finish`:
``indexer.publish_deferred`` passes those operands and the gathered records
through one barrier, so the SparseCore call starts after the gather, then applies
the same masks. The first consumer's `after` passes the published blocks and its
own head weights (computed from the next call's output) through a barrier, so
nothing reads them before that call. Same IDs: the same kernel on the same
operands, the same masks.
"""

# PEP 563 must stay off here: cpu_export_jax_op reads the wrapper's jax.Array
# annotations.

import contextlib
import logging
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

SITE = "publish_topk_defer"
_ARMED: list = []  # [Pending] while a leading index layer prepares its attention
_FENCED: list = []  # [published blocks] that their first consumer reads fenced
_LOGGED: set = set()
_OP = None


class Pending:
    """A leading index layer's entry: ``finish(fence)`` is set when it is the
    candidate source and its select deferred the publication."""

    def __init__(self, layer_id: int, rows: int) -> None:
        self.layer_id = layer_id
        self.rows = rows
        self.taken = False
        self.why: Optional[str] = None
        self.finish: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


def reason() -> Optional[str]:
    """Why the flag cannot engage (read at trace time), or None."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER.get():
        return "off"
    if not tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.get():
        # Inside the width switch the top-2048 blocks the TensorCore wherever
        # it is issued.
        return "publish_slice_off"
    return None


@contextlib.contextmanager
def armed(layer_id: int, rows: int):
    """Yields the armed `Pending`, or None with the flag off."""
    why = reason()
    if why is not None:
        if why != "off":
            _log(-1, rows, why)
        yield None
        return
    pending = Pending(layer_id, rows)
    _ARMED[:] = [pending]
    try:
        yield pending
    finally:
        _ARMED.clear()


def take() -> Optional[Pending]:
    """The armed entry, once, for a candidate source's select."""
    if not _ARMED:
        return None
    pending = _ARMED.pop()
    pending.taken = True
    return pending


def finish(pending: Optional[Pending], fence: torch.Tensor) -> None:
    """After the source layer's record gather (``fence``): issue the deferred
    publication and mark its blocks for the first consumer's barrier."""
    if pending is None or not pending.taken:
        return
    if pending.finish is not None:
        published = pending.finish(fence)
        _FENCED[:] = [published]
    _log(pending.layer_id, pending.rows, pending.why)


def after(candidates: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    """``candidates`` usable only after ``dep`` when they are deferred blocks not
    yet read; otherwise unchanged."""
    if not _FENCED or _FENCED[0] is not candidates:
        return candidates
    _FENCED.clear()
    return _fence(candidates, dep)


def _fence(x: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    """``x`` through the barrier with ``dep`` on TPU; unchanged elsewhere."""
    if x.device.type != "tpu":
        return x
    return _after_op()(x, dep)[0]


def _after_op():
    global _OP
    if _OP is None:
        import jax

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _after(x: jax.Array, dep: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.lax.optimization_barrier((x, dep))

        _OP = cpu_export_jax_op("sglang_tpu_pallas::dsv41_publish_defer_after", _after)
    return _OP


def _log(layer_id: int, rows: int, why: Optional[str]) -> None:
    # The direct tracer only: under Dynamo a log line breaks fullgraph capture.
    if torch.compiler.is_dynamo_compiling():
        return
    key = (layer_id, rows, why)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=%s layer=%d rows=%d used=%s%s",
        SITE,
        layer_id,
        rows,
        why is None,
        "" if why is None else f" why={why}",
    )
