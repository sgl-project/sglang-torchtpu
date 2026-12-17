# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DEFER_DECODE_GC: keep CPython cyclic GC off the decode critical path.

During low-concurrency TPU speculative decode (e.g., 6-row / 12-row cycles),
each step creates ~60-70 GC-tracked Python/tensor wrapper objects, causing
CPython's default generation thresholds (700, 10, 10) to trigger gen-0 (~300 us)
every ~11 steps, gen-1 (~650 us) every ~130 steps, and gen-2 (~2.5-4.0 ms) every
~1,300 steps — predominantly inside verify_forward, at independent phases across
TP ranks.

When SGLANG_TPU_DEFER_DECODE_GC=1:
- After post-warmup ``Scheduler.handle_freeze_gc`` finishes, disable automatic
  CPython cyclic GC (leaving reference-count deallocation intact; no-op if GC
  was already disabled by the caller).
- At the entry of ``Scheduler.process_batch_result`` (after ``run_batch`` has
  already queued the next step onto the TPU and while the host would otherwise
  wait for the previous step's D2H result), advance a deterministic per-step
  counter and run bounded lockstep collections across all TP ranks:
    * gen-0 every ``GEN0_INTERVAL`` (256) steps (~0.8 s),
    * gen-1 every ``GEN1_INTERVAL`` (2048) steps (~6.5 s),
    * gen-2 every ``GEN2_INTERVAL`` (16384) steps (~50 s).
- On ``Scheduler.on_idle`` (no active requests), run a full ``gc.collect()``
  and reset the counter so idle gaps reclaim cyclic garbage with zero serving
  impact.
- On ``Scheduler.handle_shutdown``, re-enable automatic GC if this module
  disabled it.

No ``gc.callbacks`` are registered (preserves compatibility with profilers and
samplers that inspect ``gc.callbacks``). Default off; when off, nothing is
wrapped.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Deterministic step intervals (shared across TP ranks in lockstep).
GEN0_INTERVAL = 256
GEN1_INTERVAL = 2048
GEN2_INTERVAL = 16384

_ATTR = "_tpu_defer_decode_gc"


def _step_collect(scheduler) -> Optional[int]:
    """Advance the deferred-GC step counter and run a bounded collection if due.

    Returns the collected generation (0, 1, or 2), or None if no collection ran.
    """
    if not getattr(scheduler, "_tpu_gc_deferred", False):
        return None
    steps = getattr(scheduler, "_tpu_gc_steps", 0) + 1
    scheduler._tpu_gc_steps = steps
    if steps % GEN2_INTERVAL == 0:
        gc.collect(2)
        return 2
    if steps % GEN1_INTERVAL == 0:
        gc.collect(1)
        return 1
    if steps % GEN0_INTERVAL == 0:
        gc.collect(0)
        return 0
    return None


def _idle_collect(scheduler) -> bool:
    """Run a full collection on scheduler idle if any steps accumulated."""
    if not getattr(scheduler, "_tpu_gc_deferred", False):
        return False
    if getattr(scheduler, "_tpu_gc_steps", 0) <= 0:
        return False
    scheduler._tpu_gc_steps = 0
    gc.collect()
    return True


def _activate(scheduler) -> bool:
    """Disable automatic GC after warmup if currently enabled."""
    if getattr(scheduler, "_tpu_gc_deferred", False):
        return True
    if not gc.isenabled():
        scheduler._tpu_gc_deferred = False
        logger.info(
            "[dsv41] site=defer_decode_gc used=False why=already_disabled"
        )
        return False
    gc.disable()
    scheduler._tpu_gc_deferred = True
    scheduler._tpu_gc_steps = 0
    logger.info(
        "[dsv41] site=defer_decode_gc used=True why=post_warmup "
        "gen0=%d gen1=%d gen2=%d",
        GEN0_INTERVAL,
        GEN1_INTERVAL,
        GEN2_INTERVAL,
    )
    return True


def _restore(scheduler) -> bool:
    """Re-enable automatic GC on shutdown if this module disabled it."""
    if not getattr(scheduler, "_tpu_gc_deferred", False):
        return False
    scheduler._tpu_gc_deferred = False
    scheduler._tpu_gc_steps = 0
    gc.enable()
    return True


def install(scheduler_cls: Optional[type] = None) -> bool:
    """Install deferred decode GC hooks on ``Scheduler`` when enabled.

    Flag is read here once. When off, nothing is wrapped.
    """
    from sglang_tpu.envs import c4_host_tail_flag

    if not c4_host_tail_flag(tpu_envs.SGLANG_TPU_DEFER_DECODE_GC):
        return False
    if scheduler_cls is None:
        from sglang.srt.managers.scheduler import Scheduler as scheduler_cls

    orig_freeze = scheduler_cls.handle_freeze_gc
    if getattr(orig_freeze, _ATTR, False):
        return True

    orig_process = scheduler_cls.process_batch_result
    orig_idle = scheduler_cls.on_idle
    orig_shutdown = getattr(scheduler_cls, "handle_shutdown", None)

    def handle_freeze_gc(self, *args, **kwargs):
        result = orig_freeze(self, *args, **kwargs)
        _activate(self)
        return result

    def process_batch_result(self, *args, **kwargs):
        _step_collect(self)
        return orig_process(self, *args, **kwargs)

    def on_idle(self, *args, **kwargs):
        _idle_collect(self)
        return orig_idle(self, *args, **kwargs)

    setattr(handle_freeze_gc, _ATTR, True)
    setattr(process_batch_result, _ATTR, True)
    setattr(on_idle, _ATTR, True)
    scheduler_cls.handle_freeze_gc = handle_freeze_gc
    scheduler_cls.process_batch_result = process_batch_result
    scheduler_cls.on_idle = on_idle

    if orig_shutdown is not None and not getattr(orig_shutdown, _ATTR, False):

        def handle_shutdown(self, *args, **kwargs):
            try:
                return orig_shutdown(self, *args, **kwargs)
            finally:
                _restore(self)

        setattr(handle_shutdown, _ATTR, True)
        scheduler_cls.handle_shutdown = handle_shutdown

    return True
