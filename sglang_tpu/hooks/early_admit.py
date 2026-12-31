# SPDX-License-Identifier: Apache-2.0
"""Early admission hooks (SGLANG_TPU_EARLY_ADMIT_PREMATCH; logic in sglang_tpu/early_admit.py).

Why: prime the next prefill pass's radix walks in the scheduler's idle result
     wait, so the pass that admits a new request reaches the DP MLP sync sooner.
How: AROUND Scheduler.increment_scheduler_iterations (new iteration), AROUND
     Scheduler.run_batch (a launch happened), AROUND
     TpuAsyncCopyEvent.synchronize (the slot: the first blocking result wait
     after a launch). The admission-loop scope is registered with the held
     matches (sglang_tpu/calc_priority_held_match.py hook_specs). Needs
     SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1; without it nothing is registered.
Upstream PR or issue: none.
Remove when: the scheduler prepares the next prefill pass off the critical path.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu import early_admit
    from sglang_tpu.envs import envs

    prematch = envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.get()
    if prematch and not envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.get():
        logger.warning(
            "SGLANG_TPU_EARLY_ADMIT_PREMATCH=1 inactive: needs "
            "SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1"
        )
        prematch = False
    if not prematch:
        return []
    sched = "sglang.srt.managers.scheduler.Scheduler"
    return [
        (
            f"{sched}.increment_scheduler_iterations",
            early_admit.on_iteration,
            HookType.AROUND,
        ),
        (f"{sched}.run_batch", early_admit.on_run_batch, HookType.AROUND),
        (
            "sglang_tpu.result_copy_worker.TpuAsyncCopyEvent.synchronize",
            early_admit.on_result_wait,
            HookType.AROUND,
        ),
    ]
