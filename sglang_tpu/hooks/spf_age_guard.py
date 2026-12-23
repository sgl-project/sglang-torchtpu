# SPDX-License-Identifier: Apache-2.0
"""Age promotion for shortest-prefill-first (SGLANG_TPU_SPF_AGE_GUARD_S).

Why: shortest-prefill-first with aging 0 bounds no request's wait; a long prompt
     can starve while shorter ones keep arriving (sglang_tpu/spf_age_guard.py has
     the rule and the bound).
How: pass-through unless SGLANG_TPU_SPF_AGE_GUARD_S > 0 with the
     shortest-prefill-first policy, SGLANG_TPU_SRPT_PREFILL off, and per-rank
     waiting queues (attention TP = CP = 1, PP = 1).
  * AROUND SchedulePolicy.calc_priority moves every waiting request older than
    the guard to the front of core's order, oldest first; with
    SGLANG_TPU_SPF_AGE_GUARD_BIG_S > 0 a prompt of at least
    SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS uncached tokens already after BIG_S,
    on passes with no chunked request that has more than one chunk left.
  * AROUND Scheduler.init_schedule_policy points the policy back at its
    scheduler, for the chunked request.
Upstream PR or issue: none.
Remove when: core's shortest-prefill-first has an age bound of its own.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.spf_age_guard import attach_scheduler, guard_priority


def hook_specs() -> list[tuple]:
    policy = "sglang.srt.managers.schedule_policy"
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    return [
        (f"{scheduler}.init_schedule_policy", attach_scheduler, HookType.AROUND),
        (f"{policy}.SchedulePolicy.calc_priority", guard_priority, HookType.AROUND),
    ]
