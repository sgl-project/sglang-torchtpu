# SPDX-License-Identifier: Apache-2.0
"""Trim the waiting queue's in-batch prefix check to its threshold (SGLANG_TPU_INBATCH_PREFIX_TRIM).

Why: every SchedulePolicy._compute_prefix_matches pass resets a simulated radix
     tree and matches (then usually inserts) the WHOLE prompt of each waiting
     request with at most IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD cached tokens.
     The simulated tree compares tokens in Python, so requests that share a long
     uncached prefix (sibling subagents, 100K+ tokens) cost several ms each, in
     every pass while shortest-prefill-first keeps them waiting.
How: the pass only reads `match.device_prefix_len >= DEPRIORITIZE_THRESHOLD`
     (D). With every key cut to its first T >= D tokens (T a multiple of the
     tree's page size), a match reaches D exactly when the full-key match does,
     and each insert decision is the same, so the tree holds the cut keys of the
     same requests and the deprioritized set is identical. extra_key and
     cache_salt stay on the cut key. An AFTER hook on SchedulePolicy.__init__
     wraps the policy's tree; the pass itself is unchanged.
Levels: 1 = time the check only (the falsifier's baseline); 2 = trim and time.
     Every _LOG_EVERY passes each scheduler logs
     `[tpu] site=inbatch_prefix_trim level= passes= calls= trimmed= ms_per_pass= max_pass_ms=`
     over completed passes. Read at startup: the hook is registered when
     sglang_tpu.hooks is imported.
Upstream PR or issue: none (the in-batch check could bound its keys itself).
Remove when: SchedulePolicy._compute_prefix_matches matches only up to its
     deprioritize threshold.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Arbitrary: about one line per few minutes per scheduler at a high extend-boundary
# rate.
_LOG_EVERY = 2000


def _cut_length(threshold: int, page_size: int) -> int:
    page = max(1, page_size)
    return max(page, -(-max(threshold, 1) // page) * page)


class TrimmedInBatchTree:
    """The policy's simulated tree with match_prefix / insert keys cut to `cut`
    tokens (when `trim`), timing both; other attributes pass through."""

    def __init__(self, tree: Any, *, trim: bool, threshold: int) -> None:
        self._tree = tree
        self._trim = trim
        self._cut = _cut_length(threshold, tree.page_size)
        self._level = 2 if trim else 1
        self._started = False
        self._passes = 0
        self._calls = 0
        self._trimmed = 0
        self._ns = 0
        self._pass_ns = 0
        self._max_pass_ns = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tree, name)

    def _key(self, key: Any) -> Any:
        if not self._trim or key is None or key.is_bigram or len(key) <= self._cut:
            return key
        self._trimmed += 1
        return key[: self._cut]

    def reset(self) -> Any:
        # One reset per pass, before it runs: close the previous pass. The
        # policy's own reset in __init__ precedes wrapping.
        if self._started:
            self._passes += 1
            self._max_pass_ns = max(self._max_pass_ns, self._pass_ns)
            if self._passes % _LOG_EVERY == 0:
                self._log()
        self._started = True
        self._pass_ns = 0
        return self._tree.reset()

    def match_prefix(self, params: Any) -> Any:
        t0 = time.perf_counter_ns()
        key = self._key(params.key)
        if key is not params.key:
            params = dataclasses.replace(params, key=key)
        try:
            return self._tree.match_prefix(params)
        finally:
            self._account(t0)

    def insert(self, params: Any) -> Any:
        t0 = time.perf_counter_ns()
        key = self._key(params.key)
        if key is not params.key:
            value = params.value
            params = dataclasses.replace(
                params, key=key, value=None if value is None else value[: len(key)]
            )
        try:
            return self._tree.insert(params)
        finally:
            self._account(t0)

    def _account(self, t0: int) -> None:
        dt = time.perf_counter_ns() - t0
        self._calls += 1
        self._ns += dt
        self._pass_ns += dt

    def _log(self) -> None:
        logger.info(
            "[tpu] site=inbatch_prefix_trim level=%d passes=%d calls=%d trimmed=%d "
            "ms_per_pass=%.4f max_pass_ms=%.3f",
            self._level,
            self._passes,
            self._calls,
            self._trimmed,
            self._ns / 1e6 / max(1, self._passes),
            self._max_pass_ns / 1e6,
        )


def wrap_policy_tree(result, self, *args, **kwargs):
    """AFTER SchedulePolicy.__init__: wrap its in-batch prefix tree. The instance
    is `self`: the constructor has its own `policy` keyword."""
    from sglang.srt.managers import schedule_policy
    from sglang_tpu.envs import envs

    level = envs.SGLANG_TPU_INBATCH_PREFIX_TRIM.get()
    tree = self.waiting_queue_radix_tree
    if level > 0 and not isinstance(tree, TrimmedInBatchTree):
        self.waiting_queue_radix_tree = TrimmedInBatchTree(
            tree,
            trim=level >= 2,
            threshold=schedule_policy.IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
        )
        logger.info(
            "[tpu] site=inbatch_prefix_trim used=True level=%d cut=%d",
            level,
            self.waiting_queue_radix_tree._cut,
        )
    return result


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs

    if envs.SGLANG_TPU_INBATCH_PREFIX_TRIM.get() <= 0:
        return []
    return [
        (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.__init__",
            wrap_policy_tree,
            HookType.AFTER,
        )
    ]
