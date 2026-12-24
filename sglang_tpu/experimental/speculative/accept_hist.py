"""Per-position draft acceptance of the chain spec worker, logged every N verify steps.

SGLANG_TPU_SPEC_ACCEPT_HIST_INTERVAL > 0 counts, per verify width, how many drafts
each request accepted (the scheduler's host copy of num_correct_drafts), and logs
the conditional rate of each draft position: P(draft k accepted | k - 1 accepted).
"""

from __future__ import annotations

import collections
import logging
from collections.abc import Sequence

from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)


class AcceptHistogram:
    def __init__(self, interval: int) -> None:
        self._interval = interval
        self._steps = 0
        # width -> counts of accepted drafts (0 .. width - 1) per request-step
        self._counts: dict[int, collections.Counter] = collections.defaultdict(
            collections.Counter
        )

    def add(self, num_correct_drafts: Sequence[int], width: int) -> None:
        if width <= 1:
            return
        self._counts[width].update(int(n) for n in num_correct_drafts)
        self._steps += 1
        if self._steps % self._interval == 0:
            log_info_on_rank0(logger, self.summary())

    def summary(self) -> str:
        parts = []
        for width, counts in sorted(self._counts.items()):
            total = sum(counts.values())
            mean = sum(n * c for n, c in counts.items()) / max(total, 1)
            rates = []
            for k in range(1, width):
                reached = sum(c for n, c in counts.items() if n >= k - 1)
                passed = sum(c for n, c in counts.items() if n >= k)
                rates.append(f"{passed / reached:.3f}" if reached else "-")
            hist = ",".join(str(counts.get(n, 0)) for n in range(width))
            parts.append(
                f"width {width}: n={total} accept_len={1 + mean:.3f} "
                f"p(k|k-1)=[{' '.join(rates)}] hist=[{hist}]"
            )
        return "Spec accept per position: " + "; ".join(parts)
