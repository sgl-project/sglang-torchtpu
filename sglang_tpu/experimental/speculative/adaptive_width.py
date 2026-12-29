"""Verify width per decode step of TpuChainSpecWorker under --speculative-adaptive.

Reuses core's adaptive config (batch size -> candidate steps, 0 = no drafts) and
its batch-size router. A chain step drafts up to num_drafts tokens or none; a step
without drafts verifies only the bonus row and still commits it to the draft,
so draft KV and the carried hidden stay current for the next drafting step,
unless SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS skips that commit at its bucket.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.utils import log_info_on_rank0
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)


class AdaptiveVerifyWidth:
    """Routes a batch bucket to its verify width (candidate steps + 1).

    Steps follow the padded batch bucket, which every rank of the batch derives
    alike; a config slot with several candidates moves on the EMA of accept
    counts, which the ranks also agree on.
    """

    def __init__(
        self, *, buckets: Sequence[int], num_drafts: int, cfg_path: str | None
    ) -> None:
        self._params = AdaptiveSpeculativeParams(
            initial_steps=num_drafts, cfg_path=cfg_path
        )
        self._params.set_cuda_graph_bs(list(buckets))
        steps = self._params.candidate_steps
        unsupported = sorted(s for s in steps if s > num_drafts)
        if unsupported:
            raise NotImplementedError(
                f"The chain spec worker drafts at most {num_drafts} tokens per step; "
                f"adaptive candidate steps {unsupported} are unsupported."
            )
        reach = {step: set(self._params.cuda_graph_bs_for_step(step)) for step in steps}
        self.widths_by_bucket: dict[int, tuple[int, ...]] = {
            pbs: tuple(step + 1 for step in steps if pbs in reach[step])
            for pbs in buckets
        }
        # Last width served, only to log switches.
        self._last_width: int | None = None
        log_info_on_rank0(
            logger, f"Chain spec verify widths by batch bucket: {self.widths_by_bucket}"
        )

    @property
    def widths(self) -> tuple[int, ...]:
        """Every width some bucket can run."""
        return tuple(sorted({w for ws in self.widths_by_bucket.values() for w in ws}))

    def width(self, padded_bs: int) -> int:
        width = self._params.get_steps_for_batch(padded_bs) + 1
        assert width in self.widths_by_bucket[padded_bs], (padded_bs, width)
        if width != self._last_width:
            log_info_on_rank0(
                logger,
                f"Chain spec verify width {self._last_width} -> {width} "
                f"at batch bucket {padded_bs}",
            )
            self._last_width = width
        return width

    def on_verify_complete(
        self, num_correct_drafts_per_req: list[int], batch_size: int
    ) -> None:
        self._params.on_verify_complete(num_correct_drafts_per_req, batch_size)


def skips_draft_commit(padded_bs: int, width: int) -> bool:
    """Whether a step of verify width ``width`` at batch bucket ``padded_bs``
    skips commit's draft forward (SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS).

    Only steps without drafts (width 1) skip. Commit and the draft-rows warmup
    both ask here, so a skipped shape is never compiled and never run.
    """
    min_bs = tpu_envs.SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS.get()
    return width == 1 and 0 < min_bs <= padded_bs


def adaptive_verify_width(
    *, buckets: Sequence[int], num_drafts: int
) -> AdaptiveVerifyWidth | None:
    """The router under --speculative-adaptive, else None (every step drafts)."""
    spec = get_spec()
    if not spec.speculative_adaptive:
        return None
    return AdaptiveVerifyWidth(
        buckets=buckets,
        num_drafts=num_drafts,
        cfg_path=spec.speculative_adaptive_config,
    )
