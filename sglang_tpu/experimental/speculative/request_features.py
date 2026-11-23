"""Request features the shared TPU speculative verify applies to the target's logits.

TpuSpecWorker runs one stage between the target verify forward and acceptance.
A worker states which features its shared verify applies in
VerifyRequestFeatures, matching its supports_* capabilities; a worker that owns
a feature in its own verify (an adapter) leaves it off, so nothing applies it
twice.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import msgspec
import torch

# The supports_* a worker class answers for request admission: the scheduler
# intake gate, verify-window planning and TpuSpecWorker._check_supported.
REQUEST_CAPABILITIES = (
    "supports_logprobs",
    "supports_grammar",
    "supports_additive_penalties",
    "supports_scaling_penalties",
    "supports_custom_logit_processor",
)


class VerifyAdjustments(msgspec.Struct, frozen=True):
    """One verify's logit adjustments, staged on device at the batch bucket."""

    def apply(self, logits: torch.Tensor, *, num_verify_rows: int) -> torch.Tensor:
        return logits


class VerifyRequestFeatures(msgspec.Struct, frozen=True):
    """Which request features TpuSpecWorker's shared verify applies itself."""

    def verify_adjustments(self, *, batch, padded_bs: int) -> VerifyAdjustments | None:
        """The batch's adjustments at padded_bs rows; None when verify edits no logit."""
        return None

    def warmup(
        self,
        *,
        device: torch.device,
        vocab_size: int,
        buckets: Sequence[int],
        widths: Sequence[int],
        sampling_info_at: Callable[[int], object],
    ) -> None:
        """Every program a featured verify runs: per batch bucket and verify width."""
