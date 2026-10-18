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

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang_tpu.compilation.warmup_queue import eager_warmup
from sglang_tpu.experimental.speculative.spec_ops import apply_verify_logit_modifiers
from sglang_tpu.experimental.speculative.verify_logits import VerifyLogitModifiers

# The penalizer snapshots and the fill that leaves a padded row unchanged.
_PENALTY_FILLS = {"acc_additive_penalties": 0.0, "acc_scaling_penalties": 1.0}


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

    modifiers: VerifyLogitModifiers
    # Live-row processors' sampling info; None when the stage applies none.
    custom_logit_processor: SamplingBatchInfo | None = None

    def apply(self, logits: torch.Tensor, *, num_verify_rows: int) -> torch.Tensor:
        """The sampler's order: penalties, then custom logit processors."""
        for name in _PENALTY_FILLS:
            value = getattr(self.modifiers, name)
            if value is not None:
                # One program per penalty kind, not one per combination of them.
                logits = apply_verify_logit_modifiers(
                    logits, VerifyLogitModifiers(**{name: value}), num_verify_rows
                )
        info = self.custom_logit_processor
        if info is not None:
            # User code on the live rows, eager like the sampler's own processor call.
            apply_custom_logit_processor(
                logits[: len(info) * num_verify_rows], info, num_verify_rows
            )
        return logits


class VerifyRequestFeatures(msgspec.Struct, frozen=True):
    """Which request features TpuSpecWorker's shared verify applies itself."""

    # The scheduler's additive and scaling penalty snapshots.
    penalties: bool = False
    custom_logit_processor: bool = False

    def verify_adjustments(self, *, batch, padded_bs: int) -> VerifyAdjustments | None:
        """The batch's adjustments at padded_bs rows; None when verify edits no logit."""
        sampling_info = batch.sampling_info
        if sampling_info is None:
            return None
        penalties = {}
        if self.penalties:
            penalties = {
                name: _pad_rows(value, padded_bs, fill)
                for name, fill in _PENALTY_FILLS.items()
                if (value := getattr(sampling_info, name)) is not None
            }
        modifiers = VerifyLogitModifiers(**penalties)
        processors = (
            sampling_info
            if self.custom_logit_processor and sampling_info.has_custom_logit_processor
            else None
        )
        if processors is None and all(value is None for value in modifiers):
            return None
        return VerifyAdjustments(modifiers=modifiers, custom_logit_processor=processors)

    def warmup(
        self,
        *,
        device: torch.device,
        vocab_size: int,
        buckets: Sequence[int],
        widths: Sequence[int],
        sampling_info_at: Callable[[int], object],
    ) -> None:
        """Every compiled program a featured verify runs, per batch bucket and width.

        Not warmed: custom logit processors (user code) and the eager pad of the
        live penalty snapshots, which the core penalizer builds at the live extent.
        """
        if not self.penalties:
            return
        with torch.no_grad(), eager_warmup():
            for pbs in buckets:
                for width in widths:
                    logits = torch.zeros(
                        (pbs * width, vocab_size), dtype=torch.float32, device=device
                    )
                    for name, fill in _PENALTY_FILLS.items():
                        rows = torch.full((pbs, vocab_size), fill, device=device)
                        warmup_compiled_op(
                            apply_verify_logit_modifiers,
                            logits,
                            VerifyLogitModifiers(**{name: rows}),
                            width,
                        )


def _pad_rows(value: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
    """Live-request rows padded with fill to rows, on their device."""
    if value.shape[0] == rows:
        return value
    return torch.nn.functional.pad(value, (0, 0, 0, rows - value.shape[0]), value=fill)


# The built-in chain and block workers verify through the shared step only.
BUILT_IN_REQUEST_FEATURES = VerifyRequestFeatures(
    penalties=True, custom_logit_processor=True
)
