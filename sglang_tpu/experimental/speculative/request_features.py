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
from sglang_tpu.compilation.warmup_queue import eager_warmup
from sglang_tpu.experimental.speculative.spec_ops import apply_verify_logit_bias
from sglang_tpu.experimental.speculative.verify_logits import VerifyLogitModifiers

# The supports_* a worker class answers for request admission: the scheduler
# intake gate, verify-window planning and TpuSpecWorker._check_supported.
REQUEST_CAPABILITIES = (
    "supports_logprobs",
    "supports_grammar",
    "supports_additive_penalties",
    "supports_scaling_penalties",
    "supports_custom_logit_processor",
    "supports_logit_bias",
)


class VerifyAdjustments(msgspec.Struct, frozen=True):
    """One verify's logit adjustments, staged on device at the batch bucket."""

    modifiers: VerifyLogitModifiers

    def apply(self, logits: torch.Tensor, *, num_verify_rows: int) -> torch.Tensor:
        bias = self.modifiers.logit_bias
        if bias is not None:
            logits = apply_verify_logit_bias(logits, bias, num_verify_rows)
        return logits


class VerifyRequestFeatures(msgspec.Struct, frozen=True):
    """Which request features TpuSpecWorker's shared verify applies itself."""

    # The shared verify adds the bias (#1522's supports_logit_bias default).
    logit_bias: bool = True

    def verify_adjustments(self, *, batch, padded_bs: int) -> VerifyAdjustments | None:
        """The batch's adjustments at padded_bs rows; None when verify edits no logit."""
        sampling_info = batch.sampling_info
        if (
            sampling_info is None
            or not self.logit_bias
            or sampling_info.logit_bias is None
        ):
            return None
        return VerifyAdjustments(
            modifiers=VerifyLogitModifiers(
                logit_bias=sampling_info.device_logit_bias(padded_bs)
            )
        )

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
        if not self.logit_bias:
            return
        host_bias = torch.zeros((1, vocab_size))
        with torch.no_grad(), eager_warmup() as materialize:
            for pbs in buckets:
                sampling_info = sampling_info_at(pbs)
                sampling_info.logit_bias = host_bias
                logit_bias = sampling_info.device_logit_bias(pbs)
                materialize(logit_bias)
                for width in widths:
                    warmup_compiled_op(
                        apply_verify_logit_bias,
                        torch.zeros(
                            (pbs * width, vocab_size),
                            dtype=torch.float32,
                            device=device,
                        ),
                        logit_bias,
                        width,
                    )
