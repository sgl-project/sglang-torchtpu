# SPDX-License-Identifier: Apache-2.0
"""Per-request logit modifiers that TpuSpecWorker's verify applies."""

from __future__ import annotations

from typing import NamedTuple

import torch


class VerifyLogitModifiers(NamedTuple):
    """Per-request logit transforms, independent of scheduler sampling state.

    adjust_verify_logits reads these three fields by attribute, as it reads a
    SamplingBatchInfo. A NamedTuple, because compiled verify ops build it.
    """

    acc_additive_penalties: torch.Tensor | None = None
    acc_scaling_penalties: torch.Tensor | None = None
    logit_bias: torch.Tensor | None = None
