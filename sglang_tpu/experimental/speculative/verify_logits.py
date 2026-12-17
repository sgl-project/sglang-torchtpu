# SPDX-License-Identifier: Apache-2.0
"""Per-request logit modifiers that TpuSpecWorker's verify applies."""

from __future__ import annotations

from typing import NamedTuple

import torch


class VerifyLogitModifiers(NamedTuple):
    """Per-request penalty snapshots, independent of scheduler sampling state.

    adjust_verify_logits reads these fields by attribute, as it reads a
    SamplingBatchInfo. A NamedTuple, because compiled verify ops build it.
    """

    acc_additive_penalties: torch.Tensor | None = None
    acc_scaling_penalties: torch.Tensor | None = None
    # adjust_verify_logits also reads a bias; the shared verify adds none.
    logit_bias = None
