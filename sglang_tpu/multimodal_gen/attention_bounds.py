# SPDX-License-Identifier: Apache-2.0
"""Static Cauchy-Schwarz score bounds for fixed-max softmax from QK-RMSNorm weights.

RMSNorm leaves Q and K at Euclidean norm ``<= sqrt(D)`` before multiplying by
their per-head weights ``w_q, w_k`` of shape ``[D]``. Any norm-preserving RoPE
preserves the norm of each rotated 2D pair (or, for arbitrary orthogonal RoPE,
the whole head vector), bounding every attention score in log2 units for all
inputs:

- ``"neox"`` (split halves ``(d, d + rope_dims // 2)``):
  ``max(pair_peak, unrotated_peak)``
- ``"interleaved"`` (adjacent pairs ``(2d, 2d + 1)``):
  ``max(pair_peak, unrotated_peak)``
- ``"orthogonal"`` (any orthogonal RoPE layout):
  ``max(|w_q|) * max(|w_k|)``

When ``bound * BOUND_SLACK <= FIXED_BOUND`` (109.0 log2 units), every score
shifted by ``FIXED_M = 17.0`` satisfies ``s - 17 in [-126, +92]``, keeping
``exp2(s - 17)`` in normal float32 range ``[2^-126, 2^92]`` with zero online
max-tracking or rescaling. The value product still rounds weights to bf16.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

# Fixed-max score bound (log2 units), fixed softmax offset, and slack covering
# up to 6 bf16 roundings: (1 + 2^-8)^6 < 1.024 < 1.025.
FIXED_BOUND = 109.0
FIXED_M = 17.0
BOUND_SLACK = 1.025

RopeStyle = Literal["neox", "interleaved", "orthogonal"]


def compute_fixed_max_eligibility(
    weights: torch.Tensor,
    *,
    rope_dim: int,
    rope_style: RopeStyle,
    softmax_scale: float,
) -> torch.Tensor:
    """[layers, Q/K, streams, head_dim] effective multipliers → [layers] bool."""
    bounds = compute_qk_score_bounds(
        weights, rope_dim=rope_dim, rope_style=rope_style, softmax_scale=softmax_scale
    )
    return bounds <= FIXED_BOUND


def compute_qk_score_bounds(
    weights: torch.Tensor,
    *,
    rope_dim: int,
    rope_style: RopeStyle,
    softmax_scale: float,
) -> torch.Tensor:
    """Upper bounds in log2 units, including the rounding margin."""
    if weights.ndim != 4 or weights.shape[1] != 2 or not weights.shape[2]:
        raise ValueError("expected [layers, 2, streams, head_dim] weights")
    if not 0 <= rope_dim <= weights.shape[-1] or rope_dim % 2:
        raise ValueError("rope_dim must be even and within the head")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax_scale must be positive and finite")
    peaks = weights.float().abs().amax(dim=2)
    if rope_style == "orthogonal":
        peaks = peaks.amax(dim=-1, keepdim=True)
    elif rope_dim:
        rotated = peaks[..., :rope_dim]
        if rope_style == "neox":
            pairs = rotated.unflatten(-1, (2, -1)).amax(dim=-2)
        elif rope_style == "interleaved":
            pairs = rotated.unflatten(-1, (-1, 2)).amax(dim=-1)
        else:
            raise ValueError(f"unknown RoPE layout: {rope_style}")
        peaks = (
            torch.cat((pairs, peaks[..., rope_dim:]), dim=-1)
            if rope_dim < weights.shape[-1]
            else pairs
        )
    q, k = peaks.unbind(dim=1)
    bound = (
        (q * k).amax(dim=-1) * (weights.shape[-1] * softmax_scale) * math.log2(math.e)
    )
    return bound * BOUND_SLACK
