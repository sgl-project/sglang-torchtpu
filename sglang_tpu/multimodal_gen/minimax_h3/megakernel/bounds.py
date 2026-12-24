# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 megakernel weight-only fixed-max proof (re-export shim).

The shared implementation lives in
:mod:`sglang_tpu.multimodal_gen.attention_bounds`; this module preserves
MiniMax-H3's default widths (``HEAD_DIM = 128``, ``ROPE_DIMS = 96``) and
existing megakernel imports.
"""

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from sglang_tpu.multimodal_gen import attention_bounds as _bounds

BOUND_SLACK = _bounds.BOUND_SLACK
FIXED_BOUND = _bounds.FIXED_BOUND

# MiniMax-H3's head and RoPE widths (reference.Config's defaults).
HEAD_DIM = 128
ROPE_DIMS = 96


@dataclasses.dataclass(frozen=True)
class FixedMaxLayers:
    """Layers proven safe for fixed-max softmax from QK-RMSNorm weights.

    Attributes:
      layers: ``[L]`` bool, layers proven by norm weights alone.
      bounds: ``[L]`` float32, each layer's score bound times ``BOUND_SLACK``
        in log2 units; proven when ``<= FIXED_BOUND``.
    """

    layers: np.ndarray
    bounds: np.ndarray

    @property
    def online(self) -> list[int]:
        """Indices of layers that keep the online softmax."""
        return [int(i) for i in np.flatnonzero(~self.layers)]

    def heads(self, heads: int) -> np.ndarray:
        """``[L, heads]`` bool: every head of a proven layer."""
        return np.repeat(self.layers[:, None], heads, axis=1)

    def summary(self) -> str:
        """E.g. ``41/50 layers at a fixed max (online: 36, 37, 43-49)``."""
        return (
            f"{int(self.layers.sum())}/{self.layers.size} layers at a fixed max"
            f" (online: {_ranges(self.online) or 'none'})"
        )


def fixed_max_layers(
    q_norm: Any,
    k_norm: Any,
    *,
    head_dim: int = HEAD_DIM,
    rope_dims: int = ROPE_DIMS,
) -> FixedMaxLayers:
    """Match the megakernel's bf16 packing and retain its host reporting API."""
    q, k = (_stacked(w, head_dim) for w in (q_norm, k_norm))
    if q.shape != k.shape:
        raise ValueError(f"q_norm {q.shape} and k_norm {k.shape} differ")
    weights = torch.from_numpy(np.stack((q, k), axis=1)).unsqueeze(2)
    bounds = _bounds.compute_qk_score_bounds(
        weights.bfloat16(),
        rope_dim=rope_dims,
        rope_style="neox",
        softmax_scale=head_dim**-0.5,
    ).numpy()
    return FixedMaxLayers(layers=bounds <= FIXED_BOUND, bounds=bounds)


def _stacked(weights: Any, head_dim: int) -> np.ndarray:
    """Materialize the effective multipliers without rounding fp32 weights down."""
    if isinstance(weights, Sequence) and not isinstance(weights, np.ndarray):
        array = np.stack([_host(w).reshape(-1) for w in weights])
    else:
        array = _host(weights)
        array = array.reshape(array.shape[0], -1)
    if array.ndim != 2 or array.shape[1] != head_dim:
        raise ValueError(f"norm weights {array.shape} are not [layers, {head_dim}]")
    return array


def _host(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "full_tensor"):
        tensor = tensor.full_tensor()
    if hasattr(tensor, "detach"):  # torch: bf16 has no NumPy dtype
        tensor = tensor.detach().float().cpu().numpy()
    return np.asarray(tensor, np.float32)


def _ranges(values: list[int]) -> str:
    """``[36, 37, 43, 44, 45]`` -> ``"36, 37, 43-45"``."""
    out, start = [], None
    for i, value in enumerate(values):
        if start is None:
            start = value
        if i + 1 == len(values) or values[i + 1] != value + 1:
            if value - start >= 2:
                out.append(f"{start}-{value}")
            else:
                out.extend(str(v) for v in range(start, value + 1))
            start = None
    return ", ".join(out)
