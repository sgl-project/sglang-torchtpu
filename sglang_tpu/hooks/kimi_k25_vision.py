# SPDX-License-Identifier: Apache-2.0
"""Kimi-K2.5 vision position-embedding bicubic interpolation on TPU.

Why: Core ``kimi_k25.get_rope_shape`` uses ``@torch.compile(dynamic=True)`` and
     dynamic-shape ``F.interpolate(..., mode="bicubic")``, which the TPU
     backend cannot lower without shape-dependent recompilation.
How: REPLACE ``sglang.srt.models.kimi_k25.get_rope_shape`` with host-computed
     bicubic taps/weights + static device gather (matching ``align_corners=False``).
Upstream PR or issue: not filed.
Remove when: TPU supports dynamic bicubic interpolation or core offers a
     platform hook for vision pos-embed interpolation.
"""

from __future__ import annotations

import numpy as np
import torch


def _bicubic_interp_axis(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """PyTorch-compatible 1D bicubic taps + coefficients (align_corners=False).

    Reproduces the per-axis sampling of
    ``F.interpolate(..., mode="bicubic", align_corners=False)``: the half-pixel
    source-coordinate mapping, the 4-tap cubic-convolution kernel (A=-0.75), and
    the clamped boundary access. Runs on the host in numpy — no torch op sees the
    data-dependent ``out_size``.

    Returns ``(taps, coeffs)``, each ``[out_size, 4]``: the 4 clamped source
    indices per output position and their cubic weights.
    """
    A = -0.75
    scale = in_size / out_size
    # Half-pixel mapping; NOT clamped to >= 0 for cubic (matches aten's `cubic`
    # branch of area_pixel_compute_source_index).
    src = (np.arange(out_size, dtype=np.float64) + 0.5) * scale - 0.5
    floor = np.floor(src).astype(np.int64)
    t = src - floor  # fractional offset in [0, 1)

    def cc1(x):  # cubic_convolution1: |x| <= 1
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0

    def cc2(x):  # cubic_convolution2: 1 < |x| < 2
        return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A

    # Coefficients for taps at offsets [-1, 0, 1, 2] relative to `floor`.
    coeffs = np.stack([cc2(t + 1.0), cc1(t), cc1(1.0 - t), cc2(2.0 - t)], axis=1)

    offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
    taps = np.clip(floor[:, None] + offsets[None, :], 0, in_size - 1)
    return taps, coeffs


def _bicubic_pos_embed_interpolate(
    weight: torch.Tensor, out_h: int, out_w: int
) -> torch.Tensor:
    """Bicubic-interpolate a ``[H, W, D]`` pos-embed grid to ``[out_h*out_w, D]``.

    Numerically matches
    ``get_rope_shape(weight, "bicubic", (out_h, out_w))`` (i.e.
    ``F.interpolate(mode="bicubic", align_corners=False)``), but computes the
    data-dependent taps/weights on the host and leaves only a static gather +
    weighted sum on device — the same structure Qwen3-VL uses for its (bilinear)
    pos-embed interpolation, so it carries no dynamic-shape ``F.interpolate`` op.
    """
    src_h, src_w, dim = weight.shape

    taps_h, coeffs_h = _bicubic_interp_axis(src_h, out_h)  # [out_h, 4]
    taps_w, coeffs_w = _bicubic_interp_axis(src_w, out_w)  # [out_w, 4]

    # 16 separable (kh, kw) tap combos over the flattened out_h*out_w output grid.
    # Flattened source index = tap_h * src_w + tap_w; weight = coeff_h * coeff_w.
    th = taps_h[:, None, :, None]  # [out_h, 1, 4, 1]
    tw = taps_w[None, :, None, :]  # [1, out_w, 1, 4]
    flat_idx = (th * src_w + tw).reshape(out_h * out_w, 16)

    ch = coeffs_h[:, None, :, None]
    cw = coeffs_w[None, :, None, :]
    flat_wt = (ch * cw).reshape(out_h * out_w, 16)

    device = weight.device
    idx = torch.from_numpy(np.ascontiguousarray(flat_idx)).to(device=device)
    wt = torch.from_numpy(np.ascontiguousarray(flat_wt)).to(
        device=device, dtype=torch.float32
    )

    flat_weight = weight.reshape(src_h * src_w, dim)
    gathered = flat_weight[idx.reshape(-1)].reshape(out_h * out_w, 16, dim)
    out = (gathered.to(torch.float32) * wt.unsqueeze(-1)).sum(dim=1)
    return out.to(weight.dtype)


def tpu_get_rope_shape(
    org: torch.Tensor,
    interpolation_mode: str,
    shape: tuple[int, int],
) -> torch.Tensor:
    # Only bicubic is reproduced; reject other modes rather than silently
    # falling back to dynamic F.interpolate.
    assert interpolation_mode == "bicubic", (
        "TPU pos-embed interpolation only implements bicubic; got "
        f"{interpolation_mode!r}."
    )
    out_h, out_w = shape
    return _bicubic_pos_embed_interpolate(org, out_h, out_w)
