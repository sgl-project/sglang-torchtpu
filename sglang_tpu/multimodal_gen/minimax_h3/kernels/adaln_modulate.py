# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused indexed AdaLN modulation on TPU.

Runtime patch, tracked debt:
- Why: on TPU, ``_modulate_scale_shift`` and ``_modulate_gate`` fall through
  the CUDA Triton guards to ``table.index_select(0, indices)``. XLA lowers
  each of the 6 per-block gathers to an unfused ``gather_fusion`` that
  materializes a full ``[T_local, H]`` tensor in HBM (15.7 GB/step across 50
  blocks at ~1250 GB/s).
- How: :func:`install` rebinds ``_modulate_scale_shift``, ``_modulate_gate``,
  and ``_modulate_rmsnorm_scale_shift`` in the H3 DiT module to the fused
  indexed AdaLN ops of :mod:`sglang_tpu.multimodal_gen.indexed_adaln`, one
  unit behind ``SGLANG_TPU_OPT_H3_INDEXED_ADALN`` (default ``1``):
  - Only at ``quality="lossless"`` / ``"high"``: Pallas and XLA round fp32
    differently, so the ops move the denoising trajectory. ``"exact"`` and
    calls outside a request keep the original ``index_select`` functions.
    The quality comes from the forward context (``request_allows_lossless``),
    which the H3 stage sets with the request in ``_forward_dit``.
  - Upstream's ``fused`` picks the form: the fused RMSNorm op for the DiT
    blocks (``MINIMAX_H3_NORM_MODULATE``), the plain scale/shift op elsewhere
    (output head, MXFP8 fallback).
  Ineligible inputs keep the original functions.
- Upstream PR or issue: none yet (tracked as a follow-up to expose indexed
  AdaLN modulation through a platform-dispatchable ``CustomOp`` or
  ``sglang.kernels`` seam).
- Remove when: the H3 DiT dispatches indexed AdaLN modulation through a
  platform-extensible op or kernel registry seam.
"""

from __future__ import annotations

import torch

from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.multimodal_gen import indexed_adaln

logger = init_logger(__name__)

_INSTALLED = False


def _enabled() -> bool:
    """Whether the fused indexed AdaLN ops replace index_select."""
    return request_allows_lossless() and tpu_envs.SGLANG_TPU_OPT_H3_INDEXED_ADALN.get()


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit

    orig_scale_shift = dit._modulate_scale_shift
    orig_gate = dit._modulate_gate
    orig_rmsnorm_scale_shift = dit._modulate_rmsnorm_scale_shift

    try:
        indexed_adaln.ensure_ops()
    except Exception as exc:  # noqa: BLE001 - worker startup boundary
        logger.warning(
            "MiniMax-H3 fused indexed AdaLN unavailable (%s); keeping index_select.",
            exc,
        )
        return

    def modulate_scale_shift(
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        indices: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if _enabled() and (
            indexed_adaln.can_use_indexed_scale_shift(
                x, shift, scale, indices, dtype=dtype
            )
        ):
            return indexed_adaln.indexed_scale_shift(x, shift, scale, indices)
        return orig_scale_shift(x, shift, scale, indices, dtype=dtype)

    def modulate_gate(
        x: torch.Tensor,
        gate: torch.Tensor,
        other: torch.Tensor,
        indices: torch.Tensor,
        *,
        dtype: torch.dtype,
        allow_inplace: bool = True,
    ) -> torch.Tensor:
        if _enabled() and (
            indexed_adaln.can_use_indexed_gate(x, gate, other, indices, dtype=dtype)
        ):
            return indexed_adaln.indexed_gate(x, gate, other, indices)
        return orig_gate(
            x, gate, other, indices, dtype=dtype, allow_inplace=allow_inplace
        )

    def modulate_rmsnorm_scale_shift(
        x: torch.Tensor,
        norm: torch.nn.RMSNorm,
        shift: torch.Tensor,
        scale: torch.Tensor,
        indices: torch.Tensor,
        *,
        dtype: torch.dtype,
        fused: bool = False,
    ) -> torch.Tensor:
        if fused and _enabled():
            eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
            if indexed_adaln.can_use_rmsnorm_indexed_scale_shift(
                x, norm.weight, shift, scale, indices, eps=eps, dtype=dtype
            ):
                return indexed_adaln.rmsnorm_indexed_scale_shift(
                    x, norm.weight, shift, scale, indices, eps
                )
        return orig_rmsnorm_scale_shift(
            x, norm, shift, scale, indices, dtype=dtype, fused=fused
        )

    dit._modulate_scale_shift = modulate_scale_shift
    dit._modulate_gate = modulate_gate
    dit._modulate_rmsnorm_scale_shift = modulate_rmsnorm_scale_shift
    _INSTALLED = True
