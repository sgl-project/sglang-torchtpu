# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1 VAE decode on TPU workers: the up blocks' DupUp3D shortcut without its 8-D relayout.

Runtime patch, tracked debt:
- Why: each residual up block adds a DupUp3D shortcut, which repeats the
  channels and rearranges them into space and time through an 8-D permute
  ([B, C, T, ft, H, fs, W, fs]). The decode runs eagerly on TPU, and the add's
  program converts that 8-D tensor's layout on the SparseCore. At latent
  sizes whose sides are not lane aligned (2528x1696: 106 x 158 latent) the
  conversions of the first three up blocks took 219, 458 and 318 ms on tpu7x
  (xprof), against 1-9 ms for the same ops at 2048x2048 (128 x 128).
- How: :func:`install` (``TpuOOTPlatform.optimize_vae``) turns the DupUp3D
  shortcuts of the loaded Qwen-Image 2.1 VAE into :class:`TpuDupUp3D`; every
  other VAE keeps DupUp3D. For one latent frame (image decode) and a channel
  map that does not depend on the spatial offset (repeats a multiple of
  factor_s ** 2 and in_channels a multiple of out_channels: the first three of
  the four up blocks), the shortcut is a strided channel slice per output
  frame, then a nearest 2x spatial upsample (the op the up blocks' Resample
  already runs at these sizes). Values are copied, never computed, so the
  output equals DupUp3D's bit for bit. Every other call runs DupUp3D.forward.
- Upstream PR or issue: none.
- Remove when: torch_tpu lowers the 8-D DupUp3D relayout at unaligned sizes
  without the SparseCore data-format slow path, or the VAE decode compiles.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.resample import DupUp3D
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# The device the slice-and-upsample path serves; a test points it at "cpu".
_DEVICE = "tpu"


class TpuDupUp3D(DupUp3D):
    """DupUp3D whose image-decode call avoids the 8-D permute (see the module docstring)."""

    def _channel_stride(self) -> int | None:
        """``in_channels // out_channels`` when output channel ``c`` of frame
        ``i`` reads input channel ``stride * c + (i * fs**2) // repeats`` for
        every spatial offset, else None."""
        spatial = self.factor_s * self.factor_s
        if self.repeats % spatial or self.in_channels % self.out_channels:
            return None
        return self.in_channels // self.out_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        stride = self._channel_stride()
        if (
            x.device.type != _DEVICE
            or x.dim() != 5
            or x.shape[2] != 1
            or stride is None
        ):
            return super().forward(x, first_chunk)
        # DupUp3D output channel c, frame i, offset (j, k) reads repeated
        # channel c * factor + i * fs**2 + j * fs + k, i.e. input channel
        # (c * factor + i * fs**2 + j * fs + k) // repeats; with repeats a
        # multiple of fs**2 the offset drops out and factor // repeats = stride.
        spatial = self.factor_s * self.factor_s
        first = self.factor_t - 1 if first_chunk else 0
        frames = []
        for i in range(first, self.factor_t):
            start = (i * spatial) // self.repeats
            plane = x[:, start::stride][:, : self.out_channels, 0]
            frames.append(
                F.interpolate(
                    plane,
                    scale_factor=(self.factor_s, self.factor_s),
                    mode="nearest-exact",
                )
            )
        return torch.stack(frames, dim=2)


def install(vae: torch.nn.Module) -> None:
    """Turn a loaded Qwen-Image 2.1 VAE's DupUp3D shortcuts into TpuDupUp3D."""
    shortcuts = [module for module in vae.modules() if type(module) is DupUp3D]
    for shortcut in shortcuts:
        # TpuDupUp3D adds no state: the module keeps its attributes and hooks.
        # The up block's `type(shortcut) is DupUp3D` test only selects a CUDA
        # kernel and also needs x.is_cuda, so on TPU the swap does not affect it.
        shortcut.__class__ = TpuDupUp3D
    if shortcuts:
        logger.info(
            "Qwen-Image 2.1 VAE: %d DupUp3D shortcuts skip the 8-D permute for "
            "one latent frame where their channel map allows",
            len(shortcuts),
        )
