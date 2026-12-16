# SPDX-License-Identifier: Apache-2.0
"""Wan VAE decode on TPU workers: full-frame mid-block attention, and opt-in
decode options.

Runtime patch, tracked debt:
- Why: since sglang#46149 each spatial-parallel decode rank queries only its
  own rows in the mid-block attention (``WanAttentionBlock``), and torch_tpu's
  float32 attention kernel cannot compile that query block within scoped VMEM
  (CompileTimeScopedVmemOom at 8 TensorCores: queries [5, 1, 768, 384] against
  keys [5, 1, 7168, 384]). On tpu7x the decoder's last convolution (96 -> 3
  channels) ran ~9x slower per call than a 96-channel one at the same
  size, about a fifth of an 832x480x81 decode; and the relayout copies
  XLA places around every convolution are slower on the SparseCores than on
  the TensorCores.
- How: ``TpuOOTPlatform.optimize_vae`` calls :func:`install` on each loaded
  ``AutoencoderKLWan``, which patches that VAE alone. It replaces the forward
  of the VAE's mid-block attentions: under a spatial-parallel decode every
  rank attends the whole gathered frame and keeps its own rows, as the decode
  did before sglang#46149. With a Wan VAE variable set it also patches:
  ``SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS`` runs the decoder's last
  convolution at that many output channels, its weights and bias zero-padded
  at each call, and keeps the first three: each kept channel sums the same
  products. ``SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS`` compiles the VAE's
  ``decode`` programs, and nothing else, with extra XLA options. With
  ``xla_tpu_enable_offloading_copy_to_sparsecore=false`` the relayout copies
  run on the TensorCores instead of the SparseCores: data movement only, so
  the decode is bitwise the same, and an 832x480x81 decode takes 12.5% less
  time on one chip, 7.5% less on two and 3.7% less on four.
- Upstream PR or issue: none.
- Remove when: torch_tpu's float32 attention kernel compiles a rank's query
  block within scoped VMEM (the full-frame attention); XLA runs small-feature
  convolutions at full MXU width (the padded conv_out); XLA's TPU relayout
  copies are no slower on the SparseCores (the XLA options).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import types

import torch
import torch.nn.functional as F

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_INSTALLED = "_tpu_wan_vae_installed"


def conv_out_channels() -> int | None:
    """``SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS``, or None to leave conv_out."""
    value = envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.get()
    if value is None:
        return None
    if value < 1:
        raise ValueError(
            f"SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS={value}: expected >= 1"
        )
    return value


def xla_options() -> dict[str, str] | None:
    """``SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS`` as {name: value}, or None."""
    value = envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.get()
    if value is None or not value.strip():
        return None
    options = {}
    for item in value.split(","):
        name, sep, setting = (part.strip() for part in item.partition("="))
        if not sep or not name or not setting or name in options:
            raise ValueError(
                f"SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS item {item!r}: expected "
                "'<xla option>=<value>'"
            )
        options[name] = setting
    return options


def _custom_compiler_options(options: dict[str, str]):
    import torch_tpu  # noqa: F401  (registers torch.tpu)

    return torch.tpu.compiler.custom_compiler_options(options)


def _xla_scope(options: dict[str, str] | None):
    """Compile the programs the block materializes with ``options``."""
    return (
        contextlib.nullcontext() if not options else _custom_compiler_options(options)
    )


def pad_conv_out(decoder, channels: int | None) -> bool:
    """Run ``decoder.conv_out`` at ``channels`` output channels (None: stock).

    Each call zero-pads the weight and bias it is passed (the module's own) to
    ``channels`` outputs and cuts the output back to the real channels, so the
    padding follows the module's device and dtype moves and in-place weight
    updates, whoever calls it (``decode``, ``causal_decode`` or the decoder
    itself). Each kept channel is the same sum of the same products. Returns
    whether it patched conv_out.
    """
    conv = getattr(decoder, "conv_out", None)
    if conv is None or channels is None or conv.out_channels >= channels:
        return False
    if "_conv_forward" in conv.__dict__:
        return False

    def conv_forward(input, weight, bias):
        # nn.Conv3d.forward's call (zeros padding_mode), at the padded width.
        extra = channels - weight.shape[0]
        out = F.conv3d(
            input,
            F.pad(weight, (0, 0) * (weight.dim() - 1) + (0, extra)),
            # A caller that adds the bias itself passes None (skip_bias).
            None if bias is None else F.pad(bias, (0, extra)),
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        return out[:, : weight.shape[0]]

    conv._conv_forward = conv_forward
    return True


def full_frame_attention_forward():
    """``WanAttentionBlock.forward`` attending the whole gathered frame.

    Each rank gathers the frame's height, attends all of it and keeps its own
    rows, as the decode did before sglang#46149. The rows a rank keeps are
    the same; only the query block handed to the attention kernel grows.
    """
    from sglang.multimodal_gen.runtime.layers import parallel_conv
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    def forward(self, x):
        group = self.parallel_group
        if self.world_size > 1:
            x = parallel_conv.gather_height_for_global_op(
                x, parallel_group=group
            ).contiguous()
        x = wanvae.attention_block_forward(self, x)
        if self.world_size > 1:
            x = parallel_conv.chunk_height_for_parallel_decode(x, parallel_group=group)
        return x

    return forward


def install_full_frame_attention(vae) -> None:
    """Give each of ``vae``'s mid-block attentions the full-frame forward."""
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    forward = full_frame_attention_forward()
    for module in vae.modules():
        if isinstance(module, wanvae.WanAttentionBlock):
            module.forward = types.MethodType(forward, module)


def install(vae) -> None:
    """Patch a loaded ``AutoencoderKLWan`` (``TpuOOTPlatform.optimize_vae``).

    Every patch is on ``vae``: its mid-block attentions attend the full frame;
    with a Wan VAE variable set, its decoder also runs the padded conv_out and
    its ``decode`` the XLA options. The variables are read before anything is
    patched, and patching the same VAE again is a no-op.
    """
    if getattr(vae, _INSTALLED, False):
        return
    conv_out = conv_out_channels()
    options = xla_options()
    install_full_frame_attention(vae)
    decoder = getattr(vae, "decoder", None)
    if decoder is not None and pad_conv_out(decoder, conv_out):
        logger.info(
            "Wan VAE decode: conv_out runs at %d output channels (zero-padded "
            "weights; the real channels are kept).",
            conv_out,
        )
    if options:
        torch_decode = vae.decode

        @functools.wraps(torch_decode)
        def decode(z, on_frames=None):
            with _xla_scope(options):
                return torch_decode(z, on_frames=on_frames)

        vae.decode = decode
        logger.info("Wan VAE decode: XLA options %s for its programs.", options)
    setattr(vae, _INSTALLED, True)
