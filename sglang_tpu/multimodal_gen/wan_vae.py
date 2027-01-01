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
  ``SGLANG_TPU_ENABLE_WAN_VAE_FUSED_DECODE`` runs non-first spatial-parallel
  FP32 TPU chunks through shared ``torch.compile`` ops (norm+silu+halo-prep,
  halo+conv3d(+res) with 1x2 width-packed 96-ch Conv3d, shift-add conv_out,
  and sharded math SDPA), keeping FP32 ~1e-7 rounding accuracy.
  ``SGLANG_TPU_ENABLE_WAN_VAE_PALLAS_DECODE`` runs eligible Wan2.2
  spatial-parallel TPU decodes (v7x-2/4/8) through a single 2D-sharded
  whole-VAE Pallas Mosaic op (``wan_vae_pallas.py``), falling back to the
  fused or eager path when a shape or topology is unsupported.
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
import torch.nn as nn
import torch.nn.functional as F

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_INSTALLED = "_tpu_wan_vae_installed"
_FUSED_OPS: dict[str, object] | None = None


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


def fused_decode_enabled() -> bool:
    """``SGLANG_TPU_ENABLE_WAN_VAE_FUSED_DECODE``."""
    return bool(envs.SGLANG_TPU_ENABLE_WAN_VAE_FUSED_DECODE.get())


def pallas_decode_enabled() -> bool:
    """``SGLANG_TPU_ENABLE_WAN_VAE_PALLAS_DECODE``."""
    return bool(envs.SGLANG_TPU_ENABLE_WAN_VAE_PALLAS_DECODE.get())


def vae_precision() -> str | None:
    """``SGLANG_TPU_OPT_WAN_VAE_PRECISION`` ('highest', 'high', 'medium', or None)."""
    value = envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.get()
    if value is None or not value.strip():
        return None
    prec = value.strip().lower()
    if prec not in ("highest", "high", "medium"):
        raise ValueError(
            f"SGLANG_TPU_OPT_WAN_VAE_PRECISION={value!r}: expected "
            "'highest', 'high', or 'medium'"
        )
    return prec


@contextlib.contextmanager
def _matmul_precision_scope(prec: str | None):
    """Temporarily set ``torch.set_float32_matmul_precision`` for VAE decode."""
    if not prec:
        yield
        return
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(prec)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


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


def _run_sharded_math_attention(attn, x: torch.Tensor) -> torch.Tensor:
    """Run sharded-query mid-block attention with math SDPA for this call only.

    Calls ``WanAttentionBlock.forward`` directly to bypass the full-frame
    attention patch so each rank attends only its own height shard. That
    sharded query shape OOMs torch_tpu's float32 SDPA kernel in scoped VMEM,
    so ``_sgl_math_sdpa`` is coupled to this call and restored afterwards so
    first-chunk and unfused calls stay identical across videos.
    """
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    had_attr = hasattr(attn, "_sgl_math_sdpa")
    prev = getattr(attn, "_sgl_math_sdpa", None)
    attn._sgl_math_sdpa = True
    try:
        return wanvae.WanAttentionBlock.forward(attn, x)
    finally:
        if had_attr:
            attn._sgl_math_sdpa = prev
        else:
            delattr(attn, "_sgl_math_sdpa")


def _is_fused_device(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def _build_fused_ops(compile_fn=None) -> dict[str, object]:
    """Build the shared ops used by fused spatial-parallel decode."""

    def _pack_w_1x2(w: torch.Tensor, b: torch.Tensor | None):
        wp = torch.cat([F.pad(w, (0, 1)), F.pad(w, (1, 0))], dim=0)
        bp = None if b is None else torch.cat([b, b], dim=0)
        return wp, bp

    def _conv3d_pack1x2(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None):
        # Pack two adjacent width outputs into 2*C_out (k_w=4, s_w=2) so 96-ch
        # convs fill 192/256 MXU lanes instead of 96/256.
        co = w.shape[0]
        wp, bp = _pack_w_1x2(w, b)
        y = F.conv3d(x, wp, bp, stride=(1, 1, 2), padding=(0, 0, 1))
        bs, _, t, h, hw = y.shape
        return (
            y.reshape(bs, 2, co, t, h, hw)
            .permute(0, 2, 3, 4, 5, 1)
            .reshape(bs, co, t, h, hw * 2)
        )

    def _conv_out_shift_add(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None):
        # Express 3x3x3 Conv3d(C_in -> C_out) for small C_out (3) as a single
        # dense [..., C_in] @ [C_in, C_out*27] projection plus 27 shifted adds.
        bs, ci, tp2, hp2, wp2 = x.shape
        co = w.shape[0]
        t, h, ww = tp2 - 2, hp2 - 2, wp2 - 2
        wf = w.permute(1, 0, 2, 3, 4).reshape(ci, co * 27)
        if bs == 1:
            xt = x[0].permute(1, 2, 3, 0)
            p = torch.matmul(xt, wf).reshape(tp2, hp2, wp2, co, 3, 3, 3)
            acc = (
                b.view(1, 1, 1, co)
                if b is not None
                else torch.zeros((1, 1, 1, co), dtype=x.dtype, device=x.device)
            )
            for dt in range(3):
                for dh in range(3):
                    for dw in range(3):
                        acc = (
                            acc
                            + p[dt : dt + t, dh : dh + h, dw : dw + ww, :, dt, dh, dw]
                        )
            return acc.permute(3, 0, 1, 2).unsqueeze(0)
        xt = x.permute(0, 2, 3, 4, 1)
        p = torch.matmul(xt, wf).reshape(bs, tp2, hp2, wp2, co, 3, 3, 3)
        acc = (
            b.view(1, 1, 1, 1, co)
            if b is not None
            else torch.zeros((1, 1, 1, 1, co), dtype=x.dtype, device=x.device)
        )
        for dt in range(3):
            for dh in range(3):
                for dw in range(3):
                    acc = (
                        acc
                        + p[:, dt : dt + t, dh : dh + h, dw : dw + ww, :, dt, dh, dw]
                    )
        return acc.permute(0, 4, 1, 2, 3)

    def _attach_halo(
        xp: torch.Tensor,
        edges: torch.Tensor,
        has_top: bool,
        has_bot: bool,
        prev_r: int,
        next_r: int,
    ):
        bs = xp.shape[0]
        parts = []
        if has_top:
            parts.append(edges[prev_r * bs : (prev_r + 1) * bs, ..., 1:, :])
        parts.append(xp)
        if has_bot:
            parts.append(edges[next_r * bs : (next_r + 1) * bs, ..., :1, :])
        y = torch.cat(parts, dim=-2) if len(parts) > 1 else xp
        pt = 0 if has_top else 1
        pb = 0 if has_bot else 1
        if pt or pb:
            y = F.pad(y, (0, 0, pt, pb))
        return y

    def _norm_silu_prep_c2(
        x: torch.Tensor, gamma: torch.Tensor, scale: float, cache2: torch.Tensor
    ):
        h = F.silu(F.normalize(x, dim=1) * scale * gamma)
        xp = torch.cat([cache2, h], dim=2)
        new_cache = xp[:, :, -2:, :, :]
        edges = torch.cat([xp[..., :1, :], xp[..., -1:, :]], dim=-2)
        return new_cache, xp, edges

    def _halo_conv3d(
        xp: torch.Tensor,
        edges: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        has_top: bool,
        has_bot: bool,
        prev_r: int,
        next_r: int,
        pack_w: bool,
    ):
        xh = _attach_halo(xp, edges, has_top, has_bot, prev_r, next_r)
        if pack_w:
            return _conv3d_pack1x2(xh, w, b)
        return F.conv3d(xh, w, b, padding=(0, 0, 1))

    def _halo_conv3d_res(
        xp: torch.Tensor,
        edges: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        res: torch.Tensor,
        has_top: bool,
        has_bot: bool,
        prev_r: int,
        next_r: int,
        pack_w: bool,
    ):
        return (
            _halo_conv3d(xp, edges, w, b, has_top, has_bot, prev_r, next_r, pack_w)
            + res
        )

    def _halo_conv_out(
        xp: torch.Tensor,
        edges: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        has_top: bool,
        has_bot: bool,
        prev_r: int,
        next_r: int,
    ):
        xh = _attach_halo(xp, edges, has_top, has_bot, prev_r, next_r)
        xh = F.pad(xh, (1, 1))
        return _conv_out_shift_add(xh, w, b)

    ops: dict[str, object] = {
        "norm_silu_prep_c2": _norm_silu_prep_c2,
        "halo_conv3d": _halo_conv3d,
        "halo_conv3d_res": _halo_conv3d_res,
        "halo_conv_out": _halo_conv_out,
    }
    if compile_fn is not None:
        ops = {name: compile_fn(fn) for name, fn in ops.items()}
    return ops


def _get_fused_ops() -> dict[str, object]:
    """Lazily compile the shared TPU ops used by fused spatial-parallel decode."""
    global _FUSED_OPS
    if _FUSED_OPS is not None:
        return _FUSED_OPS

    import torch._dynamo

    if torch._dynamo.config.cache_size_limit < 256:
        torch._dynamo.config.cache_size_limit = 256
    if torch._dynamo.config.accumulated_cache_size_limit < 1024:
        torch._dynamo.config.accumulated_cache_size_limit = 1024

    _FUSED_OPS = _build_fused_ops(
        lambda fn: torch.compile(fn, backend="tpu", dynamic=False)
    )
    return _FUSED_OPS


def _is_supported_conv3d(conv) -> bool:
    from sglang.multimodal_gen.runtime.layers import parallel_conv

    return (
        isinstance(conv, parallel_conv.SpatialParallelCausalConv3d)
        and conv.kernel_size == (3, 3, 3)
        and conv.stride == (1, 1, 1)
        and conv.dilation == (1, 1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
        and conv.height_halo_size == 1
        and conv.height_pad_top == 1
        and conv.height_pad_bottom == 1
        and conv.padding == (0, 0, 0)
        and tuple(conv._padding) == (1, 1, 0, 0, 2, 0)
    )


def _is_supported_norm(norm) -> bool:
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    return (
        isinstance(norm, wanvae.WanRMS_norm)
        and norm.channel_first
        and not isinstance(norm.bias, torch.Tensor)
        and norm.bias == 0.0
    )


def _is_supported_resblock(rb) -> bool:
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    return (
        isinstance(rb, wanvae.WanResidualBlock)
        and _is_supported_norm(rb.norm1)
        and _is_supported_norm(rb.norm2)
        and isinstance(rb.nonlinearity, nn.SiLU)
        and getattr(rb.dropout, "p", 0.0) == 0.0
        and _is_supported_conv3d(rb.conv1)
        and _is_supported_conv3d(rb.conv2)
    )


def _supports_fused_decode(decoder) -> bool:
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    if not isinstance(decoder, wanvae.WanDecoder3d):
        return False
    if not (decoder.use_parallel_decode and decoder.world_size > 1):
        return False
    mid = getattr(decoder, "mid_block", None)
    if not isinstance(mid, wanvae.WanMidBlock) or not mid.resnets:
        return False
    if not all(_is_supported_resblock(rb) for rb in mid.resnets):
        return False
    if not all(
        attn is None or isinstance(attn, wanvae.WanAttentionBlock)
        for attn in mid.attentions
    ):
        return False
    if not all(
        isinstance(ub, wanvae.WanUpBlock)
        and all(_is_supported_resblock(rb) for rb in ub.resnets)
        for ub in decoder.up_blocks
    ):
        return False
    if not (
        _is_supported_norm(decoder.norm_out)
        and isinstance(decoder.nonlinearity, nn.SiLU)
        and _is_supported_conv3d(decoder.conv_out)
        and decoder.conv_out.out_channels <= 4
    ):
        return False
    return True


def install_fused_decode(decoder) -> bool:
    """Install the fused spatial-parallel TPU forward on ``decoder``."""
    if not _supports_fused_decode(decoder):
        return False

    from sglang.multimodal_gen import envs as gen_envs
    from sglang.multimodal_gen.runtime.layers import parallel_conv
    from sglang.multimodal_gen.runtime.models.vaes import wanvae

    orig_forward = decoder.forward

    def _prep_cache2(c: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor:
        if c is None:
            return torch.zeros(
                (x.shape[0], x.shape[1], 2, x.shape[3], x.shape[4]),
                dtype=x.dtype,
                device=x.device,
            )
        if c.shape[2] == 2:
            return c
        return F.pad(c, (0, 0, 0, 0, 2 - c.shape[2], 0))

    @functools.wraps(orig_forward)
    def fused_forward(x: torch.Tensor):
        cache_list = wanvae.feat_cache.get()
        if (
            not _is_fused_device(x)
            or x.dtype != torch.float32
            or decoder.conv_out.weight.dtype != torch.float32
            or x.dim() != 5
            or x.shape[-2] < decoder.world_size
            or parallel_conv.spatial_parallel_decode_disabled()
            or cache_list is None
            or wanvae.feat_idx.get() != 0
            or bool(wanvae.first_chunk.get())
            or not cache_list
            or cache_list[0] is None
        ):
            return orig_forward(x)

        dp_group = (
            decoder.conv_out.parallel_group
            or parallel_conv.get_decode_parallel_group_coordinator()
        )
        rank, ws = dp_group.rank_in_group, dp_group.world_size
        if ws <= 1:
            return orig_forward(x)

        # Causal tail padding: pad partial non-first chunks to chunk_frames along
        # time so arbitrary clip lengths reuse the same compiled graph.
        chunk_frames = max(
            1, int(gen_envs.SGLANG_DIFFUSION_WAN_VAE_DECODE_CHUNK_FRAMES)
        )
        real_t = x.shape[2]
        pad_t = 0
        if chunk_frames > 1 and 0 < real_t < chunk_frames:
            pad_t = chunk_frames - real_t
            x = F.pad(x, (0, 0, 0, 0, 0, pad_t))

        ops = _get_fused_ops()
        has_top, has_bot = rank > 0, rank < ws - 1
        prev_r, next_r = max(0, rank - 1), min(ws - 1, rank + 1)

        def _prep_and_halo(x_in: torch.Tensor, norm, idx: int):
            c = _prep_cache2(cache_list[idx], x_in)
            new_c, xp, edges = ops["norm_silu_prep_c2"](
                x_in, norm.gamma, float(norm.scale), c
            )
            cache_list[idx] = new_c
            ge = dp_group.all_gather(edges.contiguous(), dim=0, separate_tensors=False)
            return xp, ge, idx + 1

        def _run_resblock(x_in: torch.Tensor, rb, idx: int):
            h = (
                rb.conv_shortcut(x_in)
                if not isinstance(rb.conv_shortcut, nn.Identity)
                else x_in
            )
            xp1, ge1, idx = _prep_and_halo(x_in, rb.norm1, idx)
            pack1 = rb.conv1.out_channels == 96 and (xp1.shape[-1] % 2 == 0)
            x1 = ops["halo_conv3d"](
                xp1,
                ge1,
                rb.conv1.weight,
                rb.conv1.bias,
                has_top,
                has_bot,
                prev_r,
                next_r,
                pack1,
            )

            xp2, ge2, idx = _prep_and_halo(x1, rb.norm2, idx)
            pack2 = rb.conv2.out_channels == 96 and (xp2.shape[-1] % 2 == 0)
            y = ops["halo_conv3d_res"](
                xp2,
                ge2,
                rb.conv2.weight,
                rb.conv2.bias,
                h,
                has_top,
                has_bot,
                prev_r,
                next_r,
                pack2,
            )
            return y, idx

        x, expected_height = parallel_conv.split_for_parallel_decode(
            x, decoder.upsample_count, ws, rank
        )
        idx = 0

        x = wanvae._run_cached_causal_conv(decoder.conv_in, x, cache_list, idx)
        idx += 1

        mid = decoder.mid_block
        x, idx = _run_resblock(x, mid.resnets[0], idx)
        for attn, resnet in zip(mid.attentions, mid.resnets[1:], strict=True):
            if attn is not None:
                x = _run_sharded_math_attention(attn, x)
            x, idx = _run_resblock(x, resnet, idx)

        for ub in decoder.up_blocks:
            for rb in ub.resnets:
                x, idx = _run_resblock(x, rb, idx)
            if ub.upsamplers is not None:
                with wanvae.forward_context(
                    feat_cache_arg=cache_list, feat_idx_arg=idx
                ):
                    x = ub.upsamplers[0](x)
                    idx = wanvae.feat_idx.get()

        xpo, geo, idx = _prep_and_halo(x, decoder.norm_out, idx)
        x = ops["halo_conv_out"](
            xpo,
            geo,
            decoder.conv_out.weight,
            decoder.conv_out.bias,
            has_top,
            has_bot,
            prev_r,
            next_r,
        )
        wanvae.feat_idx.set(idx)
        out = parallel_conv.gather_and_trim_height(
            x, expected_height, parallel_group=dp_group
        )
        if pad_t > 0:
            t_scale = out.shape[2] // (real_t + pad_t)
            out = out[:, :, : real_t * t_scale, :, :]
        return out

    decoder.forward = fused_forward
    return True


def install(vae) -> None:
    """Patch a loaded ``AutoencoderKLWan`` (``TpuOOTPlatform.optimize_vae``)."""
    if getattr(vae, _INSTALLED, False):
        return
    conv_out = conv_out_channels()
    options = xla_options()
    fused = fused_decode_enabled()
    pallas_dec = pallas_decode_enabled()
    prec = vae_precision()
    install_full_frame_attention(vae)
    decoder = getattr(vae, "decoder", None)
    if decoder is not None and pad_conv_out(decoder, conv_out):
        logger.info(
            "Wan VAE decode: conv_out runs at %d output channels (zero-padded "
            "weights; the real channels are kept).",
            conv_out,
        )
    if fused and decoder is not None and install_fused_decode(decoder):
        logger.info(
            "Wan VAE decode: fused spatial-parallel decode enabled (non-first chunks)."
        )
    if options or prec or pallas_dec:
        torch_decode = vae.decode

        @functools.wraps(torch_decode)
        def decode(z, on_frames=None):
            if pallas_dec:
                from sglang_tpu.multimodal_gen import wan_vae_pallas

                pallas_out = wan_vae_pallas.try_pallas_decode(
                    vae, z, on_frames=on_frames
                )
                if pallas_out is not None:
                    return pallas_out
            with _matmul_precision_scope(prec), _xla_scope(options):
                return torch_decode(z, on_frames=on_frames)

        vae.decode = decode
        if pallas_dec:
            logger.info("Wan VAE decode: whole-VAE Pallas Mosaic decode enabled.")
        if options:
            logger.info("Wan VAE decode: XLA options %s for its programs.", options)
        if prec:
            logger.info("Wan VAE decode: scoped float32 matmul precision=%s.", prec)
    setattr(vae, _INSTALLED, True)
