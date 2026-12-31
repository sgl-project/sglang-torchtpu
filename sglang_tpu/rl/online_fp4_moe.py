# SPDX-License-Identifier: Apache-2.0
"""Online FP4 E2M1 routed experts for ``--quantization fp8`` engines (W4A8, K block 256).

With SGLANG_TPU_ONLINE_FP4_EXPERTS=1 the online channelwise MoE path of rl.fp8_reload
quantizes routed experts from their BF16 weights to FP4 instead of FP8, at startup and
after every RL weight reload. Dense layers stay FP8 channelwise.

The format is MaxText's ``quantize_weight_per_channel(w, weight_dtype=float4_e2m1fn,
block_size=256)``, byte for byte: one float32 scale ``absmax / 6`` per (expert, 256-wide
K block, output channel), 0 for an all-zero block; values times the reciprocal scale
(0 when the scale is 0), clipped to +-6 and rounded half to even; -0 keeps its sign bit.
XLA evaluates that ``absmax / 6`` as ``absmax * float32(1 / 6)``, so this code does too.
The packed weights run W4A8 on Pallas gmm_v2 through apply_tpu_fp8_moe.
"""

from __future__ import annotations

import torch

from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.platforms import current_platform
from sglang_tpu.envs import envs

# The reference rollout's MOE_REQUANTIZE_BLOCK_SIZE; gmm_v2 runs W4A8 at blocks 256 and 512.
FP4_BLOCK_SIZE = 256
_FP4_MAX = 6.0
_FP4_SIGN_BIT = 0x8
# Float32 / int32 copies of a chunk alive at once inside quantize_fp4_e2m1_kblock.
_QUANTIZE_TRANSIENT_COPIES = 6

_REQUIREMENT = (
    "SGLANG_TPU_ONLINE_FP4_EXPERTS=1 needs --quantization fp8 on a BF16 checkpoint "
    "with --tpu-fp8-runtime channelwise"
)


def online_fp4_experts_enabled() -> bool:
    return envs.SGLANG_TPU_ONLINE_FP4_EXPERTS.get()


def validate_online_fp4_experts_args(
    *, quantization: str | None, tpu_fp8_runtime: str
) -> None:
    """Refuse the switch at startup where no MoE layer would take it."""
    if not online_fp4_experts_enabled():
        return
    if quantization != "fp8" or tpu_fp8_runtime != "channelwise":
        raise ValueError(
            f"{_REQUIREMENT}; got --quantization {quantization} "
            f"--tpu-fp8-runtime {tpu_fp8_runtime}."
        )


def refuse_online_fp4_experts(what: str) -> None:
    raise ValueError(f"{_REQUIREMENT}; {what} cannot be served as online FP4 experts.")


def quantize_fp4_e2m1_kblock(
    weight: torch.Tensor, *, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[E, N, K]`` -> E2M1 codes uint8 ``[E, N, K]`` (sign bit 0x8) and float32 scales ``[E, N, K / block_size]``."""
    from sglang_tpu.dsv4_mxfp4_moe import _FP4_E2M1_THRESHOLDS

    num_experts, out_dim, in_dim = weight.shape
    if in_dim % block_size != 0:
        raise ValueError(
            f"FP4 expert K dimension {in_dim} is not a multiple of the block size {block_size}."
        )
    w = weight.to(torch.float32).reshape(
        num_experts, out_dim, in_dim // block_size, block_size
    )
    scale = w.abs().amax(dim=-1, keepdim=True) * (1.0 / _FP4_MAX)
    # A subnormal absmax gives a subnormal scale whose reciprocal overflows to inf (codes of +-6 for a block of
    # ~1e-39 values); XLA flushes such blocks to zero, so do the same here.
    scale = torch.where(
        scale < torch.finfo(torch.float32).tiny, torch.zeros_like(scale), scale
    )
    scale_inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    scaled = (w * scale_inv).clamp(-_FP4_MAX, _FP4_MAX)
    del w
    magnitude = scaled.abs()
    thresholds = torch.tensor(
        _FP4_E2M1_THRESHOLDS, dtype=torch.float32, device=magnitude.device
    )
    lower = torch.bucketize(magnitude, thresholds, out_int32=True, right=False)
    upper = torch.bucketize(magnitude, thresholds, out_int32=True, right=True)
    del magnitude
    # A value on a threshold has lower + 1 == upper; the even code has the even mantissa.
    index = torch.where((lower & 1) == 1, upper, lower).to(torch.uint8)
    del lower, upper
    # Integer sign bit, so -0 keeps it; TorchTPU lacks copysign (engram_host.signed_sqrt).
    negative = scaled.view(torch.int32) < 0
    codes = index | (negative.to(torch.uint8) << 3)
    return codes.reshape(num_experts, out_dim, in_dim), scale.squeeze(-1)


def pack_fp4_kmajor(
    codes: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Codes ``[E, N, K]`` and scales ``[E, N, K/B]`` -> gmm_v2 ``(E, K/2, N)`` uint8 and ``(E, K/B, 1, N)`` float32.

    Two codes per byte along K, the even K in the low nibble, as dsv4_mxfp4_moe packs.
    """
    packed_nk = codes[..., 0::2] | (codes[..., 1::2] << 4)
    packed_kn = packed_nk.transpose(1, 2).contiguous()
    scale_kn = scale.to(torch.float32).transpose(1, 2).unsqueeze(2).contiguous()
    return packed_kn, scale_kn


def dequantize_fp4_kmajor(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """gmm_v2 ``(E, K/2, N)`` uint8 and ``(E, K/B, 1, N)`` scales -> float32 ``[E, N, K]``."""
    from sglang_tpu.dsv4_mxfp4_moe import _FP4_E2M1_LUT

    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=packed.device)
    packed_nk = packed.transpose(1, 2)
    low = lut[(packed_nk & 0x0F).long()]
    high = lut[(packed_nk >> 4).long()]
    values = torch.stack((low, high), dim=-1).flatten(-2)
    num_experts, out_dim, in_dim = values.shape
    scale_nk = scale.squeeze(2).transpose(1, 2).to(torch.float32)
    block_size = in_dim // scale_nk.shape[-1]
    return (
        values.reshape(num_experts, out_dim, -1, block_size) * scale_nk.unsqueeze(-1)
    ).reshape(num_experts, out_dim, in_dim)


def prepare_tpu_online_fp4_moe_weights(layer: torch.nn.Module) -> None:
    """Quantize the BF16 ``[E, N, K]`` experts of ``layer`` into gmm_v2's packed-FP4 layout in place.

    The weight and scale Parameters keep their objects (rl.fp8_reload restores them).
    """
    device = layer.w13_weight.device
    free_bytes = current_platform.get_available_memory()[0]
    # The transient budget of prepare_tpu_online_fp8_moe_weights.
    target_transient_bytes = int(min(2 * 1024**3, max(256 * 1024**2, free_bytes // 4)))
    for w_name in ("w13_weight", "w2_weight"):
        w_param = getattr(layer, w_name)
        num_experts, n, k = w_param.shape
        if k % FP4_BLOCK_SIZE != 0:
            raise ValueError(
                f"{w_name}: online FP4 experts need K = {k} to be a multiple of "
                f"{FP4_BLOCK_SIZE} on every rank (hidden size, and the per-rank "
                "MoE intermediate size; use expert parallelism instead of MoE TP)."
            )
        chunk = max(
            1, target_transient_bytes // (_QUANTIZE_TRANSIENT_COPIES * n * k * 4)
        )
        packed = torch.empty((num_experts, k // 2, n), dtype=torch.uint8, device=device)
        scale = torch.empty(
            (num_experts, k // FP4_BLOCK_SIZE, 1, n), dtype=torch.float32, device=device
        )
        for c0 in range(0, num_experts, chunk):
            c1 = min(c0 + chunk, num_experts)
            codes, s_chunk = quantize_fp4_e2m1_kblock(
                w_param.data[c0:c1], block_size=FP4_BLOCK_SIZE
            )
            p_chunk, s_chunk = pack_fp4_kmajor(codes, s_chunk)
            del codes
            packed[c0:c1].copy_(p_chunk)
            scale[c0:c1].copy_(s_chunk)
            del p_chunk, s_chunk
            # Drain so this chunk's float32 transient frees before the next.
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
        copy_or_rebind_param(layer, w_name, packed)
        copy_or_rebind_param(layer, f"{w_name}_scale", scale)
    layer.weight_block_size = None
