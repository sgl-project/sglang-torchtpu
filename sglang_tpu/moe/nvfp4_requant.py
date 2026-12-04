# SPDX-License-Identifier: Apache-2.0
"""NVFP4 expert requantization to wider scale blocks (pure torch, any device)."""

from __future__ import annotations

import torch

# Served requant blocks: the decode megakernel's and fused-RS's W4A16 block-scaled arms.
QBLOCK_SIZES = (256,)
# Load-time coarse W4A8 requant blocks, widest first (512 halves scale HBM vs 256).
TPU_NVFP4_REQUANT_BLOCK_SIZES = (512, 256)
NVFP4_SERVED_GROUP = 16
_E2M1_MAX = 6.0
# e2m1 magnitude midpoints; True where a tie rounds up (to the even code).
_E2M1_MIDPOINTS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    exp = ((codes >> 1) & 3).float()
    mant = (codes & 1).float()
    mag = torch.where(exp == 0, 0.5 * mant, (1.0 + 0.5 * mant) * torch.exp2(exp - 1.0))
    return torch.where(codes >= 8, -mag, mag)


def _quantize_e2m1_blocks(
    wb: torch.Tensor,
    *,
    block_dim: int,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_scale = wb.abs().amax(dim=block_dim) / _E2M1_MAX
    if scale_dtype == torch.float8_e4m3fn:
        raw_scale = raw_scale.clamp(max=float(torch.finfo(scale_dtype).max))
    sb = raw_scale.to(scale_dtype)
    # |w| against midpoint x scale: exact in f32 for bf16/fp8 scales, so ties
    # resolve without division (zero/underflowed blocks compare against 1.0 -> 0).
    sbf = sb.float()
    sbf = torch.where(sbf > 0, sbf, 1.0).unsqueeze(block_dim)
    a = wb.abs()
    idx = torch.zeros_like(a, dtype=torch.uint8)
    for mid, tie_up in _E2M1_MIDPOINTS:
        idx += (a >= mid * sbf if tie_up else a > mid * sbf).to(torch.uint8)
    return idx | ((wb < 0).to(torch.uint8) << 3), sb


def _fold_checkpoint_global_scale(
    scale: torch.Tensor, global_scale: torch.Tensor | None
) -> torch.Tensor:
    s = scale.float()
    if global_scale is None:
        return s
    gs = global_scale.float()
    if gs.ndim == 2 and gs.shape[1] > 1:
        half = s.shape[1] // 2
        return torch.cat(
            (s[:, :half] * gs[:, 0:1, None], s[:, half:] * gs[:, 1:2, None]),
            dim=1,
        )
    return s * gs.reshape(gs.shape[0], -1)[:, 0, None, None]


def resolve_nvfp4_requant_block_size(
    hidden_size: int,
    intermediate_size: int,
    source_group_size: int,
    requant_group_size: int | str | None = None,
) -> int:
    """Resolve the runtime block size for TPU NVFP4 MoE weights.

    ``None`` keeps ``source_group_size``. ``"auto"`` picks the widest block in
    ``TPU_NVFP4_REQUANT_BLOCK_SIZES`` dividing both ``hidden_size`` and
    ``intermediate_size`` when ``source_group_size`` is narrower, falling back
    to ``source_group_size`` otherwise. An explicit int fails closed if
    incompatible.
    """
    if requant_group_size is None:
        return source_group_size
    if requant_group_size == "auto":
        if source_group_size >= min(TPU_NVFP4_REQUANT_BLOCK_SIZES):
            return source_group_size
        for block in TPU_NVFP4_REQUANT_BLOCK_SIZES:
            if (
                block % source_group_size == 0
                and hidden_size % block == 0
                and intermediate_size % block == 0
            ):
                return block
        return source_group_size
    if isinstance(requant_group_size, bool) or not isinstance(requant_group_size, int):
        raise ValueError(
            f"Unsupported requant_group_size={requant_group_size!r}; "
            f"expected None, 'auto', or one of {TPU_NVFP4_REQUANT_BLOCK_SIZES}."
        )
    if requant_group_size == source_group_size:
        return source_group_size
    if requant_group_size not in TPU_NVFP4_REQUANT_BLOCK_SIZES:
        raise ValueError(
            f"Unsupported requant_group_size={requant_group_size}; "
            f"expected one of {TPU_NVFP4_REQUANT_BLOCK_SIZES}."
        )
    if (
        requant_group_size % source_group_size != 0
        or hidden_size % requant_group_size != 0
        or intermediate_size % requant_group_size != 0
    ):
        raise ValueError(
            f"Cannot requantize NVFP4 MoE from block {source_group_size} to "
            f"{requant_group_size} for hidden_size={hidden_size}, "
            f"intermediate_size={intermediate_size}."
        )
    return requant_group_size


def requant_nvfp4_blocks(
    packed: torch.Tensor, scale: torch.Tensor, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused-RS NVFP4 [E, K, N/2] uint8 (low nibble column 2m) + [E, K/16, N] scales -> codes
    re-rounded to one bf16 scale (amax / 6) per block K rows, and those scales [E, K/block, N].
    """
    e, k, half_n = packed.shape
    n = 2 * half_n
    if k % block or block % NVFP4_SERVED_GROUP:
        raise ValueError(f"cannot requantize K={k} to blocks of {block}")
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(e, k, n)
    w = _e2m1_values(codes) * scale.float().repeat_interleave(
        k // scale.shape[1], dim=1
    )
    wb = w.reshape(e, k // block, block, n)
    out_codes, sb = _quantize_e2m1_blocks(wb, block_dim=2, scale_dtype=torch.bfloat16)
    out = out_codes.reshape(e, k, half_n, 2)
    return out[..., 0] | (out[..., 1] << 4), sb


def requant_nvfp4_checkpoint_blocks(
    packed: torch.Tensor,
    scale: torch.Tensor,
    block: int,
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint-layout NVFP4 [E, N, K/2] uint8 (low nibble col 2k) + [E, N, K/G_src]
    scales (with optional per-expert global_scale) -> requantized [E, N, K/2] uint8 and
    [E, N, K/block] scales in ``scale_dtype``.
    """
    e, n, half_k = packed.shape
    k = 2 * half_k
    src_blocks = scale.shape[2]
    if k % src_blocks != 0:
        raise ValueError(f"K={k} is not divisible by scale blocks={src_blocks}")
    src_group = k // src_blocks
    if k % block or block % src_group:
        raise ValueError(
            f"cannot requantize K={k} from block {src_group} to block {block}"
        )
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(
        e, n, src_blocks, src_group
    )
    s_f32 = _fold_checkpoint_global_scale(scale, global_scale)
    w = _e2m1_values(codes) * s_f32.unsqueeze(-1)
    wb = w.reshape(e, n, k // block, block)
    out_codes, sb = _quantize_e2m1_blocks(wb, block_dim=3, scale_dtype=scale_dtype)
    out = out_codes.reshape(e, n, half_k, 2)
    return out[..., 0] | (out[..., 1] << 4), sb
