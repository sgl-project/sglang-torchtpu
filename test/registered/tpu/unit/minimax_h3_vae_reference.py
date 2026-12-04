# SPDX-License-Identifier: Apache-2.0
"""PyTorch references of the MiniMax-H3 VAE Pallas kernels, for their tests.

Each function computes its kernel's arithmetic as float32 matmuls of the bf16
parts (every product of bf16 values is exact in float32), so only the float32
summation order (and an rsqrt's last bit) differs from the kernel. The decode
tests use them as stand-ins for the TPU ops on CPU.
"""

import math

import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=0,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="MiniMax-H3 VAE kernel references (a helper of the kernel and decode tests)",
)

HEAD = 64


def bf16_parts(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 holding fp16 (or float32) values -> float32 holding bf16 hi and
    lo, hi rounded to nearest (an fp16 value is hi + lo exactly)."""
    hi = t.to(torch.bfloat16).float()
    lo = torch.where(torch.isinf(t), torch.zeros_like(t), t - hi)
    return hi, lo.to(torch.bfloat16).float()


def split_fp16(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An fp16 tensor as bf16 (hi, lo) with ``hi + lo == t`` exactly; an
    infinity gives (inf, 0), a NaN (nan, nan)."""
    if t.dtype != torch.float16:
        raise TypeError(f"split_fp16 takes fp16, got {t.dtype}")
    hi = t.to(torch.bfloat16)
    lo = t.float() - hi.float()
    lo = torch.where(torch.isinf(t), torch.zeros_like(lo), lo)
    return hi, lo.to(torch.bfloat16)


def three_products(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """hi*hi + hi*lo + lo*hi of the bf16 parts of float32 x and of weight
    [n, k] (fp16, or its bits as int16) or its held split [2, n, k]."""
    xh, xl = bf16_parts(x)
    if weight.dim() == 3:
        wh, wl = weight.float().unbind(0)
    else:
        wh, wl = bf16_parts(weight.view(torch.float16).float())
    return xh @ wh.t() + xh @ wl.t() + xl @ wh.t()


def _rms_rows(h, weight, eps):
    """The fused RMSNorm prologue: (h * weight, 1/RMS of each row), f32."""
    h = h.float()
    return h * weight, torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)


def fused_qkv(h, norm, weight, bias, tables, eps, qk_eps, half):
    """The qkv kernel -> its six bf16 parts (qh, ql, kh, kl, vh, vl)."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        x, r = _rms_rows(h, norm, eps)
        y = three_products(x, weight) * r
        batch, rows, _ = y.shape
        bias = bias[:3].view(torch.float16).float().view(3, -1, HEAD)
        y = y.view(batch, rows, -1, 3, HEAD) + bias.transpose(0, 1)
        cos, sin = (t[None, :, None, :HEAD] for t in tables)
        parts = []
        for index, t in enumerate(y.unbind(3)):
            if index < 2:  # q and k
                t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + qk_eps)
                rotated = [t[..., half : 2 * half], t[..., :half], t[..., 2 * half :]]
                t = t * cos + torch.cat(rotated, -1) * sin
            parts += [p.bfloat16() for p in bf16_parts(t.reshape(batch, rows, -1))]
        return parts


def fused_residual(x, weight, bias, scale, h):
    """h + (x W^T + b) * scale as the out and w2 kernels compute it."""
    if x.dtype == torch.int16:
        x = x.view(torch.float16)
    with torch.autocast(device_type=h.device.type, enabled=False):
        acc = three_products(x.float(), weight)
        return h + (acc + bias.view(torch.float16).float()) * scale


def fused_gate(h, norm, weight, bias, eps):
    """fp16 bits of SiLU(gate) * up as the w1 kernel computes it."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        x, r = _rms_rows(h, norm, eps)
        y = three_products(x, weight) * r
        gate, up = (y + bias.view(torch.float16).float()).chunk(2, -1)
        return (gate * up / (1 + torch.exp(-gate))).half().view(torch.int16)


def flash_parts(qh, ql, kh, kl, vh, vl, seq=None):
    """The flash kernel on the bf16 parts [batch, rows, heads * 64] (keys from
    ``seq`` on are padding): scores qh.kh + qh.kl + ql.kh minus the shift 64,
    exp2 of them times log2(e) / 8, P split into bf16 parts, P V and the row
    sums from all four exact products -> f32."""
    batch, rows, width = qh.shape
    seq = rows if seq is None else seq
    heads = width // HEAD
    with torch.autocast(device_type=qh.device.type, enabled=False):

        def split_heads(t, count):
            t = t[:, :count].float().reshape(batch, count, heads, HEAD)
            return t.transpose(1, 2)

        qh, ql = (split_heads(t, rows) for t in (qh, ql))
        kh, kl, vh, vl = (split_heads(t, seq) for t in (kh, kl, vh, vl))
        scale = HEAD**-0.5
        bound = HEAD**0.5
        scores = qh @ kh.transpose(-1, -2)
        scores = scores + qh @ kl.transpose(-1, -2)
        scores = scores + ql @ kh.transpose(-1, -2)
        e = torch.exp2((scores - bound / scale) * (scale * math.log2(math.e)))
        eh, el = bf16_parts(e)
        out = (eh @ vh + eh @ vl) + (el @ vh + el @ vl)
        out = out / (eh.sum(-1, keepdim=True) + el.sum(-1, keepdim=True))
    return out.transpose(1, 2).reshape(batch, rows, width)


def split_weight(bits):
    """int16 fp16 bits [n, k] -> bf16 [2, n, k], their exact hi and lo."""
    with torch.autocast(device_type=bits.device.type, enabled=False):
        return torch.stack(split_fp16(bits.view(torch.float16)))


# The fused ops' arithmetic in the order kernels/vae_fused.py ops() returns them.
OPS = (fused_qkv, fused_residual, fused_gate, flash_parts, split_weight)


def flash_attention(q, k, v):
    """softmax(q k^T / 8) v as the flash kernel computes it, on fp16
    [batch, tokens, heads * 64] q/k/v, rounded to fp16 once."""
    parts = [p for t in (q, k, v) for p in bf16_parts(t.float())]
    return flash_parts(*parts).to(torch.float16)
