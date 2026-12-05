# SPDX-License-Identifier: Apache-2.0
"""PyTorch references of the MiniMax-H3 VAE Pallas kernels, for their tests.

Each function computes its kernel's arithmetic as float32 matmuls of the bf16
parts (every product of bf16 values is exact in float32), so only the float32
summation order differs from the kernel.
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


def flash_attention(q, k, v):
    """softmax(q k^T / 8) v as the flash kernel computes it, on fp16
    [batch, tokens, heads * 64] q/k/v, rounded to fp16 once."""
    parts = [p for t in (q, k, v) for p in bf16_parts(t.float())]
    return flash_parts(*parts).to(torch.float16)
