# SPDX-License-Identifier: Apache-2.0
"""Bit-exact compressed-KV FP4 fake quantization on TPU.

Why: TPU f32 division is not correctly rounded. A quotient 1 ulp above an
     E2M1 tie rounds away from the even code, so ``blocks / scale`` moves some
     values a whole E2M1 step from the CPU/CUDA result.
How: REPLACE fake_quant_compressed_kv: same E4M3 scale, then pick the E2M1
     magnitude by comparing |x| with midpoint * scale (exact f32 products),
     ties to the even code. No division.
Upstream seam issue: not filed (local prototype).
Remove when: torch_tpu f32 division is correctly rounded.
"""

import torch

_FP4_MAX = 6.0
_FP8_MAX = 448.0
# (midpoint, step to the next E2M1 magnitude, tie rounds up to the even code)
_E2M1_MIDPOINTS = (
    (0.25, 0.5, False),
    (0.75, 0.5, True),
    (1.25, 0.5, False),
    (1.75, 0.5, True),
    (2.5, 1.0, False),
    (3.5, 1.0, True),
    (5.0, 2.0, False),
)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """REPLACE for fake_quant_compressed_kv: same values, no f32 division."""
    blocks = x.float().unflatten(-1, (-1, 16))
    magnitude = blocks.abs()
    amax = magnitude.amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / _FP4_MAX)).clamp(min=2**-9, max=_FP8_MAX)
    scale = scale.to(torch.float8_e4m3fn).float()
    level = torch.zeros_like(blocks)
    for midpoint, step, tie_up in _E2M1_MIDPOINTS:
        edge = midpoint * scale  # exact: 3-bit midpoint x 4-bit scale
        above = magnitude >= edge if tie_up else magnitude > edge
        level = level + above.float() * step
    deq = level * torch.sign(blocks) * scale
    return deq.flatten(-2).to(x.dtype)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.kernels.ops.quantization.fp4_fake_quant.fake_quant_compressed_kv",
            fake_quant_compressed_kv,
            HookType.REPLACE,
        ),
    ]
