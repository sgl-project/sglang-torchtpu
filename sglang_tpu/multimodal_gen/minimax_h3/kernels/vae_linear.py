# SPDX-License-Identifier: Apache-2.0
"""fp16-faithful pieces of the MiniMax-H3 video VAE's Pallas kernels.

The H3 ViT decoder runs its blocks under fp16 autocast. XLA runs an fp16 dot
as three bf16 MXU passes (hi*hi + hi*lo + lo*hi of the operands' exact bf16
parts) with float32 accumulation. Mosaic has no fp16 vector type on tpu7x, so
the kernels take fp16 values as their bits (int16) and share:

- the codec: fp16 bits to float32 exactly (subnormals through an integer to
  float conversion, which float32 flush-to-zero never sees), and float32 to its
  fp16 rounding (to nearest even, with subnormals, overflow to inf and NaN);
- :func:`split_bf16`: a value of at most 16 significant bits as bf16 hi
  (rounded to nearest) plus lo (the exact rest).
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu's
# _infer_static_argnums identifies tensor arguments by `annotation is
# jax.Array`, which needs evaluated annotations on registered functions.

import jax.numpy as jnp
from jax import lax

NT_DIMS = (((1,), (1,)), ((), ()))


def round_up(x: int, multiple: int) -> int:
    return (x + multiple - 1) // multiple * multiple


def decode_fp16(h):
    """int32 holding fp16 bits -> float32, exactly."""
    a = h & 0x7FFF
    sign = (h & 0x8000) << 16
    # Rebias the exponent (inf/NaN to 255); subnormals are a * 2^-24.
    normal = (a << 13) + jnp.where(a >= 0x7C00, 0x70000000, 0x38000000)
    sub = lax.bitcast_convert_type(a.astype(jnp.float32) * 2.0**-24, jnp.int32)
    return lax.bitcast_convert_type(
        jnp.where(a < 0x400, sub, normal) | sign, jnp.float32
    )


def encode_fp16(f):
    """float32 -> int32 holding its fp16 rounding's bits (to nearest even)."""
    u = lax.bitcast_convert_type(f, jnp.int32)
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFFFFFF
    normal = (a + ((a >> 13) & 1) + (0xFFF - 0x38000000)) >> 13
    # Below 2^-14: the float32 sum with 0.5 rounds to a multiple of 2^-24.
    sub = (
        lax.bitcast_convert_type(
            lax.bitcast_convert_type(a, jnp.float32) + 0.5, jnp.int32
        )
        - 0x3F000000
    )
    h = jnp.where(a < 0x38800000, sub, normal)
    h = jnp.where(a >= 0x477FF000, 0x7C00, h)
    h = jnp.where(a > 0x7F800000, 0x7E00, h)
    return h | sign


def split_bf16(f):
    """float32 holding at most 16 significant bits (an fp16 value, or a bf16
    product of two) -> bf16 (hi, lo) with hi + lo == f exactly.

    A non-finite f gives a non-finite hi (inf - inf leaves lo NaN). The kernels
    keep that: an infinite operand's products and sums come out non-finite
    either way, and a select here would sit in the weight-split and softmax
    loops."""
    hi = f.astype(jnp.bfloat16)
    return hi, (f - hi.astype(jnp.float32)).astype(jnp.bfloat16)
