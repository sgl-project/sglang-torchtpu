# SPDX-License-Identifier: Apache-2.0
"""Residual add + RMSNorm + per-row FP8 quantize of an activation in one pass (TPU).

``x (+ residual) (+ post) [M, H]`` -> ``(residual_out, normed, q, scale)``: the sum
in f32 and its bf16 rounding (the new residual), ``sum * rsqrt(mean(sum^2) + eps)
* weight`` cast to the activation dtype, and that output's per-row FP8 quantize
as kernels/fp8_quantize_rows.py computes it. XLA spends a sum-of-squares pass, a
norm-apply pass and the quantize pass per norm, each re-reading the summands.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Row-block elements: 256 rows of 6144 keeps the double-buffered blocks under VMEM.
_BLOCK_ELEMS = 256 * 6144
_VMEM_LIMIT = 60 << 20


def block_rows(m: int, h: int) -> int:
    """The row block for [m, h], or 0 where the kernel does not apply."""
    if h % 128:
        return 0
    for bm in (256, 128, 64, 32, 16):
        if bm * h <= _BLOCK_ELEMS and m % bm == 0:
            return bm
    return 0


def _kernel(*refs, eps, fp8_max, n_in):
    in_refs, w_ref = refs[:n_in], refs[n_in]
    r_out_ref, y_ref, q_ref, s_ref = refs[n_in + 1 :]
    x = in_refs[0][...].astype(jnp.float32)
    for r in in_refs[1:]:
        x = x + r[...].astype(jnp.float32)
    r_out_ref[...] = x.astype(r_out_ref.dtype)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    y = (x * w_ref[...].astype(jnp.float32)).astype(y_ref.dtype)
    y_ref[...] = y
    y = y.astype(jnp.float32)
    s = jnp.maximum(jnp.max(jnp.abs(y), axis=1, keepdims=True) / fp8_max, 1e-12)
    s_ref[...] = s
    q_ref[...] = (y * (1.0 / s)).astype(q_ref.dtype)


def add_rmsnorm_fp8(inputs, weight, *, eps: float, fp8_dtype=jnp.float8_e4m3fn):
    """``inputs``: the summands (x, residual[, post]), each [M, H] in one dtype."""
    m, h = inputs[0].shape
    bm = block_rows(m, h)
    dt = inputs[0].dtype
    row = pl.BlockSpec((bm, h), lambda i: (i, 0))
    return pl.pallas_call(
        functools.partial(
            _kernel, eps=eps, fp8_max=float(jnp.finfo(fp8_dtype).max), n_in=len(inputs)
        ),
        grid=(m // bm,),
        in_specs=[row] * len(inputs) + [pl.BlockSpec((1, h), lambda i: (0, 0))],
        out_specs=[row, row, row, pl.BlockSpec((bm, 1), lambda i: (i, 0))],
        out_shape=[
            jax.ShapeDtypeStruct((m, h), dt),
            jax.ShapeDtypeStruct((m, h), dt),
            jax.ShapeDtypeStruct((m, h), fp8_dtype),
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=_VMEM_LIMIT
        ),
        name=f"add_rmsnorm_fp8_{bm}",
    )(*inputs, weight.reshape(1, h))
