# SPDX-License-Identifier: Apache-2.0
"""Per-row dynamic FP8 quantize of a prefill activation in one pass (TPU).

``x [M, K]`` -> ``(q [M, K] fp8, scale [M, 1] f32)`` with ``scale`` = row amax
/ fp8 max (floored at 1e-12) and ``q = x * (1 / scale)``: the scheme of
``fp8_linear._quantize_activation_per_row``, multiplying by the reciprocal
instead of dividing. XLA emits it as an amax pass and a divide pass that each
recompute the activation's producer (an RMSNorm, a SiLU-mul); this kernel reads
the row block once and lets XLA fuse the producer into its input.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Elements per row block (a power-of-two row count); measured in a layer chain:
# 2^21 is faster alone at K=6144 but slows the surrounding XLA ops more.
_BLOCK_ELEMS = 1 << 20
_VMEM_LIMIT = 32 << 20


def _block_rows(m: int, k: int) -> int:
    bm = 32
    while bm * 2 * k <= _BLOCK_ELEMS and bm * 2 <= m:
        bm *= 2
    return bm


def quantize_rows_supported(m: int, k: int) -> bool:
    return m % _block_rows(m, k) == 0 and k % 128 == 0 and 32 * k <= _BLOCK_ELEMS


def _kernel(x_ref, q_ref, s_ref, *, fp8_max):
    x = x_ref[...].astype(jnp.float32)
    s = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True) / fp8_max, 1e-12)
    s_ref[...] = s
    q_ref[...] = (x * (1.0 / s)).astype(q_ref.dtype)


def fp8_quantize_rows(x: jax.Array, fp8_dtype=jnp.float8_e4m3fn):
    m, k = x.shape
    bm = _block_rows(m, k)
    return pl.pallas_call(
        functools.partial(_kernel, fp8_max=float(jnp.finfo(fp8_dtype).max)),
        grid=(m // bm,),
        in_specs=[pl.BlockSpec((bm, k), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((bm, k), lambda i: (i, 0)),
            pl.BlockSpec((bm, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((m, k), fp8_dtype),
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT,
            allow_input_fusion=[True],
        ),
        name=f"fp8_quantize_rows_{bm}",
    )(x)
