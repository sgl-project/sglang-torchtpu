# SPDX-License-Identifier: Apache-2.0
"""Single-kernel W8A8 dense linear for decode-sized batches.

Replaces apply_tpu_fp8_linear's XLA chain (row pad, per-row amax, scale, FP8
cast, f32 scaled_mm, row/column rescale, narrow, cast; ~6 ops per linear) with
one Pallas call. Same math: per-row scale amax / fp8_max floored at 1e-12, an
unsaturated FP8 cast, an f32-accumulated FP8 dot, then x_scale * w_scale.

Uses K-blocked streaming (_kgrid_kernel, quantizing x once on k==0 and streaming
contiguous [bk, N] weight rows) when N-tiling would pick small N tiles (< 1024)
or wide N (>= 12288), e.g. 6144x2688 (6.0 us vs 12.2 us on tpu7x), 2048x12288,
512x16384; keeps N-blocked tiling for shapes with wide N tiles >= 1024.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Default row cap (SGLANG_TPU_FP8_LINEAR_SMALL_M_MAX_TOKENS); larger batches keep the XLA path.
MAX_TOKENS = 16
# Widest dividing tile first; 2048 over 1024 at N 6144: 6.2 vs 7.0 us at 4 rows, bit-exact (tpu7x).
_TILE_N = (2048, 1024, 512, 256, 128)
# Double-buffered FP8 weight tile bytes; larger shapes keep the XLA path.
_WEIGHT_TILE_BUDGET = 24 * 1024 * 1024
_KGRID_WEIGHT_BUDGET = 16 * 1024 * 1024


def _tile_n(k: int, n: int):
    return next(
        (t for t in _TILE_N if n % t == 0 and 2 * k * t <= _WEIGHT_TILE_BUDGET), None
    )


def _choose_bk(k: int, n: int):
    if k % 128 != 0 or n % 128 != 0:
        return None
    for bk in range((min(2048, k) // 128) * 128, 0, -128):
        if k % bk != 0:
            continue
        mult = 1 if bk == k else 2
        if mult * bk * n <= _KGRID_WEIGHT_BUDGET:
            return bk
    return None


def _use_kgrid(k: int, n: int) -> bool:
    bk = _choose_bk(k, n)
    if bk is None:
        return False
    tn = _tile_n(k, n)
    return tn is None or tn < 1024 or n >= 12288


def supports(tokens: int, k: int, n: int, max_tokens: int = MAX_TOKENS) -> bool:
    return (
        0 < tokens <= max_tokens
        and k % 128 == 0
        and n % 128 == 0
        and (_choose_bk(k, n) is not None or _tile_n(k, n) is not None)
    )


def _kernel(x_ref, w_ref, ws_ref, o_ref, *, fp8_dtype, fp8_max):
    x = x_ref[...].astype(jnp.float32)
    x_scale = jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True) / fp8_max, 1e-12)
    x_q = (x / x_scale).astype(fp8_dtype)
    acc = jax.lax.dot_general(
        x_q,
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    o_ref[...] = (acc * x_scale * ws_ref[...]).astype(o_ref.dtype)


def _kgrid_kernel(
    x_ref, w_ref, ws_ref, o_ref, acc_ref, xq_buf, xs_buf, *, nk, bk, fp8_dtype, fp8_max
):
    ki = pl.program_id(0)

    @pl.when(ki == 0)
    def _init():
        x = x_ref[...].astype(jnp.float32)
        xs = jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True) / fp8_max, 1e-12)
        xq_buf[...] = (x / xs).astype(fp8_dtype)
        xs_buf[...] = xs
        acc_ref[...] = jnp.zeros_like(acc_ref)

    xq_slice = xq_buf[:, pl.ds(ki * bk, bk)] if nk > 1 else xq_buf[...]
    acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
        xq_slice,
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    @pl.when(ki == nk - 1)
    def _epilogue():
        o_ref[...] = (acc_ref[...] * xs_buf[...] * ws_ref[...]).astype(o_ref.dtype)


def fp8_linear_small_m(
    x: jax.Array, weight: jax.Array, weight_scale: jax.Array
) -> jax.Array:
    """x [M, K] (M <= MAX_TOKENS), weight [K, N] FP8, weight_scale [N] or scalar."""
    tokens, k = x.shape
    n = weight.shape[1]
    ws = jnp.broadcast_to(weight_scale.astype(jnp.float32).reshape(-1), (n,)).reshape(
        1, n
    )
    if _use_kgrid(k, n):
        bk = _choose_bk(k, n)
        nk = k // bk
        return pl.pallas_call(
            functools.partial(
                _kgrid_kernel,
                nk=nk,
                bk=bk,
                fp8_dtype=weight.dtype,
                fp8_max=float(jnp.finfo(weight.dtype).max),
            ),
            grid=(nk,),
            in_specs=[
                pl.BlockSpec((tokens, k), lambda i: (0, 0)),
                pl.BlockSpec((bk, n), lambda i: (i, 0)),
                pl.BlockSpec((1, n), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((tokens, n), lambda i: (0, 0)),
            out_shape=jax.ShapeDtypeStruct((tokens, n), x.dtype),
            scratch_shapes=[
                pltpu.VMEM((tokens, n), jnp.float32),
                pltpu.VMEM((tokens, k), weight.dtype),
                pltpu.VMEM((tokens, 1), jnp.float32),
            ],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            name=f"fp8_linear_small_m_kgrid_{k}x{n}",
        )(x, weight, ws)

    tile_n = _tile_n(k, n)
    # The row block spans the whole token dim, so no pad op.
    out = pl.pallas_call(
        functools.partial(
            _kernel,
            fp8_dtype=weight.dtype,
            fp8_max=float(jnp.finfo(weight.dtype).max),
        ),
        grid=(n // tile_n,),
        in_specs=[
            pl.BlockSpec((tokens, k), lambda j: (0, 0)),
            pl.BlockSpec((k, tile_n), lambda j: (0, j)),
            pl.BlockSpec((1, tile_n), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((tokens, tile_n), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, n), x.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"fp8_linear_small_m_{k}x{n}",
    )(x, weight, ws)
    return out
