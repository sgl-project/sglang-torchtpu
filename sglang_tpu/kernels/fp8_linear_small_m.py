# SPDX-License-Identifier: Apache-2.0
"""Single-kernel W8A8 dense linear for decode-sized batches.

Replaces apply_tpu_fp8_linear's XLA chain (row pad, per-row amax, scale, FP8
cast, f32 scaled_mm, row/column rescale, narrow, cast; ~6 ops per linear) with
one Pallas call. Same math: per-row scale amax / fp8_max floored at 1e-12, an
unsaturated FP8 cast, an f32-accumulated FP8 dot, then x_scale * w_scale.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows handled by the kernel; larger batches keep the XLA path.
# Capped at 24 (bs=6 verify at nextn=3, draft bs<=24): T<=24 beats the XLA path
# while T>=32 adds MSA copy-done pressure.
MAX_TOKENS = 24
_TILE_N = (1024, 512, 256, 128)
# Double-buffered FP8 weight tile bytes; larger shapes keep the XLA path.
_WEIGHT_TILE_BUDGET = 24 * 1024 * 1024
# Upper cap for scoped VMEM; right-sized below this so XLA MSA keeps prefetch
# headroom on 64 MiB v7x VMEM.
_VMEM_LIMIT = 32 * 1024 * 1024


def _tile_n(k: int, n: int):
    return next(
        (t for t in _TILE_N if n % t == 0 and 2 * k * t <= _WEIGHT_TILE_BUDGET), None
    )


def _vmem_limit(
    tokens: int, k: int, tile_n: int, *, x_itemsize: int, w_itemsize: int
) -> int:
    """Scoped VMEM: double-buffered weight/scale/output tiles, activation tile,
    and f32 activation/dot temporaries (sglang_tpu/kernels/vmem_limit.py)."""
    from sglang_tpu.kernels.vmem_limit import _MIB, padded_bytes

    need = (
        padded_bytes((tokens, k), x_itemsize)
        + 2 * padded_bytes((k, tile_n), w_itemsize)
        + 2 * padded_bytes((tile_n,), 4)
        + 2 * padded_bytes((tokens, tile_n), x_itemsize)
        + 2 * padded_bytes((tokens, k), 4)  # f32 activation / quantized copy
        + padded_bytes((tokens, tile_n), 4)  # f32 dot result
    )
    limit = -(-int(need * 1.25 + 4 * _MIB) // _MIB) * _MIB
    return min(_VMEM_LIMIT, limit)


def supports(tokens: int, k: int, n: int) -> bool:
    return 0 < tokens <= MAX_TOKENS and k % 128 == 0 and _tile_n(k, n) is not None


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
    o_ref[...] = (acc * x_scale * ws_ref[...].reshape(1, -1)).astype(o_ref.dtype)


def fp8_linear_small_m(
    x: jax.Array, weight: jax.Array, weight_scale: jax.Array
) -> jax.Array:
    """x [M, K] (M <= MAX_TOKENS), weight [K, N] FP8, weight_scale [N] or scalar."""
    tokens, k = x.shape
    n = weight.shape[1]
    tile_n = _tile_n(k, n)
    # Keep ws 1-D: reshaping to (1, n) outside the kernel triggers a per-call
    # relayout op (f32 [N] and [1, N] tile differently on TPU).
    ws = weight_scale.astype(jnp.float32).reshape(-1)
    if ws.shape != (n,):
        ws = jnp.broadcast_to(ws, (n,))
    # The row block spans the whole token dim, so no pad op.
    # Leave weight unconstrained so XLA MSA keeps prefetching small weights
    # (e.g. shared experts) into VMEM within the freed scoped-VMEM headroom.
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
            pl.BlockSpec((tile_n,), lambda j: (j,)),
        ],
        out_specs=pl.BlockSpec((tokens, tile_n), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((tokens, n), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_vmem_limit(
                tokens,
                k,
                tile_n,
                x_itemsize=jnp.dtype(x.dtype).itemsize,
                w_itemsize=jnp.dtype(weight.dtype).itemsize,
            ),
        ),
        name=f"fp8_linear_small_m_{k}x{n}",
    )(x, weight, ws)
    return out
