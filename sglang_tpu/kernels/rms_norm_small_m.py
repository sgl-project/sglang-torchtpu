# SPDX-License-Identifier: Apache-2.0
"""RMSNorm (optionally after a residual add) of a decode-sized batch in one kernel.

RMSNorm.forward_native's XLA chain is 2-4 ops per norm at a few rows (variance
reduce, rsqrt multiply, weight multiply and cast; plus the residual add), each a
launch of under a microsecond of work. Same math in f32: ``x (+ residual)``,
``x * rsqrt(mean(x^2) + eps)``, then the weight multiply and the cast.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _normalize(x, w_ref, o_ref, *, eps, cast_x_before_out_mul):
    variance = jnp.mean(x * x, axis=-1, keepdims=True)
    x = x * jax.lax.rsqrt(variance + eps)
    w = w_ref[...].reshape(1, -1)
    if cast_x_before_out_mul:
        o_ref[...] = w * x.astype(o_ref.dtype)
    else:
        o_ref[...] = (x * w.astype(jnp.float32)).astype(o_ref.dtype)


def _kernel(x_ref, w_ref, o_ref, *, eps, cast_x_before_out_mul):
    _normalize(
        x_ref[...].astype(jnp.float32), w_ref, o_ref, eps=eps,
        cast_x_before_out_mul=cast_x_before_out_mul,
    )  # fmt: skip


def _add_kernel(x_ref, r_ref, w_ref, o_ref, r_out_ref, *, eps, cast_x_before_out_mul):
    x = x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
    r_out_ref[...] = x.astype(r_out_ref.dtype)
    _normalize(x, w_ref, o_ref, eps=eps, cast_x_before_out_mul=cast_x_before_out_mul)


def rms_norm_small_m(
    x: jax.Array,  # [M, H]
    weight: jax.Array,  # [H]
    residual: jax.Array | None = None,  # [M, H]
    *,
    eps: float,
    cast_x_before_out_mul: bool = False,
):
    """``out`` [M, H] in x's dtype; with ``residual``, ``(out, x + residual)``, the
    sum rounded to x's dtype."""
    rows, hidden = x.shape
    # The weight stays 1-D: a [1, H] view outside the kernel is a relayout copy per call.
    w = pl.BlockSpec((hidden,), lambda i: (0,))
    full = lambda: pl.BlockSpec((rows, hidden), lambda i: (0, 0))  # noqa: E731
    params = dict(eps=eps, cast_x_before_out_mul=cast_x_before_out_mul)
    out_shape = jax.ShapeDtypeStruct((rows, hidden), x.dtype)
    common = dict(
        grid=(1,),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
    )
    if residual is None:
        return pl.pallas_call(
            functools.partial(_kernel, **params),
            in_specs=[full(), w],
            out_specs=full(),
            out_shape=out_shape,
            name=f"rms_norm_small_m_{hidden}",
            **common,
        )(x, weight)
    return pl.pallas_call(
        functools.partial(_add_kernel, **params),
        in_specs=[full(), full(), w],
        out_specs=[full(), full()],
        out_shape=[out_shape, out_shape],
        name=f"add_rms_norm_small_m_{hidden}",
        **common,
    )(x, residual, weight)
