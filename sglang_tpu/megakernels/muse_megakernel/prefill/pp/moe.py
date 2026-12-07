# SPDX-License-Identifier: Apache-2.0
"""PP-stage MoE glue kernels (PFConfig-independent, one device, no collectives).

pp_post_combine: the post-expert RMS norm, the top-k weighted sum over a token's slots and the
e4m3 row quantization of the result in one Pallas pass over the expert outputs, replacing
v0's XLA chain on [T, top_k, He] f32 (norm, weight, sum, row max, divide, cast).

The expert outputs arrive slot-major: row k * T + t is slot k of token t, so each slot is a
contiguous [T, He] slab and the kernel reads top_k row blocks of the same operand.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_FP8_MAX = 448.0
# tokens per grid step: top_k blocks of [tokens, He] bf16 plus the f32 temporaries of one slot
_COMBINE_TOKENS = 32


def _combine_kernel(*refs, topk: int, eps: float):
    y_refs = refs[:topk]
    gain_ref, w_ref, o_ref, s_ref = refs[topk:]
    gain = gain_ref[...]
    w = w_ref[...]
    out = None
    for k in range(topk):
        x = y_refs[k][...].astype(jnp.float32) * gain
        ms = jnp.mean(x * x, axis=1, keepdims=True)
        z = x * jax.lax.rsqrt(ms + eps) * w[:, k : k + 1]
        out = z if out is None else out + z
    s = jnp.maximum(jnp.max(jnp.abs(out), axis=1, keepdims=True), 1e-30) / _FP8_MAX
    o_ref[...] = (out / s).astype(o_ref.dtype)
    s_ref[...] = jnp.broadcast_to(s, s_ref.shape)


def pp_post_combine(y, gain, tw, *, rows: int, topk: int, eps: float):
    """y [topk * rows, He] bf16 slot-major, gain [He] f32 (the norm's weight), tw [rows, topk]
    f32 -> (u8 [rows, He] e4m3, u_s [rows, 1] f32): sum_k rms(y_k * gain) * tw_k, each row
    scaled to e4m3's range (as program._fp8_rows)."""
    he = y.shape[1]
    tb = min(_COMBINE_TOKENS, rows)
    while rows % tb:
        tb //= 2
    steps = rows // tb
    y_specs = [
        pl.BlockSpec((tb, he), functools.partial(lambda i, k: (k * steps + i, 0), k=k))
        for k in range(topk)
    ]
    u8, s = pl.pallas_call(
        functools.partial(_combine_kernel, topk=topk, eps=eps),
        grid=(steps,),
        in_specs=[
            *y_specs,
            pl.BlockSpec((1, he), lambda i: (0, 0)),
            pl.BlockSpec((tb, 128), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, he), lambda i: (i, 0)),
            pl.BlockSpec((tb, 128), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, he), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((rows, 128), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=f"pp_post_combine-t{rows}-k{topk}-h{he}-tb{tb}",
    )(
        *([y] * topk),
        gain.astype(jnp.float32).reshape(1, he),
        # lane-padded weights: column k is slot k
        jnp.pad(tw.astype(jnp.float32), ((0, 0), (0, 128 - topk))),
    )
    return u8, s[:, :1]

