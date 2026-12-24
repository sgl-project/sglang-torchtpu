# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's query prep in one Pallas kernel.

In XLA the indexer ropes its query and key (a rotation dot and a rope fusion over
the query, one fusion over the key), then quantize_fp8_ue8m0 reads the query twice
more (per-head amax, then the quantize). This kernel reads the q projection's
``[T, heads * dim]`` output once and writes the FP8 query ``[T, heads, dim]`` the
top-k kernel reads, its power-of-two scales ``[T, heads]`` and the roped key.

Same math as rope_query_key's torch ops (``x * cos + (x @ rot) * sin`` on the first
``rope`` dims, bf16 after every op) and quantize_fp8_ue8m0 (dsa_key_store's
bit-exact exponent).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.dsa_key_store import _FP8_MAX_MANTISSA

# Token blocks, largest first; 16 = a bf16 sublane tile (one in-VMEM transpose).
_BLOCKS = (256, 128, 64, 32, 16)
_TILE = 16


def query_prep_block(num_tokens: int) -> int:
    """The kernel's token block for ``num_tokens``, or 0 when none divides it."""
    return next((b for b in _BLOCKS if num_tokens % b == 0), 0)


def _rope(x, rot, cos, sin, pass_lanes):
    """``x [T, dim]`` with its first lanes roped (``rot`` zero past them)."""
    rotated = jnp.dot(x, rot, preferred_element_type=jnp.float32).astype(x.dtype)
    return jnp.where(pass_lanes, x, x * cos + rotated * sin)


def _biased_exponent(bits):
    """quantize_fp8_ue8m0's scale exponent + 135 from abs_max's bits: 448 = 1.75 * 2**8,
    so abs_max / 448 rounds up a power when abs_max's mantissa passes 1.75's
    (adding 2**23 - 1 - 0x600000 carries into the exponent exactly then)."""
    return (bits + (0x7FFFFF - _FP8_MAX_MANTISSA)) >> 23


def _kernel(
    q_ref, k_ref, cs_ref, rot_ref, q8_ref, scale_ref, k_out_ref, res_ref, bits_ref
):  # fmt: skip
    # Per head: rope, quantize, then the values head-major into res_ref
    # [tokens / tile, heads * tile, dim]; each tile transposed to q8_ref [tokens, heads, dim].
    tokens, heads, dim = q8_ref.shape
    rope = rot_ref.shape[0]
    dtype = k_ref.dtype
    lane = lax.broadcasted_iota(jnp.int32, (1, dim), 1)
    pass_lanes = lane >= rope
    cs = cs_ref[...]  # [tokens, 2 * rope]: cos | sin
    cos = jnp.concatenate([cs[:, :rope], jnp.ones((tokens, dim - rope), dtype)], -1)
    sin = jnp.concatenate([cs[:, rope:], jnp.zeros((tokens, dim - rope), dtype)], -1)
    zeros = jnp.zeros((rope, dim - rope), dtype)
    rot = jnp.concatenate(
        [
            jnp.concatenate([rot_ref[...], zeros], -1),
            jnp.zeros((dim - rope, dim), dtype),
        ],
        0,
    )
    k_out_ref[...] = _rope(k_ref[...], rot, cos, sin, pass_lanes)

    for h in range(heads):
        x = _rope(q_ref[:, h * dim : (h + 1) * dim], rot, cos, sin, pass_lanes)
        x = x.astype(jnp.float32)
        bits = lax.bitcast_convert_type(
            jnp.max(jnp.abs(x), axis=-1, keepdims=True), jnp.int32
        )
        bits_ref[:, h : h + 1] = bits
        # 1 / scale; a subnormal abs_max clips to the smallest normal exponent (-126).
        inv_bits = jnp.minimum(127 + 135 - _biased_exponent(bits), 127 + 126) << 23
        inv_scale = lax.bitcast_convert_type(inv_bits, jnp.float32)
        # |x| * inv_scale <= 448 by the exponent's choice: quantize's clip is a no-op.
        values = (x * inv_scale).astype(jnp.float8_e4m3fn)
        res_ref[:, h * _TILE : (h + 1) * _TILE, :] = values.astype(dtype).reshape(
            tokens // _TILE, _TILE, dim
        )
    bits = bits_ref[...]
    # frexp(0)'s exponent 0 for an all-zero head (its values are 0 either way).
    exp = jnp.where(bits == 0, 0, jnp.maximum(_biased_exponent(bits) - 135, -126))
    scale_ref[...] = lax.bitcast_convert_type((exp + 127) << 23, jnp.float32)
    for s in range(tokens // _TILE):
        rows = res_ref[s].reshape(heads, _TILE, dim)
        q8_ref[s * _TILE : (s + 1) * _TILE] = jnp.swapaxes(rows, 0, 1).astype(
            q8_ref.dtype
        )


@functools.partial(jax.jit, static_argnames=("heads",))
def rope_quantize_query(
    query: jax.Array,  # bf16[T, heads * dim]
    key: jax.Array,  # bf16[T, dim]
    cos_sin: jax.Array,  # bf16[T, 2 * rope]
    rot: jax.Array,  # bf16[rope, rope]
    *,
    heads: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(fp8[T, heads, dim], f32[T, heads] scale, bf16[T, dim] roped key)``: the
    query roped and quantized as quantize_fp8_ue8m0 (values * scale ~ query)."""
    num_tokens, dim = key.shape
    rope = rot.shape[0]
    block = query_prep_block(num_tokens)
    if not block or query.shape[1] != heads * dim or heads > dim or rope > dim:
        raise ValueError(
            f"indexer query prep: {num_tokens} tokens, query {query.shape}, "
            f"{heads} heads, key {key.shape}, rope {rope}"
        )
    tok = lambda t: (t, 0)  # noqa: E731
    return pl.pallas_call(
        _kernel,
        grid=(num_tokens // block,),
        in_specs=[
            pl.BlockSpec((block, heads * dim), tok),
            pl.BlockSpec((block, dim), tok),
            pl.BlockSpec((block, 2 * rope), tok),
            pl.BlockSpec((rope, rope), lambda t: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, dim), lambda t: (t, 0, 0)),
            pl.BlockSpec((block, heads), tok),
            pl.BlockSpec((block, dim), tok),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, heads, dim), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((num_tokens, heads), jnp.float32),
            jax.ShapeDtypeStruct(key.shape, key.dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((block // _TILE, heads * _TILE, dim), key.dtype),
            pltpu.VMEM((block, heads), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="dsa_index_query_prep",
    )(query, key, cos_sin, rot)
