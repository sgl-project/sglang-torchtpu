# SPDX-License-Identifier: Apache-2.0
"""MLA's absorbed, roped query in the sparse kernel's padded head, in one kernel.

Per head the query is ``[q_nope @ w_kc, rope(q_pe), 0]``: kv_lora_rank + rope lanes,
zero-padded to the 128-aligned head the sparse MLA kernel reads (640 for GLM). Built
by XLA, the W_UK bmm and the rope run tokens-minor, so the query of the attention
token split was transposed before its all-to-all and twice after it. This kernel
reads the q_b output row-major and writes ``[T, heads, padded]``, which is the
all-to-all operand as is. After the exchange, unpack_window_queries places each
source's block in the kernel's head order in one pipelined copy (XLA's transpose
of the same move ran at a quarter of HBM speed).

The math is the XLA path's: one bf16 dot with f32 accumulation per head for W_UK,
the rope's rotation as the same exact +-1 dot, and ``q_pe * cos + rotated * sin``
rounded to bf16 after every op, as the torch ops in
DeepseekScalingRotaryEmbedding._forward_tpu are.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
# A grid step's query-in plus query-out bytes (64 heads: 64 tokens a step).
_BLOCK_BYTES = 8 << 20
# Head-major path: tokens per step, the cap on a step's query-in plus query-out bytes
# (double-buffered), and the VMEM it may use. Measured on tpu7x at 2,048 tokens x 64
# heads: 4 heads a step 82 us, 2 heads 89, 1 head 110 (the 64-token path: 271).
_HEAD_MAJOR_TOKENS = 2048
_HEAD_MAJOR_BYTES = 16 << 20
_HEAD_MAJOR_VMEM = 48 << 20


def padded_head_dim(kv_lora_rank: int, rope_dim: int) -> int:
    return -(-(kv_lora_rank + rope_dim) // LANES) * LANES


def _kernel(q_ref, w_kc_ref, cos_sin_ref, rot_ref, out_ref, *, nope: int, rope: int):
    heads, latent = w_kc_ref.shape[0], w_kc_ref.shape[2]
    dtype = out_ref.dtype
    cos_sin = cos_sin_ref[...]
    cos, sin = cos_sin[:, :rope], cos_sin[:, rope:]
    rot = rot_ref[...]
    zeros = jnp.zeros((q_ref.shape[0], out_ref.shape[-1] - latent - rope), dtype)
    for h in range(heads):
        start = h * (nope + rope)
        q_nope = q_ref[:, start : start + nope]
        absorbed = jnp.dot(
            q_nope, w_kc_ref[h], preferred_element_type=jnp.float32
        ).astype(dtype)
        q_pe = q_ref[:, start + nope : start + nope + rope]
        rotated = jnp.dot(q_pe, rot, preferred_element_type=jnp.float32).astype(dtype)
        roped = q_pe * cos + rotated * sin
        out_ref[:, h, :] = jnp.concatenate([absorbed, roped, zeros], axis=-1)


def _head_major_kernel(
    q_ref, w_kc_ref, cos_sin_ref, rot_ref, out_ref, *, nope: int, rope: int
):
    # A block of tokens of ``group`` heads: q_ref [tokens, group * (nope + rope)],
    # out_ref [tokens, group * width]; same per-head math as _kernel.
    group, latent = w_kc_ref.shape[0], w_kc_ref.shape[2]
    width = out_ref.shape[-1] // group
    dtype = out_ref.dtype
    cos_sin = cos_sin_ref[...]
    cos, sin = cos_sin[:, :rope], cos_sin[:, rope:]
    rot = rot_ref[...]
    zeros = jnp.zeros((q_ref.shape[0], width - latent - rope), dtype)
    for h in range(group):
        start = h * (nope + rope)
        absorbed = jnp.dot(
            q_ref[:, start : start + nope],
            w_kc_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(dtype)
        q_pe = q_ref[:, start + nope : start + nope + rope]
        rotated = jnp.dot(q_pe, rot, preferred_element_type=jnp.float32).astype(dtype)
        roped = q_pe * cos + rotated * sin
        out_ref[:, h * width : (h + 1) * width] = jnp.concatenate(
            [absorbed, roped, zeros], axis=-1
        )


def _head_major(q, w_kc, cos_sin, rot, *, width):
    # Grid over head groups, then token blocks: each W_UK block is fetched once, and
    # the dots see thousands of rows instead of 64.
    num_tokens = q.shape[0]
    heads, nope, latent = w_kc.shape
    rope = rot.shape[0]
    block = min(num_tokens, _HEAD_MAJOR_TOKENS)
    group = next(
        (
            g
            for g in (4, 2, 1)
            if heads % g == 0
            and g * (nope + rope) % LANES == 0
            and block * g * (nope + rope + width) * q.dtype.itemsize
            <= _HEAD_MAJOR_BYTES
        ),
        None,
    )
    if group is None:
        raise ValueError(
            f"head-major query: no head group of {heads} heads x {nope + rope} lanes "
            f"is 128-lane aligned within {_HEAD_MAJOR_BYTES} bytes a step"
        )
    out = pl.pallas_call(
        functools.partial(_head_major_kernel, nope=nope, rope=rope),
        grid=(heads // group, pl.cdiv(num_tokens, block)),
        in_specs=[
            pl.BlockSpec((block, group * (nope + rope)), lambda h, t: (t, h)),
            pl.BlockSpec((group, nope, latent), lambda h, t: (h, 0, 0)),
            pl.BlockSpec((block, 2 * rope), lambda h, t: (t, 0)),
            pl.BlockSpec(rot.shape, lambda h, t: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block, group * width), lambda h, t: (t, h)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, heads * width), q.dtype),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_HEAD_MAJOR_VMEM),
        name="mla_absorbed_padded_query_hm",
    )(q, w_kc, cos_sin, rot)
    return out.reshape(num_tokens, heads, width)


# Token-major output of the head-major path: heads per grid step and tokens per step
# (measured best of 128 / 256 / 512 tokens, 16 / 32 heads).
_TM_HEADS = 16
_TM_TOKENS = 256
# Tokens per in-VMEM transpose: one bf16 sublane tile.
_TM_TILE = 16


def _head_major_tokens_kernel(
    q_ref, w_kc_ref, cos_sin_ref, rot_ref, *refs, nope, rope, with_key
):
    # As _head_major_kernel into res_ref [tokens / tile, group * tile, width] (head-major
    # within a tile), then each tile transposed to out_ref [tokens, group, width].
    if with_key:
        k_ref, out_ref, k_out_ref, res_ref = refs
    else:
        out_ref, res_ref = refs
    group, latent = w_kc_ref.shape[0], w_kc_ref.shape[2]
    tokens, width = q_ref.shape[0], out_ref.shape[-1]
    tile = _TM_TILE
    dtype = out_ref.dtype
    cos_sin = cos_sin_ref[...]
    cos, sin = cos_sin[:, :rope], cos_sin[:, rope:]
    rot = rot_ref[...]
    if with_key:
        # Every head group rewrites the block: an output block is written back at
        # each visit.
        k = k_ref[...]
        k_rot = jnp.dot(k, rot, preferred_element_type=jnp.float32).astype(dtype)
        k_out_ref[...] = k * cos + k_rot * sin

    zeros = jnp.zeros((tokens, width - latent - rope), dtype)
    for h in range(group):
        start = h * (nope + rope)
        absorbed = jnp.dot(
            q_ref[:, start : start + nope],
            w_kc_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(dtype)
        q_pe = q_ref[:, start + nope : start + nope + rope]
        rotated = jnp.dot(q_pe, rot, preferred_element_type=jnp.float32).astype(dtype)
        roped = q_pe * cos + rotated * sin
        res = jnp.concatenate([absorbed, roped, zeros], axis=-1)
        res_ref[:, h * tile : (h + 1) * tile, :] = res.reshape(
            tokens // tile, tile, width
        )
    for s in range(tokens // tile):
        rows = res_ref[s].reshape(group, tile, width)
        out_ref[s * tile : (s + 1) * tile] = jnp.swapaxes(rows, 0, 1)


def _head_major_tokens(q, w_kc, cos_sin, rot, *, width, k_pe=None):
    """``_head_major``'s math written as ``[T, heads, width]`` tiles directly; with
    ``k_pe`` also the key's rope (``(out, k_pe)``)."""
    num_tokens = q.shape[0]
    heads, nope, latent = w_kc.shape
    rope = rot.shape[0]
    group, block = _TM_HEADS, min(num_tokens, _TM_TOKENS)
    if heads % group or num_tokens % block or block % _TM_TILE:
        raise ValueError(
            f"token-major query: {heads} heads, {num_tokens} tokens do not tile by "
            f"{group} heads x {block} tokens"
        )
    with_key = k_pe is not None
    key_spec = pl.BlockSpec((block, rope), lambda h, t: (t, 0))
    out_spec = pl.BlockSpec((block, group, width), lambda h, t: (t, h, 0))
    out_shape = jax.ShapeDtypeStruct((num_tokens, heads, width), q.dtype)
    return pl.pallas_call(
        functools.partial(
            _head_major_tokens_kernel, nope=nope, rope=rope, with_key=with_key
        ),
        grid=(heads // group, num_tokens // block),
        in_specs=[
            pl.BlockSpec((block, group * (nope + rope)), lambda h, t: (t, h)),
            pl.BlockSpec((group, nope, latent), lambda h, t: (h, 0, 0)),
            pl.BlockSpec((block, 2 * rope), lambda h, t: (t, 0)),
            pl.BlockSpec(rot.shape, lambda h, t: (0, 0)),
            *([key_spec] if with_key else []),
        ],
        out_specs=[out_spec, key_spec] if with_key else out_spec,
        out_shape=[out_shape, jax.ShapeDtypeStruct(k_pe.shape, q.dtype)]
        if with_key
        else out_shape,
        scratch_shapes=[
            pltpu.VMEM((block // _TM_TILE, group * _TM_TILE, width), q.dtype)
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_HEAD_MAJOR_VMEM),
        name="mla_absorbed_padded_query_hmt" + ("k" if with_key else ""),
    )(q, w_kc, cos_sin, rot, *([k_pe] if with_key else []))


def _heads_out_kernel(
    q_ref, w_kc_ref, cos_sin_ref, rot_ref, *refs, nope, rope, with_key
):
    # _head_major_kernel's math, each head's rows stored as they leave its dot:
    # out_ref [group, tokens, width].
    if with_key:
        k_ref, out_ref, k_out_ref = refs
    else:
        (out_ref,) = refs
    group, latent = w_kc_ref.shape[0], w_kc_ref.shape[2]
    width = out_ref.shape[-1]
    dtype = out_ref.dtype
    cos_sin = cos_sin_ref[...]
    cos, sin = cos_sin[:, :rope], cos_sin[:, rope:]
    rot = rot_ref[...]
    if with_key:
        # Every head group rewrites the block (written back at each visit).
        k = k_ref[...]
        k_rot = jnp.dot(k, rot, preferred_element_type=jnp.float32).astype(dtype)
        k_out_ref[...] = k * cos + k_rot * sin
    zeros = jnp.zeros((q_ref.shape[0], width - latent - rope), dtype)
    for h in range(group):
        start = h * (nope + rope)
        absorbed = jnp.dot(
            q_ref[:, start : start + nope],
            w_kc_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(dtype)
        q_pe = q_ref[:, start + nope : start + nope + rope]
        rotated = jnp.dot(q_pe, rot, preferred_element_type=jnp.float32).astype(dtype)
        roped = q_pe * cos + rotated * sin
        out_ref[h] = jnp.concatenate([absorbed, roped, zeros], axis=-1)


def _heads_out(q, w_kc, cos_sin, rot, *, width, k_pe=None):
    """``_head_major``'s math as ``[heads, T, width]`` (no transpose anywhere); with
    ``k_pe`` also the key's rope (``(out, k_pe)``)."""
    num_tokens = q.shape[0]
    heads, nope, latent = w_kc.shape
    rope = rot.shape[0]
    block = min(num_tokens, _HEAD_MAJOR_TOKENS)
    group = next(
        (
            g
            for g in (4, 2, 1)
            if heads % g == 0
            and g * (nope + rope) % LANES == 0
            and block * g * (nope + rope + width) * q.dtype.itemsize
            <= _HEAD_MAJOR_BYTES
        ),
        None,
    )
    if group is None:
        raise ValueError(
            f"head-major query: no head group of {heads} heads x {nope + rope} lanes "
            f"is 128-lane aligned within {_HEAD_MAJOR_BYTES} bytes a step"
        )
    with_key = k_pe is not None
    key_spec = pl.BlockSpec((block, rope), lambda h, t: (t, 0))
    out_spec = pl.BlockSpec((group, block, width), lambda h, t: (h, t, 0))
    out_shape = jax.ShapeDtypeStruct((heads, num_tokens, width), q.dtype)
    return pl.pallas_call(
        functools.partial(_heads_out_kernel, nope=nope, rope=rope, with_key=with_key),
        grid=(heads // group, pl.cdiv(num_tokens, block)),
        in_specs=[
            pl.BlockSpec((block, group * (nope + rope)), lambda h, t: (t, h)),
            pl.BlockSpec((group, nope, latent), lambda h, t: (h, 0, 0)),
            pl.BlockSpec((block, 2 * rope), lambda h, t: (t, 0)),
            pl.BlockSpec(rot.shape, lambda h, t: (0, 0)),
            *([key_spec] if with_key else []),
        ],
        out_specs=[out_spec, key_spec] if with_key else out_spec,
        out_shape=[out_shape, jax.ShapeDtypeStruct(k_pe.shape, q.dtype)]
        if with_key
        else out_shape,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_HEAD_MAJOR_VMEM),
        name="mla_absorbed_padded_query_heads" + ("k" if with_key else ""),
    )(q, w_kc, cos_sin, rot, *([k_pe] if with_key else []))


def _key_rope_kernel(cos_sin_ref, rot_ref, k_ref, k_out_ref, *, rope):
    # _heads_out_kernel's key lines, op for op.
    dtype = k_out_ref.dtype
    cos_sin = cos_sin_ref[...]
    cos, sin = cos_sin[:, :rope], cos_sin[:, rope:]
    k = k_ref[...]
    k_rot = jnp.dot(k, rot_ref[...], preferred_element_type=jnp.float32).astype(dtype)
    k_out_ref[...] = k * cos + k_rot * sin


@jax.jit
def roped_key(k_pe, cos_sin, rot):
    """absorbed_padded_query_heads' roped key alone (``with_key``), from its kernel's
    math on the same token blocks: same bits, without waiting for the query."""
    num_tokens, rope = k_pe.shape
    block = min(num_tokens, _HEAD_MAJOR_TOKENS)
    key_spec = pl.BlockSpec((block, rope), lambda t: (t, 0))
    return pl.pallas_call(
        functools.partial(_key_rope_kernel, rope=rope),
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[
            pl.BlockSpec((block, 2 * rope), lambda t: (t, 0)),
            pl.BlockSpec(rot.shape, lambda t: (0, 0)),
            key_spec,
        ],
        out_specs=key_spec,
        out_shape=jax.ShapeDtypeStruct(k_pe.shape, cos_sin.dtype),
        name="mla_key_rope",
    )(cos_sin, rot, k_pe)


@functools.partial(jax.jit, static_argnames=("with_key",))
def absorbed_padded_query_heads(q, w_kc, cos_sin, rot, k_pe, *, with_key: bool):
    """absorbed_padded_query's (and with ``with_key`` absorbed_padded_key_query's)
    math, the query as ``[heads, T, padded]``: what the head-major sparse MLA path
    (SGLANG_TPU_DSA_HEAD_MAJOR_ATTN) reads. Same bits."""
    width = padded_head_dim(w_kc.shape[2], rot.shape[0])
    if with_key:
        return _heads_out(q, w_kc, cos_sin, rot, width=width, k_pe=k_pe)
    return _heads_out(q, w_kc, cos_sin, rot, width=width), k_pe


def q_b_query_heads(q_lora, w_qb, w_qb_scale, w_kc, cos_sin, rot, k_pe):
    """The q_b projection as fp8_linear's Pallas path (FP8 rows per token, one-group
    FP8 GEMM), then absorbed_padded_query_heads with the key: ``q_lora`` bf16[T, K],
    ``w_qb`` fp8[K, heads * (nope + rope)], ``w_qb_scale`` f32[N]. Same bits as the
    separate ops."""
    from sglang_tpu.kernels.fp8_quantize_rows import fp8_quantize_rows
    from sglang_tpu.kernels.mla_vc_o_proj import fp8_group_gemm

    x_q, x_scale = fp8_quantize_rows(q_lora)
    q = fp8_group_gemm(x_q, w_qb, x_scale.reshape(1, -1, 1), w_qb_scale)
    return absorbed_padded_query_heads(q, w_kc, cos_sin, rot, k_pe, with_key=True)


@functools.partial(
    jax.jit, static_argnames=("block_tokens", "head_major", "token_major_out")
)
def absorbed_padded_key_query(
    q: jax.Array,  # bf16[T, heads * (nope + rope)]; the q_b output, row-major
    w_kc: jax.Array,  # bf16[heads, nope, kv_lora_rank]
    cos_sin: jax.Array,  # bf16[T, 2 * rope]
    rot: jax.Array,  # bf16[rope, rope]
    k_pe: jax.Array,  # bf16[T, rope]; the latent key's rope part
    *,
    block_tokens: int | None = None,
    head_major: bool = False,
    token_major_out: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """absorbed_padded_query's query and ``k_pe`` roped the same way (the torch
    rope's math: ``k * cos + (k @ rot) * sin`` in bf16); the head-major
    token-major kernel ropes the key in its grid steps."""
    if head_major and token_major_out:
        width = padded_head_dim(w_kc.shape[2], rot.shape[0])
        return _head_major_tokens(q, w_kc, cos_sin, rot, width=width, k_pe=k_pe)
    out = absorbed_padded_query(
        q, w_kc, cos_sin, rot, block_tokens=block_tokens, head_major=head_major,
        token_major_out=token_major_out,
    )  # fmt: skip
    rope = rot.shape[0]
    k_rot = jnp.dot(k_pe, rot, preferred_element_type=jnp.float32).astype(k_pe.dtype)
    return out, k_pe * cos_sin[:, :rope] + k_rot * cos_sin[:, rope:]


@functools.partial(
    jax.jit, static_argnames=("block_tokens", "head_major", "token_major_out")
)
def absorbed_padded_query(
    q: jax.Array,  # bf16[T, heads * (nope + rope)]; the q_b output, row-major
    w_kc: jax.Array,  # bf16[heads, nope, kv_lora_rank]
    cos_sin: jax.Array,  # bf16[T, 2 * rope]; [cos | sin] of each token's position
    rot: jax.Array,  # bf16[rope, rope]; the rope's +-1 rotation (q_pe @ rot)
    *,
    block_tokens: int | None = None,
    head_major: bool = False,
    token_major_out: bool = False,
) -> jax.Array:
    """bf16[T, heads, padded_head_dim]: ``[q_nope @ w_kc, rope(q_pe), 0]`` per head.
    ``block_tokens`` None: 256, fewer when a block's rows pass _BLOCK_BYTES (VMEM).
    ``head_major`` runs a few heads over many tokens per grid step instead; same bits.
    ``token_major_out`` (with it) writes the result's tiles directly; same bits."""
    num_tokens = q.shape[0]
    heads, nope, latent = w_kc.shape
    rope = rot.shape[0]
    if q.shape[1] != heads * (nope + rope) or cos_sin.shape != (num_tokens, 2 * rope):
        raise ValueError(
            f"q {q.shape}, cos_sin {cos_sin.shape} do not match w_kc {w_kc.shape} "
            f"and rot {rot.shape}"
        )
    width = padded_head_dim(latent, rope)
    if head_major and token_major_out:
        return _head_major_tokens(q, w_kc, cos_sin, rot, width=width)
    if head_major:
        return _head_major(q, w_kc, cos_sin, rot, width=width)
    if block_tokens is None:
        row_bytes = (q.shape[1] + heads * width) * q.dtype.itemsize
        block_tokens = min(256, 1 << int(math.log2(max(1, _BLOCK_BYTES // row_bytes))))
    block = min(block_tokens, num_tokens)
    return pl.pallas_call(
        functools.partial(_kernel, nope=nope, rope=rope),
        grid=(pl.cdiv(num_tokens, block),),
        in_specs=[
            pl.BlockSpec((block, q.shape[1]), lambda i: (i, 0)),
            pl.BlockSpec(w_kc.shape, lambda i: (0, 0, 0)),
            pl.BlockSpec((block, 2 * rope), lambda i: (i, 0)),
            pl.BlockSpec(rot.shape, lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block, heads, width), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, heads, width), q.dtype),
        name="mla_absorbed_padded_query",
    )(q, w_kc, cos_sin, rot)


def _unpack_kernel(*refs):
    *blocks, out_ref = refs
    out_ref[...] = jnp.concatenate([b[0] for b in blocks], axis=1)


@jax.jit
def unpack_window_queries(x: jax.Array) -> jax.Array:
    """``[world, rows, heads, d]`` (the all-to-all's source-major blocks) to
    ``[rows, world * heads, d]``: source s's heads at s * heads. Pure data movement."""
    world, rows, heads, d = x.shape
    # The output's bf16 tiles hold 8 heads: a block covers 8 // heads sources.
    group = max(1, 8 // heads)
    if (group * heads) % 8 or world % group:
        raise ValueError(f"cannot unpack {x.shape}: heads per tile must divide 8")
    block = math.gcd(rows, 256)
    in_specs = [
        pl.BlockSpec(
            (1, block, heads, d),
            functools.partial(lambda j, r, g: (group * g + j, r, 0, 0), j),
        )
        for j in range(group)
    ]
    return pl.pallas_call(
        _unpack_kernel,
        grid=(rows // block, world // group),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block, group * heads, d), lambda r, g: (r, g, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, world * heads, d), x.dtype),
        name="mla_unpack_window_queries",
    )(*([x] * group))
