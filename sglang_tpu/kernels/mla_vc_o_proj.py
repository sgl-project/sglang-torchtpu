# SPDX-License-Identifier: Apache-2.0
"""Absorbed-MLA output path for prefill: ``o_proj(bmm(latent, w_vc))`` with a
channelwise W8A8 FP8 ``o_proj``, as two Pallas calls (TPU).

``mla_vc_quant``: ``latent [T, H, L] @ w_vc [H, L, V]`` per head, then the FP8
quantize of ``[T, H * V]`` with one scale per (token, group of
``VC_GROUP_HEADS`` heads), in one pass over the latent. It reads the latent in
the attention kernel's layout, token-major or head-major ``[H, T, L]``; a
``[T, H * L]`` view would cost XLA a relayout of the whole latent.

``fp8_group_gemm``: ``x_q [M, K]`` FP8 times ``w [K, N]`` FP8, one f32 sub-dot
per activation-scale column group, times the per-output-channel weight scale;
bf16 out. Not bit-equal to XLA's convolution (under 0.3% of the output's L2).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_FP8 = jnp.float8_e4m3fn
_FP8_MAX = float(jnp.finfo(_FP8).max)
# Leaves XLA ~8 MiB of the 64 MiB core VMEM around the call.
_VMEM_LIMIT = 56 << 20

# (K, N, column groups) -> (row block, column block, K block); measured on one
# tpu7x core at 2,048 rows (243 us vs XLA's 324 us with its fused epilogue).
_GEMM_TILES = {
    (16384, 6144, 8): (1024, 1024, 8192),
    # MLA q_b as a dense per-row-scaled linear (fp8_linear): 83.5 us vs XLA's 97.
    (2048, 16384, 1): (1024, 2048, 2048),
}
# Scoped VMEM per (K, N, column groups) where the default is more than the tiles need.
_GEMM_VMEM = {(2048, 16384, 1): 32 << 20}
# Heads per activation-scale group and token block of mla_vc_quant; measured
# (80 us at 2,048 tokens x 64 heads; 16 heads or 2,048 tokens overflow VMEM).
VC_GROUP_HEADS = 8
_VC_TOKEN_BLOCK = 1024


def _gemm_tiles(m: int, k: int, n: int, groups: int):
    t = _GEMM_TILES.get((k, n, groups))
    if t is None:
        return None
    bm, bn, bk = t
    bm = min(bm, m)
    if m % bm or bm % 32 or n % bn or k % bk or bk % (k // groups):
        return None
    return bm, bn, bk


def fp8_gemm_supported(m: int, k: int, n: int) -> bool:
    """True when fp8_group_gemm has a measured one-group config for [m, k] x [k, n]."""
    return _gemm_tiles(m, k, n, 1) is not None


def mla_vc_o_proj_supported(tokens: int, heads: int, lat: int, v: int, n: int) -> bool:
    """True when both kernels have a measured config for these shapes."""
    tb = min(_VC_TOKEN_BLOCK, tokens)
    return (
        heads % VC_GROUP_HEADS == 0
        and tokens % tb == 0
        and tb % 32 == 0
        and lat % 128 == 0
        and v % 128 == 0
        and _gemm_tiles(tokens, heads * v, n, heads // VC_GROUP_HEADS) is not None
    )


def _gemm_kernel(x_ref, w_ref, xs_ref, ws_ref, o_ref, *acc, nk, ng, gk):
    k = pl.program_id(2)
    d = None
    for g in range(ng):
        dg = (
            jnp.dot(
                x_ref[:, g * gk : (g + 1) * gk],
                w_ref[g * gk : (g + 1) * gk, :],
                preferred_element_type=jnp.float32,
            )
            * xs_ref[g]
        )
        d = dg if d is None else d + dg
    if nk == 1:
        o_ref[...] = (d * ws_ref[...]).astype(o_ref.dtype)
        return
    (acc_ref,) = acc

    @pl.when(k == 0)
    def _():
        acc_ref[...] = d

    @pl.when(jnp.logical_and(k > 0, k < nk - 1))
    def _():
        acc_ref[...] += d

    @pl.when(k == nk - 1)
    def _():
        o_ref[...] = ((acc_ref[...] + d) * ws_ref[...]).astype(o_ref.dtype)


def fp8_group_gemm(
    x_q: jax.Array, w: jax.Array, x_scale: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """x_q [M, K] fp8, w [K, N] fp8, x_scale [G, M, 1] f32 (one per row and
    K // G column group), w_scale [N] f32 -> bf16 [M, N]."""
    m, k = x_q.shape
    n = w.shape[1]
    groups = x_scale.shape[0]
    bm, bn, bk = _gemm_tiles(m, k, n, groups)
    nk = k // bk
    gk = k // groups
    ng = bk // gk
    return pl.pallas_call(
        functools.partial(_gemm_kernel, nk=nk, ng=ng, gk=gk),
        grid=(m // bm, n // bn, nk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
            pl.BlockSpec((bk, bn), lambda i, j, kk: (kk, j)),
            pl.BlockSpec((ng, bm, 1), lambda i, j, kk: (kk, i, 0)),
            pl.BlockSpec((1, bn), lambda i, j, kk: (0, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)] if nk > 1 else [],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=_GEMM_VMEM.get((k, n, groups), _VMEM_LIMIT),
        ),
        name=f"fp8_group_gemm_{bm}_{bn}_{bk}_g{gk}",
    )(x_q, w, x_scale.astype(jnp.float32), w_scale.astype(jnp.float32).reshape(1, n))


def _vc_quant_kernel(a_ref, w_ref, q_ref, s_ref, *, hg, v, head_major):
    # Head-major in VMEM: indexing a head out of the sublane dim is 2.5x slower.
    a = a_ref[...] if head_major else pltpu.einshape("thl->htl", a_ref[...])
    vs = [
        jnp.dot(a[j], w_ref[j], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        for j in range(hg)
    ]
    m = jnp.abs(vs[0])
    for x in vs[1:]:
        m = jnp.maximum(m, jnp.abs(x))
    s = jnp.maximum(
        jnp.max(m, axis=1, keepdims=True).astype(jnp.float32) / _FP8_MAX, 1e-12
    )
    s_ref[...] = s
    r = 1.0 / s
    for j, x in enumerate(vs):
        q_ref[:, j * v : (j + 1) * v] = (x.astype(jnp.float32) * r).astype(_FP8)


def mla_vc_quant(latent: jax.Array, w_vc: jax.Array, *, head_major: bool = False):
    """latent [T, H, L] (``head_major``: [H, T, L]) bf16, w_vc [H, L, V] bf16 ->
    (q [T, H * V] fp8, scale [H // VC_GROUP_HEADS, T, 1] f32)."""
    heads, lat, v = w_vc.shape
    tokens = latent.shape[1 if head_major else 0]
    hg = VC_GROUP_HEADS
    tb = min(_VC_TOKEN_BLOCK, tokens)
    if head_major and tokens % (2 * tb) == 0:
        # No in-kernel transpose: twice the block fits VMEM (68.1 vs 71.5 us at 2,048).
        tb *= 2
    if head_major:
        latent_spec = pl.BlockSpec((hg, tb, lat), lambda t, g: (g, t, 0))
    else:
        latent_spec = pl.BlockSpec((tb, hg, lat), lambda t, g: (t, g, 0))
    return pl.pallas_call(
        functools.partial(_vc_quant_kernel, hg=hg, v=v, head_major=head_major),
        grid=(tokens // tb, heads // hg),
        in_specs=[
            latent_spec,
            pl.BlockSpec((hg, lat, v), lambda t, g: (g, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hg * v), lambda t, g: (t, g)),
            pl.BlockSpec((None, tb, 1), lambda t, g: (g, t, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads * v), _FP8),
            jax.ShapeDtypeStruct((heads // hg, tokens, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=_VMEM_LIMIT,
        ),
        name=f"mla_vc_quant_t{tb}_h{hg}" + ("_hm" if head_major else ""),
    )(latent, w_vc)
