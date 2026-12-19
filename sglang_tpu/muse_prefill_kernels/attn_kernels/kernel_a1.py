"""Kernel A1 (`pallas_ag_qkvg_qk_rope_kvwrite`) and Bare-Dot Rate Probes for Muse Spark on TPU v7x.

Implements:
  0. `pallas_bare_dot`: Pallas MXU bare-dot rate probe ([M, 8192] @ [8192, N]) across
     bf16×bf16, bf16×fp8, and fp8×fp8 at K-strips {512, 1024, 2048, 8192} and N-subtiles {128, 256, 512, N}.
  1. `pallas_write_kv_pages`: In-place Pallas DMA page writer (`input_output_aliases`) into
     `SEQ_ALONG_LANE` KV cache `(num_pages, H_kv_local * 2, 16, 4, 256)` with zero XLA RMW copies.
  2. `pallas_qkvg_qk_rope_kv`: Core fused Pallas kernel on TPU v7x:
     - Weight-resident `wqkvg_fp8` ([8192, 2304] at TP8 / [8192, 1152] at TP16) via constant BlockSpec
     - Supports `act_dtype="bf16"` (BF16×FP8) and `act_dtype="fp8"` (native FP8×FP8 with row scale)
     - Supports column-strip sub-tiling (`sub_n in {128, 256, None}`) so only `[tm, sub_n]` f32
       accumulators (32 VREGs at tm=256, sub_n=128) are live in registers at once (zero VMEM spills!)
     - Static Python-unrolled K-strips (`bk in {512, 1024, 2048, 8192}`)
     - In-VMEM 128-lane dual-head FP32 RMSNorm (zero <128-lane reshapes) with optional folded Q scale
       (`5.4730064863875 * (64**-0.5) * k_scale * log2(e)`)
     - In-VMEM 128-lane `pltpu.roll` interleaved RoPE (and half-split RoPE comparison)
     - In-VMEM FP8 KV quantization + Pallas DMA page write into `SEQ_ALONG_LANE` KV cache.
  3. Multi-device TP8 / TP16 collective wrappers:
     - `a1_unfused_replicated_bf16`: Unfused XLA baseline
     - `a1_v1_bf16_ag_pallas`: SP input_layernorm -> BF16 All-Gather -> `pallas_qkvg_qk_rope_kv(bf16)`
     - `a1_v2_fp8_ag_pallas`: Algebraic-cancel SP input_layernorm + FP8 row quant -> FP8 All-Gather
       (2x smaller ICI payload) -> `pallas_qkvg_qk_rope_kv(fp8)`
     - `a1_v3_2half_overlap`: 2-Half (`T // 2` x 2) overlapped All-Gather + Pallas Kernel A1 (with
       zero-copy 4D `(TP, 2, half_tok, cols)` output buffer to preserve exact `[0..T-1]` token order!)
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .reference import (
    FP8_MAX,
    HEAD_DIM,
    LOG2E,
    QUERY_SCALE,
    SM_SCALE,
    input_layernorm_ref,
)


def pallas_axis_index_1d(tp_axis: str = "model") -> jax.Array:
    """Returns ``int32[1]`` holding ``lax.axis_index(tp_axis)`` inside a Pallas custom call.

    Avoids emitting outer ``stablehlo.partition_id``, which TorchTPU GSPMD rejects with
    ``NotImplementedError: partitionId instruction is not supported for SPMD partitioning``.
    """

    def _axis_idx_kernel(out_ref):
        out_ref[...] = jnp.broadcast_to(
            lax.axis_index(tp_axis).astype(jnp.int32), (8, 128)
        )

    tile = pl.pallas_call(
        _axis_idx_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=(),
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"pallas_axis_index_{tp_axis}",
    )()
    return tile[0, 0:1]


# -----------------------------------------------------------------------------
# 0. Bare-Dot Rate Probe (Wave 0/1 MXU Ceiling Calibration)
# -----------------------------------------------------------------------------
def _subtiled_dot_f32(
    x_ref,
    w_ref,
    k_dim: int,
    n0: int,
    tn: int,
    bk: int,
) -> jax.Array:
    """Computes `x_ref[:, :k_dim] @ w_ref[:k_dim, n0:n0+tn]` with static K-strip unrolling."""
    if bk == k_dim and n0 == 0 and tn == w_ref.shape[1] and x_ref.shape[1] == k_dim:
        return jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    acc = jnp.dot(
        x_ref[:, 0:bk],
        w_ref[0:bk, n0 : n0 + tn],
        preferred_element_type=jnp.float32,
    )
    for k0 in range(bk, k_dim, bk):
        acc = acc + jnp.dot(
            x_ref[:, k0 : k0 + bk],
            w_ref[k0 : k0 + bk, n0 : n0 + tn],
            preferred_element_type=jnp.float32,
        )
    return acc


def pallas_bare_dot(
    x: jax.Array,
    w: jax.Array,
    tm: int = 256,
    bk: int = 2048,
    sub_n: int | None = None,
    vmem_limit_mb: int = 60,
) -> jax.Array:
    """Measures bare Pallas MXU throughput for [M, 8192] @ [8192, N] with resident weight."""
    m_dim, k_dim = x.shape
    _, n_dim = w.shape
    tn_step = sub_n or n_dim

    def _dot_kernel(x_ref, w_ref, out_ref):
        if tn_step == n_dim:
            acc = _subtiled_dot_f32(x_ref, w_ref, k_dim, 0, n_dim, bk)
            out_ref[...] = acc.astype(jnp.bfloat16)
        else:
            for n0 in range(0, n_dim, tn_step):
                tn = min(tn_step, n_dim - n0)
                acc = _subtiled_dot_f32(x_ref, w_ref, k_dim, n0, tn, bk)
                out_ref[:, n0 : n0 + tn] = acc.astype(jnp.bfloat16)

    return pl.pallas_call(
        _dot_kernel,
        grid=(m_dim // tm,),
        in_specs=[
            pl.BlockSpec((tm, k_dim), lambda i: (i, 0)),
            pl.BlockSpec((k_dim, n_dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, n_dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((m_dim, n_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(x, w)


# -----------------------------------------------------------------------------
# 1. Zero-RMW Pallas DMA Page Writer for `SEQ_ALONG_LANE` KV Cache
# -----------------------------------------------------------------------------
def pallas_write_kv_pages(
    page_indices: jax.Array,
    pages_sal: jax.Array,
    kv_cache: jax.Array,
) -> jax.Array:
    """In-place Pallas DMA page writer (`kv_cache[page_indices[i]] = pages_sal[i]`).

    Avoids XLA scatter RMW copies on `SEQ_ALONG_LANE` `(num_pages, H_kv_local*2, 16, 4, 256)`.
    """
    num_pages_write = pages_sal.shape[0]
    block = (None, *kv_cache.shape[1:])
    zeros = (0,) * (kv_cache.ndim - 1)

    def _write_page_kernel(ids_ref, pages_ref, kv_in_ref, kv_out_ref):
        del ids_ref, kv_in_ref
        kv_out_ref[...] = pages_ref[...]

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_pages_write,),
        in_specs=[
            pl.BlockSpec(block, lambda i, ids: (i, *zeros)),
            pl.BlockSpec(block, lambda i, ids: (ids[i], *zeros)),
        ],
        out_specs=pl.BlockSpec(block, lambda i, ids: (ids[i], *zeros)),
    )
    return pl.pallas_call(
        _write_page_kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        input_output_aliases={2: 0},
    )(page_indices[:num_pages_write], pages_sal, kv_cache)


def pack_kv_packed_to_seq_along_lane(
    kv_fp8_packed: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_kv_local: int,
    page_size: int = 256,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Splits kv_fp8_packed [T, 2 * kv_size], packs to SEQ_ALONG_LANE pages, and DMAs via Pallas."""
    t_len = kv_fp8_packed.shape[0]
    kv_size = h_kv_local * HEAD_DIM
    num_pages_used = t_len // page_size

    k_fp8 = kv_fp8_packed[:, :kv_size]
    v_fp8 = kv_fp8_packed[:, kv_size : 2 * kv_size]

    k_pages = k_fp8.reshape(num_pages_used, page_size, h_kv_local, 16, 4)
    v_pages = v_fp8.reshape(num_pages_used, page_size, h_kv_local, 16, 4)
    kv_interleaved = jnp.stack([k_pages, v_pages], axis=3).reshape(
        num_pages_used, page_size, h_kv_local * 2, 16, 4
    )
    pages_sal = jnp.transpose(kv_interleaved, (0, 2, 3, 4, 1))
    kv_cache_out = pallas_write_kv_pages(page_indices, pages_sal, kv_cache)
    return k_fp8, v_fp8, kv_cache_out


# -----------------------------------------------------------------------------
# 2. Algebraic-Cancel Input RMSNorm + FP8 Row Quantization
# -----------------------------------------------------------------------------
def sp_input_layernorm_bf16(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """Token-sharded input_layernorm returning bf16[T // TP, 8192]."""
    return input_layernorm_ref(stream_shard, norm_weight, eps=eps)


def sp_input_layernorm_algebraic_fp8(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Algebraic-cancel fused input_layernorm + dynamic per-row FP8 quantization.

    Since `y = x * inv_rms * gain` with scalar `inv_rms > 0` per row:
      `y / (amax(|y|) / 448) == (x * gain) / (amax(|x * gain|) / 448)`
    and the effective row dequant scale is `x_scale = (amax(|x * gain|) / 448) * inv_rms`.

    Returns:
      x_fp8_shard: float8_e4m3fn[T // TP, 8192]
      x_scale_128_shard: float32[T // TP, 128] (row scale broadcast across 128 lanes)
    """
    xf = stream_shard.astype(jnp.float32)
    gain = norm_weight.astype(jnp.float32) + 1.0
    xg = xf * gain[None, :]
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    inv_rms = lax.rsqrt(var + eps)
    amax_xg = jnp.maximum(jnp.max(jnp.abs(xg), axis=-1, keepdims=True), 1e-12)
    sc_xg = amax_xg * (1.0 / FP8_MAX)
    x_fp8 = jnp.clip(xg / sc_xg, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    eff_row_scale = sc_xg * inv_rms
    x_scale_128 = jnp.broadcast_to(eff_row_scale, (stream_shard.shape[0], 128))
    return x_fp8, x_scale_128


# -----------------------------------------------------------------------------
# 3. Core Fused Pallas Kernel A1 (`pallas_qkvg_qk_rope_kv`)
# -----------------------------------------------------------------------------
def _dual_head_rmsnorm_128(
    pair_f32: jax.Array,
    is_lo: jax.Array,
    mask_lo: jax.Array | None,
    mask_hi: jax.Array | None,
    scale_factor: float,
    eps: float = 1e-5,
    *,
    fast_6roll: bool = False,
    vpu_1rsqrt: bool = False,
) -> jax.Array:
    """Per-head FP32 RMSNorm on a [tm, 128] slice holding two 64-dim heads without <128 reshape."""
    sq = pair_f32 * pair_f32
    if fast_6roll:
        # 6-step intra-half prefix butterfly: lane 63 holds exact sum(sq[:, 0:64]) and
        # lane 127 holds exact sum(sq[:, 64:128]), halving cross-lane sums and rsqrt ops.
        s = sq
        for sh in (32, 16, 8, 4, 2, 1):
            s = s + pltpu.roll(s, shift=sh, axis=1)
        inv_both = lax.rsqrt(s * (1.0 / 64.0) + eps)
        tm = pair_f32.shape[0]
        inv_rms = jnp.where(
            is_lo,
            jnp.broadcast_to(inv_both[:, 63:64], (tm, 128)),
            jnp.broadcast_to(inv_both[:, 127:128], (tm, 128)),
        )
        return (
            (pair_f32 * (inv_rms * scale_factor))
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
    if vpu_1rsqrt:
        mean_lo = (
            jnp.sum(jnp.where(is_lo, sq, 0.0), axis=1, keepdims=True) * (1.0 / 64.0)
        )
        mean_hi = (
            jnp.sum(jnp.where(is_lo, 0.0, sq), axis=1, keepdims=True) * (1.0 / 64.0)
        )
        inv_rms = lax.rsqrt(jnp.where(is_lo, mean_lo, mean_hi) + eps)
    else:
        mean_lo = jnp.sum(sq * mask_lo, axis=1, keepdims=True) * (1.0 / 64.0)
        mean_hi = jnp.sum(sq * mask_hi, axis=1, keepdims=True) * (1.0 / 64.0)
        inv_rms = jnp.where(is_lo, lax.rsqrt(mean_lo + eps), lax.rsqrt(mean_hi + eps))
    return (
        (pair_f32 * (inv_rms * scale_factor)).astype(jnp.bfloat16).astype(jnp.float32)
    )


def _rope_128_vreg(
    x_f32: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    lane: jax.Array,
    rope_mode: str = "interleaved_roll",
    even_mask: jax.Array | None = None,
) -> jax.Array:
    """Applies RoPE in VREGs on [tm, 128] (two 64-dim heads) using pltpu.roll."""
    if rope_mode == "interleaved_roll":
        even = even_mask if even_mask is not None else ((lane & 1) == 0)
        partner = jnp.where(
            even,
            pltpu.roll(x_f32, shift=127, axis=1),
            pltpu.roll(x_f32, shift=1, axis=1),
        )
        return (x_f32 * cos_128 + partner * sin_signed_128).astype(jnp.bfloat16)
    elif rope_mode == "half_split":
        first_half = (lane & 32) == 0
        partner = jnp.where(
            first_half,
            pltpu.roll(x_f32, shift=96, axis=1),
            pltpu.roll(x_f32, shift=32, axis=1),
        )
        return (x_f32 * cos_128 + partner * sin_signed_128).astype(jnp.bfloat16)
    else:
        raise ValueError(f"Unsupported rope_mode={rope_mode}")


def _rpa_q_word(q_rot: jax.Array, is_lo: jax.Array, mask: jax.Array) -> jax.Array:
    """[tm, 128] bf16 pair (heads 2s, 2s+1) -> u32 words of RPA v3's packed q rows.

    RPA's bf16 q ``[1, T, Hq/2, 2, 128]`` (tile (2,128)(2,1)) holds expanded heads 2s and
    2s+1 in the low and high halves of one 32-bit word per lane. KV-packed heads keep
    their 64 lanes in their kv head's half (mask) and are zero elsewhere, bit for bit
    as attention_pallas_rpa_base._pack_qkv_heads' one-hot multiply (q_h * 0 keeps its sign).
    """
    pair = q_rot.astype(jnp.float32)
    rolled = pltpu.roll(pair, shift=64, axis=1)
    even = jnp.where(is_lo, pair, rolled)  # head 2s in both halves
    odd = jnp.where(is_lo, rolled, pair)
    lo = pltpu.bitcast(even * mask, jnp.uint32)
    hi = pltpu.bitcast(odd * mask, jnp.uint32)
    return lax.shift_right_logical(lo, jnp.uint32(16)) | (hi & jnp.uint32(0xFFFF0000))


def _f8_code_u32(x_f8: jax.Array) -> jax.Array:
    """e4m3fn values -> their 8-bit codes as u32, with 32-bit ops only (finite inputs)."""
    x = x_f8.astype(jnp.float32)
    bits = pltpu.bitcast(x, jnp.uint32)
    mag = bits & jnp.uint32(0x7FFFFFFF)
    sign = lax.shift_right_logical(bits, jnp.uint32(31)) << 7
    # Normal: f32 exponent rebias 127 -> 7 and the top 3 mantissa bits.
    normal = lax.shift_right_logical(mag, jnp.uint32(20)) - jnp.uint32(120 << 3)
    # Subnormal (|x| < 2**-6): the code is |x| / 2**-9.
    sub = (jnp.abs(x) * 512.0).astype(jnp.int32).astype(jnp.uint32)
    return sign | jnp.where(mag >= jnp.uint32(0x3C800000), normal, sub)


def _rpa_q_word_u32(q_rot: jax.Array, is_lo: jax.Array, k_mask: jax.Array) -> jax.Array:
    """Bit-exact u32-mask variant of `_rpa_q_word` avoiding two float32 multiplies."""
    p_u = pltpu.bitcast(q_rot.astype(jnp.float32), jnp.uint32)
    r_u = pltpu.roll(p_u, shift=64, axis=1)
    even_u = jnp.where(is_lo, p_u, r_u)
    odd_u = jnp.where(is_lo, r_u, p_u)
    return (
        lax.shift_right_logical(even_u, jnp.uint32(16))
        | (odd_u & jnp.uint32(0xFFFF0000))
    ) & k_mask


def _f8_code_u32_fast(x_f8: jax.Array) -> jax.Array:
    """Bit-exact `_f8_code_u32` variant using bitcast magnitude instead of `jnp.abs`."""
    x = x_f8.astype(jnp.float32)
    bits = pltpu.bitcast(x, jnp.uint32)
    mag = bits & jnp.uint32(0x7FFFFFFF)
    sign = lax.shift_right_logical(bits, jnp.uint32(31)) << 7
    normal = lax.shift_right_logical(mag, jnp.uint32(20)) - jnp.uint32(120 << 3)
    sub = (pltpu.bitcast(mag, jnp.float32) * 512.0).astype(jnp.int32).astype(jnp.uint32)
    return sign | jnp.where(mag >= jnp.uint32(0x3C800000), normal, sub)


def pallas_qkvg_qk_rope_kv(
    x_full: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    x_scale_128: jax.Array | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 2048,
    sub_n: int | None = None,
    vmem_limit_mb: int = 60,
    kernel_name: str | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused Pallas kernel for wqkvg GEMM + Q/K RMSNorm + Interleaved RoPE + FP8 KV quant.

    When `sub_n` is set (e.g. `128` or `256`), dots and epilogues execute strip-by-strip
    so only `[tm, sub_n]` f32 accumulators (`32 VREGs` at `tm=256, sub_n=128`) are live at once.
    """
    t_len, k_dim = x_full.shape
    _, n_dim = wqkvg_fp8.shape
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM
    num_q_slices = q_size // 128
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale
    use_fp8_act = x_full.dtype == jnp.float8_e4m3fn
    eff_tm = tm
    eff_bk = bk
    if (
        use_fp8_act
        and tm == 256
        and vmem_limit_mb == 60
        and k_dim <= 8192
        and h_kv_local in (1, 2)
    ):
        if t_len % 512 == 0 and (h_kv_local == 1 or t_len >= 6144 or t_len == 3072):
            eff_tm = 512
        elif h_kv_local == 1 and t_len == 3840:
            eff_tm = 384
        elif h_kv_local == 2 and t_len in (11520, 19200, 26880, 34560):
            eff_tm = 384
    if (
        use_fp8_act
        and bk == 2048
        and tm == 256
        and vmem_limit_mb == 60
        and k_dim == 8192
        and h_kv_local in (1, 2)
        and t_len >= 6144
        and t_len % 512 == 0
    ):
        eff_bk = 4096
    if vmem_limit_mb == 60 and k_dim <= 8192 and h_kv_local in (1, 2) and tm == 256:
        if use_fp8_act:
            if eff_bk == 4096:
                eff_vmem_mb = 32 if h_kv_local == 1 else 44
            else:
                eff_vmem_mb = (28 if eff_tm in (384, 512) else 24) if h_kv_local == 1 else (40 if eff_tm == 512 else (36 if eff_tm == 384 else 32))
        else:
            eff_vmem_mb = 24 if h_kv_local == 1 else 36
    else:
        eff_vmem_mb = vmem_limit_mb

    def _run_body(
        x_ref,
        x_sc_ref,
        w_ref,
        w_sc_ref,
        cos_ref,
        sin_ref,
        q_out_ref,
        gate_out_ref,
        kv_out_ref,
    ):
        row_sc = x_sc_ref[:, :1] if x_sc_ref is not None else None
        lane = lax.broadcasted_iota(jnp.int32, (eff_tm, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0
        cos_tile = cos_ref[...]
        sin_tile = sin_ref[...]

        if sub_n is not None and sub_n in (128, 256):
            # Strip-fused mode: keep live f32 accumulator <= 32-64 VREGs!
            # 1. Q strips (0 .. q_size)
            for c0 in range(0, q_size, sub_n):
                acc_strip = _subtiled_dot_f32(x_ref, w_ref, k_dim, c0, sub_n, bk)
                sc_strip = w_sc_ref[:, c0 : c0 + sub_n]
                acc_strip = (
                    acc_strip * (row_sc * sc_strip)
                    if row_sc is not None
                    else acc_strip * sc_strip
                )
                for s_off in range(0, sub_n, 128):
                    q_pair = acc_strip[:, s_off : s_off + 128]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair, is_lo, None, None, q_eff_scale, eps=1e-5, vpu_1rsqrt=True
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
                    )
                    q_out_ref[:, c0 + s_off : c0 + s_off + 128] = q_rot

            # 2. Gate strips (q_size .. 2 * q_size)
            for c0 in range(0, q_size, sub_n):
                w_c0 = q_size + c0
                acc_strip = _subtiled_dot_f32(x_ref, w_ref, k_dim, w_c0, sub_n, bk)
                sc_strip = w_sc_ref[:, w_c0 : w_c0 + sub_n]
                acc_strip = (
                    acc_strip * (row_sc * sc_strip)
                    if row_sc is not None
                    else acc_strip * sc_strip
                )
                gate_out_ref[:, c0 : c0 + sub_n] = acc_strip.astype(jnp.bfloat16)

            # 3. K and V strips (2 * q_size .. 2 * q_size + 2 * kv_size)
            kv_base = 2 * q_size
            if h_kv_local == 2:
                k_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base, 128, bk)
                sc_k = w_sc_ref[:, kv_base : kv_base + 128]
                k_pair = (
                    k_pair * (row_sc * sc_k) if row_sc is not None else k_pair * sc_k
                )
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, None, None, 1.0, eps=1e-5, vpu_1rsqrt=True
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                kv_out_ref[:, 0:128] = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

                v_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base + 128, 128, bk)
                sc_v = w_sc_ref[:, kv_base + 128 : kv_base + 256]
                v_pair = (
                    v_pair * (row_sc * sc_v) if row_sc is not None else v_pair * sc_v
                ).astype(jnp.bfloat16)
                kv_out_ref[:, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                kv_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base, 128, bk)
                sc_kv = w_sc_ref[:, kv_base : kv_base + 128]
                kv_pair = (
                    kv_pair * (row_sc * sc_kv)
                    if row_sc is not None
                    else kv_pair * sc_kv
                )
                sq_lo = (
                    jnp.sum(jnp.where(is_lo, kv_pair * kv_pair, 0.0), axis=1, keepdims=True)
                    * (1.0 / 64.0)
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[:, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
        else:
            # Full-N dot mode
            acc = _subtiled_dot_f32(x_ref, w_ref, k_dim, 0, n_dim, eff_bk)
            acc = (
                acc * (row_sc * w_sc_ref[...])
                if row_sc is not None
                else acc * w_sc_ref[...]
            )
            gate_out_ref[...] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)

            for s in range(num_q_slices):
                c0 = s * 128
                c1 = c0 + 128
                q_pair = acc[:, c0:c1]
                q_norm = _dual_head_rmsnorm_128(
                    q_pair, is_lo, None, None, q_eff_scale, eps=1e-5, vpu_1rsqrt=True
                )
                q_rot = _rope_128_vreg(
                    q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                q_out_ref[:, c0:c1] = q_rot

            if h_kv_local == 2:
                k_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                v_pair = acc[:, 2 * q_size + 128 : 2 * q_size + 256].astype(
                    jnp.bfloat16
                )
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, None, None, 1.0, eps=1e-5, vpu_1rsqrt=True
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                kv_out_ref[:, 0:128] = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                kv_out_ref[:, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                kv_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                sq_lo = (
                    jnp.sum(jnp.where(is_lo, kv_pair * kv_pair, 0.0), axis=1, keepdims=True)
                    * (1.0 / 64.0)
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[:, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

    if use_fp8_act:
        assert x_scale_128 is not None
        return pl.pallas_call(
            _run_body,
            name=kernel_name,
            grid=(t_len // eff_tm,),
            in_specs=[
                pl.BlockSpec((eff_tm, k_dim), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, 128), lambda i: (i, 0)),
                pl.BlockSpec((k_dim, n_dim), lambda i: (0, 0)),
                pl.BlockSpec((1, n_dim), lambda i: (0, 0)),
                pl.BlockSpec((eff_tm, 128), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, 128), lambda i: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((eff_tm, q_size), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, q_size), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, 2 * kv_size), lambda i: (i, 0)),
            ],
            out_shape=[
                jax.ShapeDtypeStruct((t_len, q_size), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_len, q_size), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_len, 2 * kv_size), jnp.float8_e4m3fn),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=eff_vmem_mb * (1 << 20),
            ),
        )(x_full, x_scale_128, wqkvg_fp8, wqkvg_scale_2d, cos_128, sin_signed_128)
    else:

        def _run_bf16(
            x_ref,
            w_ref,
            w_sc_ref,
            cos_ref,
            sin_ref,
            q_out_ref,
            gate_out_ref,
            kv_out_ref,
        ):
            _run_body(
                x_ref,
                None,
                w_ref,
                w_sc_ref,
                cos_ref,
                sin_ref,
                q_out_ref,
                gate_out_ref,
                kv_out_ref,
            )

        return pl.pallas_call(
            _run_bf16,
            name=kernel_name,
            grid=(t_len // eff_tm,),
            in_specs=[
                pl.BlockSpec((eff_tm, k_dim), lambda i: (i, 0)),
                pl.BlockSpec((k_dim, n_dim), lambda i: (0, 0)),
                pl.BlockSpec((1, n_dim), lambda i: (0, 0)),
                pl.BlockSpec((eff_tm, 128), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, 128), lambda i: (i, 0)),
            ],
            out_specs=[
                pl.BlockSpec((eff_tm, q_size), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, q_size), lambda i: (i, 0)),
                pl.BlockSpec((eff_tm, 2 * kv_size), lambda i: (i, 0)),
            ],
            out_shape=[
                jax.ShapeDtypeStruct((t_len, q_size), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_len, q_size), jnp.bfloat16),
                jax.ShapeDtypeStruct((t_len, 2 * kv_size), jnp.float8_e4m3fn),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=eff_vmem_mb * (1 << 20),
            ),
        )(x_full, wqkvg_fp8, wqkvg_scale_2d, cos_128, sin_signed_128)


# -----------------------------------------------------------------------------
# 4. End-to-End Single-Rank & Multi-Rank TP Wrappers for Kernel A1
# -----------------------------------------------------------------------------
def a1_v1_bf16_ag_pallas(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str | None = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 2048,
    sub_n: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v1: Token-sharded input_layernorm -> BF16 All-Gather -> Pallas BF16×FP8 A1."""
    x_shard_bf16 = sp_input_layernorm_bf16(stream_shard, norm_weight)
    if tp_axis is not None:
        x_full = lax.all_gather(x_shard_bf16, axis_name=tp_axis, axis=0, tiled=True)
    else:
        x_full = x_shard_bf16

    q_out, gate_out, kv_fp8_packed = pallas_qkvg_qk_rope_kv(
        x_full,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_128,
        sin_signed_128,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=sub_n,
    )
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_fp8_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def a1_v2_fp8_ag_pallas(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str | None = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 2048,
    sub_n: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v2: Algebraic-cancel FP8 quant on [T//TP, 8192] -> FP8 All-Gather -> Pallas FP8×FP8 A1."""
    x_fp8_shard, x_sc_shard = sp_input_layernorm_algebraic_fp8(
        stream_shard, norm_weight
    )
    if tp_axis is not None:
        x_fp8_full = lax.all_gather(x_fp8_shard, axis_name=tp_axis, axis=0, tiled=True)
        x_sc_full = lax.all_gather(x_sc_shard, axis_name=tp_axis, axis=0, tiled=True)
    else:
        x_fp8_full = x_fp8_shard
        x_sc_full = x_sc_shard

    q_out, gate_out, kv_fp8_packed = pallas_qkvg_qk_rope_kv(
        x_fp8_full,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_128,
        sin_signed_128,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        x_scale_128=x_sc_full,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=sub_n,
    )
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_fp8_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def a1_v3_2half_overlap(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    use_fp8_act: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 2048,
    sub_n: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v3/v4: 2-Half Overlapped All-Gather + Pallas Kernel A1."""
    t_shard = stream_shard.shape[0]
    h_sub = t_shard // 2
    t_total = cos_128.shape[0]
    t_half = t_total // 2
    tp_deg = t_total // t_shard

    cos_r = cos_128.reshape(tp_deg, 2, h_sub, 128)
    sin_r = sin_signed_128.reshape(tp_deg, 2, h_sub, 128)
    cos0 = cos_r[:, 0, :, :].reshape(t_half, 128)
    sin0 = sin_r[:, 0, :, :].reshape(t_half, 128)
    cos1 = cos_r[:, 1, :, :].reshape(t_half, 128)
    sin1 = sin_r[:, 1, :, :].reshape(t_half, 128)

    if not use_fp8_act:
        x_shard = sp_input_layernorm_bf16(stream_shard, norm_weight)
        ag0 = lax.all_gather(x_shard[:h_sub], axis_name=tp_axis, axis=0, tiled=True)
        x_h1_b, ag0 = lax.optimization_barrier((x_shard[h_sub:], ag0))
        ag1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=True)
        q0, g0, kv0 = pallas_qkvg_qk_rope_kv(
            ag0,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos0,
            sin0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
        ag1, q0, g0, kv0 = lax.optimization_barrier((ag1, q0, g0, kv0))
        q1, g1, kv1 = pallas_qkvg_qk_rope_kv(
            ag1,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos1,
            sin1,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
    else:
        x_fp8_s, x_sc_s = sp_input_layernorm_algebraic_fp8(stream_shard, norm_weight)
        ag_x0 = lax.all_gather(x_fp8_s[:h_sub], axis_name=tp_axis, axis=0, tiled=True)
        ag_s0 = lax.all_gather(x_sc_s[:h_sub], axis_name=tp_axis, axis=0, tiled=True)
        x_h1_b, s_h1_b, ag_x0, ag_s0 = lax.optimization_barrier(
            (x_fp8_s[h_sub:], x_sc_s[h_sub:], ag_x0, ag_s0)
        )
        ag_x1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=True)
        ag_s1 = lax.all_gather(s_h1_b, axis_name=tp_axis, axis=0, tiled=True)
        q0, g0, kv0 = pallas_qkvg_qk_rope_kv(
            ag_x0,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos0,
            sin0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            x_scale_128=ag_s0,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
        ag_x1, ag_s1, q0, g0, kv0 = lax.optimization_barrier(
            (ag_x1, ag_s1, q0, g0, kv0)
        )
        q1, g1, kv1 = pallas_qkvg_qk_rope_kv(
            ag_x1,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos1,
            sin1,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            x_scale_128=ag_s1,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )

    q_out = jnp.stack(
        [q0.reshape(tp_deg, h_sub, -1), q1.reshape(tp_deg, h_sub, -1)], axis=1
    ).reshape(t_total, -1)
    gate_out = jnp.stack(
        [g0.reshape(tp_deg, h_sub, -1), g1.reshape(tp_deg, h_sub, -1)], axis=1
    ).reshape(t_total, -1)
    kv_packed = jnp.stack(
        [kv0.reshape(tp_deg, h_sub, -1), kv1.reshape(tp_deg, h_sub, -1)], axis=1
    ).reshape(t_total, -1)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def pallas_qkvg_qk_rope_kv_into_half(
    x_half_3d: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_4d: jax.Array,
    sin_4d: jax.Array,
    q_4d: jax.Array,
    gate_4d: jax.Array,
    kv_4d: jax.Array,
    half_idx: int,
    h_q_local: int,
    h_kv_local: int,
    x_scale_3d: jax.Array | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 8192,
    sub_n: int | None = None,
    vmem_limit_mb: int = 60,
    rpa_layout: bool = False,
    row_block_off: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Writes Half `half_idx` (0 or 1) directly into aliased 4D `(TP, 2, h_sub, cols)` outputs.

    Eliminates the post-A1 `jnp.stack` copy: `q_4d.reshape(T, q_size)` is already in exact
    contiguous `[0 .. T-1]` token order!

    `rpa_layout`: q_4d is bf16 `(TP, 2, h_sub, Hq/2, 2, 128)` and kv_4d fp8 `(TP, 2, h_sub, 4, 128)`,
    RPA v3's packed-KV-head q and merged kv rows (SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT).

    `row_block_off` (bf16 x): the part's first row in the outputs and cos / sin, in `tm` blocks
    past `half_idx` (uneven parts write into one `(TP, 1, T / TP, cols)` buffer).
    """
    tp_deg, h_sub, x_cols = x_half_3d.shape
    k_dim, n_dim = wqkvg_fp8.shape
    has_packed_hilo = x_cols == k_dim + 128
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM
    num_q_slices = q_size // 128
    tm_eff = min(tm, h_sub)
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    def _body_4d(
        x_ref,
        x_sc_ref,
        w_ref,
        w_sc_ref,
        cos_ref,
        sin_ref,
        q_in_ref,
        gate_in_ref,
        kv_in_ref,
        q_out_ref,
        gate_out_ref,
        kv_out_ref,
    ):
        del q_in_ref, gate_in_ref, kv_in_ref
        if x_sc_ref is not None:
            row_sc = x_sc_ref[:, :1]
        elif has_packed_hilo:
            row_sc = x_ref[:, k_dim : k_dim + 64].astype(jnp.float32)[:, :1] * (
                1.0 / 8192.0
            ) + x_ref[:, k_dim + 64 : k_dim + 128].astype(jnp.float32)[:, :1] * (
                1.0 / 524288.0
            )
        else:
            row_sc = None
        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        mask_lo = is_lo.astype(jnp.float32)
        mask_hi = 1.0 - mask_lo
        cos_tile = cos_ref[...]
        sin_tile = sin_ref[...]

        if sub_n is not None:
            for c0 in range(0, q_size, sub_n):
                acc_strip = _subtiled_dot_f32(x_ref, w_ref, k_dim, c0, sub_n, bk)
                sc_strip = w_sc_ref[:, c0 : c0 + sub_n]
                acc_strip = (
                    acc_strip * (row_sc * sc_strip)
                    if row_sc is not None
                    else acc_strip * sc_strip
                )
                for s_off in range(0, sub_n, 128):
                    q_pair = acc_strip[:, s_off : s_off + 128]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair, is_lo, mask_lo, mask_hi, q_eff_scale, eps=1e-5
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                    )
                    q_out_ref[:, c0 + s_off : c0 + s_off + 128] = q_rot

            for c0 in range(0, q_size, sub_n):
                w_c0 = q_size + c0
                acc_strip = _subtiled_dot_f32(x_ref, w_ref, k_dim, w_c0, sub_n, bk)
                sc_strip = w_sc_ref[:, w_c0 : w_c0 + sub_n]
                acc_strip = (
                    acc_strip * (row_sc * sc_strip)
                    if row_sc is not None
                    else acc_strip * sc_strip
                )
                gate_out_ref[:, c0 : c0 + sub_n] = acc_strip.astype(jnp.bfloat16)

            kv_base = 2 * q_size
            if h_kv_local == 2:
                k_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base, 128, bk)
                sc_k = w_sc_ref[:, kv_base : kv_base + 128]
                k_pair = (
                    k_pair * (row_sc * sc_k) if row_sc is not None else k_pair * sc_k
                )
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, mask_lo, mask_hi, 1.0, eps=1e-5
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                kv_out_ref[:, 0:128] = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

                v_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base + 128, 128, bk)
                sc_v = w_sc_ref[:, kv_base + 128 : kv_base + 256]
                v_pair = (
                    v_pair * (row_sc * sc_v) if row_sc is not None else v_pair * sc_v
                ).astype(jnp.bfloat16)
                kv_out_ref[:, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                kv_pair = _subtiled_dot_f32(x_ref, w_ref, k_dim, kv_base, 128, bk)
                sc_kv = w_sc_ref[:, kv_base : kv_base + 128]
                kv_pair = (
                    kv_pair * (row_sc * sc_kv)
                    if row_sc is not None
                    else kv_pair * sc_kv
                )
                sq_lo = jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True) * (
                    1.0 / 64.0
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[:, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
        else:
            acc = _subtiled_dot_f32(x_ref, w_ref, k_dim, 0, n_dim, bk)
            acc = (
                acc * (row_sc * w_sc_ref[...])
                if row_sc is not None
                else acc * w_sc_ref[...]
            )
            gate_out_ref[...] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
            if rpa_layout:
                q_words = (
                    q_out_ref.bitcast(jnp.uint32)
                    .at[0, 0]
                    .reshape(tm_eff * num_q_slices, 128)
                )

            for s in range(num_q_slices):
                c0 = s * 128
                c1 = c0 + 128
                q_pair = acc[:, c0:c1]
                q_norm = _dual_head_rmsnorm_128(
                    q_pair, is_lo, mask_lo, mask_hi, q_eff_scale, eps=1e-5
                )
                q_rot = _rope_128_vreg(
                    q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                if rpa_layout:
                    kv_head0 = s < num_q_slices // 2
                    q_words[pl.ds(s, tm_eff, stride=num_q_slices)] = _rpa_q_word(
                        q_rot, is_lo, mask_lo if kv_head0 else mask_hi
                    )
                else:
                    q_out_ref[:, c0:c1] = q_rot

            if h_kv_local == 2:
                k_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                v_pair = acc[:, 2 * q_size + 128 : 2 * q_size + 256].astype(
                    jnp.bfloat16
                )
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, mask_lo, mask_hi, 1.0, eps=1e-5
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                k8 = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                v8 = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                if rpa_layout:
                    # One u32 per lane holds kv rows (k, v, 0, 0) of the (4,128)(4,1) fp8 tile.
                    kv_out_ref.bitcast(jnp.uint32).at[0, 0].reshape(tm_eff, 128)[
                        ...
                    ] = _f8_code_u32(k8) | (_f8_code_u32(v8) << 8)
                else:
                    kv_out_ref[:, 0:128] = k8
                    kv_out_ref[:, 128:256] = v8
            else:
                kv_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                sq_lo = jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True) * (
                    1.0 / 64.0
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[:, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

    if x_scale_3d is not None:
        assert not rpa_layout and row_block_off == 0
        return pl.pallas_call(
            _body_4d,
            grid=(tp_deg, h_sub // tm_eff),
            in_specs=[
                pl.BlockSpec((None, tm_eff, k_dim), lambda r, m: (r, m, 0)),
                pl.BlockSpec((None, tm_eff, 128), lambda r, m: (r, m, 0)),
                pl.BlockSpec((k_dim, n_dim), lambda r, m: (0, 0)),
                pl.BlockSpec((1, n_dim), lambda r, m: (0, 0)),
                pl.BlockSpec(
                    (None, None, tm_eff, 128), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, 128), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, q_size), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, q_size), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, 2 * kv_size),
                    lambda r, m: (r, half_idx, m, 0),
                ),
            ],
            out_specs=[
                pl.BlockSpec(
                    (None, None, tm_eff, q_size), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, q_size), lambda r, m: (r, half_idx, m, 0)
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, 2 * kv_size),
                    lambda r, m: (r, half_idx, m, 0),
                ),
            ],
            out_shape=[
                jax.ShapeDtypeStruct(q_4d.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(gate_4d.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(kv_4d.shape, jnp.float8_e4m3fn),
            ],
            input_output_aliases={6: 0, 7: 1, 8: 2},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit_mb * (1 << 20),
            ),
        )(
            x_half_3d,
            x_scale_3d,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
        )
    else:

        def _body_4d_bf16(
            x_ref,
            w_ref,
            w_sc_ref,
            cos_ref,
            sin_ref,
            q_in_ref,
            gate_in_ref,
            kv_in_ref,
            q_out_ref,
            gate_out_ref,
            kv_out_ref,
        ):
            _body_4d(
                x_ref,
                None,
                w_ref,
                w_sc_ref,
                cos_ref,
                sin_ref,
                q_in_ref,
                gate_in_ref,
                kv_in_ref,
                q_out_ref,
                gate_out_ref,
                kv_out_ref,
            )

        def _row_block(m):
            # Unshifted when 0, so the default index maps trace unchanged.
            return m + row_block_off if row_block_off else m

        if rpa_layout:
            assert sub_n is None and h_kv_local == 2 and h_q_local % 4 == 0
            # Unsqueezed blocks: Mosaic's memref bitcast rejects squeezed leading dims.
            q_spec = pl.BlockSpec(
                (1, 1, tm_eff, *q_4d.shape[3:]),
                lambda r, m: (r, half_idx, _row_block(m), 0, 0, 0),
            )
            kv_spec = pl.BlockSpec(
                (1, 1, tm_eff, *kv_4d.shape[3:]),
                lambda r, m: (r, half_idx, _row_block(m), 0, 0),
            )
        else:
            q_spec = pl.BlockSpec(
                (None, None, tm_eff, q_size),
                lambda r, m: (r, half_idx, _row_block(m), 0),
            )
            kv_spec = pl.BlockSpec(
                (None, None, tm_eff, 2 * kv_size),
                lambda r, m: (r, half_idx, _row_block(m), 0),
            )

        return pl.pallas_call(
            _body_4d_bf16,
            grid=(tp_deg, h_sub // tm_eff),
            in_specs=[
                pl.BlockSpec((None, tm_eff, x_cols), lambda r, m: (r, m, 0)),
                pl.BlockSpec((k_dim, n_dim), lambda r, m: (0, 0)),
                pl.BlockSpec((1, n_dim), lambda r, m: (0, 0)),
                pl.BlockSpec(
                    (None, None, tm_eff, 128),
                    lambda r, m: (r, half_idx, _row_block(m), 0),
                ),
                pl.BlockSpec(
                    (None, None, tm_eff, 128),
                    lambda r, m: (r, half_idx, _row_block(m), 0),
                ),
                q_spec,
                pl.BlockSpec(
                    (None, None, tm_eff, q_size),
                    lambda r, m: (r, half_idx, _row_block(m), 0),
                ),
                kv_spec,
            ],
            out_specs=[
                q_spec,
                pl.BlockSpec(
                    (None, None, tm_eff, q_size),
                    lambda r, m: (r, half_idx, _row_block(m), 0),
                ),
                kv_spec,
            ],
            out_shape=[
                jax.ShapeDtypeStruct(q_4d.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(gate_4d.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(kv_4d.shape, jnp.float8_e4m3fn),
            ],
            input_output_aliases={5: 0, 6: 1, 7: 2},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit_mb * (1 << 20),
            ),
        )(
            x_half_3d,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
        )


def a1_v5_2half_zerocopy_4d(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    use_fp8_act: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 8192,
    sub_n: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v5: Zero-Copy 4D `(TP, 2, h_sub, cols)` 2-Half Overlapped AG + Pallas A1."""
    t_shard = stream_shard.shape[0]
    h_sub = t_shard // 2
    t_total = cos_128.shape[0]
    tp_deg = t_total // t_shard
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    cos_4d = cos_128.reshape(tp_deg, 2, h_sub, 128)
    sin_4d = sin_signed_128.reshape(tp_deg, 2, h_sub, 128)
    q_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    gate_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    kv_4d = jnp.empty((tp_deg, 2, h_sub, 2 * kv_size), dtype=jnp.float8_e4m3fn)

    if not use_fp8_act:
        x_shard = sp_input_layernorm_bf16(stream_shard, norm_weight)
        ag0 = lax.all_gather(x_shard[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
        x_h1_b, ag0 = lax.optimization_barrier((x_shard[h_sub:], ag0))
        ag1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=False)
        q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
            ag0,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
            half_idx=0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
        ag1, q_4d, gate_4d, kv_4d = lax.optimization_barrier(
            (ag1, q_4d, gate_4d, kv_4d)
        )
        q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
            ag1,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
            half_idx=1,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
    else:
        x_fp8_s, x_sc_s = sp_input_layernorm_algebraic_fp8(stream_shard, norm_weight)
        ag_x0 = lax.all_gather(x_fp8_s[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
        ag_s0 = lax.all_gather(x_sc_s[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
        x_h1_b, s_h1_b, ag_x0, ag_s0 = lax.optimization_barrier(
            (x_fp8_s[h_sub:], x_sc_s[h_sub:], ag_x0, ag_s0)
        )
        ag_x1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=False)
        ag_s1 = lax.all_gather(s_h1_b, axis_name=tp_axis, axis=0, tiled=False)
        q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
            ag_x0,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
            half_idx=0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            x_scale_3d=ag_s0,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )
        ag_x1, ag_s1, q_4d, gate_4d, kv_4d = lax.optimization_barrier(
            (ag_x1, ag_s1, q_4d, gate_4d, kv_4d)
        )
        q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
            ag_x1,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_4d,
            sin_4d,
            q_4d,
            gate_4d,
            kv_4d,
            half_idx=1,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            x_scale_3d=ag_s1,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=tm,
            bk=bk,
            sub_n=sub_n,
        )

    q_out = q_4d.reshape(t_total, q_size)
    gate_out = gate_4d.reshape(t_total, q_size)
    kv_packed = kv_4d.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


# -----------------------------------------------------------------------------
# 5. Wave 5: Static-Scale Single-AG 2-Half A1 (`a1_v6`) and Sequence-Parallel
#    Hybrid `FP8 Q/G + BF16 K/V` Local `wqkvg` + Pallas Async All-to-All (`a1_v7_sp`)
# -----------------------------------------------------------------------------
STATIC_A1_ACT_MULT = 32.0
STATIC_A1_ACT_SCALE = 1.0 / STATIC_A1_ACT_MULT


def sp_input_layernorm_static_fp8(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """One-pass static-scale FP8 input_layernorm (`fp8_e4m3fn[T // TP, 8192]`, zero scale tensor!)."""
    xf = stream_shard.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    inv_rms = lax.rsqrt(var + eps)
    gain = (norm_weight.astype(jnp.float32) + 1.0) * STATIC_A1_ACT_MULT
    y_scaled = xf * inv_rms * gain[None, :]
    return jnp.clip(y_scaled, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)


def sp_input_layernorm_packed_hilo_fp8(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """Algebraic-cancel FP8 input_layernorm with `Hi+Lo` E4M3 row scale packed into columns `[8192:8320]`."""
    xf = stream_shard.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    inv_rms = lax.rsqrt(var + eps)
    gain = norm_weight.astype(jnp.float32) + 1.0
    scaled_unnorm = xf * gain[None, :]
    amax = jnp.maximum(jnp.max(jnp.abs(scaled_unnorm), axis=-1, keepdims=True), 1e-12)
    inv_amax = FP8_MAX / amax
    x_fp8 = jnp.clip(scaled_unnorm * inv_amax, -FP8_MAX, FP8_MAX).astype(
        jnp.float8_e4m3fn
    )
    eff_row_scale = (inv_rms * amax) * (1.0 / FP8_MAX)
    s_scaled = jnp.minimum(eff_row_scale * 8192.0, FP8_MAX)
    s_hi = s_scaled.astype(jnp.float8_e4m3fn)
    s_rem = jnp.clip((s_scaled - s_hi.astype(jnp.float32)) * 64.0, -FP8_MAX, FP8_MAX)
    s_lo = s_rem.astype(jnp.float8_e4m3fn)
    t_shard = stream_shard.shape[0]
    return jnp.concatenate(
        [
            x_fp8,
            jnp.broadcast_to(s_hi, (t_shard, 64)),
            jnp.broadcast_to(s_lo, (t_shard, 64)),
        ],
        axis=1,
    )


def a1_v5b_2half_packed_hilo_fp8_single_ag(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 8192,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v5b (`@advisor-argon-high` §4.1): Packed `Hi+Lo` FP8 Scale (`[T//TP, 8320]`) + Single AG per Half.

    Eliminates `ag_s0` and `ag_s1` (`8-16 MiB` float32 scale All-Gathers) while preserving dynamic
    per-row algebraic-cancel FP8 scaling (`0.18%` scale precision, 10 bits of mantissa).
    """
    t_shard = stream_shard.shape[0]
    h_sub = t_shard // 2
    t_total = cos_128.shape[0]
    tp_deg = t_total // t_shard
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    cos_4d = cos_128.reshape(tp_deg, 2, h_sub, 128)
    sin_4d = sin_signed_128.reshape(tp_deg, 2, h_sub, 128)
    q_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    gate_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    kv_4d = jnp.empty((tp_deg, 2, h_sub, 2 * kv_size), dtype=jnp.float8_e4m3fn)

    x_packed = sp_input_layernorm_packed_hilo_fp8(stream_shard, norm_weight)
    ag_p0 = lax.all_gather(x_packed[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
    x_h1_b, ag_p0 = lax.optimization_barrier((x_packed[h_sub:], ag_p0))
    ag_p1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=False)

    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
        ag_p0,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=0,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        x_scale_3d=None,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=None,
    )
    ag_p1, q_4d, gate_4d, kv_4d = lax.optimization_barrier(
        (ag_p1, q_4d, gate_4d, kv_4d)
    )
    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
        ag_p1,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=1,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        x_scale_3d=None,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=None,
    )

    q_out = q_4d.reshape(t_total, q_size)
    gate_out = gate_4d.reshape(t_total, q_size)
    kv_packed = kv_4d.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def a1_v6_2half_static_fp8_single_ag(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    bk: int = 8192,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v6: Static-Scale FP8 input_layernorm + Single All-Gather per Half + Zero-Copy 4D Pallas A1.

    Eliminates `x_sc_s` and its `all_gather` (1 collective per half instead of 2) and folds
    `STATIC_A1_ACT_SCALE` (`1 / 32`) directly into `wqkvg_scale_2d`!
    """
    t_shard = stream_shard.shape[0]
    h_sub = t_shard // 2
    t_total = cos_128.shape[0]
    tp_deg = t_total // t_shard
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    cos_4d = cos_128.reshape(tp_deg, 2, h_sub, 128)
    sin_4d = sin_signed_128.reshape(tp_deg, 2, h_sub, 128)
    q_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    gate_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    kv_4d = jnp.empty((tp_deg, 2, h_sub, 2 * kv_size), dtype=jnp.float8_e4m3fn)

    x_fp8_s = sp_input_layernorm_static_fp8(stream_shard, norm_weight)
    w_sc_folded = wqkvg_scale_2d * STATIC_A1_ACT_SCALE

    ag0 = lax.all_gather(x_fp8_s[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
    x_h1_b, ag0 = lax.optimization_barrier((x_fp8_s[h_sub:], ag0))
    ag1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=False)

    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
        ag0,
        wqkvg_fp8,
        w_sc_folded,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=0,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        x_scale_3d=None,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=None,
    )
    ag1, q_4d, gate_4d, kv_4d = lax.optimization_barrier((ag1, q_4d, gate_4d, kv_4d))
    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half(
        ag1,
        wqkvg_fp8,
        w_sc_folded,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=1,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        x_scale_3d=None,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
        bk=bk,
        sub_n=None,
    )

    q_out = q_4d.reshape(t_total, q_size)
    gate_out = gate_4d.reshape(t_total, q_size)
    kv_packed = kv_4d.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def pallas_sp_qg_rope_fp8(
    x_fp8_shard: jax.Array,
    x_sc_shard: jax.Array,
    w_qg_3d: jax.Array,
    w_qg_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    h_q_local: int,
    k_scale: float = 1.0,
    fold_q_scale: bool = False,
    keep_gate_local: bool = True,
    rope_mode: str = "interleaved_roll",
    tm: int = 512,
    vmem_limit_mb: int = 64,
) -> tuple[jax.Array, jax.Array]:
    """Sequence-Parallel `Q + Gate` Pallas kernel on token owner (`[T_shard, 8192] @ [tp_deg, 8192, 2*q_size]`).

    Runs at full FP8×FP8 MXU rate, fuses dual-head `Q` RMSNorm and Interleaved RoPE on `T_shard`
    tokens, and outputs `q_3d_local: bf16[tp_deg, T_shard, q_size]` (ready for zero-transpose A2A!)
    and `gate_3d_local: bf16[T_shard, tp_deg, q_size]` (when `keep_gate_local=True`, ready for zero-copy
    `.reshape(T_shard, tp_deg * q_size)`!).
    """
    t_shard, k_dim = x_fp8_shard.shape
    tp_deg, _, two_q_size = w_qg_3d.shape
    q_size = two_q_size // 2
    num_q_slices = q_size // 128
    tm_eff = min(tm, t_shard)
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )

    def _sp_qg_kernel(
        x_ref, x_sc_ref, w_ref, w_sc_ref, cos_ref, sin_ref, q_out_ref, g_out_ref
    ):
        row_sc = x_sc_ref[:, :1]
        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        mask_lo = is_lo.astype(jnp.float32)
        mask_hi = 1.0 - mask_lo
        cos_tile = cos_ref[...]
        sin_tile = sin_ref[...]

        acc = jnp.dot(
            x_ref[...],
            w_ref[0, :, :],
            preferred_element_type=jnp.float32,
        ) * (row_sc * w_sc_ref[0, :, :])
        if keep_gate_local:
            g_out_ref[:, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
        else:
            g_out_ref[0, :, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)

        for s in range(num_q_slices):
            c0 = s * 128
            c1 = c0 + 128
            q_pair = acc[:, c0:c1]
            q_norm = _dual_head_rmsnorm_128(
                q_pair, is_lo, mask_lo, mask_hi, q_eff_scale, eps=1e-5
            )
            q_rot = _rope_128_vreg(
                q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
            )
            q_out_ref[0, :, c0:c1] = q_rot

    g_out_spec = (
        pl.BlockSpec((tm_eff, q_size), lambda r, i: (i, r))
        if keep_gate_local
        else pl.BlockSpec((1, tm_eff, q_size), lambda r, i: (r, i, 0))
    )
    g_out_shape = (
        jax.ShapeDtypeStruct((t_shard, tp_deg * q_size), jnp.bfloat16)
        if keep_gate_local
        else jax.ShapeDtypeStruct((tp_deg, t_shard, q_size), jnp.bfloat16)
    )
    return pl.pallas_call(
        _sp_qg_kernel,
        grid=(tp_deg, t_shard // tm_eff),
        in_specs=[
            pl.BlockSpec((tm_eff, k_dim), lambda r, i: (i, 0)),
            pl.BlockSpec((tm_eff, 128), lambda r, i: (i, 0)),
            pl.BlockSpec((1, k_dim, two_q_size), lambda r, i: (r, 0, 0)),
            pl.BlockSpec((1, 1, two_q_size), lambda r, i: (r, 0, 0)),
            pl.BlockSpec((tm_eff, 128), lambda r, i: (i, 0)),
            pl.BlockSpec((tm_eff, 128), lambda r, i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, tm_eff, q_size), lambda r, i: (r, i, 0)),
            g_out_spec,
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp_deg, t_shard, q_size), jnp.bfloat16),
            g_out_shape,
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "parallel"),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(x_fp8_shard, x_sc_shard, w_qg_3d, w_qg_sc_3d, cos_shard, sin_shard)


def pallas_sp_kv_rope_bf16(
    x_bf16_shard: jax.Array,
    w_kv_3d: jax.Array,
    w_kv_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    h_kv_local: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 512,
    vmem_limit_mb: int = 64,
) -> jax.Array:
    """Sequence-Parallel `BF16×FP8` `K + V` Pallas kernel on token owner (`[T_shard, 8192] @ [tp_deg, 8192, 2*kv_size]`).

    Runs `BF16×FP8` on the `2,048` `K+V` columns (`11.1%` of `wqkvg`) while `Q_3d` All-to-All is in
    flight over ICI, restoring persisted FP8 KV cache cosine similarity from `0.99916` to `0.99993+`!
    """
    t_shard, k_dim = x_bf16_shard.shape
    tp_deg, _, two_kv_size = w_kv_3d.shape
    tm_eff = min(tm, t_shard)
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    def _sp_kv_kernel(x_ref, w_ref, w_sc_ref, cos_ref, sin_ref, kv_out_ref):
        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        mask_lo = is_lo.astype(jnp.float32)
        mask_hi = 1.0 - mask_lo
        cos_tile = cos_ref[...]
        sin_tile = sin_ref[...]

        for r in range(tp_deg):
            acc_kv = (
                jnp.dot(
                    x_ref[...],
                    w_ref[r, :, :],
                    preferred_element_type=jnp.float32,
                )
                * w_sc_ref[r, :, :]
            )
            if h_kv_local == 2:
                k_pair = acc_kv[:, 0:128]
                v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, mask_lo, mask_hi, 1.0, eps=1e-5
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                kv_out_ref[r, :, 0:128] = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                kv_out_ref[r, :, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                kv_pair = acc_kv[:, 0:128]
                sq_lo = jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True) * (
                    1.0 / 64.0
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[r, :, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

    return pl.pallas_call(
        _sp_kv_kernel,
        grid=(t_shard // tm_eff,),
        in_specs=[
            pl.BlockSpec((tm_eff, k_dim), lambda i: (i, 0)),
            pl.BlockSpec((tp_deg, k_dim, two_kv_size), lambda i: (0, 0, 0)),
            pl.BlockSpec((tp_deg, 1, two_kv_size), lambda i: (0, 0, 0)),
            pl.BlockSpec((tm_eff, 128), lambda i: (i, 0)),
            pl.BlockSpec((tm_eff, 128), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((tp_deg, tm_eff, two_kv_size), lambda i: (0, i, 0)),
        out_shape=jax.ShapeDtypeStruct(
            (tp_deg, t_shard, two_kv_size), jnp.float8_e4m3fn
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(x_bf16_shard, w_kv_3d, w_kv_sc_3d, cos_shard, sin_shard)


def a1_v7_sp_local_qkvg_hybrid_a2a(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    w_qg_3d: jax.Array,
    w_qg_sc_3d: jax.Array,
    w_kv_3d: jax.Array,
    w_kv_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    a2a_fn,
    tp_axis: str = "tp",
    keep_gate_local: bool = True,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    tm: int = 512,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v7 (`a1_sp`): Sequence-Parallel Hybrid `FP8 Q/Gate + BF16 K/V` + Overlapped All-to-All!

    1. Computes `x_bf16_shard` and `(x_fp8_shard, x_sc_shard)` locally on `T_shard` tokens.
    2. Runs `pallas_sp_qg_rope_fp8` (`FP8×FP8` on `16,384` `Q+Gate` cols).
    3. Starts `Q_3d` All-to-All (`14 MiB` remote at T=8K TP8) overlapped with `pallas_sp_kv_rope_bf16`
       (`BF16×FP8` on `2,048` `K+V` cols for `0.99993+` KV cache cosine!).
    4. Runs `KV_3d` All-to-All (`1.75 MiB` remote at T=8K TP8) + `pack_kv_packed_to_seq_along_lane`.
    """
    t_shard = stream_shard.shape[0]
    tp_deg = w_qg_3d.shape[0]
    t_total = t_shard * tp_deg
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    x_bf16_shard = sp_input_layernorm_bf16(stream_shard, norm_weight)
    x_fp8_shard, x_sc_shard = sp_input_layernorm_algebraic_fp8(
        stream_shard, norm_weight
    )

    q_3d_local, g_3d_local = pallas_sp_qg_rope_fp8(
        x_fp8_shard,
        x_sc_shard,
        w_qg_3d,
        w_qg_sc_3d,
        cos_shard,
        sin_shard,
        h_q_local=h_q_local,
        k_scale=k_scale,
        fold_q_scale=fold_q_scale,
        keep_gate_local=keep_gate_local,
        tm=min(tm, t_shard),
    )

    # Launch Q All-to-All overlapped with BF16×FP8 K/V GEMM+RoPE!
    q_3d_recv = a2a_fn(q_3d_local, tp_axis=tp_axis)
    x_bf16_b, q_3d_recv = lax.optimization_barrier((x_bf16_shard, q_3d_recv))
    kv_3d_local = pallas_sp_kv_rope_bf16(
        x_bf16_b,
        w_kv_3d,
        w_kv_sc_3d,
        cos_shard,
        sin_shard,
        h_kv_local=h_kv_local,
        k_scale=k_scale,
        v_scale=v_scale,
        tm=min(tm, t_shard),
    )
    kv_3d_recv = a2a_fn(kv_3d_local, tp_axis=tp_axis)

    q_out = q_3d_recv.reshape(t_total, q_size)
    if keep_gate_local:
        gate_out = g_3d_local.reshape(t_shard, tp_deg * q_size)
    else:
        gate_out = a2a_fn(g_3d_local, tp_axis=tp_axis).reshape(t_total, q_size)

    kv_packed = kv_3d_recv.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def pallas_sp_staged_q_a2a_then_gate_fp8(
    x_fp8_shard: jax.Array,
    x_sc_shard: jax.Array,
    w_q_then_g_xor_3d: jax.Array,
    w_q_then_g_xor_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    h_q_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    vmem_limit_mb: int = 64,
) -> tuple[jax.Array, jax.Array]:
    """Interleaved `(Q_d, G_d)` Staged Per-Destination `Q` Async All-to-All + `Gate` Pallas Kernel (#87/#90/#102/#103/#105).

    Uses 1D `grid=(2 * tp_deg,)` with interleaved weight slices `w_q_then_g_xor_3d` where:
      - Even `step = 2 * d`: `w_q_3d[me ^ d]` -> computes `Q` for `dst = me ^ d`, applies dual-head `Q`
        RMSNorm + Interleaved RoPE, writes `q_send_vmem[q_slot]`, and immediately starts
        `make_async_copy` (`d == 0`) or `make_async_remote_copy` (`d > 0`, `device_id=(me ^ d,)`).
      - Odd `step = 2 * d + 1`: `w_g_3d[d]` -> computes `Gate` slice `d` (`10 µs` at 8K / `20 µs` at 16K)
        locally into `g_out_hbm_ref[:, d*q_size:(d+1)*q_size]`, filling the ICI transfer window between
        consecutive `Q` sends so the MXU never idles waiting for a send slot (#105 Item 1)!
      - At `T=8K` (`t_shard <= 1024`), uses `num_q_slots = tp_deg` (`16 MiB` VMEM, zero ring-slot waits);
        at `T=16K` (`t_shard = 2048`), uses `num_q_slots = 4` (`16 MiB` VMEM, reused after `4 Q + 4 G = 8`
        MXU steps = `~160 µs`) (#105 Item 2)!
    """
    t_shard, k_dim = x_fp8_shard.shape
    two_tp_deg, _, q_size = w_q_then_g_xor_3d.shape
    tp_deg = two_tp_deg // 2
    num_q_slices = q_size // 128
    tm_eff = min(1024, t_shard)
    num_q_slots = tp_deg if t_shard <= 1024 else min(4, tp_deg)
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )

    def _staged_qg_a2a_kernel(
        x_ref,
        x_sc_ref,
        w_ref,
        w_sc_ref,
        cos_ref,
        sin_ref,
        q_recv_hbm_ref,
        g_out_hbm_ref,
        q_send_vmem,
        g_vmem,
        rsem_buf,
        local_sem_buf,
        ssems,
        g_sems,
    ):
        step = pl.program_id(0)
        me = lax.axis_index(tp_axis)
        rsem = rsem_buf.at[0]
        local_sem = local_sem_buf.at[0]
        is_q = lax.rem(step, 2) == 0
        d_idx = lax.div(step, 2)

        @pl.when(step == 0)
        def _():
            if tp_deg > 1:
                barrier = pltpu.get_barrier_semaphore()
                for d in range(1, tp_deg):
                    pl.semaphore_signal(barrier, device_id=(lax.rem(me + d, tp_deg),))
                pl.semaphore_wait(barrier, tp_deg - 1)

        @pl.when(is_q)
        def _():
            q_slot = lax.rem(d_idx, num_q_slots)
            if num_q_slots < tp_deg:
                # At d_idx == num_q_slots (slot 0's first reuse), wait on `local_sem` from d_idx == 0's local copy (#106 Item 1)!
                @pl.when(d_idx == num_q_slots)
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(0, 1)],
                        q_recv_hbm_ref.at[pl.ds(0, 1)],
                        local_sem,
                    ).wait()

                @pl.when(d_idx > num_q_slots)
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        ssems.at[q_slot],
                    ).wait()

            lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
            is_lo = lane < 64
            mask_lo = is_lo.astype(jnp.float32)
            mask_hi = 1.0 - mask_lo
            w_sc_vec = w_sc_ref[0, :, :]

            for m0 in range(0, t_shard, tm_eff):
                row_sc = x_sc_ref[m0 : m0 + tm_eff, :1]
                cos_tile = cos_ref[m0 : m0 + tm_eff, :]
                sin_tile = sin_ref[m0 : m0 + tm_eff, :]
                acc = jnp.dot(
                    x_ref[m0 : m0 + tm_eff, :],
                    w_ref[0, :, :],
                    preferred_element_type=jnp.float32,
                ) * (row_sc * w_sc_vec)
                for s in range(num_q_slices):
                    c0 = s * 128
                    c1 = c0 + 128
                    q_pair = acc[:, c0:c1]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair, is_lo, mask_lo, mask_hi, q_eff_scale, eps=1e-5
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                    )
                    q_send_vmem[q_slot, m0 : m0 + tm_eff, c0:c1] = q_rot

            @pl.when(d_idx == 0)
            def _():
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(0, 1)],
                    q_recv_hbm_ref.at[pl.ds(me, 1)],
                    local_sem,
                ).start()

            for d in range(1, tp_deg):

                @pl.when(d_idx == d)
                def _():
                    slot_d = d % num_q_slots
                    peer = lax.bitwise_xor(me, d)
                    pltpu.make_async_remote_copy(
                        src_ref=q_send_vmem.at[pl.ds(slot_d, 1)],
                        dst_ref=q_recv_hbm_ref.at[pl.ds(me, 1)],
                        send_sem=ssems.at[slot_d],
                        recv_sem=rsem,
                        device_id=(peer,),
                    ).start()

        @pl.when(~is_q)
        def _():
            g_rank = d_idx
            slot = lax.rem(g_rank, 2)

            @pl.when(g_rank >= 2)
            def _():
                pltpu.make_async_copy(
                    g_vmem.at[pl.ds(slot, 1), :, :].reshape(t_shard, q_size),
                    g_out_hbm_ref.at[pl.ds(0, t_shard), pl.ds(0, q_size)],
                    g_sems.at[slot],
                ).wait()

            w_sc_vec = w_sc_ref[0, :, :]
            for m0 in range(0, t_shard, tm_eff):
                row_sc = x_sc_ref[m0 : m0 + tm_eff, :1]
                acc = jnp.dot(
                    x_ref[m0 : m0 + tm_eff, :],
                    w_ref[0, :, :],
                    preferred_element_type=jnp.float32,
                ) * (row_sc * w_sc_vec)
                g_vmem[slot, m0 : m0 + tm_eff, :] = acc.astype(jnp.bfloat16)
            pltpu.make_async_copy(
                g_vmem.at[pl.ds(slot, 1), :, :].reshape(t_shard, q_size),
                g_out_hbm_ref.at[
                    pl.ds(0, t_shard),
                    pl.ds(g_rank * q_size, q_size),
                ],
                g_sems.at[slot],
            ).start()

        @pl.when(step == two_tp_deg - 1)
        def _():
            for s in range(2):
                pltpu.make_async_copy(
                    g_vmem.at[pl.ds(s, 1), :, :].reshape(t_shard, q_size),
                    g_out_hbm_ref.at[pl.ds(0, t_shard), pl.ds(0, q_size)],
                    g_sems.at[s],
                ).wait()
            if num_q_slots >= tp_deg:
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(0, 1)],
                    q_recv_hbm_ref.at[pl.ds(0, 1)],
                    local_sem,
                ).wait()
            tmpl_r = pltpu.make_async_copy(
                q_recv_hbm_ref.at[pl.ds(0, 1)],
                q_recv_hbm_ref.at[pl.ds(0, 1)],
                rsem,
            )
            for _ in range(tp_deg - 1):
                tmpl_r.wait()
            start_s = 1 if num_q_slots == tp_deg else 0
            for s in range(start_s, num_q_slots):
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(s, 1)],
                    q_send_vmem.at[pl.ds(s, 1)],
                    ssems.at[s],
                ).wait()

    return pl.pallas_call(
        _staged_qg_a2a_kernel,
        grid=(two_tp_deg,),
        in_specs=[
            pl.BlockSpec((t_shard, k_dim), lambda step: (0, 0)),
            pl.BlockSpec((t_shard, 128), lambda step: (0, 0)),
            pl.BlockSpec((1, k_dim, q_size), lambda step: (step, 0, 0)),
            pl.BlockSpec((1, 1, q_size), lambda step: (step, 0, 0)),
            pl.BlockSpec((t_shard, 128), lambda step: (0, 0)),
            pl.BlockSpec((t_shard, 128), lambda step: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp_deg, t_shard, q_size), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_shard, tp_deg * q_size), jnp.bfloat16),
        ],
        scratch_shapes=[
            pltpu.VMEM((num_q_slots, t_shard, q_size), jnp.bfloat16),
            pltpu.VMEM((2, t_shard, q_size), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=7 if tp_deg > 1 else None,
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(
        x_fp8_shard,
        x_sc_shard,
        w_q_then_g_xor_3d,
        w_q_then_g_xor_sc_3d,
        cos_shard,
        sin_shard,
    )


def a1_v8_sp_staged_qg_async_a2a(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    w_q_then_g_3d: jax.Array,
    w_q_then_g_sc_3d: jax.Array,
    w_kv_3d: jax.Array,
    w_kv_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    a2a_fn,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    tm: int = 512,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v8 (`a1_sp` Staged): Per-Destination `Q` Async All-to-All Overlapped with `Gate` + Hybrid `BF16 K/V`."""
    t_shard = stream_shard.shape[0]
    tp_deg = w_kv_3d.shape[0]
    t_total = t_shard * tp_deg
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    x_bf16_shard = sp_input_layernorm_bf16(stream_shard, norm_weight)
    x_fp8_shard, x_sc_shard = sp_input_layernorm_algebraic_fp8(
        stream_shard, norm_weight
    )

    q_3d_recv, gate_out = pallas_sp_staged_q_a2a_then_gate_fp8(
        x_fp8_shard,
        x_sc_shard,
        w_q_then_g_3d,
        w_q_then_g_sc_3d,
        cos_shard,
        sin_shard,
        h_q_local=h_q_local,
        tp_axis=tp_axis,
        k_scale=k_scale,
        fold_q_scale=fold_q_scale,
    )
    kv_3d_local = pallas_sp_kv_rope_bf16(
        x_bf16_shard,
        w_kv_3d,
        w_kv_sc_3d,
        cos_shard,
        sin_shard,
        h_kv_local=h_kv_local,
        k_scale=k_scale,
        v_scale=v_scale,
        tm=min(tm, t_shard),
    )
    kv_3d_recv = a2a_fn(kv_3d_local, tp_axis=tp_axis)

    q_out = q_3d_recv.reshape(t_total, q_size)
    kv_packed = kv_3d_recv.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


# -----------------------------------------------------------------------------
# 6. Wave 7: 1-Way HBM Write 2-Half A1 (`a1_v6_1way`, #112 B.2) and Single-Kernel
#    Fused `Q + Gate + Hi/Lo KV` Staged Async All-to-All (`a1_v9_sp`, #112 B.3)
# -----------------------------------------------------------------------------
def pallas_qkvg_qk_rope_kv_into_half_1way(
    x_half_3d: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_4d: jax.Array,
    sin_4d: jax.Array,
    q_4d: jax.Array,
    gate_4d: jax.Array,
    kv_4d: jax.Array,
    half_idx: int,
    h_q_local: int,
    h_kv_local: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 64,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """1-Way HBM Write Pallas A1 into half `half_idx` of `q_4d`, `gate_4d`, `kv_4d` (#112 B.2).

    Eliminates the wasted 34 MiB (8K) / 68 MiB (16K) HBM->VMEM read of uninitialized
    `q_4d, gate_4d, kv_4d` by keeping `q_4d, gate_4d, kv_4d` in `pltpu.HBM` (`input_output_aliases`)
    and writing from double-buffered VMEM scratch via 1-way `pltpu.make_async_copy`.
    """
    tp_deg, h_sub, x_cols = x_half_3d.shape
    k_dim, n_dim = wqkvg_fp8.shape
    has_packed_f8_sc = x_cols == k_dim + 128
    if not has_packed_f8_sc and x_cols != k_dim:
        raise ValueError(
            f"Expected x_half_3d cols in ({k_dim}, {k_dim + 128}), got {x_cols}"
        )
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM
    num_q_slices = q_size // 128
    tm_eff = min(tm, h_sub)
    num_m = h_sub // tm_eff
    total_steps = tp_deg * num_m
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    def _body_1way(
        x_ref,
        w_ref,
        w_sc_ref,
        cos_ref,
        sin_ref,
        q_in_hbm_ref,
        gate_in_hbm_ref,
        kv_in_hbm_ref,
        q_out_hbm_ref,
        gate_out_hbm_ref,
        kv_out_hbm_ref,
        q_vmem,
        g_vmem,
        kv_vmem,
        q_sems,
        g_sems,
        kv_sems,
    ):
        del q_in_hbm_ref, gate_in_hbm_ref, kv_in_hbm_ref
        step = pl.program_id(0)
        r = lax.div(step, num_m)
        m = lax.rem(step, num_m)
        slot = lax.rem(step, 2)

        @pl.when(step >= 2)
        def _():
            pltpu.make_async_copy(
                q_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                q_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                q_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                g_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                gate_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                g_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                kv_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(
                    1, 1, tm_eff, 2 * kv_size
                ),
                kv_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                kv_sems.at[slot],
            ).wait()

        from sglang_tpu.envs import envs as _tpu_envs

        sub_n_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_SUB_N", None)
        eff_sub_n = int(sub_n_env.get() or 0) if sub_n_env is not None else 0
        if eff_sub_n not in (128, 256, 512) or q_size % eff_sub_n != 0:
            eff_sub_n = 0
        fn_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
        use_fast_norm = bool(fn_env is not None and fn_env.get())

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        mask_lo = is_lo.astype(jnp.float32)
        mask_hi = 1.0 - mask_lo
        cos_tile = cos_ref[0, 0, :, :]
        sin_tile = sin_ref[0, 0, :, :]

        if eff_sub_n > 0:
            if has_packed_f8_sc:
                s_hi = x_ref[0, :, k_dim : k_dim + 1].astype(jnp.float32)
                s_lo = x_ref[0, :, k_dim + 64 : k_dim + 65].astype(jnp.float32)
                row_sc = (
                    s_hi + s_lo * jnp.float32(1.0 / 16.0)
                ) * jnp.float32(A1_DYN_FP8_SCALE_UNPACK)
                x_lhs = x_ref[0, :, :k_dim]
            else:
                row_sc = None
                x_lhs = x_ref[0, :, :]

            def _strip_dot_1w(w_c0: int, w_c1: int) -> jax.Array:
                raw = jnp.dot(
                    x_lhs,
                    w_ref[:, w_c0:w_c1],
                    preferred_element_type=jnp.float32,
                )
                w_s = w_sc_ref[:, w_c0:w_c1]
                return raw * (row_sc * w_s) if row_sc is not None else raw * w_s

            for c0 in range(0, q_size, eff_sub_n):
                c1 = c0 + eff_sub_n
                g_vmem[slot, 0, 0, :, c0:c1] = _strip_dot_1w(
                    q_size + c0, q_size + c1
                ).astype(jnp.bfloat16)
            pltpu.make_async_copy(
                g_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                gate_out_hbm_ref.at[
                    pl.ds(r, 1),
                    pl.ds(half_idx, 1),
                    pl.ds(m * tm_eff, tm_eff),
                    :,
                ],
                g_sems.at[slot],
            ).start()

            for c0 in range(0, q_size, eff_sub_n):
                c1 = c0 + eff_sub_n
                acc_q = _strip_dot_1w(c0, c1)
                for s_loc in range(eff_sub_n // 128):
                    q_pair = acc_q[:, s_loc * 128 : (s_loc + 1) * 128]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair,
                        is_lo,
                        mask_lo,
                        mask_hi,
                        q_eff_scale,
                        eps=1e-5,
                        fast_6roll=use_fast_norm,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                    )
                    gc0 = c0 + s_loc * 128
                    q_vmem[slot, 0, 0, :, gc0 : gc0 + 128] = q_rot
            pltpu.make_async_copy(
                q_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                q_out_hbm_ref.at[
                    pl.ds(r, 1),
                    pl.ds(half_idx, 1),
                    pl.ds(m * tm_eff, tm_eff),
                    :,
                ],
                q_sems.at[slot],
            ).start()

            acc_kv = _strip_dot_1w(2 * q_size, 2 * q_size + 2 * kv_size)
            k_pair_src = acc_kv[:, :128]
            v_pair_src = acc_kv[:, 128:256] if h_kv_local == 2 else None
        else:
            if has_packed_f8_sc:
                s_hi = x_ref[0, :, k_dim : k_dim + 1].astype(jnp.float32)
                s_lo = x_ref[0, :, k_dim + 64 : k_dim + 65].astype(jnp.float32)
                row_sc = (
                    s_hi + s_lo * jnp.float32(1.0 / 16.0)
                ) * jnp.float32(A1_DYN_FP8_SCALE_UNPACK)
                acc = jnp.dot(
                    x_ref[0, :, :k_dim],
                    w_ref[:, :],
                    preferred_element_type=jnp.float32,
                ) * (row_sc * w_sc_ref[:, :])
            else:
                acc = (
                    jnp.dot(
                        x_ref[0, :, :],
                        w_ref[:, :],
                        preferred_element_type=jnp.float32,
                    )
                    * w_sc_ref[:, :]
                )

            g_vmem[slot, 0, 0, :, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
            pltpu.make_async_copy(
                g_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                gate_out_hbm_ref.at[
                    pl.ds(r, 1),
                    pl.ds(half_idx, 1),
                    pl.ds(m * tm_eff, tm_eff),
                    :,
                ],
                g_sems.at[slot],
            ).start()

            for s in range(num_q_slices):
                c0 = s * 128
                c1 = c0 + 128
                q_pair = acc[:, c0:c1]
                q_norm = _dual_head_rmsnorm_128(
                    q_pair,
                    is_lo,
                    mask_lo,
                    mask_hi,
                    q_eff_scale,
                    eps=1e-5,
                    fast_6roll=use_fast_norm,
                )
                q_rot = _rope_128_vreg(
                    q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                q_vmem[slot, 0, 0, :, c0:c1] = q_rot
            pltpu.make_async_copy(
                q_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                q_out_hbm_ref.at[
                    pl.ds(r, 1),
                    pl.ds(half_idx, 1),
                    pl.ds(m * tm_eff, tm_eff),
                    :,
                ],
                q_sems.at[slot],
            ).start()
            k_pair_src = acc[:, 2 * q_size : 2 * q_size + 128]
            v_pair_src = (
                acc[:, 2 * q_size + 128 : 2 * q_size + 256]
                if h_kv_local == 2
                else None
            )

        if h_kv_local == 2:
            k_pair = k_pair_src
            v_pair = v_pair_src.astype(jnp.bfloat16)
            k_norm = _dual_head_rmsnorm_128(
                k_pair,
                is_lo,
                mask_lo,
                mask_hi,
                1.0,
                eps=1e-5,
                fast_6roll=use_fast_norm,
            )
            k_rot = _rope_128_vreg(
                k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
            )
            kv_vmem[slot, 0, 0, :, 0:128] = jnp.clip(
                k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
            kv_vmem[slot, 0, 0, :, 128:256] = jnp.clip(
                v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
        else:
            kv_pair = k_pair_src
            sq_lo = jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True) * (
                1.0 / 64.0
            )
            inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
            kv_norm = (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
            cos_kv = jnp.where(is_lo, cos_tile, 1.0)
            sin_kv = jnp.where(is_lo, sin_tile, 0.0)
            kv_rot = _rope_128_vreg(kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode)
            kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
            kv_vmem[slot, 0, 0, :, 0:128] = jnp.clip(
                kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
        pltpu.make_async_copy(
            kv_vmem.at[pl.ds(slot, 1), :, :, :, :].reshape(1, 1, tm_eff, 2 * kv_size),
            kv_out_hbm_ref.at[
                pl.ds(r, 1),
                pl.ds(half_idx, 1),
                pl.ds(m * tm_eff, tm_eff),
                :,
            ],
            kv_sems.at[slot],
        ).start()

        @pl.when(step == total_steps - 1)
        def _():
            for s in range(min(2, total_steps)):
                pltpu.make_async_copy(
                    q_vmem.at[pl.ds(s, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                    q_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                    q_sems.at[s],
                ).wait()
                pltpu.make_async_copy(
                    g_vmem.at[pl.ds(s, 1), :, :, :, :].reshape(1, 1, tm_eff, q_size),
                    gate_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                    g_sems.at[s],
                ).wait()
                pltpu.make_async_copy(
                    kv_vmem.at[pl.ds(s, 1), :, :, :, :].reshape(
                        1, 1, tm_eff, 2 * kv_size
                    ),
                    kv_out_hbm_ref.at[pl.ds(0, 1), pl.ds(0, 1), pl.ds(0, tm_eff), :],
                    kv_sems.at[s],
                ).wait()

    hbm_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    return pl.pallas_call(
        _body_1way,
        grid=(total_steps,),
        in_specs=[
            pl.BlockSpec(
                (1, tm_eff, x_cols),
                lambda step: (lax.div(step, num_m), lax.rem(step, num_m), 0),
            ),
            pl.BlockSpec((k_dim, n_dim), lambda step: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step: (0, 0)),
            pl.BlockSpec(
                (1, 1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    half_idx,
                    lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (1, 1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    half_idx,
                    lax.rem(step, num_m),
                    0,
                ),
            ),
            hbm_spec,
            hbm_spec,
            hbm_spec,
        ],
        out_specs=[hbm_spec, hbm_spec, hbm_spec],
        out_shape=[
            jax.ShapeDtypeStruct(q_4d.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(gate_4d.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(kv_4d.shape, jnp.float8_e4m3fn),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, 1, 1, tm_eff, q_size), jnp.bfloat16),
            pltpu.VMEM((2, 1, 1, tm_eff, q_size), jnp.bfloat16),
            pltpu.VMEM((2, 1, 1, tm_eff, 2 * kv_size), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        input_output_aliases={5: 0, 6: 1, 7: 2},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(
        x_half_3d,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
    )


A1_DYN_FP8_SCALE_PACK = 8.0
A1_DYN_FP8_SCALE_UNPACK = 1.0 / A1_DYN_FP8_SCALE_PACK


def _pallas_quant_a1_dyn_fp8_packed(
    x_bf16: jax.Array, *, tm: int, vmem_limit_mb: int = 32
) -> jax.Array:
    """Pallas fused 128-lane dynamic per-row FP8 quant -> ``fp8[rows, 8320]`` (0-ULP)."""
    rows, k_dim = x_bf16.shape

    def _q_kernel(x_ref, out_ref):
        xf = x_ref[...].astype(jnp.float32)
        row_amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
        row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / FP8_MAX))
        inv_sc = jnp.where(
            row_amax == 0.0, 0.0, jnp.float32(FP8_MAX) / jnp.maximum(row_amax, 1e-12)
        )
        x_f8 = jnp.clip(xf * inv_sc, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
        s_scaled = jnp.clip(row_sc * jnp.float32(A1_DYN_FP8_SCALE_PACK), 0.0, FP8_MAX)
        s_hi = s_scaled.astype(jnp.float8_e4m3fn)
        s_lo = jnp.clip(
            (s_scaled - s_hi.astype(jnp.float32)) * jnp.float32(16.0),
            -FP8_MAX,
            FP8_MAX,
        ).astype(jnp.float8_e4m3fn)
        lane = lax.broadcasted_iota(jnp.int32, (tm, 128), 1)
        s_pack = jnp.where(
            lane < 64,
            jnp.broadcast_to(s_hi, (tm, 128)),
            jnp.broadcast_to(s_lo, (tm, 128)),
        )
        out_ref[:, :k_dim] = x_f8
        out_ref[:, k_dim : k_dim + 128] = s_pack

    return pl.pallas_call(
        _q_kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm, k_dim), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((tm, k_dim + 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, k_dim + 128), jnp.float8_e4m3fn),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=vmem_limit_mb * (1 << 20)
        ),
        name=f"pallas_quant_a1_dyn_fp8_packed_r{rows}_tm{tm}",
    )(x_bf16)


def quant_a1_dyn_fp8_packed(x_bf16: jax.Array) -> jax.Array:
    """Dynamic per-row FP8 quant -> ``fp8_e4m3fn[rows, 8320]`` with hi+lo f8 scale in ``cols 8192:8320``."""
    if x_bf16.ndim == 2:
        rows, k_dim = x_bf16.shape
        if k_dim == 8192 and rows % 128 == 0:
            if rows == 768:
                return _pallas_quant_a1_dyn_fp8_packed(x_bf16, tm=128, vmem_limit_mb=16)
            if rows == 1024:
                return _pallas_quant_a1_dyn_fp8_packed(x_bf16, tm=256, vmem_limit_mb=16)
            if rows == 1280:
                return _pallas_quant_a1_dyn_fp8_packed(x_bf16, tm=128, vmem_limit_mb=12)
            if rows >= 3072 and rows % 512 == 0:
                return _pallas_quant_a1_dyn_fp8_packed(x_bf16, tm=512, vmem_limit_mb=36)
            if rows >= 2048:
                return _pallas_quant_a1_dyn_fp8_packed(
                    x_bf16, tm=256 if rows % 256 == 0 else 128
                )
    rows = x_bf16.shape[0]
    xf = x_bf16.astype(jnp.float32)
    row_amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
    row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / FP8_MAX))
    inv_sc = jnp.where(
        row_amax == 0.0, 0.0, jnp.float32(FP8_MAX) / jnp.maximum(row_amax, 1e-12)
    )
    x_f8 = jnp.clip(xf * inv_sc, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    s_scaled = jnp.clip(row_sc * jnp.float32(A1_DYN_FP8_SCALE_PACK), 0.0, FP8_MAX)
    s_hi = s_scaled.astype(jnp.float8_e4m3fn)
    s_lo = jnp.clip(
        (s_scaled - s_hi.astype(jnp.float32)) * jnp.float32(16.0),
        -FP8_MAX,
        FP8_MAX,
    ).astype(jnp.float8_e4m3fn)
    lane = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    s_pack = jnp.where(
        lane < 64,
        jnp.broadcast_to(s_hi, (rows, 128)),
        jnp.broadcast_to(s_lo, (rows, 128)),
    )
    return jnp.concatenate([x_f8, s_pack], axis=1)


def _scatter_a1_outs(
    outs: tuple[jax.Array, ...],
    vals: tuple[jax.Array, ...],
    row_off: int,
    h_sub: int,
    mode: str,
    tp_deg: int,
    tp_axis: str,
) -> tuple[jax.Array, ...]:
    """Updates pre-allocated `outs` chunk slice, preserving rank `me` when `mode == 'remote'`."""
    if mode == "remote":
        m_peer = (jnp.arange(tp_deg) != lax.axis_index(tp_axis))[:, None, None]
        return tuple(
            o.at[:, row_off : row_off + h_sub].set(
                jnp.where(
                    jnp.expand_dims(m_peer, axis=tuple(range(3, o.ndim))),
                    v,
                    o[:, row_off : row_off + h_sub],
                )
            )
            for o, v in zip(outs, vals)
        )
    return tuple(o.at[:, row_off : row_off + h_sub].set(v) for o, v in zip(outs, vals))


def pallas_a1_chunk_1way(
    x_chunk_3d: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_3d: jax.Array,
    sin_3d: jax.Array,
    outs: tuple[jax.Array, jax.Array, jax.Array] | None,
    *,
    t_shard: int,
    row_off: int,
    h_q_local: int,
    h_kv_local: int,
    rpa_layout: bool = False,
    mode: str = "all",
    tp_axis: str = "model",
    q_gate_only: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 64,
    next_ag_in: jax.Array | None = None,
    collective_id: int = 13,
    _allow_pad: bool = True,
) -> tuple[jax.Array, ...]:
    """1-Way Async-HBM-Write A1 Chunk Kernel supporting uneven chunks, `rpa_layout`, `local`/`remote` modes, and `q_gate_only`.

    - When `outs is None`, allocates fresh 3D+ `(tp_deg, t_shard, *cols)` outputs in `pltpu.HBM`
      (eliminating `jnp.empty` input copies `copy.{q,gate,kv}_in_ref`).
    - Writes each `(dst_r, row_off + m * tm_eff)` block via 1-way `pltpu.make_async_copy` from
      double-buffered VMEM scratch (eliminating the `34 MiB` HBM->VMEM garbage read).
    - `mode`:
        - `"all"`: processes all `tp_deg` ranks (`x_chunk_3d` has shape `[tp_deg, h_sub, k_dim]`).
        - `"local"`: processes only rank `me`'s local shard (`x_chunk_3d` has shape `[1, h_sub, k_dim]`).
        - `"remote"`: processes only the `tp_deg - 1` remote peers (`r != me`) of `x_chunk_3d`.
    """
    tp_deg = cos_3d.shape[0]
    _, h_sub, x_cols = x_chunk_3d.shape
    k_dim, n_dim = wqkvg_fp8.shape
    has_packed_f8_sc = x_cols == k_dim + 128
    if not has_packed_f8_sc and x_cols != k_dim:
        raise ValueError(
            f"Expected x_chunk_3d cols in ({k_dim}, {k_dim + 128}), got {x_cols}"
        )
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM
    num_q_slices = q_size // 128
    cos_is_chunk = cos_3d.shape[1] == h_sub

    from sglang_tpu.envs import envs as _a1_envs

    _sn_env = getattr(_a1_envs, "SGLANG_TPU_MUSE_KERNEL_A1_SUB_N", None)
    eff_sub_n = int(_sn_env.get() or 0) if _sn_env is not None else 0
    if eff_sub_n not in (128, 256, 512) or q_size % eff_sub_n != 0:
        eff_sub_n = 0
    _fn_env = getattr(_a1_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
    use_fast_norm = bool(_fn_env is not None and _fn_env.get())

    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    q_cols = (h_q_local // 2, 2, 128) if rpa_layout else (q_size,)
    kv_cols = (4, 128) if rpa_layout else (2 * kv_size,)

    ag_spec = None
    if next_ag_in is not None:
        if mode != "all":
            raise ValueError("next_ag_in requires mode='all'")
        if next_ag_in.ndim == 2:
            next_ag_in = next_ag_in[None]
        _, next_rows, next_cols = next_ag_in.shape
        from sglang_tpu.kernels.xor1_bridge_all_gather import (
            xor1_ag_min_row_align,
            xor1_ag_schedule_spec,
        )

        item_bytes = jax.dtypes.itemsize_bits(next_ag_in.dtype) // 8
        min_row_align = xor1_ag_min_row_align(item_bytes)
        if (
            tp_deg < 4
            or tp_deg % 2 != 0
            or next_rows % min_row_align != 0
            or next_cols % 128 != 0
        ):
            raise ValueError(
                f"Incompatible next_ag_in shape {next_ag_in.shape} for tp_deg={tp_deg}"
            )

        ag_spec = xor1_ag_schedule_spec(tp_deg, int(next_rows), item_bytes, xy_torus=True)

    # Native 2D out_specs + ("parallel", "parallel") fast path for full-chunk mode="all"
    # calls (outs is None, row_off == 0, h_sub == t_shard, no in-kernel AG or sub-N).
    # Promotes tm_eff up to 1024 within the VMEM budget while sub-tiling the inner loop
    # to sm <= 256 so Mosaic pipelines HBM DMAs and overlaps VPU norm/RoPE with MXU dots.
    use_native_outspec = (
        outs is None
        and mode == "all"
        and row_off == 0
        and h_sub == t_shard
        and ag_spec is None
        and eff_sub_n == 0
        and not has_packed_f8_sc
        and cos_3d.shape[1] == h_sub
        and sin_3d.shape[1] == h_sub
        and h_kv_local in (1, 2)
    )
    if use_native_outspec:
        x_elem_b = jax.dtypes.itemsize_bits(x_chunk_3d.dtype) // 8
        w_elem_b = jax.dtypes.itemsize_bits(wqkvg_fp8.dtype) // 8
        w_bytes = k_dim * n_dim * w_elem_b
        vmem_cap_bytes = int((vmem_limit_mb - 1.5) * (1 << 20))
        if h_kv_local in (1, 2) and x_elem_b == 1 and k_dim <= 8192 and not q_gate_only and tm >= 128 and (
            h_sub in (160, 224, 288, 352, 416, 448, 480, 576, 672, 704, 800, 832, 864, 960, 1056, 1120, 1152, 1248, 1408, 1440, 1568, 1600, 1664, 1760, 1920, 2016, 2080, 2240, 2304, 2400, 2464, 2592, 2720, 2880, 2912, 2976, 3040, 3136, 3168, 3200, 3360, 3456, 3680, 3744, 3808, 3872, 4000, 4256, 4320, 4480, 4576, 4640, 4704, 4800, 4896, 4928, 4960, 5152, 5280, 5408, 5472, 5600, 5760, 5824, 5920, 5984, 6048, 6240, 6336, 6496, 6560, 6624, 6688, 6720, 6880, 6912, 6944, 7072, 7200, 7392, 7488, 7520, 7616, 7744, 7776, 7840, 7904, 8064, 8096, 8160, 8288, 8352, 8480, 8512, 8640, 8736, 8800, 8928, 9120, 9152, 9184, 9440, 9504, 9568, 9600, 9632, 9760, 10080, 10208, 10304, 10400, 10528, 10656, 10720, 10816, 10912, 10976, 11040, 11232, 11360, 11424, 11616, 11680, 11808, 11872, 11968, 12000, 12064, 12320, 12384, 12640, 12768, 12896, 12960, 12992, 13024, 13216, 13280, 13376, 13536, 13600, 13664, 13728, 13888, 13920, 14112, 14144, 14240, 14400, 14432, 14560, 14688, 14880, 15008, 15136, 15200, 15264, 15392, 15456, 15488, 15520, 15808, 15840, 15904, 16160, 16192, 16224, 16352, 16416, 16480, 16544, 16576, 16704, 16800, 16992, 17056, 17120, 17248, 17280, 17440, 17568, 17696, 17760, 17888, 17952, 18080, 18144, 18240, 18304, 18368, 18400, 18592, 18656, 18720, 19040, 19136, 19264, 19296, 19360, 19488, 19552, 19680, 19872, 19936, 20000, 20064, 20160, 20320, 20384, 20416, 20448, 20640, 20768, 20832, 20960, 21024, 21056, 21120, 21216, 21280, 21472, 21600, 21632, 21728, 21824, 21920, 21952, 22048, 22080, 22176, 22240, 22400, 22560, 22624, 22752, 22880, 23072, 23200, 23328, 23520, 23584, 23712, 23744, 23840, 23904, 23936, 23968, 24128, 24160, 24288, 24416, 24480, 24544, 24640, 24800, 24864, 24960, 24992, 25056, 25120, 25312, 25376, 25440, 25632, 25696, 25760, 25792, 25920, 26048, 26080, 26208, 26400, 26432, 26656, 26720, 26752, 26784, 27040, 27104, 27328, 27360, 27552, 27680, 27808, 27840, 27872, 27936, 28000, 28288, 28320, 28448, 28512, 28640, 28704, 28800, 28864, 28896, 28960, 29088, 29216, 29280, 29344, 29536, 29600, 29664, 29792, 29920, 30016, 30240, 30272, 30368, 30560, 30624, 30688, 30784, 30816, 30880, 31136, 31200, 31328, 31392, 31520, 31584, 31616, 31808, 31840, 31968, 32032, 32160, 32384, 32480, 32544, 32704, 32736, 32800, 32864, 32928, 33088, 33120, 33376, 33440, 33696, 33760, 33824, 34080, 34112, 34144, 34272, 34400, 34496, 34528, 34720, 34848, 35040, 35168, 35360, 35392, 35424, 35552, 35616, 35680, 35776, 36000, 36064, 36192, 36256, 36320, 36512, 36576, 36640, 36960, 37024, 37152, 37184, 37280, 37312, 37408, 37600, 37664, 37728, 37856, 37920, 38240, 38272, 38304, 38368, 38560, 38688, 38752, 38880, 39072, 39104, 39200, 39456, 39520, 39648, 39776, 39840, 39872, 40032, 40096, 40160, 40352, 40480, 40544, 40608, 40768, 40800, 40832, 40992, 41120, 41184, 41440, 41536, 41760, 41888, 42016, 42080, 42336, 42400, 42592, 42720, 42784, 42848, 42912, 42944, 43040, 43232, 43296, 43360, 43456, 43488, 43648, 43680, 44000, 44064, 44096, 44128, 44320, 44512, 44576, 44640, 44704, 44960, 45024, 45216, 45248, 45280, 45344, 45408, 45472, 45600, 45792, 45920)
        ):
            tm_cands = (1152, 1120, 1056, 960, 864, 832, 800, 704, 672, 640, 576, 480, 448, 416, 352, 320, 288, 256, 224, 192, 160, 128, 64, 32)
        elif h_kv_local == 1 and x_elem_b == 1 and k_dim <= 8192 and not q_gate_only and tm >= 128 and h_sub in (544, 608, 736, 928, 992, 1088, 1632, 1824):
            tm_cands = (1088, 992, 928, 736, 608, 544, 256, 128, 64, 32)
        elif (
            h_kv_local == 1
            and x_elem_b == 1
            and k_dim <= 8192
            and not q_gate_only
            and tm >= 544
            and h_sub % 64 != 0
            and h_sub % 96 != 0
            and any(h_sub % d == 0 for d in (928, 736, 608, 544))
        ):
            tm_cands = (928, 736, 608, 544, 32)
        else:
            if (
                h_kv_local == 1
                and x_elem_b == 1
                and k_dim <= 8192
                and not q_gate_only
                and ((h_sub == 2048 and tm >= 256) or (h_sub >= 4096 and tm >= 1024))
                and h_sub % 2048 == 0
                and h_sub % 1536 != 0
            ):
                tm_cands = (2048, 1536, 1280, 1024, 896, 768, 640, 512, 384, 320, 256, 192, 128, 64, 32)
            elif h_kv_local in (1, 2) and x_elem_b == 1 and k_dim <= 8192 and not q_gate_only and tm >= 128:
                tm_cands = (1536, 1280, 1024, 896, 768, 640, 512, 384, 320, 256, 192, 128, 96, 64, 32)
            else:
                tm_cands = (
                    (1536, 1280, 1024, 896, 768, 640, 512, 384, 320, 256, 192, 128, 64, 32)
                    if tm >= 128
                    else tuple(t for t in (64, 32) if t <= tm)
                )
        tm_eff = None
        est_chosen = 0
        for t_cand in tm_cands:
            if h_sub % t_cand != 0:
                continue
            if t_cand <= 256:
                sm_cand = 96 if (h_kv_local == 2 and t_cand == 192 and (tp_deg != 8 or q_gate_only)) else t_cand
            elif h_kv_local == 1 and t_cand in (1024, 1280, 1536, 2048):
                sm_cand = 256
            elif h_kv_local in (1, 2) and t_cand in (576, 960, 1152):
                sm_cand = 192
            elif h_kv_local in (1, 2) and t_cand in (160, 480, 800, 1120):
                sm_cand = 160
            elif h_kv_local in (1, 2) and t_cand in (288, 864):
                sm_cand = 144
            elif h_kv_local in (1, 2) and t_cand in (352, 704, 1056):
                sm_cand = 176
            elif h_kv_local in (1, 2) and t_cand in (416, 832):
                sm_cand = 208
            elif h_kv_local in (1, 2) and t_cand in (448, 672):
                sm_cand = 224
            elif t_cand % 128 == 0:
                sm_cand = 128
            elif t_cand % 160 == 0:
                sm_cand = 160
            elif t_cand % 96 == 0:
                sm_cand = 96
            else:
                sm_cand = next(s for s in (128, 64, 32) if t_cand % s == 0)
            est_vmem = (
                w_bytes
                + 2 * t_cand * x_cols * x_elem_b
                + 2 * t_cand * (q_size * 2 if rpa_layout else q_size) * 2
                + 2 * t_cand * q_size * 2
                + (0 if q_gate_only else 2 * t_cand * (512 if rpa_layout else 2 * kv_size))
                + 4 * t_cand * 128 * 4
                + sm_cand * n_dim * 4
            )
            if est_vmem <= vmem_cap_bytes or t_cand == 32:
                tm_eff = t_cand
                sm = sm_cand
                est_chosen = est_vmem
                break
        if tm_eff is None:
            tm_eff = next(
                t for t in (256, 192, 128, 64, 32) if t <= tm and h_sub % t == 0
            )
            sm = 96 if (h_kv_local == 2 and tm_eff == 192) else tm_eff
            est_chosen = (
                w_bytes
                + 2 * tm_eff * x_cols * x_elem_b
                + 2 * tm_eff * (q_size * 2 if rpa_layout else q_size) * 2
                + 2 * tm_eff * q_size * 2
                + (0 if q_gate_only else 2 * tm_eff * (512 if rpa_layout else 2 * kv_size))
                + 4 * tm_eff * 128 * 4
                + sm * n_dim * 4
            )
        if (
            _allow_pad
            and x_elem_b == 1
            and k_dim <= 8192
            and tm >= 128
            and (
                (
                    q_gate_only
                    and (
                        h_sub == 448
                        or (
                            h_sub >= 288
                            and (h_sub % 64 == 32 or h_sub % 128 == 64)
                            and tm_eff < 192
                        )
                    )
                )
                or (
                    not q_gate_only
                    and (tm_eff < 128 or sm < 64)
                    and h_sub >= 544
                    and (h_sub % 64 == 32 or h_sub % 128 == 64)
                )
            )
        ):
            _c1w_divs = (2048, 1536, 1280, 1024, 960, 896, 768, 640, 576, 512, 448, 384, 320, 256)
            c_pad = (
                _pad32_chunk(h_sub, (256, 192, 128))
                if h_sub % 64 == 32
                else _next_chunk_pad(h_sub, _c1w_divs)
            )
            pad_rows = c_pad - h_sub
            res_p = pallas_a1_chunk_1way(
                jnp.pad(x_chunk_3d, ((0, 0), (0, pad_rows), (0, 0))),
                wqkvg_fp8,
                wqkvg_scale_2d,
                jnp.pad(cos_3d, ((0, 0), (0, pad_rows), (0, 0))),
                jnp.pad(sin_3d, ((0, 0), (0, pad_rows), (0, 0))),
                None,
                t_shard=c_pad,
                row_off=0,
                h_q_local=h_q_local,
                h_kv_local=h_kv_local,
                rpa_layout=rpa_layout,
                mode="all",
                tp_axis=tp_axis,
                q_gate_only=q_gate_only,
                k_scale=k_scale,
                v_scale=v_scale,
                fold_q_scale=fold_q_scale,
                rope_mode=rope_mode,
                tm=max(tm, 256),
                vmem_limit_mb=vmem_limit_mb,
                next_ag_in=None,
                collective_id=collective_id,
                _allow_pad=False,
            )
            return tuple(arr[:, :h_sub] for arr in res_p)
        num_m = h_sub // tm_eff
        est_mb = math.ceil(est_chosen / (1 << 20))
        if vmem_limit_mb >= 62:
            if h_kv_local == 1 and x_elem_b == 1:
                if tp_deg == 16 and h_sub == 256 and k_dim <= 8192 and not q_gate_only:
                    eff_os_vmem_mb = 32
                elif tp_deg == 16 and h_sub in (1024, 1280) and k_dim <= 8192 and not q_gate_only:
                    eff_os_vmem_mb = 44
                else:
                    eff_os_vmem_mb = min(vmem_limit_mb, max(24, est_mb + 10))
            elif h_kv_local == 2 and x_elem_b == 1:
                if tp_deg == 8 and h_sub in (192, 384) and k_dim <= 8192 and not q_gate_only:
                    eff_os_vmem_mb = 32
                elif tp_deg == 8 and h_sub == 640 and k_dim <= 8192 and not q_gate_only:
                    eff_os_vmem_mb = 40
                elif tp_deg == 8 and tm_eff == 960 and k_dim <= 8192 and not q_gate_only:
                    eff_os_vmem_mb = 58
                else:
                    pad_mb = 8 if est_mb <= 28 else (6 if est_mb <= 45 else 2)
                    eff_os_vmem_mb = min(vmem_limit_mb, max(32, est_mb + pad_mb))
            else:
                eff_os_vmem_mb = min(vmem_limit_mb, max(32, est_mb + 10))
        else:
            eff_os_vmem_mb = vmem_limit_mb

        def _run_chunk_outspec(*os_args):
            x_ref, w_ref, w_sc_ref, cos_ref, sin_ref = os_args[:5]
            if q_gate_only:
                q_out_ref, g_out_ref = os_args[5:7]
                kv_out_ref = None
            else:
                q_out_ref, g_out_ref, kv_out_ref = os_args[5:8]

            lane = lax.broadcasted_iota(jnp.int32, (sm, 128), 1)
            is_lo = lane < 64
            even_mask = (lane & 1) == 0
            if rpa_layout:
                k_mask_lo = jnp.where(
                    is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000)
                )
                k_mask_hi = jnp.where(
                    is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF)
                )
                q_words = (
                    q_out_ref.bitcast(jnp.uint32)
                    .at[0]
                    .reshape(tm_eff * num_q_slices, 128)
                )
                if not q_gate_only:
                    kv_words = (
                        kv_out_ref.bitcast(jnp.uint32).at[0].reshape(tm_eff, 128)
                    )

            for m0 in range(0, tm_eff, sm):
                m1 = m0 + sm
                x_m = x_ref[0, m0:m1, :]
                cos_m = cos_ref[0, m0:m1, :]
                sin_m = sin_ref[0, m0:m1, :]

                acc = (
                    jnp.dot(x_m, w_ref[:, :], preferred_element_type=jnp.float32)
                    * w_sc_ref[:, :]
                )
                g_out_ref[0, m0:m1, :] = acc[:, q_size : 2 * q_size].astype(
                    jnp.bfloat16
                )
                for s in range(num_q_slices):
                    c0, c1 = s * 128, (s + 1) * 128
                    q_norm = _dual_head_rmsnorm_128(
                        acc[:, c0:c1],
                        is_lo,
                        None,
                        None,
                        q_eff_scale,
                        eps=1e-5,
                        fast_6roll=use_fast_norm,
                        vpu_1rsqrt=True,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm,
                        cos_m,
                        sin_m,
                        lane,
                        rope_mode=rope_mode,
                        even_mask=even_mask,
                    )
                    if rpa_layout:
                        kv_head0 = (h_kv_local == 1) or (s < num_q_slices // 2)
                        q_words[
                            pl.ds(m0 * num_q_slices + s, sm, stride=num_q_slices)
                        ] = _rpa_q_word_u32(
                            q_rot, is_lo, k_mask_lo if kv_head0 else k_mask_hi
                        )
                    else:
                        q_out_ref[0, m0:m1, c0:c1] = q_rot

                if not q_gate_only:
                    if h_kv_local == 2:
                        k_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                        v_pair = acc[:, 2 * q_size + 128 : 2 * q_size + 256].astype(
                            jnp.bfloat16
                        )
                        k_norm = _dual_head_rmsnorm_128(
                            k_pair,
                            is_lo,
                            None,
                            None,
                            1.0,
                            eps=1e-5,
                            fast_6roll=use_fast_norm,
                            vpu_1rsqrt=True,
                        )
                        k_rot = _rope_128_vreg(
                            k_norm,
                            cos_m,
                            sin_m,
                            lane,
                            rope_mode=rope_mode,
                            even_mask=even_mask,
                        )
                        k8 = jnp.clip(
                            k_rot.astype(jnp.float32) * inv_k_scale,
                            -FP8_MAX,
                            FP8_MAX,
                        ).astype(jnp.float8_e4m3fn)
                        v8 = jnp.clip(
                            v_pair.astype(jnp.float32) * inv_v_scale,
                            -FP8_MAX,
                            FP8_MAX,
                        ).astype(jnp.float8_e4m3fn)
                        if rpa_layout:
                            kv_words[m0:m1, :] = _f8_code_u32_fast(k8) | (
                                _f8_code_u32_fast(v8) << 8
                            )
                        else:
                            kv_out_ref[0, m0:m1, 0:128] = k8
                            kv_out_ref[0, m0:m1, 128:256] = v8
                    else:
                        kv_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                        sq_lo = (
                            jnp.sum(
                                jnp.where(is_lo, kv_pair * kv_pair, 0.0),
                                axis=1,
                                keepdims=True,
                            )
                            * (1.0 / 64.0)
                        )
                        inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                        kv_norm = (
                            (kv_pair * inv_rms_kv)
                            .astype(jnp.bfloat16)
                            .astype(jnp.float32)
                        )
                        cos_kv = jnp.where(is_lo, cos_m, 1.0)
                        sin_kv = jnp.where(is_lo, sin_m, 0.0)
                        kv_rot = _rope_128_vreg(
                            kv_norm,
                            cos_kv,
                            sin_kv,
                            lane,
                            rope_mode=rope_mode,
                            even_mask=even_mask,
                        )
                        kv_f32 = kv_rot.astype(jnp.float32)
                        kv_unit_sc = k_scale == 1.0 and v_scale == 1.0
                        kv_scaled = (
                            kv_f32
                            if kv_unit_sc
                            else kv_f32 * jnp.where(is_lo, inv_k_scale, inv_v_scale)
                        )
                        if rpa_layout:
                            kv_f8 = jnp.clip(kv_scaled, -FP8_MAX, FP8_MAX).astype(
                                jnp.float8_e4m3fn
                            )
                            kv_u32 = _f8_code_u32_fast(kv_f8)
                            packed = kv_u32 | (
                                pltpu.roll(kv_u32, shift=64, axis=1) << 8
                            )
                            kv_words[m0:m1, :] = jnp.where(
                                is_lo, packed, jnp.uint32(0)
                            )
                        else:
                            kv_out_ref[0, m0:m1, 0:128] = jnp.clip(
                                kv_scaled, -FP8_MAX, FP8_MAX
                            ).astype(jnp.float8_e4m3fn)

        os_in_specs = [
            pl.BlockSpec((1, tm_eff, x_cols), lambda r, m: (r, m, 0)),
            pl.BlockSpec((k_dim, n_dim), lambda r, m: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda r, m: (0, 0)),
            pl.BlockSpec((1, tm_eff, 128), lambda r, m: (r, m, 0)),
            pl.BlockSpec((1, tm_eff, 128), lambda r, m: (r, m, 0)),
        ]
        q_idx_fn = (
            (lambda r, m: (r, m, 0, 0, 0)) if rpa_layout else (lambda r, m: (r, m, 0))
        )
        os_out_specs = [
            pl.BlockSpec((1, tm_eff, *q_cols), q_idx_fn),
            pl.BlockSpec((1, tm_eff, q_size), lambda r, m: (r, m, 0)),
        ]
        os_out_shapes = [
            jax.ShapeDtypeStruct((tp_deg, t_shard, *q_cols), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp_deg, t_shard, q_size), jnp.bfloat16),
        ]
        if not q_gate_only:
            kv_idx_fn = (
                (lambda r, m: (r, m, 0, 0))
                if rpa_layout
                else (lambda r, m: (r, m, 0))
            )
            os_out_specs.append(pl.BlockSpec((1, tm_eff, *kv_cols), kv_idx_fn))
            os_out_shapes.append(
                jax.ShapeDtypeStruct((tp_deg, t_shard, *kv_cols), jnp.float8_e4m3fn)
            )
        os_name = (
            f"pallas_a1_1way_all_off0_h{h_sub}_tm{tm_eff}"
            + (f"_sm{sm}" if sm != tm_eff else "")
            + ("_fn" if use_fast_norm else "")
            + ("_rpal" if rpa_layout else "")
        )
        return pl.pallas_call(
            _run_chunk_outspec,
            grid=(tp_deg, num_m),
            in_specs=os_in_specs,
            out_specs=os_out_specs,
            out_shape=os_out_shapes,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=eff_os_vmem_mb * (1 << 20),
            ),
            name=os_name,
        )(x_chunk_3d, wqkvg_fp8, wqkvg_scale_2d, cos_3d, sin_3d)

    x_elem_b = jax.dtypes.itemsize_bits(x_chunk_3d.dtype) // 8
    w_elem_b = jax.dtypes.itemsize_bits(wqkvg_fp8.dtype) // 8
    nos_sm: int | None = None
    if (
        mode != "local"
        and eff_sub_n == 0
        and h_kv_local in (1, 2)
        and x_elem_b == 1
        and k_dim <= 8192
        and vmem_limit_mb >= 62
        and ag_spec is None
        and tm >= 128
        and row_off % 8 == 0
        and h_sub >= 128
    ):
        _nos_vmem_cap = int((vmem_limit_mb - 6) * (1 << 20))
        _nos_cands = (768, 512, 448, 384, 320, 256, 224, 192, 160, 128, 64, 32)
        _nos_sm_map = {768: 256, 512: 256, 448: 224, 384: 192, 320: 160}
        tm_eff = None
        est_nos_bytes = 0
        for _tc in _nos_cands:
            if h_sub % _tc != 0:
                continue
            _smc = _nos_sm_map.get(_tc, _tc)
            _est_b = (
                k_dim * n_dim * w_elem_b
                + 2 * _tc * x_cols * x_elem_b
                + 2
                * _tc
                * (
                    q_size * (2 if rpa_layout else 1) * 2
                    + q_size * 2
                    + (0 if q_gate_only else (512 if rpa_layout else 2 * kv_size))
                )
                + 4 * _tc * 128 * 4
                + _smc * n_dim * 4
            )
            if _est_b <= _nos_vmem_cap or _tc == 32:
                tm_eff = _tc
                nos_sm = _smc
                est_nos_bytes = _est_b
                break
        if tm_eff is None:
            tm_eff = next(t for t in (256, 128, 64, 32) if t <= tm and h_sub % t == 0)
            nos_sm = tm_eff
            est_nos_bytes = (
                k_dim * n_dim * w_elem_b
                + 2 * tm_eff * x_cols * x_elem_b
                + 2 * tm_eff * (q_size * (2 if rpa_layout else 1) * 2 + q_size * 2 + (0 if q_gate_only else (512 if rpa_layout else 2 * kv_size)))
                + 4 * tm_eff * 128 * 4
                + nos_sm * n_dim * 4
            )
        if not cos_is_chunk and (row_off % tm_eff != 0 or cos_3d.shape[1] % tm_eff != 0):
            cos_3d = cos_3d[:, row_off : row_off + h_sub, :]
            sin_3d = sin_3d[:, row_off : row_off + h_sub, :]
            cos_is_chunk = True
        est_nos_mb = math.ceil(est_nos_bytes / (1 << 20))
        eff_nos_vmem_mb = min(vmem_limit_mb, max(28 if h_kv_local == 1 else 32, est_nos_mb + 8))
        use_nos_vpu_u32 = True
    else:
        use_h384_tm192 = bool(
            h_sub == 384
            and k_dim <= 8192
            and x_elem_b == 1
            and eff_sub_n == 0
            and vmem_limit_mb >= 62
            and (
                (not has_packed_f8_sc and mode == "all" and outs is not None and row_off == 384 and ag_spec is None)
                or (not has_packed_f8_sc and mode == "all" and outs is None and row_off == 0 and ag_spec is not None)
                or (not has_packed_f8_sc and mode == "remote" and outs is None and row_off == 384 and ag_spec is None)
                or (has_packed_f8_sc and mode == "all" and outs is None and row_off == 0 and ag_spec is None)
            )
        )
        use_h640_tm160 = bool(
            h_sub == 640
            and k_dim <= 8192
            and x_elem_b == 1
            and eff_sub_n == 0
            and vmem_limit_mb >= 62
            and (
                (not has_packed_f8_sc and mode == "all" and outs is not None and row_off == 640 and ag_spec is None)
                or (not has_packed_f8_sc and tp_deg == 16 and mode == "all" and outs is None and row_off == 0 and ag_spec is not None)
                or (not has_packed_f8_sc and mode == "remote" and outs is None and row_off == 640 and ag_spec is None and not q_gate_only)
                or (not has_packed_f8_sc and tp_deg == 16 and mode == "local" and outs is None and row_off == 0 and ag_spec is None)
                or (has_packed_f8_sc and mode == "all" and outs is None and row_off == 0 and ag_spec is None)
            )
        )
        use_h896_tm224 = bool(
            h_sub == 896
            and k_dim <= 8192
            and x_elem_b == 1
            and eff_sub_n == 0
            and vmem_limit_mb >= 62
            and (
                (not has_packed_f8_sc and mode == "all" and outs is None and row_off == 0 and ag_spec is not None)
                or (not has_packed_f8_sc and tp_deg in (8, 16) and mode == "remote" and outs is None and row_off == 896 and ag_spec is None and not q_gate_only)
                or (has_packed_f8_sc and tp_deg in (8, 16) and mode == "all" and outs is None and row_off == 0 and ag_spec is None)
            )
        )
        tm_req_nos = (
            128
            if (
                ag_spec is not None
                and tp_deg == 8
                and h_sub == 256
                and row_off == 0
                and cos_is_chunk
                and tm >= 128
                and eff_sub_n == 0
                and not has_packed_f8_sc
            )
            else tm
        )
        tm_nos_cands = (
            (256, 192, 128, 64, 32)
            if use_h384_tm192
            else (
                (256, 224, 128, 64, 32)
                if use_h896_tm224
                else ((256, 160, 128, 64, 32) if use_h640_tm160 else (256, 128, 64, 32))
            )
        )
        _can_slice_c1w = (
            not cos_is_chunk
            and row_off % 8 == 0
            and h_sub >= 128
            and vmem_limit_mb >= 62
            and k_dim <= 8192
            and x_elem_b == 1
            and eff_sub_n == 0
        )
        tm_eff = next(
            t
            for t in tm_nos_cands
            if t <= tm_req_nos and h_sub % t == 0 and (_can_slice_c1w or cos_is_chunk or row_off % t == 0)
        )
        if _can_slice_c1w and (row_off % tm_eff != 0 or cos_3d.shape[1] % tm_eff != 0):
            cos_3d = cos_3d[:, row_off : row_off + h_sub, :]
            sin_3d = sin_3d[:, row_off : row_off + h_sub, :]
            cos_is_chunk = True
        nos_sm = tm_eff
        if (
            vmem_limit_mb >= 62
            and k_dim <= 8192
            and x_elem_b == 1
            and eff_sub_n == 0
            and not has_packed_f8_sc
        ):
            est_nos_bytes = (
                k_dim * n_dim * w_elem_b
                + 2 * tm_eff * x_cols * x_elem_b
                + 2
                * tm_eff
                * (
                    q_size * (2 if rpa_layout else 1) * 2
                    + q_size * 2
                    + (0 if q_gate_only else (512 if rpa_layout else 2 * kv_size))
                )
                + 4 * tm_eff * 128 * 4
                + tm_eff * n_dim * 4
            )
            est_nos_mb = math.ceil(est_nos_bytes / (1 << 20))
            if est_nos_mb <= 19:
                cand_nos_mb = 32 if ag_spec is not None else 24
            elif est_nos_mb <= 24:
                cand_nos_mb = 24
            elif est_nos_mb <= 32:
                cand_nos_mb = 32
            else:
                cand_nos_mb = min(vmem_limit_mb, est_nos_mb + 8)
            eff_nos_vmem_mb = min(vmem_limit_mb, cand_nos_mb)
        elif (
            has_packed_f8_sc
            and vmem_limit_mb >= 62
            and k_dim <= 8192
            and eff_sub_n == 0
            and mode == "all"
            and outs is None
            and row_off == 0
            and ag_spec is None
            and not q_gate_only
        ):
            if tp_deg == 16 and h_kv_local == 1 and h_sub in (256, 384, 512, 640, 768, 896, 1024, 1280):
                eff_nos_vmem_mb = 52 if h_sub == 1280 else (44 if h_sub == 768 else (40 if h_sub in (896, 1024) else (36 if h_sub == 512 else 32)))
            elif tp_deg == 8 and h_kv_local == 2 and h_sub in (256, 384, 512, 640, 768, 896, 1024):
                eff_nos_vmem_mb = 48 if h_sub in (896, 1024) else (44 if h_sub == 512 else (40 if h_sub == 768 else 36))
            else:
                eff_nos_vmem_mb = vmem_limit_mb
        else:
            eff_nos_vmem_mb = vmem_limit_mb
        if use_h640_tm160 and not has_packed_f8_sc:
            eff_nos_vmem_mb = 32 if (tp_deg == 8 and h_kv_local == 2) else (32 if ag_spec is not None else 28)
        elif use_h896_tm224 and not has_packed_f8_sc:
            eff_nos_vmem_mb = 40 if (tp_deg == 16 and mode == "remote") else (36 if tp_deg == 16 else 44)
        elif not has_packed_f8_sc and mode == "remote" and outs is None and ag_spec is None and not q_gate_only and k_dim <= 8192 and x_elem_b == 1 and eff_sub_n == 0 and vmem_limit_mb >= 62:
            if tp_deg == 16 and h_sub in (256, 512) and row_off == h_sub:
                eff_nos_vmem_mb = 28 if h_sub == 256 else 32
            elif tp_deg == 8 and h_sub == 512 and row_off == 512:
                eff_nos_vmem_mb = 44
        use_nos_vpu_u32 = (eff_sub_n == 0 and not rpa_layout) or bool(
            rpa_layout
            and eff_sub_n == 0
            and (
                use_h384_tm192
                or use_h640_tm160
                or use_h896_tm224
                or (has_packed_f8_sc and mode == "all" and outs is None and row_off == 0 and ag_spec is None)
                or (not has_packed_f8_sc and q_gate_only and mode == "local" and tp_deg == 8)
                or (not has_packed_f8_sc and tp_deg == 8 and mode == "all" and outs is not None and h_sub == 512 and row_off == 512 and ag_spec is None)
            )
        )
    if (
        _allow_pad
        and x_elem_b == 1
        and k_dim <= 8192
        and eff_sub_n == 0
        and tm >= 128
        and (
            (
                not q_gate_only
                and (
                    (
                        outs is None
                        and mode == "all"
                        and row_off == 0
                        and h_sub == t_shard
                        and (has_packed_f8_sc or ag_spec is not None)
                    )
                    or (
                        ag_spec is None
                        and mode in ("all", "remote")
                        and row_off >= 0
                        and row_off + h_sub <= t_shard
                        and (
                            outs is not None
                            or mode == "remote"
                            or row_off != 0
                            or h_sub != t_shard
                        )
                    )
                )
                and tm_eff < 128
                and (h_sub % 192 != 0 or (ag_spec is not None and h_sub >= 960))
                and h_sub >= 288
                and (h_sub % 64 == 32 or h_sub % 128 == 64)
            )
            or (
                not q_gate_only
                and ag_spec is None
                and mode == "local"
                and not has_packed_f8_sc
                and outs is None
                and row_off == 0
                and h_sub == t_shard
                and tm_eff < 128
                and tp_deg == 8
                and (
                    h_sub in (608, 736, 992)
                    or (h_sub >= 1632 and h_sub % 64 == 32)
                )
            )
            or (
                q_gate_only
                and (
                    (
                        ag_spec is not None
                        and outs is None
                        and mode == "all"
                        and row_off == 0
                        and h_sub == t_shard
                        and (
                            h_sub == 288
                            or (h_sub >= 352 and h_sub % 64 == 32)
                            or (h_sub >= 1216 and h_sub % 256 == 192)
                            or (h_sub >= 1600 and h_sub % 256 == 64)
                        )
                        and tm_eff < 192
                    )
                    or (
                        ag_spec is None
                        and mode in ("all", "remote")
                        and (
                            outs is not None
                            or mode == "remote"
                            or row_off != 0
                            or h_sub != t_shard
                            or has_packed_f8_sc
                        )
                        and row_off >= 0
                        and row_off + h_sub <= t_shard
                        and h_sub >= 288
                        and (h_sub % 64 == 32 or h_sub % 128 == 64)
                        and tm_eff < 128
                    )
                )
            )
        )
    ):
        c_pad = (
            (
                _pad32_chunk(h_sub, (128,))
                if h_sub % 64 == 32
                else (
                    896
                    if h_sub == 832
                    else (1664 if h_sub == 1600 else ((h_sub + 255) // 256) * 256)
                )
            )
            if ag_spec is not None
            else (
                (
                    _pad32_chunk(h_sub, (128, 192))
                    if h_sub % 64 == 32
                    else (384 if h_sub == 288 else ((h_sub + 255) // 256) * 256)
                )
                if q_gate_only
                else (
                    _pad32_chunk(h_sub, (128, 192, 448))
                    if h_sub % 64 == 32
                    else (
                        2304
                        if (ag_spec is not None and h_sub == 2112)
                        else _next_chunk_pad(h_sub, (512, 448, 384, 320, 256))
                    )
                )
            )
        )
        pad_rows = c_pad - h_sub
        cos_c = cos_3d if cos_is_chunk else cos_3d[:, row_off : row_off + h_sub, :]
        sin_c = sin_3d if cos_is_chunk else sin_3d[:, row_off : row_off + h_sub, :]
        res_p = pallas_a1_chunk_1way(
            jnp.pad(x_chunk_3d, ((0, 0), (0, pad_rows), (0, 0))),
            wqkvg_fp8,
            wqkvg_scale_2d,
            jnp.pad(cos_c, ((0, 0), (0, pad_rows), (0, 0))),
            jnp.pad(sin_c, ((0, 0), (0, pad_rows), (0, 0))),
            None,
            t_shard=c_pad,
            row_off=0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            rpa_layout=rpa_layout,
            mode=mode,
            tp_axis=tp_axis,
            q_gate_only=q_gate_only,
            k_scale=k_scale,
            v_scale=v_scale,
            fold_q_scale=fold_q_scale,
            rope_mode=rope_mode,
            tm=max(tm, 256),
            vmem_limit_mb=vmem_limit_mb,
            next_ag_in=next_ag_in,
            collective_id=collective_id,
            _allow_pad=False,
        )
        if ag_spec is not None:
            return (*tuple(arr[:, :h_sub] for arr in res_p[:-1]), res_p[-1])
        res_h = tuple(arr[:, :h_sub] for arr in res_p)
        if outs is not None:
            return _scatter_a1_outs(
                outs[: len(res_h)], res_h, row_off, h_sub, mode, tp_deg, tp_axis
            )
        if row_off == 0 and h_sub == t_shard:
            return res_h
        pad_after = t_shard - row_off - h_sub
        return tuple(
            jnp.pad(
                arr,
                ((0, 0), (row_off, pad_after)) + ((0, 0),) * (arr.ndim - 2),
            )
            for arr in res_h
        )
    num_m = h_sub // tm_eff
    n_ranks = 1 if mode == "local" else (tp_deg - 1 if mode == "remote" else tp_deg)
    total_steps = n_ranks * num_m

    def _run_chunk(*args):
        if mode == "all":
            peers_ref = None
            rest = args
        else:
            peers_ref = args[0]
            rest = args[1:]

        x_ref, w_ref, w_sc_ref, cos_ref, sin_ref = rest[:5]
        n_out = 2 if q_gate_only else 3
        n_in_extra = (n_out if outs is not None else 0) + (1 if ag_spec is not None else 0)
        next_ag_hbm = rest[5 + (n_out if outs is not None else 0)] if ag_spec is not None else None
        out_refs_all = rest[5 + n_in_extra : 5 + n_in_extra + n_out + (1 if ag_spec is not None else 0)]
        out_refs = out_refs_all[:n_out]
        ag_out_hbm = out_refs_all[n_out] if ag_spec is not None else None
        scratch_all = rest[5 + n_in_extra + len(out_refs_all) :]
        scratch_refs = scratch_all[: 2 * n_out]
        ag_sems = scratch_all[2 * n_out :]

        if q_gate_only:
            q_out_hbm, g_out_hbm = out_refs
            q_vmem, g_vmem, q_sems, g_sems = scratch_refs
            kv_out_hbm = kv_vmem = kv_sems = None
        else:
            q_out_hbm, g_out_hbm, kv_out_hbm = out_refs
            q_vmem, g_vmem, kv_vmem, q_sems, g_sems, kv_sems = scratch_refs

        step = pl.program_id(0)
        r_idx = lax.div(step, num_m)
        m = lax.rem(step, num_m)
        slot = lax.rem(step, 2)
        dst_r = r_idx if mode == "all" else peers_ref[r_idx]

        if ag_spec is not None:
            from sglang_tpu.kernels.xor1_bridge_all_gather import emit_xor1_ag_phases

            ag_kind, ag_part_rows, _ = ag_spec
            ag_phases = emit_xor1_ag_phases(
                next_ag_hbm,
                ag_out_hbm,
                *ag_sems,
                axis_name=tp_axis,
                tp_size=tp_deg,
                kind=ag_kind,
                part_rows=ag_part_rows,
            )
            n_prep = len(ag_phases) - 1
            if total_steps > n_prep:
                for p_idx, ph_fn in enumerate(ag_phases[:-1]):
                    t_step = (p_idx * (total_steps - 1)) // n_prep

                    @pl.when(step == t_step)
                    def _(_fn=ph_fn):
                        _fn()
            else:

                @pl.when(step == 0)
                def _():
                    for ph_fn in ag_phases:
                        ph_fn()

        @pl.when(step >= 2)
        def _():
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                q_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                g_sems.at[slot],
            ).wait()
            if not q_gate_only:
                pltpu.make_async_copy(
                    kv_vmem.at[slot],
                    kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                    kv_sems.at[slot],
                ).wait()

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0 if use_nos_vpu_u32 else None
        mask_lo = None if use_nos_vpu_u32 else is_lo.astype(jnp.float32)
        mask_hi = None if use_nos_vpu_u32 else (1.0 - mask_lo)
        if rpa_layout and use_nos_vpu_u32:
            k_mask_lo_u = jnp.where(is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000))
            k_mask_hi_u = jnp.where(is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF))
        cos_tile = cos_ref[0, :, :]
        sin_tile = sin_ref[0, :, :]

        if eff_sub_n > 0:
            if has_packed_f8_sc:
                s_hi = x_ref[0, :, k_dim : k_dim + 1].astype(jnp.float32)
                s_lo = x_ref[0, :, k_dim + 64 : k_dim + 65].astype(jnp.float32)
                row_sc = (
                    s_hi + s_lo * jnp.float32(1.0 / 16.0)
                ) * jnp.float32(A1_DYN_FP8_SCALE_UNPACK)
                x_lhs = x_ref[0, :, :k_dim]
            else:
                row_sc = None
                x_lhs = x_ref[0, :, :]

            def _strip_dot_c(w_c0: int, w_c1: int) -> jax.Array:
                raw = jnp.dot(
                    x_lhs,
                    w_ref[:, w_c0:w_c1],
                    preferred_element_type=jnp.float32,
                )
                w_s = w_sc_ref[:, w_c0:w_c1]
                return raw * (row_sc * w_s) if row_sc is not None else raw * w_s

            for c0 in range(0, q_size, eff_sub_n):
                c1 = c0 + eff_sub_n
                g_vmem[slot, 0, :, c0:c1] = _strip_dot_c(
                    q_size + c0, q_size + c1
                ).astype(jnp.bfloat16)
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                g_sems.at[slot],
            ).start()

            if rpa_layout:
                q_words = (
                    q_vmem.bitcast(jnp.uint32)
                    .at[slot, 0]
                    .reshape(tm_eff * num_q_slices, 128)
                )
            for c0 in range(0, q_size, eff_sub_n):
                c1 = c0 + eff_sub_n
                acc_q = _strip_dot_c(c0, c1)
                s_base = c0 // 128
                for s_loc in range(eff_sub_n // 128):
                    s = s_base + s_loc
                    q_pair = acc_q[:, s_loc * 128 : (s_loc + 1) * 128]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair,
                        is_lo,
                        mask_lo,
                        mask_hi,
                        q_eff_scale,
                        eps=1e-5,
                        fast_6roll=use_fast_norm,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                    )
                    if rpa_layout:
                        kv_head0 = (h_kv_local == 1) or (s < num_q_slices // 2)
                        q_words[pl.ds(s, tm_eff, stride=num_q_slices)] = _rpa_q_word(
                            q_rot, is_lo, mask_lo if kv_head0 else mask_hi
                        )
                    else:
                        q_vmem[slot, 0, :, s * 128 : (s + 1) * 128] = q_rot
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                q_sems.at[slot],
            ).start()

            if not q_gate_only:
                if h_kv_local == 2:
                    acc_kv = _strip_dot_c(2 * q_size, 2 * q_size + 256)
                    k_pair = acc_kv[:, 0:128]
                    v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
                else:
                    assert h_kv_local == 1
                    kv_pair = _strip_dot_c(2 * q_size, 2 * q_size + 128)
        else:
            lane_sm = lax.broadcasted_iota(jnp.int32, (nos_sm, 128), 1)
            is_lo_sm = lane_sm < 64
            even_mask_sm = (lane_sm & 1) == 0 if use_nos_vpu_u32 else None
            mask_lo_sm = None if use_nos_vpu_u32 else is_lo_sm.astype(jnp.float32)
            mask_hi_sm = None if use_nos_vpu_u32 else (1.0 - mask_lo_sm)
            if rpa_layout:
                if use_nos_vpu_u32:
                    k_mask_lo_sm = jnp.where(is_lo_sm, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000))
                    k_mask_hi_sm = jnp.where(is_lo_sm, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF))
                q_words = (
                    q_vmem.bitcast(jnp.uint32)
                    .at[slot, 0]
                    .reshape(tm_eff * num_q_slices, 128)
                )
                if not q_gate_only:
                    kv_words = kv_vmem.bitcast(jnp.uint32).at[slot, 0].reshape(tm_eff, 128)
            for m0 in range(0, tm_eff, nos_sm):
                m1 = m0 + nos_sm
                cos_sm = cos_ref[0, m0:m1, :]
                sin_sm = sin_ref[0, m0:m1, :]
                if has_packed_f8_sc:
                    s_hi = x_ref[0, m0:m1, k_dim : k_dim + 1].astype(jnp.float32)
                    s_lo = x_ref[0, m0:m1, k_dim + 64 : k_dim + 65].astype(jnp.float32)
                    row_sc = (
                        s_hi + s_lo * jnp.float32(1.0 / 16.0)
                    ) * jnp.float32(A1_DYN_FP8_SCALE_UNPACK)
                    acc = jnp.dot(
                        x_ref[0, m0:m1, :k_dim],
                        w_ref[:, :],
                        preferred_element_type=jnp.float32,
                    ) * (row_sc * w_sc_ref[:, :])
                else:
                    acc = (
                        jnp.dot(
                            x_ref[0, m0:m1, :],
                            w_ref[:, :],
                            preferred_element_type=jnp.float32,
                        )
                        * w_sc_ref[:, :]
                    )

                g_vmem[slot, 0, m0:m1, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
                for s in range(num_q_slices):
                    c0, c1 = s * 128, (s + 1) * 128
                    q_pair = acc[:, c0:c1]
                    q_norm = _dual_head_rmsnorm_128(
                        q_pair,
                        is_lo_sm,
                        mask_lo_sm,
                        mask_hi_sm,
                        q_eff_scale,
                        eps=1e-5,
                        fast_6roll=use_fast_norm,
                        vpu_1rsqrt=use_nos_vpu_u32,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm, cos_sm, sin_sm, lane_sm, rope_mode=rope_mode, even_mask=even_mask_sm
                    )
                    if rpa_layout:
                        kv_head0 = (h_kv_local == 1) or (s < num_q_slices // 2)
                        if use_nos_vpu_u32:
                            q_words[pl.ds(m0 * num_q_slices + s, nos_sm, stride=num_q_slices)] = _rpa_q_word_u32(
                                q_rot, is_lo_sm, k_mask_lo_sm if kv_head0 else k_mask_hi_sm
                            )
                        else:
                            q_words[pl.ds(m0 * num_q_slices + s, nos_sm, stride=num_q_slices)] = _rpa_q_word(
                                q_rot, is_lo_sm, mask_lo_sm if kv_head0 else mask_hi_sm
                            )
                    else:
                        q_vmem[slot, 0, m0:m1, c0:c1] = q_rot
                if not q_gate_only:
                    if h_kv_local == 2:
                        k_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                        v_pair = acc[:, 2 * q_size + 128 : 2 * q_size + 256].astype(
                            jnp.bfloat16
                        )
                        k_norm = _dual_head_rmsnorm_128(
                            k_pair,
                            is_lo_sm,
                            mask_lo_sm,
                            mask_hi_sm,
                            1.0,
                            eps=1e-5,
                            fast_6roll=use_fast_norm,
                            vpu_1rsqrt=use_nos_vpu_u32,
                        )
                        k_rot = _rope_128_vreg(
                            k_norm, cos_sm, sin_sm, lane_sm, rope_mode=rope_mode, even_mask=even_mask_sm
                        )
                        k8 = jnp.clip(
                            k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                        ).astype(jnp.float8_e4m3fn)
                        v8 = jnp.clip(
                            v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                        ).astype(jnp.float8_e4m3fn)
                        if rpa_layout:
                            f8fn = _f8_code_u32_fast if use_nos_vpu_u32 else _f8_code_u32
                            kv_words[m0:m1, :] = f8fn(k8) | (f8fn(v8) << 8)
                        else:
                            kv_vmem[slot, 0, m0:m1, 0:128] = k8
                            kv_vmem[slot, 0, m0:m1, 128:256] = v8
                    else:
                        assert h_kv_local == 1
                        kv_pair = acc[:, 2 * q_size : 2 * q_size + 128]
                        sq_lo = (
                            jnp.sum(jnp.where(is_lo_sm, kv_pair * kv_pair, 0.0), axis=1, keepdims=True)
                            if use_nos_vpu_u32
                            else jnp.sum(kv_pair * kv_pair * mask_lo_sm, axis=1, keepdims=True)
                        ) * (1.0 / 64.0)
                        inv_rms_kv = jnp.where(is_lo_sm, lax.rsqrt(sq_lo + 1e-5), 1.0)
                        kv_norm = (
                            (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                        )
                        cos_kv = jnp.where(is_lo_sm, cos_sm, 1.0)
                        sin_kv = jnp.where(is_lo_sm, sin_sm, 0.0)
                        kv_rot = _rope_128_vreg(
                            kv_norm, cos_kv, sin_kv, lane_sm, rope_mode=rope_mode, even_mask=even_mask_sm
                        )
                        kv_f32 = kv_rot.astype(jnp.float32)
                        if rpa_layout:
                            if use_nos_vpu_u32:
                                kv_unit_sc = k_scale == 1.0 and v_scale == 1.0
                                kv_scaled = kv_f32 if kv_unit_sc else kv_f32 * jnp.where(is_lo_sm, inv_k_scale, inv_v_scale)
                                kv_f8 = jnp.clip(kv_scaled, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
                                kv_u32 = _f8_code_u32_fast(kv_f8)
                                packed = kv_u32 | (pltpu.roll(kv_u32, shift=64, axis=1) << 8)
                                kv_words[m0:m1, :] = jnp.where(
                                    is_lo_sm, packed, jnp.uint32(0)
                                )
                            else:
                                k8 = jnp.clip(
                                    jnp.where(is_lo_sm, kv_f32 * inv_k_scale, 0.0),
                                    -FP8_MAX,
                                    FP8_MAX,
                                ).astype(jnp.float8_e4m3fn)
                                v8 = jnp.clip(
                                    jnp.where(is_lo_sm, pltpu.roll(kv_f32, shift=64, axis=1) * inv_v_scale, 0.0),
                                    -FP8_MAX,
                                    FP8_MAX,
                                ).astype(jnp.float8_e4m3fn)
                                kv_words[m0:m1, :] = _f8_code_u32(k8) | (_f8_code_u32(v8) << 8)
                        else:
                            kv_sc = jnp.where(is_lo_sm, inv_k_scale, inv_v_scale)
                            kv_vmem[slot, 0, m0:m1, 0:128] = jnp.clip(
                                kv_f32 * kv_sc, -FP8_MAX, FP8_MAX
                            ).astype(jnp.float8_e4m3fn)
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                g_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                q_sems.at[slot],
            ).start()
            if not q_gate_only:
                pltpu.make_async_copy(
                    kv_vmem.at[slot],
                    kv_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                    kv_sems.at[slot],
                ).start()

        if eff_sub_n > 0 and not q_gate_only:
            if h_kv_local == 2:
                k_norm = _dual_head_rmsnorm_128(
                    k_pair,
                    is_lo,
                    mask_lo,
                    mask_hi,
                    1.0,
                    eps=1e-5,
                    fast_6roll=use_fast_norm,
                    vpu_1rsqrt=use_nos_vpu_u32,
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                k8 = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                v8 = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                if rpa_layout:
                    f8fn = _f8_code_u32_fast if use_nos_vpu_u32 else _f8_code_u32
                    kv_vmem.bitcast(jnp.uint32).at[slot, 0].reshape(tm_eff, 128)[...] = (
                        f8fn(k8) | (f8fn(v8) << 8)
                    )
                else:
                    kv_vmem[slot, 0, :, 0:128] = k8
                    kv_vmem[slot, 0, :, 128:256] = v8
            else:
                sq_lo = (
                    jnp.sum(jnp.where(is_lo, kv_pair * kv_pair, 0.0), axis=1, keepdims=True)
                    if use_nos_vpu_u32
                    else jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True)
                ) * (1.0 / 64.0)
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode, even_mask=even_mask
                )
                kv_f32 = kv_rot.astype(jnp.float32)
                if rpa_layout:
                    k8 = jnp.clip(
                        jnp.where(is_lo, kv_f32 * inv_k_scale, 0.0),
                        -FP8_MAX,
                        FP8_MAX,
                    ).astype(jnp.float8_e4m3fn)
                    v8 = jnp.clip(
                        jnp.where(is_lo, pltpu.roll(kv_f32, shift=64, axis=1) * inv_v_scale, 0.0),
                        -FP8_MAX,
                        FP8_MAX,
                    ).astype(jnp.float8_e4m3fn)
                    kv_vmem.bitcast(jnp.uint32).at[slot, 0].reshape(tm_eff, 128)[...] = (
                        _f8_code_u32(k8) | (_f8_code_u32(v8) << 8)
                    )
                else:
                    kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                    kv_vmem[slot, 0, :, 0:128] = jnp.clip(
                        kv_f32 * kv_sc, -FP8_MAX, FP8_MAX
                    ).astype(jnp.float8_e4m3fn)
            pltpu.make_async_copy(
                kv_vmem.at[slot],
                kv_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
                kv_sems.at[slot],
            ).start()

        @pl.when(step == total_steps - 1)
        def _():
            for s in range(min(2, total_steps)):
                pltpu.make_async_copy(
                    q_vmem.at[s],
                    q_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                    q_sems.at[s],
                ).wait()
                pltpu.make_async_copy(
                    g_vmem.at[s],
                    g_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                    g_sems.at[s],
                ).wait()
                if not q_gate_only:
                    pltpu.make_async_copy(
                        kv_vmem.at[s],
                        kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                        kv_sems.at[s],
                    ).wait()
            if ag_spec is not None and total_steps > len(ag_phases) - 1:
                ag_phases[-1]()

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    row_blk_base = 0 if cos_is_chunk else row_off // tm_eff
    if mode == "all":
        in_specs = [
            pl.BlockSpec(
                (1, tm_eff, x_cols),
                lambda step: (lax.div(step, num_m), lax.rem(step, num_m), 0),
            ),
            pl.BlockSpec((k_dim, n_dim), lambda step: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step: (0, 0)),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]
    elif mode == "local":
        in_specs = [
            pl.BlockSpec((1, tm_eff, x_cols), lambda step, me_r: (0, step, 0)),
            pl.BlockSpec((k_dim, n_dim), lambda step, me_r: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step, me_r: (0, 0)),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, me_r: (me_r[0], row_blk_base + step, 0),
            ),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, me_r: (me_r[0], row_blk_base + step, 0),
            ),
        ]
    else:
        in_specs = [
            pl.BlockSpec(
                (1, tm_eff, x_cols),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec((k_dim, n_dim), lambda step, peers: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step, peers: (0, 0)),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]

    n_out = 2 if q_gate_only else 3
    call_args: tuple[jax.Array, ...] = (
        x_chunk_3d,
        wqkvg_fp8,
        wqkvg_scale_2d,
        cos_3d,
        sin_3d,
    )
    aliases: dict[int, int] = {}
    if outs is not None:
        in_specs = in_specs + [hbm_spec] * n_out
        call_args = call_args + tuple(outs[:n_out])
        base_idx = (0 if mode == "all" else 1) + 5
        aliases = {base_idx + k: k for k in range(n_out)}

    out_shapes = [
        pltpu.HBM((tp_deg, t_shard, *q_cols), jnp.bfloat16),
        pltpu.HBM((tp_deg, t_shard, q_size), jnp.bfloat16),
    ]
    scratches = [
        pltpu.VMEM((2, 1, tm_eff, *q_cols), jnp.bfloat16),
        pltpu.VMEM((2, 1, tm_eff, q_size), jnp.bfloat16),
    ]
    sems = [pltpu.SemaphoreType.DMA((2,)), pltpu.SemaphoreType.DMA((2,))]
    if not q_gate_only:
        out_shapes.append(pltpu.HBM((tp_deg, t_shard, *kv_cols), jnp.float8_e4m3fn))
        scratches.append(pltpu.VMEM((2, 1, tm_eff, *kv_cols), jnp.float8_e4m3fn))
        sems.append(pltpu.SemaphoreType.DMA((2,)))
    out_specs = [hbm_spec] * n_out
    if ag_spec is not None:
        in_specs = in_specs + [hbm_spec]
        call_args = call_args + (next_ag_in,)
        out_specs = out_specs + [hbm_spec]
        out_shapes.append(
            pltpu.HBM((tp_deg, int(next_ag_in.shape[1]), int(next_ag_in.shape[2])), next_ag_in.dtype)
        )
        sems.extend(pltpu.SemaphoreType.DMA((n,)) for n in ag_spec[2])

    name = (
        f"pallas_a1_1way_{mode}_off{row_off}_h{h_sub}_tm{tm_eff}"
        + (f"_sm{nos_sm}" if nos_sm != tm_eff else "")
        + (f"_sn{eff_sub_n}" if eff_sub_n > 0 else "")
        + ("_fn" if use_fast_norm else "")
        + ("_rpal" if rpa_layout else "")
        + (f"_inag_{ag_spec[0]}" if ag_spec is not None else "")
    )
    if mode == "all":
        c_params = (
            pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=eff_nos_vmem_mb * (1 << 20),
                collective_id=collective_id,
            )
            if ag_spec is not None
            else pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=eff_nos_vmem_mb * (1 << 20),
            )
        )
        return pl.pallas_call(
            _run_chunk,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shapes,
            scratch_shapes=scratches + sems,
            input_output_aliases=aliases,
            compiler_params=c_params,
            name=name,
        )(*call_args)

    me_1d = pallas_axis_index_1d(tp_axis)
    me = me_1d[0]
    if mode == "local":
        pref = me_1d
    else:
        idx = jnp.arange(tp_deg - 1, dtype=jnp.int32)
        pref = jnp.where(idx < me, idx, idx + 1)
    return pl.pallas_call(
        _run_chunk,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=[hbm_spec] * n_out,
            scratch_shapes=scratches + sems,
        ),
        out_shape=out_shapes,
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=eff_nos_vmem_mb * (1 << 20),
        ),
        name=name,
    )(pref, *call_args)


def pallas_sp_kv_local_bf16_rpal(
    x_bf16_shard: jax.Array,
    w_kv_3d: jax.Array,
    w_kv_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    *,
    h_kv_local: int = 2,
    rpa_layout: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 60,
    _allow_pad: bool = True,
) -> jax.Array:
    """Local `BF16 × FP8` `K + V` kernel on token owner (`[t_shard, 8192] @ [tp_deg, 8192, 256]`).

    Produces exact `v5x4`-grade persisted `K` and `V` (`fp8[tp_deg, t_shard, 4, 128]` under
    `rpa_layout` or `fp8[tp_deg, t_shard, 256]`), running on TensorCore completely hidden
    underneath Chunk 0's SparseCore `FP8` All-Gather in `v6_bf16kv`.
    """
    assert h_kv_local == 2
    t_shard, k_dim = x_bf16_shard.shape
    tp_deg, _, two_kv_size = w_kv_3d.shape
    if vmem_limit_mb == 60 and tp_deg <= 8 and k_dim <= 8192 and tm >= 256:
        if t_shard >= 2048 and t_shard % 512 == 0:
            tm_eff = 512
        elif t_shard == 3072:
            tm_eff = 384
        else:
            tm_eff = next(t for t in (256, 128, 64, 32) if t <= tm and t_shard % t == 0)
        eff_rpal_vmem_mb = 40 if tm_eff >= 512 else (36 if tm_eff == 384 else (32 if tm_eff == 256 else 24))
    else:
        tm_eff = next(t for t in (256, 128, 64, 32) if t <= tm and t_shard % t == 0)
        eff_rpal_vmem_mb = vmem_limit_mb
    if (
        _allow_pad
        and vmem_limit_mb == 60
        and tp_deg <= 16
        and k_dim <= 8192
        and tm >= 128
        and tm_eff < 128
        and t_shard >= (224 if tp_deg == 16 else 288)
        and t_shard % 64 == 32
        and cos_shard.shape[0] == t_shard
        and sin_shard.shape[0] == t_shard
    ):
        t_pad = _pad32_chunk(t_shard, (128,))
        pad_rows = t_pad - t_shard
        return pallas_sp_kv_local_bf16_rpal(
            jnp.pad(x_bf16_shard, ((0, pad_rows), (0, 0))),
            w_kv_3d,
            w_kv_sc_3d,
            jnp.pad(cos_shard, ((0, pad_rows), (0, 0))),
            jnp.pad(sin_shard, ((0, pad_rows), (0, 0))),
            h_kv_local=h_kv_local,
            rpa_layout=rpa_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            rope_mode=rope_mode,
            tm=tm,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )[:, :t_shard]
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale
    kv_cols = (4, 128) if rpa_layout else (two_kv_size,)

    def _sp_kv_rpal_kernel(x_ref, w_ref, w_sc_ref, cos_ref, sin_ref, kv_out_ref):
        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0
        cos_tile = cos_ref[...]
        sin_tile = sin_ref[...]
        if rpa_layout:
            kv_u32 = kv_out_ref.bitcast(jnp.uint32)

        for r in range(tp_deg):
            acc_kv = (
                jnp.dot(
                    x_ref[...],
                    w_ref[r, :, :],
                    preferred_element_type=jnp.float32,
                )
                * w_sc_ref[r, :, :]
            )
            k_pair = acc_kv[:, 0:128]
            v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
            k_norm = _dual_head_rmsnorm_128(
                k_pair, is_lo, None, None, 1.0, eps=1e-5, vpu_1rsqrt=True
            )
            k_rot = _rope_128_vreg(
                k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
            )
            k8 = jnp.clip(
                k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
            v8 = jnp.clip(
                v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
            if rpa_layout:
                kv_u32.at[r].reshape(tm_eff, 128)[...] = _f8_code_u32_fast(k8) | (
                    _f8_code_u32_fast(v8) << 8
                )
            else:
                kv_out_ref[r, :, 0:128] = k8
                kv_out_ref[r, :, 128:256] = v8

    out_spec = (
        pl.BlockSpec((tp_deg, tm_eff, 4, 128), lambda i: (0, i, 0, 0))
        if rpa_layout
        else pl.BlockSpec((tp_deg, tm_eff, two_kv_size), lambda i: (0, i, 0))
    )
    return pl.pallas_call(
        _sp_kv_rpal_kernel,
        grid=(t_shard // tm_eff,),
        in_specs=[
            pl.BlockSpec((tm_eff, k_dim), lambda i: (i, 0)),
            pl.BlockSpec((tp_deg, k_dim, two_kv_size), lambda i: (0, 0, 0)),
            pl.BlockSpec((tp_deg, 1, two_kv_size), lambda i: (0, 0, 0)),
            pl.BlockSpec((tm_eff, 128), lambda i: (i, 0)),
            pl.BlockSpec((tm_eff, 128), lambda i: (i, 0)),
        ],
        out_specs=out_spec,
        out_shape=jax.ShapeDtypeStruct((tp_deg, t_shard, *kv_cols), jnp.float8_e4m3fn),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=eff_rpal_vmem_mb * (1 << 20),
        ),
        name="pallas_sp_kv_local_bf16" + ("_rpal" if rpa_layout else ""),
    )(x_bf16_shard, w_kv_3d, w_kv_sc_3d, cos_shard, sin_shard)


# Pack g_sc = g_amax / 127.0 into E4M3 (s_hi, s_lo) with * 8.0 so g_amax saturates at
# 448.0 * 127.0 / 8.0 = 7112.0 instead of 111.125 (avoiding long-8k outlier clipping).
S8_SCALE_PACK_MUL = 8.0
S8_SCALE_UNPACK_MUL = 1.0 / S8_SCALE_PACK_MUL


def quant_chunk_s8_packed(
    x_chunk_bf16: jax.Array,
    inv_gain_2d: jax.Array,
    *,
    per_group_128: bool = False,
) -> jax.Array:
    """Quantizes `[c_sz, 8192]` bf16 -> `int8[c_sz, 8320]` with `w_norm` channel-gain equalization and `hi+lo` f8 scales in `cols 8192:8320`."""
    rows = x_chunk_bf16.shape[0]
    x_eq = (x_chunk_bf16 * inv_gain_2d).astype(jnp.float32)
    if per_group_128:
        xg = x_eq.reshape(rows, 64, 128)
        g_amax = jnp.max(jnp.abs(xg), axis=-1)
        g_sc = jnp.where(g_amax == 0.0, 0.0, g_amax * jnp.float32(1.0 / 127.0))
        inv_sc = jnp.where(
            g_amax == 0.0, 0.0, jnp.float32(127.0) / jnp.maximum(g_amax, 1e-12)
        )[..., None]
        x_i8 = jnp.rint(xg * inv_sc).astype(jnp.int8).reshape(rows, 8192)
        s_scaled = jnp.clip(g_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX)
        s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
        s_lo_f8 = jnp.clip(
            (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
            -FP8_MAX,
            FP8_MAX,
        ).astype(jnp.float8_e4m3fn)
        s_pack_i8 = lax.bitcast_convert_type(
            jnp.concatenate([s_hi_f8, s_lo_f8], axis=1), jnp.int8
        )
        return jnp.concatenate([x_i8, s_pack_i8], axis=1)

    row_amax = jnp.max(jnp.abs(x_eq), axis=1, keepdims=True)
    row_sc = jnp.where(row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / 127.0))
    inv_sc = jnp.where(
        row_amax == 0.0, 0.0, jnp.float32(127.0) / jnp.maximum(row_amax, 1e-12)
    )
    x_i8 = jnp.rint(x_eq * inv_sc).astype(jnp.int8)
    s_scaled = jnp.clip(row_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX)
    s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
    s_lo_f8 = jnp.clip(
        (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
        -FP8_MAX,
        FP8_MAX,
    ).astype(jnp.float8_e4m3fn)
    lane = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    s_pack_f8 = jnp.where(
        lane < 64,
        jnp.broadcast_to(s_hi_f8, (rows, 128)),
        jnp.broadcast_to(s_lo_f8, (rows, 128)),
    )
    s_pack_i8 = lax.bitcast_convert_type(s_pack_f8, jnp.int8)
    return jnp.concatenate([x_i8, s_pack_i8], axis=1)


def pallas_a1_qg_1way_fkv(
    x_3d: jax.Array,
    gain_2d: jax.Array | None,
    wqg_fp8: jax.Array,
    wqg_scale_2d: jax.Array,
    cos_3d: jax.Array,
    sin_3d: jax.Array,
    outs: tuple[jax.Array, jax.Array] | None,
    *,
    kv_local: jax.Array | None = None,
    s8_packed: bool = False,
    per_group_128: bool = False,
    t_shard: int,
    row_off: int,
    h_q_local: int,
    rpa_layout: bool = False,
    mode: str = "all",
    tp_axis: str = "model",
    fold_q_scale: bool = False,
    k_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 64,
    _allow_pad: bool = True,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array | None]:
    """1-Way `Q + Gate` Chunk Kernel (`fp8@fp8` or `s8 -> bf16@fp8`) with optional zero-VMEM `kv_local` P2P All-to-All overlapped under Chunk 0's MXU compute."""
    tp_deg = cos_3d.shape[0]
    _, h_sub, in_cols = x_3d.shape
    k_dim = in_cols - 128 if s8_packed else in_cols
    _, n_dim = wqg_fp8.shape
    q_size = h_q_local * HEAD_DIM
    num_q_slices = q_size // 128
    cos_is_chunk = cos_3d.shape[1] == h_sub
    tm_eff = next(
        t
        for t in (256, 128, 64, 32)
        if t <= tm and h_sub % t == 0 and (cos_is_chunk or row_off % t == 0)
    )
    if (
        vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and h_sub >= 128
        and row_off % 8 == 0
        and tm >= 128
    ):
        _qgf_cands = (
            (256, 192, 128, 64, 32)
            if per_group_128
            else ((512, 384, 320, 256, 192, 128, 64, 32) if tm >= 256 else (192, 128, 64, 32))
        )
        _qgf_pick = next((t for t in _qgf_cands if h_sub % t == 0), None)
        if _qgf_pick is not None and _qgf_pick >= tm_eff:
            tm_eff = _qgf_pick
            if not cos_is_chunk and (row_off % tm_eff != 0 or cos_3d.shape[1] % tm_eff != 0):
                cos_3d = cos_3d[:, row_off : row_off + h_sub, :]
                sin_3d = sin_3d[:, row_off : row_off + h_sub, :]
                cos_is_chunk = True
    if (
        _allow_pad
        and mode in ("all", "remote")
        and row_off >= 0
        and row_off + h_sub <= t_shard
        and vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and tm >= 128
        and tm_eff < 128
        and h_sub >= 288
        and (h_sub % 64 == 32 or (not s8_packed and h_sub % 128 == 64))
    ):
        _qgf_divs = (512, 384, 320, 256)
        c_pad = (
            _pad32_chunk(h_sub, (128, 192))
            if h_sub % 64 == 32
            else (1024 if h_sub == 832 else _next_chunk_pad(h_sub, _qgf_divs))
        )
        pad_rows = c_pad - h_sub
        cos_c = cos_3d if cos_is_chunk else cos_3d[:, row_off : row_off + h_sub, :]
        sin_c = sin_3d if cos_is_chunk else sin_3d[:, row_off : row_off + h_sub, :]
        (q_p, g_p), kv_out = pallas_a1_qg_1way_fkv(
            jnp.pad(x_3d, ((0, 0), (0, pad_rows), (0, 0))),
            gain_2d,
            wqg_fp8,
            wqg_scale_2d,
            jnp.pad(cos_c, ((0, 0), (0, pad_rows), (0, 0))),
            jnp.pad(sin_c, ((0, 0), (0, pad_rows), (0, 0))),
            None,
            kv_local=kv_local,
            s8_packed=s8_packed,
            per_group_128=per_group_128,
            t_shard=c_pad,
            row_off=0,
            h_q_local=h_q_local,
            rpa_layout=rpa_layout,
            mode=mode,
            tp_axis=tp_axis,
            fold_q_scale=fold_q_scale,
            k_scale=k_scale,
            rope_mode=rope_mode,
            tm=tm,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )
        q_h, g_h = q_p[:, :h_sub], g_p[:, :h_sub]
        if outs is not None:
            return _scatter_a1_outs(outs[:2], (q_h, g_h), row_off, h_sub, mode, tp_deg, tp_axis), kv_out
        if row_off != 0 or h_sub != t_shard:
            pad_after = t_shard - row_off - h_sub
            q_h = jnp.pad(
                q_h, ((0, 0), (row_off, pad_after)) + ((0, 0),) * (q_h.ndim - 2)
            )
            g_h = jnp.pad(g_h, ((0, 0), (row_off, pad_after), (0, 0)))
        return (q_h, g_h), kv_out
    num_m = h_sub // tm_eff
    n_ranks = tp_deg - 1 if mode == "remote" else tp_deg
    total_steps = n_ranks * num_m
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    q_cols = (h_q_local // 2, 2, 128) if rpa_layout else (q_size,)
    fuse_kv = kv_local is not None
    kv_3d = kv_local.reshape(tp_deg, kv_local.shape[1], -1) if fuse_kv else None
    has_gain = gain_2d is not None
    if per_group_128:
        strip_k = 128
    elif s8_packed and vmem_limit_mb >= 64 and k_dim <= 8192 and n_dim <= 2048:
        if k_dim % 1024 == 0 and tm_eff >= 256 and tm_eff != 384:
            strip_k = 1024
        elif k_dim % 512 == 0:
            strip_k = 512
        else:
            strip_k = 256 if k_dim % 256 == 0 else k_dim
    else:
        strip_k = 256 if (tm_eff == 256 or k_dim % 512 != 0) else 512
    if vmem_limit_mb >= 64 and k_dim <= 8192 and n_dim <= 2048:
        _qgf_est_b = (
            k_dim * n_dim
            + 2 * tm_eff * in_cols
            + (tm_eff * k_dim * 2 if s8_packed else 0)
            + 2 * tm_eff * ((q_size * 2 if rpa_layout else q_size) * 2 + q_size * 2)
            + 2 * tm_eff * 128 * 4
            + tm_eff * n_dim * 4
        )
        eff_qgf_vmem_mb = min(vmem_limit_mb, max(28, math.ceil(_qgf_est_b / (1 << 20)) + 8))
    else:
        eff_qgf_vmem_mb = vmem_limit_mb

    def _run(*args):
        idx = 0
        if mode != "all":
            peers_ref = args[idx]
            idx += 1
        else:
            peers_ref = None

        x_ref = args[idx]
        idx += 1
        if has_gain:
            gain_ref = args[idx]
            idx += 1
        else:
            gain_ref = None
        w_ref, w_sc_ref, cos_ref, sin_ref = args[idx : idx + 4]
        idx += 4

        if outs is not None:
            idx += 2
        if fuse_kv:
            kv_src_ref = args[idx]
            idx += 1
        else:
            kv_src_ref = None

        q_out_hbm, g_out_hbm = args[idx : idx + 2]
        idx += 2
        if fuse_kv:
            kv_dst_hbm = args[idx]
            idx += 1
        else:
            kv_dst_hbm = None

        if s8_packed:
            x_bf16_vmem = args[idx]
            idx += 1
        else:
            x_bf16_vmem = None
        q_vmem, g_vmem, q_sems, g_sems = args[idx : idx + 4]
        idx += 4
        kv_sems = args[idx] if fuse_kv else None

        step = pl.program_id(0)
        r_idx = lax.div(step, num_m)
        m = lax.rem(step, num_m)
        slot = lax.rem(step, 2)
        dst_r = r_idx if mode == "all" else peers_ref[r_idx]
        me_id = lax.axis_index(tp_axis)

        if fuse_kv:

            @pl.when(step == 0)
            def _start_kv_a2a():
                if tp_deg > 1:
                    barrier = pltpu.get_barrier_semaphore()
                    for d in range(1, tp_deg):
                        pl.semaphore_signal(
                            barrier, device_id={tp_axis: lax.rem(me_id + d, tp_deg)}
                        )
                    pl.semaphore_wait(barrier, tp_deg - 1)
                pltpu.make_async_copy(
                    kv_src_ref.at[pl.ds(me_id, 1)],
                    kv_dst_hbm.at[pl.ds(me_id, 1)],
                    kv_sems.at[0],
                ).start()
                for d in range(1, tp_deg):
                    peer_d = lax.rem(me_id + d, tp_deg)
                    pltpu.make_async_remote_copy(
                        src_ref=kv_src_ref.at[pl.ds(peer_d, 1)],
                        dst_ref=kv_dst_hbm.at[pl.ds(me_id, 1)],
                        send_sem=kv_sems.at[1],
                        recv_sem=kv_sems.at[0],
                        device_id={tp_axis: peer_d},
                    ).start()

        @pl.when(step >= 2)
        def _():
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                q_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                g_sems.at[slot],
            ).wait()

        if s8_packed:
            s_pack_f8 = lax.bitcast_convert_type(
                x_ref[0, :, k_dim : k_dim + 128], jnp.float8_e4m3fn
            )
            if per_group_128:
                sc_64 = (
                    (
                        s_pack_f8[:, :64].astype(jnp.float32)
                        + s_pack_f8[:, 64:].astype(jnp.float32)
                        * jnp.float32(1.0 / 16.0)
                    )
                    * jnp.float32(S8_SCALE_UNPACK_MUL)
                ).astype(jnp.bfloat16)
                for g_i in range(64):
                    c0, c1 = g_i * 128, (g_i + 1) * 128
                    deq = (
                        x_ref[0, :, c0:c1].astype(jnp.bfloat16)
                        * sc_64[:, g_i : g_i + 1]
                    )
                    x_bf16_vmem[:, c0:c1] = (
                        deq * gain_ref[:, c0:c1] if has_gain else deq
                    )
            else:
                s_hi = s_pack_f8[:, 0:1].astype(jnp.float32)
                s_lo = s_pack_f8[:, 64:65].astype(jnp.float32)
                sc_row = (
                    (s_hi + s_lo * jnp.float32(1.0 / 16.0))
                    * jnp.float32(S8_SCALE_UNPACK_MUL)
                ).astype(jnp.bfloat16)
                for c_blk in range(k_dim // strip_k):
                    c0, c1 = c_blk * strip_k, (c_blk + 1) * strip_k
                    deq = x_ref[0, :, c0:c1].astype(jnp.bfloat16) * sc_row
                    x_bf16_vmem[:, c0:c1] = (
                        deq * gain_ref[:, c0:c1] if has_gain else deq
                    )
            lhs_dot = x_bf16_vmem[...]
        else:
            lhs_dot = x_ref[0, :, :]

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0
        if rpa_layout:
            k_mask_lo_u = jnp.where(is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000))
            k_mask_hi_u = jnp.where(is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF))
        cos_tile = cos_ref[0, :, :]
        sin_tile = sin_ref[0, :, :]

        acc = (
            jnp.dot(lhs_dot, w_ref[:, :], preferred_element_type=jnp.float32)
            * w_sc_ref[:, :]
        )

        g_vmem[slot, 0, :, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
        pltpu.make_async_copy(
            g_vmem.at[slot],
            g_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
            g_sems.at[slot],
        ).start()

        if rpa_layout:
            q_words = (
                q_vmem.bitcast(jnp.uint32)
                .at[slot, 0]
                .reshape(tm_eff * num_q_slices, 128)
            )
        for s in range(num_q_slices):
            c0, c1 = s * 128, (s + 1) * 128
            q_norm = _dual_head_rmsnorm_128(
                acc[:, c0:c1], is_lo, None, None, q_eff_scale, eps=1e-5, vpu_1rsqrt=True
            )
            q_rot = _rope_128_vreg(
                q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
            )
            if rpa_layout:
                kv_head0 = s < num_q_slices // 2
                q_words[pl.ds(s, tm_eff, stride=num_q_slices)] = _rpa_q_word_u32(
                    q_rot, is_lo, k_mask_lo_u if kv_head0 else k_mask_hi_u
                )
            else:
                q_vmem[slot, 0, :, c0:c1] = q_rot
        pltpu.make_async_copy(
            q_vmem.at[slot],
            q_out_hbm.at[pl.ds(dst_r, 1), pl.ds(row_off + m * tm_eff, tm_eff)],
            q_sems.at[slot],
        ).start()

        @pl.when(step == total_steps - 1)
        def _():
            for s_i in range(min(2, total_steps)):
                pltpu.make_async_copy(
                    q_vmem.at[s_i],
                    q_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                    q_sems.at[s_i],
                ).wait()
                pltpu.make_async_copy(
                    g_vmem.at[s_i],
                    g_out_hbm.at[pl.ds(0, 1), pl.ds(0, tm_eff)],
                    g_sems.at[s_i],
                ).wait()
            if fuse_kv:
                tmpl_r = pltpu.make_async_copy(
                    kv_dst_hbm.at[pl.ds(0, 1)],
                    kv_dst_hbm.at[pl.ds(0, 1)],
                    kv_sems.at[0],
                )
                for _ in range(tp_deg):
                    tmpl_r.wait()
                tmpl_s = pltpu.make_async_copy(
                    kv_src_ref.at[pl.ds(0, 1)],
                    kv_src_ref.at[pl.ds(0, 1)],
                    kv_sems.at[1],
                )
                for _ in range(tp_deg - 1):
                    tmpl_s.wait()

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    row_blk_base = 0 if cos_is_chunk else row_off // tm_eff
    if mode == "all":
        in_specs = [
            pl.BlockSpec(
                (1, tm_eff, in_cols),
                lambda step: (lax.div(step, num_m), lax.rem(step, num_m), 0),
            )
        ]
        if has_gain:
            in_specs.append(pl.BlockSpec((1, k_dim), lambda step: (0, 0)))
        in_specs += [
            pl.BlockSpec((k_dim, n_dim), lambda step: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step: (0, 0)),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m),
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]
    else:
        in_specs = [
            pl.BlockSpec(
                (1, tm_eff, in_cols),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    lax.rem(step, num_m),
                    0,
                ),
            )
        ]
        if has_gain:
            in_specs.append(pl.BlockSpec((1, k_dim), lambda step, peers: (0, 0)))
        in_specs += [
            pl.BlockSpec((k_dim, n_dim), lambda step, peers: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step, peers: (0, 0)),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (1, tm_eff, 128),
                lambda step, peers: (
                    peers[lax.div(step, num_m)],
                    row_blk_base + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]

    call_args_list: list[jax.Array] = [x_3d]
    if has_gain:
        call_args_list.append(gain_2d)
    call_args_list += [wqg_fp8, wqg_scale_2d, cos_3d, sin_3d]

    aliases: dict[int, int] = {}
    if outs is not None:
        base_idx = (0 if mode == "all" else 1) + len(call_args_list)
        aliases = {base_idx: 0, base_idx + 1: 1}
        in_specs = in_specs + [hbm_spec, hbm_spec]
        call_args_list += [outs[0], outs[1]]

    if fuse_kv:
        in_specs.append(any_spec)
        call_args_list.append(kv_3d)

    out_specs = [hbm_spec, hbm_spec] + ([any_spec] if fuse_kv else [])
    out_shapes = [
        pltpu.HBM((tp_deg, t_shard, *q_cols), jnp.bfloat16),
        pltpu.HBM((tp_deg, t_shard, q_size), jnp.bfloat16),
    ]
    if fuse_kv:
        out_shapes.append(jax.ShapeDtypeStruct(kv_3d.shape, kv_3d.dtype))

    scratches = []
    if s8_packed:
        scratches.append(pltpu.VMEM((tm_eff, k_dim), jnp.bfloat16))
    scratches += [
        pltpu.VMEM((2, 1, tm_eff, *q_cols), jnp.bfloat16),
        pltpu.VMEM((2, 1, tm_eff, q_size), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    if fuse_kv:
        scratches.append(pltpu.SemaphoreType.DMA((2,)))

    tag = ("s8grp128" if per_group_128 else "s8row") if s8_packed else "fp8"
    name = (
        f"pallas_a1_{tag}_{mode}_off{row_off}_h{h_sub}_tm{tm_eff}"
        + ("_fkv" if fuse_kv else "")
        + ("_rpal" if rpa_layout else "")
    )
    cp = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        collective_id=19 if (fuse_kv and tp_deg > 1) else None,
        vmem_limit_bytes=eff_qgf_vmem_mb * (1 << 20),
    )
    if mode == "all":
        res = pl.pallas_call(
            _run,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shapes,
            scratch_shapes=scratches,
            input_output_aliases=aliases,
            compiler_params=cp,
            name=name,
        )(*call_args_list)
    else:
        me = lax.axis_index(tp_axis).astype(jnp.int32)
        idx_arr = jnp.arange(tp_deg - 1, dtype=jnp.int32)
        pref = jnp.where(idx_arr < me, idx_arr, idx_arr + 1)
        res = pl.pallas_call(
            _run,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(total_steps,),
                in_specs=in_specs,
                out_specs=out_specs,
                scratch_shapes=scratches,
            ),
            out_shape=out_shapes,
            input_output_aliases=aliases,
            compiler_params=cp,
            name=name,
        )(pref, *call_args_list)

    if fuse_kv:
        return (res[0], res[1]), res[2].reshape(kv_local.shape)
    return (res[0], res[1]), None


def a1_v6_1way_static_fp8_single_ag(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_128: jax.Array,
    sin_signed_128: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    prenormed_fp8_shard: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v6-1way (#112 B.2): Static-FP8 Single-AG 2-Half A1 with 1-Way HBM Writes (0 wasted read)."""
    t_shard = stream_shard.shape[0]
    h_sub = t_shard // 2
    t_total = cos_128.shape[0]
    tp_deg = t_total // t_shard
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    cos_4d = cos_128.reshape(tp_deg, 2, h_sub, 128)
    sin_4d = sin_signed_128.reshape(tp_deg, 2, h_sub, 128)
    q_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    gate_4d = jnp.empty((tp_deg, 2, h_sub, q_size), dtype=jnp.bfloat16)
    kv_4d = jnp.empty((tp_deg, 2, h_sub, 2 * kv_size), dtype=jnp.float8_e4m3fn)

    x_fp8_s = (
        prenormed_fp8_shard
        if prenormed_fp8_shard is not None
        else sp_input_layernorm_static_fp8(stream_shard, norm_weight)
    )
    w_sc_folded = wqkvg_scale_2d * STATIC_A1_ACT_SCALE

    ag0 = lax.all_gather(x_fp8_s[:h_sub], axis_name=tp_axis, axis=0, tiled=False)
    x_h1_b, ag0 = lax.optimization_barrier((x_fp8_s[h_sub:], ag0))
    ag1 = lax.all_gather(x_h1_b, axis_name=tp_axis, axis=0, tiled=False)

    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half_1way(
        ag0,
        wqkvg_fp8,
        w_sc_folded,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=0,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
    )
    ag1, q_4d, gate_4d, kv_4d = lax.optimization_barrier((ag1, q_4d, gate_4d, kv_4d))
    q_4d, gate_4d, kv_4d = pallas_qkvg_qk_rope_kv_into_half_1way(
        ag1,
        wqkvg_fp8,
        w_sc_folded,
        cos_4d,
        sin_4d,
        q_4d,
        gate_4d,
        kv_4d,
        half_idx=1,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
        rope_mode=rope_mode,
        tm=tm,
    )

    q_out = q_4d.reshape(t_total, q_size)
    gate_out = gate_4d.reshape(t_total, q_size)
    kv_packed = kv_4d.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


def sp_input_layernorm_hilo_fp8(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-pass algebraic-cancel Hi+Lo FP8 input_layernorm returning `(x_hi_fp8, x_lo_fp8, x_sc_shard)`.

    - `x_hi_fp8`: `fp8_e4m3fn[T_shard, 8192]` (used at 1x FP8 MXU rate for `Q` and `Gate`).
    - `x_lo_fp8`: `fp8_e4m3fn[T_shard, 8192]` (64x scaled residual; `x_hi + (1/64)*x_lo` gives 7-bit mantissa
      == BF16 accuracy for the 256 `K/V` columns without materializing `x_bf16_shard`!).
    - `x_sc_shard`: `fp32[T_shard, 128]` broadcast row scale.
    """
    xf = stream_shard.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    inv_rms = lax.rsqrt(var + eps)
    gain = norm_weight.astype(jnp.float32) + 1.0
    scaled_unnorm = xf * gain[None, :]
    amax = jnp.maximum(jnp.max(jnp.abs(scaled_unnorm), axis=-1, keepdims=True), 1e-12)
    inv_amax = FP8_MAX / amax
    y_scaled = scaled_unnorm * inv_amax
    x_hi_fp8 = jnp.clip(y_scaled, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    y_rem = jnp.clip(
        (y_scaled - x_hi_fp8.astype(jnp.float32)) * 16.0, -FP8_MAX, FP8_MAX
    )
    x_lo_fp8 = y_rem.astype(jnp.float8_e4m3fn)
    eff_row_scale = (inv_rms * amax) * (1.0 / FP8_MAX)
    x_sc_shard = jnp.broadcast_to(eff_row_scale, (stream_shard.shape[0], 128))
    return x_hi_fp8, x_lo_fp8, x_sc_shard


def pallas_sp_single_kernel_staged_qkvg_a2a(
    x_hi_fp8_shard: jax.Array,
    x_lo_fp8_shard: jax.Array,
    x_sc_shard: jax.Array,
    w_q_then_g_xor_3d: jax.Array,
    w_q_then_g_xor_sc_3d: jax.Array,
    w_kv_xor_3d: jax.Array,
    w_kv_xor_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    rope_mode: str = "interleaved_roll",
    vmem_limit_mb: int = 64,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-Kernel Fused Staged `(Q_d, G_d + KV_d)` Pallas Kernel with In-Kernel `Q` & `KV` Async A2A (#112 B.3).

    Fuses `pallas_sp_staged_q_a2a_then_gate_fp8`, `pallas_sp_kv_rope_bf16`, and `kv_a2a` into ONE Pallas
    kernel under ONE `(t_half == 0) & (step == 0)` cross-device barrier, tiled over `num_t_half = t_shard // 1024`
    (`1` at `T=8K`, `2` at `T=16K`) with single-buffered `x_hi_vmem`/`x_lo_vmem` (`51.5 MiB` total VMEM at both `8K` & `16K`!):
      - Even `step = 2 * d`: computes `Q` for `peer = me ^ d` (`FP8×FP8`), applies dual-head `Q` RMSNorm + RoPE,
        and immediately pushes `q_send_vmem[q_slot] -> q_recv_hbm_ref[me, t_half]` on `peer`.
      - Odd `step = 2 * d + 1`: computes `Gate` slice `d` (`FP8×FP8`) into `g_out_hbm_ref`, AND computes
        `KV` for `peer = me ^ d` using `Hi+Lo` FP8 (`x_hi @ w_kv + (1/16) * (x_lo @ w_kv)`, unclipped 8-bit mantissa > BF16
        for `0.999918+` K and `1.0000` V cache cosine!), applies `K` RMSNorm + RoPE + FP8 quant into `kv_send_vmem[d]`,
        and immediately pushes `kv_send_vmem[d] -> kv_recv_hbm_ref[me, t_half]` on `peer`!
    """
    t_shard, k_dim = x_hi_fp8_shard.shape
    two_tp_deg, _, q_size = w_q_then_g_xor_3d.shape
    tp_deg = two_tp_deg // 2
    _, _, two_kv_size = w_kv_xor_3d.shape
    num_q_slices = q_size // 128
    tm_eff = min(1024, t_shard)
    num_t_half = t_shard // tm_eff
    num_q_slots = min(4, tp_deg)
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    def _single_qkvg_a2a_kernel(
        x_hi_hbm_ref,
        x_lo_hbm_ref,
        x_sc_hbm_ref,
        w_qg_ref,
        w_qg_sc_ref,
        w_kv_ref,
        w_kv_sc_ref,
        cos_hbm_ref,
        sin_hbm_ref,
        q_recv_hbm_ref,
        g_out_hbm_ref,
        kv_recv_hbm_ref,
        x_hi_vmem,
        x_lo_vmem,
        x_sc_vmem,
        cos_vmem,
        sin_vmem,
        q_send_vmem,
        g_vmem,
        kv_send_vmem,
        q_rsem_buf,
        q_local_sem_buf,
        q_ssems,
        g_sems,
        kv_rsem_buf,
        kv_local_sem_buf,
        kv_ssems,
    ):
        t_half = pl.program_id(0)
        step = pl.program_id(1)
        me = lax.axis_index(tp_axis)
        q_rsem = q_rsem_buf.at[0]
        q_local_sem = q_local_sem_buf.at[t_half]
        kv_rsem = kv_rsem_buf.at[0]
        kv_local_sem = kv_local_sem_buf.at[t_half]
        is_q = lax.rem(step, 2) == 0
        d_idx = lax.div(step, 2)

        @pl.when((t_half == 0) & (step == 0))
        def _():
            if tp_deg > 1:
                barrier = pltpu.get_barrier_semaphore()
                for d in range(1, tp_deg):
                    pl.semaphore_signal(barrier, device_id=(lax.rem(me + d, tp_deg),))
                pl.semaphore_wait(barrier, tp_deg - 1)

        @pl.when(step == 0)
        def _():
            pltpu.sync_copy(
                x_hi_hbm_ref.at[pl.ds(t_half * tm_eff, tm_eff), :],
                x_hi_vmem,
            )
            pltpu.sync_copy(
                x_lo_hbm_ref.at[pl.ds(t_half * tm_eff, tm_eff), :],
                x_lo_vmem,
            )
            pltpu.sync_copy(
                x_sc_hbm_ref.at[pl.ds(t_half * tm_eff, tm_eff), :],
                x_sc_vmem,
            )
            pltpu.sync_copy(
                cos_hbm_ref.at[pl.ds(t_half * tm_eff, tm_eff), :],
                cos_vmem,
            )
            pltpu.sync_copy(
                sin_hbm_ref.at[pl.ds(t_half * tm_eff, tm_eff), :],
                sin_vmem,
            )

        @pl.when(is_q)
        def _():
            q_slot = lax.rem(d_idx, num_q_slots)
            if num_q_slots < tp_deg:

                @pl.when(d_idx == num_q_slots)
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(0, 1)],
                        q_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                        q_local_sem,
                    ).wait()

                @pl.when(d_idx > num_q_slots)
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        q_ssems.at[t_half, q_slot],
                    ).wait()
            elif num_t_half > 1:

                @pl.when((t_half > 0) & (d_idx == 0))
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(0, 1)],
                        q_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                        q_local_sem_buf.at[t_half - 1],
                    ).wait()

                @pl.when((t_half > 0) & (d_idx > 0) & (d_idx < num_q_slots))
                def _():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        q_send_vmem.at[pl.ds(q_slot, 1)],
                        q_ssems.at[t_half - 1, q_slot],
                    ).wait()

            lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
            is_lo = lane < 64
            mask_lo = is_lo.astype(jnp.float32)
            mask_hi = 1.0 - mask_lo
            w_sc_vec = w_qg_sc_ref[0, :, :]

            row_sc = x_sc_vmem[:, :1]
            cos_tile = cos_vmem[...]
            sin_tile = sin_vmem[...]
            acc = jnp.dot(
                x_hi_vmem[...],
                w_qg_ref[0, :, :],
                preferred_element_type=jnp.float32,
            ) * (row_sc * w_sc_vec)
            for s in range(num_q_slices):
                c0 = s * 128
                c1 = c0 + 128
                q_pair = acc[:, c0:c1]
                q_norm = _dual_head_rmsnorm_128(
                    q_pair, is_lo, mask_lo, mask_hi, q_eff_scale, eps=1e-5
                )
                q_rot = _rope_128_vreg(
                    q_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                q_send_vmem[q_slot, :, c0:c1] = q_rot

            @pl.when(d_idx == 0)
            def _():
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(0, 1)],
                    q_recv_hbm_ref.at[pl.ds(me, 1), pl.ds(t_half * tm_eff, tm_eff), :],
                    q_local_sem,
                ).start()

            for d in range(1, tp_deg):

                @pl.when(d_idx == d)
                def _():
                    slot_d = d % num_q_slots
                    peer = lax.bitwise_xor(me, d)
                    pltpu.make_async_remote_copy(
                        src_ref=q_send_vmem.at[pl.ds(slot_d, 1)],
                        dst_ref=q_recv_hbm_ref.at[
                            pl.ds(me, 1), pl.ds(t_half * tm_eff, tm_eff), :
                        ],
                        send_sem=q_ssems.at[t_half, slot_d],
                        recv_sem=q_rsem,
                        device_id=(peer,),
                    ).start()

        @pl.when(~is_q)
        def _():
            g_rank = d_idx
            slot = lax.rem(g_rank, 2)

            @pl.when(g_rank >= 2)
            def _():
                pltpu.make_async_copy(
                    g_vmem.at[pl.ds(slot, 1), :, :].reshape(tm_eff, q_size),
                    g_out_hbm_ref.at[pl.ds(0, tm_eff), pl.ds(0, q_size)],
                    g_sems.at[t_half, slot],
                ).wait()

            if num_t_half > 1:

                @pl.when((t_half > 0) & (g_rank < 2))
                def _():
                    pltpu.make_async_copy(
                        g_vmem.at[pl.ds(slot, 1), :, :].reshape(tm_eff, q_size),
                        g_out_hbm_ref.at[pl.ds(0, tm_eff), pl.ds(0, q_size)],
                        g_sems.at[t_half - 1, slot],
                    ).wait()

                @pl.when((t_half > 0) & (g_rank == 0))
                def _():
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(0, 1)],
                        kv_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                        kv_local_sem_buf.at[t_half - 1],
                    ).wait()

                @pl.when((t_half > 0) & (g_rank > 0))
                def _():
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(g_rank, 1)],
                        kv_send_vmem.at[pl.ds(g_rank, 1)],
                        kv_ssems.at[t_half - 1, g_rank],
                    ).wait()

            w_sc_vec = w_qg_sc_ref[0, :, :]
            w_kv_sc_vec = w_kv_sc_ref[0, :, :]
            lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
            is_lo = lane < 64
            mask_lo = is_lo.astype(jnp.float32)
            mask_hi = 1.0 - mask_lo

            row_sc = x_sc_vmem[:, :1]
            cos_tile = cos_vmem[...]
            sin_tile = sin_vmem[...]
            x_hi_tile = x_hi_vmem[...]
            x_lo_tile = x_lo_vmem[...]
            acc_g = jnp.dot(
                x_hi_tile,
                w_qg_ref[0, :, :],
                preferred_element_type=jnp.float32,
            ) * (row_sc * w_sc_vec)
            g_vmem[slot, :, :] = acc_g.astype(jnp.bfloat16)

            # Hi+Lo FP8×FP8 KV GEMM (unclipped * 16.0 => 8-bit mantissa > BF16 accuracy!)
            acc_kv_hi = jnp.dot(
                x_hi_tile,
                w_kv_ref[0, :, :],
                preferred_element_type=jnp.float32,
            )
            acc_kv_lo = jnp.dot(
                x_lo_tile,
                w_kv_ref[0, :, :],
                preferred_element_type=jnp.float32,
            )
            acc_kv = (acc_kv_hi + (1.0 / 16.0) * acc_kv_lo) * (row_sc * w_kv_sc_vec)
            if h_kv_local == 2:
                k_pair = acc_kv[:, 0:128]
                v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, mask_lo, mask_hi, 1.0, eps=1e-5
                )
                k_rot = _rope_128_vreg(
                    k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode
                )
                kv_send_vmem[g_rank, :, 0:128] = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                kv_send_vmem[g_rank, :, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                kv_pair = acc_kv[:, 0:128]
                sq_lo = jnp.sum(kv_pair * kv_pair * mask_lo, axis=1, keepdims=True) * (
                    1.0 / 64.0
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (kv_pair * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                cos_kv = jnp.where(is_lo, cos_tile, 1.0)
                sin_kv = jnp.where(is_lo, sin_tile, 0.0)
                kv_rot = _rope_128_vreg(
                    kv_norm, cos_kv, sin_kv, lane, rope_mode=rope_mode
                )
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_send_vmem[g_rank, :, 0:128] = jnp.clip(
                    kv_rot.astype(jnp.float32) * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

            pltpu.make_async_copy(
                g_vmem.at[pl.ds(slot, 1), :, :].reshape(tm_eff, q_size),
                g_out_hbm_ref.at[
                    pl.ds(t_half * tm_eff, tm_eff),
                    pl.ds(g_rank * q_size, q_size),
                ],
                g_sems.at[t_half, slot],
            ).start()

            @pl.when(g_rank == 0)
            def _():
                pltpu.make_async_copy(
                    kv_send_vmem.at[pl.ds(0, 1)],
                    kv_recv_hbm_ref.at[pl.ds(me, 1), pl.ds(t_half * tm_eff, tm_eff), :],
                    kv_local_sem,
                ).start()

            for d in range(1, tp_deg):

                @pl.when(g_rank == d)
                def _():
                    peer = lax.bitwise_xor(me, d)
                    pltpu.make_async_remote_copy(
                        src_ref=kv_send_vmem.at[pl.ds(d, 1)],
                        dst_ref=kv_recv_hbm_ref.at[
                            pl.ds(me, 1), pl.ds(t_half * tm_eff, tm_eff), :
                        ],
                        send_sem=kv_ssems.at[t_half, d],
                        recv_sem=kv_rsem,
                        device_id=(peer,),
                    ).start()

        @pl.when((t_half == num_t_half - 1) & (step == two_tp_deg - 1))
        def _():
            for s in range(2):
                pltpu.make_async_copy(
                    g_vmem.at[pl.ds(s, 1), :, :].reshape(tm_eff, q_size),
                    g_out_hbm_ref.at[pl.ds(0, tm_eff), pl.ds(0, q_size)],
                    g_sems.at[num_t_half - 1, s],
                ).wait()
            if num_q_slots >= tp_deg:
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(0, 1)],
                    q_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                    q_local_sem_buf.at[num_t_half - 1],
                ).wait()
            tmpl_qr = pltpu.make_async_copy(
                q_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                q_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                q_rsem,
            )
            for _ in range((tp_deg - 1) * num_t_half):
                tmpl_qr.wait()
            start_s = 1 if num_q_slots == tp_deg else 0
            for s in range(start_s, num_q_slots):
                pltpu.make_async_copy(
                    q_send_vmem.at[pl.ds(s, 1)],
                    q_send_vmem.at[pl.ds(s, 1)],
                    q_ssems.at[num_t_half - 1, s],
                ).wait()

            pltpu.make_async_copy(
                kv_send_vmem.at[pl.ds(0, 1)],
                kv_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                kv_local_sem_buf.at[num_t_half - 1],
            ).wait()
            tmpl_kvr = pltpu.make_async_copy(
                kv_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                kv_recv_hbm_ref.at[pl.ds(0, 1), pl.ds(0, tm_eff), :],
                kv_rsem,
            )
            for _ in range((tp_deg - 1) * num_t_half):
                tmpl_kvr.wait()
            for d in range(1, tp_deg):
                pltpu.make_async_copy(
                    kv_send_vmem.at[pl.ds(d, 1)],
                    kv_send_vmem.at[pl.ds(d, 1)],
                    kv_ssems.at[num_t_half - 1, d],
                ).wait()

    return pl.pallas_call(
        _single_qkvg_a2a_kernel,
        grid=(num_t_half, two_tp_deg),
        in_specs=[
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec((1, k_dim, q_size), lambda t_half, step: (step, 0, 0)),
            pl.BlockSpec((1, 1, q_size), lambda t_half, step: (step, 0, 0)),
            pl.BlockSpec(
                (1, k_dim, two_kv_size), lambda t_half, step: (lax.div(step, 2), 0, 0)
            ),
            pl.BlockSpec(
                (1, 1, two_kv_size), lambda t_half, step: (lax.div(step, 2), 0, 0)
            ),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
            pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp_deg, t_shard, q_size), jnp.bfloat16),
            jax.ShapeDtypeStruct((t_shard, tp_deg * q_size), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp_deg, t_shard, two_kv_size), jnp.float8_e4m3fn),
        ],
        scratch_shapes=[
            pltpu.VMEM((tm_eff, k_dim), jnp.float8_e4m3fn),
            pltpu.VMEM((tm_eff, k_dim), jnp.float8_e4m3fn),
            pltpu.VMEM((tm_eff, 128), jnp.float32),
            pltpu.VMEM((tm_eff, 128), jnp.float32),
            pltpu.VMEM((tm_eff, 128), jnp.float32),
            pltpu.VMEM((num_q_slots, tm_eff, q_size), jnp.bfloat16),
            pltpu.VMEM((2, tm_eff, q_size), jnp.bfloat16),
            pltpu.VMEM((tp_deg, tm_eff, two_kv_size), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((num_t_half,)),
            pltpu.SemaphoreType.DMA((num_t_half, num_q_slots)),
            pltpu.SemaphoreType.DMA((num_t_half, 2)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((num_t_half,)),
            pltpu.SemaphoreType.DMA((num_t_half, tp_deg)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            collective_id=14 if tp_deg > 1 else None,
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
    )(
        x_hi_fp8_shard,
        x_lo_fp8_shard,
        x_sc_shard,
        w_q_then_g_xor_3d,
        w_q_then_g_xor_sc_3d,
        w_kv_xor_3d,
        w_kv_xor_sc_3d,
        cos_shard,
        sin_shard,
    )


def a1_v9_sp_single_kernel_staged_qkvg_a2a(
    stream_shard: jax.Array,
    norm_weight: jax.Array,
    w_q_then_g_xor_3d: jax.Array,
    w_q_then_g_xor_sc_3d: jax.Array,
    w_kv_xor_3d: jax.Array,
    w_kv_xor_sc_3d: jax.Array,
    cos_shard: jax.Array,
    sin_shard: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    h_q_local: int,
    h_kv_local: int,
    tp_axis: str = "tp",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    prenormed_hilo_tuple: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Variant A1-v9 (`a1_sp` Single-Kernel Staged Q+G+KV, #112 B.3): Fuses Q, Gate, and Hi+Lo KV + Async A2As into 1 kernel!"""
    t_shard = stream_shard.shape[0]
    tp_deg = w_kv_xor_3d.shape[0]
    t_total = t_shard * tp_deg
    q_size = h_q_local * HEAD_DIM
    kv_size = h_kv_local * HEAD_DIM

    if prenormed_hilo_tuple is not None:
        x_hi_fp8, x_lo_fp8, x_sc_shard = prenormed_hilo_tuple
    else:
        x_hi_fp8, x_lo_fp8, x_sc_shard = sp_input_layernorm_hilo_fp8(
            stream_shard, norm_weight
        )

    q_3d_recv, gate_out, kv_3d_recv = pallas_sp_single_kernel_staged_qkvg_a2a(
        x_hi_fp8,
        x_lo_fp8,
        x_sc_shard,
        w_q_then_g_xor_3d,
        w_q_then_g_xor_sc_3d,
        w_kv_xor_3d,
        w_kv_xor_sc_3d,
        cos_shard,
        sin_shard,
        h_q_local=h_q_local,
        h_kv_local=h_kv_local,
        tp_axis=tp_axis,
        k_scale=k_scale,
        v_scale=v_scale,
        fold_q_scale=fold_q_scale,
    )

    q_out = q_3d_recv.reshape(t_total, q_size)
    kv_packed = kv_3d_recv.reshape(t_total, 2 * kv_size)
    k_fp8, v_fp8, kv_cache_out = pack_kv_packed_to_seq_along_lane(
        kv_packed, kv_cache, page_indices, h_kv_local=h_kv_local
    )
    return q_out, gate_out, k_fp8, v_fp8, kv_cache_out


# -----------------------------------------------------------------------------
# Wave 6: Zero-Copy 2D Tiled A1 + Fused `kv_local` Strided-128 `s8` Pre-Quant
#         + Zero-Recompile Active-Token Tile Skip (`valid_tokens_1d`)
# -----------------------------------------------------------------------------
def pallas_quant_chunk0_s8_unsliced(
    x_full_bf16: jax.Array,
    inv_gain_2d: jax.Array,
    *,
    c0_rows: int,
    strided_128: bool = True,
    vmem_limit_mb: int = 16,
    _allow_pad: bool = True,
) -> jax.Array:
    """Quantizes `x_full_bf16[:c0_rows]` to `int8[c0_rows, k_dim + 128]` directly without slicing `x_full_bf16`."""
    if _allow_pad and c0_rows >= 704 and (c0_rows % 128 == 64 or c0_rows % 64 == 32):
        c_pad = ((c0_rows + 255) // 256) * 256
        x_in = (
            x_full_bf16
            if x_full_bf16.shape[0] >= c_pad
            else jnp.pad(x_full_bf16, ((0, c_pad - x_full_bf16.shape[0]), (0, 0)))
        )
        return pallas_quant_chunk0_s8_unsliced(
            x_in,
            inv_gain_2d,
            c0_rows=c_pad,
            strided_128=strided_128,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )[:c0_rows]
    _, k_dim = x_full_bf16.shape
    tm_q = next(t for t in (256, 128, 64, 32) if c0_rows % t == 0)

    def _q_kernel(x_ref, ig_ref, s8_out_ref):
        lane = lax.broadcasted_iota(jnp.int32, (tm_q, 128), 1)
        is_lo = lane < 64
        amax_128 = jnp.zeros((tm_q, 128), dtype=jnp.float32)
        s_step = 512 if (c0_rows >= 2048 and k_dim % 512 == 0 and vmem_limit_mb >= 24) else (256 if (k_dim % 256 == 0 and vmem_limit_mb >= 16) else 128)
        for c0 in range(0, k_dim, s_step):
            c1 = c0 + s_step
            xs_w = (x_ref[:, c0:c1] * ig_ref[:, c0:c1]).astype(jnp.float32)
            for off in range(0, s_step, 128):
                amax_128 = jnp.maximum(amax_128, jnp.abs(xs_w[:, off : off + 128]))
        if strided_128:
            g_amax = jnp.maximum(amax_128[:, :64], amax_128[:, 64:])
            g_sc = jnp.where(g_amax == 0.0, 0.0, g_amax * jnp.float32(1.0 / 127.0))
            inv_sc_64 = jnp.where(
                g_amax == 0.0, 0.0, jnp.float32(127.0) / jnp.maximum(g_amax, 1e-12)
            )
            inv_sc_128 = jnp.concatenate([inv_sc_64, inv_sc_64], axis=1)
            s_scaled = jnp.clip(g_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX)
            s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
            s_lo_f8 = jnp.clip(
                (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
                -FP8_MAX,
                FP8_MAX,
            ).astype(jnp.float8_e4m3fn)
            s_pack_f8 = jnp.concatenate([s_hi_f8, s_lo_f8], axis=1)
        else:
            row_amax = jnp.max(amax_128, axis=1, keepdims=True)
            row_sc = jnp.where(
                row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / 127.0)
            )
            inv_sc_128 = jnp.broadcast_to(
                jnp.where(
                    row_amax == 0.0,
                    0.0,
                    jnp.float32(127.0) / jnp.maximum(row_amax, 1e-12),
                ),
                (tm_q, 128),
            )
            s_scaled = jnp.clip(row_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX)
            s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
            s_lo_f8 = jnp.clip(
                (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
                -FP8_MAX,
                FP8_MAX,
            ).astype(jnp.float8_e4m3fn)
            s_pack_f8 = jnp.where(
                is_lo,
                jnp.broadcast_to(s_hi_f8, (tm_q, 128)),
                jnp.broadcast_to(s_lo_f8, (tm_q, 128)),
            )
        inv_sc_w = inv_sc_128 if s_step == 128 else jnp.tile(inv_sc_128, (1, s_step // 128))
        for c0 in range(0, k_dim, s_step):
            c1 = c0 + s_step
            xs_w = (x_ref[:, c0:c1] * ig_ref[:, c0:c1]).astype(jnp.float32)
            s8_out_ref[:, c0:c1] = jnp.rint(xs_w * inv_sc_w).astype(jnp.int8)
        s8_out_ref[:, k_dim : k_dim + 128] = lax.bitcast_convert_type(
            s_pack_f8, jnp.int8
        )

    return pl.pallas_call(
        _q_kernel,
        grid=(c0_rows // tm_q,),
        in_specs=[
            pl.BlockSpec((tm_q, k_dim), lambda i: (i, 0)),
            pl.BlockSpec((1, k_dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm_q, k_dim + 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((c0_rows, k_dim + 128), jnp.int8),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_mb * (1 << 20),
        ),
        name=f"pallas_quant_c0_{'s8str128' if strided_128 else 's8row'}_h{c0_rows}_tm{tm_q}",
    )(x_full_bf16, inv_gain_2d)


def pallas_sp_kv_local_bf16_fkvq(
    x_bf16_shard: jax.Array,
    w_kv_3d: jax.Array,
    w_kv_sc_3d: jax.Array,
    cos_2d: jax.Array,
    sin_2d: jax.Array,
    inv_gain_2d: jax.Array | None = None,
    *,
    quant_s8: bool = True,
    strided_128: bool = True,
    h_kv_local: int = 2,
    rpa_layout: bool = True,
    tp_axis: str = "model",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 128,
    vmem_limit_mb: int = 60,
    _allow_pad: bool = True,
) -> tuple[jax.Array, jax.Array | None]:
    """Single-pass local `BF16 × FP8` `KV` (`(tp_deg, t_shard, 1, 4, 128)`) + optional `s8` pre-quantization of `x_bf16_shard`."""
    assert h_kv_local == 2
    t_shard, k_dim = x_bf16_shard.shape
    tp_deg, _, two_kv_size = w_kv_3d.shape
    if vmem_limit_mb == 60 and tp_deg <= 8 and k_dim <= 8192 and tm >= 256:
        if not quant_s8 and t_shard >= 2048 and t_shard % 512 == 0:
            tm_eff = 512
        elif quant_s8 and t_shard >= 4096 and t_shard % 512 == 0:
            tm_eff = 512
        elif quant_s8 and t_shard == 3072:
            tm_eff = 384
        else:
            tm_eff = next(t for t in (256, 128, 64, 32) if t <= tm and t_shard % t == 0)
    else:
        tm_eff = next(t for t in (256, 128, 64, 32) if t <= tm and t_shard % t == 0)
    if (
        _allow_pad
        and vmem_limit_mb == 60
        and tp_deg <= 16
        and k_dim <= 8192
        and tm >= 128
        and tm_eff < 128
        and t_shard >= (224 if tp_deg == 16 else 352)
        and t_shard % 64 == 32
        and cos_2d.shape[0] == tp_deg * t_shard
        and sin_2d.shape[0] == tp_deg * t_shard
    ):
        t_pad = _pad32_chunk(t_shard, (128,))
        pad_rows = t_pad - t_shard
        cos_pad = jnp.pad(
            cos_2d.reshape(tp_deg, t_shard, 128), ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * t_pad, 128)
        sin_pad = jnp.pad(
            sin_2d.reshape(tp_deg, t_shard, 128), ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * t_pad, 128)
        kv_out, s8_out = pallas_sp_kv_local_bf16_fkvq(
            jnp.pad(x_bf16_shard, ((0, pad_rows), (0, 0))),
            w_kv_3d,
            w_kv_sc_3d,
            cos_pad,
            sin_pad,
            inv_gain_2d,
            quant_s8=quant_s8,
            strided_128=strided_128,
            h_kv_local=h_kv_local,
            rpa_layout=rpa_layout,
            tp_axis=tp_axis,
            k_scale=k_scale,
            v_scale=v_scale,
            rope_mode=rope_mode,
            tm=tm,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )
        return kv_out[:, :t_shard], (s8_out[:t_shard] if s8_out is not None else None)
    if vmem_limit_mb == 60 and tp_deg <= 8 and k_dim <= 8192:
        if quant_s8:
            eff_fkvq_vmem_mb = (
                48
                if tm_eff >= 512
                else (
                    44
                    if tm_eff == 384
                    else ((24 if t_shard <= 1024 else 28) if tm_eff <= 128 else 36)
                )
            )
        else:
            eff_fkvq_vmem_mb = 24 if tm_eff <= 128 else (40 if tm_eff >= 512 else 32)
    else:
        eff_fkvq_vmem_mb = vmem_limit_mb
    num_m_shard = t_shard // tm_eff
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale
    kv_cols = (1, 4, 128) if rpa_layout else (two_kv_size,)
    me_1d = pallas_axis_index_1d(tp_axis)

    def _kernel(*args):
        me_ref, x_ref, w_ref, w_sc_ref, cos_ref, sin_ref = args[:6]
        del me_ref
        if quant_s8:
            ig_ref, kv_out_ref, s8_out_ref = args[6], args[7], args[8]
        else:
            ig_ref, kv_out_ref, s8_out_ref = None, args[6], None

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0
        cos_tile, sin_tile = cos_ref[...], sin_ref[...]
        if rpa_layout:
            kv_u32 = kv_out_ref.bitcast(jnp.uint32)
        for r in range(tp_deg):
            acc_kv = (
                jnp.dot(x_ref[...], w_ref[r, :, :], preferred_element_type=jnp.float32)
                * w_sc_ref[r, :, :]
            )
            k_norm = _dual_head_rmsnorm_128(
                acc_kv[:, :128], is_lo, None, None, 1.0, eps=1e-5, vpu_1rsqrt=True
            )
            k_rot = _rope_128_vreg(
                k_norm, cos_tile, sin_tile, lane, rope_mode=rope_mode, even_mask=even_mask
            )
            k8 = jnp.clip(
                k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
            ).astype(jnp.float8_e4m3fn)
            v8 = jnp.clip(
                acc_kv[:, 128:256].astype(jnp.bfloat16).astype(jnp.float32)
                * inv_v_scale,
                -FP8_MAX,
                FP8_MAX,
            ).astype(jnp.float8_e4m3fn)
            if rpa_layout:
                kv_u32.at[r].reshape(tm_eff, 128)[...] = _f8_code_u32_fast(k8) | (
                    _f8_code_u32_fast(v8) << 8
                )
            else:
                kv_out_ref[r, :, 0:128] = k8
                kv_out_ref[r, :, 128:256] = v8

        if quant_s8:
            amax_128 = jnp.zeros((tm_eff, 128), dtype=jnp.float32)
            s_step = 512 if (k_dim % 512 == 0 and eff_fkvq_vmem_mb >= 24) else 128
            for c0 in range(0, k_dim, s_step):
                c1 = c0 + s_step
                xs_w = (x_ref[:, c0:c1] * ig_ref[:, c0:c1]).astype(jnp.float32)
                for off in range(0, s_step, 128):
                    amax_128 = jnp.maximum(amax_128, jnp.abs(xs_w[:, off : off + 128]))
            if strided_128:
                g_amax = jnp.maximum(amax_128[:, :64], amax_128[:, 64:])
                g_sc = jnp.where(g_amax == 0.0, 0.0, g_amax * jnp.float32(1.0 / 127.0))
                inv_sc_64 = jnp.where(
                    g_amax == 0.0, 0.0, jnp.float32(127.0) / jnp.maximum(g_amax, 1e-12)
                )
                inv_sc_128 = jnp.concatenate([inv_sc_64, inv_sc_64], axis=1)
                s_scaled = jnp.clip(g_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX)
                s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
                s_lo_f8 = jnp.clip(
                    (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
                    -FP8_MAX,
                    FP8_MAX,
                ).astype(jnp.float8_e4m3fn)
                s_pack_f8 = jnp.concatenate([s_hi_f8, s_lo_f8], axis=1)
            else:
                row_amax = jnp.max(amax_128, axis=1, keepdims=True)
                row_sc = jnp.where(
                    row_amax == 0.0, 0.0, row_amax * jnp.float32(1.0 / 127.0)
                )
                inv_sc_128 = jnp.broadcast_to(
                    jnp.where(
                        row_amax == 0.0,
                        0.0,
                        jnp.float32(127.0) / jnp.maximum(row_amax, 1e-12),
                    ),
                    (tm_eff, 128),
                )
                s_scaled = jnp.clip(
                    row_sc * jnp.float32(S8_SCALE_PACK_MUL), 0.0, FP8_MAX
                )
                s_hi_f8 = s_scaled.astype(jnp.float8_e4m3fn)
                s_lo_f8 = jnp.clip(
                    (s_scaled - s_hi_f8.astype(jnp.float32)) * jnp.float32(16.0),
                    -FP8_MAX,
                    FP8_MAX,
                ).astype(jnp.float8_e4m3fn)
                s_pack_f8 = jnp.where(
                    is_lo,
                    jnp.broadcast_to(s_hi_f8, (tm_eff, 128)),
                    jnp.broadcast_to(s_lo_f8, (tm_eff, 128)),
                )
            inv_sc_w = inv_sc_128 if s_step == 128 else jnp.tile(inv_sc_128, (1, s_step // 128))
            for c0 in range(0, k_dim, s_step):
                c1 = c0 + s_step
                xs_w = (x_ref[:, c0:c1] * ig_ref[:, c0:c1]).astype(jnp.float32)
                s8_out_ref[:, c0:c1] = jnp.rint(xs_w * inv_sc_w).astype(jnp.int8)
            s8_out_ref[:, k_dim : k_dim + 128] = lax.bitcast_convert_type(
                s_pack_f8, jnp.int8
            )

    kv_spec = (
        pl.BlockSpec((tp_deg, tm_eff, 1, 4, 128), lambda i, me_r: (0, i, 0, 0, 0))
        if rpa_layout
        else pl.BlockSpec((tp_deg, tm_eff, two_kv_size), lambda i, me_r: (0, i, 0))
    )
    in_specs = [
        pl.BlockSpec((tm_eff, k_dim), lambda i, me_r: (i, 0)),
        pl.BlockSpec((tp_deg, k_dim, two_kv_size), lambda i, me_r: (0, 0, 0)),
        pl.BlockSpec((tp_deg, 1, two_kv_size), lambda i, me_r: (0, 0, 0)),
        pl.BlockSpec((tm_eff, 128), lambda i, me_r: (me_r[0] * num_m_shard + i, 0)),
        pl.BlockSpec((tm_eff, 128), lambda i, me_r: (me_r[0] * num_m_shard + i, 0)),
    ]
    call_args = [x_bf16_shard, w_kv_3d, w_kv_sc_3d, cos_2d, sin_2d]
    if quant_s8:
        assert inv_gain_2d is not None
        in_specs.append(pl.BlockSpec((1, k_dim), lambda i, me_r: (0, 0)))
        call_args.append(inv_gain_2d)
        out_specs = (
            kv_spec,
            pl.BlockSpec((tm_eff, k_dim + 128), lambda i, me_r: (i, 0)),
        )
        out_shape = (
            jax.ShapeDtypeStruct((tp_deg, t_shard, *kv_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((t_shard, k_dim + 128), jnp.int8),
        )
        name = (
            f"pallas_sp_kv_local_bf16_fkvq_{'s8str128' if strided_128 else 's8row'}"
            + ("_rpal" if rpa_layout else "")
        )
    else:
        out_specs = kv_spec
        out_shape = jax.ShapeDtypeStruct((tp_deg, t_shard, *kv_cols), jnp.float8_e4m3fn)
        name = "pallas_sp_kv_local_bf16_zc" + ("_rpal" if rpa_layout else "")

    res = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_m_shard,),
            in_specs=in_specs,
            out_specs=out_specs,
        ),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=eff_fkvq_vmem_mb * (1 << 20),
        ),
        name=name,
    )(me_1d, *call_args)
    return res if quant_s8 else (res, None)


def pallas_a1_qg_1way_fkv_zc(
    ag_2d: jax.Array,
    gain_2d: jax.Array | None,
    wqg_fp8: jax.Array,
    wqg_scale_2d: jax.Array,
    cos_2d: jax.Array,
    sin_2d: jax.Array,
    outs: tuple[jax.Array, jax.Array] | None,
    *,
    kv_local: jax.Array | None = None,
    s8_packed: bool = True,
    strided_128: bool = True,
    valid_tokens_1d: jax.Array | None = None,
    tp_deg: int = 8,
    t_shard: int,
    row_off: int,
    h_q_local: int,
    rpa_layout: bool = True,
    mode: str = "remote",
    tp_axis: str = "model",
    fold_q_scale: bool = False,
    k_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 64,
    _allow_pad: bool = True,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array | None]:
    """Zero-copy 1-Way `Q + Gate` kernel: 2D `ag_2d` (`tiled=True`), unsliced 2D `cos_2d`/`sin_2d`, unreshaped `kv_local`, and SMEM `valid_tokens_1d` skip."""
    h_sub = ag_2d.shape[0] // (1 if mode == "local" else tp_deg)
    in_cols = ag_2d.shape[1]
    k_dim = in_cols - 128 if s8_packed else in_cols
    _, n_dim = wqg_fp8.shape
    q_size = h_q_local * HEAD_DIM
    num_q_slices = q_size // 128
    fuse_kv = kv_local is not None
    use_tp16_qg_h768 = bool(
        vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and tp_deg == 16
        and h_q_local <= 8
        and h_sub == 768
        and mode == "all"
        and row_off == 0
    )
    use_tp16_qg_big = bool(
        vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and tp_deg == 16
        and h_q_local <= 8
        and h_sub in (640, 896, 1280)
        and (
            (mode == "all" and row_off == 0 and h_sub in (640, 896, 1280))
            or (mode == "remote" and row_off == h_sub and (s8_packed or not fuse_kv or h_sub == 640))
            or (mode == "local" and row_off == 0 and s8_packed and not fuse_kv and h_sub in (640, 896) and t_shard % (320 if h_sub == 640 else 448) == 0)
        )
    )
    use_tp8_qg_big = bool(
        vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and tp_deg == 8
        and h_sub in (640, 896, 1280)
        and (
            (mode == "all" and row_off == 0 and h_sub in (640, 896, 1280))
            or (mode == "remote" and row_off == h_sub)
            or (mode == "local" and row_off == 0 and h_sub in (640, 896) and t_shard % (320 if h_sub == 640 else 448) == 0)
        )
    )
    if use_tp16_qg_h768:
        tm_req = 768
    elif use_tp16_qg_big:
        tm_req = 640 if h_sub in (640, 1280) else 448
    elif use_tp8_qg_big:
        tm_req = 640 if h_sub in (640, 1280) else 448
    else:
        tm_req = (
            512
            if (
                vmem_limit_mb >= 64
                and k_dim <= 8192
                and n_dim <= 2048
                and (
                    (tp_deg == 16 and h_q_local <= 8 and h_sub >= 384 and (
                        (h_sub % 512 == 0 and row_off % 512 == 0)
                        or ((s8_packed or mode == "all" or (mode == "remote" and h_sub in (384, 768))) and h_sub % 384 == 0 and row_off % 384 == 0)
                    ))
                    or (tp_deg == 8 and (
                        (h_sub >= 512 and h_sub % 512 == 0 and row_off % 512 == 0)
                        or (h_sub % 384 == 0 and row_off % 384 == 0)
                    ))
                )
            )
            else tm
        )
    tm_eff = (
        tm_req
        if (use_tp16_qg_h768 or use_tp16_qg_big or use_tp8_qg_big)
        else next(
            t for t in (512, 384, 256, 128, 64, 32)
            if t <= tm_req and h_sub % t == 0 and row_off % t == 0 and t_shard % t == 0
        )
    )
    _qg1_slice_rope = False
    if (
        vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and row_off % 8 == 0
        and h_sub >= 128
        and tm_eff < 768
        and (tp_deg == 8 or s8_packed or mode != "local")
        and not (use_tp16_qg_h768 or use_tp16_qg_big or use_tp8_qg_big)
    ):
        _qg1_cands = (896, 832, 768, 640, 512, 448, 416, 384, 320, 256, 208, 192, 160, 128)
        _qg1_pick = next((t for t in _qg1_cands if t > tm_eff and h_sub % t == 0), None)
        if _qg1_pick is not None:
            tm_eff = _qg1_pick
            _qg1_slice_rope = True
    if (
        _allow_pad
        and vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and valid_tokens_1d is None
        and mode in ("all", "remote")
        and row_off >= 0
        and row_off + h_sub <= t_shard
        and tm_eff < 128
        and h_sub >= 288
        and (h_sub % 64 == 32 or (not s8_packed and h_sub % 128 == 64))
    ):
        _qg1_divs = (896, 768, 640, 512, 448, 384, 320, 256)
        c_pad = (
            _pad32_chunk(h_sub, (128, 192))
            if h_sub % 64 == 32
            else _next_chunk_pad(h_sub, _qg1_divs)
        )
        pad_rows = c_pad - h_sub
        ag_pad = jnp.pad(
            ag_2d.reshape(tp_deg, h_sub, in_cols), ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, in_cols)
        if cos_2d.shape[0] == tp_deg * h_sub:
            cos_3s = cos_2d.reshape(tp_deg, h_sub, 128)
            sin_3s = sin_2d.reshape(tp_deg, h_sub, 128)
        else:
            cos_3s = cos_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :]
            sin_3s = sin_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :]
        cos_pad = jnp.pad(
            cos_3s, ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, 128)
        sin_pad = jnp.pad(
            sin_3s, ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, 128)
        (q_p, g_p), kv_out = pallas_a1_qg_1way_fkv_zc(
            ag_pad,
            gain_2d,
            wqg_fp8,
            wqg_scale_2d,
            cos_pad,
            sin_pad,
            None,
            kv_local=kv_local,
            s8_packed=s8_packed,
            strided_128=strided_128,
            valid_tokens_1d=None,
            tp_deg=tp_deg,
            t_shard=c_pad,
            row_off=0,
            h_q_local=h_q_local,
            rpa_layout=rpa_layout,
            mode=mode,
            tp_axis=tp_axis,
            fold_q_scale=fold_q_scale,
            k_scale=k_scale,
            rope_mode=rope_mode,
            tm=tm,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )
        q_cols = (h_q_local // 2, 2, 128) if rpa_layout else (q_size,)
        q_h = q_p.reshape(tp_deg, c_pad, *q_cols)[:, :h_sub]
        g_h = g_p.reshape(tp_deg, c_pad, q_size)[:, :h_sub]
        if outs is not None:
            outs_3d = tuple(o.reshape(tp_deg, t_shard, *o.shape[1:]) for o in outs[:2])
            q_s, g_s = _scatter_a1_outs(
                outs_3d, (q_h, g_h), row_off, h_sub, mode, tp_deg, tp_axis
            )
            return (
                (
                    q_s.reshape(tp_deg * t_shard, *q_cols),
                    g_s.reshape(tp_deg * t_shard, q_size),
                ),
                kv_out,
            )
        if row_off != 0 or h_sub != t_shard:
            pad_after = t_shard - row_off - h_sub
            q_h = jnp.pad(
                q_h, ((0, 0), (row_off, pad_after)) + ((0, 0),) * (q_h.ndim - 2)
            )
            g_h = jnp.pad(g_h, ((0, 0), (row_off, pad_after), (0, 0)))
        return (
            (
                q_h.reshape(tp_deg * t_shard, *q_cols),
                g_h.reshape(tp_deg * t_shard, q_size),
            ),
            kv_out,
        )
    if _qg1_slice_rope and (row_off % tm_eff != 0 or t_shard % tm_eff != 0):
        cos_2d = cos_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :].reshape(
            tp_deg * h_sub, 128
        )
        sin_2d = sin_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :].reshape(
            tp_deg * h_sub, 128
        )
        num_m = h_sub // tm_eff
        num_m_shard = num_m
        off_blk = 0
    else:
        num_m = h_sub // tm_eff
        num_m_shard = t_shard // tm_eff
        off_blk = row_off // tm_eff
    n_ranks = 1 if mode == "local" else (tp_deg - 1 if mode == "remote" else tp_deg)
    total_steps = n_ranks * num_m
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    q_cols = (h_q_local // 2, 2, 128) if rpa_layout else (q_size,)
    has_gain = gain_2d is not None
    has_skip = valid_tokens_1d is not None
    use_pref = (mode != "all") or has_skip
    sm_qg = (
        tm_eff
        if tm_eff <= 256
        else {896: 224, 832: 208, 768: 256, 640: 160, 512: 256, 448: 224, 416: 208, 384: 192, 320: 160}.get(tm_eff, 128)
    )
    if (
        s8_packed
        and k_dim % 1024 == 0
        and vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and sm_qg >= 128
        and ((tp_deg == 16 and h_q_local <= 8) or tp_deg == 8)
    ):
        strip_k = 1024
    elif (
        s8_packed
        and k_dim % 512 == 0
        and vmem_limit_mb >= 64
        and k_dim <= 8192
        and n_dim <= 2048
        and sm_qg >= 128
        and ((tp_deg == 16 and h_q_local <= 8) or tp_deg == 8)
    ):
        strip_k = 512
    else:
        strip_k = 256 if sm_qg >= 256 else 512
    eff_qg1_vmem_mb = vmem_limit_mb
    if vmem_limit_mb >= 64 and k_dim <= 8192 and n_dim <= 2048:
        if tp_deg == 16 and h_q_local <= 8:
            if use_tp16_qg_h768:
                eff_qg1_vmem_mb = 48
            elif use_tp16_qg_big:
                eff_qg1_vmem_mb = 48 if (h_sub == 1280 and s8_packed and fuse_kv) else (44 if ((h_sub == 1280 and (s8_packed or fuse_kv)) or (h_sub == 640 and fuse_kv and s8_packed)) else (40 if (h_sub == 1280 or (not s8_packed and fuse_kv) or (s8_packed and tm_eff in (448, 640))) else 36))
            elif not s8_packed and tm_eff == 512:
                eff_qg1_vmem_mb = 40 if (fuse_kv and mode in ("remote", "local")) else (32 if h_sub == 512 else 36)
            elif tm_eff == 512:
                eff_qg1_vmem_mb = 40
            elif tm_eff == 384:
                eff_qg1_vmem_mb = 40 if (strip_k == 1024 or (mode == "remote" and h_sub == 768)) else 36
            elif tm_eff == 192:
                eff_qg1_vmem_mb = 36
            elif mode == "all" and s8_packed and h_sub == 128:
                eff_qg1_vmem_mb = 24
            elif h_sub in (256, 512, 768) or not s8_packed or _qg1_slice_rope:
                eff_qg1_vmem_mb = 40 if tm_eff >= 256 else 32
        elif tp_deg == 8:
            if use_tp8_qg_big:
                eff_qg1_vmem_mb = 52 if (mode == "all" and s8_packed and fuse_kv and h_sub == 1280) else (48 if ((mode == "all" and not s8_packed and fuse_kv and h_sub == 1280) or (mode == "remote" and s8_packed and fuse_kv and h_sub in (896, 1280))) else (44 if (fuse_kv or (mode in ("remote", "local", "all") and h_sub == 896) or h_sub == 1280) else 40))
            elif mode == "remote" and s8_packed and fuse_kv and h_sub == 768 and tm_eff == 384:
                eff_qg1_vmem_mb = 40
            elif tm_eff == 512:
                eff_qg1_vmem_mb = 44 if (s8_packed or fuse_kv) else 36
            elif tm_eff in (320, 384):
                eff_qg1_vmem_mb = 48 if (_qg1_slice_rope and s8_packed) else (44 if (strip_k == 1024 or (not s8_packed and (fuse_kv or mode in ("all", "remote")))) else 40)
            elif tm_eff == 256 and (_qg1_slice_rope or h_sub == 256):
                eff_qg1_vmem_mb = 44 if (_qg1_slice_rope and s8_packed) else (40 if _qg1_slice_rope else 32)
            elif tm_eff == 192:
                eff_qg1_vmem_mb = 40 if s8_packed else 36
            elif _qg1_slice_rope and tm_eff == 128:
                eff_qg1_vmem_mb = 32
    if tp_deg == 8 and ag_2d.dtype == jnp.bfloat16 and vmem_limit_mb >= 64 and k_dim <= 8192 and n_dim <= 2048:
        eff_qg1_vmem_mb = 48 if tm_eff >= 640 else (44 if tm_eff >= 384 else 36)

    def _run(*args):
        idx = 0
        pref_ref = args[idx] if use_pref else None
        idx += 1 if use_pref else 0
        x_ref = args[idx]
        idx += 1
        gain_ref = args[idx] if has_gain else None
        idx += 1 if has_gain else 0
        w_ref, w_sc_ref, cos_ref, sin_ref = args[idx : idx + 4]
        idx += 4
        idx += 2 if outs is not None else 0
        kv_src_ref = args[idx] if fuse_kv else None
        idx += 1 if fuse_kv else 0
        q_out_hbm, g_out_hbm = args[idx : idx + 2]
        idx += 2
        kv_dst_hbm = args[idx] if fuse_kv else None
        idx += 1 if fuse_kv else 0
        x_bf16_vmem = args[idx] if s8_packed else None
        idx += 1 if s8_packed else 0
        q_vmem, g_vmem, q_sems, g_sems = args[idx : idx + 4]
        idx += 4
        kv_sems = args[idx] if fuse_kv else None

        step = pl.program_id(0)
        r_idx = lax.div(step, num_m)
        m = lax.rem(step, num_m)
        slot = lax.rem(step, 2)
        dst_r = (
            r_idx
            if mode == "all"
            else (pref_ref[0] if mode == "local" else pref_ref[r_idx])
        )
        me_id = lax.axis_index(tp_axis)

        if fuse_kv:

            @pl.when(step == 0)
            def _start_kv_a2a():
                if tp_deg > 1:
                    barrier = pltpu.get_barrier_semaphore()
                    for d in range(1, tp_deg):
                        pl.semaphore_signal(
                            barrier, device_id={tp_axis: lax.rem(me_id + d, tp_deg)}
                        )
                    pl.semaphore_wait(barrier, tp_deg - 1)
                pltpu.make_async_copy(
                    kv_src_ref.at[pl.ds(me_id, 1)],
                    kv_dst_hbm.at[pl.ds(me_id, 1)],
                    kv_sems.at[0],
                ).start()
                for d in range(1, tp_deg):
                    peer_d = lax.rem(me_id + d, tp_deg)
                    pltpu.make_async_remote_copy(
                        src_ref=kv_src_ref.at[pl.ds(peer_d, 1)],
                        dst_ref=kv_dst_hbm.at[pl.ds(me_id, 1)],
                        send_sem=kv_sems.at[1],
                        recv_sem=kv_sems.at[0],
                        device_id={tp_axis: peer_d},
                    ).start()

        @pl.when(step >= 2)
        def _():
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(0, tm_eff)],
                q_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(0, tm_eff)],
                g_sems.at[slot],
            ).wait()

        def _compute_and_dma():
            lane = lax.broadcasted_iota(jnp.int32, (sm_qg, 128), 1)
            is_lo = lane < 64
            even_mask = (lane & 1) == 0
            if rpa_layout:
                k_mask_lo_u = jnp.where(
                    is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000)
                )
                k_mask_hi_u = jnp.where(
                    is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF)
                )
                q_words = (
                    q_vmem.bitcast(jnp.uint32)
                    .at[slot]
                    .reshape(tm_eff * num_q_slices, 128)
                )
            dst_row = dst_r * t_shard + row_off + m * tm_eff
            for m0 in range(0, tm_eff, sm_qg):
                m1 = m0 + sm_qg
                if s8_packed:
                    s_pack_f8 = lax.bitcast_convert_type(
                        x_ref[m0:m1, k_dim : k_dim + 128], jnp.float8_e4m3fn
                    )
                    if strided_128:
                        sc_64 = (
                            (
                                s_pack_f8[:, :64].astype(jnp.float32)
                                + s_pack_f8[:, 64:].astype(jnp.float32)
                                * jnp.float32(1.0 / 16.0)
                            )
                            * jnp.float32(S8_SCALE_UNPACK_MUL)
                        ).astype(jnp.bfloat16)
                        sc_strip = jnp.tile(
                            jnp.concatenate([sc_64, sc_64], axis=1), (1, strip_k // 128)
                        )
                    else:
                        sc_strip = (
                            (
                                s_pack_f8[:, 0:1].astype(jnp.float32)
                                + s_pack_f8[:, 64:65].astype(jnp.float32)
                                * jnp.float32(1.0 / 16.0)
                            )
                            * jnp.float32(S8_SCALE_UNPACK_MUL)
                        ).astype(jnp.bfloat16)
                    for c_blk in range(k_dim // strip_k):
                        c0, c1 = c_blk * strip_k, (c_blk + 1) * strip_k
                        deq = x_ref[m0:m1, c0:c1].astype(jnp.bfloat16) * sc_strip
                        x_bf16_vmem[:, c0:c1] = (
                            deq * gain_ref[:, c0:c1] if has_gain else deq
                        )
                    lhs_dot = x_bf16_vmem[...]
                else:
                    lhs_dot = x_ref[m0:m1, :]

                acc = (
                    jnp.dot(lhs_dot, w_ref[:, :], preferred_element_type=jnp.float32)
                    * w_sc_ref[:, :]
                )
                g_vmem[slot, m0:m1, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
                cos_m = cos_ref[m0:m1, :]
                sin_m = sin_ref[m0:m1, :]
                for s in range(num_q_slices):
                    c0, c1 = s * 128, (s + 1) * 128
                    q_norm = _dual_head_rmsnorm_128(
                        acc[:, c0:c1],
                        is_lo,
                        None,
                        None,
                        q_eff_scale,
                        eps=1e-5,
                        vpu_1rsqrt=True,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm,
                        cos_m,
                        sin_m,
                        lane,
                        rope_mode=rope_mode,
                        even_mask=even_mask,
                    )
                    if rpa_layout:
                        q_words[
                            pl.ds(m0 * num_q_slices + s, sm_qg, stride=num_q_slices)
                        ] = _rpa_q_word_u32(
                            q_rot, is_lo, k_mask_lo_u if s < num_q_slices // 2 else k_mask_hi_u
                        )
                    else:
                        q_vmem[slot, m0:m1, c0:c1] = q_rot
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(dst_row, tm_eff)],
                g_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(dst_row, tm_eff)],
                q_sems.at[slot],
            ).start()

        if has_skip:
            vtok_idx = 0 if mode == "all" else (1 if mode == "local" else tp_deg - 1)
            valid_tok = pref_ref[vtok_idx]
            dst_row = dst_r * t_shard + row_off + m * tm_eff

            @pl.when(dst_row < valid_tok)
            def _():
                _compute_and_dma()

            @pl.when(dst_row >= valid_tok)
            def _():
                g_vmem[slot, :, :] = jnp.zeros((tm_eff, q_size), jnp.bfloat16)
                q_vmem[slot] = jnp.zeros_like(q_vmem[slot])
                pltpu.make_async_copy(
                    g_vmem.at[slot],
                    g_out_hbm.at[pl.ds(dst_row, tm_eff)],
                    g_sems.at[slot],
                ).start()
                pltpu.make_async_copy(
                    q_vmem.at[slot],
                    q_out_hbm.at[pl.ds(dst_row, tm_eff)],
                    q_sems.at[slot],
                ).start()
        else:
            _compute_and_dma()

        @pl.when(step == total_steps - 1)
        def _():
            for s_i in range(min(2, total_steps)):
                pltpu.make_async_copy(
                    q_vmem.at[s_i],
                    q_out_hbm.at[pl.ds(0, tm_eff)],
                    q_sems.at[s_i],
                ).wait()
                pltpu.make_async_copy(
                    g_vmem.at[s_i],
                    g_out_hbm.at[pl.ds(0, tm_eff)],
                    g_sems.at[s_i],
                ).wait()
            if fuse_kv:
                tmpl_r = pltpu.make_async_copy(
                    kv_dst_hbm.at[pl.ds(0, 1)],
                    kv_dst_hbm.at[pl.ds(0, 1)],
                    kv_sems.at[0],
                )
                for _ in range(tp_deg):
                    tmpl_r.wait()
                tmpl_s = pltpu.make_async_copy(
                    kv_src_ref.at[pl.ds(0, 1)],
                    kv_src_ref.at[pl.ds(0, 1)],
                    kv_sems.at[1],
                )
                for _ in range(tp_deg - 1):
                    tmpl_s.wait()

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    if not use_pref:
        in_specs = [pl.BlockSpec((tm_eff, in_cols), lambda step: (step, 0))]
        if has_gain:
            in_specs.append(pl.BlockSpec((1, k_dim), lambda step: (0, 0)))
        in_specs += [
            pl.BlockSpec((k_dim, n_dim), lambda step: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step: (0, 0)),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]
    else:
        r_fn = (
            (lambda step, pref: lax.div(step, num_m))
            if mode == "all"
            else (
                (lambda step, pref: pref[0])
                if mode == "local"
                else (lambda step, pref: pref[lax.div(step, num_m)])
            )
        )
        x_blk_fn = (
            (lambda step, pref: step)
            if mode in ("all", "local")
            else (
                lambda step, pref: (
                    pref[lax.div(step, num_m)] * num_m + lax.rem(step, num_m)
                )
            )
        )
        in_specs = [
            pl.BlockSpec(
                (tm_eff, in_cols), lambda step, pref: (x_blk_fn(step, pref), 0)
            )
        ]
        if has_gain:
            in_specs.append(pl.BlockSpec((1, k_dim), lambda step, pref: (0, 0)))
        in_specs += [
            pl.BlockSpec((k_dim, n_dim), lambda step, pref: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step, pref: (0, 0)),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step, pref: (
                    r_fn(step, pref) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step, pref: (
                    r_fn(step, pref) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]

    call_args = (
        [ag_2d]
        + ([gain_2d] if has_gain else [])
        + [wqg_fp8, wqg_scale_2d, cos_2d, sin_2d]
    )
    aliases: dict[int, int] = {}
    if outs is not None:
        base_idx = (1 if use_pref else 0) + len(call_args)
        aliases = {base_idx: 0, base_idx + 1: 1}
        in_specs += [hbm_spec, hbm_spec]
        call_args += [outs[0], outs[1]]
    if fuse_kv:
        in_specs.append(any_spec)
        call_args.append(kv_local)

    out_specs = [hbm_spec, hbm_spec] + ([any_spec] if fuse_kv else [])
    out_shapes = [
        pltpu.HBM((tp_deg * t_shard, *q_cols), jnp.bfloat16),
        pltpu.HBM((tp_deg * t_shard, q_size), jnp.bfloat16),
    ] + ([jax.ShapeDtypeStruct(kv_local.shape, kv_local.dtype)] if fuse_kv else [])
    scratches = (
        ([pltpu.VMEM((sm_qg, k_dim), jnp.bfloat16)] if s8_packed else [])
        + [
            pltpu.VMEM((2, tm_eff, *q_cols), jnp.bfloat16),
            pltpu.VMEM((2, tm_eff, q_size), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ]
        + ([pltpu.SemaphoreType.DMA((2,))] if fuse_kv else [])
    )
    tag = (
        ("s8str128" if strided_128 else "s8row")
        if s8_packed
        else ("fp8" if ag_2d.dtype == jnp.float8_e4m3fn else "bf16")
    )
    name = (
        f"pallas_a1_zc_{tag}_{mode}_off{row_off}_h{h_sub}_tm{tm_eff}"
        + (f"_sm{sm_qg}" if sm_qg != tm_eff else "")
        + ("_fkv" if fuse_kv else "")
        + ("_skip" if has_skip else "")
    )
    cp = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        collective_id=19 if (fuse_kv and tp_deg > 1) else None,
        vmem_limit_bytes=eff_qg1_vmem_mb * (1 << 20),
    )

    if not use_pref:
        res = pl.pallas_call(
            _run,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shapes,
            scratch_shapes=scratches,
            input_output_aliases=aliases,
            compiler_params=cp,
            name=name,
        )(*call_args)
    else:
        me_1d = pallas_axis_index_1d(tp_axis)
        me = me_1d[0]
        if mode == "all":
            pref = valid_tokens_1d.reshape(1).astype(jnp.int32)
        elif mode == "local":
            pref = (
                jnp.concatenate(
                    [me_1d, valid_tokens_1d.reshape(1).astype(jnp.int32)]
                )
                if has_skip
                else me_1d
            )
        else:
            idx_arr = jnp.arange(tp_deg - 1, dtype=jnp.int32)
            peers = jnp.where(idx_arr < me, idx_arr, idx_arr + 1)
            pref = (
                jnp.concatenate([peers, valid_tokens_1d.reshape(1).astype(jnp.int32)])
                if has_skip
                else peers
            )
        res = pl.pallas_call(
            _run,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(total_steps,),
                in_specs=in_specs,
                out_specs=out_specs,
                scratch_shapes=scratches,
            ),
            out_shape=out_shapes,
            input_output_aliases=aliases,
            compiler_params=cp,
            name=name,
        )(pref, *call_args)
    return ((res[0], res[1]), res[2]) if fuse_kv else ((res[0], res[1]), None)


def _pad_a1_inputs(
    pad_rows: int,
    x_fp8: jax.Array,
    cos_own: jax.Array | None,
    sin_own: jax.Array | None,
    use_rope: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Zero-pads `[c_k, ...]` A1 inputs along the token axis for prime-divisor alignment."""
    x_pad = jnp.pad(x_fp8, ((0, pad_rows), (0, 0)))
    cs_pad = jnp.pad(cos_own, ((0, pad_rows), (0, 0))) if use_rope else None
    sn_pad = jnp.pad(sin_own, ((0, pad_rows), (0, 0))) if use_rope else None
    return x_pad, cs_pad, sn_pad


def _find_prime_pad(
    c_k: int,
    divs: tuple[int, ...],
    *,
    max_pad: int = 768,
) -> int | None:
    """Returns smallest `c_pad > c_k` (128-aligned, `pad <= min(max_pad, c_k // 6)`) divisible by any `d in divs`."""
    limit = min(max_pad, c_k // 6)
    divs_hi = tuple(d for d in divs if d > 1024)
    if divs_hi:
        hi_limit = min(limit, 384)
        for pad in range(128, hi_limit + 1, 128):
            c_pad = c_k + pad
            if any(c_pad % d == 0 for d in divs_hi):
                return c_pad
    for pad in range(128, limit + 1, 128):
        c_pad = c_k + pad
        if any(c_pad % d == 0 for d in divs):
            return c_pad
    return None


def _next_chunk_pad(h_sub: int, divs: tuple[int, ...]) -> int:
    """Returns padded per-rank row count for `%128 == 64` chunk alignment."""
    if h_sub <= 2624 or any((h_sub + 64) % d == 0 for d in divs):
        return h_sub + 64
    return _find_prime_pad(h_sub - 64, divs) or (h_sub + 64)


def _pad32_chunk(h_sub: int, divs: tuple[int, ...]) -> int:
    """Returns smallest multiple `>= h_sub` of any `d in divs` for `%64 == 32` alignment."""
    return min(((h_sub + d - 1) // d) * d for d in divs)


def pallas_a1_chunk_1way_zc(
    ag_2d: jax.Array,
    wqkvg_fp8: jax.Array,
    wqkvg_scale_2d: jax.Array,
    cos_2d: jax.Array,
    sin_2d: jax.Array,
    outs: tuple[jax.Array, jax.Array, jax.Array] | None,
    *,
    valid_tokens_1d: jax.Array | None = None,
    tp_deg: int = 8,
    t_shard: int,
    row_off: int,
    h_q_local: int,
    h_kv_local: int,
    rpa_layout: bool = True,
    fold_q_scale: bool = False,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    tm: int = 256,
    vmem_limit_mb: int = 64,
    _allow_pad: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Tier 1 Lossless (`v5x4`) Zero-Copy 1-Way Chunk Kernel: 2D `ag_2d` (`tiled=True`), unsliced 2D `cos_2d`/`sin_2d`, direct 4D `KV`, and SMEM `valid_tokens_1d` skip."""
    assert h_kv_local == 2
    h_sub, k_dim = ag_2d.shape[0] // tp_deg, ag_2d.shape[1]
    _, n_dim = wqkvg_fp8.shape
    q_size, kv_size = h_q_local * HEAD_DIM, h_kv_local * HEAD_DIM
    num_q_slices = q_size // 128
    x_elem_b = jax.dtypes.itemsize_bits(ag_2d.dtype) // 8
    w_elem_b = jax.dtypes.itemsize_bits(wqkvg_fp8.dtype) // 8
    if tm >= 128 and k_dim <= 8192 and n_dim <= 2560:
        tm_eff = None
        sm = 128
        eff_vmem_mb = vmem_limit_mb
        _zc_slice_rope = False

        _zc_sm_map = {
            960: 192, 896: 224, 832: 208, 704: 176, 672: 224,
            640: 160, 576: 192, 480: 160, 448: 224, 416: 208, 384: 192,
            352: 176, 320: 160, 288: 144,
        }

        def _pick_zc_tile(cands: tuple[int, ...], check_off: bool) -> tuple[int, int, int] | None:
            for t_cand in cands:
                if h_sub % t_cand != 0 or (check_off and (row_off % t_cand != 0 or t_shard % t_cand != 0)):
                    continue
                if t_cand == 768 and tp_deg == 16 and h_q_local <= 8:
                    sm_cand = 256
                else:
                    sm_cand = t_cand if t_cand <= 224 else _zc_sm_map.get(t_cand, 128)
                num_blk_x = tp_deg * (h_sub // t_cand)
                est_zc_bytes = (
                    k_dim * n_dim * w_elem_b
                    + (1 if num_blk_x == 1 else 2) * t_cand * k_dim * x_elem_b
                    + 2
                    * t_cand
                    * (
                        q_size * (2 if rpa_layout else 1) * 2
                        + q_size * 2
                        + (512 if rpa_layout else 2 * kv_size)
                    )
                    + 2 * t_cand * 128 * 8
                    + sm_cand * n_dim * 4
                )
                est_mb = math.ceil(est_zc_bytes / (1 << 20))
                if est_mb <= 23:
                    cand_vmem_mb = 24
                elif est_mb <= 27:
                    cand_vmem_mb = 32
                elif est_mb <= 34:
                    cand_vmem_mb = 36
                elif est_mb <= 38:
                    cand_vmem_mb = 44
                elif est_mb <= 43:
                    cand_vmem_mb = 48
                elif est_mb <= 52:
                    cand_vmem_mb = 56
                else:
                    cand_vmem_mb = est_mb + 12
                if cand_vmem_mb <= vmem_limit_mb or t_cand == 32:
                    vmem_pick = (
                        52
                        if (vmem_limit_mb >= 62 and t_cand == 896)
                        else (min(vmem_limit_mb, cand_vmem_mb) if vmem_limit_mb >= 62 else vmem_limit_mb)
                    )
                    return t_cand, sm_cand, vmem_pick
            return None

        picked = _pick_zc_tile((1024, 960, 896, 832, 768, 704, 640, 576, 512, 480, 448, 416, 384, 352, 320, 288, 256, 224, 208, 192, 160, 128, 64, 32), check_off=True)
        if picked is not None:
            tm_eff, sm, eff_vmem_mb = picked
        if (
            tm_eff is not None
            and tm_eff < 768
            and h_sub >= 128
            and row_off % 8 == 0
        ):
            picked_sl = _pick_zc_tile((960, 896, 832, 768, 704, 640, 576, 512, 480, 448, 416, 384, 352, 320, 288, 256, 224, 208, 192, 160, 128), check_off=False)
            if picked_sl is not None and (picked_sl[0] > tm_eff or (picked_sl[0] == tm_eff and picked_sl[1] > sm)):
                tm_eff, sm, eff_vmem_mb = picked_sl
                _zc_slice_rope = True
        if tm_eff is None:
            tm_eff = next(
                t for t in (256, 128, 64, 32) if t <= tm and h_sub % t == 0 and row_off % t == 0
            )
            sm = tm_eff
            eff_vmem_mb = vmem_limit_mb
    else:
        tm_eff = next(
            t for t in (256, 128, 64, 32) if t <= tm and h_sub % t == 0 and row_off % t == 0
        )
        sm = tm_eff
        eff_vmem_mb = vmem_limit_mb
        _zc_slice_rope = False
    if _zc_slice_rope and (row_off % tm_eff != 0 or t_shard % tm_eff != 0):
        cos_2d = cos_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :].reshape(tp_deg * h_sub, 128)
        sin_2d = sin_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :].reshape(tp_deg * h_sub, 128)
        num_m = h_sub // tm_eff
        num_m_shard = num_m
        off_blk = 0
    else:
        num_m = h_sub // tm_eff
        num_m_shard = t_shard // tm_eff
        off_blk = row_off // tm_eff
    total_steps = tp_deg * num_m
    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale
    q_cols = (h_q_local // 2, 2, 128) if rpa_layout else (q_size,)
    kv_cols = (1, 4, 128) if rpa_layout else (2 * kv_size,)
    if (
        _allow_pad
        and valid_tokens_1d is None
        and row_off >= 0
        and row_off + h_sub <= t_shard
        and tm >= 128
        and k_dim <= 8192
        and n_dim <= 2560
        and (
            (h_sub >= 544 and h_sub % 64 == 32 and tm_eff < 128)
            or (h_sub >= 1088 and h_sub % 128 == 64 and tm_eff < 192)
        )
    ):
        _c1wzc_divs = (1024, 896, 768, 640, 576, 512, 448, 384, 320, 256)
        c_pad = (
            _pad32_chunk(h_sub, (128, 192))
            if h_sub % 64 == 32
            else _next_chunk_pad(h_sub, _c1wzc_divs)
        )
        pad_rows = c_pad - h_sub
        ag_pad = jnp.pad(
            ag_2d.reshape(tp_deg, h_sub, k_dim), ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, k_dim)
        if cos_2d.shape[0] == tp_deg * h_sub:
            cos_3s = cos_2d.reshape(tp_deg, h_sub, 128)
            sin_3s = sin_2d.reshape(tp_deg, h_sub, 128)
        else:
            cos_3s = cos_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :]
            sin_3s = sin_2d.reshape(tp_deg, t_shard, 128)[:, row_off : row_off + h_sub, :]
        cos_pad = jnp.pad(
            cos_3s, ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, 128)
        sin_pad = jnp.pad(
            sin_3s, ((0, 0), (0, pad_rows), (0, 0))
        ).reshape(tp_deg * c_pad, 128)
        q_p, g_p, kv_p = pallas_a1_chunk_1way_zc(
            ag_pad,
            wqkvg_fp8,
            wqkvg_scale_2d,
            cos_pad,
            sin_pad,
            None,
            valid_tokens_1d=None,
            tp_deg=tp_deg,
            t_shard=c_pad,
            row_off=0,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            rpa_layout=rpa_layout,
            fold_q_scale=fold_q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rope_mode=rope_mode,
            tm=tm,
            vmem_limit_mb=vmem_limit_mb,
            _allow_pad=False,
        )
        q_h = q_p.reshape(tp_deg, c_pad, *q_cols)[:, :h_sub]
        g_h = g_p.reshape(tp_deg, c_pad, q_size)[:, :h_sub]
        kv_h = kv_p.reshape(tp_deg, c_pad, *kv_cols)[:, :h_sub]
        if outs is not None:
            outs_3d = tuple(o.reshape(tp_deg, t_shard, *o.shape[1:]) for o in outs)
            q_s, g_s, kv_s = _scatter_a1_outs(
                outs_3d, (q_h, g_h, kv_h), row_off, h_sub, "all", tp_deg, "model"
            )
            return (
                q_s.reshape(tp_deg * t_shard, *q_cols),
                g_s.reshape(tp_deg * t_shard, q_size),
                kv_s.reshape(tp_deg * t_shard, *kv_cols),
            )
        if row_off != 0 or h_sub != t_shard:
            pad_after = t_shard - row_off - h_sub
            q_h = jnp.pad(q_h, ((0, 0), (row_off, pad_after)) + ((0, 0),) * (q_h.ndim - 2))
            g_h = jnp.pad(g_h, ((0, 0), (row_off, pad_after), (0, 0)))
            kv_h = jnp.pad(kv_h, ((0, 0), (row_off, pad_after)) + ((0, 0),) * (kv_h.ndim - 2))
        return (
            q_h.reshape(tp_deg * t_shard, *q_cols),
            g_h.reshape(tp_deg * t_shard, q_size),
            kv_h.reshape(tp_deg * t_shard, *kv_cols),
        )
    has_skip = valid_tokens_1d is not None

    def _run(*args):
        idx = 0
        pref_ref = args[idx] if has_skip else None
        idx += 1 if has_skip else 0
        x_ref, w_ref, w_sc_ref, cos_ref, sin_ref = args[idx : idx + 5]
        idx += 5
        idx += 3 if outs is not None else 0
        q_out_hbm, g_out_hbm, kv_out_hbm = args[idx : idx + 3]
        idx += 3
        q_vmem, g_vmem, kv_vmem, q_sems, g_sems, kv_sems = args[idx : idx + 6]

        step = pl.program_id(0)
        r_idx = lax.div(step, num_m)
        m = lax.rem(step, num_m)
        slot = lax.rem(step, 2)
        dst_row = r_idx * t_shard + row_off + m * tm_eff

        @pl.when(step >= 2)
        def _():
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(0, tm_eff)],
                q_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(0, tm_eff)],
                g_sems.at[slot],
            ).wait()
            pltpu.make_async_copy(
                kv_vmem.at[slot],
                kv_out_hbm.at[pl.ds(0, tm_eff)],
                kv_sems.at[slot],
            ).wait()

        def _compute_and_dma():
            lane = lax.broadcasted_iota(jnp.int32, (sm, 128), 1)
            is_lo = lane < 64
            even_mask = (lane & 1) == 0
            if rpa_layout:
                k_mask_lo = jnp.where(
                    is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000)
                )
                k_mask_hi = jnp.where(
                    is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF)
                )
                q_words = (
                    q_vmem.bitcast(jnp.uint32)
                    .at[slot]
                    .reshape(tm_eff * num_q_slices, 128)
                )
                kv_words = kv_vmem.bitcast(jnp.uint32).at[slot].reshape(tm_eff, 128)
            for m0 in range(0, tm_eff, sm):
                m1 = m0 + sm
                cos_m = cos_ref[m0:m1, :]
                sin_m = sin_ref[m0:m1, :]
                acc = (
                    jnp.dot(x_ref[m0:m1, :], w_ref[:, :], preferred_element_type=jnp.float32)
                    * w_sc_ref[:, :]
                )
                g_vmem[slot, m0:m1, :] = acc[:, q_size : 2 * q_size].astype(jnp.bfloat16)
                for s in range(num_q_slices):
                    c0, c1 = s * 128, (s + 1) * 128
                    q_norm = _dual_head_rmsnorm_128(
                        acc[:, c0:c1],
                        is_lo,
                        None,
                        None,
                        q_eff_scale,
                        eps=1e-5,
                        vpu_1rsqrt=True,
                    )
                    q_rot = _rope_128_vreg(
                        q_norm,
                        cos_m,
                        sin_m,
                        lane,
                        rope_mode=rope_mode,
                        even_mask=even_mask,
                    )
                    if rpa_layout:
                        q_words[
                            pl.ds(m0 * num_q_slices + s, sm, stride=num_q_slices)
                        ] = _rpa_q_word_u32(
                            q_rot, is_lo, k_mask_lo if s < num_q_slices // 2 else k_mask_hi
                        )
                    else:
                        q_vmem[slot, m0:m1, c0:c1] = q_rot

                k_pair = acc[:, 2 * q_size : 2 * q_size + kv_size]
                v_pair = acc[:, 2 * q_size + kv_size : 2 * q_size + 2 * kv_size].astype(
                    jnp.bfloat16
                )
                k_norm = _dual_head_rmsnorm_128(
                    k_pair, is_lo, None, None, 1.0, eps=1e-5, vpu_1rsqrt=True
                )
                k_rot = _rope_128_vreg(
                    k_norm,
                    cos_m,
                    sin_m,
                    lane,
                    rope_mode=rope_mode,
                    even_mask=even_mask,
                )
                k8 = jnp.clip(
                    k_rot.astype(jnp.float32) * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                v8 = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                if rpa_layout:
                    kv_words[m0:m1, :] = _f8_code_u32_fast(k8) | (
                        _f8_code_u32_fast(v8) << 8
                    )
                else:
                    kv_vmem[slot, m0:m1, :128] = k8
                    kv_vmem[slot, m0:m1, 128:256] = v8

            pltpu.make_async_copy(
                g_vmem.at[slot],
                g_out_hbm.at[pl.ds(dst_row, tm_eff)],
                g_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                q_vmem.at[slot],
                q_out_hbm.at[pl.ds(dst_row, tm_eff)],
                q_sems.at[slot],
            ).start()
            pltpu.make_async_copy(
                kv_vmem.at[slot],
                kv_out_hbm.at[pl.ds(dst_row, tm_eff)],
                kv_sems.at[slot],
            ).start()

        if has_skip:
            valid_tok = pref_ref[0]

            @pl.when(dst_row < valid_tok)
            def _():
                _compute_and_dma()

            @pl.when(dst_row >= valid_tok)
            def _():
                g_vmem[slot, :, :] = jnp.zeros((tm_eff, q_size), jnp.bfloat16)
                q_vmem[slot] = jnp.zeros_like(q_vmem[slot])
                kv_vmem[slot] = jnp.zeros_like(kv_vmem[slot])
                pltpu.make_async_copy(
                    g_vmem.at[slot],
                    g_out_hbm.at[pl.ds(dst_row, tm_eff)],
                    g_sems.at[slot],
                ).start()
                pltpu.make_async_copy(
                    q_vmem.at[slot],
                    q_out_hbm.at[pl.ds(dst_row, tm_eff)],
                    q_sems.at[slot],
                ).start()
                pltpu.make_async_copy(
                    kv_vmem.at[slot],
                    kv_out_hbm.at[pl.ds(dst_row, tm_eff)],
                    kv_sems.at[slot],
                ).start()
        else:
            _compute_and_dma()

        @pl.when(step == total_steps - 1)
        def _():
            for s_i in range(min(2, total_steps)):
                pltpu.make_async_copy(
                    q_vmem.at[s_i],
                    q_out_hbm.at[pl.ds(0, tm_eff)],
                    q_sems.at[s_i],
                ).wait()
                pltpu.make_async_copy(
                    g_vmem.at[s_i],
                    g_out_hbm.at[pl.ds(0, tm_eff)],
                    g_sems.at[s_i],
                ).wait()
                pltpu.make_async_copy(
                    kv_vmem.at[s_i],
                    kv_out_hbm.at[pl.ds(0, tm_eff)],
                    kv_sems.at[s_i],
                ).wait()

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if not has_skip:
        in_specs = [
            pl.BlockSpec((tm_eff, k_dim), lambda step: (step, 0)),
            pl.BlockSpec((k_dim, n_dim), lambda step: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step: (0, 0)),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]
    else:
        in_specs = [
            pl.BlockSpec((tm_eff, k_dim), lambda step, pref: (step, 0)),
            pl.BlockSpec((k_dim, n_dim), lambda step, pref: (0, 0)),
            pl.BlockSpec((1, n_dim), lambda step, pref: (0, 0)),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step, pref: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
            pl.BlockSpec(
                (tm_eff, 128),
                lambda step, pref: (
                    lax.div(step, num_m) * num_m_shard + off_blk + lax.rem(step, num_m),
                    0,
                ),
            ),
        ]
    call_args = [ag_2d, wqkvg_fp8, wqkvg_scale_2d, cos_2d, sin_2d]
    aliases: dict[int, int] = {}
    if outs is not None:
        base_idx = (1 if has_skip else 0) + 5
        aliases = {base_idx: 0, base_idx + 1: 1, base_idx + 2: 2}
        in_specs += [hbm_spec, hbm_spec, hbm_spec]
        call_args += [outs[0], outs[1], outs[2]]
    out_shapes = [
        pltpu.HBM((tp_deg * t_shard, *q_cols), jnp.bfloat16),
        pltpu.HBM((tp_deg * t_shard, q_size), jnp.bfloat16),
        pltpu.HBM((tp_deg * t_shard, *kv_cols), jnp.float8_e4m3fn),
    ]
    scratches = [
        pltpu.VMEM((2, tm_eff, *q_cols), jnp.bfloat16),
        pltpu.VMEM((2, tm_eff, q_size), jnp.bfloat16),
        pltpu.VMEM((2, tm_eff, *kv_cols), jnp.float8_e4m3fn),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    name = (
        f"pallas_a1_1way_zc_off{row_off}_h{h_sub}_tm{tm_eff}"
        + (f"_sm{sm}" if sm != tm_eff else "")
        + ("_skip" if has_skip else "")
    )
    cp = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=eff_vmem_mb * (1 << 20),
    )
    if not has_skip:
        return pl.pallas_call(
            _run,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=[hbm_spec] * 3,
            out_shape=out_shapes,
            scratch_shapes=scratches,
            input_output_aliases=aliases,
            compiler_params=cp,
            name=name,
        )(*call_args)
    return pl.pallas_call(
        _run,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total_steps,),
            in_specs=in_specs,
            out_specs=[hbm_spec] * 3,
            scratch_shapes=scratches,
        ),
        out_shape=out_shapes,
        input_output_aliases=aliases,
        compiler_params=cp,
        name=name,
    )(valid_tokens_1d.reshape(1).astype(jnp.int32), *call_args)


# -----------------------------------------------------------------------------
# Wave 9: Static-FP8 Ulysses Sequence-Parallel Attention (`v10_sp`, TP=8 / TP=16)
# -----------------------------------------------------------------------------
def pallas_a1_ulysses_qkv_local(
    x_fp8_shard: jax.Array,
    w_qkv_3d: jax.Array,
    w_qkv_sc_3d: jax.Array,
    cos_own: jax.Array | None = None,
    sin_own: jax.Array | None = None,
    *,
    h_q_local: int = 8,
    h_kv_local: int = 1,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    q_out_dtype: jnp.dtype = jnp.bfloat16,
    q_exp_scale: float | None = None,
    rope_mode: str = "interleaved_roll",
    has_rope: bool = True,
    tm: int | None = None,
    sub_n: int | None = None,
    vmem_limit_mb: int = 48,
    _allow_pad: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Local Ulysses A1 QKV+Norm+RoPE on token shard (`c_k` rows x all `tp_deg` head groups).

    Multiplies `x_fp8_shard [c_k, H]` once per `t_blk <= 1024` block against per-head-rank
    weights `w_qkv_3d [tp_deg, H, Q + 2*KV]` (`[Q | K | V]`, `w_qkv_sc_3d` pre-multiplied by
    `STATIC_A1_ACT_SCALE`), applies dual-head RMSNorm (+ optional RoPE using rank-local
    `cos_own/sin_own` when `has_rope=True`), and returns unpacked
    `(q_3d: q_out_dtype[tp_deg, c_k, Q], kv_3d: fp8[tp_deg, c_k, 2*KV])` ready for direct
    2-op `lax.all_to_all` exchange before RPA packing.
    """
    use_rope = bool(has_rope)
    if use_rope:
        assert cos_own is not None and sin_own is not None
    assert h_kv_local in (1, 2) and h_q_local % 2 == 0
    q_dtype = jnp.dtype(q_out_dtype)
    assert q_dtype in (jnp.bfloat16, jnp.float8_e4m3fn)
    is_fp8_q = q_dtype == jnp.float8_e4m3fn
    c_k, k_dim = x_fp8_shard.shape
    tp_deg, w_k, qkv_cols = w_qkv_3d.shape
    assert w_k == k_dim
    q_size = h_q_local * HEAD_DIM
    kv_cols = 2 * h_kv_local * HEAD_DIM
    assert qkv_cols == q_size + kv_cols
    num_q_slices = q_size // 128
    if vmem_limit_mb != 48:
        eff_vmem_mb = max(vmem_limit_mb, 60) if qkv_cols > 768 else vmem_limit_mb
    elif tp_deg == 16 and h_kv_local == 1 and k_dim <= 8192:
        if c_k == 256:
            eff_vmem_mb = 20
        elif c_k == 384:
            eff_vmem_mb = 18
        elif 512 <= c_k <= 1024:
            eff_vmem_mb = 24 if (is_fp8_q and c_k == 640) else 20
        elif 1024 < c_k <= 1536:
            eff_vmem_mb = 28
        elif 1536 < c_k <= 2048:
            eff_vmem_mb = 32 if is_fp8_q else vmem_limit_mb
        elif c_k in (2304, 2560, 6400):
            eff_vmem_mb = 36 if is_fp8_q else 40
        elif c_k == 2816:
            eff_vmem_mb = 40 if is_fp8_q else 44
        elif c_k == 3072:
            eff_vmem_mb = 52 if is_fp8_q else 56
        elif is_fp8_q and c_k == 6144:
            eff_vmem_mb = 40
        elif is_fp8_q and c_k in (4608, 6912, 9216):
            eff_vmem_mb = 56
        elif not is_fp8_q and c_k in (3840, 4608, 6144, 7680):
            eff_vmem_mb = 44
        elif c_k == 3584:
            eff_vmem_mb = 44 if is_fp8_q else 48
        elif c_k == 3840:
            eff_vmem_mb = 60 if is_fp8_q else 52
        elif c_k == 11520:
            eff_vmem_mb = 48 if is_fp8_q else 52
        elif c_k == 5760:
            eff_vmem_mb = 48 if is_fp8_q else 56
        elif c_k in (13440, 17280, 19200, 28800):
            eff_vmem_mb = 52
        elif c_k == 26880:
            eff_vmem_mb = 62 if is_fp8_q else 52
        elif c_k in (18432, 23040, 34560, 46080):
            eff_vmem_mb = 56
        elif c_k in (10240, 15360, 20480, 30720, 38400):
            eff_vmem_mb = 60 if is_fp8_q else 52
        elif c_k in (4096, 8192, 12288, 14336, 16384, 24576, 32768):
            eff_vmem_mb = 52
        elif c_k == 5120:
            eff_vmem_mb = 62 if is_fp8_q else 40
        elif is_fp8_q and c_k == 7680:
            eff_vmem_mb = 48
        else:
            eff_vmem_mb = 32 if is_fp8_q else vmem_limit_mb
    elif tp_deg == 8 and h_kv_local == 2 and k_dim <= 8192:
        if c_k in (256, 384) or 512 <= c_k <= 1024:
            eff_vmem_mb = 32
        elif c_k in (1280, 1408, 2816, 6400):
            eff_vmem_mb = 48 if is_fp8_q else 52
        elif c_k == 11520:
            eff_vmem_mb = 62 if is_fp8_q else 52
        elif c_k in (1664, 9216):
            eff_vmem_mb = 52 if is_fp8_q else 56
        elif c_k == 1920:
            eff_vmem_mb = 56
        elif c_k in (1536, 1792, 2048):
            eff_vmem_mb = 52 if (c_k == 1792 and is_fp8_q) else (56 if (c_k == 1792 and not is_fp8_q) else 48)
        elif c_k in (2304, 2560):
            eff_vmem_mb = 48 if is_fp8_q else 52
        elif c_k == 3840:
            eff_vmem_mb = 62 if is_fp8_q else 52
        elif c_k in (3072, 4608, 12288, 18432, 24576):
            eff_vmem_mb = 52 if is_fp8_q else 56
        elif c_k == 3584:
            eff_vmem_mb = 40
        elif c_k == 4096:
            eff_vmem_mb = 44
        elif not is_fp8_q and c_k == 6144:
            eff_vmem_mb = 56
        elif is_fp8_q and c_k == 6144:
            eff_vmem_mb = 52
        elif is_fp8_q and c_k in (5120, 10240):
            eff_vmem_mb = 48
        elif not is_fp8_q and c_k in (5120, 8192):
            eff_vmem_mb = 44
        elif not is_fp8_q and c_k == 10240:
            eff_vmem_mb = 52
        elif c_k == 14336:
            eff_vmem_mb = 48
        elif c_k == 16384:
            eff_vmem_mb = 52 if is_fp8_q else 48
        elif c_k == 20480:
            eff_vmem_mb = 52 if is_fp8_q else 60
        elif c_k in (30720, 38400, 46080):
            eff_vmem_mb = 62 if is_fp8_q else 60
        elif c_k in (5760, 7680, 9600, 13440, 15360, 17280, 19200, 23040, 26880, 28800, 34560):
            eff_vmem_mb = 62 if is_fp8_q else 60
        else:
            eff_vmem_mb = 48 if is_fp8_q else 60
    else:
        eff_vmem_mb = max(vmem_limit_mb, 60) if qkv_cols > 768 else vmem_limit_mb

    _qloc_pad_divs = (
        (2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024)
        if (tp_deg == 16 and is_fp8_q)
        else (
            (2304, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024)
            if tp_deg == 16
            else (
                (1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024)
                if is_fp8_q
                else (1536, 1408, 1280, 1152, 1024)
            )
        )
    )
    if (
        _allow_pad
        and k_dim <= 8192
        and vmem_limit_mb == 48
        and c_k >= 72
        and c_k % 8 == 0
        and c_k % 128 != 0
        and ((tp_deg == 16 and h_kv_local == 1) or (tp_deg == 8 and h_kv_local == 2))
    ):
        _qloc_cpad64 = None
        if c_k == 192 and tp_deg == 16:
            _qloc_cpad64 = None
        elif c_k <= 2048:
            _c_next = ((c_k + 127) // 128) * 128
            _qloc_cpad64 = 1280 if (tp_deg == 8 and c_k in (1056, 1088)) else _c_next
        elif 2112 <= c_k <= 2176:
            _qloc_cpad64 = 2304
        elif c_k > 2048:
            _c_next = ((c_k + 127) // 128) * 128
            _qloc_single_cap = (
                3712
                if (tp_deg == 16 and is_fp8_q)
                else (2944 if (tp_deg == 8 and is_fp8_q) else 2048)
            )
            if _c_next <= _qloc_single_cap or any(_c_next % d == 0 for d in _qloc_pad_divs):
                _qloc_cpad64 = _c_next
            else:
                _qloc_cpad64 = (
                    _find_prime_pad(_c_next, _qloc_pad_divs)
                    or _find_prime_pad(_c_next - 128, _qloc_pad_divs)
                    or _c_next
                )
        if _qloc_cpad64 is not None:
            x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_qloc_cpad64 - c_k, x_fp8_shard, cos_own, sin_own, use_rope)
            q_p, kv_p = pallas_a1_ulysses_qkv_local(
                x_p_in,
                w_qkv_3d,
                w_qkv_sc_3d,
                cs_p_in,
                sn_p_in,
                h_q_local=h_q_local,
                h_kv_local=h_kv_local,
                k_scale=k_scale,
                v_scale=v_scale,
                fold_q_scale=fold_q_scale,
                q_out_dtype=q_out_dtype,
                q_exp_scale=q_exp_scale,
                rope_mode=rope_mode,
                has_rope=has_rope,
                tm=tm,
                sub_n=sub_n,
                vmem_limit_mb=vmem_limit_mb,
                _allow_pad=False,
            )
            return q_p[:, :c_k, :], kv_p[:, :c_k, :]

    if (
        (tp_deg == 16 and h_kv_local == 1 and ((c_k <= 2048 and c_k % 128 == 0) or (is_fp8_q and c_k == 2560)))
        or (tp_deg == 8 and h_kv_local == 2 and c_k in (1280, 1408, 1536, 1664, 1792, 1920, 2048))
    ):
        t_blk = c_k
    elif c_k <= 1024:
        t_blk = c_k
    elif tp_deg == 16 and h_kv_local == 1 and c_k == 2304 and k_dim <= 8192:
        t_blk = 1152
    elif tp_deg == 16 and h_kv_local == 1 and not is_fp8_q and c_k == 2560 and k_dim <= 8192:
        t_blk = 1280
    elif tp_deg == 16 and h_kv_local == 1 and c_k == 2816 and k_dim <= 8192:
        t_blk = 1408
    elif tp_deg == 16 and h_kv_local == 1 and c_k == 3072 and k_dim <= 8192:
        t_blk = 3072
    elif tp_deg == 16 and h_kv_local == 1 and (c_k == 6144 or (not is_fp8_q and c_k == 4608)) and k_dim <= 8192:
        t_blk = 1536
    elif tp_deg == 16 and h_kv_local == 1 and c_k == 3584 and k_dim <= 8192:
        t_blk = 1792
    elif tp_deg == 16 and h_kv_local == 1 and (c_k == 11520 or (not is_fp8_q and c_k in (15360, 38400))) and k_dim <= 8192:
        t_blk = 1920
    elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 3840 and k_dim <= 8192:
        t_blk = 3840
    elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 7680 and k_dim <= 8192:
        t_blk = 1920
    elif tp_deg == 16 and h_kv_local == 1 and not is_fp8_q and c_k == 3840 and k_dim <= 8192:
        t_blk = 1280
    elif tp_deg == 16 and h_kv_local == 1 and not is_fp8_q and c_k == 7680 and k_dim <= 8192:
        t_blk = 1536
    elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 26880 and k_dim <= 8192:
        t_blk = 2688
    elif tp_deg == 16 and h_kv_local == 1 and (c_k in (5760, 13440, 17280, 19200, 28800) or (not is_fp8_q and c_k == 26880)) and k_dim <= 8192:
        t_blk = 1920
    elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (5120, 10240, 15360, 20480, 30720, 38400) and k_dim <= 8192:
        t_blk = 2560
    elif tp_deg == 16 and h_kv_local == 1 and (c_k in (18432, 23040, 34560, 46080) or (is_fp8_q and c_k in (4608, 6912, 9216))) and k_dim <= 8192:
        t_blk = 2304
    elif tp_deg == 16 and h_kv_local == 1 and (c_k in (4096, 8192, 12288, 14336, 16384, 24576, 32768) or (not is_fp8_q and c_k == 10240)) and k_dim <= 8192:
        t_blk = 2048
    elif tp_deg == 16 and h_kv_local == 1 and not is_fp8_q and c_k == 20480 and k_dim <= 8192:
        t_blk = 2048
    elif tp_deg == 8 and h_kv_local == 2 and is_fp8_q and c_k == 20480 and k_dim <= 8192:
        t_blk = 1280
    elif tp_deg == 8 and h_kv_local == 2 and is_fp8_q and c_k == 14336 and k_dim <= 8192:
        t_blk = 1792
    elif tp_deg == 8 and h_kv_local == 2 and is_fp8_q and c_k in (3840, 5760, 7680, 9600, 11520, 13440, 15360, 17280, 19200, 23040, 26880, 28800, 30720, 34560, 38400, 46080) and k_dim <= 8192:
        t_blk = 1920
    elif tp_deg == 16 and h_kv_local == 1 and ((not is_fp8_q and c_k == 5120) or c_k == 6400) and k_dim <= 8192:
        t_blk = 1280
    elif tp_deg == 8 and h_kv_local == 2 and (c_k in (2560, 5120, 6400, 10240) or (not is_fp8_q and c_k in (3840, 11520))) and k_dim <= 8192:
        t_blk = 1280
    elif tp_deg == 8 and h_kv_local == 2 and c_k == 2304 and k_dim <= 8192:
        t_blk = 1152
    elif tp_deg == 8 and h_kv_local == 2 and c_k == 2816 and k_dim <= 8192:
        t_blk = 1408
    elif tp_deg == 8 and h_kv_local == 2 and c_k == 3584 and k_dim <= 8192:
        t_blk = 896
    elif tp_deg == 8 and h_kv_local == 2 and c_k in (3072, 4608, 6144, 7680, 9216, 12288, 15360, 18432, 24576) and k_dim <= 8192:
        t_blk = 1536
    elif tp_deg == 8 and h_kv_local == 2 and (c_k == 16384 or (not is_fp8_q and c_k == 14336)) and k_dim <= 8192:
        t_blk = 1024
    else:
        if (
            tp_deg == 16
            and h_kv_local == 1
            and k_dim <= 8192
            and c_k >= 2304
            and any(
                c_k % d == 0
                for d in (
                    (2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
                    if is_fp8_q
                    else (2304, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
                )
            )
        ):
            _q16_divs = (
                (2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
                if is_fp8_q
                else (2304, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
            )
            t_blk = next(d for d in _q16_divs if c_k % d == 0)
            if vmem_limit_mb == 48:
                eff_vmem_mb = max(
                    eff_vmem_mb,
                    60 if t_blk >= 2560 else (56 if t_blk >= 2304 else (52 if t_blk >= 1920 else (48 if t_blk >= 1664 else (44 if t_blk >= 1536 else (40 if t_blk >= 1280 else 36))))),
                )
        elif (
            tp_deg == 8
            and h_kv_local == 2
            and k_dim <= 8192
            and c_k >= 2304
            and any(
                c_k % d == 0
                for d in (
                    (1920, 1792, 1664, 1536, 1408, 1280, 1152)
                    if is_fp8_q
                    else (1536, 1408, 1280, 1152)
                )
            )
        ):
            _q8_divs = (
                (1920, 1792, 1664, 1536, 1408, 1280, 1152)
                if is_fp8_q
                else (1536, 1408, 1280, 1152)
            )
            t_blk = next(d for d in _q8_divs if c_k % d == 0)
            if vmem_limit_mb == 48:
                eff_vmem_mb = max(
                    eff_vmem_mb,
                    62 if t_blk >= 1920 else (60 if t_blk >= 1792 else (58 if (t_blk >= 1664 or (not is_fp8_q and t_blk >= 1536)) else (56 if (t_blk >= 1536 or (not is_fp8_q and t_blk >= 1408)) else (52 if (t_blk >= 1408 or not is_fp8_q) else 48)))),
                )
        else:
            t_blk = (
                1536
                if (tp_deg == 8 and h_kv_local == 2 and is_fp8_q and c_k == 3072)
                else next(
                    (t for t in range(1024, 0, -64) if c_k % t == 0),
                    next(t for t in (1024, 512, 256, 128, 64, 32, 16, 8) if c_k % t == 0),
                )
            )
            if (
                k_dim <= 8192
                and vmem_limit_mb == 48
                and is_fp8_q
                and t_blk < 1024
                and (
                    (tp_deg == 16 and h_kv_local == 1 and 2048 < c_k <= 3712)
                    or (tp_deg == 8 and h_kv_local == 2 and 2048 < c_k <= 2944)
                )
            ):
                _qloc_single_bytes = (
                    c_k * (k_dim + (1024 if use_rope else 0))
                    + 2 * k_dim * qkv_cols
                    + 2 * c_k * (q_size + kv_cols)
                )
                _qloc_single_mb = math.ceil(_qloc_single_bytes / (1 << 20)) + 8
                if _qloc_single_mb <= 62:
                    t_blk = c_k
                    eff_vmem_mb = max(eff_vmem_mb, _qloc_single_mb)
            elif (
                _allow_pad
                and k_dim <= 8192
                and vmem_limit_mb == 48
                and t_blk < 1024
                and c_k >= 2176
                and ((tp_deg == 16 and h_kv_local == 1) or (tp_deg == 8 and h_kv_local == 2))
            ):
                _qloc_cpad = _find_prime_pad(c_k, _qloc_pad_divs)
                if _qloc_cpad is not None:
                    x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_qloc_cpad - c_k, x_fp8_shard, cos_own, sin_own, use_rope)
                    q_p, kv_p = pallas_a1_ulysses_qkv_local(
                        x_p_in,
                        w_qkv_3d,
                        w_qkv_sc_3d,
                        cs_p_in,
                        sn_p_in,
                        h_q_local=h_q_local,
                        h_kv_local=h_kv_local,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        fold_q_scale=fold_q_scale,
                        q_out_dtype=q_out_dtype,
                        q_exp_scale=q_exp_scale,
                        rope_mode=rope_mode,
                        has_rope=has_rope,
                        tm=tm,
                        sub_n=sub_n,
                        vmem_limit_mb=vmem_limit_mb,
                        _allow_pad=False,
                    )
                    return q_p[:, :c_k, :], kv_p[:, :c_k, :]
    use_vpu_1rsqrt = bool(
        (tp_deg == 16 and h_kv_local == 1 and c_k >= 256)
        or (tp_deg == 8 and (c_k >= 512 or (not is_fp8_q and c_k >= 256)))
    )
    tm_req = (
        (128 if use_vpu_1rsqrt else 256)
        if tm is None
        else int(tm)
    )
    tm_eff = next(
        t for t in (256, 128, 64, 32, 16, 8) if t <= tm_req and t_blk % t == 0
    )
    num_blk = c_k // t_blk
    num_m_blk = t_blk // tm_eff

    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    eff_q_exp_scale = float(
        (1.0 if fold_q_scale else SM_SCALE * k_scale * LOG2E)
        if q_exp_scale is None
        else q_exp_scale
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    from sglang_tpu.envs import envs as _tpu_envs

    if sub_n is None:
        sub_n_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_SUB_N", None)
        eff_sub_n = int(sub_n_env.get() or 0) if sub_n_env is not None else 0
        if eff_sub_n == 0 and tp_deg == 8 and h_kv_local == 2 and is_fp8_q and c_k == 16384 and k_dim <= 8192:
            eff_sub_n = 512
        elif eff_sub_n == 0 and tp_deg == 8 and h_kv_local == 2 and c_k == 384 and k_dim <= 8192:
            eff_sub_n = 256
        elif eff_sub_n == 0 and tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 384 and k_dim <= 8192:
            eff_sub_n = 512
        elif eff_sub_n == 0 and tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (768, 5120) and k_dim <= 8192:
            eff_sub_n = 256
    else:
        eff_sub_n = int(sub_n)
    if eff_sub_n not in (128, 256, 512) or q_size % eff_sub_n != 0:
        eff_sub_n = 0
    fn_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
    use_fast_norm = bool(fn_env is not None and fn_env.get())

    def _ulysses_qkv_kernel(*kargs):
        if use_rope:
            x_ref, w_ref, w_sc_ref, cos_ref, sin_ref, q_out_ref, kv_out_ref = kargs
        else:
            x_ref, w_ref, w_sc_ref, q_out_ref, kv_out_ref = kargs
            cos_ref = sin_ref = None
        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0 if use_vpu_1rsqrt else None
        mask_lo = None if use_vpu_1rsqrt else is_lo.astype(jnp.float32)
        mask_hi = None if use_vpu_1rsqrt else (1.0 - mask_lo)

        for m in range(num_m_blk):
            m0 = m * tm_eff
            m1 = m0 + tm_eff
            x_m = x_ref[m0:m1, :]
            cos_m = cos_ref[m0:m1, :] if use_rope else None
            sin_m = sin_ref[m0:m1, :] if use_rope else None

            if eff_sub_n > 0:
                for c0 in range(0, q_size, eff_sub_n):
                    c1 = c0 + eff_sub_n
                    acc_q = (
                        jnp.dot(
                            x_m,
                            w_ref[0, :, c0:c1],
                            preferred_element_type=jnp.float32,
                        )
                        * w_sc_ref[0, :, c0:c1]
                    )
                    for s_loc in range(eff_sub_n // 128):
                        d0 = s_loc * 128
                        d1 = d0 + 128
                        q_norm = _dual_head_rmsnorm_128(
                            acc_q[:, d0:d1],
                            is_lo,
                            mask_lo,
                            mask_hi,
                            q_eff_scale,
                            eps=1e-5,
                            fast_6roll=use_fast_norm,
                            vpu_1rsqrt=use_vpu_1rsqrt,
                        )
                        if use_rope:
                            q_rot = _rope_128_vreg(
                                q_norm,
                                cos_m,
                                sin_m,
                                lane,
                                rope_mode=rope_mode,
                                even_mask=even_mask,
                            )
                            q_out_ref[0, m0:m1, c0 + d0 : c0 + d1] = (
                                jnp.clip(
                                    q_rot.astype(jnp.float32) * eff_q_exp_scale,
                                    -FP8_MAX,
                                    FP8_MAX,
                                ).astype(jnp.float8_e4m3fn)
                                if is_fp8_q
                                else q_rot
                            )
                        else:
                            q_out_ref[0, m0:m1, c0 + d0 : c0 + d1] = (
                                jnp.clip(
                                    q_norm * eff_q_exp_scale,
                                    -FP8_MAX,
                                    FP8_MAX,
                                ).astype(jnp.float8_e4m3fn)
                                if is_fp8_q
                                else q_norm.astype(jnp.bfloat16)
                            )
                acc_kv = (
                    jnp.dot(
                        x_m,
                        w_ref[0, :, q_size : q_size + kv_cols],
                        preferred_element_type=jnp.float32,
                    )
                    * w_sc_ref[0, :, q_size : q_size + kv_cols]
                )
            else:
                acc = (
                    jnp.dot(x_m, w_ref[0, :, :], preferred_element_type=jnp.float32)
                    * w_sc_ref[0, :, :]
                )
                for s in range(num_q_slices):
                    c0, c1 = s * 128, (s + 1) * 128
                    q_norm = _dual_head_rmsnorm_128(
                        acc[:, c0:c1],
                        is_lo,
                        mask_lo,
                        mask_hi,
                        q_eff_scale,
                        eps=1e-5,
                        fast_6roll=use_fast_norm,
                        vpu_1rsqrt=use_vpu_1rsqrt,
                    )
                    if use_rope:
                        q_rot = _rope_128_vreg(
                            q_norm,
                            cos_m,
                            sin_m,
                            lane,
                            rope_mode=rope_mode,
                            even_mask=even_mask,
                        )
                        q_out_ref[0, m0:m1, c0:c1] = (
                            jnp.clip(
                                q_rot.astype(jnp.float32) * eff_q_exp_scale,
                                -FP8_MAX,
                                FP8_MAX,
                            ).astype(jnp.float8_e4m3fn)
                            if is_fp8_q
                            else q_rot
                        )
                    else:
                        q_out_ref[0, m0:m1, c0:c1] = (
                            jnp.clip(
                                q_norm * eff_q_exp_scale,
                                -FP8_MAX,
                                FP8_MAX,
                            ).astype(jnp.float8_e4m3fn)
                            if is_fp8_q
                            else q_norm.astype(jnp.bfloat16)
                        )
                acc_kv = acc[:, q_size : q_size + kv_cols]

            if h_kv_local == 1:
                sq_kv = acc_kv * acc_kv
                sq_lo = (
                    jnp.sum(jnp.where(is_lo, sq_kv, 0.0), axis=1, keepdims=True)
                    * (1.0 / 64.0)
                    if use_vpu_1rsqrt
                    else jnp.sum(sq_kv * mask_lo, axis=1, keepdims=True) * (1.0 / 64.0)
                )
                inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
                kv_norm = (
                    (acc_kv * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
                )
                if use_rope:
                    cos_kv = jnp.where(is_lo, cos_m, 1.0)
                    sin_kv = jnp.where(is_lo, sin_m, 0.0)
                    kv_rot_f32 = _rope_128_vreg(
                        kv_norm,
                        cos_kv,
                        sin_kv,
                        lane,
                        rope_mode=rope_mode,
                        even_mask=even_mask,
                    ).astype(jnp.float32)
                else:
                    kv_rot_f32 = kv_norm
                kv_sc = jnp.where(is_lo, inv_k_scale, inv_v_scale)
                kv_out_ref[0, m0:m1, :] = jnp.clip(
                    kv_rot_f32 * kv_sc, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
            else:
                k_pair = acc_kv[:, 0:128]
                v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
                k_norm = _dual_head_rmsnorm_128(
                    k_pair,
                    is_lo,
                    mask_lo,
                    mask_hi,
                    1.0,
                    eps=1e-5,
                    fast_6roll=use_fast_norm,
                    vpu_1rsqrt=use_vpu_1rsqrt,
                )
                k_rot_f32 = (
                    _rope_128_vreg(
                        k_norm,
                        cos_m,
                        sin_m,
                        lane,
                        rope_mode=rope_mode,
                        even_mask=even_mask,
                    ).astype(jnp.float32)
                    if use_rope
                    else k_norm
                )
                kv_out_ref[0, m0:m1, 0:128] = jnp.clip(
                    k_rot_f32 * inv_k_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)
                kv_out_ref[0, m0:m1, 128:256] = jnp.clip(
                    v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
                ).astype(jnp.float8_e4m3fn)

    qkv_in_specs = [
        pl.BlockSpec((t_blk, k_dim), lambda blk, r: (blk, 0)),
        pl.BlockSpec((1, k_dim, qkv_cols), lambda blk, r: (r, 0, 0)),
        pl.BlockSpec((1, 1, qkv_cols), lambda blk, r: (r, 0, 0)),
    ]
    qkv_call_args = [x_fp8_shard, w_qkv_3d, w_qkv_sc_3d]
    if use_rope:
        qkv_in_specs.extend(
            [
                pl.BlockSpec((t_blk, 128), lambda blk, r: (blk, 0)),
                pl.BlockSpec((t_blk, 128), lambda blk, r: (blk, 0)),
            ]
        )
        qkv_call_args.extend([cos_own, sin_own])
    return pl.pallas_call(
        _ulysses_qkv_kernel,
        grid=(num_blk, tp_deg),
        in_specs=qkv_in_specs,
        out_specs=[
            pl.BlockSpec((1, t_blk, q_size), lambda blk, r: (r, blk, 0)),
            pl.BlockSpec((1, t_blk, kv_cols), lambda blk, r: (r, blk, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp_deg, c_k, q_size), q_dtype),
            jax.ShapeDtypeStruct((tp_deg, c_k, kv_cols), jnp.float8_e4m3fn),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
        ),
        name=f"pallas_a1_ulysses_qkv_c{c_k}_q{q_size}_kv{kv_cols}_tb{t_blk}_tm{tm_eff}"
        + (f"_sn{eff_sub_n}" if eff_sub_n > 0 else "")
        + ("_fn" if use_fast_norm else "")
        + ("_fq8" if is_fp8_q else "")
        + ("" if use_rope else "_nope"),
    )(*qkv_call_args)


def _pack_rpa_kv_word(
    kv_in: jax.Array, h_kv_local: int, is_lo: jax.Array, *, u32_fast: bool = False
) -> jax.Array:
    """Packs ``[tm, 2*KV]`` fp8 KV into uint32 words of RPA v3's ``[T, 1, 4, 128]`` layout."""
    f8_fn = _f8_code_u32_fast if u32_fast else _f8_code_u32
    if h_kv_local == 1:
        kv_u32 = f8_fn(kv_in)
        if u32_fast:
            packed = kv_u32 | (pltpu.roll(kv_u32, shift=64, axis=1) << 8)
            return jnp.where(is_lo, packed, jnp.uint32(0))
        zero_u32 = jnp.uint32(0)
        k_code = jnp.where(is_lo, kv_u32, zero_u32)
        v_code = jnp.where(is_lo, pltpu.roll(kv_u32, shift=64, axis=1), zero_u32)
        return k_code | (v_code << 8)
    return f8_fn(kv_in[:, 0:128]) | (f8_fn(kv_in[:, 128:256]) << 8)


def pallas_pack_ulysses_kv_for_rpa(
    kv_2d: jax.Array,
    *,
    h_kv_local: int = 1,
    tm: int = 512,
    vmem_limit_mb: int | None = None,
) -> jax.Array:
    """Packs post-A2A ``kv_2d [c_tok, 2*KV]`` into RPA v3 ``[c_tok, 1, 4, 128]`` fp8."""
    assert h_kv_local in (1, 2)
    c_tok, kv_cols = kv_2d.shape
    assert kv_cols == 2 * h_kv_local * HEAD_DIM
    if h_kv_local == 1 and tm >= 512 and c_tok == 18432:
        tm_eff = 9216
    elif h_kv_local == 1 and tm >= 512 and c_tok == 24576:
        tm_eff = 8192
    elif h_kv_local == 1 and tm >= 1024 and c_tok in (16384, 32768):
        tm_eff = 8192
    elif h_kv_local == 1 and tm >= 1024 and c_tok >= 49152 and c_tok % 8192 == 0:
        tm_eff = 8192
    elif h_kv_local == 1 and tm >= 512 and c_tok == 28672:
        tm_eff = 7168
    elif h_kv_local == 1 and tm >= 512 and c_tok == 14336:
        tm_eff = 3584
    elif h_kv_local == 1 and tm >= 512 and c_tok == 6144:
        tm_eff = 6144
    elif h_kv_local == 1 and tm >= 512 and c_tok in (10240, 15360):
        tm_eff = 5120
    elif h_kv_local == 1 and tm >= 512 and c_tok in (4096, 8192, 12288, 20480):
        tm_eff = 4096
    elif h_kv_local == 1 and tm >= 512 and c_tok in (30720, 38400, 46080):
        tm_eff = 7680
    elif h_kv_local == 1 and tm >= 512 and c_tok == 34560:
        tm_eff = 6912
    elif h_kv_local == 1 and tm >= 512 and c_tok == 13440:
        tm_eff = 6720
    elif h_kv_local == 1 and tm >= 512 and c_tok == 19200:
        tm_eff = 6400
    elif h_kv_local == 1 and tm >= 512 and c_tok in (11520, 17280, 28800):
        tm_eff = 5760
    elif h_kv_local == 1 and tm >= 512 and c_tok in (26880,):
        tm_eff = 5376
    elif h_kv_local == 1 and tm >= 512 and c_tok == 23040:
        tm_eff = 4608
    elif h_kv_local == 1 and tm >= 512 and c_tok == 9600:
        tm_eff = 3200
    elif h_kv_local == 1 and tm >= 512 and c_tok == 5760:
        tm_eff = 2880
    elif h_kv_local == 1 and tm >= 512 and c_tok == 7680:
        tm_eff = 3840
    elif h_kv_local == 1 and tm >= 1024 and c_tok >= 32768 and c_tok % 4096 == 0:
        tm_eff = 4096
    elif h_kv_local == 2 and tm >= 1024 and c_tok == 20480:
        tm_eff = 5120
    elif h_kv_local == 2 and tm >= 512 and c_tok == 6144:
        tm_eff = 6144
    elif h_kv_local == 2 and tm >= 512 and c_tok in (7680, 15360):
        tm_eff = 3840
    elif h_kv_local == 2 and tm >= 512 and c_tok == 26880:
        tm_eff = 5376
    elif h_kv_local == 2 and tm >= 512 and c_tok == 23040:
        tm_eff = 4608
    elif h_kv_local == 2 and tm >= 512 and c_tok in (11520, 34560, 38400, 46080):
        tm_eff = 3840
    elif h_kv_local == 2 and tm >= 512 and c_tok == 28800:
        tm_eff = 3600
    elif h_kv_local == 2 and tm >= 512 and c_tok == 17280:
        tm_eff = 3456
    elif h_kv_local == 2 and tm >= 512 and c_tok == 9600:
        tm_eff = 3200
    elif h_kv_local == 2 and tm >= 512 and c_tok == 5760:
        tm_eff = 2880
    elif h_kv_local == 2 and tm >= 512 and c_tok == 13440:
        tm_eff = 2688
    elif h_kv_local == 1 and tm >= 512 and c_tok == 3072:
        tm_eff = 3072
    elif h_kv_local == 2 and tm >= 512 and (
        (c_tok in (4096, 8192, 12288, 16384, 20480, 24576, 32768))
        or (tm >= 1024 and c_tok >= 65536 and c_tok % 4096 == 0)
    ):
        tm_eff = 4096
    elif h_kv_local == 2 and tm >= 512 and c_tok == 3072:
        tm_eff = 3072
    elif (
        (h_kv_local == 1 and tm >= 512 and (c_tok == 2048 or (c_tok >= 4096 and c_tok % 2048 == 0)))
        or (h_kv_local == 2 and tm >= 512 and (c_tok == 6144 or (c_tok >= 8192 and c_tok % 2048 == 0)))
    ):
        tm_eff = 2048
    else:
        _pkv_divs = (4096, 3840, 3200, 3072, 2880, 2688, 2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
        if (
            tm >= 512
            and c_tok >= 2304
            and (h_kv_local == 1 or c_tok % 512 != 0)
            and any(c_tok % d == 0 for d in _pkv_divs)
        ):
            tm_eff = next(d for d in _pkv_divs if c_tok % d == 0)
        else:
            tm_eff = next(
                t for t in (1024, 512, 256, 128, 64, 32, 16, 8) if t <= tm and c_tok % t == 0
            )
    if vmem_limit_mb is not None:
        eff_vmem_mb = vmem_limit_mb
    elif tm_eff >= 8192:
        eff_vmem_mb = 32
    elif tm_eff >= 4096:
        eff_vmem_mb = 32 if (h_kv_local == 2 and c_tok in (8192, 16384, 20480)) else (28 if (h_kv_local == 2 or c_tok in (6144, 8192, 10240, 12288, 15360, 28672)) else 24)
    elif tm_eff in (6400, 6720):
        eff_vmem_mb = 28 if h_kv_local == 1 else 24
    elif tm_eff == 5376:
        eff_vmem_mb = 32 if h_kv_local == 2 else 24
    elif tm_eff in (3456, 3600, 3840):
        eff_vmem_mb = 32 if h_kv_local == 2 else 24
    elif tm_eff in (2880, 3072, 3200):
        eff_vmem_mb = (32 if c_tok in (5760, 9600) else 28) if h_kv_local == 2 else 24
    elif tm_eff == 2688:
        eff_vmem_mb = 28 if h_kv_local == 2 else 20
    elif tm_eff >= 2048:
        eff_vmem_mb = 32 if (h_kv_local == 2 and c_tok not in (4096, 6144, 8192, 10240, 12288, 14336, 16384, 24576, 32768)) else (24 if h_kv_local == 2 else 20)
    elif tm_eff >= 1152:
        eff_vmem_mb = 32 if h_kv_local == 2 else 24
    else:
        eff_vmem_mb = 32
    use_u32_fast = True
    sub_tm = (
        512
        if (h_kv_local == 1 and c_tok == 8192 and tm_eff == 4096)
        else (
            256
            if (tm_eff > 256 and tm_eff % 256 == 0)
            else (next((t for t in (256, 128, 64, 32, 16, 8) if tm_eff % t == 0), tm_eff) if tm_eff > 256 else tm_eff)
        )
    )

    def _pack_kv_kernel(kv_in_ref, kv_out_ref):
        lane = lax.broadcasted_iota(jnp.int32, (sub_tm, 128), 1)
        is_lo = lane < 64
        kv_u32 = kv_out_ref.bitcast(jnp.uint32).at[0].reshape(tm_eff, 128)
        for m0 in range(0, tm_eff, sub_tm):
            m1 = m0 + sub_tm
            kv_u32[m0:m1, :] = _pack_rpa_kv_word(
                kv_in_ref[m0:m1, :], h_kv_local, is_lo, u32_fast=use_u32_fast
            )

    kv_buf = pl.pallas_call(
        _pack_kv_kernel,
        grid=(c_tok // tm_eff,),
        in_specs=[pl.BlockSpec((tm_eff, kv_cols), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((1, tm_eff, 4, 128), lambda i: (0, i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((1, c_tok, 4, 128), jnp.float8_e4m3fn),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
        ),
        name=f"pallas_pack_ulysses_kv_rpa_c{c_tok}_kv{kv_cols}_tm{tm_eff}",
    )(kv_2d)
    return kv_buf.reshape(c_tok, 1, 4, 128)


def pallas_pack_ulysses_qkv_for_rpa(
    q_2d: jax.Array,
    kv_2d: jax.Array,
    *,
    h_q_local: int = 8,
    h_kv_local: int = 1,
    tm: int = 512,
    vmem_limit_mb: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Packs post-A2A `q_2d [c_tok, Q]` & `kv_2d [c_tok, 2*KV]` into RPA v3 `rpa_layout`."""
    assert h_kv_local in (1, 2) and h_q_local % 2 == 0
    c_tok, q_size = q_2d.shape
    kv_cols = 2 * h_kv_local * HEAD_DIM
    assert q_size == h_q_local * HEAD_DIM and kv_2d.shape == (c_tok, kv_cols)
    num_q_slices = q_size // 128
    _pqkv_gen_hit = False
    if tm >= 512 and h_kv_local == 1 and c_tok in (20480, 24576, 28672):
        tm_eff = 4096
    elif tm >= 512 and h_kv_local == 1 and c_tok in (26880, 30720, 34560, 38400, 46080):
        tm_eff = 3840
    elif tm >= 512 and h_kv_local == 1 and c_tok == 13440:
        tm_eff = 3360
    elif tm >= 512 and h_kv_local == 1 and c_tok == 19200:
        tm_eff = 3200
    elif tm >= 512 and h_kv_local == 1 and c_tok in (11520, 17280, 28800):
        tm_eff = 2880
    elif tm >= 512 and h_kv_local == 1 and c_tok == 23040:
        tm_eff = 2560
    elif tm >= 512 and h_kv_local == 1 and c_tok == 3840:
        tm_eff = 1920
    elif tm >= 1024 and h_kv_local == 1 and c_tok >= 32768 and c_tok % 4096 == 0:
        tm_eff = 4096
    elif tm >= 512 and h_kv_local == 2 and c_tok == 26880:
        tm_eff = 2688
    elif tm >= 1024 and h_kv_local == 2 and c_tok == 20480:
        tm_eff = 2560
    elif tm >= 512 and h_kv_local == 2 and c_tok in (23040, 30720, 38400, 46080):
        tm_eff = 2560
    elif tm >= 512 and h_kv_local == 2 and c_tok == 34560:
        tm_eff = 2304
    elif tm >= 512 and h_kv_local == 2 and c_tok in (1920, 9600, 11520, 13440, 15360, 17280, 19200, 28800):
        tm_eff = 1920
    elif tm >= 512 and h_kv_local == 2 and c_tok == 6400:
        tm_eff = 1280
    elif tm >= 512 and (
        (h_kv_local == 1 and c_tok in (4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432))
        or (h_kv_local == 2 and c_tok in (12288, 14336, 16384, 18432, 20480, 24576))
        or (tm >= 1024 and c_tok >= 32768 and c_tok % 2048 == 0)
    ):
        tm_eff = 2048
    elif tm >= 512 and (
        (h_kv_local == 1 and c_tok == 15360)
        or (h_kv_local == 2 and c_tok in (3072, 6144, 7168, 8192, 15360))
    ):
        tm_eff = 1024
    else:
        _pqkv_divs = (4096, 3840, 3200, 3072, 2880, 2688, 2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152)
        _pqkv_cands = [d for d in _pqkv_divs if c_tok % d == 0 and (d % 256 == 0 or c_tok % 256 != 0)]
        if tm >= 512 and h_kv_local == 1 and c_tok >= 2304 and _pqkv_cands:
            tm_eff = _pqkv_cands[0]
            _pqkv_gen_hit = True
        else:
            tm_eff = next(
                t for t in (1024, 512, 256, 128, 64, 32, 16, 8) if t <= tm and c_tok % t == 0
            )
    if vmem_limit_mb is not None:
        eff_vmem_mb = vmem_limit_mb
    elif _pqkv_gen_hit:
        _pqkv_bytes = (1 if c_tok == tm_eff else 2) * tm_eff * (q_size * 6 + kv_cols + 512)
        eff_vmem_mb = min(62, max(28, math.ceil(_pqkv_bytes / (1 << 20)) + 8))
    elif tm_eff >= 4096:
        eff_vmem_mb = 36 if (h_kv_local == 1 and c_tok in (20480, 24576, 28672)) else (32 if c_tok < 65536 else 36)
    elif tm_eff >= 2048:
        eff_vmem_mb = (36 if c_tok in (20480, 23040, 26880, 30720, 34560, 38400, 46080) else (32 if c_tok == 12288 else 28)) if h_kv_local == 2 else (36 if c_tok in (11520, 13440, 17280, 19200, 23040, 26880, 28800, 30720, 34560, 38400, 46080) else (28 if c_tok in (6144, 10240, 18432) else 20))
    elif tm_eff == 1920 and h_kv_local == 2 and c_tok in (1920, 9600, 11520, 13440, 15360, 17280, 19200, 28800):
        eff_vmem_mb = 36
    elif tm_eff == 1280 and h_kv_local == 2 and c_tok == 6400:
        eff_vmem_mb = 28
    elif tm_eff == 1920 and h_kv_local == 1 and c_tok == 3840:
        eff_vmem_mb = 28
    elif tm_eff == 1024 and h_kv_local == 1 and c_tok == 15360:
        eff_vmem_mb = 24
    elif tm_eff == 1024 and h_kv_local == 2 and c_tok in (3072, 6144, 7168, 8192, 15360):
        eff_vmem_mb = 32 if c_tok == 8192 else (28 if c_tok == 6144 else (24 if c_tok in (3072, 7168) else 20))
    else:
        eff_vmem_mb = 16
    sub_tm = (
        512
        if (h_kv_local == 1 and ((c_tok == 15360 and tm_eff == 1024) or (c_tok in (6144, 10240, 18432) and tm_eff == 2048)))
        else (
            256
            if (
                (h_kv_local == 1 and tm_eff > 256 and tm_eff % 256 == 0)
                or (h_kv_local == 2 and c_tok == 12288 and tm_eff == 2048)
            )
            else (
                128
                if (h_kv_local == 2 and tm_eff > 128 and tm_eff % 128 == 0)
                else (next((t for t in (256, 128, 64, 32, 16, 8) if tm_eff % t == 0), tm_eff) if tm_eff > 256 else tm_eff)
            )
        )
    )

    def _pack_kernel(q_in_ref, kv_in_ref, q_out_ref, kv_out_ref):
        lane = lax.broadcasted_iota(jnp.int32, (sub_tm, 128), 1)
        is_lo = lane < 64
        k_mask_lo = jnp.where(is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000))
        k_mask_hi = jnp.where(is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF))

        q_words = (
            q_out_ref.bitcast(jnp.uint32)
            .at[0]
            .reshape(tm_eff * num_q_slices, 128)
        )
        kv_out_u32 = kv_out_ref.bitcast(jnp.uint32).at[0].reshape(tm_eff, 128)
        for m0 in range(0, tm_eff, sub_tm):
            m1 = m0 + sub_tm
            for s in range(num_q_slices):
                kv_head0 = (h_kv_local == 1) or (s < num_q_slices // 2)
                q_words[pl.ds(m0 * num_q_slices + s, sub_tm, stride=num_q_slices)] = (
                    _rpa_q_word_u32(
                        q_in_ref[m0:m1, s * 128 : (s + 1) * 128],
                        is_lo,
                        k_mask_lo if kv_head0 else k_mask_hi,
                    )
                )

            kv_out_u32[m0:m1, :] = _pack_rpa_kv_word(
                kv_in_ref[m0:m1, :], h_kv_local, is_lo, u32_fast=True
            )

    q_5d, kv_buf = pl.pallas_call(
        _pack_kernel,
        grid=(c_tok // tm_eff,),
        in_specs=[
            pl.BlockSpec((tm_eff, q_size), lambda i: (i, 0)),
            pl.BlockSpec((tm_eff, kv_cols), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, tm_eff, num_q_slices, 2, 128), lambda i: (0, i, 0, 0, 0)),
            pl.BlockSpec((1, tm_eff, 4, 128), lambda i: (0, i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((1, c_tok, num_q_slices, 2, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, c_tok, 4, 128), jnp.float8_e4m3fn),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
        ),
        name=f"pallas_pack_ulysses_rpa_c{c_tok}_q{q_size}_kv{kv_cols}_tm{tm_eff}",
    )(q_2d, kv_2d)
    return q_5d, kv_buf.reshape(c_tok, 1, 4, 128)


def pallas_ulysses_local_gate(
    x_fp8_shard: jax.Array,
    w_gate_fp8: jax.Array,
    w_gate_sc_2d: jax.Array,
    *,
    tm: int = 256,
    bn: int = 1024,
    vmem_limit_mb: int = 48,
    _allow_pad: bool = True,
) -> jax.Array:
    """Token-local Gate projection (`[c_k, H] fp8 @ [H, H] fp8 -> bf16[c_k, H]`).

    Keeps each `t_blk <= 1024` input block resident in VMEM across output column tiles `bn`
    so `x_fp8_shard` and `w_gate_fp8` are each read once from HBM.
    """
    c_k, k_dim = x_fp8_shard.shape
    if w_gate_fp8.ndim == 3:
        wg_tp, w_k, wg_q = w_gate_fp8.shape
        n_dim = wg_tp * wg_q
        w_gate_fp8 = jnp.moveaxis(w_gate_fp8, 0, 1).reshape(w_k, n_dim)
    else:
        w_k, n_dim = w_gate_fp8.shape
    assert w_k == k_dim
    eff_vmem_mb = vmem_limit_mb
    eff_bn_req = bn
    use_w_one_buf = False
    _fg_tb768 = (10752, 12288, 15360, 18432, 19200, 23040, 24576, 26880, 30720, 34560, 38400, 46080)
    _fg_tb640 = (9600, 11520, 13440, 17280, 28800)
    _fg_tb512 = (14336, 16384, 20480, 32768)
    _fg_tp8_skip = (9600, 10752, 11520, 12288, 14336)
    if (
        bn == 1024
        and vmem_limit_mb == 48
        and k_dim <= 8192
        and n_dim >= 4096
        and n_dim % 4096 == 0
        and (
            (n_dim == 4096 and (c_k in (_fg_tb768 + _fg_tb640 + _fg_tb512) or (c_k >= 12288 and any(c_k % d == 0 for d in (768, 640, 512)))))
            or (n_dim == 8192 and (c_k in (_fg_tb768 + _fg_tb640 + _fg_tb512) or (c_k >= 15360 and any(c_k % d == 0 for d in (768, 640, 512)))) and c_k not in _fg_tp8_skip)
        )
    ):
        use_w_one_buf = True
        eff_bn_req = 4096
        if c_k in _fg_tb768 or (c_k not in (_fg_tb640 + _fg_tb512) and c_k % 768 == 0):
            eff_vmem_mb = 60
        elif c_k in _fg_tb640 or (n_dim == 8192 and c_k == 20480) or (c_k not in _fg_tb512 and c_k % 640 == 0):
            eff_vmem_mb = 58
        else:
            eff_vmem_mb = 56
    elif bn == 1024 and vmem_limit_mb == 48 and k_dim <= 8192:
        if n_dim >= 8192 and n_dim % 2048 == 0:
            if c_k in (1920, 3840, 5760, 7680, 9600, 10752, 11520, 19200):
                eff_bn_req = 2048
                eff_vmem_mb = 56
            elif c_k == 6400:
                eff_vmem_mb = 44
            elif c_k in (2560, 3584):
                eff_bn_req = 2048
                eff_vmem_mb = 52
            elif c_k in (1152, 2816):
                eff_bn_req = 2048
                eff_vmem_mb = 48
            elif c_k == 1280:
                eff_vmem_mb = 44
            elif c_k <= 512:
                eff_vmem_mb = 24
            elif c_k <= 1024:
                eff_vmem_mb = 32
        elif c_k <= 512 and n_dim <= 8192:
            eff_vmem_mb = 24
        elif (c_k <= 1024 or (c_k == 1280 and n_dim <= 4096)) and n_dim <= 8192:
            eff_vmem_mb = 32
        elif n_dim <= 4096 and c_k == 1152:
            eff_bn_req = 2048
            eff_vmem_mb = 44
        elif n_dim <= 4096 and c_k == 1920:
            eff_vmem_mb = 36
        elif n_dim <= 4096 and c_k == 2816:
            eff_vmem_mb = 32
        elif n_dim <= 4096 and c_k == 6400:
            eff_vmem_mb = 48
        elif n_dim <= 4096 and c_k in (1408, 1664, 2048, 3072, 3840, 4096, 5760, 7680, 9600, 11520, 13440, 16384, 17280, 19200, 20480):
            eff_vmem_mb = 40
    eff_bn = next(b for b in (eff_bn_req, 1024, 512, 256, 128) if b <= n_dim and n_dim % b == 0)
    if eff_bn != 4096:
        use_w_one_buf = False

    _gate_divs = (1280, 1024, 768, 640, 512)
    if (
        _allow_pad
        and bn == 1024
        and vmem_limit_mb == 48
        and k_dim <= 8192
        and n_dim >= 4096
        and n_dim % 4096 == 0
        and (
            c_k == 48
            or (c_k >= 72 and c_k % 8 == 0 and c_k % 128 != 0)
            or c_k in (1408, 1664, 3456)
        )
    ):
        _gate_cpad_pre = None
        if c_k == 48:
            _gate_cpad_pre = 64
        elif c_k >= 72 and c_k % 128 != 0:
            _g_next = ((c_k + 127) // 128) * 128
            if c_k <= 1088:
                _gate_cpad_pre = 1280 if c_k == 1056 else _g_next
            elif 1280 < c_k <= 1376:
                _gate_cpad_pre = 1536
            elif 1568 <= c_k <= 1632:
                _gate_cpad_pre = 1792 if (c_k == 1600 and n_dim == 8192) else 1920
            elif c_k == 1728:
                _gate_cpad_pre = 1792
            else:
                _g_divs = _gate_divs + ((384,) if c_k < 3072 else ())
                if any(_g_next % d == 0 for d in _g_divs):
                    _gate_cpad_pre = _g_next
                else:
                    _gate_cpad_pre = _find_prime_pad(_g_next - 128, _gate_divs) or _g_next
        elif c_k in (1408, 1664):
            _gate_cpad_pre = _find_prime_pad(c_k, _gate_divs)
        elif c_k == 3456:
            _gate_cpad_pre = 3840
        if _gate_cpad_pre is not None:
            return pallas_ulysses_local_gate(
                jnp.pad(x_fp8_shard, ((0, _gate_cpad_pre - c_k), (0, 0))),
                w_gate_fp8,
                w_gate_sc_2d,
                tm=tm,
                bn=bn,
                vmem_limit_mb=vmem_limit_mb,
                _allow_pad=False,
            )[:c_k, :]

    if use_w_one_buf:
        t_blk = (
            768
            if (c_k in _fg_tb768 or (c_k not in (_fg_tb640 + _fg_tb512) and c_k % 768 == 0))
            else (640 if (c_k in _fg_tb640 or (n_dim == 8192 and c_k == 20480) or (c_k not in _fg_tb512 and c_k % 640 == 0)) else 512)
        )
    elif c_k <= 1024:
        t_blk = c_k
    elif n_dim >= 8192 and n_dim % 2048 == 0 and bn == 1024 and vmem_limit_mb == 48 and c_k in (1152, 1280, 1920, 2560, 2816, 3584, 3840, 5760, 6400, 7680, 9600, 10752, 11520, 19200):
        t_blk = (
            1280 if c_k in (1280, 6400)
            else (384 if c_k == 1152 else (640 if c_k in (1920, 5760, 9600, 19200) else (256 if c_k == 2816 else (768 if c_k in (3840, 7680, 10752, 11520) else 512))))
        )
    elif n_dim <= 4096 and bn == 1024 and vmem_limit_mb == 48 and c_k in (1152, 1408, 1664, 1920, 2816, 3840, 5760, 6400, 7680, 9600, 11520, 13440, 16384, 17280, 19200, 20480):
        t_blk = (
            384 if c_k == 1152
            else (704 if c_k == 1408 else (832 if c_k == 1664 else (640 if c_k in (1920, 5760, 9600, 13440, 17280, 19200) else (256 if c_k == 2816 else (1280 if c_k == 6400 else (1024 if c_k in (16384, 20480) else 768))))))
        )
    else:
        t_blk = next(
            (t for t in range(1024, 0, -64) if c_k % t == 0),
            next(t for t in (1024, 512, 256, 128, 64, 32, 16, 8) if c_k % t == 0),
        )
        if (
            _allow_pad
            and bn == 1024
            and vmem_limit_mb == 48
            and k_dim <= 8192
            and n_dim >= 4096
            and n_dim % 4096 == 0
            and c_k >= 2176
            and t_blk < 512
        ):
            _gate_cpad = _find_prime_pad(c_k, _gate_divs)
            if _gate_cpad is not None:
                return pallas_ulysses_local_gate(
                    jnp.pad(x_fp8_shard, ((0, _gate_cpad - c_k), (0, 0))),
                    w_gate_fp8,
                    w_gate_sc_2d,
                    tm=tm,
                    bn=bn,
                    vmem_limit_mb=vmem_limit_mb,
                    _allow_pad=False,
                )[:c_k, :]
    tm_eff = next(
        t for t in (256, 128, 64, 32, 16, 8) if t <= tm and t_blk % t == 0
    )
    num_blk = c_k // t_blk
    num_j = n_dim // eff_bn

    if use_w_one_buf:
        def _gate_kernel_w1(x_ref, w_hbm, w_sc_ref, out_ref, w_vmem, w_sem):
            j = pl.program_id(0)
            blk = pl.program_id(1)

            @pl.when(blk == 0)
            def _load_w():
                pltpu.make_async_copy(
                    w_hbm.at[:, pl.ds(j * eff_bn, eff_bn)], w_vmem, w_sem
                ).start()
                pltpu.make_async_copy(
                    w_hbm.at[:, pl.ds(j * eff_bn, eff_bn)], w_vmem, w_sem
                ).wait()

            sc = w_sc_ref[...]
            w_tile = w_vmem[...]
            for m0 in range(0, t_blk, tm_eff):
                m1 = m0 + tm_eff
                acc = jnp.dot(x_ref[m0:m1, :], w_tile, preferred_element_type=jnp.float32)
                out_ref[m0:m1, :] = (acc * sc).astype(jnp.bfloat16)

        any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
        return pl.pallas_call(
            _gate_kernel_w1,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_j, num_blk),
                in_specs=[
                    pl.BlockSpec((t_blk, k_dim), lambda j, blk: (blk, 0)),
                    any_spec,
                    pl.BlockSpec((1, eff_bn), lambda j, blk: (0, j)),
                ],
                out_specs=pl.BlockSpec((t_blk, eff_bn), lambda j, blk: (blk, j)),
                scratch_shapes=[
                    pltpu.VMEM((k_dim, eff_bn), w_gate_fp8.dtype),
                    pltpu.SemaphoreType.DMA,
                ],
            ),
            out_shape=jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary", "arbitrary"),
                vmem_limit_bytes=eff_vmem_mb * (1 << 20),
            ),
            name=f"pallas_ulysses_gate_c{c_k}_n{n_dim}_tb{t_blk}_bn{eff_bn}_fg_w1",
        )(x_fp8_shard, w_gate_fp8, w_gate_sc_2d)

    def _gate_kernel(x_ref, w_ref, w_sc_ref, out_ref):
        sc = w_sc_ref[...]
        for m0 in range(0, t_blk, tm_eff):
            m1 = m0 + tm_eff
            acc = jnp.dot(x_ref[m0:m1, :], w_ref[...], preferred_element_type=jnp.float32)
            out_ref[m0:m1, :] = (acc * sc).astype(jnp.bfloat16)

    return pl.pallas_call(
        _gate_kernel,
        grid=(num_blk, num_j),
        in_specs=[
            pl.BlockSpec((t_blk, k_dim), lambda blk, j: (blk, 0)),
            pl.BlockSpec((k_dim, eff_bn), lambda blk, j: (0, j)),
            pl.BlockSpec((1, eff_bn), lambda blk, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((t_blk, eff_bn), lambda blk, j: (blk, j)),
        out_shape=jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=eff_vmem_mb * (1 << 20),
        ),
        name=f"pallas_ulysses_gate_c{c_k}_n{n_dim}_tb{t_blk}_bn{eff_bn}",
    )(x_fp8_shard, w_gate_fp8, w_gate_sc_2d)


def build_a1_ulysses_peers(
    tp_deg: int,
    tp_axis: str = "model",
    me_val: jax.Array | None = None,
) -> jax.Array:
    """Returns per-core ``int32[tp_deg]`` torus peer schedule ending at self ``me``.

    Can be computed once at prefill entry and passed via ``peers_1d`` into
    ``pallas_a1_ulysses_qkv_gate_async_a2a`` to avoid per-layer ``pallas_axis_index_1d``
    launches across all layers.
    """
    if me_val is None:
        me_val = pallas_axis_index_1d(tp_axis)[0] if tp_deg > 1 else jnp.int32(0)
    else:
        me_val = jnp.asarray(me_val, dtype=jnp.int32).reshape(())
    if tp_deg == 16:
        d0 = (14, 15, 6, 10, 12, 7, 11, 13, 2, 4, 8, 3, 5, 9, 1, 0)
        d1 = (15, 14, 10, 12, 6, 11, 13, 7, 4, 8, 2, 5, 9, 3, 1, 0)
        d_sel = jnp.where(
            (me_val & 1) == 0,
            jnp.asarray(d0, dtype=jnp.int32),
            jnp.asarray(d1, dtype=jnp.int32),
        )
        return lax.bitwise_xor(me_val, d_sel)
    if tp_deg == 8:
        d0 = (6, 7, 2, 4, 3, 5, 1, 0)
        d1 = (7, 6, 4, 2, 5, 3, 1, 0)
        d_sel = jnp.where(
            (me_val & 1) == 0,
            jnp.asarray(d0, dtype=jnp.int32),
            jnp.asarray(d1, dtype=jnp.int32),
        )
        return lax.bitwise_xor(me_val, d_sel)
    if tp_deg > 1 and (tp_deg & (tp_deg - 1)) == 0:
        d_seq = tuple(
            sorted(range(1, tp_deg), key=lambda x: (-bin(x).count("1"), -x))
        ) + (0,)
        return lax.bitwise_xor(me_val, jnp.asarray(d_seq, dtype=jnp.int32))
    if tp_deg > 1:
        d_off = tuple(range(1, tp_deg)) + (0,)
        return lax.rem(me_val + jnp.asarray(d_off, dtype=jnp.int32), tp_deg)
    return jnp.zeros((1,), dtype=jnp.int32)


def _emit_kv_to_vmem(
    kv_send_vmem,
    qslot: int,
    m0: int,
    m1: int,
    acc_kv: jax.Array,
    cos_m: jax.Array | None,
    sin_m: jax.Array | None,
    *,
    is_lo: jax.Array,
    mask_lo: jax.Array | None,
    mask_hi: jax.Array | None,
    lane: jax.Array,
    h_kv_local: int,
    use_rope: bool,
    rope_mode: str,
    kv_unit_scale: bool,
    inv_k_scale: float,
    inv_v_scale: float,
    use_fast_norm: bool = False,
    vpu_1rsqrt: bool = False,
    even_mask: jax.Array | None = None,
) -> None:
    """Applies KV RMSNorm, optional RoPE, and FP8 quant into `kv_send_vmem[qslot, m0:m1]`."""
    if h_kv_local == 1:
        sq_kv = acc_kv * acc_kv
        sq_lo = (
            jnp.sum(jnp.where(is_lo, sq_kv, 0.0), axis=1, keepdims=True) * (1.0 / 64.0)
            if vpu_1rsqrt
            else jnp.sum(sq_kv * mask_lo, axis=1, keepdims=True) * (1.0 / 64.0)
        )
        inv_rms_kv = jnp.where(is_lo, lax.rsqrt(sq_lo + 1e-5), 1.0)
        kv_norm = (acc_kv * inv_rms_kv).astype(jnp.bfloat16).astype(jnp.float32)
        if use_rope:
            cos_kv = jnp.where(is_lo, cos_m, 1.0)
            sin_kv = jnp.where(is_lo, sin_m, 0.0)
            kv_rot_f32 = _rope_128_vreg(
                kv_norm,
                cos_kv,
                sin_kv,
                lane,
                rope_mode=rope_mode,
                even_mask=even_mask,
            ).astype(jnp.float32)
        else:
            kv_rot_f32 = kv_norm
        if not kv_unit_scale:
            kv_rot_f32 = kv_rot_f32 * jnp.where(is_lo, inv_k_scale, inv_v_scale)
        kv_send_vmem[qslot, m0:m1, :] = jnp.clip(
            kv_rot_f32, -FP8_MAX, FP8_MAX
        ).astype(jnp.float8_e4m3fn)
    else:
        k_pair = acc_kv[:, 0:128]
        v_pair = acc_kv[:, 128:256].astype(jnp.bfloat16)
        k_norm = _dual_head_rmsnorm_128(
            k_pair,
            is_lo,
            mask_lo,
            mask_hi,
            1.0,
            eps=1e-5,
            fast_6roll=use_fast_norm,
            vpu_1rsqrt=vpu_1rsqrt,
        )
        k_rot_f32 = (
            _rope_128_vreg(
                k_norm,
                cos_m,
                sin_m,
                lane,
                rope_mode=rope_mode,
                even_mask=even_mask,
            ).astype(jnp.float32)
            if use_rope
            else k_norm
        )
        kv_send_vmem[qslot, m0:m1, 0:128] = jnp.clip(
            k_rot_f32 * inv_k_scale, -FP8_MAX, FP8_MAX
        ).astype(jnp.float8_e4m3fn)
        kv_send_vmem[qslot, m0:m1, 128:256] = jnp.clip(
            v_pair.astype(jnp.float32) * inv_v_scale, -FP8_MAX, FP8_MAX
        ).astype(jnp.float8_e4m3fn)


def pallas_a1_ulysses_qkv_gate_async_a2a(
    x_fp8_shard: jax.Array,
    w_qkv_3d: jax.Array,
    w_qkv_sc_3d: jax.Array,
    w_gate_fp8: jax.Array,
    w_gate_sc_2d: jax.Array,
    cos_own: jax.Array | None = None,
    sin_own: jax.Array | None = None,
    *,
    h_q_local: int = 8,
    h_kv_local: int = 1,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    fold_q_scale: bool = False,
    q_out_dtype: jnp.dtype = jnp.bfloat16,
    q_exp_scale: float | None = None,
    rope_mode: str = "interleaved_roll",
    has_rope: bool = True,
    tp_axis: str = "model",
    peers_1d: jax.Array | None = None,
    max_q_slots: int = 16,
    vmem_limit_mb: int = 62,
    _allow_pad: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused A1 Ulysses QKV+Norm+RoPE + async P2P A2A overlapped with local Gate.

    Reads ``x_fp8_shard`` once per ``t_blk <= 1024`` block and interleaves per-rank Gate
    slices ``d`` with XOR peer QKV+Norm(+optional RoPE when ``has_rope=True``) +
    ``make_async_remote_copy`` A2A pushes using up to ``max_q_slots`` (16) VMEM send
    slots so ICI transfers overlap MXU compute at 0-ULP bit-exact parity with
    ``pallas_a1_ulysses_qkv_local`` + ``lax.all_to_all`` + ``pallas_ulysses_local_gate``.
    """
    use_rope = bool(has_rope)
    if use_rope:
        assert cos_own is not None and sin_own is not None
    q_dtype = jnp.dtype(q_out_dtype)
    assert q_dtype in (jnp.bfloat16, jnp.float8_e4m3fn), (
        f"Unsupported q_out_dtype: {q_dtype}"
    )
    is_fp8_q = q_dtype == jnp.float8_e4m3fn
    q_elem_bytes = 1 if is_fp8_q else 2

    assert h_kv_local in (1, 2) and h_q_local % 2 == 0
    c_k, k_dim = x_fp8_shard.shape
    tp_deg, w_k, qkv_cols = w_qkv_3d.shape
    wg_3d = w_gate_fp8.ndim == 3
    if wg_3d:
        wg_tp, wg_k, wg_q = w_gate_fp8.shape
        n_dim = wg_tp * wg_q
    else:
        wg_k, n_dim = w_gate_fp8.shape
    assert w_k == k_dim and wg_k == k_dim
    q_size = h_q_local * HEAD_DIM
    kv_cols = 2 * h_kv_local * HEAD_DIM
    assert qkv_cols == q_size + kv_cols and n_dim == tp_deg * q_size
    if wg_3d:
        assert wg_tp == tp_deg and wg_q == q_size
    assert (
        (q_size <= 512 or (tp_deg == 8 and q_size <= 1024))
        and c_k >= 64
        and c_k % 64 == 0
    )

    num_q_slices = q_size // 128
    # Multi-block native-X + deferred-drain blocking:
    # - TP=16 (q<=512, h_kv=1): c_k>=2048 & %1024==0 uses tb=1024 (ns=16, use_native_x=True);
    #   c_k>=1024 & %512==0 (1024, 1536) uses tb=512 (ns=16, use_native_x=True).
    # - TP=8 (q=1024, h_kv=2): fp8 Q halves Q-slot VMEM so c_k=1024 uses tb=1024 (ns=8)
    #   and c_k>=1536 uses tb=512 (ns=16); bf16 Q uses tb=512 (ns=12) or c_k=512 tb=256 (ns=16).
    wg_one_buf = False
    wqkv_one_buf = False
    _ck64_cfg = None
    if c_k % 128 == 64:
        _tp16_ok = tp_deg == 16 and h_kv_local == 1 and q_size <= 512
        _tp8_ok = tp_deg == 8 and h_kv_local == 2 and q_size > 512
        _hw_ok = k_dim <= 8192 and k_dim % 8 == 0 and q_size % 128 == 0 and vmem_limit_mb >= 62
        if c_k == 64 and _tp16_ok and _hw_ok:
            t_blk = 64
            num_q_slots = min(max_q_slots, 16)
            _ck64_cfg = (64, 64, True, 0, False, 0, False, False, 32)
        elif c_k in (192, 320, 448, 576, 960) and (is_fp8_q or c_k == 192) and _hw_ok and (_tp16_ok or _tp8_ok):
            t_blk = c_k
            _tm_64 = {192: 192, 320: 160, 448: 224, 576: 192, 960: 192}[c_k]
            if _tp16_ok and c_k <= 448:
                num_q_slots = min(max_q_slots, 16 if c_k == 192 else 8)
                _ck64_cfg = (_tm_64, c_k, True, 0, False, 0, False, False, 48)
            elif _tp16_ok:
                num_q_slots = min(max_q_slots, 8)
                wg_one_buf = True
                wqkv_one_buf = True
                _ck64_cfg = (_tm_64, c_k, False, 512, True, 0, False, False, 56)
            else:
                num_q_slots = min(max_q_slots, 8 if c_k <= 448 else 4)
                wg_one_buf = True
                wqkv_one_buf = True
                _ck64_cfg = (_tm_64, c_k, False, 512, True, 512, True, False, 62 if c_k >= 576 else 56)
        elif _allow_pad:
            if c_k >= 2112 and _hw_ok and (_tp16_ok or _tp8_ok):
                _c64_divs = (
                    ((1536, 1408, 1280, 1152, 1024, 896) if is_fp8_q else (896, 640, 512))
                    if tp_deg == 8
                    else ((2304, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024) if is_fp8_q else (1024, 768, 512))
                )
                _cpad64 = _find_prime_pad(c_k - 64, _c64_divs)
                _pad_amt = (_cpad64 - c_k) if _cpad64 is not None else 64
            elif not is_fp8_q and _tp16_ok and _hw_ok and c_k in (1344, 1600):
                _pad_amt = 192
            else:
                _pad_amt = 64
            x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_pad_amt, x_fp8_shard, cos_own, sin_own, use_rope)
            q_p, kv_p, g_p = pallas_a1_ulysses_qkv_gate_async_a2a(
                x_p_in, w_qkv_3d, w_qkv_sc_3d, w_gate_fp8, w_gate_sc_2d, cs_p_in, sn_p_in,
                h_q_local=h_q_local, h_kv_local=h_kv_local, k_scale=k_scale, v_scale=v_scale,
                fold_q_scale=fold_q_scale, q_out_dtype=q_out_dtype, q_exp_scale=q_exp_scale,
                rope_mode=rope_mode, has_rope=has_rope, tp_axis=tp_axis, peers_1d=peers_1d,
                max_q_slots=max_q_slots, vmem_limit_mb=vmem_limit_mb, _allow_pad=False,
            )
            return q_p[:, :c_k, :], kv_p[:, :c_k, :], g_p[:c_k, :]
        else:
            t_blk = 64
            num_q_slots = min(max_q_slots, tp_deg)
            _ck64_cfg = (64, 64, False, 0, False, 0, False, False, vmem_limit_mb)
    elif q_size > 512:
        if (
            is_fp8_q
            and tp_deg == 8
            and c_k == 2048
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 2048
            num_q_slots = min(max_q_slots, 6)
            wg_one_buf = True
            wqkv_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k in (6144, 7680, 9216, 12288, 15360, 18432, 24576, 30720)
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 1536
            num_q_slots = min(max_q_slots, 4)
            wg_one_buf = True
            wqkv_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k == 20480
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 1280
            num_q_slots = min(max_q_slots, 4)
            wg_one_buf = True
            wqkv_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k == 1664
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 1664
            num_q_slots = min(max_q_slots, 2)
            wg_one_buf = True
            wqkv_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k >= 2048
            and c_k < 10240
            and c_k % 1024 == 0
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 1024
            if c_k == 4096 and not use_rope:
                num_q_slots = min(max_q_slots, 12)
                wqkv_one_buf = True
            else:
                num_q_slots = min(max_q_slots, 8)
            wg_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k in (
                640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1792, 1920,
                2560, 2688, 2816, 3072, 3584, 3840, 4608, 5120, 5760, 6400, 7680, 8064,
                9600, 10368, 10752, 11520, 13440, 17280, 19200, 23040, 26880, 28800, 34560, 38400, 46080,
            )
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            _tp8_tb = {
                1536: (1536, 6, False),
                1792: (896, 8, False),
                1920: (640, 8, False),
                2560: (640, 8, False),
                2688: (896, 8, False),
                2816: (1408, 4, True),
                3072: (1536, 4, True),
                3584: (896, 6, False),
                3840: (1280, 6, True),
                4608: (1536, 4, True),
                5120: (1280, 4, True),
                5760: (1152, 6, True),
                6400: (1280, 4, True),
                8064: (1152, 6, True),
                9600: (640, 12, True),
                10368: (1152, 6, True),
                10752: (1536, 4, True),
                11520: (1152, 6, True),
                13440: (896, 12, True),
                17280: (1152, 6, True),
                19200: (1280, 4, True),
                23040: (1536, 4, True),
                26880: (1280, 4, True),
                28800: (1152, 6, True),
                34560: (1152, 4, True),
                38400: (1536, 4, True),
                46080: (1536, 4, True),
            }
            t_blk, _def_mq8, wqkv_one_buf = _tp8_tb.get(c_k, (c_k, 8, False))
            num_q_slots = min(max_q_slots, _def_mq8)
            wg_one_buf = True
        elif (
            is_fp8_q and tp_deg == 8 and c_k >= 2048 and (c_k % 1024 != 0 or c_k >= 10240)
            and k_dim <= 8192 and k_dim % 8 == 0 and q_size % 128 == 0 and vmem_limit_mb >= 62
            and any(c_k % d == 0 for d in (1536, 1408, 1280, 1152))
        ):
            t_blk = next(d for d in (1536, 1408, 1280, 1152) if c_k % d == 0)
            num_q_slots = min(max_q_slots, 4)
            wg_one_buf = True
            wqkv_one_buf = True
        elif (
            is_fp8_q and tp_deg == 8 and c_k >= 2048 and c_k % 1024 != 0
            and k_dim <= 8192 and k_dim % 8 == 0 and q_size % 128 == 0 and vmem_limit_mb >= 62
            and c_k % 896 == 0
        ):
            t_blk = 896
            num_q_slots = min(max_q_slots, 8)
            wg_one_buf = True
        elif (
            is_fp8_q
            and tp_deg == 8
            and c_k >= 10240
            and c_k % 1024 == 0
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = 1024
            if c_k in (16384, 32768):
                num_q_slots = min(max_q_slots, 12)
                wqkv_one_buf = True
            else:
                num_q_slots = min(max_q_slots, 8)
            wg_one_buf = True
        elif (
            not is_fp8_q
            and tp_deg == 8
            and c_k in (256, 384, 640, 768, 896, 1024, 1280, 1408, 1536, 1664, 2048, 2304, 2560, 2816, 3072, 3840, 4096, 5376, 6144, 6400)
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            _tp8_bf_map = {
                256: (256, 16, True),
                384: (384, 8, True),
                640: (640, 4, True),
                768: (384, 8, True),
                896: (896, 4, True),
                1024: (512, 12, True),
                1280: (640, 8, True),
                1408: (1408, 4, True),
                1536: (384, 12, True),
                1664: (1664, 4, True),
                2048: (512, 12, False),
                2304: (768, 8, False),
                2560: (512, 8, True),
                2816: (1408, 4, True),
                3072: (512, 8, False),
                3840: (768, 8, False),
                4096: (512, 8, True),
                5376: (768, 8, False),
                6144: (512, 12, True),
                6400: (640, 4, True),
            }
            t_blk, _ns8, wqkv_one_buf = _tp8_bf_map[c_k]
            num_q_slots = min(max_q_slots, _ns8)
            wg_one_buf = True
        elif (
            not is_fp8_q
            and tp_deg == 8
            and c_k >= 2048
            and c_k % 256 != 0
            and c_k % 384 != 0
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
            and any(c_k % d == 0 for d in (896, 640))
        ):
            t_blk = next(d for d in (896, 640) if c_k % d == 0)
            num_q_slots = min(max_q_slots, 4)
            wg_one_buf = True
            wqkv_one_buf = True
        elif is_fp8_q and c_k == 512 and tp_deg <= 8 and vmem_limit_mb >= 62:
            t_blk = c_k
            num_q_slots = min(max_q_slots, 8)
            if tp_deg == 8 and k_dim <= 8192 and k_dim % 8 == 0 and q_size % 128 == 0:
                wg_one_buf = True
                wqkv_one_buf = True
        elif c_k >= 1024 and c_k % 512 == 0 and vmem_limit_mb >= 62:
            t_blk = 512
            num_q_slots = min(max_q_slots, 16 if is_fp8_q else 12)
        elif c_k == 512 and tp_deg <= 8 and vmem_limit_mb >= 62:
            t_blk = 256
            num_q_slots = min(max_q_slots, 16)
        elif c_k >= 1536 and c_k % 768 == 0:
            t_blk = 768
            num_q_slots = min(max_q_slots, tp_deg)
        else:
            t_blk = next(
                t for t in range(min(512, c_k), 0, -64) if c_k % t == 0 and t % 128 == 0
            )
            num_q_slots = min(max_q_slots, tp_deg)
    elif (
        is_fp8_q
        and c_k >= 2048
        and c_k % 2048 == 0
        and not (use_rope and c_k == 24576)
        and h_kv_local == 1
        and tp_deg == 16
        and k_dim <= 8192
        and vmem_limit_mb >= 62
    ):
        t_blk = 2048
        if k_dim % 8 == 0 and q_size % 128 == 0:
            num_q_slots = min(max_q_slots, 4 if (use_rope and c_k in (8192, 12288, 32768)) else 8)
            wg_one_buf = True
            if c_k >= 4096:
                wqkv_one_buf = True
        else:
            num_q_slots = min(max_q_slots, 12 if c_k >= 4096 else 8)
    elif (
        is_fp8_q
        and c_k == 3072
        and h_kv_local == 1
        and tp_deg == 16
        and k_dim <= 8192
        and vmem_limit_mb >= 62
    ):
        t_blk = 3072
        num_q_slots = min(max_q_slots, 4 if use_rope else 6)
    elif (
        is_fp8_q
        and c_k in (896, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2304, 2560, 2816, 3456, 3584, 3840, 4608, 5120, 5376, 5760, 6400, 6912, 7680, 9216, 9600, 10368, 10752, 11520, 12800, 13440, 14336, 15360, 17280, 18432, 19200, 23040, 24576, 26880, 28800, 30720, 34560, 38400, 46080)
        and h_kv_local == 1
        and tp_deg == 16
        and k_dim <= 8192
        and vmem_limit_mb >= 62
    ):
        _tp16_tb = {
            896: (896, 8),
            1152: (1152, 8),
            1280: (1280, 16),
            1408: (1408, 8),
            1536: (1536, 16),
            1664: (1664, 8),
            1792: (1792, 16),
            1920: (1920, 8),
            2304: (1152, 8),
            2560: (2560, 4 if use_rope else 6),
            2816: (1408, 8),
            3584: (1792, 6),
            3456: (1152, 8),
            3840: (1920, 6) if not use_rope else (1280, 12),
            4608: (1536, 8),
            5120: (1280, 8),
            5376: (1792, 6),
            5760: (1920, 6),
            6400: (1280, 12),
            6912: (1152, 8),
            7680: (1920, 4),
            9216: (1536, 8),
            9600: (1920, 4),
            10368: (1152, 8),
            10752: (1792, 6),
            11520: (1920, 4),
            12800: (2560, 4),
            13440: (1920, 6),
            14336: (1792, 4),
            15360: (1920, 6),
            17280: (1920, 6),
            18432: (2304, 4),
            19200: (1920, 6),
            23040: (2304, 4),
            24576: (3072, 4),
            26880: (1920, 8),
            28800: (1920, 4) if use_rope else (1920, 8),
            30720: (1920, 8),
            34560: (2304, 4),
            38400: (1920, 4) if use_rope else (1920, 8),
            46080: (2304, 4),
        }
        t_blk, _def_mq = _tp16_tb[c_k]
        if is_fp8_q and c_k == 896:
            num_q_slots = min(max_q_slots, 8)
        else:
            num_q_slots = min(max_q_slots, _def_mq)
        if k_dim % 8 == 0 and q_size % 128 == 0:
            wg_one_buf = c_k != 896
            if c_k in (11520, 12800, 15360) or (c_k in (5760, 9600, 10752, 13440, 17280, 18432, 19200, 23040, 24576, 26880, 28800, 30720, 34560, 38400, 46080) and use_rope):
                wqkv_one_buf = True
    elif (
        is_fp8_q and h_kv_local == 1 and tp_deg == 16 and c_k >= 3328
        and k_dim <= 8192 and k_dim % 8 == 0 and q_size % 128 == 0 and vmem_limit_mb >= 62
        and any(c_k % d == 0 for d in (2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152))
    ):
        t_blk = next(d for d in (2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152) if c_k % d == 0)
        num_q_slots = min(max_q_slots, 4 if t_blk >= 1920 else (6 if t_blk == 1792 else 8))
        wg_one_buf = True
        if t_blk >= 1920 and use_rope:
            wqkv_one_buf = True
    elif (
        ((is_fp8_q and c_k >= 1024) or c_k >= 2048)
        and c_k % 1024 == 0
        and h_kv_local == 1
        and tp_deg == 16
        and k_dim <= 8192
        and vmem_limit_mb >= 62
    ):
        t_blk = 1024
        num_q_slots = min(max_q_slots, tp_deg)
    elif (
        not is_fp8_q
        and h_kv_local == 1
        and tp_deg == 16
        and c_k in (1152, 1408, 1664)
        and k_dim <= 8192
        and k_dim % 8 == 0
        and q_size % 128 == 0
        and vmem_limit_mb >= 62
    ):
        _tp16_bf_map = {
            1152: (1152, 8, False),
            1408: (1408, 4, False),
            1664: (1664, 4, False),
        }
        t_blk, _ns16, wqkv_one_buf = _tp16_bf_map[c_k]
        num_q_slots = min(max_q_slots, _ns16)
        wg_one_buf = True
    elif (
        not is_fp8_q
        and h_kv_local == 1
        and tp_deg == 16
        and c_k >= 2304
        and c_k % 256 != 0
        and c_k % 384 != 0
        and c_k % 640 != 0
        and c_k % 896 != 0
        and k_dim <= 8192
        and k_dim % 8 == 0
        and q_size % 128 == 0
        and vmem_limit_mb >= 62
        and any(c_k % d == 0 for d in (1664, 1408))
    ):
        t_blk = next(d for d in (1664, 1408) if c_k % d == 0)
        num_q_slots = min(max_q_slots, 4)
        wg_one_buf = True
        wqkv_one_buf = True
    elif (
        c_k >= 1024
        and c_k % 512 == 0
        and h_kv_local == 1
        and tp_deg == 16
        and k_dim <= 8192
        and vmem_limit_mb >= 62
    ):
        t_blk = 512
        num_q_slots = min(max_q_slots, tp_deg)
    elif c_k == 1536 and h_kv_local == 1 and tp_deg <= 16:
        t_blk = 1536
        num_q_slots = min(max_q_slots, 8, tp_deg)
    elif c_k >= 1536 and c_k % 768 == 0 and c_k % 512 == 0:
        t_blk = 512
        num_q_slots = min(max_q_slots, tp_deg)
    elif c_k >= 1536 and c_k % 768 == 0:
        t_blk = 768
        num_q_slots = min(max_q_slots, tp_deg)
    else:
        t_blk = next(
            t for t in range(min(1024, c_k), 0, -64) if c_k % t == 0 and t % 128 == 0
        )
        if q_size <= 512 and tp_deg == 16 and h_kv_local == 1 and c_k == 128 and is_fp8_q:
            num_q_slots = min(max_q_slots, 8)
        elif q_size <= 512 and tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (640, 768) and k_dim <= 8192 and vmem_limit_mb >= 62:
            num_q_slots = min(max_q_slots, 8)
        else:
            num_q_slots = min(max_q_slots, tp_deg)
        if (
            tp_deg == 16
            and h_kv_local == 1
            and q_size <= 512
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
            and not is_fp8_q
            and c_k in (640, 768, 896)
        ):
            wg_one_buf = True
            if c_k == 896:
                num_q_slots = min(max_q_slots, 8)
        elif (
            is_fp8_q
            and tp_deg == 16
            and h_kv_local == 1
            and 2048 < c_k <= 2944
            and t_blk < 1024
            and k_dim <= 8192
            and k_dim % 8 == 0
            and q_size % 128 == 0
            and vmem_limit_mb >= 62
        ):
            t_blk = c_k
            num_q_slots = min(max_q_slots, 4)
            wg_one_buf = True
            wqkv_one_buf = True
    if (
        _allow_pad
        and k_dim <= 8192
        and k_dim % 8 == 0
        and q_size % 128 == 0
        and vmem_limit_mb >= 62
        and (
            (not is_fp8_q and tp_deg == 16 and h_kv_local == 1 and c_k == 1664)
            or (
                c_k >= 2176
                and (
                    (tp_deg == 8 and q_size > 512 and ((is_fp8_q and t_blk < 896) or (not is_fp8_q and t_blk < 512)))
                    or (tp_deg == 16 and h_kv_local == 1 and ((is_fp8_q and t_blk < 1024) or (not is_fp8_q and t_blk < 512)))
                )
            )
        )
    ):
        if not is_fp8_q and tp_deg == 16 and h_kv_local == 1 and c_k == 1664:
            _a2a_cpad = 1792
        else:
            _a2a_pad_divs = (
                ((1536, 1408, 1280, 1152, 1024, 896) if is_fp8_q else (896, 640, 512))
                if tp_deg == 8
                else ((2304, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024) if is_fp8_q else (1024, 768, 512))
            )
            _a2a_cpad = _find_prime_pad(c_k, _a2a_pad_divs)
        if _a2a_cpad is not None:
            x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_a2a_cpad - c_k, x_fp8_shard, cos_own, sin_own, use_rope)
            q_p, kv_p, g_p = pallas_a1_ulysses_qkv_gate_async_a2a(
                x_p_in,
                w_qkv_3d,
                w_qkv_sc_3d,
                w_gate_fp8,
                w_gate_sc_2d,
                cs_p_in,
                sn_p_in,
                h_q_local=h_q_local,
                h_kv_local=h_kv_local,
                k_scale=k_scale,
                v_scale=v_scale,
                fold_q_scale=fold_q_scale,
                q_out_dtype=q_out_dtype,
                q_exp_scale=q_exp_scale,
                rope_mode=rope_mode,
                has_rope=has_rope,
                tp_axis=tp_axis,
                peers_1d=peers_1d,
                max_q_slots=max_q_slots,
                vmem_limit_mb=vmem_limit_mb,
                _allow_pad=False,
            )
            return q_p[:, :c_k, :], kv_p[:, :c_k, :], g_p[:c_k, :]
    num_blk = c_k // t_blk
    kv_unit_scale = k_scale == 1.0 and v_scale == 1.0
    # Double-buffer x/cos/sin via native Mosaic BlockSpec on multi-block calls when VMEM permits
    # (e.g. TP=8 tb=512 ns=12 -> 60.5 MiB <= 61 MiB; TP=16 tb=1024 ns=16 -> 56 MiB <= 61 MiB;
    # TP=8/16 fp8 Q ck=1024 tb=1024 single-block -> <= 59 MiB; TP=16 fp8 Q ck=3072 tb=1536 ns=8 -> 55.5 MiB).
    x_buf_lvls = 1 if num_blk == 1 else 2
    wg_buf_lvls = 1 if wg_one_buf else 2
    wqkv_buf_lvls = 1 if wqkv_one_buf else 2
    est_native_x_vmem = (
        x_buf_lvls * t_blk * (k_dim + (128 * 8 if use_rope else 0))
        + num_q_slots * t_blk * (q_size * q_elem_bytes + kv_cols)
        + wqkv_buf_lvls * k_dim * qkv_cols
        + wg_buf_lvls * k_dim * q_size
        + 2 * t_blk * q_size * 2
    )
    max_native_tblk = (
        (
            c_k
            if (num_blk == 1 and wqkv_one_buf and 2048 < c_k <= 2944)
            else (3072 if (use_rope and c_k == 24576) else (2560 if c_k in (2560, 12800) else (2304 if (t_blk == 2304 and (wqkv_one_buf or not use_rope)) else 2048)))
        )
        if (is_fp8_q and tp_deg == 16 and (num_blk == 1 or wg_one_buf))
        else (
            1792
            if (is_fp8_q and tp_deg == 16 and (c_k == 14336 or (not use_rope and c_k == 3840)))
            else (
                1536
                if (is_fp8_q and tp_deg == 16)
                else (
                    2048
                    if (is_fp8_q and tp_deg == 8 and c_k == 2048 and wqkv_one_buf)
                    else (
                        1536
                        if (is_fp8_q and tp_deg == 8 and wg_one_buf and (wqkv_one_buf or c_k in (1536, 3072, 4608, 6144, 7680, 9216, 10752, 12288, 15360, 18432, 23040, 24576, 30720, 38400, 46080)))
                        else (
                            1280
                            if (is_fp8_q and tp_deg == 8 and wg_one_buf and c_k in (3840, 5120, 19200, 20480, 26880))
                            else (
                                1408
                                if (is_fp8_q and tp_deg == 8 and wg_one_buf and (num_blk == 1 or c_k in (2816, 6400)))
                                else (
                                    1152
                                    if (is_fp8_q and tp_deg == 8 and wg_one_buf and t_blk == 1152)
                                    else (
                                        1664
                                        if (not is_fp8_q and tp_deg == 16 and wg_one_buf and (wqkv_one_buf or num_blk == 1))
                                        else (
                                            1664
                                            if (not is_fp8_q and tp_deg == 8 and wg_one_buf and (wqkv_one_buf or num_blk == 1))
                                            else 1024
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    if _ck64_cfg is not None:
        (
            tm_eff,
            tm_gate,
            inline_gate,
            sub_n_qkv,
            qkv_col_outer,
            sub_n_gate,
            gate_col_outer,
            grid_idx_outer,
            eff_compiler_vmem_mb,
        ) = _ck64_cfg
        use_native_x = False
        if inline_gate:
            wg_one_buf = False
            wqkv_one_buf = False
    else:
        use_native_x = (
            (
                num_blk >= 2
                or (is_fp8_q and num_blk == 1)
                or (not is_fp8_q and wg_one_buf)
            )
            and t_blk <= max_native_tblk
            and est_native_x_vmem <= int((vmem_limit_mb - 1) * (1 << 20))
        )
        if not use_native_x:
            wg_one_buf = False
            wqkv_one_buf = False
        x_phys_lvls = 1 if num_blk == 1 else 2
        phys_native_x_vmem = (
            x_phys_lvls * t_blk * (k_dim + (128 * 8 if use_rope else 0))
            + num_q_slots * t_blk * (q_size * q_elem_bytes + kv_cols)
            + (1 if wqkv_one_buf else 2) * k_dim * qkv_cols
            + (1 if wg_one_buf else 2) * k_dim * q_size
            + 2 * t_blk * q_size * 2
        )
        tight_vmem_mb = max(28, math.ceil(phys_native_x_vmem / (1 << 20)) + 4)
        if 48 < tight_vmem_mb <= 50:
            tight_vmem_mb = 48
        if vmem_limit_mb >= 62 and k_dim <= 8192:
            if tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 640:
                eff_compiler_vmem_mb = 36
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 768:
                eff_compiler_vmem_mb = 48
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (896, 1152, 1920, 2048):
                eff_compiler_vmem_mb = 48
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (1408, 1664, 1792, 2304):
                eff_compiler_vmem_mb = 52
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 2560:
                eff_compiler_vmem_mb = 52 if use_rope else 56
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 11520 and not wqkv_one_buf:
                eff_compiler_vmem_mb = 48
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 15360 and not wqkv_one_buf:
                eff_compiler_vmem_mb = 52
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (2816, 3840, 4608, 5120, 6400, 9216):
                eff_compiler_vmem_mb = 56
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (3456, 6912, 10368):
                eff_compiler_vmem_mb = 52
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 9600:
                eff_compiler_vmem_mb = 58
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (3584, 5376, 5760, 7680, 10752, 13440, 17280, 19200):
                eff_compiler_vmem_mb = 60
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 38400:
                eff_compiler_vmem_mb = 58 if use_rope else 60
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k == 28800 and use_rope:
                eff_compiler_vmem_mb = 58
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (8192, 12288, 32768) and use_rope:
                eff_compiler_vmem_mb = 56
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (11520, 15360):
                eff_compiler_vmem_mb = 58
            elif tp_deg == 16 and h_kv_local == 1 and is_fp8_q and c_k in (18432, 23040, 24576, 26880, 28800, 30720, 34560, 46080):
                eff_compiler_vmem_mb = 62
            elif tp_deg == 16 and h_kv_local == 1 and not is_fp8_q and c_k == 512:
                eff_compiler_vmem_mb = 35
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k in (640, 896, 1024, 1920, 2560) and wg_one_buf:
                eff_compiler_vmem_mb = 52
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k in (1152, 3584) and wg_one_buf:
                eff_compiler_vmem_mb = 56
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k == 2688 and wg_one_buf:
                eff_compiler_vmem_mb = 56
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k in (5760, 9600, 10368, 11520, 17280, 28800, 34560) and wg_one_buf:
                eff_compiler_vmem_mb = 58
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k in (1280, 1408, 1792, 2816, 4608, 7680, 8064, 10752, 12288, 13440, 18432, 19200, 20480, 23040, 24576, 26880, 38400) and wg_one_buf:
                eff_compiler_vmem_mb = 60
            elif tp_deg == 8 and is_fp8_q and q_size > 512 and c_k in (1536, 3072, 3840, 5120, 6144, 6400, 9216, 15360, 30720, 46080) and wg_one_buf:
                eff_compiler_vmem_mb = 62
            elif (use_native_x or num_blk == 1) and tight_vmem_mb <= 48:
                eff_compiler_vmem_mb = tight_vmem_mb
            else:
                eff_compiler_vmem_mb = vmem_limit_mb
        else:
            eff_compiler_vmem_mb = vmem_limit_mb
        tp8_ig_short = bool(
            is_fp8_q
            and tp_deg == 8
            and q_size > 512
            and k_dim <= 8192
            and vmem_limit_mb >= 62
            and c_k in (128, 256, 384)
        )
        grid_idx_outer = bool(
            is_fp8_q
            and tp_deg == 8
            and c_k < 4096
            and q_size > 512
            and use_native_x
            and (wg_one_buf or num_blk >= 3 or (tp8_ig_short and c_k in (128, 384)))
            and not (tp8_ig_short and c_k == 256)
        )
        tp16_ig_short = bool(
            tp_deg == 16
            and h_kv_local == 1
            and q_size <= 512
            and (
                c_k in (128, 256)
                or (
                    is_fp8_q
                    and (
                        c_k in (384, 512)
                        or (k_dim <= 8192 and vmem_limit_mb >= 62 and c_k in (640, 768, 896, 1024))
                    )
                )
            )
        )
        tp16_sn512_tm128 = bool(
            is_fp8_q
            and tp_deg == 16
            and h_kv_local == 1
            and q_size >= 512
            and q_size % 512 == 0
            and not tp16_ig_short
            and (c_k in (640, 768, 896, 1024, 1152, 1280, 1408, 1664, 1792, 1920, 2304, 2816, 3584, 3840, 4608, 5120, 6400, 7680, 9216, 11520, 14336, 15360) or (c_k >= 4096 and c_k % 2048 == 0))
        )
        tp16_tm128_c2048 = bool(
            is_fp8_q
            and tp_deg == 16
            and h_kv_local == 1
            and c_k in (1536, 2048)
            and q_size >= 256
            and q_size % 256 == 0
        )
        sub_n_tp16_256 = bool(
            is_fp8_q
            and tp_deg == 16
            and c_k >= 512
            and q_size >= 256
            and q_size % 256 == 0
            and not tp16_ig_short
        )
        tp8_sn256_c1024 = bool(
            is_fp8_q
            and tp_deg == 8
            and c_k == 1024
            and wg_one_buf
            and q_size >= 512
            and q_size % 256 == 0
        )
        sub_n_tp8_512 = bool(
            tp_deg == 8
            and not tp8_sn256_c1024
            and (wg_one_buf or (is_fp8_q and c_k in (512, 1024)))
            and q_size >= 512
            and q_size % 512 == 0
        )
        sub_n_qkv = (
            512
            if (tp16_sn512_tm128 or sub_n_tp8_512)
            else (256 if (sub_n_tp16_256 or tp8_sn256_c1024) else 0)
        )
        qkv_col_outer = bool(
            sub_n_qkv > 0
            and (t_blk % 256 == 0 or tp16_sn512_tm128)
            and not tp8_sn256_c1024
        )
        sub_n_gate = (
            sub_n_qkv
            if (qkv_col_outer and tp_deg == 8 and q_size > 512)
            else (0 if qkv_col_outer else sub_n_qkv)
        )
        gate_col_outer = bool(qkv_col_outer and sub_n_gate > 0)
        if tp16_ig_short or tp16_sn512_tm128 or tp16_tm128_c2048 or (tp8_ig_short and c_k in (128, 384)):
            tm_eff = 128
        elif tp8_ig_short and c_k == 256:
            tm_eff = 256
        elif qkv_col_outer:
            tm_eff = 256
        elif sub_n_qkv == 256:
            tm_eff = 128
        else:
            tm_eff = (
                128
                if ((t_blk == 512 and q_size <= 512) or t_blk % 256 != 0)
                else next(t for t in (256, 128) if t_blk % t == 0)
            )
        inline_gate = bool(
            tp16_ig_short
            or tp8_ig_short
            or (
                is_fp8_q
                and tp_deg == 8
                and q_size > 512
                and c_k >= 1024
                and use_native_x
                and not wg_one_buf
                and not qkv_col_outer
                and t_blk % tm_eff == 0
            )
        )
        if inline_gate:
            wqkv_one_buf = False
            tm_gate = tm_eff
        elif qkv_col_outer:
            if tp16_sn512_tm128 and t_blk in (640, 768, 1280, 1792):
                tm_gate = 128 if t_blk == 640 else (768 if t_blk == 768 else t_blk // 2)
            else:
                tm_gate = 1024 if t_blk % 1024 == 0 else (512 if t_blk % 512 == 0 else 256)
        elif sub_n_gate == 512 and t_blk == 512:
            tm_gate = 512
        elif sub_n_gate > 0:
            tm_gate = 256 if t_blk % 256 == 0 else 128
        elif grid_idx_outer and t_blk % 512 == 0:
            tm_gate = 512
        else:
            tm_gate = next(
                t for t in ((256, 128) if q_size > 512 else (512, 256, 128)) if t_blk % t == 0
            )
    use_1d_rsem = bool(tp_deg * num_blk >= 256)

    # Per-core orthogonal torus peer schedules (SMEM-prefetched for 2D-grid native
    # BlockSpec pipelining, always placing self `me` strictly last at `idx == tp_deg - 1`).
    # On TPU7x 2x2x2 (TP=16: id=8z+4y+2x+core) and 2x2x1 (TP=8: id=4y+2x+core), core 0
    # and core 1 on each chip drive orthogonal torus axes simultaneously while launching
    # multi-hop pushes first and draining remote pushes behind chipmate + self compute.
    if peers_1d is None:
        peers_1d = build_a1_ulysses_peers(tp_deg, tp_axis=tp_axis)
    else:
        assert peers_1d.shape == (tp_deg,) and peers_1d.dtype == jnp.int32

    q_eff_scale = (
        QUERY_SCALE * SM_SCALE * k_scale * LOG2E if fold_q_scale else QUERY_SCALE
    )
    eff_q_exp_scale = float(
        (1.0 if fold_q_scale else SM_SCALE * k_scale * LOG2E)
        if q_exp_scale is None
        else q_exp_scale
    )
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale

    from sglang_tpu.envs import envs as _tpu_envs

    fn_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
    use_fast_norm = bool(fn_env is not None and fn_env.get())

    def _kernel(*kargs):
        peers_ref = kargs[0]
        if use_rope:
            x_arg, wqkv_ref, wqkv_sc_ref, wg_ref, wg_sc_ref, cos_arg, sin_arg = kargs[1:8]
            q_out_hbm, kv_out_hbm, g_out_ref = kargs[8:11]
            rest = kargs[11:]
        else:
            x_arg, wqkv_ref, wqkv_sc_ref, wg_ref, wg_sc_ref = kargs[1:6]
            cos_arg = sin_arg = None
            q_out_hbm, kv_out_hbm, g_out_ref = kargs[6:9]
            rest = kargs[9:]
        if use_native_x:
            x_vmem, cos_vmem, sin_vmem = x_arg, cos_arg, sin_arg
            q_send_vmem, kv_send_vmem = rest[0], rest[1]
            q_rsems, kv_rsems, q_local_sem, kv_local_sem, q_ssems, kv_ssems = rest[2:8]
            x_sem = None
        elif use_rope:
            x_vmem, cos_vmem, sin_vmem, q_send_vmem, kv_send_vmem = rest[:5]
            x_sem, q_rsems, kv_rsems, q_local_sem, kv_local_sem, q_ssems, kv_ssems = (
                rest[5:12]
            )
        else:
            x_vmem, q_send_vmem, kv_send_vmem = rest[:3]
            cos_vmem = sin_vmem = None
            x_sem, q_rsems, kv_rsems, q_local_sem, kv_local_sem, q_ssems, kv_ssems = (
                rest[3:10]
            )
        blk = pl.program_id(1) if grid_idx_outer else pl.program_id(0)
        idx = pl.program_id(0) if grid_idx_outer else pl.program_id(1)
        me = peers_ref[tp_deg - 1]
        peer = peers_ref[idx]
        row0 = blk * t_blk
        step_id = (idx * num_blk + blk) if grid_idx_outer else (blk * tp_deg + idx)
        qslot = lax.rem(step_id, num_q_slots)
        barrier = pltpu.get_barrier_semaphore() if tp_deg > 1 else None
        _r_end = len(rest)
        if wqkv_one_buf:
            w_qkv_vmem, wqkv_sem = rest[_r_end - 2], rest[_r_end - 1]
            _r_end -= 2

            @pl.when((blk == 0) & (idx == 0))
            def _start_wqkv0():
                pltpu.make_async_copy(
                    wqkv_ref.at[pl.ds(peer, 1), :, :], w_qkv_vmem, wqkv_sem
                ).start()

        if wg_one_buf:
            w_g_vmem, wg_sem = rest[_r_end - 2], rest[_r_end - 1]
            _r_end -= 2
            if grid_idx_outer:

                @pl.when(blk == 0)
                def _start_wg():
                    src = (
                        wg_ref.at[pl.ds(idx, 1), :, :]
                        if wg_3d
                        else wg_ref.at[:, pl.ds(idx * q_size, q_size)]
                    )
                    pltpu.make_async_copy(src, w_g_vmem, wg_sem).start()

            else:
                src = (
                    wg_ref.at[pl.ds(idx, 1), :, :]
                    if wg_3d
                    else wg_ref.at[:, pl.ds(idx * q_size, q_size)]
                )
                pltpu.make_async_copy(src, w_g_vmem, wg_sem).start()

        @pl.when(idx == 0)
        def _load_x_and_signal():
            if not use_native_x:
                if use_rope:
                    pltpu.make_async_copy(
                        x_arg.at[pl.ds(row0, t_blk), :], x_vmem, x_sem.at[0]
                    ).start()
                    pltpu.make_async_copy(
                        cos_arg.at[pl.ds(row0, t_blk), :], cos_vmem, x_sem.at[1]
                    ).start()
                    pltpu.make_async_copy(
                        sin_arg.at[pl.ds(row0, t_blk), :], sin_vmem, x_sem.at[2]
                    ).start()
                else:
                    pltpu.make_async_copy(
                        x_arg.at[pl.ds(row0, t_blk), :], x_vmem, x_sem
                    ).start()
            if barrier is not None:

                @pl.when(blk == 0)
                def _sig_barrier():
                    for d in range(1, tp_deg):
                        pl.semaphore_signal(
                            barrier, device_id={tp_axis: lax.rem(me + d, tp_deg)}
                        )
            if not use_native_x:
                if use_rope:
                    pltpu.make_async_copy(
                        x_vmem, x_arg.at[pl.ds(0, t_blk), :], x_sem.at[0]
                    ).wait()
                    pltpu.make_async_copy(
                        cos_vmem, cos_arg.at[pl.ds(0, t_blk), :], x_sem.at[1]
                    ).wait()
                    pltpu.make_async_copy(
                        sin_vmem, sin_arg.at[pl.ds(0, t_blk), :], x_sem.at[2]
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        x_vmem, x_arg.at[pl.ds(0, t_blk), :], x_sem
                    ).wait()

        if num_q_slots < num_blk * tp_deg:

            @pl.when(step_id >= num_q_slots)
            def _wait_reuse():
                prev_step = step_id - num_q_slots
                if grid_idx_outer:
                    prev_idx = lax.div(prev_step, num_blk)
                    prev_blk = lax.rem(prev_step, num_blk)
                else:
                    prev_idx = lax.rem(prev_step, tp_deg)
                    prev_blk = lax.div(prev_step, tp_deg)

                @pl.when(prev_idx < tp_deg - 1)
                def _wait_remote_reuse():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(qslot, 1), :, :],
                        q_send_vmem.at[pl.ds(qslot, 1), :, :],
                        q_ssems.at[qslot],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                        kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                        kv_ssems.at[qslot],
                    ).wait()

                @pl.when(prev_idx == tp_deg - 1)
                def _wait_local_reuse():
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(qslot, 1), :, :],
                        q_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                        q_local_sem.at[prev_blk],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                        kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                        kv_local_sem.at[prev_blk],
                    ).wait()

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0

        if wqkv_one_buf:
            if grid_idx_outer:

                @pl.when(blk == 0)
                def _wait_wqkv():
                    pltpu.make_async_copy(
                        wqkv_ref.at[pl.ds(0, 1), :, :], w_qkv_vmem, wqkv_sem
                    ).wait()

            else:
                pltpu.make_async_copy(
                    wqkv_ref.at[pl.ds(0, 1), :, :], w_qkv_vmem, wqkv_sem
                ).wait()
            w_qkv_tile = w_qkv_vmem[0, :, :]
        else:
            w_qkv_tile = wqkv_ref[0, :, :]
        w_sc_vec = wqkv_sc_ref[0, :, :]
        if inline_gate:
            w_g_tile = wg_ref[0, :, :] if wg_3d else wg_ref[:, :]
            wg_sc_vec = wg_sc_ref[:, :]

        def _emit_q_slice(q_acc_128, sc0: int, sc1: int, m0: int, m1: int, cos_m, sin_m):
            q_norm = _dual_head_rmsnorm_128(
                q_acc_128,
                is_lo,
                None,
                None,
                q_eff_scale,
                eps=1e-5,
                fast_6roll=use_fast_norm,
                vpu_1rsqrt=True,
            )
            if use_rope:
                q_rot = _rope_128_vreg(
                    q_norm,
                    cos_m,
                    sin_m,
                    lane,
                    rope_mode=rope_mode,
                    even_mask=even_mask,
                )
                q_send_vmem[qslot, m0:m1, sc0:sc1] = (
                    jnp.clip(
                        q_rot.astype(jnp.float32) * eff_q_exp_scale,
                        -FP8_MAX,
                        FP8_MAX,
                    ).astype(jnp.float8_e4m3fn)
                    if is_fp8_q
                    else q_rot
                )
            else:
                q_send_vmem[qslot, m0:m1, sc0:sc1] = (
                    jnp.clip(
                        q_norm * eff_q_exp_scale,
                        -FP8_MAX,
                        FP8_MAX,
                    ).astype(jnp.float8_e4m3fn)
                    if is_fp8_q
                    else q_norm.astype(jnp.bfloat16)
                )

        def _emit_kv_slice(acc_kv, m0: int, m1: int, cos_m, sin_m):
            _emit_kv_to_vmem(
                kv_send_vmem,
                qslot,
                m0,
                m1,
                acc_kv,
                cos_m,
                sin_m,
                is_lo=is_lo,
                mask_lo=None,
                mask_hi=None,
                lane=lane,
                h_kv_local=h_kv_local,
                use_rope=use_rope,
                rope_mode=rope_mode,
                kv_unit_scale=kv_unit_scale,
                inv_k_scale=inv_k_scale,
                inv_v_scale=inv_v_scale,
                use_fast_norm=use_fast_norm,
                vpu_1rsqrt=True,
                even_mask=even_mask,
            )

        if qkv_col_outer:
            step_slices = sub_n_qkv // 128
            for s0 in range(0, num_q_slices, step_slices):
                c0 = s0 * 128
                c1 = c0 + sub_n_qkv
                w_sub = w_qkv_tile[:, c0:c1]
                sc_sub = w_sc_vec[:, c0:c1]
                for m0 in range(0, t_blk, tm_eff):
                    m1 = m0 + tm_eff
                    cos_m = cos_vmem[m0:m1, :] if use_rope else None
                    sin_m = sin_vmem[m0:m1, :] if use_rope else None
                    acc_q = (
                        jnp.dot(
                            x_vmem[m0:m1, :],
                            w_sub,
                            preferred_element_type=jnp.float32,
                        )
                        * sc_sub
                    )
                    for ds in range(step_slices):
                        s = s0 + ds
                        _emit_q_slice(
                            acc_q[:, ds * 128 : (ds + 1) * 128],
                            s * 128,
                            (s + 1) * 128,
                            m0,
                            m1,
                            cos_m,
                            sin_m,
                        )
            w_kv = w_qkv_tile[:, q_size : q_size + kv_cols]
            sc_kv = w_sc_vec[:, q_size : q_size + kv_cols]
            for m0 in range(0, t_blk, tm_eff):
                m1 = m0 + tm_eff
                cos_m = cos_vmem[m0:m1, :] if use_rope else None
                sin_m = sin_vmem[m0:m1, :] if use_rope else None
                acc_kv = (
                    jnp.dot(
                        x_vmem[m0:m1, :],
                        w_kv,
                        preferred_element_type=jnp.float32,
                    )
                    * sc_kv
                )
                _emit_kv_slice(acc_kv, m0, m1, cos_m, sin_m)
        else:
            for m0 in range(0, t_blk, tm_eff):
                m1 = m0 + tm_eff
                x_m = x_vmem[m0:m1, :]
                cos_m = cos_vmem[m0:m1, :] if use_rope else None
                sin_m = sin_vmem[m0:m1, :] if use_rope else None
                if sub_n_qkv > 0:
                    step_slices = sub_n_qkv // 128
                    for s0 in range(0, num_q_slices, step_slices):
                        c0 = s0 * 128
                        c1 = c0 + sub_n_qkv
                        acc_q = (
                            jnp.dot(
                                x_m,
                                w_qkv_tile[:, c0:c1],
                                preferred_element_type=jnp.float32,
                            )
                            * w_sc_vec[:, c0:c1]
                        )
                        for ds in range(step_slices):
                            s = s0 + ds
                            _emit_q_slice(
                                acc_q[:, ds * 128 : (ds + 1) * 128],
                                s * 128,
                                (s + 1) * 128,
                                m0,
                                m1,
                                cos_m,
                                sin_m,
                            )
                    acc_kv = (
                        jnp.dot(
                            x_m,
                            w_qkv_tile[:, q_size : q_size + kv_cols],
                            preferred_element_type=jnp.float32,
                        )
                        * w_sc_vec[:, q_size : q_size + kv_cols]
                    )
                else:
                    acc = (
                        jnp.dot(
                            x_m,
                            w_qkv_tile,
                            preferred_element_type=jnp.float32,
                        )
                        * w_sc_vec
                    )
                    if inline_gate:
                        g_acc = (
                            jnp.dot(
                                x_m,
                                w_g_tile,
                                preferred_element_type=jnp.float32,
                            )
                            * wg_sc_vec
                        )
                        g_out_ref[m0:m1, :] = g_acc.astype(jnp.bfloat16)
                    for s in range(num_q_slices):
                        c0, c1 = s * 128, (s + 1) * 128
                        _emit_q_slice(acc[:, c0:c1], c0, c1, m0, m1, cos_m, sin_m)
                    acc_kv = acc[:, q_size : q_size + kv_cols]
                _emit_kv_slice(acc_kv, m0, m1, cos_m, sin_m)

        if barrier is not None:

            @pl.when((blk == 0) & (idx == 0))
            def _wait_barrier():
                pl.semaphore_wait(barrier, tp_deg - 1)

        @pl.when(idx == tp_deg - 1)
        def _send_local():
            pltpu.make_async_copy(
                q_send_vmem.at[pl.ds(qslot, 1), :, :],
                q_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                q_local_sem.at[blk],
            ).start()
            pltpu.make_async_copy(
                kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                kv_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                kv_local_sem.at[blk],
            ).start()

        if tp_deg > 1:

            @pl.when(idx < tp_deg - 1)
            def _send_remote():
                pltpu.make_async_remote_copy(
                    src_ref=q_send_vmem.at[pl.ds(qslot, 1), :, :],
                    dst_ref=q_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                    send_sem=q_ssems.at[qslot],
                    recv_sem=q_rsems.at[me] if use_1d_rsem else q_rsems.at[me, blk],
                    device_id={tp_axis: peer},
                ).start()
                pltpu.make_async_remote_copy(
                    src_ref=kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                    dst_ref=kv_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                    send_sem=kv_ssems.at[qslot],
                    recv_sem=kv_rsems.at[me] if use_1d_rsem else kv_rsems.at[me, blk],
                    device_id={tp_axis: peer},
                ).start()

        if wqkv_one_buf:
            if grid_idx_outer:

                @pl.when((blk == num_blk - 1) & (idx < tp_deg - 1))
                def _prefetch_wqkv_io():
                    npeer = peers_ref[idx + 1]
                    pltpu.make_async_copy(
                        wqkv_ref.at[pl.ds(npeer, 1), :, :], w_qkv_vmem, wqkv_sem
                    ).start()

            else:

                @pl.when(step_id < num_blk * tp_deg - 1)
                def _prefetch_wqkv():
                    npeer = peers_ref[lax.rem(idx + 1, tp_deg)]
                    pltpu.make_async_copy(
                        wqkv_ref.at[pl.ds(npeer, 1), :, :], w_qkv_vmem, wqkv_sem
                    ).start()

        if not inline_gate:
            if wg_one_buf:
                if grid_idx_outer:

                    @pl.when(blk == 0)
                    def _wait_wg():
                        src = (
                            wg_ref.at[pl.ds(0, 1), :, :]
                            if wg_3d
                            else wg_ref.at[:, pl.ds(0, q_size)]
                        )
                        pltpu.make_async_copy(src, w_g_vmem, wg_sem).wait()

                else:
                    src = (
                        wg_ref.at[pl.ds(0, 1), :, :]
                        if wg_3d
                        else wg_ref.at[:, pl.ds(0, q_size)]
                    )
                    pltpu.make_async_copy(src, w_g_vmem, wg_sem).wait()

                w_g_tile = w_g_vmem[0, :, :] if wg_3d else w_g_vmem[:, :]
            else:
                w_g_tile = wg_ref[0, :, :] if wg_3d else wg_ref[:, :]
            wg_sc_vec = wg_sc_ref[:, :]
            if gate_col_outer:
                for c0 in range(0, q_size, sub_n_gate):
                    c1 = c0 + sub_n_gate
                    w_g_sub = w_g_tile[:, c0:c1]
                    wg_sc_sub = wg_sc_vec[:, c0:c1]
                    for m0 in range(0, t_blk, tm_gate):
                        m1 = m0 + tm_gate
                        g_out_ref[m0:m1, c0:c1] = (
                            jnp.dot(
                                x_vmem[m0:m1, :],
                                w_g_sub,
                                preferred_element_type=jnp.float32,
                            )
                            * wg_sc_sub
                        ).astype(jnp.bfloat16)
            else:
                for m0 in range(0, t_blk, tm_gate):
                    m1 = m0 + tm_gate
                    if sub_n_gate > 0:
                        for c0 in range(0, q_size, sub_n_gate):
                            c1 = c0 + sub_n_gate
                            g_acc = (
                                jnp.dot(
                                    x_vmem[m0:m1, :],
                                    w_g_tile[:, c0:c1],
                                    preferred_element_type=jnp.float32,
                                )
                                * wg_sc_vec[:, c0:c1]
                            )
                            g_out_ref[m0:m1, c0:c1] = g_acc.astype(jnp.bfloat16)
                    else:
                        g_acc = (
                            jnp.dot(
                                x_vmem[m0:m1, :],
                                w_g_tile,
                                preferred_element_type=jnp.float32,
                            )
                            * wg_sc_vec
                        )
                        g_out_ref[m0:m1, :] = g_acc.astype(jnp.bfloat16)

        @pl.when((blk == num_blk - 1) & (idx == tp_deg - 1))
        def _drain_all():
            total_steps = num_blk * tp_deg
            rem = min(num_q_slots, total_steps)
            for tail_step in range(total_steps - rem, total_steps):
                tslot = tail_step % num_q_slots
                if grid_idx_outer:
                    tidx = tail_step // num_blk
                    tblk = tail_step % num_blk
                else:
                    tidx = tail_step % tp_deg
                    tblk = tail_step // tp_deg
                if tidx < tp_deg - 1:
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(tslot, 1), :, :],
                        q_send_vmem.at[pl.ds(tslot, 1), :, :],
                        q_ssems.at[tslot],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_ssems.at[tslot],
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        q_send_vmem.at[pl.ds(tslot, 1), :, :],
                        q_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                        q_local_sem.at[tblk],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                        kv_local_sem.at[tblk],
                    ).wait()
            if tp_deg > 1:
                if use_1d_rsem:
                    for r in range(tp_deg):

                        @pl.when(r != me)
                        def _(r=r):
                            pltpu.make_async_copy(
                                q_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                q_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                q_rsems.at[r],
                            ).wait()
                            pltpu.make_async_copy(
                                kv_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                kv_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                kv_rsems.at[r],
                            ).wait()
                else:
                    for b in range(num_blk):
                        for r in range(tp_deg):

                            @pl.when(r != me)
                            def _(r=r, b=b):
                                pltpu.make_async_copy(
                                    q_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    q_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    q_rsems.at[r, b],
                                ).wait()
                                pltpu.make_async_copy(
                                    kv_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    kv_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    kv_rsems.at[r, b],
                                ).wait()

    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    if grid_idx_outer:
        grid = (tp_deg, num_blk)
        x_map = lambda idx, blk, peers: (blk, 0)
        wq_map = lambda idx, blk, peers: (peers[idx], 0, 0)
        wg_map = (lambda idx, blk, peers: (idx, 0, 0)) if wg_3d else (lambda idx, blk, peers: (0, idx))
        wg_sc_map = lambda idx, blk, peers: (0, idx)
        go_map = lambda idx, blk, peers: (blk, idx)
    else:
        grid = (num_blk, tp_deg)
        x_map = lambda blk, idx, peers: (blk, 0)
        wq_map = lambda blk, idx, peers: (peers[idx], 0, 0)
        wg_map = (lambda blk, idx, peers: (idx, 0, 0)) if wg_3d else (lambda blk, idx, peers: (0, idx))
        wg_sc_map = lambda blk, idx, peers: (0, idx)
        go_map = lambda blk, idx, peers: (blk, idx)
    in_specs = [
        pl.BlockSpec((t_blk, k_dim), x_map)
        if use_native_x
        else any_spec,
        any_spec if wqkv_one_buf else pl.BlockSpec((1, k_dim, qkv_cols), wq_map),
        pl.BlockSpec((1, 1, qkv_cols), wq_map),
        any_spec if wg_one_buf else pl.BlockSpec((1, k_dim, q_size) if wg_3d else (k_dim, q_size), wg_map),
        pl.BlockSpec((1, q_size), wg_sc_map),
    ]
    call_args = [
        peers_1d,
        x_fp8_shard,
        w_qkv_3d,
        w_qkv_sc_3d,
        w_gate_fp8,
        w_gate_sc_2d,
    ]
    if use_rope:
        in_specs.extend(
            [
                pl.BlockSpec((t_blk, 128), x_map) if use_native_x else any_spec,
                pl.BlockSpec((t_blk, 128), x_map) if use_native_x else any_spec,
            ]
        )
        call_args.extend([cos_own, sin_own])
    out_specs = [
        any_spec,
        any_spec,
        pl.BlockSpec((t_blk, q_size), go_map),
    ]
    _rsem_shape = (tp_deg,) if use_1d_rsem else (tp_deg, num_blk)
    if use_native_x:
        scratches = [
            pltpu.VMEM((num_q_slots, t_blk, q_size), q_dtype),
            pltpu.VMEM((num_q_slots, t_blk, kv_cols), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
        ]
    elif use_rope:
        scratches = [
            pltpu.VMEM((t_blk, k_dim), jnp.float8_e4m3fn),
            pltpu.VMEM((t_blk, 128), jnp.float32),
            pltpu.VMEM((t_blk, 128), jnp.float32),
            pltpu.VMEM((num_q_slots, t_blk, q_size), q_dtype),
            pltpu.VMEM((num_q_slots, t_blk, kv_cols), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
        ]
    else:
        scratches = [
            pltpu.VMEM((t_blk, k_dim), jnp.float8_e4m3fn),
            pltpu.VMEM((num_q_slots, t_blk, q_size), q_dtype),
            pltpu.VMEM((num_q_slots, t_blk, kv_cols), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA(_rsem_shape),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_blk,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
            pltpu.SemaphoreType.DMA((num_q_slots,)),
        ]
    if wg_one_buf:
        scratches.extend(
            [
                pltpu.VMEM((1, k_dim, q_size) if wg_3d else (k_dim, q_size), w_gate_fp8.dtype),
                pltpu.SemaphoreType.DMA,
            ]
        )
    if wqkv_one_buf:
        scratches.extend(
            [
                pltpu.VMEM((1, k_dim, qkv_cols), w_qkv_3d.dtype),
                pltpu.SemaphoreType.DMA,
            ]
        )
    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratches,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((tp_deg, c_k, q_size), q_dtype),
            jax.ShapeDtypeStruct((tp_deg, c_k, kv_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((c_k, n_dim), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            collective_id=7 if tp_deg > 1 else None,
            vmem_limit_bytes=eff_compiler_vmem_mb * (1 << 20),
        ),
        name=f"pallas_a1_ulysses_qkvg_async_a2a_c{c_k}_q{q_size}_kv{kv_cols}_tb{t_blk}_ns{num_q_slots}"
        + ("_fn" if use_fast_norm else "")
        + ("_fq8" if is_fp8_q else "")
        + ("_io" if grid_idx_outer else "")
        + (f"_snq{sub_n_qkv}_sng{sub_n_gate}" if sub_n_qkv or sub_n_gate else "")
        + ("_co" if qkv_col_outer else "")
        + ("_gco" if gate_col_outer else "")
        + (f"_tg{tm_gate}" if tm_gate >= 1024 else "")
        + ("_ig" if inline_gate else "")
        + ("_wg1" if wg_one_buf else "")
        + ("_wq1" if wqkv_one_buf else "")
        + ("_1dr" if use_1d_rsem else "")
        + ("" if use_rope else "_nope"),
    )(*call_args)


def pallas_a1_l61_kv_only(
    x_fp8_shard: jax.Array,
    w_qkv_3d: jax.Array,
    w_qkv_sc_3d: jax.Array,
    cos_own: jax.Array | None = None,
    sin_own: jax.Array | None = None,
    *,
    h_q_local: int = 8,
    h_kv_local: int = 1,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rope_mode: str = "interleaved_roll",
    has_rope: bool = True,
    tp_axis: str = "model",
    peers_1d: jax.Array | None = None,
    max_q_slots: int = 16,
    vmem_limit_mb: int = 62,
    _allow_pad: bool = True,
) -> jax.Array:
    """KV-only A1 projection + async P2P A2A for L61-pruned prefill (0-ULP vs full A1)."""
    use_rope = bool(has_rope)
    if use_rope:
        assert cos_own is not None and sin_own is not None
    assert h_kv_local in (1, 2)
    c_k, k_dim = x_fp8_shard.shape
    tp_deg, w_k, w_cols = w_qkv_3d.shape
    assert w_k == k_dim and c_k >= 64 and c_k % 64 == 0
    q_size = h_q_local * HEAD_DIM
    kv_cols = 2 * h_kv_local * HEAD_DIM
    assert w_cols in (kv_cols, q_size + kv_cols)
    if w_cols == q_size + kv_cols:
        w_kv_3d = w_qkv_3d[:, :, q_size:]
        w_kv_sc_3d = w_qkv_sc_3d[:, :, q_size:]
    else:
        w_kv_3d = w_qkv_3d
        w_kv_sc_3d = w_qkv_sc_3d

    _l61_tb_map = (
        {
            384: 384,
            640: 640,
            896: 896,
            1152: 1152,
            1280: 1280,
            1408: 1408,
            1664: 1664,
            1792: 1792,
            1920: 1920,
            2304: 1152,
            2560: 2560,
            2816: 1408,
            3584: 1792,
            3840: 3840,
            5120: 2560,
            5760: 1920,
            6144: 3072,
            6400: 3200,
            7680: 1920,
            9216: 3072,
            9600: 3200,
            10240: 2560,
            11520: 2304,
            12288: 3072,
            13440: 2688,
            15360: 3072,
            16384: 2048,
            17280: 1920,
            18432: 3072,
            19200: 3200,
            20480: 2560,
            23040: 2304,
            24576: 3072,
            26880: 2688,
            28800: 3200,
            30720: 3072,
            34560: 2304,
            38400: 3200,
            46080: 3072,
        }
        if h_kv_local == 1
        else {
            384: 384,
            640: 640,
            896: 896,
            1152: 1152,
            1280: 1280,
            1408: 1408,
            1664: 1664,
            1792: 896,
            1920: 1920,
            2304: 1152,
            2560: 1280,
            2816: 1408,
            3584: 1792,
            3840: 1280,
            5120: 1280,
            5760: 1920,
            6144: 1536,
            6400: 1280,
            9600: 1920,
            11520: 1920,
            12288: 1536,
            13440: 1920,
            14336: 1792,
            16384: 2048,
            17280: 1920,
            18432: 1536,
            19200: 1920,
            26880: 1920,
            28800: 1920,
            34560: 1920,
            38400: 1920,
        }
    )
    max_tb = (
        1024
        if (c_k == 2048 and h_kv_local == 2 and k_dim <= 8192 and vmem_limit_mb >= 62)
        else (2048 if (k_dim <= 8192 and vmem_limit_mb >= 62) else 512)
    )
    _l61_gen_divs = (
        (3200, 3072, 2688, 2560, 2304, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 896)
        if h_kv_local == 1
        else (1920, 1792, 1664, 1536, 1408, 1280, 1152, 896)
    )
    _l61_gen_hit = False
    _l61_single_prime = False
    _l61_ck64_tm = None
    _l61_ck64_vmem = None
    _l61_ck64_ns = None
    if c_k % 128 == 64:
        _l61_hw_ok = k_dim <= 8192 and k_dim % 8 == 0 and vmem_limit_mb >= 62
        if c_k == 64 and _l61_hw_ok:
            t_blk = 64
            _l61_ck64_tm = 64
            _l61_ck64_ns = min(max_q_slots, 16 if h_kv_local == 1 else 8, tp_deg)
            _l61_ck64_vmem = 32 if h_kv_local == 1 else 36
        elif c_k in (192, 320, 448, 576, 704, 832, 960) and _l61_hw_ok:
            t_blk = c_k
            _l61_ck64_tm = next(t for t in (256, 224, 192, 160, 128, 64) if c_k % t == 0)
            _l61_ck64_ns = min(max_q_slots, 16 if (h_kv_local == 1 and c_k <= 448) else 8, tp_deg)
            _l61_ck64_vmem = 32 if h_kv_local == 1 else 36
        elif _allow_pad:
            if c_k >= 2112 and _l61_hw_ok:
                _l61_cpad64 = _find_prime_pad(c_k - 64, _l61_gen_divs + (1024,))
                _l61_pad_amt = (_l61_cpad64 - c_k) if _l61_cpad64 is not None else 64
            else:
                _l61_pad_amt = 64
            x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_l61_pad_amt, x_fp8_shard, cos_own, sin_own, use_rope)
            return pallas_a1_l61_kv_only(
                x_p_in,
                w_qkv_3d,
                w_qkv_sc_3d,
                cs_p_in,
                sn_p_in,
                h_q_local=h_q_local,
                h_kv_local=h_kv_local,
                k_scale=k_scale,
                v_scale=v_scale,
                rope_mode=rope_mode,
                has_rope=has_rope,
                tp_axis=tp_axis,
                peers_1d=peers_1d,
                max_q_slots=max_q_slots,
                vmem_limit_mb=vmem_limit_mb,
                _allow_pad=False,
            )[:, :c_k, :]
        else:
            t_blk = 64
            _l61_ck64_tm = 64
            _l61_ck64_ns = min(max_q_slots, tp_deg)
            _l61_ck64_vmem = vmem_limit_mb
    elif k_dim <= 8192 and vmem_limit_mb >= 62 and h_kv_local == 2 and c_k == 4096 and not use_rope:
        t_blk = 1024
    elif k_dim <= 8192 and vmem_limit_mb >= 62 and c_k in _l61_tb_map:
        t_blk = _l61_tb_map[c_k]
    elif (
        k_dim <= 8192
        and vmem_limit_mb >= 62
        and not (h_kv_local == 2 and c_k == 4608)
        and c_k >= 2304
        and any(c_k % d == 0 for d in _l61_gen_divs)
    ):
        t_blk = next(d for d in _l61_gen_divs if c_k % d == 0)
        _l61_gen_hit = True
    else:
        t_blk = next(
            t
            for t in (2048, 1536, 1024, 768, 512, 256, 128)
            if t <= max_tb and c_k % t == 0
        )
        _l61_single_prime = False
        if k_dim <= 8192 and vmem_limit_mb >= 62 and t_blk < 1024 and 2048 < c_k <= 4736:
            _l61_s_bytes = (
                c_k * (k_dim + (1024 if use_rope else 0))
                + 2 * k_dim * kv_cols
                + min(4, tp_deg) * c_k * kv_cols
            )
            if math.ceil(_l61_s_bytes / (1 << 20)) + 6 <= 60:
                t_blk = c_k
                _l61_single_prime = True
        if (
            _allow_pad
            and not _l61_single_prime
            and k_dim <= 8192
            and vmem_limit_mb >= 62
            and t_blk < 1024
            and c_k >= 2176
        ):
            _l61_cpad = _find_prime_pad(c_k, _l61_gen_divs + (1024,))
            if _l61_cpad is not None:
                x_p_in, cs_p_in, sn_p_in = _pad_a1_inputs(_l61_cpad - c_k, x_fp8_shard, cos_own, sin_own, use_rope)
                return pallas_a1_l61_kv_only(
                    x_p_in,
                    w_qkv_3d,
                    w_qkv_sc_3d,
                    cs_p_in,
                    sn_p_in,
                    h_q_local=h_q_local,
                    h_kv_local=h_kv_local,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    rope_mode=rope_mode,
                    has_rope=has_rope,
                    tp_axis=tp_axis,
                    peers_1d=peers_1d,
                    max_q_slots=max_q_slots,
                    vmem_limit_mb=vmem_limit_mb,
                    _allow_pad=False,
                )[:, :c_k, :]
    num_blk = c_k // t_blk
    _l61_mq8 = bool(
        k_dim <= 8192
        and vmem_limit_mb >= 62
        and (
            _l61_gen_hit
            or (h_kv_local == 1 and c_k in (896, 1152, 1280, 1408, 1536, 1664, 1792, 2304, 2560, 2816, 3072, 3584, 3840, 4096, 5120, 5760, 6400, 7680, 8192, 9216, 9600, 10240, 11520, 13440, 15360, 16384, 17280, 18432, 19200, 20480, 23040, 26880, 28800, 30720, 34560, 38400, 46080))
            or (h_kv_local == 2 and c_k in (896, 1152, 1280, 1408, 1536, 1664, 1792, 2048, 2304, 2560, 2816, 3584, 3840, 4096, 5120, 5760, 6144, 6400, 8192, 9600, 11520, 12288, 13440, 14336, 16384, 17280, 18432, 19200, 26880, 28800, 34560, 38400))
        )
    )
    if _l61_ck64_ns is not None:
        num_q_slots = _l61_ck64_ns
        tm_eff = _l61_ck64_tm
    else:
        num_q_slots = min(4 if (_l61_single_prime or (k_dim <= 8192 and vmem_limit_mb >= 62 and c_k in (384, 640, 1920) and t_blk == c_k) or (h_kv_local == 1 and ((_l61_gen_hit and t_blk >= 2560) or (c_k in (6144, 9216, 12288, 15360, 18432, 24576, 30720, 46080) and t_blk == 3072) or (c_k == 5120 and t_blk == 2560) or (c_k in (13440, 26880) and t_blk == 2688) or (c_k in (6400, 9600, 19200, 28800, 38400) and t_blk == 3200) or (c_k == 3840 and t_blk == 3840)))) else (8 if _l61_mq8 else max_q_slots), tp_deg * num_blk)
        tm_eff = 256 if t_blk % 256 == 0 else 128
    x_l61_lvls = 1 if num_blk == 1 else 2
    phys_l61_vmem = (
        x_l61_lvls * t_blk * (k_dim + (128 * 8 if use_rope else 0))
        + 2 * k_dim * kv_cols
        + num_q_slots * t_blk * kv_cols
    )
    tight_l61_mb = max(16, math.ceil(phys_l61_vmem / (1 << 20)) + 4)
    if 24 < tight_l61_mb <= 32:
        tight_l61_mb = 32
    if _l61_ck64_vmem is not None:
        eff_l61_vmem_mb = _l61_ck64_vmem
    elif vmem_limit_mb >= 62 and k_dim <= 8192:
        if h_kv_local == 1 and c_k == 384:
            eff_l61_vmem_mb = 24
        elif h_kv_local == 1 and c_k == 640:
            eff_l61_vmem_mb = 28
        elif h_kv_local == 1 and c_k in (896, 1152, 1280):
            eff_l61_vmem_mb = 32
        elif h_kv_local == 1 and c_k in (1408, 1664, 1920, 2304):
            eff_l61_vmem_mb = 36
        elif h_kv_local == 1 and c_k == 2816:
            eff_l61_vmem_mb = 40
        elif h_kv_local == 1 and c_k == 5120:
            eff_l61_vmem_mb = 58
        elif h_kv_local == 1 and c_k in (1792, 3072, 3584):
            eff_l61_vmem_mb = 44
        elif h_kv_local == 1 and c_k in (5760, 7680, 17280):
            eff_l61_vmem_mb = 48
        elif h_kv_local == 1 and c_k in (3840, 6400, 9600, 19200, 28800):
            eff_l61_vmem_mb = 62
        elif h_kv_local == 1 and c_k == 11520:
            eff_l61_vmem_mb = 54
        elif h_kv_local == 1 and c_k in (13440, 26880):
            eff_l61_vmem_mb = 60
        elif h_kv_local == 1 and c_k in (8192, 16384, 23040, 34560):
            eff_l61_vmem_mb = 52
        elif h_kv_local == 1 and c_k in (2560, 10240):
            eff_l61_vmem_mb = 56
        elif h_kv_local == 2 and c_k == 384:
            eff_l61_vmem_mb = 24
        elif h_kv_local == 2 and c_k == 640:
            eff_l61_vmem_mb = 32
        elif h_kv_local == 2 and c_k == 896:
            eff_l61_vmem_mb = 36
        elif h_kv_local == 2 and c_k in (1152, 1920):
            eff_l61_vmem_mb = 40
        elif h_kv_local == 2 and c_k in (1280, 1408):
            eff_l61_vmem_mb = 44
        elif h_kv_local == 2 and c_k in (1664, 1792, 2304, 2560, 3840, 5120, 6144, 6400, 12288):
            eff_l61_vmem_mb = 48
        elif h_kv_local == 2 and c_k == 2816:
            eff_l61_vmem_mb = 52
        elif h_kv_local == 1 and c_k == 20480:
            eff_l61_vmem_mb = 56
        elif h_kv_local == 1 and c_k in (6144, 9216, 12288, 15360, 18432, 24576, 30720, 38400, 46080):
            eff_l61_vmem_mb = 62
        elif h_kv_local == 2 and c_k in (3584, 5760, 9600, 11520, 13440, 16384, 17280, 19200, 26880, 28800, 34560, 38400):
            eff_l61_vmem_mb = 56
        elif h_kv_local == 2 and c_k in (14336, 18432):
            eff_l61_vmem_mb = 52
        elif h_kv_local == 2 and c_k == 4096 and not use_rope:
            eff_l61_vmem_mb = 32
        elif tight_l61_mb <= 48:
            eff_l61_vmem_mb = tight_l61_mb
        else:
            eff_l61_vmem_mb = vmem_limit_mb
    else:
        eff_l61_vmem_mb = vmem_limit_mb
    if peers_1d is None:
        peers_1d = build_a1_ulysses_peers(tp_deg, tp_axis=tp_axis)
    inv_k_scale = 1.0 / k_scale
    inv_v_scale = 1.0 / v_scale
    kv_unit_scale = k_scale == 1.0 and v_scale == 1.0

    from sglang_tpu.envs import envs as _tpu_envs

    fn_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
    use_fast_norm = bool(fn_env is not None and fn_env.get())
    use_1d_rsem = bool(tp_deg * num_blk >= 256)

    def _kernel(*kargs):
        peers_ref = kargs[0]
        if use_rope:
            x_vmem, w_kv_ref, w_sc_ref, cos_vmem, sin_vmem, kv_out_hbm = kargs[1:7]
            rest = kargs[7:]
        else:
            x_vmem, w_kv_ref, w_sc_ref, kv_out_hbm = kargs[1:5]
            cos_vmem = sin_vmem = None
            rest = kargs[5:]
        kv_send_vmem, kv_rsems, kv_local_sem, kv_ssems = rest

        blk = pl.program_id(0)
        idx = pl.program_id(1)
        me = peers_ref[tp_deg - 1]
        peer = peers_ref[idx]
        row0 = blk * t_blk
        step_id = blk * tp_deg + idx
        qslot = lax.rem(step_id, num_q_slots)
        barrier = pltpu.get_barrier_semaphore() if tp_deg > 1 else None

        @pl.when((blk == 0) & (idx == 0))
        def _sig_barrier():
            if barrier is not None:
                for d in range(1, tp_deg):
                    pl.semaphore_signal(
                        barrier, device_id={tp_axis: lax.rem(me + d, tp_deg)}
                    )

        @pl.when(step_id >= num_q_slots)
        def _wait_reuse():
            prev_step = step_id - num_q_slots
            prev_idx = lax.rem(prev_step, tp_deg)
            prev_blk = lax.div(prev_step, tp_deg)

            @pl.when(prev_idx < tp_deg - 1)
            def _wait_remote():
                pltpu.make_async_copy(
                    kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                    kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                    kv_ssems.at[qslot],
                ).wait()

            @pl.when(prev_idx == tp_deg - 1)
            def _wait_local():
                pltpu.make_async_copy(
                    kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                    kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                    kv_local_sem.at[prev_blk],
                ).wait()

        lane = lax.broadcasted_iota(jnp.int32, (tm_eff, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0
        w_kv_tile = w_kv_ref[0, :, :]
        sc_kv = w_sc_ref[0, :, :]

        for m0 in range(0, t_blk, tm_eff):
            m1 = m0 + tm_eff
            cos_m = cos_vmem[m0:m1, :] if use_rope else None
            sin_m = sin_vmem[m0:m1, :] if use_rope else None
            acc_kv = (
                jnp.dot(x_vmem[m0:m1, :], w_kv_tile, preferred_element_type=jnp.float32)
                * sc_kv
            )
            _emit_kv_to_vmem(
                kv_send_vmem,
                qslot,
                m0,
                m1,
                acc_kv,
                cos_m,
                sin_m,
                is_lo=is_lo,
                mask_lo=None,
                mask_hi=None,
                lane=lane,
                h_kv_local=h_kv_local,
                use_rope=use_rope,
                rope_mode=rope_mode,
                kv_unit_scale=kv_unit_scale,
                inv_k_scale=inv_k_scale,
                inv_v_scale=inv_v_scale,
                use_fast_norm=use_fast_norm,
                vpu_1rsqrt=True,
                even_mask=even_mask,
            )

        if barrier is not None:

            @pl.when((blk == 0) & (idx == 0))
            def _wait_barrier():
                pl.semaphore_wait(barrier, tp_deg - 1)

        @pl.when(idx == tp_deg - 1)
        def _send_local():
            pltpu.make_async_copy(
                kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                kv_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                kv_local_sem.at[blk],
            ).start()

        if tp_deg > 1:

            @pl.when(idx < tp_deg - 1)
            def _send_remote():
                pltpu.make_async_remote_copy(
                    src_ref=kv_send_vmem.at[pl.ds(qslot, 1), :, :],
                    dst_ref=kv_out_hbm.at[pl.ds(me, 1), pl.ds(row0, t_blk), :],
                    send_sem=kv_ssems.at[qslot],
                    recv_sem=kv_rsems.at[me] if use_1d_rsem else kv_rsems.at[me, blk],
                    device_id={tp_axis: peer},
                ).start()

        @pl.when((blk == num_blk - 1) & (idx == tp_deg - 1))
        def _drain_all():
            total_steps = num_blk * tp_deg
            rem = min(num_q_slots, total_steps)
            for tail_step in range(total_steps - rem, total_steps):
                tslot = tail_step % num_q_slots
                tidx = tail_step % tp_deg
                tblk = tail_step // tp_deg
                if tidx < tp_deg - 1:
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_ssems.at[tslot],
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        kv_send_vmem.at[pl.ds(tslot, 1), :, :],
                        kv_out_hbm.at[pl.ds(0, 1), pl.ds(0, t_blk), :],
                        kv_local_sem.at[tblk],
                    ).wait()
            if tp_deg > 1:
                if use_1d_rsem:
                    for r in range(tp_deg):

                        @pl.when(r != me)
                        def _(r=r):
                            pltpu.make_async_copy(
                                kv_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                kv_out_hbm.at[pl.ds(r, 1), pl.ds(0, c_k), :],
                                kv_rsems.at[r],
                            ).wait()
                else:
                    for b in range(num_blk):
                        for r in range(tp_deg):

                            @pl.when(r != me)
                            def _(r=r, b=b):
                                pltpu.make_async_copy(
                                    kv_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    kv_out_hbm.at[pl.ds(r, 1), pl.ds(b * t_blk, t_blk), :],
                                    kv_rsems.at[r, b],
                                ).wait()

    any_spec = pl.BlockSpec(memory_space=getattr(pltpu, "ANY", pltpu.HBM))
    x_map = lambda blk, idx, peers: (blk, 0)
    wq_map = lambda blk, idx, peers: (peers[idx], 0, 0)
    in_specs = [
        pl.BlockSpec((t_blk, k_dim), x_map),
        pl.BlockSpec((1, k_dim, kv_cols), wq_map),
        pl.BlockSpec((1, 1, kv_cols), wq_map),
    ]
    call_args = [peers_1d, x_fp8_shard, w_kv_3d, w_kv_sc_3d]
    if use_rope:
        in_specs.extend(
            [pl.BlockSpec((t_blk, 128), x_map), pl.BlockSpec((t_blk, 128), x_map)]
        )
        call_args.extend([cos_own, sin_own])
    scratches = [
        pltpu.VMEM((num_q_slots, t_blk, kv_cols), jnp.float8_e4m3fn),
        pltpu.SemaphoreType.DMA((tp_deg,)) if use_1d_rsem else pltpu.SemaphoreType.DMA((tp_deg, num_blk)),
        pltpu.SemaphoreType.DMA((num_blk,)),
        pltpu.SemaphoreType.DMA((num_q_slots,)),
    ]
    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_blk, tp_deg),
            in_specs=in_specs,
            out_specs=any_spec,
            scratch_shapes=scratches,
        ),
        out_shape=jax.ShapeDtypeStruct((tp_deg, c_k, kv_cols), jnp.float8_e4m3fn),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            collective_id=7 if tp_deg > 1 else None,
            vmem_limit_bytes=eff_l61_vmem_mb * (1 << 20),
        ),
        name=f"pallas_a1_l61_kv_only_c{c_k}_kv{kv_cols}_tb{t_blk}_ns{num_q_slots}"
        + ("_1dr" if use_1d_rsem else "")
        + ("_fn" if use_fast_norm else "")
        + ("" if use_rope else "_nope"),
    )(*call_args)


def pallas_a1_l61_qg_128(
    x_fp8_rows: jax.Array,
    w_q_2d: jax.Array,
    w_q_sc_2d: jax.Array,
    w_g_2d: jax.Array,
    w_g_sc_2d: jax.Array,
    cos_rows: jax.Array | None = None,
    sin_rows: jax.Array | None = None,
    *,
    h_q_local: int = 8,
    h_kv_local: int = 1,
    rope_mode: str = "interleaved_roll",
    has_rope: bool = True,
    sub_n_q: int = 0,
    vmem_limit_mb: int = 32,
) -> tuple[jax.Array, jax.Array]:
    """Per-rank pruned L61 Q (packed RPA 5D bf16) + Gate (bf16) for `<= 128` rows."""
    use_rope = bool(has_rope)
    if use_rope:
        assert cos_rows is not None and sin_rows is not None
    assert h_kv_local in (1, 2) and h_q_local % 2 == 0
    n_tok, k_dim = x_fp8_rows.shape
    q_size = h_q_local * HEAD_DIM
    num_q_slices = q_size // 128
    assert n_tok >= 8 and n_tok % 8 == 0 and n_tok <= 256
    assert w_q_2d.shape == (k_dim, q_size) and w_g_2d.shape == (k_dim, q_size)
    use_tp16_u32 = bool(h_kv_local == 1 and q_size == 512 and k_dim <= 8192)
    use_tp8_n64_u32 = bool(h_kv_local == 2 and q_size == 1024 and n_tok in (8, 16, 32, 64, 96) and k_dim <= 8192)
    use_l61_u32 = bool(use_tp16_u32 or use_tp8_n64_u32)
    eff_sub_n_q = (
        sub_n_q
        if (sub_n_q > 0 and q_size % sub_n_q == 0)
        else (
            512
            if (use_tp8_n64_u32 and n_tok >= 64)
            else (
                1024
                if use_tp8_n64_u32
                else (
                    512
                    if ((use_tp16_u32 and n_tok >= 16) or (q_size > 512 and q_size % 512 == 0))
                    else (256 if (q_size <= 512 and q_size % 256 == 0) else 128)
                )
            )
        )
    )
    sub_n_g = 512 if (q_size > 512 and q_size % 512 == 0) else q_size
    step_slices = eff_sub_n_q // 128

    from sglang_tpu.envs import envs as _tpu_envs

    fn_env = getattr(_tpu_envs, "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM", None)
    use_fast_norm = bool(fn_env is not None and fn_env.get())

    def _qg_kernel(*refs):
        if use_rope:
            x_ref, wq_ref, wqs_ref, wg_ref, wgs_ref, cos_ref, sin_ref, q_out_ref, g_out_ref = refs
            cos_m = cos_ref[...]
            sin_m = sin_ref[...]
        else:
            x_ref, wq_ref, wqs_ref, wg_ref, wgs_ref, q_out_ref, g_out_ref = refs
            cos_m = sin_m = None
        lane = lax.broadcasted_iota(jnp.int32, (n_tok, 128), 1)
        is_lo = lane < 64
        even_mask = (lane & 1) == 0 if use_l61_u32 else None
        mask_lo = None if use_l61_u32 else is_lo.astype(jnp.float32)
        mask_hi = None if use_l61_u32 else (1.0 - mask_lo)
        if use_l61_u32:
            k_mask_lo_u = jnp.where(is_lo, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80008000))
            k_mask_hi_u = jnp.where(is_lo, jnp.uint32(0x80008000), jnp.uint32(0xFFFFFFFF))
        x_m = x_ref[...]
        q_words = q_out_ref.bitcast(jnp.uint32).at[0].reshape(n_tok * num_q_slices, 128)
        for s0 in range(0, num_q_slices, step_slices):
            c0 = s0 * 128
            c1 = c0 + eff_sub_n_q
            acc_q = (
                jnp.dot(x_m, wq_ref[:, c0:c1], preferred_element_type=jnp.float32)
                * wqs_ref[:, c0:c1]
            )
            for ds in range(step_slices):
                s = s0 + ds
                q_norm = _dual_head_rmsnorm_128(
                    acc_q[:, ds * 128 : (ds + 1) * 128],
                    is_lo,
                    mask_lo,
                    mask_hi,
                    QUERY_SCALE,
                    eps=1e-5,
                    fast_6roll=use_fast_norm,
                    vpu_1rsqrt=use_l61_u32,
                )
                q_bf16 = (
                    _rope_128_vreg(q_norm, cos_m, sin_m, lane, rope_mode=rope_mode, even_mask=even_mask)
                    if use_rope
                    else q_norm
                ).astype(jnp.bfloat16)
                kv_head0 = (h_kv_local == 1) or (s < num_q_slices // 2)
                if use_l61_u32:
                    q_words[pl.ds(s, n_tok, stride=num_q_slices)] = _rpa_q_word_u32(
                        q_bf16, is_lo, k_mask_lo_u if kv_head0 else k_mask_hi_u
                    )
                else:
                    q_words[pl.ds(s, n_tok, stride=num_q_slices)] = _rpa_q_word(
                        q_bf16, is_lo, mask_lo if kv_head0 else mask_hi
                    )

        if sub_n_g == q_size:
            g_out_ref[...] = (
                jnp.dot(x_m, wg_ref[...], preferred_element_type=jnp.float32)
                * wgs_ref[...]
            ).astype(jnp.bfloat16)
        else:
            for c0 in range(0, q_size, sub_n_g):
                c1 = c0 + sub_n_g
                g_out_ref[:, c0:c1] = (
                    jnp.dot(x_m, wg_ref[:, c0:c1], preferred_element_type=jnp.float32)
                    * wgs_ref[:, c0:c1]
                ).astype(jnp.bfloat16)

    in_specs = [
        pl.BlockSpec((n_tok, k_dim), lambda: (0, 0)),
        pl.BlockSpec((k_dim, q_size), lambda: (0, 0)),
        pl.BlockSpec((1, q_size), lambda: (0, 0)),
        pl.BlockSpec((k_dim, q_size), lambda: (0, 0)),
        pl.BlockSpec((1, q_size), lambda: (0, 0)),
    ]
    call_args = [x_fp8_rows, w_q_2d, w_q_sc_2d, w_g_2d, w_g_sc_2d]
    if use_rope:
        in_specs.extend(
            [
                pl.BlockSpec((n_tok, 128), lambda: (0, 0)),
                pl.BlockSpec((n_tok, 128), lambda: (0, 0)),
            ]
        )
        call_args.extend([cos_rows, sin_rows])
    eff_l61_qg_vmem_mb = (
        ((28 if n_tok in (8, 16) else 32) if use_tp8_n64_u32 else (28 if n_tok >= 256 else 24))
        if (vmem_limit_mb == 32 and k_dim <= 8192)
        else vmem_limit_mb
    )
    return pl.pallas_call(
        _qg_kernel,
        grid=(),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((1, n_tok, num_q_slices, 2, 128), lambda: (0, 0, 0, 0, 0)),
            pl.BlockSpec((n_tok, q_size), lambda: (0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((1, n_tok, num_q_slices, 2, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tok, q_size), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=eff_l61_qg_vmem_mb * (1 << 20),
        ),
        name=f"pallas_a1_l61_qg_n{n_tok}_q{q_size}_snq{eff_sub_n_q}"
        + ("_fn" if use_fast_norm else "")
        + ("" if use_rope else "_nope"),
    )(*call_args)
