# SPDX-License-Identifier: Apache-2.0
"""Unfused reference of the Engram-aware mHC seam (SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM).

The served chain at a boundary into an Engram layer, transcribed op for op from
the torch path: post (``deepseek_v4_mhc.post`` torch impl), Engram gate
(``hooks.tpu_dsv41_engram_gate``), the flat collapse with the previous ``pre``
(``hooks.tpu_dsv41_hc_combine``) and RMSNorm, and the next sublayer's
``mix_stats`` + Sinkhorn split. ``dtype`` float32 with ``round_bf16`` keeps the
served rounding points (R', R'', the collapse and the norm in BF16); float64
without it is the exact reference both arms are measured against.
Used by the tests and the TPU benches only.
"""

import jax
import jax.numpy as jnp


def _round(x, round_bf16):
    return x.astype(jnp.bfloat16).astype(x.dtype) if round_bf16 else x


def _sign_bit(x):
    # jnp.signbit lowers to a mixed s32/u32 shift that XLA:TPU rejects at some
    # shapes; read the sign bit through a same-width integer bitcast (-0.0 is
    # negative, as engram_host.signed_sqrt).
    itype = {2: jnp.int16, 4: jnp.int32, 8: jnp.int64}[x.dtype.itemsize]
    return jax.lax.bitcast_convert_type(x, itype) < 0


def signed_sqrt(dot, clamp_value):
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), clamp_value))
    return jnp.where(_sign_bit(dot), -magnitude, magnitude)


def post(y, residual, post_mix, comb, *, dtype=jnp.float32, round_bf16=True):
    """R'[j] = post[j] * y + sum_i comb[i, j] * R[i]; residual [T, M, D]."""
    y, residual = y.astype(dtype), residual.astype(dtype)
    post_mix, comb = post_mix.astype(dtype), comb.astype(dtype)
    out = post_mix[:, :, None] * y[:, None, :] + jnp.sum(
        comb[:, :, :, None] * residual[:, :, None, :], axis=1
    )
    return _round(out, round_bf16)


def engram_gate(
    h, kv, weight, keep, *, eps, clamp_value, dtype=jnp.float32, round_bf16=True
):
    """h [T, M, D] (R'), kv [T, (M + 1) * D], weight [M, D], keep [T] -> R''."""
    t, m, d = h.shape
    h = h.astype(dtype)
    key = kv[:, : m * d].astype(dtype).reshape(t, m, d)
    value = kv[:, m * d :].astype(dtype)
    weight = weight.astype(dtype)
    rstd = jax.lax.rsqrt(jnp.mean(h * h, -1) + eps) * jax.lax.rsqrt(
        jnp.mean(key * key, -1) + eps
    )
    dot = jnp.sum(h * weight * key, -1) * rstd * d**-0.5
    gate = jax.nn.sigmoid(signed_sqrt(dot, clamp_value))
    out = _round(h + gate[..., None] * value[:, None, :], round_bf16)
    return jnp.where(keep[:, None, None] > 0, h, out)


def collapse_norm(
    r2, pre, norm_weight, *, norm_eps, dtype=jnp.float32, round_bf16=True
):
    """The flat collapse ((t0 + t2) + (t1 + t3)) and RMSNorm."""
    r2, pre = r2.astype(dtype), pre.astype(dtype)
    t = [pre[:, k : k + 1] * r2[:, k] for k in range(4)]
    combined = _round((t[0] + t[2]) + (t[1] + t[3]), round_bf16)
    rstd = jax.lax.rsqrt(jnp.mean(combined * combined, -1, keepdims=True) + norm_eps)
    return _round(combined * rstd * norm_weight.astype(dtype), round_bf16)


def mix_gates(
    r2,
    fn,
    scale,
    base,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    dtype=jnp.float32,
    precision=None,
):
    """mix_stats + split Sinkhorn of R'' [T, M, D]: (pre, post, comb)."""
    t, m, d = r2.shape
    flat = r2.reshape(t, m * d).astype(dtype)
    mixes = jnp.dot(flat, fn.astype(dtype).T, precision=precision) * jax.lax.rsqrt(
        jnp.mean(flat * flat, -1, keepdims=True) + rms_eps
    )
    scale, base = scale.astype(dtype), base.astype(dtype)
    pre = jax.nn.sigmoid(mixes[:, :m] * scale[0] + base[:m]) + hc_eps
    post_mix = 2 * jax.nn.sigmoid(mixes[:, m : 2 * m] * scale[1] + base[m : 2 * m])
    comb = (mixes[:, 2 * m :] * scale[2] + base[2 * m :]).reshape(t, m, m)
    comb = jnp.exp(comb - comb.max(2, keepdims=True))
    comb = comb / comb.sum(2, keepdims=True) + hc_eps
    comb = comb / (comb.sum(1, keepdims=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(2, keepdims=True) + hc_eps)
        comb = comb / (comb.sum(1, keepdims=True) + hc_eps)
    return pre, post_mix, comb


def chain(
    y,
    residual,
    post_mix,
    comb,
    pre,
    fn,
    scale,
    base,
    norm_weight,
    kv,
    gate_weight,
    keep,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
    eps,
    clamp_value,
    dtype=jnp.float32,
    round_bf16=True,
    precision=None,
):
    """(R'' [T, M * D], normalized [T, D], next_pre, next_post, next_comb) of the
    unfused chain; ``y`` None: ``residual`` already is R' (Engram + pre)."""
    t = residual.shape[0]
    r3 = residual.reshape(t, 4, -1)
    if y is None:
        r1 = r3.astype(dtype)
    else:
        r1 = post(y, r3, post_mix, comb, dtype=dtype, round_bf16=round_bf16)
    r2 = engram_gate(
        r1,
        kv,
        gate_weight,
        keep,
        eps=eps,
        clamp_value=clamp_value,
        dtype=dtype,
        round_bf16=round_bf16,
    )
    normalized = collapse_norm(
        r2, pre, norm_weight, norm_eps=norm_eps, dtype=dtype, round_bf16=round_bf16
    )
    gates = mix_gates(
        r2,
        fn,
        scale,
        base,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        dtype=dtype,
        precision=precision,
    )
    return (r2.reshape(t, -1), normalized) + gates
