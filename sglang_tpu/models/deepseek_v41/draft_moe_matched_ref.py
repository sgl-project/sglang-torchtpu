# SPDX-License-Identifier: Apache-2.0
"""Reference arithmetic of the DSpark draft MoE on its default (gmm_v2) path, for
the precision-matched fused draft EP.

The default path at DP8 runs each rank's local experts on the DP-gathered rows
through gmm_v2 with K512 (block-512 FP4) weights. Each GEMM quantizes its lhs to
FP8 per row and per 512-column block. The quantization and the per-block scaling
follow sglang_tpu/moe/pallas/gmm_v2.py exactly:
- absmax in the lhs dtype (BF16);
- scale = absmax / 448 and its inverse (0 where the scale is 0), both in that dtype;
- q = (x * inverse) cast to float8_e4m3fn;
- the block partial (f32 dot) times the lhs scale, then times the rhs scale, in
  the scales dtype (gmm_v2._scale_quantized_partial), accumulated in f32.

The GEMM1 output is the f32 accumulator through the activation, cast to BF16. The
intermediate is quantized the same way, per 512 columns over its padded width.
The GEMM2 output is cast to BF16. The combine sums the BF16 expert outputs times
BF16-rounded top-k weights in f32 and casts the sum to BF16.

These functions run on any JAX backend. The matched fused kernel must reproduce
``expert_ffn`` per (row, expert) and ``combine`` per row. The fallback differs
only in where the per-rank partial sums and the BF16 all-reduce happen
(``fallback_reduce``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0
QB = 512
SWIGLU_LIMIT = 10.0
_DN = (((1,), (0,)), ((), ()))


def quant_blocks(x: jax.Array, qb: int = QB) -> tuple[jax.Array, jax.Array]:
    """gmm_v2's lhs quantization: x [m, k] in its own dtype (BF16), k % qb == 0.
    Returns (q [m, k] fp8, scale [m, k // qb] in x's dtype)."""
    m, k = x.shape
    if k % qb:
        raise ValueError(f"width {k} is not a multiple of {qb}")
    xb = x.reshape(m, k // qb, qb)
    amax = jnp.max(jnp.abs(xb), axis=-1, keepdims=True)
    scale = amax / FP8_MAX
    inv = jnp.where(scale == 0, 0, 1 / scale)
    q = (xb * inv).astype(FP8)
    return q.reshape(m, k), scale[..., 0]


def block_gemm(
    q: jax.Array,
    lhs_scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    qb: int = QB,
    scales_dtype=jnp.float32,
) -> jax.Array:
    """sum_b ((dot(q_b, w_b) * lhs_scale_b) * w_scale_b), each term rounded to the
    f32 accumulator. q [m, k] fp8, lhs_scale [m, nb], w [k, n] fp8 (FP4 values
    widened exactly), w_scale [nb, n]. Returns f32 [m, n]."""
    nb = q.shape[1] // qb
    acc = jnp.zeros((q.shape[0], w.shape[1]), jnp.float32)
    for b in range(nb):
        part = lax.dot_general(
            q[:, b * qb : (b + 1) * qb],
            w[b * qb : (b + 1) * qb],
            _DN,
            preferred_element_type=jnp.float32,
        )
        scaled = part.astype(scales_dtype) * lhs_scale[:, b : b + 1].astype(
            scales_dtype
        )
        scaled = scaled * w_scale[b : b + 1].astype(scales_dtype)
        acc = acc + scaled.astype(jnp.float32)
    return acc


def clamped_swiglu(gate: jax.Array, up: jax.Array, limit: float = SWIGLU_LIMIT):
    gate = jnp.minimum(gate, limit)
    up = jnp.clip(up, -limit, limit)
    return jax.nn.silu(gate) * up


def expert_ffn(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    *,
    inter_padded: int,
) -> jax.Array:
    """One expert on rows x [m, hidden] BF16: w1 [hidden, 2 * inter_padded] fp8
    (gate | up), w2 [inter_padded, hidden] fp8, block-512 scales. BF16 [m, hidden]."""
    q1, s1 = quant_blocks(x)
    acc1 = block_gemm(q1, s1, w1, w1_scale)
    mid = clamped_swiglu(acc1[:, :inter_padded], acc1[:, inter_padded:])
    mid = mid.astype(jnp.bfloat16)
    q2, s2 = quant_blocks(mid)
    return block_gemm(q2, s2, w2, w2_scale).astype(jnp.bfloat16)


def combine(expert_out: jax.Array, weights: jax.Array) -> jax.Array:
    """expert_out [m, k, hidden] BF16, weights [m, k]: f32 weighted sum of the BF16
    outputs with BF16-rounded weights, cast to BF16."""
    w = weights.astype(jnp.bfloat16).astype(jnp.float32)
    total = jnp.sum(expert_out.astype(jnp.float32) * w[..., None], axis=1)
    return total.astype(jnp.bfloat16)


def fallback_reduce(rank_partials: jax.Array) -> jax.Array:
    """The default path's cross-rank step: per-rank BF16 partials [r, m, hidden]
    summed (an all-reduce; association order is the collective's)."""
    return jnp.sum(rank_partials.astype(jnp.float32), axis=0).astype(jnp.bfloat16)


# --------------------------------------------------------------------------- #
# Shared expert: the default TP8 placement's quantization on replicated compute.
# --------------------------------------------------------------------------- #
# Under the default (SGLANG_SHARED_EXPERT_TP1 unset) the shared gate_up is column
# parallel (each rank owns output columns over the full K, so per-row activation
# and per-output-row weight scales are those of a replicated layer) and the down
# projection is row parallel: each rank owns a K shard of inter / tp columns, with
# its own per-row activation scale and per-(output row, shard) weight scale, and
# the BF16 shard partials meet in the all-reduce. sglang_tpu/fp8_linear.py:
# weight scale = max(|w_row| / 448, 1e-12) in f32 over the row's local K;
# activation scale = max(amax(|x_row|) / 448, 1e-12) in f32; q = (x / scale)
# cast to fp8; out = dot(q, w) f32 * x_scale * w_scale.


def channelwise_quant(w_out_k: jax.Array) -> tuple[jax.Array, jax.Array]:
    """fp8_linear._set_channelwise_fp8_weight: w [n, k] -> (q [k, n], scale [n])."""
    wf = w_out_k.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(wf), axis=1) / FP8_MAX, 1e-12)
    q = jnp.clip(wf / scale[:, None], -FP8_MAX, FP8_MAX).astype(FP8)
    return q.T, scale


def rowquant(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """fp8_linear._quantize_activation_per_row: x [m, k] -> (q, scale [m, 1] f32)."""
    scale = jnp.maximum(
        jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32) / FP8_MAX,
        1e-12,
    )
    return (x.astype(jnp.float32) / scale).astype(FP8), scale


def fp8_linear(x: jax.Array, q_w: jax.Array, w_scale: jax.Array) -> jax.Array:
    xq, xs = rowquant(x)
    out = lax.dot_general(xq, q_w, _DN, preferred_element_type=jnp.float32)
    return out * xs * w_scale[None, :]


def shared_expert_tp_equivalent(
    x: jax.Array, w_gate_up: jax.Array, w_down: jax.Array, *, tp: int
) -> jax.Array:
    """The shared expert's output with the default TP placement's quantization:
    x [m, hidden] BF16; w_gate_up [2 * inter, hidden] and w_down [hidden, inter]
    dequantized (the block-FP8 checkpoint weights). Each down shard's BF16
    partial is summed in f32 and the sum cast to BF16 (the all-reduce, here with
    the routed experts' partials left out)."""
    inter = w_down.shape[1]
    if inter % tp:
        raise ValueError(f"intermediate {inter} does not split {tp} ways")
    shard = inter // tp
    partials = []
    for r in range(tp):
        cols = jnp.concatenate(
            [
                w_gate_up[r * shard : (r + 1) * shard],
                w_gate_up[inter + r * shard : inter + (r + 1) * shard],
            ]
        )
        qg, sg = channelwise_quant(cols)
        gu = fp8_linear(x, qg, sg).astype(jnp.bfloat16)
        mid = clamped_swiglu(
            gu[:, :shard].astype(jnp.float32), gu[:, shard:].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        qd, sd = channelwise_quant(w_down[:, r * shard : (r + 1) * shard])
        partials.append(fp8_linear(mid, qd, sd).astype(jnp.bfloat16))
    return fallback_reduce(jnp.stack(partials))
