# SPDX-License-Identifier: Apache-2.0
"""Reference arithmetic of the DSpark draft MoE on its default (gmm_v2) path, for
the precision-matched fused draft EP.

The default path at DP8 runs each rank's local experts on the DP-gathered rows
through gmm_v2 with K512 (block-512 FP4) weights. Each GEMM quantizes its lhs to
FP8 per row and per 512-column block. The quantization, the per-block scaling and
the accumulation follow the quantized-lhs path of sglang_tpu/moe/pallas/gmm_v2.py:
- absmax in the lhs dtype (BF16);
- scale = absmax / 448 and its inverse (0 where the scale is 0), both in that dtype;
- q = (x * inverse) cast to float8_e4m3fn;
- the block partial: an f32 dot cast to the accumulator dtype, which is BF16 for a
  quantized lhs (gmm_v2's acc_dtype default);
- that partial times the lhs scale, then times the rhs scale, in the scales dtype
  (the accumulator dtype unless SGLANG_TPU_FP8_MOE_FP32_SCALES), cast back to the
  accumulator dtype (gmm_v2._scale_quantized_partial);
- blocks summed in order from zero within one k tile; each tile's sum added to the
  running total of the previous tiles (acc = tile_sum + acc_ref), in BF16.

GEMM1 on packed FP4 with the clamped SwiGLU runs unfused (fused_moe_op): its BF16
output goes through apply_act_fn "silu_and_mul_clamp:10" on the BF16 gate and up
(clamp in BF16, SiLU of the gate in f32, product cast to BF16). The intermediate
is quantized the same way, per 512 columns over its padded width. The GEMM2 output
is BF16. The combine sums the BF16 expert outputs times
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


def bf16_round(x: jax.Array) -> jax.Array:
    """x rounded to BF16 values, as f32. Every BF16 rounding below goes through
    lax.reduce_precision on f32: XLA may drop a plain BF16 convert where excess
    precision is allowed (its default), and these functions must give the same
    bits under any flags."""
    return lax.reduce_precision(x.astype(jnp.float32), exponent_bits=8, mantissa_bits=7)


def _in(x: jax.Array, dtype) -> jax.Array:
    """x rounded to dtype's values, as f32 (BF16 explicitly; f32 as is)."""
    if jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
        return bf16_round(x)
    return x.astype(jnp.float32)


def quant_blocks(x: jax.Array, qb: int = QB) -> tuple[jax.Array, jax.Array]:
    """gmm_v2's lhs quantization: x [m, k] in its own dtype (BF16), k % qb == 0.
    Returns (q [m, k] fp8, scale [m, k // qb] in x's dtype)."""
    m, k = x.shape
    if k % qb:
        raise ValueError(f"width {k} is not a multiple of {qb}")
    xb = _in(x.reshape(m, k // qb, qb), x.dtype)
    amax = jnp.max(jnp.abs(xb), axis=-1, keepdims=True)
    scale = _in(amax / FP8_MAX, x.dtype)
    inv = jnp.where(
        scale == 0, 0.0, _in(1 / jnp.where(scale == 0, 1.0, scale), x.dtype)
    )
    q = _in(xb * inv, x.dtype).astype(FP8)
    return q.reshape(m, k), scale[..., 0].astype(x.dtype)


def block_gemm(
    q: jax.Array,
    lhs_scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    tile_k: int,
    qb: int = QB,
    acc_dtype=jnp.bfloat16,
    scales_dtype=None,
) -> jax.Array:
    """gmm_v2's quantized-lhs contraction. q [m, k] fp8, lhs_scale [m, nb],
    w [k, n] fp8 (FP4 values widened exactly), w_scale [nb, n]; ``tile_k`` (a
    multiple of qb dividing k) is the k tile gmm_v2 runs, which sets the grouping
    of the sums. Returns [m, n] in ``acc_dtype``."""
    sd = acc_dtype if scales_dtype is None else scales_dtype
    k = q.shape[1]
    if tile_k % qb or k % tile_k:
        raise ValueError(f"tile_k {tile_k} must be a multiple of {qb} dividing {k}")
    total = None
    for t0 in range(0, k, tile_k):
        tile = jnp.zeros((q.shape[0], w.shape[1]), jnp.float32)
        for k0 in range(t0, t0 + tile_k, qb):
            b = k0 // qb
            part = _in(
                lax.dot_general(
                    q[:, k0 : k0 + qb],
                    w[k0 : k0 + qb],
                    _DN,
                    preferred_element_type=jnp.float32,
                ),
                acc_dtype,
            )
            scaled = _in(_in(part, sd) * _in(lhs_scale[:, b : b + 1], sd), sd)
            scaled = _in(scaled * _in(w_scale[b : b + 1], sd), sd)
            tile = _in(tile + _in(scaled, acc_dtype), acc_dtype)
        total = tile if total is None else _in(tile + total, acc_dtype)
    return total.astype(acc_dtype)


def clamped_swiglu(gate: jax.Array, up: jax.Array, limit: float = SWIGLU_LIMIT):
    """gmm_v2.apply_act_fn "silu_and_mul_clamp:<limit>": clamp in the input dtype,
    SiLU of the gate in f32, product cast back to the input dtype."""
    dtype = gate.dtype
    gate = jnp.minimum(_in(gate, dtype), limit)
    up = jnp.clip(_in(up, dtype), -limit, limit)
    return _in(jax.nn.silu(gate) * up, dtype).astype(dtype)


def expert_ffn(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    *,
    inter_padded: int,
    tile_k1: int,
    tile_k2: int,
) -> jax.Array:
    """One expert on rows x [m, hidden] BF16: w1 [hidden, 2 * inter_padded] fp8
    (gate | up), w2 [inter_padded, hidden] fp8, block-512 scales; tile_k1 / tile_k2
    are gmm_v2's k tiles for the two GEMMs. BF16 [m, hidden]."""
    q1, s1 = quant_blocks(x)
    gu = block_gemm(q1, s1, w1, w1_scale, tile_k=tile_k1).astype(jnp.bfloat16)
    mid = clamped_swiglu(gu[:, :inter_padded], gu[:, inter_padded:])
    q2, s2 = quant_blocks(mid)
    return block_gemm(q2, s2, w2, w2_scale, tile_k=tile_k2).astype(jnp.bfloat16)


def combine(expert_out: jax.Array, weights: jax.Array) -> jax.Array:
    """expert_out [m, k, hidden] BF16, weights [m, k]: f32 weighted sum of the BF16
    outputs with BF16-rounded weights, cast to BF16."""
    w = bf16_round(weights)
    total = jnp.sum(bf16_round(expert_out) * w[..., None], axis=1)
    return bf16_round(total).astype(jnp.bfloat16)


def fallback_reduce(rank_partials: jax.Array) -> jax.Array:
    """The default path's cross-rank step: per-rank BF16 partials [r, m, hidden]
    summed (an all-reduce; association order is the collective's)."""
    return bf16_round(jnp.sum(bf16_round(rank_partials), axis=0)).astype(jnp.bfloat16)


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


def shared_swiglu(gate: jax.Array, up: jax.Array, limit: float = SWIGLU_LIMIT):
    """The shared MLP's activation on TPU (DeepseekV2MLP: BF16 clamp, then native
    F.silu(gate) * up): torch_tpu's SiLU promotes the BF16 gate to f32, computes
    gate / (1 + exp(-gate)) and rounds to BF16; the product with the BF16 up is
    BF16."""
    g32 = jnp.minimum(bf16_round(gate), limit)
    up = jnp.clip(bf16_round(up), -limit, limit)
    silu = bf16_round(g32 / (1.0 + jnp.exp(-g32)))
    return bf16_round(silu * up).astype(jnp.bfloat16)


def shared_partials_from_codes(
    x: jax.Array,
    gu_q: jax.Array,
    gu_scale: jax.Array,
    down_q: jax.Array,
    down_scale: jax.Array,
    *,
    tp: int,
    limit: float = SWIGLU_LIMIT,
) -> list:
    """The TP ranks' BF16 shared-expert partials from quantized weights:
    gu_q [hidden, 2 * inter] fp8 (gate | up columns) with per-column gu_scale
    [2 * inter]; down_q [inter, hidden] fp8 whose K shard r (inter / tp rows) has
    per-output scale down_scale[r] [hidden]. Rank r computes its gate and up
    columns (column parallel: the replicated per-row activation scale), the
    activation, and its down shard's partial."""
    inter = down_q.shape[0]
    shard = inter // tp
    partials = []
    for r in range(tp):
        cols = slice(r * shard, (r + 1) * shard)
        up_cols = slice(inter + r * shard, inter + (r + 1) * shard)
        gate = bf16_round(fp8_linear(x, gu_q[:, cols], gu_scale[cols]))
        up = bf16_round(fp8_linear(x, gu_q[:, up_cols], gu_scale[up_cols]))
        mid = shared_swiglu(gate, up, limit)
        partials.append(
            bf16_round(fp8_linear(mid, down_q[cols], down_scale[r])).astype(
                jnp.bfloat16
            )
        )
    return partials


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
    gu_q, gu_scale = channelwise_quant(w_gate_up)
    down = [
        channelwise_quant(w_down[:, r * shard : (r + 1) * shard]) for r in range(tp)
    ]
    down_q = jnp.concatenate([q for q, _ in down])
    down_scale = jnp.stack([s for _, s in down])
    partials = shared_partials_from_codes(x, gu_q, gu_scale, down_q, down_scale, tp=tp)
    return fallback_reduce(jnp.stack(partials))


# --------------------------------------------------------------------------- #
# Router and routed partial of the default path.
# --------------------------------------------------------------------------- #
def fallback_route(
    logits: jax.Array, bias: jax.Array, *, topk: int, renormalize: bool = True
):
    """topk.biased_topk_impl (sqrtsoftplus) on BF16 gate logits [m, e], as
    torch_tpu lowers it: softplus as BF16 exp then BF16 log1p (x > 20 passes
    through), the square root in BF16, the f32 correction bias added for
    selection, the selected unbiased scores renormalized in f32 by
    (sum + 1e-20). Returns (unscaled f32 weights [m, k], ids [m, k]); the routed
    scale is applied to the output (routed_partial)."""
    x = bf16_round(logits)
    e = bf16_round(jnp.exp(x))  # BF16 exp
    softplus = jnp.where(x > 20.0, x, bf16_round(jnp.log1p(e)))  # BF16 log1p
    scores = bf16_round(jnp.sqrt(softplus))  # BF16 sqrt
    choice = scores.astype(jnp.float32) + bias.astype(jnp.float32)[None, :]
    _, ids = lax.top_k(choice, topk)
    weights = jnp.take_along_axis(scores, ids, axis=-1).astype(jnp.float32)
    if renormalize:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return weights, ids.astype(jnp.int32)


def routed_partial(
    expert_out: jax.Array, weights: jax.Array, routed_scaling_factor: float
) -> jax.Array:
    """One owner's routed output on the default path: combine (BF16-rounded
    unscaled weights, f32 sum, BF16), then times the routed scale in BF16
    (deepseek_v2 forward_normal), before its BF16 shared partial is added."""
    scale = bf16_round(jnp.float32(routed_scaling_factor))
    return bf16_round(bf16_round(combine(expert_out, weights)) * scale).astype(
        jnp.bfloat16
    )
