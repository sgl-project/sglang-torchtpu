# SPDX-License-Identifier: Apache-2.0
"""Stub of ``kernels/l2_mk_segment.segment_call``: the same contract, run as the
unfused serving chain of each plain layer (one Pallas call or XLA op per step).

Lets the Layout-2 verify integration (l2_verify_mk, l2_mk_program) build, export
and run before the segment kernel exists (SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB=1,
or when that module is missing). Per layer, as the Perf Lab pack
``sglang-dsv41-l2-layer-unfused`` chains the c4 serving path:

  K-9   qa_chain_op._boundary_qa_rope: fold the pending y, the attention gates,
        the wqkv_a W8A8 + q/kv RMSNorm + kv RoPE epilogue
  qb    the XLA FP8 wq_b, then the V4 Pallas RoPE
  csa2  ops/csa2._attend_gathered over the layer's SWA pages and the gathered
        main records
  oproj the FP8 wo_a and wo_b, then the two-shot all-reduce (rank input)
  K-10  shifted_post_pre_rms._shifted_jax
  MoE   sqrtsoftplus choice top-k router, the local EP4 expert loop and the TP8
        shared expert, then the two-shot all-reduce

Not for timing: the kernel attends this step's rows from VMEM, the stub writes
them into a copy of each layer's SWA pages first (``swa_overlay``).
"""

from typing import Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp

WORLD = 8
MULT = 4
HEAD_DIM = 512
MAX_SELECTED = 512
Q_RANK = 1280
RENORM_EPS = 1e-20
SWIGLU_LIMIT = 10.0
# local_expert_moe.LOOP_ROW_ALIGN: the expert loop runs whole sublane tiles.
LOOP_ROW_ALIGN = 8


class SegmentOut(NamedTuple):
    y: jax.Array  # [T, 5120] bf16, the last layer's MoE output, not yet folded
    residual: jax.Array  # [T, 20480] bf16
    post: jax.Array  # [T, 4] f32
    comb: jax.Array  # [T, 4, 4] f32
    pre: jax.Array  # [T, 4] f32
    kv: jax.Array  # [L, T, 512] bf16, each layer's new SWA row


def _fp8_linear(x, w, s):
    """fp8_linear.apply_tpu_fp8_linear's XLA path: rows padded to 16, per-row
    FP8 activations (f32 amax / max), f32 dot, row and channel scales."""
    t = x.shape[0]
    pad = -t % 16
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
    xf = x.astype(jnp.float32)
    xs = jnp.maximum(
        jnp.max(jnp.abs(xf), axis=1, keepdims=True) / float(jnp.finfo(w.dtype).max),
        1e-12,
    )
    xq = (xf / xs).astype(w.dtype)
    out = jax.lax.dot_general(
        xq, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    out = out * xs * s.reshape(1, -1).astype(jnp.float32)
    return out[:t].astype(x.dtype)


def _router(x, gate_w, gate_bias, route_bias, *, topk, routed_scale):
    """sqrt(softplus(logits)) scores, choice = scores + bias, the top-k kernel,
    renormalized and scaled (router_topk_tpu.vision_topk_around's text path)."""
    from sglang_tpu.kernels.router_topk import router_topk_jax

    logits = jnp.dot(x, gate_w, preferred_element_type=jnp.float32)
    scores = jnp.sqrt(jax.nn.softplus(logits))
    choice = scores + gate_bias[None, :].astype(jnp.float32)
    if route_bias is not None:
        choice = choice + route_bias
    weights, ids = router_topk_jax(
        scores,
        jnp.zeros((scores.shape[1],), jnp.float32),
        topk,
        False,
        0.0,
        1.0,
        prescored=True,
        choice=choice,
    )
    total = jnp.sum(weights, axis=-1, keepdims=True, dtype=jnp.float32)
    return weights / (total + RENORM_EPS) * routed_scale, ids


def _routed(x, ids, weights, tables, ep_rank, *, logical_inter):
    """This rank's local experts (EP rank ``ep_rank``) through the expert loop."""
    from sglang_tpu.models.deepseek_v41 import fused_ep
    from sglang_tpu.models.deepseek_v41.local_expert_loop import build_expert_loop

    w1, w2, s1, s2 = tables
    n_local = w1.shape[0]
    local = ids - ep_rank * n_local
    valid = (local >= 0) & (local < n_local)
    weights = jnp.where(valid, weights, 0.0)
    local = jnp.where(valid, local, -1).astype(jnp.int32)
    t = x.shape[0]
    pad = -t % LOOP_ROW_ALIGN
    if pad:  # padding rows pick nothing
        x = jnp.pad(x, ((0, pad), (0, 0)))
        local = jnp.pad(local, ((0, pad), (0, 0)), constant_values=-1)
        weights = jnp.pad(weights, ((0, pad), (0, 0)))
    loop = build_expert_loop(
        rows=t + pad,
        topk=ids.shape[1],
        n_local=n_local,
        hidden=x.shape[1],
        padded_inter=w2.shape[1],
        logical_inter=logical_inter,
        act_fn=fused_ep.ACT_FN,
    )
    return loop(x, local, weights, w1, w2, s1, s2)[:t]


def _shared(x, w13, s13, w2, s2):
    """TP8 shared expert: FP8 gate|up, clamped SwiGLU, FP8 down (a partial)."""
    half = w2.shape[0]
    gu = _fp8_linear(x, w13, s13).astype(jnp.float32)
    gate = jnp.minimum(jax.nn.silu(gu[:, :half]), SWIGLU_LIMIT)
    up = jnp.clip(gu[:, half:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return _fp8_linear((gate * up).astype(x.dtype), w2, s2)


def _attention(
    q, w, *, ratio, main, positions, inv_rope, starts, swa_meta, sm_scale, swa
):
    from sglang_tpu.models.deepseek_v41.ops.csa2 import _attend_gathered

    words, scales, counts = main
    if counts is None:
        counts = jnp.minimum((positions + 1) // ratio, MAX_SELECTED).astype(jnp.int32)
    return _attend_gathered(
        q,
        words,
        scales,
        counts,
        swa,
        starts,
        positions,
        w["sink"],
        inv_rope,
        swa_meta,
        ratio,
        sm_scale,
    )


def segment_call(
    y: jax.Array,
    residual: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    pre: jax.Array,
    positions: jax.Array,
    rope_table: jax.Array,
    inv_rope: jax.Array,
    starts: jax.Array,
    swa_meta: jax.Array,
    main_words: jax.Array,
    main_scales: jax.Array,
    main_counts: jax.Array | None,
    layers: Sequence[Mapping[str, jax.Array]],
    experts: Sequence[Sequence[jax.Array]],
    rank: jax.Array,
    *,
    layer_kinds: Sequence[int] | None = None,
    route_bias: jax.Array | None = None,
    swa_overlay: bool = True,
    sm_scale: float = 512**-0.5,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    sinkhorn: int = 20,
    norm_eps: float = 1e-6,
    qa_eps: float = 1e-6,
    cfg: Mapping | None = None,
    interpret=None,
    swa_records: jax.Array | None = None,
    logical_inter: int = 1152,
    topk: int = 6,
    routed_scale: float = 1.5,
    moe_tp: int = 2,
) -> SegmentOut:
    """kernels/l2_mk_segment.segment_call's contract, unfused. Stub-only
    keywords: ``swa_records`` [T] i32 (each row's SWA slot, needed for
    ``swa_overlay``), and the model constants the kernel hard-codes."""
    from sglang_tpu.dsv4.rope import rope
    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_writer import write_swa_rows
    from sglang_tpu.models.deepseek_v41.kernels.mhc.shifted_post_pre_rms import (
        _shifted_jax,
    )
    from sglang_tpu.models.deepseek_v41.qa_chain_op import _boundary_qa_rope

    if swa_overlay and swa_records is None:
        raise ValueError("the stub's swa_overlay needs swa_records")
    t = residual.shape[0]
    kinds = tuple(layer_kinds) if layer_kinds is not None else (2,) * len(layers)
    ep_rank = rank[0] // moe_tp

    def all_reduce(x):
        return twoshot_all_reduce(x, world_size=WORLD, rank=rank)

    kvs = []
    for index, w in enumerate(layers):
        tables = experts[index] if len(experts) == len(layers) else experts[0]
        residual, post, comb, _, pre, q_lora, kv = _boundary_qa_rope(
            y, residual, post, comb, w["attn_mix"], w["attn_scale"], w["attn_base"],
            pre, w["attn_norm"], w["qa_w"], w["qa_s"], w["q_norm"], w["kv_norm"],
            positions, rope_table, rms_eps, hc_eps, sinkhorn, norm_eps, Q_RANK, qa_eps,
        )  # fmt: skip
        post = post.reshape(t, MULT)
        kvs.append(kv)
        heads = w["wq_b"].shape[1] // HEAD_DIM
        q = _fp8_linear(q_lora, w["wq_b"], w["wq_b_s"]).reshape(t, heads, HEAD_DIM)
        q = rope(q, positions, rope_table)
        swa = w["swa"]
        if swa_overlay:
            swa = write_swa_rows(swa, swa_records, kv)
        o = _attention(
            q,
            w,
            ratio=kinds[index],
            main=(main_words, main_scales, main_counts),
            positions=positions,
            inv_rope=inv_rope,
            starts=starts,
            swa_meta=swa_meta,
            sm_scale=sm_scale,
            swa=swa,
        )
        o = _fp8_linear(o.reshape(t, heads * HEAD_DIM), w["wo_a"], w["wo_a_s"])
        attn = all_reduce(_fp8_linear(o, w["wo_b"], w["wo_b_s"]))
        residual, post, comb, x, pre = _shifted_jax(
            attn, residual, post, comb, w["ffn_mix"], w["ffn_scale"], w["ffn_base"],
            pre, w["ffn_norm"], rms_eps, hc_eps, sinkhorn, norm_eps,
        )  # fmt: skip
        post = post.reshape(t, MULT)
        weights, ids = _router(
            x,
            w["gate_w"],
            w["gate_bias"],
            route_bias,
            topk=topk,
            routed_scale=routed_scale,
        )
        routed = _routed(x, ids, weights, tables, ep_rank, logical_inter=logical_inter)
        shared = _shared(x, w["sh_w13"], w["sh_s13"], w["sh_w2"], w["sh_s2"])
        y = all_reduce(routed + shared)
    return SegmentOut(y, residual, post, comb, pre, jnp.stack(kvs))
