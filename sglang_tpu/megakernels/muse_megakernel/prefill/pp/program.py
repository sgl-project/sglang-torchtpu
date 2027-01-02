# SPDX-License-Identifier: Apache-2.0
"""The body of the PP-stage prefill program: one pipeline stage's layers on one device.

A pipeline-parallel prefill stage holds a contiguous block of layers whole (tp 1: every q / KV
head, whole experts) and runs a chunk through them with no cross-device step. This is
prefill/spep's layer with the sequence-parallel exchanges removed:

    stream -> pre-attention norm (e4m3 rows) -> qkvg dot -> per-head norms, rope
      -> batched RPA over the stage's KV pools (pp/rpa.py)
      -> per-head output norm, sigmoid gate -> o proj -> attention residual
      -> pre-FFN norm -> router (top-k) and pool dot -> pre-expert norm (e4m3 rows)
      -> (row, slot) pairs grouped by expert -> gmm_v2 w13 (fused silu) -> gmm_v2 w2
      -> post-expert norm and top-k weighted sum -> unpool dot -> FFN residual

v0: only the attention and the two expert matmuls are Pallas kernels; everything else is XLA
ops. Numerics follow prefill/spep (same norms, scales and e4m3 roundings) but are not
checked against the reference yet.

Operands: (meta, pos, kv_lens, cu_q, dist, pf, psw, x, rope, final_norm, smalls, wqkvg, wo,
wpool, wrouter, wunpool, *experts, *kv) -> (stream out, *kv).
  x          [T, H] bf16: the embedding (first stage) or the previous stage's stream
  smalls     [L, SMALL_ROWS, W] f32, W >= max(H, qkvg_dim): rows as common/consts.SMALL
  wqkvg      [L, H, qkvg_dim] e4m3   wo [L, qd, H] e4m3
  wpool      [L, H, He] e4m3         wunpool [L, He, H] e4m3      wrouter [L, H, E] bf16
  experts    per layer (w13, s13, w2, s2): int32 words [E, K / pack, N] of e2m1 (8 per word) or
             e4m3 (4) codes along K, bf16 scales [E, K / block, 1, N]; w13 columns
             [all gate | all up]
  kv         one fp8 SEQ_ALONG_LANE pool per layer
"""

import os

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import small_row
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _rms,
    _topk_iter,
    heads_rms_xla,
)
from sglang_tpu.megakernels.muse_megakernel.common.qkv import qkv_from_proj
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.rpa import (
    WINDOW_BLOCKS_TUNED,
    pp_attention,
)

_F32, _BF16, _FP8 = (
    jnp.dtype(t) for t in (jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn)
)
_FP8_MAX = 448.0
# Leading operands before the weights: meta, pos, kv_lens, cu_q, dist, pf, psw, x.
N_STEP_ARGS = 8
# rope, final_norm, smalls, wqkvg, wo, wpool, wrouter, wunpool
N_WEIGHTS = 8
# gmm_v2 (tile_m, tile_k, tile_n) of the expert matmuls: prefill/spep's v7x sweep
EXPERT_TILES = (256, 4096, 2048)
# fused "tiles": tile_m 192 (4 layers at context 0, ms per step by tile_m: 64 48.7,
# 128 44.4, 160 44.0, 192 43.9, 256 44.7; tile_n 4096 does not compile)
EXPERT_TILES_TUNED = (192, 4096, 2048)
# bench override: MUSE_PP_EXPERT_TILES=tile_m,tile_k,tile_n (read when the program is built)
_TILES_ENV = "MUSE_PP_EXPERT_TILES"
# build_forward's fused=: the segments that run their Pallas form instead of v0's XLA ops.
#   "qkvg"      pre-attention norm, e4m3 rows, qkvg dot, head RMS and RoPE (pp/qkvg.py); the
#               query goes to the attention kernel in its own operand layout
#   "postattn"  output gate, o proj, attention residual, pre-FFN norm, router (pp/postattn.py);
#               reads the attention kernel's raw output
#   "pool"      pool dot and pre-expert norm (pp/postattn.py)
#   "combine"   post-expert norm, top-k sum and e4m3 rows in one pass (pp/moe.py)
#   "tiles"     EXPERT_TILES_TUNED for the expert matmuls (same arithmetic)
#   "winblk"    window layers' attention blocks 128:512 (pp/rpa.py WINDOW_BLOCKS_TUNED; same
#               arithmetic up to the kernel's tile order)
#   "guardkv"   batched RPA's guard_new_kv: KV blocks read wholly from the cache skip the
#               new-KV fetch, stitch and write-back (bit-identical; an option of the
#               kernel, off by default)
#   "scale3d"   expert block scales handed to gmm_v2 as [E, blocks, N]: read without the
#               unit-dim tile (same values; gmm1 -4.2%, gmm2 -2.2%)
# Numerics controls, not kernels: "perturb" scales v0's qkvg projection by
# 1 + 2e-4 * sin(index); "debug_reorder" nudges v0's slot sum by a few f32 ulps.
FUSED_V1 = ("qkvg", "postattn", "pool", "combine", "tiles")
# v2 = v1 plus three numerics-preserving elements
FUSED_V2 = FUSED_V1 + ("scale3d", "winblk", "guardkv")
FUSED_SEGMENTS = FUSED_V2
# kept for callers of v1: every v1 segment
FUSED_ALL = FUSED_V1
_FUSED_CONTROLS = ("perturb", "debug_reorder")


def n_expert_refs(c: PFConfig) -> int:
    return 4 * c.n_layers


def _bf(x):
    return x.astype(_BF16).astype(_F32)


def _fp8_rows(x):
    """f32 rows -> (e4m3 rows, f32 [n, 1] scales): each row scaled to e4m3's range."""
    s = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1e-30) / _FP8_MAX
    return (x / s).astype(_FP8), s


def _dense(x8, xs, w, sm, name: str, n: int):
    """e4m3 rows (row scales xs) @ an e4m3 K-major slab, times its per-output-channel scales."""
    y = jnp.dot(x8, w, preferred_element_type=_F32)
    return y * xs * small_row(sm, name + "_s", n)


def _residual(c: PFConfig, stream, sm, name: str, delta):
    H = c.hidden
    return small_row(sm, name + "_alpha", H) * stream + small_row(
        sm, name + "_beta", H
    ) * _bf(_rms(delta, c.post_eps))


def _route(c: PFConfig, ffn, wrouter, sm):
    """(ids, weights) [rows, top_k]: sigmoid scores, top-k of the biased ones."""
    ep = wrouter.shape[1]
    sc = jax.nn.sigmoid(
        jnp.dot(ffn, wrouter, preferred_element_type=_F32) * c.router_mult
    )
    ids, _ = _topk_iter(sc + small_row(sm, "expert_bias", ep), c.top_k)
    ids = jnp.concatenate(ids, axis=1)
    w = jnp.take_along_axis(sc, ids, axis=1)
    return ids, w / (jnp.sum(w, axis=1, keepdims=True) + c.router_eps) * c.route_scale


def build_forward(
    c: PFConfig,
    *,
    first_stage: bool = False,
    last_stage: bool = False,
    fused: tuple = (),
):
    """The per-device body of one stage of c.n_layers layers (c.tp must be 1; c.global_layers
    and c.expert_kinds are indexed within the stage). fused: FUSED_SEGMENTS entries that run
    their Pallas form; empty is v0, FUSED_ALL is v1."""
    from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

    fused = tuple(fused)
    bad = [f for f in fused if f not in FUSED_SEGMENTS + _FUSED_CONTROLS]
    if bad:
        raise ValueError(f"prefill/pp fused {bad}: known {FUSED_SEGMENTS}")
    expert_tiles = EXPERT_TILES_TUNED if "tiles" in fused else EXPERT_TILES
    if os.environ.get(_TILES_ENV):
        expert_tiles = tuple(int(v) for v in os.environ[_TILES_ENV].split(","))
    fused_qkvg, fused_postattn = "qkvg" in fused, "postattn" in fused
    fused_pool, fused_combine = "pool" in fused, "combine" in fused
    if fused_qkvg:
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.qkvg import pp_qkvg
    if fused_postattn:
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.postattn import (
            pp_ogate_call,
            pp_oproj_call,
        )

        o_gate = pp_ogate_call(c)
        o_proj = pp_oproj_call(c, c.n_experts)
    if fused_pool:
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.postattn import pp_pool_call

        pool = pp_pool_call(c)
    if fused_combine:
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.moe import pp_post_combine

    if c.tp != 1:
        raise ValueError(f"the PP-stage prefill program runs one device per stage, tp {c.tp}")
    if len(c.expert_kinds) != c.n_layers:
        raise ValueError(f"expert_kinds {c.expert_kinds}: one per layer needed")
    L, T, hd, K, E = c.n_layers, c.rows, c.head_dim, c.top_k, c.n_experts
    H, He, qd, kvd = c.hidden, c.expert_hidden, c.q_dim, c.kv_dim
    P = T * K
    ne = n_expert_refs(c)

    def expert_ffn(kind: str, x, group_sizes, w13, s13, w2, s2):
        """silu(x @ gate) * (x @ up) @ w2 over rows grouped by expert -> bf16 [P, He]."""
        q_dtype = jnp.float4_e2m1fn if kind == "fp4" else jnp.float8_e4m3fn
        group_offset = jnp.ones((1,), jnp.int32)

        def gmm(lhs, rhs, scale, fuse_act=None):
            return gmm_v2(
                lhs=lhs,
                rhs=rhs,
                group_sizes=group_sizes,
                group_offset=group_offset,
                rhs_scale=(
                    scale.reshape(scale.shape[0], scale.shape[1], scale.shape[-1])
                    if "scale3d" in fused
                    else scale
                ),
                # every row belongs to an expert group
                zero_initialize=False,
                preferred_element_type=_BF16,
                rhs_quant_dtype=q_dtype,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=True,
                fuse_act=fuse_act,
                tile_info=TileSizes(*expert_tiles),
            )

        return gmm(gmm(x, w13, s13, fuse_act="silu"), w2, s2)

    def moe(l, xe8, xs, ids, tw, sm, experts):
        """(u8 [T, He] e4m3, u_s [T, 1]): the top-k weighted sum of the normed expert outputs
        of every row, each row scaled to e4m3's range."""
        flat = ids.reshape(P)
        order = jnp.argsort(flat, stable=True)
        counts = jax.nn.one_hot(flat, E, dtype=jnp.int32).sum(axis=0)
        # gmm_v2 runs lhs group g on rhs[g - 1]: group 0 is an empty padding group
        group_sizes = jnp.concatenate([jnp.zeros((1,), jnp.int32), counts])
        # the experts read the e4m3-rounded rows (as prefill/spep's dispatch)
        xe = (xe8.astype(_F32) * xs).astype(_BF16)
        y = expert_ffn(
            c.expert_kinds[l], xe[order // K], group_sizes, *experts[4 * l : 4 * l + 4]
        )
        inv = jnp.argsort(order)
        post = small_row(sm, "post_expert_w", He)[0]
        if fused_combine:
            # slot-major rows (slot k of token t at k * T + t): one gather, then one pass
            y = y[inv.reshape(T, K).T.reshape(P)]
            return pp_post_combine(y, post, tw, rows=T, topk=K, eps=c.post_eps)
        y = y[inv].reshape(T, K, He)
        ynorm = _rms(y.astype(_F32) * post, c.post_eps)
        u = jnp.sum(ynorm * tw[:, :, None], axis=1)
        if "debug_reorder" in fused:
            # a relative nudge of a few f32 ulps on alternate columns
            u = u * (1.0 + 4e-7 * (jnp.arange(He, dtype=_F32) % 2))
        return _fp8_rows(u)

    def forward(
        meta,
        pos,
        kv_lens,
        cu_q,
        dist,
        pf,
        psw,
        x,
        rope,
        final_norm,
        smalls,
        wqkvg,
        wo,
        wpool,
        wrouter,
        wunpool,
        *rest,
    ):
        del meta
        experts, kv = rest[:ne], list(rest[ne:])
        rope_rows = jnp.take(rope, pos, axis=0)
        # the native decoder streams the bf16-rounded normalized embedding
        stream = _bf(_rms(x, c.rms_eps)) if first_stage else x.astype(_F32)
        # the post-attention kernels block the smalls at H columns
        smalls_h = smalls[:, :, :H] if fused_postattn or fused_pool else None
        for l in range(L):
            sm = smalls[l]
            is_global = l in c.global_layers
            rr = rope_rows if c.use_rope(l) else None
            if fused_qkvg:
                q, kvs, gate = pp_qkvg(c, l, stream, sm, wqkvg, rr)
                attn_kw = {"num_q_heads": c.q_heads}
            else:
                a8, a_s = _fp8_rows(
                    _rms(stream, c.rms_eps) * small_row(sm, "pre_attn_w", H)
                )
                qkvg = _dense(a8, a_s, wqkvg[l], sm, "wqkvg", c.qkvg_dim)
                if "perturb" in fused:
                    idx = jnp.arange(T * c.qkvg_dim, dtype=_F32).reshape(T, c.qkvg_dim)
                    qkvg = qkvg * (1.0 + 2e-4 * jnp.sin(idx * 0.7))
                q, kvs, gate = qkv_from_proj(c, qkvg, rr, xla=True)
                q, attn_kw = q.reshape(T, c.q_heads, hd), {}
            if fused_postattn:
                attn_kw["raw_out"] = True
            if "winblk" in fused:
                attn_kw["win_blocks"] = WINDOW_BLOCKS_TUNED
            if "guardkv" in fused:
                attn_kw["extra_opts"] = ("guard_new_kv",)
            o, kv[l] = pp_attention(
                q,
                kvs[:, :kvd].astype(_FP8).reshape(T, c.kv_heads, hd),
                kvs[:, kvd:].astype(_FP8).reshape(T, c.kv_heads, hd),
                kv[l],
                kv_lens,
                pf if is_global else psw,
                cu_q,
                dist,
                sm_scale=c.attn_scale,
                sliding_window=None if is_global else c.window,
                **attn_kw,
            )
            if fused_postattn:
                g8, g_s = o_gate(o, gate)
                stream, ids, tw, f8, f_s = o_proj(
                    l, g8, g_s, stream, smalls_h, wo, wrouter
                )
                ids, tw = ids.T, tw.T
            else:
                attn = heads_rms_xla(o.reshape(T, qd), c.q_heads, hd, c.rms_eps)
                g8, g_s = _fp8_rows(jax.nn.sigmoid(gate.astype(_F32)) * attn)
                stream = _residual(
                    c, stream, sm, "attn", _dense(g8, g_s, wo[l], sm, "wo", H)
                )
                ffn = _rms(stream, c.rms_eps) * small_row(sm, "pre_ffn_w", H)
                ids, tw = _route(c, ffn.astype(_BF16), wrouter[l], sm)
                f8, f_s = _fp8_rows(ffn)
            if fused_pool:
                xe8, xs = pool(l, f8, f_s, smalls_h, wpool)
                xs = xs.reshape(T, 1)
            else:
                pooled = _dense(f8, f_s, wpool[l], sm, "wpool", He)
                xe8, xs = _fp8_rows(
                    _rms(pooled, c.rms_eps) * small_row(sm, "pre_expert_w", He)
                )
            u8, u_s = moe(l, xe8, xs, ids, tw, sm, experts)
            # bf16: the unpool output feeds the post-FFN norm
            f = _dense(u8, u_s, wunpool[l], sm, "wunpool", H).astype(_BF16)
            stream = _residual(
                c, stream, sm, "ffn", f.astype(_F32) * small_row(sm, "post_ffn_w", H)
            )
        if last_stage:
            out = _rms(stream.astype(_BF16), c.rms_eps) * final_norm[0]
        else:
            out = stream
        return (out.astype(_BF16), *kv)

    return forward
