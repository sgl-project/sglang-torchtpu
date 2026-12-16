# SPDX-License-Identifier: Apache-2.0
"""Fast layer-by-layer prefill for Kimi-K3 / K3.1 reusing the megakernel's own weights.

Instead of running the full 93-layer megakernel stack once per 8-32 token block
(which re-streams 70 GB of weights 32-128 times per 1024-token chunk), this
module streams each layer's weights ONCE per chunk (1024+ tokens) using the
exact weight tensors already resident in ``K3MegakernelRuntime.weights`` and
updates the exact KDA state pools and ``own_pools`` (``mla_cache_j``,
``mla_idx_j``) in place so megakernel decode/verify and paged Radix Cache work
seamlessly.
"""

# NOTE: do not add ``from __future__ import annotations`` here —
# ``cpu_export_jax_op`` inspects ``param.annotation is jax.Array`` at registration time.

import logging
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_SM_SCALE = 192.0**-0.5
_LOG2E = 1.4426950408889634
_SM_SCALE_LOG2E = _SM_SCALE * _LOG2E
_GATE_LOWER_BOUND = -5.0
_HEAD_DIM = 128
_IDX_HEADS = 32
_IDX_DIM = 128
_IDX_K = 2176
_IDX_W = 2304
_REPLICATED_DSA = 2432
_REPLICATED_PLAIN = 2176
_MLA_DSA_ATTEND_OP = None
_MLA_DSA_DCP_SCORE_OP = None
_MLA_DSA_DCP_ATTEND_OP = None
_MLA_DSA_DCP_TOPK_OP = None
_MLA_DSA_DCP_TOKENSPLIT_OP = None
_MLA_DSA_DCP_TOKENSPLIT_BATCHED_OP = None


def _get_mla_dsa_attend_op():
    """Lazily register the JAX op for MLA + DSA top-2048 prefill attention."""
    global _MLA_DSA_ATTEND_OP
    if _MLA_DSA_ATTEND_OP is not None:
        return _MLA_DSA_ATTEND_OP

    import jax
    import jax.numpy as jnp
    from jax import lax

    from sglang_tpu.dsv4.sparsecore_topk import sparsecore_topk
    from sglang_tpu.megakernels.k3_megakernel.kernel.stages.dsa import (
        HEAD_DIM,
        HEADS,
        TOPK,
        _pow2,
        _ue8m0_exp,
        _ue8m0_quantize,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    head_gate_scale = float(
        jnp.asarray(HEADS**-0.5, jnp.bfloat16).astype(jnp.float32)
    )
    weight_scale = float(HEAD_DIM**-0.5)

    def _mla_dsa_attend(
        ql: jax.Array,  # [T, h, 512] bf16
        qp: jax.Array,  # [T, h, 64] bf16
        idx_q: jax.Array,  # [T, 32, 128] bf16
        idx_w: jax.Array,  # [T, 32] f32
        mla_cache: jax.Array,  # [pages, 64, 2, 640] bf16
        mla_idx: jax.Array,  # [pages, 33, 4, 128] u8
        pages: jax.Array,  # [padded_pages] int32
        prefix: jax.Array,  # [1] int32
        n_valid: jax.Array,  # [1] int32
    ) -> jax.Array:
        T, h, _ = ql.shape
        pref = prefix[0]
        kv_len = pref + n_valid[0]
        n_blocks = (kv_len + 2047) // 2048
        q_pos = pref + jnp.arange(T, dtype=jnp.int32)[:, None]  # [T, 1]
        ql_f = ql.astype(jnp.bfloat16)
        qp_f = qp.astype(jnp.bfloat16)

        def _gather_mla(b):
            p_idx = lax.dynamic_slice(pages, (b * 16,), (16,))
            tok = mla_cache[p_idx].reshape(2048, 640)
            return tok[:, :512], tok[:, 512:576]

        def _dense_short(_):
            kc, kp = _gather_mla(jnp.int32(0))
            s = (
                jnp.einsum("thd,kd->thk", ql_f, kc, preferred_element_type=jnp.float32)
                + jnp.einsum(
                    "thd,kd->thk", qp_f, kp, preferred_element_type=jnp.float32
                )
            ) * _SM_SCALE
            col = jnp.arange(2048, dtype=jnp.int32)[None, None, :]
            s = jnp.where(col <= q_pos[:, None, :], s, -1e30)
            m = jnp.max(s, axis=-1, keepdims=True)
            p = jnp.exp(s - m)
            p = p / jnp.sum(p, axis=-1, keepdims=True)
            out = jnp.einsum(
                "thk,kd->thd",
                p.astype(jnp.bfloat16),
                kc,
                preferred_element_type=jnp.float32,
            )
            return out.astype(jnp.bfloat16)

        def _sparse_long(_):
            # Quantize index queries [T, 32, 128] -> fp8 e4m3 + per-(token, head) scale
            q_f = idx_q.astype(jnp.bfloat16).astype(jnp.float32)
            q_flat = q_f.reshape(T * HEADS, HEAD_DIM)
            q8_flat, _ = _ue8m0_quantize(q_flat)
            q8 = q8_flat.reshape(T, HEADS, HEAD_DIM)
            abs_max = jnp.max(jnp.abs(q_f), axis=-1)  # [T, 32]
            gate = (
                idx_w.astype(jnp.bfloat16).astype(jnp.float32) * head_gate_scale
            ).astype(jnp.bfloat16).astype(jnp.float32)
            w_eff = gate * _pow2(_ue8m0_exp(abs_max)) * weight_scale  # [T, 32]

            # Pass 1: score all blocks and maintain running top-2048 positions per query.
            def _score_block(b):
                p_idx = lax.dynamic_slice(pages, (b * 16,), (16,))
                blk = mla_idx[p_idx]  # [16, 33, 4, 128] u8
                k8 = lax.bitcast_convert_type(
                    blk[:, :32, :, :].reshape(2048, 128), jnp.float8_e4m3fn
                )
                k_exp = blk[:, 32, 0, :].reshape(2048).astype(jnp.int32)
                k_scale = lax.bitcast_convert_type(k_exp << 23, jnp.float32)

                # Accumulate over 32 index heads in 4 chunks of 8 heads to keep memory small.
                def _head_chunk(c, acc):
                    qh = lax.dynamic_slice(q8, (0, c * 8, 0), (T, 8, HEAD_DIM))
                    wh = lax.dynamic_slice(w_eff, (0, c * 8), (T, 8))
                    d = lax.dot_general(
                        qh,
                        k8,
                        (((2,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )  # [T, 8, 2048]
                    return acc + jnp.sum(jax.nn.relu(d) * wh[:, :, None], axis=1)

                sc = lax.fori_loop(
                    0, 4, _head_chunk, jnp.zeros((T, 2048), jnp.float32)
                )
                sc = sc * k_scale[None, :]
                col = b * 2048 + jnp.arange(2048, dtype=jnp.int32)
                sc = jnp.where(col[None, :] <= q_pos, sc, -jnp.inf)
                return sc, col

            init_s, _ = _score_block(jnp.int32(0))

            def _pass1_body(b, top_s):
                sc, _ = _score_block(b)
                cand_s = jnp.concatenate([top_s, sc], axis=1)
                _, new_s_bits = sparsecore_topk(cand_s, TOPK, return_scores=True)
                return lax.bitcast_convert_type(new_s_bits, jnp.float32)

            top_s = lax.fori_loop(1, n_blocks, _pass1_body, init_s)
            tau = jnp.min(top_s, axis=1, keepdims=True)  # [T, 1] f32

            # Pass 2: block-masked Flash MLA using sc >= tau (vectorized, zero scatter-max).
            def _pass2_body(b, carry):
                m, l, acc = carry
                sc, col = _score_block(b)
                valid = (sc >= tau) & (col[None, :] <= q_pos)

                kc, kp = _gather_mla(b)
                s = (
                    jnp.einsum(
                        "thd,kd->thk", ql_f, kc, preferred_element_type=jnp.float32
                    )
                    + jnp.einsum(
                        "thd,kd->thk", qp_f, kp, preferred_element_type=jnp.float32
                    )
                ) * _SM_SCALE
                s = jnp.where(valid[:, None, :], s, -1e30)
                m_new = jnp.maximum(m, jnp.max(s, axis=-1, keepdims=True))
                p = jnp.exp(s - m_new)
                alpha = jnp.exp(m - m_new)
                l_new = alpha * l + jnp.sum(p, axis=-1, keepdims=True)
                pv = jnp.einsum(
                    "thk,kd->thd",
                    p.astype(jnp.bfloat16),
                    kc,
                    preferred_element_type=jnp.float32,
                )
                acc_new = alpha * acc + pv
                return m_new, l_new, acc_new

            m0 = jnp.full((T, h, 1), -1e30, jnp.float32)
            l0 = jnp.zeros((T, h, 1), jnp.float32)
            acc0 = jnp.zeros((T, h, 512), jnp.float32)
            _, l_fin, acc_fin = lax.fori_loop(0, n_blocks, _pass2_body, (m0, l0, acc0))
            return (acc_fin / jnp.maximum(l_fin, 1e-30)).astype(jnp.bfloat16)

        return lax.cond(kv_len <= TOPK, _dense_short, _sparse_long, None)

    _MLA_DSA_ATTEND_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_prefill_attend", _mla_dsa_attend
    )
    return _MLA_DSA_ATTEND_OP


def _get_mla_dsa_dcp_ops():
    """Lazily register the JAX ops for DCP MLA + DSA prefill."""
    global _MLA_DSA_DCP_SCORE_OP, _MLA_DSA_DCP_ATTEND_OP, _MLA_DSA_DCP_TOPK_OP, _MLA_DSA_DCP_TOKENSPLIT_OP, _MLA_DSA_DCP_TOKENSPLIT_BATCHED_OP
    if _MLA_DSA_DCP_SCORE_OP is not None:
        return (
            _MLA_DSA_DCP_SCORE_OP,
            _MLA_DSA_DCP_ATTEND_OP,
            _MLA_DSA_DCP_TOPK_OP,
            _MLA_DSA_DCP_TOKENSPLIT_OP,
            _MLA_DSA_DCP_TOKENSPLIT_BATCHED_OP,
        )

    import jax
    import jax.numpy as jnp
    from jax import lax

    from sglang_tpu.dsv4.sparsecore_topk import sparsecore_topk
    from sglang_tpu.megakernels.k3_megakernel.kernel.stages.dsa import (
        HEAD_DIM,
        HEADS,
        TOPK,
        _pow2,
        _ue8m0_exp,
        _ue8m0_quantize,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    head_gate_scale = float(
        jnp.asarray(HEADS**-0.5, jnp.bfloat16).astype(jnp.float32)
    )
    weight_scale = float(HEAD_DIM**-0.5)

    def _prep_q(idx_q, idx_w):
        T = idx_q.shape[0]
        q_f = idx_q.astype(jnp.bfloat16).astype(jnp.float32)
        q8_flat, _ = _ue8m0_quantize(q_f.reshape(T * HEADS, HEAD_DIM))
        q8 = q8_flat.reshape(T, HEADS, HEAD_DIM)
        abs_max = jnp.max(jnp.abs(q_f), axis=-1)
        gate = (
            idx_w.astype(jnp.bfloat16).astype(jnp.float32) * head_gate_scale
        ).astype(jnp.bfloat16).astype(jnp.float32)
        w_eff = gate * _pow2(_ue8m0_exp(abs_max)) * weight_scale
        return q8, w_eff

    def _dcp_col(dcp_log, b):
        lp = lax.dynamic_slice(dcp_log, (b * 16,), (16,))  # [16]
        base = jnp.where(lp >= 0, lp * 128, jnp.int32(1 << 30))
        return (base[:, None] + jnp.arange(128, dtype=jnp.int32)[None, :]).reshape(2048)

    def _score_local_block(b, q8, w_eff, mla_idx, dcp_phys, dcp_log, q_pos):
        T = q8.shape[0]
        p_idx = lax.dynamic_slice(dcp_phys, (b * 16,), (16,))
        blk = mla_idx[p_idx]  # [16, 33, 4, 128] u8
        k8 = lax.bitcast_convert_type(
            blk[:, :32, :, :].reshape(2048, 128), jnp.float8_e4m3fn
        )
        k_exp = blk[:, 32, 0, :].reshape(2048).astype(jnp.int32)
        k_scale = lax.bitcast_convert_type(k_exp << 23, jnp.float32)

        def _head_chunk(c, acc):
            qh = lax.dynamic_slice(q8, (0, c * 8, 0), (T, 8, HEAD_DIM))
            wh = lax.dynamic_slice(w_eff, (0, c * 8), (T, 8))
            d = lax.dot_general(
                qh,
                k8,
                (((2,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            return acc + jnp.sum(jax.nn.relu(d) * wh[:, :, None], axis=1)

        sc = lax.fori_loop(0, 4, _head_chunk, jnp.zeros((T, 2048), jnp.float32))
        sc = sc * k_scale[None, :]
        col = _dcp_col(dcp_log, b)
        sc = jnp.where(col[None, :] <= q_pos, sc, -jnp.inf)
        return sc, col

    def _mla_dsa_dcp_score(
        idx_q: jax.Array,  # [T, 32, 128] bf16
        idx_w: jax.Array,  # [T, 32] f32
        mla_idx: jax.Array,  # [local_pages, 33, 4, 128] u8
        dcp_phys: jax.Array,  # [p_loc] int32
        dcp_log: jax.Array,  # [p_loc] int32
        n_local_1: jax.Array,  # [1] int32
        prefix_1: jax.Array,  # [1] int32
        n_valid_1: jax.Array,  # [1] int32
    ) -> jax.Array:
        """Score all local blocks once and pack [top_s, block_0, ..., block_{B-1}] in bf16."""
        T = idx_q.shape[0]
        max_blocks = dcp_phys.shape[0] // 16
        pref = prefix_1[0]
        kv_len = pref + n_valid_1[0]
        n_blocks = (n_local_1[0] + 15) // 16
        q_pos = pref + jnp.arange(T, dtype=jnp.int32)[:, None]

        def _skip(_):
            return jnp.full((max_blocks + 1, T, TOPK), -jnp.inf, jnp.bfloat16)

        def _run(_):
            q8, w_eff = _prep_q(idx_q, idx_w)
            pack0 = jnp.full((max_blocks + 1, T, TOPK), -jnp.inf, jnp.bfloat16)
            init_s, _ = _score_local_block(
                jnp.int32(0), q8, w_eff, mla_idx, dcp_phys, dcp_log, q_pos
            )
            init_bf16 = init_s.astype(jnp.bfloat16)
            pack0 = lax.dynamic_update_slice(pack0, init_bf16[None, :, :], (1, 0, 0))
            top0 = init_bf16.astype(jnp.float32)

            def _body(b, carry):
                top_s, pack = carry
                sc, _ = _score_local_block(
                    b, q8, w_eff, mla_idx, dcp_phys, dcp_log, q_pos
                )
                sc_bf16 = sc.astype(jnp.bfloat16)
                pack = lax.dynamic_update_slice(pack, sc_bf16[None, :, :], (b + 1, 0, 0))
                cand_s = jnp.concatenate([top_s, sc_bf16.astype(jnp.float32)], axis=1)
                _, new_s_bits = sparsecore_topk(cand_s, TOPK, return_scores=True)
                return lax.bitcast_convert_type(new_s_bits, jnp.float32), pack

            top_fin, pack_fin = lax.fori_loop(1, n_blocks, _body, (top0, pack0))
            return lax.dynamic_update_slice(
                pack_fin, top_fin.astype(jnp.bfloat16)[None, :, :], (0, 0, 0)
            )

        return lax.cond((kv_len > TOPK) & (n_blocks > 0), _run, _skip, None)

    def _mla_dsa_dcp_attend(
        ql: jax.Array,  # [T, h, 512] bf16
        qp: jax.Array,  # [T, h, 64] bf16
        all_top_s: jax.Array,  # [T, lanes * TOPK] bf16
        all_sc: jax.Array,  # [max_blocks, T, TOPK] bf16
        mla_cache: jax.Array,  # [local_pages, 64, 2, 640] bf16
        dcp_phys: jax.Array,  # [p_loc] int32
        dcp_log: jax.Array,  # [p_loc] int32
        n_local_1: jax.Array,  # [1] int32
        prefix_1: jax.Array,  # [1] int32
        n_valid_1: jax.Array,  # [1] int32
    ) -> jax.Array:
        T, h, _ = ql.shape
        pref = prefix_1[0]
        kv_len = pref + n_valid_1[0]
        n_blocks = (n_local_1[0] + 15) // 16
        ql_f = ql.astype(jnp.bfloat16)
        qp_f = qp.astype(jnp.bfloat16)
        # Outer loop over KV blocks b (gathers mla_cache & mla_idx ONCE per block),
        # inner loop over query chunks T_q=256 (keeps [T_q, 24, 2048] f32 = 50 MB
        # instead of 805 MB while avoiding 32x redundant KV gathers).
        T_q = (
            128
            if (h > 32 and T >= 128 and T % 128 == 0)
            else (256 if (T >= 256 and T % 256 == 0) else T)
        )
        n_q_chunks = T // T_q
        q_pos = pref + jnp.arange(T, dtype=jnp.int32)[:, None]

        def _gather_mla(b):
            p_idx = lax.dynamic_slice(dcp_phys, (b * 16,), (16,))
            return mla_cache[p_idx].reshape(2048, 640)[:, :576]

        q_all_f = jnp.concatenate([ql_f, qp_f], axis=-1)  # [T, h, 576] bf16

        def _step_block_chunked(b, carry, valid_all):
            k_full = _gather_mla(b)  # [2048, 576] bf16
            kc = k_full[:, :512]

            def _q_body(qc, st):
                m_all, l_all, acc_all = st
                q0 = qc * T_q
                q_c = lax.dynamic_slice(q_all_f, (q0, 0, 0), (T_q, h, 576))
                valid_c = lax.dynamic_slice(valid_all, (q0, 0), (T_q, 2048))
                m = lax.dynamic_slice(m_all, (q0, 0, 0), (T_q, h, 1))
                l = lax.dynamic_slice(l_all, (q0, 0, 0), (T_q, h, 1))
                acc = lax.dynamic_slice(acc_all, (q0, 0, 0), (T_q, h, 512))

                s = (
                    jnp.einsum(
                        "thd,kd->thk", q_c, k_full, preferred_element_type=jnp.float32
                    )
                    * _SM_SCALE_LOG2E
                )
                s = jnp.where(valid_c[:, None, :], s, -1e30)
                m_new = jnp.maximum(m, jnp.max(s, axis=-1, keepdims=True))
                p = jnp.where(valid_c[:, None, :], jnp.exp2(s - m_new), 0.0)
                alpha = jnp.exp2(m - m_new)
                l_new = alpha * l + jnp.sum(p, axis=-1, keepdims=True)
                pv = jnp.einsum(
                    "thk,kd->thd",
                    p.astype(jnp.bfloat16),
                    kc,
                    preferred_element_type=jnp.float32,
                )
                acc_new = alpha * acc + pv
                return (
                    lax.dynamic_update_slice(m_all, m_new, (q0, 0, 0)),
                    lax.dynamic_update_slice(l_all, l_new, (q0, 0, 0)),
                    lax.dynamic_update_slice(acc_all, acc_new, (q0, 0, 0)),
                )

            return lax.fori_loop(0, n_q_chunks, _q_body, carry)

        m0 = jnp.full((T, h, 1), -1e30, jnp.float32)
        l0 = jnp.zeros((T, h, 1), jnp.float32)
        acc0 = jnp.zeros((T, h, 512), jnp.float32)

        def _dense(_):
            def _b_body(b, carry):
                col = _dcp_col(dcp_log, b)
                valid = col[None, :] <= q_pos
                return _step_block_chunked(b, carry, valid)

            return lax.fori_loop(0, n_blocks, _b_body, (m0, l0, acc0))

        def _sparse(_):
            _, glob_s_bits = sparsecore_topk(
                all_top_s.astype(jnp.float32), TOPK, return_scores=True
            )
            glob_s = lax.bitcast_convert_type(glob_s_bits, jnp.float32)
            tau = jnp.min(glob_s, axis=1, keepdims=True)

            def _b_body(b, carry):
                sc = all_sc[b].astype(jnp.float32)
                col = _dcp_col(dcp_log, b)
                valid = (sc >= tau) & (col[None, :] <= q_pos)
                return _step_block_chunked(b, carry, valid)

            return lax.fori_loop(0, n_blocks, _b_body, (m0, l0, acc0))

        m_fin, l_fin, acc_fin = lax.cond(kv_len <= TOPK, _dense, _sparse, None)
        # Convert log2-base m_fin back to natural-log base so host-side exp(ms - m_max) merge is exact.
        return jnp.concatenate([acc_fin, m_fin * (1.0 / _LOG2E), l_fin], axis=-1)

    def _mla_dsa_dcp_topk(cand_s: jax.Array) -> jax.Array:
        """Reduce [T, P * TOPK] bf16 scores -> [T, TOPK] bf16 top scores via sparsecore_topk."""
        _, top_bits = sparsecore_topk(
            cand_s.astype(jnp.float32), TOPK, return_scores=True
        )
        return lax.bitcast_convert_type(top_bits, jnp.float32).astype(jnp.bfloat16)

    def _mla_dsa_dcp_tokensplit_local(
        q_local: jax.Array,  # [T, h_heads, 576] bf16
        idx_q_win: jax.Array,  # [T_s, 32, 128] bf16
        idx_w_win: jax.Array,  # [T_s, 32] f32
        all_kv: jax.Array,  # [W * P_G, 160, 4, 128] float8_e4m3fn (128 nope + 32 padded rope)
        all_idx: jax.Array,  # [W, P_G, 33, 4, 128] u8
        all_log: jax.Array,  # [W, P_G] int32
        all_n_local: jax.Array,  # [W] int32
        prefix_1: jax.Array,  # [1] int32
        n_valid_1: jax.Array,  # [1] int32
        q_start_1: jax.Array,  # [1] int32
    ) -> jax.Array:
        """Token-split gathered sparse MLA + DSA prefill with fused jax.lax.all_to_all."""
        T, h_heads, _ = q_local.shape
        W_DCP, P_G = all_log.shape
        T_s = idx_q_win.shape[0]
        W_TP = T // T_s
        H_all = W_TP * h_heads
        pref = prefix_1[0]
        kv_len = pref + n_valid_1[0]
        q_pos = pref + q_start_1[0] + jnp.arange(T_s, dtype=jnp.int32)[:, None]
        max_n_loc = jnp.minimum(jnp.max(all_n_local), P_G)
        tok_off = jnp.arange(128, dtype=jnp.int32)[None, :]

        q4 = q_local.reshape(W_TP, T_s, h_heads, 576)
        qs = jnp.maximum(
            jnp.max(jnp.abs(q4), axis=-1, keepdims=True).astype(jnp.float32) / 448.0,
            1e-12,
        )
        q8 = (q4.astype(jnp.float32) / qs).astype(jnp.float8_e4m3fn)
        q8_a2a = lax.all_to_all(q8, "model", split_axis=0, concat_axis=0)
        qs_a2a = lax.all_to_all(
            qs.astype(jnp.bfloat16), "model", split_axis=0, concat_axis=0
        )
        q_a2a = q8_a2a.astype(jnp.bfloat16) * qs_a2a
        q_win = q_a2a.transpose(1, 0, 2, 3).reshape(T_s, H_all, 576)

        def _dense_short(_):
            all_kv_4d = all_kv.reshape(W_DCP, P_G, 160, 512)
            m0 = jnp.full((T_s, H_all, 1), -1e30, jnp.float32)
            l0 = jnp.zeros((T_s, H_all, 1), jnp.float32)
            acc0 = jnp.zeros((T_s, H_all, 512), jnp.float32)

            def _p_body(p_i, carry):
                m, l, acc = carry
                k_nope = all_kv_4d[:, p_i, :128, :].reshape(W_DCP * 128, 512).astype(
                    jnp.bfloat16
                )
                k_rope = all_kv_4d[:, p_i, 128:, :].reshape(W_DCP * 128, 128)[:, :64].astype(
                    jnp.bfloat16
                )
                k_blk = jnp.concatenate([k_nope, k_rope], axis=-1)
                lp = all_log[:, p_i]  # [W_DCP]
                base = jnp.where(lp >= 0, lp * 128, jnp.int32(1 << 30))
                col = (base[:, None] + tok_off).reshape(W_DCP * 128)
                valid = col[None, :] <= q_pos  # [T_s, W_DCP * 128]
                s = (
                    jnp.einsum(
                        "qhd,kd->qhk", q_win, k_blk, preferred_element_type=jnp.float32
                    )
                    * _SM_SCALE_LOG2E
                )
                s = jnp.where(valid[:, None, :], s, -1e30)
                m_new = jnp.maximum(m, jnp.max(s, axis=-1, keepdims=True))
                p = jnp.where(valid[:, None, :], jnp.exp2(s - m_new), 0.0)
                alpha = jnp.exp2(m - m_new)
                l_new = alpha * l + jnp.sum(p, axis=-1, keepdims=True)
                pv = jnp.einsum(
                    "qhk,kd->qhd",
                    p.astype(jnp.bfloat16),
                    k_blk[:, :512],
                    preferred_element_type=jnp.float32,
                )
                return m_new, l_new, alpha * acc + pv

            _, l_fin, acc_fin = lax.fori_loop(0, max_n_loc, _p_body, (m0, l0, acc0))
            return (acc_fin / jnp.maximum(l_fin, 1e-30)).astype(jnp.bfloat16)

        def _sparse_long(_):
            q8, w_eff = _prep_q(idx_q_win, idx_w_win)
            # Score 128 pages (= 16,384 tokens) per chunk across all W_DCP lanes,
            # cutting sparsecore_topk calls by 8x compared to 2048-token chunks.
            CHUNK_P = 4 * (W_TP // W_DCP)
            CHUNK_TOK = W_DCP * CHUNK_P * 128  # 16384 for both W_DCP=32 and W_DCP=8
            n_chunks = (max_n_loc + CHUNK_P - 1) // CHUNK_P
            r_iota = jnp.arange(W_DCP, dtype=jnp.int32)[:, None]
            p4_iota = jnp.arange(CHUNK_P, dtype=jnp.int32)[None, :]

            def _score_chunk(c):
                p0 = c * CHUNK_P
                blk = lax.dynamic_slice(
                    all_idx, (0, p0, 0, 0, 0), (W_DCP, CHUNK_P, 33, 4, 128)
                )  # [W_DCP, CHUNK_P, 33, 4, 128] u8
                k8 = lax.bitcast_convert_type(
                    blk[:, :, :32, :, :].reshape(CHUNK_TOK, 128), jnp.float8_e4m3fn
                )
                k_exp = blk[:, :, 32, 0, :].reshape(CHUNK_TOK).astype(jnp.int32)
                k_scale = lax.bitcast_convert_type(k_exp << 23, jnp.float32)

                def _hc(hi, acc):
                    qh = lax.dynamic_slice(q8, (0, hi * 8, 0), (T_s, 8, HEAD_DIM))
                    wh = lax.dynamic_slice(w_eff, (0, hi * 8), (T_s, 8))
                    d = lax.dot_general(
                        qh,
                        k8,
                        (((2,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    return acc + jnp.sum(jax.nn.relu(d) * wh[:, :, None], axis=1)

                sc = lax.fori_loop(0, 4, _hc, jnp.zeros((T_s, CHUNK_TOK), jnp.float32))
                sc = sc * k_scale[None, :]
                lp = lax.dynamic_slice(all_log, (0, p0), (W_DCP, CHUNK_P)).reshape(
                    W_DCP * CHUNK_P
                )
                base = jnp.where(lp >= 0, lp * 128, jnp.int32(1 << 30))
                col = (base[:, None] + tok_off).reshape(CHUNK_TOK)
                sc = jnp.where(col[None, :] <= q_pos, sc, -jnp.inf)
                slot_pages = (r_iota * P_G + (p0 + p4_iota)).reshape(W_DCP * CHUNK_P)
                slot_ids = (slot_pages[:, None] * 128 + tok_off).reshape(CHUNK_TOK)
                return sc, jnp.broadcast_to(slot_ids[None, :], (T_s, CHUNK_TOK))

            top_s0 = jnp.full((T_s, TOPK), -jnp.inf, jnp.float32)
            top_id0 = jnp.zeros((T_s, TOPK), jnp.int32)

            def _idx_body(c, carry):
                top_s, top_id = carry
                sc, ids = _score_chunk(c)
                cand_s = jnp.concatenate([top_s, sc], axis=1)
                cand_id = jnp.concatenate([top_id, ids], axis=1)
                sel_pos, new_s_bits = sparsecore_topk(cand_s, TOPK, return_scores=True)
                new_s = lax.bitcast_convert_type(new_s_bits, jnp.float32)
                new_id = jnp.take_along_axis(cand_id, sel_pos, axis=1)
                return new_s, new_id

            top_s, top_id = lax.fori_loop(0, n_chunks, _idx_body, (top_s0, top_id0))

            # Sparse-gathered attention via native Pallas MLA-tensorcore (sparse_ragged_paged_attention).
            from sglang_tpu.attention.pallas.mla_sparse.kernel import (
                TENSORCORE_CACHE_LAYOUT,
                sparse_ragged_paged_attention,
            )

            kv_u8_4d = lax.bitcast_convert_type(all_kv, jnp.uint8)
            nope_cache = kv_u8_4d[:, :128, :, :]
            rope_cache = kv_u8_4d[:, 128:, :, :]
            topk_valid = jnp.where(jnp.isfinite(top_s), top_id, jnp.int32(-1))
            cu_q_lens = jnp.array([0, T_s], dtype=jnp.int32)
            distribution = jnp.array([0, 0, 1], dtype=jnp.int32)
            out = sparse_ragged_paged_attention(
                q_win,
                nope_cache,
                rope_cache,
                topk_valid,
                None,
                cu_q_lens,
                distribution,
                sm_scale=_SM_SCALE,
                k_scale=1.0,
                cache_layout=TENSORCORE_CACHE_LAYOUT,
                gather_and_attention_chunk_size=min(64, max(16, T_s)),
            )
            return out[..., :512].astype(jnp.bfloat16)

        o_win = lax.cond(kv_len <= TOPK, _dense_short, _sparse_long, None)
        o_send = o_win.reshape(T_s, W_TP, h_heads, 512).transpose(1, 0, 2, 3)
        os_ = jnp.maximum(
            jnp.max(jnp.abs(o_send), axis=-1, keepdims=True).astype(jnp.float32) / 448.0,
            1e-12,
        )
        o8 = (o_send.astype(jnp.float32) / os_).astype(jnp.float8_e4m3fn)
        o8_r = lax.all_to_all(o8, "model", split_axis=0, concat_axis=0)
        os_r = lax.all_to_all(
            os_.astype(jnp.bfloat16), "model", split_axis=0, concat_axis=0
        )
        return (o8_r.astype(jnp.bfloat16) * os_r).reshape(T, h_heads, 512)

    from jax.sharding import PartitionSpec as P
    from sglang_tpu.kernels.sp_collectives import _mesh_and_tables

    ts_mesh, _ = _mesh_and_tables(32)
    ts_in_specs = (
        P("model"),
        P("model"),
        P("model"),
        P(),
        P(),
        P(),
        P(),
        P(),
        P(),
        P("model"),
    )
    ts_out_specs = (P("model"),)
    ts_sharded = jax.shard_map(
        _mla_dsa_dcp_tokensplit_local,
        mesh=ts_mesh,
        in_specs=ts_in_specs,
        out_specs=P("model"),
        check_vma=False,
    )

    def _mla_dsa_dcp_tokensplit(
        q_local: jax.Array,
        idx_q_win: jax.Array,
        idx_w_win: jax.Array,
        all_kv: jax.Array,
        all_idx: jax.Array,
        all_log: jax.Array,
        all_n_local: jax.Array,
        prefix_1: jax.Array,
        n_valid_1: jax.Array,
        q_start_1: jax.Array,
    ) -> jax.Array:
        return ts_sharded(
            q_local,
            idx_q_win,
            idx_w_win,
            all_kv,
            all_idx,
            all_log,
            all_n_local,
            prefix_1,
            n_valid_1,
            q_start_1,
        )

    def _mla_dsa_dcp_tokensplit_batched_local(
        q_local: jax.Array,  # [T, h_heads, 576] bf16
        idx_q_win: jax.Array,  # [T_s, 32, 128] bf16
        idx_w_win: jax.Array,  # [T_s, 32] f32
        mla_cache: jax.Array,  # [pages, 64, 2, 640] bf16
        mla_idx: jax.Array,  # [pages, 33, 4, 128] u8
        dcp_phys_2d: jax.Array,  # [B_p, P_G] int32
        dcp_log_2d: jax.Array,  # [B_p, P_G] int32
        n_local_1d: jax.Array,  # [B_p] int32
        prefixes: jax.Array,  # [B_p] int32
        cu_q_lens: jax.Array,  # [B_p + 1] int32
        q_start_1: jax.Array,  # [1] int32
    ) -> jax.Array:
        """Multi-request token-split sparse MLA + DSA prefill (in-host 8-way DCP).
        Shares ONE FP8 q all_to_all and ONE FP8 o all_to_all across all B_p requests,
        and skips padded requests (qlen == 0) via lax.cond with zero collective overhead."""
        T, h_heads, _ = q_local.shape
        B_p, P_G = dcp_phys_2d.shape
        T_s = idx_q_win.shape[0]
        W_TP = T // T_s
        W_DCP = 8
        H_all = W_TP * h_heads
        host_groups = [[h * W_DCP + l for l in range(W_DCP)] for h in range(W_TP // W_DCP)]
        tok_off = jnp.arange(128, dtype=jnp.int32)[None, :]
        g_idx = q_start_1[0] + jnp.arange(T_s, dtype=jnp.int32)

        q4 = q_local.reshape(W_TP, T_s, h_heads, 576)
        qs = jnp.maximum(
            jnp.max(jnp.abs(q4), axis=-1, keepdims=True).astype(jnp.float32) / 448.0,
            1e-12,
        )
        q8_q = (q4.astype(jnp.float32) / qs).astype(jnp.float8_e4m3fn)
        q8_a2a = lax.all_to_all(q8_q, "model", split_axis=0, concat_axis=0)
        qs_a2a = lax.all_to_all(
            qs.astype(jnp.bfloat16), "model", split_axis=0, concat_axis=0
        )
        q_a2a = q8_a2a.astype(jnp.bfloat16) * qs_a2a
        q_win = q_a2a.transpose(1, 0, 2, 3).reshape(T_s, H_all, 576)
        q8_idx, w_eff_idx = _prep_q(idx_q_win, idx_w_win)

        o_win = jnp.zeros((T_s, H_all, 512), jnp.bfloat16)

        for r in range(B_p):
            qs_r = cu_q_lens[r]
            qe_r = cu_q_lens[r + 1]
            qlen_r = qe_r - qs_r

            def _do_req(_, r=r, qs_r=qs_r, qe_r=qe_r, qlen_r=qlen_r):
                loc_phys = dcp_phys_2d[r]
                loc_log = dcp_log_2d[r]
                loc_kv_bf16 = mla_cache[loc_phys, :, :, :576].reshape(P_G, 128, 576)
                loc_rope_bf16 = jnp.pad(
                    loc_kv_bf16[:, :, 512:576], ((0, 0), (0, 0), (0, 64))
                ).reshape(P_G, 32, 512)
                loc_kv_pack = (
                    jnp.clip(
                        jnp.concatenate([loc_kv_bf16[:, :, :512], loc_rope_bf16], axis=1),
                        -448.0,
                        448.0,
                    )
                    .astype(jnp.float8_e4m3fn)
                    .reshape(P_G, 160, 4, 128)
                )
                loc_idx = mla_idx[loc_phys]
                all_kv = lax.all_gather(
                    loc_kv_pack, "model", axis_index_groups=host_groups, axis=0
                ).reshape(W_DCP * P_G, 160, 4, 128)
                all_idx = lax.all_gather(
                    loc_idx, "model", axis_index_groups=host_groups, axis=0
                ).reshape(W_DCP, P_G, 33, 4, 128)
                all_log = lax.all_gather(
                    loc_log, "model", axis_index_groups=host_groups, axis=0
                ).reshape(W_DCP, P_G)
                all_n_local = lax.all_gather(
                    n_local_1d[r : r + 1], "model", axis_index_groups=host_groups, axis=0
                ).reshape(W_DCP)
                mask_r = (g_idx >= qs_r) & (g_idx < qe_r)
                q_pos = jnp.where(
                    mask_r, prefixes[r] + (g_idx - qs_r), jnp.int32(-1)
                )[:, None]
                kv_len = prefixes[r] + qlen_r
                max_n_loc = jnp.minimum(jnp.max(all_n_local), P_G)

                def _dense_short(_):
                    all_kv_4d = all_kv.reshape(W_DCP, P_G, 160, 512)
                    m0 = jnp.full((T_s, H_all, 1), -1e30, jnp.float32)
                    l0 = jnp.zeros((T_s, H_all, 1), jnp.float32)
                    acc0 = jnp.zeros((T_s, H_all, 512), jnp.float32)

                    def _p_body(p_i, carry):
                        m, l, acc = carry
                        k_nope = all_kv_4d[:, p_i, :128, :].reshape(
                            W_DCP * 128, 512
                        ).astype(jnp.bfloat16)
                        k_rope = all_kv_4d[:, p_i, 128:, :].reshape(
                            W_DCP * 128, 128
                        )[:, :64].astype(jnp.bfloat16)
                        k_blk = jnp.concatenate([k_nope, k_rope], axis=-1)
                        lp = all_log[:, p_i]
                        base = jnp.where(lp >= 0, lp * 128, jnp.int32(1 << 30))
                        col = (base[:, None] + tok_off).reshape(W_DCP * 128)
                        valid = col[None, :] <= q_pos
                        s = (
                            jnp.einsum(
                                "qhd,kd->qhk",
                                q_win,
                                k_blk,
                                preferred_element_type=jnp.float32,
                            )
                            * _SM_SCALE_LOG2E
                        )
                        s = jnp.where(valid[:, None, :], s, -1e30)
                        m_new = jnp.maximum(m, jnp.max(s, axis=-1, keepdims=True))
                        p = jnp.where(valid[:, None, :], jnp.exp2(s - m_new), 0.0)
                        alpha = jnp.exp2(m - m_new)
                        l_new = alpha * l + jnp.sum(p, axis=-1, keepdims=True)
                        pv = jnp.einsum(
                            "qhk,kd->qhd",
                            p.astype(jnp.bfloat16),
                            k_blk[:, :512],
                            preferred_element_type=jnp.float32,
                        )
                        return m_new, l_new, alpha * acc + pv

                    _, l_fin, acc_fin = lax.fori_loop(
                        0, max_n_loc, _p_body, (m0, l0, acc0)
                    )
                    return (acc_fin / jnp.maximum(l_fin, 1e-30)).astype(jnp.bfloat16)

                def _sparse_long(_):
                    CHUNK_P = 4 * (W_TP // W_DCP)
                    CHUNK_TOK = W_DCP * CHUNK_P * 128
                    n_chunks = (max_n_loc + CHUNK_P - 1) // CHUNK_P
                    r_iota = jnp.arange(W_DCP, dtype=jnp.int32)[:, None]
                    p4_iota = jnp.arange(CHUNK_P, dtype=jnp.int32)[None, :]

                    def _score_chunk(c):
                        p0 = c * CHUNK_P
                        blk = lax.dynamic_slice(
                            all_idx, (0, p0, 0, 0, 0), (W_DCP, CHUNK_P, 33, 4, 128)
                        )
                        k8 = lax.bitcast_convert_type(
                            blk[:, :, :32, :, :].reshape(CHUNK_TOK, 128),
                            jnp.float8_e4m3fn,
                        )
                        k_exp = blk[:, :, 32, 0, :].reshape(CHUNK_TOK).astype(jnp.int32)
                        k_scale = lax.bitcast_convert_type(k_exp << 23, jnp.float32)

                        def _hc(hi, acc):
                            qh = lax.dynamic_slice(
                                q8_idx, (0, hi * 8, 0), (T_s, 8, HEAD_DIM)
                            )
                            wh = lax.dynamic_slice(w_eff_idx, (0, hi * 8), (T_s, 8))
                            d = lax.dot_general(
                                qh,
                                k8,
                                (((2,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            return acc + jnp.sum(jax.nn.relu(d) * wh[:, :, None], axis=1)

                        sc = lax.fori_loop(
                            0, 4, _hc, jnp.zeros((T_s, CHUNK_TOK), jnp.float32)
                        )
                        sc = sc * k_scale[None, :]
                        lp = lax.dynamic_slice(
                            all_log, (0, p0), (W_DCP, CHUNK_P)
                        ).reshape(W_DCP * CHUNK_P)
                        base = jnp.where(lp >= 0, lp * 128, jnp.int32(1 << 30))
                        col = (base[:, None] + tok_off).reshape(CHUNK_TOK)
                        sc = jnp.where(col[None, :] <= q_pos, sc, -jnp.inf)
                        slot_pages = (r_iota * P_G + (p0 + p4_iota)).reshape(
                            W_DCP * CHUNK_P
                        )
                        slot_ids = (slot_pages[:, None] * 128 + tok_off).reshape(
                            CHUNK_TOK
                        )
                        return sc, jnp.broadcast_to(
                            slot_ids[None, :], (T_s, CHUNK_TOK)
                        )

                    top_s0 = jnp.full((T_s, TOPK), -jnp.inf, jnp.float32)
                    top_id0 = jnp.zeros((T_s, TOPK), jnp.int32)

                    def _idx_body(c, carry):
                        top_s, top_id = carry
                        sc, ids = _score_chunk(c)
                        cand_s = jnp.concatenate([top_s, sc], axis=1)
                        cand_id = jnp.concatenate([top_id, ids], axis=1)
                        sel_pos, new_s_bits = sparsecore_topk(
                            cand_s, TOPK, return_scores=True
                        )
                        new_s = lax.bitcast_convert_type(new_s_bits, jnp.float32)
                        new_id = jnp.take_along_axis(cand_id, sel_pos, axis=1)
                        return new_s, new_id

                    top_s, top_id = lax.fori_loop(
                        0, n_chunks, _idx_body, (top_s0, top_id0)
                    )
                    from sglang_tpu.attention.pallas.mla_sparse.kernel import (
                        TENSORCORE_CACHE_LAYOUT,
                        sparse_ragged_paged_attention,
                    )

                    kv_u8_4d = lax.bitcast_convert_type(all_kv, jnp.uint8)
                    nope_cache = kv_u8_4d[:, :128, :, :]
                    rope_cache = kv_u8_4d[:, 128:, :, :]
                    topk_valid = jnp.where(jnp.isfinite(top_s), top_id, jnp.int32(-1))
                    cu_q_1 = jnp.array([0, T_s], dtype=jnp.int32)
                    dist_1 = jnp.array([0, 0, 1], dtype=jnp.int32)
                    out = sparse_ragged_paged_attention(
                        q_win,
                        nope_cache,
                        rope_cache,
                        topk_valid,
                        None,
                        cu_q_1,
                        dist_1,
                        sm_scale=_SM_SCALE,
                        k_scale=1.0,
                        cache_layout=TENSORCORE_CACHE_LAYOUT,
                        gather_and_attention_chunk_size=min(64, max(16, T_s)),
                    )
                    return out[..., :512].astype(jnp.bfloat16)

                o_r = lax.cond(kv_len <= TOPK, _dense_short, _sparse_long, None)
                return jnp.where(mask_r[:, None, None], o_r, o_win)

            o_win = lax.cond(qlen_r > 0, _do_req, lambda _: o_win, None)

        o_send = o_win.reshape(T_s, W_TP, h_heads, 512).transpose(1, 0, 2, 3)
        os_ = jnp.maximum(
            jnp.max(jnp.abs(o_send), axis=-1, keepdims=True).astype(jnp.float32) / 448.0,
            1e-12,
        )
        o8 = (o_send.astype(jnp.float32) / os_).astype(jnp.float8_e4m3fn)
        o8_r = lax.all_to_all(o8, "model", split_axis=0, concat_axis=0)
        os_r = lax.all_to_all(
            os_.astype(jnp.bfloat16), "model", split_axis=0, concat_axis=0
        )
        return (o8_r.astype(jnp.bfloat16) * os_r).reshape(T, h_heads, 512)

    tsb_in_specs = (
        P("model"),
        P("model"),
        P("model"),
        P("model"),
        P("model"),
        P("model"),
        P("model"),
        P("model"),
        P(),
        P(),
        P("model"),
    )
    tsb_sharded = jax.shard_map(
        _mla_dsa_dcp_tokensplit_batched_local,
        mesh=ts_mesh,
        in_specs=tsb_in_specs,
        out_specs=P("model"),
        check_vma=False,
    )

    def _mla_dsa_dcp_tokensplit_batched(
        q_local: jax.Array,
        idx_q_win: jax.Array,
        idx_w_win: jax.Array,
        mla_cache: jax.Array,
        mla_idx: jax.Array,
        dcp_phys_2d: jax.Array,
        dcp_log_2d: jax.Array,
        n_local_1d: jax.Array,
        prefixes: jax.Array,
        cu_q_lens: jax.Array,
        q_start_1: jax.Array,
    ) -> jax.Array:
        return tsb_sharded(
            q_local,
            idx_q_win,
            idx_w_win,
            mla_cache,
            mla_idx,
            dcp_phys_2d,
            dcp_log_2d,
            n_local_1d,
            prefixes,
            cu_q_lens,
            q_start_1,
        )

    _MLA_DSA_DCP_SCORE_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_dcp_prefill_score", _mla_dsa_dcp_score
    )
    _MLA_DSA_DCP_ATTEND_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_dcp_prefill_attend", _mla_dsa_dcp_attend
    )
    _MLA_DSA_DCP_TOPK_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_dcp_prefill_topk", _mla_dsa_dcp_topk
    )
    _MLA_DSA_DCP_TOKENSPLIT_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_dcp_prefill_tokensplit_a2a",
        _mla_dsa_dcp_tokensplit,
        mesh=ts_mesh,
        input_partition_specs=ts_in_specs,
        output_partition_specs=ts_out_specs,
    )
    _MLA_DSA_DCP_TOKENSPLIT_BATCHED_OP = cpu_export_jax_op(
        "sglang_tpu_k3mk::mla_dsa_dcp_prefill_tokensplit_batched_a2a",
        _mla_dsa_dcp_tokensplit_batched,
        mesh=ts_mesh,
        input_partition_specs=tsb_in_specs,
        output_partition_specs=ts_out_specs,
    )
    return (
        _MLA_DSA_DCP_SCORE_OP,
        _MLA_DSA_DCP_ATTEND_OP,
        _MLA_DSA_DCP_TOPK_OP,
        _MLA_DSA_DCP_TOKENSPLIT_OP,
        _MLA_DSA_DCP_TOKENSPLIT_BATCHED_OP,
    )


def _sel(w: torch.Tensor, idx_1d: torch.Tensor) -> torch.Tensor:
    """Graph-break-free dynamic slice along dim 0 using a [1] int32 index tensor."""
    return torch.index_select(w, 0, idx_1d).squeeze(0)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def _situ_and_mul(
    gu: torch.Tensor, *, beta: float = 4.0, linear_beta: float = 25.0
) -> torch.Tensor:
    c = gu.shape[-1] // 2
    g = gu[:, :c].float()
    u = gu[:, c:].float()
    a = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    u = linear_beta * torch.tanh(u / linear_beta)
    return (a * u).to(torch.bfloat16)


def _mm(
    x_bf16: torch.Tensor,
    w: torch.Tensor,
    w_s: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if w_s is not None:
        return (torch.matmul(x_bf16, w.to(torch.bfloat16)).float() * w_s.float()).to(
            torch.bfloat16
        )
    return torch.matmul(x_bf16, w)


def _aggregate_fixed(
    prefix: torch.Tensor,  # [T, H] bf16
    bank: torch.Tensor,  # [8, T, H] bf16
    bank_inv: torch.Tensor,  # [8, T, 1] f32 (cached rsqrt(mean(h^2)+eps) per bank slot)
    bank_mask: torch.Tensor,  # [8, 1, 1] f32 (1.0 for valid slots, 0.0 for empty)
    proj_w: torch.Tensor,  # [1, H] f32
    norm_w: torch.Tensor,  # [1, H] f32
    eps: float,
) -> torch.Tensor:
    pw = proj_w.float()
    nw = norm_w.float()
    # Bank scores: [8, T, 1] using cached bank_inv and fused (norm_w * proj_w) dot product
    nw_pw = (nw * pw).to(torch.bfloat16).transpose(0, 1)  # [H, 1] bf16
    b_sc = (torch.matmul(bank, nw_pw).float() * bank_inv).to(torch.bfloat16).float()
    b_sc = torch.where(bank_mask > 0.5, b_sc, torch.full_like(b_sc, -1e30))
    # Prefix score: [1, T, 1]
    p_sc = (
        (_rmsnorm(prefix, norm_w, eps).float() * pw)
        .sum(dim=-1, keepdim=True)
        .to(torch.bfloat16)
        .float()
        .unsqueeze(0)
    )
    all_sc = torch.cat([b_sc, p_sc], dim=0)  # [9, T, 1]
    w = torch.softmax(all_sc, dim=0)  # [9, T, 1]
    mixed = (w[:8] * bank.float()).sum(dim=0) + w[8] * prefix.float()
    return mixed.to(torch.bfloat16)


def _quantize_idx_keys(
    key_raw: torch.Tensor, knorm_w: torch.Tensor, knorm_b: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """LayerNorm + UE8M0 FP8 quantization of DSA index keys.

    Returns (fp8_u8 [T, 128] uint8, scale_u8 [T] uint8).
    """
    kf = key_raw.to(torch.bfloat16).float()
    mean = kf.mean(dim=-1, keepdim=True)
    var = (kf * kf).mean(dim=-1, keepdim=True) - mean * mean
    normed = ((kf - mean) * torch.rsqrt(var + eps) * knorm_w.float() + knorm_b.float())
    normed = normed.to(torch.bfloat16).float()

    abs_max = normed.abs().amax(dim=-1, keepdim=True)  # [T, 1]
    bits = abs_max.view(torch.int32)
    biased = bits >> 23
    exp = biased - (127 + 8) + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    exp = torch.where(
        biased == 0, torch.where(bits == 0, torch.zeros_like(exp), -126), exp
    )
    exp = exp.clamp(-126, 127)
    inv_scale = ((127 - exp) << 23).view(torch.float32)
    fp8 = (normed * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    fp8_u8 = fp8.view(torch.uint8)
    scale_u8 = (exp.squeeze(-1) + 127).to(torch.uint8)
    return fp8_u8, scale_u8


class K3LayerPrefill:
    """Layer-by-layer prefill executor sharing ``K3MegakernelRuntime.weights``."""

    def __init__(self, runtime):
        from sglang.srt.distributed import (
            tensor_model_parallel_all_gather,
            tensor_model_parallel_all_reduce,
        )
        from sglang_tpu.megakernels.k3_megakernel.config import MoeLayout
        from sglang_tpu.moe.pallas.fused_moe_op import (
            _build_fused_moe_op,
            fused_moe_call,
        )

        # Pre-register the fused MoE custom op outside torch.compile (skipped decoder
        # layers never ran FusedMoE.__init__, so Dynamo would otherwise trace registration).
        _build_fused_moe_op()

        self.rt = runtime
        spec = runtime.spec
        d = spec.dims
        topo = runtime.topo
        layout = MoeLayout(
            d,
            topo,
            replicas=spec.relax.expert_replicas,
            expert_ep=spec.relax.expert_ep,
        )
        vl = spec.vec_layout()

        self.rank = int(runtime.rank)
        self.world = int(runtime.world)
        self.lanes = int(topo.lanes)
        self.hosts = int(topo.hosts)
        self.host = self.rank // self.lanes
        self.lane = self.rank % self.lanes

        # Precompute all plain-Python scalars/tables outside torch.compile (Dynamo
        # cannot construct msgspec.Struct objects like MoeLayout during tracing).
        self.num_layers = int(spec.num_layers)
        self.block_size = int(spec.block_size)
        self.rms_eps = float(d.rms_eps)
        self.situ_beta = float(d.situ_beta)
        self.situ_linear_beta = float(d.situ_linear_beta)
        self.situ_act = f"situ:{d.situ_beta}:{d.situ_linear_beta}"
        self.hidden = int(d.hidden)
        self.latent = int(d.latent)
        self.num_experts = int(d.num_experts)
        self.top_k = int(d.top_k)
        self.h_heads = int(runtime.weights["mla_wkc"].shape[1])
        self.hd = self.h_heads * _HEAD_DIM
        self.rep = _REPLICATED_DSA if spec.dsa_layers else _REPLICATED_PLAIN
        self.pair_oproj = bool(spec.relax.pair_oproj)
        self.dense_fp8 = bool(spec.relax.dense_fp8)
        self.rp = int(layout.router_pad)
        self.rc = int(layout.router_cols)
        self.k_blocks = int(layout.lane_inter // (spec.relax.down_qblock or 32))
        self.gu_k_blocks = (
            int(d.latent // spec.relax.gu_qblock) if spec.relax.gu_qblock else 0
        )
        self.expert_group_offset = int(
            layout.expert_ep_rank(self.rank) * layout.experts_per_host
        )
        self.mla_set = frozenset(spec.mla_layers)
        self.kda_map = {int(l): i for i, l in enumerate(spec.kda_layers)}
        self.mla_map = {int(l): i for i, l in enumerate(spec.mla_layers)}
        self.vec_cells = {k: tuple(map(int, v)) for k, v in vl.cells.items()}
        self.vec_norms_row = int(vl.NORMS)

        self._tp_all_reduce_fn = tensor_model_parallel_all_reduce
        self._tp_all_gather_fn = tensor_model_parallel_all_gather
        self._fused_moe_call = fused_moe_call

        self._host_group = None
        if self.lanes > 1 and dist.is_initialized():
            for h in range(self.hosts):
                ranks = list(range(h * self.lanes, (h + 1) * self.lanes))
                g = dist.new_group(ranks=ranks)
                if h == self.host:
                    self._host_group = g
        self._cross_host_group = None
        self._world_group = None
        self._pair_group = None
        if self.hosts > 1 and dist.is_initialized():
            for l in range(self.lanes):
                ranks = [h * self.lanes + l for h in range(self.hosts)]
                g = dist.new_group(ranks=ranks)
                if l == self.lane:
                    self._cross_host_group = g
            self._world_group = dist.new_group(ranks=list(range(self.world)))
        if self.lanes >= 2 and self.lanes % 2 == 0 and dist.is_initialized():
            for r0 in range(0, self.world, 2):
                g = dist.new_group(ranks=[r0, r0 + 1])
                if self.rank in (r0, r0 + 1):
                    self._pair_group = g
        self._mla_op = _get_mla_dsa_attend_op() if spec.dsa_layers else None
        self.dcp_lanes = int(getattr(runtime, "dcp_lanes", 1))
        (
            self._mla_dcp_score_op,
            self._mla_dcp_attend_op,
            self._mla_dcp_topk_op,
            self._mla_dcp_tokensplit_op,
            self._mla_dcp_tokensplit_batched_op,
        ) = (
            _get_mla_dsa_dcp_ops()
            if (spec.dsa_layers and self.dcp_lanes > 1)
            else (None, None, None, None, None)
        )
        self._sp_ag = None
        self._sp_ag_topk = None
        self._sp_rs = None
        self._sp_rs_pair = None
        self._sp_proj_rs = None
        if self.world > 1:
            from sglang_tpu.kernels.sp_collectives import get_sp_op

            self._sp_ag = get_sp_op(self.world, "all_gather")
            self._sp_ag_topk = get_sp_op(self.world, "all_gather_topk")
            self._sp_rs = get_sp_op(self.world, "reduce_scatter", wire_dtype="bfloat16")
            self._sp_rs_pair = get_sp_op(
                self.world, "reduce_scatter_pair", wire_dtype="bfloat16"
            )
            self._sp_proj_rs = get_sp_op(
                self.world, "project_reduce_scatter", wire_dtype="bfloat16"
            )
        import os as _os

        self._use_proj_rs = (
            _os.environ.get("SGLANG_TPU_K3_MK_PREFILL_PROJ_RS", "1") == "1"
        )
        self._use_dyn_fp8 = (
            _os.environ.get("SGLANG_TPU_K3_MK_PREFILL_DYN_FP8", "1") == "1"
        )
        self._use_lat_ag_fp8 = (
            _os.environ.get("SGLANG_TPU_K3_MK_PREFILL_LAT_AG_FP8", "0") == "1"
        )
        self._fused_moe_ops: dict = {}
        self._pf_moe_weights: dict = {}
        if (
            self.world == 32
            and layout.ep_size == 16
            and dist.is_initialized()
            and _os.environ.get("SGLANG_TPU_K3_MK_PREFILL_FUSED_MOE", "1") == "1"
        ):
            self._init_fused_ep16_moe(runtime, layout)
        self._fused_kda_ops: dict = {}
        self._pf_kda_weights: dict = {}
        self._use_striped_sp = False
        if (
            self.world == 32
            and self.h_heads == 3
            and dist.is_initialized()
            and _os.environ.get("SGLANG_TPU_K3_MK_PREFILL_FUSED_KDA", "1") == "1"
        ):
            self._init_fused_kda(runtime, spec)
            self._use_striped_sp = bool(self._fused_kda_ops)
        self.local_experts = int(runtime.weights["expert_gu"].shape[1])
        self._compiled_moe = torch.compile(
            self._moe_block, backend="tpu", fullgraph=True
        )
        self._compiled_kda = torch.compile(
            self._kda_block, backend="tpu", fullgraph=True
        )
        self._compiled_mla = torch.compile(
            self._mla_block_dcp if self.dcp_lanes > 1 else self._mla_block,
            backend="tpu",
            fullgraph=True,
        )
        self._compiled_moe_sp = torch.compile(
            self._moe_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_kda_sp = torch.compile(
            self._kda_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_mla_sp = torch.compile(
            self._mla_block_dcp_sp if self.dcp_lanes > 1 else self._mla_block_sp,
            backend="tpu",
            fullgraph=True,
        )
        self._compiled_dense0_sp = torch.compile(
            self._dense0_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_sp_ag = torch.compile(
            self._sp_ag_block, backend="tpu", fullgraph=True
        )
        self._compiled_kda_moe_sp = torch.compile(
            self._kda_moe_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_fused_kda_sp = torch.compile(
            self._fused_kda_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_fused_kda_moe_sp = torch.compile(
            self._fused_kda_moe_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_agg_sp = torch.compile(
            self._agg_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_kda_moe_3x_sp = torch.compile(
            self._kda_moe_3x_block_sp, backend="tpu", fullgraph=True
        )
        self._compiled_mla_moe_sp = torch.compile(
            self._mla_dcp_moe_block_sp
            if self.dcp_lanes > 1
            else self._mla_moe_block_sp,
            backend="tpu",
            fullgraph=True,
        )
        self._compiled_mla_sp_batched = torch.compile(
            self._mla_block_dcp_sp_batched,
            backend="tpu",
            fullgraph=True,
        )
        self._compiled_mla_moe_sp_batched = torch.compile(
            self._mla_dcp_moe_block_sp_batched,
            backend="tpu",
            fullgraph=True,
        )
        # Pre-allocate device index / flag / bank-mask tensors once so forward() has
        # zero host-to-device scalar transfers inside the 93-layer loop.
        # Keep separate lists for layer / kda / mla / moe indices so Dynamo never
        # guards on `l_idx is k_idx` (which differs between layers 0..2 and >=4).
        dev = runtime.weights["layer_vec"].device
        self._idx_tensors = [
            torch.tensor([i], device=dev, dtype=torch.int32)
            for i in range(self.num_layers)
        ]
        self._k_idx_tensors = [
            torch.tensor([i], device=dev, dtype=torch.int32)
            for i in range(len(spec.kda_layers))
        ]
        self._j_idx_tensors = [
            torch.tensor([i], device=dev, dtype=torch.int32)
            for i in range(len(spec.mla_layers))
        ]
        self._m_idx_tensors = [
            torch.tensor([i], device=dev, dtype=torch.int32)
            for i in range(self.num_layers - 1)
        ]
        self._bank_masks = [
            torch.tensor(
                [1.0 if j < n else 0.0 for j in range(8)],
                device=dev,
                dtype=torch.float32,
            ).reshape(8, 1, 1)
            for n in range(9)
        ]
        self._active_tensors = [
            torch.tensor([n], device=dev, dtype=torch.int32)
            for n in range(9)
        ]
        self._flag_one = torch.ones((1,), device=dev, dtype=torch.float32)
        self._flag_zero = torch.zeros((1,), device=dev, dtype=torch.float32)
        self._fp8_one = torch.ones((1,), device=dev, dtype=torch.float32)
        self._rank_t = torch.tensor([self.rank], device=dev, dtype=torch.int32)
        self._dummy_slot_t = torch.tensor(
            [self.rt._dummy_local_slot], device=dev, dtype=torch.int32
        )
        from sglang_tpu.megakernels.k3_megakernel.mla_scatter import get_mla_cache_scatter_op

        self._mla_cache_scatter_op = get_mla_cache_scatter_op()

    def _init_fused_ep16_moe(self, runtime, layout) -> None:
        """Materialize replicated/TP2 dense MoE families on device via all-gather
        from ``runtime.weights`` and register ``prefill_moe.fused`` ops."""
        from sglang_tpu.megakernels.k3_megakernel.prefill_moe.op import get_fused_prefill_moe_op

        w = runtime.weights
        dev = w["layer_vec"].device
        n_moe = self.num_layers - 1

        # Use small layer chunks so peak temporary HBM stays < 1 GiB (instead of 18 GiB).
        chunk = 8

        def _ag_chunked(
            src_name: str,
            group,
            out_shape: tuple[int, ...],
            assign_fn,
        ) -> torch.Tensor:
            out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
            t = w[src_name]
            sk = src_name + "_s"
            sc = w[sk] if sk in w else None
            gs = dist.get_world_size(group)
            for s0 in range(0, n_moe, chunk):
                s1 = min(s0 + chunk, n_moe)
                part = t[s0:s1].to(torch.bfloat16)
                if sc is not None:
                    part = part * sc[s0:s1].to(torch.bfloat16)
                part = part.contiguous()
                bufs = [torch.empty_like(part) for _ in range(gs)]
                dist.all_gather(bufs, part, group=group)
                assign_fn(out, s0, s1, bufs)
                del part, bufs
                torch.accelerator.synchronize()
            return out

        # Create same-parity groups (even ranks / odd ranks, 16 each) for TP2 shared experts
        parity_group = None
        for p in (0, 1):
            ranks = [r for r in range(self.world) if (r & 1) == p]
            g = dist.new_group(ranks=ranks)
            if (self.rank & 1) == p:
                parity_group = g

        # 1. pf_router: [92, 7168, 896] bf16
        def _assign_router(out, s0, s1, bufs):
            out[s0:s1, :, : self.rc] = bufs[0][:, :, : self.rc]
            out[s0:s1, :, self.rc :] = bufs[1][:, :, : self.rc]

        pf_router = _ag_chunked("router", self._pair_group, (n_moe, self.hidden, self.num_experts), _assign_router)

        # 2. pf_router_bias: [92, 1, 896] f32 and pf_latent_norm: [92, 1, 4096] f32
        lv_moe = w["layer_vec"][1:]
        rb_r, rb_rs, rb_c, rb_cs = self.vec_cells["router_bias"]
        rb_raw = lv_moe[:, rb_r : rb_r + rb_rs, rb_c : rb_c + rb_cs].float()
        pf_router_bias = torch.cat(
            [rb_raw[:, :, : self.rc], rb_raw[:, :, self.rp : self.rp + self.rc]],
            dim=-1,
        ).contiguous()
        ln_r, ln_rs, ln_c, ln_cs = self.vec_cells["latent_norm"]
        ln_raw = lv_moe[:, ln_r : ln_r + ln_rs, ln_c : ln_c + ln_cs].float()
        pf_latent_norm = F.pad(ln_raw, (0, 4096 - ln_raw.shape[-1])).contiguous()
        torch.accelerator.synchronize()

        # 3. pf_latent_down: [92, 7168, 4096] bf16
        def _assign_ld(out, s0, s1, bufs):
            c = bufs[0].shape[-1]
            for j, b in enumerate(bufs):
                lo = j * c
                if lo >= 4096:
                    break
                hi = min(lo + c, 4096)
                out[s0:s1, :, lo:hi] = b[:, :, : hi - lo]

        pf_latent_down = _ag_chunked("latent_down", self._world_group, (n_moe, self.hidden, 4096), _assign_ld)

        # 4. pf_shared_gu: [92, 7168, 6144] bf16 ([0:3072]=gate, [3072:6144]=up)
        def _assign_sgu(out, s0, s1, bufs):
            half_c = bufs[0].shape[-1] // 2
            for j, b in enumerate(bufs):
                out[s0:s1, :, j * half_c : (j + 1) * half_c] = b[:, :, :half_c]
                out[s0:s1, :, 3072 + j * half_c : 3072 + (j + 1) * half_c] = b[:, :, half_c:]

        pf_shared_gu = _ag_chunked("shared_gu", parity_group, (n_moe, self.hidden, 6144), _assign_sgu)

        # 5. pf_shared_down: [92, 3072, 7168] bf16
        def _assign_sdn(out, s0, s1, bufs):
            c = bufs[0].shape[1]
            for j, b in enumerate(bufs):
                out[s0:s1, j * c : (j + 1) * c, :] = b

        pf_shared_down = _ag_chunked("shared_down", parity_group, (n_moe, 3072, self.hidden), _assign_sdn)

        # 6. pf_latent_up: [92, 3584, 7168] bf16
        def _assign_lup(out, s0, s1, bufs):
            c = bufs[0].shape[-1]
            for j, b in enumerate(bufs):
                out[s0:s1, :, j * c : (j + 1) * c] = b

        pf_latent_up = _ag_chunked("latent_up", self._host_group, (n_moe, self.latent, self.hidden), _assign_lup)

        # 7. Pre-slice & pre-reshape expert scales ONCE at init so zero HBM
        # copy / SparseCore reformat runs inside the 92-layer prefill loop.
        gu_sc = w["expert_gu_scale"]
        if self.gu_k_blocks and gu_sc.shape[2] != self.gu_k_blocks:
            gu_sc = gu_sc[:, :, : self.gu_k_blocks, :]
        if gu_sc.dtype != torch.uint8:
            gu_sc = gu_sc.unsqueeze(3).float().contiguous()
        else:
            gu_sc = gu_sc.contiguous()

        dn_sc = w["expert_down_scale"]
        if self.k_blocks and dn_sc.shape[2] != self.k_blocks:
            dn_sc = dn_sc[:, :, : self.k_blocks, :]
        if dn_sc.dtype != torch.uint8:
            dn_sc = dn_sc.unsqueeze(3).float().contiguous()
        else:
            dn_sc = dn_sc.contiguous()

        torch.accelerator.synchronize()
        self._pf_moe_weights = {
            "router": pf_router,
            "router_bias": pf_router_bias,
            "latent_down": pf_latent_down,
            "shared_gu": pf_shared_gu,
            "shared_down": pf_shared_down,
            "latent_norm": pf_latent_norm,
            "latent_up": pf_latent_up,
            "gu_scale": gu_sc,
            "dn_scale": dn_sc,
        }
        for t in (512, 1024, 2048, 4096, 8192):
            self._fused_moe_ops[t] = get_fused_prefill_moe_op(
                t,
                gu_k_blocks=self.gu_k_blocks,
                dn_k_blocks=self.k_blocks,
            )
        if self.rank == 0:
            gib = sum(v.numel() * v.element_size() for v in self._pf_moe_weights.values()) / 2**30
            logger.info(
                "K3 prefill: enabled fused EP16/TP2 MoE (prefill_moe.fused, dense %.1f GiB, gu_k=%d, dn_k=%d).",
                gib,
                self.gu_k_blocks,
                self.k_blocks,
            )

    def _init_fused_kda(self, runtime, spec) -> None:
        """Pre-materialize bf16 KDA weight families for fused Pallas KDA SP prefill."""
        import torch.distributed as dist
        from sglang_tpu.megakernels.k3_megakernel.prefill_moe.kda_op import get_fused_prefill_kda_op

        w = runtime.weights
        dev = w["kda_proj"].device
        n_kda = int(w["kda_proj"].shape[0])
        hd = self.hd  # 384
        H = self.hidden  # 7168

        k_gate = torch.empty((n_kda, H, 128), dtype=torch.bfloat16, device=dev)
        k_projection = torch.zeros((n_kda, H, 1664), dtype=torch.bfloat16, device=dev)
        proj_w = w["kda_proj"]
        proj_s = w.get("kda_proj_s")
        chunk = 16
        for s0 in range(0, n_kda, chunk):
            s1 = min(s0 + chunk, n_kda)
            pw = proj_w[s0:s1]
            if proj_s is not None:
                pw = (pw.to(torch.float32) * proj_s[s0:s1]).to(torch.bfloat16)
            else:
                pw = pw.to(torch.bfloat16)
            k_gate[s0:s1] = pw[:, :, 4 * hd : 4 * hd + 128]
            k_projection[s0:s1, :, : 4 * hd] = pw[:, :, : 4 * hd]
            k_projection[s0:s1, :, 4 * hd : 4 * hd + self.h_heads] = pw[
                :, :, 4 * hd + 128 : 4 * hd + 128 + self.h_heads
            ]
        torch.accelerator.synchronize()

        # k_o: [n_kda, 384, 7168] bf16 (un-pair across pair_group if pair_oproj)
        k_o = torch.empty((n_kda, hd, H), dtype=torch.bfloat16, device=dev)
        op_w = w["kda_oproj"]
        op_s = w.get("kda_oproj_s")
        for s0 in range(0, n_kda, chunk):
            s1 = min(s0 + chunk, n_kda)
            ow = op_w[s0:s1]
            if op_s is not None:
                ow = (ow.to(torch.float32) * op_s[s0:s1]).to(torch.bfloat16)
            else:
                ow = ow.to(torch.bfloat16)
            if self.pair_oproj:
                bufs = [torch.empty_like(ow) for _ in range(2)]
                dist.all_gather(bufs, ow.contiguous(), group=self._pair_group)
                if (self.rank & 1) == 0:
                    k_o[s0:s1, :, : H // 2] = bufs[0][:, :hd, :]
                    k_o[s0:s1, :, H // 2 :] = bufs[1][:, hd:, :]
                else:
                    k_o[s0:s1, :, : H // 2] = bufs[0][:, hd:, :]
                    k_o[s0:s1, :, H // 2 :] = bufs[1][:, :hd, :]
            else:
                k_o[s0:s1] = ow
            torch.accelerator.synchronize()

        # Extract per-KDA-layer vectors & attnres norms from layer_vec
        kda_layers_t = torch.tensor(list(spec.kda_layers), device=dev, dtype=torch.int64)
        lv_kda = w["layer_vec"].index_select(0, kda_layers_t)  # [n_kda, R, C]
        c_r, c_rs, c_c, c_cs = self.vec_cells["conv"]
        k_conv = (
            lv_kda[:, c_r : c_r + c_rs, c_c : c_c + c_cs]
            .float()
            .reshape(n_kda, 4, 3, self.h_heads, 128)
            .contiguous()
        )
        a_r, a_rs, a_c, a_cs = self.vec_cells["a_log"]
        k_a_log = (
            lv_kda[:, a_r : a_r + a_rs, a_c : a_c + a_cs]
            .float()
            .reshape(n_kda, self.h_heads, 128)[:, :, :1]
            .contiguous()
        )
        d_r, d_rs, d_c, d_cs = self.vec_cells["dt"]
        k_dt = (
            lv_kda[:, d_r : d_r + d_rs, d_c : d_c + d_cs]
            .float()
            .reshape(n_kda, self.h_heads, 128)
            .contiguous()
        )
        o_r, o_rs, o_c, o_cs = self.vec_cells["onorm"]
        k_norm = torch.zeros((n_kda, 8, 128), dtype=torch.float32, device=dev)
        k_norm[:, 0, :] = (
            lv_kda[:, o_r : o_r + o_rs, o_c : o_c + o_cs].float().reshape(n_kda, 128)
        )
        r0 = self.vec_norms_row
        n0 = lv_kda[:, r0 : r0 + 1, :].float()
        n1 = lv_kda[:, r0 + 1 : r0 + 2, :].float()
        n2 = lv_kda[:, r0 + 2 : r0 + 3, :].to(torch.bfloat16)
        k_folded = (n0 * n1).contiguous()
        k_attn_norm = n2.contiguous()
        torch.accelerator.synchronize()

        self._pf_kda_weights = {
            "k_gate": k_gate,
            "k_fb": w["kda_fb"],  # zero-copy [n_kda, 128, 384] bf16
            "k_projection": k_projection,
            "k_conv": k_conv,
            "k_a_log": k_a_log,
            "k_dt": k_dt,
            "k_norm": k_norm,
            "k_o": k_o,
            "k_folded": k_folded,
            "k_attn_norm": k_attn_norm,
        }
        for t in (512, 1024, 2048, 4096, 8192):
            self._fused_kda_ops[t] = get_fused_prefill_kda_op(t, eps=self.rms_eps)
        if self.rank == 0:
            gib = sum(
                v.numel() * v.element_size()
                for k_name, v in self._pf_kda_weights.items()
                if k_name != "k_fb"
            ) / 2**30
            logger.info(
                "K3 prefill: enabled fused KDA SP kernel (make_norm_gather_kda_sp, %.2f GiB).",
                gib,
            )

    def _in_host_all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather ``x`` [T, D] along dim=-1 across this host's lanes."""
        lanes = self.lanes
        if lanes == 1:
            return x
        T, D = x.shape
        if self._host_group is not None:
            from torch.distributed._functional_collectives import all_gather_tensor

            g = all_gather_tensor(x.contiguous(), gather_dim=0, group=self._host_group)
            return g.reshape(lanes, T, D).transpose(0, 1).reshape(T, lanes * D)
        full = self._tp_all_gather(x)
        return full[:, self.host * lanes * D : (self.host + 1) * lanes * D].contiguous()

    def _cross_host_all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather ``x`` [T, D] along dim=-1 across hosts sharing this lane."""
        hosts = self.hosts
        if hosts == 1:
            return x
        T, D = x.shape
        from torch.distributed._functional_collectives import all_gather_tensor

        g = all_gather_tensor(
            x.contiguous(), gather_dim=0, group=self._cross_host_group
        )
        return g.reshape(hosts, T, D).transpose(0, 1).reshape(T, hosts * D)

    def _tp_all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return self._tp_all_reduce_fn(x)

    def _tp_all_gather(self, x: torch.Tensor) -> torch.Tensor:
        T, D = x.shape
        g = self._tp_all_gather_fn(x.contiguous(), dim=0)
        return g.reshape(self.world, T, D).transpose(0, 1).reshape(T, self.world * D)

    def _w(self, name: str, idx: Optional[int] = None):
        w = self.rt.weights[name]
        ws = self.rt.weights.get(name + "_s")
        if idx is not None:
            w = w[idx]
            if ws is not None:
                ws = ws[idx]
        return w, ws

    def _vec(self, layer_vec: torch.Tensor, l: int, name: str) -> torch.Tensor:
        row, rows, col, cols = self.vec_cells[name]
        return layer_vec[l, row : row + rows, col : col + cols]

    def _norm(self, layer_vec: torch.Tensor, l: int, idx: int) -> torch.Tensor:
        r = self.vec_norms_row + idx
        return layer_vec[l, r : r + 1]

    def _oproj(self, y: torch.Tensor, name: str, idx: int) -> torch.Tensor:
        """Row-parallel attention output projection supporting both plain and pair_oproj layouts."""
        oproj, oproj_s = self._w(name, idx)
        if not self.pair_oproj:
            return self._tp_all_reduce(_mm(y, oproj, oproj_s))
        _, hd = y.shape
        y_host = self._in_host_all_gather(y)  # [T, lanes * hd]
        peer = self.lane ^ 1
        y_pair = torch.cat(
            [
                y_host[:, self.lane * hd : (self.lane + 1) * hd],
                y_host[:, peer * hd : (peer + 1) * hd],
            ],
            dim=-1,
        )  # [T, 2 * hd]
        part = _mm(y_pair, oproj, oproj_s)  # [T, H // 2]
        zeros = torch.zeros_like(part)
        full = (
            torch.cat([part, zeros], dim=-1)
            if (self.rank & 1) == 0
            else torch.cat([zeros, part], dim=-1)
        )
        return self._tp_all_reduce(full)

    def _vec_l(self, lv_row: torch.Tensor, name: str) -> torch.Tensor:
        row, rows, col, cols = self.vec_cells[name]
        return lv_row[row : row + rows, col : col + cols]

    def _norm_l(self, lv_row: torch.Tensor, idx: int) -> torch.Tensor:
        r = self.vec_norms_row + idx
        return lv_row[r : r + 1]

    def _sp_ag_any(self, x_local: torch.Tensor) -> torch.Tensor:
        """Physical-ring SP all-gather for T_s % 64 == 0, else standard TP all-gather (T=512/1024)."""
        if x_local.shape[0] % 64 == 0:
            return self._sp_ag(x_local)
        return self._tp_all_gather_fn(x_local.contiguous(), dim=0)

    def _sp_rs_any(self, x_full: torch.Tensor) -> torch.Tensor:
        """Physical-ring SP reduce-scatter for T_s % 64 == 0, else TP all-reduce + slice (T=512/1024)."""
        t_s = x_full.shape[0] // self.world
        if t_s % 64 == 0:
            return self._sp_rs(x_full)
        full = self._tp_all_reduce(x_full.contiguous())
        return full[self.rank * t_s : (self.rank + 1) * t_s].contiguous()

    def _sp_ag_fp8(self, x_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize [T_s, H] to fp8 e4m3 + per-row scale before physical-ring AG (half ICI bytes)."""
        s_loc = (
            x_local.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
        ).float()
        x_q_loc = (
            (x_local.float() / s_loc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        x_q_full = self._sp_ag_any(x_q_loc)
        s_full = self._tp_all_gather_fn(s_loc.contiguous(), dim=0)
        return x_q_full, s_full

    def _mm_fp8(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        w: torch.Tensor,
        w_s: torch.Tensor,
    ) -> torch.Tensor:
        out = torch._scaled_mm(
            x_q,
            w,
            scale_a=self._fp8_one,
            scale_b=self._fp8_one,
            out_dtype=torch.float32,
        )
        return (out * x_s * w_s.float()).to(torch.bfloat16)

    def _mm_dyn_fp8(
        self,
        x_bf16: torch.Tensor,
        w: torch.Tensor,
        w_s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self._use_dyn_fp8
            and self.dense_fp8
            and w_s is not None
            and x_bf16.shape[0] % 128 == 0
            and x_bf16.shape[1] % 128 == 0
        ):
            x_s = (
                x_bf16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            ).float()
            x_q = (
                (x_bf16.float() / x_s)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
            return self._mm_fp8(x_q, x_s, w, w_s)
        return _mm(x_bf16, w, w_s)

    def _oproj_reduce_scatter(
        self,
        y: torch.Tensor,
        oproj: torch.Tensor,
        oproj_s: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            self._use_proj_rs
            and not self.pair_oproj
            and self._sp_proj_rs is not None
            and (y.shape[0] // self.world) % 64 == 0
            and y.shape[1] % 128 == 0
        ):
            w = (
                (oproj.to(torch.bfloat16) * oproj_s.to(torch.bfloat16))
                if oproj_s is not None
                else oproj
            )
            return self._sp_proj_rs(y.contiguous(), w.contiguous())
        return self._sp_rs_any(self._oproj_partial(y, oproj, oproj_s))

    def _kda_core(
        self,
        a_in: torch.Tensor,
        lv: torch.Tensor,
        k_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        read_offsets: Optional[torch.Tensor],
        lin_op,
        a_in_s: Optional[torch.Tensor] = None,
        use_sp_rs: bool = False,
    ) -> torch.Tensor:
        T = a_in.shape[0]
        h_heads, hd, eps = self.h_heads, self.hd, self.rms_eps
        proj = _sel(self.rt.weights["kda_proj"], k_idx)
        proj_s = (
            _sel(self.rt.weights["kda_proj_s"], k_idx)
            if "kda_proj_s" in self.rt.weights
            else None
        )
        p_out = (
            self._mm_fp8(a_in, a_in_s, proj, proj_s)
            if (a_in_s is not None and proj_s is not None)
            else _mm(a_in, proj, proj_s)
        )
        mixed_qkv = p_out[:, : 3 * hd].contiguous()
        g = p_out[:, 3 * hd : 4 * hd]
        f_a = p_out[:, 4 * hd : 4 * hd + 128]
        b_proj = p_out[:, 4 * hd + 128 : 4 * hd + 128 + h_heads].contiguous()
        a_proj = torch.matmul(f_a, _sel(self.rt.weights["kda_fb"], k_idx)).contiguous()
        conv_w = self._vec_l(lv, "conv").transpose(0, 1).unsqueeze(1).contiguous()
        dt_bias = self._vec_l(lv, "dt").reshape(h_heads, _HEAD_DIM)
        a_log = self._vec_l(lv, "a_log").reshape(h_heads, _HEAD_DIM)[:, 0].contiguous()
        onorm_w = self._vec_l(lv, "onorm")
        kda_out = lin_op(
            mixed_qkv,
            b_proj,
            a_proj,
            conv_state,
            rec_state,
            conv_w,
            None,
            a_log,
            dt_bias,
            query_start_loc,
            state_rows,
            distribution,
            seq_lens,
            h_heads,
            h_heads,
            _HEAD_DIM,
            _HEAD_DIM,
            conv_w.shape[-1],
            True,
            _GATE_LOWER_BOUND,
            batched_only=False,
            prefill_only=True,
            fused_qkvg=False,
            packed_weights=None,
            track_indices=track_indices,
            track_end=track_end,
            read_offsets=read_offsets,
            num_spec_tokens=0,
        )
        o_f = kda_out.float()
        rstd = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        y_kda = (
            o_f
            * rstd
            * onorm_w.float().unsqueeze(0)
            * torch.sigmoid(g.reshape(T, h_heads, _HEAD_DIM).float())
        ).to(torch.bfloat16)
        oproj = _sel(self.rt.weights["kda_oproj"], k_idx)
        oproj_s = (
            _sel(self.rt.weights["kda_oproj_s"], k_idx)
            if "kda_oproj_s" in self.rt.weights
            else None
        )
        if use_sp_rs:
            return self._oproj_reduce_scatter(y_kda.reshape(T, hd), oproj, oproj_s)
        return self._oproj_partial(y_kda.reshape(T, hd), oproj, oproj_s)

    def _kda_block(
        self,
        h: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        k_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        read_offsets: Optional[torch.Tensor],
        lin_op,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed = _aggregate_fixed(h, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in = _rmsnorm(mixed, n2, eps)
        attn_partial = self._kda_core(
            a_in,
            lv,
            k_idx,
            conv_state,
            rec_state,
            query_start_loc,
            state_rows,
            distribution,
            seq_lens,
            track_indices,
            track_end,
            read_offsets,
            lin_op,
        )
        attn = self._tp_all_reduce(attn_partial)
        p2 = torch.where(
            write_flag > 0.5, attn, (h.float() + attn.float()).to(torch.bfloat16)
        )
        return mixed, p2

    def _kda_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        k_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        read_offsets: Optional[torch.Tensor],
        lin_op,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed_local = _aggregate_fixed(h_local, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in_local = _rmsnorm(mixed_local, n2, eps)
        if self.dense_fp8 and a_in_local.shape[0] % 128 == 0:
            a_in, a_in_s = self._sp_ag_fp8(a_in_local)
        else:
            a_in, a_in_s = self._sp_ag_any(a_in_local), None
        attn_local = self._kda_core(
            a_in,
            lv,
            k_idx,
            conv_state,
            rec_state,
            query_start_loc,
            state_rows,
            distribution,
            seq_lens,
            track_indices,
            track_end,
            read_offsets,
            lin_op,
            a_in_s=a_in_s,
            use_sp_rs=True,
        )
        p2_local = torch.where(
            write_flag > 0.5,
            attn_local,
            (h_local.float() + attn_local.float()).to(torch.bfloat16),
        )
        return mixed_local, p2_local

    def _mla_core(
        self,
        a_in: torch.Tensor,
        lv: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_idx: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        pages: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        a_in_s: Optional[torch.Tensor] = None,
        use_sp_rs: bool = False,
    ) -> torch.Tensor:
        T = a_in.shape[0]
        h_heads, hd, rep, eps = self.h_heads, self.hd, self.rep, self.rms_eps
        w1 = _sel(self.rt.weights["mla_w1"], j_idx)
        w1_s = (
            _sel(self.rt.weights["mla_w1_s"], j_idx)
            if "mla_w1_s" in self.rt.weights
            else None
        )
        y = (
            self._mm_fp8(a_in, a_in_s, w1, w1_s)
            if (a_in_s is not None and w1_s is not None)
            else _mm(a_in, w1, w1_s)
        )
        q_a = _rmsnorm(y[:, :1536], self._vec_l(lv, "qnorm"), eps)
        kv_c = _rmsnorm(y[:, 1536:2048], self._vec_l(lv, "kvnorm"), eps)
        k_pe = y[:, 2048:2112]
        g_proj = y[:, rep : rep + hd]

        new_kv = torch.cat([kv_c, k_pe], dim=-1)
        mla_cache[p_idx, mla_row, mla_slot, :576] = new_kv

        idx_k_raw = y[:, _IDX_K : _IDX_K + _IDX_DIM]
        idx_w = y[:, _IDX_W : _IDX_W + _IDX_HEADS].float()
        k8_u8, k_sc_u8 = _quantize_idx_keys(
            idx_k_raw,
            self._vec_l(lv, "idx_knorm_w"),
            self._vec_l(lv, "idx_knorm_b"),
            eps,
        )
        mla_idx[p_idx, idx_row, idx_slot, :] = k8_u8
        mla_idx[p_idx, 32, 0, off] = k_sc_u8

        idx_qb = _sel(self.rt.weights["mla_idx_qb"], j_idx)
        idx_qb_s = (
            _sel(self.rt.weights["mla_idx_qb_s"], j_idx)
            if "mla_idx_qb_s" in self.rt.weights
            else None
        )
        idx_q_part = self._mm_dyn_fp8(q_a, idx_qb, idx_qb_s)
        idx_q = self._in_host_all_gather(idx_q_part).reshape(T, _IDX_HEADS, _IDX_DIM)

        qb = _sel(self.rt.weights["mla_qb"], j_idx)
        qb_s = (
            _sel(self.rt.weights["mla_qb_s"], j_idx)
            if "mla_qb_s" in self.rt.weights
            else None
        )
        q_all = self._mm_dyn_fp8(q_a, qb, qb_s)
        q_nope = q_all[:, :hd].reshape(T, h_heads, _HEAD_DIM)
        q_pe = q_all[:, hd:].reshape(T, h_heads, _HEAD_DIM)[:, :, :64]
        wkc = _sel(self.rt.weights["mla_wkc"], j_idx)
        wvc = _sel(self.rt.weights["mla_wvc"], j_idx)
        ql = torch.einsum("thd,hdk->thk", q_nope, wkc).to(torch.bfloat16)

        attn_lat = self._mla_op(
            ql,
            q_pe.contiguous(),
            idx_q.contiguous(),
            idx_w.contiguous(),
            mla_cache,
            mla_idx,
            pages,
            prefix_1,
            n_valid_1,
        )
        o = torch.einsum("thk,hkd->thd", attn_lat, wvc).to(torch.bfloat16)
        o = (o.reshape(T, hd).float() * torch.sigmoid(g_proj.float())).to(
            torch.bfloat16
        )
        oproj = _sel(self.rt.weights["mla_oproj"], j_idx)
        oproj_s = (
            _sel(self.rt.weights["mla_oproj_s"], j_idx)
            if "mla_oproj_s" in self.rt.weights
            else None
        )
        if use_sp_rs:
            return self._oproj_reduce_scatter(o, oproj, oproj_s)
        return self._oproj_partial(o, oproj, oproj_s)

    def _mla_block(
        self,
        h: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_idx: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        pages: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed = _aggregate_fixed(h, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in = _rmsnorm(mixed, n2, eps)
        attn_partial = self._mla_core(
            a_in,
            lv,
            j_idx,
            mla_cache,
            mla_idx,
            p_idx,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            pages,
            prefix_1,
            n_valid_1,
        )
        attn = self._tp_all_reduce(attn_partial)
        p2 = torch.where(
            write_flag > 0.5, attn, (h.float() + attn.float()).to(torch.bfloat16)
        )
        return mixed, p2

    def _mla_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_idx: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        pages: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed_local = _aggregate_fixed(h_local, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in_local = _rmsnorm(mixed_local, n2, eps)
        a_in = self._sp_ag_any(a_in_local)
        attn_partial = self._mla_core(
            a_in,
            lv,
            j_idx,
            mla_cache,
            mla_idx,
            p_idx,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            pages,
            prefix_1,
            n_valid_1,
        )
        attn_local = self._sp_rs_any(attn_partial)
        p2_local = torch.where(
            write_flag > 0.5,
            attn_local,
            (h_local.float() + attn_local.float()).to(torch.bfloat16),
        )
        return mixed_local, p2_local

    def _mla_dcp_core(
        self,
        a_in: torch.Tensor,
        lv: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys: torch.Tensor,
        dcp_log: torch.Tensor,
        n_local_1: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        a_in_s: Optional[torch.Tensor] = None,
        use_sp_rs: bool = False,
    ) -> torch.Tensor:
        T = a_in.shape[0]
        h_heads, hd, rep, eps = self.h_heads, self.hd, self.rep, self.rms_eps
        w1 = _sel(self.rt.weights["mla_w1"], j_idx)
        w1_s = (
            _sel(self.rt.weights["mla_w1_s"], j_idx)
            if "mla_w1_s" in self.rt.weights
            else None
        )
        y = (
            self._mm_fp8(a_in, a_in_s, w1, w1_s)
            if (a_in_s is not None and w1_s is not None)
            else _mm(a_in, w1, w1_s)
        )
        q_a = _rmsnorm(y[:, :1536], self._vec_l(lv, "qnorm"), eps)
        kv_c = _rmsnorm(y[:, 1536:2048], self._vec_l(lv, "kvnorm"), eps)
        k_pe = y[:, 2048:2112]
        g_proj = y[:, rep : rep + hd]

        new_kv = torch.cat([kv_c, k_pe], dim=-1)
        self._mla_cache_scatter_op(
            mla_cache,
            torch.nn.functional.pad(new_kv, (0, 64)),
            p_slot,
            mla_row,
            mla_slot,
            self._dummy_slot_t,
        )

        idx_k_raw = y[:, _IDX_K : _IDX_K + _IDX_DIM]
        idx_w = y[:, _IDX_W : _IDX_W + _IDX_HEADS].float()
        k8_u8, k_sc_u8 = _quantize_idx_keys(
            idx_k_raw,
            self._vec_l(lv, "idx_knorm_w"),
            self._vec_l(lv, "idx_knorm_b"),
            eps,
        )
        mla_idx[p_slot, idx_row, idx_slot, :] = k8_u8
        mla_idx[p_slot, 32, 0, off] = k_sc_u8

        idx_qb = _sel(self.rt.weights["mla_idx_qb"], j_idx)
        idx_qb_s = (
            _sel(self.rt.weights["mla_idx_qb_s"], j_idx)
            if "mla_idx_qb_s" in self.rt.weights
            else None
        )
        idx_q_part = self._mm_dyn_fp8(q_a, idx_qb, idx_qb_s)
        idx_q = self._in_host_all_gather(idx_q_part).reshape(T, _IDX_HEADS, _IDX_DIM)

        qb = _sel(self.rt.weights["mla_qb"], j_idx)
        qb_s = (
            _sel(self.rt.weights["mla_qb_s"], j_idx)
            if "mla_qb_s" in self.rt.weights
            else None
        )
        q_all = self._mm_dyn_fp8(q_a, qb, qb_s)
        q_nope = q_all[:, :hd].reshape(T, h_heads, _HEAD_DIM)
        q_pe = q_all[:, hd:].reshape(T, h_heads, _HEAD_DIM)[:, :, :64]
        wkc = _sel(self.rt.weights["mla_wkc"], j_idx)
        wvc = _sel(self.rt.weights["mla_wvc"], j_idx)
        ql = torch.einsum("thd,hdk->thk", q_nope, wkc).to(torch.bfloat16)

        from torch.distributed._functional_collectives import all_to_all_single

        q_local = torch.cat([ql, q_pe], dim=-1).reshape(T, h_heads * 576)
        if (
            (
                self.dcp_lanes == self.world
                or (self.dcp_lanes == self.lanes and self._host_group is not None)
            )
            and self.world >= 16
            and self.world % 16 == 0
            and T % (self.world * 8) == 0
        ):
            # Token-split gathered sparse MLA + DSA prefill: each rank processes T_s = T // world
            # queries across all 96 heads against sparse-gathered top-2048 KV tokens.
            # With dcp_lanes == lanes (e.g. 8), KV/idx all-gather stays purely in-host (zero
            # cross-host KV traffic) while q/o FP8 all_to_all splits queries across all 32 ranks.
            from torch.distributed._functional_collectives import all_gather_tensor

            T_s = T // self.world
            dcp_w = self.dcp_lanes
            chunk_p = 4 * (self.world // dcp_w)
            p_g = (
                min(int(dcp_phys.shape[0]), 36 * (self.world // dcp_w)) // chunk_p
            ) * chunk_p
            loc_phys = dcp_phys[:p_g]
            loc_log = dcp_log[:p_g]
            loc_kv_bf16 = mla_cache[loc_phys, :, :, :576].reshape(p_g, 128, 576)
            loc_rope_bf16 = torch.nn.functional.pad(
                loc_kv_bf16[:, :, 512:576], (0, 64)
            ).reshape(p_g, 32, 512)
            loc_kv_pack = (
                torch.cat([loc_kv_bf16[:, :, :512], loc_rope_bf16], dim=1)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .reshape(p_g, 160, 4, 128)
                .contiguous()
            )
            loc_idx = mla_idx[loc_phys].view(torch.float8_e4m3fn).contiguous()
            if dcp_w == self.world:
                _dcp_ag = lambda x: self._tp_all_gather_fn(x, dim=0)
            else:
                _dcp_ag = lambda x: all_gather_tensor(
                    x.contiguous(), gather_dim=0, group=self._host_group
                )
            all_kv = _dcp_ag(loc_kv_pack)
            all_idx = (
                _dcp_ag(loc_idx)
                .view(torch.uint8)
                .reshape(dcp_w, p_g, 33, 4, 128)
            )
            all_log = _dcp_ag(loc_log.contiguous()).reshape(dcp_w, p_g)
            all_n_local = _dcp_ag(n_local_1.contiguous())
            q_start = self.rank * T_s
            idx_q_win = idx_q[q_start : q_start + T_s].clone()
            idx_w_win = idx_w[q_start : q_start + T_s].clone()
            q_start_1 = self._rank_t * T_s
            attn_lat = self._mla_dcp_tokensplit_op(
                q_local.reshape(T, h_heads, 576).contiguous(),
                idx_q_win,
                idx_w_win,
                all_kv.contiguous(),
                all_idx.contiguous(),
                all_log.contiguous(),
                all_n_local.contiguous(),
                prefix_1,
                n_valid_1,
                q_start_1,
            )  # [T, h_heads, 512] bf16
        elif self.dcp_lanes <= self.lanes:
            sc_pack = self._mla_dcp_score_op(
                idx_q.contiguous(),
                idx_w.contiguous(),
                mla_idx,
                dcp_phys,
                dcp_log,
                n_local_1,
                prefix_1,
                n_valid_1,
            )  # [max_blocks + 1, T, TOPK] bf16
            local_top_s = sc_pack[0]
            all_sc = sc_pack[1:]
            all_top_s = self._in_host_all_gather(local_top_s)
            q_all = self._in_host_all_gather(q_local).reshape(
                T, self.lanes * h_heads, 576
            )
            pkt = self._mla_dcp_attend_op(
                q_all[:, :, :512].contiguous(),
                q_all[:, :, 512:].contiguous(),
                all_top_s.contiguous(),
                all_sc.contiguous(),
                mla_cache,
                dcp_phys,
                dcp_log,
                n_local_1,
                prefix_1,
                n_valid_1,
            )  # [T, lanes * h_heads, 514] f32
            send_t = (
                pkt.reshape(T, self.lanes, h_heads, 514)
                .transpose(0, 1)
                .contiguous()
                .reshape(self.lanes * T, h_heads * 514)
            )
            split = [T] * self.lanes
            recv_t = all_to_all_single(send_t, split, split, group=self._host_group)
            got = recv_t.reshape(self.lanes, T, h_heads, 514).transpose(0, 1)
            accs = got[:, :, :, :512]
            ms = got[:, :, :, 512:513]
            ls = got[:, :, :, 513:514]
            m_max = ms.amax(dim=1, keepdim=True)
            m_safe = torch.where(m_max > -1e20, m_max, torch.zeros_like(m_max))
            w = torch.where(
                ms > -1e20, torch.exp(ms - m_safe), torch.zeros_like(ms)
            )
            attn_lat = (
                (w * accs).sum(dim=1) / (w * ls).sum(dim=1).clamp(min=1e-30)
            ).to(torch.bfloat16)
        else:
            sc_pack = self._mla_dcp_score_op(
                idx_q.contiguous(),
                idx_w.contiguous(),
                mla_idx,
                dcp_phys,
                dcp_log,
                n_local_1,
                prefix_1,
                n_valid_1,
            )  # [max_blocks + 1, T, TOPK] bf16
            local_top_s = sc_pack[0]
            all_sc = sc_pack[1:]
            in_host_top_s = self._in_host_all_gather(local_top_s)
            host_top_s = self._mla_dcp_topk_op(in_host_top_s.contiguous())
            all_top_s = self._cross_host_all_gather(host_top_s)
            q_all = self._tp_all_gather(q_local).reshape(
                T, self.world * h_heads, 576
            )
            pkt = self._mla_dcp_attend_op(
                q_all[:, :, :512].contiguous(),
                q_all[:, :, 512:].contiguous(),
                all_top_s.contiguous(),
                all_sc.contiguous(),
                mla_cache,
                dcp_phys,
                dcp_log,
                n_local_1,
                prefix_1,
                n_valid_1,
            )  # [T, world * h_heads, 514] f32
            o_loc = (
                pkt[:, :, :512] / pkt[:, :, 513:514].clamp(min=1e-30)
            ).to(torch.bfloat16)
            ml_loc = pkt[:, :, 512:514]
            split = [T] * self.world
            send_o = (
                o_loc.reshape(T, self.world, h_heads, 512)
                .transpose(0, 1)
                .contiguous()
                .reshape(self.world * T, h_heads * 512)
            )
            send_ml = (
                ml_loc.reshape(T, self.world, h_heads, 2)
                .transpose(0, 1)
                .contiguous()
                .reshape(self.world * T, h_heads * 2)
            )
            recv_o = all_to_all_single(send_o, split, split, group=self._world_group)
            recv_ml = all_to_all_single(send_ml, split, split, group=self._world_group)
            o_got = recv_o.reshape(self.world, T, h_heads, 512).transpose(0, 1)
            ml_got = recv_ml.reshape(self.world, T, h_heads, 2).transpose(0, 1)
            ms = ml_got[:, :, :, 0:1]
            ls = ml_got[:, :, :, 1:2]
            m_max = ms.amax(dim=1, keepdim=True)
            m_safe = torch.where(m_max > -1e20, m_max, torch.zeros_like(m_max))
            w = torch.where(
                ms > -1e20, torch.exp(ms - m_safe), torch.zeros_like(ms)
            )
            wl = w * ls
            attn_lat = (
                (wl * o_got.float()).sum(dim=1) / wl.sum(dim=1).clamp(min=1e-30)
            ).to(torch.bfloat16)

        o = torch.einsum("thk,hkd->thd", attn_lat, wvc).to(torch.bfloat16)
        o = (o.reshape(T, hd).float() * torch.sigmoid(g_proj.float())).to(
            torch.bfloat16
        )
        oproj = _sel(self.rt.weights["mla_oproj"], j_idx)
        oproj_s = (
            _sel(self.rt.weights["mla_oproj_s"], j_idx)
            if "mla_oproj_s" in self.rt.weights
            else None
        )
        if use_sp_rs:
            if self._use_striped_sp and T > 2048:
                n_blocks = T // 2048
                o = (
                    o.reshape(n_blocks, self.world, 64, hd)
                    .transpose(0, 1)
                    .reshape(T, hd)
                    .contiguous()
                )
            return self._oproj_reduce_scatter(o, oproj, oproj_s)
        return self._oproj_partial(o, oproj, oproj_s)

    def _mla_block_dcp(
        self,
        h: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys: torch.Tensor,
        dcp_log: torch.Tensor,
        n_local_1: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed = _aggregate_fixed(h, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in = _rmsnorm(mixed, n2, eps)
        attn_partial = self._mla_dcp_core(
            a_in,
            lv,
            j_idx,
            mla_cache,
            mla_idx,
            p_slot,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            dcp_phys,
            dcp_log,
            n_local_1,
            prefix_1,
            n_valid_1,
        )
        attn = self._tp_all_reduce(attn_partial)
        p2 = torch.where(
            write_flag > 0.5, attn, (h.float() + attn.float()).to(torch.bfloat16)
        )
        return mixed, p2

    def _mla_block_dcp_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys: torch.Tensor,
        dcp_log: torch.Tensor,
        n_local_1: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed_local = _aggregate_fixed(h_local, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in_local = _rmsnorm(mixed_local, n2, eps)
        if self.dense_fp8 and a_in_local.shape[0] % 128 == 0:
            a_in, a_in_s = self._sp_ag_fp8(a_in_local)
        else:
            a_in, a_in_s = self._sp_ag_any(a_in_local), None
        if self._use_striped_sp and a_in_local.shape[0] > 64:
            T_full = a_in.shape[0]
            n_blocks = T_full // 2048
            a_in = (
                a_in.reshape(self.world, n_blocks, 64, self.hidden)
                .transpose(0, 1)
                .reshape(T_full, self.hidden)
                .contiguous()
            )
            if a_in_s is not None:
                a_in_s = (
                    a_in_s.reshape(self.world, n_blocks, 64, 1)
                    .transpose(0, 1)
                    .reshape(T_full, 1)
                    .contiguous()
                )
        attn_local = self._mla_dcp_core(
            a_in,
            lv,
            j_idx,
            mla_cache,
            mla_idx,
            p_slot,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            dcp_phys,
            dcp_log,
            n_local_1,
            prefix_1,
            n_valid_1,
            a_in_s=a_in_s,
            use_sp_rs=True,
        )
        p2_local = torch.where(
            write_flag > 0.5,
            attn_local,
            (h_local.float() + attn_local.float()).to(torch.bfloat16),
        )
        return mixed_local, p2_local

    def _moe_block(
        self,
        p2: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        m_idx: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n3, n4, n5 = self._norm_l(lv, 3), self._norm_l(lv, 4), self._norm_l(lv, 5)
        m_in = _rmsnorm(
            _aggregate_fixed(p2, bank, bank_inv, bank_mask, n3, n4, eps), n5, eps
        )
        rw = _sel(self.rt.weights["router"], m_idx)
        rw_s = (
            _sel(self.rt.weights["router_s"], m_idx)
            if "router_s" in self.rt.weights
            else None
        )
        r_half = torch.sigmoid(_mm(m_in, rw, rw_s).float()).to(torch.bfloat16)
        r_host = self._in_host_all_gather(r_half)
        rp, rc = self.rp, self.rc
        full_scores = torch.cat(
            [r_host[:, :rp], r_host[:, rp : 2 * rp]], dim=-1
        ).float()
        choice = full_scores + self._vec_l(lv, "router_bias").float()
        _, topk_col = torch.topk(choice, k=self.top_k, dim=-1)
        topk_w = torch.gather(full_scores, -1, topk_col)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_ids = torch.where(topk_col < rp, topk_col, topk_col - rp + rc).to(
            torch.int32
        )
        ld = _sel(self.rt.weights["latent_down"], m_idx)
        ld_s = (
            _sel(self.rt.weights["latent_down_s"], m_idx)
            if "latent_down_s" in self.rt.weights
            else None
        )
        lat_part = _mm(m_in, ld, ld_s)
        latent = self._tp_all_gather(lat_part)[:, : self.latent].contiguous()

        sgu = _sel(self.rt.weights["shared_gu"], m_idx)
        sgu_s = (
            _sel(self.rt.weights["shared_gu_s"], m_idx)
            if "shared_gu_s" in self.rt.weights
            else None
        )
        sdn = _sel(self.rt.weights["shared_down"], m_idx)
        sdn_s = (
            _sel(self.rt.weights["shared_down_s"], m_idx)
            if "shared_down_s" in self.rt.weights
            else None
        )
        s_act = _situ_and_mul(
            _mm(m_in, sgu, sgu_s),
            beta=self.situ_beta,
            linear_beta=self.situ_linear_beta,
        )
        shared_partial = _mm(s_act, sdn, sdn_s)

        egu_s = _sel(self.rt.weights["expert_gu_scale"], m_idx)
        if self.gu_k_blocks:
            egu_s = egu_s[:, : self.gu_k_blocks, :]
        egu_s = egu_s.unsqueeze(2)
        edn_s = _sel(self.rt.weights["expert_down_scale"], m_idx)[
            :, : self.k_blocks, :
        ].unsqueeze(2)
        routed_local = self._fused_moe_call(
            hidden_states=latent,
            w1=self.rt.weights["expert_gu"],
            w2=self.rt.weights["expert_down"],
            topk_weights=topk_w,
            topk_ids=topk_ids,
            topk=self.top_k,
            activation=self.situ_act,
            w1_scale=egu_s,
            w2_scale=edn_s,
            global_num_experts=self.num_experts,
            expert_group_offset=self.expert_group_offset,
            rhs_group_offset_tensor=m_idx,
            local_num_experts=self.local_experts,
        )
        routed = self._tp_all_reduce(routed_local)
        routed_n = _rmsnorm(routed, self._vec_l(lv, "latent_norm"), eps)
        lup = _sel(self.rt.weights["latent_up"], m_idx)
        lup_s = (
            _sel(self.rt.weights["latent_up_s"], m_idx)
            if "latent_up_s" in self.rt.weights
            else None
        )
        up_full = self._in_host_all_gather(_mm(routed_n, lup, lup_s))
        shared_full = self._tp_all_reduce(shared_partial)
        mlp_out = (up_full.float() + shared_full.float()).to(torch.bfloat16)
        return (p2.float() + mlp_out.float()).to(torch.bfloat16)

    def _moe_block_sp(
        self,
        p2_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        m_idx: torch.Tensor,
    ) -> torch.Tensor:
        T_s, H = p2_local.shape
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n3, n4, n5 = self._norm_l(lv, 3), self._norm_l(lv, 4), self._norm_l(lv, 5)
        m_in_local = _rmsnorm(
            _aggregate_fixed(p2_local, bank, bank_inv, bank_mask, n3, n4, eps),
            n5,
            eps,
        )
        T_total = T_s * self.world
        if self._fused_moe_ops and (
            T_total in self._fused_moe_ops
            or (T_total == 16384 and 8192 in self._fused_moe_ops)
        ):
            pf = self._pf_moe_weights
            w = self.rt.weights
            if T_total in self._fused_moe_ops:
                return self._fused_moe_ops[T_total](
                    m_in_local.contiguous(),
                    p2_local.contiguous(),
                    pf["router"],
                    pf["router_bias"],
                    pf["latent_down"],
                    pf["shared_gu"],
                    pf["shared_down"],
                    w["expert_gu"],
                    pf["gu_scale"],
                    w["expert_down"],
                    pf["dn_scale"],
                    pf["latent_norm"],
                    pf["latent_up"],
                    m_idx,
                )
            op8 = self._fused_moe_ops[8192]
            half = T_s // 2
            o0 = op8(
                m_in_local[:half].contiguous(),
                p2_local[:half].contiguous(),
                pf["router"],
                pf["router_bias"],
                pf["latent_down"],
                pf["shared_gu"],
                pf["shared_down"],
                w["expert_gu"],
                pf["gu_scale"],
                w["expert_down"],
                pf["dn_scale"],
                pf["latent_norm"],
                pf["latent_up"],
                m_idx,
            )
            o1 = op8(
                m_in_local[half:].contiguous(),
                p2_local[half:].contiguous(),
                pf["router"],
                pf["router_bias"],
                pf["latent_down"],
                pf["shared_gu"],
                pf["shared_down"],
                w["expert_gu"],
                pf["gu_scale"],
                w["expert_down"],
                pf["dn_scale"],
                pf["latent_norm"],
                pf["latent_up"],
                m_idx,
            )
            return torch.cat([o0, o1], dim=0)
        use_fp8_in = self.dense_fp8 and m_in_local.shape[0] % 128 == 0
        if use_fp8_in:
            m_in_full, m_in_s = self._sp_ag_fp8(m_in_local)
        else:
            m_in_full, m_in_s = self._sp_ag(m_in_local), None

        rw = _sel(self.rt.weights["router"], m_idx)
        rw_s = (
            _sel(self.rt.weights["router_s"], m_idx)
            if "router_s" in self.rt.weights
            else None
        )
        r_raw = (
            self._mm_fp8(m_in_full, m_in_s, rw, rw_s)
            if (use_fp8_in and rw_s is not None)
            else _mm(m_in_full, rw, rw_s)
        )
        r_half = torch.sigmoid(r_raw.float()).to(torch.bfloat16)
        rp, rc = self.rp, self.rc
        if self._pair_group is not None:
            from torch.distributed._functional_collectives import all_gather_tensor

            r_pair = all_gather_tensor(
                r_half.contiguous(), gather_dim=0, group=self._pair_group
            ).reshape(2, T_s * self.world, rp)
            full_scores = torch.cat([r_pair[0], r_pair[1]], dim=-1).float()
        else:
            r_host = self._in_host_all_gather(r_half)
            full_scores = torch.cat(
                [r_host[:, :rp], r_host[:, rp : 2 * rp]], dim=-1
            ).float()
        if self._sp_ag_topk is not None:
            fs_loc = (
                full_scores.reshape(self.world, T_s, 2 * rp)
                .index_select(0, self._rank_t)
                .squeeze(0)
            )
            choice_loc = fs_loc + self._vec_l(lv, "router_bias").float()
            _, topk_col_loc = torch.topk(choice_loc, k=self.top_k, dim=-1)
            topk_w_loc = torch.gather(fs_loc, -1, topk_col_loc)
            topk_w_loc = topk_w_loc / (topk_w_loc.sum(dim=-1, keepdim=True) + 1e-20)
            topk_ids_loc = torch.where(
                topk_col_loc < rp, topk_col_loc, topk_col_loc - rp + rc
            ).to(torch.int32)
            topk_w, topk_ids = self._sp_ag_topk(
                topk_w_loc.contiguous(), topk_ids_loc.contiguous()
            )
        else:
            choice = full_scores + self._vec_l(lv, "router_bias").float()
            _, topk_col = torch.topk(choice, k=self.top_k, dim=-1)
            topk_w = torch.gather(full_scores, -1, topk_col)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            topk_ids = torch.where(topk_col < rp, topk_col, topk_col - rp + rc).to(
                torch.int32
            )
        ld = _sel(self.rt.weights["latent_down"], m_idx)
        ld_s = (
            _sel(self.rt.weights["latent_down_s"], m_idx)
            if "latent_down_s" in self.rt.weights
            else None
        )
        lat_part = (
            self._mm_fp8(m_in_full, m_in_s, ld, ld_s)
            if (use_fp8_in and ld_s is not None)
            else _mm(m_in_full, ld, ld_s)
        )
        if lat_part.shape[1] % 64 == 0 and lat_part.shape[0] % 128 == 0:
            if self._use_lat_ag_fp8 and lat_part.shape[1] % 128 == 0:
                T_lat, C_lat = lat_part.shape
                s_loc = (
                    lat_part.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
                ).float()
                q_t = (
                    (lat_part.float() / s_loc)
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .transpose(0, 1)
                    .contiguous()
                )
                q_full_t = self._sp_ag(q_t)
                s_full = self._tp_all_gather_fn(
                    s_loc.transpose(0, 1).contiguous(), dim=0
                )
                latent = (
                    (
                        q_full_t.reshape(self.world, C_lat, T_lat).to(torch.bfloat16)
                        * s_full.unsqueeze(1).to(torch.bfloat16)
                    )
                    .reshape(self.world * C_lat, T_lat)[: self.latent, :]
                    .transpose(0, 1)
                    .contiguous()
                )
            else:
                latent = (
                    self._sp_ag(lat_part.transpose(0, 1).contiguous())
                    .transpose(0, 1)[:, : self.latent]
                    .contiguous()
                )
        else:
            latent = self._tp_all_gather(lat_part)[:, : self.latent].contiguous()

        sgu = _sel(self.rt.weights["shared_gu"], m_idx)
        sgu_s = (
            _sel(self.rt.weights["shared_gu_s"], m_idx)
            if "shared_gu_s" in self.rt.weights
            else None
        )
        sdn = _sel(self.rt.weights["shared_down"], m_idx)
        sdn_s = (
            _sel(self.rt.weights["shared_down_s"], m_idx)
            if "shared_down_s" in self.rt.weights
            else None
        )
        s_act = _situ_and_mul(
            self._mm_fp8(m_in_full, m_in_s, sgu, sgu_s)
            if (use_fp8_in and sgu_s is not None)
            else _mm(m_in_full, sgu, sgu_s),
            beta=self.situ_beta,
            linear_beta=self.situ_linear_beta,
        )
        shared_partial = _mm(s_act, sdn, sdn_s)

        egu_s = _sel(self.rt.weights["expert_gu_scale"], m_idx)
        if self.gu_k_blocks:
            egu_s = egu_s[:, : self.gu_k_blocks, :]
        egu_s = egu_s.unsqueeze(2)
        edn_s = _sel(self.rt.weights["expert_down_scale"], m_idx)[
            :, : self.k_blocks, :
        ].unsqueeze(2)
        routed_partial = self._fused_moe_call(
            hidden_states=latent,
            w1=self.rt.weights["expert_gu"],
            w2=self.rt.weights["expert_down"],
            topk_weights=topk_w,
            topk_ids=topk_ids,
            topk=self.top_k,
            activation=self.situ_act,
            w1_scale=egu_s,
            w2_scale=edn_s,
            global_num_experts=self.num_experts,
            expert_group_offset=self.expert_group_offset,
            rhs_group_offset_tensor=m_idx,
            local_num_experts=self.local_experts,
        )
        routed_local, shared_local = self._sp_rs_pair(
            routed_partial, shared_partial.to(routed_partial.dtype)
        )
        routed_n_local = _rmsnorm(
            routed_local, self._vec_l(lv, "latent_norm"), eps
        )
        lup = _sel(self.rt.weights["latent_up"], m_idx)
        lup_s = (
            _sel(self.rt.weights["latent_up_s"], m_idx)
            if "latent_up_s" in self.rt.weights
            else None
        )
        if self.lanes > 1 and self._host_group is not None:
            from torch.distributed._functional_collectives import (
                all_gather_tensor,
                all_to_all_single,
            )

            routed_n_host = all_gather_tensor(
                routed_n_local.contiguous(), gather_dim=0, group=self._host_group
            )  # [lanes * T_s, latent]
            up_part = self._mm_dyn_fp8(routed_n_host, lup, lup_s)  # [lanes * T_s, H // lanes]
            split = [T_s] * self.lanes
            up_recv = all_to_all_single(
                up_part.contiguous(), split, split, group=self._host_group
            )  # [lanes * T_s, H // lanes]
            up_local = (
                up_recv.reshape(self.lanes, T_s, -1).transpose(0, 1).reshape(T_s, H)
            )
        else:
            up_local = _mm(routed_n_local, lup, lup_s)
        mlp_out_local = (up_local.float() + shared_local.float()).to(torch.bfloat16)
        return (p2_local.float() + mlp_out_local.float()).to(torch.bfloat16)

    def _kda_moe_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        k_idx: torch.Tensor,
        m_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        read_offsets: Optional[torch.Tensor],
        lin_op,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mixed_local, p2_local = self._kda_block_sp(
            h_local,
            bank,
            bank_inv,
            bank_mask,
            l_idx,
            k_idx,
            conv_state,
            rec_state,
            query_start_loc,
            state_rows,
            distribution,
            seq_lens,
            track_indices,
            track_end,
            read_offsets,
            lin_op,
            write_flag,
        )
        h_out = self._moe_block_sp(
            p2_local, bank, bank_inv, bank_mask, l_idx, m_idx
        )
        return mixed_local, h_out

    def _agg_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
    ) -> torch.Tensor:
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1 = self._norm_l(lv, 0), self._norm_l(lv, 1)
        return _aggregate_fixed(h_local, bank, bank_inv, bank_mask, n0, n1, self.rms_eps)

    def _fused_kda_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        active_1: torch.Tensor,
        k_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        state_rows: torch.Tensor,
        read_offsets: Optional[torch.Tensor],
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        n_valid_1: torch.Tensor,
    ) -> torch.Tensor:
        T_s = h_local.shape[0]
        T_total = T_s * self.world
        pf = self._pf_kda_weights
        folded = _sel(pf["k_folded"], k_idx).contiguous()
        norm = _sel(pf["k_attn_norm"], k_idx).contiguous()

        src_slot_1 = (
            (state_rows[:1] + read_offsets[:1])
            if read_offsets is not None
            else state_rows[:1]
        ).to(torch.int64)
        rec_in = rec_state.index_select(0, src_slot_1).contiguous()
        hist_in = (
            conv_state.index_select(0, src_slot_1)
            .reshape(1, 3, 3, self.h_heads, 128)
            .to(torch.bfloat16)
            .contiguous()
        )
        zero = torch.zeros((), device=h_local.device, dtype=torch.int32)
        if track_end is not None:
            te = track_end[0].to(torch.int32)
        else:
            te = torch.full((), -1, device=h_local.device, dtype=torch.int32)

        if T_total in self._fused_kda_ops:
            op = self._fused_kda_ops[T_total]
            ckpt_pos = torch.where(te >= 0, te, zero)
            seg = torch.stack([zero, n_valid_1[0].to(torch.int32), ckpt_pos])
            p2_local, new_rec, new_hist, rec_at, hist_at = op(
                h_local.contiguous(),
                bank.contiguous(),
                folded,
                norm,
                pf["k_gate"],
                pf["k_fb"],
                pf["k_projection"],
                pf["k_conv"],
                pf["k_a_log"],
                pf["k_dt"],
                pf["k_norm"],
                pf["k_o"],
                rec_in,
                hist_in,
                active_1,
                n_valid_1,
                k_idx,
                seg,
            )
        else:
            op8 = self._fused_kda_ops[8192]
            half = T_s // 2
            nv = n_valid_1[0].to(torch.int32)
            len0 = nv.clamp(min=0, max=8192)
            ckpt0 = torch.where((te >= 0) & (te <= 8192), te, zero)
            seg0 = torch.stack([zero, len0, ckpt0])
            p2_0, rec_mid, hist_mid, rec_at0, hist_at0 = op8(
                h_local[:half].contiguous(),
                bank[:, :half].contiguous(),
                folded,
                norm,
                pf["k_gate"],
                pf["k_fb"],
                pf["k_projection"],
                pf["k_conv"],
                pf["k_a_log"],
                pf["k_dt"],
                pf["k_norm"],
                pf["k_o"],
                rec_in,
                hist_in,
                active_1,
                len0.reshape(1),
                k_idx,
                seg0,
            )
            len1 = (nv - 8192).clamp(min=0, max=8192)
            ckpt1 = torch.where(te > 8192, te - 8192, zero)
            seg1 = torch.stack([zero, len1, ckpt1])
            p2_1, new_rec, new_hist, rec_at1, hist_at1 = op8(
                h_local[half:].contiguous(),
                bank[:, half:].contiguous(),
                folded,
                norm,
                pf["k_gate"],
                pf["k_fb"],
                pf["k_projection"],
                pf["k_conv"],
                pf["k_a_log"],
                pf["k_dt"],
                pf["k_norm"],
                pf["k_o"],
                rec_mid,
                hist_mid,
                active_1,
                len1.reshape(1),
                k_idx,
                seg1,
            )
            p2_local = torch.cat([p2_0, p2_1], dim=0)
            in_second = te > 8192
            rec_at = torch.where(in_second, rec_at1, rec_at0)
            hist_at = torch.where(in_second, hist_at1, hist_at0)

        rec_state.index_copy_(0, src_slot_1, new_rec)
        conv_state.index_copy_(
            0,
            src_slot_1,
            new_hist.reshape((1,) + conv_state.shape[1:]).to(conv_state.dtype),
        )
        if track_indices is not None and track_end is not None:
            t_slot_1 = track_indices[:1].clamp(min=0).to(torch.int64)
            do_track = te >= 0
            old_rec = rec_state.index_select(0, t_slot_1)
            old_conv = conv_state.index_select(0, t_slot_1)
            rec_state.index_copy_(
                0, t_slot_1, torch.where(do_track, rec_at, old_rec)
            )
            conv_state.index_copy_(
                0,
                t_slot_1,
                torch.where(
                    do_track,
                    hist_at.reshape((1,) + conv_state.shape[1:]).to(conv_state.dtype),
                    old_conv,
                ),
            )
        return p2_local

    def _fused_kda_moe_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        active_1: torch.Tensor,
        l_idx: torch.Tensor,
        k_idx: torch.Tensor,
        m_idx: torch.Tensor,
        conv_state: torch.Tensor,
        rec_state: torch.Tensor,
        state_rows: torch.Tensor,
        read_offsets: Optional[torch.Tensor],
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        n_valid_1: torch.Tensor,
    ) -> torch.Tensor:
        p2_local = self._fused_kda_block_sp(
            h_local,
            bank,
            active_1,
            k_idx,
            conv_state,
            rec_state,
            state_rows,
            read_offsets,
            track_indices,
            track_end,
            n_valid_1,
        )
        return self._moe_block_sp(
            p2_local, bank, bank_inv, bank_mask, l_idx, m_idx
        )

    def _kda_moe_3x_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l0: torch.Tensor,
        k0: torch.Tensor,
        m0: torch.Tensor,
        c0: torch.Tensor,
        r0: torch.Tensor,
        l1: torch.Tensor,
        k1: torch.Tensor,
        m1: torch.Tensor,
        c1: torch.Tensor,
        r1: torch.Tensor,
        l2: torch.Tensor,
        k2: torch.Tensor,
        m2: torch.Tensor,
        c2: torch.Tensor,
        r2: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_rows: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_end: Optional[torch.Tensor],
        read_offsets: Optional[torch.Tensor],
        lin_op,
        write_flag: torch.Tensor,
    ) -> torch.Tensor:
        for li, ki, mi, ci, ri in (
            (l0, k0, m0, c0, r0),
            (l1, k1, m1, c1, r1),
            (l2, k2, m2, c2, r2),
        ):
            _, h_local = self._kda_moe_block_sp(
                h_local,
                bank,
                bank_inv,
                bank_mask,
                li,
                ki,
                mi,
                ci,
                ri,
                query_start_loc,
                state_rows,
                distribution,
                seq_lens,
                track_indices,
                track_end,
                read_offsets,
                lin_op,
                write_flag,
            )
        return h_local

    def _mla_dcp_moe_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        m_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys: torch.Tensor,
        dcp_log: torch.Tensor,
        n_local_1: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mixed_local, p2_local = self._mla_block_dcp_sp(
            h_local,
            bank,
            bank_inv,
            bank_mask,
            l_idx,
            j_idx,
            mla_cache,
            mla_idx,
            p_slot,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            dcp_phys,
            dcp_log,
            n_local_1,
            prefix_1,
            n_valid_1,
            write_flag,
        )
        h_out = self._moe_block_sp(
            p2_local, bank, bank_inv, bank_mask, l_idx, m_idx
        )
        return mixed_local, h_out

    def _mla_moe_block_sp(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        m_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_idx: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        pages: torch.Tensor,
        prefix_1: torch.Tensor,
        n_valid_1: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mixed_local, p2_local = self._mla_block_sp(
            h_local,
            bank,
            bank_inv,
            bank_mask,
            l_idx,
            j_idx,
            mla_cache,
            mla_idx,
            p_idx,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            pages,
            prefix_1,
            n_valid_1,
            write_flag,
        )
        h_out = self._moe_block_sp(
            p2_local, bank, bank_inv, bank_mask, l_idx, m_idx
        )
        return mixed_local, h_out

    def _sp_ag_block(self, x_local: torch.Tensor) -> torch.Tensor:
        return self._sp_ag_any(x_local.contiguous())

    def _dense0_block_sp(
        self,
        p2_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
    ) -> torch.Tensor:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n3, n4, n5 = self._norm_l(lv, 3), self._norm_l(lv, 4), self._norm_l(lv, 5)
        m_in_local = _rmsnorm(
            _aggregate_fixed(p2_local, bank, bank_inv, bank_mask, n3, n4, eps),
            n5,
            eps,
        )
        m_in_full = self._sp_ag_any(m_in_local)
        dgu, dgu_s = self._w("dense_gu")
        ddn, ddn_s = self._w("dense_down")
        act = _situ_and_mul(
            _mm(m_in_full, dgu, dgu_s),
            beta=self.situ_beta,
            linear_beta=self.situ_linear_beta,
        )
        mlp_out_local = self._sp_rs_any(_mm(act, ddn, ddn_s))
        return (p2_local.float() + mlp_out_local.float()).to(torch.bfloat16)

    def _oproj_partial(
        self, y: torch.Tensor, oproj: torch.Tensor, oproj_s: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if not self.pair_oproj:
            return _mm(y, oproj, oproj_s)
        T, hd = y.shape
        if self._pair_group is not None:
            from torch.distributed._functional_collectives import all_gather_tensor

            g = all_gather_tensor(
                y.contiguous(), gather_dim=0, group=self._pair_group
            ).reshape(2, T, hd)
            y_pair = (
                torch.cat([g[0], g[1]], dim=-1)
                if (self.rank & 1) == 0
                else torch.cat([g[1], g[0]], dim=-1)
            )
        else:
            y_host = self._in_host_all_gather(y)
            peer = self.lane ^ 1
            y_pair = torch.cat(
                [
                    y_host[:, self.lane * hd : (self.lane + 1) * hd],
                    y_host[:, peer * hd : (peer + 1) * hd],
                ],
                dim=-1,
            )
        part = _mm(y_pair, oproj, oproj_s)
        zeros = torch.zeros_like(part)
        return (
            torch.cat([part, zeros], dim=-1)
            if (self.rank & 1) == 0
            else torch.cat([zeros, part], dim=-1)
        )

    def _oproj_w(
        self, y: torch.Tensor, oproj: torch.Tensor, oproj_s: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return self._tp_all_reduce(self._oproj_partial(y, oproj, oproj_s))

    def forward(
        self,
        *,
        x0: torch.Tensor,  # [T, H] bf16 (bucketed)
        pages: torch.Tensor,  # [padded_pages] int32
        prefix: torch.Tensor,  # scalar int32
        n_valid: torch.Tensor,  # scalar int32
        lin,  # linear_attn_backend (TpuKDAAttnBackend)
        kv_pool,
        captures: tuple[int, ...],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        T, H = x0.shape
        h_heads = self.h_heads
        eps = self.rms_eps
        layer_vec = self.rt.weights["layer_vec"]
        final_w = self.rt.weights["final_w"]
        mla_set = self.mla_set
        kda_map = self.kda_map
        mla_map = self.mla_map
        cap_set = set(captures)
        cap_dict: dict[int, torch.Tensor] = {}

        tok_idx = torch.arange(T, device=x0.device, dtype=torch.int32)
        valid_tok = tok_idx < n_valid
        pos = prefix + tok_idx
        p_idx = pages[(pos // 128).clamp(min=0, max=pages.shape[0] - 1)]
        p_idx = torch.where(valid_tok, p_idx, torch.zeros_like(p_idx))
        off = pos % 128
        mla_row = off // 2
        mla_slot = off % 2
        idx_row = off // 4
        idx_slot = off % 4
        prefix_1 = prefix.reshape(1)
        n_valid_1 = n_valid.reshape(1)
        dcp = self.dcp_lanes
        if dcp > 1:
            from sglang_tpu.megakernels.k3_megakernel.ops import _build_dcp_tables

            owner = self.rank % dcp
            owned_tok = valid_tok & ((p_idx % dcp) == owner)
            p_slot = torch.where(
                owned_tok,
                p_idx // dcp,
                torch.full_like(p_idx, self.rt._dummy_local_slot),
            )
            dcp_phys, dcp_log, n_local = _build_dcp_tables(
                pages, prefix + n_valid, owner, dcp, self.rt.dcp_p_loc
            )
            n_local_1 = n_local.reshape(1)
        else:
            p_slot = p_idx
            dcp_phys = dcp_log = n_local_1 = None

        import os

        use_sp = (
            os.environ.get("SGLANG_TPU_K3_MK_PREFILL_SP", "1") == "1"
            and self._sp_ag is not None
            and T >= 512
            and T % (16 * self.world) == 0
        )

        state_rows, read_offsets = lin._state_rows()
        use_fused_kda = (
            use_sp
            and self._use_striped_sp
            and (T in self._fused_kda_ops or (T == 16384 and 8192 in self._fused_kda_ops))
        )
        if use_sp:
            T_s = T // self.world
            # .clone() guarantees storage_offset() == 0 on all ranks (rank 0 vs rank > 0).
            if use_fused_kda and T > 2048:
                n_blocks = T // 2048
                h = (
                    x0.reshape(n_blocks, self.world, 64, H)[:, self.rank, :, :]
                    .reshape(T_s, H)
                    .to(torch.bfloat16)
                    .clone()
                )
            else:
                h = (
                    x0[self.rank * T_s : (self.rank + 1) * T_s]
                    .to(torch.bfloat16)
                    .clone()
                )
            bank = torch.zeros((8, T_s, H), device=x0.device, dtype=torch.bfloat16)
            bank_inv = torch.ones((8, T_s, 1), device=x0.device, dtype=torch.float32)
            kda_fn = self._compiled_kda_sp
            mla_fn = self._compiled_mla_sp
            moe_fn = self._compiled_moe_sp
        else:
            h = x0.to(torch.bfloat16)
            bank = torch.zeros((8, T, H), device=x0.device, dtype=torch.bfloat16)
            bank_inv = torch.ones((8, T, 1), device=x0.device, dtype=torch.float32)
            kda_fn = self._compiled_kda
            mla_fn = self._compiled_mla
            moe_fn = self._compiled_moe
        nvb = 0
        flag_one = self._flag_one
        flag_zero = self._flag_zero
        idx_t = self._idx_tensors
        k_idx_t = self._k_idx_tensors
        j_idx_t = self._j_idx_tensors
        m_idx_t = self._m_idx_tensors
        bmasks = self._bank_masks

        skip_until = 0
        for l in range(self.num_layers):
            if l < skip_until:
                continue
            write_bank = (l % self.block_size) == 0
            wflag = flag_one if write_bank else flag_zero
            l_idx = idx_t[l]
            bank_mask = bmasks[nvb]

            # Single-layer fused Attn+MoE path for SP layers (3x KDA fusion was +0.2ms slower).
            if False and use_sp and l > 0 and l + 2 < self.num_layers:
                lc0 = lin._layer_state(l)
                lc1 = lin._layer_state(l + 1)
                lc2 = lin._layer_state(l + 2)
                h = self._compiled_kda_moe_3x_sp(
                    h,
                    bank,
                    bank_inv,
                    bank_mask,
                    idx_t[l],
                    k_idx_t[kda_map[l]],
                    m_idx_t[l - 1],
                    lc0.conv[0],
                    lc0.temporal,
                    idx_t[l + 1],
                    k_idx_t[kda_map[l + 1]],
                    m_idx_t[l],
                    lc1.conv[0],
                    lc1.temporal,
                    idx_t[l + 2],
                    k_idx_t[kda_map[l + 2]],
                    m_idx_t[l + 1],
                    lc2.conv[0],
                    lc2.temporal,
                    lin._query_start_loc,
                    state_rows,
                    lin._distribution,
                    lin._seq_lens,
                    lin._track_indices,
                    lin._track_end,
                    read_offsets,
                    lin._op,
                    flag_zero,
                )
                skip_until = l + 3
                continue

            # Fast fused Attn+MoE path for SP layers without bank write (85/92 MoE layers).
            if use_sp and l > 0 and not write_bank:
                m = l - 1
                m_idx = m_idx_t[m]
                if l in mla_set:
                    j = mla_map[l]
                    j_idx = j_idx_t[j]
                    mla_cache = (
                        self.rt.own_pools[f"mla_cache_{j}"]
                        if self.rt.own_pools
                        else kv_pool.get_fused_kv_buffer(l)
                    )
                    mla_idx = self.rt.own_pools[f"mla_idx_{j}"]
                    if dcp > 1:
                        mixed, h = self._compiled_mla_moe_sp(
                            h,
                            bank,
                            bank_inv,
                            bank_mask,
                            l_idx,
                            j_idx,
                            m_idx,
                            mla_cache,
                            mla_idx,
                            p_slot,
                            mla_row,
                            mla_slot,
                            idx_row,
                            idx_slot,
                            off,
                            dcp_phys,
                            dcp_log,
                            n_local_1,
                            prefix_1,
                            n_valid_1,
                            wflag,
                        )
                    else:
                        mixed, h = self._compiled_mla_moe_sp(
                            h,
                            bank,
                            bank_inv,
                            bank_mask,
                            l_idx,
                            j_idx,
                            m_idx,
                            mla_cache,
                            mla_idx,
                            p_idx,
                            mla_row,
                            mla_slot,
                            idx_row,
                            idx_slot,
                            off,
                            pages,
                            prefix_1,
                            n_valid_1,
                            wflag,
                        )
                else:
                    k = kda_map[l]
                    k_idx = k_idx_t[k]
                    layer_cache = lin._layer_state(l)
                    if use_fused_kda:
                        if (l - 1) in cap_set:
                            cap_dict[l - 1] = self._compiled_agg_sp(
                                h, bank, bank_inv, bank_mask, l_idx
                            )
                        h = self._compiled_fused_kda_moe_sp(
                            h,
                            bank,
                            bank_inv,
                            bank_mask,
                            self._active_tensors[nvb],
                            l_idx,
                            k_idx,
                            m_idx,
                            layer_cache.conv[0],
                            layer_cache.temporal,
                            state_rows,
                            read_offsets,
                            lin._track_indices,
                            lin._track_end,
                            n_valid_1,
                        )
                        continue
                    mixed, h = self._compiled_kda_moe_sp(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        k_idx,
                        m_idx,
                        layer_cache.conv[0],
                        layer_cache.temporal,
                        lin._query_start_loc,
                        state_rows,
                        lin._distribution,
                        lin._seq_lens,
                        lin._track_indices,
                        lin._track_end,
                        read_offsets,
                        lin._op,
                        wflag,
                    )
                if (l - 1) in cap_set:
                    cap_dict[l - 1] = mixed
                continue

            if l in mla_set:
                j = mla_map[l]
                j_idx = j_idx_t[j]
                mla_cache = (
                    self.rt.own_pools[f"mla_cache_{j}"]
                    if self.rt.own_pools
                    else kv_pool.get_fused_kv_buffer(l)
                )
                mla_idx = self.rt.own_pools[f"mla_idx_{j}"]
                if dcp > 1:
                    mixed, p2 = mla_fn(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        j_idx,
                        mla_cache,
                        mla_idx,
                        p_slot,
                        mla_row,
                        mla_slot,
                        idx_row,
                        idx_slot,
                        off,
                        dcp_phys,
                        dcp_log,
                        n_local_1,
                        prefix_1,
                        n_valid_1,
                        wflag,
                    )
                else:
                    mixed, p2 = mla_fn(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        j_idx,
                        mla_cache,
                        mla_idx,
                        p_idx,
                        mla_row,
                        mla_slot,
                        idx_row,
                        idx_slot,
                        off,
                        pages,
                        prefix_1,
                        n_valid_1,
                        wflag,
                    )
            else:
                k = kda_map[l]
                k_idx = k_idx_t[k]
                layer_cache = lin._layer_state(l)
                if use_fused_kda:
                    if (l - 1) in cap_set:
                        cap_dict[l - 1] = self._compiled_agg_sp(
                            h, bank, bank_inv, bank_mask, l_idx
                        )
                    p2 = self._compiled_fused_kda_sp(
                        h,
                        bank,
                        self._active_tensors[nvb],
                        k_idx,
                        layer_cache.conv[0],
                        layer_cache.temporal,
                        state_rows,
                        read_offsets,
                        lin._track_indices,
                        lin._track_end,
                        n_valid_1,
                    )
                    mixed = None
                else:
                    mixed, p2 = kda_fn(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        k_idx,
                        layer_cache.conv[0],
                        layer_cache.temporal,
                        lin._query_start_loc,
                        state_rows,
                        lin._distribution,
                        lin._seq_lens,
                        lin._track_indices,
                        lin._track_end,
                        read_offsets,
                        lin._op,
                        wflag,
                    )

            if (l - 1) in cap_set and mixed is not None:
                cap_dict[l - 1] = mixed
            if write_bank:
                bank[nvb] = h
                bank_inv[nvb] = torch.rsqrt(
                    h.float().pow(2).mean(dim=-1, keepdim=True) + eps
                )
                nvb += 1
            bank_mask_post = bmasks[nvb]

            if l == 0:
                if use_sp:
                    h = self._compiled_dense0_sp(
                        p2, bank, bank_inv, bank_mask_post, l_idx
                    )
                else:
                    n3 = self._norm(layer_vec, l, 3)
                    n4 = self._norm(layer_vec, l, 4)
                    n5 = self._norm(layer_vec, l, 5)
                    m_in = _rmsnorm(
                        _aggregate_fixed(
                            p2, bank, bank_inv, bank_mask_post, n3, n4, eps
                        ),
                        n5,
                        eps,
                    )
                    dgu, dgu_s = self._w("dense_gu")
                    ddn, ddn_s = self._w("dense_down")
                    act = _situ_and_mul(
                        _mm(m_in, dgu, dgu_s),
                        beta=self.situ_beta,
                        linear_beta=self.situ_linear_beta,
                    )
                    mlp_out = self._tp_all_reduce(_mm(act, ddn, ddn_s))
                    h = (p2.float() + mlp_out.float()).to(torch.bfloat16)
            else:
                m = l - 1
                m_idx = m_idx_t[m]
                h = moe_fn(p2, bank, bank_inv, bank_mask_post, l_idx, m_idx)

        final_mixed = _aggregate_fixed(
            h, bank, bank_inv, bmasks[nvb], final_w[0], final_w[1], eps
        )
        if (self.num_layers - 1) in cap_set:
            cap_dict[self.num_layers - 1] = final_mixed
        out = _rmsnorm(final_mixed, final_w[2], eps)
        if use_sp:
            out = self._compiled_sp_ag(out)
            if use_fused_kda and T > 2048:
                n_blocks = T // 2048
                out = (
                    out.reshape(self.world, n_blocks, 64, H)
                    .transpose(0, 1)
                    .reshape(T, H)
                    .contiguous()
                )

        if not captures:
            return out, None
        if use_sp:
            caps = []
            for c in captures:
                g = self._compiled_sp_ag(cap_dict[c])
                if use_fused_kda and T > 2048:
                    n_blocks = T // 2048
                    g = (
                        g.reshape(self.world, n_blocks, 64, H)
                        .transpose(0, 1)
                        .reshape(T, H)
                        .contiguous()
                    )
                caps.append(g)
            aux = torch.cat(caps, dim=-1)
        else:
            aux = torch.cat([cap_dict[c] for c in captures], dim=-1)
        return out, aux

    def _mla_dcp_core_batched(
        self,
        a_in: torch.Tensor,
        lv: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys_2d: torch.Tensor,
        dcp_log_2d: torch.Tensor,
        n_local_1d: torch.Tensor,
        prefixes: torch.Tensor,
        cu_q_lens: torch.Tensor,
        a_in_s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = a_in.shape[0]
        h_heads = self.h_heads
        hd = h_heads * _HEAD_DIM
        eps = self.rms_eps
        rep = _REPLICATED_DSA

        w1 = _sel(self.rt.weights["mla_w1"], j_idx)
        w1_s = (
            _sel(self.rt.weights["mla_w1_s"], j_idx)
            if "mla_w1_s" in self.rt.weights
            else None
        )
        y = (
            self._mm_fp8(a_in, a_in_s, w1, w1_s)
            if a_in_s is not None
            else self._mm_dyn_fp8(a_in, w1, w1_s)
        )
        q_a = _rmsnorm(y[:, :1536], self._vec_l(lv, "qnorm"), eps)
        kv_c = _rmsnorm(y[:, 1536:2048], self._vec_l(lv, "kvnorm"), eps)
        k_pe = y[:, 2048:2112]
        g_proj = y[:, rep : rep + hd]

        new_kv = torch.cat([kv_c, k_pe], dim=-1)
        self._mla_cache_scatter_op(
            mla_cache,
            torch.nn.functional.pad(new_kv, (0, 64)),
            p_slot,
            mla_row,
            mla_slot,
            self._dummy_slot_t,
        )

        idx_k_raw = y[:, _IDX_K : _IDX_K + _IDX_DIM]
        idx_w = y[:, _IDX_W : _IDX_W + _IDX_HEADS].float()
        k8_u8, k_sc_u8 = _quantize_idx_keys(
            idx_k_raw,
            self._vec_l(lv, "idx_knorm_w"),
            self._vec_l(lv, "idx_knorm_b"),
            eps,
        )
        mla_idx[p_slot, idx_row, idx_slot, :] = k8_u8
        mla_idx[p_slot, 32, 0, off] = k_sc_u8

        idx_qb = _sel(self.rt.weights["mla_idx_qb"], j_idx)
        idx_qb_s = (
            _sel(self.rt.weights["mla_idx_qb_s"], j_idx)
            if "mla_idx_qb_s" in self.rt.weights
            else None
        )
        idx_q_part = self._mm_dyn_fp8(q_a, idx_qb, idx_qb_s)
        idx_q = self._in_host_all_gather(idx_q_part).reshape(T, _IDX_HEADS, _IDX_DIM)

        qb = _sel(self.rt.weights["mla_qb"], j_idx)
        qb_s = (
            _sel(self.rt.weights["mla_qb_s"], j_idx)
            if "mla_qb_s" in self.rt.weights
            else None
        )
        q_all = self._mm_dyn_fp8(q_a, qb, qb_s)
        q_nope = q_all[:, :hd].reshape(T, h_heads, _HEAD_DIM)
        q_pe = q_all[:, hd:].reshape(T, h_heads, _HEAD_DIM)[:, :, :64]
        wkc = _sel(self.rt.weights["mla_wkc"], j_idx)
        wvc = _sel(self.rt.weights["mla_wvc"], j_idx)
        ql = torch.einsum("thd,hdk->thk", q_nope, wkc).to(torch.bfloat16)
        q_local = torch.cat([ql, q_pe], dim=-1).reshape(T, h_heads, 576).contiguous()

        T_s = T // self.world
        dcp_w = self.dcp_lanes
        chunk_p = 4 * (self.world // dcp_w)
        p_g = (
            min(int(dcp_phys_2d.shape[1]), 36 * (self.world // dcp_w)) // chunk_p
        ) * chunk_p
        q_start = self.rank * T_s
        idx_q_win = idx_q[q_start : q_start + T_s].clone()
        idx_w_win = idx_w[q_start : q_start + T_s].clone()
        q_start_1 = self._rank_t * T_s

        attn_lat = self._mla_dcp_tokensplit_batched_op(
            q_local,
            idx_q_win,
            idx_w_win,
            mla_cache,
            mla_idx,
            dcp_phys_2d[:, :p_g].contiguous(),
            dcp_log_2d[:, :p_g].contiguous(),
            n_local_1d.contiguous(),
            prefixes.contiguous(),
            cu_q_lens.contiguous(),
            q_start_1,
        )  # [T, h_heads, 512] bf16

        o = torch.einsum("thk,hkd->thd", attn_lat, wvc).to(torch.bfloat16)
        o = (o.reshape(T, hd).float() * torch.sigmoid(g_proj.float())).to(
            torch.bfloat16
        )
        oproj = _sel(self.rt.weights["mla_oproj"], j_idx)
        oproj_s = (
            _sel(self.rt.weights["mla_oproj_s"], j_idx)
            if "mla_oproj_s" in self.rt.weights
            else None
        )
        return self._oproj_reduce_scatter(o, oproj, oproj_s)

    def _mla_block_dcp_sp_batched(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys_2d: torch.Tensor,
        dcp_log_2d: torch.Tensor,
        n_local_1d: torch.Tensor,
        prefixes: torch.Tensor,
        cu_q_lens: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.rms_eps
        lv = _sel(self.rt.weights["layer_vec"], l_idx)
        n0, n1, n2 = self._norm_l(lv, 0), self._norm_l(lv, 1), self._norm_l(lv, 2)
        mixed_local = _aggregate_fixed(h_local, bank, bank_inv, bank_mask, n0, n1, eps)
        a_in_local = _rmsnorm(mixed_local, n2, eps)
        if self.dense_fp8 and a_in_local.shape[0] % 128 == 0:
            a_in, a_in_s = self._sp_ag_fp8(a_in_local)
        else:
            a_in, a_in_s = self._sp_ag_any(a_in_local), None
        attn_local = self._mla_dcp_core_batched(
            a_in,
            lv,
            j_idx,
            mla_cache,
            mla_idx,
            p_slot,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            dcp_phys_2d,
            dcp_log_2d,
            n_local_1d,
            prefixes,
            cu_q_lens,
            a_in_s=a_in_s,
        )
        p2_local = torch.where(
            write_flag > 0.5,
            attn_local,
            (h_local.float() + attn_local.float()).to(torch.bfloat16),
        )
        return mixed_local, p2_local

    def _mla_dcp_moe_block_sp_batched(
        self,
        h_local: torch.Tensor,
        bank: torch.Tensor,
        bank_inv: torch.Tensor,
        bank_mask: torch.Tensor,
        l_idx: torch.Tensor,
        j_idx: torch.Tensor,
        m_idx: torch.Tensor,
        mla_cache: torch.Tensor,
        mla_idx: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        idx_row: torch.Tensor,
        idx_slot: torch.Tensor,
        off: torch.Tensor,
        dcp_phys_2d: torch.Tensor,
        dcp_log_2d: torch.Tensor,
        n_local_1d: torch.Tensor,
        prefixes: torch.Tensor,
        cu_q_lens: torch.Tensor,
        write_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mixed_local, p2_local = self._mla_block_dcp_sp_batched(
            h_local,
            bank,
            bank_inv,
            bank_mask,
            l_idx,
            j_idx,
            mla_cache,
            mla_idx,
            p_slot,
            mla_row,
            mla_slot,
            idx_row,
            idx_slot,
            off,
            dcp_phys_2d,
            dcp_log_2d,
            n_local_1d,
            prefixes,
            cu_q_lens,
            write_flag,
        )
        h_out = self._moe_block_sp(
            p2_local, bank, bank_inv, bank_mask, l_idx, m_idx
        )
        return mixed_local, h_out

    def forward_batched(
        self,
        *,
        x0: torch.Tensor,  # [T, H] bf16 (bucketed, packed across B_p requests)
        pages_2d: torch.Tensor,  # [B_p, P] int32
        prefixes: torch.Tensor,  # [B_p] int32
        cu_q_lens: torch.Tensor,  # [B_p + 1] int32
        kv_lens: torch.Tensor,  # [B_p] int32
        lin,
        kv_pool,
        captures: tuple[int, ...],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Multi-request SP prefill (B_p <= 4): shares MoE, Dense0, KDA/MLA projections,
        and q/o FP8 all_to_all across all B_p packed requests; skips padded slots with qlen==0."""
        T, H = x0.shape
        B_p, P = pages_2d.shape
        eps = self.rms_eps
        final_w = self.rt.weights["final_w"]
        mla_set = self.mla_set
        kda_map = self.kda_map
        mla_map = self.mla_map
        cap_set = set(captures)
        cap_dict: dict[int, torch.Tensor] = {}

        tok_idx = torch.arange(T, device=x0.device, dtype=torch.int32)
        valid_tok = tok_idx < cu_q_lens[B_p]
        req_id = (
            (tok_idx[:, None] >= cu_q_lens[1:][None, :])
            .sum(dim=1, dtype=torch.int32)
            .clamp(min=0, max=B_p - 1)
        )
        q_off = (tok_idx - cu_q_lens[req_id]).clamp(min=0)
        pos = prefixes[req_id] + q_off
        p_idx = pages_2d[req_id, (pos // 128).clamp(min=0, max=P - 1)]
        p_idx = torch.where(valid_tok, p_idx, torch.zeros_like(p_idx))
        off = pos % 128
        mla_row = off // 2
        mla_slot = off % 2
        idx_row = off // 4
        idx_slot = off % 4

        dcp = self.dcp_lanes
        from sglang_tpu.megakernels.k3_megakernel.ops import _build_dcp_tables

        owner = self.rank % dcp
        owned_tok = valid_tok & ((p_idx % dcp) == owner)
        p_slot = torch.where(
            owned_tok,
            p_idx // dcp,
            torch.full_like(p_idx, self.rt._dummy_local_slot),
        )
        dcp_phys_2d, dcp_log_2d, n_local_1d = _build_dcp_tables(
            pages_2d, kv_lens, owner, dcp, self.rt.dcp_p_loc
        )

        state_rows, read_offsets = lin._state_rows()
        T_s = T // self.world
        h = (
            x0[self.rank * T_s : (self.rank + 1) * T_s]
            .to(torch.bfloat16)
            .clone()
        )
        bank = torch.zeros((8, T_s, H), device=x0.device, dtype=torch.bfloat16)
        bank_inv = torch.ones((8, T_s, 1), device=x0.device, dtype=torch.float32)
        nvb = 0
        flag_one = self._flag_one
        flag_zero = self._flag_zero
        idx_t = self._idx_tensors
        k_idx_t = self._k_idx_tensors
        j_idx_t = self._j_idx_tensors
        m_idx_t = self._m_idx_tensors
        bmasks = self._bank_masks

        for l in range(self.num_layers):
            write_bank = (l % self.block_size) == 0
            wflag = flag_one if write_bank else flag_zero
            l_idx = idx_t[l]
            bank_mask = bmasks[nvb]

            if l > 0 and not write_bank:
                m_idx = m_idx_t[l - 1]
                if l in mla_set:
                    j = mla_map[l]
                    mla_cache = (
                        self.rt.own_pools[f"mla_cache_{j}"]
                        if self.rt.own_pools
                        else kv_pool.get_fused_kv_buffer(l)
                    )
                    mla_idx = self.rt.own_pools[f"mla_idx_{j}"]
                    mixed, h = self._compiled_mla_moe_sp_batched(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        j_idx_t[j],
                        m_idx,
                        mla_cache,
                        mla_idx,
                        p_slot,
                        mla_row,
                        mla_slot,
                        idx_row,
                        idx_slot,
                        off,
                        dcp_phys_2d,
                        dcp_log_2d,
                        n_local_1d,
                        prefixes,
                        cu_q_lens,
                        wflag,
                    )
                else:
                    k = kda_map[l]
                    layer_cache = lin._layer_state(l)
                    mixed, h = self._compiled_kda_moe_sp(
                        h,
                        bank,
                        bank_inv,
                        bank_mask,
                        l_idx,
                        k_idx_t[k],
                        m_idx,
                        layer_cache.conv[0],
                        layer_cache.temporal,
                        lin._query_start_loc,
                        state_rows,
                        lin._distribution,
                        lin._seq_lens,
                        lin._track_indices,
                        lin._track_end,
                        read_offsets,
                        lin._op,
                        wflag,
                    )
                if (l - 1) in cap_set:
                    cap_dict[l - 1] = mixed
                continue

            if l in mla_set:
                j = mla_map[l]
                mla_cache = (
                    self.rt.own_pools[f"mla_cache_{j}"]
                    if self.rt.own_pools
                    else kv_pool.get_fused_kv_buffer(l)
                )
                mla_idx = self.rt.own_pools[f"mla_idx_{j}"]
                mixed, p2 = self._compiled_mla_sp_batched(
                    h,
                    bank,
                    bank_inv,
                    bank_mask,
                    l_idx,
                    j_idx_t[j],
                    mla_cache,
                    mla_idx,
                    p_slot,
                    mla_row,
                    mla_slot,
                    idx_row,
                    idx_slot,
                    off,
                    dcp_phys_2d,
                    dcp_log_2d,
                    n_local_1d,
                    prefixes,
                    cu_q_lens,
                    wflag,
                )
            else:
                k = kda_map[l]
                layer_cache = lin._layer_state(l)
                mixed, p2 = self._compiled_kda_sp(
                    h,
                    bank,
                    bank_inv,
                    bank_mask,
                    l_idx,
                    k_idx_t[k],
                    layer_cache.conv[0],
                    layer_cache.temporal,
                    lin._query_start_loc,
                    state_rows,
                    lin._distribution,
                    lin._seq_lens,
                    lin._track_indices,
                    lin._track_end,
                    read_offsets,
                    lin._op,
                    wflag,
                )

            if (l - 1) in cap_set and mixed is not None:
                cap_dict[l - 1] = mixed
            if write_bank:
                bank[nvb] = h
                bank_inv[nvb] = torch.rsqrt(
                    h.float().pow(2).mean(dim=-1, keepdim=True) + eps
                )
                nvb += 1
            bank_mask_post = bmasks[nvb]
            if l == 0:
                h = self._compiled_dense0_sp(p2, bank, bank_inv, bank_mask_post, l_idx)
            else:
                h = self._compiled_moe_sp(
                    p2, bank, bank_inv, bank_mask_post, l_idx, m_idx_t[l - 1]
                )

        final_mixed = _aggregate_fixed(
            h, bank, bank_inv, bmasks[nvb], final_w[0], final_w[1], eps
        )
        if (self.num_layers - 1) in cap_set:
            cap_dict[self.num_layers - 1] = final_mixed
        out = self._compiled_sp_ag(_rmsnorm(final_mixed, final_w[2], eps))
        if not captures:
            return out, None
        aux = torch.cat([self._compiled_sp_ag(cap_dict[c]) for c in captures], dim=-1)
        return out, aux
