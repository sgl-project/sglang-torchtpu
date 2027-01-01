# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import jax
import jax.numpy as jnp
from jax import lax

from sglang_tpu.attention.pallas.batched_rpa import configs, utils
from sglang_tpu.attention.pallas.batched_rpa.schedule import SmemWrapper

LOG2E = 1.0 / math.log(2.0)


def flash_attention_qk_softmax(
    step: jax.Array,
    q: jax.Array,  # [B, KV, TQ, H]
    k: jax.Array,  # [B, KV, S, H] or [B, KV, H, S]
    m_prev: jax.Array,  # [KV, TQ, 128]
    l_prev: jax.Array,  # [KV, TQ, 128]
    is_last_k: SmemWrapper,  # [steps, B]
    *,
    processed_q_len: list[jax.Array],  # [B]
    processed_kv_len: list[jax.Array],  # [B]
    cfgs: configs.RpaConfigs,
    bq_start: int,
    kv_len_left: list[jax.Array] | None = None,  # [B]
    global_q_k_gap: list[jax.Array] | None = None,  # [B]
    kv_new_start_left: list[jax.Array] | None = None,  # [B]
    apply_mask: bool = True,
    fold_sm_scale: bool = False,
):
    """Flash attention kernel.

    ``kv_new_start_left[b]`` (NEW_TOKENS_ONLY) is the block-relative index of
    the sequence's first new key; keys before it are cached, unfetched and
    masked out. ``apply_mask=False`` is for tiles the caller proved fully
    visible; ``fold_sm_scale`` scales q instead of the scores.
    """
    b, k_heads, tq, h_size = q.shape
    # With exp2 the scores carry log2e, so exp2(x) == exp(x / log2e).
    score_scale = cfgs.model.sm_scale * (LOG2E if cfgs.serve.exp2_softmax else 1.0)
    if fold_sm_scale:
        # In f32: with log2e the scale is not representable in q's dtype.
        q = (q.astype(jnp.float32) * score_scale).astype(q.dtype)

    if cfgs.serve.scale_q is not None:
        q = q / cfgs.serve.scale_q
        if jnp.issubdtype(k.dtype, jnp.floating):
            dtype_info = jnp.finfo(k.dtype)
            minval = float(dtype_info.min)
            maxval = float(dtype_info.max)
            q = jnp.clip(q, min=minval, max=maxval)
        q = q.astype(k.dtype)

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        s = k.shape[-1]
        qk = lax.dot(
            q.reshape(-1, tq, h_size),
            k.reshape(-1, h_size, s),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        s = k.shape[-2]
        qk = lax.dot(
            q.reshape(-1, tq, h_size),
            k.reshape(-1, s, h_size),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    if not cfgs.serve.float32_softmax_state:
        qk = qk.astype(cfgs.serve.dtype_out)
    qk = qk.reshape(b, k_heads, tq, s)

    if not fold_sm_scale:
        qk *= score_scale
    if cfgs.serve.scale_k is not None:
        qk *= cfgs.serve.scale_k
    if cfgs.serve.scale_q is not None:
        qk *= cfgs.serve.scale_q

    if cfgs.model.soft_cap is not None:
        qk = cfgs.model.soft_cap * jnp.tanh(qk / cfgs.model.soft_cap)

    qk_masked = []
    masks = []

    sliding_window = cfgs.model.sliding_window
    is_pure_prefix = (
        cfgs.serve.attention_scope == configs.AttentionScope.CACHE_ONLY
        or (
            cfgs.serve.attention_scope == configs.AttentionScope.STRIPED
            and cfgs.serve.decode_query_size == 1
        )
    )
    if not apply_mask:
        pass  # a fully visible tile: no masks
    elif is_pure_prefix and sliding_window is None and kv_new_start_left is None:
        assert kv_len_left is not None
        # In pure prefix cache attention without sliding window (CACHE_ONLY or
        # single-token STRIPED), all queries attend to all prior cached tokens,
        # making causal masking (q_kv_diff >= offset) always True. We only need
        # to mask keys that exceed the local valid length (g3 cl/1005950290).
        kv_iota = lax.broadcasted_iota(jnp.int32, (1, 1, s), 2)
        masks = [kv_iota < kv_len_left[b_idx] for b_idx in range(cfgs.block.batch_size)]
    else:
        kv_iota = lax.broadcasted_iota(jnp.int32, (k_heads, tq, s), 2)
        q_iota = lax.broadcasted_iota(jnp.int32, (k_heads, tq, s), 1)
        q_iota //= cfgs.aligned_num_q_heads_per_kv_head
        q_kv_diff = q_iota - kv_iota
        if global_q_k_gap is not None:
            # Page-striped cache: local key j holds global position
            # j + (j // page_size) * (cp_group_size - 1) * page_size + rank * page_size.
            # The rank term is scalar and lives in global_q_k_gap; the local-index
            # part is computed per batch element below from the block's first key.
            lp = cfgs.serve.page_size_log2
            stripe_gap = (cfgs.serve.cp_group_size - 1) << lp

        for b_idx in range(cfgs.block.batch_size):
            # NOTE: Goal is to compute q_len >= kv_len. But we want to utilize scalar
            # compute as much as possible before involving vector compute. Therefore, we
            # break down a computational steps into following equations to separate out
            # scalar and vector compute.
            # q_len = q_iota + (bq_start + processed_q_len)
            # kv_len = kv_iota + processed_kv_len
            # Step 1: q_len >= kv_len:
            # Step 2:
            #   q_iota + (bq_start + processed_q_len)
            #   >= kv_iota + processed_kv_len
            # Step 3:
            #   q_iota - kv_iota
            #   >= processed_kv_len - (bq_start + processed_q_len)
            # Step 4:
            #   q_kv_delta = q_iota - kv_iota
            #   offset = processed_kv_len - (bq_start + processed_q_len)
            offset = processed_kv_len[b_idx] - (bq_start + processed_q_len[b_idx])
            if kv_len_left is None:
                mask_b = q_kv_diff >= offset
            else:
                # Every cached key precedes every query; keys past kv_len are stale.
                mask_b = kv_iota < kv_len_left[b_idx]
            if kv_new_start_left is not None:
                mask_b = jnp.logical_and(mask_b, kv_iota >= kv_new_start_left[b_idx])

            if sliding_window is not None:
                # NOTE: Goal is to compute q_len < sliding_window + kv_len. And similar
                # to above, we want to minimize vector compute. Therefore, we break
                # down computes into following steps.
                # Step 1: q_len < sliding_window + kv_len
                # Step 2:
                #   q_iota + (bq_start + processed_q_len)
                #   < sliding_window + kv_iota + processed_kv_len
                # Step 3:
                #   q_iota - kv_iota
                #   < sliding_window + processed_kv_len - (bq_start + processed_q_len)
                # Step 4:
                #   q_kv_diff < sliding_window + offset
                if global_q_k_gap is None:
                    mask_b = jnp.logical_and(
                        mask_b, q_kv_diff < sliding_window + offset
                    )
                else:
                    # Same in global positions: gap = q_global - (k_id + rank * page)
                    # at q_iota = kv_iota = 0 of the block; the stripe term adds
                    # (cp - 1) pages per local page of the key's local index.
                    local_key = kv_iota + processed_kv_len[b_idx]
                    q_kv_diff_global = q_kv_diff - (local_key >> lp) * stripe_gap
                    window_offset = sliding_window - (bq_start + global_q_k_gap[b_idx])
                    mask_b = jnp.logical_and(mask_b, q_kv_diff_global < window_offset)

            masks.append(mask_b)

    if apply_mask:
        for b_idx in range(cfgs.block.batch_size):
            qk_masked.append(jnp.where(masks[b_idx], qk[b_idx], cfgs.model.mask_value))
        qk = jnp.stack(qk_masked, axis=0)
    return _softmax_stats(
        step,
        qk,
        masks,
        m_prev,
        l_prev,
        is_last_k,
        zero_masked=kv_len_left is not None,
        cfgs=cfgs,
    )


def _softmax_stats(
    step: jax.Array,
    qk: jax.Array,  # [B, KV, TQ, S], masked
    masks: list[jax.Array],  # B * ([KV, TQ, S] or [1, 1, S])
    m_prev: jax.Array,
    l_prev: jax.Array,
    is_last_k: SmemWrapper,
    *,
    zero_masked: bool,
    cfgs: configs.RpaConfigs,
):
    """Online-softmax statistics of a masked ``qk`` block, carried across the
    batch lanes in order. ``zero_masked`` zeroes p on the masked keys (a row
    with no key in range then keeps l == 0 instead of weighting masked keys by
    exp(mask_value - mask_value)); the scopes whose rows can be empty set it."""
    exp_fn = jnp.exp2 if cfgs.serve.exp2_softmax else jnp.exp
    if cfgs.serve.no_max:
        # A zero max: m is -inf at a q block's first k block (alpha clears l and acc)
        # and 0 after, so p is exp(s) and no row-max barrier sits between QK and exp.
        m_curr = jnp.zeros(qk.shape[:-1] + (1,), qk.dtype)
    else:
        m_curr = jnp.max(qk, axis=-1, keepdims=True)

    alpha_list = []
    m_next_list = []

    for b_idx in range(cfgs.block.batch_size):
        m_curr_b = m_curr[b_idx]
        m_next_b = jnp.maximum(m_prev, m_curr_b)
        alpha_b = exp_fn(m_prev - m_next_b)
        alpha_list.append(alpha_b)
        m_next_list.append(m_next_b)
        m_prev = jnp.where(is_last_k[step, b_idx], -jnp.inf, m_next_b)

    m_next = jnp.stack(m_next_list, axis=0)
    if cfgs.serve.no_max:
        p = exp_fn(qk)
    else:
        m_b = utils.broadcast_minor(m_next, qk.shape)
        if m_b.dtype != qk.dtype:
            # f32 carries (ones_v): the scores and p stay in the output dtype.
            m_b = m_b.astype(qk.dtype)
        p = exp_fn(qk - m_b)
    if zero_masked:
        p = jnp.where(jnp.stack(masks, axis=0), p, 0)
    if cfgs.serve.ones_v:
        # The PV matmul produces the row sums (ones rows in V); l is unused.
        b = qk.shape[0]
        return p, alpha_list, m_prev, jnp.stack([l_prev] * b, axis=0), m_next, l_prev
    rowsum_dtype = (
        l_prev.dtype if cfgs.serve.float32_softmax_state else cfgs.serve.dtype_out
    )
    p_rowsum = jnp.sum(p, axis=-1, keepdims=True, dtype=rowsum_dtype)

    l_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        l_next_b = alpha_list[b_idx] * l_prev + p_rowsum[b_idx]
        l_next_list.append(l_next_b)
        if cfgs.fuse_accum:
            # Reset with a select rather than relying on alpha == 0 (since
            # 0 * NaN == NaN). In decode mode this stops a NaN in one
            # sequence's KV cache from leaking into subsequent sequences in
            # the batch. Prefill/mixed (`not cfgs.fuse_accum`) skips this
            # select to avoid extra vector ops across `bq_c` query chunks.
            l_prev = jnp.where(is_last_k[step, b_idx], 0.0, l_next_b)
        else:
            l_prev = l_next_b

    l_next = jnp.stack(l_next_list, axis=0)

    # m_prev and l_prev are the carries into the next step (reset after a last
    # k block); m_next is each lane's running max, used by the sink term and LSE.
    return p, alpha_list, m_prev, l_next, m_next, l_prev


def flash_attention_pv(
    p: jax.Array,  # [B, KV, TQ, S]
    v: jax.Array,  # [B, KV, S, H] or [B, KV, H, S]
    alpha_list: list[jax.Array],  # B * [KV, TQ, 128]
    o_prev: jax.Array,  # [KV, TQ, H]
    step: jax.Array,
    is_last_k: SmemWrapper,  # [steps, B]
    cfgs: configs.RpaConfigs,
):
    """Flash attention kernel."""
    b, k_heads, tq, s = p.shape

    if cfgs.serve.float32_softmax_state:
        p = p.astype(cfgs.serve.dtype_out)

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        h_size = v.shape[-2]
        pv = lax.dot(
            p.reshape(-1, tq, s),
            v.reshape(-1, h_size, s),
            dimension_numbers=(([2], [2]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    else:
        h_size = v.shape[-1]
        pv = lax.dot(
            p.reshape(-1, tq, s),
            v.reshape(-1, s, h_size),
            dimension_numbers=(([2], [1]), ([0], [0])),
            preferred_element_type=jnp.float32,
        )
    if not cfgs.serve.float32_softmax_state:
        pv = pv.astype(cfgs.serve.dtype_out)
    pv = pv.reshape(b, k_heads, tq, h_size)

    if cfgs.serve.scale_v is not None:
        if cfgs.serve.ones_v:
            # The lanes above the head hold the row sums, which stay unscaled.
            lane = lax.broadcasted_iota(jnp.int32, pv.shape, pv.ndim - 1)
            head = lane < cfgs.aligned_kv_head_dim
            pv = jnp.where(head, pv * cfgs.serve.scale_v, pv)
        else:
            pv *= cfgs.serve.scale_v

    o_next_list = []
    for b_idx in range(cfgs.block.batch_size):
        alpha_b = utils.broadcast_minor(alpha_list[b_idx], o_prev.shape)
        o_next_b = alpha_b * o_prev + pv[b_idx]
        o_next_list.append(o_next_b)
        if cfgs.fuse_accum:
            # Same select reset as l_prev in _softmax_stats.
            o_prev = jnp.where(is_last_k[step, b_idx], 0.0, o_next_b)
        else:
            o_prev = o_next_b
    o_next = jnp.stack(o_next_list, axis=0)

    return o_next, o_prev
