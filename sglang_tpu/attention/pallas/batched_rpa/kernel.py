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

import dataclasses
import functools
import math

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

# yapf: disable
from sglang_tpu.attention.pallas.batched_rpa import (
    bref_override,
    configs,
    flash_attention,
    schedule,
    stitch_utils,
    transposed,
    transposed_streams,
    utils,
)

# yapf: enable

# Define inner kernel.


def strided_load_bkv(
    kv_in_vref: jax.Ref,
    b_idx: int,
    start: int,
    valid_mask: jax.Array | None = None,
    *,
    cfgs: configs.RpaConfigs,
) -> list[tuple[jax.Array, jax.Array]]:
    assert start % cfgs.serve.packing_kv == 0
    start //= cfgs.serve.packing_kv
    kv_u32_ref = kv_in_vref.at[b_idx].bitcast(jnp.uint32)
    kv_ref = kv_u32_ref.reshape(-1, cfgs.aligned_kv_head_dim)

    if cfgs.serve.packing_kv == 1:
        k = utils.strided_load(
            kv_ref,
            start,
            cfgs.bkv_sz * cfgs.bkv_stride,
            cfgs.bkv_stride,
            dtype=cfgs.serve.dtype_kv,
        )
        v = utils.strided_load(
            kv_ref,
            start + 1,
            cfgs.bkv_sz * cfgs.bkv_stride,
            cfgs.bkv_stride,
            dtype=cfgs.serve.dtype_kv,
        )
        if valid_mask is not None:
            v = jnp.where(valid_mask, v, jnp.zeros_like(v))
        return [(k, v)]

    kv = utils.strided_load(
        kv_ref, start, cfgs.bkv_sz * cfgs.bkv_stride, cfgs.bkv_stride
    )
    if valid_mask is not None:
        kv = jnp.where(valid_mask, kv, jnp.zeros_like(kv))
    bitwidth = jax.dtypes.itemsize_bits(cfgs.serve.dtype_kv)

    return utils.convert_to_target_bitwidth(
        kv, target_bitwidth=bitwidth, kv_dtype=cfgs.serve.dtype_kv
    )


def _compute_valid_kv_mask(
    token: jax.Array,
    b_idx: int,
    bkv_sz_valid_list: list[jax.Array],
    kv_new_start_left: list[jax.Array] | None,
    kv_len_left: list[jax.Array] | None,
) -> jax.Array:
    """Builds a boolean mask for valid token slices before PV."""
    # PV reduces over the whole tile: zero probabilities do not isolate NaNs
    # from stale VMEM or another request in a fetched new-KV page.
    valid = token < bkv_sz_valid_list[b_idx]
    if kv_new_start_left is not None:
        valid &= token >= kv_new_start_left[b_idx]
    if kv_len_left is not None:
        valid &= token < kv_len_left[b_idx]
    return valid


def _all_kv_tokens_valid(
    b_idx: int,
    bkv_sz: int,
    bkv_sz_valid_list: list[jax.Array],
    kv_new_start_left: list[jax.Array] | None,
    kv_len_left: list[jax.Array] | None,
) -> jax.Array:
    """Whether every token lane in ``[0, bkv_sz)`` satisfies ``_compute_valid_kv_mask``.

    Args:
        b_idx: Batch lane index within the kernel's ``batch_size``.
        bkv_sz: Static KV block length in tokens.
        bkv_sz_valid_list: Per-lane count of valid tokens in this block.
        kv_new_start_left: Optional per-lane lower token bound (NEW_TOKENS_ONLY).
        kv_len_left: Optional per-lane upper token bound (CACHE_ONLY / STRIPED).

    Returns:
        Scalar boolean array; True implies masking invalid V tokens is an exact no-op.
    """
    all_valid = bkv_sz_valid_list[b_idx] >= bkv_sz
    if kv_new_start_left is not None:
        all_valid = jnp.logical_and(all_valid, kv_new_start_left[b_idx] <= 0)
    if kv_len_left is not None:
        all_valid = jnp.logical_and(all_valid, kv_len_left[b_idx] >= bkv_sz)
    return all_valid


def add_attention_sink(l: jax.Array, m: jax.Array, sink_ref: jax.Ref) -> jax.Array:
    """Adds exp(sink - m) to one lane's softmax denominator l: [KV, rows, 128].

    The sink is one extra key per row with logit sink[head] and a zero value.
    """
    num_rows = l.shape[1]
    num_kv_heads, period, num_lanes = sink_ref.shape
    if num_rows <= period:
        sink = sink_ref[:, :num_rows]
    else:
        assert num_rows % period == 0, (num_rows, period)
        sink = jnp.broadcast_to(
            sink_ref[...][:, None],
            (num_kv_heads, num_rows // period, period, num_lanes),
        ).reshape(l.shape)
    l_sink = l.astype(jnp.float32) + jnp.exp(sink - m.astype(jnp.float32))
    return l_sink.astype(l.dtype)


def store_lse(
    lse_vref: jax.Ref,
    b_idx: jax.Array,
    m: jax.Array,
    l: jax.Array,
    stage_ref: jax.Ref | None,
    sink_ref: jax.Ref | None,
    *,
    cfgs: configs.RpaConfigs,
):
    """Stores one lane's lse = log(sum exp(s)) in f32, natural log.

    m, l: [KV, bq * G, lanes], rows (token, aligned q head) with the value
    repeated over the lanes. Token t of KV head h lands in the row
    lse_vref[b_idx, h, t, 0] with q head g in lane g. Without a sink, l == 0
    gives -inf; a sink adds exp(sink) to the sum.
    """
    num_heads = cfgs.aligned_num_q_heads_per_kv_head
    num_lanes = m.shape[-1]
    lane = lax.broadcasted_iota(jnp.int32, (cfgs.bq_sz, num_lanes), 1)

    def pack(rows: jax.Array) -> jax.Array:
        # Lane g of token t takes row t * num_heads + g.
        if rows.shape[0] == num_heads:
            row = lax.broadcasted_iota(jnp.int32, rows.shape, 0)
            own = lax.broadcasted_iota(jnp.int32, rows.shape, 1) == row
            masked = jnp.where(own, rows.astype(jnp.float32), 0.0)
            return jnp.sum(masked, axis=0, keepdims=True)
        stage_ref[...] = rows.astype(jnp.float32)
        packed = jnp.zeros((cfgs.bq_sz, num_lanes), jnp.float32)
        for head in range(num_heads):
            head_rows = stage_ref[pl.ds(head, cfgs.bq_sz, num_heads)]
            packed += jnp.where(lane == head, head_rows, 0.0)
        return packed

    for kv_head in range(m.shape[0]):
        m_packed = pack(m[kv_head])
        l_packed = pack(l[kv_head])
        if sink_ref is None:
            lse = m_packed + jnp.log(l_packed)
        else:
            # log(l * e^m + e^sink), finite also for a row that attended no key.
            sink = pack(sink_ref[kv_head, :num_heads])
            top = jnp.maximum(m_packed, sink)
            lse = top + jnp.log(
                l_packed * jnp.exp(m_packed - top) + jnp.exp(sink - top)
            )
        lse_vref.at[b_idx, kv_head].reshape(cfgs.bq_sz, num_lanes)[...] = lse


def calculate_and_store_out(
    step_idx: jax.Array,
    schedule_ref: schedule.RpaSchedule,
    acc_list: list[jax.Array],
    l_list: list[jax.Array],
    o_vref: jax.Ref,
    *,
    m_list: jax.Array | None,
    sink_ref: jax.Ref | None,
    lse_vref: jax.Ref | None,
    lse_stage_ref: jax.Ref | None,
    cfgs: configs.RpaConfigs,
):

    def _accum(
        b_idx: jax.Array,
        batch_acc: jax.Array,
        batch_l: jax.Array,
        batch_m: jax.Array | None,
    ):
        if cfgs.serve.return_lse:
            store_lse(
                lse_vref, b_idx, batch_m, batch_l, lse_stage_ref, sink_ref, cfgs=cfgs
            )
        if cfgs.model.has_attention_sink:
            batch_l = add_attention_sink(batch_l, batch_m, sink_ref)
        if cfgs.serve.ones_v:
            # l rode along in the accumulator lanes above the head.
            h = cfgs.aligned_kv_head_dim
            batch_l = batch_acc[..., h : 2 * h]
            batch_acc = batch_acc[..., :h]
        if cfgs.serve.attention_scope.walks_cache_stripe:
            # A row that attended no key (empty stripe) keeps l == 0 and
            # outputs 0.
            batch_l = jnp.where(batch_l == 0, jnp.ones_like(batch_l), batch_l)
        batch_l = utils.broadcast_minor(batch_l, batch_acc.shape)

        if (
            cfgs.serve.dtype_out == jnp.float32
            or cfgs.serve.dtype_out == batch_l.dtype == jnp.bfloat16
        ):
            result = lax.div(batch_acc, batch_l)
        else:
            result = batch_acc * pltpu.reciprocal(batch_l, approx=True)
        out = result.astype(cfgs.serve.dtype_out)
        if cfgs.serve.out_head_norm_eps is not None:
            out = utils.head_norm(
                out, -1, cfgs.model.head_dim, cfgs.serve.out_head_norm_eps
            )

        o_u32_vref = o_vref.at[b_idx].bitcast(jnp.uint32)
        out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
        pad_width = [[0, 0] for _ in range(out.ndim)]
        pad_width[-1][-1] = cfgs.aligned_q_head_dim - cfgs.aligned_kv_head_dim
        out = jnp.pad(out, pad_width, constant_values=0)
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)

    if cfgs.fuse_accum:
        for b in range(cfgs.batch_size):
            _accum(b, acc_list[b], l_list[b], None if m_list is None else m_list[b])
    else:
        # Adding a conditional causes a scheduling barrier. In prefill, we often
        # use small block sizes, so it's not worth executing the accumulation
        # on every block. In decode, because of the large block sizes / and or
        # batch sizes, we almost always use accumulation on every block. Please
        # tune `fuse_accum` for your use case.
        for b in range(cfgs.batch_size):
            is_last_k = schedule_ref.is_last_k[step_idx, b] == 1
            acc_val = acc_list[b]
            l_val = l_list[b]
            m_val = None if m_list is None else m_list[b]
            accum_named_call = jax.named_call(_accum, name=f"accum_{b}")
            jax.lax.cond(
                is_last_k, accum_named_call, lambda *_: None, b, acc_val, l_val, m_val
            )


def rpa_body(
    # Inputs.
    q_vref: jax.Ref,
    kv_in_vref: jax.Ref,
    # Outputs
    o_vref: jax.Ref,
    lse_vref: jax.Ref | None,
    # Scratches.
    schedule_ref: schedule.RpaSchedule,
    m_scratch_ref: jax.Ref,
    l_scratch_ref: jax.Ref,
    acc_scratch_ref: jax.Ref,
    *rest_scratch_refs: jax.Ref | None,
    # Passed refs
    cu_q_lens_ref: jax.Ref,
    kv_lens_ref: jax.Ref,
    sink_ref: jax.Ref | None,
    cp_rank_ref: jax.Ref | None,
    kv_lens_global_ref: jax.Ref | None,
    # Configs.
    cfgs: configs.RpaConfigs,
    acc_pool: transposed_streams.MxuAccPool | None = None,
):
    if cfgs.use_transposed:
        qt_scratch_ref, qkey_scratch_ref, *extra_scratch, lse_stage_ref = (
            rest_scratch_refs
        )
        idx = 0
        if cfgs.serve.transposed_out_tok:
            tok_scratch = (extra_scratch[idx],)
            idx += 1
        else:
            tok_scratch = ()
        if cfgs.use_vt_scratch:
            vt_scratch_ref = extra_scratch[idx]
            idx += 1
        else:
            vt_scratch_ref = None
        assert idx == len(extra_scratch), (idx, len(extra_scratch))
    else:
        (lse_stage_ref,) = rest_scratch_refs
        vt_scratch_ref = None
    step = pl.program_id(0)

    # Step 1: Fetch metadata.
    processed_q_len = []
    processed_kv_len = []
    kv_len_left = (
        []
        if (cfgs.serve.cache_only or cfgs.serve.attention_scope.walks_cache_stripe)
        else None
    )
    # NEW_TOKENS_ONLY: keys before this per-block bound are cached and masked.
    kv_new_start_left = [] if cfgs.serve.attention_scope.skips_cached_keys else None
    global_q_k_gap = None
    if (
        cfgs.serve.cp_group_size is not None
        and cfgs.model.sliding_window is not None
        and cfgs.serve.attention_scope.walks_cache_stripe
    ):
        global_q_k_gap = []
    # Lists to hold the stitching and valid-key metadata per batch lane.
    bkv_sz_frm_cache_list = []
    bkv_sz_valid_list = []
    new_kv_len_start_list = []
    for b_idx in range(cfgs.batch_size):
        s_idx = schedule_ref.s_idx[step, b_idx]
        is_valid = s_idx != -1
        # Clamp the sentinel (-1, written by mask_out_steps for padded steps)
        # so the eager arm of jnp.where below reads an in-bounds slot. The
        # kernel runs with disable_bounds_checks=True, which assumes indices
        # are already in range.
        safe_s_idx = jnp.maximum(0, s_idx)
        q_idx = schedule_ref.q_idx[step, b_idx]
        k_idx = schedule_ref.k_idx[step, b_idx]
        if schedule.use_swa_page_phase(cfgs):
            k_tok_start = k_idx << cfgs.serve.page_size_log2
        else:
            k_tok_start = k_idx * cfgs.bkv_sz
        k_id = jnp.where(is_valid, k_tok_start, 0)
        kv_len = jnp.where(is_valid, kv_lens_ref[safe_s_idx], 0)
        q_start = jnp.where(is_valid, cu_q_lens_ref[safe_s_idx], 0)
        q_end = jnp.where(is_valid, cu_q_lens_ref[safe_s_idx + 1], 0)
        q_len = q_end - q_start
        # cache_only queries follow every one of the kv_len keys.
        offset = (
            kv_len
            if (cfgs.serve.cache_only or cfgs.serve.attention_scope.walks_cache_stripe)
            else kv_len - q_len
        )

        processed_q_len.append((q_idx * cfgs.bq_sz + offset))
        processed_kv_len.append(k_id)
        if kv_len_left is not None:
            kv_len_left.append(kv_len - k_id)
        if kv_new_start_left is not None:
            kv_new_start_left.append(kv_len - q_len - k_id)
        if global_q_k_gap is not None:
            kv_len_global = jnp.where(is_valid, kv_lens_global_ref[safe_s_idx], 0)
            q_global = kv_len_global - q_len + q_idx * cfgs.bq_sz
            # Page-striped cache: local key j holds global position
            # j + (j // page_size) * (cp - 1) * page_size + rank * page_size. The
            # mask adds the j-dependent stripe term per key; the scalar part of
            # the gap is q_global - (k_id + rank * page_size).
            k_global = k_id + cp_rank_ref[0] * cfgs.serve.page_size
            global_q_k_gap.append(q_global - k_global)

        # Stitching metadata (mirrors the schedule's split of a block into its
        # cached and new keys; SEQ_ALONG_LANE rolls the new keys into place
        # from ``bkv_sz_frm_cache`` on, so an overshort cached count would
        # overwrite cached keys).
        kv_left = jnp.maximum(kv_len - k_id, 0)
        if cfgs.serve.cache_only:
            # Every key comes from the cache; nothing is stitched.
            kv_left_frm_cache = kv_left
        elif cfgs.serve.attention_scope == configs.AttentionScope.STRIPED:
            k_len_global = (
                kv_lens_global_ref[safe_s_idx] if kv_lens_global_ref is not None else 0
            )
            page_size = cfgs.serve.page_size
            cp_size = cfgs.serve.cp_group_size
            rank = cp_rank_ref[0] if cp_rank_ref is not None else 0
            owns_token = (
                (k_len_global > 0)
                & (q_len == 1)
                & (((k_len_global - 1) // page_size) % cp_size == rank)
            )
            kv_left_frm_cache = jnp.where(
                owns_token, jnp.maximum(kv_left - q_len, 0), kv_left
            )
        else:
            kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        kv_left_frm_new = jnp.maximum(kv_left - kv_left_frm_cache, 0)

        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, cfgs.bkv_sz)
        bkv_sz_frm_new = jnp.minimum(kv_left_frm_new, cfgs.bkv_sz - bkv_sz_frm_cache)
        new_kv_len_start = q_end - kv_left_frm_new

        bkv_sz_frm_cache_list.append(bkv_sz_frm_cache)
        bkv_sz_valid_list.append(bkv_sz_frm_cache + bkv_sz_frm_new)
        new_kv_len_start_list.append(new_kv_len_start)

    # Step 2: Fetch inputs.
    q_p = cfgs.aligned_num_q_heads_per_kv_head // cfgs.serve.packing_q
    q_ref = q_vref.bitcast(jnp.uint32).reshape(-1, cfgs.aligned_q_head_dim)

    # The transposed tile reads q only when it rebuilds Q^T (once per q block),
    # one KV head at a time.
    if cfgs.use_transposed:
        lazy_q = transposed.LazyQ(q_ref, cfgs.bq_sz * q_p, cfgs.serve.dtype_q)
    else:
        q_loaded = utils.strided_load(
            q_ref,
            0,
            cfgs.batch_size * cfgs.model.num_kv_heads * cfgs.bq_sz * q_p,
            1,
            dtype=cfgs.serve.dtype_q,
        )
        q = q_loaded.reshape(
            cfgs.batch_size,
            cfgs.model.num_kv_heads,
            cfgs.bq_sz * cfgs.aligned_num_q_heads_per_kv_head,
            cfgs.aligned_q_head_dim,
        )
        if cfgs.aligned_q_head_dim != cfgs.aligned_kv_head_dim:
            q = q[..., : cfgs.aligned_kv_head_dim]

    # We want to load k, v from (batch, bkv_sz, bkv_stride, kv_packing, d)
    # where bkv_stride ~= num_kv_heads * 2 // kv_packing
    # to 2x (batch, num_kv_heads, bkv_sz, d)
    # We use strided_load to avoid the expensive transpose.
    k_b = []
    v_b = []

    # guard_new_kv: multi-row q blocks stitch only where their block holds new tokens
    # (a block read wholly from the cache stitches to itself).
    guard_stitch = (
        cfgs.serve.guard_new_kv
        and cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        and cfgs.bq_sz > 1
    )
    if guard_stitch:
        for b_idx in range(cfgs.batch_size):

            @pl.when(bkv_sz_frm_cache_list[b_idx] < cfgs.bkv_sz)
            def _(b_idx=b_idx):
                if cfgs.serve.skip_zero_roll_stitch:
                    stitch_utils.stitch_store_new_kv_lane_unless_aligned(
                        kv_in_vref,
                        b_idx,
                        bkv_sz_frm_cache_list[b_idx],
                        new_kv_len_start_list[b_idx],
                        cfgs=cfgs,
                    )
                    return
                res = stitch_utils.stitch_new_kv_lane(
                    kv_in_vref,
                    b_idx,
                    bkv_sz_frm_cache_list[b_idx],
                    new_kv_len_start_list[b_idx],
                    cfgs=cfgs,
                )
                stitch_utils.store_new_kv_lane(kv_in_vref, b_idx, res, cfgs=cfgs)

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        n_unguarded = 0 if guard_stitch else cfgs.batch_size
        if cfgs.serve.skip_zero_roll_stitch and cfgs.bq_sz > 1:
            for b_idx in range(n_unguarded):
                stitch_utils.stitch_store_new_kv_lane_unless_aligned(
                    kv_in_vref,
                    b_idx,
                    bkv_sz_frm_cache_list[b_idx],
                    new_kv_len_start_list[b_idx],
                    cfgs=cfgs,
                )
            n_unguarded = 0
        stitch_results = []
        for b_idx in range(n_unguarded):
            res = stitch_utils.stitch_new_kv_lane(
                kv_in_vref,
                b_idx,
                bkv_sz_frm_cache_list[b_idx],
                new_kv_len_start_list[b_idx],
                cfgs=cfgs,
            )
            stitch_results.append(res)
        for b_idx in range(n_unguarded):
            stitch_utils.store_new_kv_lane(
                kv_in_vref,
                b_idx,
                stitch_results[b_idx],
                cfgs=cfgs,
            )
        pack_dim = cfgs.aligned_kv_head_dim // cfgs.serve.packing_kv
        guard_mask_v = cfgs.serve.mask_invalid_v and cfgs.bq_sz > 1
        token = (
            lax.broadcasted_iota(jnp.int32, (pack_dim, cfgs.bkv_sz), 1)
            if cfgs.serve.mask_invalid_v and not guard_mask_v
            else None
        )
        for b_idx in range(cfgs.batch_size):
            valid = (
                _compute_valid_kv_mask(
                    token, b_idx, bkv_sz_valid_list, kv_new_start_left, kv_len_left
                )
                if token is not None
                else None
            )
            ks = []
            vs_u32 = []
            for kv_head in range(cfgs.model.num_kv_heads):
                k_slice = kv_in_vref.at[b_idx, kv_head * 2].bitcast(jnp.uint32)
                v_slice = kv_in_vref.at[b_idx, kv_head * 2 + 1].bitcast(jnp.uint32)
                target_shape = (-1, cfgs.bkv_sz + 2 * cfgs.serve.page_size)
                k_head_ref = k_slice.reshape(target_shape)
                v_head_ref = v_slice.reshape(target_shape)

                k_head_loaded = utils.strided_load(
                    k_head_ref, 0, pack_dim, 1, dtype=cfgs.serve.dtype_kv
                )
                v_head_u32 = utils.strided_load(v_head_ref, 0, pack_dim, 1)[
                    :, : cfgs.bkv_sz
                ]
                if valid is not None:
                    # SEQ_ALONG_LANE packs channels of one token together. Mask
                    # the uint32 words before bitcasting so invalid lanes cannot
                    # introduce NaNs into PV.
                    v_head_u32 = jnp.where(
                        valid, v_head_u32, jnp.zeros_like(v_head_u32)
                    )

                k_head = k_head_loaded[:, : cfgs.bkv_sz]
                ks.append(k_head.reshape(cfgs.aligned_kv_head_dim, cfgs.bkv_sz))
                vs_u32.append(v_head_u32)

            if guard_mask_v:
                # Cached full KV blocks have all bkv_sz lanes valid; skip the
                # broadcasted_iota + per-head uint32 select completely (0-ULP exact).
                all_valid = _all_kv_tokens_valid(
                    b_idx,
                    cfgs.bkv_sz,
                    bkv_sz_valid_list,
                    kv_new_start_left,
                    kv_len_left,
                )

                def _mask_v_heads(v_list):
                    tok = lax.broadcasted_iota(jnp.int32, (pack_dim, cfgs.bkv_sz), 1)
                    v_mask = _compute_valid_kv_mask(
                        tok, b_idx, bkv_sz_valid_list, kv_new_start_left, kv_len_left
                    )
                    return [jnp.where(v_mask, vh, jnp.zeros_like(vh)) for vh in v_list]

                vs_u32 = lax.cond(all_valid, lambda x: x, _mask_v_heads, vs_u32)

            vs = [
                pltpu.bitcast(vh, cfgs.serve.dtype_kv).reshape(
                    cfgs.aligned_kv_head_dim, cfgs.bkv_sz
                )
                for vh in vs_u32
            ]
            k_b.append(jnp.stack(ks, axis=0))
            v_b.append(jnp.stack(vs, axis=0))
    else:
        token = (
            lax.broadcasted_iota(jnp.int32, (cfgs.bkv_sz, cfgs.aligned_kv_head_dim), 0)
            if cfgs.serve.mask_invalid_v
            else None
        )
        for b_idx in range(cfgs.batch_size):
            valid = (
                _compute_valid_kv_mask(
                    token, b_idx, bkv_sz_valid_list, kv_new_start_left, kv_len_left
                )
                if token is not None
                else None
            )
            heads_per_load = pl.cdiv(cfgs.serve.packing_kv, 2)
            ks = []
            vs = []
            for kv_head_start in range(0, cfgs.model.num_kv_heads, heads_per_load):
                bkv_lst = strided_load_bkv(
                    kv_in_vref,
                    b_idx,
                    kv_head_start * 2,
                    valid_mask=valid,
                    cfgs=cfgs,
                )
                ks.append(jnp.stack([k for k, _ in bkv_lst], axis=0))
                vs.append(jnp.stack([v for _, v in bkv_lst], axis=0))
            k, v = jnp.concat(ks, axis=0), jnp.concat(vs, axis=0)
            k = k.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)
            v = v.reshape(-1, cfgs.bkv_sz, cfgs.aligned_kv_head_dim)

            k = k[: cfgs.model.num_kv_heads]
            v = v[: cfgs.model.num_kv_heads]
            k_b.append(k)
            v_b.append(v)
    # Stack to (batch, num_heads, bkv_sz, num_lanes)
    k = jnp.stack(k_b, axis=0)
    v = jnp.stack(v_b, axis=0)

    if cfgs.serve.ones_v and not cfgs.use_transposed:
        # [B, KV, H, S] -> [B, KV, lanes, S]: the PV matmul then returns
        # sum(p) in the lanes above the head, for free on an MXU that pads H.
        assert cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        ones_rows = cfgs.acc_width - v.shape[-2]
        assert ones_rows > 0, v.shape
        v = jnp.concatenate(
            [v, jnp.ones((*v.shape[:-2], ones_rows, v.shape[-1]), v.dtype)],
            axis=-2,
        )

    if cfgs.use_transposed:
        if transposed.skips_pad_q(cfgs):
            # A partial q block (a sequence's last) skips its padded compute blocks.
            s_idx = jnp.maximum(0, schedule_ref.s_idx[step, 0])
            q_len = cu_q_lens_ref[s_idx + 1] - cu_q_lens_ref[s_idx]
            q_rows = q_len - schedule_ref.q_idx[step, 0] * cfgs.bq_sz
            # Only when at most half of the block's groups are live (see transposed.py).
            partial_q = q_rows <= transposed.skip_pad_q_max_rows(cfgs)
        else:
            q_rows = None
            partial_q = None
        transposed.refresh_qt(
            lazy_q,
            qt_scratch_ref,
            qkey_scratch_ref,
            schedule_ref.s_idx[step, 0],
            schedule_ref.q_idx[step, 0],
            cfgs=cfgs,
            q_rows=q_rows,
            partial_q=partial_q,
        )
        run_tile = functools.partial(
            transposed.tile,
            step,
            k,
            v,
            schedule_ref,
            m_scratch_ref,
            acc_scratch_ref,
            qt_scratch_ref,
            processed_q_len=processed_q_len[0],
            processed_kv_len=processed_kv_len[0],
            cfgs=cfgs,
            vt_ref=vt_scratch_ref,
            acc_pool=acc_pool,
        )
        if transposed.skips_pad_q(cfgs):
            run_full_q = run_tile

            def run_tile(apply_mask):
                pl.when(partial_q)(
                    lambda: run_full_q(apply_mask=apply_mask, q_rows=q_rows)
                )
                pl.when(jnp.logical_not(partial_q))(
                    lambda: run_full_q(apply_mask=apply_mask)
                )

        if not cfgs.serve.skip_full_tile_mask:
            run_tile(apply_mask=True)
        else:
            full_tile = _full_tile(
                step, schedule_ref, processed_q_len, processed_kv_len, cfgs
            )
            pl.when(full_tile)(lambda: run_tile(apply_mask=False))
            masked = jnp.logical_not(full_tile)
            # Static-offset masked tiles (`tile_tri`) expand straight-line code per
            # offset; skip them above 1536 keys/tile so wide-bkv kernels stay under
            # TPU7x's ~48.5K IMEM bundle cliff and fall through to the rolled path.
            _transposed_tri_max_bkv = 1536
            if (
                cfgs.bkv_sz <= _transposed_tri_max_bkv
                and cfgs.serve.transposed_tri
                and not transposed_streams.use_streams_mxu(cfgs)
            ):
                # Masked tiles of a whole q block at a static query - key offset.
                s_tri = jnp.maximum(0, schedule_ref.s_idx[step, 0])
                q_rows_tri = (
                    cu_q_lens_ref[s_tri + 1]
                    - cu_q_lens_ref[s_tri]
                    - schedule_ref.q_idx[step, 0] * cfgs.bq_sz
                )
                tri_ok = jnp.logical_and(
                    jnp.logical_and(masked, q_rows_tri >= cfgs.bq_sz),
                    schedule_ref.s_idx[step, 0] != -1,
                )
                rel = processed_q_len[0] - processed_kv_len[0]
                for r in transposed.tri_offsets(cfgs):
                    hit = jnp.logical_and(tri_ok, rel == r)
                    pl.when(hit)(
                        functools.partial(
                            transposed.tile_tri,
                            k,
                            v,
                            acc_scratch_ref,
                            qt_scratch_ref,
                            rel=r,
                            cfgs=cfgs,
                            vt_ref=vt_scratch_ref,
                        )
                    )
                    masked = jnp.logical_and(masked, jnp.logical_not(hit))
            pl.when(masked)(lambda: run_tile(apply_mask=True))
        transposed.store_tile(
            step,
            schedule_ref,
            acc_scratch_ref,
            o_vref,
            cfgs=cfgs,
            tok_ref=tok_scratch,
            q_rows=q_rows,
            partial_q=partial_q,
        )
        return

    # Step 3: Perform compute, then step 4: write back outputs.
    fast_tiles = (
        cfgs.serve.skip_full_tile_mask
        and cfgs.batch_size == 1
        and kv_len_left is None
        and kv_new_start_left is None
        and global_q_k_gap is None
    )
    # exp2 folds sm_scale * log2e into q, which is not a power of two: bf16 q rounds.
    fold_sm_scale = (
        fast_tiles
        and cfgs.serve.scale_q is None
        and math.frexp(cfgs.model.sm_scale)[0] == 0.5
    ) or (cfgs.serve.exp2_softmax and cfgs.serve.scale_q is None)

    def compute_and_store(apply_mask: bool):
        m_val = m_scratch_ref[...]
        l_val = l_scratch_ref[...]
        acc_val = acc_scratch_ref[...]

        l_new_list = []
        m_new_list = []
        acc_new_list = []

        prev_p = prev_alpha_list = prev_q_slice = None
        for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
            bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
            q_start = bq_start * cfgs.aligned_num_q_heads_per_kv_head
            q_end = bq_end * cfgs.aligned_num_q_heads_per_kv_head
            q_slice = slice(q_start, q_end)

            p, alpha_list, m_next, l_next, m_lanes, l_carry = (
                flash_attention.flash_attention_qk_softmax(
                    step,
                    q[:, :, q_slice],
                    k,
                    m_val[:, q_slice],
                    l_val[:, q_slice],
                    schedule_ref.is_last_k,
                    processed_q_len=processed_q_len,
                    processed_kv_len=processed_kv_len,
                    cfgs=cfgs,
                    bq_start=bq_start,
                    kv_len_left=kv_len_left,
                    global_q_k_gap=global_q_k_gap,
                    kv_new_start_left=kv_new_start_left,
                    apply_mask=apply_mask,
                    fold_sm_scale=fold_sm_scale,
                )
            )
            m_scratch_ref[:, q_slice] = m_next
            if not cfgs.serve.ones_v:
                l_scratch_ref[:, q_slice] = l_carry
            l_new_list.append(l_next)
            m_new_list.append(m_lanes)

            if prev_p is not None:
                o_next, o_carry = flash_attention.flash_attention_pv(
                    prev_p,
                    v,
                    prev_alpha_list,
                    acc_val[:, prev_q_slice],
                    step,
                    schedule_ref.is_last_k,
                    cfgs=cfgs,
                )
                acc_scratch_ref[:, prev_q_slice] = o_carry
                acc_new_list.append(o_next)

            prev_p = p
            prev_alpha_list = alpha_list
            prev_q_slice = q_slice

        assert prev_p is not None
        o_next, o_carry = flash_attention.flash_attention_pv(
            prev_p,
            v,
            prev_alpha_list,
            acc_val[:, prev_q_slice],
            step,
            schedule_ref.is_last_k,
            cfgs=cfgs,
        )
        acc_scratch_ref[:, prev_q_slice] = o_carry
        acc_new_list.append(o_next)

        l_next = jnp.concatenate(l_new_list, axis=2)
        acc_next = jnp.concatenate(acc_new_list, axis=2)
        m_lanes = None
        if cfgs.model.has_attention_sink or cfgs.serve.return_lse:
            m_lanes = jnp.concatenate(m_new_list, axis=2)

        calculate_and_store_out(
            step,
            schedule_ref,
            acc_next,
            l_next,
            o_vref,
            m_list=m_lanes,
            sink_ref=sink_ref,
            lse_vref=lse_vref,
            lse_stage_ref=lse_stage_ref,
            cfgs=cfgs,
        )

    if not fast_tiles:
        compute_and_store(apply_mask=True)
        return
    full_tile = _full_tile(step, schedule_ref, processed_q_len, processed_kv_len, cfgs)

    @pl.when(full_tile)
    def _():
        compute_and_store(apply_mask=False)

    @pl.when(jnp.logical_not(full_tile))
    def _():
        compute_and_store(apply_mask=True)


def _full_tile(step, schedule_ref, processed_q_len, processed_kv_len, cfgs):
    # The tile needs no mask when its last key precedes its first query and, with
    # a sliding window, its last query still sees its first key.
    is_valid = schedule_ref.s_idx[step, 0] != -1
    first_q, first_k = processed_q_len[0], processed_kv_len[0]
    full_tile = jnp.logical_and(is_valid, first_q >= first_k + cfgs.bkv_sz - 1)
    if cfgs.model.sliding_window is not None:
        full_tile = jnp.logical_and(
            full_tile,
            first_q + cfgs.bq_sz - 1 - first_k < cfgs.model.sliding_window,
        )
    return full_tile


def _carry_scratch_shapes(cfgs: configs.RpaConfigs):
    if cfgs.use_transposed:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            (
                pltpu.VMEM(cfgs.mt_scratch_shape, dtype=jnp.float32),  # m, base 2
                pltpu.VMEM((1, 1, num_lanes), dtype=jnp.float32),  # l rides in acc
                pltpu.VMEM(cfgs.acct_scratch_shape, dtype=jnp.float32),  # O^T and l
                pltpu.VMEM(cfgs.qt_scratch_shape, dtype=cfgs.serve.dtype_kv),  # Q^T
                pltpu.SMEM((2,), dtype=jnp.int32),  # (s_idx, q_idx) of the cached Q^T
            )
            + (
                (pltpu.VMEM(cfgs.tok_scratch_shape, dtype=cfgs.serve.dtype_out),)
                if cfgs.serve.transposed_out_tok
                else ()
            )
            + (
                (pltpu.VMEM(cfgs.vt_scratch_shape, dtype=jnp.bfloat16),)
                if cfgs.use_vt_scratch
                else ()
            )
        )
    # ones_v carries l in acc: a bf16 l stops growing once it exceeds ~256x a
    # tile's row sum.
    dtype = jnp.float32 if cfgs.serve.ones_v else cfgs.serve.dtype_out
    return (
        pltpu.VMEM(cfgs.lm_scratch_shape, dtype=dtype),  # m
        pltpu.VMEM(cfgs.lm_scratch_shape, dtype=dtype),  # l
        pltpu.VMEM(cfgs.acc_scratch_shape, dtype=dtype),  # acc
    )


# Define main kernel.


def create_allocs(
    kv_cache_hbm_ref: jax.Ref,
    o_hbm_ref: jax.Ref,
    lse_hbm_ref: jax.Ref | None,
    cfgs: configs.RpaConfigs,
) -> tuple[
    bref_override.BatchingQRef,
    bref_override.KVBufferedRefSeqAlongLane
    | bref_override.KVBufferedRefHeadAlongSublane,
    bref_override.BatchingORef,
    bref_override.BatchingLSERef | None,
]:
    kv_cache_spec = pl.BlockSpec(
        block_shape=cfgs.kv_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=cfgs.n_buffer, use_lookahead=True),
    )
    q_spec = pl.BlockSpec(
        block_shape=cfgs.q_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=cfgs.n_buffer, use_lookahead=True),
    )
    o_spec = pl.BlockSpec(
        block_shape=cfgs.q_vmem_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=False),
    )

    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        kv_cache_alloc_cls = bref_override.KVBufferedRefSeqAlongLane
    else:
        kv_cache_alloc_cls = bref_override.KVBufferedRefHeadAlongSublane

    kv_cache_alloc = kv_cache_alloc_cls.input_output(
        spec=kv_cache_spec,
        dtype_or_type=kv_cache_hbm_ref,
        buffer_count=cfgs.n_buffer,
        use_lookahead=True,
        cfgs=cfgs,
    )
    q_alloc = bref_override.BatchingQRef.input(
        spec=q_spec,
        dtype_or_type=o_hbm_ref,
        buffer_count=cfgs.n_buffer,
        use_lookahead=True,
        cfgs=cfgs,
    )
    o_alloc = bref_override.BatchingORef.output(
        spec=o_spec,
        dtype_or_type=o_hbm_ref,
        buffer_count=2,
        use_lookahead=False,
        cfgs=cfgs,
    )
    lse_alloc = None
    if lse_hbm_ref is not None:
        lse_alloc = bref_override.BatchingLSERef.output(
            spec=pl.BlockSpec(
                block_shape=cfgs.lse_vmem_shape,
                memory_space=pltpu.VMEM,
                index_map=lambda i: (i,),
                pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=False),
            ),
            dtype_or_type=lse_hbm_ref,
            buffer_count=2,
            use_lookahead=False,
            cfgs=cfgs,
        )

    return q_alloc, kv_cache_alloc, o_alloc, lse_alloc


def get_kernel_name(cfgs: configs.RpaConfigs) -> str:
    name = f"RPA{cfgs.mode.symbol}-p{cfgs.serve.page_size}"
    name += f"-b{cfgs.batch_size}-q{cfgs.bq_sz}-k{cfgs.bkv_sz}"
    if cfgs.model.sliding_window:
        name += f"-sw{cfgs.model.sliding_window}"
    if cfgs.model.has_attention_sink:
        name += "-sink"
    if cfgs.serve.attention_scope == configs.AttentionScope.CACHE_ONLY:
        name += "-co"
    elif cfgs.serve.attention_scope == configs.AttentionScope.STRIPED:
        name += "-striped"
    elif cfgs.serve.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
        name += "-new"
    if cfgs.serve.skip_kv_write:
        name += "-nowb"
    if cfgs.serve.return_lse:
        name += "-lse"
    if cfgs.serve.cp_group_size is not None:
        name += f"-cp{cfgs.serve.cp_group_size}"
    if cfgs.use_transposed:
        name += "-tr"
        if cfgs.serve.skip_pad_q:
            name += "-spq"
        if cfgs.serve.no_max:
            name += "-nm"
        if cfgs.serve.transposed_tri:
            name += "-tri"
        if cfgs.serve.transposed_out_tok:
            name += "-otok"
        if cfgs.serve.transposed_kv_loop:
            name += "-kvl"
        if cfgs.serve.transposed_streams_fused:
            name += (
                f"-sf{cfgs.serve.transposed_stream_piece}"
                f"v{cfgs.serve.transposed_valu_exp2_every}"
            )
    elif cfgs.serve.no_max:
        name += "-nm"
    if cfgs.serve.guard_new_kv:
        name += "-gkv"
    if cfgs.serve.skip_zero_roll_stitch:
        name += "-zrs"
    if cfgs.serve.kv_cache_row0 is not None:
        name += f"-row{cfgs.serve.kv_cache_row0}"
    elif cfgs.serve.dynamic_kv_cache_row0:
        name += "-rowdyn"
    return name


def get_kernel_metadata(
    cfgs: configs.RpaConfigs,
) -> dict[str, str | int | float]:
    cfgs_dict = dataclasses.asdict(cfgs)
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
        opt_in = key.removeprefix("serve.")
        if (
            key.startswith("serve.")
            and opt_in in configs.OPT_IN_SERVE_DEFAULTS
            and val == configs.OPT_IN_SERVE_DEFAULTS[opt_in]
        ):
            continue  # off keeps the existing callers' kernels unchanged
        if not isinstance(val, str | int | float):
            val = str(val)
        ret[key] = val
    return ret


def rpa_kernel(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    schedule_hbm: schedule.RpaSchedule,
    q_hbm: jax.Array,
    new_kv_hbm: jax.Array,
    kv_cache_hbm: jax.Array,
    attention_sink: jax.Array | None,
    *,
    cfgs: configs.RpaConfigs,
    lse_hbm: jax.Array | None = None,
    cp_rank: jax.Array | None = None,
    kv_lens_global: jax.Array | None = None,
    kv_cache_row0: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Perform batched ragged paged attention with scheduler data.

    Args:
        cu_q_lens: [max_num_seqs + 1]. Cumulative sum of each sequence's query
            length. queries[a:b], keys[a:b], and values[a:b] where a=cu_q_lens[i] and
            b=cu_q_lens[i+1] represents q/k/v of sequence i.
        kv_lens: [max_num_seqs]. Existing kv cache length of each sequence.
        page_indices: [max_num_seqs * pages_per_seqs]. kv cache page table of each
            sequence.
        schedule_hbm: Output of scheduler kernel. It informs which: 1. seqs 2. q
            block 3. kv block that should be processed at a given step.
        q_hbm: [max_num_tokens, num_q_heads_per_kv_heads, cdiv(num_kv_heads,
            q_packing), q_packing, head_dim]. Output of q projection that has been
            pre-processed to align with existing kv cache data layout.
        new_kv_hbm: [max_num_tokens, cdiv(num_kv_heads * 2, kv_packing), kv_packing,
            head_dim]. Output of k & v projection that has been pre-processed to align
            with existing kv cache data layout.
        kv_cache_hbm: [num_pages, page_size, cdiv(num_kv_heads * 2, kv_packing),
            kv_packing, head_dim]. Stores existing kv cache data where k & vs are
            concatenated along num kv heads dim.
        attention_sink: [num_kv_heads, period, 128] f32 or None. Per-row sink
            logits from `wrapper.prepare_attention_sink`.
        cfgs: Configuration of the kernel.
        lse_hbm: [num_kv_heads, max_num_tokens, 1, num_lanes] f32 with
            return_lse, else None. Lane g holds aligned q head g.
        cp_rank: [1] with cp_group_size, else None.
        kv_lens_global: [max_num_seqs] with cp_group_size, else None.

    Returns:
        out: [max_num_tokens, num_q_heads, head_dim]. Output of self attention.
        new_kv_cache: [num_pages, page_size, num_kv_heads // kv_packing, kv_packing,
            head_dim]. Result of new kv cache where k & vs are
            concatenated along num kv heads dim.
        lse: the updated lse_hbm, or None.
    """

    def ragged_paged_attention_pipeline(
        # Scalar prefetch.
        cu_q_lens_ref: jax.Ref,
        kv_lens_ref: jax.Ref,
        page_indices_ref: jax.Ref,
        # Scalar prefetch with cp_group_size, None otherwise.
        cp_rank_ref: jax.Ref | None,
        kv_lens_global_ref: jax.Ref | None,
        # Scalar prefetch with dynamic_kv_cache_row0, None otherwise.
        kv_cache_row0_ref: jax.Ref | None,
        # Inputs.
        schedule_hbm_ref: schedule.RpaSchedule,
        q_hbm_ref: jax.Ref,
        new_kv_hbm_ref: jax.Ref,
        kv_cache_hbm_ref: jax.Ref,
        sink_ref: jax.Ref | None,
        lse_hbm_ref: jax.Ref | None,
        # Outputs.
        o_hbm_ref: jax.Ref,
        o_kv_cache_hbm_ref: jax.Ref,
        o_lse_hbm_ref: jax.Ref | None,
    ):

        del o_kv_cache_hbm_ref, o_lse_hbm_ref

        q_alloc, kv_cache_alloc, o_alloc, lse_alloc = create_allocs(
            kv_cache_hbm_ref, q_hbm_ref, lse_hbm_ref, cfgs
        )
        # The LSE output exists only with return_lse; None adds no buffer.
        lse_spec = None if lse_alloc is None else lse_alloc.spec

        actual_steps = schedule_hbm_ref.actual_steps[0]
        num_safe_step_iterations = pl.cdiv(actual_steps, cfgs.max_steps_ub)

        # Allocate dual-MXU ACC refs once at the outermost pallas_call scope
        # (outside @pl.with_scoped, @pl.loop, emit_pipeline, and pl.when) so
        # every lowered copy of rpa_body reuses the same <= 100/128-entry pool.
        use_streams_pool = transposed_streams.use_streams_mxu(cfgs)
        acc_pool = (
            transposed_streams.MxuAccPool.create(
                bkv=cfgs.bkv_sz,
                acc_rows=cfgs.acct_scratch_shape[1],
                piece=cfgs.serve.transposed_stream_piece,
            )
            if use_streams_pool
            else None
        )

        @pl.with_scoped(
            final_allocs=(q_alloc, kv_cache_alloc, o_alloc, lse_alloc),
            schedule_ref=schedule.RpaSchedule.create_shape_dtype(cfgs).scratch_shapes(),
            dma_sem=pltpu.SemaphoreType.DMA((1,)),
            scratches=_carry_scratch_shapes(cfgs),
            lse_stage=(
                pltpu.VMEM(cfgs.lse_stage_shape, dtype=jnp.float32)
                if cfgs.serve.return_lse and cfgs.bq_sz > 1
                else None
            ),
        )
        def _run(final_allocs, schedule_ref, dma_sem, scratches, lse_stage):
            # Initialize KV cache to zeros.
            # When performing p * v, we perform causal masking on lhs (p) by zeroing
            # out columns that should not be processed for a given row. Even if we
            # don't perform masking on rows of rhs (v), the output is still correct
            # since result of multiplication will be zero thanks zero on lhs. However,
            # this assumption does not hold if a row of rhs has NaNs. To avoid this,
            # we initialize scratch memory with non-zero values. Even if the scratch
            # memory is storing kv cache from previous step, as long as the data is
            # not NaNs, there will be no numeric concerns.

            scratches[0][...] = jnp.full_like(scratches[0], -jnp.inf)
            scratches[1][...] = jnp.zeros_like(scratches[1])
            scratches[2][...] = jnp.zeros_like(scratches[2])
            if cfgs.use_transposed:
                # No (sequence, q block) owns the Q^T scratch yet.
                scratches[4][0] = -1
                scratches[4][1] = -1

            num_lanes = pltpu.get_tpu_info().num_lanes
            kv_alloc = final_allocs[1]
            kv_ref_flat = kv_alloc.window_ref.bitcast(jnp.uint32).reshape(-1, num_lanes)
            kv_ref_flat[...] = jnp.zeros_like(kv_ref_flat)
            # Q rows past a block's q_sz keep stale VMEM. A NaN there turns the
            # same rows of later blocks to NaN through 0 * NaN in l/acc.
            q_window = final_allocs[0].window_ref
            q_ref_flat = q_window.bitcast(jnp.uint32).reshape(-1, num_lanes)
            q_ref_flat[...] = jnp.zeros_like(q_ref_flat)

            def execute_schedule_chunk(start_step, num_steps):
                # All reads are aligned to 128 and some extra steps are copied in the
                # process.
                aligned_start_step = (start_step // 128) * 128
                prefix_steps = start_step - aligned_start_step

                flat_hbm = jax.tree_util.tree_leaves(schedule_hbm_ref)
                flat_smem = jax.tree_util.tree_leaves(schedule_ref)
                dma_list = []
                for h, s in zip(flat_hbm, flat_smem):
                    if jax.typeof(h).memory_space == pltpu.HBM:
                        element_size = s.shape[0] // cfgs.max_steps_ub
                        read_size = element_size * (num_steps + prefix_steps)
                        read_size = utils.align_to(read_size, 1024)
                        read_size = jnp.minimum(read_size, s.shape[0])

                        src_off = element_size * aligned_start_step
                        src_off = pl.multiple_of(src_off, 128)

                        copy = pltpu.make_async_copy(
                            h.at[pl.ds(src_off, read_size)],
                            s.at[pl.ds(0, read_size)],
                            dma_sem.at[0],
                        )
                        copy.start()
                        dma_list.append(copy)
                jax.tree.map(lambda x: x.wait(), dma_list)

                pipeline_func = pltpu.emit_pipeline(
                    body=functools.partial(
                        rpa_body,
                        cfgs=cfgs,
                        acc_pool=acc_pool,
                        cu_q_lens_ref=cu_q_lens_ref,
                        kv_lens_ref=kv_lens_ref,
                        sink_ref=sink_ref,
                        cp_rank_ref=cp_rank_ref,
                        kv_lens_global_ref=kv_lens_global_ref,
                    ),
                    grid=(num_steps + prefix_steps,),
                    in_specs=(q_alloc.spec, kv_cache_alloc.spec),
                    out_specs=(o_alloc.spec, lse_spec),
                )
                kv_pipeline_in = (
                    kv_cache_hbm_ref,
                    new_kv_hbm_ref,
                    schedule_ref,
                    page_indices_ref,
                )
                if kv_cache_row0_ref is not None:
                    kv_pipeline_in = (*kv_pipeline_in, kv_cache_row0_ref)
                pipeline_func(
                    (q_hbm_ref, schedule_ref),
                    kv_pipeline_in,
                    (o_hbm_ref, schedule_ref),
                    None if lse_alloc is None else (lse_hbm_ref, schedule_ref),
                    scratches=(schedule_ref,) + scratches + (lse_stage,),
                    allocations=final_allocs,
                )

            @pl.loop(0, num_safe_step_iterations)
            def loop_body(step_idx):
                start = step_idx * cfgs.max_steps_ub
                rem = actual_steps % cfgs.max_steps_ub
                last_step_size = jnp.where(rem == 0, cfgs.max_steps_ub, rem)
                is_last_step = step_idx == num_safe_step_iterations - 1
                size = jnp.where(is_last_step, last_step_size, cfgs.max_steps_ub)

                execute_schedule_chunk(start, size)

        _run()

    scalar_prefetches: tuple[jax.Array, ...] = (cu_q_lens, kv_lens, page_indices)
    has_cp = cfgs.serve.cp_group_size is not None
    has_row0 = cfgs.serve.dynamic_kv_cache_row0
    if has_cp:
        scalar_prefetches += (cp_rank, kv_lens_global)
    if has_row0:
        if (
            kv_cache_row0 is None
            or kv_cache_row0.shape != (1,)
            or kv_cache_row0.dtype != jnp.int32
        ):
            raise ValueError(
                "dynamic_kv_cache_row0 requires int32 kv_cache_row0 of shape (1,)."
            )
        scalar_prefetches += (kv_cache_row0,)
    elif kv_cache_row0 is not None:
        raise ValueError("kv_cache_row0 requires dynamic_kv_cache_row0=True.")

    def kernel(*refs):
        pos = 3
        if has_cp:
            cp_r, kv_g = refs[pos], refs[pos + 1]
            pos += 2
        else:
            cp_r, kv_g = None, None
        if has_row0:
            row0_r = refs[pos]
            pos += 1
        else:
            row0_r = None
        return ragged_paged_attention_pipeline(
            refs[0], refs[1], refs[2], cp_r, kv_g, row0_r, *refs[pos:]
        )

    num_pre_leaves = len(scalar_prefetches)
    num_sched_leaves = len(jax.tree_util.tree_leaves(schedule_hbm))
    q_hbm_idx = num_pre_leaves + num_sched_leaves
    kv_cache_hbm_idx = q_hbm_idx + 2
    input_output_aliases = {q_hbm_idx: 0, kv_cache_hbm_idx: 1}
    lse_hbm_spec = None
    if lse_hbm is not None:
        lse_hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        # The optional sink table sits between kv_cache_hbm and lse_hbm.
        lse_hbm_idx = kv_cache_hbm_idx + 1 + int(attention_sink is not None)
        input_output_aliases[lse_hbm_idx] = 2

    return pl.pallas_call(
        kernel,
        out_shape=[q_hbm, kv_cache_hbm, lse_hbm],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_pre_leaves,
            in_specs=[
                schedule_hbm.in_specs(),
                pl.BlockSpec(memory_space=pltpu.HBM),  # q_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # new_kv_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # kv_cache_hbm_ref
                (
                    None
                    if attention_sink is None
                    else pl.BlockSpec(memory_space=pltpu.VMEM)
                ),  # sink_ref
                lse_hbm_spec,  # lse_hbm_ref
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_o_hbm_ref
                pl.BlockSpec(memory_space=pltpu.HBM),  # aliased_kv_cache_hbm_ref
                lse_hbm_spec,  # aliased_lse_hbm_ref
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=cfgs.vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        input_output_aliases=input_output_aliases,
        name=get_kernel_name(cfgs),
        metadata=get_kernel_metadata(cfgs),
    )(
        *scalar_prefetches,
        schedule_hbm,
        q_hbm,
        new_kv_hbm,
        kv_cache_hbm,
        attention_sink,
        lse_hbm,
    )
