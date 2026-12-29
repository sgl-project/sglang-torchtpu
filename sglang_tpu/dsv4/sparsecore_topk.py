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
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v4/sparsecore_topk.py
"""Exact top-k over fp32 score rows on SparseCore.

Single-stage multi-subcore selection with VMEM_SHARED global histogram:
1. For any batch size B (including B = 1, 2, 4, 8, 16, 32) and N in 2048..256K,
   rows are partitioned into P slices across up to 16 subcores per SparseCore.
2. When P == 1, all 32 subcores independently find the top-k on their full row
   in lock-free, single-subcore mode.
3. When P > 1, groups of P subcores on the same SparseCore cooperatively build
   and refine a global radix histogram in ``VMEM_SHARED`` to find the exact
   global threshold and emit only the final k winners directly to HBM in a
   single stage.
4. Either way, a subcore fetches only the first ``row_lengths`` words of its
   row (its share of them when P > 1), not the full width N: N follows
   max-model-len, and rows are usually far shorter.

Output rows are the top-k column indices in ascending order, ``-1``
suffix-padded, matching an exact top-k over the given scores as a set (equal
boundary scores may be broken differently). ``-inf`` scores and positions at
or beyond ``row_lengths`` are never selected. NaNs are unsupported.
"""

import functools
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

LANES = 16
NUM_BUCKETS = 256
# Half of a subcore's slice buffer, in 32-bit words (128KB of the 512KB tile
# memory). Parts up to this long are double-buffered across waves; a longer part
# (up to twice this) fills the whole buffer and is fetched single-buffered.
MAX_SLICE_WORDS = 32 * 1024
# Width step of the short-row buckets.
SHORT_ROW_BUCKET = 4096
# Long-row bucket widths are 3 * 2**m and 4 * 2**m times this.
LONG_ROW_BUCKET = 16 * 1024
# Unroll factor for the loops that walk the whole resident slice.
SCAN_UNROLL = 8

L0_SHIFT = 24
REFINEMENT_LEVELS = ((16, 0xFF), (8, 0xFF), (0, 0xFF))
MONO_MASK = 0x7FFFFFFF
BITS_NEG_INF = int(np.array(-np.inf, np.float32).view(np.int32))
KEY_NEG_INF = int(np.int32(BITS_NEG_INF) ^ np.int32(0x7FFFFFFF))


def _cdiv(a, b):
    return (a + b - 1) // b


def _align_to(x, a):
    return _cdiv(x, a) * a


def _cdiv_dyn(x):
    return jnp.right_shift(x + (LANES - 1), 4)


def _topk_body(
    scores_hbm,  # i32[(b or padded_b) * p * slice_len] (fp32 score bits)
    lengths_hbm,  # i32[padded_b + LANES]; the DCP merge: i32[padded_b * LANES]
    out_hbm,  # i32[padded_b * k]
    keys_hbm,  # i32[padded_b * k] | None
    glob_vmem,
    rowbuf_vmem,
    keybuf_vmem,
    peer_hist_vmem,
    peer_idx_vmem,
    peer_key_vmem,
    shared_hist_vmem,
    shared_counts_vmem,
    shared_idx_vmem,
    shared_key_vmem,
    meta_vmem,
    slices_vmem,
    slice_sems,
    *,
    b: int,
    n: int,
    k: int,
    p: int = 1,
    slice_len: int,
    num_waves: int,
    write_empty: bool,
    return_scores: bool,
    local_idxs_hbm: Any = None,
    row_stride: int | None = None,
    num_sc_cores: int = 2,
):
    dcp_merge = local_idxs_hbm is not None
    num_subcores = 16
    core = lax.axis_index("core")
    sub = lax.axis_index("subcore")
    flat = core * num_subcores + sub

    groups_per_core = num_subcores // p
    groups_per_chip = num_sc_cores * groups_per_core
    if p == num_subcores:
        group_id = jnp.int32(0)
        s = sub
        group_base = jnp.int32(0)
    else:
        group_id = jnp.right_shift(sub, int(np.log2(p)))
        s = jnp.bitwise_and(sub, jnp.int32(p - 1))
        group_base = group_id * p
    col_base = s * slice_len

    lane_iota = jnp.arange(LANES, dtype=jnp.int32)
    neg_inf_key = jnp.int32(KEY_NEG_INF)

    def vec_at(ref, idx):
        return ref[pl.ds(idx, LANES)][0]

    def monotone_key(bits):
        m = jnp.bitwise_and(jnp.right_shift(bits, 31), jnp.int32(MONO_MASK))
        return jnp.bitwise_xor(bits, m)

    def key_window(prefix, shift):
        """Scalar bounds of the key range ``key >> shift == prefix``."""
        lo = jnp.left_shift(prefix, shift)
        hi = jnp.bitwise_or(lo, jnp.left_shift(jnp.int32(1), shift) - 1)
        return jnp.maximum(lo, neg_inf_key + 1) - 1, jnp.maximum(hi, neg_inf_key)

    def zero_hist(bound):
        def body(i):
            glob_vmem[pl.ds(i * LANES, LANES)] = jnp.zeros((LANES,), jnp.int32)

        plsc.parallel_loop(0, bound, unroll=8)(body)

    def hist_add(bucket, mask):
        """Accumulates one chunk's bucket counts into the histogram."""
        dup, last = plsc.scan_count(bucket, mask=mask)
        plsc.addupdate_scatter(glob_vmem, (bucket,), dup, mask=last)

    def sync_and_reduce_hist(slot: int, active_hist):
        """Syncs per-subcore histograms via VMEM_SHARED, reducing across P slices."""
        if p == 1:
            return

        @pl.when(active_hist)
        def _():
            dst_off = pl.multiple_of((slot * num_subcores + sub) * NUM_BUCKETS, LANES)
            pltpu.sync_copy(
                glob_vmem.at[pl.ds(0, NUM_BUCKETS)],
                shared_hist_vmem.at[pl.ds(dst_off, NUM_BUCKETS)],
            )

        plsc.subcore_barrier()

        @pl.when(active_hist)
        def _():
            src_off = pl.multiple_of(
                (slot * num_subcores + group_base) * NUM_BUCKETS, LANES
            )
            pltpu.sync_copy(
                shared_hist_vmem.at[pl.ds(src_off, p * NUM_BUCKETS)],
                peer_hist_vmem.at[pl.ds(0, p * NUM_BUCKETS)],
            )

            def init_hist(i):
                glob_vmem[pl.ds(i * LANES, LANES)] = peer_hist_vmem[
                    pl.ds(i * LANES, LANES)
                ]

            plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(init_hist)

            def add_peer(t):
                def add_chunk(i):
                    glob_vmem[pl.ds(i * LANES, LANES)] = (
                        glob_vmem[pl.ds(i * LANES, LANES)]
                        + peer_hist_vmem[pl.ds(t * NUM_BUCKETS + i * LANES, LANES)]
                    )

                plsc.parallel_loop(0, NUM_BUCKETS // LANES, unroll=8)(add_chunk)

            plsc.parallel_loop(1, p, unroll=1)(add_peer)

    def scan_glob(bound):
        def body(i, carry):
            c = plsc.cumsum(glob_vmem[pl.ds(i * LANES, LANES)]) + carry
            glob_vmem[pl.ds(i * LANES, LANES)] = c
            return c[LANES - 1]

        return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)

    def find_bucket(bound, thresh):
        def body(i, cnt):
            below = glob_vmem[pl.ds(i * LANES, LANES)] <= thresh
            return cnt + plsc.all_reduce_population_count(below)[0]

        return plsc.parallel_loop(0, bound, unroll=2, carry=jnp.int32(0))(body)

    def _run_step(
        scores_vmem,
        len_slice_vmem,
        out_vmem: Any = None,
        keys_vmem: Any = None,
        local_idxs_vmem: Any = None,
        *,
        w: Any = None,
        row_len: Any = None,
        col_lo: Any = None,
        col_cap: Any = None,
    ):
        """One wave. The wave loop passes the wave, its row length and this
        subcore's column range; the DCP merge's emit_pipeline reads them off
        the grid and the lengths block."""
        if w is None:
            w = pl.program_id(0)
        row = (
            w * (num_sc_cores * num_subcores) + flat
            if p == 1
            else w * groups_per_chip + core * groups_per_core + group_id
        )
        active = row < b
        if row_len is not None:
            row_eff_len = row_len
        elif dcp_merge:
            row_eff_len = jnp.int32(n)
        else:
            row_eff_len = jnp.minimum(vec_at(len_slice_vmem, 0), n)
        row_eff_len = jnp.where(active, row_eff_len, 0)
        lo = col_base if col_lo is None else col_lo

        if p == 1:
            i_hi = jnp.where(row_eff_len > 0, jnp.minimum(slice_len, row_eff_len), 0)
        else:
            cap = slice_len if col_cap is None else col_cap
            i_hi = jnp.clip(row_eff_len - lo, 0, cap)
        walk_chunks = _cdiv_dyn(i_hi)

        zero_hist(NUM_BUCKETS // LANES)

        @pl.when(i_hi > 0)
        def _():
            tail = (walk_chunks - 1) * LANES
            scores_vmem[pl.ds(tail, LANES)] = jnp.where(
                tail + lane_iota < i_hi,
                scores_vmem[pl.ds(tail, LANES)],
                jnp.int32(BITS_NEG_INF),
            )

            def hist0_body(i):
                key = monotone_key(scores_vmem[pl.ds(i * LANES, LANES)])
                scores_vmem[pl.ds(i * LANES, LANES)] = key
                bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
                hist_add(bucket, key > neg_inf_key)

            plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

        sync_and_reduce_hist(0, active)

        total = scan_glob(NUM_BUCKETS // LANES)
        keep_all = total <= k

        b_star = find_bucket(NUM_BUCKETS // LANES, total - k)
        cum_at = vec_at(glob_vmem, b_star)
        cum_lo = jnp.where(b_star > 0, vec_at(glob_vmem, jnp.maximum(b_star - 1, 0)), 0)
        c_hi = total - cum_at
        cnt = cum_at - cum_lo
        quota = k - c_hi

        prefix = b_star - jnp.int32(NUM_BUCKETS // 2)
        shift = jnp.int32(L0_SHIFT)
        done = keep_all | (quota == cnt)

        for lvl_idx, (lvl_shift, lvl_mask) in enumerate(REFINEMENT_LEVELS, start=1):
            hist_bound = jnp.where(done, 0, NUM_BUCKETS // LANES)
            zero_hist(hist_bound)
            active_walk = jnp.where(done, 0, walk_chunks)
            lo_excl, hi_incl = key_window(prefix, shift)

            def ref_body(
                i,
                lvl_shift=lvl_shift,
                lvl_mask=lvl_mask,
                lo_excl=lo_excl,
                hi_incl=hi_incl,
            ):
                key = scores_vmem[pl.ds(i * LANES, LANES)]
                match = (key > lo_excl) & (key <= hi_incl)
                bucket = jnp.bitwise_and(
                    jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                )
                hist_add(bucket, match)

            plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)

            sync_and_reduce_hist(lvl_idx % 2, ~done)

            sub_total = scan_glob(hist_bound)
            b2 = find_bucket(hist_bound, sub_total - quota)
            cum_at2 = vec_at(glob_vmem, b2)
            cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
            c_above2 = sub_total - cum_at2
            cnt2 = cum_at2 - cum_lo2
            quota2 = quota - c_above2

            width = shift - lvl_shift
            new_prefix = jnp.left_shift(prefix, width) | b2
            new_done = done | (quota2 == cnt2) | (quota2 == 0)

            prefix = jnp.where(done, prefix, new_prefix)
            shift = jnp.where(done, shift, jnp.int32(lvl_shift))
            c_hi = jnp.where(done, c_hi, c_hi + c_above2)
            quota = jnp.where(done, quota, quota2)
            cnt = jnp.where(done, cnt, cnt2)
            done = new_done

        def fill_body(i):
            rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
            if return_scores:
                keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
                    (LANES,), BITS_NEG_INF, jnp.int32
                )

        if p == 1:
            fill_bound = (
                k // LANES if dcp_merge else jnp.where(total < k, k // LANES, 0)
            )
        else:
            fill_bound = jnp.where((s == 0) & (total < k), k // LANES, 0)
        plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

        lo_excl, hi_incl = key_window(prefix, shift)
        if p == 1:
            my_take = jnp.where(keep_all, 0, quota)
            take_all_ties = keep_all | (my_take >= cnt)
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)
        else:
            last_b = jnp.bitwise_and(prefix, jnp.int32(0xFF))

            def tie_body(t, carry):
                tb, cs = carry
                c_t = vec_at(peer_hist_vmem, t * NUM_BUCKETS + last_b)
                return (
                    jnp.where(t < s, tb + c_t, tb),
                    jnp.where(t == s, c_t, cs),
                )

            ties_before, cnt_s = plsc.parallel_loop(
                0, p, unroll=1, carry=(jnp.int32(0), jnp.int32(0))
            )(tie_body)

            global_take_all = keep_all | (quota >= cnt)
            global_drop_all = (~keep_all) & (quota <= 0)
            my_take = jnp.where(
                global_take_all,
                cnt_s,
                jnp.where(
                    global_drop_all,
                    0,
                    jnp.clip(quota - ties_before, 0, cnt_s),
                ),
            )
            take_all_ties = global_take_all | ((my_take >= cnt_s) & (cnt_s > 0))
            gate = jnp.where(take_all_ties, lo_excl, hi_incl)
            whole_bucket = take_all_ties | (my_take <= 0)

        if dcp_merge:
            score_chunk_base = vec_at(len_slice_vmem, 0) * (k // LANES)
            emit_chunks = jnp.where(active, k // LANES, 0)

            def count_prior_ties(i, rank):
                key = scores_vmem[pl.ds(i * LANES, LANES)]
                in_set = (key > lo_excl) & (key <= hi_incl)
                return rank + plsc.all_reduce_population_count(in_set)[0]

            prior_ties = plsc.parallel_loop(
                0,
                jnp.where((~whole_bucket) & active, score_chunk_base, 0),
                unroll=4,
                carry=jnp.int32(0),
            )(count_prior_ties)
        else:
            score_chunk_base = 0
            emit_chunks = jnp.where(active, walk_chunks, 0)
            prior_ties = jnp.int32(0)

        def emit(i, woff, key, sel):
            if dcp_merge:
                col_offset = local_idxs_vmem[pl.ds(i * LANES, LANES)]
                sel = sel & (col_offset >= 0)
            else:
                col_offset = (
                    i * LANES + lane_iota if p == 1 else lo + i * LANES + lane_iota
                )
            plsc.store_compressed(
                rowbuf_vmem.at[pl.ds(woff, LANES)],
                col_offset,
                mask=sel,
            )
            if return_scores:
                plsc.store_compressed(
                    keybuf_vmem.at[pl.ds(woff, LANES)],
                    monotone_key(key),
                    mask=sel,
                )
            return woff + plsc.all_reduce_population_count(sel)[0]

        def emit_whole(i, woff):
            key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
            return emit(i, woff, key, key > gate)

        m_whole = plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, emit_chunks, 0),
            unroll=SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit_whole)

        def emit_ranked(i, carry):
            woff, rank = carry
            key = scores_vmem[pl.ds((score_chunk_base + i) * LANES, LANES)]
            in_set = key > lo_excl
            strict = key > hi_incl
            tie_rank = (
                plsc.cumsum(in_set.astype(jnp.int32) - strict.astype(jnp.int32)) + rank
            )
            sel = strict | (in_set & (tie_rank <= my_take))
            return emit(i, woff, key, sel), tie_rank[LANES - 1]

        m_ranked, _ = plsc.parallel_loop(
            0,
            jnp.where(whole_bucket, 0, emit_chunks),
            unroll=4,
            carry=(jnp.int32(0), prior_ties),
        )(emit_ranked)

        if p == 1 and out_vmem is None:
            # The wave loop has no pipeline output block: write the row out.
            out_off = pl.multiple_of(row * k, LANES)
            pltpu.sync_copy(rowbuf_vmem.at[pl.ds(0, k)], out_hbm.at[pl.ds(out_off, k)])
            if return_scores:
                pltpu.sync_copy(
                    keybuf_vmem.at[pl.ds(0, k)], keys_hbm.at[pl.ds(out_off, k)]
                )
        elif p == 1:

            def copy_out(i):
                out_vmem[pl.ds(i * LANES, LANES)] = rowbuf_vmem[pl.ds(i * LANES, LANES)]
                if return_scores:
                    keys_vmem[pl.ds(i * LANES, LANES)] = keybuf_vmem[
                        pl.ds(i * LANES, LANES)
                    ]

            plsc.parallel_loop(0, k // LANES, unroll=4)(copy_out)
        else:
            m_s = jnp.where(whole_bucket, m_whole, m_ranked)
            w_slot = jnp.bitwise_and(w, jnp.int32(1))
            glob_vmem[pl.ds(0, LANES)] = jnp.broadcast_to(m_s, (LANES,))

            @pl.when(active)
            def _():
                cnt_off = pl.multiple_of((w_slot * num_subcores + sub) * LANES, LANES)
                pltpu.sync_copy(
                    glob_vmem.at[pl.ds(0, LANES)],
                    shared_counts_vmem.at[pl.ds(cnt_off, LANES)],
                )

            chunks_s = _cdiv_dyn(m_s)
            aligned_m_s = pl.multiple_of(chunks_s * LANES, LANES)

            @pl.when(active & (s > 0) & (chunks_s > 0))
            def _():
                base_off = pl.multiple_of((w_slot * num_subcores + sub) * k, LANES)
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, aligned_m_s)],
                    shared_idx_vmem.at[pl.ds(base_off, aligned_m_s)],
                )
                if return_scores:
                    pltpu.sync_copy(
                        keybuf_vmem.at[pl.ds(0, aligned_m_s)],
                        shared_key_vmem.at[pl.ds(base_off, aligned_m_s)],
                    )

            plsc.subcore_barrier()

            should_write = active & (jnp.bool_(write_empty) | (row_eff_len > 0))

            @pl.when((s == 0) & should_write)
            def _():
                grp_cnt_off = pl.multiple_of(
                    (w_slot * num_subcores + group_base) * LANES, LANES
                )
                pltpu.sync_copy(
                    shared_counts_vmem.at[pl.ds(grp_cnt_off, p * LANES)],
                    peer_hist_vmem.at[pl.ds(0, p * LANES)],
                )

                all_true = jnp.ones((LANES,), dtype=jnp.bool_)

                def gather_peer(t, woff):
                    m_t = vec_at(peer_hist_vmem, t * LANES)
                    chunks_t = _cdiv_dyn(m_t)
                    aligned_m_t = pl.multiple_of(chunks_t * LANES, LANES)

                    @pl.when(chunks_t > 0)
                    def _():
                        peer_off = pl.multiple_of(
                            (w_slot * num_subcores + group_base + t) * k, LANES
                        )
                        pltpu.sync_copy(
                            shared_idx_vmem.at[pl.ds(peer_off, aligned_m_t)],
                            peer_idx_vmem.at[pl.ds(0, aligned_m_t)],
                        )
                        if return_scores:
                            pltpu.sync_copy(
                                shared_key_vmem.at[pl.ds(peer_off, aligned_m_t)],
                                peer_key_vmem.at[pl.ds(0, aligned_m_t)],
                            )

                        full_chunks = jnp.right_shift(m_t, 4)

                        def append_full(c):
                            plsc.store_compressed(
                                rowbuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                                peer_idx_vmem[pl.ds(c * LANES, LANES)],
                                mask=all_true,
                            )
                            if return_scores:
                                plsc.store_compressed(
                                    keybuf_vmem.at[pl.ds(woff + c * LANES, LANES)],
                                    peer_key_vmem[pl.ds(c * LANES, LANES)],
                                    mask=all_true,
                                )

                        plsc.parallel_loop(0, full_chunks, unroll=4)(append_full)

                        tail_rem = jnp.bitwise_and(m_t, jnp.int32(LANES - 1))
                        tail_sel = lane_iota < tail_rem
                        tail_off = woff + full_chunks * LANES
                        plsc.store_compressed(
                            rowbuf_vmem.at[pl.ds(tail_off, LANES)],
                            peer_idx_vmem[pl.ds(full_chunks * LANES, LANES)],
                            mask=tail_sel,
                        )
                        if return_scores:
                            plsc.store_compressed(
                                keybuf_vmem.at[pl.ds(tail_off, LANES)],
                                peer_key_vmem[pl.ds(full_chunks * LANES, LANES)],
                                mask=tail_sel,
                            )

                    return woff + m_t

                plsc.parallel_loop(1, p, unroll=1, carry=m_s)(gather_peer)

                out_off = pl.multiple_of(row * k, LANES)
                pltpu.sync_copy(
                    rowbuf_vmem.at[pl.ds(0, k)],
                    out_hbm.at[pl.ds(out_off, k)],
                )
                if return_scores:
                    pltpu.sync_copy(
                        keybuf_vmem.at[pl.ds(0, k)],
                        keys_hbm.at[pl.ds(out_off, k)],
                    )

    cores_per_chip = num_sc_cores * num_subcores
    if dcp_merge:
        # Merge rows are full by construction (n = dcp_size * k), so there is
        # nothing to bound: they stream through emit_pipeline.
        assert p == 1 and not return_scores
        # A slice past MAX_SLICE_WORDS only fits in tile memory single-buffered.
        buf_count = 1 if (num_waves == 1 or slice_len > MAX_SLICE_WORDS) else 2
        in_specs = (
            pl.BlockSpec(
                (slice_len,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
            pl.BlockSpec(
                (LANES,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )
        out_specs = (
            pl.BlockSpec(
                (k,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )

        def pipeline_step_merge(scores_vmem, rank_vmem, local_idxs_vmem, out_vmem):
            _run_step(scores_vmem, rank_vmem, out_vmem, None, local_idxs_vmem)

        pltpu.emit_pipeline(
            pipeline_step_merge,
            grid=(num_waves,),
            in_specs=(*in_specs, *out_specs),
            out_specs=out_specs,
        )(scores_hbm, lengths_hbm, local_idxs_hbm, out_hbm)
        return

    def write_empty_row(row):
        """What `_run_step` writes for a row with nothing to select."""

        def fill(i):
            rowbuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full((LANES,), -1, jnp.int32)
            if return_scores:
                keybuf_vmem[pl.ds(i * LANES, LANES)] = jnp.full(
                    (LANES,), BITS_NEG_INF, jnp.int32
                )

        plsc.parallel_loop(0, k // LANES, unroll=4)(fill)
        out_off = pl.multiple_of(row * k, LANES)
        pltpu.sync_copy(rowbuf_vmem.at[pl.ds(0, k)], out_hbm.at[pl.ds(out_off, k)])
        if return_scores:
            pltpu.sync_copy(keybuf_vmem.at[pl.ds(0, k)], keys_hbm.at[pl.ds(out_off, k)])

    # Each row is split over its group's p subcores by its OWN length, not by
    # the width of the score matrix: rows are usually far shorter than
    # max-model-len, and a fixed n / p split leaves one subcore doing a short
    # row while the other p - 1 wait at the barriers. The split is contiguous
    # and in column order, so ties still go to the lowest columns. Each subcore
    # fetches just its part; at p == 1 that is the row's first row_length
    # words. Every subcore copies all the row lengths in once.
    pltpu.sync_copy(lengths_hbm, meta_vmem)
    _, half = _slice_buffer(num_waves, slice_len)

    def wave_info(wave):
        """Row length, busy flag and this subcore's column range."""
        core_first = wave * groups_per_chip + core * groups_per_core
        row_len = jnp.minimum(vec_at(meta_vmem, core_first + group_id), n)
        if p == 1:
            # A lone subcore has no barriers to keep in step with, so it skips
            # its own empty rows.
            busy = row_len > 0
        else:
            # The subcores of one SparseCore share barriers, so they skip a
            # wave only together: when none of the core's rows in it has
            # anything to select. Padded token rows are empty, and a large
            # bucket holds thousands of them.
            core_lens = meta_vmem[pl.ds(core_first, LANES)]
            live = (lane_iota < groups_per_core) & (core_lens > 0)
            busy = plsc.all_reduce_population_count(live)[0] > 0
        part = _cdiv_dyn(jnp.right_shift(row_len + (p - 1), p.bit_length() - 1))
        part = jnp.minimum(pl.multiple_of(part * LANES, LANES), slice_len)
        lo = pl.multiple_of(s * part, LANES)
        words = jnp.clip(row_len - lo, 0, part)
        words = pl.multiple_of(_cdiv_dyn(words) * LANES, LANES)
        return row_len, busy, part, lo, words

    row_words = row_stride if row_stride is not None else p * slice_len

    def slice_copy(wave, off, lo, words):
        row = wave * groups_per_chip + core * groups_per_core + group_id
        if row_stride is not None:
            row = jnp.minimum(row, b - 1)
        src = pl.multiple_of(row * row_words + lo, LANES)
        return pltpu.make_async_copy(
            scores_hbm.at[pl.ds(src, words)],
            slices_vmem.at[pl.ds(pl.multiple_of(off, LANES), words)],
            slice_sems.at[(off > 0).astype(jnp.int32)],
        )

    def start_fetch(wave, off):
        _, _, _, lo, words = wave_info(wave)

        @pl.when(words > 0)
        def _():
            slice_copy(wave, off, lo, words).start()

    def wave_body(wave, off):
        """One wave whose part sits at `off`; returns where the next one goes."""
        off = pl.multiple_of(off, LANES)
        row_len, busy, part, lo, words = wave_info(wave)
        has_next = wave + 1 < num_waves
        next_words = wave_info(jnp.minimum(wave + 1, num_waves - 1))[4]
        # Double-buffering is decided per wave from the parts' real lengths,
        # not once from the width n. The buffer is two halves of `half` words
        # (MAX_SLICE_WORDS once n is wide), and `off` says which half holds
        # this wave's part:
        #
        #   both parts <= half:  fetch the next part into the other half,
        #                        `half - off`, now, so its DMA overlaps this
        #                        wave's selection.
        #   either part > half:  a part that long needs the whole buffer, so
        #                        the next part is fetched into 0 only after
        #                        this wave is done, and its DMA is exposed.
        #
        # A static double buffer would need two full-width slices, which do
        # not fit tile memory once n > MAX_SLICE_WORDS; that is what used to
        # force p = 2 on 32K-64K-wide rows. Real rows are far shorter than n
        # (GLM-5.2 at 1M over DCP16: 3-7K of 64K words), so nearly every wave
        # takes the first branch. Only parts longer than MAX_SLICE_WORDS
        # (contexts past 512K at DCP16) run single-buffered. Each half has its
        # own DMA semaphore (see `slice_copy`), so overlapping fetches never
        # wait on each other's bytes.
        early = has_next & (words <= half) & (next_words <= half)
        next_off = jnp.where(early, half - off, 0)
        pl.when(early)(functools.partial(start_fetch, wave + 1, next_off))

        @pl.when(words > 0)
        def _():
            slice_copy(wave, off, lo, words).wait()

        pl.when(busy)(
            functools.partial(
                _run_step,
                slices_vmem.at[pl.ds(off, slice_len)],
                None,
                w=wave,
                row_len=row_len,
                col_lo=lo,
                col_cap=part,
            )
        )
        if write_empty:
            row = wave * groups_per_chip + core * groups_per_core + group_id
            pl.when(~busy & (row < b) & (s == 0))(
                functools.partial(write_empty_row, row)
            )
        pl.when(has_next & ~early)(functools.partial(start_fetch, wave + 1, next_off))
        return next_off

    start_fetch(jnp.int32(0), jnp.int32(0))
    lax.fori_loop(0, num_waves, wave_body, jnp.int32(0))


def _slice_buffer(num_waves: int, slice_len: int) -> tuple[int, int]:
    """(words, half) of a subcore's slice buffer on the wave loop.

    Two halves of up to MAX_SLICE_WORDS let a part that fits one be fetched
    while the previous wave's part is selected; a part up to the whole buffer
    still fits, single-buffered. One wave needs no second half.
    """
    if num_waves == 1:
        return slice_len, slice_len
    half = min(slice_len, MAX_SLICE_WORDS)
    return max(2 * half, slice_len), half


def _sc_topk_direct(
    scores: jax.Array,  # f32[b, n]
    k: int,
    row_lengths: jax.Array,  # i32[b]
    *,
    local_idxs: jax.Array | None = None,  # i32[b, k]
    p: int = 1,
    write_empty: bool = True,
    return_scores: bool = True,
    scheduling_group_id: int | None = None,
    width: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Single-stage SparseCore top-k on 32 subcores.

    When ``p == 1``, each subcore processes a full row independently.
    When ``p > 1``, groups of ``p`` subcores on the same SparseCore cooperatively
    process a row using a shared global histogram in ``VMEM_SHARED``.

    ``scores`` may be f32 or the same values already bitcast to i32; the kernel
    compares raw bits either way.

    ``width`` < n: top-k over each row's first ``width`` words, read in place at
    the row stride ``n`` (no XLA slice of the rows; see strided_reads_fit).
    """
    b, row_stride = scores.shape
    n = row_stride if width is None else width
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    words = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    )
    num_sc_cores = (
        min(sc.num_cores, _cdiv(b * p, sc.num_subcores))
        if _single_core_enabled()
        else sc.num_cores
    )
    if _single_core_enabled():
        _log_single_core(b, n, k, p, num_sc_cores)
    groups_per_chip = (num_sc_cores * sc.num_subcores) // p
    slice_len = _align_to(n // p, LANES)
    num_waves = _cdiv(b, groups_per_chip)
    padded_b = num_waves * groups_per_chip
    strided = width is not None
    if strided:
        assert local_idxs is None and strided_reads_fit(row_stride, width, p)
    else:
        # When p == 1 and not dcp_merge, only lengths and outputs need padded_b
        # rows: padding scores would copy a decode step's few rows out to 32.
        pad_b = 0 if (p == 1 and local_idxs is None) else (padded_b - b)
        pad_n = slice_len * p - n
        if pad_b > 0 or pad_n > 0:
            words = jnp.pad(words, ((0, pad_b), (0, pad_n)))

    lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
    wave_loop = local_idxs is None
    if wave_loop:
        # One flat copy, padded for the 16-lane reads at its end.
        lengths_in = jnp.pad(lengths, (0, LANES))
    else:
        lengths_in = jnp.pad(lengths[:, None], ((0, 0), (0, LANES - 1))).reshape(-1)

    extra_inputs = ()
    if local_idxs is not None:
        local_words = local_idxs.astype(jnp.int32)
        if padded_b > b:
            local_words = jnp.pad(
                local_words, ((0, padded_b - b), (0, 0)), constant_values=-1
            )
        extra_inputs = (local_words.reshape(-1),)

    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_sc_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    slot_type = jax.ShapeDtypeStruct((padded_b * k,), jnp.int32)
    out_type = (slot_type, slot_type if return_scores else None)

    scratch_types = (
        pltpu.VMEM((NUM_BUCKETS + LANES,), jnp.int32),  # glob_vmem
        pltpu.VMEM((k + LANES,), jnp.int32),  # rowbuf_vmem
        pltpu.VMEM((k + LANES,), jnp.int32) if return_scores else None,  # keybuf_vmem
        pltpu.VMEM((p * NUM_BUCKETS + LANES,), jnp.int32)
        if p > 1
        else None,  # peer_hist_vmem
        pltpu.VMEM((k + LANES,), jnp.int32) if p > 1 else None,  # peer_idx_vmem
        pltpu.VMEM((k + LANES,), jnp.int32)
        if (p > 1 and return_scores)
        else None,  # peer_key_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * NUM_BUCKETS,), jnp.int32)
        if p > 1
        else None,  # shared_hist_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * LANES,), jnp.int32)
        if p > 1
        else None,  # shared_counts_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if p > 1
        else None,  # shared_idx_vmem
        pltpu.VMEM_SHARED((2 * sc.num_subcores * k,), jnp.int32)
        if (p > 1 and return_scores)
        else None,  # shared_key_vmem
        pltpu.VMEM((padded_b + LANES,), jnp.int32) if wave_loop else None,  # meta_vmem
        pltpu.VMEM((_slice_buffer(num_waves, slice_len)[0],), jnp.int32)
        if wave_loop
        else None,  # slices_vmem
        pltpu.SemaphoreType.DMA((2,)) if wave_loop else None,  # slice_sems
    )

    body_fn = functools.partial(
        _topk_body,
        b=b,
        n=n,
        k=k,
        p=p,
        slice_len=slice_len,
        num_waves=num_waves,
        write_empty=write_empty,
        return_scores=return_scores,
        row_stride=row_stride if strided else None,
        num_sc_cores=num_sc_cores,
    )
    if local_idxs is not None:
        orig_body = body_fn

        def body_fn(scores, lengths, idx, *rest):
            return orig_body(scores, lengths, *rest, local_idxs_hbm=idx)

    out = pl.kernel(
        body_fn,
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}"
        + (f"_s{row_stride}" if strided else "")
        + ("_c1" if num_sc_cores == 1 else ""),
    )(words.reshape(-1), lengths_in, *extra_inputs)
    if scheduling_group_id is not None:
        out = xla_metadata.set_xla_metadata(
            out, _scheduling_group_id=scheduling_group_id
        )
    slots, keys = cast(tuple[jax.Array, jax.Array | None], out)
    slots_2d = slots.reshape(padded_b, k)[:b]
    if return_scores:
        assert keys is not None
        keys_2d = keys.reshape(padded_b, k)[:b]
        return slots_2d, keys_2d
    return slots_2d


def supports_topk_width(k: int) -> bool:
    """Whether the direct selector supports this output width."""
    return 0 < k <= 4096 and k % LANES == 0


def _pick_partition(b: int, n: int, k: int) -> int:
    """Picks the power-of-two partition factor P (1..16) per row."""
    # A cooperative group must fit on one SparseCore's 16 subcores. A subcore
    # holds its part of a row in up to two MAX_SLICE_WORDS buffers, which one
    # part may fill alone (single-buffered): fewer subcores per row means more
    # rows per wave, and every cooperative wave pays a fixed synchronization
    # cost. That holds down to p == 1, which has no synchronization at all.
    p_min = min(16, _cdiv(n, 2 * MAX_SLICE_WORDS))
    # A row that fits one subcore runs fastest unpartitioned.
    if p_min == 1:
        return 1
    p = 1
    while p < p_min:
        p *= 2

    max_p = min(16, 32 // b) if b < 32 else 1
    while p * 2 <= max_p:
        next_np = n // (p * 2)
        if next_np >= k and next_np >= LANES and (n % (p * 2)) == 0:
            p *= 2
        else:
            break
    return p


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "write_empty_rows",
        "scheduling_group_id",
        "stage2_scheduling_group_id",
        "return_scores",
        "short_slice",
    ),
)
def sparsecore_topk(
    scores: jax.Array,  # f32[b, n] or i32[b, n] of f32 bits
    k: int,
    row_lengths: jax.Array | None = None,  # i32[b], defaults to n
    *,
    write_empty_rows: bool = True,
    scheduling_group_id: int | None = None,
    stage2_scheduling_group_id: int | None = None,
    return_scores: bool = False,
    branch_max_len: jax.Array | None = None,  # i32 scalar
    short_slice: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:  # i32[b, k] or (i32[b, k], i32[b, k])
    """Exact top-k indices per row, ascending, -1 suffix-padded.

    When ``p > 1`` (for ``n > 64K``), subcores on the same SparseCore
    cooperatively compute a global histogram in ``VMEM_SHARED`` to find the
    exact global threshold in a single stage without writing intermediate
    candidates back to HBM.

    ``branch_max_len`` replaces ``max(row_lengths)`` when choosing the
    width branch. A caller that selects a slice of a larger batch's rows
    passes the larger batch's longest row, so every row runs the same branch
    (same width, same tie-breaking) as in the unsliced call.

    ``short_slice`` (with the short-row branches, no row groups): the widest
    single-subcore short bucket runs unconditionally outside any conditional so
    XLA can overlap independent TensorCore work; see ``_short_slice_outside_cond``.
    """
    del stage2_scheduling_group_id
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D, got {scores.shape}")
    if scores.dtype not in (jnp.float32, jnp.int32):
        raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
    b, n = scores.shape
    if n % LANES != 0:
        raise ValueError(f"{n=} must be a multiple of {LANES}")
    if k % LANES != 0 or not 0 < k <= 4096:
        raise ValueError(f"{k=} must be a positive multiple of {LANES}, at most 4096")

    if row_lengths is None:
        row_lengths = jnp.full((b,), n, jnp.int32)
    else:
        row_lengths = row_lengths.astype(jnp.int32)

    p = _pick_partition(b, n, k)
    short_rows = _short_rows_fast_path()
    if short_slice and not (p > 1 and short_rows):
        _log_short_slice(b, n, k, p, "p=1" if p == 1 else "short rows off")

    def _run(width, width_p, rows=scores):
        # A narrower bucket reads each row's first `width` words in place: an XLA
        # slice of the rows would relayout the whole padded buffer every call.
        strided = width < n and strided_reads_fit(n, width, width_p)
        return lambda _: _sc_topk_direct(
            rows if width == n or strided else rows[:, :width],
            k,
            row_lengths,
            p=width_p,
            write_empty=write_empty_rows,
            return_scores=return_scores,
            scheduling_group_id=scheduling_group_id,
            width=width if strided else None,
        )

    # A pool sized for long contexts pads every row to n; scan only the
    # narrowest bucket that holds the longest row, picked at run time.
    buckets = _width_buckets(b, n, k) if p > 1 else []
    if not buckets:
        return _run(n, p)(None)
    max_len = (
        jnp.max(row_lengths)
        if branch_max_len is None
        else jnp.asarray(branch_max_len, jnp.int32)
    )
    # Flat before the switch, so the row-contiguous producer's buffer reaches every
    # branch as a bitcast rather than in a tiled 2-D layout.
    flat = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    ).reshape(-1)
    rows = flat.reshape(b, n)

    short_widths = [w for w, wp in buckets if w <= MAX_SLICE_WORDS and wp == 1]
    long_cap = _row_groups_cap(b)
    p_long = _pick_partition(long_cap, n, k) if long_cap else 0
    off = _row_groups_off_reason(b, long_cap, branch_max_len, row_lengths, n, p_long)
    if short_slice and short_widths:
        _log_short_slice(b, n, k, p, "row groups" if not off else "")
        if off:
            if off != "flag off":
                _log_row_groups(b, n, k, long_cap, p_long, off)
            return _short_slice_outside_cond(
                rows,
                k,
                row_lengths,
                max_len,
                width=short_widths[-1],
                long=_run(n, p, rows),
                write_empty=write_empty_rows,
                return_scores=return_scores,
                scheduling_group_id=scheduling_group_id,
            )

    branch = jnp.sum(jnp.asarray([w for w, _ in buckets], jnp.int32) < max_len)
    if off or not short_widths:
        if off and off != "flag off":
            _log_row_groups(b, n, k, long_cap, p_long, off)
        return jax.lax.switch(
            branch,
            [_run(w, wp, rows) for w, wp in buckets] + [_run(n, p, rows)],
            None,
        )

    # SGLANG_TPU_SCTOPK_ROW_GROUPS: a batch with a few rows past the widest
    # single-subcore slice, all within one window of <cap> consecutive rows,
    # ranks that window alone at the full width (p > 1) and every other row
    # unpartitioned at that slice width, instead of all rows at the full width.
    short_width = short_widths[-1]
    is_long = row_lengths > short_width
    long_rows = jnp.sum(is_long.astype(jnp.int32))
    row_ids = jnp.arange(b, dtype=jnp.int32)
    first_long = jnp.min(jnp.where(is_long, row_ids, b))
    last_long = jnp.max(jnp.where(is_long, row_ids, -1))
    window = jnp.minimum(first_long, b - long_cap)

    def _grouped(_):
        picked_long = jax.lax.dynamic_slice_in_dim(is_long, window, long_cap)
        strided = short_width < n and strided_reads_fit(n, short_width, 1)
        short = _sc_topk_direct(
            rows if strided else rows[:, :short_width],
            k,
            jnp.where(is_long, 0, row_lengths),
            p=1,
            write_empty=write_empty_rows,
            return_scores=return_scores,
            scheduling_group_id=scheduling_group_id,
            width=short_width if strided else None,
        )
        long_res = _sc_topk_direct(
            jax.lax.dynamic_slice_in_dim(rows, window, long_cap),
            k,
            jnp.where(
                picked_long,
                jax.lax.dynamic_slice_in_dim(row_lengths, window, long_cap),
                0,
            ),
            p=p_long,
            write_empty=write_empty_rows,
            return_scores=return_scores,
            scheduling_group_id=scheduling_group_id,
        )

        def merge(short_out, long_out):
            here = jax.lax.dynamic_slice_in_dim(short_out, window, long_cap)
            kept = jnp.where(picked_long[:, None], long_out, here)
            return jax.lax.dynamic_update_slice_in_dim(short_out, kept, window, axis=0)

        if return_scores:
            return merge(short[0], long_res[0]), merge(short[1], long_res[1])
        return merge(short, long_res)

    _log_row_groups(b, n, k, long_cap, p_long, "")
    branch_idx = jnp.where(
        long_rows == 0,
        branch,
        jnp.where(last_long - first_long < long_cap, len(buckets) + 1, branch),
    )
    return jax.lax.switch(
        branch_idx,
        [_run(w, wp, rows) for w, wp in buckets] + [_run(n, p, rows), _grouped],
        None,
    )


def _short_slice_outside_cond(
    scores, k, row_lengths, max_len, *, width, long, **kwargs
):
    """Issue the widest single-subcore short slice outside any conditional so XLA
    can overlap independent TensorCore work.

    The p=1 kernel walks each row only up to its length, so rows that fit
    ``width`` get the IDs and order of whichever narrower branch the switch takes.
    A batch with a row past ``width`` takes ``long`` (the partitioned call) in a
    lax.cond and the short result is discarded.
    """
    n = scores.shape[1]
    strided = width < n and strided_reads_fit(n, width, 1)
    short = _sc_topk_direct(
        scores if strided else scores[:, :width],
        k,
        jnp.minimum(row_lengths, width),
        p=1,
        width=width if strided else None,
        **kwargs,
    )
    is_long = max_len > width
    # The skip branch builds zeros from static shapes: a branch that read
    # ``short`` would make the cond wait for the SparseCore call.
    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), short)
    skipped = jax.lax.cond(
        is_long,
        long,
        lambda _: jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes),
        None,
    )
    return jax.tree.map(lambda l, s: jnp.where(is_long, l, s), skipped, short)


_LOGGED_SHORT_SLICE: set[tuple[int, int, int, int, str]] = set()


def _log_short_slice(b: int, n: int, k: int, p: int, reason: str) -> None:
    """SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE engagement, once per traced shape."""
    key = (b, n, k, p, reason)
    if key not in _LOGGED_SHORT_SLICE:
        _LOGGED_SHORT_SLICE.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=sctopk_publish_slice used=%s b=%d n=%d k=%d width=%d"
            " p_long=%d%s",
            not reason,
            b,
            n,
            k,
            min(n, MAX_SLICE_WORDS),
            p,
            f" reason={reason}" if reason else "",
        )


ROW_GROUPS_MIN_ROWS = 64
_LOGGED_ROW_GROUPS: set[tuple[int, int, int, int, int, str]] = set()


def _row_groups_cap(b: int) -> int:
    """SGLANG_TPU_SCTOPK_ROW_GROUPS: at most this many long rows are ranked
    apart from the rest; 0 (default) is off. Read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    cap = int(tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.get() or 0)
    return cap if 0 < cap < b and b >= ROW_GROUPS_MIN_ROWS else 0


def _row_groups_off_reason(b, cap, branch_max_len, row_lengths, n, p_long) -> str:
    """Why this traced shape keeps the per-row branches ('' when grouping is armed)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not int(tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.get() or 0):
        return "flag off"
    if not cap:
        return f"b<{ROW_GROUPS_MIN_ROWS} or cap>=b"
    if branch_max_len is not None:
        return "branch_max_len"
    if row_lengths.shape != (b,):
        return "row_lengths shape"
    if n % p_long or (n // p_long) % LANES:
        return "lane split"
    return ""


def _log_row_groups(b: int, n: int, k: int, cap: int, p_long: int, reason: str) -> None:
    key = (b, n, k, cap, p_long, reason)
    if key not in _LOGGED_ROW_GROUPS:
        _LOGGED_ROW_GROUPS.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=sctopk_row_groups used=%s b=%d n=%d k=%d cap=%d p_long=%d%s",
            not reason,
            b,
            n,
            k,
            cap,
            p_long,
            f" reason={reason}" if reason else "",
        )


def _single_core_enabled() -> bool:
    """SGLANG_TPU_SCTOPK_SINGLE_CORE (default off), read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_SCTOPK_SINGLE_CORE.get())


_LOGGED_SINGLE_CORE: set[tuple[int, int, int, int, int]] = set()


def _log_single_core(b: int, n: int, k: int, p: int, num_sc_cores: int) -> None:
    key = (b, n, k, p, num_sc_cores)
    if key not in _LOGGED_SINGLE_CORE:
        _LOGGED_SINGLE_CORE.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=sctopk_single_core used=%s b=%d n=%d k=%d p=%d num_cores=%d",
            num_sc_cores == 1,
            b,
            n,
            k,
            p,
            num_sc_cores,
        )


def strided_reads_fit(row_stride: int, width: int, p: int) -> bool:
    """Whether p slices of a row's first ``width`` words stay inside the row
    (a padded slice tail would read past the last row)."""
    return _align_to(width // p, LANES) * p <= row_stride and row_stride % LANES == 0


def _width_buckets(b: int, n: int, k: int) -> list[tuple[int, int]]:
    """(width, P) of the run-time width branches narrower than ``n``, ascending."""
    widths = []
    if _short_rows_fast_path():
        widths += [
            w
            for w in range(SHORT_ROW_BUCKET, MAX_SLICE_WORDS + 1, SHORT_ROW_BUCKET)
            if w >= k
        ]
    if _long_rows_fast_path():
        # A long bucket saves at least one slice's scan over the full row.
        widths += sorted(
            c * LONG_ROW_BUCKET << m
            for m in range(n.bit_length())
            for c in (3, 4)
            if MAX_SLICE_WORDS < c * LONG_ROW_BUCKET << m <= n - MAX_SLICE_WORDS
        )
    return [(w, _pick_partition(b, w, k)) for w in widths]


def _short_rows_fast_path() -> bool:
    # Read at trace time; a process keeps one value.
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_SCTOPK_SHORT_ROWS.get()


def _long_rows_fast_path() -> bool:
    # Read at trace time; a process keeps one value.
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_SCTOPK_LONG_ROWS.get()


@functools.partial(
    jax.jit,
    static_argnames=("k", "dcp_size", "scheduling_group_id"),
)
def sparsecore_topk_dcp_merge(
    scores: jax.Array,  # f32[b, dcp_size * k] or i32[b, dcp_size * k]
    local_idxs: jax.Array,  # i32[b, k]
    k: int,
    *,
    dcp_rank: jax.Array,  # i32[]
    dcp_size: int,
    scheduling_group_id: int | None = None,
) -> jax.Array:  # i32[b, k]
    """Fused global top-k threshold selection, owner filter, and prefix compact."""
    b, n = scores.shape
    if n != dcp_size * k or local_idxs.shape != (b, k):
        raise ValueError(
            f"Expected scores {(b, dcp_size * k)} and local_idxs {(b, k)}, got"
            f" {scores.shape} and {local_idxs.shape}"
        )
    ranks = jnp.full((b,), jnp.reshape(dcp_rank.astype(jnp.int32), ()), jnp.int32)
    out = _sc_topk_direct(
        scores,
        k,
        ranks,
        local_idxs=local_idxs,
        p=1,
        write_empty=True,
        return_scores=False,
        scheduling_group_id=scheduling_group_id,
    )
    assert isinstance(out, jax.Array)
    return out
