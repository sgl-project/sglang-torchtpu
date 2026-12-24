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
import math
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
# Largest slice whose key, column and block-max copies fit tile memory beside two
# slice buffers.
COMPACT_MAX_SLICE_WORDS = 26 * 1024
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
    cand_vmem,
    cols_vmem,
    maxv_vmem,
    *,
    b: int,
    n: int,
    k: int,
    p: int = 1,
    slice_len: int,
    num_waves: int,
    write_empty: bool,
    return_scores: bool,
    compact: bool = False,
    local_idxs_hbm: Any = None,
    row_stride: int | None = None,
    maxima_hbm: Any = None,
    maxima_slice: int = 0,  # maxima_hbm words per slice
):
    dcp_merge = local_idxs_hbm is not None
    # The slice that writes the row out: the last one, usually the least full,
    # when the candidate buffers can stage all p lists.
    merger = p - 1 if compact and p > 1 and slice_len >= p * k else 0
    num_subcores = 16
    num_sc_cores = 2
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

    def block_maxima(scores_vmem, walk_chunks):
        """Lane-wise maxima of the keys over blocks of 16 chunks, to maxv_vmem.

        Each lane of a block is the largest of 16 keys no other lane or block sees.
        """
        num_blocks = jnp.right_shift(walk_chunks + 15, 4)

        def pad(c):
            scores_vmem[pl.ds(c * LANES, LANES)] = jnp.full(
                (LANES,), BITS_NEG_INF, jnp.int32
            )

        plsc.parallel_loop(walk_chunks, num_blocks * 16)(pad)

        def body(j):
            # Float max on the raw words: same order as the keys (NaNs unsupported).
            vals = [
                lax.bitcast_convert_type(
                    scores_vmem[pl.ds((j * 16 + u) * LANES, LANES)], jnp.float32
                )
                for u in range(16)
            ]
            while len(vals) > 1:
                vals = [jnp.maximum(a, b) for a, b in zip(vals[::2], vals[1::2])]
            maxv_vmem[pl.ds(j * LANES, LANES)] = monotone_key(
                lax.bitcast_convert_type(vals[0], jnp.int32)
            )

        plsc.parallel_loop(0, num_blocks, unroll=2)(body)
        return num_blocks

    def candidate_bound(num_blocks, active, first, src=None):
        """A key below the row's k-th largest, from the k-th largest block maximum.

        k block maxima are k distinct keys at or above it; the bound is the low
        edge of its 17-bit prefix, or -inf when the row has fewer than k blocks.
        The first wave finds the prefix in two byte levels; later waves in one,
        over 256 17-bit units around the previous wave's (a miss above loosens
        the bound, a miss below drops it to -inf). ``src`` holds raw float maxima
        to read in place of maxv_vmem's keys.
        """
        hint_off = _cdiv(slice_len, 16)
        hint = vec_at(maxv_vmem, hint_off)
        near_lo = hint - jnp.int32(NUM_BUCKETS // 2)
        hist_bound = NUM_BUCKETS // LANES

        def hist(to_bucket, lo_excl, hi_incl, on):
            def body(j):
                if src is None:
                    key = maxv_vmem[pl.ds(j * LANES, LANES)]
                else:
                    key = monotone_key(src[pl.ds(j * LANES, LANES)])
                hist_add(to_bucket(key), (key > lo_excl) & (key <= hi_incl))

            zero_hist(jnp.where(on, hist_bound, 0))
            plsc.parallel_loop(0, jnp.where(on, num_blocks, 0), unroll=2)(body)

        def first_bucket(key):
            top_byte = jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2)
            near = jnp.clip(jnp.right_shift(key, 17) - near_lo, 0, NUM_BUCKETS - 1)
            return jnp.where(first, top_byte, near)

        top = jnp.int32(np.iinfo(np.int32).max)
        hist(first_bucket, neg_inf_key, top, jnp.bool_(True))
        sync_and_reduce_hist(0, active)
        total = scan_glob(hist_bound)
        b0 = find_bucket(hist_bound, total - k)
        quota = k - (total - vec_at(glob_vmem, b0))
        prefix = b0 - jnp.int32(NUM_BUCKETS // 2)
        lo_excl, hi_incl = key_window(prefix, jnp.int32(L0_SHIFT))
        hist(
            lambda key: jnp.bitwise_and(jnp.right_shift(key, 16), 0xFF),
            lo_excl,
            hi_incl,
            first,
        )
        sync_and_reduce_hist(1, active & first)
        sub_total = scan_glob(jnp.where(first, hist_bound, 0))
        b1 = find_bucket(jnp.where(first, hist_bound, 0), sub_total - quota)
        p17 = jnp.where(
            first,
            jnp.right_shift(jnp.left_shift(prefix, 8) | b1, 1),
            near_lo + b0,
        )
        new_hint = jnp.where(
            first | ((b0 > 0) & (b0 < NUM_BUCKETS - 1)),
            p17,
            jnp.where(b0 == 0, near_lo, hint + jnp.int32(NUM_BUCKETS // 2)),
        )
        maxv_vmem[pl.ds(hint_off, LANES)] = jnp.broadcast_to(
            jnp.where(first | (total >= k), new_hint, hint), (LANES,)
        )
        bound, _ = key_window(p17, jnp.int32(17))
        return jnp.where((total >= k) & (first | (b0 > 0)), bound, neg_inf_key)

    def compact_candidates(scores_vmem, walk_chunks, bound, lo):
        """Copies the keys above bound, in order, to cand_vmem and their columns
        to cols_vmem; returns the chunk count. Later passes walk only these."""
        col0 = 0 if p == 1 else lo
        # Float compare against the next key up: a superset (+0 >= -0) is fine.
        fbound = lax.bitcast_convert_type(
            monotone_key(jnp.full((LANES,), bound + 1, jnp.int32)), jnp.float32
        )

        def body(i, woff):
            raw = scores_vmem[pl.ds(i * LANES, LANES)]
            sel = lax.bitcast_convert_type(raw, jnp.float32) >= fbound
            plsc.store_compressed(cand_vmem.at[pl.ds(woff, LANES)], raw, mask=sel)
            plsc.store_compressed(
                cols_vmem.at[pl.ds(woff, LANES)], col0 + i * LANES + lane_iota, mask=sel
            )
            return woff + plsc.all_reduce_population_count(sel)[0]

        m = plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL, carry=jnp.int32(0))(
            body
        )
        tail = jnp.right_shift(m, 4) * LANES

        @pl.when(jnp.bitwise_and(m, LANES - 1) != 0)
        def _():
            cand_vmem[pl.ds(tail, LANES)] = jnp.where(
                tail + lane_iota < m,
                cand_vmem[pl.ds(tail, LANES)],
                jnp.int32(BITS_NEG_INF),
            )

        return _cdiv_dyn(m)

    def candidate_hist0(walk_chunks, bound, rel):
        """Turns the candidates into keys and takes their first histogram.

        With rel, bucket j < 255 holds the keys j 16-bit units above the bound and
        bucket 255 everything from 255 units up; else the usual top-byte buckets.
        """
        base = bound + 1

        def body(i):
            key = monotone_key(cand_vmem[pl.ds(i * LANES, LANES)])
            cand_vmem[pl.ds(i * LANES, LANES)] = key
            units = lax.shift_right_logical(key - base, jnp.int32(16))
            bucket = jnp.where(
                rel,
                jnp.minimum(units, NUM_BUCKETS - 1),
                jnp.right_shift(key, L0_SHIFT) + jnp.int32(NUM_BUCKETS // 2),
            )
            hist_add(bucket, key > bound)

        zero_hist(NUM_BUCKETS // LANES)
        plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(body)

    def _run_step(
        scores_vmem,
        len_slice_vmem,
        out_vmem: Any = None,
        keys_vmem: Any = None,
        local_idxs_vmem: Any = None,
        maxima_vmem: Any = None,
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

            if not compact:
                plsc.parallel_loop(0, walk_chunks, unroll=SCAN_UNROLL)(hist0_body)

        if compact:
            # The radix select below then runs on the keys above a lower bound of
            # the k-th largest: same counts above it, so the same selection.
            if maxima_vmem is None:
                bound = candidate_bound(
                    block_maxima(scores_vmem, walk_chunks), active, first=w == 0
                )
            else:
                # Only the 2048-key blocks (8 vectors) wholly inside the row count.
                full = jnp.right_shift(row_eff_len, 11) * 8 - s * (maxima_slice // 16)
                bound = candidate_bound(
                    jnp.clip(full, 0, maxima_slice // 16),
                    active,
                    first=w == 0,
                    src=maxima_vmem,
                )
            walk_chunks = compact_candidates(scores_vmem, walk_chunks, bound, lo)
            scores_vmem = cand_vmem
            rel = (bound > neg_inf_key) & (jnp.bitwise_and(bound + 1, 0xFFFF) == 0)
            candidate_hist0(walk_chunks, bound, rel)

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
        top_key = jnp.int32(np.iinfo(np.int32).max)
        lo_excl, hi_incl = key_window(prefix, shift)
        floor_excl = neg_inf_key
        levels = [
            (lvl_shift, lvl_mask, True) for lvl_shift, lvl_mask in REFINEMENT_LEVELS
        ]
        if compact:
            # Relative buckets: below 255 a 16-bit prefix, else the window from 255
            # units up, refined from its top byte (an extra level, skipped otherwise).
            clamp = rel & (b_star == NUM_BUCKETS - 1)
            prefix = jnp.where(rel, jnp.right_shift(bound + 1, 16) + b_star, prefix)
            shift = jnp.where(rel, jnp.int32(16), shift)
            floor_excl = jnp.where(clamp, bound + (b_star << 16), bound)
            lo_excl, hi_incl = key_window(prefix, shift)
            lo_excl = jnp.maximum(lo_excl, floor_excl)
            hi_incl = jnp.where(clamp, top_key, hi_incl)
            levels = [(L0_SHIFT, 0xFF, clamp), (16, 0xFF, clamp | ~rel)] + levels[1:]

        for lvl_idx, (lvl_shift, lvl_mask, needed) in enumerate(levels, start=1):
            on = needed & ~done
            hist_bound = jnp.where(on, NUM_BUCKETS // LANES, 0)
            zero_hist(hist_bound)
            active_walk = jnp.where(on, walk_chunks, 0)
            top_byte = lvl_shift == L0_SHIFT

            def ref_body(
                i,
                lvl_shift=lvl_shift,
                lvl_mask=lvl_mask,
                lo_excl=lo_excl,
                hi_incl=hi_incl,
                top_byte=top_byte,
            ):
                key = scores_vmem[pl.ds(i * LANES, LANES)]
                match = (key > lo_excl) & (key <= hi_incl)
                if top_byte:
                    bucket = jnp.right_shift(key, L0_SHIFT) + jnp.int32(
                        NUM_BUCKETS // 2
                    )
                else:
                    bucket = jnp.bitwise_and(
                        jnp.right_shift(key, lvl_shift), jnp.int32(lvl_mask)
                    )
                hist_add(bucket, match)

            plsc.parallel_loop(0, active_walk, unroll=SCAN_UNROLL)(ref_body)

            sync_and_reduce_hist(lvl_idx % 2, on)

            sub_total = scan_glob(hist_bound)
            b2 = find_bucket(hist_bound, sub_total - quota)
            cum_at2 = vec_at(glob_vmem, b2)
            cum_lo2 = jnp.where(b2 > 0, vec_at(glob_vmem, jnp.maximum(b2 - 1, 0)), 0)
            c_above2 = sub_total - cum_at2
            cnt2 = cum_at2 - cum_lo2
            quota2 = quota - c_above2

            if top_byte:
                new_prefix = b2 - jnp.int32(NUM_BUCKETS // 2)
            else:
                new_prefix = jnp.left_shift(prefix, shift - lvl_shift) | b2
            new_lo, new_hi = key_window(new_prefix, jnp.int32(lvl_shift))
            new_done = (quota2 == cnt2) | (quota2 == 0)

            prefix = jnp.where(on, new_prefix, prefix)
            shift = jnp.where(on, jnp.int32(lvl_shift), shift)
            lo_excl = jnp.where(on, jnp.maximum(new_lo, floor_excl), lo_excl)
            hi_incl = jnp.where(on, new_hi, hi_incl)
            c_hi = jnp.where(on, c_hi + c_above2, c_hi)
            quota = jnp.where(on, quota2, quota)
            cnt = jnp.where(on, cnt2, cnt)
            done = done | (on & new_done)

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
            fill_bound = jnp.where((s == merger) & (total < k), k // LANES, 0)
        plsc.parallel_loop(0, fill_bound, unroll=4)(fill_body)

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
            elif compact:
                col_offset = cols_vmem[pl.ds(i * LANES, LANES)]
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

            @pl.when(active & (s != merger) & (chunks_s > 0))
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

            @pl.when((s == merger) & should_write)
            def _():
                grp_cnt_off = pl.multiple_of(
                    (w_slot * num_subcores + group_base) * LANES, LANES
                )
                pltpu.sync_copy(
                    shared_counts_vmem.at[pl.ds(grp_cnt_off, p * LANES)],
                    peer_hist_vmem.at[pl.ds(0, p * LANES)],
                )

                all_true = jnp.ones((LANES,), dtype=jnp.bool_)

                def append(src_idx, src_key, m_t, woff):
                    full_chunks = jnp.right_shift(m_t, 4)

                    def append_full(c):
                        dst = pl.ds(woff + c * LANES, LANES)
                        src = pl.ds(c * LANES, LANES)
                        plsc.store_compressed(
                            rowbuf_vmem.at[dst], src_idx[src], mask=all_true
                        )
                        if return_scores:
                            plsc.store_compressed(
                                keybuf_vmem.at[dst], src_key[src], mask=all_true
                            )

                    plsc.parallel_loop(0, full_chunks, unroll=4)(append_full)
                    tail_sel = lane_iota < jnp.bitwise_and(m_t, LANES - 1)
                    dst = pl.ds(woff + full_chunks * LANES, LANES)
                    src = pl.ds(full_chunks * LANES, LANES)
                    plsc.store_compressed(
                        rowbuf_vmem.at[dst], src_idx[src], mask=tail_sel
                    )
                    if return_scores:
                        plsc.store_compressed(
                            keybuf_vmem.at[dst], src_key[src], mask=tail_sel
                        )

                def gather_all_at_once():
                    """Every slice's picks staged in the candidate buffers (dead by
                    now), the peers' with DMAs in flight together, then appended in
                    slice order."""
                    counts = [vec_at(peer_hist_vmem, t * LANES) for t in range(p)]

                    def stage_own(c):
                        own = pl.ds(merger * k + c * LANES, LANES)
                        cand_vmem[own] = rowbuf_vmem[pl.ds(c * LANES, LANES)]
                        if return_scores:
                            cols_vmem[own] = keybuf_vmem[pl.ds(c * LANES, LANES)]

                    plsc.parallel_loop(0, _cdiv_dyn(m_s), unroll=4)(stage_own)

                    @functools.partial(pl.run_scoped, sem=pltpu.SemaphoreType.DMA(()))
                    def _(sem):
                        copies = []
                        for t, m_t in enumerate(counts):
                            if t == merger:
                                continue
                            n_t = pl.multiple_of(_cdiv_dyn(m_t) * LANES, LANES)
                            src = pl.ds(
                                pl.multiple_of(
                                    (w_slot * num_subcores + group_base + t) * k, LANES
                                ),
                                n_t,
                            )
                            dst = pl.ds(t * k, n_t)
                            pairs = [(shared_idx_vmem, cand_vmem)]
                            if return_scores:
                                pairs.append((shared_key_vmem, cols_vmem))
                            for src_ref, dst_ref in pairs:
                                copy = pltpu.make_async_copy(
                                    src_ref.at[src], dst_ref.at[dst], sem
                                )
                                copies.append((m_t > 0, copy))
                        for live, copy in copies:
                            pl.when(live)(copy.start)
                        for live, copy in copies:
                            pl.when(live)(copy.wait)

                    woff = jnp.int32(0)
                    for t, m_t in enumerate(counts):
                        off = t * k
                        append(
                            cand_vmem.at[pl.ds(off, k + LANES)],
                            cols_vmem.at[pl.ds(off, k + LANES)],
                            m_t,
                            woff,
                        )
                        woff = woff + m_t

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

                if merger:
                    gather_all_at_once()
                else:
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

    if maxima_hbm is not None:
        buf_count = 1 if (num_waves == 1 or slice_len > MAX_SLICE_WORDS) else 2

        def pipeline_step_coop(scores_vmem, len_slice_vmem, maxima_vmem):
            _run_step(scores_vmem, len_slice_vmem, None, None, None, maxima_vmem)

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
            pl.BlockSpec(
                (maxima_slice,),
                lambda w: (w * cores_per_chip + flat,),
                pipeline_mode=pl.Buffered(buf_count),
            ),
        )
        pltpu.emit_pipeline(
            pipeline_step_coop,
            grid=(num_waves,),
            in_specs=in_specs,
            out_specs=(),
        )(scores_hbm, lengths_hbm, maxima_hbm)
        return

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
    compact: bool | None = None,
    block_maxima: jax.Array | None = None,  # f32 | i32[b, >= n // 16]
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Single-stage SparseCore top-k on 32 subcores.

    When ``p == 1``, each subcore processes a full row independently.
    When ``p > 1``, groups of ``p`` subcores on the same SparseCore cooperatively
    process a row using a shared global histogram in ``VMEM_SHARED``.

    ``scores`` may be f32 or the same values already bitcast to i32; the kernel
    compares raw bits either way. A 3-D ``[b, n // 128, 128]`` table is read as
    its flat words when it needs no padding, with no 2-D relayout.

    ``width`` < n: top-k over each row's first ``width`` words, read in place at
    the row stride ``n`` (no XLA slice of the rows; see strided_reads_fit).

    ``block_maxima`` (used by the compact path only): word ``128 * j + l`` of a
    row is at most the largest of the row's keys ``2048 * j + 128 * m + l``
    (m < 16), as the scoring kernel can leave them; the candidate bound then
    reads these instead of a pass over the scores. Blocks reaching past the row
    length are skipped, so a row may carry padding words past ``n // 16``; its
    width must split into ``p`` slices of whole 16-word vectors.
    """
    b, row_stride = scores.shape[0], math.prod(scores.shape[1:])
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
    groups_per_chip = 32 // p
    slice_len = _align_to(n // p, LANES)
    num_waves = _cdiv(b, groups_per_chip)
    padded_b = num_waves * groups_per_chip
    # Off for unpartitioned rows (too few blocks for the bound), slices past
    # COMPACT_MAX_SLICE_WORDS and the DCP merge.
    compact = (
        (_compact_candidates() if compact is None else compact)
        and local_idxs is None
        and p > 1
        and slice_len <= COMPACT_MAX_SLICE_WORDS
        and slice_len % (16 * 16) == 0
    )
    strided = width is not None
    if strided:
        assert local_idxs is None and strided_reads_fit(row_stride, width, p)
    else:
        # When p == 1 and not dcp_merge, only lengths and outputs need padded_b
        # rows: padding scores would copy a decode step's few rows out to 32.
        pad_b = 0 if (p == 1 and local_idxs is None) else (padded_b - b)
        pad_n = slice_len * p - n
        if pad_b > 0 or pad_n > 0:
            words = jnp.pad(words.reshape(b, n), ((0, pad_b), (0, pad_n)))
    maxima_words = None
    if compact and block_maxima is not None and not strided:
        maxima_words = block_maxima.reshape(b, -1)
        m_words = maxima_words.shape[1]
        assert m_words >= n // 16 and m_words % (p * LANES) == 0, block_maxima.shape
        if maxima_words.dtype != jnp.int32:
            maxima_words = jax.lax.bitcast_convert_type(maxima_words, jnp.int32)
        if pad_b > 0:
            maxima_words = jnp.pad(maxima_words, ((0, pad_b), (0, 0)))
        maxima_words = maxima_words.reshape(-1)

    lengths = jnp.pad(row_lengths.astype(jnp.int32), (0, padded_b - b))
    wave_loop = local_idxs is None and maxima_words is None
    if wave_loop:
        # One flat copy, padded for the 16-lane reads at its end.
        lengths_in = jnp.pad(lengths, (0, LANES))
    else:
        if p > 1:
            lengths = jnp.repeat(lengths, p)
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
        num_cores=sc.num_cores,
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
        pltpu.VMEM((slice_len + LANES,), jnp.int32) if compact else None,  # cand_vmem
        pltpu.VMEM((slice_len + LANES,), jnp.int32) if compact else None,  # cols_vmem
        pltpu.VMEM((_cdiv(slice_len, 16) + LANES,), jnp.int32)
        if compact
        else None,  # maxv_vmem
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
        compact=compact,
    )
    if local_idxs is not None:
        orig_body = body_fn

        def body_fn(scores, lengths, idx, *rest):
            return orig_body(scores, lengths, *rest, local_idxs_hbm=idx)

    elif maxima_words is not None:
        orig_body = body_fn

        def body_fn(scores, lengths, maxima, *rest):
            return orig_body(
                scores, lengths, *rest, maxima_hbm=maxima, maxima_slice=m_words // p
            )

        extra_inputs = (maxima_words,)

    out = pl.kernel(
        body_fn,
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=scratch_types,
        mesh=mesh,
        name=f"sc_topk_direct_b{b}_n{n}_k{k}_p{p}"
        + (f"_s{row_stride}" if strided else ""),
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

    ``scores`` may also be ``[b, n // 128, 128]`` as a TensorCore kernel writes
    it: the partitioned path then reads its flat words without a 2-D relayout.
    """
    del stage2_scheduling_group_id
    if scores.ndim == 3 and scores.shape[-1] == 128:
        b, n = scores.shape[0], scores.shape[1] * 128
    elif scores.ndim == 2:
        b, n = scores.shape
    else:
        raise ValueError(f"scores must be 2D or [b, n // 128, 128], got {scores.shape}")
    if scores.dtype not in (jnp.float32, jnp.int32):
        raise ValueError(f"scores must be f32 or i32, got {scores.dtype}")
    if n % LANES != 0:
        raise ValueError(f"{n=} must be a multiple of {LANES}")
    if k % LANES != 0 or not 0 < k <= 4096:
        raise ValueError(f"{k=} must be a positive multiple of {LANES}, at most 4096")

    if row_lengths is None:
        row_lengths = jnp.full((b,), n, jnp.int32)
    else:
        row_lengths = row_lengths.astype(jnp.int32)

    p = _pick_partition(b, n, k)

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
    branch = jnp.sum(jnp.asarray([w for w, _ in buckets], jnp.int32) < max_len)
    # Flat before the switch, so the row-contiguous producer's buffer reaches every
    # branch as a bitcast rather than in a tiled 2-D layout.
    flat = (
        scores
        if scores.dtype == jnp.int32
        else jax.lax.bitcast_convert_type(scores, jnp.int32)
    ).reshape(-1)
    rows = flat.reshape(b, n)
    return jax.lax.switch(
        branch,
        [_run(w, wp, rows) for w, wp in buckets] + [_run(n, p, rows)],
        None,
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


def _compact_candidates() -> bool:
    # Read at trace time; a process keeps one value.
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_SCTOPK_COMPACT.get()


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
