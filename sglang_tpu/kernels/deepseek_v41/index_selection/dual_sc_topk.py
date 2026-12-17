# SPDX-License-Identifier: Apache-2.0
"""Fused 2-core SparseCore top-k for DeepSeek-V4.1 L20 candidate-publishing layers.

On TPU7x (two SparseCores per TensorCore, 16 subcores per SparseCore), layer 20
at verify sizes (rows <= 16, e.g. 6 and 12 rows) runs two independent SparseCore
top-k selections over the same dense scorer outputs (scores [rows, width] and
8-key block maxima [rows, width // 8]):

  * Core 0 (SC0, subcores 0..rows-1): folded 16-key block top-k (k=512 ascending
    key IDs, -1 suffix-padded).
  * Core 1 (SC1, subcores 0..rows-1): 8-key candidate block top-k (k=2048
    ascending block IDs, -1 suffix-padded, forcing the newest visible block to
    +inf directly in VMEM).

Running both inside a single ``VectorSubcoreMesh(num_cores=2, num_subcores=16)``
Pallas kernel guarantees concurrent SC0 || SC1 execution without XLA inter-call
serialization, eliminates the TensorCore ``newest_block_forced`` full-buffer
copy, and reuses the per-subcore VMEM scratch layout across both cores.

For batches whose context exceeds ``publish_slice * maxima_block`` tokens
(262,144 tokens at default ``publish_slice=32768``), SC0 still computes exact
key selection over the full width while an outer ``lax.cond`` computes the
partitioned full-width publication path on demand.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.kernels.deepseek_v41.index_selection.streaming_topk import (
    FP32_BITS,
    ORDERED_NEG_INF,
    RADIX_BITS,
    RADIX_BUCKETS,
    RADIX_MASK,
    _ordered_bits,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

# Widest single-subcore 8-key block-maxima slice held resident in SC1 VMEM
# (32768 * 8 = 262,144 tokens; 128 KiB, sharing SC0's 256 KiB maxima buffer).
DEFAULT_PUBLISH_SLICE = 32768


def _aligned_blocks(k: int, lanes: int) -> int:
    """Lane-aligned block count >= k + 1 so top blocks contain all top-k keys."""
    return pl.cdiv(k + 1, lanes) * lanes


def _aligned_lengths(rows: int, alignment: int) -> int:
    return pl.cdiv(rows, alignment) * alignment


def _stage_size(span_words: int, cap: int = 4096) -> int:
    """Largest power-of-two chunk dividing span_words, at most cap."""
    g = math.gcd(span_words, cap)
    # Keep power-of-two multiple of 128 for aligned HBM DMA transfers.
    out = 128
    while out * 2 <= g and (span_words % (out * 2)) == 0:
        out *= 2
    return out


def _maxima_stage(block_width: int) -> int:
    chunk = math.gcd(block_width, 8192)
    return chunk // 2


def is_supported(
    rows: int,
    width: int,
    k: int,
    *,
    block_size: int = 16,
    maxima_block: int = 8,
    publish: int = 2048,
    maxima_width: int | None = None,
    publish_slice: int = DEFAULT_PUBLISH_SLICE,
) -> bool:
    """Return True when the fused 2-core SC kernel supports this L20 shape."""
    info = get_tpu_info_or_none()
    if info is None:
        return False
    sc = info.sparse_core
    if sc is None or sc.num_cores < 2:
        return False
    lanes = sc.num_lanes
    alignment = info.num_lanes
    if not (1 <= rows <= sc.num_subcores):
        return False
    if (
        block_size < 1
        or maxima_block < 1
        or block_size % maxima_block != 0
        or lanes % block_size != 0
    ):
        return False
    fold = block_size // maxima_block
    if fold < 1 or (fold & (fold - 1)) != 0:
        return False
    if width % alignment != 0 or k % alignment != 0 or not (0 < k < width):
        return False
    if publish <= 0 or publish % lanes != 0:
        return False
    raw_blocks_8 = pl.cdiv(width, maxima_block)
    if maxima_width is None:
        maxima_width = raw_blocks_8
    if maxima_width < raw_blocks_8:
        return False
    eff_slice = min(publish_slice, maxima_width)
    if eff_slice < publish or eff_slice % alignment != 0:
        return False
    if _stage_size(eff_slice) < alignment:
        return False

    blocks = _aligned_blocks(k, lanes)
    if blocks * block_size >= width:
        return False
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    stage_16 = _maxima_stage(block_width)
    if stage_16 < lanes or (stage_16 % lanes) != 0:
        return False
    staged = 2 * fold * stage_16
    candidates = blocks * block_size
    work_words = max(block_width, candidates + lanes, eff_slice)
    key_id_words = max(candidates + lanes, publish)
    vmem_words = (
        staged
        + work_words
        + RADIX_BUCKETS
        + (blocks + k)
        + key_id_words
        + candidates
        + _aligned_lengths(rows, alignment)
    )
    return 4 * vmem_words <= sc.vmem_capacity_bytes


class _ByteRadix:
    """Four-pass byte radix selector over ordered uint32 keys in SC VMEM."""

    def __init__(self, histogram, lanes: int):
        self.histogram = histogram
        self.lanes = lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)

    def positions(self, chunk_idx):
        return chunk_idx * self.lanes + self.lane_ids

    def clear(self):
        @plsc.parallel_loop(0, RADIX_BUCKETS, self.lanes, unroll=4)
        def _zero(i):
            self.histogram[pl.ds(i, self.lanes)] = jnp.zeros(self.lanes, jnp.int32)

    def add_top_byte(self, ordered_bits):
        digits = (ordered_bits >> (FP32_BITS - RADIX_BITS)).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=ordered_bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def _pivot(self, quota):
        hist, lanes = self.histogram, self.lanes
        zero = jnp.asarray(0, jnp.int32)

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def total(i, running):
            cum = plsc.cumsum(hist[pl.ds(i, lanes)]) + running
            hist[pl.ds(i, lanes)] = cum
            return cum[-1]

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def find(i, bucket):
            below = hist[pl.ds(i, lanes)] <= total - quota
            return bucket + plsc.all_reduce_population_count(below)[0]

        bucket = jnp.minimum(find, RADIX_MASK)
        idx = jnp.maximum(bucket - self.lane_ids, 0)
        vals = plsc.load_gather(hist, [idx])
        cum, prev = vals[0], vals[1]
        cnt = cum - jnp.where(bucket > 0, prev, 0)
        return bucket, quota - (total - cum), total, cnt

    def find_threshold(self, values_buf, chunks, quota):
        lanes = self.lanes
        prefix, rem, total, cnt = self._pivot(jnp.int32(quota))
        keep_all = total <= quota
        done = keep_all | (rem == cnt)

        def _refine_step(step, state):
            pref, remaining, rem_bits, finished = state
            shift = FP32_BITS - 2 * RADIX_BITS - step * RADIX_BITS
            low = shift.astype(jnp.uint32)
            self.clear()

            @plsc.parallel_loop(0, jnp.where(finished, 0, chunks), unroll=8)
            def _scan(i):
                bits = values_buf[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                match = (bits >> (low + RADIX_BITS)) == pref.astype(jnp.uint32)
                digits = ((bits >> low) & RADIX_MASK).astype(jnp.int32)
                counts, last = plsc.scan_count(digits, mask=match)
                plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

            bkt, next_rem, _, bkt_cnt = self._pivot(remaining)
            next_rem = jnp.where(finished, remaining, next_rem)
            return (
                jnp.where(finished, pref, (pref << RADIX_BITS) | bkt),
                next_rem,
                jnp.where(finished, rem_bits, shift),
                finished | (next_rem == bkt_cnt),
            )

        steps = (FP32_BITS - RADIX_BITS) // RADIX_BITS
        prefix, rem, rem_bits, done = jax.lax.fori_loop(
            0,
            steps,
            _refine_step,
            (prefix, rem, jnp.int32(FP32_BITS - RADIX_BITS), done),
        )
        lower = prefix.astype(jnp.uint32) << rem_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, rem, done

    def emit_ids(
        self,
        values_buf,
        chunks,
        quota,
        selection,
        dst_buf,
        id_fn=None,
        offset=0,
    ):
        lanes = self.lanes
        id_fn = id_fn or self.positions
        total, lower, gate, rem, done = selection

        @plsc.parallel_loop(
            jnp.minimum((total // lanes) * lanes, quota), quota, lanes, unroll=4
        )
        def _pad_tail(i):
            dst_buf[pl.ds(offset + i, lanes)] = jnp.full(lanes, -1, jnp.int32)

        def _scatter(i, count, mask):
            ranks = plsc.cumsum(mask.astype(jnp.int32))
            slots = offset + count + ranks - 1
            plsc.store_scatter(dst_buf, [slots], id_fn(i), mask=mask)
            return count + plsc.all_reduce_population_count(mask)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=jnp.zeros(lanes, jnp.int32), unroll=8
        )
        def _emit_whole(i, count):
            bits = values_buf[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return _scatter(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32)),
            unroll=4,
        )
        def _emit_ties(i, state):
            count, seen_ties = state
            bits = values_buf[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            eq = bits == lower
            ranks = plsc.cumsum(eq.astype(jnp.int32)) + seen_ties
            chosen = (bits > lower) | (eq & (ranks <= rem))
            return _scatter(i, count, chosen), seen_ties + (
                plsc.all_reduce_population_count(eq)
            )


def dual_sc_folded_block_topk(
    scores: jax.Array,
    maxima: jax.Array,
    lengths: jax.Array,
    *,
    k: int = 512,
    publish: int = 2048,
    block_size: int = 16,
    maxima_block: int = 8,
    publish_slice: int = DEFAULT_PUBLISH_SLICE,
    scheduling_group_id: int | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """Run SC0 folded block top-k and SC1 candidate publication in one 2-core launch.

    Args:
        scores: FP32 [rows, width] dense token scores.
        maxima: FP32 [rows, maxima_width] raw 8-key block maxima (unmodified).
        lengths: Int32 [rows] visible token counts, clipped to [0, width].
        k: Top token IDs per row (512).
        publish: Top 8-key candidate block IDs per row (2048).
        block_size: Folded block width for SC0 (16).
        maxima_block: Raw maxima block width (8).
        publish_slice: Max 8-key blocks scanned by SC1 (32768 -> 262,144 tokens).

    Returns:
        ``(selected, published_short)``:
          * ``selected``: Int32 [rows, k] ascending key IDs, -1 padded (exact for
            every context up to ``width``).
          * ``published_short``: Int32 [rows, publish] ascending block IDs with
            newest visible block forced to +inf, -1 padded (exact whenever every
            row has ``cdiv(length, maxima_block) <= publish_slice``).
    """
    rows, width = scores.shape
    info = get_tpu_info_or_none()
    if info is None or info.sparse_core is None:
        raise NotImplementedError("SparseCore metadata is required")
    sc = info.sparse_core
    lanes = sc.num_lanes
    alignment = info.num_lanes
    eff_slice = min(publish_slice, maxima.shape[1])

    if not is_supported(
        rows,
        width,
        k,
        block_size=block_size,
        maxima_block=maxima_block,
        publish=publish,
        maxima_width=maxima.shape[1],
        publish_slice=eff_slice,
    ):
        raise ValueError(
            f"Unsupported dual_sc_folded_block_topk shape: rows={rows}, "
            f"width={width}, maxima={maxima.shape}, k={k}, publish={publish}"
        )

    fold = block_size // maxima_block
    blocks = _aligned_blocks(k, lanes)
    candidates = blocks * block_size
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    stage_16 = _maxima_stage(block_width)
    staged = 2 * fold * stage_16
    pub_stage = _stage_size(eff_slice)
    len_words = _aligned_lengths(rows, alignment)

    clipped = jnp.clip(lengths.astype(jnp.int32), 0, width)
    padded_lengths = jnp.pad(clipped, (0, len_words - rows))

    # Pad maxima width if needed for SC0's fold * block_width HBM reads.
    needed_maxima = max(fold * block_width, eff_slice)
    if maxima.shape[1] < needed_maxima:
        maxima_in = jnp.pad(
            maxima, ((0, 0), (0, needed_maxima - maxima.shape[1])), constant_values=-jnp.inf
        )
    else:
        maxima_in = maxima

    work_words = max(block_width, candidates + lanes, eff_slice)
    key_id_words = max(candidates + lanes, publish)

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=2,
        num_subcores=sc.num_subcores,
    )
    out_types = (
        jax.ShapeDtypeStruct((rows, k), jnp.int32),
        jax.ShapeDtypeStruct((rows, publish), jnp.int32),
    )

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=dict(
            stage_buf=pltpu.VMEM((staged,), jnp.float32),
            work_buf=pltpu.VMEM((work_words,), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            selected=pltpu.VMEM((blocks + k,), jnp.int32),
            key_ids=pltpu.VMEM((key_id_words,), jnp.int32),
            fetched=pltpu.VMEM((candidates,), jnp.float32),
            limits=pltpu.VMEM((len_words,), jnp.int32),
            dma_sems=pltpu.SemaphoreType.DMA((2,)),
            out_sem=pltpu.SemaphoreType.DMA,
            len_sem=pltpu.SemaphoreType.DMA,
            fetch_sem=pltpu.SemaphoreType.DMA,
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        name=f"dual_sc_l20_topk_r{rows}_k{k}_p{publish}",
        interpret=interpret,
    )
    def kernel(
        score_ref,
        length_ref,
        maxima_ref,
        out_ref,
        pub_ref,
        *,
        stage_buf,
        work_buf,
        histogram,
        selected,
        key_ids,
        fetched,
        limits,
        dma_sems,
        out_sem,
        len_sem,
        fetch_sem,
    ):
        core = jax.lax.axis_index("core")
        sub = jax.lax.axis_index("subcore")
        active = sub < rows

        @pl.when(active)
        def _run_active():
            radix = _ByteRadix(histogram, lanes)
            len_copy = pltpu.async_copy(length_ref, limits, len_sem)
            len_copy.wait()
            tokens = plsc.load_gather(limits, [jnp.full(lanes, sub, jnp.int32)])[0]

            # ------------------------------------------------------------------
            # Core 0 (SC0): folded 16-key block top-k -> out_ref[sub, :k]
            # ------------------------------------------------------------------
            @pl.when(core == 0)
            def _core0_block_topk():
                block_ids = selected.at[pl.ds(0, blocks)]
                key_out = selected.at[pl.ds(blocks, k)]
                span = lanes * block_size
                fold_offsets = [radix.lane_ids * fold + j for j in range(fold)]

                live_blocks = pl.cdiv(tokens, block_size)
                block_chunks = pl.cdiv(live_blocks, lanes)
                reads = pl.cdiv(live_blocks, stage_16)
                radix.clear()

                def _copy_max16(c):
                    slot = c % 2
                    return pltpu.make_async_copy(
                        maxima_ref.at[sub, pl.ds(c * fold * stage_16, fold * stage_16)],
                        stage_buf.at[pl.ds(slot * fold * stage_16, fold * stage_16)],
                        dma_sems.at[slot],
                    )

                pl.when(reads > 0)(lambda: _copy_max16(0).start())
                pl.when(reads > 1)(lambda: _copy_max16(1).start())

                @pl.loop(0, reads)
                def _land16(c):
                    _copy_max16(c).wait()
                    staging = (c % 2) * fold * stage_16

                    @plsc.parallel_loop(0, stage_16 // lanes, unroll=8)
                    def _fold_vec(i):
                        if fold == 1:
                            vals = stage_buf[pl.ds(staging + i * lanes, lanes)]
                        else:
                            win = stage_buf.at[
                                pl.ds(staging + i * lanes * fold, lanes * fold)
                            ]
                            vals = plsc.load_gather(win, [fold_offsets[0]])
                            for off in fold_offsets[1:]:
                                vals = jnp.maximum(vals, plsc.load_gather(win, [off]))
                        work_buf[pl.ds(c * stage_16 + i * lanes, lanes)] = vals

                    pl.when(c + 2 < reads)(lambda: _copy_max16(c + 2).start())
                    vecs = stage_16 // lanes
                    stop = jnp.minimum((c + 1) * vecs, block_chunks)

                    @plsc.parallel_loop(c * vecs, stop, unroll=8)
                    def _prep16(i):
                        pos = radix.positions(i)
                        vals = work_buf[pl.ds(i * lanes, lanes)]
                        bits = _ordered_bits(jnp.where(pos < live_blocks, vals, -jnp.inf))
                        work_buf[pl.ds(i * lanes, lanes)] = bits.view(jnp.float32)
                        radix.add_top_byte(bits)

                def _fetch_blocks(count):
                    vecs = pl.cdiv(count, lanes)

                    @pl.loop(0, vecs)
                    def _start_vec(v):
                        ids = block_ids[pl.ds(v * lanes, lanes)]
                        cols = jnp.maximum(ids, 0) * block_size
                        for j in range(lanes):
                            col = pl.multiple_of(cols[j], block_size)
                            pltpu.make_async_copy(
                                score_ref.at[sub, pl.ds(col, block_size)],
                                fetched.at[
                                    pl.ds((v * lanes + j) * block_size, block_size)
                                ],
                                fetch_sem,
                            ).start()

                    words = pl.ds(0, pl.multiple_of(vecs * span, span))

                    @pl.when(vecs > 0)
                    def _wait_fetch():
                        pltpu.make_async_copy(
                            score_ref.at[sub, words], fetched.at[words], fetch_sem
                        ).wait()

                def _select_stage(stage, chunks):
                    is_keys = stage == 1
                    quota = jnp.where(is_keys, k, blocks)
                    sel = radix.find_threshold(work_buf, chunks, quota)

                    def _id_of(i):
                        kept = key_ids[pl.ds(jnp.where(is_keys, i * lanes, 0), lanes)]
                        return jnp.where(is_keys, kept, radix.positions(i))

                    radix.emit_ids(
                        work_buf,
                        chunks,
                        quota,
                        sel,
                        selected,
                        _id_of,
                        jnp.where(is_keys, blocks, 0),
                    )
                    total, _, gate, _, _ = sel
                    chosen = jnp.where(is_keys, 0, jnp.minimum(total, blocks))
                    key_chunks = pl.cdiv(chosen * block_size, lanes)
                    _fetch_blocks(chosen)
                    radix.clear()

                    @plsc.parallel_loop(
                        0, key_chunks, carry=jnp.zeros(lanes, jnp.int32), unroll=4
                    )
                    def _gather_keys(i, kept):
                        cand = radix.positions(i)
                        owner = plsc.load_gather(block_ids, [cand // block_size])
                        owned = owner * block_size + cand % block_size
                        valid = (owner >= 0) & (owned < tokens)
                        vals = fetched[pl.ds(i * lanes, lanes)]
                        bits = _ordered_bits(jnp.where(valid, vals, -jnp.inf))
                        above = bits >= gate
                        slots = kept + plsc.cumsum(above.astype(jnp.int32)) - 1
                        plsc.store_scatter(
                            work_buf, [slots], bits.view(jnp.float32), mask=above
                        )
                        plsc.store_scatter(key_ids, [slots], owned, mask=above)
                        radix.add_top_byte(jnp.where(above, bits, jnp.uint32(0)))
                        return kept + plsc.all_reduce_population_count(above)

                    plsc.store_scatter(
                        work_buf,
                        [_gather_keys + radix.lane_ids],
                        jnp.zeros(lanes, jnp.float32),
                    )
                    return jnp.where(is_keys, chunks, pl.cdiv(_gather_keys[0], lanes))

                jax.lax.fori_loop(0, 2, _select_stage, block_chunks)
                pltpu.async_copy(key_out, out_ref.at[sub], out_sem).wait()

            # ------------------------------------------------------------------
            # Core 1 (SC1): 8-key candidate publication -> pub_ref[sub, :publish]
            # ------------------------------------------------------------------
            @pl.when(core == 1)
            def _core1_publish_topk():
                pub_out = key_ids.at[pl.ds(0, publish)]
                raw_live_8 = pl.cdiv(tokens, maxima_block)
                live_8 = jnp.minimum(raw_live_8, eff_slice)
                chunks_8 = pl.cdiv(live_8, lanes)
                reads_8 = pl.cdiv(live_8, pub_stage)
                radix.clear()

                def _copy_max8(c):
                    win = pl.ds(c * pub_stage, pub_stage)
                    return pltpu.make_async_copy(
                        maxima_ref.at[sub, win],
                        work_buf.at[win],
                        dma_sems.at[c % 2],
                    )

                pl.when(reads_8 > 0)(lambda: _copy_max8(0).start())
                if eff_slice > pub_stage:
                    pl.when(reads_8 > 1)(lambda: _copy_max8(1).start())

                @pl.loop(0, reads_8)
                def _land8(c):
                    _copy_max8(c).wait()
                    if eff_slice > pub_stage:
                        pl.when(c + 2 < reads_8)(lambda: _copy_max8(c + 2).start())
                    vecs = pub_stage // lanes
                    stop = jnp.minimum((c + 1) * vecs, chunks_8)

                    @plsc.parallel_loop(c * vecs, stop, unroll=8)
                    def _prep8(i):
                        pos = radix.positions(i)
                        vals = work_buf[pl.ds(i * lanes, lanes)]
                        # Publication rule: newest visible block always wins.
                        vals = jnp.where(pos == live_8 - 1, jnp.inf, vals)
                        vals = jnp.where(pos < live_8, vals, -jnp.inf)
                        bits = _ordered_bits(vals)
                        work_buf[pl.ds(i * lanes, lanes)] = bits.view(jnp.float32)
                        radix.add_top_byte(bits)

                sel_pub = radix.find_threshold(work_buf, chunks_8, publish)
                radix.emit_ids(work_buf, chunks_8, publish, sel_pub, pub_out)
                pltpu.async_copy(pub_out, pub_ref.at[sub], out_sem).wait()

    result = kernel(scores, padded_lengths, maxima_in)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result


def dual_sc_l20_select(
    scores: jax.Array,
    maxima: jax.Array,
    lengths: jax.Array,
    *,
    k: int = 512,
    publish: int = 2048,
    block_size: int = 16,
    maxima_block: int = 8,
    publish_slice: int = DEFAULT_PUBLISH_SLICE,
    long_publish_fn=None,
    scheduling_group_id: int | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array]:
    """L20 fused 2-core SC selection with exact >262K-context fallback.

    Runs ``dual_sc_folded_block_topk`` unconditionally outside any conditional
    (SC0 || SC1). If any row exceeds ``publish_slice * maxima_block`` tokens,
    an outer ``lax.cond`` invokes ``long_publish_fn(maxima, lengths)`` to get
    the exact full-width publication IDs.
    """
    selected, pub_short = dual_sc_folded_block_topk(
        scores,
        maxima,
        lengths,
        k=k,
        publish=publish,
        block_size=block_size,
        maxima_block=maxima_block,
        publish_slice=publish_slice,
        scheduling_group_id=scheduling_group_id,
        interpret=interpret,
    )
    eff_slice = min(publish_slice, maxima.shape[1])
    if eff_slice >= maxima.shape[1] or long_publish_fn is None:
        return selected, pub_short

    rows = scores.shape[0]
    clipped = jnp.clip(lengths.astype(jnp.int32), 0, scores.shape[1])
    live_8 = (clipped + maxima_block - 1) // maxima_block
    is_long = jnp.max(live_8) > eff_slice
    pub_long = jax.lax.cond(
        is_long,
        lambda _: long_publish_fn(maxima, clipped),
        lambda _: jnp.zeros((rows, publish), jnp.int32),
        None,
    )
    return selected, jnp.where(is_long, pub_long, pub_short)
