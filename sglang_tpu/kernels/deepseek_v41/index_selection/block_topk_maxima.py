# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v41/index_selection/block_topk.py
#   and the Radix selector of publication.py (6f1db431ae).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact SparseCore top-k that scans only the highest-maximum key blocks.

Block maxima, reduced on SparseCore, rank the blocks first. Every key scoring
above the `blocks`-th largest block maximum lies in the top `blocks` blocks,
and each of those blocks holds a key at or above it (publication forces one
to +inf). With `blocks > k` their keys therefore contain a valid top-k, so
only they are gathered and radix-selected instead of the whole score row.

Rows that fit SparseCore VMEM stay resident. Wider rows (1M-token contexts)
stream: maxima come from chunked score reads, and only the chosen blocks are
fetched from HBM.

This kernel (radix refinement loop, stage-2 pruning, vectorized
fetch, caller-given and folded block maxima) beside the cp0-based
`block_topk.py`, which stays the default; SGLANG_TPU_DSV41_IDX_MAXIMA selects
this one. Kept from ours: one lane group past k blocks with or without
publication.
"""

import math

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


def default_blocks(k: int, lanes: int, forced: bool = True) -> int:
    """Lane-aligned blocks whose maxima give k true keys; a forced block adds one."""
    return pl.cdiv(k + forced, lanes) * lanes


class Radix:
    """Radix selection over ordered FP32 key bits staged in VMEM.

    Byte histograms refine the quota-th largest key, then one pass emits the
    winners in candidate order, so IDs come out ascending without a sort.
    """

    def __init__(self, histogram, lanes):
        self.histogram, self.lanes = histogram, lanes
        self.lane_ids = jnp.arange(lanes, dtype=jnp.int32)

    def positions(self, i):
        return i * self.lanes + self.lane_ids

    def clear(self):
        @plsc.parallel_loop(0, RADIX_BUCKETS, self.lanes, unroll=4)
        def clear(i):
            self.histogram[pl.ds(i, self.lanes)] = jnp.zeros(self.lanes, jnp.int32)

    def add(self, bits):
        """Count the top byte of the keys above -inf."""
        digits = (bits >> (FP32_BITS - RADIX_BITS)).astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=bits > ORDERED_NEG_INF)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def pivot(self, quota):
        """The bucket holding the quota-th largest counted key."""
        histogram, lanes = self.histogram, self.lanes
        zero = jnp.asarray(0, jnp.int32)

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def total(i, running):
            cumulative = plsc.cumsum(histogram[pl.ds(i, lanes)]) + running
            histogram[pl.ds(i, lanes)] = cumulative
            return cumulative[-1]

        @plsc.parallel_loop(0, RADIX_BUCKETS, lanes, carry=zero, unroll=2)
        def find(i, bucket):
            below = histogram[pl.ds(i, lanes)] <= total - quota
            return bucket + plsc.all_reduce_population_count(below)[0]

        bucket = jnp.minimum(find, RADIX_MASK)
        index = jnp.maximum(bucket - self.lane_ids, 0)
        gathered = plsc.load_gather(histogram, [index])
        cumulative, previous = gathered[0], gathered[1]
        count = cumulative - jnp.where(bucket > 0, previous, 0)
        return bucket, quota - (total - cumulative), total, count

    def threshold(self, values, chunks, quota):
        """The quota-th largest key; the top byte's histogram is filled."""
        lanes = self.lanes
        prefix, remaining, total, count = self.pivot(jnp.int32(quota))
        keep_all = total <= quota
        done = keep_all | (remaining == count)

        # A loop, not unrolled: each copy of the refinement adds program
        # that the SparseCore loads on every call.
        def refine_byte(step, state):
            prefix, remaining, remaining_bits, done = state
            shift = FP32_BITS - 2 * RADIX_BITS - step * RADIX_BITS
            # Unsigned, so the key shifts stay logical.
            low = shift.astype(jnp.uint32)
            self.clear()

            @plsc.parallel_loop(0, jnp.where(done, 0, chunks), unroll=8)
            def refine(i):
                bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                match = (bits >> (low + RADIX_BITS)) == prefix.astype(jnp.uint32)
                digits = ((bits >> low) & RADIX_MASK).astype(jnp.int32)
                counts, last = plsc.scan_count(digits, mask=match)
                plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

            bucket, next_remaining, _, count = self.pivot(remaining)
            remaining = jnp.where(done, remaining, next_remaining)
            return (
                jnp.where(done, prefix, (prefix << RADIX_BITS) | bucket),
                remaining,
                jnp.where(done, remaining_bits, shift),
                done | (remaining == count),
            )

        state = (prefix, remaining, jnp.int32(FP32_BITS - RADIX_BITS), done)
        steps = (FP32_BITS - RADIX_BITS) // RADIX_BITS
        prefix, remaining, remaining_bits, done = jax.lax.fori_loop(
            0, steps, refine_byte, state
        )
        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, remaining, done

    def emit(self, values, chunks, quota, selection, destination, ids=None, offset=0):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after,
        from `destination[offset]` on."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def initialize(i):
            destination[pl.ds(offset + i, lanes)] = jnp.full(lanes, -1, jnp.int32)

        def store(i, count, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            slots = offset + count + ranks - 1
            plsc.store_scatter(destination, [slots], ids(i), mask=selected)
            return count + plsc.all_reduce_population_count(selected)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=jnp.zeros(lanes, jnp.int32), unroll=8
        )
        def emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32)),
            unroll=4,
        )
        def emit_ranked(i, state):
            count, ties = state
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            equal = bits == lower
            ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
            selected = (bits > lower) | (equal & (ranks <= remaining))
            return store(i, count, selected), ties + plsc.all_reduce_population_count(
                equal
            )

    def emit_with_bits(self, values, chunks, selection, id_dest, bits_dest, ids=None):
        """Emit selected (id, ordered-bit-f32) pairs without -1 padding; return count."""
        lanes, ids = self.lanes, ids or self.positions
        _, lower, gate, remaining, done = selection
        zero = jnp.int32(0)

        def store(i, count, bits, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            slots = jnp.where(selected, count + ranks - 1, zero)
            plsc.store_scatter(id_dest, [slots], ids(i), mask=selected)
            plsc.store_scatter(
                bits_dest, [slots], bits.view(jnp.float32), mask=selected
            )
            return count + plsc.all_reduce_population_count(selected)

        @plsc.parallel_loop(
            0, jnp.where(done, chunks, 0), carry=jnp.zeros(lanes, jnp.int32), unroll=8
        )
        def emit_whole(i, count):
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            return store(i, count, bits, bits >= gate)

        @plsc.parallel_loop(
            0,
            jnp.where(done, 0, chunks),
            carry=(jnp.zeros(lanes, jnp.int32), jnp.zeros(lanes, jnp.int32)),
            unroll=4,
        )
        def emit_ranked(i, state):
            count, ties = state
            bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
            equal = bits == lower
            ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
            selected = (bits > lower) | (equal & (ranks <= remaining))
            return store(i, count, bits, selected), (
                ties + plsc.all_reduce_population_count(equal)
            )

        return jnp.where(done, emit_whole[0], emit_ranked[0][0])


def _length_words(rows: int) -> int:
    """One-dimensional lengths, padded to whole lane-aligned HBM rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk(width: int) -> int:
    """Score keys per streamed read when the row is not resident."""
    return math.gcd(width, 8192)


def _vmem_words(rows, width, block_width, k, blocks, block_size, buffers, resident):
    # Resident rows keep whole score rows; streamed rows keep two chunks and
    # the chosen blocks' fetched keys.
    rows_words = (
        buffers * width if resident else 2 * _chunk(width) + blocks * block_size
    )
    keys = blocks * block_size + plsc.get_sparse_core_info().num_lanes
    return (
        rows_words
        # Block maxima, later the kept keys' bits.
        + max(buffers * block_width, keys)
        + RADIX_BUCKETS
        + blocks
        # Kept key IDs, and published IDs (at most as many).
        + 2 * keys
        + k
        + _length_words(rows)
    )


def _plan(rows, width, block_width, k, blocks, block_size, allow_resident=True):
    """(resident, buffers): resident rows when they fit, double-buffered if room."""
    capacity = plsc.get_sparse_core_info().vmem_capacity_bytes
    sizes = (rows, width, block_width, k, blocks, block_size)
    for resident in (True, False) if allow_resident else (False,):
        for buffers in (2, 1):
            if 4 * _vmem_words(*sizes, buffers, resident) <= capacity:
                return resident, buffers
    return None


def _maxima_chunk(block_width: int) -> int:
    """Block maxima per read of given maxima."""
    return math.gcd(block_width, 8192)


def is_supported(
    rows: int,
    width: int,
    k: int,
    block_size: int,
    given_maxima: bool = False,
    maxima_block: int | None = None,
) -> bool:
    """Lane-aligned shapes whose block maxima fit SparseCore VMEM.

    `given_maxima`: the caller supplies the maxima, which streams the rows;
    `maxima_block` keys each (default `block_size`), folded into blocks.
    """
    if jax.default_backend() != "tpu":
        return False
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None or rows < 1 or block_size < 1 or sc.num_lanes % block_size:
        return False
    alignment = info.num_lanes
    if width % alignment or k % alignment or not 0 < k < width:
        return False
    blocks = default_blocks(k, sc.num_lanes)
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    plan = _plan(rows, width, block_width, k, blocks, block_size, not given_maxima)
    # Streamed rows fetch whole vectors of blocks in tile-aligned spans.
    span = sc.num_lanes * block_size
    streamable = _chunk(width) % span == 0 and span % alignment == 0
    if given_maxima and maxima_block:
        fold = block_size // maxima_block
        # Folded maxima are staged in the two score chunks streamed rows keep.
        staged = fold * _maxima_chunk(block_width)
        if block_size % maxima_block or fold & (fold - 1) or staged > 2 * _chunk(width):
            return False
    return blocks * block_size < width and plan is not None and (plan[0] or streamable)


def _par_enabled() -> bool:
    """SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    return mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR)


def _resolve_partitions(
    rows: int, sc, partitions: int | None
) -> int:
    """Number of cooperative subcores per row (1, 2, or 4)."""
    if partitions is None:
        if not _par_enabled():
            return 1
        # Small verify batches under-utilize the 32 SparseCore subcores:
        # <= 8 rows use p=4 (up to 32 subcores, 1 wave), 9..16 rows use p=2
        # (up to 32 subcores, 1 wave), > 16 rows keep p=1.
        if rows <= 8:
            p = 4
        elif rows <= 16:
            p = 2
        else:
            p = 1
    else:
        p = int(partitions)
    if p not in (1, 2, 4) or sc.num_subcores % p:
        raise ValueError(f"Unsupported cooperative partition factor p={p}")
    return p


def _block_topk_coop(
    scores: jax.Array,
    token_lengths: jax.Array,
    maxima_in: jax.Array,
    *,
    rows: int,
    width: int,
    k: int,
    blocks: int,
    block_size: int,
    block_width: int,
    publish: int,
    fold: int,
    p: int,
    sc,
    scheduling_group_id: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compact 2-barrier cooperative p-subcore SparseCore block_topk (SC-Cut 3).

    Runs all three selection phases (0: lock-free 1/p Stage-1 maxima top-s1_quota;
    1: parallel Stage-1 merge + balanced 1/p Stage-2 block fetch & filter;
    2: subcore-0 final Stage-2 top-k) through ONE single copy of Radix.threshold,
    Radix.emit_with_bits, and the VMEM_SHARED gather helper inside a 3-iteration
    fori_loop so SparseCore instruction-memory load stays near p=1 while
    executing only 2 subcore_barrier() calls per row. Bit-exact to p=1.
    """
    lanes = sc.num_lanes
    num_subcores = sc.num_subcores
    groups_per_core = num_subcores // p
    num_cores = min(sc.num_cores, pl.cdiv(rows, groups_per_core))
    num_groups = num_cores * groups_per_core
    num_waves = pl.cdiv(rows, num_groups)

    stage = math.gcd(block_width // p, 2048 if fold > 1 else 4096)
    alignment = pltpu.get_tpu_info().num_lanes
    gran = math.gcd(block_width // p, alignment)
    max_part_gran = pl.cdiv(block_width // gran, p)
    max_local_blocks = pl.cdiv(max(max_part_gran * gran, lanes), stage) * stage

    s1_quota = max(blocks, publish)
    s1_merge_cap = p * s1_quota
    local_blocks_cap = pl.cdiv(pl.cdiv(blocks, p), lanes) * lanes
    s2_local_cap = local_blocks_cap * block_size
    s2_merge_cap = p * s2_local_cap
    span = lanes * block_size
    staged_words = 2 * fold * stage if fold > 1 else lanes

    sh_stride = max(s1_quota, s2_local_cap)
    maxima_words = max(max_local_blocks, s1_merge_cap, s2_merge_cap) + lanes
    key_ids_words = max(s1_merge_cap, s2_merge_cap) + lanes
    local_words = sh_stride + lanes

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=num_cores,
        num_subcores=num_subcores,
    )
    out_types = (jax.ShapeDtypeStruct((rows, k), jnp.int32),)
    if publish:
        out_types += (jax.ShapeDtypeStruct((rows, publish), jnp.int32),)

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=dict(
            score_buffers=pltpu.VMEM((staged_words,), jnp.float32),
            maxima=pltpu.VMEM((maxima_words,), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            local_ids=pltpu.VMEM((local_words,), jnp.int32),
            local_bits=pltpu.VMEM((local_words,), jnp.float32),
            peer_counts=pltpu.VMEM((p * lanes,), jnp.int32),
            my_block_ids=pltpu.VMEM((local_blocks_cap,), jnp.int32),
            output=pltpu.VMEM((k + lanes,), jnp.int32),
            published=pltpu.VMEM((max(publish, lanes) + lanes,), jnp.int32),
            key_ids=pltpu.VMEM((key_ids_words,), jnp.int32),
            fetched=pltpu.VMEM((s2_local_cap,), jnp.float32),
            limits=pltpu.VMEM((_length_words(rows),), jnp.int32),
            count_scratch=pltpu.VMEM((lanes,), jnp.int32),
            shared_counts=pltpu.VMEM_SHARED((2 * num_subcores * lanes,), jnp.int32),
            shared_ids=pltpu.VMEM_SHARED((2 * num_subcores * sh_stride,), jnp.int32),
            shared_bits=pltpu.VMEM_SHARED(
                (2 * num_subcores * sh_stride,), jnp.float32
            ),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            fetch_sem=pltpu.SemaphoreType.DMA,
            output_sem=pltpu.SemaphoreType.DMA,
            length_sem=pltpu.SemaphoreType.DMA,
            publish_sem=pltpu.SemaphoreType.DMA,
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name=f"block_topk_p{p}",
    )
    def kernel(
        score_ref,
        length_ref,
        maxima_ref,
        *out_refs,
        score_buffers,
        maxima,
        histogram,
        local_ids,
        local_bits,
        peer_counts,
        my_block_ids,
        output,
        published,
        key_ids,
        fetched,
        limits,
        count_scratch,
        shared_counts,
        shared_ids,
        shared_bits,
        score_sems,
        fetch_sem,
        output_sem,
        length_sem,
        publish_sem,
    ):
        out_ref, *publish_refs = out_refs
        radix = Radix(histogram, lanes)
        zero = jnp.int32(0)
        core = jax.lax.axis_index("core")
        sub = jax.lax.axis_index("subcore")
        group_in_core = sub // p
        part = sub % p
        group_base = group_in_core * p
        global_group = core * groups_per_core + group_in_core
        folded = [radix.lane_ids * fold + j for j in range(fold)]

        def read_maxima_slice(row_id, b_start, b_end, live_blocks, local_vecs, reads):
            def copy_chunk(c):
                slot = c % 2
                off = pl.multiple_of(c * stage, alignment)
                if fold == 1:
                    return pltpu.make_async_copy(
                        maxima_ref.at[row_id, pl.ds(b_start + off, stage)],
                        maxima.at[pl.ds(off, stage)],
                        score_sems.at[slot],
                    )
                return pltpu.make_async_copy(
                    maxima_ref.at[
                        row_id, pl.ds(fold * (b_start + off), fold * stage)
                    ],
                    score_buffers.at[pl.ds(slot * fold * stage, fold * stage)],
                    score_sems.at[slot],
                )

            pl.when(reads > 0)(lambda: copy_chunk(0).start())
            pl.when(reads > 1)(lambda: copy_chunk(1).start())

            @pl.loop(0, reads)
            def _land(c):
                copy_chunk(c).wait()
                vectors = stage // lanes
                stop = jnp.minimum((c + 1) * vectors, local_vecs)
                if fold > 1:
                    staging = (c % 2) * fold * stage
                    c_vecs = stop - c * vectors

                    @plsc.parallel_loop(0, c_vecs, unroll=8)
                    def _fold(i):
                        window = score_buffers.at[
                            pl.ds(staging + i * lanes * fold, lanes * fold)
                        ]
                        vals = plsc.load_gather(window, [folded[0]])
                        for off in folded[1:]:
                            vals = jnp.maximum(vals, plsc.load_gather(window, [off]))
                        maxima[pl.ds(c * stage + i * lanes, lanes)] = vals

                pl.when(c + 2 < reads)(lambda: copy_chunk(c + 2).start())

                @plsc.parallel_loop(c * vectors, stop, unroll=8)
                def _prep(i):
                    positions = b_start + i * lanes + radix.lane_ids
                    vals = maxima[pl.ds(i * lanes, lanes)]
                    if publish:
                        vals = jnp.where(positions == live_blocks - 1, jnp.inf, vals)
                    live = positions < b_end
                    bits = _ordered_bits(jnp.where(live, vals, -jnp.inf))
                    maxima[pl.ds(i * lanes, lanes)] = bits.view(jnp.float32)
                    radix.add(bits)

        def fetch_local_blocks(row_id, count):
            vectors = pl.cdiv(count, lanes)

            @pl.loop(0, vectors)
            def _start(v):
                ids = my_block_ids[pl.ds(v * lanes, lanes)]
                columns = jnp.maximum(ids, 0) * block_size
                for j in range(lanes):
                    column = pl.multiple_of(columns[j], block_size)
                    pltpu.make_async_copy(
                        score_ref.at[row_id, pl.ds(column, block_size)],
                        fetched.at[pl.ds((v * lanes + j) * block_size, block_size)],
                        fetch_sem,
                    ).start()

            words = pl.ds(0, pl.multiple_of(vectors * span, span))

            @pl.when(vectors > 0)
            def _wait():
                pltpu.make_async_copy(
                    score_ref.at[row_id, words], fetched.at[words], fetch_sem
                ).wait()

        def gather_pairs_and_hist(slot):
            src = pl.multiple_of((slot * num_subcores + group_base) * lanes, lanes)
            pltpu.sync_copy(
                shared_counts.at[pl.ds(src, p * lanes)],
                peer_counts.at[pl.ds(0, p * lanes)],
            )
            radix.clear()

            def _peer_step(t, offset):
                aligned_t = pl.multiple_of(
                    plsc.load_gather(
                        peer_counts, [jnp.full((lanes,), t * lanes, jnp.int32)]
                    )[0],
                    lanes,
                )
                vecs_t = aligned_t // lanes
                dst_off = pl.multiple_of(offset, lanes)

                @pl.when(vecs_t > 0)
                def _copy():
                    peer_off = pl.multiple_of(
                        (slot * num_subcores + group_base + t) * sh_stride, lanes
                    )
                    c_bits = pltpu.make_async_copy(
                        shared_bits.at[pl.ds(peer_off, aligned_t)],
                        maxima.at[pl.ds(dst_off, aligned_t)],
                        score_sems.at[0],
                    )
                    c_ids = pltpu.make_async_copy(
                        shared_ids.at[pl.ds(peer_off, aligned_t)],
                        key_ids.at[pl.ds(dst_off, aligned_t)],
                        score_sems.at[1],
                    )
                    c_bits.start()
                    c_ids.start()
                    c_bits.wait()

                    @plsc.parallel_loop(0, vecs_t, unroll=8)
                    def _hist(i):
                        radix.add(
                            maxima[pl.ds(dst_off + i * lanes, lanes)].view(jnp.uint32)
                        )

                    c_ids.wait()

                return offset + aligned_t

            total_offset = jax.lax.fori_loop(0, p, _peer_step, zero)
            return total_offset // lanes

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        length_copy.wait()

        @pl.loop(0, num_waves)
        def _wave(wave):
            row_id = wave * num_groups + global_group
            active = row_id < rows
            safe_row = jnp.where(active, row_id, zero)
            tokens = jnp.where(
                active,
                plsc.load_gather(limits, [jnp.full((lanes,), safe_row, jnp.int32)])[0],
                zero,
            )
            live_blocks = pl.cdiv(tokens, block_size)
            total_gran = pl.cdiv(live_blocks, gran)
            g_start = (part * total_gran) // p
            g_end = ((part + 1) * total_gran) // p
            b_start = pl.multiple_of(g_start * gran, alignment)
            b_end = jnp.minimum(g_end * gran, live_blocks)
            local_blocks = jnp.maximum(b_end - b_start, zero)
            local_vecs = pl.cdiv(local_blocks, lanes)
            reads = pl.cdiv(local_blocks, stage)

            @pl.when(active)
            def _read_s1():
                radix.clear()
                read_maxima_slice(row_id, b_start, b_end, live_blocks, local_vecs, reads)

            def _select_phase(phase, chunks):
                is_p0 = phase == 0
                is_p1 = phase == 1
                is_p2 = phase == 2
                run_sel = active & ((~is_p2) | (part == 0))
                quota = jnp.where(is_p0, s1_quota, jnp.where(is_p1, blocks, k))

                if publish:
                    (publish_ref,) = publish_refs

                    @pl.when(active & is_p1 & (part == 0))
                    def _do_pub():
                        pub_sel = radix.threshold(maxima, chunks, publish)
                        radix.emit(
                            maxima,
                            chunks,
                            publish,
                            pub_sel,
                            published,
                            ids=lambda i: key_ids[pl.ds(i * lanes, lanes)],
                        )
                        pltpu.async_copy(
                            published.at[pl.ds(0, publish)],
                            publish_ref.at[row_id],
                            publish_sem,
                        ).wait()
                        radix.clear()

                        @plsc.parallel_loop(0, chunks, unroll=8)
                        def _refill(i):
                            radix.add(
                                maxima[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                            )

                eff_chunks = jnp.where(run_sel, chunks, zero)
                sel = radix.threshold(maxima, eff_chunks, quota)
                _, _, gate, _, _ = sel

                def _ids(i):
                    kept = key_ids[pl.ds(jnp.where(is_p0, zero, i * lanes), lanes)]
                    return jnp.where(is_p0, b_start + i * lanes + radix.lane_ids, kept)

                cnt = radix.emit_with_bits(
                    maxima, eff_chunks, sel, local_ids, local_bits, ids=_ids
                )
                count_scratch[pl.ds(0, lanes)] = jnp.full((lanes,), cnt, jnp.int32)

                # Phase 1: balanced 1/p Stage-2 block fetch & bits >= gate filter.
                @pl.when(active & is_p1)
                def _stage2_fetch():
                    chosen_total = cnt
                    my_start = (part * chosen_total) // p
                    my_end = ((part + 1) * chosen_total) // p
                    my_blocks = my_end - my_start
                    my_bvecs = pl.cdiv(my_blocks, lanes)

                    @plsc.parallel_loop(0, my_bvecs, unroll=4)
                    def _copy_bids(i):
                        pos = i * lanes + radix.lane_ids
                        valid = pos < my_blocks
                        src_idx = jnp.where(valid, my_start + pos, zero)
                        vals = plsc.load_gather(local_ids, [src_idx])
                        my_block_ids[pl.ds(i * lanes, lanes)] = jnp.where(
                            valid, vals, -1
                        )

                    fetch_local_blocks(row_id, my_blocks)
                    key_chunks = pl.cdiv(my_blocks * block_size, lanes)

                    @plsc.parallel_loop(
                        0, key_chunks, carry=jnp.zeros(lanes, jnp.int32), unroll=4
                    )
                    def _filt(i, kept):
                        candidate = radix.positions(i)
                        owner = plsc.load_gather(my_block_ids, [candidate // block_size])
                        owned = owner * block_size + candidate % block_size
                        valid = (owner >= 0) & (owned < tokens)
                        vals = fetched[pl.ds(i * lanes, lanes)]
                        bits = _ordered_bits(jnp.where(valid, vals, -jnp.inf))
                        above = bits >= gate
                        slots = jnp.where(
                            above,
                            kept + plsc.cumsum(above.astype(jnp.int32)) - 1,
                            zero,
                        )
                        plsc.store_scatter(
                            local_bits, [slots], bits.view(jnp.float32), mask=above
                        )
                        plsc.store_scatter(local_ids, [slots], owned, mask=above)
                        return kept + plsc.all_reduce_population_count(above)

                    count_scratch[pl.ds(0, lanes)] = jnp.full(
                        (lanes,), _filt[0], jnp.int32
                    )

                # Phases 0 & 1: push local winners -> barrier -> gather peer slices.
                @pl.when(phase < 2)
                def _exchange():
                    slot = phase & 1

                    @pl.when(active)
                    def _push():
                        push_cnt = count_scratch[pl.ds(0, lanes)][0]
                        aligned = pl.multiple_of(
                            pl.cdiv(push_cnt, lanes) * lanes, lanes
                        )

                        @pl.when(push_cnt < aligned)
                        def _pad_tail():
                            last_base = pl.multiple_of(
                                (push_cnt // lanes) * lanes, lanes
                            )
                            rem = push_cnt - last_base
                            keep = radix.lane_ids < rem
                            local_bits[pl.ds(last_base, lanes)] = jnp.where(
                                keep,
                                local_bits[pl.ds(last_base, lanes)],
                                jnp.float32(0.0),
                            )
                            local_ids[pl.ds(last_base, lanes)] = jnp.where(
                                keep,
                                local_ids[pl.ds(last_base, lanes)],
                                jnp.int32(-1),
                            )

                        count_scratch[pl.ds(0, lanes)] = jnp.full(
                            (lanes,), aligned, jnp.int32
                        )
                        cnt_dst = pl.multiple_of(
                            (slot * num_subcores + sub) * lanes, lanes
                        )
                        pltpu.sync_copy(
                            count_scratch.at[pl.ds(0, lanes)],
                            shared_counts.at[pl.ds(cnt_dst, lanes)],
                        )

                        @pl.when(aligned > 0)
                        def _push_bufs():
                            dst = pl.multiple_of(
                                (slot * num_subcores + sub) * sh_stride, lanes
                            )
                            c_ids = pltpu.make_async_copy(
                                local_ids.at[pl.ds(0, aligned)],
                                shared_ids.at[pl.ds(dst, aligned)],
                                score_sems.at[0],
                            )
                            c_bits = pltpu.make_async_copy(
                                local_bits.at[pl.ds(0, aligned)],
                                shared_bits.at[pl.ds(dst, aligned)],
                                score_sems.at[1],
                            )
                            c_ids.start()
                            c_bits.start()
                            c_ids.wait()
                            c_bits.wait()

                    plsc.subcore_barrier()

                    @pl.when(active & (is_p0 | (part == 0)))
                    def _pull():
                        next_vecs = gather_pairs_and_hist(slot)
                        count_scratch[pl.ds(0, lanes)] = jnp.full(
                            (lanes,), next_vecs, jnp.int32
                        )

                # Phase 2: subcore 0 writes padded ascending top-k output to HBM.
                @pl.when(active & is_p2 & (part == 0))
                def _write_out():
                    @pl.when(wave > 0)
                    def _wait_prev():
                        pltpu.make_async_copy(
                            output.at[pl.ds(0, k)],
                            out_ref.at[row_id - num_groups],
                            output_sem,
                        ).wait()

                    @plsc.parallel_loop(0, k // lanes, unroll=4)
                    def _copy_out(i):
                        pos = i * lanes + radix.lane_ids
                        vals = local_ids[pl.ds(i * lanes, lanes)]
                        output[pl.ds(i * lanes, lanes)] = jnp.where(pos < cnt, vals, -1)

                    pltpu.async_copy(
                        output.at[pl.ds(0, k)], out_ref.at[row_id], output_sem
                    )

                return count_scratch[pl.ds(0, lanes)][0]

            jax.lax.fori_loop(0, 3, _select_phase, local_vecs)

        @pl.when((part == 0) & (global_group < rows))
        def _drain():
            last_row = global_group + ((rows - 1 - global_group) // num_groups) * num_groups
            pltpu.make_async_copy(
                output.at[pl.ds(0, k)], out_ref.at[last_row], output_sem
            ).wait()

    result = kernel(scores, token_lengths, maxima_in)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result if publish else result[0]


# Not jitted: an inner jit boundary would drop the scheduling-group metadata.
def block_topk(
    scores: jax.Array,
    lengths: jax.Array,
    *,
    k: int,
    block_size: int,
    publish: int = 0,
    maxima: jax.Array | None = None,
    maxima_block: int | None = None,
    scheduling_group_id: int | None = None,
    partitions: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Return ascending top-k key IDs per row, padded with -1.

    Args:
        scores: FP32 [rows, width]; keys from a row's length to the end of its
            last block are -inf. Later keys are never read unmasked.
        lengths: Int32 [rows] visible keys, clipped to [0, width].
        k: Selected keys per row. Negative infinity is never selected.
        block_size: Keys per block maximum.
        publish: Also return the IDs of the `publish` highest block maxima,
            the newest visible block forced first; ascending, -1 padded, and
            ties keep the lowest IDs.
        maxima: Optional FP32 [rows, cdiv(width, maxima_block) or more] maxima
            of each row's `maxima_block`-key blocks, as `scores` holds them
            (so -inf from a row's length to the end of its last `block_size`
            block); later blocks are never read. Given, the kernel
            reads them instead of reducing the scores, and fetches only the
            chosen blocks' keys.
        maxima_block: Keys per given maximum, a power-of-two divisor of
            `block_size` (default `block_size`); finer maxima are folded as
            they are read, for blocks whose maxima would not fit VMEM.
        scheduling_group_id: Optional XLA scheduling-group ID.
    """
    rows, width = scores.shape
    sc = plsc.get_sparse_core_info()
    lanes, alignment = sc.num_lanes, pltpu.get_tpu_info().num_lanes
    if (
        scores.dtype != jnp.float32
        or lengths.shape != (rows,)
        or not is_supported(
            rows, width, k, block_size, maxima is not None, maxima_block
        )
        or publish % lanes
    ):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    # Always one lane group past k blocks: with exactly k blocks, rows lose
    # one key equal to the k-th value (iid scores, no ties needed).
    blocks = default_blocks(k, lanes)
    candidates = blocks * block_size
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    given = maxima is not None
    maxima_block = maxima_block or block_size
    fold = block_size // maxima_block
    if given and (
        maxima.dtype != jnp.float32
        or maxima.shape[0] != rows
        or maxima.shape[1] < pl.cdiv(width, maxima_block)
        or block_size % maxima_block
        or fold & (fold - 1)
    ):
        raise ValueError(
            "Block maxima must be FP32 [rows, cdiv(width, maxima_block)] or wider, "
            "with maxima_block a power-of-two divisor of block_size"
        )
    lengths = jnp.clip(lengths.astype(jnp.int32), 0, width)
    # 1-D: a [rows, lanes] buffer pads each row to 128 lanes in VMEM.
    token_lengths = jnp.pad(lengths, (0, _length_words(rows) - rows))
    plan = _plan(
        rows, width, block_width, k, blocks, block_size, allow_resident=not given
    )
    assert plan is not None
    resident, buffers = plan
    chunk = _chunk(width)
    # Folded given maxima are staged in the score buffer, which streamed rows
    # size for two chunks.
    maxima_chunk = _maxima_chunk(block_width)
    staged = fold * maxima_chunk if fold > 1 else lanes
    inputs = (scores, token_lengths)
    if given:
        columns = min(maxima.shape[1], fold * block_width)
        maxima = jnp.pad(
            maxima[:, :columns], ((0, 0), (0, fold * block_width - columns))
        )
        p = _resolve_partitions(rows, sc, partitions)
        if p > 1 and block_width % (p * alignment) == 0:
            return _block_topk_coop(
                scores,
                token_lengths,
                maxima,
                rows=rows,
                width=width,
                k=k,
                blocks=blocks,
                block_size=block_size,
                block_width=block_width,
                publish=publish,
                fold=fold,
                p=p,
                sc=sc,
                scheduling_group_id=scheduling_group_id,
            )
        inputs += (maxima,)
    # Streamed rows read scores in two alternating chunks.
    score_words = buffers * width if resident else staged if given else 2 * chunk
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=min(sc.num_cores, pl.cdiv(rows, sc.num_subcores)),
    )
    out_types = (jax.ShapeDtypeStruct((rows, k), jnp.int32),)
    if publish:
        out_types += (jax.ShapeDtypeStruct((rows, publish), jnp.int32),)

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=dict(
            score_buffers=pltpu.VMEM((score_words,), jnp.float32),
            # Block maxima, then the kept keys' bits.
            maxima=pltpu.VMEM((max(block_width, candidates + lanes),), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            # The chosen block IDs, then the selected key IDs.
            selected=pltpu.VMEM((blocks + k,), jnp.int32),
            published=pltpu.VMEM((max(publish, lanes),), jnp.int32),
            key_ids=pltpu.VMEM((candidates + lanes,), jnp.int32),
            limits=pltpu.VMEM((_length_words(rows),), jnp.int32),
            # Streamed rows: the chosen blocks' keys, fetched from HBM.
            fetched=pltpu.VMEM((lanes if resident else candidates,), jnp.float32),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            output_sem=pltpu.SemaphoreType.DMA,
            length_sem=pltpu.SemaphoreType.DMA,
            publish_sem=pltpu.SemaphoreType.DMA,
            fetch_sem=pltpu.SemaphoreType.DMA,
        ),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="block_topk",
    )
    def kernel(
        score_ref,
        length_ref,
        *refs,
        score_buffers,
        maxima,
        histogram,
        selected,
        published,
        key_ids,
        limits,
        fetched,
        score_sems,
        output_sem,
        length_sem,
        publish_sem,
        fetch_sem,
    ):
        maxima_ref, (out_ref, *publish_refs) = (
            (refs[0], refs[1:]) if given else (None, refs)
        )
        radix = Radix(histogram, lanes)
        block_ids = selected.at[pl.ds(0, blocks)]
        output = selected.at[pl.ds(blocks, k)]
        strided = [radix.lane_ids * block_size + j for j in range(block_size)]
        first = jax.lax.axis_index("core") * mesh.num_subcores
        first += jax.lax.axis_index("subcore")
        stride = mesh.num_cores * mesh.num_subcores

        span = lanes * block_size

        def block_max(window):
            """Lane j reduces block j of a `span`-key window. The stride-
            `block_size` offsets are constant; SC loads reject strided slices."""
            values = plsc.load_gather(window, [strided[0]])
            for offset in strided[1:]:
                values = jnp.maximum(values, plsc.load_gather(window, [offset]))
            return values

        def row_copy(row_id, slot):
            """The copy of a resident row's scores into its buffer slot."""
            return pltpu.make_async_copy(
                score_ref.at[row_id],
                score_buffers.at[pl.ds(slot * width, width)],
                score_sems.at[slot],
            )

        def start_row(row_id, slot):
            if resident:
                row_copy(row_id, slot).start()

        def stream_maxima(row_id, tokens):
            """Reduce the visible chunks' block maxima, reading two chunks ahead."""
            reads = pl.cdiv(tokens, chunk)

            def read(c, s):
                return pltpu.make_async_copy(
                    score_ref.at[row_id, pl.ds(c * chunk, chunk)],
                    score_buffers.at[pl.ds(s * chunk, chunk)],
                    score_sems.at[s],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                s = c % 2
                read(c, s).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - s).start())

                @plsc.parallel_loop(0, chunk // span, unroll=8)
                def reduce(i):
                    window = score_buffers.at[pl.ds(s * chunk + i * span, span)]
                    start = c * (chunk // block_size) + i * lanes
                    maxima[pl.ds(start, lanes)] = block_max(window)

        folded = [radix.lane_ids * fold + j for j in range(fold)]

        # Given maxima are read in half chunks, two in flight, each prepared as
        # it lands; folded ones are staged in the halves of the score buffer.
        stage = maxima_chunk // 2

        def read_maxima(row_id, live_blocks, block_chunks, prepare):
            """Read and prepare the given maxima of the visible blocks."""
            reads = pl.cdiv(live_blocks, stage)

            def copy(c):
                slot = c % 2
                if fold == 1:
                    window = pl.ds(c * stage, stage)
                    return pltpu.make_async_copy(
                        maxima_ref.at[row_id, window],
                        maxima.at[window],
                        score_sems.at[slot],
                    )
                return pltpu.make_async_copy(
                    maxima_ref.at[row_id, pl.ds(c * fold * stage, fold * stage)],
                    score_buffers.at[pl.ds(slot * fold * stage, fold * stage)],
                    score_sems.at[slot],
                )

            pl.when(reads > 0)(lambda: copy(0).start())
            pl.when(reads > 1)(lambda: copy(1).start())

            @pl.loop(0, reads)
            def land(c):
                copy(c).wait()
                if fold > 1:
                    staging = (c % 2) * fold * stage

                    @plsc.parallel_loop(0, stage // lanes, unroll=8)
                    def reduce(i):
                        # Lane j folds the `fold` maxima of its block; strided
                        # slices are refused, so gather at constant offsets.
                        window = score_buffers.at[
                            pl.ds(staging + i * lanes * fold, lanes * fold)
                        ]
                        values = plsc.load_gather(window, [folded[0]])
                        for offset in folded[1:]:
                            values = jnp.maximum(
                                values, plsc.load_gather(window, [offset])
                            )
                        maxima[pl.ds(c * stage + i * lanes, lanes)] = values

                pl.when(c + 2 < reads)(lambda: copy(c + 2).start())
                vectors = stage // lanes
                prepare(c * vectors, jnp.minimum((c + 1) * vectors, block_chunks))

        def fetch_blocks(row_id, count):
            """DMA the keys of the first `count` chosen blocks into `fetched`.

            Whole vectors of block IDs are read, so lane extraction stays off
            each copy; blocks past `count` (-1) fetch block 0 unread.
            """
            vectors = pl.cdiv(count, lanes)

            @pl.loop(0, vectors)
            def start(v):
                ids = block_ids[pl.ds(v * lanes, lanes)]
                columns = jnp.maximum(ids, 0) * block_size
                for j in range(lanes):
                    column = pl.multiple_of(columns[j], block_size)
                    pltpu.make_async_copy(
                        score_ref.at[row_id, pl.ds(column, block_size)],
                        fetched.at[pl.ds((v * lanes + j) * block_size, block_size)],
                        fetch_sem,
                    ).start()

            # One wait for every copy: a descriptor of their total size, of the
            # same HBM-to-VMEM kind so the semaphore counts the same units.
            words = pl.ds(0, pl.multiple_of(vectors * span, span))

            @pl.when(vectors > 0)
            def _():
                pltpu.make_async_copy(
                    score_ref.at[row_id, words], fetched.at[words], fetch_sem
                ).wait()

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        pl.when(first < rows)(lambda: start_row(first, 0))
        length_copy.wait()

        @pl.loop(first, rows, step=stride)
        def row(row_id):
            slot = ((row_id - first) // stride) % buffers
            if resident:
                row_copy(row_id, slot).wait()
            if buffers == 2:
                pl.when(row_id + stride < rows)(
                    lambda: start_row(row_id + stride, 1 - slot)
                )
            tokens = plsc.load_gather(limits, [jnp.full(lanes, row_id, jnp.int32)])[0]

            # Stage 1: the top `blocks` blocks by maximum, in block order.
            live_blocks = pl.cdiv(tokens, block_size)
            block_chunks = pl.cdiv(live_blocks, lanes)
            base = slot * width
            radix.clear()

            def block_values(i):
                if not resident:
                    return maxima[pl.ds(i * lanes, lanes)]
                # Blocks past the length read in-row keys; the caller masks them.
                return block_max(score_buffers.at[pl.ds(base + i * span, span)])

            def prepare(start, stop):
                @plsc.parallel_loop(start, stop, unroll=8)
                def prepare_blocks(i):
                    positions = radix.positions(i)
                    values = block_values(i)
                    if publish:
                        # Publication rule: the newest visible block always wins.
                        values = jnp.where(
                            positions == live_blocks - 1, jnp.inf, values
                        )
                    live = positions < live_blocks
                    bits = _ordered_bits(jnp.where(live, values, -jnp.inf))
                    maxima[pl.ds(i * lanes, lanes)] = bits.view(jnp.float32)
                    radix.add(bits)

            if given:
                read_maxima(row_id, live_blocks, block_chunks, prepare)
            else:
                if not resident:
                    stream_maxima(row_id, tokens)
                prepare(0, block_chunks)

            publish_copy = None
            if publish:
                (publish_ref,) = publish_refs
                top = radix.threshold(maxima, block_chunks, publish)
                radix.emit(maxima, block_chunks, publish, top, published)
                publish_copy = pltpu.async_copy(
                    published, publish_ref.at[row_id], publish_sem
                )
                # The selection consumed the histogram; refill its top byte.
                radix.clear()

                @plsc.parallel_loop(0, block_chunks, unroll=8)
                def refill(i):
                    radix.add(maxima[pl.ds(i * lanes, lanes)].view(jnp.uint32))

            # Stage 1 selects blocks, stage 2 their keys, through one copy of
            # the selection: the SparseCore loads the program on every call.
            def select(stage, chunks):
                keys = stage == 1
                quota = jnp.where(keys, k, blocks)
                selection = radix.threshold(maxima, chunks, quota)

                @pl.when(keys & (row_id > first))
                def wait_previous_output():
                    pltpu.make_async_copy(
                        output, out_ref.at[row_id - stride], output_sem
                    ).wait()

                def ids(i):
                    kept = key_ids[pl.ds(jnp.where(keys, i * lanes, 0), lanes)]
                    return jnp.where(keys, kept, radix.positions(i))

                offset = jnp.where(keys, blocks, 0)
                radix.emit(maxima, chunks, quota, selection, selected, ids, offset)

                # After stage 1: the chosen blocks' keys, from the resident row
                # or HBM, replace the block maxima.
                total, _, gate, _, _ = selection
                chosen_blocks = jnp.where(keys, 0, jnp.minimum(total, blocks))
                key_chunks = pl.cdiv(chosen_blocks * block_size, lanes)
                if not resident:
                    fetch_blocks(row_id, chosen_blocks)
                radix.clear()

                # Each chosen block holds a key at or above the blocks' gate, so
                # the k-th largest key does too: keep only such keys, in order.
                @plsc.parallel_loop(
                    0, key_chunks, carry=jnp.zeros(lanes, jnp.int32), unroll=4
                )
                def gather_keys(i, kept):
                    candidate = radix.positions(i)
                    owner = plsc.load_gather(block_ids, [candidate // block_size])
                    owned = owner * block_size + candidate % block_size
                    valid = (owner >= 0) & (owned < tokens)
                    if resident:
                        index = base + jnp.where(valid, owned, 0)
                        values = plsc.load_gather(score_buffers, [index])
                    else:
                        values = fetched[pl.ds(i * lanes, lanes)]
                    bits = _ordered_bits(jnp.where(valid, values, -jnp.inf))
                    above = bits >= gate
                    slots = kept + plsc.cumsum(above.astype(jnp.int32)) - 1
                    plsc.store_scatter(
                        maxima, [slots], bits.view(jnp.float32), mask=above
                    )
                    plsc.store_scatter(key_ids, [slots], owned, mask=above)
                    radix.add(jnp.where(above, bits, jnp.uint32(0)))
                    return kept + plsc.all_reduce_population_count(above)

                # Zero bits pad the last vector below every selected key.
                plsc.store_scatter(
                    maxima,
                    [gather_keys + radix.lane_ids],
                    jnp.zeros(lanes, jnp.float32),
                )
                return jnp.where(keys, chunks, pl.cdiv(gather_keys[0], lanes))

            jax.lax.fori_loop(0, 2, select, block_chunks)
            if publish_copy is not None:
                publish_copy.wait()
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)
            if buffers == 1:
                pl.when(row_id + stride < rows)(lambda: start_row(row_id + stride, 0))

        @pl.when(first < rows)
        def drain():
            last_row = first + ((rows - 1 - first) // stride) * stride
            pltpu.make_async_copy(output, out_ref.at[last_row], output_sem).wait()

    result = kernel(*inputs)
    if scheduling_group_id is not None:
        result = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            result,
        )
    return result if publish else result[0]
