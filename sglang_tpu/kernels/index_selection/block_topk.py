# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact SparseCore top-k that scans only the highest-maximum key blocks.

Block maxima, reduced on SparseCore or supplied by the dense scorer, rank the
blocks first. Every key scoring above the `blocks`-th largest block maximum
lies in the top `blocks` blocks, and each of those blocks holds a key at or
above it (force_last_block forces one to +inf). With `blocks > k` their keys
therefore contain a valid top-k, so only they are gathered and radix-selected
instead of the whole score row.
"""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.kernels import scheduling_group

# Byte-wise radix passes over IEEE FP32 keys.
RADIX_BITS = jnp.iinfo(jnp.uint8).bits
RADIX_BUCKETS = 1 << RADIX_BITS
RADIX_MASK = RADIX_BUCKETS - 1
FP32_BITS = jnp.finfo(jnp.float32).bits
FP32_SIGN_BIT = 1 << (FP32_BITS - 1)
UINT32_MAX = jnp.iinfo(jnp.uint32).max
FP32_NEG_INF_BITS = 0xFF800000
ORDERED_NEG_INF = UINT32_MAX ^ FP32_NEG_INF_BITS


def ordered_bits(keys: jax.Array) -> jax.Array:
    """Preserve FP32 radix ordering, including signed zero."""
    bits = keys.view(jnp.uint32)
    sign = (bits.view(jnp.int32) >> (FP32_BITS - 1)).view(jnp.uint32)
    return bits ^ (sign | jnp.uint32(FP32_SIGN_BIT))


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

    def prepare(self, dest, chunks, values, unroll=4):
        """Stage ordered bits and seed their top-byte histogram."""
        self.clear()

        @plsc.parallel_loop(0, chunks, unroll=unroll)
        def stage(i):
            bits = ordered_bits(values(i))
            dest[pl.ds(i * self.lanes, self.lanes)] = bits.view(dest.dtype)
            self.add(bits)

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
        remaining_bits = jnp.int32(FP32_BITS - RADIX_BITS)
        for shift in reversed(range(0, FP32_BITS - RADIX_BITS, RADIX_BITS)):
            self.clear()

            @plsc.parallel_loop(0, jnp.where(done, 0, chunks), unroll=8)
            def refine(i, shift=shift, prefix=prefix):
                bits = values[pl.ds(i * lanes, lanes)].view(jnp.uint32)
                match = (bits >> (shift + RADIX_BITS)) == prefix.astype(jnp.uint32)
                digits = ((bits >> shift) & RADIX_MASK).astype(jnp.int32)
                counts, last = plsc.scan_count(digits, mask=match)
                plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

            bucket, next_remaining, _, count = self.pivot(remaining)
            prefix = jnp.where(done, prefix, (prefix << RADIX_BITS) | bucket)
            remaining = jnp.where(done, remaining, next_remaining)
            remaining_bits = jnp.where(done, remaining_bits, shift)
            done |= remaining == count
        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        floor = jnp.uint32(ORDERED_NEG_INF + 1)
        gate = jnp.where(keep_all, floor, jnp.maximum(lower, floor))
        return total, lower, gate, remaining, done

    def select(
        self, values, chunks, destination, ids=None, *, preserve_histogram=False
    ):
        quota = destination.shape[0]
        # Two quotas over the same keys share the original top-byte counts.
        offsets = range(0, RADIX_BUCKETS if preserve_histogram else 0, self.lanes)
        counts = [self.histogram[pl.ds(i, self.lanes)] for i in offsets]
        cutoff = self.threshold(values, chunks, quota)
        for i, count in zip(offsets, counts):
            self.histogram[pl.ds(i, self.lanes)] = count
        self.emit(values, chunks, quota, cutoff, destination, ids)
        return jnp.minimum(cutoff[0], quota)

    def emit(self, values, chunks, quota, selection, destination, ids=None):
        """Write `ids(i)` (default: positions) of the selected keys, -1 after."""
        lanes, ids = self.lanes, ids or self.positions
        total, lower, gate, remaining, done = selection

        @plsc.parallel_loop(
            jnp.minimum(total // lanes * lanes, quota), quota, lanes, unroll=4
        )
        def initialize(i):
            destination[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)

        def store(i, count, selected):
            ranks = plsc.cumsum(selected.astype(jnp.int32))
            plsc.store_scatter(destination, [count + ranks - 1], ids(i), mask=selected)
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


def default_blocks(k: int, lanes: int) -> int:
    """Lane-aligned blocks whose maxima give k true keys; +1 covers forced/unmasked tail."""
    return pl.cdiv(k + 1, lanes) * lanes


def _length_words(rows: int) -> int:
    """One-dimensional lengths, padded to whole lane-aligned HBM rows."""
    lanes = pltpu.get_tpu_info().num_lanes
    return pl.cdiv(rows, lanes) * lanes


def _chunk_size(width: int) -> int:
    """Elements per DMA when streaming a score or maxima row."""
    return math.gcd(width, 8192)


def _selection_plan(rows, width, k, block_size, maxima_block, publish_fine, publish=0):
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is None or rows < 1 or block_size < 1 or sc.num_lanes % block_size:
        return None
    alignment = info.num_lanes
    if (
        width % alignment
        or k % alignment
        or not 0 < k < width
        or publish % sc.num_lanes
        or publish_fine % sc.num_lanes
    ):
        return None
    block_width = pl.cdiv(pl.cdiv(width, block_size), alignment) * alignment
    fetch_limit = default_blocks(k, sc.num_lanes)
    blocks, fetch_block = fetch_limit, block_size
    chunk = _chunk_size(width)
    if maxima_block is not None:
        fold = block_size // maxima_block
        if block_size % maxima_block or fold & (fold - 1):
            return None
        if fold > 1:
            # Folded maxima staging (`fold * maxima_chunk`) shares the 2*chunk
            # score_buffers budget reserved below.
            if fold * _chunk_size(block_width) > 2 * chunk:
                return None
            if publish_fine:
                # Fine publication must keep >k blocks so their keys contain a
                # valid top-k, and fold <= maxima_block bounds child-block VMEM.
                if publish_fine <= k or fold > maxima_block:
                    return None
                blocks, fetch_block = publish_fine, maxima_block
    if blocks * fetch_block >= width:
        return None
    candidates = fetch_limit * fetch_block
    # Fine selection stages all children of the winning parents, then reuses
    # that buffer for the scores of the shortlisted children.
    fetched = max(candidates, blocks * (block_size // fetch_block))
    fixed_words = (
        RADIX_BUCKETS
        + blocks
        + max(blocks, candidates, publish)
        + k
        + _length_words(rows)
    )
    for resident in (True, False) if maxima_block is None else (False,):
        if not resident and chunk % (sc.num_lanes * block_size):
            continue
        for buffers in (2, 1):
            # Resident mode still allocates a 1-vector (`sc.num_lanes`) fetched scratch buffer.
            score_words = (
                buffers * width + sc.num_lanes if resident else 2 * chunk + fetched
            )
            words = fixed_words + buffers * block_width + score_words
            if 4 * words <= sc.vmem_capacity_bytes:
                return block_width, blocks, fetch_limit, fetch_block, resident, buffers
    return None


def is_supported(
    rows: int,
    width: int,
    k: int,
    block_size: int,
    given_maxima: bool = False,
    maxima_block: int | None = None,
    publish_maxima: int = 0,
    *,
    top_blocks: int = 0,
    resident_only: bool = False,
) -> bool:
    """Lane-aligned shapes whose block maxima fit SparseCore VMEM."""
    given = (maxima_block or block_size) if given_maxima else None
    plan = _selection_plan(
        rows,
        width,
        k,
        block_size,
        given,
        publish_maxima,
        publish=top_blocks,
    )
    return plan is not None and (not resident_only or plan[-2])


# Not jitted: an inner jit boundary would drop the scheduling-group metadata.
def block_topk(
    scores: jax.Array,
    lengths: jax.Array,
    *,
    k: int,
    block_size: int,
    top_blocks: int = 0,
    force_last_block: bool = False,
    maxima: jax.Array | None = None,
    maxima_block: int | None = None,
    publish_maxima: bool = False,
    scheduling_group_id: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Return ascending top-k key IDs per row, padded with -1.

    Args:
        scores: FP32 [rows, width]. Keys at or past a row's length are ignored
            when ``maxima`` is provided or ``force_last_block`` is True. When
            ``maxima is None`` and ``force_last_block`` is False, out-of-range
            tail keys must be -inf if ``top_blocks > 0``, and must contain no
            NaN even when ``top_blocks == 0`` (finite tail values are tolerated
            because ``default_blocks`` reserves one extra block).
        lengths: Int32 [rows] visible keys, clipped to [0, width].
        k: Selected keys per row. Negative infinity is never selected.
        block_size: Keys per block maximum.
        top_blocks: Also return the IDs of the `top_blocks` highest block
            maxima; ascending, -1 padded, and ties keep the lowest IDs.
        force_last_block: Rank each row's last visible block above every
            other block, so `top_blocks` always includes it.
        maxima: Optional FP32 [rows, cdiv(width, maxima_block) or more] maxima
            of each row's `maxima_block`-key blocks, bypassing full score reads.
        maxima_block: Keys per given maximum, dividing `block_size`.
        publish_maxima: Publish IDs at the supplied maxima granularity.
        scheduling_group_id: Optional XLA scheduling-group ID.
    """
    rows, width = scores.shape
    sc = plsc.get_sparse_core_info()
    lanes = sc.num_lanes
    given = maxima is not None
    publish = top_blocks
    maxima_block = maxima_block or block_size
    plan = _selection_plan(
        rows,
        width,
        k,
        block_size,
        maxima_block if given else None,
        publish if publish_maxima else 0,
        publish=publish,
    )
    if plan is None or scores.dtype != jnp.float32 or lengths.shape != (rows,):
        raise ValueError("Unsupported block top-k shapes or dtypes")
    block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan
    fold = block_size // maxima_block
    fine = fetch_block != block_size
    candidates = fetch_limit * fetch_block
    if given and (
        maxima.dtype != jnp.float32
        or maxima.shape[0] != rows
        or maxima.shape[1] < pl.cdiv(width, maxima_block)
    ):
        raise ValueError(
            "Block maxima must be FP32 [rows, cdiv(width, maxima_block)] or wider"
        )
    lengths = jnp.clip(lengths.astype(jnp.int32), 0, width)
    limit_words = _length_words(rows)
    token_lengths = jnp.pad(lengths, (0, limit_words - rows))
    chunk = _chunk_size(width)
    maxima_chunk = _chunk_size(block_width)
    staged = fold * maxima_chunk if fold > 1 else lanes
    inputs: tuple[jax.Array, ...] = (scores, token_lengths)
    if maxima is not None:
        columns = min(maxima.shape[1], fold * block_width)
        maxima = jnp.pad(
            maxima[:, :columns],
            ((0, 0), (0, fold * block_width - columns)),
            constant_values=-jnp.inf,
        )
        inputs += (maxima,)
    score_words = buffers * width if resident else staged if given else 2 * chunk
    fold_chunk = staged // 2
    alignment = pltpu.get_tpu_info().num_lanes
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
            maxima=pltpu.VMEM((block_width,), jnp.float32),
            histogram=pltpu.VMEM((RADIX_BUCKETS,), jnp.int32),
            block_ids=pltpu.VMEM((blocks,), jnp.int32),
            keys=pltpu.VMEM((max(candidates, publish),), jnp.int32),
            output=pltpu.VMEM((k,), jnp.int32),
            limits=pltpu.VMEM((limit_words,), jnp.int32),
            fetched=pltpu.VMEM(
                (lanes if resident else max(candidates, blocks * fold),),
                jnp.float32,
            ),
            score_sems=pltpu.SemaphoreType.DMA((2,)),
            maxima_sem=pltpu.SemaphoreType.DMA,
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
        block_ids,
        keys,
        output,
        limits,
        fetched,
        score_sems,
        maxima_sem,
        output_sem,
        length_sem,
        publish_sem,
        fetch_sem,
    ):
        maxima_ref, (out_ref, *publish_refs) = (
            (refs[0], refs[1:]) if given else (None, refs)
        )
        radix = Radix(histogram, lanes)
        first = jax.lax.axis_index("core") * mesh.num_subcores
        first += jax.lax.axis_index("subcore")
        stride = mesh.num_cores * mesh.num_subcores
        span = lanes * block_size

        def block_max(window, size):
            offsets = radix.lane_ids * size
            values = plsc.load_gather(window, [offsets])
            for j in range(1, size):
                values = jnp.maximum(values, plsc.load_gather(window, [offsets + j]))
            return values

        def scalar(ref, index):
            return plsc.load_gather(ref, [jnp.full(lanes, index, jnp.int32)])[0]

        def read_blocks(src, row, dst, count, size, sem, ids=None):
            """Issue all block DMAs before waiting on their shared semaphore."""

            def copy(slot, block):
                source = pl.ds(block * size, size)
                target = source if ids is None else pl.ds(slot * size, size)
                return pltpu.make_async_copy(src.at[row, source], dst.at[target], sem)

            @pl.loop(0, count)
            def issue(slot):
                block = slot if ids is None else scalar(ids, slot)
                copy(slot, block).start()

            pl.loop(0, count)(lambda _: copy(0, 0).wait())

        def expand_block_ids(parents, size, i):
            positions = radix.positions(i)
            parent = plsc.load_gather(parents, [positions // size])
            return parent, parent * size + positions % size

        def row_copy(row_id, slot):
            return pltpu.make_async_copy(
                score_ref.at[row_id],
                score_buffers.at[pl.ds(slot * width, width)],
                score_sems.at[slot],
            )

        def start_row(row_id, slot):
            if resident:
                row_copy(row_id, slot).start()

        def stream_maxima(src, row_id, elements, size, factor):
            """Overlap the next DMA with the reduction of the current chunk."""
            reads = pl.cdiv(elements, size)

            def read(c, slot):
                return pltpu.make_async_copy(
                    src.at[row_id, pl.ds(c * size, size)],
                    score_buffers.at[pl.ds(slot * size, size)],
                    score_sems.at[slot],
                )

            pl.when(reads > 0)(lambda: read(0, 0).start())

            @pl.loop(0, reads)
            def reduce_chunk(c):
                slot = c % 2
                read(c, slot).wait()
                pl.when(c + 1 < reads)(lambda: read(c + 1, 1 - slot).start())
                span_local = lanes * factor

                @plsc.parallel_loop(0, size // span_local, unroll=8)
                def reduce(i):
                    window = score_buffers.at[
                        pl.ds(slot * size + i * span_local, span_local)
                    ]
                    maxima[pl.ds(c * (size // factor) + i * lanes, lanes)] = block_max(
                        window, factor
                    )

        def select_and_publish_fine(row_id, tokens, parents, count):
            """Refine the best coarse blocks using their original fine maxima."""
            assert maxima_ref is not None
            live = pl.cdiv(tokens, maxima_block)
            child_chunks = pl.cdiv(count * fold, lanes)

            def child_ids(i):
                return expand_block_ids(parents, fold, i)[1]

            @pl.loop(0, pl.cdiv(live, block_width))
            def read_slice(c):
                start = c * block_width
                size = (
                    pl.cdiv(jnp.minimum(live - start, block_width), alignment)
                    * alignment
                )
                pltpu.async_copy(
                    maxima_ref.at[row_id, pl.ds(start, size)],
                    maxima.at[pl.ds(0, size)],
                    maxima_sem,
                ).wait()

                @plsc.parallel_loop(0, child_chunks, unroll=4)
                def gather(i):
                    ids = child_ids(i)
                    offset = ids - start
                    values = plsc.load_gather(maxima, [jnp.clip(offset, 0, size - 1)])
                    valid = (offset >= 0) & (offset < block_width) & (ids < live)
                    if force_last_block:
                        values = jnp.where(ids == live - 1, jnp.inf, values)
                    window = pl.ds(i * lanes, lanes)
                    previous = jnp.where(c == 0, -jnp.inf, fetched[window])
                    fetched[window] = jnp.where(valid, values, previous)

            radix.prepare(
                fetched, child_chunks, lambda i: fetched[pl.ds(i * lanes, lanes)]
            )
            count = radix.select(
                fetched,
                child_chunks,
                block_ids,
                child_ids,
                preserve_histogram=fetch_limit < publish,
            )
            (publish_ref,) = publish_refs
            pltpu.async_copy(block_ids, publish_ref.at[row_id], publish_sem).wait()
            if fetch_limit < publish:

                @pl.when(count > fetch_limit)
                def prune_fetches():
                    radix.select(
                        fetched,
                        child_chunks,
                        block_ids.at[pl.ds(0, fetch_limit)],
                        child_ids,
                    )

            return jnp.minimum(count, fetch_limit)

        def publish_ids(values, chunks, row_id):
            published = keys.at[pl.ds(0, publish)]
            radix.select(values, chunks, published, preserve_histogram=True)
            return pltpu.async_copy(published, publish_refs[0].at[row_id], publish_sem)

        length_copy = pltpu.async_copy(length_ref, limits, length_sem)
        pl.when(first < rows)(lambda: start_row(first, 0))
        length_copy.wait()

        @pl.loop(first, rows, step=stride)
        def row(row_id):
            slot = ((row_id - first) // stride) % buffers
            tokens = scalar(limits, row_id)
            if resident:
                row_copy(row_id, slot).wait()
            if buffers == 2:
                pl.when(row_id + stride < rows)(
                    lambda: start_row(row_id + stride, 1 - slot)
                )

            base = slot * width

            live_blocks = pl.cdiv(tokens, block_size)
            block_chunks = pl.cdiv(live_blocks, lanes)
            if given and fold == 1:
                reads = pl.cdiv(live_blocks, maxima_chunk)
                read_blocks(maxima_ref, row_id, maxima, reads, maxima_chunk, maxima_sem)
            elif given:
                stream_maxima(
                    maxima_ref,
                    row_id,
                    pl.cdiv(tokens, maxima_block),
                    fold_chunk,
                    fold,
                )
            elif not resident:
                stream_maxima(score_ref, row_id, tokens, chunk, block_size)

            def block_values(i):
                positions = radix.positions(i)
                values = (
                    block_max(
                        score_buffers.at[pl.ds(base + i * span, span)],
                        block_size,
                    )
                    if resident
                    else maxima[pl.ds(i * lanes, lanes)]
                )
                if force_last_block:
                    values = jnp.where(positions == live_blocks - 1, jnp.inf, values)
                return jnp.where(positions < live_blocks, values, -jnp.inf)

            radix.prepare(maxima, block_chunks, block_values, unroll=8)
            publish_copy = None
            if publish and not fine:
                publish_copy = publish_ids(maxima, block_chunks, row_id)

            parents = keys.at[pl.ds(0, blocks)] if fine else block_ids
            chosen_blocks = radix.select(maxima, block_chunks, parents)
            if fine:
                chosen_blocks = select_and_publish_fine(
                    row_id, tokens, parents, chosen_blocks
                )

            if publish_copy is not None:
                publish_copy.wait()

            def owners(i):
                return expand_block_ids(block_ids, fetch_block, i)

            key_chunks = pl.cdiv(chosen_blocks * fetch_block, lanes)
            if not resident:
                read_blocks(
                    score_ref,
                    row_id,
                    fetched,
                    chosen_blocks,
                    fetch_block,
                    fetch_sem,
                    block_ids,
                )

            def key_values(i):
                owner, ids = owners(i)
                valid = (owner >= 0) & (ids < tokens)
                if resident:
                    index = base + jnp.where(valid, ids, 0)
                    values = plsc.load_gather(score_buffers, [index])
                else:
                    values = fetched[pl.ds(i * lanes, lanes)]
                return jnp.where(valid, values, -jnp.inf)

            radix.prepare(keys, key_chunks, key_values)
            if buffers == 1:
                pl.when(row_id + stride < rows)(lambda: start_row(row_id + stride, 0))
            selection = radix.threshold(keys, key_chunks, k)

            @pl.when(row_id > first)
            def wait_previous_output():
                pltpu.make_async_copy(
                    output, out_ref.at[row_id - stride], output_sem
                ).wait()

            radix.emit(keys, key_chunks, k, selection, output, lambda i: owners(i)[1])
            pltpu.async_copy(output, out_ref.at[row_id], output_sem)

        @pl.when(first < rows)
        def drain():
            last_row = first + ((rows - 1 - first) // stride) * stride
            pltpu.make_async_copy(output, out_ref.at[last_row], output_sem).wait()

    return scheduling_group.tag(
        kernel(*inputs) if publish else kernel(*inputs)[0], scheduling_group_id
    )
