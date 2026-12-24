# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and gather packed FP8 candidate caches for cross-layer reuse."""

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.kernels.index_selection.fp8.pages import (
    TOKENS_PER_ROW,
    cache_layout,
)
from sglang_tpu.models.deepseek_v41.kernels.index_candidates.tuned import (
    PAGED_MQA_GATHER_CONFIG,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

# Candidate block sizes the SparseCore gather supports; see PAGED_MQA_GATHER_CONFIG.
SPARSE_CANDIDATE_BLOCK_SIZES = tuple(PAGED_MQA_GATHER_CONFIG)


def validate_candidate_block_size(block: int) -> None:
    if block not in SPARSE_CANDIDATE_BLOCK_SIZES:
        raise ValueError(
            "DeepSeek-V4.1 TPU candidate gather supports block sizes "
            f"{SPARSE_CANDIDATE_BLOCK_SIZES}, got candidate_block_size={block}"
        )


def _blocks_per_page(page_size: int, block: int) -> int:
    validate_candidate_block_size(block)
    if page_size < block or page_size % block:
        raise ValueError(
            f"Candidate block size {block} must divide page size {page_size}"
        )
    return page_size // block


class PreparedCandidates(NamedTuple):
    """Group-shared K and per-query mappings for candidate scoring."""

    keys: jax.Array  # Contiguous packed FP8 K region per group.
    # Per-query logical IDs: exclusive/shared or shared/exclusive; -1 is padding.
    candidate_block_ids: jax.Array
    offsets: jax.Array  # Group g owns queries [offsets[g], offsets[g + 1]).
    valid_queries: jax.Array  # Valid request-ID mask in input query order.
    block_spans: jax.Array  # Per-query [union start, sorted-segment split], in blocks.


class CandidateMetadata(NamedTuple):
    """Pre-gather metadata; remaining fields match PreparedCandidates."""

    # Per-group cache block IDs; each identifies one block within a page.
    # -1 marks invalid entries or padding.
    physical_block_ids: jax.Array
    candidate_block_ids: jax.Array
    offsets: jax.Array
    valid_queries: jax.Array
    block_spans: jax.Array


def prepare_candidates(
    cache: jax.Array,
    pages: jax.Array,
    candidates: jax.Array,
    requests_ids: jax.Array,
    block: int,
    width: int,
    *,
    ascending: bool = True,
    page_stride: int | None = None,
) -> PreparedCandidates:
    """Gather packed FP8 K for candidate unions shared by query groups.

    Args:
        cache: Packed FP8 cache, ``uint8 [pages, 33, 4, page_size]`` or
            word-row-padded ``int32 [..., 128]``.
        pages: Dense [requests, max_pages_per_request] physical page table;
            valid page counts vary by request, bounded by sequence lengths.
        candidates: [queries, candidate_count] logical block IDs; -1 is padding.
        requests_ids: [queries] request IDs; each request's queries are contiguous.
        block: Tokens per candidate block; one of SPARSE_CANDIDATE_BLOCK_SIZES.
        width: Logical token range upper bound.
        ascending: Whether candidate rows already ascend with -1 suffix padding.
        page_stride: Word rows between consecutive physical index pages for
            padded ``int32`` caches (defaults to tightly packed page rows).

    Returns:
        PreparedCandidates with gathered K, logical block mappings, query group
        offsets, validity and the start/split of each query window.
    """
    cache_pages, _, page_size, _, _ = cache_layout(
        cache.shape, cache.dtype, page_stride=page_stride
    )
    metadata = prepare_candidate_metadata(
        pages,
        candidates,
        requests_ids,
        block,
        width,
        cache_pages=cache_pages,
        page_size=page_size,
        ascending=ascending,
    )
    keys = gather_candidate_keys(
        cache,
        metadata.physical_block_ids,
        metadata.offsets,
        block=block,
        page_stride=page_stride,
    )
    return PreparedCandidates(keys, *metadata[1:])


def prepare_candidate_metadata(
    pages: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    block: int,
    width: int,
    *,
    cache_pages: int,
    page_size: int,
    ascending: bool = True,
) -> CandidateMetadata:
    """Pair queries of even-sized requests; odd-sized requests stay unpaired.

    Args:
        pages: Dense [requests, max_pages_per_request] physical page table;
            valid page counts vary by request, bounded by sequence lengths.
        candidates: [queries, candidate_count] logical block IDs; -1 is padding.
        requests: [queries] request IDs; each request's queries are contiguous.
        block: Tokens per candidate block.
        width: Logical token range upper bound.
        cache_pages: Physical cache page count.
        page_size: Tokens per cache page.
        ascending: Whether candidate rows already ascend with -1 suffix padding.

    Returns:
        Per-group physical fragments, per-query block IDs and window spans,
        grouping offsets and validity mask, all in input query order.
    """
    blocks_per_packed_page = _blocks_per_page(TOKENS_PER_ROW, block)
    tokens = candidates.shape[0]
    valid = (requests >= 0) & (requests < pages.shape[0])

    rows = jnp.arange(tokens, dtype=jnp.int32)
    boundary = requests[1:] != requests[:-1]
    begin_mask = jnp.concatenate((jnp.ones(1, jnp.bool_), boundary))
    end_mask = jnp.concatenate((boundary, jnp.ones(1, jnp.bool_)))
    # cummax/cummin lower to one reduce-window; associative_scan unrolls into
    # log2(tokens) levels of tiny serial slice/pad ops.
    first = lax.cummax(jnp.where(begin_mask, rows, 0))
    end = lax.cummin(jnp.where(end_mask, rows + 1, tokens), reverse=True)
    paired = valid & ((end - first) % 2 == 0)
    starts = ~paired | ((rows - first) % 2 == 0)
    groups = jnp.cumsum(starts.astype(jnp.int32)) - 1
    if tokens <= 4096:
        # Decode sizes: (tokens + 1) x tokens compares fuse into one cheap op.
        offsets = jnp.searchsorted(
            groups, jnp.arange(tokens + 1), side="left", method="compare_all"
        )
    else:
        # Group g begins at the g-th start row; trailing groups are empty at
        # tokens. Linear in tokens, where compare_all grows quadratically.
        (offsets,) = jnp.nonzero(starts, size=tokens + 1, fill_value=tokens)
    sizes = jnp.diff(offsets)

    candidate_block_ids, physical_block_ids, counts = canonical_candidate_blocks(
        candidates,
        pages,
        offsets,
        requests,
        block=block,
        width=width,
        cache_pages=cache_pages,
        page_size=page_size,
        ascending=ascending,
        _groups=groups,
    )

    member = rows - offsets[groups]
    spans = jnp.stack(
        (
            jnp.where(member == 0, 0, counts[groups, 0]),
            jnp.where(member == 0, counts[groups, 0], counts[groups, 1]),
        ),
        axis=1,
    )

    # SparseCore metadata only initializes live group rows.
    physical_block_ids = jnp.where(sizes[:, None] > 0, physical_block_ids, -1)
    # Align fragment capacity so each group's gathered K fills packed pages.
    physical_block_ids = jnp.pad(
        physical_block_ids,
        ((0, 0), (0, -physical_block_ids.shape[1] % blocks_per_packed_page)),
        constant_values=-1,
    )
    return CandidateMetadata(
        physical_block_ids,
        candidate_block_ids,
        offsets,
        valid,
        spans,
    )


def _bitmap_candidate_blocks(
    candidates: jax.Array,
    table: jax.Array,
    offsets: jax.Array,
    requests: jax.Array,
    *,
    block: int,
    width: int,
    cache_pages: int,
    page_size: int = TOKENS_PER_ROW,
    ascending: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """SparseCore bitmap deduplication and A-only/shared/B-only partitioning.

    Returns ``None`` when alignment or subcore VMEM limits require the chunked
    histogram or host XLA fallback.
    """
    target = get_tpu_info_or_none()
    if target is None or target.sparse_core is None:
        return None
    sc = target.sparse_core
    lanes, units = sc.num_lanes, sc.num_cores * sc.num_subcores
    alignment = target.num_lanes
    unroll = alignment // lanes
    # TODO: retry 2 on libtpu > 0.0.50; it gave wrong windows with correct counts.
    classify_unroll = 4
    tokens, per_query = candidates.shape
    pairs = offsets.shape[0] - 1
    blocks = pl.cdiv(width, block)
    if page_size < block or page_size % block:
        return None
    per_page = page_size // block
    shift = per_page.bit_length() - 1
    if per_query % alignment or per_page & (per_page - 1):
        return None
    shr = lax.shift_right_logical
    table = jnp.pad(
        table, ((0, 0), (0, -table.shape[1] % alignment)), constant_values=-1
    )
    table_columns = table.shape[1]

    def aligned(size):
        return pl.cdiv(size, alignment) * alignment

    offset_words = aligned(offsets.size)
    # Words per scratch buffer; two-slot buffers hold two pairs in flight.
    bitmap_words = aligned(pl.cdiv(blocks, 32))
    words = dict(
        bits_a=bitmap_words,
        bits_b=bitmap_words,
        # Per slot: [pad][A][pad][B]; each pad ends a row's previous-ID compare.
        ids=2 * (2 * lanes + 2 * per_query),
        page_ids=2 * table_columns,
        # Compressed stores address `lanes` words past each live prefix. B's
        # window holds a pair, so rows that break the ascending contract
        # cannot write past it.
        window_a=2 * (per_query + lanes),
        window_b=2 * (2 * per_query + lanes),
        union=2 * (2 * per_query + lanes),
        shared_union=per_query + lanes,
        counts=2 * alignment,
        control=alignment + offset_words + aligned(tokens),
    )
    # Keep half of subcore VMEM free for compiler temporaries and alignment.
    if 4 * sum(words.values()) > sc.vmem_capacity_bytes // 2:
        return None
    if not ascending:
        limit = jnp.iinfo(jnp.int32).max
        candidates = jnp.sort(jnp.where(candidates >= 0, candidates, limit), axis=-1)
        candidates = jnp.where(candidates == limit, -1, candidates)
    id_slot, a_slot, b_slot, union_slot = (
        words[name] // 2 for name in ("ids", "window_a", "window_b", "union")
    )
    a_base, b_base = lanes, 2 * lanes + per_query

    # [live pairs][offsets][requests], each lane-aligned.
    live = jnp.max(jnp.where(offsets[1:] > offsets[:-1], jnp.arange(1, pairs + 1), 0))
    request_base = alignment + offset_words
    control = jnp.concatenate(
        (
            jnp.full((alignment,), live, jnp.int32),
            jnp.pad(offsets, (0, offset_words - offsets.size), constant_values=tokens),
            jnp.pad(requests, (0, -tokens % alignment), constant_values=-1),
        )
    )
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    scratch = {name: pltpu.VMEM((size,), jnp.int32) for name, size in words.items()}

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((tokens, per_query), jnp.int32),
            jax.ShapeDtypeStruct((pairs, 2 * per_query), jnp.int32),
            jax.ShapeDtypeStruct((pairs, alignment), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(scratch, sems=pltpu.SemaphoreType.DMA((2, 6))),
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="paged_mqa_candidate_metadata",
    )
    def kernel(
        src,
        pages,
        control_hbm,
        out_ids,
        out_union,
        out_counts,
        *,
        bits_a,
        bits_b,
        ids,
        page_ids,
        window_a,
        window_b,
        union,
        shared_union,
        counts,
        control,
        sems,
    ):
        pltpu.async_copy(control_hbm, control, sems.at[0, 0]).wait()
        unit = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        lane = jnp.arange(lanes, dtype=jnp.int32)
        zeros, ones = jnp.zeros(lanes, jnp.int32), jnp.ones(lanes, jnp.int32)

        def scalar(position):
            return plsc.load_gather(control, [jnp.full(lanes, position, jnp.int32)])[0]

        def count(mask):
            return plsc.all_reduce_population_count(mask)[0]

        def pair_info(step):
            pair = unit + step * units
            start = scalar(alignment + pair)
            queries = scalar(alignment + pair + 1) - start
            return pair, start, queries, scalar(request_base + start)

        def page_row(request):
            return jnp.clip(request, 0, pages.shape[0] - 1)

        def reads(step, wait=False):
            """Copy a pair's IDs, and its page row unless the slot holds it."""
            slot = step % 2
            _, start, _, request = pair_info(step)
            for query, base in enumerate((a_base, b_base)):
                copy = pltpu.make_async_copy(
                    src.at[jnp.minimum(start + query, tokens - 1)],
                    ids.at[pl.ds(slot * id_slot + base, per_query)],
                    sems.at[slot, 0],
                )
                (copy.wait if wait else copy.start)()

            # The slot still holds the page row of the pair two steps back.
            before = pair_info(jnp.maximum(step - 2, 0))[3]
            copy = pltpu.make_async_copy(
                pages.at[page_row(request)],
                page_ids.at[pl.ds(slot * table_columns, table_columns)],
                sems.at[slot, 1],
            )
            pl.when((step < 2) | (page_row(request) != page_row(before)))(
                copy.wait if wait else copy.start
            )

        def writes(step, wait=False):
            """Copy a pair's windows, physical union and counts out."""
            slot = step % 2
            pair, start, queries, _ = pair_info(step)
            first = (
                pltpu.make_async_copy(
                    window_a.at[pl.ds(slot * a_slot, per_query)],
                    out_ids.at[start],
                    sems.at[slot, 2],
                ),
                pltpu.make_async_copy(
                    union.at[pl.ds(slot * union_slot, 2 * per_query)],
                    out_union.at[pair],
                    sems.at[slot, 3],
                ),
                pltpu.make_async_copy(
                    counts.at[pl.ds(slot * alignment, alignment)],
                    out_counts.at[pair],
                    sems.at[slot, 4],
                ),
            )
            for copy in first:
                (copy.wait if wait else copy.start)()
            second = pltpu.make_async_copy(
                window_b.at[pl.ds(slot * b_slot, per_query)],
                out_ids.at[jnp.minimum(start + 1, tokens - 1)],
                sems.at[slot, 5],
            )
            pl.when(queries > 1)(second.wait if wait else second.start)

        def pad(ref, base, end, size):
            """-1 from end to size: the slot holds an earlier pair's IDs."""
            start = pl.multiple_of(end // lanes * lanes, lanes)

            @plsc.parallel_loop(0, size - start, lanes, unroll=4)
            def fill(i):
                at = pl.ds(base + start + i, lanes)
                ref[at] = jnp.where(start + i + lane >= end, -1, ref[at])

        def emit(targets, offset, mask):
            """Compress the mask's lanes of each (ref, base, value) to base + offset."""
            for ref, base, value in targets:
                plsc.store_compressed(
                    ref.at[pl.ds(base + offset, lanes)], value, mask=mask
                )
            return offset + count(mask)

        def clear_bitmaps():
            @plsc.parallel_loop(0, bitmap_words, lanes, unroll=unroll)
            def clear(i):
                bits_a[pl.ds(i, lanes)] = zeros
                bits_b[pl.ds(i, lanes)] = zeros

        clear_bitmaps()
        for slot in range(2):
            for base in (a_base, b_base):
                at = pl.ds(slot * id_slot + base - lanes, lanes)
                ids[at] = jnp.full(lanes, -2, jnp.int32)

        steps = (jnp.maximum(scalar(0) - unit, 0) + units - 1) // units

        @pl.when(steps > 0)
        def prologue():
            reads(jnp.int32(0))

        @pl.loop(0, steps)
        def body(step):
            slot = step % 2
            _, _, queries, request = pair_info(step)
            reads(step, wait=True)

            @pl.when(step + 1 < steps)
            def prefetch():
                reads(step + 1)

            bases = (slot * id_slot + a_base, slot * id_slot + b_base)
            page_base = slot * table_columns
            valid_request = (request >= 0) & (request < pages.shape[0])
            bounds = (
                jnp.where(valid_request, per_query, 0),
                jnp.where(valid_request & (queries > 1), per_query, 0),
            )

            def first(query, i, key):
                """Rows ascend, so a repeat equals the ID before it."""
                return key != ids[pl.ds(bases[query] + i - 1, lanes)]

            def word(key):
                return jnp.minimum(shr(key, 5), bitmap_words - 1)

            # Each query marks its in-range first occurrences in its own bitmap.
            for query, bits in enumerate((bits_a, bits_b)):

                @plsc.parallel_loop(0, bounds[query], lanes, unroll=unroll)
                def mark(i, query=query, bits=bits):
                    key = ids[pl.ds(bases[query] + i, lanes)]
                    marked = (key >= 0) & (key < blocks) & first(query, i, key)
                    # Distinct IDs set distinct bits, so adding them is an OR.
                    plsc.addupdate_scatter(
                        bits, [word(key)], ones << (key & 31), mask=marked
                    )

            def classify(query, i, other):
                """Block ID, physical ID, validity and whether `other` lists it."""
                key = ids[pl.ds(bases[query] + i, lanes)]
                column = shr(key, shift)
                page = plsc.load_gather(
                    page_ids, [page_base + jnp.clip(column, 0, table_columns - 1)]
                )
                valid = (key >= 0) & (key < blocks) & (page >= 0) & (page < cache_pages)
                if blocks > table_columns * per_page:
                    valid &= column < table_columns
                valid &= first(query, i, key)
                listed = plsc.load_gather(other, [word(key)]) >> (key & 31)
                physical = (page << shift) | (key & (per_page - 1))
                return key, physical, valid, (listed & 1) != 0

            a_window, b_window = slot * a_slot, slot * b_slot
            union_base = slot * union_slot

            # The pair two steps back must have drained this slot's outputs.
            @pl.when(step >= 2)
            def drain():
                writes(step - 2, wait=True)

            # A against B's bits: A-only opens A's window, shared opens B's.
            def classify_a(i, carry):
                a_only, shared = carry
                key, physical, valid, in_b = classify(0, i, bits_b)
                a_targets = ((window_a, a_window, key), (union, union_base, physical))
                b_targets = ((window_b, b_window, key), (shared_union, 0, physical))
                only, both = valid & ~in_b, valid & in_b
                return emit(a_targets, a_only, only), emit(b_targets, shared, both)

            a_only, shared = plsc.parallel_loop(
                0,
                bounds[0],
                lanes,
                unroll=classify_unroll,
                carry=(jnp.int32(0), jnp.int32(0)),
            )(classify_a)

            # Shared closes A's window and follows A-only in the union.
            @plsc.parallel_loop(0, pl.cdiv(shared, lanes) * lanes, lanes, unroll=unroll)
            def append_shared(i):
                live = i + lane < shared
                plsc.store_compressed(
                    window_a.at[pl.ds(a_window + a_only + i, lanes)],
                    window_b[pl.ds(b_window + i, lanes)],
                    mask=live,
                )
                plsc.store_compressed(
                    union.at[pl.ds(union_base + a_only + i, lanes)],
                    shared_union[pl.ds(i, lanes)],
                    mask=live,
                )

            # B against A's bits: B-only follows shared in B's window and the union.
            def classify_b(i, b_only):
                key, physical, valid, in_a = classify(1, i, bits_a)
                targets = (
                    (window_b, b_window + shared, key),
                    (union, union_base + a_only + shared, physical),
                )
                return emit(targets, b_only, valid & ~in_a)

            b_only = plsc.parallel_loop(
                0, bounds[1], lanes, unroll=classify_unroll, carry=jnp.int32(0)
            )(classify_b)

            pad(window_a, a_window, a_only + shared, per_query)
            pad(window_b, b_window, shared + b_only, per_query)
            pad(union, union_base, a_only + shared + b_only, 2 * per_query)
            counts[pl.ds(slot * alignment, lanes)] = jnp.where(
                lane == 0,
                a_only,
                jnp.where(lane == 1, shared, jnp.where(lane == 2, b_only, 0)),
            )
            writes(step)

            # Clear this pair's bits while its outputs drain: whole bitmaps
            # when they are no longer than a row, else only the marked words.
            if bitmap_words <= per_query:
                clear_bitmaps()
            else:
                for query, bits in enumerate((bits_a, bits_b)):

                    @plsc.parallel_loop(0, bounds[query], lanes, unroll=unroll)
                    def unmark(i, query=query, bits=bits):
                        # Words hold only this pair's bits, so zeroing the
                        # words of unmarked IDs is harmless.
                        key = ids[pl.ds(bases[query] + i, lanes)]
                        plsc.store_scatter(bits, [word(key)], zeros)

        for back in (2, 1):

            @pl.when(steps >= back)
            def epilogue(back=back):
                writes(steps - back, wait=True)

    candidate_block_ids, physical_block_ids, owners = kernel(candidates, table, control)
    return candidate_block_ids, physical_block_ids, owners[:, :3]


_HISTOGRAM_CHUNK = 16384  # blocks per presence-histogram pass (64 KiB per query)


def _metadata_scratch_words(
    target,
    queries: int,
    per_query: int,
    blocks: int,
    table_columns: int,
) -> int:
    sc = target.sparse_core
    assert sc is not None
    alignment = target.num_lanes

    def aligned(size):
        return pl.cdiv(size, alignment) * alignment

    return (
        queries * aligned(blocks)
        + aligned(table_columns)
        + 4 * (aligned(queries * per_query) + sc.num_lanes)
        + sc.num_lanes
    )


def _histogram_or_ref_candidate_blocks(
    candidates: jax.Array,
    table: jax.Array,
    offsets: jax.Array,
    *,
    block: int,
    width: int,
    cache_pages: int,
    page_size: int = TOKENS_PER_ROW,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Chunked SparseCore presence-histogram fallback, or host XLA reference."""
    blocks = pl.cdiv(width, block)
    rows, queries, per_query = candidates.shape
    count = queries * per_query
    target = get_tpu_info_or_none()
    info = target.sparse_core if target is not None else None

    def fits(histogram_blocks):
        return (
            info is not None
            and _metadata_scratch_words(
                target, queries, per_query, histogram_blocks, table.shape[1]
            )
            * jnp.dtype(jnp.int32).itemsize
            <= info.vmem_capacity_bytes // 2
        )

    # Wide ranges (512K / 1M tokens) scan the block range in chunks so the
    # per-query presence histograms fit; chunks run in ascending ID order, so
    # the union and its partition are unchanged.
    chunk_blocks = blocks if fits(blocks) else min(blocks, _HISTOGRAM_CHUNK)
    if not fits(chunk_blocks):
        return _canonical_candidate_blocks_ref(
            candidates, table, block, width, cache_pages, page_size
        )

    assert info is not None and target is not None
    lanes, units = info.num_lanes, info.num_cores * info.num_subcores
    alignment = target.num_lanes
    columns = pl.cdiv(count, alignment) * alignment
    histogram_width = pl.cdiv(chunk_blocks, alignment) * alignment
    chunks = pl.cdiv(blocks, histogram_width)
    candidates = jnp.pad(
        candidates.reshape(rows, count),
        ((0, 0), (0, columns - count)),
        constant_values=-1,
    )
    table = jnp.pad(
        table, ((0, 0), (0, -table.shape[1] % alignment)), constant_values=-1
    )
    live = jnp.max(jnp.where(offsets[1:] > offsets[:-1], jnp.arange(1, rows + 1), 0))
    control = jnp.full((lanes,), live, jnp.int32)
    per_page, parts = max(1, page_size // block), max(1, block // page_size)
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((rows, columns), jnp.int32),
            jax.ShapeDtypeStruct((rows, columns), jnp.int32),
            jax.ShapeDtypeStruct((rows, alignment), jnp.int32),
        ),
        scratch_types=(
            pltpu.VMEM((queries * histogram_width,), jnp.int32),
            pltpu.VMEM((columns + lanes,), jnp.int32),
            pltpu.VMEM((table.shape[1],), jnp.int32),
            pltpu.VMEM((columns + lanes,), jnp.int32),
            pltpu.VMEM((columns + lanes,), jnp.int32),
            pltpu.VMEM((columns + lanes,), jnp.int32),
            pltpu.VMEM((control.size,), jnp.int32),
            pltpu.SemaphoreType.DMA((5,)),
        ),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="paged_mqa_candidate_metadata_hist",
    )
    def prepare(
        src,
        pages,
        control_ref,
        candidate_block_ids,
        physical_block_ids,
        owners,
        hist,
        ids,
        page_ids,
        logical_ids,
        physical_block_id_buffer,
        owner_ids,
        active,
        sem,
    ):
        pltpu.async_copy(control_ref, active, sem.at[0]).wait()
        unit = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        @pl.loop(unit, active[pl.ds(0, lanes)][0], step=units)
        def row(row_id):
            read_ids = pltpu.async_copy(src.at[row_id], ids.at[:columns], sem.at[0])
            read_pages = pltpu.async_copy(pages.at[row_id], page_ids, sem.at[1])

            @plsc.parallel_loop(0, columns + lanes, lanes)
            def clear_result(i):
                logical_ids[pl.ds(i, lanes)] = jnp.full(lanes, -1, jnp.int32)
                owner_ids[pl.ds(i, lanes)] = jnp.zeros(lanes, jnp.int32)

            read_ids.wait()
            read_pages.wait()

            def scan_chunk(chunk, union_size):
                first = chunk * histogram_width

                @plsc.parallel_loop(
                    0, queries * histogram_width, lanes, unroll=alignment // lanes
                )
                def clear_hist(i):
                    hist[pl.ds(i, lanes)] = jnp.zeros(lanes, jnp.int32)

                @plsc.parallel_loop(0, columns, lanes, unroll=alignment // lanes)
                def scatter(i):
                    keys = ids[pl.ds(i, lanes)]
                    local = keys - first
                    query = (i + jnp.arange(lanes)) // per_query
                    base = query * histogram_width
                    live_key = (keys >= 0) & (keys < blocks)
                    if chunks > 1:
                        live_key &= (local >= 0) & (local < histogram_width)
                    inc, mask = plsc.scan_count(keys, mask=live_key & (query < queries))
                    plsc.addupdate_scatter(
                        hist,
                        [base + jnp.clip(local, 0, histogram_width - 1)],
                        inc,
                        mask=mask,
                    )

                def compact(i, count_acc):
                    logical = first + i + jnp.arange(lanes)
                    owner = jnp.zeros(lanes, jnp.int32)
                    for query in range(queries):
                        present = hist[pl.ds(query * histogram_width + i, lanes)] != 0
                        owner = owner | (present.astype(jnp.int32) << query)
                    page = plsc.load_gather(
                        page_ids,
                        [jnp.minimum(logical // per_page * parts, table.shape[1] - 1)],
                    )
                    valid = (
                        (owner != 0)
                        & (logical < blocks)
                        & (logical * block < table.shape[1] * page_size)
                        & (page >= 0)
                        & (page < cache_pages)
                    )
                    for part in range(1, parts):
                        column = logical * parts + part
                        following = plsc.load_gather(
                            page_ids, [jnp.minimum(column, table.shape[1] - 1)]
                        )
                        valid &= (logical * block + part * page_size >= width) | (
                            (column < table.shape[1])
                            & (following >= 0)
                            & (following < cache_pages)
                        )
                    plsc.store_compressed(
                        logical_ids.at[pl.ds(count_acc, lanes)], logical, mask=valid
                    )
                    plsc.store_compressed(
                        owner_ids.at[pl.ds(count_acc, lanes)], owner, mask=valid
                    )
                    return count_acc + plsc.all_reduce_population_count(valid)[0]

                loop = cast(
                    Callable[[Callable[[jax.Array, jax.Array], jax.Array]], jax.Array],
                    plsc.parallel_loop(
                        0,
                        histogram_width,
                        lanes,
                        unroll=(
                            1 if histogram_width == alignment else alignment // lanes
                        ),
                        carry=union_size,
                    ),
                )
                return loop(compact)

            if chunks == 1:
                union_size = scan_chunk(0, jnp.int32(0))
            else:
                union_size = lax.fori_loop(0, chunks, scan_chunk, jnp.int32(0))
            ends = []
            position = jnp.int32(0)
            for ownership in (1, 3, 2):

                def partition(i, count_acc, ownership=ownership):
                    logical = logical_ids[pl.ds(i, lanes)]
                    mask = (i + jnp.arange(lanes) < union_size) & (
                        owner_ids[pl.ds(i, lanes)] == ownership
                    )
                    plsc.store_compressed(
                        ids.at[pl.ds(count_acc, lanes)], logical, mask=mask
                    )
                    return count_acc + plsc.all_reduce_population_count(mask)[0]

                position = plsc.parallel_loop(
                    0,
                    pl.cdiv(union_size, lanes) * lanes,
                    lanes,
                    carry=position,
                    unroll=alignment // lanes,
                )(partition)
                ends.append(position)

            @plsc.parallel_loop(0, columns, lanes)
            def pad_row(i):
                live_slot = i + jnp.arange(lanes) < union_size
                logical = ids[pl.ds(i, lanes)]
                page = plsc.load_gather(
                    page_ids,
                    [jnp.clip(logical // per_page * parts, 0, table.shape[1] - 1)],
                )
                ids[pl.ds(i, lanes)] = jnp.where(live_slot, logical, -1)
                physical_block_id_buffer[pl.ds(i, lanes)] = jnp.where(
                    live_slot, page * per_page + logical % per_page, -1
                )

            pltpu.async_copy(
                ids.at[:columns], candidate_block_ids.at[row_id], sem.at[2]
            ).wait()
            owner_ids[pl.ds(0, lanes)] = jnp.where(
                jnp.arange(lanes) == 0,
                ends[0],
                jnp.where(
                    jnp.arange(lanes) == 1,
                    ends[1] - ends[0],
                    jnp.where(jnp.arange(lanes) == 2, ends[2] - ends[1], 0),
                ),
            )
            copy_physical = pltpu.async_copy(
                physical_block_id_buffer.at[:columns],
                physical_block_ids.at[row_id],
                sem.at[3],
            )
            copy_counts = pltpu.async_copy(
                owner_ids.at[:alignment], owners.at[row_id], sem.at[4]
            )
            copy_physical.wait()
            copy_counts.wait()

    candidate_block_ids, physical_block_ids, owners = prepare(
        candidates, table, control
    )
    candidate_block_ids = candidate_block_ids[:, :count]
    physical_block_ids, owners = physical_block_ids[:, :count], owners[:, :3]
    if parts > 1:
        physical_block_ids = resolve_candidate_blocks(
            candidate_block_ids,
            table,
            sparse_block_kv=block,
            cache_pages=cache_pages,
            page_size=page_size,
        )
    return candidate_block_ids, physical_block_ids, owners


def _rotate_rows_left(values: jax.Array, shift: jax.Array) -> jax.Array:
    """Rotate each row of ``values`` left by ``shift[row]`` without a gather."""
    width = values.shape[1]
    columns = jnp.arange(width, dtype=jnp.int32)[None, :]
    shift = shift.astype(jnp.int32)[:, None]
    key = jnp.where(columns >= shift, columns - shift, columns + width - shift)
    return lax.sort((key, values), dimension=1, num_keys=1)[1]


def _query_owner_bits(
    union: jax.Array, candidates: jax.Array, blocks: int
) -> jax.Array:
    """Bit q of ``out[r, i]`` is set iff query q of row r lists ``union[r, i]``."""
    rows, queries, _ = candidates.shape
    if blocks + 2 > 1 << 29:
        raise ValueError(f"{blocks} blocks overflow the packed int32 sort key")
    union_ids = jnp.where(union >= 0, union, blocks)
    owners = jnp.zeros_like(union)
    for first in range(0, queries, 2):
        members = candidates[:, first : first + 2]
        parts = [jnp.clip(members[:, 0], -1, blocks) + 1 << 2]
        parts.append(union_ids + 1 << 2 | 1)
        if members.shape[1] == 2:
            parts.append(jnp.clip(members[:, 1], -1, blocks) + 1 << 2 | 2)
        merged = lax.sort(jnp.concatenate(parts, axis=1), dimension=1)
        ids = merged >> 2
        same = ids[:, 1:] == ids[:, :-1]
        no = jnp.zeros((rows, 1), jnp.bool_)
        in_first = jnp.concatenate((no, same), axis=1)
        in_second = jnp.concatenate((same, no), axis=1)
        bits = in_first.astype(jnp.int32) | in_second.astype(jnp.int32) << 1
        bits = jnp.where(ids <= blocks, bits, 0)
        restore = jnp.where(
            (merged & 3) == 1, merged & ~3 | bits, jnp.iinfo(jnp.int32).max
        )
        restored = lax.sort(restore, dimension=1)[:, : union.shape[1]]
        owners = owners | (restored & 3) << first
    return jnp.where(union >= 0, owners, 0)


def _canonical_candidate_blocks_ref(
    candidates, table, block, width, cache_pages, page_size
):
    """Reference partition into three sorted segments on host XLA."""
    rows, queries, per_query = candidates.shape
    blocks = pl.cdiv(width, block)
    flat = candidates.reshape(rows, queries * per_query)
    physical_block_ids = resolve_candidate_blocks(
        flat,
        table,
        sparse_block_kv=block,
        cache_pages=cache_pages,
        page_size=page_size,
    )
    parts = max(1, block // page_size)
    needed = flat[..., None] * block + jnp.arange(parts) * min(block, page_size) < width
    valid = jnp.all(
        (physical_block_ids.reshape(*flat.shape, parts) >= 0) | ~needed, axis=-1
    )
    valid &= (flat >= 0) & (flat < blocks)
    candidate_block_ids = jnp.sort(jnp.where(valid, flat, blocks), axis=-1)
    unique = jnp.diff(candidate_block_ids, axis=-1, prepend=-1) != 0
    candidate_block_ids = jnp.sort(
        jnp.where(unique, candidate_block_ids, blocks), axis=-1
    )
    candidate_block_ids = jnp.where(
        candidate_block_ids < blocks, candidate_block_ids, -1
    )
    owners = _query_owner_bits(candidate_block_ids, candidates, blocks)
    category = jnp.where(
        owners == 1, 0, jnp.where(owners == 3, 1, jnp.where(owners == 2, 2, 3))
    )
    packed = lax.sort(category << 29 | (candidate_block_ids + 1), dimension=1)
    candidate_block_ids = (packed & ((1 << 29) - 1)) - 1
    physical_block_ids = resolve_candidate_blocks(
        candidate_block_ids,
        table,
        sparse_block_kv=block,
        cache_pages=cache_pages,
        page_size=page_size,
    )
    counts = jnp.stack([(owners == flag).sum(axis=1) for flag in (1, 3, 2)], axis=1)
    return candidate_block_ids, physical_block_ids, counts


def _resolve_blocks_sc(blocks, table, block, cache_pages, page_size):
    """Resolve sub-page or page-sized blocks using SparseCore."""
    info = plsc.get_sparse_core_info()
    lanes, units = info.num_lanes, info.num_cores * info.num_subcores
    rows, count = blocks.shape
    table_width, per_page = table.shape[1], page_size // block
    columns = pl.cdiv(count, 128) * 128
    blocks = jnp.pad(blocks, ((0, 0), (0, columns - count)), constant_values=-1)
    table = jnp.pad(table, ((0, 0), (0, -table_width % 128)), constant_values=-1)
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct(blocks.shape, jnp.int32),
        scratch_types=(
            pltpu.VMEM((columns,), jnp.int32),
            pltpu.VMEM((table.shape[1],), jnp.int32),
            pltpu.VMEM((columns,), jnp.int32),
            pltpu.SemaphoreType.DMA((3,)),
        ),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="paged_mqa_candidate_addresses",
    )
    def resolve(src, pages, out, ids, page_ids, physical_block_ids, sem):
        unit = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        @pl.loop(unit, rows, step=units)
        def row(row_id):
            read_ids = pltpu.async_copy(src.at[row_id], ids, sem.at[0])
            read_pages = pltpu.async_copy(pages.at[row_id], page_ids, sem.at[1])
            read_ids.wait()
            read_pages.wait()

            @plsc.parallel_loop(0, columns, lanes, unroll=8)
            def address(i):
                selected = ids[pl.ds(i, lanes)]
                safe = jnp.clip(selected, 0, table_width * per_page - 1)
                page = plsc.load_gather(page_ids, [safe // per_page])
                valid = (
                    (selected >= 0)
                    & (selected < table_width * per_page)
                    & (page >= 0)
                    & (page < cache_pages)
                )
                physical_block_ids[pl.ds(i, lanes)] = jnp.where(
                    valid, page * per_page + safe % per_page, -1
                )

            pltpu.async_copy(physical_block_ids, out.at[row_id], sem.at[2]).wait()

    return resolve(blocks, table)[:, :count]


@jax.jit(static_argnames=("sparse_block_kv", "cache_pages", "page_size"))
def resolve_candidate_blocks(
    sparse_blocks: jax.Array,
    block_table: jax.Array,
    *,
    sparse_block_kv: int,
    cache_pages: int,
    page_size: int = TOKENS_PER_ROW,
) -> jax.Array:
    """Resolve request-shared [G, C] blocks, preserving order and duplicates."""
    if sparse_block_kv > page_size:
        parts = sparse_block_kv // page_size
        sparse_blocks = jnp.where(
            sparse_blocks[..., None] >= 0,
            sparse_blocks[..., None] * parts + jnp.arange(parts),
            -1,
        ).reshape(sparse_blocks.shape[0], -1)
        sparse_block_kv = page_size
    per_page = page_size // sparse_block_kv
    limit = block_table.shape[1] * per_page
    safe = jnp.clip(sparse_blocks, 0, limit - 1)
    scratch_words = (
        2 * pl.cdiv(sparse_blocks.shape[1], 128) + pl.cdiv(block_table.shape[1], 128)
    ) * 128
    target = get_tpu_info_or_none()
    sc = target.sparse_core if target is not None else None
    if sc is not None and scratch_words * 4 <= sc.vmem_capacity_bytes // 2:
        return _resolve_blocks_sc(
            sparse_blocks, block_table, sparse_block_kv, cache_pages, page_size
        )
    pages = jnp.take_along_axis(block_table, safe // per_page, axis=1)
    valid = (
        (sparse_blocks >= 0)
        & (sparse_blocks < limit)
        & (pages >= 0)
        & (pages < cache_pages)
    )
    return jnp.where(valid, pages * per_page + safe % per_page, -1)


def canonical_candidate_blocks(
    candidates: jax.Array,
    table: jax.Array,
    offsets: jax.Array,
    requests: jax.Array,
    *,
    block: int,
    width: int,
    cache_pages: int,
    page_size: int = TOKENS_PER_ROW,
    ascending: bool = True,
    _groups: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Deduplicate and partition each query pair into A-only/shared/B-only blocks.

    Uses the SparseCore bitmap kernel when alignment and VMEM permit, falling
    back to the chunked presence-histogram SparseCore kernel or host XLA
    reference otherwise.
    """
    bitmap = _bitmap_candidate_blocks(
        candidates,
        table,
        offsets,
        requests,
        block=block,
        width=width,
        cache_pages=cache_pages,
        page_size=page_size,
        ascending=ascending,
    )
    if bitmap is not None:
        return bitmap

    tokens, count = candidates.shape
    rows = jnp.arange(tokens, dtype=jnp.int32)
    owners = jnp.clip(requests, 0, table.shape[0] - 1)
    valid = (requests >= 0) & (requests < table.shape[0])
    sizes = jnp.diff(offsets)
    representatives = jnp.minimum(offsets[:-1], tokens - 1)
    first_candidates = candidates[representatives]
    following = candidates[jnp.minimum(representatives + 1, tokens - 1)]
    second_candidates = jnp.where(sizes[:, None] == 2, following, -1)
    live_group = (sizes > 0)[:, None] & valid[representatives, None]
    group_candidates = jnp.stack(
        (
            jnp.where(live_group, first_candidates, -1),
            jnp.where(live_group, second_candidates, -1),
        ),
        axis=1,
    )
    union_ids, physical_block_ids, counts = _histogram_or_ref_candidate_blocks(
        group_candidates,
        table[owners[representatives]],
        offsets,
        block=block,
        width=width,
        cache_pages=cache_pages,
        page_size=page_size,
    )
    groups = (
        jnp.searchsorted(offsets[1:], rows, side="right").astype(jnp.int32)
        if _groups is None
        else _groups
    )
    member = rows - offsets[groups]
    start = jnp.where(member == 0, 0, counts[groups, 0])
    size = jnp.where(member == 0, counts[groups, 0], counts[groups, 2])
    size = size + counts[groups, 1]
    candidate_block_ids = jnp.where(
        jnp.arange(count) < size[:, None],
        _rotate_rows_left(union_ids[groups], start)[:, :count],
        -1,
    )
    return candidate_block_ids, physical_block_ids, counts


def gather_candidate_keys(
    cache: jax.Array,
    physical_block_ids: jax.Array,
    offsets: jax.Array,
    *,
    block: int,
    page_stride: int | None = None,
) -> jax.Array:
    """Gather compact pages, skipping empty tiles inside SparseCore.

    Args:
        cache: Packed FP8 cache, ``uint8 [pages, 33, 4, page_size]`` or
            word-row-padded ``int32 [..., 128]``.
        physical_block_ids: [groups, blocks] cache block IDs; -1 is padding.
        offsets: Query boundaries identifying live group rows.
        block: Tokens per physical block; one of SPARSE_CANDIDATE_BLOCK_SIZES.
        page_stride: Word rows between consecutive physical index pages for
            padded ``int32`` caches (defaults to tightly packed page rows).

    Returns:
        Packed int32 K of shape [packed_rows, TOKENS_PER_ROW], with equal-sized
        contiguous regions per group; skipped tiles remain uninitialized.
    """
    cache_pages, fields, page_size, _, rows_per_page = cache_layout(
        cache.shape, cache.dtype, page_stride=page_stride
    )
    source_per_page = _blocks_per_page(page_size, block)
    info = plsc.get_sparse_core_info()
    lanes, units = info.num_lanes, info.num_cores * info.num_subcores
    group, buffers = PAGED_MQA_GATHER_CONFIG[block]
    count = physical_block_ids.size
    per_page = TOKENS_PER_ROW // block
    span = group * fields
    per_unit = pl.cdiv(count, units * group) * group
    steps = per_unit // group
    scratch_words = buffers * (span * (block + 1) + lanes) + lanes
    metadata_rows = min(
        pl.cdiv(per_unit, group * lanes) * group * lanes,
        (info.vmem_capacity_bytes // 4 - scratch_words - 4096)
        // (group * lanes)
        * group
        * lanes,
    )
    meta_steps = metadata_rows // group
    ids = jnp.pad(
        physical_block_ids.reshape(-1),
        (0, units * per_unit - count),
        constant_values=-1,
    ).reshape(-1, group)
    live_rows = jnp.max(
        jnp.where(
            offsets[1:] > offsets[:-1], jnp.arange(physical_block_ids.shape[0]) + 1, 0
        )
    )
    control = jnp.full(
        (lanes,),
        pl.cdiv(live_rows * physical_block_ids.shape[1], units * group),
        jnp.int32,
    )
    # Rotate ownership across rows to spread their partially populated tails.
    rotate = physical_block_ids.shape[1] % (units * group) == 0
    steps_per_group = max(1, physical_block_ids.shape[1] // (units * group))
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct(
            (units * per_unit // per_page * fields, TOKENS_PER_ROW), jnp.int32
        ),
        scratch_types=(
            pltpu.VMEM((meta_steps, group), jnp.int32),
            pltpu.VMEM((meta_steps,), jnp.int32),
            pltpu.VMEM((lanes,), jnp.int32),
            pltpu.VMEM((buffers, lanes), jnp.int32),
            # Whole 128-word rows; only the DMAs view them as `block`-word fragments.
            pltpu.VMEM((buffers, span // per_page, TOKENS_PER_ROW), jnp.int32),
            pltpu.VMEM((buffers * span,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((buffers,)),
            pltpu.SemaphoreType.DMA((buffers,)),
        ),
        # The uint8 cache bitcasts to int32 only with TC tiling, which also tiles
        # the metadata rows by 128 lanes: `group` must be a multiple of 128.
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, needs_layout_passes=False
        ),
        mesh=mesh,
        name="paged_mqa_candidate_gather_direct",
    )
    def kernel(
        pool,
        physical_block_ids_ref,
        control_ref,
        out,
        selected,
        metadata_ids,
        ctrl,
        flags,
        words,
        read_ids,
        meta_sem,
        read_sem,
        write_sem,
    ):
        unit = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        pltpu.async_copy(control_ref, ctrl, meta_sem).wait()
        active = ctrl[...][0]

        def destination(step):
            return step * units + (
                (unit + step // steps_per_group) % units if rotate else unit
            )

        # Direct indexed metadata DMA avoids an external transpose and flags.
        def load_metadata(start):
            for i in range(0, meta_steps, lanes):
                row = start + i + jnp.arange(lanes, dtype=jnp.int32)
                metadata_ids[pl.ds(i, lanes)] = jnp.where(
                    row < steps, destination(row), -1
                )
            pltpu.async_copy(
                physical_block_ids_ref.at[plsc.Indices(metadata_ids, ignored_value=-1)],
                selected,
                meta_sem,
            ).wait()

        load_metadata(jnp.int32(0))

        def live(step):
            return flags[step % buffers, :][0] != 0

        def read(step, slot, wait=False):
            if not wait:
                index = step if metadata_rows >= per_unit else step % meta_steps
                if metadata_rows < per_unit:

                    @pl.when((step > 0) & (index == 0))
                    def next_metadata():
                        load_metadata(step)

                any_valid = jnp.zeros((lanes,), jnp.bool_)

                def addresses(chosen):
                    safe = jnp.maximum(chosen, 0)
                    row = safe // source_per_page * rows_per_page
                    valid = (chosen >= 0) & (chosen < cache_pages * source_per_page)
                    return row * per_page + safe % source_per_page, valid

                if per_page == lanes:
                    for i in range(0, group, lanes):
                        # JAX 0.10.2 Mosaic cannot flatten a 2D VMEM ref; index rows.
                        chosen = selected[index, pl.ds(i, lanes)]
                        any_valid = any_valid | (chosen >= 0)
                        base, valid = addresses(chosen)
                        for field in range(fields):
                            at = slot * span + i * fields + field * lanes
                            read_ids[pl.ds(at, lanes)] = jnp.where(
                                valid, base + field * source_per_page, -1
                            )
                else:
                    for i in range(0, group, lanes):
                        any_valid |= selected[index, pl.ds(i, lanes)] >= 0

                    @plsc.parallel_loop(0, span, lanes, unroll=8)
                    def fragment_addresses(i):
                        segment = i + jnp.arange(lanes)
                        field = segment // per_page % fields
                        column = (
                            segment // (fields * per_page) * per_page
                            + segment % per_page
                        )
                        # column < group: every lane stays in metadata row `index`.
                        chosen = plsc.load_gather(
                            selected, [jnp.full((lanes,), index, jnp.int32), column]
                        )
                        source, valid = addresses(chosen)
                        read_ids[pl.ds(slot * span + i, lanes)] = jnp.where(
                            valid, source + field * source_per_page, -1
                        )

                flags[slot, :] = (
                    plsc.all_reduce_population_count(any_valid) != 0
                ).astype(jnp.int32)

            @pl.when(live(step))
            def transfer():
                ids = read_ids.at[pl.ds(slot * span, span)]
                raw = pool if pool.dtype == jnp.int32 else pool.bitcast(jnp.int32)
                copy = pltpu.make_async_copy(
                    raw.reshape(-1, block).at[plsc.Indices(ids, ignored_value=-1)],
                    words.at[slot].reshape(span, block),
                    read_sem.at[slot],
                )
                (copy.wait if wait else copy.start)()

        def write(step, wait=False):
            slot = step % buffers

            @pl.when(live(step))
            def transfer():
                out_rows = span // per_page
                target = out.at[pl.ds(destination(step) * out_rows, out_rows)]
                copy = pltpu.make_async_copy(words.at[slot], target, write_sem.at[slot])
                (copy.wait if wait else copy.start)()

        for step in range(min(buffers - 1, steps)):
            pl.when(step < active)(
                lambda step=step: read(jnp.int32(step), jnp.int32(step))
            )

        @pl.loop(0, active)
        def body(step):
            if buffers == 1:
                read(step, 0)
            read(step, step % buffers, wait=True)
            write(step)
            if buffers == 1:
                write(step, wait=True)

            @pl.when((buffers > 1) & (step + buffers - 1 < active))
            def prefetch():
                future = step + buffers - 1
                pl.when(future >= buffers)(lambda: write(future - buffers, wait=True))
                read(future, future % buffers)

        for last in range(buffers if buffers > 1 else 0):
            pl.when(last < active)(
                lambda last=last: write(active - last - 1, wait=True)
            )

    return kernel(cache, ids, control)[: count // per_page * fields]
