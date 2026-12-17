# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/sparse_logits.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 pair-union scoring with contiguous per-query output windows."""

from dataclasses import replace
from functools import partial, reduce
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import fused_topk
from .cache import PAGE_RECORDS, PAGE_ROWS
from .common import (
    QueryTile,
    _dma_rows,
    _head_order,
    _next_query_tile,
    _reduce_heads,
    _reduce_on_mxu,
    _weighted_selector,
)
from .tuned import (
    PACKED_FP8_PREPARED_MQA_CONFIG,
    PACKED_FP8_PREPARED_PAIRS,
    PACKED_FP8_PREPARED_PREFIX_TOKENS,
)

# Decode batches up to this size keep every query resident in VMEM, so no
# per-row q DMAs queue between the large K transfers.
_RESIDENT_QUERY_BYTES = 4 << 20


def candidate_windows(
    candidate_block_ids: jax.Array,
    block_spans: jax.Array,
    lengths: jax.Array,
    block: int,
) -> jax.Array:
    """Two causal prefixes in union coordinates: start, split, end1, end2."""
    start, split = block_spans[:, 0], block_spans[:, 1]
    visible = jnp.where(
        candidate_block_ids >= 0,
        jnp.clip(lengths[:, None] - candidate_block_ids * block, 0, block),
        0,
    )
    first = jnp.arange(candidate_block_ids.shape[1])[None, :] < split[:, None]
    return jnp.stack(
        (
            start * block,
            (start + split) * block,
            start * block + jnp.sum(jnp.where(first, visible, 0), axis=1),
            (start + split) * block + jnp.sum(jnp.where(first, 0, visible), axis=1),
        ),
        axis=1,
    )


def _kernel(
    offsets,
    windows,
    query_start,
    inputs,
    *refs,
    config,
    info,
    resident,
    topk=None,
    block=None,
    score_width=None,
    tie_order=None,
    paired_store=False,
    interleave_topk=False,
):
    """``topk``: publish top-k logical IDs (fused_topk) of ``score_width``
    columns instead of scores, ties at the k-th taken in ``tie_order``; a
    second output, when present, receives the scores too (debug)."""
    *outputs, scratch = refs
    out, debug_out = outputs[0], outputs[1] if len(outputs) > 1 else None
    tables = None
    bisect_out = None
    if topk is None:
        q, weights, pool = inputs
        queries, keys, scores, counts, read_sem, write_sem, q_sem = scratch
    else:
        q, weights, pool, tables = inputs
        queries, keys, scores, counts, read_sem, write_sem, q_sem, ids, rank_keys = (
            scratch[:9]
        )
        extra_idx = 9
        debug_sem = None
        if debug_out is not None:
            debug_sem = scratch[extra_idx]
            extra_idx += 1
        if interleave_topk in ("v566_overlap_1bit", "v566_overlap_radix2"):
            bisect_out = scratch[extra_idx]
    keys = pltpu.annotate(keys, no_store=True)
    weights = pltpu.annotate(weights, no_store=True)
    tokens, heads, dim = weights.shape[0], weights.shape[1], q.shape[-1]
    q_tile, mxu, sublanes = config.query_tile, info.mxu_column_size, info.num_sublanes
    pairs = PACKED_FP8_PREPARED_PAIRS
    begin = query_start[()]
    width = out.shape[1] if topk is None else score_width
    group_rows = pool.shape[0] // (offsets.shape[0] - 1)
    next_query = partial(
        _next_query_tile, offsets=offsets, tile_size=q_tile, end=begin + out.shape[0]
    )
    lanes = jnp.arange(PAGE_RECORDS)
    owners = _head_order(
        jnp.repeat(jnp.arange(q_tile), heads)[:, None], q_tile, sublanes
    )[:, 0]
    selector = (jnp.arange(q_tile)[:, None] == owners[None, :]).astype(jnp.bfloat16)
    # Keys load two iterations ahead when the buffers hold three groups.
    key_ahead = 2 if 3 * pairs <= config.key_buffers else 1

    def rows(query):
        return [
            jnp.minimum(offsets[query.page_row] + i, tokens - 1) for i in range(q_tile)
        ]

    def limit(query):
        return reduce(
            jnp.maximum,
            [
                jnp.where(
                    (query.count > 0)
                    & (i < offsets[query.page_row + 1] - offsets[query.page_row]),
                    jnp.maximum(windows[r * 4 + 2], windows[r * 4 + 3]),
                    0,
                )
                for i, r in enumerate(rows(query))
            ],
        )

    def slot_of(step, pair):
        # Query/score slots alternate by iteration: the previous iteration's
        # scores stay live until their deferred finish.
        return (step & 1) * pairs + pair

    def key_buffer(step, pair):
        return (step * pairs + pair) % config.key_buffers

    def load_query(query, slot, wait=False):
        if resident:
            return
        destination = queries.at[pl.ds(slot * q_tile, q_tile)]
        if not wait:
            destination[...] = jnp.zeros(destination.shape, destination.dtype)
        _dma_rows(
            q,
            destination,
            q_sem.at[slot],
            jnp.where(
                query.count > 0,
                offsets[query.page_row + 1] - offsets[query.page_row],
                0,
            ),
            wait,
            src_start=offsets[query.page_row],
        )

    def load_keys(query, buffer, wait=False):
        count = pl.cdiv(limit(query), PAGE_RECORDS) * PAGE_ROWS

        @pl.when(count > 0)
        def transfer():
            copy = pltpu.make_async_copy(
                pool.at[pl.ds(query.page_row * group_rows, count)],
                keys.at[buffer, pl.ds(0, count)],
                read_sem.at[buffer],
            )
            (copy.wait if wait else copy.start)()

    def output(slot):
        return scores.at[slot, :, pl.ds(0, width)]

    def release(slot):
        src = output(slot) if topk is None else ids.at[slot]
        _dma_rows(src, src, write_sem.at[slot], counts[slot], wait=True)
        if topk is not None and debug_out is not None:
            src = output(slot)
            _dma_rows(src, src, debug_sem.at[slot], counts[slot], wait=True)

    def visible(row, offset):
        # Window mask in output columns; column zero is union token offset.
        start, split, end1, end2 = (windows[row * 4 + i] - offset for i in range(4))
        shape = (width // PAGE_RECORDS, PAGE_RECORDS)
        positions = lax.broadcasted_iota(jnp.int32, shape, 0) * PAGE_RECORDS
        positions += lax.broadcasted_iota(jnp.int32, shape, 1)
        return ((positions >= start) & (positions < end1)) | (
            (positions >= split) & (positions < end2)
        )

    def masked(query, slot):
        # Rotate the second row to its window start and mask both rows.
        query_rows = rows(query)
        start = windows[query_rows[1] * 4]
        aligned_start = start // PAGE_RECORDS * PAGE_RECORDS
        window = scores[
            slot,
            1:2,
            pl.ds(pl.multiple_of(aligned_start, PAGE_RECORDS), width + PAGE_RECORDS),
        ]
        shift = PAGE_RECORDS - start % PAGE_RECORDS
        rotated = pltpu.roll(window.reshape(-1, PAGE_RECORDS), shift, axis=1)
        rotated = jnp.where(lanes[None, :] < shift, rotated[:-1], rotated[1:])
        # Dense [pages, 128] masks cost far less than per-fragment [2, 128] ones.
        second = jnp.where(visible(query_rows[1], start), rotated, -jnp.inf)
        first = scores[slot, 0:1, pl.ds(0, width)].reshape(-1, PAGE_RECORDS)
        first = jnp.where(visible(query_rows[0], 0), first, -jnp.inf)
        return first, second

    def store_scores(query, slot, rows_, sem, target):
        # Every output column is overwritten, so the buffer needs no -inf fill.
        for i, values in enumerate(rows_):
            scores[slot, i : i + 1, pl.ds(0, width)] = values.reshape(1, -1)
        _dma_rows(
            output(slot),
            target,
            sem.at[slot],
            query.count,
            src_start=query.start - offsets[query.page_row],
            dst_start=query.start - begin,
        )

    def finish(query, slot):
        if paired_store:
            # SPARSE_LOGITS_PAIRED_STORE: both rows masked, then stored in order.
            first, second = masked(query, slot)
            store_scores(query, slot, (first, second), write_sem, out)
            counts[slot] = query.count
            return
        # Rotate the second row to its window start, mask both rows and publish.
        # Every output column is overwritten, so the buffer needs no -inf fill.
        query_rows = rows(query)
        start = windows[query_rows[1] * 4]
        aligned_start = start // PAGE_RECORDS * PAGE_RECORDS
        window = scores[
            slot,
            1:2,
            pl.ds(pl.multiple_of(aligned_start, PAGE_RECORDS), width + PAGE_RECORDS),
        ]
        shift = PAGE_RECORDS - start % PAGE_RECORDS
        rotated = pltpu.roll(window.reshape(-1, PAGE_RECORDS), shift, axis=1)
        rotated = jnp.where(lanes[None, :] < shift, rotated[:-1], rotated[1:])
        # Dense [pages, 128] masks cost far less than per-fragment [2, 128] ones.
        scores[slot, 1:2, pl.ds(0, width)] = jnp.where(
            visible(query_rows[1], start), rotated, -jnp.inf
        ).reshape(1, -1)
        first = scores[slot, 0:1, pl.ds(0, width)].reshape(-1, PAGE_RECORDS)
        scores[slot, 0:1, pl.ds(0, width)] = jnp.where(
            visible(query_rows[0], 0), first, -jnp.inf
        ).reshape(1, -1)
        _dma_rows(
            output(slot),
            out,
            write_sem.at[slot],
            query.count,
            src_start=query.start - offsets[query.page_row],
            dst_start=query.start - begin,
        )
        counts[slot] = query.count

    def _group_meta(group):
        splits, row_tables = [], []
        for query in group:
            for row in rows(query):
                splits.append(windows[row * 4 + 1] - windows[row * 4])
                row_tables.append(tables[row])
        return splits, row_tables

    def _prepare_topk_keys(group, step):
        for p, query in enumerate(group):
            slot = slot_of(step, p)
            masked_rows = masked(query, slot)
            if debug_out is not None:
                store_scores(query, slot, masked_rows, debug_sem, debug_out)
            for i, values in enumerate(masked_rows):
                rank_keys[p * q_tile + i] = fused_topk.order_keys(values)

    def _emit_topk_ids(group, step, selected):
        for p, query in enumerate(group):
            slot = slot_of(step, p)
            for i in range(q_tile):
                for c, chunk in enumerate(selected[p * q_tile + i]):
                    at = pl.ds(c * PAGE_RECORDS, PAGE_RECORDS)
                    ids[slot, i : i + 1, at] = chunk
            _dma_rows(
                ids.at[slot],
                out,
                write_sem.at[slot],
                query.count,
                src_start=query.start - offsets[query.page_row],
                dst_start=query.start - begin,
            )

    def _finish_topk_accelerated(group, step, *, active_pairs=None):
        sub_group = group if active_pairs is None else group[:active_pairs]
        n_rows = len(sub_group) * q_tile
        use_radix2 = interleave_topk in (
            "serial_radix2",
            "radix2_epilogue",
            "radix2_fused_dot",
            "radix2_all_mxu",
            "v566_radix2",
            "v566_overlap_radix2",
        )
        use_direct_pick = interleave_topk in (
            "radix2_epilogue",
            "radix2_fused_dot",
            "radix2_all_mxu",
        )
        use_fused_dot = interleave_topk in ("radix2_fused_dot", "radix2_all_mxu")
        use_mxu_lane = interleave_topk == "radix2_all_mxu"

        @pl.when(reduce(jnp.logical_or, [query.count > 0 for query in sub_group]))
        def _sel():
            _prepare_topk_keys(sub_group, step)
            splits, row_tables = _group_meta(sub_group)
            selected = fused_topk.select_rows_accelerated(
                rank_keys,
                splits,
                row_tables,
                k=topk,
                block=block,
                visit_order=tie_order,
                radix2=use_radix2,
                batched_bitonic=True,
                active_rows=n_rows,
                direct_pick=use_direct_pick,
                fused_dot=use_fused_dot,
                mxu_lane=use_mxu_lane,
            )
            _emit_topk_ids(sub_group, step, selected)

        for p, query in enumerate(group):
            counts[slot_of(step, p)] = query.count

    def finish_topk(group, step):
        # Top-k of the group's pairs at once: their bisections interleave.
        @pl.when(reduce(jnp.logical_or, [query.count > 0 for query in group]))
        def select():
            splits, row_tables = [], []
            for p, query in enumerate(group):
                slot = slot_of(step, p)
                masked_rows = masked(query, slot)
                if debug_out is not None:
                    store_scores(query, slot, masked_rows, debug_sem, debug_out)
                for i, (row, values) in enumerate(zip(rows(query), masked_rows)):
                    rank_keys[p * q_tile + i] = fused_topk.order_keys(values)
                    # Output column where the row's second candidate run starts.
                    splits.append(windows[row * 4 + 1] - windows[row * 4])
                    row_tables.append(tables[row])
            selected = fused_topk.select_rows(
                rank_keys,
                splits,
                row_tables,
                k=topk,
                block=block,
                visit_order=tie_order,
            )
            for p, query in enumerate(group):
                slot = slot_of(step, p)
                for i in range(q_tile):
                    for c, chunk in enumerate(selected[p * q_tile + i]):
                        at = pl.ds(c * PAGE_RECORDS, PAGE_RECORDS)
                        ids[slot, i : i + 1, at] = chunk
                _dma_rows(
                    ids.at[slot],
                    out,
                    write_sem.at[slot],
                    query.count,
                    src_start=query.start - offsets[query.page_row],
                    dst_start=query.start - begin,
                )

        for p, query in enumerate(group):
            counts[slot_of(step, p)] = query.count

    def finish_group(group, step):
        if topk is not None:
            if interleave_topk:
                if pairs == 2:
                    # On the final group of odd-pair batches (e.g. 6r = 3 pairs),
                    # pair 1 is empty: run the 2-row path to halve epilogue work.
                    lax.cond(
                        group[1].count > 0,
                        lambda: _finish_topk_accelerated(group, step, active_pairs=2),
                        lambda: _finish_topk_accelerated(group, step, active_pairs=1),
                    )
                else:
                    _finish_topk_accelerated(group, step)
                return
            finish_topk(group, step)
            return
        for p, query in enumerate(group):
            finish(query, slot_of(step, p))

    def key_parts(buffer, fragment):
        return [
            pltpu.bitcast(
                keys[
                    buffer,
                    pl.ds(
                        (fragment * mxu + offset) // PAGE_RECORDS * PAGE_ROWS,
                        PAGE_ROWS - 1,
                    ),
                ],
                q.dtype,
            )
            for offset in range(0, mxu, PAGE_RECORDS)
        ]

    def body(state):
        tiles, step, previous = state
        group = tiles[:pairs]
        for p, query in enumerate(group):
            load_query(query, slot_of(step, p), wait=True)
            load_keys(query, key_buffer(step, p), wait=True)
            release(slot_of(step, p))
        for p, query in enumerate(tiles[pairs : 2 * pairs]):
            load_query(query, slot_of(step + 1, p))
        for p, query in enumerate(tiles[key_ahead * pairs :]):
            load_keys(query, key_buffer(step + key_ahead, p))

        def finish_previous():
            if topk is None and not paired_store:
                for p, query in enumerate(previous):
                    finish(query, slot_of(step - 1, p))
                return
            finish_group(previous, step - 1)

        interleave_in_emit = interleave_topk in (
            "v566_fast",
            "v566_radix2",
            "v566_overlap_1bit",
            "v566_overlap_radix2",
        )
        prev_any = (
            reduce(jnp.logical_or, [query.count > 0 for query in previous])
            if (topk is not None and interleave_in_emit)
            else None
        )
        overlap_bisect = interleave_topk in ("v566_overlap_1bit", "v566_overlap_radix2")
        use_radix2 = interleave_topk in (
            "serial_radix2",
            "v566_radix2",
            "v566_overlap_radix2",
        )

        def prepare_previous_topk():
            @pl.when(prev_any)
            def _prep():
                _prepare_topk_keys(previous, step - 1)
                if overlap_bisect:
                    n_rows = pairs * q_tile
                    keys_list = [rank_keys[r] for r in range(n_rows)]
                    thresholds = (
                        fused_topk.bisect_thresholds_radix2(keys_list, topk)
                        if use_radix2
                        else fused_topk.bisect_thresholds_1bit(keys_list, topk)
                    )
                    for r in range(n_rows):
                        bisect_out[r] = thresholds[r][0, 0]

        def finish_previous_interleaved_select():
            @pl.when(prev_any)
            def _sel():
                n_rows = pairs * q_tile
                splits, row_tables = _group_meta(previous)
                if overlap_bisect:
                    keys_list = [rank_keys[r] for r in range(n_rows)]
                    thresholds = tuple(
                        jnp.broadcast_to(bisect_out[r], (1, 1)) for r in range(n_rows)
                    )
                    selected = fused_topk.select_rows_from_thresholds(
                        keys_list,
                        thresholds,
                        splits,
                        row_tables,
                        k=topk,
                        block=block,
                        visit_order=tie_order,
                        batched_bitonic=True,
                    )
                else:
                    selected = fused_topk.select_rows_accelerated(
                        rank_keys,
                        splits,
                        row_tables,
                        k=topk,
                        block=block,
                        visit_order=tie_order,
                        radix2=use_radix2,
                        batched_bitonic=True,
                        active_rows=n_rows,
                    )
                _emit_topk_ids(previous, step - 1, selected)

            for p, query in enumerate(previous):
                counts[slot_of(step - 1, p)] = query.count

        def context(p, query):
            slot, buffer = slot_of(step, p), key_buffer(step, p)
            query_rows = rows(query)
            weight = jnp.concatenate([weights[r][:, None] for r in query_rows])
            head_weights = _head_order(weight, q_tile, sublanes)
            mxu_selector = _weighted_selector(
                selector, weights, query_rows, sublanes=sublanes
            )
            # A short group's resident second row is the next group's query;
            # its scores are never published and K limits ignore it.
            source = (
                jnp.concatenate([q[r][None] for r in query_rows])
                if resident
                else queries[pl.ds(slot * q_tile, q_tile)]
            )
            lhs = _head_order(source.reshape(q_tile * heads, dim), q_tile, sublanes)

            def qk(fragment):
                parts = key_parts(buffer, fragment)
                if fragment < 2:
                    # One matmul per K page: the first issues after one page loads.
                    logits = jnp.concatenate(
                        [
                            lax.dot(lhs, part, preferred_element_type=jnp.float32)
                            for part in parts
                        ],
                        axis=1,
                    )
                else:
                    logits = lax.dot(
                        lhs,
                        jnp.concatenate(parts, axis=1),
                        preferred_element_type=jnp.float32,
                    )
                return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

            def store(products, fragment, stage, count):
                values = _reduce_heads(
                    products,
                    head_weights,
                    mxu_selector,
                    sublanes=sublanes,
                    # Stagger the MXU reductions of the group's pairs.
                    use_mxu=_reduce_on_mxu(
                        fragment * pairs + p, stage, count, every=5, drain=2
                    ),
                )
                for offset in range(0, mxu, PAGE_RECORDS):
                    page = (fragment * mxu + offset) // PAGE_RECORDS
                    scale = lax.bitcast_convert_type(
                        keys[buffer, pl.ds((page + 1) * PAGE_ROWS - 1, 1)], jnp.float32
                    )
                    # Unmasked; windows are applied once per output row.
                    scores[slot, :, pl.ds(page * PAGE_RECORDS, PAGE_RECORDS)] = (
                        values[:, offset : offset + PAGE_RECORDS] * scale
                    )

            return qk, store

        contexts = [context(p, query) for p, query in enumerate(group)]

        def emit(count):
            # The group's fragments share one issue window, so MXU fill and
            # drain latency are paid once per group instead of once per pair.
            depth, pending = config.issue_depth, {}
            for stage in range(count + depth):
                if stage < count:
                    for p, (qk, _) in enumerate(contexts):
                        pending[p, stage] = qk(stage)
                if stage == min(count, depth) - 1:
                    if topk is None:
                        # The previous group's masks fill this group's MXU fill.
                        finish_previous()
                    elif interleave_in_emit:
                        # V-566: hide previous group's masking + order_keys (and
                        # optionally bisection) inside this group's MXU fill.
                        prepare_previous_topk()
                if stage >= depth:
                    for p, (_, store) in enumerate(contexts):
                        fragment = stage - depth
                        store(pending.pop((p, fragment)), fragment, stage, count)

        prefix = min(config.key_tile, PACKED_FP8_PREPARED_PREFIX_TOKENS) // mxu
        total = config.key_tile // mxu
        branches = tuple(
            partial(emit, min(end, total))
            for end in range(prefix, total + prefix, prefix)
        )
        # Shorter pairs score stale K past their limit; their masks drop it.
        span = reduce(jnp.maximum, [limit(query) for query in group])
        live = span > 0
        if topk is not None and not interleave_in_emit:
            # One copy of the top-k epilogue rather than one per branch; the
            # following groups' K loads are already in flight.
            finish_previous()
        pl.when(live)(lambda: lax.switch(pl.cdiv(span, prefix * mxu) - 1, branches))
        if topk is None:
            pl.when(~live)(finish_previous)
        elif interleave_in_emit:
            pl.when(~live)(prepare_previous_topk)
            finish_previous_interleaved_select()
        following = list(tiles[pairs:])
        for _ in range(pairs):
            following.append(next_query(following[-1]))
        return tuple(following), step + 1, tuple(group)

    zero = jnp.int32(0)
    tiles = [next_query(QueryTile(begin, zero, zero))]
    while len(tiles) < (key_ahead + 1) * pairs:
        tiles.append(next_query(tiles[-1]))
    for slot in range(2 * pairs):
        counts[slot] = zero
    for p in range(pairs):
        load_query(tiles[p], slot_of(zero, p))
    for g in range(key_ahead):
        for p in range(pairs):
            load_keys(tiles[g * pairs + p], key_buffer(jnp.int32(g), p))
    placeholder = tuple(tiles[0]._replace(count=zero) for _ in range(pairs))
    _, steps, last = lax.while_loop(
        lambda state: state[0][0].start < begin + out.shape[0],
        body,
        (tuple(tiles), zero, placeholder),
    )
    # The first iteration finished empty placeholders; finish the last group.
    if topk is None and not paired_store:
        for p, query in enumerate(last):
            finish(query, slot_of(steps - 1, p))
    else:
        finish_group(last, steps - 1)
    for slot in range(2 * pairs):
        release(slot)


@jax.jit(static_argnames=("output_width", "query_count"))
def fp8_gathered_mqa_logits(
    q: jax.Array,
    keys: jax.Array,
    weights: jax.Array,
    windows: jax.Array,
    *,
    query_start_loc: jax.Array,
    output_width: int,
    query_start: jax.Array | int = 0,
    query_count: int | None = None,
) -> jax.Array:
    """Score pair unions and emit fixed-width contiguous per-query windows.

    ``windows[query]`` contains union-token coordinates [start, split, end1,
    end2]. Each query owns [start, end1) and [split, end2); all other scores
    are -inf. Output column zero corresponds to ``start``. K retains one
    equal-sized packed union region per group, independently of output width.
    """
    rows = q.shape[0] if query_count is None else query_count
    if rows == 0 or output_width == 0:
        return jnp.empty((rows, output_width), jnp.float32)
    return _gathered_call(
        q, keys, weights, windows, query_start_loc, output_width, query_start, rows
    )[:, :output_width]


@jax.jit(
    static_argnames=(
        "output_width",
        "k",
        "block",
        "query_count",
        "debug_scores",
        "tie_order",
        "interleave_topk",
    )
)
def fp8_gathered_mqa_topk(
    q: jax.Array,
    keys: jax.Array,
    weights: jax.Array,
    windows: jax.Array,
    tables: jax.Array,
    *,
    query_start_loc: jax.Array,
    output_width: int,
    k: int,
    block: int,
    query_start: jax.Array | int = 0,
    query_count: int | None = None,
    debug_scores: bool = False,
    tie_order: tuple[tuple[int, int], ...] | None = None,
    interleave_topk: str | bool | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """`fp8_gathered_mqa_logits` with its top-k fused: int32 [rows, k] logical
    token IDs of each row's k highest finite scores, valid IDs ascending then
    -1. Scores stay in VMEM.

    ``tables``: `fused_topk.candidate_byte_table` of the queries' candidate
    block IDs (``block`` tokens each). ``tie_order``: output-column runs
    (start, size) in the order ties at the k-th score are taken, e.g.
    `streaming_topk.unordered_visit_order`; None takes them by column.
    ``debug_scores`` also returns the scores `fp8_gathered_mqa_logits` would.
    """
    rows = q.shape[0] if query_count is None else query_count
    if k < PAGE_RECORDS or k % PAGE_RECORDS or k & (k - 1):
        raise ValueError("Fused top-k needs k a power of two, multiple of 128")
    if rows == 0:
        ids = jnp.empty((rows, k), jnp.int32)
        scores = jnp.empty((rows, output_width), jnp.float32)
        return (ids, scores) if debug_scores else ids
    result = _gathered_call(
        q,
        keys,
        weights,
        windows,
        query_start_loc,
        output_width,
        query_start,
        rows,
        tables=tables,
        topk=k,
        block=block,
        debug_scores=debug_scores,
        tie_order=tie_order,
        interleave_topk=interleave_topk,
    )
    return (result[0], result[1][:, :output_width]) if debug_scores else result


def _paired_store() -> bool:
    """SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE.get())


_VALID_INTERLEAVE_MODES = (
    "serial_1bit",
    "serial_radix2",
    "radix2_epilogue",
    "radix2_fused_dot",
    "radix2_all_mxu",
    "v566_fast",
    "v566_radix2",
    "v566_overlap_1bit",
    "v566_overlap_radix2",
)


def _resolve_interleave_topk(interleave_topk: str | bool | None) -> str | bool:
    """Resolve interleave_topk mode; default-off via SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE."""
    if interleave_topk is None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import mega_v4_bitwise_flag

        if mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE):
            return "radix2_epilogue"
        return False
    if interleave_topk is False or interleave_topk in ("", "off"):
        return False
    if interleave_topk is True:
        return "radix2_epilogue"
    if interleave_topk not in _VALID_INTERLEAVE_MODES:
        raise ValueError(
            f"Unsupported interleave_topk={interleave_topk!r}; expected one of {_VALID_INTERLEAVE_MODES}"
        )
    return interleave_topk


def _gathered_call(
    q,
    keys,
    weights,
    windows,
    query_start_loc,
    output_width,
    query_start,
    rows,
    *,
    tables=None,
    topk=None,
    block=None,
    debug_scores=False,
    tie_order=None,
    interleave_topk=None,
):
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    groups = query_start_loc.shape[0] - 1
    group_rows = keys.shape[0] // groups
    if keys.shape != (groups * group_rows, PAGE_RECORDS) or group_rows % PAGE_ROWS:
        raise ValueError("Gathered K must contain equal packed regions per group")
    if windows.shape != (q.shape[0], 4) or windows.dtype != jnp.int32:
        raise ValueError("Query windows must be int32 [queries, 4]")
    capacity = group_rows // PAGE_ROWS * PAGE_RECORDS
    if output_width > capacity:
        raise ValueError("Output width exceeds gathered K capacity")
    tile = pl.cdiv(capacity, info.mxu_column_size) * info.mxu_column_size
    padded_rows = tile // PAGE_RECORDS * PAGE_ROWS
    keys = jnp.pad(
        keys.reshape(groups, group_rows, PAGE_RECORDS),
        ((0, 0), (0, padded_rows - group_rows), (0, 0)),
    ).reshape(-1, PAGE_RECORDS)
    config = replace(PACKED_FP8_PREPARED_MQA_CONFIG, key_tile=tile)
    width = pl.cdiv(output_width, PAGE_RECORDS) * PAGE_RECORDS
    q_tile, heads, dim = config.query_tile, q.shape[1], q.shape[2]
    if q_tile != 2:
        raise ValueError("Contiguous pair scoring requires a two-query tile")
    # Two iterations of query/score slots per pair: score one, finish the other.
    slots = 2 * PACKED_FP8_PREPARED_PAIRS
    if config.key_buffers < slots:
        raise ValueError("Pair groups need two K buffers per pair")
    resident = q.size * q.dtype.itemsize <= _RESIDENT_QUERY_BYTES
    scratch = (
        pltpu.VMEM((slots * q_tile, heads, dim), q.dtype),
        pltpu.VMEM((config.key_buffers, padded_rows, dim), jnp.int32),
        pltpu.VMEM((slots, q_tile, tile + PAGE_RECORDS), jnp.float32),
        pltpu.SMEM((slots,), jnp.int32),
        pltpu.SemaphoreType.DMA((config.key_buffers,)),
        pltpu.SemaphoreType.DMA((slots, q_tile)),
        pltpu.SemaphoreType.DMA((slots,)),
    )
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))
    scores = jax.ShapeDtypeStruct((rows, width), jnp.float32)
    inputs = (q, weights, keys)
    in_specs = (vmem if resident else hbm, vmem, hbm)
    out_shape, out_specs, name = scores, hbm, "fp8_gathered_mqa_logits"
    interleave_mode = (
        _resolve_interleave_topk(interleave_topk) if topk is not None else False
    )
    if topk is not None:
        per_row = PAGE_RECORDS // block
        if tables.shape != (q.shape[0], 3 * per_row, width // PAGE_RECORDS):
            raise ValueError("Candidate byte tables must cover every query row")
        inputs, in_specs = inputs + (tables,), in_specs + (vmem,)
        scratch += (
            pltpu.VMEM((slots, q_tile, topk), jnp.int32),
            # Order keys of one group's rows, read by every bisection step.
            pltpu.VMEM(
                (
                    PACKED_FP8_PREPARED_PAIRS * q_tile,
                    width // PAGE_RECORDS,
                    PAGE_RECORDS,
                ),
                jnp.int32,
            ),
        )
        ids = jax.ShapeDtypeStruct((rows, topk), jnp.int32)
        out_shape, out_specs = ids, hbm
        if debug_scores:
            scratch += (pltpu.SemaphoreType.DMA((slots, q_tile)),)
            out_shape, out_specs = (ids, scores), (hbm, hbm)
        if interleave_mode in ("v566_overlap_1bit", "v566_overlap_radix2"):
            scratch += (
                pltpu.SMEM((PACKED_FP8_PREPARED_PAIRS * q_tile,), jnp.int32),
            )
        name = "fp8_gathered_mqa_topk"
    result = pl.pallas_call(
        partial(
            _kernel,
            config=config,
            info=info,
            resident=resident,
            topk=topk,
            block=block,
            score_width=width,
            tie_order=tie_order,
            paired_store=_paired_store(),
            interleave_topk=interleave_mode,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=(in_specs,),
            out_specs=out_specs,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
    )(
        query_start_loc,
        # Flatten to avoid padding each four-int row to an SMEM lane boundary.
        windows.reshape(-1),
        jnp.asarray(query_start, jnp.int32),
        inputs,
    )
    return result
