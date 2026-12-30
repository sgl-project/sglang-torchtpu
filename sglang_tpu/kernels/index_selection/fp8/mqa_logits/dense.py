# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits with packed multi-fragment scoring on TPU."""

from dataclasses import replace
from functools import partial, reduce
from itertools import accumulate
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.index_selection.fp8.mqa_logits.utils import (
    QueryTile,
    dma_rows,
    head_order,
    next_query_tile,
    paired_operands,
    paired_scores,
    reduce_heads,
    reduce_on_mxu,
    weighted_selector,
)
from sglang_tpu.kernels.index_selection.fp8.pages import TOKENS_PER_ROW, cache_layout
from sglang_tpu.kernels.index_selection.fp8.tuned import (
    PACKED_FP8_DENSE_SHORT_KEY_TILE,
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
    paged_mqa_query_tile,
)


def _page_table(table, pages, page_size, p_rows, length, key_tile, lanes, row_shift):
    """Encode page addresses (and valid bits) into lane-aligned SMEM tiles."""
    tile_pages = key_tile // page_size
    need = pl.cdiv(length, key_tile) * tile_pages
    ids = jnp.pad(
        table[:, :need],
        ((0, 0), (0, max(0, need - table.shape[1]))),
        constant_values=-1,
    )
    valid = (ids >= 0) & (ids < pages)
    # Spread invalid reads so repeated accesses to page zero do not serialize.
    safe = jnp.where(valid, ids, jnp.arange(need) % pages)
    rows = safe * p_rows
    valid_bit = valid.astype(jnp.int32) << 1
    record = (rows << row_shift) | valid_bit
    prefix = jnp.min(jnp.where(valid, need, jnp.arange(need)), axis=1)
    record = record.reshape(len(ids), -1, tile_pages)
    pad = pl.cdiv(tile_pages, lanes) * lanes - tile_pages
    return jnp.pad(record, ((0, 0), (0, 0), (0, pad))), prefix


def _store_maxima(k, slot, page, step):
    """Reduce score pages in pairs, encoding the source page in the low lane bits."""
    block = k.block
    lanes = jnp.broadcast_to(jnp.arange(TOKENS_PER_ROW), (k.q_tile, TOKENS_PER_ROW))

    def merge(page, size):
        if size == 1:
            return k.scores[slot, :, pl.ds(page * TOKENS_PER_ROW, TOKENS_PER_ROW)]
        half = size // 2
        a, b = merge(page, half), merge(page + half, half)
        even = lanes & half == 0
        other = jnp.where(even, b, a)
        other = jnp.take_along_axis(other, lanes ^ half, axis=1)
        return jnp.maximum(jnp.where(even, a, b), other)

    values = merge(page, step)
    for bit in range(step.bit_length() - 1, block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    count = TOKENS_PER_ROW // block
    ends = lanes % count * block + block - step + lanes // count % step
    window = pl.ds(page // block * TOKENS_PER_ROW, TOKENS_PER_ROW)
    maxima = jnp.take_along_axis(values, ends, axis=1)
    mask = lanes // (step * count) == page % block // step
    pltpu.store(k.maxima.at[slot, :, window], maxima, mask=mask)


# Score the outer K fragments first and combine leftover rows of the inner pair.
_OUTER, _INNER = (0, 3), (1, 2)
_GROUP = len(_OUTER) + len(_INNER)


class _DenseKernel:
    """Refs and static tiling of one call."""

    def __init__(self, smem, inputs, refs, config, info, layout, modes, row_shift):
        pages, fields, page_size, self.page_rows, row_stride = layout
        self.config, self.page_size = config, page_size
        self.reuse_keys, block, self.plan = modes
        self.block = block
        self.q, weights, kv_cache, self.table = inputs
        self.out, *extra, (buffers, semaphores) = refs
        self.queries, keys, self.scores = buffers[:3]
        # counts[0:4]: pending rows per output slot; counts[4:8]: written fragments.
        self.counts, self.pages = buffers[3:5]
        self.read_sem, self.write_sem, self.q_sem, self.page_sem = semaphores[:4]
        if block:
            self.maxima, self.maxima_out, self.maxima_sem = (
                buffers[5],
                extra[0],
                semaphores[4],
            )
        raw = kv_cache if kv_cache.dtype == jnp.int32 else kv_cache.bitcast(jnp.int32)
        flat_shape = (pages * row_stride, TOKENS_PER_ROW)
        self.pool = raw if raw.shape == flat_shape else raw.reshape(flat_shape)
        self.weights = pltpu.annotate(weights, no_store=True)
        self.keys = keys
        self.tokens, self.heads, self.dim = self.q.shape
        self.lengths, self.begin = smem[1], smem[2][()]
        self.end = self.begin + self.out.shape[0]
        self.q_tile, self.key_tile = config.query_tile, config.key_tile
        self.query_bounds = smem[0], self.q_tile, self.end
        self.page_count = self.table.shape[-1]
        self.tiles = self.out.shape[1] // self.key_tile
        self.mxu_size, self.sublanes = info.mxu_column_size, info.num_sublanes
        self.fragments = self.key_tile // self.mxu_size
        self.parts, self.lanes = page_size // TOKENS_PER_ROW, info.num_lanes
        owners = jnp.repeat(jnp.arange(self.q_tile), self.heads)[:, None]
        self.head_rows = head_order(owners, self.q_tile, self.sublanes)
        self.key_words = fields - 1
        # Keep reduce_on_mxu's drain cadence pinned to the base config even when
        # tiling.issue_depth is overridden (e.g., 12 on deep unpacked v7 tiles).
        self.lag = PACKED_FP8_MQA_CONFIG.issue_depth
        self.valid_pages, self.row_shift = smem[3], row_shift
        self.transfers = [(self.scores, self.out, self.write_sem)]
        if block:
            self.transfers.append((self.maxima, self.maxima_out, self.maxima_sem))
        self.issue_step = PACKED_FP8_DENSE_SHORT_KEY_TILE // self.mxu_size
        self.selector = self.head_selector(self.head_rows.T)

    def head_selector(self, rows):
        return (jnp.arange(self.q_tile)[:, None] == rows).astype(jnp.bfloat16)

    def next_query(self, query):
        return next_query_tile(query, *self.query_bounds)

    def page_record(self, i, slot):
        # Flat SMEM saves scalar address work in masked tiles.
        return self.pages[slot * self.page_count + i]

    def copy_queries(self, query, slot, wait=False):
        dst = self.queries.at[pl.ds(slot * self.q_tile, self.q_tile)]
        clear = not wait and query.count < self.q_tile
        pl.when(clear)(lambda: dst.set(jnp.zeros(dst.shape, dst.dtype)))
        src = self.q.at[pl.ds(query.start, query.count)]
        dst = self.queries.at[pl.ds(slot * self.q_tile, query.count)]
        dma = pltpu.make_async_copy(src, dst, self.q_sem.at[slot])
        pl.when(query.count > 0)(dma.wait if wait else dma.start)

    def output_width(self, buf, fragments):
        keys = fragments * self.mxu_size
        lane_block = self.block * self.lanes
        return keys if buf is self.scores else pl.cdiv(keys, lane_block) * self.lanes

    def wait_slot(self, slot, rows):
        """Wait once for every row that signalled the shared output slot."""
        count = self.counts[4 + slot]
        for buf, _, writes in self.transfers:
            ref = buf.at[slot, pl.ds(0, rows), pl.ds(0, self.output_width(buf, count))]
            pl.when(rows > 0)(pltpu.make_async_copy(ref, ref, writes.at[slot]).wait)

    def load_pages(self, first, count, page_slot, slot, limit=None):
        rows = self.page_rows
        for delta in range(count):
            i = first + delta
            record = self.page_record(i, page_slot)
            address = lax.shift_right_logical(record, jnp.int32(self.row_shift))
            size = rows if limit is None else jnp.where(i < limit, rows, 1)
            src = self.pool.at[pl.ds(address, size)]
            dst = self.keys.at[slot, pl.ds(i * rows, size)]
            pltpu.make_async_copy(src, dst, self.read_sem.at[slot]).start()

    def wait_keys(self, slot, pages, extra_rows=0):
        src = self.keys.at[slot, pl.ds(0, pages * self.page_rows + extra_rows)]
        pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()

    def rows(self, query):
        for i in range(self.q_tile):
            row = jnp.minimum(query.start + i, self.tokens - 1)
            yield row, jnp.where(i < query.count, self.lengths[row], 0)

    def limit(self, query):
        length = reduce(jnp.maximum, (n for _, n in self.rows(query)), jnp.int32(0))
        return jnp.minimum(length, self.out.shape[1])

    def run(self):
        zero = jnp.int32(0)
        query = self.next_query(QueryTile(self.begin, zero, zero))
        following = self.next_query(query)
        groups = (query, following, self.next_query(following))
        for slot in range(self.counts.shape[0]):
            self.counts[slot] = zero
        self.copy_queries(query, 0)
        state = (*groups, tuple(map(self.limit, groups)), zero, zero, zero)
        lax.while_loop(
            lambda s: s[0].start < self.end, lambda s: _QueryBlock(self, s).run(), state
        )
        pl.loop(0, 4)(lambda slot: self.wait_slot(slot, self.counts[slot]))


class _QueryBlock:
    """Score each tile while prefetching keys, then publish its output."""

    def __init__(self, kernel, state):
        self.k = kernel
        self.step, self.tile_base, self.ready = state[-3:]
        self.q_slot = self.step & 1
        *groups, limits = state[:-3]
        self.groups = (*groups, kernel.next_query(groups[-1]))
        self.limits = (*limits, kernel.limit(self.groups[-1]))
        self.ends = tuple(accumulate(pl.cdiv(n, kernel.key_tile) for n in self.limits))
        self.tile_count, _, self.total_tiles, self.table_tiles = self.ends

    def page_slot(self, tile):
        return (self.tile_base + tile) & 3

    def output_slot(self, tile):
        return 2 * self.q_slot + (tile & 1)

    def load_table(self, future, wait=False):
        k = self.k
        row, tile = self.owner(future)[:2]
        slot = self.page_slot(future)
        dst = k.pages.at[pl.ds(slot * k.page_count, k.page_count)]
        dma = pltpu.make_async_copy(k.table.at[row, tile], dst, k.page_sem.at[slot])
        (dma.wait if wait else dma.start)()

    def key_slot(self, tile):
        k = self.k
        return 0 if k.reuse_keys else (self.tile_base + tile) % k.keys.shape[0]

    def publish(self, tile, fragments):
        k, slot = self.k, self.output_slot(tile)
        k.counts[4 + slot] = fragments
        copy = partial(dma_rows, dst_start=self.groups[0].start - k.begin)
        for buf, out, writes in k.transfers:
            src, sem = buf.at[slot], writes.at[slot]
            dst = out.at[:, pl.ds(tile * src.shape[-1], src.shape[-1])]
            copy(
                src, dst, sem, self.groups[0].count, size=k.output_width(buf, fragments)
            )

    def owner(self, future):
        """Request row, local tile, and number of live pages for a future transfer."""
        rows = (q.page_row for q in self.groups)
        choices = tuple(zip(rows, (0, *self.ends), self.limits))
        owner = choices[-1]
        for end, choice in zip(self.ends[-2::-1], choices[-2::-1]):
            owner = jax.tree.map(partial(jnp.where, future < end), choice, owner)
        row, start, limit = owner
        tile = future - start
        return row, tile, pl.cdiv(self.live_keys(tile, limit), self.k.page_size)

    def live_keys(self, tile, limit):
        return jnp.clip(limit - tile * self.k.key_tile, 0, self.k.key_tile)

    def prefill(self, tile, pages, first=0, *, wait=True):
        if wait:
            self.load_table(tile, wait=True)
        page_slot, slot = self.page_slot(tile), self.key_slot(tile)
        load = partial(self.k.load_pages, page_slot=page_slot, slot=slot)
        lanes = self.k.sublanes
        chunks = jnp.maximum(0, pages - first) // lanes
        lax.fori_loop(0, chunks, lambda i, _: load(first + i * lanes, lanes), None)
        lax.fori_loop(first + chunks * lanes, pages, lambda i, _: load(i, 1), None)
        if self.k.reuse_keys:
            pl.when(pages > first)(partial(self.k.wait_keys, slot, pages - first))

    def key_rows(self, tile, part, field, count):
        """In a page of P parts, row field * P + part starts a strided field load."""
        k = self.k
        page, part = divmod(self.part + part, k.parts)
        start = self.key_row + (page * k.page_rows + field * k.parts + part)
        return k.keys[self.key_slot(tile), pl.ds(start, count, k.parts)]

    def valid_part(self, tile, part):
        page = self.page + (self.part + part) // self.k.parts
        return (self.k.page_record(page, self.page_slot(tile)) & 2) != 0

    def qk(self, tile, stage, masked):
        k = self.k

        def part(i):
            key = self.key_rows(tile, i, 0, k.key_words)
            if masked:
                pos = i * TOKENS_PER_ROW + jnp.arange(TOKENS_PER_ROW)
                valid = self.valid_part(tile, i) & (pos < self.live - self.column)
                key = jnp.where(valid, key, 0)
            return pltpu.bitcast(key, k.q.dtype)

        def rhs(fragment):
            n = k.mxu_size // TOKENS_PER_ROW
            return jnp.concatenate([part(fragment * n + i) for i in range(n)], axis=1)

        if k.plan:
            group, which = divmod(stage, len(k.plan))
            lhs = self.lhs[which]
            keys = jnp.concatenate([rhs(_GROUP * group + i) for i in k.plan[which][0]])
        else:
            lhs, keys = self.lhs, rhs(stage)
        logits = lax.dot(cast(jax.Array, lhs), keys, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, remaining, masked, fragment, values, row=0, complete=False):
        k, slot = self.k, self.output_slot(tile)
        window = pl.ds(row, values.shape[0])
        if k.plan:
            values = values * self.weight_scale[window]
        parts = jnp.split(values, k.mxu_size // TOKENS_PER_ROW, axis=1)
        first = fragment * len(parts)
        for local_page, part in enumerate(parts, first):
            valid = (k.plan and not masked) or self.valid_part(tile, local_page)
            scale = self.key_rows(tile, local_page, k.key_words, 1).view(jnp.float32)
            column = local_page * TOKENS_PER_ROW
            if masked or k.block:
                limit = jnp.where(valid, column, jnp.iinfo(jnp.int32).max)
                valid = remaining[window] > limit
            score = jnp.where(valid, part * scale, -jnp.inf)
            k.scores[slot, window, pl.ds(self.column + column, TOKENS_PER_ROW)] = score
        if k.block and (complete or not k.plan):
            pages = len(parts) * (_GROUP if k.plan else 1)
            step = min(k.block, pages, 4)
            first = self.column // TOKENS_PER_ROW + first // pages * pages
            for i in range(0, pages, step):
                _store_maxima(k, slot, first + i, step)

    def sum_heads(self, logits, i, count):
        mxu = reduce_on_mxu(i, i + self.k.lag, count, every=4, drain=4)
        return reduce_heads(
            logits, *self.reduction, sublanes=self.k.sublanes, use_mxu=mxu
        )

    def emit(self, tile, remaining, count, start=0, *, prefetch=False, masked=False):
        k, pending = self.k, {}
        tasks = len(k.plan) * count // _GROUP if k.plan else count
        depth = k.config.issue_depth
        # Keep unrolled fragment offsets relative to one runtime window origin.
        self.column = start * k.mxu_size
        self.page, part = divmod(self.column // TOKENS_PER_ROW, k.parts)
        self.part = part if k.page_size > k.mxu_size else 0
        self.key_row = self.page * k.page_rows
        store = partial(self.store, tile, remaining - self.column, masked)

        def page(i):
            return pl.cdiv((i * count // tasks) * k.mxu_size, k.page_size)

        for stage in range(tasks + depth):
            if prefetch and stage < tasks:
                first = page(stage)
                dma = self.future_table, self.key_slot(tile + 2), self.dma_pages
                k.load_pages(first, page(stage + 1) - first, *dma)
            if stage < tasks:
                pending[stage] = self.qk(tile, stage, masked)
            done = stage - depth
            if done < 0:
                continue
            logits = pending.pop(done)
            if k.plan:
                group, dot = divmod(done, len(k.plan))
                (a, b), left, right = k.plan[dot]
                scores = paired_scores(logits, self.weights[dot], k.heads, k.sublanes)
                base = _GROUP * group
                store(base + a, scores[:left])
                store(base + b, scores[left:], right.start, dot + 1 == len(k.plan))
            else:
                store(done, self.sum_heads(logits, done, count))

    def step_tile(self, tile, _):
        k, future, output = self.k, tile + 2, self.output_slot(tile)
        self.live = self.live_keys(tile, self.limits[0])
        count = pl.cdiv(self.live, k.mxu_size)
        pages = pl.cdiv(self.live, k.page_size)
        pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
        if not k.reuse_keys:
            k.wait_keys(self.key_slot(tile), pages)
        k.wait_slot(output, k.counts[output])
        issued = jnp.minimum(pl.cdiv(count, k.issue_step) * k.issue_step, k.fragments)
        end = tile * k.key_tile + self.live
        step = min(k.issue_step, k.fragments)
        narrow = step // 2 if step % (2 * _GROUP) == 0 else step
        clean = not k.plan or (end <= self.prefix) & (count > narrow)
        if k.plan:
            # Zero unwritten tail slots in the single partial last page so packed
            # MXU dots cannot mix zero-padded queries with garbage/NaN keys.
            @pl.when(clean & (self.live % k.page_size != 0))
            def mask_tail_page():
                slot = self.key_slot(tile)
                base = (pages - 1) * k.page_rows
                rem = self.live % k.page_size
                key_rows = k.key_words * k.parts
                part = (jnp.arange(key_rows) % k.parts)[:, None]
                valid = (
                    part * TOKENS_PER_ROW + jnp.arange(TOKENS_PER_ROW)[None, :] < rem
                )
                window = pl.ds(base, key_rows)
                k.keys[slot, window] = jnp.where(valid, k.keys[slot, window], 0)
                for h in range(k.parts):
                    s_valid = (h * TOKENS_PER_ROW + jnp.arange(TOKENS_PER_ROW))[
                        None, :
                    ] < rem
                    s_window = pl.ds(base + key_rows + h, 1)
                    k.keys[slot, s_window] = jnp.where(
                        s_valid, k.keys[slot, s_window], 0
                    )

        if k.plan and k.page_size < _GROUP * k.mxu_size:
            # Only the final packed dot can mix an unread page into a visible score.
            group_pages = _GROUP * k.mxu_size // k.page_size
            missing = -pages % group_pages

            @pl.when(clean & (missing > 0))
            def fill_group():
                slot, rows = self.key_slot(tile), k.page_rows
                src = k.keys.at[slot, pl.ds(0, missing * rows)]
                dst = k.keys.at[slot, pl.ds(pages * rows, missing * rows)]
                pltpu.async_copy(src, dst, k.read_sem.at[slot]).wait()

        emit = partial(self.emit, tile, self.remaining - tile * k.key_tile)

        def drain(masked):
            width = narrow if masked else step

            @pl.loop(0, pl.cdiv(count, width))
            def chunk(i):
                start = i * width
                if k.fragments % width:
                    start = jnp.minimum(start, k.fragments - width)
                emit(width, start, masked=masked)

        sizes = (*range(step, k.fragments, step), k.fragments)
        if k.reuse_keys:
            fetch = None
            # Dispatch one continuous pipeline per resident tile instead of
            # chunked drain() calls that pay a full fill/drain bubble per step.
            branches = tuple(partial(emit, n, prefetch=False) for n in sizes)
            lax.switch(pl.cdiv(issued, step) - 1, branches)
        else:
            active, pages = future < self.total_tiles, self.owner(future)[2]
            self.dma_pages = jnp.where(active, pages, 0)
            self.future_table = self.page_slot(jnp.where(active, future, tile))
            pl.when(active)(partial(self.load_table, future, wait=True))
            fetch = partial(self.prefill, future, pages, wait=False)
            pl.when(active & jnp.logical_not(clean))(fetch)

            branches = tuple(partial(emit, n, prefetch=True) for n in sizes)
            ready = partial(lax.switch, pl.cdiv(issued, step) - 1, branches)
            lax.cond(clean, ready, partial(drain, True))
        self.publish(tile, fragments=count)
        if fetch is not None:
            needed = pl.cdiv(issued * k.mxu_size, k.page_size)
            spare = needed - self.dma_pages
            wait = partial(k.wait_keys, self.key_slot(future), 0, spare)
            # Consume single-row padding or enqueue the rest of a longer future tile.
            adjust = partial(lax.cond, spare > 0, wait, partial(fetch, needed))
            pl.when(clean & (spare != 0))(adjust)
        k.counts[output] = self.groups[0].count

    def run(self):
        k, query, q_slot = self.k, self.groups[0], self.q_slot
        k.copy_queries(self.groups[1], 1 - q_slot)
        rows, lengths = zip(*k.rows(query))
        live = jnp.maximum(jnp.stack(lengths), 0)
        self.remaining = live[:, None] - jnp.arange(TOKENS_PER_ROW)
        # Prefetch only tiles beyond the previous group's lookahead.
        first = jnp.where(self.step == 0, 0, self.total_tiles)
        pl.loop(first, jnp.minimum(3, self.table_tiles))(self.load_table)
        scored = self.tile_count > 0
        if k.reuse_keys:
            pages = pl.cdiv(self.limits[0], k.page_size)
            pl.when(scored)(partial(self.prefill, 0, pages, self.ready))
            loaded = jnp.maximum(self.ready, pages)
            ready = jnp.where(self.groups[1].page_row == query.page_row, loaded, 0)
        else:
            ready = jnp.minimum(2, self.total_tiles - self.tile_count)

            @pl.loop(self.ready, jnp.minimum(2, self.total_tiles))
            def prefetch(i):
                self.prefill(i, self.owner(i)[2])

        k.copy_queries(query, q_slot, wait=True)
        weights = [k.weights[r] for r in rows]
        q = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)].reshape(-1, k.dim)
        if k.plan:
            self.prefix = k.valid_pages[query.page_row] * k.page_size
            peaks = [jnp.max(jnp.abs(w)) for w in weights]
            peaks = [jnp.where(p > 0, p, 1.0) for p in peaks]
            self.weight_scale = jnp.stack(peaks)[:, None]
            weight = jnp.concatenate([w[:, None] / p for w, p in zip(weights, peaks)])
            pack = partial(paired_operands, plan=k.plan, heads=k.heads)
            self.lhs, self.weights = pack(q, features=True), pack(weight)
        else:
            order = partial(head_order, queries=k.q_tile, sublanes=k.sublanes)
            self.lhs = order(q)
            weight = order(jnp.concatenate([w[:, None] for w in weights]))
            selector = weighted_selector(
                k.selector, k.weights, rows, sublanes=k.sublanes
            )
            self.reduction = (weight, selector)
        if k.tiles == 1:
            pl.when(scored)(partial(self.step_tile, jnp.int32(0), None))
        else:
            lax.fori_loop(0, self.tile_count, self.step_tile, None)

        base = self.tile_base + self.tile_count
        return *self.groups[1:], self.limits[1:], self.step + 1, base, ready


@jax.jit(
    static_argnames=(
        "max_model_len",
        "query_size",
        "query_count",
        "reuse_keys",
        "block_maxima",
        "page_stride",
    )
)
def fp8_paged_mqa_logits(
    q: jax.Array,
    kv_cache: jax.Array,
    weights: jax.Array,
    context_lens: jax.Array,
    block_table: jax.Array,
    *,
    query_start_loc: jax.Array,
    max_model_len: int,
    q_scale: jax.Array,
    query_size: int,
    query_start: jax.Array | int = 0,
    query_count: int | None = None,
    reuse_keys: bool = False,
    block_maxima: int = 0,
    page_stride: int | None = None,
) -> jax.Array | tuple[jax.Array, ...]:
    """Score request-ordered FP8 E4M3 queries [T,32,128] against paged FP8 keys.

    Positions at or past each row's ``context_len`` are left unspecified; callers
    mask outputs by ``context_lens``. When ``block_maxima > 0``, out-of-range tail
    positions are masked to ``-inf`` so the returned block maxima remain exact.
    """
    total, heads, dim = q.shape
    block = block_maxima
    if block and (block < 0 or block & (block - 1) or TOKENS_PER_ROW % block):
        raise ValueError(
            f"block_maxima must be a power of two dividing {TOKENS_PER_ROW}"
        )
    tokens = total if query_count is None else query_count
    if not (tokens and max_model_len):
        scores = jnp.empty((tokens, max_model_len), jnp.float32)
        return (scores, scores[:, ::block]) if block else scores
    layout = cache_layout(
        kv_cache.shape, kv_cache.dtype, page_stride=page_stride, head_dim=dim
    )
    # Page addresses include padding. Only live rows are staged in VMEM.
    pages, _, page_size, rows_per_page, row_stride = layout
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    tile = paged_mqa_query_tile(query_size, heads)
    config = PACKED_FP8_MQA_CONFIG
    key_tile = paged_mqa_key_tile(max_model_len, page_size, config.key_tile)
    # Bit 1 carries valid_bit; shift by 4 when pool rows fit non-negative int32
    # (<= 2^27 rows), falling back to 2 for larger pools (up to 2^29 rows).
    row_shift = 4 if pages * row_stride <= 1 << 27 else 2
    table, valid_pages = _page_table(
        block_table,
        pages,
        page_size,
        row_stride,
        max_model_len,
        key_tile,
        info.num_lanes,
        row_shift,
    )
    start = jnp.int32(query_start)
    smem = (query_start_loc, context_lens, start, valid_pages)
    mxu, slots = info.mxu_column_size, info.num_sublanes
    packed_shape = info.generation == 7 and heads * slots == mxu == 2 * dim
    aligned = key_tile % (_GROUP * mxu) == 0 and not reuse_keys
    inner = max(0, 2 * tile - slots)
    plan = []
    if packed_shape and aligned and tile % 2 == 0 and 2 * inner <= slots:
        plan = [(p, tile, slice(inner, tile)) for p in zip(_OUTER, _INNER)]
        if inner:
            plan.append((_INNER, inner, slice(0, inner)))
    # Deeper 12-stage issue hides latency on unpacked v7 tiles without block_maxima;
    # packed or block_maxima tiles stay at 8 to bound VMEM/register pressure.
    deep = packed_shape and tile == config.query_tile and not (plan or block)
    depth = 12 if deep else 8
    tiling = replace(config, key_tile=key_tile, query_tile=tile, issue_depth=depth)
    resident = reuse_keys and table.shape[1] == 1
    static = (
        tiling,
        info,
        layout,
        (resident, block, plan),
        row_shift,
    )
    inputs = (q, weights * q_scale, kv_cache, table)

    width = table.shape[1] * key_tile
    key_rows = (key_tile // page_size) * rows_per_page
    lanes = info.num_lanes
    maxima_tile = pl.cdiv(key_tile, block * lanes) * lanes if block else 0
    buffers = (
        pltpu.VMEM((2 * tile, heads, dim), q.dtype),
        pltpu.VMEM((tiling.key_buffers, key_rows, TOKENS_PER_ROW), jnp.int32),
        pltpu.VMEM((4, tile, key_tile), jnp.float32),
        pltpu.SMEM((8,), jnp.int32),
        pltpu.SMEM((4 * table.shape[-1],), jnp.int32),
    )
    sems = ((tiling.key_buffers,), (4,), (2,), (4,))
    if block:
        buffers += (pltpu.VMEM((4, tile, maxima_tile), jnp.float32),)
        sems += ((4,),)
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))

    columns = (width, table.shape[1] * maxima_tile) if block else (width,)
    outputs = tuple(jax.ShapeDtypeStruct((tokens, n), jnp.float32) for n in columns)
    out_specs = (hbm,) * len(columns)
    scratch = (buffers, tuple(pltpu.SemaphoreType.DMA(s) for s in sems))

    def kernel(metadata, kernel_inputs, *refs):
        scorer = _DenseKernel(metadata, kernel_inputs, refs, *static)
        scorer.run()

    result = pl.pallas_call(
        kernel,
        out_shape=outputs if block else outputs[0],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=((hbm, vmem, hbm, hbm),),
            out_specs=out_specs if block else hbm,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name="fp8_paged_mqa_logits_dense",
    )(smem, inputs)
    if block:
        scores, maxima = result[:2]
        maxima = maxima.reshape(tokens, -1, maxima_tile)[..., : key_tile // block]
        maxima = maxima.reshape(tokens, width // block)
        return scores[:, :max_model_len], maxima[:, : pl.cdiv(max_model_len, block)]
    return result[:, :max_model_len]
