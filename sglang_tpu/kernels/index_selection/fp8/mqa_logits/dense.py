# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits for TPU v7."""

from dataclasses import replace
from functools import partial, reduce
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
    reduce_heads,
    reduce_on_mxu,
    weighted_selector,
)
from sglang_tpu.kernels.index_selection.fp8.pages import (
    TOKENS_PER_ROW,
    cache_layout,
)
from sglang_tpu.kernels.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
    paged_mqa_query_tile,
)

# MXU fragments issued ahead of the one being reduced; measured on v7 (8 beats
# the tuned table's 10), whose depth still keys the fragment schedule below.
_ISSUE_DEPTH = 8
# Tiles of SGLANG_TPU_DSV41_IDX_SCORER_V382: measured on tpu7x at 6-48 verify
# rows (~140K context).
_V382_CONFIG = replace(PACKED_FP8_MQA_CONFIG, key_tile=32768, key_buffers=6)
_V382_ISSUE_DEPTH = 12
# Layout-2 c4 verify programs: decode buckets 1/2/4 x 6 DSpark rows.
_V382_MAX_ROWS = 24

_LOGGED_V382: set[tuple[int, int, int, str]] = set()


def _path_half(path_tile, mxu_size):
    """Keys a path tile scores when its rows all end in its first half."""
    fragments = path_tile // mxu_size
    return min(pl.cdiv(pl.cdiv(fragments, 2), 4) * 4, fragments) * mxu_size


def _scorer_v382(rows, width, block, resident, page_size, path_tile, mxu_size):
    """SGLANG_TPU_DSV41_IDX_SCORER_V382's key tile for this call, or 0 (off).

    Read at trace time. Only calls with block maxima (verify-sized programs) of
    at most _V382_MAX_ROWS rows take it, and only when the smaller tiles divide
    today's ``path_tile`` and its half run in whole four-fragment groups: then
    every fragment keeps today's head-sum path, so scores and maxima stay
    bitwise.
    """
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_IDX_SCORER_V382.get():
        return 0
    key_tile = paged_mqa_key_tile(width, page_size, _V382_CONFIG.key_tile)
    half = _path_half(path_tile, mxu_size)
    why = ""
    if not block:
        why = "not_verify"
    elif rows > _V382_MAX_ROWS:
        why = "rows"
    elif resident:
        why = "resident_keys"
    elif not (
        key_tile < path_tile
        and path_tile % key_tile == half % key_tile == 0
        # The steady path is every fourth fragment (reduce_on_mxu every=4).
        and key_tile // mxu_size % 4 == 0
    ):
        why = "tile"
    key = (int(rows), int(width), int(block), why)
    if key not in _LOGGED_V382:
        _LOGGED_V382.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=idx_scorer_v382 rows=%d width=%d maxima=%d used=%s%s",
            *key[:3],
            not why,
            f" why={why}" if why else "",
        )
    return 0 if why else key_tile


def _encode_page_table(page_ids, pages, rows):
    """Records hold the page's first word row << 1 and a valid bit."""
    valid = (page_ids >= 0) & (page_ids < pages)
    # Spread masked reads: repeating page zero serializes a partially filled tile.
    safe = jnp.where(valid, page_ids, jnp.arange(page_ids.shape[-1]) % pages)
    return ((safe * rows) << 1) | valid.astype(jnp.int32)


def _block_maxima(values, block):
    """Maxima of each `block` consecutive lanes of [rows, lanes] `values`."""
    # After the rolls, the lane ending each block holds the block's maximum.
    for bit in range(block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    ends = jnp.arange(values.shape[1] // block) * block + block - 1
    ends = jnp.broadcast_to(ends, (values.shape[0], ends.size))
    return jnp.take_along_axis(values, ends, axis=1)


def _block_maxima_lanes(values, block):
    """`_block_maxima`, repeated across the full lane width of `values`.

    So `block` parts' maxima compact into one vreg with selects, without lane
    shifts.
    """
    for bit in range(block.bit_length() - 1):
        values = jnp.maximum(values, pltpu.roll(values, 1 << bit, axis=1))
    lanes = lax.broadcasted_iota(jnp.int32, values.shape, 1)
    ends = lanes % (values.shape[1] // block) * block + block - 1
    return jnp.take_along_axis(values, ends, axis=1)


def _pick(future, ends, values):
    """values[g] belongs to the tile group ending at ends[g]; the last is open."""
    picked = values[-1]
    for end, value in zip(ends[::-1], values[-2::-1]):
        picked = jnp.where(future < end, value, picked)
    return picked


class _DenseKernel:
    """Refs and static tiling of one call."""

    def __init__(
        self,
        smem,
        inputs,
        refs,
        config,
        info,
        reuse_keys,
        skip_tail_padding,
        block=0,
        page_stride=None,
        path_tile=0,
        skip_pages=False,
    ):
        *outputs, scratch = refs
        self.out = outputs[0]
        # Optional per-row maxima of each `block` keys, written beside scores.
        self.block, self.maxima_out = block, outputs[1] if block else None
        # IDX_SCORER_V382: baseline key tile keying the head-sum paths of
        # smaller tiles (0: off); maxima fold in vregs.
        self.path_tile, self.fold = path_tile, bool(path_tile)
        self.offsets, self.lengths, query_start = smem
        self.config, self.reuse_keys = config, reuse_keys
        self.skip_tail_padding = skip_tail_padding
        # skip_pages: a key tile loads (and waits for) only the pages its query
        # group's longest row reaches; the rest of the K slot keeps stale rows,
        # which only feed columns the store masks to -inf (past every row).
        # Off with reuse_keys: a retained tile serves later, longer groups.
        self.skip_pages = skip_pages and not reuse_keys
        self.mxu_size, self.sublanes = info.mxu_column_size, info.num_sublanes
        self.q, weights, cache, self.table = inputs
        pages, fields, page_size, rows_per_page, row_stride = cache_layout(
            cache.shape,
            cache.dtype,
            page_stride=page_stride,
            head_dim=self.q.shape[-1],
        )
        self.page_size, self.page_rows = page_size, rows_per_page
        self.key_words = fields - 1
        raw = cache if cache.dtype == jnp.int32 else cache.bitcast(jnp.int32)
        self.pool = raw.reshape(pages * row_stride, TOKENS_PER_ROW)
        buffers, semaphores = scratch
        self.queries, keys, self.scores, self.counts, self.pages = buffers[:5]
        self.read_sem, self.write_sem, self.q_sem, self.page_sem = semaphores[:4]
        buf_idx, sem_idx = 5, 4
        if not skip_tail_padding:
            self.padding = buffers[buf_idx]
            buf_idx += 1
            self.pad_sem = semaphores[sem_idx]
            sem_idx += 1
            if block:
                self.maxima_pad_sem = semaphores[sem_idx]
                sem_idx += 1
        if block:
            self.maxima = buffers[buf_idx]
            self.maxima_sem = semaphores[sem_idx]
        self.weights = pltpu.annotate(weights, no_store=True)
        self.keys = pltpu.annotate(keys, no_store=True)
        self.tokens, self.heads, self.dim = self.q.shape
        self.begin = query_start[()]
        self.end = self.begin + self.out.shape[0]
        self.q_tile, self.key_tile = config.query_tile, config.key_tile
        self.page_count = self.table.shape[-1]
        self.tile_pages = self.key_tile // page_size
        self.tiles = self.out.shape[1] // self.key_tile
        self.fragments = self.key_tile // self.mxu_size
        # Partial tiles whose rows all end in the first half score only that
        # half; four-fragment steps keep the -inf fills lane-aligned.
        self.half = pl.cdiv(pl.cdiv(self.fragments, 2), 4) * 4
        # Pages past a half tile's live part issue from a dynamic loop:
        # unrolling them all costs code size and scalar issue slots.
        half_pages = pl.cdiv(self.half * self.mxu_size, page_size)
        self.half_pages = half_pages if self.half < self.fragments else self.tile_pages
        self.rest_pages = self.tile_pages - self.half_pages
        self.rest_chunk = next(c for c in (8, 6, 4, 2, 1) if self.rest_pages % c == 0)
        if path_tile:
            self.path_half = _path_half(path_tile, self.mxu_size)
        owners = jnp.repeat(jnp.arange(self.q_tile), self.heads)[:, None]
        owners = head_order(owners, self.q_tile, self.sublanes)[:, 0]
        selector = jnp.arange(self.q_tile)[:, None] == owners[None, :]
        self.selector = selector.astype(jnp.bfloat16)

    def on_mxu(self, fragment, end):
        """Head-sum path of a fragment; `end` closes the scored run, None if open.

        Keyed to the tuned depth, so another issue depth keeps each
        fragment's head-sum arithmetic.
        """
        tuned = fragment + PACKED_FP8_MQA_CONFIG.issue_depth
        return reduce_on_mxu(fragment, tuned, end or tuned + 1, every=4, drain=4)

    def page_record(self, i, slot):
        # Keep SMEM flat: 2D indexing adds scalar address work in masked tiles.
        return self.pages[slot * self.page_count + i]

    def copy_queries(self, query, slot, wait=False, zero=False):
        dst = self.queries.at[pl.ds(slot * self.q_tile, self.q_tile)]
        if zero:
            dst[...] = jnp.zeros(dst.shape, dst.dtype)
        sem = self.q_sem.at[slot]
        dma_rows(self.q, dst, sem, query.count, wait, src_start=query.start)

    def release_outputs(self, pair):
        # counts: rows pending per score slot [0, 4), [4, 6) unused and
        # -inf padding row copies [6, 8) per query slot.
        for slot in (2 * pair, 2 * pair + 1)[: self.tiles]:
            src = self.scores.at[slot]
            dma_rows(src, src, self.write_sem.at[slot], self.counts[slot], wait=True)
            if self.block:
                src, sem = self.maxima.at[slot], self.maxima_sem.at[slot]
                dma_rows(src, src, sem, self.counts[slot], wait=True)
        if not self.skip_tail_padding:
            src = self.padding.at[pl.ds(0, 1)]
            dst = self.out.at[pl.ds(0, 1), pl.ds(0, self.key_tile)]
            row = pltpu.make_async_copy(src, dst, self.pad_sem.at[pair])
            lax.fori_loop(0, self.counts[6 + pair], lambda i, _: row.wait(), None)
            if self.block:
                blocks = self.key_tile // self.block
                msrc = self.padding.at[pl.ds(0, 1), pl.ds(0, blocks)]
                mdst = self.maxima_out.at[pl.ds(0, 1), pl.ds(0, blocks)]
                mrow = pltpu.make_async_copy(msrc, mdst, self.maxima_pad_sem.at[pair])
                lax.fori_loop(0, self.counts[6 + pair], lambda i, _: mrow.wait(), None)

    def load_page(self, i, page_slot, slot, limit=None):
        if limit is not None:
            # skip_pages: page i of the tile is past its group's longest row.
            pl.when(i < limit)(partial(self._load_page, i, page_slot, slot))
            return
        self._load_page(i, page_slot, slot)

    def _load_page(self, i, page_slot, slot):
        address = lax.shift_right_logical(self.page_record(i, page_slot), jnp.int32(1))
        rows = self.page_rows
        pltpu.make_async_copy(
            self.pool.at[pl.ds(address, rows)],
            self.keys.at[slot, pl.ds(i * rows, rows)],
            self.read_sem.at[slot],
        ).start()

    def load_pages(self, first, last, page_slot, slot, limit=None):
        for page in range(first, last):
            self.load_page(page, page_slot, slot, limit)

    def load_rest(self, page_slot, slot, limit=None):
        if self.rest_pages:
            chunks = self.rest_pages // self.rest_chunk
            if limit is not None:
                # Whole chunks past the limit issue nothing: stop the loop there.
                chunks = jnp.clip(
                    pl.cdiv(limit - self.half_pages, self.rest_chunk), 0, chunks
                )
            body = partial(self._load_chunk, page_slot, slot, limit)
            lax.fori_loop(0, chunks, body, None)

    def _load_chunk(self, page_slot, slot, limit, chunk, _):
        first = self.half_pages + chunk * self.rest_chunk
        for j in range(self.rest_chunk):
            self.load_page(first + j, page_slot, slot, limit)

    def wait_keys(self, slot, pages=None):
        """Wait for a K slot's pages: the whole tile, or (skip_pages) its first
        `pages` pages, as power-of-two page runs whose bytes sum to them (a DMA
        semaphore counts bytes, not copies)."""
        src = self.keys.at[slot]
        if pages is None:
            pltpu.make_async_copy(src, src, self.read_sem.at[slot]).wait()
            return
        rows = self.page_rows
        run = 1 << max(self.tile_pages - 1, 0).bit_length()
        while run:
            if run <= self.tile_pages:
                part = src.at[pl.ds(0, run * rows)]
                wait = pltpu.make_async_copy(part, part, self.read_sem.at[slot]).wait
                pl.when((pages & run) != 0)(wait)
            run //= 2

    def next_query(self, query):
        return next_query_tile(query, self.offsets, self.q_tile, self.end)

    def row_ids(self, query):
        last = self.tokens - 1
        return [jnp.minimum(query.start + i, last) for i in range(self.q_tile)]

    def row_lengths(self, query):
        rows = enumerate(self.row_ids(query))
        return [jnp.where(i < query.count, self.lengths[r], 0) for i, r in rows]

    def live_tiles(self, query):
        limit = reduce(jnp.maximum, self.row_lengths(query), jnp.int32(0))
        return pl.cdiv(jnp.minimum(limit, self.out.shape[1]), self.key_tile)

    def query_block(self, state):
        return _QueryBlock(self, state).run()

    def run(self):
        zero = jnp.int32(0)
        initial = [self.next_query(QueryTile(self.begin, zero, zero))]
        for _ in range(2):
            initial.append(self.next_query(initial[-1]))
        for slot in range(8):
            self.counts[slot] = zero
        if not self.skip_tail_padding:
            self.padding[...] = jnp.full(self.padding.shape, -jnp.inf, jnp.float32)
        self.copy_queries(initial[0], 0, zero=True)
        tiles = tuple(self.live_tiles(q) for q in initial)
        ready = jnp.int32(-1) if self.reuse_keys else zero
        state = (*initial, tiles, zero, zero, ready)
        lax.while_loop(lambda s: s[0].start < self.end, self.query_block, state)
        self.release_outputs(0)
        self.release_outputs(1)


class _QueryBlock:
    """One query tile's key tiles, with K prefetch for the following tiles."""

    def __init__(self, kernel, state):
        self.k = kernel
        self.query, self.following, self.lookahead, tile_counts, *rest = state
        self.step, self.tile_base, self.ready = rest
        self.tile_count, self.next_tiles, self.ahead_tiles = tile_counts
        self.total_tiles = self.tile_count + self.next_tiles + self.ahead_tiles
        self.q_slot = self.step & 1
        self.farthest = kernel.next_query(self.lookahead)
        self.far_tiles = kernel.live_tiles(self.farthest)
        # Page tables run three tiles ahead of the current tile, so with one
        # tile per group they reach into the group after the lookahead.
        self.table_tiles = self.total_tiles + self.far_tiles
        self.first_row = self.query.start - kernel.begin
        # skip_pages: each group's longest row, once per query block at the top of
        # the block (never inside a branch: every load / wait site reuses it).
        self.longest = None
        if kernel.skip_pages:
            groups = (self.query, self.following, self.lookahead, self.farthest)
            self.longest = [reduce(jnp.maximum, kernel.row_lengths(g)) for g in groups]

    def live_pages(self, future):
        """skip_pages: pages of future tile `future` up to its group's longest
        row (every page of a tile the row passes), else None (load them all)."""
        k = self.k
        if not k.skip_pages:
            return None
        ends = (self.tile_count, self.tile_count + self.next_tiles, self.total_tiles)
        starts = _pick(future, ends, (0, *ends))
        live = _pick(future, ends, self.longest) - (future - starts) * k.key_tile
        pages = pl.cdiv(jnp.maximum(live, 0), k.page_size)
        return jnp.minimum(pages, k.tile_pages)

    def key_slot(self, tile):
        if self.k.reuse_keys:
            return 0
        return lax.rem(self.tile_base + tile, self.k.config.key_buffers)

    def page_slot(self, tile):
        return (self.tile_base + tile) & 3

    def output_slot(self, tile):
        return 2 * self.q_slot + (tile & 1)

    def publish(self, tile, wait=False):
        k, slot = self.k, self.output_slot(tile)
        src, sem = k.scores.at[slot], k.write_sem.at[slot]
        dst = k.out.at[:, pl.ds(tile * k.key_tile, k.key_tile)]
        dma_rows(src, dst, sem, self.query.count, wait, dst_start=self.first_row)
        if k.block:
            blocks = k.key_tile // k.block
            src, sem = k.maxima.at[slot], k.maxima_sem.at[slot]
            dst = k.maxima_out.at[:, pl.ds(tile * blocks, blocks)]
            dma_rows(src, dst, sem, self.query.count, wait, dst_start=self.first_row)

    def owner(self, future):
        """Request row and local tile of a future tile."""
        ends = (self.tile_count, self.tile_count + self.next_tiles, self.total_tiles)
        groups = (self.query, self.following, self.lookahead, self.farthest)
        row = _pick(future, ends, [g.page_row for g in groups])
        return row, future - _pick(future, ends, (0, *ends))

    def load_table(self, future, wait=False):
        k = self.k
        row, tile = self.owner(future)
        slot = self.page_slot(future)
        dst = k.pages.at[pl.ds(slot * k.page_count, k.page_count)]
        dma = pltpu.make_async_copy(k.table.at[row, tile], dst, k.page_sem.at[slot])
        (dma.wait if wait else dma.start)()

    def fill_keys(self):
        # A complete K tile stays resident across query groups of one request.
        self.k.load_pages(0, self.k.tile_pages, self.page_slot(0), 0)
        self.k.wait_keys(0)

    def prefill(self, i):
        page_slot, key_slot = self.page_slot(i), self.key_slot(i)
        self.load_table(i, wait=True)
        limit = self.live_pages(i)
        self.k.load_pages(0, self.k.half_pages, page_slot, key_slot, limit)
        self.k.load_rest(page_slot, key_slot, limit)

    def key_rows(self, tile, part, field, count):
        """`count` fields from `field` of 128-record part `part` of the tile.

        A page of P parts holds field f of part h at row f * P + h, so a
        part's fields are a sublane-strided load and need no relayout.
        """
        k = self.k
        parts = k.page_size // TOKENS_PER_ROW
        page, part = divmod(part, parts)
        start = page * k.page_rows + field * parts + part
        rows = pl.ds(start, count, None if parts == 1 else parts)
        return k.keys[self.key_slot(tile), rows]

    def qk(self, tile, fragment):
        k = self.k
        per_fragment = k.mxu_size // TOKENS_PER_ROW
        pages = range(fragment * per_fragment, (fragment + 1) * per_fragment)
        rows = [self.key_rows(tile, p, 0, k.key_words) for p in pages]
        rhs = jnp.concatenate([pltpu.bitcast(r, k.q.dtype) for r in rows], axis=1)
        logits = lax.dot(self.lhs, rhs, preferred_element_type=jnp.float32)
        return jnp.maximum(logits.astype(jnp.bfloat16), jnp.bfloat16(0))

    def store(self, tile, fragment, values, remaining):
        k = self.k
        for offset in range(0, k.mxu_size, TOKENS_PER_ROW):
            local_page = (fragment * k.mxu_size + offset) // TOKENS_PER_ROW
            page = local_page // (k.page_size // TOKENS_PER_ROW)
            valid = (k.page_record(page, self.page_slot(tile)) & 1) != 0
            scale = self.key_rows(tile, local_page, k.key_words, 1)
            scale = lax.bitcast_convert_type(scale, jnp.float32)
            scaled = values[:, offset : offset + TOKENS_PER_ROW] * scale
            column = local_page * TOKENS_PER_ROW
            bound = jnp.where(valid, column, jnp.iinfo(jnp.int32).max)
            scaled = jnp.where(remaining > bound, scaled, -jnp.inf)
            k.scores[self.output_slot(tile), :, pl.ds(column, TOKENS_PER_ROW)] = scaled
            if k.block and k.fold:
                self.fold_maxima(tile, local_page, scaled)
            elif k.block:
                window = pl.ds(column // k.block, TOKENS_PER_ROW // k.block)
                maxima = _block_maxima(scaled, k.block)
                k.maxima[self.output_slot(tile), :, window] = maxima

    def fold_maxima(self, tile, local_page, scaled):
        """Select a part's maxima into its lanes of the group's maxima vreg.

        A group of `block` parts fills one full-width maxima store, instead of
        one narrow store at a lane offset per part.
        """
        k = self.k
        chunk, lanes = local_page % k.block, TOKENS_PER_ROW // k.block
        maxima = _block_maxima_lanes(scaled, k.block)
        if chunk:
            group = lax.broadcasted_iota(jnp.int32, maxima.shape, 1) // lanes
            maxima = jnp.where(group == chunk, maxima, self.maxima_group)
        self.maxima_group = maxima
        if chunk == k.block - 1:
            self.flush_maxima(tile, local_page + 1)

    def flush_maxima(self, tile, parts):
        """Store the maxima of the group holding the first `parts` parts."""
        k = self.k
        lanes = TOKENS_PER_ROW // k.block
        first = (parts - 1) // k.block * k.block
        window = pl.ds(first * lanes, (parts - first) * lanes)
        values = self.maxima_group[:, : (parts - first) * lanes]
        k.maxima[self.output_slot(tile), :, window] = values
        self.maxima_group = None

    def emit_tile(self, tile, prefetch, count, end):
        """Score the first `count` fragments of `tile`; the rest are -inf.

        Fragments drain toward `end` (None: the run stays open past the tile).
        """
        k = self.k
        metadata, following = self.page_slot(tile + 2), self.key_slot(tile + 2)
        limit = None
        if prefetch:
            self.load_table(tile + 2, wait=True)
            if k.skip_pages:
                limit = self.live_pages(tile + 2)
        base = tile * k.key_tile + jnp.arange(TOKENS_PER_ROW)
        remaining = jnp.maximum(self.lengths_vector, 0)[:, None] - base[None, :]
        pending, depth = {}, k.config.issue_depth
        self.maxima_group = None
        # Half tiles interleave only the first half of the next tile's
        # pages and drop the issue-only stages; the rest follow in a loop.
        split = count < k.fragments
        inline_pages = k.half_pages if split else k.tile_pages
        stages = count + depth if split else max(count + depth, k.fragments)
        page_size = k.page_size
        for stage in range(stages):
            first = min(pl.cdiv(stage * k.mxu_size, page_size), inline_pages)
            last = min(pl.cdiv((stage + 1) * k.mxu_size, page_size), inline_pages)
            middle = (first + last + 1) // 2
            if prefetch:
                k.load_pages(first, middle, metadata, following, limit)
            if stage < count:
                pending[stage] = self.qk(tile, stage)
            if depth <= stage < count + depth:
                fragment = stage - depth
                mxu = k.on_mxu(fragment, end)
                products = pending.pop(fragment)
                values = reduce_heads(
                    products, *self.reduction, sublanes=k.sublanes, use_mxu=mxu
                )
                self.store(tile, fragment, values, remaining)
            if prefetch:
                k.load_pages(middle, last, metadata, following, limit)
        if self.maxima_group is not None:
            self.flush_maxima(tile, count * k.mxu_size // TOKENS_PER_ROW)
        if split:
            start, width = count * k.mxu_size, k.key_tile - count * k.mxu_size
            fill = jnp.full((k.q_tile, width), -jnp.inf, jnp.float32)
            k.scores[self.output_slot(tile), :, pl.ds(start, width)] = fill
            if k.block:
                blocks = width // k.block
                window = pl.ds(start // k.block, blocks)
                k.maxima[self.output_slot(tile), :, window] = fill[:, :blocks]
            if prefetch:
                k.load_rest(metadata, following, limit)

    def score_tile(self, tile, prefetch):
        # Every tile takes the masked path: the extra selects are free next
        # to the MXU/VPOP bound, and one emit family halves code.
        k = self.k
        if k.path_tile:
            self.score_anchored(tile, prefetch)
        elif k.half >= k.fragments:
            self.emit_tile(tile, prefetch, k.fragments, k.fragments)
        else:
            short = self.maximum_length - tile * k.key_tile <= k.half * k.mxu_size
            emit = partial(self.emit_tile, tile, prefetch)
            lax.cond(
                short,
                partial(emit, k.half, k.half),
                partial(emit, k.fragments, k.fragments),
            )

    def score_anchored(self, tile, prefetch):
        """`score_tile` on tiles dividing the path tile (IDX_SCORER_V382).

        Only the tile ending the path tile's scored run (its half when the
        rows end there, else all of it) drains; every other fragment keeps the
        steady every-fourth MXU pattern, as in the path tile itself.
        """
        k = self.k
        emit = partial(self.emit_tile, tile, prefetch)
        base = lax.div(tile, jnp.int32(k.path_tile // k.key_tile)) * k.path_tile
        half_run = self.maximum_length - base <= k.path_half
        run = jnp.where(half_run, k.path_half, k.path_tile)
        closes = base + run == (tile + 1) * k.key_tile

        def scored(count):
            fragments = range(count)
            if all(k.on_mxu(f, k.fragments) == k.on_mxu(f, None) for f in fragments):
                return partial(emit, count, None)
            closing = partial(emit, count, k.fragments)
            return lambda: lax.cond(closes, closing, partial(emit, count, None))

        if k.half >= k.fragments:
            scored(k.fragments)()
        else:
            short = self.maximum_length - tile * k.key_tile <= k.half * k.mxu_size
            lax.cond(short, scored(k.half), scored(k.fragments))

    def step_tile(self, tile, _):
        # Four slots retain the current mask while prefetching metadata
        # one tile ahead of the two-tile K prefetch.
        pl.when(tile + 3 < self.table_tiles)(partial(self.load_table, tile + 3))
        if not self.k.reuse_keys:
            self.k.wait_keys(self.key_slot(tile), self.live_pages(tile))
        pl.when(tile >= 2)(partial(self.publish, tile - 2, wait=True))
        # One branch per tile: a per-page predicate costs scalar issue
        # slots in every fragment stage.
        if self.k.reuse_keys:
            self.score_tile(tile, False)
        else:
            score = partial(self.score_tile, tile)
            prefetch = tile + 2 < self.total_tiles
            lax.cond(prefetch, partial(score, True), partial(score, False))
        self.publish(tile)

    def pad_tile(self, tile, _):
        # Unscored tiles copy from a constant -inf buffer, so their writes
        # need not wait for the scored tiles' writes to drain.
        k = self.k
        dst = k.out.at[:, pl.ds(tile * k.key_tile, k.key_tile)]
        sem = k.pad_sem.at[self.q_slot]
        dma_rows(k.padding, dst, sem, self.query.count, dst_start=self.first_row)
        if k.block:
            blocks = k.key_tile // k.block
            mdst = k.maxima_out.at[:, pl.ds(tile * blocks, blocks)]
            msem = k.maxima_pad_sem.at[self.q_slot]
            dma_rows(
                k.padding.at[:, pl.ds(0, blocks)],
                mdst,
                msem,
                self.query.count,
                dst_start=self.first_row,
            )

    def run(self):
        k, query, q_slot = self.k, self.query, self.q_slot
        k.copy_queries(self.following, 1 - q_slot, zero=True)
        self.lengths_vector = jnp.stack(k.row_lengths(query))
        self.maximum_length = reduce(jnp.maximum, k.row_lengths(query))
        # The previous query already prefetched up to three tiles from these
        # three groups. Fill the newly visible part of the farthest group.
        for i in range(3):
            newly = (self.step == 0) | (i >= self.total_tiles)
            pl.when(newly & (i < self.table_tiles))(partial(self.load_table, i))
        k.release_outputs(q_slot)
        scored = self.tile_count > 0
        if k.reuse_keys:
            pl.when(scored)(partial(self.load_table, 0, wait=True))
            # In this mode ready identifies the retained tile's request owner.
            pl.when(scored & (self.ready != query.page_row))(self.fill_keys)
        else:
            for i in range(2):
                needed = (i >= self.ready) & (i < self.total_tiles)
                pl.when(needed)(partial(self.prefill, i))
        k.copy_queries(query, q_slot, wait=True)
        rows = k.row_ids(query)
        weight = jnp.concatenate([k.weights[r][:, None] for r in rows])
        selector = weighted_selector(k.selector, k.weights, rows, sublanes=k.sublanes)
        self.reduction = (head_order(weight, k.q_tile, k.sublanes), selector)
        queries = k.queries[pl.ds(q_slot * k.q_tile, k.q_tile)]
        queries = queries.reshape(k.q_tile * k.heads, k.dim)
        self.lhs = head_order(queries, k.q_tile, k.sublanes)
        if k.tiles == 1:
            pl.when(scored)(partial(self.step_tile, jnp.int32(0), None))
        else:
            lax.fori_loop(0, self.tile_count, self.step_tile, None)

        # The last two tiles' writes stay in flight until this slot pair
        # is reused; tile t publishes from score slot t & 1.
        for local in range(min(k.tiles, 2)):
            live = jnp.where(self.tile_count > local, query.count, 0)
            k.counts[2 * q_slot + local] = live
        if not k.skip_tail_padding:
            lax.fori_loop(self.tile_count, k.tiles, self.pad_tile, None)
            k.counts[6 + q_slot] = (k.tiles - self.tile_count) * query.count

        ready = jnp.minimum(2, self.next_tiles + self.ahead_tiles)
        if k.reuse_keys:
            ready = jnp.where(scored, query.page_row, self.ready)
        tiles = (self.next_tiles, self.ahead_tiles, self.far_tiles)
        step, base = self.step + 1, self.tile_base + self.tile_count
        return self.following, self.lookahead, self.farthest, tiles, step, base, ready


def _kernel(static, offsets, lengths, query_start, inputs, *refs):
    """Score query tiles against paged K; refs are the outputs, then scratch."""
    _DenseKernel((offsets, lengths, query_start), inputs, refs, *static).run()


@jax.jit(
    static_argnames=(
        "max_model_len",
        "query_size",
        "query_count",
        "reuse_keys",
        "skip_tail_padding",
        "block_maxima",
        "page_stride",
        "skip_past_pages",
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
    skip_tail_padding: bool = False,
    block_maxima: int = 0,
    page_stride: int | None = None,
    skip_past_pages: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Return FP32 scores for the query window (invalid positions default to -inf).

    Args:
        q: FP8 E4M3FN [T,32,128], in request order.
        kv_cache: Uint8 [pages,33,4,page_size] or word-row-padded int32 cache
            in fp8.pages format.
        weights: FP32 [T,32]; weighted BF16 products must be finite.
        context_lens: Int32 [T] visible index-key counts, zero for padding.
        block_table: Int32 [G,P] page IDs covering the requested output width.
        query_start_loc: Int32 [G+1], monotonic from 0 to T; repeats mean empty.
        max_model_len: Nonnegative output width in index keys.
        q_scale: FP32 [T,32] query scales; K scales reside inside each page.
        query_size: Static query-tile bound, normally speculative tokens+1.
        query_start: First query to read from the full input arrays and offsets.
        query_count: Output rows; defaults to the full query batch.
        reuse_keys: Keep a single complete K tile resident across query groups
            belonging to the same request. Multi-tile outputs retain prefetching.
        skip_tail_padding: Leave fully out-of-range key tiles unwritten when
            the consumer masks scores using the same context lengths.
        block_maxima: Also return FP32 [query rows, cdiv(max_model_len, b)]
            maxima of each row's `b`-key blocks of the scores, for a
            power-of-two `b` dividing 128; 0 returns the scores alone.
        page_stride: Word rows between consecutive physical index pages for
            padded int32 caches; None for tight uint8 caches.
        skip_past_pages: Load (and wait for) only the pages of each key tile
            up to its query group's longest row (SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES).
            Same scores: the skipped columns are past every row and masked to
            -inf either way. Ignored with reuse_keys.
    """
    tokens, heads, dim = q.shape
    tokens = tokens if query_count is None else query_count
    pages, _, page_size, rows_per_page, row_stride = cache_layout(
        kv_cache.shape, kv_cache.dtype, page_stride=page_stride, head_dim=dim
    )
    tile, config = paged_mqa_query_tile(query_size, heads), PACKED_FP8_MQA_CONFIG
    key_tile = paged_mqa_key_tile(max_model_len, page_size, config.key_tile)
    config = replace(
        config, query_tile=tile, key_tile=key_tile, issue_depth=_ISSUE_DEPTH
    )
    width = pl.cdiv(max_model_len, key_tile) * key_tile
    block = block_maxima
    if block and (block & (block - 1) or TOKENS_PER_ROW % block or block < 2):
        raise ValueError(
            f"Block maxima need a power-of-two block size dividing {TOKENS_PER_ROW}"
        )
    if tokens == 0 or width == 0:
        scores = jnp.empty((tokens, max_model_len), jnp.float32)
        if block:
            maxima = jnp.empty((tokens, pl.cdiv(max_model_len, block)), jnp.float32)
            return scores, maxima
        return scores
    info = cast(pltpu.TpuInfo, pltpu.get_tpu_info())
    resident = reuse_keys and width == config.key_tile
    v382_tile = _scorer_v382(
        tokens,
        max_model_len,
        block,
        resident,
        page_size,
        key_tile,
        info.mxu_column_size,
    )
    # Baseline key tile keys the head-sum paths of V382's smaller tiles.
    path_tile = key_tile if v382_tile else 0
    if v382_tile:
        config = replace(
            _V382_CONFIG,
            query_tile=tile,
            key_tile=v382_tile,
            issue_depth=_V382_ISSUE_DEPTH,
        )
        width = pl.cdiv(max_model_len, v382_tile) * v382_tile
    page_count = width // page_size
    tile_pages = config.key_tile // page_size
    page_ids = block_table[:, :page_count]
    pad = ((0, 0), (0, page_count - page_ids.shape[1]))
    page_ids = jnp.pad(page_ids, pad, constant_values=-1)
    table = _encode_page_table(page_ids, pages, row_stride)
    page_count = pl.cdiv(tile_pages, info.num_lanes) * info.num_lanes
    table = table.reshape(page_ids.shape[0], -1, tile_pages)
    table = jnp.pad(table, ((0, 0), (0, 0), (0, page_count - tile_pages)))
    dma, key_rows = pltpu.SemaphoreType.DMA, tile_pages * rows_per_page
    buffers = (
        pltpu.VMEM((2 * tile, heads, dim), q.dtype),
        pltpu.VMEM((config.key_buffers, key_rows, dim), jnp.int32),
        pltpu.VMEM((4, tile, config.key_tile), jnp.float32),
        pltpu.SMEM((8,), jnp.int32),
        pltpu.SMEM((4 * page_count,), jnp.int32),
    )
    sem_shapes: tuple[tuple[int, ...], ...] = (
        (config.key_buffers,),
        (4, tile),
        (2,),
        (4,),
    )
    if not skip_tail_padding:
        buffers += (pltpu.VMEM((tile, config.key_tile), jnp.float32),)
        sem_shapes += ((2,),)
        if block:
            sem_shapes += ((2,),)
    if block:
        buffers += (pltpu.VMEM((4, tile, config.key_tile // block), jnp.float32),)
        sem_shapes += ((4, tile),)
    scratch = (buffers, tuple(dma(s) for s in sem_shapes))
    hbm, vmem = (pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM))
    inputs = (q, weights * q_scale, kv_cache, table)
    reuse_keys = reuse_keys and width == config.key_tile
    kernel = partial(
        _kernel,
        (
            config,
            info,
            reuse_keys,
            skip_tail_padding,
            block,
            row_stride,
            path_tile,
            skip_past_pages,
        ),
    )
    out_shape: jax.ShapeDtypeStruct | tuple[jax.ShapeDtypeStruct, ...] = (
        jax.ShapeDtypeStruct((tokens, width), jnp.float32)
    )
    if block:
        out_shape = (
            out_shape,
            jax.ShapeDtypeStruct((tokens, width // block), jnp.float32),
        )
    result = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=((hbm, vmem, hbm, hbm),),
            out_specs=(hbm, hbm) if block else hbm,
            scratch_shapes=(scratch,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=info.vmem_capacity_bytes,
            disable_bounds_checks=True,
        ),
        name="fp8_paged_mqa_logits_dense",
    )(query_start_loc, context_lens, jnp.asarray(query_start, jnp.int32), inputs)
    if block:
        scores, maxima = result
        return scores[:, :max_model_len], maxima[:, : pl.cdiv(max_model_len, block)]
    return result[:, :max_model_len]
