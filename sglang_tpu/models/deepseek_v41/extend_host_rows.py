# SPDX-License-Identifier: Apache-2.0
"""Cheaper host build of a DeepSeek-V4.1 EXTEND forward's attention metadata.

Why: a continuing prefill chunk's init_forward_metadata ("stageb") is host
     time per extend that is flat in the context length: it is many eager torch
     ops over tables as wide as max_context_len, not work that grows with the
     request. In the busy phase it is exposed (the device
     idles while the extend's host prep runs), and every DP rank without prompt
     rows pays it too, building all-padding metadata.
How: three switches, each default off and each bitwise equal to the plain build
     (same host tensors: values, dtypes, shapes, key order; so the same uploads,
     the same packed views and the same compiled-program inputs):
       A. SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE: an extend's full page table and
          indexer page tables from a per-slot row cache. Each lookup reads the
          slot's req_to_token page starts (a NumPy strided view) and compares them
          with the cached starts; only columns whose start changed (the chunk's
          new pages, a new owner) are recomputed. The comparison, not an
          invalidation hook, keeps it exact: a cached value is a pure function of
          the start it was computed from, which is checked equal on every lookup.
       B. SGLANG_TPU_DSV41_EXTEND_HOST_ROWS: the extend's row fields (token rows,
          request-window SWA workspace table and moves, compressor rows) as NumPy
          twins of the torch functions: the same integer formulas.
       C. SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA: a row set that keeps no row (an
          all-padding DP peer's dummy extend, a zero-row decoder tail) gets its
          window table / moves and compressor rows from a memo: with no row, they
          are a function of the memo key only (validated per forward: no valid,
          no compressing row, all-zero cache slots); positions are not in them.
       D. SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR (spec steps, not extends): on a
          slot-table cache miss, a decode / verify / draft forward's full and
          indexer page tables and the draft ring's SWA table from per-slot
          mirrors shared by the draft and target backends; only the columns
          whose start changed, or that the gathered width added / dropped, are
          recomputed (same value check as A).
       F. SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR: an extend / mixed forward's own
          slot-table build from D's mirrors of kind "extend" (full width, kept
          apart from the spec mirrors' gathered widths).
       E. SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN (spec steps, with D): the
          slot-table cache reads a step's page starts once (NumPy) for its hit
          check and a miss; the second backend of a validation scope reuses
          the first's full_pages takes (D, ``share``); a draft miss with the
          same slots and ring width as a cached entry reuses that entry's
          individually uploaded ring SWA table (attention_backend).
Upload forms are unchanged by construction, so these add no compiled program.
Upstream PR or issue: none (host metadata of the DSV4.1 TPU attention backend).
Remove when: the extend metadata is built on the device (or natively) instead.
"""

from __future__ import annotations

import collections
import logging
import threading
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Mirrors of memory_pool / request_window constants (asserted in tests).
FULL_PAGE_TOKENS = 256
SWA_PAGE_TOKENS = 64
WINDOW_TOKENS = 128
RING_PAGES = 4
RESERVED_PAGES = 4
PAGE_MOVES = 3


# -----------------------------------------------------------------------------
# Switches and engagement lines
# -----------------------------------------------------------------------------


def slot_row_cache_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE)


def host_rows_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_ROWS)


def zero_tail_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES)


def idle_leaves_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES.get())


def slot_mirror_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR.get())


def extend_slot_mirror_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR)


def slot_draft_lean_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN.get())


def idle_extend_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA)


def _fast_on() -> bool:
    from sglang_tpu.envs import extend_host_fast_enabled

    return extend_host_fast_enabled()


STATS: Dict[str, int] = {
    "slot_rows": 0,  # rows served by the slot-row cache (A)
    "slot_rows_hit": 0,  # ... with every cached column still valid
    "slot_rows_patched": 0,  # ... with some columns recomputed (new pages)
    "slot_rows_miss": 0,  # ... built whole (new slot / shape)
    "slot_rows_patched_columns": 0,
    "host_rows": 0,  # NumPy twin calls (B)
    "idle_hit": 0,  # zero-row memo (C)
    "idle_miss": 0,
    "idle_bypass_rows": 0,  # C: a row set with rows (an extending rank's own)
    "idle_bypass_clone": 0,  # C: entry forms not copyable exactly, not memoised
    "leaves_hit": 0,  # all-padding extend leaves memo (IDLE_EXTEND_LEAVES)
    "leaves_miss": 0,
    "leaves_stale": 0,  # same key, the slots' page starts changed
    "leaves_bypass_rows": 0,  # the extend has rows or cache slots (not a peer)
    "leaves_bypass_table": 0,  # no host req_to_token view
    "tail_hit": 0,  # zero-row decoder tail memo (ZERO_TAIL_LEAVES)
    "tail_miss": 0,
    "tail_written": 0,  # a stored leaf was written in place: rebuilt
    "leaves_written": 0,  # a stored leaf was written in place: rebuilt
    "leaves_same_positions": 0,  # hits that reused the last positions upload
    # D. spec slot-table mirrors (SLOT_TABLE_MIRROR), per lookup / distinct slot:
    "mirror_lookups": 0,  # misses served from the mirrors
    "mirror_rows_hit": 0,  # slots whose mirrored columns all still held
    "mirror_rows_patched": 0,  # slots with some columns recomputed
    "mirror_rows_new": 0,  # slots seen for the first time
    "mirror_columns": 0,  # columns recomputed (changed, added or dropped)
    "mirror_width_moves": 0,  # slots whose gathered width moved
    "mirror_scope_skips": 0,  # lookups validated earlier in the same step
    "mirror_fallback": 0,  # left to the plain build (table / slot / shape)
    "mirror_thread_fallback": 0,  # called off the mirror's owner thread
    # SLOT_TABLE_REVALIDATE_MEMO: cache lookups whose page-start check reused
    # the same step's earlier validation.
    "memo_skips": 0,
    # SLOT_TABLE_DRAFT_LEAN: cache lookups whose page starts came from one NumPy
    # read (hit checks decided on it, and misses), lookups left to the plain
    # read, and draft ring tables reused from a cached entry / built.
    "lean_reads": 0,
    "lean_checks": 0,
    "lean_fallback": 0,
    "lean_ring_reused": 0,
    "lean_ring_built": 0,
    "lean_shared": 0,  # mirror lookups that reused the scope's full_pages takes
    # EXTEND_SLOT_MIRROR: extend / mixed forward builds served from the extend
    # mirrors, and left to the slot-row cache / plain build.
    "extend_mirror_builds": 0,
    "extend_mirror_fallback": 0,
}
_LOGGED: set = set()


def _engaged(site: str, **fields) -> None:
    """One engagement line per site and process."""
    first = site not in _LOGGED
    if first:
        _LOGGED.add(site)
    fields.pop("total", None)
    if first:
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        logger.info("[dsv41] site=%s used=True %s", site, extra)


def reset_for_tests() -> None:
    _SLOT_ROWS.clear()
    _MIRRORS.clear()
    _TAILS.clear()
    _LEAVES.clear()
    _IDLE_MEMO.clear()
    _LOGGED.clear()
    for k in STATS:
        STATS[k] = 0


def _t(a: np.ndarray) -> torch.Tensor:
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    t = torch.from_numpy(a)
    if t.numel() == 0:
        # NumPy gives empty arrays zero strides; torch builds them contiguous.
        return t.new_empty(t.shape)
    return t


# -----------------------------------------------------------------------------
# A. Per-slot full / indexer page rows
# -----------------------------------------------------------------------------


class _SlotRow:
    """One slot's cached page row: the req_to_token starts it was computed from
    (int, the table's dtype), the full page ids (int64) and per indexer ratio
    the expanded int32 page ids, all for the first ``len(starts)`` columns."""

    __slots__ = ("starts", "full", "index")

    def __init__(self, starts, full, index):
        self.starts = starts
        self.full = full
        self.index = index


# (table identity, slot, gathered columns, ratios) -> _SlotRow, LRU.
_SLOT_ROWS: collections.OrderedDict[tuple, _SlotRow] = collections.OrderedDict()
_SLOT_ROWS_CAPACITY = 128


def _blocks_per_page(ratio: int, page_records: int) -> int:
    slots_per_page = FULL_PAGE_TOKENS // ratio
    assert slots_per_page % page_records == 0
    return slots_per_page // page_records


def _index_values(full: np.ndarray, blocks: int) -> np.ndarray:
    """expand_index_page_table of full_pages.to(int32), column-local:
    [n] -> [n * blocks] int32."""
    as32 = full.astype(np.int32)
    if blocks == 1:
        return as32
    base = as32.astype(np.int64)[:, None] * blocks + np.arange(blocks, dtype=np.int64)
    return base.reshape(-1).astype(np.int32)


def table_view(req_to_token: torch.Tensor) -> Optional[np.ndarray]:
    """A NumPy view of a host integer req_to_token, else None (the plain build)."""
    if req_to_token.device.type != "cpu" or req_to_token.dim() != 2:
        return None
    try:
        table = req_to_token.numpy()
    except (RuntimeError, TypeError):
        return None
    if table.dtype.kind not in "iu":
        return None
    return table


def slot_page_rows(
    table: np.ndarray,
    req_to_token: torch.Tensor,
    slots: Sequence[int],
    *,
    gathered: int,
    columns: int,
    ratios: Sequence[int],
    page_records: int,
) -> Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
    """(full_pages [B, columns] int64, {ratio: index_pages [B, columns * blocks]
    int32}) equal to build_slot_tables' (_full_page_table padded to ``columns``,
    then _index_pages of the padded table), or None to leave it to the plain build.

    The scheduler's thread only (as slot_mirror_tables): the row cache is unlocked
    module state, so any other thread takes the plain build without touching it."""
    if threading.current_thread() is not threading.main_thread():
        return None
    rows = table.shape[0]
    stop = gathered * FULL_PAGE_TOKENS
    blocks = {r: _blocks_per_page(r, page_records) for r in ratios}
    key0 = (
        req_to_token.data_ptr(),
        tuple(req_to_token.shape),
        table.dtype.str,
        gathered,
        tuple(ratios),
        page_records,
    )
    bs = len(slots)
    full = np.zeros((bs, columns), dtype=np.int64)
    index = {}
    for r, b in blocks.items():
        # Padded columns hold page 0: its expansion (0 * b + lane), broadcast
        # from a cached row.
        index[r] = np.empty((bs, columns * b), dtype=np.int32)
        index[r][:] = _pad_row(columns, b)
    seen: Dict[int, _SlotRow] = {}
    for i, slot in enumerate(slots):
        if not 0 <= slot < rows:
            return None  # the torch gather wraps / raises: leave it to it
        entry = seen.get(slot)
        if entry is None:
            entry = _slot_row(table, key0, slot, stop, blocks)
            seen[slot] = entry
        n = entry.starts.shape[0]
        full[i, :n] = entry.full
        for r, b in blocks.items():
            index[r][i, : n * b] = entry.index[r]
    STATS["slot_rows"] += bs
    _engaged(
        "extend_slot_row_cache",
        total=STATS["slot_rows"],
        rows=STATS["slot_rows"],
        hit=STATS["slot_rows_hit"],
        patched=STATS["slot_rows_patched"],
        miss=STATS["slot_rows_miss"],
        patched_columns=STATS["slot_rows_patched_columns"],
    )
    return _t(full), {r: _t(v) for r, v in index.items()}


_PAD_ROWS: Dict[tuple, np.ndarray] = {}


def _pad_row(columns: int, blocks: int) -> np.ndarray:
    """The indexer row of an all-null-page table row (read only)."""
    row = _PAD_ROWS.get((columns, blocks))
    if row is None:
        row = _PAD_ROWS[(columns, blocks)] = np.tile(
            np.arange(blocks, dtype=np.int32), columns
        )
        row.flags.writeable = False
    return row


def _slot_row(table, key0, slot, stop, blocks) -> _SlotRow:
    cur = table[slot, :stop:FULL_PAGE_TOKENS]
    key = key0 + (slot,)
    entry = _SLOT_ROWS.get(key)
    if entry is not None and entry.starts.shape == cur.shape:
        changed = np.flatnonzero(entry.starts != cur)
        _SLOT_ROWS.move_to_end(key)
        if changed.size == 0:
            STATS["slot_rows_hit"] += 1
            return entry
        # New pages of this slot's request (or a new owner): only those columns.
        # Fresh arrays, never written in place: a previous forward's tables may
        # still be read by an asynchronous upload.
        starts = entry.starts.copy()
        starts[changed] = cur[changed]
        full = entry.full.copy()
        full[changed] = cur[changed].astype(np.int64) // FULL_PAGE_TOKENS
        index = {}
        for r, b in blocks.items():
            values = entry.index[r].copy()
            cols = (changed[:, None] * b + np.arange(b)).reshape(-1)
            values[cols] = _index_values(full[changed], b)
            index[r] = values
        entry = _SlotRow(starts, full, index)
        _SLOT_ROWS[key] = entry
        STATS["slot_rows_patched"] += 1
        STATS["slot_rows_patched_columns"] += int(changed.size)
        return entry
    starts = cur.copy()
    full = starts.astype(np.int64) // FULL_PAGE_TOKENS
    entry = _SlotRow(
        starts, full, {r: _index_values(full, b) for r, b in blocks.items()}
    )
    _SLOT_ROWS[key] = entry
    if len(_SLOT_ROWS) > _SLOT_ROWS_CAPACITY:
        _SLOT_ROWS.popitem(last=False)
    STATS["slot_rows_miss"] += 1
    return entry


# -----------------------------------------------------------------------------
# B. NumPy twins of the row builders
# -----------------------------------------------------------------------------


_LANE_WINDOW = np.arange(WINDOW_TOKENS, dtype=np.int64)[None, :]
_LANE_WINDOW.flags.writeable = False
_LANE_MOVES = np.arange(PAGE_MOVES, dtype=np.int64)[None, :]
_LANE_MOVES.flags.writeable = False


def _np(t: torch.Tensor) -> np.ndarray:
    if t.device.type == "cpu" and not t.requires_grad:
        return t.numpy()
    return t.detach().cpu().numpy()


def _count_host_rows() -> None:
    STATS["host_rows"] += 1
    _engaged("extend_host_rows", total=STATS["host_rows"], calls=STATS["host_rows"])


def token_rows(
    counts: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
    num_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """attention_backend._token_rows."""
    _count_host_rows()
    c = _np(counts).astype(np.int64)
    loc = _np(out_cache_loc)
    slots = _np(req_pool_indices)
    bs = c.shape[0]
    real = int(c.sum())
    rows = np.full(num_tokens, -1, dtype=np.int64)
    rows[:real] = np.repeat(np.arange(bs, dtype=np.int64), c)
    valid = (rows >= 0) & (loc > 0)
    rows[~valid] = -1
    req = slots[np.maximum(rows, 0)]
    req = np.where(valid, req, np.zeros((), dtype=req.dtype))
    return _t(rows), _t(valid), _t(req)


def low_ratio_rows(
    *,
    ratio: int,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """attention_backend._low_ratio_rows (core _low_ratio_compression_metadata)."""
    _count_host_rows()
    # positions + 1 keeps the positions' dtype (torch and NumPy alike), as do
    # the lengths; out_loc is int64 (the core casts the slots first).
    seq = _np(positions) + 1
    loc = _np(out_cache_loc)
    if loc.dtype != np.int64:
        loc = loc.astype(np.int64)
    n = loc.shape[0]
    if _fast_on():
        if ratio == 1:
            mask = _np(compress_valid)
            out_loc = np.where(mask, loc, np.int64(-1))
            lengths = np.where(_np(valid), seq, np.zeros((), dtype=seq.dtype))
        else:
            mask = _np(compress_valid) & ((seq[:n] % ratio) == 0)
            out_loc = np.where(mask, loc // ratio, np.int64(-1))
            lengths = np.where(_np(valid), seq // ratio, np.zeros((), dtype=seq.dtype))
        return _t(out_loc), _t(lengths)
    completes = seq[:n] % ratio == 0
    out_loc = np.where(completes, loc // ratio, np.int64(-1))
    out_loc = np.where(_np(compress_valid), out_loc, np.int64(-1))
    lengths = np.where(_np(valid), seq // ratio, np.zeros((), dtype=seq.dtype))
    return _t(out_loc), _t(lengths)


def _assign_workspace_pages(first, counts, columns, base_page, capacity_pages):
    """request_window._assign_workspace_pages."""
    pages = np.zeros((first.shape[0], columns), dtype=np.int32)
    used = 0
    for b in range(first.shape[0]):
        start, count = int(first[b]), int(counts[b])
        if not count:
            continue
        low = max(start - WINDOW_TOKENS, 0) // SWA_PAGE_TOKENS
        high = (start + count - 1) // SWA_PAGE_TOKENS
        if high >= columns:
            raise RuntimeError(f"position {start + count - 1} is past the SWA table")
        width = high - low + 1
        # int64 then a wrapping cast, as torch.arange(..., dtype=int32) wraps.
        pages[b, low : high + 1] = np.arange(
            base_page + used, base_page + used + width, dtype=np.int64
        ).astype(np.int32)
        used += width
    if used > capacity_pages:
        raise RuntimeError(
            f"the SWA request-window workspace holds {capacity_pages} pages, this "
            f"extend needs {used}; it is sized from --chunked-prefill-size"
        )
    return pages


def _ring_rows(slots, positions):
    page = (
        RESERVED_PAGES + slots * RING_PAGES + positions // SWA_PAGE_TOKENS % RING_PAGES
    )
    return page * SWA_PAGE_TOKENS + positions % SWA_PAGE_TOKENS


def _live_plan_rows_np(
    live: np.ndarray, requests: Optional[int], rw
) -> Optional[np.ndarray]:
    """Pure-NumPy twin of ``request_window.live_plan_rows`` (exact same stable
    (live, rest) partition and engagement log, zero torch round-trip)."""
    bs = live.shape[0]
    if requests is None or requests >= bs:
        return None
    if bs not in rw._LOGGED_TRIM:
        rw._LOGGED_TRIM.add(bs)
        rw.logger.info(
            "DSV4.1 SWA plan trim: on, %d -> %d request rows, %d -> %d window "
            "records per layer publish",
            bs,
            requests,
            2 * bs * WINDOW_TOKENS,
            2 * requests * WINDOW_TOKENS,
        )
    live_idx = np.flatnonzero(live)
    if live_idx.shape[0] >= requests:
        return live_idx[:requests].astype(np.int64, copy=False)
    rest_idx = np.flatnonzero(~live)
    return np.concatenate([live_idx, rest_idx[: requests - live_idx.shape[0]]]).astype(
        np.int64, copy=False
    )


def extend_window_pages(
    *,
    slots: torch.Tensor,
    first: np.ndarray,
    counts: np.ndarray,
    minimum: torch.Tensor,
    columns: int,
    base_page: int,
    capacity_pages: int,
    requests: Optional[int],
    page_moves: bool,
):
    """request_window.extend_window_pages (WindowPageMoves under page moves)."""
    from sglang_tpu.models.deepseek_v41 import request_window as rw

    s = _np(slots)
    if s.dtype != np.int64:
        s = s.astype(np.int64)
    mn = _np(minimum)
    if mn.dtype != np.int64:
        mn = mn.astype(np.int64)
    first = np.asarray(first, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    pages = _assign_workspace_pages(first, counts, columns, base_page, capacity_pages)
    bs = s.shape[0]
    fast = _fast_on()
    if fast and bs <= 8:
        first_of_slot = np.ones(bs, dtype=bool)
        if bs > 1:
            seen_slots: set = set()
            for idx_b, sv in enumerate(s.tolist()):
                if sv in seen_slots:
                    first_of_slot[idx_b] = False
                else:
                    seen_slots.add(sv)
    else:
        first_of_slot = np.ones(bs, dtype=bool)
        if bs > 1:
            order = np.argsort(s, kind="stable")
            sorted_slots = s[order]
            repeat = np.zeros(bs, dtype=bool)
            repeat[1:] = sorted_slots[1:] == sorted_slots[:-1]
            first_of_slot[order] = ~repeat
    live = (counts > 0) & (s != 0) & first_of_slot
    if fast:
        keep = _live_plan_rows_np(live, requests, rw)
    else:
        # The plan trim keeps its own engagement line and int32 partition: call it.
        keep_t = rw.live_plan_rows(torch.from_numpy(live), requests)
        keep = None if keep_t is None else keep_t.numpy().astype(np.int64)
    if page_moves:
        moves = _window_page_moves(pages, s, first, counts, live, keep)
        return _t(pages), rw.WindowPageMoves(*(_t(m) for m in moves))
    lane = _LANE_WINDOW
    live2 = live[:, None]
    slot = s[:, None]
    history = first[:, None] - WINDOW_TOKENS + lane
    history_ok = live2 & (history >= 0) & (history >= mn[:, None])
    safe = np.maximum(history, 0)
    page = np.take_along_axis(
        pages, np.minimum(safe // SWA_PAGE_TOKENS, columns - 1), axis=1
    ).astype(np.int64)
    history_dst = np.where(
        history_ok, page * SWA_PAGE_TOKENS + safe % SWA_PAGE_TOKENS, -1
    )
    history_src = np.where(history_ok, _ring_rows(slot, safe), 0)
    kept = (first + counts)[:, None] - WINDOW_TOKENS + lane
    kept_ok = live2 & (kept >= first[:, None])
    row_start = (np.cumsum(counts) - counts)[:, None]
    commit_token = np.where(kept_ok, row_start + kept - first[:, None], 0)
    commit_dst = np.where(kept_ok, _ring_rows(slot, np.maximum(kept, 0)), -1)
    if keep is not None:
        history_src, history_dst, commit_token, commit_dst = (
            t[keep] for t in (history_src, history_dst, commit_token, commit_dst)
        )
    # The int64 rows are views of their [R, 128] build, as the torch plan's
    # reshape(-1) gives (the same tensor form when uploaded as is).
    plan = rw.WindowPlan(
        history_src=_t(history_src).reshape(-1),
        history_dst=_t(history_dst.reshape(-1).astype(np.int32)),
        commit_token=_t(commit_token).reshape(-1),
        commit_dst=_t(commit_dst.reshape(-1).astype(np.int32)),
    )
    return _t(pages), plan


def _window_page_moves(pages, slots, first, counts, live, keep):
    """request_window.window_page_moves."""
    columns = pages.shape[1]
    lane = _LANE_MOVES
    live2 = live[:, None]

    def ring_page(column):
        return RESERVED_PAGES + slots[:, None] * RING_PAGES + column % RING_PAGES

    def workspace_page(column):
        return np.take_along_axis(
            pages, np.clip(column, 0, columns - 1), axis=1
        ).astype(np.int64)

    low = np.maximum(first - WINDOW_TOKENS, 0)
    column = (low // SWA_PAGE_TOKENS)[:, None] + lane
    history_ok = (
        live2
        & (low < first)[:, None]
        & (column <= ((first - 1) // SWA_PAGE_TOKENS)[:, None])
    )
    history_src = np.where(history_ok, ring_page(column), -1)
    history_dst = np.where(history_ok, workspace_page(column), -1)
    end = first + counts
    low = np.maximum(first, end - WINDOW_TOKENS)
    column = (low // SWA_PAGE_TOKENS)[:, None] + lane
    commit_ok = (
        live2
        & (counts > 0)[:, None]
        & (column <= ((end - 1) // SWA_PAGE_TOKENS)[:, None])
    )
    commit_src = np.where(commit_ok, workspace_page(column), -1)
    commit_dst = np.where(commit_ok, ring_page(column), -1)
    moves = (history_src, history_dst, commit_src, commit_dst)
    if keep is not None:
        moves = tuple(m[keep] for m in moves)
    return tuple(m.astype(np.int32).reshape(-1) for m in moves)


def window_swa_table(
    *,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
    minimum: torch.Tensor,
    columns: int,
    window,
    page_moves: bool,
):
    """attention_backend._window_swa_table's extend branch (the workspace table),
    for a forward that does not attend the ring."""
    _count_host_rows()
    qsl = _np(query_start_loc).astype(np.int64)
    pos = _np(positions).astype(np.int64)
    counts = qsl[1:] - qsl[:-1]
    last = max(pos.shape[0] - 1, 0)
    first = np.where(counts > 0, pos[np.minimum(qsl[:-1], last)], 0)
    return extend_window_pages(
        slots=req_pool_indices,
        first=first,
        counts=counts,
        minimum=minimum,
        columns=columns,
        base_page=int(window.workspace_first_page),
        capacity_pages=int(window.workspace_pages),
        requests=getattr(window, "plan_requests", None),
        page_moves=page_moves,
    )


# -----------------------------------------------------------------------------
# C. Zero-row memo
# -----------------------------------------------------------------------------

# key -> {"window": (host swa_pages, host plan) or None, "low": {ratio: (out_loc,
# lengths)}}; host tensors only read (cloned before each use).
_IDLE_MEMO: collections.OrderedDict[tuple, dict] = collections.OrderedDict()
_IDLE_MEMO_CAPACITY = 32


def zero_rows(
    *,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
    query_start_loc: torch.Tensor,
    out_cache_loc: torch.Tensor,
) -> bool:
    """A row set with no row: no valid or compressing token, no request rows and
    all-zero cache slots (the dummy extend's and a zero-row tail's), so its window
    and compressor fields do not depend on the positions."""
    return not (
        bool(valid.any())
        or bool(compress_valid.any())
        or bool(query_start_loc.any())
        or bool(out_cache_loc.any())
    )


def idle_get(key: tuple) -> Optional[dict]:
    entry = _IDLE_MEMO.get(key)
    if entry is None:
        STATS["idle_miss"] += 1
        return None
    _IDLE_MEMO.move_to_end(key)
    STATS["idle_hit"] += 1
    _engaged(
        "idle_extend_metadata",
        total=STATS["idle_hit"],
        hit=STATS["idle_hit"],
        miss=STATS["idle_miss"],
        bypass_rows=STATS["idle_bypass_rows"],
        bypass_clone=STATS["idle_bypass_clone"],
    )
    return _clone(entry)


def idle_put(key: tuple, entry: dict) -> None:
    """Memo ``entry`` (a copy) unless a tensor's form could not be copied
    exactly (a view of a non-dense base, or bases shared between tensors)."""
    if not _clonable(entry, set()):
        STATS["idle_bypass_clone"] += 1
        return
    _IDLE_MEMO[key] = _clone(entry)
    if len(_IDLE_MEMO) > _IDLE_MEMO_CAPACITY:
        _IDLE_MEMO.popitem(last=False)


def _clonable(x, bases: set) -> bool:
    if isinstance(x, torch.Tensor):
        base = x._base if x._base is not None else x
        if id(base) in bases:
            return False
        bases.add(id(base))
        if x._base is not None and not (
            base.is_contiguous()
            and base.storage_offset() == 0
            and base.untyped_storage().nbytes() == base.numel() * base.element_size()
        ):
            return False
        return True
    if isinstance(x, dict):
        return all(_clonable(v, bases) for v in x.values())
    if isinstance(x, tuple):
        return all(_clonable(v, bases) for v in x)
    return True


def _clone(x):
    if isinstance(x, torch.Tensor):
        if x._base is not None:
            # Keep a view a view (of a copy of its base): the same tensor form.
            return x._base.clone().as_strided(x.shape, x.stride(), x.storage_offset())
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    if isinstance(x, tuple):
        values = [_clone(v) for v in x]
        return type(x)(*values) if hasattr(x, "_fields") else tuple(values)
    return x


_REASONS = {
    "bypass_rows": "idle_bypass_rows",
    "leaves_rows": "leaves_bypass_rows",
    "leaves_table": "leaves_bypass_table",
}


def count_idle(reason: str) -> None:
    """Count why a forward did not use the zero-row / leaves memos."""
    STATS[_REASONS[reason]] += 1


# -----------------------------------------------------------------------------
# All-padding extend leaves (SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES)
# -----------------------------------------------------------------------------

# key -> (page-start bytes of the slots, (template metadata, upload capture)).
_LEAVES: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()
# Per process (rank): a rank's all-padding keys number 5-6 per run (one per
# token bucket and decoder bucket).
# Each entry holds device leaves (~8 MiB at B 64: the [B, 16384] SWA table and the
# page / indexer tables), freed on eviction.
_LEAVES_CAPACITY = 8


def slot_start_bytes(table, slots: torch.Tensor, max_context_len: int) -> bytes:
    """The page starts an extend's (unbounded) page tables read, as bytes, once
    per distinct slot (the slots themselves are in the memo key, and rows that
    repeat a slot are identical). ``table``: table_view(req_to_token). A slot is
    read with the plain build's own indexing (a negative one wraps, as the torch
    gather does; one past the table raises, as it does)."""
    columns = max(1, -(-int(max_context_len) // FULL_PAGE_TOKENS))
    stop = columns * FULL_PAGE_TOKENS
    return b"".join(
        table[s, :stop:FULL_PAGE_TOKENS].tobytes()
        for s in dict.fromkeys(slots.tolist())
    )


def idle_leaves_get(key: tuple, rows: bytes, versions):
    """The entry for ``key`` if the slots' page starts and every stored leaf's
    _version (``versions(served)``) are as when it was filled, else None."""
    entry = _LEAVES.get(key)
    if entry is None:
        STATS["leaves_miss"] += 1
        return None
    if entry[0] != rows:
        STATS["leaves_stale"] += 1
        del _LEAVES[key]
        return None
    if versions(entry[1]) != entry[2]:
        STATS["leaves_written"] += 1
        del _LEAVES[key]
        return None
    _LEAVES.move_to_end(key)
    STATS["leaves_hit"] += 1
    _engaged(
        "idle_extend_leaves",
        total=STATS["leaves_hit"],
        hit=STATS["leaves_hit"],
        miss=STATS["leaves_miss"],
        stale=STATS["leaves_stale"],
        written=STATS["leaves_written"],
        same_positions=STATS["leaves_same_positions"],
        bypass_rows=STATS["leaves_bypass_rows"],
        bypass_table=STATS["leaves_bypass_table"],
    )
    return entry[1]


def idle_leaves_put(key: tuple, rows: bytes, served, versions: tuple) -> None:
    _LEAVES[key] = (rows, served, versions)
    if len(_LEAVES) > _LEAVES_CAPACITY:
        _LEAVES.popitem(last=False)


# -----------------------------------------------------------------------------
# Zero-row decoder tail (SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES)
# -----------------------------------------------------------------------------

_TAILS: collections.OrderedDict[tuple, tuple] = collections.OrderedDict()
# Entries hold only the tail's own small leaves and its window table (the main
# page tables are filled in per forward), freed on eviction.
_TAILS_CAPACITY = 8


def tail_get(key: tuple, versions):
    entry = _TAILS.get(key)
    if entry is None:
        STATS["tail_miss"] += 1
        return None
    served, stored = entry
    if versions(served) != stored:
        STATS["tail_written"] += 1
        del _TAILS[key]
        return None
    _TAILS.move_to_end(key)
    STATS["tail_hit"] += 1
    _engaged(
        "zero_tail_leaves",
        total=STATS["tail_hit"],
        hit=STATS["tail_hit"],
        miss=STATS["tail_miss"],
        written=STATS["tail_written"],
    )
    return served


def tail_put(key: tuple, served, versions: tuple) -> None:
    _TAILS[key] = (served, versions)
    if len(_TAILS) > _TAILS_CAPACITY:
        _TAILS.popitem(last=False)


# -----------------------------------------------------------------------------
# D. Spec slot-table mirrors (SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR)
# -----------------------------------------------------------------------------
#
# A spec step's slot-table cache (attention_backend._cached_slot_tables) keys a
# whole batch: any join, leave, reorder, page crossing or gathered-width move
# rebuilds every row of every table, twice (draft and target backends). On such
# a miss the mirrors give the same host tables while recomputing only the cells
# whose input changed:
#   - per slot, the req_to_token page starts its mirrored columns were computed
#     from (the first ``n`` columns; ``n`` = the gathered width of its last
#     lookup, capped by the table width); the cells past ``n`` hold the null
#     page (0, and the indexer lanes 0 * blocks + lane), as the plain build's
#     padding does;
#   - per lookup, each distinct slot's current starts are compared with the
#     mirrored ones (NumPy, no torch dispatch) and only the changed columns, the
#     columns the width added, and the columns it dropped are rewritten in place;
#   - the outputs are fresh np.take copies (one per field), never the mirrors,
#     so a table handed out (or read by an asynchronous upload) is never written.
# Every mirrored cell is a pure function of the start it was computed from (or
# of being past ``n``), checked on every lookup: no invalidation hook. The draft
# and target backends share one req_to_token, hence one mirror: the second
# backend's lookup finds nothing changed.


class _SlotMirror:
    """Per-slot full / indexer page rows over one req_to_token (one table width).

    Arrays are allocated with np.zeros (calloc: pages untouched by a lookup stay
    unbacked); a slot's indexer rows get their null-page lanes on first use."""

    def __init__(self, rows: int, columns: int, dtype: np.dtype):
        self.rows = rows
        self.columns = columns
        self.dtype = dtype
        self.n = np.zeros(rows, dtype=np.int64)
        self.seen = np.zeros(rows, dtype=bool)
        self.starts = np.zeros((rows, columns), dtype=dtype)
        self.full64 = np.zeros((rows, columns), dtype=np.int64)
        self.full32 = np.zeros((rows, columns), dtype=np.int32)
        # blocks (> 1) -> [rows, columns * blocks] int32. blocks == 1 is full32.
        self.index: Dict[int, np.ndarray] = {}
        # (scope token, slots, gathered) of the last validated lookup.
        self.last: Optional[tuple] = None
        # SLOT_TABLE_DRAFT_LEAN: ((scope token, slots, gathered), full_pages
        # int64, its int32 upload source, their _versions) of the last
        # validated lookup's outputs, for the scope's next lookup of the same
        # slots and width (the other backend), or None.
        self.shared: Optional[tuple] = None

    def index_table(self, blocks: int) -> np.ndarray:
        table = self.index.get(blocks)
        if table is None:
            table = np.zeros((self.rows, self.columns * blocks), dtype=np.int32)
            seen = np.flatnonzero(self.seen)
            if seen.size:
                # Every column (past n: page 0, i.e. the null-page lanes).
                table[seen] = _index_matrix(self.full32[seen], blocks)
            self.index[blocks] = table
        return table

    def update(self, slot: int, cur: np.ndarray) -> None:
        """Bring ``slot``'s mirrored rows (full and every indexer table held,
        whichever backend asked) to its current page starts ``cur``
        (req_to_token[slot, :stop:256])."""
        new_n = int(cur.shape[0])
        if not self.seen[slot]:
            self.seen[slot] = True
            for b, values in self.index.items():
                values[slot] = _pad_row(self.columns, b)
            STATS["mirror_rows_new"] += 1
            old_n = 0
        else:
            old_n = int(self.n[slot])
        m = min(old_n, new_n)
        changed = np.flatnonzero(self.starts[slot, :m] != cur[:m])
        if new_n > old_n:
            changed = np.concatenate([changed, np.arange(old_n, new_n)])
        if old_n and new_n != old_n:
            STATS["mirror_width_moves"] += 1
        if changed.size:
            starts = cur[changed]
            self.starts[slot, changed] = starts
            full = starts.astype(np.int64) // FULL_PAGE_TOKENS
            self.full64[slot, changed] = full
            as32 = full.astype(np.int32)
            self.full32[slot, changed] = as32
            for b, values in self.index.items():
                cols = (changed[:, None] * b + np.arange(b)).reshape(-1)
                values[slot, cols] = _index_values(full, b)
            STATS["mirror_columns"] += int(changed.size)
        if new_n < old_n:
            # Columns the width dropped go back to the null page.
            self.full64[slot, new_n:old_n] = 0
            self.full32[slot, new_n:old_n] = 0
            for b, values in self.index.items():
                values[slot, new_n * b : old_n * b] = _pad_row(old_n - new_n, b)
            STATS["mirror_columns"] += old_n - new_n
        self.n[slot] = new_n
        if old_n and (changed.size or new_n != old_n):
            STATS["mirror_rows_patched"] += 1
        elif old_n:
            STATS["mirror_rows_hit"] += 1

    def move_width(self, rows: np.ndarray, cur: np.ndarray, old_n: int, new_n: int):
        """Slots ``rows``, all mirrored at width ``old_n`` with unchanged starts
        below min(old_n, new_n), to width ``new_n``: the added columns from
        ``cur`` ([len(rows), new_n] starts), the dropped ones back to page 0."""
        if new_n > old_n:
            cols = np.arange(old_n, new_n)
            starts = cur[:, old_n:new_n]
            self.starts[rows[:, None], cols] = starts
            full = starts.astype(np.int64) // FULL_PAGE_TOKENS
            self.full64[rows[:, None], cols] = full
            as32 = full.astype(np.int32)
            self.full32[rows[:, None], cols] = as32
            for b, values in self.index.items():
                lanes = (cols[:, None] * b + np.arange(b)).reshape(-1)
                values[rows[:, None], lanes] = _index_matrix(as32, b)
        else:
            self.full64[rows, new_n:old_n] = 0
            self.full32[rows, new_n:old_n] = 0
            for b, values in self.index.items():
                values[rows, new_n * b : old_n * b] = _pad_row(old_n - new_n, b)
        self.n[rows] = new_n
        STATS["mirror_width_moves"] += int(rows.size)
        STATS["mirror_rows_patched"] += int(rows.size)
        STATS["mirror_columns"] += int(rows.size) * abs(new_n - old_n)


def _validate(mirror, table, slots, gathered, starts) -> None:
    """Bring every distinct slot's mirrored rows to its current starts.

    Slots are grouped by their mirrored width: each group's starts are compared
    at once; the rows that compare equal are hits, or (width moved) get the
    added columns computed / the dropped columns reset all at once. Only rows
    with a changed start, and new slots, take the per-slot update."""
    stop = gathered * FULL_PAGE_TOKENS
    first = {}
    for i, slot in enumerate(slots):
        first.setdefault(slot, i)
    use_starts = (
        starts is not None
        and starts.ndim == 2
        and starts.shape[0] == len(slots)
        and starts.dtype == mirror.dtype
    )
    if _fast_on() and len(first) <= 8:
        # Small-batch fast path (e.g. extend bs=4 with 1-4 distinct slots):
        # compare each slot directly against its mirrored starts with C-level
        # np.array_equal, avoiding a 2D np.stack copy and np.unique/concatenate.
        for s, idx_i in first.items():
            cur_row = starts[idx_i] if use_starts else table[s, :stop:FULL_PAGE_TOKENS]
            new_n = int(cur_row.shape[0])
            if not mirror.seen[s]:
                mirror.update(s, cur_row)
                continue
            old_n = int(mirror.n[s])
            m = min(old_n, new_n)
            if m == 0 or np.array_equal(mirror.starts[s, :m], cur_row[:m]):
                if old_n == new_n:
                    STATS["mirror_rows_hit"] += 1
                else:
                    mirror.move_width(
                        np.array([s], dtype=np.intp),
                        cur_row[None, :],
                        old_n,
                        new_n,
                    )
            else:
                mirror.update(s, cur_row)
        return
    uniq = np.fromiter(first.keys(), dtype=np.intp, count=len(first))
    if not use_starts:
        cur = np.stack([table[s, :stop:FULL_PAGE_TOKENS] for s in first])
    else:
        cur = starts[np.fromiter(first.values(), dtype=np.intp, count=len(first))]
    new_n = cur.shape[1]
    seen = mirror.seen[uniq]
    widths = mirror.n[uniq]
    slow = [np.flatnonzero(~seen)]
    for w in np.unique(widths[seen]).tolist():
        rows = np.flatnonzero(seen & (widths == w))
        m = min(w, new_n)
        if m:
            differs = (mirror.starts[uniq[rows], :m] != cur[rows, :m]).any(axis=1)
            slow.append(rows[differs])
            clean = rows[~differs]
        else:
            clean = rows
        if not clean.size:
            continue
        if w == new_n:
            STATS["mirror_rows_hit"] += int(clean.size)
        else:
            mirror.move_width(uniq[clean], cur[clean], w, new_n)
    for i in np.concatenate(slow).tolist():
        mirror.update(int(uniq[i]), cur[i])


def _index_matrix(full32: np.ndarray, blocks: int) -> np.ndarray:
    """_index_values row-wise: [R, C] int32 -> [R, C * blocks] int32."""
    base = full32.astype(np.int64)[:, :, None] * blocks + np.arange(
        blocks, dtype=np.int64
    )
    return base.reshape(full32.shape[0], -1).astype(np.int32)


# (req_to_token data_ptr, shape, dtype, columns) -> _SlotMirror, LRU.
_MIRRORS: collections.OrderedDict[tuple, _SlotMirror] = collections.OrderedDict()
# Two kinds ("spec": the spec steps' bounded widths; "extend": full width) per
# page table, so neither moves the other's widths.
_MIRRORS_CAPACITY = 4
# The ring table's lane pattern per SWA column count (read only).
_RING_LANES: Dict[int, np.ndarray] = {}


def _mirror_for(
    req_to_token: torch.Tensor, table: np.ndarray, columns: int, kind: str = "spec"
):
    # The whole layout: two views at one address with other strides read other
    # starts (each lookup still compares, but the scope skip trusts the key).
    key = (
        req_to_token.data_ptr(),
        tuple(table.shape),
        table.strides,
        table.dtype.str,
        columns,
        kind,
    )
    mirror = _MIRRORS.get(key)
    if mirror is None:
        mirror = _MIRRORS[key] = _SlotMirror(table.shape[0], columns, table.dtype)
        if len(_MIRRORS) > _MIRRORS_CAPACITY:
            _MIRRORS.popitem(last=False)
    else:
        _MIRRORS.move_to_end(key)
    return mirror


def slot_mirror_tables(
    req_to_token: torch.Tensor,
    slots: Sequence[int],
    *,
    gathered: int,
    columns: int,
    ratios: Sequence[int],
    page_records: int,
    ring_columns: Optional[int] = None,
    scope: Optional[dict] = None,
    starts: Optional[np.ndarray] = None,
    share: bool = False,
    kind: str = "spec",
) -> Optional[tuple]:
    """(full_pages [B, columns] int64, full_pages upload [B, columns] int32,
    {ratio: index_pages [B, columns * blocks] int32}, ring SWA table
    [B, ring_columns] int32, or None when ``ring_columns`` is None), equal to build_slot_tables' host tables
    (the int32 ones as _upload_metadata casts them), or None for the plain build.

    ``scope``: the spec step's validation scope (SLOT_TABLE_REVALIDATE_MEMO), in
    which nothing writes req_to_token: a lookup of the same slots and width as
    the scope's previous one skips the start comparison.
    ``starts``: req_to_token[slots, :gathered * 256:256] already read (the slot
    cache's gather), or None to read the rows here.
    ``share`` (SLOT_TABLE_DRAFT_LEAN, with a scope): a lookup that validates
    keeps its full_pages and int32 full_pages outputs; the scope's next lookup
    of the same slots and width (it skips the comparison, so no mirror cell
    moved in between) returns those same two host tensors, unwritten since,
    instead of taking new copies. Each backend still uploads its own.
    ``kind``: which mirror set ("spec", or "extend" for full-width extend
    builds), so one kind's lookups never move the other's widths."""
    table = table_view(req_to_token)
    bs = len(slots)
    if table is None or not bs or gathered > columns:
        STATS["mirror_fallback"] += 1
        return None
    if threading.current_thread() is not threading.main_thread():
        # The scheduler's thread only; checked before any mirror is made or
        # touched (the mirrors are unlocked module state).
        STATS["mirror_thread_fallback"] += 1
        return None
    rows = table.shape[0]
    if any(not 0 <= s < rows for s in slots):
        # The torch gather wraps / raises out of range: left to the plain build.
        STATS["mirror_fallback"] += 1
        return None
    stop = min(gathered * FULL_PAGE_TOKENS, table.shape[1])
    if starts is not None and (
        starts.ndim != 2
        or starts.shape[0] != bs
        or starts.shape[1] != len(range(0, stop, FULL_PAGE_TOKENS))
    ):
        # Not the shape of req_to_token[slots, :gathered * 256:256] (the plain
        # build's read): the plain build, whatever it does with the table.
        STATS["mirror_fallback"] += 1
        return None
    mirror = _mirror_for(req_to_token, table, columns, kind)
    blocks = {r: _blocks_per_page(r, page_records) for r in ratios}
    for b in blocks.values():
        if b > 1:
            # Created from the full rows (current as of the last lookup), then
            # kept current by every lookup, whichever backend makes it.
            mirror.index_table(b)
    key = tuple(slots)
    token = None if scope is None else scope.get("token")
    tag = None if token is None else (token, key, gathered)
    skipped = tag is not None and mirror.last == tag
    if skipped:
        STATS["mirror_scope_skips"] += 1
    else:
        mirror.shared = None
        _validate(mirror, table, slots, gathered, starts)
        mirror.last = tag
    STATS["mirror_lookups"] += 1
    idx = np.asarray(slots, dtype=np.intp)
    shared = mirror.shared if share and skipped else None
    if (
        shared is not None
        and shared[0] == tag
        and shared[1]._version == shared[3]
        and shared[2]._version == shared[4]
    ):
        # The same takes of the same (unmoved) mirror rows.
        full64, full32 = shared[1], shared[2]
        STATS["lean_shared"] += 1
    else:
        full64 = _t(mirror.full64.take(idx, axis=0))
        full32 = _t(mirror.full32.take(idx, axis=0))
        if share and tag is not None and not skipped:
            mirror.shared = (tag, full64, full32, full64._version, full32._version)
    index = {}
    for r, b in blocks.items():
        source = mirror.full32 if b == 1 else mirror.index_table(b)
        # Its own array even at blocks 1: the plain build uploads index_pages
        # and full_pages as two tensors.
        index[r] = _t(source.take(idx, axis=0))
    ring = None
    if ring_columns is not None:
        lanes = _RING_LANES.get(ring_columns)
        if lanes is None:
            lanes = _RING_LANES[ring_columns] = (
                np.arange(ring_columns, dtype=np.int64) % RING_PAGES
            )
            lanes.flags.writeable = False
        # int64 as decode_window_pages, then the upload's int32 cast (both wrap
        # the same way); [B, 0] int32 at ring_columns 0, as the plain build.
        base = (RESERVED_PAGES + idx.astype(np.int64) * RING_PAGES)[:, None]
        ring = _t((base + lanes[None, :]).astype(np.int32))
    _engaged(
        "slot_table_mirror",
        total=STATS["mirror_lookups"],
    )
    return full64, full32, index, ring
