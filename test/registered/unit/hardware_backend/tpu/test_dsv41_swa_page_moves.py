# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SGLANG_TPU_DSV41_SWA_PAGE_MOVES: an extend's request-window
moves as whole-page copies leave every row a later query can read bitwise equal
to the per-row WindowPlan, touch no page outside the extend's workspace and live
rings, and the device build matches the host build."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import unittest

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import device_rows
from sglang_tpu.models.deepseek_v41 import request_window as rw

B = 16
COLUMNS = 48
D = 8  # feature width: the moves are layout-only
NUM_SLOTS = 9
BASE_PAGE = rw.RESERVED_PAGES + NUM_SLOTS * rw.RING_PAGES
TOTAL_PAGES = BASE_PAGE + 400
P = rw.SWA_PAGE_TOKENS


def _batch(gen, live_requests, short=False):
    slots = torch.zeros(B, dtype=torch.int64)
    counts = torch.zeros(B, dtype=torch.int64)
    first = torch.zeros(B, dtype=torch.int64)
    rows = torch.randperm(B, generator=gen)[:live_requests]
    chosen = torch.randperm(NUM_SLOTS - 1, generator=gen)[:live_requests] + 1
    for row, slot in zip(rows.tolist(), chosen.tolist()):
        slots[row] = slot
        high = 7 if short else 300  # short: decode / verify rows of a MIXED step
        counts[row] = int(torch.randint(1, high, (1,), generator=gen))
        first[row] = int(torch.randint(0, 1500, (1,), generator=gen))
    if live_requests:
        # A repeated slot (dummy batches) moves rows for its first request only.
        spare = [r for r in range(B) if r not in set(rows.tolist())]
        slots[spare[0]] = slots[rows[0]]
        counts[spare[0]] = 3
        first[spare[0]] = 7
    minimum = (first - torch.randint(0, 200, (B,), generator=gen)).clamp(min=0)
    return slots, first, counts, minimum


def _build(batch, requests, page_moves):
    slots, first, counts, minimum = batch
    with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(page_moves):
        return rw.extend_window_pages(
            slots=slots,
            first=first,
            counts=counts,
            minimum=minimum,
            columns=COLUMNS,
            base_page=BASE_PAGE,
            capacity_pages=TOTAL_PAGES - BASE_PAGE,
            requests=requests,
        )


def _chunk(batch, pages, gen):
    """Token records (workspace rows; -1 for padding) and kv of the chunk rows."""
    slots, first, counts, _ = batch
    records, live = [], _live(batch)
    for b in range(B):
        for p in range(int(first[b]), int(first[b] + counts[b])):
            # A repeated slot's later requests still publish their own rows.
            records.append(int(pages[b, p // P]) * P + p % P)
    records.append(-1)  # a padding row, as in a bucketed forward
    records = torch.tensor(records, dtype=torch.int64)
    kv = torch.randn(records.shape[0], D, generator=gen).to(torch.bfloat16)
    return records, kv, live


def _live(batch):
    slots, first, counts, _ = batch
    first_of_slot = torch.ones(B, dtype=torch.bool)
    seen = set()
    for b in range(B):
        s = int(slots[b])
        if s in seen:
            first_of_slot[b] = False
        seen.add(s)
    return (counts > 0) & (slots != 0) & first_of_slot


def _row_path(buf, plan, records, kv):
    """The backend's per-row path: one publish of chunk + history + commit."""
    flat = buf.clone().view(-1, D)
    history = flat[plan.history_src]
    values = torch.cat((kv, history, kv[plan.commit_token]))
    dst = torch.cat((records, plan.history_dst.long(), plan.commit_dst.long()))
    ok = dst >= P
    flat[dst[ok]] = values[ok]
    return flat.view_as(buf)


def _page_path(buf, moves, records, kv):
    out = buf.clone()

    def copy(src, dst):
        for s, d in zip(src.tolist(), dst.tolist()):
            if s >= 0:
                out[d] = out[s]

    copy(moves.history_src, moves.history_dst)
    flat = out.view(-1, D)
    ok = records >= P
    flat[records[ok]] = kv[ok]
    copy(moves.commit_src, moves.commit_dst)
    return out


def _visible_rows(batch, pages):
    """Rows a later forward can read, as both paths must leave them: this forward's
    workspace over the chunk's visible span, and every row of each live ring except
    those of positions no later query reads before rewriting them (the rest of the
    chunk's last page, and chunk positions older than its last window). Ring rows
    below the replay floor count: a floor holds for this forward only."""
    slots, first, counts, minimum = batch
    rows = []
    for b in torch.nonzero(_live(batch)).flatten().tolist():
        f, end = int(first[b]), int(first[b] + counts[b])
        lo = max(f - rw.WINDOW_TOKENS, int(minimum[b]), 0)
        rows += [int(pages[b, p // P]) * P + p % P for p in range(lo, end)]
        free = set(range(end, -(-end // P) * P)) | set(range(f, end - rw.WINDOW_TOKENS))
        s = int(slots[b])
        ring = range(
            (rw.RESERVED_PAGES + s * rw.RING_PAGES) * P,
            (rw.RESERVED_PAGES + (s + 1) * rw.RING_PAGES) * P,
        )
        skip = set()
        if free:
            pos = torch.tensor(sorted(free), dtype=torch.int64)
            skip = set(rw.ring_rows(slots[b].expand_as(pos), pos).tolist())
        rows += [r for r in ring if r not in skip]
    return torch.tensor(sorted(set(rows)), dtype=torch.int64)


def _allowed_pages(batch, pages):
    """Pages a page move may write: the extend's workspace and the live rings."""
    slots = batch[0]
    allowed = set(pages[pages >= BASE_PAGE].tolist())
    for b in torch.nonzero(_live(batch)).flatten().tolist():
        s = int(slots[b])
        allowed |= set(
            range(
                rw.RESERVED_PAGES + s * rw.RING_PAGES,
                rw.RESERVED_PAGES + (s + 1) * rw.RING_PAGES,
            )
        )
    return allowed


class TestSwaPageMoves(CustomTestCase):
    def _check(self, batch, requests, gen):
        pages, plan = _build(batch, requests, page_moves=False)
        pages_pm, moves = _build(batch, requests, page_moves=True)
        self.assertIsInstance(plan, rw.WindowPlan)
        self.assertIsInstance(moves, rw.WindowPageMoves)
        self.assertTrue(torch.equal(pages, pages_pm))
        for t in moves:
            self.assertEqual(t.dtype, torch.int32)
            self.assertEqual(t.shape, moves.history_src.shape)
        buf = torch.randn(TOTAL_PAGES, P, D, generator=gen).to(torch.bfloat16)
        records, kv, _ = _chunk(batch, pages, gen)
        by_rows = _row_path(buf, plan, records, kv)
        by_pages = _page_path(buf, moves, records, kv)

        visible = _visible_rows(batch, pages)
        if visible.numel():
            self.assertTrue(
                torch.equal(by_rows.view(-1, D)[visible], by_pages.view(-1, D)[visible])
            )
        changed = torch.nonzero((by_pages != buf).flatten(1).any(1)).flatten().tolist()
        self.assertLessEqual(set(changed), _allowed_pages(batch, pages))
        # Valid copies: sources and destinations disjoint, destinations unique.
        for src, dst in (
            (moves.history_src, moves.history_dst),
            (moves.commit_src, moves.commit_dst),
        ):
            ok = src >= 0
            self.assertTrue(torch.equal(ok, dst >= 0))
            s, d = set(src[ok].tolist()), dst[ok].tolist()
            self.assertEqual(len(d), len(set(d)))
            self.assertFalse(s & set(d))

    def test_visible_rows_match_the_row_plan(self):
        gen = torch.Generator().manual_seed(0)
        for requests in (None, NUM_SLOTS - 1):
            for live in (0, 1, 4, NUM_SLOTS - 1):
                for short in (False, True):
                    for _ in range(6):
                        self._check(_batch(gen, live, short), requests, gen)

    def test_window_edges(self):
        """Chunks starting at 0, on page edges, shorter than a window, and floors
        inside the history."""
        gen = torch.Generator().manual_seed(1)
        cases = [
            (0, 5, 0),
            (64, 64, 0),
            (127, 1, 100),
            (128, 300, 128),
            (191, 2, 0),
            (200, 129, 150),
            (1000, 6, 999),
            # floor == first: short decoder replay tails.
            (300, 1, 300),
            (270, 6, 270),
            (256, 6, 256),
            (330, 100, 330),
        ]
        for first0, count0, floor0 in cases:
            slots = torch.zeros(B, dtype=torch.int64)
            first = torch.zeros(B, dtype=torch.int64)
            counts = torch.zeros(B, dtype=torch.int64)
            minimum = torch.zeros(B, dtype=torch.int64)
            slots[3], first[3], counts[3], minimum[3] = 2, first0, count0, floor0
            self._check((slots, first, counts, minimum), NUM_SLOTS - 1, gen)

    def test_oracle_catches_broken_moves(self):
        """Negative controls: the comparison fails when a commit page's prefix is
        not the ring's own bytes (history cut at the floor, the d8c3e66b7b bug), or
        when a history or commit move is dropped or misdirected."""
        gen = torch.Generator().manual_seed(4)
        slots = torch.zeros(B, dtype=torch.int64)
        first, counts, minimum = (torch.zeros(B, dtype=torch.int64) for _ in range(3))
        slots[2], first[2], counts[2], minimum[2] = 3, 300, 1, 300
        batch = (slots, first, counts, minimum)
        pages, plan = _build(batch, None, page_moves=False)
        _, moves = _build(batch, None, page_moves=True)
        buf = torch.randn(TOTAL_PAGES, P, D, generator=gen).to(torch.bfloat16)
        records, kv, _ = _chunk(batch, pages, gen)
        want = _row_path(buf, plan, records, kv).view(-1, D)
        visible = _visible_rows(batch, pages)

        def matches(m):
            got = _page_path(buf, m, records, kv).view(-1, D)
            return torch.equal(want[visible], got[visible])

        self.assertTrue(matches(moves))
        none = torch.full_like(moves.history_src, -1)
        self.assertFalse(matches(moves._replace(history_src=none, history_dst=none)))
        self.assertFalse(matches(moves._replace(commit_src=none, commit_dst=none)))
        ring = moves.commit_dst
        shifted = torch.where(
            ring >= 0,
            rw.RESERVED_PAGES
            + (ring - rw.RESERVED_PAGES) // rw.RING_PAGES * rw.RING_PAGES
            + ((ring - rw.RESERVED_PAGES) % rw.RING_PAGES + 1) % rw.RING_PAGES,
            -1,
        ).to(torch.int32)
        self.assertFalse(matches(moves._replace(commit_dst=shifted)))

    def test_device_build_matches_host(self):
        gen = torch.Generator().manual_seed(2)
        for live in (1, 4, NUM_SLOTS - 1):
            batch = _batch(gen, live)
            slots, first, counts, minimum = batch
            _, host = _build(batch, NUM_SLOTS - 1, page_moves=True)
            with tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(True):
                _, dev = device_rows.window_pages(
                    first=first.to(torch.int32),
                    counts=counts.to(torch.int32),
                    live=_live(batch),
                    slots=slots.to(torch.int32),
                    minimum=minimum.to(torch.int32),
                    columns=COLUMNS,
                    base_page=BASE_PAGE,
                    requests=NUM_SLOTS - 1,
                )
            self.assertIsInstance(dev, rw.WindowPageMoves)
            for name, a, b in zip(host._fields, host, dev):
                self.assertTrue(torch.equal(a, b), name)

    def test_flag_off_keeps_the_row_plan(self):
        gen = torch.Generator().manual_seed(3)
        _, plan = _build(_batch(gen, 3), None, page_moves=False)
        self.assertIsInstance(plan, rw.WindowPlan)


if __name__ == "__main__":
    unittest.main()
