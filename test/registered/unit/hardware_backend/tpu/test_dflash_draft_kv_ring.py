"""DraftKvRing slot math, its floors, the draft KV writer's spans over it, and
the block worker's wiring: the ring the DFlash draft reads must hold what this
request wrote, never a previous occupant's rows or a warmup's page table."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation.spec_decode_compile_policy import (
    BaseSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.dflash_draft_kv_write import _extend_spans
from sglang_tpu.experimental.speculative import block_spec_worker
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    TpuDflashDraftWorker,
)
from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import (
    DraftKvRing,
    DraftKvRingFloors,
)
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker

_WINDOW, _WIDTH, _PAGE = 1024, 8, 128


def _write(cache_loc: torch.Tensor, pool_tokens: int, max_num_reqs: int):
    """Replay _extend_spans' spans as the kernel's DMAs: pool slot -> source row."""
    dst, src, lens, max_len = _extend_spans(
        page_size=_PAGE, cache_loc=cache_loc, max_num_reqs=max_num_reqs
    )
    pool = torch.full((pool_tokens,), -1, dtype=torch.int64)
    for d, s, n in zip(dst.tolist(), src.tolist(), lens.tolist()):
        assert n <= max_len and (d % _PAGE) + n <= _PAGE, (d, n)
        pool[d : d + n] = torch.arange(s, s + n)
    return pool, int(lens.sum())


class TestDraftKvRing(CustomTestCase):
    def setUp(self):
        self.ring = DraftKvRing.create(
            window=_WINDOW, verify_width=_WIDTH, page_size=_PAGE
        )
        self.table = self.ring.req_to_token(num_req_rows=6, width=20_000)

    def test_reader_table_matches_writer_slots(self):
        """The draft attention pages through req_to_token while verify writes
        at verify_candidates: both must name the same slot for a position,
        and each logical page must be one contiguous ring page."""
        committed = torch.tensor([0, 1275, 5000, 19_000 - 2 * _WIDTH])
        rows = torch.tensor([1, 2, 3, 5])
        cand = self.ring.verify_candidates(
            req_rows=rows,
            committed_lens=committed,
            num_candidates=2 * _WIDTH,
            floors=torch.zeros(4, dtype=torch.int64),
        )
        for i, (row, base) in enumerate(zip(rows.tolist(), committed.tolist())):
            want = self.table[row, base : base + 2 * _WIDTH].to(torch.int64)
            self.assertEqual(cand[i].tolist(), want.tolist())
        for page in (0, 7, 9, 10, 11, 150):
            slots = self.table[3, page * _PAGE : (page + 1) * _PAGE].to(torch.int64)
            self.assertEqual(int(slots[0]) % _PAGE, 0, page)
            self.assertTrue(bool((slots.diff() == 1).all()), page)

    def test_window_never_aliases(self):
        """A verify reads up to window + width positions back while writing
        width new ones: no two of them may share a slot, and request rows and
        the trash never overlap."""
        ring = self.ring.ring_tokens
        self.assertGreaterEqual(ring, _WINDOW + 2 * _WIDTH)
        for end in (ring, 5000, 19_999):
            span = self.table[2, end - ring : end]
            self.assertEqual(span.unique().numel(), ring, end)
        lows = self.table.min(dim=1).values.tolist()
        highs = self.table.max(dim=1).values.tolist()
        self.assertGreaterEqual(lows[0], self.ring.trash_tokens)
        for row in range(1, 6):
            self.assertGreater(lows[row], highs[row - 1])
        self.assertLess(highs[-1], self.ring.num_tokens(6))

    def test_extend_drops_rows_older_than_one_ring(self):
        """One prompt pass writes every row at once: rows older than one ring
        must go to the trash, so the kept rows are distinct ring slots."""
        prefix, extend = [10, 100], [20, 3000]
        positions = torch.cat([torch.arange(10, 30), torch.arange(100, 3100)])
        slots = self.ring.extend_slots(
            req_rows=torch.tensor([3, 4]),
            prefix_lens=prefix,
            extend_lens=extend,
            positions=positions,
            floors=torch.zeros(2, dtype=torch.int64),
        )
        self.assertEqual(
            slots[:20].tolist(),
            self.ring.slots(torch.tensor(3), positions[:20]).tolist(),
        )
        long_slots, long_pos = slots[20:], positions[20:]
        kept = long_pos >= 3100 - self.ring.ring_tokens
        self.assertEqual(long_slots[kept].unique().numel(), self.ring.ring_tokens)
        self.assertTrue(bool((long_slots[~kept] == 0).all()))

    def test_writer_puts_every_kept_row_in_its_own_ring(self):
        """Through the writer's spans: every kept position holds its own row,
        dropped rows (slot 0, anywhere in the batch) are not written, and no
        write lands in another request's ring. Covers a first request longer
        than one ring, a cached prefix, mixed lengths and tail padding."""
        rows = 6
        pool_tokens = self.ring.num_tokens(rows)
        for reqs, pad in (
            ([(1, 0, 4096)], 0),
            ([(2, 512, 2048)], 0),
            ([(0, 0, 300), (1, 0, 3000), (4, 7000, 129)], 0),
            ([(3, 0, 1500), (5, 1281, 1)], 64),
        ):
            with self.subTest(reqs=reqs, pad=pad):
                positions = torch.cat([torch.arange(p, p + n) for _, p, n in reqs])
                slots = self.ring.extend_slots(
                    req_rows=torch.tensor([r for r, _, _ in reqs]),
                    prefix_lens=[p for _, p, _ in reqs],
                    extend_lens=[n for _, _, n in reqs],
                    positions=positions,
                    floors=torch.tensor([p for _, p, _ in reqs]),
                )
                cache_loc = torch.cat([slots, torch.zeros(pad, dtype=slots.dtype)])
                pool, written = _write(cache_loc, pool_tokens, len(reqs) + 1)
                self.assertEqual(written, int((slots != 0).sum()))
                self.assertTrue(bool((pool[: self.ring.trash_tokens] == -1).all()))
                offset = 0
                for row, prefix, n in reqs:
                    end = prefix + n
                    for pos in range(max(prefix, end - self.ring.ring_tokens), end):
                        slot = int(
                            self.ring.slots(
                                torch.tensor(row),
                                torch.tensor(pos),
                                torch.tensor(prefix),
                            )
                        )
                        self.assertEqual(int(pool[slot]), offset + pos - prefix)
                    offset += n
                owner = (
                    torch.arange(pool_tokens) - self.ring.trash_tokens
                ) // self.ring.ring_tokens
                src_row = torch.cat(
                    [torch.full((n,), r) for r, _, n in reqs] + [torch.full((pad,), -1)]
                )
                hit = pool >= 0
                self.assertTrue(bool((src_row[pool[hit]] == owner[hit]).all()))

    def test_writer_spans_cover_allocator_slots(self):
        """Without the ring: requests resuming mid-page, then tail padding;
        every token lands on its own slot."""
        loc = torch.cat(
            [
                torch.arange(page * _PAGE + off, page * _PAGE + off + n)
                for page, off, n in ((3, 5, 300), (9, 0, 1), (12, 127, 200))
            ]
            + [torch.zeros(37, dtype=torch.int64)]
        )
        pool, written = _write(loc, 20 * _PAGE, 3)
        real = loc != 0
        self.assertEqual(written, int(real.sum()))
        self.assertEqual(
            pool[loc[real]].tolist(), torch.nonzero(real).flatten().tolist()
        )

    def _attended(self, row: int, floor: int, query_pos: int) -> torch.Tensor:
        """Slots the draft attention reads for a query at query_pos: the RPA
        window over kv indices of a sequence shifted to start at floor, paged
        through the constant table."""
        q = query_pos - floor
        return self.table[row, max(q - _WINDOW, 0) : q + 1].to(torch.int64)

    def test_floor_hides_previous_occupant(self):
        """A request that takes a row over a cached prefix must not attend the
        row's previous occupant: its window starts at its floor, and every slot
        it reads holds a row it wrote."""
        row, hit, new = 2, 3000, 20
        pool = torch.full((self.ring.num_tokens(6),), -1, dtype=torch.int64)
        # The previous occupant: positions 0..4999 from an empty prefix.
        old_pos = torch.arange(5000)
        old = self.ring.extend_slots(
            req_rows=torch.tensor([row]),
            prefix_lens=[0],
            extend_lens=[5000],
            positions=old_pos,
            floors=torch.tensor([0]),
        )
        pool[old[old != 0]] = 1_000_000 + old_pos[old != 0]
        # The new request: hits a 3000-token prefix, extends 20 rows.
        floors = DraftKvRingFloors(6)
        generation = torch.zeros(6, dtype=torch.int64)
        generation[row] = 7
        floors.record(
            req_rows=torch.tensor([row]), prefix_lens=[hit], req_generation=generation
        )
        floor = int(floors.of(torch.tensor([row]))[0])
        self.assertEqual(floor, hit)
        new_pos = torch.arange(hit, hit + new)
        slots = self.ring.extend_slots(
            req_rows=torch.tensor([row]),
            prefix_lens=[hit],
            extend_lens=[new],
            positions=new_pos,
            floors=torch.tensor([floor]),
        )
        pool[slots] = new_pos
        # The draft block writes its width rows at the verify candidates.
        seq_len = hit + new
        cand = self.ring.verify_candidates(
            req_rows=torch.tensor([row]),
            committed_lens=torch.tensor([seq_len]),
            num_candidates=2 * _WIDTH,
            floors=torch.tensor([floor]),
        )
        pool[cand[0, :_WIDTH]] = torch.arange(seq_len, seq_len + _WIDTH)
        # Each block query reads only this request's rows, each at its position.
        for query in range(seq_len, seq_len + _WIDTH):
            read = pool[self._attended(row, floor, query)]
            self.assertEqual(read.tolist(), list(range(hit, query + 1)), query)
        # Without the floor the same query reads the previous occupant.
        stale = pool[self._attended(row, 0, seq_len)]
        self.assertTrue(bool((stale >= 1_000_000).any()))

    def test_floors_follow_row_allocation(self):
        """A floor is set once per row allocation: later chunks of the same
        request keep it, and the row's next request sets its own."""
        floors = DraftKvRingFloors(4)
        generation = torch.tensor([0, 1, 1, 0])
        floors.record(
            req_rows=torch.tensor([1, 2]),
            prefix_lens=[512, 0],
            req_generation=generation,
        )
        self.assertEqual(floors.of(torch.tensor([1, 2])).tolist(), [512, 0])
        # The next chunk of row 1, and row 2 reallocated over a 64-token hit.
        generation[2] += 1
        floors.record(
            req_rows=torch.tensor([1, 2]),
            prefix_lens=[2560, 64],
            req_generation=generation,
        )
        self.assertEqual(floors.of(torch.tensor([1, 2])).tolist(), [512, 64])


class TestDraftKvRingWorker(CustomTestCase):
    """The block worker's ring wiring, without a TPU or a model."""

    def setUp(self):
        self.ring = DraftKvRing.create(
            window=_WINDOW, verify_width=_WIDTH, page_size=_PAGE
        )
        self.floors = DraftKvRingFloors(6)
        self.generation = torch.zeros(6, dtype=torch.int64)
        self.worker = object.__new__(TpuBlockSpecWorker)
        self.worker._block_draft_worker = SimpleNamespace(
            kv_ring=self.ring, kv_ring_floors=self.floors
        )
        self.worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                req_to_token_pool=SimpleNamespace(req_generation=self.generation)
            )
        )
        self.worker.device = "cpu"
        self.worker.num_verify_rows = _WIDTH

    def _extend(self, rows, prefix_lens, extend_lens):
        batch = SimpleNamespace(
            reqs=[None] * len(rows),
            req_pool_indices_cpu=torch.tensor(rows + [0]),
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
        )
        positions = torch.cat(
            [torch.arange(p, p + n) for p, n in zip(prefix_lens, extend_lens)]
        )
        return positions, self.worker._extend_draft_kv_ring_slots(batch, positions)

    def test_extend_starts_window_at_prefix_hit(self):
        self.generation[[1, 3]] = 1
        positions, slots = self._extend([1, 3], [0, 3000], [40, 20])
        self.assertEqual(self.floors.of(torch.tensor([1, 3])).tolist(), [0, 3000])
        rows = torch.tensor([1] * 40 + [3] * 20)
        floors = torch.tensor([0] * 40 + [3000] * 20)
        self.assertEqual(
            slots.tolist(), self.ring.slots(rows, positions, floors).tolist()
        )
        # Row 3's first extended row sits at kv index 0 of its ring.
        first = self.ring.slots(torch.tensor(3), torch.tensor(0))
        self.assertEqual(int(slots[40]), int(first))
        # A later chunk of the same request keeps its floor.
        _, slots = self._extend([3], [3020], [5])
        self.assertEqual(int(self.floors.of(torch.tensor([3]))[0]), 3000)
        resumed = self.ring.slots(torch.tensor(3), torch.tensor(20))
        self.assertEqual(int(slots[0]), int(resumed))

    def test_draft_reads_and_writes_past_the_floor(self):
        """The draft block's lengths and the verify rows' slots both move by
        the floor; requests without a prefix hit keep theirs."""
        self.generation[[1, 3]] = 1
        self._extend([1, 3], [0, 3000], [40, 20])
        verify_input = SimpleNamespace(
            seq_lens_cpu=torch.tensor([40, 3020]),
            req_pool_indices_cpu=torch.tensor([1, 3]),
            verify_cache_candidates_cpu=torch.zeros((2, 2 * _WIDTH)),
            committed_lens=torch.tensor([40, 3020]),
        )
        seq_lens = torch.tensor([41, 3021, 0, 0])
        self.assertEqual(
            self.worker._draft_seq_lens(seq_lens, verify_input).tolist(),
            [41, 21, 0, 0],
        )
        with patch.object(
            block_spec_worker, "select_verify_rows", lambda cand, *args: cand
        ):
            cand = self.worker._draft_kv_rows(
                SimpleNamespace(cache_locs=torch.zeros((4, 2 * _WIDTH))),
                verify_input,
                seq_lens,
            )
        table = self.ring.req_to_token(num_req_rows=6, width=4096).to(torch.int64)
        self.assertEqual(cand[0].tolist(), table[1, 40 : 40 + 2 * _WIDTH].tolist())
        self.assertEqual(cand[1].tolist(), table[3, 20 : 20 + 2 * _WIDTH].tolist())
        self.assertEqual(cand[2:].abs().sum().item(), 0)
        # No prefix hit in the batch: the lengths pass through untouched.
        verify_input.req_pool_indices_cpu = torch.tensor([1, 1])
        self.assertIs(self.worker._draft_seq_lens(seq_lens, verify_input), seq_lens)

    def test_kv_ring_skips_unfloored_rpa_verify_kv_lens(self):
        """With a draft KV ring, prefix floors shift the draft lengths, so the worker
        must not hand unfloored select_block_step kv_lens to the RPA backend."""
        import contextlib

        from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
        from sglang_tpu.experimental.speculative.spec_types import VerifyRows

        self.generation[[1, 3]] = 1
        self._extend([1, 3], [0, 3000], [40, 20])
        backend = object.__new__(BaseTpuPallasRpaAttnBackend)
        backend._next_verify_kv_lens = None
        self.worker._draft_block_width = _WIDTH
        self.worker._mask_token_id = 99
        self.worker._draft_runner = SimpleNamespace(attn_backend=backend)
        self.worker._block_draft_worker.draft_context = contextlib.nullcontext
        self.worker._spec_algorithm = None
        self.worker._draft_block_spec_info = None
        self.worker._step_draft_inputs = None
        self.worker._step_draft_kv_lens = None
        self.worker._step_verify_kv_lens = None
        seq_lens = torch.tensor([41, 3021, 0, 0])
        verify_input = SimpleNamespace(
            window=torch.cat(
                [
                    torch.zeros((4, 2 * _WIDTH), dtype=torch.int64),
                    torch.tensor([[40], [3020], [0], [0]], dtype=torch.int64),
                ],
                dim=1,
            ),
            window_maps=1,
            seq_lens_cpu=torch.tensor([40, 3020]),
            req_pool_indices_cpu=torch.tensor([1, 3, 0, 0]),
            verify_cache_candidates_cpu=torch.zeros((2, 2 * _WIDTH), dtype=torch.int64),
        )
        bucket = SimpleNamespace(
            state=SimpleNamespace(
                bonus_tokens=torch.tensor([5, 6, 0, 0]),
                seq_lens=seq_lens,
                req_pool_indices=torch.tensor([1, 3, 0, 0]),
            ),
            live_mask=torch.tensor([True, True, False, False]),
        )
        rows = self.worker.select_step_rows(bucket, verify_input)
        self.assertIsInstance(rows, VerifyRows)
        self.assertIsNone(self.worker.take_verify_kv_lens())
        seen_inputs = []

        def fake_forward(**kwargs):
            self.assertIsNone(backend._next_verify_kv_lens)
            seen_inputs.append(kwargs["inputs"])
            return SimpleNamespace(
                hidden_states=torch.zeros((4 * _WIDTH, 2)),
                next_draft_tokens=torch.zeros((4, _WIDTH - 1), dtype=torch.int64),
                next_draft_lattice=None,
            )

        with patch.object(block_spec_worker, "forward_draft_rows", fake_forward):
            self.worker._forward_draft_block(
                state=bucket.state,
                live_mask=bucket.live_mask,
                rows=rows,
                verify_input=verify_input,
            )
        # Row 1's length dropped by its 3000-token prefix floor; RPA derives from it.
        self.assertEqual(
            seen_inputs[0].seq_lens.tolist(), [41 + _WIDTH, 21 + _WIDTH, 0, 0]
        )

    def test_warmup_leaves_ring_table_intact(self):
        """The draft warmups seed req_to_token row 1 like an allocated row; once
        the draft's init_cuda_graphs returns, the table is the ring map again."""
        table = self.ring.req_to_token(num_req_rows=6, width=4096)
        draft = object.__new__(TpuDflashDraftWorker)
        draft.kv_ring = self.ring
        draft.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=table)
        )
        policy = SimpleNamespace(model_runner=draft.model_runner)
        warmup_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            input_ids=torch.zeros(8 * _WIDTH, dtype=torch.int64),
        )

        def warmup(_self):
            BaseSpecDecodeCompilePolicyMixin._seed_dummy_req_to_token(
                policy, warmup_batch
            )

        want = self.ring.req_to_token(num_req_rows=6, width=4096)
        warmup(None)
        self.assertFalse(torch.equal(table, want))
        with patch.object(TpuDraftWorker, "init_cuda_graphs", warmup):
            draft.init_cuda_graphs()
        self.assertTrue(torch.equal(table, want))


if __name__ == "__main__":
    unittest.main()
