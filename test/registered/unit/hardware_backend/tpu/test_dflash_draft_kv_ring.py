"""DraftKvRing slot math, its floors, the draft KV writer's spans over it, and
the block worker's wiring: the ring the DFlash draft reads must hold what this
request wrote, never a previous occupant's rows or a warmup's page table. On a
P/D decode the ring is built from the hidden rows the prefill ships."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.mem_cache import common as mem_cache_common
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation.spec_decode_compile_policy import (
    BaseSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.dflash_draft_kv_write import _extend_spans
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import block_spec_worker, pd_draft_prefill
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    TpuDflashDraftWorker,
)
from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import (
    DraftKvRing,
    DraftKvRingFloors,
)
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker
from sglang_tpu.experimental.speculative.spec_types import TpuSpecVerifyInput
from sglang_tpu.hooks.experimental_spec import rebootstrap_draft_kv_ring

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
        committed = torch.tensor([40, 3020])
        verify_input = TpuSpecVerifyInput(
            verify_plan=torch.zeros((4, 2 * _WIDTH + 1), dtype=torch.int64),
            verify_cache_candidates_cpu=torch.zeros((2, 2 * _WIDTH)),
            req_pool_indices=torch.tensor([1, 3, 0, 0]),
            req_pool_indices_cpu=torch.tensor([1, 3, 0, 0]),
            seq_lens_cpu=committed,
            host_len_slack=_WIDTH,
            future_indices=None,
        )
        seq_lens = torch.tensor([41, 3021, 0, 0])
        self.assertEqual(
            self.worker._draft_seq_lens(seq_lens, verify_input).tolist(),
            [41, 21, 0, 0],
        )

        def select_verify_rows(verify_plan, seq_lens, num_rows=None):
            return verify_plan

        with patch.object(block_spec_worker, "select_verify_rows", select_verify_rows):
            plan = self.worker._draft_kv_rows(
                SimpleNamespace(cache_locs=torch.zeros((4, 2 * _WIDTH))),
                verify_input,
                seq_lens,
            )
        # verify_plan's layout: the ring's slots, then the committed base.
        table = self.ring.req_to_token(num_req_rows=6, width=4096).to(torch.int64)
        self.assertEqual(plan.shape, (4, 2 * _WIDTH + 1))
        self.assertEqual(plan[0, :-1].tolist(), table[1, 40 : 40 + 2 * _WIDTH].tolist())
        self.assertEqual(plan[1, :-1].tolist(), table[3, 20 : 20 + 2 * _WIDTH].tolist())
        self.assertEqual(plan[:2, -1].tolist(), committed.tolist())
        self.assertEqual(plan[2:].abs().sum().item(), 0)
        # Through the real selection, each verify row lands on its position's
        # ring slot: one past the committed base, floored for row 3.
        rows = self.worker._draft_kv_rows(
            SimpleNamespace(cache_locs=torch.zeros((4, 2 * _WIDTH))),
            verify_input,
            seq_lens,
        )
        self.assertEqual(
            rows.cache_locs[:2].tolist(),
            [table[1, 41 : 41 + _WIDTH].tolist(), table[3, 21 : 21 + _WIDTH].tolist()],
        )
        self.assertEqual(
            rows.cache_locs[1].tolist(),
            self.ring.slots(
                torch.tensor(3), torch.arange(3021, 3021 + _WIDTH), torch.tensor(3000)
            ).tolist(),
        )
        # No prefix hit in the batch: the lengths pass through untouched.
        verify_input = msgspec.structs.replace(
            verify_input, req_pool_indices_cpu=torch.tensor([1, 1, 0, 0])
        )
        self.assertIs(self.worker._draft_seq_lens(seq_lens, verify_input), seq_lens)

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


def _mismatch(got: torch.Tensor, want: torch.Tensor) -> str | None:
    """None when equal, else the first differing row: unittest's diff of two
    long lists takes minutes."""
    got, want = got.to(torch.int64).flatten(), want.to(torch.int64).flatten()
    if got.shape != want.shape:
        return f"shape {tuple(got.shape)} != {tuple(want.shape)}"
    bad = torch.nonzero(got != want).flatten()
    if bad.numel() == 0:
        return None
    row = int(bad[0])
    return f"row {row}: {int(got[row])} != {int(want[row])}"


class TestDraftKvRingPdDecode(CustomTestCase):
    """SGLANG_TPU_PD_DECODE_DRAFT_PREFILL with the ring: the prefill ships target
    hidden rows and the decode projects each prompt's tail into its ring."""

    BUCKET = 4096

    def setUp(self):
        self.ring = DraftKvRing.create(
            window=_WINDOW, verify_width=_WIDTH, page_size=_PAGE
        )
        self.floors = DraftKvRingFloors(6)
        self.generation = torch.zeros(6, dtype=torch.int64)
        self.writes = []
        worker = object.__new__(TpuBlockSpecWorker)
        worker._block_draft_worker = SimpleNamespace(
            kv_ring=self.ring,
            kv_ring_floors=self.floors,
            full_to_swa=None,
            swa_ring_pool=None,
            draft_context=contextlib.nullcontext,
            write_draft_kv=lambda **kwargs: self.writes.append(kwargs),
        )
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                req_to_token_pool=SimpleNamespace(req_generation=self.generation),
                model_config=SimpleNamespace(vocab_size=16),
            )
        )
        worker.device = "cpu"
        # A shipped hidden row holds the target KV slot it was read at.
        worker._pd_hidden_pool = SimpleNamespace(
            read=lambda cache_loc: cache_loc.to(torch.float32)[:, None]
        )
        self.bucketer = SimpleNamespace(
            max_val=self.BUCKET, next_bucket=lambda tokens: self.BUCKET
        )
        worker._compile_policy = lambda: SimpleNamespace(
            t_bucketer=self.bucketer,
            _extend_compile_cap=lambda: 4,
            live_cache_loc_dtype=lambda: torch.int32,
        )
        worker._pad_bs = lambda num_reqs: 4
        self.worker = worker

    def test_engines_build_the_ring_only_from_shipped_hidden_rows(self):
        draft = object.__new__(TpuDflashDraftWorker)
        draft.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    layer_types=["sliding_attention"] * 2, sliding_window=_WINDOW
                )
            )
        )
        for mode in ("prefill", "decode", "null"):
            with get_context().override_server_args(
                disaggregation_mode=mode,
                speculative_num_draft_tokens=_WIDTH,
                page_size=_PAGE,
            ):
                with tpu_envs.SGLANG_TPU_PD_DECODE_DRAFT_PREFILL.override(True):
                    self.assertEqual(draft._create_kv_ring(), self.ring)
                with tpu_envs.SGLANG_TPU_PD_DECODE_DRAFT_PREFILL.override(False):
                    if mode == "null":
                        self.assertEqual(draft._create_kv_ring(), self.ring)
                        continue
                    # Draft KV pages, addressed by target page ids, never fit a ring.
                    with self.assertRaisesRegex(
                        NotImplementedError, "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL=1"
                    ):
                        draft._create_kv_ring()

    def test_decode_writes_each_prompts_window_into_its_ring(self):
        """A 5000-token prompt (past the extend bucket), a 40-token one, and one
        over a 512-token decode-side prefix: one pass writes each prompt's last
        ring_tokens rows from the hidden rows of their target slots, and the
        first draft block reads its whole window from them."""
        reqs = [(1, 0, 5000, 10_000), (3, 0, 40, 20_000), (4, 512, 2000, 30_000)]
        self.generation[[1, 3, 4]] = 1
        batch = SimpleNamespace(
            reqs=[
                SimpleNamespace(
                    origin_input_ids=list(range(prefix + n)),
                    output_ids=[7],
                    multimodal_inputs=None,
                )
                for _, prefix, n, _ in reqs
            ],
            req_pool_indices_cpu=torch.tensor([row for row, _, _, _ in reqs]),
            seq_lens_cpu=torch.tensor([prefix + n for _, prefix, n, _ in reqs]),
            prefix_lens=[prefix for _, prefix, _, _ in reqs],
            extend_lens=[n for _, _, n, _ in reqs],
            out_cache_loc=torch.cat([base + torch.arange(n) for _, _, n, base in reqs]),
            extend_num_tokens=sum(n for _, _, n, _ in reqs),
        )
        sampling = SimpleNamespace(from_schedule_batch=lambda view, vocab_size: None)
        with patch.object(pd_draft_prefill, "SamplingBatchInfo", sampling):
            self.worker.prefill_draft_from_pd(batch)

        # Each window starts at the decode-side prefix, the colocated floor.
        self.assertEqual(self.floors.of(torch.tensor([1, 3, 4])).tolist(), [0, 0, 512])
        (write,) = self.writes
        cache_loc, positions = write["cache_loc"], write["positions"]
        self.assertEqual(cache_loc.dtype, torch.int32)
        self.assertEqual(cache_loc.shape[0], self.BUCKET)
        kept = [
            (
                row,
                prefix,
                base,
                torch.arange(max(prefix, prefix + n - 1280), prefix + n),
            )
            for row, prefix, n, base in reqs
        ]
        live = sum(pos.numel() for _, _, _, pos in kept)
        self.assertIsNone(
            _mismatch(positions[:live], torch.cat([pos for *_, pos in kept]))
        )
        # The hidden rows of those positions' target slots.
        self.assertIsNone(
            _mismatch(
                write["target_hidden"][:live, 0],
                torch.cat([base + pos - prefix for _, prefix, base, pos in kept]),
            )
        )
        self.assertIsNone(
            _mismatch(
                cache_loc[:live],
                torch.cat(
                    [
                        self.ring.slots(torch.tensor(row), pos, torch.tensor(prefix))
                        for row, prefix, _, pos in kept
                    ]
                ),
            )
        )
        self.assertEqual(int(cache_loc[live:].abs().sum()), 0)
        self.assertEqual(int(positions[live:].abs().sum()), 0)
        # Through the writer's spans; the draft's first block reads its window.
        pool, written = _write(
            cache_loc.to(torch.int64), self.ring.num_tokens(6), len(reqs) + 1
        )
        self.assertEqual(written, live)
        table = self.ring.req_to_token(num_req_rows=6, width=8192).to(torch.int64)
        for row, prefix, n, _ in reqs:
            kv_len = n  # The sequence past the floor.
            window = table[row, max(kv_len - _WINDOW, 0) : kv_len]
            read = positions[pool[window]]
            want = torch.arange(max(prefix, prefix + n - _WINDOW), prefix + n)
            self.assertIsNone(_mismatch(read, want), row)

    def test_the_ring_takes_prompts_of_any_length(self):
        self.assertIsNone(self.worker._pd_draft_max_prompt_tokens())
        # Without the ring, or with a bucket shorter than the ring, the cap stays.
        self.bucketer.max_val = 1024
        self.assertEqual(self.worker._pd_draft_max_prompt_tokens(), 1024)
        self.bucketer.max_val = self.BUCKET
        self.worker._block_draft_worker.kv_ring = None
        self.assertEqual(self.worker._pd_draft_max_prompt_tokens(), self.BUCKET)

    def test_decode_retraction_never_backs_the_ring_up_by_kv_slot(self):
        """The ring keeps rows by request: a retracted request rebootstraps, and
        the prefill ships the hidden rows its new ring row is built from."""
        allocator = SimpleNamespace(
            state=None, get_kvcache=lambda: SimpleNamespace(device=torch.device("cpu"))
        )
        req = SimpleNamespace(resumable_by_rebootstrap=True)
        req.offload_kv_cache = lambda *args, **kwargs: self.fail("backed up by slot")
        original = mem_cache_common.retraction_needs_rebootstrap

        def hooked(allocator):
            return rebootstrap_draft_kv_ring(original, allocator)

        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
            tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.override(True),
            get_context().override_server_args(
                speculative_algorithm="DFLASH", disaggregation_mode="decode"
            ),
            patch.object(mem_cache_common, "retraction_needs_rebootstrap", hooked),
        ):
            self.assertTrue(hooked(allocator))
            resumable = mem_cache_common.backup_kv_cache(
                req, None, None, allocator, "cpu_tensor", draft_kv_pools=("ring",)
            )
            self.assertTrue(resumable)
            with tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.override(False):
                self.assertFalse(hooked(allocator))
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
            tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.override(True),
            get_context().override_server_args(
                speculative_algorithm="DFLASH", disaggregation_mode="null"
            ),
        ):
            self.assertFalse(hooked(allocator))


if __name__ == "__main__":
    unittest.main()
