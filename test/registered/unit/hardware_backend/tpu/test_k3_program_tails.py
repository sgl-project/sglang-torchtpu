"""Prefix tails on the K3_PROGRAM prefill: prompt ends kept past their last
full page, and a later prompt's radix match continuing inside the page."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.k3_programs import sglang_bridge as bridge
from sglang_tpu.k3_programs import sglang_pools
from sglang_tpu.k3_programs import sglang_worker as worker
from sglang_tpu.k3_programs.kimi_k3.layout import KDA, MLA
from sglang_tpu.k3_programs.program import StepOutput
from sglang_tpu.k3_programs.sglang_tails import TailIndex

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

PAGE = 8192
ALIGN = 256


class TestTailIndex(CustomTestCase):
    def setUp(self):
        self.index = TailIndex(2, PAGE, ALIGN)
        self.prompt = np.arange(3 * PAGE + 3000, dtype=np.int32)

    def test_lookup_continues_a_page_aligned_hit(self):
        end = (3 * PAGE + 3000) // ALIGN * ALIGN
        slot = self.index.record(self.prompt, end)
        self.assertIsNotNone(slot)
        longer = np.concatenate([self.prompt, np.arange(500, dtype=np.int32)])
        self.index.begin_step()
        self.assertEqual(
            self.index.lookup(longer, 3 * PAGE, len(longer) - 1), (slot, end)
        )
        # A different prefix before the page boundary, or different tail tokens.
        other = longer.copy()
        other[5] += 1
        self.assertIsNone(self.index.lookup(other, 3 * PAGE, len(other) - 1))
        other = longer.copy()
        other[3 * PAGE + 10] += 1
        self.assertIsNone(self.index.lookup(other, 3 * PAGE, len(other) - 1))
        # The tail must end before the step's limit.
        self.assertIsNone(self.index.lookup(longer, 3 * PAGE, end - ALIGN))
        # Hits that are not page aligned have no tails.
        self.assertIsNone(self.index.lookup(longer, 3 * PAGE - ALIGN, len(longer) - 1))

    def test_nothing_past_the_boundary_or_already_kept(self):
        self.assertIsNone(self.index.record(self.prompt, 3 * PAGE))
        end = 3 * PAGE + 2 * ALIGN
        self.assertIsNotNone(self.index.record(self.prompt, end))
        self.assertIsNone(self.index.record(self.prompt, end))
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.index.record(self.prompt, end + 1)

    def test_lru_and_pinning(self):
        a = np.arange(PAGE + 1024, dtype=np.int32)
        b = a + 1_000_000
        c = a + 2_000_000
        self.index.begin_step()
        sa = self.index.record(a, PAGE + 512)
        sb = self.index.record(b, PAGE + 512)
        # Both slots were written this step: a third tail waits.
        self.assertIsNone(self.index.record(c, PAGE + 512))
        self.index.begin_step()
        self.assertEqual(self.index.lookup(a, PAGE, PAGE + 1000)[0], sa)
        # a was read this step (pinned), so c replaces b.
        self.assertEqual(self.index.record(c, PAGE + 512), sb)
        self.assertIsNone(self.index.lookup(b, PAGE, PAGE + 1000))


class TestTailReuse(CustomTestCase):
    """A session's new tail takes its earlier turn's slot, not another
    session's live tail."""

    def test_new_turn_replaces_its_earlier_tail(self):
        index = TailIndex(2, PAGE, ALIGN)
        a = np.arange(3 * PAGE, dtype=np.int32)
        b = a + 1_000_000
        sa = index.record(a, PAGE + 512)  # session a, turn 1
        sb = index.record(b, PAGE + 512)  # session b, turn 1 (LRU now a)
        index.begin_step()
        # Session a's next turn (same floor, further) takes a's slot, not b's.
        self.assertEqual(index.record(a, PAGE + 2048), sa)
        index.begin_step()
        self.assertEqual(index.lookup(b, PAGE, PAGE + 1000), (sb, PAGE + 512))
        self.assertEqual(index.lookup(a, PAGE, 2 * PAGE), (sa, PAGE + 2048))
        # A later page: a's tail past the next boundary still replaces a's.
        index.begin_step()
        self.assertEqual(index.record(a, 2 * PAGE + 1024), sa)
        index.begin_step()
        self.assertEqual(index.lookup(b, PAGE, PAGE + 1000), (sb, PAGE + 512))

    def test_a_turn_replaces_the_tail_it_hit_in_the_same_step(self):
        index = TailIndex(2, PAGE, ALIGN)
        a = np.arange(3 * PAGE, dtype=np.int32)
        b = a + 1_000_000
        sa = index.record(a, PAGE + 512)
        sb = index.record(b, PAGE + 512)
        index.begin_step()
        # Session a's next turn hits its tail (pinning it), then records its
        # new tail in the same step: it takes its own tail's slot, not b's.
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1500), (sa, PAGE + 512))
        self.assertEqual(index.record(a, PAGE + 2048, own=sa), sa)
        index.begin_step()
        self.assertEqual(index.lookup(b, PAGE, PAGE + 1000), (sb, PAGE + 512))

    def test_a_tail_another_request_reads_is_not_replaced(self):
        index = TailIndex(3, PAGE, ALIGN)
        a = np.arange(3 * PAGE, dtype=np.int32)
        sa = index.record(a, PAGE + 512)
        index.begin_step()
        # Two requests of one batch hit the same tail; the first one's new
        # tail must not take the slot the second still reads.
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1500), (sa, PAGE + 512))
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1500), (sa, PAGE + 512))
        self.assertNotEqual(index.record(a, PAGE + 2048, own=sa), sa)

    def test_a_diverged_prompt_does_not_replace(self):
        index = TailIndex(2, PAGE, ALIGN)
        a = np.arange(3 * PAGE, dtype=np.int32)
        sa = index.record(a, PAGE + 512)
        other = a.copy()
        other[PAGE + 100] += 1  # rewrites inside a's tail
        index.begin_step()
        self.assertNotEqual(index.record(other, PAGE + 2048), sa)
        index.begin_step()
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1000), (sa, PAGE + 512))

    def test_page_digests_match_one_shot(self):
        from sglang_tpu.k3_programs.sglang_tails import _digest, _page_digests

        tokens = np.arange(3 * PAGE + 77, dtype=np.int32) * 7
        digests = _page_digests(tokens, PAGE, 3 * PAGE)
        self.assertEqual(sorted(digests), [0, PAGE, 2 * PAGE, 3 * PAGE])
        for floor, digest in digests.items():
            self.assertEqual(digest, _digest(tokens[:floor]))


class TestKeepExtended(CustomTestCase):
    """keep_extended: a tail a later tail extends stays until its slot is
    needed, so a turn continuing the turn before the last resumes there."""

    def _turns(self):
        # Turn 1, turn 2 extending it, turn 3 continuing turn 1 instead (a
        # prompt that rewrites inside turn 2's tail).
        base = np.arange(3 * PAGE, dtype=np.int32)
        t1 = base[: PAGE + 1000]
        t2 = base[: PAGE + 3000]
        t3 = base[: PAGE + 4000].copy()
        t3[PAGE + 1200 :] += 7_000_000
        return t1, t2, t3

    def test_the_turn_before_the_last_is_still_a_hit(self):
        t1, t2, t3 = self._turns()
        e1, e2 = len(t1) // ALIGN * ALIGN, len(t2) // ALIGN * ALIGN
        for keep, hit in ((False, None), (True, e1)):
            index = TailIndex(4, PAGE, ALIGN, keep_extended=keep)
            s1 = index.record(t1, e1)
            index.begin_step()
            self.assertEqual(index.lookup(t2, PAGE, len(t2) - 1), (s1, e1))
            s2 = index.record(t2, e2, own=s1)
            # Without keep_extended turn 2 takes turn 1's slot.
            self.assertEqual(s2 == s1, not keep)
            index.begin_step()
            got = index.lookup(t3, PAGE, len(t3) - 1)
            self.assertEqual(got and got[1], hit)
            if keep:
                self.assertEqual(got, (s1, e1))
                # Turn 2's tail is still there for its own continuations.
                self.assertEqual(index.lookup(t2, PAGE, len(t2) - 1), (s2, e2))

    def test_free_slots_then_extended_tails_then_lru(self):
        index = TailIndex(3, PAGE, ALIGN, keep_extended=True)
        a = np.arange(3 * PAGE, dtype=np.int32)
        b = a + 1_000_000
        sa1 = index.record(a, PAGE + 512)
        sb = index.record(b, PAGE + 512)
        index.begin_step()
        sa2 = index.record(a, PAGE + 1024)  # the last free slot
        self.assertEqual(len({sa1, sb, sa2}), 3)
        index.begin_step()
        # Full: a's next tail takes a's oldest extended tail, not b's live one
        # (b is the least recently used).
        self.assertEqual(index.record(a, PAGE + 2048), sa1)
        index.begin_step()
        sa3 = sa1
        # a's extended tails now: sa2 (by sa3). b's next turn takes it.
        self.assertEqual(index.record(b, PAGE + 1536), sa2)
        index.begin_step()
        self.assertEqual(index.lookup(a, PAGE, PAGE + 3000), (sa3, PAGE + 2048))
        self.assertEqual(index.lookup(b, PAGE, PAGE + 3000), (sa2, PAGE + 1536))
        # Nothing extended is left unpinned except b's first tail, which b's
        # second extends: a third session takes it.
        index.begin_step()
        c = a + 2_000_000
        self.assertEqual(index.record(c, PAGE + 512), sb)
        index.begin_step()
        # No extended tail left: the least recently used goes (a's).
        d = a + 3_000_000
        self.assertEqual(index.record(d, PAGE + 512), sa3)

    def test_pinned_tails_are_not_taken(self):
        index = TailIndex(2, PAGE, ALIGN, keep_extended=True)
        a = np.arange(3 * PAGE, dtype=np.int32)
        b = a + 1_000_000
        sa = index.record(a, PAGE + 512)
        sb = index.record(b, PAGE + 512)
        index.begin_step()
        # a's next turn hits a's tail; b's tail is read by another request.
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1500), (sa, PAGE + 512))
        self.assertEqual(index.lookup(b, PAGE, PAGE + 1000), (sb, PAGE + 512))
        # Only a's own tail is free to take (its lookup pinned it).
        self.assertEqual(index.record(a, PAGE + 1024, own=sa), sa)
        index.begin_step()
        self.assertEqual(index.lookup(a, PAGE, PAGE + 1500), (sa, PAGE + 1024))
        index.begin_step()
        index.lookup(a, PAGE, PAGE + 1500)
        index.lookup(a, PAGE, PAGE + 1500)
        # Read twice this step: not even its own request takes it.
        self.assertNotEqual(index.record(a, PAGE + 2048, own=sa), sa)

    def test_a_dropped_tail_no_longer_marks_what_it_extends(self):
        index = TailIndex(3, PAGE, ALIGN, keep_extended=True)
        a = np.arange(3 * PAGE, dtype=np.int32)
        b = a + 1_000_000
        c = a + 2_000_000
        sa1 = index.record(a, PAGE + 512)
        sb = index.record(b, PAGE + 512)
        index.begin_step()
        sa2 = index.record(a, PAGE + 1024)
        index.drop(sa2)
        index.begin_step()
        # sa2's slot is free again and sa1 is live again: c takes the free
        # slot, then d the least recently used (sa1), as nothing is extended.
        self.assertEqual(index.record(c, PAGE + 512), sa2)
        index.begin_step()
        d = a + 3_000_000
        self.assertEqual(index.record(d, PAGE + 512), sa1)
        self.assertEqual(index.lookup(b, PAGE, PAGE + 1000), (sb, PAGE + 512))


class StubPrefill:
    """Records step inputs; a request finishing its prompt gets token 77."""

    def __init__(self):
        self.inputs = []

    def step(self, step_input):
        self.inputs.append(step_input)
        rows = torch.full((max(len(step_input.requests), 1), 1), -1, dtype=torch.int32)
        for i, req in enumerate(step_input.requests):
            if req.end >= req.num_prompt_tokens:
                rows[i, 0] = 77
        return StepOutput(rows)


def _model():
    return mock.patch(
        "sglang.srt.runtime_context.get_model",
        return_value=SimpleNamespace(kv_cache_dtype="auto"),
    )


class TestPrefillTails(CustomTestCase):
    def setUp(self):
        with (
            _model(),
            mock.patch(
                "sglang.srt.runtime_context.get_schedule",
                return_value=SimpleNamespace(max_mamba_cache_size=4),
            ),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS.override(2),
        ):
            self.state = sglang_pools.K3StatePool(
                size=4, mamba_layer_ids=KDA, device="cpu"
            )
            self.kv = sglang_pools.K3UnifiedKVPool(
                size=12 * PAGE,
                page_size=PAGE,
                dtype=torch.bfloat16,
                layer_num=len(MLA),
                device="cpu",
            )
        self.plan = self.kv.plan
        self.assertEqual(self.plan.tail_slots, 2)
        self.program = StubPrefill()
        groups = bridge.kv_groups(self.plan, 1 << 20, 128, kda_block_size=ALIGN)
        self.steps = worker.PrefillSteps(
            self.program,
            self.plan,
            table_width=128,
            kda_width=groups[1].table_width,
            tails=TailIndex(2, PAGE, ALIGN),
            kv_pool=self.kv,
            state_pool=self.state,
        )
        self.r2t = np.zeros((4, 1 << 20), np.int32)

    def _req(self, rid, prompt, pool_idx, slot, pages):
        for k, page in enumerate(pages):
            self.r2t[pool_idx, k * PAGE : (k + 1) * PAGE] = np.arange(
                page * PAGE, (page + 1) * PAGE
            )
        return SimpleNamespace(
            rid=rid,
            origin_input_ids=list(prompt),
            sampling_params=SimpleNamespace(
                temperature=1.0, top_p=1.0, top_k=1, sampling_seed=None
            ),
            kv=SimpleNamespace(
                req_pool_idx=pool_idx, mamba_pool_idx=torch.tensor([slot])
            ),
        )

    def _starts(self):
        return bridge.page_starts(self.r2t, self.plan)

    def _block_mean(self, block):
        return float(self.kv.raw_pools()[0][block].float().mean())

    def test_a_tail_kept_and_continued(self):
        length = 2 * PAGE + 3000
        tail_end = length // ALIGN * ALIGN  # 2 * PAGE + 2816
        prompt_a = np.arange(length, dtype=np.int32)
        a = self._req("a", prompt_a, pool_idx=1, slot=1, pages=(1, 2, 3))
        # A's last page holds its last 3000 tokens.
        for pool in self.kv.raw_pools():
            pool[3].fill_(9.0)
        first = self.steps.step([a], [2 * PAGE], [3000], self._starts())
        self.assertEqual(first.tolist(), [77])
        cut, rest = (
            self.program.inputs[-2].requests[0],
            self.program.inputs[-1].requests[0],
        )
        self.assertEqual((cut.computed, cut.end), (2 * PAGE, tail_end))
        self.assertEqual((rest.computed, rest.end), (tail_end, length))
        # The cut names the tail's state blocks where it ends.
        tail = 0
        column = (tail_end - 1) // ALIGN
        self.assertEqual(
            [int(cut.block_tables[1 + g][column]) for g in range(3)],
            [self.plan.tail_state_block(tail, g) for g in range(3)],
        )
        self.assertEqual(
            int(rest.block_tables[1][(length - 1) // ALIGN]),
            self.plan.state_block(1, 0),
        )
        # The partial page went to the tail's KV block, in every pool.
        self.assertEqual(self._block_mean(self.plan.tail_kv_block(tail)), 9.0)
        self.assertEqual(
            float(
                self.kv.raw_pools()[-1][self.plan.tail_kv_block(tail)].float().mean()
            ),
            9.0,
        )

        # B continues A: radix hit at the page boundary (2 * PAGE), then A's tail.
        prompt_b = np.concatenate([prompt_a, np.arange(4000, dtype=np.int32) + 500_000])
        b = self._req("b", prompt_b, pool_idx=2, slot=2, pages=(1, 2, 5))
        for pool in self.kv.raw_pools():
            pool[5].fill_(0.0)
        self.steps.step([b], [2 * PAGE], [len(prompt_b) - 2 * PAGE], self._starts())
        # B's own prompt end is cut and kept too: its first call starts at A's tail.
        row = self.program.inputs[-2].requests[0]
        self.assertEqual(row.computed, tail_end)
        self.assertEqual(
            self.program.inputs[-1].requests[0].computed,
            len(prompt_b) // ALIGN * ALIGN,
        )
        self.assertEqual(self.steps.stats["tail_hit_tokens"], tail_end - 2 * PAGE)
        # B's new page holds a copy of the tail's block; its hit column names the tail's state.
        self.assertEqual(self._block_mean(5), 9.0)
        self.assertEqual(
            [int(row.block_tables[1 + g][tail_end // ALIGN - 1]) for g in range(3)],
            [self.plan.tail_state_block(tail, g) for g in range(3)],
        )

    def test_an_aligned_prompt_end_copies_the_final_state(self):
        length = PAGE + 4 * ALIGN
        prompt = np.arange(length, dtype=np.int32)
        a = self._req("a", prompt, pool_idx=1, slot=3, pages=(1, 2))
        for pool in self.state.host_pools():
            for g in range(3):
                pool[self.plan.state_block(3, g)].fill_(4.0)
        self.steps.step([a], [0], [length], self._starts())
        # One step (nothing to cut), then the slot's state copied into the tail's.
        self.assertEqual(len(self.program.inputs), 1)
        for pool in self.state.host_pools():
            self.assertEqual(
                float(pool[self.plan.tail_state_block(0, 1)].float().mean()), 4.0
            )

    def test_a_prompt_inside_its_first_alignment_keeps_no_tail(self):
        prompt = np.arange(PAGE + 100, dtype=np.int32)
        a = self._req("a", prompt, pool_idx=1, slot=1, pages=(1, 2))
        self.steps.step([a], [0], [len(prompt)], self._starts())
        self.assertEqual(len(self.program.inputs), 1)


class LoggedTokens:
    """A step's tokens that log when they are read back to the host."""

    def __init__(self, rows, events):
        self.rows, self.events = rows, events

    def __getitem__(self, index):
        return LoggedTokens(self.rows[index], self.events)

    def cpu(self):
        self.events.append("read")
        return self.rows


class TestTailStepCuts(TestPrefillTails):
    """SGLANG_TPU_K3_PROGRAM_OPT_TAIL_DIGESTS_ONCE and _OPT_SPLIT_STEP_NO_WAIT:
    the same program steps, outputs, tails and pools; one prefix hash a
    prompt, and the rest of a cut prompt queued before the read-back."""

    def _turns(self, **flags):
        """Turn A (cut and kept), B (continues A's tail, cut and kept), C
        (continues B's tail past the next page boundary: its radix hit is
        below its new tail's page): everything the program, the tails and the
        pools saw, the step order and the prefix hashes taken."""
        from sglang_tpu.k3_programs import sglang_tails

        self.setUp()  # fresh pools, program and tails
        with (
            tpu_envs.SGLANG_TPU_K3_PROGRAM_OPT_TAIL_DIGESTS_ONCE.override(
                flags.get("digests", False)
            ),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_OPT_SPLIT_STEP_NO_WAIT.override(
                flags.get("no_wait", False)
            ),
        ):
            steps = worker.PrefillSteps(
                self.program,
                self.plan,
                table_width=128,
                kda_width=self.steps.kda_width,
                tails=TailIndex(2, PAGE, ALIGN),
                kv_pool=self.kv,
                state_pool=self.state,
            )
        events, hashed = [], []
        stub_step = self.program.step

        def step(step_input):
            events.append("step")
            return StepOutput(LoggedTokens(stub_step(step_input).tokens, events))

        def counted(fn):
            def wrapper(tokens, *args):
                hashed.append(len(tokens) if not args else args[-1])
                return fn(tokens, *args)

            return wrapper

        prompt_a = np.arange(2 * PAGE + 3000, dtype=np.int32)
        prompt_b = np.concatenate([prompt_a, np.arange(4000, dtype=np.int32) + 500_000])
        prompt_c = np.concatenate([prompt_b, np.arange(4000, dtype=np.int32) + 700_000])
        a = self._req("a", prompt_a, pool_idx=1, slot=1, pages=(1, 2, 3))
        b = self._req("b", prompt_b, pool_idx=2, slot=2, pages=(1, 2, 5))
        c = self._req("c", prompt_c, pool_idx=3, slot=3, pages=(1, 2, 6, 7))
        for pool in self.kv.raw_pools():
            pool[3].fill_(9.0)
        outputs = []
        with (
            mock.patch.object(self.program, "step", step),
            mock.patch.object(worker, "_page_digests", counted(worker._page_digests)),
            mock.patch.object(
                sglang_tails, "_page_digests", counted(sglang_tails._page_digests)
            ),
            mock.patch.object(sglang_tails, "_digest", counted(sglang_tails._digest)),
        ):
            outputs.append(steps.step([a], [2 * PAGE], [3000], self._starts()))
            outputs.append(
                steps.step([b], [2 * PAGE], [len(prompt_b) - 2 * PAGE], self._starts())
            )
            outputs.append(
                steps.step([c], [2 * PAGE], [len(prompt_c) - 2 * PAGE], self._starts())
            )
        inputs = [
            (
                sorted(step_input.finished),
                [
                    (
                        r.req_id,
                        r.computed,
                        r.scheduled,
                        [t.tolist() for t in r.block_tables],
                    )
                    for r in step_input.requests
                ],
            )
            for step_input in self.program.inputs
        ]
        tails = steps.tails
        kept = [
            None if t is None else (t.floor, t.end, t.tokens.tolist(), t.key)
            for t in tails._tails
        ]
        pools = [float(pool.float().sum()) for pool in self.kv.raw_pools()]
        pools += [float(pool.float().sum()) for pool in self.state.host_pools()]
        summary = (
            [o.tolist() for o in outputs],
            inputs,
            dict(steps.stats),
            kept,
            list(tails._lru),
            pools,
        )
        return summary, events, hashed

    def test_one_prefix_hash_a_prompt(self):
        base, events, hashed = self._turns()
        # B and C each continued the tail before them (A's, then B's).
        hits = [(2 * PAGE + n) // ALIGN * ALIGN - 2 * PAGE for n in (3000, 7000)]
        self.assertEqual(base[2]["tail_hit_tokens"], sum(hits))
        once, once_events, once_hashed = self._turns(digests=True)
        self.assertEqual(once, base)
        self.assertEqual(once_events, events)
        # Each turn hashed its prefix for the lookup and again for the record.
        self.assertEqual(len(hashed), 6)
        self.assertEqual(len(once_hashed), 3)

    def test_rest_of_a_cut_prompt_queued_before_the_read_back(self):
        base, events, _ = self._turns()
        queued, queued_events, _ = self._turns(no_wait=True)
        self.assertEqual(queued, base)
        self.assertEqual(events, ["step", "read", "step", "read"] * 3)
        self.assertEqual(queued_events, ["step", "step", "read", "read"] * 3)
        both, both_events, _ = self._turns(digests=True, no_wait=True)
        self.assertEqual(both, base)
        self.assertEqual(both_events, queued_events)


class TestIdleStepTokensOnHost(CustomTestCase):
    """A prefill step that runs no window (a cut prompt's first part) gives
    the same all -1 tokens with idle_tokens_on_host, without the first-token
    op (whose mask keeps no row when no prompt finishes)."""

    def _step(self, on_host):
        from sglang_tpu.k3_programs.kimi_k3 import prefill as prefill_mod
        from sglang_tpu.k3_programs.program import RequestInput, StepInput

        page = 512
        prefiller = prefill_mod.KimiPrefiller.__new__(prefill_mod.KimiPrefiller)
        prefiller._writer = object()
        prefiller._requests = {}
        prefiller._kda_groups = []
        prefiller.page_tokens = page
        prefiller.program = SimpleNamespace(windows=prefill_mod.WINDOWS)
        prefiller.config = SimpleNamespace(max_num_seqs=4)
        prefiller.idle_tokens_on_host = on_host
        calls = []

        def first_tokens(rows, logits, done):
            calls.append(set(done))
            sampled = torch.full((4,), 5, dtype=torch.int32)
            keep = torch.tensor([i in done for i in range(4)], dtype=torch.bool)
            return torch.where(keep, sampled, torch.full_like(sampled, -1))[
                : max(len(rows), 1), None
            ]

        prefiller._first_tokens = first_tokens
        prefiller._read_hit_states = lambda rows, hits: calls.append(len(hits))
        prefiller._blocks = lambda values: "blocks"
        block = page * prefill_mod.DCP_SIZE
        row = RequestInput(
            req_id="a",
            computed=block,
            scheduled=1024,  # cut at a tail inside the prompt's last block
            token_ids=np.arange(block + 1300, dtype=np.int32),
            num_tokens=block + 1300,
            num_prompt_tokens=block + 1300,
            block_tables=(),
        )
        with mock.patch.object(
            prefill_mod, "kda_blocks_at_length", return_value=np.zeros(3)
        ):
            out = prefiller.step(StepInput([row]))
        state = prefiller._requests["a"]
        return out.tokens.tolist(), [t for t, _ in state.skipped], state.start, calls

    def test_same_tokens_and_state_without_the_op(self):
        tokens, skipped, start, calls = self._step(on_host=False)
        self.assertEqual(
            (tokens, skipped, start), ([[-1]], [512 * 32 + 1024], 512 * 32)
        )
        self.assertEqual(calls, [1, set()])  # the hit read, then the op
        host = self._step(on_host=True)
        self.assertEqual(host[:3], (tokens, skipped, start))
        self.assertEqual(host[3], [1])  # the hit read only


if __name__ == "__main__":
    unittest.main()
