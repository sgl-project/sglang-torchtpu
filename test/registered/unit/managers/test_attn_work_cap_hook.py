"""CPU checks of the prefill attention-work cap and SGLANG_PREFILL_SPF hooks."""

import pkgutil
import unittest
from array import array
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from test_prefill_adder import TestPrefillAdder

from sglang.srt.managers.schedule_batch import NextBatchPlan, Req
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.plugins.hook_registry import HookRegistry, _propagate_patch
from sglang.srt.runtime_context import get_schedule
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attn_work_cap as awc
from sglang_tpu import spf_holdback as spf
from sglang_tpu.envs import envs
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks import attn_work_cap as hooks
from sglang_tpu.hooks.attn_work_cap import hook_specs
from sglang_tpu.hooks.chunk_grid import hook_specs as chunk_grid_hooks
from sglang_tpu.hooks.replay_chunk_fit import hook_specs as replay_chunk_fit_hooks

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

W = 400_000_000
PAGE = 256
# A page-aligned context (radix prefixes are) where 400M pairs fit 3919 tokens.
DEEP = 391 * PAGE
SCRIPT_CAP = 200_000_000


def _apply(stack: ExitStack, specs) -> None:
    """Apply through the real registry, restoring every binding afterwards."""
    for target, hook, kind in specs:
        owner_path, name = target.rsplit(".", 1)
        owner = pkgutil.resolve_name(owner_path)
        raw = vars(owner).get(name)
        original = getattr(owner, name)
        HookRegistry._apply_target(target, [(kind, hook, None)])
        wrapped = getattr(owner, name)

        def restore(
            owner=owner, name=name, raw=raw, original=original, wrapped=wrapped
        ):
            setattr(owner, name, raw)
            _propagate_patch(wrapped, original, owner)

        stack.callback(restore)


def _running(decoding: bool) -> MagicMock:
    batch = MagicMock()
    batch.is_empty.return_value = not decoding
    batch.is_prefill_only = False
    return batch


class TestCapMath(CustomTestCase):
    def test_chunk_work(self):
        self.assertEqual(awc.chunk_attn_work(4096, 100_000), 4096 * (100_000 + 2048))
        self.assertEqual(awc.chunk_attn_work(0, 5), 0)

    def test_fit_is_the_largest_chunk_within_the_room(self):
        for ctx in (0, 1, 255, 4096, 100_000, 1_000_000):
            for room in (1, 1000, 25e6, W, 3.7e9):
                with self.subTest(ctx=ctx, room=room):
                    n = awc.attn_fit(ctx, room)
                    self.assertLessEqual(awc.chunk_attn_work(n, ctx), room)
                    self.assertGreater(awc.chunk_attn_work(n + 1, ctx), room)
        self.assertEqual(awc.attn_fit(10, 0), 0)
        self.assertEqual(awc.attn_fit(10, -5), 0)
        # 4096 tokens at ctx 100k is 418M pairs: 400M fits 3923.
        self.assertEqual(awc.attn_fit(100_000, W), 3923)

    def test_pass_work_sums_chunks(self):
        self.assertEqual(
            awc.pass_attn_work([(0, 1024), (100_000, 256)]),
            1024 * 512 + 256 * (100_000 + 128),
        )

    def test_capped_chunk_tokens(self):
        def capped(ctx, remaining, *, work=0.0, first=True, cap=W):
            return awc.capped_chunk_tokens(
                cap=cap,
                work=work,
                ctx=ctx,
                remaining=remaining,
                grid=PAGE,
                first=first,
            )

        # Fits whole: no cap.
        self.assertIsNone(capped(0, 4096))
        self.assertIsNone(capped(100_000, 3923))
        # Clipped to the largest page multiple that fits.
        self.assertEqual(capped(100_000, 4096), 3840)
        self.assertEqual(capped(100_000, 4096, first=False), 3840)
        # Less than a page of room: the first prefill still gets one page.
        self.assertEqual(capped(10_000_000, 4096), PAGE)
        self.assertEqual(capped(100_000, 4096, work=W), PAGE)
        # A later request waits.
        self.assertEqual(capped(10_000_000, 4096, first=False), 0)
        self.assertEqual(capped(0, 4096, work=W, first=False), 0)
        # A short rest that fits is never cut, whatever the page.
        self.assertIsNone(capped(0, 10, work=W - 100, first=False))

    def test_batch_shows_decode(self):
        def batch(mode, tokens, extend=False, plan=None):
            return SimpleNamespace(
                forward_mode=mode,
                global_num_tokens=tokens,
                is_extend_in_batch=extend,
                mixed_verify=plan,
            )

        self.assertFalse(awc.batch_shows_decode(None))
        self.assertTrue(awc.batch_shows_decode(batch(ForwardMode.IDLE, [0, 12, 0])))
        self.assertTrue(awc.batch_shows_decode(batch(ForwardMode.DECODE, [24, 0])))
        self.assertTrue(
            awc.batch_shows_decode(batch(ForwardMode.TARGET_VERIFY, [24, 0]))
        )
        self.assertFalse(awc.batch_shows_decode(batch(ForwardMode.IDLE, [0, 0])))
        # Extend steps (this rank prefilling or idle beside one) do not tell.
        self.assertIsNone(awc.batch_shows_decode(batch(ForwardMode.EXTEND, [512, 0])))
        self.assertIsNone(
            awc.batch_shows_decode(batch(ForwardMode.IDLE, [0, 512], extend=True))
        )
        self.assertIsNone(awc.batch_shows_decode(batch(ForwardMode.DECODE, None)))
        # A mixed prefill + verify step carries every rank's verify count.
        for verify, seen in (((0, 3), True), ((0, 0), False)):
            plan = SimpleNamespace(global_verify_bs=verify)
            self.assertIs(
                awc.batch_shows_decode(
                    batch(ForwardMode.EXTEND, [512, 9], extend=True, plan=plan)
                ),
                seen,
            )


class TestPassScope(CustomTestCase):
    def _scheduler(self, *, dp=True, seen=None):
        scheduler = SimpleNamespace(require_mlp_sync=dp)
        if seen is not None:
            setattr(scheduler, hooks._DECODE_SEEN, seen)
        return scheduler

    def _cap_seen_by_pass(self, scheduler, running_batch):
        seen = []

        def original(sched, prefill_delayer_single_pass=None, running_batch=None):
            seen.append(hooks._Pass.cap)
            return None, running_batch

        hooks.cap_prefill_pass(
            original,
            scheduler,
            prefill_delayer_single_pass=None,
            running_batch=running_batch,
        )
        self.assertEqual(hooks._Pass.cap, 0)
        return seen[0]

    def test_off_by_default(self):
        self.assertEqual(envs.SGLANG_DP_ATTN_WORK_CAP.get(), 0)
        self.assertFalse(envs.SGLANG_PREFILL_SPF.get())
        for decoding in (False, True):
            self.assertEqual(
                self._cap_seen_by_pass(self._scheduler(seen=True), _running(decoding)),
                0,
            )

    def test_cap_needs_a_decoder_on_some_rank(self):
        with envs.SGLANG_DP_ATTN_WORK_CAP.override(W):
            cases = (
                # (DP attention, some rank decoded last step, local decode, cap)
                (True, None, False, 0),
                (True, False, False, 0),
                (True, True, False, W),
                (True, False, True, W),
                (False, None, True, W),
                (False, True, False, 0),  # no DP: the flag is never consulted
            )
            for dp, seen, local, cap in cases:
                with self.subTest(dp=dp, seen=seen, local=local):
                    self.assertEqual(
                        self._cap_seen_by_pass(
                            self._scheduler(dp=dp, seen=seen), _running(local)
                        ),
                        cap,
                    )

    def test_prefill_only_running_batch_does_not_decode(self):
        batch = _running(True)
        batch.is_prefill_only = True
        with envs.SGLANG_DP_ATTN_WORK_CAP.override(W):
            self.assertEqual(self._cap_seen_by_pass(self._scheduler(), batch), 0)

    def test_pass_state_is_cleared_on_error(self):
        def original(sched, **kwargs):
            raise RuntimeError("boom")

        with envs.SGLANG_DP_ATTN_WORK_CAP.override(W):
            with self.assertRaises(RuntimeError):
                hooks.cap_prefill_pass(
                    original, self._scheduler(), running_batch=_running(True)
                )
        self.assertEqual(hooks._Pass.cap, 0)

    def test_tracks_decode_across_steps(self):
        scheduler = self._scheduler()

        def step(batch):
            plan = NextBatchPlan(batch_to_run=batch, running_batch=MagicMock())
            self.assertIsNone(hooks.track_dp_decode(plan, scheduler, batch, None))
            return getattr(scheduler, hooks._DECODE_SEEN, None)

        decode = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            global_num_tokens=[0, 4],
            is_extend_in_batch=False,
            mixed_verify=None,
        )
        extend = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_tokens=[2048, 0],
            is_extend_in_batch=True,
            mixed_verify=None,
        )
        # Off: nothing recorded.
        self.assertIsNone(step(decode))
        with envs.SGLANG_DP_ATTN_WORK_CAP.override(W):
            self.assertTrue(step(decode))
            self.assertTrue(step(extend))  # kept through an extend step
            self.assertFalse(step(None))  # every rank idle
            self.assertFalse(step(extend))


class TestCappedAdder(TestPrefillAdder):
    """Reuses TestPrefillAdder's fixtures; its tests are dropped below."""

    def setUp(self):
        super().setUp()
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_token_allocator.available_size.return_value = 1 << 20
        self.mock_token_allocator.full_available_size.return_value = 1 << 20
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        _apply(self.stack, hook_specs())

    def _adder(self, rem_chunk_tokens=4096):
        return self.create_adder(
            self.create_running_batch(),
            page_size=PAGE,
            rem_chunk_tokens=rem_chunk_tokens,
            rem_input_tokens=1 << 20,
        )

    def _req(self, rid, new_tokens, prefix_len=0):
        req = self.create_shared_req(rid)
        req.prefix_len = prefix_len
        req.full_untruncated_fill_ids = list(range(prefix_len + new_tokens))
        return req

    def _add(self, adder, req, has_chunked_req=False, chunk_tokens_cap=None):
        return adder.add_one_req(
            req,
            has_chunked_req=has_chunked_req,
            truncation_align_size=None,
            chunk_tokens_cap=chunk_tokens_cap,
        )

    @staticmethod
    def _policy():
        return SchedulePolicy(
            policy="fcfs",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def _resume(self, adder, req):
        adder.chunked_req_limit = self._policy().shortest_prefill_chunk_limit(
            req, [], adder.rem_chunk_tokens, adder.page_size, processed_tokens=0
        )
        return adder.add_chunked_req(req)

    def test_registered(self):
        for spec in hook_specs():
            self.assertIn(spec, HOOKS)

    def test_no_cap_outside_a_capped_pass(self):
        adder = self._adder()
        req = self._req("deep", 4096, prefix_len=DEEP)
        self._add(adder, req)
        self.assertEqual(req.extend_len, 4096)
        self.assertIsNone(adder.new_chunked_req)

    def test_clips_a_deep_chunk_and_ends_the_pass(self):
        with hooks.capped_pass(W):
            adder = self._adder()
            req = self._req("deep", 4096, prefix_len=DEEP)
            res = self._add(adder, req)
            behind = self._req("short", 16)
            later = self._add(adder, behind)
        self.assertEqual(req.extend_len, 3840)
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(res, AddReqResult.OTHER)  # chunk budget closed
        self.assertNotEqual(later, AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [req])

    def test_fresh_and_shallow_chunks_keep_the_chunk_size(self):
        """The cap only lowers chunks: chunked_prefill_size still bounds them."""
        with hooks.capped_pass(W):
            adder = self._adder()
            req = self._req("fresh", 8192)
            self._add(adder, req)
        self.assertEqual(req.extend_len, 4096)
        self.assertIs(adder.new_chunked_req, req)

    def test_keeps_a_tighter_request_cap(self):
        with hooks.capped_pass(W):
            adder = self._adder()
            req = self._req("deep", 4096, prefix_len=DEEP)
            self._add(adder, req, chunk_tokens_cap=1024)
        self.assertEqual(req.extend_len, 1024)

    def test_first_prefill_gets_a_page(self):
        with hooks.capped_pass(1_000_000):
            adder = self._adder()
            req = self._req("very-deep", 4096, prefix_len=DEEP)
            self._add(adder, req)
        self.assertEqual(req.extend_len, PAGE)
        self.assertEqual(adder.can_run_list, [req])

    def test_capped_cuts_land_on_the_chunk_grid(self):
        """SGLANG_TPU_CHUNK_GRID=128: the first prefill's minimum is one grid
        step and a clipped chunk is a grid multiple, not a page multiple."""
        with envs.SGLANG_TPU_CHUNK_GRID.override(128), ExitStack() as stack:
            _apply(stack, chunk_grid_hooks())
            with hooks.capped_pass(1_000_000):
                adder = self._adder()
                req = self._req("very-deep", 4096, prefix_len=DEEP)
                self._add(adder, req)
            self.assertEqual(req.extend_len, 128)
            with hooks.capped_pass(W):
                adder = self._adder()
                req = self._req("deep", 4096, prefix_len=DEEP)
                self._add(adder, req)
            self.assertEqual(req.extend_len % 128, 0)
            self.assertGreaterEqual(req.extend_len, 3840)
            self.assertIs(adder.new_chunked_req, req)

    def test_later_request_waits_without_a_page_of_room(self):
        with hooks.capped_pass(1_000_000):
            adder = self._adder()
            first = self._req("fresh", 1024)  # 524,288 pairs
            self.assertEqual(self._add(adder, first), AddReqResult.CONTINUE)
            fits = self._req("tiny", 8, prefix_len=1024)  # 8,224 pairs
            self.assertEqual(self._add(adder, fits), AddReqResult.CONTINUE)
            deep = self._req("deep", 1024, prefix_len=DEEP)
            self.assertEqual(self._add(adder, deep), AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [first, fits])
        self.assertIsNone(deep.extend_end)
        self.assertEqual(first.extend_len, 1024)
        self.assertEqual(fits.extend_len, 8)

    def test_resumed_chunk_keeps_its_slot(self):
        """An in-progress chunked request runs first, clipped but at least one
        page; requests behind it run only if they fit whole in the room left."""
        with hooks.capped_pass(W):
            adder = self._adder(rem_chunk_tokens=8192)
            cont = self._req("continuation", 20_000, prefix_len=DEEP)
            self.assertIs(self._resume(adder, cont), cont)
            self.assertEqual(cont.extend_len, 3840)
            short = self._req("short", 1024)  # 524,288 pairs fit the 8.3M left
            self.assertEqual(
                self._add(adder, short, has_chunked_req=True), AddReqResult.CONTINUE
            )
            long = self._req("long", 4096, prefix_len=50_176)
            self._add(adder, long, has_chunked_req=True)
        self.assertEqual(adder.can_run_list, [cont, short])
        self.assertIsNone(long.extend_end)

        with hooks.capped_pass(1_000_000):
            adder = self._adder()
            cont = self._req("continuation", 20_000, prefix_len=DEEP)
            self._resume(adder, cont)
        self.assertEqual(cont.extend_len, PAGE)

    def test_shared_chunk_limit_is_capped(self):
        """Core's prefill chunk sharer sets the continuing chunk's limit
        without shortest_prefill_chunk_limit: the cap still clips it, and
        without the sharer the limit is capped once, as before."""
        cont = self._req("continuation", 20_000, prefix_len=DEEP)
        shared = SchedulePolicy(
            policy="fcfs",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=1024,
        )
        for policy in (shared, self._policy()):
            with self.subTest(sharer=policy is shared):

                def limit():
                    return policy.continuing_chunk_limit(
                        cont, [], 8192, PAGE, processed_tokens=0
                    )

                self.assertIsNone(limit())
                with hooks.capped_pass(W):
                    self.assertEqual(limit(), 3840)

    def test_resumed_chunk_that_fits_is_untouched(self):
        with hooks.capped_pass(W):
            adder = self._adder()
            cont = self._req("continuation", 2048, prefix_len=1024)
            self.assertIsNone(self._resume(adder, cont))
        self.assertEqual(cont.extend_len, 2048)
        self.assertIsNone(adder.chunked_req_limit)

    def test_cuts_land_on_the_truncation_alignment(self):
        """Page 128 with 256-token truncation alignment: the minimum and the
        clipped chunk are legal cuts, not rounded to nothing by core."""
        for cap, prefix, extend in ((1_000_000, DEEP, 256), (250_000, 0, 512)):
            with self.subTest(cap=cap), hooks.capped_pass(cap):
                adder = self.create_adder(
                    self.create_running_batch(),
                    page_size=128,
                    rem_chunk_tokens=4096,
                    rem_input_tokens=1 << 20,
                )
                req = self._req("aligned", 8192, prefix_len=prefix)
                adder.add_one_req(req, has_chunked_req=False, truncation_align_size=256)
                self.assertEqual(req.extend_len, extend)
                self.assertEqual(adder.can_run_list, [req])

    def test_ignore_eos_without_radix_cache_is_capped(self):
        """Core admits these through add_one_req_ignore_eos, which takes no
        chunk_tokens_cap: the cap goes through the chunk budget."""
        self.mock_tree_cache.disable = True

        def admit():
            adder = self._adder()
            req = self._req("ignore-eos", 4096)
            req.origin_input_ids = list(range(4096))
            req.sampling_params.ignore_eos = True
            res = self._add(adder, req)
            return adder, req, res

        _, req, _ = admit()
        self.assertEqual(req.extend_len, 4096)  # uncapped pass
        with hooks.capped_pass(1_000_000):
            adder, req, res = admit()
        self.assertEqual(req.extend_len, 1280)  # 1414 fit, page floored
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(adder.rem_chunk_tokens, 0)
        self.assertEqual(res, AddReqResult.OTHER)
        self.assertLessEqual(awc.chunk_attn_work(1280, 0), 1_000_000)

    def test_declined_host_load_back_stays_capped(self):
        """The cap holds whether the host-cache load-back delivers the promised
        prefix or nothing (core then re-selects behind the resident prefix)."""
        for loaded, prefix, extend in ((0, DEEP, 3840), (50_176, DEEP + 50_176, 100)):
            with self.subTest(loaded=loaded), hooks.capped_pass(W):
                adder = self._adder()
                req = self._req("host-hit", 50_176 + 100, prefix_len=DEEP)
                req.host_hit_length = 50_176
                req.best_match_node = req.last_node
                req.needs_host_load_back.return_value = True
                self.mock_tree_cache.init_load_back.return_value = (
                    loaded,
                    req.last_node,
                )
                self._add(adder, req)
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual((req.prefix_len, req.extend_len), (prefix, extend))
                self.assertLessEqual(awc.chunk_attn_work(extend, prefix), W)

    def _scripted_pass(self, *, decoding: bool):
        """One scheduler-shaped pass (resumed chunk, then the queue) through the
        pass hook. Returns what it admitted and the budgets it left."""
        adder = self._adder()
        cont = self._req("continuation", 2000, prefix_len=120_064)
        queue = [
            self._req("hit", 512, prefix_len=60_160),
            self._req("fresh", 300),
            self._req("deep", 4096, prefix_len=200_192),
            self._req("after", 64),
        ]
        policy = self._policy()

        def raw(scheduler, prefill_delayer_single_pass=None, running_batch=None):
            adder.chunked_req_limit = policy.shortest_prefill_chunk_limit(
                cont, queue, adder.rem_chunk_tokens, adder.page_size, processed_tokens=0
            )
            adder.add_chunked_req(cont)
            for req in queue:
                if self._add(adder, req, has_chunked_req=True) != AddReqResult.CONTINUE:
                    break
            return None, running_batch

        hooks.cap_prefill_pass(
            raw,
            SimpleNamespace(require_mlp_sync=True),
            prefill_delayer_single_pass=None,
            running_batch=_running(decoding),
        )
        return (
            [(r.rid, r.prefix_len, r.extend_len) for r in adder.can_run_list],
            adder.rem_chunk_tokens,
            adder.rem_input_tokens,
            adder.rem_total_tokens,
        )

    def test_off_matches_core_on_a_scripted_queue(self):
        hooked_off = self._scripted_pass(decoding=True)
        with envs.SGLANG_DP_ATTN_WORK_CAP.override(SCRIPT_CAP):
            no_decoder = self._scripted_pass(decoding=False)
            capped = self._scripted_pass(decoding=True)
        self.stack.close()  # core alone
        core = self._scripted_pass(decoding=True)
        self.assertEqual(hooked_off, core)
        self.assertEqual(no_decoder, core)
        self.assertEqual(
            [rid for rid, _, _ in core[0]], ["continuation", "hit", "fresh"]
        )
        # Capped: the continuation's 2000 tokens at ctx 120k (242M pairs) are
        # cut to 1536, and the hit behind it has less than a page of room.
        self.assertEqual(capped[0], [("continuation", 120_064, 1536)])
        work = awc.pass_attn_work((ctx, n) for _, ctx, n in capped[0])
        self.assertLessEqual(work, SCRIPT_CAP)


class TestSpfHoldback(TestCappedAdder):
    """SGLANG_TPU_SPF_HOLDBACK_FIX: core's shortest-prefill-first hold-back of
    a resumed chunked request with escapes from observed admission outcomes,
    driven the way the scheduler drives a prefill pass (calc_priority, the
    hooked limit, add_chunked_req, then init_next_round_input + add_one_req
    per waiting request) with the replay admission hooks composed as in
    production. Waiting requests are real Reqs matched against a real
    (simulated) radix tree."""

    BUDGET = 2048

    def setUp(self):
        super().setUp()
        _apply(self.stack, replay_chunk_fit_hooks())
        spf._Stats.reset()
        self.addCleanup(spf._Stats.reset)
        self._next_token = 0
        self.policy = self._spf_policy()

    @staticmethod
    def _spf_policy(priority=False, factor=0.0, policy="shortest-prefill-first"):
        # A real policy per rank; its escape state lives on the instance.
        return SchedulePolicy(
            policy=policy,
            tree_cache=RadixCache.create_simulated(page_size=PAGE),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=priority,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=factor,
        )

    def _server_args(self, **kwargs):
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(**kwargs)
        override.install()
        self.addCleanup(override.restore)

    def _waiting(self, rid, uncached, cached=0, *, init=False, policy=None):
        """A real Req of ``cached + uncached`` fresh tokens whose first
        ``cached`` are in the policy's radix tree. ``init``: its fill ids and
        prefix already set up (as after an earlier pass); else as it arrives."""
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        tree = (policy or self.policy).tree_cache
        start = self._next_token
        self._next_token += cached + uncached + 1
        tokens = array("q", range(start, start + cached + uncached))
        if cached:
            tree.insert(
                InsertParams(
                    key=RadixKey(token_ids=tokens[:cached], extra_key=None),
                    value=torch.zeros(cached, dtype=torch.int64),
                )
            )
        req = Req(rid, "", tokens, SamplingParams(max_new_tokens=16))
        req.arrival_processed_tokens = 0
        if init:
            req.init_next_round_input(tree)
        return req

    def _pass_adder(self, budget):
        # As the scheduler builds it.
        return self.create_adder(
            self.create_running_batch(),
            page_size=PAGE,
            rem_chunk_tokens=budget,
            rem_input_tokens=1 << 20,
            prefill_max_requests=get_schedule().prefill_max_requests,
        )

    def _one_pass(
        self, policy, cont, queue, budget, cap, processed=0, refuse=None, core=None
    ):
        """One scheduler-shaped pass. ``refuse``: a rid (or a set of rids) the
        scheduler stops at before trying it (an outside refusal, e.g. no
        request slot). ``core``: a list that gets core's
        limit for this pass (the hook with the fix off)."""
        refused = {refuse} if isinstance(refuse, str) else set(refuse or ())
        queue[:] = policy.calc_priority(queue, processed_tokens=processed)
        with hooks.capped_pass(cap):
            adder = self._pass_adder(budget)
            if core is not None:
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(False):
                    core.append(
                        policy.shortest_prefill_chunk_limit(
                            cont, queue, budget, PAGE, processed_tokens=processed
                        )
                    )
            adder.chunked_req_limit = policy.shortest_prefill_chunk_limit(
                cont,
                queue,
                adder.rem_chunk_tokens,
                adder.page_size,
                processed_tokens=processed,
            )
            adder.add_chunked_req(cont)
            for req in list(queue):
                if req.rid in refused:
                    break
                req.init_next_round_input(policy.tree_cache)
                result = self._add(adder, req, has_chunked_req=True)
                if result != AddReqResult.CONTINUE:
                    break
        return adder

    def _passes(self, cont, queue, n, *, budget=BUDGET, cap=0, refuse=None):
        """Run ``n`` passes; returns per pass (limit, chunk tokens, admitted
        rids). Admitted requests leave the queue."""
        out = []
        processed = 0
        for _ in range(n):
            adder = self._one_pass(
                self.policy, cont, queue, budget, cap, processed, refuse=refuse
            )
            admitted = [r for r in adder.can_run_list if r is not cont]
            for r in admitted:
                queue.remove(r)
            chunk = cont.extend_len
            out.append((adder.chunked_req_limit, chunk, [r.rid for r in admitted]))
            processed += sum(r.extend_len for r in adder.can_run_list)
            cont.prefix_len += chunk
            cont.extend_end = None
        return out

    def _cont(self, prefix=10_240, remaining=200_000, rid="long"):
        return self._req(rid, remaining, prefix_len=prefix)

    def test_core_reserves_replay_rows(self):
        """M1 (a replay hit held every pass and never admitted) is gone from
        core: since sglang#46063 core reserves ceil_page(uncached) plus the 128
        replay rows. 1730 behind 40,192 cached (1792 + 128 > 2048 - 256) is
        not held, so the chunk keeps the budget; 1000 (1024 + 128) is held,
        the chunk keeps 768 and the hit is admitted in the room."""
        self._server_args(enable_encoder_swa_bounded_replay=True)
        cases = (
            (1730, [(None, self.BUDGET, [])] * 6, 1),
            (1000, [(768, 768, ["hit"])] + [(None, self.BUDGET, [])] * 5, 0),
        )
        for uncached, expected, left in cases:
            with self.subTest(uncached=uncached):
                queue = [self._waiting("hit", uncached, cached=40_192)]
                passes = self._passes(self._cont(), queue, 6)
                self.assertEqual(passes, expected)
                self.assertEqual(len(queue), left)

    def test_backoff_windows(self):
        self.assertEqual(
            [spf.backoff_passes(k) for k in range(1, 8)],
            [16, 32, 64, 128, 256, 256, 256],
        )

    def test_unused_hold_backs_off_and_is_held_again(self):
        """On: a request the scheduler never reaches (1730 tokens, 1792 held,
        256 left) is held 4 shortening passes without being admitted, left
        out 16 passes (full budget), held again 4, then left out 32."""
        queue = [self._waiting("hit", 1730)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = self._passes(self._cont(), queue, 26, refuse="hit")
        self.assertEqual(
            [p[:2] for p in passes],
            [(256, 256)] * 4
            + [(None, self.BUDGET)] * 16
            + [(256, 256)] * 4
            + [(None, self.BUDGET)] * 2,
        )
        self.assertEqual(spf._Stats.backoffs, 2)
        self.assertEqual(spf._Stats.unused_holds, 8)

    def test_waste_over_one_long_chunk_stays_bounded(self):
        """The held request is refused for the whole chunk (550 passes):
        backoff and re-hold waste 4 passes per window, and the doubling
        windows (capped at 256) bound the windows, so a hold wasted every
        pass does not come back."""
        n = 550
        cont = self._cont()
        cont.full_untruncated_fill_ids = array(
            "q", range(cont.prefix_len + n * self.BUDGET + 1)
        )
        queue = [self._waiting("hit", 1730)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = self._passes(cont, queue, n, refuse="hit")
        wasted = sum(p[0] is not None for p in passes)
        # Windows 16+32+64+128+256 after holds of 4: re-held 5 times.
        self.assertEqual(wasted, 6 * 4)
        self.assertLessEqual(wasted, 4 * (2 + n // spf.MAX_BACKOFF_PASSES + 5))

    def _waste_bound(self, n):
        """Wasted passes allowed in ``n`` passes once the episode cools down:
        2N per window, each window followed by its productive passes."""
        waste = passes = 0
        j = 1
        while passes < n:
            w = min(8, n - passes)
            waste += w
            passes += w + spf.backoff_passes(j)
            j += 1
        return waste

    def _waste_over(self, k, n=550):
        self.policy = self._spf_policy()
        spf._Stats.reset()
        cont = self._cont()
        cont.full_untruncated_fill_ids = array(
            "q", range(cont.prefix_len + n * self.BUDGET + 1)
        )
        queue = [self._waiting(f"hit-{i}", 1730) for i in range(k)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = self._passes(cont, queue, n, refuse={r.rid for r in queue})
        return sum(p[0] is not None for p in passes)

    def test_many_requests_that_never_fit_stay_bounded(self):
        """K requests that are never admitted (no request slot), held one at
        a time: after 2N wasted passes in a row the episode cools down, so the
        waste per window is about 2N whatever K (core: every one of 550
        passes)."""
        n = 550
        wasted = {k: self._waste_over(k, n) for k in (1, 10, 31, 65)}
        self.assertEqual(wasted[1], 24)
        for k in (10, 31, 65):
            self.assertLessEqual(wasted[k], self._waste_bound(n), msg=f"K={k}")

    def _pass_with_memory(self, cont, queue, available, core=None, refuse=None):
        self.mock_token_allocator.available_size.return_value = available
        self.mock_token_allocator.full_available_size.return_value = available
        adder = self._one_pass(
            self.policy, cont, queue, self.BUDGET, 0, refuse=refuse, core=core
        )
        ran = cont in adder.can_run_list
        if ran:
            cont.prefix_len += cont.extend_len
            cont.extend_end = None
        return adder, ran

    def test_memory_blocked_passes_are_not_counted(self):
        """The continuation parked (no memory), cut to 512 by memory, or given
        exactly the SPF limit (1536) by memory for 4 passes: the hold cost it
        nothing, so nothing backs off; once memory returns the result is
        core's (1536, waiter admitted)."""
        for available in (0, 512, 1536):
            with self.subTest(available=available):
                self.policy = self._spf_policy()
                spf._Stats.reset()
                cont = self._waiting("long", 200_000, cached=10_240, init=True)
                queue = [self._waiting("w", 512)]
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                    for _ in range(4):
                        self._pass_with_memory(cont, queue, available)
                    core = []
                    adder, _ = self._pass_with_memory(cont, queue, 1 << 20, core)
                self.assertEqual(adder.chunked_req_limit, core[0])
                self.assertEqual(core[0], 1536)
                self.assertIn(queue[0], adder.can_run_list)
                self.assertEqual(spf._Stats.backoffs, 0)

    def _swa_budget_case(self, make_budget, restore):
        """Four passes under a memory budget whose fit_chunk caps the chunk at
        1536 (the SPF limit), then memory returns."""
        original_adder = self._pass_adder

        def adder_with_budget(budget):
            adder = original_adder(budget)
            adder.is_hybrid_swa = True
            adder.memory_budget = make_budget()
            return adder

        self._pass_adder = adder_with_budget
        cont = self._cont()
        queue = [self._waiting("w", 512)]
        probe = adder_with_budget(self.BUDGET)
        fitted = probe.memory_budget.fit_chunk(
            cont, extend_input_len=200_000, max_new_tokens=16, chunk_limit=self.BUDGET
        )
        self.assertEqual(fitted, 1536)
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            prior = self._passes(cont, queue, 4)
            restore()
            after = self._passes(cont, queue, 1)
        self.assertEqual(prior, [(1536, 1536, [])] * 4)
        self.assertEqual(after, [(1536, 1536, ["w"])])
        self.assertEqual(spf._Stats.backoffs, 0)

    def test_swa_fit_chunk_ceiling_is_not_counted(self):
        """SWA window 256 with 2048 window tokens: the initial memory ceiling
        is 1792 but fit_chunk gives the chunk 1536 with or without the hold,
        so those passes are not charged."""
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        alloc = self.mock_token_allocator
        self.mock_tree_cache.sliding_window_size = 256
        alloc.swa_available_size.return_value = 2048
        alloc.size_swa = 1 << 20

        def restore():
            alloc.swa_available_size.return_value = 1 << 20

        self._swa_budget_case(
            lambda: SWAPrefillBudget(alloc, self.mock_tree_cache), restore
        )

    def test_shared_swa_fit_chunk_ceiling_is_not_counted(self):
        """The TPU shared SWA pool: the initial ceiling is the full budget but
        fit_chunk gives the chunk 1536, so those passes are not charged."""
        from sglang_tpu.unified_kv_pool import _shared_swa_prefill_budget_cls

        alloc = self.mock_token_allocator
        self.mock_tree_cache.sliding_window_size = 256
        capacity = [3584]
        alloc.can_reserve.side_effect = lambda full, swa, **kw: (
            full + swa <= capacity[0]
        )
        alloc.swa_available_size.return_value = 1 << 20

        def restore():
            capacity[0] = 1 << 20

        self._swa_budget_case(
            lambda: _shared_swa_prefill_budget_cls()(alloc, self.mock_tree_cache),
            restore,
        )

    def test_unknown_ceiling_is_never_charged(self):
        """dLLM, sharded KV alignment, or a memory budget that raises: the
        observation is recorded for the resumed request but its no-hold
        ceiling is unknown, so nothing is charged. Unarmed, nothing is
        recorded at all."""
        import weakref

        cont = self._cont()
        for case in ("dllm", "kv_shard", "raises"):
            with self.subTest(case=case):
                adder = self._pass_adder(self.BUDGET)
                if case == "dllm":
                    adder.dllm_config = object()
                elif case == "kv_shard":
                    adder.kv_shard_granule = PAGE
                else:
                    adder.memory_budget.fit_chunk = MagicMock(
                        side_effect=RuntimeError("boom")
                    )
                # Not armed by chunk_limit: no observation.
                spf._Observed.ref = spf._Observed.want = None
                spf.observe_chunk_memory(adder, cont)
                self.assertIsNone(spf._Observed.ref)
                # Armed: recorded for this request, with an unknown ceiling.
                spf._Observed.want = weakref.ref(cont)
                spf.observe_chunk_memory(adder, cont)
                self.assertIsNone(spf._Observed.want)
                self.assertIs(spf._Observed.ref(), cont)
                self.assertIsNone(spf._Observed.mem)
                self.assertIsNone(spf._observed_memory(cont))
                self.assertIsNone(spf._Observed.ref)  # consumed

    def test_observation_follows_the_hold_back(self):
        """The chunk is observed exactly when chunk_limit handled it: on with
        SPF (recorded, 2048 with ample memory); not when the fix is off, the
        policy is bypassed, MAX_IDLE_PASSES=0, or the armed request is another
        one; _Stats.reset disarms."""
        import weakref

        cont = self._cont()
        queue = [self._waiting("w", 512)]
        for name, policy, on, idle, observed in (
            ("on", self._spf_policy(), True, 4, True),
            ("off", self._spf_policy(), False, 4, False),
            ("lpm", self._spf_policy(policy="lpm"), True, 4, False),
            ("idle0", self._spf_policy(), True, 0, False),
        ):
            with self.subTest(case=name):
                self.policy = policy
                spf._Observed.ref = spf._Observed.want = None
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(on):
                    with envs.SGLANG_TPU_SPF_HOLDBACK_MAX_IDLE_PASSES.override(idle):
                        self._passes(cont, queue, 1, refuse="w")
                if observed:
                    self.assertIs(spf._Observed.ref(), cont)
                    self.assertEqual(spf._Observed.mem, self.BUDGET)
                else:
                    self.assertIsNone(spf._Observed.ref)
        # Armed for another request: nothing recorded, and disarmed.
        other = self._cont(rid="other")
        adder = self._pass_adder(self.BUDGET)
        spf._Observed.ref = None
        spf._Observed.want = weakref.ref(other)
        spf.observe_chunk_memory(adder, cont)
        self.assertIsNone(spf._Observed.ref)
        self.assertIsNone(spf._Observed.want)
        # _Stats.reset disarms.
        spf._Observed.want = weakref.ref(cont)
        spf._Stats.reset()
        self.assertIsNone(spf._Observed.want)
        spf.observe_chunk_memory(adder, cont)
        self.assertIsNone(spf._Observed.ref)

    def test_parked_pass_ends_the_episode_waste_run(self):
        """Seven wasted passes, a parked pass, one more wasted pass: no run of
        8, so no cooldown; a healthy newcomer is held and admitted as core
        does (1792)."""
        cont = self._cont(remaining=500_000)
        queue = [self._waiting("bad-a", 1730), self._waiting("bad-b", 1730)]
        bad = {"bad-a", "bad-b"}
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            self._passes(cont, queue, 7, refuse=bad)
            _, ran = self._pass_with_memory(cont, queue, 0, refuse=bad)
            self.assertFalse(ran)
            self._pass_with_memory(cont, queue, 1 << 20, refuse=bad)
            queue.append(self._waiting("healthy", 256))
            after = self._passes(cont, queue, 1, refuse=bad)
        self.assertEqual(after, [(1792, 1792, ["healthy"])])
        self.assertEqual(spf._Stats.cooldowns, 0)

    def test_admitted_then_retracted_waiter_starts_clean(self):
        """Held 3 passes without admission, admitted on the 4th, then retracted
        and requeued (same object): its history is gone, the result is core's."""
        cont = self._waiting("long", 200_000, cached=10_240, init=True)
        waiter = self._waiting("w", 512)
        queue = [waiter]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            self.assertEqual(
                self._passes(cont, queue, 3, refuse="w"), [(1536, 1536, [])] * 3
            )
            self.assertEqual(self._passes(cont, queue, 1), [(1536, 1536, ["w"])])
            waiter.output_ids.append(1)
            waiter.reset_for_retract()
            queue.append(waiter)
            core = []
            adder = self._one_pass(self.policy, cont, queue, self.BUDGET, 0, core=core)
        self.assertEqual(adder.chunked_req_limit, core[0])
        self.assertIn(waiter, adder.can_run_list)
        self.assertEqual(spf._Stats.backoffs, 0)

    def test_cancellation_mid_streak_and_mid_backoff(self):
        cont = self._cont()
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            # Mid-streak: cancelled after 2 holds; a newcomer gets its own 4.
            queue = [self._waiting("a", 512)]
            self._passes(cont, queue, 2, refuse="a")
            queue[:] = [self._waiting("b", 512)]
            limits = [p[0] for p in self._passes(cont, queue, 5, refuse="b")]
            self.assertEqual(limits, [1536] * 4 + [None])
            # Mid-backoff: cancelled while left out; its state is dropped.
            queue.clear()
            self._passes(cont, queue, 1)
            self.assertEqual(getattr(self.policy, spf._STATE).waiters, {})
            queue.append(self._waiting("c", 512))
            limits = [p[0] for p in self._passes(cont, queue, 2, refuse="c")]
            self.assertEqual(limits, [1536] * 2)

    def test_zero_idle_passes_is_core(self):
        queue = [self._waiting("hit", 1730)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            with envs.SGLANG_TPU_SPF_HOLDBACK_MAX_IDLE_PASSES.override(0):
                passes = self._passes(self._cont(), queue, 8, refuse="hit")
        self.assertEqual([p[0] for p in passes], [256] * 8)
        self.assertFalse(hasattr(self.policy, spf._STATE))
        self.assertFalse(spf._Stats.engaged)

    def test_work_cap_deadlock_escapes(self):
        """T4096 under an 800M cap, chunk at ctx 150k: the head's own work
        (1000 at ctx 600k: 600M) never fits beside the 3072-token chunk core's
        hold-back leaves, so the cap refuses it every pass. On, it is left out
        after 4 passes."""
        cap = 800_000_000
        ctx = 586 * PAGE  # 150,016: 4096 tokens are 623M pairs

        def run(n):
            queue = [self._waiting("head", 1000, cached=600_064)]
            return self._passes(self._cont(prefix=ctx), queue, n, budget=4096, cap=cap)

        self.assertEqual(run(4), [(3072, 3072, [])] * 4)
        self.policy = self._spf_policy()
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = run(12)
        self.assertEqual([p[1] for p in passes], [3072] * 4 + [4096] * 8)
        self.assertTrue(all(not p[2] for p in passes))

    def test_partial_admission_does_not_hide_an_unused_hold(self):
        """Budget 2048: a fresh 256-token A (a new one every pass) is admitted
        while the scheduler stops before the 1536-token B every pass. B's
        reservation is left out after 4 passes; A keeps its own."""
        cont = self._cont()
        queue = [self._waiting("a0", 256), self._waiting("b", 1536)]
        limits = []
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            for k in range(1, 23):
                ((limit, _, admitted),) = self._passes(cont, queue, 1, refuse="b")
                self.assertEqual(admitted, [f"a{k - 1}"])
                limits.append(limit)
                queue.append(self._waiting(f"a{k}", 256))
        # A's used holds are productive passes: B's window runs out and B is
        # held again.
        self.assertEqual(limits, [256] * 4 + [1792] * 16 + [256] * 2)

    def test_left_out_request_recovers_beside_used_holds(self):
        """Aging 0, a fresh A admitted every pass; B refused 4 passes, then no
        longer: B is held again after its window and admitted (it stayed out
        for good when only unshortened passes counted)."""
        cont = self._cont()
        b = self._waiting("b", 1536)
        queue = [self._waiting("a0", 256), b]
        admitted_at = None
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            for k in range(1, 4 + 4 * spf.BACKOFF_PASSES + 2):
                refuse = "b" if k <= 4 else None
                ((_, _, admitted),) = self._passes(cont, queue, 1, refuse=refuse)
                if "b" in admitted:
                    admitted_at = k
                    break
                queue.append(self._waiting(f"a{k}", 256))
        self.assertEqual(admitted_at, 4 + spf.BACKOFF_PASSES + 1)

    def test_parked_passes_do_not_run_the_window_and_the_deadline_ends_it(self):
        """A never-admitted request left out: passes where the chunk is parked
        (no memory) do not count down its window; however many there are, the
        window ends 4x its length (64 passes) after it started."""
        for parked in (3, 70):
            with self.subTest(parked=parked):
                self.policy = self._spf_policy()
                cont = self._cont()
                queue = [self._waiting("hit", 1730)]
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                    limits = [p[0] for p in self._passes(cont, queue, 5, refuse="hit")]
                    self.assertEqual(limits, [256] * 4 + [None])
                    for _ in range(parked):
                        adder, ran = self._pass_with_memory(
                            cont, queue, 0, refuse="hit"
                        )
                        self.assertFalse(ran)
                        limits.append(adder.chunked_req_limit)
                    for _ in range(20):
                        adder, _ = self._pass_with_memory(
                            cont, queue, 1 << 20, refuse="hit"
                        )
                        limits.append(adder.chunked_req_limit)
                first_hold = limits.index(256, 4)
                if parked == 3:
                    # 16 productive passes: pass 5 and 15 after the parking.
                    self.assertEqual(first_hold, 4 + 1 + parked + 15)
                else:
                    self.assertEqual(first_hold, 4 + 4 * spf.BACKOFF_PASSES)

    def test_requests_around_a_left_out_one_keep_their_holds(self):
        """The cap refuses the head 4 passes and it is left out. Then the cap
        stops applying and a 1200-token follower arrives: core holds both
        (1792); without the head the follower is held (2816) and the head,
        still first in the real queue, is admitted in that room."""
        cap = 800_000_000
        ctx = 586 * PAGE
        cont = self._cont(prefix=ctx)
        head = self._waiting("head", 1000, cached=600_064)
        queue = [head]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = self._passes(cont, queue, 5, budget=4096, cap=cap)
            self.assertEqual([p[1] for p in passes], [3072] * 4 + [4096])
            queue.append(self._waiting("follower", 1200))
            (after,) = self._passes(cont, queue, 1, budget=4096)
        self.assertEqual(after, (2816, 2816, ["head"]))

    def test_interrupted_streak_does_not_back_off(self):
        """A pass that does not hold the request (a budget dip) resets the
        streak; 4 holds in a row are needed."""
        cont = self._cont()
        queue = [self._waiting("w", 512)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            limits = [p[0] for p in self._passes(cont, queue, 3, refuse="w")]
            limits += [
                p[0] for p in self._passes(cont, queue, 1, budget=PAGE, refuse="w")
            ]
            limits += [p[0] for p in self._passes(cont, queue, 5, refuse="w")]
        self.assertEqual(limits, [1536] * 3 + [None] + [1536] * 4 + [None])

    def test_hold_that_does_not_shorten_the_chunk_is_not_counted(self):
        """At ctx 600k a 400M cap clips the chunk to 512 whatever SPF holds
        (1536), so holding the waiter costs the chunk nothing: never counted,
        and once the cap stops applying the waiter is held and admitted."""
        cap = 400_000_000
        cont = self._cont(prefix=600_064)
        queue = [self._waiting("w", 512)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            passes = self._passes(cont, queue, 12, cap=cap, refuse="w")
            self.assertEqual([p[1] for p in passes], [512] * 12)
            self.assertEqual((spf._Stats.unused_holds, spf._Stats.backoffs), (0, 0))
            self.assertEqual(self._passes(cont, queue, 1), [(1536, 1536, ["w"])])

    def test_matches_core_when_nothing_is_refused(self):
        """Cases where core's pricing and admission disagree the other way
        (a budget off the page grid, fresh and fully cached requests) are
        core's exactly: nothing is refused, so nothing escapes."""
        cases = (
            # budget 2036 (decode rows took 12), fresh 512: 1280 + 512.
            (2036, (512, 0, False), (1280, 1280)),
            (self.BUDGET, (512, 0, False), (1536, 1536)),
            # Initialized fully cached 1024: admission recomputes its last page.
            (self.BUDGET, (0, 1024, True), (1792, 1792)),
        )
        for budget, (uncached, cached, init), expected in cases:
            with self.subTest(budget=budget, cached=cached):
                results = []
                for on in (False, True):
                    self.policy = self._spf_policy()
                    req = self._waiting("w", uncached, cached=cached, init=init)
                    with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(on):
                        results.append(
                            self._passes(self._cont(), [req], 1, budget=budget)[0]
                        )
                self.assertEqual(results, [(*expected, ["w"])] * 2)

    def test_replacement_waiter_with_a_reused_rid_starts_clean(self):
        cont = self._cont()
        queue = [self._waiting("w", 512)]
        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            limits = [p[0] for p in self._passes(cont, queue, 5, refuse="w")]
            self.assertEqual(limits, [1536] * 4 + [None])  # left out
            queue[:] = [self._waiting("w", 512)]  # a new request, same rid
            limits = [p[0] for p in self._passes(cont, queue, 5, refuse="w")]
            self.assertEqual(limits, [1536] * 4 + [None])

    def test_episode_resets_on_new_request_rid_reuse_and_retraction(self):
        queue = [self._waiting("w", 512)]

        def limits(cont, n):
            return [p[0] for p in self._passes(cont, queue, n, refuse="w")]

        with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
            cont = self._cont()
            self.assertEqual(limits(cont, 5)[-1], None)
            # A new chunked request; a new Req reusing the rid.
            self.assertEqual(limits(self._cont(rid="x"), 1), [1536])
            self.assertEqual(limits(self._cont(), 1), [1536])
            # The same request retracted and chunked again.
            cont = self._cont()
            self.assertEqual(limits(cont, 5)[-1], None)
            cont.retraction_count = 1
            self.assertEqual(limits(cont, 1), [1536])
            # Progress forward keeps the episode (still backing off).
            self.assertEqual(limits(cont, 5)[-1], None)
            self.assertEqual(limits(cont, 1), [None])

    def test_priority_scheduling_and_other_policies_keep_core(self):
        for policy in (self._spf_policy(priority=True), self._spf_policy(policy="lpm")):
            with self.subTest(policy=policy.policy):
                self.policy = policy
                queue = [self._waiting("hit", 1730)]
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(False):
                    off = [
                        p[0] for p in self._passes(self._cont(), queue, 6, refuse="hit")
                    ]
                with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                    on = [
                        p[0]
                        for p in self._passes(
                            self._cont(rid="b"), queue, 6, refuse="hit"
                        )
                    ]
                self.assertEqual(on, off)
                self.assertFalse(hasattr(policy, spf._STATE))
        self.assertFalse(spf._Stats.engaged)

    def test_limit_is_cores_until_something_escapes_randomized(self):
        """Replay, cap and prefill_max_requests random, real Reqs (fresh and
        initialized, partly or fully cached), budgets on and off the page
        grid, long and last chunks, several passes each: the limit equals
        core's on every pass until some request or the episode has escaped;
        core_held mirrors core's own loop."""
        import random

        rng = random.Random(1)
        compared = escaped_cases = 0
        for case in range(120):
            self._server_args(
                enable_encoder_swa_bounded_replay=rng.random() < 0.7,
                prefill_max_requests=rng.choice((None, 1, 2, 3)),
            )
            budget = rng.choice((2048, 4096, 2036, 4000))
            cap = rng.choice((0, 400_000_000, 800_000_000))
            cont = self._cont(
                prefix=rng.randint(0, 2400) * PAGE,
                remaining=rng.choice(
                    (rng.randint(1500, 4200), rng.randint(8192, 400_000))
                ),
                rid=f"cont-{case}",
            )
            policy = self._spf_policy(factor=rng.choice((0.0, 0.5)))
            queue = []
            for i in range(rng.randint(1, 4)):
                cached = rng.choice((0, rng.randint(1, 400) * PAGE))
                uncached = rng.randint(1, 3000)
                if cached and rng.random() < 0.2:
                    uncached = 0  # fully cached
                queue.append(
                    self._waiting(
                        f"w{case}-{i}",
                        uncached,
                        cached=cached,
                        init=rng.random() < 0.5,
                        policy=policy,
                    )
                )
            processed = 0
            with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                for _ in range(10):
                    if not queue or cont.prefix_len >= len(
                        cont.full_untruncated_fill_ids
                    ):
                        break
                    core = []
                    adder = self._one_pass(
                        policy, cont, queue, budget, cap, processed, core=core
                    )
                    state = getattr(policy, spf._STATE, None)
                    escaped = state is not None and (
                        state.cooldown.count
                        or any(w.window.count for w in state.waiters.values())
                    )
                    with self.subTest(case=case):
                        if escaped:
                            escaped_cases += 1
                        else:
                            self.assertEqual(adder.chunked_req_limit, core[0])
                            compared += 1
                        if not cap and core[0] is not None:
                            held = spf.core_held(
                                policy, cont, queue, budget, PAGE, processed
                            )
                            # Core charges a hit's encoder replay rows too
                            # (sglang#46063).
                            reserved = sum(
                                -(-policy._shortest_prefill_work(r) // PAGE) * PAGE
                                + PrefillAdder._replay_len(
                                    r,
                                    len(r.origin_input_ids)
                                    + len(r.output_ids)
                                    - policy._shortest_prefill_work(r),
                                )
                                for r in held
                            )
                            self.assertEqual(
                                core[0], (budget - reserved) // PAGE * PAGE
                            )
                    for r in [r for r in adder.can_run_list if r is not cont]:
                        queue.remove(r)
                    processed += sum(r.extend_len for r in adder.can_run_list)
                    cont.prefix_len += cont.extend_len
                    cont.extend_end = None
        self.assertGreater(compared, 200)
        self.assertGreater(escaped_cases, 5)

    def _random_case(self, rng):
        page = rng.choice((1, 64, 256))
        budget = rng.choice((0, page, 2 * page, 1000, 2048, 4096, 8192))
        cont = self._req(
            "cont", rng.randint(1, 50_000), prefix_len=rng.randint(0, 9) * page
        )
        cont.arrival_processed_tokens = rng.randint(0, 5000)
        policy = self._spf_policy(factor=rng.choice((0.0, 0.5, 1.0)))
        queue = []
        for i in range(rng.randint(0, 6)):
            req = self._waiting(
                f"w{i}",
                rng.randint(1, 6000),
                cached=rng.randint(0, 3) * 4096,
                policy=policy,
            )
            req.arrival_processed_tokens = rng.randint(0, 5000)
            queue.append(req)
        processed = rng.randint(5000, 20_000)
        queue[:] = policy.calc_priority(queue, processed_tokens=processed)
        return (cont, queue, budget, page, processed), policy

    def test_matches_core_when_off_or_without_history(self):
        """Off, and on with no escape history, the hooked function returns
        core's result."""
        import random

        rng = random.Random(0)
        cases = [self._random_case(rng) for _ in range(300)]
        hooked_off, hooked_on = [], []
        for (cont, queue, budget, page, processed), policy in cases:
            args = (cont, queue, budget, page)
            hooked_off.append(
                policy.shortest_prefill_chunk_limit(*args, processed_tokens=processed)
            )
            with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                vars(policy).pop(spf._STATE, None)
                hooked_on.append(
                    policy.shortest_prefill_chunk_limit(
                        *args, processed_tokens=processed
                    )
                )
        self.stack.close()  # core alone
        core = [
            policy.shortest_prefill_chunk_limit(
                cont, queue, budget, page, processed_tokens=processed
            )
            for (cont, queue, budget, page, processed), policy in cases
        ]
        self.assertEqual(hooked_off, core)
        self.assertEqual(hooked_on, core)
        self.assertGreater(sum(x is not None for x in core), 50)


class TestSpfAdmissionReserve(TestSpfHoldback):
    """SGLANG_TPU_SPF_ADMISSION_RESERVE: the hold-back of a resumed chunked request
    priced as admission spends it (replay rows, at most prefill_max_requests - 1
    reserving requests), driven through the same scheduler-shaped passes."""

    def test_unusable_hold_is_not_made(self):
        """M1 fixed: a waiting request that admission bills over the room
        (1,730 uncached + 128 replay rows > 2,048 - 256) is not reserved for,
        so the chunk keeps the whole budget; one that fits (1,000 + 128) is
        reserved for and admitted in the same pass."""
        self._server_args(enable_encoder_swa_bounded_replay=True)
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            queue = [self._waiting("hit", 1730, cached=40_192)]
            self.assertEqual(
                self._passes(self._cont(), queue, 3), [(None, 2048, [])] * 3
            )
            queue = [self._waiting("hit", 1000, cached=40_192)]
            # 1,000 + 128 replay rows = 1,128 reserved; the chunk keeps
            # (2,048 - 1,128) floored to a page = 768, leaving 1,280 >= 1,128.
            self.assertEqual(
                self._passes(self._cont(), queue, 1), [(768, 768, ["hit"])]
            )
            self.assertEqual(queue, [])

    def test_engagement_is_logged_once(self):
        from sglang_tpu import spf_admission_reserve as reserve

        reserve._engaged = False
        self.addCleanup(setattr, reserve, "_engaged", False)
        queue = [self._waiting("w", 100, init=True)]
        with self.assertLogs(reserve.logger, "INFO") as logs:
            for _ in range(3):
                reserve.chunk_limit(
                    self.policy,
                    self._cont(),
                    queue,
                    self.BUDGET,
                    PAGE,
                    processed_tokens=0,
                )
        self.assertEqual(len(logs.output), 1)
        self.assertIn("SGLANG_TPU_SPF_ADMISSION_RESERVE=1", logs.output[0])

    def test_replay_hit_is_charged_its_raw_extend(self):
        """A replay hit is admitted whole and billed raw extend + replay rows
        (replay_chunk_fit), so 1,600 + 128 = 1,728 <= 2,048 - 256 is reserved
        for. Core charges ceil_page(1,600) + 128 = 1,920 (sglang#46063), which
        does not fit, so it reserves nothing."""
        self._server_args(enable_encoder_swa_bounded_replay=True)
        core = []
        queue = [self._waiting("hit", 1600, cached=40_192)]
        self._one_pass(self.policy, self._cont(), queue, self.BUDGET, 0, core=core)
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            queue = [self._waiting("hit", 1600, cached=40_192)]
            self.assertEqual(
                self._passes(self._cont(), queue, 1), [(256, 256, ["hit"])]
            )
        self.assertEqual(core, [None])

    def test_reserve_bounded_by_prefill_max_requests(self):
        """With prefill_max_requests 4 the chunk takes one request slot, so at
        most three waiting requests reserve; core reserves for all five."""
        self._server_args(prefill_max_requests=4)
        rids = [f"w{i}" for i in range(5)]
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            queue = [self._waiting(r, 100) for r in rids]
            ((limit, chunk, admitted),) = self._passes(self._cont(), queue, 1)
            self.assertEqual(limit, 2048 - 3 * PAGE)
            self.assertEqual(len(admitted), 3)
        core = []
        queue = [self._waiting(r, 100) for r in rids]
        self._one_pass(self.policy, self._cont(), queue, self.BUDGET, 0, core=core)
        self.assertEqual(core, [2048 - 5 * PAGE])

    def test_replay_rows_match_admission(self):
        """The reserve's replay charge is admission's (PrefillAdder._replay_len)
        for new, retracted and slotted requests, with replay on and off."""
        from sglang.srt.managers.schedule_policy import PrefillAdder
        from sglang_tpu import spf_admission_reserve as reserve

        for replay in (True, False):
            self._server_args(enable_encoder_swa_bounded_replay=replay)
            for slot, retracted in ((None, False), (3, False), (3, True)):
                for prefix in (0, 64, 128, 40_192):
                    req = SimpleNamespace(
                        kv=SimpleNamespace(req_pool_idx=slot), is_retracted=retracted
                    )
                    with self.subTest(
                        replay=replay, slot=slot, retracted=retracted, prefix=prefix
                    ):
                        self.assertEqual(
                            reserve.admission_replay_rows(req, prefix),
                            PrefillAdder._replay_len(req, prefix),
                        )

    def test_composes_with_the_holdback_backoff(self):
        """With both set, the back-off wraps the admission pricing: a hold the
        reserve prices as usable but an outside refusal (no request slot)
        keeps wasting backs off after 4 passes, as with core's pricing."""
        self._server_args(enable_encoder_swa_bounded_replay=True)
        queue = [self._waiting("hit", 1000, cached=40_192)]
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                passes = self._passes(self._cont(), queue, 22, refuse="hit")
        self.assertEqual(
            [p[:2] for p in passes],
            [(768, 768)] * 4 + [(None, self.BUDGET)] * 16 + [(768, 768)] * 2,
        )
        self.assertEqual(spf._Stats.backoffs, 1)

    def test_backoff_tracks_the_admission_held_set(self):
        """The back-off charges the requests the admission reserve held, not
        core's: with prefill_max_requests 4 and five refused waiters, three are
        held (limit 1,280) and back off, then the other two (1,536); core's
        held set (all five) would leave the chunk unheld from pass 5."""
        self._server_args(prefill_max_requests=4)
        queue = [self._waiting(f"w{i}", 100) for i in range(5)]
        first = self.policy.calc_priority(list(queue), processed_tokens=0)[0].rid
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                passes = self._passes(self._cont(), queue, 8, refuse=first)
        self.assertEqual(
            [p[:2] for p in passes], [(1280, 1280)] * 4 + [(1536, 1536)] * 4
        )
        self.assertEqual(spf._Stats.backoffs, 3)

    def test_longer_waiter_and_small_budget_hold_nothing(self):
        """A waiter ranked behind the chunk (more work than it has left) and a
        budget under two pages reserve nothing, in both entry points."""
        from sglang_tpu import spf_admission_reserve as reserve

        long_waiter = self._waiting("long-waiter", 1000, init=True)
        short = self._waiting("short", 10, init=True)
        cases = (
            (self._cont(remaining=500), [long_waiter], self.BUDGET),
            (self._cont(), [short], 2 * PAGE - 1),
        )
        for cont, queue, budget in cases:
            with self.subTest(budget=budget):
                self.assertEqual(
                    reserve.held_requests(self.policy, cont, queue, budget, PAGE, 0),
                    [],
                )
                self.assertIsNone(
                    reserve.chunk_limit(
                        self.policy, cont, queue, budget, PAGE, processed_tokens=0
                    )
                )

    def test_admission_reserve_alone_keeps_an_unusable_hold(self):
        """Without the back-off, the admission reserve cannot see outside
        refusals: the same hold is made every pass."""
        self._server_args(enable_encoder_swa_bounded_replay=True)
        queue = [self._waiting("hit", 1000, cached=40_192)]
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            passes = self._passes(self._cont(), queue, 6, refuse="hit")
        self.assertEqual([p[:2] for p in passes], [(768, 768)] * 6)

    def test_bypass_and_gate_off(self):
        """A non-SPF policy keeps core's limit; off, the hook returns core's.
        With prefill_max_requests 1 the chunk takes the only request slot:
        core holds 1792 for the waiter, the admission reserve nothing."""
        self._server_args(prefill_max_requests=1)
        queue = [self._waiting("w", 1730, init=True)]
        queue[:] = self.policy.calc_priority(queue, processed_tokens=0)
        cont = self._cont()

        def limit(policy):
            return policy.shortest_prefill_chunk_limit(
                cont, queue, self.BUDGET, PAGE, processed_tokens=0
            )

        core = limit(self.policy)
        self.assertEqual(core, 256)
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            self.assertIsNone(limit(self.policy))
            with envs.SGLANG_TPU_SPF_HOLDBACK_FIX.override(True):
                self.assertIsNone(limit(self.policy))
        fcfs = self._spf_policy(policy="fcfs")
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(False):
            fcfs_core = limit(fcfs)
            self.assertEqual(limit(self.policy), core)
        with envs.SGLANG_TPU_SPF_ADMISSION_RESERVE.override(True):
            self.assertEqual(limit(fcfs), fcfs_core)


class TestShortestPrefillFirstEnv(CustomTestCase):
    def _init(self, policy="fcfs", priority=False):
        scheduler = SimpleNamespace(
            schedule_policy=policy, enable_priority_scheduling=priority
        )
        built = []

        def original(sched):
            built.append(sched.schedule_policy)

        hooks.shortest_prefill_first(original, scheduler)
        return built[0]

    def test_env_turns_fcfs_into_shortest_prefill_first(self):
        self.assertEqual(self._init(), "fcfs")
        with envs.SGLANG_PREFILL_SPF.override(True):
            self.assertEqual(self._init(), "shortest-prefill-first")
            self.assertEqual(self._init("lpm"), "lpm")
            with self.assertRaises(ValueError):
                self._init(priority=True)

    def test_cap_refuses_the_hierarchical_cache(self):
        from unittest.mock import patch

        def memory(hicache):
            return patch(
                "sglang.srt.runtime_context.get_memory",
                return_value=SimpleNamespace(enable_hierarchical_cache=hicache),
            )

        # Cap off: the host cache is fine (the guard does not even look).
        with memory(True):
            self.assertEqual(self._init(), "fcfs")
        with envs.SGLANG_DP_ATTN_WORK_CAP.override(W):
            # Cap on without the host cache: boots.
            with memory(False):
                self.assertEqual(self._init(), "fcfs")
            # Cap on with the host cache: refused at boot, with the reason.
            with memory(True), self.assertRaisesRegex(ValueError, "hierarchical"):
                self._init()

    def _queue(self):
        def req(rid, uncached, cached=0, arrived=0):
            r = Req(rid, "", array("q", range(uncached + cached)), SamplingParams())
            r.full_untruncated_fill_ids = r.origin_input_ids[:]
            r.num_matched_prefix_tokens = cached
            r.prefix_len = cached
            r.time_stats.wait_queue_entry_time = arrived
            return r

        return [
            req("long", 8192, arrived=0),
            req("hit", 64, cached=50_000, arrived=1),
            req("short-late", 256, arrived=3),
            req("short-early", 256, arrived=2),
        ]

    def test_order(self):
        for policy, order in (
            ("fcfs", ["long", "hit", "short-late", "short-early"]),
            (
                "shortest-prefill-first",
                ["hit", "short-early", "short-late", "long"],
            ),
        ):
            with self.subTest(policy=policy):
                sp = SchedulePolicy(
                    policy=policy,
                    tree_cache=RadixCache.create_simulated(),
                    enable_hierarchical_cache=False,
                    enable_priority_scheduling=False,
                    schedule_low_priority_values_first=False,
                )
                queue = self._queue()
                # Keep the scripted cache hits (the simulated tree is empty).
                sp._compute_prefix_matches = lambda q, p: set()
                ranked = sp.calc_priority(queue)
                self.assertEqual([r.rid for r in ranked], order)


# Keep the inherited TestPrefillAdder tests from running a second time here.
for _name in list(vars(TestPrefillAdder)):
    if _name.startswith("test_") and _name not in vars(TestCappedAdder):
        setattr(TestCappedAdder, _name, None)
for _name in list(vars(TestCappedAdder)):
    if _name.startswith("test_") and _name not in vars(TestSpfHoldback):
        setattr(TestSpfHoldback, _name, None)
for _name in list(vars(TestSpfHoldback)):
    if _name.startswith("test_") and _name not in vars(TestSpfAdmissionReserve):
        setattr(TestSpfAdmissionReserve, _name, None)
del TestPrefillAdder


if __name__ == "__main__":
    unittest.main()
