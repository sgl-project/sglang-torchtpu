"""CPU checks of the read-only prefill refusal counter (SGLANG_TPU_PREFILL_REFUSAL_COUNTER).

Drives the real PrefillAdder (TestPrefillAdder's fixtures) through the real hook
registry, with the attention-work cap hooks applied too, as in serving. Each refusal
rule the counter names is produced by the admission code itself; the pass classifier
is fed a scheduler-shaped pass. Read-only: on vs off admits the same requests with
the same budgets.
"""

import pkgutil
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import test_prefill_adder as _adder_tests

from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.plugins.hook_registry import HookRegistry, _propagate_patch
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks import attn_work_cap as cap_hooks
from sglang_tpu.hooks import prefill_refusal_counter as prc

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

PAGE = 256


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


class TestRefusalCounter(_adder_tests.TestPrefillAdder):
    """Reuses TestPrefillAdder's fixtures; its own tests are dropped below."""

    def setUp(self):
        super().setUp()
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_token_allocator.available_size.return_value = 1 << 20
        self.mock_token_allocator.full_available_size.return_value = 1 << 20
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        # Serving order: the counter's inner hook, the cap's hooks, then the counter.
        _apply(self.stack, prc.inner_hook_specs())
        _apply(self.stack, cap_hooks.hook_specs())
        _apply(self.stack, prc.hook_specs())
        prc.COUNTS.__init__()
        prc.PASS.__init__()
        self.stack.enter_context(envs.SGLANG_TPU_PREFILL_REFUSAL_COUNTER.override(True))

    def _adder(self, rem_chunk_tokens=2048, **kw):
        return self.create_adder(
            self.create_running_batch(),
            page_size=PAGE,
            rem_chunk_tokens=rem_chunk_tokens,
            rem_input_tokens=1 << 20,
            **kw,
        )

    def _req(self, rid, new_tokens, prefix_len=0):
        req = self.create_shared_req(rid)
        req.prefix_len = prefix_len
        req.full_untruncated_fill_ids = list(range(prefix_len + new_tokens))
        return req

    def _add(self, adder, req, has_chunked_req=False):
        return adder.add_one_req(
            req, has_chunked_req=has_chunked_req, truncation_align_size=None
        )

    def _in_pass(self):
        prc.PASS.__init__()
        prc.PASS.active = True

    def test_registered_around_the_cap(self):
        for spec in prc.inner_hook_specs() + prc.hook_specs():
            self.assertIn(spec, HOOKS)
        cap_first = min(HOOKS.index(spec) for spec in cap_hooks.hook_specs())
        cap_last = max(HOOKS.index(spec) for spec in cap_hooks.hook_specs())
        for spec in prc.inner_hook_specs():
            self.assertLess(HOOKS.index(spec), cap_first, spec[0])
        for spec in prc.hook_specs():
            self.assertGreater(HOOKS.index(spec), cap_last, spec[0])

    def test_one_partial_refusal_under_a_resumed_chunk(self):
        self._in_pass()
        adder = self._adder()
        cont = self._req("cont", 8000, prefix_len=PAGE * 4)
        prc.PASS.spf_limit = 1024  # core's hold-back limit (note_spf_limit)
        adder.chunked_req_limit = 1024  # the hold-back cut the resumed chunk
        adder.add_chunked_req(cont)
        self.assertTrue(prc.PASS.resumed and prc.PASS.held_back)
        self.assertFalse(prc.PASS.cap_clipped)
        big = self._req("big", 1500)  # needs a chunk; one partial request per pass
        self.assertEqual(
            self._add(adder, big, has_chunked_req=True), AddReqResult.OTHER
        )
        self.assertEqual(prc.PASS.last_refusal, "one_partial_held_back")

    def test_resumed_chunk_clipped_by_the_cap(self):
        self._in_pass()
        adder = self._adder()
        cont = self._req("cont", 8000, prefix_len=PAGE * 4)
        adder.chunked_req_limit = 768  # the cap's clip; core reserved nothing
        adder.add_chunked_req(cont)
        self.assertTrue(prc.PASS.cap_clipped and not prc.PASS.held_back)
        self._add(adder, self._req("big", 1500), has_chunked_req=True)
        self.assertEqual(prc.PASS.last_refusal, "one_partial_cap_clipped")

    def test_cap_refusal_takes_precedence_over_max_requests(self):
        """The cap hook answers before core: a candidate it gives no room is filed
        attn_cap even when core would also refuse it on prefill_max_requests."""
        self._in_pass()
        adder = self._adder(prefill_max_requests=1)
        with cap_hooks.capped_pass(10_000_000):
            self.assertEqual(
                self._add(adder, self._req("fresh", 512)), AddReqResult.CONTINUE
            )
            deep = self._req("deep", 512, prefix_len=PAGE * 400)
            self.assertEqual(self._add(adder, deep), AddReqResult.OTHER)
        self.assertEqual(prc.PASS.last_refusal, "attn_cap")

    def test_a_later_admission_clears_an_earlier_refusal(self):
        self._in_pass()
        prc.PASS.last_refusal = "unschedulable"  # core skipped it and continued
        adder = self._adder()
        self.assertEqual(self._add(adder, self._req("a", 100)), AddReqResult.CONTINUE)
        self.assertIsNone(prc.PASS.last_refusal)

    def test_counter_errors_never_reach_the_pass(self):
        sched_ns = SimpleNamespace(
            chunked_prefill_size=2048, page_size=PAGE, waiting_queue=[1]
        )
        sentinel = (SimpleNamespace(reqs=[], prefill_stats=None), None)
        try:
            with mock.patch.object(
                prc, "_classify_pass", side_effect=RuntimeError("x")
            ):
                out = prc.count_pass(
                    lambda *a, **k: sentinel, sched_ns, None, running_batch=None
                )
            self.assertIs(out, sentinel)
            self.assertTrue(prc._BROKEN)
            self.assertFalse(prc._on())
        finally:
            prc._BROKEN = False

    def test_new_chunk_cut_by_the_cap_ends_the_pass(self):
        self._in_pass()
        adder = self._adder()
        with cap_hooks.capped_pass(400_000_000):
            deep = self._req("deep", 4096, prefix_len=PAGE * 1200)  # ~307k ctx
            self._add(adder, deep)
        self.assertIn(deep, adder.can_run_list)
        self.assertLess(deep.extend_len, 2048 - PAGE)
        self.assertEqual(prc.PASS.last_refusal, "attn_cap_cut")

    def test_dynamic_chunk_cap_alone_is_a_chunk_cut(self):
        """The scheduler's own chunk_tokens_cap (dynamic chunking) with the
        attention cap off: the pass ends on a chunk_cut, not attn_cap_cut."""
        self._in_pass()
        adder = self._adder()
        req = self._req("long", 4096)
        adder.add_one_req(
            req, has_chunked_req=False, truncation_align_size=None, chunk_tokens_cap=512
        )
        self.assertIn(req, adder.can_run_list)
        self.assertEqual(prc.PASS.last_refusal, "chunk_cut")

    def test_memory_limited_resumed_chunk_is_not_a_hold_back(self):
        self._in_pass()
        self.mock_token_allocator.available_size.return_value = PAGE * 2 + 64
        self.mock_token_allocator.full_available_size.return_value = PAGE * 2 + 64
        adder = self._adder()
        cont = self._req("cont", 8000, prefix_len=PAGE * 4)
        prc.PASS.spf_limit = 1024
        adder.chunked_req_limit = 1024
        adder.add_chunked_req(cont)
        if cont in adder.can_run_list and cont.extend_len < 1024:
            self.assertFalse(prc.PASS.held_back or prc.PASS.cap_clipped)
        else:
            self.skipTest("fixture memory did not cut the resumed chunk")

    def test_a_failing_logger_is_contained(self):
        try:
            with mock.patch.object(
                prc.logger, "exception", side_effect=RuntimeError("handler")
            ):
                prc._safely(lambda: 1 / 0)
            self.assertTrue(prc._BROKEN)
        finally:
            prc._BROKEN = False

    def test_a_failing_gate_never_reaches_admission(self):
        self._in_pass()
        try:
            with mock.patch.object(prc, "_on", side_effect=RuntimeError("gate")):
                out = prc.note_selected(lambda *a, **k: "verdict", None, object())
            self.assertEqual(out, "verdict")
            self.assertTrue(prc._BROKEN)
        finally:
            prc._BROKEN = False

    def test_a_failing_env_read_never_reaches_the_pass(self):
        sched = SimpleNamespace(
            chunked_prefill_size=2048, page_size=PAGE, waiting_queue=[]
        )
        try:
            with mock.patch.object(prc, "_on", side_effect=RuntimeError("env")):
                out = prc.count_pass(
                    lambda *a, **k: "pass", sched, None, running_batch=None
                )
            self.assertEqual(out, "pass")
        finally:
            prc._BROKEN = False

    def test_exactly_one_page_short_counts(self):
        sched = SimpleNamespace(
            chunked_prefill_size=2048, page_size=PAGE, waiting_queue=[1]
        )

        def raw(scheduler, prefill_delayer_single_pass=None, running_batch=None):
            stats = SimpleNamespace(log_input_tokens=2048 - PAGE, log_replay_tokens=0)
            return SimpleNamespace(reqs=[], prefill_stats=stats), running_batch

        prc.count_pass(raw, sched, None, running_batch=None)
        self.assertEqual(prc.COUNTS.short_with_queue, 1)

    def test_one_partial_without_hold_back(self):
        self._in_pass()
        adder = self._adder()
        cont = self._req("cont", 1536, prefix_len=PAGE * 4)
        adder.add_chunked_req(cont)
        self.assertFalse(prc.PASS.held_back)
        big = self._req("big", 1024)
        self._add(adder, big, has_chunked_req=True)
        self.assertEqual(prc.PASS.last_refusal, "one_partial")

    def test_max_requests(self):
        self._in_pass()
        adder = self._adder(prefill_max_requests=1)
        self.assertEqual(self._add(adder, self._req("a", 100)), AddReqResult.CONTINUE)
        self.assertEqual(self._add(adder, self._req("b", 100)), AddReqResult.OTHER)
        self.assertEqual(prc.PASS.last_refusal, "max_requests")

    def test_attention_cap_refusal(self):
        self._in_pass()
        adder = self._adder()
        with cap_hooks.capped_pass(10_000_000):
            self.assertEqual(
                self._add(adder, self._req("fresh", 512)), AddReqResult.CONTINUE
            )
            deep = self._req("deep", 512, prefix_len=PAGE * 400)  # 100k ctx
            self.assertEqual(self._add(adder, deep), AddReqResult.OTHER)
        self.assertEqual(prc.PASS.last_refusal, "attn_cap")

    def test_memory_refusal(self):
        self._in_pass()
        self.mock_token_allocator.available_size.return_value = 16
        self.mock_token_allocator.full_available_size.return_value = 16
        adder = self._adder()
        res = self._add(adder, self._req("a", 1024))
        self.assertEqual(res, AddReqResult.NO_TOKEN)
        self.assertEqual(prc.PASS.last_refusal, "memory")

    def test_admitted_then_full_files_budget_full(self):
        """An admitted request that spends the chunk budget ends the pass: filed
        budget_full (no candidate was refused)."""
        self._in_pass()
        adder = self._adder(rem_chunk_tokens=PAGE * 2)
        self._add(adder, self._req("fills", PAGE * 2))
        self.assertEqual(prc.PASS.last_refusal, "budget_full")

    def test_off_counts_nothing_and_is_read_only(self):
        def scripted():
            self._in_pass()
            adder = self._adder()
            cont = self._req("cont", 8000, prefix_len=PAGE * 4)
            prc.PASS.spf_limit = 1024
            adder.chunked_req_limit = 1024
            adder.add_chunked_req(cont)
            for r in (self._req("s", 300), self._req("big", 1500), self._req("t", 64)):
                if self._add(adder, r, has_chunked_req=True) != AddReqResult.CONTINUE:
                    break
            return [
                (r.rid, r.extend_len) for r in adder.can_run_list
            ], adder.rem_chunk_tokens

        on = scripted()
        with envs.SGLANG_TPU_PREFILL_REFUSAL_COUNTER.override(False):
            prc.PASS.__init__()
            off = scripted()
            self.assertIsNone(prc.PASS.last_refusal)
        self.stack.close()  # core (with no hooks at all)
        core = scripted()
        self.assertEqual(on, core)
        self.assertEqual(off, core)

    def test_pass_classification(self):
        """count_pass around a scheduler-shaped pass: a short pass with a queue is
        filed under (resumed?, last refusal)."""

        def raw_pass(rows, resumed, refusal):
            def raw(scheduler, prefill_delayer_single_pass=None, running_batch=None):
                prc.PASS.resumed = resumed
                prc.PASS.last_refusal = refusal
                stats = SimpleNamespace(
                    log_input_tokens=rows - 128, log_replay_tokens=128
                )
                return SimpleNamespace(reqs=[], prefill_stats=stats), running_batch

            return raw

        sched = SimpleNamespace(
            chunked_prefill_size=2048, page_size=PAGE, waiting_queue=[1]
        )
        prc.count_pass(
            raw_pass(1200, True, "one_partial_held_back"),
            sched,
            None,
            running_batch=None,
        )
        prc.count_pass(raw_pass(1100, False, "memory"), sched, None, running_batch=None)
        prc.count_pass(
            raw_pass(2048, True, None), sched, None, running_batch=None
        )  # full
        sched.waiting_queue = []
        prc.count_pass(
            raw_pass(900, False, None), sched, None, running_batch=None
        )  # no queue
        self.assertEqual(prc.COUNTS.passes, 4)
        self.assertEqual(prc.COUNTS.short_with_queue, 2)
        self.assertEqual(prc.COUNTS.by_reason[("resumed", "one_partial_held_back")], 1)
        self.assertEqual(prc.COUNTS.by_reason[("fresh", "memory")], 1)
        self.assertEqual(prc.COUNTS.short_rows, (2048 - 1200) + (2048 - 1100))
        self.assertIn("resumed:one_partial_held_back=1/848", prc.COUNTS.line())


# The inherited TestPrefillAdder tests run in their own module; drop them here.
for _name in list(vars(_adder_tests.TestPrefillAdder)):
    if _name.startswith("test_") and _name not in vars(TestRefusalCounter):
        setattr(TestRefusalCounter, _name, None)


if __name__ == "__main__":
    import unittest

    unittest.main()
