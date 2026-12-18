"""CPU checks of raw compute billing for every prefill admission (SGLANG_TPU_RAW_CHUNK_BILLING).

Drives the real PrefillAdder through the real hook registry (replay_chunk_fit's
hooks), one scheduler-shaped pass at a time: the candidate loop stops on the first
non-CONTINUE result, as Scheduler._get_new_batch_prefill_raw does. With the env on, a
pass runs the rows it bills: more whole requests or a longer page-floored chunk; chunk
ends stay page-aligned, KV reservations stay page-ceiled, executed rows never exceed
the chunk budget, and encoder-replay hits are billed as before. With the env off the
hooks change nothing for requests without replay.
"""

import pkgutil
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_prefill_adder as _adder_tests

from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.plugins.hook_registry import HookRegistry, _propagate_patch
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.chunk_grid import chunk_grid, reserve_grid
from sglang_tpu.envs import envs
from sglang_tpu.hooks import chunk_grid as chunk_grid_hooks
from sglang_tpu.hooks.replay_chunk_fit import _all_requests, hook_specs

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PAGE = 256
BUDGET = 2048


def _apply(stack: ExitStack, hooks) -> None:
    """Apply through the real registry, restoring every binding afterwards."""
    for target, hook, kind in hooks:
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


class TestRawChunkBilling(_adder_tests.TestPrefillAdder):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            enable_encoder_swa_bounded_replay=True
        )
        override.install()
        self.addCleanup(override.restore)
        self.mock_tree_cache.supports_mamba.return_value = False
        self.mock_tree_cache.supports_prefix_sharing.return_value = False
        self.mock_tree_cache.transfers_in_flight.return_value = False
        self.mock_token_allocator.available_size.return_value = 1 << 20
        self.mock_token_allocator.full_available_size.return_value = 1 << 20

    def _req(self, rid, new, prefix=0):
        req = self.create_shared_req(rid)
        req.prefix_len = prefix
        req.full_untruncated_fill_ids = list(range(prefix + new))
        return req

    def _continuation(self, rid, remaining, done):
        """A resumed chunked request: ``done`` tokens prefilled in its own slot."""
        req = self._req(rid, remaining, prefix=done)
        req.kv.req_pool_idx = 0
        req.is_retracted = False
        return req

    def _pass(
        self,
        specs,
        *,
        on,
        has_chunked=False,
        hooked=True,
        continuation=None,
        limit_cap=None,
        ignore_eos=False,
        chunk_cap=None,
        grid=PAGE,
    ):
        """One scheduler-shaped pass over ``specs`` = [(rid, new tokens, prefix)].

        ``continuation`` is resumed first; as in Scheduler._get_new_batch_prefill_raw,
        an outstanding partial remains only while it is unfinished. ``limit_cap`` =
        (rid, cap) caps the chunk limit _check_prefill_budget returns for that
        request, as a memory / SWA / window budget below the chunk budget does.
        ``chunk_cap`` is the per-request chunk_tokens_cap (the attention-work cap
        and dynamic chunking pass it). Checks that every unfinished request ends
        on the chunk grid (``grid``, SGLANG_TPU_CHUNK_GRID) and at most one is unfinished, and that executed rows stay
        within the budget. Returns (admitted [(rid, extend)], rows executed, rem
        chunk tokens, new chunked rid)."""
        with ExitStack() as stack:
            if hooked:
                _apply(stack, hook_specs())
            stack.enter_context(envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(on))
            if grid != PAGE:
                stack.enter_context(envs.SGLANG_TPU_CHUNK_GRID.override(grid))
                _apply(stack, chunk_grid_hooks.hook_specs())
            adder = self.create_adder(
                self.create_running_batch(),
                page_size=PAGE,
                rem_chunk_tokens=BUDGET,
                rem_input_tokens=1 << 20,
            )
            if limit_cap is not None:
                check = adder._check_prefill_budget
                capped_rid, cap = limit_cap

                def capped(req, *a, **k):
                    ok, limit = check(req, *a, **k)
                    if limit is None or req.rid != capped_rid:
                        return ok, limit
                    return ok, min(limit, cap)

                adder._check_prefill_budget = capped
            if continuation is not None:
                has_chunked = adder.add_chunked_req(continuation) is not None
            for rid, new, prefix in specs:
                req = self._req(rid, new, prefix)
                if ignore_eos:
                    req.origin_input_ids = list(range(prefix + new))
                    req.sampling_params.ignore_eos = True
                res = adder.add_one_req(
                    req,
                    has_chunked_req=has_chunked,
                    truncation_align_size=None,
                    chunk_tokens_cap=chunk_cap,
                )
                if res != AddReqResult.CONTINUE:
                    break
            runs = adder.can_run_list
            admitted = [(r.rid, r.extend_len) for r in runs]
            rows = sum(r.extend_len for r in runs)
            replay = sum(adder._replay_len(r, r.prefix_len) for r in runs)
            unfinished = [
                r
                for r in runs
                if r.prefix_len + r.extend_len < len(r.full_untruncated_fill_ids)
            ]
            self.assertLessEqual(len(unfinished), 1)
            for r in unfinished:
                self.assertEqual((r.prefix_len + r.extend_len) % grid, 0, r.rid)
            self.assertLessEqual(rows + replay, BUDGET)
            chunked = adder.new_chunked_req
            return admitted, rows, adder.rem_chunk_tokens, chunked and chunked.rid

    def test_chunk_grid_cuts_on_the_grid_from_any_prefix(self):
        """With a 128 grid a cut keeps the rows a page floor drops, and its end
        lands on the grid off the page; a mid-page continuation stays on it."""
        specs = [("a", 1300, 0), ("b", 749, 0)]
        self.assertEqual(self._pass(specs, on=True)[0][-1], ("b", 512))
        self.assertEqual(self._pass(specs, on=True, grid=128)[0][-1], ("b", 640))
        # A replay hit at a page-aligned prefix: limit 2048 - 128 replay rows.
        hit = self._pass([("hit", 3000, 4096)], on=True, grid=128)
        self.assertEqual(hit[0], [("hit", 1920)])
        # A continuation resuming mid-page (2176 done) runs the whole budget.
        cont = self._continuation("c", 3000, 2176)
        res = self._pass([], on=True, grid=128, continuation=cont)
        self.assertEqual(res[0], [("c", 2048)])

    def test_chunk_grid_never_cuts_at_or_past_the_prompt_end(self):
        """Page billing, a replay hit leaving 128 rows: a request of 100 or 128
        tokens bills a page, so it waits; a 128 cut would overrun or finish it
        while marking it unfinished."""
        for fill in (100, 128):
            specs = [("hit", 1792, 256), ("b", fill, 0)]
            rows = self._pass(specs, on=False, grid=128)[0]
            self.assertEqual(rows, [("hit", 1792)], fill)

    def test_chunk_grid_must_be_an_even_page_divisor(self):
        for grid, want in ((0, PAGE), (PAGE, PAGE), (128, 128), (2, 2)):
            with envs.SGLANG_TPU_CHUNK_GRID.override(grid):
                self.assertEqual(chunk_grid(PAGE), want)
        for grid in (3, 96, 512):
            with envs.SGLANG_TPU_CHUNK_GRID.override(grid):
                with self.assertRaises(ValueError):
                    chunk_grid(PAGE)

    def test_policy_grid_is_validated_at_init_and_refuses_mamba(self):
        policy = SimpleNamespace(chunk_cut_grid=None)
        sched = SimpleNamespace(
            page_size=PAGE, policy=policy, tree_cache=Mock(supports_mamba=lambda: False)
        )
        with envs.SGLANG_TPU_CHUNK_GRID.override(128):
            with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(True):
                chunk_grid_hooks.set_policy_grid(None, sched)
                self.assertEqual(policy.chunk_cut_grid, 128)
            sched.tree_cache = Mock(supports_mamba=lambda: True)
            with self.assertRaises(ValueError):
                chunk_grid_hooks.set_policy_grid(None, sched)
        with envs.SGLANG_TPU_CHUNK_GRID.override(96), self.assertRaises(ValueError):
            chunk_grid_hooks.set_policy_grid(None, sched)

    def test_chunk_grid_keeps_the_truncation_alignment(self):
        """Grid 128 with a 192-token truncation alignment: the cut lands on both."""
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_TPU_CHUNK_GRID.override(128))
            _apply(stack, chunk_grid_hooks.hook_specs())
            for budget, want in ((300, None), (700, 384)):
                adder = self.create_adder(
                    self.create_running_batch(),
                    page_size=PAGE,
                    rem_chunk_tokens=budget,
                    rem_input_tokens=1 << 20,
                )
                req = self._req("t", 1000, 0)
                adder.add_one_req(req, has_chunked_req=False, truncation_align_size=192)
                got = req.extend_len if adder.can_run_list else None
                self.assertEqual(got, want, budget)

    def test_reservations_keep_the_page_under_page_billing(self):
        """A page-billed continuation is charged its page-ceiled extend, so a
        limit that keeps room for others stays on the page."""
        with envs.SGLANG_TPU_CHUNK_GRID.override(128):
            for raw, want in ((False, PAGE), (True, 128)):
                with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(raw):
                    self.assertEqual(reserve_grid(PAGE), want)

    def test_fresh_then_waiter_runs_whole(self):
        specs = [("a", 1300, 0), ("b", 600, 0)]
        off = self._pass(specs, on=False)
        on = self._pass(specs, on=True)
        self.assertEqual(off[1], 1812)  # b page-floored to 512
        self.assertEqual(off[3], "b")
        self.assertEqual(on[0], [("a", 1300), ("b", 600)])
        self.assertEqual((on[1], on[2], on[3]), (1900, 148, None))

    def test_waiter_runs_whole_with_a_partial_outstanding(self):
        specs = [("a", 1300, 0), ("b", 600, 0)]
        off = self._pass(specs, on=False, has_chunked=True)
        on = self._pass(specs, on=True, has_chunked=True)
        self.assertEqual(off[1], 1300)  # b would need a second partial: refused
        self.assertEqual(on[1], 1900)

    def test_small_requests_then_a_long_one_gets_a_page_floored_chunk(self):
        specs = [("s1", 300, 0), ("s2", 500, 0), ("s3", 700, 0), ("L", 3000, 0)]
        off = self._pass(specs, on=False)
        on = self._pass(specs, on=True)
        self.assertEqual(off[1], 1756)
        self.assertEqual(on[1], 2012)
        self.assertEqual(on[0][-1], ("L", 512))
        self.assertEqual(on[3], "L")

    def test_at_the_boundary(self):
        """After a 1300-row request 748 raw rows remain: a 748-row waiter fits whole
        exactly; a 749-row one does not and gets core's page-floored chunk."""
        on = self._pass([("a", 1300, 0), ("b", 748, 0)], on=True)
        self.assertEqual((on[1], on[2], on[3]), (2048, 0, None))
        over = self._pass([("a", 1300, 0), ("b", 749, 0)], on=True)
        self.assertEqual(over[0][-1], ("b", 512))
        self.assertEqual(over[3], "b")

    def test_env_off_is_core_for_requests_without_replay(self):
        specs = [("a", 1300, 0), ("b", 600, 0), ("c", 900, 0)]
        self.assertEqual(
            self._pass(specs, on=False), self._pass(specs, on=False, hooked=False)
        )

    def test_replay_hits_billed_as_before(self):
        """A replay hit (cached prefix, new request slot) is billed raw + replay with
        or without the env."""
        specs = [("hit", 800, 4096)]
        self.assertEqual(self._pass(specs, on=False), self._pass(specs, on=True))

    def test_kv_reservation_stays_page_ceiled(self):
        seen = {}
        for on in (False, True):
            with ExitStack() as stack:
                _apply(stack, hook_specs())
                stack.enter_context(envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(on))
                adder = self.create_adder(
                    self.create_running_batch(),
                    page_size=PAGE,
                    rem_chunk_tokens=BUDGET,
                    rem_input_tokens=1 << 20,
                )
                calls = []
                reserve = adder.memory_budget.reserve

                def spy(tokens, *a, _reserve=reserve, **k):
                    calls.append(tokens)
                    return _reserve(tokens, *a, **k)

                adder.memory_budget.reserve = spy
                for rid, new in (("a", 1300), ("b", 600)):
                    adder.add_one_req(
                        self._req(rid, new),
                        has_chunked_req=False,
                        truncation_align_size=None,
                    )
                seen[on] = calls
        # Off, b is a 512-row chunk; on, b runs whole (the exact-fill override) and
        # still reserves its page-ceiled length, not its 600 raw rows.
        self.assertEqual(seen[False], [1536, 512])
        self.assertEqual(seen[True], [1536, 768])

    def test_resumed_chunk_final_piece_is_billed_raw(self):
        """The last 1300 tokens of a resumed request leave 748 raw rows, so a
        600-row waiter runs whole beside it; billed page-ceiled it gets a 512-row
        chunk (the finished continuation leaves no partial outstanding)."""
        runs = {
            on: self._pass(
                [("b", 600, 0)],
                on=on,
                continuation=self._continuation("c", 1300, 2048),
            )
            for on in (False, True)
        }
        self.assertEqual(runs[False][0], [("c", 1300), ("b", 512)])
        self.assertEqual(runs[False][3], "b")
        self.assertEqual(runs[True][0], [("c", 1300), ("b", 600)])
        self.assertEqual(runs[True][3], None)

    def test_unfinished_continuation_keeps_waiters_whole_only(self):
        """A continuation cut short (3000 left, 2048-row budget) stays the pass's
        one partial request; nothing else is admitted either way."""
        for on in (False, True):
            run = self._pass(
                [("b", 100, 0)], on=on, continuation=self._continuation("c", 3000, 2048)
            )
            self.assertEqual(run[0], [("c", 2048)])

    def test_a_lower_budget_limit_keeps_the_page_floored_chunk(self):
        """The raw extend fits the chunk budget but another budget limits b to 550
        rows: the exact-fill cut (550, off-page) is discarded and core's
        page-floored chunk stands, and the pass ends there, as with the env off."""
        specs = [("a", 1300, 0), ("b", 600, 0)]
        on = self._pass(specs, on=True, limit_cap=("b", 550))
        self.assertEqual(on, self._pass(specs, on=False, limit_cap=("b", 550)))
        self.assertEqual(on, ([("a", 1300), ("b", 512)], 1812, 0, "b"))

    def test_a_new_chunk_ends_the_pass(self):
        """Raw billing would leave 336 rows after b's limit-capped 512-row chunk;
        a second new chunk (c) would replace b as the pass's partial request, so
        the pass ends at b."""
        specs = [("a1", 600, 0), ("a2", 600, 0), ("b", 800, 0), ("c", 1000, 0)]
        on = self._pass(specs, on=True, limit_cap=("b", 512))
        self.assertEqual(on, ([("a1", 600), ("a2", 600), ("b", 512)], 1712, 0, "b"))

    def test_per_request_chunk_cap_is_the_limit(self):
        """chunk_tokens_cap (the attention-work cap's interface) below the budget:
        an 800-row request fits the 896 cap raw and runs whole; 897 rows get core's
        page-floored 768-row chunk either way."""
        on = self._pass([("r", 800, 0)], on=True, chunk_cap=896)
        self.assertEqual(on[0], [("r", 800)])
        self.assertEqual(
            self._pass([("r", 800, 0)], on=False, chunk_cap=896)[0], [("r", 768)]
        )
        for flag in (False, True):
            self.assertEqual(
                self._pass([("r", 897, 0)], on=flag, chunk_cap=896)[0], [("r", 768)]
            )

    def test_fresh_request_then_replay_hit_share_the_raw_rows(self):
        """After a fresh 1300-row request, a replay hit (128 replay rows) with 620
        new tokens fills the 2048 rows exactly; with 621 it gets a page-floored
        chunk. Billed page-ceiled, the 620 hit is chunked too."""
        on = self._pass([("a", 1300, 0), ("hit", 620, 4096)], on=True)
        self.assertEqual(
            (on[0], on[1], on[3]), ([("a", 1300), ("hit", 620)], 1920, None)
        )
        self.assertEqual(on[2], 0)
        over = self._pass([("a", 1300, 0), ("hit", 621, 4096)], on=True)
        self.assertEqual(over[3], "hit")
        self.assertEqual(
            self._pass([("a", 1300, 0), ("hit", 620, 4096)], on=False)[3], "hit"
        )

    def test_without_a_radix_cache_the_env_is_core(self):
        """No radix cache: ignore-EOS requests take add_one_req_ignore_eos, which
        cuts at the raw remainder; with the generalisation off there, a long one
        still gets core's 512-row cut, not 748."""
        self.mock_tree_cache.disable = True
        for ignore_eos in (False, True):
            specs = [("a", 1300, 0), ("L", 3000, 0)]
            on = self._pass(specs, on=True, ignore_eos=ignore_eos)
            self.assertEqual(on, self._pass(specs, on=False, ignore_eos=ignore_eos))
            self.assertEqual(on[0], [("a", 1300), ("L", 512)])

    def test_gate(self):
        """The generalisation needs chunked prefill, no dLLM and a radix cache."""
        ok = dict(
            dllm_config=None,
            rem_chunk_tokens=BUDGET,
            tree_cache=SimpleNamespace(disable=False),
        )
        cases = [
            ({}, True),
            ({"dllm_config": object()}, False),
            ({"rem_chunk_tokens": None}, False),
            ({"tree_cache": SimpleNamespace(disable=True)}, False),
            ({"tree_cache": SimpleNamespace()}, False),
        ]
        for change, expected in cases:
            with self.subTest(change=change):
                adder = SimpleNamespace(**{**ok, **change})
                with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(True):
                    self.assertIs(bool(_all_requests(adder)), expected)
                with envs.SGLANG_TPU_RAW_CHUNK_BILLING.override(False):
                    self.assertFalse(_all_requests(adder))


# Keep the inherited TestPrefillAdder tests from running a second time here.
for _name in list(vars(_adder_tests.TestPrefillAdder)):
    if _name.startswith("test_") and _name not in vars(TestRawChunkBilling):
        setattr(TestRawChunkBilling, _name, None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
