"""Tests for --prefill-chunk-yield-depth: a prompt between two chunks steps
aside, keeping its KV, for a shorter prompt that cannot share its pass."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    ListKind,
    move,
)
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
    empty_request_lists,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BUDGET = 4096
PAGE = 256


def _scheduler(*, depth: int, blocker=None) -> Scheduler:
    s = Scheduler.__new__(Scheduler)
    empty_request_lists(s)
    s.prefill_chunk_yield_depth = depth
    s._chunk_yield_refused_rid = None
    s._single_pass_prefill = False
    s.page_size = PAGE
    s.processed_tokens_counter = 0
    s.policy = MagicMock()
    s.policy.shortest_prefill_chunk_blocker.return_value = blocker
    return s


ADDER = SimpleNamespace(rem_chunk_tokens=BUDGET)


def _chunk(s: Scheduler, rid: str) -> FakeReq:
    req = FakeReq(rid=rid)
    move([req], s.chunked_reqs)
    return req


class TestChunkYield(CustomTestCase):
    def test_yield_sets_the_chunked_prompt_aside_newest_first(self):
        blocker = FakeReq(rid="blocker")
        s = _scheduler(depth=2, blocker=blocker)
        giant = _chunk(s, "giant")

        self.assertIs(s._maybe_yield_chunked_req(ADDER), blocker)
        self.assertIsNone(s.chunked_req)
        s.policy.shortest_prefill_chunk_blocker.assert_called_once_with(
            giant, s.waiting_queue, BUDGET, PAGE, processed_tokens=0
        )
        mid = _chunk(s, "mid")
        self.assertIs(s._maybe_yield_chunked_req(ADDER), blocker)

        self.assertEqual(list(s.yielded_chunked_reqs), [mid, giant])
        self.assertIs(giant.owner_list.kind, ListKind.CHUNK_YIELDED)
        self.assertTrue(s.still_in_batch(giant))

    def test_no_yield_past_the_depth_without_a_blocker_or_for_a_refused_one(self):
        blocker = FakeReq(rid="blocker")
        for depth, found, refused in [
            (0, blocker, None),
            (1, None, None),
            (1, blocker, blocker),
        ]:
            with self.subTest(depth=depth, found=found, refused=refused):
                s = _scheduler(depth=depth, blocker=found)
                s._chunk_yield_refused_rid = refused and refused.rid
                giant = _chunk(s, "giant")

                self.assertIsNone(s._maybe_yield_chunked_req(ADDER))
                self.assertIs(s.chunked_req, giant)
                self.assertEqual(len(s.yielded_chunked_reqs), 0)

    def test_a_refusal_holds_only_for_its_own_request(self):
        s = _scheduler(depth=1, blocker=FakeReq(rid="new"))
        s._chunk_yield_refused_rid = "refused"
        _chunk(s, "giant")

        self.assertIsNotNone(s._maybe_yield_chunked_req(ADDER))
        self.assertIsNone(s._chunk_yield_refused_rid)

    def test_depth_counts_prompts_already_set_aside(self):
        s = _scheduler(depth=1, blocker=FakeReq(rid="blocker"))
        _chunk(s, "giant")
        self.assertIsNotNone(s._maybe_yield_chunked_req(ADDER))
        mid = _chunk(s, "mid")

        self.assertIsNone(s._maybe_yield_chunked_req(ADDER))
        self.assertIs(s.chunked_req, mid)

    def test_free_slot_goes_back_to_the_prompt_set_aside_last(self):
        s = _scheduler(depth=2)
        giant, mid = FakeReq(rid="giant"), FakeReq(rid="mid")
        move([mid, giant], s.yielded_chunked_reqs)
        busy = _chunk(s, "busy")

        s._resume_yielded_chunked_req()
        self.assertIs(s.chunked_req, busy)

        # Its last chunk launched.
        move([busy], s.prefill_launched_reqs)
        s._resume_yielded_chunked_req()
        self.assertIs(s.chunked_req, mid)
        self.assertEqual(list(s.yielded_chunked_reqs), [giant])

    def test_nothing_to_resume_leaves_the_slot_empty(self):
        s = _scheduler(depth=1)
        s._resume_yielded_chunked_req()
        self.assertIsNone(s.chunked_req)

    def test_set_aside_prompts_are_live_requests(self):
        s = _scheduler(depth=1)
        giant = FakeReq(rid="giant")
        move([giant], s.yielded_chunked_reqs)

        self.assertEqual(list(s.request_lists()[ListKind.CHUNK_YIELDED]), [giant])


if __name__ == "__main__":
    unittest.main()
