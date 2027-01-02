import time
import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.managers.schedule_policy import (
    CacheAgnosticPolicy,
    CacheAwarePolicy,
    SchedulePolicy,
    decode_admission_key,
    longest_prompt_key,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestPrefillChunkShare(CustomTestCase):
    def make_policy(self, share_min_tokens, *, schedule_policy="fcfs"):
        return SchedulePolicy(
            policy=schedule_policy,
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=share_min_tokens,
        )

    def make_req(self, rid, uncached, *, cached=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        return req

    def test_long_waiter_is_passed_over_not_a_stop(self):
        """In queue order, a cold prompt ahead of a short turn does not keep the
        turn out of the continuing chunk's batch."""
        policy = self.make_policy(1024)
        self.assertEqual(
            policy.continuing_chunk_limit(
                self.make_req("continuation", 300000),
                [self.make_req("cold", 200000), self.make_req("turn", 1500)],
                4096,
                256,
                processed_tokens=0,
            ),
            2560,
        )

    def test_continuation_keeps_the_page_rounded_minimum(self):
        policy = self.make_policy(1000)
        continuation = self.make_req("continuation", 300000)
        for budget, waiting, expected in [
            # The second request would leave the continuation under 1024 tokens.
            (4096, [self.make_req("a", 2000), self.make_req("b", 2000)], 2048),
            # Mixed decode rows leave a budget off the page grid.
            (4090, [self.make_req("a", 3000)], None),
            (4090, [self.make_req("a", 2500)], 1280),
        ]:
            with self.subTest(budget=budget, waiting=[r.rid for r in waiting]):
                self.assertEqual(
                    policy.continuing_chunk_limit(
                        continuation, waiting, budget, 256, processed_tokens=0
                    ),
                    expected,
                )

    def test_cached_turn_is_sized_by_its_uncached_tail(self):
        """FCFS never matches the waiting queue itself, so the reservation does:
        a turn behind a long cached prefix fits by its new tokens alone."""
        import torch

        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.radix_cache import RadixKey

        policy = self.make_policy(1024)
        history = array("q", range(100000))
        policy.tree_cache.insert(
            InsertParams(
                key=RadixKey(token_ids=history, extra_key=None),
                value=torch.empty(len(history), dtype=torch.bool),
            )
        )
        turn = _make_req("turn", "", list(history) + list(range(-500, 0)))
        self.assertEqual(turn.num_matched_prefix_tokens, 0)
        self.assertEqual(
            policy.continuing_chunk_limit(
                self.make_req("continuation", 300000),
                [turn],
                4096,
                256,
                processed_tokens=0,
            ),
            3584,
        )
        self.assertTrue(policy.fits_shared_chunk(turn, 512))

    def test_off_by_default_and_rejected_where_it_does_not_apply(self):
        policy = self.make_policy(0)
        self.assertIsNone(
            policy.continuing_chunk_limit(
                self.make_req("continuation", 300000),
                [self.make_req("turn", 512)],
                4096,
                256,
                processed_tokens=0,
            )
        )
        self.assertTrue(policy.fits_shared_chunk(self.make_req("cold", 200000), 0))
        for schedule_policy, share_min_tokens in [
            ("shortest-prefill-first", 1024),
            ("fcfs", -1),
        ]:
            with self.subTest(policy=schedule_policy, share=share_min_tokens):
                with self.assertRaises(ValueError):
                    self.make_policy(share_min_tokens, schedule_policy=schedule_policy)


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            queue = self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            queue = self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_shared_prefix_holds_the_longer_request_not_the_shorter(self):
        # long and short share 32 tokens, the dedupe threshold.
        shared = list(range(32))
        long = _make_req("long", "", shared + list(range(1000, 5000)))
        other = _make_req("other", "", list(range(20000, 26000)))
        short = _make_req("short", "", shared + list(range(9000, 9393)))
        for arrived, req in enumerate([long, other, short]):
            req.full_untruncated_fill_ids = req.origin_input_ids[:]
            req.time_stats.wait_queue_entry_time = arrived
        queue = self.policy.calc_priority([long, other, short])
        self.assertEqual([req.rid for req in queue], ["short", "other", "long"])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, processed_tokens=0
            ),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 257)],
                4096,
                256,
                processed_tokens=0,
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 3840)],
                4096,
                256,
                processed_tokens=0,
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256, processed_tokens=0
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
                processed_tokens=0,
            )
        )

    def test_staged_storage_prefix_counts_as_cached(self):
        # A buffer-mode storage hit stays outside the tree until admission.
        staged = self.make_req("staged", 4096, cached=512)
        short = self.make_req("short", 1024)
        tree_cache = self.policy.tree_cache
        staged_end = {staged.cache_request_handle: 4600}
        with (
            patch.object(
                tree_cache, "can_poll_prefetch_progress", return_value=True
            ) as can_poll,
            patch.object(tree_cache, "poll_prefetch_progress", create=True) as poll,
            patch.object(
                tree_cache,
                "staged_storage_prefix_end",
                side_effect=lambda handle: staged_end.get(handle, 0),
            ),
        ):
            queue = [short, staged]
            self.policy.poll_storage_prefetches(queue)
            self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
            self.assertEqual(queue, [staged, short])
            self.assertEqual(
                self.policy.shortest_prefill_chunk_limit(
                    self.make_req("continuation", 16384),
                    [staged],
                    4096,
                    256,
                    processed_tokens=0,
                ),
                3840,
            )
            # Neither a stop policy that polling would cut short nor another
            # schedule policy polls.
            can_poll.return_value = False
            self.policy.poll_storage_prefetches(queue)
            can_poll.return_value = True
            self.policy.policy = CacheAgnosticPolicy.FCFS
            self.policy.poll_storage_prefetches(queue)
        poll.assert_called_once_with(
            [short.cache_request_handle, staged.cache_request_handle]
        )

    def test_aging_promotes_waiting_long_requests(self):
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.5,
        )
        old_long = self.make_req("old_long", 1000)
        new_short = self.make_req("new_short", 10)
        new_short.arrival_processed_tokens = 3000
        queue = [new_short, old_long]
        # Rank = uncached work - 0.5 * prefill tokens processed while waiting.
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=1000)
        self.assertEqual(queue, [new_short, old_long])
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=3000)
        self.assertEqual(queue, [old_long, new_short])

        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(
                continuation, [new_short], 4096, 256, processed_tokens=3000
            ),
            3840,
        )
        fresh_short = self.make_req("fresh_short", 10)
        fresh_short.arrival_processed_tokens = 40000
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(
                continuation, [fresh_short], 4096, 256, processed_tokens=40000
            )
        )

    def test_invalid_aging_factor_is_rejected(self):
        for schedule_policy, factor in [
            ("shortest-prefill-first", -0.5),
            ("shortest-prefill-first", float("nan")),
            ("shortest-prefill-first", float("inf")),
            ("fcfs", 0.5),
        ]:
            with self.subTest(policy=schedule_policy, factor=factor):
                with self.assertRaises(ValueError):
                    SchedulePolicy(
                        policy=schedule_policy,
                        tree_cache=RadixCache.create_simulated(),
                        enable_hierarchical_cache=True,
                        enable_priority_scheduling=False,
                        schedule_low_priority_values_first=False,
                        shortest_prefill_aging_factor=factor,
                    )


class TestSchedulePolicyLongestPromptFirst(CustomTestCase):
    def make_policy(self):
        return SchedulePolicy(
            policy="lpf",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def test_longest_prompt_runs_first_and_equals_keep_arrival_order(self):
        policy = self.make_policy()
        self.assertEqual(policy.policy, CacheAgnosticPolicy.LPF)
        waiting = [
            _make_req("short", "", [1]),
            _make_req("mid-a", "", [1, 2, 3]),
            _make_req("long", "", list(range(10))),
            _make_req("mid-b", "", [4, 5, 6]),
        ]
        with get_context().override_server_args(schedule_policy="lpf"):
            ordered = policy.calc_priority(waiting)
        self.assertEqual([r.rid for r in ordered], ["long", "mid-a", "mid-b", "short"])

    def test_health_probe_is_not_held_back(self):
        policy = self.make_policy()
        probe = _make_req(HEALTH_CHECK_RID_PREFIX + "_0", "", [1])
        waiting = [_make_req("long", "", list(range(10))), probe]
        with get_context().override_server_args(schedule_policy="lpf"):
            ordered = policy.calc_priority(waiting)
        self.assertEqual(ordered[0].rid, probe.rid)

    def test_rank_reads_only_the_request(self):
        """Ranks of a TP group must order a shared queue the same: the key is a
        function of the request alone, not of any cache state."""
        req = _make_req("r", "", list(range(7)))
        req.num_matched_prefix_tokens = 5
        req.prefix_len = 5
        with get_context().override_server_args(schedule_policy="lpf"):
            self.assertEqual(longest_prompt_key(req), (True, -7))

    def test_short_prompt_is_passed_by_a_bounded_number_of_later_arrivals(self):
        """A prompt runs ahead of an earlier arrival only if it is longer by more
        than the yield for each request that arrived in between."""
        policy = self.make_policy()
        short = _make_req("short", "", [1])
        short.arrival_seq = 0
        later = []
        for seq, tokens in ((1, 9), (2, 9), (3, 9), (4, 9)):
            req = _make_req(f"long-{seq}", "", list(range(tokens)))
            req.arrival_seq = seq
            later.append(req)
        with get_context().override_server_args(
            schedule_policy="lpf", lpf_yield_tokens_per_arrival=4
        ):
            ordered = policy.calc_priority([short] + later)
        # 8 tokens longer: ahead of the short prompt one arrival later (4 < 8), level
        # with it two arrivals later (the earlier arrival keeps its place), behind after.
        self.assertEqual(
            [r.rid for r in ordered], ["long-1", "short", "long-2", "long-3", "long-4"]
        )

    def test_a_stream_of_longer_prompts_cannot_hold_a_short_one_back(self):
        """One slot, and a longer prompt arrives before every admission: strict
        longest prompt first never admits the short prompt, the yield admits it
        after (longest - shortest) / yield arrivals."""
        for yield_tokens, admitted_after in ((0, None), (16, 6), (64, 1)):
            with self.subTest(yield_tokens=yield_tokens):
                policy = self.make_policy()
                short = _make_req("short", "", [1])
                short.arrival_seq = 0
                waiting = [short]
                admitted = []
                with get_context().override_server_args(
                    schedule_policy="lpf", lpf_yield_tokens_per_arrival=yield_tokens
                ):
                    for seq in range(1, 41):
                        req = _make_req(f"long-{seq}", "", list(range(101)))
                        req.arrival_seq = seq
                        waiting.append(req)
                        waiting = policy.calc_priority(waiting)
                        admitted.append(waiting.pop(0).rid)
                if admitted_after is None:
                    self.assertNotIn("short", admitted)
                else:
                    self.assertEqual(admitted.index("short"), admitted_after)

    def test_zero_yield_is_strict_longest_prompt_first(self):
        policy = self.make_policy()
        waiting = []
        for seq, tokens in enumerate((1, 3, 10, 3)):
            req = _make_req(f"r{seq}", "", list(range(tokens)))
            req.arrival_seq = seq * 1000
            waiting.append(req)
        with get_context().override_server_args(
            schedule_policy="lpf", lpf_yield_tokens_per_arrival=0
        ):
            ordered = policy.calc_priority(waiting)
        self.assertEqual([r.rid for r in ordered], ["r2", "r1", "r3", "r0"])

    def test_rank_is_the_same_whenever_it_is_read(self):
        """Ranks of a TP group sort at different moments: the key must not change
        between two reads, so it holds no clock."""
        req = _make_req("r", "", list(range(7)))
        req.arrival_seq = 3
        with get_context().override_server_args(
            schedule_policy="lpf", lpf_yield_tokens_per_arrival=5
        ):
            first = longest_prompt_key(req)
            time.sleep(0.01)
            self.assertEqual(longest_prompt_key(req), first)
        self.assertEqual(first, (True, 3 * 5 - 7))

    def test_decode_admission_follows_the_configured_policy(self):
        for schedule_policy, expected in [
            ("lpf", longest_prompt_key),
            ("fcfs", None),
            ("lpm", None),
            ("lof", None),
        ]:
            with self.subTest(policy=schedule_policy):
                with get_context().override_server_args(
                    schedule_policy=schedule_policy
                ):
                    self.assertIs(decode_admission_key(), expected)


if __name__ == "__main__":
    unittest.main()
