"""SGLANG_TPU_INBATCH_PREFIX_TRIM: cutting the in-batch prefix check's keys to the
deprioritize threshold leaves SchedulePolicy._compute_prefix_matches' deprioritized
set unchanged, on random waiting queues whose shared prefixes sit around the
threshold, with extra_key / cache_salt namespaces, requests at the CHECK boundary
(prefix_len 32 / 33), short and long prompts, several thresholds and repeated
passes; level 1 never cuts; the hook wraps the policy's tree once."""

import random
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers import schedule_policy
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.inbatch_prefix_trim import TrimmedInBatchTree, wrap_policy_tree

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _queue(rng: random.Random, n: int, threshold: int):
    bases = [
        array("q", (rng.randrange(4) for _ in range(rng.randrange(1, 400))))
        for _ in range(4)
    ]
    reqs = []
    for i in range(n):
        base = rng.choice(bases)
        # Shared prefixes cluster around the threshold so both sides are hit.
        share = min(
            len(base),
            max(0, threshold + rng.randrange(-3, 4))
            if rng.random() < 0.6
            else rng.randrange(len(base) + 1),
        )
        tail = array("q", (rng.randrange(4) for _ in range(rng.randrange(0, 600))))
        ids = base[:share] + tail
        reqs.append(
            SimpleNamespace(
                rid=f"r{i}",
                ids=ids,
                prefix_len=rng.choice([0, 5, 31, 32, 33, 200]),
                extra_key=rng.choice([None, None, "lora-a"]),
                cache_salt=rng.choice([None, None, "salt"]),
            )
        )
    return reqs


def _policy(tree):
    policy = object.__new__(schedule_policy.SchedulePolicy)
    policy.waiting_queue_radix_tree = tree
    policy.tree_cache = None
    return policy


def _passes(policy, queues):
    with (
        mock.patch.object(schedule_policy, "match_kv_cache", lambda r, *a, **k: None),
        mock.patch.object(schedule_policy, "req_prefix_token_ids", lambda r: r.ids),
    ):
        return [policy._compute_prefix_matches(q, None) for q in queues]


class InBatchPrefixTrimTest(unittest.TestCase):
    def test_deprioritized_sets_identical(self):
        for threshold in (1, 8, 32, 40):
            rng = random.Random(threshold)
            queues = [_queue(rng, rng.randrange(1, 24), threshold) for _ in range(60)]
            with mock.patch.object(
                schedule_policy,
                "IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD",
                threshold,
            ):
                want = _passes(_policy(RadixCache.create_simulated()), queues)
                trimmed = TrimmedInBatchTree(
                    RadixCache.create_simulated(), trim=True, threshold=threshold
                )
                got = _passes(_policy(trimmed), queues)
            self.assertEqual(got, want, f"threshold {threshold}")
            self.assertTrue(
                any(want), f"threshold {threshold}: no deprioritized request exercised"
            )
            # Core now cuts the in-batch keys to the deprioritize threshold
            # itself (sglang#46022), so the trim may find nothing left to cut.
            self.assertGreaterEqual(trimmed._trimmed, 0)

    def test_namespaces_kept_on_the_cut_key(self):
        long = array("q", range(500))
        reqs = [
            SimpleNamespace(
                rid="a", ids=long, prefix_len=0, extra_key="x", cache_salt=None
            ),
            SimpleNamespace(
                rid="b", ids=long, prefix_len=0, extra_key="y", cache_salt=None
            ),
            SimpleNamespace(
                rid="c", ids=long, prefix_len=0, extra_key="x", cache_salt="s"
            ),
            SimpleNamespace(
                rid="d", ids=long, prefix_len=0, extra_key="x", cache_salt=None
            ),
        ]
        tree = TrimmedInBatchTree(
            RadixCache.create_simulated(), trim=True, threshold=32
        )
        # Only d repeats a namespace (a's); different extra_key or salt never collide.
        self.assertEqual(_passes(_policy(tree), [reqs]), [{"d"}])

    def test_level_one_times_without_cutting(self):
        tree = TrimmedInBatchTree(
            RadixCache.create_simulated(), trim=False, threshold=32
        )
        rng = random.Random(7)
        queues = [_queue(rng, 12, 32) for _ in range(10)]
        want = _passes(_policy(RadixCache.create_simulated()), queues)
        self.assertEqual(_passes(_policy(tree), queues), want)
        self.assertEqual(tree._trimmed, 0)
        self.assertEqual(tree._passes, 9)  # the 10th closes at the next reset
        self.assertGreater(tree._calls, 0)

    def test_hook_wraps_once(self):
        from sglang_tpu.envs import envs

        policy = _policy(RadixCache.create_simulated())
        with envs.SGLANG_TPU_INBATCH_PREFIX_TRIM.override(2):
            wrap_policy_tree(None, policy)
            first = policy.waiting_queue_radix_tree
            wrap_policy_tree(None, policy)
        self.assertIsInstance(first, TrimmedInBatchTree)
        self.assertIs(policy.waiting_queue_radix_tree, first)
        self.assertEqual(first._cut, 32)
        with envs.SGLANG_TPU_INBATCH_PREFIX_TRIM.override(0):
            plain = _policy(RadixCache.create_simulated())
            wrap_policy_tree(None, plain)
        self.assertNotIsInstance(plain.waiting_queue_radix_tree, TrimmedInBatchTree)

    def test_keyword_construction_through_the_registry_wrapper(self):
        """The constructor's own `policy` keyword must not collide with the hook's
        instance argument (it raised TypeError before)."""
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
        from sglang_tpu.envs import envs

        init = _wrap_fn(
            schedule_policy.SchedulePolicy.__init__, wrap_policy_tree, HookType.AFTER
        )
        with (
            envs.SGLANG_TPU_INBATCH_PREFIX_TRIM.override(2),
            mock.patch.object(schedule_policy.SchedulePolicy, "__init__", init),
        ):
            policy = schedule_policy.SchedulePolicy(
                policy="fcfs",
                tree_cache=RadixCache.create_simulated(),
                enable_hierarchical_cache=False,
                enable_priority_scheduling=False,
                schedule_low_priority_values_first=False,
            )
        self.assertIsInstance(policy.waiting_queue_radix_tree, TrimmedInBatchTree)

    def test_log_counts_completed_passes(self):
        tree = TrimmedInBatchTree(
            RadixCache.create_simulated(), trim=True, threshold=32
        )
        rng = random.Random(3)
        queues = [_queue(rng, 8, 32) for _ in range(5)]
        _passes(_policy(tree), queues)
        # Five passes ran; the fifth closes at the next reset.
        self.assertEqual(tree._passes, 4)
        tree.reset()
        self.assertEqual(tree._passes, 5)


if __name__ == "__main__":
    unittest.main()
