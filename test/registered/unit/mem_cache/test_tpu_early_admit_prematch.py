"""CPU checks of early admission (sglang_tpu/early_admit.py,
SGLANG_TPU_EARLY_ADMIT_PREMATCH): priming the next prefill pass's radix walks through the held matches
(sglang_tpu/calc_priority_held_match.py HeldMatchState.prime).

The Rust TreeCore is not needed: a fake core with the held-match contract (walk,
touch_match_path, is_full_device_evicted, inserts through on_insert, evictions
through evict_seq) drives the real HeldMatchState, the real key builders
(_req_radix_key, req_prefix_token_ids) and the real prime_waiting / slot hooks.

- equivalence: a randomized stream of passes, primed vs never primed, with
  arrivals, aborts, inserts (extending a held match or elsewhere), evictions,
  unknown native calls and grown token arrays between the priming and the pass;
  every match result of every pass equals a fresh walk, and the LRU order (last
  touch per node) equals the unprimed world's;
- fault injection, one case per invalidation cause;
- slot hooks: only after a launch, only on the scheduler thread, once per
  iteration, only while the wait would block, stops when the result is ready,
  countdown and free-KV gates, an error disables priming without failing the step;
- multi-rank lockstep: per-rank priming and faults never change what each rank's
  admission computes (the MLP-sync inputs);
- default-off inertness.
"""

from __future__ import annotations

import random
import threading
import unittest
from array import array

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams, MatchResult
from sglang.srt.mem_cache.common import _req_radix_key, req_prefix_token_ids
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import calc_priority_held_match as held_mod
from sglang_tpu import early_admit
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE = 4
ROOT = ("root",)


# ---- fake tree core with the held-match contract ----------------------------


class FakeBinding:
    def __init__(self, tree: FakeTree):
        self.tree = tree

    def touch_match_path(self, node) -> None:
        self.tree.touch(node)

    def is_full_device_evicted(self, node) -> bool:
        return not self.tree.alive(node)


class FakeTree:
    """Page-aligned prefix store: a node is the matched prefix itself."""

    def __init__(self):
        self.seqs: list[tuple] = []
        self.clock = 0
        self.last_touch: dict = {}
        self.walks = 0

    def alive(self, node) -> bool:
        if node == ROOT:
            return True
        n = len(node)
        return any(s[:n] == node for s in self.seqs)

    def touch(self, node) -> None:
        # A match touches its whole path (every page-boundary prefix).
        self.clock += 1
        self.last_touch[ROOT] = self.clock
        if node != ROOT:
            for m in range(PAGE, len(node) + 1, PAGE):
                self.last_touch[node[:m]] = self.clock

    def peek(self, tokens, raw_len: int):
        clock, touches, walks = self.clock, dict(self.last_touch), self.walks
        try:
            return self.walk(tokens, raw_len)
        finally:
            self.clock, self.last_touch, self.walks = clock, touches, walks

    def walk(self, tokens, raw_len: int):
        self.walks += 1
        aligned = raw_len - raw_len % PAGE
        best = 0
        for s in self.seqs:
            m = 0
            lim = min(aligned, len(s) - len(s) % PAGE)
            while m + PAGE <= lim and tuple(tokens[m : m + PAGE]) == s[m : m + PAGE]:
                m += PAGE
            best = max(best, m)
        node = ROOT if best == 0 else tuple(tokens[:best])
        self.touch(node)
        return best, node

    def lru_order(self):
        live = [n for n in self.last_touch if self.alive(n)]
        return sorted(live, key=lambda n: (self.last_touch[n], len(n), n))


class FakeCore:
    """HeldMatchMixin.match_prefix over a fake walk."""

    def __init__(self, tree: FakeTree):
        self.tree = tree
        self._binding = FakeBinding(tree)
        self._held_match = held_mod.HeldMatchState(self, PAGE)
        # Matched prefixes (token tuples) at which a walk would split a node.
        self.split_at: set = set()

    def match_full_device_prefix(self, key):
        """Read-only probe: (matched, node, node_end); node_end > matched when
        the match ends inside a node (a walk would split it)."""
        m, node = self.tree.peek(key.token_ids, key._raw_len())
        return m, node, m + (PAGE if node in self.split_at else 0)

    def _walk(self, params):
        key = params.key
        m, node = self.tree.walk(key.token_ids, key._raw_len())
        return MatchResult(
            device_prefix_len=m,
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
            full_kv_hit_length=m,
        )

    def match_prefix(self, params):
        state = self._held_match
        if state is None or not state.in_pass or params.req is None:
            return self._walk(params)
        return state.match(params, self._walk)

    # tree changes, as the observed binding classifies them
    def insert(self, tokens) -> None:
        from sglang.srt.mem_cache.radix_cache import RadixKey

        self._held_match.on_insert(RadixKey(token_ids=array("q", tokens)))
        self._held_match._insert_checked = False
        self.tree.seqs.append(tuple(tokens))

    def evict(self, idx: int) -> None:
        self._held_match.evict_seq += 1
        del self.tree.seqs[idx]

    def other_native_call(self) -> None:
        self._held_match.drop_all("other")


class FakeCache:
    def __init__(self):
        self.tree = FakeTree()
        self.tree_core = FakeCore(self.tree)
        self.disable = False
        self.actions = []
        self.reprefill_tail = 0

    def _apply_cache_actions(self, actions) -> None:
        self.actions.extend(actions)

    def supports_mamba(self) -> bool:
        return False

    def window_reprefill_tail_tokens(self, req=None) -> int:
        return self.reprefill_tail


class FakeReq:
    def __init__(self, rid: str, tokens):
        self.rid = rid
        self.origin_input_ids = array("q", tokens)
        self.output_ids = array("q")
        self.full_untruncated_fill_ids = array("q")
        self.extra_key = None
        self.cache_salt = None
        self.multimodal_inputs = None
        self.session = None
        self.positional_embed_overrides = None
        self.input_embeds = None
        self._finished = False

    def finished(self) -> bool:
        return self._finished

    def is_dllm(self) -> bool:
        return False

    def _compute_max_prefix_len(self, input_len: int) -> int:
        return max(input_len - 1, 0)

    def refresh_fill_ids(self) -> None:
        # Req.refresh_fill_ids: rebuild when the lengths disagree, else extend in place.
        have = len(self.full_untruncated_fill_ids) - len(self.origin_input_ids)
        if self.full_untruncated_fill_ids is not self.origin_input_ids and (
            0 <= have <= len(self.output_ids)
        ):
            self.full_untruncated_fill_ids.extend(self.output_ids[have:])
        else:
            self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids


class FakeAllocator:
    pools_share_memory = False

    def __init__(self, free: int):
        self.free = free

    def available_size(self) -> int:
        return self.free


class FakeScheduler:
    def __init__(self, cache: FakeCache, free: int = 10**6):
        self.tree_cache = cache
        self.waiting_queue: list = []
        self.token_to_kv_pool_allocator = FakeAllocator(free)
        self.max_prefill_tokens = 64
        self._prefill_decode_interval_remaining = 0


# ---- the real call shapes ---------------------------------------------------


def priority_params(cache, req):
    """SchedulePolicy._compute_prefix_matches -> match_kv_cache(r, cache, tokens)."""
    tokens = req_prefix_token_ids(req)
    return MatchPrefixParams(key=_req_radix_key(cache, req, tokens, None), req=req)


def admission_params(cache, req):
    """Req.init_next_round_input -> match_kv_cache(..., max_prefix_len=cap)."""
    req.refresh_fill_ids()
    fill = req.full_untruncated_fill_ids
    key = _req_radix_key(cache, req, fill, req._compute_max_prefix_len(len(fill)))
    return MatchPrefixParams(key=key, req=req)


def run_pass(cache, waiting, n_admit: int):
    """One prefill pass: calc_priority's matches (pass scope) then the admission
    loop's matches (admission scope, as scoped_admission_match sets it)."""
    core, state = cache.tree_core, cache.tree_core._held_match
    out = []
    state.begin_pass()
    try:
        for r in waiting:
            res = core.match_prefix(priority_params(cache, r))
            out.append(("p", r.rid, res.device_prefix_len, res.best_match_node))
    finally:
        state.end_pass(waiting)
    for r in waiting[:n_admit]:
        state.begin_scope(held_mod.KIND_ADMISSION)
        try:
            res = core.match_prefix(admission_params(cache, r))
        finally:
            state.end_scope()
        out.append(("a", r.rid, res.device_prefix_len, res.best_match_node))
    return out


def fresh_walks(cache, waiting, n_admit: int):
    """What a walk on the current tree returns (no holds, no touches kept)."""
    clock, touches = cache.tree.clock, dict(cache.tree.last_touch)
    out = []
    for r in waiting:
        key = priority_params(cache, r).key
        m, node = cache.tree.walk(key.token_ids, key._raw_len())
        out.append(("p", r.rid, m, node))
    for r in waiting[:n_admit]:
        fill = req_prefix_token_ids(r)
        key = _req_radix_key(cache, r, fill, r._compute_max_prefix_len(len(fill)))
        m, node = cache.tree.walk(key.token_ids, key._raw_len())
        out.append(("a", r.rid, m, node))
    cache.tree.clock, cache.tree.last_touch = clock, touches
    return out


def _never():
    return False


def _spy_prime(cache) -> list:
    """Record every HeldMatchState.prime call (kind) on this cache."""
    held = cache.tree_core._held_match
    real = held.prime
    calls = []

    def spy(params, kind, apply_actions):
        calls.append(kind)
        return real(params, kind, apply_actions)

    held.prime = spy
    return calls


class _Env:
    def __enter__(self):
        self._ctx = envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(True)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self._ctx.__exit__(*exc)


class TestPrimeEquivalence(CustomTestCase):
    def _world(self):
        return FakeCache(), FakeScheduler(None)

    def test_randomized_primed_vs_unprimed(self):
        with _Env():
            for seed in range(40):
                self._one_stream(seed)

    def _one_stream(self, seed: int):
        rng = random.Random(seed)
        A, B = FakeCache(), FakeCache()  # A primed, B never primed
        sA, sB = FakeScheduler(A), FakeScheduler(B)
        base = [rng.randrange(3) for _ in range(64)]

        def new_tokens():
            n = rng.choice((5, 9, 16, 23, 40))
            pre = rng.choice((0, 4, 8, 16, 24))
            return base[:pre] + [rng.randrange(3, 9) for _ in range(n)]

        for _ in range(3):
            t = new_tokens()
            A.tree_core.insert(t)
            B.tree_core.insert(t)
        rid = 0
        aborted_paths: list = []
        for step in range(30):
            # arrivals
            for _ in range(rng.randrange(3)):
                t = new_tokens()
                sA.waiting_queue.append(FakeReq(f"r{rid}", t))
                sB.waiting_queue.append(FakeReq(f"r{rid}", t))
                rid += 1
            # priming in world A only (sometimes cut short, as query() would)
            if rng.random() < 0.8:
                budget = [rng.randrange(1, 12)]

                def stop():
                    budget[0] -= 1
                    return budget[0] < 0

                early_admit.prime_waiting(sA, stop, early_admit.EarlyAdmitState())
            # events between the priming and the pass, same in both worlds
            ev = rng.random()
            aborted = None
            if ev < 0.25 and sA.waiting_queue:
                # an insert that may extend a waiting request's match
                i = rng.randrange(len(sA.waiting_queue))
                t = list(sA.waiting_queue[i].origin_input_ids)[
                    : rng.choice((8, 12, 20))
                ]
                t += [rng.randrange(3)] * 4
                A.tree_core.insert(t)
                B.tree_core.insert(t)
            elif ev < 0.4:
                t = new_tokens()
                A.tree_core.insert(t)
                B.tree_core.insert(t)
            elif ev < 0.5 and len(A.tree.seqs) > 1:
                i = rng.randrange(len(A.tree.seqs))
                A.tree_core.evict(i)
                B.tree_core.evict(i)
            elif ev < 0.55:
                A.tree_core.other_native_call()
                B.tree_core.other_native_call()
            elif ev < 0.6 and sA.waiting_queue:
                # a retracted-style request: its token content grows
                i = rng.randrange(len(sA.waiting_queue))
                for s in (sA, sB):
                    s.waiting_queue[i].output_ids.append(7)
            elif ev < 0.65 and sA.waiting_queue:
                # a walk of this request would split a node: never primed
                i = rng.randrange(len(sA.waiting_queue))
                m, node = A.tree.peek(
                    sA.waiting_queue[i].origin_input_ids,
                    len(sA.waiting_queue[i].origin_input_ids),
                )
                A.tree_core.split_at.add(node)
            elif ev < 0.72 and sA.waiting_queue:
                i = rng.randrange(len(sA.waiting_queue))
                aborted = sA.waiting_queue[i].rid
                aborted_paths.append(tuple(sA.waiting_queue[i].origin_input_ids))
                aborted_paths.append(ROOT)
                for s in (sA, sB):
                    s.waiting_queue.pop(i)
            n_admit = rng.randrange(3)
            expect = fresh_walks(B, sB.waiting_queue, n_admit)
            got_b = run_pass(B, sB.waiting_queue, n_admit)
            got_a = run_pass(A, sA.waiting_queue, n_admit)
            self.assertEqual(got_b, expect, f"seed {seed} step {step}: B vs fresh")
            self.assertEqual(got_a, got_b, f"seed {seed} step {step}: primed vs cold")

            # Full LRU order over every live node, except the path of a request
            # aborted after priming (its primed touch has no pass touch: the
            # documented caveat, tested in TestFaultInjection).
            def lru(tree):
                return [
                    n
                    for n in tree.lru_order()
                    if not any(n == t[: len(n)] for t in aborted_paths)
                ]

            self.assertEqual(lru(A.tree), lru(B.tree), f"seed {seed} step {step}: LRU")
            # admitted requests leave the queue
            for s in (sA, sB):
                del s.waiting_queue[:n_admit]

    def test_priming_touches_once_per_walk(self):
        """A prime walk touches its path once (the walk's own touch); a reuse at
        the pass touches once more, exactly like the walk it replaces."""
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)) + [1, 2, 3, 4])
            sched.waiting_queue = [
                FakeReq("a", list(range(16)) + [9] * 8),
                FakeReq("b", list(range(8)) + [7] * 9),
            ]
            c0, w0 = cache.tree.clock, cache.tree.walks
            walked = early_admit.prime_waiting(
                sched, _never, early_admit.EarlyAdmitState()
            )
            self.assertEqual(cache.tree.walks - w0, walked)
            self.assertEqual(cache.tree.clock - c0, walked)
            c1 = cache.tree.clock
            run_pass(cache, sched.waiting_queue, 2)
            self.assertEqual(cache.tree.clock - c1, 4)  # 2 priority + 2 admission

    def test_retracted_request_not_primed(self):
        """Output tokens: the key array is rebuilt per call (a copy and a
        compare every slot), so a retracted request is left to the pass."""
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)))
            r = FakeReq("r", list(range(12)) + [5] * 5)
            r.output_ids.extend([3, 3])
            sched.waiting_queue = [r]
            calls = _spy_prime(cache)
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(calls, [])

    def test_full_batch_skips_priming(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            sched.waiting_queue = [FakeReq("z", list(range(9)))]

            class _Full:
                batch_is_full = True

            sched.running_batch = _Full()
            calls = _spy_prime(cache)
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(calls, [])

    def test_primed_pass_reuses_instead_of_walking(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)) + [1, 2, 3, 4])
            sched.waiting_queue = [FakeReq("a", list(range(16)) + [9] * 8)]
            walked = early_admit.prime_waiting(
                sched, _never, early_admit.EarlyAdmitState()
            )
            self.assertEqual(walked, 2)  # priority key + admission key
            w0 = cache.tree.walks
            out = run_pass(cache, sched.waiting_queue, 1)
            self.assertEqual(cache.tree.walks, w0)  # both reused
            self.assertEqual([x[2] for x in out], [16, 16])
            counts = cache.tree_core._held_match.counts
            self.assertEqual(counts["reused_a"], 1)
            # priming again finds valid holds and touches nothing
            clock = cache.tree.clock
            early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
            self.assertEqual(cache.tree.clock, clock)


class TestFaultInjection(CustomTestCase):
    """Each invalidation cause between the priming and the pass: the pass must
    return what a fresh walk returns."""

    def _setup(self):
        cache = FakeCache()
        sched = FakeScheduler(cache)
        cache.tree_core.insert(list(range(12)) + [50, 51, 52, 53])
        req = FakeReq("x", list(range(12)) + [60, 61, 62, 63, 64, 65, 66, 67, 68])
        sched.waiting_queue = [req]
        early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
        return cache, sched, req

    def _check(self, cache, sched, n_admit=1):
        expect = fresh_walks(cache, sched.waiting_queue, n_admit)
        self.assertEqual(run_pass(cache, sched.waiting_queue, n_admit), expect)

    def test_insert_extending_hold(self):
        with _Env():
            cache, sched, req = self._setup()
            cache.tree_core.insert(list(range(12)) + [60, 61, 62, 63, 99])
            self.assertGreater(cache.tree_core._held_match.counts["dropped_insert"], 0)
            self._check(cache, sched)
            self.assertEqual(run_pass(cache, sched.waiting_queue, 1)[0][2], 16)

    def test_insert_elsewhere_keeps_hold(self):
        with _Env():
            cache, sched, _ = self._setup()
            cache.tree_core.insert([90, 91, 92, 93, 94, 95, 96, 97])
            w0 = cache.tree.walks
            self._check(cache, sched)
            self.assertEqual(cache.tree.walks - w0, 2)  # only fresh_walks' own

    def test_eviction_of_matched_node(self):
        with _Env():
            cache, sched, _ = self._setup()
            cache.tree_core.evict(0)
            self._check(cache, sched)
            self.assertEqual(run_pass(cache, sched.waiting_queue, 1)[0][2], 0)

    def test_eviction_elsewhere(self):
        with _Env():
            cache, sched, _ = self._setup()
            cache.tree_core.insert([90, 91, 92, 93, 94])
            cache.tree_core.evict(1)
            self._check(cache, sched)

    def test_other_native_call(self):
        with _Env():
            cache, sched, _ = self._setup()
            cache.tree_core.other_native_call()
            self._check(cache, sched)

    def test_token_content_change(self):
        with _Env():
            cache, sched, req = self._setup()
            req.output_ids.append(5)
            self._check(cache, sched)

    def test_admission_hold_by_content(self):
        with _Env():
            cache, sched, req = self._setup()
            # the admission array is rebuilt (a new object, equal content,
            # proven by _content_stamp): reused
            state = cache.tree_core._held_match
            run_pass(cache, sched.waiting_queue, 1)
            self.assertEqual(state.counts["reused_a"], 1)
            # equal length, different content: walked
            req2 = FakeReq("y", list(range(12)) + [60] * 9)
            p = admission_params(cache, req2)
            held = state.holds.get((id(req), "a"))
            self.assertIsNotNone(held)
            self.assertFalse(
                state._hold_valid(held, req, p.key, p.key.token_ids, p.key._raw_len())
            )

    def test_priority_hold_keeps_identity_rule(self):
        with _Env():
            cache, sched, req = self._setup()
            state = cache.tree_core._held_match
            p = priority_params(cache, req)
            copy_key = _req_radix_key(cache, req, array("q", p.key.token_ids), None)
            held = state.holds[(id(req), "p")]
            self.assertFalse(
                state._hold_valid(
                    held, req, copy_key, copy_key.token_ids, copy_key._raw_len()
                )
            )

    def test_abort_after_priming_leaves_one_touch(self):
        """The documented caveat: a request that leaves the queue before any
        pass matches it keeps its primed touch (recency only, never tokens)."""
        with _Env():
            cache, sched, req = self._setup()
            node = cache.tree_core._held_match.holds[(id(req), "p")].node
            sched.waiting_queue.clear()
            self.assertIn(node, cache.tree.last_touch)
            run_pass(cache, sched.waiting_queue, 0)
            self.assertEqual(cache.tree.lru_order()[-1], node)

    def test_split_walk_not_primed(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)))
            r = FakeReq("s", list(range(8)) + [9] * 9)
            m, node = cache.tree.peek(r.origin_input_ids, len(r.origin_input_ids))
            cache.tree_core.split_at.add(node)
            sched.waiting_queue = [r]
            c0 = cache.tree.clock
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(cache.tree.clock, c0)  # no touch, no walk
            self.assertEqual(cache.tree_core._held_match.counts["prime_split"], 2)

    def test_no_copy_off_primes_admission_only(self):
        with envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(False):
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)))
            r = FakeReq("n", list(range(12)) + [5] * 5)
            sched.waiting_queue = [r]
            self.assertEqual(
                early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState()),
                1,
            )
            holds = cache.tree_core._held_match.holds
            self.assertIn((id(r), "a"), holds)
            self.assertNotIn((id(r), "p"), holds)
            self._check(cache, sched)

    def test_bounded_pass_primes_admission_only(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)

            class _Policy:
                _bounded_active = True

            sched.policy = _Policy()
            cache.tree_core.insert(list(range(16)))
            r = FakeReq("b", list(range(12)) + [5] * 5)
            sched.waiting_queue = [r]
            early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
            self.assertNotIn((id(r), "p"), cache.tree_core._held_match.holds)

    def test_reprefill_tail(self):
        with _Env():
            cache, sched, req = self._setup()
            cache.reprefill_tail = 5  # caps both keys; the primed holds miss
            self._check(cache, sched)
            cache2, sched2, _ = self._setup()
            cache2.reprefill_tail = 5
            sched2.waiting_queue = [FakeReq("t", list(range(12)) + [60] * 9)]
            early_admit.prime_waiting(sched2, _never, early_admit.EarlyAdmitState())
            w0 = cache2.tree.walks
            self._check(cache2, sched2)
            self.assertEqual(cache2.tree.walks - w0, 2)  # fresh_walks only: reused

    def test_nested_admission_scope_in_pass(self):
        with _Env():
            cache, sched, req = self._setup()
            state = cache.tree_core._held_match
            state.begin_pass()
            state.begin_scope(held_mod.KIND_ADMISSION)
            res = cache.tree_core.match_prefix(admission_params(cache, req))
            state.end_scope()
            self.assertEqual(state._kinds, [held_mod.KIND_PRIORITY])
            res_p = cache.tree_core.match_prefix(priority_params(cache, req))
            state.end_pass(sched.waiting_queue)
            self.assertEqual(state.counts["reused_a"], 1)
            self.assertEqual(state.counts["reused"], 2)
            self.assertEqual((res.device_prefix_len, res_p.device_prefix_len), (12, 12))

    def test_finished_request_not_primed(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            r = FakeReq("f", list(range(9)))
            r._finished = True
            sched.waiting_queue = [r]
            calls = _spy_prime(cache)
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(calls, [])

    def test_new_arrival_after_priming_walks_at_pass(self):
        with _Env():
            cache, sched, _ = self._setup()
            sched.waiting_queue.insert(0, FakeReq("new", list(range(12)) + [70] * 5))
            self._check(cache, sched, n_admit=2)

    def test_insert_in_progress_skips_priming(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            sched.waiting_queue = [FakeReq("z", list(range(9)))]
            cache.tree_core._held_match._insert_ongoing = True
            self.assertEqual(
                early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState()),
                0,
            )


def _old_content_compare(a, b, n: int) -> bool:
    """The removed _same_prefix: CPython compares the two byte views element by
    element."""
    width = n * a.itemsize
    return memoryview(a).cast("B")[:width] == memoryview(b).cast("B")[:width]


class TestAdmissionHoldO1(CustomTestCase):
    """The admission hold's validity check is O(1) (_content_stamp: the hold
    and the admission key are the request's own origin / output / fill arrays,
    by identity and length) and exact."""

    def _primed(self, tokens, cache=None):
        cache = cache or FakeCache()
        sched = FakeScheduler(cache)
        cache.tree_core.insert(list(tokens[:16]) + [-1, -2, -3, -4])
        req = FakeReq("x", tokens)
        sched.waiting_queue = [req]
        early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
        state = cache.tree_core._held_match
        h = state.holds[(id(req), held_mod.KIND_ADMISSION)]
        return cache, sched, req, state, h

    def _valid_at_admission(self, cache, state, req, h) -> bool:
        """_hold_valid as the admission loop's match calls it (admission scope,
        fill refreshed)."""
        p = admission_params(cache, req)
        state.begin_scope(held_mod.KIND_ADMISSION)
        try:
            return state._hold_valid(h, req, p.key, p.key.token_ids, p.key._raw_len())
        finally:
            state.end_scope()

    def test_cost_at_250k_tokens(self):
        """Fails on the content compare: at 250K tokens the admission check must
        be >= 20x faster than the content compare (a ratio, robust to VM
        noise)."""
        import time

        n = 250_000
        tokens = list(range(16)) + [7] * (n - 16)
        with _Env():
            cache, _, req, state, h = self._primed(tokens)
            p = admission_params(cache, req)
            fill = p.key.token_ids
            self.assertIsNot(fill, h.tokens)  # the rebuilt fill copy
            raw_len = p.key._raw_len()

            def best(fn, reps):
                t_min = float("inf")
                for _ in range(reps):
                    t = time.perf_counter()
                    fn()
                    t_min = min(t_min, time.perf_counter() - t)
                return t_min

            def check():
                state.begin_scope(held_mod.KIND_ADMISSION)
                try:
                    assert state._hold_valid(h, req, p.key, fill, raw_len)
                finally:
                    state.end_scope()

            t_new = best(check, 200)
            t_old = best(lambda: _old_content_compare(h.tokens, fill, raw_len), 5)
            ratio = t_old / max(t_new, 1e-9)
            print(
                f"admission check at {n} tokens: {t_new * 1e6:.2f} us; content "
                f"compare {t_old * 1e3:.3f} ms; ratio x{ratio:.0f}"
            )
            self.assertGreaterEqual(ratio, 20.0)

    def test_new_object_same_content_valid(self):
        with _Env():
            cache, sched, req, state, h = self._primed(list(range(12)) + [60] * 9)
            self.assertTrue(self._valid_at_admission(cache, state, req, h))
            # and back: the admission walk's hold (fill array) serves priming's
            # origin array, in O(1)
            state.holds.clear()
            run_pass(cache, sched.waiting_queue, 1)
            h2 = state.holds[(id(req), held_mod.KIND_ADMISSION)]
            self.assertIs(h2.tokens, req.full_untruncated_fill_ids)
            st = early_admit.EarlyAdmitState()
            early_admit.prime_waiting(sched, _never, st)
            self.assertEqual(state.counts["prime_held_a"], 1)

    def test_changed_token_invalid(self):
        """A writer replaces the prompt (equal length, one token changed) and
        resets the fill, as the core's writers do: invalid, and the pass
        returns the fresh walk."""
        with _Env():
            cache, sched, req, state, h = self._primed(list(range(12)) + [60] * 9)
            changed = array("q", req.origin_input_ids)
            changed[5] = 99
            req.origin_input_ids = changed
            req.full_untruncated_fill_ids = array("q")
            self.assertFalse(self._valid_at_admission(cache, state, req, h))
            expect = fresh_walks(cache, sched.waiting_queue, 1)
            self.assertEqual(run_pass(cache, sched.waiting_queue, 1), expect)
            self.assertEqual(expect[1][2], 4)

    def test_foreign_equal_array_not_proven(self):
        """An equal array that is not the request's own origin / fill: not
        provable in O(1), so walked (never a content compare)."""
        with _Env():
            cache, _, req, state, h = self._primed(list(range(12)) + [60] * 9)
            copy = array("q", req.origin_input_ids)
            key = _req_radix_key(cache, req, copy, req._compute_max_prefix_len(21))
            state.begin_scope(held_mod.KIND_ADMISSION)
            try:
                self.assertFalse(state._hold_valid(h, req, key, copy, key._raw_len()))
            finally:
                state.end_scope()

    def test_fill_form_only_in_admission_scope(self):
        with _Env():
            cache, _, req, state, h = self._primed(list(range(12)) + [60] * 9)
            p = admission_params(cache, req)
            # outside an admission scope (e.g. priming) the fill array is not
            # trusted to be refreshed
            self.assertFalse(
                state._hold_valid(h, req, p.key, p.key.token_ids, p.key._raw_len())
            )

    def test_appended_output_invalid(self):
        with _Env():
            cache, sched, req, state, h = self._primed(list(range(12)) + [60] * 9)
            req.output_ids.append(5)
            self.assertFalse(self._valid_at_admission(cache, state, req, h))
            expect = fresh_walks(cache, sched.waiting_queue, 1)
            self.assertEqual(run_pass(cache, sched.waiting_queue, 1), expect)

    def test_stamp_compare(self):
        """_same_content alone (raw_len and the other guards aside)."""
        o, u = array("q", [1, 2]), array("q", [3])
        stamp = held_mod._same_content
        self.assertTrue(stamp((o, 2, None, 0), (o, 2, None, 0)))
        self.assertTrue(stamp((o, 2, u, 1), (o, 2, u, 1)))
        self.assertFalse(stamp((o, 2, None, 0), (o, 2, u, 1)))  # output count
        self.assertFalse(stamp((o, 2, u, 1), (o, 2, array("q", [3]), 1)))
        self.assertFalse(stamp((o, 2, None, 0), (array("q", [1, 2]), 2, None, 0)))
        self.assertFalse(stamp((o, 2, None, 0), (o, 1, None, 0)))
        self.assertFalse(stamp(None, None))
        self.assertFalse(stamp((o, 2, None, 0), None))

    def test_retraction_invalid(self):
        """Retraction with output: the hold taken over origin + output is
        invalid once the output is reset (new array) and regrown to the same
        length with a different token."""
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)))
            req = FakeReq("r", list(range(12)) + [60] * 9)
            req.output_ids.extend([3, 3])
            sched.waiting_queue = [req]
            state = cache.tree_core._held_match
            run_pass(cache, sched.waiting_queue, 1)
            h = state.holds[(id(req), held_mod.KIND_ADMISSION)]
            self.assertEqual(h.stamp[3], 2)
            self.assertTrue(self._valid_at_admission(cache, state, req, h))
            # same object, same length: valid (append-only contract)
            req.output_ids = array("q")  # retraction / PD requeue: new array
            self.assertFalse(self._valid_at_admission(cache, state, req, h))
            req.output_ids.extend([3, 4])  # same length again, other content
            self.assertFalse(self._valid_at_admission(cache, state, req, h))
            expect = fresh_walks(cache, sched.waiting_queue, 1)
            self.assertEqual(run_pass(cache, sched.waiting_queue, 1), expect)

    def test_abort_invalid(self):
        """Req.set_finish_with_abort: a 1-token stub prompt and finished."""
        with _Env():
            cache, sched, req, state, h = self._primed(list(range(12)) + [60] * 9)
            req.origin_input_ids = array("q", [0])
            self.assertFalse(self._valid_at_admission(cache, state, req, h))
            req._finished = True
            w0 = cache.tree.walks
            state.begin_scope(held_mod.KIND_ADMISSION)
            try:
                cache.tree_core.match_prefix(admission_params(cache, req))
            finally:
                state.end_scope()
            self.assertEqual(cache.tree.walks - w0, 1)  # walked, no hold used

    def test_dllm_fill_not_proven(self):
        with _Env():
            cache, _, req, state, h = self._primed(list(range(12)) + [60] * 9)
            req.is_dllm = lambda: True
            self.assertFalse(self._valid_at_admission(cache, state, req, h))


class TestCountersAndTimer(CustomTestCase):
    def test_priming_and_admission_counted_apart(self):
        with _Env():
            cache = FakeCache()
            sched = FakeScheduler(cache)
            cache.tree_core.insert(list(range(16)) + [1, 2, 3, 4])
            sched.waiting_queue = [
                FakeReq("a", list(range(16)) + [9] * 8),
                FakeReq("b", list(range(8)) + [7] * 9),
            ]
            state = cache.tree_core._held_match
            early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
            c = state.counts
            self.assertEqual((c["prime_walked_p"], c["prime_walked_a"]), (2, 2))
            self.assertEqual(c["prime_walked"], 4)
            # priming walks are not pass / admission rewalks
            self.assertEqual((c["rewalked"], c["rewalked_a"]), (0, 0))
            sched.waiting_queue.append(FakeReq("c", list(range(4)) + [5] * 9))
            run_pass(cache, sched.waiting_queue, 3)
            self.assertEqual((c["reused_a"], c["rewalked_a"]), (2, 1))
            self.assertEqual((c["reused"], c["rewalked"]), (4, 2))
            early_admit.prime_waiting(sched, _never, early_admit.EarlyAdmitState())
            self.assertEqual(c["prime_held_a"], 3)


class _Event:
    def __init__(self, ready_after: int):
        self.n = ready_after
        self.synced = 0

    def query(self) -> bool:
        self.n -= 1
        return self.n < 0

    def synchronize(self) -> None:
        self.synced += 1


class TestSlotHooks(CustomTestCase):
    def setUp(self):
        self._saved = early_admit.STATE
        early_admit.STATE = early_admit.EarlyAdmitState()
        early_admit.STATE.scheduler = None
        self._env = tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(True)
        self._env.__enter__()
        # Test-local spy: one entry per priming slot, (walks, stops), where
        # stops counts should_stop() calls that returned True.
        self.slots = []
        self._real_prime_waiting = early_admit.prime_waiting

        def spy(scheduler, should_stop, state):
            stops = [0]

            def counted_stop():
                stop = should_stop()
                stops[0] += bool(stop)
                return stop

            walked = self._real_prime_waiting(scheduler, counted_stop, state)
            self.slots.append((walked, stops[0]))
            return walked

        early_admit.prime_waiting = spy

    def tearDown(self):
        early_admit.prime_waiting = self._real_prime_waiting
        self._env.__exit__(None, None, None)
        early_admit.STATE = self._saved

    def _sched(self, n=3):
        cache = FakeCache()
        sched = FakeScheduler(cache)
        cache.tree_core.insert(list(range(16)))
        sched.waiting_queue = [
            FakeReq(f"q{i}", list(range(8)) + [i] * 9) for i in range(n)
        ]
        return cache, sched

    def _launch(self, sched):
        early_admit.on_iteration(lambda s: None, sched)
        early_admit.on_run_batch(lambda s, b: "res", sched, object())

    def test_primes_only_after_launch_and_once(self):
        with _Env():
            cache, sched = self._sched()
            ev = _Event(ready_after=100)
            early_admit.on_result_wait(_Event.synchronize, ev)  # no launch yet
            self.assertEqual(self.slots, [])
            self._launch(sched)
            early_admit.on_result_wait(_Event.synchronize, ev)
            self.assertEqual(self.slots, [(6, 0)])
            early_admit.on_result_wait(_Event.synchronize, ev)  # same iteration
            self.assertEqual(self.slots, [(6, 0)])
            self.assertEqual(ev.synced, 3)

    def test_first_blocking_wait_of_a_mixed_step(self):
        """A mixed step waits on two results; the first may already be ready.
        The slot is the first wait that would block."""
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)
            first, second = _Event(ready_after=0), _Event(ready_after=100)
            early_admit.on_result_wait(_Event.synchronize, first)
            self.assertEqual(self.slots, [])
            early_admit.on_result_wait(_Event.synchronize, second)
            self.assertEqual(len(self.slots), 1)

    def test_query_error_falls_through(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)

            class _Bad(_Event):
                def query(self):
                    raise RuntimeError("q")

            ev = _Bad(0)
            early_admit.on_result_wait(_Event.synchronize, ev)
            self.assertEqual(ev.synced, 1)
            self.assertEqual(self.slots, [])

    def test_ready_result_no_priming(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)
            early_admit.on_result_wait(_Event.synchronize, _Event(ready_after=0))
            self.assertEqual(self.slots, [])

    def test_stops_when_result_ready(self):
        with _Env():
            cache, sched = self._sched(n=4)
            self._launch(sched)
            ev = _Event(ready_after=3)
            early_admit.on_result_wait(_Event.synchronize, ev)
            ((walked, stops),) = self.slots
            self.assertEqual(stops, 1)
            self.assertLess(walked, 8)
            self.assertLess(ev.n, 0)  # stopped because the result was ready

    def test_other_thread_no_priming(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)
            done = []
            t = threading.Thread(
                target=lambda: done.append(
                    early_admit.on_result_wait(_Event.synchronize, _Event(100))
                )
            )
            t.start()
            t.join()
            self.assertEqual(self.slots, [])

    def test_time_budget(self):
        st = early_admit.EarlyAdmitState()
        self.assertFalse(st.over_budget(1.0))  # no estimates yet
        for _ in range(8):
            st.note_slot(0.004)
        st.note_walk(0.001)
        with tpu_envs.SGLANG_TPU_EARLY_ADMIT_BUDGET_FRAC.override(0.75):
            self.assertFalse(st.over_budget(0.0015))  # 1.5 + 1.2 <= 3.0 ms
            self.assertTrue(st.over_budget(0.002))  # 2.0 + 1.2 > 3.0 ms
        with tpu_envs.SGLANG_TPU_EARLY_ADMIT_BUDGET_FRAC.override(0.0):
            self.assertFalse(st.over_budget(1.0))

    def test_slot_q25_ring_counts_zero_slack(self):
        st = early_admit.EarlyAdmitState()
        for _ in range(7):
            st.note_slot(0.004)
        self.assertIsNone(st.slot_q25())  # too few samples
        st.note_slot(0.004)
        self.assertAlmostEqual(st.slot_q25(), 0.004)
        for _ in range(8):
            st.note_slot(0.0)  # ready-at-launch slots pull the quantile down
        self.assertEqual(st.slot_q25(), 0.0)
        for _ in range(40):
            st.note_slot(0.002)
        self.assertEqual(len(st.slots), 32)
        self.assertAlmostEqual(st.slot_q25(), 0.002)

    def test_ready_launch_records_zero_sample(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)
            early_admit.on_result_wait(_Event.synchronize, _Event(ready_after=0))
            self.assertEqual(list(early_admit.STATE.slots), [0.0])

    def test_overrun_not_counted_as_slack(self):
        """A slot whose result became ready during priming samples the last
        pending check, not the (late) wait return."""
        with _Env():
            cache, sched = self._sched(n=4)
            self._launch(sched)
            ev = _Event(ready_after=1)
            orig = _Event.synchronize

            def slow_sync(event):
                import time as _t

                _t.sleep(0.05)
                return orig(event)

            early_admit.on_result_wait(slow_sync, ev)
            self.assertLess(early_admit.STATE.slots[-1], 0.04)

    def test_overrun_in_last_walk_is_censored(self):
        """Readiness during the final walk (no should_stop after it): the
        sample is the last pending check, not the late wait return."""
        with _Env():
            cache, sched = self._sched(n=1)
            self._launch(sched)
            ev = _Event(ready_after=100)
            held = cache.tree_core._held_match
            real_prime = held.prime

            def slow_prime(params, kind, apply_actions):
                out = real_prime(params, kind, apply_actions)
                if kind == "a":  # the last walk: result becomes ready during it
                    import time as _t

                    ev.n = 0
                    _t.sleep(0.05)
                return out

            held.prime = slow_prime
            early_admit.on_result_wait(_Event.synchronize, ev)
            self.assertLess(early_admit.STATE.slots[-1], 0.04)

    def test_one_zero_sample_per_iteration(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)
            early_admit.on_result_wait(_Event.synchronize, _Event(ready_after=0))
            early_admit.on_result_wait(_Event.synchronize, _Event(ready_after=0))
            self.assertEqual(list(early_admit.STATE.slots), [0.0])

    def test_budget_stops_priming(self):
        with _Env():
            cache, sched = self._sched(n=4)
            self._launch(sched)
            for _ in range(8):
                early_admit.STATE.note_slot(1e-9)  # tiny slots
            early_admit.STATE.walk_ewma = 1e-3
            ev = _Event(ready_after=100)
            early_admit.on_result_wait(_Event.synchronize, ev)
            self.assertEqual(self.slots, [(0, 1)])
            self.assertGreaterEqual(ev.n, 0)  # still pending: the budget stopped it
            self.assertEqual(len(early_admit.STATE.slots), 9)

    def test_countdown_gate(self):
        with _Env(), tpu_envs.SGLANG_TPU_EARLY_ADMIT_SLOTS.override(2):
            cache, sched = self._sched()
            sched._prefill_decode_interval_remaining = 5
            calls = _spy_prime(cache)
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(calls, [])
            sched._prefill_decode_interval_remaining = 1
            self.assertGreater(early_admit.prime_waiting(sched, _never, st), 0)

    def test_free_kv_gate(self):
        with _Env():
            cache, sched = self._sched()
            sched.token_to_kv_pool_allocator.free = 2 * sched.max_prefill_tokens - 1
            calls = _spy_prime(cache)
            st = early_admit.EarlyAdmitState()
            self.assertEqual(early_admit.prime_waiting(sched, _never, st), 0)
            self.assertEqual(calls, [])

    def test_error_disables_without_failing_the_step(self):
        with _Env():
            cache, sched = self._sched()
            self._launch(sched)

            def boom(*a, **k):
                raise RuntimeError("x")

            cache.tree_core._held_match.prime = boom
            ev = _Event(100)
            early_admit.on_result_wait(_Event.synchronize, ev)
            self.assertTrue(early_admit.STATE.disabled)
            self.assertEqual(ev.synced, 1)


class TestLockstep(CustomTestCase):
    """Per-rank priming, partial priming and faults differ across 8 ranks; each
    rank's admission outcome (prefix lengths, hence extend tokens: what the MLP
    sync gathers) must equal the never-primed baseline of that rank."""

    def test_eight_ranks(self):
        with _Env():
            for seed in range(10):
                rng = random.Random(1000 + seed)
                payload_primed, payload_cold = [], []
                for rank in range(8):
                    res = []
                    for primed in (True, False):
                        r2 = random.Random(seed * 100 + rank)
                        cache = FakeCache()
                        sched = FakeScheduler(cache)
                        for _ in range(3):
                            cache.tree_core.insert([r2.randrange(2) for _ in range(20)])
                        sched.waiting_queue = [
                            FakeReq(
                                f"{rank}-{i}",
                                [
                                    r2.randrange(2)
                                    for _ in range(r2.choice((9, 17, 25)))
                                ],
                            )
                            for i in range(r2.randrange(0, 4))
                        ]
                        fault = r2.random()
                        k = [rng.randrange(0, 6)]
                        if primed and rng.random() < 0.7:

                            def stop():
                                k[0] -= 1
                                return k[0] < 0

                            early_admit.prime_waiting(
                                sched, stop, early_admit.EarlyAdmitState()
                            )
                        if fault < 0.3:
                            cache.tree_core.insert([r2.randrange(2) for _ in range(24)])
                        elif fault < 0.4 and cache.tree.seqs:
                            cache.tree_core.evict(0)
                        out = run_pass(cache, sched.waiting_queue, 1)
                        extend = [
                            len(r.origin_input_ids) - x[2]
                            for r, x in zip(
                                sched.waiting_queue[:1], [y for y in out if y[0] == "a"]
                            )
                        ]
                        res.append((len(sched.waiting_queue[:1]), tuple(extend)))
                    payload_primed.append(res[0])
                    payload_cold.append(res[1])
                self.assertEqual(payload_primed, payload_cold, f"seed {seed}")


class TestDefaultOff(CustomTestCase):
    def test_nothing_registered_when_off(self):
        from sglang_tpu.hooks import early_admit as hooks

        with tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(False):
            self.assertEqual(hooks.hook_specs(), [])
        with (
            tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(True),
            tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(False),
        ):
            self.assertEqual(hooks.hook_specs(), [])
        with (
            tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(True),
            tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(True),
        ):
            self.assertEqual(len(hooks.hook_specs()), 3)

    def test_admission_scope_only_with_prematch(self):
        with tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(True):
            with tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(False):
                self.assertEqual(len(held_mod.hook_specs()), 1)
            with tpu_envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.override(True):
                specs = held_mod.hook_specs()
                self.assertEqual(len(specs), 2)
                self.assertTrue(specs[1][0].endswith("Req.init_next_round_input"))

    def test_scope_hook_passes_through_without_state(self):
        calls = []

        def orig(req, *a, **k):
            calls.append((a, k))
            return "ok"

        self.assertEqual(held_mod.scoped_admission_match(orig, object(), None), "ok")
        self.assertEqual(held_mod.scoped_admission_match(orig, object()), "ok")
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
