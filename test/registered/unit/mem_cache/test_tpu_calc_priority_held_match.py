"""CPU checks of the held calc_priority matches on the Rust TreeCore
(sglang_tpu/calc_priority_held_match.py, SGLANG_TPU_CALC_PRIORITY_HELD_MATCH).

- randomized differential: two Rust-core caches, the env off and on, through
  the same generated stream of arrivals, shortest-prefill-first priority
  passes, admissions (match + lock + insert + unlock), finishes, aborts,
  probes that split nodes, held locks, explicit evictions and re-created token
  arrays; after every pass the served order, every waiting request's match
  fields (the load snapshot's inputs) and the node ids must agree, and after
  every op the cache sizes and the freed KV indices, in order (the eviction
  order, which reads the access ticks a reused match must still refresh);
- invalidation edge cases: splits, evictions of the matched node, inserts that
  extend a held match, lock changes, other native calls, key changes,
  requests that leave the queue, the radix match memo;
- default-off inertness and the inactive cases.

The Rust extension must have touch_match_path: a source build, or a prebuilt
file named by SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION (+ _SHA256).
"""

from __future__ import annotations

import os
import random
import unittest
from array import array
from typing import Optional
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import calc_priority_held_match as held_mod
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.rust_tree_core import (
    RUST_TPU_BACKEND,
    load_prebuilt_extension,
    register_rust_tpu_tree_cores,
)

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    disabled=(
        "needs a Rust TreeCore extension with touch_match_path; TPU CI images "
        "carry no Rust toolchain and their prebuilt extension predates it, so "
        "every case skips"
    ),
)

_ACCEL = torch.device("meta")


def _extension_unavailable() -> Optional[str]:
    try:
        reason = load_prebuilt_extension()
        if reason is not None:
            return reason
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings
    except Exception as exc:  # noqa: BLE001
        return f"Rust TreeCore extension unavailable: {exc!r}"
    if not hasattr(bindings.RustUnifiedTreeCoreBinding, "touch_match_path"):
        return "the Rust TreeCore extension has no touch_match_path"
    return None


_SKIP = _extension_unavailable()


class _Accelerator:
    def __init__(self, allocator):
        self._allocator = allocator
        self.device = _ACCEL

    def __getattr__(self, name):
        if name == "_allocator":
            raise AttributeError(name)
        return getattr(self._allocator, name)


def build_cache(held: bool, page: int, kv_size: int, backend=RUST_TPU_BACKEND):
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=page))
    rtp = ReqToTokenPool(
        size=4, max_context_len=8192, device="cpu", enable_memory_saver=False
    )
    pool = MHATokenToKVPool(
        size=kv_size,
        page_size=page,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=1,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=kv_size, dtype=torch.bfloat16, device="cpu", kvcache=pool, need_sort=False
    )
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    kv_storage_of(rtp, allocator).bind_window_retention(None, {})
    params = CacheInitParams(
        req_to_token_pool=rtp,
        token_to_kv_pool_allocator=_Accelerator(allocator),
        page_size=page,
        disable=False,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    register_rust_tpu_tree_cores()
    params.tree_core_backend = backend
    with tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(held):
        cache = UnifiedRadixCache(params=params)
    return cache, allocator


def _scoped():
    """The AROUND hook as the plugin installs it (CPU hosts skip the plugin)."""
    from sglang.srt.managers.schedule_policy import SchedulePolicy

    original = SchedulePolicy.calc_priority

    def hooked(self, *a, **k):
        return held_mod.scoped_calc_priority(original, self, *a, **k)

    return mock.patch.object(SchedulePolicy, "calc_priority", hooked)


class _Arm:
    """One cache + SPF policy; every op returns a comparable observation."""

    def __init__(self, held: bool, page: int, kv_size: int):
        from sglang.srt.managers.schedule_policy import SchedulePolicy

        self.cache, self.allocator = build_cache(held, page, kv_size)
        self.page = page
        self.freed: list[torch.Tensor] = []
        free = self.allocator.free

        def recording_free(free_index):
            self.freed.append(free_index.detach().to("cpu", torch.int64).clone())
            return free(free_index)

        self.allocator.free = recording_free
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=self.cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.5,
        )
        self.queue = []
        self.locks = []
        # Every MatchResult the cache returns (all fields) while in a pass.
        self.results = []
        cache, results = self.cache, self.results
        match = cache.match_prefix

        def recording_match(params):
            r = match(params)
            if params.req is not None:
                results.append(
                    (
                        params.req.rid,
                        tuple(r._replace(cache_actions=len(r.cache_actions))),
                    )
                )
            return r

        cache.match_prefix = recording_match

    @property
    def state(self):
        return getattr(self.cache.tree_core, "_held_match", None)

    def make_req(self, rid, tokens, t):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        r = Req(rid, "", array("q", tokens), SamplingParams())
        r.full_untruncated_fill_ids = r.origin_input_ids
        r.time_stats.wait_queue_entry_time = t
        return r

    def observe(self):
        c = self.cache
        freed = (
            torch.cat(self.freed) if self.freed else torch.empty(0, dtype=torch.int64)
        )
        self.freed = []
        return (
            c.evictable_size(),
            c.protected_size(),
            self.allocator.available_size(),
            freed.tolist(),
        )

    def alloc(self, n):
        if n <= 0:
            return torch.empty(0, dtype=torch.int64)
        short = n - self.allocator.available_size()
        if short > 0:
            self.cache.evict(EvictParams(num_tokens=short))
        if self.allocator.available_size() < n:
            return None
        return self.allocator.alloc(n)

    def insert_tokens(self, tokens):
        n = len(tokens) - len(tokens) % self.page
        if n == 0:
            return None
        key = RadixKey(array("q", tokens[:n]))
        r = self.cache.match_prefix(MatchPrefixParams(key=key))
        prefix = self.cache.path_device_indices(r.last_device_node)[
            : r.device_prefix_len
        ]
        lock = self.cache.lock(r.last_device_node)
        new = self.alloc(n - len(prefix))
        out = None
        if new is not None:
            value = torch.cat([prefix.to(torch.int64), new.to(torch.int64)])[:n]
            out = self.cache.insert(
                InsertParams(
                    key=key, value=value.to(torch.int32), prev_prefix_len=len(prefix)
                )
            ).prefix_len
        self.cache.unlock(lock)
        return out

    def calc(self, processed):
        order = self.policy.calc_priority(
            list(self.queue), processed_tokens=processed, allow_match_memo=True
        )
        snap = [
            (
                r.rid,
                r.prefix_len,
                r.last_node,
                r.last_host_node,
                r.best_match_node,
                r.host_hit_length,
                r.num_matched_prefix_tokens,
                r.swa_branching_seqlen,
            )
            for r in self.queue
        ]
        results, self.results[:] = list(self.results), []
        return [r.rid for r in order], snap + results


def run_differential(test, seed, rounds=80, page=4, kv_size=3000, sessions=14):
    rng = random.Random(seed)
    off, on = _Arm(False, page, kv_size), _Arm(True, page, kv_size)
    test.assertIsNone(off.state)
    test.assertIsNotNone(on.state)
    vocab = 9
    systems = [
        [rng.randrange(1, vocab) for _ in range(rng.randrange(2, 6) * page)]
        for _ in range(3)
    ]
    ctx = {s: list(rng.choice(systems)) for s in range(sessions)}
    running: list[int] = []
    t = 0.0
    processed = 0
    reorders = 0

    def both(fn):
        a, b = fn(off), fn(on)
        test.assertEqual(a, b, f"seed {seed}")
        return a

    for rnd in range(rounds):
        # Arrivals: next turns of idle sessions; sometimes a fork of another.
        waiting = {r.rid.split(":")[0] for r in off.queue}
        for _ in range(rng.randrange(0, 4)):
            s = rng.randrange(sessions)
            if f"s{s}" in waiting or s in running:
                continue
            if rng.random() < 0.15:
                src = ctx[rng.randrange(sessions)]
                ctx[s] = src[: rng.randrange(0, len(src) + 1)]
            ctx[s] += [
                rng.randrange(1, vocab) for _ in range(rng.randrange(1, 4 * page))
            ]
            if len(ctx[s]) > 600:
                ctx[s] = list(rng.choice(systems))
            t += 1.0
            rid = f"s{s}:{rnd}"
            waiting.add(f"s{s}")
            off.queue.append(off.make_req(rid, ctx[s], t))
            on.queue.append(on.make_req(rid, ctx[s], t))
        # The priority pass (sometimes twice in a row: nothing changed).
        for _ in range(rng.choice([1, 1, 2])):
            ids, snap_off = off.calc(processed)
            ids_on, snap_on = on.calc(processed)
            test.assertEqual(ids, ids_on, f"seed {seed} round {rnd}: order")
            test.assertEqual(snap_off, snap_on, f"seed {seed} round {rnd}: matches")
            reorders += ids != [r.rid for r in off.queue]
        # Between passes, a random mix of tree changes.
        for _ in range(rng.randrange(1, 5)):
            roll = rng.random()
            if roll < 0.25 and off.queue:
                # Admit the SPF head: its session's context is prefilled.
                rid = (
                    ids[0] if ids[0] in {r.rid for r in off.queue} else off.queue[0].rid
                )
                for arm in (off, on):
                    req = next(r for r in arm.queue if r.rid == rid)
                    arm.queue.remove(req)
                    req.init_next_round_input(arm.cache)
                both(
                    lambda a, rid=rid: a.insert_tokens(
                        list(ctx[int(rid[1:].split(":")[0])])
                    )
                )
                running.append(int(rid[1:].split(":")[0]))
                processed += 64
            elif roll < 0.45 and running:
                s = running.pop(rng.randrange(len(running)))
                ctx[s] += [
                    rng.randrange(1, vocab) for _ in range(rng.randrange(0, 3 * page))
                ]
                both(lambda a, s=s: a.insert_tokens(list(ctx[s])))
            elif roll < 0.55:
                # Probe: an unaligned match that may split a node.
                base = ctx[rng.randrange(sessions)]
                key = base[: rng.randrange(0, len(base) + 1)] + [
                    rng.randrange(1, vocab) for _ in range(rng.randrange(0, 2 * page))
                ]
                both(
                    lambda a, key=key: (
                        a.cache.match_prefix(
                            MatchPrefixParams(key=RadixKey(array("q", key)))
                        ).device_prefix_len
                    )
                )
            elif roll < 0.62:
                # Lock a random session's path for a while (or release one).
                if off.locks and rng.random() < 0.5:
                    i = rng.randrange(len(off.locks))
                    for arm in (off, on):
                        arm.cache.unlock(arm.locks.pop(i))
                else:
                    base = ctx[rng.randrange(sessions)]

                    def lock(a, base=base):
                        r = a.cache.match_prefix(
                            MatchPrefixParams(key=RadixKey(array("q", base)))
                        )
                        a.locks.append(a.cache.lock(r.last_device_node))
                        return r.device_prefix_len

                    both(lock)
            elif roll < 0.72:
                n = rng.randrange(1, 60) * page
                both(
                    lambda a, n=n: (
                        a.cache.evict(EvictParams(num_tokens=n)).num_tokens_evicted
                    )
                )
            elif roll < 0.78 and off.queue:
                # Abort a waiting request.
                i = rng.randrange(len(off.queue))
                off.queue.pop(i)
                on.queue.pop(i)
            elif roll < 0.84 and off.queue:
                # Same tokens, a new array object (e.g. a rebuilt request).
                i = rng.randrange(len(off.queue))
                for arm in (off, on):
                    r = arm.queue[i]
                    r.origin_input_ids = array("q", r.origin_input_ids)
                    r.full_untruncated_fill_ids = r.origin_input_ids
            else:
                # Insert a fresh unrelated or shared-prefix branch.
                base = ctx[rng.randrange(sessions)]
                key = base[: rng.randrange(0, len(base) + 1)] + [
                    rng.randrange(1, vocab) for _ in range(rng.randrange(1, 4 * page))
                ]
                both(lambda a, key=key: a.insert_tokens(key))
            test.assertEqual(
                off.observe(), on.observe(), f"seed {seed} round {rnd}: sizes/frees"
            )
    for arm in (off, on):
        for lock in arm.locks:
            arm.cache.unlock(lock)
    test.assertEqual(off.observe(), on.observe())
    return on.state.counts, reorders


@unittest.skipIf(_SKIP, _SKIP or "")
class TestHeldMatchDifferential(CustomTestCase):
    def test_random_streams_match_env_off(self):
        totals = {}
        with (
            _scoped(),
            envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(True),
            envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True),
            envs.SGLANG_OPT_TREE_MATCH_REUSE.override(True),
            tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH_VERIFY.override(True),
        ):
            for seed in range(int(os.environ.get("HELD_MATCH_SEEDS", "12"))):
                counts, reorders = run_differential(self, seed)
                for k, v in counts.items():
                    totals[k] = totals.get(k, 0) + v
                self.assertGreater(reorders, 0, f"seed {seed}: SPF never reordered")
        # The streams must exercise both reuse and every invalidation path.
        self.assertGreater(totals.get("reused", 0), 500, totals)
        self.assertGreater(totals.get("rewalked", 0), 100, totals)
        self.assertGreater(totals.get("dropped_insert", 0), 10, totals)
        self.assertEqual(totals.get("verified"), totals.get("reused"), totals)

    def test_page16_tight_pool(self):
        with _scoped(), envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(True):
            for seed in range(3):
                run_differential(self, 100 + seed, page=16, kv_size=4000, rounds=60)

    def test_no_copy_off_never_reuses(self):
        # Without SGLANG_OPT_PREFIX_MATCH_NO_COPY each pass builds a new token
        # array: no reuse, same results.
        with _scoped(), envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(False):
            counts, _ = run_differential(self, 7, rounds=30)
        self.assertEqual(counts.get("reused", 0), 0, counts)


@unittest.skipIf(_SKIP, _SKIP or "")
class TestHeldMatchInvalidation(CustomTestCase):
    """Directed cases on one held cache next to a plain one."""

    page = 4

    def setUp(self):
        self._ctx = _scoped()
        self._ctx.__enter__()
        self._nc = envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(True)
        self._nc.__enter__()
        self.off = _Arm(False, self.page, 2000)
        self.on = _Arm(True, self.page, 2000)
        self.base = list(range(1, 1 + 6 * self.page))  # six pages

    def tearDown(self):
        self._nc.__exit__(None, None, None)
        self._ctx.__exit__(None, None, None)

    def both(self, fn):
        a, b = fn(self.off), fn(self.on)
        self.assertEqual(a, b)
        self.assertEqual(self.off.observe(), self.on.observe())
        return a

    def enqueue(self, rid, tokens):
        for arm in (self.off, self.on):
            arm.queue.append(arm.make_req(rid, tokens, float(len(arm.queue))))

    def calc(self):
        a, b = self.off.calc(0), self.on.calc(0)
        self.assertEqual(a, b)
        return a

    def counts(self):
        return dict(self.on.state.counts)

    def test_repeat_pass_reuses(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        self.calc()
        self.calc()
        self.assertEqual(self.counts(), {"rewalked": 1, "reused": 2})

    def test_split_above_and_inside_the_matched_node_keeps_the_hold(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        _, snap = self.calc()
        # A branch diverging inside the (single) matched node splits it.
        self.both(lambda a: a.insert_tokens(self.base[: 2 * self.page] + [77] * 8))
        self.both(
            lambda a: (
                a.cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(array("q", self.base[: 4 * self.page] + [55] * 4))
                    )
                ).device_prefix_len
            )
        )
        _, snap2 = self.calc()
        self.assertEqual(snap, snap2)
        self.assertEqual(self.counts().get("reused"), 1, self.counts())

    def test_insert_extending_the_match_rewalks(self):
        self.both(lambda a: a.insert_tokens(self.base[: 3 * self.page]))
        req = self.base + [99] * 6
        self.enqueue("r", req)
        _, snap = self.calc()
        self.assertEqual(snap[0][1], 3 * self.page)
        self.both(lambda a: a.insert_tokens(self.base[: 5 * self.page]))
        _, snap2 = self.calc()
        self.assertEqual(snap2[0][1], 5 * self.page)
        self.assertEqual(self.counts().get("dropped_insert"), 1, self.counts())
        self.assertNotIn("reused", self.counts())

    def test_insert_of_a_sibling_page_keeps_the_hold(self):
        self.both(lambda a: a.insert_tokens(self.base[: 3 * self.page]))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        # Same first three pages, a different fourth page: not r's next page.
        self.both(
            lambda a: a.insert_tokens(self.base[: 3 * self.page] + [42] * self.page)
        )
        self.calc()
        self.assertEqual(self.counts().get("reused"), 1, self.counts())

    def test_eviction_of_the_matched_node_rewalks(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        _, snap = self.calc()
        self.assertEqual(snap[0][1], 6 * self.page)
        self.both(
            lambda a: a.cache.evict(EvictParams(num_tokens=10**6)).num_tokens_evicted
        )
        _, snap2 = self.calc()
        self.assertEqual(snap2[0][1], 0)
        self.assertNotIn("reused", self.counts())

    def test_eviction_elsewhere_keeps_the_hold(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.both(lambda a: a.insert_tokens([500 + i for i in range(3 * self.page)]))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()

        # Lock r's path, then evict everything else.
        def lock(a):
            r = a.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", self.base)))
            )
            a.locks.append(a.cache.lock(r.last_device_node))

        self.both(lock)
        evicted = self.both(
            lambda a: a.cache.evict(EvictParams(num_tokens=10**6)).num_tokens_evicted
        )
        self.assertEqual(evicted, 3 * self.page)
        self.calc()
        self.assertEqual(self.counts().get("reused"), 1, self.counts())
        for arm in (self.off, self.on):
            arm.cache.unlock(arm.locks.pop())
        self.calc()
        self.assertEqual(self.counts().get("reused"), 2, self.counts())

    def test_other_native_calls_drop_every_hold(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        self.both(lambda a: a.cache.reset())
        self.both(lambda a: a.insert_tokens(self.base))
        _, snap = self.calc()
        self.assertEqual(snap[0][1], 6 * self.page)
        self.assertNotIn("reused", self.counts())
        self.assertIn("reset", self.on.state.drop_reasons)

    def test_key_change_rewalks(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        for arm in (self.off, self.on):
            r = arm.queue[0]
            r.origin_input_ids = array("q", r.origin_input_ids)  # same content
            r.full_untruncated_fill_ids = r.origin_input_ids
        self.calc()
        self.assertNotIn("reused", self.counts())
        self.calc()
        self.assertEqual(self.counts().get("reused"), 1)

    def test_request_leaving_the_queue_drops_its_hold(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.enqueue("q", self.base + [98] * 6)
        self.calc()
        self.assertEqual(len(self.on.state.holds), 2)
        for arm in (self.off, self.on):
            arm.queue.pop(0)
        self.calc()
        self.assertEqual(len(self.on.state.holds), 1)
        for arm in (self.off, self.on):
            arm.queue.clear()
        self.calc()
        self.assertEqual(self.on.state.holds, {})

    def test_matches_outside_the_pass_are_not_held(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        for arm in (self.off, self.on):
            arm.queue[0].init_next_round_input(arm.cache)
        self.assertEqual(self.on.state.holds, {})
        self.assertEqual(self.off.queue[0].prefix_len, self.on.queue[0].prefix_len)

    def test_namespace_change_rewalks(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        for arm in (self.off, self.on):
            arm.queue[0].extra_key = "lora-x"
        _, snap = self.calc()
        self.assertEqual(snap[0][1], 0)
        self.assertNotIn("reused", self.counts())

    def test_multimodal_requests_are_not_held(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.on.queue[0].multimodal_inputs = object()
        self.on.calc(0)
        self.on.calc(0)
        self.assertEqual(self.on.state.holds, {})

    def test_no_holds_while_an_insert_is_suspended(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.on.state._insert_ongoing = True
        self.on.calc(0)
        self.assertEqual(self.on.state.holds, {})
        self.on.state._insert_ongoing = False

    def test_other_native_call_drops_all(self):
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.calc()
        self.on.cache.tree_core._binding.backfill_missing_hash_values()
        self.on.calc(0)
        self.assertNotIn("reused", self.counts())
        self.assertIn("backfill_missing_hash_values", self.on.state.drop_reasons)

    def test_verify_mode_catches_an_in_place_token_edit(self):
        # Outside the contract (token arrays are never edited in place); the
        # debug check must catch it.
        self.both(lambda a: a.insert_tokens(self.base))
        self.enqueue("r", self.base + [99] * 6)
        self.on.state.verify = True
        self.on.calc(0)
        self.on.queue[0].origin_input_ids[self.page] = 999
        with self.assertRaisesRegex(AssertionError, "stale"):
            self.on.calc(0)

    def test_short_keys_pass_through(self):
        self.enqueue("r", [1, 2])  # shorter than a page: no walk, no touch
        self.calc()
        self.calc()
        self.assertEqual(self.on.state.holds, {})

    def test_held_reuse_refreshes_recency(self):
        # Two cached branches; r keeps matching branch A in every pass, so A
        # must stay the most recent: eviction takes branch B first in both arms.
        a_tokens = self.base
        b_tokens = [700 + i for i in range(6 * self.page)]
        self.both(lambda a: a.insert_tokens(a_tokens))
        self.both(lambda a: a.insert_tokens(b_tokens))
        self.enqueue("r", a_tokens + [99] * 6)
        self.calc()
        self.both(
            lambda a: (
                a.cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", b_tokens)))
                ).device_prefix_len
            )
        )
        self.calc()  # reused: must touch A after B's probe
        self.assertEqual(self.counts().get("reused"), 1)
        evicted = self.both(
            lambda a: (
                a.cache.evict(EvictParams(num_tokens=self.page)).num_tokens_evicted
            )
        )
        self.assertGreater(evicted, 0)
        _, snap = self.calc()
        self.assertEqual(snap[0][1], 6 * self.page)  # A survived


@unittest.skipIf(_SKIP, _SKIP or "")
class TestHeldMatchInertness(CustomTestCase):
    def test_env_off_builds_the_plain_core(self):
        cache, _ = build_cache(False, 4, 256)
        core = cache.tree_core
        self.assertFalse(isinstance(core, held_mod.HeldMatchMixin))
        self.assertIsNone(getattr(core, "_held_match", None))
        self.assertFalse(isinstance(core._binding, held_mod._ObservedBinding))
        with tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(False):
            self.assertEqual(held_mod.hook_specs(), [])

    def test_env_on_registers_the_hook(self):
        with tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.override(True):
            specs = held_mod.hook_specs()
        self.assertEqual(len(specs), 1)
        self.assertTrue(specs[0][0].endswith("SchedulePolicy.calc_priority"))

    def test_extension_without_touch_stays_inactive(self):
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        class _NoTouch:
            pass

        fake = mock.MagicMock()
        fake.RustUnifiedTreeCoreBinding = _NoTouch
        core = mock.MagicMock(spec=RustUnifiedTreeCore)
        core._bindings = fake
        self.assertIn("touch_match_path", held_mod.held_match_ineligible(core, None))

    def test_python_core_is_untouched(self):
        cache, _ = build_cache(True, 4, 256, backend="python")
        self.assertEqual(type(cache.tree_core).__name__, "UnifiedTreeCore")
        self.assertIsNone(getattr(cache.tree_core, "_held_match", None))

    def test_scoped_pass_without_state_is_a_pass_through(self):
        calls = []

        def original(policy, *a, **k):
            calls.append((a, k))
            return "x"

        policy = mock.MagicMock()
        policy.tree_cache.tree_core = object()
        gen = (i for i in range(3))
        self.assertEqual(held_mod.scoped_calc_priority(original, policy, gen, 5), "x")
        self.assertIs(calls[0][0][0], gen)  # not even materialized


if __name__ == "__main__":
    unittest.main()
