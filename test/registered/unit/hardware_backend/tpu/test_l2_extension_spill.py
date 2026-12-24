"""Unit tests for the prefill's spill side of the L2 extension: the remote
index (l2_extension/remote_index.py), the agreed decode view
(decode_registry.py), the spill policy (spill_policy.py), the spill engine
and the host-leaf eviction hook (spill_engine.py, hooks.py).

Real unified radix trees on fake host pools whose native transfers copy
bytes; one prefill rank and one decode rank with a real slab agent.
"""

import unittest
from unittest.mock import patch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.l2_extension import spill_engine
from sglang_tpu.disaggregation.l2_extension.context import NodeHashes
from sglang_tpu.disaggregation.l2_extension.host_tier import host_tier_of
from sglang_tpu.disaggregation.l2_extension.remote_index import (
    RemoteIndex,
    Segment,
    chain_hashes,
    chain_root,
)
from sglang_tpu.disaggregation.l2_extension.spill_policy import (
    SessionTag,
    SpillFilter,
    SpillPolicy,
)
from sglang_tpu.disaggregation.raiden.serde import L2ExtRelease
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    HYBRID_PAGE,
    full_cache,
    hybrid_cache,
    insert_tokens,
    root_node,
)
from sglang_tpu.testing.l2_extension import (
    ByteTransfers,
    FakeClock,
    FakeNetwork,
    bare_manager,
    eviction_hook,
    fake_slab,
    host_only_path,
    prefill_extension,
)

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _segment(decode, first_page, hashes, *, slots=None, swa_slots=()):
    return Segment(
        decode=decode,
        first_page=first_page,
        hashes=list(hashes),
        slots=list(slots if slots is not None else range(len(hashes))),
        swa_slots=list(swa_slots),
        metadata=[],
        swa_metadata=[],
    )


class TestRemoteIndex(CustomTestCase):
    def setUp(self):
        self.hashes, _ = chain_hashes(
            list(range(40)), page_size=4, start=chain_root(None, None)
        )

    def test_lookup_resumes_at_the_deepest_segment_end_with_its_window(self):
        """On a hybrid model only a segment end that carries its window is a
        resume point."""
        index = RemoteIndex(window_pages=2)
        index.add_decode(1, num_pages=16, swa_num_pages=8)
        index.commit(_segment(1, 2, self.hashes[2:5], swa_slots=(0, 1)))
        index.commit(_segment(1, 5, self.hashes[5:8], slots=(3, 4, 5)))
        plan = index.lookup(self.hashes, first_page=2, min_end_page=3)
        self.assertEqual((plan.first_page, plan.end_page), (2, 5))
        self.assertEqual(plan.swa_slots, [0, 1])

    def test_full_only_model_resumes_at_any_page(self):
        index = RemoteIndex(window_pages=0)
        index.add_decode(1, num_pages=16, swa_num_pages=0)
        index.commit(_segment(1, 0, self.hashes[0:6]))
        plan = index.lookup(self.hashes, first_page=2, min_end_page=4)
        self.assertEqual((plan.end_page, plan.slots), (6, [2, 3, 4, 5]))

    def test_lookup_needs_every_page_on_one_decode(self):
        index = RemoteIndex(window_pages=0)
        index.add_decode(1, num_pages=16, swa_num_pages=0)
        index.add_decode(2, num_pages=16, swa_num_pages=0)
        index.commit(_segment(1, 0, self.hashes[0:3]))
        index.commit(_segment(2, 3, self.hashes[3:6]))
        self.assertEqual(
            index.lookup(self.hashes, first_page=0, min_end_page=1).end_page, 3
        )
        self.assertIsNone(index.lookup(self.hashes, first_page=0, min_end_page=4))

    def test_full_share_evicts_least_recently_used_unpinned_segments(self):
        index = RemoteIndex(window_pages=0)
        index.add_decode(1, num_pages=4, swa_num_pages=0)
        old, pinned = (
            _segment(1, 0, self.hashes[0:2], slots=(0, 1)),
            _segment(1, 4, self.hashes[4:6], slots=(2, 3)),
        )
        index.alloc(1, 4, 0)
        index.commit(old)
        index.commit(pinned)
        pinned.pins = 1
        index.touch([old])
        self.assertEqual(index.alloc(1, 2, 0), ([0, 1], []))
        self.assertFalse(index.contains(self.hashes[0:2]))
        self.assertTrue(index.contains(self.hashes[4:6]))
        self.assertIsNone(index.alloc(1, 2, 0))

    def test_newer_pages_free_an_older_segment_once_all_are_overwritten(self):
        index = RemoteIndex(window_pages=0)
        index.add_decode(1, num_pages=5, swa_num_pages=0)
        index.alloc(1, 5, 0)
        index.commit(_segment(1, 0, self.hashes[0:3]))
        index.commit(_segment(1, 0, self.hashes[0:2], slots=(3, 4)))
        self.assertEqual(index.free_pages(1), (0, 0))
        index.commit(_segment(1, 2, self.hashes[2:3], slots=(4,)))
        self.assertEqual(index.free_pages(1)[0], 3)

    def test_share_of_a_readded_decode_is_never_mistaken_for_the_old_one(self):
        """Slots of a dropped share must not be freed into its successor,
        even when the successor reuses the same memory."""
        index = RemoteIndex(window_pages=0)
        index.add_decode(1, num_pages=4, swa_num_pages=0)
        old = index.share_id(1)
        index.drop_decode(1)
        index.add_decode(1, num_pages=4, swa_num_pages=0)
        self.assertNotEqual(index.share_id(1), old)


class TestNodeHashes(CustomTestCase):
    def test_split_keeps_every_page_hash(self):
        """A node split by a diverging insert must hash its pages as before,
        so its index entries stay findable."""
        cache, allocator = full_cache(host_capacity=64)
        tokens = list(range(100, 108))
        insert_tokens(cache, allocator, tokens)
        tier = host_tier_of(cache.tree_core)
        hashes = NodeHashes(tier=tier, page_size=1)
        node_id = root_node(cache, 100).id
        before = hashes.of(tier.node(node_id))[1]
        insert_tokens(cache, allocator, tokens[:4] + [999, 998])
        expected, _ = chain_hashes(tokens, page_size=1, start=chain_root(None, None))
        self.assertEqual(before, expected)
        self.assertEqual(hashes.of(tier.node(node_id)), (4, expected[4:]))
        # The prefix the split made hashes from the root, through no memo.
        prefix = tier.path(node_id)[0]
        self.assertEqual(hashes.of(prefix), (0, expected[:4]))


class TestSpillPolicy(CustomTestCase):
    def test_static_policy_spills_a_conversation_that_returned(self):
        policy = SpillFilter(policy=SpillPolicy.STATIC, page_size=1)
        policy.tag(1, policy.note_request(_Req("c1")))
        self.assertFalse(policy.eligible(1, path_tokens=8, now=0))
        policy.tag(1, policy.note_request(_Req("c1")))
        self.assertTrue(policy.eligible(1, path_tokens=8, now=0))

    def test_evicted_leaf_hands_its_tag_to_its_parent(self):
        policy = SpillFilter(policy=SpillPolicy.STATIC, page_size=1)
        policy.tag(1, SessionTag(has_conversation=True, returns=1))
        policy.inherit(1, 2)
        self.assertTrue(policy.eligible(2, path_tokens=8, now=0))
        self.assertFalse(policy.eligible(1, path_tokens=8, now=0))

    def test_adaptive_policy_learns_a_class_from_its_ghost(self):
        policy = SpillFilter(policy=SpillPolicy.ADAPTIVE, page_size=1)
        lost, later = 1, 2
        policy.on_evicted_unspilled(lost, end_hash=77, path_tokens=8, now=10)
        self.assertFalse(policy.eligible(later, path_tokens=8, now=20))
        self.assertEqual(policy.reach_ghosts([5, 77, 6], first_page=0, now=20), 2)
        self.assertTrue(policy.eligible(later, path_tokens=8, now=20))
        # Another length class is not marked.
        self.assertFalse(policy.eligible(later, path_tokens=4096, now=20))

    def test_ghost_older_than_its_ttl_teaches_nothing(self):
        policy = SpillFilter(policy=SpillPolicy.ADAPTIVE, page_size=1)
        policy.on_evicted_unspilled(1, end_hash=77, path_tokens=8, now=0)
        self.assertEqual(policy.reach_ghosts([77], first_page=0, now=4000), 0)
        self.assertFalse(policy.eligible(2, path_tokens=8, now=4000))


class _Req:
    def __init__(self, session):
        self.session_id = session
        self.routing_key = None


class SpillFixture:
    page_size = 1
    # Read the tree through the native core contract (NativeHostTier).
    native_tier = False

    def setUp(self):
        # Scan for candidates in every step, not every few.
        for name, value in (("_SCAN_INTERVAL_STEPS", 1), ("_SCAN_INTERVAL_MS", 0)):
            scans = patch.object(spill_engine, name, value)
            scans.start()
            self.addCleanup(scans.stop)
        self.network = FakeNetwork()
        self.transfers = ByteTransfers()
        self.clock = FakeClock()
        self.cache, self.allocator = self.build_cache()
        self.mgr, self.ext = prefill_extension(
            cache=self.cache,
            network=self.network,
            transfers=self.transfers,
            page_size=self.page_size,
            policy=self.policy,
            native_tier=self.native_tier,
        )
        self.channel = self.mgr.l2_extension_channel
        # 5% of a fixture's host pool is less than one node.
        self.ext.spill._max_inflight_pages = 64
        self.decode = bare_manager(network=self.network, ip="10.0.0.2", port=5000)
        self.slab = fake_slab(
            network=self.network,
            transfers=self.transfers,
            clock=self.clock,
            channel=self.decode.l2_extension_channel,
            full_pages=64,
            swa_pages=self.slab_swa_pages,
            shares=1,
        )
        self.decode_endpoint = self.decode.l2_extension_channel.reply_endpoint()

    policy = "all"
    slab_swa_pages = 0

    def build_cache(self):
        cache, allocator = full_cache(host_capacity=32)
        self.a, self.b = list(range(100, 108)), list(range(200, 208))
        for tokens in (self.a, self.b):
            insert_tokens(cache, allocator, tokens)
        cache.evict(EvictParams(num_tokens=16))
        return cache, allocator

    def grant(self):
        self.ext.ctx.registry.learn(self.decode_endpoint)
        self.slab.step()

    def step(self, serving=True):
        """A serving step starts spills; an idle one here only settles."""
        self.ext.spill.advance(serving=serving, may_start=serving)

    def settle_slab(self):
        """The slab reads what it was asked to and answers."""
        self.slab.step()
        for pool in self.slab._pools:
            if pool is not None:
                pool.transfer.complete_reads()
        self.slab.step()


class TestSpillEngine(SpillFixture, CustomTestCase):
    def test_coldest_leaf_is_spilled_and_indexed_once_settled(self):
        self.grant()
        self.ext.spill._spill_ahead = 8
        self.step()
        spill = next(iter(self.ext.spill._spills.values()))
        self.assertEqual(spill.candidate.node.node_id, root_node(self.cache, 100).id)
        self.settle_slab()
        self.step()
        self.assertEqual(self.ext.spill._spills, {})
        node_hashes = self.ext.ctx.hashes.of(spill.candidate.node)[1]
        self.assertTrue(self.ext.ctx.index.contains(node_hashes))
        self.assertEqual(self.ext.spill.stats["spilled_tokens"], 8)

    def test_cpu_times_count_the_steps_collectives_scan_and_hashing(self):
        """The [l2-ext] cpu line must attribute the scheduler time the
        extension takes, so a serving A/B can tell its cost apart."""
        self.grant()
        self.step()
        line = self.ext.ctx.times.line()
        self.assertGreaterEqual(line["reduces"], 2)
        self.assertEqual(line["scans"], 1)
        self.assertGreaterEqual(line["hashes"], 1)
        # The slowest-step window restarts with each line.
        self.assertEqual(self.ext.ctx.times.line()["step_max_ms"], 0)

    def test_serving_engine_scans_at_most_once_per_interval(self):
        """A scan orders every host leaf; a busy prefill must not pay for one
        on every step."""
        self.grant()
        with patch.object(spill_engine, "_SCAN_INTERVAL_MS", 60_000):
            self.step()
            self.assertEqual(len(self.ext.spill._spills), 2)
            self.settle_slab()
            with patch.object(self.ext.spill, "_propose", side_effect=AssertionError):
                self.step()
        self.assertEqual(self.ext.spill.stats["spills"], 2)

    def test_idle_engine_keeps_filling_the_frontier(self):
        """The gaps between requests are when spills catch up with
        evictions; spilling only while serving left most evictions
        unspilled."""
        self.grant()
        self.ext.spill.advance(serving=False)
        self.assertEqual(len(self.ext.spill._spills), 2)

    def test_idle_engine_with_nothing_to_spill_backs_off(self):
        """An idle prefill steps hundreds of times a second: once nothing is
        left to spill or settle it must stop holding rank collectives."""
        self.grant()
        self.ext.spill.advance(serving=False)
        self.settle_slab()
        for _ in range(4):
            self.ext.spill.advance(serving=False)
        self.assertEqual(self.ext.spill._spills, {})
        before = self.ext.ctx.times.line()["reduces"]
        for _ in range(256):
            self.ext.spill.advance(serving=False)
        idle = self.ext.ctx.times.line()["reduces"] - before
        self.assertLess(idle, 32)
        # Serving brings the per-step settle back.
        self.ext.spill.advance(serving=True)
        self.assertGreater(self.ext.ctx.times.line()["reduces"], before + idle)

    def test_settle_only_step_starts_nothing(self):
        """A paused engine or a memory release only settles what is in flight."""
        self.grant()
        self.ext.spill.advance(serving=False, may_start=False)
        self.assertEqual(self.ext.spill._spills, {})

    def test_spilled_leaf_is_evicted_first_and_counts_as_covered(self):
        """Eviction prefers what decode DRAM holds, whatever its LRU age."""
        self.ext.ctx.policy.policy = SpillPolicy.STATIC
        self.grant()
        warm = root_node(self.cache, 200)
        self.ext.ctx.policy.tag(warm.id, SessionTag(has_conversation=True, returns=1))
        self.step()
        self.settle_slab()
        self.step()
        with eviction_hook():
            self.cache.evict_host(8)
        self.step(serving=False)
        self.assertIsNotNone(root_node(self.cache, 100))
        self.assertEqual(self.ext.spill.stats["spilled_evicted_tokens"], 8)
        self.assertEqual(self.ext.spill.stats["evicted_unspilled_tokens"], 0)

    def test_leaf_hit_during_its_spill_keeps_its_place_in_the_lru(self):
        """A fresh local hit must not be thrown out first because a spill of
        the node settled after it."""
        self.grant()
        self.ext.spill._spill_ahead = 8
        self.step()
        node = root_node(self.cache, 100)
        node.last_access_time = 1e9
        self.settle_slab()
        self.step()
        self.assertEqual(self.ext.spill.stats["spills"], 1)
        self.assertEqual(node.last_access_time, 1e9)

    def test_eviction_without_a_decode_is_counted_lost(self):
        with eviction_hook():
            self.cache.evict_host(8)
        self.step(serving=False)
        self.assertEqual(self.ext.spill.stats["evicted_unspilled_no_grant"], 8)

    def test_filtered_leaf_evicted_leaves_a_ghost(self):
        """The adaptive policy learns from runs it chose not to spill."""
        self.ext.ctx.policy.policy = SpillPolicy.STATIC
        self.grant()
        self.step()
        with eviction_hook():
            self.cache.evict_host(8)
        self.step(serving=False)
        self.assertEqual(self.ext.spill.stats["evicted_unspilled_filtered"], 8)
        self.assertEqual(self.ext.ctx.policy.stats["ghosts"], 1)

    def test_leaf_in_flight_stays_in_host_ram(self):
        self.grant()
        self.step()
        with eviction_hook():
            freed = self.cache.evict_host(16)
        self.assertEqual(freed, 0)

    def test_declined_spill_frees_its_slots(self):
        self.grant()
        self.step()
        self.slab.step()
        for transfer in (self.slab._pools[0].transfer,):
            transfer.complete_reads(fail=True)
        self.slab.step()
        self.step(serving=False)
        self.assertEqual(self.ext.spill.stats["spill_declined"], 2)
        self.assertEqual(
            self.ext.ctx.index.free_pages(next(iter(self.ext.ctx.registry.agreed)))[0],
            64,
        )

    def test_unanswered_spill_quarantines_its_slots_until_raiden_gives_up(self):
        """A decode that never answered may still write the slots: they stay
        out of use until its read can no longer land."""
        self.grant()
        self.network.down.add(self.decode_endpoint)
        self.step()
        decode = next(iter(self.ext.ctx.registry.agreed))
        deadline = tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()
        now = spill_engine.time.monotonic()
        self.ext.ctx.host_pool.transfer.expire_registrations()
        with patch.object(
            spill_engine.time, "monotonic", return_value=now + 2 * deadline + 1
        ):
            self.step(serving=False)
            self.assertEqual(self.ext.spill.stats["spill_timeout"], 2)
            self.assertEqual(self.ext.ctx.index.free_pages(decode)[0], 64 - 16)
        with patch.object(
            spill_engine.time, "monotonic", return_value=now + 5 * deadline
        ):
            self.step(serving=False)
        self.assertEqual(self.ext.ctx.index.free_pages(decode)[0], 64)

    def test_no_spill_while_the_prefill_sends_pd_kv(self):
        self.grant()
        busy = self.ext.spill._pd_queue_max + 1
        self.mgr._send_reads = {i: {str(i)} for i in range(busy)}
        self.step()
        self.assertEqual(self.ext.spill._spills, {})
        self.assertEqual(self.ext.spill.stats["paced_pd"], 1)

    def test_decode_issuing_a_new_share_drops_what_it_stored(self):
        self.grant()
        self.step()
        self.settle_slab()
        self.step()
        self.assertEqual(self.ext.ctx.index.num_segments(), 2)
        self.slab._fence(next(iter(self.slab._shares.values())), "expired")
        self.mgr._monotonic.advance(10)
        self.ext.ctx.registry.heartbeat()
        self.slab.step()
        self.step()
        self.assertEqual(self.ext.ctx.index.num_segments(), 0)
        self.assertEqual(self.ext.spill.stats["decodes_dropped"], 1)

    def test_share_only_some_ranks_hold_is_given_back_and_not_asked_again(self):
        """Prefills racing for too few shares must not each keep part of a
        decode for ever: then no prefill can use it."""
        self.grant()
        registry = self.ext.ctx.registry
        decode = registry.decode_of(self.decode_endpoint)
        mine = registry._local_table()
        # This rank holds a share; another rank does not.
        registry._release_partial([mine, {}], common=set(), now=0)
        self.assertTrue(registry.has_partial())
        registry._release_partial([mine, {}], common=set(), now=61)
        self.assertIsNone(registry.peer(decode))
        released = L2ExtRelease.from_frames(self.network.sent[-1][1])
        self.assertEqual(released.prefill_epoch, 0xABC)
        sent = len(self.network.sent)
        self.mgr._monotonic.advance(60)
        registry.heartbeat()
        self.assertEqual(len(self.network.sent), sent)

    def test_reset_with_spills_in_flight_is_refused(self):
        self.grant()
        self.step()
        with self.assertRaises(RuntimeError):
            self.ext.release_all()


class TestRunSpill(SpillFixture, CustomTestCase):
    def build_cache(self):
        cache, allocator = full_cache(host_capacity=32)
        self.run = list(range(100, 108))
        insert_tokens(cache, allocator, self.run)
        # A shorter insert splits the run into a parent and a leaf.
        insert_tokens(cache, allocator, self.run[:4])
        cache.evict(EvictParams(num_tokens=8))
        return cache, allocator

    def test_leaf_brings_its_single_child_ancestors_onto_one_decode(self):
        """A parent becomes a leaf only as its child is evicted, too late to
        spill it then: only one node per run would get ahead of eviction."""
        self.grant()
        self.step()
        spills = sorted(self.ext.spill._spills.values(), key=lambda s: s.seq)
        self.assertEqual([len(s.candidate.pages) for s in spills], [4, 4])
        self.assertEqual(
            spills[0].candidate.node.parent_id, spills[1].candidate.node.node_id
        )
        self.assertEqual({s.decode for s in spills}, {spills[0].decode})

    def test_shared_ancestor_stays_out(self):
        insert_tokens(self.cache, self.allocator, self.run[:4] + [900, 901, 902, 903])
        self.cache.evict(EvictParams(num_tokens=4))
        self.grant()
        self.step()
        parent = root_node(self.cache, 100)
        self.assertNotIn(
            parent.id,
            [s.candidate.node.node_id for s in self.ext.spill._spills.values()],
        )

    def test_run_larger_than_the_budget_starts_when_nothing_is_in_flight(self):
        """With the default budget of 5% of a small host pool, a whole run
        never fitted and never started."""
        self.ext.spill._max_inflight_pages = 2
        self.grant()
        self.step()
        self.assertEqual(len(self.ext.spill._spills), 1)


class TestHybridSpill(SpillFixture, CustomTestCase):
    page_size = HYBRID_PAGE
    slab_swa_pages = 16

    def build_cache(self):
        cache, allocator = hybrid_cache(window=128)
        self.tokens = list(range(1000, 1000 + 4 * HYBRID_PAGE))
        host_only_path(cache, self.tokens, window_pages=2)
        return cache, allocator

    def test_window_that_ends_at_the_node_travels_with_it(self):
        self.grant()
        self.step()
        # Attaching the window split the path: the leaf holds its last two
        # pages and the window, its parent the first two.
        leaf_spill = min(self.ext.spill._spills.values(), key=lambda s: s.seq)
        self.assertEqual((len(leaf_spill.slots), len(leaf_spill.swa_slots)), (2, 2))
        self.settle_slab()
        self.step()
        hashes, _ = chain_hashes(
            self.tokens, page_size=HYBRID_PAGE, start=chain_root(None, None)
        )
        plan = self.ext.ctx.index.lookup(hashes, first_page=0, min_end_page=1)
        self.assertEqual((plan.end_page, len(plan.swa_slots)), (4, 2))
        # The parent's end has no window in host RAM: no resume point there.
        self.assertEqual(self.ext.spill.stats["spilled_no_window"], 1)

    def test_stored_run_without_its_window_is_spilled_again_to_add_it(self):
        """Pages already in decode DRAM with no window at the node's end are
        no resume point; host RAM still has the window, so it is spilled."""
        self.grant()
        self.ext.spill._apply_decode_changes(*self.ext.ctx.registry.resync(now=0))
        leaf = next(iter(self.cache.tree_core.evictable_host_leaves))
        first_page, hashes = self.ext.ctx.hashes.of(self.ext.ctx.tier.node(leaf.id))
        decode = next(iter(self.ext.ctx.index.decodes()))
        slots, _ = self.ext.ctx.index.alloc(decode, len(hashes), 0)
        self.ext.ctx.index.commit(
            Segment(
                decode=decode,
                first_page=first_page,
                hashes=hashes,
                slots=slots,
                swa_slots=[],
                metadata=[],
                swa_metadata=[],
            )
        )
        self.step()
        spill = next(iter(self.ext.spill._spills.values()))
        self.assertEqual(spill.candidate.node.node_id, leaf.id)
        self.assertEqual(len(spill.swa_slots), 2)

    def test_parent_follows_its_leaf_to_one_decode(self):
        """A resume reads every page of a run from one decode, so the parent
        must not go to the serving decode when the leaf could not."""
        small = bare_manager(network=self.network, ip="10.0.0.3", port=5000)
        small_slab = fake_slab(
            network=self.network,
            transfers=self.transfers,
            clock=self.clock,
            channel=small.l2_extension_channel,
            full_pages=8,
            swa_pages=1,
            shares=1,
            epoch=0xD2,
        )
        self.ext.ctx.registry.learn(small.l2_extension_channel.reply_endpoint())
        small_slab.step()
        self.grant()
        leaf = next(iter(self.cache.tree_core.evictable_host_leaves))
        # Served by the small decode, whose share cannot take the leaf's window.
        self.ext.spill.note_served(leaf.id, 0xD2)
        self.step()
        # The parent spills with its leaf and follows it, though the serving
        # decode could take the parent alone.
        self.assertEqual({s.decode for s in self.ext.spill._spills.values()}, {0xD1})
        self.assertEqual(len(self.ext.spill._spills), 2)


class TestSpillEngineNativeTier(TestSpillEngine):
    native_tier = True


class TestRunSpillNativeTier(TestRunSpill):
    native_tier = True


class TestHybridSpillNativeTier(TestHybridSpill):
    native_tier = True


if __name__ == "__main__":
    unittest.main()
