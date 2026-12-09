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
        hashes = NodeHashes(cache=cache, page_size=1)
        node = root_node(cache, 100)
        before = hashes.of(node)[1]
        insert_tokens(cache, allocator, tokens[:4] + [999, 998])
        expected, _ = chain_hashes(tokens, page_size=1, start=chain_root(None, None))
        self.assertEqual(before, expected)
        self.assertEqual(hashes.of(node), (4, expected[4:]))


class TestSpillPolicy(CustomTestCase):
    def test_static_policy_spills_a_conversation_that_returned(self):
        policy = SpillFilter(policy=SpillPolicy.STATIC, page_size=1)
        node = _Node()
        policy.tag(node, policy.note_request(_Req("c1")))
        self.assertFalse(policy.eligible(node, path_tokens=8, now=0))
        policy.tag(node, policy.note_request(_Req("c1")))
        self.assertTrue(policy.eligible(node, path_tokens=8, now=0))

    def test_adaptive_policy_learns_a_class_from_its_ghost(self):
        policy = SpillFilter(policy=SpillPolicy.ADAPTIVE, page_size=1)
        lost, later = _Node(), _Node()
        policy.on_evicted_unspilled(lost, end_hash=77, path_tokens=8, now=10)
        self.assertFalse(policy.eligible(later, path_tokens=8, now=20))
        self.assertEqual(policy.reach_ghosts([5, 77, 6], first_page=0, now=20), 2)
        self.assertTrue(policy.eligible(later, path_tokens=8, now=20))
        # Another length class is not marked.
        self.assertFalse(policy.eligible(later, path_tokens=4096, now=20))

    def test_ghost_older_than_its_ttl_teaches_nothing(self):
        policy = SpillFilter(policy=SpillPolicy.ADAPTIVE, page_size=1)
        policy.on_evicted_unspilled(_Node(), end_hash=77, path_tokens=8, now=0)
        self.assertEqual(policy.reach_ghosts([77], first_page=0, now=4000), 0)
        self.assertFalse(policy.eligible(_Node(), path_tokens=8, now=4000))


class _Node:
    parent = None


class _Req:
    def __init__(self, session):
        self.session_id = session
        self.routing_key = None


class SpillFixture:
    page_size = 1

    def setUp(self):
        # Scan for candidates in every step, not every few.
        scans = patch.object(spill_engine, "_SCAN_INTERVAL_STEPS", 1)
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
        self.assertEqual(spill.candidate.node, root_node(self.cache, 100))
        self.settle_slab()
        self.step()
        self.assertEqual(self.ext.spill._spills, {})
        node_hashes = self.ext.ctx.hashes.of(root_node(self.cache, 100))[1]
        self.assertTrue(self.ext.ctx.index.contains(node_hashes))
        self.assertEqual(self.ext.spill.stats["spilled_tokens"], 8)

    def test_idle_engine_keeps_filling_the_frontier(self):
        """The gaps between requests are when spills catch up with
        evictions; spilling only while serving left most evictions unspilled
        on TPU."""
        self.grant()
        self.ext.spill.advance(serving=False)
        self.assertEqual(len(self.ext.spill._spills), 2)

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
        self.ext.ctx.policy.tag(warm, SessionTag(has_conversation=True, returns=1))
        self.step()
        self.settle_slab()
        self.step()
        with eviction_hook(self.cache, self.ext):
            self.cache.evict_host(8)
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

    def test_eviction_without_a_decode_is_counted_lost_with_a_ghost(self):
        with eviction_hook(self.cache, self.ext):
            self.cache.evict_host(8)
        self.assertEqual(self.ext.spill.stats["evicted_unspilled_no_grant"], 8)
        self.assertEqual(self.ext.ctx.policy.stats["ghosts"], 1)

    def test_leaf_in_flight_stays_in_host_ram(self):
        self.grant()
        self.step()
        with eviction_hook(self.cache, self.ext):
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
        self.mgr._send_reads = {1: {"1"}, 2: {"2"}}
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
        # pages, and its parent is spilled only once it is a leaf itself.
        spill = next(iter(self.ext.spill._spills.values()))
        self.assertEqual((len(spill.slots), len(spill.swa_slots)), (2, 2))
        self.settle_slab()
        self.step()
        hashes, _ = chain_hashes(
            self.tokens, page_size=HYBRID_PAGE, start=chain_root(None, None)
        )
        self.assertIsNone(
            self.ext.ctx.index.lookup(hashes, first_page=0, min_end_page=1)
        )
        plan = self.ext.ctx.index.lookup(hashes, first_page=2, min_end_page=3)
        self.assertEqual((plan.end_page, len(plan.swa_slots)), (4, 2))
        self.assertEqual(self.ext.spill.stats["spilled_no_window"], 0)

    def test_stored_run_without_its_window_is_spilled_again_to_add_it(self):
        """Pages already in decode DRAM with no window at the node's end are
        no resume point; host RAM still has the window, so it is spilled."""
        self.grant()
        self.ext.spill._apply_decode_changes(*self.ext.ctx.registry.resync(now=0))
        leaf = next(iter(self.cache.tree_core.evictable_host_leaves))
        first_page, hashes = self.ext.ctx.hashes.of(leaf)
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
        self.assertIs(spill.candidate.node, leaf)
        self.assertEqual(len(spill.swa_slots), 2)

    def test_parent_follows_the_run_to_the_decode_its_leaf_went_to(self):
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
        self.ext.spill.note_served(leaf, 0xD2)
        self.step()
        self.assertEqual(next(iter(self.ext.spill._spills.values())).decode, 0xD1)
        self.settle_slab()
        self.step()
        with eviction_hook(self.cache, self.ext):
            self.cache.evict_host(2 * HYBRID_PAGE)
        self.step()
        self.assertEqual(next(iter(self.ext.spill._spills.values())).decode, 0xD1)


if __name__ == "__main__":
    unittest.main()
