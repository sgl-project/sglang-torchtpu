"""Unit tests for the prefill's fill side of the L2 extension
(l2_extension/fill_path.py) and the room hold in its raiden channel.

A run is spilled to a real slab agent, evicted from the prefill, and read
back when a prompt returns; the fake native transfers copy bytes, so a fill
is checked page for page against what was spilled.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import host_page_ids
from sglang_tpu.disaggregation.l2_extension import fill_path, hooks, spill_engine
from sglang_tpu.disaggregation.l2_extension.spill_policy import SpillPolicy
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    HYBRID_PAGE,
    full_cache,
    host_hit,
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

ROOM = 7


class _Req:
    """A request at bootstrap; weak-referenceable, as a scheduler Req is."""

    def __init__(self, tokens, room):
        self.bootstrap_room = room
        self.origin_input_ids = list(tokens)
        self.extra_key = self.cache_salt = None
        self.session_id = self.routing_key = None
        self.last_node = None


def _req(tokens, room=ROOM):
    return _Req(tokens, room)


class FillFixture:
    page_size = 1
    # Read the tree through the native core contract (NativeHostTier).
    native_tier = False
    slab_swa_pages = 0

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
            native_tier=self.native_tier,
        )
        self.ext.spill._max_inflight_pages = 64
        self.ext.fill._min_pages = 2
        self.channel = self.mgr.l2_extension_channel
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
        self.host = self.ext.ctx.host_pool
        self.ext.ctx.registry.learn(self.decode.l2_extension_channel.reply_endpoint())
        self.slab.step()

    def slab_round(self):
        self.slab.step()
        for pool in self.slab._pools:
            if pool is not None:
                pool.transfer.complete_reads()
        self.slab.step()

    def spill_all_and_evict(self):
        """Spill every host leaf, then evict them: their runs live only in
        decode DRAM."""
        self.ext.spill.advance(serving=True)
        self.slab_round()
        self.ext.spill.advance(serving=True)
        self.assertEqual(self.ext.spill._spills, {})
        self.cache.evict_host(1 << 20)

    def step(self, req):
        self.ext.fill.advance([req], waiting_reqs=[])

    def run_fill(self, req):
        """Drive a fill through its handshake: lookup and FILL, the decode's
        registration, the read."""
        self.step(req)
        self.slab.step()
        self.step(req)
        self.host.transfer.complete_reads()
        swa = self.ext.ctx.swa_host_pool
        if swa is not None:
            swa.transfer.complete_reads()
        self.step(req)


class TestFill(FillFixture, CustomTestCase):
    def build_cache(self):
        cache, allocator = full_cache(host_capacity=32)
        self.a = list(range(100, 108))
        insert_tokens(cache, allocator, self.a)
        cache.evict(EvictParams(num_tokens=8))
        return cache, allocator

    def test_returning_prompt_reads_back_exactly_what_was_spilled(self):
        node = next(iter(self.cache.tree_core.evictable_host_leaves))
        pages = host_page_ids(self.host, node.component_data[FULL].host_value)
        for i, page in enumerate(pages):
            self.host.transfer.pages[page] = 10 + i
        self.spill_all_and_evict()
        self.assertEqual(host_hit(self.cache, self.a), 0)
        req = _req(self.a + [1, 2])
        self.run_fill(req)
        self.assertNotIn(ROOM, self.channel._fill_held_since)
        self.assertTrue(self.ext.fill.insert_filled_prefix(req))
        self.assertEqual(host_hit(self.cache, self.a), 8)
        filled = self.cache.tree_core.node_by_id(self.ext.fill._pins[ROOM].node_id)
        match_pages = host_page_ids(self.host, filled.component_data[FULL].host_value)
        self.assertEqual(
            [int(self.host.transfer.pages[p][0]) for p in match_pages],
            list(range(10, 18)),
        )
        # Local again: the index forgot the pages, the tier is exclusive.
        self.assertEqual(self.ext.ctx.index.num_segments(), 0)
        self.assertEqual(self.ext.fill.stats["filled_tokens"], 8)

    def test_bootstrap_step_inserts_the_fill_before_the_request_leaves(self):
        """The queue hook settles the fill before core's step and inserts it
        for the requests that step bootstraps."""
        self.cache.cache_controller.l2_extension = self.ext
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        queue = SimpleNamespace(
            queue=[req],
            scheduler=SimpleNamespace(
                tree_cache=self.cache,
                waiting_queue=[],
                running_batch=SimpleNamespace(is_empty=lambda: True),
            ),
        )

        def core_step(q):
            # Core lets a room go only once the channel stops holding it.
            return [] if self.channel.fill_open_locked(ROOM) else list(q.queue)

        self.assertEqual(hooks._move_bootstrapped(core_step, queue), [])
        self.slab.step()
        hooks._move_bootstrapped(core_step, queue)
        self.host.transfer.complete_reads()
        self.assertEqual(hooks._move_bootstrapped(core_step, queue), [req])
        self.assertEqual(host_hit(self.cache, self.a), 8)
        # Each queue step counts toward the [l2-ext] cpu line.
        self.assertEqual(self.ext.ctx.times.line()["steps"], 3)

    def test_gain_below_the_minimum_computes_instead(self):
        self.ext.fill._min_pages = 9
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        self.step(req)
        self.assertEqual(self.ext.fill._fills, {})
        self.assertFalse(self.channel.fill_open_locked(ROOM))

    def test_room_waits_in_bootstrap_until_the_fill_settles(self):
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        self.step(req)
        self.assertTrue(self.channel.fill_open_locked(ROOM))
        self.slab.step()
        self.step(req)
        self.assertTrue(self.channel.fill_open_locked(ROOM))
        self.host.transfer.complete_reads()
        self.step(req)
        self.assertFalse(self.channel.fill_open_locked(ROOM))

    def test_refused_registration_reserves_nothing(self):
        self.spill_all_and_evict()
        self.slab._pools[0].transfer.register_error = RuntimeError("busy")
        used = self.host.used
        req = _req(self.a + [1, 2])
        self.step(req)
        self.slab.step()
        self.step(req)
        self.assertEqual(self.ext.fill._fills, {})
        self.assertEqual(self.host.used, used)
        self.assertEqual(self.ext.fill.stats["refused"], 1)
        self.assertFalse(self.channel.fill_open_locked(ROOM))

    def test_fill_past_its_timeout_frees_its_landing_only_once_the_read_settles(self):
        """Raiden may still write a landing whose fill was given up."""
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        self.step(req)
        self.slab.step()
        self.step(req)
        used = self.host.used
        self.ext.fill._timeout_s = 0.0
        self.step(req)
        self.assertEqual(self.ext.fill.stats["timeouts"], 1)
        self.assertEqual(self.host.used, used)
        self.assertTrue(self.ext.fill.holds_work())
        self.host.transfer.complete_reads()
        self.step(req)
        self.assertEqual(self.host.used, used - 8)
        self.assertFalse(self.ext.fill.holds_work())

    def test_decode_that_never_answers_is_given_up_on_quickly(self):
        """A restarted or unreachable decode must not hold the request for the
        whole fill timeout."""
        self.spill_all_and_evict()
        self.network.down.add(self.decode.l2_extension_channel.reply_endpoint())
        req = _req(self.a + [1, 2])
        self.step(req)
        self.assertTrue(self.channel.fill_open_locked(ROOM))
        fill = self.ext.fill._fills[ROOM]
        fill.opened_at -= fill_path._ANSWER_TIMEOUT_S + 1
        self.step(req)
        self.assertEqual(self.ext.fill._fills, {})
        self.assertFalse(self.channel.fill_open_locked(ROOM))

    def test_share_issued_anew_before_the_read_gives_the_fill_up(self):
        """The decode registered the slots of the share the FILL named; a
        read through the new share's base would ask for other blocks."""
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        self.step(req)
        self.slab.step()
        endpoint = self.decode.l2_extension_channel.reply_endpoint()
        grant, at = self.channel._grants[endpoint]
        self.channel._grants[endpoint] = (
            msgspec.structs.replace(grant, grant_epoch=grant.grant_epoch + 2),
            at,
        )
        self.step(req)
        self.assertEqual(self.ext.fill._fills, {})
        self.assertEqual(self.ext.fill.stats["failed"], 1)
        self.assertEqual(self.host.transfer.reads, {})

    def test_failed_metadata_restore_inserts_nothing(self):
        self.spill_all_and_evict()
        req = _req(self.a + [1, 2])
        self.run_fill(req)
        with patch.object(
            self.channel, "restore_host_metadata", side_effect=ValueError("tag")
        ):
            self.assertFalse(self.ext.fill.insert_filled_prefix(req))
        self.assertEqual(self.ext.fill.stats["integrity_failures"], 1)
        self.assertEqual(host_hit(self.cache, self.a), 0)

    def test_fill_reclaims_host_copies_of_device_pages_for_its_landing(self):
        """Under write-through most of a small host pool copies the device,
        which host eviction cannot free: a fill frees such copies for room."""
        self.spill_all_and_evict()
        self.cache.tree_core.is_write_back = self.cache.is_write_back = False
        tokens = list(range(300, 332))
        insert_tokens(self.cache, self.allocator, tokens)
        node = root_node(self.cache, 300)
        self.cache.tree_core.commit_backup(node.id, self.host.alloc(len(tokens)), {})
        self.cache.tree_core._update_duplicate_tracking(node)
        self.assertEqual(self.host.available_size(), 0)
        req = _req(self.a + [1, 2])
        self.run_fill(req)
        self.assertTrue(self.ext.fill.insert_filled_prefix(req))
        self.assertEqual(self.ext.fill.stats["no_memory"], 0)
        self.assertEqual(host_hit(self.cache, self.a), 8)

    def test_fill_below_a_device_node_without_a_host_copy_is_given_up(self):
        """Write-through eviction deletes such a node, which would orphan a
        host-only path below it."""
        self.spill_all_and_evict()
        insert_tokens(self.cache, self.allocator, self.a[:4])
        req = _req(self.a + [1, 2])
        self.run_fill(req)
        self.assertFalse(self.ext.fill.insert_filled_prefix(req))
        self.assertEqual(self.ext.fill.stats["unbacked_prefix"], 1)
        self.assertEqual(host_hit(self.cache, self.a), 0)
        # The landing goes back to the pool once the reads settled.
        free = self.host.available_size()
        self.step(_req(self.a, room=ROOM + 1))
        self.assertEqual(self.host.available_size(), free + 8)

    def test_prompt_resent_as_it_was_reaches_its_last_nodes_ghost(self):
        """The last page of an exact resend holds the token the prefill must
        compute, but the run came back: the adaptive policy must learn the
        class of the node that ends there, or it never spills such runs."""
        self.ext.ctx.policy.policy = SpillPolicy.STATIC
        self.ext.spill.advance(serving=True)
        with eviction_hook():
            self.cache.evict_host(1 << 20)
        self.ext.spill.advance(serving=False, may_start=False)
        self.step(_req(self.a))
        self.assertEqual(self.ext.ctx.policy.stats["ghost_hit_tokens"], 8)

    def test_run_evicted_unspilled_and_reached_again_is_a_ghost_hit(self):
        """Reusable coverage counts what came back but was not kept."""
        # The policy keeps the scanned run local.
        self.ext.ctx.policy.policy = SpillPolicy.STATIC
        self.ext.spill.advance(serving=True)
        with eviction_hook():
            self.cache.evict_host(1 << 20)
        self.ext.spill.advance(serving=False, may_start=False)
        self.step(_req(self.a + [1, 2]))
        self.assertEqual(self.ext.ctx.policy.stats["ghost_hit_tokens"], 8)
        self.assertEqual(self.ext.fill._stats_line()["reusable_coverage_permille"], 0)


class TestHybridFill(FillFixture, CustomTestCase):
    page_size = HYBRID_PAGE
    slab_swa_pages = 16

    def build_cache(self):
        cache, allocator = hybrid_cache(window=128)
        self.tokens = list(range(1000, 1000 + 4 * HYBRID_PAGE))
        host_only_path(cache, self.tokens, window_pages=2)
        return cache, allocator

    def test_fill_resumes_at_the_spilled_leaf_with_its_window(self):
        """The leaf's parent stays local; the fill reads the leaf's pages and
        the window that ends there."""
        self.ext.spill.advance(serving=True)
        self.slab_round()
        self.ext.spill.advance(serving=True)
        self.cache.evict_host(2 * HYBRID_PAGE)
        req = _req(self.tokens + [1])
        self.run_fill(req)
        fill = self.ext.fill._fills[ROOM]
        self.assertEqual((fill.plan.first_page, fill.plan.end_page), (2, 4))
        self.assertEqual(len(fill.plan.swa_slots), 2)
        self.assertTrue(self.ext.fill.insert_filled_prefix(req))
        self.assertEqual(host_hit(self.cache, self.tokens), 4 * HYBRID_PAGE)


class TestFillNativeTier(TestFill):
    native_tier = True


class TestHybridFillNativeTier(TestHybridFill):
    native_tier = True


if __name__ == "__main__":
    unittest.main()
