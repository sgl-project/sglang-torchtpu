"""Unit tests for victim push (decode_dram_offload/prefill_dram_victim_pusher.py and decode_dram_victim_receiver.py).

The prefill offers the host-backed session with the oldest path end to the
decode that served it, registers its pinned host pages for a native host pull,
and makes its own copy the next eviction victim once the transfer landed.
The decode inserts the session as a host-only node. Real
full-attention unified trees with a fake raiden controller and host transfer;
the raiden manager is a fake.
"""

import heapq
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    prefill_dram_victim_pusher,
    radix_host_ops,
)
from sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks import (
    DecodeDramOffloadExtension,
    PrefillDramOffloadExtension,
)
from sglang_tpu.disaggregation.raiden.serde import (
    VictimAck,
    VictimPush,
    VictimTailPush,
)
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    DecodeReceiverFixture,
    FakeHostPool,
    PrefillPusherFixture,
    device_hit,
    full_cache,
    host_hit,
    insert_tokens,
    offload_context,
    push_channel,
    pushed_req,
    root_node,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPrefillPusher(PrefillPusherFixture, CustomTestCase):
    def test_metadata_export_failure_declines_before_native_registration(self):
        self.mgr.export_host_metadata.side_effect = RuntimeError("unsealed source")
        self.pusher.advance(serving=True)
        self.mgr.send_victim_push.assert_not_called()
        self.assertFalse(self.host.transfer.registrations)
        self.pusher.retire_settled_pushes()
        self.assertFalse(self.pusher.has_pushes_in_flight())
        self.assertEqual(self.pusher.stats["declined"], 1)

    def test_pushed_length_uses_current_path_and_preserves_other_candidates(self):
        """A completed push excludes only that length; a longer current path
        must remain eligible, and other routes must still be considered."""
        _, first, tokens, pages, swa = self.pusher._pick_coldest_host_leaf()
        self.pusher._pushed_len[first] = len(tokens)
        _, second, second_tokens, _, _ = self.pusher._pick_coldest_host_leaf()
        self.assertIsNot(first, second)
        self.pusher._pushed_len[second] = len(second_tokens)
        self.assertIsNone(self.pusher._pick_coldest_host_leaf())
        # The remembered push was shorter than the current path. The length
        # guard must not exclude it solely because this route was pushed before.
        self.pusher._pushed_len[first] = len(tokens) - 4
        result = self.pusher._pick_coldest_host_leaf()
        self.assertIs(result[1], first)
        self.assertEqual(result[2:], (tokens, pages, swa))

    def test_path_count_matches_raw_tokens_for_capped_and_bigram_keys(self):
        """Using logical RadixKey lengths would misclassify already-pushed
        paths when a key has a limit or encodes bigrams."""
        root = self.cache.tree_core.root_node
        parent = SimpleNamespace(
            parent=root,
            key=RadixKey(token_ids=array("q", [10, 11, 12]), is_bigram=True),
        )
        leaf = SimpleNamespace(
            parent=parent,
            key=RadixKey(token_ids=array("q", [13, 14, 15]), limit=2),
        )
        self.assertNotEqual(len(parent.key) + len(leaf.key), 6)
        self.assertEqual(
            radix_host_ops.path_tokens(self.cache, leaf), [10, 11, 12, 13, 14, 15]
        )
        self.assertEqual(radix_host_ops.path_token_count(self.cache, leaf), 6)
        self.assertEqual(radix_host_ops.path_token_count(self.cache, root), 0)

    def test_only_the_coldest_whole_route_copies_its_token_path(self):
        """Routes are ordered by access time before any page or token work, so
        warmer routes are never copied; a colder route whose backup is still
        pending yields to the next one."""

        def pick():
            with patch.object(
                prefill_dram_victim_pusher,
                "path_tokens",
                wraps=radix_host_ops.path_tokens,
            ) as copied:
                result = self.pusher._pick_coldest_host_leaf()
            self.assertEqual(copied.call_count, 1)
            return result[1]

        coldest = pick()
        self.assertIs(
            coldest, min(self.pusher._routes, key=lambda n: n.last_access_time)
        )
        coldest.write_through_pending_id = "pending"
        try:
            self.assertIsNot(pick(), coldest)
        finally:
            coldest.write_through_pending_id = None

    def test_a_route_without_its_window_costs_no_page_list_or_token_copy(self):
        """Once the SWA host pool is full, cold leaves keep their full pages
        but lose their window and stay candidates every step: the window is
        checked first, so only the returned leaf's pages and path are built."""
        coldest = min(self.pusher._routes, key=lambda n: n.last_access_time)
        real_window = radix_host_ops.window_host_pages

        def window(cache, pool, node, *, tokens, window_tokens):
            if node is coldest:
                return None
            return real_window(
                cache, pool, node, tokens=tokens, window_tokens=window_tokens
            )

        with (
            patch.object(
                prefill_dram_victim_pusher, "window_host_pages", side_effect=window
            ),
            patch.object(
                prefill_dram_victim_pusher,
                "host_pages",
                wraps=radix_host_ops.host_pages,
            ) as paged,
            patch.object(
                prefill_dram_victim_pusher,
                "path_tokens",
                wraps=radix_host_ops.path_tokens,
            ) as copied,
        ):
            result = self.pusher._pick_coldest_host_leaf()
        self.assertIsNot(result[1], coldest)
        self.assertEqual((paged.call_count, copied.call_count), (1, 1))

    def test_stored_victim_path_evicts_in_the_same_order_on_every_rank(self):
        """A stored victim's path must take unique access stamps, each older
        than every live node. Stamping the whole path with one value tied the
        eviction heap, whose ties pop in set-iteration (per-rank memory) order,
        so TP ranks evicted different nodes after the first stored push."""
        c = list(range(300, 308))
        insert_tokens(self.cache, self.allocator, c[:4])  # a two-node path
        insert_tokens(self.cache, self.allocator, c)
        leaf = root_node(self.cache, c[0])
        while leaf.children:
            leaf = next(iter(leaf.children.values()))
        radix_host_ops.mark_next_victim(self.cache, leaf.id, -1.0e15)
        tree_core = self.cache.tree_core
        victims, node = [], leaf
        while node is not tree_core.root_node:
            victims.append(node)
            node = node.parent
        self.assertGreaterEqual(len(victims), 2)
        live, stack = [], list(tree_core.root_node.children.values())
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if node not in victims:
                live.append(node)
        self.assertTrue(live)
        stamps = [node.last_access_time for node in victims]
        self.assertEqual(len(set(stamps)), len(stamps), "victim nodes tie")
        self.assertLess(max(stamps), min(node.last_access_time for node in live))
        # The eviction heap pops the same nodes whichever order a rank's leaf
        # set yields them in.
        entries = [(node.last_access_time, node) for node in victims + live]
        orders = []
        for candidates in (entries, entries[::-1]):
            heap = list(candidates)
            heapq.heapify(heap)
            orders.append([heapq.heappop(heap)[1].id for _ in range(len(heap))])
        self.assertEqual(orders[0], orders[1])

    def test_host_source_stays_pinned_until_native_sent_then_is_next_victim(self):
        sent = self.offer_once()
        self.assertEqual(sent["decode"], ("10.0.0.1", 5001))
        self.assertEqual(sent["tokens"], self.a)
        registrations = list(self.host.transfer.registrations.values())
        self.assertEqual(registrations, [(sent["uuid"], sent["blocks"])])
        # The decode stored the push; the native registration has not reported.
        self.replies[sent["seq"]] = True
        self.pusher.advance(serving=True)
        self.cache.evict_host(8, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 8)
        self.assertEqual(self.pusher.stats["stored"], 0)
        self.host.transfer.complete("sent")
        self.pusher.advance(serving=True)
        self.assertEqual(self.pusher.stats["stored"], 1)
        self.mgr.forget_victim.assert_called_once_with(sent["seq"])
        self.cache.evict_host(8, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 0)

    def test_no_push_starts_unless_the_engine_serves_requests(self):
        """An engine left alone settles the pushes in flight and starts no new
        one: it goes idle, so a cache flush is not refused for as long as
        there are branches to push."""
        self.pusher.advance(serving=False)
        self.mgr.send_victim_push.assert_not_called()
        sent = self.offer_once()
        self.replies[sent["seq"]] = True
        self.host.transfer.complete("sent")
        self.pusher.advance(serving=False)
        self.assertEqual(self.pusher.stats["stored"], 1)
        self.assertFalse(self.pusher.has_pushes_in_flight())
        self.mgr.send_victim_push.assert_called_once()

    def test_request_without_a_peer_is_matched_like_on_the_other_ranks(self):
        """The listener thread can drop a room's peer on one rank only. A
        match splits nodes, so that rank matches too and only routes nothing."""
        forked = self.a[:4] + [900, 901, 902, 903]
        self.assertEqual(len(root_node(self.cache, self.a[0]).key), 8)
        self.pusher.note_decode_of(pushed_req(room=9, tokens=forked), recalled=False)
        self.assertEqual(len(root_node(self.cache, self.a[0]).key), 4)
        self.assertEqual(len(self.pusher._routes), 2)

    def test_shared_prefix_of_a_push_in_flight_keeps_its_host_pages(self):
        """Under write-back any host eviction reclaims the host copy of a node
        that is also on the device and not host-locked. The decode reads pages
        of the whole pushed path, so every node of it stays locked."""
        cache, allocator = full_cache(kv_size=64, host_capacity=32)
        channel = push_channel(cache.cache_controller.host)
        channel.victim_reply.return_value = None
        channel.decode_peer.return_value = ("10.0.0.1", 5001)
        pusher = prefill_dram_victim_pusher.PrefillDramVictimPusher(
            offload_context(cache=cache, channel=channel)
        )
        session = [1, 2, 3, 4, 10, 11, 12, 13]
        insert_tokens(cache, allocator, session)
        cache.evict(EvictParams(num_tokens=8))
        # Another session brings the shared prefix back to the device.
        insert_tokens(cache, allocator, [1, 2, 3, 4, 20, 21, 22, 23])
        shared = root_node(cache, 1)
        self.assertIsNotNone(shared.component_data[FULL].value)
        pusher.note_decode_of(pushed_req(room=1, tokens=session), recalled=False)
        pusher.advance(serving=True)
        pushed = channel.send_victim_push.call_args.kwargs["blocks"]
        self.assertEqual(len(pushed), 8)
        cache.evict_host(4)
        self.assertEqual(
            radix_host_ops.host_pages(
                cache, cache.cache_controller.host, pusher._pushes[1].leaf
            ),
            pushed,
        )

    def test_leaf_whose_backup_is_pending_is_pushed_once_it_completed(self):
        """Under write-through a new leaf has its host pages reserved before
        the copy is done. Picking it then must not rule it out for good."""
        cache, allocator = full_cache(kv_size=64, host_capacity=32)
        cache.tree_core.is_write_back = cache.is_write_back = False
        cache.cache_controller.write_policy = "write_through"
        cache.write_through_threshold = 1
        channel = push_channel(cache.cache_controller.host)
        channel.victim_reply.return_value = None
        channel.decode_peer.return_value = ("10.0.0.1", 5001)
        pusher = prefill_dram_victim_pusher.PrefillDramVictimPusher(
            offload_context(cache=cache, channel=channel)
        )
        session = [1, 2, 3, 4, 10, 11, 12, 13]
        insert_tokens(cache, allocator, session)
        self.assertIsNotNone(root_node(cache, 1).write_through_pending_id)
        pusher.note_decode_of(pushed_req(room=1, tokens=session), recalled=False)
        pusher.advance(serving=True)
        channel.send_victim_push.assert_not_called()
        cache.cache_controller.start_writing()
        cache.writing_check()
        pusher.advance(serving=True)
        channel.send_victim_push.assert_called_once()

    def test_native_failure_declines_the_push_and_unlocks_the_host_source(self):
        sent = self.offer_once()
        self.replies[sent["seq"]] = True
        self.host.transfer.complete("failed")
        self.pusher.advance(serving=True)
        self.assertEqual(self.pusher.stats["declined"], 1)
        self.assertEqual(host_hit(self.cache, self.a), 8)


class TestDecodeReceiver(DecodeReceiverFixture, CustomTestCase):
    def test_full_host_leaf_releases_the_window_without_extra_swa_eviction(self):
        self.host.capacity = self.host.used = 8
        swa_host = FakeHostPool(4)
        swa_host.used = 4
        self.receiver._swa_host_pool = swa_host

        def evict(num_tokens, component):
            self.assertEqual((num_tokens, component), (8, FULL))
            self.host.used = 0
            swa_host.used = 0

        with (
            patch.object(self.cache, "evict_host", side_effect=evict) as eviction,
            patch.object(
                self.receiver._lockstep, "reduce", side_effect=lambda rows, op: rows
            ),
        ):
            self.receiver._make_host_room(8, 4)
        eviction.assert_called_once_with(8, FULL)
        self.assertIsNotNone(self.host.alloc(8))
        self.assertIsNotNone(swa_host.alloc(4))
        self.assertEqual(
            (self.host.available_size(), swa_host.available_size()), (0, 0)
        )

    def test_remaining_swa_shortage_uses_the_maximum_after_full_eviction(self):
        self.host.capacity = self.host.used = 8
        swa_host = FakeHostPool(8)
        swa_host.used = 8
        self.receiver._swa_host_pool = swa_host
        evictions = []

        def evict(num_tokens, component):
            evictions.append((num_tokens, component))
            if component == FULL:
                self.host.used = 0
                swa_host.used -= 2
            else:
                swa_host.used -= num_tokens

        # This rank still needs two window slots; a peer needs three.
        with (
            patch.object(self.cache, "evict_host", side_effect=evict),
            patch.object(
                self.receiver._lockstep, "reduce", side_effect=[[[8, 4]], [[3]]]
            ),
        ):
            self.receiver._make_host_room(8, 4)
        self.assertEqual(evictions, [(8, FULL), (3, ComponentType.SWA)])
        self.assertEqual(swa_host.available_size(), 5)

    def test_metadata_restore_failure_frees_settled_landing_without_inserting(self):
        self.granted()
        self.mgr.restore_host_metadata.side_effect = ValueError("wrong page count")
        self.host.transfer.complete("received")
        self.round()
        self.assertFalse(self.answered())
        self.assertEqual(self.host.used, 0)
        self.assertEqual(host_hit(self.cache, self.c), 0)
        self.assertEqual(self.receiver.stats["failed"], 1)

    def test_push_is_inserted_and_answered_once_its_read_has_landed(self):
        self.granted()
        self.round()
        self.assertTrue(self.receiver.has_host_landings())
        self.assertEqual(host_hit(self.cache, self.c), 0)
        self.host.transfer.complete("received")
        self.round()
        self.assertFalse(self.receiver.has_host_landings())
        self.assertEqual(device_hit(self.cache, self.c), 0)
        self.assertEqual(host_hit(self.cache, self.c), 8)
        self.assertEqual(self.receiver.stats["landed_tokens"], 8)
        self.assertTrue(self.answered())
        self.assertEqual(
            self.mgr.send_victim_ack.call_args.kwargs["endpoint"], "tcp://p"
        )

    def test_failed_read_frees_its_pages_and_is_answered_as_not_stored(self):
        self.granted()
        self.assertEqual(self.host.used, 8)
        self.host.transfer.complete("failed")
        self.round()
        self.assertFalse(self.receiver.has_host_landings())
        self.assertEqual(self.host.used, 0)
        self.assertEqual(host_hit(self.cache, self.c), 0)
        self.assertFalse(self.answered())

    def test_full_host_pool_refuses(self):
        self.host.capacity = 4
        self.round()
        self.assertFalse(self.answered())
        self.assertFalse(self.receiver.has_host_landings())
        self.assertFalse(self.host.transfer.reads)


def _prefill_end():
    return PrefillDramOffloadExtension(recall=MagicMock(), push=MagicMock())


def _decode_end():
    return DecodeDramOffloadExtension(landing=MagicMock(), source=MagicMock())


class TestPrefillQueueHooks(CustomTestCase):
    """The plugin's wrappers of the prefill bootstrap queue and scheduler:
    core is unchanged, so every step of the prefill's end is driven here."""

    def _queue(self, extension, *, queued=True, running=False):
        queued = [SimpleNamespace(bootstrap_room=1)] if queued else []
        queue = SimpleNamespace(
            queue=queued,
            scheduler=SimpleNamespace(
                tree_cache="tree",
                waiting_queue=["waiting"] if queued else [],
                running_batch=SimpleNamespace(is_empty=lambda: not running),
            ),
        )
        return queue, patch.object(
            dram_offload_hooks, "_extension", return_value=extension
        )

    def test_queue_step_is_driven_before_and_settled_after(self):
        calls = []
        extension = _prefill_end()
        extension.recall.advance.side_effect = lambda *a, **k: (
            calls.append("recall") or True
        )
        extension.push._under_host_pressure.return_value = True
        extension.push.advance.side_effect = lambda **k: calls.append("push")
        extension.recall.insert_recalled_host_prefix.side_effect = lambda req: (
            calls.append("insert") or True
        )
        extension.push.note_decode_of.side_effect = lambda *a, **k: calls.append("note")
        extension.recall.drop_departed.side_effect = lambda q: calls.append("drop")
        upstream = MagicMock(side_effect=lambda *a, **k: calls.append("pop") or ["a"])
        queue, found = self._queue(extension)
        with found:
            result = dram_offload_hooks._move_bootstrapped(upstream, queue, "dst")
        self.assertEqual(result, ["a"])
        self.assertEqual(calls, ["recall", "push", "pop", "insert", "note", "drop"])
        extension.recall.advance.assert_called_once_with(
            queue.queue, waiting_reqs=["waiting"], push_under_pressure=True
        )
        extension.push.advance.assert_called_once_with(
            serving=True, selection_agreed=True
        )
        extension.recall.insert_recalled_host_prefix.assert_called_once_with("a")
        extension.push.note_decode_of.assert_called_once_with("a", recalled=True)
        extension.recall.drop_departed.assert_called_once_with(queue.queue)
        upstream.assert_called_once_with(queue, "dst")

    def test_engine_serves_while_a_request_is_queued_or_running(self):
        for running in (False, True):
            with self.subTest(running=running):
                extension = _prefill_end()
                queue, found = self._queue(extension, queued=False, running=running)
                with found:
                    dram_offload_hooks._move_bootstrapped(
                        MagicMock(return_value=[]), queue, []
                    )
                extension.push.advance.assert_called_once_with(
                    serving=running, selection_agreed=True
                )

    def test_memory_release_first_lets_go_of_the_pages_of_the_prefill_end(self):
        calls = []
        extension = _prefill_end()
        extension.push.release_all.side_effect = lambda: calls.append("push")
        extension.recall.release_all.side_effect = lambda: calls.append("recall")
        upstream = MagicMock(side_effect=lambda q: calls.append("upstream"))
        queue, found = self._queue(extension)
        with found:
            dram_offload_hooks._release_memory_occupation(upstream, queue)
        self.assertEqual(calls, ["push", "recall", "upstream"])

    def test_paused_engine_still_drains_and_is_not_idle_while_pages_are_held(self):
        extension = _prefill_end()
        extension.push.has_pushes_in_flight.return_value = False
        scheduler = SimpleNamespace(
            tree_cache="tree", disaggregation_mode=DisaggregationMode.PREFILL
        )
        with patch.object(dram_offload_hooks, "_extension", return_value=extension):
            dram_offload_hooks._record_scheduler_state_for_paused_engine(
                MagicMock(), scheduler
            )
            extension.recall.free_settled_host_landings.assert_called_once_with()
            extension.push.retire_settled_pushes.assert_called_once_with()
            upstream = MagicMock(return_value=True)
            extension.recall.holds_host_landing_pages.return_value = True
            self.assertFalse(dram_offload_hooks._is_fully_idle(upstream, scheduler))
            # A health check asks about running requests only, or a probe of
            # an engine that only pushes would wait for a request to answer.
            self.assertTrue(
                dram_offload_hooks._is_fully_idle(
                    upstream, scheduler, for_health_check=True
                )
            )
            extension.recall.holds_host_landing_pages.return_value = False
            self.assertTrue(dram_offload_hooks._is_fully_idle(upstream, scheduler))
            # Busy for core's own reasons: the extension is not asked.
            upstream.return_value = False
            self.assertFalse(dram_offload_hooks._is_fully_idle(upstream, scheduler))
        # An engine without the prefill end is left to core.
        with patch.object(dram_offload_hooks, "_extension", return_value=None):
            upstream = MagicMock()
            dram_offload_hooks._record_scheduler_state_for_paused_engine(
                upstream, scheduler
            )
            upstream.assert_called_once_with(scheduler)

    def test_memory_release_for_a_weight_update_waits_for_transfers_in_flight(self):
        """The weight updater asserts an idle engine; pages held outside the
        tree right after the last request must not fail that assertion."""
        extension = _prefill_end()
        extension.recall.holds_host_landing_pages.side_effect = [True, True, False]
        extension.push.has_pushes_in_flight.return_value = False
        scheduler = SimpleNamespace(
            tree_cache="tree", disaggregation_mode=DisaggregationMode.PREFILL
        )
        updater = SimpleNamespace(scheduler=scheduler)
        upstream = MagicMock(return_value="released")
        with (
            patch.object(dram_offload_hooks, "_extension", return_value=extension),
            patch.object(dram_offload_hooks.time, "sleep"),
        ):
            result = dram_offload_hooks._release_memory_occupation_weights(
                upstream, updater, "req"
            )
        self.assertEqual(result, "released")
        self.assertEqual(extension.push.retire_settled_pushes.call_count, 2)
        upstream.assert_called_once_with(updater, "req")

    def test_paused_decode_settles_its_landings_so_that_it_can_be_flushed(self):
        # The decode queues are not stepped while paused; without this tick a
        # granted landing keeps the engine non-idle for the whole pause.
        extension = _decode_end()
        scheduler = SimpleNamespace(
            tree_cache="tree", disaggregation_mode=DisaggregationMode.DECODE
        )
        with patch.object(dram_offload_hooks, "_extension", return_value=extension):
            dram_offload_hooks._record_scheduler_state_for_paused_engine(
                MagicMock(), scheduler
            )
        extension.source.settle_offers.assert_called_once_with()
        extension.landing.finish_agreed_landings.assert_called_once_with()


class TestOffloadIsAnExtensionOfTheL2Controller(CustomTestCase):
    """The decode DRAM offload hangs off the cache's L2 controller, so the
    cache hooks reach every worker through it and a cache without it is left
    alone."""

    def test_cache_reset_first_lets_go_of_every_page_the_extension_holds(self):
        cache, _ = full_cache(host_capacity=32)
        calls = []
        upstream = MagicMock(side_effect=lambda c: calls.append("reset"))
        # Without the extension the reset is upstream's.
        dram_offload_hooks._reset_cache(upstream, cache)
        self.assertEqual(calls, ["reset"])
        prefill, decode = _prefill_end(), _decode_end()
        for extension, workers in (
            (prefill, (prefill.push, prefill.recall)),
            (decode, (decode.landing, decode.source)),
        ):
            calls.clear()
            for order, worker in enumerate(workers):
                worker.release_all.side_effect = lambda order=order: calls.append(order)
            cache.cache_controller.decode_dram_extension = extension
            dram_offload_hooks._reset_cache(upstream, cache)
            self.assertEqual(calls, [0, 1, "reset"])
        # A refusal (a peer may still read or write a page) stops the reset.
        decode.landing.release_all.side_effect = RuntimeError("pinned")
        with self.assertRaises(RuntimeError):
            dram_offload_hooks._reset_cache(upstream, cache)
        self.assertEqual(upstream.call_count, 3)

    def test_checkpoint_tells_the_pusher_which_decode_served_the_branch(self):
        cache, _ = full_cache(host_capacity=32)
        prefill = _prefill_end()
        cache.cache_controller.decode_dram_extension = prefill
        upstream = MagicMock(return_value="done")
        self.assertEqual(dram_offload_hooks._checkpoint(upstream, cache, "req"), "done")
        prefill.push.track_host_leaf.assert_called_once_with("req")


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestWire(CustomTestCase):
    def test_push_and_ack_round_trip(self):
        for msg in (
            VictimPush(
                prefill="ab12",
                seq=3,
                ack_endpoint="tcp://10.0.0.9:7000",
                tokens=[1, 2],
                blocks=[4, 5],
                uuid=9,
                address="10.0.0.1:9000",
            ),
            VictimAck(seq=3, stored=True),
            VictimAck(seq=4, stored=False),
        ):
            self.assertEqual(type(msg).from_frames(msg.to_frames()), msg)


class TestPrefillPusherExtra(PrefillPusherFixture, CustomTestCase):
    def test_declined_offer_retains_registration_pin_until_native_failed(self):
        sent = self.offer_once()
        self.replies[sent["seq"]] = False
        self.pusher.advance(serving=True)
        self.assertIn(sent["seq"], self.pusher._pushes)
        self.mgr.cancel_unposted_sources.assert_called_once_with(
            self.pusher._pushes[sent["seq"]].read_ids
        )
        self.cache.evict_host(32, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 8)
        self.host.transfer.complete("failed")
        self.pusher.advance(serving=True)
        self.assertNotIn(sent["seq"], self.pusher._pushes)
        self.assertEqual(self.pusher.stats["stored"], 0)
        self.cache.evict_host(32, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 0)

    def test_ack_timeout_does_not_release_pages_still_registered_with_native(self):
        sent = self.offer_once()
        with patch.object(prefill_dram_victim_pusher, "_ACK_TIMEOUT_S", -1):
            self.pusher.advance(serving=True)
        self.assertIn(sent["seq"], self.pusher._pushes)
        self.mgr.cancel_unposted_sources.assert_called_once_with(
            self.pusher._pushes[sent["seq"]].read_ids
        )
        self.cache.evict_host(32, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 8)
        self.host.transfer.complete("failed")
        self.pusher.advance(serving=True)
        self.assertNotIn(sent["seq"], self.pusher._pushes)

    def test_memory_release_refuses_while_a_push_is_in_flight(self):
        sent = self.offer_once()
        with self.assertRaisesRegex(RuntimeError, "not idle"):
            self.pusher.release_all()
        self.cache.evict_host(32, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 8)
        self.replies[sent["seq"]] = False
        self.host.transfer.complete("failed")
        self.pusher.advance(serving=False)
        self.pusher.release_all()
        self.assertEqual(len(self.pusher._routes), 0)

    def test_device_only_session_is_not_offered(self):
        c = list(range(300, 308))
        insert_tokens(self.cache, self.allocator, c)
        self.peers[3] = ("10.0.0.3", 5003)
        self.pusher.note_decode_of(pushed_req(room=3, tokens=c), recalled=False)
        for _ in range(3):
            self.pusher.advance(serving=True)
            self.host.transfer.complete("failed")
            seq = self.mgr.send_victim_push.call_args.kwargs["seq"]
            self.replies[seq] = False
        offered = [c.kwargs["tokens"] for c in self.mgr.send_victim_push.call_args_list]
        self.assertNotIn(c, offered)

    def test_no_offer_without_host_pressure(self):
        with patch.object(prefill_dram_victim_pusher, "_PUSH_FULL_FREE_TOKENS", 0):
            for _ in range(3):
                self.pusher.advance(serving=True)
        self.mgr.send_victim_push.assert_not_called()
        self.assertFalse(self.host.transfer.registrations)


class TestDecodeReceiverExtra(DecodeReceiverFixture, CustomTestCase):
    def test_read_that_cannot_start_is_answered_as_not_stored(self):
        self.host.transfer.read_error = RuntimeError("injected")
        self.round()
        self.assertEqual(self.receiver.stats["granted"], 1)
        self.assertFalse(self.receiver.has_host_landings())
        self.assertEqual(self.host.used, 0)
        self.assertFalse(self.answered())

    def test_cache_reset_refuses_while_a_landing_is_in_flight(self):
        self.granted()
        with self.assertRaisesRegex(RuntimeError, "not idle"):
            self.receiver.release_all()
        self.assertEqual(self.host.used, 8)
        self.host.transfer.complete("failed")
        self.round()
        self.receiver.release_all()
        self.assertEqual(self.host.used, 0)


class TestDecodeFlushWaitsForDeferredReleases(CustomTestCase):
    """A decode cache reset must wait for pages the transfer queue still owns."""

    def _scheduler(self, *, deferred: bool, mode=DisaggregationMode.DECODE):
        queue = SimpleNamespace(has_pending_deferred_releases=lambda: deferred)
        return SimpleNamespace(
            disaggregation_mode=mode, disagg_decode_transfer_queue=queue
        )

    def test_pinned_offers_keep_the_decode_non_idle_for_a_flush(self):
        upstream = MagicMock(return_value=True)
        scheduler = self._scheduler(deferred=True)
        self.assertFalse(dram_offload_hooks._is_fully_idle(upstream, scheduler))
        # Health checks only ask about running work, as upstream does.
        self.assertTrue(
            dram_offload_hooks._is_fully_idle(
                upstream, scheduler, for_health_check=True
            )
        )
        upstream.assert_called_with(
            scheduler, for_health_check=True, ignore_waiting=False
        )

    def test_released_pages_and_other_roles_defer_to_upstream(self):
        upstream = MagicMock(return_value=True)
        self.assertTrue(
            dram_offload_hooks._is_fully_idle(upstream, self._scheduler(deferred=False))
        )
        self.assertTrue(
            dram_offload_hooks._is_fully_idle(
                upstream,
                self._scheduler(deferred=True, mode=DisaggregationMode.NULL),
            )
        )
        upstream.return_value = False
        self.assertFalse(
            dram_offload_hooks._is_fully_idle(upstream, self._scheduler(deferred=False))
        )

    def test_scheduler_idle_check_is_wrapped(self):
        self.assertIn(
            (Scheduler, "is_fully_idle", dram_offload_hooks._is_fully_idle),
            dram_offload_hooks._patch_targets(),
        )


class TestRecallLandingReclaimsHostDuplicates(CustomTestCase):
    """A recall lands in the prefill's RAM; under write-through that RAM is
    full of copies of pages the device still holds, which host eviction
    never takes. The puller reclaims those copies for the landing."""

    def _write_through_cache(self):
        cache, allocator = full_cache(kv_size=64, host_capacity=16)
        cache.tree_core.is_write_back = cache.is_write_back = False
        tokens = list(range(100, 116))
        insert_tokens(cache, allocator, tokens)
        node = root_node(cache, 100)
        host = cache.cache_controller.host
        cache.tree_core.commit_backup(node.id, host.alloc(len(node.key)), {})
        # The write-through ack registers the duplicate in production.
        cache.tree_core._update_duplicate_tracking(node)
        return cache, host, tokens

    def test_host_only_eviction_frees_nothing_but_the_reclaim_does(self):
        cache, host, tokens = self._write_through_cache()
        self.assertEqual(host.available_size(), 0)
        self.assertEqual(cache.evict_host(8, FULL), 0)
        freed = radix_host_ops.reclaim_full_host_duplicates(cache, 8)
        self.assertGreaterEqual(freed, 8)
        self.assertGreaterEqual(host.available_size(), 8)
        # The device copy is untouched: the prompt still hits in HBM.
        self.assertEqual(device_hit(cache, tokens), 16)

    def test_a_duplicate_whose_children_are_on_device_is_taken(self):
        cache, host, tokens = self._write_through_cache()
        _, allocator = cache, cache.token_to_kv_pool_allocator
        insert_tokens(cache, allocator, tokens + [8] * 8)  # a device child
        self.assertGreaterEqual(
            radix_host_ops.reclaim_full_host_duplicates(cache, 8), 8
        )

    def test_a_duplicate_below_another_duplicate_is_taken_tip_first(self):
        # Write-through host prefixes stay closed under ancestors: the child's
        # copy goes first, the parent's only once no child has a host copy.
        cache, host, tokens = self._write_through_cache()
        _, allocator = cache, cache.token_to_kv_pool_allocator
        host.capacity += 8
        child_tokens = tokens + [8] * 8
        insert_tokens(cache, allocator, child_tokens)
        child = root_node(cache, 100).children[
            next(iter(root_node(cache, 100).children))
        ]
        cache.tree_core.commit_backup(child.id, host.alloc(len(child.key)), {})
        cache.tree_core._update_duplicate_tracking(child)
        self.assertEqual(host.available_size(), 0)
        freed = radix_host_ops.reclaim_full_host_duplicates(cache, 8)
        self.assertEqual(freed, 8)  # the child's copy, not the parent's
        parent = root_node(cache, 100)
        self.assertTrue(parent.backuped)
        self.assertFalse(child.backuped)
        self.assertEqual(
            radix_host_ops.reclaim_full_host_duplicates(cache, 16), 16
        )  # now the parent is a host tip and goes too

    def test_combined_demand_takes_the_child_then_the_parent_in_one_call(self):
        # A landing larger than the first eligible tip: the pass that takes the
        # child makes the parent eligible, and the same call must take it too
        # instead of leaving the recall to fail with enough reclaimable RAM.
        cache, host, tokens = self._write_through_cache()
        _, allocator = cache, cache.token_to_kv_pool_allocator
        host.capacity += 8
        child_tokens = tokens + [8] * 8
        insert_tokens(cache, allocator, child_tokens)
        child = root_node(cache, 100).children[
            next(iter(root_node(cache, 100).children))
        ]
        cache.tree_core.commit_backup(child.id, host.alloc(len(child.key)), {})
        cache.tree_core._update_duplicate_tracking(child)
        self.assertEqual(host.available_size(), 0)
        self.assertEqual(radix_host_ops.reclaim_full_host_duplicates(cache, 16), 24)
        self.assertGreaterEqual(host.available_size(), 16)
        self.assertFalse(root_node(cache, 100).backuped)
        self.assertFalse(child.backuped)

    def test_a_duplicate_with_a_host_only_child_is_left_alone(self):
        # Deleting its device leaf later would orphan the subtree below it.
        cache, host, tokens = self._write_through_cache()
        from array import array as _array

        from sglang.srt.mem_cache.radix_cache import RadixKey as _RadixKey

        host.capacity += 8
        radix_host_ops.insert_host_prefix(
            cache, _RadixKey(_array("q", tokens + [7] * 8)), host.alloc(8), 1
        )
        self.assertEqual(radix_host_ops.reclaim_full_host_duplicates(cache, 8), 0)

    def test_host_insert_hashes_pages_only_when_the_tree_keeps_hashes(self):
        # Hashes feed L3 storage and the cache linker only; computing them for
        # every recall loaded the native hash extension on every pull, which
        # rebuilt it each time on a host whose ranks share its build directory.
        cache, host, tokens = self._write_through_cache()
        from array import array as _array

        from sglang.srt.mem_cache.radix_cache import RadixKey as _RadixKey

        host.capacity += 16
        with patch.object(radix_host_ops, "get_hash_str") as hash_str:
            radix_host_ops.insert_host_prefix(
                cache, _RadixKey(_array("q", tokens + [7] * 8)), host.alloc(8), 1
            )
            hash_str.assert_not_called()
            cache.tree_core.enable_storage = True
            hash_str.return_value = ["h"] * 8
            radix_host_ops.insert_host_prefix(
                cache, _RadixKey(_array("q", tokens + [9] * 8)), host.alloc(8), 1
            )
            hash_str.assert_called_once()

    def test_reclaim_is_a_no_op_without_pressure(self):
        cache, host, _ = self._write_through_cache()
        self.assertEqual(radix_host_ops.reclaim_full_host_duplicates(cache, 0), 0)
        self.assertEqual(host.available_size(), 0)


class TestEvictionWalkSkipsDeletedLeaves(CustomTestCase):
    """A leaf the eviction walk deleted earlier in the same walk may be
    yielded again; the wrapper skips it instead of raising KeyError."""

    def test_missing_leaf_is_skipped_and_present_leaf_is_evicted(self):
        cache, allocator = full_cache(kv_size=32, host_capacity=32)
        insert_tokens(cache, allocator, list(range(100, 108)))
        node = root_node(cache, 100)
        upstream = MagicMock(return_value="evicted")
        self.assertEqual(
            dram_offload_hooks._evict_device_leaf(upstream, cache, node.id, {}),
            "evicted",
        )
        upstream.assert_called_once_with(cache, node.id, {})
        upstream.reset_mock()
        self.assertIsNone(
            dram_offload_hooks._evict_device_leaf(upstream, cache, 10**9, {})
        )
        upstream.assert_not_called()

    def _unbacked_parent_of_a_host_only_child(self):
        cache, allocator = full_cache(kv_size=32, host_capacity=32)
        tokens = list(range(100, 108))
        insert_tokens(cache, allocator, tokens)
        node = root_node(cache, 100)
        host = cache.cache_controller.host
        from array import array as _array

        from sglang.srt.mem_cache.radix_cache import RadixKey as _RadixKey

        # Core's host insert alone: insert_host_prefix would back the parent
        # up with the received pages, which is the shape this walk must still
        # handle when it arises otherwise (a reclaimed duplicate, a failed
        # backup).
        key = _RadixKey(_array("q", tokens + [7] * 8))
        cache.tree_core.insert_host(
            cache.tree_core.root_node.id,
            key,
            host.alloc(16),
            radix_host_ops._page_hashes(cache.tree_core, list(key.token_ids), 1),
        )
        self.assertFalse(node.backuped)
        return cache, node

    def test_unbacked_parent_of_a_host_only_child_stays_on_device_write_through(self):
        cache, node = self._unbacked_parent_of_a_host_only_child()
        cache.tree_core.is_write_back = cache.is_write_back = False
        upstream = MagicMock(return_value="evicted")
        self.assertIsNone(
            dram_offload_hooks._evict_device_leaf(upstream, cache, node.id, {})
        )
        upstream.assert_not_called()

    def test_unbacked_parent_of_a_host_only_child_is_backed_up_under_write_back(self):
        # write_back backs the node up before the demote (no orphan), so the
        # wrapper must let the step run: skipping it leaves every session's
        # leaf on the device after a recall landing and the walk frees nothing.
        cache, node = self._unbacked_parent_of_a_host_only_child()
        self.assertTrue(cache.is_write_back)
        upstream = MagicMock(return_value="backup")
        self.assertEqual(
            dram_offload_hooks._evict_device_leaf(upstream, cache, node.id, {}),
            "backup",
        )
        upstream.assert_called_once_with(cache, node.id, {})

    def test_walk_is_wrapped(self):
        self.assertIn(
            (
                UnifiedRadixCache,
                "_evict_device_leaf",
                dram_offload_hooks._evict_device_leaf,
            ),
            dram_offload_hooks._patch_targets(),
        )


class TestPrefillTailPushes(CustomTestCase):
    """A session whose prefix its decode holds is pushed without that prefix."""

    def setUp(self):
        self.cache, self.allocator = full_cache(host_capacity=32)
        self.host = self.cache.cache_controller.host
        self.mgr = push_channel(self.host)
        self.replies, self.missing = {}, set()
        self.mgr.victim_reply.side_effect = self.replies.get
        self.mgr.victim_prefix_missing.side_effect = lambda seq: seq in self.missing
        self.decode = ("10.0.0.1", 5001)
        self.mgr.decode_peer.side_effect = lambda room: self.decode
        self.pusher = prefill_dram_victim_pusher.PrefillDramVictimPusher(
            offload_context(cache=self.cache, channel=self.mgr)
        )
        self.a = list(range(100, 108))
        self.a2 = self.a + list(range(108, 112))
        insert_tokens(self.cache, self.allocator, self.a)
        self.pusher.note_decode_of(pushed_req(room=1, tokens=self.a), recalled=False)
        self.cache.evict(EvictParams(num_tokens=16))

    def _push(self):
        self.mgr.send_victim_push.reset_mock()
        self.pusher.advance(serving=True)
        self.mgr.send_victim_push.assert_called_once()
        return self.mgr.send_victim_push.call_args.kwargs

    def _settle(self, sent, *, stored, native="sent"):
        self.replies[sent["seq"]] = stored
        self.host.transfer.complete(native)
        self.pusher.retire_settled_pushes()
        self.assertFalse(self.pusher.has_pushes_in_flight())

    def _grow(self):
        """The session returns and grows by four tokens."""
        insert_tokens(self.cache, self.allocator, self.a2)
        self.pusher.note_decode_of(pushed_req(room=2, tokens=self.a2), recalled=False)
        self.cache.evict(EvictParams(num_tokens=16))

    def test_grown_session_is_pushed_without_the_prefix_its_decode_stored(self):
        first = self._push()
        self.assertEqual(first["first_page"], 0)
        self.assertEqual(len(first["blocks"]), 8)
        self._settle(first, stored=True)
        self._grow()
        sent = self._push()
        self.assertEqual(sent["first_page"], 8)
        self.assertEqual(sent["tokens"], self.a2)
        self.assertEqual(len(sent["blocks"]), 4)
        # Only the pushed pages are registered for the decode's read.
        self.assertIn(
            (sent["uuid"], sent["blocks"]), self.host.transfer.registrations.values()
        )
        self.assertEqual(self.pusher.stats["tail_pushes"], 1)
        self.assertEqual(self.pusher.stats["tail_pages_skipped"], 8)

    def test_prefix_the_decode_lost_is_forgotten_and_the_next_push_is_whole(self):
        self._settle(self._push(), stored=True)
        self._grow()
        sent = self._push()
        self.missing.add(sent["seq"])
        self._settle(sent, stored=False, native="failed")
        self.assertEqual(self.pusher.stats["prefix_missing"], 1)
        again = self._push()
        self.assertEqual(again["first_page"], 0)
        self.assertEqual(len(again["blocks"]), 12)

    def test_decode_that_leaves_a_tail_push_unanswered_gets_whole_pushes(self):
        """A decode from before tail pushes drops their tag; the prefill stops
        sending it tail pushes after the first one times out."""
        self._settle(self._push(), stored=True)
        self._grow()
        sent = self._push()
        self.assertEqual(sent["first_page"], 8)
        self.host.transfer.complete("failed")
        with patch.object(
            prefill_dram_victim_pusher.time,
            "monotonic",
            return_value=self.pusher._pushes[sent["seq"]].sent_at
            + prefill_dram_victim_pusher._ACK_TIMEOUT_S
            + 1,
        ):
            self.pusher.retire_settled_pushes()
        self.assertIn(self.decode, self.pusher._no_tail_pushes)
        leaf = root_node(self.cache, self.a[0])
        while leaf.children:
            leaf = next(iter(leaf.children.values()))
        self.assertEqual(self.pusher._held_prefix_pages(leaf, self.decode, 12), 0)


class TestDecodeTailLandings(DecodeReceiverFixture, CustomTestCase):
    """A tail push is read without the prefix the decode holds."""

    def _land_whole(self):
        self.granted()
        self.host.transfer.complete("received")
        self.round()
        self.assertTrue(self.answered())
        self.assertEqual(host_hit(self.cache, self.c), 8)
        self.mgr.send_victim_ack.reset_mock()
        self.host.transfer.reads.clear()
        self.host.transfer.results.clear()

    def _tail(self, tokens, *, first_page, seq=2):
        key = ("ab12", seq)
        self.pushes[key] = VictimTailPush(
            prefill="ab12",
            seq=seq,
            ack_endpoint="tcp://p",
            tokens=tokens,
            blocks=list(range(20, 20 + len(tokens) - first_page)),
            uuid=11,
            address="producer:9000",
            first_page=first_page,
        )
        return key

    def test_tail_is_read_alone_and_inserted_on_the_prefix_it_holds(self):
        self._land_whole()
        used = self.host.used
        c2 = self.c + [308, 309, 310, 311]
        self._tail(c2, first_page=8)
        self.round()
        (read,) = self.host.transfer.reads.values()
        self.assertEqual(read["remote_block_ids"], [20, 21, 22, 23])
        self.assertEqual(len(read["local_block_ids"]), 4)
        self.assertEqual(self.host.used, used + 4)
        self.host.transfer.complete("received")
        self.round()
        self.assertTrue(self.answered())
        self.assertEqual(host_hit(self.cache, c2), 12)
        self.assertEqual(self.receiver.stats["reused_tokens"], 8)
        self.assertEqual(self.receiver.stats["landed_tokens"], 8 + 4)
        self.assertEqual(self.host.used, used + 4)

    def test_prefix_that_ends_inside_a_held_node_is_split_and_reused(self):
        self._land_whole()
        d = self.c[:5] + [400, 401, 402]
        self._tail(d, first_page=5)
        self.round()
        (read,) = self.host.transfer.reads.values()
        self.assertEqual(len(read["remote_block_ids"]), 3)
        self.host.transfer.complete("received")
        self.round()
        self.assertTrue(self.answered())
        self.assertEqual(host_hit(self.cache, d), 8)
        self.assertEqual(host_hit(self.cache, self.c), 8)

    def test_prefix_the_decode_does_not_hold_declines_without_a_read(self):
        self.pushes.clear()
        self._tail(list(range(500, 512)), first_page=8)
        self.round()
        self.assertFalse(self.host.transfer.reads)
        self.assertFalse(self.receiver.has_host_landings())
        self.mgr.send_victim_ack.assert_called_once()
        ack = self.mgr.send_victim_ack.call_args.kwargs
        self.assertEqual((ack["stored"], ack["prefix_missing"]), (False, True))
        self.assertEqual(self.receiver.stats["prefix_missing"], 1)


class TestTailPushWire(CustomTestCase):
    def test_tail_push_and_ack_round_trip_and_defaults_stay_off_the_wire(self):
        tail = VictimTailPush(
            prefill="ab12",
            seq=3,
            ack_endpoint="tcp://10.0.0.9:7000",
            tokens=[1, 2, 3],
            blocks=[5],
            uuid=9,
            first_page=2,
        )
        self.assertEqual(VictimTailPush.from_frames(tail.to_frames()), tail)
        ack = VictimAck(seq=3, stored=False, prefix_missing=True)
        self.assertEqual(VictimAck.from_frames(ack.to_frames()), ack)
        # Peers from before these fields decode what they are sent today.
        self.assertNotIn(
            b"prefix_missing", VictimAck(seq=3, stored=True).to_frames()[1]
        )
        whole = VictimPush(
            prefill="ab12", seq=3, ack_endpoint="e", tokens=[1], blocks=[5]
        )
        self.assertNotIn(b"first_page", whole.to_frames()[1])

    def test_tail_push_without_a_left_out_prefix_is_refused(self):
        with self.assertRaises(Exception):
            VictimTailPush(
                prefill="ab12", seq=3, ack_endpoint="e", tokens=[1], blocks=[5]
            )


class TestDecodeHotPathAndMultiDecodeSafety(CustomTestCase):
    """Unit tests for Commit 1 decode hot-path optimizations and multi-Decode
    victim-push consistency."""

    def test_victim_receiver_default_cadence_is_64(self):
        from sglang_tpu.disaggregation.decode_dram_offload import (
            decode_dram_victim_receiver as receiver_mod,
        )

        self.assertEqual(receiver_mod._CADENCE, 64)

    def test_receiver_lockstep_all_skips_all_gather_during_stagger_and_expires(self):
        """When any decode rank has no pending push (PP stagger), lockstep.all
        short-circuits before common_to_all_ranks while still expiring orphaned
        local pushes once both round and wall-clock limits pass."""
        from sglang_tpu.disaggregation.decode_dram_offload import (
            decode_dram_victim_receiver as receiver_mod,
        )
        from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
            DramOffloadWorkerContext,
            RankLockstep,
        )

        cache, _alloc = full_cache(kv_size=16, host_capacity=16)
        now = [100.0]
        push = VictimPush(
            prefill="ns-stagger",
            seq=1,
            ack_endpoint="tcp://10.0.0.1:8000",
            tokens=[1, 2, 3, 4],
            blocks=[0, 1, 2, 3],
            uuid=55,
            address="10.0.0.1:7001",
        )
        pushes = {("ns-stagger", 1): push}
        ch = MagicMock()
        ch.has_draft_swa = False
        ch.received_pushes.side_effect = lambda: dict(pushes)
        ch.take_push.side_effect = lambda k: pushes.pop(k, None)
        ch.precomputed_push_manifest.return_value = None

        all_ready = [False]
        gather_calls = []

        class _StaggeredAllLockstep(RankLockstep):
            def all(self, flag):
                return bool(flag) and all_ready[0]

            def common_to_all_ranks(self, keys):
                gather_calls.append(list(keys))
                return list(keys)

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=cache.cache_controller.host,
            page_size=1,
            channel=ch,
            lockstep=_StaggeredAllLockstep(None),
        )
        receiver = receiver_mod.DecodeDramVictimReceiver(
            ctx, unagreed_timeout_s=15.0, monotonic=lambda: now[0]
        )

        # Advance past _MAX_UNAGREED_ROUNDS while wall-clock elapsed < timeout.
        for _ in range(receiver_mod._MAX_UNAGREED_ROUNDS + 2):
            now[0] += 0.5
            for _ in range(receiver_mod._CADENCE):
                receiver.advance()
        self.assertEqual(gather_calls, [])
        self.assertEqual(receiver.stats["dropped"], 0)
        self.assertIn(("ns-stagger", 1), pushes)

        # Advance past unagreed_timeout_s: orphaned push expires without all_gather.
        now[0] += 20.0
        for _ in range(receiver_mod._CADENCE):
            receiver.advance()
        self.assertEqual(gather_calls, [])
        self.assertEqual(receiver.stats["dropped"], 1)
        self.assertNotIn(("ns-stagger", 1), pushes)

    def test_receiver_consumes_listener_precomputed_push_manifest_without_rehashing(
        self,
    ):
        """DramOffloadChannel precomputes push_manifest on the listener path for
        both VICTIM_PUSH and VICTIM_TAIL_PUSH so DecodeDramVictimReceiver does
        zero blake2b hashing on the scheduler main thread."""
        import threading

        from sglang_tpu.disaggregation.decode_dram_offload import (
            decode_dram_victim_receiver as receiver_mod,
        )
        from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
            DramOffloadWorkerContext,
            RankLockstep,
        )
        from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
            DramOffloadChannel,
        )

        fake_mgr = SimpleNamespace(
            _state_lock=threading.RLock(),
            _status_lock=threading.Lock(),
            _prefill=None,
            _aborted=set(),
            request_status={},
            local_ip="10.0.0.2",
            rank_port=31000,
            attn_tp_rank=0,
            bootstrap_timeout=300.0,
            _monotonic=lambda: 0.0,
            _room_of=lambda _rid: None,
            _is_room_transfer=lambda _rid, _room: False,
            _send_multipart_locked=MagicMock(),
        )
        channel = DramOffloadChannel(fake_mgr)
        cache, _alloc = full_cache(kv_size=16, host_capacity=16)
        channel.bind_host_pools(cache.cache_controller.host)

        whole = VictimPush(
            prefill="ns-pre",
            seq=1,
            ack_endpoint="tcp://10.0.0.1:8000",
            tokens=[10, 11, 12, 13],
            blocks=[0, 1, 2, 3],
            uuid=71,
            address="10.0.0.1:7001",
        )
        tail = VictimTailPush(
            prefill="ns-pre",
            seq=2,
            ack_endpoint="tcp://10.0.0.1:8000",
            tokens=[10, 11, 12, 13, 14, 15],
            blocks=[4, 5],
            uuid=72,
            address="10.0.0.1:7001",
            first_page=4,
        )
        # Listener thread ingests both messages before scheduler advance().
        channel._on_victim_push(whole.to_frames())
        channel._on_victim_tail_push(tail.to_frames())
        self.assertIsInstance(channel.precomputed_push_manifest(("ns-pre", 1)), tuple)
        self.assertIsInstance(channel.precomputed_push_manifest(("ns-pre", 2)), tuple)

        ctx = DramOffloadWorkerContext(
            cache=cache,
            host_pool=cache.cache_controller.host,
            page_size=1,
            channel=channel,
            lockstep=RankLockstep(None),
        )
        receiver = receiver_mod.DecodeDramVictimReceiver(ctx)
        with patch.object(
            receiver_mod,
            "push_manifest",
            side_effect=AssertionError("scheduler must not compute blake2b"),
        ):
            # Round 1 admits at most 1 agreed push per landing cadence step.
            for _ in range(receiver_mod._CADENCE):
                receiver.advance()
            self.assertEqual(
                receiver.stats["granted"] + receiver.stats["prefix_missing"], 1
            )
            # Round 2 admits the second agreed push without rehashing.
            for _ in range(receiver_mod._CADENCE):
                receiver.advance()

        self.assertEqual(receiver.stats["granted"], 1)
        self.assertEqual(receiver.stats["prefix_missing"], 1)
        self.assertIsNone(channel.precomputed_push_manifest(("ns-pre", 1)))
        self.assertIsNone(channel.precomputed_push_manifest(("ns-pre", 2)))

    def test_pp_victim_pusher_multi_decode_route_guard(self):
        """PP0 broadcasts the chosen leaf's route room token to downstream PP
        stages:
        - Same Decode instance with per-rank decode ports matches across PP0/PP1
          and proceeds to send VICTIM_PUSH.
        - Multi-Decode peer switch where PP0 updated to Decode B (room 202)
          while PP1 still holds Decode A (room 101) rejects in
          _find_host_leaf_by_manifest and aborts push_prep with zero
          registrations and zero VICTIM_PUSH messages."""
        import queue as _queue
        import threading

        from sglang_tpu.disaggregation.decode_dram_offload.pp_lockstep import (
            PPRankLockstep,
        )
        from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
            DramOffloadWorkerContext,
            push_manifest,
        )

        class _PipePPGroup:
            def __init__(self, pp_size: int) -> None:
                self._queues = [[None for _ in range(pp_size)] for _ in range(pp_size)]
                for src in range(pp_size - 1):
                    self._queues[src][src + 1] = _queue.Queue()

            def for_rank(self, rank: int):
                parent = self

                class _View:
                    def send_object(self, obj, dst, async_send=False, tag=0):
                        parent._queues[rank][dst].put(obj)
                        return [SimpleNamespace(wait=lambda: None)]

                    def recv_object(self, src, tag=0):
                        return parent._queues[src][rank].get(timeout=5.0)

                return _View()

        class _FakeUplink:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._peers = {}

            def view(self, rank: int):
                parent = self

                class _View:
                    def report(self, key, values):
                        if rank > 0:
                            with parent._lock:
                                parent._peers.setdefault(rank, {})[key] = list(values)

                    def clear_report(self, key):
                        with parent._lock:
                            if rank == 0:
                                for entries in parent._peers.values():
                                    entries.pop(key, None)
                            else:
                                parent._peers.get(rank, {}).pop(key, None)

                    def collect_peers(self, key):
                        with parent._lock:
                            return [parent._peers.get(1, {}).get(key)]

                return _View()

        def _build_pair(peer_for_room_pp0, peer_for_room_pp1):
            shared = _PipePPGroup(2)
            uplink = _FakeUplink()
            ls0 = PPRankLockstep(
                pp_group=shared.for_rank(0),
                pp_rank=0,
                pp_size=2,
                uplink=uplink.view(0),
            )
            ls1 = PPRankLockstep(
                pp_group=shared.for_rank(1),
                pp_rank=1,
                pp_size=2,
                uplink=uplink.view(1),
            )
            sent_pushes = []
            reg_calls = []

            def _make_stage(rank: int, ls: PPRankLockstep, peer_map: dict):
                cache, allocator = full_cache(kv_size=16, host_capacity=16)
                tokens = [10, 11, 12, 13]
                insert_tokens(cache, allocator, tokens)
                cache.evict(EvictParams(num_tokens=len(tokens)))
                ch = SimpleNamespace(
                    has_draft_swa=False,
                    decode_peer=lambda room: peer_map.get(room),
                    export_host_metadata=lambda pages, **kw: [b"" for _ in pages],
                    register_host_read=lambda *a, **kw: (reg_calls.append(rank), True)[
                        1
                    ],
                    send_victim_push=lambda **kw: (
                        sent_pushes.append((rank, kw["decode"])),
                        True,
                    )[1],
                    drain_host_reads=lambda: None,
                    victim_reply=lambda seq: True,
                    victim_prefix_missing=lambda seq: False,
                    cancel_unposted_sources=lambda rids: None,
                    poll_host_reads=lambda rids: True,
                    forget_host_reads=lambda rids: None,
                    forget_victim=lambda seq: None,
                )
                ctx = DramOffloadWorkerContext(
                    cache=cache,
                    host_pool=cache.cache_controller.host,
                    page_size=1,
                    channel=ch,
                    lockstep=ls,
                )
                pusher = prefill_dram_victim_pusher.PrefillDramVictimPusher(ctx)
                pusher._under_host_pressure = lambda: True
                return pusher, ls, tokens

            stages = [None, None]

            def _init_rank(idx, ls, peer_map):
                stages[idx] = _make_stage(idx, ls, peer_map)

            t0 = threading.Thread(target=_init_rank, args=(0, ls0, peer_for_room_pp0))
            t1 = threading.Thread(target=_init_rank, args=(1, ls1, peer_for_room_pp1))
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
            return stages[0], stages[1], reg_calls, sent_pushes

        # Case A: Same Decode instance with per-rank decode ports (31000 vs 31006).
        (p0, ls0, tokens), (p1, ls1, _), reg_a, sent_a = _build_pair(
            {101: ("10.0.0.10", 31000)},
            {101: ("10.0.0.10", 31006)},
        )
        p0.note_decode_of(pushed_req(room=101, tokens=tokens), recalled=False)
        p1.note_decode_of(pushed_req(room=101, tokens=tokens), recalled=False)
        for step in range(3):
            if step > 0:
                p0._under_host_pressure = lambda: False
                p1._under_host_pressure = lambda: False
            t0 = threading.Thread(
                target=lambda: (ls0.begin_step(), p0.advance(serving=True))
            )
            t1 = threading.Thread(
                target=lambda: (ls1.begin_step(), p1.advance(serving=True))
            )
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
        self.assertEqual(
            sorted(sent_a),
            [(0, ("10.0.0.10", 31000)), (1, ("10.0.0.10", 31006))],
        )
        self.assertEqual(p0.stats["stored"], 1)
        self.assertEqual(p1.stats["stored"], 1)

        # Case B: Multi-Decode mismatch — PP0 switched to Decode B (room 202),
        # while PP1 still routes the same leaf to Decode A (room 101).
        (p0, ls0, tokens), (p1, ls1, _), reg_b, sent_b = _build_pair(
            {101: ("10.0.0.10", 31000), 202: ("10.0.0.20", 31000)},
            {101: ("10.0.0.10", 31006)},
        )
        p0.note_decode_of(pushed_req(room=101, tokens=tokens), recalled=False)
        p1.note_decode_of(pushed_req(room=101, tokens=tokens), recalled=False)
        # Session switches to Decode B on PP0 only (e.g., PP1 missed/dropped room 202).
        p0.note_decode_of(pushed_req(room=202, tokens=tokens), recalled=False)

        # Direct _find_host_leaf_by_manifest check rejects mismatched route token.
        fp = push_manifest(tokens, None, None)
        self.assertIsNone(
            p1._find_host_leaf_by_manifest(
                fp,
                len(tokens),
                len(tokens),
                0,
                prefill_dram_victim_pusher._route_room_token(202),
            )
        )
        self.assertIsNotNone(
            p1._find_host_leaf_by_manifest(
                fp,
                len(tokens),
                len(tokens),
                0,
                prefill_dram_victim_pusher._route_room_token(101),
            )
        )

        # Full PP push_prep aborts before any registration or VICTIM_PUSH send.
        for step in range(3):
            if step > 0:
                p0._under_host_pressure = lambda: False
                p1._under_host_pressure = lambda: False
            t0 = threading.Thread(
                target=lambda: (ls0.begin_step(), p0.advance(serving=True))
            )
            t1 = threading.Thread(
                target=lambda: (ls1.begin_step(), p1.advance(serving=True))
            )
            t0.start()
            t1.start()
            t0.join(timeout=5.0)
            t1.join(timeout=5.0)
        self.assertEqual(reg_b, [])
        self.assertEqual(sent_b, [])
        self.assertEqual(p0.stats["declined"], 1)
        self.assertEqual(p1.stats["declined"], 1)

    def test_offload_watermark_and_cadence_env_overrides(self):
        from sglang_tpu.disaggregation.decode_dram_offload import (
            decode_dram_victim_receiver as receiver_mod,
        )
        from sglang_tpu.envs import envs as tpu_envs

        self.assertEqual(
            prefill_dram_victim_pusher._push_full_free_tokens(),
            prefill_dram_victim_pusher._PUSH_FULL_FREE_TOKENS,
        )
        self.assertEqual(
            prefill_dram_victim_pusher._push_swa_free_windows(),
            prefill_dram_victim_pusher._PUSH_SWA_FREE_WINDOWS,
        )
        self.assertEqual(
            prefill_dram_victim_pusher._max_inflight(),
            prefill_dram_victim_pusher.MAX_INFLIGHT,
        )
        self.assertEqual(receiver_mod._landing_cadence(), receiver_mod._CADENCE)
        self.assertEqual(
            receiver_mod._max_inflight(), prefill_dram_victim_pusher.MAX_INFLIGHT
        )

        with (
            tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS.override(1_048_576),
            tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PUSH_SWA_FREE_WINDOWS.override(32),
            tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT.override(8),
            tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE.override(16),
        ):
            self.assertEqual(
                prefill_dram_victim_pusher._push_full_free_tokens(), 1_048_576
            )
            self.assertEqual(prefill_dram_victim_pusher._push_swa_free_windows(), 32)
            self.assertEqual(prefill_dram_victim_pusher._max_inflight(), 8)
            self.assertEqual(receiver_mod._landing_cadence(), 16)
            self.assertEqual(receiver_mod._max_inflight(), 8)


if __name__ == "__main__":
    unittest.main()
