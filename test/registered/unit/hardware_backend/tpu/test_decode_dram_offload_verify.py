"""Unit tests for the verification log of the offload to decode DRAM
(decode_dram_offload/verify_log.py, SGLANG_DRAM_OFFLOAD_VERIFY_LOG).

The log classifies every FULL host copy the prefill's tree drops (stored on a
decode, push in flight, never pushed and why, or still on the device), times
each push and recall, and counts what the decode's pool evicts. It reads the
tree and the workers and changes neither. Real full-attention unified trees
with the fixtures' fake host pools, transfers and channels.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.disaggregation.decode_dram_offload import (
    dram_offload_hooks,
    prefill_dram_victim_pusher,
    verify_log,
)
from sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks import (
    DecodeDramOffloadExtension,
    PrefillDramOffloadExtension,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_prefix_puller import (
    PrefillDramPrefixPuller,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import PrefixRegistration
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    FULL,
    ROOM,
    DecodeReceiverFixture,
    PrefillPusherFixture,
    full_cache,
    host_hit,
    insert_tokens,
    offload_context,
    recall_channel,
    root_node,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SWITCH = tpu_envs.SGLANG_DRAM_OFFLOAD_VERIFY_LOG


class Clock:
    """A clock the test moves."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def lines(logged):
    """The ``[dram-offload]`` lines of an assertLogs context, as
    {kind: [fields]} with each line's ``key=value`` pairs as a dict."""
    out = {}
    for record in logged.records:
        text = record.getMessage()
        if not text.startswith("[dram-offload] "):
            continue
        kind, *pairs = text.split()[1:]
        out.setdefault(kind, []).append(
            dict(pair.split("=", 1) for pair in pairs if "=" in pair)
        )
    return out


class TestSwitch(CustomTestCase):
    def test_log_exists_only_with_the_switch_on_and_only_on_rank_zero(self):
        rank = MagicMock(return_value=0)
        self.assertIsNone(verify_log.create(rank=rank))
        # With the switch off, the rank is not even read.
        rank.assert_not_called()
        with SWITCH.override(True):
            self.assertIsNotNone(verify_log.create(rank=lambda: 0))
            self.assertIsNone(verify_log.create(rank=lambda: 3))

    def test_workers_without_a_log_are_built_as_before(self):
        cache, _ = full_cache(host_capacity=32)
        ctx = offload_context(cache=cache, channel=MagicMock())
        self.assertIsNone(ctx.verify)


class TestClassifyHostDrop(CustomTestCase):
    def test_classes_are_tested_in_order_of_what_they_prove(self):
        classify = verify_log.classify_host_drop
        # A copy the device still holds is no loss, whatever else is known.
        self.assertEqual(
            classify(device_stays=True, held_to_end=True),
            (verify_log.DEVICE_RESIDENT, ""),
        )
        self.assertEqual(
            classify(device_stays=False, held_to_end=True, push_in_flight=True),
            (verify_log.STORED_ON_DECODE, ""),
        )
        self.assertEqual(
            classify(device_stays=False, push_in_flight=True, route_known=True),
            (verify_log.PUSH_IN_FLIGHT, ""),
        )

    def test_never_pushed_names_the_first_reason_that_applies(self):
        def reason(**facts):
            klass, why = verify_log.classify_host_drop(device_stays=False, **facts)
            self.assertEqual(klass, verify_log.NEVER_PUSHED)
            return why

        self.assertEqual(reason(), "no_route")
        self.assertEqual(reason(pushed_at_this_length=True), "no_route")
        self.assertEqual(
            reason(route_known=True, pushed_at_this_length=True, path_in_host=False),
            "declined",
        )
        self.assertEqual(
            reason(route_known=True, path_in_host=False, window_in_host=False),
            "path_not_in_host",
        )
        self.assertEqual(
            reason(route_known=True, window_in_host=False), "window_not_in_host"
        )
        for skip in (
            verify_log.SKIP_NOT_SERVING,
            verify_log.SKIP_INFLIGHT_CAP,
            verify_log.SKIP_NO_PRESSURE,
            verify_log.SKIP_RANK_DISAGREED,
        ):
            self.assertEqual(reason(route_known=True, last_skip=skip), skip)
        self.assertEqual(reason(route_known=True), "not_selected")
        self.assertEqual(reason(route_known=True, last_skip="other"), "not_selected")

    def test_counters_keep_losses_apart_from_copies_the_device_holds(self):
        log = verify_log.DramOffloadVerifyLog()
        log.count_host_drop(verify_log.DEVICE_RESIDENT, "", 4)
        log.count_host_drop(verify_log.STORED_ON_DECODE, "", 8, victim_marked=True)
        log.count_host_drop(verify_log.NEVER_PUSHED, "inflight_cap", 16)
        with log.evicting_for(verify_log.CAUSE_LANDING):
            log.count_host_drop(verify_log.NEVER_PUSHED, "no_route", 2)
        self.assertEqual(
            dict(log.evict),
            {
                "device_resident_tokens": 4,
                "device_resident_nodes": 1,
                "stored_on_decode_tokens": 8,
                "stored_on_decode_nodes": 1,
                "lost_victim_marked_tokens": 8,
                "lost_victim_marked_nodes": 1,
                "never_pushed_tokens": 18,
                "never_pushed_nodes": 2,
                "never_pushed_inflight_cap_tokens": 16,
                "never_pushed_inflight_cap_nodes": 1,
                "never_pushed_no_route_tokens": 2,
                "never_pushed_no_route_nodes": 1,
                "lost_for_landing_tokens": 2,
                "lost_for_landing_nodes": 1,
                "lost_tokens": 26,
                "lost_nodes": 3,
            },
        )
        self.assertEqual(log.evict_cause, verify_log.CAUSE_OWN)


class TestPushDeclineReason(CustomTestCase):
    def test_agreed_outcomes_come_before_this_ranks_own_view(self):
        def reason(**kwargs):
            facts = dict(
                prefix_missing=False,
                no_reply=False,
                sent=True,
                local_reply=True,
                local_read_ok=True,
            )
            facts.update(kwargs)
            return verify_log.push_decline_reason(**facts)

        self.assertEqual(reason(prefix_missing=True, no_reply=True), "prefix_missing")
        self.assertEqual(reason(no_reply=True, sent=False), "no_reply")
        self.assertEqual(reason(sent=False, local_reply=False), "not_sent")
        self.assertEqual(
            reason(local_reply=False, local_read_ok=False), "decode_declined"
        )
        self.assertEqual(reason(local_read_ok=False), "read_failed")
        # This rank stored its share; another rank made the push a decline.
        self.assertEqual(reason(), "other_rank")


class PrefillVerifyFixture(PrefillPusherFixture):
    """The pusher fixture with a verification log on its tree and its pusher:
    sessions ``a`` and ``b`` are host-only, each routed to a decode."""

    def setUp(self):
        super().setUp()
        self.clock = Clock()
        self.log = verify_log.DramOffloadVerifyLog(clock=self.clock)
        self.pusher._verify = self.log
        dram_offload_hooks._watch_evictions(
            self.cache,
            PrefillDramOffloadExtension(recall=MagicMock(), push=self.pusher),
            self.log,
        )

    def store(self, sent):
        self.replies[sent["seq"]] = True
        self.host.transfer.complete("sent")
        self.pusher.retire_settled_pushes()
        self.assertEqual(self.pusher.stats["stored"], 1)


class TestPrefillHostDropsAreClassified(PrefillVerifyFixture, CustomTestCase):
    def test_stored_copy_is_told_from_a_copy_never_pushed(self):
        self.store(self.offer_once())
        # The stored session goes first; the other one was never offered.
        self.cache.evict_host(16, FULL)
        self.assertEqual(host_hit(self.cache, self.a), 0)
        self.assertEqual(host_hit(self.cache, self.b), 0)
        evict = self.log.evict
        self.assertEqual(evict["stored_on_decode_tokens"], 8)
        self.assertEqual(evict["lost_victim_marked_tokens"], 8)
        self.assertEqual(evict["never_pushed_tokens"], 8)
        self.assertEqual(evict["never_pushed_not_selected_tokens"], 8)
        self.assertEqual(evict["lost_tokens"], 16)
        self.assertEqual(evict["device_resident_tokens"], 0)

    def test_declined_copy_is_counted_as_declined(self):
        sent = self.offer_once()
        self.replies[sent["seq"]] = False
        self.host.transfer.complete("failed")
        self.pusher.retire_settled_pushes()
        self.cache.evict_host(16, FULL)
        evict = self.log.evict
        self.assertEqual(evict["never_pushed_declined_tokens"], 8)
        self.assertEqual(evict["never_pushed_not_selected_tokens"], 8)
        self.assertEqual(evict["stored_on_decode_tokens"], 0)

    def test_copy_dropped_while_the_pusher_was_at_its_cap_says_so(self):
        with patch.object(prefill_dram_victim_pusher, "MAX_INFLIGHT", 0):
            self.pusher.advance(serving=True)
        self.mgr.send_victim_push.assert_not_called()
        self.cache.evict_host(16, FULL)
        self.assertEqual(self.log.evict["never_pushed_inflight_cap_tokens"], 16)
        self.assertEqual(self.log.skips["step_inflight_cap"], 1)

    def test_copy_of_a_session_without_a_decode_has_no_route(self):
        c = list(range(300, 308))
        insert_tokens(self.cache, self.allocator, c)
        self.cache.evict(EvictParams(num_tokens=8))
        self.assertEqual(host_hit(self.cache, c), 8)
        self.cache.evict_host(24, FULL)
        self.assertEqual(self.log.evict["never_pushed_no_route_tokens"], 8)
        self.assertEqual(self.log.evict["lost_tokens"], 24)

    def test_host_copy_reclaimed_from_a_device_node_is_not_a_loss(self):
        """Under write-back, host pressure first takes host copies of nodes
        the device still holds."""
        tokens = list(range(400, 404))
        insert_tokens(self.cache, self.allocator, tokens)
        node = root_node(self.cache, tokens[0])
        self.cache.tree_core.commit_backup(node.id, self.host.alloc(4), {})
        self.cache.tree_core._update_duplicate_tracking(node)
        self.cache.evict_host(4, FULL)
        self.assertIsNotNone(node.component_data[FULL].value)
        self.assertIsNone(node.component_data[FULL].host_value)
        self.assertEqual(self.log.evict["device_resident_tokens"], 4)
        self.assertEqual(self.log.evict["lost_tokens"], 0)

    def test_classification_changes_no_eviction(self):
        """The same evictions with and without the log."""
        other, allocator = full_cache(host_capacity=32)
        for tokens in (self.a, self.b):
            insert_tokens(other, allocator, tokens)
        other.evict(EvictParams(num_tokens=16))
        for cache in (self.cache, other):
            self.assertEqual(cache.evict_host(8, FULL), 8)
        self.assertEqual(
            self.host.available_size(), other.cache_controller.host.available_size()
        )

    def test_a_failing_classifier_never_reaches_the_eviction(self):
        self.pusher.host_drop_facts = MagicMock(side_effect=RuntimeError("boom"))
        with self.assertLogs(verify_log.logger, level="ERROR"):
            self.assertEqual(self.cache.evict_host(8, FULL), 8)

    def test_device_evictions_are_counted_with_what_a_decode_holds(self):
        c = list(range(300, 308))
        insert_tokens(self.cache, self.allocator, c)
        self.cache.evict(EvictParams(num_tokens=8))
        self.assertEqual(self.log.evict["device_demoted_tokens"], 8)
        self.assertEqual(self.log.evict["device_demoted_held_tokens"], 0)


class TestPushLines(PrefillVerifyFixture, CustomTestCase):
    def test_stored_push_logs_its_start_its_end_and_its_seconds(self):
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            sent = self.offer_once()
            self.clock.now += 2.0
            self.replies[sent["seq"]] = True
            self.pusher.retire_settled_pushes()
            self.clock.now += 3.0
            self.host.transfer.complete("sent")
            self.pusher.retire_settled_pushes()
        out = lines(logged)
        (start,) = out["push-start"]
        self.assertEqual(
            start,
            {
                "seq": str(sent["seq"]),
                "kind": "whole",
                "path_tokens": "8",
                "pushed_tokens": "8",
                "skipped_tokens": "0",
                "swa_tokens": "0",
                "inflight": "1",
            },
        )
        (done,) = out["push-done"]
        self.assertEqual(
            (done["outcome"], done["reason"], done["kind"]),
            ("stored", "stored", "whole"),
        )
        self.assertEqual(
            (done["reply_s"], done["release_s"], done["total_s"]),
            ("2.000", "3.000", "5.000"),
        )

    def test_declined_push_names_its_reason(self):
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            sent = self.offer_once()
            self.replies[sent["seq"]] = False
            self.host.transfer.complete("failed")
            self.pusher.retire_settled_pushes()
        (done,) = lines(logged)["push-done"]
        self.assertEqual(
            (done["outcome"], done["reason"]), ("declined", "decode_declined")
        )

    def test_push_that_was_never_sent_says_so(self):
        self.mgr.export_host_metadata.side_effect = RuntimeError("unsealed source")
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            self.pusher.advance(serving=True)
            self.pusher.retire_settled_pushes()
        (done,) = lines(logged)["push-done"]
        self.assertEqual((done["outcome"], done["reason"]), ("declined", "not_sent"))

    def test_selection_counts_the_leaves_it_passes_over(self):
        self.offer_once()
        # Second step: one leaf is in flight, the other is picked.
        self.pusher.advance(serving=True)
        self.pusher.advance(serving=False)
        skips = self.log.skips
        self.assertEqual(skips["steps"], 3)
        self.assertEqual(skips["step_not_serving"], 1)
        self.assertEqual(skips["candidate_push_in_flight"], 1)

    def test_life_of_a_stored_copy_ends_at_its_eviction_or_its_next_use(self):
        self.store(self.offer_once())
        self.clock.now += 45.0
        self.cache.evict_host(8, FULL)
        life = self.log.copy_life
        self.assertEqual((life["evicted_n"], life["evicted_sum_s"]), (1, 45))
        self.assertEqual(life["evicted_lt60s"], 1)
        self.assertEqual(self.log.marked_copies(), 0)

    def test_gauge_reports_what_a_decode_also_holds(self):
        self.store(self.offer_once())
        gauge = self.pusher._gauge()
        self.assertEqual(gauge["held_by_decode_host_tokens"], 8)
        self.assertEqual(gauge["victim_marked_host_tokens"], 8)
        self.assertEqual(gauge["host_used_tokens"], 16)
        self.assertEqual(gauge["marked_copies"], 1)
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            self.clock.now += 1000.0
            self.pusher.advance(serving=False)
        (line,) = lines(logged)["gauge"]
        self.assertEqual(line["role"], "prefill")
        self.assertEqual(line["held_by_decode_host_tokens"], "8")


class TestRecallLines(CustomTestCase):
    def _puller(self, mgr, *, host_capacity=32):
        cache, allocator = full_cache(kv_size=64, host_capacity=host_capacity)
        cache.tree_core.is_write_back = cache.is_write_back = False
        self.clock = Clock()
        self.log = verify_log.DramOffloadVerifyLog(clock=self.clock)
        puller = PrefillDramPrefixPuller(
            offload_context(cache=cache, channel=mgr, verify=self.log)
        )
        puller._max_inflight_tokens = 1 << 20
        return cache, allocator, puller

    @staticmethod
    def _req():
        return SimpleNamespace(
            bootstrap_room=ROOM,
            origin_input_ids=list(range(200, 232)),
            extra_key=None,
            cache_salt=None,
        )

    def test_inserted_recall_logs_one_line_with_its_stages(self):
        mgr = recall_channel(offer_pages=16)
        mgr.ready = None
        cache, _, puller = self._puller(mgr)
        req = self._req()
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            puller.advance([req], waiting_reqs=[])  # offer taken, asked
            self.clock.now += 1.0
            mgr.ready, mgr.read_done = (
                PrefixRegistration(uuid=11, endpoint="10.0.0.2:5"),
                None,
            )
            puller.advance([req], waiting_reqs=[])  # READY in, read started
            self.clock.now += 2.0
            mgr.read_done = True
            puller.advance([req], waiting_reqs=[])  # settled
            self.clock.now += 4.0
            self.assertTrue(puller.insert_recalled_host_prefix(req))
        (done,) = lines(logged)["recall-done"]
        self.assertEqual(done["room"], str(ROOM))
        self.assertEqual(done["outcome"], "inserted")
        self.assertEqual(
            (done["offered_tokens"], done["have_tokens"], done["pulled_tokens"]),
            ("16", "0", "16"),
        )
        self.assertEqual(done["device_resident_tokens"], "0")
        self.assertEqual(
            (done["ask_s"], done["ready_s"], done["start_s"]),
            ("0.000", "1.000", "0.000"),
        )
        self.assertEqual(
            (done["read_s"], done["commit_s"], done["total_s"]),
            ("2.000", "4.000", "7.000"),
        )
        self.assertEqual(dict(self.log.recalls), {"inserted": 1})

    def test_pull_over_a_device_resident_prefix_counts_those_tokens(self):
        mgr = recall_channel(offer_pages=16)
        mgr.ready = None
        cache, allocator, puller = self._puller(mgr)
        cache.tree_core.is_write_back = cache.is_write_back = True
        req = self._req()
        insert_tokens(cache, allocator, req.origin_input_ids[:8])
        with self.assertLogs(verify_log.logger, level="INFO") as logged:
            puller.advance([req], waiting_reqs=[])
            puller.drop_departed([])
        (done,) = lines(logged)["recall-done"]
        self.assertEqual(done["outcome"], "request_gone")
        self.assertEqual(done["device_resident_tokens"], "8")
        self.assertEqual(done["pulled_tokens"], "16")

    def test_every_exit_of_an_offer_has_an_outcome(self):
        # A refused READY.
        mgr = recall_channel(offer_pages=16, refused=True)
        _, _, puller = self._puller(mgr)
        req = self._req()
        puller.advance([req], waiting_reqs=[])
        puller.advance([req], waiting_reqs=[])
        self.assertEqual(dict(self.log.recalls), {"refused": 1})
        # An offer whose window does not fit it.
        mgr = recall_channel(offer_pages=16, window_pages=2)
        _, _, puller = self._puller(mgr)
        puller.advance([req], waiting_reqs=[])
        self.assertEqual(dict(self.log.recalls), {"window_mismatch": 1})
        # A PREFIX_PULL that could not be sent.
        mgr = recall_channel(offer_pages=16)
        mgr.ask_prefix_pull.return_value = False
        _, _, puller = self._puller(mgr)
        puller.advance([req], waiting_reqs=[])
        self.assertEqual(dict(self.log.recalls), {"ask_not_sent": 1})
        # An offer longer than the prompt allows.
        mgr = recall_channel(offer_pages=40)
        _, _, puller = self._puller(mgr)
        puller.advance([req], waiting_reqs=[])
        self.assertEqual(dict(self.log.recalls), {"offer_too_long": 1})
        # A read that failed after it started.
        mgr = recall_channel(offer_pages=16)
        mgr.read_done = None
        _, _, puller = self._puller(mgr)
        puller.advance([req], waiting_reqs=[])
        puller.advance([req], waiting_reqs=[])
        mgr.read_done = False
        puller.advance([req], waiting_reqs=[])
        self.assertFalse(puller.insert_recalled_host_prefix(req))
        self.assertEqual(dict(self.log.recalls), {"read_failed": 1})


class TestDecodeEvictionsOfLandedPrefixes(DecodeReceiverFixture, CustomTestCase):
    def setUp(self):
        super().setUp()
        self.log = verify_log.DramOffloadVerifyLog()
        self.receiver._verify = self.log
        dram_offload_hooks._watch_evictions(
            self.cache,
            DecodeDramOffloadExtension(landing=self.receiver, source=MagicMock()),
            self.log,
        )

    def _land(self):
        self.round()
        self.host.transfer.complete("received")
        self.round()
        self.assertEqual(self.receiver.stats["landed"], 1)

    def test_evicted_landed_prefix_is_counted_in_tokens(self):
        self._land()
        self.cache.evict_host(8, FULL)
        self.assertEqual(
            dict(self.log.landing_evict),
            {
                "evicted_landed_tokens": 8,
                "evicted_landed_nodes": 1,
                "evicted_landed_for_own_tokens": 8,
                "evicted_landed_for_own_nodes": 1,
            },
        )

    def test_eviction_for_a_landing_is_told_from_any_other(self):
        self._land()
        self.host.capacity = self.host.used
        self.receiver._make_host_room(8, 0)
        self.assertEqual(self.log.landing_evict["evicted_landed_for_landing_tokens"], 8)
        self.assertEqual(self.log.landing_evict["evicted_landed_tokens"], 8)

    def test_gauge_reports_the_pool(self):
        self._land()
        gauge = self.receiver._gauge()
        self.assertEqual(
            (gauge["host_used_tokens"], gauge["host_size_tokens"]), (8, 64)
        )
        self.assertEqual(gauge["landings_inflight"], 0)


if __name__ == "__main__":
    unittest.main()
