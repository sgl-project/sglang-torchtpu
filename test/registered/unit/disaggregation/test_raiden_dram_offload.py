"""The Raiden handshake of the KV offload's recall: the decode offers the host
pages of a pushed prefix it holds (in its PULL_REQ), the prefill asks for the
range it lacks (PREFIX_PULL), the decode registers those host pages for a
native read (PREFIX_READY). Also the pair-level refusals: a peer with the
switch in the other state, and a decode that needs a resharded transfer.
Manager fixtures come from test_raiden_failure_handling.py."""

import errno
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    register_host_page_metadata,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
    DramOffloadChannel,
    PrefixRegistration,
)
from sglang_tpu.disaggregation.raiden.serde import (
    MessageTag,
    PrefixDrop,
    PrefixPull,
    PrefixReady,
    PullReq,
    ReshardReq,
    RoomFailed,
    VictimAck,
    VictimPush,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    DECODE_ADDR,
    DECODE_RAIDEN,
    PREFILL_ADDR,
    PREFILL_INFO,
    PX,
    ROOM,
    SWITCH,
    DecodeOffersItsPrefixFixture,
    FakeHostPool,
    PrefillRecallsIntoItsHostPagesFixture,
    decode_manager,
    host_transfer_of,
    prefill_manager,
    pull_req,
    register_decode,
    sender_on,
    sent_frames,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDecodeOffersItsPrefix(DecodeOffersItsPrefixFixture, CustomTestCase):
    def test_transport_can_publish_a_snapshot_then_bind_the_reply_endpoint(self):
        mgr = decode_manager()
        channel = mgr.dram_offload_channel
        self.assertEqual(channel.resident_prefix(ROOM), ([], []))
        channel.offer_resident_prefix(ROOM, [3, 4, 5])
        pages, swa = channel.resident_prefix(ROOM)
        self.assertEqual((pages, swa), ([3, 4, 5], []))
        pages.clear()
        mgr._dispatch(PrefixPull(room=ROOM, first_page=1, num_pages=2).to_frames())
        host_transfer_of(mgr).register_read.assert_not_called()
        self.assertEqual(sent_frames(mgr), [])
        channel.set_prefill_endpoint(ROOM, PREFILL_ADDR)
        ready = self._served(mgr, 1, 2)
        self.assertGreater(ready.uuid, 0)
        self.assertEqual(host_transfer_of(mgr).register_read.call_args.args[2], [4, 5])
        channel.release_prefix_offer(ROOM)
        self.assertEqual(channel.resident_prefix(ROOM), ([], []))

    def test_pull_req_names_the_offered_pages(self):
        mgr = decode_manager()
        register_decode(mgr, offered=[3, 4])
        ((endpoint, frames),) = sent_frames(mgr)
        self.assertEqual(endpoint, PREFILL_ADDR)
        req = PullReq.from_frames(frames)
        # The offer covers exactly the pages it names.
        self.assertEqual((req.prefix_blocks, req.kv_offload), ([3, 4], True))
        self.assertEqual(
            mgr.dram_offload_channel._offers[ROOM].prefill_addr, PREFILL_ADDR
        )

    def test_request_without_an_offer_names_no_pages(self):
        mgr = decode_manager()
        register_decode(mgr)
        ((_, frames),) = sent_frames(mgr)
        self.assertEqual(PullReq.from_frames(frames).prefix_blocks, [])
        self.assertNotIn(ROOM, mgr.dram_offload_channel._offers)

    def test_decode_with_the_switch_off_says_so(self):
        mgr = decode_manager()
        mgr.dram_offload_channel = None
        register_decode(mgr)
        ((_, frames),) = sent_frames(mgr)
        req = PullReq.from_frames(frames)
        self.assertEqual((req.prefix_blocks, req.kv_offload), ([], False))

    def test_pull_registers_the_asked_host_pages_and_replies_ready(self):
        mgr = decode_manager()
        register_decode(mgr, offered=[3, 4, 5, 6])
        ready = self._served(mgr, 1, 2)
        host_transfer_of(mgr).register_read.assert_called_once()
        req_id, uuid, blocks = host_transfer_of(mgr).register_read.call_args.args
        self.assertEqual((req_id, blocks), (PX, [4, 5]))
        self.assertGreater(uuid, 0)
        # The prefill reads from the host pool's control endpoint.
        self.assertEqual(
            ready, PrefixReady(room=ROOM, uuid=uuid, endpoint=DECODE_RAIDEN)
        )
        self.assertEqual(len(sent_frames(mgr)), 2)

    def test_pull_after_the_queue_released_the_offer_is_refused(self):
        # The request left the transfer queue: its host pin is going, so a
        # late PULL must not register the pages.
        mgr = decode_manager()
        register_decode(mgr, offered=[3, 4])
        mgr.dram_offload_channel.release_prefix_offer(ROOM)
        ready = self._served(mgr, 0, 2)
        self.assertEqual((ready.uuid, ready.endpoint), (0, ""))
        host_transfer_of(mgr).register_read.assert_not_called()
        self.assertFalse(mgr.dram_offload_channel.host_prefix_pending(ROOM))
        self.assertFalse(mgr.is_failed(ROOM))

    def test_registered_pages_stay_owned_until_the_read_settles(self):
        for outcome in ("sent", "failed"):
            with self.subTest(outcome=outcome):
                mgr = decode_manager()
                register_decode(mgr, offered=[3, 4])
                mgr._dispatch(
                    PrefixPull(room=ROOM, first_page=0, num_pages=2).to_frames()
                )
                self.assertTrue(mgr.room_has_active_io(ROOM))
                mgr.dram_offload_channel.drain_host_reads()
                self.assertTrue(mgr.dram_offload_channel.host_prefix_pending(ROOM))
                host_transfer_of(mgr).poll_transfer.return_value = outcome
                mgr.dram_offload_channel.drain_host_reads()
                self.assertFalse(mgr.dram_offload_channel.host_prefix_pending(ROOM))
                self.assertFalse(mgr.room_has_active_io(ROOM))
                host_transfer_of(mgr).forget_transfer.assert_called_once_with(PX)
                # A read the prefill could not finish costs the decode nothing.
                self.assertFalse(mgr.is_failed(ROOM))
                self.assertEqual(mgr.failure_records, {})


class TestHybridWindowOnTheWire(DecodeOffersItsPrefixFixture, CustomTestCase):
    """A hybrid sliding-window model offers and registers two page sets, each
    on its own host pool: the full pages and the window that ends with them."""

    def _hybrid_decode(self):
        mgr = decode_manager()
        swa = Mock()
        swa.host_control_address.side_effect = lambda ip: f"{ip}:7002"
        full_pool, swa_pool = FakeHostPool(64), FakeHostPool(16)
        full_pool.transfer, swa_pool.transfer = host_transfer_of(mgr), swa
        mgr.dram_offload_channel.bind_host_pools(full_pool, swa_pool)
        mgr.dram_offload_channel.offer_resident_prefix(ROOM, [3, 4, 5, 6], [8, 9])
        mgr.register_decode_request(ROOM, [21, 22, 23], [], None, [PREFILL_INFO])
        return mgr, swa

    def test_pull_req_names_the_window_and_a_pull_registers_both_page_sets(self):
        mgr, swa = self._hybrid_decode()
        channel = mgr.dram_offload_channel
        channel.restore_host_metadata([3, 4, 5, 6], [b"a", b"b", b"c", b"d"])
        channel.restore_host_metadata([8, 9], [b"window0", b"window1"], swa=True)
        req = PullReq.from_frames(sent_frames(mgr)[-1][1])
        self.assertEqual(
            (req.prefix_blocks, req.prefix_swa_blocks), ([3, 4, 5, 6], [8, 9])
        )
        # The asked range of full pages, and always the whole window.
        ready = self._served(mgr, 2, 2)
        _, uuid, blocks = host_transfer_of(mgr).register_read.call_args.args
        req_id, swa_uuid, swa_blocks = swa.register_read.call_args.args
        self.assertEqual((blocks, req_id, swa_blocks), ([5, 6], f"{ROOM}#pxs", [8, 9]))
        self.assertEqual(
            ready,
            PrefixReady(
                room=ROOM,
                uuid=uuid,
                endpoint=DECODE_RAIDEN,
                swa_uuid=swa_uuid,
                swa_endpoint="10.0.0.2:7002",
                page_metadata=[b"c", b"d"],
                swa_page_metadata=[b"window0", b"window1"],
            ),
        )
        self.assertNotEqual(uuid, swa_uuid)

    def test_refused_window_registration_refuses_the_whole_pull(self):
        mgr, swa = self._hybrid_decode()
        swa.register_read.side_effect = RuntimeError("injected")
        ready = self._served(mgr, 0, 4)
        self.assertEqual((ready.uuid, ready.swa_uuid), (0, 0))
        self.assertFalse(mgr.is_failed(ROOM))
        # The full pages were registered first; the refusal starts no read of them.
        host_transfer_of(mgr).withdraw_read.assert_called_once_with(PX)
        self.assertFalse(mgr.room_has_active_io(ROOM))

    def test_drop_after_the_full_read_started_withdraws_only_the_window(self):
        """The prefill's full read is still writing its landing pages: the
        decode must keep that registration and release only the window's."""
        mgr, swa = self._hybrid_decode()
        self._served(mgr, 0, 4)
        mgr._dispatch(PrefixDrop(room=ROOM, full=False).to_frames())
        swa.withdraw_read.assert_called_once_with(f"{ROOM}#pxs")
        host_transfer_of(mgr).withdraw_read.assert_not_called()
        self.assertTrue(mgr.dram_offload_channel.host_prefix_pending(ROOM))

    def test_metadata_export_failure_refuses_before_registering_either_pool(self):
        for is_swa in (False, True):
            for invalid_count in (False, True):
                with self.subTest(swa=is_swa, invalid_count=invalid_count):
                    mgr, swa = self._hybrid_decode()
                    pool = mgr.dram_offload_channel._host_pools[is_swa]
                    export = (
                        Mock(return_value=[b"wrong count"])
                        if invalid_count
                        else Mock(side_effect=RuntimeError("unsealed page"))
                    )
                    register_host_page_metadata(pool, export=export, restore=Mock())
                    with self.assertLogs(
                        "sglang_tpu.disaggregation.raiden", level="ERROR"
                    ):
                        ready = self._served(mgr, 0, 4)
                    self.assertEqual(ready, PrefixReady(room=ROOM, uuid=0, endpoint=""))
                    host_transfer_of(mgr).register_read.assert_not_called()
                    swa.register_read.assert_not_called()
                    self.assertFalse(mgr.room_has_active_io(ROOM))
                    self.assertFalse(mgr.is_failed(ROOM))

    def test_invalid_metadata_page_index_also_refuses_the_pull(self):
        mgr, swa = self._hybrid_decode()
        mgr.dram_offload_channel._offers[ROOM].pages = [64]
        with self.assertLogs("sglang_tpu.disaggregation.raiden", level="ERROR"):
            ready = self._served(mgr, 0, 1)
        self.assertEqual(ready, PrefixReady(room=ROOM, uuid=0, endpoint=""))
        host_transfer_of(mgr).register_read.assert_not_called()
        swa.register_read.assert_not_called()

    def test_host_read_rewrite_discards_old_tags_before_start(self):
        for is_swa in (False, True):
            with self.subTest(swa=is_swa):
                mgr, swa = self._hybrid_decode()
                channel = mgr.dram_offload_channel
                channel.restore_host_metadata([3, 4], [b"old3", b"old4"], swa=is_swa)
                transfer = swa if is_swa else host_transfer_of(mgr)
                transfer.start_read.side_effect = lambda *_: self.assertEqual(
                    channel.export_host_metadata([3, 4], swa=is_swa), []
                )
                self.assertTrue(
                    channel.start_host_read(
                        PX, 7, DECODE_RAIDEN, [0, 1], [3, 4], swa=is_swa
                    )
                )
                self.assertTrue(channel.host_prefix_pending(ROOM))


class TestDraftWindowOnTheWire(DecodeOffersItsPrefixFixture, CustomTestCase):
    """With a windowed speculative draft the channel moves a third page set:
    the draft's window, in a sidecar host pool addressed by the window's page
    ids. It is registered and read for the same pages as the window, on its
    own pool, and a window is never handed out without it."""

    @staticmethod
    def _pools(mgr):
        """Bind a full, an SWA and a draft sidecar pool, each with its own
        native transfer and control endpoint; returns the three transfers."""
        pools = FakeHostPool(64), FakeHostPool(16), FakeHostPool(16)
        for pool, port in zip(pools, (7001, 7002, 7003)):
            pool.transfer = Mock()
            pool.transfer.host_control_address.side_effect = (
                lambda ip, port=port: f"{ip}:{port}"
            )
            pool.transfer.poll_transfer.return_value = None
        mgr.dram_offload_channel.bind_host_pools(*pools)
        return tuple(pool.transfer for pool in pools)

    def _draft_decode(self):
        mgr = decode_manager()
        transfers = self._pools(mgr)
        mgr.dram_offload_channel.offer_resident_prefix(ROOM, [3, 4, 5, 6], [8, 9])
        mgr.register_decode_request(ROOM, [21, 22, 23], [], None, [PREFILL_INFO])
        return (mgr, *transfers)

    def test_pull_req_says_so_and_a_pull_registers_the_three_page_sets(self):
        mgr, full, swa, draft = self._draft_decode()
        req = PullReq.from_frames(sent_frames(mgr)[-1][1])
        self.assertTrue(req.kv_offload_draft_window)
        ready = self._served(mgr, 2, 2)
        _, uuid, blocks = full.register_read.call_args.args
        _, swa_uuid, swa_blocks = swa.register_read.call_args.args
        # The sidecar pages with the ids of the whole offered window.
        req_id, draft_uuid, draft_blocks = draft.register_read.call_args.args
        self.assertEqual((blocks, swa_blocks), ([5, 6], [8, 9]))
        self.assertEqual((req_id, draft_blocks), (f"{ROOM}#pxd", [8, 9]))
        self.assertEqual(
            ready,
            PrefixReady(
                room=ROOM,
                uuid=uuid,
                endpoint="10.0.0.2:7001",
                swa_uuid=swa_uuid,
                swa_endpoint="10.0.0.2:7002",
                draft_swa_uuid=draft_uuid,
                draft_swa_endpoint="10.0.0.2:7003",
            ),
        )
        self.assertEqual(len({uuid, swa_uuid, draft_uuid}), 3)
        self.assertGreater(draft_uuid, 0)
        # The offer's pages stay owned until the sidecar read settled too.
        self.assertTrue(mgr.dram_offload_channel.host_prefix_pending(ROOM))

    def test_refused_draft_window_registration_refuses_the_whole_pull(self):
        mgr, _, _, draft = self._draft_decode()
        draft.register_read.side_effect = RuntimeError("injected")
        ready = self._served(mgr, 0, 4)
        self.assertEqual((ready.uuid, ready.swa_uuid, ready.draft_swa_uuid), (0, 0, 0))
        self.assertEqual(ready, PrefixReady(room=ROOM, uuid=0, endpoint=""))
        self.assertFalse(mgr.is_failed(ROOM))
        # Nothing the pull registered before the refusal stays owned.
        self.assertFalse(mgr.room_has_active_io(ROOM))

    def test_drop_withdraws_the_draft_window_with_the_reads_that_did_not_start(self):
        """A read the prefill started keeps its registration: it still writes."""
        for full, window in ((True, True), (False, True), (False, False)):
            with self.subTest(full=full, window=window):
                mgr, full_t, swa, draft = self._draft_decode()
                self._served(mgr, 0, 4)
                mgr._dispatch(
                    PrefixDrop(room=ROOM, full=full, window=window).to_frames()
                )
                draft.withdraw_read.assert_called_once_with(f"{ROOM}#pxd")
                self.assertEqual(swa.withdraw_read.called, window)
                self.assertEqual(full_t.withdraw_read.called, full)

    def test_push_names_the_sidecar_endpoint_only_with_a_window(self):
        for swa_blocks, address in (([8, 9], "10.0.0.2:7003"), ([], "")):
            with self.subTest(swa_blocks=swa_blocks):
                prefill = prefill_manager()
                self._pools(prefill)
                self.assertTrue(
                    prefill.dram_offload_channel.send_victim_push(
                        decode=("10.0.0.2", 5555),
                        prefill="ab",
                        seq=3,
                        tokens=[1, 2, 3, 4],
                        blocks=[9],
                        uuid=5,
                        extra_key=None,
                        cache_salt=None,
                        swa_blocks=swa_blocks,
                    )
                )
                ((_, frames),) = sent_frames(prefill)
                push = VictimPush.from_frames(frames)
                self.assertEqual(push.draft_swa_address, address)
                self.assertEqual(b"draft_swa_address" in frames[1], bool(address))

    def test_host_reads_of_the_sidecar_use_its_own_transfer(self):
        mgr = decode_manager()
        full, swa, draft = self._pools(mgr)
        channel = mgr.dram_offload_channel
        self.assertTrue(channel.register_host_read("v:1:draft", 7, [8, 9], draft=True))
        draft.register_read.assert_called_once_with("v:1:draft", 7, [8, 9])
        read_id = channel.prefix_req_id(ROOM, draft=True)
        self.assertEqual(read_id, f"{ROOM}#pxd")
        self.assertTrue(
            channel.start_host_read(
                read_id, 7, "10.0.0.1:7003", [0, 1], [3, 4], draft=True
            )
        )
        draft.start_read.assert_called_once_with(
            read_id, 7, "10.0.0.1:7003", [0, 1], [3, 4]
        )
        for transfer in (full, swa):
            transfer.register_read.assert_not_called()
            transfer.start_read.assert_not_called()
        self.assertEqual(channel.host_control_address(draft=True), "10.0.0.2:7003")
        # The read is the room's: it keeps the room's pages owned, and its
        # failure fails the reads polled with it.
        self.assertTrue(channel.host_prefix_pending(ROOM))
        self.assertIsNone(channel.poll_host_reads([read_id]))
        draft.poll_transfer.return_value = "failed"
        mgr.request_status[ROOM] = KVPoll.WaitingForInput
        channel.drain_host_reads()
        self.assertIs(channel.poll_host_reads([read_id]), False)
        draft.forget_transfer.assert_any_call(read_id)

    def test_channel_without_a_sidecar_registers_two_page_sets(self):
        mgr = decode_manager()
        full_pool, swa_pool = FakeHostPool(64), FakeHostPool(16)
        full_pool.transfer, swa_pool.transfer = host_transfer_of(mgr), Mock()
        swa_pool.transfer.host_control_address.side_effect = lambda ip: f"{ip}:7002"
        mgr.dram_offload_channel.bind_host_pools(full_pool, swa_pool)
        self.assertIs(mgr.dram_offload_channel.moves_draft_window(), False)
        mgr.dram_offload_channel.offer_resident_prefix(ROOM, [3, 4, 5, 6], [8, 9])
        mgr.register_decode_request(ROOM, [21, 22, 23], [], None, [PREFILL_INFO])
        payload = sent_frames(mgr)[-1][1][1]
        self.assertNotIn(b"kv_offload_draft_window", payload)
        ready = self._served(mgr, 0, 4)
        self.assertEqual((ready.draft_swa_uuid, ready.draft_swa_endpoint), (0, ""))
        self.assertNotIn(b"draft_swa", sent_frames(mgr)[-1][1][1])

    def test_draft_window_fields_stay_off_the_wire_by_default(self):
        """A peer from before these fields rejects unknown ones: a message of
        an engine without a windowed draft must not carry them."""
        push = VictimPush(
            prefill="p",
            seq=1,
            ack_endpoint="h:1",
            tokens=[1, 2],
            blocks=[3],
            uuid=7,
            address="h:2",
            swa_blocks=[4],
            swa_address="h:3",
        )
        self.assertNotIn(b"draft_swa_address", push.to_frames()[1])
        ready = PrefixReady(
            room=ROOM, uuid=5, endpoint="h:3", swa_uuid=9, swa_endpoint="h:4"
        )
        self.assertNotIn(b"draft_swa", ready.to_frames()[1])
        pull = PullReq(
            room=ROOM,
            decode_ip="10.0.0.2",
            decode_port=5555,
            decode_pages=2,
            kv_offload=True,
        )
        self.assertNotIn(b"kv_offload_draft_window", pull.to_frames()[1])
        for msg in (
            VictimPush(
                prefill="p",
                seq=1,
                ack_endpoint="h:1",
                tokens=[1, 2],
                blocks=[3],
                uuid=7,
                address="h:2",
                swa_blocks=[4],
                swa_address="h:3",
                draft_swa_address="h:5",
            ),
            PrefixReady(
                room=ROOM,
                uuid=5,
                endpoint="h:3",
                swa_uuid=9,
                swa_endpoint="h:4",
                draft_swa_uuid=11,
                draft_swa_endpoint="h:5",
            ),
            PullReq(
                room=ROOM,
                decode_ip="10.0.0.2",
                decode_port=5555,
                decode_pages=2,
                kv_offload=True,
                kv_offload_draft_window=True,
            ),
        ):
            with self.subTest(message=type(msg).__name__):
                self.assertEqual(type(msg).from_frames(msg.to_frames()), msg)
        with self.assertRaises(ValueError):
            PrefixReady(room=ROOM, uuid=5, endpoint="h:3", draft_swa_uuid=-1)


class TestPrefillWaitsForTheRecall(CustomTestCase):
    def test_offered_pages_keep_the_room_bootstrapping(self):
        mgr = prefill_manager()
        sender = sender_on(mgr)
        mgr._dispatch(pull_req())
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        self.assertFalse(mgr.finish_bootstrap_if_decode_requested(ROOM))
        mgr.dram_offload_channel.resolve_prefix_pull(ROOM)
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)

    def test_pull_req_without_pages_does_not_hold_the_room(self):
        mgr = prefill_manager()
        sender = sender_on(mgr)
        mgr._dispatch(pull_req(prefix_blocks=()))
        self.assertIsNone(mgr.dram_offload_channel.prefix_ready(ROOM))
        self.assertIsNone(mgr.dram_offload_channel.take_prefix_offer(ROOM))
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)


class TestPrefillRecallsIntoItsHostPages(
    PrefillRecallsIntoItsHostPagesFixture, CustomTestCase
):
    def test_offer_within_the_agreed_coverage_opens_no_recall(self):
        """The listener drops an offer no longer than the room's agreed
        coverage, so it never holds the room in Bootstrapping."""
        for covered, kept in ((4, False), (3, True)):
            with self.subTest(covered=covered):
                mgr = prefill_manager()
                sender_on(mgr)
                channel = mgr.dram_offload_channel
                channel.note_covered_prefix(ROOM, covered)
                mgr._dispatch(pull_req())
                with mgr._state_lock:
                    self.assertEqual(channel.prefix_pull_open_locked(ROOM), kept)
                self.assertEqual(channel.take_prefix_offer(ROOM) is not None, kept)
                self.assertEqual(channel.filtered_offers, int(not kept))
                with mgr._state_lock:
                    channel.forget_room_locked(ROOM)
                self.assertNotIn(ROOM, channel._covered_pages)

    def test_ask_sends_prefix_pull_to_the_decode(self):
        mgr = self._armed()
        self.assertEqual(
            mgr.dram_offload_channel.ask_prefix_pull(ROOM, 1, 2), DECODE_ADDR
        )
        ((endpoint, frames),) = sent_frames(mgr)
        self.assertEqual(endpoint, DECODE_ADDR)
        self.assertEqual(
            PrefixPull.from_frames(frames),
            PrefixPull(room=ROOM, first_page=1, num_pages=2),
        )
        mgr._dispatch(self._ready().to_frames())
        self.assertEqual(
            mgr.dram_offload_channel.prefix_ready(ROOM),
            PrefixRegistration(uuid=99, endpoint=DECODE_RAIDEN),
        )

    def test_read_lands_in_host_pages_and_its_outcome_fails_no_room(self):
        for report, done in (("received", True), ("failed", False)):
            with self.subTest(report=report):
                mgr = self._armed()
                offload = mgr.dram_offload_channel
                self.assertTrue(
                    offload.start_host_read(PX, 99, DECODE_RAIDEN, [4, 5], [40, 41])
                )
                host_transfer_of(mgr).start_read.assert_called_once_with(
                    PX, 99, DECODE_RAIDEN, [4, 5], [40, 41]
                )
                offload.drain_host_reads()
                self.assertIsNone(offload.poll_host_reads([PX]))
                host_transfer_of(mgr).poll_transfer.return_value = report
                offload.drain_host_reads()
                self.assertIs(offload.poll_host_reads([PX]), done)
                self.assertFalse(mgr.is_failed(ROOM))
                self.assertEqual(mgr.failure_records, {})
                # The record goes with the room.
                mgr.clear_room(ROOM)
                self.assertIs(offload.poll_host_reads([PX]), False)
                self.assertEqual(offload._reads, {})


class TestVictimMessages(CustomTestCase):
    def test_channel_is_built_before_the_manager_has_its_state(self):
        # The manager creates the channel while its __init__ registers the
        # message handlers, before its locks and room tables exist.
        channel = DramOffloadChannel(SimpleNamespace())
        self.assertTrue(channel.message_handlers())

    def test_push_and_its_answer_reach_the_other_role(self):
        prefill, decode = prefill_manager(), decode_manager()
        self.assertTrue(
            prefill.dram_offload_channel.send_victim_push(
                decode=("10.0.0.2", 5555),
                prefill="ab",
                seq=3,
                tokens=[1, 2, 3, 4],
                blocks=[9],
                uuid=5,
                extra_key=None,
                cache_salt=None,
            )
        )
        ((endpoint, frames),) = sent_frames(prefill)
        self.assertEqual(endpoint, DECODE_ADDR)
        decode._dispatch(frames)
        push = decode.dram_offload_channel.take_push(("ab", 3))
        self.assertEqual((push.tokens, push.blocks, push.uuid), ([1, 2, 3, 4], [9], 5))
        # The decode reads from the prefill's host pool.
        self.assertEqual(push.address, DECODE_RAIDEN)
        self.assertIsNone(decode.dram_offload_channel.take_push(("ab", 3)))
        self.assertIsNone(prefill.dram_offload_channel.victim_reply(3))
        decode.dram_offload_channel.send_victim_ack(
            endpoint=push.ack_endpoint, seq=3, stored=True
        )
        prefill._dispatch(sent_frames(decode)[-1][1])
        self.assertTrue(prefill.dram_offload_channel.victim_reply(3))

    def test_tail_push_travels_under_its_own_tag_and_its_decline_says_why(self):
        """A decode from before tail pushes drops their tag instead of reading
        the pushed pages as the session's first ones."""
        prefill, decode = prefill_manager(), decode_manager()
        self.assertTrue(
            prefill.dram_offload_channel.send_victim_push(
                decode=("10.0.0.2", 5555),
                prefill="ab",
                seq=4,
                tokens=[1, 2, 3, 4],
                blocks=[9],
                uuid=5,
                extra_key=None,
                cache_salt=None,
                first_page=3,
            )
        )
        ((_, frames),) = sent_frames(prefill)
        self.assertEqual(bytes(frames[0]), MessageTag.VICTIM_TAIL_PUSH)
        decode._dispatch(frames)
        push = decode.dram_offload_channel.take_push(("ab", 4))
        self.assertEqual(
            (push.tokens, push.blocks, push.first_page), ([1, 2, 3, 4], [9], 3)
        )
        decode.dram_offload_channel.send_victim_ack(
            endpoint=push.ack_endpoint, seq=4, stored=False, prefix_missing=True
        )
        prefill._dispatch(sent_frames(decode)[-1][1])
        self.assertIs(prefill.dram_offload_channel.victim_reply(4), False)
        self.assertTrue(prefill.dram_offload_channel.victim_prefix_missing(4))
        prefill.dram_offload_channel.forget_victim(4)
        self.assertFalse(prefill.dram_offload_channel.victim_prefix_missing(4))

    def test_answer_to_a_push_that_is_no_longer_open_is_dropped(self):
        prefill = prefill_manager()
        prefill.dram_offload_channel.forget_victim(3)
        prefill._dispatch(VictimAck(seq=3, stored=True).to_frames())
        self.assertIsNone(prefill.dram_offload_channel.victim_reply(3))
        self.assertEqual(prefill.dram_offload_channel._replies, {})


class TestPairRefusals(CustomTestCase):
    """A pair that cannot offload must fail its requests with the reason, not
    serve them as if the switch were off."""

    def _failure(self, mgr):
        self.assertTrue(mgr.is_failed(ROOM))
        endpoint, frames = sent_frames(mgr)[-1]
        self.assertEqual(endpoint, DECODE_ADDR)
        failed = RoomFailed.from_frames(frames)
        self.assertEqual(failed.reason, mgr.failure_records[ROOM])
        return failed.reason

    def test_switch_on_for_one_role_only_fails_the_room(self):
        switch = SWITCH
        for prefill_on, decode_on in ((True, False), (False, True)):
            with self.subTest(prefill_on=prefill_on, decode_on=decode_on):
                mgr = prefill_manager()
                sender_on(mgr)
                with switch.override(prefill_on):
                    mgr._dispatch(pull_req(kv_offload=decode_on))
                reason = self._failure(mgr)
                self.assertIn(switch.name, reason)
                self.assertIn("same value on both roles", reason)
                self.assertNotIn(ROOM, mgr._prefill.decode_addr)

    def test_draft_window_on_one_role_only_fails_the_room(self):
        for prefill_moves, decode_moves in ((True, False), (False, True)):
            with self.subTest(prefill=prefill_moves, decode=decode_moves):
                mgr = prefill_manager()
                mgr.dram_offload_channel.bind_host_pools(
                    FakeHostPool(64),
                    FakeHostPool(16),
                    FakeHostPool(16) if prefill_moves else None,
                )
                sender_on(mgr)
                req = PullReq(
                    room=ROOM,
                    decode_ip="10.0.0.2",
                    decode_port=5555,
                    decode_pages=4,
                    kv_offload=True,
                    kv_offload_draft_window=decode_moves,
                )
                with SWITCH.override(True):
                    mgr._dispatch(req.to_frames())
                reason = self._failure(mgr)
                self.assertIn(SWITCH.name, reason)
                self.assertIn("DRAFT_SWA", reason)
                self.assertNotIn(ROOM, mgr._prefill.decode_addr)

    def test_matching_draft_window_serves_the_room(self):
        for moves in (True, False):
            with self.subTest(moves=moves):
                mgr = prefill_manager()
                mgr.dram_offload_channel.bind_host_pools(
                    FakeHostPool(64),
                    FakeHostPool(16),
                    FakeHostPool(16) if moves else None,
                )
                sender_on(mgr)
                req = PullReq(
                    room=ROOM,
                    decode_ip="10.0.0.2",
                    decode_port=5555,
                    decode_pages=4,
                    kv_offload=True,
                    kv_offload_draft_window=moves,
                )
                with SWITCH.override(True):
                    mgr._dispatch(req.to_frames())
                self.assertFalse(mgr.is_failed(ROOM))
                self.assertIn(ROOM, mgr._prefill.decode_addr)

    def test_matching_switch_serves_the_room(self):
        switch = SWITCH
        for value in (True, False):
            with self.subTest(switch=value):
                mgr = prefill_manager()
                sender_on(mgr)
                with switch.override(value):
                    mgr._dispatch(pull_req(kv_offload=value))
                self.assertFalse(mgr.is_failed(ROOM))
                self.assertIn(ROOM, mgr._prefill.decode_addr)

    def test_resharded_transfer_is_refused_while_the_switch_is_on(self):
        req = ReshardReq(
            room=ROOM,
            decode_ip="10.0.0.2",
            decode_port=5555,
            push_endpoint="10.0.0.2:31030",
            decode_blocks=[1, 2],
            dst_attn_tp=2,
            decode_swa_blocks=[],
            swa_push_endpoint="",
        ).to_frames()
        mgr = prefill_manager()
        sender_on(mgr)
        with tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.override(True):
            mgr._dispatch(req)
        reason = self._failure(mgr)
        self.assertIn("resharding", reason)
        self.assertNotIn(ROOM, mgr._prefill.reshard_req)

    def test_reshard_from_a_decode_with_the_switch_on_is_refused_with_it_off(self):
        req = ReshardReq(
            room=ROOM,
            decode_ip="10.0.0.2",
            decode_port=5555,
            push_endpoint="10.0.0.2:31030",
            decode_blocks=[1, 2],
            dst_attn_tp=2,
            decode_swa_blocks=[],
            swa_push_endpoint="",
            kv_offload=True,
        ).to_frames()
        mgr = prefill_manager()
        sender_on(mgr)
        with tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.override(False):
            mgr._dispatch(req)
        reason = self._failure(mgr)
        self.assertIn("same value on both roles", reason)
        self.assertNotIn(ROOM, mgr._prefill.reshard_req)


class TestHostReadPollDeadline(CustomTestCase):
    def test_a_poll_that_keeps_raising_fails_the_read_after_the_deadline(self):
        """Without a deadline the read's pages stayed pinned for ever and
        every step logged the failure again."""
        mgr = decode_manager()
        register_decode(mgr, offered=[3, 4])
        mgr._dispatch(PrefixPull(room=ROOM, first_page=0, num_pages=2).to_frames())
        channel = mgr.dram_offload_channel
        host_transfer_of(mgr).poll_transfer.side_effect = RuntimeError(
            "native poll broke"
        )
        clock = [1000.0]
        mgr._monotonic = lambda: clock[0]
        channel.drain_host_reads()
        clock[0] += channel._poll_deadline_s / 2
        channel.drain_host_reads()
        self.assertTrue(channel.host_prefix_pending(ROOM))
        clock[0] += channel._poll_deadline_s
        channel.drain_host_reads()
        self.assertFalse(channel.host_prefix_pending(ROOM))
        self.assertFalse(mgr.room_has_active_io(ROOM))


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestPrefixPullWire(CustomTestCase):
    def test_full_only_payloads_carry_no_window_fields(self):
        """A push or READY of a full-only model must read on a peer from before
        the hybrid window fields: seen live, a decode without them dropped
        every push as malformed and the prefill's pushes timed out."""
        push = VictimPush(
            prefill="p",
            seq=1,
            ack_endpoint="h:1",
            tokens=[1, 2],
            blocks=[3],
            uuid=7,
            address="h:2",
        ).to_frames()[1]
        self.assertNotIn(b"swa_blocks", push)
        self.assertNotIn(b"swa_address", push)
        ready = PrefixReady(room=ROOM, uuid=5, endpoint="h:3").to_frames()[1]
        self.assertNotIn(b"swa_uuid", ready)
        self.assertNotIn(b"swa_endpoint", ready)
        hybrid = PrefixReady(
            room=ROOM, uuid=5, endpoint="h:3", swa_uuid=9, swa_endpoint="h:4"
        ).to_frames()[1]
        self.assertIn(b"swa_uuid", hybrid)

    def test_defaults_stay_off_the_wire_for_peers_from_before_the_fields(self):
        """An older prefill forbids unknown fields; a decode with the switch
        off and nothing to offer must still be served by it."""
        req = PullReq(room=ROOM, decode_ip="10.0.0.2", decode_port=5555, decode_pages=2)
        payload = req.to_frames()[1]
        self.assertNotIn(b"kv_offload", payload)
        self.assertNotIn(b"prefix_blocks", payload)
        self.assertIn(
            b"kv_offload",
            PullReq(
                room=ROOM,
                decode_ip="10.0.0.2",
                decode_port=5555,
                decode_pages=2,
                kv_offload=True,
            ).to_frames()[1],
        )
        reshard = ReshardReq(
            room=ROOM,
            decode_ip="10.0.0.2",
            decode_port=5555,
            push_endpoint="10.0.0.2:31030",
            decode_blocks=[1],
            dst_attn_tp=2,
            decode_swa_blocks=[],
            swa_push_endpoint="",
        )
        self.assertNotIn(b"kv_offload", reshard.to_frames()[1])
        self.assertEqual(ReshardReq.from_frames(reshard.to_frames()), reshard)

    def test_pull_req_without_prefix_fields_offers_nothing(self):
        # A decode without the feature encodes no prefix fields.
        legacy = PullReq(
            room=ROOM, decode_ip="10.0.0.2", decode_port=5555, decode_pages=4
        )
        req = PullReq.from_frames(legacy.to_frames())
        self.assertEqual((req.prefix_blocks, req.kv_offload), ([], False))

    def test_messages_round_trip(self):
        for msg in (
            PullReq(
                room=ROOM,
                decode_ip="10.0.0.2",
                decode_port=5555,
                decode_pages=4,
                prefix_blocks=[3, 4, 5],
                kv_offload=True,
            ),
            PrefixPull(room=ROOM, first_page=1, num_pages=2),
            PrefixReady(room=ROOM, uuid=99, endpoint=DECODE_RAIDEN),
            PrefixDrop(room=ROOM, full=False),
        ):
            with self.subTest(message=type(msg).__name__):
                self.assertEqual(type(msg).from_frames(msg.to_frames()), msg)

    def test_invalid_and_unknown_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            PrefixPull(room=ROOM, first_page=0, num_pages=0)
        with self.assertRaises(ValueError):
            PrefixPull(room=-1, first_page=0, num_pages=1)
        payload = b'{"room": 7, "first_page": 0, "num_pages": 1, "extra": 1}'
        with self.assertRaises(ValueError):
            PrefixPull.from_frames([MessageTag.PREFIX_PULL, payload])


class TestDecodeOffersItsPrefixExtra(DecodeOffersItsPrefixFixture, CustomTestCase):
    def test_unreachable_prefill_costs_only_the_recall(self):
        mgr = decode_manager()
        register_decode(mgr, offered=[3, 4])
        mgr._send_multipart_locked.side_effect = zmq.ZMQError(errno.EHOSTUNREACH)
        mgr._dispatch(PrefixPull(room=ROOM, first_page=0, num_pages=2).to_frames())
        self.assertFalse(mgr.is_failed(ROOM))
        # Any other errno is not one room's problem.
        mgr._send_multipart_locked.side_effect = zmq.ZMQError(zmq.ETERM)
        with self.assertRaises(zmq.ZMQError):
            mgr._dispatch(PrefixPull(room=ROOM, first_page=0, num_pages=2).to_frames())

    def test_unservable_pull_is_refused_with_no_pages(self):
        def past_the_offer(mgr):
            pass

        def aborted(mgr):
            mgr._aborted[ROOM] = time.time()

        def rejected_registration(mgr):
            host_transfer_of(mgr).register_read.side_effect = RuntimeError("injected")

        for arm, first_page in (
            (past_the_offer, 1),
            (aborted, 0),
            (rejected_registration, 0),
        ):
            with self.subTest(arm.__name__):
                mgr = decode_manager()
                register_decode(mgr, offered=[3, 4])
                arm(mgr)
                sent = len(sent_frames(mgr))
                ready = self._served(mgr, first_page, 2)
                self.assertEqual((ready.uuid, ready.endpoint), (0, ""))
                self.assertEqual(len(sent_frames(mgr)), sent + 1)
                self.assertEqual(mgr.dram_offload_channel._reads, {})
                self.assertFalse(mgr.room_has_active_io(ROOM))
                self.assertFalse(mgr.is_failed(ROOM))
                self.assertEqual(mgr.failure_records, {})


class TestPrefillWaitsForTheRecallExtra(CustomTestCase):
    def test_offer_is_handed_out_once(self):
        mgr = prefill_manager()
        sender_on(mgr)
        mgr._dispatch(pull_req(prefix_blocks=(3, 4)))
        self.assertEqual(mgr.dram_offload_channel.take_prefix_offer(ROOM), ([3, 4], []))
        self.assertIsNone(mgr.dram_offload_channel.take_prefix_offer(ROOM))
        # The gate stays shut until the puller settles the room.
        self.assertFalse(mgr.finish_bootstrap_if_decode_requested(ROOM))

    def test_unsettled_pull_is_given_up_after_the_bootstrap_timeout(self):
        mgr = prefill_manager()
        mgr.bootstrap_timeout = 0.5
        sender = sender_on(mgr)
        mgr._dispatch(pull_req())
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        mgr.dram_offload_channel._recalls[ROOM].offered_at = time.time() - 1
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.assertIsNone(mgr.dram_offload_channel.take_prefix_offer(ROOM))
        self.assertNotIn(ROOM, mgr.failure_records)


class TestPrefillRecallsIntoItsHostPagesExtra(
    PrefillRecallsIntoItsHostPagesFixture, CustomTestCase
):
    def test_ready_for_a_room_without_an_offer_is_dropped(self):
        mgr = prefill_manager()
        sender_on(mgr)
        mgr._dispatch(self._ready().to_frames())
        self.assertIsNone(mgr.dram_offload_channel.prefix_ready(ROOM))
        self.assertEqual(mgr.dram_offload_channel._recalls, {})

    def test_read_is_refused_after_abort(self):
        mgr = self._armed()
        mgr._aborted[ROOM] = time.time()
        self.assertFalse(
            mgr.dram_offload_channel.start_host_read(
                PX, 99, DECODE_RAIDEN, [4, 5], [40, 41]
            )
        )
        host_transfer_of(mgr).start_read.assert_not_called()
        self.assertEqual(mgr.dram_offload_channel._reads, {})

    def test_drop_reaching_a_prefill_leaves_its_own_read(self):
        """On the prefill the same request id names its own read, which writes
        its landing pages until raiden reports it settled."""
        mgr = self._armed()
        offload = mgr.dram_offload_channel
        offload.start_host_read(PX, 99, DECODE_RAIDEN, [4, 5], [40, 41])
        mgr._dispatch(PrefixDrop(room=ROOM, full=True).to_frames())
        host_transfer_of(mgr).withdraw_read.assert_not_called()
        self.assertIsNone(offload.poll_host_reads([PX]))

    def test_a_read_settling_after_its_room_was_cleared_leaves_no_record(self):
        for report in ("received", "failed"):
            with self.subTest(report=report):
                mgr = self._armed()
                offload = mgr.dram_offload_channel
                offload.start_host_read(PX, 99, DECODE_RAIDEN, [4, 5], [40, 41])
                # As the sender's clear() does.
                mgr.clear_status(ROOM)
                mgr.clear_room(ROOM)
                # The native read outlives the room until it reports.
                self.assertIsNone(offload.poll_host_reads([PX]))
                host_transfer_of(mgr).poll_transfer.return_value = report
                offload.drain_host_reads()
                host_transfer_of(mgr).forget_transfer.assert_called_once_with(PX)
                self.assertIs(offload.poll_host_reads([PX]), False)
                self.assertEqual(offload._reads, {})


if __name__ == "__main__":
    unittest.main()
