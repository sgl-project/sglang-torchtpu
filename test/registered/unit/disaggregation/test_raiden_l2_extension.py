"""The Raiden side of the L2 extension into decode DRAM: the pair-level
refusals (a peer with the switch in the other state, a decode that needs a
resharded transfer), a room held in Bootstrapping for its fill, the fill
reads' room bookkeeping, and the extension's wire messages."""

import unittest
from unittest.mock import Mock

from parameterized import parameterized

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.raiden.l2_extension_channel import fill_req_id
from sglang_tpu.disaggregation.raiden.serde import (
    L2ExtFill,
    L2ExtGrant,
    L2ExtSpill,
    MessageTag,
    PullReq,
    ReshardReq,
    RoomFailed,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    DECODE_ADDR,
    ROOM,
    FakeHostPool,
    register_decode,
    sender_on,
    sent_frames,
)
from sglang_tpu.testing.l2_extension import (
    l2_decode_manager,
    l2_prefill_manager,
    l2_pull_req,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_L2_EXTENSION


def _reshard_req(*, l2_extension=False):
    return ReshardReq(
        room=ROOM,
        decode_ip="10.0.0.2",
        decode_port=5555,
        push_endpoint="10.0.0.2:31030",
        decode_blocks=[1, 2],
        dst_attn_tp=2,
        decode_swa_blocks=[],
        swa_push_endpoint="",
        l2_extension=l2_extension,
    ).to_frames()


class TestPairRefusals(CustomTestCase):
    """A pair that cannot run the extension must fail its requests with the
    reason, not serve them as if the switch were off."""

    def _failure(self, mgr):
        self.assertTrue(mgr.is_failed(ROOM))
        endpoint, frames = sent_frames(mgr)[-1]
        self.assertEqual(endpoint, DECODE_ADDR)
        failed = RoomFailed.from_frames(frames)
        self.assertEqual(failed.reason, mgr.failure_records[ROOM])
        return failed.reason

    @parameterized.expand([("prefill_only", True, False), ("decode_only", False, True)])
    def test_switch_on_for_one_role_only_fails_the_room(self, _, prefill_on, decode_on):
        mgr = l2_prefill_manager(l2_extension=prefill_on)
        sender_on(mgr)
        with SWITCH.override(prefill_on):
            mgr._dispatch(l2_pull_req(l2_extension=decode_on))
        reason = self._failure(mgr)
        self.assertIn(SWITCH.name, reason)
        self.assertIn("same value on both roles", reason)
        self.assertNotIn(ROOM, mgr._prefill.decode_addr)

    @parameterized.expand([("on", True), ("off", False)])
    def test_matching_switch_serves_the_room(self, _, value):
        mgr = l2_prefill_manager(l2_extension=value)
        sender_on(mgr)
        with SWITCH.override(value):
            mgr._dispatch(l2_pull_req(l2_extension=value))
        self.assertFalse(mgr.is_failed(ROOM))
        self.assertIn(ROOM, mgr._prefill.decode_addr)

    def test_resharded_transfer_is_refused_while_the_switch_is_on(self):
        mgr = l2_prefill_manager()
        sender_on(mgr)
        with SWITCH.override(True):
            mgr._dispatch(_reshard_req(l2_extension=True))
        self.assertIn("resharding", self._failure(mgr))
        self.assertNotIn(ROOM, mgr._prefill.reshard_req)

    def test_reshard_from_a_decode_with_the_switch_on_is_refused_with_it_off(self):
        mgr = l2_prefill_manager(l2_extension=False)
        sender_on(mgr)
        with SWITCH.override(False):
            mgr._dispatch(_reshard_req(l2_extension=True))
        self.assertIn("same value on both roles", self._failure(mgr))

    def test_decode_with_the_switch_on_says_so(self):
        mgr = l2_decode_manager()
        register_decode(mgr)
        ((_, frames),) = sent_frames(mgr)
        self.assertTrue(PullReq.from_frames(frames).l2_extension)


class TestRoomWaitsForItsFill(CustomTestCase):
    def setUp(self):
        switch = SWITCH.override(True)
        switch.__enter__()
        self.addCleanup(switch.__exit__, None, None, None)

    def test_room_stays_bootstrapping_until_the_fill_path_settles_it(self):
        mgr = l2_prefill_manager()
        mgr._monotonic = Mock(return_value=100.0)
        mgr.l2_extension_channel.hold_rooms_for_fill(30.0)
        sender = sender_on(mgr)
        mgr._dispatch(l2_pull_req(l2_extension=True))
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        mgr.l2_extension_channel.resolve_fill(ROOM)
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)

    def test_room_is_let_go_after_the_fill_timeout(self):
        mgr = l2_prefill_manager()
        mgr._monotonic = Mock(return_value=100.0)
        mgr.l2_extension_channel.hold_rooms_for_fill(30.0)
        sender = sender_on(mgr)
        mgr._dispatch(l2_pull_req(l2_extension=True))
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        mgr._monotonic.return_value = 131.0
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.assertNotIn(ROOM, mgr.failure_records)

    def test_without_a_fill_path_no_room_is_held(self):
        mgr = l2_prefill_manager()
        sender = sender_on(mgr)
        mgr._dispatch(l2_pull_req(l2_extension=True))
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)


class TestFillReadBookkeeping(CustomTestCase):
    def _armed(self):
        mgr = l2_prefill_manager()
        transfer = Mock()
        transfer.poll_transfer.return_value = None
        host = FakeHostPool(64)
        host.transfer = transfer
        mgr.l2_extension_channel.bind_host_pools(host)
        return mgr, transfer

    def test_room_keeps_active_io_until_its_fill_read_settles(self):
        """A cleared room's pages must not be handed back while raiden may
        still write them."""
        mgr, transfer = self._armed()
        channel = mgr.l2_extension_channel
        self.assertTrue(channel.start_host_read(fill_req_id(ROOM), 9, "d:1", [4], [40]))
        mgr.clear_status(ROOM)
        mgr.clear_room(ROOM)
        self.assertTrue(mgr.room_has_active_io(ROOM))
        transfer.poll_transfer.return_value = "received"
        channel.drain_host_reads()
        transfer.forget_transfer.assert_called_once_with(fill_req_id(ROOM))
        self.assertFalse(mgr.room_has_active_io(ROOM))

    def test_a_poll_that_keeps_raising_fails_the_read_after_the_deadline(self):
        """Without a deadline the read's pages stayed pinned for ever."""
        mgr, transfer = self._armed()
        channel = mgr.l2_extension_channel
        channel.start_host_read(fill_req_id(ROOM), 9, "d:1", [4], [40])
        transfer.poll_transfer.side_effect = RuntimeError("native poll broke")
        clock = [1000.0]
        mgr._monotonic = lambda: clock[0]
        channel.drain_host_reads()
        clock[0] += channel._poll_deadline_s / 2
        channel.drain_host_reads()
        self.assertIsNone(channel.poll_host_reads([fill_req_id(ROOM)]))
        clock[0] += channel._poll_deadline_s
        channel.drain_host_reads()
        self.assertIs(channel.poll_host_reads([fill_req_id(ROOM)]), False)
        self.assertFalse(mgr.room_has_active_io(ROOM))

    def test_read_is_refused_after_abort(self):
        mgr, transfer = self._armed()
        mgr._aborted[ROOM] = 1.0
        self.assertFalse(
            mgr.l2_extension_channel.start_host_read(
                fill_req_id(ROOM), 9, "d:1", [4], [40]
            )
        )
        transfer.start_read.assert_not_called()


# ---- Lower-priority cases: wire round trips ----


class TestL2ExtensionWire(CustomTestCase):
    def test_switch_off_stays_off_the_wire_for_peers_from_before_the_field(self):
        """An older prefill forbids unknown fields; a decode with the switch
        off must still be served by it."""
        payload = PullReq(
            room=ROOM, decode_ip="10.0.0.2", decode_port=5555, decode_pages=2
        ).to_frames()[1]
        self.assertNotIn(b"l2_extension", payload)
        self.assertNotIn(b"l2_extension", _reshard_req()[1])

    def test_spill_needs_a_slot_per_page(self):
        with self.assertRaisesRegex(ValueError, "slots"):
            L2ExtSpill(
                prefill_epoch=1,
                grant_epoch=2,
                reply_endpoint="tcp://10.0.0.1:4000",
                seq=1,
                uuid=3,
                endpoint="h:1",
                pages=[1, 2],
                slots=[0],
            )

    def test_fill_window_needs_its_uuid(self):
        with self.assertRaisesRegex(ValueError, "swa_uuid"):
            L2ExtFill(
                prefill_epoch=1,
                grant_epoch=2,
                reply_endpoint="e",
                seq=1,
                uuid=3,
                slots=[0],
                swa_slots=[1],
            )

    def test_refusal_carries_no_share_and_unknown_fields_are_rejected(self):
        refusal = L2ExtGrant(
            prefill_epoch=1, decode_epoch=2, decode_endpoint="tcp://d:1", refused="x"
        )
        self.assertEqual(L2ExtGrant.from_frames(refusal.to_frames()), refusal)
        self.assertNotIn(b"num_pages", refusal.to_frames()[1])
        payload = (
            b'{"prefill_epoch": 1, "decode_epoch": 2, "decode_endpoint": "e", "x": 1}'
        )
        with self.assertRaises(ValueError):
            L2ExtGrant.from_frames([MessageTag.L2EXT_GRANT, payload])


if __name__ == "__main__":
    unittest.main()
