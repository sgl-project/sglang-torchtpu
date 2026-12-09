"""Unit tests for the decode slab of the L2 extension (l2_extension/decode_slab.py)
and the raiden channel it serves over (raiden/l2_extension_channel.py).

A prefill rank and a decode rank talk over a fake network; the native host
transfers copy real bytes, so a spill into the slab and the fill back are
checked byte for byte.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec

from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.l2_extension import decode_slab
from sglang_tpu.disaggregation.l2_extension.startup_validation import (
    UnsupportedL2ExtensionConfig,
)
from sglang_tpu.disaggregation.raiden.l2_extension_channel import (
    L2ExtensionChannel,
    l2_resharding_refusal,
    l2_switch_mismatch,
)
from sglang_tpu.disaggregation.raiden.serde import (
    L2ExtFill,
    L2ExtGrant,
    L2ExtGrantReq,
    L2ExtRelease,
    L2ExtSpill,
    L2ExtSpillDone,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    supported_engine,
)
from sglang_tpu.testing.l2_extension import (
    ByteTransfers,
    FakeByteTransfer,
    FakeClock,
    FakeNetwork,
    PythonCoreAsNative,
    bare_manager,
    fake_slab,
    host_pool_on,
    l2_engine,
    validate_l2_engine_as,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PREFILL_EPOCH = 0xABC
TAG = "model@/abc"


class SlabFixture:
    def setUp(self):
        self.clock = FakeClock()
        self.network = FakeNetwork()
        self.transfers = ByteTransfers()
        self.pd_in_flight = 0
        self.prefill = bare_manager(network=self.network, ip="10.0.0.1", port=4000)
        self.decode = bare_manager(network=self.network, ip="10.0.0.2", port=5000)
        self.channel: L2ExtensionChannel = self.prefill.l2_extension_channel
        self.slab = self._slab()
        self.decode_endpoint = self.decode.l2_extension_channel.reply_endpoint()
        # The prefill's own host pools, which spills read from and fills land in.
        self.host = FakeByteTransfer(self.transfers, "10.0.0.1:7000", 32)
        self.swa_host = FakeByteTransfer(self.transfers, "10.0.0.1:7001", 32)
        self.channel.bind_host_pools(
            host_pool_on(self.host), host_pool_on(self.swa_host)
        )

    def _slab(self, **kwargs):
        kwargs.setdefault("swa_pages", 8)
        return fake_slab(
            network=self.network,
            transfers=self.transfers,
            clock=self.clock,
            channel=self.decode.l2_extension_channel,
            pd_in_flight=lambda: self.pd_in_flight,
            **kwargs,
        )

    def ask_grant(self, *, channel=None, epoch=PREFILL_EPOCH, tag=TAG) -> L2ExtGrant:
        channel = channel or self.channel
        channel.send(
            self.decode_endpoint,
            L2ExtGrantReq(
                prefill_epoch=epoch,
                reply_endpoint=channel.reply_endpoint(),
                format_tag=tag,
            ),
        )
        self.slab.step()
        return channel.grants()[self.decode_endpoint][0]

    def spill(self, grant, *, seq=1, pages=(3, 4), slots=(0, 1), swa=((), ())):
        spill = L2ExtSpill(
            prefill_epoch=PREFILL_EPOCH,
            grant_epoch=grant.grant_epoch,
            reply_endpoint="tcp://10.0.0.1:4000",
            seq=seq,
            uuid=100 + seq,
            endpoint=self.host.endpoint,
            pages=list(pages),
            slots=list(slots),
            swa_endpoint=self.swa_host.endpoint if swa[0] else "",
            swa_pages=list(swa[0]),
            swa_slots=list(swa[1]),
        )
        self.host.register_read(f"s{seq}", spill.uuid, spill.pages)
        if swa[0]:
            self.swa_host.register_read(f"s{seq}:swa", spill.uuid, spill.swa_pages)
        self.channel.send_spill(self.decode_endpoint, spill)
        self.slab.step()
        return spill

    def slab_pools(self):
        full, swa = self.slab._pools
        return full.transfer, swa.transfer if swa is not None else None


class TestSlabGrants(SlabFixture, CustomTestCase):
    def test_first_prefill_gets_the_first_share(self):
        grant = self.ask_grant()
        self.assertEqual(grant.refused, "")
        self.assertEqual((grant.first_page, grant.num_pages), (0, 8))
        self.assertEqual((grant.swa_first_page, grant.swa_num_pages), (0, 4))
        self.assertEqual(grant.decode_epoch, 0xD1)
        self.assertEqual(grant.endpoint, "10.0.0.2:9100")

    def test_heartbeat_renews_the_same_grant(self):
        first = self.ask_grant()
        self.clock.advance(decode_slab.LEASE_S - 1)
        again = self.ask_grant()
        self.clock.advance(decode_slab.LEASE_S - 1)
        self.slab.step()
        self.assertEqual(again.grant_epoch, first.grant_epoch)
        self.assertEqual(self.ask_grant().grant_epoch, first.grant_epoch)

    def test_second_prefill_gets_the_next_share_and_a_third_is_refused(self):
        self.ask_grant()
        other = bare_manager(network=self.network, ip="10.0.0.3", port=4000)
        grant = self.ask_grant(channel=other.l2_extension_channel, epoch=7)
        self.assertEqual(grant.first_page, 8)
        third = bare_manager(network=self.network, ip="10.0.0.4", port=4000)
        refused = self.ask_grant(channel=third.l2_extension_channel, epoch=8)
        self.assertIn("SGLANG_L2_EXT_DECODE_SHARES", refused.refused)
        self.assertEqual(refused.num_pages, 0)

    def test_other_kv_format_is_refused(self):
        grant = self.ask_grant(tag="other@/def")
        self.assertIn("KV format", grant.refused)

    def test_lease_expiry_issues_a_new_grant(self):
        first = self.ask_grant()
        self.clock.advance(decode_slab.LEASE_S + 1)
        self.slab.step()
        self.assertEqual(self.slab.stats["expired"], 1)
        self.assertNotEqual(self.ask_grant().grant_epoch, first.grant_epoch)

    def test_new_incarnation_waits_for_the_old_ones_reads(self):
        """A restarted prefill rank must not get slots the old one's read may
        still write."""
        self.slab = self._slab(shares=1)
        first = self.ask_grant()
        self.spill(first)
        refused = self.ask_grant(epoch=PREFILL_EPOCH + 1)
        self.assertNotEqual(refused.refused, "")
        self.slab_pools()[0].complete_reads()
        self.slab.step()
        grant = self.ask_grant(epoch=PREFILL_EPOCH + 1)
        self.assertEqual(grant.refused, "")
        self.assertNotEqual(grant.grant_epoch, first.grant_epoch)

    def test_release_frees_the_share(self):
        self.slab = self._slab(shares=1)
        self.ask_grant()
        self.channel.send(
            self.decode_endpoint,
            L2ExtRelease(
                prefill_epoch=PREFILL_EPOCH,
                reply_endpoint=self.channel.reply_endpoint(),
            ),
        )
        other = bare_manager(network=self.network, ip="10.0.0.3", port=4000)
        grant = self.ask_grant(channel=other.l2_extension_channel, epoch=9)
        self.assertEqual(grant.refused, "")


class TestSlabSpills(SlabFixture, CustomTestCase):
    def test_spill_reads_into_the_share_and_answers_once_settled(self):
        self.host.pages[3] = 3
        self.host.pages[4] = 4
        grant = self.ask_grant()
        self.spill(grant)
        full, _ = self.slab_pools()
        self.assertIsNone(self.channel.spill_done(1))
        full.complete_reads()
        self.slab.step()
        self.assertEqual(self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=True))
        self.assertEqual(full.pages[0].tolist(), [3] * 8)
        self.assertEqual(full.pages[1].tolist(), [4] * 8)

    def test_second_share_writes_its_own_pages(self):
        self.ask_grant()
        other = bare_manager(network=self.network, ip="10.0.0.3", port=4000)
        grant = self.ask_grant(channel=other.l2_extension_channel, epoch=7)
        spill = L2ExtSpill(
            prefill_epoch=7,
            grant_epoch=grant.grant_epoch,
            reply_endpoint=other.l2_extension_channel.reply_endpoint(),
            seq=1,
            uuid=5,
            endpoint=self.host.endpoint,
            pages=[3],
            slots=[2],
        )
        other.l2_extension_channel.send_spill(self.decode_endpoint, spill)
        self.slab.step()
        read = next(iter(self.slab_pools()[0].reads.values()))
        self.assertEqual(read["local"], [8 + 2])

    def test_slot_outside_the_share_is_declined(self):
        grant = self.ask_grant()
        self.spill(grant, slots=(7, 8))
        self.assertEqual(self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=False))
        self.assertEqual(self.slab_pools()[0].reads, {})

    def test_spill_of_an_unknown_grant_starts_no_read_and_is_answered(self):
        """A share issued anew (or fenced) must not take writes meant for the
        old one, and the prefill must learn at once that its slots were not
        written."""
        grant = self.ask_grant()
        self.spill(msgspec.structs.replace(grant, grant_epoch=12345))
        self.assertEqual(self.slab_pools()[0].reads, {})
        self.assertEqual(
            self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=False, deferred=True)
        )

    def test_spill_waits_while_the_rank_receives_pd_kv(self):
        grant = self.ask_grant()
        self.pd_in_flight = 2
        self.spill(grant)
        self.assertEqual(self.slab_pools()[0].reads, {})
        self.assertEqual(self.slab.stats["paced_pd"], 1)
        self.pd_in_flight = 1
        self.slab.step()
        self.assertEqual(len(self.slab_pools()[0].reads), 1)

    def test_rate_cap_spaces_spill_reads(self):
        # 16 bytes per second: one two-page spill (16 bytes) per second.
        self.slab = self._slab(swa_pages=0, rx_bytes_per_s=16)
        grant = self.ask_grant()
        self.spill(grant, seq=1, pages=(1, 2), slots=(0, 1))
        self.spill(grant, seq=2, pages=(3, 4), slots=(2, 3))
        self.assertEqual(len(self.slab_pools()[0].reads), 1)
        self.clock.advance(1.0)
        self.slab.step()
        self.assertEqual(len(self.slab_pools()[0].reads), 2)

    def test_spill_queued_past_its_deadline_is_deferred(self):
        grant = self.ask_grant()
        self.pd_in_flight = 5
        self.spill(grant)
        self.clock.advance(
            tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get() / 2 + 1
        )
        self.slab.step()
        self.assertEqual(
            self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=False, deferred=True)
        )

    def test_failed_read_answers_declined(self):
        grant = self.ask_grant()
        self.spill(grant)
        self.slab_pools()[0].complete_reads(fail=True)
        self.slab.step()
        self.assertEqual(self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=False))

    def test_window_read_that_cannot_start_declines_after_the_full_read(self):
        grant = self.ask_grant()
        _, swa = self.slab_pools()
        swa.read_error = RuntimeError("no window")
        self.spill(grant, swa=((5,), (0,)))
        self.slab.step()
        self.assertIsNone(self.channel.spill_done(1))
        self.slab_pools()[0].complete_reads()
        self.slab.step()
        self.assertEqual(self.channel.spill_done(1), L2ExtSpillDone(seq=1, ok=False))


class TestSlabFills(SlabFixture, CustomTestCase):
    def fill(self, grant, *, seq=9, slots=(0, 1), swa_slots=()):
        fill = L2ExtFill(
            prefill_epoch=PREFILL_EPOCH,
            grant_epoch=grant.grant_epoch,
            reply_endpoint="tcp://10.0.0.1:4000",
            seq=seq,
            uuid=500 + seq,
            slots=list(slots),
            swa_uuid=600 + seq if swa_slots else 0,
            swa_slots=list(swa_slots),
        )
        self.channel.send_fill(self.decode_endpoint, fill)
        self.slab.step()
        return fill

    def test_fill_registers_the_share_slots(self):
        grant = self.ask_grant()
        self.fill(grant)
        self.assertTrue(self.channel.fill_ready(9))
        full, _ = self.slab_pools()
        self.assertEqual(full.registrations[509], ("l2f:abc:9", [0, 1]))

    def test_fill_of_an_unknown_grant_is_refused_at_once(self):
        """A restarted decode must not leave a request waiting for its fill."""
        grant = self.ask_grant()
        self.fill(msgspec.structs.replace(grant, grant_epoch=12345))
        self.assertIs(self.channel.fill_ready(9), False)

    def test_fill_outside_the_share_is_refused(self):
        grant = self.ask_grant()
        self.fill(grant, slots=(8,))
        self.assertFalse(self.channel.fill_ready(9))

    def test_spill_into_slots_a_fill_still_serves_waits(self):
        grant = self.ask_grant()
        self.fill(grant, slots=(0,))
        self.spill(grant, pages=(3,), slots=(0,))
        full, _ = self.slab_pools()
        self.assertEqual(full.reads, {})
        full.expire_registrations()
        self.slab.step()
        self.assertEqual(len(full.reads), 1)

    def test_round_trip_is_byte_exact_with_the_window(self):
        """Pages spilled from the prefill's host pools come back unchanged
        into other host pages, full KV and window alike."""
        self.host.pages[3] = 31
        self.host.pages[4] = 41
        self.swa_host.pages[6] = 61
        grant = self.ask_grant()
        self.spill(grant, pages=(3, 4), slots=(5, 2), swa=((6,), (3,)))
        full, swa = self.slab_pools()
        full.complete_reads()
        swa.complete_reads()
        self.slab.step()
        self.assertTrue(self.channel.spill_done(1).ok)
        self.fill(grant, slots=(5, 2), swa_slots=(3,))
        self.assertTrue(self.channel.fill_ready(9))
        self.assertTrue(
            self.channel.start_host_read("7#l2f", 509, grant.endpoint, [5, 2], [20, 21])
        )
        self.assertTrue(
            self.channel.start_host_read(
                "7#l2fs", 609, grant.swa_endpoint, [3], [22], swa=True
            )
        )
        self.host.complete_reads()
        self.swa_host.complete_reads()
        self.channel.drain_host_reads()
        self.assertTrue(self.channel.poll_host_reads(["7#l2f", "7#l2fs"]))
        self.assertEqual(self.host.pages[20].tolist(), [31] * 8)
        self.assertEqual(self.host.pages[21].tolist(), [41] * 8)
        self.assertEqual(self.swa_host.pages[22].tolist(), [61] * 8)
        self.slab.step()
        self.assertEqual(self.slab._ops, [])


class TestSlabSizing(CustomTestCase):
    def test_window_pages_follow_the_full_pages_by_count_within_the_budget(self):
        """Window slots sized by device bytes held about 46 windows for some
        70 stored segments on TPU; by count they keep up with the segments."""
        full, swa = decode_slab.slab_page_counts(
            budget_bytes=8e9,
            full_page_bytes=1_114_112,
            swa_page_bytes=3_768_320,
            full_pages_per_window_page=8,
        )
        self.assertEqual(swa, full // 8)
        self.assertLessEqual(full * 1_114_112 + swa * 3_768_320, 8e9)
        self.assertGreater(swa, 600)

    def test_full_only_model_spends_the_whole_budget_on_full_pages(self):
        self.assertEqual(
            decode_slab.slab_page_counts(
                budget_bytes=1000,
                full_page_bytes=10,
                swa_page_bytes=0,
                full_pages_per_window_page=8,
            ),
            (100, 0),
        )


class TestStartupValidation(CustomTestCase):
    def test_decode_needs_neither_radix_cache_nor_hicache(self):
        """The decode only lends RAM: its own prefix cache is a separate
        choice."""
        engine = supported_engine()
        engine.scheduler.server_args.enable_hierarchical_cache = False
        engine.disagg.disaggregation_decode_enable_radix_cache = False
        with tpu_envs.SGLANG_L2_EXT_DECODE_SIZE_GB.override(48.0):
            validate_l2_engine_as(engine, role="decode")

    def test_decode_without_a_slab_size_is_refused(self):
        with self.assertRaisesRegex(UnsupportedL2ExtensionConfig, "SIZE_GB"):
            validate_l2_engine_as(supported_engine(), role="decode")

    def _with_drafter(self, *, draft_pool=None, plan_mode=HiCacheDraftMode.NONE):
        engine = l2_engine()
        engine.scheduler.spec_algorithm = SimpleNamespace(
            is_none=lambda: False, supports_target_verify_for_draft=lambda: True
        )
        engine.scheduler.draft_worker = SimpleNamespace(
            primary_draft_kv_pool=draft_pool,
            hicache_draft_plan=SimpleNamespace(mode=plan_mode, device_pools=()),
        )
        return engine

    def test_prefill_drafter_that_reads_the_target_kv_is_accepted(self):
        """Target-verified drafting keeps no KV of its own, so moving the target's
        pages moves everything a resumed request needs."""
        validate_l2_engine_as(self._with_drafter())

    def test_prefill_drafter_with_its_own_kv_is_refused(self):
        with self.assertRaisesRegex(UnsupportedL2ExtensionConfig, "draft KV"):
            validate_l2_engine_as(self._with_drafter(draft_pool=object()))

    def test_prefill_on_a_native_core_with_a_host_tier_is_accepted(self):
        engine = l2_engine()
        engine.scheduler.tree_cache.tree_core = MagicMock(spec=PythonCoreAsNative)
        validate_l2_engine_as(engine)

    def test_prefill_on_a_core_without_a_host_tier_is_refused(self):
        engine = l2_engine()
        engine.scheduler.tree_cache.tree_core = MagicMock(spec=["has_swa_host_pool"])
        with self.assertRaisesRegex(UnsupportedL2ExtensionConfig, "host tier"):
            validate_l2_engine_as(engine)

    def test_prefill_with_write_back_hicache_is_refused(self):
        engine = l2_engine()
        engine.memory.hicache_write_policy = "write_back"
        with self.assertRaisesRegex(UnsupportedL2ExtensionConfig, "write_back"):
            validate_l2_engine_as(engine)

    def test_prefill_without_hicache_is_refused(self):
        engine = l2_engine()
        engine.scheduler.server_args.enable_hierarchical_cache = False
        with self.assertRaisesRegex(
            UnsupportedL2ExtensionConfig, "enable-hierarchical-cache"
        ):
            validate_l2_engine_as(engine)


class TestBothOffloads(CustomTestCase):
    def test_both_offload_switches_are_refused(self):
        with tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.override(True):
            with self.assertRaisesRegex(UnsupportedL2ExtensionConfig, "set one only"):
                validate_l2_engine_as(l2_engine())


class TestSwitchAgreement(CustomTestCase):
    def test_one_sided_switch_names_both_roles(self):
        with tpu_envs.SGLANG_ENABLE_PREFILL_L2_EXTENSION.override(True):
            self.assertIn("this engine", l2_switch_mismatch(decode_enabled=False))
            self.assertIsNone(l2_switch_mismatch(decode_enabled=True))
            self.assertIn("resharding", l2_resharding_refusal(decode_enabled=True))
        self.assertIsNone(l2_resharding_refusal(decode_enabled=False))


if __name__ == "__main__":
    unittest.main()
