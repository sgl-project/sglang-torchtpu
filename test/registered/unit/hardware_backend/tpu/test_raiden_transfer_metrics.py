"""CPU tests for Raiden KV transfer metrics."""

import inspect
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

import sglang.srt.observability.req_time_stats as rts
from sglang.srt.disaggregation.base.conn import KVPoll, KVTransferMetric
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import patches
from sglang_tpu.disaggregation.raiden.common import RaidenKVCacheGroups
from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager, RaidenKVSender
from sglang_tpu.disaggregation.raiden.pool_transfer import RaidenPoolTransfer

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRaidenKVTransferMetrics(CustomTestCase):
    def _make_sender(self):
        manager = Mock()
        manager.is_dummy_cp_rank = False
        manager.chunked_transfer = True
        manager.kv_item_lens_sum = 1 << 30
        manager.state_item_lens_sum = 0
        manager.get_kv_replica_factor.return_value = 1
        manager._swa_blocks_from_state_indices.return_value = []
        manager.append_send_blocks.side_effect = [0, 1]
        manager.is_aborted.return_value = False
        manager.is_failed.return_value = False
        manager.is_send_done.return_value = True
        # No raiden finish time: falls back to the poll time.
        manager.send_done_time.return_value = None
        manager.check_status.return_value = KVPoll.Transferring

        sender = object.__new__(RaidenKVSender)
        sender.kv_mgr = manager
        sender.bootstrap_room = 7
        sender.aux_index = None
        sender.conclude_state = None
        sender._transfer_metric = KVTransferMetric()
        sender._transfer_num_kv_indices = 0
        sender._transfer_num_state_indices = 0
        sender.num_kv_indices = 2
        sender._last_chunk = False
        sender._started = False
        sender._transfer_start_time = None
        return sender

    def test_latency_spans_first_chunk_through_request_completion(self):
        sender = self._make_sender()

        sender.should_send_kv_chunk(1, last_chunk=False)
        with patch(
            "sglang_tpu.disaggregation.raiden.conn.time.perf_counter",
            return_value=10.0,
        ):
            sender.send([3])

        sender.should_send_kv_chunk(1, last_chunk=True)
        sender.send([4])
        with patch(
            "sglang_tpu.disaggregation.raiden.conn.time.perf_counter",
            return_value=14.0,
        ):
            self.assertEqual(sender.poll(), KVPoll.Success)

        metric = sender.get_transfer_metric()
        self.assertEqual(metric.transfer_total_bytes, 2 << 30)
        self.assertEqual(metric.transfer_latency_s, 4.0)
        self.assertEqual(
            metric.transfer_total_bytes / (1 << 30) / metric.transfer_latency_s,
            0.5,
        )

    def test_status_success_also_records_transfer_latency(self):
        sender = self._make_sender()
        sender._transfer_start_time = 10.0
        sender.kv_mgr.is_send_done.return_value = False
        sender.kv_mgr.check_status.return_value = KVPoll.Success

        with patch(
            "sglang_tpu.disaggregation.raiden.conn.time.perf_counter",
            return_value=14.0,
        ):
            self.assertEqual(sender.poll(), KVPoll.Success)

        self.assertEqual(sender.get_transfer_metric().transfer_latency_s, 4.0)

    def test_terminal_poll_does_not_overwrite_transfer_latency(self):
        sender = self._make_sender()
        sender._transfer_start_time = 10.0

        with patch(
            "sglang_tpu.disaggregation.raiden.conn.time.perf_counter",
            return_value=14.0,
        ):
            self.assertEqual(sender.poll(), KVPoll.Success)

        with patch(
            "sglang_tpu.disaggregation.raiden.conn.time.perf_counter"
        ) as perf_counter:
            self.assertEqual(sender.poll(), KVPoll.Success)
            perf_counter.assert_not_called()

        self.assertEqual(sender.get_transfer_metric().transfer_latency_s, 4.0)


class TestPrefillTransferStageEndsAtRaidenFinish(CustomTestCase):
    """The TPU patch ends prefill_transfer_kv_cache at raiden's finish time."""

    ENTRY, POLL_TIME = 10.0, 14.0

    def setUp(self):
        mixin = SchedulerDisaggregationPrefillMixin
        orig_poll = mixin.process_disagg_prefill_transfer_queue
        self.shared_poll = orig_poll
        orig_set = rts.SchedulerReqTimeStats.set_prefill_kv_transfer_finish_time

        def restore():
            mixin.process_disagg_prefill_transfer_queue = orig_poll
            rts.SchedulerReqTimeStats.set_prefill_kv_transfer_finish_time = orig_set
            patches._prefill_transfer_finish_from_raiden_patched = False

        self.addCleanup(restore)

        # Minimal stand-in for the shared poll: stamps each finished request.
        def poll(self, rids_to_check=None):
            for req in self.disagg_prefill_transfer_queue:
                req.time_stats.set_prefill_kv_transfer_finish_time()
            return list(self.disagg_prefill_transfer_queue)

        mixin.process_disagg_prefill_transfer_queue = poll
        patches._prefill_transfer_finish_from_raiden_patched = False
        patches._patch_prefill_transfer_finish_from_raiden()

    def _observed_stage(self, sender):
        stats = rts.SchedulerReqTimeStats(disagg_mode=rts.DisaggregationMode.PREFILL)
        stats.enable_metrics = True
        stats.metrics_collector = MagicMock()
        stats.set_prefill_transfer_queue_entry_time(self.ENTRY)
        scheduler = SimpleNamespace(
            disagg_prefill_transfer_queue=[
                SimpleNamespace(time_stats=stats, disagg_kv_sender=sender)
            ]
        )
        with patch.object(rts.time, "perf_counter", return_value=self.POLL_TIME):
            SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue(
                scheduler
            )
        observe = stats.metrics_collector.observe_per_stage_req_latency
        observe.assert_called_once()
        stage, latency = observe.call_args.args
        self.assertEqual(stage, "prefill_transfer_kv_cache")
        return latency

    @staticmethod
    def _raiden_sender(finish):
        sender = object.__new__(RaidenKVSender)
        sender.transfer_finish_time = finish
        return sender

    def test_stage_ends_at_raidens_finish(self):
        self.assertAlmostEqual(self._observed_stage(self._raiden_sender(11.5)), 1.5)

    def test_other_backends_and_unrecorded_finishes_keep_the_poll_time(self):
        for sender in (Mock(), self._raiden_sender(None)):
            with self.subTest(sender=sender):
                self.assertAlmostEqual(self._observed_stage(sender), 4.0)

    def test_finish_before_the_queue_entry_observes_zero(self):
        self.assertEqual(self._observed_stage(self._raiden_sender(9.9)), 0.0)

    def test_shared_poll_still_stamps_without_a_time(self):
        """The patch relies on this call; if it changes, the stage silently
        falls back to the poll time."""
        source = inspect.getsource(self.shared_poll)
        self.assertIn("req.time_stats.set_prefill_kv_transfer_finish_time()", source)


def _make_minimal_pipeline_transfer(
    *,
    page_size: int = 256,
    max_transfer_pages: int = 64,
    stripe=None,
    has_side: bool = True,
    owns_pages: bool = True,
):
    transfer = object.__new__(RaidenPoolTransfer)
    transfer.lock = threading.RLock()
    transfer.admission = Mock()
    transfer.producer = True
    transfer.rank = 0
    transfer.workers = 8
    transfer.stage_tp = 1
    transfer.head_shard = None
    transfer.stripe = stripe
    transfer.early_parts = False
    transfer.stage_parts = False
    transfer.max_transfer_pages = max_transfer_pages
    transfer.pools = [{"tag": "fa.l0", "block_stride_bytes": 1 << 20}]
    transfer.tensors = [torch.empty((4, 1 << 18), dtype=torch.float32)]
    transfer.draft_kv_heads = None
    transfer.draft_swa_kv_heads = None
    transfer.engine = object()
    transfer.unit = SimpleNamespace(data_name="prefill")
    transfer.unit_fields = {"data_name": "prefill"}
    transfer.controller = "127.0.0.1:9000"
    transfer.client = Mock()
    transfer.ring = None
    transfer.side = (
        SimpleNamespace(
            family=SimpleNamespace(
                count_key="swa",
                controller_key="swa_controller",
                unit_key="swa_unit",
                twin_req_id=lambda req_id: f"swa:{req_id}",
                twin_uuid=lambda req_id: 99,
                spans=lambda *_args, **_kwargs: [],
                label="sliding-window",
            ),
            controller="127.0.0.1:9001",
            unit=SimpleNamespace(data_name="prefill-swa"),
            unit_fields={"data_name": "prefill-swa"},
            client=Mock(),
            tags=["swa.l0"],
            registered=set(),
            ring_registered=set(),
            ring_empty=set(),
            settled=set(),
            book=Mock(),
        )
        if has_side
        else None
    )
    transfer.sent = {}
    transfer.early = {}
    transfer.stage = {}
    transfer.replies = {}
    transfer.release_requests = {}
    transfer.receives = {}
    transfer.cleared = set()
    transfer.done_send = set()
    transfer.done_recv = set()
    transfer.failed = set()
    transfer.retired = set()
    transfer._transferred_page_counts = {}
    mgr = Mock()
    mgr.pp_rank = 0
    mgr.pp_size = 8
    mgr.attn_tp_rank = 0
    mgr.attn_tp_size = 1
    mgr._timeout_s = 60.0
    mgr._state_lock = threading.Lock()
    mgr._aborted = set()
    mgr.kv_args = SimpleNamespace(page_size=page_size, total_kv_head_num=8)
    mgr._send_multipart_locked = Mock()
    transfer.manager = mgr
    transfer._owns_pages = lambda full, room: bool(full) and owns_pages
    return transfer


def _make_pipeline_mgr(
    transfer: RaidenPoolTransfer,
    *,
    kv_item_lens_sum: int = 1 << 20,
    state_item_lens_sum: int = 3 << 20,
) -> RaidenKVManager:
    mgr = object.__new__(RaidenKVManager)
    mgr._pipeline = transfer
    mgr._status_lock = threading.Lock()
    mgr.request_status = {}
    mgr.failure_lock = threading.Lock()
    mgr.failure_records = {}
    mgr.deferred_bootstrap = None
    mgr._staging_ctx = None
    mgr._maybe_ack_drained_abort = lambda r: None
    mgr.kv_item_lens_sum = kv_item_lens_sum
    mgr.state_item_lens_sum = state_item_lens_sum
    mgr.get_kv_replica_factor = lambda: 1
    mgr.mark_room_cleared = lambda r: None
    mgr.clear_room = lambda r: transfer.clear(r)
    return mgr


@pytest.mark.parametrize(
    ("total_full", "prefix_pages", "max_transfer_pages", "side_pages", "expected_full"),
    [
        # Cold miss: all 150 pages sliced into 64 + 64 + 22 closing.
        (150, 0, 64, 9, 150),
        # Partial decode radix hit: skip 100 pages, move 50 closing pages.
        (150, 100, 64, 9, 50),
        # Partial hit still exceeding part cap: skip 50, move 150 (64 + 64 + 22).
        (200, 50, 64, 9, 150),
        # 100% decode full-KV hit: 0 full pages, 9 SWA pages still move.
        (150, 150, 64, 9, 0),
    ],
)
def test_pipeline_transfer_metric_counts_post_skip_pages_after_clear(
    total_full, prefix_pages, max_transfer_pages, side_pages, expected_full
):
    room = 42
    page_size = 256
    transfer = _make_minimal_pipeline_transfer(
        page_size=page_size, max_transfer_pages=max_transfer_pages
    )
    transfer.replies[room] = {
        "tcp://127.0.0.1:40000": {
            "attn_tp_size": 8,
            "prefix_len": prefix_pages * page_size,
            "ring": False,
        }
    }
    full_blocks = list(range(total_full))
    side_blocks = list(range(side_pages))

    with (
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.part_spans",
            return_value=[],
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_side_engine.register_twin"
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_ring_engine.register"
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_side_engine.settle_half",
            return_value=False,
        ),
    ):
        transfer.close_early(room, full_blocks, side_blocks)

    mgr = _make_pipeline_mgr(
        transfer, kv_item_lens_sum=1 << 20, state_item_lens_sum=3 << 20
    )

    sender = object.__new__(RaidenKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room = room
    sender.conclude_state = KVPoll.Success
    sender._transfer_metric = KVTransferMetric()
    # Simulate pre-skip count recorded during RaidenKVSender.send().
    sender._transfer_num_kv_indices = total_full
    sender._transfer_num_state_indices = side_pages
    sender._transfer_start_time = None

    # Scheduler clears sender BEFORE reading get_transfer_metric() (prefill.py:1517-1543).
    sender.clear()
    metric = sender.get_transfer_metric()
    assert metric.transfer_total_bytes == (
        expected_full * (1 << 20) + side_pages * (3 << 20)
    )
    # Subsequent clear() / take is idempotent and does not clobber latched counts.
    sender.clear()
    assert sender.get_transfer_metric().transfer_total_bytes == (
        expected_full * (1 << 20) + side_pages * (3 << 20)
    )


@pytest.mark.parametrize("call_poll_first", [False, True])
def test_pipeline_sender_snapshot_idempotent_across_poll_and_clear(call_poll_first):
    room = 99
    transfer = _make_minimal_pipeline_transfer()
    transfer._transferred_page_counts[room] = [12, 8]

    mgr = _make_pipeline_mgr(
        transfer, kv_item_lens_sum=1 << 20, state_item_lens_sum=5 << 20
    )
    mgr.is_dummy_cp_rank = False
    mgr._drain_engine = lambda: None
    mgr.check_status = lambda r: KVPoll.Transferring
    mgr.is_failed = lambda r: False
    mgr.is_send_done = lambda r: True
    mgr.send_done_time = lambda r: 15.0

    sender = object.__new__(RaidenKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room = room
    sender.conclude_state = None
    sender._transfer_metric = KVTransferMetric()
    sender._transfer_num_kv_indices = 300
    sender._transfer_num_state_indices = 8
    sender._transfer_start_time = 10.0

    if call_poll_first:
        assert sender.poll() == KVPoll.Success
    sender.clear()
    metric = sender.get_transfer_metric()
    assert metric.transfer_total_bytes == 12 * (1 << 20) + 8 * (5 << 20)


def test_pipeline_aborted_before_registration_reports_zero_bytes():
    room = 77
    transfer = _make_minimal_pipeline_transfer()
    mgr = _make_pipeline_mgr(
        transfer, kv_item_lens_sum=1 << 20, state_item_lens_sum=3 << 20
    )

    sender = object.__new__(RaidenKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room = room
    sender.conclude_state = KVPoll.Failed
    sender._transfer_metric = KVTransferMetric()
    sender._transfer_num_kv_indices = 400
    sender._transfer_num_state_indices = 9
    sender._transfer_start_time = None

    sender.clear()
    assert sender.get_transfer_metric().transfer_total_bytes == 0


@pytest.mark.parametrize(
    ("stripe", "owns_pages", "num_pages", "expected_full"),
    [
        (None, True, 10, 10),
        (None, False, 10, 0),
        ((0, 4), True, 10, 3),
        ((1, 4), True, 10, 3),
        ((2, 4), True, 10, 2),
        ((3, 4), True, 10, 2),
    ],
)
def test_pipeline_register_blocks_respects_stripe_and_ownership(
    stripe, owns_pages, num_pages, expected_full
):
    room = 55
    transfer = _make_minimal_pipeline_transfer(
        stripe=stripe, has_side=False, owns_pages=owns_pages
    )
    transfer.replies[room] = {
        "tcp://127.0.0.1:40000": {"attn_tp_size": 1, "prefix_len": 0, "ring": False}
    }
    with (
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.part_spans",
            return_value=[],
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_ring_engine.register"
        ),
    ):
        ok = transfer._register_blocks(
            room,
            req_id=str(room),
            uuid=room,
            full=list(range(num_pages)),
            side=[],
            with_side=False,
        )
    assert ok is True
    assert transfer.take_transferred_page_counts(room) == (expected_full, 0)


@pytest.mark.parametrize(
    ("num_target_swa", "num_draft_swa", "expected_state_item_lens_sum"),
    [
        # PP0: 5 target FP8 SWA layers (0.5 MiB/page each) -> 2.5 MiB/page.
        (5, 0, 5 * (512 << 10)),
        # PP1..PP6: 6 target FP8 SWA layers -> 3.0 MiB/page.
        (6, 0, 6 * (512 << 10)),
        # PP7: 5 target FP8 SWA + 5 draft BF16 SWA (1.0 MiB/page each) -> 7.5 MiB/page.
        (5, 5, 5 * (512 << 10) + 5 * (1 << 20)),
    ],
)
def test_set_kv_caches_state_item_lens_sum_includes_draft_swa_without_double_count(
    num_target_swa, num_draft_swa, expected_state_item_lens_sum
):
    mgr = object.__new__(RaidenKVManager)
    mgr._pipeline_enabled = False
    mgr._pipeline = None
    mgr._engine = object()
    mgr.kv_item_lens_sum = 2 * (512 << 10)
    # Upstream kv_args.state_item_lens only includes target SWA layers.
    mgr.state_item_lens_sum = num_target_swa * (512 << 10)

    target_swa = [
        torch.empty((2, 512 << 10), dtype=torch.uint8) for _ in range(num_target_swa)
    ]
    draft_swa = [
        torch.empty((2, 1 << 20), dtype=torch.uint8) for _ in range(num_draft_swa)
    ]
    full = [torch.empty((2, 512 << 10), dtype=torch.uint8) for _ in range(2)]
    groups = RaidenKVCacheGroups(
        full=full,
        swa=target_swa + draft_swa,
        full_layer_ids=[0, 1],
        swa_layer_ids=list(range(num_target_swa)) + list(range(num_draft_swa)),
        num_draft_swa=num_draft_swa,
    )
    with patch(
        "sglang_tpu.disaggregation.raiden.conn.kv_layout_of", return_value="fused"
    ):
        mgr.set_kv_caches(groups)

    assert mgr.state_item_lens_sum == expected_state_item_lens_sum
    # Outside pipeline mode, take_pipeline_transferred_page_counts returns None.
    assert mgr.take_pipeline_transferred_page_counts(123) is None


def test_pipeline_close_early_before_pipeline_req_counts_post_skip_after_close_again():
    """PP stages commonly call close_early() before Decode's PIPELINE_REQ
    arrives; _close_again() must re-slice by prefix_len before _register_blocks
    records transferred pages."""
    room = 108
    page_size = 256
    transfer = _make_minimal_pipeline_transfer(
        page_size=page_size, max_transfer_pages=64
    )
    full_blocks = list(range(180))
    side_blocks = list(range(9))

    # Stage closes early before Decode sends PIPELINE_REQ -> nothing registered yet.
    transfer.close_early(room, full_blocks, side_blocks)
    assert transfer._transferred_page_counts == {}

    # Decode arrives naming a 100-page prefix -> _close_again re-slices to 80 pages
    # (one 64-page part + 16-page closing transfer).
    transfer.replies[room] = {
        "tcp://127.0.0.1:40000": {
            "attn_tp_size": 8,
            "prefix_len": 100 * page_size,
            "ring": False,
        }
    }
    with (
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.part_spans",
            return_value=[],
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_side_engine.register_twin"
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_ring_engine.register"
        ),
        patch(
            "sglang_tpu.disaggregation.raiden.pool_transfer.pool_side_engine.settle_half",
            return_value=False,
        ),
    ):
        transfer._close_again(room)
        for part in transfer.early.get(room, {}).get("parts", []):
            transfer._reply_part(room, part)
        transfer._reply(room)

    assert transfer.take_transferred_page_counts(room) == (80, 9)


if __name__ == "__main__":
    unittest.main()
