"""Unit tests for TPU 1P1D decode host/prealloc/overlap/batch-fill optimizations."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import sglang.srt.disaggregation.decode as decode_mod
from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeReqToTokenPool,
    SchedulerDisaggregationDecodeMixin,
    alloc_for_decode_prealloc,
)
from sglang.srt.disaggregation.utils import _poll_with_failure_injection
from sglang.srt.managers.schedule_batch import ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager
from sglang_tpu.disaggregation.raiden.receiver import RaidenKVReceiver
from sglang_tpu.kv_free_fence import install_kv_free_fence

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE = 4


def _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8):
    """Build a SWATokenToKVPoolAllocator backed by TPU paged host-return allocators."""
    full_alloc = TpuPagedTokenToKVPoolAllocator(
        size=num_full_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    swa_alloc = TpuPagedTokenToKVPoolAllocator(
        size=num_swa_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    mapping = torch.full(
        ((num_full_pages + 1) * PAGE,), -1, dtype=torch.int32, device="cpu"
    )
    kvcache = SimpleNamespace(
        full_to_swa_index_mapping=mapping,
        swa_req_ring_size=None,
        translate_loc_from_full_to_swa=lambda idx: mapping[idx.long()],
    )
    alloc = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
    alloc._size_full = num_full_pages * PAGE
    alloc._size_swa = num_swa_pages * PAGE
    alloc.page_size = PAGE
    alloc.dtype = torch.bfloat16
    alloc.device = "cpu"
    alloc._kvcache = kvcache
    alloc._swa_req_ring = False
    alloc.full_attn_allocator = full_alloc
    alloc.swa_attn_allocator = swa_alloc
    alloc.full_to_swa_index_mapping = mapping
    alloc.draft_swa_sidecar = None
    alloc.kv_free_fence = None
    return alloc


class TestTpu1P1DHostPrealloc(CustomTestCase):
    def test_swa_tail_prealloc_pure_host_no_device_transfer_and_respects_fence(self):
        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        sync_log = []
        fence = install_kv_free_fence(
            alloc,
            synchronize_device=lambda: sync_log.append("sync"),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        pool = DecodeReqToTokenPool(
            size=4,
            max_context_len=32,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        storage = StaticKVStorage(pool, alloc)

        # Hold 6 full pages behind an in-flight forward so only 2 full pages are immediately free.
        busy_full = alloc.full_attn_allocator.alloc(6 * PAGE)
        fence.on_batch_formed()
        fence.on_forward_launched(SimpleNamespace(copy_done=None))
        alloc.full_attn_allocator.free(busy_full)

        orig_zeros = torch.zeros

        def _guard_zeros(*args, **kwargs):
            dev = kwargs.get("device")
            if dev is not None and str(dev) != "cpu":
                raise AssertionError(f"Unexpected non-CPU torch.zeros(device={dev})")
            return orig_zeros(*args, **kwargs)

        def _fail_h2d(*args, **kwargs):
            raise AssertionError("async_h2d must not be called on pure-host TPU prealloc")

        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "async_h2d", side_effect=_fail_h2d),
            patch("sglang.srt.mem_cache.allocator.swa.async_h2d", side_effect=_fail_h2d),
            patch("torch.zeros", side_effect=_guard_zeros),
        ):
            # 1) Fits in the 2 immediately free full pages -> zero device syncs, pure CPU result.
            req1 = SimpleNamespace(kv=ReqKvInfo())
            kv_loc1 = alloc_for_decode_prealloc(
                storage,
                alloc,
                req=req1,
                fill_len=2 * PAGE,
                delta_len=2 * PAGE,
                prefix_len=0,
                total_prefix_len=0,
                prefix_indices=None,
                uses_swa_tail=True,
                window_tails={"swa": PAGE},
                req_to_token_pool=pool,
            )
            self.assertIsNotNone(kv_loc1)
            self.assertEqual(kv_loc1.device.type, "cpu")
            self.assertEqual(kv_loc1.numel(), 2 * PAGE)
            self.assertEqual(sync_log, [])
            # Non-tail page cleared (0) in SWA mapping; tail page mapped to a valid SWA page (> 0).
            self.assertTrue(bool((alloc.full_to_swa_index_mapping[kv_loc1[:PAGE].long()] == 0).all()))
            self.assertTrue(bool((alloc.full_to_swa_index_mapping[kv_loc1[PAGE:].long()] > 0).all()))
            # None of the allocated pages came from the held in-flight set.
            self.assertFalse(
                set((kv_loc1[::PAGE] // PAGE).tolist())
                & set((busy_full[::PAGE] // PAGE).tolist())
            )

            # 2) Next allocation needs held pages -> KVFreeFence MUST trigger device sync first.
            req2 = SimpleNamespace(kv=ReqKvInfo())
            kv_loc2 = alloc_for_decode_prealloc(
                storage,
                alloc,
                req=req2,
                fill_len=PAGE,
                delta_len=PAGE,
                prefix_len=0,
                total_prefix_len=0,
                prefix_indices=None,
                uses_swa_tail=False,
                window_tails={},
                req_to_token_pool=pool,
            )
            self.assertEqual(kv_loc2.device.type, "cpu")
            self.assertEqual(sync_log, ["sync"])


class TestTpu1P1DMetadataHoldSkip(CustomTestCase):
    def _make_prealloc_queue(self, *, kv_free_fence=object(), use_overlap_streams=False, state_types=(StateType.SWA,), holds_state_slots=False, draft_kv_ring=None, enable_staging=False, enable_hisparse=False, storage=None):
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        alloc = _make_tpu_swa_allocator(num_full_pages=4, num_swa_pages=4)
        pool = DecodeReqToTokenPool(
            size=2,
            max_context_len=8,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=1,
        )
        if holds_state_slots:
            pool.holds_state_slots = True
        q.req_to_token_pool = pool
        q.token_to_kv_pool_allocator = alloc
        q.draft_kv_ring = draft_kv_ring
        q._defer_publish = False
        q._num_published_destinations = 0
        q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(alloc=lambda: 0)
        q.transfer_queue = SimpleNamespace(enable_staging=enable_staging)
        q.kv_manager = SimpleNamespace(kv_args=SimpleNamespace(state_types=list(state_types)))
        q.device_events = []

        class _FakeEvent:
            def __init__(self):
                q.device_events.append(self)

            def record(self, stream=None):
                pass

        q.scheduler = SimpleNamespace(
            enable_overlap=True,
            use_overlap_streams=use_overlap_streams,
            kv_free_fence=kv_free_fence,
            enable_hisparse=enable_hisparse,
            forward_stream=None,
            device_module=SimpleNamespace(Event=_FakeEvent),
        )
        q._storage_obj = storage if storage is not None else StaticKVStorage(pool, alloc)
        q._storage = lambda: q._storage_obj
        q._transfer_page_indices = lambda decode_req, kv_indices, page_size: np.array([1], dtype=np.int32)
        q._record_receive = lambda *a, **kw: None
        return q

    def _make_decode_req(self):
        sent = []
        recv = SimpleNamespace(send_metadata=lambda *a, **kw: sent.append((a, kw)))
        req = SimpleNamespace(
            kv=ReqKvInfo(),
            time_stats=SimpleNamespace(set_decode_transfer_queue_entry_time=lambda: None),
        )
        dr = SimpleNamespace(
            req=req,
            kv_receiver=recv,
            metadata_buffer_index=-1,
            pending_metadata=None,
            pending_receive=None,
            is_rebootstrap=False,
        )
        return dr, sent

    def test_skips_event_hold_when_kv_free_fence_covers_receive(self):
        q = self._make_prealloc_queue()
        dr, sent = self._make_decode_req()
        q._send_kv_metadata(dr, torch.arange(PAGE, dtype=torch.int32), PAGE, state_indices=[np.array([1])])
        self.assertEqual(len(q.device_events), 0)
        self.assertIsNone(dr.pending_metadata)
        self.assertEqual(len(sent), 1)

    def test_keeps_event_hold_whenever_any_safety_guard_fails(self):
        cases = [
            dict(kv_free_fence=None),
            dict(use_overlap_streams=True),
            dict(state_types=(StateType.SWA, StateType.MAMBA)),
            dict(holds_state_slots=True),
            dict(draft_kv_ring=object()),
            dict(enable_staging=True),
            dict(enable_hisparse=True),
        ]
        for kwargs in cases:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                q = self._make_prealloc_queue(**kwargs)
                dr, sent = self._make_decode_req()
                q._send_kv_metadata(dr, torch.arange(PAGE, dtype=torch.int32), PAGE)
                self.assertEqual(len(q.device_events), 1)
                self.assertIsNotNone(dr.pending_metadata)
                self.assertEqual(len(sent), 0)


class TestTpu1P1DAdmissionAndPolling(CustomTestCase):
    def test_eager_filter_admits_waiting_req_on_same_step(self):
        events = []

        class _FakeBatch:
            def __init__(self, reqs):
                self.reqs = list(reqs)
                self.batch_is_full = True

            def is_empty(self):
                return len(self.reqs) == 0

            def batch_size(self):
                return len(self.reqs)

            def filter_batch(self):
                events.append(("filter", len(self.reqs)))
                self.reqs = [r for r in self.reqs if not r.finished()]

            def merge_batch(self, other):
                events.append(("merge", len(self.reqs), len(other.reqs)))
                self.reqs.extend(other.reqs)

        r_live = SimpleNamespace(finished=lambda: False)
        r_done = SimpleNamespace(finished=lambda: True)
        r_new = SimpleNamespace(finished=lambda: False)
        running = _FakeBatch([r_live, r_done])

        def _get_new_prebuilt(rb):
            # Must see the already-filtered size (1 < 2), not 2!
            events.append(("prebuilt", rb.batch_size()))
            if rb.batch_size() < 2:
                return _FakeBatch([r_new])
            return None

        sched = SimpleNamespace(
            scheduler_stage_metrics=None,
            chunked_req=None,
            enable_hisparse=False,
            get_new_prebuilt_batch=_get_new_prebuilt,
            batch_result_processor=SimpleNamespace(process_batch_result_prebuilt=lambda b: None),
            update_running_batch=lambda rb: rb,
            dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b),
        )
        with patch.object(decode_mod, "set_schedule_time_batch", lambda b: None):
            plan = SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run(
                sched, running
            )
        self.assertEqual(plan.running_batch.batch_size(), 2)
        self.assertEqual(plan.running_batch.reqs, [r_live, r_new])
        self.assertEqual(events[0], ("filter", 2))
        self.assertEqual(events[1], ("prebuilt", 1))

    def test_process_decode_queue_polls_active_queues_on_tpu_only(self):
        def _run_step(is_tpu_flag, pre_len, xfr_len, avail_slots=1):
            calls = []
            sched = SimpleNamespace(
                scheduler_stage_metrics=None,
                enable_decode_hicache=False,
                tree_cache=SimpleNamespace(linker=None),
                req_to_token_pool=SimpleNamespace(available_size=lambda: avail_slots),
                disagg_decode_transfer_queue=SimpleNamespace(
                    queue=[object()] * xfr_len,
                    resolve_deferred_releases=lambda: None,
                    publish_pending_metadata=lambda: None,
                    move_transferred=lambda dst: calls.append("move_xfr") or [],
                ),
                disagg_decode_prealloc_queue=SimpleNamespace(
                    queue=[object()] * pre_len,
                    retracted_queue=[],
                    publish_pending_destinations=lambda: None,
                    move_resumed=lambda dst: None,
                ),
                waiting_queue=[],
                enable_hisparse=False,
                polling_count=1,  # next is 2, not divisible by 8
                polling_interval=8,
                _preallocate_new_requests=lambda: calls.append("prealloc"),
            )
            fake_disagg = SimpleNamespace(
                disaggregation_decode_enable_offload_kvcache=False,
                disaggregation_decode_host_receive_threshold=1,
                disaggregation_decode_polling_interval=8,
            )
            with (
                patch.object(decode_mod, "_is_tpu", is_tpu_flag),
                patch.object(decode_mod, "get_disagg", lambda: fake_disagg),
            ):
                SchedulerDisaggregationDecodeMixin.process_decode_queue(sched)
            return calls

        self.assertEqual(_run_step(True, 0, 0), [])
        self.assertEqual(_run_step(True, 1, 0, avail_slots=1), ["prealloc", "move_xfr"])
        self.assertEqual(_run_step(True, 1, 0, avail_slots=0), [])
        self.assertEqual(_run_step(True, 0, 1, avail_slots=0), ["prealloc", "move_xfr"])
        self.assertEqual(_run_step(False, 1, 1, avail_slots=1), [])

    def test_raiden_batched_poll_coalesces_drain_once(self):
        mgr = RaidenKVManager.__new__(RaidenKVManager)
        drain_count = [0]
        mgr._drain_engine = lambda: drain_count.__setitem__(0, drain_count[0] + 1)
        mgr.is_failed = lambda room: False
        mgr.check_status = lambda room: KVPoll.Transferring
        mgr.is_recv_done = lambda room: False
        mgr.maybe_start_pull = lambda room: False

        pollers = []
        for room in range(5):
            r = RaidenKVReceiver.__new__(RaidenKVReceiver)
            r.kv_mgr = mgr
            r.bootstrap_room = room
            r.conclude_state = None
            r.init_time = None
            r._started = False
            r._check_waiting_timeout = lambda: None
            r._check_handshake_timeout = lambda status: None
            pollers.append(r)

        polls = _poll_with_failure_injection(pollers)
        self.assertEqual(polls, [int(KVPoll.Transferring)] * 5)
        self.assertEqual(drain_count[0], 1)
        self.assertFalse(getattr(mgr, "_in_batched_poll", False))

    def test_filter_batch_skips_device_keep_indices_upload_for_cpu_batch(self):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

        batch = ScheduleBatch.__new__(ScheduleBatch)
        batch.device = "cpu"
        batch.model_config = SimpleNamespace(is_encoder_decoder=False)
        batch.reqs = [
            SimpleNamespace(finished=lambda: False, return_logprob=False, grammar=None, sampling_params=SimpleNamespace(top_k=-1), return_hidden_states=False, return_hidden_states_mode=CaptureHiddenMode.NULL),
            SimpleNamespace(finished=lambda: True, return_logprob=False, grammar=None, sampling_params=SimpleNamespace(top_k=-1), return_hidden_states=False, return_hidden_states_mode=CaptureHiddenMode.NULL),
        ]
        batch.multimodal_inputs = None
        batch.req_pool_indices_cpu = torch.tensor([1, 2], dtype=torch.int64)
        batch.req_pool_indices = torch.tensor([1, 2], dtype=torch.int64)
        batch.seq_lens = torch.tensor([10, 20], dtype=torch.int64)
        batch.seq_lens_cpu = torch.tensor([10, 20], dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor([10, 20], dtype=torch.int32)
        batch.input_ids = None
        batch.spec_info = None
        batch.beam_group = None

        seen_keep_devices = []
        batch.sampling_info = SimpleNamespace(
            sampling_params_on_cpu=True,
            penalizer_orchestrator=SimpleNamespace(is_required=False),
            logit_bias=None,
            watermark_keys=None,
            watermark_context_windows=None,
            watermark_enabled=None,
            filter_batch=lambda ki, ki_dev: seen_keep_devices.append(ki_dev.device.type),
            refresh_top_k_flags=lambda top_ks: None,
        )
        orig_to = torch.Tensor.to

        def _fail_to_tpu(self, *args, **kwargs):
            if args and str(args[0]).startswith("tpu"):
                raise AssertionError("filter_batch must not H2D keep_indices for CPU-resident batch")
            return orig_to(self, *args, **kwargs)

        batch.device = "tpu:0"
        with patch.object(torch.Tensor, "to", _fail_to_tpu):
            batch.filter_batch()
        self.assertEqual(len(batch.reqs), 1)
        self.assertEqual(batch.req_pool_indices.tolist(), [1])
        self.assertEqual(seen_keep_devices, ["cpu"])


if __name__ == "__main__":
    unittest.main()
