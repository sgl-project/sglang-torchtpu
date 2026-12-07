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


class TestTpu1P1DWave24HostOpt(CustomTestCase):
    def test_alloc_extend_vectorized_cpu_bs1_prefix0_matches_general(self):
        from sglang_tpu.allocator_tpu import alloc_extend_vectorized_cpu

        page_size = 512
        free_pages = torch.tensor(
            [17, 3, 42, 9, 100, 7, 55, 2, 88, 11, 200, 15, 31, 64, 5, 77, 19, 81],
            dtype=torch.int32,
        )
        for dtype in (torch.int32, torch.int64):
            for total in (0, 1, 511, 512, 513, 2048, 8192, 8705):
                with self.subTest(dtype=dtype, total=total):
                    out_fast = torch.full((max(total, 1),), -9, dtype=dtype)
                    alloc_extend_vectorized_cpu(
                        torch.tensor([0], dtype=torch.int64),
                        torch.tensor([total], dtype=torch.int64),
                        torch.tensor([-1], dtype=torch.int64),
                        free_pages,
                        out_fast,
                        page_size,
                    )
                    # Build exact reference via explicit per-token page math.
                    expected = [
                        int(free_pages[t // page_size]) * page_size + (t % page_size)
                        for t in range(total)
                    ]
                    self.assertEqual(out_fast[:total].tolist(), expected)

    def test_swa_tail_whole_page_clear_handles_partial_boundary(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod

        page_size = 8
        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=4)
        # Override page_size=8 allocator for partial-page boundary coverage.
        alloc = swa_mod.SWATokenToKVPoolAllocator.__new__(
            swa_mod.SWATokenToKVPoolAllocator
        )
        alloc._size_full = 8 * page_size
        alloc._size_swa = 4 * page_size
        alloc.page_size = page_size
        alloc.device = "cpu"
        alloc.dtype = torch.bfloat16
        alloc.need_sort = False
        alloc.free_pages = None
        alloc.release_pages = None
        alloc.free_group = None
        alloc.swa_free_group = []
        alloc.swa_page_ids_group = []
        alloc._swa_req_ring = False
        alloc.full_attn_allocator = TpuPagedTokenToKVPoolAllocator(
            alloc._size_full, page_size, torch.bfloat16, "cpu", None, False
        )
        alloc.swa_attn_allocator = TpuPagedTokenToKVPoolAllocator(
            alloc._size_swa, page_size, torch.bfloat16, "cpu", None, False
        )
        # Pre-pollute mapping with non-zero sentinel so stale entries must be cleared.
        alloc.full_to_swa_index_mapping = torch.cat(
            [
                torch.full((alloc._size_full + page_size,), 999, dtype=torch.int64),
                torch.tensor([-1], dtype=torch.int64),
            ]
        )
        alloc._kvcache = SimpleNamespace(
            full_to_swa_index_mapping=alloc.full_to_swa_index_mapping
        )
        ver_before = getattr(alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0)
        with patch.object(swa_mod, "_is_tpu", True):
            # extend=21 tokens (3 full pages), swa_tail=10 -> non_tail=11 (1 full page + 3 rem tokens)
            kv_loc = alloc.alloc_extend_swa_tail(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([21], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([21], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=21,
                swa_tail_len=10,
                return_host=True,
            )
        self.assertEqual(kv_loc.device.type, "cpu")
        self.assertEqual(
            getattr(alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0),
            ver_before + 1,
        )
        self.assertTrue(
            bool((alloc.full_to_swa_index_mapping[kv_loc[:11].long()] == 0).all())
        )
        self.assertTrue(
            bool((alloc.full_to_swa_index_mapping[kv_loc[11:].long()] > 0).all())
        )

    def test_shm_all_reduce_uint8_min_and_int32_flags_and_timeout(self):
        import ctypes
        import torch.distributed as dist
        import sglang.srt.disaggregation.utils as disagg_utils
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            ShmTagExchange,
        )

        # Fake 3-rank exchange verifying multi-chunk uint8 (85 > 40) and int32 MIN/MAX.
        class _FakeExchange:
            width = 8

            def __init__(self, peer_rows_fn):
                self.peer_rows_fn = peer_rows_fn
                self.calls = []

            def allgather(self, values, timeout_s=None):
                self.calls.append((list(values), timeout_s))
                return self.peer_rows_fn(values)

        # 85 uint8 elements across 3 chunks (40 + 40 + 5)
        r0 = [int(i % 5) for i in range(85)]
        r1 = [int((i + 2) % 5) for i in range(85)]
        r2 = [0 if i in (0, 39, 40, 84) else 4 for i in range(85)]
        expected_min = [min(a, b, c) for a, b, c in zip(r0, r1, r2)]

        def _pack_chunk(arr, off, m):
            words = []
            for i in range(0, m, 5):
                w = 0
                for j in range(min(5, m - i)):
                    w |= (arr[off + i + j] & 0xFF) << (8 * j)
                words.append(w)
            return words

        chunk_idx = [0]

        def _uint8_peers(my_words):
            off = chunk_idx[0] * 40
            m = min(40, 85 - off)
            chunk_idx[0] += 1
            return [my_words, _pack_chunk(r1, off, m), _pack_chunk(r2, off, m)]

        ex = _FakeExchange(_uint8_peers)
        t = torch.tensor(r0, dtype=torch.uint8)
        with patch.object(disagg_utils, "_get_disagg_poll_shm_exchange", return_value=ex):
            disagg_utils._all_reduce_min_bounded(t, group=object())
        self.assertEqual(t.tolist(), expected_min)
        self.assertEqual(len(ex.calls), 3)

        # int32 MIN and MAX including negative, zero, and boundary values across >8 elements.
        f0 = [-2**31, -5, 0, 1, 4, 100, 2**31 - 1, -1, 7, -42]
        f1 = [-10, -2**31, 3, 0, 2, 2**31 - 1, 50, -1, 2, 99]
        bias = 1 << 31
        for op, fn in ((dist.ReduceOp.MIN, min), (dist.ReduceOp.MAX, max)):
            c_idx = [0]

            def _int32_peers(my_words):
                off = c_idx[0] * 8
                c_idx[0] += 1
                peer_chunk = [v + bias for v in f1[off : off + len(my_words)]]
                return [my_words, peer_chunk]

            ex_f = _FakeExchange(_int32_peers)
            with (
                patch.object(disagg_utils, "_get_disagg_poll_shm_exchange", return_value=ex_f),
                patch.object(dist, "get_world_size", return_value=2),
            ):
                got = disagg_utils.all_reduce_flags(f0, group=object(), op=op)
            self.assertEqual(got, [fn(a, b) for a, b in zip(f0, f1)])

        # Real ShmTagExchange._wait_rows bounded timeout raises RuntimeError quickly.
        shm_ex = ShmTagExchange.__new__(ShmTagExchange)
        shm_ex.rows = 2
        shm_ex.width = 4
        shm_ex.seq = 1
        shm_ex.timeout_s = 1800.0
        shm_ex.table = (ctypes.c_int64 * (2 * 2 * 4))()
        with self.assertRaises(RuntimeError):
            shm_ex._wait_rows(base=0, n=1, tag=1, timeout_s=0.02)

    def test_raiden_sender_batched_poll_coalesces_drain_once(self):
        from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        drain_count = [0]
        mgr.is_dummy_cp_rank = False
        mgr.bootstrap_timeout = 60.0
        mgr._drain_engine = lambda: drain_count.__setitem__(0, drain_count[0] + 1)
        mgr.check_status = lambda room: KVPoll.Transferring
        mgr.is_failed = lambda room: False
        mgr.is_send_done = lambda room: False
        mgr.finish_bootstrap_if_decode_requested = lambda room: False
        mgr.fail_decode_silence = lambda room, init_t, timeout: False

        pollers = []
        for room in range(5):
            s = RaidenKVSender.__new__(RaidenKVSender)
            s.kv_mgr = mgr
            s.bootstrap_room = room
            s.conclude_state = None
            s.init_time = 0.0
            pollers.append(s)

        polls = _poll_with_failure_injection(pollers)
        self.assertEqual(polls, [int(KVPoll.Transferring)] * 5)
        self.assertEqual(drain_count[0], 1)
        self.assertFalse(getattr(mgr, "_in_batched_poll", False))

    def test_event_loop_overlap_disagg_decode_defers_tpu_prealloc_after_launch(self):
        events = []

        class _FakeBatch:
            def copy(self):
                return self

        fake_batch = _FakeBatch()
        step = [0]

        def _inc():
            step[0] += 1
            if step[0] == 2:
                sched.gracefully_exit = True

        def _proc_decode_queue(defer_prealloc=False):
            events.append(("process_decode_queue", defer_prealloc))
            return defer_prealloc

        def _get_next(running_batch):
            return SimpleNamespace(batch_to_run=fake_batch, running_batch=running_batch)

        sched = SimpleNamespace(
            gracefully_exit=False,
            pause_state=SimpleNamespace(paused=False),
            kv_free_fence=SimpleNamespace(
                on_batch_formed=lambda: events.append("on_batch_formed"),
                on_forward_launched=lambda r: events.append("on_forward_launched"),
            ),
            use_overlap_streams=False,
            enable_hisparse=False,
            disagg_decode_prealloc_queue=SimpleNamespace(
                prefetch_prefill_dp_rank_queries=lambda: None
            ),
            running_batch=SimpleNamespace(),
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda b, chunked_req=None: b
            ),
            chunked_req=None,
            increment_scheduler_iterations=_inc,
            ingest_requests=lambda: None,
            process_decode_queue=_proc_decode_queue,
            should_process_last_batch_early=lambda lb: False,
            get_next_disagg_decode_batch_to_run=_get_next,
            _flush_staging_scatters=lambda: None,
            run_batch=lambda b: events.append("run_batch") or SimpleNamespace(),
            _preallocate_new_requests=lambda: events.append("preallocate_new_requests"),
            _apply_war_barrier=lambda: None,
            process_batch_result=lambda b, r: events.append("process_batch_result"),
            launch_batch_sample_if_needed=lambda br, b: None,
            invariant_checker=SimpleNamespace(run=lambda *a, **k: None),
        )
        with patch.object(decode_mod, "_is_tpu", True):
            SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode(sched)

        # On step 2 (steady-state overlap with last_batch present), prealloc runs
        # AFTER on_forward_launched and BEFORE process_batch_result.
        self.assertEqual(
            events,
            [
                ("process_decode_queue", True),
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "preallocate_new_requests",
                ("process_decode_queue", True),
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "preallocate_new_requests",
                "process_batch_result",
            ],
        )


class TestTpu1P1DWave25HostOpt(CustomTestCase):
    def test_leader_link_swap_timeout_formats_none_cleanly(self):
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            _LeaderLink,
        )

        class _TimeoutSock:
            def settimeout(self, t):
                pass

            def sendall(self, data):
                raise TimeoutError("timed out")

        for default_timeout, expected in [(12.5, "after 12.500s"), (None, "at default timeout")]:
            link = _LeaderLink.__new__(_LeaderLink)
            link.sock = _TimeoutSock()
            link.default_timeout_s = default_timeout
            with self.assertRaisesRegex(RuntimeError, expected):
                link.swap(b"abc", timeout_s=None)

    def test_swa_whole_page_clear_and_free_full_segment_fast_check(self):
        from sglang.srt.mem_cache.allocator import swa as swa_mod
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.common import free_kv_row_segments

        class _DummySWAKVPool(BaseSWAKVPool):
            def __init__(self, size, size_swa, page_size):
                self.page_size = page_size
                self.full_kv_pool = SimpleNamespace(size=size, page_size=page_size)
                self.swa_kv_pool = SimpleNamespace(size=size_swa, page_size=page_size)
                self.swa_req_ring_size = None
                self.sliding_window = 8
                self.request_window = None
                self.full_to_swa_index_mapping = None

            def register_mapping(self, m):
                self.full_to_swa_index_mapping = m

            def translate_loc_from_full_to_swa(self, kv_indices):
                return self.full_to_swa_index_mapping[kv_indices.long()]

            def get_key_buffer(self, layer_id):
                return None

            def get_value_buffer(self, layer_id):
                return None

            def get_kv_buffer(self, layer_id):
                return None

            def set_kv_buffer(self, *a, **kw):
                pass

            def get_state_buf_infos(self):
                return ()

            def get_cpu_copy(self, *a, **kw):
                return None

            def load_cpu_copy(self, *a, **kw):
                return None

        ps = 4
        size_full, size_swa = 32, 16
        with patch.object(swa_mod, "_is_tpu", True):
            alloc = swa_mod.SWATokenToKVPoolAllocator(
                size_full,
                size_swa,
                ps,
                torch.uint8,
                "cpu",
                _DummySWAKVPool(size_full, size_swa, ps),
                need_sort=False,
            )
            p0 = torch.tensor([0], dtype=torch.int64)
            s0 = torch.tensor([16], dtype=torch.int64)
            l0 = torch.tensor([-1], dtype=torch.int64)
            kv_loc = alloc.alloc_extend_swa_tail(
                p0, p0, s0, s0, l0, 16, swa_tail_len=8, return_host=True
            )
            alloc.free_group_begin()
            free_kv_row_segments(alloc, [(kv_loc, 0)], window_evicted_seqlen=8)
            alloc.free_group_end()
            self.assertEqual(alloc.full_available_size(), size_full)
            self.assertEqual(alloc.swa_available_size(), size_swa)
            self.assertFalse(alloc.full_to_swa_index_mapping[:-1].any())

    def test_update_handshake_waiters_throttles_waiting_for_input_only(self):
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.pp_size = 1
        q.gloo_group = object()
        q.tp_rank = 0
        q.scheduler = SimpleNamespace(metrics_reporter=SimpleNamespace(enable_metrics=False))

        polled_rids = []

        class _FakeRecv:
            def __init__(self, rid, status):
                self.rid = rid
                self.status = status

            def poll(self):
                polled_rids.append(self.rid)
                return self.status

        items = [
            SimpleNamespace(
                req=SimpleNamespace(
                    rid=f"r{i}",
                    time_stats=SimpleNamespace(set_bootstrap_done_time=lambda: None),
                ),
                kv_receiver=_FakeRecv(
                    f"r{i}",
                    KVPoll.Bootstrapping if i == 19 else KVPoll.WaitingForInput,
                ),
                waiting_for_input=(i < 19),
            )
            for i in range(20)
        ]
        q.queue = SimpleNamespace(items=lambda: items)

        with patch.object(
            decode_mod,
            "poll_and_all_reduce",
            side_effect=lambda recvs, *a, **kw: [int(r.poll()) for r in recvs],
        ):
            # Step 1: only Bootstrapping item (r19) is polled.
            q._update_handshake_waiters()
            self.assertEqual(polled_rids, ["r19"])
            polled_rids.clear()
            # Advance to step 16: all 20 items are polled.
            for _ in range(14):
                q._update_handshake_waiters()
                polled_rids.clear()
            q._update_handshake_waiters()
            self.assertEqual(len(polled_rids), 20)

    def test_post_pop_prealloc_retry_unblocks_slot_without_fence_sync(self):
        events = []

        class _FakeBatch:
            def copy(self):
                return self

        fake_batch = _FakeBatch()
        step = [0]
        req_avail = [0]
        held_pages = SimpleNamespace(num_pages=4)
        allocator = SimpleNamespace(
            page_size=256,
            free_pages=torch.arange(1, 20, dtype=torch.int32),
            num_staged_pages=0,
            held_pages=held_pages,
        )

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.retracted_queue = []
        waiting_req = SimpleNamespace(
            req=SimpleNamespace(
                finished_reason=None,
                origin_input_ids=list(range(500)),
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=16),
            ),
            waiting_for_input=True,
        )
        pq.queue = SimpleNamespace(items=lambda: [waiting_req], __bool__=lambda self: True)
        pq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(available_size=lambda: 8)
        pq.token_to_kv_pool_allocator = allocator
        pq._uses_swa_tail_prealloc = lambda: False
        pq.prefetch_prefill_dp_rank_queries = lambda: None
        pq.scheduler = SimpleNamespace(enable_priority_scheduling=False, enable_hisparse=False)

        def _inc():
            step[0] += 1
            if step[0] == 2:
                sched.gracefully_exit = True

        def _pop_proc(b, r):
            events.append("process_batch_result")
            if step[0] == 2:
                req_avail[0] = 1

        sched = SimpleNamespace(
            gracefully_exit=False,
            pause_state=SimpleNamespace(paused=False),
            kv_free_fence=SimpleNamespace(
                on_batch_formed=lambda: None,
                on_forward_launched=lambda r: None,
            ),
            use_overlap_streams=False,
            enable_hisparse=False,
            disagg_decode_prealloc_queue=pq,
            req_to_token_pool=SimpleNamespace(available_size=lambda: req_avail[0]),
            token_to_kv_pool_allocator=allocator,
            running_batch=SimpleNamespace(),
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda b, chunked_req=None: b
            ),
            chunked_req=None,
            increment_scheduler_iterations=_inc,
            ingest_requests=lambda: None,
            process_decode_queue=lambda defer_prealloc=False: defer_prealloc,
            should_process_last_batch_early=lambda lb: False,
            get_next_disagg_decode_batch_to_run=lambda running_batch: SimpleNamespace(
                batch_to_run=fake_batch, running_batch=running_batch
            ),
            _flush_staging_scatters=lambda: None,
            run_batch=lambda b: events.append("run_batch") or SimpleNamespace(),
            _preallocate_new_requests=lambda: events.append("preallocate_new_requests"),
            _apply_war_barrier=lambda: None,
            process_batch_result=_pop_proc,
            launch_batch_sample_if_needed=lambda br, b: None,
            invariant_checker=SimpleNamespace(run=lambda *a, **k: None),
        )
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
        ):
            SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode(sched)

        # On step 2, process_batch_result freed a req_to_token slot and unheld
        # free_pages (19*256=4864) covers the 512-token request -> immediate retry.
        self.assertEqual(
            events,
            [
                "run_batch",
                "preallocate_new_requests",
                "run_batch",
                "preallocate_new_requests",
                "process_batch_result",
                "preallocate_new_requests",
            ],
        )
        # Borderline check: if held_pages would be needed, refuse retry to avoid fence sync.
        allocator.free_pages = torch.tensor([1], dtype=torch.int32)  # 256 < 512
        held_pages.num_pages = 4  # 256 + 1024 >= 512
        with patch.object(
            decode_mod,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_host_receive_threshold=1.0,
                disaggregation_decode_enable_radix_cache=False,
            ),
        ):
            self.assertFalse(
                pq.can_preallocate_unheld(1, (256, 1024), (256, 0))
            )

    def test_poll_with_failure_injection_handles_bare_mock_pollers(self):
        from unittest.mock import Mock

        poller = Mock(poll=Mock(return_value=KVPoll.Success))
        self.assertEqual(_poll_with_failure_injection([poller]), [int(KVPoll.Success)])


class TestTpu1P1DWave26HostOpt(CustomTestCase):
    def test_swa_alloc_extend_swa_tail_tpu_fast_host_whole_and_partial_tail(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod

        ps = 8
        for extend_tokens, swa_tail in ((16, 16), (21, 13), (21, 10), (5, 5)):
            with self.subTest(extend=extend_tokens, tail=swa_tail):
                alloc = swa_mod.SWATokenToKVPoolAllocator.__new__(
                    swa_mod.SWATokenToKVPoolAllocator
                )
                alloc._size_full = 8 * ps
                alloc._size_swa = 8 * ps
                alloc.page_size = ps
                alloc.device = "cpu"
                alloc.dtype = torch.bfloat16
                alloc.need_sort = False
                alloc.free_pages = None
                alloc.release_pages = None
                alloc.free_group = None
                alloc.swa_free_group = []
                alloc.swa_page_ids_group = []
                alloc._swa_req_ring = False
                alloc.full_attn_allocator = TpuPagedTokenToKVPoolAllocator(
                    alloc._size_full, ps, torch.bfloat16, "cpu", None, False
                )
                alloc.swa_attn_allocator = TpuPagedTokenToKVPoolAllocator(
                    alloc._size_swa, ps, torch.bfloat16, "cpu", None, False
                )
                alloc.full_to_swa_index_mapping = torch.cat(
                    [
                        torch.full((alloc._size_full + ps,), 777, dtype=torch.int64),
                        torch.tensor([-1], dtype=torch.int64),
                    ]
                )
                alloc._kvcache = SimpleNamespace(
                    full_to_swa_index_mapping=alloc.full_to_swa_index_mapping
                )
                ver_before = getattr(
                    alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0
                )
                with patch.object(swa_mod, "_is_tpu", True):
                    kv_loc = alloc.alloc_extend_swa_tail(
                        prefix_lens=torch.tensor([0], dtype=torch.int64),
                        prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                        seq_lens=torch.tensor([extend_tokens], dtype=torch.int64),
                        seq_lens_cpu=torch.tensor([extend_tokens], dtype=torch.int64),
                        last_loc=torch.tensor([-1], dtype=torch.int64),
                        extend_num_tokens=extend_tokens,
                        swa_tail_len=swa_tail,
                        return_host=True,
                    )
                    self.assertEqual(kv_loc.numel(), extend_tokens)
                    tail_locs = kv_loc[-swa_tail:]
                    mapped_tail = alloc.full_to_swa_index_mapping[tail_locs.long()]
                    self.assertTrue(bool((mapped_tail >= ps).all()))
                    expected_swa_pages = ((swa_tail + ps - 1) // ps)
                    self.assertEqual(
                        alloc.swa_attn_allocator.available_size(),
                        (8 - expected_swa_pages) * ps,
                    )
                    if swa_tail < extend_tokens:
                        non_tail = kv_loc[:-swa_tail]
                        self.assertTrue(
                            bool(
                                (
                                    alloc.full_to_swa_index_mapping[non_tail.long()]
                                    == 0
                                ).all()
                            )
                        )
                    self.assertGreater(
                        getattr(
                            alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0
                        ),
                        ver_before,
                    )
                    # Free round-trip restores full + swa availability.
                    alloc.free_group_begin()
                    tail_start = extend_tokens - swa_tail
                    if tail_start % ps == 0:
                        alloc.free_swa_segment(tail_locs, start_pos=tail_start)
                        alloc.free_full_segment(kv_loc, start_pos=0)
                    alloc.free_group_end()

    def test_tpu_paged_alloc_extend_prefix0_return_host_and_mark_released(self):
        ps = 8
        alloc = TpuPagedTokenToKVPoolAllocator(
            8 * ps, ps, torch.bfloat16, "cpu", None, False
        )
        for total in (5, 16, 21):
            with self.subTest(total=total):
                got = alloc.alloc_extend(
                    prefix_lens=torch.tensor([0], dtype=torch.int64),
                    prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                    seq_lens=torch.tensor([total], dtype=torch.int64),
                    seq_lens_cpu=torch.tensor([total], dtype=torch.int64),
                    last_loc=torch.tensor([-1], dtype=torch.int64),
                    extend_num_tokens=total,
                    return_host=True,
                )
                self.assertEqual(got.dtype, torch.int32)
                self.assertEqual(got.device.type, "cpu")
                self.assertEqual(got.numel(), total)
                alloc.free_segment(got, start_pos=0)
                self.assertEqual(alloc.available_size(), 8 * ps)
        # Single-page free & duplicate double-free detection.
        single = alloc.alloc_pages_host(1)
        self.assertEqual(single.numel(), 1)
        alloc.free_page_ids(single)
        self.assertEqual(alloc.available_size(), 8 * ps)
        p2 = alloc.alloc_pages_host(2)
        with self.assertRaises(RuntimeError):
            alloc._mark_released(torch.tensor([int(p2[0]), int(p2[0])]))

    def test_metadata_buffers_selective_get_buf_skips_unused_fields(self):
        from sglang.srt.disaggregation.utils import MetadataBuffers

        mb = MetadataBuffers(
            size=4,
            hidden_size=32,
            hidden_states_dtype=torch.bfloat16,
            max_sampling_mask_tokens=0,
            max_top_logprobs_num=4,
            output_dsa_topk_indices_dim=8,
            kv_checksum_enabled=False,
        )
        mb.output_ids[1, 0] = 42
        mb.cached_tokens[1, 0] = 7
        mb.bootstrap_room[1, 0] = 999
        full = mb.get_buf(1)
        self.assertIsNotNone(full[2])
        self.assertIsNotNone(full[11])
        self.assertIsNotNone(full[12])
        sel = mb.get_buf(1, need_logprob=False, need_sampling_mask=False, need_spec=False)
        self.assertEqual(int(sel[0][0]), 42)
        self.assertEqual(int(sel[1][0]), 7)
        self.assertEqual(int(sel[13][0]), 999)
        for idx in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            self.assertIsNone(sel[idx])

    def test_shm_dpoll_checked_allgather_agreement_and_mismatch(self):
        import ctypes
        from multiprocessing import shared_memory
        from sglang.srt.disaggregation.utils import (
            _DISAGG_POLL_SHM_KIND,
            _reduce_status_and_gate_group_failure,
            _shm_all_reduce_uint8_min_checked,
            init_disagg_poll_shm_exchange,
        )
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            _EXCHANGES,
            HierTagExchange,
            ShmTagExchange,
        )

        # Verify init_disagg_poll_shm_exchange creates width=64 exchanges.
        import torch.distributed as dist
        from unittest.mock import MagicMock

        fake_group = MagicMock(spec=dist.ProcessGroup)
        seen = {}

        def _fake_get_shm(group, kind, multihost=False, width=8):
            seen["args"] = (group, kind, multihost, width)
            return object()

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "sglang.srt.disaggregation.utils.envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.shm_tag_exchange.get_shm_exchange",
                side_effect=_fake_get_shm,
            ),
        ):
            init_disagg_poll_shm_exchange(fake_group)
        self.assertEqual(seen["args"], (fake_group, _DISAGG_POLL_SHM_KIND, True, 64))

        # 2-rank in-memory ShmTagExchange: agreement (120 polls > old width=8 limit) & mismatch.
        width = 64
        buf = (ctypes.c_int64 * (2 * 2 * width))()
        ex0 = ShmTagExchange.__new__(ShmTagExchange)
        ex0.rows, ex0.world, ex0.rank, ex0.width, ex0.seq, ex0.timeout_s = 2, 2, 0, width, 0, 1.0
        ex0.table = buf
        ex1 = ShmTagExchange.__new__(ShmTagExchange)
        ex1.rows, ex1.world, ex1.rank, ex1.width, ex1.seq, ex1.timeout_s = 2, 2, 1, width, 0, 1.0
        ex1.table = buf
        self.assertTrue(ex0.supports_checked_allgather)
        self.assertTrue(ex1.supports_checked_allgather)

        # Verify _reduce_status_and_gate_group_failure dispatches directly to
        # ShmTagExchange.allgather_checked without calling _check_poll_count_agreement.
        fake_pg = MagicMock(spec=dist.ProcessGroup)
        pollers_stub = [SimpleNamespace(group_failure_requires_drain=False) for _ in range(120)]
        p0 = [int(KVPoll.Success)] * 120
        p1 = list(p0)
        p1[77] = int(KVPoll.Transferring)
        p1[3] = int(KVPoll.Bootstrapping)
        expected = [min(a, b) for a, b in zip(p0, p1)]

        import threading

        dispatch_res1 = []
        t_disp = threading.Thread(
            target=lambda: dispatch_res1.append(
                _shm_all_reduce_uint8_min_checked(p1, ex1, 1.0)
            )
        )
        t_disp.start()
        with (
            patch("torch.distributed.get_world_size", return_value=2),
            patch(
                "sglang.srt.disaggregation.utils._get_disagg_poll_shm_exchange",
                return_value=ex0,
            ),
            patch(
                "sglang.srt.disaggregation.utils._check_poll_count_agreement",
                side_effect=AssertionError("should bypass separate count agreement"),
            ),
            patch(
                "sglang.srt.disaggregation.utils.envs.SGLANG_DISAGGREGATION_POLL_CHECK_COUNT.get",
                return_value=True,
            ),
            patch(
                "sglang.srt.disaggregation.utils.envs.SGLANG_DISAGGREGATION_POLL_ALLREDUCE_TIMEOUT.get",
                return_value=1.0,
            ),
        ):
            dispatch_res0 = _reduce_status_and_gate_group_failure(
                list(p0), pollers_stub, [fake_pg]
            )
        t_disp.join(timeout=2.0)
        self.assertFalse(t_disp.is_alive())
        self.assertEqual(dispatch_res0, expected)
        self.assertEqual(dispatch_res1[0], expected)

        out1 = []

        def _r1():
            out1.append(_shm_all_reduce_uint8_min_checked(p1, ex1, 1.0))

        t = threading.Thread(target=_r1)
        t.start()
        out0 = _shm_all_reduce_uint8_min_checked(p0, ex0, 1.0)
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        expected = [min(a, b) for a, b in zip(p0, p1)]
        self.assertEqual(out0, expected)
        self.assertEqual(out1[0], expected)

        # Count mismatch raises cleanly without hanging on slots 1..n-1.
        err1 = []

        def _r1_mismatch():
            try:
                _shm_all_reduce_uint8_min_checked([1] * 45, ex1, 0.5)
            except RuntimeError as e:
                err1.append(str(e))

        t = threading.Thread(target=_r1_mismatch)
        t.start()
        with self.assertRaisesRegex(RuntimeError, "poll count differs"):
            _shm_all_reduce_uint8_min_checked([1] * 2, ex0, 0.5)
        t.join(timeout=2.0)
        self.assertTrue(err1 and "poll count differs" in err1[0])

        # Verify HierTagExchange.allgather_checked (2-host leader swap + mismatch).
        from array import array
        import socket as _socket

        s0, s1 = _socket.socketpair()
        try:
            def _make_hier(host, is_leader, sock):
                h = HierTagExchange.__new__(HierTagExchange)
                h.host = host
                h.is_leader = is_leader
                h.world = 2
                h.width = 64
                h.local_max = 1
                h.members = [[0], [1]]
                loc_buf = (ctypes.c_int64 * (2 * 1 * 64))()
                full_buf = (ctypes.c_int64 * (2 * 2 * 64))()
                h.local = ShmTagExchange.__new__(ShmTagExchange)
                h.local.rows, h.local.world, h.local.rank, h.local.width, h.local.seq, h.local.timeout_s = 1, 1, 0, 64, 0, 1.0
                h.local.table = loc_buf
                h.full = ShmTagExchange.__new__(ShmTagExchange)
                h.full.rows, h.full.world, h.full.rank, h.full.width, h.full.seq, h.full.timeout_s = 2, 2, 0, 64, 0, 1.0
                h.full.table = full_buf
                from sglang.srt.managers.scheduler_components.shm_tag_exchange import _LeaderLink
                lk = _LeaderLink.__new__(_LeaderLink)
                lk.sock = sock
                lk.default_timeout_s = 1.0
                h.link = lk
                return h

            h0 = _make_hier(0, True, s0)
            h1 = _make_hier(1, True, s1)
            with patch(
                "sglang.srt.managers.scheduler_components.shm_tag_exchange.envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get",
                return_value=False,
            ):
                self.assertFalse(h0.supports_checked_allgather)
            with patch(
                "sglang.srt.managers.scheduler_components.shm_tag_exchange.envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get",
                return_value=True,
            ):
                self.assertTrue(h0.supports_checked_allgather)
                self.assertTrue(h1.supports_checked_allgather)
            res1 = []
            t_h = threading.Thread(
                target=lambda: res1.append(
                    _shm_all_reduce_uint8_min_checked(p1, h1, 1.0)
                )
            )
            t_h.start()
            res0 = _shm_all_reduce_uint8_min_checked(p0, h0, 1.0)
            t_h.join(timeout=2.0)
            self.assertEqual(res0, expected)
            self.assertEqual(res1[0], expected)

            err_h = []
            def _h1_mismatch():
                try:
                    _shm_all_reduce_uint8_min_checked([1] * 10, h1, 1.0)
                except RuntimeError as e:
                    err_h.append(str(e))
            t_hm = threading.Thread(target=_h1_mismatch)
            t_hm.start()
            with self.assertRaisesRegex(RuntimeError, "poll count differs"):
                _shm_all_reduce_uint8_min_checked([1] * 3, h0, 1.0)
            t_hm.join(timeout=2.0)
            self.assertTrue(err_h and "poll count differs" in err_h[0])
        finally:
            s0.close()
            s1.close()

    def test_decode_required_alloc_tokens_transfer_pages_and_raiden_swa_tolist(self):
        from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.token_to_kv_pool_allocator = SimpleNamespace(page_size=512)
        self.assertEqual(pq._required_alloc_tokens(fill_len=1024, prefix_len=0), 1024)
        self.assertEqual(pq._required_alloc_tokens(fill_len=1025, prefix_len=512), 1024)
        with patch.object(decode_mod, "_is_tpu", True):
            arr = pq._transfer_page_indices(
                None, torch.arange(1024, dtype=torch.int32), 512
            )
            self.assertEqual(arr.dtype, np.int32)
            self.assertEqual(arr.tolist(), [0, 1])

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr.kv_args = SimpleNamespace(state_types=[StateType.SWA])
        mgr._swa_kv_caches = [object()]
        mgr._unified_swa_pool = None
        got = mgr._swa_blocks_from_state_indices([np.array([4, 9, 12], dtype=np.int64)])
        self.assertEqual(got, [4, 9, 12])


class TestTpu1P1DWave27HostOpt(CustomTestCase):
    def test_tpu_allocator_numpy_mark_handed_out_and_released(self):
        # Small (<=64 pages) and large (>64 pages) mark paths + invariants.
        for num_pages in (12, 80):
            alloc = TpuPagedTokenToKVPoolAllocator(
                size=num_pages * PAGE,
                page_size=PAGE,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            pages = alloc.alloc_pages_host(num_pages)
            self.assertEqual(len(pages), num_pages)
            self.assertEqual(alloc.available_size(), 0)
            with self.assertRaisesRegex(RuntimeError, "not free"):
                alloc._mark_handed_out(pages[:2])
            if num_pages > 2:
                # Duplicate in _mark_released while currently handed out
                with self.assertRaisesRegex(RuntimeError, "twice in one call"):
                    alloc._mark_released(torch.tensor([pages[0], pages[0]], dtype=torch.int64))
                if num_pages == 80:
                    dup_large = torch.cat([pages[:65], pages[:1]])
                    with self.assertRaisesRegex(RuntimeError, "twice in one call"):
                        alloc._mark_released(dup_large)
            alloc._release_page_ids(pages)
            self.assertEqual(alloc.available_size(), num_pages * PAGE)
            with self.assertRaisesRegex(RuntimeError, "already free"):
                alloc._mark_released(pages[:2])
            with self.assertRaises(IndexError):
                alloc._mark_handed_out(torch.tensor([num_pages + 5], dtype=torch.int64))

    def test_swa_alloc_extend_swa_tail_numpy_page_table_parity(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod

        self.assertIsNone(swa_mod._get_host_page_table_np(0, 512, np.int32))
        self.assertIsNone(swa_mod._get_host_page_table_np(40000, 512, np.int32))

        for tail_len in (8, 6):  # whole pages and partial tail (rem > 0)
            a_np = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
            a_pt = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
            # Align mapping length to (num_full_pages * PAGE + 1) as in StaticKVStorage.
            a_np.full_to_swa_index_mapping = torch.zeros(
                8 * PAGE + 1, dtype=torch.int64, device="cpu"
            )
            a_pt.full_to_swa_index_mapping = torch.zeros(
                8 * PAGE + 1, dtype=torch.int64, device="cpu"
            )
            kwargs = dict(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([16], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([16], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=16,
                swa_tail_len=tail_len,
                return_host=True,
            )
            with patch.object(swa_mod, "_is_tpu", True):
                out_np = a_np.alloc_extend_swa_tail(**kwargs)
                with patch.object(
                    swa_mod, "_get_host_page_table_np", return_value=None
                ):
                    out_pt = a_pt.alloc_extend_swa_tail(**kwargs)
            self.assertTrue(torch.equal(out_np, out_pt))
            self.assertTrue(
                torch.equal(
                    a_np.full_to_swa_index_mapping, a_pt.full_to_swa_index_mapping
                )
            )

    def test_static_kv_storage_resume_units_strided_parity(self):
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of

        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        alloc.full_to_swa_index_mapping = torch.zeros(
            8 * PAGE + 1, dtype=torch.int64, device="cpu"
        )
        alloc._kvcache = SimpleNamespace(
            full_to_swa_index_mapping=alloc.full_to_swa_index_mapping,
            request_window=None,
            translate_loc_from_full_to_swa=lambda kv: alloc.full_to_swa_index_mapping[
                kv.long()
            ],
            layer_router=SimpleNamespace(sub_pool=lambda k: BaseSWAKVPool.WINDOW_SUB_POOL),
        )
        r2t = DecodeReqToTokenPool(
            size=4,
            max_context_len=32,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        storage = kv_storage_of(
            r2t,
            alloc,
            shape=StaticPoolShape(
                has_window=True, has_state=False, token_capacity=8 * PAGE, window=7
            ),
        )
        storage.bind_window_retention(7, None)
        req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=1))
        # Write 20 tokens across 5 pages; SWA maps pages 3,4 -> swa pages 2,1
        r2t.req_to_token[1, :20] = torch.arange(PAGE, 20 + PAGE, dtype=torch.int32)
        for fp, sp in ((4, 2), (5, 1)):
            alloc.full_to_swa_index_mapping[fp * PAGE : (fp + 1) * PAGE] = (
                torch.arange(sp * PAGE, (sp + 1) * PAGE, dtype=torch.int64)
            )
        for boundary in (20, 18):
            fast = storage.resume_units(
                BaseSWAKVPool.WINDOW_SUB_POOL,
                req,
                token_start=0,
                token_boundary=boundary,
            )
            with (
                patch("sglang.srt.layers.cp.base.is_cp_sharded_padded", return_value=True),
                patch(
                    "sglang.srt.layers.cp.utils.get_cp_sharded_padded_cache_transfer_indices",
                    side_effect=lambda t: t,
                ),
            ):
                slow = storage.resume_units(
                    BaseSWAKVPool.WINDOW_SUB_POOL,
                    req,
                    token_start=0,
                    token_boundary=boundary,
                )
            self.assertTrue(torch.equal(fast.unit_ids, slow.unit_ids))

    def test_metadata_buffers_scalar_read_gate_and_commit_transfer(self):
        from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
        from sglang.srt.disaggregation.utils import (
            FAKE_BOOTSTRAP_HOST,
            MetadataBuffers,
            _apply_metadata_gate,
        )
        from sglang.srt.managers.schedule_batch import Req, SamplingParams

        mb = MetadataBuffers(
            size=4,
            hidden_size=8,
            hidden_states_dtype=torch.bfloat16,
            max_sampling_mask_tokens=0,
            max_top_logprobs_num=4,
            output_dsa_topk_indices_dim=0,
            kv_checksum_enabled=False,
        )
        mb.bootstrap_room[1, 0] = 777
        mb.output_ids[1, 0] = 99
        mb.cached_tokens[1, :7] = torch.tensor([10, 4, 3, 2, 1, 0, 5])
        self.assertEqual(mb.read_scalar_metadata(1), (777, 99, [10, 4, 3, 2, 1, 0, 5]))

        # _apply_metadata_gate works without disagg runtime_context when host != None
        r_fake = SimpleNamespace(
            req=SimpleNamespace(bootstrap_host=FAKE_BOOTSTRAP_HOST),
            metadata_buffer_index=0,
        )
        r_wait = SimpleNamespace(
            req=SimpleNamespace(bootstrap_host="10.0.0.1"), metadata_buffer_index=2
        )
        r_ready = SimpleNamespace(
            req=SimpleNamespace(bootstrap_host="10.0.0.1"), metadata_buffer_index=1
        )
        polls = [int(KVPoll.Success), int(KVPoll.Success), int(KVPoll.Success)]
        _apply_metadata_gate(polls, [r_fake, r_wait, r_ready], mb)
        self.assertEqual(
            polls, [int(KVPoll.Success), int(KVPoll.Transferring), int(KVPoll.Success)]
        )

        # _commit_transfer_to_req scalar fast path commits cached_tokens + output_id
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.metadata_buffers = mb
        tq.spec_algorithm = SpeculativeAlgorithm.NONE
        committed = []
        tq.scheduler = SimpleNamespace(
            enable_decode_hicache=False,
            kv_checksum_computer=None,
            batch_result_processor=SimpleNamespace(
                commit_handoff_token=lambda req, tok, **kw: committed.append(tok)
            ),
        )
        req = Req(
            rid="r-commit",
            origin_input_text="",
            origin_input_ids=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        req.bootstrap_host = "10.0.0.1"
        req.bootstrap_room = 777
        dr = DecodeRequest(
            req=req,
            kv_receiver=SimpleNamespace(clear=lambda: None),
            metadata_buffer_index=1,
        )
        tq._commit_transfer_to_req(dr)
        self.assertEqual(committed, [99])
        self.assertEqual(req.cached_tokens, 10)
        self.assertEqual(req.already_computed, 10)
        self.assertEqual(
            (
                req.cached_tokens_device,
                req.cached_tokens_host,
                req.cached_tokens_storage,
                req.mm_image_tokens,
                req.mm_audio_tokens,
                req.mm_video_tokens,
            ),
            (4, 3, 2, 1, 0, 5),
        )
        self.assertTrue(req.mm_token_counts_ready)

    def test_decode_req_pool_tail_pop_and_prepare_for_prebuilt_out_cache_loc(self):
        import sglang.srt.disaggregation.decode_schedule_batch_mixin as dbm
        from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
            ScheduleBatchDisaggregationDecodeMixin,
        )
        from sglang.srt.managers.schedule_batch import Req, SamplingParams

        pool = DecodeReqToTokenPool(
            size=4,
            max_context_len=16,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        r0 = SimpleNamespace(kv=ReqKvInfo())
        r1 = SimpleNamespace(kv=ReqKvInfo())
        r2 = SimpleNamespace(kv=ReqKvInfo())
        self.assertEqual(pool.alloc([r0]), [6])
        self.assertEqual(pool.alloc([r1, r2]), [4, 5])
        self.assertEqual(pool.alloc([]), [])
        self.assertEqual(pool.available_size(), 3)
        pool.free(r1)
        self.assertEqual(pool.available_size(), 4)
        self.assertEqual(pool.req_generation[6].item(), 1)

        # _transfer_page_indices power-of-2 bit-shift vs non-power-of-2 fallback
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        with patch.object(decode_mod, "_is_tpu", True):
            self.assertEqual(
                pq._transfer_page_indices(
                    None, torch.arange(1536, dtype=torch.int32), 512
                ).tolist(),
                [0, 1, 2],
            )
            self.assertEqual(
                pq._transfer_page_indices(
                    None, torch.arange(12, dtype=torch.int32), 6
                ).tolist(),
                [0, 1],
            )

        # prepare_for_prebuilt skips dead out_cache_loc when _is_tpu & spec NONE
        req = Req(
            rid="pb-0",
            origin_input_text="",
            origin_input_ids=list(range(8)),
            sampling_params=SamplingParams(max_new_tokens=2),
        )
        req.kv.req_pool_idx = 1
        req.kv.commit_prealloc(8)
        req.prefix_len = 0
        req.extend_end = 8
        pool.req_to_token[1, :8] = torch.arange(100, 108, dtype=torch.int32)
        with (
            patch.object(dbm, "_is_tpu", True),
            patch.object(dbm.SamplingBatchInfo, "from_schedule_batch", return_value=None),
        ):
            b_none = ScheduleBatch.__new__(ScheduleBatch)
            b_none.reqs = [req]
            b_none.device = "cpu"
            b_none.req_to_token_pool = pool
            b_none.spec_algorithm = SpeculativeAlgorithm.NONE
            b_none.return_logprob = False
            b_none.return_sampling_mask = False
            b_none.enable_custom_logit_processor = False
            b_none.has_grammar = False
            b_none.metadata_device = lambda: "cpu"
            b_none.model_config = SimpleNamespace(vocab_size=32000)
            ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt(b_none)
            self.assertIsNone(b_none.out_cache_loc)

            req.retracted_stain = True
            b_spec = ScheduleBatch.__new__(ScheduleBatch)
            b_spec.reqs = [req]
            b_spec.device = "cpu"
            b_spec.req_to_token_pool = pool
            b_spec.spec_algorithm = SpeculativeAlgorithm.EAGLE
            b_spec.return_logprob = False
            b_spec.return_sampling_mask = False
            b_spec.enable_custom_logit_processor = False
            b_spec.has_grammar = False
            b_spec.metadata_device = lambda: "cpu"
            b_spec.model_config = SimpleNamespace(vocab_size=32000)
            ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt(b_spec)
            self.assertIsNotNone(b_spec.out_cache_loc)
            self.assertEqual(b_spec.out_cache_loc.tolist(), list(range(100, 108)))

            b_minimal = SimpleNamespace(
                reqs=[req],
                device="cpu",
                req_to_token_pool=pool,
                return_logprob=False,
                return_sampling_mask=False,
                enable_custom_logit_processor=False,
                has_grammar=False,
                metadata_device=lambda: "cpu",
                model_config=SimpleNamespace(vocab_size=32000),
            )
            ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt(b_minimal)
            self.assertIsNotNone(b_minimal.out_cache_loc)
            self.assertEqual(b_minimal.out_cache_loc.tolist(), list(range(100, 108)))


class TestTpu1P1DWave28HostOpt(CustomTestCase):
    def test_swa_alloc_extend_swa_tail_out_indices_cpu_zero_copy(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod

        for extend_len, tail_len in ((4, 4), (3, 3), (16, 8), (14, 6)):
            a_zero = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
            a_ref = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
            a_zero.full_to_swa_index_mapping = torch.zeros(
                8 * PAGE + 1, dtype=torch.int64, device="cpu"
            )
            a_ref.full_to_swa_index_mapping = torch.zeros(
                8 * PAGE + 1, dtype=torch.int64, device="cpu"
            )
            out_buf = torch.full((24,), -1, dtype=torch.int32, device="cpu")
            common = dict(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([extend_len], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([extend_len], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=extend_len,
                swa_tail_len=tail_len,
                return_host=True,
            )
            with patch.object(swa_mod, "_is_tpu", True):
                res_zero = a_zero.alloc_extend_swa_tail(
                    out_indices_cpu=out_buf[:extend_len], **common
                )
                res_ref = a_ref.alloc_extend_swa_tail(**common)
            self.assertEqual(
                res_zero.untyped_storage().data_ptr(),
                out_buf.untyped_storage().data_ptr(),
            )
            self.assertTrue(torch.equal(res_zero, res_ref))
            self.assertTrue(torch.all(out_buf[extend_len:] == -1))
            self.assertTrue(
                torch.equal(
                    a_zero.full_to_swa_index_mapping, a_ref.full_to_swa_index_mapping
                )
            )

            # Verify PyTorch fallback when _get_host_page_table_np returns None
            a_pt = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
            a_pt.full_to_swa_index_mapping = torch.zeros(
                8 * PAGE + 1, dtype=torch.int64, device="cpu"
            )
            pt_buf = torch.full((extend_len,), -1, dtype=torch.int32, device="cpu")
            with (
                patch.object(swa_mod, "_is_tpu", True),
                patch.object(swa_mod, "_get_host_page_table_np", return_value=None),
            ):
                res_pt = a_pt.alloc_extend_swa_tail(
                    out_indices_cpu=pt_buf, **common
                )
            self.assertEqual(
                res_pt.untyped_storage().data_ptr(),
                pt_buf.untyped_storage().data_ptr(),
            )
            self.assertTrue(torch.equal(res_pt, res_ref))

    def test_pre_alloc_zero_copy_fill_ids_alias_and_metadata_set_buf(self):
        from sglang.srt.disaggregation.decode import DecodeRequest
        from sglang.srt.disaggregation.utils import MetadataBuffers
        from sglang.srt.managers.schedule_batch import Req, SamplingParams
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
            move,
        )
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.radix_cache import RadixCache
        from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of

        alloc = _make_tpu_swa_allocator(num_full_pages=16, num_swa_pages=16)
        alloc.full_to_swa_index_mapping = torch.zeros(
            16 * PAGE + 1, dtype=torch.int64, device="cpu"
        )
        alloc._kvcache = SimpleNamespace(
            full_to_swa_index_mapping=alloc.full_to_swa_index_mapping,
            request_window=None,
            translate_loc_from_full_to_swa=lambda kv: alloc.full_to_swa_index_mapping[
                kv.long()
            ],
            layer_router=SimpleNamespace(
                sub_pool=lambda k: BaseSWAKVPool.WINDOW_SUB_POOL
            ),
        )
        alloc.get_kvcache = lambda: alloc._kvcache
        r2t = DecodeReqToTokenPool(
            size=4,
            max_context_len=32,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=4,
        )
        storage = kv_storage_of(
            r2t,
            alloc,
            shape=StaticPoolShape(
                has_window=True, has_state=False, token_capacity=16 * PAGE, window=7
            ),
        )
        storage.bind_window_retention(7, None)
        rc = RadixCache.create_simulated(
            disable=True, page_size=PAGE, mock_allocator=alloc
        )
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.scheduler = SimpleNamespace(
            enable_hisparse=False,
            enable_priority_scheduling=False,
            enable_lora=False,
            enable_decode_hicache=False,
            enable_overlap=False,
            use_overlap_streams=False,
            kv_free_fence=None,
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            last_batch=None,
            sliding_window_size=7,
            tp_worker=SimpleNamespace(is_hybrid_swa=True),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
        )
        pq.pp_size = 1
        pq.gloo_group = None
        pq.req_to_token_pool = r2t
        pq.token_to_kv_pool_allocator = alloc
        pq.token_to_kv_pool = alloc._kvcache
        pq.tree_cache = rc
        pq.num_reserved_decode_tokens = 4
        pq.retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
        pq.held_rebootstrap_reqs = IndexedReqList(ListKind.PD_HELD)
        pq.queue = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda x: x.req)
        pq.transfer_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req),
            enable_staging=False,
        )
        pq.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(
                state_types=[StateType.SWA],
                state_sub_pools=[BaseSWAKVPool.WINDOW_SUB_POOL],
            )
        )

        req = Req(
            rid="r-alias",
            origin_input_text="",
            origin_input_ids=list(range(12)),
            sampling_params=SamplingParams(max_new_tokens=2),
        )
        req.output_ids = []
        v0 = r2t.req_to_token._tpu_page_table_version
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_decode_enable_radix_cache=False),
            ),
            patch.object(
                decode_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
        ):
            kv_loc = pq._pre_alloc(req, None, 0, 0)
        # Zero-copy written directly into req_to_token and version bumped cleanly
        self.assertEqual(
            kv_loc.untyped_storage().data_ptr(),
            r2t.req_to_token.untyped_storage().data_ptr(),
        )
        self.assertEqual(r2t.req_to_token._tpu_page_table_version, v0 + 2)
        self.assertTrue(
            torch.equal(r2t.req_to_token[req.kv.req_pool_idx, :12], kv_loc)
        )
        # full_untruncated_fill_ids aliases origin_input_ids while output_ids is empty,
        # and safely copies on first refresh_fill_ids() when output arrives.
        self.assertIs(req.full_untruncated_fill_ids, req.origin_input_ids)
        req.output_ids.append(99)
        req.refresh_fill_ids()
        self.assertIsNot(req.full_untruncated_fill_ids, req.origin_input_ids)
        self.assertEqual(req.full_untruncated_fill_ids[-1], 99)

        # Verify _build_state_indices_for_publish handles StateType.SWA without closures
        dr = DecodeRequest(req=req, kv_receiver=SimpleNamespace())
        state_idx = pq._build_state_indices_for_publish(
            dr, [StateType.SWA], 0, 12, False, storage
        )
        self.assertEqual(len(state_idx), 1)
        self.assertEqual(state_idx[0].tolist(), [1, 2])

        # Verify MetadataBuffers.set_buf_with_first_token NumPy path round-trips
        mb = MetadataBuffers(
            size=4,
            hidden_size=8,
            hidden_states_dtype=torch.bfloat16,
            max_sampling_mask_tokens=0,
            max_top_logprobs_num=4,
            output_dsa_topk_indices_dim=0,
            kv_checksum_enabled=False,
        )
        req.metadata_buffer_index = 2
        req.bootstrap_room = 444
        req.cached_tokens, req.cached_tokens_device = 11, 5
        req.cached_tokens_host, req.cached_tokens_storage = 4, 2
        req.get_mm_token_counts = lambda: (3, 1, 0)
        mb.bootstrap_room[2, 0] = 444
        mb.set_buf_with_first_token(req, 55)
        self.assertEqual(mb.read_scalar_metadata(2), (444, 55, [11, 5, 4, 2, 3, 1, 0]))


class TestTpu1P1DWave29HostOpt(CustomTestCase):
    def test_tpu_allocator_available_size_and_scalar_bookkeeping(self):
        alloc = TpuPagedTokenToKVPoolAllocator(
            size=4 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.assertEqual(alloc.available_size(), 4 * PAGE)
        single = alloc.alloc_pages_host(1)
        self.assertEqual(single.tolist(), [1])
        self.assertEqual(alloc.available_size(), 3 * PAGE)
        with self.assertRaises(RuntimeError):
            alloc._mark_handed_out(single)

        alloc.free_page_ids(single)
        self.assertEqual(alloc.available_size(), 4 * PAGE)
        with self.assertRaises(RuntimeError):
            alloc._mark_released(single)

        # Replacing page_is_free refreshes the cached NumPy view automatically.
        alloc.page_is_free = torch.ones(alloc.num_pages + 1, dtype=torch.bool)
        alloc.page_is_free[0] = False
        self.assertIsNot(alloc._get_page_is_free_np().base, None)
        p2 = alloc.alloc_pages_host(2)
        self.assertEqual(p2.numel(), 2)
        self.assertFalse(bool(alloc.page_is_free[int(p2[0])]))

    def test_swa_fused_cpu_page_translation_and_resume_units(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod
        import sglang.srt.mem_cache.static_kv_storage as skv_mod
        from sglang.srt.managers.schedule_batch import Req, SamplingParams
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        self.assertEqual(alloc.window_pool_names(), (BaseSWAKVPool.WINDOW_SUB_POOL,))
        mapping = torch.full((8 * PAGE + 1,), -1, dtype=torch.int64, device="cpu")
        for page_idx in range(1, 8):
            mapping[page_idx * PAGE : (page_idx + 1) * PAGE] = (
                torch.arange(PAGE, dtype=torch.int64) + (page_idx + 10) * PAGE
            )
        alloc.full_to_swa_index_mapping = mapping
        kv_stub = SimpleNamespace(full_to_swa_index_mapping=mapping, request_window=None)
        # Stock SWAKVPool.translate_loc_from_full_to_swa triggers the fused NumPy fast path.
        kv_cls = type(
            "_StockTranslateStub",
            (),
            {
                "translate_loc_from_full_to_swa": SWAKVPool.translate_loc_from_full_to_swa
            },
        )
        stock_pool = kv_cls()
        stock_pool.full_to_swa_index_mapping = mapping
        stock_pool.request_window = None
        alloc._kvcache = stock_pool
        alloc.get_kvcache = lambda: stock_pool

        r2t = DecodeReqToTokenPool(
            size=4,
            max_context_len=32,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        storage = kv_storage_of(
            r2t,
            alloc,
            shape=StaticPoolShape(
                has_window=True, has_state=False, token_capacity=8 * PAGE, window=7
            ),
        )
        storage.bind_window_retention(7, None)
        req = Req(
            rid="swa-resume",
            origin_input_text="",
            origin_input_ids=list(range(12)),
            sampling_params=SamplingParams(max_new_tokens=2),
        )
        req.kv.req_pool_idx = 1
        r2t.req_to_token[1, :12] = torch.cat(
            [torch.arange(4, 8), torch.arange(8, 12), torch.arange(12, 16)]
        ).to(torch.int32)

        with (
            patch.object(swa_mod, "_is_tpu", True),
            patch.object(skv_mod, "_is_tpu", True),
        ):
            translated = alloc.translate_swa_indices_for_transfer(
                torch.tensor([4, 8, 12, -1], dtype=torch.int32)
            )
            self.assertEqual(translated.dtype, torch.int32)
            self.assertEqual(translated.tolist(), [11 * PAGE, 12 * PAGE, 13 * PAGE, -1])

            resume = storage.resume_units(
                BaseSWAKVPool.WINDOW_SUB_POOL, req, token_start=0, token_boundary=12
            )
            self.assertEqual(resume.unit_ids.dtype, torch.int32)
            self.assertEqual(resume.unit_ids.tolist(), [12, 13])

        # Custom _kvcache override must bypass fused fast path and invoke override.
        alloc._kvcache = kv_stub
        kv_stub.translate_loc_from_full_to_swa = lambda idx: torch.full_like(
            idx, 77 * PAGE, dtype=torch.int32
        )
        alloc.get_kvcache = lambda: kv_stub
        with (
            patch.object(swa_mod, "_is_tpu", True),
            patch.object(skv_mod, "_is_tpu", True),
        ):
            resume_custom = storage.resume_units(
                BaseSWAKVPool.WINDOW_SUB_POOL, req, token_start=0, token_boundary=12
            )
            self.assertEqual(resume_custom.unit_ids.tolist(), [77, 77])

    def test_take_extend_skips_noop_make_room_demand(self):
        from sglang.srt.disaggregation.decode import _evicted_by_caller
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        r2t = DecodeReqToTokenPool(
            size=4,
            max_context_len=32,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        storage = kv_storage_of(r2t, alloc)
        zero = torch.tensor([0], dtype=torch.int64)
        seq = torch.tensor([4], dtype=torch.int64)
        neg = torch.tensor([-1], dtype=torch.int64)
        with patch.object(
            alloc,
            "get_extend_allocation_demand",
            side_effect=AssertionError("must skip demand on _evicted_by_caller"),
        ):
            out = storage.take_extend(
                rows=None,
                prefix_lens=zero,
                prefix_lens_cpu=zero,
                seq_lens=seq,
                seq_lens_cpu=seq,
                last_loc=neg,
                num_tokens=4,
                make_room=_evicted_by_caller,
                receive=True,
                return_host=True,
            )
        self.assertEqual(out.numel(), 4)

    def test_prefill_send_kv_chunk_payload_and_bitshift_pages(self):
        import sglang.srt.disaggregation.prefill as pmod
        from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
        from sglang.srt.managers.schedule_batch import Req, SamplingParams
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of

        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        alloc.full_to_swa_index_mapping = torch.zeros(
            8 * PAGE + 1, dtype=torch.int64, device="cpu"
        )
        for p in range(1, 8):
            alloc.full_to_swa_index_mapping[p * PAGE : (p + 1) * PAGE] = (
                torch.arange(PAGE, dtype=torch.int64) + (p + 2) * PAGE
            )
        alloc._kvcache = SimpleNamespace(
            full_to_swa_index_mapping=alloc.full_to_swa_index_mapping,
            request_window=None,
            translate_loc_from_full_to_swa=lambda kv: alloc.full_to_swa_index_mapping[
                kv.long()
            ].to(torch.int32),
        )
        alloc.get_kvcache = lambda: alloc._kvcache
        r2t_tensor = torch.zeros((4, 16), dtype=torch.int32)
        r2t_tensor[1, :12] = torch.cat(
            [torch.arange(4, 8), torch.arange(8, 12), torch.arange(12, 16)]
        ).to(torch.int32)
        r2t = SimpleNamespace(req_to_token=r2t_tensor, state_sub_pool=None)
        storage = kv_storage_of(
            r2t,
            alloc,
            shape=StaticPoolShape(
                has_window=True, has_state=False, token_capacity=8 * PAGE, window=7
            ),
        )
        storage.bind_window_retention(7, None)

        class _PrefillStub(SchedulerDisaggregationPrefillMixin):
            pass

        sent = []
        sched = _PrefillStub()
        sched.req_to_token_pool = r2t
        sched.token_to_kv_pool_allocator = alloc
        sched.tree_cache = SimpleNamespace(supports_prefix_sharing=lambda: False)
        sched.enable_staging = False
        sched.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
        sched.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(
                kv_args=SimpleNamespace(
                    state_types=(StateType.SWA,),
                    state_sub_pools=(BaseSWAKVPool.WINDOW_SUB_POOL,),
                )
            )
        )
        req = Req(
            rid="pf-1",
            origin_input_text="",
            origin_input_ids=list(range(12)),
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        req.kv.req_pool_idx = 1
        req.start_send_idx = 0
        req.extend_end = 12
        req.disagg_decode_prefix_len = 0
        req.disagg_kv_sender = SimpleNamespace(
            kv_mgr=SimpleNamespace(enable_all_cp_ranks_for_transfer=False),
            supports_host_tensor_indices=False,
            get_max_transfer_tokens=lambda: None,
            should_send_kv_chunk=lambda n, is_last: True,
            send=lambda pages, state, num_kv_tokens: sent.append(
                (pages.tolist(), [s.tolist() for s in state], num_kv_tokens)
            ),
            bootstrap_room=11,
        )
        with patch.object(pmod, "_is_tpu", True):
            sched._send_kv_chunk(req, last_chunk=True)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][0], [1, 2, 3])
        self.assertEqual(sent[0][1], [[4, 5]])
        self.assertEqual(sent[0][2], 12)

    def test_raiden_drop_room_state_fast_and_chunked_cleanup(self):
        import threading

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr._state_lock = threading.Lock()
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {10: "err10", 100: "err100"}
        mgr._prefill = SimpleNamespace(
            reshard_replied_at={10: 1.0, 100: 2.0},
            held_chunks={},
            send_total={},
            decode_pages={},
            decode_swa_pages={},
            chunk_seq={100: 1},
            reshard_chunks={},
            pending_offer={},
            reshard_ready_pages={},
            reshard_chunk_acked={},
            send_blocks={},
            send_block_set={},
            send_swa_blocks={},
            send_draft_swa_blocks={},
            send_state_rows={},
            send_state_meta={},
            send_aux={},
            decode_addr={},
            reshard_req={},
            replied=set(),
            reshard_final_pushed=set(),
            reshard_finalized=set(),
            reshard_replied=set(),
            reshard_ready=set(),
            reshard_pushed=set(),
        )
        mgr._decode = SimpleNamespace(
            announced_at={"10": 1.0, "swa:10": 1.0, "100": 2.0, "100#0": 3.0},
            chunk_queue={},
            remote_total={},
            announced_spans={},
            last_announced_at={},
            chunk_reads={10: ["10"], 100: ["100#0"]},
            reshard_covered={},
            reshard_chunk_registering={},
            reshard_chunk_sources={},
            local_blocks={},
            local_swa_blocks={},
            local_draft_swa_blocks={},
            local_state_rows={},
            decode_aux_index={},
            remote_blocks={},
            remote_swa_blocks={},
            remote_draft_swa_blocks={},
            remote_state_rows={},
            remote_endpoint={},
            remote_swa_endpoint={},
            remote_draft_endpoint={},
            remote_state_endpoint={},
            remote_quest_endpoint={},
            page_tags={},
            reshard_meta={},
            reshard_sources={},
            reshard_swa_sources={},
            final_seen={10, 100},
            reshard_registered=set(),
        )
        mgr._completed_send = {"10", "swa:10", "100", "100#0"}
        mgr._send_done_at = {"10": 1.0, "100#0": 2.0}
        mgr._completed_recv = {"10", "swa:10", "100", "100#0"}
        mgr._failed = {"10", "100#0"}
        mgr._native_failed = set()
        mgr._pulling = None
        mgr._pulling_cleared = set()
        mgr._send_reads = {}
        mgr._reshard_plans = {}
        mgr.dram_offload_channel = None
        mgr.chunked_transfer = True
        mgr._saw_chunk_keys = False

        # O(1) drop of room 10 leaves room 100 and its chunk 100#0 untouched.
        mgr._drop_room_state(10, clear_failure_record=True)
        self.assertEqual(mgr._completed_send, {"100", "100#0"})
        self.assertEqual(mgr._send_done_at, {"100#0": 2.0})
        self.assertEqual(mgr._completed_recv, {"100", "100#0"})
        self.assertEqual(mgr._failed, {"100#0"})
        self.assertEqual(mgr._decode.announced_at, {"100": 2.0, "100#0": 3.0})
        self.assertEqual(mgr.failure_records, {100: "err100"})

        # Drop of room 100 removes both base and chunk keys cleanly.
        mgr._drop_room_state(100, clear_failure_record=True)
        self.assertEqual(mgr._completed_send, set())
        self.assertEqual(mgr._send_done_at, {})
        self.assertEqual(mgr._completed_recv, set())
        self.assertEqual(mgr._failed, set())
        self.assertEqual(mgr._decode.announced_at, {})
        self.assertEqual(mgr.failure_records, {})


class TestTpu1P1DWave30HostOpt(CustomTestCase):
    def test_raiden_append_send_blocks_dedup_and_duplicate_failure(self):
        import threading

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr.attn_tp_rank = 0
        mgr._state_lock = threading.Lock()
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr._status_lock = threading.Lock()
        mgr.request_status = {77: KVPoll.Transferring, 78: KVPoll.Transferring}
        mgr._aborted = {}
        mgr._failed = set()
        mgr._native_failed = set()
        mgr._completed_send = set()
        mgr._completed_recv = set()
        mgr._send_done_at = {}
        mgr._send_reads = {}
        mgr._pulling = None
        mgr._pulling_cleared = set()
        mgr._reshard_plans = {}
        mgr.dram_offload_channel = None
        mgr.chunked_transfer = True
        mgr._saw_chunk_keys = False
        mgr._decode = None
        mgr._prefill = SimpleNamespace(
            send_blocks={},
            send_block_set={},
            send_swa_blocks={},
            send_draft_swa_blocks={},
            send_state_rows={},
            decode_addr={},
            reshard_req={},
            reshard_replied_at={},
            held_chunks={},
            send_total={},
            decode_pages={},
            decode_swa_pages={},
            chunk_seq={},
            reshard_chunks={},
            pending_offer={},
            reshard_ready_pages={},
            reshard_chunk_acked={},
            send_state_meta={},
            send_aux={},
            replied=set(),
            reshard_final_pushed=set(),
            reshard_finalized=set(),
            reshard_replied=set(),
            reshard_ready=set(),
            reshard_pushed=set(),
        )
        # First + second disjoint chunks succeed via C set fast path.
        self.assertEqual(mgr.append_send_blocks(77, [1, 2, 3]), 0)
        self.assertEqual(mgr.append_send_blocks(77, [4, 5]), 3)
        self.assertEqual(mgr._prefill.send_blocks[77], [1, 2, 3, 4, 5])
        self.assertEqual(mgr._prefill.send_block_set[77], {1, 2, 3, 4, 5})

        # Duplicate block across chunks fails the room with exact positions.
        self.assertIsNone(mgr.append_send_blocks(77, [9, 3]))
        self.assertIn(77, mgr._aborted)
        self.assertEqual(mgr.check_status(77), KVPoll.Failed)
        self.assertIn("positions 2 and 6", mgr.failure_records[77])

        # Duplicate block within a single send also fails cleanly.
        self.assertIsNone(mgr.append_send_blocks(78, [10, 11, 10]))
        self.assertIn(78, mgr._aborted)
        self.assertIn("positions 0 and 2", mgr.failure_records[78])

    def test_raiden_staging_admission_and_pull_settled_fast_paths(self):
        import threading
        from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission

        adm = StagingAdmission(capacity=10, swa_capacity=6, state_capacity=4, draft_capacity=4)
        self.assertTrue(adm.admit("1", 4, swa_pages=2, state_pages=1, draft_pages=1))
        self.assertTrue(adm.admit("1", 4, swa_pages=2, state_pages=1, draft_pages=1))
        self.assertTrue(adm.admit("2", 5, swa_pages=3, state_pages=2, draft_pages=2))
        self.assertEqual(
            (adm.pages(), adm.swa_pages(), adm.state_pages(), adm.draft_pages()),
            (9, 5, 3, 3),
        )
        self.assertFalse(adm.admit("3", 2, swa_pages=1))
        self.assertEqual(adm.waiting, "3")
        adm.release("1")
        adm.release("missing")
        self.assertEqual(
            (adm.pages(), adm.swa_pages(), adm.state_pages(), adm.draft_pages()),
            (5, 3, 2, 2),
        )
        self.assertTrue(adm.admit("3", 2, swa_pages=1))

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr._state_lock = threading.Lock()
        mgr._completed_recv = {"2", "swa:2"}
        mgr._native_failed = set()
        mgr._failed = set()
        mgr._pulling = adm
        mgr._pulling_cleared = {"2"}
        mgr._swa_engine = object()
        mgr._state_engine = None
        mgr._draft_engine = None
        mgr._cleared_plans = {}
        mgr._completed_send = set()
        mgr._send_reads = {}
        mgr.chunked_transfer = True
        mgr._decode = SimpleNamespace(
            final_seen={2, 3},
            chunk_queue={2: [], 3: [("3", 3, [], [], "")]},
            chunk_reads={2: ["2"], 3: ["3"]},
        )

        # is_recv_done checks reads and side reads atomically inside lock.
        self.assertTrue(mgr.is_recv_done(2))
        self.assertFalse(mgr.is_recv_done(3))
        self.assertFalse(mgr.is_failed(2))
        mgr._failed.add("2#1")
        self.assertTrue(mgr.is_failed(2))

        # _release_pull_slots_locked releases settled "2" and clears its tombstone sets,
        # while leaving unsettled "3" intact.
        mgr._release_pull_slots_locked()
        self.assertNotIn("2", adm)
        self.assertIn("3", adm)
        self.assertNotIn("2", mgr._completed_recv)
        self.assertNotIn("swa:2", mgr._completed_recv)

    def test_metadata_buffers_cached_np_views_and_gate(self):
        from sglang.srt.disaggregation.utils import (
            MetadataBuffers,
            _apply_metadata_gate,
            _gate_group_failure_on_drain,
        )

        mb = MetadataBuffers(
            size=4,
            hidden_size=8,
            hidden_states_dtype=torch.bfloat16,
            max_sampling_mask_tokens=0,
            max_top_logprobs_num=4,
            output_dsa_topk_indices_dim=0,
            kv_checksum_enabled=False,
        )
        mb.bootstrap_room[1, 0] = 999
        req = SimpleNamespace(
            metadata_buffer_index=1,
            customized_info=None,
            cached_tokens=10,
            cached_tokens_device=4,
            cached_tokens_host=3,
            cached_tokens_storage=1,
            get_mm_token_counts=lambda: (2, 0, 0),
            return_logprob=False,
            return_sampling_mask=False,
            hidden_states_tensor=None,
            output_dsa_topk_indices=None,
            bootstrap_room=999,
        )
        mb.set_buf_with_first_token(req, 42)
        self.assertEqual(mb.read_scalar_metadata(1), (999, 42, [10, 4, 3, 1, 2, 0, 0]))

        # Replacing tensor invalidates cached NumPy view automatically.
        mb.bootstrap_room = torch.zeros((4, 8), dtype=torch.uint64)
        mb.bootstrap_room[1, 0] = 777
        self.assertEqual(mb.read_scalar_metadata(1)[0], 777)

        dreqs = [
            SimpleNamespace(metadata_buffer_index=0, req=SimpleNamespace(bootstrap_host="127.0.0.1")),
            SimpleNamespace(metadata_buffer_index=1, req=SimpleNamespace(bootstrap_host="127.0.0.1")),
        ]
        polls = [int(KVPoll.Success), int(KVPoll.Success)]
        _apply_metadata_gate(polls, dreqs, mb)
        self.assertEqual(polls, [int(KVPoll.Transferring), int(KVPoll.Success)])
        self.assertEqual(
            _gate_group_failure_on_drain(polls, [SimpleNamespace(), SimpleNamespace()], []),
            polls,
        )


class TestTpu1P1DWave31HostOpt(CustomTestCase):
    def test_prealloc_reservation_fits_skips_evictable_for_base_pool(self):
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        alloc = _make_tpu_swa_allocator(num_full_pages=8, num_swa_pages=8)
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.token_to_kv_pool_allocator = alloc
        pq.tree_cache = SimpleNamespace(
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda _: 0,
        )
        demand = KVDemand(
            full_tokens=8,
            window_tokens={BaseSWAKVPool.WINDOW_SUB_POOL: 8},
        )
        with patch.object(
            decode_mod,
            "evictable_by_sub_pool",
            side_effect=AssertionError("must not call evictable_by_sub_pool"),
        ):
            self.assertTrue(
                pq._prealloc_reservation_fits(
                    demand,
                    full_allocatable_tokens=16,
                    window_allocatable_tokens={BaseSWAKVPool.WINDOW_SUB_POOL: 16},
                    skip_evictable=True,
                )
            )
            self.assertFalse(
                pq._prealloc_reservation_fits(
                    demand,
                    full_allocatable_tokens=4,
                    window_allocatable_tokens={BaseSWAKVPool.WINDOW_SUB_POOL: 16},
                    skip_evictable=True,
                )
            )

    def test_metadata_buffers_clear_slot_np_view_and_checksum(self):
        from sglang.srt.disaggregation.utils import MetadataBuffers

        mb = MetadataBuffers(
            size=4,
            hidden_size=8,
            hidden_states_dtype=torch.bfloat16,
            max_sampling_mask_tokens=0,
            max_top_logprobs_num=4,
            output_dsa_topk_indices_dim=0,
            kv_checksum_enabled=True,
        )
        mb.bootstrap_room[2] = 555
        mb.kv_checksum[2, 0] = 1234
        mb.kv_checksum[2, 1] = 5678
        mb.clear_slot(2)
        self.assertEqual(mb.bootstrap_room[2].tolist(), [0] * 8)
        self.assertEqual(mb.get_kv_checksum(2), (0, 0))

    def test_raiden_on_blocks_unchunked_and_chunked_pull_slice(self):
        import threading
        from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
        from sglang_tpu.disaggregation.raiden.serde import Blocks

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr._state_lock = threading.Lock()
        mgr._status_lock = threading.Lock()
        mgr.request_status = {41: KVPoll.WaitingForInput}
        mgr._aborted = {}
        mgr._failed = set()
        mgr._native_failed = set()
        mgr._completed_recv = set()
        mgr.chunked_transfer = True
        mgr._listener_start_read = False
        mgr.kv_layout = "per_layer"
        mgr._swa_engine = None
        mgr._state_engine = None
        mgr._draft_engine = None
        mgr._unified_swa_pool = None
        mgr._pipeline = None
        mgr._full_engine_max_blocks = 16
        mgr._dynamic_host_staging = True
        mgr._monotonic = lambda: 100.0
        mgr._decode = SimpleNamespace(
            announced_at={},
            last_announced_at={},
            final_seen=set(),
            remote_blocks={},
            remote_endpoint={},
            remote_swa_blocks={},
            remote_swa_endpoint={},
            remote_draft_endpoint={},
            remote_quest_endpoint={},
            remote_draft_swa_blocks={},
            remote_state_rows={},
            remote_state_endpoint={},
            page_tags={},
            decode_aux_index={},
            local_blocks={41: [11, 12, 13]},
            announced_spans={},
            remote_total={},
            chunk_queue={},
            chunk_reads={},
            local_swa_blocks={},
            local_draft_swa_blocks={},
            local_state_rows={},
        )
        mgr._on_blocks(
            Blocks(
                room=41,
                blocks=[21, 22, 23],
                endpoint="tcp://127.0.0.1:9001",
                swa_blocks=[],
                swa_endpoint="",
                aux_blob=b"",
                kv_layout="per_layer",
            ).to_frames()
        )
        self.assertEqual(
            mgr._decode.chunk_queue[41],
            [("41", 41, [0, 1, 2], [21, 22, 23], "tcp://127.0.0.1:9001")],
        )

        # Verify _start_chunked_pull consumes remote/local slices identically.
        started = []
        mgr._pulling = StagingAdmission(16)
        mgr._timeout_s = 60.0
        mgr._ensure_engine = lambda: object()
        mgr._start_read_or_fail = lambda **kw: started.append(
            (kw["remote"], kw["local"])
        ) or True
        self.assertTrue(mgr._start_chunked_pull(41))
        self.assertEqual(started, [([21, 22, 23], [11, 12, 13])])
        self.assertEqual(mgr._pair_blocks([1, 2, 3, 4], [10, 20]), ([3, 4], [10, 20]))
        self.assertEqual(mgr._pair_blocks([1, 2], [10, 20, 30]), ([1, 2], [10, 20]))


class TestTpu1P1DWave32HostAndRaidenOpt(CustomTestCase):
    def test_raiden_pull_req_plumbs_and_clears_decode_prefix_len(self):
        from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender
        from sglang_tpu.disaggregation.raiden.serde import PullReq
        from sglang_tpu.disaggregation.raiden.state import DecodeState, PrefillState

        # Default omit_defaults wire format keeps decode_prefix_len=0 implicit.
        base_frames = PullReq(
            room=7,
            decode_ip="127.0.0.1",
            decode_port=31000,
            decode_pages=3,
        ).to_frames()
        decoded_base = PullReq.from_frames(base_frames)
        self.assertEqual(decoded_base.decode_prefix_len, 0)

        # Non-zero decode_prefix_len round-trips and negative values are rejected.
        frames = PullReq(
            room=8,
            decode_ip="127.0.0.1",
            decode_port=31000,
            decode_pages=3,
            decode_prefix_len=262144,
        ).to_frames()
        decoded = PullReq.from_frames(frames)
        self.assertEqual(decoded.decode_prefix_len, 262144)
        with self.assertRaises(ValueError):
            PullReq(
                room=9,
                decode_ip="127.0.0.1",
                decode_port=31000,
                decode_pages=1,
                decode_prefix_len=-1,
            )

        # Decode send_metadata -> PullReq -> Prefill _on_pull_req -> pop_decode_prefix_len.
        sent_frames = []
        dec_mgr = RaidenKVManager.__new__(RaidenKVManager)
        dec_mgr._state_lock = __import__("threading").Lock()
        dec_mgr._pipeline = None
        dec_mgr._dynamic_host_staging = True
        dec_mgr._bounded_staging = False
        dec_mgr._state_engine = None
        dec_mgr._draft_engine = None
        dec_mgr._unified_swa_pool = None
        dec_mgr._swa_engine = None
        dec_mgr.dram_offload_channel = None
        dec_mgr.local_ip = "127.0.0.2"
        dec_mgr.rank_port = 31001
        dec_mgr.attn_tp_rank = 0
        dec_mgr.waiting_timeout = 60.0
        dec_mgr.request_status = {}
        dec_mgr._status_lock = __import__("threading").Lock()
        dec_mgr._deferred_ack_targets = {}
        dec_mgr._deferred_ack_poisoned_rooms = set()
        dec_mgr._staging_outstanding = {}
        dec_mgr._send_records = None
        dec_mgr._decode = DecodeState()
        dec_mgr._swa_blocks_from_state_indices = lambda s: []
        dec_mgr._state_rows_from_state_indices = lambda s: []
        dec_mgr._draft_swa_blocks_from_state_indices = lambda s: []
        dec_mgr._send_multipart_locked = lambda ep, payload: sent_frames.append(
            (ep, payload)
        )

        receiver = RaidenKVReceiver.__new__(RaidenKVReceiver)
        receiver.kv_mgr = dec_mgr
        receiver.bootstrap_room = 55
        receiver.bootstrap_infos = [{"rank_ip": "127.0.0.1", "rank_port": 31000}]
        receiver.conclude_state = None
        receiver.send_metadata(
            np.array([10, 11], dtype=np.int32),
            aux_index=3,
            state_indices=[],
            decode_prefix_len=262144,
        )
        self.assertEqual(len(sent_frames), 1)

        pre_mgr = RaidenKVManager.__new__(RaidenKVManager)
        pre_mgr._state_lock = __import__("threading").Lock()
        pre_mgr._status_lock = __import__("threading").Lock()
        pre_mgr.request_status = {}
        pre_mgr._aborted = {}
        pre_mgr.dram_offload_channel = None
        pre_mgr._pipeline = None
        pre_mgr._pulling = None
        pre_mgr._pulling_cleared = set()
        pre_mgr._reshard_plans = None
        pre_mgr._send_reads = set()
        pre_mgr._completed_send = set()
        pre_mgr._send_done_at = {}
        pre_mgr._completed_recv = set()
        pre_mgr._failed = set()
        pre_mgr._native_failed = set()
        pre_mgr._swa_req_id = lambda r: f"swa:{r}"
        pre_mgr._state_req_id = lambda r: f"state:{r}"
        pre_mgr._draft_req_id = lambda r: f"draft:{r}"
        pre_mgr.req_to_decode_prefix_len = {}
        pre_mgr._decode = None
        pre_mgr._prefill = PrefillState(announce_pages=0)
        pre_mgr._tombstone_reason_locked = lambda r: None
        pre_mgr._maybe_reply = lambda r: None

        pre_mgr._on_pull_req(sent_frames[0][1])
        self.assertEqual(pre_mgr.req_to_decode_prefix_len[55], 262144)

        sender = RaidenKVSender.__new__(RaidenKVSender)
        sender.kv_mgr = pre_mgr
        sender.bootstrap_room = 55
        self.assertEqual(sender.pop_decode_prefix_len(), 262144)
        self.assertEqual(sender.pop_decode_prefix_len(), 0)

        # _drop_room_state also clears unpopped req_to_decode_prefix_len entries.
        pre_mgr.req_to_decode_prefix_len[77] = 1024
        pre_mgr._drop_room_state(77)
        self.assertNotIn(77, pre_mgr.req_to_decode_prefix_len)

    def test_radix_key_zero_copy_page_aligned_and_tail_collect(self):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        tokens = list(range(10, 27))  # 17 tokens -> page_size=4 aligns to 16
        rk = RadixKey(tokens, extra_key="e1", cache_salt="s1")
        aligned = rk.page_aligned(4)
        self.assertIs(aligned.token_ids, tokens)
        self.assertEqual(len(aligned), 16)
        self.assertEqual(list(aligned), tokens[:16])
        self.assertIs(aligned.page_aligned(4), aligned)

        # Bigram mode maintains N+1 raw token backing on limit truncation.
        bk = RadixKey(tokens, is_bigram=True)  # len = 16 -> exact multiple of 4
        self.assertIs(bk.page_aligned(4), bk)
        bk_unaligned = RadixKey(tokens[:-1], is_bigram=True)  # len = 15 -> 12
        bk_aligned = bk_unaligned.page_aligned(4)
        self.assertIs(bk_aligned.token_ids, bk_unaligned.token_ids)
        self.assertEqual(len(bk_aligned), 12)
        self.assertEqual(len(bk_aligned.raw_token_ids()), 13)
        self.assertEqual(list(bk_aligned), list(zip(tokens[:12], tokens[1:13])))

        # Single-chunk fast path & collect_full_device_indices_tail exact parity.
        alloc = _make_tpu_swa_allocator(num_full_pages=16, num_swa_pages=8)
        r2t = DecodeReqToTokenPool(
            size=4,
            max_context_len=64,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=4,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=r2t,
            token_to_kv_pool_allocator=alloc,
            page_size=PAGE,
            sliding_window_size=8,
            is_eagle=False,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=8),
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
            cache = UnifiedRadixCache(params)

        core = cache.tree_core
        n1 = core._add_new_node(
            core.root_node,
            RadixKey(list(range(8))),
            torch.arange(100, 108, dtype=torch.int64),
        )
        single = core.collect_full_device_indices(n1.id, core.root_node.id)
        self.assertTrue(torch.equal(single, torch.arange(100, 108, dtype=torch.int64)))

        n2 = core._add_new_node(
            n1,
            RadixKey(list(range(8, 16))),
            torch.arange(200, 208, dtype=torch.int64),
        )
        n3 = core._add_new_node(
            n2,
            RadixKey(list(range(16, 20))),
            torch.arange(300, 304, dtype=torch.int64),
        )
        full = core.collect_full_device_indices(n3.id, core.root_node.id)
        for off in (0, 4, 8, 12, 16, 20, 24):
            tail, total_len = core.collect_full_device_indices_tail(
                n3.id, core.root_node.id, off
            )
            self.assertEqual(total_len, 20)
            self.assertTrue(torch.equal(tail, full[off:]))

    def test_unified_radix_cache_duplicate_finished_checkpoint_and_prefix_reuse(self):
        from sglang.srt.environ import envs
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.common import (
            checkpoint_kv_cache,
            match_kv_cache,
            release_kv_cache,
        )
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.server_args import ServerArgs
        from sglang.test.tree_slots import tree_slots_of

        # Initialize full + SWA allocator compatible with checkpoint/release.
        full_alloc = TpuPagedTokenToKVPoolAllocator(
            size=64 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        swa_alloc = TpuPagedTokenToKVPoolAllocator(
            size=32 * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        size_full = 64 * PAGE
        mapping = torch.cat(
            [
                torch.zeros(size_full + PAGE, dtype=torch.int64),
                torch.tensor([-1], dtype=torch.int64),
            ]
        )
        kvcache = SimpleNamespace(
            full_to_swa_index_mapping=mapping,
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda idx: mapping[idx.long()],
            device="cpu",
            page_size=PAGE,
            window_sizes={"swa": 8},
            get_kv_size=lambda: (size_full, 32 * PAGE),
            is_hybrid_swa=True,
            window_pool_names=lambda: ["swa"],
        )
        alloc = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
        alloc._size_full = size_full
        alloc._size_swa = 32 * PAGE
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
        alloc.need_sort = False
        alloc.free_pages = None
        alloc.release_pages = None
        alloc.free_group = None
        alloc.swa_free_group = []
        alloc.swa_page_ids_group = []
        alloc.free_group_begin = lambda: None
        alloc.free_group_end = lambda: None

        r2t = DecodeReqToTokenPool(
            size=8,
            max_context_len=128,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=8,
        )
        storage = StaticKVStorage(r2t, alloc)
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=r2t,
            token_to_kv_pool_allocator=alloc,
            page_size=PAGE,
            sliding_window_size=8,
            is_eagle=False,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=8),
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
            cache = UnifiedRadixCache(params)

        publish(ServerArgs(model_path="dummy"), role="scheduler")
        try:
            sp = SamplingParams(max_new_tokens=1, temperature=0.0)
            sp.normalize(None)
            prefix = list(range(100, 132))  # 32 tokens (8 pages)
            toks1 = prefix + list(range(500, 514))  # 46 tokens -> 44 aligned
            req1 = Req("r1", "", toks1, sp)
            storage.acquire([req1])
            req1.kv.commit_prealloc(len(toks1))
            kv_loc1 = alloc_for_decode_prealloc(
                storage,
                alloc,
                req=req1,
                fill_len=len(toks1),
                delta_len=len(toks1),
                prefix_len=0,
                total_prefix_len=0,
                prefix_indices=None,
                uses_swa_tail=True,
                window_tails={"swa": len(toks1) - ((len(toks1) - 12) // PAGE) * PAGE},
                req_to_token_pool=r2t,
                tree_cache=cache,
            )
            r2t.req_to_token[req1.kv.req_pool_idx, : len(toks1)] = kv_loc1
            req1.prefix_len = 0
            req1.extend_end = len(toks1)
            req1.full_untruncated_fill_ids = list(toks1) + [42]
            req1.output_ids = [42]

            checkpoint_kv_cache(req1, cache)
            req1.update_finish_state()
            with patch.object(
                cache, "insert", side_effect=AssertionError("redundant insert")
            ):
                release_kv_cache(req1, cache, checkpoint=True)

            # Second request reuses prefix via match_kv_cache, checkpoints tail, and hits fast-path on release.
            toks2 = prefix + list(range(600, 614))
            req2 = Req("r2", "", toks2, sp)
            res2 = match_kv_cache(
                req2,
                cache,
                req2.origin_input_ids,
                cow_mamba=False,
                max_prefix_len=len(toks2) - 12,
                ignore_swa_kv_miss=True,
            )
            p_idx = cache.prefix_device_indices(req2)
            self.assertEqual(len(p_idx), 32)
            req2.lock = cache.lock(res2.last_device_node)
            req2.kv.protect_prefix(32)
            storage.acquire([req2])
            req2.kv.commit_prealloc(len(toks2))
            r2t.req_to_token[req2.kv.req_pool_idx, :32] = p_idx
            kv_loc2 = alloc_for_decode_prealloc(
                storage,
                alloc,
                req=req2,
                fill_len=len(toks2),
                delta_len=len(toks2) - 32,
                prefix_len=32,
                total_prefix_len=32,
                prefix_indices=p_idx,
                uses_swa_tail=True,
                window_tails={"swa": len(toks2) - ((len(toks2) - 12) // PAGE) * PAGE},
                req_to_token_pool=r2t,
                tree_cache=cache,
            )
            r2t.req_to_token[req2.kv.req_pool_idx, 32 : len(toks2)] = kv_loc2
            req2.prefix_len = 32
            req2.extend_end = len(toks2)
            req2.full_untruncated_fill_ids = list(toks2) + [43]
            req2.output_ids = [43]

            checkpoint_kv_cache(req2, cache)
            req2.update_finish_state()
            with patch.object(
                cache, "insert", side_effect=AssertionError("redundant insert")
            ):
                release_kv_cache(req2, cache, checkpoint=True)

            # Verify no page leaks after evicting all cached tokens.
            cache.evict(EvictParams(num_tokens=1000))
            self.assertEqual(full_alloc.available_size(), 64 * PAGE)
            self.assertEqual(swa_alloc.available_size(), 32 * PAGE)
        finally:
            reset_context()


class TestTpu1P1DWave33HostAndRaidenOpt(CustomTestCase):
    def test_invariant_checker_deduplicates_unchanged_idle_ticks_and_catches_changes(
        self,
    ):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler_components.invariant_checker import (
            SchedulerInvariantChecker,
        )
        from sglang.srt.managers.scheduler_components.pool_stats_observer import (
            PoolStats,
        )
        from sglang.srt.managers.scheduler_components.state_check import CheckPhase
        from sglang.test.test_utils import published_topology

        ps = PoolStats(
            full_num_used=0,
            full_token_usage=0.0,
            full_available_size=64,
            full_evictable_size=0,
            full_capacity=64,
            windows=(),
            is_hybrid_ssm=False,
        )
        req_pool = SimpleNamespace(
            free_slots=[0, 1, 2, 3],
            size=4,
            pre_alloc_size=0,
        )
        alloc = SimpleNamespace(free_pages=torch.arange(1, 65, dtype=torch.int32))
        observer = SimpleNamespace(
            get_pool_stats=MagicMock(return_value=ps),
            session_held_tokens=lambda: 0,
            session_held_req_count=lambda: 0,
            storage=SimpleNamespace(accounting_violations=lambda: []),
        )
        tree_cache = SimpleNamespace(
            full_protected_size=lambda: 0,
            full_evictable_size=lambda: 0,
            protected_size=lambda: 0,
            evictable_size=lambda: 0,
            supports_prefix_sharing=lambda: True,
            supports_swa=lambda: False,
            supports_mamba=lambda: False,
            sanity_check=MagicMock(),
        )
        checker = SchedulerInvariantChecker(
            disaggregation_mode=DisaggregationMode.NULL,
            page_size=1,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=alloc,
            req_to_token_pool=req_pool,
            pool_stats_observer=observer,
            scheduler_stage_metrics=None,
            idle_recheck_interval_s=10.0,
        )

        with published_topology():
            # Repeated unchanged IDLE ticks execute get_pool_stats() once.
            for _ in range(5):
                checker.run(CheckPhase.IDLE)
            self.assertEqual(observer.get_pool_stats.call_count, 1)

            # Direct pool free_pages mutation invalidates the O(1) signature immediately.
            alloc.free_pages = torch.arange(1, 65, dtype=torch.int32)[:-1]
            observer.get_pool_stats.return_value = PoolStats(
                full_num_used=1,
                full_token_usage=1.0 / 64.0,
                full_available_size=63,
                full_evictable_size=1,
                full_capacity=64,
                windows=(),
                is_hybrid_ssm=False,
            )
            tree_cache.evictable_size = lambda: 1
            checker.run(CheckPhase.IDLE)
            self.assertEqual(observer.get_pool_stats.call_count, 2)

            # FLUSH / BUSY transitions mark idle dirty immediately.
            checker.run(CheckPhase.FLUSH)
            self.assertEqual(observer.get_pool_stats.call_count, 3)
            checker.run(CheckPhase.IDLE)
            self.assertEqual(observer.get_pool_stats.call_count, 4)

    def test_serde_aux_blob_round_trip_handles_empty_and_binary_slots(self):
        import ctypes
        from sglang_tpu.disaggregation.raiden.serde import (
            read_aux_blob,
            write_aux_blob,
        )

        slot0 = (ctypes.c_byte * 16)()
        slot1 = (ctypes.c_byte * 0)()
        slot2 = (ctypes.c_byte * 24)()
        src0 = bytes(range(8))
        src2 = b"\x00\xff\x01\xfe" * 3
        (ctypes.c_byte * 8).from_address(ctypes.addressof(slot0) + 8)[:] = src0
        (ctypes.c_byte * 12).from_address(ctypes.addressof(slot2) + 12)[:] = src2

        ptrs = [
            ctypes.addressof(slot0),
            ctypes.addressof(slot1),
            ctypes.addressof(slot2),
        ]
        lens = [8, 0, 12]
        blob = read_aux_blob(ptrs, lens, aux_index=1)

        dst0 = (ctypes.c_byte * 16)()
        dst1 = (ctypes.c_byte * 0)()
        dst2 = (ctypes.c_byte * 24)()
        d_ptrs = [
            ctypes.addressof(dst0),
            ctypes.addressof(dst1),
            ctypes.addressof(dst2),
        ]
        write_aux_blob(d_ptrs, lens, aux_index=1, blob=blob)

        self.assertEqual(ctypes.string_at(d_ptrs[0] + 8, 8), src0)
        self.assertEqual(ctypes.string_at(d_ptrs[2] + 12, 12), src2)

    def test_raiden_has_waiting_chunk_pulls_gates_active_sweep(self):
        from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager

        class _Pulling:
            def __len__(self):
                return 1

        mgr = object.__new__(RaidenKVManager)
        mgr.chunked_transfer = True
        mgr._decode = SimpleNamespace(chunk_queue={})
        mgr._pulling = _Pulling()
        self.assertFalse(mgr._has_waiting_chunk_pulls())

        mgr._decode.chunk_queue[7] = [("7#0", 7, [0], [1], "tcp://127.0.0.1:1")]
        self.assertTrue(mgr._has_waiting_chunk_pulls())

        mgr.chunked_transfer = False
        self.assertFalse(mgr._has_waiting_chunk_pulls())

    def test_move_preallocated_lazy_budget_refresh_and_window_cache(self):
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
            move,
        )

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.pp_size = 1
        pq.gloo_group = object()
        pq.tp_rank = 0
        pq.defer_publish = False
        pq._defer_publish = False
        pq.enable_staging = False
        pq.draft_kv_ring = None
        pq._uses_swa_reservation = lambda: True
        pq._uses_swa_tail_prealloc = lambda: True
        pq._storage = lambda: None
        pq._hicache_pending_restore_tokens = lambda: 0
        pq._retracted_token_counts = lambda: (0, {})
        pq._running_window_retractable_tokens = lambda: {"window_2047": 0}
        pq._resolve_pending_reqs = lambda: None
        pq._update_handshake_waiters = lambda *a, **kw: None
        pq.note_destinations_queued = lambda n: None
        pq.req_to_token_pool = SimpleNamespace(
            available_size=lambda: 10, holds_state_slots=False
        )
        pq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 10
        )
        pq.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=512, window_pool_names=lambda: ("window_2047",), state=None
        )
        pq.tree_cache = SimpleNamespace()
        pq.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            enable_priority_scheduling=False,
            enable_hisparse=False,
            enable_lora=False,
            enable_decode_hicache=False,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            request_retirer=SimpleNamespace(release=lambda *a, **kw: None),
        )
        pq.num_reserved_decode_tokens = 8
        pq._window_tails = MagicMock(return_value={"window_2047": 512})
        pq._prealloc_required = MagicMock(
            return_value=(512, {"window_2047": 512})
        )
        pq._pending_state_slots = lambda req: 0
        pq._prealloc_demand = lambda req, full_toks, **kw: (full_toks, kw)
        pq._prealloc_reservation_fits = lambda *a, **kw: True
        pq._reclaim_prealloc_capacity = lambda *a, **kw: None
        pq._pre_alloc = lambda req, *a, **kw: torch.zeros(1, dtype=torch.int32)
        pq._publish_destination = lambda **kw: None
        pq.queue = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda x: x.req)
        dst = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        pq.transfer_queue = SimpleNamespace(queue=dst)

        def _make_dreq(rid):
            req = SimpleNamespace(
                rid=rid,
                finished_reason=None,
                origin_input_ids=[1],
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=8),
                kv=SimpleNamespace(protect_prefix=lambda n: None),
                priority=0,
                lora_id=None,
                linker_offload_skip_prefix_len=0,
                owner_list=None,
            )
            dreq = SimpleNamespace(
                req=req,
                kv_receiver=SimpleNamespace(clear=lambda: None, abort=lambda: None),
                waiting_for_input=True,
                is_rebootstrap=False,
            )
            return dreq

        reqs = [_make_dreq("r0"), _make_dreq("r1"), _make_dreq("r2")]
        reqs[2].waiting_for_input = False
        move(reqs, pq.queue)

        with (
            patch.object(
                pq, "_allocatable_token_budgets", return_value=10000
            ) as mock_full_budget,
            patch.object(
                pq,
                "_window_allocatable_token_budgets",
                return_value={"window_2047": 10000},
            ) as mock_win_budget,
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
            patch.object(
                decode_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=True),
            ),
        ):
            admitted, failed = pq.move_preallocated(dst)

        self.assertEqual(len(admitted), 2)
        self.assertEqual(len(failed), 0)
        # Initial budget (1) + lazy refresh before r1 (1); r2 is not waiting_for_input -> skipped.
        self.assertEqual(mock_full_budget.call_count, 2)
        self.assertEqual(mock_win_budget.call_count, 2)
        # Same fill_len across r0 & r1 -> _window_tails computed once and cached.
        self.assertEqual(pq._window_tails.call_count, 1)


class TestTpu1P1DWave34HostAndRaidenOpt(unittest.TestCase):
    """Wave-34 unit coverage: node-fanout empty-poll SHM fast path, high-RAM host staging auto-scaling, remaining-token SWA reserve, and SHM checked poll fast path."""

    def test_node_fanout_empty_poll_skips_gloo_with_shm_exchange(self):
        from sglang.srt.managers.scheduler_components import request_receiver as rr_mod

        rr = rr_mod.SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_from_rpc=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            server_args=SimpleNamespace(),
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        broadcaster = MagicMock()
        broadcaster.broadcast.side_effect = lambda reqs: (
            reqs if reqs is not None else ["remote-req"]
        )
        exchange = MagicMock()
        tp_group = SimpleNamespace(
            rank=0,
            ranks=[0, 1, 2, 3],
            cpu_group=object(),
        )
        parallel = SimpleNamespace(
            attn_dp_enabled=False,
            tp_size=4,
            nnodes=2,
            tp_group=tp_group,
        )

        # Empty poll on source rank: exchange returns [[0]], broadcaster.broadcast must NOT be called.
        exchange.allgather.return_value = [[0], [0], [0], [0]]
        with (
            patch.object(rr_mod, "node_fanout_enabled", return_value=True),
            patch.object(rr_mod, "get_parallel", return_value=parallel),
            patch.object(rr_mod, "get_node_fanout", return_value=broadcaster) as get_nf,
            patch.object(rr_mod, "get_shm_exchange", return_value=exchange),
        ):
            out = rr._broadcast_reqs_across_ranks([])
            self.assertEqual(out, [])
            get_nf.assert_called_once_with(tp_group, 2)
            broadcaster.broadcast.assert_not_called()

            # Non-src rank with empty poll also skips Gloo and returns [].
            tp_group.rank = 2
            out_worker = rr._broadcast_reqs_across_ranks(None)
            self.assertEqual(out_worker, [])
            broadcaster.broadcast.assert_not_called()

            # Non-empty poll: exchange reports [[1]], delegates cleanly to broadcaster.broadcast.
            tp_group.rank = 0
            exchange.allgather.return_value = [[1], [0], [0], [0]]
            out_nonempty = rr._broadcast_reqs_across_ranks(["req-1"])
            self.assertEqual(out_nonempty, ["req-1"])
            broadcaster.broadcast.assert_called_once_with(["req-1"])

    def test_auto_rank_budget_scales_on_high_ram_hosts_and_respects_overrides(self):
        from sglang_tpu.disaggregation.raiden.host_pool import (
            WINDOW_SLOTS_PER_FULL_SLOT,
            auto_rank_budget_bytes,
            slots_within_budget,
        )

        gb = 1024**3
        # pd222-p256k shape: 2.18 GiB full slot, 0.056 GiB SWA slot, 8 ranks/host.
        full_slot = int(2.18 * gb)
        swa_slot = int(0.056 * gb)
        base_rank = 8.0 * gb

        # Small / CI host (< 256 GiB MemAvailable): unchanged 8 GiB -> 3 full slots.
        kept_small = auto_rank_budget_bytes(
            base_budget_bytes=base_rank,
            local_ranks=8,
            full_slot_bytes=full_slot,
            other_slot_bytes_per_group=swa_slot,
            other_slots_per_full_slot=WINDOW_SLOTS_PER_FULL_SLOT,
            ceiling=64,
            env_is_set=False,
            meminfo_gb=(120.0, 96.0),
        )
        self.assertEqual(kept_small, base_rank)

        # Explicit override: always respected even on 768 GiB host.
        kept_override = auto_rank_budget_bytes(
            base_budget_bytes=base_rank,
            local_ranks=8,
            full_slot_bytes=full_slot,
            other_slot_bytes_per_group=swa_slot,
            other_slots_per_full_slot=WINDOW_SLOTS_PER_FULL_SLOT,
            ceiling=64,
            env_is_set=True,
            meminfo_gb=(768.0, 580.0),
        )
        self.assertEqual(kept_override, base_rank)

        # Unset on 768 GiB TPU host (~580 GiB free): unlocks SWA c64 concurrency & >=10 full slots.
        scaled = auto_rank_budget_bytes(
            base_budget_bytes=base_rank,
            local_ranks=8,
            full_slot_bytes=full_slot,
            other_slot_bytes_per_group=swa_slot,
            other_slots_per_full_slot=WINDOW_SLOTS_PER_FULL_SLOT,
            ceiling=64,
            env_is_set=False,
            meminfo_gb=(768.0, 580.0),
        )
        slots = slots_within_budget(
            scaled, full_slot + WINDOW_SLOTS_PER_FULL_SLOT * swa_slot, 64
        )
        self.assertGreaterEqual(slots, 10)
        self.assertEqual(min(slots * WINDOW_SLOTS_PER_FULL_SLOT, 64), 64)

    def test_active_reserved_tokens_caps_running_reqs_by_remaining_decode_budget(self):
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.num_reserved_decode_tokens = 512
        pq.token_to_kv_pool_allocator = SimpleNamespace(
            window_pool_names=lambda: ("window_2047",)
        )
        pq._uses_swa_tail_prealloc = lambda: True
        pq._window_tails = MagicMock(return_value={"window_2047": 512})

        r_near_end = SimpleNamespace(
            origin_input_ids=[1] * 100,
            output_ids=[2] * 980,
            sampling_params=SimpleNamespace(max_new_tokens=1024),
        )
        r_early = SimpleNamespace(
            origin_input_ids=[1] * 100,
            output_ids=[2] * 10,
            sampling_params=SimpleNamespace(max_new_tokens=1024),
        )
        pq.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[r_near_end, r_early]),
            waiting_queue=[],
        )
        pq.transfer_queue = SimpleNamespace(queue=SimpleNamespace(items=lambda: ()))
        pq._host_staged_admission_stats = None

        # r_near_end: cap=1024, generated=980 -> rem=45 (with +1 overlap margin).
        # r_early: rem=1015 -> capped at 512. Plus 1 pending prealloc req -> 512.
        reserved = pq._active_reserved_tokens(n_active=3)
        self.assertEqual(reserved, 45 + 512 + 512)

        # Same prompt_len across running requests caches _window_tails lookup.
        retractable = pq._running_window_retractable_tokens()
        self.assertEqual(pq._window_tails.call_count, 1)
        self.assertEqual(retractable["window_2047"], (512 + 980) + (512 + 10))

    def test_shm_all_reduce_uint8_min_checked_fast_paths(self):
        from sglang.srt.disaggregation.utils import _shm_all_reduce_uint8_min_checked

        ex = MagicMock()
        self.assertEqual(_shm_all_reduce_uint8_min_checked([], ex, 1.0), [])
        ex.allgather_checked.assert_called_once_with(0, (), timeout_s=1.0)

        # Identical words across peers returns exact input list without mismatch work.
        polls = [2]
        ex.allgather_checked.reset_mock()
        ex.allgather_checked.return_value = [[1, 2], [1, 2]]
        res = _shm_all_reduce_uint8_min_checked(polls, ex, 1.0)
        self.assertIs(res, polls)

        # Multi-word diverging polls across ranks reduces elementwise MIN accurately.
        polls7 = [3, 4, 2, 5, 4, 3, 2]
        w0_a = sum((v & 0xFF) << (8 * i) for i, v in enumerate(polls7[:5]))
        w1_a = sum((v & 0xFF) << (8 * i) for i, v in enumerate(polls7[5:]))
        peer7 = [3, 1, 2, 5, 2, 3, 0]
        w0_b = sum((v & 0xFF) << (8 * i) for i, v in enumerate(peer7[:5]))
        w1_b = sum((v & 0xFF) << (8 * i) for i, v in enumerate(peer7[5:]))
        ex.allgather_checked.return_value = [[7, w0_a, w1_a], [7, w0_b, w1_b]]
        res7 = _shm_all_reduce_uint8_min_checked(polls7, ex, 1.0)
        self.assertEqual(res7, [3, 1, 2, 5, 2, 3, 0])


class TestTpu1P1DWave35AllocatorAndSwaDeltaOpt(CustomTestCase):
    def test_alloc_extend_vectorized_cpu_bs1_prefix_gt0_parity(self):
        from sglang_tpu.allocator_tpu import alloc_extend_vectorized_cpu

        def _ref_single(prefix0, seq0, last0, free_pages, page_size):
            out = []
            cur = last0
            pos = prefix0
            fp_idx = 0
            while pos < seq0:
                if pos % page_size == 0:
                    cur = int(free_pages[fp_idx]) * page_size
                    fp_idx += 1
                else:
                    cur += 1
                out.append(cur)
                pos += 1
            return out

        cases = [
            # (page_size, prefix0, seq0, last0, free_pages)
            (16, 0, 0, -1, []),
            (16, 512, 512, 8191, []),
            (16, 5, 11, 164, []),  # Fits inside current partial page; free_pages unused.
            (16, 5, 20, 164, [42]),  # Partial current + 1 partial new page.
            (16, 5, 32, 164, [42]),  # Partial current + 1 exact new page.
            (16, 5, 41, 164, [42, 9]),  # Partial current + 1 full + 1 partial.
            (512, 513, 1540, 2048, [11, 25, 3]),  # 511 + 512 + 4 on 512B pages.
            (512, 1024, 2560, 999999, [7, 13, 29]),  # Aligned prefix0 > 0, whole pages.
            (512, 1024, 2565, 999999, [7, 13, 29, 31]),  # Aligned prefix0 > 0 + tail.
        ]
        for page_size, prefix0, seq0, last0, fp in cases:
            total = seq0 - prefix0
            out = torch.full((max(total, 1),), -777, dtype=torch.int32)
            free_t = torch.tensor(fp, dtype=torch.int32)
            alloc_extend_vectorized_cpu(
                torch.tensor([prefix0], dtype=torch.int64),
                torch.tensor([seq0], dtype=torch.int64),
                torch.tensor([last0], dtype=torch.int64),
                free_t,
                out,
                page_size,
            )
            expected = _ref_single(prefix0, seq0, last0, fp, page_size)
            self.assertEqual(out[:total].tolist(), expected)

    def test_tpu_allocator_aligned_prefix_gt0_and_mark_released_512(self):
        alloc = TpuPagedTokenToKVPoolAllocator(
            size=600 * 512,
            page_size=512,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )

        class _NoCpuTouch:
            device = SimpleNamespace(type="tpu")

            def cpu(self):
                raise AssertionError("page-aligned bs=1 alloc_extend must not sync last_loc")

        out = alloc.alloc_extend(
            prefix_lens=torch.tensor([1024], dtype=torch.int64),
            prefix_lens_cpu=torch.tensor([1024], dtype=torch.int64),
            seq_lens=torch.tensor([2560], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([2560], dtype=torch.int64),
            last_loc=_NoCpuTouch(),
            extend_num_tokens=1536,
            return_host=True,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.numel(), 1536)
        self.assertEqual(out[::512].tolist(), [512, 1024, 1536])

        # Allocate 512 pages and verify O(n) n<=4096 _mark_released clean & duplicate paths.
        big = alloc.alloc(512 * 512)
        self.assertEqual(big.numel(), 512 * 512)
        alloc.free(big)

        # Freeing a page-id tensor with a duplicate page at n=512 still detects double-free.
        big2 = alloc.alloc(512 * 512)
        dup_pages = big2[::512] // 512
        dup_pages[-1] = dup_pages[0]
        with self.assertRaises(RuntimeError):
            alloc.free_page_ids(dup_pages)

    def test_alloc_extend_swa_tail_aligned_prefix_gt0_fast_path_parity(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod

        ps = 512
        num_full_pages = 16
        num_swa_pages = 16

        def _build_swa(debug_mode: bool):
            full_alloc = TpuPagedTokenToKVPoolAllocator(
                size=num_full_pages * ps,
                page_size=ps,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            swa_alloc = TpuPagedTokenToKVPoolAllocator(
                size=num_swa_pages * ps,
                page_size=ps,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            full_alloc.debug_mode = debug_mode
            swa_alloc.debug_mode = debug_mode
            mapping = torch.full(
                ((num_full_pages + 1) * ps + 1,), -1, dtype=torch.int64, device="cpu"
            )
            kvcache = SimpleNamespace(
                full_to_swa_index_mapping=mapping,
                swa_req_ring_size=None,
                translate_loc_from_full_to_swa=lambda idx: mapping[idx.long()],
                _swa_map_version=0,
            )
            alloc = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
            alloc._size_full = num_full_pages * ps
            alloc._size_swa = num_swa_pages * ps
            alloc.page_size = ps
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

        class _NoCpuTouch:
            device = SimpleNamespace(type="tpu")

            def cpu(self):
                raise AssertionError("fast path must not touch last_loc")

        fast_alloc = _build_swa(debug_mode=False)
        ref_alloc = _build_swa(debug_mode=True)

        prefix0 = 1024  # Page-aligned prefix > 0 (e.g. 1P1D radix cache hit).
        seq0 = 3587  # extend=2563 tokens, 6 full pages (last partial=3).
        swa_tail_len = 1539  # tail_start=1024 (aligned to ps=512): 2 zeroed non-tail pages + 4 tail pages.
        extend = seq0 - prefix0
        prefix_t = torch.tensor([prefix0], dtype=torch.int64)
        seq_t = torch.tensor([seq0], dtype=torch.int64)
        ref_last = torch.tensor([3 * ps - 1], dtype=torch.int64)

        with (
            patch.object(swa_mod, "_is_tpu", True),
            patch.object(
                swa_mod,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            host_buf = torch.empty((extend + 8,), dtype=torch.int32)
            out_fast = fast_alloc.alloc_extend_swa_tail(
                prefix_lens=prefix_t,
                prefix_lens_cpu=prefix_t,
                seq_lens=seq_t,
                seq_lens_cpu=seq_t,
                last_loc=_NoCpuTouch(),
                extend_num_tokens=extend,
                swa_tail_len=swa_tail_len,
                out_indices_cpu=host_buf,
                return_host=True,
            )
            out_ref = ref_alloc.alloc_extend_swa_tail(
                prefix_lens=prefix_t,
                prefix_lens_cpu=prefix_t,
                seq_lens=seq_t,
                seq_lens_cpu=seq_t,
                last_loc=ref_last,
                extend_num_tokens=extend,
                swa_tail_len=swa_tail_len,
                return_host=True,
            )

        self.assertEqual(out_fast.tolist(), out_ref.tolist())
        self.assertTrue(
            torch.equal(
                fast_alloc.full_to_swa_index_mapping,
                ref_alloc.full_to_swa_index_mapping,
            )
        )
        # Non-tail pages [0:1024] zeroed; tail tokens mapped identically to SWA pool.
        self.assertTrue(
            torch.all(
                fast_alloc.full_to_swa_index_mapping[out_fast[:-swa_tail_len].long()] == 0
            )
        )
        self.assertGreaterEqual(
            getattr(fast_alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0), 1
        )

    def test_kv_to_page_indices_cpu_fast_path(self):
        from sglang.srt.mem_cache.common import kv_to_page_indices

        for ps in (512, 12):
            for dtype in (torch.int32, torch.int64):
                t = torch.arange(0, 5 * ps, dtype=dtype)
                res = kv_to_page_indices(t, ps)
                ref = (t[::ps] // ps).cpu().numpy()
                np.testing.assert_array_equal(res, ref)
                self.assertEqual(res.dtype, ref.dtype)

        empty = torch.empty((0,), dtype=torch.int32)
        np.testing.assert_array_equal(kv_to_page_indices(empty, 512), np.empty((0,), dtype=np.int32))

        with_neg = torch.tensor([-512, *([0] * 511), 1024, *([0] * 511)], dtype=torch.int32)
        np.testing.assert_array_equal(
            kv_to_page_indices(with_neg, 512), np.array([-1, 2], dtype=np.int32)
        )


class TestTpu1P1DWave36SwaFreeAndAllocatorOpt(CustomTestCase):
    def test_tpu_allocator_free_and_free_segment_int64_and_free_group(self):
        ps = 512
        for debug_mode in (False, True):
            alloc = TpuPagedTokenToKVPoolAllocator(
                size=16 * ps,
                page_size=ps,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            alloc.debug_mode = debug_mode
            init_avail = alloc.available_size()

            # Empty free / free_segment are safe no-ops.
            alloc.free(torch.empty((0,), dtype=torch.int64))
            alloc.free_segment(torch.empty((0,), dtype=torch.int64), start_pos=0)
            self.assertEqual(alloc.available_size(), init_avail)

            # int64 tokens + duplicate tokens within pages deduplicate cleanly on free().
            toks = alloc.alloc(3 * ps)
            dup_toks = torch.cat([toks, toks[:ps].flip(0)]).to(torch.int64)
            alloc.free(dup_toks)
            self.assertEqual(alloc.available_size(), init_avail)
            self.assertEqual(alloc.free_pages.dtype, torch.int32)

            # Deferred free_group_begin/free_group_end preserves int32 pool dtype.
            toks2 = alloc.alloc(2 * ps)
            alloc.free_group_begin()
            alloc.free(toks2[:ps].to(torch.int64))
            self.assertEqual(alloc.available_size(), init_avail - 2 * ps)
            alloc.free(toks2[ps:].to(torch.int64))
            alloc.free_group_end()
            self.assertEqual(alloc.available_size(), init_avail)
            self.assertEqual(alloc.free_pages.dtype, torch.int32)

            # free_segment on int64 KV-row slice restores pages without full copy.
            toks3 = alloc.alloc(4 * ps).to(torch.int64)
            alloc.free_segment(toks3, start_pos=ps)
            self.assertEqual(alloc.available_size(), init_avail)
            self.assertEqual(alloc.free_pages.dtype, torch.int32)
            with self.assertRaises(AssertionError):
                alloc.free_segment(toks3, start_pos=1)

    def test_swa_free_swa_free_full_and_invariant_warn_parity(self):
        import sglang.srt.mem_cache.allocator.swa as swa_mod
        from sglang.srt.environ import InvariantCheckLevel

        ps = 512
        num_pages = 16

        def _make_swa():
            fa = TpuPagedTokenToKVPoolAllocator(
                size=num_pages * ps,
                page_size=ps,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            sa = TpuPagedTokenToKVPoolAllocator(
                size=num_pages * ps,
                page_size=ps,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            m = torch.zeros(((num_pages + 1) * ps + 1,), dtype=torch.int64)
            sw = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
            sw._size_full = num_pages * ps
            sw._size_swa = num_pages * ps
            sw.page_size = ps
            sw.dtype = torch.bfloat16
            sw.device = "cpu"
            sw._kvcache = SimpleNamespace(
                full_to_swa_index_mapping=m,
                swa_req_ring_size=None,
                translate_loc_from_full_to_swa=lambda idx: m[idx.long()],
            )
            sw._swa_req_ring = False
            sw.full_attn_allocator = fa
            sw.swa_attn_allocator = sa
            sw.full_to_swa_index_mapping = m
            sw.draft_swa_sidecar = None
            sw.kv_free_fence = None
            sw.free_group = None
            sw.swa_free_group = []
            sw.swa_page_ids_group = []
            return sw

        sw = _make_swa()
        with (
            patch.object(swa_mod, "_is_tpu", True),
            patch.object(
                swa_mod,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            pr = torch.tensor([0], dtype=torch.int64)
            sq = torch.tensor([6 * ps], dtype=torch.int64)
            ll = torch.tensor([-1], dtype=torch.int64)
            out = sw.alloc_extend_swa_tail(
                pr, pr, sq, sq, ll, 6 * ps, 2 * ps, return_host=True
            )
            self.assertEqual(sw.full_available_size(), (num_pages - 6) * ps)
            self.assertEqual(sw.swa_available_size(), (num_pages - 2) * ps)

            # Freeing unmapped non-tail portion via free_swa is an early no-op for SWA pool.
            v_before = getattr(sw.full_to_swa_index_mapping, "_tpu_swa_map_version", 0)
            sw.free_swa(out[: 2 * ps])
            self.assertGreater(
                getattr(sw.full_to_swa_index_mapping, "_tpu_swa_map_version", 0), v_before
            )
            self.assertEqual(sw.swa_available_size(), (num_pages - 2) * ps)

            # With STRICT invariants enabled, free_full catches live SWA peers on CPU mapping.
            import sglang.srt.utils.invariants as inv_mod

            with (
                patch.object(
                    swa_mod, "resolve_level", return_value=InvariantCheckLevel.STRICT
                ),
                patch.object(
                    inv_mod, "resolve_level", return_value=InvariantCheckLevel.STRICT
                ),
                patch.object(torch, "_assert_async") as assert_mock,
            ):
                sw.free_full(out[-2 * ps :].clone())
                # out[-2*ps:] still has SWA peers mapped -> ok tensor is False!
                assert_mock.assert_called_once()
                ok_all_arg = assert_mock.call_args[0][0]
                self.assertFalse(bool(ok_all_arg))

            # Clean sequence with OFF invariants: free_swa then free_full restores full+SWA pools.
            sw2 = _make_swa()
            out2 = sw2.alloc_extend_swa_tail(
                pr, pr, sq, sq, ll, 6 * ps, 2 * ps, return_host=True
            )
            with patch.object(
                swa_mod, "resolve_level", return_value=InvariantCheckLevel.OFF
            ):
                sw2.free_swa(out2)
                sw2.free_full(out2)
            self.assertEqual(sw2.full_available_size(), num_pages * ps)
            self.assertEqual(sw2.swa_available_size(), num_pages * ps)
            self.assertTrue(torch.all(sw2.full_to_swa_index_mapping[out2.long()] == 0))

            # free_swa_segment + free_full_segment restore full+SWA pools cleanly.
            out3 = sw2.alloc_extend_swa_tail(
                pr, pr, sq, sq, ll, 6 * ps, 2 * ps, return_host=True
            )
            with patch.object(
                swa_mod, "resolve_level", return_value=InvariantCheckLevel.OFF
            ):
                sw2.free_swa_segment(out3[-2 * ps :], start_pos=0)
                sw2.free_full_segment(out3, start_pos=0)
            self.assertEqual(sw2.full_available_size(), num_pages * ps)
            self.assertEqual(sw2.swa_available_size(), num_pages * ps)


class TestTpu1P1DWave37ZmqPollerAndRadixMatchOpt(CustomTestCase):
    def test_radix_key_match_at_numpy_array_parity(self):
        from array import array
        from sglang.srt.mem_cache.radix_cache import RadixKey

        def _ref_match(k0: RadixKey, k1: RadixKey, offset: int, page_size: int) -> int:
            n = min(k0._raw_len(), k1._raw_len() - offset)
            m = 0
            while m < n and k0.token_ids[m] == k1.token_ids[offset + m]:
                m += 1
            if k0.is_bigram:
                m = max(0, min(m - 1, len(k0), len(k1) - offset))
            else:
                m = min(m, len(k0), len(k1) - offset)
            return (m // page_size) * page_size if page_size > 1 else m

        for tc in ("q", "i", "l"):
            a0 = array(tc, range(3000))
            for is_bigram in (False, True):
                for div_at in (0, 1, 63, 64, 1024, 2500, 3000):
                    a1 = array(tc, [999] * 17 + list(range(3000)))
                    if div_at < 3000:
                        a1[17 + div_at] = 1234567
                    k0 = RadixKey(a0, is_bigram=is_bigram, limit=2600)
                    k1 = RadixKey(a1, is_bigram=is_bigram, limit=2700)
                    for ps in (1, 16, 512):
                        self.assertEqual(
                            k0.match_at(k1, offset=17, page_size=ps),
                            _ref_match(k0, k1, offset=17, page_size=ps),
                        )

        empty0 = RadixKey(array("q"))
        empty1 = RadixKey(array("q", [1, 2, 3]))
        self.assertEqual(empty0.match_at(empty1, offset=0), 0)
        self.assertEqual(empty1.match_at(empty1, offset=3), 0)

        # Verify no dangling buffer lifetime after match_at (array mutation remains valid)
        # and full 262K RadixCache match/split/evict on array('q').
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixCache

        mut0 = array("q", range(512))
        mut1 = array("q", range(512))
        self.assertEqual(RadixKey(mut0).match_at(RadixKey(mut1), 0, page_size=512), 512)
        mut0[100] = -1  # Succeeds cleanly with zero exported BufferError.
        self.assertEqual(RadixKey(mut0).match_at(RadixKey(mut1), 0, page_size=512), 0)

        r2t = ReqToTokenPool(size=8, max_context_len=270336, device="cpu", enable_memory_saver=False)
        fa = TpuPagedTokenToKVPoolAllocator(
            size=600 * 512, page_size=512, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False
        )
        rc = RadixCache(CacheInitParams(disable=False, req_to_token_pool=r2t, token_to_kv_pool_allocator=fa, page_size=512))
        shared = array("q", range(262144))
        full_a = shared + array("q", range(262144, 263168))
        val = fa.alloc(len(full_a))
        rc.insert(InsertParams(RadixKey(full_a), val))
        q = shared + array("q", [9999999 + i for i in range(1024)])
        mr = rc.match_prefix(MatchPrefixParams(RadixKey(q)))
        self.assertEqual(mr.device_prefix_len, 262144)

    def test_request_receiver_multihost_2x2x2_collective_symmetry(self):
        import zmq
        import sglang.srt.managers.scheduler_components.request_receiver as rr_mod
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )

        ctx = zmq.Context()
        s_tok = ctx.socket(zmq.PULL)
        s_tok.bind("inproc://w37_2x2x2_tok")
        self.addCleanup(ctx.term)
        self.addCleanup(s_tok.close, 0)

        # Simulate Host 0 rank 0 (empty ZMQ via poller) vs Host 1 rank 8 (non-rank-0).
        for rank, sock in ((0, s_tok), (8, None)):
            broadcaster = MagicMock()
            broadcaster.broadcast.return_value = []
            exchange = MagicMock()
            exchange.allgather.return_value = [[0]] * 16
            mm_recv = MagicMock()
            rr = SchedulerRequestReceiver(
                recv_from_tokenizer=sock,
                recv_from_rpc=None,
                recv_skipper=None,
                input_blocker=None,
                mm_receiver=mm_recv,
                server_args=SimpleNamespace(enable_multimodal=False),
                model_config=SimpleNamespace(is_multimodal=False),
                max_recv_per_poll=-1,
                request_retirer=MagicMock(),
                get_last_batch=lambda: None,
                rust_server_mode=False,
            )
            par = SimpleNamespace(
                pp_rank=0,
                attn_tp_rank=rank,
                attn_cp_rank=0,
                attn_dp_enabled=False,
                tp_size=16,
                nnodes=2,
                tp_group=SimpleNamespace(
                    rank=rank, ranks=list(range(16)), cpu_group=object()
                ),
            )
            disagg = SimpleNamespace(language_only=False, encoder_transfer_backend=None)
            with (
                patch.object(rr_mod, "get_parallel", return_value=par),
                patch.object(rr_mod, "get_disagg", return_value=disagg),
                patch.object(rr_mod, "node_fanout_enabled", return_value=True),
                patch.object(rr_mod, "get_node_fanout", return_value=broadcaster),
                patch.object(rr_mod, "get_shm_exchange", return_value=exchange),
            ):
                self.assertEqual(rr._recv_requests(None), [])
                # Collective exchange runs identically on BOTH Host 0 rank 0 and Host 1 rank 8.
                exchange.allgather.assert_called_once_with([0])
                broadcaster.broadcast.assert_not_called()
                mm_recv.process_waiting_requests.assert_not_called()

    def test_request_receiver_zmq_poller_empty_and_burst_drain(self):
        import zmq
        import sglang.srt.managers.scheduler_components.request_receiver as rr_mod
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )

        ctx = zmq.Context()
        p_tok = ctx.socket(zmq.PUSH)
        p_tok.bind("inproc://w37_tok")
        s_tok = ctx.socket(zmq.PULL)
        s_tok.connect("inproc://w37_tok")
        p_rpc = ctx.socket(zmq.PUSH)
        p_rpc.bind("inproc://w37_rpc")
        s_rpc = ctx.socket(zmq.PULL)
        s_rpc.connect("inproc://w37_rpc")
        self.addCleanup(ctx.term)
        self.addCleanup(p_tok.close, 0)
        self.addCleanup(s_tok.close, 0)
        self.addCleanup(p_rpc.close, 0)
        self.addCleanup(s_rpc.close, 0)

        mm_recv = MagicMock()
        rr = SchedulerRequestReceiver(
            recv_from_tokenizer=s_tok,
            recv_from_rpc=s_rpc,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=mm_recv,
            server_args=SimpleNamespace(enable_multimodal=False),
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=1,
            request_retirer=MagicMock(),
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        par = SimpleNamespace(
            pp_rank=0,
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dp_enabled=False,
            tp_size=1,
        )
        disagg = SimpleNamespace(language_only=False, encoder_transfer_backend=None)
        with (
            patch.object(rr_mod, "get_parallel", return_value=par),
            patch.object(rr_mod, "get_disagg", return_value=disagg),
            patch.object(rr_mod, "node_fanout_enabled", return_value=False),
        ):
            # Empty poll skips sock_recv and _apply_mm_receiver completely.
            with patch.object(rr_mod, "sock_recv", wraps=rr_mod.sock_recv) as sr:
                self.assertEqual(rr._recv_requests(None), [])
                sr.assert_not_called()
            mm_recv.process_waiting_requests.assert_not_called()

            # Burst messages with max_recv_per_poll=1 drain cleanly across polls.
            p_tok.send_pyobj(SimpleNamespace(rid="t1"))
            p_tok.send_pyobj(SimpleNamespace(rid="t2"))
            p_rpc.send_pyobj(SimpleNamespace(rid="r1"))
            got = []
            for _ in range(4):
                got.extend(r.rid for r in rr._recv_requests(None))
            self.assertEqual(sorted(got), ["r1", "t1", "t2"])
            self.assertEqual(rr._recv_requests(None), [])


class TestTpu1P1DWave38HostInt32RadixAndWriteOpt(CustomTestCase):
    def test_write_req_to_token_table_fast_paths_and_decode_patch(self):
        from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        with patch.object(envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST, "get", return_value=True):
            r2t_pool = ReqToTokenPool(
                size=16, max_context_len=270336, device="tpu", enable_memory_saver=False
            )
            dec_pool = DecodeReqToTokenPool(
                size=16,
                max_context_len=4096,
                device="tpu",
                enable_memory_saver=False,
                pre_alloc_size=16,
            )

        self.assertEqual(r2t_pool.req_to_token.device.type, "cpu")
        self.assertEqual(dec_pool.req_to_token.device.type, "cpu")

        for n in (0, 1024, 65536, 262144):
            vals = torch.arange(10, 10 + n, dtype=torch.int32)
            v_before = r2t_pool.req_to_token._tpu_page_table_version
            r2t_pool.write((3, slice(0, n)), vals)
            self.assertEqual(r2t_pool.req_to_token._tpu_page_table_version, v_before + 1)
            self.assertIsNone(r2t_pool.req_to_token._tpu_last_decode_patch)
            if n > 0:
                self.assertTrue(torch.equal(r2t_pool.req_to_token[3, :n], vals))

        # Int64 fallback, stepped slice fallback, and decode scatter + patch capture.
        vals64 = torch.arange(100, 116, dtype=torch.int64)
        dec_pool.write((2, slice(0, 32, 2)), vals64)
        self.assertTrue(torch.equal(dec_pool.req_to_token[2, 0:32:2], vals64.to(torch.int32)))

        rows = torch.tensor([1, 4, 7], dtype=torch.int32)
        locs = torch.tensor([128, 256, 512], dtype=torch.int64)
        dvals = torch.tensor([901, 902, 903], dtype=torch.int32)
        dec_pool.write((rows, locs), dvals, is_decode_step=True)
        self.assertEqual(dec_pool.req_to_token[1, 128].item(), 901)
        self.assertEqual(dec_pool.req_to_token[4, 256].item(), 902)
        self.assertEqual(dec_pool.req_to_token[7, 512].item(), 903)
        patch_info = dec_pool.req_to_token._tpu_last_decode_patch
        self.assertIsNotNone(patch_info)
        self.assertEqual(patch_info[0], dec_pool.req_to_token._tpu_page_table_version)
        self.assertTrue(torch.equal(patch_info[3], dvals))

    def test_preferred_device_index_dtype_tpu_radix_and_unified_tree_core(self):
        from array import array
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import (
            RadixCache,
            RadixKey,
            preferred_device_index_dtype,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        cpu_pool = ReqToTokenPool(
            size=8, max_context_len=4096, device="cpu", enable_memory_saver=False
        )
        self.assertEqual(
            preferred_device_index_dtype(
                CacheInitParams(False, cpu_pool, None, 512)
            ),
            torch.int64,
        )

        with patch.object(envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST, "get", return_value=True):
            tpu_pool = ReqToTokenPool(
                size=8, max_context_len=270336, device="tpu", enable_memory_saver=False
            )
        fa = TpuPagedTokenToKVPoolAllocator(
            size=600 * 512,
            page_size=512,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=tpu_pool,
            token_to_kv_pool_allocator=fa,
            page_size=512,
        )
        self.assertEqual(preferred_device_index_dtype(params), torch.int32)

        rc = RadixCache(params)
        self.assertEqual(rc._empty_device_indices.dtype, torch.int32)
        tokens = array("q", range(262144))
        vals = fa.alloc(len(tokens))
        self.assertEqual(vals.dtype, torch.int32)
        rc.insert(InsertParams(RadixKey(tokens), vals))
        mr = rc.match_prefix(MatchPrefixParams(RadixKey(tokens)))
        self.assertEqual(mr.device_prefix_len, 262144)
        node_idx = rc.path_device_indices(mr.last_device_node)
        self.assertEqual(node_idx.dtype, torch.int32)
        self.assertTrue(torch.equal(node_idx, vals))
        tpu_pool.write((1, slice(0, 262144)), node_idx)
        self.assertTrue(torch.equal(tpu_pool.req_to_token[1, :262144], vals))

        # UnifiedRadixCache + UnifiedTreeCore preserve int32 index dtype for empty/insert/tail collection.
        u_params = CacheInitParams(
            disable=False,
            req_to_token_pool=tpu_pool,
            token_to_kv_pool_allocator=fa,
            page_size=512,
            tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
        )
        uc = UnifiedRadixCache(u_params)
        core = uc.tree_core
        self.assertEqual(core._device_index_dtype, torch.int32)
        self.assertEqual(core._empty_device_indices.dtype, torch.int32)
        sub_tokens = array("q", range(1024))
        res_empty = uc.match_prefix(MatchPrefixParams(RadixKey(sub_tokens)))
        self.assertEqual(res_empty.device_prefix_len, 0)
        vals2 = fa.alloc(len(sub_tokens))
        ins = uc.insert(InsertParams(RadixKey(sub_tokens), vals2))
        tail, total_len = core.collect_full_device_indices_tail(
            ins.last_device_node, core.root_node_handle(), 512
        )
        self.assertEqual(total_len, 1024)
        self.assertEqual(tail.dtype, torch.int32)
        self.assertTrue(torch.equal(tail, vals2[512:]))

    def test_shm_all_reduce_uint8_min_list_parity(self):
        import sglang.srt.disaggregation.utils as disagg_utils
        from sglang.srt.environ import envs

        # Single-chunk agreement and disagreement (incl. multi-chunk >320 elements).
        polls_small = [1, 3, 2, 1, 2, 3]
        exchange = MagicMock()
        exchange.width = 64

        w0 = (1 << 0) | (3 << 8) | (2 << 16) | (1 << 24) | (2 << 32)
        w1 = 3
        exchange.allgather.return_value = [[w0, w1], [w0, w1], [w0, w1]]
        out_agree = disagg_utils._shm_all_reduce_uint8_min_list(polls_small, exchange, 5.0)
        self.assertIs(out_agree, polls_small)

        # Rank 1 downgrades index 1 (3 -> 0 Failed) and index 5 (3 -> 1)
        w0_r1 = (1 << 0) | (0 << 8) | (2 << 16) | (1 << 24) | (2 << 32)
        w1_r1 = 1
        exchange.allgather.return_value = [[w0, w1], [w0_r1, w1_r1]]
        out_min = disagg_utils._shm_all_reduce_uint8_min_list(polls_small, exchange, 0.0)
        self.assertEqual(out_min, [1, 0, 2, 1, 2, 1])

        # Verify _reduce_status_and_gate_group_failure uses zero-tensor list path when CHECK_COUNT=0.
        group = MagicMock()
        polls_large = [2] * 325
        exchange_large = MagicMock()
        exchange_large.width = 64
        exchange_large.allgather.side_effect = lambda words, timeout_s=None: [words, words]
        with (
            patch.object(disagg_utils.dist, "get_world_size", return_value=8),
            patch.object(
                disagg_utils,
                "_get_disagg_poll_shm_exchange",
                return_value=exchange_large,
            ),
            patch.object(envs.SGLANG_DISAGGREGATION_POLL_CHECK_COUNT, "get", return_value=0),
            patch.object(disagg_utils.torch, "tensor", side_effect=AssertionError("no tensor alloc")),
        ):
            res = disagg_utils._reduce_status_and_gate_group_failure(
                polls_large, [MagicMock() for _ in polls_large], [group]
            )
            self.assertEqual(res, polls_large)
            self.assertEqual(exchange_large.allgather.call_count, 2)


class TestTpu1P1DWave39HostOverlapOpt(CustomTestCase):
    def test_can_preallocate_unheld_with_decode_radix_cache(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        waiting_req = SimpleNamespace(
            req=SimpleNamespace(
                finished_reason=None,
                origin_input_ids=[1] * 400,
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=16),
            ),
            waiting_for_input=True,
        )
        pq.queue = SimpleNamespace(items=lambda: [waiting_req], __bool__=lambda self: True)
        pq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(available_size=lambda: 8)
        pq.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=256,
            pools_share_memory=False,
        )
        pq._uses_swa_tail_prealloc = lambda: True
        pq._window_tails = lambda fill_len: {"window_2047": min(fill_len, 2048)}
        pq.scheduler = SimpleNamespace(enable_priority_scheduling=False, enable_hisparse=False)

        with patch.object(
            decode_mod,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_host_receive_threshold=1.0,
                disaggregation_decode_enable_radix_cache=True,
            ),
        ):
            # Unheld pages (512 full, 512 swa) cover ceil_align(400, 256) == 512 cleanly.
            self.assertTrue(pq.can_preallocate_unheld(1, (512, 1024), (512, 256)))

            # Even with held=0, if unheld < need (256 < 512), refuse retry under
            # radix cache so eviction cannot populate held_pages and force a sync.
            self.assertFalse(pq.can_preallocate_unheld(1, (256, 0), (512, 0)))

            # Second waiting request exceeding remaining unheld also refuses retry.
            waiting_req2 = SimpleNamespace(
                req=SimpleNamespace(
                    finished_reason=None,
                    origin_input_ids=[1] * 400,
                    output_ids=[],
                    sampling_params=SimpleNamespace(max_new_tokens=16),
                ),
                waiting_for_input=True,
            )
            pq.queue = SimpleNamespace(
                items=lambda: [waiting_req, waiting_req2], __bool__=lambda self: True
            )
            self.assertFalse(pq.can_preallocate_unheld(2, (512, 0), (512, 0)))
            self.assertTrue(pq.can_preallocate_unheld(2, (1024, 512), (1024, 256)))

            # Shared-memory allocators count from zero and are excluded.
            pq.token_to_kv_pool_allocator.pools_share_memory = True
            self.assertFalse(pq.can_preallocate_unheld(1, (1024, 0), (1024, 0)))

    def test_prefill_tpu_async_result_polling_defaults_and_shm_ready(self):
        from unittest.mock import MagicMock, patch
        import sglang.srt.disaggregation.prefill as prefill_mod
        from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
        from sglang.srt.environ import envs

        TPUAsyncCopyWorker = type("TPUAsyncCopyWorker", (), {})
        sched = SimpleNamespace(
            tpu_async_copy_worker=TPUAsyncCopyWorker(),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            is_generation=True,
            dllm_config=None,
            dp_tp_group=SimpleNamespace(world_size=8),
            dp_tp_cpu_group=object(),
        )
        sched._supports_result_wait_polling = (
            SchedulerDisaggregationPrefillMixin._supports_result_wait_polling.__get__(
                sched
            )
        )
        sched._supports_tpu_async_result_polling = (
            SchedulerDisaggregationPrefillMixin._supports_tpu_async_result_polling.__get__(
                sched
            )
        )
        sched._is_continuous_input_polling_enabled = (
            SchedulerDisaggregationPrefillMixin._is_continuous_input_polling_enabled.__get__(
                sched
            )
        )
        sched._is_transfer_wait_polling_enabled = (
            SchedulerDisaggregationPrefillMixin._is_transfer_wait_polling_enabled.__get__(
                sched
            )
        )

        parallel = SimpleNamespace(attn_cp_size=1, attn_dp_size=1)
        with (
            patch.object(prefill_mod, "_is_tpu", True),
            patch.object(prefill_mod, "get_parallel", return_value=parallel),
        ):
            # When unset, real TPUAsyncCopyWorker enables both polling loops.
            self.assertTrue(sched._is_continuous_input_polling_enabled())
            self.assertTrue(sched._is_transfer_wait_polling_enabled())

            # Explicit False overrides are strictly respected.
            with envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(
                False
            ):
                self.assertFalse(sched._is_continuous_input_polling_enabled())
            with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                False
            ):
                self.assertFalse(sched._is_transfer_wait_polling_enabled())

            # Mock workers must not auto-enable.
            mock_sched = SimpleNamespace(
                **{**sched.__dict__, "tpu_async_copy_worker": MagicMock()}
            )
            mock_sched._supports_tpu_async_result_polling = (
                SchedulerDisaggregationPrefillMixin._supports_tpu_async_result_polling.__get__(
                    mock_sched
                )
            )
            self.assertFalse(mock_sched._supports_tpu_async_result_polling())

            # SHM collective path on is_disagg_prefill_batch_result_ready.
            exchange = MagicMock()
            exchange.width = 64
            status_tensor = torch.empty(1, dtype=torch.int32)
            with (
                patch.object(
                    prefill_mod, "_get_disagg_poll_shm_exchange", return_value=exchange
                ),
                patch.object(
                    prefill_mod.torch.distributed,
                    "all_reduce",
                    side_effect=AssertionError("unexpected Gloo all_reduce"),
                ),
            ):
                # Local copy done (2), peer pending (1) -> min=1 -> False.
                exchange.allgather.return_value = [[2], [1]]
                res_ready = SchedulerDisaggregationPrefillMixin.is_disagg_prefill_batch_result_ready(
                    sched,
                    SimpleNamespace(
                        copy_done=SimpleNamespace(query=lambda: True),
                        delay_sample_func=None,
                    ),
                    status_tensor,
                )
                self.assertFalse(res_ready)

                # All ranks ready -> min=2 -> True.
                exchange.allgather.return_value = [[2], [2]]
                res_ready = SchedulerDisaggregationPrefillMixin.is_disagg_prefill_batch_result_ready(
                    sched,
                    SimpleNamespace(
                        copy_done=SimpleNamespace(query=lambda: True),
                        delay_sample_func=None,
                    ),
                    status_tensor,
                )
                self.assertTrue(res_ready)

                # Any rank unsubmitted (0) raises RuntimeError.
                exchange.allgather.return_value = [[2], [0]]
                with self.assertRaises(RuntimeError):
                    SchedulerDisaggregationPrefillMixin.is_disagg_prefill_batch_result_ready(
                        sched,
                        SimpleNamespace(
                            copy_done=SimpleNamespace(query=lambda: True),
                            delay_sample_func=None,
                        ),
                        status_tensor,
                    )


class TestTpu1P1DWave40DecodeReserveAndRaidenSweep(CustomTestCase):
    def test_active_reserved_tokens_page_aligned_eliminates_phantom_tail_stall(self):
        from sglang.srt.disaggregation.decode import _HostStagedAdmissionStats

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.num_reserved_decode_tokens = 512
        pq.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=512, window_pool_names=lambda: ("window_2047",)
        )
        # Reproduce 1k_c256 tail: 254 reqs at cur_len in [513..1024] with max_new_tokens <= 1022
        # (already holding all 1024 slots they will ever allocate) + 1 req with max_new_tokens=1024.
        reqs = [
            SimpleNamespace(
                origin_input_ids=[1],
                output_ids=[2] * 700,
                sampling_params=SimpleNamespace(max_new_tokens=950),
            )
            for _ in range(254)
        ] + [
            SimpleNamespace(
                origin_input_ids=[1],
                output_ids=[2] * 700,
                sampling_params=SimpleNamespace(max_new_tokens=1024),
            )
        ]
        pq.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=reqs),
            waiting_queue=[],
        )
        pq.transfer_queue = SimpleNamespace(queue=SimpleNamespace(items=lambda: ()))
        pq._host_staged_admission_stats = _HostStagedAdmissionStats()

        # 254 capped reqs need 0 more pages; 1 boundary req needs 1 page (512).
        reserved = pq._active_reserved_tokens(n_active=255)
        self.assertEqual(reserved, 512)
        # Reuses cached running_reserved_tokens for extra pending preallocs (O(1) per req).
        self.assertEqual(pq._host_staged_admission_stats.running_reserved_tokens, 512)
        self.assertEqual(pq._active_reserved_tokens(n_active=256), 1024)

        # Unbounded / long-horizon reqs on exact page boundary still reserve 1 page.
        req_boundary = SimpleNamespace(
            origin_input_ids=[1] * 512,
            output_ids=[],
            sampling_params=SimpleNamespace(max_new_tokens=None),
        )
        self.assertEqual(
            pq._remaining_decode_page_tokens(req_boundary, reserve=512, page_size=512),
            512,
        )

    def test_raiden_listener_kick_drains_settled_chunk_before_pull(self):
        import queue as py_queue
        import threading
        import time
        from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager
        from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
        from sglang_tpu.disaggregation.raiden.serde import Blocks, Chunk
        from sglang_tpu.disaggregation.raiden.state import DecodeState

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        mgr._prefill = None
        mgr._decode = DecodeState()
        mgr.attn_tp_rank = 0
        mgr.chunked_transfer = True
        mgr._listener_start_read = True
        mgr._listener_sweep_interval_s = 1.0
        mgr._last_scheduler_drain = float("-inf")
        mgr._state_lock = threading.Lock()
        mgr._drain_lock = threading.Lock()
        mgr._status_lock = threading.Lock()
        mgr._stop_listener = threading.Event()
        mgr.kv_layout = "per-layer"
        mgr._swa_engine = None
        mgr._state_engine = None
        mgr._draft_engine = None
        mgr._unified_swa_pool = None
        mgr._pipeline = None
        mgr._full_engine_max_blocks = 16
        mgr._dynamic_host_staging = True
        mgr._timeout_s = 30.0
        mgr.dram_offload_channel = None
        mgr.request_status = {61: KVPoll.WaitingForInput}
        mgr._aborted = {}
        mgr._failed = set()
        mgr._native_failed = set()
        mgr._superseded_sender_reads = set()
        mgr._completed_send = set()
        mgr._completed_recv = set()
        mgr._send_done_at = {}
        mgr._send_reads = {}
        mgr._pulling_cleared = set()
        mgr._cleared_plans = {}
        mgr._stale_plans = []
        mgr._engine_poll_failing_since = {}
        mgr._pulling = StagingAdmission(16, 0, 0, 0)
        mgr._engine = MagicMock()
        mgr._ensure_engine = lambda: mgr._engine
        mgr._decode.local_blocks[61] = [10, 11, 12]

        # Chunk 0 starts without calling _try_drain_engine (no active read yet).
        mgr._engine.poll_stats_with_details.return_value = SimpleNamespace(
            sent=[], received=[], failed=[]
        )
        mgr._on_chunk(
            Chunk(
                room=61,
                req_id="61#0",
                uuid=100,
                start=0,
                total_pages=3,
                blocks=[20],
                endpoint="tcp://127.0.0.1:9001",
            ).to_frames()
        )
        self.assertEqual(mgr._engine.poll_stats_with_details.call_count, 0)
        self.assertEqual(mgr._engine.start_read.call_args_list[-1].args[0], "61#0")

        # When 61#0 has already finished on engine, arriving 61#1 drains and starts immediately.
        mgr._engine.poll_stats_with_details.return_value = SimpleNamespace(
            sent=[],
            received=[SimpleNamespace(req_id="61#0", completed_ns=None)],
            failed=[],
        )
        mgr._on_chunk(
            Chunk(
                room=61,
                req_id="61#1",
                uuid=101,
                start=1,
                total_pages=3,
                blocks=[21],
                endpoint="tcp://127.0.0.1:9001",
            ).to_frames()
        )
        self.assertEqual(mgr._engine.poll_stats_with_details.call_count, 1)
        self.assertEqual(
            [c.args[0] for c in mgr._engine.start_read.call_args_list],
            ["61#0", "61#1"],
        )

        # Arriving BLOCKS drains settled 61#1 and launches closing read "61".
        mgr._engine.poll_stats_with_details.return_value = SimpleNamespace(
            sent=[],
            received=[SimpleNamespace(req_id="61#1", completed_ns=None)],
            failed=[],
        )
        mgr._on_blocks(
            Blocks(
                room=61,
                blocks=[20, 21, 22],
                endpoint="tcp://127.0.0.1:9001",
                swa_blocks=[],
                swa_endpoint="",
                aux_blob=b"",
            ).to_frames()
        )
        self.assertEqual(
            [c.args[0] for c in mgr._engine.start_read.call_args_list],
            ["61#0", "61#1", "61"],
        )

        # Active waiting chunk sweeps quickly (<20ms) even when _last_scheduler_drain is fresh.
        class _IdleSock:
            def __init__(self):
                self._q = py_queue.Queue()

            def poll(self, timeout_ms):
                try:
                    self._pending = self._q.get(timeout=max(timeout_ms, 0) / 1000.0)
                    return 1
                except py_queue.Empty:
                    return 0

            def recv_multipart(self):
                return self._pending

        mgr.server_socket = _IdleSock()
        swept = threading.Event()
        mgr._last_scheduler_drain = time.monotonic() + 10.0  # simulate scheduler just drained
        mgr._decode.chunk_queue[62] = [("62#0", 200, [0], [30], "tcp://127.0.0.1:9001")]

        def _on_poll():
            swept.set()
            return SimpleNamespace(sent=[], received=[], failed=[])

        mgr._engine.poll_stats_with_details.side_effect = _on_poll
        t = threading.Thread(target=mgr._listen, daemon=True)
        t.start()
        try:
            self.assertTrue(swept.wait(timeout=0.1))
        finally:
            mgr._stop_listener.set()
            t.join(timeout=1.0)
            self.assertFalse(t.is_alive())


def _w41_shm_broadcast_worker(rank: int, init_file: str, payloads: list) -> None:
    from array import array
    from unittest.mock import patch
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler_components import shm_tag_exchange
    from sglang.srt.managers.scheduler_components.request_receiver import (
        _broadcast_via_exchange,
    )

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    group = torch.distributed.group.WORLD
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            patch.object(
                shm_tag_exchange,
                "get_device",
                return_value=SimpleNamespace(sleep_on_idle=False),
            ),
        ):
            exchange = shm_tag_exchange.get_shm_exchange(group, "w41bcast")
        assert getattr(exchange, "supports_payload_shm", False)
        tp_group = SimpleNamespace(rank=rank, ranks=[0, 1], cpu_group=group)
        try:
            for item in payloads:
                got = _broadcast_via_exchange(
                    item if rank == 0 else None,
                    exchange=exchange,
                    tp_group=tp_group,
                )
                if item == []:
                    assert got == [], (rank, got)
                else:
                    assert len(got) == len(item), (rank, len(got), len(item))
                    assert list(got[0]["ids"]) == list(item[0]["ids"])
        finally:
            exchange.close()
    finally:
        torch.distributed.destroy_process_group()


def _w41_hier_broadcast_worker(rank: int, init_file: str, payloads: list) -> None:
    from unittest.mock import patch
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler_components import shm_tag_exchange
    from sglang.srt.managers.scheduler_components.request_receiver import (
        _broadcast_via_exchange,
    )

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
    )
    group = torch.distributed.group.WORLD
    fake_host = "hostA" if rank < 2 else "hostB"
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.override(True),
            patch("socket.gethostname", return_value=fake_host),
            patch.object(
                shm_tag_exchange,
                "get_device",
                return_value=SimpleNamespace(sleep_on_idle=False),
            ),
            patch.object(
                shm_tag_exchange,
                "in_the_same_node_as",
                create=True,
                side_effect=lambda *a, **k: [True, True, False, False],
            ),
        ):
            ex = shm_tag_exchange.HierTagExchange(group, "w41h")
        assert getattr(ex, "supports_hier_payload_shm", False)
        tp_group = SimpleNamespace(rank=rank, ranks=[0, 1, 2, 3], cpu_group=group)
        try:
            for item in payloads:
                got = _broadcast_via_exchange(
                    item if rank == 0 else None,
                    exchange=ex,
                    tp_group=tp_group,
                )
                if item == []:
                    assert got == [], (rank, got)
                else:
                    assert len(got) == len(item)
                    assert list(got[0]["ids"]) == list(item[0]["ids"])
        finally:
            if getattr(ex, "link", None) is not None:
                ex.link.sock.close()
            ex.local.close()
            ex.full.close()
    finally:
        torch.distributed.destroy_process_group()


class TestTpu1P1DWave41HostOpt(unittest.TestCase):
    def test_shm_broadcast_double_buffered_and_gloo_fallback(self):
        import ctypes
        import tempfile
        from array import array
        from sglang.srt.managers.scheduler_components import shm_tag_exchange
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            ShmTagExchange,
        )

        large_arr = array("q", range(4096))
        payloads = [
            [],
            [{"rid": "r1", "ids": large_arr}],
            [],
            [{"rid": "r2", "ids": array("q", range(100, 2148))}],
        ]
        with tempfile.TemporaryDirectory() as d:
            init_file = f"{d}/gloo_init"
            torch.multiprocessing.spawn(
                _w41_shm_broadcast_worker,
                args=(init_file, payloads),
                nprocs=2,
                join=True,
            )
            init_file_h = f"{d}/hier_init"
            torch.multiprocessing.spawn(
                _w41_hier_broadcast_worker,
                args=(init_file_h, payloads),
                nprocs=4,
                join=True,
            )

        ex = ShmTagExchange.__new__(ShmTagExchange)
        ex.width = 2
        ex.rows = 1
        ex.world = 1
        ex.rank = 0
        ex.seq = 0
        ex.timeout_s = 1.0
        ex.table = (ctypes.c_int64 * 4)()
        self.assertEqual(ex.allgather_leader_value(42), 42)

        # Verify mocked/Gloo path when _PAYLOAD_SHM_MAX_SIZE forces Gloo fallback.
        from sglang.srt.managers.scheduler_components import (
            request_receiver as rr_mod,
        )

        captured = {}
        ex_gloo = ShmTagExchange.__new__(ShmTagExchange)
        ex_gloo.supports_payload_shm = True
        ex_gloo._payload_disabled = False
        ex_gloo._payload_mv = None
        ex_gloo.seq = 0
        ex_gloo.allgather_leader_value = lambda val: (captured.setdefault("hdr", val) or val)
        tp_group = SimpleNamespace(rank=0, ranks=[0, 1], cpu_group=object())
        with (
            patch.object(rr_mod, "_PAYLOAD_SHM_MAX_SIZE", 4),
            patch("torch.distributed.broadcast") as bcast_mock,
        ):
            got = rr_mod._broadcast_via_exchange(
                [{"rid": "big", "x": 123}], exchange=ex_gloo, tp_group=tp_group
            )
        self.assertEqual(got, [{"rid": "big", "x": 123}])
        self.assertEqual(bcast_mock.call_count, 1)
        self.assertEqual(captured["hdr"] & shm_tag_exchange._PAYLOAD_SHM_FLAG, 0)

    def test_move_preallocated_skips_match_when_swa_blocked_and_skips_redundant_refresh(self):
        from sglang.srt.disaggregation.decode import DecodeRequest
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
            move,
        )

        pq, req_pool, alloc, storage = self._build_swa_tail_queue(
            full_tokens=16, swa_tokens=8, num_reserved=4
        )
        pq._update_handshake_waiters = lambda *a, **kw: None
        pq._storage = lambda: storage
        pq.transfer_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        )
        # Occupy SWA capacity so candidate cannot fit even with max prefix hit.
        occupied_swa = alloc.swa_attn_allocator.alloc(8)
        req = SimpleNamespace(
            rid="blocked_swa",
            origin_input_ids=list(range(12)),
            output_ids=[],
            sampling_params=SimpleNamespace(max_new_tokens=4),
            kv=SimpleNamespace(
                req_pool_idx=None,
                cache_protected_len=0,
                eviction_ranges=None,
                protect_prefix=lambda _n: None,
            ),
            lock=None,
            linker_offload_skip_prefix_len=0,
            is_retracted=False,
            is_rebootstrap=False,
            finished_reason=None,
            lora_id=None,
            priority=0,
            owner_list=None,
        )
        dummy_recv = SimpleNamespace(
            init=lambda *a, **k: None,
            poll=lambda: decode_mod.KVPoll.WaitingForInput,
            prefill_info=None,
            supports_host_destination=False,
        )
        dreq = DecodeRequest(req=req, kv_receiver=dummy_recv, is_rebootstrap=False)
        dreq.waiting_for_input = True
        dreq.awaiting_prefill_dp_rank = False
        move([dreq], pq.queue)

        match_calls = 0

        def _fail_if_matched(_req):
            nonlocal match_calls
            match_calls += 1
            raise AssertionError("_match_prefix_and_lock must not run when SWA cannot fit")

        pq._match_prefix_and_lock = _fail_if_matched
        with (
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    disaggregation_decode_enable_radix_cache=True,
                    disaggregation_decode_enable_offload_kvcache=False,
                ),
            ),
            patch.object(
                decode_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
        ):
            admitted, failed = pq.move_preallocated(
                IndexedReqList(ListKind.WAITING, req_of=lambda x: x.req)
            )
        self.assertEqual(admitted, [])
        self.assertEqual(failed, [])
        self.assertEqual(match_calls, 0)

        # Part 2: when already-locked shared prefix hits (evictable counts unchanged),
        # _move_preallocated_inner must skip the post-match redundant budget refresh.
        alloc.swa_attn_allocator.free(occupied_swa)
        from sglang.srt.disaggregation.decode import DecodePrefixMatch

        pq._match_prefix_and_lock = lambda r: DecodePrefixMatch(
            prefix_indices=torch.zeros(4, dtype=torch.int32),
            l2_host_hit_length=0,
            l3_storage_hit_length=0,
            last_device_node=None,
        )
        pq._pre_alloc = lambda r, *a, **kw: torch.arange(4, 12, dtype=torch.int32)
        pq._publish_destination = lambda **kw: None
        dst2 = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        with (
            patch.object(
                pq,
                "_allocatable_token_budgets",
                wraps=pq._allocatable_token_budgets,
            ) as spy_full_budget,
            patch.object(
                pq,
                "_window_allocatable_token_budgets",
                wraps=pq._window_allocatable_token_budgets,
            ) as spy_win_budget,
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1,
                    disaggregation_decode_enable_radix_cache=True,
                    disaggregation_decode_enable_offload_kvcache=False,
                ),
            ),
            patch.object(
                decode_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
        ):
            admitted2, failed2 = pq.move_preallocated(dst2)
        self.assertEqual(len(admitted2), 1)
        self.assertEqual(len(failed2), 0)
        self.assertEqual(spy_full_budget.call_count, 1)
        self.assertEqual(spy_win_budget.call_count, 1)

    def _build_swa_tail_queue(self, *, full_tokens: int, swa_tokens: int, num_reserved: int):
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=4))
        req_pool = ReqToTokenPool(
            size=8, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        kv_pool = SWAKVPool(
            size=full_tokens,
            size_swa=swa_tokens,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=1,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
        )
        alloc = SWATokenToKVPoolAllocator(
            size=full_tokens,
            size_swa=swa_tokens,
            page_size=4,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        storage = kv_storage_of(req_pool, alloc)
        storage.bind_window_retention(3, None)

        class _TreeCache:
            supports_swa = lambda self: True
            supports_mamba = lambda self: False
            full_evictable_size = lambda self: 0
            window_evictable_size = lambda self, _n: 0
            lock = lambda self, _node: None
            unlock = lambda self, _lock: None
            release_swa = lambda self, _lock: None
            evict = lambda self, params: EvictParams
            evict_for_alloc = lambda self, _d: SimpleNamespace(num_tokens_evicted=0)

        tree_cache = _TreeCache()
        scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            last_batch=None,
            enable_hisparse=False,
            enable_lora=False,
            enable_priority_scheduling=False,
            enable_decode_hicache=False,
            enable_overlap=False,
            sliding_window_size=3,
            tp_worker=SimpleNamespace(is_hybrid_swa=True),
            output_streamer=SimpleNamespace(stream_output=lambda *a, **k: None),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            request_retirer=SimpleNamespace(
                release=lambda *a, **k: None, retire_unadmitted=lambda *a, **k: None
            ),
        )
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq._uses_swa_reservation = lambda: True
        pq._uses_swa_tail_prealloc = lambda: True
        pq._hicache_pending_restore_tokens = lambda: 0
        pq.queue = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda x: x.req)
        pq.retracted_queue = []
        pq.held_rebootstrap_reqs = []
        pq._pending_publish = []
        pq._prefill_dp_rank_queries = {}
        pq._ensure_last_attempt_time = {}
        pq._ensure_retry_count = {}
        pq._host_staged_admission_stats = None
        pq._defer_publish = False
        pq.pp_size = 1
        pq.gloo_group = None
        pq.tp_rank = 0
        pq.enable_staging = False
        pq.draft_kv_ring = None
        pq.req_to_token_pool = req_pool
        pq.token_to_kv_pool_allocator = alloc
        pq.tree_cache = tree_cache
        pq.scheduler = scheduler
        pq.transfer_queue = SimpleNamespace(queue=[])
        pq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(available_size=lambda: 8)
        pq.num_reserved_decode_tokens = num_reserved
        pq.note_destinations_queued = lambda _n: None
        return pq, req_pool, alloc, storage


class TestTpu1P1DWave42HostOpt(unittest.TestCase):
    def test_update_handshake_waiters_throttles_small_queues(self):
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.pp_size = 1
        q.gloo_group = object()
        q.tp_rank = 0
        q.scheduler = SimpleNamespace(
            metrics_reporter=SimpleNamespace(enable_metrics=False)
        )

        polled_rids = []

        class _FakeRecv:
            def __init__(self, rid, status):
                self.rid = rid
                self.status = status

            def poll(self):
                polled_rids.append(self.rid)
                return self.status

        items = [
            SimpleNamespace(
                req=SimpleNamespace(
                    rid=f"r{i}",
                    time_stats=SimpleNamespace(set_bootstrap_done_time=lambda: None),
                ),
                kv_receiver=_FakeRecv(
                    f"r{i}",
                    KVPoll.Bootstrapping if i == 3 else KVPoll.WaitingForInput,
                ),
                waiting_for_input=(i < 3),
            )
            for i in range(4)
        ]
        q.queue = SimpleNamespace(items=lambda: items)

        with patch.object(
            decode_mod,
            "poll_and_all_reduce",
            side_effect=lambda recvs, *a, **kw: [int(r.poll()) for r in recvs],
        ) as mock_reduce:
            # Step 1 (len <= 16): only the not-yet-ready item r3 is polled.
            q._update_handshake_waiters()
            self.assertEqual(polled_rids, ["r3"])
            self.assertEqual(mock_reduce.call_count, 1)
            polled_rids.clear()

            # Once all items are waiting_for_input, steps 2..15 skip collectives.
            items[3].kv_receiver.status = KVPoll.WaitingForInput
            items[3].waiting_for_input = True
            for _ in range(14):
                q._update_handshake_waiters()
            self.assertEqual(mock_reduce.call_count, 1)
            self.assertEqual(polled_rids, [])

            # Step 16: periodic peer-failure sweep polls all 4 items.
            q._update_handshake_waiters()
            self.assertEqual(mock_reduce.call_count, 2)
            self.assertEqual(polled_rids, ["r0", "r1", "r2", "r3"])

    def test_request_receiver_wait_for_progress_yields_only_in_tpu_disagg(self):
        import sglang.srt.managers.scheduler_components.request_receiver as rr_mod

        with patch.object(rr_mod.time, "sleep") as mock_sleep:
            object.__new__(rr_mod.SchedulerRequestReceiver).wait_for_progress()
            mock_sleep.assert_not_called()

        rr = object.__new__(rr_mod.SchedulerRequestReceiver)
        object.__setattr__(rr, "server_args", SimpleNamespace(device="tpu"))
        with (
            patch.object(
                rr_mod,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="prefill"),
            ),
            patch.object(rr_mod.time, "sleep") as mock_sleep,
        ):
            rr.wait_for_progress()
            mock_sleep.assert_called_once_with(0.0002)

        with (
            patch.object(
                rr_mod,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch.object(rr_mod.time, "sleep") as mock_sleep,
        ):
            rr.wait_for_progress()
            mock_sleep.assert_not_called()

        object.__setattr__(rr, "server_args", SimpleNamespace(device="cpu"))
        with (
            patch.object(
                rr_mod,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="decode"),
            ),
            patch.object(rr_mod.time, "sleep") as mock_sleep,
        ):
            rr.wait_for_progress()
            mock_sleep.assert_not_called()

    def test_prefill_overlap_wait_loop_strides_tpu_polls(self):
        from types import MethodType
        import sglang.srt.disaggregation.prefill as prefill_mod

        Mixin = prefill_mod.SchedulerDisaggregationPrefillMixin
        sched = SimpleNamespace(
            gracefully_exit=False,
            dp_tp_group=SimpleNamespace(world_size=8),
            enable_hierarchical_cache=False,
            enable_hicache_storage=False,
            enable_staging=False,
            kv_free_fence=None,
            running_batch=None,
            last_batch=None,
            chunked_req=None,
            waiting_queue=[],
            pause_state=SimpleNamespace(paused=False, may_launch=lambda: True),
            dp_attn_adapter=SimpleNamespace(shutdown_vote_pending=lambda: False),
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda b, **kw: b
            ),
            disagg_prefill_transfer_queue=[object()],
            invariant_checker=SimpleNamespace(run=lambda *a, **kw: None),
            tree_cache=None,
        )

        class _FakeBatch:
            def copy(self):
                return self

        batch = _FakeBatch()
        batch_result = SimpleNamespace(
            copy_done=SimpleNamespace(query=lambda: False, synchronize=lambda: None),
            delay_sample_func=None,
        )

        # Wait 17 iterations before ready=True, then run_batch returns None & exit.
        ready_seq = [False] * 17 + [True]
        sched.is_disagg_prefill_batch_result_ready = MagicMock(side_effect=ready_seq)

        def _process_batch_result(b, r):
            sched.gracefully_exit = True

        sched.process_batch_result = _process_batch_result
        sched.increment_scheduler_iterations = MagicMock()
        sched._is_continuous_input_polling_enabled = lambda: True
        sched._is_transfer_wait_polling_enabled = lambda: True
        sched._is_hicache_wait_polling_enabled = lambda: False
        sched._war_barrier_is_coarse = lambda: False
        sched._apply_war_barrier = MagicMock()
        sched.launch_batch_sample_if_needed = MagicMock()
        sched.on_idle = MagicMock()

        ingest_returns = []

        def _ingest(stop_at_pause=False):
            return ingest_returns.pop(0) if ingest_returns else False

        sched.ingest_requests = MagicMock(side_effect=_ingest)
        sched.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=MagicMock(return_value=[])
        )
        # 1st outer pass launches batch; 2nd pass runs batch=None -> sets last_batch=batch
        # wait loop enters on 2nd pass ONLY if last_batch was already set!
        # So launch batch0 on pass 1, then batch1 (Wait: keep len(result_queue)=1 by
        # launching batch0, retiring nothing because last_batch=None, then on pass 2
        # returning batch=None so last_batch=batch0 enters the wait loop!).
        sched.get_next_disagg_prefill_batch_to_run = MagicMock(
            side_effect=[
                SimpleNamespace(running_batch=None, batch_to_run=batch),
                SimpleNamespace(running_batch=None, batch_to_run=None),
            ]
        )
        sched.run_batch = MagicMock(return_value=batch_result)
        sched.process_disagg_prefill_transfer_queue = MagicMock()
        sched._yield_gil_if_needed = MethodType(Mixin._yield_gil_if_needed, sched)
        sched.event_loop_overlap_disagg_prefill = MethodType(
            Mixin.event_loop_overlap_disagg_prefill, sched
        )

        with (
            patch.object(prefill_mod, "_is_tpu", True),
            patch.object(
                prefill_mod, "tpu_update_inflight_kv_write_pages", MagicMock()
            ),
            patch.object(prefill_mod.time, "sleep") as mock_sleep,
        ):
            sched.event_loop_overlap_disagg_prefill()

        # Pass 1 + Pass 2 (not waiting): 2 calls. During 17 wait iters (wait_poll_iter=0..16,
        # top-of-loop wait_poll_iter=1..17):
        # Phase 1 (<8): (iter & 3) == 1 -> iter 1, 5; Phase 2 (>=8): (iter & 7) == 1 -> iter 9, 17.
        self.assertEqual(sched.ingest_requests.call_count, 2 + 4)
        # Phase 1 (<8): (iter & 7) == 1 -> iter 1; Phase 2 (>=8): (iter & 15) == 1 -> iter 17.
        self.assertEqual(
            sched.disagg_prefill_bootstrap_queue.move_bootstrapped.call_count, 2 + 2
        )
        # Outer post-forward runs on pass 1 + pass 2 completion = 2;
        # during 17 wait iters (wait_poll_iter=0..16): iter 0 is skipped (already
        # polled at end of previous pass), and iter 16 ((16 & 15) == 0) polls once.
        self.assertEqual(sched.process_disagg_prefill_transfer_queue.call_count, 2 + 1)
        self.assertEqual(mock_sleep.call_count, 17)
        sleep_args = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertEqual(sleep_args[:8], [prefill_mod.PREFILL_TPU_WAIT_POLL_FAST_S] * 8)
        self.assertEqual(sleep_args[8:], [prefill_mod.PREFILL_TPU_WAIT_POLL_LONG_S] * 9)

    def test_checkpoint_into_tree_skips_prompt_key_on_multi_component_cache(self):
        import sglang.srt.mem_cache.unified_radix_cache as urc_mod
        from sglang.srt.mem_cache.unified_radix_cache import (
            BASE_COMPONENT_TYPE,
            UnifiedRadixCache,
        )

        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.enable_session_radix_cache = False
        cache.linker = None
        cache.tree_core = SimpleNamespace(
            is_eagle=False, enable_hicache=False, page_size=4
        )
        cache.supports_mamba = lambda: False

        cleaned = []
        comp0 = SimpleNamespace(
            component_type=BASE_COMPONENT_TYPE,
            prepare_for_caching_req=lambda *a, **kw: None,
            floor_cache_len=lambda x: x,
            cleanup_after_caching_req=lambda *a, **kw: cleaned.append(0),
        )
        comp1 = SimpleNamespace(
            component_type=object(),
            prepare_for_caching_req=lambda *a, **kw: None,
            floor_cache_len=lambda x: x,
            cleanup_after_caching_req=lambda *a, **kw: cleaned.append(1),
        )
        cache._components_tuple = (comp0, comp1)

        token_ids = list(range(8))
        req = SimpleNamespace(
            finished=lambda: True,
            full_untruncated_fill_ids=token_ids,
            origin_input_ids=[1, 2, 3, 4],
            priority=0,
            session_id=None,
            kv_rotation_base=0,
            extra_key=None,
            cache_salt=None,
            last_node=object(),
            kv=SimpleNamespace(
                cache_inserted_len=8,
                cache_protected_len=8,
                holds_mamba=False,
            ),
        )

        with patch.object(
            urc_mod, "RadixKey", wraps=urc_mod.RadixKey
        ) as spy_radix_key:
            cache.checkpoint_into_tree(req, up_to=8)
        # Only 1 RadixKey constructed (for effective tokens), NOT a second one for prompt_key.
        self.assertEqual(spy_radix_key.call_count, 1)
        self.assertEqual(cleaned, [0, 1])


class TestTpu1P1DWave43HostOpt(unittest.TestCase):
    def test_tpu_lockstep_idle_sleeper_progressive_backoff_and_instant_reset(self):
        import sglang.srt.managers.scheduler_components.idle_sleeper as sleeper_mod

        seq = [0]
        sleeper = sleeper_mod.TpuLockstepIdleSleeper(get_loop_seq=lambda: seq[0])

        with patch.object(sleeper_mod.time, "sleep") as mock_sleep:
            # Consecutive fully-idle iterations: 0..3 -> 100 us, 4..15 -> 300 us, 16+ -> 1 ms.
            for _ in range(20):
                seq[0] += 1
                sleeper.maybe_sleep()

            sleeps = [c.args[0] for c in mock_sleep.call_args_list]
            self.assertEqual(sleeps[:4], [0.0001] * 4)
            self.assertEqual(sleeps[4:16], [0.0003] * 12)
            self.assertEqual(sleeps[16:20], [0.001] * 4)

            # Non-consecutive seq (a request or active step happened in between) resets to 0!
            mock_sleep.reset_mock()
            seq[0] += 2
            sleeper.maybe_sleep()
            mock_sleep.assert_called_once_with(0.0001)

    def test_init_idle_sleeper_installs_lockstep_on_all_tpu_ranks(self):
        import sglang.srt.managers.scheduler as sched_mod
        import sglang.srt.managers.scheduler_components.idle_sleeper as sleeper_mod

        for rank in (0, 7):
            sched = object.__new__(sched_mod.Scheduler)
            sched.pause_state = SimpleNamespace(paused=False)
            sched.ipc_channels = SimpleNamespace(
                recv_from_tokenizer=None, recv_from_rpc=None
            )
            sched.metrics_collector = SimpleNamespace(
                increment_scheduler_iterations=lambda: None
            )
            with (
                patch.object(
                    sched_mod,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        pp_rank=0, attn_tp_rank=rank, attn_cp_rank=0
                    ),
                ),
                patch.object(
                    sched_mod,
                    "get_device",
                    return_value=SimpleNamespace(device="tpu", sleep_on_idle=False),
                ),
                patch.object(
                    sched_mod,
                    "get_observability",
                    return_value=SimpleNamespace(enable_metrics=False),
                ),
            ):
                sched.init_idle_sleeper()
                self.assertIsInstance(
                    sched.idle_sleeper, sleeper_mod.TpuLockstepIdleSleeper
                )
                self.assertEqual(sched._sched_loop_seq, 0)
                sched.increment_scheduler_iterations()
                self.assertEqual(sched._sched_loop_seq, 1)


class TestTpu1P1DWave44HostOpt(CustomTestCase):
    def _make_transfer_defer_sched(
        self,
        *,
        max_running_requests=4,
        pool_size=8,
        running_reqs=(),
        waiting_queue=(),
        transfer_queue=("tx-1",),
        enable_hisparse=False,
        enable_priority_scheduling=False,
        host_threshold=1.0,
        process_early=False,
        waiting_grammars=False,
    ):
        rb = SimpleNamespace(
            is_empty=lambda: len(running_reqs) == 0,
            reqs=list(running_reqs),
        )
        sched = SimpleNamespace(
            disagg_decode_transfer_queue=SimpleNamespace(queue=list(transfer_queue)),
            enable_hisparse=enable_hisparse,
            enable_priority_scheduling=enable_priority_scheduling,
            last_batch=None,
            should_process_last_batch_early=lambda lb: process_early,
            grammar_manager=SimpleNamespace(
                has_waiting_grammars=lambda: waiting_grammars
            ),
            req_to_token_pool=SimpleNamespace(size=pool_size),
            max_running_requests=max_running_requests,
            running_batch=rb,
            waiting_queue=list(waiting_queue),
        )
        return sched, SimpleNamespace(
            disaggregation_decode_host_receive_threshold=host_threshold
        )

    def test_should_defer_decode_transfer_gates_and_slot_math(self):
        alive_req = lambda: SimpleNamespace(
            finished=lambda: False,
            sampling_params=SimpleNamespace(n=1),
        )
        finished_req = lambda: SimpleNamespace(
            finished=lambda: True,
            sampling_params=SimpleNamespace(n=1),
        )

        # Full running batch (4 alive, cap 4) -> defer even with empty waiting_queue.
        sched, disagg = self._make_transfer_defer_sched(
            max_running_requests=4,
            running_reqs=[alive_req() for _ in range(4)],
            waiting_queue=[],
        )
        with patch.object(decode_mod, "get_disagg", return_value=disagg):
            self.assertTrue(
                SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(sched)
            )

        # 2 alive + 2 finished -> 2 free slots; waiting_queue has 2 -> covered, defer!
        sched, disagg = self._make_transfer_defer_sched(
            max_running_requests=4,
            running_reqs=[alive_req(), finished_req(), alive_req(), finished_req()],
            waiting_queue=["w1", "w2"],
        )
        with patch.object(decode_mod, "get_disagg", return_value=disagg):
            self.assertTrue(
                SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(sched)
            )

        # 2 free slots, only 1 waiting -> non-TPU polls eagerly; TPU (curr_alive > 0) still defers.
        sched, disagg = self._make_transfer_defer_sched(
            max_running_requests=4,
            running_reqs=[alive_req(), finished_req(), alive_req(), finished_req()],
            waiting_queue=["w1"],
        )
        with (
            patch.object(decode_mod, "_is_tpu", False),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            self.assertFalse(
                SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(sched)
            )
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            self.assertTrue(
                SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(sched)
            )

        # Empty running_batch + empty waiting_queue -> cold-start TTFT stays eager.
        sched, disagg = self._make_transfer_defer_sched(
            max_running_requests=4, running_reqs=[], waiting_queue=[]
        )
        with patch.object(decode_mod, "get_disagg", return_value=disagg):
            self.assertFalse(
                SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(sched)
            )

        # Safety guards force eager poll even when full.
        for kwargs in (
            {"transfer_queue": ()},
            {"enable_hisparse": True},
            {"enable_priority_scheduling": True},
            {"host_threshold": 0.5},
            {"process_early": True},
            {"waiting_grammars": True},
        ):
            sched, disagg = self._make_transfer_defer_sched(
                max_running_requests=4,
                running_reqs=[alive_req() for _ in range(4)],
                **kwargs,
            )
            with patch.object(decode_mod, "get_disagg", return_value=disagg):
                self.assertFalse(
                    SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(
                        sched
                    ),
                    msg=f"expected False for {kwargs}",
                )

    def test_event_loop_overlap_disagg_decode_defers_transfer_behind_launch(self):
        events = []

        class _FakeBatch:
            def copy(self):
                return self

        fake_batch = _FakeBatch()
        step = [0]
        alive_req = SimpleNamespace(
            finished=lambda: False,
            sampling_params=SimpleNamespace(n=1),
        )
        full_reqs = [alive_req, alive_req]

        def _inc():
            step[0] += 1
            if step[0] == 2:
                sched.gracefully_exit = True

        def _move_transferred(dst):
            events.append("move_transferred")
            return []

        def _move_preallocated(dst):
            events.append("move_preallocated")
            return [], []

        sched = SimpleNamespace(
            scheduler_stage_metrics=None,
            gracefully_exit=False,
            pause_state=SimpleNamespace(paused=False),
            kv_free_fence=SimpleNamespace(
                on_batch_formed=lambda: events.append("on_batch_formed"),
                on_forward_launched=lambda r: events.append("on_forward_launched"),
            ),
            use_overlap_streams=False,
            enable_hisparse=False,
            enable_priority_scheduling=False,
            enable_decode_hicache=False,
            tree_cache=SimpleNamespace(linker=None),
            req_to_token_pool=SimpleNamespace(size=8, available_size=lambda: 0),
            token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 0),
            max_running_requests=2,
            waiting_queue=[],
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            disagg_decode_prealloc_queue=SimpleNamespace(
                queue=["pre-1"],
                retracted_queue=[],
                prefetch_prefill_dp_rank_queries=lambda: None,
                publish_pending_destinations=lambda: None,
                move_resumed=lambda dst: None,
                move_preallocated=_move_preallocated,
                can_preallocate_unheld=lambda *a, **k: False,
            ),
            disagg_decode_transfer_queue=SimpleNamespace(
                queue=["tx-1"],
                resolve_deferred_releases=lambda: None,
                publish_pending_metadata=lambda: None,
                move_transferred=_move_transferred,
            ),
            running_batch=SimpleNamespace(is_empty=lambda: False, reqs=full_reqs),
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda b, chunked_req=None: b
            ),
            chunked_req=None,
            increment_scheduler_iterations=_inc,
            ingest_requests=lambda: None,
            should_process_last_batch_early=lambda lb: False,
            get_next_disagg_decode_batch_to_run=lambda running_batch: SimpleNamespace(
                batch_to_run=fake_batch, running_batch=running_batch
            ),
            _flush_staging_scatters=lambda: None,
            run_batch=lambda b: events.append("run_batch") or SimpleNamespace(),
            _apply_war_barrier=lambda: None,
            process_batch_result=lambda b, r: events.append("process_batch_result"),
            launch_batch_sample_if_needed=lambda br, b: None,
            invariant_checker=SimpleNamespace(run=lambda *a, **k: None),
        )
        sched.process_decode_queue = (
            lambda defer_prealloc=False: SchedulerDisaggregationDecodeMixin.process_decode_queue(
                sched, defer_prealloc=defer_prealloc
            )
        )
        sched._should_defer_decode_transfer = (
            lambda: SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer(
                sched
            )
        )
        sched._move_transferred_requests = (
            lambda: SchedulerDisaggregationDecodeMixin._move_transferred_requests(sched)
        )
        sched._preallocate_new_requests = (
            lambda: SchedulerDisaggregationDecodeMixin._preallocate_new_requests(sched)
        )

        disagg = SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=1,
            disaggregation_decode_host_receive_threshold=1.0,
        )
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode(sched)

        self.assertEqual(
            events,
            [
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "move_transferred",
                "move_preallocated",
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "move_transferred",
                "move_preallocated",
                "process_batch_result",
            ],
        )

        # With curr_alive > 0 on TPU (1 alive req < max 2), move_transferred still defers behind launch.
        events.clear()
        sched.gracefully_exit = False
        sched.last_batch = None
        sched.result_queue.clear()
        sched.running_batch = SimpleNamespace(
            is_empty=lambda: False, reqs=[alive_req]
        )
        step[0] = 1
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode(sched)

        self.assertEqual(
            events,
            [
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "move_transferred",
                "move_preallocated",
            ],
        )

        # When running_batch is empty (curr_alive == 0), move_transferred runs eagerly BEFORE launch.
        events.clear()
        sched.gracefully_exit = False
        sched.last_batch = None
        sched.result_queue.clear()
        sched.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
        step[0] = 1
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode(sched)

        self.assertEqual(
            events,
            [
                "move_transferred",
                "on_batch_formed",
                "run_batch",
                "on_forward_launched",
                "move_preallocated",
            ],
        )

    def test_get_new_prebuilt_batch_returns_none_early_when_batch_full(self):
        sched = SimpleNamespace(
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            waiting_queue=["queued-req"],
            enable_priority_scheduling=False,
            req_to_token_pool=SimpleNamespace(size=128),
            max_running_requests=64,
        )
        rb = SimpleNamespace(batch_size=lambda: 64)
        disagg = SimpleNamespace(disaggregation_decode_host_receive_threshold=1.0)
        with (
            patch.object(decode_mod, "get_disagg", return_value=disagg),
            patch.object(decode_mod.ScheduleBatch, "init_new") as init_new,
        ):
            out = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch(sched, rb)
        self.assertIsNone(out)
        init_new.assert_not_called()

    def test_prefill_wait_loop_skips_duplicate_transfer_poll_at_iter_zero(self):
        import sglang.srt.disaggregation.prefill as prefill_mod

        transfer_polls = []
        ready_checks = [0]

        def _is_ready(res, buf):
            ready_checks[0] += 1
            # Wait through wait_poll_iter 0..16 (17 polls) before completing.
            return ready_checks[0] >= 18

        def _poll_tx():
            transfer_polls.append(ready_checks[0])

        sched = SimpleNamespace(
            _is_continuous_input_polling_enabled=lambda: False,
            _is_transfer_wait_polling_enabled=lambda: True,
            _is_hicache_wait_polling_enabled=lambda: False,
            dp_tp_group=SimpleNamespace(world_size=8),
            disagg_prefill_transfer_queue=["tx-1"],
            gracefully_exit=False,
            increment_scheduler_iterations=lambda: None,
            ingest_requests=lambda stop_at_pause=False: [],
            pause_state=SimpleNamespace(paused=False, may_launch=lambda: True),
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                move_bootstrapped=lambda dst: []
            ),
            waiting_queue=[],
            get_next_disagg_prefill_batch_to_run=lambda **kw: SimpleNamespace(
                batch_to_run=None, running_batch=None
            ),
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda b, chunked_req=None: b
            ),
            chunked_req=None,
            is_disagg_prefill_batch_result_ready=_is_ready,
            process_disagg_prefill_transfer_queue=_poll_tx,
            _war_barrier_is_coarse=lambda: False,
            _apply_war_barrier=lambda: None,
            _yield_gil_if_needed=lambda **kw: None,
            process_batch_result=lambda b, r: setattr(sched, "gracefully_exit", True),
            on_idle=lambda: None,
            launch_batch_sample_if_needed=lambda br, b: None,
            invariant_checker=SimpleNamespace(run=lambda *a, **k: None),
            running_batch=None,
            last_batch=SimpleNamespace(),
        )
        orig_deque = prefill_mod.deque

        def _seeded_deque():
            q = orig_deque()
            q.append((SimpleNamespace(copy=lambda: SimpleNamespace()), SimpleNamespace()))
            return q

        with (
            patch.object(prefill_mod, "_is_tpu", True),
            patch.object(
                prefill_mod.envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX,
                "get",
                return_value=False,
            ),
            patch.object(prefill_mod, "deque", side_effect=_seeded_deque),
            patch.object(prefill_mod.time, "sleep"),
        ):
            prefill_mod.SchedulerDisaggregationPrefillMixin.event_loop_overlap_disagg_prefill(
                sched
            )
        # Wait loop checks 1..17 (wait_poll_iter 0..16): iter 0 skipped, iter 16 polled, plus post-pop poll.
        self.assertEqual(transfer_polls, [17, 18])


class TestTpu1P1DWave45HostOpt(CustomTestCase):
    def test_process_decode_queue_skips_deferred_prealloc_when_prealloc_queue_empty(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

        def _make_sched(prealloc_queue):
            return SimpleNamespace(
                scheduler_stage_metrics=None,
                enable_decode_hicache=False,
                tree_cache=SimpleNamespace(linker=None),
                req_to_token_pool=SimpleNamespace(size=8, available_size=lambda: 8),
                max_running_requests=4,
                waiting_queue=[],
                running_batch=SimpleNamespace(is_empty=lambda: True, reqs=[]),
                enable_hisparse=False,
                enable_priority_scheduling=False,
                grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
                should_process_last_batch_early=lambda lb: False,
                disagg_decode_prealloc_queue=SimpleNamespace(
                    queue=prealloc_queue,
                    retracted_queue=[],
                    publish_pending_destinations=lambda: None,
                    move_resumed=lambda dst: None,
                ),
                disagg_decode_transfer_queue=SimpleNamespace(
                    queue=[],
                    resolve_deferred_releases=lambda: None,
                    publish_pending_metadata=lambda: None,
                    move_transferred=lambda dst: [],
                ),
            )

        disagg = SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=1,
            disaggregation_decode_host_receive_threshold=1.0,
        )
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            empty_sched = _make_sched([])
            self.assertFalse(
                SchedulerDisaggregationDecodeMixin.process_decode_queue(
                    empty_sched, defer_prealloc=True
                )
            )
            non_empty_sched = _make_sched([object()])
            self.assertTrue(
                SchedulerDisaggregationDecodeMixin.process_decode_queue(
                    non_empty_sched, defer_prealloc=True
                )
            )

    def test_move_preallocated_inner_skips_budget_scan_when_slots_exhausted_or_unready(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.managers.req_types import FINISH_ABORT

        budget_calls = [0]

        def _make_q(items, *, meta_avail=1, req_avail=1, host_threshold=1.0):
            q = object.__new__(DecodePreallocQueue)
            q.pp_size = 1
            q.gloo_group = None
            q.queue = SimpleNamespace(
                items=lambda: items,
                reorder=lambda new_q: None,
                __bool__=lambda self: bool(items),
            )
            q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
                available_size=lambda: meta_avail
            )
            q.req_to_token_pool = SimpleNamespace(available_size=lambda: req_avail)
            q.transfer_queue = SimpleNamespace(queue=[])
            q.token_to_kv_pool_allocator = SimpleNamespace(
                page_size=512, window_pool_names=lambda: ()
            )
            q._host_staged_admission_stats = None
            q._defer_publish = False
            q._resolve_pending_reqs = lambda: None
            q._update_handshake_waiters = lambda *a, **k: None
            q._uses_swa_tail_prealloc = lambda: False
            q._uses_swa_reservation = lambda: False
            q._hicache_pending_restore_tokens = lambda: 0

            def _alloc_budgets(*a, **k):
                budget_calls[0] += 1
                return 0

            q._allocatable_token_budgets = _alloc_budgets
            released = []
            q.scheduler = SimpleNamespace(
                enable_priority_scheduling=False,
                running_batch=SimpleNamespace(reqs=[]),
                output_streamer=SimpleNamespace(stream_output=lambda *a, **k: None),
                request_retirer=SimpleNamespace(
                    release=lambda req, checkpoint=False: released.append(req.rid)
                ),
            )
            return q, released

        # Case 1: metadata buffers exhausted, still releases aborted item & skips budget scan.
        aborted = SimpleNamespace(
            waiting_for_input=False,
            kv_receiver=SimpleNamespace(clear=lambda: None),
            req=SimpleNamespace(
                rid="aborted-1",
                finished_reason=FINISH_ABORT("client gone"),
                return_logprob=False,
            ),
        )
        ready = SimpleNamespace(
            waiting_for_input=True,
            kv_receiver=SimpleNamespace(clear=lambda: None),
            req=SimpleNamespace(rid="ready-1", finished_reason=None, return_logprob=False),
        )
        disagg1 = SimpleNamespace(
            disaggregation_decode_host_receive_threshold=1.0,
            disaggregation_decode_enable_radix_cache=False,
        )
        mem_cfg = SimpleNamespace(disable_radix_cache=True)
        with (
            patch.object(decode_mod, "get_disagg", return_value=disagg1),
            patch.object(decode_mod, "get_memory", return_value=mem_cfg),
        ):
            q1, rel1 = _make_q([aborted, ready], meta_avail=0, req_avail=4)
            pre1, fail1 = DecodePreallocQueue._move_preallocated_inner(q1, [])
            self.assertEqual((pre1, len(fail1), rel1, budget_calls[0]), ([], 1, ["aborted-1"], 0))

            # Case 2: req_to_token_pool full under threshold==1 -> skips budget scan.
            q2, _ = _make_q([ready], meta_avail=4, req_avail=0)
            pre2, fail2 = DecodePreallocQueue._move_preallocated_inner(q2, [])
            self.assertEqual((pre2, fail2, budget_calls[0]), ([], [], 0))

            # Case 3: all items still Bootstrapping (waiting_for_input=False) -> skips budget scan.
            unready = SimpleNamespace(
                waiting_for_input=False,
                kv_receiver=SimpleNamespace(clear=lambda: None),
                req=SimpleNamespace(rid="boot-1", finished_reason=None, return_logprob=False),
            )
            q3, _ = _make_q([unready], meta_avail=4, req_avail=4)
            pre3, fail3 = DecodePreallocQueue._move_preallocated_inner(q3, [])
            self.assertEqual((pre3, fail3, budget_calls[0]), ([], [], 0))

    def test_prefetch_prefill_dp_rank_queries_fast_exits_when_empty(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        q = object.__new__(DecodePreallocQueue)
        q.queue = []
        q._prefill_dp_rank_queries = {}
        called = [0]
        q._reqs_awaiting_prefill_dp_rank = lambda: called.__setitem__(0, called[0] + 1) or []
        DecodePreallocQueue.prefetch_prefill_dp_rank_queries(q)
        self.assertEqual(called[0], 0)


def _w46_raw_zmq_shm_worker(rank: int, init_file: str, world: int, hier: bool) -> None:
    import zmq
    from unittest.mock import MagicMock, patch
    from sglang.srt.environ import envs
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler_components import request_receiver as rr_mod
    from sglang.srt.managers.scheduler_components import shm_tag_exchange

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
    )
    group = torch.distributed.group.WORLD
    fake_host = "hostA" if rank < 2 else "hostB"
    ctx = None
    p_tok = None
    s_tok = None
    p_rpc = None
    s_rpc = None
    try:
        ctx = zmq.Context()
        if rank == 0:
            p_tok = ctx.socket(zmq.PUSH)
            p_tok.bind("inproc://w46_tok")
            s_tok = ctx.socket(zmq.PULL)
            s_tok.connect("inproc://w46_tok")
            p_rpc = ctx.socket(zmq.PUSH)
            p_rpc.bind("inproc://w46_rpc")
            s_rpc = ctx.socket(zmq.PULL)
            s_rpc.connect("inproc://w46_rpc")

        patches = [
            patch.object(
                shm_tag_exchange,
                "get_device",
                return_value=SimpleNamespace(sleep_on_idle=False),
            ),
        ]
        if hier:
            patches.extend(
                [
                    patch("socket.gethostname", return_value=fake_host),
                    patch.object(
                        shm_tag_exchange,
                        "in_the_same_node_as",
                        create=True,
                        side_effect=lambda *a, **k: [True, True, False, False],
                    ),
                ]
            )
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.override(hier),
            patches[0],
        ):
            if hier:
                with patches[1], patches[2]:
                    exchange = shm_tag_exchange.HierTagExchange(group, "w46recv")
            else:
                exchange = shm_tag_exchange.get_shm_exchange(
                    group, "w46recv", multihost=False
                )

        tp_group = SimpleNamespace(rank=rank, ranks=list(range(world)), cpu_group=group)
        par = SimpleNamespace(
            pp_rank=0,
            attn_tp_rank=rank,
            attn_cp_rank=0,
            attn_dp_enabled=False,
            tp_size=world,
            nnodes=2 if hier else 1,
            tp_group=tp_group,
        )
        disagg = SimpleNamespace(language_only=False, encoder_transfer_backend=None)
        rr = rr_mod.SchedulerRequestReceiver(
            recv_from_tokenizer=s_tok,
            recv_from_rpc=s_rpc,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=MagicMock(),
            server_args=SimpleNamespace(),
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=2,
            request_retirer=MagicMock(),
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        try:
            with (
                patch.object(rr_mod, "get_parallel", return_value=par),
                patch.object(rr_mod, "get_disagg", return_value=disagg),
                patch.object(rr_mod, "node_fanout_enabled", return_value=hier),
                patch.object(rr_mod, "get_shm_exchange", return_value=exchange),
            ):
                # 1. Empty poll returns [] with zero fallback deserialization.
                assert rr._recv_requests(None) == []

                # 2. Raw ZMQ burst drain (3 queued, max_recv_per_poll=2 -> 2 then 1).
                if rank == 0:
                    p_tok.send_pyobj(AbortReq(rid="r0"))
                    p_tok.send_pyobj(AbortReq(rid="r1"))
                    p_tok.send_pyobj(AbortReq(rid="r2"))
                got1 = rr._recv_requests(None)
                got2 = rr._recv_requests(None)
                assert [r.rid for r in got1] == ["r0", "r1"], (rank, got1)
                assert [r.rid for r in got2] == ["r2"], (rank, got2)

                # 3. Local abort + RPC message fallback (_TAG_PICKLED).
                if rank == 0:
                    p_rpc.send_pyobj(AbortReq(rid="rpc-1"))
                local = [AbortReq(rid="local-1")] if rank == 0 else None
                got3 = rr._recv_requests(local)
                assert sorted(r.rid for r in got3) == ["local-1", "rpc-1"], (
                    rank,
                    got3,
                )
        finally:
            if getattr(exchange, "link", None) is not None:
                exchange.link.sock.close()
            if hasattr(exchange, "local"):
                exchange.local.close()
                exchange.full.close()
            elif hasattr(exchange, "close"):
                exchange.close()
    finally:
        for sock in (s_tok, p_tok, s_rpc, p_rpc):
            if sock is not None:
                sock.close(0)
        if ctx is not None:
            ctx.term()
        torch.distributed.destroy_process_group()


class TestTpu1P1DWave46HostOpt(unittest.TestCase):
    """Wave-46 unit coverage: raw ZMQ SHM pass-through & parallel decode, Hier non-MM bypass, and _pack_raw_frames roundtrip."""

    def test_pack_raw_frames_and_msgpack_roundtrip(self):
        from sglang.srt.managers import io_struct
        from sglang.srt.managers.scheduler_components import (
            request_receiver as rr_mod,
        )

        r1 = io_struct.AbortReq(rid="a1")
        r2 = io_struct.AbortReq(rid="a2")
        with patch.object(io_struct, "_USE_PICKLE_IPC", False):
            frames = [io_struct.msgpack_encode(r1), io_struct.msgpack_encode(r2)]
            packed = rr_mod._pack_raw_frames(frames)
            self.assertEqual(packed[0], rr_mod._TAG_RAW_FRAMES)
            decoded = rr_mod._unpack_and_decode_raw_frames(memoryview(packed))
            self.assertEqual([d.rid for d in decoded], ["a1", "a2"])

    def test_raw_zmq_shm_passthrough_singlehost_and_multihost(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(
                _w46_raw_zmq_shm_worker,
                args=(f"{d}/gloo_2", 2, False),
                nprocs=2,
                join=True,
            )
            torch.multiprocessing.spawn(
                _w46_raw_zmq_shm_worker,
                args=(f"{d}/gloo_4", 4, True),
                nprocs=4,
                join=True,
            )


class TestTpu1P1DWave47HostOpt(unittest.TestCase):
    """Wave-47 unit coverage: publish_pending_metadata empty-queue fast exit."""

    def test_publish_pending_metadata_skips_items_scan_when_queue_empty(self):
        from sglang.srt.disaggregation.decode import DecodeTransferQueue

        tq = object.__new__(DecodeTransferQueue)
        called = [0]

        class _EmptyQueue:
            def __bool__(self):
                return False

            def items(self):
                called[0] += 1
                return []

        tq.queue = _EmptyQueue()
        DecodeTransferQueue.publish_pending_metadata(tq)
        self.assertEqual(called[0], 0)


class TestTpu1P1DWave48HostOpt(unittest.TestCase):
    """Wave-48 unit coverage: zero-copy UnifiedTreeCore insert walk and re-entrant batched_poll."""

    def test_unified_tree_core_insert_zero_copy_key_offset(self):
        import array

        from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        page = 4
        full = TpuPagedTokenToKVPoolAllocator(
            size=512 * page,
            page_size=page,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        pool = ReqToTokenPool(
            size=16, max_context_len=512, device="cpu", enable_memory_saver=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=full,
                page_size=page,
                tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
                eviction_policy="lru",
            )
        )

        # Build a 6-node chain on the shared prefix by inserting distinct branches.
        prefix = array.array("q", range(100, 100 + 24))
        for k in range(6):
            branch = prefix[: (k + 1) * page] + array.array("q", [9000 + k] * page)
            pgs = full.alloc_pages_host(len(branch) // page)
            val = (pgs[:, None] * page + torch.arange(page, dtype=torch.int32)).reshape(-1)
            cache.insert(
                InsertParams(
                    key=RadixKey(branch, None).page_aligned(page),
                    value=val,
                    rotation_base=0,
                )
            )

        # Insert along the full 6-node prefix + 1 new leaf + limit < len(raw_token_ids).
        req_toks = prefix + array.array("q", [777, 778, 779, 780, 999])
        pgs = full.alloc_pages_host(len(prefix) // page + 1)
        val = (pgs[:, None] * page + torch.arange(page, dtype=torch.int32)).reshape(-1)
        slice_calls = [0]
        orig_getitem = RadixKey.__getitem__

        def _counting_getitem(self_key, idx):
            if self_key is key and isinstance(idx, slice):
                slice_calls[0] += 1
            return orig_getitem(self_key, idx)

        key = RadixKey(req_toks, None, limit=len(prefix) + page)
        with patch.object(RadixKey, "__getitem__", _counting_getitem):
            res = cache.insert(
                InsertParams(
                    key=key,
                    value=val,
                    prev_prefix_len=len(prefix),
                    rotation_base=0,
                )
            )
        # Exactly 1 suffix slice for the single new leaf; never O(depth) walk copies.
        self.assertEqual(slice_calls[0], 1)
        self.assertEqual(res.prefix_len, len(prefix))

        match = cache.match_prefix(MatchPrefixParams(key=key))
        self.assertEqual(match.device_prefix_len, len(prefix) + page)

        # Conflict check in _rotation_conflict also avoids key slicing along the path.
        conflict_key = RadixKey(prefix + array.array("q", [888] * page), None)
        slice_calls[0] = 0
        key = conflict_key
        with patch.object(RadixKey, "__getitem__", _counting_getitem):
            declined = cache.insert(
                InsertParams(
                    key=conflict_key,
                    value=val[: len(prefix) + page],
                    rotation_base=1,
                )
            )
        self.assertEqual(slice_calls[0], 0)
        self.assertTrue(declined.rotation_tail_declined)
        self.assertEqual(declined.prefix_len, len(prefix))

    def test_reentrant_batched_raiden_poll_coalesces_drain_once(self):
        from sglang.srt.disaggregation.utils import batched_raiden_poll

        mgr = RaidenKVManager.__new__(RaidenKVManager)
        drain_count = [0]
        mgr._drain_engine = lambda: drain_count.__setitem__(0, drain_count[0] + 1)
        mgr.is_failed = lambda room: False
        mgr.check_status = lambda room: KVPoll.Transferring
        mgr.is_recv_done = lambda room: False
        mgr.maybe_start_pull = lambda room: False

        r = RaidenKVReceiver.__new__(RaidenKVReceiver)
        r.kv_mgr = mgr
        r.bootstrap_room = 7
        r.conclude_state = None
        r.init_time = None
        r._started = False
        r._check_waiting_timeout = lambda: None
        r._check_handshake_timeout = lambda status: None

        with batched_raiden_poll(mgr):
            polls1 = _poll_with_failure_injection([r])
            with batched_raiden_poll(mgr):
                polls2 = _poll_with_failure_injection([r])
            polls3 = _poll_with_failure_injection([r])

        self.assertEqual(polls1, [int(KVPoll.Transferring)])
        self.assertEqual(polls2, [int(KVPoll.Transferring)])
        self.assertEqual(polls3, [int(KVPoll.Transferring)])
        self.assertEqual(drain_count[0], 1)
        self.assertFalse(getattr(mgr, "_in_batched_poll", False))


class TestTpu1P1DWave49HostOpt(CustomTestCase):
    def test_unified_tree_core_match_full_device_prefix_and_walk_span_zero_copy(self):
        import array

        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        page = 4
        full = TpuPagedTokenToKVPoolAllocator(
            size=512 * page,
            page_size=page,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        pool = ReqToTokenPool(
            size=16, max_context_len=512, device="cpu", enable_memory_saver=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=full,
                page_size=page,
                tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
                eviction_policy="lru",
            )
        )
        prefix = array.array("q", range(1, 1 + 4 * page))
        for split in range(1, 5):
            branch = prefix[: split * page] + array.array("q", [100 + split] * page)
            pgs = full.alloc_pages_host(len(branch) // page)
            val = (pgs[:, None] * page + torch.arange(page, dtype=torch.int32)).reshape(-1)
            cache.insert(
                InsertParams(
                    key=RadixKey(branch, None).page_aligned(page),
                    value=val,
                    rotation_base=0,
                )
            )

        probe = RadixKey(prefix + array.array("q", [999] * page), None)
        slice_calls = [0]
        orig_getitem = RadixKey.__getitem__

        def _counting_getitem(self_key, idx):
            if self_key is probe and isinstance(idx, slice):
                slice_calls[0] += 1
            return orig_getitem(self_key, idx)

        with patch.object(RadixKey, "__getitem__", _counting_getitem):
            matched_len, node_id, pinned_len = cache.tree_core.match_full_device_prefix(probe)
            spans = list(cache.tree_core._walk_span(probe, len(probe)))
            # insert_host across the same 4-node prefix slices key once at tail leaf creation.
            host_val = torch.arange(len(probe), dtype=torch.int32)
            hashes = [f"h{i}" for i in range(len(probe) // page)]
            ih_res = cache.tree_core.insert_host(
                cache.tree_core.root_node.id, probe, host_val, hashes
            )

        self.assertEqual(slice_calls[0], 1)
        self.assertEqual(matched_len, 4 * page)
        self.assertEqual(pinned_len, 5 * page)
        self.assertGreater(node_id, 0)
        self.assertEqual(sum(s[2] for s in spans), 4 * page)
        self.assertIsNotNone(ih_res.inserted_host_node)

    def test_tokenizer_manager_fast_encode_and_threadpool_offload(self):
        import asyncio
        import threading
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.managers import tokenizer_manager as tm_mod
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        tok = Tokenizer(BPE(unk_token="<unk>"))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        trainer = BpeTrainer(vocab_size=500, special_tokens=["<unk>"])
        tok.train_from_iterator(["The quick brown fox jumps over the lazy dog. " * 20], trainer=trainer)

        class SubFastTokenizer(PreTrainedTokenizerFast):
            pass

        fast = SubFastTokenizer(tokenizer_object=tok)
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.tokenizer = fast
        tm.async_dynamic_batch_tokenizer = None
        tm.model_config = SimpleNamespace(is_embedding_gemma=False)

        short_txt = "The quick brown fox jumps over the lazy dog."
        long_txt = (short_txt + " ") * 500
        self.assertGreater(len(long_txt), tm_mod._TOKENIZE_OFFLOAD_MIN_CHARS)

        seen_threads = []
        orig_run_fast = tm_mod._run_fast_encode_batch

        def _spy_run_fast(encode_fast, tokenizer_input):
            seen_threads.append(threading.current_thread().name)
            return orig_run_fast(encode_fast, tokenizer_input)

        main_thread = threading.current_thread().name
        with patch.object(tm_mod, "_run_fast_encode_batch", side_effect=_spy_run_fast):
            short_ids, ttype_s = asyncio.run(tm._tokenize_texts(short_txt))
            long_ids, ttype_l = asyncio.run(tm._tokenize_texts(long_txt))

        self.assertEqual(seen_threads[0], main_thread)
        self.assertTrue(seen_threads[1].startswith("tok-enc"), seen_threads)
        self.assertIsNone(ttype_s)
        self.assertIsNone(ttype_l)
        self.assertEqual(short_ids, fast(short_txt)["input_ids"])
        self.assertEqual(long_ids, fast(long_txt)["input_ids"])

        # Subclass overriding __call__ falls back cleanly to standard __call__ path.
        class CustomCallFastTokenizer(PreTrainedTokenizerFast):
            called = 0

            def __call__(self, *args, **kwargs):
                self.called += 1
                return super().__call__(*args, **kwargs)

        tm.tokenizer = CustomCallFastTokenizer(tokenizer_object=tok)
        fallback_ids, _ = asyncio.run(tm._tokenize_texts(short_txt))
        self.assertEqual(tm.tokenizer.called, 1)
        self.assertEqual(fallback_ids, short_ids)


class TestTpu1P1DWave50HostOpt(CustomTestCase):
    def test_build_completion_sse_content_matches_pydantic_schema(self):
        import json

        from sglang.srt.entrypoints.openai.protocol import (
            CompletionResponseStreamChoice,
            CompletionStreamResponse,
            UsageInfo,
        )
        from sglang.srt.entrypoints.openai.sse_utils import build_completion_sse_content

        cases = [
            dict(
                finish_reason=None,
                matched_stop=None,
                token_ids=None,
                prompt_token_ids=None,
                usage=None,
            ),
            dict(
                finish_reason="stop",
                matched_stop=128009,
                token_ids=[42, 43],
                prompt_token_ids=[1, 2, 3],
                usage=UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            ),
        ]
        for case in cases:
            with self.subTest(case=case):
                choice = CompletionResponseStreamChoice(
                    index=0,
                    text=" hello",
                    logprobs=None,
                    finish_reason=case["finish_reason"],
                    matched_stop=case["matched_stop"],
                    token_ids=case["token_ids"],
                    prompt_token_ids=case["prompt_token_ids"],
                )
                ref = CompletionStreamResponse(
                    id="cmpl-123",
                    created=1700000000,
                    model="Muse",
                    choices=[choice],
                    usage=case["usage"],
                ).model_dump_json()
                fast_sse = build_completion_sse_content(
                    chunk_id="cmpl-123",
                    created=1700000000,
                    model="Muse",
                    index=0,
                    text=" hello",
                    finish_reason=case["finish_reason"],
                    matched_stop=case["matched_stop"],
                    token_ids=case["token_ids"],
                    prompt_token_ids=case["prompt_token_ids"],
                    usage=case["usage"].model_dump() if case["usage"] is not None else None,
                )
                self.assertTrue(fast_sse.startswith("data: ") and fast_sse.endswith("\n\n"))
                self.assertEqual(
                    json.loads(fast_sse[len("data: ") :]),
                    json.loads(ref),
                )

    def test_tokenizer_manager_return_array_zero_copy_off_loop(self):
        import array
        import asyncio
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.runtime_context import get_context
        from sglang.srt.sampling.sampling_params import SamplingParams

        tok = Tokenizer(BPE(unk_token="<unk>"))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(["The quick brown fox jumps over the lazy dog. " * 20], trainer=BpeTrainer(vocab_size=500, special_tokens=["<unk>"]))
        fast = PreTrainedTokenizerFast(tokenizer_object=tok)

        tm = TokenizerManager.__new__(TokenizerManager)
        tm.tokenizer = fast
        tm.async_dynamic_batch_tokenizer = None
        tm.mm_processor = None
        tm.model_config = SimpleNamespace(
            is_embedding_gemma=False,
            is_generation=True,
            context_len=262144,
            vocab_size=262144,
            joint_head_config=None,
            pointer_head=None,
            is_matryoshka=False,
        )
        tm.num_reserved_tokens = 1
        tm.max_req_input_len = 262144
        tm.context_len = 262144
        tm.allow_auto_truncate = False
        tm.validate_total_tokens = True
        tm.preferred_sampling_params = None
        tm.sampling_params_class = SamplingParams
        tm.enable_lora = False
        tm.fake_bootstrap_room_counter = 1
        tm.rid_to_state = {"arr-1": SimpleNamespace(time_stats=APIServerReqTimeStats(True))}

        long_txt = "The quick brown fox jumps over the lazy dog. " * 500
        with get_context().override_server_args():
            ids_arr, _ = asyncio.run(tm._tokenize_texts(long_txt, return_array=True))
            self.assertIsInstance(ids_arr, array.array)
            self.assertEqual(ids_arr.typecode, "q")
            self.assertEqual(list(ids_arr), fast(long_txt)["input_ids"])

            gri = GenerateReqInput(
                rid="arr-1",
                text=long_txt,
                sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            )
            gri.normalize_batch_and_arguments()
            tok_obj = tm._create_tokenized_object(gri, long_txt, ids_arr)
            self.assertIs(tok_obj.input_ids, ids_arr)


class TestTpu1P1DWave51HostOpt(CustomTestCase):
    def test_detokenizer_rust_decode_batch_matches_hf_and_falls_back(self):
        from array import array
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE, WordLevel
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.managers.detokenizer_manager import (
            DetokenizerManager,
            _rust_decode_batch_backend,
        )
        from sglang.srt.managers.incremental_detokenize import (
            DetokenizeHeader,
            DetokenizeStateTable,
        )
        from sglang.srt.managers.io_struct import BatchTokenIDOutput, flatten_output_ids
        from sglang.srt.runtime_context import get_context

        tok = Tokenizer(BPE(unk_token="<unk>"))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        tok.train_from_iterator(
            ["The quick brown fox jumps over the lazy dog. " * 20],
            trainer=BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<eos>"]),
        )
        fast_bpe = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>")
        self.assertIs(_rust_decode_batch_backend(fast_bpe), fast_bpe._tokenizer)

        # Subclass overriding decode falls back cleanly.
        class CustomDecodeFast(PreTrainedTokenizerFast):
            def decode(self, *args, **kwargs):
                return super().decode(*args, **kwargs)

        self.assertIsNone(_rust_decode_batch_backend(CustomDecodeFast(tokenizer_object=tok)))

        # Non-BPE with clean_up_tokenization_spaces=True falls back cleanly.
        wl = Tokenizer(WordLevel(vocab={"<unk>": 0, "hello": 1}, unk_token="<unk>"))
        fast_wl = PreTrainedTokenizerFast(
            tokenizer_object=wl, clean_up_tokenization_spaces=True
        )
        self.assertIsNone(_rust_decode_batch_backend(fast_wl))

        # Parity across single-token fast path, mixed skip_special_tokens, OOV clamp, and stop trim.
        sample_ids = fast_bpe("Hello quick brown fox")["input_ids"]
        eos_id = fast_bpe.eos_token_id
        with get_context().override_server_args(kv_canary="none"):
            results = {}
            for name, disable_batch in (("fast", False), ("ref", True)):
                dm = DetokenizerManager.__new__(DetokenizerManager)
                dm.tokenizer = fast_bpe
                dm.vocab_size = len(fast_bpe)
                dm.disable_tokenizer_batch_decode = disable_batch
                dm.is_tool_call_parser_gpt_oss = False
                dm.tool_close_token_ids = frozenset()
                dm.detokenize_state_table = DetokenizeStateTable(capacity=32)

                h0 = DetokenizeHeader(
                    prompt_tail_ids=array("q", [-101, sample_ids[0]]),
                    skip_special_tokens=True,
                    spaces_between_special_tokens=True,
                    no_stop_trim=False,
                    http_worker_ipc=None,
                )
                h1 = DetokenizeHeader(
                    prompt_tail_ids=array("q", [sample_ids[0]]),
                    skip_special_tokens=False,
                    spaces_between_special_tokens=True,
                    no_stop_trim=False,
                    http_worker_ipc=None,
                )
                step_rows = [
                    ([sample_ids[1]], h0, None, 1, [eos_id, sample_ids[1]], h1, None, 2),
                    ([eos_id], None, None, 2, [sample_ids[2]], None, None, 3),
                    ([sample_ids[2]], None, {"type": "stop", "matched": sample_ids[2]}, 3, [], None, {"type": "length"}, 3),
                ]
                out_texts = []
                for idx_s, row in enumerate(step_rows):
                    ids0, hdr0, fr0, ct0, ids1, hdr1, fr1, ct1 = row
                    flat, offs = flatten_output_ids([ids0, ids1])
                    batch = BatchTokenIDOutput(
                        rids=["r0", "r1"],
                        http_worker_ipcs=None,
                        finished_reasons=[fr0, fr1],
                        output_ids_flat=flat,
                        output_ids_offsets=offs,
                        detokenize_headers=[hdr0, hdr1] if idx_s == 0 else None,
                        reasoning_tokens=[0, 0],
                        completion_tokens=[ct0, ct1],
                        input_token_logprobs_val=None,
                        input_token_logprobs_idx=None,
                        output_token_logprobs_val=None,
                        output_token_logprobs_idx=None,
                        input_top_logprobs_val=None,
                        input_top_logprobs_idx=None,
                        output_top_logprobs_val=None,
                        output_top_logprobs_idx=None,
                        input_token_ids_logprobs_val=None,
                        input_token_ids_logprobs_idx=None,
                        output_token_ids_logprobs_val=None,
                        output_token_ids_logprobs_idx=None,
                        output_token_entropy_val=None,
                        output_token_sampling_mask=None,
                        output_hidden_states=None,
                        routed_experts=None,
                        indexer_topk=None,
                        placeholder_tokens_idx=None,
                        placeholder_tokens_val=None,
                        customized_info=None,
                    )
                    out_texts.append(dm.handle_batch_token_id_out(batch).output_strs)
                results[name] = out_texts
            self.assertEqual(results["fast"], results["ref"])

    def test_tokenizer_manager_cached_time_stats_metrics_labels_and_wv_refresh(self):
        import asyncio
        from array import array
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
        from sglang.srt.managers.io_struct import (
            BatchStrOutput,
            GenerateReqInput,
            RequestOutputStats,
        )
        from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
        from sglang.srt.observability.metrics_collector import TokenizerMetricsCollector
        from sglang.srt.observability.req_time_stats import (
            APIServerReqTimeStats,
            SchedulerOutputTimeStats,
        )
        from sglang.srt.runtime_context import get_context, publish, reset_context
        from sglang.srt.server_args import ServerArgs

        # Use an isolated CollectorRegistry via DI class wrappers so default registry stays clean.
        reg = CollectorRegistry()
        class _RegCounter(Counter):
            def __init__(self, *args, **kwargs):
                kwargs["registry"] = reg
                super().__init__(*args, **kwargs)
        class _RegGauge(Gauge):
            def __init__(self, *args, **kwargs):
                kwargs["registry"] = reg
                super().__init__(*args, **kwargs)
        class _RegHistogram(Histogram):
            def __init__(self, *args, **kwargs):
                kwargs["registry"] = reg
                super().__init__(*args, **kwargs)

        orig = (
            TokenizerMetricsCollector._counter_cls,
            TokenizerMetricsCollector._gauge_cls,
            TokenizerMetricsCollector._histogram_cls,
        )
        publish(
            ServerArgs(
                model_path="dummy",
                enable_metrics=True,
                batch_notify_size=1,
                incremental_streaming_output=True,
                weight_version="wv1",
            ),
            role="tokenizer",
        )
        try:
            TokenizerMetricsCollector._counter_cls = _RegCounter
            TokenizerMetricsCollector._gauge_cls = _RegGauge
            TokenizerMetricsCollector._histogram_cls = _RegHistogram
            collector = TokenizerMetricsCollector(labels={"model_name": "muse"})
            # Force _histogram_cls=None path on collector after init to verify default-child caching.
            collector._histogram_cls = None
        finally:
            (
                TokenizerMetricsCollector._counter_cls,
                TokenizerMetricsCollector._gauge_cls,
                TokenizerMetricsCollector._histogram_cls,
            ) = orig

        try:
            tm = TokenizerManager.__new__(TokenizerManager)
            tm.server_args = ServerArgs(model_path="dummy", weight_version="wv1")
            tm._config_updates = []
            tm.disaggregation_mode = "decode"
            tm.enable_metrics = True
            tm.enable_priority_scheduling = False
            tm.enable_trace = False
            tm.enable_lora = False
            tm.speculative_algorithm = None
            tm.crash_dump_folder = ""
            tm.dump_requests_folder = ""
            tm.incremental_streaming_output = True
            tm.canary_info_hook = None
            tm.skip_tokenizer_init = False
            tm.grammar_backend = None
            tm.metrics_collector = collector
            tm.rid_to_state = {}

            for rid in ("r0", "r1"):
                obj = GenerateReqInput(text="hi", rid=rid, stream=True)
                tm.rid_to_state[rid] = ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=obj,
                    time_stats=APIServerReqTimeStats(created_time=1.0),
                )

            stats1 = RequestOutputStats(
                prompt_tokens=10,
                cached_tokens=0,
                cached_tokens_details=None,
                retraction_count=0,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=SchedulerOutputTimeStats(queue_time=0.25),
            )
            stats2 = RequestOutputStats(
                prompt_tokens=10,
                cached_tokens=0,
                cached_tokens_details=None,
                retraction_count=1,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=SchedulerOutputTimeStats(queue_time=0.75),
            )

            def _mk_batch(step_idx, stats_list):
                return BatchStrOutput(
                    rids=["r0", "r1"],
                    http_worker_ipcs=None,
                    finished_reasons=[None, None],
                    output_strs=["a", "b"],
                    output_ids_flat=array("q", [10 + step_idx, 20 + step_idx]),
                    output_ids_offsets=[0, 1, 2],
                    completion_tokens=[step_idx + 1, step_idx + 1],
                    reasoning_tokens=[0, 0],
                    request_stats=stats_list,
                    input_token_logprobs_val=None,
                    input_token_logprobs_idx=None,
                    output_token_logprobs_val=None,
                    output_token_logprobs_idx=None,
                    input_top_logprobs_val=None,
                    input_top_logprobs_idx=None,
                    output_top_logprobs_val=None,
                    output_top_logprobs_idx=None,
                    input_token_ids_logprobs_val=None,
                    input_token_ids_logprobs_idx=None,
                    output_token_ids_logprobs_val=None,
                    output_token_ids_logprobs_idx=None,
                    output_token_entropy_val=None,
                    output_token_sampling_mask=None,
                    output_hidden_states=None,
                    routed_experts=None,
                    indexer_topk=None,
                    placeholder_tokens_idx=None,
                    placeholder_tokens_val=None,
                    customized_info=None,
                )

            to_meta_calls = [0]
            orig_to_meta = SchedulerOutputTimeStats.to_meta_info

            def _counting_to_meta(self_stats):
                to_meta_calls[0] += 1
                return orig_to_meta(self_stats)

            with patch.object(SchedulerOutputTimeStats, "to_meta_info", _counting_to_meta):
                asyncio.run(tm._handle_batch_output(_mk_batch(0, [stats1, stats1])))
                asyncio.run(tm._handle_batch_output(_mk_batch(1, None)))
                asyncio.run(tm._handle_batch_output(_mk_batch(2, [stats2, None])))

            # 2 initial stats + 1 updated stats on r0 = 3 calls across 6 request-step rows.
            self.assertEqual(to_meta_calls[0], 3)
            self.assertEqual(tm.rid_to_state["r0"].out_list[-1]["meta_info"]["queue_time"], 0.75)
            self.assertEqual(tm.rid_to_state["r1"].out_list[-1]["meta_info"]["queue_time"], 0.25)
            self.assertIs(tm.rid_to_state["r0"].cached_metrics_labels, collector.labels)
            self.assertIsNotNone(collector._default_itl_hist_child)
            # ITL count: 2 intermediate steps * 2 requests = 4 observations.
            self.assertEqual(
                reg.get_sample_value("sglang:inter_token_latency_seconds_count", {"model_name": "muse"}),
                4.0,
            )
            # Extra custom label path falls back cleanly without mutating default labels.
            collector.observe_inter_token_latency({"model_name": "other"}, 0.05, 1)
            self.assertEqual(
                reg.get_sample_value("sglang:inter_token_latency_seconds_count", {"model_name": "other"}),
                1.0,
            )
        finally:
            reset_context()


class TestTpu1P1DWave52HostOpt(CustomTestCase):
    def test_stream_delta_only_avoids_on2_get_text_and_coalesces(self):
        import asyncio
        from array import array
        from sglang.srt.managers.io_struct import (
            BatchStrOutput,
            GenerateReqInput,
            RequestOutputStats,
        )
        from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
        from sglang.srt.observability.req_time_stats import (
            APIServerReqTimeStats,
            SchedulerOutputTimeStats,
        )
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        publish(
            ServerArgs(
                model_path="dummy",
                enable_metrics=False,
                batch_notify_size=16,
                incremental_streaming_output=False,
                weight_version="wv1",
            ),
            role="tokenizer",
        )
        try:
            tm = TokenizerManager.__new__(TokenizerManager)
            tm.server_args = ServerArgs(model_path="dummy")
            tm._config_updates = []
            tm.disaggregation_mode = "decode"
            tm.enable_metrics = False
            tm.enable_priority_scheduling = False
            tm.enable_trace = False
            tm.enable_lora = False
            tm.speculative_algorithm = None
            tm.crash_dump_folder = ""
            tm.dump_requests_folder = ""
            tm.incremental_streaming_output = False
            tm.canary_info_hook = None
            tm.skip_tokenizer_init = False
            tm.grammar_backend = None
            tm.rid_to_state = {}
            tm.request_logger = SimpleNamespace(log_finished_request=lambda *a, **kw: None)
            tm.request_metrics_exporter_manager = SimpleNamespace(exporter_enabled=lambda: False)

            obj = GenerateReqInput(text="hi", rid="r0", stream=True)
            obj._stream_delta_only = True
            state = ReqState(
                out_list=[],
                finished=False,
                event=asyncio.Event(),
                obj=obj,
                time_stats=APIServerReqTimeStats(created_time=1.0),
            )
            tm.rid_to_state["r0"] = state

            stats = RequestOutputStats(
                prompt_tokens=4,
                cached_tokens=0,
                cached_tokens_details=None,
                retraction_count=0,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=SchedulerOutputTimeStats(),
            )

            def _batch(tok_s, idx, fin):
                return BatchStrOutput(
                    rids=["r0"],
                    http_worker_ipcs=None,
                    finished_reasons=[{"type": "length"} if fin else None],
                    output_strs=[tok_s],
                    output_ids_flat=array("q", [10 + idx]),
                    output_ids_offsets=[0, 1],
                    completion_tokens=[idx + 1],
                    reasoning_tokens=[0],
                    request_stats=[stats] if idx == 0 else None,
                    input_token_logprobs_val=None,
                    input_token_logprobs_idx=None,
                    output_token_logprobs_val=None,
                    output_token_logprobs_idx=None,
                    input_top_logprobs_val=None,
                    input_top_logprobs_idx=None,
                    output_top_logprobs_val=None,
                    output_top_logprobs_idx=None,
                    input_token_ids_logprobs_val=None,
                    input_token_ids_logprobs_idx=None,
                    output_token_ids_logprobs_val=None,
                    output_token_ids_logprobs_idx=None,
                    output_token_entropy_val=None,
                    output_token_sampling_mask=None,
                    output_hidden_states=None,
                    routed_experts=None,
                    indexer_topk=None,
                    placeholder_tokens_idx=None,
                    placeholder_tokens_val=None,
                    customized_info=None,
                )

            get_text_calls = [0]
            orig_get_text = ReqState.get_text

            def _spy_get_text(self_s):
                get_text_calls[0] += 1
                return orig_get_text(self_s)

            async def _drive():
                gen = tm._stream_one_response(obj, state)
                # Step 0 + Step 1 queued before consumer wakes -> pop_delta_text coalesces!
                await tm._handle_batch_output(_batch("Hel", 0, False))
                await tm._handle_batch_output(_batch("lo", 1, False))
                c1 = await gen.__anext__()
                await tm._handle_batch_output(_batch("!", 2, True))
                c2 = await gen.__anext__()
                return c1, c2

            with patch.object(ReqState, "get_text", _spy_get_text):
                c1, c2 = asyncio.run(_drive())

            self.assertEqual(c1["delta_text"], "Hello")
            self.assertIsNone(c1["text"])
            self.assertEqual(c2["delta_text"], "!")
            self.assertEqual(c2["text"], "Hello!")
            self.assertEqual(get_text_calls[0], 1)
        finally:
            reset_context()

    def test_openai_completion_and_chat_stream_consume_delta_and_usage(self):
        import asyncio
        import json
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            CompletionRequest,
            StreamOptions,
        )
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        publish(
            ServerArgs(model_path="dummy", incremental_streaming_output=False),
            role="tokenizer",
        )
        try:
            # 1) OpenAIServingCompletion streaming with delta_text + deferred usage
            tm = SimpleNamespace()
            tm.create_abort_task = lambda _req: None
            seen_reqs = []

            async def fake_gen_comp(adapted, raw):
                seen_reqs.append(adapted)
                yield {
                    "text": None,
                    "delta_text": "foo",
                    "meta_info": {
                        "id": "cmpl-1",
                        "prompt_tokens": 5,
                        "completion_tokens": 1,
                        "reasoning_tokens": 0,
                        "cached_tokens": 0,
                        "finish_reason": None,
                    },
                }
                yield {
                    "text": "foo bar",
                    "delta_text": " bar",
                    "meta_info": {
                        "id": "cmpl-1",
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "reasoning_tokens": 0,
                        "cached_tokens": 1,
                        "finish_reason": {"type": "length"},
                    },
                }

            tm.generate_request = fake_gen_comp
            sc = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
            sc.tokenizer_manager = tm
            sc.template_manager = None

            req = CompletionRequest(
                model="Muse",
                prompt="hi",
                stream=True,
                stream_options=StreamOptions(include_usage=True),
            )
            adapted = GenerateReqInput(text="hi", rid="c1", stream=True)

            async def _collect_comp():
                resp = await sc._handle_streaming_request(adapted, req, None)
                return [c async for c in resp.body_iterator]

            comp_chunks = asyncio.run(_collect_comp())
            self.assertTrue(getattr(seen_reqs[0], "_stream_delta_only", False))
            payloads = [
                json.loads(c[len("data: ") :])
                for c in comp_chunks
                if c.startswith("data: {")
            ]
            self.assertEqual([p["choices"][0]["text"] for p in payloads[:-1]], ["foo", " bar"])
            self.assertEqual(payloads[-1]["usage"]["prompt_tokens"], 5)
            self.assertEqual(payloads[-1]["usage"]["completion_tokens"], 2)

            # 2) OpenAIServingChat streaming with delta_text + deferred usage
            chat_reqs = []

            async def fake_gen_chat(adapted_c, raw):
                chat_reqs.append(adapted_c)
                yield {
                    "text": None,
                    "delta_text": "Hi",
                    "meta_info": {
                        "id": "chat-1",
                        "prompt_tokens": 7,
                        "completion_tokens": 1,
                        "reasoning_tokens": 0,
                        "cached_tokens": 0,
                        "finish_reason": None,
                    },
                }
                yield {
                    "text": "Hi!",
                    "delta_text": "!",
                    "meta_info": {
                        "id": "chat-1",
                        "prompt_tokens": 7,
                        "completion_tokens": 2,
                        "reasoning_tokens": 0,
                        "cached_tokens": 2,
                        "finish_reason": {"type": "stop"},
                    },
                }

            tm.generate_request = fake_gen_chat
            sc_chat = OpenAIServingChat.__new__(OpenAIServingChat)
            sc_chat.tokenizer_manager = tm
            sc_chat.reasoning_parser = None
            sc_chat.tool_call_parser = None
            sc_chat.is_minimax_m3 = False
            sc_chat._encoding_adapter = None
            sc_chat._encoding_output = lambda: None

            creq = ChatCompletionRequest(
                model="Muse",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                stream_options=StreamOptions(include_usage=True),
            )
            creq._response_parser_grammar_start = None
            creq._response_parser_tool_grammar = False
            cadapted = GenerateReqInput(text="hi", rid="ch1", stream=True)

            async def _collect_chat():
                resp = await sc_chat._handle_streaming_request(cadapted, creq, None)
                return [c async for c in resp.body_iterator]

            chat_chunks = asyncio.run(_collect_chat())
            self.assertTrue(getattr(chat_reqs[0], "_stream_delta_only", False))
            cpayloads = [
                json.loads(c[len("data: ") :])
                for c in chat_chunks
                if c.startswith("data: {")
            ]
            contents = [
                p["choices"][0]["delta"].get("content")
                for p in cpayloads
                if p["choices"] and p["choices"][0]["delta"].get("content") is not None
            ]
            self.assertEqual(contents, ["", "Hi", "!"])
            self.assertEqual(cpayloads[-1]["usage"]["prompt_tokens"], 7)
            self.assertEqual(cpayloads[-1]["usage"]["completion_tokens"], 2)
        finally:
            reset_context()

    def test_batched_itl_accumulation_matches_unbatched_histogram(self):
        import asyncio
        from array import array
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
        from sglang.srt.managers.io_struct import (
            BatchStrOutput,
            GenerateReqInput,
            RequestOutputStats,
        )
        from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
        from sglang.srt.observability.metrics_collector import TokenizerMetricsCollector
        from sglang.srt.observability.req_time_stats import (
            APIServerReqTimeStats,
            SchedulerOutputTimeStats,
        )
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reg = CollectorRegistry()
        class _C(Counter):
            def __init__(self, *a, **kw):
                kw["registry"] = reg
                super().__init__(*a, **kw)
        class _G(Gauge):
            def __init__(self, *a, **kw):
                kw["registry"] = reg
                super().__init__(*a, **kw)
        class _H(Histogram):
            def __init__(self, *a, **kw):
                kw["registry"] = reg
                super().__init__(*a, **kw)

        orig = (
            TokenizerMetricsCollector._counter_cls,
            TokenizerMetricsCollector._gauge_cls,
            TokenizerMetricsCollector._histogram_cls,
        )
        publish(
            ServerArgs(
                model_path="dummy",
                enable_metrics=True,
                batch_notify_size=16,
                incremental_streaming_output=False,
                weight_version="wv1",
            ),
            role="tokenizer",
        )
        try:
            TokenizerMetricsCollector._counter_cls = _C
            TokenizerMetricsCollector._gauge_cls = _G
            TokenizerMetricsCollector._histogram_cls = _H
            collector = TokenizerMetricsCollector(labels={"model_name": "muse"})
            collector._histogram_cls = None
        finally:
            (
                TokenizerMetricsCollector._counter_cls,
                TokenizerMetricsCollector._gauge_cls,
                TokenizerMetricsCollector._histogram_cls,
            ) = orig

        try:
            tm = TokenizerManager.__new__(TokenizerManager)
            tm.server_args = ServerArgs(model_path="dummy")
            tm._config_updates = []
            tm.disaggregation_mode = "decode"
            tm.enable_metrics = True
            tm.enable_priority_scheduling = False
            tm.enable_trace = False
            tm.enable_lora = False
            tm.speculative_algorithm = None
            tm.crash_dump_folder = ""
            tm.dump_requests_folder = ""
            tm.incremental_streaming_output = False
            tm.canary_info_hook = None
            tm.skip_tokenizer_init = False
            tm.grammar_backend = None
            tm.metrics_collector = collector
            tm.rid_to_state = {}

            for rid in ("m0", "m1", "m2"):
                tm.rid_to_state[rid] = ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=GenerateReqInput(text="hi", rid=rid, stream=True),
                    time_stats=APIServerReqTimeStats(created_time=1.0),
                )

            stats = RequestOutputStats(
                prompt_tokens=8,
                cached_tokens=0,
                cached_tokens_details=None,
                retraction_count=0,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=SchedulerOutputTimeStats(),
            )

            def _mk(step):
                return BatchStrOutput(
                    rids=["m0", "m1", "m2"],
                    http_worker_ipcs=None,
                    finished_reasons=[None, None, None],
                    output_strs=["x", "y", "z"],
                    output_ids_flat=array("q", [1 + step, 2 + step, 3 + step]),
                    output_ids_offsets=[0, 1, 2, 3],
                    completion_tokens=[step + 1, step + 1, step + 1],
                    reasoning_tokens=[0, 0, 0],
                    request_stats=[stats, stats, stats] if step == 0 else None,
                    input_token_logprobs_val=None,
                    input_token_logprobs_idx=None,
                    output_token_logprobs_val=None,
                    output_token_logprobs_idx=None,
                    input_top_logprobs_val=None,
                    input_top_logprobs_idx=None,
                    output_top_logprobs_val=None,
                    output_top_logprobs_idx=None,
                    input_token_ids_logprobs_val=None,
                    input_token_ids_logprobs_idx=None,
                    output_token_ids_logprobs_val=None,
                    output_token_ids_logprobs_idx=None,
                    output_token_entropy_val=None,
                    output_token_sampling_mask=None,
                    output_hidden_states=None,
                    routed_experts=None,
                    indexer_topk=None,
                    placeholder_tokens_idx=None,
                    placeholder_tokens_val=None,
                    customized_info=None,
                )

            asyncio.run(tm._handle_batch_output(_mk(0)))
            asyncio.run(tm._handle_batch_output(_mk(1)))
            asyncio.run(tm._handle_batch_output(_mk(2)))
            self.assertEqual(
                reg.get_sample_value("sglang:inter_token_latency_seconds_count", {"model_name": "muse"}),
                6.0,
            )
            self.assertGreater(
                reg.get_sample_value("sglang:inter_token_latency_seconds_sum", {"model_name": "muse"}),
                0.0,
            )
        finally:
            reset_context()


class TestTpu1P1DWave53HostOpt(CustomTestCase):
    def test_tokenized_req_omits_dead_input_text_except_epd_or_mm(self):
        import array
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.managers import tokenizer_manager as tm_mod
        from sglang.srt.managers.io_struct import (
            EmbeddingReqInput,
            GenerateReqInput,
            TokenizedEmbeddingReqInput,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.runtime_context import get_disagg, reset_context
        from sglang.srt.sampling.sampling_params import SamplingParams

        reset_context()
        try:
            tm = TokenizerManager.__new__(TokenizerManager)
            tm.preferred_sampling_params = None
            tm.sampling_params_class = SamplingParams
            tm.tokenized_generate_req_type = TokenizedGenerateReqInput
            tm.tokenizer = SimpleNamespace(eos_token_id=1)
            tm.model_config = SimpleNamespace(vocab_size=32000, hidden_size=128)
            tm.rid_to_state = {}

            prompt = "A" * 4096
            ids = array.array("q", [10, 11, 12, 13])

            disagg = SimpleNamespace(
                language_only=False,
                encoder_transfer_backend="auto",
                disaggregation_transfer_backend="mooncake",
            )
            with (
                patch.object(tm_mod, "_validate_watermark_request"),
                patch.object(tm_mod, "get_disagg", return_value=disagg),
                patch.object(
                    tm_mod,
                    "get_context",
                    return_value=SimpleNamespace(
                        is_config_namespace_published=lambda _n: True
                    ),
                ),
            ):
                gen_obj = GenerateReqInput(text=prompt, rid="r-gen")
                gen_obj.normalize_batch_and_arguments()
                tm.rid_to_state["r-gen"] = ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=gen_obj,
                    time_stats=APIServerReqTimeStats(created_time=1.0),
                )
                tok_gen = tm._create_tokenized_object(gen_obj, prompt, ids)
                self.assertEqual(tok_gen.input_text, "")
                self.assertEqual(list(tok_gen.input_ids), [10, 11, 12, 13])
                self.assertEqual(tm.rid_to_state["r-gen"].obj.text, prompt)

                emb_obj = EmbeddingReqInput(text=prompt, rid="r-emb")
                emb_obj.normalize_batch_and_arguments()
                tm.rid_to_state["r-emb"] = ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=emb_obj,
                    time_stats=APIServerReqTimeStats(created_time=1.0),
                )
                tok_emb = tm._create_tokenized_object(emb_obj, prompt, ids)
                self.assertEqual(tok_emb.input_text, "")
                self.assertEqual(tm.rid_to_state["r-emb"].obj.text, prompt)

                # Multimodal payloads and EPD zmq_to_scheduler/mooncake preserve input_text.
                tok_mm = tm._create_tokenized_object(gen_obj, prompt, ids, mm_inputs="mm")
                self.assertEqual(tok_mm.input_text, prompt)

                disagg.language_only = True
                disagg.encoder_transfer_backend = "zmq_to_scheduler"
                tok_epd = tm._create_tokenized_object(gen_obj, prompt, ids)
                self.assertEqual(tok_epd.input_text, prompt)
        finally:
            reset_context()

    def test_request_receiver_direct_shm_pack_and_16mb_cap(self):
        import pickle
        from types import SimpleNamespace
        from unittest.mock import patch
        import zmq
        from sglang.srt.managers.scheduler_components import (
            request_receiver,
            shm_tag_exchange,
        )

        self.assertEqual(
            shm_tag_exchange._PAYLOAD_SHM_SLOT_CAPS,
            (16 * 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024),
        )

        cap = 1024
        buf = bytearray(2 * cap)
        f0 = pickle.dumps({"rid": "a", "n": 1}, protocol=pickle.HIGHEST_PROTOCOL)
        f1 = pickle.dumps({"rid": "b", "n": 2}, protocol=pickle.HIGHEST_PROTOCOL)

        class FakeExchange:
            supports_payload_shm = True
            supports_hier_payload_shm = False
            seq = 0
            _payload_slot_bytes = cap
            _payload_mv = memoryview(buf)

            def _ensure_payload_shm_sender(self):
                return True

            def allgather_leader_value(self, val):
                self.seq += 1
                self.published_hdr = val
                return val

        ex = FakeExchange()
        ctx = zmq.Context()
        send_sock = ctx.socket(zmq.PAIR)
        recv_sock = ctx.socket(zmq.PAIR)
        try:
            recv_sock.bind("inproc://w31-shm-direct-pack")
            send_sock.connect("inproc://w31-shm-direct-pack")
            send_sock.send(f0)
            send_sock.send(f1)

            tp_group = SimpleNamespace(cpu_group=object(), rank=0, ranks=[0, 1])
            parallel = SimpleNamespace(
                pp_rank=0, attn_dp_enabled=False, tp_size=2, tp_group=tp_group
            )
            rr = request_receiver.SchedulerRequestReceiver(
                recv_from_tokenizer=recv_sock,
                recv_from_rpc=None,
                recv_skipper=None,
                input_blocker=None,
                mm_receiver=None,
                server_args=None,
                model_config=SimpleNamespace(is_multimodal=False),
                max_recv_per_poll=-1,
                request_retirer=None,
                get_last_batch=lambda: None,
                rust_server_mode=False,
            )
            with (
                patch.object(request_receiver, "get_shm_exchange", return_value=ex),
                patch.object(
                    request_receiver,
                    "_pack_raw_frames",
                    side_effect=AssertionError("should pack directly"),
                ),
            ):
                out = rr._try_shm_recv_and_broadcast(None, parallel=parallel)
            self.assertEqual(out, [{"rid": "a", "n": 1}, {"rid": "b", "n": 2}])
            self.assertEqual(ex.seq, 1)
            size = ex.published_hdr & (shm_tag_exchange._PAYLOAD_SHM_FLAG - 1)
            decoded = request_receiver._unpack_and_decode_raw_frames(
                ex._payload_mv[cap : cap + size]
            )
            self.assertEqual(decoded, out)
        finally:
            send_sock.close(linger=0)
            recv_sock.close(linger=0)
            ctx.term()

    def test_unified_tpu_bounded_prefill_yield_and_swa_pressure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler import Scheduler

        def _mk_sched(*, free_swa: int, evict_swa: int = 0, size_swa: int = 1000):
            s = Scheduler.__new__(Scheduler)
            s.prefill_decode_interval = 0
            s._prefill_decode_interval_remaining = 0
            s._tpu_consecutive_prefill_steps = 0
            s.prefill_decode_interval_min_bs = 0
            s.require_mlp_sync = False
            s.disaggregation_mode = DisaggregationMode.NULL
            s.is_generation = True
            s.dllm_config = None
            s.enable_hisparse = False
            s.is_hybrid_swa = True
            s.token_to_kv_pool_allocator = SimpleNamespace(
                swa_req_ring=False,
                size_swa=size_swa,
                swa_available_size=lambda: free_swa,
                window_pool_names=lambda: ("window_2047",),
            )
            s.tree_cache = SimpleNamespace(
                supports_prefix_sharing=lambda: True,
                window_evictable_size=lambda _n: evict_swa,
            )
            s._reqs_finishing_inflight = lambda _rb: []
            return s

        ext_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
        dec_batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False))
        rb_active = SimpleNamespace(
            batch_size=lambda: 8, is_empty=lambda: False, is_prefill_only=False
        )
        rb_empty = SimpleNamespace(
            batch_size=lambda: 0, is_empty=lambda: True, is_prefill_only=False
        )

        with patch("sglang.srt.managers.scheduler.current_platform.is_tpu", return_value=True):
            # Normal SWA headroom (>=7%): bounds consecutive prefills to 8.
            s = _mk_sched(free_swa=300)
            for _ in range(7):
                s._arm_prefill_decode_interval(ext_batch)
                self.assertFalse(s._should_defer_prefill(rb_active))
            s._arm_prefill_decode_interval(ext_batch)
            self.assertTrue(s._should_defer_prefill(rb_active))
            self.assertEqual(s._tpu_consecutive_prefill_steps, 0)
            # Empty running_batch never yields.
            for _ in range(10):
                s._arm_prefill_decode_interval(ext_batch)
                self.assertFalse(s._should_defer_prefill(rb_empty))
            self.assertEqual(s._tpu_consecutive_prefill_steps, 0)

            # Pressured SWA (<7% free + evictable): yields after 1 prefill step.
            s_press = _mk_sched(free_swa=30, evict_swa=30, size_swa=1000)
            s_press._arm_prefill_decode_interval(ext_batch)
            self.assertTrue(s_press._should_defer_prefill(rb_active))
            s_press._arm_prefill_decode_interval(dec_batch)
            self.assertEqual(s_press._tpu_consecutive_prefill_steps, 0)

            # Guard: if all running requests are finishing inflight, do not yield.
            s._reqs_finishing_inflight = lambda _rb: [1] * 8
            s._tpu_consecutive_prefill_steps = 9
            self.assertFalse(s._should_defer_prefill(rb_active))


class TestTpu1P1DWave54HostOpt(CustomTestCase):
    def test_leader_link_raw_send_and_recv_into_memoryview(self):
        import socket
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
            _LeaderLink,
        )

        s_a, s_b = socket.socketpair()
        try:
            s_a.settimeout(5.0)
            s_b.settimeout(5.0)
            link_a = object.__new__(_LeaderLink)
            link_a.sock = s_a
            link_a.default_timeout_s = 5.0
            link_b = object.__new__(_LeaderLink)
            link_b.sock = s_b
            link_b.default_timeout_s = 5.0

            payload = bytes((i * 17) & 0xFF for i in range(131077))
            src_buf = bytearray(payload)
            dst_buf = bytearray(len(payload) + 16)
            dst_mv = memoryview(dst_buf)[8 : 8 + len(payload)]

            import threading

            err = []

            def _sender():
                try:
                    link_a.send_raw(memoryview(src_buf))
                except Exception as exc:
                    err.append(exc)

            t = threading.Thread(target=_sender)
            t.start()
            link_b.recv_raw_into(dst_mv, timeout_s=5.0)
            t.join(timeout=5.0)
            self.assertEqual(err, [])
            self.assertEqual(bytes(dst_mv), payload)
            # Subsequent swap still aligns on framing.
            def _swap_peer():
                got = link_a.swap(b"pong")
                assert got == b"ping"

            t2 = threading.Thread(target=_swap_peer)
            t2.start()
            self.assertEqual(link_b.swap(b"ping"), b"pong")
            t2.join(timeout=5.0)
        finally:
            s_a.close()
            s_b.close()

    def test_hier_tag_exchange_direct_shm_and_leader_link_broadcast(self):
        import pickle
        import socket
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        import torch.distributed as dist
        import zmq
        with TemporaryDirectory() as tmpdir:
            init_file = str(Path(tmpdir) / "hier_gloo_init")
            ctx = torch.multiprocessing.get_context("spawn")
            q = ctx.Queue()
            torch.multiprocessing.spawn(
                _run_w32_hier_broadcast_worker,
                args=(init_file, q),
                nprocs=4,
                join=True,
            )
            results = [q.get(timeout=30) for _ in range(4)]
            self.assertEqual(sorted(r[0] for r in results), [0, 1, 2, 3])
            for rank, got_list in results:
                self.assertEqual(got_list, results[0][1], f"rank {rank} mismatch")


def _run_w32_hier_broadcast_worker(rank: int, init_file: str, out_q):
    import gc
    import pickle
    import socket
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    import zmq
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler_components import request_receiver
    from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
        HierTagExchange,
    )

    host_name = "host-a" if rank < 2 else "host-b"
    dist.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=4,
    )
    world = dist.group.WORLD
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.override(True),
            patch.object(socket, "gethostname", return_value=host_name),
            patch(
                "sglang.srt.utils.network.get_local_ip_auto",
                return_value="127.0.0.1",
            ),
        ):
            ex = HierTagExchange(world, "w32h")
        assert ex.link is not None or not ex.is_leader
        ex.local.timeout_s = 30.0
        ex.full.timeout_s = 30.0
        if ex.link is not None:
            ex.link.default_timeout_s = 30.0

        tp_group = SimpleNamespace(cpu_group=world, rank=rank, ranks=[0, 1, 2, 3])
        parallel = SimpleNamespace(
            pp_rank=0, attn_dp_enabled=False, tp_size=4, tp_group=tp_group
        )
        observed = []

        send_sock = recv_sock = zctx = None
        if rank == 0:
            zctx = zmq.Context()
            recv_sock = zctx.socket(zmq.PAIR)
            send_sock = zctx.socket(zmq.PAIR)
            recv_sock.bind("inproc://w32-hier-test")
            send_sock.connect("inproc://w32-hier-test")

        rr = request_receiver.SchedulerRequestReceiver(
            recv_from_tokenizer=recv_sock,
            recv_from_rpc=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            server_args=None,
            model_config=SimpleNamespace(is_multimodal=False),
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )

        # Guard: Gloo broadcast must NOT run on ex.leaders for normal <=16 MiB payloads.
        orig_bcast = dist.broadcast

        def _checked_bcast(tensor, src=0, group=None, *a, **kw):
            if group is ex.leaders:
                raise AssertionError("ex.leaders Gloo broadcast used unexpectedly")
            return orig_bcast(tensor, src=src, group=group, *a, **kw)

        with (
            patch.object(request_receiver, "node_fanout_enabled", return_value=True),
            patch.object(request_receiver, "get_shm_exchange", return_value=ex),
            patch.object(dist, "broadcast", side_effect=_checked_bcast),
        ):
            # Round 1: empty recv -> [].
            observed.append(rr._try_shm_recv_and_broadcast(None, parallel=parallel))

            # Round 2: direct ZMQ raw-frame fast path (multi-frame).
            reqs2 = [
                {"rid": "h1", "ids": list(range(500))},
                {"rid": "h2", "ids": list(range(300))},
            ]
            if rank == 0:
                for item in reqs2:
                    send_sock.send(pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL))
            observed.append(rr._try_shm_recv_and_broadcast(None, parallel=parallel))

            # Round 3: second slot parity round via _broadcast_via_exchange.
            reqs3 = [{"rid": "h3", "buf": "z" * 4096}]
            observed.append(
                request_receiver._broadcast_via_exchange(
                    reqs3 if rank == 0 else None, exchange=ex, tp_group=tp_group
                )
            )

            # Round 4: heterogeneous Host-1 local Gloo fallback (host 1 slot cap < size).
            if ex.host == 1 and ex.is_leader:
                ex.local._payload_slot_bytes = 64
            reqs4 = [{"rid": "h4", "buf": "q" * 2048}]
            observed.append(
                request_receiver._broadcast_via_exchange(
                    reqs4 if rank == 0 else None, exchange=ex, tp_group=tp_group
                )
            )

        dist.barrier()
        if send_sock is not None:
            send_sock.close(linger=0)
            recv_sock.close(linger=0)
            zctx.term()
        gc.collect()
        for sub in (ex.local, ex.full):
            sub.close()
        if ex.link is not None:
            ex.link.sock.close()
        out_q.put((rank, observed))
    finally:
        dist.destroy_process_group()


class TestTpu1P1DWave55HostOpt(unittest.TestCase):
    def test_validate_input_ids_in_vocab_fast_paths_and_error_parity(self):
        from array import array
        from types import SimpleNamespace
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        tm = object.__new__(TokenizerManager)
        tm.model_config = SimpleNamespace(vocab_size=32000)

        # 1. ServingChat/tokenizer-produced ids skip the vocab scan altogether.
        tok_obj = GenerateReqInput(input_ids=[-99, 999999] * 600)
        tok_obj._input_ids_from_tokenizer = True
        tm._validate_input_ids_in_vocab(tok_obj)

        # 2. Valid long array('q') passes via zero-copy NumPy fast path; valid list[int] passes.
        arr_ok = array("q", [1, 2, 31999] * 400)
        tm._validate_input_ids_in_vocab(GenerateReqInput(input_ids=arr_ok))
        list_ok = [0, 123, 31999] * 400
        tm._validate_input_ids_in_vocab(GenerateReqInput(input_ids=list_ok))

        # 3. Out-of-range array('q') and list[int] preserve exact ValueError message.
        with self.assertRaisesRegex(ValueError, "out-of-vocabulary token id -1"):
            tm._validate_input_ids_in_vocab(
                GenerateReqInput(input_ids=array("q", [1] * 1200 + [-1]))
            )
        with self.assertRaisesRegex(ValueError, "out-of-vocabulary token id 32000"):
            tm._validate_input_ids_in_vocab(
                GenerateReqInput(input_ids=[1] * 1200 + [32000])
            )

        # 4. Mixed floats / bools in list fall back to exact type rejection.
        with self.assertRaisesRegex(ValueError, "input_ids must be integers"):
            tm._validate_input_ids_in_vocab(
                GenerateReqInput(input_ids=[1] * 1200 + [2.5])
            )
        with self.assertRaisesRegex(ValueError, "input_ids must be integers"):
            tm._validate_input_ids_in_vocab(
                GenerateReqInput(input_ids=[1] * 1200 + [True])
            )

    def test_serving_chat_convert_marks_tokenizer_ids_and_packs_long_array_off_loop(self):
        from array import array
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.entrypoints.openai.serving_chat import (
            MessageProcessingResult,
            OpenAIServingChat,
        )

        chat = object.__new__(OpenAIServingChat)
        chat.reasoning_parser = None
        chat.template_manager = SimpleNamespace(reasoning_config=None)
        chat.is_gpt_oss = False
        chat.tokenizer_manager = SimpleNamespace(
            model_config=SimpleNamespace(is_multimodal=False)
        )
        chat._encoding_adapter = None
        chat.default_sampling_params = {}
        chat._resolve_lora_path = lambda model, lora_path: lora_path
        chat.extract_custom_labels = lambda raw: None
        chat.extract_routed_dp_rank_from_header = lambda raw, r: r
        chat.extract_session_id = lambda req, raw: None
        chat.extract_routing_key = lambda raw: None
        chat._should_return_input_ids = lambda req: False
        chat._can_reuse_text_only_prompt_ids = lambda pm, is_mm: True

        short_ids = [1, 2, 3, 4]
        long_ids = list(range(5000))

        def _fake_process(req, is_mm):
            msg0 = req.messages[0]
            content = msg0["content"] if isinstance(msg0, dict) else msg0.content
            ids = req.input_ids if req.input_ids is not None else (
                long_ids if content == "long" else short_ids
            )
            return MessageProcessingResult(
                prompt="hi",
                prompt_ids=list(ids),
                image_data=None,
                video_data=None,
                audio_data=None,
                modalities=[],
                stop=[],
            )

        chat._process_messages = _fake_process

        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get",
            return_value=False,
        ):
            req_short = ChatCompletionRequest(
                model="m", messages=[{"role": "user", "content": "short"}]
            )
            adapted_short, _ = chat._convert_to_internal_request(req_short)
            self.assertIsInstance(adapted_short.input_ids, list)
            self.assertEqual(adapted_short.input_ids, short_ids)
            self.assertTrue(getattr(adapted_short, "_input_ids_from_tokenizer", False))

            req_long = ChatCompletionRequest(
                model="m", messages=[{"role": "user", "content": "long"}]
            )
            adapted_long, _ = chat._convert_to_internal_request(req_long)
            self.assertIsInstance(adapted_long.input_ids, array)
            self.assertEqual(adapted_long.input_ids.typecode, "q")
            self.assertEqual(len(adapted_long.input_ids), 5000)
            self.assertTrue(getattr(adapted_long, "_input_ids_from_tokenizer", False))
            adapted_long.normalize_batch_and_arguments()
            self.assertTrue(adapted_long.is_single)

            # Client-supplied input_ids must NOT bypass vocab validation.
            req_client = ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "short"}],
                input_ids=[1, 2, 999999],
            )
            adapted_client, _ = chat._convert_to_internal_request(req_client)
            self.assertFalse(getattr(adapted_client, "_input_ids_from_tokenizer", False))


class TestTpu1P1DWave36HostOpt(CustomTestCase):
    def test_decode_publish_pending_metadata_uses_batched_raiden_poll(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import torch.distributed as dist
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.disaggregation.decode import DecodeTransferQueue

        events = []

        class _FakeMgr:
            def batched_poll(self):
                class _Ctx:
                    def __enter__(_s):
                        events.append("enter")

                    def __exit__(_s, *a):
                        events.append("exit")

                return _Ctx()

        class _FakeReceiver:
            def poll(self):
                events.append("poll")
                return 2  # KVPoll.WaitingForInput (not Failed)

            def send_metadata(self, *args, **kwargs):
                events.append(("send_metadata", args, kwargs))

        class _FakeQueue:
            def __init__(self, items):
                self._items = items

            def __bool__(self):
                return bool(self._items)

            def items(self):
                return list(self._items)

        mgr = _FakeMgr()
        # 1. No pending_metadata -> must skip batched_poll to avoid double-draining.
        q_empty = SimpleNamespace(
            kv_manager=mgr,
            gloo_group=object(),
            queue=_FakeQueue(
                [SimpleNamespace(pending_metadata=None, kv_receiver=_FakeReceiver())]
            ),
            scheduler=SimpleNamespace(),
        )
        DecodeTransferQueue.publish_pending_metadata(q_empty)
        self.assertEqual(events, [])

        # 2. Pending metadata present -> enters batched_poll once for all poll()s.
        req_ready = SimpleNamespace(
            pending_metadata=(SimpleNamespace(query=lambda: True), ("a",), {"k": 1}),
            pending_receive=None,
            is_rebootstrap=False,
            kv_receiver=_FakeReceiver(),
        )
        req_wait = SimpleNamespace(
            pending_metadata=(SimpleNamespace(query=lambda: False), ("b",), {}),
            pending_receive=None,
            is_rebootstrap=False,
            kv_receiver=_FakeReceiver(),
        )
        q_pending = SimpleNamespace(
            kv_manager=mgr,
            gloo_group=object(),
            queue=_FakeQueue([req_ready, req_wait]),
            scheduler=SimpleNamespace(),
        )
        with patch.object(
            decode_mod, "all_reduce_flags", return_value=[1, 0]
        ) as mock_ar:
            DecodeTransferQueue.publish_pending_metadata(q_pending)
        self.assertEqual(
            events,
            ["enter", "poll", "poll", "exit", ("send_metadata", ("a",), {"k": 1})],
        )
        mock_ar.assert_called_once()
        self.assertEqual(mock_ar.call_args.kwargs["op"], dist.ReduceOp.MIN)


class TestTpu1P1DWave51TransferQueueCap(CustomTestCase):
    def _make_queue(self, *, inflight=0, pending_count=0, pp_size=1, hisparse=False):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.managers.req_types import FINISH_ABORT

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.pp_size = pp_size
        pq.gloo_group = object()
        pq.queue_lock = None
        pq.transfer_queue = SimpleNamespace(
            queue=[SimpleNamespace(host_staged=False) for _ in range(inflight)]
        )
        pq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: 64, alloc=lambda: 0
        )
        pq.req_to_token_pool = SimpleNamespace(available_size=lambda: 64)
        pq.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=512,
            pools_share_memory=False,
            state=None,
        )
        pq.tree_cache = SimpleNamespace()
        pq.draft_kv_ring = None
        pq.scheduler = SimpleNamespace(
            enable_priority_scheduling=False,
            enable_hisparse=hisparse,
            enable_lora=False,
            enable_decode_hicache=False,
            running_batch=SimpleNamespace(reqs=[]),
            waiting_queue=[],
            output_streamer=SimpleNamespace(stream_output=lambda *a, **k: None),
            request_retirer=SimpleNamespace(
                release=lambda req, checkpoint=False: pq.queue[:]
                and pq.queue.__setitem__(
                    slice(None), [d for d in pq.queue if d.req is not req]
                )
            ),
        )
        pq.retracted_queue = []
        pq._resolve_pending_reqs = lambda: None
        pq._update_handshake_waiters = lambda *a, **k: None
        pq._uses_swa_tail_prealloc = lambda: False
        pq._uses_swa_reservation = lambda: False
        pq._allocatable_token_budgets = lambda **k: 10_000_000
        pq._hicache_pending_restore_tokens = lambda: 0
        pq._required_alloc_tokens = lambda fill_len, prefix_len=0: fill_len - prefix_len
        pq._required_admission_tokens = lambda req, alloc, plen, ret: alloc + 512
        pq._prealloc_demand = lambda req, tokens, **k: SimpleNamespace(tokens=tokens)
        pq._prealloc_reservation_fits = lambda demand, **k: True
        pq._release_cap_anchor = lambda: False
        pq._pre_alloc = lambda *a, **k: None
        pq._publish_destination = lambda **k: None
        pq._defer_publish = False
        pq._storage = lambda: None
        pq.note_destinations_queued = lambda n: None

        class _List(list):
            def items(self):
                return list(self)

            def remove(self, item):
                super().remove(item)

        reqs = _List(
            SimpleNamespace(
                req=SimpleNamespace(
                    rid=f"r{i}",
                    finished_reason=None,
                    origin_input_ids=[1] * 256,
                    output_ids=[],
                    sampling_params=SimpleNamespace(max_new_tokens=16),
                    return_logprob=False,
                    kv=SimpleNamespace(
                        req_pool_idx=i, protect_prefix=lambda *a, **k: None
                    ),
                ),
                waiting_for_input=True,
                is_rebootstrap=False,
                kv_receiver=SimpleNamespace(clear=lambda: None, abort=lambda: None),
            )
            for i in range(pending_count)
        )
        pq.queue = reqs
        pq._FINISH_ABORT = FINISH_ABORT
        return pq

    def test_headroom_guards_and_default_off(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.environ import envs

        pq = self._make_queue(inflight=2)
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_allocation_policy="early",
                ),
            ),
        ):
            # Default 0 disables the cap cleanly.
            with envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(0):
                self.assertIsNone(pq._transfer_queue_headroom())
            with envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(5):
                self.assertEqual(pq._transfer_queue_headroom(), 3)
            with envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(1):
                self.assertEqual(pq._transfer_queue_headroom(), 0)
                pq.pp_size = 2
                self.assertIsNone(pq._transfer_queue_headroom())
                pq.pp_size = 1
                pq.scheduler.enable_hisparse = True
                self.assertIsNone(pq._transfer_queue_headroom())
                pq.scheduler.enable_hisparse = False

        # Non-TPU never enables the cap.
        with (
            patch.object(decode_mod, "_is_tpu", False),
            envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(5),
        ):
            self.assertIsNone(pq._transfer_queue_headroom())

    def test_move_preallocated_respects_transfer_cap_and_cleans_aborted(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.environ import envs
        from sglang.srt.managers.req_types import FINISH_ABORT

        pq = self._make_queue(inflight=1, pending_count=4)
        aborted = SimpleNamespace(
            req=SimpleNamespace(
                rid="aborted",
                finished_reason=FINISH_ABORT("cancelled"),
                return_logprob=False,
            ),
            waiting_for_input=True,
            kv_receiver=SimpleNamespace(clear=lambda: None),
        )
        pq.queue.insert(0, aborted)

        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_allocation_policy="early",
                    disaggregation_decode_enable_radix_cache=False,
                ),
            ),
            patch.object(
                decode_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=True),
            ),
            patch.object(
                decode_mod,
                "move",
                side_effect=lambda reqs, dst: (
                    [pq.queue.remove(r) for r in reqs],
                    dst.extend(reqs),
                ),
            ),
            patch.object(decode_mod, "ensure_mamba_capacity", return_value=True) as mock_mamba,
            envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(2),
        ):
            admitted, failed = pq.move_preallocated(pq.transfer_queue.queue)
            self.assertEqual([r.req.rid for r in failed], ["aborted"])
            self.assertEqual([r.req.rid for r in admitted], ["r0"])
            self.assertEqual(len(pq.transfer_queue.queue), 2)
            self.assertEqual([r.req.rid for r in pq.queue], ["r1", "r2", "r3"])
            # Loop broke before calling Mamba check on r1.
            self.assertEqual(mock_mamba.call_count, 1)

            # Second pass when already at cap: must return ([], []) without running budgets.
            pq._allocatable_token_budgets = MagicMock(
                side_effect=AssertionError("budget scan must not run at cap")
            )
            admitted2, failed2 = pq.move_preallocated(pq.transfer_queue.queue)
            self.assertEqual(admitted2, [])
            self.assertEqual(failed2, [])

    def test_can_preallocate_unheld_checks_transfer_cap_before_early_return(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.environ import envs

        pq = self._make_queue(inflight=2, pending_count=2)
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_enable_radix_cache=False,
                    disaggregation_decode_allocation_policy="early",
                ),
            ),
            envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(2),
        ):
            # Even with held_f=0, held_s=0 and no radix cache, full transfer_queue returns False.
            self.assertFalse(pq.can_preallocate_unheld(4, (4096, 0), (4096, 0)))

        # With headroom=1 and radix cache, second request exceeding unheld does not block
        # because max_admit is clamped to transfer_avail=1.
        pq_radix = self._make_queue(inflight=1, pending_count=2)
        pq_radix.queue[1].req.origin_input_ids = [1] * 2048
        with (
            patch.object(decode_mod, "_is_tpu", True),
            patch.object(
                decode_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_host_receive_threshold=1.0,
                    disaggregation_decode_enable_radix_cache=True,
                    disaggregation_decode_allocation_policy="early",
                ),
            ),
            envs.SGLANG_TPU_DISAGG_DECODE_MAX_TRANSFER_REQUESTS.override(2),
        ):
            self.assertTrue(pq_radix.can_preallocate_unheld(4, (512, 0), (512, 0)))


class TestWave53PreallocRowSafePageTableCache(unittest.TestCase):
    def test_wave53_write_req_to_token_table_large_prefix_over_65536(self):
        from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
        from sglang.srt.mem_cache.memory_pool import write_req_to_token_table

        pool = DecodeReqToTokenPool(
            size=4,
            max_context_len=140000,
            device="tpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        r2t = pool.req_to_token
        self.assertEqual(r2t.device.type, "cpu")
        self.assertEqual(getattr(r2t, "_tpu_full_invalidate_ver", -1), 0)

        vals = torch.arange(131072, dtype=torch.int32) + 1024
        write_req_to_token_table(pool, (1, slice(0, 131072)), vals)
        self.assertEqual(getattr(r2t, "_tpu_full_invalidate_ver", -1), 0)
        ver = getattr(r2t, "_tpu_page_table_version", 0)
        self.assertGreater(ver, 0)
        self.assertEqual(int(r2t._tpu_row_versions[1]), ver)
        self.assertTrue(torch.equal(r2t[1, :131072], vals))

    def test_wave53_host_prealloc_row_safe_bump(self):
        import sglang.srt.disaggregation.decode as decode_mod
        from sglang.srt.disaggregation.decode import (
            DecodePreallocQueue,
            DecodeReqToTokenPool,
        )
        from sglang.srt.mem_cache.memory_pool import bump_row_safe_page_table_version

        pool = DecodeReqToTokenPool(
            size=4,
            max_context_len=4096,
            device="tpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        r2t = pool.req_to_token
        self.assertEqual(getattr(r2t, "_tpu_full_invalidate_ver", -1), 0)

        pq = object.__new__(DecodePreallocQueue)
        pq.req_to_token_pool = pool
        pq.token_to_kv_pool_allocator = SimpleNamespace(page_size=512, device="cpu")
        pq._host_staged_admission_stats = SimpleNamespace(
            storage=SimpleNamespace(acquire=lambda rs: [2]),
            uses_swa_tail=False,
            last_window_tails=None,
            is_swa_ring=False,
            count_from_zero=False,
            decode_radix_enabled=False,
        )
        pq._uses_swa_tail_prealloc = lambda: False
        pq._required_alloc_tokens = lambda fill_len, prefix_len: fill_len - prefix_len
        pq._alloc_for_decode_prealloc = (
            lambda *a, **kw: r2t[2, :1024]
        )
        pq.tree_cache = SimpleNamespace(maybe_hand_to_session=lambda r: None)
        pq.scheduler = SimpleNamespace(enable_hisparse=False)
        req = SimpleNamespace(
            rid="w53-prealloc",
            origin_input_ids=[1] * 1024,
            output_ids=[2],
            kv=SimpleNamespace(
                req_pool_idx=2,
                kv_committed_len=1024,
                commit_prealloc=lambda fl: None,
            ),
        )
        r2t[2, :1024] = 512

        orig_bump = bump_row_safe_page_table_version
        with patch.object(decode_mod, "_is_tpu", True):
            loc = DecodePreallocQueue._pre_alloc(pq, req)
        self.assertEqual(loc.shape[0], 1024)
        self.assertEqual(getattr(r2t, "_tpu_full_invalidate_ver", -1), 0)
        ver = getattr(r2t, "_tpu_page_table_version", 0)
        self.assertEqual(ver, 1)
        self.assertEqual(int(r2t._tpu_row_versions[2]), ver)
        self.assertEqual(orig_bump(pool), 2)

    def test_wave53_same_rows_cache_reuses_and_patches_without_full_rebuild(self):
        from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
        from sglang.srt.mem_cache.memory_pool import bump_row_safe_page_table_version
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.attention_pallas_rpa_base import (
            BaseTpuPallasRpaAttnBackend,
            HostMetadataCache,
        )
        from sglang_tpu.envs import envs as tpu_envs

        bs, page_size, pps = 2, 128, 4
        pool = DecodeReqToTokenPool(
            size=6,
            max_context_len=pps * page_size,
            device="tpu",
            enable_memory_saver=False,
            pre_alloc_size=2,
        )
        pool.write((1, slice(0, page_size)), torch.arange(page_size, dtype=torch.int32) + page_size)
        pool.write((2, slice(0, page_size)), torch.arange(page_size, dtype=torch.int32) + 2 * page_size)

        be = object.__new__(BaseTpuPallasRpaAttnBackend)
        be.device = torch.device("cpu")
        be._host_metadata_cache = HostMetadataCache()
        be._page_stride = page_size
        be.page_size = page_size
        be.max_context_len = pps * page_size
        be.req_to_token_pool = pool
        be._is_hybrid_swa = False
        be._swa_group_pages = None
        be.token_to_kv_pool = SimpleNamespace(full_to_swa_index_mapping=None)
        be._dcp = 1
        be._host_page_cols = None
        be.supports_shared_decode_batch = lambda b: False
        be._value_metadata = lambda *, name, value, device: value.to(device)
        be._value_metadata_fast = (
            lambda *, name, value, device, own_cpu=False, skip_equal=False: value.to(device)
        )

        req_rows = torch.tensor([1, 2], dtype=torch.int32)
        dist = torch.tensor([bs, bs, bs], dtype=torch.int32)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens=torch.tensor([10, 10], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([10, 10], dtype=torch.int32),
            req_pool_indices_cpu=req_rows,
        )

        with tpu_envs.SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE.override(True):
            m1 = be._build_metadata_host(
                fb, page_size, "cpu", bs, pool.req_to_token, pps, dist, bs
            )
            self.assertEqual(m1.page_indices.tolist(), [1, 0, 0, 0, 2, 0, 0, 0])

            # Unrelated row 4 prealloc/alloc/free bumps page_table_ver by +3:
            # running rows [1, 2] must reuse m1.page_indices with 0 rebuilds.
            v = bump_row_safe_page_table_version(pool)
            pool.req_to_token._tpu_row_versions[4] = v
            bump_row_safe_page_table_version(pool)
            bump_row_safe_page_table_version(pool)

            with patch.object(
                be, "_host_page_columns", side_effect=AssertionError("unexpected rebuild")
            ):
                m2 = be._build_metadata_host(
                    fb, page_size, "cpu", bs, pool.req_to_token, pps, dist, bs
                )
            self.assertIs(m2.page_indices, m1.page_indices)

            # Same rows, row 2 updated alongside unrelated row 4 bump (multi-step ver bump):
            # incremental patch runs via dirty_dst (not full rebuild; row 1 copied).
            pool.write(
                (2, slice(page_size, 2 * page_size)),
                torch.arange(page_size, dtype=torch.int32) + 7 * page_size,
            )
            bump_row_safe_page_table_version(pool)
            m3 = be._build_metadata_host(
                fb, page_size, "cpu", bs, pool.req_to_token, pps, dist, bs
            )
            self.assertEqual(m3.page_indices.tolist(), [1, 0, 0, 0, 2, 7, 0, 0])


class TestWave54LeaderLinkTosAndPremappedWarn(unittest.TestCase):
    def test_wave54_leader_link_sets_lowdelay_tos(self):
        import socket
        from sglang.srt.managers.scheduler_components import shm_tag_exchange as ste

        fake_sock = MagicMock()
        fake_sock.setsockopt.side_effect = [None, OSError("unsupported")]
        with (
            patch.object(ste.dist, "get_process_group_ranks", return_value=[0, 1]),
            patch.object(ste.dist, "broadcast_object_list"),
            patch.object(ste.socket, "create_connection", return_value=fake_sock),
        ):
            link = ste._LeaderLink(MagicMock(), first=False, timeout_s=5.0)
        self.assertIs(link.sock, fake_sock)
        fake_sock.setsockopt.assert_any_call(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fake_sock.setsockopt.assert_any_call(socket.IPPROTO_IP, socket.IP_TOS, 0x10)

    def test_wave54_raiden_size_host_staging_warns_above_premapped(self):
        from sglang_tpu import tpu_platform
        from sglang_tpu.disaggregation.raiden import conn as raiden_conn
        from sglang_tpu.disaggregation.raiden import pool_transfer

        mgr = object.__new__(raiden_conn.RaidenKVManager)
        mgr._dynamic_host_staging = False
        mgr._draft_kv_caches = ()
        mgr._draft_is_swa = False
        mgr._quest_kv_caches = ()
        mgr.attn_tp_rank = 0
        mgr.attn_tp_size = 8
        mgr.attn_dp_size = 1
        mgr.system_dp_size = 1
        mgr.attn_cp_size = 1
        mgr.pp_size = 1
        mgr.server_args = SimpleNamespace(nnodes=1)
        mgr._slot_ceiling = lambda: 64
        mgr._rank_budget_bytes = lambda: 8 * 1024**3

        fake_tensor = SimpleNamespace(nbytes=1024**3, shape=(1024,))
        with (
            patch.object(raiden_conn, "slot_host_bytes", return_value=256 * 1024**2),
            patch.object(raiden_conn, "auto_rank_budget_bytes", return_value=8 * 1024**3),
            patch.object(raiden_conn, "slots_within_budget", return_value=32),
            patch.object(
                tpu_platform,
                "get_tpu_premapped_buffer_bytes",
                side_effect=[4 * 1024**3, 10 * 1024**3, None],
            ),
            patch.object(
                pool_transfer, "warn_if_staging_exceeds_premapped", return_value=True
            ) as warn_mock,
        ):
            # 32 slots * 256 MiB = 8 GiB > 4 GiB premapped -> warns
            mgr._size_host_staging([([fake_tensor], 16)], [1])
            warn_mock.assert_called_once_with(
                staging_bytes=8 * 1024**3, premapped_bytes=4 * 1024**3
            )
            # 10 GiB premapped -> called with 10 GiB (no warning condition)
            warn_mock.reset_mock()
            mgr._size_host_staging([([fake_tensor], 16)], [1])
            warn_mock.assert_called_once_with(
                staging_bytes=8 * 1024**3, premapped_bytes=10 * 1024**3
            )
            # None premapped -> skipped
            warn_mock.reset_mock()
            mgr._size_host_staging([([fake_tensor], 16)], [1])
            warn_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
