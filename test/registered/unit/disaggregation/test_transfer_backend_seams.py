# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the TPU-free disaggregation core seams."""

import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import choices
from sglang.srt.disaggregation.base.conn import BaseKVManager, KVArgs
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.registry import (
    CustomTransferBackend,
    KVClassType,
    TransferBackend,
    get_kv_class,
    register_transfer_backend,
    unregister_transfer_backend,
)
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _DummyPool:
    page_size = 16
    head_num = 4
    start_layer = 0
    end_layer = 1
    layer_num = 1
    layer_router = SimpleNamespace(wrapped_view=lambda: None)
    rows_are_dcp_collapsed = False

    def __init__(self, shard=None):
        if shard is not None:
            rank, size = shard
            self.layer_shard_enabled = True
            self.layer_shard_rank = rank
            self.layer_shard_size = size
            self.layer_shard_start = 0

    def get_contiguous_buf_infos(self):
        return [1], [2], [3]


class TestTransferBackendRegistry(CustomTestCase):
    def test_register_alias_lazy_load_cli_choices_and_cleanup(self):
        self.addCleanup(unregister_transfer_backend, "fake-oot")

        loader_calls = []

        class _Mgr:
            pass

        class _Sender:
            pass

        class _Receiver:
            pass

        class _Bootstrap:
            pass

        def _loader():
            loader_calls.append(1)
            return {
                KVClassType.MANAGER: _Mgr,
                KVClassType.SENDER: _Sender,
                KVClassType.RECEIVER: _Receiver,
                KVClassType.BOOTSTRAP_SERVER: _Bootstrap,
            }

        token = register_transfer_backend(
            "fake-oot",
            _loader,
            aliases=("fake-oot-alias",),
            add_cli_choice=True,
            dcp_supported=True,
        )

        # Lazy: registration must not call the loader.
        self.assertEqual(loader_calls, [])
        self.assertIsInstance(token, CustomTransferBackend)
        self.assertEqual(token.value, "fake-oot")
        self.assertEqual(token.name, "FAKE_OOT")

        # Resolution via TransferBackend(...) returns the same token for name/alias/token.
        self.assertIs(TransferBackend("fake-oot"), token)
        self.assertIs(TransferBackend("fake-oot-alias"), token)
        self.assertIs(TransferBackend(token), token)

        # Built-in enum members remain strictly the 5 built-ins.
        self.assertEqual(
            [m.value for m in TransferBackend],
            ["mooncake", "mori", "nixl", "ascend", "fake"],
        )

        # CLI and DCP choices extended without duplicates.
        self.assertIn("fake-oot", choices.DISAGG_TRANSFER_BACKEND_CHOICES)
        self.assertIn("fake-oot-alias", choices.DISAGG_TRANSFER_BACKEND_CHOICES)
        self.assertIn("fake-oot", choices.DISAGG_DCP_TRANSFER_BACKEND_CHOICES)
        self.assertIn("fake-oot-alias", choices.DISAGG_DCP_TRANSFER_BACKEND_CHOICES)

        # Idempotent re-registration with identical loader/aliases does not duplicate choices.
        self.assertIs(
            register_transfer_backend(
                "fake-oot",
                _loader,
                aliases=("fake-oot-alias",),
                add_cli_choice=True,
                dcp_supported=True,
            ),
            token,
        )
        self.assertEqual(choices.DISAGG_TRANSFER_BACKEND_CHOICES.count("fake-oot"), 1)
        self.assertEqual(
            choices.DISAGG_DCP_TRANSFER_BACKEND_CHOICES.count("fake-oot-alias"), 1
        )

        # KVARGS returns KVArgs without invoking loader.
        self.assertIs(get_kv_class(token, KVClassType.KVARGS), KVArgs)
        self.assertEqual(loader_calls, [])

        # Other class types invoke the lazy loader.
        self.assertIs(get_kv_class(token, KVClassType.MANAGER), _Mgr)
        self.assertIs(get_kv_class(token, KVClassType.SENDER), _Sender)
        self.assertIs(get_kv_class(token, KVClassType.RECEIVER), _Receiver)
        self.assertIs(get_kv_class(token, KVClassType.BOOTSTRAP_SERVER), _Bootstrap)
        self.assertEqual(len(loader_calls), 4)

        # Pickle round-trip preserves singleton identity while registered.
        blob = pickle.dumps(token)
        self.assertIs(pickle.loads(blob), token)

        # Unregister cleans up lookup, loader, and CLI/DCP choices.
        unregister_transfer_backend("fake-oot")
        self.assertNotIn("fake-oot", choices.DISAGG_TRANSFER_BACKEND_CHOICES)
        self.assertNotIn("fake-oot-alias", choices.DISAGG_TRANSFER_BACKEND_CHOICES)
        self.assertNotIn("fake-oot", choices.DISAGG_DCP_TRANSFER_BACKEND_CHOICES)
        self.assertNotIn("fake-oot-alias", choices.DISAGG_DCP_TRANSFER_BACKEND_CHOICES)
        with self.assertRaises(ValueError):
            TransferBackend("fake-oot")
        with self.assertRaises(ValueError):
            TransferBackend("fake-oot-alias")
        with self.assertRaises(ValueError):
            get_kv_class(token, KVClassType.MANAGER)

        # Unpickling when unregistered returns an equal CustomTransferBackend.
        restored = pickle.loads(blob)
        self.assertEqual(restored, token)
        self.assertEqual(hash(restored), hash(token))
        self.assertEqual(restored.value, "fake-oot")

    def test_validation_and_conflict_errors(self):
        self.addCleanup(unregister_transfer_backend, "fake-conflict-a")
        self.addCleanup(unregister_transfer_backend, "fake-conflict-b")

        def _loader_a():
            return {}

        def _loader_b():
            return {}

        with self.assertRaises(ValueError):
            register_transfer_backend("", _loader_a)
        with self.assertRaises(ValueError):
            register_transfer_backend("mooncake", _loader_a)
        with self.assertRaises(ValueError):
            register_transfer_backend("fake-conflict-a", _loader_a, aliases=("nixl",))
        with self.assertRaises(ValueError):
            register_transfer_backend(
                "fake-conflict-a", _loader_a, aliases=("fake-conflict-a",)
            )

        register_transfer_backend("fake-conflict-a", _loader_a, aliases=("alias-a",))

        # Conflicting loader or aliases raise ValueError.
        with self.assertRaises(ValueError):
            register_transfer_backend(
                "fake-conflict-a", _loader_b, aliases=("alias-a",)
            )
        with self.assertRaises(ValueError):
            register_transfer_backend(
                "fake-conflict-a", _loader_a, aliases=("alias-other",)
            )
        with self.assertRaises(ValueError):
            register_transfer_backend("alias-a", _loader_b)
        with self.assertRaises(ValueError):
            register_transfer_backend(
                "fake-conflict-b", _loader_b, aliases=("alias-a",)
            )
        with self.assertRaises(ValueError):
            register_transfer_backend(
                "fake-conflict-b", _loader_b, aliases=("fake-conflict-a",)
            )

        with self.assertRaises(ValueError):
            TransferBackend("unknown-backend")


class TestBindKvPoolsSeam(CustomTestCase):
    def test_base_kv_manager_bind_kv_pools_is_noop(self):
        class _MinimalKVManager(BaseKVManager):
            def __init__(self):
                pass

            def register_to_bootstrap(self):
                pass

        mgr = _MinimalKVManager()
        self.assertIsNone(mgr.bind_kv_pools(object(), draft_kv_pool=object()))

    def _run_prefill_init(self, target, draft):
        captured = {}

        class _Manager(BaseKVManager):
            def __init__(self, *args, **kwargs):
                pass

            def register_to_bootstrap(self):
                pass

            def bind_kv_pools(self, kv_pool, *, draft_kv_pool=None):
                captured["kv_pool"] = kv_pool
                captured["draft_kv_pool"] = draft_kv_pool

        q = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        q.transfer_backend = TransferBackend.FAKE
        q.tp_rank = 0
        q.pp_rank = 0
        q.token_to_kv_pool = target
        q.draft_token_to_kv_pool = draft
        q.draft_kv_ring = None
        q.is_mla_backend = False
        q.metadata_buffers = SimpleNamespace(get_buf_infos=lambda: ([], [], []))
        q.scheduler = SimpleNamespace(
            rust_server=None,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(kv_cache_dtype_str="bfloat16")
            ),
            model_config=SimpleNamespace(
                num_hidden_layers=1,
                hf_text_config=None,
                get_total_num_kv_heads=lambda: 4,
            ),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            sliding_window_size=None,
            server_args=SimpleNamespace(),
        )
        storage = SimpleNamespace(retained_window_lengths=lambda: {})
        m = "sglang.srt.disaggregation.prefill."
        with (
            get_context().override_server_args(),
            patch(
                m + "get_kv_class",
                side_effect=lambda _b, ct: (
                    KVArgs if ct == KVClassType.KVARGS else _Manager
                ),
            ),
            patch(m + "get_pd_kv_layout", return_value=None),
            patch(m + "_transfer_start_layer", return_value=0),
            patch(m + "kv_storage_of", return_value=storage),
            patch(m + "get_kv_transfer_buf_infos", return_value=([1], [2], [3])),
            patch(m + "build_kv_layer_ids", return_value=[0]),
            patch(m + "setup_state_kv_args"),
            patch(
                m + "get_parallel",
                return_value=SimpleNamespace(
                    dp_rank=0, pp_group=SimpleNamespace(is_last_rank=True)
                ),
            ),
        ):
            q._init_kv_manager()
        return captured

    def test_prefill_init_calls_bind_kv_pools_respecting_layer_shard(self):
        target = _DummyPool(shard=(1, 2))
        draft = _DummyPool()
        captured = self._run_prefill_init(target, draft)
        self.assertIs(captured["kv_pool"], target)
        self.assertIs(captured["draft_kv_pool"], draft)

        non_last_target = _DummyPool(shard=(0, 2))
        captured_non_last = self._run_prefill_init(non_last_target, draft)
        self.assertIs(captured_non_last["kv_pool"], non_last_target)
        self.assertIsNone(captured_non_last["draft_kv_pool"])

    def test_decode_init_calls_bind_kv_pools(self):
        captured = {}

        class _Manager(BaseKVManager):
            def __init__(self, *args, **kwargs):
                pass

            def register_to_bootstrap(self):
                pass

            def bind_kv_pools(self, kv_pool, *, draft_kv_pool=None):
                captured["kv_pool"] = kv_pool
                captured["draft_kv_pool"] = draft_kv_pool

        target = _DummyPool()
        draft = _DummyPool()
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.transfer_backend = TransferBackend.FAKE
        q.tp_rank = 0
        q.pp_rank = 0
        q.scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(kv_cache_dtype_str="bfloat16")
            ),
            enable_hisparse=False,
            sliding_window_size=None,
            model_config=SimpleNamespace(
                num_hidden_layers=2, get_total_num_kv_heads=Mock(return_value=4)
            ),
            server_args=SimpleNamespace(),
        )
        q.token_to_kv_pool = target
        q.draft_token_to_kv_pool = draft
        q.req_to_token_pool = SimpleNamespace()
        q.token_to_kv_pool_allocator = SimpleNamespace(
            storage=None,
            state=None,
            get_kvcache=lambda: target,
            window_pool_names=lambda: (),
        )
        q.draft_kv_ring = None
        q.metadata_buffers = SimpleNamespace(
            get_buf_infos=Mock(return_value=([], [], []))
        )
        q.is_mla_backend = False
        q.enable_staging = False
        m = "sglang.srt.disaggregation.decode."
        with (
            patch(
                m + "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1, dp_rank=0),
            ),
            patch(
                m + "get_kv_class",
                side_effect=lambda _b, ct: (
                    KVArgs if ct == KVClassType.KVARGS else _Manager
                ),
            ),
            patch(m + "setup_state_kv_args"),
            get_context().override_server_args(),
        ):
            q._init_kv_manager()
        self.assertIs(captured["kv_pool"], target)
        self.assertIs(captured["draft_kv_pool"], draft)


class TestReleaseSwaBeyondWindowFlag(CustomTestCase):
    def _run(self, *, flag_value: bool, pp_size: int) -> int:
        class _Scheduler(SchedulerDisaggregationPrefillMixin):
            def __init__(self):
                self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
                self.disagg_prefill_bootstrap_queue = SimpleNamespace(
                    kv_manager=SimpleNamespace(
                        releases_swa_beyond_window_on_pp_prefill=flag_value
                    )
                )
                self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
                self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
                self.batch_result_processor = SimpleNamespace(
                    snapshot_auxiliary_output_starts=Mock(return_value=[]),
                    move_logprobs_to_cpu=Mock(),
                    consume_auxiliary_output=Mock(),
                    _maybe_collect_customized_info=Mock(),
                )
                self.checkpoint_disagg_prefill = Mock()
                self._release_swa_beyond_window = Mock()
                self.send_kv_chunk = Mock()
                self.output_streamer = Mock()
                self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
                self.maybe_send_health_check_signal = Mock()
                self.enable_hicache_storage = False
                self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
                self.transfer_backend = TransferBackend.FAKE

        sched = _Scheduler()
        req = FakeReq()
        req.rid = "r0"
        req.to_finish = None
        req.finished_reason = None
        req.discard_output_reason = None
        req.return_logprob = False
        req.return_sampling_mask = False
        req.grammar = None
        req.output_ids = []
        req.origin_input_ids = list(range(100))
        req.extend_end = 100
        req.prefill_attempt_count = 1
        req.is_retracted = False
        req.pending_bootstrap = False
        req.disagg_kv_sender = Mock()
        req.time_stats = Mock()
        req.finished = lambda: False
        req.update_finish_state = lambda: None
        batch = SimpleNamespace(
            reqs=[req],
            chunked_req=None,
            spec_info=None,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = GenerationBatchResult(next_token_ids=torch.tensor([11]))
        with (
            get_context().override_server_args(),
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(
                    pp_size=pp_size, pp_group=SimpleNamespace(is_last_rank=True)
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.should_force_retry",
                return_value=False,
            ),
        ):
            sched.process_batch_result_disagg_prefill(batch, result)
        return sched._release_swa_beyond_window.call_count

    def test_base_default_is_false(self):
        self.assertFalse(BaseKVManager.releases_swa_beyond_window_on_pp_prefill)

    def test_flag_gates_release_on_pp_prefill(self):
        self.assertEqual(self._run(flag_value=False, pp_size=2), 0)
        self.assertEqual(self._run(flag_value=True, pp_size=1), 0)
        self.assertEqual(self._run(flag_value=True, pp_size=2), 1)


class _StopLoop(Exception):
    pass


class TestSchedulerExtensionEarlySendSeam(CustomTestCase):
    def test_default_vs_custom_extension_in_maybe_send_cached_prefix_chunk(self):
        recorded = []

        class _Event:
            def record(self, stream):
                recorded.append(stream)

        class _ClippingExtension(SchedulerExtension):
            def __init__(self, clip_to: int):
                self.clip_to = clip_to
                self.calls = []

            def prepare_cached_prefix_early_send(
                self, scheduler, req, cached_end, *, hicache_load_page_ids=None
            ):
                self.calls.append((cached_end, hicache_load_page_ids))
                return min(cached_end, self.clip_to)

        class _Sched(SchedulerDisaggregationPrefillMixin):
            def __init__(self, ext):
                self.scheduler_extension = ext
                self.enable_staging = False
                self.enable_overlap = True
                self.forward_stream = object()
                self.device_module = SimpleNamespace(Event=_Event)
                self.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
                self.send_kv_chunk = Mock()

        def _make_req():
            return SimpleNamespace(
                pending_bootstrap=False,
                prefix_len=12,
                host_hit_length=0,
                early_send_prefix_end=None,
                start_send_idx=0,
                disagg_kv_sender=SimpleNamespace(_early_send_wait_event=None),
            )

        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            # Default extension records event and preserves cached_end.
            default_sched = _Sched(SchedulerExtension())
            req_default = _make_req()
            default_sched.maybe_send_cached_prefix_chunk(req_default)
            self.assertIsInstance(
                req_default.disagg_kv_sender._early_send_wait_event, _Event
            )
            self.assertEqual(recorded, [default_sched.forward_stream])
            default_sched.send_kv_chunk.assert_called_once_with(
                req_default, last_chunk=False, end_idx=12
            )

            # Custom extension clips cached_end without recording a stream event.
            recorded.clear()
            clip_ext = _ClippingExtension(clip_to=8)
            clip_sched = _Sched(clip_ext)
            req_clip = _make_req()
            load_pages = torch.tensor([2])
            clip_sched.maybe_send_cached_prefix_chunk(
                req_clip, hicache_load_page_ids=load_pages
            )
            self.assertEqual(clip_ext.calls, [(12, load_pages)])
            self.assertIsNone(req_clip.disagg_kv_sender._early_send_wait_event)
            self.assertEqual(recorded, [])
            clip_sched.send_kv_chunk.assert_called_once_with(
                req_clip, last_chunk=False, end_idx=8
            )

            # Clipping to <= start_send_idx skips send_kv_chunk entirely.
            zero_sched = _Sched(_ClippingExtension(clip_to=0))
            zero_sched.maybe_send_cached_prefix_chunk(_make_req())
            zero_sched.send_kv_chunk.assert_not_called()

    def test_overlap_loop_notifies_extension_on_entry_and_each_step(self):
        seen_batches = []

        class _TrackingExtension(SchedulerExtension):
            def update_early_send_inflight_writes(self, scheduler, inflight_batch):
                seen_batches.append(inflight_batch)

        class _LoopSched(SchedulerDisaggregationPrefillMixin):
            pass

        batch = Mock(reqs=[])
        batch.copy.return_value = batch

        sched = _LoopSched()
        sched.scheduler_extension = _TrackingExtension()
        sched.gracefully_exit = False
        sched.kv_free_fence = None
        sched.enable_staging = False
        sched.pause_state = SimpleNamespace(paused=False, may_launch=lambda: True)
        sched.waiting_queue = []
        sched.running_batch = None
        sched.last_batch = None
        sched.chunked_req = None
        sched.ingest_requests = Mock(return_value=False)
        sched.increment_scheduler_iterations = Mock()
        sched.disagg_prefill_bootstrap_queue = Mock(
            move_bootstrapped=Mock(return_value=[])
        )
        sched.get_next_disagg_prefill_batch_to_run = Mock(
            side_effect=[
                SimpleNamespace(running_batch=None, batch_to_run=batch),
                SimpleNamespace(running_batch=None, batch_to_run=None),
            ]
        )
        sched.ngram_embedding_manager = Mock(
            prepare_for_forward=Mock(side_effect=lambda b, **kw: b)
        )
        sched._apply_war_barrier = Mock()
        sched._war_barrier_is_coarse = Mock(return_value=False)
        sched.on_idle = Mock()
        sched.launch_batch_sample_if_needed = Mock()
        sched.run_batch = Mock(return_value=Mock())
        sched.process_batch_result = Mock()
        sched.process_disagg_prefill_transfer_queue = Mock(
            side_effect=[None, _StopLoop]
        )
        sched._is_continuous_input_polling_enabled = Mock(return_value=False)
        sched._is_transfer_wait_polling_enabled = Mock(return_value=False)
        sched._is_hicache_wait_polling_enabled = Mock(return_value=False)
        sched.invariant_checker = Mock()

        with self.assertRaises(_StopLoop):
            sched.event_loop_overlap_disagg_prefill()

        self.assertEqual(seen_batches, [None, batch, None])


if __name__ == "__main__":
    unittest.main()
