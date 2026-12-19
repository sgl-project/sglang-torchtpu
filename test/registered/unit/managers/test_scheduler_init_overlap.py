"""Unit tests for Scheduler.init_overlap stream gating.

Overlap scheduling on a backend with real multi-stream execution (CUDA/ROCm)
uses CUDA-style forward/copy/schedule streams. A single-queue backend such as
torch_tpu serialises all device work on one PJRT queue, so cross-stream ordering
is a no-op and a non-default stream only relabels async-copy fences — there
overlap comes from async dispatch plus a scoped completion event instead.

``Platform.supports_overlap_streams()`` is the seam that selects between the two,
and ``Scheduler.init_overlap`` consumes it via ``self.use_overlap_streams``. These
tests pin that gating in isolation (no real worker / device), since the rest of
the overlap path is now shared between TPU and GPU.
"""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_SCHED_MOD = "sglang.srt.managers.scheduler"


def _make_scheduler(*, enable_overlap: bool) -> Scheduler:
    """A bare Scheduler with only the attributes init_overlap touches."""
    s = Scheduler.__new__(Scheduler)
    s.scheduler_extension = SchedulerExtension()
    # Passed to init_result_copier, which may size the copier by the KV free fence.
    s.enable_hierarchical_cache = False
    s.disaggregation_mode = DisaggregationMode.NULL
    s._forward_may_outlive_scheduling = lambda: enable_overlap
    s.device = "cpu"
    s.forward_stream = object()  # sentinel; only used on the stream path
    s.enable_overlap = enable_overlap
    s.spec_algorithm = MagicMock()
    # FutureMap is always-on; its factory reads the draft worker's attn backends
    # (target-only when there is no draft worker) and the req->token pool.
    s.draft_worker = None
    s.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=object()))
    s.req_to_token_pool = object()
    # Read by _gpu_work_on_forward_stream on the multi-stream path.
    s.model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=None))
    # Passed to decide_needs_cpu_seq_lens (patched in the runner) and to
    # decide_needs_confidence_relay, which reads speculative_algorithm.
    s.server_args = SimpleNamespace(speculative_algorithm=None)
    return s


def _run_init_overlap(s: Scheduler, *, use_mlx: bool, supports_streams: bool):
    """Invoke init_overlap with use_mlx() and the platform capability stubbed.

    Returns the MagicMock standing in for ``torch.get_device_module(device)`` so
    callers can assert whether stream factories were touched. ``needs_cpu_seq_lens``
    (True) and ``needs_confidence_relay`` (False) resolution is pinned so these
    stay focused on stream gating.
    """
    mock_platform = MagicMock()
    mock_platform.supports_overlap_streams.return_value = supports_streams
    mock_device_module = MagicMock()
    with (
        patch(f"{_SCHED_MOD}.use_mlx", return_value=use_mlx),
        patch(f"{_SCHED_MOD}.current_platform", mock_platform),
        patch(f"{_SCHED_MOD}.decide_needs_cpu_seq_lens", return_value=True),
        patch(f"{_SCHED_MOD}.decide_needs_confidence_relay", return_value=False),
        patch("torch.get_device_module", return_value=mock_device_module),
    ):
        Scheduler.init_overlap(s)
    return mock_device_module


class TestInitOverlapStreamGating(CustomTestCase):
    def test_single_queue_skips_streams(self):
        """supports_overlap_streams=False -> nullcontext stand-ins, no real
        forward/copy/schedule streams, but the FutureMap is still built."""
        s = _make_scheduler(enable_overlap=True)
        dm = _run_init_overlap(s, use_mlx=False, supports_streams=False)

        self.assertFalse(s.use_overlap_streams)
        self.assertIsInstance(s.forward_stream_ctx, nullcontext)
        self.assertIsInstance(s.copy_stream_ctx, nullcontext)
        # No non-default streams are created on a single-queue backend.
        self.assertFalse(hasattr(s, "copy_stream"))
        self.assertFalse(hasattr(s, "schedule_stream"))
        dm.stream.assert_not_called()
        dm.Stream.assert_not_called()
        # Overlap bookkeeping is shared with the GPU path. FutureMap is always
        # built from (device, req_to_token_pool, needs_cpu_seq_lens).
        self.assertIs(s.future_map, s.spec_algorithm.create_future_map.return_value)
        s.spec_algorithm.create_future_map.assert_called_once_with(
            s.device,
            s.req_to_token_pool,
            needs_cpu_seq_lens=True,
            needs_confidence_relay=False,
        )
        self.assertEqual(s.batch_record_buf, [None, None])
        self.assertEqual(s.batch_record_ct, 0)

    def test_multi_stream_creates_streams(self):
        """supports_overlap_streams=True -> CUDA-style forward/copy streams from
        the device module (unchanged GPU behavior)."""
        s = _make_scheduler(enable_overlap=True)
        dm = _run_init_overlap(s, use_mlx=False, supports_streams=True)

        self.assertTrue(s.use_overlap_streams)
        dm.stream.assert_any_call(s.forward_stream)
        dm.Stream.assert_called_once_with(
            priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
        )
        self.assertIs(s.copy_stream, dm.Stream.return_value)
        self.assertIs(s.forward_stream_ctx, dm.stream(s.forward_stream))
        self.assertIs(s.future_map, s.spec_algorithm.create_future_map.return_value)
        self.assertEqual(s.batch_record_buf, [None, None])

    def test_single_queue_overlap_disabled_still_builds_future_map(self):
        """With overlap disabled, the single-queue path still avoids streams, but
        FutureMap is always-on now (input_ids relay used in both modes), so it is
        built before the enable_overlap early-return."""
        s = _make_scheduler(enable_overlap=False)
        dm = _run_init_overlap(s, use_mlx=False, supports_streams=False)

        self.assertFalse(s.use_overlap_streams)
        self.assertIsInstance(s.forward_stream_ctx, nullcontext)
        self.assertIs(s.future_map, s.spec_algorithm.create_future_map.return_value)
        self.assertFalse(hasattr(s, "copy_stream"))
        dm.Stream.assert_not_called()

    def test_mlx_is_untouched(self):
        """MLX keeps its own early-return path: no streams and an empty
        result_queue, and it returns before forward_stream_ctx is set. FutureMap
        is still built first (always-on input_ids relay). use_mlx() wins
        regardless of the stream capability."""
        s = _make_scheduler(enable_overlap=True)
        dm = _run_init_overlap(s, use_mlx=True, supports_streams=True)

        self.assertFalse(s.use_overlap_streams)
        self.assertIs(s.future_map, s.spec_algorithm.create_future_map.return_value)
        self.assertEqual(len(s.result_queue), 0)
        self.assertFalse(hasattr(s, "forward_stream_ctx"))
        dm.stream.assert_not_called()
        dm.Stream.assert_not_called()


class TestLaunchBatchSampleStreamGating(CustomTestCase):
    """``launch_batch_sample_if_needed`` runs inside ``forward_stream_ctx`` and
    cross-waits the schedule stream — but that wait is only valid when
    ``use_overlap_streams`` is set. On a single-queue backend ``schedule_stream``
    is never created (see ``test_single_queue_skips_streams``), so an unguarded
    ``wait_stream`` raises AttributeError on the delayed-sample (spec-V2) path.
    Basic inference returns early (``delay_sample_func is None``) and never hits
    it, so this path needs its own coverage."""

    @staticmethod
    def _make_batch_result():
        br = SimpleNamespace()
        br.future_indices = object()
        br.logits_output = None
        br.copy_to_cpu = MagicMock()
        br.side_stream_done = None
        br.delay_sample_func = lambda: br  # must return the same result
        return br

    @staticmethod
    def _make_self(*, use_overlap_streams: bool) -> Scheduler:
        s = Scheduler.__new__(Scheduler)
        s.use_overlap_streams = use_overlap_streams
        s.forward_stream_ctx = nullcontext()
        s.copy_stream_ctx = nullcontext()
        s.enable_async_d2h_copy = False
        # The relay itself (FutureMap stash vs ngram skip) is covered elsewhere;
        # here we only assert it is invoked with this iter's payload.
        s._relay_forward_payload = MagicMock()
        # launch_batch_sample_if_needed is a scheduler stage; no recorder here.
        s.scheduler_stage_metrics = None
        return s

    @staticmethod
    def _make_cur_batch() -> SimpleNamespace:
        return SimpleNamespace(return_logprob=False, return_hidden_states=False)

    def test_single_queue_skips_wait_stream(self):
        # Regression: with overlap streams off, schedule_stream is never created,
        # so the method must not touch it. Both stream attrs are left unset — an
        # unguarded wait_stream would AttributeError here.
        s = self._make_self(use_overlap_streams=False)
        br = self._make_batch_result()

        cur_batch = self._make_cur_batch()
        Scheduler.launch_batch_sample_if_needed(s, br, cur_batch)  # must not raise

        br.copy_to_cpu.assert_called_once()
        s._relay_forward_payload.assert_called_once_with(
            cur_batch, br.future_indices, br
        )
        self.assertIsNone(br.delay_sample_func)  # closure released

    def test_multi_stream_waits_on_schedule_stream(self):
        # The multi-stream (GPU) path still cross-waits the schedule stream.
        s = self._make_self(use_overlap_streams=True)
        s.forward_stream = MagicMock()
        s.schedule_stream = MagicMock()
        s.copy_stream = MagicMock()
        br = self._make_batch_result()

        Scheduler.launch_batch_sample_if_needed(s, br, self._make_cur_batch())

        s.forward_stream.wait_stream.assert_called_once_with(s.schedule_stream)
        s.copy_stream.wait_stream.assert_called_once_with(s.forward_stream)
        br.copy_to_cpu.assert_called_once()

    def test_delayed_sample_releases_global_top_k_tensors(self):
        s = self._make_self(use_overlap_streams=False)
        br = self._make_batch_result()
        br.logits_output = SimpleNamespace(
            next_token_logits=object(),
            next_token_global_top_k_logits=object(),
            next_token_global_top_k_token_ids=object(),
        )

        Scheduler.launch_batch_sample_if_needed(s, br, self._make_cur_batch())

        self.assertIsNone(br.logits_output.next_token_logits)
        self.assertIsNone(br.logits_output.next_token_global_top_k_logits)
        self.assertIsNone(br.logits_output.next_token_global_top_k_token_ids)

    def test_no_delay_sample_func_is_noop(self):
        s = self._make_self(use_overlap_streams=False)
        # cur_batch=None proves the early return never touches the batch.
        out = Scheduler.launch_batch_sample_if_needed(
            s, SimpleNamespace(delay_sample_func=None), None
        )
        self.assertIsNone(out)
        s._relay_forward_payload.assert_not_called()


class _Stop(Exception):
    pass


class TestSchedulerExtensionCallSites(CustomTestCase):
    """The scheduler's calls into its extension: result readback routing, the
    pending-result check and shutdown."""

    @staticmethod
    def _readback(*, extension_copies: bool, is_hip: bool = False):
        s = Scheduler.__new__(Scheduler)
        s.scheduler_extension = MagicMock()
        s.scheduler_extension.copy_result_to_cpu.return_value = extension_copies
        s._copy_result_to_cpu = MagicMock()
        result = MagicMock()
        batch = SimpleNamespace(return_logprob=True, return_hidden_states=False)
        with patch(f"{_SCHED_MOD}._is_hip", is_hip):
            Scheduler._read_back_result(s, result, batch)
        return s, result, batch

    def test_readback_goes_to_the_extension_or_the_copy_stream_once(self):
        s, result, batch = self._readback(extension_copies=True)
        s.scheduler_extension.copy_result_to_cpu.assert_called_once_with(
            result, return_logprob=True, return_hidden_states=False
        )
        s._copy_result_to_cpu.assert_not_called()

        s, result, batch = self._readback(extension_copies=False)
        s._copy_result_to_cpu.assert_called_once_with(result, batch)
        result.copy_to_cpu.assert_not_called()

    def test_hip_reads_back_on_the_forward_stream(self):
        s, result, _ = self._readback(extension_copies=True, is_hip=True)
        result.copy_to_cpu.assert_called_once_with(
            return_logprob=True, return_hidden_states=False
        )
        s.scheduler_extension.copy_result_to_cpu.assert_not_called()
        s._copy_result_to_cpu.assert_not_called()

    def test_overlap_loop_checks_pending_results_every_iteration(self):
        from sglang.srt.managers.scheduler_components.pause_state import PauseState

        s = Scheduler.__new__(Scheduler)
        s.gracefully_exit = False
        s.increment_scheduler_iterations = MagicMock()
        s.ingest_requests = MagicMock()
        s.pause_state = PauseState()
        s.spec_algorithm = object()
        s.scheduler_extension = MagicMock()
        s.scheduler_extension.validate_pending_results.side_effect = _Stop
        with self.assertRaises(_Stop):
            Scheduler.event_loop_overlap(s)
        s.scheduler_extension.validate_pending_results.assert_called_once_with(
            s.spec_algorithm, 0
        )

    def test_shutdown_closes_the_extension(self):
        s = Scheduler.__new__(Scheduler)
        s.request_receiver = MagicMock()
        s.uocr_runtime = None
        s.scheduler_extension = MagicMock()
        s.hisparse_coordinator = None
        s.tree_cache = MagicMock()
        s.decode_offload_manager = None
        with (
            patch(f"{_SCHED_MOD}.destroy_global_experts_capturer"),
            patch(f"{_SCHED_MOD}.destroy_global_indexer_capturer"),
            patch(f"{_SCHED_MOD}.rank_consensus_checker"),
        ):
            Scheduler.release_host_resources(s)
        s.scheduler_extension.close.assert_called_once_with()


class TestTpuSchedulerExtension(CustomTestCase):
    @parameterized.expand(
        [
            (
                "single_stage_pd_decode",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.DECODE,
                    enable_hierarchical_cache=False,
                ),
                1,
                "kernel",
                True,
                True,
            ),
            (
                "pp_pd_decode",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.DECODE,
                    enable_hierarchical_cache=False,
                ),
                2,
                "kernel",
                True,
                False,
            ),
            (
                "dma_hicache",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.NULL,
                    enable_hierarchical_cache=True,
                ),
                1,
                "raiden",
                True,
                True,
            ),
            (
                "ordinary_overlap",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.NULL,
                    enable_hierarchical_cache=False,
                ),
                1,
                "kernel",
                True,
                False,
            ),
            (
                "non_dma_hicache",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.NULL,
                    enable_hierarchical_cache=True,
                ),
                1,
                "kernel",
                True,
                False,
            ),
            (
                "overlap_disabled",
                dict(
                    enable_overlap=False,
                    forward_may_outlive_scheduling=False,
                    disaggregation_mode=DisaggregationMode.DECODE,
                    enable_hierarchical_cache=True,
                ),
                1,
                "raiden",
                True,
                None,
            ),
            (
                "async_copy_worker_disabled",
                dict(
                    enable_overlap=True,
                    forward_may_outlive_scheduling=True,
                    disaggregation_mode=DisaggregationMode.DECODE,
                    enable_hierarchical_cache=False,
                ),
                1,
                "kernel",
                False,
                None,
            ),
        ]
    )
    def test_init_result_copier_wires_copy_draft_tail(
        self,
        _name,
        init_kwargs,
        pp_size,
        hicache_io_backend,
        async_copy_worker_enabled,
        expected_copy_draft_tail,
    ):
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        extension = TpuSchedulerExtension()
        with (
            envs.SGLANG_TPU_ASYNC_COPY_WORKER.override(async_copy_worker_enabled),
            get_parallel().override(pp_size=pp_size),
            get_context().override_server_args(hicache_io_backend=hicache_io_backend),
            patch("sglang_tpu.result_copy_worker.TPUAsyncCopyWorker") as worker_cls,
        ):
            extension.init_result_copier(**init_kwargs)
        if expected_copy_draft_tail is None:
            worker_cls.assert_not_called()
            self.assertIsNone(extension.result_copier)
        else:
            worker_cls.assert_called_once_with(copy_draft_tail=expected_copy_draft_tail)
            self.assertIs(extension.result_copier, worker_cls.return_value)

    def test_result_copier_takes_the_readback_and_closes(self):
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        extension = TpuSchedulerExtension()
        result = object()
        # No copier (overlap off or SGLANG_TPU_ASYNC_COPY_WORKER=0): core copies.
        self.assertFalse(
            extension.copy_result_to_cpu(
                result, return_logprob=False, return_hidden_states=True
            )
        )
        extension.close()
        extension.result_copier = copier = MagicMock()
        self.assertTrue(
            extension.copy_result_to_cpu(
                result, return_logprob=False, return_hidden_states=True
            )
        )
        copier.submit.assert_called_once_with(
            result, return_logprob=False, return_hidden_states=True
        )
        extension.close()
        copier.close.assert_called_once_with()

    def test_dflash_allows_one_pending_result(self):
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        extension = TpuSchedulerExtension()
        extension.validate_pending_results(SpeculativeAlgorithm.DFLASH, 1)
        extension.validate_pending_results(SpeculativeAlgorithm.EAGLE3, 2)
        with self.assertRaises(AssertionError):
            extension.validate_pending_results(SpeculativeAlgorithm.DFLASH, 2)
        # The shared extension never limits pending results.
        SchedulerExtension().validate_pending_results(SpeculativeAlgorithm.DFLASH, 2)

    def test_tpu_platforms_select_the_tpu_extension(self):
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        for platform in (TpuSRTPlatform(), TpuOOTPlatform()):
            with self.subTest(platform=type(platform).__name__):
                self.assertIs(
                    platform.get_scheduler_extension_cls(), TpuSchedulerExtension
                )

    def test_direct_handoff_does_not_patch_shared_future_map(self):
        """The TPU handoff state lives on each TPU relay; the shared FutureMap
        class and other relays never see it."""
        from sglang.srt.managers.overlap_utils import FutureMap
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.future_map import TpuFutureMap
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        stash = FutureMap.stash
        pool = SimpleNamespace(req_to_token=torch.zeros(8, 16))
        extension = TpuSchedulerExtension()
        relay = extension.create_future_map(SpeculativeAlgorithm.NONE, "cpu", pool)
        self.assertIs(type(relay), TpuFutureMap)
        self.assertIs(FutureMap.stash, stash)
        self.assertNotIn("tpu_direct_handoff", FutureMap.__dict__)
        other = extension.create_future_map(SpeculativeAlgorithm.NONE, "cpu", pool)
        relay.tpu_direct_handoff = object()
        self.assertIsNone(other.tpu_direct_handoff)

    def test_tpu_relay_mirrors_the_core_factory(self):
        """The TPU extension builds its relay instead of calling
        SpeculativeAlgorithm.create_future_map; if that factory stops returning a
        plain FutureMap with the same state, the TPU factory must follow it."""
        from sglang.srt.managers.overlap_utils import FutureMap
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        pool = SimpleNamespace(req_to_token=torch.zeros(8, 16))
        flag_cases = (
            dict(needs_cpu_seq_lens=False, needs_confidence_relay=False),
            dict(needs_cpu_seq_lens=True, needs_confidence_relay=True),
        )
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            for algorithm in SpeculativeAlgorithm:
                for kwargs in flag_cases:
                    with self.subTest(algorithm=algorithm, **kwargs):
                        core = algorithm.create_future_map("cpu", pool, **kwargs)
                        tpu = TpuSchedulerExtension().create_future_map(
                            algorithm, "cpu", pool, **kwargs
                        )
                        self.assertIs(type(core), FutureMap)
                        self.assertEqual(
                            set(vars(tpu)) ^ set(vars(core)),
                            {
                                "tpu_direct_handoff",
                                "tpu_published_seq_lens",
                                "tpu_handed_off_draft",
                                "tpu_defer_seq_lens_store",
                            },
                        )
                        for name, core_val in vars(core).items():
                            tpu_val = getattr(tpu, name)
                            if isinstance(core_val, torch.Tensor):
                                self.assertIsInstance(tpu_val, torch.Tensor, msg=name)
                                self.assertEqual(
                                    (tpu_val.shape, tpu_val.dtype, tpu_val.device),
                                    (core_val.shape, core_val.dtype, core_val.device),
                                    msg=name,
                                )
                            else:
                                self.assertEqual(tpu_val, core_val, msg=name)

    def test_registered_custom_algorithm_future_map_factory(self):
        """A registered CustomSpecAlgo with its own create_future_map keeps its
        custom relay; one without a custom factory gets TpuFutureMap."""
        from sglang.srt.managers.overlap_utils import FutureMap
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_registry import _REGISTRY, CustomSpecAlgo
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.future_map import TpuFutureMap
        from sglang_tpu.hooks import experimental_spec
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        class _CustomRelay(FutureMap):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.custom_buf = torch.zeros(
                    (self.req_pool_size, 2), dtype=torch.int32
                )

        factory_calls = []

        class _CustomRelayAlgo(CustomSpecAlgo):
            def create_future_map(
                self,
                device,
                req_to_token_pool,
                needs_cpu_seq_lens=True,
                needs_confidence_relay=False,
            ):
                factory_calls.append(
                    (
                        device,
                        req_to_token_pool,
                        needs_cpu_seq_lens,
                        needs_confidence_relay,
                    )
                )
                return _CustomRelay(
                    device,
                    self,
                    req_to_token_pool,
                    needs_cpu_seq_lens=needs_cpu_seq_lens,
                    needs_confidence_relay=needs_confidence_relay,
                )

        custom_name = "TEST_TPU_CUSTOM_RELAY_SPEC"
        plain_name = "TEST_TPU_PLAIN_CUSTOM_SPEC"
        self.addCleanup(_REGISTRY.pop, custom_name, None)
        self.addCleanup(_REGISTRY.pop, plain_name, None)
        SpeculativeAlgorithm.register(custom_name, spec_class=_CustomRelayAlgo)(
            lambda _server_args: object
        )
        SpeculativeAlgorithm.register(plain_name)(lambda _server_args: object)

        pool = SimpleNamespace(req_to_token=torch.zeros(8, 16))
        extension = TpuSchedulerExtension()
        custom_algo = SpeculativeAlgorithm.from_string(custom_name)
        plain_algo = SpeculativeAlgorithm.from_string(plain_name)

        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
            patch.object(
                experimental_spec,
                "materialize_future_map",
                side_effect=lambda relay, algorithm: relay,
            ) as materialize,
        ):
            custom_relay = extension.create_future_map(
                custom_algo,
                "cpu",
                pool,
                needs_cpu_seq_lens=False,
                needs_confidence_relay=True,
            )
            self.assertIs(type(custom_relay), _CustomRelay)
            self.assertEqual(custom_relay.custom_buf.shape, (8, 2))
            self.assertEqual(factory_calls, [("cpu", pool, False, True)])
            materialize.assert_not_called()

            plain_relay = extension.create_future_map(
                plain_algo, "cpu", pool, needs_cpu_seq_lens=False
            )
            self.assertIs(type(plain_relay), TpuFutureMap)
            materialize.assert_called_once_with(plain_relay, plain_algo)

    def test_plugin_spec_relay_is_materialized_by_the_extension(self):
        """The extension builds the TPU relay itself, so it also starts the plugin
        spec workers' relay buffers concrete, as their workers expect."""
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.hooks import experimental_spec
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        pool = SimpleNamespace(req_to_token=torch.zeros(8, 16))
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(enabled),
                tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
                patch.object(
                    experimental_spec,
                    "materialize_future_map",
                    side_effect=lambda relay, algorithm: relay,
                ) as materialize,
            ):
                relay = TpuSchedulerExtension().create_future_map(
                    SpeculativeAlgorithm.EAGLE3, "cpu", pool
                )
            if enabled:
                materialize.assert_called_once_with(relay, SpeculativeAlgorithm.EAGLE3)
            else:
                materialize.assert_not_called()

    def test_host_padded_relay_needs_the_pool_bucketer(self):
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.hooks import experimental_spec
        from sglang_tpu.host_padding_relay import HostPaddingFutureMap
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        pool = SimpleNamespace(
            req_to_token=torch.zeros(8, 16),
            _tpu_relay_bucketer=SimpleNamespace(max_val=4),
        )
        extension = TpuSchedulerExtension()
        # Materializing the relay syncs a device, which the CPU runner lacks.
        with patch.object(
            experimental_spec,
            "materialize_future_map",
            side_effect=lambda relay, algorithm: relay,
        ):
            self.assertIs(
                type(
                    extension.create_future_map(SpeculativeAlgorithm.NONE, "cpu", pool)
                ),
                HostPaddingFutureMap,
            )
            # A speculative relay never pads; it keeps the plain TPU relay.
            self.assertNotIsInstance(
                extension.create_future_map(SpeculativeAlgorithm.EAGLE3, "cpu", pool),
                HostPaddingFutureMap,
            )

    def test_drain_polls_senders_and_takes_the_group_minimum(self):
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        trace = []

        def sender(name, drained):
            def poll():
                trace.append(("poll", name))

            def is_drained():
                trace.append(("drained", name))
                return drained

            return SimpleNamespace(poll=poll, drained=is_drained)

        senders = [sender("a", True), sender("b", True), sender("c", False)]
        extension = TpuSchedulerExtension()
        # No group, or a group of one rank, keeps each sender's own state.
        # Every sender must be polled before any drain state is read.
        with patch("torch.distributed.get_world_size", return_value=1):
            self.assertEqual(
                list(extension.poll_drained(senders, (None, object()))),
                [True, True, False],
            )
        self.assertEqual(
            trace,
            [
                ("poll", "a"),
                ("poll", "b"),
                ("poll", "c"),
                ("drained", "a"),
                ("drained", "b"),
                ("drained", "c"),
            ],
        )

        def peer_still_sending(bits, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            bits[1] = 0

        trace.clear()
        with (
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce", side_effect=peer_still_sending),
        ):
            self.assertEqual(
                extension.group_drained(senders, (object(),)), [True, False, False]
            )
        self.assertEqual(
            trace,
            [("drained", "a"), ("drained", "b"), ("drained", "c")],
        )

    def test_hicache_load_pages_only_for_prefill_host_loads(self):
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        loads = [torch.arange(4)]
        extension = TpuSchedulerExtension()
        allocator = SimpleNamespace(page_size=16)

        def load_page_ids(mode, load_indices=loads):
            return extension.hicache_load_page_ids(
                disaggregation_mode=mode, load_indices=load_indices, allocator=allocator
            )

        with patch(
            "sglang_tpu.prefill_early_send.tpu_hicache_load_page_ids",
            return_value="pages",
        ) as convert:
            with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
                self.assertIsNone(load_page_ids(DisaggregationMode.DECODE))
                self.assertIsNone(load_page_ids(DisaggregationMode.PREFILL, []))
                self.assertEqual(load_page_ids(DisaggregationMode.PREFILL), "pages")
            with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(False):
                self.assertIsNone(load_page_ids(DisaggregationMode.PREFILL))
        convert.assert_called_once_with(page_size=16, load_indices=loads)

    def test_pipeline_control_sends_survive_until_slot_reuse(self):
        from sglang_tpu.pp_scheduler import TpuPipelineTransport

        transport = TpuPipelineTransport(None, 2)
        retired = []

        def commit(work):
            retired.extend(work)
            work.clear()

        first, second = object(), object()
        transport.begin_control_step(0, commit)
        self.assertEqual(transport.retain_control_work([first]), [])
        transport.begin_control_step(1, commit)
        transport.retain_control_work([second])
        self.assertEqual(retired, [])
        transport.begin_control_step(0, commit)
        self.assertEqual(retired, [first])
        self.assertEqual(transport.control_work[1], [second])


if __name__ == "__main__":
    unittest.main()
