"""Unit tests for the scheduler PP loop pieces that differ on TPU.

CPU only: the mixin is instantiated bare with the attributes each method reads.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from collections import deque  # noqa: E402
from concurrent.futures import Future  # noqa: E402
from contextlib import contextmanager, nullcontext  # noqa: E402
from functools import partial  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import MagicMock, patch  # noqa: E402

import torch  # noqa: E402
from parameterized import parameterized  # noqa: E402

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors  # noqa: E402
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (  # noqa: E402
    SpecAuxHiddenStateConfig,
)
from sglang.srt.plugins.hook_registry import HookType  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402
from sglang_tpu import pp_scheduler  # noqa: E402
from sglang_tpu.compilation.bucketer import (  # noqa: E402
    Bucketer,
)
from sglang_tpu.compilation.decoder_compile_policy import (  # noqa: E402
    DecoderTpuCompilePolicy,
)
from sglang_tpu.hooks import (  # noqa: E402
    pp_output_copy,
    pp_output_send_before_launch,
)
from sglang_tpu.hooks.pp_output_copy import PPOutputCopies  # noqa: E402


def _single_queue_scheduler(is_last_rank=False) -> SchedulerPPMixin:
    """A scheduler on a backend without forward/copy/schedule streams."""
    scheduler = SchedulerPPMixin()
    scheduler.use_overlap_streams = False
    scheduler.pp_send_done_event = None
    scheduler.pp_proxy_recv_event = None
    scheduler.forward_stream_ctx = nullcontext()
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.device_module = MagicMock()
    scheduler.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=is_last_rank)
    scheduler.run_batch = MagicMock(
        return_value=SimpleNamespace(
            can_run_cuda_graph=False,
            spec_verify_out_cache_loc=None,
            fpm_timing=None,
            routed_experts_output=None,
            forward_launch=None,
            unified_forward_done=None,
        )
    )
    return scheduler


class _StreamPatchedTestCase(CustomTestCase):
    """Stub torch.accelerator.current_stream so CPU CI needs no accelerator."""

    def setUp(self):
        super().setUp()
        patcher = patch.object(torch.accelerator, "current_stream")
        self.current_stream = patcher.start()
        self.addCleanup(patcher.stop)


class TestStreamFences(_StreamPatchedTestCase):
    def test_deferred_prefill_result_copy_waits_on_its_communication_stream(self):
        scheduler = _single_queue_scheduler(is_last_rank=True)
        order = []

        @contextmanager
        def communication_stream():
            order.append("enter-copy-stream")
            yield
            order.append("leave-copy-stream")

        scheduler.pp_comm_stream_ctx = communication_stream()
        scheduler._pp_output_send_deferred = lambda: True
        scheduler.mbs = [SimpleNamespace()]
        ready = MagicMock()
        tokens = torch.tensor([7])
        source = MagicMock()
        source.cpu.side_effect = lambda: order.append("copy-complete") or tokens
        scheduler.last_rank_comm_queue = [
            (ready, PPProxyTensors({"next_token_ids": source}))
        ]
        copy_stream = self.current_stream.return_value
        copy_stream.wait_event.side_effect = lambda event: order.append(
            "wait-producer-on-stream"
        )
        scheduler._pp_send_deferred_output = MagicMock(
            side_effect=lambda mb: order.append("send")
        )
        manager = scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=MagicMock()
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            return_value=False,
        ):
            scheduler._pp_pd_send_deferred_output(0)
        self.assertEqual(
            order,
            [
                "enter-copy-stream",
                "wait-producer-on-stream",
                "copy-complete",
                "leave-copy-stream",
                "send",
            ],
        )
        copy_stream.wait_event.assert_called_once_with(ready)
        ready.synchronize.assert_not_called()
        manager.kv_manager.on_outputs_copied.assert_called_once_with(0, tokens)
        self.assertIs(
            scheduler.last_rank_comm_queue[0][1].tensors["next_token_ids"], tokens
        )

    def test_launch_batch_runs_without_schedule_stream(self):
        scheduler = _single_queue_scheduler()
        self.assertFalse(hasattr(scheduler, "schedule_stream"))
        cur_batch = SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE)
        mb_metadata = [None, None]
        proxy = PPProxyTensors({})

        result, event = scheduler._pp_launch_batch(
            0, cur_batch, proxy, mb_metadata, last_rank_comm_queue=[]
        )

        scheduler.run_batch.assert_called_once_with(cur_batch, proxy)
        self.assertIs(result, scheduler.run_batch.return_value)
        self.assertFalse(mb_metadata[0].can_run_cuda_graph)
        event.record.assert_called_once()

    def test_launch_batch_still_fences_streams_when_they_exist(self):
        scheduler = _single_queue_scheduler()
        scheduler.use_overlap_streams = True
        scheduler.forward_stream = MagicMock()
        scheduler.schedule_stream = object()

        scheduler._pp_launch_batch(
            0,
            SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE),
            None,
            [None],
            last_rank_comm_queue=[],
        )

        scheduler.forward_stream.wait_stream.assert_called_once_with(
            scheduler.schedule_stream
        )

    def _recv_outputs(self, scheduler):
        target = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False)
        )
        received = {"next_token_ids": torch.zeros(2, dtype=torch.int64)}
        scheduler._pp_recv_dict_from_prev_stage = MagicMock(
            return_value=(received, None)
        )
        self.batch_result = SimpleNamespace(logits_output=None)
        scheduler._pp_prep_batch_result = MagicMock(return_value=self.batch_result)
        scheduler._pp_send_output_to_next_stage = MagicMock(return_value=[])
        # Send/recv order follows pp_rank parity; an even stage sends first.
        with get_parallel().override(pp_rank=0, pp_size=2):
            return scheduler._pp_send_recv_and_preprocess_output_tensors(
                next_first_rank_mb_id=0,
                next_mb_id=0,
                mbs=[target],
                mb_metadata=[None],
                last_rank_comm_queue=[],
                pp_outputs=None,
            )

    def test_output_receive_runs_without_copy_stream(self):
        scheduler = _single_queue_scheduler()
        self.assertFalse(hasattr(scheduler, "copy_stream"))

        next_pp_outputs, batch_result, d2h_event, send_work = self._recv_outputs(
            scheduler
        )

        self.assertIsInstance(next_pp_outputs, PPProxyTensors)
        self.assertIs(batch_result, self.batch_result)
        d2h_event.record.assert_called_once()
        self.assertEqual(send_work, [])

    def test_output_receive_still_fences_streams_when_they_exist(self):
        scheduler = _single_queue_scheduler()
        scheduler.use_overlap_streams = True
        scheduler.copy_stream = MagicMock()
        scheduler.schedule_stream = object()

        self._recv_outputs(scheduler)

        scheduler.copy_stream.wait_stream.assert_called_once_with(
            scheduler.schedule_stream
        )


class _FakeCopyWorker:
    """Hands out one unresolved future per copy, so a test decides when it lands."""

    def __init__(self):
        self.copies = []

    def copy_to_host(self, tensor):
        future = _UnwaitedFuture()
        self.copies.append((tensor, future))
        return future


class _UnwaitedFuture(Future):
    """Fails instead of hanging when waited on before it lands."""

    def result(self, timeout=None):
        if not self.done():
            raise AssertionError("waited for a copy that has not landed")
        return super().result(timeout)


class _DeviceTokens(torch.Tensor):
    """Device tokens whose blocking host copy must not run in the send."""

    @property
    def is_cpu(self):
        return False

    def cpu(self, *args, **kwargs):
        raise AssertionError("the deferred send copied the device tokens itself")


class TestLaunchTimeOutputCopy(_StreamPatchedTestCase):
    """The last stage's deferred send ships the host copies started at the
    outputs' launch; copying them in the send waits for the forward launched
    since, and stalls the first stage."""

    def setUp(self):
        super().setUp()
        self.worker = _FakeCopyWorker()
        patcher = patch.object(
            pp_output_copy, "_copies", PPOutputCopies(self.worker.copy_to_host)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _launched(self, *, skip=False):
        scheduler = _single_queue_scheduler(is_last_rank=True)
        scheduler.device = "tpu"
        scheduler._pp_output_send_deferred = lambda: True
        tokens = torch.tensor([5]).as_subclass(_DeviceTokens)
        scheduler._pp_prepare_tensor_dict = lambda result, batch: {
            "next_token_ids": tokens
        }
        queue = deque()
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            return_value=skip,
        ):
            pp_output_copy.copy_outputs_at_launch(
                SchedulerPPMixin._pp_launch_batch,
                scheduler,
                0,
                SimpleNamespace(reqs=[], spec_algorithm=SpeculativeAlgorithm.NONE),
                None,
                [None],
                queue,
            )
        if skip:
            return scheduler, queue, None
        [(source, landed)] = self.worker.copies
        self.assertIs(source, tokens)
        return scheduler, queue, landed

    def _target(self):
        return SimpleNamespace(forward_mode=SimpleNamespace(is_prebuilt=lambda: False))

    def _send(self, scheduler, queue, *, skip):
        scheduler._pp_send_dict_to_next_stage = MagicMock(return_value=["work"])
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            return_value=skip,
        ):
            return pp_output_copy.send_copied_outputs(
                SchedulerPPMixin._pp_send_output_to_next_stage,
                scheduler,
                0,
                [self._target()],
                queue,
                None,
            )

    def test_send_ships_the_copy_started_at_launch(self):
        scheduler, queue, landed = self._launched()
        host = torch.tensor([5])
        landed.set_result(host)
        self.assertEqual(self._send(scheduler, queue, skip=False), ["work"])
        sent = scheduler._pp_send_dict_to_next_stage.call_args.args[0]
        self.assertIs(sent["next_token_ids"], host)

    def test_skipped_send_starts_no_copy(self):
        """A pure-chunk send is skipped; a copy started for it would make that send
        wait for the forward to end, which the stock send never does."""
        scheduler, queue, _ = self._launched(skip=True)
        self.assertEqual(self.worker.copies, [])
        outputs = queue[0][1]
        device_tokens = outputs.tensors["next_token_ids"]
        self.assertEqual(self._send(scheduler, queue, skip=True), [])
        scheduler._pp_send_dict_to_next_stage.assert_not_called()
        self.assertIs(outputs.tensors["next_token_ids"], device_tokens)

    def test_prefill_send_hands_the_kv_manager_the_launch_copy(self):
        scheduler, queue, landed = self._launched()
        host = torch.tensor([5])
        landed.set_result(host)
        scheduler.last_rank_comm_queue = queue
        scheduler.pp_comm_stream_ctx = nullcontext()
        scheduler.mbs = [self._target()]
        scheduler._pp_send_deferred_output = MagicMock()
        manager = scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=MagicMock()
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            return_value=False,
        ):
            pp_output_copy.send_copied_prefill_outputs(
                SchedulerPPMixin._pp_pd_send_deferred_output, scheduler, 0
            )
        manager.kv_manager.on_outputs_copied.assert_called_once_with(0, host)
        scheduler._pp_send_deferred_output.assert_called_once_with(0)


class TestProxyReceive(_StreamPatchedTestCase):
    def _scheduler(self, received):
        scheduler = SchedulerPPMixin()
        scheduler.pp_group = SimpleNamespace(is_first_rank=False)
        scheduler.attn_tp_group = object()
        scheduler._pp_recv_typed_dict = MagicMock(return_value=(received, None))
        return scheduler

    def test_first_stage_receives_nothing(self):
        scheduler = self._scheduler({})
        scheduler.pp_group = SimpleNamespace(is_first_rank=True)
        self.assertIsNone(scheduler._pp_recv_proxy_tensors())
        scheduler._pp_recv_typed_dict.assert_not_called()


class TestWaveBuffers(_StreamPatchedTestCase):
    def _wave_args(self, compile_policy, model=None):
        scheduler = SchedulerPPMixin()
        scheduler.pp_group = SimpleNamespace(is_first_rank=False)
        scheduler.tp_group = SimpleNamespace()
        scheduler.world_group = SimpleNamespace()
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                compile_policy=compile_policy,
                model_config=SimpleNamespace(context_len=4096, hidden_size=16),
                spec_aux_config=SpecAuxHiddenStateConfig(),
                pp_group=scheduler.pp_group,
                model=SimpleNamespace() if model is None else model,
                dtype=torch.bfloat16,
                device="cpu",
            )
        )
        compile_policy.model_runner = scheduler.tp_worker.model_runner
        with patch.object(pp_scheduler, "build_pp_wave") as build:
            scheduler._pp_init_wave()
        return build.call_args.kwargs

    def _rows(self, compile_policy):
        return self._wave_args(compile_policy)["rows"]

    def _policy(self, token_buckets, bs_buckets):
        return DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=token_buckets),
            b_bucketer=Bucketer(name="Bs", buckets=bs_buckets),
        )

    def test_buffer_holds_a_token_bucket_above_the_extend_limit(self):
        """A batch padded to a configured token bucket above the extend limit
        (--tpu-compile-tokens 4096 8192 16384 with 12288-token chunks) fits."""
        with get_context().override_server_args(
            chunked_prefill_size=12288, enable_dynamic_chunking=False
        ):
            rows = self._rows(self._policy([4096, 8192, 16384], [1, 32]))
        self.assertEqual(rows, 16384)

    def test_buffer_holds_the_largest_decode_batch(self):
        self.assertEqual(self._rows(self._policy([64, 256], [1, 512])), 512)

    def test_wave_and_warmup_preserve_the_models_residual_dtype(self):
        policy = self._policy([64, 256], [1, 32])
        for model, dtype in (
            (SimpleNamespace(), torch.bfloat16),
            (SimpleNamespace(pp_transfer_dtype=torch.float32), torch.float32),
        ):
            with self.subTest(dtype=dtype):
                wave_args = self._wave_args(policy, model)
                self.assertEqual(wave_args["dtype"], dtype)
                self.assertEqual(wave_args["aux_dtype"], torch.bfloat16)
                proxy = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
                for name in ("hidden_states", "residual"):
                    self.assertEqual(proxy[name].dtype, dtype)

    def test_aux_slots_stay_in_compute_dtype_when_transfer_is_fp32(self):
        from sglang.srt.layers.aux_hidden_states import AUX_HIDDEN_STATES_PROXY_KEY

        policy = self._policy([64, 256], [1, 32])
        model = SimpleNamespace(
            pp_transfer_dtype=torch.float32,
            relays_pp_aux_hidden_states=True,
        )
        self._wave_args(policy, model)
        policy.model_runner.spec_aux_config = SpecAuxHiddenStateConfig(
            dflash_use_aux_hidden_state=True,
            dflash_target_layer_ids=[1, 16],
        )
        with patch.object(pp_scheduler, "build_pp_wave") as build:
            SchedulerPPMixin._pp_init_wave(
                SimpleNamespace(
                    pp_group=policy.model_runner.pp_group,
                    tp_group=SimpleNamespace(),
                    world_group=SimpleNamespace(),
                    tp_worker=SimpleNamespace(model_runner=policy.model_runner),
                )
            )
        wave_args = build.call_args.kwargs
        self.assertEqual(wave_args["dtype"], torch.float32)
        self.assertEqual(wave_args["aux_dtype"], torch.bfloat16)
        self.assertEqual(wave_args["num_aux"], 2)
        proxy = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
        self.assertEqual(proxy["hidden_states"].dtype, torch.float32)
        self.assertEqual(proxy["residual"].dtype, torch.float32)
        self.assertEqual(proxy[AUX_HIDDEN_STATES_PROXY_KEY].dtype, torch.bfloat16)


class TestLastStageSendBeforeLaunch(_StreamPatchedTestCase):
    """At async depth >= 2 the last stage in event_loop_pp sends outputs that an
    older forward than the newest launch produced, before this iteration's
    launch. At depth 1, outside event_loop_pp, or when they come from the newest
    forward, the send stays after the launch."""

    # pp_size 2, depth 2: four slots. Iteration mb_id 0 sends slot 2's outputs
    # (launched two iterations ago); slot 3 is the newest launch.
    SEND_SLOT = 2

    def setUp(self):
        super().setUp()
        self.worker = _FakeCopyWorker()
        self.copies = PPOutputCopies(self.worker.copy_to_host)
        patcher = patch.object(pp_output_copy, "_copies", self.copies)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _target(self):
        return SimpleNamespace(forward_mode=SimpleNamespace(is_prebuilt=lambda: False))

    def _scheduler(self, *, newest_launch_is_sent_slot=False, depth=2):
        scheduler = _single_queue_scheduler(is_last_rank=True)
        scheduler.device = "tpu"
        scheduler._pp_output_send_deferred = lambda: True
        scheduler._pp_spec_relay = False
        scheduler.send_output_work = []
        scheduler._pp_commit_comm_work = MagicMock()
        scheduler._pp_send_dict_to_next_stage = MagicMock(return_value=["work"])
        scheduler._pp_send_output_to_next_stage = lambda *args: (
            pp_output_copy.send_copied_outputs(
                SchedulerPPMixin._pp_send_output_to_next_stage, scheduler, *args
            )
        )
        scheduler._pp_send_deferred_output = lambda mb_id: (
            pp_output_send_before_launch.skip_send_sent_before_launch(
                SchedulerPPMixin._pp_send_deferred_output, scheduler, mb_id
            )
        )
        scheduler.pp_outputs = None
        # pp_size 2: pp_size + depth slots. At depth 3 slot 3 launched between
        # the sent slot and the newest, slot 4.
        scheduler.mbs = [None] * (2 + depth)
        scheduler.mb_metadata = [None] * (2 + depth)
        scheduler.last_rank_comm_queue = deque()
        self.sent_event, self.newest_event = MagicMock(), MagicMock()
        self.middle_event = MagicMock()
        launched = [(self.SEND_SLOT, self.sent_event)]
        if depth == 3:
            launched.append((3, self.middle_event))
        if not newest_launch_is_sent_slot:
            launched.append((1 + depth, self.newest_event))
        for slot, event in launched:
            scheduler.mbs[slot] = self._target()
            scheduler.mb_metadata[slot] = SimpleNamespace(forward_done=event)
            outputs = PPProxyTensors(
                {"next_token_ids": torch.tensor([slot]).as_subclass(_DeviceTokens)}
            )
            scheduler.last_rank_comm_queue.append((event, outputs))
            self.copies.start(outputs)
            scheduler.launch_event = event
        # Only the sent slot's copy has landed: waiting on the newest forward's
        # copy fails the test.
        self.host = torch.tensor([self.SEND_SLOT])
        self.worker.copies[0][1].set_result(self.host)
        return scheduler

    def _iteration(self, scheduler, depth, *, skip=False, in_loop=True):
        """The send half of one loop iteration around its launch; returns the
        sends issued before the launch."""

        def send_around_launch(scheduler):
            pp_output_send_before_launch.send_older_outputs_before_launch(
                SchedulerPPMixin._pp_commit_send_output_work_and_preprocess_output_tensors,
                scheduler,
                self.SEND_SLOT,
                1,
                before_forward=True,
            )
            sent_before_launch = scheduler._pp_send_dict_to_next_stage.call_count
            self.queued_before_launch = len(scheduler.last_rank_comm_queue)
            scheduler._pp_send_deferred_output(self.SEND_SLOT)
            return sent_before_launch

        with (
            get_parallel().override(
                pp_rank=1, pp_size=2, pp_async_batch_depth=depth
            ),
            patch(
                "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
                return_value=skip,
            ),
        ):
            if not in_loop:
                return send_around_launch(scheduler)
            return pp_output_send_before_launch.mark_event_loop_pp(
                send_around_launch, scheduler
            )

    def _assert_sent_once(self, scheduler):
        scheduler._pp_send_dict_to_next_stage.assert_called_once()
        call = scheduler._pp_send_dict_to_next_stage.call_args
        self.assertIs(call.args[0]["next_token_ids"], self.host)
        self.assertIs(call.kwargs["ready_event"], self.sent_event)
        self.assertEqual(scheduler.send_output_work, ["work"])
        self.assertNotIn(scheduler, pp_output_send_before_launch._sent_before_launch)

    def test_depth_two_sends_an_older_forwards_outputs_before_the_launch(self):
        scheduler = self._scheduler()
        prior_work = scheduler.send_output_work = ["prior"]
        order = []
        scheduler._pp_commit_comm_work.side_effect = lambda work: order.append(work)
        send = scheduler._pp_send_dict_to_next_stage
        send.side_effect = lambda *a, **k: order.append("send") or ["work"]
        self.assertEqual(self._iteration(scheduler, 2), 1)
        self._assert_sent_once(scheduler)
        # The early send replaces send_output_work only after the previous
        # iteration's work is committed.
        self.assertEqual(order, [prior_work, "send"])
        # The newest forward's outputs stay queued, their copy not waited on.
        self.assertEqual(len(scheduler.last_rank_comm_queue), 1)
        self.assertIs(scheduler.last_rank_comm_queue[0][0], self.newest_event)

    def test_skipped_send_pops_its_outputs_before_the_launch(self):
        """A pure-chunk target sends nothing but still leaves the queue."""
        scheduler = self._scheduler()
        self._iteration(scheduler, 2, skip=True)
        scheduler._pp_send_dict_to_next_stage.assert_not_called()
        self.assertEqual(self.queued_before_launch, 1)
        self.assertEqual(len(scheduler.last_rank_comm_queue), 1)
        self.assertIs(scheduler.last_rank_comm_queue[0][0], self.newest_event)

    def test_newest_forwards_outputs_are_sent_after_the_launch(self):
        """The slots launched since were empty: the outputs come from the newest
        forward, which no launch has waited for yet."""
        scheduler = self._scheduler(newest_launch_is_sent_slot=True)
        self.assertEqual(self._iteration(scheduler, 2), 0)
        self._assert_sent_once(scheduler)

    @parameterized.expand(
        [
            # The throttle waits depth launches back at depth 2: the sent slot's
            # forward is still unwaited, so a send before the launch would block.
            ("depth_2_width_2", 2, ["sent"], 0),
            # At depth 3 a throttle waited for the sent slot's forward but not for
            # the one launched after it: only the sent forward decides.
            ("depth_3_later_unwaited", 3, ["middle"], 1),
        ]
    )
    def test_sends_before_the_launch_only_outputs_of_a_waited_forward(
        self, _, depth, unwaited, sent_before_launch
    ):
        scheduler = self._scheduler(depth=depth)
        pp_output_send_before_launch.set_unwaited_forwards(
            scheduler,
            [{"sent": self.sent_event, "middle": self.middle_event}[n] for n in unwaited],
        )
        self.assertEqual(self._iteration(scheduler, depth), sent_before_launch)
        self._assert_sent_once(scheduler)

    def test_other_loops_send_after_the_launch(self):
        scheduler = self._scheduler()
        self.assertEqual(self._iteration(scheduler, 2, in_loop=False), 0)
        self._assert_sent_once(scheduler)

    @parameterized.expand(
        [
            ("event_loop_pp", pp_output_send_before_launch.mark_event_loop_pp),
            (
                "_pp_commit_send_output_work_and_preprocess_output_tensors",
                pp_output_send_before_launch.send_older_outputs_before_launch,
            ),
            (
                "_pp_send_deferred_output",
                pp_output_send_before_launch.skip_send_sent_before_launch,
            ),
        ]
    )
    def test_hook_wraps_the_scheduler_method(self, method, fn):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang_tpu.hooks import HOOKS

        hooks = {target: (hook_fn, kind) for target, hook_fn, kind in HOOKS}
        self.assertIn(method, dir(Scheduler))
        self.assertEqual(
            hooks[f"sglang.srt.managers.scheduler.Scheduler.{method}"],
            (fn, HookType.AROUND),
        )

    def test_leaving_event_loop_pp_unmarks_the_scheduler(self):
        scheduler = self._scheduler()

        def raise_in_loop(scheduler):
            """An early send, then a raise before the send after the launch."""
            self.assertIn(scheduler, pp_output_send_before_launch._in_event_loop_pp)
            pp_output_send_before_launch._sent_before_launch.add(scheduler)
            raise RuntimeError("stop")

        with self.assertRaisesRegex(RuntimeError, "stop"):
            pp_output_send_before_launch.mark_event_loop_pp(raise_in_loop, scheduler)
        self.assertNotIn(scheduler, pp_output_send_before_launch._in_event_loop_pp)
        self.assertNotIn(scheduler, pp_output_send_before_launch._sent_before_launch)

    def _sends_before_launch(self, scheduler):
        with get_parallel().override(pp_rank=1, pp_size=2, pp_async_batch_depth=2):
            return pp_output_send_before_launch.mark_event_loop_pp(
                lambda scheduler: pp_output_send_before_launch._sends_before_launch(
                    scheduler, self.SEND_SLOT
                ),
                scheduler,
            )

    def test_without_the_deferred_send_nothing_changes(self):
        scheduler = self._scheduler()
        scheduler._pp_output_send_deferred = lambda: False
        self.assertFalse(self._sends_before_launch(scheduler))

    def test_outputs_of_another_micro_batch_raise(self):
        scheduler = self._scheduler()
        scheduler.mb_metadata[self.SEND_SLOT] = SimpleNamespace(
            forward_done=MagicMock()
        )
        with self.assertRaisesRegex(RuntimeError, "another micro-batch"):
            self._sends_before_launch(scheduler)

    def test_newest_outputs_of_another_micro_batch_raise(self):
        """The queue head is the newest forward but not the sent slot's."""
        scheduler = self._scheduler()
        scheduler.last_rank_comm_queue.popleft()
        with self.assertRaisesRegex(RuntimeError, "another micro-batch"):
            self._sends_before_launch(scheduler)


class _StopLoop(Exception):
    pass


class TestLastStageLoopSendOrder(_StreamPatchedTestCase):
    """The real event_loop_pp on a last stage at depth 2 with the three hooks:
    every early send replaces the send after the launch, an idle iteration still
    sends early, and outputs of the newest forward go after the launch."""

    # pp_size 2 + depth 2: four slots; iteration i schedules PLAN[i] in slot i % 4
    # and sends the outputs of slot (i + 2) % 4.
    PLAN = ["b0", "b1", "b2", None, "b4", None]

    def _stage(self, log):
        from sglang.srt.managers.scheduler import Scheduler

        plan = iter(self.PLAN)
        s = Scheduler.__new__(Scheduler)
        s._war_barrier_enabled = False
        s.token_to_kv_pool_allocator = None
        s.spec_algorithm = SpeculativeAlgorithm.NONE
        s.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
        s.pause_state = MagicMock(may_launch=lambda: True)
        s._sched_idled = False
        s.increment_scheduler_iterations = MagicMock()
        s.invariant_checker = MagicMock()
        s.on_idle = MagicMock()
        s._pp_recv_proxy_tensors = MagicMock(return_value=None)
        s._pp_commit_comm_work = MagicMock()
        s._pp_commit_proxy_send_work = MagicMock()
        s._pp_process_batch_result = MagicMock()
        s._pp_output_send_deferred = lambda: True
        s._pp_ingest_requests = MagicMock(
            side_effect=[[] for _ in self.PLAN] + [_StopLoop()]
        )
        s.get_next_batch_to_run = lambda running_batch, last_batch: SimpleNamespace(
            running_batch=running_batch, batch_to_run=next(plan)
        )

        def launch(mb_id, batch, proxy, mb_metadata, queue):
            log.append(("launch", batch))
            event = f"{batch} done"
            mb_metadata[mb_id] = SimpleNamespace(forward_done=event, fwd_batch=None)
            queue.append((event, batch))
            return SimpleNamespace(), event

        def exchange(*args, defer_send):
            log.append(("exchange", "deferred" if defer_send else "in place"))
            return None, None, SimpleNamespace(synchronize=lambda: None), []

        def send(next_first_rank_mb_id, mbs, queue, pp_outputs):
            if mbs[next_first_rank_mb_id] is not None:
                log.append(("send", queue.popleft()[1]))
            return []

        s._pp_launch_batch = launch
        s._pp_send_recv_and_preprocess_output_tensors = exchange
        s._pp_send_output_to_next_stage = send
        s._pp_commit_send_output_work_and_preprocess_output_tensors = partial(
            pp_output_send_before_launch.send_older_outputs_before_launch,
            Scheduler._pp_commit_send_output_work_and_preprocess_output_tensors,
            s,
        )
        s._pp_send_deferred_output = partial(
            pp_output_send_before_launch.skip_send_sent_before_launch,
            Scheduler._pp_send_deferred_output,
            s,
        )
        return s, Scheduler.event_loop_pp

    def _run(self, depth):
        log = []
        scheduler, event_loop_pp = self._stage(log)
        with (
            get_parallel().override(pp_rank=1, pp_size=2, pp_async_batch_depth=depth),
            envs.SGLANG_PP_COMM_OVERLAP.override(False),
            self.assertRaises(_StopLoop),
        ):
            pp_output_send_before_launch.mark_event_loop_pp(event_loop_pp, scheduler)
        return [entry for entry in log if entry[0] != "exchange"]

    def test_depth_two_send_order(self):
        self.assertEqual(
            self._run(2),
            [
                ("launch", "b0"),
                ("launch", "b1"),
                # b0's forward is older than b1's, the newest launch: send first.
                ("send", "b0"),
                ("launch", "b2"),
                # Idle iteration: b1 is older than b2, still the newest launch.
                ("send", "b1"),
                # b2 is the newest forward: send after the launch.
                ("launch", "b4"),
                ("send", "b2"),
            ],
        )

    def test_depth_one_sends_after_every_launch(self):
        # Three slots: iteration i sends the outputs of slot (i + 2) % 3.
        self.assertEqual(
            self._run(1),
            [
                ("launch", "b0"),
                ("launch", "b1"),
                ("send", "b0"),
                ("launch", "b2"),
                ("send", "b1"),
                ("send", "b2"),
                ("launch", "b4"),
                ("send", "b4"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
