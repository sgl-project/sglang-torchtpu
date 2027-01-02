"""The point-to-point pipeline hand-off (sglang_tpu/pp_buffered.py) over a fake
in-process transport."""

import contextlib
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import enter_scope, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch  # noqa: E402

from sglang.srt.layers.aux_hidden_states import (  # noqa: E402
    AUX_HIDDEN_STATES_PROXY_KEY,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (  # noqa: E402
    SpecAuxHiddenStateConfig,
)
from sglang_tpu import pp_scheduler  # noqa: E402
from sglang_tpu import pp_wire  # noqa: E402
from sglang_tpu.compilation.bucketer import Bucketer  # noqa: E402
from sglang_tpu.compilation.compiled_forward_shim import (  # noqa: E402
    _fit_pp_proxy_rows,
)
from sglang_tpu.compilation.decoder_compile_policy import (  # noqa: E402
    DecoderTpuCompilePolicy,
)
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.hooks.pp_buffered_kv_budget import (  # noqa: E402
    reserve_pp_buffered_handoff,
)
from sglang_tpu.pp_buffered import (  # noqa: E402
    _MAX_RECEIVES,
    _POST_LOG_EVERY,
    PPBufferedHandoff,
    Transport,
    hbm_reserve_bytes,
)
from sglang_tpu.scheduler_extension import TpuSchedulerExtension  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN = 4


class _Done:
    def wait(self):
        return True


class FakeNet:
    """Posted receives of every rank, matched by (src, dst, tag)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.posted = {}
        self.sent_tags = []
        # Received tensors whose data has landed, by id. The tensors are kept
        # so their ids cannot be reused by later landing buffers.
        self.landed = {}


class FakeFence:
    def __init__(self, log):
        self.log = log

    def synchronize(self):
        self.log.append(self)

    def query(self):
        # Not known to have passed: a post past the bound waits on it.
        return False


class FakeTransport(Transport):
    def __init__(self, net, rank, *, send_gate=None):
        super().__init__()
        self.net = net
        self.rank = rank
        self.send_gate = send_gate
        self.synced = []
        self.flushed_all = 0
        self.checked = []
        self.fail_check = False

    def recv_list(self, tensors, src, tag):
        with self.net.cv:
            key = (src, self.rank, tag)
            assert key not in self.net.posted, key
            self.net.posted[key] = list(tensors)
            self.net.cv.notify_all()
        return _Done()

    def send_list(self, tensors, dst, tag):
        if self.send_gate is not None:
            self.send_gate.wait()
        key = (self.rank, dst, tag)
        with self.net.cv:
            # A send returns once the receiver has posted: the credit.
            self.net.cv.wait_for(lambda: key in self.net.posted, timeout=10)
            targets = self.net.posted.pop(key)
            assert len(targets) == len(tensors), (len(targets), len(tensors))
            for target, tensor in zip(targets, tensors):
                assert target.shape == tensor.shape, (target.shape, tensor.shape)
                target.copy_(tensor)
                self.net.landed[id(target)] = target
            self.net.sent_tags.append((self.rank, dst, tag))
            self.net.cv.notify_all()
        return _Done()

    def wait_landed(self, tensor):
        with self.net.cv:
            assert self.net.cv.wait_for(
                lambda: self.net.landed.get(id(tensor)) is tensor, timeout=10
            )

    def landing_buffer(self, shape, dtype, device):
        return torch.zeros(shape, dtype=dtype, device=device)

    def flush(self, tensors):
        list(tensors)

    def materialize(self, tensors):
        list(tensors)

    def flush_all(self):
        self.flushed_all += 1

    def fence(self):
        return FakeFence(self.synced)

    def check_free(self, nbytes, device):
        self.checked.append(nbytes)
        if self.fail_check:
            raise RuntimeError("RESOURCE_EXHAUSTED: out of HBM")


def make_handoff(
    rank, size, net, *, num_aux=0, depth=2, max_rows=64, aux_dtype=None, **kw
):
    return PPBufferedHandoff(
        rank=rank,
        size=size,
        pp_ranks=tuple(range(10, 10 + size)),
        hidden=HIDDEN,
        num_aux=num_aux,
        dtype=torch.float32,
        aux_dtype=aux_dtype,
        device=torch.device("cpu"),
        max_rows=max_rows,
        depth=depth,
        transport=FakeTransport(net, 10 + rank, **kw),
    )


def outgoing(rank, step, rows, num_aux, aux_dtype=torch.float32):
    tensors = {
        "hidden_states": torch.full((rows, HIDDEN), float(100 * rank + step)),
        # The handoff sends the sum, so a residual must be added in.
        "residual": torch.ones((rows, HIDDEN)),
    }
    if num_aux:
        tensors[AUX_HIDDEN_STATES_PROXY_KEY] = torch.full(
            (rows, HIDDEN * num_aux), float(-(100 * rank + step)), dtype=aux_dtype
        )
    return tensors


def run_stage(handoff, schedule, num_aux, received, errors):
    aux_dtype = handoff.aux_dtype
    try:
        if not handoff.probe():
            raise AssertionError(f"stage {handoff.rank}: self-test failed")
        for step, rows in enumerate(schedule):
            handoff.begin_iteration(rows is not None)
            if rows is None:
                handoff.end_iteration(None)
                continue
            got = handoff.receive(rows)
            if got is not None:
                received.append((step, got))
            out = None
            if handoff.rank != handoff.last:
                out = outgoing(handoff.rank, step, rows, num_aux, aux_dtype)
            handoff.end_iteration(out)
        handoff.close()
    except BaseException as exc:  # surfaced by the test thread
        errors.append(exc)


class TestPPBufferedHandoffPipeline(unittest.TestCase):
    def _run(self, size, schedule, num_aux=0, depth=2, aux_dtype=None):
        net = FakeNet()
        handoffs = [
            make_handoff(
                r, size, net, num_aux=num_aux, depth=depth, aux_dtype=aux_dtype
            )
            for r in range(size)
        ]
        received = [[] for _ in range(size)]
        errors = []
        threads = [
            threading.Thread(
                target=run_stage,
                args=(handoffs[r], schedule, num_aux, received[r], errors),
            )
            for r in range(size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "a stage hung")
        self.assertEqual(errors, [])
        self.assertEqual(net.posted, {}, "receives left unmatched")
        return handoffs, received, net

    def test_each_stage_gets_the_previous_stage_output(self):
        schedule = [16, None, 64, 8, None, None, 32, 16, 16, 64, 8]
        handoffs, received, net = self._run(4, schedule)
        steps = [s for s, rows in enumerate(schedule) if rows is not None]
        self.assertEqual(received[0], [])
        for rank in range(1, 4):
            self.assertEqual([s for s, _ in received[rank]], steps)
            for step, got in received[rank]:
                rows = schedule[step]
                self.assertEqual(tuple(got["hidden_states"].shape), (rows, HIDDEN))
                want = float(100 * (rank - 1) + step) + 1.0
                self.assertTrue(torch.all(got["hidden_states"] == want))
                self.assertTrue(torch.all(got["residual"] == 0))
        for handoff in handoffs[:-1]:
            self.assertEqual(handoff.sent, len(steps))
        # Transfer 1 is the self-test; forward k travels as transfer k + 1.
        self.assertEqual(
            sorted(tag for src, dst, tag in net.sent_tags if src == 10),
            list(range(1, 2 + len(steps))),
        )

    def test_zero_residual_is_one_tensor_per_row_count(self):
        schedule = [16, 32, 16, 16]
        _, received, _ = self._run(2, schedule)
        residuals = [got["residual"] for _, got in received[1]]
        self.assertIs(residuals[0], residuals[2])
        self.assertIs(residuals[0], residuals[3])
        self.assertIsNot(residuals[0], residuals[1])
        self.assertIsNone(residuals[0]._base)

    def test_aux_slots_travel_with_the_activations(self):
        schedule = [8, 16, 8]
        _, received, net = self._run(3, schedule, num_aux=2)
        for rank in (1, 2):
            for step, got in received[rank]:
                aux = got[AUX_HIDDEN_STATES_PROXY_KEY]
                self.assertEqual(tuple(aux.shape), (schedule[step], 2 * HIDDEN))
                self.assertTrue(torch.all(aux == -float(100 * (rank - 1) + step)))
        # Both tensors of a transfer go in one call (the self-test included).
        self.assertEqual(
            len([t for t in net.sent_tags if t[0] == 10]), len(schedule) + 1
        )

    def test_aux_slots_keep_their_own_dtype(self):
        schedule = [8, 16]
        _, received, _ = self._run(2, schedule, num_aux=1, aux_dtype=torch.bfloat16)
        for step, got in received[1]:
            self.assertEqual(got["hidden_states"].dtype, torch.float32)
            aux = got[AUX_HIDDEN_STATES_PROXY_KEY]
            self.assertEqual(aux.dtype, torch.bfloat16)
            self.assertTrue(torch.all(aux == -float(step)))

    def test_depth_one_still_completes(self):
        self._run(4, [8] * 12, depth=1)


class TestPPBufferedHandoffBounds(unittest.TestCase):
    def test_receives_outstanding_are_bounded(self):
        """The last stage waits on the oldest forward's fence before posting
        a receive that would exceed the device's receive flags."""
        net = FakeNet()
        handoff = make_handoff(1, 2, net)
        # Nothing sends here; on a device the host never waits for landing.
        handoff._transport.wait_landed = lambda tensor: None
        for step in range(12):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)
            self.assertLessEqual(len(handoff._landing), _MAX_RECEIVES)
        # Twelve receives, at most seven outstanding at a post: the oldest
        # five fences were waited on.
        self.assertEqual(len(handoff._transport.synced), 12 - _MAX_RECEIVES)
        self.assertEqual(handoff._transport.flushed_all, 12)

    def test_an_aux_transfer_takes_one_receive_flag(self):
        """Both tensors of a transfer are posted in one call, so the hidden
        states and the aux slots together count once against the flags."""
        net = FakeNet()
        handoff = make_handoff(1, 2, net, num_aux=1)
        handoff._transport.wait_landed = lambda tensor: None
        for _ in range(12):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)
        self.assertEqual(len(handoff._transport.synced), 12 - _MAX_RECEIVES)
        self.assertEqual(len(net.posted), 12)
        self.assertTrue(all(len(posted) == 2 for posted in net.posted.values()))

    def test_send_queue_blocks_at_depth(self):
        net = FakeNet()
        gate = threading.Event()
        handoff = make_handoff(0, 2, net, depth=2, send_gate=gate)
        # Post the next stage's receives up front (no self-test here, so the
        # forwards are transfers 1 to 3).
        peer = FakeTransport(net, 11)
        for transfer in range(1, 4):
            peer.recv_list([torch.empty((8, HIDDEN))], src=10, tag=transfer)
        queued = []

        def produce():
            for step in range(3):
                handoff.begin_iteration(True)
                handoff.receive(8)
                handoff.end_iteration(outgoing(0, step, 8, 0))
                queued.append(step)

        producer = threading.Thread(target=produce)
        producer.start()
        producer.join(timeout=0.5)
        # Two queued, the third waits for room.
        self.assertTrue(producer.is_alive())
        self.assertEqual(queued, [0, 1])
        gate.set()
        producer.join(timeout=10)
        self.assertEqual(queued, [0, 1, 2])
        handoff.close()
        self.assertEqual(handoff.sent, 3)

    def test_deferred_send_backpressure_allows_retirement_before_wait(self):
        net = FakeNet()
        gate = threading.Event()
        handoff = make_handoff(0, 2, net, depth=2, send_gate=gate)
        peer = FakeTransport(net, 11)
        for transfer in range(1, 4):
            peer.recv_list([torch.empty((8, HIDDEN))], src=10, tag=transfer)
        queued = threading.Event()
        retired = threading.Event()

        def produce():
            for step in range(3):
                handoff.begin_iteration(True)
                handoff.end_iteration(outgoing(0, step, 8, 0), wait_for_room=step < 2)
            queued.set()
            handoff.wait_send_slot()
            retired.set()

        producer = threading.Thread(target=produce)
        producer.start()
        try:
            self.assertTrue(queued.wait(timeout=10))
            self.assertFalse(retired.wait(timeout=0.1))
        finally:
            gate.set()
            producer.join(timeout=10)
            handoff.close()
        self.assertTrue(retired.is_set())
        self.assertEqual(handoff.sent, 3)

    def test_aux_of_another_dtype_is_refused(self):
        handoff = make_handoff(0, 2, FakeNet(), num_aux=1, aux_dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            handoff.merge(outgoing(0, 0, 8, 1, aux_dtype=torch.float32))

    def test_residual_is_optional(self):
        handoff = make_handoff(0, 2, FakeNet(), num_aux=1)
        tensors = outgoing(0, 3, 8, 1)
        summed = handoff.merge(tensors)
        self.assertTrue(torch.equal(summed[0], torch.full((8, HIDDEN), 4.0)))
        for residual in ("missing", None):
            without = dict(tensors)
            if residual == "missing":
                del without["residual"]
            else:
                without["residual"] = None
            merged = handoff.merge(without)
            self.assertTrue(torch.equal(merged[0], tensors["hidden_states"]))
            self.assertTrue(
                torch.equal(merged[1], tensors[AUX_HIDDEN_STATES_PROXY_KEY])
            )
        with self.assertRaises(ValueError):
            handoff.merge({"residual": tensors["residual"]})

    def test_post_time_log_covers_one_window(self):
        handoff = make_handoff(1, 2, FakeNet())
        with self.assertLogs("sglang_tpu.pp_buffered", level="INFO") as logs:
            # One slow post in the first window, then a fast second window.
            handoff._note_post(0.050)
            for _ in range(2 * _POST_LOG_EVERY - 1):
                handoff._note_post(0.001)
        lines = [m for m in (r.getMessage() for r in logs.records) if "posted" in m]
        self.assertEqual(len(lines), 2)
        self.assertIn("50.000 ms max", lines[0])
        self.assertIn("1.000 ms max", lines[1])
        self.assertIn("1.000 ms mean", lines[1])

    def test_post_time_log_counts_threaded_posts_in_their_window(self):
        handoff = make_handoff(1, 2, FakeNet())
        with self.assertLogs("sglang_tpu.pp_buffered", level="INFO") as logs:
            # The window's last post is the threaded one: it counts in this
            # window's line, not the next.
            for _ in range(_POST_LOG_EVERY - 1):
                handoff._note_post(0.001)
            handoff._note_post(0.001, threaded=True)
            for _ in range(_POST_LOG_EVERY):
                handoff._note_post(0.001)
        lines = [m for m in (r.getMessage() for r in logs.records) if "posted" in m]
        self.assertIn("1 of them on the posting thread", lines[0])
        self.assertIn("0 of them on the posting thread", lines[1])

    def test_rows_outside_the_buffer_are_refused(self):
        handoff = make_handoff(1, 2, FakeNet(), max_rows=32)
        handoff.begin_iteration(True)
        with self.assertRaises(RuntimeError):
            handoff.receive(64)

    def test_receive_outside_a_batch_iteration_is_refused(self):
        handoff = make_handoff(1, 2, FakeNet())
        handoff.begin_iteration(False)
        with self.assertRaises(RuntimeError):
            handoff.receive(8)

    def test_send_failure_surfaces_on_the_scheduler_thread(self):
        net = FakeNet()
        handoff = make_handoff(0, 2, net)
        handoff._transport.send_list = Mock(side_effect=RuntimeError("link down"))
        handoff.begin_iteration(True)
        handoff.receive(8)
        handoff.end_iteration(outgoing(0, 0, 8, 0))
        with self.assertRaises(RuntimeError):
            handoff.close()


class TestWireShape(unittest.TestCase):
    def test_widths_off_128_travel_128_wide(self):
        self.assertEqual(PPBufferedHandoff._wire_shape(512, 2880), (11520, 128))
        # Aligned widths travel 128 wide too: XLA might lay them out
        # column-major at the same byte size, which would scramble silently.
        self.assertEqual(PPBufferedHandoff._wire_shape(512, 2048), (8192, 128))
        # Not a whole number of 128-wide rows: sent as is.
        self.assertEqual(PPBufferedHandoff._wire_shape(16, 4), (16, 4))

    def test_round_trip_keeps_values_and_owns_storage(self):
        handoff = make_handoff(1, 2, FakeNet())
        x = torch.arange(64 * HIDDEN, dtype=torch.float32).reshape(64, HIDDEN)
        wire = handoff._to_wire(x)
        self.assertEqual(tuple(wire.shape), (2, 128))
        self.assertIsNone(wire._base)
        back = handoff._from_wire(wire, 64, HIDDEN)
        self.assertTrue(torch.equal(back, x))
        self.assertIsNone(back._base)


class TestWarmup(unittest.TestCase):
    def _programs(self, rank, size):
        handoff = make_handoff(rank, size, FakeNet(), num_aux=1)
        flushed = []
        handoff._transport.flush = lambda tensors: flushed.extend(
            tuple(x.shape) for x in tensors
        )
        handoff.warmup_merge([16, 64, 128])
        return flushed

    def test_every_bucket_compiles_its_wire_programs(self):
        """A middle stage warms the outgoing sum and wire copy and the copy
        back from the wire for each bucket up to its buffer (64 rows)."""
        shapes = self._programs(1, 3)
        # Send side: hidden [rows, 4] and aux [rows, 4]; 16 x 4 is not a whole
        # number of 128-wide rows and travels as it is.
        self.assertEqual(shapes.count((16, 4)), 4)
        self.assertEqual(shapes.count((2, 128)), 2)
        # Receive side rebuilds [64, 4] from the wire for both tensors.
        self.assertEqual(shapes.count((64, 4)), 2)
        self.assertNotIn((128, 4), shapes)

    def test_first_and_last_stages_warm_only_their_side(self):
        first = self._programs(0, 3)
        last = self._programs(2, 3)
        self.assertIn((2, 128), first)
        self.assertNotIn((64, 4), first)
        self.assertIn((64, 4), last)
        self.assertNotIn((2, 128), last)


class TestHbmReserve(unittest.TestCase):
    def test_worst_case_counts_receives_sends_and_zero_residuals(self):
        # GPT-OSS-120B PP8 at 16384 rows: 7 receives + 3 sends of 94 MiB, plus
        # one zero residual per bucket (512..16384 tokens, 8..64 requests).
        transfer = 16384 * 2880 * 2
        zero_rows = 512 + 1024 + 2048 + 4096 + 8192 + 16384 + 8 + 16 + 32 + 64
        args = dict(
            # A middle stage receives and sends.
            rank=3,
            size=8,
            max_rows=16384,
            hidden=2880,
            dtype=torch.bfloat16,
            aux_dtype=torch.bfloat16,
            depth=2,
            zero_residual_rows=zero_rows,
        )
        plain = hbm_reserve_bytes(num_aux=0, **args)
        self.assertEqual(plain, 10 * transfer + zero_rows * 2880 * 2)
        self.assertAlmostEqual(plain / (1 << 30), 1.05, places=2)
        # Three Eagle3 aux slots travel in the same transfers.
        self.assertEqual(
            hbm_reserve_bytes(num_aux=3, **args), 40 * transfer + zero_rows * 2880 * 2
        )

    def test_start_up_check_allocates_the_worst_case(self):
        handoff = make_handoff(1, 2, FakeNet(), max_rows=64, depth=2)
        checked = handoff.check_hbm(zero_residual_rows=96)
        self.assertEqual(checked, handoff.reserve_bytes(96))
        self.assertEqual(handoff._transport.checked, [checked])

    def test_an_mhc_hand_off_carries_the_aux_slots_at_the_hidden_size(self):
        handoff = PPBufferedHandoff(
            rank=1,
            size=3,
            pp_ranks=(10, 11, 12),
            hidden=4 * HIDDEN,
            aux_hidden=HIDDEN,
            num_aux=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            max_rows=64,
            depth=2,
            transport=FakeTransport(FakeNet(), 11),
        )
        self.assertEqual(handoff.widths, (4 * HIDDEN, 2 * HIDDEN))
        # _MAX_RECEIVES landings + depth + 1 outgoing, each 64 rows of both.
        self.assertEqual(
            handoff.reserve_bytes(0),
            (_MAX_RECEIVES + 3) * 64 * (4 * HIDDEN + 2 * HIDDEN) * 4,
        )

    def test_start_up_check_fails_with_the_size_it_needs(self):
        handoff = make_handoff(1, 2, FakeNet(), max_rows=64)
        handoff._transport.fail_check = True
        with self.assertRaisesRegex(RuntimeError, "worst case of .* GiB"):
            handoff.check_hbm(zero_residual_rows=96)

    def _stage_reserves(self, size, **overrides):
        args = dict(
            size=size,
            max_rows=64,
            hidden=HIDDEN,
            num_aux=2,
            dtype=torch.float32,
            aux_dtype=torch.bfloat16,
            depth=2,
            zero_residual_rows=96,
        )
        args.update(overrides)
        return [hbm_reserve_bytes(rank=rank, **args) for rank in range(size)]

    def test_each_stage_reserves_what_its_hand_off_can_hold(self):
        """The first stage posts no receives: no landing buffers and no zero
        residuals. The last stage sends nothing: no outgoing transfers."""
        transfer = 64 * (HIDDEN * 4 + 2 * HIDDEN * 2)
        zero = 96 * HIDDEN * 4
        first, *middle, last = self._stage_reserves(4)
        self.assertEqual(first, 3 * transfer)
        self.assertEqual(middle, [(_MAX_RECEIVES + 3) * transfer + zero] * 2)
        self.assertEqual(last, _MAX_RECEIVES * transfer + zero)
        # Together the two ends hold what one middle stage does.
        self.assertEqual(first + last, middle[0])

    def test_send_depth_changes_only_the_stages_that_send(self):
        shallow = self._stage_reserves(3, depth=1)
        deep = self._stage_reserves(3, depth=4)
        transfer = 64 * (HIDDEN * 4 + 2 * HIDDEN * 2)
        self.assertEqual(
            [d - s for d, s in zip(deep, shallow)], [3 * transfer, 3 * transfer, 0]
        )

    def test_two_stages_are_a_first_and_a_last(self):
        transfer = 64 * (HIDDEN * 4 + 2 * HIDDEN * 2)
        first, last = self._stage_reserves(2)
        self.assertEqual(first, 3 * transfer)
        self.assertEqual(last, _MAX_RECEIVES * transfer + 96 * HIDDEN * 4)

    def test_a_stage_outside_the_pipeline_is_refused(self):
        for rank in (-1, 3):
            with (
                self.subTest(rank=rank),
                self.assertRaisesRegex(ValueError, "pipeline stages"),
            ):
                hbm_reserve_bytes(
                    rank=rank,
                    size=3,
                    max_rows=64,
                    hidden=HIDDEN,
                    num_aux=0,
                    dtype=torch.float32,
                    aux_dtype=torch.float32,
                    depth=2,
                    zero_residual_rows=0,
                )

    def test_start_up_check_uses_the_stage_bound(self):
        """check_hbm asks for the bytes the KV budget left for this stage, and
        a shortfall names the receives and sends the stage can hold."""
        transfer = 64 * HIDDEN * 4
        zero = 96 * HIDDEN * 4
        want = {
            0: (3 * transfer, "0 receives and 3 sends"),
            1: ((_MAX_RECEIVES + 3) * transfer + zero, "7 receives and 3 sends"),
            2: (_MAX_RECEIVES * transfer + zero, "7 receives and 0 sends"),
        }
        for rank, (nbytes, counts) in want.items():
            with self.subTest(rank=rank):
                handoff = make_handoff(rank, 3, FakeNet(), max_rows=64, depth=2)
                self.assertEqual(handoff.check_hbm(zero_residual_rows=96), nbytes)
                self.assertEqual(handoff._transport.checked, [nbytes])
                handoff._transport.fail_check = True
                with self.assertRaisesRegex(RuntimeError, counts):
                    handoff.check_hbm(zero_residual_rows=96)


class CountingTransport(FakeTransport):
    """Counts the bytes of the landing buffers a stage posts and of the
    transfers it sends."""

    def __init__(self, net, rank):
        super().__init__(net, rank)
        self.landing_bytes = 0
        self.sent_bytes = 0

    def landing_buffer(self, shape, dtype, device):
        buffer = super().landing_buffer(shape, dtype, device)
        self.landing_bytes += buffer.numel() * buffer.element_size()
        return buffer

    def send_list(self, tensors, dst, tag):
        self.sent_bytes += sum(x.numel() * x.element_size() for x in tensors)
        return super().send_list(tensors, dst, tag)


class TestStageHoldsOnlyItsSide(unittest.TestCase):
    """What the per-stage reserve leaves out is memory the stage never
    allocates: a pipeline run over every bucket, with the transports counting."""

    BUCKETS = (8, 16, 32, 64)

    def _run(self, size, num_aux=2):
        net = FakeNet()
        handoffs = [
            PPBufferedHandoff(
                rank=rank,
                size=size,
                pp_ranks=tuple(range(10, 10 + size)),
                hidden=HIDDEN,
                num_aux=num_aux,
                dtype=torch.float32,
                device=torch.device("cpu"),
                max_rows=64,
                depth=2,
                transport=CountingTransport(net, 10 + rank),
            )
            for rank in range(size)
        ]
        schedule = [*self.BUCKETS, None, *reversed(self.BUCKETS)]
        errors = []
        threads = [
            threading.Thread(
                target=run_stage, args=(handoff, schedule, num_aux, [], errors)
            )
            for handoff in handoffs
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "a stage hung")
        self.assertEqual(errors, [])
        return handoffs

    def test_first_stage_allocates_no_landing_buffers_or_zero_residuals(self):
        for size in (2, 4):
            with self.subTest(size=size):
                first = self._run(size)[0]
                self.assertEqual(first._transport.landing_bytes, 0)
                self.assertEqual(first._zero_residuals, {})
                self.assertEqual(len(first._landing), 0)
                self.assertGreater(first._transport.sent_bytes, 0)

    def test_last_stage_queues_and_sends_nothing(self):
        for size in (2, 4):
            with self.subTest(size=size):
                last = self._run(size)[-1]
                self.assertEqual(last._transport.sent_bytes, 0)
                self.assertEqual(last.sent, 0)
                self.assertEqual(len(last._sends), 0)
                # The send thread starts with the first queued transfer.
                self.assertIsNone(last._thread)
                self.assertGreater(last._transport.landing_bytes, 0)

    def test_receiving_stages_keep_one_zero_residual_per_bucket(self):
        """The zero-residual term: a stage that receives ends up holding one
        per row count, zero_residual_rows rows in all."""
        handoffs = self._run(3)
        held = sum(self.BUCKETS) * HIDDEN * 4
        for handoff in handoffs[1:]:
            zeros = handoff._zero_residuals.values()
            self.assertEqual(sum(z.numel() * z.element_size() for z in zeros), held)
            # The stage's reserve counts exactly these on top of its transfers.
            self.assertEqual(
                handoff.reserve_bytes(sum(self.BUCKETS)) - handoff.reserve_bytes(0),
                held,
            )


class TestKvBudgetReserve(unittest.TestCase):
    def _kvc(self, *, pp_size=8, pp_rank=3, is_draft_worker=False):
        return SimpleNamespace(
            pp_size=pp_size,
            pp_group=SimpleNamespace(rank_in_group=pp_rank, world_size=pp_size),
            is_draft_worker=is_draft_worker,
            model=SimpleNamespace(),
            model_config=SimpleNamespace(context_len=4096, hidden_size=16),
            model_dtype=torch.bfloat16,
            server_args=SimpleNamespace(),
            spec_aux_config=SpecAuxHiddenStateConfig(),
        )

    def test_buffered_handoff_takes_its_worst_case_off_the_kv_budget(self):
        original = Mock(return_value=10 << 30)
        with (
            tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True),
            patch.object(
                pp_scheduler, "buffered_handoff_reserve_bytes", return_value=1 << 30
            ) as reserve,
        ):
            self.assertEqual(
                reserve_pp_buffered_handoff(original, self._kvc()), 9 << 30
            )
        reserve.assert_called_once()
        # The reserve is the one of this stage of the pipeline.
        self.assertEqual(reserve.call_args.kwargs["pp_rank"], 3)
        self.assertEqual(reserve.call_args.kwargs["pp_size"], 8)

    def test_each_stage_takes_its_own_reserve_off_its_budget(self):
        """The first stage gives up only its queued sends and the last only
        its landing buffers and zero residuals; a middle stage both."""
        buckets = (
            Bucketer(name="Token", buckets=[64, 256]),
            Bucketer(name="Bs", buckets=[1, 32]),
        )
        transfer = 256 * 16 * 2
        zero = (64 + 256 + 1 + 32) * 16 * 2
        reserves = {0: 3 * transfer, 3: 10 * transfer + zero, 7: 7 * transfer + zero}
        left = {}
        with (
            tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True),
            tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.override(2),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.forward_bucketers",
                return_value=buckets,
            ),
        ):
            for rank, reserved in reserves.items():
                with self.subTest(rank=rank):
                    original = Mock(return_value=1 << 30)
                    left[rank] = reserve_pp_buffered_handoff(
                        original, self._kvc(pp_rank=rank)
                    )
                    self.assertEqual(left[rank], (1 << 30) - reserved)
        # The ends keep more of their budget than a middle stage does.
        self.assertGreater(left[0], left[7])
        self.assertGreater(left[7], left[3])

    def test_budget_is_unchanged_without_the_switch_one_stage_or_for_a_draft(self):
        cases = [
            (False, self._kvc()),
            (True, self._kvc(pp_size=1)),
            (True, self._kvc(is_draft_worker=True)),
        ]
        for switch, kvc in cases:
            with (
                self.subTest(switch=switch, pp=kvc.pp_size, draft=kvc.is_draft_worker),
                tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(switch),
                patch.object(pp_scheduler, "buffered_handoff_reserve_bytes") as reserve,
            ):
                original = Mock(return_value=10 << 30)
                self.assertEqual(reserve_pp_buffered_handoff(original, kvc), 10 << 30)
                reserve.assert_not_called()

    def test_reserve_uses_the_forward_buckets_and_transfer_dtype(self):
        kvc = self._kvc()
        kvc.model = SimpleNamespace(pp_transfer_dtype=torch.float32)
        buckets = (
            Bucketer(name="Token", buckets=[64, 256]),
            Bucketer(name="Bs", buckets=[1, 32]),
        )
        with patch(
            "sglang_tpu.compilation.decoder_compile_policy.forward_bucketers",
            return_value=buckets,
        ):
            got = pp_scheduler.buffered_handoff_reserve_bytes(
                pp_rank=kvc.pp_group.rank_in_group,
                pp_size=kvc.pp_size,
                model=kvc.model,
                model_config=kvc.model_config,
                model_dtype=kvc.model_dtype,
                server_args=kvc.server_args,
                spec_aux_config=kvc.spec_aux_config,
            )
        # 256 rows of 16 fp32 columns, 7 receives + 3 sends; zeros for 64+256+1+32 rows.
        self.assertEqual(got, 10 * 256 * 16 * 4 + (64 + 256 + 1 + 32) * 16 * 4)

    def test_reserve_of_an_mhc_model_sizes_the_aux_slots_at_the_hidden_size(self):
        """The activations are every mHC stream wide; each relayed Eagle3 slot
        is one hidden state."""
        kvc = self._kvc()
        kvc.model = SimpleNamespace(relays_pp_aux_hidden_states=True)
        kvc.model_config = SimpleNamespace(
            context_len=4096, hidden_size=16, hc_hidden_size=64
        )
        kvc.spec_aux_config = SpecAuxHiddenStateConfig(
            eagle_use_aux_hidden_state=True, eagle_aux_hidden_state_layer_ids=[1, 2, 3]
        )
        buckets = (
            Bucketer(name="Token", buckets=[64, 256]),
            Bucketer(name="Bs", buckets=[1, 32]),
        )
        with patch(
            "sglang_tpu.compilation.decoder_compile_policy.forward_bucketers",
            return_value=buckets,
        ):
            got = pp_scheduler.buffered_handoff_reserve_bytes(
                pp_rank=kvc.pp_group.rank_in_group,
                pp_size=kvc.pp_size,
                model=kvc.model,
                model_config=kvc.model_config,
                model_dtype=kvc.model_dtype,
                server_args=kvc.server_args,
                spec_aux_config=kvc.spec_aux_config,
            )
        # 256 rows of 64 bf16 activation columns plus 3 x 16 bf16 aux columns,
        # 7 receives + 3 sends; zeros (activations only) for 64+256+1+32 rows.
        self.assertEqual(
            got, 10 * 256 * (64 + 3 * 16) * 2 + (64 + 256 + 1 + 32) * 64 * 2
        )


class TestPPBufferedHandoffProbe(unittest.TestCase):
    def test_probe_checks_the_sender(self):
        net = FakeNet()
        handoffs = [make_handoff(r, 3, net, num_aux=1) for r in range(3)]
        verdicts = [None] * 3

        def probe(r):
            verdicts[r] = handoffs[r].probe()

        threads = [threading.Thread(target=probe, args=(r,)) for r in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(verdicts, [True, True, True])
        self.assertTrue(all(handoff.transfers == 1 for handoff in handoffs))

    def test_probe_pattern_is_exact_and_distinct_on_large_worlds(self):
        handoff = make_handoff(0, 2, FakeNet())
        patterns = {}
        for rank in range(256):
            pattern = handoff._probe_pattern(rank, 64, 256, torch.bfloat16)
            # Every value is a step of 1/128 in [1, 2), exact in bfloat16.
            steps = (pattern.double() - 1) * 128
            self.assertTrue(torch.equal(steps, steps.round()), rank)
            self.assertTrue(torch.all((steps >= 0) & (steps < 128)), rank)
            patterns[rank] = pattern
        for rank in range(256):
            for other in range(rank + 1, min(rank + 128, 256)):
                self.assertFalse(torch.equal(patterns[rank], patterns[other]))
        # A transposed square block does not compare equal.
        square = handoff._probe_pattern(15, 128, 128, torch.float32)
        self.assertFalse(torch.equal(square, square.t()))
        # A tile permutation does not compare equal.
        wide = handoff._probe_pattern(3, 256, 512, torch.float32)
        swapped = pp_wire.from_wire_tiles(
            pp_wire.to_wire_tiles(wide, pp_wire.ROW),
            rows=256,
            width=512,
            order=pp_wire.COL,
        )
        self.assertFalse(torch.equal(swapped, wide))
        # bfloat16: tiles 16 row tiles or 1 column tile apart still differ.
        narrow = handoff._probe_pattern(3, 256, 512, torch.bfloat16)
        self.assertFalse(torch.equal(narrow[:128], narrow[128:]))
        self.assertFalse(torch.equal(narrow[:, :128], narrow[:, 128:256]))


class TestPostingThread(unittest.TestCase):
    @staticmethod
    def _recording(handoff):
        """Record which thread posts each receive. No sender here: what is
        tested is where the post runs, not the data."""
        posted_on = []
        recv_list = handoff._transport.recv_list

        def record_thread(tensors, src, tag):
            posted_on.append(threading.current_thread().name)
            return recv_list(tensors, src, tag)

        handoff._transport.recv_list = record_thread
        handoff._transport.wait_landed = lambda tensor: None
        return posted_on

    @staticmethod
    def _gate_fences(handoff):
        gate = threading.Event()

        class GatedFence:
            def __init__(self, log):
                self.log = log

            def synchronize(self):
                gate.wait(10)
                self.log.append(self)

            def query(self):
                return gate.is_set()

        handoff._transport.fence = lambda: GatedFence(handoff._transport.synced)
        return gate

    def test_post_without_a_fence_wait_runs_inline(self):
        handoff = make_handoff(1, 2, FakeNet())
        posted_on = self._recording(handoff)
        handoff.begin_iteration(True)
        pending = handoff.post_receive(8)
        self.assertTrue(callable(pending))
        tensors = pending()
        self.assertEqual(tuple(tensors["hidden_states"].shape), (8, HIDDEN))
        self.assertEqual(posted_on, [threading.current_thread().name])
        self.assertIsNone(handoff._post_thread)

    def test_a_post_that_waits_on_a_fence_runs_on_the_posting_thread(self):
        # With 7 receives outstanding, the next post waits for the oldest
        # forward's fence; it does so on the posting thread, and queuing it
        # returns at once.
        net = FakeNet()
        handoff = make_handoff(1, 2, net)
        posted_on = self._recording(handoff)
        gate = self._gate_fences(handoff)
        for _ in range(_MAX_RECEIVES):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)
        handoff.begin_iteration(True)
        pending = handoff.post_receive(8)
        # The post is held behind the fence, off this thread.
        time.sleep(0.2)
        self.assertEqual(len(net.posted), _MAX_RECEIVES)
        gate.set()
        pending()
        self.assertEqual(len(handoff._transport.synced), 1)
        self.assertEqual(posted_on[-1], "pp-buffered-post")
        self.assertEqual(set(posted_on[:-1]), {threading.current_thread().name})
        handoff.close()

    def test_an_inline_post_failure_raises_at_once(self):
        handoff = make_handoff(1, 2, FakeNet())

        def fail(tensors, src, tag):
            raise RuntimeError("store unavailable")

        handoff._transport.recv_list = fail
        handoff.begin_iteration(True)
        with self.assertRaisesRegex(RuntimeError, "posting transfer 1 failed"):
            handoff.post_receive(8)

    def test_landed_fences_let_the_post_run_inline(self):
        # Seven receives outstanding, but their forwards have all completed:
        # the next post drops those fences without a wait and runs inline.
        handoff = make_handoff(1, 2, FakeNet())
        posted_on = self._recording(handoff)
        gate = self._gate_fences(handoff)
        gate.set()
        for _ in range(_MAX_RECEIVES + 1):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)
        self.assertEqual(set(posted_on), {threading.current_thread().name})
        self.assertEqual(handoff._transport.synced, [])
        self.assertIsNone(handoff._post_thread)

    def test_a_threaded_post_failure_surfaces_on_the_scheduler_thread(self):
        handoff = make_handoff(1, 2, FakeNet())
        self._recording(handoff)
        gate = self._gate_fences(handoff)
        for _ in range(_MAX_RECEIVES):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)

        def fail(tensors, src, tag):
            raise RuntimeError("store unavailable")

        handoff._transport.recv_list = fail
        handoff.begin_iteration(True)
        pending = handoff.post_receive(8)
        gate.set()
        with self.assertRaisesRegex(RuntimeError, "posting transfer 8 failed"):
            pending()
        with self.assertRaisesRegex(RuntimeError, "posting thread failed"):
            handoff.begin_iteration(True)

    def test_launch_waits_for_the_pending_receive(self):
        scheduler = SchedulerPPMixin()
        scheduler.forward_stream_ctx = contextlib.nullcontext()
        scheduler.use_overlap_streams = False
        seen = []

        class Stop(Exception):
            pass

        def run_batch(batch, proxy):
            seen.append(proxy)
            raise Stop

        scheduler.run_batch = run_batch
        tensors = {"hidden_states": torch.ones(2, HIDDEN)}
        with self.assertRaises(Stop):
            scheduler._pp_launch_batch(
                0, SimpleNamespace(reqs=[]), lambda: tensors, [None], None
            )
        self.assertIsInstance(seen[0], PPProxyTensors)
        self.assertIs(seen[0].tensors, tensors)


class TestReceiveProxy(unittest.TestCase):
    def test_scheduler_receive_takes_the_batch_padded_rows(self):
        handoff = make_handoff(1, 2, FakeNet())
        tensors = {"hidden_states": torch.zeros(1)}
        handoff.post_receive = Mock(return_value=lambda: tensors)
        policy = Mock()
        policy.forward_rows.return_value = 128
        scheduler = SchedulerPPMixin()
        scheduler._pp_wave = handoff
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(compile_policy=policy)
        )
        handoff.rows_of = lambda batch: pp_scheduler.pp_forward_rows(
            scheduler.tp_worker.model_runner, batch
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[object(), object()],
            input_ids=torch.zeros(100, dtype=torch.int64),
            extend_num_tokens=100,
            spec_info=None,
        )
        proxy = scheduler._pp_recv_proxy(batch)
        policy.forward_rows.assert_called_once_with(ForwardMode.EXTEND, 100, 2, None)
        handoff.post_receive.assert_called_once_with(128)
        # A pending receive, waited for by _pp_launch_batch.
        self.assertTrue(callable(proxy))
        self.assertIs(proxy(), tensors)

    def test_first_stage_receives_nothing(self):
        handoff = make_handoff(0, 2, FakeNet())
        handoff.begin_iteration(True)
        self.assertIsNone(handoff.receive_batch(object()))

    def test_decode_rows_follow_the_batch_size(self):
        policy = Mock()
        policy.forward_rows.return_value = 8
        model_runner = SimpleNamespace(compile_policy=policy)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            reqs=[object()] * 5,
            input_ids=torch.zeros(40, dtype=torch.int64),
            extend_num_tokens=None,
            spec_info=None,
        )
        self.assertEqual(pp_scheduler.pp_forward_rows(model_runner, batch), 8)
        policy.forward_rows.assert_called_once_with(ForwardMode.DECODE, 5, 5, None)


class TestBufferedHandoffWiring(unittest.TestCase):
    """SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF: what it builds, what it refuses, and the shapes
    the compiled forward is warmed up and checked with."""

    def _scheduler(self):
        policy = DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=[64, 256]),
            b_bucketer=Bucketer(name="Bs", buckets=[1, 32]),
        )
        scheduler = SchedulerPPMixin()
        scheduler.pp_group = SimpleNamespace(
            is_first_rank=False, rank_in_group=1, world_size=2, ranks=[0, 1]
        )
        scheduler.tp_group = SimpleNamespace()
        scheduler.world_group = SimpleNamespace()
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                compile_policy=policy,
                model_config=SimpleNamespace(context_len=4096, hidden_size=16),
                spec_aux_config=SpecAuxHiddenStateConfig(),
                pp_group=scheduler.pp_group,
                model=SimpleNamespace(pp_transfer_dtype=torch.float32),
                dtype=torch.bfloat16,
                device="cpu",
            )
        )
        policy.model_runner = scheduler.tp_worker.model_runner
        scheduler.scheduler_extension = TpuSchedulerExtension()
        scheduler.pp_loop_size = 2
        return scheduler, policy

    def _no_cross_rank_padding(self):
        return (
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            ),
            patch("sglang.srt.layers.cp.base.get_cp_strategy", return_value=None),
        )

    def test_switch_builds_the_buffered_handoff_instead_of_the_wave(self):
        scheduler, _ = self._scheduler()
        dp, cp = self._no_cross_rank_padding()
        with (
            tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True),
            dp,
            cp,
            patch.object(pp_scheduler, "build_pp_buffered_handoff") as handoff,
            patch.object(pp_scheduler, "build_pp_wave") as wave,
        ):
            scheduler._pp_init_wave()
        wave.assert_not_called()
        kwargs = handoff.call_args.kwargs
        self.assertEqual(kwargs["max_rows"], 256)
        self.assertEqual(kwargs["dtype"], torch.float32)
        self.assertEqual(kwargs["aux_dtype"], torch.bfloat16)
        self.assertEqual(kwargs["depth"], 2)
        self.assertTrue(callable(kwargs["rows_of"]))
        # The start-up memory check covers one zero residual per bucket.
        handoff.return_value.check_hbm.assert_called_once_with(64 + 256 + 1 + 32)

    def test_wave_stays_the_default(self):
        scheduler, _ = self._scheduler()
        with (
            # An exported table would need the buffered hand-off.
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
            patch.object(pp_scheduler, "build_pp_buffered_handoff") as handoff,
            patch.object(pp_scheduler, "build_pp_wave") as wave,
        ):
            scheduler._pp_init_wave()
        handoff.assert_not_called()
        wave.assert_called_once()

    def test_a_table_without_the_buffered_handoff_is_refused(self):
        scheduler, _ = self._scheduler()
        runner = scheduler.tp_worker.model_runner
        # An opted-in model at a width the wire carries: the table is enabled.
        runner.model.pp_wire_tiles = True
        runner.model_config.hidden_size = WIDE
        # Enabled, and refused as malformed (the reason is in the message).
        for table, message in (
            ("*:row", r"HANDOFF$"),
            ("0:row", r"HANDOFF \(SGLANG_TPU_PP_WIRE_TILES entry '0:row'"),
        ):
            with (
                tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(False),
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(table),
                patch.object(pp_scheduler, "build_pp_buffered_handoff") as handoff,
                patch.object(pp_scheduler, "build_pp_wave") as wave,
            ):
                with self.assertRaisesRegex(
                    ValueError, "needs SGLANG_TPU_ENABLE_PP_BUFFERED_" + message
                ):
                    scheduler._pp_init_wave()
            handoff.assert_not_called()
            wave.assert_not_called()

    def test_buffered_refuses_dp_attention_and_prefill_cp(self):
        scheduler, _ = self._scheduler()
        for dp_on, cp_strategy, needle in (
            (True, None, "DP attention"),
            (False, object(), "context parallelism"),
        ):
            with (
                self.subTest(needle=needle),
                tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True),
                patch(
                    "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                    return_value=dp_on,
                ),
                patch(
                    "sglang.srt.layers.cp.base.get_cp_strategy",
                    return_value=cp_strategy,
                ),
                patch.object(pp_scheduler, "build_pp_buffered_handoff") as handoff,
            ):
                with self.assertRaisesRegex(NotImplementedError, needle):
                    scheduler._pp_init_wave()
                handoff.assert_not_called()

    def test_shim_takes_exactly_the_padded_rows_under_the_buffered_handoff(self):
        proxy = PPProxyTensors(
            {"hidden_states": torch.zeros(16, 2), "residual": torch.zeros(16, 2)}
        )
        with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True):
            with self.assertRaisesRegex(ValueError, "buffered hand-off"):
                _fit_pp_proxy_rows(proxy, torch.zeros(8), None)
            self.assertIs(_fit_pp_proxy_rows(proxy, torch.zeros(16), None), proxy)
        # The wave trims its full-height buffer instead.
        trimmed = _fit_pp_proxy_rows(proxy, torch.zeros(8), None)
        self.assertEqual(trimmed.tensors["hidden_states"].shape[0], 8)

    def test_warmup_proxies_are_whole_tensors_under_the_buffered_handoff(self):
        _, policy = self._scheduler()
        with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True):
            buffered_proxy = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
        wave_proxy = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
        for name in ("hidden_states", "residual"):
            self.assertEqual(buffered_proxy[name].shape[0], 64)
            self.assertIsNone(buffered_proxy[name]._base)
            self.assertEqual(buffered_proxy[name].dtype, torch.float32)
            # The wave warms row views of its full-height buffer.
            self.assertIsNotNone(wave_proxy[name]._base)


WIDE = 256  # a hidden size the tile-ordered wire accepts (a multiple of 128)


def _distinct(rows, width, step=0):
    """Values that differ at every element and are not 128-periodic."""
    n = torch.arange(rows * width, dtype=torch.float64)
    return (
        (torch.remainder(n * 7919 + step * 104729, 1000003) / 8)
        .float()
        .reshape(rows, width)
    )


class TestWireTilesMaps(unittest.TestCase):
    @parameterized.expand(
        [
            (f"{order}_{rows}x{width}", order, rows, width)
            for order, rows in ((pp_wire.ROW, 8), (pp_wire.ROW, 64), (pp_wire.COL, 128))
            for width in (128, 384)
        ]
    )
    def test_maps_are_exact_inverse_permutations(self, _, order, rows, width):
        x = _distinct(rows, width)
        w = pp_wire.to_wire_tiles(x, order)
        self.assertEqual(tuple(w.shape), (rows * width // 128, 128))
        back = pp_wire.from_wire_tiles(w, rows=rows, width=width, order=order)
        self.assertTrue(torch.equal(back, x), (order, rows, width))
        self.assertTrue(torch.equal(w.flatten().sort()[0], x.flatten().sort()[0]))

    def test_rows_of_the_wire_follow_tile_order(self):
        rows, width = 16, 384
        x = _distinct(rows, width)
        row = pp_wire.to_wire_tiles(x, pp_wire.ROW)
        # Row tile i, column tile j, sublane k sits at wire row (i * 3 + j) * 8 + k.
        self.assertTrue(torch.equal(row[(1 * 3 + 2) * 8 + 5], x[8 + 5, 256:384]))
        x = _distinct(256, width)
        col = pp_wire.to_wire_tiles(x, pp_wire.COL)
        # Column-major tiles: 8 hidden columns by 128 tokens, hidden-tile major.
        self.assertTrue(torch.equal(col[(2 * 2 + 1) * 8 + 3], x[128:256, 2 * 8 + 3]))


class TestWireTilesOrder(unittest.TestCase):
    def setUp(self):
        # Only the buffered hand-off carries a tile-ordered wire.
        enter_scope(self, tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True))

    def test_plain_wire_without_the_handoff_or_at_a_refused_width(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            self.assertEqual(pp_wire.wire_tiles_order(512, 256), pp_wire.ROW)
            # At 128 columns the plain wire is already tile-ordered
            # (wire_width_refusal); warmup must not trace an encode there.
            self.assertIsNone(pp_wire.wire_tiles_order(16, 128))
            self.assertIsNone(pp_wire.proxy_wire_shape(16, 128))
            with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(False):
                self.assertIsNone(pp_wire.wire_tiles_order(512, 256))
                self.assertIsNone(pp_wire.proxy_wire_shape(512, 256))

    def test_table_default_and_divisibility(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("8192:col, *:row"):
            self.assertTrue(pp_wire.wire_tiles_configured())
            # 1: the default tiles every multiple of 8; one row travels plain.
            self.assertEqual(pp_wire.probe_row_counts(8192), (1, 512, 8192))
            self.assertEqual(pp_wire.wire_tiles_order(8192, 8192), pp_wire.COL)
            self.assertEqual(pp_wire.wire_tiles_order(4096, 8192), pp_wire.ROW)
            # Row tiles need rows % 8, and any order a width divisible by 128.
            self.assertIsNone(pp_wire.wire_tiles_order(12, 8192))
            self.assertIsNone(pp_wire.wire_tiles_order(64, 100))
        # With every count up to 512 listed, the default is probed above 512;
        # the smallest "off" entry stands for the plain wire.
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(
            "128:off,256:off,384:off,512:off,*:col"
        ):
            self.assertEqual(pp_wire.probe_row_counts(1024), (128, 640))
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("64:col"):
            self.assertIsNone(pp_wire.wire_tiles_order(64, 256))  # col needs rows % 128
            self.assertIsNone(pp_wire.wire_tiles_order(128, 256))  # no default
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""):
            self.assertFalse(pp_wire.wire_tiles_configured())
            self.assertIsNone(pp_wire.wire_tiles_order(8192, 8192))
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("8192:off,*:off"):
            self.assertFalse(pp_wire.wire_tiles_configured())

    @parameterized.expand(
        [
            (spec,)
            for spec in (
                "8192",
                "8192:diag",
                "*:col:row",
                "x:row",
                "64:row,064:col",
                "0:row",
                # The table has entries only, no tag fields.
                "compiler=0123456789ab;8192:col",
                ";8192:col",
            )
        ]
    )
    def test_malformed_table_is_refused(self, spec):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_PP_WIRE_TILES"):
                pp_wire.wire_tiles_configured()
            # Forwards and warmup trace the plain wire until the scheduler
            # refuses the table on every rank together.
            self.assertIsNone(pp_wire.wire_tiles_order(8, 256))

    def test_probe_takes_each_orders_smallest_and_largest_entry(self):
        table = "8192:col,4096:col,7680:row,7168:row,1024:row,512:off,*:row"
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(table):
            # 504: the largest unlisted multiple of 8 up to 512 for the default;
            # 512: the "off" entry, for the plain wire.
            self.assertEqual(
                pp_wire.probe_row_counts(8192), (504, 512, 1024, 4096, 7680, 8192)
            )
            self.assertEqual(pp_wire.probe_row_counts(6000), (504, 512, 1024, 4096))
        # Counts that do not tile in their order travel plain: probed as the
        # plain wire's count, never as a col count.
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("129:col,8192:col,8193:col"):
            self.assertEqual(pp_wire.probe_row_counts(9000), (129, 8192))

    def test_probe_keeps_one_plain_count(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("512:row,128:off"):
            self.assertEqual(pp_wire.probe_row_counts(8192), (128, 512))
        # No off entry and no default: an unlisted count near 512 travels plain.
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("8192:col"):
            self.assertEqual(pp_wire.probe_row_counts(8192), (512, 8192))

    def test_a_compiled_forward_reads_the_order_on_the_host(self):
        # An opted-in forward asks for the order inside torch.compile.
        def forward(x):
            rows, width = x.shape[0], x.shape[1]
            order = pp_wire.wire_tiles_order(rows, width)
            if order is None:
                return x, x
            wire = pp_wire.to_wire_tiles(x, order)
            back = pp_wire.from_wire_tiles(wire, rows=rows, width=width, order=order)
            return wire.reshape(pp_wire.wire_tiles_shape(rows, width)), back

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        # Static shapes, as the decoder compile policy compiles: each bucket
        # traces with its own row count.
        compiled = torch.compile(
            forward, fullgraph=True, backend="eager", dynamic=False
        )
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("8192:col,*:row"):
            for rows, order in ((16, pp_wire.ROW), (8192, pp_wire.COL)):
                x = _distinct(rows, WIDE)
                wire, back = compiled(x)
                self.assertTrue(torch.equal(wire, pp_wire.to_wire_tiles(x, order)))
                self.assertTrue(torch.equal(back, x))


def make_wide_handoff(rank, size, net, *, max_rows=256, wire_tiles=True, num_aux=0):
    return PPBufferedHandoff(
        rank=rank,
        size=size,
        pp_ranks=tuple(range(10, 10 + size)),
        hidden=WIDE,
        num_aux=num_aux,
        dtype=torch.float32,
        device=torch.device("cpu"),
        max_rows=max_rows,
        transport=FakeTransport(net, 10 + rank),
        wire_tiles=wire_tiles,
    )


def run_wide_stage(handoff, schedule, received, errors):
    """A stage whose model hands on, and takes, the tile-ordered activation."""
    try:
        if not handoff.probe():
            raise AssertionError(f"stage {handoff.rank}: self-test failed")
        for step, rows in enumerate(schedule):
            handoff.begin_iteration(True)
            got = handoff.receive(rows)
            if got is not None:
                hidden = got["hidden_states"]
                order = pp_wire.wire_tiles_order(rows, WIDE)
                if order is not None:
                    if tuple(hidden.shape) != pp_wire.wire_tiles_shape(rows, WIDE):
                        raise AssertionError(
                            f"not a wire tensor: {tuple(hidden.shape)}"
                        )
                    hidden = pp_wire.from_wire_tiles(
                        hidden, rows=rows, width=WIDE, order=order
                    )
                received.append((step, hidden + got["residual"]))
            out = None
            if handoff.rank != handoff.last:
                x = _distinct(rows, WIDE, step=100 * handoff.rank + step)
                order = pp_wire.wire_tiles_order(rows, WIDE)
                out = {
                    "hidden_states": x
                    if order is None
                    else pp_wire.to_wire_tiles(x, order)
                }
            handoff.end_iteration(out)
        handoff.close()
    except BaseException as exc:  # surfaced by the test thread
        errors.append(exc)


class TestWireTilesHandoff(unittest.TestCase):
    def setUp(self):
        enter_scope(self, tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True))

    def _run(self, handoffs, schedule):
        received = [[] for _ in handoffs]
        errors = []
        threads = [
            threading.Thread(
                target=run_wide_stage, args=(h, schedule, received[r], errors)
            )
            for r, h in enumerate(handoffs)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "a stage hung")
        return received, errors

    def test_tiled_and_plain_row_counts_arrive_exact(self):
        schedule = [128, 16, 12, 256, 8]
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("128:col,256:col,*:row"):
            net = FakeNet()
            handoffs = [make_wide_handoff(r, 3, net) for r in range(3)]
            # The explicit col entries, and the default row order at 248, the
            # largest unlisted multiple of 8 up to min(512, max_rows).
            # One row, which does not tile, for the plain wire.
            self.assertEqual(pp_wire.probe_row_counts(256), (1, 128, 248, 256))
            self.assertEqual(handoffs[0].probe_rows(), (1, 128, 248, 256))
            received, errors = self._run(handoffs, schedule)
        self.assertEqual(errors, [])
        self.assertEqual(net.posted, {}, "receives left unmatched")
        for rank in (1, 2):
            for step, got in received[rank]:
                want = _distinct(schedule[step], WIDE, step=100 * (rank - 1) + step)
                self.assertTrue(torch.equal(got, want), (rank, step))

    def test_probe_fails_when_peers_disagree_on_the_order(self):
        class OtherOrder(PPBufferedHandoff):
            def _tiles(self, rows):
                order = super()._tiles(rows)
                return pp_wire.ROW if order == pp_wire.COL else order

        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("128:col,*:row"):
            net = FakeNet()
            sender = make_wide_handoff(0, 2, net)
            receiver = OtherOrder(
                rank=1,
                size=2,
                pp_ranks=(10, 11),
                hidden=WIDE,
                num_aux=0,
                dtype=torch.float32,
                device=torch.device("cpu"),
                max_rows=256,
                transport=FakeTransport(net, 11),
                wire_tiles=True,
            )
            waited = []
            landed = receiver._transport.wait_landed
            receiver._transport.wait_landed = lambda x: (waited.append(x), landed(x))
            verdicts = [None, None]
            probe_rows = receiver.probe_rows()

            def probe(r, h):
                verdicts[r] = h.probe()

            threads = [
                threading.Thread(target=probe, args=(r, h))
                for r, h in enumerate((sender, receiver))
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
        self.assertEqual(verdicts, [True, False])
        # Receives after the mismatch are still waited on.
        self.assertEqual(len(waited), len(probe_rows))
        self.assertEqual(net.posted, {}, "receives left unmatched")

    def test_plain_activation_at_a_tiled_row_count_is_refused(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            handoff = make_wide_handoff(0, 2, FakeNet())
            with self.assertRaisesRegex(RuntimeError, "wire takes"):
                handoff._logical_rows(torch.zeros(16, WIDE))
            self.assertEqual(handoff._logical_rows(torch.zeros(32, 128)), 16)
            # 3 rows do not tile, so they travel plain and a wire shape is refused.
            self.assertEqual(handoff._logical_rows(torch.zeros(3, WIDE)), 3)
            with self.assertRaisesRegex(RuntimeError, "wire takes"):
                handoff._logical_rows(torch.zeros(6, 128))

    def test_residual_next_to_a_wire_activation_is_refused(self):
        handoff = make_wide_handoff(0, 2, FakeNet())
        with self.assertRaisesRegex(ValueError, "residual"):
            handoff.merge(
                {
                    "hidden_states": torch.zeros(32, 128),
                    "residual": torch.zeros(16, WIDE),
                }
            )

    def test_warmup_skips_the_tiled_activation(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            handoff = make_wide_handoff(1, 3, FakeNet())
            flushed = []
            handoff._transport.flush = lambda tensors: flushed.append(list(tensors))
            handoff.warmup_merge([16, 12])
        # 16 rows tile: nothing to compile; 12 rows travel plain: send and receive.
        self.assertEqual([len(f) for f in flushed], [0, 2])

    def test_warmup_of_a_tiled_bucket_compiles_only_the_aux_copies(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            handoff = make_wide_handoff(1, 3, FakeNet(), num_aux=2)
            merge = Mock(wraps=handoff.merge)
            handoff.merge = merge
            flushed = []
            handoff._transport.flush = lambda tensors: flushed.append(list(tensors))
            handoff.warmup_merge([16])
        # The aux slots' outgoing and incoming wire copies; no activation sum.
        merge.assert_not_called()
        self.assertEqual([len(f) for f in flushed], [2])

    @parameterized.expand([(f"hidden_{HIDDEN}", HIDDEN), ("hidden_128", 128)])
    def test_hidden_not_a_multiple_of_128_above_it_is_refused(self, _, hidden):
        with self.assertRaisesRegex(ValueError, "multiple of 128"):
            PPBufferedHandoff(
                rank=0,
                size=2,
                pp_ranks=(10, 11),
                hidden=hidden,
                num_aux=0,
                dtype=torch.float32,
                device=torch.device("cpu"),
                max_rows=64,
                transport=FakeTransport(FakeNet(), 10),
                wire_tiles=True,
            )

    @parameterized.expand(
        [
            ("another_table", ("*:col", "*:col", 64, None), True, None),
            ("another_max_rows", ("*:row", "*:row", 128, None), True, None),
            # Only the peer refuses; the tables in force match (both off).
            ("peer_refuses", ("*:row", "", 64, "no opt-in"), False, None),
            # Every rank refuses the same table: all of them stop together.
            ("every_rank_refuses", ("*:row", "", 64, "no opt-in"), False, "no opt-in"),
        ]
    )
    def test_ranks_that_disagree_or_refuse_fail_before_probing(
        self, _, peer, wire_tiles, error
    ):
        from sglang_tpu import pp_buffered

        def gather(out, obj, group):
            # Raw table, table in force, max_rows, refusal.
            self.assertEqual(obj[2], 64)
            out[:] = [obj, peer]

        group = SimpleNamespace(rank_in_group=0, world_size=2, ranks=[0, 1])
        world = SimpleNamespace(world_size=2, cpu_group=None)
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            with (
                patch("torch.distributed.all_gather_object", side_effect=gather),
                patch.object(PPBufferedHandoff, "probe") as probe,
            ):
                with self.assertRaisesRegex(RuntimeError, "disagree on or refuse"):
                    pp_buffered.build_pp_buffered_handoff(
                        group,
                        world_group=world,
                        max_rows=64,
                        hidden=WIDE,
                        dtype=torch.float32,
                        device=torch.device("cpu"),
                        depth=2,
                        rows_of=lambda batch: 0,
                        wire_tiles=wire_tiles,
                        wire_tiles_error=error,
                    )
                probe.assert_not_called()

    def _build(self, peer_verdict):
        from sglang_tpu import pp_buffered

        def gather(out, obj, group):
            # The wire-state gather echoes this rank; the verdict gather adds
            # the peer's self-test verdict.
            out[:] = [obj, obj if isinstance(obj, tuple) else peer_verdict]

        group = SimpleNamespace(rank_in_group=0, world_size=2, ranks=[0, 1])
        world = SimpleNamespace(world_size=2, cpu_group=None)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"),
            patch("torch.distributed.all_gather_object", side_effect=gather),
            patch.object(PPBufferedHandoff, "probe", return_value=True) as probe,
        ):
            handoff = pp_buffered.build_pp_buffered_handoff(
                group,
                world_group=world,
                max_rows=64,
                hidden=WIDE,
                dtype=torch.float32,
                device=torch.device("cpu"),
                depth=2,
                rows_of=lambda batch: 0,
                wire_tiles=True,
            )
        probe.assert_called_once()
        return handoff

    def test_ranks_that_agree_build_the_tiled_handoff(self):
        self.assertTrue(self._build(peer_verdict=True).wire_tiles)

    def test_a_peers_failed_self_test_fails_this_rank(self):
        with self.assertRaisesRegex(RuntimeError, "self-test failed"):
            self._build(peer_verdict=False)


class TestWireTilesWiring(unittest.TestCase):
    def test_status_names_why_a_rank_refuses_the_table(self):
        supporting = SimpleNamespace(pp_wire_tiles=True)
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""):
            self.assertEqual(
                pp_scheduler._wire_tiles_status(supporting, WIDE), (False, None)
            )
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            self.assertEqual(
                pp_scheduler._wire_tiles_status(supporting, WIDE), (True, None)
            )
            status = pp_scheduler._wire_tiles_status(SimpleNamespace(), WIDE)
            self.assertFalse(status.enabled)
            self.assertIn("pp_wire_tiles", status.refusal)
            status = pp_scheduler._wire_tiles_status(supporting, 128)
            self.assertIn("multiple of 128", status.refusal)

    @parameterized.expand(
        [("bad_entry", "0:row"), ("tag_field", "compiler=0123456789ab;*:row")]
    )
    def test_a_malformed_table_is_refused_not_turned_off(self, _, spec):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            status = pp_scheduler._wire_tiles_status(
                SimpleNamespace(pp_wire_tiles=True), WIDE
            )
        self.assertFalse(status.enabled)
        self.assertIn("SGLANG_TPU_PP_WIRE_TILES", status.refusal)

    def test_shim_accepts_the_wire_activation_at_the_padded_rows(self):
        wire = PPProxyTensors(
            {"hidden_states": torch.zeros(32, 128), "residual": torch.zeros(16, WIDE)}
        )
        with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
                self.assertIs(_fit_pp_proxy_rows(wire, torch.zeros(16), None), wire)
            # Without an order for 16 rows the wire shape is a row mismatch.
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""):
                with self.assertRaisesRegex(ValueError, "buffered hand-off"):
                    _fit_pp_proxy_rows(wire, torch.zeros(16), None)
            # A malformed table passes a plain proxy through warmup; the
            # scheduler refuses the table on every rank together.
            plain = PPProxyTensors(
                {
                    "hidden_states": torch.zeros(16, WIDE),
                    "residual": torch.zeros(16, WIDE),
                }
            )
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("16:diag"):
                self.assertIs(_fit_pp_proxy_rows(plain, torch.zeros(16), None), plain)

    def test_warmup_proxy_is_wire_shaped_at_tiled_buckets(self):
        policy = DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=[64, 256]),
            b_bucketer=Bucketer(name="Bs", buckets=[1, 32]),
        )
        policy.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False),
            model_config=SimpleNamespace(hidden_size=WIDE),
            spec_aux_config=SpecAuxHiddenStateConfig(),
            model=SimpleNamespace(pp_transfer_dtype=torch.float32, pp_wire_tiles=True),
            dtype=torch.bfloat16,
            device="cpu",
        )
        with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("64:row"):
                tiled = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
                plain = policy._pp_warmup_kwargs(256)["pp_proxy_tensors"]
        self.assertEqual(tuple(tiled["hidden_states"].shape), (128, 128))
        self.assertEqual(tuple(tiled["residual"].shape), (64, WIDE))
        self.assertEqual(tuple(plain["hidden_states"].shape), (256, WIDE))

    def test_warmup_proxy_takes_the_transfer_width_and_ignores_a_bad_table(self):
        policy = DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=[64, 256]),
            b_bucketer=Bucketer(name="Bs", buckets=[1, 32]),
        )
        # An mHC model hands on every stream: 4 x WIDE columns.
        policy.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False),
            model_config=SimpleNamespace(hidden_size=WIDE, hc_hidden_size=4 * WIDE),
            spec_aux_config=SpecAuxHiddenStateConfig(),
            model=SimpleNamespace(pp_transfer_dtype=torch.float32, pp_wire_tiles=True),
            dtype=torch.bfloat16,
            device="cpu",
        )
        with tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.override(True):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("64:row"):
                tiled = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
            # A malformed table warms the plain shape instead of raising here:
            # the scheduler refuses it on every rank together.
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("64:diag"):
                plain = policy._pp_warmup_kwargs(64)["pp_proxy_tensors"]
        self.assertEqual(tuple(tiled["hidden_states"].shape), (512, 128))
        self.assertEqual(tuple(tiled["residual"].shape), (64, 4 * WIDE))
        self.assertEqual(tuple(plain["hidden_states"].shape), (64, 4 * WIDE))


if __name__ == "__main__":
    unittest.main()
