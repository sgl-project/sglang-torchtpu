"""The point-to-point pipeline hand-off (sglang_tpu/pp_buffered.py) over a fake
in-process transport."""

import contextlib
import gc
import importlib
import os
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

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
    rank,
    size,
    net,
    *,
    num_aux=0,
    depth=2,
    max_rows=64,
    aux_dtype=None,
    max_receives=_MAX_RECEIVES,
    live_receives=None,
    **kw,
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
        max_receives=max_receives,
        live_receives=live_receives,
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

    def test_custom_max_receives_bounds_outstanding_posts(self):
        net = FakeNet()
        handoff = make_handoff(1, 2, net, max_receives=2)
        handoff._transport.wait_landed = lambda tensor: None
        for _ in range(8):
            handoff.begin_iteration(True)
            handoff.receive(8)
            handoff.end_iteration(None)
            self.assertLessEqual(len(handoff._landing), 2)
        self.assertEqual(len(handoff._transport.synced), 6)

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
        # Middle stage: _MAX_RECEIVES landings + depth + 1 outgoing, each 64 rows of both.
        self.assertEqual(
            handoff.reserve_bytes(0),
            (_MAX_RECEIVES + 3) * 64 * (4 * HIDDEN + 2 * HIDDEN) * 4,
        )

    def test_per_stage_and_max_receives_reserve_accounting(self):
        net = FakeNet()
        transfer = 64 * HIDDEN * 4
        zero_bytes = 96 * HIDDEN * 4
        first = make_handoff(0, 3, net, max_rows=64, depth=2, max_receives=2)
        middle = make_handoff(1, 3, net, max_rows=64, depth=2, max_receives=2)
        last = make_handoff(2, 3, net, max_rows=64, depth=2, max_receives=2)
        # First stage sends only; no landing or zero residuals.
        self.assertEqual(first.reserve_bytes(96), 3 * transfer)
        # Middle stage holds max_receives landings + (depth + 1) sends + zero residuals.
        self.assertEqual(middle.reserve_bytes(96), (2 + 3) * transfer + zero_bytes)
        # Last stage receives only; zero outgoing send reservation.
        self.assertEqual(last.reserve_bytes(96), 2 * transfer + zero_bytes)
        with self.assertRaisesRegex(ValueError, "max_receives"):
            make_handoff(1, 3, net, max_rows=64, max_receives=0)
        with self.assertRaisesRegex(ValueError, "max_receives"):
            make_handoff(1, 3, net, max_rows=64, max_receives=_MAX_RECEIVES + 1)

    def test_start_up_check_fails_with_the_size_it_needs(self):
        handoff = make_handoff(1, 2, FakeNet(), max_rows=64)
        handoff._transport.fail_check = True
        with self.assertRaisesRegex(RuntimeError, "worst case of .* GiB"):
            handoff.check_hbm(zero_residual_rows=96)


class TestKvBudgetReserve(unittest.TestCase):
    def _kvc(self, *, pp_size=8, is_draft_worker=False):
        return SimpleNamespace(
            pp_size=pp_size,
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
            pattern = handoff._probe_pattern(rank, 64, 256, torch.float32)
            # Every value survives bfloat16 unchanged, at any rank.
            self.assertTrue(
                torch.equal(pattern.to(torch.bfloat16).float(), pattern), rank
            )
            patterns[rank] = pattern
        for rank in range(256):
            for other in range(rank + 1, min(rank + 128, 256)):
                self.assertFalse(torch.equal(patterns[rank], patterns[other]))
        # A transposed square block does not compare equal.
        square = handoff._probe_pattern(15, 128, 128, torch.float32)
        self.assertFalse(torch.equal(square, square.t()))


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
            patch.object(pp_scheduler, "build_pp_buffered_handoff") as handoff,
            patch.object(pp_scheduler, "build_pp_wave") as wave,
        ):
            scheduler._pp_init_wave()
        handoff.assert_not_called()
        wave.assert_called_once()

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


@pytest.mark.parametrize(
    (
        "batch_depth",
        "max_receives",
        "env_send_depth",
        "warn",
        "expected_depth",
        "expect_send_warn",
        "expect_recv_warn",
    ),
    [
        (1, 7, 2, True, 2, False, False),
        (2, 7, 2, True, 2, False, False),
        (3, 7, 2, True, 2, True, False),
        (3, 7, 3, True, 3, False, False),
        (4, 7, 2, True, 2, True, False),
        (4, 7, 4, True, 4, False, False),
        (4, 7, 2, False, 2, False, False),
        (8, 7, 7, True, 7, True, True),
        (8, 7, 8, True, 8, False, True),
    ],
)
def test_resolve_buffered_send_depth(
    caplog,
    batch_depth,
    max_receives,
    env_send_depth,
    warn,
    expected_depth,
    expect_send_warn,
    expect_recv_warn,
):
    with (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.override(env_send_depth),
        caplog.at_level("WARNING", logger=pp_scheduler.__name__),
    ):
        got = pp_scheduler.resolve_buffered_send_depth(
            pp_async_batch_depth=batch_depth,
            max_receives=max_receives,
            warn=warn,
        )
    assert got == expected_depth
    messages = "\n".join(r.getMessage() for r in caplog.records)
    assert ("is smaller than pp_async_batch_depth" in messages) is expect_send_warn
    assert ("exceeds SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES" in messages) is (
        expect_recv_warn
    )


@pytest.mark.parametrize(
    ("pp_rank", "pp_size", "send_depth", "expected_sends"),
    [
        (0, 8, 2, 3),
        (0, 8, 4, 5),
        (3, 8, 2, 3),
        (3, 8, 4, 5),
        (7, 8, 2, 0),
        (7, 8, 4, 0),
    ],
)
def test_buffered_handoff_reserve_bytes_last_stage_invariant_to_send_depth(
    pp_rank, pp_size, send_depth, expected_sends
):
    buckets = (
        Bucketer(name="Token", buckets=[64, 256]),
        Bucketer(name="Bs", buckets=[1, 32]),
    )
    model = SimpleNamespace(pp_transfer_dtype=torch.float32)
    model_config = SimpleNamespace(context_len=4096, hidden_size=16)
    server_args = SimpleNamespace(pp_async_batch_depth=send_depth)
    with (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.override(send_depth),
        patch(
            "sglang_tpu.compilation.decoder_compile_policy.forward_bucketers",
            return_value=buckets,
        ),
    ):
        got = pp_scheduler.buffered_handoff_reserve_bytes(
            model=model,
            model_config=model_config,
            model_dtype=torch.bfloat16,
            server_args=server_args,
            spec_aux_config=SpecAuxHiddenStateConfig(),
            pp_rank=pp_rank,
            pp_size=pp_size,
        )
    has_prev = pp_rank > 0
    recvs = _MAX_RECEIVES if has_prev else 0
    zeros = (64 + 256 + 1 + 32) if has_prev else 0
    assert got == (recvs + expected_sends) * 256 * 16 * 4 + zeros * 16 * 4


@pytest.mark.parametrize(
    ("depth_env", "explicit_sd", "expected_depth", "expected_sd"),
    [
        ("1", None, 1, None),
        ("3", None, 3, "3"),
        ("4", None, 4, "4"),
        ("4", "5", 4, "5"),
    ],
)
def test_muse_spark_pd_recipe_pp_async_depth_and_decode_raiden_budget(
    depth_env, explicit_sd, expected_depth, expected_sd
):
    import benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_agentx_dflash_offload as recipe

    env = {"PREFILL_PP_ASYNC_BATCH_DEPTH": depth_env}
    if explicit_sd is not None:
        env["SGLANG_TPU_PP_BUFFERED_SEND_DEPTH"] = explicit_sd
    clean_keys = (
        "PREFILL_PP_ASYNC_BATCH_DEPTH",
        "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH",
        "DECODE_RAIDEN_HOST_POOL_GB",
        "DECODE_RAIDEN_MAX_BLOCKS",
        "RAIDEN_HOST_POOL_GB",
        "RAIDEN_MAX_BLOCKS",
        "SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES",
    )
    saved = {k: os.environ.pop(k, None) for k in clean_keys}
    try:
        os.environ.update(env)
        importlib.reload(recipe)
        assert recipe.PREFILL_CONFIG["server_args"]["pp_async_batch_depth"] == (
            expected_depth
        )
        assert (
            recipe.PREFILL_CONFIG["runtime_env"].get(
                "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH"
            )
            == expected_sd
        )
        assert recipe.PREFILL_CONFIG["runtime_env"]["SGLANG_RAIDEN_HOST_POOL_GB"] == (
            "128"
        )
        assert recipe.PREFILL_CONFIG["runtime_env"]["SGLANG_RAIDEN_MAX_BLOCKS"] == (
            "512"
        )
        assert recipe.DECODE_CONFIG["runtime_env"]["SGLANG_RAIDEN_HOST_POOL_GB"] == (
            "40"
        )
        assert recipe.DECODE_CONFIG["runtime_env"]["SGLANG_RAIDEN_MAX_BLOCKS"] == (
            "128"
        )
    finally:
        for k in clean_keys:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]
        importlib.reload(recipe)


@pytest.mark.parametrize(
    ("bad_env", "match"),
    [
        ({"PREFILL_PP_ASYNC_BATCH_DEPTH": "8"}, "PREFILL_PP_ASYNC_BATCH_DEPTH=8"),
        (
            {
                "SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES": "64",
                "DECODE_RAIDEN_MAX_BLOCKS": "32",
            },
            "DECODE_RAIDEN_MAX_BLOCKS=32",
        ),
    ],
)
def test_muse_spark_pd_recipe_rejects_invalid_pp_depth_or_decode_blocks(bad_env, match):
    import benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_agentx_dflash_offload as recipe

    saved = {k: os.environ.pop(k, None) for k in bad_env}
    try:
        os.environ.update(bad_env)
        with pytest.raises(ValueError, match=match):
            importlib.reload(recipe)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        importlib.reload(recipe)


@pytest.mark.parametrize(
    ("live_receives", "expected_syncs"),
    [
        (1, 11),
        (2, 10),
        (3, 9),
        (4, 8),
    ],
)
def test_live_receives_decoupled_from_max_receives_bounds_posts(
    live_receives, expected_syncs
):
    net = FakeNet()
    handoff = make_handoff(
        1, 2, net, max_rows=64, max_receives=_MAX_RECEIVES, live_receives=live_receives
    )
    handoff._transport.wait_landed = lambda tensor: None
    for _ in range(12):
        handoff.begin_iteration(True)
        handoff.receive(8)
        handoff.end_iteration(None)
        assert len(handoff._landing) <= live_receives
    assert len(handoff._transport.synced) == expected_syncs
    assert handoff.max_receives == _MAX_RECEIVES
    assert handoff.live_receives == live_receives


@pytest.mark.parametrize(
    ("pp_rank", "live_receives", "expected_recv_transfers", "expected_send_transfers"),
    [
        # PP0 sends only (depth=4 -> 5 outgoing transfers, zero receives).
        (0, 2, 0, 5),
        # PP3 (intermediate): max(7, 2*2)=7 recv + 5 send = 12 transfers.
        (3, 2, 7, 5),
        # PP3 with live=4: max(7, 4*2)=8 recv (accounts for _from_wire) + 5 send.
        (3, 4, 8, 5),
        # PP7 (last stage): K=2 and K=3 preserve the 7-transfer floor (zero KV shrinkage).
        (7, 2, 7, 0),
        (7, 3, 7, 0),
        # PP7 with K=4 or K=5 expands automatically to cover landing + _from_wire.
        (7, 4, 8, 0),
        (7, 5, 10, 0),
    ],
)
def test_hbm_reserve_bytes_muse_spark_pp8_unpacked_and_parity(
    pp_rank, live_receives, expected_recv_transfers, expected_send_transfers
):
    # Exact Muse Spark PP8 dimensions: hidden=8192 fp32 + 5x8192 bf16 aux -> 896 MiB/transfer.
    hidden = 8192
    num_aux = 5
    max_rows = 8192
    buckets = (
        Bucketer(name="Token", buckets=[1024, 2048, 3072, 4096, 5120, 6144, 8192]),
        Bucketer(name="Bs", buckets=[1]),
    )
    zero_rows = sum({1024, 2048, 3072, 4096, 5120, 6144, 8192, 1})
    transfer = max_rows * (hidden * 4 + num_aux * hidden * 2)
    assert transfer == 896 * (1 << 20)
    has_prev = pp_rank > 0
    has_next = pp_rank < 7
    expected = (expected_recv_transfers + expected_send_transfers) * transfer + (
        zero_rows * hidden * 4 if has_prev else 0
    )

    model = SimpleNamespace(
        pp_transfer_dtype=torch.float32,
        relays_pp_aux_hidden_states=True,
    )
    model_config = SimpleNamespace(context_len=131072, hidden_size=hidden)
    server_args = SimpleNamespace(pp_async_batch_depth=4)
    spec_aux_config = SpecAuxHiddenStateConfig(
        dflash_use_aux_hidden_state=True,
        dflash_target_layer_ids=[10, 20, 30, 40, 59],
    )
    env_override = (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES.override(live_receives)
        if not has_next
        else tpu_envs.SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES.override(live_receives)
    )
    with (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.override(4),
        tpu_envs.SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES.override(7),
        env_override,
        patch(
            "sglang_tpu.compilation.decoder_compile_policy.forward_bucketers",
            return_value=buckets,
        ),
    ):
        kv_reserved = pp_scheduler.buffered_handoff_reserve_bytes(
            model=model,
            model_config=model_config,
            model_dtype=torch.bfloat16,
            server_args=server_args,
            spec_aux_config=spec_aux_config,
            pp_rank=pp_rank,
            pp_size=8,
        )
    assert kv_reserved == expected
    # Exact byte-for-byte parity with PPBufferedHandoff.reserve_bytes().
    handoff = PPBufferedHandoff(
        rank=pp_rank,
        size=8,
        pp_ranks=tuple(range(8)),
        hidden=hidden,
        aux_hidden=hidden,
        num_aux=num_aux,
        dtype=torch.float32,
        aux_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        max_rows=max_rows,
        depth=4,
        max_receives=7,
        live_receives=live_receives,
        transport=FakeTransport(FakeNet(), pp_rank),
    )
    assert handoff.reserve_bytes(zero_rows) == expected


def test_hbm_reserve_bytes_skips_unpacked_when_wire_shape_matches():
    # 16 x 4 = 64 elements (not a multiple of 128), so _wire_shape == (16, 4)
    # and _from_wire returns the landing tensor directly without a second buffer.
    transfer = 16 * 4 * 4
    got = hbm_reserve_bytes(
        max_rows=16,
        hidden=4,
        num_aux=0,
        dtype=torch.float32,
        aux_dtype=torch.float32,
        depth=2,
        zero_residual_rows=0,
        max_receives=3,
        live_receives=3,
        has_prev=True,
        has_next=False,
    )
    assert got == 3 * transfer


@pytest.mark.parametrize(
    ("max_receives", "bad_live"),
    [(7, 0), (7, 8), (4, 5), (2, -1)],
)
def test_live_receives_rejects_out_of_range(max_receives, bad_live):
    with pytest.raises(ValueError, match="live_receives"):
        hbm_reserve_bytes(
            max_rows=64,
            hidden=4,
            num_aux=0,
            dtype=torch.float32,
            aux_dtype=torch.float32,
            depth=2,
            zero_residual_rows=0,
            max_receives=max_receives,
            live_receives=bad_live,
        )
    with pytest.raises(ValueError, match="live_receives"):
        make_handoff(1, 2, FakeNet(), max_receives=max_receives, live_receives=bad_live)


@pytest.mark.parametrize(
    ("max_receives", "has_next", "global_env", "last_env", "expected"),
    [
        (7, True, None, None, None),
        (7, False, None, None, None),
        (7, True, 4, 2, 4),
        (7, False, 4, 2, 2),
        (7, False, 4, None, 4),
        (7, False, None, 3, 3),
    ],
)
def test_resolve_buffered_live_receives(
    max_receives, has_next, global_env, last_env, expected
):
    with (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES.override(global_env),
        tpu_envs.SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES.override(last_env),
    ):
        got = pp_scheduler.resolve_buffered_live_receives(
            max_receives=max_receives,
            has_next=has_next,
        )
    assert got == expected


@pytest.mark.parametrize(
    ("has_next", "global_env", "last_env", "match"),
    [
        (True, 0, None, "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES=0"),
        (True, 8, None, "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES=8"),
        (False, None, 0, "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES=0"),
        (False, 4, 8, "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES=8"),
    ],
)
def test_resolve_buffered_live_receives_rejects_invalid(
    has_next, global_env, last_env, match
):
    with (
        tpu_envs.SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES.override(global_env),
        tpu_envs.SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES.override(last_env),
        pytest.raises(ValueError, match=match),
    ):
        pp_scheduler.resolve_buffered_live_receives(
            max_receives=7,
            has_next=has_next,
        )


@pytest.mark.parametrize(
    ("mem_info", "need_bytes", "should_pass"),
    [
        ((12 << 30, 95 << 30), 7 << 30, True),
        ({"free": 12 << 30, "total": 95 << 30}, 7 << 30, True),
        ((6 << 30, 95 << 30), 7 << 30, False),
        ({"free": 6 << 30, "total": 95 << 30}, 7 << 30, False),
    ],
)
def test_transport_check_free_uses_get_memory_info_without_allocating(
    mem_info, need_bytes, should_pass
):
    transport = Transport()
    with (
        patch("torch.accelerator.get_memory_info", return_value=mem_info) as mock_info,
        patch(
            "torch.zeros",
            side_effect=AssertionError("check_free must not allocate torch.zeros"),
        ),
    ):
        if should_pass:
            transport.check_free(need_bytes, torch.device("cpu"))
        else:
            with pytest.raises(RuntimeError, match="below required"):
                transport.check_free(need_bytes, torch.device("cpu"))
    mock_info.assert_called_once_with(torch.device("cpu"))


def test_transport_check_free_does_not_fallback_to_zeros_on_query_error():
    transport = Transport()
    with (
        patch(
            "torch.accelerator.get_memory_info",
            side_effect=RuntimeError("PJRT query unavailable"),
        ),
        patch(
            "torch.zeros",
            side_effect=AssertionError("must not fall back to monolithic torch.zeros"),
        ),
        pytest.raises(RuntimeError, match="PJRT query unavailable"),
    ):
        transport.check_free(1 << 30, torch.device("cpu"))


def test_wait_releases_wire_landing_tensors_while_callable_is_retained():
    """event_loop_pp_disagg_prefill keeps the wait callable in pp_proxy_tensors
    across deferred output waits and subsequent empty iterations; the wire
    landing buffers must drop to refcount 0 once wait() unpacks them."""

    class _EphemeralTransport(Transport):
        def __init__(self):
            super().__init__()
            self.wire_refs: list[weakref.ref] = []

        def landing_buffer(self, shape, dtype, device):
            buf = torch.zeros(shape, dtype=dtype, device=device)
            self.wire_refs.append(weakref.ref(buf))
            return buf

        def recv_list(self, tensors, src, tag):
            return _Done()

        def wait_landed(self, tensor):
            pass

        def flush_all(self):
            pass

        def fence(self):
            return FakeFence([])

    transport = _EphemeralTransport()
    handoff = PPBufferedHandoff(
        rank=1,
        size=2,
        pp_ranks=(10, 11),
        hidden=HIDDEN,
        num_aux=1,
        dtype=torch.float32,
        aux_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        max_rows=64,
        depth=2,
        transport=transport,
    )
    handoff.begin_iteration(True)
    # 64 * 4 = 256 elements -> wire shape (2, 128), distinct from (64, 4) so
    # _from_wire produces fresh unpacked tensors and releases the wire buffers.
    pending = handoff.post_receive(64)
    assert len(transport.wire_refs) == 2
    assert all(ref() is not None for ref in transport.wire_refs)
    unpacked = pending()
    assert tuple(unpacked["hidden_states"].shape) == (64, HIDDEN)
    assert tuple(unpacked[AUX_HIDDEN_STATES_PROXY_KEY].shape) == (64, HIDDEN)
    # Even while ``pending`` stays strongly referenced (as pp_proxy_tensors),
    # the wire landing tensors must already be reclaimable.
    gc.collect()
    assert all(ref() is None for ref in transport.wire_refs)
    with pytest.raises(RuntimeError, match="already awaited"):
        pending()


def test_warmup_merge_sorts_buckets_and_preallocates_zero_residuals():
    first = make_handoff(0, 3, FakeNet(), max_rows=64)
    last = make_handoff(2, 3, FakeNet(), max_rows=64)
    flushed_rows: list[int] = []
    last._transport.flush = lambda tensors: flushed_rows.append(
        int(tensors[0].shape[0])
    )
    # Unsorted bucket input with an out-of-range bucket (128 > max_rows=64).
    first.warmup_merge([64, 16, 32, 128])
    last.warmup_merge([64, 16, 32, 128])
    assert flushed_rows == [16, 32, 64]
    assert first._zero_residuals == {}
    assert sorted(last._zero_residuals) == [16, 32, 64]
    for rows, zero in last._zero_residuals.items():
        assert tuple(zero.shape) == (rows, HIDDEN)
        assert zero._base is None


@pytest.mark.parametrize(
    ("extra_env", "expected_last_live", "expected_global_live"),
    [
        ({}, "2", None),
        ({"SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES": "3"}, "3", None),
        (
            {
                "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES": "4",
                "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES": "2",
            },
            "2",
            "4",
        ),
    ],
)
def test_muse_spark_pd_recipe_live_receives_defaults_and_overrides(
    extra_env, expected_last_live, expected_global_live
):
    import benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_agentx_dflash_offload as recipe

    clean_keys = (
        "SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES",
        "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES",
        "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES",
    )
    saved = {k: os.environ.pop(k, None) for k in clean_keys}
    try:
        os.environ.update(extra_env)
        importlib.reload(recipe)
        assert (
            recipe.PREFILL_CONFIG["runtime_env"][
                "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES"
            ]
            == expected_last_live
        )
        assert (
            recipe.PREFILL_CONFIG["runtime_env"].get(
                "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES"
            )
            == expected_global_live
        )
    finally:
        for k in clean_keys:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]
        importlib.reload(recipe)


@pytest.mark.parametrize(
    ("bad_env", "match"),
    [
        (
            {"SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES": "0"},
            "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES=0",
        ),
        (
            {"SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES": "8"},
            "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES=8",
        ),
        (
            {"SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES": "9"},
            "SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES=9",
        ),
    ],
)
def test_muse_spark_pd_recipe_rejects_invalid_live_receives(bad_env, match):
    import benchmark.tpu.recipe.configs.muse_spark.pd_singlehost_pp8_agentx_dflash_offload as recipe

    saved = {k: os.environ.pop(k, None) for k in bad_env}
    try:
        os.environ.update(bad_env)
        with pytest.raises(ValueError, match=match):
            importlib.reload(recipe)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        importlib.reload(recipe)


if __name__ == "__main__":
    unittest.main()
