"""The point-to-point pipeline hand-off (sglang_tpu/pp_buffered.py) over a fake
in-process transport."""

import contextlib
import dataclasses
import enum
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from parameterized import parameterized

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
            size=2,
            pp_ranks=(10, 11),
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
        handoff.rows_of = lambda batch: pp_scheduler.pp_forward_rows(scheduler, batch)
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
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(compile_policy=policy)
            ),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            reqs=[object()] * 5,
            input_ids=torch.zeros(40, dtype=torch.int64),
            extend_num_tokens=None,
            spec_info=None,
        )
        self.assertEqual(pp_scheduler.pp_forward_rows(scheduler, batch), 8)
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
                # Tag fields: the only key is compiler, once, 12 lowercase hex digits.
                "libtpu=0123456789ab;8192:col",
                "compiler=0123456789ab;compiler=0123456789ab;8192:col",
                "compiler=0123456789;8192:col",
                "compiler=0123456789AB;8192:col",
                ";8192:col",
                "compiler=0123456789ab",
            )
        ]
    )
    def test_malformed_table_is_refused(self, spec):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_PP_WIRE_TILES"):
                pp_wire.wire_tiles_order(8, 256)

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


class TestWireTilesCompilerTag(unittest.TestCase):
    """A table's compiler field against the libtpu this process loads."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # The libtpu and the decision are resolved once per process.
        for cache in (
            pp_wire.process_libtpu_path,
            pp_wire.process_libtpu,
            pp_wire.process_chip,
            pp_wire.process_torch_tpu,
            pp_wire.compiler_flag_snapshot,
            pp_wire._effective_table,
        ):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        # The chip kind and torch_tpu release this process reports.
        self.chip = self._reports_chip("TPU7x")
        self.release = self._reports_torch_tpu("0.2.1")
        # The compiler flags the tag covers start unset.
        flags = patch.dict(os.environ)
        flags.start()
        self.addCleanup(flags.stop)
        for name in pp_wire.COMPILER_TAG_ENV_VARS:
            os.environ.pop(name, None)
        self.libs = {}
        for name in ("a", "b"):
            path = os.path.join(self.tmp.name, f"libtpu_{name}.so")
            with open(path, "wb") as f:
                f.write(f"compiler {name}".encode())
            self.libs[name] = path
        digests = {
            name: hashlib.sha256(f"compiler {name}".encode()).hexdigest()
            for name in self.libs
        }
        self.fingerprints = {name: digest[:12] for name, digest in digests.items()}
        self.digests = digests
        self.tags = {name: self._tag(digest) for name, digest in digests.items()}

    def _reports_chip(self, kind):
        chip = patch.object(pp_wire, "serving_chip_kind", return_value=kind)
        chip.start()
        self.addCleanup(chip.stop)
        return chip

    def _reports_torch_tpu(self, release):
        def version(name):
            return release if name == "torch_tpu" else None

        found = patch.object(pp_wire, "_distribution_version", side_effect=version)
        found.start()
        self.addCleanup(found.stop)
        return found

    @staticmethod
    def _tag(digest, env=None, *, chip="TPU7x", torch_tpu="0.2.1"):
        return pp_wire.compiler_tag(digest, env or {}, chip=chip, torch_tpu=torch_tpu)

    def _loads(self, library):
        """This process loads ``library`` through TPU_LIBRARY_PATH."""
        return patch.dict(os.environ, {"TPU_LIBRARY_PATH": library})

    def test_a_compiled_forward_reads_a_tagged_table_without_tracing_the_check(self):
        # An opted-in forward asks for the order inside torch.compile; the
        # compiler check reads the libtpu file, which Dynamo cannot trace.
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
        pp_wire._file_digest.cache_clear()
        # Static shapes, as the decoder compile policy compiles: each bucket
        # traces with its own row count.
        compiled = torch.compile(
            forward, fullgraph=True, backend="eager", dynamic=False
        )
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with (
            self._loads(self.libs["a"]),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec),
        ):
            # Each bucket compiles with its own order; the check reads the
            # file once, on the host.
            for rows, order in ((16, pp_wire.ROW), (8192, pp_wire.COL)):
                x = _distinct(rows, WIDE)
                wire, back = compiled(x)
                self.assertEqual(pp_wire._file_digest.cache_info().currsize, 1)
                self.assertEqual(pp_wire.process_libtpu.cache_info().currsize, 1)
                self.assertTrue(torch.equal(wire, pp_wire.to_wire_tiles(x, order)))
                self.assertTrue(torch.equal(back, x))
            self.assertEqual(pp_wire.process_libtpu().path, self.libs["a"])

    def test_fingerprint_is_the_library_hash_from_env_or_package(self):
        with (
            patch.dict(os.environ, {"TPU_LIBRARY_PATH": ""}),
            patch.object(pp_wire, "_package_library_path", return_value=self.libs["a"]),
        ):
            self.assertEqual(pp_wire.libtpu_library_path(), self.libs["a"])
            with self._loads(self.libs["b"]):
                self.assertEqual(pp_wire.libtpu_library_path(), self.libs["b"])
        self.assertEqual(
            pp_wire.libtpu_fingerprint(self.libs["b"]), self.fingerprints["b"]
        )
        # A rewritten library (new mtime) is hashed again.
        with open(self.libs["b"], "wb") as f:
            f.write(b"compiler a")
        os.utime(self.libs["b"], ns=(0, 10**9))
        self.assertEqual(
            pp_wire.libtpu_fingerprint(self.libs["b"]), self.fingerprints["a"]
        )

    def test_the_tag_covers_the_library_chip_release_and_each_flag(self):
        digest = "ab" * 32
        base = self._tag(digest)
        # Unset and empty are the same.
        self.assertEqual(base, self._tag(digest, {"XLA_FLAGS": ""}))
        tags = {
            base,
            self._tag("cd" * 32),
            self._tag(digest, chip="TPU v6 lite"),
            self._tag(digest, torch_tpu="0.2.2"),
        }
        flags = ("LIBTPU_INIT_ARGS", "XLA_FLAGS", "TORCH_TPU_INTERNAL_XLA_OPTIONS")
        for name in flags:
            tags.add(self._tag(digest, {name: "--x=1"}))
        self.assertEqual(len(tags), 4 + len(flags))

    @parameterized.expand(
        [
            ("chip", "TPU v6 lite", "0.2.1", "chip TPU v6 lite"),
            ("torch_tpu", "TPU7x", "0.2.2", "torch_tpu 0.2.2"),
        ]
    )
    def test_another_chip_or_torch_tpu_turns_the_wire_off(
        self, _, chip, release, words
    ):
        # Same libtpu and flags; the redeploy changed the chip or torch_tpu.
        self.chip.stop()
        self.release.stop()
        self._reports_chip(chip)
        self._reports_torch_tpu(release)
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with self._loads(self.libs["a"]):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
                reason = pp_wire.wire_tiles_off_reason()
                self.assertIsNone(pp_wire.wire_tiles_order(8192, WIDE))
        self.assertIn(words, reason)

    def test_a_chip_unresolved_at_the_cache_key_keeps_the_wire_off(self):
        # The compile-cache key resolves the table first; a chip that answers
        # only later must not turn the table on after the key saw it off.
        self.chip.stop()
        self._reports_chip("TPU")
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with self._loads(self.libs["a"]):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
                key = pp_wire.wire_tiles_cache_key()
                self._reports_chip("TPU7x")
                self.assertEqual(pp_wire.wire_tiles_cache_key(), key)
                self.assertIsNone(pp_wire.wire_tiles_order(8192, WIDE))

    def test_the_chip_read_leaves_the_kernels_device_kind_cache_alone(self):
        # At platform start-up the device may not answer yet; the "TPU"
        # fallback turns the wire off but must not stick for Pallas kernels.
        from sglang_tpu import pallas_export

        self.chip.stop()

        def no_properties():
            raise RuntimeError("device not ready")

        pallas_export.get_torch_tpu_device_kind.cache_clear()
        self.addCleanup(pallas_export.get_torch_tpu_device_kind.cache_clear)
        with (
            patch.dict("sys.modules", {"torch_tpu": SimpleNamespace()}),
            patch.object(
                torch,
                "tpu",
                SimpleNamespace(get_device_properties=no_properties),
                create=True,
            ),
        ):
            self.assertIsNone(pp_wire.process_chip())
        self.assertEqual(
            pallas_export.get_torch_tpu_device_kind.cache_info().currsize, 0
        )

    @parameterized.expand(
        [
            ("no_chip", "TPU", "0.2.1", "no TPU chip kind"),
            ("no_torch_tpu", "TPU7x", None, "no installed torch_tpu release"),
        ]
    )
    def test_an_unresolved_chip_or_torch_tpu_turns_the_wire_off(
        self, _, chip, release, words
    ):
        self.chip.stop()
        self.release.stop()
        self._reports_chip(chip)
        self._reports_torch_tpu(release)
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with self._loads(self.libs["a"]):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
                reason = pp_wire.wire_tiles_off_reason()
                self.assertIsNone(pp_wire.wire_tiles_order(8192, WIDE))
                self.assertIsNone(pp_wire.process_libtpu().tag)
        for word in (words, "Re-derive"):
            self.assertIn(word, reason)

    def test_the_serving_tag_uses_the_first_flag_snapshot(self):
        tag = self._tag(self.digests["a"], {"LIBTPU_INIT_ARGS": "--xla_a=1"})
        spec = f"compiler={tag};8192:col,*:row"
        with (
            self._loads(self.libs["a"]),
            patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "--xla_a=1"}),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec),
        ):
            # Taken right after torch_tpu's import, before the cache key.
            pp_wire.compiler_flag_snapshot()
            # A late import appends a flag; an identical restart keeps the table.
            os.environ["LIBTPU_INIT_ARGS"] = "--xla_a=1 --xla_late=true"
            self.assertIsNone(pp_wire.wire_tiles_off_reason())
            self.assertEqual(pp_wire.wire_tiles_order(8192, WIDE), pp_wire.COL)

    def test_other_compiler_flags_turn_the_wire_off_naming_them(self):
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with (
            self._loads(self.libs["a"]),
            patch.dict(os.environ, {"XLA_FLAGS": "--xla_example=true"}),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec),
        ):
            reason = pp_wire.wire_tiles_off_reason()
            self.assertIsNone(pp_wire.wire_tiles_order(8192, WIDE))
        for word in (
            self.tags["a"],
            self.fingerprints["a"],
            *pp_wire.COMPILER_TAG_ENV_VARS,
        ):
            self.assertIn(word, reason)

    def test_the_decision_stays_when_tpu_library_path_changes(self):
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            with self._loads(self.libs["a"]):
                self.assertEqual(pp_wire.wire_tiles_order(8192, WIDE), pp_wire.COL)
                libtpu = pp_wire.process_libtpu()
            # Forwards traced with the first answer; every later reader agrees.
            with self._loads(self.libs["b"]):
                self.assertEqual(pp_wire.process_libtpu(), libtpu)
                self.assertIsNone(pp_wire.wire_tiles_off_reason())
                self.assertEqual(pp_wire.wire_tiles_order(8192, WIDE), pp_wire.COL)

    def test_matching_compiler_keeps_the_table(self):
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        with self._loads(self.libs["a"]):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
                self.assertIsNone(pp_wire.wire_tiles_off_reason())
                self.assertEqual(pp_wire.wire_tiles_order(8192, WIDE), pp_wire.COL)
                self.assertEqual(
                    pp_scheduler._wire_tiles_status(
                        SimpleNamespace(pp_wire_tiles=True), WIDE
                    ),
                    (True, None, None),
                )

    @parameterized.expand([("another",), ("unreadable",)])
    def test_another_or_unreadable_compiler_turns_the_wire_off(self, case):
        spec = f"compiler={self.tags['a']};8192:col,*:row"
        if case == "another":
            library = self.libs["b"]
            words = (self.tags["a"], self.tags["b"], library)
        else:
            library = os.path.join(self.tmp.name, "missing.so")
            words = (self.tags["a"], "cannot read", library)
        with self._loads(library):
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
                reason = pp_wire.wire_tiles_off_reason()
                for word in (*words, "Re-derive"):
                    self.assertIn(word, reason)
                # Every consumer of the table sees the plain wire.
                self.assertTrue(pp_wire.wire_tiles_configured())
                self.assertIsNone(pp_wire.wire_tiles_order(8192, WIDE))
                self.assertIsNone(pp_wire.proxy_wire_shape(8192, WIDE))
                # Only the plain wire is left to probe.
                self.assertEqual(pp_wire.probe_row_counts(8192), (512,))
                self.assertEqual(
                    pp_scheduler._wire_tiles_status(
                        SimpleNamespace(pp_wire_tiles=True), WIDE
                    ),
                    (False, None, reason),
                )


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

    def test_ranks_with_different_wire_tables_fail_before_probing(self):
        from sglang_tpu import pp_buffered

        def gather(out, obj, group):
            out[:] = [obj, ("*:col", "*:col", None, None, None)]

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
                        wire_tiles=True,
                    )
                probe.assert_not_called()

    def _build(self, *, world_rank, peer_state=None):
        """build_pp_buffered_handoff on world rank ``world_rank`` of two, its
        peer reporting ``peer_state`` (default: the same as this rank)."""
        from sglang_tpu import pp_buffered

        self.gathered = []

        def gather(out, obj, group):
            self.gathered.append(obj)
            # The verdict gather is a pair; the wire-state gather is longer.
            peer = obj if peer_state is None or len(obj) == 2 else peer_state
            out[:] = [obj, peer] if world_rank == 0 else [peer, obj]

        group = SimpleNamespace(rank_in_group=world_rank, world_size=2, ranks=[0, 1])
        world = SimpleNamespace(rank_in_group=world_rank, world_size=2, cpu_group=None)
        with (
            patch("torch.distributed.all_gather_object", side_effect=gather),
            patch.object(PPBufferedHandoff, "probe", return_value=True) as probe,
        ):
            self.probe = probe
            return pp_buffered.build_pp_buffered_handoff(
                group,
                world_group=world,
                max_rows=64,
                hidden=WIDE,
                dtype=torch.float32,
                device=torch.device("cpu"),
                depth=2,
                rows_of=lambda batch: 0,
                wire_tiles=False,
                wire_tiles_off_reason="derived for compiler 0123456789ab",
            )

    def test_the_build_gathers_and_records_the_capture_launch(self):
        with (
            patch.object(
                pp_wire, "capture_launch_state", return_value=("w0", [], None)
            ),
            patch.object(pp_wire, "record_capture_launch", return_value=None) as record,
        ):
            self._build(world_rank=0)
        record.assert_called_once_with([("w0", [], None), ("w0", [], None)])

    def test_a_launch_record_write_failure_fails_every_rank_after_the_probe(self):
        # The failing rank still probes with its peers, then every rank raises.
        with (
            patch.object(
                pp_wire, "capture_launch_state", return_value=("w0", [], None)
            ),
            patch.object(
                pp_wire, "record_capture_launch", return_value="cannot write x"
            ),
            self.assertRaisesRegex(RuntimeError, "cannot write x"),
        ):
            self._build(world_rank=1)

    @parameterized.expand(
        [
            ("null", "null", "not a JSON object"),
            ("list", "[]", "not a JSON object"),
            ("truncated", "{", "cannot read"),
        ]
    )
    def test_a_bad_sidecar_raises_only_after_the_handoff_gather(self, _, text, reason):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.makedirs(os.path.join(tmp.name, "stage1"))
        with open(os.path.join(tmp.name, "stage1", "rows16-x.json"), "w") as f:
            f.write(text)
        parallel = SimpleNamespace(pp_size=2, pp_rank=1)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(tmp.name),
            # An exported table would report a conflict instead.
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
            patch.object(pp_wire, "get_parallel", return_value=parallel),
            self.assertRaisesRegex(RuntimeError, reason),
        ):
            self._build(world_rank=1)
        # Raised after the gather, which carried this rank's scan error.
        self.assertIn(reason, self.gathered[0][4][2])
        self.probe.assert_not_called()

    TABLE_TURNED_OFF = "compiler=0123456789ab;*:row"

    @parameterized.expand([("world_rank_0", 0), ("world_rank_1", 1)])
    def test_a_table_set_on_every_host_while_capturing_fails_every_rank(
        self, _, world_rank
    ):
        # A table this compiler turns off still conflicts with the capture.
        parallel = SimpleNamespace(pp_size=2, pp_rank=0)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override("/tmp/capture"),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(self.TABLE_TURNED_OFF),
            patch.object(pp_wire, "get_parallel", return_value=parallel),
        ):
            self.assertIn("CAPTURE needs", pp_wire.capture_launch_state()[2])
            # The tables agree; each rank raises the conflict after the gather.
            with self.assertRaisesRegex(RuntimeError, "CAPTURE needs"):
                self._build(world_rank=world_rank)
        self.probe.assert_not_called()

    @parameterized.expand(
        [
            (f"{peer}_world_rank_{world_rank}", peer, world_rank)
            for peer in ("scan_error", "table_conflict")
            for world_rank in (0, 1)
        ]
    )
    def test_a_healthy_rank_raises_on_a_peers_capture_error(self, _, peer, world_rank):
        # This rank's directory is clean and it has no table; only the peer
        # reports the error.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if peer == "scan_error":
            reason = "cannot scan the capture directory"
            peer_state = ("", "", None, None, ("feedfacecafe", [], f"{reason}: x"))
        else:
            reason = "CAPTURE needs"
            conflict = "SGLANG_TPU_PP_WIRE_TILES_CAPTURE needs ... off: x"
            peer_state = (
                self.TABLE_TURNED_OFF,
                "",
                None,
                None,
                ("feedfacecafe", [], conflict),
            )
        parallel = SimpleNamespace(pp_size=2, pp_rank=0)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(tmp.name),
            # An exported table must not give this rank a conflict of its own.
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
            patch.object(pp_wire, "get_parallel", return_value=parallel),
        ):
            self.assertIsNone(pp_wire.capture_launch_state()[2])
            with self.assertRaisesRegex(RuntimeError, reason):
                self._build(world_rank=world_rank, peer_state=peer_state)
        self.probe.assert_not_called()

    def test_a_table_off_on_every_rank_logs_one_error(self):
        spec = "compiler=0123456789ab;*:row"
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            with self.assertLogs("sglang_tpu.pp_buffered", level="ERROR") as logs:
                handoff = self._build(world_rank=0)
            self.assertFalse(handoff.wire_tiles)
            self.assertEqual(len(logs.records), 1)
            self.assertIn("0123456789ab", logs.output[0])
            with self.assertNoLogs("sglang_tpu.pp_buffered", level="ERROR"):
                self.assertFalse(self._build(world_rank=1).wire_tiles)
            # A peer that kept the wire compiled its forwards with it.
            with self.assertRaisesRegex(RuntimeError, "disagree on or refuse"):
                self._build(world_rank=0, peer_state=(spec, spec, None, None, None))


class TestWireTilesWiring(unittest.TestCase):
    def setUp(self):
        # Capturing needs the table off; tests that set one override this.
        self.enterContext(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""))
        # The compiler flags, chip and torch_tpu release are resolved once
        # per process.
        for cache in (
            pp_wire.compiler_flag_snapshot,
            pp_wire.process_chip,
            pp_wire.process_torch_tpu,
            pp_wire.capture_writer,
        ):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        # The capture's first write error is kept per process.
        pp_wire._capture_errors.clear()
        self.addCleanup(pp_wire._capture_errors.clear)
        for target, kwargs in (
            ("serving_chip_kind", {"return_value": "TPU v6 lite"}),
            (
                "_distribution_version",
                {"side_effect": lambda name: "0.2.1" if name == "torch_tpu" else None},
            ),
        ):
            patcher = patch.object(pp_wire, target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_status_names_why_a_rank_refuses_the_table(self):
        supporting = SimpleNamespace(pp_wire_tiles=True)
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""):
            self.assertEqual(
                pp_scheduler._wire_tiles_status(supporting, WIDE), (False, None, None)
            )
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("*:row"):
            self.assertEqual(
                pp_scheduler._wire_tiles_status(supporting, WIDE), (True, None, None)
            )
            status = pp_scheduler._wire_tiles_status(SimpleNamespace(), WIDE)
            self.assertFalse(status.enabled)
            self.assertIn("pp_wire_tiles", status.refusal)
            status = pp_scheduler._wire_tiles_status(supporting, 128)
            self.assertIn("multiple of 128", status.refusal)

    @parameterized.expand(
        [("bad_entry", "0:row"), ("bad_field", "libtpu=0123456789ab;*:row")]
    )
    def test_a_malformed_table_is_refused_not_turned_off(self, _, spec):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(spec):
            status = pp_scheduler._wire_tiles_status(
                SimpleNamespace(pp_wire_tiles=True), WIDE
            )
        self.assertFalse(status.enabled)
        self.assertIsNone(status.off_reason)
        self.assertIn("SGLANG_TPU_PP_WIRE_TILES", status.refusal)

    def _capture(self, root):
        return pp_wire.WireCapture(
            root,
            config_digest="0a0b0c0d0e0f",
            stage=1,
            pp_size=3,
            tp_size=1,
            layers=(4, 8),
            width=WIDE,
            model_opts_in=True,
        )

    def _trace(self, rows=16, argument_layouts=((), (), (1, 0))):
        weight = torch.zeros(WIDE, WIDE)
        plain = torch.zeros(rows, WIDE)
        return SimpleNamespace(
            # A weight, then the proxy's residual and hidden states.
            graph_inputs=(weight, plain, plain),
            result_tensors=(plain, plain, torch.zeros(8, 8)),
            input_index={
                "[1]['pp_proxy_tensors']['residual']": 1,
                "[1]['pp_proxy_tensors']['hidden_states']": 2,
            },
            output_index={"['hidden_states']": 0, "['residual']": 1},
            argument_layouts=argument_layouts,
            donated_inputs=(),
            passthrough_results=(),
            stablehlo_text=lambda: "module @m {}",
        )

    def _written(self, root, suffix):
        return sorted(
            os.path.join(directory, name)
            for directory, _, names in os.walk(root)
            for name in names
            if name.endswith(suffix)
        )

    def test_capture_writes_each_stage_forward_with_its_activation_indices(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(
            os.environ,
            {pp_wire.XLA_OPTIONS_ENV_VAR: "--xla_example=1", "WORLD_SIZE": "4"},
        ):
            capture = self._capture(tmp.name)
        capture(self._trace())
        # A forward without the activation (another width) writes nothing.
        capture(
            SimpleNamespace(
                graph_inputs=(torch.zeros(WIDE, WIDE),),
                result_tensors=(torch.zeros(16, 128),),
                input_index={},
                output_index={"['hidden_states']": 0},
                argument_layouts=((),),
                donated_inputs=(),
                passthrough_results=(),
                stablehlo_text=lambda: "module @other {}",
            )
        )
        (sidecar_path,) = self._written(tmp.name, ".json")
        self.assertEqual(os.path.basename(os.path.dirname(sidecar_path)), "stage1")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        with open(sidecar_path[: -len(".json")] + ".mlir") as f:
            self.assertEqual(f.read(), "module @m {}")
        self.assertEqual(
            {
                key: sidecar[key]
                for key in (
                    "config_digest",
                    "rows",
                    "dtype",
                    "hidden_input",
                    "hidden_output",
                    "residual_output",
                    "stream_inputs",
                    "argument_layouts",
                    "pp_wire_tiles",
                    "chip",
                    "torch_tpu",
                    "xla_options",
                    "handoff",
                )
            },
            {
                "config_digest": "0a0b0c0d0e0f",
                "rows": 16,
                "dtype": "float32",
                "hidden_input": 2,
                "hidden_output": 0,
                "residual_output": 1,
                "stream_inputs": [1, 2],
                "argument_layouts": [[], [], [1, 0]],
                "pp_wire_tiles": True,
                # The chip and release the compiler tag covers.
                "chip": "TPU v6 lite",
                "torch_tpu": "0.2.1",
                "xla_options": "--xla_example=1",
                "handoff": "lockstep",
            },
        )
        self.assertEqual((sidecar["width"], sidecar["layers"]), (WIDE, [4, 8]))
        self.assertEqual(sidecar["num_partitions"], 4)
        # The derive tool reads every key the capture writes.
        from sglang_tpu.tools import derive_pp_wire_tiles

        self.assertEqual(set(sidecar), set(derive_pp_wire_tiles.SIDECAR_KEYS))

    def test_capture_records_the_flag_snapshot_the_tag_and_key_use(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "--xla_a=1"}):
            snapshot = pp_wire.compiler_flag_snapshot()
            # A late import appends a flag after the tag and key are taken.
            os.environ["LIBTPU_INIT_ARGS"] = "--xla_a=1 --xla_late=true"
            capture = self._capture(tmp.name)
            capture(self._trace())
        (path,) = self._written(tmp.name, ".json")
        with open(path) as f:
            sidecar = json.load(f)
        self.assertEqual(sidecar["compiler_flags"]["LIBTPU_INIT_ARGS"], "--xla_a=1")
        self.assertEqual(snapshot["LIBTPU_INIT_ARGS"], "--xla_a=1")

    def test_capture_keeps_one_module_bound_with_two_interfaces(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        capture = self._capture(tmp.name)
        # Two ranks trace the same text; one binds the weight transposed.
        capture(self._trace())
        capture(self._trace(argument_layouts=((0, 1), (), (1, 0))))
        # The same module and interface again maps onto an existing file.
        capture(self._trace())
        written = self._written(tmp.name, ".json")
        layouts = []
        for path in written:
            with open(path) as f:
                layouts.append(json.load(f)["argument_layouts"])
        self.assertEqual(sorted(layouts), [[[], [], [1, 0]], [[0, 1], [], [1, 0]]])
        # Readable by the derive tool under another user; no temporary left.
        for path in written + self._written(tmp.name, ".mlir"):
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o644)
        self.assertEqual(self._written(tmp.name, ".tmp"), [])

    def _new_launch(self):
        """The next launch: another process, with its own writer id."""
        pp_wire.capture_writer.cache_clear()

    def _launch_states(self, root, stages=(0, 1)):
        """Each stage rank's capture_launch_state in a launch into ``root``,
        as the hand-off build gathers them (one process per stage)."""
        states = []
        for stage in stages:
            self._new_launch()
            parallel = SimpleNamespace(pp_size=3, pp_rank=stage)
            with (
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(root),
                patch.object(pp_wire, "get_parallel", return_value=parallel),
            ):
                states.append(pp_wire.capture_launch_state())
        return states

    def _record(self, root, states, stage=1):
        parallel = SimpleNamespace(pp_size=3, pp_rank=stage)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(root),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
            patch.object(pp_wire, "get_parallel", return_value=parallel),
        ):
            pp_wire.record_capture_launch(states)

    def test_a_launch_record_that_cannot_be_written_is_reported(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(pp_wire, "_write_atomic", side_effect=OSError("disk full")):
            self._new_launch()
            parallel = SimpleNamespace(pp_size=3, pp_rank=1)
            with (
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(tmp.name),
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
                patch.object(pp_wire, "get_parallel", return_value=parallel),
            ):
                error = pp_wire.record_capture_launch(
                    [("w0", [], None), ("w1", [], None)]
                )
        self.assertIn("disk full", error)

    def test_the_flag_snapshot_follows_jax_import(self):
        # Importing JAX can append a flag that TorchTPU's PJRT client reads.
        def jax_init():
            os.environ["LIBTPU_INIT_ARGS"] += (
                " --xla_tpu_use_enhanced_launch_barrier=true"
            )

        pp_wire.process_libtpu_path.cache_clear()
        self.addCleanup(pp_wire.process_libtpu_path.cache_clear)
        with (
            patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "--xla_a=1"}),
            patch.object(pp_wire, "_import_jax", side_effect=jax_init),
            patch.object(pp_wire, "libtpu_library_path", return_value=None),
        ):
            pp_wire.snapshot_compiler_inputs(import_jax=True)
        self.assertEqual(
            pp_wire.compiler_flag_snapshot()["LIBTPU_INIT_ARGS"],
            "--xla_a=1 --xla_tpu_use_enhanced_launch_barrier=true",
        )

    def test_passthrough_results_skip_donated_and_rng_state(self):
        arg, kv, rng = torch.zeros(2), torch.zeros(2), torch.zeros(2)
        # Fresh output, an argument passed through, a donated KV pool and the
        # RNG state an RNG-free trace returns unchanged.
        results = [torch.zeros(2), arg, kv, rng]
        self.assertEqual(
            pp_wire.passthrough_results(
                [arg, kv, rng], results, donated_inputs=[1], rng_output=rng
            ),
            (1,),
        )
        # A detached alias has another id(); the tool's module check covers it.
        self.assertEqual(
            pp_wire.passthrough_results(
                [arg], [arg.detach()], donated_inputs=[], rng_output=None
            ),
            (),
        )

    def test_the_diffusion_worker_snapshots_without_importing_jax(self):
        # Its PJRT client exists by then, and it imports JAX only lazily.
        from sglang_tpu.multimodal_gen import worker

        pp_wire.process_libtpu_path.cache_clear()
        self.addCleanup(pp_wire.process_libtpu_path.cache_clear)
        with (
            patch.dict(os.environ, {"LIBTPU_INIT_ARGS": "--xla_a=1"}),
            patch.object(pp_wire, "_import_jax") as import_jax,
            patch.object(pp_wire, "libtpu_library_path", return_value=None),
            patch(
                "sglang_tpu.compile_cache.add_tpu_rank_assignment_to_compile_cache_key"
            ),
            patch(
                "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key"
            ),
        ):
            worker.configure_compile_cache()
        import_jax.assert_not_called()
        self.assertEqual(
            pp_wire.compiler_flag_snapshot()["LIBTPU_INIT_ARGS"], "--xla_a=1"
        )

    def test_a_capture_write_failure_fails_every_rank_at_the_handoff_build(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self._new_launch()
        capture = self._capture(tmp.name)
        # Warmup goes on: the failure is kept, not raised mid-compile.
        with (
            patch.object(pp_wire, "_write_atomic", side_effect=OSError("disk full")),
            self.assertLogs("sglang_tpu.pp_wire", level="ERROR"),
        ):
            capture(self._trace())
            capture(self._trace(rows=24))
        self.assertEqual(len(pp_wire._capture_errors), 1)
        parallel = SimpleNamespace(pp_size=3, pp_rank=1)
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(tmp.name),
            patch.object(pp_wire, "get_parallel", return_value=parallel),
        ):
            state = pp_wire.capture_launch_state()
        self.assertIn("disk full", state[2])
        # Every rank sees the failing rank's state in the gather and raises.
        for stage in (0, 1):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self._record(tmp.name, [("w0", [], None), state], stage=stage)

    def test_any_capture_failure_is_kept_for_the_handoff_build(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trace = self._trace()

        def no_text():
            raise RuntimeError("cannot serialize")

        trace.stablehlo_text = no_text
        with self.assertLogs("sglang_tpu.pp_wire", level="ERROR"):
            self._capture(tmp.name)(trace)
        self.assertIn("RuntimeError: cannot serialize", pp_wire._capture_errors[0])

    def test_a_clean_launch_records_its_writers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # A peer of this launch wrote modules too.
        peer = ("feedfacecafe", ["feedfacecafe"], None)
        self._new_launch()
        self._capture(tmp.name)(self._trace())
        (path,) = self._written(tmp.name, ".json")
        with open(path) as f:
            writer = json.load(f)["writer"]
        self.assertEqual(writer, pp_wire.capture_writer())
        self._record(tmp.name, [peer, (writer, ["feedfacecafe"], None)])
        with open(os.path.join(tmp.name, "stage1", pp_wire.LAUNCH_RECORD)) as f:
            record = json.load(f)
        self.assertEqual(record["writers"], sorted(["feedfacecafe", writer]))

    def test_a_launch_into_a_used_directory_fails_on_every_rank(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Launch 1 writes stage 1 and dies before the hand-off build.
        self._new_launch()
        self._capture(tmp.name)(self._trace())
        # Launch 2, same settings: every rank sees launch 1's writer.
        states = self._launch_states(tmp.name)
        for stage in (0, 1):
            with self.assertRaisesRegex(RuntimeError, "fresh directory"):
                self._record(tmp.name, states, stage=stage)
        self.assertFalse(
            os.path.exists(os.path.join(tmp.name, "stage1", pp_wire.LAUNCH_RECORD))
        )

    @parameterized.expand(
        [
            (f"{name}_stage_{stage}", text, reason, stage)
            for name, text, reason in (
                ("null", "null", "not a JSON object"),
                ("list", "[]", "not a JSON object"),
                ("truncated", "{", "cannot read"),
            )
            for stage in (0, 1)
        ]
    )
    def test_a_sidecar_that_is_not_an_object_fails_every_rank_together(
        self, _, text, reason, stage
    ):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.makedirs(os.path.join(tmp.name, "stage0"))
        with open(os.path.join(tmp.name, "stage0", "rows16-x.json"), "w") as f:
            f.write(text)
        # The scan does not raise before the gather.
        states = self._launch_states(tmp.name)
        self.assertIn(reason, states[0][2])
        # Each stage's rank, given the gathered states, raises.
        with self.assertRaisesRegex(RuntimeError, reason):
            self._record(tmp.name, states, stage=stage)

    def test_capture_off_reads_no_runner_state(self):
        policy = DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=[64]),
            b_bucketer=Bucketer(name="Bs", buckets=[1]),
        )
        # Runner fixtures of other compile tests carry no is_draft_worker.
        policy.model_runner = SimpleNamespace()
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override(""):
            self.assertIsNone(policy._pp_wire_capture())

    def test_capture_skips_drafts_and_one_stage_before_checking_the_table(self):
        policy = DecoderTpuCompilePolicy(
            t_bucketer=Bucketer(name="Token", buckets=[64]),
            b_bucketer=Bucketer(name="Bs", buckets=[1]),
        )
        with (
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override("/tmp/capture"),
            tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override("8192:col"),
        ):
            for draft, pp_size in ((True, 2), (False, 1)):
                policy.model_runner = SimpleNamespace(is_draft_worker=draft)
                with patch.object(
                    pp_wire,
                    "get_parallel",
                    return_value=SimpleNamespace(pp_size=pp_size),
                ):
                    self.assertIsNone(policy._pp_wire_capture())
            policy.model_runner = SimpleNamespace(is_draft_worker=False)
            with patch.object(
                pp_wire, "get_parallel", return_value=SimpleNamespace(pp_size=2)
            ):
                # Logged, not raised: peers would wait at the hand-off build.
                with self.assertLogs(level="ERROR") as logs:
                    self.assertIsNone(policy._pp_wire_capture())
                self.assertIn("CAPTURE needs", logs.output[0])

    def test_capture_digest_covers_settings_buckets_drafts_and_kernels(self):
        from sglang_tpu.compilation import decoder_compile_policy

        def digest(
            path="/host-a/model",
            chunked_prefill_size=8192,
            buckets=(64,),
            aux_layer_ids=(1, 5),
            kernel_inputs="k0",
            partition=None,
        ):
            policy = DecoderTpuCompilePolicy(
                t_bucketer=Bucketer(name="Token", buckets=list(buckets)),
                b_bucketer=Bucketer(name="Bs", buckets=[1]),
            )
            draft = SimpleNamespace(
                to_dict=lambda: {"_name_or_path": path + "-draft", "num_layers": 1}
            )
            policy.model_runner = SimpleNamespace(
                is_draft_worker=False,
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        to_dict=lambda: {"_name_or_path": path, "num_layers": 8}
                    ),
                    hidden_size=WIDE,
                    num_hidden_layers=8,
                ),
                dtype=torch.float32,
                kv_cache_dtype=torch.bfloat16,
                server_args=SimpleNamespace(
                    chunked_prefill_size=chunked_prefill_size,
                    speculative_draft_model_path=path + "-draft",
                ),
                spec_aux_config=SimpleNamespace(
                    eagle_use_aux_hidden_state=True,
                    eagle_aux_hidden_state_layer_ids=list(aux_layer_ids),
                    draft_model_config=SimpleNamespace(hf_config=draft),
                ),
                layer_info=SimpleNamespace(start_layer=0, end_layer=4),
                model=SimpleNamespace(pp_wire_tiles=True),
            )
            parallel = SimpleNamespace(pp_size=2, tp_size=1, pp_rank=0)
            with (
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override("/tmp/capture"),
                tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""),
                patch.object(pp_wire, "get_parallel", return_value=parallel),
                patch.object(
                    decoder_compile_policy, "get_parallel", return_value=parallel
                ),
                patch.object(
                    decoder_compile_policy, "pp_transfer_hidden_size", return_value=WIDE
                ),
                patch.object(
                    decoder_compile_policy,
                    "tpu_kernel_inputs_digest",
                    return_value=kernel_inputs,
                ),
                patch.object(pp_wire, "serving_chip_kind", return_value="TPU7x"),
                patch.dict(
                    os.environ,
                    {}
                    if partition is None
                    else {"SGLANG_PP_LAYER_PARTITION": partition},
                ),
            ):
                return policy._pp_wire_capture().sidecar["config_digest"]

        # Hosts that load the model and draft from other paths agree.
        self.assertEqual(digest(), digest(path="/host-b/model"))
        self.assertNotEqual(digest(), digest(chunked_prefill_size=4096))
        self.assertNotEqual(digest(), digest(buckets=(64, 128)))
        # The draft's aux layers size the hand-off.
        self.assertNotEqual(digest(), digest(aux_layer_ids=(1, 5, 9)))
        # A TPU env knob the kernels read changes the compile-cache key.
        self.assertNotEqual(digest(), digest(kernel_inputs="k1"))
        # Stage 0 of a 4,4 split and of a 5,3 split differ.
        self.assertNotEqual(digest(partition="4,4"), digest(partition="5,3"))

    def test_serving_settings_read_what_resolution_decided(self):
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.server_args import ServerArgs

        def launch(chunked_prefill_size, **cli):
            server_args = ServerArgs(chunked_prefill_size=None, **cli)
            # What resolution writes: a declaration, the raw input untouched.
            declare_resolution(
                server_args, "test", chunked_prefill_size=chunked_prefill_size
            )
            return pp_wire.serving_settings(server_args)

        here = launch(8192, model_path="/host-a/model", host="10.0.0.1", port=30000)
        self.assertEqual(here["chunked_prefill_size"], 8192)
        # Same CLI, another resolved value: another digest input.
        self.assertNotEqual(
            here, launch(4096, model_path="/host-a/model", host="10.0.0.1", port=30000)
        )
        # Another host, port and local model path: the same.
        self.assertEqual(
            here, launch(8192, model_path="/host-b/model", host="10.0.0.2", port=30001)
        )
        for name in ("host", "port", "model_path", "random_seed", "log_level"):
            self.assertNotIn(name, here)
        # A count whose name ends in "_path" is kept.
        self.assertIn("mamba_max_states_per_path", here)

    def test_serving_settings_name_lora_adapters_and_expand_records(self):
        class Backend(enum.Enum):
            PALLAS = "pallas"

        @dataclasses.dataclass
        class Bucket:
            max_bs: int
            backend: Backend

        settings = pp_wire.serving_settings(
            SimpleNamespace(
                enable_lora=None,
                lora_paths=["chat=/host-a/loras/chat", "/host-a/loras/code"],
                cuda_graph=Bucket(max_bs=16, backend=Backend.PALLAS),
                callback=object(),
            )
        )
        self.assertEqual(settings["lora_adapters"], ["chat", "code"])
        self.assertNotIn("lora_paths", settings)
        self.assertEqual(settings["cuda_graph"], {"max_bs": 16, "backend": "pallas"})
        self.assertEqual(settings["callback"], "object")

    def test_capture_config_digest_ignores_where_the_model_loads_from(self):
        def digest(path, chunked_prefill_size=8192):
            server_args = SimpleNamespace(chunked_prefill_size=chunked_prefill_size)
            return pp_wire.capture_config_digest(
                {
                    "model": {
                        "_name_or_path": path,
                        "text_config": {"_name_or_path": path, "x": 1},
                    },
                    "serving": pp_wire.serving_settings(server_args),
                }
            )

        self.assertEqual(digest("/host-a/model"), digest("/host-b/model"))
        # A serving setting that changes the traced forward changes it.
        self.assertNotEqual(digest("/host-a/model"), digest("/host-a/model", 4096))

    def test_capture_is_off_while_the_table_names_an_order(self):
        with tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.override("/tmp/capture"):
            for table in ("8192:col", "8192:sideways"):
                with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(table):
                    # Not raised here: the hand-off build raises it.
                    self.assertIsNone(pp_wire.capture_dir())
                    self.assertIn("CAPTURE needs", pp_wire.capture_table_conflict())
            with tpu_envs.SGLANG_TPU_PP_WIRE_TILES.override(""):
                self.assertEqual(pp_wire.capture_dir(), "/tmp/capture")
                self.assertIsNone(pp_wire.capture_table_conflict())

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
