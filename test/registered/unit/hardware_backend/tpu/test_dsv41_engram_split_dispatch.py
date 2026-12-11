"""SGLANG_TPU_DSV41_ENGRAM_SPLIT dispatch in the DSV4.1 Engram shim: the order
stage(defer) -> head -> finish_deferred -> tail -> consumer event, the staged
rows each program sees, failure cleanup, the warmup (PendingCall) path, and the
head + tail halves (engram_split_forward) against one whole layer loop."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.models.deepseek_v41 import compile_policy, engram_host
from sglang_tpu.models.deepseek_v41.engram_split import SplitPlan

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PLAN = SplitPlan(
    split_layer=14, host_hash_index=1, head_hash_indices=(0,), num_layers=40
)
L1 = torch.full((4, 2), 1, dtype=torch.int32)
L14 = torch.full((4, 2), 14, dtype=torch.int32)


class _Upload:
    def __init__(self, name):
        self.name = name
        self.needs_consumer = True
        self.consumers = None
        self.consumer_event = None

    def record_consumers(self, consumers):
        self.consumers = consumers
        self.needs_consumer = False

    def record_consumer_event(self, event):
        self.consumer_event = event
        self.needs_consumer = False


class _Coordinator:
    """Records the calls the shim makes, in order."""

    def __init__(self, log, *, verify_mirror=False, event=True):
        self.log = log
        self.started = False
        self.verify_mirror = verify_mirror
        self.event = event
        self._deferred = None
        self.up1, self.up14 = _Upload("L1"), _Upload("L14")

    def _stage(self, defer):
        if not defer:
            return (L1, L14), [self.up1, self.up14], 2
        assert defer == frozenset({1})

        def finish():
            self.log.append("finish_deferred")
            if self.verify_mirror:
                # The whole host part runs here, after the head.
                self.log.append("d2h_draft_ids")
                self.log.append("host_hash")
                return (L1, L14), [self.up14]
            return (L1, L14), [self.up14]

        self._deferred = finish
        if self.verify_mirror:
            return (L1,), [], 2
        return (L1,), [self.up1], 2

    def stage_from_hashes(self, hashes, padded_tokens, defer=frozenset()):
        self.log.append(("stage", tuple(sorted(defer))))
        return self._stage(defer)

    def stage_verify(self, input_ids, forward_batch, defer=frozenset()):
        self.log.append(("stage_verify", tuple(sorted(defer))))
        if not defer:
            self.log.append("d2h_draft_ids")
            self.log.append("host_hash")
        return self._stage(defer)

    def finish_deferred(self):
        deferred, self._deferred = self._deferred, None
        return None if deferred is None else deferred()

    def discard_deferred(self):
        self.log.append("discard_deferred")
        self._deferred = None

    def make_consumer_event(self):
        self.log.append("consumer_event")
        return "event" if self.event else None

    def record_consumer_event(self, uploads, event):
        self.log.append(("record_event", tuple(u.name for u in uploads)))
        for u in uploads:
            u.record_consumer_event(event)

    def bind_consumer_event(self, uploads, event):
        self.log.append(("bind_event", tuple(u.name for u in uploads)))

    def record_consumers(self, uploads, consumers):
        self.log.append(("record_consumers", tuple(u.name for u in uploads)))
        for u in uploads:
            if u.needs_consumer:
                u.record_consumers(consumers)

    def has_next_prompt_prefetch(self):
        return True

    def finish_forward(self, padded_tokens):
        self.log.append("finish_forward")

    def flush_consumers(self, consumers):
        self.log.append("flush_consumers")


def _batch(mode=ForwardMode.DECODE):
    return SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int64),
        positions=torch.arange(4),
        forward_mode=mode,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )


def _shim(log, coordinator, *, split=True, pending=False, fail=None):
    seen = {}

    def program(stage):
        def run(ids, pos, fb, *a, **kw):
            seen[stage] = fb.tpu_engram_staged
            seen[stage + "_ids_layers"] = fb.tpu_engram_local_ids.shape[1]
            if stage == "tail":
                seen["carry"] = kw["split_carry"]
            log.append(stage)
            if fail == stage:
                raise RuntimeError(stage)
            out = (torch.ones(4, 3), torch.ones(4, 2)) if stage == "head" else "logits"
            if pending:
                log.append(stage + "_queued")

                def wait(out=out):
                    log.append(stage + "_run")
                    return out

                return PendingCall(wait)
            return out

        return run

    def whole(ids, pos, fb, *a, **kw):
        log.append("whole")
        seen["whole"] = fb.tpu_engram_staged
        return "logits"

    policy = SimpleNamespace(
        _engram_hasher=SimpleNamespace(),
        model_runner=SimpleNamespace(model=SimpleNamespace(), device="cpu"),
        _engram_split_plan=lambda: _PLAN,
        _split_key_stage=None,
    )
    if split:
        policy._split_programs = compile_policy._SplitPrograms(
            head=program("head"),
            head_warmup=program("head"),
            tail=program("tail"),
            tail_warmup=program("tail"),
        )
    shim = object.__new__(compile_policy._EngramCompiledForwardShim)
    shim.policy = policy
    shim.warmup_async_fn = "warmup" if pending else None
    shim.fn = whole
    return shim, seen, whole


def _run(shim, fn, fb, coordinator, *, mode_verify=False):
    def base_forward(self, wrapped, ids, pos, fbatch, *a, **kw):
        return wrapped(ids, pos, fbatch, *a, **kw)

    with (
        patch.object(CompiledForwardShim, "_forward", base_forward),
        patch.object(
            engram_host, "get_or_create_coordinator", return_value=coordinator
        ),
        patch.object(engram_host, "device_history", return_value=None),
        patch.object(engram_host, "move_hasher_to_host"),
        patch.object(engram_host, "flush_engram_commits"),
        patch.object(engram_host, "host_hash_ids", return_value=torch.zeros(4, 2, 2)),
        patch.object(
            compile_policy,
            "_placeholder_carry",
            return_value=(torch.zeros(4, 3), torch.zeros(4, 2)),
        ),
    ):
        return shim._forward(fn, fb.input_ids, fb.positions, fb)


class TestSplitDispatch(unittest.TestCase):
    def test_split_off_runs_the_whole_forward_as_before(self):
        log = []
        coordinator = _Coordinator(log)
        shim, seen, whole = _shim(log, coordinator, split=False)
        fb = _batch()
        out = _run(shim, whole, fb, coordinator)
        self.assertEqual(out, "logits")
        self.assertEqual(
            log,
            [
                ("stage", ()),
                "whole",
                "consumer_event",
                ("record_event", ("L1", "L14")),
                "finish_forward",
            ],
        )
        self.assertEqual(len(seen["whole"]), 2)
        self.assertIsNone(fb.tpu_engram_staged)

    def test_split_order_and_staged_rows(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.IDLE):
            with self.subTest(mode=mode):
                log = []
                coordinator = _Coordinator(log)
                shim, seen, whole = _shim(log, coordinator)
                fb = _batch(mode)
                out = _run(shim, whole, fb, coordinator)
                self.assertEqual(out, "logits")
                self.assertEqual(
                    log,
                    [
                        ("stage", (1,)),
                        "head",
                        "finish_deferred",
                        "tail",
                        "consumer_event",
                        ("record_event", ("L1", "L14")),
                        "finish_forward",
                        "discard_deferred",
                    ],
                )
                # The head sees the HBM layer only; the tail every layer.
                self.assertEqual(len(seen["head"]), 1)
                self.assertIs(seen["head"][0], L1)
                self.assertEqual(seen["head_ids_layers"], 1)
                self.assertEqual(len(seen["tail"]), 2)
                self.assertIs(seen["tail"][1], L14)
                self.assertEqual(seen["tail_ids_layers"], 2)
                self.assertEqual(len(seen["carry"]), 2)
                self.assertIsNone(fb.tpu_engram_staged)
                self.assertIsNone(fb.tpu_engram_local_ids)
                self.assertIsNone(shim.policy._split_key_stage)

    def test_consumers_without_events(self):
        log = []
        coordinator = _Coordinator(log, event=False)
        shim, _, whole = _shim(log, coordinator)
        _run(shim, whole, _batch(), coordinator)
        self.assertIn(("record_consumers", ("L1", "L14")), log)
        self.assertLess(log.index("tail"), log.index("flush_consumers"))
        self.assertLess(log.index("flush_consumers"), log.index("finish_forward"))

    def test_deferred_verify_does_no_host_work_before_the_head(self):
        log = []
        coordinator = _Coordinator(log, verify_mirror=True)
        coordinator.started = False
        shim, seen, whole = _shim(log, coordinator)
        fb = _batch(ForwardMode.TARGET_VERIFY)
        _run(shim, whole, fb, coordinator)
        head = log.index("head")
        self.assertNotIn("d2h_draft_ids", log[:head])
        self.assertNotIn("host_hash", log[:head])
        self.assertLess(head, log.index("d2h_draft_ids"))
        self.assertLess(log.index("host_hash"), log.index("tail"))
        self.assertEqual(log[0], ("stage_verify", (1,)))
        self.assertEqual(len(seen["head"]), 1)
        self.assertEqual(len(seen["tail"]), 2)
        self.assertIn(("record_event", ("L14",)), log)

    def test_failures_discard_the_deferred_stage(self):
        for stage in ("head", "tail"):
            with self.subTest(stage=stage):
                log = []
                coordinator = _Coordinator(log)
                shim, _, whole = _shim(log, coordinator, fail=stage)
                fb = _batch()
                with self.assertRaisesRegex(RuntimeError, stage):
                    _run(shim, whole, fb, coordinator)
                self.assertNotIn("tail" if stage == "head" else "finish_forward", log)
                self.assertIn("discard_deferred", log)
                self.assertNotIn("consumer_event", log)
                # Every activated upload is released (no pending consumer).
                self.assertFalse(coordinator.up1.needs_consumer)
                if stage == "tail":
                    self.assertFalse(coordinator.up14.needs_consumer)
                self.assertIsNone(fb.tpu_engram_staged)
                self.assertIsNone(shim.policy._split_key_stage)

    def test_warmup_queues_head_and_tail_and_runs_both(self):
        log = []
        coordinator = _Coordinator(log)
        shim, seen, _ = _shim(log, coordinator, pending=True)
        fb = _batch(ForwardMode.EXTEND)
        out = _run(shim, "warmup", fb, coordinator)
        self.assertIsInstance(out, PendingCall)
        # Both programs are queued (traced) before anything runs.
        self.assertLess(log.index("head_queued"), log.index("tail_queued"))
        self.assertNotIn("head_run", log)
        self.assertIn(("record_consumers", ("L1", "L14")), log)
        # The tail was traced on the placeholder carry.
        self.assertEqual(seen["carry"][0].shape, (4, 3))
        self.assertEqual(out.wait(), "logits")
        self.assertLess(log.index("head_run"), log.index("tail_run"))
        self.assertEqual(log[-1], ("bind_event", ("L1", "L14")))

    def test_device_history_is_refused(self):
        log = []
        coordinator = _Coordinator(log)
        shim, _, whole = _shim(log, coordinator)
        fb = _batch()
        with (
            patch.object(
                engram_host, "get_or_create_coordinator", return_value=coordinator
            ),
            patch.object(engram_host, "device_history", return_value=object()),
            self.assertRaisesRegex(ValueError, "DEVICE_HISTORY"),
        ):
            shim._forward(whole, fb.input_ids, fb.positions, fb)


class TestSplitForwardHalves(unittest.TestCase):
    """head_forward + tail_forward over a small layer loop equal one loop."""

    def _model(self, n):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        class Loop:
            def __init__(self):
                self.start_layer, self.end_layer = 0, n
                self.late_layer_start = None
                self.decoder_replay_tail = None
                self.dspark_layers_to_capture = None
                self.hc_mult = 2
                self.embed_tokens = lambda ids: ids.float()[:, None].repeat(1, 3)

            def _forward_layers_hc_pre_from_prev(
                self, positions, hidden, fb, ids, ids_g, cap, aux, initial_state=None
            ):
                state = mhc.HcState(hidden) if initial_state is None else initial_state
                for i in range(self.start_layer, self.end_layer):
                    pre = (
                        torch.ones(hidden.shape[0], 2)
                        if state.pre is None
                        else state.pre
                    )
                    state = mhc.HcState(
                        state.residual * pre.sum(-1)[:, None, None] + i, pre * (i + 2)
                    )
                return state.residual, state.pre, None

        loop = Loop()
        lm = SimpleNamespace(
            model=loop, prepare_language_model_inputs=lambda ids, fb, e: (ids, e)
        )
        return lm, loop

    def test_head_then_tail_equals_whole(self):
        from sglang_tpu.models.deepseek_v41 import engram_split_forward as split

        lm, loop = self._model(5)
        ids = torch.arange(3)
        fb = SimpleNamespace()
        parallel = SimpleNamespace(attn_dp_size=1)

        def forward(ids, pos, fb):
            hidden = torch.ones(3, 2, 3)
            return loop._forward_layers_hc_pre_from_prev(
                pos, hidden, fb, ids, ids, False, None
            )[:2]

        with (
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch(
                "sglang.kernels.ops.layernorm.mhc.hc_broadcast",
                lambda h, m: h[:, None].repeat(1, m, 1) * 0 + 1,
            ),
        ):
            whole = forward(ids, ids, fb)
            carry = split.head_forward(lm, 2, ids, ids, fb)
            self.assertEqual((loop.start_layer, loop.end_layer), (0, 5))
            out = split.tail_forward(forward, lm, 2, ids, ids, fb, split_carry=carry)
        self.assertEqual((loop.start_layer, loop.end_layer), (0, 5))
        self.assertNotIn("_forward_layers_hc_pre_from_prev", loop.__dict__)
        torch.testing.assert_close(out[0], whole[0])
        torch.testing.assert_close(out[1], whole[1])

    def test_head_refuses_a_late_tail_before_the_split(self):
        from sglang_tpu.models.deepseek_v41 import engram_split_forward as split

        lm, loop = self._model(5)
        loop.late_layer_start = 1
        with self.assertRaises(AssertionError):
            split.head_forward(lm, 2, torch.arange(3), torch.arange(3), None)

    def test_skip_empty_decoder_passes_initial_state(self):
        from sglang_tpu.models.deepseek_v41 import decoder_replay

        got = {}

        def original(model, *args, **kwargs):
            got.update(kwargs)
            return "out"

        model = SimpleNamespace(late_layer_start=None)
        with patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=SimpleNamespace(),
        ):
            out = decoder_replay.skip_empty_decoder(
                original, model, 1, 2, 3, 4, 5, False, None, initial_state="s"
            )
            self.assertEqual(out, "out")
            self.assertEqual(got, {"initial_state": "s"})
            got.clear()
            decoder_replay.skip_empty_decoder(
                original, model, 1, 2, 3, 4, 5, False, None
            )
            self.assertEqual(got, {})


if __name__ == "__main__":
    unittest.main()
