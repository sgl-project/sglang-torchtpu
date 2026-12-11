"""SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED: TpuSpecWorker._accept's simulated real-draft-token
branch as one compiled op (simulated_real_accept_top_k_step for top-k verify ids,
simulated_real_accept_logits_step for full-vocab logits, as DSV4.1 under attention DP)
gives the same AcceptResult, bit for bit, as the eager branch it replaces; warmup covers
every bucket with serving's signatures (and nothing on a PD prefill server); and the ops
trace whole (no graph break), so one program serves each bucket."""

import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as bsw
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    simulated_real_accept_logits_step,
    simulated_real_accept_top_k_step,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

VOCAB = 4096
FLAG = tpu_envs.SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED
DECODE = types.SimpleNamespace(disaggregation_mode="null")
PREFILL = types.SimpleNamespace(disaggregation_mode="prefill")


def _inputs(pbs, n, seed, *, dead=(), short=()):
    g = torch.Generator().manual_seed(seed)
    rows = pbs * (n + 1)
    top_ids = torch.randint(0, VOCAB, (rows, TARGET_CANDIDATES), generator=g).to(
        torch.int32
    )
    draft_tokens = torch.randint(0, VOCAB, (pbs, n), generator=g)
    forced = torch.randint(0, n + 1, (pbs,), generator=g)
    num_verify = torch.full((pbs,), n, dtype=torch.int32)
    for i in short:
        num_verify[i] = 1
    seq_lens = torch.randint(1, 1_000_000, (pbs,), generator=g)
    live = torch.ones((pbs,), dtype=torch.bool)
    for i in dead:
        live[i] = False
    return top_ids, draft_tokens, forced, num_verify, seq_lens, live


def _logits_with_argmax(ids):
    """[rows, VOCAB] float32 logits whose first maximum is ids, with a tie at a higher
    index (so a different tie rule would show)."""
    g = torch.Generator().manual_seed(5)
    rows = torch.arange(ids.shape[0])
    ids = ids.long()
    logits = torch.rand((ids.shape[0], VOCAB), generator=g)
    tie = (ids + 7) % VOCAB
    logits[rows, tie] = torch.where(tie > ids, 2.0, 1.5)
    logits[rows, ids] = 2.0
    return logits


def _stub(forced):
    """A TpuSpecWorker with only what the simulated branch of _accept reads."""
    cls = type("_AcceptOnly", (bsw.TpuSpecWorker,), {})
    cls.__abstractmethods__ = frozenset()  # the abstract hooks are never called
    w = object.__new__(cls)
    w._simulate_acc_len = 3.51
    w._simulate_real_tokens = True
    w._sim_accept_logged = set()
    w._simulated_accept = lambda pbs: (forced, None, None)
    return w


def _call_accept(worker, inputs, *, top_k):
    top_ids, draft_tokens, forced, num_verify, seq_lens, live = inputs
    bucket = types.SimpleNamespace(
        state=types.SimpleNamespace(seq_lens=seq_lens), live_mask=live
    )
    draft = types.SimpleNamespace(
        draft_tokens=draft_tokens, num_verify_drafts=num_verify
    )
    logits = types.SimpleNamespace(
        has_next_token_global_top_k=top_k,
        next_token_global_top_k_token_ids=top_ids if top_k else None,
        next_token_logits=None if top_k else _logits_with_argmax(top_ids[:, 0]),
    )
    return bsw.TpuSpecWorker._accept(worker, bucket, draft, logits)


def _assert_same(test, a, b):
    test.assertEqual(type(a), type(b))
    for name, x, y in zip(a._fields, a, b):
        test.assertEqual(x.dtype, y.dtype, name)
        test.assertEqual(x.shape, y.shape, name)
        test.assertTrue(torch.equal(x, y), name)


OPS = {
    True: ("simulated_real_accept_top_k_step", simulated_real_accept_top_k_step),
    False: ("simulated_real_accept_logits_step", simulated_real_accept_logits_step),
}


class SimAcceptCompiledTest(CustomTestCase):
    CASES = [
        dict(pbs=1, n=4, seed=0),
        dict(pbs=2, n=5, seed=1),
        dict(pbs=4, n=5, seed=2, dead=(3,)),
        dict(pbs=8, n=5, seed=3, dead=(5, 6, 7), short=(1,)),
        dict(pbs=16, n=3, seed=4, short=(0, 9)),
    ]

    def test_flag_on_equals_eager_branch_bitwise(self):
        for top_k in (True, False):
            name, fn = OPS[top_k]
            other = OPS[not top_k][0]
            for case in self.CASES:
                inputs = _inputs(
                    case["pbs"],
                    case["n"],
                    case["seed"],
                    dead=case.get("dead", ()),
                    short=case.get("short", ()),
                )
                with FLAG.override(False):
                    off = _call_accept(_stub(inputs[2]), inputs, top_k=top_k)
                with (
                    FLAG.override(True),
                    mock.patch.object(bsw, name, wraps=fn) as op,
                    mock.patch.object(bsw, other) as not_used,
                ):
                    on = _call_accept(_stub(inputs[2]), inputs, top_k=top_k)
                    self.assertEqual(op.call_count, 1, (top_k, case))
                    not_used.assert_not_called()
                _assert_same(self, on, off)
                if not top_k:
                    # Both verify forms commit the same tokens for the same target ids.
                    with FLAG.override(True):
                        both = _call_accept(_stub(inputs[2]), inputs, top_k=True)
                    _assert_same(self, on, both)

    def test_top_k_width_is_checked(self):
        inputs = list(_inputs(2, 5, 7))
        inputs[0] = inputs[0][:, :8].contiguous()
        with FLAG.override(True), self.assertRaises(AssertionError):
            _call_accept(_stub(inputs[2]), inputs, top_k=True)

    def test_engagement_logged_once_per_bucket(self):
        w = _stub(None)
        with FLAG.override(True), self.assertLogs(bsw.logger, "INFO") as on_logs:
            self.assertTrue(w._sim_accept_compiled(4))
            self.assertTrue(w._sim_accept_compiled(4))
        with FLAG.override(False), self.assertLogs(bsw.logger, "INFO") as off_logs:
            self.assertFalse(w._sim_accept_compiled(4))
        lines = [
            r
            for r in on_logs.output + off_logs.output
            if "site=sim_accept_compiled" in r
        ]
        self.assertEqual(len(lines), 2, lines)

    def test_warmup_covers_every_bucket_and_width_with_serving_signatures(self):
        for top_k in (True, False):
            self._check_warmup(top_k)

    def _check_warmup(self, top_k):
        w = _stub(None)
        w._verify_top_k_width = TARGET_CANDIDATES if top_k else None
        w._target_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(
                model_config=types.SimpleNamespace(vocab_size=VOCAB)
            )
        )
        w.device = torch.device("cpu")
        w.num_verify_rows = 6
        w.num_drafts = 5
        buckets = (1, 2, 4, 8)
        w._b_bucketer = lambda: types.SimpleNamespace(buckets=buckets)
        w.verify_widths = lambda: (6,)
        w._all_drafts = {p: torch.full((p,), 5, dtype=torch.int32) for p in buckets}
        bsw.TpuSpecWorker._build_simulated_tensors(w)
        for on, disagg in ((False, DECODE), (True, PREFILL)):
            with (
                FLAG.override(on),
                mock.patch.object(bsw, "get_disagg", return_value=disagg),
                mock.patch.object(bsw, "warmup_compiled_op") as wc,
            ):
                w._warmup_sim_accept_compiled()
                wc.assert_not_called()
        with (
            FLAG.override(True),
            mock.patch.object(bsw, "get_disagg", return_value=DECODE),
            mock.patch.object(bsw, "warmup_compiled_op") as wc,
        ):
            w._warmup_sim_accept_compiled()
        # Full-vocab always (sampled batches verify without top-k); top-k when reachable.
        forms = [False, True] if top_k else [False]
        self.assertEqual(wc.call_count, len(buckets) * len(forms))
        calls = iter(wc.call_args_list)
        for form in forms:
            for pbs in buckets:
                op, *args = next(calls).args
                self.assertIs(op, getattr(bsw, OPS[form][0]))
                serving = list(_inputs(pbs, 5, 0))
                if not form:
                    serving[0] = _logits_with_argmax(serving[0][:, 0])
                for warm, live in zip(args, serving):
                    self.assertEqual((warm.shape, warm.dtype), (live.shape, live.dtype))

    def test_eager_consumers_warm_on_the_compiled_accept_outputs(self):
        w = _stub(None)
        w._target_worker = types.SimpleNamespace(
            model_runner=types.SimpleNamespace(
                model_config=types.SimpleNamespace(vocab_size=VOCAB)
            )
        )
        w.device = torch.device("cpu")
        w.num_verify_rows, w.num_drafts = 6, 5
        w._b_bucketer = lambda: types.SimpleNamespace(buckets=(2,))
        w._all_drafts = {2: torch.full((2,), 5, dtype=torch.int32)}
        bsw.TpuSpecWorker._build_simulated_tensors(w)
        with mock.patch.object(bsw, "get_disagg", return_value=DECODE):
            with FLAG.override(False):
                base = w._warmup_accept(2, 6)
            with (
                FLAG.override(True),
                mock.patch.object(
                    bsw,
                    "simulated_real_accept_logits_step",
                    wraps=simulated_real_accept_logits_step,
                ) as op,
            ):
                warm = w._warmup_accept(2, 6)
                self.assertEqual(op.call_count, 1)
        for name, x, y in zip(base._fields, base, warm):
            self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype), name)

    def test_ops_trace_without_graph_breaks(self):
        inputs = _inputs(4, 5, 11, dead=(2,))
        logits_inputs = (_logits_with_argmax(inputs[0][:, 0]), *inputs[1:])
        for op, args in (
            (simulated_real_accept_top_k_step, inputs),
            (simulated_real_accept_logits_step, logits_inputs),
        ):
            torch._dynamo.reset()
            fn = torch.compile(op.__wrapped__, fullgraph=True, backend="eager")
            _assert_same(self, fn(*args), op(*args))


if __name__ == "__main__":
    unittest.main()
