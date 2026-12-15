"""SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: a busy DSpark decode step's deterministic
accept (sim_logits / sim_top_k / greedy_logits / greedy_top_k) runs inside
commit's compiled draft KV writer instead of its own compiled op.

Through the public entries on CPU: TpuSpecWorker._forward_decode -> the real
step -> draft (stubbed) -> the real verify (target forward stubbed: logits or
the distributed top-k, as _verify_logits_output_mode asks) -> _accept or the
PendingAccept -> the real TpuBlockSpecWorker.commit -> TpuBlockDraftWorker
.write_draft_kv -> the compile policy's appender -> the real
_write_draft_kv_eager (the KV write itself stubbed: the tail is a fresh value
read from the hidden rows). The writer records its direct_compile
specialization key per call and returns fresh buffers, as a TPU program does.

Checks: env off keeps the call structure, keys and warmups; env on, every busy
decode at every bucket hits a warmed fused key, idle steps the packed key, and
no standalone accept op runs on a busy step; values and dtypes are bitwise the
env-off ones for every fusable variant (EAGER_INT32 on and off); the accepts
that do not fuse are unchanged; the one predicate equals the warm set."""

import contextlib
import itertools
import random
import types
import unittest
from unittest import mock

import torch
from torch.utils._pytree import tree_map

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import spec_decode_compile_policy_dflash as dflash_policy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import packed_result as pr
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.block_draft_worker import (
    TpuBlockDraftWorker,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    FUSED_ACCEPT,
    FUSED_ACCEPT_OPS,
    TARGET_CANDIDATES,
    fused_accept_warm_args,
)
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BucketState,
    DraftResult,
    PendingAccept,
    SpecState,
    VerifyRows,
)
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

FLAG = tpu_envs.SGLANG_TPU_DSV41_ACCEPT_IN_WRITER
PACK = tpu_envs.SGLANG_TPU_DSV41_PACKED_RESULT_D2H
SIM_COMPILED = tpu_envs.SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED
INT32 = tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS
BUCKETS = (1, 2, 4, 8, 16)
HIDDEN = 4
VOCAB = 96
TOP_K_WIDTH = 8
_LIVE = base.live_result_rows
# The standalone accept ops, by the base worker's module-level name.
_OP_NAMES = {
    "sim_logits": "simulated_real_accept_logits_step",
    "sim_top_k": "simulated_real_accept_top_k_step",
    "greedy_logits": "accept_greedy_step",
    "greedy_top_k": "accept_greedy_top_k_step",
}
_OTHER_OPS = (
    "finalize_accept",
    "accept_target_only_step",
    "accept_sampled_step",
    "accept_sampled_filtered_step",
    "accept_candidates_step",
    "accept_top_k_candidates_step",
)


def _target_only_stand_in(
    target_logits, draft_tokens, num_verify_drafts, *sampling_and_tail
):
    """accept_target_only_step's call shape on CPU (its filter needs a TPU):
    greedy values, the next rng_step."""
    *_, seq_lens, live_mask, rng_step = sampling_and_tail
    accept = spec_ops._accept_greedy_body(
        target_logits, draft_tokens, num_verify_drafts, seq_lens, live_mask
    )
    return accept, rng_step + 1


_CPU_STAND_INS = {"accept_target_only_step": _target_only_stand_in}


def _fresh(out):
    return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out)


class _Policy(TpuBlockSpecDecodeCompilePolicyMixin):
    """The draft compile policy's padded appender and warmups, on a shell."""


class _DraftWorker(TpuBlockDraftWorker):
    """The block draft worker's writer entry; the KV write itself is stubbed."""

    swa_ring_pool = None
    full_to_swa = None

    def draft_context(self):
        return contextlib.nullcontext()

    def _write_draft_kv_tail(self, **kwargs):
        # A value read after the write, as the real writers return.
        return kwargs["target_hidden"][:1, :1].to(torch.float32).sum(dim=1) + 1


_DraftWorker.__abstractmethods__ = frozenset()
_Policy.__abstractmethods__ = frozenset()


class _Writer:
    """The compiled writer as serving sees it: keys and keyword structure
    recorded, fresh output buffers."""

    def __init__(self, fn):
        self.fn = fn
        self.keys = []
        self.structures = []
        self.inputs = []

    def __call__(self, **kwargs):
        self.keys.append(dflash_policy._kv_appender_specialization_key(**kwargs))
        self.structures.append(tuple(kwargs))
        self.inputs.append(kwargs.get("accept_inputs"))
        return _fresh(self.fn(**kwargs))


def _policy_and_draft(width, pack):
    policy = object.__new__(_Policy)
    policy.b_bucketer = types.SimpleNamespace(
        buckets=list(BUCKETS),
        next_bucket=lambda n: next(b for b in BUCKETS if b >= n),
    )
    policy.t_bucketer = None
    policy.draft_token_num = width
    policy.dflash_target_hidden_size = HIDDEN
    policy.model_runner = types.SimpleNamespace(
        device="cpu", dtype=torch.float32, spec_algorithm=SpeculativeAlgorithm.DSPARK
    )
    policy._dummy_out_cache_loc_dtype = lambda mode: torch.int64
    policy._precompile_shapes = lambda label, shapes, run: [run(s) for s in shapes]
    policy.pack_result_d2h = pack
    draft = object.__new__(_DraftWorker)
    draft.model_runner = types.SimpleNamespace(compile_policy=policy)
    draft.pack_result_d2h = pack
    policy._compiled_kv_appender = _Writer(draft._write_draft_kv_eager)
    return policy, draft


class _Shell(bsw.TpuBlockSpecWorker):
    _supports_packed_result_d2h = True
    _supports_accept_in_writer = True


_Shell.__abstractmethods__ = frozenset()


def _worker(
    *,
    width,
    mode,
    top_k=False,
    rank_check=0,
    tp=1,
    linear=False,
    cls=_Shell,
    acc_len=3.0,
):
    """A block worker shell with the decisions __init__ makes (read under the
    caller's env overrides). mode: "sim" (real-draft-token simulation), "fixed"
    (fixed-token simulation) or "real" (real acceptance)."""
    w = object.__new__(cls)
    w._spec_algorithm = SpeculativeAlgorithm.DSPARK
    w._packed_result_d2h = pr.packed_result_d2h_decision(w)
    w._rank_check_interval = rank_check
    w._tp_group = types.SimpleNamespace(world_size=tp)
    w._target_has_linear_attn = linear
    w._accept_in_writer = bsw._accept_in_writer_decision(w)
    w.num_verify_rows = width
    w.num_drafts = width - 1
    w.device = torch.device("cpu")
    w._relay_pad = False
    w._verify_input_pack = False
    w._compiled_tail_flag = False
    w._verify_top_k_width = TOP_K_WIDTH if top_k else None
    w._simulate_acc_len = acc_len if mode in ("sim", "fixed") else 0
    w._simulate_real_tokens = mode == "sim"
    w._sim_accept_logged = set()
    w._sim_accept_on_device = w._sim_accept_on_device_decision()
    w._sim_draw_params = (
        torch.tensor(spec_ops.simulated_draw_params(acc_len, width), dtype=torch.int32)
        if w._sim_accept_on_device
        else None
    )
    w._verify_ct = 0
    w._rng_step = torch.zeros((1,), dtype=torch.int64)
    w._accept_threshold_single = 1.0
    w._accept_threshold_acc = 1.0
    w._block_verification = False
    w._step_host_rows = None
    w._new_step_host_rows = lambda **kw: None
    w._slot_kv_len_bound = lambda vi: 0
    w.make_verify_input = lambda **kw: None
    w._b_bucketer = lambda: types.SimpleNamespace(buckets=list(BUCKETS))
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            ngram_embedding_manager=types.SimpleNamespace(engram_hasher=None),
            model_config=types.SimpleNamespace(vocab_size=VOCAB),
            attn_backend=None,
        )
    )
    int_dtype = spec_int_dtype()
    w._all_drafts = {
        pbs: torch.full((pbs,), width - 1, dtype=torch.int32) for pbs in BUCKETS
    }
    w._simulated_correct = {
        (pbs, n): torch.full((pbs,), n, dtype=int_dtype)
        for pbs in BUCKETS
        for n in range(width)
    }
    policy, draft = _policy_and_draft(width, w._packed_result_d2h)
    w._block_draft_worker = draft
    return w, policy


class _Case:
    """One decode step's random inputs: drafts, a target whose argmax accepts a
    random prefix of them, forced accept lengths, verify caps, lengths, live
    rows (bs of pbs) and the batch kind."""

    def __init__(self, gen, *, pbs, bs, width, sampled=False, candidates=False):
        n = width - 1
        int_dtype = spec_int_dtype()
        self.pbs, self.bs, self.width = pbs, bs, width
        self.draft_tokens = torch.randint(0, VOCAB, (pbs, n), generator=gen).to(
            int_dtype
        )
        accept_prefix = torch.randint(0, n + 1, (pbs,), generator=gen)
        argmax = torch.randint(0, VOCAB, (pbs, n + 1), generator=gen)
        for r in range(pbs):
            k = int(accept_prefix[r])
            argmax[r, :k] = self.draft_tokens[r, :k].long()
            if k < n:
                argmax[r, k] = (self.draft_tokens[r, k].long() + 1) % VOCAB
        self.argmax = argmax.reshape(-1)
        rows = pbs * (n + 1)
        logits = torch.rand((rows, VOCAB), generator=gen)
        logits[torch.arange(rows), self.argmax] = 2.0
        self.logits = logits
        top_ids = torch.randint(0, VOCAB, (rows, TARGET_CANDIDATES), generator=gen)
        top_ids[:, 0] = self.argmax
        self.top_ids = top_ids.to(torch.int32)
        self.top_logits = torch.rand((rows, TARGET_CANDIDATES), generator=gen)
        self.forced = torch.randint(0, n + 1, (pbs,), generator=gen).to(int_dtype)
        num_verify = torch.full((pbs,), n, dtype=torch.int32)
        short = torch.rand((pbs,), generator=gen) < 0.25
        num_verify[short] = torch.randint(
            0, n + 1, (int(short.sum()),), generator=gen
        ).to(torch.int32)
        self.num_verify = num_verify.to(torch.int32)
        self.live = torch.zeros((pbs,), dtype=torch.bool)
        self.live[:bs] = True
        self.seq_lens = (torch.randint(1, 10**6, (pbs,), generator=gen) * self.live).to(
            int_dtype
        )
        self.bonus = torch.randint(0, VOCAB, (pbs,), generator=gen).to(int_dtype)
        self.sampled = sampled
        self.candidates = candidates
        if sampled:
            self.temperatures = torch.ones((pbs,), dtype=torch.float32)
            self.top_ks = torch.full((pbs,), 4, dtype=torch.int32)
            self.top_ps = torch.ones((pbs,), dtype=torch.float32)
            self.min_ps = torch.zeros((pbs,), dtype=torch.float32)


def _rows(pbs, width):
    """Verify rows as serving's: spec_int_dtype positions, int64 cache locs."""
    locs = torch.arange(pbs * width, dtype=torch.int64).reshape(pbs, width)
    positions = locs.to(spec_int_dtype())
    return VerifyRows(
        positions=positions,
        cache_locs=locs,
        flat_positions=positions.reshape(-1).clone(),
        flat_cache_locs=locs.reshape(-1).clone(),
    )


class _Run:
    """One _forward_decode through the real step / verify / commit; records the
    standalone accept ops called, verify's keywords and the step's return."""

    def __init__(self, worker, case):
        self.worker, self.case = worker, case
        self.op_calls = []
        self.verify_kwargs = []
        self.steps = []
        self.forced_draws = 0
        # A verify whose logits form differs from the requested one.
        self.force_full_vocab = False

    def __call__(self):
        w, c = self.worker, self.case
        pbs, width = c.pbs, c.width
        state = SpecState(
            bonus_tokens=c.bonus,
            seq_lens=c.seq_lens,
            req_pool_indices=torch.arange(pbs, dtype=torch.int64) * c.live,
        )
        bucket = BucketState(
            key=state.req_pool_indices,
            state=state,
            live_mask=c.live,
            temperatures=c.temperatures if c.sampled else None,
            top_ks=c.top_ks if c.sampled else None,
            top_ps=c.top_ps if c.sampled else None,
            min_ps=c.min_ps if c.sampled else None,
        )
        w._decode_bucket = lambda batch, n: pbs
        w._bucket_state = lambda batch, p, vi: bucket
        cand = (
            (
                torch.zeros((pbs, width - 1, TARGET_CANDIDATES), dtype=torch.int64),
                torch.zeros((pbs, width - 1, TARGET_CANDIDATES)),
            )
            if c.candidates
            else None
        )
        draft = DraftResult(
            draft_tokens=c.draft_tokens,
            draft_logits=None,
            num_verify_drafts=c.num_verify,
            draft_candidates=cand,
        )
        w.draft = lambda batch, b, rows, vi: draft

        def forward_target_verify(**kw):
            hidden = (
                torch.arange(pbs * width * HIDDEN, dtype=torch.float32)
                .reshape(pbs * width, HIDDEN)
                .add(1)
            )
            if (
                kw["logits_output_mode"] is LogitsOutputMode.DISTRIBUTED_TOP_K
                and not self.force_full_vocab
            ):
                return LogitsProcessorOutput(
                    next_token_logits=None,
                    hidden_states=hidden,
                    next_token_global_top_k_logits=c.top_logits,
                    next_token_global_top_k_token_ids=c.top_ids,
                )
            return LogitsProcessorOutput(
                next_token_logits=c.logits, hidden_states=hidden
            )

        w._forward_target_verify = forward_target_verify

        def simulated_accept(p):
            self.forced_draws += 1
            return (
                c.forced,
                c.bonus,
                c.draft_tokens,
            )

        w._simulated_accept = simulated_accept
        real_verify = type(w).verify

        def verify(*a, **kw):
            self.verify_kwargs.append(tuple(sorted(kw)))
            return real_verify(w, *a, **kw)

        w.verify = verify
        real_step = type(w).step

        def step(*a, **kw):
            out = real_step(w, *a, **kw)
            self.steps.append(out)
            return out

        w.step = step
        batch = types.SimpleNamespace(
            seq_lens=torch.zeros(c.bs, dtype=torch.int64),
            req_pool_indices=torch.arange(c.bs, dtype=torch.int64),
        )
        vi = types.SimpleNamespace(
            seq_lens_cpu=torch.zeros(c.bs, dtype=torch.int64),
            verify_cache_candidates=None,
            committed_lens=None,
            req_pool_indices_cpu=None,
        )
        patches = [
            mock.patch.object(
                base.TpuSpecVerifyInput, "from_batch", lambda *a, **k: vi
            ),
            mock.patch.object(base, "live_result_rows", lambda *a: _fresh(_LIVE(*a))),
            mock.patch.object(base, "select_verify_rows", lambda *a: _rows(pbs, width)),
            mock.patch.object(base.slot_metadata, "prepare", lambda *a, **k: None),
        ]
        for name in (*_OP_NAMES.values(), *_OTHER_OPS):
            real = _CPU_STAND_INS.get(name, getattr(base, name))

            def recorded(*a, _name=name, _real=real, **k):
                self.op_calls.append(_name)
                # A compiled op's outputs are fresh buffers.
                return _fresh(_real(*a, **k))

            patches.append(mock.patch.object(base, name, recorded))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return base.TpuSpecWorker._forward_decode(w, batch)


def _decode(flag, *, width, mode, case_kw, seed, top_k=False, int32=False, **wkw):
    with (
        FLAG.override(flag),
        PACK.override(True),
        INT32.override(int32),
        SIM_COMPILED.override(True),
    ):
        worker, policy = _worker(width=width, mode=mode, top_k=top_k, **wkw)
        case = _Case(torch.Generator().manual_seed(seed), width=width, **case_kw)
        run = _Run(worker, case)
        result = run()
    return worker, policy, run, result


def _idle_commit(worker, *, pbs, width):
    """An idle DP rank's commit (_forward_idle_draft_verify): finalize_accept on
    all-padding rows, then commit, as today."""
    int_dtype = spec_int_dtype()
    accept = spec_ops.finalize_accept(
        torch.zeros((pbs, width - 1), dtype=int_dtype),
        torch.zeros((pbs,), dtype=int_dtype),
        torch.zeros((pbs,), dtype=int_dtype),
        torch.zeros((pbs,), dtype=int_dtype),
        torch.zeros((pbs,), dtype=torch.bool),
    )
    state = SpecState(
        bonus_tokens=torch.zeros((pbs,), dtype=int_dtype),
        seq_lens=torch.zeros((pbs,), dtype=int_dtype),
        req_pool_indices=torch.zeros((pbs,), dtype=torch.int64),
    )
    return bsw.TpuBlockSpecWorker.commit(
        worker,
        None,
        state,
        _rows(pbs, width),
        types.SimpleNamespace(seq_lens_cpu=torch.zeros(0)),
        LogitsProcessorOutput(
            next_token_logits=None, hidden_states=torch.ones(pbs * width, HIDDEN)
        ),
        accept,
    )


def _assert_tensors_same(test, a, b, msg):
    test.assertEqual(type(a), type(b), msg)
    if isinstance(a, torch.Tensor):
        test.assertEqual((a.dtype, tuple(a.shape)), (b.dtype, tuple(b.shape)), msg)
        test.assertTrue(torch.equal(a, b), (msg, a, b))
        return
    if isinstance(a, tuple):
        names = getattr(a, "_fields", range(len(a)))
        test.assertEqual(len(a), len(b), msg)
        for name, x, y in zip(names, a, b):
            if x is None or y is None:
                test.assertIs(x, y, (msg, name))
            elif isinstance(x, (torch.Tensor, tuple)):
                _assert_tensors_same(test, x, y, (msg, name))
            else:
                test.assertEqual(x, y, (msg, name))
        return
    test.assertEqual(a, b, msg)


def _assert_steps_same(test, on, off, msg):
    """The step's return (committed state, packed tail, accept) and the decode
    result's host-bound fields, bitwise with dtypes."""
    (c_on, _, a_on), (c_off, _, a_off) = on.steps[-1], off.steps[-1]
    _assert_tensors_same(test, a_on, a_off, (msg, "accept"))
    _assert_tensors_same(test, c_on.state, c_off.state, (msg, "state"))
    _assert_tensors_same(
        test, c_on.kv_fence_tail, c_off.kv_fence_tail, (msg, "kv_fence_tail")
    )


def _assert_results_same(test, r_on, r_off, msg):
    for name in ("next_token_ids", "accept_lens", "block_accept_lens", "new_seq_lens"):
        _assert_tensors_same(
            test, getattr(r_on, name), getattr(r_off, name), (msg, name)
        )
    for name in ("bonus_tokens", "new_seq_lens"):
        _assert_tensors_same(
            test,
            getattr(r_on.next_draft_input, name),
            getattr(r_off.next_draft_input, name),
            (msg, "next_draft_input", name),
        )


# (mode, top_k, batch kind) -> the fused variant serving takes.
FUSABLE = {
    "sim_logits": dict(mode="sim", top_k=False, case_kw={}),
    "sim_logits_sampled_tp": dict(mode="sim", top_k=True, case_kw=dict(sampled=True)),
    "sim_top_k": dict(mode="sim", top_k=True, case_kw={}),
    "greedy_logits": dict(mode="real", top_k=False, case_kw={}),
    "greedy_top_k": dict(mode="real", top_k=True, case_kw={}),
}


def _kind(key):
    """A writer key's form: "pack_tokens" (packed), "accept" (fused) or None."""
    last = key[-1]
    return last[0] if isinstance(last[0], str) else None


def _variant_of(name):
    return name.split("_sampled")[0]


class AcceptInWriterTest(CustomTestCase):
    def setUp(self):
        pr._LOGGED.clear()
        bsw._ACCEPT_IN_WRITER_LOGGED.clear()

    # (1) env off: call structure, keys and warmups as before.
    def test_env_off_identical_call_structure(self):
        width = 4
        for name, cfg in FUSABLE.items():
            for pbs, bs in ((1, 1), (4, 3), (16, 16)):
                with self.assertNoLogs(bsw.logger, "INFO"):
                    worker, policy, run, result = _decode(
                        False,
                        width=width,
                        mode=cfg["mode"],
                        top_k=cfg["top_k"],
                        case_kw=dict(pbs=pbs, bs=bs, **cfg["case_kw"]),
                        seed=pbs,
                    )
                self.assertFalse(worker._accept_in_writer)
                # verify() is called as before: no new keyword.
                self.assertEqual(run.verify_kwargs, [("grammar_barrier",)])
                # One standalone accept op per step, the variant's.
                self.assertEqual(run.op_calls, [_OP_NAMES[_variant_of(name)]])
                # The packed writer form: the same keywords and key as before.
                writer = policy._compiled_kv_appender
                self.assertEqual(
                    writer.structures,
                    [
                        (
                            "target_hidden",
                            "cache_loc",
                            "positions",
                            "cache_loc_2d",
                            "commit_lens",
                            "pack_tokens",
                        )
                    ],
                )
                int_dtype = spec_int_dtype()
                self.assertEqual(
                    writer.keys,
                    [
                        (
                            ((pbs * width, HIDDEN), torch.float32),
                            ((pbs * width,), torch.int64),
                            ((pbs * width,), torch.int64),
                            ((pbs, width), torch.int64),
                            ((pbs,), torch.int32),
                            ("pack_tokens", (pbs, width), int_dtype),
                        )
                    ],
                )
                self.assertIsNone(run.steps[-1][0].accept)
                self.assertNotIsInstance(run.steps[-1][2], PendingAccept)
                # No warm set, so no fused writer warmup.
                self.assertEqual(worker._fused_accept_warm_set(), [])
                writer.keys.clear()
                with mock.patch.object(bsw, "get_disagg", _decode_disagg):
                    bsw.TpuBlockSpecWorker._warmup_fused_accept_writer(worker)
                self.assertEqual(writer.keys, [])
                # The verify warmup builds the packed form only.
                policy._precompile_draft_append_kv_verify()
                self.assertEqual({_kind(k) for k in writer.keys}, {"pack_tokens"})

    def test_env_on_without_packed_result_is_off(self):
        with (
            FLAG.override(True),
            PACK.override(False),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            worker, _ = _worker(width=4, mode="sim")
        self.assertFalse(worker._accept_in_writer)
        self.assertIn(
            "[dsv41] site=accept_in_writer used=False why=packed_result_d2h_off",
            "".join(logs.output),
        )

    # (2) env on: busy decodes hit warmed fused keys, idle hits pack, no op calls.
    def test_env_on_every_busy_decode_hits_warmed_fused_key(self):
        rng = random.Random(7)
        for name, cfg in FUSABLE.items():
            for width, int32 in ((4, False), (7, True)):
                with (
                    FLAG.override(True),
                    PACK.override(True),
                    SIM_COMPILED.override(True),
                    INT32.override(int32),
                ):
                    worker, policy = _worker(
                        width=width, mode=cfg["mode"], top_k=cfg["top_k"]
                    )
                    writer = policy._compiled_kv_appender
                    # The draft precompile (packed form), then the worker's
                    # fused-accept warmup, as init_cuda_graphs runs them.
                    policy._precompile_draft_append_kv_verify()
                    with (
                        mock.patch.object(bsw, "get_disagg", _decode_disagg),
                        self.assertLogs(bsw.logger, "INFO") as logs,
                    ):
                        bsw.TpuBlockSpecWorker._warmup_fused_accept_writer(worker)
                    self.assertIn("site=accept_in_writer warmed=", "".join(logs.output))
                    warm_set = worker._fused_accept_warm_set()
                frozen = set(writer.keys)
                fused_warm = {k for k in frozen if _kind(k) == "accept"}
                pack_warm = {k for k in frozen if _kind(k) == "pack_tokens"}
                self.assertEqual(frozen, fused_warm | pack_warm)
                self.assertEqual(len(pack_warm), len(BUCKETS))
                self.assertEqual({p for _, p in warm_set}, set(BUCKETS))
                self.assertEqual(len(fused_warm), len(warm_set))
                self.assertEqual(
                    {k[-1][1] for k in fused_warm}, {v for v, _ in warm_set}
                )
                for pbs in BUCKETS:
                    for bs in sorted({1, rng.randrange(1, pbs + 1), pbs}):
                        w2, p2, run, _ = _decode(
                            True,
                            width=width,
                            int32=int32,
                            mode=cfg["mode"],
                            top_k=cfg["top_k"],
                            case_kw=dict(pbs=pbs, bs=bs, **cfg["case_kw"]),
                            seed=bs,
                        )
                        (key,) = p2._compiled_kv_appender.keys
                        self.assertIn(key, fused_warm, (name, width, pbs, bs))
                        self.assertEqual(key[-1][:2], ("accept", _variant_of(name)))
                        self.assertEqual(run.op_calls, [], (name, pbs, bs))
                        self.assertEqual(
                            run.verify_kwargs, [("defer_accept", "grammar_barrier")]
                        )
                        self.assertEqual(
                            p2._compiled_kv_appender.structures,
                            [
                                (
                                    "target_hidden",
                                    "cache_loc",
                                    "positions",
                                    "cache_loc_2d",
                                    "commit_lens",
                                    "accept_variant",
                                    "accept_inputs",
                                )
                            ],
                        )
                        # The step returns the realised accept (commit's).
                        committed, _, accept = run.steps[-1]
                        self.assertIsInstance(accept, AcceptResult)
                        self.assertIs(accept, committed.accept)
                        self.assertEqual(
                            run.forced_draws, 1 if cfg["mode"] == "sim" else 0
                        )
                    # An idle DP rank: today's finalize_accept + the packed writer.
                    writer.keys.clear()
                    with INT32.override(int32):
                        _idle_commit(worker, pbs=pbs, width=width)
                    (idle_key,) = writer.keys
                    self.assertIn(idle_key, pack_warm)

    # (3) bitwise values and dtypes vs env off.
    def test_bitwise_vs_env_off(self):
        rng = random.Random(11)
        for int32 in (False, True):
            for name, cfg in FUSABLE.items():
                for trial in range(12):
                    pbs = BUCKETS[trial % len(BUCKETS)]
                    bs = rng.randrange(1, pbs + 1)
                    width = rng.choice((2, 4, 6, 7))
                    got = {}
                    for flag in (False, True):
                        worker, _, run, result = _decode(
                            flag,
                            width=width,
                            mode=cfg["mode"],
                            top_k=cfg["top_k"],
                            int32=int32,
                            case_kw=dict(pbs=pbs, bs=bs, **cfg["case_kw"]),
                            seed=1000 * trial + pbs,
                        )
                        got[flag] = (run, result)
                        self.assertEqual(
                            run.op_calls,
                            [] if flag else [_OP_NAMES[_variant_of(name)]],
                        )
                    msg = (int32, name, trial, pbs, bs, width)
                    _assert_steps_same(self, got[True][0], got[False][0], msg)
                    _assert_results_same(self, got[True][1], got[False][1], msg)

    def test_forced_correct_every_length(self):
        """Simulated accept with every forced length 0..N on every row."""
        for top_k in (False, True):
            for width in (2, 5):
                for forced in range(width):
                    got = {}
                    for flag in (False, True):
                        with (
                            FLAG.override(flag),
                            PACK.override(True),
                            SIM_COMPILED.override(True),
                        ):
                            worker, _ = _worker(width=width, mode="sim", top_k=top_k)
                            case = _Case(
                                torch.Generator().manual_seed(forced),
                                pbs=4,
                                bs=3,
                                width=width,
                            )
                            case.forced = torch.full(
                                (4,), forced, dtype=spec_int_dtype()
                            )
                            run = _Run(worker, case)
                            got[flag] = (run, run())
                    msg = (top_k, width, forced)
                    _assert_steps_same(self, got[True][0], got[False][0], msg)
                    _assert_results_same(self, got[True][1], got[False][1], msg)

    def test_fused_body_is_the_standalone_op_body(self):
        """FUSED_ACCEPT[v] on the warm-spec inputs gives the op's outputs, dtypes
        included (fresh random values in the warm args' shapes)."""
        gen = torch.Generator().manual_seed(3)
        for int32 in (False, True):
            with INT32.override(int32):
                for variant, pbs, width in itertools.product(
                    FUSED_ACCEPT_OPS, BUCKETS, (2, 6)
                ):
                    forced = torch.full((pbs,), 1, dtype=spec_int_dtype())
                    args = fused_accept_warm_args(
                        variant,
                        pbs=pbs,
                        width=width,
                        vocab_size=VOCAB,
                        device="cpu",
                        forced_correct=forced if variant.startswith("sim") else None,
                    )
                    args = tuple(
                        (
                            torch.rand(a.shape, generator=gen)
                            if a.is_floating_point()
                            else torch.randint(0, width, a.shape, generator=gen).to(
                                a.dtype
                            )
                        )
                        if a.dtype != torch.bool
                        else torch.rand(a.shape, generator=gen) < 0.7
                        for a in args
                    )
                    _assert_tensors_same(
                        self,
                        FUSED_ACCEPT[variant](*args),
                        FUSED_ACCEPT_OPS[variant](*args),
                        (int32, variant, pbs, width),
                    )

    # (4) the accepts that do not fuse keep today's path.
    def test_fallback_variants_unchanged(self):
        cases = {
            "fixed_token_sim": dict(mode="fixed", top_k=False, case_kw={}),
            "sampled_target_only": dict(
                mode="real", top_k=False, case_kw=dict(sampled=True)
            ),
            "sim_uncompiled": dict(mode="sim", top_k=False, case_kw={}, sim=False),
            "rank_check_on": dict(
                mode="sim", top_k=False, case_kw={}, wkw=dict(rank_check=1, tp=2)
            ),
        }
        for name, cfg in cases.items():
            got = {}
            for flag in (False, True):
                with (
                    FLAG.override(flag),
                    PACK.override(True),
                    SIM_COMPILED.override(cfg.get("sim", True)),
                ):
                    worker, policy = _worker(
                        width=4,
                        mode=cfg["mode"],
                        top_k=cfg["top_k"],
                        **cfg.get("wkw", {}),
                    )
                    case = _Case(
                        torch.Generator().manual_seed(5),
                        pbs=4,
                        bs=3,
                        width=4,
                        **cfg["case_kw"],
                    )
                    run = _Run(worker, case)
                    if name == "rank_check_on":
                        # The digest's all_gather is a no-op stand-in here.
                        with mock.patch.object(
                            torch.distributed,
                            "all_gather",
                            lambda out, d, group: [o.copy_(d) for o in out],
                        ):
                            worker._tp_group = types.SimpleNamespace(
                                world_size=2, cpu_group=None
                            )
                            result = run()
                    else:
                        result = run()
                got[flag] = (worker, policy, run, result)
            (w_on, p_on, r_on, res_on), (_, p_off, r_off, res_off) = (
                got[True],
                got[False],
            )
            self.assertEqual(r_on.op_calls, r_off.op_calls, name)
            self.assertEqual(len(r_on.op_calls), 1, name)
            self.assertEqual(
                p_on._compiled_kv_appender.keys, p_off._compiled_kv_appender.keys, name
            )
            self.assertEqual(
                {_kind(k) for k in p_on._compiled_kv_appender.keys},
                {"pack_tokens"},
                name,
            )
            self.assertIsNone(r_on.steps[-1][0].accept, name)
            _assert_steps_same(self, r_on, r_off, name)
            _assert_results_same(self, res_on, res_off, name)

    def test_unsupported_worker_and_static_gates_logged_once(self):
        sub = type(
            "_Sub", (bsw.TpuBlockSpecWorker,), {"_supports_packed_result_d2h": True}
        )
        sub.__abstractmethods__ = frozenset()
        for kwargs, why in (
            (dict(cls=sub), "unsupported_worker=_Sub"),
            (dict(linear=True), "linear_attn"),
        ):
            bsw._ACCEPT_IN_WRITER_LOGGED.clear()
            with (
                FLAG.override(True),
                PACK.override(True),
                self.assertLogs(bsw.logger, "INFO") as logs,
            ):
                first, _ = _worker(width=4, mode="sim", **kwargs)
                second, _ = _worker(width=4, mode="sim", **kwargs)
            self.assertFalse(first._accept_in_writer or second._accept_in_writer)
            lines = [r for r in logs.output if "site=accept_in_writer" in r]
            self.assertEqual(len(lines), 1, lines)
            self.assertIn(f"used=False why={why}", lines[0])
        # The rank check with one TP rank is a no-op: it does not gate.
        with FLAG.override(True), PACK.override(True):
            self.assertTrue(
                _worker(width=4, mode="sim", rank_check=4, tp=1)[0]._accept_in_writer
            )
        # Under TP it gates per step (TpRankCheckPerStepTest), not per process.
        bsw._ACCEPT_IN_WRITER_LOGGED.clear()
        with (
            FLAG.override(True),
            PACK.override(True),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            self.assertTrue(
                _worker(width=4, mode="sim", rank_check=4, tp=8)[0]._accept_in_writer
            )
        self.assertIn(
            "site=accept_in_writer used=True why=block_worker tp8_per_step=True",
            "".join(logs.output),
        )
        # A check on every step leaves no step to fuse: off, not warmed.
        bsw._ACCEPT_IN_WRITER_LOGGED.clear()
        with (
            FLAG.override(True),
            PACK.override(True),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            self.assertFalse(
                _worker(width=4, mode="sim", rank_check=1, tp=8)[0]._accept_in_writer
            )
        self.assertIn(
            "site=accept_in_writer used=False why=rank_check_every_step",
            "".join(logs.output),
        )
        self.assertTrue(vars(bsw.TpuBlockSpecWorker)["_supports_accept_in_writer"])
        self.assertFalse(base.TpuSpecWorker._accept_in_writer)

    # (5) the one predicate equals the warm set (and the census table).
    def test_predicate_equals_warm_set(self):
        census = {
            # (mode, top_k, sim compiled) -> variants warmed at every bucket
            ("sim", False, True): {"sim_logits"},
            ("sim", True, True): {"sim_logits", "sim_top_k"},
            ("real", False, True): {"greedy_logits"},
            ("real", True, True): {"greedy_top_k"},
            ("sim", False, False): set(),
            ("sim", True, False): set(),
            ("fixed", False, True): set(),
            ("fixed", True, True): set(),
        }
        for (mode, top_k, compiled), want in census.items():
            for flag in (False, True):
                with (
                    FLAG.override(flag),
                    PACK.override(True),
                    SIM_COMPILED.override(compiled),
                ):
                    worker, _ = _worker(width=4, mode=mode, top_k=top_k)
                    warm = worker._fused_accept_warm_set()
                    # Runtime: every bucket x batch kind, with the logits form
                    # the verify asks for.
                    seen = set()
                    for pbs in BUCKETS:
                        # (temperatures, top_ks): greedy, sampled, and
                        # temperatures without top_ks (_accept's greedy, the
                        # verify's full vocab).
                        kinds = ((False, False), (True, True), (True, False))
                        for (temp, topk), cand in itertools.product(
                            kinds, (False, True)
                        ):
                            bucket = types.SimpleNamespace(
                                temperatures=torch.ones(pbs) if temp else None,
                                top_ks=torch.ones(pbs) if topk else None,
                            )
                            draft = types.SimpleNamespace(
                                draft_tokens=torch.zeros((pbs, 3)),
                                draft_candidates=object() if cand else None,
                            )
                            mode_ = worker._verify_logits_output_mode(bucket, draft)
                            logits = types.SimpleNamespace(
                                has_next_token_global_top_k=mode_
                                is LogitsOutputMode.DISTRIBUTED_TOP_K
                            )
                            v = worker._fused_accept_variant(bucket, draft, logits)
                            if v is not None:
                                seen.add((v, pbs))
                key = (mode, top_k, compiled, flag)
                self.assertEqual(set(warm), seen, key)
                expect = {
                    (v, pbs) for v in (want if flag else set()) for pbs in BUCKETS
                }
                self.assertEqual(set(warm), expect, key)

    def test_writer_layout_contract_and_bucket_rows(self):
        with FLAG.override(True), PACK.override(True), SIM_COMPILED.override(True):
            worker, policy = _worker(width=4, mode="sim")
        args = fused_accept_warm_args(
            "sim_logits",
            pbs=4,
            width=4,
            vocab_size=VOCAB,
            device="cpu",
            forced_correct=worker._simulated_correct[(4, 0)],
        )
        rows = policy._verify_append_warm_rows(4)
        # A non-canonical input (a transposed copy, a view of a slice at an
        # offset) reaches the writer canonical: cloned contiguous at offset 0,
        # as compiled_op's wrapper gives the standalone op; canonical ones pass
        # as the same tensors.
        bad = (
            args[0].t().contiguous().t(),
            torch.cat([torch.zeros(1, 3, dtype=args[1].dtype), args[1]])[1:],
            *args[2:],
        )
        self.assertFalse(bad[0].is_contiguous())
        self.assertEqual(bad[1].storage_offset(), 3)
        writer = policy._compiled_kv_appender
        writer.inputs.clear()
        tail, accept = worker._block_draft_worker.write_draft_kv(
            target_hidden=rows["target_hidden"],
            positions=rows["positions"],
            cache_loc=rows["cache_loc"],
            cache_loc_2d=rows["cache_loc_2d"],
            accept_plan=PendingAccept("sim_logits", bad),
        )
        (got,) = writer.inputs
        for i, (g, b) in enumerate(zip(got, bad)):
            self.assertEqual(g.storage_offset(), 0, i)
            self.assertEqual(g.stride(), torch.empty(g.shape).stride(), i)
            self.assertTrue(torch.equal(g, b), i)
            self.assertEqual(g is b, i >= 2, i)
        self.assertIs(dflash_policy.canonical_accept_inputs(args), args)
        self.assertEqual(tail.dtype, torch.int64)
        self.assertIs(accept.live_mask, args[-1])
        # Non-bucket rows (bs = 3 under bucket 4) are refused: no padding.
        rows3 = {k: v[: 3 * (4 if k != "cache_loc_2d" else 1)] for k, v in rows.items()}
        args3 = fused_accept_warm_args(
            "sim_logits",
            pbs=3,
            width=4,
            vocab_size=VOCAB,
            device="cpu",
            forced_correct=torch.zeros(3, dtype=spec_int_dtype()),
        )
        with self.assertRaises(ValueError):
            policy.append_target_hidden_to_draft_kv_by_loc_tpu(
                **rows3, accept_variant="sim_logits", accept_inputs=args3
            )
        # commit_lens / pack_tokens with accept inputs, or a variant alone: refused.
        with self.assertRaises(ValueError):
            policy.pad_append_target_hidden_tpu(
                **rows,
                commit_lens=torch.zeros(4, dtype=torch.int32),
                accept_inputs=args,
            )
        with self.assertRaises(ValueError):
            policy.append_target_hidden_to_draft_kv_by_loc_tpu(
                **rows, accept_variant="sim_logits"
            )


def _decode_disagg():
    return types.SimpleNamespace(disaggregation_mode="null")


def _form(t):
    """A tensor's program-input form: dtype, shape, strides, offset."""
    return (t.dtype, tuple(t.shape), t.stride(), t.storage_offset())


def _forms(tree):
    return tree_map(lambda t: _form(t) if isinstance(t, torch.Tensor) else t, tree)


class _TpChain:
    """Consecutive busy decode steps of one TP-group rank (layout 2: TP8,
    attention DP 1, TP-deterministic draws, rank check every `interval`
    verifies) through the public _forward_decode: each step's bucket state is
    the previous step's committed state (bonus tokens, lengths), so the step
    after a rank-check step consumes the standalone accept's outputs. The
    rank check's all_gather records the digest each rank-check step sends."""

    def __init__(self, flag, cfg, *, width, pbs, bs, interval, tp=8, int32=False):
        self.flag, self.cfg, self.int32 = flag, cfg, int32
        self.width, self.pbs, self.bs = width, pbs, bs
        with self._env():
            self.worker, self.policy = _worker(
                width=width,
                mode=cfg["mode"],
                top_k=cfg["top_k"],
                rank_check=interval,
                tp=tp,
            )
        w = self.worker
        w._tp_group = types.SimpleNamespace(world_size=tp, cpu_group=None)
        w._tp_target_draws = True
        w._extend_draws = 5
        w._extend_digest = torch.tensor(123456789, dtype=torch.int64)
        self.digests = []  # (verify step, digest)
        self.per_step = []  # (standalone ops, writer keys, writer inputs, step)
        self.state = None
        self.run = None
        self.force_full_vocab = False

    def _env(self):
        stack = contextlib.ExitStack()
        for e, v in (
            (FLAG, self.flag),
            (PACK, True),
            (INT32, self.int32),
            (SIM_COMPILED, True),
        ):
            stack.enter_context(e.override(v))
        return stack

    def warm(self):
        """Boot's writer warmups (draft precompile, then the fused forms):
        returns the warmed writer keys."""
        writer = self.policy._compiled_kv_appender
        with self._env(), mock.patch.object(bsw, "get_disagg", _decode_disagg):
            self.policy._precompile_draft_append_kv_verify()
            bsw.TpuBlockSpecWorker._warmup_fused_accept_writer(self.worker)
        keys = set(writer.keys)
        writer.keys.clear()
        writer.structures.clear()
        writer.inputs.clear()
        return keys

    def step(self, seed, *, case_kw=None, pbs=None, peer_differs=False):
        """One decode step; case_kw / pbs change the batch kind / bucket for
        this step (the carried state is sliced or zero-padded to the bucket);
        peer_differs makes the other rank's digest differ."""
        pbs = self.pbs if pbs is None else pbs
        bs = min(self.bs, pbs)
        with self._env():  # spec_int_dtype under the chain's EAGER_INT32
            case = _Case(
                torch.Generator().manual_seed(seed),
                pbs=pbs,
                bs=bs,
                width=self.width,
                **(self.cfg["case_kw"] if case_kw is None else case_kw),
            )
        if self.state is not None:

            def fit(t):
                if t.shape[0] >= pbs:
                    return t[:pbs]  # a carried view
                return torch.cat([t, t.new_zeros(pbs - t.shape[0])])

            case.seq_lens = fit(self.state.seq_lens) * case.live
            case.bonus = fit(self.state.bonus_tokens)
        if self.run is None:
            self.run = _Run(self.worker, case)
        self.run.case = case
        self.run.force_full_vocab = self.force_full_vocab
        writer = self.policy._compiled_kv_appender
        n_ops, n_keys = len(self.run.op_calls), len(writer.keys)
        w = self.worker

        def all_gather(out, digest, group):
            self.digests.append((w._verify_ct, digest.clone()))
            for o in out:
                o.copy_(digest)
            if peer_differs:
                out[1].add_(1)

        with (
            self._env(),
            mock.patch.object(torch.distributed, "all_gather", all_gather),
        ):
            result = self.run()
        committed, _, accept = self.run.steps[-1]
        self.state = committed.state
        self.per_step.append(
            (
                self.run.op_calls[n_ops:],
                writer.keys[n_keys:],
                writer.inputs[n_keys:],
                self.run.steps[-1],
                result,
            )
        )
        return result


# The layout-2 batch kinds: the verify gathers the distributed top-k for
# greedy batches (sim_top_k / greedy_top_k), full vocab for sampled ones.
TP_FUSABLE = {k: v for k, v in FUSABLE.items() if v["top_k"]}


class TpRankCheckPerStepTest(CustomTestCase):
    """SGLANG_TPU_DSV41_ACCEPT_IN_WRITER under layout 2 (TP8, rank check on):
    fused on ordinary steps, today's standalone accept on rank-check steps."""

    def setUp(self):
        pr._LOGGED.clear()
        bsw._ACCEPT_IN_WRITER_LOGGED.clear()

    # (1) per-step gate, step-by-step exact vs ACCEPT_IN_WRITER off, digests incl.
    def test_fused_except_rank_check_steps_exact_vs_off(self):
        interval, steps = 3, 8
        for name, cfg in TP_FUSABLE.items():
            for int32 in (False, True):
                for pbs, bs in ((1, 1), (4, 3), (16, 16)):
                    chains = {}
                    for flag in (False, True):
                        chain = _TpChain(
                            flag,
                            cfg,
                            width=4,
                            pbs=pbs,
                            bs=bs,
                            interval=interval,
                            int32=int32,
                        )
                        with self.assertLogs(base.logger, "INFO") as logs:
                            for i in range(steps):
                                chain.step(seed=100 * i + pbs)
                            base.logger.info("end")
                        chains[flag] = (chain, logs.output)
                    (on, on_logs), (off, _) = chains[True], chains[False]
                    msg = (name, int32, pbs, bs)
                    variant = _variant_of(name)
                    self.assertTrue(on.worker._accept_in_writer, msg)
                    for i in range(steps):
                        ops, keys, _, step_on, res_on = on.per_step[i]
                        ops_off, keys_off, _, step_off, res_off = off.per_step[i]
                        check = (i + 1) % interval == 0
                        self.assertEqual(ops_off, [_OP_NAMES[variant]], (msg, i))
                        self.assertEqual(
                            ops, [_OP_NAMES[variant]] if check else [], (msg, i)
                        )
                        (key,) = keys
                        if check:
                            # Today's call: the realised accept, the packed form.
                            self.assertEqual(keys, keys_off, (msg, i))
                            self.assertIsNone(step_on[0].accept, (msg, i))
                        else:
                            self.assertEqual(key[-1][:2], ("accept", variant))
                            self.assertIs(step_on[2], step_on[0].accept, (msg, i))
                        (c_on, _, a_on), (c_off, _, a_off) = step_on, step_off
                        _assert_tensors_same(self, a_on, a_off, (msg, i, "accept"))
                        _assert_tensors_same(
                            self, c_on.state, c_off.state, (msg, i, "state")
                        )
                        _assert_tensors_same(
                            self,
                            c_on.kv_fence_tail,
                            c_off.kv_fence_tail,
                            (msg, i, "tail"),
                        )
                        _assert_results_same(self, res_on, res_off, (msg, i))
                    # The rank check digests on the same verify steps, the same values.
                    self.assertEqual(
                        [s for s, _ in on.digests], [3, 6], msg
                    )  # verify steps 3 and 6
                    self.assertEqual(len(on.digests), len(off.digests), msg)
                    for (s_on, d_on), (s_off, d_off) in zip(on.digests, off.digests):
                        self.assertEqual(s_on, s_off, msg)
                        _assert_tensors_same(self, d_on, d_off, msg)
                    self.assertEqual(on.worker._verify_ct, steps, msg)
                    self.assertEqual(off.worker._verify_ct, steps, msg)
                    self.assertEqual(
                        on.worker._accept_in_writer_rank_check_steps, 2, msg
                    )
                    lines = [x for x in on_logs if "rank_check_unfused_steps" in x]
                    self.assertEqual(len(lines), 2, msg)
                    self.assertIn("rank_check_unfused_steps=2 verify_step=6", lines[1])

    def test_rank_check_step_choice_is_the_shared_schedule(self):
        """Every rank of the group takes the same form each step: the choice
        follows the verify count (interval schedule), not the batch's values."""
        cfg = TP_FUSABLE["sim_top_k"]
        forms = []
        for rank_seed in range(3):  # ranks see the same batch; vary only data
            chain = _TpChain(True, cfg, width=4, pbs=4, bs=3, interval=4)
            for i in range(9):
                chain.step(seed=1000 * rank_seed + i)
            forms.append([_kind(keys[0]) for _, keys, *_ in chain.per_step])
        self.assertEqual(forms[0], forms[1])
        self.assertEqual(forms[0], forms[2])
        self.assertEqual(
            forms[0],
            ["accept"] * 3
            + ["pack_tokens"]
            + ["accept"] * 3
            + ["pack_tokens"]
            + ["accept"],
        )

    # (2) census: every served writer program is a warmed one, both step kinds,
    # incl. the step right after a rank-check step (same input forms).
    def test_census_both_step_kinds_and_step_after_check(self):
        interval, steps = 3, 7
        for name, cfg in TP_FUSABLE.items():
            for width, int32 in ((4, False), (7, True)):
                for pbs in BUCKETS:
                    chain = _TpChain(
                        True,
                        cfg,
                        width=width,
                        pbs=pbs,
                        bs=max(1, pbs - 1),
                        interval=interval,
                        int32=int32,
                    )
                    warm = chain.warm()
                    # Both writer forms are warmed at every bucket under TP8.
                    self.assertEqual(
                        {(_kind(k), k[0][0][0] // width) for k in warm},
                        {
                            (kind, b)
                            for kind in ("accept", "pack_tokens")
                            for b in BUCKETS
                        },
                        (name, width),
                    )
                    for i in range(steps):
                        chain.step(seed=7 * i + pbs)
                    msg = (name, width, int32, pbs)
                    fused_inputs = {}
                    for i, (ops, keys, inputs, step, _) in enumerate(chain.per_step):
                        (key,) = keys
                        self.assertIn(key, warm, (msg, i))
                        check = (i + 1) % interval == 0
                        self.assertEqual(
                            _kind(key), "pack_tokens" if check else "accept", (msg, i)
                        )
                        if not check:
                            fused_inputs[i] = _forms(inputs[0])
                        accept = step[2]
                        # The accept fields the next step consumes: the same
                        # forms from the standalone op as from the writer.
                        if i:
                            prev = chain.per_step[i - 1][3][2]
                            self.assertEqual(
                                _forms(tuple(accept)), _forms(tuple(prev)), (msg, i)
                            )
                            self.assertEqual(
                                _forms(tuple(step[0].state)),
                                _forms(tuple(chain.per_step[i - 1][3][0].state)),
                                (msg, i),
                            )
                    # The step after each rank-check step (3, 6) feeds the
                    # fused writer the same input forms as any other fused step.
                    self.assertEqual(len(set(map(repr, fused_inputs.values()))), 1, msg)
                    self.assertIn(3, fused_inputs)
                    self.assertIn(6, fused_inputs)

    def test_census_standalone_accept_on_rank_check_step_is_warmed(self):
        """The rank-check step's standalone simulated accept takes a warmed
        argument form (_warmup_sim_accept_compiled) at every bucket."""
        for name in ("sim_top_k", "sim_logits_sampled_tp"):
            cfg = TP_FUSABLE[name]
            op_name = _OP_NAMES[_variant_of(name)]
            for pbs in BUCKETS:
                chain = _TpChain(True, cfg, width=4, pbs=pbs, bs=pbs, interval=2)
                warmed = set()
                with (
                    chain._env(),
                    mock.patch.object(base, "get_disagg", _decode_disagg),
                    mock.patch.object(
                        base,
                        "warmup_compiled_op",
                        lambda op, *a: warmed.add((op.__name__, _forms(a))),
                    ),
                ):
                    chain.worker.verify_widths = lambda: [4]
                    base.TpuSpecWorker._warmup_sim_accept_compiled(chain.worker)
                served = []
                real = getattr(base, op_name)

                def spy(*a, _real=real):
                    served.append((op_name, _forms(a)))
                    return _real(*a)

                with mock.patch.object(base, op_name, spy):
                    for i in range(4):
                        chain.step(seed=i + pbs)
                self.assertEqual(len(served), 2, (name, pbs))  # steps 2 and 4
                for form in served:
                    self.assertIn(form, warmed, (name, pbs))
                self.assertEqual(chain.worker._accept_in_writer_rank_check_steps, 2)

    # (3) DP8 (one TP rank): the rank check never runs, every step fuses.
    def test_dp8_unchanged_every_step_fused(self):
        for name, cfg in FUSABLE.items():
            with self.assertLogs(bsw.logger, "INFO") as logs:
                bsw._ACCEPT_IN_WRITER_LOGGED.clear()
                chain = _TpChain(True, cfg, width=4, pbs=4, bs=3, interval=3, tp=1)
            self.assertIn(
                "site=accept_in_writer used=True why=block_worker",
                "".join(logs.output),
            )
            self.assertNotIn("tp8_per_step", "".join(logs.output))
            for i in range(7):
                chain.step(seed=i)
            for i, (ops, keys, *_rest) in enumerate(chain.per_step):
                self.assertEqual(ops, [], (name, i))
                self.assertEqual(_kind(keys[0]), "accept", (name, i))
            self.assertEqual(chain.digests, [], name)
            self.assertEqual(chain.worker._verify_ct, 0, name)
            self.assertEqual(chain.worker._accept_in_writer_rank_check_steps, 0)

    # (4) RNG accepts (no fused variant) under TP8: today's path, unchanged.
    def test_tp8_rng_accept_unchanged(self):
        cfg = dict(mode="real", top_k=True, case_kw=dict(sampled=True))
        chains = {}
        for flag in (False, True):
            chain = _TpChain(flag, cfg, width=4, pbs=4, bs=3, interval=2)
            for i in range(5):
                chain.step(seed=i)
            chains[flag] = chain
        on, off = chains[True], chains[False]
        # The process decision is on under TP8 (per-step gate) ...
        self.assertTrue(on.worker._accept_in_writer)
        # ... yet a batch with no fused variant keeps today's op and packed form.
        for i in range(5):
            ops, keys, _, step_on, res_on = on.per_step[i]
            ops_off, keys_off, _, step_off, res_off = off.per_step[i]
            self.assertEqual(ops, ops_off, i)
            self.assertEqual(len(ops), 1, i)
            self.assertEqual(keys, keys_off, i)
            self.assertEqual(_kind(keys[0]), "pack_tokens", i)
            self.assertIsNone(step_on[0].accept, i)
            _assert_tensors_same(self, step_on[2], step_off[2], i)
            _assert_results_same(self, res_on, res_off, i)
        self.assertEqual([s for s, _ in on.digests], [2, 4])
        for (_, d_on), (_, d_off) in zip(on.digests, off.digests):
            _assert_tensors_same(self, d_on, d_off, "digest")
        # Not a fusable step: not counted as an unfused rank-check step.
        self.assertEqual(on.worker._accept_in_writer_rank_check_steps, 0)

    # Review (1)/(2): one count per verify on every path, across fused,
    # unfused-for-the-check and split-fallback (non-fusable) steps; the
    # five-field digest identical on the same verify steps.
    def test_schedule_across_fused_unfused_and_fallback_steps(self):
        cfg = dict(mode="real", top_k=True, case_kw={})  # greedy -> greedy_top_k
        sampled = dict(sampled=True)  # target-only accept: no fused variant
        kinds = [
            None, sampled, None, None, sampled, sampled,
            None, None, None, sampled, None, None,
        ]  # fmt: skip
        chains = {}
        for flag in (False, True):
            chain = _TpChain(flag, cfg, width=4, pbs=4, bs=3, interval=3)
            for i, kind in enumerate(kinds):
                chain.step(seed=i, case_kw=kind)
            chains[flag] = chain
        on, off = chains[True], chains[False]
        n = len(kinds)
        self.assertEqual(on.worker._verify_ct, n)
        self.assertEqual(off.worker._verify_ct, n)
        self.assertEqual([s for s, _ in on.digests], [3, 6, 9, 12])
        self.assertEqual([s for s, _ in off.digests], [3, 6, 9, 12])
        for (_, d_on), (_, d_off) in zip(on.digests, off.digests):
            self.assertEqual(tuple(d_on.shape), (5,))  # incl. extend draws/digest
            _assert_tensors_same(self, d_on, d_off, "digest")
        unfused = 0
        for i, kind in enumerate(kinds):
            ops, keys, _, step_on, res_on = on.per_step[i]
            ops_off, keys_off, _, step_off, res_off = off.per_step[i]
            check = (i + 1) % 3 == 0
            if kind is None and not check:
                self.assertEqual((ops, _kind(keys[0])), ([], "accept"), i)
                self.assertIs(step_on[0].accept, step_on[2], i)
            else:
                self.assertEqual((ops, keys), (ops_off, keys_off), i)
                # A realised accept: commit returns none (verify's is used).
                self.assertIsNone(step_on[0].accept, i)
                unfused += kind is None
            _assert_tensors_same(self, step_on[2], step_off[2], i)
            _assert_tensors_same(self, step_on[0].state, step_off[0].state, i)
            _assert_results_same(self, res_on, res_off, i)
        # Steps 3 and 9 are greedy (counted), 6 and 12: 6 sampled, 12 greedy.
        self.assertEqual(unfused, 3)
        self.assertEqual(on.worker._accept_in_writer_rank_check_steps, 3)

    # Review (4): a digest mismatch stops the step before commit / publication.
    def test_rank_check_mismatch_fails_before_commit(self):
        for flag in (False, True):
            chain = _TpChain(flag, TP_FUSABLE["sim_top_k"], width=4, pbs=4, bs=3,
                             interval=3)  # fmt: skip
            self.assertEqual(chain.worker._accept_in_writer, flag)
            chain.step(seed=0)
            chain.step(seed=1)
            # Fused before the check step (AIW on), the check step unfused.
            self.assertEqual(
                [_kind(k[1][0]) for k in chain.per_step],
                ["accept" if flag else "pack_tokens"] * 2,
            )
            writer = chain.policy._compiled_kv_appender
            n_keys, n_steps = len(writer.keys), len(chain.run.steps)
            with self.assertRaisesRegex(
                RuntimeError, "TP ranks diverged at verify step 3"
            ):
                chain.step(seed=2, peer_differs=True)
            # No writer call (no commit, no packed result), no step result.
            self.assertEqual(len(writer.keys), n_keys, flag)
            self.assertEqual(len(chain.run.steps), n_steps, flag)
            self.assertEqual(len(chain.per_step), 2, flag)

    # Review (5): the fused / unfused choice reads only group-shared inputs; a
    # verify whose logits form is not the requested one hard-fails (no
    # rank-local fallback), on every step kind.
    def test_logits_form_mismatch_hard_fails(self):
        for seed in range(3):  # ordinary, ordinary, rank-check step
            chain = _TpChain(True, TP_FUSABLE["sim_top_k"], width=4, pbs=4, bs=3,
                             interval=3)  # fmt: skip
            for i in range(seed):
                chain.step(seed=i)
            chain.force_full_vocab = True
            writer = chain.policy._compiled_kv_appender
            n_keys = len(writer.keys)
            with self.assertRaisesRegex(RuntimeError, "not the one it requested"):
                chain.step(seed=seed)
            self.assertEqual(len(writer.keys), n_keys)
        # AIW off: today's accept dispatches on the form it gets, unchanged.
        chain = _TpChain(False, TP_FUSABLE["sim_top_k"], width=4, pbs=4, bs=3,
                         interval=3)  # fmt: skip
        chain.step(seed=0)
        chain.force_full_vocab = True
        chain.step(seed=1)
        self.assertEqual(chain.per_step[-1][0], [_OP_NAMES["sim_logits"]])

    # Review (6): whole cycles across bucket transitions and rank-check steps:
    # every writer call a warmed key, and no canonicalisation clone (which
    # would add an op boundary) on any fused step, incl. carried views.
    def test_census_whole_cycles_bucket_transitions(self):
        buckets = [4, 4, 8, 8, 8, 2, 16, 16, 4, 1, 1, 2, 8, 16, 4]
        for name, cfg in TP_FUSABLE.items():
            for int32 in (False, True):
                chain = _TpChain(True, cfg, width=4, pbs=4, bs=3, interval=3,
                                 int32=int32)  # fmt: skip
                warm = chain.warm()
                clones = []
                real = dflash_policy.canonical_accept_inputs

                def spy(inputs, _real=real):
                    out = _real(inputs)
                    clones.append(sum(a is not b for a, b in zip(out, inputs)))
                    return out

                with mock.patch.object(dflash_policy, "canonical_accept_inputs", spy):
                    for i, pbs in enumerate(buckets):
                        chain.step(seed=i, pbs=pbs)
                msg = (name, int32)
                fused = 0
                by_bucket = {}
                for i, (ops, keys, inputs, step, _) in enumerate(chain.per_step):
                    (key,) = keys
                    self.assertIn(key, warm, (msg, i))
                    check = (i + 1) % 3 == 0
                    self.assertEqual(
                        _kind(key), "pack_tokens" if check else "accept", (msg, i)
                    )
                    fused += not check
                    forms = _forms((tuple(step[2]), tuple(step[0].state)))
                    by_bucket.setdefault(buckets[i], set()).add(repr(forms))
                self.assertEqual(clones, [0] * fused, msg)
                # The accept / state forms the next step consumes do not depend
                # on which program produced them.
                for pbs, forms in by_bucket.items():
                    self.assertEqual(len(forms), 1, (msg, pbs))


ON_DEVICE = tpu_envs.SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE
# AgentX's simulated accept length over DSpark's 6 verify rows.
_ACC_LEN = 3.51


class SimAcceptOnDeviceTest(CustomTestCase):
    """SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE: the fused writer draws each
    request's simulated accept length; the host draws nothing."""

    def setUp(self):
        pr._LOGGED.clear()
        bsw._ACCEPT_IN_WRITER_LOGGED.clear()
        base._SIM_ON_DEVICE_LOGGED.clear()

    def test_draw_params_match_the_host_sampler_support_and_weight(self):
        """match-expected's two lengths and upper weight, clamps included, as
        spec_utils.sample_simulated_acc_len draws them."""
        for acc_len, max_len, want in (
            (3.51, 6, (3, 4, 0.51)),
            (3.0, 6, (3, 4, 0.0)),
            (0.4, 6, (1, 2, 0.0)),
            (5.75, 6, (5, 6, 0.75)),
            (6.0, 6, (6, 6, 0.0)),
            (9.0, 6, (6, 6, 0.0)),
            (1.5, 2, (1, 2, 0.5)),
        ):
            lower, upper, threshold = spec_ops.simulated_draw_params(acc_len, max_len)
            self.assertEqual((lower, upper), want[:2], (acc_len, max_len, lower, upper))
            self.assertAlmostEqual(threshold / (1 << 24), want[2], places=6)
            gen = torch.Generator().manual_seed(0)
            seen = {
                base.sample_simulated_acc_len(
                    acc_len, "match-expected", max_len, generator=gen
                )
                for _ in range(400)
            }
            self.assertLessEqual(seen, {lower, upper}, (acc_len, max_len))

    def test_per_request_draws_have_the_requested_weight(self):
        """P(upper) = 0.51 over rows, lengths and drafts; each request's path
        (length += commit) keeps it; two requests passing one length in one row
        with different drafts are not the same draw."""
        params = torch.tensor(
            spec_ops.simulated_draw_params(_ACC_LEN, 6), dtype=torch.int32
        )
        gen = torch.Generator().manual_seed(1)
        n = 1 << 17
        drafts = torch.randint(0, 129_280, (n, 5), generator=gen)
        seq_lens = torch.randint(1, 1 << 20, (n,), generator=gen)
        forced = spec_ops.draw_simulated_correct(drafts, seq_lens, params)
        self.assertEqual(forced.dtype, spec_int_dtype())
        self.assertEqual(set(forced.tolist()), {2, 3})
        # 5 standard errors at n = 2**17 is 0.007.
        self.assertAlmostEqual(float((forced == 3).float().mean()), 0.51, delta=0.007)
        # Rows with equal lengths and drafts still draw apart (the row keys).
        by_row = spec_ops.draw_simulated_correct(
            drafts[:1].expand(4096, 5), torch.full((4096,), 150_000), params
        )
        self.assertAlmostEqual(float((by_row == 3).float().mean()), 0.51, delta=0.04)
        # One request's walk: its length grows by each commit.
        lens, commits = torch.tensor([150_000]), []
        for step in range(20_000):
            d = drafts[step : step + 1]
            c = int(spec_ops.draw_simulated_correct(d, lens, params)[0]) + 1
            commits.append(c)
            lens = lens + c
        self.assertAlmostEqual(sum(commits) / len(commits), _ACC_LEN, delta=0.02)
        # Same (row, length), different first draft: about half differ.
        same_len = torch.full((4096,), 200_000)
        a = spec_ops.draw_simulated_correct(drafts[:4096], same_len, params)
        b = spec_ops.draw_simulated_correct(drafts[4096:8192], same_len, params)
        self.assertGreater(float((a != b).float().mean()), 0.4)
        # Identical inputs draw identically (every TP rank agrees).
        self.assertTrue(
            torch.equal(
                forced, spec_ops.draw_simulated_correct(drafts, seq_lens, params)
            )
        )

    def test_drawn_body_is_the_sim_body_on_the_drawn_lengths(self):
        """FUSED_ACCEPT["sim_dev_*"] = FUSED_ACCEPT["sim_*"] fed the device
        draw: only the forced lengths differ from the host path."""
        gen = torch.Generator().manual_seed(4)
        for int32 in (False, True):
            with INT32.override(int32):
                for kind, pbs, width in itertools.product(
                    ("logits", "top_k"), BUCKETS, (2, 6)
                ):
                    params = torch.tensor(
                        spec_ops.simulated_draw_params(_ACC_LEN, width),
                        dtype=torch.int32,
                    )
                    args = list(
                        fused_accept_warm_args(
                            f"sim_dev_{kind}",
                            pbs=pbs,
                            width=width,
                            vocab_size=VOCAB,
                            device="cpu",
                            forced_correct=params,
                        )
                    )
                    args[0] = (
                        torch.rand(args[0].shape, generator=gen)
                        if kind == "logits"
                        else torch.randint(0, VOCAB, args[0].shape, generator=gen).to(
                            torch.int32
                        )
                    )
                    args[1] = torch.randint(0, VOCAB, args[1].shape, generator=gen).to(
                        args[1].dtype
                    )
                    args[4] = torch.randint(1, 10**6, args[4].shape, generator=gen).to(
                        args[4].dtype
                    )
                    args[5] = torch.rand((pbs,), generator=gen) < 0.7
                    drawn = spec_ops.draw_simulated_correct(args[1], args[4], params)
                    _assert_tensors_same(
                        self,
                        FUSED_ACCEPT[f"sim_dev_{kind}"](*args),
                        FUSED_ACCEPT[f"sim_{kind}"](*args[:2], drawn, *args[3:]),
                        (int32, kind, pbs, width),
                    )

    def test_busy_decode_draws_on_device_bitwise_the_host_path_on_its_draw(self):
        """Flag on: every busy decode at every bucket takes a warmed sim_dev key,
        draws nothing on the host and runs no accept op; its step and result
        equal the flag-off fused path given the same forced lengths."""
        rng = random.Random(13)
        for top_k, int32 in ((False, False), (True, True), (True, False)):
            width = 6
            with (
                FLAG.override(True),
                PACK.override(True),
                SIM_COMPILED.override(True),
                INT32.override(int32),
                ON_DEVICE.override(True),
            ):
                worker, policy = _worker(
                    width=width, mode="sim", top_k=top_k, acc_len=_ACC_LEN
                )
                with mock.patch.object(bsw, "get_disagg", _decode_disagg):
                    bsw.TpuBlockSpecWorker._warmup_fused_accept_writer(worker)
                warm = set(policy._compiled_kv_appender.keys)
            self.assertTrue(worker._sim_accept_on_device)
            # A top-k verify still warms the full-vocab form (sampled batches).
            self.assertEqual(
                {k[-1][1] for k in warm},
                {"sim_dev_logits", "sim_dev_top_k"} if top_k else {"sim_dev_logits"},
            )
            for pbs in BUCKETS:
                bs = rng.randrange(1, pbs + 1)
                got = {}
                for on in (True, False):
                    with ON_DEVICE.override(on):
                        _, p, run, result = _decode(
                            True,
                            width=width,
                            mode="sim",
                            top_k=top_k,
                            int32=int32,
                            acc_len=_ACC_LEN,
                            case_kw=dict(pbs=pbs, bs=bs),
                            seed=pbs,
                        )
                    got[on] = (p, run, result)
                p_on, r_on, res_on = got[True]
                msg = (top_k, int32, pbs, bs)
                (key,) = p_on._compiled_kv_appender.keys
                self.assertIn(key, warm, msg)
                self.assertEqual(r_on.forced_draws, 0, msg)
                self.assertEqual(r_on.op_calls, [], msg)
                # Flag off, the host's forced lengths set to the device draw.
                c = r_on.case
                params = torch.tensor(
                    spec_ops.simulated_draw_params(_ACC_LEN, width), dtype=torch.int32
                )
                with INT32.override(int32):
                    c.forced = spec_ops.draw_simulated_correct(
                        c.draft_tokens, c.seq_lens, params
                    )
                    with (
                        FLAG.override(True),
                        PACK.override(True),
                        SIM_COMPILED.override(True),
                    ):
                        w_off, _ = _worker(
                            width=width, mode="sim", top_k=top_k, acc_len=_ACC_LEN
                        )
                        r_off = _Run(w_off, c)
                        res_off = r_off()
                self.assertEqual(r_off.forced_draws, 1, msg)
                _assert_steps_same(self, r_on, r_off, msg)
                _assert_results_same(self, res_on, res_off, msg)

    def test_gates_and_engagement_line(self):
        """Off for fixed-token simulation and other draw methods (logged once
        per outcome); the predicate equals the warm set either way."""
        with (
            FLAG.override(True),
            PACK.override(True),
            SIM_COMPILED.override(True),
            ON_DEVICE.override(True),
            self.assertLogs(base.logger, "INFO") as logs,
        ):
            on, _ = _worker(width=6, mode="sim", acc_len=_ACC_LEN)
            fixed, _ = _worker(width=6, mode="fixed", acc_len=_ACC_LEN)
            with mock.patch.object(base, "SIMULATE_ACC_METHOD", "multinomial"):
                base._SIM_ON_DEVICE_LOGGED.clear()
                multinomial, _ = _worker(width=6, mode="sim", acc_len=_ACC_LEN)
            real, _ = _worker(width=6, mode="real")
            # The predicate (and so the warm set) follows the decision.
            warm_on = {v for v, _ in on._fused_accept_warm_set()}
            warm_multinomial = {v for v, _ in multinomial._fused_accept_warm_set()}
        self.assertEqual(warm_on, {"sim_dev_logits"})
        self.assertEqual(warm_multinomial, {"sim_logits"})
        self.assertEqual(
            [on._sim_accept_on_device, fixed._sim_accept_on_device],
            [True, False],
        )
        self.assertFalse(multinomial._sim_accept_on_device)
        self.assertFalse(real._sim_accept_on_device)
        text = "".join(logs.output)
        self.assertIn(
            "site=sim_accept_on_device used=True why=fused_writer_draws", text
        )
        self.assertIn(
            "site=sim_accept_on_device used=False why=no_real_draft_token_simulation",
            text,
        )
        self.assertIn(
            "site=sim_accept_on_device used=False why=method=multinomial", text
        )
        # Flag off: no line, no decision.
        base._SIM_ON_DEVICE_LOGGED.clear()
        with (
            FLAG.override(True),
            PACK.override(True),
            self.assertNoLogs(base.logger, "INFO"),
        ):
            self.assertFalse(base.TpuSpecWorker._sim_accept_on_device_decision(on))


if __name__ == "__main__":
    unittest.main()
