"""SGLANG_TPU_DSV41_PACKED_RESULT_D2H: the DSpark commit's compiled draft KV
writer also returns the accepted tokens and accept lengths packed into one int64
tensor (the step's kv_fence_tail), and the result-copy worker copies only it.

Through the public entries on CPU: TpuSpecWorker._forward_decode (step stubbed
around the real TpuBlockSpecWorker.commit) -> TpuBlockDraftWorker.write_draft_kv
-> the compile policy's padded appender -> the writer, then
TPUAsyncCopyWorker.submit. Flag off is inert; flag on gives the unpacked host
values bitwise over randomized accept lengths, buckets and idle ranks; N -> 1
D2H per step; every serving specialization of the writer is one the draft's
verify warmup built; unsupported modes fall back, logged once.

Off TPU the writer runs eagerly; its outputs and live_result_rows' are cloned,
as a TPU program returns fresh buffers. The KV write itself is stubbed: the
tail is a fresh tensor."""

import contextlib
import random
import types
import unittest
from contextlib import contextmanager
from unittest import mock

import torch
from torch.utils._pytree import tree_map

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import utils as manager_utils
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import result_copy_worker as rcw
from sglang_tpu.compilation import spec_decode_compile_policy_dflash as dflash_policy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import packed_result as pr
from sglang_tpu.experimental.speculative.block_draft_worker import (
    TpuBlockDraftWorker,
)
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import finalize_accept
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    SpecState,
    VerifyRows,
)

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)

FLAG = tpu_envs.SGLANG_TPU_DSV41_PACKED_RESULT_D2H
BUCKETS = (1, 2, 4, 8, 16)
HIDDEN = 4
# The compiled op serving calls; off TPU it runs eagerly.
_LIVE = base.live_result_rows


def _fresh(out):
    return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out)


class _Policy(TpuBlockSpecDecodeCompilePolicyMixin):
    """The draft compile policy's padded appender and verify warmup, on a shell."""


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
    """The compiled writer as serving sees it: specialization keys recorded,
    fresh output buffers."""

    def __init__(self, fn):
        self.fn = fn
        self.keys = []

    def __call__(self, **kwargs):
        self.keys.append(dflash_policy._kv_appender_specialization_key(**kwargs))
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
    draft = object.__new__(_DraftWorker)
    draft.model_runner = types.SimpleNamespace(compile_policy=policy)
    draft.pack_result_d2h = pack
    policy._compiled_kv_appender = _Writer(draft._write_draft_kv_eager)
    return policy, draft


def _worker(*, width, cls=bsw.TpuBlockSpecWorker, algorithm="DSPARK"):
    """A block worker shell: the env decision as __init__ makes it."""
    sub = type(
        f"_{cls.__name__}",
        (cls,),
        {
            "_supports_packed_result_d2h": vars(cls).get(
                "_supports_packed_result_d2h", False
            )
        },
    )
    sub.__abstractmethods__ = frozenset()
    w = object.__new__(sub)
    w._spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
    w._packed_result_d2h = pr.packed_result_d2h_decision(w)
    w.num_verify_rows = width
    w.device = torch.device("cpu")
    w._relay_pad = False
    w._verify_input_pack = False
    w._compiled_tail_flag = False
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            ngram_embedding_manager=types.SimpleNamespace(engram_hasher=None)
        )
    )
    policy, draft = _policy_and_draft(width, w._packed_result_d2h)
    w._block_draft_worker = draft
    return w, policy


def _accept(gen, *, pbs, bs, width, live=True):
    """A finalize_accept outcome: random drafts, bonus and accept lengths."""
    n = width - 1
    live_mask = torch.zeros(pbs, dtype=torch.bool)
    if live:
        live_mask[:bs] = True
    return finalize_accept(
        torch.randint(-(2**40), 2**40, (pbs, n), generator=gen),
        torch.randint(0, n + 1, (pbs,), generator=gen),
        torch.randint(0, 2**31, (pbs,), generator=gen),
        torch.randint(0, 10**6, (pbs,), generator=gen) * live_mask,
        live_mask,
    )


def _rows(pbs, width):
    locs = torch.arange(pbs * width, dtype=torch.int64).reshape(pbs, width)
    return VerifyRows(
        positions=locs.clone(),
        cache_locs=locs,
        flat_positions=locs.reshape(-1).clone(),
        flat_cache_locs=locs.reshape(-1).clone(),
    )


def _state(accept):
    pbs = accept.accept_lens.shape[0]
    return SpecState(
        bonus_tokens=torch.zeros(pbs, dtype=torch.int64),
        seq_lens=accept.next_seq_lens - accept.accept_lens,
        req_pool_indices=torch.arange(pbs, dtype=torch.int64),
    )


def _decode(worker, accept, *, bs):
    """_forward_decode through the real commit; step is stubbed to that accept."""
    pbs, width = accept.accept_lens.shape[0], worker.num_verify_rows
    state = _state(accept)
    worker._decode_bucket = lambda batch, n: pbs
    worker._bucket_state = lambda batch, p, vi: BucketState(
        key=state.req_pool_indices,
        state=state,
        live_mask=accept.live_mask,
        temperatures=None,
        top_ks=None,
    )

    def step(batch, bucket, verify_input, *, grammar_barrier=None):
        logits = LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=torch.arange(pbs * width * HIDDEN, dtype=torch.float32)
            .reshape(pbs * width, HIDDEN)
            .add(1),
        )
        committed = bsw.TpuBlockSpecWorker.commit(
            worker, batch, bucket.state, _rows(pbs, width), verify_input, logits, accept
        )
        return committed, logits, accept

    worker.step = step
    batch = types.SimpleNamespace(
        seq_lens=torch.zeros(bs, dtype=torch.int64),
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
    )
    vi = types.SimpleNamespace(seq_lens_cpu=torch.zeros(bs, dtype=torch.int64))
    with (
        mock.patch.object(base.TpuSpecVerifyInput, "from_batch", lambda *a, **k: vi),
        mock.patch.object(base, "live_result_rows", lambda *a: _fresh(_LIVE(*a))),
    ):
        return base.TpuSpecWorker._forward_decode(worker, batch)


class _Copies:
    """Every D2H the copy path issues (_async_d2h and the tail's to("cpu")),
    each a fresh host tensor, and every copy_done.record()."""

    def __init__(self):
        self.d2h = []
        self.records = 0

    def event(self):
        copies = self

        class _Event:
            def record(self):
                copies.records += 1

        return _Event()

    @contextmanager
    def patch(self):
        def d2h(t):
            self.d2h.append(("field", tuple(t.shape), t.dtype))
            return t.clone()

        real_to = torch.Tensor.to

        def to(t, *args, **kwargs):
            if args and args[0] == "cpu" and kwargs.get("non_blocking"):
                self.d2h.append(("tail", tuple(t.shape), t.dtype))
                return t.clone()
            return real_to(t, *args, **kwargs)

        device_module = types.SimpleNamespace(
            Stream=mock.Mock(),
            stream=lambda value: contextlib.nullcontext(),
        )
        with (
            mock.patch.object(manager_utils, "_async_d2h", d2h),
            mock.patch.object(rcw, "_async_d2h", d2h),
            mock.patch.object(torch.Tensor, "to", to),
            mock.patch.object(
                torch, "get_device_module", mock.Mock(return_value=device_module)
            ),
            mock.patch.object(torch.accelerator, "current_device_index", lambda: 0),
            mock.patch.object(
                torch.accelerator, "device_index", lambda v: contextlib.nullcontext()
            ),
        ):
            yield self


def _copy(result, *, fence, return_logprob=False):
    """TPUAsyncCopyWorker.submit as the scheduler calls it; the D2H census."""
    copies = _Copies()
    with copies.patch():
        result.copy_done = copies.event()
        worker = rcw.TPUAsyncCopyWorker(copy_draft_tail=fence)
        try:
            worker.submit(
                result, return_logprob=return_logprob, return_hidden_states=False
            )
            result.copy_done.submitted.result(timeout=5)
        finally:
            worker.close()
    return copies


def _host_fields(result):
    return {
        name: getattr(result, name)
        for name in ("next_token_ids", "accept_lens", "block_accept_lens")
    }


def _assert_same(test, got, want, msg):
    for name, x in want.items():
        y = got[name]
        test.assertTrue(y.is_cpu, (msg, name))
        test.assertEqual(
            (y.dtype, tuple(y.shape)), (x.dtype, tuple(x.shape)), (msg, name)
        )
        test.assertTrue(torch.equal(y, x), (msg, name, y, x))


def _run(pack, *, seed, pbs, bs, width, fence, return_logprob=False):
    with FLAG.override(pack):
        worker, policy = _worker(width=width)
    accept = _accept(torch.Generator().manual_seed(seed), pbs=pbs, bs=bs, width=width)
    result = _decode(worker, accept, bs=bs)
    copies = _copy(result, fence=fence, return_logprob=return_logprob)
    return worker, policy, result, copies


class PackedResultD2HTest(CustomTestCase):
    def setUp(self):
        pr._LOGGED.clear()

    def test_flag_off_is_inert(self):
        with FLAG.override(False), self.assertNoLogs(pr.logger, "INFO"):
            worker, policy = _worker(width=4)
        self.assertFalse(worker._packed_result_d2h)
        self.assertFalse(worker._block_draft_worker.pack_result_d2h)
        accept = _accept(torch.Generator().manual_seed(0), pbs=4, bs=3, width=4)
        result = _decode(worker, accept, bs=3)
        self.assertFalse(hasattr(result, "_tpu_packed_result"))
        # The writer's call structure and output are the ones it always had.
        (key,) = policy._compiled_kv_appender.keys
        self.assertEqual(len(key), 5)
        tail = result.next_draft_input.kv_fence_tail
        self.assertEqual((tail.dtype, tuple(tail.shape)), (torch.float32, (1,)))
        # The copy: the tail, then one D2H per field, then the record.
        copies = _copy(result, fence=True)
        self.assertEqual([k for k, *_ in copies.d2h], ["tail"] + ["field"] * 3)
        self.assertEqual(copies.records, 1)
        # The verify warmup builds the unpacked writer only.
        policy._compiled_kv_appender.keys.clear()
        policy._precompile_draft_append_kv_verify()
        self.assertTrue(all(len(k) == 5 for k in policy._compiled_kv_appender.keys))
        # Not passing pack_tokens is the flag-off form at the policy entry.
        with self.assertRaises(ValueError):
            policy.pad_append_target_hidden_tpu(
                target_hidden=torch.zeros(2, HIDDEN),
                cache_loc=torch.zeros(2, dtype=torch.int64),
                positions=torch.zeros(2, dtype=torch.int64),
                pack_tokens=torch.zeros(2, 4, dtype=torch.int64),
            )

    def test_host_values_bitwise_through_decode_and_copy(self):
        rng = random.Random(1)
        for trial in range(60):
            pbs = BUCKETS[trial % len(BUCKETS)]
            bs = rng.randrange(1, pbs + 1)
            width = rng.choice((2, 3, 4, 6, 7))
            fence = bool(trial % 2)
            got = {}
            for pack in (False, True):
                _, _, result, copies = _run(
                    pack, seed=trial, pbs=pbs, bs=bs, width=width, fence=fence
                )
                got[pack] = _host_fields(result)
                self.assertEqual(copies.records, 1)
                if pack:
                    self.assertTrue(
                        result._tpu_packed_result.tensor
                        is result.next_draft_input.kv_fence_tail
                    )
            _assert_same(self, got[True], got[False], (trial, pbs, bs, width, fence))
            self.assertEqual(got[True]["next_token_ids"].shape, (bs * width,))

    def test_pack_bit_exact_for_any_int32_lens(self):
        gen = torch.Generator().manual_seed(2)
        for rows in range(1, 18):
            for width in (1, 2, 5):
                tokens = torch.randint(-(2**62), 2**62, (rows, width), generator=gen)
                lens = torch.randint(-(2**31), 2**31, (rows,), generator=gen).to(
                    torch.int32
                )
                lens[0] = -1
                packed = pr.pack_result_device(
                    tokens, lens, torch.tensor([float("nan")])
                )
                self.assertEqual(packed.dtype, torch.int64)
                self.assertEqual(pr.packed_rows(packed.numel(), width), rows)
                for bs in {1, rows}:
                    host = packed.clone()
                    ids, al, bal = pr.unpack_host(
                        host, pr.PackedResult(tensor=packed, width=width, live_bs=bs)
                    )
                    self.assertTrue(torch.equal(ids, tokens[:bs].reshape(-1)))
                    for t in (al, bal):
                        self.assertEqual(t.dtype, torch.int32)
                        self.assertTrue(t.is_contiguous())
                        self.assertTrue(torch.equal(t, lens[:bs]))
                    # Views of the one host copy: no data read, no new storage.
                    self.assertEqual(
                        ids.untyped_storage().data_ptr(),
                        host.untyped_storage().data_ptr(),
                    )
                    self.assertEqual(
                        al.untyped_storage().data_ptr(),
                        host.untyped_storage().data_ptr(),
                    )
                    # The two lengths sit in disjoint memory, as the unpacked
                    # path's two copies: writing one leaves the other.
                    bal_before = bal.clone()
                    al.fill_(7)
                    self.assertTrue(torch.equal(bal, bal_before))
                    self.assertTrue(torch.equal(ids, tokens[:bs].reshape(-1)))
                # The live rows must fit the packed rows.
                with self.assertRaises(AssertionError):
                    pr.unpack_host(
                        packed.clone(),
                        pr.PackedResult(tensor=packed, width=width, live_bs=rows + 1),
                    )

    def test_fence_word_from_any_tail(self):
        """The last word comes from the tail's value: isfinite for a float
        tail, the value itself for an integer one; an empty tail is rejected."""
        tokens = torch.arange(6, dtype=torch.int64).reshape(3, 2)
        lens = torch.tensor([1, 2, 0], dtype=torch.int32)
        for tail, want in (
            (torch.tensor([1.5]), 1),
            (torch.tensor([float("inf")]), 0),
            (torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16), 1),
            (torch.tensor([41], dtype=torch.int32), 41),
            (torch.tensor([[-5, 9]], dtype=torch.int64), -5),
        ):
            packed = pr.pack_result_device(tokens, lens, tail)
            self.assertEqual(packed.dtype, torch.int64)
            self.assertEqual(packed[-1].item(), want, tail)
            ids, al, bal = pr.unpack_host(
                packed.clone(), pr.PackedResult(tensor=packed, width=2, live_bs=3)
            )
            self.assertEqual(ids.tolist(), list(range(6)))
            self.assertEqual((al.tolist(), bal.tolist()), ([1, 2, 0], [1, 2, 0]))
        with self.assertRaises(AssertionError):
            pr.pack_result_device(tokens, lens, torch.zeros(0))

    def test_idle_ranks_equal(self):
        """An idle DP rank: its commit passes the tokens too (one writer form
        per bucket) and its empty result copies unpacked, the same either way."""
        for pbs in BUCKETS:
            got = {}
            for pack in (False, True):
                with FLAG.override(pack):
                    worker, policy = _worker(width=4)
                accept = _accept(
                    torch.Generator().manual_seed(pbs),
                    pbs=pbs,
                    bs=0,
                    width=4,
                    live=False,
                )
                bsw.TpuBlockSpecWorker.commit(
                    worker,
                    None,
                    _state(accept),
                    _rows(pbs, 4),
                    types.SimpleNamespace(seq_lens_cpu=torch.zeros(0)),
                    LogitsProcessorOutput(
                        next_token_logits=None,
                        hidden_states=torch.ones(pbs * 4, HIDDEN),
                    ),
                    accept,
                )
                (key,) = policy._compiled_kv_appender.keys
                self.assertEqual(len(key), 6 if pack else 5)
                result = base.TpuSpecWorker._idle_result(worker)
                self.assertFalse(hasattr(result, "_tpu_packed_result"))
                copies = _copy(result, fence=True)
                self.assertEqual([k for k, *_ in copies.d2h], ["field"] * 3)
                got[pack] = _host_fields(result)
            _assert_same(self, got[True], got[False], pbs)

    def test_d2h_census_n_to_1(self):
        for fence in (False, True):
            for pbs, bs in ((1, 1), (4, 3), (16, 16)):
                census = {}
                for pack in (False, True):
                    _, _, _, copies = _run(
                        pack, seed=pbs, pbs=pbs, bs=bs, width=4, fence=fence
                    )
                    census[pack] = copies
                off, on = census[False], census[True]
                self.assertEqual(len(off.d2h), 4 if fence else 3)
                self.assertEqual(
                    on.d2h,
                    [("field", (pbs * 4 + 2 * ((pbs + 1) // 2) + 1,), torch.int64)],
                )
                self.assertEqual((off.records, on.records), (1, 1))

    def test_warmup_census_no_new_specializations(self):
        rng = random.Random(3)
        for pack in (False, True):
            for width in (4, 7):
                with FLAG.override(pack):
                    worker, policy = _worker(width=width)
                # The draft precompile sets the flag on the policy first.
                policy.pack_result_d2h = worker._block_draft_worker.pack_result_d2h
                writer = policy._compiled_kv_appender
                policy._precompile_draft_append_kv_verify()
                frozen = set(writer.keys)
                self.assertEqual(len(frozen), len(BUCKETS))
                self.assertEqual({len(k) for k in frozen}, {6 if pack else 5})
                writer.keys.clear()
                for pbs in BUCKETS:
                    for bs in sorted({1, rng.randrange(1, pbs + 1), pbs}):
                        accept = _accept(
                            torch.Generator().manual_seed(bs),
                            pbs=pbs,
                            bs=bs,
                            width=width,
                        )
                        _decode(worker, accept, bs=bs)
                    idle = _accept(
                        torch.Generator().manual_seed(0),
                        pbs=pbs,
                        bs=0,
                        width=width,
                        live=False,
                    )
                    bsw.TpuBlockSpecWorker.commit(
                        worker,
                        None,
                        _state(idle),
                        _rows(pbs, width),
                        types.SimpleNamespace(seq_lens_cpu=torch.zeros(0)),
                        LogitsProcessorOutput(
                            next_token_logits=None,
                            hidden_states=torch.ones(pbs * width, HIDDEN),
                        ),
                        idle,
                    )
                self.assertEqual(set(writer.keys) - frozen, set(), (pack, width))
                self.assertEqual(set(writer.keys), frozen, (pack, width))

    def test_decision_fallbacks_logged_once(self):
        cases = [
            (dict(cls=TpuChainSpecWorker), "unsupported_worker=_TpuChainSpecWorker"),
            (dict(algorithm="DFLASH"), "non_dspark=DFLASH"),
        ]
        for kwargs, why in cases:
            pr._LOGGED.clear()
            with FLAG.override(True), self.assertLogs(pr.logger, "INFO") as logs:
                first = _worker(width=4, **kwargs)[0]
                second = _worker(width=4, **kwargs)[0]
            self.assertFalse(first._packed_result_d2h or second._packed_result_d2h)
            lines = [r for r in logs.output if "site=packed_result_d2h" in r]
            self.assertEqual(len(lines), 1, lines)
            self.assertIn(
                f"[dsv41] site=packed_result_d2h used=False why={why}", lines[0]
            )
        pr._LOGGED.clear()
        with (
            FLAG.override(True),
            envs.SGLANG_TPU_ASYNC_COPY_WORKER.override(False),
            self.assertLogs(pr.logger, "INFO") as logs,
        ):
            self.assertFalse(_worker(width=4)[0]._packed_result_d2h)
        self.assertIn("used=False why=no_async_copy_worker", "".join(logs.output))
        # A subclass that does not declare the opt-in in its own body.
        sub = type("_Sub", (bsw.TpuBlockSpecWorker,), {})
        sub.__abstractmethods__ = frozenset()
        shell = object.__new__(sub)
        shell._spec_algorithm = SpeculativeAlgorithm.DSPARK
        with FLAG.override(True), self.assertLogs(pr.logger, "INFO") as logs:
            self.assertFalse(pr.packed_result_d2h_decision(shell))
        self.assertIn("used=False why=unsupported_worker=_Sub", "".join(logs.output))
        self.assertTrue(vars(bsw.TpuBlockSpecWorker)["_supports_packed_result_d2h"])

    def test_residual_fields_fall_back_per_result(self):
        """A result with fields the pack lacks (logprobs here) copies unpacked,
        the packed tensor standing in as the fence tail; same host values."""
        for fence in (False, True):
            got = {}
            for pack in (False, True):
                pr._LOGGED.clear()
                with (
                    self.assertLogs(pr.logger, "INFO")
                    if pack
                    else contextlib.nullcontext() as logs
                ):
                    _, _, result, copies = _run(
                        pack,
                        seed=5,
                        pbs=4,
                        bs=3,
                        width=4,
                        fence=fence,
                        return_logprob=True,
                    )
                if pack:
                    self.assertIn(
                        "site=packed_result_d2h used=False why=residual_fields=logprobs",
                        "".join(logs.output),
                    )
                    tail = [d for d in copies.d2h if d[0] == "tail"]
                    want = (
                        [("tail", (4 * 4 + 2 * 2 + 1,), torch.int64)] if fence else []
                    )
                    self.assertEqual(tail, want)
                self.assertEqual(copies.records, 1)
                got[pack] = _host_fields(result)
            _assert_same(self, got[True], got[False], fence)
        # Every residual field is named.
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None, hidden_states=torch.zeros(1)
            ),
            cap_lens=torch.zeros(1),
        )
        self.assertEqual(
            pr.residual_fields(result, True, True),
            ["logprobs", "cap_lens", "hidden_states"],
        )
        self.assertEqual(pr.residual_fields(result, False, False), ["cap_lens"])
        # Result fields count without a logits output too (no gate trusted).
        bare = GenerationBatchResult(logits_output=None)
        self.assertEqual(pr.residual_fields(bare, False, True), [])
        for name in pr.RESULT_FIELDS:
            one = GenerationBatchResult(logits_output=None)
            setattr(one, name, object())
            self.assertEqual(pr.residual_fields(one, False, False), [name], name)
        for name in pr.LOGITS_FIELDS:
            logits = LogitsProcessorOutput(next_token_logits=None)
            setattr(logits, name, torch.zeros(1))
            one = GenerationBatchResult(logits_output=logits)
            self.assertIn(name, pr.residual_fields(one, True, True), name)
        # Logprob / hidden-state fields count only when copy_to_cpu copies them.
        logits = LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=torch.zeros(1),
            next_token_logprobs=torch.zeros(1),
        )
        one = GenerationBatchResult(logits_output=logits)
        self.assertEqual(pr.residual_fields(one, False, False), [])

    def test_residual_fields_cover_copy_to_cpu(self):
        """Every field copy_to_cpu (and copy_auxiliary_output_to_cpu) reads is
        packed or checked: parsed from their source, so a new copied field
        fails here until residual_fields learns it."""
        import ast
        import inspect
        import textwrap

        read_result, read_logits = set(), set()
        for fn in (
            GenerationBatchResult.copy_to_cpu,
            GenerationBatchResult.copy_auxiliary_output_to_cpu,
        ):
            tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue
                base_node = node.value
                if isinstance(base_node, ast.Name) and base_node.id == "self":
                    read_result.add(node.attr)
                elif (
                    isinstance(base_node, ast.Attribute)
                    and base_node.attr == "logits_output"
                    and isinstance(base_node.value, ast.Name)
                    and base_node.value.id == "self"
                ):
                    read_logits.add(node.attr)
        # Not copied device data: the event, the container, the host output
        # (a gate) and the helper method.
        not_copied = {
            "copy_done",
            "logits_output",
            "auxiliary_host_output",
            "copy_auxiliary_output_to_cpu",
        }
        self.assertEqual(
            read_result - not_copied,
            set(pr.PACKED_FIELDS) | set(pr.RESULT_FIELDS),
        )
        self.assertEqual(read_logits, set(pr.LOGITS_FIELDS))

    def test_pad_rejects_misshaped_pack_tokens(self):
        _, policy = _worker(width=4)
        args = dict(
            target_hidden=torch.zeros(8, HIDDEN),
            cache_loc=torch.zeros(8, dtype=torch.int64),
            positions=torch.zeros(8, dtype=torch.int64),
            cache_loc_2d=torch.zeros(2, 4, dtype=torch.int64),
            commit_lens=torch.zeros(2, dtype=torch.int32),
        )
        for bad in (
            torch.zeros(8, dtype=torch.int64),
            torch.zeros(2, 3, dtype=torch.int64),
            torch.zeros(3, 4, dtype=torch.int64),
        ):
            with self.assertRaises(ValueError):
                policy.pad_append_target_hidden_tpu(pack_tokens=bad, **args)
        # A bs = 2 batch pads to bucket 2 (no-op); bs = 3 pads tokens to 4 rows.
        out = policy.pad_append_target_hidden_tpu(
            pack_tokens=torch.ones(2, 4, dtype=torch.int64), **args
        )
        self.assertEqual(out[5].shape, (2, 4))
        args3 = dict(
            target_hidden=torch.zeros(12, HIDDEN),
            cache_loc=torch.zeros(12, dtype=torch.int64),
            positions=torch.zeros(12, dtype=torch.int64),
            cache_loc_2d=torch.zeros(3, 4, dtype=torch.int64),
            commit_lens=torch.zeros(3, dtype=torch.int32),
        )
        out = policy.pad_append_target_hidden_tpu(
            pack_tokens=torch.ones(3, 4, dtype=torch.int64), **args3
        )
        self.assertEqual(out[5].tolist(), [[1] * 4] * 3 + [[0] * 4])

    def test_base_init_decides_for_every_worker(self):
        """The decision (and its log line) runs in TpuSpecWorker.__init__, so
        non-block workers log their fallback too."""
        import inspect

        src = inspect.getsource(base.TpuSpecWorker.__init__)
        self.assertIn("self._packed_result_d2h = packed_result_d2h_decision(self)", src)
        self.assertNotIn(
            "packed_result_d2h_decision(",
            inspect.getsource(bsw.TpuBlockSpecWorker.__init__),
        )

    def test_engagement_line(self):
        with FLAG.override(True), self.assertLogs(pr.logger, "INFO") as logs:
            worker, _ = _worker(width=4)
            _worker(width=4)
        self.assertTrue(worker._packed_result_d2h)
        self.assertTrue(worker._block_draft_worker.pack_result_d2h)
        lines = [r for r in logs.output if "site=packed_result_d2h" in r]
        self.assertEqual(len(lines), 1)
        self.assertIn(
            "[dsv41] site=packed_result_d2h used=True why=dspark_block_worker", lines[0]
        )


if __name__ == "__main__":
    unittest.main()
