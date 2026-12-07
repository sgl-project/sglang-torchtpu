# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_SPEC_HOST_INPUT_MEMO (experimental/speculative/host_input_memo.py):
a spec step's host-input answers from one read of its host lengths, and the
sampled-row filter flags reused while the host sampling params are unchanged.

Every test enters through TpuSpecWorker.forward_batch_generation with the env
toggled by its override (decode and idle-DP steps): _check_supported,
_forward_decode, TpuSpecVerifyInput.from_batch, _bucket_state, step, verify,
_slot_kv_len_bound, _forward_target_verify, _build_verify_batch, _bucket_view and
forward_draft_rows run as served. Only the device programs (compiled ops, the
forwards, accept, commit and result packing) are stubs; device tensors live on
the "meta" stand-in device.

- off vs on: every host answer (values, dtype, shape, stride) and every
  recorded field agree over random step sequences (accepts, finishes, aborts,
  admits, idle ranks, bucket changes, sampling-param changes and in-place writes);
- the device-op stream (every aten op touching "meta") is identical off vs on:
  the memo is host only; on only removes host ops;
- invalidation: in-place writes, another verify input, outside a step, int32
  lengths, exceptions; no answer aliases another or the host lengths.
"""

import contextlib
import logging
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
)
from sglang_tpu.experimental.speculative import base_spec_worker as bsw
from sglang_tpu.experimental.speculative import host_input_memo
from sglang_tpu.experimental.speculative.base_spec_worker import (
    TpuSpecWorker,
    _sampled_row_filters,
)
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.draft_forward import forward_draft_rows
from sglang_tpu.experimental.speculative.spec_types import (
    CommitResult,
    DraftBlockInputs,
    DraftResult,
    SpecState,
    VerifyRows,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

DEV = "meta"
ROWS = 6  # verify rows (DSpark block 5 + bonus)
WINDOW = 6  # reserved verify window rows
BUCKETS = (1, 2, 4, 8, 16)
VOCAB = 1000


@pytest.fixture(autouse=True)
def _reset():
    host_input_memo.reset()
    yield
    host_input_memo.reset()


class _Backend:
    """Attention backend stand-in; its slot-table preparer records the bounds."""

    def __init__(self, log):
        self.log = log


def _prepare_slots(backend, req_pool_indices_cpu, *, reuse, kv_len_bound=None):
    backend.log.append(("slot_tables", reuse, kv_len_bound))


slot_metadata.register(_Backend, _prepare_slots)


def _snap(value):
    """A comparable record of a host answer: tensors by dtype/shape/stride/values."""
    if isinstance(value, torch.Tensor):
        assert value.device.type == "cpu", value.device
        return ("T", value.dtype, tuple(value.shape), value.stride(), value.tolist())
    if isinstance(value, (list, tuple)):
        return type(value).__name__, [_snap(v) for v in value]
    if isinstance(value, dict):
        return {k: _snap(v) for k, v in sorted(value.items())}
    return value


class _Worker(TpuSpecWorker):
    """TpuSpecWorker with stub device programs; draft and verify consume the host
    inputs as TpuBlockSpecWorker does (slot tables, forward_draft_rows, bucket view)."""

    verify_window_rows = WINDOW

    def __init__(self, *, mutate=None):
        # No TpuSpecWorker.__init__: it builds models.
        self.log = []
        self.answers = []  # every host tensor answer of a step, for alias checks
        self.mutate = mutate or {}
        self.pbs_plan = None
        self.num_verify_rows = ROWS
        self.device = DEV
        self._bucket = None
        self._step_host_rows = None
        self._target_has_linear_attn = False
        self._rank_check_interval = 0
        self._mixed_prompt = None
        self._bsearch_filtering = True
        self._dp_attention = True
        self._idle_inputs = {}
        self._verify_top_k_width = None
        self.supports_grammar = False
        self.supports_logprobs = False
        self.supports_additive_penalties = False
        backend = _Backend(self.log)
        self._draft_runner = SimpleNamespace(
            attn_backend=backend, forward=self._draft_forward, device=DEV
        )
        self._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend),
            forward_batch_generation=self._target_forward,
        )

    def extend(self, batch, pp_proxy_tensors=None):
        raise AssertionError("no extend in these sequences")

    def state_to_spec_info(self, state):
        return _draft_input_stub()

    # --- scheduler-facing pieces the test drives ---
    def _decode_bucket(self, batch, bs):
        return self.pbs_plan

    def _pad_bs(self, bs):
        return next(b for b in BUCKETS if b >= bs)

    def get_spec_state(self, batch):
        return SpecState(
            bonus_tokens=batch.spec_info.bonus_tokens,
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
        )

    # --- the step: host consumers real, device programs stubbed ---
    def draft(self, batch, bucket, rows, verify_input):
        pbs = bucket.state.seq_lens.shape[0]
        bound = self._slot_kv_len_bound(verify_input)
        slot_metadata.prepare(
            self._draft_runner.attn_backend,
            verify_input.req_pool_indices_cpu,
            kv_len_bound=bound,
        )
        if "seq_in_draft" in self.mutate:
            # An in-place write to the host lengths mid-step (both arms alike).
            verify_input.seq_lens_cpu.add_(self.mutate["seq_in_draft"])
        high, total = verify_input.kv_lens_after_rows(ROWS)
        self.answers.append(high)
        self.log.append(("kv_after", _snap(high), total))
        self.log.append(("cross", self._may_cross_track_boundary(verify_input, 64)))
        n = pbs * ROWS
        inputs = DraftBlockInputs(
            input_ids=torch.zeros(n, dtype=torch.int64, device=DEV),
            positions=torch.zeros(n, dtype=torch.int64, device=DEV),
            cache_locs=torch.zeros(n, dtype=torch.int64, device=DEV),
            seq_lens=bucket.state.seq_lens + ROWS,
            extend_prefix_lens=torch.zeros(pbs, dtype=torch.int32, device=DEV),
            extend_seq_lens=torch.zeros(pbs, dtype=torch.int32, device=DEV),
        )
        for offset, width in ((0, ROWS), (1, ROWS - 1)):
            fb = forward_draft_rows(
                draft_runner=self._draft_runner,
                spec_algorithm=None,
                inputs=inputs,
                req_pool_indices=bucket.state.req_pool_indices,
                verify_input=verify_input,
                offset=offset,
                width=width,
                spec_info=None,
                capture_hidden_mode=None,
            )
            self.answers.append(fb.seq_lens_cpu)
            self.log.append(
                (
                    "draft_fb",
                    _snap(fb.seq_lens_cpu),
                    fb.seq_lens_sum,
                    fb.extend_prefix_lens_cpu,
                    fb.extend_seq_lens_cpu,
                    fb.extend_num_tokens,
                )
            )
            if "consumer_write" in self.mutate:
                # A consumer writing its answer in place must not reach another.
                fb.seq_lens_cpu.add_(1000)
        drafts = torch.zeros((pbs, ROWS - 1), dtype=torch.int64, device=DEV)
        return DraftResult(
            draft_tokens=drafts,
            draft_logits=None,
            num_verify_drafts=torch.zeros(pbs, dtype=torch.int32, device=DEV),
            verify_tokens=torch.zeros(pbs * ROWS, dtype=torch.int64, device=DEV),
        )

    def _draft_forward(self, forward_batch):
        forward_batch.input_ids * 2  # a device op of the forward
        return SimpleNamespace(logits_output=forward_batch)

    def make_verify_input(self, *, batch, verify_tokens, rows):
        return SimpleNamespace(draft_token=verify_tokens)

    def _prepare_verify_forward_batch(self, batch, spec_info):
        self.answers.append(batch.seq_lens_cpu)
        self.log.append(
            (
                "verify_view",
                _snap(batch.seq_lens_cpu),
                batch.seq_lens_sum,
                _snap(batch.req_pool_indices_cpu),
            )
        )
        return SimpleNamespace(forward_mode=ForwardMode.DECODE, spec_info=spec_info)

    def _target_forward(
        self, *, batch, forward_batch, is_verify, skip_attn_backend_init
    ):
        forward_batch.spec_info.draft_token + 1
        return SimpleNamespace(logits_output=SimpleNamespace(hidden_states=None))

    def _accept(self, bucket, draft_result, logits_output):
        pbs = bucket.state.seq_lens.shape[0]
        return SimpleNamespace(
            accept_lens=torch.ones(pbs, dtype=torch.int32, device=DEV),
            last_steps=torch.zeros(pbs, dtype=torch.int64, device=DEV),
        )

    def commit(self, batch, state, rows, verify_input, logits_output, accept):
        self.log.append(("commit_bound", self._slot_kv_len_bound(verify_input)))
        return CommitResult(
            state=state._replace(seq_lens=state.seq_lens + 1),
            kv_fence_tail=state.seq_lens[:1] + 0,
        )

    def _pack_decode_result(self, *, bs, next_state, logits_output, accept):
        return SimpleNamespace(
            next_draft_input=_draft_input_stub(), new_seq_lens=next_state.seq_lens
        )

    def _idle_result(self):
        tail = torch.zeros(1, device=DEV)
        return SimpleNamespace(
            next_draft_input=_draft_input_stub(tail), new_seq_lens=tail
        )


def _draft_input_stub(tail=None):
    out = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros(0, dtype=torch.int64, device=DEV),
        new_seq_lens=torch.zeros(0, dtype=torch.int64, device=DEV),
    )
    out.kv_fence_tail = tail
    return out


def _select_verify_rows(candidates, committed, seq_lens, num_rows):
    pbs = seq_lens.shape[0]
    positions = seq_lens[:, None] + torch.arange(num_rows, device=seq_lens.device)
    locs = candidates[:, :num_rows] + committed[:, None]
    return VerifyRows(
        positions=positions,
        cache_locs=locs,
        flat_positions=positions.reshape(pbs * num_rows),
        flat_cache_locs=locs.reshape(pbs * num_rows),
    )


def _pad_state_rows(bonus, seq_lens, carry, padded_bs):
    pad = padded_bs - bonus.shape[0]
    return F.pad(bonus, (0, pad)), F.pad(seq_lens.to(torch.int64), (0, pad)), carry


def _finalize_accept(drafts, accept_lens, bonus, seq_lens, live_mask):
    return SimpleNamespace(accept_lens=accept_lens, next_seq_lens=seq_lens + 1)


@contextlib.contextmanager
def _serving(on: bool):
    """The c4 recipe's relevant envs, the memo env as given, compiled ops stubbed."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(on))
        # EP 8 as the c4 recipe: the draft forward carries its cached token count.
        stack.enter_context(get_parallel().override(moe_ep_size=8, moe_tp_size=1))
        stack.enter_context(
            tpu_envs.SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA.override(True)
        )
        stack.enter_context(tpu_envs.SGLANG_TPU_SPEC_IDLE_INPUT_CACHE.override(True))
        # Device programs: the test's stand-ins on "meta" (compiled ops never run here).
        stack.enter_context(
            patch.object(bsw, "select_verify_rows", _select_verify_rows)
        )
        stack.enter_context(patch.object(bsw, "pad_state_rows", _pad_state_rows))
        stack.enter_context(patch.object(bsw, "finalize_accept", _finalize_accept))
        yield


# --- the scheduler side: requests, compositions, sampling params ---


class _Sched:
    """One DP rank's requests across steps, with the host mirrors a batch carries."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.reqs = []  # [pool_row, committed_len, sampling (temp, top_k, top_p, min_p)]
        self.next_row = 1
        self.sampling = None  # (HostPaddedSamplingInfo) rebuilt on composition change
        self.future_indices = None

    def admit(self, n):
        for _ in range(n):
            greedy = self.rng.random() < 0.4
            params = (
                (1.0, 1, 1.0, 0.0)
                if greedy
                else (
                    self.rng.choice([0.6, 1.0]),
                    self.rng.choice([5, 20, 40, VOCAB]),
                    self.rng.choice([1.0, 0.9]),
                    self.rng.choice([0.0, 0.0, 0.05]),
                )
            )
            self.reqs.append([self.next_row, self.rng.randint(10, 200_000), params])
            self.next_row += 1
        self._recompose()

    def drop(self, n):
        for _ in range(min(n, len(self.reqs))):
            self.reqs.pop(self.rng.randrange(len(self.reqs)))
        self._recompose()

    def accept(self):
        for r in self.reqs:
            r[1] += self.rng.randint(1, ROWS)

    def _recompose(self):
        # filter/merge rebind the params and future_indices.
        bs = len(self.reqs)
        self.future_indices = None
        if not bs:
            self.sampling = None
            return
        pbs = next(b for b in BUCKETS if b >= bs)
        cols = list(zip(*[r[2] for r in self.reqs]))

        def padded(values, fill, dtype):
            return torch.tensor(list(values) + [fill] * (pbs - bs), dtype=dtype)

        info = HostPaddedSamplingInfo.__new__(HostPaddedSamplingInfo)
        fields = dict(
            temperatures=padded(cols[0], 1.0, torch.float32).view(-1, 1),
            top_ks=padded(cols[1], 1, torch.int32),
            top_ps=padded(cols[2], 1.0, torch.float32),
            min_ps=padded(cols[3], 0.0, torch.float32),
            sampling_seed=None,
            is_all_greedy=all(k == 1 for k in cols[1]),
            vocab_size=VOCAB,
            logit_bias=None,
            acc_additive_penalties=None,
            acc_scaling_penalties=None,
            penalizer_orchestrator=None,
            has_custom_logit_processor=False,
            real_batch_size=bs,
            host_pad_bs=lambda n: next(b for b in BUCKETS if b >= n),
            device=DEV,
        )
        for name, value in fields.items():
            object.__setattr__(info, name, value)
        self.sampling = info

    def batch(self, worker):
        bs = len(self.reqs)
        rows = torch.tensor([r[0] for r in self.reqs], dtype=torch.int64)
        committed = torch.tensor([r[1] for r in self.reqs], dtype=torch.int64)
        candidates = committed[:, None] * 3 + torch.arange(2 * WINDOW)
        spec_info = HostPaddedBlockDraftInput(
            bonus_tokens=torch.zeros(bs, dtype=torch.int64, device=DEV),
            new_seq_lens=torch.zeros(bs, dtype=torch.int64, device=DEV),
        )
        spec_info.future_indices = self.future_indices
        spec_info.tpu_verify_cache_candidates = candidates
        spec_info.tpu_committed_lens = committed
        spec_info.tpu_req_pool_indices = rows
        spec_info.tpu_verify_window_rows = WINDOW
        spec_info.tpu_host_seq_lens_is_committed = self.rng.random() < 0.8
        req_pool_indices = rows.to(DEV)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE if bs else ForwardMode.IDLE,
            is_extend_in_batch=False,
            mixed_verify=None,
            has_grammar=False,
            return_logprob=False,
            reqs=list(range(bs)),
            sampling_info=self.sampling,
            spec_info=spec_info,
            seq_lens=committed.to(DEV),
            seq_lens_cpu=committed,  # draft_info: the committed base
            seq_lens_sum=int(committed.sum()),
            orig_seq_lens=None,
            req_pool_indices=req_pool_indices,
            req_pool_indices_cpu=rows,
            device=DEV,
            multimodal_inputs=None,
            global_num_tokens=[bs, self.rng.randint(1, 3)],
            input_ids=None,
            out_cache_loc=None,
        )
        # The worker's next bucket key is batch.req_pool_indices; the scheduler
        # hands it back as future_indices while the composition holds.
        self.future_indices = req_pool_indices
        return batch


def _sampling_step(sched, rng):
    """Between steps: keep the params (hit), or write one in place (must miss)."""
    info = sched.sampling
    if info is None:
        return
    roll = rng.random()
    if roll < 0.15:
        info.top_ps[0] = rng.choice([1.0, 0.5])
    elif roll < 0.3:
        info.top_ks[0] = rng.choice([1, 7, VOCAB])
    elif roll < 0.35:
        object.__setattr__(info, "vocab_size", rng.choice([VOCAB, 30]))


def _plan(seed, steps=30):
    """A random sequence of per-step actions, identical for both arms."""
    rng = random.Random(1000 + seed)
    plan = []
    for _ in range(steps):
        roll = rng.random()
        if roll < 0.15:
            action = ("admit", rng.randint(1, 3))
        elif roll < 0.25:
            action = ("drop", rng.randint(1, 2))  # finish or abort
        elif roll < 0.3:
            action = ("drop", 99)  # all finish: an idle DP rank
        else:
            action = ("accept", 0)
        bump = rng.random() < 0.15  # a DP peer moves the shared bucket up
        mutate = {}
        if rng.random() < 0.08:
            mutate["seq_in_draft"] = rng.randint(1, 3)
        if rng.random() < 0.1:
            mutate["consumer_write"] = True
        plan.append((action, bump, mutate, rng.random()))
    return plan


def _run(seed, on, *, census=None):
    """Run a random sequence through forward_batch_generation; return the per-step log."""
    sched = _Sched(seed)
    sched.admit(1 + seed % 4)
    srng = random.Random(seed)
    worker = _Worker()
    out = []
    with _serving(on):
        for action, bump, mutate, _ in _plan(seed):
            kind, n = action
            if kind == "admit":
                sched.admit(n)
            elif kind == "drop":
                sched.drop(n)
            else:
                sched.accept()
            _sampling_step(sched, srng)
            bs = len(sched.reqs)
            worker.mutate = mutate
            worker.log = []
            worker.answers = []
            worker._draft_runner.attn_backend.log = worker.log
            local = next(b for b in BUCKETS if b >= max(bs, 1))
            worker.pbs_plan = BUCKETS[min(BUCKETS.index(local) + bump, 4)]
            batch = sched.batch(worker)
            if not bs:
                batch.global_num_tokens = [0, 2]
            with census if census is not None else contextlib.nullcontext():
                worker.forward_batch_generation(batch)
            bucket = worker._bucket
            out.append(
                (
                    bs,
                    worker.pbs_plan,
                    list(worker.log),
                    None
                    if not bs or bucket is None
                    else _snap(
                        {
                            k: getattr(bucket, k)
                            for k in (
                                "need_top_k",
                                "need_top_p",
                                "need_min_p",
                                "target_candidates",
                            )
                        }
                    ),
                )
            )
            if on:
                _assert_no_alias(worker.answers, batch)
    return out


def _assert_no_alias(answers, batch):
    ptrs = [t.untyped_storage().data_ptr() for t in answers if t.numel()]
    assert len(set(ptrs)) == len(ptrs), "two host answers share storage"
    seq = batch.seq_lens_cpu
    if seq.numel():
        assert seq.untyped_storage().data_ptr() not in ptrs


# --- differential ---


@pytest.mark.parametrize("seed", range(12))
def test_random_sequences_match_off(seed):
    off = _run(seed, on=False)
    on = _run(seed, on=True)
    assert len(off) == len(on)
    for step, (a, b) in enumerate(zip(off, on)):
        assert a == b, f"seed {seed} step {step}:\noff {a}\non  {b}"
    stats = host_input_memo.stats()
    assert stats["steps"] > 0 and stats["served"] > 0
    assert stats["filter_hit"] > 0 and stats["filter_miss"] > 0


def test_sequences_cover_the_transitions():
    """The random plans reach every transition the differential claims."""
    kinds = {"admit": 0, "drop": 0, "accept": 0, "idle": 0, "bump": 0}
    mutations = {"seq_in_draft": 0, "consumer_write": 0}
    for seed in range(12):
        for (kind, n), bump, mutate, _ in _plan(seed):
            kinds[kind] += 1
            kinds["idle"] += n == 99
            kinds["bump"] += bump
            for k in mutate:
                mutations[k] += 1
    assert all(v > 0 for v in kinds.values()), kinds
    assert all(v > 0 for v in mutations.values()), mutations


# --- census: the device-op stream ---


class _OpRecorder(TorchDispatchMode):
    """Every aten op with its tensors' (device, dtype, shape) and non-tensor args."""

    def __init__(self):
        super().__init__()
        self.device_ops = []
        self.host_ops = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        flat = list(args) + list(kwargs.values())
        outs = out if isinstance(out, (tuple, list)) else [out]
        tensors = [t for t in flat + list(outs) if isinstance(t, torch.Tensor)]
        for a in flat:
            if isinstance(a, (list, tuple)):
                tensors += [t for t in a if isinstance(t, torch.Tensor)]
        if any(t.device.type == DEV for t in tensors):
            self.device_ops.append(
                (
                    str(func),
                    tuple(
                        (t.device.type, t.dtype, tuple(t.shape), t.stride())
                        for t in tensors
                    ),
                    tuple(
                        repr(a)
                        for a in flat
                        if not isinstance(a, (torch.Tensor, list, tuple))
                    ),
                )
            )
        else:
            self.host_ops += 1
        return out


@pytest.mark.parametrize("seed", range(6))
def test_device_op_stream_is_unchanged(seed):
    from sglang_tpu import host_upload

    rec_off, rec_on = _OpRecorder(), _OpRecorder()
    # Each arm starts with an empty device-scalar cache (its first uploads alike).
    with patch.object(host_upload, "_scalars", type(host_upload._scalars)()):
        _run(seed, on=False, census=rec_off)
    host_input_memo.reset()
    with patch.object(host_upload, "_scalars", type(host_upload._scalars)()):
        _run(seed, on=True, census=rec_on)
    assert rec_off.device_ops, "the census saw no device op"
    assert rec_on.device_ops == rec_off.device_ops
    assert rec_on.host_ops < rec_off.host_ops


def test_steady_cycle_host_op_count():
    """1-live steady decode (the c4 pacer): host ops per cycle off vs on."""
    counts = {}
    for on in (False, True):
        host_input_memo.reset()
        sched = _Sched(0)
        sched.admit(1)
        sched.reqs[0][2] = (0.6, 20, 0.95, 0.0)
        sched._recompose()
        worker = _Worker()
        rec = _OpRecorder()
        with _serving(on):
            for step in range(6):
                sched.accept()
                worker.pbs_plan = 1
                batch = sched.batch(worker)
                worker.log = []
                worker._draft_runner.attn_backend.log = worker.log
                ctx = rec if step >= 2 else contextlib.nullcontext()
                with ctx:
                    worker.forward_batch_generation(batch)
        counts[on] = rec.host_ops / 4
    # Steady 1-live: the filters (hit), two slot bounds, three KV-length answers
    # and the prefix lists collapse to one read plus one tensor per answer.
    assert counts[True] < counts[False] - 10, counts


# --- invalidation and mutation ---


def _verify_input(seq, *, pbs=None, slack=0, dtype=torch.int64):
    from sglang_tpu.experimental.speculative.spec_types import TpuSpecVerifyInput

    seq = torch.tensor(seq, dtype=dtype)
    pbs = pbs or max(seq.shape[0], 1)
    return TpuSpecVerifyInput(
        verify_cache_candidates=None,
        verify_cache_candidates_cpu=None,
        committed_lens=None,
        committed_lens_cpu=None,
        req_pool_indices=torch.zeros(pbs, dtype=torch.int64),
        req_pool_indices_cpu=torch.zeros(pbs, dtype=torch.int64),
        seq_lens_cpu=seq,
        host_len_slack=slack,
        future_indices=None,
    )


def _answers(vi, worker):
    kv, kv_sum = vi.kv_lens_after_rows(ROWS)
    pkv, pkv_sum = vi.padded_kv_lens_after_rows(ROWS - 1)
    return _snap((kv, kv_sum, pkv, pkv_sum, worker._slot_kv_len_bound(vi)))


def test_memo_answers_only_inside_its_step_and_for_its_input():
    worker = _Worker()
    vi, other = _verify_input([5, 9], pbs=4, slack=6), _verify_input([7], pbs=2)
    expect, expect_other = _answers(vi, worker), _answers(other, worker)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        assert _answers(vi, worker) == expect  # outside a step
        assert host_input_memo.stats()["served"] == 0
        with host_input_memo.step_scope(vi):
            assert _answers(vi, worker) == expect
            served = host_input_memo.stats()["served"]
            assert served == 3
            assert _answers(other, worker) == expect_other  # not its input
            assert host_input_memo.stats()["served"] == served
        assert _answers(vi, worker) == expect
        assert host_input_memo.stats()["served"] == served


def test_env_off_installs_nothing():
    worker = _Worker()
    vi = _verify_input([5, 9], pbs=4)
    calls = []
    info = SimpleNamespace(
        top_ks=torch.tensor([5]),
        top_ps=torch.tensor([1.0]),
        min_ps=torch.tensor([0.0]),
        vocab_size=VOCAB,
    )
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(False):
        with host_input_memo.step_scope(vi):
            assert host_input_memo._active.get() is None
            _answers(vi, worker)
        for _ in range(3):
            host_input_memo.sampled_row_filters(
                info, lambda i: calls.append(1) or _sampled_row_filters(i)
            )
    assert len(calls) == 3
    assert host_input_memo.stats() == dict.fromkeys(host_input_memo.stats(), 0)


def test_in_place_write_mid_step_drops_the_memo(caplog):
    worker = _Worker()
    vi = _verify_input([5, 9], pbs=4, slack=6)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            _answers(vi, worker)
            vi.seq_lens_cpu[1] = 100
            with caplog.at_level(logging.ERROR):
                got = _answers(vi, worker)
            assert host_input_memo._active.get() is None
    assert "stale" in caplog.text
    assert host_input_memo.stats()["stale"] == 1
    assert got == _answers(vi, worker)  # the off path on the written tensor
    assert got[1][4] == 100 + 2 * WINDOW


def test_answers_are_fresh_tensors():
    vi = _verify_input([5, 9], pbs=2)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            a, _ = vi.padded_kv_lens_after_rows(ROWS)
            b, _ = vi.padded_kv_lens_after_rows(ROWS)
            a.add_(7)  # a consumer writes its copy
            c, _ = vi.kv_lens_after_rows(ROWS)
    assert a.data_ptr() != b.data_ptr() != c.data_ptr()
    assert b.tolist() == c.tolist() == [11, 15]
    assert vi.seq_lens_cpu.tolist() == [5, 9]


def test_int32_lengths_and_exceptions_fall_back():
    worker = _Worker()
    vi = _verify_input([5, 9], pbs=4, dtype=torch.int32)
    expect = _answers(vi, worker)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            assert _answers(vi, worker) == expect
        assert host_input_memo.stats()["skip"] == 1
        assert host_input_memo.stats()["served"] == 0
        vi64 = _verify_input([5, 9], pbs=4)
        with pytest.raises(RuntimeError):
            with host_input_memo.step_scope(vi64):
                raise RuntimeError
        assert host_input_memo._active.get() is None


def test_idle_rank_lengths():
    worker = _Worker()
    vi = _verify_input([], pbs=4, slack=0)
    expect = _answers(vi, worker)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            assert _answers(vi, worker) == expect
    assert expect[1][2][-1] == [0, 0, 0, 0]


def _filter_info(**over):
    fields = dict(
        top_ks=torch.tensor([20, 1, 1, 1], dtype=torch.int32),
        top_ps=torch.tensor([1.0, 1.0, 1.0, 1.0]),
        min_ps=torch.tensor([0.0, 0.0, 0.0, 0.0]),
        vocab_size=VOCAB,
    )
    fields.update(over)
    return SimpleNamespace(**fields)


def test_filter_memo_invalidation():
    info = _filter_info()
    calls = []

    def compute(i):
        calls.append(1)
        return _sampled_row_filters(i)

    memo = host_input_memo.sampled_row_filters
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        first = memo(info, compute)
        assert first["target_candidates"] and not first["need_top_p"]
        first["need_top_p"] = True  # a caller editing its dict
        assert memo(info, compute) == _sampled_row_filters(info)
        assert len(calls) == 1
        info.top_ps[0] = 0.5  # in place
        assert memo(info, compute)["need_top_p"]
        assert len(calls) == 2
        info.top_ks = torch.tensor([200, 1, 1, 1], dtype=torch.int32)  # rebound
        assert not memo(info, compute)["target_candidates"]
        assert len(calls) == 3
        info.vocab_size = 100
        assert memo(info, compute) == _sampled_row_filters(info)
        assert len(calls) == 4
        dev = _filter_info(top_ks=torch.tensor([20, 1, 1, 1], device=DEV))
        for _ in range(2):  # device params bypass the memo
            with contextlib.suppress(Exception):
                memo(dev, compute)
        assert len(calls) == 6
        assert (
            host_input_memo._filter_entry[0][1] == 100
        )  # not replaced by dev (key[0] is compute)


def test_filter_memo_sees_numpy_writes():
    """A write through a NumPy view does not bump the tensor version; the
    value key still sees it."""
    info = _filter_info()
    memo = host_input_memo.sampled_row_filters
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        assert not memo(info, _sampled_row_filters)["need_top_p"]
        version = info.top_ps._version
        info.top_ps.numpy()[0] = 0.5
        assert info.top_ps._version == version
        assert memo(info, _sampled_row_filters)["need_top_p"]
        info.top_ks.numpy()[0] = 200
        assert memo(info, _sampled_row_filters) == _sampled_row_filters(info)
        assert not _sampled_row_filters(info)["target_candidates"]


def test_numpy_write_mid_step_drops_the_memo():
    worker = _Worker()
    vi = _verify_input([5, 9], pbs=4, slack=6)
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            _answers(vi, worker)
            vi.seq_lens_cpu.numpy()[1] = 100
            got = _answers(vi, worker)
    assert host_input_memo.stats()["stale"] == 1
    assert got == _answers(vi, worker)
    assert got[1][4] == 100 + 2 * WINDOW


def test_engagement_line(caplog):
    sched = _Sched(3)
    sched.admit(1)
    worker = _Worker()
    worker.pbs_plan = 1
    with _serving(True), caplog.at_level(logging.INFO):
        worker.forward_batch_generation(sched.batch(worker))
    assert "site=spec_host_input_memo used=True steps=1" in caplog.text


def test_metadata_swaps_mid_step_drop_the_memo():
    """resize_ / .data swaps keep the tensor identity; the memo must not answer."""
    worker = _Worker()
    for swap in ("resize", "dtype"):
        host_input_memo.reset()
        vi = _verify_input([] if swap == "resize" else [5, 9], pbs=4)
        with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
            with host_input_memo.step_scope(vi):
                _answers(vi, worker)
                if swap == "resize":
                    vi.seq_lens_cpu.resize_(0, 3)
                    got = vi.kv_lens_after_rows(ROWS)[0]
                    assert tuple(got.shape) == (0, 3)
                else:
                    vi.seq_lens_cpu.data = vi.seq_lens_cpu.data.to(torch.int32)
                    assert vi.kv_lens_after_rows(ROWS)[0].dtype == torch.int32
        assert host_input_memo.stats()["stale"] == 1, swap


def test_filter_key_includes_shapes():
    memo = host_input_memo.sampled_row_filters
    a = _filter_info(
        top_ks=torch.zeros((0,), dtype=torch.int32),
        top_ps=torch.zeros((0,)),
        min_ps=torch.zeros((0,)),
    )
    b = _filter_info(
        top_ks=torch.zeros((0, 2), dtype=torch.int32),
        top_ps=torch.zeros((0, 2)),
        min_ps=torch.zeros((0, 2)),
    )
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        memo(a, _sampled_row_filters)
        memo(b, _sampled_row_filters)
    assert host_input_memo.stats()["filter_miss"] == 2


def _plain_verify_input(lens):
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor(lens, dtype=torch.int64), host_len_slack=0
    )


def test_step_scopes_on_two_threads_never_share_a_memo():
    """The active memo is per execution context. A scope on
    another thread neither sees nor clobbers this thread's memo, and each exit
    restores exactly what its scope replaced, even when exits interleave."""
    import threading

    host_input_memo.reset()
    a, b = _plain_verify_input([3, 5]), _plain_verify_input([7])
    entered, release, seen = threading.Event(), threading.Event(), {}

    def other():
        with host_input_memo.step_scope(b):
            seen["b_own"] = host_input_memo.prefix_lens(b, 0)
            seen["b_sees_a"] = host_input_memo.prefix_lens(a, 0)
            entered.set()
            release.wait(5)
        seen["after"] = host_input_memo._active.get()

    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(a):
            t = threading.Thread(target=other)
            t.start()
            assert entered.wait(5)
            # The other thread's open scope doesn't replace this thread's memo.
            assert host_input_memo.prefix_lens(a, 1) == [4, 6]
            assert host_input_memo.prefix_lens(b, 0) is None
            release.set()
            t.join(5)
            # Its exit didn't remove this thread's memo either.
            assert host_input_memo.prefix_lens(a, 0) == [3, 5]
        assert host_input_memo._active.get() is None
    assert seen == {"b_own": [7], "b_sees_a": None, "after": None}


def test_nested_scope_exit_restores_the_outer_memo():
    host_input_memo.reset()
    outer, inner = _plain_verify_input([1]), _plain_verify_input([2])
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(outer):
            with host_input_memo.step_scope(inner):
                assert host_input_memo.prefix_lens(inner, 0) == [2]
                assert host_input_memo.prefix_lens(outer, 0) is None
            assert host_input_memo.prefix_lens(outer, 0) == [1]
        assert host_input_memo._active.get() is None


def test_filter_memo_is_keyed_on_the_compute_function():
    """Two different compute functions never share a filter entry."""
    host_input_memo.reset()
    info = SimpleNamespace(
        top_ks=torch.tensor([4]),
        top_ps=torch.tensor([0.9]),
        min_ps=torch.tensor([0.0]),
        vocab_size=100,
    )
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        assert host_input_memo.sampled_row_filters(info, lambda s: {"x": True}) == {
            "x": True
        }
        assert host_input_memo.sampled_row_filters(info, lambda s: {"x": False}) == {
            "x": False
        }


def test_sampled_row_filters_reads_only_the_memo_key_fields():
    """The filter memo is exact only while _sampled_row_filters reads
    nothing beyond top_ks / top_ps / min_ps / vocab_size. An object exposing only
    those fields must suffice (any other read raises AttributeError)."""
    from sglang_tpu.experimental.speculative.base_spec_worker import (
        _sampled_row_filters,
    )

    class _Only:
        __slots__ = ("top_ks", "top_ps", "min_ps", "vocab_size")

    info = _Only()
    info.top_ks = torch.tensor([1, 8, 200])
    info.top_ps = torch.tensor([1.0, 0.5, 1.0])
    info.min_ps = torch.tensor([0.0, 0.0, 0.1])
    info.vocab_size = 100
    got = _sampled_row_filters(info)
    assert set(got) == {"need_top_k", "need_top_p", "need_min_p", "target_candidates"}


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
