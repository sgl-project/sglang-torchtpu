"""Block-spec extend host cuts (experimental/speculative/extend_host_cuts.py):

1. SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP: a mid-prompt chunk's sample runs only
   the draw, on zero probabilities. The seeded tests pin the generator: its state
   after every skipped sample, the final chunk's token and every later draw are
   bitwise the flag-off ones, and the compiled draw sees the same input form.
2. SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS: the draft-KV writer's host positions
   come from the target forward's uploaded host positions. Its inputs are bitwise
   and form-equal (dtype, shape, strides, offset, base) to flag off.

CPU only: uploads are mimicked as fresh copies (a TPU upload is a fresh buffer).
The TPU post-warm compile census is the serving gate."""

import contextlib
import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import compute_position_torch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context
from sglang_tpu import sampler as tpu_sampler
from sglang_tpu.compilation import host_input_mirror
from sglang_tpu.compilation.compiled_forward_shim import _pad_tensor
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
)
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import extend_host_cuts as ehc
from sglang_tpu.experimental.speculative.spec_utils import pad_rows, prompt_positions
from sglang_tpu.hooks import experimental_spec
from sglang_tpu.models.deepseek_v41 import attention_backend as ab
from sglang_tpu.models.deepseek_v41 import memory_pool as mp
from sglang_tpu.sampler import TpuSampler

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_VOCAB = 97
_ROWS = 4  # the extend batch bucket (prefill_max_requests)


@pytest.fixture(autouse=True)
def _clean():
    ehc.reset_for_tests()
    host_input_mirror.clear()
    ehc._ZERO_PROBS.clear()
    yield
    ehc.reset_for_tests()
    host_input_mirror.clear()


def _form(t: torch.Tensor):
    return (
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        t._base is None,
        t.is_contiguous(),
    )


# -----------------------------------------------------------------------------
# 1. Mid-prompt sample skip
# -----------------------------------------------------------------------------


def _req():
    return object()


def _batch(reqs, chunked, *, mode=ForwardMode.EXTEND, return_logprob=False):
    return SimpleNamespace(
        reqs=reqs,
        chunked_req=chunked,
        forward_mode=mode,
        return_logprob=return_logprob,
    )


def test_mid_prompt_predicate():
    a, b = _req(), _req()
    assert ehc.all_rows_mid_prompt(_batch([a], a))
    # The final chunk (chunked_req cleared), another request in the batch, a
    # different chunked request, a mixed batch or logprobs: the token is used.
    assert not ehc.all_rows_mid_prompt(_batch([a], None))
    assert not ehc.all_rows_mid_prompt(_batch([a, b], a))
    assert not ehc.all_rows_mid_prompt(_batch([b, a], a))
    assert not ehc.all_rows_mid_prompt(_batch([b], a))
    assert not ehc.all_rows_mid_prompt(_batch([], a))
    assert not ehc.all_rows_mid_prompt(_batch([a], a, mode=ForwardMode.MIXED))
    assert not ehc.all_rows_mid_prompt(_batch([a], a, return_logprob=True))


def test_mark_needs_the_flag():
    a = _req()
    with tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(False):
        with ehc.mid_prompt_extend(_batch([a], a)) as mark:
            assert mark is False and ehc._MID_PROMPT is False
    with tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(True):
        with ehc.mid_prompt_extend(_batch([a], a)) as mark:
            assert mark is True and ehc._MID_PROMPT is True
        assert ehc._MID_PROMPT is False
        with ehc.mid_prompt_extend(_batch([a], None)) as mark:
            assert mark is False


def _sampling_info(variant="temperature", rows=_ROWS):
    # AgentX samples at temperature 1.0 (no generation_config); greedy rows are
    # marked by the flags, as the launch-prep tests build them.
    greedy = variant == "greedy"
    any_greedy = greedy or variant == "mixed"
    temperatures = torch.full(
        (rows, 1), 0.7 if variant in ("low_temp", "mixed") else 1.0
    )
    if variant == "mixed":
        temperatures[0] = 1.0
    info = HostPaddedSamplingInfo(
        temperatures=temperatures,
        top_ps=torch.full((rows,), 0.9 if variant == "top_p" else 1.0),
        top_ks=torch.full(
            (rows,),
            {"top_k": 2, "top_p": _VOCAB}.get(variant, -1),
            dtype=torch.int32,
        ),
        min_ps=torch.zeros(rows),
        is_all_greedy=greedy,
        is_any_greedy=any_greedy,
        need_top_p_sampling=variant == "top_p",
        need_top_k_sampling=variant == "top_k",
        need_min_p_sampling=False,
        vocab_size=_VOCAB,
        device="cpu",
        host_pad_bs=lambda bs: bs,
        real_batch_size=rows,
        sampling_params_on_cpu=False,
    )
    if variant == "seeded":
        info.sampling_seed = torch.arange(rows, dtype=torch.int64)
    return info


@contextlib.contextmanager
def _sampler_env():
    with (
        get_context().override_server_args(sampling_backend="pytorch"),
        patch(
            "sglang.srt.layers.sampler.get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(device_group=None)),
        ),
    ):
        yield


def _runner():
    runner = SimpleNamespace(
        sampler=TpuSampler(),
        sampling_observer=None,
        watermark_state=None,
        uocr_greedy_graph=None,
        canary_manager=None,
        ngram_embedding_manager=SimpleNamespace(update_after_decode=lambda **k: None),
    )
    runner._preprocess_logits = types.MethodType(ModelRunner._preprocess_logits, runner)
    return runner


def _forward_batch(info, *, return_logprob=False):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        sampling_info=info,
        positions=torch.arange(_ROWS),
        seq_lens=torch.tensor([300]),
        seq_lens_cpu=torch.tensor([300]),
        ngram_embedding_info=None,
        return_logprob=return_logprob,
        top_logprobs_nums=None,
        token_ids_logprobs=None,
    )


class _DrawRecorder:
    """Stands in for the compiled draw (the warmed path serving takes): runs the
    same function and records each call's input form."""

    def __init__(self):
        self.forms = []

    def __call__(self, probs, _warmup_async=False):
        self.forms.append(_form(probs))
        return tpu_sampler._sample_exponential_race(probs)


class _FusedRecorder:
    """Stands in for the compiled fused temperature draw: runs the same function
    and records each call's logits form."""

    def __init__(self):
        self.forms = []

    def __call__(self, logits, temperatures, _warmup_async=False):
        self.forms.append(_form(logits))
        return tpu_sampler._temperature_race(logits, temperatures)


def _serve(
    chunks,
    *,
    skip,
    variant="temperature",
    compiled=False,
    decode_draws=4,
    fused=False,
    fused_forms=None,
):
    """A request prefilled in ``chunks`` (True = mid-prompt) and then decode
    draws on the default generator, from one seed. Returns per-step tokens, the
    generator state after every step and the compiled draw's input forms. With
    ``fused`` (SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW, its [rows, V] / [rows, 1]
    form warmed) every sample the skip does not take runs the fused temperature
    draw; ``fused_forms`` collects its calls."""
    logits_gen = torch.Generator().manual_seed(7)  # never the default generator
    recorder = _DrawRecorder()
    tokens, states = [], []
    req = _req()
    stack = contextlib.ExitStack()
    with stack:
        stack.enter_context(_sampler_env())
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(skip)
        )
        # Read once by TpuSampler.__init__ (_runner below).
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW.override(fused)
        )
        if fused:
            fkey = (
                torch.Size([_ROWS, _VOCAB]),
                torch.float32,
                torch.Size([_ROWS, 1]),
                torch.float32,
                torch.device("cpu"),
            )
            stack.enter_context(
                patch.object(tpu_sampler, "_warmed_temperature_draws", {fkey})
            )
            frec = _FusedRecorder()
            stack.enter_context(
                patch.object(tpu_sampler, "_compiled_temperature_race", frec)
            )
        if compiled:
            stack.enter_context(
                patch.object(tpu_sampler, "_compiled_sample_exponential_race", recorder)
            )
            key = (torch.Size([_ROWS, _VOCAB]), torch.float32, torch.device("cpu"))
            stack.enter_context(
                patch.object(tpu_sampler, "_warmed_sampling_draws", {key})
            )
        runner = _runner()
        torch.manual_seed(1234)
        for mid in chunks:
            logits = torch.randn(_ROWS, _VOCAB, generator=logits_gen) * 3
            out = LogitsProcessorOutput(
                next_token_logits=logits, hidden_states=torch.zeros(8, 2)
            )
            batch = _batch([req], req if mid else None)
            fb = _forward_batch(_sampling_info(variant))
            with ehc.mid_prompt_extend(batch):
                ids = experimental_spec.sample_host_padded_grammar(
                    ModelRunner.sample, runner, out, fb
                )
            tokens.append(ids)
            states.append(torch.get_rng_state())
        if fused and fused_forms is not None:
            fused_forms.extend(frec.forms)
        for _ in range(decode_draws):
            probs = torch.softmax(torch.randn(_ROWS, _VOCAB, generator=logits_gen), -1)
            tokens.append(tpu_sampler.sample_exponential_race(probs))
            tokens.append(torch.rand(3))
            states.append(torch.get_rng_state())
    return tokens, states, recorder.forms


_PROMPTS = [
    [True, True, True, False],  # a long prompt: three mid chunks, then the last
    [False],  # a one-chunk prompt: nothing to skip
    [True, False, True, True, False],  # two requests back to back on the rank
]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("chunks", _PROMPTS)
@pytest.mark.parametrize("variant", ["temperature", "low_temp"])
def test_rng_stream_is_unchanged_by_the_skip(chunks, compiled, variant):
    """Seeded: every generator state after each sample, every final-chunk token
    and every later draw (decode draws, any generator consumer) are bitwise the
    flag-off ones; a skipped chunk's token is the placeholder 0 (int64, [rows])."""
    on_tokens, on_states, on_forms = _serve(
        chunks, skip=True, variant=variant, compiled=compiled
    )
    off_tokens, off_states, off_forms = _serve(
        chunks, skip=False, variant=variant, compiled=compiled
    )
    assert len(on_states) == len(off_states)
    for a, b in zip(on_states, off_states):
        assert torch.equal(a, b)
    for i, (a, b) in enumerate(zip(on_tokens, off_tokens)):
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
        if i < len(chunks) and chunks[i]:
            assert torch.equal(a, torch.zeros(_ROWS, dtype=torch.int64))
        else:
            assert torch.equal(a, b), i
    # The draw serving takes (compiled, warmed) is called once per sample in both
    # arms with the same input form, so the same program and generator advance.
    if compiled:
        assert on_forms == off_forms
        assert len(on_forms) == len(chunks) + 4
    # Every sample advanced the generator (the comparison is not vacuous).
    for prev, cur in zip([None] + off_states, off_states):
        assert prev is None or not torch.equal(prev, cur)
    # Only the flag-on arm skips, once per mid-prompt chunk.
    assert ehc.STATS["mid_prompt_sample_skip"] == sum(chunks)


_PROMPTS_NEXT = _PROMPTS + [
    # a long prompt, then the NEXT request's one-chunk prompt on the same rank
    [True, True, False, False],
]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("chunks", _PROMPTS_NEXT)
@pytest.mark.parametrize("variant", ["temperature", "low_temp"])
def test_rng_stream_is_unchanged_by_the_skip_with_fused_draw(chunks, compiled, variant):
    """MID_PROMPT_SAMPLE_SKIP with SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW on (the
    c128 restore combination): the skip still draws once on zeros through the
    plain race, every other extend sample (each final chunk, the next request)
    runs the fused softmax + race. Seeded: every generator state, every final-
    chunk / next-request token and every later draw are bitwise skip off's, and
    also bitwise the fused-off stream (the fused draw advances the generator
    exactly as sampler_softmax + race does)."""
    on_ff, off_ff = [], []
    on_tokens, on_states, _ = _serve(
        chunks,
        skip=True,
        variant=variant,
        compiled=compiled,
        fused=True,
        fused_forms=on_ff,
    )
    off_tokens, off_states, _ = _serve(
        chunks,
        skip=False,
        variant=variant,
        compiled=compiled,
        fused=True,
        fused_forms=off_ff,
    )
    plain_tokens, plain_states, _ = _serve(
        chunks, skip=False, variant=variant, compiled=compiled, fused=False
    )
    # The fused draw is engaged: once per non-skipped sample in each arm.
    assert len(on_ff) == len(chunks) - sum(chunks)
    assert len(off_ff) == len(chunks)
    assert len(on_states) == len(off_states) == len(plain_states)
    for a, b, c in zip(on_states, off_states, plain_states):
        assert torch.equal(a, b) and torch.equal(b, c)
    for i, (a, b, c) in enumerate(zip(on_tokens, off_tokens, plain_tokens)):
        assert a.dtype == b.dtype == c.dtype and a.shape == b.shape == c.shape
        assert torch.equal(b, c), i
        if i < len(chunks) and chunks[i]:
            assert torch.equal(a, torch.zeros(_ROWS, dtype=torch.int64))
        else:
            assert torch.equal(a, b), i
    for prev, cur in zip([None] + off_states, off_states):
        assert prev is None or not torch.equal(prev, cur)


def test_rng_proof_detects_a_skip_without_the_draw():
    """Mutation check of the proof above: a skip that returns zeros without the
    draw shifts the final chunk's token and every later draw."""
    chunks = [True, True, False]
    off_tokens, off_states, _ = _serve(chunks, skip=False)
    with patch.object(
        ehc,
        "_generator_draw",
        lambda probs: torch.zeros(probs.shape[0], dtype=torch.int32),
    ):
        on_tokens, on_states, _ = _serve(chunks, skip=True)
    assert all(not torch.equal(a, b) for a, b in zip(on_states, off_states))
    # The final chunk's token and the decode draws after it.
    later = list(zip(on_tokens[2:], off_tokens[2:]))
    assert sum(not torch.equal(a, b) for a, b in later) >= len(later) - 1


def test_skip_engages_and_logs_once(caplog):
    caplog.set_level(logging.INFO, logger=ehc.logger.name)
    _serve([True, True, False], skip=True)
    assert ehc.STATS["mid_prompt_sample_skip"] == 2
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.name == ehc.logger.name and "site=mid_prompt_sample_skip" in r.getMessage()
    ]
    assert lines == ["[dsv41] site=mid_prompt_sample_skip used=True count=1"]


def test_flag_off_never_engages():
    _serve([True, True, False], skip=False)
    assert ehc.STATS["mid_prompt_sample_skip"] == 0
    assert ehc.STATS["mid_prompt_sample_refused"] == 0


@pytest.mark.parametrize("variant", ["greedy", "mixed", "top_k"])
def test_samples_with_other_generator_use_are_not_skipped(variant):
    """Greedy rows, filters and seeds sample (and use the generator) differently:
    the mark is ignored and the sample is the flag-off one."""
    chunks = [True, True, False]
    on_tokens, on_states, _ = _serve(chunks, skip=True, variant=variant)
    off_tokens, off_states, _ = _serve(chunks, skip=False, variant=variant)
    for a, b in zip(on_tokens + on_states, off_tokens + off_states):
        assert torch.equal(a, b)
    assert ehc.STATS["mid_prompt_sample_skip"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "logprob",
        "tp_draw",
        "pending",
        "draft",
        "observer",
        "live_rows",
        "deferring",
        # Seeded sampling (torch.compile'd on CPU, so only its admission here).
        "seeded",
    ],
)
def test_refusals(case):
    a = _req()
    info = _sampling_info("seeded" if case == "seeded" else "temperature")
    rows = _ROWS - 1 if case == "live_rows" else _ROWS
    out = LogitsProcessorOutput(next_token_logits=torch.randn(rows, _VOCAB))
    fb = _forward_batch(info, return_logprob=case == "logprob")
    stack = contextlib.ExitStack()
    with stack:
        stack.enter_context(_sampler_env())
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(True)
        )
        runner = _runner()
        if case == "tp_draw":
            stack.enter_context(tpu_sampler.tp_deterministic_draws(0, 3))
        if case == "pending":
            stack.enter_context(
                patch("sglang_tpu.fused_eager.pending", lambda tensors: list(tensors))
            )
        if case == "draft":
            runner.is_draft_worker = True
        if case == "observer":
            runner.sampling_observer = object()
        if case == "deferring":
            stack.enter_context(patch.object(ehc, "_per_op_eager", lambda: False))
        stack.enter_context(ehc.mid_prompt_extend(_batch([a], a)))
        assert ehc.maybe_skip_mid_prompt_sample(runner, out, fb) is None
    assert ehc.STATS["mid_prompt_sample_refused"] == 1


def test_skip_keeps_collectives_and_the_cut_tail_launch():
    """The skip calls the sampler's token sync (the collectives every rank enters)
    and, under the launch-prep cut, launches the forward's tail first as the plain
    sample does."""
    a = _req()
    out = LogitsProcessorOutput(
        next_token_logits=torch.randn(_ROWS, _VOCAB), hidden_states=torch.zeros(4, 2)
    )
    fb = _forward_batch(_sampling_info())
    synced, launched = [], []
    with (
        _sampler_env(),
        tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(True),
        patch.object(tpu_sampler, "_extend_sample_cut", True),
        patch("sglang_tpu.fused_eager.submit_pending", lambda t: launched.append(t)),
    ):
        runner = _runner()
        runner.sampler._sync_token_ids_across_tp = lambda ids, info: synced.append(ids)
        with ehc.mid_prompt_extend(_batch([a], a)):
            ids = ehc.maybe_skip_mid_prompt_sample(runner, out, fb)
    assert ids is not None and len(synced) == 1 and synced[0] is ids
    assert launched == [(out.hidden_states,)]


def test_spec_worker_marks_only_the_target_forward():
    """TpuBlockSpecWorker.extend marks its target forward (the sample inside it)
    and nothing after it; the result's tokens flow on as usual."""
    seen = []
    req = _req()
    batch = SimpleNamespace(
        reqs=[req],
        chunked_req=req,
        forward_mode=ForwardMode.EXTEND,
        return_logprob=False,
        seq_lens=torch.tensor([10]),
        req_pool_indices=torch.tensor([1]),
    )
    worker = object.__new__(bsw.TpuBlockSpecWorker)
    worker.device = "cpu"
    worker._relay_pad = False
    worker._dp_attention = False
    worker._tp_sync = SimpleNamespace(sync=lambda site, t: t)

    def forward(batch, **kw):
        seen.append(ehc._MID_PROMPT)
        return GenerationBatchResult(
            logits_output=SimpleNamespace(
                hidden_states=torch.zeros(8, 2), hidden_states_token_indices=None
            ),
            next_token_ids=torch.zeros(_ROWS, dtype=torch.int64),
        )

    worker._target_worker = SimpleNamespace(forward_batch_generation=forward)

    def write(batch, hidden):
        seen.append(ehc._MID_PROMPT)
        return torch.zeros(1)

    worker._write_extend_draft_kv = write
    worker._extend_result = lambda batch, result, tail, **kw: result
    with tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(True):
        bsw.TpuBlockSpecWorker.extend(worker, batch, pp_proxy_tensors=None)
        batch.chunked_req = None
        bsw.TpuBlockSpecWorker.extend(worker, batch, pp_proxy_tensors=None)
    assert seen == [True, False, False, False]


# -----------------------------------------------------------------------------
# 2 / 3. The target forward's positions for the draft-KV write
# -----------------------------------------------------------------------------


class _ForwardBatch(SimpleNamespace):
    """A weak-referenceable batch (host_input_mirror keys its record by weakref)."""


def _fresh(t: torch.Tensor) -> torch.Tensor:
    """A TPU upload: a fresh buffer."""
    return t.clone()


def _target_forward(prefix, extend, bucket, *, pad_b=_ROWS, folded=None):
    """What the target forward does with its positions: init_new's
    compute_position, the policy's zero pad to the token bucket, the upload with
    its host mirror, then the DSV4.1 metadata build reads them (_extend_positions)."""
    fprefix, fextend = folded or (prefix, extend)
    positions, _ = compute_position_torch(
        torch.tensor(fprefix, dtype=torch.int32),
        torch.tensor(fextend, dtype=torch.int32),
    )
    host = _pad_tensor(positions, bucket)
    fb = _ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        positions=_fresh(host),
        extend_prefix_lens_cpu=list(fprefix) + [0] * (pad_b - len(fprefix)),
        extend_seq_lens_cpu=list(fextend) + [0] * (pad_b - len(fextend)),
    )
    host_input_mirror.record_upload(fb, "positions", host, fb.positions)
    got = ab._extend_positions(fb, bucket)
    assert torch.equal(got, host)
    return fb


class _Writer:
    def __init__(self):
        self.calls = []

    def write_draft_kv(self, *, target_hidden, positions, cache_loc):
        self.calls.append((positions, cache_loc))
        return torch.zeros(1)

    def draft_context(self):
        return contextlib.nullcontext()


class _Ring:
    swa_ring_rows = mp.DSV41TPUTokenToKVPool.swa_ring_rows

    def set_swa_valid_from(self, *a):
        raise AssertionError("no reset in these batches")


class _NoPdWorker(bsw.TpuBlockSpecWorker):
    ships_pd_hidden = False


def _writer_worker(*, ring, replay):
    worker = object.__new__(_NoPdWorker)
    worker.device = "cpu"
    writer = _Writer()
    writer.swa_ring_pool = _Ring() if ring else None
    writer.full_to_swa = None
    worker._block_draft_worker = writer
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(decoder_replay=replay)
        )
    )
    return worker, writer


def _extend_batch(prefix, extend):
    n = sum(extend)
    return SimpleNamespace(
        reqs=[object() for _ in prefix],
        prefix_lens=list(prefix),
        extend_lens=list(extend),
        out_cache_loc=torch.arange(1000, 1000 + n, dtype=torch.int64),
        req_pool_indices_cpu=torch.arange(1, len(prefix) + 1, dtype=torch.int64),
        encoder_swa_reset=None,
        forward_mode=ForwardMode.EXTEND,
    )


class _Uploads:
    """Records every host->device copy (.to(device)) as a fresh buffer."""

    def __init__(self):
        self.forms = []

    def __enter__(self):
        original = torch.Tensor.to
        forms = self.forms

        def to(t, *args, **kwargs):
            if (
                args
                and args[0] == "cpu"
                and t.device.type == "cpu"
                and not kwargs.get("dtype")
            ):
                forms.append(_form(t))
                return t.clone()
            return original(t, *args, **kwargs)

        self._patch = patch.object(torch.Tensor, "to", to)
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        return self._patch.__exit__(*exc)


def _write(prefix, extend, bucket, *, host, ring, replay, folded=None):
    worker, writer = _writer_worker(ring=ring, replay=replay)
    batch = _extend_batch(prefix, extend)
    stack = contextlib.ExitStack()
    with stack:
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS.override(host)
        )
        if replay:
            stack.enter_context(
                patch(
                    "sglang_tpu.models.deepseek_v41.decoder_replay.scheduled_decoder_plan",
                    lambda batch, folds: SimpleNamespace(
                        replay_starts=[p + 7 for p in batch.prefix_lens]
                    ),
                )
            )
        ehc.begin_extend_positions()
        fb = _target_forward(prefix, extend, bucket, folded=folded)
        hidden = torch.zeros(bucket, 3)
        with _Uploads() as uploads:
            _NoPdWorker._write_extend_draft_kv(worker, batch, hidden)
    ((positions, cache_loc),) = writer.calls
    return positions, cache_loc, uploads.forms, fb


_SHAPES = [
    ([77000], [1024], 1024),
    ([77000], [1000], 1024),
    ([0], [512], 512),
    ([77000, 3000, 120000], [512, 256, 200], 1024),
    ([5, 77000, 255, 1 << 19], [256, 256, 256, 256], 1024),
    ([140000], [2048], 2048),
    ([131072], [1], 512),
]


@pytest.mark.parametrize("ring,replay", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("prefix,extend,bucket", _SHAPES)
def test_writer_inputs_are_bitwise_and_form_equal(prefix, extend, bucket, ring, replay):
    off = _write(prefix, extend, bucket, host=False, ring=ring, replay=replay)
    on = _write(prefix, extend, bucket, host=True, ring=ring, replay=replay)
    for a, b in zip(on[:2], off[:2]):
        assert torch.equal(a, b)
        assert _form(a) == _form(b)
    assert torch.equal(
        off[0],
        pad_rows(prompt_positions(prefix_lens=prefix, extend_lens=extend), bucket),
    )
    # Upload census: the same host->device copies.
    assert on[2] == off[2]
    assert ehc.STATS["shared_extend_positions"] == 1


def test_folded_replay_and_stale_records_fall_back():
    prefix, extend = [77000], [1024]
    # An encoder-SWA fold: the forward extended from the replay start.
    off = _write(prefix, extend, 2048, host=False, ring=True, replay=False)
    on = _write(
        prefix,
        extend,
        2048,
        host=True,
        ring=True,
        replay=False,
        folded=([76800], [1224]),
    )
    for a, b in zip(on[:3], off[:3]):
        assert a == b if isinstance(a, list) else torch.equal(a, b)
    assert ehc.STATS["shared_extend_positions"] == 0
    assert ehc.STATS["positions_record_missing"] == 1


def test_record_rules():
    with tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS.override(True):
        batch = _extend_batch([10, 20], [3, 4])
        # Not asked for: a forward outside an extend offers nothing.
        _target_forward([10, 20], [3, 4], 512)
        assert ehc.take_extend_positions(batch, 512, "cpu") is None
        # Asked for, taken once.
        ehc.begin_extend_positions()
        fb = _target_forward([10, 20], [3, 4], 512)
        record = ehc.take_extend_positions(batch, 512, "cpu")
        assert record.device is fb.positions and record.host.shape == (512,)
        assert ehc.take_extend_positions(batch, 512, "cpu") is None
        # Another batch, another bucket, a non-zero pad request, another device.
        for args in [
            (_extend_batch([10, 20], [3, 5]), 512, "cpu"),
            (_extend_batch([10], [3]), 512, "cpu"),
            (batch, 1024, "cpu"),
            (batch, 512, "meta"),
        ]:
            ehc.begin_extend_positions()
            _target_forward([10, 20], [3, 4], 512)
            assert ehc.take_extend_positions(*args) is None
        # A begun extend clears an earlier forward's record.
        ehc.begin_extend_positions()
        _target_forward([10, 20], [3, 4], 512)
        ehc.begin_extend_positions()
        assert ehc.take_extend_positions(batch, 512, "cpu") is None
        # Explicit spec positions are not prefix + arange: never recorded.
        ehc.begin_extend_positions()
        fb = _ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            positions=torch.zeros(512, dtype=torch.int64),
            extend_prefix_lens_cpu=[10, 20, 0, 0],
            extend_seq_lens_cpu=[3, 4, 0, 0],
            spec_info=SimpleNamespace(positions=torch.zeros(512, dtype=torch.int64)),
        )
        ehc.offer_extend_positions(fb, torch.zeros(512, dtype=torch.int64))
        assert ehc.take_extend_positions(batch, 512, "cpu") is None
        # A view (not a fresh upload) is never recorded.
        ehc.begin_extend_positions()
        fb = _ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            positions=torch.zeros(1024, dtype=torch.int64)[:512],
            extend_prefix_lens_cpu=[10, 20, 0, 0],
            extend_seq_lens_cpu=[3, 4, 0, 0],
        )
        ehc.offer_extend_positions(fb, torch.zeros(512, dtype=torch.int64))
        assert ehc.take_extend_positions(batch, 512, "cpu") is None
    # Both flags off: the forward is not even asked.
    ehc.begin_extend_positions()
    _target_forward([10, 20], [3, 4], 512)
    assert ehc._RECORD is None


def test_window_closes_without_an_offer_and_on_a_raise():
    """The capture window is the target forward only: a forward that offers
    nothing (no host mirror) leaves it closed, so a later EXTEND forward's offer
    is ignored; a forward that offers and then raises drops its record."""
    batch = _extend_batch([10, 20], [3, 4])
    with tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS.override(True):
        with ehc.extend_positions_window():
            assert ehc._RECORDING is True  # no offer reached (host_copy None)
        assert ehc._RECORDING is False
        _target_forward([10, 20], [3, 4], 512)  # outside the window
        assert ehc._RECORD is None
        assert ehc.take_extend_positions(batch, 512, "cpu") is None

        with pytest.raises(RuntimeError, match="boom"):
            with ehc.extend_positions_window():
                _target_forward([10, 20], [3, 4], 512)
                assert ehc._RECORD is not None
                raise RuntimeError("boom")
        assert ehc._RECORD is None and ehc._RECORDING is False


def test_spec_worker_closes_the_window_when_the_forward_raises():
    worker = object.__new__(bsw.TpuBlockSpecWorker)
    worker.device = "cpu"

    def forward(batch, **kw):
        assert ehc._RECORDING is True
        raise RuntimeError("forward failed")

    worker._target_worker = SimpleNamespace(forward_batch_generation=forward)
    req = _req()
    batch = _batch([req], req)
    with (
        tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS.override(True),
        tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.override(True),
    ):
        with pytest.raises(RuntimeError, match="forward failed"):
            bsw.TpuBlockSpecWorker.extend(worker, batch, pp_proxy_tensors=None)
    assert ehc._RECORDING is False and ehc._RECORD is None
    assert ehc._MID_PROMPT is False


def test_zero_probs_buffer_is_never_written_by_the_draw():
    """The cached zero buffer stays zero and keeps its version across draws."""
    with _sampler_env():
        logits = torch.randn(_ROWS, _VOCAB)
        zeros = ehc._zero_probs(logits)
        version = zeros._version
        for _ in range(3):
            ehc._generator_draw(zeros)
        assert ehc._zero_probs(logits) is zeros
        assert zeros._version == version and not zeros.any()


def test_idle_rank_write_is_unchanged():
    """A DP rank without prompts keeps its zero rows (no record is read)."""
    for host in [False, True]:
        worker, writer = _writer_worker(ring=True, replay=False)
        worker._target_worker.model_runner.compile_policy = object.__new__(
            bsw.DecoderTpuCompilePolicy
        )
        worker._target_worker.model_runner.compile_policy.live_cache_loc_dtype = (
            lambda: torch.int32
        )
        batch = SimpleNamespace(reqs=[], forward_mode=ForwardMode.EXTEND)
        with tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS.override(host):
            ehc.begin_extend_positions()
            _NoPdWorker._write_extend_draft_kv(worker, batch, torch.zeros(512, 3))
        assert ehc._RECORD is None and ehc._RECORDING is False
        ((positions, cache_loc),) = writer.calls
        assert torch.equal(positions, torch.zeros(512, dtype=torch.int64))
        assert cache_loc.dtype == torch.int32
    assert ehc.STATS["positions_record_missing"] == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
