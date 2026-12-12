# SPDX-License-Identifier: Apache-2.0
"""CPU harness for the DSpark draft call's host chain (layout 2 c4, no DP attention).

Drives the real forward_draft_rows -> ModelRunner.forward / _forward_raw ->
EagerRunner._execute_extend -> DeepseekV4DecoderTpuCompilePolicy.prepare_forward_batch
-> DSV41TPUAttnBackend.init_forward_metadata. Only the model's forward is stubbed
(deterministic logits of the right shape). Records a per-step digest of the
loaded ForwardBatch, the forward metadata, spec_info.padding_state and the draft
KV write indices, so a later draft ForwardBatch / metadata memo can be compared
bitwise against the plain path.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils import _pytree as pytree

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.compilation import slot_metadata
from sglang_tpu.experimental.speculative import draft_forward
from sglang_tpu.experimental.speculative.spec_types import DraftBlockInputs

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BLOCK = 5  # DSpark block size
WIDTH = BLOCK + 1  # verify rows per request
POOL = 9
MAX_CONTEXT = 1 << 14
BS_BUCKETS = (1, 2, 4)
VOCAB = 64
STEPS = 128
# 2 * verify_window_rows past the longest committed length (_slot_kv_len_bound).
KV_LEN_BOUND_PAD = 2 * WIDTH


class _VerifyInput:
    """The verify input fields forward_draft_rows reads."""

    def __init__(self, seq_lens, slots, padded_bs):
        self.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        self.req_pool_indices_cpu = torch.tensor(
            list(slots) + [0] * (padded_bs - len(slots)), dtype=torch.int64
        )

    def padded_kv_lens_after_rows(self, num_rows):
        kv = self.seq_lens_cpu + num_rows
        pad = self.req_pool_indices_cpu.shape[0] - kv.shape[0]
        return torch.cat([kv, torch.zeros(pad, dtype=torch.int64)]), int(kv.sum())


class _SpecInfo:
    """DFlashVerifyInput's fields the prep and metadata read."""

    def __init__(self):
        self.draft_token_num = WIDTH
        self.num_tokens_per_req = WIDTH
        self.padding_state = None
        self.hidden_states = None

    def record_padding(self, **kwargs):
        self.padding_state = tuple(sorted(kwargs.items()))


class _DraftModel(torch.nn.Module):
    """The draft's forward, stubbed: logits from (token, position)."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.shared_experts_config = SharedExpertsConfig()

    def forward(self, input_ids, positions, forward_batch, **kwargs):
        self.calls.append(forward_batch)
        rows = input_ids.shape[0]
        logits = (
            (input_ids[:, None].float() * 3 + positions[:, None].float())
            + torch.arange(VOCAB, dtype=torch.float32)[None, :]
        ) % 17.0
        return LogitsProcessorOutput(next_token_logits=logits.reshape(rows, VOCAB))


def _digest(value) -> str:
    h = hashlib.sha1()

    def feed(v):
        if isinstance(v, torch.Tensor):
            h.update(f"T{tuple(v.shape)}{v.dtype}".encode())
            if v.device.type != "meta":
                h.update(v.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy())
        elif isinstance(v, (list, tuple)):
            h.update(f"L{len(v)}".encode())
            for x in v:
                feed(x)
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode())
                feed(v[k])
        elif type(v) in pytree.SUPPORTED_NODES:
            leaves, spec = pytree.tree_flatten(v)
            h.update(type(v).__name__.encode())
            feed(leaves)
        else:
            h.update(repr(v).encode())

    feed(value)
    return h.hexdigest()[:16]


def _fields_digest(obj) -> dict:
    names = (
        obj.__dataclass_fields__ if hasattr(obj, "__dataclass_fields__") else vars(obj)
    )
    out = {}
    for name in names:
        v = getattr(obj, name, None)
        if callable(v) and not isinstance(v, torch.Tensor):
            continue
        if name in ("spec_info", "tpu_step_start"):
            continue
        out[name] = _digest(v)
    return out


class _Spans:
    """Inclusive host ns per span per step (perf_counter_ns around the real calls)."""

    def __init__(self):
        self.steps = []
        self.cur = None

    def begin(self):
        self.cur = collections.Counter()

    def end(self):
        self.steps.append(self.cur)
        self.cur = None

    @contextlib.contextmanager
    def span(self, name):
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            if self.cur is not None:
                self.cur[name] += time.perf_counter_ns() - t0

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            with self.span(name):
                return fn(*args, **kwargs)

        return timed


def _time_chain(chain, spans, stack):
    """Wrap the chain's calls (A-461's py-spy spans) in spans."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    runner, eager, backend, model = (
        chain.runner,
        chain.runner.eager_runner,
        chain.backend,
        chain.model,
    )
    runner.forward = spans.wrap("ModelRunner.forward", runner.forward)
    eager.execute = spans.wrap("EagerRunner.execute", eager.execute)
    eager.load_batch = spans.wrap("load_batch", eager.load_batch)
    model.prepare_forward_batch = spans.wrap(
        "prepare_forward_batch", model.prepare_forward_batch
    )
    backend.init_forward_metadata = spans.wrap(
        "init_forward_metadata", backend.init_forward_metadata
    )
    stack.enter_context(
        patch.object(
            ab,
            "_cached_slot_tables",
            spans.wrap("_cached_slot_tables", ab._cached_slot_tables),
        )
    )
    model.forward = spans.wrap("model.forward (stub)", model.forward)


def _with_carry_hook(eager, load_batch):
    """load_batch with the plugin's AFTER hook (hooks/experimental_spec.py), which
    copies STEP_START_IN_DRAFT's attributes onto the loaded batch."""
    from sglang_tpu.models.deepseek_v41.draft_step_start import carry_batch_attrs

    def hooked(forward_batch, *args, **kwargs):
        result = load_batch(eager, forward_batch, *args, **kwargs)
        return carry_batch_attrs(result, eager, forward_batch, *args, **kwargs)

    return hooked


def _chain(stack):
    """The real runner chain around the stubbed draft model."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp
    from sglang_tpu.compilation.bucketer import Bucketer

    model = _DraftModel()
    runner = object.__new__(ModelRunner)
    runner.__dict__.update(
        device="cpu",
        model=model,
        is_draft_worker=True,
        forward_pass_id=0,
        req_to_token_pool=SimpleNamespace(holds_state_slots=False),
        token_to_kv_pool_allocator=None,
        msprobe_debugger=None,
        canary_manager=None,
        enable_elastic_ep=False,
        decode_cuda_graph_runner=None,
        lora_manager=None,
        hisparse_coordinator=None,
        uocr_greedy_graph=None,
        support_pp=False,
        is_generation=True,
        eplb_manager=None,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        pp_group=SimpleNamespace(is_last_rank=True),
        device_timer=None,
    )
    eager = object.__new__(EagerRunner)
    eager.model_runner = runner
    eager._eager_registry = None
    eager.load_batch = _with_carry_hook(eager, EagerRunner.load_batch)
    runner.eager_runner = eager
    runner.prefill_cuda_graph_runner = eager

    req_to_token = torch.arange(POOL * MAX_CONTEXT, dtype=torch.int64).reshape(
        POOL, MAX_CONTEXT
    )
    backend = object.__new__(ab.DSV41TPUAttnBackend)
    torch.nn.Module.__init__(backend) if isinstance(backend, torch.nn.Module) else None
    backend.__dict__.update(
        model_runner=runner,
        device=torch.device("cpu"),
        req_to_token=req_to_token,
        token_to_kv_pool=SimpleNamespace(
            full_to_swa_index_mapping=None, swa_valid_from=None, request_window=None
        ),
        request_window=None,
        max_context_len=MAX_CONTEXT,
        page_size=ab.FULL_PAGE_TOKENS,
        forward_metadata=None,
        _slot_tables=None,
        _idle_metadata_inputs={},
        is_dspark_draft=True,
        low_ratios=(),
        decoder_low_ratios=(),
        gather_groups={},
        last_candidate_consumer={},
        decoder_replay=False,
        _attn_tp8=True,
    )
    runner.attn_backend = backend
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            vision_n_layers=0,
            vocab_size=VOCAB,
            image_token_id=None,
            engram_pad_token_id=0,
            hidden_size=8,
        ),
        use_engram=False,
        model_is_mrope=False,
        vocab_size=VOCAB,
    )
    runner.dtype = torch.bfloat16
    policy = cp.DeepseekV4DecoderTpuCompilePolicy(
        model_runner=runner,
        t_bucketer=Bucketer(
            name="Token", buckets=[b * WIDTH for b in BS_BUCKETS] + [64]
        ),
        b_bucketer=Bucketer(name="Bs", buckets=list(BS_BUCKETS)),
        owner=model,
        tracer="direct",
    )
    policy.extend_bs = BS_BUCKETS[-1]
    model.prepare_forward_batch = policy.prepare_forward_batch
    runner.compile_policy = policy
    return SimpleNamespace(runner=runner, model=model, backend=backend, policy=policy)


def _script(steps=STEPS):
    """Live (slot, seq_len) per step: joins, leaves, re-admits; slot 1 starts 6
    tokens short of a FULL_PAGE_TOKENS boundary, so its draft rows straddle a page
    within the first steps (_page_crossings)."""
    live = {1: 250, 2: 900}
    plan = []
    for step in range(steps):
        if step == 20:
            live[3] = 120
        if step == 45:
            live.pop(2)
        if step == 70:
            live[2] = 4000  # re-admit on a freed slot
        if step == 95:
            live.pop(1)
            live[4] = 60
        plan.append(sorted(live.items()))
        live = {s: n + 3 for s, n in live.items()}  # AL ~3.5: 3 tokens per cycle
    return plan


def _page_crossings(plan, page):
    """(step, slot) where a request's draft rows [n, n + WIDTH) straddle a page."""
    return [
        (step, slot)
        for step, live in enumerate(plan)
        for slot, n in live
        if n // page != (n + WIDTH - 1) // page
    ]


def _padded_bs(bs):
    return next(b for b in BS_BUCKETS if b >= bs)


def _draft_step(chain, live, spec_info, *, carry=False, spans=None, offset=0):
    """One draft call as block_spec_worker runs it: slot tables prepared first
    (slot_metadata.prepare), then forward_draft_rows. ``carry``: the
    STEP_START_IN_DRAFT form (placeholder inputs, a no-relay carry)."""
    width = WIDTH
    slots = [s for s, _ in live]
    seq = [n for _, n in live]
    bs, pbs = len(live), _padded_bs(len(live))
    pad = pbs - bs
    verify_input = _VerifyInput(seq, slots, pbs)
    span = spans.span if spans is not None else (lambda _: contextlib.nullcontext())
    with span("slot_metadata.prepare"):
        slot_metadata.prepare(
            chain.backend,
            verify_input.req_pool_indices_cpu,
            kv_len_bound=max(seq) + KV_LEN_BOUND_PAD,
        )
    if carry:
        inputs = _placeholders(pbs, width)
        step_start_carry = (None, None, "", _step_args(seq, slots, pbs))
    else:
        inputs = _real_inputs(chain, live, pad, offset, width)
        step_start_carry = None
    with span("forward_draft_rows"):
        out = draft_forward.forward_draft_rows(
            draft_runner=chain.runner,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            inputs=inputs,
            req_pool_indices=verify_input.req_pool_indices_cpu.clone(),
            verify_input=verify_input,
            offset=offset,
            width=width,
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            step_start_carry=step_start_carry,
        )
    loaded = chain.model.calls[-1]
    return out, loaded


def _real_inputs(chain, live, pad, offset, width):
    seq = [n for _, n in live]
    bs = len(live)
    pos = torch.tensor(
        [n + offset + i for n in seq for i in range(width)] + [0] * (pad * width),
        dtype=torch.int64,
    )
    req_to_token = chain.backend.req_to_token
    locs = torch.cat(
        [req_to_token[s, n + offset : n + offset + width] for s, n in live]
        + [torch.zeros(pad * width, dtype=torch.int64)]
    )
    return DraftBlockInputs(
        input_ids=(pos % VOCAB),
        positions=pos,
        cache_locs=locs,
        seq_lens=torch.tensor(
            [n + offset + width for n in seq] + [0] * pad, dtype=torch.int64
        ),
        extend_prefix_lens=torch.tensor(
            [n + offset for n in seq] + [0] * pad, dtype=torch.int32
        ),
        extend_seq_lens=torch.tensor([width] * bs + [0] * pad, dtype=torch.int32),
    )


_PLACEHOLDERS: dict = {}


def _placeholders(pbs, width):
    """Zeros of the step-start op's draft input forms, one set per bucket
    (block_spec_worker._draft_block_placeholders)."""
    inputs = _PLACEHOLDERS.get((pbs, width))
    if inputs is None:
        rows = pbs * width
        inputs = _PLACEHOLDERS[(pbs, width)] = DraftBlockInputs(
            input_ids=torch.zeros(rows, dtype=torch.int64),
            positions=torch.zeros(rows, dtype=torch.int64),
            cache_locs=torch.zeros(rows, dtype=torch.int64),
            seq_lens=torch.zeros(pbs, dtype=torch.int64),
            extend_prefix_lens=torch.zeros(pbs, dtype=torch.int32),
            extend_seq_lens=torch.zeros(pbs, dtype=torch.int32),
        )
    return inputs


def _step_args(seq, slots, pbs):
    """Stand-ins for the step-start op's arguments: the backend only carries them
    (StepStartCarry); the draft program, stubbed here, reads them."""
    pad = pbs - len(seq)
    return (
        torch.tensor(list(seq) + [0] * pad, dtype=torch.int64),
        torch.tensor(list(slots) + [0] * pad, dtype=torch.int64),
        torch.tensor([1] * len(seq) + [0] * pad, dtype=torch.bool),
    )


def _record(chain, loaded, spec_info) -> dict:
    meta = chain.backend.forward_metadata
    return {
        "batch": _fields_digest(loaded),
        "metadata": _fields_digest(meta),
        "carried": getattr(meta, "step_start", None) is not None,
        "padding_state": _digest(spec_info.padding_state),
        "kv_write": _digest(loaded.out_cache_loc),
    }


# The draft-path host switches of the AgentX DSpark recipes (deepseek_v41_flash_dspark.py);
# HOST_PAD_PREP is left out: it refuses layout 2 without the Engram device history.
_RECIPE_ENV = {
    "SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA": "1",
    "SGLANG_TPU_SPEC_DEVICE_ROWS": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
}


@contextlib.contextmanager
def _layout2_env(*, carry=False, compiled_rows=False):
    """Layout 2 c4: TP8 attention, attention DP 1, EP4, page size 1. ``carry``:
    SGLANG_TPU_DSV41_STEP_START_IN_DRAFT=1, which reaches the backend's deferred
    rows only on the compiled rows path, so that path is on (as on TPU with the
    direct tracer: _compiled_rows_device)."""
    from sglang.srt.runtime_context import get_context
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    with contextlib.ExitStack() as stack:
        override = get_context().override_server_args(
            tp_size=8, dp_size=1, attn_dp_size=1, ep_size=4, page_size=1
        )
        override.install()
        stack.callback(override.restore)
        for target in (
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
            "sglang_tpu.experimental.speculative.draft_forward.is_dp_attention_enabled",
        ):
            stack.enter_context(patch(target, return_value=False))
        env = dict(_RECIPE_ENV)
        if carry:
            env["SGLANG_TPU_DSV41_STEP_START_IN_DRAFT"] = "1"
        stack.enter_context(patch.dict(os.environ, env))
        if carry or compiled_rows:
            stack.enter_context(
                patch.object(ab, "_compiled_rows_device", return_value=True)
            )
        yield stack


def _run(steps=STEPS, *, carry=False, compiled_rows=False, spans=None):
    records = []
    with _layout2_env(carry=carry, compiled_rows=compiled_rows) as stack:
        chain = _chain(stack)
        if spans is not None:
            _time_chain(chain, spans, stack)
        spec_info = _SpecInfo()
        for live in _script(steps):
            if spans is not None:
                spans.begin()
            with spans.span("draft step") if spans else contextlib.nullcontext():
                _, loaded = _draft_step(
                    chain, live, spec_info, carry=carry, spans=spans
                )
            if spans is not None:
                spans.end()
            records.append(_record(chain, loaded, spec_info))
    return records


def test_draft_chain_digests_are_deterministic_over_steady_decode():
    """Two runs of the real chain record identical per-step digests: the baseline
    a draft ForwardBatch / metadata memo must reproduce bitwise."""
    from sglang_tpu.models.deepseek_v41.memory_pool import FULL_PAGE_TOKENS

    a, b = _run(), _run()
    assert len(a) == STEPS
    assert a == b
    # The script changes the batch: joins, leaves and re-admits move the digests.
    assert len({r["kv_write"] for r in a}) == STEPS
    assert not any(r["carried"] for r in a)
    assert _page_crossings(_script(), FULL_PAGE_TOKENS)


def test_step_start_in_draft_chain_carries_and_is_deterministic():
    """STEP_START_IN_DRAFT=1: every draft forward's metadata carries the step start
    (row fields deferred to the draft program), with identical digests over two runs."""
    a, b = _run(carry=True), _run(carry=True)
    assert len(a) == STEPS
    assert a == b
    assert all(r["carried"] for r in a)


def _summarize(spans, skip):
    """Median / p90 us per span over the steps after ``skip``."""
    steady = spans.steps[skip:]
    names = sorted({k for c in steady for k in c})
    out = {}
    for name in names:
        us = sorted(c[name] / 1e3 for c in steady)
        out[name] = (
            statistics.median(us),
            us[int(0.9 * (len(us) - 1))],
            statistics.mean(us),
        )
    return out


def _bench(repeats=5, steps=STEPS, skip=16):
    """CPU per-span host timing of the draft call, per arm (python this_file.py)."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    arms = {
        "flag-off (traced rows on CPU)": {},
        "flag-off, compiled rows op": {"compiled_rows": True},
        "STEP_START_IN_DRAFT=1": {"carry": True},
    }
    for arm, kw in arms.items():
        spans = _Spans()
        stats = ab._ROW_PLAN_MEMO_STATS
        stats.update(hit=0, miss=0, bypass=0)
        try:
            for _ in range(repeats):
                _run(steps, spans=spans, **kw)
        except Exception as e:  # noqa: BLE001 - report the arm, keep the others
            print(f"== {arm}: FAILED {type(e).__name__}: {str(e)[:300]}")
            continue
        per_run = len(spans.steps) // repeats
        steady = _Spans()
        steady.steps = [c for i, c in enumerate(spans.steps) if i % per_run >= skip]
        print(
            f"== {arm}: {repeats} runs x {per_run} steps, first {skip} per run "
            f"skipped; row-plan memo hit/miss/bypass "
            f"{stats['hit']}/{stats['miss']}/{stats['bypass']}"
        )
        print(f"{'span':32s} {'median_us':>10s} {'p90_us':>10s} {'mean_us':>10s}")
        for name, (med, p90, mean) in _summarize(steady, 0).items():
            print(f"{name:32s} {med:10.1f} {p90:10.1f} {mean:10.1f}")


if __name__ == "__main__":
    _bench(*(int(a) for a in sys.argv[1:]))
