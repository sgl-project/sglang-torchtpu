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


def _with_load_hooks(eager, load_batch):
    """load_batch as serving registers it: the plugin's AFTER hook
    (hooks/experimental_spec.py, STEP_START_IN_DRAFT's attributes onto the copy)
    inside DSv4.1's AROUND hook (models/deepseek_v41/hooks.py: host mirror
    records, SGLANG_TPU_DSV41_DRAFT_FB_MEMO's copy), registered in that order."""
    from sglang_tpu.models.deepseek_v41.draft_step_start import carry_batch_attrs
    from sglang_tpu.models.deepseek_v41.hooks import (
        tpu_dsv41_carry_mirror_to_loaded_batch,
    )

    def after(runner, forward_batch, *args, **kwargs):
        result = load_batch(runner, forward_batch, *args, **kwargs)
        return carry_batch_attrs(result, runner, forward_batch, *args, **kwargs)

    def hooked(forward_batch, *args, **kwargs):
        return tpu_dsv41_carry_mirror_to_loaded_batch(
            after, eager, forward_batch, *args, **kwargs
        )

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
    eager.load_batch = _with_load_hooks(eager, EagerRunner.load_batch)
    runner.eager_runner = eager
    runner.prefill_cuda_graph_runner = eager

    # Filled as the scheduler allocates (_allocate); 0 where nothing is allocated.
    req_to_token = torch.zeros((POOL, MAX_CONTEXT), dtype=torch.int64)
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
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    return SimpleNamespace(
        runner=runner,
        model=model,
        backend=backend,
        policy=policy,
        # block_spec_worker._new_draft_fb_memo: None with the flag off.
        fb_memo=draft_fb_memo.new_memo(),
        page_base={slot: slot * MAX_CONTEXT for slot in range(POOL)},
        allocated={},
    )


def _script(steps=STEPS):
    """Live (slot, seq_len) per step: joins, leaves, re-admits on 12-, 24- and
    6-row draft buckets; slot 1 starts 6 tokens short of a FULL_PAGE_TOKENS
    boundary, so its draft rows straddle a page within the first steps
    (_page_crossings)."""
    live = {1: 250, 2: 900}
    plan = []
    for step in range(steps):
        if step == 20:
            live[3] = 120
        if step == 45:
            live.pop(2)
        if step == 70:
            live[2] = 4000  # re-admit on a freed slot
        if step == 82:
            live[3] = 500  # a new request on slot 3: same slots and bucket
        if step == 95:
            live.pop(1)
            live[4] = 60
        if step == 108:
            live.pop(2)
            live.pop(3)  # one request: the 6-row bucket
        if step == 120:
            live[1] = 300
        plan.append(sorted(live.items()))
        live = {s: n + 3 for s, n in live.items()}  # AL ~3.5: 3 tokens per cycle
    return plan


# Steps where a slot gets a new request (re-admit, re-owner, a join on a freed
# slot): the allocator gives it other pages, so its req_to_token row is rewritten.
_NEW_PAGES = {70: 2, 82: 3, 120: 1}


def _give_new_pages(chain, step):
    slot = _NEW_PAGES.get(step)
    if slot is not None:
        chain.page_base[slot] = (POOL + list(_NEW_PAGES).index(step)) * MAX_CONTEXT
        chain.allocated[slot] = 0
        chain.backend.req_to_token[slot].zero_()


def _allocate(chain, live):
    """KV slots up to each request's draft rows, allocated before the forward as
    the scheduler does: a page crossing writes a new page start into req_to_token."""
    req_to_token = chain.backend.req_to_token
    for slot, n in live:
        have, end = chain.allocated.get(slot, 0), n + WIDTH
        if end > have:
            base = chain.page_base[slot]
            req_to_token[slot, have:end] = torch.arange(base + have, base + end)
            chain.allocated[slot] = end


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


def _draft_step(
    chain, live, spec_info, *, carry=False, carry_memo=False, spans=None, offset=0
):
    """One draft call as block_spec_worker runs it: slot tables prepared first
    (slot_metadata.prepare), then forward_draft_rows. ``carry``: the
    STEP_START_IN_DRAFT form (placeholder inputs, a no-relay carry); ``carry_memo``:
    that carry as SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO builds it (step_carry)."""
    from sglang_tpu.models.deepseek_v41 import draft_step_start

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
    chain.step_tables = chain.backend._slot_tables
    if carry:
        inputs = _placeholders(pbs, width)
        build = draft_step_start.step_carry if carry_memo else _carry_tuple
        step_start_carry = build(None, None, "", _step_args(seq, slots, pbs))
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
            fb_memo=chain.fb_memo,
        )
    loaded = chain.model.calls[-1]
    chain.last_carry = step_start_carry
    return out, loaded


def _carry_tuple(relay_args, relay_key, shares, step_args):
    return (relay_args, relay_key, shares, step_args)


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


def _extra_attrs_digest(obj) -> dict:
    """The attributes besides the dataclass fields (the policy's real counts, the
    step-start carry, any memo leftover), by name."""
    fields = getattr(obj, "__dataclass_fields__", {})
    return {
        name: _digest(v)
        for name, v in sorted(vars(obj).items())
        if name not in fields and name != "spec_info"
    }


def _row_plan_state(chain, before: tuple) -> dict:
    """This step's row-plan memo outcome and the memo's keys in LRU order."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    s = ab._ROW_PLAN_MEMO_STATS
    now = (s["hit"], s["miss"], s["bypass"])
    memo = chain.backend.__dict__.get("_row_plan_memo") or {}
    return {
        "outcome": tuple(a - b for a, b in zip(now, before)),
        "keys": _digest([repr(k) for k in memo]),
    }


def _row_plan_counts() -> tuple:
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    s = ab._ROW_PLAN_MEMO_STATS
    return (s["hit"], s["miss"], s["bypass"])


def _carry_keys(chain, meta) -> dict:
    """The carried draft's specialization-key part, its static pytree context and
    the step-start key (block_spec_worker._carry_step_key), by value."""
    from sglang_tpu.experimental.speculative.block_spec_worker import _carry_step_key
    from sglang_tpu.models.deepseek_v41 import draft_step_start

    carry = getattr(meta, "step_start", None)
    if carry is None:
        return {}
    return {
        "carry_key": repr(draft_step_start.key(carry)),
        "carry_static": repr(carry.static()),
        "carry_step_key": repr(_carry_step_key(chain.last_carry)),
    }


def _record(chain, loaded, spec_info, row_plan_before: tuple) -> dict:
    meta = chain.backend.forward_metadata
    return {
        **_carry_keys(chain, meta),
        "batch": _fields_digest(loaded),
        "batch_extra": _extra_attrs_digest(loaded),
        "metadata": _fields_digest(meta),
        "metadata_extra": _extra_attrs_digest(meta),
        "carried": getattr(meta, "step_start", None) is not None,
        "padding_state": _digest(spec_info.padding_state),
        "kv_write": _digest(loaded.out_cache_loc),
        "row_plan": _row_plan_state(chain, row_plan_before),
    }


# The draft-path host switches of the AgentX DSpark recipes (deepseek_v41_flash_dspark.py);
# HOST_PAD_PREP is left out: it refuses layout 2 without the Engram device history.
_RECIPE_ENV = {
    "SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA": "1",
    "SGLANG_TPU_SPEC_DEVICE_ROWS": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
}


@contextlib.contextmanager
def _layout2_env(*, carry=False, compiled_rows=False, memo=False, carry_memo=False):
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
        env["SGLANG_TPU_DSV41_DRAFT_FB_MEMO"] = "1" if memo else "0"
        env["SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO"] = "1" if carry_memo else "0"
        stack.enter_context(patch.dict(os.environ, env))
        if carry or compiled_rows:
            stack.enter_context(
                patch.object(ab, "_compiled_rows_device", return_value=True)
            )
        yield stack


def _run(
    steps=STEPS,
    *,
    carry=False,
    compiled_rows=False,
    memo=False,
    carry_memo=False,
    spans=None,
    trace=None,
):
    """Per-step records of the script; ``trace`` gets each step's slot tables and
    draft_fb_memo hit count."""
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    records = []
    with _layout2_env(
        carry=carry, compiled_rows=compiled_rows, memo=memo, carry_memo=carry_memo
    ) as stack:
        chain = _chain(stack)
        if spans is not None:
            _time_chain(chain, spans, stack)
        spec_info = _SpecInfo()
        for step, live in enumerate(_script(steps)):
            _give_new_pages(chain, step)
            _allocate(chain, live)
            # Each forward must record its own padding, not inherit the last one.
            spec_info.padding_state = None
            before = _row_plan_counts()
            hits = draft_fb_memo.STATS["hit"]
            if spans is not None:
                spans.begin()
            with spans.span("draft step") if spans else contextlib.nullcontext():
                _, loaded = _draft_step(
                    chain,
                    live,
                    spec_info,
                    carry=carry,
                    carry_memo=carry_memo,
                    spans=spans,
                )
            if spans is not None:
                spans.end()
            records.append(_record(chain, loaded, spec_info, before))
            if trace is not None:
                trace.append((chain.step_tables, draft_fb_memo.STATS["hit"] - hits))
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


def _first_difference(a, b):
    return next(
        ((i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y),
        None if len(a) == len(b) else (min(len(a), len(b)), "length", "length"),
    )


def test_draft_fb_memo_matches_plain_chain():
    """SGLANG_TPU_DSV41_DRAFT_FB_MEMO=1 leaves every step's digests as the plain
    chain's in both draft arms: the loaded batch (fields and other attributes), the
    metadata, spec_info's padding record, the KV write indices and the row-plan
    memo's outcome and keys. With STEP_START_IN_DRAFT it serves exactly the steps
    whose bucket, slots and slot tables repeat the previous step's (joins, leaves,
    a re-admit, a slot re-owned in one bucket, 6/12/24-row buckets and page
    crossings rebuild); without the carry it never engages."""
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    stats = draft_fb_memo.STATS
    for carry in (False, True):
        plain = _run(carry=carry)
        stats.update(hit=0, miss=0, bypass=0, kept=0)
        trace: list = []
        memo = _run(carry=carry, memo=True, trace=trace)
        diff = _first_difference(plain, memo)
        assert diff is None, (carry, diff)
        if not carry:
            assert stats["hit"] == stats["miss"] == stats["kept"] == 0, stats
            continue
        slots = [tuple(s for s, _ in live) for live in _script()]
        served = [hit == 1 for _, hit in trace]
        for step in range(STEPS):
            repeats = step > 0 and (
                slots[step] == slots[step - 1] and trace[step][0] is trace[step - 1][0]
            )
            seen = any(
                slots[j] == slots[step] and trace[j][0] is trace[step][0]
                for j in range(step)
            )
            # Served only on the slots and slot tables of an earlier step, and
            # always when they repeat the previous step's.
            assert served[step] <= seen and repeats <= served[step], (step, stats)
        assert stats["kept"] == stats["miss"] == STEPS - sum(served), stats
        assert sum(served) >= STEPS * 3 // 4, stats


def test_step_start_carry_memo_matches_plain_chain():
    """SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO=1 (carries built by step_carry)
    leaves every step's digests as the plain chain's, with and without the draft
    ForwardBatch memo: the loaded batch, the metadata and its carry's tensors, the
    carry's static context, the draft specialization key's carry part and the
    step-start key (equal tuples), padding, KV writes and row-plan outcomes."""
    from sglang_tpu.models.deepseek_v41 import draft_step_start

    for memo in (False, True):
        plain = _run(carry=True, memo=memo)
        trace: list = []
        cached = _run(carry=True, memo=memo, carry_memo=True, trace=trace)
        diff = _first_difference(plain, cached)
        assert diff is None, (memo, diff)
        assert all("carry_key" in r for r in cached)
        assert len({r["carry_key"] for r in cached}) == len(BS_BUCKETS)
    # The memo's draft carries keep their key.
    with _layout2_env(carry=True, carry_memo=True) as stack:
        chain = _chain(stack)
        live = _script(1)[0]
        _allocate(chain, live)
        _draft_step(chain, live, _SpecInfo(), carry=True, carry_memo=True)
        carry = chain.backend.forward_metadata.step_start
        assert carry._rs_sig is not None
        assert draft_step_start.key(carry) is draft_step_start.key(carry)
        assert isinstance(chain.last_carry, draft_step_start.StepCarry)
        assert carry.step is chain.last_carry.base.step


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
        "flag-off, compiled rows op + DRAFT_FB_MEMO=1": {
            "compiled_rows": True,
            "memo": True,
        },
        "STEP_START_IN_DRAFT=1": {"carry": True},
        "STEP_START_IN_DRAFT=1 + DRAFT_FB_MEMO=1": {"carry": True, "memo": True},
    }
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    for arm, kw in arms.items():
        spans = _Spans()
        stats = ab._ROW_PLAN_MEMO_STATS
        stats.update(hit=0, miss=0, bypass=0)
        fb_stats = draft_fb_memo.STATS
        fb_stats.update(hit=0, miss=0, bypass=0, kept=0)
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
            f"{stats['hit']}/{stats['miss']}/{stats['bypass']}; draft_fb_memo "
            f"hit/miss/kept {fb_stats['hit']}/{fb_stats['miss']}/{fb_stats['kept']}"
        )
        print(f"{'span':32s} {'median_us':>10s} {'p90_us':>10s} {'mean_us':>10s}")
        for name, (med, p90, mean) in _summarize(steady, 0).items():
            print(f"{name:32s} {med:10.1f} {p90:10.1f} {mean:10.1f}")


if __name__ == "__main__":
    _bench(*(int(a) for a in sys.argv[1:]))
