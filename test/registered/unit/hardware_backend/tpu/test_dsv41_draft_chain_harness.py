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

import contextlib
import hashlib
import time
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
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
    """Live (slot, seq_len) per step: joins, leaves, re-admits, a page crossing."""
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


def _padded_bs(bs):
    return next(b for b in BS_BUCKETS if b >= bs)


def _draft_step(chain, live, spec_info, offset=0, width=WIDTH):
    slots = [s for s, _ in live]
    seq = [n for _, n in live]
    bs, pbs = len(live), _padded_bs(len(live))
    pad = pbs - bs
    verify_input = _VerifyInput(seq, slots, pbs)
    pos = torch.tensor(
        [n + offset + i for n in seq for i in range(width)] + [0] * (pad * width),
        dtype=torch.int64,
    )
    req_to_token = chain.backend.req_to_token
    locs = torch.cat(
        [req_to_token[s, n + offset : n + offset + width] for s, n in live]
        + [torch.zeros(pad * width, dtype=torch.int64)]
    )
    inputs = DraftBlockInputs(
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
    )
    loaded = chain.model.calls[-1]
    return out, loaded


def _record(chain, loaded, spec_info) -> dict:
    meta = chain.backend.forward_metadata
    return {
        "batch": _fields_digest(loaded),
        "metadata": _fields_digest(meta),
        "padding_state": _digest(spec_info.padding_state),
        "kv_write": _digest(loaded.out_cache_loc),
    }


@contextlib.contextmanager
def _layout2_env():
    """Layout 2 c4: TP8 attention, attention DP 1, EP4, page size 1."""
    from unittest.mock import patch

    from sglang.srt.runtime_context import get_context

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
        yield stack


def _run(steps=STEPS, *, timings=None):
    records = []
    with _layout2_env() as stack:
        chain = _chain(stack)
        spec_info = _SpecInfo()
        for live in _script(steps):
            t0 = time.perf_counter_ns()
            _, loaded = _draft_step(chain, live, spec_info)
            if timings is not None:
                timings.append(time.perf_counter_ns() - t0)
            records.append(_record(chain, loaded, spec_info))
    return records


def test_draft_chain_digests_are_deterministic_over_steady_decode():
    """Two runs of the real chain record identical per-step digests: the baseline
    a draft ForwardBatch / metadata memo must reproduce bitwise."""
    a, b = _run(), _run()
    assert len(a) == STEPS
    assert a == b
    # The script changes the batch: joins, leaves and re-admits move the digests.
    assert len({r["kv_write"] for r in a}) == STEPS
