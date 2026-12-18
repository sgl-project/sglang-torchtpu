# SPDX-License-Identifier: Apache-2.0
"""CPU harness for the target verify's host chain (layout 2 c4, no DP attention).

Drives the real TpuSpecWorker._verify_forward_batch (ForwardBatch.init_new,
set_bucket_dp_metadata, set_live_verify_rows; SGLANG_TPU_DSV41_VERIFY_FB_MEMO)
-> ModelRunner.forward -> EagerRunner._execute_extend
(load_batch with the serving hooks) -> DeepseekV4DecoderTpuCompilePolicy
.prepare_forward_batch (the shim's padding, _upload_host_padded_inputs,
cut_launch_prep) -> DSV41TPUAttnBackend.init_forward_metadata over scripted spec
cycles: one request, a second joining (6 -> 12 rows), one finishing, and a
prefill in between. Only the target model's forward is stubbed. Each verify
records every input the verify program would receive (the loaded batch's fields
and the forward metadata, each tensor by dtype, shape and bytes), so a later
verify ForwardBatch / prepare / metadata memo can be compared bitwise against
the plain path.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils import _pytree as pytree

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_native_mlp_sync_cache as NM  # noqa: E402

from sglang.srt.configs.shared_experts import SharedExpertsConfig  # noqa: E402
from sglang.srt.layers.logits_processor import LogitsProcessorOutput  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from sglang.srt.model_executor.runner.eager_runner import EagerRunner  # noqa: E402
from sglang.srt.speculative.dflash_info import DFlashVerifyInput  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang_tpu.compilation import slot_metadata  # noqa: E402
from sglang_tpu.experimental.sampling.sampling_batch_info import (  # noqa: E402
    HostPaddedSamplingInfo,
)
from sglang_tpu.experimental.speculative.base_spec_worker import (  # noqa: E402
    TpuSpecWorker,
)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BLOCK = 5  # DSpark block size
WIDTH = BLOCK + 1  # verify rows per request
POOL = 9
MAX_CONTEXT = 1 << 14
BS_BUCKETS = (1, 2, 4)
VOCAB = 64
HIDDEN = 8
# 2 * verify_window_rows past the longest committed length (_slot_kv_len_bound).
KV_LEN_BOUND_PAD = 2 * WIDTH


class _TargetModel(torch.nn.Module):
    """The target's forward, stubbed: records what the program would receive."""

    def __init__(self, backend_ref):
        super().__init__()
        self.calls = []
        self.backend_ref = backend_ref
        self.shared_experts_config = SharedExpertsConfig()
        self.vision = None

    def forward(self, input_ids, positions, forward_batch, **kwargs):
        self.calls.append(
            (input_ids, positions, forward_batch, self.backend_ref().forward_metadata)
        )
        rows = input_ids.shape[0]
        logits = (
            (input_ids[:, None].float() * 3 + positions[:, None].float())
            + torch.arange(VOCAB, dtype=torch.float32)[None, :]
        ) % 17.0
        return LogitsProcessorOutput(
            next_token_logits=logits,
            hidden_states=torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
        )


def _leaf(v):
    """A program input as (dtype, shape, bytes digest); other leaves by repr."""
    if isinstance(v, torch.Tensor):
        h = hashlib.sha1()
        if v.device.type != "meta":
            h.update(v.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy())
        return ("T", str(v.dtype), tuple(v.shape), v.device.type, h.hexdigest()[:16])
    if isinstance(v, (int, float, bool, str, type(None))):
        return ("V", repr(v))
    return ("O", type(v).__name__, repr(v)[:200])


def _flatten(obj, prefix: str, out: dict, depth: int = 0) -> None:
    """Every tensor and scalar reachable from ``obj`` by field name (dataclass
    fields, then other attributes), flattened to ``prefix.name[i]`` keys."""
    if depth > 4:
        out[prefix] = ("O", type(obj).__name__, "depth")
        return
    if isinstance(obj, (torch.Tensor, int, float, bool, str, type(None))):
        out[prefix] = _leaf(obj)
    elif isinstance(obj, (list, tuple)):
        out[prefix + "#len"] = ("V", len(obj))
        for i, x in enumerate(obj):
            _flatten(x, f"{prefix}[{i}]", out, depth + 1)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            _flatten(obj[k], f"{prefix}[{k!r}]", out, depth + 1)
    elif type(obj) in pytree.SUPPORTED_NODES:
        leaves, _ = pytree.tree_flatten(obj)
        _flatten(list(leaves), prefix + f"<{type(obj).__name__}>", out, depth + 1)
    elif hasattr(obj, "__dict__") or hasattr(obj, "__dataclass_fields__"):
        names = list(getattr(obj, "__dataclass_fields__", {}))
        names += [n for n in vars(obj) if n not in names] if hasattr(obj, "__dict__") else []
        for name in names:
            v = getattr(obj, name, None)
            if callable(v) and not isinstance(v, torch.Tensor):
                continue
            if isinstance(v, torch.nn.Module):
                continue
            _flatten(v, f"{prefix}.{name}", out, depth + 1)
    else:
        out[prefix] = _leaf(obj)


# Host-side objects the program does not receive: the runner chain, sampling and
# the scheduler's request objects (identity, not values).
_SKIP_BATCH = ("spec_info", "sampling_info", "tpu_step_start", "reqs", "req_to_token_pool",
               "token_to_kv_pool", "attn_backend", "mm_inputs", "lora_ids")


def _record(call) -> dict:
    """The verify program's inputs: the flattened args (tokens, positions), every
    field of the loaded batch and of the forward metadata."""
    input_ids, positions, fb, meta = call
    out: dict = {}
    _flatten(input_ids, "arg.input_ids", out)
    _flatten(positions, "arg.positions", out)
    batch = {}
    names = list(getattr(fb, "__dataclass_fields__", {})) + [
        n for n in vars(fb) if n not in getattr(fb, "__dataclass_fields__", {})
    ]
    for name in names:
        if name in _SKIP_BATCH:
            continue
        v = getattr(fb, name, None)
        if callable(v) and not isinstance(v, torch.Tensor):
            continue
        batch[name] = v
    _flatten(batch, "batch", out)
    _flatten(meta, "meta", out)
    spec = fb.spec_info
    _flatten(getattr(spec, "padding_state", None), "spec.padding", out)
    return out


def _with_load_hooks(eager, load_batch):
    """load_batch as serving registers it (see test_dsv41_draft_chain_harness)."""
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
    """The real target runner chain around the stubbed target model."""
    from sglang_tpu.compilation.bucketer import Bucketer
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp

    holder = {}
    model = _TargetModel(lambda: holder["backend"])
    runner = object.__new__(ModelRunner)
    runner.__dict__.update(
        device="cpu",
        model=model,
        is_draft_worker=False,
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
        ngram_embedding_manager=SimpleNamespace(enabled=False),
        server_args=SimpleNamespace(enable_prefill_weight_versions=False),
    )
    eager = object.__new__(EagerRunner)
    eager.model_runner = runner
    eager._eager_registry = None
    eager.load_batch = _with_load_hooks(eager, EagerRunner.load_batch)
    runner.eager_runner = eager
    runner.prefill_cuda_graph_runner = eager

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
        is_dspark_draft=False,
        low_ratios=(),
        decoder_low_ratios=(),
        gather_groups={},
        last_candidate_consumer={},
        decoder_replay=False,
        _attn_tp8=True,
    )
    holder["backend"] = backend
    runner.attn_backend = backend
    # The KV id plan binding needs a real pool's id spaces; stood in as in
    # test_compiled_forward_shim (no program input comes from it at page size 1).
    runner.runner_ids = SimpleNamespace(
        own_plan=lambda _: SimpleNamespace(bind=lambda *_, **__: None)
    )
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            vision_n_layers=0,
            vocab_size=VOCAB,
            image_token_id=None,
            engram_pad_token_id=0,
            hidden_size=HIDDEN,
            num_hidden_layers=40,
        ),
        use_engram=False,
        model_is_mrope=False,
        requires_mm_token_modalities=False,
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
    # SGLANG_TPU_DSV41_LAUNCH_PREP_CUT as __init__ reads it: the env refusals need
    # the served DP8 / TP8 deployment, which this CPU chain only stands in for.
    policy._launch_prep_cut = True
    uploads, cuts = [], []
    upload_field = policy._upload_field
    cut_launch_prep = policy.cut_launch_prep

    def spy_upload(forward_batch, name, value):
        uploads.append(name)
        return upload_field(forward_batch, name, value)

    def spy_cut(forward_batch):
        cuts.append(forward_batch)
        return cut_launch_prep(forward_batch)

    policy._upload_field = spy_upload
    policy.cut_launch_prep = spy_cut
    model.prepare_forward_batch = policy.prepare_forward_batch
    runner.compile_policy = policy
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=runner),
        num_verify_rows=WIDTH,
        _b_bucketer=lambda: SimpleNamespace(buckets=list(BS_BUCKETS)),
    )
    worker._prepare_verify_forward_batch = (
        lambda batch, spec: TpuSpecWorker._prepare_verify_forward_batch(
            worker, batch, spec
        )
    )
    return SimpleNamespace(
        runner=runner,
        model=model,
        backend=backend,
        policy=policy,
        worker=worker,
        page_base={slot: slot * MAX_CONTEXT for slot in range(POOL)},
        allocated={},
        uploads=uploads,
        cuts=cuts,
        memo=None,
    )


def _script():
    """Per cycle: ("verify", [(slot, committed len), ...]) or ("prefill", slot, len).
    One request for 8 cycles, a second joins (prefill, then 12 rows), one finishes
    (6 rows again)."""
    plan = []
    live = {1: 250}
    for cycle in range(24):
        if cycle == 8:
            plan.append(("prefill", 2, 900))
            live[2] = 900
        if cycle == 17:
            live.pop(1)
        plan.append(("verify", sorted(live.items())))
        live = {s: n + 3 for s, n in live.items()}  # AL ~3.5: 3 tokens per cycle
    return plan


def _padded_bs(bs):
    return next(b for b in BS_BUCKETS if b >= bs)


def _allocate(chain, live):
    """KV slots up to each request's verify rows, allocated before the forward."""
    req_to_token = chain.backend.req_to_token
    for slot, n in live:
        have, end = chain.allocated.get(slot, 0), n + WIDTH
        if end > have:
            base = chain.page_base[slot]
            req_to_token[slot, have:end] = torch.arange(base + have, base + end)
            chain.allocated[slot] = end


def _verify_view(chain, live, *, stale_seq_lens=None):
    """The bucket-padded ScheduleBatch view _build_verify_batch hands
    _prepare_verify_forward_batch, and the verify input; ``stale_seq_lens``
    replaces the device seq_lens (the negative check)."""
    bs, pbs = len(live), _padded_bs(len(live))
    pad = pbs - bs
    slots = [s for s, _ in live] + [0] * pad
    seq = [n for _, n in live] + [0] * pad
    req_to_token = chain.backend.req_to_token
    locs = torch.cat(
        [req_to_token[s, n : n + WIDTH] for s, n in live]
        + [torch.zeros(pad * WIDTH, dtype=torch.int64)]
    )
    seq_lens = torch.tensor(seq, dtype=torch.int64)
    if stale_seq_lens is not None:
        seq_lens = stale_seq_lens
    positions = (torch.arange(WIDTH)[None, :] + torch.tensor(seq)[:, None]).reshape(-1)
    tokens = (positions * 7 + 3) % VOCAB
    batch = NM._schedule_batch(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=torch.tensor(seq, dtype=torch.int64),
        seq_lens_sum=int(sum(seq)),
        out_cache_loc=locs,
        reqs=[],
        global_num_tokens=None,
        global_num_tokens_for_logprob=None,
    )
    # _bucket_view's host slots.
    batch.req_pool_indices_cpu = torch.tensor(slots, dtype=torch.int64)
    # Every batch the TPU spec worker serves is HOST_PADDED: the prep uploads the
    # host fields at the bucket (_upload_host_padded_inputs).
    batch.sampling_info = object.__new__(HostPaddedSamplingInfo)
    spec = DFlashVerifyInput(
        draft_token=tokens,
        positions=positions,
        draft_token_num=WIDTH,
        custom_mask=None,
        capture_hidden_mode=CaptureHiddenMode.FULL,
    )
    return batch, spec, torch.tensor(slots, dtype=torch.int64), seq


def _verify(chain, live, *, stale_seq_lens=None):
    """One target verify: slot tables, the verify build, then the forward."""
    batch, spec, slots, seq = _verify_view(chain, live, stale_seq_lens=stale_seq_lens)
    slot_metadata.prepare(
        chain.backend, slots, kv_len_bound=max(seq) + KV_LEN_BOUND_PAD
    )
    fb = TpuSpecWorker._verify_forward_batch(
        chain.worker,
        batch,
        spec,
        live_bs=len(live),
        rows_in_trace=False,
        memo=chain.memo,
    )
    chain.runner.forward(fb)
    return batch


def _prefill(chain, slot, n):
    """A prefill between verifies: the chain's state it touches (KV slots, slot
    tables) moves; it is not recorded."""
    _allocate(chain, [(slot, n)])


@contextlib.contextmanager
def _layout2_env():
    """Layout 2 c4: TP8 attention, attention DP 1, EP4, page size 1."""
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
            "sglang_tpu.models.deepseek_v41.verify_fb_memo.is_dp_attention_enabled",
        ):
            stack.enter_context(patch(target, return_value=False))
        fbi = "sglang.srt.model_executor.forward_batch_info."
        # No pinned allocator on a CPU host; init_new takes its TPU branches.
        stack.enter_context(patch(fbi + "_is_cpu", True))
        stack.enter_context(patch(fbi + "_is_tpu", True))
        stack.enter_context(patch(fbi + "mambaish_config", lambda config: None))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA": "1",
                    "SGLANG_TPU_SPEC_DEVICE_ROWS": "1",
                },
            )
        )
        yield stack


def _run(*, stale_at=None, stats=None, memo=False, serving=False):
    """Per-verify records of the script; ``stale_at``: the verify index that
    reuses the previous verify's seq_lens (a deliberately stale field);
    ``stats`` receives the prep's uploads and launch-prep cuts per verify;
    ``memo``: SGLANG_TPU_DSV41_VERIFY_FB_MEMO's memo; ``serving``: _serving_path."""
    from sglang_tpu.models.deepseek_v41 import verify_fb_memo

    records, prev_seq_lens, i = [], None, 0
    with _layout2_env() as stack:
        chain = _chain(stack)
        if serving:
            _serving_path(chain, stack)
        if memo:
            verify_fb_memo.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
            chain.memo = verify_fb_memo.new_memo(log_interval=8)
        for item in _script():
            if item[0] == "prefill":
                _prefill(chain, item[1], item[2])
                continue
            live = item[1]
            _allocate(chain, live)
            stale = prev_seq_lens if i == stale_at else None
            batch = _verify(chain, live, stale_seq_lens=stale)
            prev_seq_lens = batch.seq_lens
            records.append(_record(chain.model.calls[-1]))
            if stats is not None:
                stats.setdefault("uploads", []).append(sorted(chain.uploads))
                stats.setdefault("cuts", []).append(len(chain.cuts))
            chain.uploads.clear()
            chain.cuts.clear()
            i += 1
    return records


_SERVING_ENV = {
    "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
    "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": "1",
    "SGLANG_TPU_DSV41_PACKED_METADATA": "1",
    "SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS": "1",
    "SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES": "1",
}


def _serving_path(chain, stack):
    """The c4 verify's serving path on this CPU chain (A-748): the compiled row
    path, as on TPU with the direct tracer, and the per-step inputs already on the
    device (the draft and step-start programs made them), so the prep uploads
    none of them and keeps no host copy."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    stack.enter_context(
        patch.object(ab, "_compiled_rows_device", new=lambda forward_batch: True)
    )
    stack.enter_context(patch.dict(os.environ, _SERVING_ENV))

    def on_device(forward_batch, name, value):
        chain.uploads.append(name)

    chain.policy._upload_field = on_device


def _verify_rows():
    return [len(item[1]) * WIDTH for item in _script() if item[0] == "verify"]


def _first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            keys = sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))
            return i, keys
    return None if len(a) == len(b) else (min(len(a), len(b)), ["length"])


def test_verify_chain_records_are_deterministic():
    """Two runs of the real verify chain record identical program inputs at every
    verify: the baseline a verify ForwardBatch / prepare / metadata memo must
    reproduce bitwise. The script reaches the 6- and 12-row buckets, and every
    verify's inputs differ from the previous one's (per-step values move)."""
    stats = {}
    a, b = _run(stats=stats), _run()
    assert _first_difference(a, b) is None
    # HOST_PADDED: the prep uploads the verify's host fields, and the launch-prep
    # cut runs, at every verify.
    assert stats["uploads"] == [
        ["input_ids", "out_cache_loc", "positions", "req_pool_indices", "seq_lens"]
    ] * len(a)
    assert stats["cuts"] == [1] * len(a)
    assert len(a) == len(_verify_rows()) == 24
    assert set(_verify_rows()) == {WIDTH, 2 * WIDTH}
    rows = [r["arg.input_ids"][2] for r in a]
    assert rows == [(n,) for n in _verify_rows()]
    assert all(x != y for x, y in zip(a, a[1:]))
    # The forward metadata is part of the record, not only the batch.
    assert sum(k.startswith("meta.") for k in a[0]) > 10


def test_verify_chain_detects_a_stale_seq_lens():
    """A verify that reuses the previous verify's seq_lens (a memo hit that forgot
    to refresh it) is caught at that verify and nowhere else."""
    plain = _run()
    for stale_at in (3, 12):
        stale = _run(stale_at=stale_at)
        diff = _first_difference(plain, stale)
        assert diff is not None and diff[0] == stale_at, diff
        assert "batch['seq_lens']" in diff[1], diff
        assert _first_difference(plain[stale_at + 1 :], stale[stale_at + 1 :]) is None


def _memo_check(*, serving):
    """Plain and SGLANG_TPU_DSV41_VERIFY_FB_MEMO records of the script, the memo
    run's prep stats and its hit / miss counts."""
    from sglang_tpu.models.deepseek_v41 import verify_fb_memo

    plain_stats, memo_stats = {}, {}
    plain = _run(stats=plain_stats, serving=serving)
    memo = _run(stats=memo_stats, memo=True, serving=serving)
    return plain, memo, plain_stats, memo_stats, dict(verify_fb_memo.STATS)


def test_verify_fb_memo_matches_plain_chain():
    """SGLANG_TPU_DSV41_VERIFY_FB_MEMO=1 on the serving path's device rows gives
    every verify the plain path's program inputs bit for bit, through a join
    (6 -> 12 rows), a finish (12 -> 6) and a slot-table change as lengths grow; a
    hit still runs the launch-prep cut once. With host fields (positions keep a
    host copy, so the row-plan memo bypasses) nothing is kept and the memo is
    inert."""
    plain, memo, plain_stats, memo_stats, stats = _memo_check(serving=True)
    assert len(plain) == 24
    assert _first_difference(plain, memo) is None, stats
    assert memo_stats == plain_stats
    assert memo_stats["cuts"] == [1] * 24
    # One miss per slot set (3) and one slot-table change, each kept.
    counts = tuple(stats[k] for k in ("hit", "miss", "kept", "bypass"))
    assert counts == (20, 4, 4, 0), stats

    plain, memo, plain_stats, memo_stats, stats = _memo_check(serving=False)
    assert _first_difference(plain, memo) is None, stats
    assert memo_stats == plain_stats
    assert (stats["hit"], stats["kept"]) == (0, 0), stats


def test_verify_fb_memo_stale_field_is_caught():
    """With the memo on, a stale seq_lens in the view is still caught at exactly
    that verify; and a memo that took seq_lens from its record instead of the
    verify (dropped from the per-step fields) differs from the plain path at its
    first hit, in seq_lens only: the bitwise check has teeth."""
    from sglang_tpu.models.deepseek_v41 import verify_fb_memo as vm

    plain = _run(serving=True)
    stale = _run(stale_at=3, memo=True, serving=True)
    diff = _first_difference(plain, stale)
    assert diff is not None and diff[0] == 3 and diff[1] == ["batch['seq_lens']"], diff
    assert _first_difference(plain[4:], stale[4:]) is None

    from_view = tuple(n for n in vm._FROM_VIEW if n != "seq_lens")
    per_step = tuple(n for n in vm.PER_STEP_FIELDS if n != "seq_lens")
    with patch.object(vm, "_FROM_VIEW", from_view), patch.object(
        vm, "PER_STEP_FIELDS", per_step
    ), patch.object(vm.VerifyFbMemo, "per_step_fields", per_step):
        forgot = _run(memo=True, serving=True)
    diff = _first_difference(plain, forgot)
    # The first hit: verify 0 is the slot set's first, verify 1 has new slot tables.
    assert diff is not None and diff[0] == 2 and diff[1] == ["batch['seq_lens']"], diff


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
