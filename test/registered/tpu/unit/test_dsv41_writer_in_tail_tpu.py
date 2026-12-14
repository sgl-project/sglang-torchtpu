"""SGLANG_TPU_DSV41_WRITER_IN_TAIL on a TPU: the merged tail+writer program's
outputs are bitwise those of the two programs it replaces.

The CPU tests (test_dsv41_writer_in_tail.py) prove the host side: the same
simulated-accept draws and accepted tokens over N steps. They cannot prove the
float side: with the flag the draft KV writer's float work (the draft's
main_proj / main_norm projection of the target hidden states, each stage's wkv,
kv_norm and RoPE, the SWA publish) is traced into the same XLA program as the
verify tail, so the compiler may fuse or tile it differently than in its own
program. This test builds both arrangements through the served compile
(direct_compile, the same tracer, flags and precision serving uses: no jax.jit)
on one TPU, feeds identical inputs, and compares every output and the written
KV state bit for bit:

- separate: a tail stand-in program (final RMSNorm over the residual, the
  logits head, a target KV write), then the writer program
  (TailWriter's body: run_writer -> block_draft_worker._write_draft_kv_eager,
  i.e. FUSED_ACCEPT["sim_logits"], the DSV4.1 TPU draft KV write
  dspark.write_target_hidden_kv, pack_result_device), as the flag-off serving
  step launches them;
- merged: one program over compile_policy._TargetAndDraft with
  compile_policy._WriterKVPool, the tail stand-in followed by run_writer on its
  own output and tail_writer.with_writer, taking the TailWriterCarry as a graph
  input (its JAX key path resolves by getattr, as direct_compile does).

The draft's linears are the served TPU FP8 linear (apply_tpu_fp8_linear), its
norms sglang RMSNorm, the RoPE the V4 Pallas RoPE, the publish the CSA2 op. The
tail stand-in is not the DSV4.1 verify tail (no model weights here); what is
exercised is the program boundary between a bf16 hidden-state producer and the
real writer body. Engagement: the merged output carries the writer's outputs
(dsv41_tail_writer), each program compiled once, and the comparison is shown
sensitive by a positive control (one perturbed hidden row changes the KV).

Needs TorchTPU on a TPU7x; skipped elsewhere.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

import hashlib
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

PBS = 16  # T96: 16 requests x verify width 6, the c256 majority bucket
WIDTH = 6
ROWS = PBS * WIDTH
TARGET_HIDDEN = 2048  # target hidden x target layers fed to the draft's main_proj
DRAFT_HIDDEN = 1024
KV_DIM = 512  # csa2.HEAD_DIM
ROPE_DIM = 64
STAGES = 2
SWA_PAGES = 16  # [pages, 64, 512] per stage; records < 64 (page 0) are dropped
VOCAB = 4096
MAX_POS = 8192
VARIANT = "sim_logits"


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the DSV4.1 Pallas ops require TPU7x")
    return torch.device("tpu")


class _Fp8Linear(nn.Module):
    """A ReplicatedLinear's TPU FP8 forward: (apply_tpu_fp8_linear(x), None)."""

    def __init__(self, k, n, gen):
        super().__init__()
        w = torch.randn(k, n, generator=gen) * (k**-0.5)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scale = (w.abs().amax(dim=0).clamp(min=1e-12) / fp8_max).float()
        q = (w / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        self.weight = nn.Parameter(q, requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x):
        from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

        return apply_tpu_fp8_linear(x, self.weight, self.weight_scale), None


class _Attn(nn.Module):
    def __init__(self, layer_id, gen):
        super().__init__()
        from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
        from sglang.srt.layers.layernorm import RMSNorm

        self.layer_id = layer_id
        self.wkv = _Fp8Linear(DRAFT_HIDDEN, KV_DIM, gen)
        self.kv_norm = RMSNorm(KV_DIM, eps=1e-6)
        self.kv_norm.weight.data.copy_(1 + 0.1 * torch.randn(KV_DIM, generator=gen))
        freqs = precompute_freqs_cis(
            dim=ROPE_DIM,
            seqlen=MAX_POS,
            original_seq_len=MAX_POS,
            base=10000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        # The lane-packed float table rope_table builds from the complex freqs (as
        # _prewarm_model_caches converts it before serving traces): no complex
        # tensor reaches the TPU.
        from sglang_tpu.dsv4.dsv4_memory_pool import get_or_build_rope_lane_table

        table = get_or_build_rope_lane_table(freqs)
        self.register_buffer("freqs_cis", table, persistent=False)


class _Stage(nn.Module):
    def __init__(self, layer_id, gen):
        super().__init__()
        from sglang.srt.layers.layernorm import RMSNorm

        self.self_attn = _Attn(layer_id, gen)
        if layer_id == 0:
            self.main_proj = _Fp8Linear(TARGET_HIDDEN, DRAFT_HIDDEN, gen)
            self.main_norm = RMSNorm(DRAFT_HIDDEN, eps=1e-6)


class _Draft(nn.Module):
    """The DSV4.1 DSpark draft's KV-write surface: project_target_hidden as
    DeepseekV4ForCausalLMDSpark's, write_target_hidden_kv as the TPU hook's
    (dspark.write_target_hidden_kv)."""

    def __init__(self, gen):
        super().__init__()
        self.stages = nn.ModuleList(_Stage(i, gen) for i in range(STAGES))

    def project_target_hidden(self, main_hidden):
        stage0 = self.stages[0]
        projected, _ = stage0.main_proj(main_hidden)
        return stage0.main_norm(projected)

    def write_target_hidden_kv(self, *, main_hidden, swa_loc, positions, pool):
        from sglang_tpu.models.deepseek_v41 import dspark

        dspark.write_target_hidden_kv(
            self,
            main_hidden=main_hidden,
            swa_loc=swa_loc,
            positions=positions,
            pool=pool,
        )


def _draft_pool_cls():
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    class _DraftPool(DeepSeekV4TokenToKVPool):
        """The draft's SWA pages, one [SWA_PAGES, 64, 512] bf16 buffer per stage
        (memory_pool.get_swa_pages' layout); __init__ skipped (the class tolerates
        object.__new__ stubs)."""

        def __init__(self, pages):  # noqa: super().__init__ skipped on purpose
            self.pages = list(pages)

        def get_swa_pages(self, layer_id):
            return self.pages[layer_id]

        def get_swa_raw_buffer(self, layer_id):
            return self.pages[layer_id]

        def get_state(self):
            return list(self.pages)

        def set_state(self, state):
            self.pages = list(state)

    return _DraftPool


class _TargetPool:
    """The tail stand-in's KV state: one [ROWS * 2, TARGET_HIDDEN] bf16 buffer."""

    def __init__(self, buf):
        self.buf = buf

    def get_state(self):
        return [self.buf]

    def set_state(self, state):
        (self.buf,) = state


class _Tail(nn.Module):
    """A verify-tail stand-in: the final RMSNorm over the residual stream (the
    hidden states the writer reads, FULL capture), the logits head (float32, the
    sim accept's target) and a target KV write into its pool."""

    def __init__(self, gen):
        super().__init__()
        from sglang.srt.layers.layernorm import RMSNorm

        self.norm = RMSNorm(TARGET_HIDDEN, eps=1e-6)
        self.norm.weight.data.copy_(1 + 0.1 * torch.randn(TARGET_HIDDEN, generator=gen))
        head = torch.randn(VOCAB, TARGET_HIDDEN, generator=gen) * TARGET_HIDDEN**-0.5
        self.head = nn.Parameter(head.bfloat16(), requires_grad=False)

    def forward(self, residual, kv_rows, pool):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        hidden = self.norm(residual)
        pool.buf.index_copy_(0, kv_rows, hidden)
        logits = F.linear(hidden, self.head).float()
        return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)


class _Writer:
    """The block draft worker's writer surface: _write_draft_kv_eager and
    _write_draft_kv_tail unbound from TpuBlockDraftWorker, over this draft and
    pool (model_runner.model / token_to_kv_pool)."""

    def __init__(self, draft, pool):
        from sglang_tpu.experimental.speculative.block_draft_worker import (
            TpuBlockDraftWorker,
        )

        self.model_runner = SimpleNamespace(model=draft, token_to_kv_pool=pool)
        self._write_draft_kv_eager = TpuBlockDraftWorker._write_draft_kv_eager.__get__(
            self
        )
        self._write_draft_kv_tail = TpuBlockDraftWorker._write_draft_kv_tail.__get__(
            self
        )


def _inputs(device, gen, *, perturb=False):
    """The step's tensors (host-built, then moved): residual, target KV rows, and
    the writer carry's (draft tokens, forced draws, verify caps, seq lens, live
    mask; positions, SWA records, 2-D records)."""
    from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype

    int_dtype = spec_int_dtype()
    residual = (torch.randn(ROWS, TARGET_HIDDEN, generator=gen) * 2).bfloat16()
    if perturb:
        # Row 0 = request 0's bonus column: committed on every live row.
        residual[0] = -residual[0]
    kv_rows = torch.randperm(ROWS * 2, generator=gen)[:ROWS]
    draft_tokens = torch.randint(0, VOCAB, (PBS, WIDTH - 1), generator=gen)
    forced = torch.randint(0, WIDTH, (PBS,), generator=gen).to(torch.int32)
    caps = torch.full((PBS,), WIDTH - 1, dtype=torch.int32)
    caps[3] = 2
    seq_lens = torch.randint(64, 4096, (PBS,), generator=gen)
    live = torch.ones(PBS, dtype=torch.bool)
    live[PBS - 2 :] = False  # padded bucket rows
    records = (64 + torch.randperm((SWA_PAGES - 1) * 64, generator=gen)[:ROWS]).to(
        torch.int32
    )
    positions = (seq_lens[:, None] + torch.arange(WIDTH)[None, :]).reshape(-1)
    to = lambda t: t.to(device)  # noqa: E731
    accept_rest = (
        to(draft_tokens.to(int_dtype)),
        to(forced),
        to(caps),
        to(seq_lens.to(int_dtype)),
        to(live),
    )
    return SimpleNamespace(
        residual=to(residual),
        kv_rows=to(kv_rows),
        accept_rest=accept_rest,
        positions=to(positions.to(torch.int32)),
        cache_loc=to(records),
        cache_loc_2d=to(records.reshape(PBS, WIDTH)),
    )


def _carry(x):
    from sglang_tpu.models.deepseek_v41 import tail_writer

    return tail_writer.TailWriterCarry(
        variant=VARIANT,
        accept_rest=x.accept_rest,
        positions=x.positions,
        cache_loc=x.cache_loc,
        cache_loc_2d=x.cache_loc_2d,
    )


def _key(*args, **kwargs):
    import jax

    leaves = jax.tree_util.tree_leaves((args, kwargs))
    static = tuple(
        a.key() for a in args if hasattr(a, "key") and callable(getattr(a, "key"))
    )
    return (
        tuple((tuple(t.shape), t.dtype) for t in leaves if isinstance(t, torch.Tensor)),
        static,
    )


def _build(device, seed):
    gen = torch.Generator().manual_seed(seed)
    tail = _Tail(gen).to(device)
    draft = _Draft(gen).to(device)
    draft_pool = _draft_pool_cls()(
        [
            torch.zeros(SWA_PAGES, 64, KV_DIM, dtype=torch.bfloat16, device=device)
            for _ in range(STAGES)
        ]
    )
    target_pool = _TargetPool(
        torch.zeros(ROWS * 2, TARGET_HIDDEN, dtype=torch.bfloat16, device=device)
    )
    return tail, draft, draft_pool, target_pool


def _separate(device, x, seed):
    """Flag off: the tail program, then the writer program (two launches)."""
    from sglang_tpu.compilation.direct_compile import direct_compile
    from sglang_tpu.models.deepseek_v41 import tail_writer

    tail, draft, draft_pool, target_pool = _build(device, seed)
    writer = _Writer(draft, draft_pool)

    def tail_fn(residual, kv_rows):
        return tail(residual, kv_rows, target_pool)

    def writer_fn(logits, hidden, carry):
        out = SimpleNamespace(next_token_logits=logits, hidden_states=hidden)
        return tail_writer.run_writer(writer, out, carry)

    tail_c = direct_compile(
        torch.no_grad()(tail_fn),
        specialization_key=_key,
        name="test/writer_in_tail/tail",
        model=tail,
        kv_pool=target_pool,
    )
    writer_c = direct_compile(
        torch.no_grad()(writer_fn),
        specialization_key=_key,
        name="test/writer_in_tail/writer",
        model=draft,
        kv_pool=draft_pool,
    )
    out = tail_c(x.residual, x.kv_rows)
    result = writer_c(out.next_token_logits, out.hidden_states, _carry(x))
    assert len(tail_c.cache) == 1 and len(writer_c.cache) == 1
    return out, tuple(result), draft_pool, target_pool


def _merged(device, x, seed, *, name="test/writer_in_tail/tail+writer", timing=0):
    """Flag on: one tail+writer program over _TargetAndDraft / _WriterKVPool.
    ``timing`` > 0: also return the mean wall time (us) of that many further calls
    (fresh pools each call is not needed: the timing reruns on the handed-back state)."""
    from sglang_tpu.compilation.direct_compile import direct_compile
    from sglang_tpu.models.deepseek_v41 import tail_writer
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        _TargetAndDraft,
        _WriterKVPool,
    )

    tail, draft, draft_pool, target_pool = _build(device, seed)
    writer = _Writer(draft, draft_pool)
    model = _TargetAndDraft(tail, draft)
    pool = _WriterKVPool(primary=target_pool, draft_pool=draft_pool)

    def merged_fn(residual, kv_rows, carry):
        out = tail(residual, kv_rows, target_pool)
        return tail_writer.with_writer(out, tail_writer.run_writer(writer, out, carry))

    merged_c = direct_compile(
        torch.no_grad()(merged_fn),
        specialization_key=_key,
        name=name,
        model=model,
        kv_pool=pool,
    )
    out = merged_c(x.residual, x.kv_rows, _carry(x))
    assert len(merged_c.cache) == 1
    result = tail_writer.writer_of(out)
    # Engagement: the writer ran inside the merged program and returned its tuple.
    assert result is not None, "the merged program returned no writer outputs"
    if timing:
        import time

        state = _state(out, tuple(result), draft_pool, target_pool)  # copy out first
        snap = {k: [t.detach().cpu().clone() for t in v] for k, v in state.items()}
        for _ in range(3):
            merged_c(x.residual, x.kv_rows, _carry(x))
        _bits(draft_pool.get_state()[0][:1])  # sync
        t0 = time.perf_counter()
        for _ in range(timing):
            last = merged_c(x.residual, x.kv_rows, _carry(x))
        _bits(tail_writer.writer_of(last)[0])  # sync on the packed result
        us = (time.perf_counter() - t0) / timing * 1e6
        return snap, us
    return out, tuple(result), draft_pool, target_pool


def _bits(t):
    """A tensor's exact bytes on the host (dtype-agnostic bitwise compare)."""
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.view(torch.uint8).reshape(-1)


def _digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(_bits(t).numpy().tobytes())
    return h.hexdigest()[:16]


def _state(out, result, draft_pool, target_pool):
    return {
        "logits": [out.next_token_logits],
        "hidden": [out.hidden_states],
        "packed": [result[0]],
        "accept": [t for t in result[1:] if isinstance(t, torch.Tensor)],
        "draft_kv": list(draft_pool.get_state()),
        "target_kv": list(target_pool.get_state()),
    }


def test_merged_tail_writer_is_bitwise_the_two_programs(tpu):
    seed = 20261211
    x = _inputs(tpu, torch.Generator().manual_seed(seed + 1))
    sep = _state(*_separate(tpu, x, seed))
    mer = _state(*_merged(tpu, x, seed))
    report = {k: (_digest(sep[k]), _digest(mer[k])) for k in sep}
    print(f"[writer_in_tail_tpu] digests separate/merged: {report}", file=sys.stderr)
    # The writer committed rows (a vacuous all-skip write would compare equal).
    # result = (packed, *AcceptResult[:7], last_steps); accept_lens is field 3.
    accept_lens = sep["accept"][3].cpu()
    assert int(accept_lens.sum()) > 0, "no accepted rows: the KV write was empty"
    assert any(bool(p.abs().sum().cpu() > 0) for p in sep["draft_kv"])
    mismatched = [k for k, (a, b) in report.items() if a != b]
    for k in mismatched:
        for i, (a, b) in enumerate(zip(sep[k], mer[k])):
            diff = (_bits(a) != _bits(b)).sum().item()
            print(f"[writer_in_tail_tpu] {k}[{i}] {diff} bytes differ", file=sys.stderr)
    assert not mismatched, f"merged != separate in {mismatched}"


def test_comparison_detects_a_changed_hidden_row(tpu):
    """Positive control: one negated residual row (a changed committed hidden row) gives
    a different draft KV digest, so the bitwise compare above can fail."""
    seed = 20261211
    x = _inputs(tpu, torch.Generator().manual_seed(seed + 1))
    y = _inputs(tpu, torch.Generator().manual_seed(seed + 1), perturb=True)
    a = _state(*_separate(tpu, x, seed))
    b = _state(*_separate(tpu, y, seed))
    assert _digest(a["hidden"]) != _digest(b["hidden"])
    assert _digest(a["draft_kv"]) != _digest(b["draft_kv"])


@pytest.mark.parametrize("pbs", [8, 16, 24])
def test_draft_kv_swa_plan_inside_tail_writer(tpu, monkeypatch, pbs):
    """SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN under WRITER_IN_TAIL at the c256 buckets
    (T48 / T96 / T144; with SWA_SC_PACK, SWA_SC_PACK_BUCKETS and _EXTEND on, as
    v14_c256): the draft-KV write traced INSIDE the tail+writer program plans its
    SWA publish at T48 and T96 (the draft's 128-row limit; T96 is a sort-pack bucket
    that SWA_SC_PACK_BUCKETS releases) and keeps the native publish at T144. The
    merged program's draft KV (live and padded rows), packed result and accept
    fields are bitwise the flag-off program's. Prints the merged program's wall
    time per call with the flag off / on."""
    import logging

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import dspark

    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "PBS", pbs)
    monkeypatch.setattr(mod, "ROWS", pbs * WIDTH)
    rows = pbs * WIDTH
    seed = 20261212
    x = _inputs(tpu, torch.Generator().manual_seed(seed + pbs))
    results, wall = {}, {}

    class _Grab(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO)
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    grab = _Grab()
    dspark.logger.addHandler(grab)
    old_level = dspark.logger.level
    dspark.logger.setLevel(logging.INFO)
    for plan in (False, True):
        dspark._DRAFT_KV_PLAN_LOGGED.clear()
        grab.lines = []
        with (
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.override(True),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED.override(True),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND.override(True),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.override(plan),
        ):
            results[plan], wall[plan] = _merged(
                tpu,
                x,
                seed,
                name=f"test/draftkv_plan/t{rows}/plan{int(plan)}",
                timing=20,
            )
        markers = [m for m in grab.lines if "draft_kv_swa_plan" in m]
        if plan:
            want = rows <= 128
            # Traced inside the tail+writer program (its only draft-KV write here).
            assert any(f"rows={rows} " in m and f"used={want}" in m for m in markers), (
                markers
            )
        else:
            assert not markers, markers  # flag off reads nothing else
    dspark.logger.removeHandler(grab)
    dspark.logger.setLevel(old_level)
    report = {
        k: (_digest(results[False][k]), _digest(results[True][k]))
        for k in results[False]
    }
    print(
        f"[draftkv_plan_tpu] T{rows} digests off/on: {report} "
        f"wall us/call off {wall[False]:.1f} on {wall[True]:.1f}",
        file=sys.stderr,
    )
    accept_lens = results[True]["accept"][3]
    assert int(accept_lens.sum()) > 0 and bool(
        (accept_lens == 0).any()
    )  # live + padded rows
    mismatched = [k for k, (a, b) in report.items() if a != b]
    assert not mismatched, f"DRAFT_KV_SWA_PLAN changed {mismatched} at T{rows}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s"]))
