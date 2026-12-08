# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ: the DSpark draft's attention output
projection on the fused FP8 kernel and, with SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT,
the chip-pair op (models/deepseek_v41/output_projection.py, dspark.py).

- env off: no hook, the draft is not prepared and its forward runs the BF16
  einsum + wo_b without touching the fused ops;
- env on: every draft stage is prepared (or none) and the forward runs the
  fused op on the CSA2 output;
- the pair gate on a draft batch: forward_draft_rows' DP metadata (MAX_LEN,
  one padded count per rank) takes the pair op, missing or unequal counts the
  fused op (kernels stubbed: they are bitwise-checked on TPU);
- the engagement lines."""

from types import SimpleNamespace as N

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

from sglang_tpu.models.deepseek_v41 import dspark  # noqa: E402
from sglang_tpu.models.deepseek_v41 import output_projection as oproj  # noqa: E402

G, R, D, H, HD, N_OUT = 8, 1024, 4096, 64, 512, 5120


class _WoB(torch.nn.Module):
    """wo_b in the TPU FP8 linear's post-load layout: FP8 [K, N], FP32 [N, 1]."""

    def __init__(self, seed=1):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(G * R, N_OUT, generator=g) * 0.02
        scale = torch.clamp(w.abs().amax(dim=0) / 448.0, min=1e-12)
        self.weight = torch.nn.Parameter(
            (w / scale).to(torch.float8_e4m3fn), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            scale.reshape(-1, 1), requires_grad=False
        )
        self.bias = None
        self.calls = 0

    def forward(self, y):
        self.calls += 1
        sb = self.weight_scale.reshape(-1)
        xs = torch.clamp(y.abs().amax(dim=1, keepdim=True).float() / 448.0, min=1e-12)
        q = (y.float() / xs).to(torch.float8_e4m3fn)
        return ((q.float() @ self.weight.float()) * xs * sb).to(y.dtype), None


class DSparkAttention(torch.nn.Module):
    """Named as core's, which prepare_draft_model matches by class name."""

    def __init__(self, layer_id, seed=4):
        super().__init__()
        g = torch.Generator().manual_seed(seed + layer_id)
        self.is_dsv41 = True
        self.attn_tp_size = 1
        self.n_local_heads, self.n_local_groups, self.o_lora_rank = H, G, R
        self.layer_id = layer_id
        self.wo_a = torch.nn.Module()
        self.wo_a.weight = torch.nn.Parameter(
            (torch.randn(G * R, D, generator=g) * 0.02).to(torch.bfloat16),
            requires_grad=False,
        )
        self.wo_b = _WoB()
        self.attn = object()

    def wq_a(self, hidden):
        return hidden, None

    def _local_attn_sink(self):
        return None


class DeepseekV4ForCausalLMDSpark(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = torch.nn.ModuleList(torch.nn.Module() for _ in range(3))
        for i, stage in enumerate(self.stages):
            stage.self_attn = DSparkAttention(layer_id=61 + i)


class _Op:
    def __init__(self, name, calls, reference=False):
        self.name, self.calls, self.reference = name, calls, reference

    def __call__(self, x, wa, sa, wb, sb, *ids):
        assert len(ids) == (self.name == "pair")
        self.calls.append((self.name, x.shape[0]))
        if self.reference:
            return oproj.reference_output_projection(x, wa, sa, wb, sb)
        return x.new_zeros((x.shape[0], wb.shape[1]))


@pytest.fixture
def ops(monkeypatch):
    calls = []
    monkeypatch.setattr(oproj, "register_op", lambda: _Op("fused", calls, True))
    monkeypatch.setattr(oproj, "_PAIR_OP", _Op("pair", calls))
    monkeypatch.setattr(oproj, "_LOGGED", set())
    return calls


@pytest.fixture
def backend(monkeypatch):
    """CSA2 stand-in: the attention output is the [T, 64, 512] hidden as given."""
    import sglang.srt.model_executor.forward_context as fc

    be = N(
        prepare_mqa_qkv=lambda attn, h, q_lora, _, positions: (None, h, h),
        forward=lambda q, k, v, layer, fb, **kw: q,
    )
    monkeypatch.setattr(fc, "get_attn_backend", lambda: be)


def _attention_out(tokens, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, H, HD, generator=g).to(torch.bfloat16)


def _served(attn, o):
    """The draft's default o-proj: BF16 grouped einsum, then the FP8 wo_b."""
    t = o.shape[0]
    y = torch.einsum(
        "tgd,grd->tgr", o.reshape(t, G, -1), attn.wo_a.weight.view(G, R, -1)
    )
    return attn.wo_b(y.reshape(t, -1))[0]


def test_hook_specs(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks

    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_OPROJ", raising=False)
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ", raising=False)
    assert dsv41_hooks.fused_oproj_hook_specs() == []
    prepare = (
        "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
        dsv41_hooks.prepare_tpu_dsv41_fused_oproj,
        HookType.AFTER,
    )
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ", "1")
    assert dsv41_hooks.fused_oproj_hook_specs() == [prepare]
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_OPROJ", "1")
    both = dsv41_hooks.fused_oproj_hook_specs()
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ")
    assert dsv41_hooks.fused_oproj_hook_specs() == both and len(both) == 3


def test_env_off_leaves_the_draft_unprepared(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(oproj, "_on_kernel_tpu", lambda env: True)
    model = DeepseekV4ForCausalLMDSpark()
    # The target's env alone does not reach the draft either.
    for target in (False, True):
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ.override(False),
            tpu_envs.SGLANG_TPU_DSV41_FUSED_OPROJ.override(target),
        ):
            assert oproj.prepare_model(model) == 0
    for stage in model.stages:
        attn = stage.self_attn
        assert not oproj.is_prepared(attn)
        assert attn.wo_a.weight.dtype == torch.bfloat16
        assert attn.wo_a.weight.shape == (G * R, D)


class MQALayer(torch.nn.Module):
    """Named as core's target attention, which prepare_model matches by name."""

    def _project_wo_b(self, o):
        return o


class DeepseekV4ForCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = MQALayer()


def test_draft_env_alone_leaves_the_target_unprepared(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    calls = []
    monkeypatch.setattr(oproj, "_on_kernel_tpu", lambda env: True)
    monkeypatch.setattr(oproj, "prepare_layer", lambda *a, **k: calls.append(a))
    with (
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_OPROJ.override(False),
    ):
        assert oproj.prepare_model(DeepseekV4ForCausalLM()) == 0
    assert calls == []


def test_env_off_forward_is_the_einsum(ops, backend):
    attn = DSparkAttention(layer_id=61)
    o = _attention_out(5)
    out = dspark.dspark_attention_forward(attn, None, o, N())
    assert ops == [] and attn.wo_b.calls == 1
    attn.wo_b.calls = 0
    assert torch.equal(out, _served(attn, o))


def _prepare(monkeypatch, model, ids=None):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(oproj, "_on_kernel_tpu", lambda env: True)
    monkeypatch.setattr(oproj, "_prepare_pair", lambda device=None, min_rows=None: ids)
    with tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ.override(True):
        return oproj.prepare_model(model)


def test_env_on_prepares_every_stage(monkeypatch, ops):
    model = DeepseekV4ForCausalLMDSpark()
    bf16 = [s.self_attn.wo_a.weight.data.clone() for s in model.stages]
    ids = torch.tensor([1, 0], dtype=torch.int32)
    assert _prepare(monkeypatch, model, ids) == 3
    for stage, wo_a in zip(model.stages, bf16):
        attn = stage.self_attn
        assert oproj.is_prepared(attn)
        assert attn.wo_a.weight.numel() == 0  # BF16 copy released
        wa, sa = oproj.quantize_wo_a(wo_a)
        assert torch.equal(attn.dsv41_oproj_wa.float(), wa.float())
        assert torch.equal(attn.dsv41_oproj_sa, sa)
        assert getattr(attn, oproj.PAIR_IDS_ATTR) is ids
        assert (
            "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ=1" in attn._derived_weight_cache_error
        )


def test_env_on_without_pair_registers_no_ids(monkeypatch, ops):
    model = DeepseekV4ForCausalLMDSpark()
    assert _prepare(monkeypatch, model, None) == 3
    assert not hasattr(model.stages[0].self_attn, oproj.PAIR_IDS_ATTR)


def test_one_unmet_stage_prepares_none(monkeypatch, ops):
    model = DeepseekV4ForCausalLMDSpark()
    model.stages[1].self_attn.attn_tp_size = 2
    assert _prepare(monkeypatch, model) == 0
    assert not any(oproj.is_prepared(s.self_attn) for s in model.stages)


def test_env_on_forward_runs_the_fused_op(monkeypatch, ops, backend):
    model = DeepseekV4ForCausalLMDSpark()
    attn = model.stages[0].self_attn
    _prepare(monkeypatch, model)
    o = _attention_out(5)
    out = dspark.dspark_attention_forward(attn, None, o, N())
    assert ops == [("fused", 5)] and attn.wo_b.calls == 0
    ref = oproj.reference_output_projection(
        o,
        attn.dsv41_oproj_wa,
        attn.dsv41_oproj_sa,
        attn.wo_b.weight,
        attn.dsv41_oproj_sb,
    )
    # Closeness to the BF16 einsum: test_dsv41_fused_oproj (same arithmetic).
    assert torch.equal(out, ref)


def _draft_batch(monkeypatch, *, padded_bs, width, dp=8):
    """The DP metadata forward_draft_rows sets on the draft block batch."""
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang_tpu.compilation import decoder_compile_policy as dcp
    from sglang_tpu.experimental.speculative import draft_forward

    policy = object.__new__(dcp.DecoderTpuCompilePolicy)
    policy._dp_count_tensor = lambda field, counts: torch.tensor(counts)
    monkeypatch.setattr(dcp, "dp_gather_width", lambda: dp)
    monkeypatch.setattr(draft_forward, "is_dp_attention_enabled", lambda: True)
    fb = N()
    draft_forward.set_bucket_dp_metadata(
        fb,
        runner=N(compile_policy=policy),
        num_tokens=padded_bs * width,
        bs=padded_bs,
        mode=ForwardMode.TARGET_VERIFY,
    )
    return fb


@pytest.mark.parametrize("padded_bs,rows,padded", [(1, 5, 16), (2, 10, 16)])
def test_draft_batch_takes_the_pair(monkeypatch, ops, padded_bs, rows, padded):
    fb = _draft_batch(monkeypatch, padded_bs=padded_bs, width=5)
    assert fb.dp_padding_mode.is_max_len() and fb.global_num_tokens_cpu == [rows] * 8
    assert oproj.dp_rows_uniform(fb)
    attn = N(
        dsv41_oproj_wa=torch.zeros(1),
        dsv41_oproj_sa=torch.zeros(1),
        wo_b=N(weight=torch.zeros(4, N_OUT)),
        dsv41_oproj_sb=torch.zeros(1),
    )
    setattr(attn, oproj.PAIR_IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    monkeypatch.setattr(oproj, "register_op", lambda: _Op("fused", ops))
    x = torch.zeros(rows, H, HD, dtype=torch.bfloat16)
    assert oproj.project_draft(attn, x, fb).shape == (rows, N_OUT)
    assert oproj.pair_rows(rows) == padded
    assert ops == [("pair", rows)]
    ops.clear()
    # Missing metadata, unequal counts or SUM_LEN: the per-rank fused op.
    from sglang.srt.layers.dp_attention import DpPaddingMode

    for bad in (
        N(),
        N(dp_padding_mode=None, global_num_tokens_cpu=None),
        N(
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            global_num_tokens_cpu=[rows] * 7 + [16],
        ),
        N(dp_padding_mode=DpPaddingMode.SUM_LEN, global_num_tokens_cpu=[rows] * 8),
    ):
        oproj.project_draft(attn, x, bad)
    assert ops == [("fused", rows)] * 4
    ops.clear()
    # Pair op not built (CHIP_SPLIT off): the fused op even when uniform.
    delattr(attn, oproj.PAIR_IDS_ATTR)
    oproj.project_draft(attn, x, fb)
    assert ops == [("fused", rows)]


def test_empty_draft_rows(ops):
    attn = N(wo_b=N(weight=torch.zeros(4, N_OUT)))
    out = oproj.project_draft(attn, torch.empty(0, H, HD, dtype=torch.bfloat16), N())
    assert out.shape == (0, N_OUT) and ops == []


def test_engagement_lines(monkeypatch, ops):
    lines = []
    monkeypatch.setattr(oproj.logger, "info", lambda msg, *a: lines.append(msg % a))
    monkeypatch.setattr(oproj, "register_op", lambda: _Op("fused", ops))
    from sglang.srt.layers.dp_attention import DpPaddingMode

    attn = N(
        dsv41_oproj_wa=torch.zeros(1),
        dsv41_oproj_sa=torch.zeros(1),
        wo_b=N(weight=torch.zeros(4, N_OUT)),
        dsv41_oproj_sb=torch.zeros(1),
    )
    setattr(attn, oproj.PAIR_IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    for rows, uniform in ((5, True), (5, True), (10, False), (96, True)):
        counts = [rows] * 8 if uniform else [rows] * 7 + [rows + 1]
        fb = N(dp_padding_mode=DpPaddingMode.MAX_LEN, global_num_tokens_cpu=counts)
        oproj.project_draft(attn, torch.zeros(rows, H, HD, dtype=torch.bfloat16), fb)
    assert lines == [
        "[dsv41] site=draft_fused_oproj used=True",
        "[dsv41] site=oproj_pair path=draft used=True rows=5",
        "[dsv41] site=oproj_pair path=draft used=False rows=10",
        "[dsv41] site=oproj_pair path=draft used=False rows=96",
    ]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
