# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PP>1 disaggregated-prefill DFlash/DFlash2 coarse pruning."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.dflash import DFlashAttention, DFlashDraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    prune_prefill_unused_dflash_weights,
    should_prune_prefill_unused_dflash_weights,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, bias: bool = False):
        super().__init__()
        self.quant_method = UnquantizedLinearMethod()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.bfloat16)
        )
        self.bias = (
            nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
            if bias
            else None
        )


class _FakeAttn(nn.Module):
    """Minimal stand-in that reuses DFlashAttention.kv_proj_only directly."""

    def __init__(
        self,
        hidden: int,
        q_size: int,
        kv_size: int,
        *,
        bias: bool = False,
        v_scale: float | None = None,
    ):
        super().__init__()
        self.q_size = q_size
        self.kv_size = kv_size
        self.v_scale = v_scale
        self.qkv_proj = _FakeLinear(hidden, q_size + 2 * kv_size, bias=bias)
        self.o_proj = _FakeLinear(q_size, hidden)
        self.k_norm = nn.LayerNorm(kv_size, dtype=torch.bfloat16)
        self.rotary_emb = nn.Module()
        self.rotary_emb.register_buffer(
            "cos_sin_cache", torch.ones(16, 8, dtype=torch.float32)
        )

    kv_proj_only = DFlashAttention.kv_proj_only


class _FakeMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = _FakeLinear(hidden, 2 * intermediate)
        self.down_proj = _FakeLinear(intermediate, hidden)


class _FakeConv(nn.Module):
    def __init__(self, hidden: int, kernel_size: int):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(hidden, hidden // 4, kernel_size, dtype=torch.bfloat16)
        )


class _FakeLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        q_size: int,
        kv_size: int,
        intermediate: int,
        *,
        with_conv: bool = True,
        with_bias: bool = False,
    ):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden, dtype=torch.bfloat16)
        self.self_attn = _FakeAttn(hidden, q_size, kv_size, bias=with_bias)
        self.mlp = _FakeMLP(hidden, intermediate)
        self.attention_conv = _FakeConv(hidden, 4) if with_conv else None
        self.mlp_conv = _FakeConv(hidden, 4) if with_conv else None


class _FakeDFlashDraftModel(DFlashDraftModel):
    """Subclass DFlashDraftModel without full HF/TP initialization."""

    def __init__(
        self,
        *,
        num_layers: int = 2,
        hidden: int = 64,
        q_size: int = 64,
        kv_size: int = 16,
        intermediate: int = 128,
        with_conv: bool = True,
        with_bias: bool = False,
        with_selector: bool = True,
    ):
        nn.Module.__init__(self)
        self.supports_fused_context_kv = True
        self.fc = nn.Linear(5 * hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.hidden_norm = nn.LayerNorm(hidden, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(
            [
                _FakeLayer(
                    hidden,
                    q_size,
                    kv_size,
                    intermediate,
                    with_conv=with_conv,
                    with_bias=with_bias,
                )
                for _ in range(num_layers)
            ]
        )
        self.candidate_selector = (
            nn.Linear(hidden, 32, bias=False, dtype=torch.bfloat16)
            if with_selector
            else None
        )
        # Simulate target-shared lm_head and embed_tokens that must stay intact.
        self.lm_head = nn.Linear(hidden, 128, bias=False, dtype=torch.bfloat16)
        self.embed_tokens = nn.Embedding(128, hidden, dtype=torch.bfloat16)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_conv", [False, True])
def test_coarse_prune_preserves_kv_proj_only_and_drops_unused_refs(
    with_bias: bool, with_conv: bool
):
    torch.manual_seed(0)
    model = _FakeDFlashDraftModel(
        num_layers=3,
        hidden=64,
        q_size=64,
        kv_size=16,
        intermediate=128,
        with_conv=with_conv,
        with_bias=with_bias,
        with_selector=True,
    )
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    expected_kv = [layer.self_attn.kv_proj_only(x) for layer in model.layers]
    lm_head_before = model.lm_head.weight.detach().clone()
    embed_before = model.embed_tokens.weight.detach().clone()
    fc_before = model.fc.weight.detach().clone()
    qkv_before = [
        layer.self_attn.qkv_proj.weight.detach().clone() for layer in model.layers
    ]

    # Hold external references to verify pruning never calls resize_(0).
    ext_mlp_weight = model.layers[0].mlp.gate_up_proj.weight
    ext_oproj_weight = model.layers[0].self_attn.o_proj.weight
    ext_mlp_nbytes = ext_mlp_weight.untyped_storage().nbytes()
    ext_oproj_nbytes = ext_oproj_weight.untyped_storage().nbytes()

    freed = prune_prefill_unused_dflash_weights(model)
    assert freed > 0

    # Underlying storages are never mutated via resize_(0); only model refs drop.
    assert ext_mlp_weight.untyped_storage().nbytes() == ext_mlp_nbytes
    assert ext_oproj_weight.untyped_storage().nbytes() == ext_oproj_nbytes
    assert model.candidate_selector is None

    # Kept and target-shared weights remain completely intact.
    assert torch.equal(model.lm_head.weight, lm_head_before)
    assert torch.equal(model.embed_tokens.weight, embed_before)
    assert torch.equal(model.fc.weight, fc_before)

    # PyTorch module/parameter traversal (used by direct_compile & twoshot) works.
    kept_param_names = [name for name, _ in model.named_parameters()]
    assert any("qkv_proj.weight" in n for n in kept_param_names)
    assert not any(".mlp." in n or ".o_proj." in n for n in kept_param_names)
    _ = list(model.named_buffers())
    _ = [list(parent.named_children()) for parent in model.modules()]

    # Per-layer qkv_proj stays whole and kv_proj_only is bit-exact.
    for layer, orig_qkv, (exp_k, exp_v) in zip(
        model.layers, qkv_before, expected_kv, strict=True
    ):
        assert layer.mlp is None
        assert layer.self_attn.o_proj is None
        assert layer.attention_conv is None
        assert layer.mlp_conv is None
        assert layer.self_attn.q_size == 64
        assert torch.equal(layer.self_attn.qkv_proj.weight, orig_qkv)
        got_k, got_v = layer.self_attn.kv_proj_only(x)
        assert torch.equal(got_k, exp_k)
        assert torch.equal(got_v, exp_v)


def test_coarse_prune_fails_closed_on_aliased_storage():
    model = _FakeDFlashDraftModel(num_layers=2, hidden=64, q_size=64, kv_size=16)
    # Alias a dropped candidate's weight storage with protected lm_head.
    model.layers[1].self_attn.o_proj.weight = nn.Parameter(
        model.lm_head.weight[:64, :64], requires_grad=False
    )
    freed = prune_prefill_unused_dflash_weights(model)
    assert freed == 0
    # Zero partial mutation when alias check trips.
    assert model.layers[0].mlp is not None
    assert model.layers[0].self_attn.o_proj is not None
    assert model.layers[1].self_attn.o_proj is not None
    assert model.candidate_selector is not None


def test_muse_spark_dflash2_coarse_byte_savings_math():
    """Verify Muse Spark DFlash2 5-layer coarse prune unreferences ~7.70 GiB."""
    # Exact Muse Spark DFlash2 dims (bf16 = 2 bytes):
    # hidden=8192, intermediate=28672, q_size=8192, kv_size=1024, 5 layers.
    # Coarse prune drops mlp (6.5625 GiB) + o_proj (0.625 GiB) = 7.1875 GiB,
    # plus grouped convs (0.3125 GiB) + candidate_selector (0.197 GiB) ~= 7.70 GiB.
    scale = 64
    h = 8192 // scale
    inter = 28672 // scale
    q_sz = 8192 // scale
    kv_sz = 1024 // scale
    model = _FakeDFlashDraftModel(
        num_layers=5,
        hidden=h,
        q_size=q_sz,
        kv_size=kv_sz,
        intermediate=inter,
        with_conv=False,
        with_bias=False,
        with_selector=False,
    )
    freed = prune_prefill_unused_dflash_weights(model)
    expected_scaled = 5 * 2 * (3 * h * inter + q_sz * h)
    assert freed == expected_scaled
    full_core_gib = (freed * scale * scale) / (1024**3)
    assert abs(full_core_gib - 7.1875) < 1e-6


@pytest.mark.parametrize(
    (
        "env_enabled",
        "disagg_mode",
        "role_switch",
        "pp_size",
        "pd_draft_prefill",
        "mk",
        "fp8_draft",
        "expected",
    ),
    [
        (False, "prefill", False, 8, False, False, False, False),
        (True, "prefill", False, 8, False, False, False, True),
        (True, "prefill", False, 1, False, False, False, False),
        (True, "decode", False, 8, False, False, False, False),
        (True, "null", False, 8, False, False, False, False),
        (True, "prefill", True, 8, False, False, False, False),
        (True, "prefill", False, 8, True, False, False, False),
        (True, "prefill", False, 8, False, True, False, False),
        (True, "prefill", False, 8, False, False, True, False),
    ],
)
def test_should_prune_guards(
    env_enabled: bool,
    disagg_mode: str,
    role_switch: bool,
    pp_size: int,
    pd_draft_prefill: bool,
    mk: bool,
    fp8_draft: bool,
    expected: bool,
):
    fake_disagg = SimpleNamespace(
        disaggregation_mode=disagg_mode,
        enable_pd_role_switch=role_switch,
    )
    fake_parallel = SimpleNamespace(pp_size=pp_size)
    with (
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.tpu_envs.SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS.get",
            return_value=env_enabled,
        ),
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.tpu_envs.SGLANG_TPU_PD_DECODE_DRAFT_PREFILL.get",
            return_value=pd_draft_prefill,
        ),
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.tpu_envs.SGLANG_TPU_DFLASH_FP8_DRAFT.get",
            return_value=fp8_draft,
        ),
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_disagg",
            return_value=fake_disagg,
        ),
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.get_parallel",
            return_value=fake_parallel,
        ),
        patch(
            "sglang_tpu.experimental.speculative.dflash.dflash_draft_worker.is_dflash2_megakernel_enabled",
            return_value=mk,
        ),
    ):
        assert should_prune_prefill_unused_dflash_weights() is expected


def test_prune_idempotent_and_ignores_non_dflash():
    model = _FakeDFlashDraftModel(num_layers=1)
    first = prune_prefill_unused_dflash_weights(model)
    second = prune_prefill_unused_dflash_weights(model)
    assert first > 0
    assert second == 0
    assert prune_prefill_unused_dflash_weights(nn.Linear(8, 8)) == 0
