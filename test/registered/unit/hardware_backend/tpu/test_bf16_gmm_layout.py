"""GPT-OSS bf16 experts in the TPU gmm_v2 layout, and back before a weight reload (CPU only)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types
import unittest
from unittest import mock

import msgspec
import torch
from parameterized import parameterized
from torch.nn.parameter import Parameter

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.quantization.moe import TpuUnquantizedFusedMoEMethod
from sglang_tpu.rl import bf16_gmm_layout
from sglang_tpu.rl.bf16_gmm_layout import _EXPERT_PARAMS

EXPERTS, HIDDEN, INTER, PADDED_INTER = 2, 40, 24, 128
ALPHA, LIMIT = 1.702, 7.0


def _gpt_oss_layer() -> types.SimpleNamespace:
    """Checkpoint-layout experts as the FusedMoE weight loader writes them: hidden and
    intermediate not lane-aligned, gate/up interleaved, with biases."""
    g = torch.Generator().manual_seed(0)
    rand = lambda *shape, dtype: Parameter(
        torch.randn(*shape, generator=g).to(dtype), requires_grad=False
    )
    layer = types.SimpleNamespace(
        w13_weight=rand(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.bfloat16),
        w13_weight_bias=rand(EXPERTS, 2 * INTER, dtype=torch.float32),
        w2_weight=rand(EXPERTS, HIDDEN, INTER, dtype=torch.bfloat16),
        w2_weight_bias=rand(EXPERTS, HIDDEN, dtype=torch.float32),
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        moe_runner_config=types.SimpleNamespace(
            activation="swigluoai", gate_up_interleaved=True
        ),
        bf16_gmm_layout_applied=False,
        tpu_gmm_pad=None,
    )
    return layer


def _swigluoai(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate, up = gate.clamp(max=LIMIT), up.clamp(-LIMIT, LIMIT)
    return (up + 1) * gate * torch.sigmoid(ALPHA * gate)


def _checkpoint_expert(layer, e: int, x: torch.Tensor) -> torch.Tensor:
    h = x @ layer.w13_weight[e].double().T + layer.w13_weight_bias[e].double()
    act = _swigluoai(h[:, 0::2], h[:, 1::2])
    return act @ layer.w2_weight[e].double().T + layer.w2_weight_bias[e].double()


def _gmm_expert(layer, e: int, x: torch.Tensor) -> torch.Tensor:
    w13, w2 = layer.w13_weight[e].double(), layer.w2_weight[e].double()
    x = torch.nn.functional.pad(x, (0, w13.shape[0] - x.shape[1]))
    h = x @ w13 + layer.w13_weight_bias[e, 0].double()
    gate, up = h.chunk(2, dim=-1)
    out = _swigluoai(gate, up) @ w2 + layer.w2_weight_bias[e, 0].double()
    return out[:, :HIDDEN]


class TestBf16GmmLayout(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(
            bf16_gmm_layout, "gmm_padded_intermediate", return_value=PADDED_INTER
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_gmm_layout_computes_the_checkpoint_experts(self):
        """The de-interleave and both zero pads must leave every expert's output unchanged."""
        layer = _gpt_oss_layer()
        torch.manual_seed(0)
        inputs = [torch.randn(3, HIDDEN, dtype=torch.float64) for _ in range(EXPERTS)]
        expected = [_checkpoint_expert(layer, e, inputs[e]) for e in range(EXPERTS)]

        method = TpuUnquantizedFusedMoEMethod()
        method.process_weights_after_loading(layer)

        self.assertEqual(
            tuple(layer.w13_weight.shape), (EXPERTS, 128, 2 * PADDED_INTER)
        )
        for e in range(EXPERTS):
            torch.testing.assert_close(_gmm_expert(layer, e, inputs[e]), expected[e])
        # torch_tpu relays out a parameter that views a differently shaped buffer at every call
        for name in _EXPERT_PARAMS:
            self.assertIsNone(getattr(layer, name).data._base, name)

    def test_restore_gives_the_loader_its_checkpoint_layout_back(self):
        """An RL reload writes the checkpoint layout into the same Parameters, which the
        engine's compiled graphs hold; the round trip must be exact."""
        layer = _gpt_oss_layer()
        params = [getattr(layer, name) for name in _EXPERT_PARAMS]
        originals = [p.data.clone() for p in params]

        method = TpuUnquantizedFusedMoEMethod()
        method.process_weights_after_loading(layer)
        method.restore_weights_before_loading(layer)

        for name, param, original in zip(_EXPERT_PARAMS, params, originals):
            self.assertIs(getattr(layer, name), param, name)
            torch.testing.assert_close(param.data, original, rtol=0, atol=0)

    @parameterized.expand(
        [
            # a failed update_weights_from_disk rolls back by restoring again
            ("restore_twice", ("prepare", "restore", "restore"), False),
            # a retried end_weight_update post-processes layers it already finished
            ("prepare_twice", ("prepare", "prepare"), True),
        ]
    )
    def test_a_repeated_call_is_a_no_op(self, _name, calls, in_gmm_layout):
        """Rollback and retry paths repeat a step; the repeat must not transform the
        weights a second time."""
        method = TpuUnquantizedFusedMoEMethod()
        steps = {
            "prepare": method.process_weights_after_loading,
            "restore": method.restore_weights_before_loading,
        }
        expected, layer = _gpt_oss_layer(), _gpt_oss_layer()
        if in_gmm_layout:
            method.process_weights_after_loading(expected)

        for call in calls:
            steps[call](layer)

        for name in _EXPERT_PARAMS:
            torch.testing.assert_close(
                getattr(layer, name).data,
                getattr(expected, name).data,
                rtol=0,
                atol=0,
                msg=name,
            )

    def test_matches_the_mxfp4_checkpoints_layout(self):
        """GPT-OSS's MXFP4 checkpoint is laid out by core's copy of this layout after
        dequantization; the two copies must not drift apart."""
        from sglang.srt.layers.quantization.mxfp4_tensor import MXFP4QuantizeUtil
        from sglang_tpu.moe.mxfp4_tpu_util import (
            process_mxfp4_moe_weights_bf16,
        )

        hidden, inter = 96, 64
        g = torch.Generator().manual_seed(0)
        packed = lambda *shape: torch.randint(
            0, 256, shape, dtype=torch.uint8, generator=g
        )
        scales = lambda *shape: torch.randint(
            120, 134, shape, dtype=torch.uint8, generator=g
        )
        w13, w13_scale = (
            packed(EXPERTS, 2 * inter, hidden // 2),
            scales(EXPERTS, 2 * inter, hidden // 32),
        )
        w2, w2_scale = (
            packed(EXPERTS, hidden, inter // 2),
            scales(EXPERTS, hidden, inter // 32),
        )
        w13_bias = torch.randn(EXPERTS, 2 * inter, generator=g, dtype=torch.bfloat16)
        w2_bias = torch.randn(EXPERTS, hidden, generator=g, dtype=torch.bfloat16)
        dequant = lambda q, s: MXFP4QuantizeUtil.dequantize(
            quantized_data=q, scale=s, dtype=torch.bfloat16, block_sizes=[32]
        )

        core = process_mxfp4_moe_weights_bf16(
            w13,
            w13_scale,
            w13_bias,
            w2,
            w2_scale,
            w2_bias,
            w13_interleaved=True,
            padded_intermediate=PADDED_INTER,
        )
        plugin = bf16_gmm_layout.to_gmm_layout(
            bf16_gmm_layout.GmmExperts(
                w13=dequant(w13, w13_scale),
                w13_bias=w13_bias,
                w2=dequant(w2, w2_scale),
                w2_bias=w2_bias,
            ),
            interleaved=True,
            padded_intermediate=PADDED_INTER,
        )

        for name, want, got in zip(
            ("w13", "w13_bias", "w2", "w2_bias"), core, msgspec.structs.astuple(plugin)
        ):
            self.assertEqual(got.dtype, want.dtype, name)
            torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)

    def test_other_moe_layers_keep_cores_layout(self):
        """Only gpt-oss's swigluoai experts take bf16_gmm_layout; stubs without activation do not."""
        self.assertFalse(
            bf16_gmm_layout.uses_bf16_gmm_layout(
                types.SimpleNamespace(
                    moe_runner_config=types.SimpleNamespace(activation="silu")
                )
            )
        )
        self.assertFalse(
            bf16_gmm_layout.uses_bf16_gmm_layout(
                types.SimpleNamespace(
                    moe_runner_config=types.SimpleNamespace(is_gated=True)
                )
            )
        )
        self.assertFalse(bf16_gmm_layout.uses_bf16_gmm_layout(torch.nn.Module()))

    def test_gpt_oss_bf16_ep_hook_slices_full_and_keeps_local(self):
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS
        from sglang_tpu.rl.gpt_oss_bf16_ep import slice_bf16_experts_for_ep

        self.assertIn(
            (
                "sglang.srt.models.gpt_oss.GptOssForCausalLM._load_normal_weights",
                slice_bf16_experts_for_ep,
                HookType.AROUND,
            ),
            HOOKS,
        )

        experts = torch.nn.Module()
        experts.num_experts = 8
        experts.num_local_experts = 2
        experts._expert_storage_rank = 2
        experts.moe_tp_rank = 1

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.model.layers[0].mlp = torch.nn.Module()
        model.model.layers[0].mlp.experts = experts

        full_w = torch.arange(8 * 4 * 6, dtype=torch.bfloat16).reshape(8, 4, 6)
        local_w = torch.arange(2 * 6 * 4, dtype=torch.bfloat16).reshape(2, 6, 4)
        down_bias = torch.ones(8, 4, dtype=torch.bfloat16)

        captured = {}

        def fake_load(_self, weights):
            captured.update(dict(weights))

        slice_bf16_experts_for_ep(
            fake_load,
            model,
            [
                ("model.layers.0.mlp.experts.gate_up_proj", full_w),
                ("model.layers.0.mlp.experts.down_proj", local_w),
                ("model.layers.0.mlp.experts.down_proj_bias", down_bias),
            ],
        )

        torch.testing.assert_close(
            captured["model.layers.0.mlp.experts.gate_up_proj"], full_w[4:6]
        )
        torch.testing.assert_close(
            captured["model.layers.0.mlp.experts.down_proj"], local_w
        )
        torch.testing.assert_close(
            captured["model.layers.0.mlp.experts.down_proj_bias"],
            torch.zeros(2, 4, dtype=torch.bfloat16),
        )
        # Caller's down_bias must not be mutated in place
        torch.testing.assert_close(down_bias, torch.ones(8, 4, dtype=torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
