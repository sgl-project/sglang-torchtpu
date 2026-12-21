# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for plugin-owned Quark MXFP4 schemes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import Parameter

from sglang.srt.layers import quantization
from sglang.srt.plugins import oot_classes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.quantization import quark_mxfp4
from sglang_tpu.quantization.quark_mxfp4 import (
    TpuQuarkConfig,
    TpuQuarkW4A4MXFP4,
    TpuQuarkW4A4MXFp4MoE,
    register_quark_mxfp4_methods,
)
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MXFP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "group_size": 32,
    "scale_format": "e8m0",
}
_WEIGHT = {**_MXFP4, "is_dynamic": False}
_INPUT = {**_MXFP4, "is_dynamic": True}


def _quark_config() -> TpuQuarkConfig:
    return TpuQuarkConfig(
        quant_config={
            "global_quant_config": {
                "weight": _WEIGHT,
                "input_tensors": _INPUT,
                "output_tensors": None,
                "bias": None,
            },
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "exclude": ["lm_head"],
            "packed_modules_mapping": {},
        },
        is_prequantized=True,
    )


class TestTpuQuarkMxfp4Methods(unittest.TestCase):
    def setUp(self):
        for registry in (oot_classes._OOT_REPLACEMENTS, oot_classes._OOT_BASES):
            patcher = patch.dict(registry, clear=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_quark_config_builds_tpu_schemes(self):
        register_quark_mxfp4_methods()
        with patch.object(quantization, "current_platform", TpuSRTPlatform()):
            config_cls = quantization.get_quantization_config("quark")
        self.assertIs(config_cls, TpuQuarkConfig)
        config = _quark_config()
        module = torch.nn.Module()
        # get_linear_scheme also runs the capability gate that TPU cannot answer.
        linear = config.get_linear_scheme(module, "layers.3.mlp.shared_experts")
        moe = config.get_moe_scheme(
            module, "layers.3.mlp.experts", quantize_shared_expert_online=False
        )
        self.assertIs(type(linear), TpuQuarkW4A4MXFP4)
        self.assertIs(type(moe), TpuQuarkW4A4MXFp4MoE)

    def test_fp8_dense_scheme_is_refused(self):
        fp8 = {"dtype": "fp8_e4m3", "qscheme": "per_channel"}
        layer_config = {
            "weight": {**fp8, "is_dynamic": False},
            "input_tensors": {**fp8, "is_dynamic": True},
        }
        # TPU has no replacement for the in-tree W8A8 FP8 dense scheme.
        with self.assertRaisesRegex(NotImplementedError, "No quark compatible"):
            _quark_config()._get_scheme_from_config(layer_config)

    def test_linear_dequantizes_to_bf16_and_applies(self):
        n, k = 4, 64
        layer = torch.nn.Module()
        # 0x31 packs E2M1 codes 1 (0.5, even k) and 3 (1.5, odd k); the two
        # 32-wide blocks scale by e8m0 128 (2.0) and 129 (4.0).
        layer.weight = Parameter(
            torch.full((n, k // 2), 0x31, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = Parameter(
            torch.tensor([[128, 129]] * n, dtype=torch.uint8), requires_grad=False
        )
        scheme = TpuQuarkW4A4MXFP4(_WEIGHT, _INPUT)
        scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        want = torch.tensor([1.0, 3.0] * 16 + [2.0, 6.0] * 16).expand(n, k)
        self.assertTrue(torch.equal(layer.weight.float(), want))
        self.assertIsNone(layer.weight_scale)
        x = torch.ones((2, 3, k), dtype=torch.bfloat16)
        bias = torch.ones(n, dtype=torch.bfloat16)
        out = scheme.apply_weights(layer, x, bias=bias)
        self.assertEqual(tuple(out.shape), (2, 3, n))
        # Integer partial sums below 256 are exact in bf16.
        self.assertTrue(torch.all(out == want[0].sum() + 1))

    def test_moe_applies_through_pallas_bridge(self):
        scheme = TpuQuarkW4A4MXFp4MoE(_WEIGHT, _INPUT)
        config = SimpleNamespace(
            activation="silu",
            apply_router_weight_on_input=False,
            no_combine=False,
            swiglu_limit=10.0,
        )
        with patch.object(quark_mxfp4, "_register_fused_moe_op") as register_op:
            scheme.create_moe_runner(torch.nn.Module(), config)
        register_op.assert_called_once_with()
        with patch.object(quark_mxfp4, "get_moe_runner_backend") as backend:
            backend.return_value.is_pallas_tpu_fused_rs.return_value = True
            with self.assertRaises(NotImplementedError):
                scheme.create_moe_runner(torch.nn.Module(), config)
        # No runner: core treats the scheme as a direct standard-TopK kernel.
        self.assertIsNone(scheme.get_moe_runner_backend(None))
        layer, dispatch = object(), object()
        with patch.object(
            quark_mxfp4, "apply_tpu_nvfp4_moe", return_value="ok"
        ) as apply_mock:
            self.assertEqual(scheme.apply_weights(layer, dispatch), "ok")
        apply_mock.assert_called_once_with(
            layer=layer,
            dispatch_output=dispatch,
            activation="silu",
            apply_router_weight_on_input=False,
            no_combine=False,
            use_fused_rs=False,
            swiglu_limit=10.0,
        )


if __name__ == "__main__":
    unittest.main()
