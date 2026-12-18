"""Inkling2 expert loading narrows to the EP rank's experts before converting them."""

import types
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import torch

from sglang.test.test_utils import CustomTestCase

E, EP, N, K = (
    8,
    4,
    256,
    256,
)  # w13 rows N = 2 * intermediate (interleaved gate/up); N, K: whole FP8 blocks


def _model(precision, ep_rank):
    import sglang_tpu.models.inkling2_small.model as m

    self = types.SimpleNamespace(
        text_config=types.SimpleNamespace(n_routed_experts=E),
        quant_config=types.SimpleNamespace(expert_precision=lambda prefix: precision),
        _pending={},
    )
    for fn in ("_load_experts", "_load_packed_nvfp4"):
        setattr(
            self,
            fn,
            types.MethodType(getattr(m.Inkling2ForConditionalGeneration, fn), self),
        )
    parallel = types.SimpleNamespace(moe_ep_size=EP, moe_ep_rank=ep_rank)
    return m, self, mock.patch.object(m, "get_parallel", return_value=parallel)


class TestInkling2ExpertLoad(CustomTestCase):
    prefix = "llm.layers.0.mlp.experts."

    def test_capture_uses_dispatched_ids_and_masks_padding(self):
        m, _, _ = _model("bf16", 0)
        layer = types.SimpleNamespace(
            layer_id=5,
            num_experts=3,
            top_k=2,
            route_scale=8.0,
            gate=types.SimpleNamespace(weight=torch.eye(3)),
            selection_bias=torch.tensor([0.0, 1.0, 0.0]),
            experts=lambda x, topk: topk,
        )
        layer._route = types.MethodType(m.Inkling2MoE._route, layer)
        x = torch.tensor([[2.0, -1.0, 1.0], [0.0, 1.0, 2.0]])
        with mock.patch.object(m, "get_global_experts_capturer") as capture:
            result = m.Inkling2MoE.forward(layer, x, torch.tensor(1))
        ids = torch.tensor([[1, 0], [-1, -1]], dtype=torch.int32)
        torch.testing.assert_close(result.topk_ids, ids)
        torch.testing.assert_close(result.topk_weights[1], torch.zeros(2))
        scores = x[0, [1, 0]].sigmoid()
        torch.testing.assert_close(result.topk_weights[0], scores / scores.sum() * 8)
        capture.return_value.capture.assert_called_once_with(
            layer_id=5, topk_indices=result.topk_ids
        )

    def test_partial_ici_update_keeps_disk_validation(self):
        key = self.prefix + "w13_weight"
        for ep_rank in (0, 1):
            with self.subTest(ep_rank=ep_rank):
                m, model, patch = _model("bf16", ep_rank)
                param = torch.empty(E // EP, N, K, dtype=torch.bfloat16)
                model.named_parameters = lambda: [
                    (key, param),
                    ("llm.norm.weight", torch.ones(K)),
                ]
                model.modules = lambda: []
                weight = torch.randn_like(param)
                update = [("model." + key, weight)]
                load = m.Inkling2ForConditionalGeneration.load_weights
                with patch:
                    load(model, m.shared_slice.SharedSliceBucket(update))
                    torch.testing.assert_close(param, m._deinterleave_gate_up(weight))
                    with self.assertRaisesRegex(RuntimeError, "missing"):
                        load(model, update)

    def test_partial_ici_update_rejects_quantized_experts_and_unknown_keys(self):
        key = self.prefix + "w13_weight"
        for precision in ("mxfp8", "nvfp4_packed"):
            with self.subTest(precision=precision):
                m, model, patch = _model(precision, 1)
                param = torch.empty(E // EP, N, K, dtype=torch.bfloat16)
                model.named_parameters = lambda: [(key, param)]
                model.modules = lambda: []
                update = m.shared_slice.SharedSliceBucket(
                    [("model." + key, torch.zeros_like(param))]
                )
                with patch, self.assertRaisesRegex(ValueError, "BF16 experts"):
                    m.Inkling2ForConditionalGeneration.load_weights(model, update)
                self.assertEqual(model._pending, {})

        m, model, patch = _model("bf16", 0)
        model.named_parameters = lambda: []
        model.modules = lambda: []
        load = m.Inkling2ForConditionalGeneration.load_weights
        with patch:
            with self.assertRaisesRegex(ValueError, "Unrecognized checkpoint tensor"):
                load(
                    model,
                    m.shared_slice.SharedSliceBucket(
                        [("lm_head.weight", torch.zeros(1))]
                    ),
                )
            load(
                model,
                m.shared_slice.SharedSliceBucket(
                    [
                        ("mtp.head.weight", torch.zeros(1)),
                        ("model.visual.weight", torch.zeros(1)),
                    ]
                ),
            )

    def test_mxfp8_matches_convert_then_slice(self):
        g = torch.Generator().manual_seed(0)
        weight = (torch.randn(E, N, K, generator=g) * 3).to(torch.float8_e4m3fn)
        scale = torch.randint(120, 134, (E, N, K // 32), generator=g, dtype=torch.uint8)
        for rank in range(EP):
            m, model, patch = _model("mxfp8", rank)
            local = E // EP
            params = {
                self.prefix + "w13_weight": torch.empty(
                    local, N, K, dtype=torch.float8_e4m3fn
                ),
                self.prefix + "w13_weight_scale_inv": torch.empty(
                    local, N // m.FP8_BLOCK[0], K // m.FP8_BLOCK[1]
                ),
            }
            loaded = set()
            with patch:
                model._load_experts(
                    params, self.prefix + "w13_weight_scale", scale, loaded
                )
                model._load_experts(params, self.prefix + "w13_weight", weight, loaded)
                full = m._deinterleave_gate_up(m._dequant_mxfp8(weight, scale))
                want_w, want_s = m._quant_block_fp8(
                    full[rank * local : (rank + 1) * local]
                )
            self.assertEqual(loaded, set(params))
            self.assertTrue(
                torch.equal(
                    params[self.prefix + "w13_weight"].view(torch.uint8),
                    want_w.view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(params[self.prefix + "w13_weight_scale_inv"], want_s)
            )
            self.assertEqual(model._pending, {})

    def test_packed_nvfp4_matches_slice_of_full(self):
        g = torch.Generator().manual_seed(1)
        weight = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.uint8)
        amax = torch.rand(E, generator=g) + 0.5
        den = torch.tensor([2688.0])
        for rank in range(EP):
            m, model, patch = _model("nvfp4_packed", rank)
            local = E // EP
            params = {
                self.prefix + "w13_weight": torch.empty(
                    local, N, K // 2, dtype=torch.uint8
                ),
                self.prefix + "w13_weight_scale_2": torch.empty(local, 2),
            }
            loaded = set()
            with patch:
                model._load_experts(params, self.prefix + "w13_weight", weight, loaded)
                model._load_experts(
                    params, self.prefix + "w13_weight_amax", amax, loaded
                )
                model._load_experts(
                    params,
                    self.prefix + "w13_weight_outer_scale_denominator",
                    den,
                    loaded,
                )
                want = m._deinterleave_gate_up(weight)[
                    rank * local : (rank + 1) * local
                ]
            sl = slice(rank * local, (rank + 1) * local)
            self.assertTrue(torch.equal(params[self.prefix + "w13_weight"], want))
            self.assertTrue(
                torch.equal(
                    params[self.prefix + "w13_weight_scale_2"],
                    (amax[sl] / 2688.0)[:, None].expand(-1, 2),
                )
            )


class TestTpuInkling2QuantConfig(CustomTestCase):
    def test_nvfp4_experts_use_the_plugin_fp4_method(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang_tpu.models.inkling2_small.quant import TpuInkling2QuantConfig
        from sglang_tpu.quantization.modelopt_fp4 import (
            TpuModelOptCompatibleFp4Config,
            TpuModelOptNvFp4FusedMoEMethod,
        )

        config = TpuInkling2QuantConfig({"model": {"parameter_groups": []}})
        self.assertIsInstance(config._fp4_config, TpuModelOptCompatibleFp4Config)
        config.nvfp4_weights.add("model.llm.layers.0.mlp.experts.w13_weight")
        method = config.get_quant_method(
            mock.Mock(spec=FusedMoE), "model.layers.0.mlp.experts"
        )
        self.assertIsInstance(method, TpuModelOptNvFp4FusedMoEMethod)
        self.assertIs(method.quant_config, config._fp4_config)


if __name__ == "__main__":
    unittest.main()
