# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for plugin-owned Quark MXFP4 schemes."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import Parameter

from sglang.srt.layers import quantization
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    _MXFP4_VALUES,
)
from sglang.srt.plugins import oot_classes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.moe.mxfp4_tpu_util import (
    pack_mxfp4_e5m2_scales,
    permute_mxfp4_k,
    prepare_tpu_mxfp4_moe_weights,
    prepare_tpu_mxfp4_vmem_fp8_scales,
)
from sglang_tpu.moe.pallas.fused_moe_decode import fused_moe_decode_op
from sglang_tpu.moe.pallas.fused_moe_decode.fused_moe_decode_op import (
    _prepare_fp8_routed_experts,
    _prepare_mxfp4_shared_expert,
    prepare_model_for_fused_moe_decode,
    prepare_moe_layer_for_fused_decode,
)
from sglang_tpu.moe.pallas.moe_tp_decode import op as moe_tp_decode_op
from sglang_tpu.moe.pallas.moe_tp_decode import permute_mxfp4_last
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


def _param(t: torch.Tensor) -> Parameter:
    return Parameter(t, requires_grad=False)


def _parallel(gather=None):
    return SimpleNamespace(
        tp_size=2,
        moe_ep_size=1,
        moe_ep_rank=0,
        pp_size=1,
        tp_group=SimpleNamespace(all_gather_object=gather),
    )


@contextlib.contextmanager
def _patch_decode_prep(parallel, prepare_fn, *, dist_init=False):
    with contextlib.ExitStack() as stack:
        for obj, attr, kw in (
            (
                fused_moe_decode_op,
                "is_fused_moe_decode_enabled",
                {"return_value": True},
            ),
            (fused_moe_decode_op, "get_parallel", {"return_value": parallel}),
            (moe_tp_decode_op, "moe_tp_layout_reason", {"return_value": None}),
            (moe_tp_decode_op, "prepare_moe_tp_decode", prepare_fn),
            (torch.distributed, "is_initialized", {"return_value": dist_init}),
        ):
            stack.enter_context(patch.object(obj, attr, **kw))
        yield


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

    def _assert_no_stash(self, mod):
        self.assertFalse(
            hasattr(mod, "mxfp4_weight") or hasattr(mod, "mxfp4_weight_scale")
        )

    def test_moe_tp_decode_reads_k_major_shared_expert(self):
        h, fs, u8 = 512, 256, torch.uint8
        gen = torch.Generator().manual_seed(0)
        shared = torch.nn.Module()
        for name, n, k in (("gate_up_proj", 2 * fs, h), ("down_proj", h, fs)):
            linear = torch.nn.Module()
            linear.weight = _param(
                torch.randint(0, 256, (n, k // 2), dtype=u8, generator=gen)
            )
            linear.weight_scale = _param(
                torch.randint(120, 129, (n, k // 32), dtype=u8, generator=gen)
            )
            with patch.object(
                quark_mxfp4, "is_fused_moe_decode_enabled", return_value=True
            ):
                TpuQuarkW4A4MXFP4(_WEIGHT, _INPUT).process_weights_after_loading(linear)
            setattr(shared, name, linear)
        sw1, ss1, sw2, ss2, e1, e2 = _prepare_mxfp4_shared_expert(shared)
        self.assertEqual(
            (tuple(ss1.shape), tuple(ss2.shape)), ((32, 2 * fs), (32, h // 4))
        )
        values = torch.tensor(_MXFP4_VALUES)
        for linear, w, s, es, k, n, is_gu in (
            (shared.gate_up_proj, sw1, ss1, e1, h, 2 * fs, True),
            (shared.down_proj, sw2, ss2, e2, fs, h, False),
        ):
            kb = k // 32
            w_raw = permute_mxfp4_k(permute_mxfp4_last(w) if is_gu else w)
            codes = torch.stack([w_raw & 0xF, w_raw >> 4], dim=1).reshape(k, n)
            s_flat = (
                s.reshape(n // s.shape[1], kb, -1).swapaxes(0, 1).reshape(kb, n)
                if s.shape[1] != n
                else s[:kb]
            )
            s_flat = permute_mxfp4_last(s_flat) if is_gu else s_flat
            scale = (
                torch.exp2((s_flat.int() >> 2).float()) * es.item()
            ).repeat_interleave(32, 0)
            self.assertTrue(
                torch.equal(values[codes.long()] * scale, linear.weight.t().float())
            )
            self._assert_no_stash(linear)
        self.assertIsNone(_prepare_mxfp4_shared_expert(torch.nn.Module()))
        # Packing failure on gate_up_proj must still clear down_proj scratch attrs.
        bad_shared = self._make_mxfp4_layer().shared_experts
        bad_shared.gate_up_proj.mxfp4_weight_scale[0, 0] = 113
        self.assertIsNone(_prepare_mxfp4_shared_expert(bad_shared))
        self._assert_no_stash(bad_shared.down_proj)

    def test_pack_mxfp4_scales_drift_fold_and_rejections(self):
        u8, f32 = torch.uint8, torch.float32
        e = torch.tensor([[128, 127], [115, 120]], dtype=u8)
        packed, exp_s = pack_mxfp4_e5m2_scales(e)
        self.assertEqual(
            (tuple(packed.shape), exp_s.item()), ((32, 2), 2.0 ** (115 - 127))
        )
        self.assertTrue(
            torch.equal(packed[:2], torch.tensor([[13, 12], [0, 5]], dtype=u8) << 2)
        )
        self.assertTrue(torch.all(packed[2:] == 0))
        sf = torch.exp2(e.float() - 127.0)
        drift = torch.tensor([[1 + 6.24e-7, 1 - 6.24e-7], [1 - 6.24e-7, 1.0]])
        pb, eb = pack_mxfp4_e5m2_scales(torch.stack([sf * drift, torch.zeros_like(sf)]))
        self.assertTrue(torch.equal(pb[0], packed) and eb[0].item() == exp_s.item())
        self.assertTrue(torch.all(pb[1] == 0) and eb[1].item() == 0.0)
        for shape, allow_fold, want in (
            ((31, 2), True, (32, 2)),
            ((32, 2), True, (32, 2)),
            ((48, 512), True, (64, 512)),
            ((8, 512), True, (32, 128)),
            ((8, 512), False, (32, 512)),
            ((8, 256), True, (32, 256)),
        ):
            s_out, _ = pack_mxfp4_e5m2_scales(
                torch.full(shape, 127, dtype=u8), allow_fold=allow_fold
            )
            self.assertEqual(tuple(s_out.shape), want)
        for a, b in ((128, 114), (14, 0), (13, 13), (255, 250), (0, 0)):
            self.assertIsNone(
                pack_mxfp4_e5m2_scales(torch.tensor([[a], [b]], dtype=u8))
            )
        for a in (1.5, -1.0, float("nan"), float("inf"), torch.finfo(f32).max, 0.0):
            self.assertIsNone(pack_mxfp4_e5m2_scales(torch.tensor([[a], [1.0]])))
        self.assertIsNone(pack_mxfp4_e5m2_scales(torch.tensor([[1e-45], [2.0**-120]])))
        self.assertIsNone(
            pack_mxfp4_e5m2_scales(torch.ones((2, 1), dtype=torch.bfloat16))
        )
        for empty in ((0, 128), (32, 0)):
            self.assertIsNone(pack_mxfp4_e5m2_scales(torch.empty(empty, dtype=u8)))

    def _make_mxfp4_layer(self, s1_blocks=16, s1_dtype=torch.float32, shared_s_cols=16):
        layer, experts, shared = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        layer.allow_tpu_fused_moe_decode = True
        experts.w13_weight = _param(torch.zeros((2, 256, 512), dtype=torch.uint8))
        experts.w2_weight = _param(torch.zeros((2, 128, 512), dtype=torch.uint8))
        experts.w13_weight_scale = _param(
            torch.ones((2, s1_blocks, 1, 512), dtype=s1_dtype)
        )
        experts.w2_weight_scale = _param(torch.ones((2, 8, 1, 512)))
        for name, n, k, s_cols in (
            ("gate_up_proj", 512, 512, shared_s_cols),
            ("down_proj", 512, 256, 8),
        ):
            lin = torch.nn.Module()
            lin.mxfp4_weight = torch.zeros((n, k // 2), dtype=torch.uint8)
            lin.mxfp4_weight_scale = torch.full((n, s_cols), 127, dtype=torch.uint8)
            setattr(shared, name, lin)
        layer.experts, layer.shared_experts = experts, shared
        return layer

    def test_prepare_mxfp4_guards_and_tp_agreement(self):
        gather = Mock(side_effect=lambda ok: [ok, False])

        def _fake_prepare(_moe, exp, _scale, _limit):
            exp.register_buffer(
                "_fmt_rank", torch.zeros(1, dtype=torch.int32), persistent=False
            )
            return 64

        layer = self._make_mxfp4_layer()
        self.assertTrue(prepare_tpu_mxfp4_vmem_fp8_scales(layer.experts))
        with _patch_decode_prep(
            _parallel(gather), {"side_effect": _fake_prepare}, dist_init=True
        ):
            # Unprepared f32/bf16 routed scales are rejected by fused decode.
            for kw in ({}, {"s1_blocks": 8}, {"s1_dtype": torch.bfloat16}):
                self.assertFalse(
                    _prepare_fp8_routed_experts(self._make_mxfp4_layer(**kw).experts)
                )
            self.assertIsNone(
                _prepare_mxfp4_shared_expert(
                    self._make_mxfp4_layer(shared_s_cols=8).shared_experts
                )
            )
            self.assertFalse(prepare_moe_layer_for_fused_decode(layer))
            extra = torch.nn.Module()
            extra.mxfp4_weight = torch.zeros(1, dtype=torch.uint8)
            extra.mxfp4_weight_scale = torch.zeros(1, dtype=torch.uint8)
            prepare_model_for_fused_moe_decode(extra)
        gather.assert_called_once_with(True)
        self.assertFalse(layer.experts._fmd_routed_prepared)
        self.assertEqual(set(layer.experts._buffers), set())
        self._assert_no_stash(extra)

    def test_prepare_mxfp4_vmem_fp8_scales_and_decode_roundtrip(self):
        exp = self._make_mxfp4_layer().experts
        e1 = torch.full((2, 16, 1, 512), 127, dtype=torch.int32)
        e1[0, 0, :, 0], e1[0, 1, :, 0] = 128, 115  # spread 13 (exact in e5m2)
        orig_s1 = torch.exp2(e1.float() - 127.0)
        orig_s1[1] = 0.0  # all-zero expert
        exp.w13_weight_scale = _param(orig_s1.clone())
        orig_w1 = exp.w13_weight.data.clone()
        orig_w1[0, 1, 0] = 0x5A
        exp.w13_weight = _param(orig_w1.clone())
        self.assertTrue(prepare_tpu_mxfp4_vmem_fp8_scales(exp))
        self.assertEqual(exp.w13_weight_scale.dtype, torch.uint8)
        self.assertEqual(tuple(exp.w13_weight_scale.shape), (2, 32, 512))
        self.assertEqual(tuple(exp.w2_weight_scale.shape), (2, 32, 128))
        self.assertEqual(tuple(exp.w13_vmem_channel_scale.shape), (2,))
        self.assertEqual(exp.w13_vmem_channel_scale[1].item(), 0.0)
        want_w1 = permute_mxfp4_last(permute_mxfp4_k(orig_w1))
        self.assertTrue(torch.equal(exp.w13_weight.data, want_w1))
        ch_before = exp.w13_vmem_channel_scale.data.clone()
        self.assertTrue(prepare_tpu_mxfp4_vmem_fp8_scales(exp))  # idempotent
        self.assertTrue(torch.equal(exp.w13_vmem_channel_scale.data, ch_before))
        self.assertTrue(torch.equal(exp.w13_weight.data, want_w1))
        # Rejecting w2 (spread > 13) or K=768 (K>512, K%512!=0) leaves w13 untouched.
        for kind in ("spread14", "k768"):
            bad_exp = self._make_mxfp4_layer().experts
            if kind == "spread14":
                bad_exp.w2_weight_scale.data[0, 0, 0, 0] = 2.0**14
            else:
                bad_exp.w2_weight = _param(
                    torch.zeros((2, 384, 512), dtype=torch.uint8)
                )
                bad_exp.w2_weight_scale = _param(torch.ones((2, 24, 1, 512)))
            s1_before = bad_exp.w13_weight_scale.data.clone()
            self.assertFalse(prepare_tpu_mxfp4_vmem_fp8_scales(bad_exp))
            self.assertFalse(hasattr(bad_exp, "w13_vmem_channel_scale"))
            self.assertTrue(torch.equal(bad_exp.w13_weight_scale.data, s1_before))
        tp_exp = self._make_mxfp4_layer().experts
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=_parallel(lambda ok: [ok, False]),
            ),
        ):
            self.assertFalse(prepare_tpu_mxfp4_vmem_fp8_scales(tp_exp))
        self.assertFalse(hasattr(tp_exp, "w13_vmem_channel_scale"))
        # Decode prep reuses w13/w2 uint8 scales directly and packs exp scalars.
        dec_layer = self._make_mxfp4_layer()
        dec_exp = dec_layer.experts
        dec_exp.w13_weight_scale.data[0, 0, 0, 0] = 8.0
        self.assertTrue(prepare_tpu_mxfp4_vmem_fp8_scales(dec_exp))
        with _patch_decode_prep(_parallel(), {"return_value": 64}):
            self.assertTrue(prepare_moe_layer_for_fused_decode(dec_layer))
        self.assertFalse(hasattr(dec_exp, "_fmd_w1_scale"))
        self.assertEqual(tuple(dec_exp._fmd_mxfp4_scales.shape), (6,))
        self.assertEqual(dec_exp._fmd_mxfp4_scales[0].item(), 2.0 ** (3 - 13))
        # Reloading MoE weights must drop stale packed channel/decode scale buffers.
        dec_exp.moe_runner_config = SimpleNamespace(activation="silu", is_gated=True)
        dec_exp._fmd_routed_prepared = True
        native = (orig_w1, orig_s1, None, dec_exp.w2_weight.data, orig_s1[:, :8], None)
        with patch(
            "sglang_tpu.moe.mxfp4_tpu_util.process_mxfp4_moe_weights_native",
            return_value=native,
        ):
            prepare_tpu_mxfp4_moe_weights(dec_exp, with_bias=False)
        self.assertFalse(hasattr(dec_exp, "w13_vmem_channel_scale"))
        self.assertFalse(hasattr(dec_exp, "_fmd_mxfp4_scales"))
        self.assertFalse(dec_exp._fmd_routed_prepared)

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
