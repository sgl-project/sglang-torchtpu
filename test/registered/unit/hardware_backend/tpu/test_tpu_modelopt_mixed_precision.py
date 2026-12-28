# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TPU ModelOpt MIXED_PRECISION dispatch and EP-local NVFP4 MoE."""

import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp8KVCacheMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import ep_local_expert_reader
from sglang_tpu.quantization.dense_fp8 import TpuDenseFp8LinearMethod
from sglang_tpu.quantization.modelopt_fp4 import (
    TpuModelOptCompatibleFp4Config,
    TpuModelOptMixedPrecisionConfig,
    TpuModelOptNvFp4FusedMoEMethod,
)
from sglang_tpu.quantization.moe import TpuFp8MoEMethod

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PACKED_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}

_MIXED_LAYERS = {
    "model.layers.0.linear_attn.conv1d": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_b": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_a": {"quant_algo": "FP8"},
    "model.layers.0.self_attn.o_proj": {"quant_algo": "FP8"},
    "model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
    "mtp.layers.0.self_attn.o_proj": {"quant_algo": "NVFP4", "group_size": 16},
}


def _flat_config(**overrides) -> dict:
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
        "ignore": ["mtp*", "mtp.layers.0*"],
        "quantized_layers": dict(_MIXED_LAYERS),
        "packed_modules_mapping": dict(_PACKED_MAPPING),
        **overrides,
    }


def _nested_config(**quant_overrides) -> dict:
    return {
        "producer": {"name": "modelopt", "version": "0.42.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": dict(_MIXED_LAYERS),
            "exclude_modules": ["mtp*", "mtp.layers.0*"],
            **quant_overrides,
        },
        "packed_modules_mapping": dict(_PACKED_MAPPING),
    }


class TestTpuModelOptMixedPrecisionConfig(CustomTestCase):
    def test_from_config_parses_flat_nested_and_string_kv_scheme(self):
        for name, raw in (
            ("flat_dict_kv", _flat_config()),
            ("flat_str_kv", _flat_config(kv_cache_scheme="FP8")),
            ("nested_hf_quant", _nested_config()),
        ):
            with self.subTest(format=name):
                cfg = TpuModelOptMixedPrecisionConfig.from_config(raw)
                self.assertEqual(cfg.kv_cache_quant_algo, "FP8")
                self.assertEqual(cfg.exclude_modules, ["mtp*", "mtp.layers.0*"])
                self.assertIsInstance(cfg.nvfp4_config, TpuModelOptCompatibleFp4Config)
                self.assertEqual(cfg.nvfp4_config.group_size, 16)
                self.assertTrue(cfg.nvfp4_config.global_scale)
                self.assertTrue(cfg.fp8_linear_config.is_checkpoint_fp8_serialized)
                self.assertEqual(cfg.fp8_linear_config.activation_scheme, "static")
                self.assertIsNone(cfg.fp8_linear_config.weight_block_size)

    def test_string_kv_cache_scheme_handles_none_and_unknown_safely(self):
        attn = mock.Mock(spec=RadixAttention)
        for raw_scheme in ("", "none", "NONE", "auto", "AUTO"):
            with self.subTest(kv_cache_scheme=raw_scheme):
                gpu_cfg = ModelOptMixedPrecisionConfig.from_config(
                    _flat_config(kv_cache_scheme=raw_scheme)
                )
                tpu_cfg = TpuModelOptMixedPrecisionConfig.from_config(
                    _flat_config(kv_cache_scheme=raw_scheme)
                )
                self.assertIsNone(gpu_cfg.kv_cache_quant_algo)
                self.assertIsNone(tpu_cfg.kv_cache_quant_algo)
                self.assertIsNone(gpu_cfg.get_quant_method(attn, "l0.attn"))
                self.assertIsNone(tpu_cfg.get_quant_method(attn, "l0.attn"))

        for unknown_scheme in ("int8", "MXFP8"):
            with self.subTest(kv_cache_scheme=unknown_scheme):
                tpu_cfg = TpuModelOptMixedPrecisionConfig.from_config(
                    _flat_config(kv_cache_scheme=unknown_scheme)
                )
                self.assertEqual(tpu_cfg.kv_cache_quant_algo, unknown_scheme.upper())
                with self.assertRaises(NotImplementedError):
                    tpu_cfg.get_quant_method(attn, "l0.attn")

    def test_per_layer_dispatch_and_kv_cache_normalization(self):
        cfg = TpuModelOptMixedPrecisionConfig.from_config(_flat_config())
        linear = mock.Mock(spec=LinearBase)
        lm_head = mock.Mock(spec=ParallelLMHead)
        embed = mock.Mock(spec=VocabParallelEmbedding)
        attn = mock.Mock(spec=RadixAttention)
        moe = mock.Mock(spec=FusedMoE)

        # Routed NVFP4 experts -> TPU NVFP4 MoE with auto block requantization.
        moe_method = cfg.get_quant_method(moe, "model.layers.0.mlp.experts")
        self.assertIsInstance(moe_method, TpuModelOptNvFp4FusedMoEMethod)
        self.assertEqual(moe_method.quant_config.group_size, 16)
        self.assertTrue(moe_method._auto_requant)

        # Direct and packed per-tensor FP8 dense projections.
        for prefix in (
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.linear_attn.in_proj_ba",
        ):
            method = cfg.get_quant_method(linear, prefix)
            self.assertIsInstance(method, TpuDenseFp8LinearMethod, prefix)
            self.assertIs(method.quant_config, cfg.fp8_linear_config)
            self.assertFalse(method.block_quant)

        # Unquantized holdouts: unquantized linear, ParallelLMHead, and excluded prefix.
        for module, prefix in (
            (linear, "model.layers.0.mlp.gate"),
            (lm_head, "lm_head"),
            (linear, "mtp.layers.0.self_attn.o_proj"),
        ):
            self.assertIsInstance(
                cfg.get_quant_method(module, prefix), UnquantizedLinearMethod, prefix
            )

        # Embedding, conv1d listed as FP8, and excluded MoE -> None.
        self.assertIsNone(cfg.get_quant_method(embed, "model.embed_tokens"))
        self.assertIsNone(
            cfg.get_quant_method(
                nn.Conv1d(8, 8, 4, groups=8), "model.layers.0.linear_attn.conv1d"
            )
        )
        self.assertIsNone(cfg.get_quant_method(moe, "mtp.layers.0.mlp.experts"))

        # Works when packed_modules_mapping is omitted (None).
        no_pack = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_config(packed_modules_mapping=None)
        )
        self.assertIsInstance(
            no_pack.get_quant_method(linear, "model.layers.0.self_attn.o_proj"),
            TpuDenseFp8LinearMethod,
        )
        self.assertIsNone(no_pack.get_quant_method(embed, "model.embed_tokens"))

        # FP8 KV cache with missing k_scale/v_scale safely defaults to 1.0.
        kv_method = cfg.get_quant_method(attn, "model.layers.0.self_attn.attn")
        self.assertIsInstance(kv_method, ModelOptFp8KVCacheMethod)
        kv_layer = nn.Module()
        kv_method.create_weights(kv_layer)
        kv_method.process_weights_after_loading(kv_layer)
        self.assertEqual((kv_layer.k_scale_float, kv_layer.v_scale_float), (1.0, 1.0))

        # Case/alias normalization for unnormalized kv_cache_quant_algo values.
        for raw_algo, expected_cls in (
            ("fp8", ModelOptFp8KVCacheMethod),
            ("float8", ModelOptFp8KVCacheMethod),
            ("AUTO", type(None)),
            ("none", type(None)),
            ("NONE", type(None)),
        ):
            with self.subTest(kv_cache_quant_algo=raw_algo):
                kv_cfg = TpuModelOptMixedPrecisionConfig.from_config(
                    _nested_config(kv_cache_quant_algo=raw_algo)
                )
                self.assertIsInstance(
                    kv_cfg.get_quant_method(attn, "model.layers.0.self_attn.attn"),
                    expected_cls,
                )

    def test_block_fp8_nvfp4_uniformity_and_unsupported_fail_closed(self):
        layers = {
            "l0.q_proj": {"quant_algo": "FP8_PB_WO"},
            "l0.experts": {"quant_algo": "FP8_PB_WO"},
            "l1.q_proj": {"quant_algo": "NVFP4", "group_size": 16},
            "l2.q_proj": {"quant_algo": "MXFP8"},
            "l2.experts": {"quant_algo": "FP8"},
            "embed": {"quant_algo": "NVFP4", "group_size": 16},
        }
        cfg = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_config(quantized_layers=layers)
        )
        linear = mock.Mock(spec=LinearBase)
        embed = mock.Mock(spec=VocabParallelEmbedding)
        moe = mock.Mock(spec=FusedMoE)

        block_lin = cfg.get_quant_method(linear, "l0.q_proj")
        self.assertIsInstance(block_lin, TpuDenseFp8LinearMethod)
        self.assertTrue(block_lin.block_quant)
        self.assertIsInstance(cfg.get_quant_method(moe, "l0.experts"), TpuFp8MoEMethod)

        for module, prefix in (
            (linear, "l1.q_proj"),
            (linear, "l2.q_proj"),
            (moe, "l2.experts"),
            (embed, "embed"),
        ):
            with self.assertRaises(NotImplementedError):
                cfg.get_quant_method(module, prefix)

        nvfp4_kv = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_config(kv_cache_scheme="NVFP4")
        )
        with self.assertRaises(NotImplementedError):
            nvfp4_kv.get_quant_method(mock.Mock(spec=RadixAttention), "l0.attn")

        # Equivalent scale_dtype aliases pass; conflicting NVFP4 metadata fails closed.
        alias_cfg = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_config(
                quantized_layers={
                    "l0": {"quant_algo": "NVFP4", "scale_dtype": "bf16"},
                    "l1": {"quant_algo": "NVFP4", "scale_dtype": "BFloat16"},
                }
            )
        )
        self.assertEqual(alias_cfg.nvfp4_config.scale_dtype, "bfloat16")

        for field, val0, val1 in (
            ("group_size", 16, 128),
            ("global_scale", True, False),
            ("scale_dtype", "fp8", "float32"),
            ("scale_dtype", None, "fp8"),
        ):
            with self.subTest(conflict=field), self.assertRaises(ValueError):
                TpuModelOptMixedPrecisionConfig.from_config(
                    _flat_config(
                        quantized_layers={
                            "l0": {"quant_algo": "NVFP4", field: val0},
                            "l1": {"quant_algo": "NVFP4", field: val1},
                        }
                    )
                )


class TestTpuNvfp4EpLocalEligibility(CustomTestCase):
    def _make_moe_layer(
        self, *, ep_size: int, ep_rank: int, num_experts: int
    ) -> FusedMoE:
        layer = FusedMoE.__new__(FusedMoE)
        nn.Module.__init__(layer)
        vars(layer).update(
            moe_ep_size=ep_size,
            moe_ep_rank=ep_rank,
            _expert_storage_rank=ep_rank,
            num_experts=num_experts,
            num_local_experts=num_experts // ep_size,
            _num_local_routed=num_experts // ep_size,
            _num_global_routed=num_experts,
            _has_fused_shared=False,
            uses_expert_location=False,
            moe_runner_config=types.SimpleNamespace(
                is_gated=True,
                activation="silu",
                apply_router_weight_on_input=False,
                no_combine=False,
            ),
        )
        return layer

    def test_tpu_nvfp4_moe_keeps_ep_local_reader_active_while_gpu_stays_global(self):
        cfg = TpuModelOptCompatibleFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16, global_scale=True
        )
        tpu_method = TpuModelOptNvFp4FusedMoEMethod(cfg, auto_requant=True)
        tpu_layer = self._make_moe_layer(ep_size=4, ep_rank=2, num_experts=16)

        gpu_method = object.__new__(ModelOptNvFp4FusedMoEMethod)
        gpu_method.quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16
        )
        gpu_method.enable_flashinfer_trtllm_moe = False
        gpu_layer = self._make_moe_layer(ep_size=4, ep_rank=2, num_experts=16)

        with (
            mock.patch(
                "sglang_tpu.quantization.modelopt_fp4.get_moe_runner_backend",
                return_value=MoeRunnerBackend.AUTO,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_op._build_fused_moe_op"),
        ):
            tpu_method.create_moe_runner(tpu_layer, tpu_layer.moe_runner_config)
            self.assertEqual(
                tpu_method.get_moe_runner_backend(tpu_layer), MoeRunnerBackend.AUTO
            )
            for method, layer in ((tpu_method, tpu_layer), (gpu_method, gpu_layer)):
                method.create_weights(
                    layer,
                    num_experts=16,
                    hidden_size=512,
                    intermediate_size_per_partition=512,
                    params_dtype=torch.bfloat16,
                )

        # Base GPU method keeps global input scales with _sglang_require_global_experts.
        self.assertEqual(tuple(gpu_layer.w13_input_scale.shape), (16, 2))
        self.assertEqual(tuple(gpu_layer.w2_input_scale.shape), (16,))
        self.assertTrue(
            getattr(gpu_layer.w13_input_scale, "_sglang_require_global_experts", False)
            and getattr(
                gpu_layer.w2_input_scale, "_sglang_require_global_experts", False
            )
        )

        # TPU method keeps input scales EP-local so EpLocalExpertReader stays active.
        self.assertEqual(tuple(tpu_layer.w13_input_scale.shape), (4, 2))
        self.assertEqual(tuple(tpu_layer.w2_input_scale.shape), (4,))
        self.assertFalse(
            any(
                getattr(p, "_sglang_require_global_experts", False)
                for p in tpu_layer.parameters()
            )
        )
        self.assertEqual(
            list(tpu_layer._weight_loader_expert_ids(tpu_layer.w13_input_scale, 3)), []
        )
        self.assertEqual(
            list(tpu_layer._weight_loader_expert_ids(tpu_layer.w13_input_scale, 10)),
            [2],
        )

        model = nn.Module()
        model.layers = nn.ModuleList([tpu_layer])
        model.supports_tpu_ep_local_expert_reads = True

        with (
            mock.patch.object(ep_local_expert_reader, "_is_tpu", True),
            mock.patch(
                "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=types.SimpleNamespace(
                    moe=types.SimpleNamespace(ep_join_mode="none")
                ),
            ),
        ):
            self.assertEqual(
                ep_local_expert_reader.tpu_local_routed_expert_range(model), (8, 12)
            )


if __name__ == "__main__":
    unittest.main()
