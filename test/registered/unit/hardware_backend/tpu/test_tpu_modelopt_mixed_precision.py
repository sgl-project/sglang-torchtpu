# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TPU ModelOpt MIXED_PRECISION dispatch and EP-local NVFP4 MoE."""

import contextlib
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp8KVCacheMethod,
    ModelOptNvFp4FusedMoEMethod,
    TpuModelOptCompatibleFp4Config,
    TpuModelOptMixedPrecisionConfig,
    TpuModelOptNvFp4FusedMoEMethod,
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

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_QWEN38_PACKED_MAPPING = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}

_QWEN38_QUANTIZED_LAYERS = {
    "model.layers.0.linear_attn.conv1d": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.out_proj": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_z": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_b": {"quant_algo": "FP8"},
    "model.layers.0.linear_attn.in_proj_a": {"quant_algo": "FP8"},
    "model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
    "model.layers.3.self_attn.q_proj": {"quant_algo": "FP8"},
    "model.layers.3.self_attn.k_proj": {"quant_algo": "FP8"},
    "model.layers.3.self_attn.v_proj": {"quant_algo": "FP8"},
    "model.layers.3.self_attn.o_proj": {"quant_algo": "FP8"},
    "model.layers.3.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
}


def _flat_qwen38_config(**overrides) -> dict:
    cfg = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
        "ignore": ["mtp*", "mtp.layers.0*"],
        "quantized_layers": dict(_QWEN38_QUANTIZED_LAYERS),
        "packed_modules_mapping": dict(_QWEN38_PACKED_MAPPING),
    }
    cfg.update(overrides)
    return cfg


def _nested_qwen38_config() -> dict:
    return {
        "producer": {"name": "modelopt", "version": "0.42.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": dict(_QWEN38_QUANTIZED_LAYERS),
            "exclude_modules": ["mtp*", "mtp.layers.0*"],
        },
        "packed_modules_mapping": dict(_QWEN38_PACKED_MAPPING),
    }


class TestTpuModelOptMixedPrecisionConfig(CustomTestCase):
    def test_from_config_parses_flat_nested_and_string_kv_scheme(self):
        self.assertEqual(
            TpuModelOptMixedPrecisionConfig.get_config_filenames(),
            ["hf_quant_config.json"],
        )
        for name, raw in (
            ("flat_dict_kv", _flat_qwen38_config()),
            ("flat_str_kv", _flat_qwen38_config(kv_cache_scheme="FP8")),
            ("nested_hf_quant", _nested_qwen38_config()),
        ):
            with self.subTest(format=name):
                cfg = TpuModelOptMixedPrecisionConfig.from_config(raw)
                self.assertEqual(cfg.get_name(), "modelopt_mixed")
                self.assertEqual(cfg.kv_cache_quant_algo, "FP8")
                self.assertEqual(cfg.exclude_modules, ["mtp*", "mtp.layers.0*"])
                self.assertIsInstance(cfg.nvfp4_config, TpuModelOptCompatibleFp4Config)
                self.assertEqual(cfg.nvfp4_config.group_size, 16)
                self.assertTrue(cfg.nvfp4_config.global_scale)
                self.assertTrue(cfg.fp8_linear_config.is_checkpoint_fp8_serialized)
                self.assertEqual(cfg.fp8_linear_config.activation_scheme, "static")
                self.assertIsNone(cfg.fp8_linear_config.weight_block_size)

    def test_qwen38_per_layer_dispatch(self):
        cfg = TpuModelOptMixedPrecisionConfig.from_config(_flat_qwen38_config())
        linear = mock.Mock(spec=LinearBase)
        lm_head = mock.Mock(spec=ParallelLMHead)
        embed = mock.Mock(spec=VocabParallelEmbedding)
        attn = mock.Mock(spec=RadixAttention)
        moe = mock.Mock(spec=FusedMoE)

        # Routed NVFP4 experts -> TPU NVFP4 MoE with auto block requantization.
        for prefix in ("model.layers.0.mlp.experts", "model.layers.3.mlp.experts"):
            method = cfg.get_quant_method(moe, prefix)
            self.assertIsInstance(method, TpuModelOptNvFp4FusedMoEMethod)
            self.assertEqual(method.quant_config.group_size, 16)
            self.assertEqual(method._requant_group_size, "auto")

        # Per-tensor FP8 dense layers (GDN + full attention, fused & single).
        for prefix in (
            "model.layers.0.linear_attn.in_proj_qkvz",
            "model.layers.0.linear_attn.in_proj_ba",
            "model.layers.0.linear_attn.out_proj",
            "model.layers.3.self_attn.qkv_proj",
            "model.layers.3.self_attn.o_proj",
        ):
            method = cfg.get_quant_method(linear, prefix)
            self.assertIsInstance(method, Fp8LinearMethod, prefix)
            self.assertIs(method.quant_config, cfg.fp8_linear_config)
            self.assertFalse(method.block_quant)

        # Unquantized BF16 holdouts.
        for module, prefix in (
            (linear, "model.layers.0.mlp.shared_expert.gate_up_proj"),
            (linear, "model.layers.0.mlp.shared_expert.down_proj"),
            (linear, "model.layers.0.mlp.shared_expert_gate"),
            (linear, "model.layers.0.mlp.gate"),
            (lm_head, "lm_head"),
            (linear, "mtp.fc"),
            (linear, "mtp.layers.0.self_attn.qkv_proj"),
        ):
            self.assertIsInstance(
                cfg.get_quant_method(module, prefix), UnquantizedLinearMethod, prefix
            )

        # Embedding, conv1d (even though listed as FP8 in hf_quant_config), and MTP MoE -> None.
        self.assertIsNone(cfg.get_quant_method(embed, "model.embed_tokens"))
        self.assertIsNone(
            cfg.get_quant_method(
                nn.Conv1d(8, 8, 4, groups=8), "model.layers.0.linear_attn.conv1d"
            )
        )
        self.assertIsNone(cfg.get_quant_method(moe, "mtp.layers.0.mlp.experts"))

        # Works when packed_modules_mapping is omitted (None).
        no_pack_cfg = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_qwen38_config(packed_modules_mapping=None)
        )
        self.assertIsInstance(
            no_pack_cfg.get_quant_method(linear, "model.layers.3.self_attn.o_proj"),
            Fp8LinearMethod,
        )
        self.assertIsNone(no_pack_cfg.get_quant_method(embed, "model.embed_tokens"))

        # FP8 KV cache with missing k_scale/v_scale safely defaults to 1.0.
        kv_method = cfg.get_quant_method(attn, "model.layers.3.self_attn.attn")
        self.assertIsInstance(kv_method, ModelOptFp8KVCacheMethod)
        kv_layer = nn.Module()
        kv_method.create_weights(kv_layer)
        kv_method.process_weights_after_loading(kv_layer)
        self.assertEqual(kv_layer.k_scale_float, 1.0)
        self.assertEqual(kv_layer.v_scale_float, 1.0)
        self.assertEqual(kv_layer.k_scale.item(), 1.0)
        self.assertEqual(kv_layer.v_scale.item(), 1.0)

    def test_block_fp8_layers_dispatch_and_unsupported_algos_fail_closed(self):
        layers = {
            "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8_PB_WO"},
            "model.layers.0.mlp.experts": {"quant_algo": "FP8_PB_WO"},
            "model.layers.1.self_attn.q_proj": {"quant_algo": "NVFP4", "group_size": 16},
            "model.layers.2.self_attn.q_proj": {"quant_algo": "MXFP8"},
            "model.layers.2.mlp.experts": {"quant_algo": "FP8"},
            "model.embed_tokens": {"quant_algo": "NVFP4", "group_size": 16},
        }
        cfg = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_qwen38_config(quantized_layers=layers)
        )
        linear = mock.Mock(spec=LinearBase)
        embed = mock.Mock(spec=VocabParallelEmbedding)
        moe = mock.Mock(spec=FusedMoE)

        block_lin = cfg.get_quant_method(linear, "model.layers.0.self_attn.q_proj")
        self.assertIsInstance(block_lin, Fp8LinearMethod)
        self.assertTrue(block_lin.block_quant)
        self.assertIsInstance(
            cfg.get_quant_method(moe, "model.layers.0.mlp.experts"), Fp8MoEMethod
        )

        with self.assertRaises(NotImplementedError):
            cfg.get_quant_method(linear, "model.layers.1.self_attn.q_proj")
        with self.assertRaises(NotImplementedError):
            cfg.get_quant_method(linear, "model.layers.2.self_attn.q_proj")
        with self.assertRaises(NotImplementedError):
            cfg.get_quant_method(moe, "model.layers.2.mlp.experts")
        with self.assertRaises(NotImplementedError):
            cfg.get_quant_method(embed, "model.embed_tokens")

        nvfp4_kv = TpuModelOptMixedPrecisionConfig.from_config(
            _flat_qwen38_config(kv_cache_scheme="NVFP4")
        )
        with self.assertRaises(NotImplementedError):
            nvfp4_kv.get_quant_method(
                mock.Mock(spec=RadixAttention), "model.layers.3.self_attn.attn"
            )


class TestTpuNvfp4EpLocalEligibility(CustomTestCase):
    def _make_moe_layer(self, *, ep_size: int, ep_rank: int, num_experts: int) -> FusedMoE:
        layer = FusedMoE.__new__(FusedMoE)
        nn.Module.__init__(layer)
        layer.moe_ep_size = ep_size
        layer.moe_ep_rank = ep_rank
        layer._expert_storage_rank = ep_rank
        layer.num_experts = num_experts
        layer.num_local_experts = num_experts // ep_size
        layer._num_local_routed = num_experts // ep_size
        layer._num_global_routed = num_experts
        layer._has_fused_shared = False
        layer.uses_expert_location = False
        layer.moe_runner_config = types.SimpleNamespace(
            is_gated=True,
            activation="silu",
            apply_router_weight_on_input=False,
            no_combine=False,
        )
        return layer

    def test_tpu_nvfp4_moe_keeps_ep_local_reader_active_with_global_scale(self):
        cfg = TpuModelOptCompatibleFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            global_scale=True,
        )
        method = TpuModelOptNvFp4FusedMoEMethod(cfg, requant_group_size="auto")
        layer = self._make_moe_layer(ep_size=4, ep_rank=2, num_experts=16)

        with mock.patch(
            "sglang.srt.layers.quantization.modelopt_quant.get_moe_runner_backend",
            return_value=MoeRunnerBackend.AUTO,
        ):
            method.create_moe_runner(layer, layer.moe_runner_config)
            self.assertEqual(method.get_moe_runner_backend(layer), MoeRunnerBackend.AUTO)
            method.create_weights(
                layer,
                num_experts=16,
                hidden_size=512,
                intermediate_size_per_partition=512,
                params_dtype=torch.bfloat16,
            )

        self.assertEqual(tuple(layer.w13_input_scale.shape), (4, 2))
        self.assertEqual(tuple(layer.w2_input_scale.shape), (4,))
        self.assertFalse(
            any(
                getattr(p, "_sglang_require_global_experts", False)
                for p in layer.parameters()
            )
        )

        # Non-local expert ids are skipped; local ids [8, 12) map to [0, 4).
        self.assertEqual(
            list(layer._weight_loader_expert_ids(layer.w13_input_scale, 3)), []
        )
        self.assertEqual(
            list(layer._weight_loader_expert_ids(layer.w13_input_scale, 10)), [2]
        )

        model = nn.Module()
        model.layers = nn.ModuleList([layer])
        model.supports_tpu_ep_local_expert_reads = True

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(ep_local_expert_reader, "_is_tpu", True))
            stack.enter_context(
                mock.patch(
                    "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                    return_value=None,
                )
            )
            stack.enter_context(
                mock.patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=types.SimpleNamespace(
                        moe=types.SimpleNamespace(ep_join_mode="none")
                    ),
                )
            )
            self.assertEqual(
                ep_local_expert_reader.tpu_local_routed_expert_range(model), (8, 12)
            )

    def test_gpu_nvfp4_moe_preserves_global_input_scale_flag(self):
        self.assertTrue(
            ModelOptNvFp4FusedMoEMethod._uses_global_input_scales(
                object.__new__(ModelOptNvFp4FusedMoEMethod)
            )
        )


if __name__ == "__main__":
    unittest.main()
