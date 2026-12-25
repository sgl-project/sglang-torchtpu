# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CloverMoeConfig and the CloverMoeModelLM registry entries."""

import unittest

import torch

from sglang.srt.configs.clover_moe import CloverMoeConfig
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.models.clover_moe import CloverMoeModelLM
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_context
from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCloverMoeConfig(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # mamba2_cache_params reads the attention TP size from the runtime context.
        init_single_process_dist()
        override = get_context().override_server_args(tp_size=1, device="cpu")
        override.install()
        cls.addClassCleanup(override.restore)

    def test_config_registry_and_layer_layout(self):
        self.assertIs(_CONFIG_REGISTRY["clover_moe"], CloverMoeConfig)
        model_cls, arch = ModelRegistry.resolve_model_cls(["CloverMoeModelLM"])
        self.assertIs(model_cls, CloverMoeModelLM)
        self.assertEqual(arch, "CloverMoeModelLM")

        cfg = CloverMoeConfig()
        self.assertEqual(
            cfg.layers_block_type[:4],
            [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "attention",
            ],
        )
        self.assertEqual(len(cfg.linear_layer_ids), 30)
        self.assertEqual(len(cfg.full_attention_layer_ids), 10)
        self.assertEqual(cfg.mamba2_cache_params.dtype.conv, torch.bfloat16)
        self.assertEqual(cfg.mamba2_cache_params.dtype.temporal, torch.float32)

        dummy_mc = type("MC", (), {"hf_config": cfg})()
        self.assertIs(hybrid_gdn_config(dummy_mc), cfg)

    def test_config_rejects_unsupported_architecture(self):
        for bad in (
            {"mamba_ssm_dtype": "bfloat16"},
            {"moe_block_coreset_top_p": 0.0},
            {"mask_token_id": 10**7},
            {"attn_output_gate": False},
            {"layer_types": ["linear_attention"] * 3},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CloverMoeConfig(**bad)


if __name__ == "__main__":
    unittest.main()
