"""Dense QSA on TPU: the context cap, the KV dtype, and the model it builds.

Dense attention equals QSA only while the indexer keeps every token, so the cap
must come from the checkpoint even while the TPU hook hides the QSA profile.
Pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import functools
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.hf_transformers import get_config
from sglang.srt.layers.attention.qsa import config as qsa_config
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.qsa_dense import serve_qsa_dense
from sglang_tpu.qsa_dense import apply_dense_qsa_policy, check_dense_qsa_context

# The QSA and K/V fields of the released Qwen4-35B-A3B config.json.
_TEXT_CONFIG = {
    "eos_token_id": 248044,
    "head_dim": 256,
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "max_position_embeddings": 1048576,
    "model_type": "qwen4_moe_text",
    "num_attention_heads": 16,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "vocab_size": 248320,
}


def _hf_config(model_type: str, directory: str, **text_overrides):
    text_config = dict(_TEXT_CONFIG, model_type=f"{model_type}_text", **text_overrides)
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": model_type,
        "text_config": text_config,
    }
    if model_type == "qwen4_exp":
        config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    (Path(directory) / "config.json").write_text(json.dumps(config))
    return get_config(directory, trust_remote_code=False)


def _dense_hook_installed():
    """What HookRegistry installs for the AROUND hook on parse_qsa_profile."""
    original = qsa_config.parse_qsa_profile
    wrapper = functools.wraps(original)(
        lambda config: serve_qsa_dense(original, config)
    )
    return patch.object(qsa_config, "parse_qsa_profile", wrapper)


def _server_args(**kwargs) -> ServerArgs:
    return ServerArgs(model_path="dummy", **kwargs)


class TestDenseQsaPolicy(CustomTestCase):
    def _config(self, model_type: str):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return _hf_config(model_type, directory.name)

    def test_cap_is_the_indexer_budget(self):
        check_dense_qsa_context(context_length=2048, budget=2048)
        with self.assertRaisesRegex(ValueError, "at most the indexer budget 2048"):
            check_dense_qsa_context(context_length=2049, budget=2048)

    def test_hooked_profile_is_hidden_but_still_caps_the_context(self):
        """The hook makes every consumer see a dense model; the cap must not
        read that hidden profile, or any context would pass."""
        config = self._config("qwen4_moe")
        with _dense_hook_installed():
            self.assertFalse(qsa_config.is_qwen_qsa(config))
            apply_dense_qsa_policy(_server_args(context_length=2048), config)
            for context_length in (2049, None):
                with self.subTest(context_length=context_length):
                    with self.assertRaisesRegex(ValueError, "--context-length"):
                        apply_dense_qsa_policy(
                            _server_args(context_length=context_length), config
                        )

    def test_only_fp4_round_trip_checkpoints_default_to_bf16_kv(self):
        cases = (
            ("qwen4_moe", "auto", "bfloat16"),
            ("qwen4_moe", "fp8_e4m3", "fp8_e4m3"),
            # A qwen4_exp checkpoint keeps K/V unrounded, so the platform default holds.
            ("qwen4_exp", "auto", "auto"),
        )
        for model_type, requested, expected in cases:
            with self.subTest(model_type=model_type, requested=requested):
                server_args = _server_args(
                    context_length=2048, kv_cache_dtype=requested
                )
                apply_dense_qsa_policy(server_args, self._config(model_type))
                self.assertEqual(resolving_view(server_args).kv_cache_dtype, expected)


# The released MoE, PLE and hyper-connection shapes on a GDN + full-attention pair.
_TWO_LAYERS = {
    "full_attention_interval": 2,
    "hc_count": 4,
    "hc_lowrank": 256,
    "heads_per_ngram": 8,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "moe_intermediate_size": 512,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 2,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
}


class TestDenseQsaModelBuild(CustomTestCase):
    def setUp(self):
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from sglang.srt.layers.dp_attention import initialize_dp_attention

        if torch.distributed.is_initialized():
            self.skipTest("requires an isolated distributed test process")
        reset_context()
        self.addCleanup(reset_context)
        server_args = _server_args(device="cpu", tp_size=1, context_length=2048)
        publish(server_args, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        self.addCleanup(destroy_distributed_environment)
        initialize_model_parallel()
        self.addCleanup(destroy_model_parallel)
        initialize_dp_attention(server_args)

    def test_released_config_builds_without_indexers(self):
        """Under the hook the QSA layer is plain attention that still rounds
        K/V through FP4; an indexer left in place would run its CUDA path."""
        from sglang.srt.layers.rotary_embedding import base as rope_base
        from sglang.srt.models import qwen3_5
        from sglang.srt.models.qwen4_exp import (
            Qwen4ExpAttentionDecoderLayer,
            Qwen4ExpForConditionalGeneration,
        )

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = _hf_config("qwen4_moe", directory.name, **_TWO_LAYERS)
        config.language_model_only = True
        # Build the TPU layer variants whatever platform runs the test.
        with (
            _dense_hook_installed(),
            patch.object(qwen3_5, "_is_tpu", True),
            patch.object(rope_base, "_is_tpu", True),
            torch.device("meta"),
        ):
            model = Qwen4ExpForConditionalGeneration(config)

        (attention,) = [
            m for m in model.modules() if isinstance(m, Qwen4ExpAttentionDecoderLayer)
        ]
        self.assertFalse(attention.is_qsa)
        self.assertTrue(attention.kv_fp4_quant)
        names = [name for name, _ in model.named_parameters()]
        self.assertFalse([name for name in names if ".indexer." in name])
        self.assertTrue([name for name in names if "ngram_embedding" in name])


if __name__ == "__main__":
    unittest.main()
