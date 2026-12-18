"""TPU server-argument decisions made by the plugin's resolution hooks.

The resolution cases run a full `resolve_once()` on the TPU platform (mode A
and mode C) and verify the decisions moved into `sglang_tpu.server_args_resolution`
as well as plugin-free non-TPU compatibility.
"""

import contextlib
import functools
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt import platforms
from sglang.srt.arg_groups import kimi_k3_hook
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import _deepseek_family_overrides
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

# index_topk puts this config on the DeepSeek sparse attention (DSA) path.
_DEEPSEEK_DSA = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "model_type": "deepseek_v3",
    "hidden_size": 16,
    "intermediate_size": 32,
    "moe_intermediate_size": 32,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_hidden_layers": 2,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
    "kv_lora_rank": 8,
    "q_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 8,
    "topk_method": "greedy",
    "scoring_func": "softmax",
    "index_topk": 4,
    "index_head_dim": 8,
    "index_n_heads": 2,
}

# A Kimi hybrid with one KDA and one MLA layer.
_KIMI_LINEAR = {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "hidden_size": 64,
    "intermediate_size": 64,
    "moe_intermediate_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_hidden_layers": 2,
    "num_experts": 4,
    "num_experts_per_token": 2,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
    "kv_lora_rank": 16,
    "q_lora_rank": None,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 16,
    "v_head_dim": 16,
    "mla_use_nope": True,
    "linear_attn_config": {
        "kda_layers": [1],
        "full_attn_layers": [2],
        "head_dim": 16,
        "num_heads": 4,
        "short_conv_kernel_size": 4,
    },
}

_KDA_REJECTION = r"not supported for Kimi hybrid \(KDA\) models on TPU"

# Mode A (in-tree platform) and mode C (out-of-tree platform).
_TPU_PLATFORMS = (TpuSRTPlatform, TpuOOTPlatform)


def _passthrough_decorator(original):
    """A tracing/BEFORE decorator that forwards directly to original."""

    @functools.wraps(original)
    def wrapper(server_args):
        return original(server_args)

    return wrapper


class _TpuResolveCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)

    def resolve(
        self,
        config,
        *,
        platform=TpuSRTPlatform,
        wrap_kimi_defaults=None,
        **fields,
    ):
        path = tempfile.mkdtemp(prefix="tpu_server_args_")
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        with open(os.path.join(path, "config.json"), "w") as handle:
            json.dump(config, handle)
        if fields.get("speculative_algorithm") is not None:
            fields.setdefault("speculative_draft_model_path", path)
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                override_platform(
                    is_tpu=True,
                    is_cuda=False,
                    is_hip=False,
                    is_musa=False,
                    is_npu=False,
                    is_xpu=False,
                    is_sm100=False,
                )
            )
            platform_instance = platform()
            stack.enter_context(
                patch.object(platforms, "_current_platform", platform_instance)
            )
            stack.enter_context(
                patch(
                    "sglang.srt.arg_groups.mamba_hook.current_platform",
                    platform_instance,
                )
            )
            # Builds the slice environment of a real TPU worker.
            stack.enter_context(patch("sglang_tpu.patches._prepare_tpu_env"))
            if wrap_kimi_defaults is not None:
                stack.enter_context(
                    patch.object(
                        kimi_k3_hook,
                        "apply_kimi_k3_spec_backend_defaults",
                        wrap_kimi_defaults(
                            kimi_k3_hook.apply_kimi_k3_spec_backend_defaults
                        ),
                    )
                )
            server_args = ServerArgs(
                model_path=path, device="tpu", random_seed=42, **fields
            )
            server_args.resolve_once()
        return server_args


class TestKimiHybridSpeculativeDecoding(_TpuResolveCase):
    def test_rejected_without_a_tpu_kda_verify_path(self):
        for platform in _TPU_PLATFORMS:
            for algorithm in ("EAGLE", "NEXTN"):
                with self.subTest(platform=platform.__name__, algorithm=algorithm):
                    with self.assertRaisesRegex(ValueError, _KDA_REJECTION):
                        self.resolve(
                            _KIMI_LINEAR,
                            platform=platform,
                            speculative_algorithm=algorithm,
                        )

    def test_rejected_dflash_without_the_experimental_worker(self):
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            with self.assertRaisesRegex(ValueError, _KDA_REJECTION):
                self.resolve(_KIMI_LINEAR, speculative_algorithm="DFLASH")

    def test_passthrough_wrapper_without_tpu_around_hook_never_pins_gpu_backends(self):
        """A tracing/BEFORE decorator on apply_kimi_k3_spec_backend_defaults
        must never trick the TPU handler into falling through to GPU pins."""
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
            self.assertRaisesRegex(ValueError, _KDA_REJECTION),
        ):
            self.resolve(
                _KIMI_LINEAR,
                speculative_algorithm="DFLASH",
                wrap_kimi_defaults=_passthrough_decorator,
            )

        server_args = self.resolve(
            _KIMI_LINEAR,
            speculative_algorithm="DFLASH",
            wrap_kimi_defaults=_passthrough_decorator,
        )
        self.assertIsNone(resolution_result(server_args, "linear_attn_verify_backend"))

    def test_experimental_worker_algorithms_resolve_without_gpu_pins(self):
        """Both before and after load_plugins(), the unified resolution hook
        handles DSPARK/DFLASH without pinning CUDA verify backends."""
        for platform in _TPU_PLATFORMS:
            for algorithm in ("DSPARK", "DFLASH"):
                with self.subTest(platform=platform.__name__, algorithm=algorithm):
                    server_args = self.resolve(
                        _KIMI_LINEAR, platform=platform, speculative_algorithm=algorithm
                    )
                    self.assertIsNone(
                        resolution_result(server_args, "linear_attn_verify_backend")
                    )

    def test_double_invalid_config_preserves_prior_model_validation_order(self):
        """KimiLinear + EAGLE + --enable-dsa-cache-layer-split must still report
        the DSA error first rather than hiding it behind the KDA spec check."""
        with self.assertRaisesRegex(
            ValueError, "--enable-dsa-cache-layer-split.*DeepSeek"
        ):
            self.resolve(
                _KIMI_LINEAR,
                speculative_algorithm="EAGLE",
                enable_dsa_cache_layer_split=True,
            )

    def test_without_speculative_decoding(self):
        server_args = self.resolve(_KIMI_LINEAR)
        self.assertIsNone(resolution_result(server_args, "speculative_algorithm"))


class TestDsaSkipsGpuDefaults(_TpuResolveCase):
    def test_gpu_dsa_passes_do_not_run(self):
        for platform in _TPU_PLATFORMS:
            with self.subTest(platform=platform.__name__):
                server_args = self.resolve(
                    _DEEPSEEK_DSA,
                    platform=platform,
                    attention_backend="pallas_tpu_mla_sparse",
                )
                # The CUDA arm picks flashmla split backends and a bf16 KV cache.
                self.assertIsNone(resolution_result(server_args, "dsa_prefill_backend"))
                self.assertIsNone(resolution_result(server_args, "dsa_decode_backend"))
                self.assertEqual(
                    resolution_result(server_args, "kv_cache_dtype"), "fp8_e4m3"
                )
                self.assertEqual(resolution_result(server_args, "page_size"), 64)

    def test_operator_page_size_stands(self):
        server_args = self.resolve(
            _DEEPSEEK_DSA, attention_backend="pallas_tpu_mla_sparse", page_size=128
        )
        self.assertEqual(resolution_result(server_args, "page_size"), 128)

    def test_plugin_free_non_tpu_platform_keeps_gpu_dsa_path(self):
        """CPU-only / CUDA-backed OOT platforms (default uses_gpu_deepseek_dsa_defaults=True)
        keep the historical DeepSeek DSA defaults even when is_cuda/is_hip/is_musa are False."""
        from sglang.srt.arg_groups.model_hook import handle_model_specific_adjustments

        path = tempfile.mkdtemp(prefix="non_tpu_dsa_")
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        with open(os.path.join(path, "config.json"), "w") as handle:
            json.dump(_DEEPSEEK_DSA, handle)
        hf_config = SimpleNamespace(**_DEEPSEEK_DSA)
        server_args = ServerArgs(model_path=path, device="cpu")
        with (
            override_platform(
                is_tpu=False,
                is_cuda=False,
                is_hip=False,
                is_musa=False,
                is_npu=False,
                is_xpu=False,
            ),
            patch.object(platforms, "_current_platform", CpuSRTPlatform()),
        ):
            overrides = _deepseek_family_overrides(server_args, hf_config)
            self.assertEqual(overrides["page_size"], 64)
            with (
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=RuntimeError("cuda_probe_reached"),
                ),
                self.assertRaisesRegex(RuntimeError, "cuda_probe_reached"),
            ):
                handle_model_specific_adjustments(server_args)


if __name__ == "__main__":
    unittest.main()
