"""TPU server-argument decisions made by the plugin's resolution hooks.

The resolution cases run a full `resolve_once()` on the TPU platform (mode A)
and check what the core `arg_groups` handlers resolved before these decisions
moved into `sglang_tpu.server_args_resolution`.
"""

import contextlib
import functools
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt import platforms
from sglang.srt.arg_groups import kimi_k3_hook
from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.arg_groups.kv_cache_hook import handle_cache_compatibility
from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.resolution_hooks import run_hook
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks.experimental_spec import kimi_spec_defaults
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.server_args_resolution import _reject_kda_speculative_decoding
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


def _hooked_spec_defaults(original):
    # The AROUND wrapper load_plugins() installs on a TPU host (HookRegistry).
    @functools.wraps(original)
    def wrapper(server_args):
        return kimi_spec_defaults(original, server_args)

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
        self, config, *, platform=TpuSRTPlatform, plugins_loaded=True, **fields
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
            stack.enter_context(
                patch.object(platforms, "_current_platform", platform())
            )
            # Builds the slice environment of a real TPU worker.
            stack.enter_context(patch("sglang_tpu.patches._prepare_tpu_env"))
            if plugins_loaded:
                stack.enter_context(
                    patch.object(
                        kimi_k3_hook,
                        "apply_kimi_k3_spec_backend_defaults",
                        _hooked_spec_defaults(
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

    def test_experimental_worker_algorithms_resolve_without_gpu_pins(self):
        for platform in _TPU_PLATFORMS:
            for algorithm in ("DSPARK", "DFLASH"):
                with self.subTest(platform=platform.__name__, algorithm=algorithm):
                    server_args = self.resolve(
                        _KIMI_LINEAR, platform=platform, speculative_algorithm=algorithm
                    )
                    self.assertIsNone(
                        resolution_result(server_args, "linear_attn_verify_backend")
                    )

    def test_experimental_algorithms_rejected_before_load_plugins(self):
        """bench_offline_throughput and bench_one_batch resolve before
        load_plugins() installs the hook that skips the GPU verify pins; there
        DSPARK and DFLASH are refused, not resolved with a CUDA verify backend."""
        for platform in _TPU_PLATFORMS:
            for algorithm in ("DSPARK", "DFLASH"):
                with self.subTest(platform=platform.__name__, algorithm=algorithm):
                    with self.assertRaisesRegex(ValueError, _KDA_REJECTION):
                        self.resolve(
                            _KIMI_LINEAR,
                            platform=platform,
                            plugins_loaded=False,
                            speculative_algorithm=algorithm,
                        )

    def test_without_speculative_decoding(self):
        server_args = self.resolve(_KIMI_LINEAR)
        self.assertIsNone(resolution_result(server_args, "speculative_algorithm"))

    def test_rejects_every_kimi_hybrid_architecture_before_the_step(self):
        cases = (
            ("KimiLinearForCausalLM", True),
            ("KimiK3ForConditionalGeneration", True),
            ("KimiK31ForConditionalGeneration", True),
            ("DeepseekV3ForCausalLM", False),
        )
        for architecture, rejected in cases:
            server_args = ServerArgs(model_path="dummy", speculative_algorithm="EAGLE")
            server_args._model_config = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[architecture])
            )
            steps = []
            with (
                self.subTest(architecture=architecture),
                override_platform(is_tpu=True),
            ):
                if rejected:
                    with self.assertRaisesRegex(ValueError, _KDA_REJECTION):
                        _reject_kda_speculative_decoding(server_args, steps.append)
                    self.assertEqual(steps, [])
                else:
                    _reject_kda_speculative_decoding(server_args, steps.append)
                    self.assertEqual(steps, [server_args])


class TestDsaSkipsGpuDefaults(_TpuResolveCase):
    def test_gpu_dsa_passes_do_not_run(self):
        server_args = self.resolve(
            _DEEPSEEK_DSA, attention_backend="pallas_tpu_mla_sparse"
        )
        # The CUDA arm picks flashmla split backends and a bf16 KV cache.
        self.assertIsNone(resolution_result(server_args, "dsa_prefill_backend"))
        self.assertIsNone(resolution_result(server_args, "dsa_decode_backend"))
        self.assertEqual(resolution_result(server_args, "kv_cache_dtype"), "fp8_e4m3")
        self.assertEqual(resolution_result(server_args, "page_size"), 64)

    def test_operator_page_size_stands(self):
        server_args = self.resolve(
            _DEEPSEEK_DSA, attention_backend="pallas_tpu_mla_sparse", page_size=128
        )
        self.assertEqual(resolution_result(server_args, "page_size"), 128)


def _hicache_args(**fields) -> ServerArgs:
    # A dummy model path skips the pipeline, so run the one prerequisite of the
    # HiCache steps (the host/device ratio default) by hand.
    args = ServerArgs(model_path="dummy", **fields)
    handle_hicache_ratio_default(args)
    return args


class TestTpuHiCacheIoBackend(CustomTestCase):
    """The TPU io-backend checks run as a wrapper on
    `resolve_layout_io_compatibility`, which `handle_hicache` runs through the
    registry."""

    def test_layout_is_checked_before_the_steps_rewrites(self):
        # handle_hicache rewrites page_first_direct to page_first with the kernel
        # io backend under unified memory, later in the same step; the TPU check
        # runs first and still refuses the layout.
        args = _hicache_args(
            enable_hierarchical_cache=True,
            hicache_io_backend="torch_tpu",
            hicache_mem_layout="page_first_direct",
            enable_unified_memory=True,
        )
        with self.assertRaisesRegex(ValueError, "requires --hicache-mem-layout"):
            handle_hicache(args)

    def test_dma_backend_refuses_l3_storage(self):
        args = _hicache_args(
            enable_hierarchical_cache=True,
            hicache_io_backend="raiden",
            hicache_mem_layout="page_first_fused",
            hicache_storage_backend="file",
        )
        # Short-circuit model_config_of(); the pool check is not under test.
        args._model_config = MagicMock(is_hybrid_swa=False)
        with (
            patch("sglang_tpu.tpu_platform.validate_kv_offload_pools"),
            self.assertRaisesRegex(ValueError, "no L3 storage path"),
        ):
            handle_hicache(args)

    def test_other_io_backends_reach_the_step_unchecked(self):
        args = _hicache_args(
            enable_hierarchical_cache=True,
            hicache_io_backend="kernel",
            hicache_mem_layout="page_first_direct",
        )
        handle_hicache(args)
        # The step's own rewrite: kernel cannot copy page_first_direct.
        self.assertEqual(resolution_result(args, "hicache_io_backend"), "direct")


class TestTpuHostPoolRetraction(CustomTestCase):
    """Moved from test_server_args.py with the check, which now wraps
    `handle_cache_compatibility`."""

    def _args(self, **fields) -> ServerArgs:
        return _hicache_args(
            device="tpu",
            disaggregation_decode_retraction_backup="host_pool",
            **fields,
        )

    def test_requires_fused_layout_and_tpu_io(self):
        # Regression: a TPU decode server that reached the host-pool retraction
        # path with the default layout/io crashed every scheduler rank at boot
        # on the TPU host pool's `layout == "page_first_fused"` assertion.
        args = self._args(disaggregation_mode="decode")
        with self.assertRaisesRegex(ValueError, "page_first_fused"):
            run_hook(handle_cache_compatibility, args)

    def test_accepts_coherent_hicache_config(self):
        args = self._args(
            disaggregation_mode="decode",
            hicache_io_backend="raiden",
            hicache_mem_layout="page_first_fused",
        )
        run_hook(handle_cache_compatibility, args)

    def test_the_steps_own_checks_come_first(self):
        # Not a decode server and not a TPU host pool: the step's error wins.
        args = self._args(disaggregation_mode="null")
        with self.assertRaisesRegex(ValueError, "only supported on a PD decode"):
            run_hook(handle_cache_compatibility, args)

    def test_other_devices_are_not_checked(self):
        args = _hicache_args(
            device="cpu",
            disaggregation_mode="decode",
            disaggregation_decode_retraction_backup="host_pool",
        )
        run_hook(handle_cache_compatibility, args)


class TestTpuBatchLimitsUnderAttentionDp(CustomTestCase):
    """Moved from test_server_args.py with the reconciliation, which now wraps
    `handle_gpu_memory_settings`."""

    def _resolve(self, device: str) -> ServerArgs:
        args = ServerArgs(
            model_path="dummy",
            device=device,
            tp_size=16,
            attn_dp_size=2,
            max_running_requests=4,
            tpu_compile_bs=[1, 2, 4],
            chunked_prefill_size=4096,
            mem_fraction_static=0.8,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.DISABLED, max_bs=1, bs=[1]),
                prefill=PhaseConfig(backend=Backend.DISABLED),
            ),
        )
        with (
            patch(
                "sglang.srt.arg_groups.memory_hook.use_mla_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            run_hook(handle_gpu_memory_settings, args)
        return args

    def test_decode_grid_reaches_attention_tp_padded_rows(self):
        """Attention DP pads a worker's decode rows up to the attention-TP width
        (8 here), so even one request per worker runs an 8-row decode program;
        a grid stopping at the request cap of 4 has no bucket for it."""
        args = self._resolve("tpu")
        self.assertEqual(resolution_result(args, "tpu_compile_bs"), [1, 2, 4, 8])

    def test_other_devices_keep_their_limits(self):
        args = self._resolve("xpu")
        self.assertEqual(resolution_result(args, "tpu_compile_bs"), [1, 2, 4])


if __name__ == "__main__":
    unittest.main()
