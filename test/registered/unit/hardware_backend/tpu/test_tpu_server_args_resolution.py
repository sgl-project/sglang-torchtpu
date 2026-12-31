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
from unittest.mock import MagicMock, patch

from sglang.srt import platforms
from sglang.srt.arg_groups import kimi_k3_hook, resolution_hooks
from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.arg_groups.kv_cache_hook import handle_cache_compatibility
from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import _deepseek_family_overrides
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.resolution_hooks import run_hook
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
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
            stack.enter_context(
                patch(
                    "sglang.srt.arg_groups.speculative_hook.current_platform",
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

    def test_retired_disable_experimental_flag_raises(self):
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=0"
            ),
        ):
            self.resolve(_KIMI_LINEAR, speculative_algorithm="DFLASH")

    def test_passthrough_wrapper_without_tpu_around_hook_never_pins_gpu_backends(self):
        """A tracing/BEFORE decorator on apply_kimi_k3_spec_backend_defaults
        must never trick the TPU handler into falling through to GPU pins."""
        with self.assertRaisesRegex(ValueError, _KDA_REJECTION):
            self.resolve(
                _KIMI_LINEAR,
                speculative_algorithm="EAGLE",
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

    def test_unhandled_backend_is_rejected_without_plugin_instead_of_rewritten(self):
        """With an empty hook registry (no TPU plugin), unified memory must not
        silently overwrite torch_tpu/tpu-sync/raiden to kernel."""
        for io_backend in ("torch_tpu", "tpu-sync", "raiden"):
            with self.subTest(io_backend=io_backend):
                args = _hicache_args(
                    enable_hierarchical_cache=True,
                    hicache_io_backend=io_backend,
                    hicache_mem_layout="page_first_direct",
                    enable_unified_memory=True,
                )
                with (
                    patch.dict(resolution_hooks._HOOKS, {}, clear=True),
                    self.assertRaisesRegex(ValueError, io_backend),
                ):
                    handle_hicache(args)

    def test_dma_backend_refuses_l3_storage(self):
        for io_backend in ("tpu-sync", "raiden"):
            with self.subTest(io_backend=io_backend):
                args = _hicache_args(
                    enable_hierarchical_cache=True,
                    hicache_io_backend=io_backend,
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
        for io_backend in ("tpu-sync", "raiden", "torch_tpu"):
            with self.subTest(io_backend=io_backend):
                args = self._args(
                    disaggregation_mode="decode",
                    hicache_io_backend=io_backend,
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


class TestTpuDecodeRetractionBackupDefault(CustomTestCase):
    """TPU PD decode defaults retraction backup to cpu_tensor via resolution hook."""

    def test_tpu_decode_defaults_unset_backup_to_cpu_tensor(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        for platform_cls in _TPU_PLATFORMS:
            with (
                self.subTest(platform=platform_cls.__name__),
                patch.object(platforms, "_current_platform", platform_cls()),
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend="tpu-sync",
                    disaggregation_decode_retraction_backup=None,
                )
                run_hook(handle_pd_disaggregation, args)
                self.assertEqual(
                    resolution_result(args, "disaggregation_decode_retraction_backup"),
                    "cpu_tensor",
                )

    def test_tpu_decode_preserves_explicit_host_pool_and_host_receive(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        for extra in (
            dict(disaggregation_decode_retraction_backup="host_pool"),
            dict(disaggregation_decode_host_receive_threshold=0.5),
        ):
            with self.subTest(extra=extra):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend="tpu-sync",
                    **extra,
                )
                run_hook(handle_pd_disaggregation, args)
                self.assertEqual(
                    resolution_result(args, "disaggregation_decode_retraction_backup"),
                    "host_pool",
                )

    def test_non_tpu_decode_leaves_retraction_backup_unset(self):
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )

        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            disaggregation_mode="decode",
            disaggregation_decode_retraction_backup=None,
        )
        run_hook(handle_pd_disaggregation, args)
        self.assertIsNone(
            resolution_result(args, "disaggregation_decode_retraction_backup")
        )


class TestTpuSpeculativeMoeAndValidationHooks(CustomTestCase):
    """TPU speculative MoE runner default and EAGLE validations live in plugin hooks."""

    def test_tpu_speculative_moe_runner_defaults_auto_to_pallas_tpu(self):
        from sglang.srt.arg_groups.moe_hook import handle_moe_kernel_config

        for platform_cls in _TPU_PLATFORMS:
            with (
                self.subTest(platform=platform_cls.__name__),
                patch.object(platforms, "_current_platform", platform_cls()),
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    moe_runner_backend="auto",
                    speculative_algorithm="EAGLE3",
                )
                run_hook(handle_moe_kernel_config, args)
                self.assertEqual(
                    resolution_result(args, "moe_runner_backend"), "pallas_tpu"
                )

        # Explicit TPU backend, non-speculative TPU, and non-TPU stay untouched.
        for fields, expected in (
            (
                dict(
                    device="tpu",
                    moe_runner_backend="pallas_tpu_fused_rs",
                    speculative_algorithm="EAGLE3",
                ),
                "pallas_tpu_fused_rs",
            ),
            (
                dict(
                    device="tpu",
                    moe_runner_backend="auto",
                    speculative_algorithm=None,
                ),
                "auto",
            ),
            (
                dict(
                    device="cuda",
                    moe_runner_backend="auto",
                    speculative_algorithm="EAGLE3",
                ),
                "auto",
            ),
        ):
            with self.subTest(fields=fields):
                args = ServerArgs(model_path="dummy", **fields)
                run_hook(handle_moe_kernel_config, args)
                self.assertEqual(
                    resolution_result(args, "moe_runner_backend"), expected
                )

    def test_tpu_eagle_validation_rejects_unsupported_flags_and_allows_valid(self):
        from sglang.srt.arg_groups.speculative_hook import (
            handle_speculative_decoding,
        )

        for bad_fields, pattern in (
            (
                dict(speculative_eagle_topk=2),
                "requires --speculative-eagle-topk=1",
            ),
            (
                dict(speculative_use_rejection_sampling=True),
                "does not support rejection sampling",
            ),
            (
                dict(kv_canary="full"),
                "does not support KV canary",
            ),
        ):
            for platform_cls in _TPU_PLATFORMS:
                with (
                    self.subTest(platform=platform_cls.__name__, bad_fields=bad_fields),
                    patch.object(platforms, "_current_platform", platform_cls()),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    args = ServerArgs(
                        model_path="dummy",
                        device="tpu",
                        speculative_algorithm="EAGLE3",
                        speculative_num_steps=3,
                        speculative_num_draft_tokens=4,
                        **bad_fields,
                    )
                    if "speculative_eagle_topk" not in bad_fields:
                        args.speculative_eagle_topk = 1
                    run_hook(handle_speculative_decoding, args)

    def test_disabled_adaptive_preserves_explicit_non_unit_topk_rejection_on_tpu(self):
        """Moved from test_server_args.py with _validate_tpu_speculative_args."""
        from sglang.srt.arg_groups.speculative_hook import (
            handle_speculative_decoding,
        )

        for platform_cls in _TPU_PLATFORMS:
            with (
                self.subTest(platform=platform_cls.__name__),
                patch.object(platforms, "_current_platform", platform_cls()),
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    speculative_algorithm="EAGLE3",
                    speculative_adaptive=True,
                    speculative_eagle_topk=4,
                    speculative_num_steps=3,
                    speculative_num_draft_tokens=8,
                )
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=["LlamaForCausalLM"],
                        get_text_config=lambda: SimpleNamespace(),
                    )
                )
                with self.assertRaisesRegex(ValueError, "speculative-eagle-topk=1"):
                    run_hook(handle_speculative_decoding, args)

    def test_dflash_and_dspark_algorithm_gate_uses_platform_hooks_in_both_modes(self):
        from sglang.srt.arg_groups import speculative_hook

        for platform_cls in _TPU_PLATFORMS:
            platform = platform_cls()
            with (
                self.subTest(platform=platform_cls.__name__, algorithm="DFLASH"),
                patch.object(speculative_hook, "current_platform", platform),
                self.assertRaisesRegex(
                    ValueError, "requires setting --speculative-draft-model-path"
                ),
            ):
                speculative_hook._handle_dflash(
                    ServerArgs(
                        model_path="dummy",
                        device="tpu",
                        speculative_algorithm="DFLASH",
                    )
                )

            with (
                self.subTest(platform=platform_cls.__name__, algorithm="DSPARK"),
                patch.object(speculative_hook, "current_platform", platform),
                patch.object(
                    speculative_hook,
                    "_target_checkpoint_bundles_dspark_draft",
                    return_value=False,
                ),
                self.assertRaisesRegex(
                    ValueError, "requires setting --speculative-draft-model-path"
                ),
            ):
                speculative_hook._handle_dspark(
                    ServerArgs(
                        model_path="dummy",
                        device="tpu",
                        speculative_algorithm="DSPARK",
                    )
                )

        with (
            patch.object(speculative_hook, "current_platform", CpuSRTPlatform()),
            self.assertRaisesRegex(ValueError, "not supported"),
        ):
            speculative_hook._handle_dflash(
                ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    speculative_algorithm="DFLASH",
                )
            )

        with (
            patch.object(speculative_hook, "current_platform", CpuSRTPlatform()),
            self.assertRaisesRegex(ValueError, "only supports CUDA, NPU, XPU, or TPU"),
        ):
            speculative_hook._handle_dspark(
                ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    speculative_algorithm="DSPARK",
                )
            )

        # An OOT platform that declines DSPARK is rejected even on device="cuda".
        oot_no_dspark = MagicMock()
        oot_no_dspark.is_out_of_tree.return_value = True
        oot_no_dspark.supports_speculative_algorithm.return_value = False
        with (
            patch.object(speculative_hook, "current_platform", oot_no_dspark),
            self.assertRaisesRegex(ValueError, "only supports CUDA, NPU, XPU, or TPU"),
        ):
            speculative_hook._handle_dspark(
                ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    speculative_algorithm="DSPARK",
                )
            )

    def test_tpu_speculative_hook_handles_gemma4_promotion_lowercase_and_nextn(self):
        """Regression tests for _validate_tpu_speculative_args_hook:
        1. Gemma4 assistant draft promotes both EAGLE and NEXTN to FROZEN_KV_MTP
           without triggering spurious TPU EAGLE topk/kv_canary errors.
        2. Lowercase eagle3 / standalone and non-Gemma4 NEXTN with page_size=16
           report TPU's topk=1 error before core's generic page-tree error.
        """
        from sglang.srt.arg_groups.speculative_hook import (
            handle_speculative_decoding,
        )

        gemma4_draft = SimpleNamespace(architectures=["Gemma4AssistantForCausalLM"])
        for algo in ("EAGLE", "eagle", "NEXTN", "nextn"):
            with (
                self.subTest(case="gemma4_promotion", algorithm=algo),
                patch(
                    "sglang.srt.hf_transformers.get_config",
                    return_value=gemma4_draft,
                ),
                patch(
                    "sglang.srt.arg_groups.speculative_hook._handle_frozen_kv_mtp"
                ) as frozen_handler,
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    speculative_algorithm=algo,
                    speculative_draft_model_path="gemma4-draft",
                    speculative_eagle_topk=2,
                    kv_canary="full",
                )
                run_hook(handle_speculative_decoding, args)
                self.assertEqual(
                    resolution_result(args, "speculative_algorithm"),
                    "FROZEN_KV_MTP",
                )
                frozen_handler.assert_called_once_with(args)

        llama_draft = SimpleNamespace(architectures=["LlamaForCausalLM"])
        for algo in ("eagle3", "NEXTN", "nextn", "standalone"):
            with (
                self.subTest(case="tpu_topk_before_page_tree", algorithm=algo),
                patch(
                    "sglang.srt.hf_transformers.get_config",
                    return_value=llama_draft,
                ),
                self.assertRaisesRegex(
                    ValueError,
                    "TPU speculative decoding requires --speculative-eagle-topk=1",
                ),
            ):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    speculative_algorithm=algo,
                    speculative_draft_model_path="llama-draft",
                    speculative_eagle_topk=4,
                    speculative_num_steps=3,
                    speculative_num_draft_tokens=8,
                    page_size=16,
                    attention_backend="pallas_tpu_rpa_v3",
                )
                run_hook(handle_speculative_decoding, args)


if __name__ == "__main__":
    unittest.main()
