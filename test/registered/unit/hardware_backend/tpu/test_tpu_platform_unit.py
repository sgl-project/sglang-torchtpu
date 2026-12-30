"""Unit tests for TpuSRTPlatform.

These tests mock torch_tpu so they can run on any machine without TPU hardware.
"""

import argparse
import builtins
import json
import logging
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.compiler.config as compiler_config

from sglang.srt.arg_groups.hicache_hook import handle_hicache
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.muse_spark_hook import apply_muse_spark_env_defaults
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.parallel_hook import handle_elastic_ep
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.arg_groups.resolution_hooks import run_hook
from sglang.srt.arg_groups.serving_hook import handle_other_validations
from sglang.srt.disaggregation.utils import KVClassType, TransferBackend, get_kv_class
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    default_cuda_graph_config,
)
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.plugins import oot_classes
from sglang.srt.plugins.oot_classes import clear_oot_replacements, oot_base_class
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology
from sglang_tpu import shared_slice
from sglang_tpu.dp_replicas import ReplicaSession
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool
from sglang_tpu.platform import _WORKER_BOOTSTRAP_MARKER, TpuOOTPlatform
from sglang_tpu.replica_group import ReplicaGroupCoordinator
from sglang_tpu.tpu_platform import (
    LOAD_WEIGHT_SYNC_BYTES,
    LOAD_WEIGHT_SYNC_TENSORS,
    TpuSRTPlatform,
    WeightSyncBudget,
    _check_true_on_policy_supported,
    _validate_decode_context_parallel,
)

# CPU suite: mocks torch_tpu, so it runs on the CPU runners -- never a TPU node.
register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@contextmanager
def _module_entry(name, module):
    """Bind one sys.modules entry for the block.

    Unlike patch.dict(sys.modules, ...), modules first imported inside the block
    stay loaded: re-importing a native extension aborts the process, and a fresh
    plugin import would redefine registered classes.
    """
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class TestTpuStartupCleanupValidation(CustomTestCase):
    def test_control_broadcast_compatibility(self):
        for fields, rejected in (
            ({}, False),
            ({"attn_dp_size": 2}, False),
            ({"enable_dp_attention_local_control_broadcast": True}, False),
            ({"attn_dp_size": 2, "ep_join_mode": "scale"}, True),
            ({"attn_dp_size": 1, "ep_join_mode": "scale"}, True),
            (
                {
                    "attn_dp_size": 2,
                    "ep_join_mode": "recover",
                    "enable_dp_attention_local_control_broadcast": True,
                },
                True,
            ),
            ({"attn_dp_size": 1, "ep_join_mode": "recover"}, False),
            (
                {
                    "attn_dp_size": 2,
                    "dwdp_size": 2,
                    "enable_dp_attention_local_control_broadcast": True,
                },
                False,
            ),
            (
                {
                    "device": "cuda",
                    "attn_dp_size": 2,
                    "enable_dp_attention_local_control_broadcast": True,
                },
                False,
            ),
        ):
            with self.subTest(fields=fields):
                args = ServerArgs(model_path="dummy", **{"device": "tpu", **fields})
                if rejected:
                    with self.assertRaisesRegex(ValueError, "--elastic-ep-join-mode"):
                        run_hook(handle_other_validations, args)
                else:
                    run_hook(handle_other_validations, args)

        args = ServerArgs(model_path="dummy", default_chat_template_kwargs=[])
        with self.assertRaisesRegex(ValueError, "must decode to a JSON object"):
            run_hook(handle_other_validations, args)

    def test_only_rust_accepts_attention_dp_local_control(self):
        for rust in (False, True):
            with self.subTest(rust=rust), envs.SGLANG_RUST_SERVER.override(rust):
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    attn_dp_size=2,
                    enable_dp_attention_local_control_broadcast=True,
                )
                if rust:
                    run_hook(handle_other_validations, args)
                else:
                    with self.assertRaisesRegex(
                        ValueError, "global control broadcasts"
                    ):
                        run_hook(handle_other_validations, args)

    def test_python_rejects_automatically_enabled_local_control(self):
        args = ServerArgs(
            model_path="dummy",
            device="tpu",
            tp_size=2,
            attn_dp_size=2,
            ep_size=2,
            enable_dp_lm_head=True,
            elastic_ep_backend="mooncake",
            max_ep_size=4,
            moe_a2a_backend="nixl",
            load_balance_method="round_robin",
            cuda_graph_config=CudaGraphConfig.from_dict(
                {
                    "decode": {"backend": Backend.DISABLED},
                    "prefill": {"backend": Backend.DISABLED},
                }
            ),
        )
        self.assertFalse(
            resolving_view(args).enable_dp_attention_local_control_broadcast
        )
        run_hook(handle_elastic_ep, args)
        self.assertTrue(
            resolving_view(args).enable_dp_attention_local_control_broadcast
        )
        with (
            envs.SGLANG_RUST_SERVER.override(False),
            self.assertRaisesRegex(ValueError, "global control broadcasts"),
        ):
            run_hook(handle_other_validations, args)


class TestMuseSparkFreeSwaSlotsHook(CustomTestCase):
    """TPU resolution hook preserves FREE_OUT_OF_WINDOW_SLOTS=True for Muse Spark."""

    _ENV_NAME = envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.name

    @classmethod
    def setUpClass(cls):
        from sglang.srt.configs.muse_spark import MuseSparkConfig

        super().setUpClass()
        cls._tmpdir = tempfile.mkdtemp(prefix="tpu_muse_free_swa_")
        cls.addClassCleanup(shutil.rmtree, cls._tmpdir, ignore_errors=True)
        cls._muse_dir = os.path.join(cls._tmpdir, "muse")
        MuseSparkConfig(
            architectures=["MuseSparkForConditionalGeneration"]
        ).save_pretrained(cls._muse_dir)
        cls._llama_dir = os.path.join(cls._tmpdir, "llama")
        os.makedirs(cls._llama_dir)
        with open(os.path.join(cls._llama_dir, "config.json"), "w") as handle:
            json.dump(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 8,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "max_position_embeddings": 2048,
                },
                handle,
            )

    def _run_hooks(
        self, *, device, model_path, explicit_env=None, is_cuda=False, is_hip=False
    ):
        from sglang.srt.runtime_context import override_platform

        args = ServerArgs(model_path="dummy", device=device)
        args.model_path = model_path
        args._quantization_explicitly_unset = False
        with patch.dict(os.environ):
            os.environ.pop(self._ENV_NAME, None)
            if explicit_env is not None:
                os.environ[self._ENV_NAME] = explicit_env
            with override_platform(
                is_cuda=is_cuda,
                is_hip=is_hip,
                is_tpu=device == "tpu",
                is_sm100=False,
                is_sm90=False,
                is_blackwell=False,
            ):
                run_hook(handle_pd_disaggregation, args)
                apply_muse_spark_env_defaults(args)
            return (
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.is_set(),
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get(),
            )

    def test_tpu_muse_spark_unset_defaults_to_true(self):
        is_set, value = self._run_hooks(device="tpu", model_path=self._muse_dir)
        self.assertTrue(is_set)
        self.assertTrue(value)

    def test_tpu_muse_spark_explicit_zero_is_preserved(self):
        is_set, value = self._run_hooks(
            device="tpu",
            model_path=self._muse_dir,
            explicit_env="0",
        )
        self.assertTrue(is_set)
        self.assertFalse(value)

    def test_tpu_non_muse_sets_env_to_true(self):
        is_set, value = self._run_hooks(device="tpu", model_path=self._llama_dir)
        self.assertTrue(is_set)
        self.assertTrue(value)

    def test_cuda_and_amd_muse_spark_keep_upstream_default(self):
        for name, is_cuda, is_hip in (("cuda", True, False), ("amd", False, True)):
            with self.subTest(platform=name):
                is_set, value = self._run_hooks(
                    device="cuda",
                    model_path=self._muse_dir,
                    is_cuda=is_cuda,
                    is_hip=is_hip,
                )
                self.assertTrue(is_set)
                self.assertFalse(value)

    def test_tpu_instance_connector_sets_env_to_true(self):
        with patch.dict(os.environ):
            os.environ.pop(self._ENV_NAME, None)
            args = ServerArgs(model_path="dummy", device="tpu")
            args.model_path = "instance://cluster"
            run_hook(handle_pd_disaggregation, args)
            self.assertTrue(
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.is_set()
            )
            self.assertTrue(
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
            )

    def test_full_pipeline_preserves_free_swa_slots_on_tpu(self):
        from sglang.srt.runtime_context import override_platform

        with patch.dict(os.environ):
            os.environ.pop(self._ENV_NAME, None)
            with override_platform(
                is_cuda=False,
                is_hip=False,
                is_tpu=True,
                is_sm100=False,
                is_sm90=False,
                is_blackwell=False,
            ):
                args = ServerArgs(
                    model_path=self._muse_dir,
                    device="tpu",
                    tp_size=1,
                    random_seed=42,
                )
                args.resolve_once()
            self.assertTrue(
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.is_set()
            )
            self.assertTrue(
                envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
            )


class TestTrueOnPolicyStartupCheck(CustomTestCase):
    """True on-policy mode refuses the configurations its kernels do not cover."""

    _SUPPORTED = dict(
        attention_backend="pallas_tpu_rpa_batched",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        tp_size=1,
    )

    def _check(self, **overrides):
        _check_true_on_policy_supported(
            SimpleNamespace(**{**self._SUPPORTED, **overrides})
        )

    def test_batched_rpa_at_tp_1_passes(self):
        self._check()

    def test_other_attention_backend_is_refused(self):
        with self.assertRaisesRegex(ValueError, "got 'pallas_tpu_rpa_v3'"):
            self._check(attention_backend="pallas_tpu_rpa_v3")

    def test_split_attention_backend_is_refused(self):
        for phase in ("prefill_attention_backend", "decode_attention_backend"):
            with self.assertRaisesRegex(ValueError, "got 'pallas_tpu_rpa_v3'"):
                self._check(**{phase: "pallas_tpu_rpa_v3"})

    def test_base_backend_is_refused_under_batched_phase_backends(self):
        """The base backend picks the page-size and KV dtype defaults."""
        with self.assertRaisesRegex(ValueError, "got 'pallas_tpu_rpa_v3'"):
            self._check(
                attention_backend="pallas_tpu_rpa_v3",
                prefill_attention_backend="pallas_tpu_rpa_batched",
                decode_attention_backend="pallas_tpu_rpa_batched",
            )

    def test_tensor_parallel_is_refused(self):
        with self.assertRaisesRegex(ValueError, "got --tp-size 2"):
            self._check(tp_size=2)

    def test_platform_hook_refuses_the_default_attention_backend(self):
        args = SimpleNamespace(
            dtype=None,
            sampling_backend=None,
            disable_cuda_graph=False,
            cuda_graph_config=default_cuda_graph_config(),
            enable_torch_compile=False,
            disable_overlap_schedule=False,
            mem_fraction_static=None,
            tp_size=1,
            dp_size=1,
            attn_dp_size=1,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            enable_dynamic_chunking=False,
            page_size=None,
            kv_cache_dtype="auto",
            use_ray=False,
            max_total_tokens=None,
            speculative_eagle_topk=None,
            speculative_use_rejection_sampling=False,
            optimistic_prefill_attempts=0,
            max_queued_requests=None,
            enable_priority_scheduling=False,
            disaggregation_enable_kv_checksum=False,
            dcp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            tpu_compile_tracer="dynamo",
            json_model_override_args=None,
            enable_page_major_kv_layout=False,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_algorithm=None,
            pp_size=1,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            enable_hierarchical_cache=False,
            hicache_io_backend="kernel",
            enable_unified_memory=False,
        )
        with patch("sglang_tpu.patches._prepare_tpu_env"):
            # Mode off: accepted. This call also imports sglang_tpu.hooks before the mode
            # would make that import register the TPU-only kernels.
            TpuSRTPlatform().apply_server_args_defaults(args)
            with tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.override(True):
                with self.assertRaisesRegex(ValueError, "got 'pallas_tpu_rpa_v3'"):
                    TpuSRTPlatform().apply_server_args_defaults(args)


class TestTpuPlatformIdentity(CustomTestCase):
    """Platform identity and capability flags."""

    def setUp(self):
        self.platform = TpuSRTPlatform()

    def test_enum_is_tpu(self):
        self.assertEqual(self.platform._enum, PlatformEnum.TPU)

    def test_device_name(self):
        self.assertEqual(self.platform.device_name, "tpu")
        self.assertEqual(self.platform.device_type, "tpu")

    def test_is_tpu(self):
        self.assertTrue(self.platform.is_tpu())
        self.assertFalse(self.platform.is_cuda())
        self.assertFalse(self.platform.is_npu())

    def test_supports_fp8_false(self):
        self.assertFalse(self.platform.supports_fp8())

    def test_pin_memory_unavailable(self):
        self.assertFalse(self.platform.is_pin_memory_available())

    def test_async_d2h_stays_non_blocking_without_pinned_memory(self):
        """With no pinned memory, async_d2h must still enqueue a non-blocking copy;
        a blocking one stalls the host until all queued device work finishes."""
        from sglang.srt.utils import device as device_utils

        tensor = MagicMock()
        tensor.device = torch.device("meta")
        with patch.object(device_utils, "current_platform", self.platform):
            host = device_utils.async_d2h(tensor)
        tensor.to.assert_called_once_with("cpu", non_blocking=True)
        self.assertIs(host, tensor.to.return_value)

    def test_cuda_graph_disabled(self):
        self.assertFalse(self.platform.capabilities.graph_capture)
        self.assertFalse(self.platform.capabilities.piecewise_graph)

    def test_decode_context_parallel_shards_every_kv_pool(self):
        self.assertTrue(self.platform.supports_decode_context_parallel())
        self.assertTrue(self.platform.dcp_shards_every_kv_pool())
        self.assertFalse(self.platform.runs_mla_dcp_in_model())
        self.assertTrue(self.platform.dcp_draft_pool_uses_token_pages())

    def test_dispatch_key(self):
        self.assertEqual(self.platform.get_dispatch_key_name(), "tpu")

    def test_compile_backend(self):
        self.assertEqual(self.platform.get_compile_backend(), "tpu")

    def test_distributed_backend(self):
        self.assertEqual(self.platform.get_torch_distributed_backend_str(), "tpu_dist")

    def test_default_attention_backend(self):
        self.assertEqual(
            self.platform.get_default_attention_backend(), "pallas_tpu_rpa_v3"
        )


class TestTpuPlatformInitialization(CustomTestCase):
    def setUp(self):
        self.platform = TpuSRTPlatform()
        # init_backend registers class replacements process-wide; each test runs on
        # an empty registry and puts back what was registered before.
        for registry in (oot_classes._OOT_REPLACEMENTS, oot_classes._OOT_BASES):
            patcher = patch.dict(registry, clear=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_rejects_backend_initialization_without_worker_world_size(self):
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("sglang_tpu.patches._prepare_tpu_env") as prepare_tpu_env,
            patch("sglang_tpu.patches.apply_tpu_patches") as apply_tpu_patches,
        ):
            os.environ.pop("WORLD_SIZE", None)
            with self.assertRaisesRegex(RuntimeError, "requires worker WORLD_SIZE"):
                self.platform.init_backend()

        prepare_tpu_env.assert_not_called()
        apply_tpu_patches.assert_not_called()

    def test_worker_world_size_prepares_environment_before_runtime_patches(self):
        calls = []
        fake_torch_tpu = ModuleType("torch_tpu")

        def prepare(world_size, **kwargs):
            calls.append(("prepare", world_size, kwargs))
            os.environ["LIBTPU_INIT_ARGS"] = "--xla_user=1 --xla_override=0"

        with (
            patch.dict(
                os.environ,
                {"WORLD_SIZE": "16", "LIBTPU_INIT_ARGS": "--xla_user=1"},
                clear=False,
            ),
            _module_entry("torch_tpu", fake_torch_tpu),
            compiler_config.patch(cache_key_tag=""),
            patch(
                "sglang_tpu.patches._prepare_tpu_env",
                side_effect=prepare,
            ),
            patch(
                "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key",
                side_effect=lambda: calls.append(
                    ("cache_key", os.environ["LIBTPU_INIT_ARGS"])
                ),
            ),
            patch(
                "sglang_tpu.patches.apply_tpu_patches",
                side_effect=lambda: calls.append(("patch", None)),
            ),
            patch(
                "sglang_tpu.tpu_platform.rank_slice._load",
                side_effect=lambda: calls.append(("rank_slice", None)),
            ),
            patch(
                "sglang_tpu.tpu_platform.traced_rank._load",
                side_effect=lambda: calls.append(("traced_rank", None)),
            ),
            patch("sglang_tpu.tpu_platform._register_models"),
            patch("sglang_tpu.quantization.moe.register_moe_quantization_methods"),
        ):
            self.platform.init_backend()

        # The compile cache key must see the flags _prepare_tpu_env appends.
        self.assertEqual(
            calls,
            [
                (
                    "prepare",
                    16,
                    {"resolve_single_host_topology": True},
                ),
                ("cache_key", "--xla_user=1 --xla_override=0"),
                ("patch", None),
                ("rank_slice", None),
                ("traced_rank", None),
            ],
        )

    def _init_backend_steps(self, platform):
        """Run the real init_backend with native setup stubbed; return the registrations."""
        steps = []
        with (
            patch.dict(os.environ, {"WORLD_SIZE": "1"}, clear=False),
            patch.dict(sys.modules, {"torch_tpu": ModuleType("torch_tpu")}),
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch(
                "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key"
            ),
            patch("sglang_tpu.patches.apply_tpu_patches"),
            patch("sglang_tpu.tpu_platform.rank_slice._load"),
            patch("sglang_tpu.tpu_platform.traced_rank._load"),
            patch(
                "sglang_tpu.tpu_platform._register_models",
                side_effect=lambda: steps.append("models"),
            ),
            patch(
                "sglang_tpu.quantization.moe.register_moe_quantization_methods",
                side_effect=lambda: steps.append("moe_methods"),
            ),
        ):
            platform.init_backend()
        return steps

    def test_both_identities_register_the_tpu_moe_methods(self):
        """Without the registration TPU builds the core MoE methods, which lost their TPU path."""
        from sglang_tpu.platform import _WORKER_BOOTSTRAP_MARKER, TpuOOTPlatform

        # After the model registry has imported the core models (their subclasses).
        expected = ["models", "moe_methods"]
        self.assertEqual(self._init_backend_steps(TpuSRTPlatform()), expected)
        with patch.dict(os.environ, {_WORKER_BOOTSTRAP_MARKER: "dp1_dprank0_tp1"}):
            self.assertEqual(self._init_backend_steps(TpuOOTPlatform()), expected)
        # Outside the worker bootstrap the OOT identity defers the whole init.
        with patch.dict(os.environ):
            os.environ.pop(_WORKER_BOOTSTRAP_MARKER, None)
            self.assertEqual(self._init_backend_steps(TpuOOTPlatform()), [])

    def test_reentry_during_model_registration_registers_once(self):
        """init_backend re-entered while registering models (model_runner's OOT import
        hook does this) must not register the TPU models a second time."""
        session = MagicMock()
        self.platform._dp_replica_session = session

        def register():
            self.platform.init_backend()

        with (
            patch.dict(os.environ, {"WORLD_SIZE": "1"}, clear=False),
            _module_entry("torch_tpu", ModuleType("torch_tpu")),
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch(
                "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key"
            ),
            patch("sglang_tpu.patches.apply_tpu_patches"),
            patch("sglang_tpu.tpu_platform.rank_slice._load"),
            patch("sglang_tpu.tpu_platform.traced_rank._load"),
            patch(
                "sglang_tpu.tpu_platform._register_models",
                side_effect=register,
            ) as register_models,
            patch("sglang_tpu.quantization.moe.register_moe_quantization_methods"),
        ):
            self.platform.init_backend()

        register_models.assert_called_once_with()
        session.initialize.assert_called_once_with()
        session.initialize.return_value.__enter__.assert_called_once_with()
        session.initialize.return_value.__exit__.assert_called_once_with(
            None, None, None
        )
        self.assertIsNone(self.platform._dp_replica_session)

    def test_both_identities_register_the_dense_fp8_replacements(self):
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
        with patch.dict(os.environ, clear=False):
            os.environ.pop(_WORKER_BOOTSTRAP_MARKER, None)
            # model_runner's import-time call under tpu_oot defers to the worker.
            TpuOOTPlatform().init_backend()
        self.assertIs(type(Fp8LinearMethod(config)), Fp8LinearMethod)

        for platform in (TpuSRTPlatform(), TpuOOTPlatform()):
            with self.subTest(platform=type(platform).__name__):
                clear_oot_replacements()
                with (
                    patch.dict(
                        os.environ,
                        {"WORLD_SIZE": "1", _WORKER_BOOTSTRAP_MARKER: "0"},
                        clear=False,
                    ),
                    _module_entry("torch_tpu", ModuleType("torch_tpu")),
                    patch("sglang_tpu.patches._prepare_tpu_env"),
                    patch(
                        "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key"
                    ),
                    patch("sglang_tpu.patches.apply_tpu_patches"),
                    patch("sglang_tpu.tpu_platform.rank_slice._load"),
                    patch("sglang_tpu.tpu_platform.traced_rank._load"),
                    patch("sglang_tpu.tpu_platform._register_models"),
                ):
                    platform.init_backend()
                method = Fp8LinearMethod(config)
                self.assertEqual(type(method).__name__, "TpuDenseFp8LinearMethod")
                self.assertIs(oot_base_class(type(method)), Fp8LinearMethod)

    def test_replicas_reject_a_shared_trainer_slice_before_native_setup(self):
        self.platform._dp_replica_session = ReplicaSession(1, 2, 4, 2, device=4)
        fake_bootstrap = SimpleNamespace(
            spec=lambda: object(),
            enter_slice_env=MagicMock(),
            join=MagicMock(),
            joined=lambda: False,
        )
        with (
            patch.dict(
                os.environ,
                {"RANK": "0", "WORLD_SIZE": "4", "SGLANG_TPU_SHARED_SLICE": "4,16,h:1"},
            ),
            patch(
                "sglang_tpu.tpu_platform.get_shared_slice_bootstrap",
                return_value=fake_bootstrap,
            ),
            patch("sglang_tpu.patches._prepare_tpu_env") as prepare,
        ):
            with self.assertRaisesRegex(
                ValueError, "cannot share a slice with a trainer"
            ):
                self.platform.init_backend()
            self.assertEqual(os.environ["RANK"], "0")
            self.assertEqual(os.environ["WORLD_SIZE"], "4")
        fake_bootstrap.enter_slice_env.assert_not_called()
        prepare.assert_not_called()

    def test_registers_every_pallas_attention_backend_choice(self):
        """Core does not register the pallas_tpu_* backends; a CLI choice the
        plugin forgets to register, or maps to the wrong class, fails only when
        a worker builds it."""
        from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS,
        )
        from sglang_tpu.tpu_platform import _register_attention_backends

        # Stand-in modules: the real backends import jax, which the CPU gate lacks.
        backend_classes = {
            "pallas_tpu_flash": ("attention_pallas", "TpuPallasAttnBackend"),
            "pallas_tpu_rpa_v3": (
                "attention_pallas_rpa_v3",
                "TpuPallasRpaV3AttnBackend",
            ),
            "pallas_tpu_rpa_batched": (
                "attention_pallas_rpa_batched",
                "TpuPallasRpaBatchedAttnBackend",
            ),
            "pallas_tpu_mla": ("attention_pallas_mla", "TpuPallasMlaAttnBackend"),
            "pallas_tpu_mla_sparse": (
                "attention_pallas_mla_sparse",
                "TpuPallasSparseMlaAttnBackend",
            ),
        }
        modules, expected = {}, {}
        for name, (module_name, class_name) in backend_classes.items():
            module = ModuleType(f"sglang_tpu.{module_name}")
            backend_cls = type(class_name, (), {"__init__": lambda self, runner: None})
            setattr(module, class_name, backend_cls)
            modules[module.__name__] = module
            expected[name] = backend_cls
        pallas_choices = {
            name for name in ATTENTION_BACKEND_CHOICES if name.startswith("pallas_tpu_")
        }
        self.assertEqual(pallas_choices, expected.keys())
        with patch.dict(ATTENTION_BACKENDS), patch.dict(sys.modules, modules):
            _register_attention_backends()
            for name, backend_cls in expected.items():
                with self.subTest(backend=name):
                    self.assertIs(type(ATTENTION_BACKENDS[name]("runner")), backend_cls)

    def test_default_vision_attention_backend_is_registered(self):
        from sglang.srt.layers.attention.vision import QKV_BACKEND_IMPL
        from sglang_tpu.attention.vision import VisionTpuAttention
        from sglang_tpu.tpu_platform import _register_attention_backends

        with patch.dict(QKV_BACKEND_IMPL):
            _register_attention_backends()
            self.assertIs(
                QKV_BACKEND_IMPL[self.platform.get_default_vision_attention_backend()],
                VisionTpuAttention,
            )

    def test_hybrid_linear_attention_builds_the_pallas_backends_in_both_modes(self):
        """attn_backend_wrapper builds core's GDN / KDA class through the
        linear-attention registry; on TPU (in-tree and OOT identity) that must
        build the Pallas backends."""
        from sglang.srt.layers.attention import attention_registry as registry
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.attention.vision import QKV_BACKEND_IMPL
        from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend
        from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend
        from sglang_tpu.tpu_platform import _register_attention_backends

        with (
            patch.dict(registry.ATTENTION_BACKENDS),
            patch.dict(registry.DRAFT_ATTENTION_BACKENDS),
            patch.dict(registry.OOT_LINEAR_ATTENTION_BACKENDS, clear=True),
            patch.dict(QKV_BACKEND_IMPL),
        ):
            _register_attention_backends()
            for platform in (TpuSRTPlatform(), TpuOOTPlatform()):
                for core_cls, tpu_cls in (
                    (GDNAttnBackend, TpuGDNAttnBackend),
                    (KDAAttnBackend, TpuKDAAttnBackend),
                ):
                    with (
                        self.subTest(platform=type(platform), backend=core_cls),
                        patch("sglang.srt.platforms.current_platform", platform),
                        patch.object(tpu_cls, "__init__", return_value=None) as init,
                    ):
                        backend = registry._create_linear_attention_backend(
                            "runner", core_cls
                        )
                        self.assertIs(type(backend), tpu_cls)
                        init.assert_called_once_with("runner")


class TestTpuReplicaGroupSelection(CustomTestCase):
    def test_replica_coordinator_requires_active_session(self):
        platform = TpuSRTPlatform()
        with patch.object(shared_slice, "_state", shared_slice._State()):
            self.assertIs(platform.get_group_coordinator_cls(), GroupCoordinator)
            shared_slice.set_engine_session(shared_slice.EngineSession(4, 4, {}))
            self.assertIs(platform.get_group_coordinator_cls(), ReplicaGroupCoordinator)

    def test_default_platform_leaves_group_creation_to_sglang(self):
        self.assertIs(SRTPlatform().get_group_coordinator_cls(), GroupCoordinator)


class TestTpuCompileCache(CustomTestCase):
    def test_reports_tier1_cache_misses(self):
        with patch.object(
            torch,
            "tpu",
            SimpleNamespace(_get_cache_misses=lambda: 37),
            create=True,
        ):
            self.assertEqual(TpuSRTPlatform().get_compilation_cache_misses(), 37)

    def test_omits_cache_misses_when_runtime_has_no_counter(self):
        with patch.object(torch, "tpu", SimpleNamespace(), create=True):
            self.assertIsNone(TpuSRTPlatform().get_compilation_cache_misses())


class TestTpuPlatformMemory(CustomTestCase):
    """Device memory methods delegate to torch.accelerator.get_memory_info.

    The per-process HBM limit is read from the runtime (``(free, limit)``), not
    a static per-device-name table, so these mock get_memory_info + get_device
    to run without a real TPU.
    """

    def setUp(self):
        self.platform = TpuSRTPlatform()
        self.platform._backend_initialized = True

    def _patch_mem(self, free, limit):
        # get_device() builds torch.device("tpu", ...) which is invalid off-TPU;
        # stub it, and stub the runtime memory query to (free, limit).
        return (
            patch.object(self.platform, "get_device", return_value=None),
            patch("torch.accelerator.get_memory_info", return_value=(free, limit)),
        )

    def test_uninitialized_returns_zero_without_calling_runtime(self):
        uninit_platform = TpuSRTPlatform()
        with patch("torch.accelerator.get_memory_info") as mock_mem:
            self.assertEqual(uninit_platform.get_device_total_memory(), 0)
            self.assertEqual(uninit_platform.get_current_memory_usage(), 0.0)
            mock_mem.assert_not_called()

    def test_total_memory_returns_reported_limit(self):
        dev, mem = self._patch_mem(10 << 30, 96 << 30)
        with dev as get_device, mem:
            self.assertEqual(self.platform.get_device_total_memory(2), 96 << 30)
            get_device.assert_called_once_with(0)

    def test_current_memory_usage_is_total_minus_free(self):
        dev, mem = self._patch_mem(10 << 30, 96 << 30)
        with dev as get_device, mem:
            self.assertEqual(
                self.platform.get_current_memory_usage(torch.device("cpu", 2)),
                float(86 << 30),
            )
            get_device.assert_called_once_with(0)

    def test_available_memory_returns_free_and_total(self):
        dev, mem = self._patch_mem(10 << 30, 96 << 30)
        with dev, mem:
            free, total = self.platform.get_available_memory()
            self.assertEqual(total, 96 << 30)
            self.assertEqual(free, 10 << 30)


def _require_resolved_dp_layout(overrides):
    """Platform defaults only ever see the resolved DP layout.

    handle_deprecated_dp_attention rewrites `--dp-size N --enable-dp-attention`
    to attn_dp_size=N, dp_size=1, enable_dp_attention=False before platform
    defaults run. Handing the hook the deprecated spelling tests a state
    production never reaches: these cases stayed green while the DP-attention
    refusals they cover had stopped firing.
    """
    if overrides.get("enable_dp_attention"):
        raise AssertionError(
            "pass attn_dp_size=N: the pipeline resolves enable_dp_attention "
            "before platform defaults run"
        )


class TestTpuPlatformServerDefaults(CustomTestCase):
    """apply_server_args_defaults sets correct values."""

    def _args(self, **overrides):
        _require_resolved_dp_layout(overrides)
        # apply_server_args_defaults declares rather than writes, so the assertions read the
        # decisions back with resolution_result, as the projection does.
        defaults = dict(
            dtype=None,
            attention_backend=None,
            sampling_backend=None,
            disable_cuda_graph=False,
            cuda_graph_config=default_cuda_graph_config(),
            enable_torch_compile=False,
            disable_overlap_schedule=False,
            mem_fraction_static=None,
            tp_size=1,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            enable_dynamic_chunking=False,
            page_size=None,
            kv_cache_dtype="auto",
            use_ray=False,
            hicache_io_backend=None,
            max_total_tokens=None,
            speculative_algorithm=None,
            speculative_eagle_topk=None,
            speculative_use_rejection_sampling=False,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            optimistic_prefill_attempts=0,
            max_queued_requests=None,
            enable_priority_scheduling=False,
            disaggregation_enable_kv_checksum=False,
            dcp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            enable_hierarchical_cache=False,
            enable_page_major_kv_layout=False,
            enable_unified_memory=False,
            tpu_compile_tracer="dynamo",
            json_model_override_args=None,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _apply(self, args):
        platform = TpuSRTPlatform()
        with patch("sglang_tpu.patches._prepare_tpu_env"):
            platform.apply_server_args_defaults(args)

    def _resolved(self, args, field):
        """What resolution decided for ``field``, else what the caller supplied."""
        from sglang.srt.arg_groups.overrides import resolution_result

        return resolution_result(args, field)

    def test_rejects_optimistic_prefill_on_tpu_sync_pd(self):
        """Optimistic prefill on tpu-sync parks KV for requests the decode has
        no pages for, and deadlocked the PD pools under burst load."""
        for mode, backend in (
            ("prefill", "tpu-sync"),
            ("decode", "tpu-sync"),
            ("prefill", "raiden"),
            ("decode", "raiden"),
            ("prefill", "mooncake"),
        ):
            with self.subTest(mode=mode, backend=backend):
                args = self._args(
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend=backend,
                    optimistic_prefill_attempts=1,
                )
                with self.assertRaisesRegex(
                    ValueError, "--optimistic-prefill-attempts must be 0"
                ):
                    self._apply(args)

    def test_rejects_max_queued_requests_under_pd(self):
        """The two sides admit independently, so a queue cap cannot be enforced
        consistently; refuse at start-up instead of silently ignoring it."""
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                args = self._args(disaggregation_mode=mode, max_queued_requests=4)
                with self.assertRaisesRegex(
                    ValueError, "--max-queued-requests is not supported"
                ):
                    self._apply(args)

    def test_queue_limit_allowed_outside_pd(self):
        for overrides in (
            dict(max_queued_requests=4, enable_priority_scheduling=True),
            dict(max_queued_requests=0),
            dict(disaggregation_mode="decode"),
        ):
            with self.subTest(**overrides):
                self._apply(self._args(**overrides))

    def test_optimistic_prefill_allowed_outside_tpu_sync_pd(self):
        for overrides in (
            dict(
                disaggregation_mode="decode",
                disaggregation_transfer_backend="fake",
                optimistic_prefill_attempts=1,
            ),
            dict(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="tpu-sync",
                optimistic_prefill_attempts=0,
                max_queued_requests=None,
                enable_priority_scheduling=False,
            ),
            dict(
                disaggregation_transfer_backend="tpu-sync",
                optimistic_prefill_attempts=1,
            ),
        ):
            with self.subTest(**overrides):
                self._apply(self._args(**overrides))

    def test_tpu_sync_transfer_backend_is_silent(self):
        for mode in ("prefill", "decode", "null"):
            with self.subTest(mode=mode):
                args = self._args(
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend="tpu-sync",
                )
                with self.assertNoLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ):
                    self._apply(args)
                self.assertEqual(
                    self._resolved(args, "disaggregation_transfer_backend"), "tpu-sync"
                )

    def test_deprecated_raiden_and_default_mooncake_warn_and_resolve_to_tpu_sync(self):
        for mode, backend, expected_warning in (
            ("prefill", "raiden", "deprecated"),
            ("null", "raiden", "deprecated"),
            ("prefill", "mooncake", "defaulting to 'tpu-sync'"),
            ("decode", "mooncake", "defaulting to 'tpu-sync'"),
        ):
            with self.subTest(mode=mode, backend=backend):
                args = self._args(
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend=backend,
                )
                with self.assertLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ) as logs:
                    self._apply(args)
                self.assertEqual(
                    self._resolved(args, "disaggregation_transfer_backend"), "tpu-sync"
                )
                joined = "\n".join(logs.output)
                self.assertIn(expected_warning, joined)
                self.assertIn("tpu-sync", joined)

    def test_retired_tpu_transfer_backend_is_rejected(self):
        for mode in ("prefill", "decode", "null"):
            with self.subTest(mode=mode):
                args = self._args(
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend="tpu",
                )
                with self.assertRaisesRegex(ValueError, "retired.*tpu-sync"):
                    self._apply(args)

    def test_custom_transfer_backend_is_preserved(self):
        for backend in ("custom_kv_backend", "nixl"):
            with self.subTest(backend=backend):
                args = self._args(
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend=backend,
                )
                with self.assertNoLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ):
                    self._apply(args)
                self.assertEqual(
                    self._resolved(args, "disaggregation_transfer_backend"), backend
                )

    def test_oot_platform_matches_tpu_sync_transfer_backend_resolution(self):
        from sglang_tpu.platform import TpuOOTPlatform

        platform = TpuOOTPlatform()
        for backend in ("tpu-sync", "raiden", "mooncake"):
            with self.subTest(backend=backend):
                args = self._args(
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend=backend,
                )
                with patch("sglang_tpu.patches._prepare_tpu_env"):
                    platform.apply_server_args_defaults(args)
                self.assertEqual(
                    self._resolved(args, "disaggregation_transfer_backend"), "tpu-sync"
                )

    def test_colocated_default_mooncake_does_not_warn_or_override(self):
        args = self._args(
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
        )
        with self.assertNoLogs("sglang_tpu.tpu_platform", level=logging.WARNING):
            self._apply(args)
        self.assertEqual(
            self._resolved(args, "disaggregation_transfer_backend"), "mooncake"
        )

    def test_fake_backend_on_tpu_warns_once_and_stays_fake(self):
        from sglang.srt.arg_groups.overrides import record_foreign_defaults

        sa = ServerArgs(
            model_path="dummy",
            device="tpu",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="fake",
            cuda_graph_config=default_cuda_graph_config(),
        )
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            self.assertLogs("sglang_tpu.tpu_platform", level=logging.WARNING) as logs,
        ):
            run_hook(handle_pd_disaggregation, sa)
            record_foreign_defaults(
                sa, "platform:tpu", TpuSRTPlatform().apply_server_args_defaults
            )
        self.assertEqual(
            resolution_result(sa, "disaggregation_transfer_backend"), "fake"
        )
        fake_warnings = [m for m in logs.output if "'fake'" in m]
        self.assertEqual(len(fake_warnings), 1)

    def test_pd_disaggregation_hook_resolves_tpu_backend_before_core_checks(self):
        for backend, expect_warning in (
            ("tpu-sync", False),
            ("raiden", True),
            ("mooncake", True),
        ):
            with self.subTest(backend=backend):
                sa = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend=backend,
                )
                if expect_warning:
                    with self.assertLogs(
                        "sglang_tpu.tpu_platform", level=logging.WARNING
                    ) as logs:
                        run_hook(handle_pd_disaggregation, sa)
                    self.assertIn("tpu-sync", "\n".join(logs.output))
                else:
                    with self.assertNoLogs(
                        "sglang_tpu.tpu_platform", level=logging.WARNING
                    ):
                        run_hook(handle_pd_disaggregation, sa)
                self.assertEqual(
                    resolution_result(sa, "disaggregation_transfer_backend"), "tpu-sync"
                )

    def test_pd_disaggregation_hook_preserves_custom_backend_and_rejects_tpu(self):
        sa_custom = ServerArgs(
            model_path="dummy",
            device="tpu",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="custom_kv_backend",
        )
        with self.assertNoLogs("sglang_tpu.tpu_platform", level=logging.WARNING):
            run_hook(handle_pd_disaggregation, sa_custom)
        self.assertEqual(
            resolution_result(sa_custom, "disaggregation_transfer_backend"),
            "custom_kv_backend",
        )

        sa_tpu = ServerArgs(
            model_path="dummy",
            device="tpu",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="tpu",
        )
        with self.assertRaisesRegex(ValueError, "retired.*tpu-sync"):
            run_hook(handle_pd_disaggregation, sa_tpu)

    def test_pd_disaggregation_hook_leaves_non_tpu_untouched(self):
        sa = ServerArgs(
            model_path="dummy",
            device="cuda",
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
        )
        with self.assertNoLogs("sglang_tpu.tpu_platform", level=logging.WARNING):
            run_hook(handle_pd_disaggregation, sa)
        self.assertEqual(
            resolution_result(sa, "disaggregation_transfer_backend"), "mooncake"
        )

    def test_cli_accepts_tpu_sync_and_raiden_and_rejects_tpu(self):
        from sglang.srt.disaggregation.registry import unregister_transfer_backend
        from sglang_tpu.disaggregation import register_tpu_transfer_backend
        from sglang_tpu.disaggregation.raiden import (
            RaidenKVBootstrapServer,
            RaidenKVManager,
            RaidenKVReceiver,
            RaidenKVSender,
        )

        try:
            TransferBackend("tpu-sync")
            already_registered = True
        except ValueError:
            already_registered = False
        register_tpu_transfer_backend()
        if not already_registered:
            self.addCleanup(unregister_transfer_backend, "tpu-sync")

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        tpu_sync = TransferBackend("tpu-sync")
        for backend in ("tpu-sync", "raiden"):
            with self.subTest(backend=backend):
                parsed = parser.parse_args(
                    [
                        "--model-path",
                        "dummy",
                        "--disaggregation-transfer-backend",
                        backend,
                    ]
                )
                self.assertEqual(parsed.disaggregation_transfer_backend, backend)
                self.assertIs(TransferBackend(backend), tpu_sync)

        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--model-path", "dummy", "--disaggregation-transfer-backend", "tpu"]
            )
        with self.assertRaises(ValueError):
            TransferBackend("tpu")

        self.assertFalse(hasattr(TransferBackend, "TPU"))
        self.assertFalse(hasattr(TransferBackend, "TPU_SYNC"))
        self.assertFalse(hasattr(TransferBackend, "RAIDEN"))
        self.assertIs(TransferBackend("raiden"), tpu_sync)
        self.assertEqual(tpu_sync.value, "tpu-sync")
        self.assertIs(
            get_kv_class(tpu_sync, KVClassType.MANAGER),
            RaidenKVManager,
        )
        self.assertIs(
            get_kv_class(tpu_sync, KVClassType.SENDER),
            RaidenKVSender,
        )
        self.assertIs(
            get_kv_class(tpu_sync, KVClassType.RECEIVER),
            RaidenKVReceiver,
        )
        self.assertIs(
            get_kv_class(tpu_sync, KVClassType.BOOTSTRAP_SERVER),
            RaidenKVBootstrapServer,
        )

    def test_tpu_sync_hicache_io_backend_is_silent_and_pins_req_to_token(self):
        for enable_hicache in (True, False):
            with (
                self.subTest(enable_hicache=enable_hicache),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", None)
                args = self._args(
                    enable_hierarchical_cache=enable_hicache,
                    hicache_io_backend="tpu-sync",
                )
                with self.assertNoLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ):
                    self._apply(args)
                self.assertEqual(self._resolved(args, "hicache_io_backend"), "tpu-sync")
                self.assertIn("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", os.environ)
                self.assertTrue(envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.get())

    def test_hicache_io_backend_aliases_and_defaults_warn_and_resolve_to_tpu_sync(self):
        cases = (
            ("raiden", dict(enable_hierarchical_cache=True), "deprecated"),
            ("raiden", dict(enable_hierarchical_cache=False), "deprecated"),
            (
                "kernel",
                dict(enable_hierarchical_cache=True),
                "defaulting to 'tpu-sync'",
            ),
            (
                "kernel",
                dict(disaggregation_decode_enable_offload_kvcache=True),
                "defaulting to 'tpu-sync'",
            ),
            (
                "kernel",
                dict(disaggregation_decode_retraction_backup="host_pool"),
                "defaulting to 'tpu-sync'",
            ),
        )
        for backend, extra, expected_warning in cases:
            with (
                self.subTest(backend=backend, extra=extra),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", None)
                args = self._args(hicache_io_backend=backend, **extra)
                with self.assertLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ) as logs:
                    self._apply(args)
                self.assertEqual(self._resolved(args, "hicache_io_backend"), "tpu-sync")
                self.assertIn("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", os.environ)
                self.assertTrue(envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.get())
                joined = "\n".join(logs.output)
                self.assertIn(expected_warning, joined)
                self.assertIn("tpu-sync", joined)

    def test_hicache_tpu_io_backend_raises(self):
        for enable_hicache in (True, False):
            with self.subTest(enable_hicache=enable_hicache):
                args = self._args(
                    enable_hierarchical_cache=enable_hicache,
                    hicache_io_backend="tpu",
                )
                with self.assertRaisesRegex(
                    ValueError, "--hicache-io-backend 'tpu' is not supported on TPU"
                ):
                    self._apply(args)

    def test_hicache_torch_tpu_custom_and_inactive_backends_are_preserved_silently(
        self,
    ):
        cases = (
            ("torch_tpu", dict(enable_hierarchical_cache=True)),
            ("torch_tpu", dict(enable_hierarchical_cache=False)),
            ("custom_hicache_backend", dict(enable_hierarchical_cache=True)),
            ("direct", dict(enable_hierarchical_cache=True)),
            ("kernel", dict(enable_hierarchical_cache=False)),
            (
                "kernel",
                dict(
                    enable_hierarchical_cache=False,
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend="tpu-sync",
                    disaggregation_decode_retraction_backup=None,
                ),
            ),
        )
        for backend, extra in cases:
            with (
                self.subTest(backend=backend, extra=extra),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", None)
                args = self._args(hicache_io_backend=backend, **extra)
                with self.assertNoLogs(
                    "sglang_tpu.tpu_platform", level=logging.WARNING
                ):
                    self._apply(args)
                self.assertEqual(self._resolved(args, "hicache_io_backend"), backend)
                self.assertIsNone(os.environ.get("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST"))

    def test_oot_platform_matches_tpu_sync_hicache_io_backend_resolution(self):
        from sglang_tpu.platform import TpuOOTPlatform

        platform = TpuOOTPlatform()
        for backend in ("tpu-sync", "raiden", "kernel"):
            with (
                self.subTest(backend=backend),
                patch.dict(os.environ, {}, clear=False),
            ):
                args = self._args(
                    enable_hierarchical_cache=True,
                    hicache_io_backend=backend,
                )
                with patch("sglang_tpu.patches._prepare_tpu_env"):
                    platform.apply_server_args_defaults(args)
                self.assertEqual(self._resolved(args, "hicache_io_backend"), "tpu-sync")

        with patch("sglang_tpu.patches._prepare_tpu_env"):
            with self.assertRaisesRegex(
                ValueError, "--hicache-io-backend 'tpu' is not supported on TPU"
            ):
                platform.apply_server_args_defaults(
                    self._args(
                        enable_hierarchical_cache=True,
                        hicache_io_backend="tpu",
                    )
                )

    def test_hicache_hook_resolves_tpu_backend_once_and_ignores_non_tpu(self):
        from sglang.srt.configs.model_config import AttentionArch

        for backend, expect_warning in (
            ("tpu-sync", False),
            ("raiden", True),
            ("kernel", True),
        ):
            with (
                self.subTest(backend=backend),
                patch.dict(os.environ, {}, clear=False),
            ):
                sa = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    enable_hierarchical_cache=True,
                    hicache_ratio=2.0,
                    hicache_io_backend=backend,
                    hicache_mem_layout="page_first_fused",
                    attention_backend="pallas_tpu_rpa_v3",
                    cuda_graph_config=default_cuda_graph_config(),
                )
                sa._model_config = MagicMock()
                sa._model_config.attention_arch = AttentionArch.MHA
                sa._model_config.is_hybrid_swa = False
                if expect_warning:
                    with self.assertLogs(
                        "sglang_tpu.tpu_platform", level=logging.WARNING
                    ) as logs:
                        self._apply(sa)
                        run_hook(handle_hicache, sa)
                    hicache_warnings = [
                        m for m in logs.output if "--hicache-io-backend" in m
                    ]
                    self.assertEqual(len(hicache_warnings), 1)
                else:
                    with self.assertNoLogs(
                        "sglang_tpu.tpu_platform", level=logging.WARNING
                    ):
                        self._apply(sa)
                        run_hook(handle_hicache, sa)
                self.assertEqual(
                    resolution_result(sa, "hicache_io_backend"), "tpu-sync"
                )

        cuda_sa = ServerArgs(
            model_path="dummy",
            device="cuda",
            enable_hierarchical_cache=True,
            hicache_ratio=2.0,
            hicache_io_backend="kernel",
            hicache_mem_layout="page_first",
        )
        with self.assertNoLogs("sglang_tpu.tpu_platform", level=logging.WARNING):
            run_hook(handle_hicache, cuda_sa)
        self.assertEqual(resolution_result(cuda_sa, "hicache_io_backend"), "kernel")

    def test_cli_accepts_tpu_sync_hicache_io_backend_and_rejects_tpu(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        for backend in ("tpu-sync", "raiden", "torch_tpu"):
            with self.subTest(backend=backend):
                parsed = parser.parse_args(
                    ["--model-path", "dummy", "--hicache-io-backend", backend]
                )
                self.assertEqual(parsed.hicache_io_backend, backend)
        with self.assertRaises(SystemExit):
            parser.parse_args(["--model-path", "dummy", "--hicache-io-backend", "tpu"])

    def test_rejects_kv_checksum(self):
        """The KV checksum is CUDA-only. On TPU the prefill passed its health
        checks and then every rank died on the first real request (#1177)."""
        for mode in ("prefill", "decode", "null"):
            with self.subTest(mode=mode):
                args = self._args(
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend="raiden",
                    disaggregation_enable_kv_checksum=True,
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "--disaggregation-enable-kv-checksum is not supported on TPU",
                ):
                    self._apply(args)

    def test_kv_checksum_off_allowed(self):
        self._apply(
            self._args(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="raiden",
                disaggregation_enable_kv_checksum=False,
            )
        )

    def test_defaults_applied(self):
        args = self._args(enable_torch_compile=False)
        self._apply(args)

        self.assertEqual(self._resolved(args, "dtype"), "bfloat16")
        self.assertEqual(self._resolved(args, "attention_backend"), "pallas_tpu_rpa_v3")
        self.assertEqual(self._resolved(args, "sampling_backend"), "tpu")
        self.assertTrue(self._resolved(args, "disable_cuda_graph"))
        graph_config = self._resolved(args, "cuda_graph_config")
        self.assertEqual(graph_config.decode.backend, Backend.DISABLED)
        self.assertEqual(graph_config.prefill.backend, Backend.DISABLED)
        # enable_torch_compile is opt-in on TPU and must not be forced off.
        self.assertFalse(self._resolved(args, "enable_torch_compile"))
        # Overlap is enabled on TPU via the thread-based path in
        # scheduler_overlap_mixin; the platform must NOT force-disable it.
        self.assertFalse(self._resolved(args, "disable_overlap_schedule"))
        self.assertEqual(self._resolved(args, "mem_fraction_static"), 0.40)

    def test_resolved_cuda_graphs_disabled_without_disabling_tpu_compile(self):
        graph_config = default_cuda_graph_config()
        graph_config.decode.backend = Backend.FULL
        graph_config.prefill.backend = Backend.BREAKABLE
        graph_config.decode.bs = [1, 4]
        args = self._args(cuda_graph_config=graph_config, enable_torch_compile=True)
        self._apply(args)

        resolved = self._resolved(args, "cuda_graph_config")
        self.assertEqual(resolved.decode.backend, Backend.DISABLED)
        self.assertEqual(resolved.prefill.backend, Backend.DISABLED)
        self.assertEqual(resolved.decode.bs, [1, 4])
        self.assertTrue(self._resolved(args, "enable_torch_compile"))
        self.assertEqual(graph_config.decode.backend, Backend.FULL)
        self.assertEqual(graph_config.prefill.backend, Backend.BREAKABLE)

    def test_rpa_backends_default_to_fp8_kv_cache(self):
        for backend in ("pallas_tpu_rpa_v3", "pallas_tpu_rpa_batched"):
            with self.subTest(backend=backend):
                args = self._args(attention_backend=backend)
                self._apply(args)
                self.assertEqual(self._resolved(args, "kv_cache_dtype"), "fp8_e4m3")

    def test_explicit_kv_cache_dtype_not_overridden(self):
        args = self._args(
            attention_backend="pallas_tpu_rpa_batched", kv_cache_dtype="bfloat16"
        )
        self._apply(args)
        self.assertEqual(self._resolved(args, "kv_cache_dtype"), "bfloat16")

    def test_non_rpa_backend_keeps_auto_kv_cache_dtype(self):
        # pallas_tpu_mla rejects an fp8 KV cache, so the fp8 default is scoped
        # to the RPA backends and must not leak to it.
        args = self._args(attention_backend="pallas_tpu_mla")
        self._apply(args)
        self.assertEqual(self._resolved(args, "kv_cache_dtype"), "auto")
        self.assertEqual(self._resolved(args, "page_size"), 64)

    def test_sparse_mla_backend_defaults_kv_cache_to_fp8(self):
        # Its kernels read an FP8 cache and nothing else, so "auto" cannot be
        # left to mean the model dtype.
        args = self._args(attention_backend="pallas_tpu_mla_sparse")
        self._apply(args)
        self.assertEqual(self._resolved(args, "kv_cache_dtype"), "fp8_e4m3")

    def test_batched_rpa_page_size_default_meets_the_kernel_floor(self):
        args = self._args(attention_backend="pallas_tpu_rpa_batched")
        self._apply(args)
        self.assertEqual(self._resolved(args, "page_size"), 256)

    def test_batched_rpa_rejects_a_page_size_below_the_floor(self):
        args = self._args(attention_backend="pallas_tpu_rpa_batched", page_size=64)
        with self.assertRaisesRegex(ValueError, "page-size >= 256"):
            self._apply(args)

    def test_explicit_page_size_above_the_floor_is_kept(self):
        args = self._args(attention_backend="pallas_tpu_rpa_batched", page_size=512)
        self._apply(args)
        self.assertEqual(self._resolved(args, "page_size"), 512)

    def test_enable_torch_compile_preserved_when_opted_in(self):
        args = self._args(enable_torch_compile=True)
        self._apply(args)
        self.assertTrue(self._resolved(args, "enable_torch_compile"))

    def test_registered_spec_algorithm_name_is_admitted(self):
        # Plugin registration may happen after platform defaults. Unknown names
        # pass this backend gate and are validated by the shared registry later.
        args = self._args(speculative_algorithm="MY_PLUGIN")
        self._apply(args)

    def test_unsupported_builtin_spec_algorithm_is_rejected(self):
        args = self._args(speculative_algorithm="NGRAM")
        with self.assertRaisesRegex(NotImplementedError, "only EAGLE"):
            self._apply(args)

    def test_dp_attention_requires_dp_lm_head_when_attn_tp_gt_1(self):
        args = self._args(
            tp_size=8,
            attn_dp_size=2,
            enable_dp_lm_head=False,
        )
        with self.assertRaisesRegex(
            ValueError, "When attention TP > 1 under DP attention on TPU"
        ):
            self._apply(args)

    def test_dp_attention_allows_valid_dp_lm_head_combos(self):
        # attn_tp_size > 1 with enable_dp_lm_head=True
        args = self._args(
            tp_size=8,
            attn_dp_size=2,
            enable_dp_lm_head=True,
        )
        self._apply(args)

        # attn_tp_size == 1 with enable_dp_lm_head=False
        args = self._args(
            tp_size=8,
            attn_dp_size=8,
            enable_dp_lm_head=False,
        )
        self._apply(args)

    def test_shared_head_experimental_drafts_need_dp_lm_head_at_attn_tp_1(self):
        """At attention TP 1 the target head shards over the full TP group, but these
        drafts share it inside the attention-TP group: they would draft from one shard."""

        for algorithm, enabled, error in (
            ("DFLASH", True, True),
            ("NEXTN", True, True),
            ("EAGLE3", True, False),
            ("DFLASH", False, False),
        ):
            args = self._args(
                tp_size=8,
                attn_dp_size=8,
                enable_dp_lm_head=False,
                speculative_algorithm=algorithm,
            )
            with (
                self.subTest(algorithm=algorithm, enabled=enabled),
                tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(enabled),
                tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(enabled),
            ):
                if error:
                    with self.assertRaisesRegex(ValueError, "--enable-dp-lm-head"):
                        self._apply(args)
                else:
                    self._apply(args)

    def test_configures_export_mesh_from_tp_size(self):
        args = self._args(tp_size=16)
        platform = TpuSRTPlatform()

        with patch("sglang_tpu.patches._prepare_tpu_env") as prepare_tpu_env:
            platform.apply_server_args_defaults(args)

        prepare_tpu_env.assert_called_once_with(16, setup_slicebuilder=True)

    def test_parent_defaults_do_not_import_torch_tpu(self):
        args = self._args(tp_size=8)
        platform = TpuSRTPlatform()
        imported_modules = []
        real_import = builtins.__import__

        def track_import(name, *args, **kwargs):
            imported_modules.append(name)
            return real_import(name, *args, **kwargs)

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sglang_tpu.env_override.apply_tpu_env_overrides"),
            patch("builtins.__import__", side_effect=track_import),
        ):
            platform.apply_server_args_defaults(args)

        self.assertFalse(
            any(
                name == "torch_tpu" or name.startswith("torch_tpu.")
                for name in imported_modules
            )
        )

    def test_explicit_dtype_not_overridden(self):
        args = self._args(dtype="float32")
        self._apply(args)
        self.assertEqual(self._resolved(args, "dtype"), "float32")

    def test_explicit_mem_fraction_not_overridden(self):
        args = self._args(mem_fraction_static=0.60)
        self._apply(args)
        self.assertEqual(self._resolved(args, "mem_fraction_static"), 0.60)

    def test_explicit_sampling_backend_not_overridden(self):
        args = self._args(sampling_backend="pytorch")
        self._apply(args)
        self.assertEqual(self._resolved(args, "sampling_backend"), "pytorch")


class TestPrefillContextParallelValidation(CustomTestCase):
    """apply_server_args_defaults gates the prefill context-parallel path."""

    _args = TestTpuPlatformServerDefaults._args
    _apply = TestTpuPlatformServerDefaults._apply
    _resolved = TestTpuPlatformServerDefaults._resolved

    def _apply_cp(self, architectures=("Qwen3MoeForCausalLM",), **overrides):
        fields = dict(
            tp_size=8,
            attn_cp_size=8,
            enable_prefill_cp=True,
            cp_strategy="zigzag",
            moe_dp_size=8,
            enable_torch_compile=True,
            tpu_compile_tracer="dynamo",
            model_path="model",
            trust_remote_code=False,
            revision=None,
        )
        fields.update(overrides)
        args = self._args(**fields)
        hf_config = SimpleNamespace(architectures=list(architectures))
        with patch(
            "sglang.srt.hf_transformers.config.get_config",
            return_value=hf_config,
        ):
            self._apply(args)
        return args

    def test_resolves_the_cp_backend_and_turns_off_sparse_core_gathers(self):
        """On the current libtpu the context-parallel forward returns wrong tokens
        or halts with the XLA SparseCore offloads; a user's own libtpu flag value
        stays. The fused MoE's SparseCore gather stays on."""
        user_flag = "--xla_tpu_offload_gather_to_sparsecore=true"
        env = {
            "SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "0",
            "SGLANG_TPU_FUSED_MOE_SC_GATHER": "1",
            "LIBTPU_INIT_ARGS": user_flag,
        }
        with patch.dict(os.environ, env):
            args = self._apply_cp()
            self.assertEqual(
                self._resolved(args, "attention_backend"), "pallas_tpu_rpa_batched"
            )
            self.assertEqual(self._resolved(args, "sampling_backend"), "pytorch")
            self.assertTrue(envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.get())
            self.assertTrue(tpu_envs.SGLANG_TPU_FUSED_MOE_SC_GATHER.get())
            libtpu_args = os.environ["LIBTPU_INIT_ARGS"].split()
        self.assertIn(user_flag, libtpu_args)
        self.assertNotIn("--xla_tpu_offload_gather_to_sparsecore=false", libtpu_args)
        self.assertIn(
            "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
            libtpu_args,
        )

    def test_without_context_parallelism_sparse_core_stays_on(self):
        """The SparseCore workarounds would slow every other server down."""
        with patch.dict(os.environ, {"LIBTPU_INIT_ARGS": ""}):
            os.environ.pop("SGLANG_TPU_FUSED_MOE_SC_GATHER", None)
            self._apply(self._args(tp_size=8))
            self.assertEqual(os.environ["LIBTPU_INIT_ARGS"], "")
            self.assertTrue(tpu_envs.SGLANG_TPU_FUSED_MOE_SC_GATHER.get())

    def test_rejections_name_the_missing_piece(self):
        cases = [
            (dict(enable_prefill_cp=False), {}, "requires --enable-prefill-cp"),
            (dict(cp_strategy="interleave"), {}, "requires --cp-strategy zigzag"),
            (
                dict(architectures=("Qwen3VLMoeForConditionalGeneration",)),
                {},
                "supports Qwen3MoeForCausalLM and GptOssForCausalLM",
            ),
            (
                dict(attention_backend="pallas_tpu_rpa_v3"),
                {},
                "requires --attention-backend pallas_tpu_rpa_batched",
            ),
            (
                {},
                {"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"},
                "unset SGLANG_TPU_USE_SEQ_ALONG_LANE_KV",
            ),
            (
                dict(architectures=("GptOssForCausalLM",), kv_cache_dtype="bfloat16"),
                {},
                "bf16 KV cache fails in warmup for gpt-oss",
            ),
            (dict(speculative_algorithm="EAGLE3"), {}, "speculative decoding"),
            (dict(attn_dp_size=8), {}, "DP attention"),
            (dict(moe_dp_size=2, ep_size=4), {}, "requires --moe-dp-size 8"),
            (dict(enable_torch_compile=False), {}, "requires --enable-torch-compile"),
            (dict(tpu_compile_tracer="direct"), {}, "requires --tpu-compile-tracer"),
            (dict(sampling_backend="tpu"), {}, "requires --sampling-backend pytorch"),
            (
                {},
                {"SGLANG_TPU_ENABLE_PROMPT_LOGPROB": "1"},
                r"input \(prompt\) logprobs",
            ),
        ]
        for overrides, env, message in cases:
            with self.subTest(message=message), patch.dict(os.environ, env):
                with self.assertRaisesRegex(NotImplementedError, message):
                    self._apply_cp(**overrides)

    def test_moe_dp_one_is_admitted(self):
        """--moe-dp-size 1 shards the experts over all ranks."""
        self._apply_cp(attn_cp_size=4, moe_dp_size=1, ep_size=8)

    def test_gpt_oss_bf16_kv_runs_at_cp_two(self):
        """The bf16 refusal covers only the CP sizes that fail."""
        self._apply_cp(
            architectures=("GptOssForCausalLM",),
            kv_cache_dtype="bfloat16",
            tp_size=2,
            attn_cp_size=2,
            moe_dp_size=2,
        )


class TestPrefillContextParallelRingValidation(CustomTestCase):
    """SGLANG_TPU_PCP_MODE=ring: prefill CP over a page-striped KV cache, with
    decode on the DCP path over the attention-CP group (--dcp-size ==
    --attn-cp-size, any attention TP)."""

    _args = TestTpuPlatformServerDefaults._args
    _apply = TestTpuPlatformServerDefaults._apply
    _resolved = TestTpuPlatformServerDefaults._resolved

    def _apply_ring(
        self,
        architectures=("Qwen3MoeForCausalLM",),
        env=None,
        apply=None,
        **overrides,
    ):
        fields = dict(
            tp_size=8,
            attn_cp_size=8,
            enable_prefill_cp=True,
            cp_strategy="zigzag",
            moe_dp_size=8,
            enable_torch_compile=True,
            tpu_compile_tracer="dynamo",
            model_path="model",
            trust_remote_code=False,
            revision=None,
            dcp_comm_backend="ag_rs",
            dcp_replicate_q_proj=False,
            chunked_prefill_size=None,
            enable_mixed_chunk=False,
            nnodes=1,
        )
        fields.update(overrides)
        args = self._args(**fields)
        hf_config = SimpleNamespace(architectures=list(architectures))
        environment = {"SGLANG_TPU_PCP_MODE": "ring", "LIBTPU_INIT_ARGS": ""}
        environment.update(env or {})
        with (
            patch.dict(os.environ, environment),
            patch(
                "sglang.srt.hf_transformers.config.get_config",
                return_value=hf_config,
            ),
        ):
            (apply or self._apply)(args)
        return args

    def test_sets_dcp_size_and_keeps_the_fp8_kv_default(self):
        """The KV cache is striped like DCP's, so an unset --dcp-size becomes
        the CP size; unlike plain DCP the pool keeps the fp8 default, because
        the chunk K/V are gathered in bf16 and quantized afterwards."""
        args = self._apply_ring()
        self.assertEqual(self._resolved(args, "dcp_size"), 8)
        self.assertEqual(
            self._resolved(args, "attention_backend"), "pallas_tpu_rpa_batched"
        )
        self.assertEqual(self._resolved(args, "kv_cache_dtype"), "fp8_e4m3")
        self.assertEqual(self._resolved(args, "sampling_backend"), "pytorch")

    def test_accepts_an_explicit_matching_dcp_size_and_smaller_groups(self):
        self.assertEqual(self._resolved(self._apply_ring(dcp_size=8), "dcp_size"), 8)
        for cp in (2, 4):
            with self.subTest(cp=cp):
                args = self._apply_ring(tp_size=cp, attn_cp_size=cp, moe_dp_size=cp)
                self.assertEqual(self._resolved(args, "dcp_size"), cp)

    def test_gather_mode_is_untouched_and_still_refuses_dcp(self):
        """Without the env the same flags are today's all-gather PCP: no DCP,
        and DCP together with prefill CP stays refused."""
        for mode in ({}, {"SGLANG_TPU_PCP_MODE": "gather"}):
            with self.subTest(mode=mode):
                env = {"SGLANG_TPU_PCP_MODE": "gather", **mode}
                args = self._apply_ring(env=env)
                self.assertEqual(self._resolved(args, "dcp_size"), 1)
                with self.assertRaisesRegex(ValueError, "except as ring-mode"):
                    self._apply_ring(env=env, dcp_size=8)

    def test_rejections_name_the_missing_piece(self):
        cases = [
            (
                dict(architectures=("GptOssForCausalLM",)),
                {},
                "no attention sink and no sliding window",
            ),
            (
                dict(tp_size=6, attn_cp_size=6, moe_dp_size=6),
                {},
                "power-of-two --attn-cp-size",
            ),
            (dict(nnodes=2), {}, "runs on one host"),
            (dict(enable_mixed_chunk=True), {}, "--enable-mixed-chunk"),
            (dict(dcp_size=4), {}, "requires --dcp-size 8"),
            (dict(dcp_replicate_q_proj=True), {}, "--dcp-replicate-q-proj"),
            (
                {},
                {"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"},
                "token-major fused layout",
            ),
            (dict(speculative_algorithm="EAGLE3"), {}, "speculative decoding"),
            (dict(attn_dp_size=8), {}, "DP attention"),
        ]
        for overrides, env, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(NotImplementedError, message):
                    self._apply_ring(env=env, **overrides)
        # The DCP gate, which ring mode passes through, refuses these.
        for overrides, message in (
            (dict(enable_hierarchical_cache=True), "--enable-hierarchical-cache"),
            (dict(disaggregation_mode="prefill"), "--disaggregation-mode"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self._apply_ring(**overrides)

    def test_ring_without_prefill_cp_is_refused(self):
        with self.assertRaisesRegex(NotImplementedError, "needs prefill context"):
            self._apply_ring(attn_cp_size=1, moe_dp_size=1, enable_prefill_cp=False)

    def test_attention_tp_above_one_is_admitted(self):
        """PCP4 x TP2: the stripe and decode-merge group is the attention-CP
        group, so --dcp-size resolves to the CP size, not the TP size."""
        args = self._apply_ring(tp_size=8, attn_cp_size=4, moe_dp_size=4)
        self.assertEqual(self._resolved(args, "dcp_size"), 4)
        self.assertEqual(self._resolved(args, "kv_cache_dtype"), "fp8_e4m3")
        with self.assertRaisesRegex(NotImplementedError, "requires --dcp-size 4"):
            self._apply_ring(tp_size=8, attn_cp_size=4, moe_dp_size=4, dcp_size=8)

    def test_inherits_the_dcp_chunk_rule(self):
        """Chunks are cut at logical pages of page_size * cp tokens."""
        with self.assertRaisesRegex(ValueError, "--chunked-prefill-size"):
            self._apply_ring(page_size=256, chunked_prefill_size=1024)
        self._apply_ring(page_size=256, chunked_prefill_size=2048)

    def test_dcp_validation_admits_only_the_ring_topology(self):
        """The DCP gate lets prefill CP through in ring mode (dcp == cp); a ring
        config without that topology is refused earlier on the real path."""

        def dcp_args(**overrides):
            fields = dict(tp_size=8, dcp_size=8, attn_cp_size=8, enable_prefill_cp=True)
            fields.update(overrides)
            return TestTpuPlatformDecodeContextParallel._args(None, **fields)

        env = {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1", "SGLANG_TPU_PCP_MODE": "ring"}
        with patch.dict(os.environ, env):
            _validate_decode_context_parallel(dcp_args())
            _validate_decode_context_parallel(dcp_args(dcp_size=4, attn_cp_size=4))
        for overrides, message in (
            (dict(dcp_size=4), "requires --dcp-size 8"),
            (dict(attn_cp_size=4, moe_dp_size=4, dcp_size=8), "requires --dcp-size 4"),
            (dict(enable_prefill_cp=False), "requires --enable-prefill-cp"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(NotImplementedError, message):
                    self._apply_ring(**overrides)
        with patch.dict(os.environ, {**env, "SGLANG_TPU_PCP_MODE": "gather"}):
            with self.assertRaisesRegex(ValueError, "ring-mode"):
                _validate_decode_context_parallel(dcp_args())


class TestDsaValidation(CustomTestCase):
    """apply_server_args_defaults rejects the DSA setups TPU would serve wrongly."""

    _args = TestTpuPlatformServerDefaults._args
    _apply = TestTpuPlatformServerDefaults._apply

    def _apply_dsa(
        self,
        *,
        attention_backend,
        tpu_compile_tracer="dynamo",
        speculative_algorithm=None,
        disaggregation_mode="null",
        index_topk=2048,
        **config_fields,
    ):
        args = self._args(
            attention_backend=attention_backend,
            tpu_compile_tracer=tpu_compile_tracer,
            speculative_algorithm=speculative_algorithm,
            disaggregation_mode=disaggregation_mode,
            model_path="model",
            trust_remote_code=False,
            revision=None,
        )
        hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=index_topk,
            **config_fields,
        )
        with patch(
            "sglang.srt.hf_transformers.config.get_config",
            return_value=hf_config,
        ):
            self._apply(args)

    def test_dsa_needs_the_sparse_backend_and_a_plain_top_k(self):
        """TPU has one DSA backend, and its top-k kernel cannot force the
        init/local positions in. Either mismatch must stop the launch: served
        anyway, the model would attend over a different selection."""
        self._apply_dsa(attention_backend="pallas_tpu_mla_sparse")
        with self.assertRaisesRegex(ValueError, "pallas_tpu_mla_sparse"):
            self._apply_dsa(attention_backend="pallas_tpu_mla")
        for field in ("index_init_tokens", "index_local_tokens"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    self._apply_dsa(
                        attention_backend="pallas_tpu_mla_sparse", **{field: 4}
                    )

    def test_dsa_accepts_the_direct_tracer(self):
        """TpuSplitMLATokenToKVPool implements get_state/set_state, so DSA runs
        under both the dynamo and direct compile tracers."""
        self._apply_dsa(
            attention_backend="pallas_tpu_mla_sparse",
            tpu_compile_tracer="direct",
        )

    def test_mtp_index_share_runs_only_on_the_chain_worker(self):
        """Only the experimental chain worker reuses the MTP draft's DSA top-k
        across its steps. Core's workers would take their GPU paths and a non-DSA
        indexer has no TPU seed: each must stop the launch. A P/D prefill ships
        the seed, so P/D may share."""

        sparse = dict(attention_backend="pallas_tpu_mla_sparse")
        share = dict(speculative_algorithm="NEXTN", index_share_for_mtp_iteration=True)
        self._apply_dsa(**sparse, **share)
        # An EAGLE3 draft is its own model; the target's flag does not reach it.
        self._apply_dsa(
            **sparse, speculative_algorithm="EAGLE3", index_share_for_mtp_iteration=True
        )
        # Either flag routes MTP to the chain worker.
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER"
            ):
                self._apply_dsa(**sparse, **share)
        self._apply_dsa(**sparse, disaggregation_mode="decode", **share)
        with self.assertRaisesRegex(ValueError, "DSA models only"):
            self._apply_dsa(**sparse, index_topk=None, **share)


class TestTpuPlatformDecodeContextParallel(CustomTestCase):
    """Decode context parallel is admitted only for the configuration the TPU
    batched RPA backend implements; every other combination is refused by name."""

    def _args(self, **overrides):
        _require_resolved_dp_layout(overrides)
        defaults = dict(
            attention_backend="pallas_tpu_rpa_batched",
            tp_size=8,
            dcp_size=2,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            attn_cp_size=1,
            enable_prefill_cp=False,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            optimistic_prefill_attempts=0,
            max_queued_requests=None,
            enable_priority_scheduling=False,
            disaggregation_enable_kv_checksum=False,
            enable_hierarchical_cache=False,
            dcp_comm_backend="ag_rs",
            dcp_replicate_q_proj=False,
            enable_torch_compile=True,
            tpu_compile_tracer="dynamo",
            speculative_algorithm=None,
            speculative_eagle_topk=None,
            speculative_use_rejection_sampling=False,
            enable_mixed_chunk=False,
            dtype=None,
            sampling_backend=None,
            disable_cuda_graph=False,
            cuda_graph_config=default_cuda_graph_config(),
            disable_overlap_schedule=False,
            mem_fraction_static=None,
            page_size=256,
            chunked_prefill_size=None,
            kv_cache_dtype="auto",
            use_ray=False,
            hicache_io_backend=None,
            max_total_tokens=None,
            enable_page_major_kv_layout=False,
            enable_unified_memory=False,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _validate(self, args, env=None):
        environment = {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1"}
        environment.update(env or {})
        with patch.dict(os.environ, environment):
            _validate_decode_context_parallel(args)

    def _assert_refused(self, pattern, **overrides):
        with self.assertRaisesRegex(ValueError, pattern):
            self._validate(self._args(**overrides))

    def test_accepts_the_benchmark_configuration(self):
        # pallas_tpu_rpa_batched, tp 8, dcp 2, no DP attention, torch compile on.
        self._validate(self._args())

    def test_accepts_the_host_req_to_token_default_when_unset(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_REQ_TO_TOKEN_ON_HOST", None)
            _validate_decode_context_parallel(self._args())

    def test_dcp_disabled_admits_every_other_flag(self):
        self._validate(
            self._args(
                dcp_size=1,
                attention_backend="pallas_tpu_rpa_v3",
                pp_size=2,
                attn_dp_size=2,
                enable_torch_compile=False,
            )
        )

    def test_refuses_another_attention_backend(self):
        for backend in (
            "pallas_tpu_rpa_v3",
            "pallas_tpu_flash",
            "torch_native",
            "pallas_tpu_mla",
        ):
            with self.subTest(backend=backend):
                self._assert_refused(
                    "(?i)attention[-_ ]backend", attention_backend=backend
                )

    def test_sparse_mla_admits_only_what_its_dcp_path_implements(self):
        """The sparse MLA DCP path stripes the latent cache and gathers the query
        heads itself; a feature that reads the unsharded cache or the heads
        differently must stop the launch instead of attending the wrong keys."""
        sparse = dict(
            attention_backend="pallas_tpu_mla_sparse", kv_cache_dtype="fp8_e4m3"
        )
        self._validate(self._args(**sparse))
        self._validate(self._args(**sparse, dcp_replicate_q_proj=True))
        self._assert_refused(
            "(?i)kv[-_ ]cache[-_ ]dtype", **{**sparse, "kv_cache_dtype": "bfloat16"}
        )
        self._assert_refused("(?i)mixed[-_ ]chunk", **sparse, enable_mixed_chunk=True)
        for flag in (
            "SGLANG_TPU_GLM_FLASH_MEGAKERNEL",
            "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT",
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, flag):
                self._validate(self._args(**sparse), env={flag: "1"})

    def test_sharded_dsa_index_validation(self):
        """SGLANG_TPU_DCP_SHARDED_INDEX admits both plain and pooled (kpool)
        indexers including SGLANG_TPU_DSA_KPOOL_RAW_RING."""
        sparse = dict(
            attention_backend="pallas_tpu_mla_sparse", kv_cache_dtype="fp8_e4m3"
        )
        on = {"SGLANG_TPU_DCP_SHARDED_INDEX": "1"}
        self._validate(self._args(**sparse), env=on)
        self._validate(
            self._args(**sparse, chunked_prefill_size=4096),
            env={**on, "SGLANG_TPU_DSA_KPOOL_RAW_RING": "1"},
        )

    def test_refuses_a_tp_size_the_dcp_group_does_not_divide(self):
        self._assert_refused(
            "(?i)tp[-_ ]size|tensor[-_ ]parallel", tp_size=6, dcp_size=4
        )

    def test_refuses_pipeline_parallelism(self):
        self._assert_refused("(?i)pp[-_ ]size|pipeline", pp_size=2)

    def test_refuses_speculative_decoding(self):
        self._assert_refused("(?i)specul", speculative_algorithm="EAGLE3")

    def test_dflash_runs_under_sparse_mla_dcp_only_when_opted_in(self):
        """SGLANG_TPU_DCP_SPEC_VERIFY admits DFLASH on the sparse MLA backend,
        whose DCP forward runs target verify. Batched RPA has no DCP verify,
        other algorithms draft over a pool the draft backend does not model,
        and the core spec worker is not the one validated here."""
        sparse = dict(
            attention_backend="pallas_tpu_mla_sparse",
            kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="DFLASH",
        )
        opt_in = {"SGLANG_TPU_DCP_SPEC_VERIFY": "1"}
        with tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
            self._validate(self._args(**sparse), env=opt_in)
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_DCP_SPEC_VERIFY"):
                self._validate(self._args(**sparse))
            for overrides in (
                dict(attention_backend="pallas_tpu_rpa_batched"),
                dict(speculative_algorithm="EAGLE3"),
            ):
                with (
                    self.subTest(**overrides),
                    self.assertRaisesRegex(ValueError, "(?i)specul"),
                ):
                    self._validate(self._args(**{**sparse, **overrides}), env=opt_in)
        with (
            tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            tpu_envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
            self.assertRaisesRegex(ValueError, "experimental spec worker"),
        ):
            self._validate(self._args(**sparse), env=opt_in)

    def test_accepts_a_bf16_or_fp8_kv_cache_and_refuses_the_rest(self):
        # The batched kernel dequantizes an fp8 cache on read under DCP as it
        # does without it; mxint8 has no DCP path.
        for dtype in ("auto", "bfloat16", "bf16", "fp8", "fp8_e4m3", "fp8_e5m2"):
            with self.subTest(kv_cache_dtype=dtype):
                self._validate(self._args(kv_cache_dtype=dtype))
        self._assert_refused("(?i)kv[-_ ]cache[-_ ]dtype", kv_cache_dtype="mxint8")

    def test_refuses_dp_attention(self):
        self._assert_refused("(?i)dp[-_ ]attention", attn_dp_size=2)

    def test_refuses_prefill_context_parallelism(self):
        self._assert_refused(
            "(?i)attn[-_ ]cp[-_ ]size|context[-_ ]parallel", attn_cp_size=2
        )
        self._assert_refused("(?i)prefill[-_ ]cp", enable_prefill_cp=True)

    def test_refuses_pd_disaggregation(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self._assert_refused("(?i)disaggregation", disaggregation_mode=mode)

    def test_refuses_hierarchical_cache(self):
        self._assert_refused("(?i)hierarchical", enable_hierarchical_cache=True)

    def test_refuses_another_dcp_communication_backend(self):
        for backend in ("a2a", "fi_a2a"):
            with self.subTest(backend=backend):
                self._assert_refused("(?i)dcp[-_ ]comm", dcp_comm_backend=backend)

    def test_accepts_a_replicated_q_projection(self):
        # GQA layers project the group's query heads directly and skip the
        # per-layer head gather.
        self._validate(self._args(dcp_replicate_q_proj=True))

    def test_refuses_eager_mode(self):
        self._assert_refused("(?i)torch[-_ ]compile", enable_torch_compile=False)

    def test_direct_tracer_admitted_only_for_sparse_mla(self):
        self._assert_refused(
            "(?i)tpu[-_ ]compile[-_ ]tracer", tpu_compile_tracer="direct"
        )
        self._validate(
            self._args(
                attention_backend="pallas_tpu_mla_sparse",
                kv_cache_dtype="fp8_e4m3",
                tpu_compile_tracer="direct",
            )
        )

    def test_refuses_a_device_resident_req_to_token(self):
        with self.assertRaisesRegex(ValueError, "SGLANG_TPU_REQ_TO_TOKEN_ON_HOST"):
            self._validate(self._args(), env={"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "0"})

    def test_accepts_the_seq_along_lane_kv_layout(self):
        # Every DCP KV write happens inside the kernel, which handles both
        # cache layouts (SEQ_ALONG_LANE fetches the page a chunk shares with
        # its cached prefix so its whole-page write carries the head back).
        self._validate(self._args(), env={"SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"})

    def test_refuses_a_chunk_below_one_dcp_page(self):
        # A DCP page holds page_size * dcp_size tokens and prefill chunks end on
        # page boundaries, so a smaller chunk would leave every request waiting.
        self._assert_refused(
            "(?i)chunked[-_ ]prefill",
            dcp_size=2,
            page_size=256,
            chunked_prefill_size=511,
        )
        for chunk in (512, -1, None):
            with self.subTest(chunked_prefill_size=chunk):
                self._validate(
                    self._args(dcp_size=2, page_size=256, chunked_prefill_size=chunk)
                )
        # An unset chunk resolves to 4096 tokens after this check runs.
        self._assert_refused(
            "(?i)chunked[-_ ]prefill",
            dcp_size=2,
            page_size=4096,
            chunked_prefill_size=None,
        )

    def test_accepts_up_to_eight_dcp_ranks(self):
        for dcp_size in (2, 4, 8):
            with self.subTest(dcp_size=dcp_size):
                self._validate(self._args(dcp_size=dcp_size, chunked_prefill_size=4096))
        self._assert_refused(
            "(?i)decode-context-parallel-size", dcp_size=16, tp_size=16
        )

    def test_chunk_check_uses_the_resolved_page_size(self):
        # An unset page resolves to the batched kernel's 256-token floor first.
        args = self._args(dcp_size=8, page_size=None, chunked_prefill_size=1024)
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch.dict(os.environ, {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1"}),
        ):
            with self.assertRaisesRegex(ValueError, r"256 x 8 = 2048"):
                TpuSRTPlatform().apply_server_args_defaults(args)

    def test_unset_backend_resolves_to_batched_rpa(self):
        # The platform default (RPA v3) is refused under DCP, so an unset
        # backend has to resolve to batched RPA and take its page floor.
        from sglang.srt.arg_groups.overrides import resolution_result

        args = self._args(attention_backend=None, page_size=None)
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch.dict(os.environ, {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1"}),
        ):
            TpuSRTPlatform().apply_server_args_defaults(args)
        self.assertEqual(
            resolution_result(args, "attention_backend"), "pallas_tpu_rpa_batched"
        )
        self.assertEqual(resolution_result(args, "page_size"), 256)

    def test_unset_kv_dtype_resolves_to_bf16(self):
        # The RPA backends' fp8 default is refused under DCP.
        from sglang.srt.arg_groups.overrides import resolution_result

        args = self._args()
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch.dict(os.environ, {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1"}),
        ):
            TpuSRTPlatform().apply_server_args_defaults(args)
        self.assertEqual(resolution_result(args, "kv_cache_dtype"), "bfloat16")

    def test_platform_defaults_run_the_validator(self):
        # The gate has to be wired into apply_server_args_defaults, or a bad
        # configuration reaches the model runner.
        platform = TpuSRTPlatform()
        args = self._args(attn_dp_size=2, enable_dp_lm_head=True)
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch.dict(os.environ, {"SGLANG_TPU_REQ_TO_TOKEN_ON_HOST": "1"}),
        ):
            with self.assertRaisesRegex(ValueError, "(?i)dp[-_ ]attention"):
                platform.apply_server_args_defaults(args)


class TestTpuPlatformFactoryMethods(CustomTestCase):
    """Factory methods return the expected classes."""

    def setUp(self):
        self.platform = TpuSRTPlatform()

    def test_graph_runner_cls(self):
        cls = self.platform.get_graph_runner_cls()
        self.assertEqual(cls.__name__, "TpuGraphRunner")

    def test_paged_allocator_cls(self):
        cls = self.platform.get_paged_allocator_cls()
        self.assertEqual(cls.__name__, "TpuPagedTokenToKVPoolAllocator")

    def test_mha_kv_pool_cls(self):
        # get_mha_kv_pool_cls reads the exec bag; publish the backend.
        with get_context().override_server_args(attention_backend="torch_native"):
            cls = self.platform.get_mha_kv_pool_cls()
        self.assertEqual(cls.__name__, "MHATokenToKVPool")

        with get_context().override_server_args(attention_backend="pallas_tpu_rpa_v3"):
            cls = self.platform.get_mha_kv_pool_cls()
        self.assertEqual(cls.__name__, "TpuFusedMHATokenToKVPool")

    def test_dsa_pool_is_the_split_pool(self):
        """Under DCP with sharded index (default), index_dcp_size is 1; when
        replicated (SGLANG_TPU_DCP_SHARDED_INDEX=0), the index-key buffers span
        dcp slots per latent slot."""
        from sglang_tpu.kv_pool import (
            TpuDcpSplitMLATokenToKVPool,
            TpuSplitMLATokenToKVPool,
        )

        cases = ((1, TpuSplitMLATokenToKVPool), (8, TpuDcpSplitMLATokenToKVPool))
        for dcp, want in cases:
            with self.subTest(dcp=dcp), published_topology(tp_size=8, dcp_size=dcp):
                cls = self.platform.get_dsa_kv_pool_cls()
                self.assertIs(cls, want)
                self.assertEqual(cls.index_dcp_size(), 1)
                with tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(False):
                    self.assertEqual(cls.index_dcp_size(), dcp)

    def test_sharded_dcp_index_counts_index_bytes_once(self):
        """SGLANG_TPU_DCP_SHARDED_INDEX stripes the index keys with the
        latents: a local token's index record is counted once, not dcp times
        (Kimi-K3.1 at DCP8: 512 + 128 + 256 bytes per layer, not 640 + 8 * 256)."""
        from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool

        def per_layer_bytes(cls):
            return cls.bytes_per_token(
                index_head_dim=128,
                index_key_layers=[True],
                index_kpool=1,
                index_dcp=cls.index_dcp_size(),
            )

        with published_topology(tp_size=8, dcp_size=8):
            cls = self.platform.get_dsa_kv_pool_cls()
            self.assertIs(cls, TpuDcpSplitMLATokenToKVPool)
            with tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(False):
                self.assertEqual(cls.index_dcp_size(), 8)
                self.assertEqual(per_layer_bytes(cls), 640 + 8 * 256)
            with tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(True):
                self.assertEqual(cls.index_dcp_size(), 1)
                self.assertEqual(per_layer_bytes(cls), 640 + 256)

    def test_hybrid_linear_dsa_leaf_is_the_split_pool(self):
        # get_kv_pool_cls(kind="dsa") is None on TPU; the hybrid-linear leaf
        # must still build the split pool with its index_key_layers.
        from sglang.srt.mem_cache import memory_pool

        class _Stop(Exception):
            pass

        built = {}

        class _SplitPool:
            def __init__(self, **kwargs):
                built.update(kwargs)
                raise _Stop

        platform = SimpleNamespace(
            is_out_of_tree=lambda: False,
            is_tpu=lambda: True,
            get_kv_pool_cls=lambda *, kind: None,
            get_dsa_kv_pool_cls=lambda: _SplitPool,
        )
        with patch.object(memory_pool, "current_platform", platform):
            with self.assertRaises(_Stop):
                memory_pool.HybridLinearKVPool(
                    size=64,
                    dtype=torch.bfloat16,
                    page_size=16,
                    head_num=1,
                    head_dim=576,
                    full_attention_layer_ids=[1, 3],
                    device="cpu",
                    mamba_pool=None,
                    use_mla=True,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    use_dsa=True,
                    index_head_dim=128,
                    kv_cache_dim=576,
                    skip_topk_layers=[False, True],
                )
        self.assertEqual(built["index_key_layers"], [True, False])
        self.assertEqual(built["layer_num"], 2)

    def test_draft_backends_run_their_target_backend_per_step(self):
        from sglang.srt.layers.attention import attention_registry as registry
        from sglang_tpu.attention_pallas_mla import TpuPallasMlaAttnBackend
        from sglang_tpu.attention_pallas_mla_sparse import (
            TpuPallasSparseMlaAttnBackend,
        )
        from sglang_tpu.attention_pallas_rpa_batched import (
            TpuPallasRpaBatchedAttnBackend,
        )
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
        from sglang_tpu.tpu_platform import _register_attention_backends

        expected = {
            "pallas_tpu_rpa_v3": TpuPallasRpaV3AttnBackend,
            "pallas_tpu_rpa_batched": TpuPallasRpaBatchedAttnBackend,
            "pallas_tpu_mla": TpuPallasMlaAttnBackend,
            "pallas_tpu_mla_sparse": TpuPallasSparseMlaAttnBackend,
        }
        with (
            patch.dict(registry.ATTENTION_BACKENDS),
            patch.dict(registry.DRAFT_ATTENTION_BACKENDS, clear=True),
        ):
            _register_attention_backends()
            self.assertEqual(set(registry.DRAFT_ATTENTION_BACKENDS), set(expected))
            for name, attn_backend_cls in expected.items():
                with self.subTest(backend=name):
                    # The draft extend builds the target backend of the same name.
                    self.assertIn(name, registry.ATTENTION_BACKENDS)
                    with patch.object(
                        attn_backend_cls, "__init__", return_value=None
                    ) as init:
                        container = registry.DRAFT_ATTENTION_BACKENDS[name](
                            "runner", 1, 4
                        )
                    self.assertEqual(len(container.attn_backends), 3)
                    self.assertTrue(
                        all(
                            type(c) is attn_backend_cls for c in container.attn_backends
                        )
                    )
                    self.assertEqual(
                        [c.kwargs["speculative_step_id"] for c in init.call_args_list],
                        [0, 1, 2],
                    )

    def test_piecewise_backend_raises(self):
        with self.assertRaises(NotImplementedError):
            self.platform.get_piecewise_backend_cls()


def _built_bytes_per_token(pool_cls, *, num_kv_heads, head_dim, v_head_dim, dtype):
    """Per-token, per-layer bytes of a pool actually built on the CPU."""
    page_size = 16
    pool = pool_cls(
        size=4 * page_size,
        page_size=page_size,
        dtype=dtype,
        head_num=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    buf = pool.kv_buffer[0]
    return buf.numel() * buf.element_size() // (pool.num_blocks * page_size)


class TestTpuKvPoolBytesPerToken(CustomTestCase):
    """The KV budget is spent before any pool exists, so each pool's
    ``kv_bytes_per_token_per_layer`` must track its ``_create_buffers``."""

    def _check(self, pool_cls, expected, **shape):
        dtype = shape.pop("dtype")
        per_token = pool_cls.kv_bytes_per_token_per_layer(**shape, store_dtype=dtype)
        self.assertEqual(per_token, expected)
        self.assertEqual(
            per_token, _built_bytes_per_token(pool_cls, **shape, dtype=dtype)
        )

    def test_head_dim_64_is_priced_at_the_padded_width(self):
        """Bug regression: sizing priced heads * (head_dim + v_head_dim) while the
        fused pool pads head_dim 64 to 128, so the pool was twice its budget."""
        self._check(
            TpuFusedMHATokenToKVPool,
            8 * 2 * 128 * 2,
            num_kv_heads=8,
            head_dim=64,
            v_head_dim=64,
            dtype=torch.bfloat16,
        )

    def test_fp8_rounds_the_head_axis_up_to_the_lane_packing(self):
        """fp8 packs 4 per 32-bit lane, so one KV head's K/V axis rounds 2 up to 4
        on top of the head_dim padding."""
        for heads in (1, 2):
            self._check(
                TpuFusedMHATokenToKVPool,
                4 * 128,
                num_kv_heads=heads,
                head_dim=64,
                v_head_dim=64,
                dtype=torch.float8_e4m3fn,
            )

    def test_v_is_stored_at_the_padded_qk_width(self):
        """The fused pool stores V in a slot of the padded qk width, so the
        footprint is flat in v_head_dim, unlike head_dim + v_head_dim."""
        for v_head_dim in (192, 128):
            self._check(
                TpuFusedMHATokenToKVPool,
                8 * 256 * 2,
                num_kv_heads=4,
                head_dim=192,
                v_head_dim=v_head_dim,
                dtype=torch.bfloat16,
            )

    def test_platform_prices_only_the_padding_pools(self):
        """A pool without padding reports None, so sizing keeps the generic formula."""
        platform = TpuSRTPlatform()
        shape = dict(
            num_kv_heads=8, head_dim=64, v_head_dim=64, kv_cache_dtype=torch.bfloat16
        )
        with get_context().override_server_args(attention_backend="torch_native"):
            self.assertIsNone(platform.get_mha_kv_bytes_per_token(**shape))
        with get_context().override_server_args(attention_backend="pallas_tpu_rpa_v3"):
            self.assertEqual(platform.get_mha_kv_bytes_per_token(**shape), 4096)


class TestWeightSyncBudget(CustomTestCase):
    def test_defaults_to_the_platform_bounds(self):
        budget = WeightSyncBudget(lambda: None)
        self.assertEqual(budget.max_bytes, LOAD_WEIGHT_SYNC_BYTES)
        self.assertEqual(budget.max_tensors, LOAD_WEIGHT_SYNC_TENSORS)

    def test_syncs_when_either_bound_is_reached(self):
        syncs = []
        budget = WeightSyncBudget(
            lambda: syncs.append(None), max_bytes=10, max_tensors=3
        )
        for nbytes, expected in ((9, 0), (1, 1), (1, 1), (1, 1), (1, 2)):
            budget.add(nbytes)
            self.assertEqual(len(syncs), expected)

    def test_flush_syncs_only_pending_copies(self):
        syncs = []
        budget = WeightSyncBudget(
            lambda: syncs.append(None), max_bytes=10, max_tensors=3
        )
        budget.flush()
        self.assertEqual(len(syncs), 0)
        budget.add(0)
        budget.flush()
        budget.flush()
        self.assertEqual(len(syncs), 1)


if __name__ == "__main__":
    unittest.main()
