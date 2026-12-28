"""CPU contracts for TPU routed-experts capture hooks, megakernel rejection,
and per-phase warmup layer-coverage verification."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types
import unittest
from unittest import mock

import torch
from parameterized import parameterized
from torch import nn

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.hash_topk import HashTopK
from sglang.srt.layers.moe.topk import TopK
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import tpu_platform
from sglang_tpu.compilation import decoder_compile_policy
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import glm_flash_megakernel, k3_megakernel
from sglang_tpu.hooks.routed_experts_capture import (
    TPU_MEGAKERNEL_ENVS,
    UNCAPTURED_EXPERT_ID,
    expected_routed_moe_layers,
    is_routed_experts_capture_requested,
    reject_megakernel_with_routed_experts,
    seed_routed_experts_sentinel,
    skip_readback_without_host_cache,
    verify_routed_experts_captured,
)
from sglang_tpu.models import muse_spark


def _fake_fused_moe(layer_id: int) -> FusedMoE:
    module = FusedMoE.__new__(FusedMoE)
    nn.Module.__init__(module)
    module.layer_id = layer_id
    return module


def _fake_topk(layer_id: int, allow_capture: bool = True) -> TopK:
    module = TopK.__new__(TopK)
    nn.Module.__init__(module)
    module.layer_id = layer_id
    module.topk_config = types.SimpleNamespace(
        allow_routed_experts_capture=allow_capture
    )
    return module


def _fake_hash_topk() -> HashTopK:
    module = HashTopK.__new__(HashTopK)
    nn.Module.__init__(module)
    return module


class _MoEBlock(nn.Module):
    def __init__(self, topk: nn.Module | None, experts: nn.Module):
        super().__init__()
        if topk is not None:
            self.topk = topk
        self.experts = experts


def _fake_capturer(num_layers: int, topk_size: int = 2, max_batch: int = 4):
    return types.SimpleNamespace(
        stage_start_layer=0,
        stage_end_layer=num_layers,
        topk_size=topk_size,
        device_cache=types.SimpleNamespace(
            buffer=torch.zeros((max_batch, num_layers, topk_size), dtype=torch.int32)
        ),
    )


class TestRoutedExpertsCaptureHooks(CustomTestCase):
    @parameterized.expand(
        [
            ("io_rank", True, False, "rows"),
            ("pp_stage", False, True, "rows"),
            ("other_rank", False, False, None),
        ]
    )
    def test_readback_only_where_rows_have_a_destination(
        self, _, has_host_cache, is_pipelined, expected
    ):
        capturer = types.SimpleNamespace(
            has_host_cache=has_host_cache, is_pipelined=is_pipelined
        )
        self.assertEqual(
            skip_readback_without_host_cache(
                lambda capturer, **kwargs: "rows", capturer, forward_batch=None
            ),
            expected,
        )


class TestMegakernelRejection(CustomTestCase):
    def _with_megakernel_flags(self, enabled_names: tuple[str, ...]):
        return [
            mock.patch.object(
                getattr(tpu_envs, name), "get", return_value=name in enabled_names
            )
            for name in TPU_MEGAKERNEL_ENVS
        ]

    @parameterized.expand([(name,) for name in TPU_MEGAKERNEL_ENVS])
    def test_reject_each_megakernel_individually(self, env_name):
        patches = self._with_megakernel_flags((env_name,))
        for p in patches:
            p.start()
        try:
            with self.assertRaisesRegex(
                ValueError, f"{env_name}.*--enable-return-routed-experts"
            ):
                reject_megakernel_with_routed_experts()
        finally:
            for p in reversed(patches):
                p.stop()

    def test_reject_multiple_megakernels_and_allow_when_all_off(self):
        patches = self._with_megakernel_flags(TPU_MEGAKERNEL_ENVS[:2])
        for p in patches:
            p.start()
        try:
            with self.assertRaisesRegex(
                ValueError,
                f"{TPU_MEGAKERNEL_ENVS[0]}, {TPU_MEGAKERNEL_ENVS[1]}",
            ):
                reject_megakernel_with_routed_experts()
        finally:
            for p in reversed(patches):
                p.stop()

        off_patches = self._with_megakernel_flags(())
        for p in off_patches:
            p.start()
        try:
            reject_megakernel_with_routed_experts()
        finally:
            for p in reversed(off_patches):
                p.stop()

    @parameterized.expand(
        [
            ("tpu_enabled_rejected", "tpu", True, True, True),
            ("tpu_disabled_allowed", "tpu", False, True, False),
            ("cuda_enabled_allowed", "cuda", True, True, False),
            ("tpu_no_megakernel_allowed", "tpu", True, False, False),
        ]
    )
    def test_server_args_resolution_hook(
        self, _, device, return_routed, mk_enabled, should_raise
    ):
        cfg = types.SimpleNamespace(
            device=device, enable_return_routed_experts=return_routed
        )
        previous = mock.Mock()
        patches = self._with_megakernel_flags(
            ("SGLANG_TPU_MUSE_MEGAKERNEL",) if mk_enabled else ()
        )
        with mock.patch.object(tpu_platform, "_resolving_view", return_value=cfg):
            for p in patches:
                p.start()
            try:
                if should_raise:
                    with self.assertRaisesRegex(
                        ValueError, "SGLANG_TPU_MUSE_MEGAKERNEL"
                    ):
                        tpu_platform._validate_routed_experts_megakernel(
                            object(), previous
                        )
                else:
                    tpu_platform._validate_routed_experts_megakernel(object(), previous)
            finally:
                for p in reversed(patches):
                    p.stop()
        previous.assert_called_once()

    def test_is_routed_experts_capture_requested(self):
        cases = (
            (object(), True, False, True),
            (None, True, True, True),
            (None, True, False, False),
            (None, False, True, False),
        )
        for capturer, exec_published, flag_value, expected in cases:
            ctx = types.SimpleNamespace(
                is_config_namespace_published=lambda name, pub=exec_published: (
                    name == "exec" and pub
                )
            )
            exec_ctx = types.SimpleNamespace(
                features=types.SimpleNamespace(enable_return_routed_experts=flag_value)
            )
            with (
                self.subTest(
                    capturer=capturer is not None,
                    exec_published=exec_published,
                    flag_value=flag_value,
                ),
                mock.patch(
                    "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                    return_value=capturer,
                ),
                mock.patch("sglang.srt.runtime_context.get_context", return_value=ctx),
                mock.patch(
                    "sglang.srt.runtime_context.get_exec", return_value=exec_ctx
                ),
            ):
                self.assertEqual(is_routed_experts_capture_requested(), expected)

    def test_glm_flash_megakernel_hook_rejects_routed_experts(self):
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
        from sglang_tpu.megakernels.glm_flash_megakernel import ops as glm_ops

        model = Glm5NextForConditionalGeneration.__new__(
            Glm5NextForConditionalGeneration
        )
        runner = types.SimpleNamespace(model=model, model_runner=mock.Mock())
        ctx = types.SimpleNamespace(is_config_namespace_published=lambda n: n == "exec")
        exec_ctx = types.SimpleNamespace(
            features=types.SimpleNamespace(enable_return_routed_experts=True)
        )
        with (
            mock.patch.object(glm_ops, "enabled", return_value=True),
            mock.patch.object(
                tpu_envs.SGLANG_TPU_GLM_FLASH_MEGAKERNEL, "get", return_value=True
            ),
            mock.patch("sglang.srt.runtime_context.get_context", return_value=ctx),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=None,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_GLM_FLASH_MEGAKERNEL"):
                glm_flash_megakernel.route_glm_flash_megakernel(None, runner)

    def test_k3_megakernel_hooks_reject_routed_experts(self):
        ctx = types.SimpleNamespace(is_config_namespace_published=lambda n: n == "exec")
        exec_ctx = types.SimpleNamespace(
            features=types.SimpleNamespace(enable_return_routed_experts=False)
        )
        with (
            mock.patch.object(k3_megakernel, "_enabled", return_value=True),
            mock.patch.object(k3_megakernel, "_owns_weights", return_value=True),
            mock.patch.object(
                tpu_envs.SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL,
                "get",
                return_value=True,
            ),
            mock.patch("sglang.srt.runtime_context.get_context", return_value=ctx),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=object(),
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL"
            ):
                k3_megakernel.skip_k3_decoder_layers(
                    lambda *a, **k: None, 2, lambda i, p: None
                )
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL"
            ):
                k3_megakernel.attach_k3_megakernel(None, mock.Mock())

    def test_muse_spark_precompile_rejects_routed_experts(self):
        model = muse_spark.MuseSparkForConditionalGeneration.__new__(
            muse_spark.MuseSparkForConditionalGeneration
        )
        model._megakernel_enabled = True
        ctx = types.SimpleNamespace(is_config_namespace_published=lambda n: n == "exec")
        exec_ctx = types.SimpleNamespace(
            features=types.SimpleNamespace(enable_return_routed_experts=True)
        )
        with (
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL, "get", return_value=True
            ),
            mock.patch("sglang.srt.runtime_context.get_context", return_value=ctx),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=None,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "SGLANG_TPU_MUSE_MEGAKERNEL"):
                model.precompile_kernels_after_loading()


class TestExpectedRoutedMoeLayers(CustomTestCase):
    def test_mixed_model_respects_stage_bounds_hash_topk_and_opt_out(self):
        model = nn.Module()
        # Dense layer 0 (no MoE)
        model.l0 = nn.Linear(2, 2, bias=False)
        # Standard FusedMoE + TopK layer 1 (in stage)
        model.l1 = _MoEBlock(_fake_topk(1, True), _fake_fused_moe(1))
        # Custom TPU MoE with FusedMoE only (no TopK, like Muse Spark / Inkling2)
        model.l2 = _MoEBlock(None, _fake_fused_moe(2))
        # HashTopK MoE layer 3 (must be excluded)
        model.l3 = _MoEBlock(_fake_hash_topk(), _fake_fused_moe(3))
        # TopK opted out of capture (no FusedMoE) layer 4 (must be excluded)
        model.l4 = _fake_topk(4, False)
        # Out-of-stage FusedMoE layer 5 (must be excluded when stage_end=5)
        model.l5 = _MoEBlock(_fake_topk(5, True), _fake_fused_moe(5))
        self.assertEqual(expected_routed_moe_layers(model, 1, 5), frozenset({1, 2}))
        self.assertEqual(expected_routed_moe_layers(model, 0, 6), frozenset({1, 2, 5}))

    def test_topk_only_model_is_included_when_allowed(self):
        model = nn.Module()
        model.t1 = _fake_topk(1, True)
        model.t2 = _fake_topk(2, False)
        self.assertEqual(expected_routed_moe_layers(model, 0, 4), frozenset({1}))

    def test_dense_only_model_returns_empty(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        self.assertEqual(expected_routed_moe_layers(model, 0, 2), frozenset())


class TestVerifyRoutedExpertsCaptured(CustomTestCase):
    def _moe_model(self):
        model = nn.Module()
        model.l1 = _MoEBlock(None, _fake_fused_moe(1))
        model.l3 = _MoEBlock(None, _fake_fused_moe(3))
        return model

    def test_passes_with_valid_and_padding_ids_and_resets_to_zero(self):
        model = self._moe_model()
        cap = _fake_capturer(num_layers=4, topk_size=2)
        seed_routed_experts_sentinel(cap)
        self.assertTrue(bool((cap.device_cache.buffer == UNCAPTURED_EXPERT_ID).all()))
        # Layer 1 writes valid expert IDs; layer 3 writes padding sentinel (-1).
        cap.device_cache.buffer[0, 1] = torch.tensor([0, 7], dtype=torch.int32)
        cap.device_cache.buffer[0, 3] = torch.tensor([-1, -1], dtype=torch.int32)

        verify_routed_experts_captured(cap, model=model, phase="extend")
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))

    def test_raises_with_missing_layer_ids_and_resets_to_zero(self):
        model = self._moe_model()
        cap = _fake_capturer(num_layers=4, topk_size=2)
        seed_routed_experts_sentinel(cap)
        # Layer 1 fully written; layer 3 partially uncaptured (-2 in column 1).
        cap.device_cache.buffer[0, 1] = torch.tensor([2, 5], dtype=torch.int32)
        cap.device_cache.buffer[0, 3] = torch.tensor(
            [4, UNCAPTURED_EXPERT_ID], dtype=torch.int32
        )

        with self.assertRaisesRegex(
            RuntimeError, r"phase 'decode'.*missing layers \[3\].*expected 2"
        ):
            verify_routed_experts_captured(cap, model=model, phase="decode")
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))

    def test_dense_model_passes_and_resets_buffer(self):
        model = nn.Sequential(nn.Linear(2, 2))
        cap = _fake_capturer(num_layers=2, topk_size=2)
        seed_routed_experts_sentinel(cap)
        verify_routed_experts_captured(cap, model=model, phase="decode")
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))


class TestScheduleRoutedExpertsPhase(CustomTestCase):
    def _policy(self, model: nn.Module, *, is_draft: bool = False):
        policy = decoder_compile_policy.DecoderTpuCompilePolicy.__new__(
            decoder_compile_policy.DecoderTpuCompilePolicy
        )
        policy.model_runner = types.SimpleNamespace(
            model=model, is_draft_worker=is_draft
        )
        return policy

    def _model(self):
        model = nn.Module()
        model.l1 = _MoEBlock(None, _fake_fused_moe(1))
        return model

    def test_sync_path_catches_decode_only_omission_after_extend_succeeded(self):
        model = self._model()
        policy = self._policy(model)
        policy._warmup_runs = 0
        cap = _fake_capturer(num_layers=2, topk_size=2)

        def run_extend():
            policy._warmup_runs += 1
            cap.device_cache.buffer[0, 1] = torch.tensor([3, 4], dtype=torch.int32)
            return []

        def run_decode():
            policy._warmup_runs += 1
            return []  # forgets to write layer 1

        with mock.patch.object(
            decoder_compile_policy, "get_global_experts_capturer", return_value=cap
        ):
            self.assertEqual(
                policy._schedule_routed_experts_phase("extend", run_extend), []
            )
            with self.assertRaisesRegex(
                RuntimeError, r"phase 'decode'.*missing layers \[1\]"
            ):
                policy._schedule_routed_experts_phase("decode", run_decode)

    def test_empty_phase_without_warmups_skips_verification_and_resets_buffer(self):
        model = self._model()
        policy = self._policy(model)
        policy._warmup_runs = 0
        cap = _fake_capturer(num_layers=2, topk_size=2)

        with mock.patch.object(
            decoder_compile_policy, "get_global_experts_capturer", return_value=cap
        ):
            out = policy._schedule_routed_experts_phase("extend", lambda: [])
        self.assertEqual(out, [])
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))

    def test_async_path_reseeds_and_catches_decode_only_omission(self):
        model = self._model()
        policy = self._policy(model)
        cap = _fake_capturer(num_layers=2, topk_size=2)

        def extend_exec():
            cap.device_cache.buffer[0, 1] = torch.tensor([1, 2], dtype=torch.int32)

        def decode_exec():
            pass  # forgets to write layer 1

        with (
            mock.patch.object(
                decoder_compile_policy, "get_global_experts_capturer", return_value=cap
            ),
            mock.patch.object(
                decoder_compile_policy, "current_warmup_queue", return_value=None
            ),
        ):
            extend_calls = policy._schedule_routed_experts_phase(
                "extend", lambda: [PendingCall(extend_exec)]
            )
            decode_calls = policy._schedule_routed_experts_phase(
                "decode", lambda: [PendingCall(decode_exec)]
            )
            self.assertEqual(len(extend_calls), 3)
            self.assertEqual(len(decode_calls), 3)
            for call in extend_calls:
                call.wait()
            with self.assertRaisesRegex(
                RuntimeError, r"phase 'decode'.*missing layers \[1\]"
            ):
                for call in decode_calls:
                    call.wait()
            self.assertTrue(bool((cap.device_cache.buffer == 0).all()))

    def test_verify_spmd_safe_skips_verification_and_resets_buffer(self):
        model = self._model()
        policy = self._policy(model)
        cap = _fake_capturer(num_layers=2, topk_size=2)
        pending_item = PendingCall(lambda: None)
        queue = types.SimpleNamespace(verify=True)

        with (
            mock.patch.object(
                decoder_compile_policy, "get_global_experts_capturer", return_value=cap
            ),
            mock.patch.object(
                decoder_compile_policy, "current_warmup_queue", return_value=queue
            ),
        ):
            out = policy._schedule_routed_experts_phase(
                "extend", lambda: [pending_item]
            )
        self.assertEqual(out, [pending_item])
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))

    def test_draft_worker_skips_seeding_and_verification(self):
        model = self._model()
        policy = self._policy(model, is_draft=True)
        cap = _fake_capturer(num_layers=2, topk_size=2)
        sentinel_marker = PendingCall(lambda: None)

        with mock.patch.object(
            decoder_compile_policy, "get_global_experts_capturer", return_value=cap
        ):
            out = policy._schedule_routed_experts_phase(
                "decode", lambda: [sentinel_marker]
            )
        self.assertEqual(out, [sentinel_marker])
        self.assertTrue(bool((cap.device_cache.buffer == 0).all()))


if __name__ == "__main__":
    unittest.main()
