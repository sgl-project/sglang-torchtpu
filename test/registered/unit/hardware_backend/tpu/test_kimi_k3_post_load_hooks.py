# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Kimi-K3 TPU post-load bindings and vision hooks."""

import unittest
from functools import cached_property
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.environ import envs
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.models.kimi_k3 import (
    KimiK3DeltaAttention,
    KimiK3MLAAttention,
    KimiK3MoE,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.kimi_k3_vision import (
    configure_k3_vl_model,
    stage_k3_image_features_to_host,
)
from sglang_tpu.kimi_k3.post_load import bind_tpu_post_load

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubMoE(KimiK3MoE):
    """Minimal KimiK3MoE subclass to verify which cached properties are warmed."""

    def __init__(self):
        self.evaluated = []

    @cached_property
    def _eligible_for_fused_front(self):
        self.evaluated.append("_eligible_for_fused_front")
        return False

    @cached_property
    def _ep_front_eligible(self):
        self.evaluated.append("_ep_front_eligible")
        return False

    @cached_property
    def _routed_needs_reduce(self):
        self.evaluated.append("_routed_needs_reduce")
        return False

    @cached_property
    def _cuda_only_property(self):
        self.evaluated.append("_cuda_only_property")
        return True


class TestKimiK3TpuPostLoadAndHooks(CustomTestCase):
    def test_bind_tpu_post_load_binds_kda_mla_and_warms_moe_properties(self):
        kda_full = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
        kda_full.use_full_rank_gate = True
        kda_full.attn = SimpleNamespace(fused_qkvg=False)

        kda_low = KimiK3DeltaAttention.__new__(KimiK3DeltaAttention)
        kda_low.use_full_rank_gate = False
        kda_low.attn = SimpleNamespace(fused_qkvg=False)

        kv_b_proj = object()
        mla = KimiK3MLAAttention.__new__(KimiK3MLAAttention)
        mla._kimi_split_gguf_kv_b = False
        mla.kv_b_proj = kv_b_proj
        mla.attn_mha = SimpleNamespace(kv_b_proj=None)

        mla_gguf = KimiK3MLAAttention.__new__(KimiK3MLAAttention)
        mla_gguf._kimi_split_gguf_kv_b = True
        mla_gguf.kv_b_proj = object()
        mla_gguf.attn_mha = SimpleNamespace(kv_b_proj=None)

        moe = _StubMoE()

        layers = [
            PPMissingLayer(),
            SimpleNamespace(self_attn=kda_full, mlp=moe),
            SimpleNamespace(self_attn=kda_low, mlp=SimpleNamespace()),
            SimpleNamespace(self_attn=mla, mlp=SimpleNamespace()),
            SimpleNamespace(self_attn=mla_gguf, mlp=SimpleNamespace()),
        ]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))

        bind_tpu_post_load(model)

        self.assertTrue(kda_full.attn.fused_qkvg)
        self.assertFalse(kda_low.attn.fused_qkvg)
        self.assertIs(mla.attn_mha.kv_b_proj, kv_b_proj)
        self.assertIsNone(mla_gguf.attn_mha.kv_b_proj)
        self.assertEqual(
            set(moe.evaluated),
            {
                "_eligible_for_fused_front",
                "_ep_front_eligible",
                "_routed_needs_reduce",
            },
        )
        self.assertNotIn("_cuda_only_property", moe.__dict__)

    def test_configure_k3_vl_model_binds_runner(self):
        runner = MagicMock()
        tower = SimpleNamespace(encoder=SimpleNamespace(graph_runners=runner))
        projector = object()
        model = SimpleNamespace(
            vision_tower=tower,
            mm_projector=projector,
            decode_embeds_in_language_model=False,
            text_prefill_in_language_model=False,
            use_data_parallel=True,
        )

        configure_k3_vl_model(None, model)

        self.assertTrue(model.decode_embeds_in_language_model)
        self.assertTrue(model.text_prefill_in_language_model)
        self.assertFalse(model.use_data_parallel)
        runner.bind.assert_called_once_with(tower, projector)

    def test_configure_k3_vl_model_sets_flags_without_runner(self):
        model = SimpleNamespace(
            vision_tower=SimpleNamespace(encoder=SimpleNamespace(graph_runners=None)),
            mm_projector=object(),
        )

        configure_k3_vl_model(None, model)

        self.assertTrue(model.decode_embeds_in_language_model)
        self.assertTrue(model.text_prefill_in_language_model)
        self.assertFalse(model.use_data_parallel)

    def test_stage_k3_image_features_to_host_respects_env(self):
        features = MagicMock()
        model = object()

        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False):
            out = stage_k3_image_features_to_host(features, model)
        features.to.assert_called_once_with("cpu")
        self.assertIs(out, features.to.return_value)

        features.reset_mock()
        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True):
            out = stage_k3_image_features_to_host(features, model)
        features.to.assert_not_called()
        self.assertIs(out, features)

    def test_vision_hook_targets_exist_on_kimi_k3_vl(self):
        from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration
        from sglang_tpu.hooks import HOOKS

        registered = {
            target: fn
            for target, fn, _ in HOOKS
            if fn in (configure_k3_vl_model, stage_k3_image_features_to_host)
        }
        self.assertEqual(
            registered,
            {
                "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.__init__": configure_k3_vl_model,
                "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.get_image_feature": stage_k3_image_features_to_host,
            },
        )
        self.assertTrue(hasattr(KimiK3ForConditionalGeneration, "get_image_feature"))


if __name__ == "__main__":
    unittest.main()
