# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Kimi-K3 TPU post-load bindings and vision hooks."""

import unittest
from functools import cached_property
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.models.kimi_k3 import (
    KimiK3DeltaAttention,
    KimiK3MLAAttention,
    KimiK3MoE,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.kimi_k3_vision import configure_k3_vl_model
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

        for kda in (kda_full, kda_low):
            kda.qkv_conv1d = SimpleNamespace(weight=torch.ones(4, 1, 3), bias=None)
            kda.A_log = torch.ones(1, 2)
            kda.dt_bias = torch.zeros(2)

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
        model = SimpleNamespace(
            model=SimpleNamespace(layers=layers),
            config=SimpleNamespace(linear_layer_ids=[1, 2]),
        )

        bind_tpu_post_load(model)

        for kda in (kda_full, kda_low):
            self.assertIs(kda.attn.conv_weights, kda.qkv_conv1d.weight)
            self.assertIs(kda.attn.dt_bias, kda.dt_bias)
            self.assertIsNone(kda.attn.bias)
            torch.testing.assert_close(kda.attn.A_log, kda.A_log.flatten())
            self.assertNotEqual(kda.attn.A_log.data_ptr(), kda.A_log.data_ptr())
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

    def test_weight_update_guard_uses_global_kda_config(self):
        for ids in ([], [1]):
            with self.subTest(linear_layer_ids=ids):
                model = SimpleNamespace(
                    model=SimpleNamespace(layers=[PPMissingLayer()]),
                    config=SimpleNamespace(linear_layer_ids=ids),
                    _derived_weight_cache_error=None,
                )
                bind_tpu_post_load(model)
                self.assertEqual(bool(model._derived_weight_cache_error), bool(ids))

    def test_full_rank_gate_dispatch(self):
        hidden = torch.ones(2, 4)
        fused = torch.arange(16).reshape(2, 8)
        kda = SimpleNamespace(
            use_full_rank_gate=True,
            _bfa_w=None,
            _qkvg_order_after=None,
            _static_fp8_qkvg=None,
            b_proj=lambda x: (x, None),
            f_a_proj=lambda x: (x, None),
            f_b_proj=lambda x: (x, None),
            fused_qkvg_proj=lambda x: (fused, None),
            split_sizes=(6, 2),
        )
        for flag in (True, False, None):
            with self.subTest(fused_qkvg=flag):
                kda.attn = SimpleNamespace()
                if flag is not None:
                    kda.attn.fused_qkvg = flag
                qkv, _, _, gate = KimiK3DeltaAttention.forward_qkvbfg_fused(kda, hidden)
                if flag:
                    self.assertIs(qkv, fused)
                else:
                    torch.testing.assert_close(qkv, fused[:, :6])
                torch.testing.assert_close(gate, fused[:, 6:])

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

    def test_vision_hook_only_configures_the_wrapper_at_init(self):
        from sglang_tpu.hooks import HOOKS

        targets = [target for target, fn, _ in HOOKS if fn is configure_k3_vl_model]
        self.assertEqual(
            targets,
            ["sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.__init__"],
        )


if __name__ == "__main__":
    unittest.main()
