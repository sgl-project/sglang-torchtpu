# SPDX-License-Identifier: Apache-2.0
"""Unit tests for freeing dead BF16 lm_head.weight when TpuFp8LmHeadMethod is active."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang_tpu.fp8_lm_head import TpuFp8LmHeadMethod
from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration


def _make_dummy_model(*, tie_word_embeddings: bool = False, share_storage: bool = False):
    model = object.__new__(MuseSparkForConditionalGeneration)
    nn.Module.__init__(model)
    model.text_config = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
    model.capture_aux_hidden_states = False
    model.logits_processor = SimpleNamespace(rl_on_policy_target=None)

    embed = nn.Module()
    embed.weight = nn.Parameter(torch.randn(16, 128, dtype=torch.bfloat16), requires_grad=False)
    model.model = SimpleNamespace(embed_tokens=embed)

    lm_head = nn.Module()
    if share_storage:
        lm_head.weight = embed.weight
    else:
        lm_head.weight = nn.Parameter(torch.randn(16, 128, dtype=torch.bfloat16), requires_grad=False)
    lm_head.quant_method = TpuFp8LmHeadMethod(lm_head, use_zsp_kernel=True, tn=512)
    model.lm_head = lm_head
    return model


class TestMuseLmHeadBf16Free(unittest.TestCase):
    def test_releases_bf16_lm_head_weight_and_preserves_fp8_buffers(self):
        m = _make_dummy_model()
        orig_bytes = m.lm_head.weight.numel() * m.lm_head.weight.element_size()
        orig_w8k = m.lm_head.fp8_w8k.clone()
        orig_scale = m.lm_head.fp8_scale.clone()

        with mock.patch("sglang.srt.runtime_context.get_spec", return_value=SimpleNamespace(speculative_algorithm=None)):
            freed = m._release_fp8_lm_head_bf16_weight()

        self.assertEqual(freed, orig_bytes)
        self.assertEqual(tuple(m.lm_head.weight.shape), (0, 128))
        self.assertEqual(m.lm_head.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(m.lm_head.fp8_w8k, orig_w8k))
        self.assertTrue(torch.equal(m.lm_head.fp8_scale, orig_scale))
        self.assertEqual(m.model.embed_tokens.weight.untyped_storage().size(), 16 * 128 * 2)

        # Idempotent on second call.
        self.assertEqual(m._release_fp8_lm_head_bf16_weight(), 0)

    def test_skips_when_tied_shared_aux_spec_or_unquantized(self):
        # 1. tie_word_embeddings=True
        m_tied = _make_dummy_model(tie_word_embeddings=True, share_storage=True)
        self.assertEqual(m_tied._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_tied.lm_head.weight.shape), (16, 128))

        # 2. Shared storage even if tie_word_embeddings=False
        m_shared = _make_dummy_model(tie_word_embeddings=False, share_storage=True)
        self.assertEqual(m_shared._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_shared.lm_head.weight.shape), (16, 128))

        # 3. capture_aux_hidden_states=True
        m_aux = _make_dummy_model()
        m_aux.capture_aux_hidden_states = True
        self.assertEqual(m_aux._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_aux.lm_head.weight.shape), (16, 128))

        # 4. Active speculative decoding (e.g. DFLASH)
        m_spec = _make_dummy_model()
        with mock.patch("sglang.srt.runtime_context.get_spec", return_value=SimpleNamespace(speculative_algorithm="DFLASH")):
            self.assertEqual(m_spec._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_spec.lm_head.weight.shape), (16, 128))

        # 5. Missing TpuFp8LmHeadMethod
        m_noq = _make_dummy_model()
        m_noq.lm_head.quant_method = None
        self.assertEqual(m_noq._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_noq.lm_head.weight.shape), (16, 128))

        # 6. LoRA config (before wrap_lora runs in ModelRunner.initialize)
        for lora_kw in (
            dict(enable_lora=True, lora_paths=None),
            dict(enable_lora=False, lora_paths=["/tmp/lora"]),
        ):
            m_lora = _make_dummy_model()
            with mock.patch("sglang.srt.runtime_context.get_lora", return_value=SimpleNamespace(**lora_kw)):
                self.assertEqual(m_lora._release_fp8_lm_head_bf16_weight(), 0)
            self.assertEqual(tuple(m_lora.lm_head.weight.shape), (16, 128))

        # 7. --enable-return-aux-hidden-states startup config (before init_attention_backends)
        m_aux_feat = _make_dummy_model()
        with mock.patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(features=SimpleNamespace(aux_hidden_state_capture="dflash")),
        ):
            self.assertEqual(m_aux_feat._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_aux_feat.lm_head.weight.shape), (16, 128))

        # 8. rl_on_policy_target set on logits_processor
        m_rl = _make_dummy_model()
        m_rl.logits_processor.rl_on_policy_target = "cpu"
        self.assertEqual(m_rl._release_fp8_lm_head_bf16_weight(), 0)
        self.assertEqual(tuple(m_rl.lm_head.weight.shape), (16, 128))

    def test_precompile_kernels_after_loading_and_logits_processor_dispatch(self):
        from sglang.srt.layers.logits_processor import (
            LogitsProcessor,
            should_apply_lm_head_quant_method,
        )

        # End-to-end precompile_kernels_after_loading(): releases when eligible, preserves for LoRA/aux.
        for lora_en, aux_cap, exp_rows in (
            (False, None, 0),
            (True, None, 16),
            (False, "dflash", 16),
        ):
            m = _make_dummy_model()
            m.text_config = SimpleNamespace(
                tie_word_embeddings=False,
                hidden_size=128,
                intermediate_size=256,
                vocab_size=16,
                sliding_window=2048,
            )
            m.model.start_layer = 0
            m.model.end_layer = 0
            m.model.layers = []
            m._megakernel_enabled = False
            m._megakernel = None
            m.model.prefill_kernels = None
            m._prewarm_step_c_kn_lm_head_ops = lambda: None
            m._log_decode_batch_cap_status = lambda: None

            from sglang_tpu.envs import envs as tpu_envs
            from sglang_tpu.models import muse_spark as ms_mod

            with (
                mock.patch.object(ms_mod, "get_disagg", return_value=SimpleNamespace(disaggregation_mode="null")),
                mock.patch("sglang.srt.runtime_context.get_lora", return_value=SimpleNamespace(enable_lora=lora_en, lora_paths=None)),
                mock.patch("sglang.srt.runtime_context.get_exec", return_value=SimpleNamespace(features=SimpleNamespace(aux_hidden_state_capture=aux_cap))),
                mock.patch("sglang.srt.runtime_context.get_spec", return_value=SimpleNamespace(speculative_algorithm=None)),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED, "get", return_value=False),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES, "get", return_value=False),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES, "get", return_value=False),
                mock.patch.object(
                    ms_mod,
                    "_env_get",
                    side_effect=lambda k, d=None: True if k == "SGLANG_TPU_MUSE_FP8_LM_HEAD" else d,
                ),
            ):
                m.precompile_kernels_after_loading()
            self.assertEqual(tuple(m.lm_head.weight.shape), (exp_rows, 128))

            if exp_rows == 0:
                self.assertTrue(should_apply_lm_head_quant_method(m.lm_head, m.lm_head.quant_method))
                lp = object.__new__(LogitsProcessor)
                nn.Module.__init__(lp)
                hidden = torch.randn(2, 128, dtype=torch.bfloat16)
                fake_logits = torch.ones((2, 16), dtype=torch.bfloat16)
                with mock.patch.object(m.lm_head.quant_method, "apply", return_value=fake_logits) as apply_mock:
                    out = lp._compute_lm_head_rows(hidden, m.lm_head)
                apply_mock.assert_called_once_with(m.lm_head, hidden, None)
                self.assertTrue(torch.equal(out, fake_logits))


if __name__ == "__main__":
    unittest.main()
