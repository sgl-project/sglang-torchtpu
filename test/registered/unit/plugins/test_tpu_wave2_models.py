"""CPU unit tests for Wave 2 TPU model hooks and platform seams.

Covers both Mode A (``TpuSRTPlatform``) and Mode B (``TpuOOTPlatform``) plus
non-TPU (``SRTPlatform``) behavior for:
- ``TpuSRTPlatform.post_load_model`` (VL compile-policy flags, ``Qwen4Exp`` opt-out,
  and Bailing MoE scaling)
- ``TpuSRTPlatform.process_model_after_loading`` (Bailing KDA weight rebinding)
- ``sglang_tpu.hooks.mla_weight_layout`` (``mla_absorbed_weight_layout`` REPLACE
  propagation to ``kimi_linear``, ``kimi_k3``, ``kimi_k25_eagle3``)
- ``sglang_tpu.hooks.gpt_oss`` (``HookRegistry`` BEFORE on ``GptOssModel.__init__``)
- ``sglang_tpu.hooks.kimi_k25_vision`` (``HookRegistry`` REPLACE on
  ``kimi_k25.get_rope_shape``)
- ``TpuMultimodalEmbedPolicy.encode_items`` (per-group staging before ``torch.cat``
  and mixed ``per_image_requests`` + ``full_path_requests`` batches)
- ``sglang_tpu.hooks.encoder.encode_indices_within_patch_budget`` host staging
"""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.models import gpt_oss, kimi_k3, kimi_k25, kimi_k25_eagle3, kimi_linear
from sglang.srt.models.bailing_mm_v3 import BailingMoeV3VLForConditionalGeneration
from sglang.srt.models.bailing_moe_v3 import (
    BailingMoE,
    BailingMoeV3ForCausalLM,
)
from sglang.srt.models.cosmos3 import Cosmos3ForConditionalGeneration
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.kimi_k25 import (
    KimiK25ForConditionalGeneration,
    Learnable2DInterpPosEmbDivided_fixed,
)
from sglang.srt.models.kimi_linear import KimiDeltaAttention
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.plugins.hook_registry import HookRegistry, HookType, _propagate_patch
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks as tpu_hooks
from sglang_tpu import mm_schedule_tpu
from sglang_tpu.hooks import encoder as encoder_hooks
from sglang_tpu.hooks.gpt_oss import set_gpt_oss_tpu_hidden_act
from sglang_tpu.hooks.kimi_k25_vision import (
    _bicubic_pos_embed_interpolate,
    tpu_get_rope_shape,
)
from sglang_tpu.hooks.mla_weight_layout import tpu_mla_absorbed_weight_layout
from sglang_tpu.mm_embed_policy import (
    TpuMultimodalEmbedPolicy,
    stage_mm_embeddings_on_host,
)
from sglang_tpu.mm_embedding import EmbeddingSpan, PaddedEmbedding
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeDeviceTensor(torch.Tensor):
    """CPU-backed tensor subclass that reports a non-CPU device type for host-staging tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):
        return SimpleNamespace(type="privateuseone")

    def to(self, *args, **kwargs):
        if args and args[0] == "cpu":
            return self.as_subclass(torch.Tensor).clone()
        return super().to(*args, **kwargs)

    def reshape(self, *shape):
        return _FakeDeviceTensor(self.as_subclass(torch.Tensor).reshape(*shape))


class TestWave2HookRegistration(CustomTestCase):
    def test_wave2_hooks_are_registered_in_tpu_hooks_list(self):
        entries = {
            (target, hook_type): hook for target, hook, hook_type in tpu_hooks.HOOKS
        }
        self.assertIs(
            entries[
                (
                    "sglang.srt.models.deepseek_common.deepseek_weight_loader."
                    "mla_absorbed_weight_layout",
                    HookType.REPLACE,
                )
            ],
            tpu_mla_absorbed_weight_layout,
        )
        self.assertIs(
            entries[
                (
                    "sglang.srt.models.gpt_oss.GptOssModel.__init__",
                    HookType.BEFORE,
                )
            ],
            set_gpt_oss_tpu_hidden_act,
        )
        self.assertIs(
            entries[
                (
                    "sglang.srt.models.kimi_k25.get_rope_shape",
                    HookType.REPLACE,
                )
            ],
            tpu_get_rope_shape,
        )


class TestTpuPostLoadModel(CustomTestCase):
    def test_vl_compile_flags_default_false_and_enabled_for_mode_a_and_b(self):
        opt_in_classes = (
            Qwen3VLForConditionalGeneration,
            Qwen3VLMoeForConditionalGeneration,
            Cosmos3ForConditionalGeneration,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForConditionalGeneration,
            BailingMoeV3VLForConditionalGeneration,
        )
        for cls in opt_in_classes:
            self.assertFalse(cls.decode_embeds_in_language_model)
        self.assertFalse(
            Qwen4ExpForConditionalGeneration.decode_embeds_in_language_model
        )
        self.assertFalse(
            KimiK25ForConditionalGeneration.decode_embeds_in_language_model
        )
        self.assertFalse(KimiK25ForConditionalGeneration.text_prefill_in_language_model)
        self.assertFalse(KimiK25ForConditionalGeneration.serves_dp_attention)

        for cls in opt_in_classes:
            with self.subTest(cls=cls.__name__):
                non_tpu = object.__new__(cls)
                SRTPlatform().post_load_model(non_tpu)
                self.assertFalse(non_tpu.decode_embeds_in_language_model)

                for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
                    tpu_model = object.__new__(cls)
                    platform_cls().post_load_model(tpu_model)
                    self.assertTrue(tpu_model.decode_embeds_in_language_model)

        # Qwen4Exp subclasses Qwen3VLForConditionalGeneration and explicitly
        # opts out of in-graph decode embedding; post_load_model must keep it False.
        for platform_cls in (SRTPlatform, TpuSRTPlatform, TpuOOTPlatform):
            with self.subTest(
                cls="Qwen4ExpForConditionalGeneration", platform=platform_cls.__name__
            ):
                qwen4_model = object.__new__(Qwen4ExpForConditionalGeneration)
                platform_cls().post_load_model(qwen4_model)
                self.assertFalse(qwen4_model.decode_embeds_in_language_model)

        non_tpu_kimi = object.__new__(KimiK25ForConditionalGeneration)
        SRTPlatform().post_load_model(non_tpu_kimi)
        self.assertFalse(non_tpu_kimi.decode_embeds_in_language_model)
        self.assertFalse(non_tpu_kimi.text_prefill_in_language_model)
        self.assertFalse(non_tpu_kimi.serves_dp_attention)

        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            tpu_kimi = object.__new__(KimiK25ForConditionalGeneration)
            platform_cls().post_load_model(tpu_kimi)
            self.assertTrue(tpu_kimi.decode_embeds_in_language_model)
            self.assertTrue(tpu_kimi.text_prefill_in_language_model)
            self.assertTrue(tpu_kimi.serves_dp_attention)

    def test_bailing_moe_standard_path_scaling_flag(self):
        def make_block(enable_a2a: bool, scaling):
            blk = BailingMoE.__new__(BailingMoE)
            nn.Module.__init__(blk)
            blk._enable_a2a_moe = enable_a2a
            blk.routed_scaling_factor = scaling
            blk._scale_routed_output_on_standard_path = False
            return blk

        wrapper = nn.Module()
        wrapper.standard_scaled = make_block(False, 2.5)
        wrapper.standard_unit = make_block(False, 1.0)
        wrapper.standard_none = make_block(False, None)
        wrapper.a2a_scaled = make_block(True, 2.5)

        SRTPlatform().post_load_model(wrapper)
        self.assertFalse(wrapper.standard_scaled._scale_routed_output_on_standard_path)

        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            wrapper.standard_scaled._scale_routed_output_on_standard_path = False
            platform_cls().post_load_model(wrapper)
            self.assertTrue(
                wrapper.standard_scaled._scale_routed_output_on_standard_path
            )
            self.assertFalse(
                wrapper.standard_unit._scale_routed_output_on_standard_path
            )
            self.assertFalse(
                wrapper.standard_none._scale_routed_output_on_standard_path
            )
            self.assertFalse(wrapper.a2a_scaled._scale_routed_output_on_standard_path)


class TestBailingProcessModelAfterLoading(CustomTestCase):
    def test_bailing_kda_weights_rebound_on_tpu_and_untouched_on_non_tpu(self):
        kda = KimiDeltaAttention.__new__(KimiDeltaAttention)
        nn.Module.__init__(kda)
        kda.qkv_conv1d = SimpleNamespace(
            weight=torch.arange(12, dtype=torch.float32).reshape(3, 1, 4),
            bias=None,
        )
        kda.A_log = torch.tensor([1.0, 2.0])
        kda.dt_bias = torch.tensor([3.0, 4.0])
        stale = object()
        kda.attn = SimpleNamespace(
            conv_weights=stale,
            bias=stale,
            A_log=stale,
            dt_bias=stale,
        )

        other_layer = SimpleNamespace(attention=object())
        kda_layer = SimpleNamespace(attention=kda)
        model = BailingMoeV3ForCausalLM.__new__(BailingMoeV3ForCausalLM)
        nn.Module.__init__(model)
        model.model = SimpleNamespace(layers=[kda_layer, other_layer])

        SRTPlatform().process_model_after_loading(model)
        self.assertIs(kda.attn.conv_weights, stale)
        self.assertIs(kda.attn.A_log, stale)

        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            kda.attn.conv_weights = stale
            kda.attn.bias = stale
            kda.attn.A_log = stale
            kda.attn.dt_bias = stale
            platform_cls().process_model_after_loading(model)
            # Calling twice must stay idempotent.
            platform_cls().process_model_after_loading(model)
            torch.testing.assert_close(
                kda.attn.conv_weights, kda.qkv_conv1d.weight.squeeze(1)
            )
            self.assertIsNone(kda.attn.bias)
            self.assertIs(kda.attn.A_log, kda.A_log)
            self.assertIs(kda.attn.dt_bias, kda.dt_bias)


class TestMlaAbsorbedWeightLayoutHookPropagation(CustomTestCase):
    def test_replace_hook_propagates_to_all_reexported_importers(self):
        orig_loader_fn = deepseek_weight_loader.mla_absorbed_weight_layout
        orig_hooks = HookRegistry._hooks.copy()
        orig_patched = HookRegistry._patched.copy()
        orig_sub = HookRegistry._substituted.copy()
        target = (
            "sglang.srt.models.deepseek_common.deepseek_weight_loader."
            "mla_absorbed_weight_layout"
        )
        wrapped = None
        try:
            HookRegistry.reset()
            HookRegistry.register(
                target, tpu_mla_absorbed_weight_layout, HookType.REPLACE
            )
            HookRegistry.apply_hooks()
            wrapped = deepseek_weight_loader.mla_absorbed_weight_layout

            for mod in (kimi_linear, kimi_k3, kimi_k25_eagle3):
                with self.subTest(module=mod.__name__):
                    self.assertIs(mod.mla_absorbed_weight_layout, wrapped)
                    w_kc = torch.randn(2, 8, 16)
                    w_vc = torch.randn(2, 12, 16)
                    out_kc, out_vc = mod.mla_absorbed_weight_layout(w_kc, w_vc)
                    self.assertIsNone(out_kc._base)
                    self.assertTrue(out_kc.is_contiguous())
                    self.assertIsNone(out_vc._base)
                    self.assertTrue(out_vc.is_contiguous())
                    self.assertEqual(out_vc.shape, (2, 16, 12))
        finally:
            deepseek_weight_loader.mla_absorbed_weight_layout = orig_loader_fn
            if wrapped is not None and wrapped is not orig_loader_fn:
                _propagate_patch(wrapped, orig_loader_fn, deepseek_weight_loader)
            HookRegistry._hooks = orig_hooks
            HookRegistry._patched = orig_patched
            HookRegistry._substituted = orig_sub


class TestGptOssHiddenActHook(CustomTestCase):
    def test_hook_registry_before_sets_swigluoai_before_layers_init(self):
        orig_init = gpt_oss.GptOssModel.__init__
        orig_hooks = HookRegistry._hooks.copy()
        orig_patched = HookRegistry._patched.copy()
        orig_sub = HookRegistry._substituted.copy()
        seen_hidden_acts: list[str] = []

        def fake_init(self, config, quant_config=None, prefix=""):
            seen_hidden_acts.append(config.hidden_act)

        try:
            gpt_oss.GptOssModel.__init__ = fake_init
            HookRegistry.reset()
            HookRegistry.register(
                "sglang.srt.models.gpt_oss.GptOssModel.__init__",
                set_gpt_oss_tpu_hidden_act,
                HookType.BEFORE,
            )
            HookRegistry.apply_hooks()

            cfg_pos = SimpleNamespace(hidden_act="silu")
            gpt_oss.GptOssModel(cfg_pos)
            cfg_kw = SimpleNamespace(hidden_act="silu")
            gpt_oss.GptOssModel(config=cfg_kw)

            self.assertEqual(seen_hidden_acts, ["swigluoai", "swigluoai"])
            self.assertEqual(cfg_pos.hidden_act, "swigluoai")
            self.assertEqual(cfg_kw.hidden_act, "swigluoai")
        finally:
            gpt_oss.GptOssModel.__init__ = orig_init
            HookRegistry._hooks = orig_hooks
            HookRegistry._patched = orig_patched
            HookRegistry._substituted = orig_sub


class TestKimiK25VisionHookAndCapabilities(CustomTestCase):
    def test_hook_registry_replace_bypasses_compiled_get_rope_shape(self):
        orig_fn = kimi_k25.get_rope_shape
        orig_hooks = HookRegistry._hooks.copy()
        orig_patched = HookRegistry._patched.copy()
        orig_sub = HookRegistry._substituted.copy()
        wrapped = None
        try:
            HookRegistry.reset()
            HookRegistry.register(
                "sglang.srt.models.kimi_k25.get_rope_shape",
                tpu_get_rope_shape,
                HookType.REPLACE,
            )
            HookRegistry.apply_hooks()
            wrapped = kimi_k25.get_rope_shape

            torch.manual_seed(0)
            pos_emb = Learnable2DInterpPosEmbDivided_fixed(
                height=14, width=14, num_frames=2, dim=32, interpolation_mode="bicubic"
            )
            x = torch.zeros(1 * 20 * 28, 32)
            grid = torch.tensor([[1, 20, 28]])
            got = pos_emb(x, grid)

            expected_tpu = _bicubic_pos_embed_interpolate(pos_emb.weight, 20, 28)
            expected_ref = (
                F.interpolate(
                    pos_emb.weight.permute((2, 0, 1)).unsqueeze(0),
                    size=(20, 28),
                    mode="bicubic",
                )
                .squeeze(0)
                .permute((1, 2, 0))
                .flatten(end_dim=1)
            )
            torch.testing.assert_close(got, expected_tpu, rtol=0, atol=0)
            torch.testing.assert_close(got, expected_ref, rtol=1e-4, atol=1e-4)

            # Non-bicubic mode must hit tpu_get_rope_shape's assertion rather
            # than falling back to the compiled original.
            pos_emb_bilinear = Learnable2DInterpPosEmbDivided_fixed(
                height=4, width=4, num_frames=2, dim=8, interpolation_mode="bilinear"
            )
            with self.assertRaisesRegex(AssertionError, "only implements bicubic"):
                pos_emb_bilinear(torch.zeros(1 * 6 * 6, 8), torch.tensor([[1, 6, 6]]))
        finally:
            kimi_k25.get_rope_shape = orig_fn
            if wrapped is not None and wrapped is not orig_fn:
                _propagate_patch(wrapped, orig_fn, kimi_k25)
            HookRegistry._hooks = orig_hooks
            HookRegistry._patched = orig_patched
            HookRegistry._substituted = orig_sub

    def test_rank_uniform_graphs_capability_parity(self):
        self.assertFalse(SRTPlatform().capabilities.rank_uniform_graphs)
        self.assertTrue(TpuSRTPlatform().capabilities.rank_uniform_graphs)
        self.assertTrue(TpuOOTPlatform().capabilities.rank_uniform_graphs)


class TestStageMmEmbeddingsOnHost(CustomTestCase):
    def setUp(self):
        self._server_args = get_context().override_server_args(tp_size=1)
        self._server_args.install()
        self._parallel = get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, tp_size=1
        )
        self._parallel.__enter__()
        mm_schedule.init_mm_embedding_cache(1 << 24)

    def tearDown(self):
        self._parallel.__exit__(None, None, None)
        self._server_args.restore()

    def test_moves_non_cpu_tensors_unless_on_device_enabled(self):
        fake_dev = _FakeDeviceTensor(torch.tensor([[1.0, 2.0]]))
        cpu_tensor = torch.tensor([[3.0, 4.0]])
        padded = PaddedEmbedding(
            spans=(EmbeddingSpan(buffer=torch.zeros(4, 2), start=0, length=2),)
        )

        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False):
            moved = stage_mm_embeddings_on_host(fake_dev)
            self.assertEqual(moved.device.type, "cpu")
            torch.testing.assert_close(moved, torch.tensor([[1.0, 2.0]]))

            # Already on CPU: preserved by identity (no copy).
            self.assertIs(stage_mm_embeddings_on_host(cpu_tensor), cpu_tensor)

            # PaddedEmbedding passes through untouched.
            self.assertIs(stage_mm_embeddings_on_host(padded), padded)

            # List outputs move only non-CPU tensor elements.
            moved_list = stage_mm_embeddings_on_host([fake_dev, cpu_tensor, padded])
            self.assertEqual(moved_list[0].device.type, "cpu")
            self.assertIs(moved_list[1], cpu_tensor)
            self.assertIs(moved_list[2], padded)

        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True):
            self.assertIs(stage_mm_embeddings_on_host(fake_dev), fake_dev)

    def test_tpu_embed_policy_stages_each_group_before_cat(self):
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(0, 1)],
                model_specific_data={"image_grid_thw": torch.tensor([1, 2, 2])},
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(2, 3)],
                model_specific_data={"image_grid_thw": torch.tensor([1, 2, 2])},
            ),
        ]
        cat_input_devices: list[list[str]] = []
        real_cat = torch.cat

        def spy_cat(tensors, *args, **kwargs):
            cat_input_devices.append([t.device.type for t in tensors])
            return real_cat(tensors, *args, **kwargs)

        def fake_encoder(batch):
            return _FakeDeviceTensor(torch.ones(len(batch) * 2, 4))

        policy = TpuMultimodalEmbedPolicy()
        with (
            patch.object(mm_schedule_tpu, "_patch_budget", return_value=4),
            patch("torch.cat", side_effect=spy_cat),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False),
        ):
            out = policy.encode_items(fake_encoder, items)
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.shape, (4, 4))
        # Every group output must already be on CPU before torch.cat runs.
        self.assertEqual(cat_input_devices, [["cpu", "cpu"]])

        with (
            patch.object(mm_schedule_tpu, "_patch_budget", return_value=8),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True),
        ):
            out_dev = policy.encode_items(fake_encoder, items)
        self.assertEqual(out_dev.device.type, "privateuseone")

    def test_mixed_per_image_and_full_path_batch_stages_both_on_host(self):
        single_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1),
            offsets=[(0, 1)],
        )
        single_item.set_hash(101)
        multi_span_item = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.zeros(1),
            offsets=[(0, 1), (3, 4)],
        )
        multi_span_item.set_hash(202)

        encoder_calls: list[int] = []

        def fake_device_encoder(items):
            encoder_calls.append(len(items))
            total_tokens = sum(
                end - start + 1 for item in items for start, end in item.offsets
            )
            return _FakeDeviceTensor(torch.full((total_tokens, 4), float(total_tokens)))

        input_ids = torch.zeros(10, dtype=torch.long)
        with (
            patch.object(mm_schedule, "mm_embed_policy", TpuMultimodalEmbedPolicy()),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False),
        ):
            combined, _ = mm_schedule._get_chunked_prefill_embedding(
                data_embedding_func=fake_device_encoder,
                embedding_items=[single_item, multi_span_item],
                items_size=[0, 1, 2],
                prefix_length=[0, 0],
                extend_length=[4, 6],
                items_offset_list=[[(0, 1)], [(0, 1), (3, 4)]],
                input_ids=input_ids,
            )

        self.assertEqual(encoder_calls, [1, 1])
        self.assertEqual(combined.device.type, "cpu")
        self.assertEqual(combined.shape, (6, 4))
        # Both per-image and full-path cache entries must live on CPU.
        cached_single = mm_schedule.embedding_cache.get_single(single_item.cache_key)
        full_hash = MultiModalStaticCache.combine_hashes([multi_span_item.cache_key])
        cached_full = mm_schedule.embedding_cache.get(
            [multi_span_item.cache_key],
            combined_hash=full_hash,
        )
        self.assertIsNotNone(cached_single)
        self.assertIsNotNone(cached_full)
        self.assertEqual(cached_single.embedding.device.type, "cpu")
        self.assertEqual(cached_full.embedding.device.type, "cpu")


class TestEncoderHookHostStaging(CustomTestCase):
    @staticmethod
    def _fake_encoder(patch_counts: list[int]):
        encoder = SimpleNamespace(
            preprocessor=SimpleNamespace(get_num_patches=lambda g, m: int(g)),
            _build_model_mm_items=lambda feat, res, group, mod: list(group),
        )
        preprocess_result = SimpleNamespace(grid_thw=patch_counts)
        return encoder, preprocess_result

    def test_audio_branch_stages_on_host_unless_on_device_enabled(self):
        fake_dev = _FakeDeviceTensor(torch.ones(3, 4))
        original = MagicMock(return_value=fake_dev)
        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False):
            out = encoder_hooks.encode_indices_within_patch_budget(
                original, None, None, None, [0], Modality.AUDIO, MagicMock()
            )
        self.assertEqual(out.device.type, "cpu")
        with envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True):
            out_dev = encoder_hooks.encode_indices_within_patch_budget(
                original, None, None, None, [0], Modality.AUDIO, MagicMock()
            )
        self.assertEqual(out_dev.device.type, "privateuseone")

    def test_vision_single_group_stages_on_host_without_cat(self):
        encoder, preprocess_result = self._fake_encoder([4])
        fake_vit_mod = types.ModuleType(
            "sglang_tpu.graph_runner.vit_tpu_compile_runner"
        )
        fake_vit_mod.precompiled_max_patch_count = lambda: 8

        def get_feature_fn(group):
            return _FakeDeviceTensor(torch.ones(1, 2, 4))

        with (
            patch.dict(
                sys.modules,
                {"sglang_tpu.graph_runner.vit_tpu_compile_runner": fake_vit_mod},
            ),
            patch("torch.cat", side_effect=AssertionError("single group must not cat")),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False),
        ):
            out = encoder_hooks.encode_indices_within_patch_budget(
                MagicMock(),
                encoder,
                None,
                preprocess_result,
                [0],
                Modality.IMAGE,
                get_feature_fn,
            )
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.shape, (2, 4))

    def test_vision_multi_group_stages_each_group_before_cat(self):
        encoder, preprocess_result = self._fake_encoder([6, 6])
        fake_vit_mod = types.ModuleType(
            "sglang_tpu.graph_runner.vit_tpu_compile_runner"
        )
        fake_vit_mod.precompiled_max_patch_count = lambda: 8
        cat_input_devices: list[list[str]] = []
        real_cat = torch.cat

        def spy_cat(tensors, *args, **kwargs):
            cat_input_devices.append([t.device.type for t in tensors])
            return real_cat(tensors, *args, **kwargs)

        def get_feature_fn(group):
            return _FakeDeviceTensor(torch.ones(len(group) * 2, 4))

        with (
            patch.dict(
                sys.modules,
                {"sglang_tpu.graph_runner.vit_tpu_compile_runner": fake_vit_mod},
            ),
            patch("torch.cat", side_effect=spy_cat),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(False),
        ):
            out = encoder_hooks.encode_indices_within_patch_budget(
                MagicMock(),
                encoder,
                None,
                preprocess_result,
                [0, 1],
                Modality.IMAGE,
                get_feature_fn,
            )
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.shape, (4, 4))
        self.assertEqual(cat_input_devices, [["cpu", "cpu"]])

        with (
            patch.dict(
                sys.modules,
                {"sglang_tpu.graph_runner.vit_tpu_compile_runner": fake_vit_mod},
            ),
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True),
        ):
            out_dev = encoder_hooks.encode_indices_within_patch_budget(
                MagicMock(),
                encoder,
                None,
                preprocess_result,
                [0],
                Modality.IMAGE,
                get_feature_fn,
            )
        self.assertEqual(out_dev.device.type, "privateuseone")


if __name__ == "__main__":
    unittest.main()
