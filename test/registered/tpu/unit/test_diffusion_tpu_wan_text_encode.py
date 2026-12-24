# SPDX-License-Identifier: Apache-2.0
"""CPU tests for TPU Wan2.2 UMT5 text-encoding optimizations (wan_text_encode.py)."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch

from sglang.multimodal_gen import envs as gen_envs
from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput, T5Config
from sglang.multimodal_gen.configs.pipeline_configs import wan as wan_cfg
from sglang.multimodal_gen.runtime.models.encoders.t5 import UMT5EncoderModel
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sglang_tpu.envs import envs  # noqa: E402
from sglang_tpu.multimodal_gen import wan_text_encode  # noqa: E402


class _NoSyncMaskTensor(torch.Tensor):
    """Tensor subclass that fails if ``.all()`` is ever called (simulating D2H sync)."""

    def all(self, *args, **kwargs):
        raise AssertionError("padding_mask.all() must not be called")


def _tiny_umt5_config() -> T5Config:
    cfg = T5Config()
    arch = cfg.arch_config
    arch.vocab_size = 64
    arch.d_model = 16
    arch.d_kv = 4
    arch.d_ff = 32
    arch.num_layers = 2
    arch.num_heads = 4
    arch.relative_attention_num_buckets = 8
    arch.relative_attention_max_distance = 16
    arch.feed_forward_proj = "gated-gelu"
    arch.dense_act_fn = "gelu_new"
    arch.is_gated_act = True
    arch.layer_norm_epsilon = 1e-6
    return cfg


class TestWanTextEncode(CustomTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        wan_text_encode.install()

    def test_transformers_masking_utils_skips_padding_mask_all(self):
        try:
            from transformers import masking_utils
        except ImportError:
            self.skipTest("transformers.masking_utils unavailable")
        if not hasattr(masking_utils, "_ignore_bidirectional_mask_sdpa"):
            self.skipTest("_ignore_bidirectional_mask_sdpa unavailable")

        mask_not_all = _NoSyncMaskTensor(torch.tensor([[1, 1, 0, 0]]))
        setattr(mask_not_all, wan_text_encode._MASK_TAG_ATTR, False)
        mask_all_ones = _NoSyncMaskTensor(torch.tensor([[1, 1, 1, 1]]))
        setattr(mask_all_ones, wan_text_encode._MASK_TAG_ATTR, True)

        with envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True):
            self.assertFalse(
                masking_utils._ignore_bidirectional_mask_sdpa(mask_not_all, 4)
            )
            self.assertTrue(
                masking_utils._ignore_bidirectional_mask_sdpa(mask_all_ones, 4)
            )
            self.assertFalse(
                masking_utils._ignore_bidirectional_mask_sdpa(
                    mask_all_ones, 8, local_attention_size=4
                )
            )

            # Thread-local shape fallback also skips .all().
            untagged = _NoSyncMaskTensor(torch.tensor([[1, 0, 0, 0]]))
            prev = getattr(wan_text_encode._MASK_META_CTX, "active_mask", None)
            wan_text_encode._MASK_META_CTX.active_mask = ((1, 4), False)
            try:
                self.assertFalse(
                    masking_utils._ignore_bidirectional_mask_sdpa(untagged, 4)
                )
            finally:
                wan_text_encode._MASK_META_CTX.active_mask = prev

    def test_fast_t5_postprocess_matches_stock_and_skips_d2h(self):
        torch.manual_seed(0)
        for seq_len, valid in ((512, 37), (64, 19)):
            with self.subTest(seq_len=seq_len, valid=valid):
                hidden = torch.randn(1, seq_len, 8)
                mask = torch.zeros(1, seq_len, dtype=torch.long)
                mask[0, :valid] = 1
                outputs = BaseEncoderOutput(
                    last_hidden_state=hidden, attention_mask=mask
                )
                expected = wan_cfg.t5_postprocess_text(outputs, None)

                meta = wan_text_encode._mask_metadata_from_cpu(mask)
                self.assertEqual(meta, ((1, seq_len), [valid], False, True))

                prev_meta = getattr(wan_text_encode._TEXT_ENC_CTX, "mask_meta", None)
                wan_text_encode._TEXT_ENC_CTX.mask_meta = meta
                try:
                    with (
                        envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
                        patch.object(
                            wan_text_encode, "_is_opt_device", lambda _x: True
                        ),
                        patch.object(
                            torch,
                            "isnan",
                            side_effect=AssertionError("isnan must not run on TPU"),
                        ),
                    ):
                        got = wan_text_encode._fast_t5_postprocess_text(outputs, None)
                finally:
                    wan_text_encode._TEXT_ENC_CTX.mask_meta = prev_meta

                torch.testing.assert_close(got.prompt_embeds, expected.prompt_embeds)
                self.assertTrue(
                    torch.equal(got.prompt_embeds_mask, expected.prompt_embeds_mask)
                )
                self.assertEqual(got.prompt_seq_lens, expected.prompt_seq_lens)

        # Non-right-padded mask is detected on CPU and falls back cleanly.
        weird_mask = torch.tensor([[0, 1, 1, 0]])
        meta = wan_text_encode._mask_metadata_from_cpu(weird_mask)
        self.assertFalse(meta[3])

    def test_encoder_folding_narrowed_to_sp_only_when_safe(self):
        from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
            TextEncoderLoader,
        )

        def run_case(
            *, opt_on: bool, mode: str, cfg: int, sp: int, is_wan: bool
        ) -> str | None:
            t5_cfg = T5Config()
            t5_cfg.parallel_folding_mode = mode
            pconfig = (
                wan_cfg.WanT2V720PConfig()
                if is_wan
                else SimpleNamespace(
                    text_encoder_configs=(t5_cfg,),
                    text_encoder_precisions=("fp32",),
                )
            )
            if is_wan:
                pconfig.text_encoder_configs = (t5_cfg,)
            server_args = SimpleNamespace(
                pipeline_config=pconfig,
                enable_cfg_parallel=(cfg > 1),
                cfg_parallel_degree=cfg,
                sp_degree=sp,
            )
            loader = object.__new__(TextEncoderLoader)
            loader.component_type = "text_encoder"
            with (
                envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(opt_on),
                patch(
                    "sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader.AutoConfig.from_pretrained",
                    return_value=SimpleNamespace(),
                ),
                patch(
                    "sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader.load_dict",
                    return_value={},
                ),
            ):
                out = loader.build_model_config(
                    "/tmp/x", {}, server_args, "text_encoder"
                )
            return out.parallel_folding_mode

        self.assertEqual(
            run_case(opt_on=True, mode="replica", cfg=2, sp=4, is_wan=True), "sp"
        )
        self.assertEqual(
            run_case(opt_on=True, mode="world", cfg=2, sp=2, is_wan=True), "sp"
        )
        # v7x-2 (sp=1): keep replica so UMT5 stays TP-2 and fits 96 GiB HBM.
        self.assertEqual(
            run_case(opt_on=True, mode="replica", cfg=2, sp=1, is_wan=True), "replica"
        )
        self.assertEqual(
            run_case(opt_on=False, mode="replica", cfg=2, sp=4, is_wan=True), "replica"
        )
        self.assertEqual(
            run_case(opt_on=True, mode="replica", cfg=2, sp=4, is_wan=False), "replica"
        )

    def test_umt5_fast_onehot_bias_and_compiled_runner_match_stock(self):
        from sglang.multimodal_gen.runtime.distributed import parallel_state

        class _DummyTPGroup:
            world_size = 1
            rank_in_group = 0
            ranks = [0]

            def all_reduce(self, x):
                return x

            def all_gather(self, x, dim=-1):
                return x

        dummy_tp = _DummyTPGroup()
        torch.manual_seed(42)
        cfg = _tiny_umt5_config()
        with patch.object(parallel_state, "_TP", dummy_tp):
            model = UMT5EncoderModel(cfg).eval()
            with torch.no_grad():
                for param in model.parameters():
                    torch.nn.init.normal_(param, std=0.1)
            input_ids = torch.randint(0, 64, (1, 12))
            attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]])

            with (
                envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(False),
                torch.no_grad(),
            ):
                expected = model(input_ids=input_ids, attention_mask=attn_mask)

            compile_calls = []

            def fake_compile(fn):
                compile_calls.append(fn)
                return fn

            with (
                envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
                patch.object(wan_text_encode, "_is_opt_device", lambda _x: True),
                patch.object(wan_text_encode, "_compile_umt5_fn", fake_compile),
                torch.no_grad(),
            ):
                got1 = model(input_ids=input_ids, attention_mask=attn_mask)
                got2 = model(input_ids=input_ids, attention_mask=attn_mask)

        self.assertEqual(len(compile_calls), 1)
        torch.testing.assert_close(
            got1.last_hidden_state, expected.last_hidden_state, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            got2.last_hidden_state, expected.last_hidden_state, rtol=1e-5, atol=1e-5
        )

    def test_umt5_dynamo_compiles_once_across_prompts_and_masks(self):
        from sglang.multimodal_gen.runtime.distributed import parallel_state

        class _DummyTPGroup:
            world_size = 1
            rank_in_group = 0
            ranks = [0]

            def all_reduce(self, x):
                return x

            def all_gather(self, x, dim=-1):
                return x

        torch.manual_seed(7)
        cfg = _tiny_umt5_config()
        compile_count = 0

        def counting_backend(gm, _example_inputs):
            nonlocal compile_count
            compile_count += 1
            return gm

        with patch.object(parallel_state, "_TP", _DummyTPGroup()):
            model = UMT5EncoderModel(cfg).eval()
            with torch.no_grad():
                for param in model.parameters():
                    torch.nn.init.normal_(param, std=0.1)
            inputs = [
                (
                    torch.randint(0, 64, (1, 12)),
                    torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
                ),
                (
                    torch.randint(0, 64, (1, 12)),
                    torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]]),
                ),
                (
                    torch.randint(0, 64, (1, 12)),
                    torch.ones((1, 12), dtype=torch.long),
                ),
            ]
            with (
                envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
                patch.object(wan_text_encode, "_is_opt_device", lambda _x: True),
                patch.object(
                    wan_text_encode,
                    "_compile_umt5_fn",
                    lambda fn: torch.compile(
                        fn, backend=counting_backend, dynamic=False
                    ),
                ),
                torch.no_grad(),
            ):
                for ids, mask in inputs:
                    out = model(input_ids=ids, attention_mask=mask)
                    self.assertEqual(tuple(out.last_hidden_state.shape), (1, 12, 16))

        self.assertEqual(compile_count, 1)

    def test_prepare_local_rel_bias_weight_sharded_tp2(self):
        full_w = torch.randn(8, 4)

        class _FakeTP2Group:
            world_size = 2

            def __init__(self, rank: int):
                self.rank_in_group = rank

            def all_gather(self, x, dim=0):
                self.gathered = True
                return full_w

        for rank in (0, 1):
            grp = _FakeTP2Group(rank)
            attn = SimpleNamespace(
                has_relative_attention_bias=True,
                relative_attention_num_buckets=8,
                tp_world_size=2,
                tp_group=grp,
                n_heads=2,
                relative_attention_bias=SimpleNamespace(
                    weight=full_w[rank * 4 : (rank + 1) * 4].clone()
                ),
            )
            w_local = wan_text_encode._prepare_local_rel_bias_weight(attn)
            self.assertIsNotNone(w_local)
            self.assertTrue(getattr(grp, "gathered", False))
            torch.testing.assert_close(w_local, full_w[:, rank * 2 : (rank + 1) * 2])

    def test_cfg_split_stage_forward_and_safety_guards(self):
        def make_stage_and_batch(
            *,
            tp_ranks=(0, 1, 2, 3),
            sp_ranks=(0, 1, 2, 3),
            disable_cache=True,
            do_cfg=True,
            prompt="a ceramic bowl",
        ):
            tp_group = SimpleNamespace(world_size=len(tp_ranks), ranks=list(tp_ranks))
            sp_group = SimpleNamespace(world_size=len(sp_ranks), ranks=list(sp_ranks))
            te = SimpleNamespace(_encoder_tp_group=tp_group)
            stage = object.__new__(TextEncodingStage)
            stage.text_encoders = [te]
            stage.tokenizers = [MagicMock()]

            pconfig = wan_cfg.WanT2V720PConfig()
            server_args = SimpleNamespace(
                pipeline_config=pconfig,
                enable_cfg_parallel=True,
                cfg_parallel_degree=2,
                disable_conditioning_cache=disable_cache,
            )
            batch = SimpleNamespace(
                prompt=prompt,
                negative_prompt="bad quality",
                do_classifier_free_guidance=do_cfg,
                max_sequence_length=None,
                prompt_embeds=[],
                negative_prompt_embeds=[],
                pooled_embeds=[],
                neg_pooled_embeds=[],
                prompt_attention_mask=None,
                negative_attention_mask=None,
                prompt_embeds_mask=None,
                negative_prompt_embeds_mask=None,
                prompt_seq_lens=None,
                negative_prompt_seq_lens=None,
            )
            return stage, batch, server_args, sp_group

        for cfg_rank, expected_text in ((0, "a ceramic bowl"), (1, "bad quality")):
            with self.subTest(cfg_rank=cfg_rank):
                stage, batch, server_args, sp_group = make_stage_and_batch()
                seen_texts: list[str] = []

                def fake_encode(text, _sa, **_kw):
                    seen_texts.append(text)
                    val = 1.0 if text == "a ceramic bowl" else -1.0
                    emb = torch.full((1, 512, 4), val)
                    mask = torch.ones((1, 512), dtype=torch.long)
                    return ([emb], [mask], [], [mask.bool()], [[5]])

                stage.encode_text = fake_encode
                with (
                    envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
                    patch.object(gen_envs, "SGLANG_DIFFUSION_WAN_TEXT_PADDING", "max"),
                    patch(
                        "sglang.multimodal_gen.runtime.distributed.parallel_state.model_parallel_is_initialized",
                        return_value=True,
                    ),
                    patch(
                        "sglang.multimodal_gen.runtime.distributed.parallel_state.get_classifier_free_guidance_world_size",
                        return_value=2,
                    ),
                    patch(
                        "sglang.multimodal_gen.runtime.distributed.parallel_state.get_classifier_free_guidance_rank",
                        return_value=cfg_rank,
                    ),
                    patch(
                        "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                        return_value=sp_group,
                    ),
                ):
                    stage.forward(batch, server_args)

                self.assertEqual(seen_texts, [expected_text])
                self.assertEqual(len(batch.prompt_embeds), 1)
                self.assertEqual(len(batch.negative_prompt_embeds), 1)
                if cfg_rank == 0:
                    self.assertTrue(torch.all(batch.prompt_embeds[0] == 1.0))
                else:
                    self.assertTrue(torch.all(batch.negative_prompt_embeds[0] == -1.0))

        # Safety guard: cross-CFG TP group (ranks 0..7 vs sp 0..3) refuses split.
        stage, batch, server_args, sp_group = make_stage_and_batch(
            tp_ranks=tuple(range(8)), sp_ranks=(0, 1, 2, 3)
        )
        with (
            envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
            patch.object(gen_envs, "SGLANG_DIFFUSION_WAN_TEXT_PADDING", "max"),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_classifier_free_guidance_world_size",
                return_value=2,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                return_value=sp_group,
            ),
        ):
            self.assertFalse(
                wan_text_encode._can_split_cfg_text_encode(stage, batch, server_args)
            )

        # Safety guard: conditioning cache enabled with TP > 1 refuses split.
        stage, batch, server_args, sp_group = make_stage_and_batch(disable_cache=False)
        with (
            envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.override(True),
            patch.object(gen_envs, "SGLANG_DIFFUSION_WAN_TEXT_PADDING", "max"),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_classifier_free_guidance_world_size",
                return_value=2,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                return_value=sp_group,
            ),
        ):
            self.assertFalse(
                wan_text_encode._can_split_cfg_text_encode(stage, batch, server_args)
            )


if __name__ == "__main__":
    unittest.main()
