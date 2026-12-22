# SPDX-License-Identifier: Apache-2.0
"""QK-RMSNorm bounds and fixed-max routing through real TPU DiT blocks."""

import os
import sys
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    QKNormBatch,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang_tpu.multimodal_gen import attention_bounds as ab
from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import bounds as h3_bounds


class _FlashCalls(torch.utils._python_dispatch.TorchDispatchMode):
    """Observe the actual custom ops without replacing their implementation."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.name().startswith("sglang_tpu_pallas::diffusion_flash_attention"):
            self.calls.append(func.name().split("::")[1])
        return func(*args, **(kwargs or {}))


class TestAttentionBounds(CustomTestCase):
    def test_rope_layouts_and_scale(self):
        # Peaks share an adjacent pair, but not a split-half pair.
        weights = torch.ones(1, 2, 1, 128)
        weights[0, 0, 0, 0] = weights[0, 1, 0, 1] = 6
        for style, width, multiplier, expected in (
            ("neox", 128, 1, True),
            ("interleaved", 128, 1, False),
            ("orthogonal", 128, 1, False),
            ("interleaved", 0, 1, True),
            ("interleaved", 0, 2, False),
        ):
            flags = ab.compute_fixed_max_eligibility(
                weights,
                rope_dim=width,
                rope_style=style,
                softmax_scale=multiplier * 128**-0.5,
            )
            self.assertEqual(flags.tolist(), [expected])

    def test_h3_packed_and_unrounded_weights(self):
        weights = torch.ones(3, 2, 1, 128)
        weights[:, 0, 0, 0] = torch.tensor([6.5, 6.5154, 6.53125])
        legacy = h3_bounds.fixed_max_layers(weights[:, 0], weights[:, 1])
        self.assertEqual(legacy.layers.tolist(), [True, True, False])
        for dtype, expected in (
            (torch.float32, [True, False, False]),
            (torch.bfloat16, legacy.layers.tolist()),
        ):
            flags = ab.compute_fixed_max_eligibility(
                weights.to(dtype),
                rope_dim=96,
                rope_style="neox",
                softmax_scale=128**-0.5,
            )
            self.assertEqual(flags.tolist(), expected)


class TestFixedMaxBlocks(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            maybe_init_distributed_environment_and_model_parallel,
            model_parallel_is_initialized,
        )
        from sglang.multimodal_gen.runtime.server_args import server_args
        from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
            ensure_distributed_env_defaults,
        )
        from sglang.multimodal_gen.test.unit.conftest import _make_unit_server_args
        from sglang_tpu.multimodal_gen import worker

        cls.addClassCleanup(
            server_args.set_global_server_args, server_args._global_server_args
        )
        server_args.set_global_server_args(_make_unit_server_args())
        if not model_parallel_is_initialized():
            ensure_distributed_env_defaults()
            with patch.object(worker, "install_runtime_patches"):
                maybe_init_distributed_environment_and_model_parallel(
                    tp_size=1, sp_size=1
                )

    def assertBlockClose(self, actual, online):
        actual, online = actual.float().cpu(), online.float().cpu()
        self.assertEqual(actual.shape, online.shape)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertLess(((actual - online).norm() / online.norm()).item(), 0.01)

    def test_backend_owns_scale_and_rejects_invalid_weights(self):
        from sglang_tpu.envs import envs

        impls = [
            tsa.TpuSplashAttentionImpl(2, 128, causal, scale)
            for scale, causal in (
                (128**-0.5, False),
                (0.15, False),
                (128**-0.5, True),
                (128**-0.5, False),
            )
        ]
        weights = [
            (torch.full((128,), value, device="tpu"),) for value in (2.0, 2.0, 2.0, 3.0)
        ]
        with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True):
            batch = QKNormBatch()
            for impl, row in zip(impls, weights, strict=True):
                batch.add(
                    impl, q_weights=row, k_weights=row, rope_dim=96, rope_style="neox"
                )
            with patch.object(
                tsa,
                "compute_fixed_max_eligibility",
                wraps=ab.compute_fixed_max_eligibility,
            ) as proof:
                batch.configure()
                # Two scales, not three separate non-causal calls.
                self.assertEqual(proof.call_count, 2)
                batch.configure()
                self.assertEqual(proof.call_count, 2)
            self.assertEqual(
                [impl.use_fixed_max for impl in impls], [True, False, False, False]
            )
            for invalid in (torch.ones(256), torch.ones(128, device="meta")):
                batch.add(
                    impls[0],
                    q_weights=(invalid,),
                    k_weights=weights[0],
                    rope_dim=96,
                    rope_style="neox",
                )
                batch.configure()
                self.assertFalse(impls[0].use_fixed_max)

    def test_collector_separates_layouts_and_skips_unsupported_backends(self):
        batch = QKNormBatch()
        q, k = torch.ones(128), torch.ones(128)
        q[0], k[1] = 6, 6
        neox = tsa.TpuSplashAttentionImpl(2, 128, False, 128**-0.5)
        adjacent = tsa.TpuSplashAttentionImpl(2, 128, False, 128**-0.5)
        sdpa = SDPAImpl(2, 128, False, 128**-0.5)
        for impl, style in ((neox, "neox"), (sdpa, "neox"), (adjacent, "interleaved")):
            batch.add(
                impl, q_weights=(q,), k_weights=(k,), rope_dim=128, rope_style=style
            )
        with (
            tsa.tpu_envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True),
            patch.object(SDPAImpl, "configure_qk_norm") as unsupported,
        ):
            batch.configure()
        unsupported.assert_not_called()
        self.assertTrue(neox.use_fixed_max)
        self.assertFalse(adjacent.use_fixed_max)

    @torch.no_grad()
    def test_undeclared_krea2_norms_stay_online(self):
        from sglang.multimodal_gen.runtime.layers.attention import layer
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.dits.krea2 import Attention
        from sglang_tpu.envs import envs

        torch.manual_seed(2)
        with (
            envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True),
            patch.object(
                layer, "get_attn_backend", return_value=tsa.TpuSplashAttentionBackend
            ),
            set_forward_context(0, None),
        ):
            attn = Attention(dim=256, heads=2).eval().bfloat16()
            for p in attn.parameters():
                p.normal_(0, 0.04)
            # Krea2 applies 1 + weight. Matching norm names do not opt it in.
            attn.norm_q.weight.fill_(2)
            attn.norm_k.weight.fill_(2)
            attn.to("tpu")
            x = torch.randn(1, 1024, 256).bfloat16().to("tpu")
            with _FlashCalls() as trace:
                out = attn(x)
            self.assertEqual(trace.calls, ["diffusion_flash_attention"])
            self.assertTrue(torch.isfinite(out.cpu()).all())

    def check_weight_replacement(self, model, name, enabled):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from safetensors.torch import save_file

        from sglang.multimodal_gen.runtime.post_training.weights_updater import (
            WeightsUpdater,
        )

        if not enabled:
            model.validate_weight_update_source(weights_path=None)
            model.validate_weight_update_source(weights_path="new-checkpoint")
            return

        before = model.get_parameter(name).detach().cpu().clone()
        replacement = torch.full_like(before, 4)
        pipeline = SimpleNamespace(
            modules={"transformer": model}, model_path="original"
        )
        updater = WeightsUpdater(pipeline)
        error = "SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX=0"
        ok, message = updater.update_weights_from_tensor([(name, replacement)])
        self.assertFalse(ok)
        self.assertIn(error, message)
        self.assertTrue(torch.equal(model.get_parameter(name).cpu(), before))
        with TemporaryDirectory() as root:
            directory = Path(root) / "transformer"
            directory.mkdir()
            save_file({name: replacement}, directory / "model.safetensors")
            ok, message = updater.update_weights_from_disk(root, flush_cache=False)
            self.assertFalse(ok)
            self.assertIn(error, message)
            self.assertEqual(pipeline.model_path, "original")
            self.assertTrue(torch.equal(model.get_parameter(name).cpu(), before))

    @torch.no_grad()
    def test_h3_lazy_packed(self):
        from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
            MiniMaxH3DiTArchConfig,
        )
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
        from sglang_tpu.envs import envs

        torch.manual_seed(0)
        arch = MiniMaxH3DiTArchConfig(
            num_layers=2,
            token_refiner_num_layers=1,
            hidden_size=256,
            num_attention_heads=2,
            attention_head_dim=128,
            ffn_hidden_size=512,
            text_dim=64,
            time_embed_hidden_size=64,
            time_embed_dim=64,
            adaln_out_features=18 * 256,
            final_adaln_out_features=512,
        )
        total, live = 1024, 977
        x = torch.randn(total, 256).bfloat16().to("tpu")
        cache = dit._rope_cos_sin_cache(
            torch.randn(total, 6 * arch.rope_inv_freq_len), dtype=torch.bfloat16
        )
        kwargs = {
            "adaln_input": torch.randn(2, 64).bfloat16().to("tpu"),
            "combined_indices": torch.randint(0, 6, (total,)).to("tpu"),
            "rope_cache": (cache.to("tpu"), torch.arange(total).to("tpu")),
            "cu_seqlens": torch.tensor([0, live, total], dtype=torch.int32).to("tpu"),
            "cu_seqlens_host": None,
            "max_seqlen": total,
        }
        for enabled in (False, True):
            torch.manual_seed(42)
            model = dit.MiniMaxH3DiTModel(
                config=dit.MiniMaxH3DiTConfig(arch_config=arch),
                hf_config={},
                quant_config=None,
            ).eval()
            for block, weight in zip(model.blocks, (2, 3), strict=True):
                for p in block.parameters():
                    p.normal_(0, 0.04)
                block.attn.q_norm.weight.fill_(weight)
                block.attn.k_norm.weight.fill_(weight)
                self.assertIsNone(block.attn._attention_impl)
            model.to("tpu")
            with (
                envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(enabled),
                patch.object(
                    dit, "get_attn_backend", return_value=tsa.TpuSplashAttentionBackend
                ),
            ):
                model._resolve_attention_backend_once()
            self.assertEqual(
                [b.attn._attention_impl.use_fixed_max for b in model.blocks],
                [enabled, False],
            )
            self.check_weight_replacement(model, "blocks.0.attn.q_norm.weight", enabled)
            model.validate_lora_layers(["blocks.0.attn.qkv_proj"])
            with _FlashCalls() as trace:
                outputs = [block(x.clone(), **kwargs) for block in model.blocks]
            op = "diffusion_flash_attention_live_length"
            self.assertEqual(trace.calls, [op + "_fixed_max" if enabled else op, op])
            if not enabled:
                online = outputs
            else:
                for out, reference in zip(outputs, online, strict=True):
                    self.assertBlockClose(out[:live], reference[:live])

    @torch.no_grad()
    def test_flux_single_and_joint(self):
        from sglang.multimodal_gen.runtime.layers.attention import layer
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.dits import flux_2 as flux
        from sglang_tpu.envs import envs

        torch.manual_seed(1)
        image = torch.randn(1, 896, 256).bfloat16().to("tpu")
        text = torch.randn(1, 128, 256).bfloat16().to("tpu")
        angle = torch.randn(1024, 64)
        cache, _ = flux._flux2_derive_rope_tensors((angle.cos(), angle.sin()))
        zero = torch.zeros(1, 1, 256, dtype=torch.bfloat16, device="tpu")
        mod = (zero, zero, torch.ones_like(zero))
        config = flux.FluxConfig()
        config.update_model_arch(
            {
                "num_layers": 1,
                "num_single_layers": 1,
                "num_attention_heads": 2,
                "attention_head_dim": 128,
                "joint_attention_dim": 256,
                "timestep_guidance_channels": 256,
                "mlp_ratio": 3.0,
                "rope_theta": 10000,
                "eps": 1e-6,
                "axes_dims_rope": (32, 32, 32, 32),
            }
        )
        with patch.object(
            layer, "get_attn_backend", return_value=tsa.TpuSplashAttentionBackend
        ):
            model = flux.Flux2Transformer2DModel(config, hf_config={}).eval().bfloat16()
        single, joint = model.single_transformer_blocks[0], model.transformer_blocks[0]
        for block in (single, joint):
            for p in block.parameters():
                p.normal_(0, 0.04)
            block.attn.norm_q.weight.fill_(2)
            block.attn.norm_k.weight.fill_(2)
        joint.attn.norm_added_q.weight.fill_(1)
        joint.attn.norm_added_k.weight.fill_(1)
        model.to("tpu")
        cache = cache.to("tpu")
        for enabled in (False, True):
            with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(enabled):
                model.post_load_weights()
            self.check_weight_replacement(
                model, "transformer_blocks.0.attn.norm_q.weight", enabled
            )
            model.validate_lora_layers(["transformer_blocks.0.attn.to_q"])
            with set_forward_context(0, None), _FlashCalls() as trace:
                single_out = single(
                    image.clone(), text.clone(), mod, cos_sin_cache=cache
                )
                joint_out = joint(
                    image.clone(),
                    text.clone(),
                    (mod, mod),
                    (mod, mod),
                    cos_sin_cache=cache,
                )
            op = "diffusion_flash_attention"
            self.assertEqual(trace.calls, [op + "_fixed_max" if enabled else op] * 2)
            outputs = (single_out, *joint_out)
            if not enabled:
                online = outputs
            else:
                for actual, reference in zip(outputs, online, strict=True):
                    self.assertBlockClose(actual, reference)
        # Each stream alone passes. Text Q times image K fails (4 * 2).
        joint.attn.norm_added_q.weight.fill_(4)
        with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True):
            model.post_load_weights()
        self.assertFalse(joint.attn.attn.attn_impl.use_fixed_max)
        self.assertTrue(single.attn.attn.attn_impl.use_fixed_max)
        with self.assertRaisesRegex(ValueError, "SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX=0"):
            model.validate_weight_update_source(weights_path=None)
        single.attn.norm_q.weight.fill_(4)
        with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True):
            model.post_load_weights()
        model.validate_weight_update_source(weights_path=None)


if __name__ == "__main__":
    unittest.main()
