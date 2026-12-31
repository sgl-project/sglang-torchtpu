"""CPU tests for online FP4 E2M1 routed experts (SGLANG_TPU_ONLINE_FP4_EXPERTS) and their RL reload."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import pkgutil
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang_tpu.dsv4_mxfp4_moe import _quantize_tpu_fp4_block512_kmajor
from sglang_tpu.fp8_moe_fused_rs import _prepare_fp8_fused_rs
from sglang_tpu.rl.fp8_reload import (
    check_reload_complete_around_postprocess,
    hook_specs,
)
from sglang_tpu.rl.online_fp4_moe import (
    FP4_BLOCK_SIZE,
    dequantize_fp4_kmajor,
    pack_fp4_kmajor,
    quantize_fp4_e2m1_kblock,
    validate_online_fp4_experts_args,
)

try:
    import jax.numpy as jnp
    import numpy as np
except ImportError:  # pragma: no cover
    jnp = None

_FP4_ENV = "SGLANG_TPU_ONLINE_FP4_EXPERTS"


def _hook_target_slots():
    """``(owner, attr, owned, raw)`` per hook_specs() target: what the owner's ``__dict__`` holds now.

    ``raw`` is the class-dict entry before descriptor resolution (a staticmethod
    object for postprocess_weights); None where the method is inherited.
    """
    slots = []
    for target, _hook, _hook_type in hook_specs():
        owner_path, attr = target.rsplit(".", 1)
        owner = pkgutil.resolve_name(owner_path)
        slots.append((owner, attr, attr in owner.__dict__, owner.__dict__.get(attr)))
    return slots


def _restore_hook_target_slots(slots):
    """Put every hook target back as ``_hook_target_slots`` saw it, unwrapping what apply_hooks set."""
    for owner, attr, owned, raw in slots:
        if owned:
            setattr(owner, attr, raw)
        elif attr in owner.__dict__:
            delattr(owner, attr)


def _loader_fn(param: torch.Tensor, loaded: torch.Tensor) -> None:
    param.data.copy_(loaded)


def _maxtext_codes(weight: torch.Tensor, block_size: int):
    """MaxText quantize_weight_per_channel(w, 2, float4_e2m1fn, block_size) on the [E, N, K] weight, in JAX.

    Returns codes [E, N, K] (sign bit 0x8) and float32 scales [E, N, K / block_size].
    """
    w = jnp.asarray(weight.to(torch.float32).numpy().transpose(0, 2, 1))  # (E, in, out)
    e, k, n = w.shape
    w_c = w.reshape(e, k // block_size, block_size, n)
    max_val = jnp.max(jnp.abs(w_c), axis=(2,), keepdims=True)
    scale = (max_val / 6.0).astype(jnp.float32)
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    q = jnp.clip(w_c * scale_inv, -6.0, 6.0).astype(jnp.float4_e2m1fn)
    values = np.asarray(q.astype(jnp.float32)).reshape(e, k, n).transpose(0, 2, 1)
    magnitude = np.searchsorted(np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6]), np.abs(values))
    codes = (magnitude | (np.signbit(values) << 3)).astype(np.uint8)
    scale = np.asarray(scale).reshape(e, k // block_size, n).transpose(0, 2, 1)
    return codes, np.ascontiguousarray(scale)


class TestFp4E2M1Quantizer(unittest.TestCase):
    def test_golden_block_ties_signed_zero_and_zero_block(self):
        # One block of 256: absmax 6 gives scale 1, so the values are the scaled inputs.
        row = torch.zeros(256)
        values = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
        values += [-0.1, -0.0, -0.75, -5.0, 0.2500001, 0.3, 4.4, -6.0]
        row[: len(values)] = torch.tensor(values)
        weight = torch.stack([row, torch.zeros(256), -torch.zeros(256)])[None]
        codes, scale = quantize_fp4_e2m1_kblock(weight, block_size=256)
        # Round half to even, as jnp astype(float4_e2m1fn): 0.25->0, 0.75->1.0,
        # 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5->4; a negative that rounds to 0 is -0.
        want = [0, 2, 2, 4, 4, 6, 6, 7, 8, 8, 10, 14, 1, 1, 6, 15]
        self.assertEqual(codes[0, 0, : len(want)].tolist(), want)
        self.assertEqual(codes[0, 0, len(want) :].unique().tolist(), [0])
        self.assertEqual(scale[0, 0].tolist(), [1.0])
        # An all-zero block has scale 0 and keeps the sign of each zero.
        self.assertEqual(scale[0, 1:].flatten().tolist(), [0.0, 0.0])
        self.assertEqual(codes[0, 1].unique().tolist(), [0])
        self.assertEqual(codes[0, 2].unique().tolist(), [8])

    def test_a_subnormal_block_quantizes_to_zero_like_xla(self):
        # XLA flushes a subnormal absmax to zero; without the flush 1 / scale overflows and the block becomes +-6 codes
        w = torch.zeros(1, 1, 256)
        w[0, 0, :4] = torch.tensor([1e-39, -1e-39, 2e-39, 0.0])
        codes, scale = quantize_fp4_e2m1_kblock(w, block_size=256)
        self.assertEqual(float(scale.sum()), 0.0)
        self.assertEqual(int((codes & 0x7).sum()), 0)  # every magnitude is zero
        self.assertEqual(
            int(codes[0, 0, 1]), 0x8
        )  # -1e-39 * 0 keeps its sign, as a signed zero does

    def test_scale_is_per_expert_k_block_and_output_channel(self):
        weight = torch.ones(2, 3, 512)
        weight[1, 2, 256:] = 12.0
        _, scale = quantize_fp4_e2m1_kblock(weight, block_size=256)
        self.assertEqual(tuple(scale.shape), (2, 3, 2))
        self.assertEqual(scale.dtype, torch.float32)
        want = torch.full((2, 3, 2), 1.0 / 6.0)
        want[1, 2, 1] = 2.0
        self.assertTrue(torch.equal(scale, want))

    @unittest.skipIf(jnp is None, "needs jax")
    def test_codes_and_scales_match_the_maxtext_reference_bitwise(self):
        """XLA computes MaxText's absmax / 6 as absmax * float32(1 / 6): a third of the scales differ from IEEE division."""
        gen = torch.Generator().manual_seed(0)
        weight = (torch.randn(3, 16, 1024, generator=gen) * 0.02).to(torch.bfloat16)
        # Exact ties after scaling: absmax 6 * s in the block, and values on thresholds.
        s = 0.0078125
        weight[0, 0, :8] = torch.tensor([6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) * s
        weight[0, 0, 8:256] = 0
        weight[1, 3, :256] = -0.0
        weight[2, 5, 256:512] = 0
        codes, scale = quantize_fp4_e2m1_kblock(weight, block_size=FP4_BLOCK_SIZE)
        want_codes, want_scale = _maxtext_codes(weight, FP4_BLOCK_SIZE)
        self.assertTrue(
            np.array_equal(scale.numpy().view(np.uint32), want_scale.view(np.uint32))
        )
        self.assertTrue(np.array_equal(codes.numpy(), want_codes))

    def test_refuses_k_not_a_multiple_of_the_block(self):
        with self.assertRaisesRegex(ValueError, "multiple of the block size 256"):
            quantize_fp4_e2m1_kblock(torch.ones(1, 2, 384), block_size=256)


class TestFp4KMajorLayout(unittest.TestCase):
    def test_packing_matches_the_dsv4_gmm_v2_packer(self):
        """Same nibble order, K-major transpose and scale layout as the packer gmm_v2 serves DSV4 from."""
        gen = torch.Generator().manual_seed(1)
        # No value rounds to -0 or sits on a tie, where the DSV4 packer differs (+0, ties down).
        magnitude = 0.3 + torch.rand(2, 24, 1024, generator=gen)
        sign = torch.randint(0, 2, (2, 24, 1024), generator=gen) * 2 - 1
        weight = magnitude * sign
        # Block absmax 1.5 makes the scale 0.25 under both absmax / 6 and absmax * float32(1 / 6).
        weight[..., ::512] = 1.5
        codes, scale = quantize_fp4_e2m1_kblock(weight, block_size=512)
        packed, scale_kn = pack_fp4_kmajor(codes, scale)
        want_packed, want_scale = _quantize_tpu_fp4_block512_kmajor(weight)
        self.assertEqual(tuple(packed.shape), (2, 512, 24))
        self.assertEqual(tuple(scale_kn.shape), (2, 2, 1, 24))
        self.assertTrue(torch.equal(scale_kn, want_scale))
        self.assertTrue(torch.equal(packed, want_packed))

    def test_dequantize_inverts_the_packing(self):
        gen = torch.Generator().manual_seed(2)
        weight = torch.randn(2, 8, 512, generator=gen)
        codes, scale = quantize_fp4_e2m1_kblock(weight, block_size=256)
        packed, scale_kn = pack_fp4_kmajor(codes, scale)
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        want = lut[codes.long()] * scale.repeat_interleave(256, dim=-1)
        self.assertTrue(torch.equal(dequantize_fp4_kmajor(packed, scale_kn), want))
        rel = (want - weight).abs().max() / weight.abs().max()
        self.assertLess(rel.item(), 1.0 / 6.0 + 1e-6)


class TestOnlineFp4MoeReload(unittest.TestCase):
    num_experts, inter, hidden = 4, 256, 512

    def setUp(self):
        env = patch.dict(os.environ, {_FP4_ENV: "1"})
        env.start()
        self.addCleanup(env.stop)
        saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
        saved_patched = set(HookRegistry._patched)
        saved_substituted = set(HookRegistry._substituted)
        # Every target hook_specs() patches, not only Fp8MoEMethod's: a wrapper
        # left on any of them is wrapped again by the next setUp's apply_hooks.
        saved_slots = _hook_target_slots()

        def _cleanup():
            HookRegistry._hooks.clear()
            HookRegistry._hooks.update(saved_hooks)
            HookRegistry._patched.clear()
            HookRegistry._patched.update(saved_patched)
            HookRegistry._substituted.clear()
            HookRegistry._substituted.update(saved_substituted)
            _restore_hook_target_slots(saved_slots)

        self.addCleanup(_cleanup)
        HookRegistry.reset()
        for target, hook, hook_type in hook_specs():
            HookRegistry.register(target, hook, hook_type)
        HookRegistry.apply_hooks()

    def _patches(self, *, runtime="channelwise"):
        fake_parallel = SimpleNamespace(pp_size=1, tp_rank=0)
        fake_runner_backend = SimpleNamespace(
            is_auto=lambda: True,
            is_cutlass=lambda: False,
            is_pallas_tpu_fused_rs=lambda: False,
        )
        self.fused_rs = MagicMock(
            side_effect=lambda layer: _prepare_fp8_fused_rs(
                layer, allow_no_combine=False
            )
        )
        return (
            patch.object(
                fp8_mod, "get_moe_runner_backend", return_value=fake_runner_backend
            ),
            patch("sglang_tpu.fp8_moe.get_parallel", return_value=fake_parallel),
            patch(
                "sglang_tpu.rl.online_fp8_moe.get_parallel", return_value=fake_parallel
            ),
            patch(
                "sglang_tpu.rl.online_fp4_moe.current_platform",
                SimpleNamespace(get_available_memory=lambda: (1024**3, 0)),
            ),
            patch("torch.accelerator.synchronize"),
            patch("sglang_tpu.fp8_moe._get_tpu_fp8_runtime", return_value=runtime),
            patch(
                "sglang.srt.layers.moe.get_moe_runner_backend",
                return_value=fake_runner_backend,
            ),
            patch("sglang_tpu.fp8_moe_fused_rs.prepare_fp8_fused_rs", self.fused_rs),
        )

    def _online_layer(self, method):
        layer = nn.Module()
        layer.quant_method = method
        layer.num_local_experts = self.num_experts
        e, i, h = self.num_experts, self.inter, self.hidden
        for name, shape in (("w13_weight", (e, 2 * i, h)), ("w2_weight", (e, h, i))):
            param = nn.Parameter(
                torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False
            )
            param.weight_loader = _loader_fn
            layer.register_parameter(name, param)
        layer.register_parameter(
            "w13_weight_scale", nn.Parameter(torch.ones(e, 2), requires_grad=False)
        )
        layer.register_parameter(
            "w2_weight_scale", nn.Parameter(torch.ones(e), requires_grad=False)
        )
        layer.dispatcher = MagicMock()
        return layer

    def _checkpoint(self, seed):
        gen = torch.Generator().manual_seed(seed)
        e, i, h = self.num_experts, self.inter, self.hidden
        return (
            (torch.randn(e, 2 * i, h, generator=gen) * 0.02).to(torch.bfloat16),
            (torch.randn(e, h, i, generator=gen) * 0.02).to(torch.bfloat16),
        )

    def _load(self, layer, checkpoint):
        for name, tensor in zip(("w13_weight", "w2_weight"), checkpoint):
            param = getattr(layer, name)
            param.weight_loader(param, tensor)

    def _assert_fp4_of(self, layer, checkpoint):
        for name, bf16 in zip(("w13_weight", "w2_weight"), checkpoint):
            want = pack_fp4_kmajor(
                *quantize_fp4_e2m1_kblock(bf16, block_size=FP4_BLOCK_SIZE)
            )
            self.assertTrue(torch.equal(getattr(layer, name).data, want[0]), name)
            self.assertTrue(
                torch.equal(getattr(layer, f"{name}_scale").data, want[1]), name
            )

    def test_startup_and_reload_quantize_bf16_experts_to_fp4_in_the_same_parameters(
        self,
    ):
        cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
        with enter_patches(self._patches()):
            method = Fp8MoEMethod(cfg)
            method._aiter_moe_quant_type = lambda: None
            layer = self._online_layer(method)
            first = self._checkpoint(seed=0)
            self._load(layer, first)
            method.process_weights_after_loading(layer)

            e, i, h = self.num_experts, self.inter, self.hidden
            self.assertEqual(layer.w13_weight.dtype, torch.uint8)
            self.assertEqual(tuple(layer.w13_weight.shape), (e, h // 2, 2 * i))
            self.assertEqual(tuple(layer.w2_weight.shape), (e, i // 2, h))
            self.assertEqual(
                tuple(layer.w13_weight_scale.shape), (e, h // 256, 1, 2 * i)
            )
            self.assertEqual(tuple(layer.w2_weight_scale.shape), (e, i // 256, 1, h))
            self.assertEqual(layer.w2_weight_scale.dtype, torch.float32)
            self._assert_fp4_of(layer, first)
            # Packed FP4 runs on gmm_v2, not FP8 fused-RS.
            self.assertFalse(method.handles_moe_reduction)
            self.assertIn("packed-FP4", layer._tpu_fused_rs_unsupported_reason)
            quant_config = layer.dispatcher.set_quant_config.call_args.args[0]
            self.assertIs(quant_config["weight_dtype"], torch.float4_e2m1fn_x2)

            params = [
                getattr(layer, n)
                for n in (
                    "w13_weight",
                    "w2_weight",
                    "w13_weight_scale",
                    "w2_weight_scale",
                )
            ]
            DefaultModelLoader.restore_weights_before_loading(
                layer, torch.device("cpu")
            )
            self.assertEqual(tuple(layer.w13_weight.shape), (e, 2 * i, h))
            self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)
            self.assertEqual(tuple(layer.w2_weight_scale.shape), (e,))

            fresh = self._checkpoint(seed=1)
            self._load(layer, fresh)
            method.process_weights_after_loading(layer)

        for param, name in zip(
            params, ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
        ):
            self.assertIs(getattr(layer, name), param, name)
        self._assert_fp4_of(layer, fresh)
        self.assertEqual(self.fused_rs.call_count, 2)

    def test_reload_that_skips_an_fp4_expert_weight_fails(self):
        cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
        with enter_patches(self._patches()):
            method = Fp8MoEMethod(cfg)
            method._aiter_moe_quant_type = lambda: None
            layer = self._online_layer(method)
            self._load(layer, self._checkpoint(seed=0))
            method.process_weights_after_loading(layer)
            DefaultModelLoader.restore_weights_before_loading(
                layer, torch.device("cpu")
            )
            w13, _ = self._checkpoint(seed=1)
            layer.w13_weight.weight_loader(layer.w13_weight, w13)
            with self.assertRaisesRegex(RuntimeError, "did not fully write"):
                check_reload_complete_around_postprocess(
                    lambda: method.process_weights_after_loading(layer)
                )

    def test_switch_off_keeps_fp8_experts(self):
        cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
        patches = self._patches()
        self.fused_rs.side_effect = lambda layer: False
        with patch.dict(os.environ, {_FP4_ENV: "0"}), enter_patches(patches):
            with patch(
                "sglang_tpu.rl.online_fp8_moe.current_platform",
                SimpleNamespace(get_available_memory=lambda: (1024**3, 0)),
            ):
                method = Fp8MoEMethod(cfg)
                method._aiter_moe_quant_type = lambda: None
                layer = self._online_layer(method)
                self._load(layer, self._checkpoint(seed=0))
                method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.dtype, torch.float8_e4m3fn)

    def test_refuses_moe_layers_that_are_not_online_channelwise(self):
        block = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with enter_patches(self._patches()):
            method = Fp8MoEMethod(block)
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ONLINE_FP4_EXPERTS=1 needs"
            ):
                method.process_weights_after_loading(self._online_layer(method))
        with enter_patches(self._patches(runtime="blockwise")):
            method = Fp8MoEMethod(Fp8Config(is_checkpoint_fp8_serialized=False))
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_ONLINE_FP4_EXPERTS=1 needs"
            ):
                method.process_weights_after_loading(self._online_layer(method))

    def test_refuses_a_per_rank_intermediate_that_is_not_a_block_multiple(self):
        self.inter = 128
        cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
        with enter_patches(self._patches()):
            method = Fp8MoEMethod(cfg)
            layer = self._online_layer(method)
            with self.assertRaisesRegex(
                ValueError, "w2_weight: online FP4 experts need K = 128"
            ):
                method.process_weights_after_loading(layer)

    def test_startup_args_check(self):
        validate_online_fp4_experts_args(
            quantization="fp8", tpu_fp8_runtime="channelwise"
        )
        for quantization, runtime in ((None, "channelwise"), ("fp8", "blockwise")):
            with self.assertRaisesRegex(ValueError, "--quantization fp8"):
                validate_online_fp4_experts_args(
                    quantization=quantization, tpu_fp8_runtime=runtime
                )
        with patch.dict(os.environ, {_FP4_ENV: "0"}):
            validate_online_fp4_experts_args(
                quantization=None, tpu_fp8_runtime="blockwise"
            )


class TestOnlineFp4MoeReloadHookCleanup(unittest.TestCase):
    """Running a reload test twice in one process leaves every hook target as it was."""

    def test_cleanup_restores_the_unwrapped_original_of_every_hook_target(self):
        before = _hook_target_slots()
        resolved_before = [getattr(owner, attr) for owner, attr, _, _ in before]
        for run in range(2):
            case = TestOnlineFp4MoeReload("test_switch_off_keeps_fp8_experts")
            result = unittest.TestResult()
            case.run(result)
            self.assertTrue(result.wasSuccessful(), result.errors + result.failures)
            for (owner, attr, owned, raw), original in zip(before, resolved_before):
                with self.subTest(run=run, target=f"{owner.__name__}.{attr}"):
                    self.assertIs(getattr(owner, attr), original)
                    if owned:
                        self.assertIs(owner.__dict__[attr], raw)
                    else:
                        self.assertNotIn(attr, owner.__dict__)

    def test_setup_hooks_every_target(self):
        before = _hook_target_slots()
        case = TestOnlineFp4MoeReload("test_switch_off_keeps_fp8_experts")
        case.setUp()
        try:
            for owner, attr, _, raw in before:
                with self.subTest(target=f"{owner.__name__}.{attr}"):
                    self.assertIn(attr, owner.__dict__)
                    self.assertIsNot(owner.__dict__[attr], raw)
        finally:
            case.doCleanups()


def enter_patches(patches):
    from contextlib import ExitStack

    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack


if __name__ == "__main__":
    unittest.main()
