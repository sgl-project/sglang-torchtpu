# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 video VAE's quality-gated TPU fast path
(sglang_tpu minimax_h3/vae_opt.py). Off TPU the fused blocks run the kernels'
PyTorch references (minimax_h3_vae_reference) in place of the TPU ops."""

import contextlib
import copy
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.managers.memory_managers import layerwise_offload
from sglang.multimodal_gen.runtime.models.vaes import fast_path_gate
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import minimax_h3_vae_reference as ref  # noqa: E402
import test_diffusion_tpu_minimax_h3_decode as dec  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import vae_opt as vo  # noqa: E402

FUSED = dict(
    SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True,
    SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS=True,
)


def _install(vae, **flags):
    with contextlib.ExitStack() as stack:
        for name, value in flags.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        return vo.install(vae)


def _vae(num_layers=2, heads=4, **flags):
    """The tiny H3 video VAE with 64-wide heads (256 wide at 4 heads, the
    fused kernels' granule), fp16 block linears, the fast path installed."""
    vae = dec._tiny_video_vae(num_layers, dim_head=64, heads=heads)
    vae.decoder.prepare_autocast_linear_weights(torch.float16)
    if flags:
        _install(vae, **flags)
    return vae


def _reference_ops():
    """The fused ops' arithmetic as the PyTorch references, off TPU."""
    return patch.object(vo, "_fused_ops", tuple(ref.OPS))


def _rel_l2(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def _decode(vae, z, *, gate=True, dtype=torch.float16, enabled=True):
    with (
        fast_path_gate.use_vae_fast_path(vae, gate),
        torch.no_grad(),
        torch.autocast("cpu", dtype=dtype, enabled=enabled),
    ):
        return vae.decode(z)


class _Case(CustomTestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self._state = (vo._fused_ops, vo._stage_room, dict(vo._fused_decoders))

    def tearDown(self):
        vo._fused_ops, vo._stage_room = self._state[:2]
        vo._fused_decoders.clear()
        vo._fused_decoders.update(self._state[2])
        vo._warned.clear()


class TestInstall(_Case):
    def test_flags_install_a_gate_of_its_own(self):
        vae = _vae()
        self.assertIsNone(vo.install(vae))
        self.assertNotIn("decode", vars(vae))
        path = _install(vae, SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True)
        self.assertIs(fast_path_gate._VAE_FAST_PATH_GATES[vae], path.gate)
        self.assertIsNot(path.gate, vae._sgl_gate)
        with fast_path_gate.use_vae_fast_path(vae, True):
            self.assertTrue(path.gate.enabled)
            self.assertIs(vo.fast_path_of(vae), path)
            # The stock tiled decode keeps one tile and window a forward.
            self.assertEqual(vae._batch_caps(), (1, 1))
        self.assertIsNone(vo.fast_path_of(vae))

    def test_platform_installs_the_schedule_and_the_fast_path(self):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        vae = dec._tiny_video_vae()
        with tpu_envs.SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS.override(True):
            TpuOOTPlatform.optimize_vae(vae)
        self.assertIsNone(vars(vae)["_tpu_flat_state"])  # minimax_h3/decode.py
        self.assertIs(vars(vae)["decode"].__func__, vo.routed_decode)


class TestQualityGate(_Case):
    def test_exact_requests_keep_the_module_path(self):
        torch.manual_seed(31)
        z = torch.randn(1, 24, 7, 16, 16)
        stock = _vae()
        vae = _vae(**FUSED)
        with _reference_ops():
            exact = _decode(vae, z, gate=False)
            fast = _decode(vae, z, gate=True)
        self.assertTrue(torch.equal(exact, _decode(stock, z, gate=False)))
        self.assertFalse(torch.equal(fast, exact))
        self.assertLess(float((fast - exact).abs().max()), 5e-3)


class TestFp32Projections(_Case):
    def _decode_seen(self, vae, z, gate):
        seen = {}
        decoder = vae.decoder
        handles = [
            module.register_forward_hook(
                lambda module, inputs, output, name=name: seen.update(
                    {name: (inputs[0], output)}
                )
            )
            for name, module in (
                ("x_embedder", decoder.x_embedder),
                ("proj_out", decoder.proj_out),
                ("to_qkv", decoder.transformer_blocks[0].attn.to_qkv),
            )
        ]
        try:
            output = _decode(vae, z, gate=gate)
        finally:
            for handle in handles:
                handle.remove()
        return output, seen

    def test_projections_run_outside_autocast_in_gated_decodes(self):
        torch.manual_seed(22)
        z = torch.randn(1, 24, 7, 16, 16)
        reference = dec._tiny_video_vae(2, dim_head=64, heads=4)
        with torch.no_grad():
            fp32 = reference.decode(z)
        vae = _vae(SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True)
        on_out, on = self._decode_seen(vae, z, True)
        off_out, off = self._decode_seen(vae, z, False)
        for name in ("x_embedder", "proj_out"):
            module = getattr(vae.decoder, name)
            # Gate off: fp16 operands under the decode's autocast (the module path).
            self.assertEqual(off[name][1].dtype, torch.float16, name)
            inputs, output = on[name]
            self.assertEqual(output.dtype, torch.float32, name)
            self.assertTrue(
                torch.equal(
                    output, F.linear(inputs.float(), module.weight, module.bias)
                )
            )
        # The blocks keep the fp16 autocast.
        self.assertEqual(on["to_qkv"][1].dtype, torch.float16)
        error = {
            k: float((o - fp32).pow(2).mean())
            for k, o in (("on", on_out), ("off", off_out))
        }
        self.assertLess(error["on"], error["off"])


def _fused_block(tokens=300, batch=2, seed=60):
    """A 256-wide decoder block (4 heads of 64) with fp16 linears and held
    int16 operands (off TPU, held split by the reference split), an f32
    residual and NeoX tables (48 of 64 lanes)."""
    vae = _vae(1)
    _install(vae, **FUSED)
    block = vae.decoder.transformer_blocks[0]
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in (block.norm1.weight, block.norm2.weight, block.scale1, block.scale2):
            p.copy_(1 + 0.2 * torch.randn(256, generator=generator))
        for linear in vo._block_linears(vae.decoder):
            linear.bias.copy_(0.1 * torch.randn(linear.bias.shape, generator=generator))
    with _reference_ops():
        vo._hold_fused_operands(vae, None)  # off device: no latent needed
    angles = torch.randn(1, tokens, 1, 24, generator=generator) * 3
    rope = tuple(f(torch.cat([angles] * 2, -1)).half() for f in (torch.cos, torch.sin))
    return vae, block, torch.randn(batch, tokens, 256, generator=generator) * 3, rope


class TestFusedBlocks(_Case):
    def test_operands_are_held_in_buffers_of_their_own(self):
        """The int16 operands are computed, not cloned (on TPU a clone of an
        fp16 tensor's int16 view stays a view, which every block program call
        copies again); a non-split fp16 weight then views its buffer."""
        vae = _vae(1)
        _install(vae, **FUSED)
        linears = vo._block_linears(vae.decoder)
        before = {
            m: (m.weight.detach().clone(), m.bias.detach().clone()) for m in linears
        }
        with (
            _reference_ops(),
            patch.object(torch.Tensor, "clone", side_effect=AssertionError("clone")),
        ):
            self.assertTrue(vo._hold_fused_operands(vae, None))
        block = vae.decoder.transformer_blocks[0]
        qkv = block.attn.to_qkv
        for m, (weight, bias) in before.items():
            bits, held = m.h3_bias_bits, m.h3_weight_bits
            if m is block.attn.to_out:  # held int16; the fp16 weight views it
                self.assertTrue(torch.equal(held.view(torch.float16), weight))
                storages = (t.untyped_storage().data_ptr() for t in (held, m.weight))
                self.assertEqual(*storages)
            else:  # to_qkv, w1, w2: held split off device
                self.assertEqual(held.dim(), 3)
                self.assertTrue(
                    torch.equal(held, ref.split_weight(weight.view(torch.int16)))
                )
            if m is qkv:  # rows q, k, v of each head's 3 x 64, then zeros
                bias = bias.view(4, 3, 64).transpose(0, 1).reshape(3, -1)
                bias = torch.cat([bias, bias.new_zeros(5, bias.shape[1])])
            rows = 8 if m is qkv else 1
            self.assertTrue(torch.equal(bits.view(torch.float16), bias.view(rows, -1)))

    def test_block_is_more_precise_than_the_stock_fp16_block(self):
        _, block, h, rope = _fused_block(tokens=304)
        reference = copy.deepcopy(block).double()
        for m in (
            reference.attn.to_qkv,
            reference.attn.to_out,
            reference.ff.w1,
            reference.ff.w2,
        ):
            m.forward = types.MethodType(torch.nn.Linear.forward, m)
        with torch.no_grad():
            exact = reference(h.double(), tuple(t.double() for t in rope)) - h.double()
            with torch.autocast("cpu", dtype=torch.float16):
                stock = type(block).forward(block, h, rope) - h
            with _reference_ops():
                fused = vo.fused_block(block, h, rope) - h
        self.assertEqual(fused.dtype, torch.float32)
        # The stock block rounds to fp16 13 times; the fused block once.
        self.assertLess(_rel_l2(fused, exact), 0.5 * _rel_l2(stock, exact))

    def test_decode_routes_the_blocks_and_holds_operands_once(self):
        torch.manual_seed(61)
        z = torch.randn(2, 24, 7, 16, 16)
        reference = dec._tiny_video_vae(2, dim_head=64, heads=4)
        with torch.no_grad():
            fp32 = reference.decode(z)
        projections = _vae(SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True)
        today = _decode(projections, z)
        vae = _vae(**FUSED)
        with (
            _reference_ops(),
            patch.object(vo, "fused_block", wraps=vo.fused_block) as fused_block,
        ):
            fused = _decode(vae, z)
        self.assertEqual(fused_block.call_count, 2)  # one a block
        self.assertLess(float((fused - today).abs().max()), 5e-3)
        self.assertLessEqual(
            float((fused - fp32).pow(2).mean()), float((today - fp32).pow(2).mean())
        )
        self.assertFalse(vo._fused_active)
        # Operands are made once, and again when a weight changes.
        qkv = vae.decoder.transformer_blocks[0].attn.to_qkv
        held = qkv.h3_weight_bits
        with _reference_ops():
            self.assertTrue(torch.equal(_decode(vae, z), fused))
            self.assertIs(qkv.h3_weight_bits, held)
            with torch.no_grad():
                qkv.weight.mul_(2)
            _decode(vae, z)
        self.assertTrue(
            torch.equal(
                qkv.h3_weight_bits, ref.split_weight(qkv.weight.view(torch.int16))
            )
        )
        # Gated decodes keep the module path off TPU without the ops, for a
        # decoder the flash bound does not hold for, under bf16 or no autocast,
        # past the flash kernel's tokens, offloaded, or with a bias missing.
        narrow = dec._tiny_video_vae(2)
        _install(narrow, SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS=True)
        _install(reference, SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS=True)  # fp32 weights
        w2 = reference.decoder.transformer_blocks[0].ff.w2
        offloaded = patch.object(
            layerwise_offload, "is_layerwise_offloaded_module", return_value=True
        )
        for case, autocast, setup in (
            (reference, {}, patch.object(vo, "_fused_ops", None)),
            (narrow, {}, contextlib.nullcontext()),
            (reference, {"dtype": torch.bfloat16}, contextlib.nullcontext()),
            (reference, {"enabled": False}, contextlib.nullcontext()),
            (reference, {}, patch.object(vo, "FLASH_MAX_TOKENS", 1024)),
            (reference, {}, offloaded),
            (reference, {}, patch.object(w2, "bias", None)),
        ):
            with (
                _reference_ops(),
                setup,
                patch.object(vo, "fused_block", wraps=vo.fused_block) as fused_block,
            ):
                stock = _decode(case, z, gate=False, **autocast)
                self.assertTrue(torch.equal(_decode(case, z, **autocast), stock))
            self.assertEqual(fused_block.call_count, 0)

    def test_no_room_for_an_int16_copy_keeps_the_stock_blocks(self):
        torch.manual_seed(62)
        z = torch.randn(1, 24, 7, 16, 16)
        vae = _vae(**FUSED)
        qkv = vae.decoder.transformer_blocks[0].attn.to_qkv
        qkv.weight.data = qkv.weight.data.float()  # an fp16 weight needs no copy
        with (
            _reference_ops(),
            patch.object(vo, "free_device_bytes", return_value=1 << 30),
            patch.object(vo, "peak_headroom_bytes", return_value=1 << 30),
            patch.object(vo.logger, "warning") as warning,
            patch.object(vo, "fused_block", wraps=vo.fused_block) as fused_block,
        ):
            _decode(vae, z)
        self.assertEqual(fused_block.call_count, 0)
        self.assertIn("int16 copies", warning.call_args.args[0])

    def test_weight_splits_wait_for_room_under_a_stage_peak(self):
        """On a device the weights stay int16 (split in the kernels or in each
        block program) until a decode stage's peak has left room for their
        bf16 hi and lo; every form gives the same output."""
        torch.manual_seed(63)
        z = torch.randn(1, 24, 7, 16, 16)
        vae = _vae(**FUSED)
        blocks = vae.decoder.transformer_blocks
        targets = [m for b in blocks for m in (b.attn.to_qkv, b.ff.w1, b.ff.w2)]
        extra = sum(4 * m.weight.numel() for m in targets)
        need = extra + vo.SPLIT_RESERVE_BYTES

        def decode(headroom, free):
            for m in targets:
                m._h3_bits_key = None  # held again under these readings
            with (
                _reference_ops(),
                patch.object(vo, "peak_headroom_bytes", return_value=headroom),
                patch.object(vo, "free_device_bytes", return_value=free),
            ):
                output = _decode(vae, z)
            held = {m.h3_weight_bits.dim() for m in targets}
            in_graph = {m._h3_split_in_graph for m in targets}
            return output, held, in_graph

        first, held, _ = decode(None, None)  # off device: held split
        self.assertEqual(held, {3})
        call = vo.unit_call_bytes(vae, z)  # the planned decoder call
        # No stage yet: room beside one decoder call.
        self.assertEqual(decode(need + call, None)[1], {3})
        self.assertEqual(decode(need, None)[1], {2})
        # A stage that left too little keeps them int16; enough room splits them.
        vo._stage_room = need - 1
        self.assertEqual(decode(need, None)[1], {2})
        vo._stage_room = None
        with patch.object(vo, "peak_headroom_bytes", return_value=need):
            vo.note_stage_room(vae)
        self.assertEqual(vo._stage_room, need)
        output, held, in_graph = decode(need, None)
        self.assertEqual(held, {3})
        self.assertTrue(torch.equal(output, first))
        # A stage measured with the split held counts it back.
        with patch.object(vo, "peak_headroom_bytes", return_value=need - extra):
            vo.note_stage_room(vae)
        self.assertEqual(vo._stage_room, need)
        # Int16 weights split in each block program where free memory takes
        # one block's copies, else in the kernels: the same output.
        vo._stage_room = need - 1
        for free, split in ((16 << 30, True), (1 << 30, False)):
            output, held, in_graph = decode(need, free)
            self.assertEqual((held, in_graph), ({2}, {split}))
            self.assertTrue(torch.equal(output, first))


class TestStageHook(_Case):
    def test_stage_room_is_noted_after_the_stage_even_if_it_raises(self):
        stage = SimpleNamespace(video_vae=object())
        with patch.object(vo, "note_stage_room") as note:
            self.assertEqual(
                vo.note_stage_room_after(lambda *a: "out", stage, None, None), "out"
            )
            with self.assertRaises(RuntimeError):
                vo.note_stage_room_after(
                    lambda *a: (_ for _ in ()).throw(RuntimeError("planted")),
                    stage,
                    None,
                    None,
                )
        self.assertEqual(
            [c.args[0] for c in note.call_args_list], [stage.video_vae] * 2
        )

    def test_registered_with_the_fused_blocks_only(self):
        from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry
        from sglang_tpu.multimodal_gen import hooks

        for on, extra in ((False, 0), (True, 1)):
            with (
                tpu_envs.SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS.override(on),
                patch.object(HookRegistry, "register") as register,
            ):
                hooks.register()
            targets = [c.args[0] for c in register.call_args_list]
            self.assertEqual(len(targets), extra)
        self.assertTrue(targets[-1].endswith("MiniMaxH3DecodingStage.forward"))


if __name__ == "__main__":
    unittest.main()
