# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 video VAE's quality-gated TPU fast path
(sglang_tpu minimax_h3/vae_opt.py). Off TPU the fused blocks run the kernels'
PyTorch references (minimax_h3_vae_reference) in place of the TPU ops."""

import contextlib
import copy
import os
import sys
import threading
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
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=180,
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
        # Batched calls are sized for the blocks the last gated decode ran.
        unit = vo.unit_call_bytes(vae, z)
        self.assertEqual(unit, vo.unit_call_bytes(vae, z, fused=True))
        self.assertLess(unit, vo.unit_call_bytes(vae, z, fused=False))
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
                unit = vo.unit_call_bytes(case, z)
                self.assertEqual(unit, vo.unit_call_bytes(case, z, fused=False))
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
        vae = _vae(**FUSED, SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=2)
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
        unit = vo.unit_call_bytes(vae, z)
        # No stage yet: room beside the planned decoder call, two units.
        self.assertEqual(decode(need + 2 * unit, None)[1], {3})
        self.assertEqual(decode(need + 2 * unit - 1, None)[1], {2})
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
        # Decided as the operands are held: a decode that holds nothing new
        # keeps it, whatever memory is free (compiled blocks guard on it).
        with (
            _reference_ops(),
            patch.object(vo, "peak_headroom_bytes", return_value=need),
            patch.object(vo, "free_device_bytes", return_value=16 << 30),
        ):
            self.assertTrue(torch.equal(_decode(vae, z), first))
        self.assertEqual({m._h3_split_in_graph for m in targets}, {False})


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


def _compiling(backend="aot_eager"):
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return patch.object(current_platform, "get_compile_backend", return_value=backend)


class TestBlockCompile(_Case):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def test_decoder_block_traces_as_one_graph(self):
        import torch._dynamo as dynamo

        vae = dec._tiny_video_vae(num_layers=2)
        block = vae.decoder.transformer_blocks[0]
        hidden = torch.randn(1, 64 + 5, 32)
        rope = vae.decoder.pos_embed(torch.zeros(1, 69, 3))
        for autocast in (False, True):
            dynamo.reset()
            with (
                torch.no_grad(),
                torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
            ):
                explained = dynamo.explain(block)(hidden, rope)
            self.assertEqual(explained.graph_count, 1, explained.break_reasons)
            self.assertEqual(explained.graph_break_count, 0)

    def test_gated_decodes_run_the_compiled_blocks(self):
        torch.manual_seed(9)
        z = torch.randn(1, 24, 7, 16, 16)
        vae = _vae(**FUSED)
        eager = _vae(**FUSED)
        compiled = _vae(**FUSED, SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE=True)
        with _reference_ops(), _compiling():
            want = _decode(eager, z)
            got = _decode(compiled, z)
            path = compiled._sgl_tpu_fast_path
            self.assertEqual(len(path.compiled_blocks), 2)
            # The compiled blocks hold the fused path: the same frames.
            self.assertTrue(torch.equal(got, want))
            # "exact" requests keep the eager module path.
            calls = [
                unittest.mock.MagicMock(side_effect=AssertionError("compiled"))
            ] * 2
            with patch.object(path, "compiled_blocks", calls):
                exact = _decode(compiled, z, gate=False)
            self.assertEqual(calls[0].call_count, 0)
            self.assertTrue(torch.equal(exact, _decode(vae, z, gate=False)))

    def test_a_shape_past_the_recompile_limit_keeps_the_compiled_blocks(self):
        """A decoder call of a new shape at dynamo's recompile limit runs its
        blocks eagerly instead of raising: no compiled block is dropped."""
        vae = _vae(**FUSED, SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE=True)
        path = vae._sgl_tpu_fast_path
        with (
            _reference_ops(),
            _compiling(),
            torch._dynamo.config.patch(recompile_limit=1),
            patch.object(vo.logger, "warning") as warning,
        ):
            for units in (1, 2, 3):
                _decode(vae, torch.randn(units, 24, 7, 16, 16))
                self.assertEqual(len(path.compiled_blocks or ()), 2, units)
        self.assertEqual(warning.call_count, 0)

    def test_failed_compiled_call_reruns_eagerly(self):
        torch.manual_seed(10)
        z = torch.randn(1, 24, 7, 16, 16)
        eager = _decode(_vae(SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True), z)

        def broken(gm, example_inputs):
            raise RuntimeError("planted compile failure")

        vae = _vae(
            SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=True,
            SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE=True,
        )
        with _compiling(broken), patch.object(vo.logger, "warning") as warning:
            self.assertTrue(torch.equal(_decode(vae, z), eager))
        self.assertIsNone(vae._sgl_tpu_fast_path.compiled_blocks)
        self.assertIn("decoding eagerly", warning.call_args.args[0])
        # An error the eager blocks raise too keeps the compiles.
        path = vae._sgl_tpu_fast_path
        failing = [lambda h, rope: (_ for _ in ()).throw(RuntimeError("compiled"))] * 2
        path.compiled_blocks = failing
        with patch.object(
            type(vae.decoder),
            "forward_transformer_blocks",
            side_effect=RuntimeError("eager too"),
        ):
            with self.assertRaisesRegex(RuntimeError, "eager too"):
                _gated_blocks(vae)
        self.assertIs(path.compiled_blocks, failing)
        # So does one the eager rerun raises where its output is waited on
        # (torch_tpu defers it).
        eager_output, waited = torch.ones(2), []

        def deferred_failure(output):
            waited.append(output)
            raise RuntimeError("eager at the wait")

        with (
            patch.object(
                type(vae.decoder),
                "forward_transformer_blocks",
                return_value=eager_output,
            ),
            patch.object(vo, "_wait_for", deferred_failure),
        ):
            with self.assertRaisesRegex(RuntimeError, "eager at the wait"):
                _gated_blocks(vae)
        self.assertEqual(len(waited), 1)
        self.assertIs(waited[0], eager_output)
        self.assertIs(path.compiled_blocks, failing)

    def test_compiled_block_holds_only_the_kernels(self):
        """The fused calls take held weights and each other's outputs: no dtype
        view, cast, copy or pad between them in a compiled block."""
        import torch._dynamo as dynamo

        _, block, h, rope = _fused_block(tokens=304)
        ops = tuple(dynamo.allow_in_graph(lambda *a, f=f: f(*a)) for f in ref.OPS)
        graphs = []

        def backend(gm, inputs):
            graphs.append(gm)
            return gm.forward

        rope = (*rope, vo.fused_tables(rope, 304))  # made once a decoder call
        for in_graph in (False, True):
            for m in (block.attn.to_qkv, block.ff.w1, block.ff.w2):
                if in_graph:  # int16 weights split in the block program
                    m.register_buffer(
                        "h3_weight_bits", vo._bits(m.weight), persistent=False
                    )
                m._h3_split_in_graph = in_graph
            with (
                patch.object(vo, "_fused_ops", ops),
                patch.object(vo, "_fused_active", True),
            ):
                dynamo.reset()
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
                    torch.compile(block, backend=backend, fullgraph=True)(h, rope)
            dynamo.reset()
            nodes = [n for n in graphs[-1].graph.nodes if n.op.startswith("call_")]
            splits = 3 if in_graph else 0
            self.assertEqual(sum(n.target is ops[4] for n in nodes), splits)
            self.assertEqual(sum(n.target in ops for n in nodes), 5 + splits)
            others = [n for n in nodes if n.target not in ops]
            names = {getattr(n.target, "__name__", n.target) for n in others}
            self.assertLessEqual(names, {"getitem"}, names)
            for node in others:  # views of shape only, never of dtype
                self.assertFalse(any(isinstance(a, torch.dtype) for a in node.args))

    def test_layerwise_offloaded_vae_is_not_compiled(self):
        vae = _vae(SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE=True)
        with patch(
            "sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload.is_layerwise_offloaded_module",
            return_value=True,
        ):
            vo._compile_blocks(vae, vae._sgl_tpu_fast_path)
        self.assertIsNone(vae._sgl_tpu_fast_path.compiled_blocks)
        self.assertTrue(vae._sgl_tpu_fast_path.compile_tried)


def _gated_blocks(vae):
    with fast_path_gate.use_vae_fast_path(vae, True):
        return vo._run_blocks(vae.decoder, torch.zeros(1), None)


def _stub_decode(vae, z):
    """vae.decode's output shape from elementwise mul/add only: batch-invariant
    (bit-identical in any batch), so batched decodes must match exactly."""
    x = z[:, :3] * 0.7 + z[:, 3:6] * z[:, 6:9]
    return (
        x.repeat_interleave(4, dim=2)
        .repeat_interleave(16, dim=3)
        .repeat_interleave(16, dim=4)
    )


class _CallLog:
    """The stock vae.decode replaced by :func:`_stub_decode`, recording each
    call's units; ``fail_batched`` raises on the first call of several units."""

    def __init__(self, fail_batched=False):
        self.sizes: list[int] = []
        self.fail_batched = fail_batched
        self.lock = threading.Lock()

    def __call__(self, vae, z):
        with self.lock:
            if self.fail_batched and z.shape[0] > 1:
                self.fail_batched = False
                raise RuntimeError("planted batched failure")
            self.sizes.append(int(z.shape[0]))
        return _stub_decode(vae, z)

    def patch(self):
        return patch.object(MiniMaxH3VideoVAE, "decode", lambda vae, z: self(vae, z))


class _BatchCase(_Case):
    def setUp(self):
        super().setUp()
        vo._batch_failed.clear()

    def tearDown(self):
        vo._batch_failed.clear()
        super().tearDown()


class TestUnitCalls(_BatchCase):
    def test_call_sizes_are_near_equal_and_capped(self):
        self.assertEqual(vo.call_sizes(14, 4), [4, 4, 3, 3])
        self.assertEqual(vo.call_sizes(7, 4), [4, 3])
        self.assertEqual(vo.call_sizes(3, 4), [3])
        self.assertEqual(vo.call_sizes(0, 4), [])
        for count in range(1, 40):
            for cap in range(1, 9):
                sizes = vo.call_sizes(count, cap)
                self.assertEqual(sum(sizes), count)
                self.assertLessEqual(max(sizes), cap)
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def _calls(self, count, cap, fail_batched=False):
        vae = dec._tiny_video_vae()
        torch.manual_seed(11)
        latents = [torch.randn(1, 24, 7, 16, 16) for _ in range(count)]
        log = _CallLog(fail_batched)
        with log.patch(), torch.no_grad():
            calls = list(vo.unit_calls(vae, latents, cap))
        starts = [start for start, _ in calls]
        lengths = [int(out.shape[0]) for _, out in calls]
        self.assertEqual(starts, [sum(lengths[:i]) for i in range(len(starts))])
        singles = torch.cat([_stub_decode(vae, latent) for latent in latents])
        self.assertTrue(torch.equal(torch.cat([out for _, out in calls]), singles))
        return log.sizes

    def test_units_decode_in_order_in_capped_calls(self):
        self.assertEqual(self._calls(14, 4), [4, 4, 3, 3])
        self.assertEqual(self._calls(3, 1), [1, 1, 1])

    def test_free_memory_caps_a_call(self):
        vae = dec._tiny_video_vae()
        per_unit = vo.unit_call_bytes(vae, torch.zeros(1, 24, 7, 16, 16))
        reserve = vo.DECODE_CALL_RESERVE_BYTES
        for free, sizes in (
            (None, [4, 4, 3, 3]),
            (reserve + 4 * per_unit, [4, 4, 3, 3]),
            (reserve + 2 * per_unit + per_unit // 2, [2] * 7),
            (reserve + per_unit, [1] * 14),
        ):
            vo._warned.clear()
            with (
                patch.object(vo, "free_device_bytes", return_value=free),
                patch.object(vo.logger, "warning") as warning,
            ):
                self.assertEqual(self._calls(14, 4), sizes, free)
            self.assertEqual(warning.call_count, int(max(sizes) < 4), free)

    def test_failed_batched_call_redoes_units_and_ends_batching(self):
        vae = _vae(SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=4)
        with fast_path_gate.use_vae_fast_path(vae, True):
            self.assertEqual(vo.decode_batch_units(vae), 4)
            with patch.object(vo.logger, "warning") as warning:
                sizes = self._calls(7, 4, fail_batched=True)
            # The failed call of 4 raised before it ran; then unit by unit.
            self.assertEqual(sizes, [1] * 7)
            self.assertEqual(vo.decode_batch_units(vae), 1)
        self.assertIn("unit by unit", warning.call_args.args[0])
        vo._batch_failed.clear()
        # "exact" requests decode one unit a call.
        self.assertEqual(vo.decode_batch_units(vae), 1)

    def test_error_raised_waiting_for_a_batched_call_redoes_its_units(self):
        # torch_tpu raises a deferred call's errors where its output is waited on.
        waited = []

        def wait_for(output):
            waited.append(int(output.shape[0]))
            if len(waited) == 1:
                raise RuntimeError("planted deferred failure")

        with (
            patch.object(vo, "_wait_for", wait_for),
            patch.object(vo.logger, "warning") as warning,
        ):
            self.assertEqual(self._calls(7, 4), [4, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(waited, [4])  # one-unit calls are the stock decode
        self.assertIn("planted deferred failure", vo._batch_failed[0])
        self.assertIn("unit by unit", warning.call_args.args[0])

    def test_failed_wait_on_tpu_takes_the_second_error(self):
        # torch_tpu raises a failed deferred call where its output is waited
        # on, then once more at the next synchronization.
        state = {"fail": False}
        events = []

        def synchronize(tensors, wait):
            events.append(("output", wait))
            if state["fail"]:
                raise RuntimeError("the output's error")

        def device_synchronize():
            events.append(("device",))
            raise RuntimeError("the call's first error")

        sync = types.ModuleType("torch_tpu._internal.sync.sync")
        sync.synchronize = synchronize
        modules = {
            name: types.ModuleType(name)
            for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.sync")
        }
        modules[sync.__name__] = sync
        output = SimpleNamespace(device=torch.device("cpu"))
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.accelerator, "synchronize", device_synchronize),
        ):
            vo._wait_for(output)  # host outputs: nothing to wait for
            self.assertEqual(events, [])
            output.device = SimpleNamespace(type="tpu")
            vo._wait_for(output)
            self.assertEqual(events, [("output", True)])
            state["fail"] = True
            with self.assertRaisesRegex(RuntimeError, "the output's error"):
                vo._wait_for(output)
        self.assertEqual(events, [("output", True)] * 2 + [("device",)])

    def test_unit_bytes_at_the_1344x768_unit(self):
        # The released decoder: 36 blocks, 32 heads x 64, gated FFN 2 x 8192.
        decoder = SimpleNamespace(
            num_register_tokens=4,
            config=SimpleNamespace(out_channels=3, patch_size_t=4, patch_size=16),
            transformer_blocks=[
                SimpleNamespace(
                    attn=SimpleNamespace(heads=32, attn_inner_dim=2048),
                    ff=SimpleNamespace(w1=SimpleNamespace(out_features=16384)),
                )
            ],
        )
        vae, latent = SimpleNamespace(decoder=decoder), torch.zeros(1, 24, 7, 16, 16)
        self.assertAlmostEqual(vo.unit_call_bytes(vae, latent) / 1e9, 1.055, places=3)
        # The fused blocks write no attention scores: a call runs them where
        # the last gated decode did, up to the flash kernel's tokens.
        vae._sgl_tpu_fast_path = SimpleNamespace(last_fused=True)
        self.assertAlmostEqual(vo.unit_call_bytes(vae, latent) / 1e9, 0.228, places=2)
        vae._sgl_tpu_fast_path.last_fused = False
        self.assertAlmostEqual(vo.unit_call_bytes(vae, latent) / 1e9, 1.055, places=3)
        self.assertAlmostEqual(
            vo.unit_call_bytes(vae, latent, fused=True) / 1e9, 0.228, places=2
        )
        wide = torch.zeros(1, 24, 7, 16, 19)  # 2,133 tokens
        self.assertEqual(
            vo.unit_call_bytes(vae, wide, fused=True),
            vo.unit_call_bytes(vae, wide, fused=False),
        )


class TestBatchedFlatDecode(_BatchCase):
    """Batched unit decodes in the flat waves, against the stock decode, on
    the batch-invariant stand-in decoder (so the frames must match)."""

    def test_waves_batch_and_match_the_stock_decode(self):
        from sglang_tpu.multimodal_gen.minimax_h3 import decode as hd

        vae = dec._tiny_video_vae()
        torch.manual_seed(12)
        for shape, world in (
            ((1, 24, 12, 16, 40), 2),
            ((1, 24, 12, 32, 40), 3),
            ((1, 24, 37, 16, 24), 4),
        ):
            z = torch.randn(shape)
            log = _CallLog()
            with log.patch(), torch.no_grad():
                reference = dec.STOCK_DECODE_TEMPORAL(vae, z)
            del log.sizes[:]
            with log.patch(), patch.object(vo, "decode_batch_units", return_value=2):
                outputs, _ = dec._installed_decode(vae, z, world)
            for rank, output in enumerate(outputs):
                self.assertTrue(torch.equal(output, reference), (shape, world, rank))
            self.assertLessEqual(max(log.sizes), 2, shape)
            self.assertGreater(max(log.sizes), 1, shape)
            self.assertEqual(sum(log.sizes), len(hd.plan_units(vae, z, world).units))

    def test_installed_decode_batches_only_gated_requests(self):
        from sglang_tpu.multimodal_gen.minimax_h3 import decode as hd

        torch.manual_seed(13)
        z = torch.randn(1, 24, 12, 32, 40)  # 2 clips x 3x3 tiles
        base = dec._tiny_video_vae()
        with _CallLog().patch(), torch.no_grad():
            reference = dec.STOCK_DECODE_TEMPORAL(base, z)
        for gate, biggest in ((True, 3), (False, 1)):
            copies = [copy.deepcopy(base) for _ in range(3)]
            for vae in copies:
                hd.install(vae)
                _install(vae, SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=4)
            log = _CallLog()
            world_ = dec._World(3)

            def rank_decode(rank):
                with fast_path_gate.use_vae_fast_path(copies[rank], gate):
                    return copies[rank].decode_temporal(z)

            with world_.installed(), log.patch(), torch.no_grad():
                outputs, errors = world_.run(rank_decode)
            for error in errors:
                if error is not None:
                    raise error
            for output in outputs:
                self.assertTrue(torch.equal(output, reference), gate)
            # 18 units over 3 ranks in waves of 9: 3 a rank a wave.
            self.assertEqual(max(log.sizes), biggest, gate)

    def test_real_decoder_batched_matches_per_unit_within_rounding(self):
        """A gated decoder call of three units through the fused blocks
        (reference ops) gives each unit's frames as its own call does."""
        vae = _vae(**FUSED)
        torch.manual_seed(15)
        units = [torch.randn(1, 24, 7, 16, 16) for _ in range(3)]
        with (
            _reference_ops(),
            patch.object(vo, "fused_block", wraps=vo.fused_block) as fused_block,
        ):
            singles = torch.cat([_decode(vae, u) for u in units])
            batched = _decode(vae, torch.cat(units))
        self.assertEqual(fused_block.call_count, 2 * 4)  # 2 blocks, 4 calls
        self.assertLess(float((batched - singles).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
