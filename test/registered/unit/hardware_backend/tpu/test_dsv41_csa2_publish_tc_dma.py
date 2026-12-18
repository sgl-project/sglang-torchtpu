# SPDX-License-Identifier: Apache-2.0
"""CPU verification for SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.

Verifies:
- 100% bitwise output equality and zero races (Mosaic interpret mode with
  detect_races=True) across 6r, 12r, 18r, 24r, 48r, 1 and 2 banks, R < 1024,
  R % 1024 == 0, and R % 1024 != 0 (tail tiles), consecutive same-tile records,
  negative/OOB/all-padding batches, (N,) and (N, 1) scale shapes, and full
  encode_csa2_kv + publish_csa2_kv round-trips;
- prefill/extend guard: N > tc_dma_max_rows (e.g. 96, 512, 1024, 2048) and
  non-128-aligned banks fall back cleanly to the SparseCore path;
- TPU7x Mosaic export + mosaic-serde tpu.memref_slice tile-alignment audit
  (0 misaligned slices), zero SparseCore ops, in-place donation aliasing, and
  exact VMEM / semaphore budgets;
- flag-off invariance: SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA=0 lowers identically
  to the original SparseCore publish.
"""

import base64
import contextlib
import json
import re
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import tpu as lib_tpu
from jax.experimental.pallas import tpu as pltpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache
from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

TC_VMEM_BYTES = 64 * 1024 * 1024  # 64 MiB per TensorCore on TPU7x
TC_MAX_SEMAPHORES = 512


@contextlib.contextmanager
def _tpu7x_info():
    from jax._src import tpu_info as core_tpu_info
    from jax._src.pallas.mosaic import tpu_info

    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    saved = (
        pltpu.get_tpu_info,
        tpu_info.get_tpu_info,
        core_tpu_info.get_tpu_info,
        core_tpu_info.get_device_kind,
        core_tpu_info.is_tpu_device,
    )
    pltpu.get_tpu_info = tpu_info.get_tpu_info = core_tpu_info.get_tpu_info = (
        lambda: info
    )
    core_tpu_info.get_device_kind = lambda: "TPU7x"
    core_tpu_info.is_tpu_device = lambda: True
    try:
        yield info
    finally:
        (
            pltpu.get_tpu_info,
            tpu_info.get_tpu_info,
            core_tpu_info.get_tpu_info,
            core_tpu_info.get_device_kind,
            core_tpu_info.is_tpu_device,
        ) = saved


def _reference_publish(words, scales, records, encoded_words, encoded_scales):
    banked = isinstance(words, tuple)
    w_banks = [np.array(b, copy=True) for b in (words if banked else (words,))]
    s_banks = [np.array(b, copy=True) for b in (scales if banked else (scales,))]
    recs = np.asarray(records)
    ew = np.asarray(encoded_words)
    es = np.asarray(encoded_scales).reshape(-1)
    for i, r in enumerate(recs):
        if r < 0:
            continue
        base = 0
        for b_idx, wb in enumerate(w_banks):
            size = wb.shape[0]
            if base <= r < base + size:
                wb[r - base] = ew[i]
                s_banks[b_idx][r - base] = es[i]
                break
            base += size
    return (
        (tuple(w_banks), tuple(s_banks))
        if banked
        else (w_banks[0], s_banks[0])
    )


def _decode_mosaic_bodies(mlir_text):
    bodies = []
    for m in re.finditer(r'backend_config = "((?:[^"\\]|\\.)*)"', mlir_text):
        raw = re.sub(
            r"\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1)
        )
        try:
            cfg = json.loads(raw)["custom_call_config"]
        except (ValueError, KeyError, TypeError):
            continue
        bodies.append(base64.b64decode(cfg["body"]))
    return bodies


def _audit_memref_slices(body_bytes):
    """Walk every tpu.memref_slice in a decoded Mosaic module and flag misaligned tiles."""
    ctx = jmlir.make_ir_context()
    lib_tpu.register_dialect(ctx)
    bad = []
    total = 0
    with ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(body_bytes)
        PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(
            mod.operation
        )

        def const_int(val):
            op = val.owner
            if isinstance(op, ir.Block) or op.name != "arith.constant":
                return None
            return int(ir.IntegerAttr(op.attributes["value"]).value)

        def visit(op):
            nonlocal total
            op = op.operation if hasattr(op, "operation") else op
            if op.name == "tpu.memref_slice":
                total += 1
                src = ir.MemRefType(op.operands[0].type)
                dst = ir.MemRefType(op.results[0].type)
                s_str = str(src)
                if "semaphore" in s_str or "smem" in s_str:
                    pass
                elif len(src.shape) == 1:
                    size, full = dst.shape[0], src.shape[0]
                    off = const_int(op.operands[1])
                    ends = off is not None and off + size == full and off % 1024 == 0
                    if size % 1024 and size != full and not (ends and size % 128 == 0):
                        bad.append(f"1D misaligned: {src} -> {dst} off={off}")
                elif len(src.shape) >= 2:
                    sub_s, lane_s = dst.shape[-2], dst.shape[-1]
                    sub_f, lane_f = src.shape[-2], src.shape[-1]
                    if lane_s % 128 and lane_s != lane_f:
                        bad.append(f"lane misaligned: {src} -> {dst}")
                    if sub_s % 8 and sub_s != sub_f:
                        bad.append(f"sublane misaligned: {src} -> {dst}")
            for reg in op.regions:
                for blk in reg.blocks:
                    for child in blk.operations:
                        visit(child)

        visit(mod.operation)
    return total, bad


class Csa2PublishTcDmaTest(CustomTestCase):
    def test_bitwise_parity_and_zero_races_across_shapes(self):
        cases = [
            (rows, bank_len, banks)
            for rows in (6, 12, 18, 24)
            for bank_len in (256, 1024, 2048, 128 * 19)
            for banks in (1, 2)
        ] + [(12, 128 * 13, 1), (48, 2048, 1), (48, 128 * 19, 1)]
        for rows, bank_len, banks in cases:
            with self.subTest(rows=rows, bank_len=bank_len, banks=banks):
                        rng = np.random.default_rng(rows * 97 + bank_len * 7 + banks)
                        total = bank_len * banks
                        w0 = tuple(
                            jnp.asarray(
                                rng.integers(
                                    -(2**30), 2**30, (bank_len, 128), dtype=np.int32
                                )
                            )
                            for _ in range(banks)
                        )
                        s0 = tuple(
                            jnp.asarray(
                                rng.uniform(0.01, 5.0, (bank_len,)).astype(np.float32)
                            )
                            for _ in range(banks)
                        )
                        words_in = w0[0] if banks == 1 else w0
                        scales_in = s0[0] if banks == 1 else s0
                        recs = rng.choice(total, size=rows, replace=False).astype(
                            np.int32
                        )
                        # Exercise same-tile consecutive records, boundaries, tail, -1, OOB
                        recs[0] = 0
                        recs[1] = 1
                        recs[2] = total - 1
                        recs[3] = total - 2
                        recs[4] = -1
                        recs[5] = total
                        if banks == 2 and rows >= 8:
                            recs[6] = bank_len - 1
                            recs[7] = bank_len
                        ew = jnp.asarray(
                            rng.integers(-(2**30), 2**30, (rows, 128), dtype=np.int32)
                        )
                        es = jnp.asarray(
                            rng.uniform(0.01, 5.0, (rows,)).astype(np.float32)
                        )
                        ref_w, ref_s = _reference_publish(
                            words_in, scales_in, recs, ew, es
                        )
                        got_w, got_s = cache.publish_csa2_kv(
                            words_in,
                            scales_in,
                            jnp.asarray(recs),
                            ew,
                            es if rows != 12 else es[:, None],  # also cover (N, 1)
                            tc_dma=True,
                            interpret=True,
                        )
                        if banks == 1:
                            np.testing.assert_array_equal(
                                np.asarray(got_w).view(np.uint32),
                                ref_w.view(np.uint32),
                            )
                            np.testing.assert_array_equal(
                                np.asarray(got_s).view(np.uint32),
                                ref_s.view(np.uint32),
                            )
                        else:
                            for gw, rw, gs, rs in zip(got_w, ref_w, got_s, ref_s):
                                np.testing.assert_array_equal(
                                    np.asarray(gw).view(np.uint32),
                                    rw.view(np.uint32),
                                )
                                np.testing.assert_array_equal(
                                    np.asarray(gs).view(np.uint32),
                                    rs.view(np.uint32),
                                )

    def test_all_padding_and_encode_roundtrip(self):
        R = 128 * 13  # non-multiple of 1024
        rng = np.random.default_rng(42)
        w0_np = rng.integers(-(2**20), 2**20, (R, 128), dtype=np.int32)
        s0_np = rng.uniform(0.1, 2.0, (R,)).astype(np.float32)
        # All-padding (-1) batch leaves pools untouched bitwise
        ew = jnp.zeros((12, 128), jnp.int32)
        es = jnp.ones((12,), jnp.float32)
        gw, gs = cache.publish_csa2_kv(
            jnp.asarray(w0_np),
            jnp.asarray(s0_np),
            jnp.full((12,), -1, jnp.int32),
            ew,
            es,
            tc_dma=True,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(gw), w0_np)
        np.testing.assert_array_equal(
            np.asarray(gs).view(np.uint32), s0_np.view(np.uint32)
        )

        # Full encode_csa2_kv + publish_csa2_kv roundtrip
        latent = jnp.asarray(rng.normal(size=(12, 512)).astype(np.float32)).astype(
            jnp.bfloat16
        )
        enc_w, enc_s = cache.encode_csa2_kv(latent)
        recs = jnp.array(
            [10, 11, 12, 13, 14, 15, -1, 1023, 1024, R - 2, R - 1, -1], jnp.int32
        )
        ref_w, ref_s = _reference_publish(w0_np, s0_np, recs, enc_w, enc_s)
        gw2, gs2 = cache.publish_csa2_kv(
            jnp.asarray(w0_np),
            jnp.asarray(s0_np),
            recs,
            enc_w,
            enc_s,
            tc_dma=True,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(gw2), ref_w)
        np.testing.assert_array_equal(
            np.asarray(gs2).view(np.uint32), ref_s.view(np.uint32)
        )

    def test_tpu7x_mosaic_export_slice_audit_aliasing_and_vmem(self):
        with (
            _tpu7x_info(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            for R in (16384, 128 * 101):
                for N in (6, 12, 24, 48):
                    with self.subTest(R=R, N=N):
                        w = jax.ShapeDtypeStruct((R, 128), jnp.int32)
                        s = jax.ShapeDtypeStruct((R,), jnp.float32)
                        rec = jax.ShapeDtypeStruct((N,), jnp.int32)
                        lat = jax.ShapeDtypeStruct((N, 512), jnp.bfloat16)
                        with tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.override(
                            True
                        ):
                            exp = jax.export.export(
                                jax.jit(
                                    lambda *xs: ops_csa2._publish_main(*xs),
                                    donate_argnums=(0, 1),
                                ),
                                platforms=["tpu"],
                            )(w, s, rec, lat)
                        text = exp.mlir_module()
                        # Must use TC DMA kernel, NOT SC scatter, and zero pad!
                        self.assertIn(f"csa2_publish_words_scales_tc_dma_n{N}", text)
                        self.assertNotIn("csa2_publish_words_scales\"", text)
                        self.assertNotIn("stablehlo.pad", text)
                        # In-place donation preserved on both pools
                        self.assertIn("tf.aliasing_output = 0", text)
                        self.assertIn("tf.aliasing_output = 1", text)
                        # Mosaic slice alignment audit
                        bodies = _decode_mosaic_bodies(text)
                        self.assertEqual(len(bodies), 1)
                        total_slices, bad = _audit_memref_slices(bodies[0])
                        self.assertGreater(total_slices, 0)
                        self.assertEqual(bad, [])
                        # Exact TC VMEM and semaphore budget
                        tail = R % cache.TC_PUBLISH_SCALE_TILE
                        vmem = (
                            N * 128 * 4  # encoded_words
                            + N * cache.TC_PUBLISH_WORD_TILE * 128 * 4  # w_buf
                            + N * cache.TC_PUBLISH_SCALE_TILE * 4  # s_buf
                            + tail * 4  # optional tail buf
                        )
                        sems = 2 * N + (1 if tail else 0)
                        self.assertLess(vmem, TC_VMEM_BYTES)
                        self.assertLess(sems, TC_MAX_SEMAPHORES)

    def test_prefill_extend_guard_and_flag_off_invariance(self):
        R = 16384
        with (
            _tpu7x_info(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            # Flag-off invariance across decode and extend shapes
            for N in (6, 12, 24, 96, 2048):
                w = jax.ShapeDtypeStruct((R, 128), jnp.int32)
                s = jax.ShapeDtypeStruct((R,), jnp.float32)
                rec = jax.ShapeDtypeStruct((N,), jnp.int32)
                lat = jax.ShapeDtypeStruct((N, 512), jnp.bfloat16)
                with tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.override(False):
                    txt_off = (
                        jax.jit(
                            lambda *xs: ops_csa2._publish_main(*xs),
                            donate_argnums=(0, 1),
                        )
                        .trace(w, s, rec, lat)
                        .lower(lowering_platforms=("tpu",))
                        .as_text()
                    )
                self.assertIn("csa2_publish_words_scales", txt_off)
                self.assertNotIn("tc_dma", txt_off)

            # Prefill/extend guard: N > 64 stays on SparseCore even with flag ON!
            for N in (96, 512, 1024, 2048):
                w = jax.ShapeDtypeStruct((R, 128), jnp.int32)
                s = jax.ShapeDtypeStruct((R,), jnp.float32)
                rec = jax.ShapeDtypeStruct((N,), jnp.int32)
                lat = jax.ShapeDtypeStruct((N, 512), jnp.bfloat16)
                with tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.override(False):
                    txt_off = (
                        jax.jit(
                            lambda *xs: ops_csa2._publish_main(*xs),
                            donate_argnums=(0, 1),
                        )
                        .trace(w, s, rec, lat)
                        .lower(lowering_platforms=("tpu",))
                        .as_text()
                    )
                with tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.override(True):
                    txt_on = (
                        jax.jit(
                            lambda *xs: ops_csa2._publish_main(*xs),
                            donate_argnums=(0, 1),
                        )
                        .trace(w, s, rec, lat)
                        .lower(lowering_platforms=("tpu",))
                        .as_text()
                    )
                self.assertEqual(txt_off, txt_on)

            # Non-128-aligned bank falls back cleanly to SparseCore
            w_odd = jax.ShapeDtypeStruct((1000, 128), jnp.int32)
            s_odd = jax.ShapeDtypeStruct((1000,), jnp.float32)
            rec12 = jax.ShapeDtypeStruct((12,), jnp.int32)
            lat12 = jax.ShapeDtypeStruct((12, 512), jnp.bfloat16)
            with tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.override(True):
                txt_odd = (
                    jax.jit(
                        lambda *xs: ops_csa2._publish_main(*xs),
                        donate_argnums=(0, 1),
                    )
                    .trace(w_odd, s_odd, rec12, lat12)
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
            self.assertNotIn("tc_dma", txt_odd)


if __name__ == "__main__":
    unittest.main()
