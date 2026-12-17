# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for kernel_b2 [B2AG] q128_p12sw1k_ep1k_sn1k & [B2I8] out_rows<=1152 sn2048."""

from __future__ import annotations

import gc
import os
import re
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np


def _make_b2_inputs(
    rng: np.random.Generator, rows: int, h_dim: int = 8192, he_dim: int = 4096, n_exp: int = 256
) -> tuple[jax.Array, ...]:
    return (
        jnp.asarray(rng.normal(0, 0.3, (rows, h_dim)), dtype=jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.5, (rows, h_dim)), dtype=jnp.float32),
        jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), dtype=jnp.float32),
        jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0, 0.1, (h_dim,)), dtype=jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.1, (h_dim, n_exp)), dtype=jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.01, (n_exp,)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0, 0.3, (h_dim, he_dim)), dtype=jnp.float8_e4m3fn),
        jnp.asarray(rng.uniform(0.01, 0.1, (he_dim,)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0, 0.1, (he_dim,)), dtype=jnp.bfloat16),
    )


def _assert_0ulp(test: unittest.TestCase, ref: jax.Array, got: jax.Array, label: str) -> None:
    test.assertEqual(ref.dtype, got.dtype, f"{label}: dtype {ref.dtype} != {got.dtype}")
    if ref.dtype == jnp.float8_e4m3fn:
        r_np = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint8))
        g_np = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint8))
    elif ref.dtype in (jnp.int8, jnp.uint8):
        r_np = np.asarray(ref).view(np.uint8)
        g_np = np.asarray(got).view(np.uint8)
    elif ref.dtype == jnp.bfloat16:
        r_np = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16))
        g_np = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16))
    elif ref.dtype in (jnp.float32, jnp.int32, jnp.uint32):
        r_np = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint32))
        g_np = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint32))
    else:
        raise AssertionError(f"Unsupported dtype {ref.dtype}")
    neq = int(np.count_nonzero(r_np != g_np))
    test.assertEqual(neq, 0, f"{label}: neq={neq}")


class TestMuseW9B2AgSn1k(unittest.TestCase):
    def test_b2ag_dynamic_and_static_fp8_0ulp_interpret_tp8_tp16(self) -> None:
        """Verify 0-ULP race-free parity for in-kernel AG dynamic/static FP8 (q128, p12_sw=1024, ep_sub_n=1024)."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        cpu_devs = jax.devices("cpu")
        self.assertGreaterEqual(len(cpu_devs), 16)
        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261217)
        h_dim, he_dim, n_exp = 8192, 4096, 256
        env_fast = {
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.object(pl, "pallas_call", _interp),
                patch.dict(os.environ, env_fast),
            ):
                for ep_sz, t_loc, s_fp8 in (
                    (8, 512, 0.0),   # num_steps=4, q128x4096, wp_async=True
                    (8, 768, 0.0),   # num_steps=6, use_ep8_ag_p12 -> p12_sw=1024, ep_sub_n=1024, wp_async=True
                    (8, 768, 8.0),   # num_steps=6, static_fp8 + p12_sw=1024
                    (16, 768, 0.0),  # EP=16 num_steps=6, use_ep16_c24k_ag -> p12_sw=1024, q64x4096
                ):
                    with self.subTest(ep=ep_sz, t_loc=t_loc, static_fp8=s_fp8):
                        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
                        xs = _make_b2_inputs(rng, ep_sz * t_loc, h_dim, he_dim, n_exp)
                        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
                        out_sp = (
                            (P(), P("model", None), P("model", None), P("model", None))
                            if s_fp8 > 0.0
                            else (P(), P(), P("model", None), P("model", None), P("model", None))
                        )

                        def _ref(att, st, aa, ba, pf, wr, bi, wp, wps, pe, _sf=s_fp8):
                            fp8_l, sc_l, smid, tk_u, tk_w = pallas_fused_b1_b2_wpool_quant(
                                att, st, aa, ba, pf, wr, bi, wp, wps, pe,
                                router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                                topk=8, stream_bf16=False, emit_fp8_gmm=True,
                                static_fp8_scale=_sf,
                            )
                            hs_ag = jax.lax.all_gather(
                                fp8_l.reshape(t_loc * (he_dim // 128), 128)[None, ...],
                                axis_name="model", axis=0, tiled=True,
                            ).reshape(ep_sz * t_loc, he_dim // 128, 128)
                            if _sf > 0.0:
                                return hs_ag, smid, tk_u, tk_w
                            sc_ag = jax.lax.all_gather(
                                sc_l, axis_name="model", axis=0, tiled=True
                            ).reshape(-1)
                            return hs_ag, sc_ag, smid, tk_u, tk_w

                        def _cand(att, st, aa, ba, pf, wr, bi, wp, wps, pe, _sf=s_fp8):
                            hs_ag, sc_l, smid, tk_u, tk_w = pallas_fused_b1_b2_wpool_quant(
                                att, st, aa, ba, pf, wr, bi, wp, wps, pe,
                                router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                                topk=8, stream_bf16=False, emit_fp8_gmm=True,
                                static_fp8_scale=_sf, ag_axis_name="model",
                            )
                            if _sf > 0.0:
                                return hs_ag, smid, tk_u, tk_w
                            sc_ag = jax.lax.all_gather(
                                sc_l, axis_name="model", axis=0, tiled=True
                            ).reshape(-1)
                            return hs_ag, sc_ag, smid, tk_u, tk_w

                        ref_outs = jax.jit(
                            jax.shard_map(_ref, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                        )(*xs)
                        got_outs = jax.jit(
                            jax.shard_map(_cand, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                        )(*xs)
                        for idx, (r_o, g_o) in enumerate(zip(ref_outs, got_outs)):
                            _assert_0ulp(self, r_o, g_o, f"ep={ep_sz}_t{t_loc}_s{s_fp8}_out{idx}")
                        del ref_outs, got_outs, xs
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()

    def test_b2i8_out_rows_sn2048_ep1024_0ulp_interpret(self) -> None:
        """Verify 0-ULP race-free parity for chunked/INT8 out_rows<=1152 sub_n=2048 & ep_sub_n=1024."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261218)
        xs = _make_b2_inputs(rng, 1536)
        env_fast = {
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.object(pl, "pallas_call", _interp),
                patch.dict(os.environ, env_fast),
            ):
                # 1536 uses sub_n=1024 (out_rows > 1152); first r_rows match row_range=(0, r_rows) (sub_n=2048) 0-ULP!
                ref_1536 = pallas_fused_b1_b2_wpool_quant(
                    *xs,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=True,
                    row_range=(0, 1536),
                    full_stream_mid=True,
                    topk=8,
                    stream_bf16=False,
                    emit_fp8_gmm=False,
                )
                for r_rows in (128, 768, 1024, 1152):
                    with self.subTest(out_rows=r_rows):
                        got_r = pallas_fused_b1_b2_wpool_quant(
                            *xs,
                            router_mode="bf16_hilo_pre",
                            fp8_wpool=True,
                            row_range=(0, r_rows),
                            full_stream_mid=True,
                            topk=8,
                            stream_bf16=False,
                            emit_fp8_gmm=False,
                        )
                        for idx, (r_arr, g_arr) in enumerate(zip(ref_1536, got_r)):
                            _assert_0ulp(self, r_arr[:r_rows], g_arr[:r_rows], f"b2i8_rr{r_rows}_out{idx}")
                        del got_r
                # Also verify emit_fp8_gmm=True, static_fp8_scale=0.0 chunked out_rows=768 (sub_n=2048) matches 1536 (sub_n=1024).
                ref_fp8_1536 = pallas_fused_b1_b2_wpool_quant(
                    *xs,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=True,
                    row_range=(0, 1536),
                    full_stream_mid=True,
                    topk=8,
                    stream_bf16=False,
                    emit_fp8_gmm=True,
                    static_fp8_scale=0.0,
                )
                got_fp8_768 = pallas_fused_b1_b2_wpool_quant(
                    *xs,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=True,
                    row_range=(0, 768),
                    full_stream_mid=True,
                    topk=8,
                    stream_bf16=False,
                    emit_fp8_gmm=True,
                    static_fp8_scale=0.0,
                )
                for idx, (r_arr, g_arr) in enumerate(zip(ref_fp8_1536, got_fp8_768)):
                    _assert_0ulp(self, r_arr[:768], g_arr[:768], f"b2fp8_rr768_out{idx}")
                del ref_1536, ref_fp8_1536, got_fp8_768
                jax.clear_caches()
                gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()

    def test_b2ag_sn1k_and_b2i8_tpu7x_aot_and_wp_async_preserved(self) -> None:
        """Verify TPU7x AOT IMEM<=2.2MB, 0 HLO reshape/DUS/AG/copy, and wp_async preserved on B2AG."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        sd = jax.ShapeDtypeStruct
        env_fast = {
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.dict(os.environ, env_fast),
            ):
                for topo_name, ep_sz, t_loc, s_fp8 in (
                    ("tpu7x=2x2x1", 8, 1024, 0.0),
                    ("tpu7x=2x2x1", 8, 2048, 0.0),
                    ("tpu7x=2x2x1", 8, 3072, 0.0),
                    ("tpu7x=2x2x1", 8, 1024, 8.0),
                    ("tpu7x=2x2x2", 16, 768, 0.0),
                    ("tpu7x=2x2x2", 16, 1536, 0.0),
                    ("tpu7x=2x2x2", 16, 1536, 8.0),
                    ("tpu7x=2x2x2", 16, 2048, 0.0),
                ):
                    with self.subTest(ep=ep_sz, t_loc=t_loc, s_fp8=s_fp8):
                        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                        mesh = Mesh(np.array(topo.devices).reshape(ep_sz), ("model",))
                        sh_r = NamedSharding(mesh, P())
                        sh_m2 = NamedSharding(mesh, P("model", None))
                        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
                        out_sp = (
                            (P(), P("model", None), P("model", None), P("model", None))
                            if s_fp8 > 0.0
                            else (P(), P(), P("model", None), P("model", None), P("model", None))
                        )

                        def _body(att, st, aa, ba, pf, wr, bi, wp, wps, pe, _sf=s_fp8):
                            hs_ag, sc_l, smid, tk_u, tk_w = pallas_fused_b1_b2_wpool_quant(
                                att, st, aa, ba, pf, wr, bi, wp, wps, pe,
                                router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                                topk=8, emit_fp8_gmm=True, static_fp8_scale=_sf,
                                ag_axis_name="model",
                            )
                            if _sf > 0.0:
                                return hs_ag, smid, tk_u, tk_w
                            return hs_ag, sc_l, smid, tk_u, tk_w

                        args = (
                            sd((ep_sz * t_loc, 8192), jnp.bfloat16, sharding=sh_m2),
                            sd((ep_sz * t_loc, 8192), jnp.float32, sharding=sh_m2),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                            sd((256,), jnp.float32, sharding=sh_r),
                            sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                            sd((4096,), jnp.float32, sharding=sh_r),
                            sd((4096,), jnp.bfloat16, sharding=sh_r),
                        )
                        comp = (
                            jax.jit(
                                jax.shard_map(_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                            )
                            .trace(*args)
                            .lower()
                            .compile()
                        )
                        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                        self.assertGreater(imem, 0)
                        self.assertLessEqual(imem, 2_200_000, f"ep={ep_sz} t_loc={t_loc} imem={imem}")
                        hlo = comp.as_text()
                        entry_m = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo, re.S)
                        eb = entry_m.group(1) if entry_m else hlo
                        self.assertEqual(sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "reshape(" in l), 0)
                        self.assertEqual(sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "dynamic-update-slice" in l), 0)
                        self.assertEqual(sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "all-gather" in l), 0)
                        self.assertEqual(sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and " copy(" in l), 0)
                        if t_loc == 1024 and s_fp8 == 0.0:
                            # sub_n=1024 keeps use_wp_async=True (t_loc=1024, num_steps=8), preserving 4-slab async wpool cache.
                            self.assertIn("pallas_fused_b1_b2_bf16_hilo_pre_fp8_full_bm128_f256_dbl_outfp8_ag8_nw8", hlo)
                            seen_shapes: list[tuple[tuple[int, ...], ...]] = []
                            real_pc = pl.pallas_call

                            def _spy_pc(*pargs, **pkwargs):
                                gs = pkwargs.get("grid_spec")
                                if gs is not None:
                                    seen_shapes.append(
                                        tuple(getattr(s, "shape", ()) for s in gs.scratch_shapes if hasattr(s, "shape"))
                                    )
                                return real_pc(*pargs, **pkwargs)

                            with patch.object(pl, "pallas_call", _spy_pc):
                                jax.jit(
                                    jax.shard_map(_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                                ).trace(*args).lower()
                            self.assertTrue(
                                any((4, 8192, 1024) in shs for shs in seen_shapes),
                                f"Expected use_wp_async (4, 8192, 1024) scratch, got {seen_shapes}",
                            )
                        del comp
                        jax.clear_caches()
                        gc.collect()

                # Also verify TPU7x AOT lowering on chunked [B2I8] out_rows <= 1152 (sub_n=2048) & 1536 (sub_n=1024).
                topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                shd0 = jax.sharding.SingleDeviceSharding(topo8.devices[0])
                for t_loc, rr in ((2048, (0, 768)), (2048, (0, 1024)), (3072, (0, 1152)), (3072, (0, 1536))):
                    with self.subTest(b2i8_t=t_loc, rr=rr):
                        low = (
                            jax.jit(
                                lambda a, s, aa, ba, pf, wr, bi, wp, wps, pe, _rr=rr: (
                                    pallas_fused_b1_b2_wpool_quant(
                                        a, s, aa, ba, pf, wr, bi, wp, wps, pe,
                                        router_mode="bf16_hilo_pre", fp8_wpool=True,
                                        row_range=_rr, full_stream_mid=True, topk=8,
                                        stream_bf16=False, emit_fp8_gmm=False,
                                    )
                                )
                            )
                            .trace(
                                sd((t_loc, 8192), jnp.bfloat16, sharding=shd0),
                                sd((t_loc, 8192), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.bfloat16, sharding=shd0),
                                sd((8192, 256), jnp.bfloat16, sharding=shd0),
                                sd((256,), jnp.float32, sharding=shd0),
                                sd((8192, 4096), jnp.float8_e4m3fn, sharding=shd0),
                                sd((4096,), jnp.float32, sharding=shd0),
                                sd((4096,), jnp.bfloat16, sharding=shd0),
                            )
                            .lower(lowering_platforms=("tpu",))
                        )
                        imem = int(getattr(low.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                        self.assertGreater(imem, 0)
                        self.assertLessEqual(imem, 1_300_000, f"b2i8 rr={rr} imem={imem}")
                        del low
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
