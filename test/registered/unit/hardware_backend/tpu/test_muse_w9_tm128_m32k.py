# SPDX-License-Identifier: Apache-2.0
"""Unit tests for M=32768 exact-LHS tile_m=128 selection in gmm_fused_rs_nodedup."""

from __future__ import annotations

import ast
import builtins as _builtins
import gc
import os
import pathlib
import symtable
import unittest
from unittest.mock import patch

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _put(a: np.ndarray, dt: jnp.dtype, mesh: Mesh, ps: P = P()) -> jax.Array:
    return jax.make_array_from_callback(
        a.shape, NamedSharding(mesh, ps), lambda idx: jnp.asarray(a[idx], dt)
    )


def _base_exact_env() -> dict[str, str]:
    return {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_KV_PACK_HEADS": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_KV_PACK_BD4": "0",
        "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v10_sp",
        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "0",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,4096,2,2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "5",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
    }


class TestMuseW9Tm128M32k(unittest.TestCase):
    def test_ast_compile_recursive_symtable_and_block_size_guards(self) -> None:
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
            _select_fused_rs_block_sizes,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins)) | {"__class__"}
        for rel in (
            "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_tm128_m32k.py",
        ):
            src = (repo / rel).read_text(encoding="utf-8")
            ast.parse(src)
            compile(src, rel, "exec")
            top = symtable.symtable(src, rel, "exec")
            mod_syms = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_global()
            } | {
                "__file__",
                "__name__",
                "__package__",
                "__doc__",
                "__spec__",
                "__loader__",
                "__cached__",
            }

            def _walk(tbl: symtable.SymbolTable) -> None:
                for sym in tbl.get_symbols():
                    if (
                        sym.is_global()
                        and not sym.is_assigned()
                        and not sym.is_imported()
                        and sym.get_name() not in mod_syms
                        and sym.get_name() not in builtins_set
                    ):
                        self.fail(
                            f"Unbound global in {rel}::{tbl.get_name()}: {sym.get_name()}"
                        )
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)

        kw = dict(
            size_k1=4096,
            size_n1=8192,
            size_k2=4096,
            size_n2=4096,
            size_group=32,
            size_lhs_group=256,
            ep_size=8,
            out_dtype=jnp.bfloat16,
            w1_dtype=jnp.float4_e2m1fn,
            w2_dtype=jnp.float4_e2m1fn,
            is_quantized=True,
            quant_block_size=512,
            act_fn="silu",
            fp8_direct_write=False,
        )
        base = _base_exact_env()
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            with patch.dict(os.environ, base):
                bs32 = _select_fused_rs_block_sizes(size_m=32768, **kw)
                self.assertEqual(
                    (bs32.tile_m, bs32.tile_n1, bs32.tile_n2, bs32.num_w1_bufs, bs32.num_w2_bufs),
                    (128, 2048, 4096, 2, 2),
                )
                bs64 = _select_fused_rs_block_sizes(size_m=65536, **kw)
                self.assertEqual(
                    (bs64.tile_m, bs64.tile_n1, bs64.tile_n2, bs64.num_w1_bufs, bs64.num_w2_bufs),
                    (256, 2048, 4096, 2, 2),
                )
            # Guard: static FP8 LHS path preserves tile_m=256 at M=32768.
            with patch.dict(
                os.environ,
                {
                    **base,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
                },
            ):
                bs32_fp8 = _select_fused_rs_block_sizes(size_m=32768, **kw)
                self.assertEqual(bs32_fp8.tile_m, 256)

    def test_tpu7x_aot_m32k_tm128_vs_m64k_tm256(self) -> None:
        from sglang_tpu.moe.pallas.fused_rs_muse import gmm_fused_rs_nodedup
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct
        orig_select = gmm_fused_rs_nodedup._select_fused_rs_block_sizes
        seen_tms: list[tuple[int, int]] = []

        def _rec_select(*args, **kwargs):
            bs = orig_select(*args, **kwargs)
            sz_m = kwargs.get("size_m", args[0] if args else -1)
            seen_tms.append((int(sz_m), int(bs.tile_m)))
            return bs

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.object(gmm_fused_rs_nodedup, "_select_fused_rs_block_sizes", _rec_select),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x1"
                )
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")

            ep, e_loc, hid, inter = 8, 32, 8192, 4096
            e_tot = ep * e_loc
            sh_r, sh_m, sh_t = (
                NamedSharding(mesh, P()),
                NamedSharding(mesh, P("model")),
                NamedSharding(mesh, P("model", None)),
            )
            in_sp = (
                P("model", None),
                P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )
            for t_loc, exp_tm in ((512, 128), (1024, 256)):
                t_tot = ep * t_loc
                p_specs = [
                    sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                    sd((t_tot, hid), jnp.float32, sharding=sh_t),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                    sd((hid, e_tot), jnp.float32, sharding=sh_r),
                    sd((e_tot,), jnp.float32, sharding=sh_r),
                    sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((inter,), jnp.float32, sharding=sh_r),
                    sd((inter,), jnp.bfloat16, sharding=sh_r),
                    sd((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, 8, inter * 2), jnp.bfloat16, sharding=sh_m),
                    sd((e_tot, 8, inter), jnp.bfloat16, sharding=sh_m),
                    sd((inter,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                ]
                seen_tms.clear()
                jax.clear_caches()
                with patch.dict(os.environ, _base_exact_env()):
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                    *a,
                                    mesh=mesh,
                                    router_mode="bf16_hilo",
                                    b2_layout="nstream",
                                    b2_two_half=True,
                                    b2_deq0_first=True,
                                    b2_deq0_new_buffer=True,
                                    hoist_routing=True,
                                    d_layout="4slab",
                                    d_tok_tile=64,
                                    d_fp8_unpool=True,
                                    next_in_gather_static_fp8=True,
                                    causal_chunk_stream=True,
                                    stream_bf16=False,
                                    in_shard_map=True,
                                ),
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=(P("model", None),) * 4,
                                check_vma=False,
                            )
                        )
                        .lower(*p_specs)
                        .compile()
                    )
                    hlo = comp.as_text()
                    imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertIn("gmm_v2_fused_rs", hlo)
                    self.assertGreater(imem, 0)
                    self.assertIn((t_tot * 8, exp_tm), seen_tms)
                    del comp, hlo
                    gc.collect()

    def test_interpret_0ulp_parity_tm128_vs_tm256(self) -> None:
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
            Dimensions,
            GmmConfigs,
            InputConfigs,
            MetadataRef,
            TileSizes,
            WeightsRef,
            inner_kernel,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        m_tot, k_dim, n_half, tn = 256, 4096, 256, 512
        rng = np.random.default_rng(20261218)
        x_3d = _put(
            rng.normal(0, 0.5, (m_tot, k_dim // 128, 128)).astype(np.float16),
            jnp.bfloat16,
            Mesh(np.array(devs[:1]), ("model",)),
        )
        w1_u32 = jnp.asarray(
            rng.integers(0, 2**31 - 1, size=(k_dim // 8, tn), dtype=np.uint32)
        )
        s1_bf16 = jnp.asarray(
            np.exp(rng.normal(-2.2, 0.2, size=(k_dim // 512, tn))).astype(np.float32),
            jnp.bfloat16,
        )
        gs = jnp.full((1,), 0.125, dtype=jnp.float32)

        env = {
            **_base_exact_env(),
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        }
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(os.environ, env),
            jax.default_device(devs[0]),
        ):
            def _run(ctm: int) -> np.ndarray:
                cfgs = GmmConfigs(
                    dims=Dimensions(
                        size_m=32768,
                        size_k=k_dim,
                        size_n=tn,
                        size_group=1,
                        size_lhs_group=1,
                        size_lhs_sublane=8,
                    ),
                    tiles=TileSizes(tile_m=ctm, tile_k=k_dim, tile_n=tn),
                    lhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float8_e4m3fn.dtype,
                        quant_block_size=k_dim,
                        dtype=jnp.bfloat16,
                    ),
                    rhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float4_e2m1fn.dtype,
                        quant_block_size=512,
                        dtype=jnp.float4_e2m1fn,
                        has_bias=False,
                        has_scale=True,
                        packing=8,
                        num_quant_blocks=k_dim // 512,
                    ),
                    out_dtype=jnp.bfloat16,
                    acc_dtype=jnp.float32,
                    zero_init=False,
                    fuse_act="silu",
                )

                def _ker(x_r, w_r, s_r, gs_r, out_r, p1_r, sc_r, acc_r, mg_r, mo_r):
                    mg_r[0] = jnp.int32(0)
                    mo_r[0] = jnp.int32(0)
                    mo_r[1] = jnp.int32(ctm)
                    meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                    for m0 in range(0, m_tot, ctm):
                        inner_kernel(
                            None,
                            WeightsRef(weight=w_r, scale=s_r, bias=None),
                            out_r.at[pl.ds(m0, ctm), :],
                            p1_r,
                            acc_r,
                            meta,
                            cfgs=cfgs,
                            gs_gate_ref=gs_r,
                            gs_up_ref=gs_r,
                            scatter_mode=True,
                            _k_id=0,
                            _num_k=1,
                            _gm_id=0,
                            _n_id=0,
                            _num_n=1,
                            prequant_lhs_fp8_ref=p1_r,
                            prequant_lhs_scale_ref=sc_r,
                            skip_row_mask=True,
                            lhs_3d_vmem_ref=x_r.at[pl.ds(m0, ctm), :, :],
                            vectorized_dequant=True,
                        )

                jax.clear_caches()
                return np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((m_tot, n_half), jnp.bfloat16),
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((ctm, k_dim), jnp.float8_e4m3fn),
                            pltpu.VMEM((2, ctm, 128), jnp.float32),
                            pltpu.VMEM((ctm, tn), jnp.float32),
                            pltpu.SMEM((1,), jnp.int32),
                            pltpu.SMEM((2,), jnp.int32),
                        ],
                        interpret=interp,
                    )(x_3d, w1_u32, s1_bf16, gs).astype(jnp.float32)
                )

            out_128 = _run(128)
            out_256 = _run(256)
            self.assertTrue(np.isfinite(out_128).all())
            np.testing.assert_array_equal(out_128, out_256)


if __name__ == "__main__":
    unittest.main()
