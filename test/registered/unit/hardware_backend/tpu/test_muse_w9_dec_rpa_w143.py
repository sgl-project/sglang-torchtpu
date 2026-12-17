# SPDX-License-Identifier: Apache-2.0
"""Unit & AOT tests for Wave-143 (dec-rpa-w143, 100% STRICT 0-ULP):
Per-sequence K_s+QK_s || V_{s-1}+PV_{s-1} || SM_s pipeline in `rpa_v3_decode_fast.py`
for `kv_pack_dense2 and init_from_hoist and grp_sz >= 2` (TP=8 D2 grouped ring4k,
including B=512; -2.0KB IMEM, up to -0.559ms at 256K, strict 0-ULP).
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import gc
import os
import pathlib
import symtable
import unittest
from unittest import mock

import jax
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _make_eager_nan_interpret():
    try:
        return pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
        )
    except TypeError:
        return pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True)


def _set_w143_env(tp: int, *, lhs_fp8: bool = False) -> None:
    is_tp16 = tp == 16
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "0" if is_tp16 else "1"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "1" if is_tp16 else "0"
    if not is_tp16:
        os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if is_tp16 else "weighted"
    )
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "1" if lhs_fp8 else "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE"] = "statx"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = "128"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M"] = "32"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE"] = "adaptive"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES"] = "3"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE"] = "b64_all"
    os.environ["SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_V2"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_W8"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K"] = "0"


class TestMuseW9DecRpaW143(unittest.TestCase):
    def test_w143_ast_no_bare_env_and_unbound_globals(self):
        """Verify AST compile, recursive symtable zero unbound globals, and zero bare os.environ."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        self.assertTrue(bool(rpa_mod._ENABLE_W143_D2_SEQ_PIPE))
        for path_str in (rpa_mod.__file__, __file__):
            src = pathlib.Path(path_str).read_text()
            tree = ast.parse(src, filename=path_str)
            compile(tree, path_str, "exec")

            root_tbl = symtable.symtable(src, path_str, "exec")
            top_names = (
                set(root_tbl.get_identifiers())
                | set(dir(builtins))
                | {"__file__", "__name__", "__package__", "__builtins__", "__doc__"}
            )
            unbound = []

            def _walk(tbl):
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top_names:
                        unbound.append((tbl.get_name(), sym.get_name()))
                for child in tbl.get_children():
                    _walk(child)

            _walk(root_tbl)
            self.assertEqual(unbound, [], f"Unbound globals in {path_str}: {unbound}")

            if path_str == rpa_mod.__file__:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                    ):
                        self.fail(f"Unexpected bare os.environ subscript in {path_str}")

    def test_w143_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity across D2 g=2/4 and BD4 guard."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(14318)
        orig_parse = rpa_mod.parse_decode_fast_config
        self.assertTrue(bool(rpa_mod._ENABLE_W143_D2_SEQ_PIPE))

        cases = (
            ("d2_g2_c16k_mix_pbf16", False, 16, 12, 68, 16384, 32, 2, 5, True, "mixed"),
            ("d2_g4_c8k_unif_pbf16", False, 16, 16, 32, 8192, 16, 4, 4, True, "uniform"),
            ("d2_g2_c8k_mix_f32pv", False, 8, 8, 36, 8192, 16, 2, 4, False, "mixed"),
            ("bd4_g2_c16k_guard", True, 16, 8, 68, 16384, 32, 2, 4, True, "mixed"),
        )
        for lbl, is_bd4, b_rg, n_act_rg, pps_rg, c_sz, m_pg, grp_rg, slots_rg, pbf16, pat in cases:
            with self.subTest(lbl=lbl):
                phys_r = 128 if is_bd4 else 256
                q_h = 8 if is_bd4 else 16
                out_cols = 512 if is_bd4 else 1024
                pool_rg = n_act_rg * pps_rg + 16
                if pat == "uniform":
                    kvl_rg = np.full((b_rg,), pps_rg * 512, dtype=np.int32)
                else:
                    lens_rg = [
                        pps_rg * 512 - 137,
                        0,
                        pps_rg * 512,
                        1,
                        511,
                        512,
                        513,
                        4095,
                        4096,
                        4097,
                        16384 + 17,
                        8193,
                    ]
                    kvl_rg = np.zeros((b_rg,), dtype=np.int32)
                    kvl_rg[:n_act_rg] = [lens_rg[i % len(lens_rg)] for i in range(n_act_rg)]
                pg_rg = np.zeros((b_rg, pps_rg), dtype=np.int32)
                pg_rg[:n_act_rg] = (
                    rng.permutation(pool_rg - 8)[: n_act_rg * pps_rg]
                    .astype(np.int32)
                    .reshape(n_act_rg, pps_rg)
                )
                kvc_u8_rg = rng.integers(
                    0x30, 0x3D, size=(pool_rg, phys_r, 1, 4, 128), dtype=np.uint8
                )
                for s_i in range(n_act_rg):
                    hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
                    for p_i in range(pps_rg):
                        if kvl_rg[s_i] == 0 or p_i > hi_p:
                            kvc_u8_rg[pg_rg[s_i, p_i]] = 0x7F
                kvc_rg = jax.lax.bitcast_convert_type(
                    jnp.asarray(kvc_u8_rg, jnp.uint8), jnp.float8_e4m3fn
                )
                q_rg = jnp.asarray(
                    rng.standard_normal((1, b_rg, q_h, 1, 128)) * 0.1, jnp.bfloat16
                )
                km_rg = jax.lax.bitcast_convert_type(
                    jnp.asarray(rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)),
                    jnp.float8_e4m3fn,
                )
                gt_rg = jnp.asarray(
                    rng.standard_normal((b_rg, out_cols)) * 0.1, jnp.bfloat16
                )
                cq_rg = jnp.asarray(
                    np.concatenate(
                        [np.arange(n_act_rg + 1), np.full((b_rg - n_act_rg,), n_act_rg)]
                    ),
                    dtype=jnp.int32,
                )
                ckv_rg = jnp.arange(b_rg + 1, dtype=np.int32) * (pps_rg * 512)
                dt_rg = jnp.asarray([n_act_rg, n_act_rg, n_act_rg], dtype=np.int32)
                pfx = "tp16," if is_bd4 else ""
                pbf_tok = ",pbf16" if pbf16 else ""
                rm_rg = f"{pfx}w8,noadapt,hoistkv,foldcol{pbf_tok},batch2,batch4,swanoz,noquest"

                def _run_case(on: bool):
                    with (
                        mock.patch.object(rpa_mod, "_ENABLE_W143_D2_SEQ_PIPE", on),
                        mock.patch.object(
                            rpa_mod,
                            "parse_decode_fast_config",
                            lambda *a, **kw: dataclasses.replace(
                                orig_parse(*a, **kw),
                                loop_kind="ring4k",
                                chunk_sz=c_sz,
                                max_ring_pages=m_pg,
                                ring_group_size=grp_rg,
                                num_slots=slots_rg,
                                pv_bf16=pbf16,
                            ),
                        ),
                    ):
                        return rpa_mod.run_decode_fast_rpa(
                            q_rg,
                            km_rg,
                            None,
                            kvc_rg,
                            jnp.asarray(kvl_rg),
                            jnp.asarray(pg_rg.reshape(-1)),
                            cq_rg,
                            ckv_rg,
                            dt_rg,
                            sm_scale=128.0**-0.5,
                            sliding_window=None,
                            k_scale=0.1,
                            v_scale=0.13,
                            mode_str=rm_rg,
                            decode_query_size=1,
                            fused_out_pack=2,
                            prepared_inputs=True,
                            gate=gt_rg,
                            out_norm_eps=1e-5,
                            kv_pack_bd4=is_bd4,
                            kv_pack_dense2=(not is_bd4),
                            shared_pages=None,
                            interpret=ip_race,
                        )[0]

                r0, r1 = _run_case(False), _run_case(True)
                u0 = np.asarray(jax.lax.bitcast_convert_type(r0, jnp.uint16))[:n_act_rg]
                u1 = np.asarray(jax.lax.bitcast_convert_type(r1, jnp.uint16))[:n_act_rg]
                neq = int(np.sum(u0 != u1))
                md = float(
                    np.max(
                        np.abs(
                            np.asarray(r0, jnp.float32)[:n_act_rg]
                            - np.asarray(r1, jnp.float32)[:n_act_rg]
                        )
                    )
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(r1, jnp.float32)[:n_act_rg])), lbl)
                print(f"W143_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
                self.assertEqual(neq, 0, lbl)
                self.assertEqual(md, 0.0, lbl)
                del r0, r1, kvc_rg, kvc_u8_rg
                gc.collect()

    def test_w143_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel verifying IMEM reduction on TP=8 B=512 and +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )

        def _aot_imem(
            tp: int, b_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w143: bool
        ) -> float:
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is_tp16 else 1280
            phys_r = 128 if is_tp16 else 256
            v_cols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            pfx = "tp16," if is_tp16 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            if sh_g > 0:
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = (
                    f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                )
                df_len = 3 + max(1, b_a // sh_g)
            else:
                rm_f = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                df_len = 3
            r_pair = b_a // n_ch
            wo_shape = (
                (62, 8192, 4096) if (b_a >= 256 and r_pair >= 16) else (62, o_in, 8192)
            )
            args_kn = (
                s((1,), jnp.int32),
                s((r_pair, 8192), jnp.float32),
                s((b_a, o_in), jnp.bfloat16),
                s((61, 4), jnp.int32),
                s((b_a,), jnp.int32),
                s((b_a * 34,), jnp.int32),
                s((b_a * pps_a,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s(wo_shape, jnp.float8_e4m3fn),
                s((62, 8192, 2048), jnp.float8_e4m3fn),
                s((62, 8192, 256), jnp.bfloat16),
                s((62, e_loc, 4096, 8192), jnp.float4_e2m1fn),
                s((62, e_loc, 8, 8192), jnp.bfloat16),
                s((62, e_loc, 4096, 4096), jnp.float4_e2m1fn),
                s((62, e_loc, 8, 4096), jnp.bfloat16),
                s((62, 4096, 4096), jnp.float8_e4m3fn),
                s((61, 8192, qkv_c), jnp.float8_e4m3fn),
                s((61, 8192, o_in), jnp.float8_e4m3fn),
                s((62, 2, v_cols), jnp.float32),
                s((46, 580, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 580, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_a, 2, 128), jnp.float32),
                s((62, 4), jnp.float32),
                s((62, 4, 4096, 8192), jnp.float4_e2m1fn),
                s((62, 4, 8, 8192), jnp.bfloat16),
                s((62, 4, 4096, 4096), jnp.float4_e2m1fn),
                s((62, 4, 8, 4096), jnp.bfloat16),
                s((62, 4, tp * 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(
                rpa_mod, "_ENABLE_W143_D2_SEQ_PIPE", enable_w143
            ):
                _set_w143_env(tp, lhs_fp8=fp8)
                with jax.set_mesh(mesh):
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                                    *a[:24],
                                    cos_sin_step=a[24],
                                    free_params_stack=a[25],
                                    rep_w1_stack=a[26],
                                    rep_s1_stack=a[27],
                                    rep_w2_stack=a[28],
                                    rep_s2_stack=a[29],
                                    replica_meta_stack=a[30],
                                    k_summary_full=None,
                                    world_size=tp,
                                    has_rope_any=True,
                                    swa_has_rope=True,
                                    ful_has_rope=False,
                                    rpa_sliding_window_swa=2047,
                                    rpa_mode_str_swa=rm_s,
                                    rpa_mode_str_ful=rm_f,
                                    kv_pack_dense2=(not is_tp16),
                                    kv_pack_bd4=is_tp16,
                                    replica_cost_mode=("tiles" if is_tp16 else "weighted"),
                                    ep_axis_name="model",
                                    allow_large_b=(b_a >= 128),
                                    final_norm_only_last=True,
                                    final_eps=1e-6,
                                    final_scale_input=True,
                                    l0_attn_first=True,
                                ),
                                mesh=mesh,
                                in_specs=(P(),) * len(args_kn),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )
                        .lower(*sh_a)
                        .compile()
                    )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        for lbl, tp, b_a, pps_a, sh_g, fp8, max_d_kb in (
            ("TP8_D2_B512_256K_BF", 8, 512, 512, 0, False, -0.5),
            ("TP8_D2_B512_256K_W4", 8, 512, 512, 0, True, -0.5),
            ("TP8_D2_B512_64K_BF", 8, 512, 128, 0, False, -0.5),
            ("GUARD_TP16_BD4_B512_256K", 16, 512, 512, 0, False, 0.0),
            ("GUARD_TP8_D2_B384_64K_SH64", 8, 384, 128, 64, True, 0.0),
        ):
            im_off = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w143=False)
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w143=True)
            d_kb = im_on - im_off
            print(f"W143_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
            self.assertGreater(im_on, 0.0)
            self.assertLessEqual(
                d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB"
            )
            if lbl.startswith("GUARD_"):
                self.assertAlmostEqual(
                    im_on, im_off, delta=0.05, msg=f"{lbl}: expected exact +0.0KB guard"
                )


if __name__ == "__main__":
    unittest.main()
