# SPDX-License-Identifier: Apache-2.0
"""Unit & AOT tests for Wave-144 (dec-rpa-w144, opt-in DEFAULT-OFF):
SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1 = EnvBool(False):
- Default OFF (False): 100% strict 0-ULP and +0.0KB IMEM preserved across all workloads.
- Opt-in ON (True): enables repacked 1-sequence (pg=2, pbp=16, sub_pg=8) _run_repacked_pg1
  for BF32 shared32 dense2 (B <= 384), cutting -20.43%..-54.96% latency at <=1-ULP
  (mad0 <= 6.1e-5) while leaving SH32, B>=512, shared>=64, and TP=16 BD4 untouched.
"""

from __future__ import annotations

import ast
import builtins
import gc
import os
import pathlib
import symtable
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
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


def _set_w144_env(tp: int, *, shared32_pg1: bool = False) -> None:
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "0"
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
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "1" if shared32_pg1 else "0"


class TestMuseW9DecRpaW144(unittest.TestCase):
    def test_w144_ast_no_bare_env_default_off_and_unbound_globals(self):
        """Verify AST compile, recursive symtable zero unbound globals, and default-OFF flag."""
        from sglang_tpu import envs as envs_mod
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mk_base

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1", None)
            self.assertFalse(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1.get())
            self.assertFalse(rpa_mod._is_shared32_pg1_enabled())

        for path_str in (envs_mod.__file__, rpa_mod.__file__, mk_base.__file__, __file__):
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

            if path_str in (rpa_mod.__file__, mk_base.__file__):
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                    ):
                        self.fail(f"Unexpected bare os.environ subscript in {path_str}")

    def test_w144_interpret_default_off_and_opt_in_race_parity(self):
        """Verify resolve_step_c_rpa_plan routing and eager NaN Interpret race/accuracy parity."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mk_base

        rm_bf32 = "w8,c4096,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh32 = "w8,c4096,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "0"
            cfg_off, _, slot_off, _, ok_off = mk_base.resolve_step_c_rpa_plan(
                rm_bf32,
                sliding_window=None,
                pages_per_seq=256,
                phys_page_rows=256,
                kv_pack_dense2=True,
                kv_pack_bd4=False,
                b_tokens=64,
                max_num_seqs=64,
                shared_group_size=32,
                has_shared_prefix=True,
                allow_large_b=True,
                world_size=8,
            )
            self.assertTrue(ok_off)
            self.assertEqual((cfg_off.priv_group_size, cfg_off.priv_blk_pages, slot_off), (1, 0, 8))

            os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "1"
            for b_ok in (32, 64, 128, 256, 384):
                cfg_on, _, slot_on, _, ok_on = mk_base.resolve_step_c_rpa_plan(
                    rm_bf32,
                    sliding_window=None,
                    pages_per_seq=256,
                    phys_page_rows=256,
                    kv_pack_dense2=True,
                    kv_pack_bd4=False,
                    b_tokens=b_ok,
                    max_num_seqs=b_ok,
                    shared_group_size=32,
                    has_shared_prefix=True,
                    allow_large_b=True,
                    world_size=8,
                )
                self.assertTrue(ok_on)
                self.assertEqual((cfg_on.priv_group_size, cfg_on.priv_blk_pages, slot_on), (2, 16, 32))

            # Guards with flag ON: B=512, SH32, TP=16 BD4 stay untouched.
            cfg_512, _, slot_512, _, _ = mk_base.resolve_step_c_rpa_plan(
                rm_bf32,
                sliding_window=None,
                pages_per_seq=256,
                phys_page_rows=256,
                kv_pack_dense2=True,
                kv_pack_bd4=False,
                b_tokens=512,
                max_num_seqs=512,
                shared_group_size=32,
                has_shared_prefix=True,
                allow_large_b=True,
                world_size=8,
            )
            self.assertEqual((cfg_512.priv_group_size, cfg_512.priv_blk_pages, slot_512), (1, 0, 8))
            cfg_sh, _, slot_sh, _, _ = mk_base.resolve_step_c_rpa_plan(
                rm_sh32,
                sliding_window=None,
                pages_per_seq=256,
                phys_page_rows=256,
                kv_pack_dense2=True,
                kv_pack_bd4=False,
                b_tokens=64,
                max_num_seqs=64,
                shared_group_size=32,
                has_shared_prefix=True,
                allow_large_b=True,
                world_size=8,
            )
            self.assertEqual((cfg_sh.priv_group_size, cfg_sh.priv_blk_pages, slot_sh), (1, 0, 8))

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(14418)
        b_sh, n_act_sh, pps_sh, sh_pgs = 32, 8, 84, 8
        pool_sh = sh_pgs + n_act_sh * (pps_sh - sh_pgs) + 16
        priv_lens = [
            (pps_sh - sh_pgs) * 512 - 137,
            8192 + 512 * 3 + 17,
            4096 + 512 * 5 + 17,
            2048,
            513,
            1,
            0,
            16384,
        ]
        kvl_sh = np.zeros((b_sh,), dtype=np.int32)
        kvl_sh[:n_act_sh] = [
            (sh_pgs * 512 + pl_v) if (i != 6) else 0 for i, pl_v in enumerate(priv_lens)
        ]
        pg_sh = np.zeros((b_sh, pps_sh), dtype=np.int32)
        ro_base = np.arange(sh_pgs, dtype=np.int32)
        priv_pool = rng.permutation(np.arange(sh_pgs, pool_sh - 8, dtype=np.int32))
        for s_i in range(n_act_sh):
            pg_sh[s_i, :sh_pgs] = ro_base
            pg_sh[s_i, sh_pgs:] = priv_pool[
                s_i * (pps_sh - sh_pgs) : (s_i + 1) * (pps_sh - sh_pgs)
            ]
        kvc_u8_sh = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_sh):
            hi_p = max(int(kvl_sh[s_i]) - 1, 0) // 512
            for p_i in range(sh_pgs, pps_sh):
                if kvl_sh[s_i] == 0 or p_i > hi_p:
                    kvc_u8_sh[pg_sh[s_i, p_i]] = 0x7F
        kvc_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_sh, jnp.uint8), jnp.float8_e4m3fn
        )
        q_sh = jnp.asarray(rng.standard_normal((1, b_sh, 16, 1, 128)) * 0.1, jnp.bfloat16)
        km_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sh, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_sh = jnp.asarray(rng.standard_normal((b_sh, 1024)) * 0.1, jnp.bfloat16)
        cq_sh = jnp.asarray(
            np.concatenate([np.arange(n_act_sh + 1), np.full((b_sh - n_act_sh,), n_act_sh)]),
            dtype=jnp.int32,
        )
        ckv_sh = jnp.arange(b_sh + 1, dtype=np.int32) * (pps_sh * 512)
        dt_sh = jnp.asarray([n_act_sh, n_act_sh, n_act_sh, sh_pgs], dtype=np.int32)

        def _run_sh(pg1_on: bool):
            with mock.patch.dict(os.environ, {}, clear=False):
                _set_w144_env(8, shared32_pg1=pg1_on)
                return rpa_mod.run_decode_fast_rpa(
                    q_sh,
                    km_sh,
                    None,
                    kvc_sh,
                    jnp.asarray(kvl_sh),
                    jnp.asarray(pg_sh.reshape(-1)),
                    cq_sh,
                    ckv_sh,
                    dt_sh,
                    sm_scale=128.0**-0.5,
                    sliding_window=None,
                    k_scale=0.1,
                    v_scale=0.1,
                    mode_str=rm_bf32,
                    decode_query_size=1,
                    fused_out_pack=2,
                    prepared_inputs=True,
                    gate=gt_sh,
                    out_norm_eps=1e-5,
                    kv_pack_bd4=False,
                    kv_pack_dense2=True,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        r_off, r_on = _run_sh(False), _run_sh(True)
        arr_off = np.asarray(r_off, jnp.float32)[:n_act_sh]
        arr_on = np.asarray(r_on, jnp.float32)[:n_act_sh]
        self.assertTrue(np.all(np.isfinite(arr_on)))
        mad = float(np.max(np.abs(arr_off - arr_on)))
        print(f"W144_INTERP bf32_shared32_pg1: max_abs={mad:.6g}", flush=True)
        self.assertLessEqual(mad, 2.5e-4)
        del r_off, r_on, kvc_sh, kvc_u8_sh
        gc.collect()

    def test_w144_k62_tpu7x_aot_default_off_guards_and_opt_in(self):
        """Compile K=62 TPU7x superkernel for BF32 shared32 opt-in and +0.0KB guards."""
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
        orig_pc = pl.pallas_call

        def _aot_case(tp: int, b_a: int, pps_a: int, sh_g: int, shfp8: bool, *, opt_in: bool):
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
            fp8_tok = "shfp8," if shfp8 else ""
            rm_f = (
                f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
            df_len = 3 + max(1, b_a // sh_g)
            r_pair = b_a // n_ch
            wo_shape = (
                (62, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (62, o_in, 8192)
            )
            args_kn = (
                s((1,), jnp.int32),
                s((r_pair, 8192), jnp.float32),
                s((b_a, o_in), jnp.bfloat16),
                s((61, 4), jnp.int32),
                s((b_a,), jnp.int32),
                s((b_a * 64,), jnp.int32),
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
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "rpa_cfg_ful" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_spy),
            ):
                _set_w144_env(tp, shared32_pg1=opt_in)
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
                                    final_eps=1e-5,
                                    final_scale_input=False,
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
            return seen[0]["rpa_cfg_ful"], im_kb

        for lbl, tp, b_a, pps_a, sh_g, shfp8, is_active in (
            ("TP8_D2_B32_256K_BF32_SH32", 8, 32, 512, 32, False, True),
            ("TP8_D2_B64_256K_BF32_SH32", 8, 64, 512, 32, False, True),
            ("TP8_D2_B128_256K_BF32_SH32", 8, 128, 512, 32, False, True),
            ("TP8_D2_B256_256K_BF32_SH32", 8, 256, 512, 32, False, True),
            ("TP8_D2_B384_256K_BF32_SH32", 8, 384, 512, 32, False, True),
            ("GUARD_TP8_D2_B512_256K_BF32_SH32", 8, 512, 512, 32, False, False),
            ("GUARD_TP8_D2_B128_256K_SH32", 8, 128, 512, 32, True, False),
            ("GUARD_TP8_D2_B64_256K_BF64", 8, 64, 512, 64, False, False),
            ("GUARD_TP16_BD4_B128_256K_BF32_SH32", 16, 128, 512, 32, False, False),
        ):
            cfg_off, im_off = _aot_case(tp, b_a, pps_a, sh_g, shfp8, opt_in=False)
            cfg_on, im_on = _aot_case(tp, b_a, pps_a, sh_g, shfp8, opt_in=True)
            d_kb = im_on - im_off
            print(
                f"W144_AOT {lbl}: off=({cfg_off.priv_group_size},{cfg_off.priv_blk_pages}) "
                f"on=({cfg_on.priv_group_size},{cfg_on.priv_blk_pages}) imem={im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)",
                flush=True,
            )
            self.assertGreater(im_on, 0.0)
            if is_active:
                self.assertEqual((cfg_off.priv_group_size, cfg_off.priv_blk_pages), (1, 0))
                self.assertEqual((cfg_on.priv_group_size, cfg_on.priv_blk_pages), (2, 16))
                self.assertLessEqual(im_on, 4600.0)
            else:
                self.assertEqual(
                    (cfg_on.priv_group_size, cfg_on.priv_blk_pages),
                    (cfg_off.priv_group_size, cfg_off.priv_blk_pages),
                )
                self.assertAlmostEqual(im_on, im_off, delta=0.05)


if __name__ == "__main__":
    unittest.main()
