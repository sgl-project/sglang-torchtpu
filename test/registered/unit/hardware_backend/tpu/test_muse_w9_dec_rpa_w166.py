"""Unit & TPU7x K=62 AOT tests for dec-rpa-w166 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals) + default-ON flag check.
2. Eager race-checked NaN Interpret strict 0-ULP parity (_ENABLE_W166_LC10_PG1_PT16=True vs False):
   - TP=16 BD4 PT16 (PV(0,32) || QK(1,16)) across 24K exact/unaligned/all-bucket tails + inactive.
   - TP=16 BD4 16K pad70 (uniform stays _pipe_uniform; skew enters _pipe_mixed) & 11K act70.
   - TP=8 D2 24K _use_pg1_always, 16K pad70 skew, and 11K act70 skew.
3. TPU7x K=62 AOT contracts + strict +0.0KB byte-identical isolation guards:
   - TP=16 BD4 B=512 16K S4G2 promotion (c=16384, s=4, g=2) + 20K/24K PT16 + 11K act70 + B=384 24K.
   - TP=8 D2 B=512 24K/16K/11K IMEM caps.
   - Strict +0.0KB IMEM isolation for TP=16 32K/64K RG, TP=16 SH128, TP=8 32K RG, TP=8 SH32.
"""
from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
import gc
import io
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


_REPO = pathlib.Path(__file__).resolve().parents[5]
_RPAD_FILE = _REPO / "sglang_tpu/attention/pallas/rpa_v3_decode_fast.py"
_KN_FILE = _REPO / "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py"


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


def _set_w166_env(*, tp: int = 16, lhs_fp8: str = "0") -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "tiles"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = lhs_fp8
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE"] = "statx"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = (
        "64" if lhs_fp8 == "1" else "128"
    )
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
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_V2"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_W8"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "0"


def _build_rg_fixture(
    rng: np.random.Generator,
    *,
    is_bd4: bool,
    kvl_list: list[int],
    pps: int,
):
    b_toks = len(kvl_list)
    n_act = sum(1 for v in kvl_list if v > 0)
    phys = 128 if is_bd4 else 256
    q_h = 8 if is_bd4 else 16
    pool_sz = b_toks * pps + 16
    kvl = np.asarray(kvl_list, dtype=np.int32)
    pg_mat = rng.permutation(np.arange(pool_sz - 8, dtype=np.int32))[: b_toks * pps].reshape(
        b_toks, pps
    )
    kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_sz, phys, 1, 4, 128), dtype=np.uint8)
    # Poison unused & OOB pages with FP8 NaN (0x7F) to catch any out-of-range reads.
    for s_i in range(b_toks):
        hi_p = max(int(kvl[s_i]) - 1, 0) // 512
        for p_i in range(pps):
            if kvl[s_i] == 0 or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
    kvc_u8[pool_sz - 8 :] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, b_toks, q_h, 1, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(b_toks, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((b_toks, q_h * 64)) * 0.1, jnp.bfloat16)
    cq = jnp.arange(b_toks + 1, dtype=jnp.int32)
    ckv = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps * 512)
    dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt


class TestMuseW9DecRpaW166(unittest.TestCase):
    def test_w166_ast_symtable_and_flag_default(self):
        """Pure-fs AST compile, recursive symtable (0 unbound globals), and default-ON flag."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        self.assertIs(rpa_mod._ENABLE_W166_LC10_PG1_PT16, True)
        for p in (_RPAD_FILE, _KN_FILE, pathlib.Path(__file__)):
            src = p.read_text()
            tree = ast.parse(src, filename=str(p))
            compile(tree, str(p), "exec")
            top = symtable.symtable(src, str(p), "exec")
            top_names = set(dir(builtins)) | {s.get_name() for s in top.get_symbols()}
            unbound = []

            def _walk(tbl):
                for s in tbl.get_symbols():
                    if s.is_global() and s.is_referenced() and s.get_name() not in top_names:
                        unbound.append((tbl.get_name(), s.get_name()))
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)
            self.assertEqual(unbound, [], f"Unbound globals in {p}: {unbound}")
        print("W166_AST_SYMTABLE_OK", flush=True)

    def test_w166_interpret_race_and_0ulp_parity(self):
        """Eager race-checked NaN Interpret strict 0-ULP across PT16, pad70, act70 (BD4 & D2)."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(2026166)

        rm_bd4_s4g2 = "tp16,w8,c16384,s4,g2,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_bd4_c8k = "tp16,w8,c8192,s3,g4,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_s4g2 = "w8,c16384,s4,g2,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_c4k = "w8,c4096,s4,g4,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        cases = (
            # 1. BD4 24K PT16 (exact 48pg + unaligned 41..47pg + all-bucket mix + inactive seq)
            (
                "BD4_24K_PT16_EXACT_UNAL",
                True,
                rm_bd4_s4g2,
                49,
                [48 * 512, 48 * 512 - 73, 41 * 512 + 17, 45 * 512 - 3],
            ),
            (
                "BD4_24K_PT16_ALL_BUCKETS",
                True,
                rm_bd4_s4g2,
                57,
                [
                    55 * 512 - 19,  # >48pg -> _do_pt
                    48 * 512,       # 48pg  -> _do_pt16
                    41 * 512 + 1,   # 42pg  -> _do_pt16 + _zp_pt16
                    40 * 512 - 11,  # 40pg  -> _do_ot + 8pg
                    33 * 512,       # 33pg  -> _do_ot + 1pg
                    32 * 512,       # 32pg  -> _run_big0
                    7 * 512 - 5,    # 7pg   -> _run_small
                    0,              # inactive
                ],
            ),
            # 2. BD4 16K pad70 (uniform >=70% stays _pipe_uniform; skew <70% takes _pipe_mixed)
            (
                "BD4_16K_PAD70_UNIF",
                True,
                rm_bd4_s4g2,
                33,
                [32 * 512, 31 * 512 - 7, 30 * 512 + 13, 32 * 512 - 1],
            ),
            (
                "BD4_16K_PAD70_SKEW",
                True,
                rm_bd4_s4g2,
                33,
                [32 * 512, 5 * 512 - 9, 4 * 512 + 3, 6 * 512],
            ),
            # 3. BD4 11K act70 (mix >=70% stays _pipe_uniform; skew <70% takes _pipe_mixed)
            (
                "BD4_11K_ACT70_MIX",
                True,
                rm_bd4_c8k,
                25,
                [24 * 512, 22 * 512 - 11, 19 * 512 + 5, 21 * 512],
            ),
            (
                "BD4_11K_ACT70_SKEW",
                True,
                rm_bd4_c8k,
                25,
                [23 * 512 - 7, 4 * 512 + 1, 3 * 512, 5 * 512 - 3],
            ),
            # 4. D2 24K _use_pg1_always + 16K pad70 skew + 11K act70 skew
            (
                "D2_24K_PG1_ALWAYS",
                False,
                rm_d2_s4g2,
                49,
                [48 * 512 - 13, 40 * 512 + 7, 12 * 512 - 1, 0],
            ),
            (
                "D2_16K_PAD70_SKEW",
                False,
                rm_d2_s4g2,
                33,
                [32 * 512 - 5, 4 * 512, 6 * 512 - 3, 5 * 512 + 9],
            ),
            (
                "D2_11K_ACT70_SKEW",
                False,
                rm_d2_c4k,
                25,
                [23 * 512 - 5, 4 * 512 + 7, 3 * 512, 5 * 512 - 1],
            ),
        )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl, is_bd4, rm_f, pps, kvl_list in cases:
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt = _build_rg_fixture(
                    rng, is_bd4=is_bd4, kvl_list=kvl_list, pps=pps
                )
                act_mask = np.asarray([v > 0 for v in kvl_list], dtype=bool)

                def _run(enabled: bool):
                    with mock.patch.object(rpa_mod, "_ENABLE_W166_LC10_PG1_PT16", enabled):
                        o, kvc_out = rpa_mod.run_decode_fast_rpa(
                            q,
                            km,
                            None,
                            kvc,
                            kvl,
                            pg_f,
                            cq,
                            ckv,
                            dt,
                            sm_scale=128.0 ** -0.5,
                            sliding_window=None,
                            k_scale=0.1,
                            v_scale=0.13,
                            mode_str=rm_f,
                            decode_query_size=1,
                            fused_out_pack=2,
                            prepared_inputs=True,
                            gate=gt,
                            out_norm_eps=1e-5,
                            kv_pack_bd4=is_bd4,
                            kv_pack_dense2=(not is_bd4),
                            shared_pages=None,
                            interpret=ip_race,
                        )
                        return np.asarray(o), np.asarray(jax.lax.bitcast_convert_type(kvc_out, jnp.uint8))

                o_off, kv_off = _run(False)
                o_on, kv_on = _run(True)
                self.assertTrue(np.all(np.isfinite(o_on[act_mask].astype(np.float32))), lbl)
                self.assertTrue(
                    np.array_equal(o_off[act_mask].view(np.uint16), o_on[act_mask].view(np.uint16)),
                    lbl,
                )
                self.assertTrue(np.array_equal(kv_off, kv_on), lbl)
                print(f"W166_INTERP_{lbl}_0ULP_OK", flush=True)
                gc.collect()

    def test_w166_tpu7x_k62_aot_contracts_and_isolation(self):
        """TPU7x K=62 AOT contracts (BD4 16K S4G2 + 20K/24K PT16 + D2 11K..24K) & +0.0KB isolation."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        topo8 = topologies.get_topology_desc(topology_name="tpu7x:2x2", platform="tpu")
        mesh8 = Mesh(np.array(topo8.devices), ("model",))
        topo16 = topologies.get_topology_desc(topology_name="tpu7x:2x4", platform="tpu")
        mesh16 = Mesh(np.array(topo16.devices), ("model",))

        k_tot, k_qkv = 62, 61
        pool_pg, n_rep = 2048, 4

        def _compile_kn(
            *,
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            enable_w166: bool,
        ) -> tuple[dict, float]:
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            sh = NamedSharding(mesh, P())
            e_loc = 16 if is_tp16 else 32
            phys = 128 if is_tp16 else 256
            o_in = 512 if is_tp16 else 1024
            qkv_c = 640 if is_tp16 else 1280
            gate_c = 512 if is_tp16 else 1024
            pre_cols = 2048
            v_cols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            r_pair = b_a // (8 if is_tp16 else 4)
            wo_sh = (
                (k_tot, 8192, 4096)
                if (b_a >= 256 and r_pair >= 16)
                else (k_tot, o_in, 8192)
            )
            rm_s = (
                "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if is_tp16
                else "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
            dist_f_len = 3 + ((b_a // sh_g) if sh_g > 0 else 0)
            specs = (
                ((1,), jnp.int32),
                ((r_pair, 8192), jnp.float32),
                ((b_a, o_in), jnp.bfloat16),
                ((k_qkv, 4), jnp.int32),
                ((b_a,), jnp.int32),
                ((b_a * pps_a,), jnp.int32),
                ((b_a * pps_a,), jnp.int32),
                ((b_a + 1,), jnp.int32),
                ((b_a + 1,), jnp.int32),
                ((3,), jnp.int32),
                ((dist_f_len,), jnp.int32),
                (wo_sh, jnp.float8_e4m3fn),
                ((k_tot, 8192, 2048), jnp.float8_e4m3fn),
                ((k_tot, 8192, 256), jnp.bfloat16),
                ((k_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn),
                ((k_tot, e_loc, 8, 8192), jnp.bfloat16),
                ((k_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn),
                ((k_tot, e_loc, 8, 4096), jnp.bfloat16),
                ((k_tot, 4096, 4096), jnp.float8_e4m3fn),
                ((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
                ((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
                ((k_tot, 2, v_cols), jnp.float32),
                ((46, pool_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                ((16, pool_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                ((b_a, 2, 128), jnp.float32),
                ((k_tot, 4), jnp.float32),
                ((k_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn),
                ((k_tot, n_rep, 8, 8192), jnp.bfloat16),
                ((k_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn),
                ((k_tot, n_rep, 8, 4096), jnp.bfloat16),
                ((k_tot, 4, tp * n_rep), jnp.int32),
            )
            sh_a = tuple(jax.ShapeDtypeStruct(sp, dt, sharding=sh) for sp, dt in specs)
            orig_pc = pl.pallas_call
            seen: list[dict] = []

            def _wrap_pc(fn, *a, **kw):
                if getattr(fn, "keywords", None) and "rpa_cfg_ful" in fn.keywords:
                    seen.append(fn.keywords)
                return orig_pc(fn, *a, **kw)

            def _call(*xs):
                (
                    rk, sc, ga, lm, kvl_, pgs, pgf, cq, ckv, ds, df, wo,
                    wp, wr, w1, s1, w2, s2, wpo, wqkv, wgt, vecs, kvs, kvf,
                    cs, fp, rw1, rs1, rw2, rs2, rmeta,
                ) = xs
                return mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    rk[0], sc, ga, lm, kvl_, pgs, pgf, cq, ckv, ds, df,
                    wo, wp, wr, w1, s1, w2, s2, wpo, wqkv, wgt, vecs, kvs, kvf,
                    cos_sin_step=cs, free_params_stack=fp,
                    rep_w1_stack=rw1, rep_s1_stack=rs1, rep_w2_stack=rw2, rep_s2_stack=rs2,
                    replica_meta_stack=rmeta, k_summary_full=None,
                    world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=(not is_tp16), kv_pack_bd4=is_tp16,
                    replica_cost_mode=("tiles" if is_tp16 else "weighted"), ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(rpa_mod, "_ENABLE_W166_LC10_PG1_PT16", enable_w166),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w166_env(tp=tp, lhs_fp8="0")
                with jax.set_mesh(mesh):
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                _call,
                                mesh=mesh,
                                in_specs=(P(),) * len(sh_a),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )
                        .lower(*sh_a)
                        .compile()
                    )
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
            self.assertEqual(len(seen), 1, (tp, b_a, pps_a, sh_g))
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        rm_rg16 = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh128_16 = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Target TPU7x K=62 AOT contracts (0 VMEM OOM + IMEM caps + BD4 16K S4G2 config)
        for lbl, tp, b_a, pps_a, rm_f, want_cfg, cap_kb in (
            ("TP16_B512_RG_24K_PT16",  16, 512, 49, rm_rg16, (16384, 4, 2), 4100.0),
            ("TP16_B512_RG_20K_PT16",  16, 512, 41, rm_rg16, (16384, 4, 2), 4100.0),
            ("TP16_B512_RG_16K_S4G2",  16, 512, 33, rm_rg16, (16384, 4, 2), 4350.0),
            ("TP16_B512_RG_11K_ACT70", 16, 512, 25, rm_rg16, None,          4300.0),
            ("TP16_B384_RG_24K_PT16",  16, 384, 49, rm_rg16, (16384, 3, 4), 5050.0),
            ("TP8_B512_RG_24K_PG1",     8, 512, 49, rm_rg8,  (16384, 5, 2), 5300.0),
            ("TP8_B512_RG_16K_PAD70",   8, 512, 33, rm_rg8,  (16384, 5, 2), 5900.0),
            ("TP8_B512_RG_11K_ACT70",   8, 512, 25, rm_rg8,  None,          4650.0),
        ):
            kw, im_kb = _compile_kn(tp=tp, b_a=b_a, pps_a=pps_a, sh_g=0, rm_f=rm_f, enable_w166=True)
            cf = kw["rpa_cfg_ful"]
            if want_cfg is not None:
                self.assertEqual(
                    (cf.chunk_sz, cf.num_slots, cf.ring_group_size), want_cfg, (lbl, cf)
                )
            self.assertGreater(im_kb, 0.0, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W166_AOT {lbl}: ful=({cf.chunk_sz},s={cf.num_slots},g={cf.ring_group_size}) "
                f"imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Strict +0.0KB byte-identical isolation guards (>=32K RG & SH* on both TP=16 & TP=8)
        for lbl, tp, b_a, pps_a, sh_g, rm_f in (
            ("ISO_TP16_B512_RG_32K",     16, 512,  65,   0, rm_rg16),
            ("ISO_TP16_B512_RG_64K",     16, 512, 129,   0, rm_rg16),
            ("ISO_TP16_B512_SH128_128K", 16, 512, 257, 128, rm_sh128_16),
            ("ISO_TP8_B512_RG_32K",       8, 512,  65,   0, rm_rg8),
            ("ISO_TP8_B512_SH32_128K",    8, 512, 257,  32, rm_sh32_8),
        ):
            _, im_off = _compile_kn(tp=tp, b_a=b_a, pps_a=pps_a, sh_g=sh_g, rm_f=rm_f, enable_w166=False)
            _, im_on = _compile_kn(tp=tp, b_a=b_a, pps_a=pps_a, sh_g=sh_g, rm_f=rm_f, enable_w166=True)
            self.assertEqual(im_on, im_off, f"Isolation broke on {lbl}: {im_off:.1f}->{im_on:.1f}KB")
            print(f"W166_ISO {lbl}: imem={im_off:.1f}->{im_on:.1f}KB (+0.0KB)", flush=True)


if __name__ == "__main__":
    unittest.main()
