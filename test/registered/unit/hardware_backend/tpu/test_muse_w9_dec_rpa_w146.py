# SPDX-License-Identifier: Apache-2.0
"""Unit & TPU7x AOT tests for Wave-146 (dec-rpa-w146, 100% STRICT 0-ULP):
Extend TP=8 D2 non-Quest page-table SMEM hoist (`_d2_b128_keep_pg_smem`,
`pg_ful_in_hbm=False`) to `rows in (256, 384, 512)` when
`max_num_seqs * pps_ful * 4 <= 260 * 1024` (and total SMEM <= 960 KiB),
while keeping larger-table B>=256 shapes and TP=16 BD4 on HBM page tables.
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
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w146_env(tp: int) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    if tp == 8:
        os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if tp == 16 else "weighted"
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


class TestMuseW9DecRpaW146(unittest.TestCase):
    def test_w146_ast_no_bare_env_and_unbound_globals(self):
        """Verify AST compile, recursive symtable zero unbound globals, and zero bare os.environ."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        for path_str in (mkkn.__file__, __file__):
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

            if path_str == mkkn.__file__:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                    ):
                        self.fail(f"Unexpected bare os.environ in {path_str}")

    def test_w146_k62_tpu7x_aot_pg_smem_keep_and_guards(self):
        """Verify <=260 KiB SMEM page-table hoist at B in (256, 384, 512) and boundary guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(
                sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
            ),
            ("model",),
        )
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(
                sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
            ),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        orig_pc = pl.pallas_call
        k_vecs, k_moe, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = (
            63,
            62,
            256,
            4096,
            4096,
            8192,
            512,
            4,
            8192,
        )

        def _run_case(
            tp: int,
            b_w: int,
            pps_f: int,
            *,
            sh_grp: int = 0,
            compile_aot: bool = False,
        ):
            _set_w146_env(tp)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            phys = 256 if tp == 8 else 128
            pfx = "tp16," if tp == 16 else ""
            if sh_grp > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                rm_f = (
                    f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
                )
                dist_f_len = 3 + (b_w // sh_grp)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                dist_f_len = 3
            r_pair = b_w // (tp // 2)
            wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
            vcols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols,
                            post_cols=h_dim,
                            qkv_cols=qkv_cols,
                            gate_cols=gate_cols,
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            pps_s = 64
            raw_args = [
                s((k_moe, 4), jnp.int32),
                s((r_pair, hidden), jnp.float32),
                s((b_w,), jnp.int32),
                s((b_w * pps_s,), jnp.int32),
                s((b_w * pps_f,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((dist_f_len,), jnp.int32),
                s(wo_sh, jnp.float8_e4m3fn),
                s((k_moe, hidden, pre_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, e_tot), jnp.bfloat16),
                s((k_moe, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, e_loc, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
                s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
                s((k_vecs, 2, vcols), jnp.float32),
                s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32),
                s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, 4, tp * n_rep), jnp.int32),
                s((b_w, o_in), jnp.bfloat16),
            ]
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "rpa_cfg_ful" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
                low = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1],
                            None,
                            a[0],
                            a[2],
                            a[3],
                            a[4],
                            a[5],
                            a[6],
                            a[7],
                            a[8],
                            a[9],
                            a[10],
                            a[11],
                            a[12],
                            a[13],
                            a[14],
                            a[15],
                            a[16],
                            a[17],
                            a[18],
                            a[19],
                            a[20],
                            a[21],
                            cos_sin_step=a[22],
                            rep_w1_stack=a[23],
                            rep_s1_stack=a[24],
                            rep_w2_stack=a[25],
                            rep_s2_stack=a[26],
                            replica_meta_stack=a[27],
                            world_size=tp,
                            has_rope_any=True,
                            swa_has_rope=True,
                            ful_has_rope=False,
                            rpa_sliding_window_swa=2047,
                            rpa_mode_str_swa=rm_s,
                            rpa_mode_str_ful=rm_f,
                            kv_pack_dense2=(tp == 8),
                            kv_pack_bd4=(tp == 16),
                            replica_cost_mode=("tiles" if tp == 16 else "weighted"),
                            ep_axis_name="model",
                            allow_large_b=(b_w >= 128),
                            final_norm_only_last=True,
                            final_eps=1e-6,
                            final_scale_input=True,
                            l0_attn_first=True,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * len(raw_args),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*sh)
                im_kb = None
                if compile_aot:
                    comp = low.compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        cases = (
            (8, 256, 258, 0, False, True, 6500.0),
            (8, 256, 258, 128, False, False, None),
            (8, 384, 168, 0, False, True, 7500.0),
            (8, 512, 128, 0, True, True, 7500.0),  # w160 rescues TP=8 D2 B=512 64K RG SMEM spill (>230 KiB -> HBM, -70.40%)
            (8, 128, 514, 0, False, False, None),
            (8, 256, 272, 0, False, False, None),  # w159 enables B=256 136K RG <=306/390KiB
            (8, 256, 514, 0, True, False, None),
            (8, 384, 192, 0, True, False, None),
            (8, 512, 256, 0, True, False, None),
            (16, 256, 337, 0, True, False, None),  # >322 KiB TP=16 RG compacted HBM guard (w159 enables <=322 KiB)
        )
        for tp, bw, pf, sg, want_hbm, comp, cap_kb in cases:
            kw, im_kb = _run_case(tp, bw, pf, sh_grp=sg, compile_aot=comp)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), want_hbm, (tp, bw, pf, sg))
            if cap_kb is not None:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (tp, bw, pf, im_kb, cap_kb))
                print(
                    f"W146_AOT TP={tp} B={bw} pps={pf} sh={sg} pg_hbm={kw['pg_ful_in_hbm']} imem={im_kb:.1f}KB",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main()
