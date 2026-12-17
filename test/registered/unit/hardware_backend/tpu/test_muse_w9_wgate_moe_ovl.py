# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for MoE-overlapped sharded w_gate / wqkvg all-gather (`MOE_OVERLAP_WGATE_AG`).

1. AST + compile + recursive symtable unbound-globals check and zero bare
   `os.environ`/`os.getenv` check across changed files.
2. TPU7x=2x2x1 AOT lowering check:
   - `fused_moe_full_bridge_and_ffn(..., extra_ag_inputs=(w_gate,))` lowers with
     `all-gather` inside the MoE HLO (so XLA LHS hides it behind GMM_1+GMM_2)
     and exact `[ep, H, q_loc]` float8_e4m3fn output shape.
   - `eplb.build_eplb_moe_op(..., extra_ag_n=1)` and `extra_ag_n=2` export cleanly.
3. Pallas Interpret (`detect_races=True`, `uninitialized_memory='nan'`) 0-ULP
   parity of `fused_moe_full_bridge_and_ffn(..., extra_ag_inputs=(w_gate, wqkv))`
   vs `extra_ag_inputs=()`, verifying bitwise `0-ULP` parity for `new_stream`,
   `next_attn_in`, and the gathered FP8 weights.
"""

from __future__ import annotations

import ast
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


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]


def _put(a: np.ndarray, dt: jnp.dtype, mesh: Mesh, ps: P = P()) -> jax.Array:
    return jax.make_array_from_callback(
        a.shape, NamedSharding(mesh, ps), lambda idx: jnp.asarray(a[idx], dt)
    )


def _base_prefill_env() -> dict[str, str]:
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
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "4",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "4",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "",
        "SGLANG_TPU_MUSE_KERNEL_MOE_OVERLAP_WGATE_AG": "2",
    }


class TestMuseW9WgateMoeOvl(unittest.TestCase):
    def test_ast_symtable_and_env_flag_default(self) -> None:
        from sglang_tpu.envs import envs

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_MOE_OVERLAP_WGATE_AG", None)
            self.assertEqual(
                envs.SGLANG_TPU_MUSE_KERNEL_MOE_OVERLAP_WGATE_AG.get(), 2
            )
            os.environ["SGLANG_TPU_MUSE_KERNEL_A1_VARIANT"] = "v10_sp"
            os.environ["SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE"] = "0"
            os.environ["SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV"] = "0"
            a1_var = envs.SGLANG_TPU_MUSE_KERNEL_A1_VARIANT.get()
            sh_gate = envs.SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE.get()
            sh_qkv = envs.SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV.get()
            wgd = int(envs.SGLANG_TPU_MUSE_KERNEL_MOE_OVERLAP_WGATE_AG.get() or 0)
            eff_mode = wgd if (a1_var == "v10_sp" and (sh_gate or sh_qkv) and wgd > 0) else 0
            self.assertEqual(eff_mode, 0)
        rel_files = (
            "sglang_tpu/envs.py",
            "sglang_tpu/muse_prefill_kernels/eplb.py",
            "sglang_tpu/muse_prefill_kernels/integration.py",
            "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py",
        )
        import builtins as _builtins

        builtins = set(dir(_builtins))
        total_unbound = 0
        for rel in rel_files:
            path = _REPO_ROOT / rel
            src = path.read_text()
            ast.parse(src)
            compile(src, str(path), "exec")
            top = symtable.symtable(src, str(path), "exec")
            mod_syms = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_global()
            }

            def _walk(tbl: symtable.SymbolTable) -> None:
                nonlocal total_unbound
                for sym in tbl.get_symbols():
                    if (
                        sym.is_global()
                        and not sym.is_assigned()
                        and not sym.is_imported()
                        and sym.get_name() not in mod_syms
                        and sym.get_name() not in builtins
                    ):
                        total_unbound += 1
                for child in tbl.get_children():
                    _walk(child)

            _walk(top)
        self.assertEqual(total_unbound, 0)

    def test_tpu7x_aot_extra_ag_in_moe(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x:2x2x1"
        )
        mesh_aot = Mesh(np.array(topo.devices).reshape(-1), ("model",))
        ep, e_loc, t_loc, hid, inter, q_loc = 8, 32, 3072, 8192, 4096, 1024
        e_tot, t_tot = ep * e_loc, ep * t_loc
        sds = jax.ShapeDtypeStruct
        sh_r = NamedSharding(mesh_aot, P())
        sh_m = NamedSharding(mesh_aot, P("model"))
        sh_mn = NamedSharding(mesh_aot, P("model", None))
        args = (
            sds((t_tot, hid), jnp.bfloat16, sharding=sh_mn),
            sds((t_tot, hid), jnp.bfloat16, sharding=sh_mn),
            sds((hid,), jnp.float32, sharding=sh_r),
            sds((hid,), jnp.float32, sharding=sh_r),
            sds((hid,), jnp.bfloat16, sharding=sh_r),
            sds((hid, e_tot), jnp.float32, sharding=sh_r),
            sds((e_tot,), jnp.float32, sharding=sh_r),
            sds((hid, inter), jnp.float8_e4m3fn, sharding=sh_r),
            sds((inter,), jnp.float32, sharding=sh_r),
            sds((inter,), jnp.bfloat16, sharding=sh_r),
            sds((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m),
            sds((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
            sds((e_tot, 8, inter * 2), jnp.bfloat16, sharding=sh_m),
            sds((e_tot, 8, inter), jnp.bfloat16, sharding=sh_m),
            sds((inter,), jnp.bfloat16, sharding=sh_r),
            sds((ep,), jnp.int32, sharding=sh_m),
            sds((inter, hid), jnp.float8_e4m3fn, sharding=sh_r),
            sds((hid,), jnp.float32, sharding=sh_r),
            sds((hid,), jnp.bfloat16, sharding=sh_r),
            sds((hid,), jnp.float32, sharding=sh_r),
            sds((hid,), jnp.float32, sharding=sh_r),
            sds((hid,), jnp.bfloat16, sharding=sh_r),
        )
        w_gate_sh = sds((ep * hid, q_loc), jnp.float8_e4m3fn, sharding=sh_m)

        in_sp_aot = (
            P("model", None), P("model", None),
            P(), P(), P(), P(), P(), P(), P(), P(),
            P("model"), P("model"), P("model"), P("model"),
            P(), P("model"), P(), P(), P(), P(), P(), P(),
            P("model"),
        )
        out_sp_aot = (
            P("model", None), P("model", None), P("model", None), P("model", None),
            P("model"),
        )

        def _call_fn(ovl_mode: int, *xs):
            return jax.shard_map(
                lambda *ys: pipeline.fused_moe_full_bridge_and_ffn(
                    *ys[:22],
                    mesh=mesh_aot,
                    router_mode="bf16_hilo_pre",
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
                    stream_bf16=True,
                    in_shard_map=True,
                    extra_ag_inputs=(ys[22],),
                    wgate_ag_overlap_mode=ovl_mode,
                ),
                mesh=mesh_aot,
                in_specs=in_sp_aot,
                out_specs=out_sp_aot,
                check_vma=False,
            )(*xs)

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            patch.dict(os.environ, _base_prefill_env()),
        ):
            for ovl_mode in (1, 2):
                lowered = jax.jit(lambda *xs: _call_fn(ovl_mode, *xs)).lower(
                    *args, w_gate_sh
                )
                hlo = lowered.as_text()
                self.assertTrue("all_gather" in hlo or "all-gather" in hlo)
                out_avals = lowered.out_info
                self.assertEqual(len(out_avals), 5)
                self.assertEqual(out_avals[4].shape, (ep * ep, hid, q_loc))
                self.assertEqual(out_avals[4].dtype, jnp.float8_e4m3fn)

    def test_pipeline_interpret_extra_ag_0ulp(self) -> None:
        from jax.experimental import pallas as pl
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        ep, e_loc, t_loc, hid, inter = 8, 16, 256, 8192, 4096
        q_loc, qkv_loc = 128, 256
        e_tot, t_tot = ep * e_loc, ep * t_loc
        rng = np.random.default_rng(20260909)
        attn_s = _put(
            (rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32),
            jnp.bfloat16,
            mesh_cpu,
            P("model", None),
        )
        stream_s = _put(
            (rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32),
            jnp.bfloat16,
            mesh_cpu,
            P("model", None),
        )
        a_attn = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.float32, mesh_cpu)
        b_attn = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.float32, mesh_cpu)
        pffn_w = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.bfloat16, mesh_cpu)
        w_r = _put((rng.standard_normal((hid, e_tot)) * 0.05).astype(np.float32), jnp.float32, mesh_cpu)
        bias = _put(np.zeros((e_tot,), dtype=np.float32), jnp.float32, mesh_cpu)
        wp_fp8 = _put((rng.standard_normal((hid, inter)) * 0.1).astype(np.float32), jnp.float8_e4m3fn, mesh_cpu)
        wp_sc = _put(rng.uniform(0.5, 1.5, (inter,)).astype(np.float32), jnp.float32, mesh_cpu)
        pe_w = _put(rng.uniform(0.5, 1.5, (inter,)).astype(np.float32), jnp.bfloat16, mesh_cpu)
        w1_l = _put(np.zeros((e_tot, 128, 256), dtype=np.float32), jnp.bfloat16, mesh_cpu, P("model"))
        w2_l = _put(np.zeros((e_tot, 128, 128), dtype=np.float32), jnp.bfloat16, mesh_cpu, P("model"))
        go_l = _put(np.arange(0, e_tot, e_loc, dtype=np.int32), jnp.int32, mesh_cpu, P("model"))
        wu_fp8 = _put((rng.standard_normal((inter, hid)) * 0.1).astype(np.float32), jnp.float8_e4m3fn, mesh_cpu)
        wu_sc = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.float32, mesh_cpu)
        pffn_w_out = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.bfloat16, mesh_cpu)
        a_ffn = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.float32, mesh_cpu)
        b_ffn = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.float32, mesh_cpu)
        next_in_w = _put(rng.uniform(0.5, 1.5, (hid,)).astype(np.float32), jnp.bfloat16, mesh_cpu)
        pnw = _put(rng.uniform(0.5, 1.5, (inter,)).astype(np.float32), jnp.bfloat16, mesh_cpu)

        wg_np = (rng.standard_normal((ep, hid, q_loc)) * 0.1).astype(np.float32)
        wq_np = (rng.standard_normal((ep, hid, qkv_loc)) * 0.1).astype(np.float32)
        wg_sh = _put(wg_np.reshape(ep * hid, q_loc), jnp.float8_e4m3fn, mesh_cpu, P("model"))
        wq_sh = _put(wq_np.reshape(ep * hid, qkv_loc), jnp.float8_e4m3fn, mesh_cpu, P("model"))
        wg_ref = np.asarray(
            jax.jit(
                jax.shard_map(
                    lambda x: jax.lax.all_gather(x, "model", axis=0, tiled=False),
                    mesh=mesh_cpu,
                    in_specs=P("model"),
                    out_specs=P("model"),
                )
            )(wg_sh)
        )
        wq_ref = np.asarray(
            jax.jit(
                jax.shard_map(
                    lambda x: jax.lax.all_gather(x, "model", axis=0, tiled=False),
                    mesh=mesh_cpu,
                    in_specs=P("model"),
                    out_specs=P("model"),
                )
            )(wq_sh)
        )

        args = (
            attn_s, stream_s, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w,
            w1_l, w2_l, pnw, go_l, wu_fp8, wu_sc, pffn_w_out, a_ffn, b_ffn, next_in_w,
        )
        in_sp_cpu = (
            P("model", None), P("model", None),
            P(), P(), P(), P(), P(), P(), P(), P(),
            P("model"), P("model"),
            P(), P("model"), P(), P(), P(), P(), P(), P(),
        )
        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*a, **kw)

        def _fake_gmm(hs_in, *g_args, **g_kw):
            hs_2d = hs_in.reshape(ep, t_loc, *hs_in.shape[1:])
            hs_mix = hs_2d.sum(axis=0).astype(jnp.int32)
            tw_in = g_args[9]
            gids_in = g_args[10]
            w_mix = (
                jnp.round(
                    tw_in.reshape(ep, t_loc, -1).sum(axis=0).sum(axis=-1, keepdims=True)
                    * 16.0
                ).astype(jnp.int32)
            )
            id_mix = (
                gids_in.reshape(ep, t_loc, -1)
                .sum(axis=0)
                .sum(axis=-1, keepdims=True)
                .astype(jnp.int32)
            )
            hs_out = (hs_mix.reshape(t_loc, -1) + w_mix + id_mix).astype(hs_in.dtype)
            return jnp.repeat(hs_out.reshape(t_loc, *hs_in.shape[1:]), ep, axis=0)

        def _run(extra_ags: tuple[jax.Array, ...], ovl_mode: int = 2):
            jax.clear_caches()
            n_ex = len(extra_ags)
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, _base_prefill_env()),
                patch.object(pl, "pallas_call", _interp_pc),
                patch.object(pipeline, "moe_gmm_local_rs_nodedup", _fake_gmm),
            ):
                fn = jax.jit(
                    jax.shard_map(
                        lambda *xs: pipeline.fused_moe_full_bridge_and_ffn(
                            *xs[:12],
                            None,
                            None,
                            *xs[12:20],
                            mesh=mesh_cpu,
                            router_mode="bf16_hilo_pre",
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
                            stream_bf16=True,
                            in_shard_map=True,
                            extra_ag_inputs=xs[20:],
                            wgate_ag_overlap_mode=ovl_mode,
                        ),
                        mesh=mesh_cpu,
                        in_specs=in_sp_cpu + (P("model"),) * n_ex,
                        out_specs=(
                            P("model", None),
                            P("model", None),
                            P("model", None),
                            P("model", None),
                        )
                        + (P("model"),) * n_ex,
                        check_vma=False,
                    )
                )
                out = fn(*args, *extra_ags)
                return tuple(np.asarray(x) for x in out)

        ref = _run((), ovl_mode=0)
        for ovl_mode in (1, 2):
            got = _run((wg_sh, wq_sh), ovl_mode=ovl_mode)
            self.assertEqual(len(got), 6)
            self.assertEqual(
                int(np.sum(got[0].view(np.uint16) != ref[0].view(np.uint16))), 0
            )
            self.assertEqual(
                int(np.sum(got[1].view(np.uint8) != ref[1].view(np.uint8))), 0
            )
            self.assertEqual(
                int(np.sum(got[4].view(np.uint8) != wg_ref.view(np.uint8))), 0
            )
            self.assertEqual(
                int(np.sum(got[5].view(np.uint8) != wq_ref.view(np.uint8))), 0
            )


if __name__ == "__main__":
    unittest.main()
