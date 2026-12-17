# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for padded xor1 topk_u8 All-Gather across EP=8/16."""

from __future__ import annotations

import ast
import builtins
import gc
import inspect
import os
import symtable
import unittest
from unittest.mock import patch

import jax
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


class TestMuseW9TopkU8PadAg(unittest.TestCase):
    def test_pipeline_zero_unbound_globals(self) -> None:
        """Verify pipeline.py parses, compiles, and has 0 unbound globals across all symtables."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

        src = inspect.getsource(pipeline)
        fp = inspect.getfile(pipeline)
        compile(ast.parse(src, filename=fp), fp, "exec")
        st = symtable.symtable(src, fp, "exec")
        mod_defs = {s.get_name() for s in st.get_symbols() if not s.is_free()}
        built = set(dir(builtins)) | {
            "__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__", "__class__"
        }
        unbound: list[tuple[str, int, str]] = []

        def _walk(tbl: symtable.SymbolTable, outer: set[str]) -> None:
            loc = {s.get_name() for s in tbl.get_symbols() if not s.is_free() and not s.is_global()}
            defs = outer | loc
            for sym in tbl.get_symbols():
                if (
                    (sym.is_free() or sym.is_global())
                    and sym.get_name() not in defs
                    and sym.get_name() not in built
                    and sym.is_referenced()
                ):
                    unbound.append((tbl.get_name(), tbl.get_lineno(), sym.get_name()))
            for ch in tbl.get_children():
                _walk(ch, defs)

        for ch in st.get_children():
            _walk(ch, mod_defs)
        self.assertEqual(unbound, [])

    def test_finalize_topk_u8_pad_ag_interpret_0ulp(self) -> None:
        """Verify padded xor1 topk_u8 AG race-free NaN Interpret 0-ULP parity on EP=8 and EP=16."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(2026121701)
        cases = (
            (8, 128),
            (8, 256),
            (8, 384),
            (8, 768),
            (8, 1024),
            (8, 1280),
            (16, 256),
            (16, 384),
            (16, 768),
        )
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                pltpu.force_tpu_interpret_mode(interp),
            ):
                for ep, t_loc in cases:
                    with self.subTest(ep=ep, t_loc=t_loc):
                        devs = np.array(jax.devices()[:ep])
                        mesh = Mesh(devs, ("model",))
                        tk_np = rng.integers(0, 256, size=(ep, t_loc, 8), dtype=np.uint8)
                        tw_np = rng.uniform(0.05, 0.5, size=(ep, t_loc, 8)).astype(np.float32)
                        tk_sh = jax.device_put(
                            jnp.asarray(tk_np), NamedSharding(mesh, P("model", None, None))
                        )
                        tw_sh = jax.device_put(
                            jnp.asarray(tw_np), NamedSharding(mesh, P("model", None, None))
                        )

                        def _run_ag(tk_in, tw_in, _tl=t_loc):
                            tk_out, g_u8, tw_out = pipeline._finalize_topk_prune_and_ag(
                                tk_in[0],
                                tw_in[0],
                                None,
                                axis_name="model",
                                t_local=_tl,
                                topk=8,
                            )
                            return tk_out[None], g_u8[None], tw_out[None]

                        tk_got, g_got, tw_got = jax.jit(
                            jax.shard_map(
                                _run_ag,
                                mesh=mesh,
                                in_specs=(P("model", None, None), P("model", None, None)),
                                out_specs=(
                                    P("model", None, None),
                                    P("model", None, None),
                                    P("model", None, None),
                                ),
                                check_vma=False,
                            )
                        )(tk_sh, tw_sh)
                        expected = np.broadcast_to(
                            tk_np.reshape(1, ep * t_loc, 8), (ep, ep * t_loc, 8)
                        )
                        np.testing.assert_array_equal(np.asarray(tk_got), tk_np)
                        np.testing.assert_array_equal(np.asarray(g_got), expected)
                        np.testing.assert_array_equal(np.asarray(tw_got), tw_np)
                        del tk_sh, tw_sh, tk_got, g_got, tw_got
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()

    def test_padded_topk_u8_aot_dispatch(self) -> None:
        """Verify AOT lowering emits 1-stage xor1 uint8 AG (and 0 u8 all-gather) across fused/_pipe_chunks/2x_ovl."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "4",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "0.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,4096,2,2",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
            "SGLANG_TPU_MUSE_KERNEL_B2_DEQ_2X_OVL": "0",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        sd = jax.ShapeDtypeStruct
        cases = (
            (8, "tpu7x=2x2x1", 32, 2, 384, "fused", "0", "0", "0.0", 0, "ag_1stage_hh_tp8_32x128_uint8"),
            (8, "tpu7x=2x2x1", 32, 2, 768, "fused", "0", "0", "0.0", 512, "ag_1stage_hh_tp8_64x128_uint8"),
            (8, "tpu7x=2x2x1", 32, 2, 1280, "fused", "0", "0", "0.0", 0, "ag_1stage_hh_tp8_96x128_uint8"),
            (8, "tpu7x=2x2x1", 32, 2, 768, "768:384,384", "0", "0", "0.0", 0, "ag_1stage_hh_tp8_64x128_uint8"),
            (8, "tpu7x=2x2x1", 32, 2, 1280, "1280:640,640", "0", "0", "0.0", 0, "ag_1stage_hh_tp8_96x128_uint8"),
            (8, "tpu7x=2x2x1", 32, 2, 3072, "3072:768,768,768,768", "0", "0", "0.0", 0, "ag_1stage_hh_tp8_192x128_uint8"),
            (16, "tpu7x=2x2x2", 16, 2, 2048, "2048:512,512,512,512", "1", "6", "8.0", 0, "ag_1stage_hh_tp16_96x128_uint8"),
            (16, "tpu7x=2x2x2", 16, 2, 768, "fused", "0", "0", "0.0", 0, "ag_1stage_hh_tp16_64x128_uint8"),
        )
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                for ep, topo_name, e_base, e_rep, t_loc, pipe_spec, ovl2x, pq_fp8, s_fp8, nigr, must_call in cases:
                    with self.subTest(ep=ep, t_loc=t_loc, pipe_spec=pipe_spec, ovl2x=ovl2x, nigr=nigr):
                        e_loc = e_base + e_rep
                        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                        mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                        sh_r = NamedSharding(mesh, P())
                        sh_m = NamedSharding(mesh, P("model"))
                        sh_m0 = NamedSharding(mesh, P("model", None))
                        specs = (
                            sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                            sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.bfloat16, sharding=sh_r),
                            sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                            sd((256,), jnp.float32, sharding=sh_r),
                            sd((4, 8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                            sd((4096,), jnp.float32, sharding=sh_r),
                            sd((4096,), jnp.bfloat16, sharding=sh_r),
                            sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                            sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                            sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                            sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                            sd((4096,), jnp.bfloat16, sharding=sh_r),
                            sd((ep, 2), jnp.int32, sharding=sh_m),
                            sd((4, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.bfloat16, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.float32, sharding=sh_r),
                            sd((8192,), jnp.bfloat16, sharding=sh_r),
                            sd((1,), jnp.int32, sharding=sh_r),
                        )
                        env = {
                            **base_env,
                            "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": pipe_spec,
                            "SGLANG_TPU_MUSE_KERNEL_B2_DEQ_2X_OVL": ovl2x,
                            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": pq_fp8,
                            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": s_fp8,
                        }
                        out_sp = (P("model", None),) * (5 if nigr > 0 else 4)
                        with patch.dict(os.environ, env):
                            jxp = str(
                                jax.make_jaxpr(
                                    jax.jit(
                                        jax.shard_map(
                                            lambda *x, _n=nigr: pipeline.fused_moe_full_bridge_and_ffn(
                                                *x[:22],
                                                mesh=mesh,
                                                router_mode="bf16_hilo_pre",
                                                b2_layout="nstream",
                                                b2_two_half=True,
                                                b2_deq0_first=True,
                                                hoist_routing=True,
                                                d_layout="4slab",
                                                d_tok_tile=128,
                                                d_fp8_unpool=True,
                                                d_emit_static_fp8_attn_in=False,
                                                in_shard_map=True,
                                                b2_deq0_new_buffer=True,
                                                valid_tokens=x[22],
                                                next_in_gather_rows=_n,
                                                topk_prune_cfg=None,
                                                eplb_mode="q_block",
                                            ),
                                            mesh=mesh,
                                            in_specs=in_sp,
                                            out_specs=out_sp,
                                            check_vma=False,
                                        )
                                    )
                                )(*specs)
                            )
                        self.assertIn(must_call, jxp)
                        u8_ags = [
                            ln for ln in jxp.splitlines()
                            if " = all_gather[" in ln and "u8[" in ln
                        ]
                        self.assertEqual(u8_ags, [])
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
