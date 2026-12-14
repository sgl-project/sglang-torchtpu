# SPDX-License-Identifier: Apache-2.0
"""Wave-9 pre-gmm-w98 (#12B M >= 262_144 head-scrub extension) tests:
1. InterpretParams (detect_races=True, uninitialized_memory='nan') 0-ULP parity
   for closed-form block-scatter head scrubbing (`bs_has_cf_sum_counts=True` via
   `sum_counts_gc` stored in `trailer[ep_size:2*ep_size]`) across plain,
   `hot_interleave=True`, and `smem_rows < size_m` modes.
2. TPU7x AOT HLO contract & negative guards for `pipeline.fused_moe_full_bridge_and_ffn`
   at `M = 262_144` (`ep=8, t_loc=4096`) and `M = 393_216` (`ep=16, t_loc=3072`):
   verifies `_zero_unwritten_head` conditional removal under `GMM_PACK_U16_LHS=-1`
   and preserves the negative guard under `GMM_PACK_U16_LHS=0` (inter32 active)
   and `topk_prune`.
"""

from __future__ import annotations

import gc
import os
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


def _base_prefill_env(ep: int) -> dict[str, str]:
    return {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_KV_PACK_HEADS": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "1" if ep == 8 else "0",
        "SGLANG_TPU_KV_PACK_BD4": "0" if ep == 8 else "1",
        "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v10_sp",
        "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
        "SGLANG_TPU_MUSE_KERNEL_A1_1WAY": "1",
        "SGLANG_TPU_MUSE_KERNEL_A3_VARIANT": "v16",
        "SGLANG_TPU_MUSE_KERNEL_A3_OPT": "1",
        "SGLANG_TPU_MUSE_KERNEL_A3_BN2048": "1",
        "SGLANG_TPU_MUSE_KERNEL_A3_CCS_2CHUNK": "1",
        "SGLANG_TPU_MUSE_KERNEL_A3_ZERO_SPILL_PROLOGUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": "1",
        "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
        "SGLANG_TPU_MUSE_KERNEL_SP_ENTRY": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHARDED_ROPE": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_STATIC_FP8_WPOOL": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_BF16": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
        "SGLANG_TPU_MUSE_KERNEL_BLOCKDIAG_MAX_ROWS": "4",
        "SGLANG_TPU_MUSE_KERNEL_TP16_PREFILL": "1" if ep == 16 else "0",
        "SGLANG_TPU_MUSE_KERNEL_EXIT_OWNER_GATHER": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
    }


class TestMuseW9PrefillGmmW98(unittest.TestCase):
    def test_w98_cf_bs_head_scrub_interpret_race_0ulp(self) -> None:
        """Verify closed-form sum_counts_gc trailer + head scrub under Interpret (detect_races, NaN)."""
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
            gmm_v2_fused_rs,
        )
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        ep = 8
        mesh = Mesh(np.array(devs[:ep]), ("model",))
        e_loc = 4
        e_tot = ep * e_loc
        k1, n1, k2, n2 = 256, 512, 256, 256
        t_loc = 64
        t_tot = ep * t_loc
        rng = np.random.default_rng(20261227)

        real_pc = pl.pallas_call
        seen_kwargs: list[dict[str, object]] = []

        def _interp_pc(*args, **kwargs):
            seen_kwargs.append({"name": str(kwargs.get("name", ""))})
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*args, **kwargs)

        hs = _put(
            rng.normal(0, 0.25, (t_tot, k1 // 128, 128)).astype(np.float16),
            jnp.bfloat16,
            mesh,
        )
        w1 = _put(
            rng.normal(0, 0.2, (e_tot, k1, n1)).astype(np.float16),
            jnp.bfloat16,
            mesh,
            P("model"),
        )
        w2 = _put(
            rng.normal(0, 0.2, (e_tot, k2, n2)).astype(np.float16),
            jnp.bfloat16,
            mesh,
            P("model"),
        )
        pnw = _put(np.ones((n2,), np.float32), jnp.float32, mesh)
        go = _put(np.arange(ep, dtype=np.int32) * e_loc, jnp.int32, mesh, P("model"))

        gids_base = rng.integers(0, e_tot, size=(t_tot, 4), dtype=np.int32)
        hot_mask = rng.random((t_tot, 4)) < 0.60
        gids_skew = np.where(hot_mask, 0, gids_base)
        gids_pad = gids_skew.copy()
        gids_pad[10:t_loc, :] = e_tot
        gids_pad[t_loc + 32 : 2 * t_loc, :] = e_tot
        gids_base_pad = gids_base.copy()
        gids_base_pad[10:t_loc, :] = e_tot
        gids_base_pad[t_loc + 32 : 2 * t_loc, :] = e_tot

        env_common = {
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "0",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_BLOCKDIAG_MAX_ROWS": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        }

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _interp_pc),
        ):
            for mode_name, gids_np, i32_v, hi_flag, sw_v in (
                ("cf_pad", gids_pad, "0", False, "0"),
                ("cf_pad_hi", gids_pad, "0", True, "0"),
                ("cf_pad_sw", gids_base_pad, "0", False, str(t_tot * 2)),
            ):
                gids = _put(gids_np, jnp.int32, mesh)
                lhs_s, gs_s, gst_s = jax.jit(
                    jax.shard_map(
                        lambda gi, go_i: pipeline.compute_block_scatter_routing(
                            gi,
                            go_i[0],
                            go_i[0] // e_loc,
                            ep_size=ep,
                            num_local_experts=e_loc,
                            topk=4,
                            has_pad_sentinel=True,
                        )[:3],
                        mesh=mesh,
                        in_specs=(P(), P("model")),
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )
                )(gids, go)
                jax.block_until_ready((lhs_s, gs_s, gst_s))

                def _run_cf(inter32_val: str, hi: bool):
                    jax.clear_caches()
                    env_m = {
                        **env_common,
                        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": inter32_val,
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_HOT_INTERLEAVE": "1" if hi else "0",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": sw_v,
                    }
                    with patch.dict(os.environ, env_m):
                        def _fn(h, w1l, w2l, pnw_i, go_i, lhs_i, gs_i, gst_i):
                            return gmm_v2_fused_rs(
                                h,
                                w1l,
                                w2l,
                                gs_i,
                                lhs_i,
                                lhs_i,
                                act_fn="silu",
                                group_offset=go_i,
                                group_start=gst_i,
                                output_size=t_tot,
                                topk_indices=jnp.zeros((1,), jnp.int32),
                                ep_size=ep,
                                ep_axis_name="model",
                                max_num_gm=jnp.array(e_loc + 16, jnp.int32),
                                top_k=4,
                                post_expert_norm_weight=pnw_i,
                                block_scatter=True,
                                hot_interleave=hi,
                            )

                        return jax.jit(
                            jax.shard_map(
                                _fn,
                                mesh=mesh,
                                in_specs=(
                                    P(),
                                    P("model"),
                                    P("model"),
                                    P(),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                    P("model"),
                                ),
                                out_specs=P("model"),
                                check_vma=False,
                            )
                        )(hs, w1, w2, pnw, go, lhs_s, gs_s, gst_s)

                seen_kwargs.clear()
                # Reference: in-kernel bs_meta=True (already proven 0-ULP in w97)
                jax.clear_caches()
                with patch.dict(
                    os.environ,
                    {
                        **env_common,
                        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "0",
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_HOT_INTERLEAVE": "1" if hi_flag else "0",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": sw_v,
                    },
                ):
                    def _fn_ref(h, w1l, w2l, pnw_i, go_i, lhs_i, gs_i, gst_i):
                        return gmm_v2_fused_rs(
                            h, w1l, w2l, gs_i, lhs_i, lhs_i,
                            act_fn="silu", group_offset=go_i, group_start=gst_i,
                            output_size=t_tot, topk_indices=jnp.zeros((1,), jnp.int32),
                            ep_size=ep, ep_axis_name="model",
                            max_num_gm=jnp.array(e_loc + 16, jnp.int32),
                            top_k=4, post_expert_norm_weight=pnw_i,
                            block_scatter=True, hot_interleave=hi_flag,
                        )

                    ref_out = jax.jit(
                        jax.shard_map(
                            _fn_ref, mesh=mesh,
                            in_specs=(P(), P("model"), P("model"), P(), P("model"), P("model"), P("model"), P("model")),
                            out_specs=P("model"), check_vma=False,
                        )
                    )(hs, w1, w2, pnw, go, lhs_s, gs_s, gst_s)
                assert any("-ikm" in k["name"] for k in seen_kwargs)
                seen_kwargs.clear()
                cand_out = _run_cf(i32_v, hi_flag)
                assert all("-ikm" not in k["name"] for k in seen_kwargs), f"{mode_name}: unexpected -ikm"

                for sh in range(ep):
                    r_np = np.asarray(ref_out.addressable_shards[sh].data).astype(np.float32)
                    c_np = np.asarray(cand_out.addressable_shards[sh].data).astype(np.float32)
                    act_cnt = int((gids_np[sh * t_loc : (sh + 1) * t_loc] < e_tot).sum())
                    safe_rows = min(1024, t_loc * 4)
                    np.testing.assert_array_equal(c_np[:act_cnt], r_np[:act_cnt])
                    if act_cnt < safe_rows:
                        self.assertFalse(np.any(np.isnan(c_np[act_cnt:safe_rows])))
                        self.assertTrue(np.all(c_np[act_cnt:safe_rows] == 0.0))
                del ref_out, cand_out
                jax.clear_caches()
                gc.collect()

    def test_w98_m262k_m393k_pipeline_aot_hlo_and_guards(self) -> None:
        """Verify TPU7x AOT removes _zero_unwritten_head cond for M>=262_144 with U16=-1 and preserves guards."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            for topo_name, ep, e_loc, t_loc in (
                ("tpu7x=2x2x1", 8, 32, 4096),
                ("tpu7x=2x2x2", 16, 16, 3072),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                e_tot = ep * e_loc
                t_tot = ep * t_loc
                sh_m = NamedSharding(mesh, P("model"))
                sh_mn = NamedSharding(mesh, P("model", None))
                sh_r = NamedSharding(mesh, P())
                p_specs = [
                    sd((t_tot, 8192), jnp.bfloat16, sharding=sh_mn),
                    sd((t_tot, 8192), jnp.float32, sharding=sh_mn),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, e_tot), jnp.float32, sharding=sh_r),
                    sd((e_tot,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((e_tot, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((e_tot, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                ]
                in_sp = (
                    P("model", None),
                    P("model", None),
                    P(), P(), P(), P(), P(), P(), P(), P(),
                    P("model"), P("model"), P("model"), P("model"),
                    P(), P("model"), P(), P(), P(), P(), P(), P(), P(),
                )
                try:
                    def _lower_pipe(env_ov: dict[str, str], *, with_tkp: bool = False):
                        jax.clear_caches()
                        env_m = {**_base_prefill_env(ep), **env_ov}
                        specs_cur = list(p_specs)
                        sp_cur = in_sp
                        if with_tkp:
                            specs_cur.append(sd((10,), jnp.float32, sharding=sh_r))
                            sp_cur = (*in_sp, P())
                        with patch.dict(os.environ, env_m):
                            return (
                                jax.jit(
                                    jax.shard_map(
                                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                            *a[:22],
                                            valid_tokens=a[22],
                                            topk_prune_cfg=(a[23] if with_tkp else None),
                                            mesh=mesh,
                                            router_mode="bf16_pre",
                                            b2_layout="nstream",
                                            b2_two_half=True,
                                            b2_deq0_first=True,
                                            b2_deq0_new_buffer=True,
                                            hoist_routing=True,
                                            d_layout="4slab",
                                            d_tok_tile=128,
                                            d_fp8_unpool=True,
                                            d_emit_static_fp8_attn_in=True,
                                            in_shard_map=True,
                                        ),
                                        mesh=mesh,
                                        in_specs=sp_cur,
                                        out_specs=(
                                            P("model", None),
                                            P("model", None),
                                            P("model", None),
                                            P("model", None),
                                        ),
                                        check_vma=False,
                                    )
                                )
                                .trace(*specs_cur)
                                .lower()
                            )

                    # Negative guard: inter32 active keeps host head-scrub cond.
                    # On ep=8 (t_loc=4096), PACK_U16_LHS=0 enables inter32 at smem_rows=131_072.
                    # On ep=16 (t_loc=3072), smem_window=106_496 (>98_304 cap, <131_072 overflow guard)
                    # enables u16+inter32 without changing the outer overflow conditional.
                    neg_ov = (
                        {"SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "0"}
                        if ep == 8
                        else {"SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "106496"}
                    )
                    low_neg = _lower_pipe(neg_ov)
                    st_neg = low_neg.as_text("stablehlo")
                    comp_neg = low_neg.compile()
                    ht0 = comp_neg.as_text()
                    cond0 = ht0.count("conditional(")
                    del low_neg, comp_neg

                    # Default production (PACK_U16_LHS=-1): in-kernel closed-form head scrub drops cond.
                    low_prod = _lower_pipe({})
                    st_prod = low_prod.as_text("stablehlo")
                    comp_prod = low_prod.compile()
                    ht1 = comp_prod.as_text()
                    cond1 = ht1.count("conditional(")
                    self.assertLess(cond1, cond0, f"{topo_name}: expected fewer conds ({cond1} vs {cond0})")
                    self.assertLess(
                        st_prod.count("stablehlo.case"),
                        st_neg.count("stablehlo.case"),
                        f"{topo_name}: expected fewer stablehlo.case",
                    )
                    del low_prod, comp_prod

                    # Negative guard: topk_prune re-enables host head-scrub conditional (on ep=8; ep=16 changes chunk path).
                    if ep == 8:
                        low_tkp = _lower_pipe({}, with_tkp=True)
                        st_tkp = low_tkp.as_text("stablehlo")
                        self.assertGreater(
                            st_tkp.count("stablehlo.case"),
                            st_prod.count("stablehlo.case"),
                        )
                        del low_tkp
                finally:
                    jax.clear_caches()
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
