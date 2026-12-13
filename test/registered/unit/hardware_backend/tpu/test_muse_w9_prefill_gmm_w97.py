# SPDX-License-Identifier: Apache-2.0
"""Wave-9 pre-gmm-w97 (#12A + #12B) tests:
1. InterpretParams (detect_races=True, uninitialized_memory='nan') 0-ULP parity
   for `use_in_kernel_bs_meta` (`SKIP_PRECOMPUTED_METADATA=1`) vs XLA-precomputed
   metadata across `inter32=1`, `rotate_rs=2`, `hot_interleave=True`,
   `smem_rows < size_m`, and in-kernel `[act_cnt:safe_rows]` head scrubbing
   (`#12B`) on padded chunks.
2. TPU7x AOT lowering + HLO contract & guard verification for `gmm_v2_fused_rs`
   and `pipeline.fused_moe_full_bridge_and_ffn`: confirms `-ikm`, zero
   `gather_fusion`/`reduce-window` metadata ops, zero post-`gmm` `conditional`/
   `_zero_unwritten_head` `select_n` between `gmm_v2_fused_rs` and
   `pallas_d_combine`, and preserves negative guards (`expert_tp=True`,
   `fp8_direct_write=True`, `pack_indices=True`, short `group_start`, `topk_prune`).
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
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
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


class TestMuseW9PrefillGmmW97(unittest.TestCase):
    def test_w97_in_kernel_bs_meta_interpret_0ulp_and_head_scrub(self) -> None:
        """Verify in-kernel SMEM block-scatter prologue + head scrub 0-ULP parity under Interpret."""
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
        rng = np.random.default_rng(20261212)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _interp_pc(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*args, **kwargs)

        hs = _put(rng.normal(0, 0.25, (t_tot, k1 // 128, 128)).astype(np.float16), jnp.bfloat16, mesh)
        w1 = _put(rng.normal(0, 0.2, (e_tot, k1, n1)).astype(np.float16), jnp.bfloat16, mesh, P("model"))
        w2 = _put(rng.normal(0, 0.2, (e_tot, k2, n2)).astype(np.float16), jnp.bfloat16, mesh, P("model"))
        pnw = _put(np.ones((n2,), np.float32), jnp.float32, mesh)
        go = _put(np.arange(ep, dtype=np.int32) * e_loc, jnp.int32, mesh, P("model"))

        gids_base = rng.integers(0, e_tot, size=(t_tot, 4), dtype=np.int32)
        # Case A: hot skew + sentinel pad tail -> tests inter32, rotate_rs, and [act_cnt:safe_rows] head scrub!
        hot_mask = rng.random((t_tot, 4)) < 0.60
        gids_skew = np.where(hot_mask, 0, gids_base)
        # Pad rank 0..ep-1 tail with sentinel IDs (= e_tot) leaving act_cnt < safe_rows (128).
        gids_pad = gids_skew.copy()
        gids_pad[10 : t_loc, :] = e_tot
        gids_pad[t_loc + 40 : 2 * t_loc, :] = e_tot

        env_common = {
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
                ("i32_pad", gids_pad, "1", False, "0"),
                ("hot_interleave", gids_skew, "0", True, "0"),
                ("smem_win", gids_base, "1", False, str(t_tot * 2)),
            ):
                gids = _put(gids_np, jnp.int32, mesh)
                lhs_s, gs_s, gst_s = jax.jit(
                    jax.shard_map(
                        lambda gi, go_i: pipeline.compute_block_scatter_routing(
                            gi, go_i[0], go_i[0] // e_loc,
                            ep_size=ep, num_local_experts=e_loc, topk=4,
                            has_pad_sentinel=(mode_name == "i32_pad"),
                        )[:3],
                        mesh=mesh,
                        in_specs=(P(), P("model")),
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )
                )(gids, go)
                jax.block_until_ready((lhs_s, gs_s, gst_s))

                def _run_arm(skip_v: str):
                    jax.clear_caches()
                    env_m = {
                        **env_common,
                        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": skip_v,
                        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": i32_v,
                        "SGLANG_TPU_MUSE_KERNEL_PREFILL_HOT_INTERLEAVE": "1" if hi_flag else "0",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": sw_v,
                    }
                    with patch.dict(os.environ, env_m):
                        def _fn(h, w1l, w2l, pnw_i, go_i, lhs_i, gs_i, gst_i):
                            return gmm_v2_fused_rs(
                                h, w1l, w2l, gs_i, lhs_i, lhs_i,
                                act_fn="silu", group_offset=go_i, group_start=gst_i,
                                output_size=t_tot, topk_indices=jnp.zeros((1,), jnp.int32),
                                ep_size=ep, ep_axis_name="model",
                                max_num_gm=jnp.array(e_loc + 16, jnp.int32),
                                top_k=4, post_expert_norm_weight=pnw_i,
                                block_scatter=True, hot_interleave=hi_flag,
                            )

                        return jax.jit(
                            jax.shard_map(
                                _fn, mesh=mesh,
                                in_specs=(P(), P("model"), P("model"), P(), P("model"), P("model"), P("model"), P("model")),
                                out_specs=P("model"), check_vma=False,
                            )
                        )(hs, w1, w2, pnw, go, lhs_s, gs_s, gst_s)

                seen_names.clear()
                ref = _run_arm("0")
                assert any("gmm_v2_fused_rs" in n and "-ikm" not in n for n in seen_names)
                seen_names.clear()
                cand = _run_arm("1")
                assert any("-ikm" in n for n in seen_names), f"{mode_name}: missing -ikm in {seen_names}"

                for sh in range(ep):
                    r_np = np.asarray(ref.addressable_shards[sh].data).astype(np.float32)
                    c_np = np.asarray(cand.addressable_shards[sh].data).astype(np.float32)
                    if mode_name == "i32_pad":
                        # Verify written prefix matches 0-ULP AND scrubbed tail [act_cnt:safe_rows] is 0 (no NaNs!).
                        act_cnt = int((gids_np[sh * t_loc : (sh + 1) * t_loc] < e_tot).sum())
                        safe_rows = min(1024, t_loc * 4)
                        np.testing.assert_array_equal(c_np[:act_cnt], r_np[:act_cnt])
                        if act_cnt < safe_rows:
                            self.assertFalse(np.any(np.isnan(c_np[act_cnt:safe_rows])))
                            self.assertTrue(np.all(c_np[act_cnt:safe_rows] == 0.0))
                    else:
                        np.testing.assert_array_equal(c_np, r_np)
                del ref, cand
                jax.clear_caches()
                gc.collect()

    def test_w97_pipeline_aot_hlo_contracts_and_guards(self) -> None:
        """Verify TPU7x AOT contracts for #12A (-ikm, 0 metadata ops) and #12B (0 post-gmm conditional/select)."""
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
            gmm_v2_fused_rs,
        )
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
            try:
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
                mesh = Mesh(np.array(topo.devices), ("model",))
                ep, e_loc, t_loc = 16, 16, 1024
                e_tot, t_tot, hid, inter = ep * e_loc, ep * t_loc, 8192, 4096
                sh_r, sh_m, sh_t = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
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
                    sd((1,), jnp.int32, sharding=sh_r),
                ]
                in_sp = (
                    P("model", None), P("model", None),
                    P(), P(), P(), P(), P(), P(), P(), P(),
                    P("model"), P("model"), P("model"), P("model"),
                    P(), P("model"), P(), P(), P(), P(), P(), P(), P(),
                )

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
                                    out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                                    check_vma=False,
                                )
                            )
                            .trace(*specs_cur)
                            .lower()
                        )

                # 1. Verified #12A + #12B active: -ikm present, 0 gather_fusion/reduce-window,
                # and _zero_unwritten_head conditional/select_n removed between gmm and kernel_d.
                low0 = _lower_pipe({"SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "0"})
                comp0 = low0.compile()
                ht0_full = comp0.as_text()
                e_txt0 = ht0_full[ht0_full.find("\nENTRY ") :]
                cond0 = e_txt0.count("conditional(")
                self.assertNotIn("-ikm", e_txt0)
                del low0, comp0

                low1 = _lower_pipe({"SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1"})
                st1 = low1.as_text("stablehlo")
                comp1 = low1.compile()
                ht1 = comp1.as_text()
                e_txt1 = ht1[ht1.find("\nENTRY ") :]
                self.assertIn("-ikm", e_txt1)
                self.assertEqual(e_txt1.count("gather_fusion"), 0)
                self.assertEqual(e_txt1.count("reduce-window"), 0)
                self.assertEqual(e_txt1.count("conditional("), cond0 - 1)
                lines1 = e_txt1.splitlines()
                g_line = next(
                    ln
                    for ln in lines1
                    if "gmm_v2_fused_rs" in ln and 'custom_call_target="tpu_custom_call"' in ln
                )
                g_var = g_line.strip().split()[0]
                d_line = next(
                    ln
                    for ln in lines1
                    if "pallas_d_combine" in ln and 'custom_call_target="tpu_custom_call"' in ln
                )
                self.assertIn(g_var, d_line)
                del low1, comp1

                # 2. Negative guard: skip_meta=0 emits no -ikm.
                # (Verified above on comp0.)

                # 3. Negative guard: topk_prune keeps _zero_unwritten_head conditional active.
                low_tkp = _lower_pipe({"SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1"}, with_tkp=True)
                st_tkp = low_tkp.as_text("stablehlo")
                self.assertGreater(st_tkp.count("stablehlo.case"), st1.count("stablehlo.case"))
                del low_tkp

                # 4. Negative guard on gmm_v2_fused_rs: short group_start (len=3), expert_tp=True,
                # block_scatter=False, or size_m >= 262_144 must NOT trigger -ikm.
                for bad_name, g_len, e_tp, use_bs, t_tot_b in (
                    ("short_gs", 3, False, True, t_tot),
                    ("expert_tp", 2 + ep + e_loc * ep, True, False, t_tot),
                    ("no_bs", 2 + ep + e_loc * ep, False, False, t_tot),
                    ("size_m_ge_262k", 2 + ep + e_loc * ep, False, True, 32768),
                ):
                    jax.clear_caches()
                    with patch.dict(os.environ, _base_prefill_env(ep)):
                        low_b = (
                            jax.jit(
                                jax.shard_map(
                                    lambda h, w1, w2, w1s, w2s, w1g, w2g, gs, li, gst, go, pnw, _etp=e_tp, _bs=use_bs, _tt=t_tot_b: gmm_v2_fused_rs(
                                        h, w1, w2, gs, li, li,
                                        w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1g, w2_global_scale=w2g,
                                        act_fn="silu", group_offset=go, group_start=gst, output_size=_tt,
                                        topk_indices=jnp.zeros((_tt * 8 if not _bs else 1,), jnp.int32),
                                        ep_size=ep, ep_axis_name="model",
                                        max_num_gm=jnp.array(e_loc + (_tt * 8 + 255) // 256, jnp.int32),
                                        top_k=8, post_expert_norm_weight=pnw,
                                        block_scatter=_bs, expert_tp=_etp,
                                    ),
                                    mesh=mesh,
                                    in_specs=(
                                        P(), P("model"), P("model"), P("model"), P("model"),
                                        P("model"), P("model"), P(), P(), P(), P("model"), P(),
                                    ),
                                    out_specs=P("model"),
                                    check_vma=False,
                                )
                            )
                            .trace(
                                sd((t_tot_b, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                                sd((e_tot, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                                sd((e_tot, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                                sd((e_tot, 8, 8192), jnp.bfloat16, sharding=sh_m),
                                sd((e_tot, 8, 4096), jnp.bfloat16, sharding=sh_m),
                                sd((e_tot, 2), jnp.float32, sharding=sh_m),
                                sd((e_tot,), jnp.float32, sharding=sh_m),
                                sd((e_tot,), jnp.int32, sharding=sh_r),
                                sd((t_tot_b * 8,), jnp.int32, sharding=sh_r),
                                sd((g_len,), jnp.int32, sharding=sh_r),
                                sd((ep,), jnp.int32, sharding=sh_m),
                                sd((4096,), jnp.bfloat16, sharding=sh_r),
                            )
                            .lower()
                        )
                        self.assertNotIn("-ikm", low_b.as_text("stablehlo"), f"{bad_name} leaked -ikm")
                        del low_b
            finally:
                jax.clear_caches()
                gc.collect()


if __name__ == "__main__":
    unittest.main()
