# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for multi-chunk B2 dequant AG overlap (`dequant_chunk_gmm_layout` + B2_PIPE_CHUNKS).

1. Pallas Interpret (`detect_races=True`, `uninitialized_memory='nan'`) 0-ULP
   parity of `dequant_chunk_gmm_layout` across unequal 3-chunk `(384, 384, 256)`
   vs `dequant_half_gmm_layout` across `(512, 512)`.
2. TPU7x=2x2x1 AOT lowering at `t_loc=3072` confirming `B2_PIPE_CHUNKS='1152,1152,768'`
   with `PREQUANT_LHS_FP8=0` lowers to `dequant_chunk_gmm_layout_psc` + `_r0_1152` /
   `_r1152_2304` / `_r2304_3072` chunks cleanly.
3. End-to-end `pipeline.fused_moe_full_bridge_and_ffn` Interpret 0-ULP parity:
   `B2_PIPE_CHUNKS='128,256,128'` vs 2-half `B2_PIPE_CHUNKS=''` (`stream_neq=0`, `next_in_neq=0`).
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
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "1",
    }


class TestMuseW9B2DequantPipeChunks(unittest.TestCase):
    def test_dequant_chunk_gmm_layout_interpret_0ulp(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

        ep_sz, total_tok, hid = 2, 1024, 1024
        rng = np.random.default_rng(20260903)
        i8_body = rng.integers(-127, 128, size=(ep_sz, total_tok, hid), dtype=np.int8)
        scales = rng.uniform(0.01, 0.25, size=(ep_sz, total_tok)).astype(np.float32)
        sc_u16 = jnp.asarray(scales, dtype=jnp.bfloat16)
        sc_u16_np = np.asarray(jax.lax.bitcast_convert_type(sc_u16, jnp.uint16))
        lo_i8 = (sc_u16_np & 0xFF).astype(np.int8)
        hi_i8 = ((sc_u16_np >> 8) & 0xFF).astype(np.int8)
        sc_blk = np.empty((ep_sz, total_tok, 128), dtype=np.int8)
        sc_blk[:, :, :64] = lo_i8[:, :, None]
        sc_blk[:, :, 64:] = hi_i8[:, :, None]
        full_i8 = jnp.asarray(np.concatenate([i8_body, sc_blk], axis=2))

        real_pc = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*a, **kw)

        with patch.object(pl, "pallas_call", _interp_pc):
            buf5 = kernel_b2.dequant_half_gmm_layout(full_i8[:, :512, :], None)
            ref = kernel_b2.dequant_half_gmm_layout(full_i8[:, 512:, :], None, buf5).reshape(
                ep_sz, total_tok, hid // 128, 128
            )
            b4 = None
            off = 0
            for ck in (384, 384, 256):
                b4 = kernel_b2.dequant_chunk_gmm_layout(
                    full_i8[:, off : off + ck, :],
                    b4,
                    row_offset=off,
                    total_tok=total_tok,
                )
                off += ck
        self.assertFalse(bool(np.any(np.isnan(np.asarray(ref)))))
        self.assertEqual(
            int(np.sum(np.asarray(ref).view(np.uint16) != np.asarray(b4).view(np.uint16))),
            0,
        )

    def test_tpu7x_aot_t3072(self) -> None:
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
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")

            ep, e_loc, t_loc, hid, inter = 8, 32, 3072, 8192, 4096
            e_tot, t_tot = ep * e_loc, ep * t_loc
            sh_r, sh_m, sh_t = (
                NamedSharding(mesh, P()),
                NamedSharding(mesh, P("model")),
                NamedSharding(mesh, P("model", None)),
            )
            p_specs = [
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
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
            in_sp = (
                P("model", None), P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )
            jax.clear_caches()
            env_m = {
                **_base_prefill_env(),
                "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "1152,1152,768",
            }
            with patch.dict(os.environ, env_m):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                *a,
                                mesh=mesh,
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
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                            check_vma=False,
                        )
                    )
                    .lower(*p_specs)
                    .compile()
                    .as_text()
                )
            self.assertIn("dequant_chunk_gmm_layout_psc", hlo)
            self.assertIn("r1152_2304", hlo)
            self.assertIn("r2304_3072", hlo)
            del hlo
            gc.collect()

    def test_pipeline_interpret_0ulp(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        # Interpret 0-ULP parity: 3-chunk 128,256,128 vs 2-half 256,256
        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        ep, e_loc, t_loc, hid, inter = 8, 16, 512, 8192, 4096
        e_tot, t_tot = ep * e_loc, ep * t_loc
        rng = np.random.default_rng(20260904)
        attn_s = _put((rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32), jnp.bfloat16, mesh_cpu, P("model", None))
        stream_s = _put((rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32), jnp.bfloat16, mesh_cpu, P("model", None))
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
            # Observe all EP ranks in hs_in as well as routed weights & topk ids.
            hs_2d = hs_in.reshape(ep, t_loc, *hs_in.shape[1:])
            hs_mix = hs_2d.sum(axis=0).astype(jnp.int32)
            tw_in = g_args[9]
            gids_in = g_args[10]
            w_mix = (
                jnp.round(tw_in.reshape(ep, t_loc, -1).sum(axis=0).sum(axis=-1, keepdims=True) * 16.0)
                .astype(jnp.int32)
            )
            id_mix = gids_in.reshape(ep, t_loc, -1).sum(axis=0).sum(axis=-1, keepdims=True).astype(jnp.int32)
            hs_out = (hs_mix.reshape(t_loc, -1) + w_mix + id_mix).astype(hs_in.dtype)
            return jnp.repeat(hs_out.reshape(t_loc, *hs_in.shape[1:]), ep, axis=0)

        def _run(b2_spec: str):
            jax.clear_caches()
            env_m = {**_base_prefill_env(), "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": b2_spec}
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, env_m),
                patch.object(pl, "pallas_call", _interp_pc),
                patch.object(pipeline, "moe_gmm_local_rs_nodedup", _fake_gmm),
            ):
                fn = jax.jit(
                    jax.shard_map(
                        lambda *xs: pipeline.fused_moe_full_bridge_and_ffn(
                            *xs[:12],
                            None,
                            None,
                            *xs[12:],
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
                        ),
                        mesh=mesh_cpu,
                        in_specs=in_sp_cpu,
                        out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                        check_vma=False,
                    )
                )
                out = fn(*args)
                return np.asarray(out[0]), np.asarray(out[1])

        st_ref, ni_ref = _run("")
        st_chk, ni_chk = _run("128,256,128")
        self.assertEqual(int(np.sum(st_chk.view(np.uint16) != st_ref.view(np.uint16))), 0)
        self.assertEqual(int(np.sum(ni_chk.view(np.uint8) != ni_ref.view(np.uint8))), 0)

    def test_pipeline_interpret_topk_prune_and_static_fp8_0ulp(self) -> None:
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        ep, e_loc, t_loc, hid, inter = 8, 16, 256, 8192, 4096
        e_tot, t_tot = ep * e_loc, ep * t_loc
        rng = np.random.default_rng(20260905)
        attn_s = _put((rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32), jnp.bfloat16, mesh_cpu, P("model", None))
        stream_s = _put((rng.standard_normal((t_tot, hid)) * 0.2).astype(np.float32), jnp.bfloat16, mesh_cpu, P("model", None))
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
        tkp_cfg = _put(np.asarray([0.75, 0.0, 1.0, 8.0, 1.0], dtype=np.float32), jnp.float32, mesh_cpu)
        args = (
            attn_s, stream_s, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w,
            w1_l, w2_l, pnw, go_l, wu_fp8, wu_sc, pffn_w_out, a_ffn, b_ffn, next_in_w,
            tkp_cfg,
        )
        in_sp_cpu = (
            P("model", None), P("model", None),
            P(), P(), P(), P(), P(), P(), P(), P(),
            P("model"), P("model"),
            P(), P("model"), P(), P(), P(), P(), P(), P(),
            P(),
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
                jnp.round(tw_in.reshape(ep, t_loc, -1).sum(axis=0).sum(axis=-1, keepdims=True) * 16.0)
                .astype(jnp.int32)
            )
            id_mix = gids_in.reshape(ep, t_loc, -1).sum(axis=0).sum(axis=-1, keepdims=True).astype(jnp.int32)
            hs_out = (hs_mix.reshape(t_loc, -1) + w_mix + id_mix).astype(hs_in.dtype)
            return jnp.repeat(hs_out.reshape(t_loc, *hs_in.shape[1:]), ep, axis=0)

        def _run_case(
            b2_spec: str,
            *,
            extra_env: dict[str, str],
            use_tkp: bool,
            router_mode: str = "bf16_hilo_pre",
        ):
            jax.clear_caches()
            env_m = {**_base_prefill_env(), "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": b2_spec, **extra_env}
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, env_m),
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
                            router_mode=router_mode,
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
                            topk_prune_cfg=(xs[20] if use_tkp else None),
                        ),
                        mesh=mesh_cpu,
                        in_specs=in_sp_cpu,
                        out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                        check_vma=False,
                    )
                )
                out = fn(*args)
                return np.asarray(out[0]), np.asarray(out[1]), np.asarray(out[2])

        # Case 1: 5-param topk_prune_cfg (no double-pruning)
        st_ref, ni_ref, _ = _run_case("", extra_env={}, use_tkp=True)
        st_chk, ni_chk, _ = _run_case("128,128", extra_env={}, use_tkp=True)
        self.assertEqual(int(np.sum(st_chk.view(np.uint16) != st_ref.view(np.uint16))), 0)
        self.assertEqual(int(np.sum(ni_chk.view(np.uint8) != ni_ref.view(np.uint8))), 0)

        # Case 2: PREFILL_STATIC_FP8_LHS=4.0 with non-PQ bfloat16 weights (no 4x prescaling)
        st_ref2, ni_ref2, _ = _run_case("", extra_env={"SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "4.0"}, use_tkp=False)
        st_chk2, ni_chk2, _ = _run_case("128,128", extra_env={"SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "4.0"}, use_tkp=False)
        self.assertEqual(int(np.sum(st_chk2.view(np.uint16) != st_ref2.view(np.uint16))), 0)
        self.assertEqual(int(np.sum(ni_chk2.view(np.uint8) != ni_ref2.view(np.uint8))), 0)

        # Case 3: default ROUTER_HILO_PRE=0 (router_mode="bf16_hilo") preserves float32 w_r w_lo
        st_ref3, ni_ref3, tk_ref3 = _run_case(
            "",
            extra_env={"SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "0"},
            use_tkp=False,
            router_mode="bf16_hilo",
        )
        st_chk3, ni_chk3, tk_chk3 = _run_case(
            "128,128",
            extra_env={"SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "0"},
            use_tkp=False,
            router_mode="bf16_hilo",
        )
        self.assertEqual(int(np.sum(st_chk3.view(np.uint16) != st_ref3.view(np.uint16))), 0)
        self.assertEqual(int(np.sum(ni_chk3.view(np.uint8) != ni_ref3.view(np.uint8))), 0)
        self.assertEqual(int(np.sum(tk_chk3 != tk_ref3)), 0)


if __name__ == "__main__":
    unittest.main()
