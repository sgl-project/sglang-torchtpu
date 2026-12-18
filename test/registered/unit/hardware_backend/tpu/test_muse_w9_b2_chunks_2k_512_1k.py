# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for default b2-chunks-2k-512-1k ((512,1024,512) at EP=8 t_local=2048)."""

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
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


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
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "2",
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
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "",
    }


def _lower_pipeline_hlo(topo_name: str, ep: int, t_loc: int, env_m: dict[str, str]) -> str:
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    devs = jax.devices("cpu")
    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(devs[0]),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_loc = 256 // ep
        e_tot, t_tot, hid, inter = ep * e_loc, ep * t_loc, 8192, 4096
        sh_r, sh_m, sh_t = (
            NamedSharding(mesh, P()),
            NamedSharding(mesh, P("model")),
            NamedSharding(mesh, P("model", None)),
        )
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
        in_sp = (
            P("model", None), P("model", None),
            P(), P(), P(), P(), P(), P(), P(), P(),
            P("model"), P("model"), P("model"), P("model"),
            P(), P("model"), P(), P(), P(), P(), P(), P(),
        )
        jax.clear_caches()
        with patch.dict(os.environ, env_m):
            hlo = (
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
                        out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                        check_vma=False,
                    )
                )
                .lower(*p_specs)
                .compile()
                .as_text()
            )
        gc.collect()
        return hlo


class TestMuseW9B2Chunks2k5121k(unittest.TestCase):
    def test_defaults_and_symtable_hygiene(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs

        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE.get(), False)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.get(), "")

        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins))
        for rel in (
            "sglang_tpu/envs.py",
            "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_b2_chunks_2k_512_1k.py",
        ):
            src = (repo / rel).read_text(encoding="utf-8")
            ast.parse(src)
            compile(src, rel, "exec")
            top = symtable.symtable(src, rel, "exec")
            mod_syms = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_global()
            } | {"__file__", "__name__", "__package__", "__doc__", "__spec__", "__loader__", "__cached__"}

            def _walk(tbl: symtable.SymbolTable) -> None:
                for sym in tbl.get_symbols():
                    if (
                        sym.is_global()
                        and not sym.is_assigned()
                        and not sym.is_imported()
                        and sym.get_name() not in mod_syms
                        and sym.get_name() not in builtins_set
                    ):
                        self.fail(f"Unbound global in {rel}::{tbl.get_name()}: {sym.get_name()}")
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)

    def test_dequant_512_1024_512_interpret_0ulp(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

        ep_sz, total_tok, hid = 2, 2048, 1024
        rng = np.random.default_rng(20261218)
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
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*a, **kw)

        with patch.object(pl, "pallas_call", _interp_pc):
            buf0 = kernel_b2.dequant_half_gmm_layout(full_i8[:, :1024, :], None)
            ref = kernel_b2.dequant_half_gmm_layout(full_i8[:, 1024:, :], None, buf0).reshape(
                ep_sz, total_tok, hid // 128, 128
            )
            b3 = None
            for off, sz in ((0, 512), (512, 1024), (1536, 512)):
                b3 = kernel_b2.dequant_chunk_gmm_layout(
                    full_i8[:, off : off + sz, :],
                    b3,
                    row_offset=off,
                    total_tok=total_tok,
                )
        self.assertFalse(bool(np.any(np.isnan(np.asarray(ref)))))
        self.assertEqual(
            int(np.sum(np.asarray(ref).view(np.uint16) != np.asarray(b3).view(np.uint16))),
            0,
        )

    def test_tpu7x_default_auto_2k_512_1k_killswitch_and_isolation(self) -> None:
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        try:
            topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        except Exception as exc:
            self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")

        base_env = _base_prefill_env()
        hlo_auto = _lower_pipeline_hlo("tpu7x=2x2x1", 8, 2048, base_env)
        self.assertIn("dequant_chunk_gmm_layout_psc", hlo_auto)
        for tag in ("r0_512", "r512_1536", "r1536_2048"):
            self.assertIn(tag, hlo_auto)
        self.assertNotIn("dequant_half0_gmm_layout_psc", hlo_auto)

        hlo_ov = _lower_pipeline_hlo(
            "tpu7x=2x2x1", 8, 2048, {**base_env, "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "2048:1024,1024"}
        )
        self.assertIn("dequant_chunk_gmm_layout_psc", hlo_ov)
        for tag in ("r0_1024", "r1024_2048"):
            self.assertIn(tag, hlo_ov)
        self.assertNotIn("r512_1536", hlo_ov)

        hlo_leg = _lower_pipeline_hlo(
            "tpu7x=2x2x1", 8, 2048, {**base_env, "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "legacy"}
        )
        self.assertIn("dequant_half0_gmm_layout_psc", hlo_leg)
        self.assertIn("dequant_half1_gmm_layout_psc", hlo_leg)
        self.assertNotIn("dequant_chunk_gmm_layout_psc", hlo_leg)

        hlo_1024 = _lower_pipeline_hlo("tpu7x=2x2x1", 8, 1024, base_env)
        self.assertIn("dequant_half0_gmm_layout_psc", hlo_1024)
        self.assertNotIn("dequant_chunk_gmm_layout_psc", hlo_1024)

        if len(devs) >= 16:
            hlo_tp16 = _lower_pipeline_hlo("tpu7x=2x2x2", 16, 2048, base_env)
            self.assertIn("dequant_half0_gmm_layout_psc", hlo_tp16)
            self.assertNotIn("dequant_chunk_gmm_layout_psc", hlo_tp16)


if __name__ == "__main__":
    unittest.main()
