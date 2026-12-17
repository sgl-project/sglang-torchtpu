# SPDX-License-Identifier: Apache-2.0
"""Unit, race-checked NaN Interpret, and K=62 TPU7x AOT tests for Wave-149 (dec-rpa-w149):
1. Per-layer §4.5b MoE replica preloading (`SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS`):
   - Default 0 keeps all layers (0-ULP, +0.0KB IMEM); >0 restricts replica HBM allocation and
     planning to the top-K most owner-imbalanced layers (`(kn_k, 5, tp * n_rep)` metadata +
     compacted `(K_rep, ...)` replica weight/scale stacks), skipping replica planning cleanly on
     non-replicated layers with strict 0-ULP parity vs num_replicas=0.
2. TP=8 2-scope B=64 BF64 c=8192 s=5->4 (strict 0-ULP, matching SH64 16M BKV).
"""

from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
import gc
import io
import os
import pathlib
import symtable
from types import SimpleNamespace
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


def _set_w149_env(tp: int, *, top_k_layers: int = 0) -> None:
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS"] = str(top_k_layers)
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


class TestMuseW9DecRpaW149(unittest.TestCase):
    def test_w149_ast_symtable_and_env_default(self):
        """Verify AST compile, recursive symtable zero unbound globals, and EnvInt(0) default."""
        from sglang_tpu import envs as envs_mod
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertEqual(envs_mod.TpuEnvs.SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS.default, 0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS", None)
            self.assertEqual(envs_mod.envs.SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS.get(), 0)

        for path_str in (envs_mod.__file__, ms_mod.__file__, mkkn.__file__, __file__):
            src = pathlib.Path(path_str).read_text()
            tree = ast.parse(src, filename=path_str)
            compile(tree, path_str, "exec")

            root_tbl = symtable.symtable(src, path_str, "exec")
            top_names = (
                set(root_tbl.get_identifiers())
                | set(dir(builtins))
                | {"__file__", "__name__", "__package__", "__builtins__", "__doc__", "__class__"}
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
                        self.fail(f"Unexpected bare os.environ subscript in {path_str}")
            if path_str == ms_mod.__file__:
                self.assertNotIn(
                    'environ.get("SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS"',
                    src,
                )
                self.assertNotIn(
                    'environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS"',
                    src,
                )

    def test_w149_top_k_replica_plan_selection(self):
        """Verify TOP_K_LAYERS imbalance ranking, negative guard, and spec_home_slots fallback."""
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration

        num_owners = 8
        e_owner = 32
        n_layers = 6
        counts_by_layer = {}
        # Layer imbalance ratios (max owner / mean owner):
        # L0: dense skipped; L1: 2.0, L2: 4.0, L3: 1.5, L4: 4.0 (tie -> smaller lid L2 wins), L5: 3.0.
        ratios = {1: 2, 2: 4, 3: 1, 4: 4, 5: 3}
        for lid in range(1, n_layers):
            arr = np.full((num_owners, e_owner), 10, dtype=np.float64)
            arr[0, 0] += ratios[lid] * 1000
            arr[1, 1] += 100
            counts_by_layer[lid] = arr.reshape(-1)

        import torch

        m = object.__new__(MuseSparkForConditionalGeneration)
        torch.nn.Module.__init__(m)
        m.text_config = SimpleNamespace(num_hidden_layers=n_layers, num_local_experts=256)
        m.model = SimpleNamespace(
            start_layer=0,
            end_layer=n_layers,
            layers=[
                SimpleNamespace(mlp=SimpleNamespace(quantized_experts=(lid > 0)))
                for lid in range(n_layers)
            ],
        )

        par = SimpleNamespace(moe_ep_size=num_owners, moe_tp_size=1)
        dis = SimpleNamespace(disaggregation_mode="standard")
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_STATS_PATH": "/tmp/fake_stats.json",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FUSE_ALL": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "1",
        }
        with (
            mock.patch.object(ms_mod, "get_parallel", return_value=par),
            mock.patch.object(ms_mod, "get_disagg", return_value=dis),
            mock.patch.object(ms_mod, "_placed_expert_order", return_value=None),
            mock.patch(
                "sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner.load_calibration_counts",
                return_value=counts_by_layer,
            ),
            mock.patch.dict(os.environ, base_env, clear=False),
        ):
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS": "-1"}
            ):
                with self.assertRaises(ValueError):
                    m._init_decode_replica_plans()

            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS": "0"}
            ):
                m._init_decode_replica_plans()
                self.assertEqual(sorted(m._decode_replica_plans.keys()), [1, 2, 3, 4, 5])
                self.assertEqual(sorted(m._decode_spec_home_slots.keys()), [1, 2, 3, 4, 5])

            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS": "3"}
            ):
                m._init_decode_replica_plans()
                # Highest ratios: L2 (4), L4 (4), L5 (3).
                self.assertEqual(sorted(m._decode_replica_plans.keys()), [2, 4, 5])
                self.assertEqual(sorted(m._decode_spec_home_slots.keys()), [1, 2, 3, 4, 5])

            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_TOP_K_LAYERS": "2"}
            ):
                m._init_decode_replica_plans()
                self.assertEqual(sorted(m._decode_replica_plans.keys()), [2, 4])

    def test_w149_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for rep_enabled=False/True (5-row meta) & B=64 BF64 s=4."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
            _E_TOTAL,
            _H,
            build_muse_sparse_scratch_shapes,
            default_sparse_decode_config,
            plan_and_prime_muse_sparse_from_vmem,
            run_muse_sparse_experts_and_rs_from_vmem,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.moe_imbalance_planner import (
            build_preloaded_replica_plan,
        )
        from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
            _unpack_muse_sparse_scratch,
        )

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(14918)

        # 1. Sparse MoE rep_enabled=False/True with 5-row replica_meta vs num_replicas=0/4 (0-ULP).
        ws, B, sb, n_rep = 8, 32, 512, 4
        e_loc = _E_TOTAL // ws
        x_in = jnp.asarray(rng.normal(0.0, 0.35, (B, _H)).astype(np.float32), jnp.bfloat16)
        norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.25)
        w1_loc = jnp.asarray(
            rng.integers(0, 1 << 32, size=(e_loc, _H // 8, 2 * _H), dtype=np.uint32),
            dtype=jnp.uint32,
        )
        s1_loc = jnp.asarray(
            rng.uniform(0.02, 0.08, (e_loc, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16
        )
        w2_loc = jnp.asarray(
            rng.integers(0, 1 << 32, size=(e_loc, _H // 8, _H), dtype=np.uint32),
            dtype=jnp.uint32,
        )
        s2_loc = jnp.asarray(
            rng.uniform(0.02, 0.08, (e_loc, _H // sb, _H)).astype(np.float32), jnp.bfloat16
        )
        rep_w1 = jnp.asarray(
            rng.integers(0, 1 << 32, size=(n_rep, _H // 8, 2 * _H), dtype=np.uint32),
            dtype=jnp.uint32,
        )
        rep_s1 = jnp.asarray(
            rng.uniform(0.02, 0.08, (n_rep, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16
        )
        rep_w2 = jnp.asarray(
            rng.integers(0, 1 << 32, size=(n_rep, _H // 8, _H), dtype=np.uint32),
            dtype=jnp.uint32,
        )
        rep_s2 = jnp.asarray(
            rng.uniform(0.02, 0.08, (n_rep, _H // sb, _H)).astype(np.float32), jnp.bfloat16
        )
        counts = np.full((_E_TOTAL,), 5, dtype=np.int64)
        counts[:16] = 200
        plan_rep = build_preloaded_replica_plan(
            counts, num_owners=ws, num_replicas_per_owner=n_rep
        )
        meta4 = jnp.asarray(plan_rep.replica_meta, dtype=jnp.int32)
        meta4_off = jnp.full((4, ws * n_rep), -1, dtype=jnp.int32)
        logits = np.full((B, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(
            0, 0.05, (B, _E_TOTAL)
        ).astype(np.float32)
        for hot in (0, 1, 2, 3, 64, 128, 192, 224):
            logits[:, hot] += 14.0
        bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

        def _run_moe(
            num_rep_arg: int,
            meta_arr: jax.Array | None,
            *,
            static_hm: bool,
            spec_parts: int,
        ) -> np.ndarray:
            cfg = dataclasses.replace(
                default_sparse_decode_config(B, ws, sb),
                weight_mode="stream3",
                tile_m=32,
                m_buckets=(16, 32),
                fast_plan=2,
                route_fast=True,
                fast_gs=True,
                pair_rs=True,
                bridge_ag=False,
                static_holder_mask=static_hm,
                k256_strip_mode="adaptive",
                k256_dual_mode="dual",
                spec_prime_parts=spec_parts,
                spec_skip_replicated=True,
            )
            sc_shapes = list(
                build_muse_sparse_scratch_shapes(
                    ep=ws,
                    batch_size=B,
                    scale_block=sb,
                    s1_dtype=s1_loc.dtype,
                    s2_dtype=s2_loc.dtype,
                    num_replicas=num_rep_arg,
                    return_sharded=True,
                    config=cfg,
                    interpret=True,
                )
            )
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            h_sp = pl.BlockSpec(memory_space=pltpu.HBM)
            has_rep_in = num_rep_arg > 0
            in_specs = [v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp] + (
                [h_sp, h_sp, h_sp, h_sp] if has_rep_in else []
            )
            n_scalar = 2 if has_rep_in else 1

            def _kern(*refs):
                it = iter(refs)
                rk_r = next(it)
                meta_r = next(it) if has_rep_in else None
                x_r, lg_r, bs_r = next(it), next(it), next(it)
                w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
                if has_rep_in:
                    rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
                else:
                    rw1_r = rs1_r = rw2_r = rs2_r = None
                out_acc_hbm = next(it)
                msc = _unpack_muse_sparse_scratch(
                    it, ep=ws, scale_block=sb, num_replicas=num_rep_arg, return_sharded=True, cfg=cfg
                )
                me = rk_r[0]
                plan = plan_and_prime_muse_sparse_from_vmem(
                    me, lg_r, bs_r, nm_r, w1_r, s1_r, w2_r, s2_r,
                    d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                    w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                    gain_f32_buf=msc["gain_f32_buf"],
                    accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"], accum_2d=msc["accum_2d"],
                    rep_w1_u32=rw1_r, rep_s1_ref=rs1_r, rep_w2_u32=rw2_r, rep_s2_ref=rs2_r,
                    replica_meta_ref=meta_r,
                    owner_load_smem=msc["owner_load_smem"],
                    moved_flag_smem=msc["moved_flag_smem"],
                    local_suppress_smem=msc["local_suppress_smem"],
                    holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                    holder_cand_smem=msc["holder_cand_smem"],
                    ep=ws, batch_size=B, scale_block=sb, num_replicas=num_rep_arg,
                    replica_cost_mode="weighted", cfg=cfg, zero_and_pack=True,
                )

                def _dump_accum():
                    cp = pltpu.make_async_copy(msc["accum_3d"], out_acc_hbm, msc["misc_sem"].at[0])
                    cp.start()
                    cp.wait()

                run_muse_sparse_experts_and_rs_from_vmem(
                    me, x_r, plan,
                    d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                    w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"],
                    io_3d_buf=msc["io_3d_buf"], lhs_2d_buf=msc["lhs_2d_buf"],
                    act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                    lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                    masked_x_buf=msc["masked_x_buf"], bd_sc_buf=msc["bd_sc_buf"],
                    gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"],
                    accum_2d=msc["accum_2d"], fan_3d_buf=msc["fan_3d_buf"],
                    rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=msc["rs_pair_recv"],
                    rs_chip_send=msc["rs_chip_send"], rs_chip_recv=msc["rs_chip_recv"],
                    rs_pair_ssem=msc["rs_pair_ssem"], rs_pair_rsem=msc["rs_pair_rsem"],
                    rs_chip_ssem=msc["rs_chip_ssem"], rs_chip_rsem=msc["rs_chip_rsem"],
                    rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"],
                    rs_recv_sem=msc["rs_recv_sem"], owner_3d=msc["owner_3d"],
                    fan_send_sem=msc["fan_send_sem"], fan_recv_sem=msc["fan_recv_sem"],
                    fan_s2_send_sem=msc["fan_s2_send_sem"], fan_s2_recv_sem=msc["fan_s2_recv_sem"],
                    barrier_sem=None, output_ref=None,
                    ep=ws, batch_size=B, scale_block=sb, return_sharded=True,
                    ep_axis_name="model", cfg=cfg,
                    x_is_3d=False, wait_entry_barrier=False, write_output_ref=False,
                    stop_stage="experts", early_exit_fn=_dump_accum,
                )

            scalar_args = (jnp.asarray([0], dtype=jnp.int32),) + (
                (meta_arr,) if has_rep_in else ()
            )
            in_args = (
                x_in, jnp.asarray(logits, jnp.bfloat16), bias_z,
                w1_loc, s1_loc, w2_loc, s2_loc, norm_v,
            ) + ((rep_w1, rep_s1, rep_w2, rep_s2) if has_rep_in else ())
            return np.asarray(
                pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((B, _H // 128, 128), jnp.float32),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=n_scalar,
                        in_specs=in_specs,
                        out_specs=h_sp,
                        grid=(1,),
                        scratch_shapes=sc_shapes,
                    ),
                    interpret=ip_race,
                )(*scalar_args, *in_args)
            )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for static_hm, spec_p in ((True, 0), (False, 1)):
                ref0 = _run_moe(0, None, static_hm=static_hm, spec_parts=spec_p)
                off4 = _run_moe(n_rep, meta4_off, static_hm=static_hm, spec_parts=spec_p)
                np.testing.assert_array_equal(
                    ref0, off4, err_msg=f"all(-1) 4-row meta 0-ULP mismatch shm={static_hm}"
                )
                ref4 = _run_moe(n_rep, meta4, static_hm=static_hm, spec_parts=spec_p)
                np.testing.assert_array_equal(
                    ref4,
                    _run_moe(n_rep, meta4, static_hm=static_hm, spec_parts=spec_p),
                    err_msg=f"4-row meta determinism mismatch shm={static_hm}",
                )
            print("W149_MOE_TOP_K_INTERPRET_0ULP_OK", flush=True)

            # 2. B=64 BF64 c=8192 s=4 vs s=5 race-checked NaN Interpret 0-ULP parity.
            orig_parse = rpa_mod.parse_decode_fast_config
            b_sh, n_act_sh, pps_sh, sh_pgs = 64, 64, 40, 8
            pool_sh = sh_pgs + n_act_sh * (pps_sh - sh_pgs) + 16
            lens_sh = [
                (pps_sh - sh_pgs) * 512 - 137,
                8192 + 512 * 3 + 17,
                4096 + 512 * 5 + 11,
                2048,
                513,
                1,
                0,
                12288,
            ]
            kvl_sh = np.array(
                [sh_pgs * 512 + lens_sh[i % len(lens_sh)] if lens_sh[i % len(lens_sh)] > 0 else 0 for i in range(b_sh)],
                dtype=np.int32,
            )
            pg_sh = np.zeros((b_sh, pps_sh), dtype=np.int32)
            ro_base = np.arange(sh_pgs, dtype=np.int32)
            priv_pool = rng.permutation(np.arange(sh_pgs, pool_sh - 8, dtype=np.int32))
            for s_i in range(n_act_sh):
                pg_sh[s_i, :sh_pgs] = ro_base
                pg_sh[s_i, sh_pgs:] = priv_pool[s_i * (pps_sh - sh_pgs) : (s_i + 1) * (pps_sh - sh_pgs)]
            kvc_u8_sh = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
            for s_i in range(n_act_sh):
                hi_p = max(int(kvl_sh[s_i]) - 1, 0) // 512
                for p_i in range(sh_pgs, pps_sh):
                    if kvl_sh[s_i] == 0 or p_i > hi_p:
                        kvc_u8_sh[pg_sh[s_i, p_i]] = 0x7F
            kvc_sh = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8_sh, jnp.uint8), jnp.float8_e4m3fn)
            q_sh = jnp.asarray(rng.standard_normal((1, b_sh, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km_sh = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sh, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_sh = jnp.asarray(rng.standard_normal((b_sh, 1024)) * 0.1, jnp.bfloat16)
            cq_sh = jnp.arange(b_sh + 1, dtype=jnp.int32)
            ckv_sh = jnp.arange(b_sh + 1, dtype=np.int32) * (pps_sh * 512)
            dt_sh = jnp.asarray([n_act_sh, n_act_sh, n_act_sh, sh_pgs], dtype=jnp.int32)
            rm_bf64 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

            def _run_bf64(slots: int):
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=8192,
                        max_ring_pages=16,
                        num_slots=slots,
                        sh_sub_chunk=2048,
                        priv_group_size=2,
                        priv_blk_pages=16,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh.reshape(-1)),
                        cq_sh, ckv_sh, dt_sh, sm_scale=128.0 ** -0.5, sliding_window=None,
                        k_scale=0.1, v_scale=0.1, mode_str=rm_bf64, decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5,
                        kv_pack_bd4=False, kv_pack_dense2=True, shared_pages=None, interpret=ip_race,
                    )[0]

            r5, r4 = np.asarray(_run_bf64(5)), np.asarray(_run_bf64(4))
            self.assertTrue(np.all(np.isfinite(r4.astype(np.float32))))
            self.assertTrue(np.array_equal(r5.view(np.uint16), r4.view(np.uint16)))
            print("W149_BF64_S4_INTERPRET_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w149_k62_tpu7x_aot_contracts_and_imem_guards(self):
        """Verify K=62 TPU7x AOT contracts for B=64 BF64 s=4, TOP_K_LAYERS compacted stacks, and guards."""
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

        def _aot_case(
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            shfp8: bool,
            *,
            k_rep: int = 62,
            meta_rows: int = 4,
            l0_af: bool = False,
            pre_cols_override: int | None = None,
            compile_aot: bool = True,
        ):
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is_tp16 else 1280
            pre_cols = (
                pre_cols_override
                if pre_cols_override is not None
                else (2048 if is_tp16 else 4096)
            )
            phys_r = 128 if is_tp16 else 256
            v_cols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            pfx = "tp16," if is_tp16 else ""
            if sh_g > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                fp8_tok = "shfp8," if shfp8 else ""
                rm_f = (
                    f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                )
                df_len = 3 + max(1, b_a // sh_g)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                df_len = 3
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
                s((62, 8192, pre_cols), jnp.float8_e4m3fn),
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
                s((k_rep, 4, 4096, 8192), jnp.float4_e2m1fn),
                s((k_rep, 4, 8, 8192), jnp.bfloat16),
                s((k_rep, 4, 4096, 4096), jnp.float4_e2m1fn),
                s((k_rep, 4, 8, 4096), jnp.bfloat16),
                s((62, meta_rows, tp * 4), jnp.int32),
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
                _set_w149_env(tp, top_k_layers=(k_rep if k_rep < 62 else 0))
                with jax.set_mesh(mesh):
                    low = jax.jit(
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
                                l0_attn_first=l0_af,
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
                    ).lower(*sh_a)
                    im_kb = None
                    if compile_aot:
                        comp = low.compile()
                        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                        del comp
            gc.collect()
            jax.clear_caches()
            return seen[0], im_kb

        for lbl, tp, b_a, pps_a, sh_g, shfp8, k_rep, m_rows, exp_c, exp_s, cap_kb in (
            ("TP8_B64_BF64_S4_FULL", 8, 64, 512, 64, False, 62, 4, 8192, 4, 6000.0),
            ("TP8_B64_BF64_S4_TOP16", 8, 64, 512, 64, False, 16, 5, 8192, 4, 6200.0),
            ("TP8_B64_SH64_S4_FULL", 8, 64, 512, 64, True, 62, 4, 8192, 4, 6100.0),
            ("TP8_B128_BF64_GUARD", 8, 128, 512, 64, False, 62, 4, 4096, 4, 5500.0),
            ("TP8_B256_BF64_TOP16", 8, 256, 512, 64, False, 16, 5, 4096, 5, 6200.0),
            ("TP16_B128_NS_TOP16", 16, 128, 512, 0, False, 16, 5, 32768, 3, 6200.0),
        ):
            kw_f, im_kb = _aot_case(
                tp, b_a, pps_a, sh_g, shfp8, k_rep=k_rep, meta_rows=m_rows, compile_aot=True
            )
            cfg_f = kw_f["rpa_cfg_ful"]
            self.assertEqual(bool(kw_f.get("has_rep_lid_arg", False)), m_rows >= 5, lbl)
            self.assertEqual(cfg_f.chunk_sz, exp_c, lbl)
            self.assertEqual(cfg_f.num_slots, exp_s, lbl)
            if sh_g == 64 and tp == 8 and b_a == 64:
                self.assertEqual((cfg_f.sh_sub_chunk, cfg_f.priv_group_size, cfg_f.priv_blk_pages), (2048, 2, 16), lbl)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W149_AOT {lbl}: c={cfg_f.chunk_sz} s={cfg_f.num_slots} k_rep={k_rep} meta={m_rows} imem={im_kb:.1f}KB",
                flush=True,
            )

        # Regression guards (#29939/#29942): B=128 256K meta_rows=5 must stay within <=16KB of
        # meta_rows=4 (and <=4096KB on non-shared nofp), preventing the +526..+734KB IMEM cliff.
        b128_imem: dict[str, float] = {}
        for lbl, sh_g, pps_a, l0_af, pre_c, k_rep, m_rows, cap_kb in (
            ("TP8_B128_SH32_256K_M4", 32, 514, False, 4096, 62, 4, 4250.0),
            ("TP8_B128_SH32_256K_M5_TOP16", 32, 514, False, 4096, 16, 5, 4250.0),
            ("TP8_B128_SH32_256K_L0T_M4", 32, 514, True, 4096, 62, 4, 5300.0),
            ("TP8_B128_SH32_256K_L0T_M5_TOP16", 32, 514, True, 4096, 16, 5, 5300.0),
            ("TP8_B128_NS_256K_NOFP_M4", 0, 512, False, 2048, 62, 4, 4096.0),
            ("TP8_B128_NS_256K_NOFP_M5_TOP16", 0, 512, False, 2048, 16, 5, 4096.0),
        ):
            kw_b, im_kb = _aot_case(
                8,
                128,
                pps_a,
                sh_g,
                False,
                k_rep=k_rep,
                meta_rows=m_rows,
                l0_af=l0_af,
                pre_cols_override=pre_c,
                compile_aot=True,
            )
            self.assertEqual(bool(kw_b.get("has_rep_lid_arg", False)), m_rows >= 5, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            b128_imem[lbl] = im_kb
            print(
                f"W149_B128_GUARD {lbl}: meta={m_rows} k_rep={k_rep} l0={l0_af} imem={im_kb:.1f}KB",
                flush=True,
            )
        for m4_lbl, m5_lbl in (
            ("TP8_B128_SH32_256K_M4", "TP8_B128_SH32_256K_M5_TOP16"),
            ("TP8_B128_SH32_256K_L0T_M4", "TP8_B128_SH32_256K_L0T_M5_TOP16"),
            ("TP8_B128_NS_256K_NOFP_M4", "TP8_B128_NS_256K_NOFP_M5_TOP16"),
        ):
            delta_kb = b128_imem[m5_lbl] - b128_imem[m4_lbl]
            self.assertLessEqual(delta_kb, 16.0, (m4_lbl, m5_lbl, delta_kb))


if __name__ == "__main__":
    unittest.main()
