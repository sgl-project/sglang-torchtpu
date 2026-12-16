"""Unit & AOT tests for Wave-140 (dec-rpa-w140):
Under single atomic kill-switch `_ENABLE_W140_BD4_B64_RG_QK_ST4 = True` in
`rpa_v3_decode_fast.py` (+7/-0 prod):
- Enable 4-strip K unpack + QK (`_pg1_qk_st4`) on `TP=16 BD4` `B=64` `ring4k`
  (`init_from_hoist and kv_pack_bd4 and max_num_tokens == 64`), cutting
  -4.5..-5.0KB IMEM and winning -0.046ms (-0.45%) on 64K, -0.117ms (-0.89%) on
  128K, -0.106ms (-0.56%) on 256K uniform, and -0.007ms (-0.06%) on 256K mix
  at strict 0-ULP while preserving `B>=128` (`+0.0KB`, guarded since `B>=128`
  regresses +1.32..+1.64%) and `TP=8 D2` (`+0.0KB`).
"""

import ast
import dataclasses
import gc
import os
import pathlib
import unittest
from unittest import mock

import jax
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


class TestMuseW9DecRpaW140(unittest.TestCase):

  def test_w140_flag_default_and_no_bare_env(self):
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    self.assertTrue(bool(rpa_mod._ENABLE_W140_BD4_B64_RG_QK_ST4))
    src = pathlib.Path(rpa_mod.__file__).read_text()
    tree = ast.parse(src, filename=rpa_mod.__file__)
    for node in ast.walk(tree):
      if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
        if (
            isinstance(node.value.value, ast.Name)
            and node.value.value.id == "os"
            and node.value.attr == "environ"
        ):
          if isinstance(node.slice, ast.Constant) and "W140" in str(node.slice.value):
            self.fail(f"Unexpected bare os.environ reference: {node.slice.value}")

  def test_w140_interpret_race_and_0ulp_parity(self):
    """Race-detected eager NaN Interpret 0-ULP parity on TP=16 BD4 B=64 ring4k."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    ip_race = _make_eager_nan_interpret()
    rng = np.random.default_rng(14064)
    orig_parse = rpa_mod.parse_decode_fast_config
    b_rg, n_act_rg, pps_rg = 64, 8, 64
    pool_rg = n_act_rg * pps_rg + 16
    lens_rg = [
        pps_rg * 512 - 137,
        0,
        pps_rg * 512,
        16384 + 17,
        16384,
        8193,
        513,
        1,
    ]
    kvl_rg = np.zeros((b_rg,), dtype=np.int32)
    kvl_rg[:n_act_rg] = lens_rg
    pg_rg = np.zeros((b_rg, pps_rg), dtype=np.int32)
    pg_rg[:n_act_rg] = (
        rng.permutation(pool_rg - 8)[: n_act_rg * pps_rg]
        .astype(np.int32)
        .reshape(n_act_rg, pps_rg)
    )
    kvc_u8_rg = rng.integers(
        0x30, 0x3D, size=(pool_rg, 128, 1, 4, 128), dtype=np.uint8
    )
    for s_i in range(n_act_rg):
      hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
      for p_i in range(pps_rg):
        if kvl_rg[s_i] == 0 or p_i > hi_p:
          kvc_u8_rg[pg_rg[s_i, p_i]] = 0x7F
    kvc_rg = jax.lax.bitcast_convert_type(
        jnp.asarray(kvc_u8_rg, jnp.uint8), jnp.float8_e4m3fn
    )
    q_rg = jnp.asarray(
        rng.standard_normal((1, b_rg, 8, 1, 128)) * 0.1, jnp.bfloat16
    )
    km_rg = jax.lax.bitcast_convert_type(
        jnp.asarray(
            rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)
        ),
        jnp.float8_e4m3fn,
    )
    gt_rg = jnp.asarray(rng.standard_normal((b_rg, 512)) * 0.1, jnp.bfloat16)
    cq_rg = jnp.asarray(
        np.concatenate([np.arange(n_act_rg + 1), np.full((b_rg - n_act_rg,), n_act_rg)]),
        dtype=jnp.int32,
    )
    ckv_rg = jnp.arange(b_rg + 1, dtype=jnp.int32) * (pps_rg * 512)
    dt_rg = jnp.asarray([n_act_rg, n_act_rg, n_act_rg], dtype=jnp.int32)
    rm_rg = "tp16,w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"

    def _run_rg(on: bool):
      with mock.patch.object(
          rpa_mod, "_ENABLE_W140_BD4_B64_RG_QK_ST4", on
      ), mock.patch.object(
          rpa_mod,
          "parse_decode_fast_config",
          lambda *a, **kw: dataclasses.replace(
              orig_parse(*a, **kw),
              loop_kind="ring4k",
              chunk_sz=16384,
              max_ring_pages=32,
              ring_group_size=2,
              num_slots=3,
          ),
      ):
        return rpa_mod.run_decode_fast_rpa(
            q_rg,
            km_rg,
            None,
            kvc_rg,
            jnp.asarray(kvl_rg),
            jnp.asarray(pg_rg.reshape(-1)),
            cq_rg,
            ckv_rg,
            dt_rg,
            sm_scale=128.0**-0.5,
            sliding_window=None,
            k_scale=0.1,
            v_scale=0.1,
            mode_str=rm_rg,
            decode_query_size=1,
            fused_out_pack=2,
            prepared_inputs=True,
            gate=gt_rg,
            out_norm_eps=1e-5,
            kv_pack_bd4=True,
            kv_pack_dense2=False,
            shared_pages=None,
            interpret=ip_race,
        )[0]

    r0, r1 = _run_rg(False), _run_rg(True)
    u0 = np.asarray(jax.lax.bitcast_convert_type(r0, jnp.uint16))[:n_act_rg]
    u1 = np.asarray(jax.lax.bitcast_convert_type(r1, jnp.uint16))[:n_act_rg]
    neq_rg = int(np.sum(u0 != u1))
    md_rg = float(
        np.max(
            np.abs(
                np.asarray(r0, jnp.float32)[:n_act_rg]
                - np.asarray(r1, jnp.float32)[:n_act_rg]
            )
        )
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(r1, jnp.float32)[:n_act_rg])))
    print(f"W140_INTERP tp16_bd4_b64_ring4k: neq={neq_rg} max_abs={md_rg:.6g}", flush=True)
    self.assertEqual(neq_rg, 0)
    self.assertEqual(md_rg, 0.0)
    gc.collect()

  def test_w140_tpu7x_aot_imem_contracts_and_guards(self):
    """TPU7x AOT IMEM contracts: B=64 BD4 ring4k shrinks, B>=128 & D2 untouched."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    s = jax.ShapeDtypeStruct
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

    def _aot_imem(tp: int, b_a: int, pps_a: int, *, enable_w140: bool) -> float:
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
                      pre_cols=2048,
                      post_cols=4096,
                      qkv_cols=qkv_c,
                      gate_cols=o_in,
                  )
              )
              + 127
          )
          // 128
      ) * 128
      pfx = "tp16," if is_tp16 else ""
      rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
      rm_f = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
      env_a = {
          "SGLANG_TPU_KV_PACK_HEADS": "0",
          "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
          "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
          **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
          "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
          "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
          "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
          "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles" if is_tp16 else "weighted",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
          "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
          "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
          "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
          "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
          "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
          "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
          "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
          "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
          "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
          "SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT": "1",
          **({"SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS": "1"} if is_tp16 else {}),
          "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
          "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
          "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
          "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
          "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
          "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
          "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
          "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
          **({} if is_tp16 else {"SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1"}),
      }
      r_pair = b_a // n_ch
      wo_shape = (62, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (62, o_in, 8192)
      args_kn = (
          s((1,), jnp.int32),
          s((r_pair, 8192), jnp.float32),
          s((b_a, o_in), jnp.bfloat16),
          s((61, 4), jnp.int32),
          s((b_a,), jnp.int32),
          s((b_a * pps_a,), jnp.int32),
          s((b_a * pps_a,), jnp.int32),
          s((b_a + 1,), jnp.int32),
          s((b_a + 1,), jnp.int32),
          s((3,), jnp.int32),
          s((3,), jnp.int32),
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
      with mock.patch.object(
          rpa_mod, "_ENABLE_W140_BD4_B64_RG_QK_ST4", enable_w140
      ), mock.patch.dict(os.environ, env_a):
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
      return im_kb

    for lbl, tp, b_a, pps_a, max_d_kb in (
        ("TP16_BD4_64K_B64", 16, 64, 128, -4.0),
        ("TP16_BD4_128K_B64", 16, 64, 256, -4.0),
        ("TP16_BD4_256K_B64", 16, 64, 512, -4.0),
        ("GUARD_TP16_BD4_256K_B128", 16, 128, 512, 0.0),
        ("GUARD_TP16_BD4_256K_B256", 16, 256, 512, 0.0),
        ("GUARD_TP8_D2_256K_B64", 8, 64, 512, 0.0),
    ):
      im_off = _aot_imem(tp, b_a, pps_a, enable_w140=False)
      im_on = _aot_imem(tp, b_a, pps_a, enable_w140=True)
      d_kb = im_on - im_off
      print(f"W140_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
      self.assertLessEqual(d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB")
      if lbl.startswith("GUARD_"):
        self.assertAlmostEqual(
            im_on, im_off, delta=0.05, msg=f"{lbl}: expected exact +0.0KB guard"
        )


if __name__ == "__main__":
  unittest.main()
