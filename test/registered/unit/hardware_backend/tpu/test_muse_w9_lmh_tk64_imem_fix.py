# SPDX-License-Identifier: Apache-2.0
"""Unit, race-checked Interpret 0-ULP, and TPU7x AOT tests for TopK-64 n_v_128 IMEM & cur_sn=1024 fix."""

from __future__ import annotations

import ast
import gc
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest import mock

import numpy as np


class TestMuseW9LmhTk64ImemFix(unittest.TestCase):
    def test_tk64_zero_bare_environ_and_default_off_flags(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod

        self.assertTrue(bool(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK.default))
        self.assertFalse(bool(tpu_envs.SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT.default))

        repo_root = Path(lmh_mod.__file__).resolve().parents[2]
        src = (repo_root / "sglang_tpu/kernels/fp8_lm_head_fused.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(src, filename="fp8_lm_head_fused.py")
        for fn_name in ("_fp8_lm_head_fused_topk64_kernel", "fp8_lm_head_fused_topk64_jax"):
            fn_nodes = [
                n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
            ]
            self.assertEqual(len(fn_nodes), 1, fn_name)
            for sub in ast.walk(fn_nodes[0]):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "os"
                    and sub.attr in ("environ", "getenv")
                ):
                    self.fail(f"Found bare os.{sub.attr} in {fn_name}")

    def test_tk64_b384_b512_nv128_loop_interpret_race_and_0ulp(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod

        devs = list(jax.devices("cpu"))
        self.assertGreaterEqual(len(devs), 8)
        tp = 8
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        ip_nan = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=False, uninitialized_memory="nan"
        )
        orig_pc = pl.pallas_call
        active_ip = [ip_race]

        def _pc_interp(fn, *a, **kw):
            kw = dict(kw)
            cp = kw.get("compiler_params")
            cid = getattr(cp, "collective_id", 0) if cp is not None else 0
            kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
            kw["interpret"] = active_ip[0]
            return orig_pc(fn, *a, **kw)

        rng = np.random.default_rng(27384)
        h_dim = 128

        def _run_case(
            v_loc: int,
            vp: int,
            b_cur: int,
            tns: tuple[int, ...],
            check_rows: tuple[int, ...],
            ip_cfg,
            *,
            fp8_act: bool = False,
        ) -> None:
            active_ip[0] = ip_cfg
            org_pad = v_loc - 128
            added_w = v_loc - org_pad
            v_org = tp * org_pad - 37
            v_glob = v_org + tp * added_w - 19

            w_np = rng.normal(0.0, 0.1, (h_dim, tp * vp)).astype(np.float32)
            sc_np = np.abs(rng.normal(0.0, 0.2, (1, tp * vp))).astype(np.float32) + 0.1
            w_f8 = jax.device_put(
                jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model"))
            )
            sc_j = jax.device_put(
                jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model"))
            )
            w_f32_ref = np.asarray(jax.device_get(w_f8), np.float32)
            vg_m = np.zeros(tp * vp, dtype=bool)
            gid = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org - r * org_pad))
                ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                vg_m[r * vp : r * vp + oc] = True
                gid[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                vg_m[r * vp + org_pad : r * vp + org_pad + ac] = True
                gid[r * vp + org_pad : r * vp + org_pad + ac] = (
                    v_org + r * added_w + np.arange(ac, dtype=np.int32)
                )

            x_np = rng.normal(0.0, 0.4, (b_cur, h_dim)).astype(np.float32)
            x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
            if fp8_act:
                xq, xsc = lmh_mod._quantize_act_fp8_per_row(x_j)
                logits = (
                    (np.asarray(xq.astype(jnp.float32)) @ w_f32_ref)
                    * (0.5 * sc_np)
                    * np.asarray(xsc, np.float32)
                )
            else:
                logits = (np.asarray(jax.device_get(x_j), np.float32) @ w_f32_ref) * (0.5 * sc_np)
            logits[:, ~vg_m] = -np.inf
            ref_v = ref_i = None
            for tn_val in tns:
                tv, ti = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si, _tn=tn_val, _fa=fp8_act: lmh_mod.fp8_lm_head_fused_topk64_jax(
                            xi,
                            wi,
                            si,
                            world_size=tp,
                            local_width=v_loc,
                            org_vocab_size=v_org,
                            global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad,
                            k=64,
                            logit_scale=0.5,
                            tn=_tn,
                            exact_tie_break=True,
                            use_xor_butterfly=True,
                            use_pack_fold=False,
                            fp8_act=_fa,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                tv_np, ti_np = np.asarray(tv, np.float32), np.asarray(ti, np.int32)
                for row in check_rows:
                    order = np.lexsort((gid, -logits[row]))[:64]
                    tol = 1e-5 if fp8_act else 1e-6
                    np.testing.assert_allclose(tv_np[row], logits[row, order], rtol=tol, atol=tol)
                    self.assertEqual(int(ti_np[row, 0]), int(gid[order[0]]))
                    if np.all(np.diff(logits[row, order]) < -1e-6):
                        np.testing.assert_array_equal(ti_np[row], gid[order])
                if ref_v is None:
                    ref_v, ref_i = tv_np.copy(), ti_np.copy()
                else:
                    np.testing.assert_array_equal(
                        ref_v.view(np.uint32), tv_np.view(np.uint32)
                    )
                    np.testing.assert_array_equal(ref_i, ti_np)
                jax.clear_caches()

        buf = io.StringIO()
        with (
            jax.set_mesh(mesh),
            redirect_stdout(buf),
            redirect_stderr(buf),
            mock.patch.object(pl, "pallas_call", side_effect=_pc_interp),
        ):
            # Race-checked NaN Interpret on n_v_128=3 loop at vp=1024, then NaN-checked tn=1024 vs 2048 & B=512 (n_m=2, n_v_128=2) at vp=2048.
            _run_case(896, 1024, 384, (1024,), (0, 127, 128, 255, 256, 383), ip_race)
            _run_case(1920, 2048, 384, (1024, 2048), (0, 127, 128, 255, 256, 383), ip_nan)
            _run_case(1920, 2048, 384, (512, 2048), (0, 127, 128, 255, 256, 383), ip_race, fp8_act=True)
            _run_case(1920, 2048, 512, (2048,), (0, 127, 128, 255, 256, 383, 384, 511), ip_nan)

        self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
        gc.collect()

    def test_tk64_b384_b512_tpu7x_aot_imem_and_vmem_zero_spill(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod

        sd = jax.ShapeDtypeStruct
        for ws, topo_name in ((8, "tpu7x=2x2x1"), (16, "tpu7x=2x2x2")):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            lw = 25600 if ws == 8 else 12800
            for b_aot in (384, 512):
                for tn_aot in (1024, 2048):
                    with jax.set_mesh(mesh):
                        comp = jax.jit(
                            jax.shard_map(
                                lambda x_, w_, s_, _ws=ws, _lw=lw, _tn=tn_aot: lmh_mod.fp8_lm_head_fused_topk64_jax(
                                    x_,
                                    w_,
                                    s_,
                                    world_size=_ws,
                                    local_width=_lw,
                                    org_vocab_size=200704,
                                    global_vocab_size=202048,
                                    org_vocab_padded_count=(25088 if _ws == 8 else 12544),
                                    k=64,
                                    logit_scale=0.5,
                                    tn=_tn,
                                    use_xor_butterfly=True,
                                    use_pack_fold=False,
                                ),
                                mesh=mesh,
                                in_specs=(P(), P(None, "model"), P(None, "model")),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        ).trace(
                            sd((b_aot, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                            sd((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
                            sd((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
                        ).lower(lowering_platforms=("tpu",)).compile()
                    ma = comp.memory_analysis()
                    imem = int(getattr(ma, "generated_code_size_in_bytes", -1))
                    temp = int(getattr(ma, "temp_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    self.assertLess(imem, 2_500_000, f"ws={ws} B={b_aot} tn={tn_aot}: IMEM {imem}")
                    self.assertEqual(temp, 0)
            with jax.set_mesh(mesh):
                comp_w8 = jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, _ws=ws, _lw=lw: lmh_mod.fp8_lm_head_distributed_topk_jax(
                            x_,
                            w_,
                            s_,
                            world_size=_ws,
                            local_width=_lw,
                            org_vocab_size=200704,
                            global_vocab_size=202048,
                            org_vocab_padded_count=(25088 if _ws == 8 else 12544),
                            k=64,
                            logit_scale=0.5,
                            fp8_act=True,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).trace(
                    sd((384, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                    sd((8192, ws * lw), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
                    sd((1, ws * lw), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
                ).lower(lowering_platforms=("tpu",)).compile()
            ma_w8 = comp_w8.memory_analysis()
            imem_w8 = int(getattr(ma_w8, "generated_code_size_in_bytes", -1))
            temp_w8 = int(getattr(ma_w8, "temp_size_in_bytes", -1))
            self.assertGreater(imem_w8, 0)
            self.assertLess(imem_w8, 2_000_000, f"ws={ws} B=384 fp8_act=True: IMEM {imem_w8}")
            self.assertEqual(temp_w8, 0)
            jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
