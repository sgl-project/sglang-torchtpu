# SPDX-License-Identifier: Apache-2.0
"""Unit, TPU7x AOT, and race-checked NaN Interpret 0-ULP tests for PR #10/#11/#12 (`im_outer`, `B<=32 tn=1024 cur_sn=512`, `B in {192, 256, 512} tn=512`)."""

from __future__ import annotations

import ast
import gc
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest import mock

import numpy as np


class TestMuseW9LmhImOuterSn512(unittest.TestCase):
    def test_zero_bare_environ_and_kn1k_bm128_preserved(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod

        self.assertTrue(bool(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK.default))
        self.assertFalse(bool(tpu_envs.SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT.default))

        # Keep kn1k (fp8_lm_head_argmax_scratch_shapes) at bm_mxu=128 for B=128.
        eff_tn, bm_mxu, use_vc, _, _ = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
            b_pad=128, h=8192, vp=25600, world_size=8, tn=1024, include_scale_vmem=True
        )
        self.assertEqual((eff_tn, bm_mxu, use_vc), (1024, 128, False))

        repo_root = Path(lmh_mod.__file__).resolve().parents[2]
        src = (repo_root / "sglang_tpu/kernels/fp8_lm_head_fused.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(src, filename="fp8_lm_head_fused.py")
        for fn_name in (
            "run_fp8_lm_head_argmax_vmem_core",
            "_fp8_lm_head_argmax_kernel",
            "fp8_lm_head_argmax_jax",
            "fp8_lm_head_distributed_topk_jax",
        ):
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

    def test_dispatch_subtile_widths_and_tpu7x_aot_zero_spills(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod

        sd = jax.ShapeDtypeStruct
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))

        # 1. Standalone k=1 dispatch: B<=32/B=384 (not fp8_act) -> tn=1024; B in {192, 256, 512} -> tn=512; fp8_act unchanged.
        seen_tn: list[tuple[int, bool, int | None]] = []
        orig_argm = lmh_mod.fp8_lm_head_argmax_jax

        def _spy_argm(*args, **kwargs):
            seen_tn.append(
                (int(args[0].shape[0]), bool(kwargs.get("fp8_act", False)), kwargs.get("tn"))
            )
            return orig_argm(*args, **kwargs)

        with mock.patch.object(lmh_mod, "fp8_lm_head_argmax_jax", side_effect=_spy_argm), jax.set_mesh(mesh8):
            for b_tok, fp8_a in (
                (1, False),
                (16, False),
                (32, False),
                (32, True),
                (192, False),
                (256, False),
                (384, False),
                (512, False),
                (512, True),
            ):
                jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_, _fa=fp8_a: lmh_mod.fp8_lm_head_distributed_topk_jax(
                            x_,
                            w_,
                            s_,
                            world_size=8,
                            local_width=25600,
                            org_vocab_size=202048,
                            global_vocab_size=202048,
                            org_vocab_padded_count=25600,
                            k=1,
                            logit_scale=0.5,
                            fp8_act=_fa,
                        ),
                        mesh=mesh8,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(
                    sd((b_tok, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                    sd((8192, 8 * 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                    sd((1, 8 * 25600), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                )
        self.assertEqual(
            seen_tn,
            [
                (1, False, 1024),
                (16, False, 1024),
                (32, False, 1024),
                (32, True, 1024),
                (192, False, 512),
                (256, False, 512),
                (384, False, 1024),
                (512, False, 512),
                (512, True, 2048),
            ],
        )
        jax.clear_caches()

        # 2. Sub-tile width selection: B<=32 & B in (256, 512) bf16 tn=1024 -> cur_sn=512; fp8_act keeps cur_sn=1024.
        def _traced_dot_rhs_widths(b_tok: int, tn_val: int, *, fp8_a: bool = False) -> tuple[int, ...]:
            seen_rhs: list[int] = []
            orig_dot = jnp.dot

            def _spy_dot(a, b, *args, **kwargs):
                if len(getattr(a, "shape", ())) == 2 and len(getattr(b, "shape", ())) == 2:
                    seen_rhs.append(int(b.shape[1]))
                return orig_dot(a, b, *args, **kwargs)

            with mock.patch.object(jnp, "dot", side_effect=_spy_dot), jax.set_mesh(mesh8):
                jax.jit(
                    jax.shard_map(
                        lambda x_, w_, s_: lmh_mod.fp8_lm_head_argmax_jax(
                            x_,
                            w_,
                            s_,
                            world_size=8,
                            local_width=25600,
                            org_vocab_size=202048,
                            global_vocab_size=202048,
                            org_vocab_padded_count=25600,
                            logit_scale=0.5,
                            tn=tn_val,
                            fp8_act=fp8_a,
                        ),
                        mesh=mesh8,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(
                    sd((b_tok, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                    sd((8192, 8 * 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
                    sd((1, 8 * 25600), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
                )
            return tuple(sorted(set(seen_rhs)))

        self.assertEqual(_traced_dot_rhs_widths(16, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(32, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(32, 1024, fp8_a=True), (1024,))
        self.assertEqual(_traced_dot_rhs_widths(256, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(192, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(256, 2048, fp8_a=False), (1024, 2048))
        self.assertEqual(_traced_dot_rhs_widths(256, 1024, fp8_a=True), (1024,))
        self.assertEqual(_traced_dot_rhs_widths(512, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(385, 1024, fp8_a=False), (512,))
        self.assertEqual(_traced_dot_rhs_widths(512, 1024, fp8_a=True), (1024,))
        jax.clear_caches()

        # 3. TPU7x TP=8 & TP=16 AOT zero-spill + IMEM checks across B<=32, B=256, and B=512 im_outer.
        for ws, topo_name, lw in ((8, "tpu7x=2x2x1", 25600), (16, "tpu7x=2x2x2", 12800)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
            for b_aot in (16, 32, 192, 256, 512):
                with jax.set_mesh(mesh):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda x_, w_, s_, _ws=ws, _lw=lw: lmh_mod.fp8_lm_head_distributed_topk_jax(
                                x_,
                                w_,
                                s_,
                                world_size=_ws,
                                local_width=_lw,
                                org_vocab_size=202048,
                                global_vocab_size=202048,
                                org_vocab_padded_count=_lw,
                                k=1,
                                logit_scale=0.5,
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
                self.assertLess(imem, 2_000_000, f"ws={ws} B={b_aot}: imem={imem}")
                self.assertEqual(temp, 0, f"ws={ws} B={b_aot}: temp={temp}")
            jax.clear_caches()
        gc.collect()

    def test_im_outer_b32_b256_interpret_race_nan_and_0ulp_parity(self) -> None:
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
        ip_on_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        orig_pc = pl.pallas_call

        def _pc_interp(fn, *a, **kw):
            kw = dict(kw)
            cp = kw.get("compiler_params")
            cid = getattr(cp, "collective_id", 0) if cp is not None else 0
            kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
            kw["interpret"] = ip_on_wait
            return orig_pc(fn, *a, **kw)

        rng = np.random.default_rng(100256)
        h_dim = 128

        def _build_gid_map(v_loc: int, vp: int) -> tuple[int, int, int, np.ndarray, np.ndarray]:
            org_pad = v_loc - 128
            added_w = v_loc - org_pad
            v_org = tp * org_pad - 41
            v_glob = v_org + tp * added_w - 13
            valid_g = np.zeros(tp * vp, dtype=bool)
            gid = np.full(tp * vp, -1, dtype=np.int32)
            for r in range(tp):
                oc = max(0, min(org_pad, v_org - r * org_pad))
                ac = max(0, min(added_w, v_glob - (v_org + r * added_w)))
                valid_g[r * vp : r * vp + oc] = True
                gid[r * vp : r * vp + oc] = r * org_pad + np.arange(oc, dtype=np.int32)
                valid_g[r * vp + org_pad : r * vp + org_pad + ac] = True
                gid[r * vp + org_pad : r * vp + org_pad + ac] = (
                    v_org + r * added_w + np.arange(ac, dtype=np.int32)
                )
            return org_pad, v_org, v_glob, valid_g, gid

        buf = io.StringIO()
        with (
            jax.set_mesh(mesh),
            redirect_stdout(buf),
            redirect_stderr(buf),
            mock.patch.object(pl, "pallas_call", side_effect=_pc_interp),
        ):
            # 1. Standalone k=1 parity for B=16, 32 (tn=512), B=129, 256, 385, 512 (cur_sn=512 + im_outer)
            #    across full (vp=2048) & tail_512 (vp=2560) + added_vocab masks, bit-exact vs tn=512/1024.
            for b_cur, v_loc, vp in (
                (16, 2432, 2560),
                (32, 2432, 2560),
                (129, 1920, 2048),
                (256, 2432, 2560),
                (385, 2432, 2560),
                (512, 2432, 2560),
            ):
                org_pad, v_org, v_glob, valid_g, gid = _build_gid_map(v_loc, vp)
                x_np = rng.normal(0.0, 0.4, (b_cur, h_dim)).astype(np.float32)
                w_np = rng.normal(0.0, 0.15, (h_dim, tp * vp)).astype(np.float32)
                sc_np = np.abs(rng.normal(0.0, 0.1, (1, tp * vp))).astype(np.float32) + 0.05
                x_j = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P()))
                w_f8 = jax.device_put(jnp.asarray(w_np, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model")))
                sc_j = jax.device_put(jnp.asarray(sc_np, jnp.float32), NamedSharding(mesh, P(None, "model")))

                logits = (
                    np.asarray(jax.device_get(x_j), np.float32) @ np.asarray(jax.device_get(w_f8), np.float32)
                ) * sc_np * 0.5
                logits[:, ~valid_g] = -np.inf
                ref_pos = np.argmax(logits, axis=1)
                ref_id = gid[ref_pos]
                ref_val = logits[np.arange(b_cur), ref_pos]

                got_v, got_i = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si: lmh_mod.fp8_lm_head_distributed_topk_jax(
                            xi,
                            wi,
                            si,
                            world_size=tp,
                            local_width=v_loc,
                            org_vocab_size=v_org,
                            global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad,
                            k=1,
                            logit_scale=0.5,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                ref_v_t, ref_i_t = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si: lmh_mod.fp8_lm_head_argmax_jax(
                            xi,
                            wi,
                            si,
                            world_size=tp,
                            local_width=v_loc,
                            org_vocab_size=v_org,
                            global_vocab_size=v_glob,
                            org_vocab_padded_count=org_pad,
                            logit_scale=0.5,
                            tn=2048,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )(x_j, w_f8, sc_j)
                np.testing.assert_array_equal(np.asarray(got_i).reshape(-1), ref_id)
                np.testing.assert_allclose(np.asarray(got_v).reshape(-1), ref_val, rtol=1e-6, atol=1e-6)
                np.testing.assert_array_equal(
                    np.asarray(got_v, dtype=np.float32).view(np.uint32),
                    np.asarray(ref_v_t, dtype=np.float32).view(np.uint32),
                )
                np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i_t))
                jax.clear_caches()

            # 2. Direct run_fp8_lm_head_argmax_vmem_core parity exercising im_outer (n_v==1, cur_subs>1)
            #    at B=128 (bm_mxu=64 n_m=2 & bm_mxu=128 n_m=1, tn=1024, tail_512) & B=256 (bm_mxu=256, n_m=1).
            vp_v, lw_v = 1536, 1536
            w_v = jax.device_put(
                jnp.asarray(rng.normal(0.0, 0.15, (h_dim, tp * vp_v)).astype(np.float32), jnp.float8_e4m3fn),
                NamedSharding(mesh, P(None, "model")),
            )
            sc_v = jax.device_put(
                jnp.asarray(np.abs(rng.normal(0.0, 0.1, (1, tp * vp_v))).astype(np.float32) + 0.05),
                NamedSharding(mesh, P(None, "model")),
            )
            for b_pad, bm_ov, compact in ((128, 128, True), (128, 64, False), (256, 256, True), (512, 256, False)):
                x_v = jax.device_put(
                    jnp.asarray(rng.normal(0.0, 0.4, (b_pad, h_dim)).astype(np.float32), jnp.bfloat16),
                    NamedSharding(mesh, P()),
                )
                rv, ri = jax.jit(
                    jax.shard_map(
                        lambda xi, wi, si: lmh_mod.fp8_lm_head_argmax_jax(
                            xi,
                            wi,
                            si,
                            world_size=tp,
                            local_width=lw_v,
                            org_vocab_size=tp * lw_v,
                            global_vocab_size=tp * lw_v,
                            org_vocab_padded_count=lw_v,
                            logit_scale=0.5,
                            tn=512,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )(x_v, w_v, sc_v)
                eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
                    b_pad=b_pad, h=h_dim, vp=vp_v, world_size=tp, tn=1024, include_scale_vmem=True
                )
                if bm_ov != bm_mxu:
                    bm_mxu = bm_ov
                pack_rows = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)
                v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
                h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

                def _run_vmem_core(xi, wi, si, _bm=bm_mxu, _cmp=compact):
                    def _k(x_ref, w_hbm, sc_hbm, out_v, out_i, *sc_refs):
                        vr = sc_refs[: len(v_shapes)]
                        sr = sc_refs[len(v_shapes) :]
                        w_buf, bv, bi, ptv, pti, sv, si_b, rv_b, ri_b, sc_vmem = vr
                        w_sem, ag_s, ag_vr, ag_ir, sc_sem = sr
                        lmh_mod.prestart_fp8_lm_head_w_dma(
                            w_hbm,
                            w_buf,
                            w_sem,
                            tn=eff_tn,
                            vp=vp_v,
                            scale_hbm_ref=sc_hbm,
                            scale_vmem_ref=sc_vmem,
                            scale_sem=sc_sem,
                        )
                        lmh_mod.run_fp8_lm_head_argmax_vmem_core(
                            x_ref,
                            w_hbm,
                            sc_vmem,
                            out_v,
                            out_i,
                            w_buf,
                            bv,
                            bi,
                            ptv,
                            pti,
                            sv,
                            si_b,
                            rv_b,
                            ri_b,
                            w_sem,
                            ag_s,
                            ag_vr,
                            ag_ir,
                            world_size=tp,
                            local_width=lw_v,
                            org_vocab_size=tp * lw_v,
                            global_vocab_size=tp * lw_v,
                            org_vocab_padded_count=lw_v,
                            logit_scale=0.5,
                            tn=eff_tn,
                            bm_mxu=_bm,
                            use_vreg_carry=use_vreg,
                            prestarted_w_initial=True,
                            scale_hbm_ref=sc_hbm,
                            scale_sem=sc_sem,
                            prestarted_scale_dma=True,
                            compact_imem=_cmp,
                        )

                    pv, pi = pl.pallas_call(
                        _k,
                        out_shape=(
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.float32),
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.int32),
                        ),
                        in_specs=[v_sp, h_sp, h_sp],
                        out_specs=(v_sp, v_sp),
                        scratch_shapes=[*v_shapes, *s_shapes],
                        compiler_params=pltpu.CompilerParams(collective_id=710, disable_bounds_checks=True),
                        interpret=ip_on_wait,
                    )(xi, wi, si.reshape(1, vp_v).astype(jnp.float32))
                    n_chunks = pack_rows // 8
                    if n_chunks == 1:
                        return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)
                    return (
                        jnp.concatenate([pv[ch * 8, :] for ch in range(n_chunks)], axis=0)[:b_pad].reshape(b_pad, 1),
                        jnp.concatenate([pi[ch * 8, :] for ch in range(n_chunks)], axis=0)[:b_pad].reshape(b_pad, 1),
                    )

                cv, ci = jax.jit(
                    jax.shard_map(
                        _run_vmem_core,
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )(x_v, w_v, sc_v)
                np.testing.assert_array_equal(
                    np.asarray(rv, dtype=np.float32).view(np.uint32),
                    np.asarray(cv, dtype=np.float32).view(np.uint32),
                )
                np.testing.assert_array_equal(np.asarray(ri), np.asarray(ci))
                jax.clear_caches()

            # 3. Exact lowest-global-ID tie-break at B=256 across cur_sn=512 sub-tiles & ranks.
            vp_t, v_loc_t = 1024, 1024
            x_tie = np.zeros((256, h_dim), dtype=np.float32)
            x_tie[:, 0] = 1.0
            w_tie = np.zeros((h_dim, tp * vp_t), dtype=np.float32)
            w_tie[0, 17] = 1.0
            w_tie[0, 529] = 1.0
            w_tie[0, 4 * vp_t + 17] = 1.0
            w_tie[0, 6 * vp_t + 640] = 1.0
            x_tie[200, 0] = 0.0
            x_tie[200, 1] = 1.0
            w_tie[1, 6 * vp_t + 640] = 1.5
            w_tie[1, 17] = 1.0
            sc_tie = np.ones((1, tp * vp_t), dtype=np.float32)
            _, ai_t = jax.jit(
                jax.shard_map(
                    lambda xi, wi, si: lmh_mod.fp8_lm_head_distributed_topk_jax(
                        xi,
                        wi,
                        si,
                        world_size=tp,
                        local_width=v_loc_t,
                        org_vocab_size=tp * v_loc_t,
                        global_vocab_size=tp * v_loc_t,
                        org_vocab_padded_count=v_loc_t,
                        k=1,
                        logit_scale=1.0,
                    ),
                    mesh=mesh,
                    in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            )(
                jax.device_put(jnp.asarray(x_tie, jnp.bfloat16), NamedSharding(mesh, P())),
                jax.device_put(jnp.asarray(w_tie, jnp.float8_e4m3fn), NamedSharding(mesh, P(None, "model"))),
                jax.device_put(jnp.asarray(sc_tie, jnp.float32), NamedSharding(mesh, P(None, "model"))),
            )
            ai_t_np = np.asarray(ai_t).reshape(-1)
            self.assertEqual(int(ai_t_np[0]), 17)
            self.assertEqual(int(ai_t_np[200]), 6 * vp_t + 640)

        self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
