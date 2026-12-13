"""Unit tests for dec-rpa-w121 (STRICT 0-ULP SWA Lean DMA/Meta/Early-Scan & Ring/Priv Init Loops):
- Part 1 (_ENABLE_SWA_LEAN_W121, ALL B):
  - _start_swabatch_group_dmas: p_i == 0 reuses sub_fallback directly (zero reload/clip) and
    _swa_compact_fast clips pb_safe once to [0, max_pg_idx - (w_pg - 1)] to drop per-page clips.
  - prepare_and_start_rpad_dmas & _run_swa_grp_vec: fold unrolled init prefetch loops into
    @pl.loop(0, jnp.minimum(n_grp, ahead)) (-72.5..-490.0KB IMEM).
- Part 2 (_ENABLE_SWA_LEAN_W121 & max_num_seqs >= 128, duo_sink_tokens == 0):
  - Deduplicate cu_q_lens_ref loads (q_prev carry) and skip dead seq_info fields in
    _start_swabatch_group_dmas and _grp_body_impl (when skip_kv_write & lazy_slot_zero).
  - Early-exit lean _scan_swa_max_re_early (lax.while_loop exiting once mx_re > max_thresh) in
    prepare_and_start_rpad_dmas & _run_rpad_vmem_core when can_grp_pre / can_grp_vec.
- Part 3 (_ENABLE_SWA_LEAN_W121):
  - Fold unrolled init prefetch loops in _run_grouped_ring_attn (not _sd_mode) and shared*
    private tail (_issue_priv_step) into @pl.loop(0, jnp.minimum(total_steps, ahead)).
- Preserves untouched paths (nobatch4 single-seq SWA, DuoAttention, u4_flat) at exact +0.0KB.
"""
from __future__ import annotations

import dataclasses
import gc
import os
import unittest
from unittest import mock

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


class TestMuseDecRpaW121(unittest.TestCase):
    """Verify w121 strict 0-ULP race-detected Interpret parity, kill-switch, and K=60 TPU7x AOT."""

    def test_w121_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across Parts 1-3."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261201)

        def _check_swa_core_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            B_i: int,
            n_act: int,
            pps_i: int,
            use_compact: bool,
            prestart: bool,
            short_ctx: bool = False,
            grp_sz: int | None = None,
        ):
            phys_i = 128 if is_tp16 else 256
            qh_out = 8 if is_tp16 else 16
            sw = 2047
            w_pg = 5
            pfx = "tp16," if is_tp16 else ""
            g_tok = f",batch{grp_sz}" if grp_sz is not None else ",batch4"
            rm = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol{g_tok},swanoz,noquest"
            cfg_i = rpa_mod.parse_decode_fast_config(
                pages_per_seq=pps_i,
                page_size=512,
                sliding_window=sw,
                mode_str=rm,
                decode_query_size=1,
                b_tokens=B_i,
                kv_pack_dense2=(not is_tp16),
                kv_pack_bd4=is_tp16,
            )
            if grp_sz is not None:
                cfg_i = dataclasses.replace(cfg_i, swabatch_group_size=grp_sz)
            spg_i = cfg_i.swabatch_group_size * cfg_i.max_ring_pages

            # Build edge-case kv_lens + zero-q_len hole inside active range + 0x7F poison page.
            kvl_np = np.zeros((B_i,), dtype=np.int32)
            edge_lens = (
                [1, 137, 512, 513, 900, 1024]
                if short_ctx
                else [0, 1, 513, 1800, 2047, 2048, 2560, 4097, 8192, 12288]
            )
            max_kvl = pps_i * 512
            for i in range(n_act):
                kvl_np[i] = min(edge_lens[i % len(edge_lens)], max_kvl)

            cq_np = np.zeros((B_i + 1,), dtype=np.int32)
            cur_q = 0
            for i in range(B_i):
                cq_np[i] = cur_q
                # Inject a zero-q_len hole at seq 3 when n_act > 5 to stress q_prev/q_next carry.
                if i < n_act and not (n_act > 5 and i == 3):
                    cur_q += 1
            cq_np[B_i] = cur_q

            n_ro = 24
            poison_pg = n_ro
            pool = poison_pg + 1
            pg_mat = np.full((B_i, pps_i), poison_pg, dtype=np.int32)
            for i in range(n_act):
                hi_p = max(0, (int(kvl_np[i]) - 1) // 512 + 1)
                if hi_p > 0:
                    pg_mat[i, :hi_p] = (np.arange(hi_p, dtype=np.int32) + i * 3) % n_ro
            pg_np = pg_mat.reshape(-1)
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([n_act, n_act, n_act], dtype=np.int32)

            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_i, 1, 4, 128), dtype=np.uint8)
            kvc_u8[poison_pg] = 0x7F
            kvc_v = lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, qh_out * 64)) * 0.2, jnp.bfloat16)
            kvm_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            pg_stride = 256

            def _run(enable_w121: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_SWA_LEAN_W121", enable_w121):
                    def _kern(*refs):
                        it = iter(refs)
                        kvl_r, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it)
                        pg_sm_r = None if use_compact else next(it)
                        q_h, gt_h, kvm_h, kvc_h, pg_h = next(it), next(it), next(it), next(it), next(it)
                        o_h = next(it)
                        q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (
                            next(it) for _ in range(8)
                        )
                        w_sm = next(it)
                        pg_hb, pg_hm, pg_hs = (
                            (next(it), next(it), next(it)) if use_compact else (None, None, None)
                        )
                        comp_sm = next(it) if use_compact else None
                        b_s = next(it)
                        q_vm[...] = q_h[...]
                        gt_vm[...] = gt_h[...]
                        kvm_vm[...] = kvm_h[...]
                        isv_vm[...] = jnp.zeros_like(isv_vm[...])
                        eff_pg_r = comp_sm if use_compact else pg_sm_r
                        if use_compact:
                            rpa_mod.compact_swa_page_indices_smem(
                                kv_lens_ref=kvl_r,
                                page_indices_hbm_ref=pg_h,
                                cu_kv_lens_ref=ckv_r,
                                distribution_ref=dt_r,
                                compact_smem_ref=comp_sm,
                                pg_hbm_buf=pg_hb,
                                pg_hbm_meta=pg_hm,
                                pg_hbm_sem=pg_hs,
                                w_pg=w_pg,
                                page_size=512,
                                sliding_window=sw,
                            )
                        pre_st = None
                        if prestart:
                            pre_st = rpa_mod.prepare_and_start_rpad_dmas(
                                kv_lens_ref=kvl_r,
                                page_indices_ref=eff_pg_r,
                                cu_q_lens_ref=cq_r,
                                cu_kv_lens_ref=ckv_r,
                                distribution_ref=dt_r,
                                kv_cache_hbm_ref=kvc_h,
                                bkv_vmem_ref=bkv_vm,
                                bkv_sems=b_s,
                                sliding_window=sw,
                                cfg=cfg_i,
                                one_block_per_seq=True,
                                decode_query_size=1,
                                kv_pack_dense2=(not is_tp16),
                                interpret_mode=True,
                                b_tokens=B_i,
                                init_sv_vmem_ref=isv_vm,
                                use_grp_vec=True,
                                kv_pack_bd4=is_tp16,
                                swa_compact_w_pg=(w_pg if use_compact else None),
                            )
                        rpa_mod._run_rpad_vmem_core(
                            kv_lens_ref=kvl_r,
                            page_indices_ref=eff_pg_r,
                            cu_q_lens_ref=cq_r,
                            cu_kv_lens_ref=ckv_r,
                            distribution_ref=dt_r,
                            q_vmem_ref=q_vm,
                            kv_merged_vmem_ref=kvm_vm,
                            gate_vmem_ref=gt_vm,
                            kv_cache_hbm_ref=kvc_h,
                            o_out_vmem_ref=oo_vm,
                            updated_kv_cache_hbm_ref=None,
                            bkv_vmem_ref=bkv_vm,
                            state_vmem_ref=st_vm,
                            o_vmem_ref=o_vm,
                            kv_write_vmem_ref=None,
                            init_sv_vmem_ref=isv_vm,
                            written_cnt_smem_ref=w_sm,
                            bkv_sems=b_s,
                            cache_write_sem=None,
                            sm_scale=128.0 ** -0.5,
                            sliding_window=sw,
                            k_scale=0.1,
                            v_scale=0.1,
                            cfg=cfg_i,
                            one_block_per_seq=True,
                            decode_query_size=1,
                            in_kernel_pack2=True,
                            has_gate=True,
                            out_norm_eps=1e-5,
                            kv_pack_dense2=(not is_tp16),
                            kv_pack_bd4=is_tp16,
                            interpret_mode=True,
                            prestarted_bkv_state=pre_st,
                            use_grp_vec=True,
                            skip_kv_write=True,
                            swa_compact_w_pg=(w_pg if use_compact else None),
                        )
                        o_h[...] = oo_vm[...]

                    sp_a = [jnp.asarray(kvl_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                    if not use_compact:
                        sp_a.append(jnp.asarray(pg_np))
                    h_a = [q_v, gt_v, kvm_v, kvc_v, jnp.asarray(pg_np)]
                    in_s = [
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ]
                    scr_a = [
                        pltpu.VMEM((B_i, 16, 128), jnp.bfloat16),
                        pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                        pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn),
                        pltpu.VMEM((B_i, qh_out, 128), jnp.bfloat16),
                        pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                        pltpu.VMEM((3, cfg_i.swabatch_group_size * qh_out, 128), jnp.float32),
                        pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                        pltpu.VMEM((2, B_i, qh_out, 128), jnp.float32),
                        pltpu.SMEM((2 + cfg_i.num_slots,), jnp.int32),
                        *(
                            [
                                pltpu.SMEM((2 * pg_stride,), jnp.int32),
                                pltpu.SMEM((4,), jnp.int32),
                                pltpu.SemaphoreType.DMA((1,)),
                                pltpu.SMEM((B_i * w_pg,), jnp.int32),
                            ]
                            if use_compact
                            else []
                        ),
                        pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                    ]
                    return pl.pallas_call(
                        _kern,
                        out_shape=jax.ShapeDtypeStruct((B_i, qh_out * 64), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=len(sp_a),
                            in_specs=in_s,
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=scr_a,
                            grid=(1,),
                        ),
                        interpret=ip_race,
                    )(*sp_a, *h_a)

            o_ref = _run(False)
            o_new = _run(True)
            r_np = np.asarray(o_ref, np.float32)
            n_np = np.asarray(o_new, np.float32)
            u_ref = np.asarray(lax.bitcast_convert_type(o_ref, jnp.uint16))
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
            neq = int(np.sum(u_ref != u_new))
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite output")
            print(f"W121_INTERP {lbl}: neq={neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # 1. BD4 B=128 compact + prestarted + partial group + zero-q_len hole (Parts 1 & 2 full)
        _check_swa_core_0ulp(
            "bd4_b128_compact_pre_part99",
            is_tp16=True, B_i=128, n_act=99, pps_i=24, use_compact=True, prestart=True, grp_sz=8,
        )
        # 2. D2 B=128 short-ctx (<=1K, NO early exit) + n_grp=1 < ahead_g + prestarted
        _check_swa_core_0ulp(
            "d2_b128_short1k_pre_nact6",
            is_tp16=False, B_i=128, n_act=6, pps_i=4, use_compact=False, prestart=True, short_ctx=True, grp_sz=8,
        )
        # 3. BD4 B=128 empty batch n_act=0 (zero-trip @pl.loop + 0-iter while_loop)
        _check_swa_core_0ulp(
            "bd4_b128_empty_nact0",
            is_tp16=True, B_i=128, n_act=0, pps_i=24, use_compact=True, prestart=True, grp_sz=8,
        )
        # 4. D2 B=128 consume-only (prestart=False -> _core_early_scan + not-bkv_prestarted @pl.loop)
        _check_swa_core_0ulp(
            "d2_b128_consume_only_part102",
            is_tp16=False, B_i=128, n_act=102, pps_i=24, use_compact=False, prestart=False, grp_sz=8,
        )
        # 5. BD4 B=64 Part 1 only (B < 128 keeps Part 2 cleanly off)
        _check_swa_core_0ulp(
            "bd4_b64_part1_only_nact51",
            is_tp16=True, B_i=64, n_act=51, pps_i=24, use_compact=True, prestart=True, grp_sz=4,
        )

        # 6. Part 3: ring4k (_run_grouped_ring_attn not _sd_mode @pl.loop) + shared64 priv tail (@pl.loop)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_part3_0ulp(lbl: str, *, is_tp16: bool, B_i: int, n_act: int, pps_i: int, sh_grp: int, sh_pgs: int):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            kvl = np.zeros((B_i,), dtype=np.int32)
            lens = [1, 137, 2049, 4096, 6145, 8193, 12289, 16384]
            for i in range(n_act):
                kvl[i] = min(sh_pgs * 512 + lens[i % len(lens)], pps_i * 512)
            ro_base = sh_pgs
            n_ro = 16
            wr_base = ro_base + n_ro
            poison_pg = wr_base + B_i
            pool = poison_pg + 1
            pg_mat = np.full((B_i, pps_i), poison_pg, dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            for i in range(n_act):
                hi_p = (int(kvl[i]) - 1) // 512
                if hi_p > sh_pgs:
                    pg_mat[i, sh_pgs:hi_p] = ro_base + ((np.arange(hi_p - sh_pgs, dtype=np.int32) + i * 3) % n_ro)
                if hi_p >= sh_pgs:
                    pg_mat[i, hi_p] = wr_base + i
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_u8[poison_pg] = 0x7F
            kvc = lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, B_i, 8, 2, 128) if is_tp16 else (1, B_i, 16, 1, 128)
            q = jnp.asarray(rng.standard_normal(q_shape) * 0.1, jnp.bfloat16)
            km = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((B_i, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_i - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B_i // sh_grp), dtype=jnp.int32) if sh_grp > 0 else None
            if sh_grp > 0:
                rm = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,foldcol,noprivgrp,swanoz,noquest"
            else:
                rm = f"{pfx}w8,ring4k,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

            def _run_p3(enable_w121: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_SWA_LEAN_W121", enable_w121), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(orig_parse(*a, **kw), num_slots=4),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                        mode_str=rm, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt, out_norm_eps=1e-5, kv_pack_bd4=is_tp16, kv_pack_dense2=(not is_tp16),
                        shared_pages=sp, interpret=ip_race,
                    )

            o_ref, kv_ref = _run_p3(False)
            o_new, kv_new = _run_p3(True)
            u_ref = np.asarray(lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            kv_neq = int(
                np.sum(
                    np.asarray(lax.bitcast_convert_type(kv_ref, jnp.uint8))
                    != np.asarray(lax.bitcast_convert_type(kv_new, jnp.uint8))
                )
            )
            md = float(np.max(np.abs(np.asarray(o_ref, np.float32)[:n_act] - np.asarray(o_new, np.float32)[:n_act])))
            self.assertTrue(np.all(np.isfinite(np.asarray(o_new, np.float32)[:n_act])), f"{lbl}: non-finite")
            print(f"W121_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        _check_part3_0ulp("bd4_ring4k_part3_b16_nact11", is_tp16=True, B_i=16, n_act=11, pps_i=36, sh_grp=0, sh_pgs=0)
        _check_part3_0ulp("d2_sh64_privtail_part3_b64_nact50", is_tp16=False, B_i=64, n_act=50, pps_i=40, sh_grp=64, sh_pgs=8)

    def test_w121_k60_aot_and_guards(self):
        """Kill-switch, K=60 TPU7x AOT strict IMEM reductions, and exact +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertTrue(bool(rpa_mod._ENABLE_SWA_LEAN_W121))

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

        def _aot_imem(
            is_tp16: bool, B_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w121: bool = True, short_bf: bool = False
        ) -> float:
            tp = 16 if is_tp16 else 8
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = (5120 if is_tp16 else 10240) // 8
            phys_r = 128 if is_tp16 else 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            pfx = "tp16," if is_tp16 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            if short_bf:
                rm_f = rm_s
                df_len = 3
            elif sh_g > 0:
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3 + max(1, B_a // sh_g)
            else:
                rm_f = f"{pfx}w8,ring4k,{'c8192' if is_tp16 else 'c4096'},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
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
            r_pair = B_a // n_ch
            wo_shape = (60, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (60, o_in, 8192)
            args_kn = (
                s((1,), jnp.int32),
                s((B_a // n_ch, 8192), jnp.float32),
                s((B_a, o_in), jnp.bfloat16),
                s((60, 4), jnp.int32),
                s((B_a,), jnp.int32),
                s((B_a * pps_a,), jnp.int32),
                s((B_a * pps_a,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s(wo_shape, jnp.float8_e4m3fn),
                s((60, 8192, 2048), jnp.float8_e4m3fn),
                s((60, 8192, 256), jnp.bfloat16),
                s((60, e_loc, 512, 8192), jnp.uint32),
                s((60, e_loc, 16, 8192), jnp.bfloat16),
                s((60, e_loc, 512, 4096), jnp.uint32),
                s((60, e_loc, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn),
                s((60, 8192, qkv_c), jnp.float8_e4m3fn),
                s((60, 8192, o_in), jnp.float8_e4m3fn),
                s((60, 2, v_cols), jnp.float32),
                s((45, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32),
                s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32),
                s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32),
                s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            with mock.patch.object(rpa_mod, "_ENABLE_SWA_LEAN_W121", enable_w121), mock.patch.dict(
                os.environ, env_a
            ):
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
                                swa_has_rope=True,
                                ful_has_rope=False,
                                rpa_mode_str_swa=rm_s,
                                rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=(not is_tp16),
                                kv_pack_bd4=is_tp16,
                                allow_large_b=(B_a >= 128),
                            )[:2],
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

        def _aot_rpa_guard(
            rm_g: str, *, is_tp16: bool, B_g: int, pps_g: int, sw: int | None, enable_w121: bool, packed: bool = True
        ) -> float:
            mesh = mesh16 if is_tp16 else mesh8
            o_in = 8192 // (16 if is_tp16 else 8)
            phys_r = (128 if is_tp16 else 256) if packed else 512
            q_shape = (1, B_g, 8, 2, 128) if (is_tp16 and packed) else (1, B_g, 16, 1, 128)
            args_g = (
                s(q_shape, jnp.bfloat16),
                s((B_g, 1, 4, 128), jnp.float8_e4m3fn),
                s((516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_g,), jnp.int32),
                s((B_g * pps_g,), jnp.int32),
                s((B_g + 1,), jnp.int32),
                s((B_g + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((B_g, o_in), jnp.bfloat16),
            )
            sh_g_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_g)
            with mock.patch.object(rpa_mod, "_ENABLE_SWA_LEAN_W121", enable_w121):
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda q_, km_, kvc_, kvl_, pg_, cq_, ckv_, dt_, gt_: rpa_mod.run_decode_fast_rpa(
                                q_, km_, None, kvc_, kvl_, pg_, cq_, ckv_, dt_,
                                sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=0.1, v_scale=0.1,
                                mode_str=rm_g, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                                gate=gt_, out_norm_eps=1e-5,
                                kv_pack_bd4=(is_tp16 and packed),
                                kv_pack_dense2=((not is_tp16) and packed),
                            )[0],
                            mesh=mesh,
                            in_specs=(P(),) * len(args_g),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .lower(*sh_g_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        # 1. Target K=60 regimes: strict IMEM reductions vs kill-switch OFF + VMEM/IMEM caps
        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, short_bf, min_save_kb in (
            ("tp8_sh128_b384_p544",  False, 384, 544, 128, True,  False, 80.0),
            ("tp8_sh128_b256_p544",  False, 256, 544, 128, True,  False, 80.0),
            ("tp8_bf64_b64_p544",    False, 64,  544, 64,  False, False, 50.0),
            ("tp8_rg_b256_p544",     False, 256, 544, 0,   False, False, 120.0),
            ("tp16_bf128_b384_p544", True,  384, 544, 128, False, False, 200.0),
            ("tp16_bf128_b256_p544", True,  256, 544, 128, False, False, 100.0),
            ("tp16_bf64_b64_p544",   True,  64,  544, 64,  False, False, 50.0),
            ("tp16_rg_b384_p544",    True,  384, 544, 0,   False, False, 300.0),
            ("tp16_sc1k_b384_p4",    True,  384, 4,   0,   False, True,  400.0),
        ):
            im_off = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w121=False, short_bf=short_bf)
            im_on = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w121=True, short_bf=short_bf)
            save_kb = im_off - im_on
            print(
                f"W121_AOT {lbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertGreater(im_on, 0.0)
            self.assertGreaterEqual(
                save_kb, min_save_kb, f"{lbl}: expected >= {min_save_kb:.1f}KB IMEM reduction, got {save_kb:.1f}KB"
            )

        # 2. Exact +0.0KB IMEM guards on untouched non-grouped SWA (nobatch4) & u4_flat (w_pg<=4)
        for glbl, rm_g, is_tp16, B_g, pps_g, sw, packed in (
            ("guard_tp8_swa_nobatch4", "w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", False, 64, 16, 2047, True),
            ("guard_tp16_swa_nobatch4", "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", True, 64, 16, 2047, True),
            ("guard_tp8_swa_u4flat", "w8,u4flat,c2048,q256,pbf16,batchfull,swanoz,noquest", False, 64, 16, 1535, False),
        ):
            im_off = _aot_rpa_guard(rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w121=False, packed=packed)
            im_on = _aot_rpa_guard(rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w121=True, packed=packed)
            print(
                f"W121_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
