"""Wave-24 Muse LC Prefill DSA top-k Stage-1 & Stage-2 unit tests.

Covers `pre-dsa-lc-w2` (`ragged_paged_attention_v3.py`):
1. AST validity and zero raw `os.environ` accesses in
   `sglang_tpu/attention/pallas/ragged_paged_attention_v3.py`.
2. CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")`
   numerical parity and race-free execution for:
   - Register-fused Q pooling/quantization (`stages_per_qgrp == 1`, `qstride` in
     `{4, 8}`, full and partial trailing stages) in `_prefix_score_kernel`.
   - 2-slice-chunked Stage-2 sparse on-demand `_eval_od_256` with fused
     `acc_ref`/`l_ref` accumulation in `_exec_od_qg_g8` (`static_first=True`
     and `False`) and `_exec_tail_sparse_g8` (`tail_local > 0`), across both
     `TP=8` (`kv_pack_dense2=True`) and `TP=16` (`kv_pack_bd4=True`),
     `kpool in {1, 2, 4}`, `poison_vmem_nan`, and `0x7F` NaN-poisoned OOB pages.
3. TPU v7 (`2x2x1` TP=8 and `2x2x2` TP=16) Mosaic `jax.export` verification
   across LC `bq=4096/1024/512/256` and `kpool=1,2,4` shapes (`-ptk_score`
   present, zero `stablehlo.sort`).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import jax
from jax import export as jax_export
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[5]
_RPA_V3_PATH = _REPO_ROOT / "sglang_tpu/attention/pallas/ragged_paged_attention_v3.py"


def _make_batch(
    rng: np.random.Generator,
    sq_h: int,
    seqs: list[tuple[int, int]],
    t_buf: int,
    use_d2: bool,
    use_bd4: bool,
):
    q_tot = sum(q for q, _ in seqs)
    pps_list = [(kv + 511) // 512 for _, kv in seqs]
    max_pps = max(pps_list)
    tot_pgs = sum(pps_list)
    phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
    q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(np.float32)
    kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
    kvc_np = rng.normal(0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
    kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
    kvc_u8 = kvc_f8.view(np.uint8).copy()
    kvc_u8[-1, ...] = 0x7F
    kvc_f8 = kvc_u8.view(kvc_f8.dtype)
    kl = np.zeros((16,), dtype=np.int32)
    pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
    cq = np.full((17,), q_tot, dtype=np.int32)
    cq[0] = 0
    ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
    p_off = 0
    q_run = 0
    for si, (ql, kvl) in enumerate(seqs):
        kl[si] = kvl
        pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
            p_off, p_off + pps_list[si], dtype=np.int32
        )
        p_off += pps_list[si]
        q_run += ql
        cq[si + 1] = q_run
    return (
        q_np,
        kv_np,
        kvc_f8,
        kl,
        pg,
        cq,
        ckv,
        np.array([0, 0, len(seqs)], dtype=np.int32),
    )


def _to_jax(batch):
    q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
    return (
        jnp.asarray(q_np, dtype=jnp.bfloat16),
        jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
        jnp.asarray(kvc_f8),
        jnp.asarray(kl, dtype=np.int32),
        jnp.asarray(pg, dtype=np.int32),
        jnp.asarray(cq, dtype=np.int32),
        jnp.asarray(ckv, dtype=np.int32),
        jnp.asarray(dist, dtype=np.int32),
    )


class TestMuseW24RpaPtkLc(unittest.TestCase):
    """Numerical parity, race detection, and TPU v7 AOT checks for LC top-k."""

    def test_ast_and_no_raw_os_environ(self):
        src = _RPA_V3_PATH.read_text()
        tree = ast.parse(src, filename=str(_RPA_V3_PATH))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr == "environ"
            ):
                self.fail(f"Forbidden raw os.environ access at line {node.lineno}")

    def test_w24_regq_and_od256_interpret_parity(self):
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2401)
        interp = pltpu.InterpretParams(
            detect_races=True,
            uninitialized_memory="nan",
        )
        opts_lc_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )

        # Exercise stages_per_qgrp == 1 (qs=4 with bq=512; qs=8 with bq=1024),
        # partial trailing Q stage (non-multiple of q_grp_sz), kpool in {1, 2, 4},
        # TP=8 dense2 & TP=16 bd4, static_first True & False, and tail_local > 0.
        cases = (
            ("tp8_d2_kp1_qs4_part", 2, True, False, 1, [(641, 2689), (129, 2177)], 1024, 512, 1024, 4, 0),
            ("tp8_d2_kp4_qs8_tail", 2, True, False, 4, [(1153, 5249)], 1280, 1024, 2048, 8, 512),
            ("tp16_bd4_kp2_qs4_tail", 1, False, True, 2, [(641, 3713), (257, 2305)], 1024, 512, 1024, 4, 256),
            ("tp16_bd4_kp4_qs8_part", 1, False, True, 4, [(1024, 5120), (65, 3137)], 1280, 1024, 2048, 8, 512),
        )
        for tag, sq_h, use_d2, use_bd4, kpool_v, seqs, t_buf, bq_v, bkv_v, qs_v, tl_v in cases:
            with self.subTest(case=tag):
                batch_np = _make_batch(rng, sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_r = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())

                # Reference: topk_in_kernel=False, gqa_batch=1 (separate path from ik+gqa_batch=4).
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j,
                    kv_j,
                    None,
                    kvc_j,
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    None,
                    None,
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_r,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                    _prefill_topk_slices=4,
                    _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=False,
                    _prefill_topk_gqa_batch=1,
                    _prefill_topk_k_pair=1,
                    _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=kpool_v,
                )

                # Candidate: stages_per_qgrp==1 register Q quant + _eval_od_256 bl=2 + fused acc.
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_cand, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j,
                    kv_j,
                    None,
                    kvc_j,
                    kl_j,
                    pg_j,
                    cq_j,
                    ckv_j,
                    dist_j,
                    None,
                    None,
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_r | {"poison_vmem_nan"},
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                    _prefill_topk_slices=4,
                    _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=4,
                    _prefill_topk_k_pair=2 * kpool_v,
                    _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=kpool_v,
                )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_cand[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(
                    np.dot(r0.ravel(), r1.ravel())
                    / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12)
                )
                self.assertGreaterEqual(cos_v, 0.9999)

    def test_w24_tpu7x_lc_aot_export(self):
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")

        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        opts_lc_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, d2_a, bd4_a, phys_pps, kp_a, kpair_a, kpool_a, expect_tok in (
                ("tp8_lc_bq4096_kp4", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 32, 4, "ptk16_qs16_ik_g8_kp32_k1b24576_sk6_tl2048_kpool4"),
                ("tp16_lc_bq4096_kp4", 1, 24576, (4096, 32768, 256, 512), False, True, 128, 16, 32, 4, "ptk16_qs16_ik_g8_kp32_k1b24576_sk6_tl2048_kpool4"),
                ("tp8_lc_bq4096_kp2", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 16, 2, "ptk16_qs16_ik_g8_kp16_k1b24576_sk6_tl2048_kpool2"),
                ("tp8_lc_bq4096_kp1", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 8, 1, "ptk16_qs16_ik_g8_kp8_k1b24576_sk6_tl2048"),
                ("tp8_lc_bq1024_qs8", 2, 1024, (1024, 32768, 256, 512), True, False, 256, 16, 32, 4, "ptk16_qs8_ik_g8_kp32_k1b1024_sk6_tl2048_kpool4"),
                ("tp16_lc_bq1024_qs8", 1, 1024, (1024, 32768, 256, 512), False, True, 128, 16, 32, 4, "ptk16_qs8_ik_g8_kp32_k1b1024_sk6_tl2048_kpool4"),
                ("tp8_lc_u221_16k_kp1", 2, 16384, (4096, 32768, 256, 512), True, False, 256, 16, 8, 1, "ptk16_qs16_ik_g8_kp8_k1b16384_sk6_tl2048"),
                ("tp8_lc_u221_8k_kp1", 2, 8192, (4096, 32768, 256, 512), True, False, 256, 16, 8, 1, "ptk16_qs16_ik_g8_kp8_k1b8192_sk6_tl2048"),
            ):
                with self.subTest(aot=tag):
                    opts_a = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q,
                                kv,
                                None,
                                c,
                                kl_i,
                                pi_i,
                                cq_i,
                                ckv_i,
                                d,
                                None,
                                None,
                                sm_scale=0.125,
                                sliding_window=None,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=blk,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a,
                                _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=True,
                                _prefill_topk_gqa_batch=8,
                                _prefill_topk_k_pair=kpair_a,
                                _prefill_topk_k1_bq=24576,
                                _prefill_topk_sink_slices=6,
                                _prefill_topk_tail_local=2048,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 512,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn(expect_tok, mlir_a)
                    self.assertIn("-ptk_score", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w25_tail_thresh_boundary_interpret_parity(self):
        """Verify exact Stage-1 tail_thresh skip boundary (dlo_qg == 2*ptk-1 vs 2*ptk)."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2503)
        interp = pltpu.InterpretParams(
            detect_races=True,
            uninitialized_memory="nan",
        )
        opts_lc = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
                "poison_vmem_nan",
            }
        )
        # bkv=4096 (num_s=16), ptk=4 (2*ptk=8), tl=256 -> tail_thresh = 256 + 512*4 = 2304.
        # Case dead (dlo_qg=7 < 8): kv_len=6656 (kv_q_gap=6144), bkv=1 skipped by Stage-1.
        # Case live (dlo_qg=8 == 8): kv_len=6912 (kv_q_gap=6400), bkv=1 MUST be scored by Stage-1.
        # Case over_nums (2*ptk=16 > num_s=8): bkv=2048, ptk=8 -> tail_thresh=0, bkv=1 dense in Stage-2.
        cases = (
            ("dlo7_dead_skip", 2, [(512, 6656)], 512, 4096, 4, 256, False),
            ("dlo8_live_keep", 2, [(512, 6912)], 512, 4096, 4, 256, True),
            ("over_nums_guard", 2, [(512, 3584)], 512, 2048, 8, 256, False),
        )
        orig_pc = rpa_v3_mod.pl.pallas_call
        for tag, sq_h, seqs, bq_v, bkv_v, ptk_v, tl_v, expect_b1_live in cases:
            with self.subTest(boundary=tag):
                batch_np = _make_batch(rng, sq_h, seqs, 512, True, False)
                k1_captured = []

                def _capture_pc(fn, *args, **kwargs):
                    c = orig_pc(fn, *args, **kwargs)
                    if str(kwargs.get("name", "")).endswith("-ptk_score"):
                        def _w(*ca):
                            res = c(*ca)
                            jax.debug.callback(
                                lambda x: k1_captured.append(np.asarray(x)),
                                res[0],
                            )
                            return res
                        return _w
                    return c

                with patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_capture_pc):
                    q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                    out_cand, _ = rpa_v3_mod.ragged_paged_attention(
                        q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                        _prefill_opts=opts_lc, _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=True,
                        _interpret=interp, _prefill_topk_slices=ptk_v, _prefill_topk_qstride=4,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=2, _prefill_topk_k1_bq=512,
                        _prefill_topk_sink_slices=2, _prefill_topk_tail_local=tl_v,
                        _prefill_topk_kpool=1,
                    )
                jax.block_until_ready(out_cand)
                self.assertTrue(np.all(np.isfinite(np.asarray(out_cand[:512], dtype=np.float32))))
                self.assertEqual(len(k1_captured), 1)
                b1_words = k1_captured[0][0, 1, :sq_h, : (ptk_v // 4)]
                uninit_sentinel = k1_captured[0][0, 1, -1, -1]
                if expect_b1_live:
                    self.assertTrue(
                        np.all(b1_words != uninit_sentinel),
                        "dlo_qg == 2*ptk boundary must score bkv=1",
                    )
                    # Also verify parity vs topk_in_kernel=False when bkv=1 is live.
                    q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                        _prefill_opts=opts_lc - {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True, _interpret=interp, _prefill_topk_slices=ptk_v,
                        _prefill_topk_qstride=4, _prefill_topk_in_kernel=False,
                        _prefill_topk_gqa_batch=1, _prefill_topk_k_pair=1,
                        _prefill_topk_k1_bq=512, _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=tl_v, _prefill_topk_kpool=1,
                    )
                    r0 = np.asarray(out_ref[:512], dtype=np.float32)
                    r1 = np.asarray(out_cand[:512], dtype=np.float32)
                    cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                    self.assertGreaterEqual(cos_v, 0.9999)
                else:
                    self.assertTrue(
                        np.all(b1_words == uninit_sentinel),
                        "Dead tail bkv=1 must remain untouched by Stage-1 DMA",
                    )
                    # Verify Stage-2 dense tail matches topk_tail_local=0 identically (never reads skipped bkv=1).
                    q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                        _prefill_opts=opts_lc - {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True, _interpret=interp, _prefill_topk_slices=ptk_v,
                        _prefill_topk_qstride=4, _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=4, _prefill_topk_k_pair=2,
                        _prefill_topk_k1_bq=512, _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=0, _prefill_topk_kpool=1,
                    )
                    r0 = np.asarray(out_ref[:512], dtype=np.float32)
                    r1 = np.asarray(out_cand[:512], dtype=np.float32)
                    self.assertEqual(float(np.max(np.abs(r0 - r1))), 0.0)

    def test_w26_unified_tail_g8_sparse_and_imem_cap(self):
        """Verify unified tail_g8_sparse (sk=0, ptk=2 fallback) parity and <3800 KB TPU7x IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2601)
        interp = pltpu.InterpretParams(
            detect_races=True,
            uninitialized_memory="nan",
        )
        opts_lc = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )
        # Case 1: sk=0 + tail_g8_active (is_first_bkv dense + is_tail_blk sparse).
        # Case 2: ptk=2 (< 4 -> _eval_mk128_head fallback in _eval_od_strip with static_first=False).
        cases = (
            ("sk0_tail_g8_active", 2, [(1024, 6144)], 1024, 1024, 2048, 4, 8, 0, 512),
            ("ptk2_mk128_fallback", 2, [(1024, 5120)], 1024, 512, 2048, 2, 4, 2, 512),
        )
        for tag, sq_h, seqs, t_buf, bq_v, bkv_v, ptk_v, qs_v, sk_v, tl_v in cases:
            with self.subTest(unified_tail=tag):
                batch_np = _make_batch(rng, sq_h, seqs, t_buf, True, False)
                q_tot = sum(q for q, _ in seqs)
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_lc, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=True,
                    _interpret=interp, _prefill_topk_slices=ptk_v, _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=False, _prefill_topk_gqa_batch=1,
                    _prefill_topk_k_pair=1, _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=sk_v, _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=1,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_cand, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_lc | {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=True, _interpret=interp, _prefill_topk_slices=ptk_v,
                    _prefill_topk_qstride=qs_v, _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=4, _prefill_topk_k_pair=2, _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=sk_v, _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=1,
                )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_cand[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(
                    np.dot(r0.ravel(), r1.ravel())
                    / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12)
                )
                self.assertGreaterEqual(cos_v, 0.9999)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export
            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_imem_pc(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh)
                    if hasattr(x, "shape")
                    else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_imem_pc),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps, kpool_a, kpair_a in (
                ("tp8_u221_16k_kp1", 2, 16384, True, False, 256, 1, 8),
                ("tp16_p128k_24k_kp4", 1, 24576, False, True, 128, 4, 32),
            ):
                with self.subTest(imem=tag):
                    opts_i = opts_lc if sq_h == 2 else ((opts_lc - {"gqa8"}) | {"tp16_sq"})
                    specs = [
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((258, phys_pps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 256,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_imem(
                        q_i, kv_i, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i,
                        sq_h=sq_h, d2_a=d2_a, bd4_a=bd4_a, opts_i=opts_i,
                        kpool_a=kpool_a, kpair_a=kpair_a,
                    ):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i, kv_i, None, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(4096, 32768, 256, 512), _prefill_opts=opts_i,
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                            _prefill_topk_slices=16, _prefill_topk_qstride=16,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=kpair_a, _prefill_topk_k1_bq=24576,
                            _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=kpool_a,
                        )

                    _ = jax.jit(_run_imem, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = jax.jit(
                            lambda *a, f=cfn: f(*a),
                            in_shardings=(sh,) * len(s_args),
                            out_shardings=sh,
                        ).lower(*s_args).compile()
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3800 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3800 KB",
                        )

    def test_w24_auto_kpool4_default_and_optouts(self):
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        def _run_routing(sq_h: int, pps: int, bd4: bool, extra_env: dict[str, str]):
            phys_pps = 128 if bd4 else 256
            m_q = type("_Q", (), {"shape": (1, 8192, 4 * sq_h, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
            m_k = type("_K", (), {"shape": (8192, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
            m_kvc = type("_KVC", (), {"shape": (pps, phys_pps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
            m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
            m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
            m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
            m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
            base_env = {
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
            }
            base_env.update(extra_env)
            with patch.dict(os.environ, base_env, clear=False):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q,
                    keys=m_k,
                    values=None,
                    kv_cache_fused=m_kvc,
                    kv_lens=m_kl,
                    page_indices=m_pi,
                    cu_q_lens=m_cq,
                    cu_kv_lens=m_cq,
                    distribution=m_dist,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=sq_h if sq_h == 2 else 2,
                    kv_pack_bd4=bd4,
                )

        cases = (
            ("tp8_64k_default_kp1", 2, 160, False, {}, None, 8),
            ("tp8_128k_auto_kp4", 2, 256, False, {}, 4, 32),
            ("tp8_256k_auto_kp4", 2, 544, False, {}, 4, 32),
            ("tp16_128k_auto_kp4", 1, 256, True, {}, 4, 16),
            ("tp16_256k_auto_kp4", 1, 544, True, {}, 4, 16),
            ("tp8_256k_w9_off_kp1", 2, 544, False, {"SGLANG_TPU_RPA_V3_PREFILL_W9": "0", "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768,prefix_fast"}, None, 8),
            ("tp8_256k_optout_kpool1", 2, 544, False, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768,kpool1"}, None, 8),
            ("tp8_256k_optout_nokpool", 2, 544, False, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768,nokpool"}, None, 8),
            ("tp8_256k_w7_optout_kpool1", 2, 544, False, {"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "kpool1"}, None, 8),
            ("tp8_256k_override_kpool2", 2, 544, False, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768,kpool2"}, 2, 16),
            ("tp16_256k_override_kpool8", 1, 544, True, {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768,kpool8"}, 8, 64),
        )
        for label, sq_h, pps, bd4, extra_env, exp_kp, exp_kpair in cases:
            with self.subTest(auto_kpool=label):
                _run_routing(sq_h, pps, bd4, extra_env)
                self.assertEqual(cap.get("_prefill_topk_kpool"), exp_kp)
                self.assertEqual(cap["_prefill_topk_k_pair"], exp_kpair)

    def test_w52_ptk_compact_2d_qkv_parity_and_aot_imem(self):
        """Wave-60 dsa-lc-w10: K1 q_2d + S2 bkv_sz>4096 compact_2d_qkv 0-ULP parity and TPU7x IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(uninitialized_memory="nan", detect_races=True)

        def _pack_qkv_ref(q_2d_np, kv_2d_u8, sq_h):
            t_b, q_cols = q_2d_np.shape
            n_sl = q_cols // 128
            q_5d = np.zeros((1, t_b, n_sl, 2, 128), dtype=jnp.bfloat16)
            q_f32 = q_2d_np.astype(np.float32)
            for s_i in range(n_sl):
                kv_h0 = (sq_h == 1) or (s_i < n_sl // 2)
                pair = q_f32[:, s_i * 128 : (s_i + 1) * 128]
                if kv_h0:
                    q_5d[0, :, s_i, 0, :64] = pair[:, :64].astype(jnp.bfloat16)
                    q_5d[0, :, s_i, 1, :64] = pair[:, 64:].astype(jnp.bfloat16)
                else:
                    q_5d[0, :, s_i, 0, 64:] = pair[:, :64].astype(jnp.bfloat16)
                    q_5d[0, :, s_i, 1, 64:] = pair[:, 64:].astype(jnp.bfloat16)
            kv_4d_u8 = np.zeros((t_b, 1, 4, 128), dtype=np.uint8)
            if sq_h == 1:
                kv_4d_u8[:, 0, 0, :64] = kv_2d_u8[:, :64]
                kv_4d_u8[:, 0, 1, :64] = kv_2d_u8[:, 64:128]
            else:
                kv_4d_u8[:, 0, 0, :] = kv_2d_u8[:, :128]
                kv_4d_u8[:, 0, 1, :] = kv_2d_u8[:, 128:256]
            return jnp.asarray(q_5d), jax.lax.bitcast_convert_type(
                jnp.asarray(kv_4d_u8), jnp.float8_e4m3fn
            )

        opts_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast", "staged_qo",
            "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "bkv_full_unroll",
        })
        rng = np.random.default_rng(123)
        interp_cases = (
            ("tp16_bd4_qs4_kp1_rag", 1, False, True, [517, 509], [2819, 3311], 1056, 4, 1, 4, False),
            ("tp16_bd4_qs4_kp4_rag", 1, False, True, [517, 509], [2819, 3311], 1056, 4, 4, 4, True),
            ("tp16_d2_qs2_kp1_rag", 1, True, False, [291, 253], [2601, 2915], 576, 2, 1, 4, False),
            ("tp16_512b_qs1_kp4_rag", 1, False, False, [263, 251], [2701, 2803], 544, 1, 4, 4, False),
            ("tp8_512b_qs4_kp4_rag", 2, False, False, [515, 511], [2799, 3299], 1056, 4, 4, 4, True),
            ("tp8_d2_qs2_kp4_rag", 2, True, False, [277, 265], [2711, 2899], 576, 2, 4, 4, False),
        )
        for tag, sq_h, d2, bd4, ql, kvl, tb, qs, kp, ptk, a3f in interp_cases:
            with self.subTest(w52_interp=tag):
                phys_pps = 128 if bd4 else (256 if d2 else 512)
                pps = 16
                q2 = jnp.asarray(rng.normal(0, 0.4, (tb, 512 * sq_h)), jnp.bfloat16)
                kv2 = jnp.asarray(rng.normal(0, 0.35, (tb, 128 * sq_h)), jnp.float8_e4m3fn)
                q5, kv4 = _pack_qkv_ref(
                    np.asarray(q2),
                    np.asarray(jax.lax.bitcast_convert_type(kv2, jnp.uint8)),
                    sq_h,
                )
                n_slots = 8
                tot_pgs = n_slots * pps
                kvc = jnp.asarray(
                    rng.normal(0, 0.3, (tot_pgs + 2, phys_pps, 1, 4, 128)), jnp.float8_e4m3fn
                )
                kl = np.zeros((n_slots,), np.int32)
                pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
                cq = np.full((n_slots + 1,), sum(ql), np.int32)
                cq[0] = 0
                ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
                p_off, q_off = 0, 0
                for si, (q_v, kv_v) in enumerate(zip(ql, kvl)):
                    kl[si] = kv_v
                    np_s = (kv_v + 511) // 512
                    pg[si * pps : si * pps + np_s] = np.arange(p_off, p_off + np_s, dtype=np.int32)
                    p_off += np_s
                    q_off += q_v
                    cq[si + 1] = q_off
                opts = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    _prefill_topk_slices=ptk, _prefill_topk_qstride=qs,
                    _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                    _prefill_topk_k_pair=4, _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=512, _prefill_topk_kpool=kp,
                    _interpret=interp,
                )
                o5, kvc5 = rpa_v3_mod.ragged_paged_attention(
                    q5, kv4, None, kvc.copy(), jnp.asarray(kl), jnp.asarray(pg),
                    jnp.asarray(cq), jnp.asarray(ckv), jnp.array([0, 0, len(ql)], np.int32),
                    None, None, **common_kw,
                )
                o2, kvc2 = rpa_v3_mod.ragged_paged_attention(
                    q2, kv2, None, kvc.copy(), jnp.asarray(kl), jnp.asarray(pg),
                    jnp.asarray(cq), jnp.asarray(ckv), jnp.array([0, 0, len(ql)], np.int32),
                    None, None, **common_kw,
                )
                tot_q = sum(ql)
                self.assertEqual(
                    float(np.max(np.abs(np.asarray(o5[:tot_q], jnp.float32) - np.asarray(o2[:tot_q], jnp.float32)))),
                    0.0,
                )
                self.assertEqual(
                    int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc5, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc2, jnp.uint8)))),
                    0,
                )
                if a3f:
                    o5n, kvc5n = rpa_v3_mod.ragged_paged_attention(
                        q5.copy(), kv4.copy(), None, kvc.copy(), jnp.asarray(kl), jnp.asarray(pg),
                        jnp.asarray(cq), jnp.asarray(ckv), jnp.array([0, 0, len(ql)], np.int32),
                        None, None, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, **common_kw,
                    )
                    o2n, kvc2n = rpa_v3_mod.ragged_paged_attention(
                        q2.copy(), kv2.copy(), None, kvc.copy(), jnp.asarray(kl), jnp.asarray(pg),
                        jnp.asarray(cq), jnp.asarray(ckv), jnp.array([0, 0, len(ql)], np.int32),
                        None, None, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, **common_kw,
                    )
                    self.assertEqual(
                        int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o5n[:tot_q], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(o2n[:tot_q], jnp.uint8)))),
                        0,
                    )
                    self.assertEqual(
                        int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc5n, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc2n, jnp.uint8)))),
                        0,
                    )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export
            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_w52(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh) if hasattr(x, "shape") else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w52),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps in (
                ("tp16_24k_bd4_c2d_a3nf8", 1, 24576, False, True, 128),
                ("tp16_32k_bd4_c2d_a3nf8", 1, 32768, False, True, 128),
                ("tp8_16k_d2_c2d_a3nf8", 2, 16384, True, False, 256),
            ):
                with self.subTest(w52_imem=tag):
                    opts_i = opts_base | {"gqa8"} | ({"tp16_sq"} if sq_h == 1 else set())
                    specs = [
                        jax.ShapeDtypeStruct((q_l, 512 * sq_h), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((2048, phys_pps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 544,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_w52(q_i, kv_i, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i,
                                 sq_h=sq_h, d2_a=d2_a, bd4_a=bd4_a, opts_i=opts_i):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i, kv_i, None, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(4096, 32768, 256, 512), _prefill_opts=opts_i,
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                            _prefill_topk_slices=16, _prefill_topk_qstride=16,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=32, _prefill_topk_k1_bq=24576,
                            _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=4,
                        )

                    lowered = jax.jit(_run_w52, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    hlo_txt = lowered.as_text()
                    self.assertIn("-ptk16_qs16", hlo_txt)
                    self.assertIn("-c2d", hlo_txt)
                    self.assertIn("-a3nf8", hlo_txt)
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = jax.jit(
                            lambda *a, f=cfn: f(*a),
                            in_shardings=(sh,) * len(s_args),
                            out_shardings=sh,
                        ).lower(*s_args).compile()
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3266 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                        )

    def test_w61_tp16_lc_bq8192_bkv32768_and_k1_bq49152(self):
        """Wave-61 dsa-lc-w11: TP=16 bq8192+bkv32768 routing, 0-ULP interpret parity, and 48K IMEM."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        def _run_routing(sq_h: int, q_len: int, bd4: bool, lc_opts: str, w7_opts: str = ""):
            phys_pps = 128 if bd4 else 256
            pps = 544
            m_q = type("_Q", (), {"shape": (1, q_len, 4 * sq_h, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
            m_k = type("_K", (), {"shape": (q_len, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
            m_kvc = type("_KVC", (), {"shape": (pps, phys_pps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
            m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
            m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
            m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
            m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
            env_map = {
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
            }
            with patch.dict(os.environ, env_map, clear=False):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q,
                    keys=m_k,
                    values=None,
                    kv_cache_fused=m_kvc,
                    kv_lens=m_kl,
                    page_indices=m_pi,
                    cu_q_lens=m_cq,
                    cu_kv_lens=m_cq,
                    distribution=m_dist,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=sq_h if sq_h == 2 else 2,
                    kv_pack_bd4=bd4,
                )

        routing_cases = (
            ("tp16_w9_default_bq8k", 1, 24576, True, "bkv32768", "", (8192, 32768, 256, 512), 49152),
            ("tp16_w9_upgrades_bq4k_to_bq8k", 1, 24576, True, "bq4096,bkv32768", "", (8192, 32768, 256, 512), 49152),
            ("tp16_explicit_bq8k_48k", 1, 49152, True, "bq8192,bkv32768", "", (8192, 32768, 256, 512), 49152),
            ("tp16_optout_nobq8k", 1, 24576, True, "bkv32768,nobq8192", "", (4096, 32768, 256, 512), 49152),
            ("tp16_bq4k_optout_nobq8k", 1, 24576, True, "bq4096,bkv32768,nobq8192", "", (4096, 32768, 256, 512), 49152),
            ("tp16_explicit_bq2k_preserved", 1, 24576, True, "bq2048,bkv32768", "", (2048, 32768, 256, 512), 49152),
            ("tp8_bq8k_still_clamped", 2, 16384, False, "bq8192,bkv32768", "", (4096, 32768, 256, 512), 24576),
        )
        for label, sq_h, q_len, bd4, lc_opts, w7_opts, exp_mblk, exp_k1b in routing_cases:
            with self.subTest(routing=label):
                _run_routing(sq_h, q_len, bd4, lc_opts, w7_opts)
                self.assertEqual(cap["m_block_sizes"], exp_mblk)
                self.assertEqual(cap["_prefill_topk_k1_bq"], exp_k1b)

        # Interpret parity: larger bq & k1_bq matching smaller bq at 0-ULP.
        rng = np.random.default_rng(6101)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        opts_tp16 = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
                "tp16_sq",
            }
        )
        batch_np = _make_batch(rng, 1, [(1024, 5120), (257, 3073)], 1536, False, True)
        outs = []
        for bq_v, k1b_v in ((512, 1024), (1024, 2048)):
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
            out_v, _ = rpa_v3_mod.ragged_paged_attention(
                q_j,
                kv_j,
                None,
                kvc_j,
                kl_j,
                pg_j,
                cq_j,
                ckv_j,
                dist_j,
                None,
                None,
                sm_scale=0.125,
                sliding_window=None,
                m_block_sizes=(bq_v, 2048, 256, 512),
                _prefill_opts=opts_tp16 | ({"poison_vmem_nan"} if bq_v == 1024 else set()),
                _fused_out_pack=1,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _a3_out_norm_eps=1e-5,
                _a3_out_fp8_mult=32.0,
                _kv_pack_dense2=False,
                _kv_pack_bd4=True,
                _interpret=interp,
                _prefill_topk_slices=4,
                _prefill_topk_qstride=4,
                _prefill_topk_in_kernel=True,
                _prefill_topk_gqa_batch=4,
                _prefill_topk_k_pair=8,
                _prefill_topk_k1_bq=k1b_v,
                _prefill_topk_sink_slices=2,
                _prefill_topk_tail_local=256,
                _prefill_topk_kpool=4,
            )
            outs.append(np.asarray(out_v[:1281], dtype=np.float32))
        self.assertTrue(np.all(np.isfinite(outs[1])))
        self.assertEqual(float(np.max(np.abs(outs[0] - outs[1]))), 0.0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export
            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_w61(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh)
                    if hasattr(x, "shape")
                    else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w61),
            tpu_info_for_cpu_export(),
        ):
            for tag, q_l in (("tp16_24k_bq8k", 24576), ("tp16_48k_bq8k_k1b49k", 49152)):
                with self.subTest(aot_w61=tag):
                    specs = [
                        jax.ShapeDtypeStruct((q_l, 512), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((2048, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 544,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_w61(q_i, kv_i, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i, kv_i, None, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(8192, 32768, 256, 512), _prefill_opts=opts_tp16,
                            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=False, _kv_pack_bd4=True,
                            _prefill_topk_slices=16, _prefill_topk_qstride=16,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=32, _prefill_topk_k1_bq=49152,
                            _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=4,
                        )

                    lowered = jax.jit(_run_w61, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    hlo_txt = lowered.as_text()
                    self.assertIn("-bq_8192_256-bkv_32768_512", hlo_txt)
                    self.assertIn("-ptk16_qs16", hlo_txt)
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = jax.jit(
                            lambda *a, f=cfn: f(*a),
                            in_shardings=(sh,) * len(s_args),
                            out_shardings=sh,
                        ).lower(*s_args).compile()
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3266 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                        )

    def test_w62_ptk_qstride32_routing_interpret_and_aot_imem(self):
        """Wave-61 dsa-lc-w12: opt-in qstride=32 routing, Interpret parity, downshift, and TPU7x AOT."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        def _run_routing(sq_h: int, bd4: bool, qs_str: str):
            phys_pps = 128 if bd4 else 256
            pps = 544
            m_q = type("_Q", (), {"shape": (1, 24576, 4 * sq_h, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
            m_k = type("_K", (), {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
            m_kvc = type("_KVC", (), {"shape": (pps, phys_pps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
            m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
            m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
            m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
            m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
            env_map = {
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv32768",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": qs_str,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
            }
            with patch.dict(os.environ, env_map, clear=False):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q, keys=m_k, values=None, kv_cache_fused=m_kvc,
                    kv_lens=m_kl, page_indices=m_pi, cu_q_lens=m_cq, cu_kv_lens=m_cq,
                    distribution=m_dist, attention_sink=None, sm_scale=0.125,
                    sliding_window=None, soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True,
                    a3_out_layout=sq_h if sq_h == 2 else 2, kv_pack_bd4=bd4,
                )

        for label, sq_h, bd4, qs_str, exp_qs, exp_k1b in (
            ("tp16_qs16_default", 1, True, "16", 16, 49152),
            ("tp16_qs32_optin", 1, True, "32", 32, 49152),
            ("tp8_qs16_default", 2, False, "16", 16, 24576),
            ("tp8_qs32_optin", 2, False, "32", 32, 24576),
        ):
            with self.subTest(qs_routing=label):
                _run_routing(sq_h, bd4, qs_str)
                self.assertEqual(cap["_prefill_topk_qstride"], exp_qs)
                self.assertEqual(cap["_prefill_topk_gqa_batch"], 8)
                self.assertEqual(
                    cap["_prefill_topk_k_pair"], 16 if sq_h == 1 else 32
                )
                self.assertEqual(cap["_prefill_topk_k1_bq"], exp_k1b)

        # Interpret parity for qstride=32 (full + ragged partial stage) on compact_2d_qkv.
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6201)
        opts_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast", "staged_qo",
            "gqa8", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "bkv_full_unroll",
        })
        for tag, sq_h, d2, bd4, seqs, t_buf in (
            ("tp16_bd4_qs32_c2d_rag", 1, False, True, [(2049, 6145), (2051, 5123)], 4128),
            ("tp8_d2_qs32_c2d_full", 2, True, False, [(4096, 6144)], 4096),
        ):
            with self.subTest(qs32_interp=tag):
                phys_pps = 128 if bd4 else 256
                pps = 16
                q2_np = rng.normal(0, 0.35, (t_buf, 512 * sq_h)).astype(np.float32)
                kv2_np = rng.normal(0, 0.30, (t_buf, 128 * sq_h)).astype(np.float32)
                n_slots = 8
                tot_pgs = n_slots * pps
                kvc_np = rng.normal(0, 0.25, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
                kl = np.zeros((n_slots,), np.int32)
                pg = np.full((n_slots * pps,), tot_pgs + 1, np.int32)
                q_tot = sum(ql for ql, _ in seqs)
                cq = np.full((n_slots + 1,), q_tot, np.int32)
                cq[0] = 0
                ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)
                p_off, q_off = 0, 0
                for si, (ql, kvl) in enumerate(seqs):
                    kl[si] = kvl
                    np_s = (kvl + 511) // 512
                    pg[si * pps : si * pps + np_s] = np.arange(p_off, p_off + np_s, dtype=np.int32)
                    p_off += np_s
                    q_off += ql
                    cq[si + 1] = q_off
                opts_i = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                dist_j = jnp.array([0, 0, len(seqs)], np.int32)
                kl_j, pg_j, cq_j, ckv_j = jnp.asarray(kl), jnp.asarray(pg), jnp.asarray(cq), jnp.asarray(ckv)

                def _fresh_qkv():
                    return (
                        jnp.asarray(q2_np, jnp.bfloat16),
                        jnp.asarray(kv2_np, jnp.float8_e4m3fn),
                        jnp.asarray(kvc_np, jnp.float8_e4m3fn),
                    )

                q2_r, kv2_r, kvc_r = _fresh_qkv()
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q2_r, kv2_r, None, kvc_r, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(4096, 2048, 256, 512),
                    _prefill_opts=opts_i, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0, _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    _interpret=interp, _prefill_topk_slices=4, _prefill_topk_qstride=32,
                    _prefill_topk_in_kernel=False, _prefill_topk_gqa_batch=1,
                    _prefill_topk_k_pair=1, _prefill_topk_k1_bq=4096,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=256,
                    _prefill_topk_kpool=4,
                )
                q2_c, kv2_c, kvc_c = _fresh_qkv()
                out_cand, _ = rpa_v3_mod.ragged_paged_attention(
                    q2_c, kv2_c, None, kvc_c, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(4096, 2048, 256, 512),
                    _prefill_opts=opts_i | {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _kv_pack_dense2=d2,
                    _kv_pack_bd4=bd4, _interpret=interp, _prefill_topk_slices=4,
                    _prefill_topk_qstride=32, _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=32,
                    _prefill_topk_k1_bq=4096, _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=256, _prefill_topk_kpool=4,
                )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_cand[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.9999)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export
            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_w62(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh)
                    if hasattr(x, "shape")
                    else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w62),
            tpu_info_for_cpu_export(),
        ):
            aot_cases = (
                ("tp16_24k_bq8k_qs32", 1, 24576, 8192, 49152, False, True, 4, 32, "-ptk16_qs32"),
                ("tp16_48k_bq8k_qs32", 1, 49152, 8192, 49152, False, True, 4, 32, "-ptk16_qs32"),
                ("tp8_16k_bq4k_kp4_qs32", 2, 16384, 4096, 24576, True, False, 4, 32, "-ptk16_qs32"),
                ("tp8_16k_bq4k_kp1_qs32", 2, 16384, 4096, 24576, True, False, 1, 8, "-ptk16_qs16"),
                ("tp8_24k_bq4k_kp4_qs32", 2, 24576, 4096, 24576, True, False, 4, 32, "-ptk16_qs32"),
                ("tp8_bq2k_qs32_downshift", 2, 2048, 2048, 24576, True, False, 4, 32, "-ptk16_qs16"),
            )
            for tag, sq_h, q_l, bq_v, k1b_v, d2_a, bd4_a, kp_v, kpair_v, exp_tok in aot_cases:
                with self.subTest(aot_w62=tag):
                    opts_a = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                    phys_pps = 128 if bd4_a else 256
                    specs = [
                        jax.ShapeDtypeStruct((q_l, 512 * sq_h), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((2048, phys_pps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 544,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_w62(
                        q_i, kv_i, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i,
                        sq_h=sq_h, bq_v=bq_v, k1b_v=k1b_v, d2_a=d2_a, bd4_a=bd4_a,
                        kp_v=kp_v, kpair_v=kpair_v, opts_a=opts_a,
                    ):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i, kv_i, None, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_v, 32768, 256, 512), _prefill_opts=opts_a,
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                            _prefill_topk_slices=16, _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=kpair_v, _prefill_topk_k1_bq=k1b_v,
                            _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=kp_v,
                        )

                    lowered = jax.jit(_run_w62, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    hlo_txt = lowered.as_text()
                    self.assertIn(exp_tok, hlo_txt)
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = jax.jit(
                            lambda *a, f=cfn: f(*a),
                            in_shardings=(sh,) * len(s_args),
                            out_shardings=sh,
                        ).lower(*s_args).compile()
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3266 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                        )

    def test_w63_s2_vtfp8_and_tp16_kp16(self):
        """Wave-64 dec-rpa-w48: FP8 V-xpose in _unpack_one_h + TP=16 default kp=16 (0-ULP)."""
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        def _run_routing(sq_h: int, bd4: bool, qs_str: str, kpair_str: str = "0"):
            phys_pps = 128 if bd4 else 256
            pps = 544
            m_q = type("_Q", (), {"shape": (1, 24576, 4 * sq_h, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
            m_k = type("_K", (), {"shape": (24576, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
            m_kvc = type("_KVC", (), {"shape": (pps, phys_pps, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
            m_pi = type("_PI", (), {"shape": (64 * pps,), "dtype": jnp.int32})()
            m_kl = type("_KL", (), {"shape": (64,), "dtype": jnp.int32})()
            m_cq = type("_CQ", (), {"shape": (65,), "dtype": jnp.int32})()
            m_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
            env_map = {
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bkv32768",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": qs_str,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": kpair_str,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
            }
            with patch.dict(os.environ, env_map, clear=False):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q, keys=m_k, values=None, kv_cache_fused=m_kvc,
                    kv_lens=m_kl, page_indices=m_pi, cu_q_lens=m_cq, cu_kv_lens=m_cq,
                    distribution=m_dist, attention_sink=None, sm_scale=0.125,
                    sliding_window=None, soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True,
                    a3_out_layout=sq_h if sq_h == 2 else 2, kv_pack_bd4=bd4,
                )

        for label, sq_h, bd4, qs_str, kp_str, exp_kpair in (
            ("tp16_qs16_kp16", 1, True, "16", "0", 16),
            ("tp16_qs32_kp16", 1, True, "32", "0", 16),
            ("tp16_override_kp32", 1, True, "16", "32", 32),
            ("tp8_qs16_kp32", 2, False, "16", "0", 32),
            ("tp8_qs32_kp32", 2, False, "32", "0", 32),
        ):
            with self.subTest(kp_routing=label):
                _run_routing(sq_h, bd4, qs_str, kp_str)
                self.assertEqual(cap["_prefill_topk_k_pair"], exp_kpair)

        # Race-detected NaN-poisoned Interpret parity across BD4, D2, and 512B for
        # _unpack_one_h FP8 V-transpose + single _roll64(even_u32) + kp=16 vs kp=32.
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(6301)
        opts_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast", "staged_qo",
            "gqa8", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "bkv_full_unroll",
        })
        for tag, sq_h, use_d2, use_bd4 in (
            ("tp16_bd4", 1, False, True),
            ("tp8_d2", 2, True, False),
            ("tp8_512b", 2, False, False),
        ):
            with self.subTest(interpret=tag):
                batch_np = _make_batch(rng, sq_h, [(1025, 3585), (257, 2305)], 1536, use_d2, use_bd4)
                q_tot = 1282
                opts_i = opts_base | ({"tp16_sq"} if sq_h == 1 else set())
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(1024, 1024, 256, 512),
                    _prefill_opts=opts_i, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4, _interpret=interp, _prefill_topk_slices=4,
                    _prefill_topk_qstride=8, _prefill_topk_in_kernel=False,
                    _prefill_topk_gqa_batch=1, _prefill_topk_k_pair=1,
                    _prefill_topk_k1_bq=1536, _prefill_topk_sink_slices=2,
                    _prefill_topk_tail_local=256, _prefill_topk_kpool=4,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_cand, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(1024, 1024, 256, 512),
                    _prefill_opts=opts_i | {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    _prefill_topk_slices=4, _prefill_topk_qstride=8,
                    _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                    _prefill_topk_k_pair=8, _prefill_topk_k1_bq=1536,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=256,
                    _prefill_topk_kpool=4,
                )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_cand[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.9999)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export
            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT IMEM check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap_w63(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh) if hasattr(x, "shape") else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args))
                return c(*ca)

            return _w

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_w63),
            tpu_info_for_cpu_export(),
        ):
            for tag, q_l, qs_v in (
                ("tp16_24k_bq8k_kp16_qs16", 24576, 16),
                ("tp16_48k_bq8k_kp16_qs32", 49152, 32),
            ):
                with self.subTest(aot_w63=tag):
                    specs = [
                        jax.ShapeDtypeStruct((q_l, 512), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_l, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((2048, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 544,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    ]
                    cap_pcs.clear()

                    def _run_w63(q_i, kv_i, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, qs_v=qs_v):
                        return rpa_v3_mod.ragged_paged_attention(
                            q_i, kv_i, None, kvc_i, kl_i, pg_i, cq_i, ckv_i, d_i, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(8192, 32768, 256, 512),
                            _prefill_opts=opts_base | {"tp16_sq"},
                            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=False, _kv_pack_bd4=True,
                            _prefill_topk_slices=16, _prefill_topk_qstride=qs_v,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=16, _prefill_topk_k1_bq=49152,
                            _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=4,
                        )

                    lowered = jax.jit(_run_w63, in_shardings=(sh,) * 8, out_shardings=sh).lower(*specs)
                    self.assertIn(f"-ptk16_qs{qs_v}_ik_g8_kp16", lowered.as_text())
                    self.assertEqual(len(cap_pcs), 2)
                    for kname, cfn, s_args in cap_pcs:
                        kc = jax.jit(
                            lambda *a, f=cfn: f(*a),
                            in_shardings=(sh,) * len(s_args),
                            out_shardings=sh,
                        ).lower(*s_args).compile()
                        code_bytes = int(kc.memory_analysis().generated_code_size_in_bytes)
                        self.assertLess(
                            code_bytes,
                            3266 * 1024,
                            f"{tag} {kname} IMEM {code_bytes / 1024.0:.1f} KB >= 3266 KB",
                        )


if __name__ == "__main__":
    unittest.main()
