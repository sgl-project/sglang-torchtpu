"""Wave-70 Muse LC Prefill `pre-dsa-lc-w21` Quest K1 + contig-128 S2 unit tests.

Covers `w9-k-pre-dsa-lc-w21`:
1. Env / KV pool / wrapper wiring:
   - `SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST` defaults to `False`.
   - When enabled, `unified_kv_pool` promotes default `n_sub=1 -> 4` when
     decode Quest is off, `_quest_k_summary_operand` forwards `k_summary`,
     and `attention_pallas_rpa_v3` forwards `_prefill_topk_quest=True`.
2. Quest Stage-1 (`_prefix_quest_score_kernel`) + Contiguous 128-tok S2
   (`prefix_topk_contig_128=True`):
   - Verified via CPU `InterpretParams(detect_races=True, uninitialized_memory="nan")`
     across `TP=8 D2` & `TP=16 BD4`, `n_sub in (1, 4)`, multi-seq mixed
     `wr_lim > 0` / `wr_lim == 0` / partial-page cold chunk, NaN/120.0 poison
     isolation (`0-ULP`), and default-OFF `0-ULP` parity.
   - Opposing-sign `kpool4`-killer & planted orthogonal-V needle parity vs dense
     (`cos >= 0.999`) verifying `100%` contiguous 128-token slice alignment.
3. TPU v7 (`tpu7x=2x2x1`) AOT IMEM (`<= 3,266 KB`) for `ptk_quest_n4` and
   `contig_128` Stage-2 across `TP=8 D2` (`gk=16, 32`) & `TP=16 BD4` (`gk=24, 32`).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _to_f32(arr: jnp.ndarray) -> np.ndarray:
    return np.asarray(arr.astype(jnp.float32))


def _seed_exact_prefix_via_rpa(
    rpa_v3_mod,
    sq_h: int,
    bd4: bool,
    seqs: list[tuple[int, int]],
    n_sub: int,
    pps: int,
    seed: int,
    k_blocks_per_seq: dict[tuple[int, int], np.ndarray] | None = None,
    v_blocks_per_seq: dict[tuple[int, int], np.ndarray] | None = None,
    poison_mode: str = "nan",
):
    """Seeds prefix pages through RPA itself so KV layout matches HW packing bit-for-bit."""
    rng = np.random.default_rng(seed)
    n_slots = max(4, len(seqs))
    tot_pgs = sum((kvl + 511) // 512 for _, kvl in seqs) + 4
    phys_ps = 128 if bd4 else 256

    kl_full = np.array([kvl for _, kvl in seqs] + [0] * (n_slots - len(seqs)), np.int32)
    pg = np.full((n_slots * pps,), tot_pgs - 1, np.int32)
    ckv = np.arange(n_slots + 1, dtype=np.int32) * (pps * 512)

    p_off = 0
    prefix_toks = []
    tail_q_toks = []
    prefix_kv_rows = []
    tail_kv_rows = []
    cq_seed = [0]
    kl_seed = []
    pg_seed_blocks = []

    for si, (ql, kvl) in enumerate(seqs):
        n_pg = (kvl + 511) // 512
        perm = rng.permutation(n_pg).astype(np.int32)
        seq_pg = p_off + perm
        pg[si * pps : si * pps + n_pg] = seq_pg
        p_off += n_pg

        written = kvl - ql
        if written > 0:
            kl_seed.append(written)
            cq_seed.append(cq_seed[-1] + written)
            pg_seed_blocks.append(pg[si * pps : (si + 1) * pps])
            pk = rng.normal(0.0, 0.22, (written, 128 * sq_h)).astype(np.float32)
            if k_blocks_per_seq is not None:
                for (s_id, sub_abs), k_arr in k_blocks_per_seq.items():
                    if s_id == si:
                        st = sub_abs * 128
                        en = min(st + 128, written)
                        if en > st:
                            pk[st:en, : 64 * sq_h] = k_arr[: en - st]
            if v_blocks_per_seq is not None:
                for (s_id, sub_abs), v_arr in v_blocks_per_seq.items():
                    if s_id == si:
                        st = sub_abs * 128
                        en = min(st + 128, written)
                        if en > st:
                            pk[st:en, 64 * sq_h :] = v_arr[: en - st]
            prefix_kv_rows.append(pk)
        prefix_toks.append(written)
        tail_q_toks.append(ql)
        tail_kv_rows.append(rng.normal(0.0, 0.22, (ql, 128 * sq_h)).astype(np.float32))

    q_tot = sum(tail_q_toks)
    cq_tail = np.zeros((n_slots + 1,), np.int32)
    cur = 0
    for si, ql in enumerate(tail_q_toks):
        cur += ql
        cq_tail[si + 1] = cur
    for si in range(len(tail_q_toks), n_slots):
        cq_tail[si + 1] = cur

    poison_val = np.nan if poison_mode == "nan" else 120.0
    kvc_init = jnp.full(
        (tot_pgs, phys_ps, 1, 4, 128), poison_val, dtype=jnp.float8_e4m3fn
    )
    ksum_init = jnp.full(
        (tot_pgs, n_sub, 256), poison_val, dtype=jnp.float8_e4m3fn
    )

    interp = pltpu.InterpretParams(detect_races=False, uninitialized_memory="nan")
    seed_opts = frozenset({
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
    }) | ({"tp16_sq", "w9"} if sq_h == 1 else set())

    pref_tot = sum(prefix_toks)
    if pref_tot > 0:
        n_seed = len(kl_seed)
        n_seed_slots = max(4, n_seed)
        kl_s_arr = np.array(kl_seed + [0] * (n_seed_slots - n_seed), np.int32)
        while len(cq_seed) < n_seed_slots + 1:
            cq_seed.append(cq_seed[-1])
        pg_s_arr = np.concatenate(
            pg_seed_blocks
            + [np.full((pps,), tot_pgs - 1, np.int32)] * (n_seed_slots - n_seed)
        )
        ckv_s_arr = np.arange(n_seed_slots + 1, dtype=np.int32) * (pps * 512)
        kv_pref_np = np.concatenate(prefix_kv_rows, axis=0)
        q_pref_np = rng.normal(0.0, 0.20, (pref_tot, 512 * sq_h)).astype(np.float32)
        _, kvc_seeded, ksum_seeded = rpa_v3_mod.ragged_paged_attention(
            jnp.asarray(q_pref_np, jnp.bfloat16),
            jnp.asarray(kv_pref_np, jnp.float8_e4m3fn),
            None,
            kvc_init,
            jnp.asarray(kl_s_arr, jnp.int32),
            jnp.asarray(pg_s_arr, jnp.int32),
            jnp.asarray(cq_seed, jnp.int32),
            jnp.asarray(ckv_s_arr, jnp.int32),
            jnp.asarray([0, 0, n_seed], jnp.int32),
            None,
            None,
            sm_scale=0.125,
            m_block_sizes=(256, 1024, 256, 512),
            _prefill_opts=seed_opts,
            _fused_out_pack=sq_h,
            _prepared_inputs=True,
            _skip_decode=True,
            _a3_out_layout=True,
            _kv_pack_dense2=not bd4,
            _kv_pack_bd4=bd4,
            _interpret=interp,
            k_summary=ksum_init,
        )
    else:
        kvc_seeded, ksum_seeded = kvc_init, ksum_init

    kv_tail = jnp.asarray(np.concatenate(tail_kv_rows, axis=0), jnp.float8_e4m3fn)
    q_tail = jnp.asarray(
        rng.normal(0.0, 0.30, (q_tot, 512 * sq_h)), jnp.bfloat16
    )
    return (
        q_tail,
        kv_tail,
        kvc_seeded,
        ksum_seeded,
        jnp.asarray(kl_full, jnp.int32),
        jnp.asarray(pg, jnp.int32),
        jnp.asarray(cq_tail, jnp.int32),
        jnp.asarray(ckv, jnp.int32),
        jnp.asarray([0, 0, len(seqs)], jnp.int32),
        q_tot,
    )


class MuseW70K1QuestW21Test(unittest.TestCase):
    """Unit tests for Wave-70 `pre-dsa-lc-w21` Quest Stage-1 + contig-128 Stage-2."""

    def test_w21_env_pool_and_wrapper_wiring(self):
        """PREFILL_TOPK_QUEST defaults False; opt-in wires pool, operand, and wrapper."""
        from sglang_tpu import attention_pallas_rpa_base as base_mod
        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod
        from sglang_tpu.envs import envs

        self.assertFalse(bool(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.get()))

        def _invoke_with_cap(*, tp16_sq: bool, quest_en: bool, global_k: int):
            cap = {}

            def _fake_rpa(*args, **kwargs):
                cap.update(kwargs)
                return args[0], args[3]

            sq_h = 1 if tp16_sq else 2
            phys_ps = 128 if tp16_sq else 256
            with (
                envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.override("m0_ring_fuse"),
                envs.SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS.override("w9,lc_prefill,sb_od"),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.override(8),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES.override(2),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K.override(global_k),
                envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.override(quest_en),
            ):
                wrap_mod._invoke_v3_kernel(
                    _fake_rpa,
                    queries=jnp.zeros((1024, 512 * sq_h), jnp.bfloat16),
                    keys=jnp.zeros((1024, 128 * sq_h), jnp.float8_e4m3fn),
                    values=None,
                    kv_cache_fused=jnp.zeros(
                        (256, phys_ps, 1, 4, 128), jnp.float8_e4m3fn
                    ),
                    kv_lens=jnp.array([65536], jnp.int32),
                    page_indices=jnp.zeros((256,), jnp.int32),
                    cu_q_lens=jnp.array([0, 1024], jnp.int32),
                    cu_kv_lens=jnp.array([0, 65536], jnp.int32),
                    distribution=jnp.array([0, 0, 1], jnp.int32),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=True,
                    kv_pack_dense2=not tp16_sq,
                    kv_pack_bd4=tp16_sq,
                )
            return cap

        cap_off = _invoke_with_cap(tp16_sq=True, quest_en=False, global_k=32)
        self.assertNotIn("_prefill_topk_quest", cap_off)

        cap_on = _invoke_with_cap(tp16_sq=False, quest_en=True, global_k=32)
        self.assertTrue(cap_on.get("_prefill_topk_quest", False))

        class _DummyPool:
            def get_quest_k_summary(self, layer_id: int):
                return f"DUMMY_KSUM_L{layer_id}"

        dummy_pool = _DummyPool()
        with (
            envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(0),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.override(False),
        ):
            self.assertFalse(base_mod._quest_k_summary_enabled())
            self.assertIsNone(base_mod._quest_k_summary_operand(dummy_pool, 0))

        with (
            envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(0),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.override(True),
        ):
            from sglang_tpu import kv_pool as kv_pool_mod

            class _FakePoolMeta:
                def __init__(self, label):
                    self.allocation_label = label

            self.assertTrue(kv_pool_mod._quest_k_summary_enabled_for_pool(_FakePoolMeta("Full")))
            self.assertFalse(kv_pool_mod._quest_k_summary_enabled_for_pool(_FakePoolMeta("SWA")))
            self.assertFalse(kv_pool_mod._quest_k_summary_enabled_for_pool(_FakePoolMeta("Unified")))
            with envs.SGLANG_TPU_MUSE_DECODE_QUEST_NSUB.override(1):
                self.assertEqual(kv_pool_mod._effective_quest_k_summary_n_sub(), 4)
            with envs.SGLANG_TPU_MUSE_DECODE_QUEST_NSUB.override(8):
                self.assertEqual(kv_pool_mod._effective_quest_k_summary_n_sub(), 8)
            self.assertTrue(base_mod._quest_k_summary_enabled())
            self.assertEqual(
                base_mod._quest_k_summary_operand(dummy_pool, 3),
                "DUMMY_KSUM_L3",
            )
            import torch
            from torch_tpu._internal import pallas as _torch_pallas

            class _FakeOp:
                def register_fake(self, fn):
                    return fn

            with (
                patch.dict(base_mod._OP_CACHE, {}, clear=True),
                patch.dict(base_mod._OP_TO_SPEC, {}, clear=True),
                patch.dict(base_mod._OP_TO_KSUM_OP, {}, clear=True),
                patch.object(
                    _torch_pallas,
                    "custom_jax_kernel",
                    return_value=lambda *a, **kw: None,
                ),
                patch.object(
                    torch.library,
                    "custom_op",
                    side_effect=lambda *a, **kw: (lambda fn: _FakeOp()),
                ),
            ):
                op = base_mod._build_pallas_kernel_op(
                    wrap_mod.TpuPallasRpaV3AttnBackend.kernel_spec,
                    with_k_summary=False,
                )
                self.assertIn(op, base_mod._OP_TO_KSUM_OP)
                # Cached path must also keep _OP_TO_KSUM_OP populated.
                op_cached = base_mod._build_pallas_kernel_op(
                    wrap_mod.TpuPallasRpaV3AttnBackend.kernel_spec,
                    with_k_summary=False,
                )
                self.assertIs(op_cached, op)
                self.assertIn(op_cached, base_mod._OP_TO_KSUM_OP)

    def test_w21_quest_k1_interpret_race_nan_and_default_off(self):
        """Race-checked CPU interpret parity: NaN/120.0 poison isolation + default-off 0-ULP."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset({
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
            "sb_od",
        })

        # Mixed batch (pps=66 -> ring_blks=1 LC path):
        # (1) prefix wr_lim=1 + partial tail, (2) cold wr_lim==0,
        # (3) exact bkv written boundary, (4) cold unaligned written prefix (< 1 full page).
        cases = (
            (
                "tp16_bd4_nsub4_gk8",
                1,
                True,
                4,
                8,
                16,
                2048,
                256,
                [(256, 2816), (256, 256), (256, 2304), (256, 448)],
                66,
            ),
            (
                "tp16_bd4_nsub1_gk8",
                1,
                True,
                1,
                8,
                16,
                2048,
                256,
                [(256, 2816), (256, 256)],
                66,
            ),
            (
                "tp8_d2_nsub4_gk8",
                2,
                False,
                4,
                8,
                16,
                2048,
                256,
                [(256, 2816), (256, 256), (256, 448)],
                66,
            ),
        )
        for label, sq_h, bd4, n_sub, gk, qs, bkv_sz, bq_sz, seqs, pps_c in cases:
            with self.subTest(case=label):
                q_t, kv_t, kvc_nan, ksum_nan, kl, pg, cq, ckv, dist, q_tot = (
                    _seed_exact_prefix_via_rpa(
                        rpa_v3_mod, sq_h, bd4, seqs, n_sub, pps=pps_c, seed=210 + n_sub + sq_h,
                        poison_mode="nan",
                    )
                )
                kvc_garb = jnp.where(
                    jnp.isnan(kvc_nan), jnp.float8_e4m3fn(120.0), kvc_nan
                )
                ksum_garb = jnp.where(
                    jnp.isnan(ksum_nan), jnp.float8_e4m3fn(120.0), ksum_nan
                )
                opts = base_opts | ({"tp16_sq", "w9"} if sq_h == 1 else set())
                seen_names: list[str] = []
                orig_pc = rpa_v3_mod.pl.pallas_call

                def _cap(fn, *args, **kwargs):
                    seen_names.append(str(kwargs.get("name", "")))
                    return orig_pc(fn, *args, **kwargs)

                def _run(kvc_in, ksum_in, quest_flag: bool):
                    seen_names.clear()
                    with patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap):
                        return rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_t, copy=True),
                            jnp.array(kv_t, copy=True),
                            None,
                            jnp.array(kvc_in, copy=True),
                            kl,
                            pg,
                            cq,
                            ckv,
                            dist,
                            None,
                            None,
                            sm_scale=0.125,
                            m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                            _prefill_opts=opts,
                            _fused_out_pack=sq_h,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _kv_pack_dense2=not bd4,
                            _kv_pack_bd4=bd4,
                            _interpret=interp,
                            _prefill_topk_slices=8,
                            _prefill_topk_qstride=qs,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=16 if bd4 else 32,
                            _prefill_topk_k1_bq=bq_sz,
                            _prefill_topk_sink_slices=2,
                            _prefill_topk_tail_local=0,
                            _prefill_topk_kpool=4,
                            _prefill_topk_global_k=gk,
                            _prefill_topk_quest=quest_flag,
                            k_summary=(
                                jnp.array(ksum_in, copy=True)
                                if ksum_in is not None
                                else None
                            ),
                        )

                jax.clear_caches()
                out_nan, _, ks_out_nan = _run(kvc_nan, ksum_nan, True)
                self.assertTrue(
                    any(f"ptk_quest_n{n_sub}" in nm for nm in seen_names),
                    f"{label}: missing ptk_quest_n{n_sub} in {seen_names}",
                )
                out_garb, _, ks_out_garb = _run(kvc_garb, ksum_garb, True)
                o_nan = _to_f32(out_nan[:q_tot])
                o_garb = _to_f32(out_garb[:q_tot])
                self.assertTrue(np.all(np.isfinite(o_nan)), f"{label}: NaN output")
                self.assertTrue(
                    np.array_equal(o_nan, o_garb),
                    f"{label}: unwritten cache/ksum poison leaked",
                )
                # Also verify newly completed pages in k_summary are finite and poison-free.
                kl_np = np.asarray(kl)
                pg_np = np.asarray(pg)
                for si, (_, kvl) in enumerate(seqs):
                    for lp in range(kvl // 512):
                        pp = int(pg_np[si * pps_c + lp])
                        self.assertTrue(
                            np.all(np.isfinite(_to_f32(ks_out_nan[pp]))),
                            f"{label}: seq {si} page {lp} k_summary not finite",
                        )
                        self.assertTrue(
                            np.array_equal(
                                np.asarray(ks_out_nan[pp]),
                                np.asarray(ks_out_garb[pp]),
                            )
                        )

                # Default-OFF (_prefill_topk_quest=False) must emit ptk_score and be 0-ULP vs k_summary=None.
                out_off_ks, _, _ = _run(kvc_nan, ksum_nan, False)
                self.assertFalse(any("ptk_quest" in nm for nm in seen_names))
                out_off_no, _ = _run(kvc_nan, None, False)
                self.assertTrue(
                    np.array_equal(_to_f32(out_off_ks[:q_tot]), _to_f32(out_off_no[:q_tot])),
                    f"{label}: default-OFF output changed when k_summary passed",
                )
        jax.clear_caches()

    def test_w21_quest_opposing_sign_needle_recall(self):
        """Contiguous 128-tok unpack + Quest K1 hits cos>=0.999 on opposing-sign kpool4-killer."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=False, uninitialized_memory="nan")
        opts_base = frozenset({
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
            "sb_od",
        })

        for sq_h, bd4, bkv_sz, gk in ((1, True, 2048, 4), (2, False, 2048, 4)):
            label = f"{'tp16_bd4' if bd4 else 'tp8_d2'}_gk{gk}"
            with self.subTest(case=label):
                # 1 seq: 2560 prefix (5 pages = 20 slices; bkv0 covers 16 slices), 256 query.
                # Plant needle in contiguous sub-slice #11 (page 2, sub-slice 3) with
                # alternating opposing-sign keys [+6, -6, +6, -6] so kpool4 cancels K_mean=0!
                seqs = [(256, 2816)]
                pps = 66
                needle_sub = 11
                k_alt = np.zeros((128, 64 * sq_h), dtype=np.float32)
                for h_i in range(sq_h):
                    # First 16 dims carry strong alternating needle aligned to query.
                    k_alt[0::2, h_i * 64 : h_i * 64 + 16] = 6.0
                    k_alt[1::2, h_i * 64 : h_i * 64 + 16] = -6.0
                v_needle = np.zeros((128, 64 * sq_h), dtype=np.float32)
                for h_i in range(sq_h):
                    v_needle[0::2, h_i * 64 + 16 : h_i * 64 + 32] = 8.0
                    v_needle[1::2, h_i * 64 + 16 : h_i * 64 + 32] = -8.0

                q_t, kv_t, kvc, ksum, kl, pg, cq, ckv, dist, q_tot = (
                    _seed_exact_prefix_via_rpa(
                        rpa_v3_mod,
                        sq_h,
                        bd4,
                        seqs,
                        n_sub=4,
                        pps=pps,
                        seed=501 + sq_h,
                        k_blocks_per_seq={(0, needle_sub): k_alt},
                        v_blocks_per_seq={(0, needle_sub): v_needle},
                    )
                )
                # Align queries with the +6 needle direction.
                q_arr = np.asarray(_to_f32(q_t)).copy()
                for qh in range(8 * sq_h):
                    q_arr[:, qh * 64 : qh * 64 + 16] = 4.0
                q_t = jnp.asarray(q_arr, jnp.bfloat16)

                opts = opts_base | ({"tp16_sq", "w9"} if sq_h == 1 else set())
                seen_n: list[str] = []
                orig_pc = rpa_v3_mod.pl.pallas_call

                def _cap_n(fn, *args, **kwargs):
                    seen_n.append(str(kwargs.get("name", "")))
                    return orig_pc(fn, *args, **kwargs)

                def _eval(ptk_slices: int, quest_en: bool, glob_k: int):
                    seen_n.clear()
                    with patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap_n):
                        return rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_t, copy=True),
                            jnp.array(kv_t, copy=True),
                            None,
                            jnp.array(kvc, copy=True),
                            kl,
                            pg,
                            cq,
                            ckv,
                            dist,
                            None,
                            None,
                            sm_scale=0.125,
                            m_block_sizes=(256, bkv_sz, 256, 512),
                            _prefill_opts=opts,
                            _fused_out_pack=sq_h,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _kv_pack_dense2=not bd4,
                            _kv_pack_bd4=bd4,
                            _interpret=interp,
                            _prefill_topk_slices=ptk_slices,
                            _prefill_topk_qstride=16,
                            _prefill_topk_in_kernel=bool(ptk_slices > 0),
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=16 if bd4 else 32,
                            _prefill_topk_k1_bq=256,
                            _prefill_topk_sink_slices=2 if ptk_slices > 0 else 0,
                            _prefill_topk_tail_local=0,
                            _prefill_topk_kpool=4,
                            _prefill_topk_global_k=glob_k,
                            _prefill_topk_quest=quest_en,
                            k_summary=(
                                jnp.array(ksum, copy=True) if quest_en else None
                            ),
                        )[0][:q_tot]

                jax.clear_caches()
                out_dense = _to_f32(_eval(ptk_slices=0, quest_en=False, glob_k=0))
                out_quest = _to_f32(_eval(ptk_slices=8, quest_en=True, glob_k=gk))
                self.assertTrue(
                    any("ptk_quest_n4" in nm for nm in seen_n),
                    f"{label}: Quest kernel not invoked: {seen_n}",
                )
                num = float(np.sum(out_dense * out_quest))
                den = float(
                    np.linalg.norm(out_dense) * np.linalg.norm(out_quest) + 1e-12
                )
                cos = num / den
                self.assertGreaterEqual(
                    cos, 0.999, f"{label}: Quest needle cosine={cos:.6f} < 0.999"
                )
        jax.clear_caches()

    def test_w21_quest_tpu7x_aot_imem(self):
        """Production 256K bkv=8192/16384 Quest K1 + contig-128 S2 fits TPU7x <= 3266 KB IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

        opts_base = frozenset({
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
            "sb_od",
        })
        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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

        aot_cases = (
            ("tp16_bd4_256k_bkv8k_quest_gk32", 1, 32768, 8192, 32, True, 32),
            ("tp16_bd4_256k_bkv16k_quest_gk32", 1, 32768, 16384, 32, True, 32),
            ("tp8_d2_256k_bkv8k_quest_gk32", 2, 24576, 8192, 32, False, 32),
            ("tp8_d2_256k_bkv16k_quest_gk32", 2, 24576, 16384, 32, False, 32),
        )
        for label, sq_h_a, t_aot, bkv_a, qs_a, bd4_a, gk_a in aot_cases:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
                tpu_info_for_cpu_export(),
                self.subTest(aot=label),
            ):
                pps_a = 544
                n_s_a = 64
                phys_ps = 128 if bd4_a else 256
                specs = [
                    jax.ShapeDtypeStruct((t_aot, 512 * sq_h_a), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct(
                        (t_aot, 128 * sq_h_a), jnp.float8_e4m3fn, sharding=sh
                    ),
                    jax.ShapeDtypeStruct(
                        (2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh
                    ),
                    jax.ShapeDtypeStruct((n_s_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a * pps_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                cap_pcs.clear()
                opts_cur = opts_base | ({"tp16_sq", "w9"} if sq_h_a == 1 else set())

                def _run_aot(q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_):
                    return rpa_v3_mod.ragged_paged_attention(
                        q_,
                        kv_,
                        None,
                        kvc_,
                        kl_,
                        pg_,
                        cq_,
                        ckv_,
                        d_,
                        None,
                        None,
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(4096, bkv_a, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h_a,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4_a,
                        _kv_pack_bd4=bd4_a,
                        _prefill_topk_slices=8,
                        _prefill_topk_qstride=qs_a,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16 if bd4_a else 32,
                        _prefill_topk_k1_bq=t_aot,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=2048,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=gk_a,
                        _prefill_topk_quest=True,
                        k_summary=ks_,
                    )

                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    jax.jit(_run_aot).lower(*specs)
                self.assertEqual(len(cap_pcs), 2)
                self.assertTrue(
                    any("ptk_quest_n4" in kn for kn, _, _ in cap_pcs),
                    f"{label}: missing ptk_quest_n4 in {[kn for kn, _, _ in cap_pcs]}",
                )
                self.assertTrue(
                    any(f"_quest_n4" in kn and f"_gk{gk_a}" in kn for kn, _, _ in cap_pcs),
                    f"{label}: missing _quest_n4/_gk{gk_a} in {[kn for kn, _, _ in cap_pcs]}",
                )
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[IMEM] {label} {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w22_wr_lim_sb_needle_parity(self):
        """Needle inside bkv==wr_lim_sb (pre-tail AND tail) + g_i>0 transition has cos>=0.999."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        opts_base = frozenset({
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
            "sb_od",
        })
        bkv_sz = 1024
        pps = 16
        cases = (
            # (label, sq_h, bd4, n_sub, q_len, kv_len, tl, needle_sub, gk)
            ("tp16_bd4_n4_wr_lim_pre_tail", 1, True, 4, 256, 5120, 512, 33, 8),
            ("tp8_d2_n4_wr_lim_in_tail_2bq", 2, False, 4, 512, 5376, 512, 34, 8),
            ("tp8_d2_n1_wr_lim_pre_tail", 2, False, 1, 256, 5376, 512, 32, 8),
            ("tp16_bd4_g1_first_active", 1, True, 4, 512, 1792, 512, 4, 8),
        )
        for label, sq_h, bd4, n_sub, q_len, kv_len, tl, needle_sub, gk in cases:
            with self.subTest(case=label):
                rng = np.random.default_rng(700 + needle_sub + sq_h)
                k_needle = np.full((128, 64 * sq_h), 0.1, dtype=np.float32)
                for kh in range(sq_h):
                    k_needle[:, kh * 64 : kh * 64 + 16] = 6.0
                v_needle = np.full((128, 64 * sq_h), -0.5, dtype=np.float32)
                for kh in range(sq_h):
                    v_needle[:, kh * 64 + 32 : kh * 64 + 48] = 3.5 + 0.25 * kh

                # Place noise on non-needle subs so needle dominates softmax.
                k_blocks = {(0, needle_sub): k_needle}
                v_blocks = {(0, needle_sub): v_needle}
                seqs = [(q_len, kv_len), (256, 2048)]
                (
                    q_t,
                    kv_t,
                    kvc,
                    ksum,
                    kl,
                    pg,
                    cq,
                    ckv,
                    dist,
                    q_tot,
                ) = _seed_exact_prefix_via_rpa(
                    rpa_v3_mod,
                    sq_h,
                    bd4,
                    seqs,
                    n_sub=n_sub,
                    pps=pps,
                    seed=720 + needle_sub + sq_h,
                    k_blocks_per_seq=k_blocks,
                    v_blocks_per_seq=v_blocks,
                )
                q_arr = np.asarray(_to_f32(q_t)).copy()
                for qh in range(8 * sq_h):
                    q_arr[:q_len, qh * 64 : qh * 64 + 16] = 4.0
                q_t = jnp.asarray(q_arr, jnp.bfloat16)

                opts = opts_base | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                def _eval(ptk_slices: int, quest_en: bool, glob_k: int):
                    return rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_t, copy=True),
                        jnp.array(kv_t, copy=True),
                        None,
                        jnp.array(kvc, copy=True),
                        kl,
                        pg,
                        cq,
                        ckv,
                        dist,
                        None,
                        None,
                        sm_scale=0.125,
                        m_block_sizes=(256, bkv_sz, 256, 512),
                        _prefill_opts=opts,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=not bd4,
                        _kv_pack_bd4=bd4,
                        _interpret=interp,
                        _prefill_topk_slices=ptk_slices,
                        _prefill_topk_qstride=16,
                        _prefill_topk_in_kernel=bool(ptk_slices > 0),
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16 if bd4 else 32,
                        _prefill_topk_k1_bq=256,
                        _prefill_topk_sink_slices=2 if ptk_slices > 0 else 0,
                        _prefill_topk_tail_local=tl if ptk_slices > 0 else 0,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=glob_k,
                        _prefill_topk_quest=quest_en,
                        k_summary=(
                            jnp.array(ksum, copy=True) if quest_en else None
                        ),
                    )[0][:q_len]

                jax.clear_caches()
                out_dense = _to_f32(_eval(ptk_slices=0, quest_en=False, glob_k=0))
                out_quest = _to_f32(_eval(ptk_slices=4, quest_en=True, glob_k=gk))
                cos = float(np.sum(out_dense * out_quest)) / float(
                    np.linalg.norm(out_dense) * np.linalg.norm(out_quest) + 1e-12
                )
                self.assertGreaterEqual(
                    cos,
                    0.999,
                    f"{label}: wr_lim_sb needle cosine={cos:.6f} < 0.999",
                )
        jax.clear_caches()

    def test_w23_qs16_w_q_cap_and_ik_topk_aot_imem(self):
        """qs=16 + bq=4096 unlocks Quest in-kernel top-k (kpool untouched) within TPU7x IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(
                topology_name="tpu7x=2x2x1", platform="tpu"
            )
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

        opts_base = frozenset({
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
            "sb_od",
        })
        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))
            k_out_shape = kwargs.get("out_shape")

            def _w(*ca):
                s_args = jax.tree_util.tree_map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh)
                    if hasattr(x, "shape")
                    else x,
                    ca,
                )
                cap_pcs.append((kname, c, s_args, k_out_shape))
                return c(*ca)

            return _w

        cases = (
            ("tp16_bd4_256k_qs16_quest_n4_gk32", 1, True, 4, 32),
            ("tp8_d2_256k_qs16_quest_n4_gk32", 2, False, 4, 32),
            ("tp8_d2_256k_qs32_quest_n1_gk14", 2, False, 1, 14),
            ("tp16_bd4_256k_qs16_kpool_off", 1, True, 0, 32),
        )
        for label, sq_h_a, bd4_a, n_sub_a, gk_a in cases:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
                tpu_info_for_cpu_export(),
                self.subTest(aot=label),
            ):
                t_aot = 8192
                pps_a = 544
                n_s_a = 64
                phys_ps = 128 if bd4_a else 256
                specs = [
                    jax.ShapeDtypeStruct((t_aot, 512 * sq_h_a), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((t_aot, 128 * sq_h_a), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a * pps_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                ]
                if n_sub_a > 0:
                    specs.append(
                        jax.ShapeDtypeStruct((2048, n_sub_a, 256), jnp.float8_e4m3fn, sharding=sh)
                    )
                cap_pcs.clear()
                opts_cur = opts_base | ({"tp16_sq", "w9"} if sq_h_a == 1 else set())
                qs_a = 32 if n_sub_a == 1 else 16

                def _run_aot(q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_=None):
                    return rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(4096, 16384, 256, 512),
                        _prefill_opts=opts_cur,
                        _fused_out_pack=sq_h_a,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_dense2=not bd4_a,
                        _kv_pack_bd4=bd4_a,
                        _prefill_topk_slices=8,
                        _prefill_topk_qstride=qs_a,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16 if bd4_a else 32,
                        _prefill_topk_k1_bq=4096,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=5120,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=gk_a,
                        _prefill_topk_quest=(n_sub_a > 0),
                        k_summary=ks_,
                    )

                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    lowered = jax.jit(_run_aot).lower(*specs)
                self.assertEqual(len(cap_pcs), 2)
                if n_sub_a > 0:
                    self.assertTrue(
                        any(f"ptk_quest_n{n_sub_a}" in kn for kn, _, _, _ in cap_pcs),
                        f"{label}: missing ptk_quest_n{n_sub_a} in {[kn for kn, _, _, _ in cap_pcs]}",
                    )
                    self.assertTrue(
                        any(f"_quest_n{n_sub_a}" in kn and f"_gk{gk_a}" in kn for kn, _, _, _ in cap_pcs),
                        f"{label}: missing _quest_n{n_sub_a}/_gk{gk_a} in {[kn for kn, _, _, _ in cap_pcs]}",
                    )
                    # Verify in-kernel top-k emits (max_q_grps, 8, 128) i32 directly.
                    k1_out_s = cap_pcs[0][3][0]
                    self.assertEqual(tuple(k1_out_s.shape[1:]), (8, 128))
                    self.assertEqual(k1_out_s.dtype, jnp.int32)
                else:
                    # Kpool fallback without Quest remains untouched (no _gk32 global OD).
                    self.assertTrue(
                        any("ptk_score" in kn for kn, _, _, _ in cap_pcs),
                        f"{label}: expected ptk_score in {[kn for kn, _, _, _ in cap_pcs]}",
                    )
                    self.assertFalse(
                        any("_gk32" in kn for kn, _, _, _ in cap_pcs),
                        f"{label}: unexpected _gk32 without Quest in {[kn for kn, _, _, _ in cap_pcs]}",
                    )
                for kname, pc_call, pc_args, _ in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[IMEM] {label} {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
                if n_sub_a > 0:
                    tot_comp = lowered.compile()
                    tot_kb = int(tot_comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[TOT_IMEM] {label}: {tot_kb:.1f} KB", flush=True)
        jax.clear_caches()

    def test_w23_streaming_without_prefix_fast_no_unbound(self):
        """Streaming >32K without prefix_fast must not raise NameError on use_glob_od_mode."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(
                topology_name="tpu7x=2x2x1", platform="tpu"
            )
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

        sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
        opts_no_pf = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "staged_qo",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
            "tp16_sq",
            "w9",
        })
        pps_a = 128
        n_s_a = 4
        specs = [
            jax.ShapeDtypeStruct((4096, 512), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((4096, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((512, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((n_s_a,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_a * pps_a,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
        ]
        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            jax.clear_caches()
            with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                lowered = jax.jit(
                    lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_: rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(4096, 8192, 256, 512),
                        _prefill_opts=opts_no_pf,
                        _fused_out_pack=1,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=False,
                        _kv_pack_bd4=True,
                    )
                ).lower(*specs)
            self.assertIsNotNone(lowered)
        jax.clear_caches()

    def test_w24_wq_cap_tightening_and_kpool_qs16_guard(self):
        """w_q_cap=256 only fires at eff_bq_topk==4096 when Quest global-topk is eligible."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(
                topology_name="tpu7x=2x2x1", platform="tpu"
            )
        except Exception as exc:
            self.skipTest(f"TPU7x topology AOT check unavailable: {exc}")

        opts_base = frozenset({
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
            "sb_od",
            "tp16_sq",
            "w9",
        })
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
            c = orig_pc(fn, *args, **kwargs)
            kname = str(kwargs.get("name", "unknown"))
            k_out_shape = kwargs.get("out_shape")
            k_grid = kwargs.get("grid_spec")

            def _w(*ca):
                cap_pcs.append((kname, k_grid, k_out_shape))
                return c(*ca)

            return _w

        cases = (
            ("kpool_qs16_bq8192_quest_gk32", 8192, True, 32, 128),
            ("kpool_qs16_bq4096_quest_gk0", 4096, True, 0, 128),
            ("kpool_qs16_bq4096_noquest_gk32", 4096, False, 32, 128),
            ("quest_qs16_bq4096_gk32", 4096, True, 32, 256),
        )
        for label, bq_a, q_en, gk_a, exp_wq in cases:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
                tpu_info_for_cpu_export(),
                self.subTest(wq_case=label),
            ):
                t_aot = 8192
                pps_a = 544
                n_s_a = 64
                specs = [
                    jax.ShapeDtypeStruct((t_aot, 512), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((t_aot, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a * pps_a,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s_a + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                cap_pcs.clear()

                def _run_wq(q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_):
                    return rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        m_block_sizes=(bq_a, 16384, 256, 512),
                        _prefill_opts=opts_base,
                        _fused_out_pack=1,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=False,
                        _kv_pack_bd4=True,
                        _prefill_topk_slices=8,
                        _prefill_topk_qstride=16,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16,
                        _prefill_topk_k1_bq=bq_a,
                        _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=5120,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=gk_a,
                        _prefill_topk_quest=q_en,
                        k_summary=ks_,
                    )

                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(_run_wq).lower(*specs)
                self.assertEqual(len(cap_pcs), 2)
                k1_name, k1_gs, k1_out = cap_pcs[0]
                if exp_wq == 256:
                    self.assertIn("ptk_quest_n4", k1_name)
                    # kmm_vmem shape[1] is w_q_topk
                    self.assertEqual(k1_gs.scratch_shapes[1].shape[-2], 256)
                else:
                    # Fallback / non-Quest stays at w_q_topk == 128
                    if "ptk_quest" in k1_name:
                        self.assertEqual(k1_gs.scratch_shapes[1].shape[-2], 128)
                    else:
                        self.assertIn("ptk_score", k1_name)
                        self.assertEqual(k1_gs.scratch_shapes[4].shape[-1], 128)
        jax.clear_caches()

    def test_w24_fastks_0ulp_and_race_interpret(self):
        """Full-page fastks matches reference bit-for-bit across bd4/d2/unpacked + RMW."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        def _ref_ksum_np(kv_np: np.ndarray, page_size: int, n_sub: int, mirror_64: bool):
            n_pg = kv_np.shape[0] // page_size
            sub_tok = page_size // n_sub
            out = np.empty((n_pg, n_sub, 256), dtype=np.float32)
            for p in range(n_pg):
                for s in range(n_sub):
                    sl = kv_np[p * page_size + s * sub_tok : p * page_size + (s + 1) * sub_tok]
                    k_bf = jnp.asarray(sl, jnp.float8_e4m3fn).astype(jnp.bfloat16)
                    k_hi = np.asarray(jnp.max(k_bf, axis=0).astype(jnp.float32))
                    k_lo = np.asarray(jnp.min(k_bf, axis=0).astype(jnp.float32))
                    if mirror_64:
                        h64, l64 = k_hi[:64], k_lo[:64]
                        row = np.concatenate([h64, h64, l64, l64], axis=0)
                    else:
                        row = np.concatenate([k_hi[:128], k_lo[:128]], axis=0)
                    out[p, s] = np.asarray(jnp.asarray(row, jnp.float8_e4m3fn).astype(jnp.float32))
            return np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(out, jnp.float8_e4m3fn), jnp.uint8))

        rng = np.random.default_rng(123)
        for lbl, sq_h, bd4, d2, page_size in (
            ("bd4_p512", 1, True, False, 512),
            ("d2_p512", 2, False, True, 512),
            ("unpacked_p128", 2, False, False, 128),
        ):
            with self.subTest(mode=lbl):
                phys_ps = page_size // (4 if bd4 else (2 if d2 else 1))
                n_sub = 4
                n_slots = 4
                pps = 3
                tot_pgs = 8
                # Write 1 full page + 1 partial RMW step (704 + 320 = 1024 for p512; 160 + 96 = 256 for p128)
                t_a = (page_size + 192) if page_size == 512 else (page_size + 32)
                t_b = 2 * page_size - t_a
                kv_all = rng.normal(0.0, 0.25, (2 * page_size, 128 * sq_h)).astype(np.float32)
                kv_all_f8 = np.asarray(jnp.asarray(kv_all, jnp.float8_e4m3fn).astype(jnp.float32))
                k_logical = kv_all_f8[:, : 64 * sq_h]
                ref_u8 = _ref_ksum_np(k_logical, page_size, n_sub, mirror_64=bd4)
                kv_4_128 = np.zeros((2 * page_size, 1, 4, 128), dtype=np.float32)
                kv_4_128[:, 0, 0, : 64 * sq_h] = kv_all_f8[:, : 64 * sq_h]
                kv_4_128[:, 0, 1, : 64 * sq_h] = kv_all_f8[:, 64 * sq_h :]

                # Test write_kv_only_rpa_v3 across step A (full page 0 + partial page 1) and step B (RMW page 1)
                kvc0 = jnp.full((tot_pgs, phys_ps, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
                ks0 = jnp.full((tot_pgs, n_sub, 256), np.nan, dtype=jnp.float8_e4m3fn)
                pg_t = jnp.array([2, 5, 7] + [7] * ((n_slots - 1) * pps), jnp.int32)
                ckv_t = jnp.arange(n_slots + 1, dtype=jnp.int32) * (pps * page_size)
                dist_t = jnp.array([0, 0, 1], jnp.int32)

                kv_w_a = jnp.asarray(kv_4_128[:t_a], jnp.float8_e4m3fn)
                kvc1, ks1 = rpa_v3_mod.write_kv_only_rpa_v3(
                    kv_w_a, kvc0,
                    jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
                    interpret=interp, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                    k_summary=ks0, k_summary_mirror_64=bd4,
                )
                kv_w_b = jnp.asarray(kv_4_128[t_a:], jnp.float8_e4m3fn)
                _, ks2 = rpa_v3_mod.write_kv_only_rpa_v3(
                    kv_w_b, kvc1,
                    jnp.array([t_a + t_b, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, t_b, t_b, t_b, t_b], jnp.int32), ckv_t, dist_t,
                    interpret=interp, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                    k_summary=ks1, k_summary_mirror_64=bd4,
                )
                got_u8 = np.asarray(jax.lax.bitcast_convert_type(ks2, jnp.uint8))
                self.assertEqual(int(np.sum(got_u8[[2, 5]] != ref_u8)), 0)

                # Also test ragged_paged_attention Stage-2 _update_k_summary (bd4 / d2 full+RMW)
                if page_size == 512:
                    opts_rpa = frozenset({
                        "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
                        "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
                        "mk128", "la2", "unroll_up", "bkv_full_unroll",
                    }) | ({"tp16_sq", "w9"} if sq_h == 1 else set())
                    q_a = jnp.asarray(rng.normal(0.0, 0.2, (t_a, 512 * sq_h)), jnp.bfloat16)
                    kv_a2d = jnp.asarray(kv_all_f8[:t_a], jnp.float8_e4m3fn)
                    _, rpa_kvc1, rpa_ks1 = rpa_v3_mod.ragged_paged_attention(
                        q_a, kv_a2d, None, kvc0,
                        jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
                        jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
                        None, None, sm_scale=0.125, m_block_sizes=(256, 1024, 256, 512),
                        _prefill_opts=opts_rpa, _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _interpret=interp,
                        k_summary=ks0,
                    )
                    q_b = jnp.asarray(rng.normal(0.0, 0.2, (t_b, 512 * sq_h)), jnp.bfloat16)
                    kv_b2d = jnp.asarray(kv_all_f8[t_a:], jnp.float8_e4m3fn)
                    _, _, rpa_ks2 = rpa_v3_mod.ragged_paged_attention(
                        q_b, kv_b2d, None, rpa_kvc1,
                        jnp.array([t_a + t_b, 0, 0, 0], jnp.int32), pg_t,
                        jnp.array([0, t_b, t_b, t_b, t_b], jnp.int32), ckv_t, dist_t,
                        None, None, sm_scale=0.125, m_block_sizes=(256, 1024, 256, 512),
                        _prefill_opts=opts_rpa, _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _interpret=interp,
                        k_summary=rpa_ks1,
                    )
                    got_rpa_u8 = np.asarray(jax.lax.bitcast_convert_type(rpa_ks2, jnp.uint8))
                    self.assertEqual(int(np.sum(got_rpa_u8[[2, 5]] != ref_u8)), 0)

    def test_w24_quest_skip_empty_prefix(self):
        """Skip ptk_quest_n4 via lax.cond iff all active seqs have kv_q_gap < bkv_sz."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(2024)
        page_size = 512
        bkv_sz = 2048
        bq_sz = 1024
        pps = 68
        n_s = 4
        tot_pgs = 12
        # Step A: single seq q_len=2048, kv_len=2048 -> kv_q_gap=0 < bkv_sz (skip ptk_quest_n4)
        # Step B: single seq q_len=1024, kv_len=3072 -> kv_q_gap=2048 >= bkv_sz (run ptk_quest_n4)
        t_a, t_b = 2048, 1024
        q_a_np = rng.normal(0.0, 0.15, (t_a, 512))
        kv_a_np = rng.normal(0.0, 0.15, (t_a, 128))
        q_a = jnp.asarray(q_a_np, jnp.bfloat16)
        kv_a = jnp.asarray(kv_a_np, jnp.float8_e4m3fn)
        q_a_d = jnp.asarray(q_a_np, jnp.bfloat16)
        kv_a_d = jnp.asarray(kv_a_np, jnp.float8_e4m3fn)
        q_b = jnp.asarray(rng.normal(0.0, 0.15, (t_b, 512)), jnp.bfloat16)
        kv_b = jnp.asarray(rng.normal(0.0, 0.15, (t_b, 128)), jnp.float8_e4m3fn)
        kvc0 = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks0 = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        kvc0_d = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks0_d = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        pg_t = jnp.asarray(np.tile(np.arange(pps, dtype=np.int32) % tot_pgs, n_s))
        ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
        dist_t = jnp.array([0, 0, 1], jnp.int32)

        opts_q = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od", "tp16_sq", "w9",
        })
        # Step A with Quest vs without prefix topk (both dense at kv_q_gap=0 -> 0-ULP)
        out_a_q, kvc_a, ks_a = rpa_v3_mod.ragged_paged_attention(
            q_a, kv_a, None, kvc0,
            jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_q, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=ks0,
            _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
            _prefill_topk_in_kernel=True,
        )
        out_a_d, _, ks_a_d = rpa_v3_mod.ragged_paged_attention(
            q_a_d, kv_a_d, None, kvc0_d,
            jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_q - {"prefix_fast"}, _fused_out_pack=1,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=ks0_d,
        )
        self.assertEqual(
            int(np.sum(np.asarray(jax.lax.bitcast_convert_type(out_a_q, jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(out_a_d, jnp.uint16)))),
            0,
        )
        self.assertEqual(
            int(np.sum(np.asarray(jax.lax.bitcast_convert_type(ks_a, jnp.uint8))[:4] != np.asarray(jax.lax.bitcast_convert_type(ks_a_d, jnp.uint8))[:4])),
            0,
        )
        # Step B: kv_q_gap == 2048 >= bkv_sz -> Quest prefix runs cleanly with 0 races
        out_b_q, _, _ = rpa_v3_mod.ragged_paged_attention(
            q_b, kv_b, None, kvc_a,
            jnp.array([t_a + t_b, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, t_b, t_b, t_b, t_b], jnp.int32), ckv_t, dist_t,
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_q, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=ks_a,
            _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
            _prefill_topk_in_kernel=True,
        )
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(out_b_q, np.float32)))))

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(
                topology_name="tpu7x=2x2x1", platform="tpu"
            )
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        bq_aot, bkv_aot, pps_aot, tot_aot = 4096, 16384, 544, 2048
        specs = [
            jax.ShapeDtypeStruct((bq_aot, 512), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((bq_aot, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((tot_aot, page_size // 4, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s * pps_aot,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((tot_aot, 4, 256), jnp.float8_e4m3fn, sharding=sh),
        ]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            jax.clear_caches()
            with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                lowered = jax.jit(
                    lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_: rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125, m_block_sizes=(bq_aot, bkv_aot, 256, 512),
                        _prefill_opts=opts_q, _fused_out_pack=1, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=False, _kv_pack_bd4=True, k_summary=ks_,
                        _prefill_topk_quest=True, _prefill_topk_slices=8, _prefill_topk_sink_slices=2,
                        _prefill_topk_tail_local=3072, _prefill_topk_global_k=24,
                        _prefill_topk_qstride=16, _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=64, _prefill_topk_k1_bq=4096,
                        _prefill_topk_kpool=4, _prefill_topk_in_kernel=True,
                    )
                ).lower(*specs)
            hlo_txt = lowered.as_text()
            self.assertIn("stablehlo.case", hlo_txt)
            self.assertIn("ptk_quest_n4", hlo_txt)
        jax.clear_caches()

    def test_w25_intra_chunk_quest_parity_and_aot(self):
        """Intra-chunk Quest n_sub=4: default-OFF, unaligned 2D->4D parity, tight bound, and AOT."""
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        self.assertFalse(bool(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA.get()))
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(202525)
        page_size = 512
        bkv_sz = 1024
        bq_sz = 512
        pps = 68
        n_s = 4
        tot_pgs = 24

        def _cos(a, b):
            af = np.asarray(a, np.float32).ravel()
            bf = np.asarray(b, np.float32).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        # Validation guards for direct compact-2D write_kv_only_rpa_v3 callers.
        bad_bf16 = jnp.zeros((32, 128), jnp.bfloat16)
        bad_kvc_bf16 = jnp.zeros((4, 128, 1, 4, 128), jnp.bfloat16)
        with self.assertRaises(ValueError):
            rpa_v3_mod.write_kv_only_rpa_v3(
                bad_bf16, bad_kvc_bf16,
                jnp.array([32], jnp.int32), jnp.arange(4, dtype=jnp.int32),
                jnp.array([0, 32], jnp.int32), jnp.array([0, 2048], jnp.int32),
                jnp.array([0, 0, 1], jnp.int32), interpret=interp, kv_pack_bd4=True,
            )
        bad_d2_kv = jnp.zeros((32, 256), jnp.float8_e4m3fn)
        bad_d2_kvc = jnp.zeros((4, 64, 1, 4, 128), jnp.float8_e4m3fn)  # page_size=128 % 256 != 0
        with self.assertRaises(ValueError):
            rpa_v3_mod.write_kv_only_rpa_v3(
                bad_d2_kv, bad_d2_kvc,
                jnp.array([32], jnp.int32), jnp.arange(4, dtype=jnp.int32),
                jnp.array([0, 32], jnp.int32), jnp.array([0, 512], jnp.int32),
                jnp.array([0, 0, 1], jnp.int32), interpret=interp, kv_pack_dense2=True,
            )

        # Unaligned multi-seq compact-2D vs 4D write_kv_only_rpa_v3 parity:
        # covers net_shift < 0, net_shift > 0, need_cin (off_lo % 4 != 0),
        # near-end (481, 31) with net_shift < 0 and > 0, (511, 1), and T % 32 != 0.
        unaligned_batches = (
            [(0, 13), (7, 5), (29, 483), (481, 31), (511, 1), (13, 700), (31, 511), (1, 511)],
            [(0, 32), (481, 31)],  # src_row=32 -> src_lead=0, off_lo=481 -> net_shift=+1 > 0
        )
        for lbl, sq_h, bd4 in (("bd4", 1, True), ("d2", 2, False)):
            phys_ps = page_size // (4 if bd4 else 2)
            for b_idx, pairs in enumerate(unaligned_batches):
                with self.subTest(unaligned=f"{lbl}_b{b_idx}"):
                    ns_u = len(pairs)
                    pps_u = 4
                    tot_u = ns_u * pps_u
                    t_tot = sum(q for _, q in pairs)
                    cols = 128 if bd4 else 256
                    kv_2d = jnp.asarray(rng.normal(0.0, 0.2, (t_tot, cols)), jnp.float8_e4m3fn)
                    kv_4d = np.zeros((t_tot, 1, 4, 128), dtype=np.float32)
                    kv_np_u = np.asarray(kv_2d, np.float32)
                    if bd4:
                        kv_4d[:, 0, 0, :64] = kv_np_u[:, :64]
                        kv_4d[:, 0, 1, :64] = kv_np_u[:, 64:128]
                    else:
                        kv_4d[:, 0, 0, :] = kv_np_u[:, :128]
                        kv_4d[:, 0, 1, :] = kv_np_u[:, 128:256]
                    kv_4d_j = jnp.asarray(kv_4d, jnp.float8_e4m3fn)
                    kvc_seed = jnp.asarray(
                        rng.normal(0.0, 0.15, (tot_u, phys_ps, 1, 4, 128)), jnp.float8_e4m3fn
                    )
                    ks_seed = jnp.asarray(
                        rng.normal(0.0, 0.15, (tot_u, 4, 256)), jnp.float8_e4m3fn
                    )
                    kl_u = jnp.array([g + q for g, q in pairs], jnp.int32)
                    cq_u = jnp.asarray(np.cumsum([0] + [q for _, q in pairs]), jnp.int32)
                    ckv_u = jnp.arange(ns_u + 1, dtype=jnp.int32) * (pps_u * page_size)
                    pg_u = jnp.arange(tot_u, dtype=jnp.int32)
                    dist_u = jnp.array([0, 0, ns_u], jnp.int32)
                    kvc_2d_o, ks_2d_o = rpa_v3_mod.write_kv_only_rpa_v3(
                        kv_2d, jnp.array(kvc_seed, copy=True), kl_u, pg_u, cq_u, ckv_u, dist_u,
                        interpret=interp, kv_pack_dense2=not bd4, kv_pack_bd4=bd4,
                        k_summary=jnp.array(ks_seed, copy=True), k_summary_mirror_64=bd4,
                    )
                    kvc_4d_o, ks_4d_o = rpa_v3_mod.write_kv_only_rpa_v3(
                        kv_4d_j, jnp.array(kvc_seed, copy=True), kl_u, pg_u, cq_u, ckv_u, dist_u,
                        interpret=interp, kv_pack_dense2=not bd4, kv_pack_bd4=bd4,
                        k_summary=jnp.array(ks_seed, copy=True), k_summary_mirror_64=bd4,
                    )
                    self.assertEqual(
                        int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc_2d_o, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc_4d_o, jnp.uint8)))),
                        0,
                    )
                    self.assertEqual(
                        int(np.sum(np.asarray(jax.lax.bitcast_convert_type(ks_2d_o, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(ks_4d_o, jnp.uint8)))),
                        0,
                    )

        for lbl, sq_h, bd4 in (("bd4", 1, True), ("d2", 2, False)):
            with self.subTest(pack=lbl):
                phys_ps = page_size // (4 if bd4 else 2)
                t_a = 4096
                q_np = rng.normal(0.0, 0.15, (t_a, 512 * sq_h))
                kv_np = rng.normal(0.0, 0.15, (t_a, 128 * sq_h))
                # Plant strong needle in page 0 [0:128] so Quest intra-chunk selection matches dense!
                kv_np[:128, : 64 * sq_h] = 2.0
                kv_np[:128, 64 * sq_h :] = 1.0
                q_np[2048:2560, :] = 1.5

                kvc0_q = jnp.full((tot_pgs, phys_ps, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
                ks0_q = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
                kvc0_d = jnp.full((tot_pgs, phys_ps, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
                ks0_d = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
                pg_t = jnp.asarray(np.tile(np.arange(pps, dtype=np.int32) % tot_pgs, n_s))
                ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
                dist_t = jnp.array([0, 0, 1], jnp.int32)
                opts_q = frozenset({
                    "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
                    "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
                    "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
                }) | ({"tp16_sq", "w9"} if sq_h == 1 else set())

                # Default _prefill_topk_quest_intra=False is 0-ULP identical to dense at gap=0.
                o_off, _, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_np, jnp.bfloat16),
                    jnp.asarray(kv_np, jnp.float8_e4m3fn),
                    None, jnp.array(kvc0_d, copy=True),
                    jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
                    None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                    _prefill_opts=opts_q, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=not bd4, _kv_pack_bd4=bd4, _interpret=interp,
                    k_summary=jnp.array(ks0_d, copy=True),
                    _prefill_topk_quest=True,
                    _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
                    _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
                    _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
                    _prefill_topk_in_kernel=True,
                )
                o_intra, kvc_intra, ks_intra = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_np, jnp.bfloat16),
                    jnp.asarray(kv_np, jnp.float8_e4m3fn),
                    None, kvc0_q,
                    jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
                    None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                    _prefill_opts=opts_q, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=not bd4, _kv_pack_bd4=bd4, _interpret=interp,
                    k_summary=ks0_q,
                    _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                    _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
                    _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
                    _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
                    _prefill_topk_in_kernel=True,
                )
                o_dense, kvc_dense, ks_dense = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_np, jnp.bfloat16),
                    jnp.asarray(kv_np, jnp.float8_e4m3fn),
                    None, kvc0_d,
                    jnp.array([t_a, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, t_a, t_a, t_a, t_a], jnp.int32), ckv_t, dist_t,
                    None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                    _prefill_opts=opts_q - {"prefix_fast"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=not bd4, _kv_pack_bd4=bd4, _interpret=interp,
                    k_summary=ks0_d,
                )
                self.assertEqual(
                    int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o_off, jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(o_dense, jnp.uint16)))),
                    0,
                )
                self.assertEqual(
                    int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc_intra[:8], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc_dense[:8], jnp.uint8)))),
                    0,
                )
                self.assertEqual(
                    int(np.sum(np.asarray(jax.lax.bitcast_convert_type(ks_intra[:8], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(ks_dense[:8], jnp.uint8)))),
                    0,
                )
                self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_intra, np.float32)))))
                self.assertGreater(_cos(o_intra, o_dense), 0.99)

        # Tight _has_intra_quest bound: q_len = bkv_sz + tl = 1536 has last_qg_off=1024,
        # so last_qg_off - tl = 512 < bkv_sz -> must NOT pre-write or go sparse (0-ULP vs dense).
        t_tight = bkv_sz + 512
        q_tight = jnp.asarray(rng.normal(0.0, 0.15, (t_tight, 512)), jnp.bfloat16)
        kv_tight = jnp.asarray(rng.normal(0.0, 0.15, (t_tight, 128)), jnp.float8_e4m3fn)
        pg_t_tight = jnp.asarray(np.tile(np.arange(pps, dtype=np.int32) % tot_pgs, n_s))
        ckv_t_tight = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
        dist_t_tight = jnp.array([0, 0, 1], jnp.int32)
        opts_bd4 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od", "tp16_sq", "w9",
        })
        o_t_on, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_tight, copy=True), jnp.array(kv_tight, copy=True), None,
            jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn),
            jnp.array([t_tight, 0, 0, 0], jnp.int32), pg_t_tight,
            jnp.array([0, t_tight, t_tight, t_tight, t_tight], jnp.int32), ckv_t_tight, dist_t_tight,
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_bd4, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _interpret=interp,
            k_summary=jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn),
            _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
            _prefill_topk_in_kernel=True,
        )
        o_t_dn, _, _ = rpa_v3_mod.ragged_paged_attention(
            q_tight, kv_tight, None,
            jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn),
            jnp.array([t_tight, 0, 0, 0], jnp.int32), pg_t_tight,
            jnp.array([0, t_tight, t_tight, t_tight, t_tight], jnp.int32), ckv_t_tight, dist_t_tight,
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_bd4 - {"prefix_fast"}, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _interpret=interp,
            k_summary=jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn),
        )
        self.assertEqual(
            int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o_t_on, jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(o_t_dn, jnp.uint16)))),
            0,
        )

        # Misaligned RMW + heterogeneous mixed batch (seq0 intra-quest, seq1 cached prefix)
        t_rmw0 = 3072
        t_rmw1 = 640
        q_m = jnp.asarray(rng.normal(0.0, 0.15, (t_rmw0 + t_rmw1, 512)), jnp.bfloat16)
        kv_m = jnp.asarray(rng.normal(0.0, 0.15, (t_rmw0 + t_rmw1, 128)), jnp.float8_e4m3fn)
        kvc_m = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks_m = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        pg_m = jnp.asarray(np.concatenate([np.arange(pps, dtype=np.int32) % 10, 10 + (np.arange(pps, dtype=np.int32) % 10), np.zeros((2 * pps,), dtype=np.int32)]))
        ckv_m = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
        # Seed seq 1 first (1920 tokens -> misaligned RMW tail in page 3), then mixed intra + RMW step
        kv_s1 = jnp.asarray(rng.normal(0.0, 0.15, (1920, 128)), jnp.float8_e4m3fn)
        kvc_m1, ks_m1 = rpa_v3_mod.write_kv_only_rpa_v3(
            kv_s1,
            kvc_m,
            jnp.array([1920, 0, 0, 0], jnp.int32),
            jnp.tile(pg_m[pps : 2 * pps], n_s),
            jnp.array([0, 1920, 1920, 1920, 1920], jnp.int32),
            ckv_m,
            jnp.array([0, 0, 1], jnp.int32),
            interpret=True,
            kv_pack_bd4=True,
            k_summary=ks_m,
            k_summary_mirror_64=True,
        )
        o_mix, kvc_mix, ks_mix = rpa_v3_mod.ragged_paged_attention(
            q_m, kv_m, None, kvc_m1,
            jnp.array([t_rmw0, 1920 + t_rmw1, 0, 0], jnp.int32), pg_m,
            jnp.array([0, t_rmw0, t_rmw0 + t_rmw1, t_rmw0 + t_rmw1, t_rmw0 + t_rmw1], jnp.int32), ckv_m,
            jnp.array([0, 0, 2], jnp.int32),
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_bd4, _fused_out_pack=1,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp, k_summary=ks_m1,
            _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=512, _prefill_topk_global_k=4,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz,
            _prefill_topk_in_kernel=True,
        )
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_mix, np.float32)))))
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(ks_mix[np.r_[0:6, 10:15]].astype(jnp.float32))))))

        # TPU7x AOT verification: default-OFF emits 0 write_kv_only; True emits write_kv_only <= 3266 KB
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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

        specs_aot = [
            jax.ShapeDtypeStruct((8192, 512), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((8192, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((2048, page_size // 4, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
        ]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for intra_flag in (False, True):
                cap_pcs.clear()
                jax.clear_caches()
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _fl=intra_flag: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=opts_bd4, _fused_out_pack=1, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=False, _kv_pack_bd4=True, k_summary=ks_,
                            _prefill_topk_quest=True, _prefill_topk_quest_intra=_fl,
                            _prefill_topk_slices=8, _prefill_topk_sink_slices=2,
                            _prefill_topk_tail_local=3072, _prefill_topk_global_k=24,
                            _prefill_topk_qstride=16, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=64, _prefill_topk_k1_bq=4096,
                            _prefill_topk_kpool=4, _prefill_topk_in_kernel=True,
                        )
                    ).lower(*specs_aot)
                wr_cnt = sum(1 for kn, _, _ in cap_pcs if "RPA_write_kv_only_" in kn)
                self.assertEqual(wr_cnt, 1 if intra_flag else 0)
            for kname, pc_call, pc_args in cap_pcs:
                comp = jax.jit(pc_call).lower(*pc_args).compile()
                imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                print(f"[W25_IMEM] {kname}: {imem_kb:.1f} KB", flush=True)
                self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w26_quest_q1_q2_s1_0ulp_and_aot(self):
        """w26: Quest Q1 (2-buf q_stage_vmem), Q2 (lead_q==0 skip roll), S1 (skip_pg_2d) + AOT IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2626)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        def _cos(a, b):
            af = np.asarray(a, np.float32).reshape(-1)
            bf = np.asarray(b, np.float32).reshape(-1)
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        opts_bd4 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od", "tp16_sq", "w9",
        })
        opts_d2 = opts_bd4 - {"tp16_sq", "w9"}

        # 1) Q1 (n_st >= 2 async double-buffer) + Q2 (lead_q == 0 vs lead_q == 13):
        # Compare seq1 run solo (lead_q=0) vs after seq0 of 525 tokens (lead_q=13).
        page_size = 512
        bkv_sz = 512
        bq_sz = 512
        pps = 6
        tot_pgs = 16
        n_s = 4
        t0_pad = 525
        t1 = 1024
        q_solo = jnp.asarray(rng.normal(0.0, 0.15, (t1, 512)), jnp.bfloat16)
        kv_solo = jnp.asarray(rng.normal(0.0, 0.15, (t1, 128)), jnp.float8_e4m3fn)
        kv_pre0 = jnp.asarray(rng.normal(0.0, 0.15, (1536, 128)), jnp.float8_e4m3fn)
        kv_pre1 = jnp.asarray(rng.normal(0.0, 0.15, (1536, 128)), jnp.float8_e4m3fn)

        kvc_init = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks_init = jnp.full((tot_pgs, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        pg_seed = jnp.asarray(np.concatenate([np.arange(pps, dtype=np.int32), 6 + np.arange(pps, dtype=np.int32), np.zeros((2 * pps,), dtype=np.int32)]))
        ckv_all = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)

        kvc_seeded, ks_seeded = rpa_v3_mod.write_kv_only_rpa_v3(
            jnp.concatenate([kv_pre0, kv_pre1], axis=0),
            kvc_init,
            jnp.array([1536, 1536, 0, 0], jnp.int32),
            pg_seed,
            jnp.array([0, 1536, 3072, 3072, 3072], jnp.int32),
            ckv_all,
            jnp.array([0, 0, 2], jnp.int32),
            interpret=True,
            kv_pack_bd4=True,
            k_summary=ks_init,
            k_summary_mirror_64=True,
        )

        pg_solo = jnp.asarray(np.tile(6 + np.arange(pps, dtype=np.int32), n_s))
        o_solo, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_solo, copy=True), jnp.array(kv_solo, copy=True), None,
            jnp.array(kvc_seeded, copy=True),
            jnp.array([1536 + t1, 0, 0, 0], jnp.int32), pg_solo,
            jnp.array([0, t1, t1, t1, t1], jnp.int32), ckv_all,
            jnp.array([0, 0, 1], jnp.int32),
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_bd4, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _interpret=interp, k_summary=jnp.array(ks_seeded, copy=True),
            _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=256, _prefill_topk_global_k=2,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz, _prefill_topk_in_kernel=True,
        )

        q_p0 = jnp.asarray(rng.normal(0.0, 0.15, (t0_pad, 512)), jnp.bfloat16)
        kv_p0 = jnp.asarray(rng.normal(0.0, 0.15, (t0_pad, 128)), jnp.float8_e4m3fn)
        pad_tail = (-(t0_pad + t1)) % 32
        o_pair, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.concatenate([q_p0, q_solo, jnp.zeros((pad_tail, 512), jnp.bfloat16)], axis=0),
            jnp.concatenate([kv_p0, kv_solo, jnp.zeros((pad_tail, 128), jnp.float8_e4m3fn)], axis=0),
            None, jnp.array(kvc_seeded, copy=True),
            jnp.array([1536 + t0_pad, 1536 + t1, 0, 0], jnp.int32), pg_seed,
            jnp.array([0, t0_pad, t0_pad + t1, t0_pad + t1, t0_pad + t1], jnp.int32), ckv_all,
            jnp.array([0, 0, 2], jnp.int32),
            None, None, sm_scale=0.125, m_block_sizes=(bq_sz, bkv_sz, 256, 512),
            _prefill_opts=opts_bd4, _fused_out_pack=1, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _interpret=interp, k_summary=jnp.array(ks_seeded, copy=True),
            _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=256, _prefill_topk_global_k=2,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=bq_sz, _prefill_topk_in_kernel=True,
        )
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_pair[: t0_pad + t1], np.float32)))))
        self.assertEqual(
            int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o_pair[t0_pad : t0_pad + t1], jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(o_solo, jnp.uint16)))),
            0,
        )

        # 2) S1 (skip_pg_2d > 0 on bkv == wr_lim_f): gap=4096, bkv_sz=2048, page_size=512, tl=512 -> skip_pg_2d=3.
        pps_s1 = 10
        tot_pgs_s1 = 12
        kv_pre_s1 = jnp.asarray(rng.normal(0.0, 0.15, (4096, 128)), jnp.float8_e4m3fn)
        q_s1 = jnp.asarray(rng.normal(0.0, 0.15, (1024, 512)), jnp.bfloat16)
        kv_s1 = jnp.asarray(rng.normal(0.0, 0.15, (1024, 128)), jnp.float8_e4m3fn)
        kvc_s1_0 = jnp.full((tot_pgs_s1, 512 // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks_s1_0 = jnp.full((tot_pgs_s1, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        pg_s1 = jnp.asarray(np.tile(np.arange(pps_s1, dtype=np.int32), n_s))
        ckv_s1 = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps_s1 * 512)
        kvc_s1_1, ks_s1_1 = rpa_v3_mod.write_kv_only_rpa_v3(
            kv_pre_s1, kvc_s1_0, jnp.array([4096, 0, 0, 0], jnp.int32), pg_s1,
            jnp.array([0, 4096, 4096, 4096, 4096], jnp.int32), ckv_s1,
            jnp.array([0, 0, 1], jnp.int32), interpret=True, kv_pack_bd4=True,
            k_summary=ks_s1_0, k_summary_mirror_64=True,
        )
        o_s1, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_s1, copy=True), jnp.array(kv_s1, copy=True), None,
            jnp.array(kvc_s1_1, copy=True),
            jnp.array([5120, 0, 0, 0], jnp.int32), pg_s1,
            jnp.array([0, 1024, 1024, 1024, 1024], jnp.int32), ckv_s1,
            jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
            m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=jnp.array(ks_s1_1, copy=True),
            _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
            _prefill_topk_tail_local=512, _prefill_topk_global_k=2,
            _prefill_topk_qstride=16, _prefill_topk_k1_bq=512, _prefill_topk_in_kernel=True,
        )
        o_s1_dense, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_s1, copy=True), jnp.array(kv_s1, copy=True), None,
            jnp.array(kvc_s1_1, copy=True),
            jnp.array([5120, 0, 0, 0], jnp.int32), pg_s1,
            jnp.array([0, 1024, 1024, 1024, 1024], jnp.int32), ckv_s1,
            jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
            m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_bd4 - {"prefix_fast"},
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=jnp.array(ks_s1_1, copy=True),
        )
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_s1, np.float32)))))
        self.assertGreater(_cos(o_s1, o_s1_dense), 0.99)

        # 3) TPU7x AOT IMEM <= 3266 KB on both TP=8 dense2 (975e) and TP=16 BD4 (9dd6).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, bd4, opts_a, gk, tl, q_dt in (
                ("tp8_d2_gk16", 2, False, opts_d2, 16, 1024, jnp.bfloat16),
                ("tp16_bd4_gk32", 1, True, opts_bd4, 32, 3072, jnp.float8_e4m3fn),
            ):
                cap_pcs.clear()
                jax.clear_caches()
                phys_ps = 512 // (4 if bd4 else 2)
                specs_aot = [
                    jax.ShapeDtypeStruct((8192, 512 * sq_h), q_dt, sharding=sh),
                    jax.ShapeDtypeStruct((8192, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _sq=sq_h, _bd4=bd4, _o=opts_a, _gk=gk, _tl=tl: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=_o, _fused_out_pack=_sq, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=not _bd4, _kv_pack_bd4=_bd4, k_summary=ks_,
                            _prefill_topk_quest=True, _prefill_topk_slices=8,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=_tl,
                            _prefill_topk_global_k=_gk, _prefill_topk_qstride=16 if _sq == 2 else 32,
                            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=64,
                            _prefill_topk_k1_bq=4096, _prefill_topk_kpool=8 if _sq == 2 else 1,
                            _prefill_topk_in_kernel=True,
                        )
                    ).lower(*specs_aot)
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W26_IMEM:{tag}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w27_quest_argmax_defer_parity_and_aot(self):
        """w27: Quest in-kernel argmax + deferred p16 pack across n_sub in (4, 1) and TPU7x AOT."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2727)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        def _cos(a, b):
            af = np.asarray(a, np.float32).reshape(-1)
            bf = np.asarray(b, np.float32).reshape(-1)
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        opts_bd4 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od", "tp16_sq", "w9",
        })
        opts_d2 = opts_bd4 - {"tp16_sq", "w9"}
        n_s = 4

        # Interpret race & parity check on n_sub=4 and n_sub=1 (both call ptk_quest_n{n_sub}).
        for n_sub in (4, 1):
            with self.subTest(n_sub=n_sub):
                page_size = 512
                pps = 6
                tot_pgs = 8
                kv_pre = jnp.asarray(rng.normal(0.0, 0.15, (1536, 128)), jnp.float8_e4m3fn)
                q_t = jnp.asarray(rng.normal(0.0, 0.15, (512, 512)), jnp.bfloat16)
                kv_t = jnp.asarray(rng.normal(0.0, 0.15, (512, 128)), jnp.float8_e4m3fn)
                kvc_0 = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
                ks_0 = jnp.full((tot_pgs, n_sub, 256), np.nan, dtype=jnp.float8_e4m3fn)
                pg_t = jnp.asarray(np.tile(np.arange(pps, dtype=np.int32), n_s))
                ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
                kvc_s, ks_s = rpa_v3_mod.write_kv_only_rpa_v3(
                    kv_pre, kvc_0, jnp.array([1536, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 1536, 1536, 1536, 1536], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), interpret=True, kv_pack_bd4=True,
                    k_summary=ks_0, k_summary_mirror_64=True,
                )
                o_q, _, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_t, copy=True), jnp.array(kv_t, copy=True), None,
                    jnp.array(kvc_s, copy=True), jnp.array([2048, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 512, 512, 512, 512], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
                    m_block_sizes=(512, 512, 256, 512), _prefill_opts=opts_bd4,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp, k_summary=jnp.array(ks_s, copy=True),
                    _prefill_topk_quest=True, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
                    _prefill_topk_tail_local=256, _prefill_topk_global_k=2 if n_sub == 4 else 4,
                    _prefill_topk_qstride=16, _prefill_topk_k1_bq=512, _prefill_topk_in_kernel=True,
                )
                o_d, _, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_t, copy=True), jnp.array(kv_t, copy=True), None,
                    jnp.array(kvc_s, copy=True), jnp.array([2048, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 512, 512, 512, 512], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
                    m_block_sizes=(512, 512, 256, 512), _prefill_opts=opts_bd4 - {"prefix_fast"},
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp, k_summary=jnp.array(ks_s, copy=True),
                )
                self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_q, np.float32)))))
                self.assertGreater(_cos(o_q, o_d), 0.99)

        # TPU7x AOT verification (exercises non-interpret _pick_one_n4 and _pick_one_n1 paths).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, bd4, opts_a, gk, tl, q_dt, n_sub in (
                ("tp16_bd4_n4_gk32", 1, True, opts_bd4, 32, 3072, jnp.float8_e4m3fn, 4),
                ("tp16_bd4_n1_gk32", 1, True, opts_bd4, 32, 3072, jnp.float8_e4m3fn, 1),
                ("tp8_d2_n4_gk16", 2, False, opts_d2, 16, 1024, jnp.bfloat16, 4),
            ):
                cap_pcs.clear()
                jax.clear_caches()
                phys_ps = 512 // (4 if bd4 else 2)
                specs_aot = [
                    jax.ShapeDtypeStruct((8192, 512 * sq_h), q_dt, sharding=sh),
                    jax.ShapeDtypeStruct((8192, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, n_sub, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _sq=sq_h, _bd4=bd4, _o=opts_a, _gk=gk, _tl=tl: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=_o, _fused_out_pack=_sq, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=not _bd4, _kv_pack_bd4=_bd4, k_summary=ks_,
                            _prefill_topk_quest=True, _prefill_topk_slices=8,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=_tl,
                            _prefill_topk_global_k=_gk, _prefill_topk_qstride=16 if _sq == 2 else 32,
                            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=64,
                            _prefill_topk_k1_bq=4096, _prefill_topk_kpool=8 if _sq == 2 else 1,
                            _prefill_topk_in_kernel=True,
                        )
                    ).lower(*specs_aot)
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W27_IMEM:{tag}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w28_kpool_argmax_fori_parity_and_aot(self):
        """w28: _prefix_score_kernel _pack_topk_1pass jnp.argmax + lax.fori_loop parity and TPU7x AOT."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(2828)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        def _cos(a, b):
            af = np.asarray(a, np.float32).reshape(-1)
            bf = np.asarray(b, np.float32).reshape(-1)
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        opts_d2 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
        })
        opts_bd4 = opts_d2 | {"tp16_sq", "w9"}
        n_s = 4

        # Interpret race & parity check on both topk_global_k=8 (cand > 0) and global_k=0 (slices=4).
        for gk_val in (8, 0):
            with self.subTest(global_k=gk_val):
                page_size = 512
                pps = 12
                tot_pgs = 12
                kv_pre = jnp.asarray(rng.normal(0.0, 0.15, (4096, 128)), jnp.float8_e4m3fn)
                q_t = jnp.asarray(rng.normal(0.0, 0.15, (512, 512)), jnp.bfloat16)
                kv_t = jnp.asarray(rng.normal(0.0, 0.15, (512, 128)), jnp.float8_e4m3fn)
                kvc_0 = jnp.full((tot_pgs, page_size // 4, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
                pg_t = jnp.asarray(np.tile(np.arange(pps, dtype=np.int32), n_s))
                ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * page_size)
                kvc_s = rpa_v3_mod.write_kv_only_rpa_v3(
                    kv_pre, kvc_0, jnp.array([4096, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 4096, 4096, 4096, 4096], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), interpret=True, kv_pack_bd4=True,
                )
                o_k, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_t, copy=True), jnp.array(kv_t, copy=True), None,
                    jnp.array(kvc_s, copy=True), jnp.array([4608, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 512, 512, 512, 512], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
                    m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_bd4,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp, _prefill_topk_slices=4, _prefill_topk_sink_slices=1,
                    _prefill_topk_tail_local=512, _prefill_topk_global_k=gk_val,
                    _prefill_topk_qstride=16, _prefill_topk_k_pair=4,
                    _prefill_topk_kpool=4, _prefill_topk_k1_bq=512, _prefill_topk_in_kernel=True,
                )
                o_d, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_t, copy=True), jnp.array(kv_t, copy=True), None,
                    jnp.array(kvc_s, copy=True), jnp.array([4608, 0, 0, 0], jnp.int32), pg_t,
                    jnp.array([0, 512, 512, 512, 512], jnp.int32), ckv_t,
                    jnp.array([0, 0, 1], jnp.int32), None, None, sm_scale=0.125,
                    m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_bd4 - {"prefix_fast"},
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_dense2=False, _kv_pack_bd4=True,
                    _interpret=interp,
                )
                self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_k, np.float32)))))
                self.assertGreater(_cos(o_k, o_d), 0.99)

        # TPU7x AOT verification for TP=8 D2 and TP=16 BD4 kpool4 (ptk_score + RPAm <= 3266 KB).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, bd4, opts_a, kp, k1_bq in (
                ("tp8_d2_kp32_gk32", 2, False, opts_d2, 32, 24576),
                ("tp16_bd4_kp16_gk32", 1, True, opts_bd4, 16, 49152),
            ):
                cap_pcs.clear()
                jax.clear_caches()
                phys_ps = 512 // (4 if bd4 else 2)
                specs_aot = [
                    jax.ShapeDtypeStruct((65536, 512 * sq_h), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((65536, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, _sq=sq_h, _bd4=bd4, _o=opts_a, _kp=kp, _kb=k1_bq: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=_o, _fused_out_pack=_sq, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=not _bd4, _kv_pack_bd4=_bd4,
                            _prefill_topk_slices=8, _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=_kp, _prefill_topk_k1_bq=_kb,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=8192,
                            _prefill_topk_kpool=4, _prefill_topk_global_k=32,
                            _prefill_topk_quest=False,
                        )
                    ).lower(*specs_aot)
                for kname, pc_call, pc_args in cap_pcs:
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W28_IMEM:{tag}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w29_auto_xover_kpool4_quest_parity_and_aot(self):
        """w29: runtime gap<bkv_sz kpool4 fallback + gap>=bkv_sz quest_intra auto-crossover."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod
        from sglang_tpu.envs import envs

        rng = np.random.default_rng(2929)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        def _cos(a, b):
            af = np.asarray(a, np.float32).reshape(-1)
            bf = np.asarray(b, np.float32).reshape(-1)
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        opts_d2 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
        })
        opts_bd4 = opts_d2 | {"tp16_sq", "w9"}

        # 1. Verify wrapper sets _prefill_topk_kpool=4 at 64K when TOPK_QUEST_INTRA=1.
        cap_w = {}

        def _fake_rpa_w(*args, **kwargs):
            cap_w.update(kwargs)
            return args[0], args[3]

        with (
            envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.override("m0_ring_fuse"),
            envs.SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS.override("w9,lc_prefill,sb_od"),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.override(8),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE.override(32),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST.override(True),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.override(True),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA.override(True),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES.override(2),
            envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K.override(32),
        ):
            wrap_mod._invoke_v3_kernel(
                _fake_rpa_w,
                queries=jnp.zeros((1024, 512), jnp.bfloat16),
                keys=jnp.zeros((1024, 128), jnp.float8_e4m3fn),
                values=None,
                kv_cache_fused=jnp.zeros((256, 128, 1, 4, 128), jnp.float8_e4m3fn),
                kv_lens=jnp.array([65536], jnp.int32),
                page_indices=jnp.zeros((256,), jnp.int32),
                cu_q_lens=jnp.array([0, 1024], jnp.int32),
                cu_kv_lens=jnp.array([0, 65536], jnp.int32),
                distribution=jnp.array([0, 0, 1], jnp.int32),
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=None,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
                prepared_inputs=True,
                skip_decode=True,
                a3_out_layout=True,
                kv_pack_dense2=False,
                kv_pack_bd4=True,
            )
            self.assertEqual(cap_w.get("_prefill_topk_kpool"), 4)
            self.assertTrue(cap_w.get("_prefill_topk_quest_intra", False))

        # 2. Streaming Interpret race + 0-ULP parity on p0 (kpool4 fallback) + 2-chunk continuity.
        ql, bkv, tl, pps, n_s = 4096, 1024, 512, 72, 4
        q_p0 = jnp.asarray(rng.normal(0.0, 0.2, (ql, 512)), jnp.bfloat16)
        kv_p0 = jnp.asarray(rng.normal(0.0, 0.2, (ql, 128)), jnp.float8_e4m3fn)
        kvc0 = jnp.full((pps, 128, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
        ks0 = jnp.full((pps, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
        pg_t = jnp.tile(jnp.arange(pps, dtype=jnp.int32), n_s)
        ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * 512)
        dist_t = jnp.array([0, 0, 1], jnp.int32)

        o_k4, kvc_k4, ks_k4 = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_p0, copy=True), jnp.array(kv_p0, copy=True), None, jnp.array(kvc0, copy=True),
            jnp.array([ql, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, ql, ql, ql, ql], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
            _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
            _prefill_topk_global_k=4, _prefill_topk_quest=False, k_summary=jnp.array(ks0, copy=True),
        )
        o_au, kvc_au, ks_au = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_p0, copy=True), jnp.array(kv_p0, copy=True), None, jnp.array(kvc0, copy=True),
            jnp.array([ql, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, ql, ql, ql, ql], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
            _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
            _prefill_topk_global_k=4, _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            k_summary=jnp.array(ks0, copy=True),
        )
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o_au, jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(o_k4, jnp.uint16)))), 0)
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc_au[:8], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc_k4[:8], jnp.uint8)))), 0)
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(ks_au[:8], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(ks_k4[:8], jnp.uint8)))), 0)

        # 2-chunk continuity: Chunk 0 (p0 -> kpool4) feeds Chunk 1 (gap=2048 >= bkv -> quest_intra).
        q_c0_np = rng.normal(0.0, 0.2, (2048, 512))
        kv_c0_np = rng.normal(0.0, 0.2, (2048, 128))
        # Plant strong needle in Chunk 0 [0:128] so Chunk 1 Quest selects the same tokens as dense.
        kv_c0_np[:128, :64] = 2.0
        kv_c0_np[:128, 64:] = 1.0
        q_c1_np = rng.normal(0.0, 0.2, (2048, 512))
        q_c1_np[:, :] = 1.5
        q_c0 = jnp.asarray(q_c0_np, jnp.bfloat16)
        kv_c0 = jnp.asarray(kv_c0_np, jnp.float8_e4m3fn)
        q_c1 = jnp.asarray(q_c1_np, jnp.bfloat16)
        kv_c1 = jnp.asarray(rng.normal(0.0, 0.2, (2048, 128)), jnp.float8_e4m3fn)
        _, kvc_m, ks_m = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_c0, copy=True), jnp.array(kv_c0, copy=True), None, jnp.array(kvc0, copy=True),
            jnp.array([2048, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, 2048, 2048, 2048, 2048], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
            _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
            _prefill_topk_global_k=4, _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            k_summary=jnp.array(ks0, copy=True),
        )
        kvc_wkv, ks_wkv = rpa_v3_mod.write_kv_only_rpa_v3(
            jnp.array(kv_c0, copy=True), jnp.array(kvc0, copy=True),
            jnp.array([2048, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, 2048, 2048, 2048, 2048], jnp.int32), ckv_t, dist_t,
            interpret=interp, kv_pack_dense2=False, kv_pack_bd4=True,
            k_summary=jnp.array(ks0, copy=True), k_summary_mirror_64=True,
        )
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(kvc_m[:4], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(kvc_wkv[:4], jnp.uint8)))), 0)
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(ks_m[:4], jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(ks_wkv[:4], jnp.uint8)))), 0)
        o_c1, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_c1, copy=True), jnp.array(kv_c1, copy=True), None, jnp.array(kvc_m, copy=True),
            jnp.array([4096, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, 2048, 2048, 2048, 2048], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
            _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
            _prefill_topk_global_k=4, _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            k_summary=jnp.array(ks_m, copy=True),
        )
        o_c1_wkv, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_c1, copy=True), jnp.array(kv_c1, copy=True), None, jnp.array(kvc_wkv, copy=True),
            jnp.array([4096, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, 2048, 2048, 2048, 2048], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4,
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
            _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
            _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
            _prefill_topk_global_k=4, _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
            k_summary=jnp.array(ks_wkv, copy=True),
        )
        o_c1_d, _, _ = rpa_v3_mod.ragged_paged_attention(
            jnp.array(q_c1, copy=True), jnp.array(kv_c1, copy=True), None, jnp.array(kvc_m, copy=True),
            jnp.array([4096, 0, 0, 0], jnp.int32), pg_t,
            jnp.array([0, 2048, 2048, 2048, 2048], jnp.int32), ckv_t, dist_t, None, None,
            sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_bd4 - {"prefix_fast"},
            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
            k_summary=jnp.array(ks_m, copy=True),
        )
        self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_c1, np.float32)))))
        self.assertEqual(int(np.sum(np.asarray(jax.lax.bitcast_convert_type(o_c1, jnp.uint16)) != np.asarray(jax.lax.bitcast_convert_type(o_c1_wkv, jnp.uint16)))), 0)
        self.assertGreater(_cos(o_c1, o_c1_d), 0.99)

        # 3. TPU7x AOT verification for auto-crossover (TP=8 D2 & TP=16 BD4).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, bd4, opts_a, kp, k1_bq in (
                ("tp8_d2_auto", 2, False, opts_d2, 32, 24576),
                ("tp16_bd4_auto", 1, True, opts_bd4, 16, 49152),
            ):
                cap_pcs.clear()
                jax.clear_caches()
                phys_ps = 512 // (4 if bd4 else 2)
                specs_aot = [
                    jax.ShapeDtypeStruct((65536, 512 * sq_h), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((65536, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _sq=sq_h, _bd4=bd4, _o=opts_a, _kp=kp, _kb=k1_bq: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=_o, _fused_out_pack=_sq, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=not _bd4, _kv_pack_bd4=_bd4,
                            _prefill_topk_slices=8, _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=_kp, _prefill_topk_k1_bq=_kb,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=8192,
                            _prefill_topk_kpool=4, _prefill_topk_global_k=32,
                            _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                            k_summary=ks_,
                        )
                    ).lower(*specs_aot)
                seen_k = set()
                for kname, pc_call, pc_args in cap_pcs:
                    if kname in seen_k:
                        continue
                    seen_k.add(kname)
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W29_IMEM:{tag}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, 3266.0)
        jax.clear_caches()

    def test_w70_write_kv_only_fast_and_tp8_bkv8k_p0(self):
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(7070)
        interp_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )

        # 1. Interpret race + bit-exact parity for write_kv_only_rpa_v3 across
        # (bd4 x compact_2d x n_sub x k_summary=None x unaligned prefix gap/tail).
        ps = 512
        for bd4 in (False, True):
            pack_t = 4 if bd4 else 2
            phys_r = ps // pack_t
            h_cols = 128 if bd4 else 256
            kv_lens_np = np.array([130 + 700, 512 + 1234, 1536], dtype=np.int32)
            q_lens_np = np.array([700, 1234, 1536], dtype=np.int32)
            pps = 8
            n_s = 3
            pg_idx = jnp.arange(n_s * pps, dtype=np.int32)
            cu_q = jnp.array([0, 700, 1934, 3470], dtype=np.int32)
            cu_kv = jnp.arange(n_s + 1, dtype=np.int32) * (pps * ps)
            dist = jnp.array([0, 0, n_s], dtype=jnp.int32)
            tot_q = 3470

            for compact_2d in (True, False):
                for n_sub in (1, 4):
                    if compact_2d:
                        kv_in = jnp.asarray(
                            rng.normal(0.0, 0.2, (tot_q, h_cols)),
                            dtype=jnp.float8_e4m3fn,
                        )
                    else:
                        kv_in = jnp.asarray(
                            rng.normal(0.0, 0.2, (tot_q, 1, 4, 128)),
                            dtype=jnp.float8_e4m3fn,
                        )
                    kvc0_np = rng.normal(
                        0.0, 0.1, (n_s * pps, phys_r, 1, 4, 128)
                    ).astype(np.float32)
                    kvc0 = jnp.asarray(kvc0_np, dtype=jnp.float8_e4m3fn)
                    ks0 = jnp.zeros((n_s * pps, n_sub, 256), dtype=jnp.float8_e4m3fn)
                    kvc_out, ks_out = rpa_v3_mod.write_kv_only_rpa_v3(
                        kv_in,
                        jnp.array(kvc0, copy=True),
                        jnp.asarray(kv_lens_np),
                        pg_idx,
                        cu_q,
                        cu_kv,
                        dist,
                        interpret=interp_wait,
                        kv_pack_dense2=not bd4,
                        kv_pack_bd4=bd4,
                        k_summary=ks0,
                        k_summary_mirror_64=bd4,
                    )
                    # Build exact scalar reference directly from unpacked fp8 KV bytes.
                    if compact_2d:
                        kv_u8_raw = np.asarray(
                            jax.lax.bitcast_convert_type(kv_in, jnp.uint8)
                        )
                        k_dim = 64 if bd4 else 128
                        k_u8 = kv_u8_raw[:, :k_dim]
                        v_u8 = kv_u8_raw[:, k_dim:]
                    else:
                        kv_u8_raw = np.asarray(
                            jax.lax.bitcast_convert_type(kv_in.reshape(tot_q, 4, 128), jnp.uint8)
                        )
                        k_dim = 64 if bd4 else 128
                        k_u8 = kv_u8_raw[:, 0, :k_dim]
                        v_u8 = kv_u8_raw[:, 1, :k_dim]
                    kvc_ref_u8 = np.array(
                        jax.lax.bitcast_convert_type(kvc0, jnp.uint8)
                    ).reshape(n_s * pps, phys_r, 4, 128)
                    for s_i in range(n_s):
                        ql_s = int(q_lens_np[s_i])
                        kvl_s = int(kv_lens_np[s_i])
                        gap_s = kvl_s - ql_s
                        qs_s = int(cu_q[s_i])
                        pbase_s = int(cu_kv[s_i]) // ps
                        for t_s in range(ql_s):
                            pos = gap_s + t_s
                            pg = pbase_s + pos // ps
                            in_p = pos % ps
                            if bd4:
                                pr = in_p // 4
                                s_slot = in_p % 4
                                k_slot = 0 if s_slot < 2 else 2
                                v_slot = 1 if s_slot < 2 else 3
                                col_sl = slice(0, 64) if (s_slot % 2 == 0) else slice(64, 128)
                                kvc_ref_u8[pg, pr, k_slot, col_sl] = k_u8[qs_s + t_s, :]
                                kvc_ref_u8[pg, pr, v_slot, col_sl] = v_u8[qs_s + t_s, :]
                            else:
                                pr = in_p // 2
                                s_slot = in_p % 2
                                kvc_ref_u8[pg, pr, s_slot * 2, :] = k_u8[qs_s + t_s, :]
                                kvc_ref_u8[pg, pr, s_slot * 2 + 1, :] = v_u8[qs_s + t_s, :]
                        # Zero unused sub-row lanes on the final written physical row (trailing rows remain untouched).
                        end_pos = kvl_s % ps
                        if end_pos > 0:
                            end_pg = pbase_s + kvl_s // ps
                            end_z = ((end_pos + pack_t - 1) // pack_t) * pack_t
                            for t_z in range(end_pos, end_z):
                                if bd4:
                                    pr = t_z // 4
                                    s_slot = t_z % 4
                                    k_slot = 0 if s_slot < 2 else 2
                                    v_slot = 1 if s_slot < 2 else 3
                                    col_sl = slice(0, 64) if (s_slot % 2 == 0) else slice(64, 128)
                                    kvc_ref_u8[end_pg, pr, k_slot, col_sl] = 0
                                    kvc_ref_u8[end_pg, pr, v_slot, col_sl] = 0
                                else:
                                    pr = t_z // 2
                                    s_slot = t_z % 2
                                    kvc_ref_u8[end_pg, pr, s_slot * 2, :] = 0
                                    kvc_ref_u8[end_pg, pr, s_slot * 2 + 1, :] = 0
                    kvc_got_u8 = np.asarray(
                        jax.lax.bitcast_convert_type(kvc_out, jnp.uint8)
                    ).reshape(n_s * pps, phys_r, 4, 128)
                    self.assertEqual(int(np.sum(kvc_got_u8 != kvc_ref_u8)), 0)
                    ks_f32 = np.asarray(ks_out, np.float32)
                    self.assertTrue(bool(np.all(np.isfinite(ks_f32))))
                    # Exact k_summary check on seq 2 full pages (off_lo=0, off_hi=512).
                    sub_tok = ps // n_sub
                    for pg, pos_lo in ((2 * pps, 0), (2 * pps + 1, ps), (2 * pps + 2, 2 * ps)):
                        src_lo = int(cu_q[2]) + pos_lo
                        blk = jnp.asarray(k_u8[src_lo : src_lo + ps, :k_dim])
                        k_bf16_ref = (
                            jax.lax.bitcast_convert_type(blk, jnp.float8_e4m3fn)
                            .astype(jnp.bfloat16)
                            .reshape(n_sub, sub_tok, k_dim)
                        )
                        k_hi_ref = jnp.max(k_bf16_ref, axis=1)
                        k_lo_ref = jnp.min(k_bf16_ref, axis=1)
                        k_fp8_ref_256 = (
                            jnp.concatenate([k_hi_ref, k_hi_ref, k_lo_ref, k_lo_ref], axis=-1)
                            if bd4
                            else jnp.concatenate([k_hi_ref, k_lo_ref], axis=-1)
                        ).astype(jnp.float8_e4m3fn)
                        k_ref_u8_ks = np.asarray(
                            jax.lax.bitcast_convert_type(k_fp8_ref_256, jnp.uint8)
                        )
                        ks_got_u8 = np.asarray(
                            jax.lax.bitcast_convert_type(ks_out[pg], jnp.uint8)
                        )
                        self.assertEqual(int(np.sum(ks_got_u8 != k_ref_u8_ks)), 0)

        # Also check k_summary=None and RpaCase.PREFILL fast write_kv_only_rpa_v3.
        kvc_noks = rpa_v3_mod.write_kv_only_rpa_v3(
            jnp.zeros((512, 128), jnp.float8_e4m3fn),
            jnp.ones((4, 128, 1, 4, 128), jnp.float8_e4m3fn),
            jnp.array([512], jnp.int32),
            jnp.arange(4, dtype=jnp.int32),
            jnp.array([0, 512], jnp.int32),
            jnp.array([0, 4 * ps], jnp.int32),
            jnp.array([0, 1, 1], jnp.int32),
            interpret=interp_wait,
            kv_pack_dense2=False,
            kv_pack_bd4=True,
            k_summary=None,
            case=rpa_v3_mod.RpaCase.PREFILL,
        )
        self.assertTrue(bool(np.all(np.asarray(kvc_noks[0], np.float32) == 0.0)))

        # 2. TPU7x AOT verification for TP=8 D2 p0 (bkv=8192 kpool4_only) vs gap>=16k (bkv=16384 quest_only).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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

        opts_d2 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
        })
        n_s_aot = 8
        specs_d2 = [
            jax.ShapeDtypeStruct((65536, 1024), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((65536, 256), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((2048, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((n_s_aot,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_aot * 544,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((n_s_aot + 1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
        ]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            jax.clear_caches()
            with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                _ = jax.jit(
                    lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_: rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                        _prefill_opts=opts_d2, _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True, _kv_pack_bd4=False,
                        _prefill_topk_slices=8, _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=32, _prefill_topk_k1_bq=24576,
                        _prefill_topk_sink_slices=2, _prefill_topk_tail_local=8192,
                        _prefill_topk_kpool=4, _prefill_topk_global_k=32,
                        _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                        k_summary=ks_,
                    )
                ).lower(*specs_d2)
            knames = {kn for kn, _, _ in cap_pcs}
            self.assertTrue(any("bkv_8192_512" in kn and kn.endswith("-ptk_score") for kn in knames))
            self.assertTrue(any("bkv_8192_512" in kn and "ptk_" not in kn for kn in knames))
            self.assertFalse(any("bkv_8192_512" in kn and "ptk_quest" in kn for kn in knames))
            self.assertTrue(any("bkv_16384_512" in kn and "-ptk_quest_n4" in kn for kn in knames))
            self.assertTrue(any("bkv_16384_512" in kn and "ptk_" not in kn for kn in knames))
            self.assertFalse(any("bkv_16384_512" in kn and kn.endswith("-ptk_score") for kn in knames))
            seen_k = set()
            for kname, pc_call, pc_args in cap_pcs:
                if kname in seen_k:
                    continue
                seen_k.add(kname)
                comp = jax.jit(pc_call).lower(*pc_args).compile()
                imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                print(f"[W70_IMEM] {kname}: {imem_kb:.1f} KB", flush=True)
                self.assertLessEqual(imem_kb, 3266.0)

            # Negative guard: gk=40 (>32) must stay at 16384 without bkv_8192_512.
            cap_pcs.clear()
            jax.clear_caches()
            with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                _ = jax.jit(
                    lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_: rpa_v3_mod.ragged_paged_attention(
                        q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                        sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                        _prefill_opts=opts_d2, _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True, _kv_pack_bd4=False,
                        _prefill_topk_slices=8, _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=32, _prefill_topk_k1_bq=24576,
                        _prefill_topk_sink_slices=2, _prefill_topk_tail_local=8192,
                        _prefill_topk_kpool=4, _prefill_topk_global_k=40,
                        _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                        k_summary=ks_,
                    )
                ).lower(*specs_d2)
            self.assertFalse(any("bkv_8192_512" in kn for kn, _, _ in cap_pcs))
        jax.clear_caches()

        # 3. Regression test for #16124: 8192 <= gap < 16384 short chunks (max_tail_bkv == 1)
        # must run k1 _ptk_score and pass quest_flags == [2] into bkv_8192_512 Stage-2.
        def _spy_pc(fn, *args, **kwargs):
            kname = str(kwargs.get("name", ""))
            out_shape = kwargs.get("out_shape", ())

            def _make_zeros(spec):
                if isinstance(spec, (list, tuple)):
                    return [_make_zeros(s) for s in spec]
                return jnp.zeros(spec.shape, dtype=spec.dtype)

            def _exec(*ca):
                out = _make_zeros(out_shape)
                if kname.endswith("-ptk_score"):
                    return (
                        [out[0].at[0, 0, 0, 0].set(jnp.int32(0x03020100))]
                        if isinstance(out, list)
                        else out
                    )
                if "ptk_" not in kname and "write_kv_only" not in kname:
                    # Stage-2 scalar_prefetches: [10]=prefix_topk_packed, [11]=quest_flags.
                    out[0] = (
                        out[0]
                        .at[0, 0]
                        .set(ca[11][0].astype(out[0].dtype))
                        .at[0, 1]
                        .set(jnp.any(ca[10] != 0).astype(out[0].dtype))
                    )
                return out

            return _exec

        with (
            patch.object(rpa_v3_mod, "get_tpu_version", return_value=6),
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_spy_pc),
        ):
            q_s = jnp.zeros((8192, 1024), jnp.bfloat16)
            kv_s = jnp.zeros((8192, 256), jnp.float8_e4m3fn)
            kvc_s = jnp.zeros((128, 256, 1, 4, 128), jnp.float8_e4m3fn)
            ks_s = jnp.zeros((128, 4, 256), jnp.float8_e4m3fn)
            pg_s = jnp.arange(128, dtype=jnp.int32)
            cq_s = jnp.array([0, 8192], jnp.int32)
            ckv_s = jnp.array([0, 128 * 512], jnp.int32)
            d_s = jnp.array([0, 0, 1], jnp.int32)
            for ql_c, gap_c, tl_c, exp_qfl, exp_nz in (
                (8192, 8192, 1024, 2, 1),
                (8192, 12288, 8192, 2, 1),
                (8192, 8192, 8192, 2, 1),
                (8192, 0, 8192, 0, 0),
                (8192, 16384, 8192, 0, 0),
            ):
                jax.clear_caches()
                o_s, _, _ = jax.jit(
                    lambda kl_in, _tl=tl_c: rpa_v3_mod.ragged_paged_attention(
                        q_s, kv_s, None, kvc_s, kl_in, pg_s, cq_s, ckv_s, d_s, None, None,
                        sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                        _prefill_opts=opts_d2, _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True, _kv_pack_bd4=False,
                        _prefill_topk_slices=8, _prefill_topk_qstride=32,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=32, _prefill_topk_k1_bq=24576,
                        _prefill_topk_sink_slices=2, _prefill_topk_tail_local=_tl,
                        _prefill_topk_kpool=4, _prefill_topk_global_k=32,
                        _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                        k_summary=ks_s,
                    )
                )(jnp.array([ql_c + gap_c], jnp.int32))
                self.assertEqual(int(np.asarray(o_s[0, 0], np.float32)), exp_qfl)
                self.assertEqual(int(np.asarray(o_s[0, 1], np.float32)), exp_nz)
        jax.clear_caches()

    def test_w30_global_od_bl8_unr_parity_and_aot(self):
        """Verify batched step_b=8 _eval_od_256 + unrolled _stream_global_od parity and TPU7x IMEM."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            detect_races=True,
            uninitialized_memory="nan",
        )

        def _cos(a, b):
            af = np.asarray(a, np.float32).ravel()
            bf = np.asarray(b, np.float32).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        opts_d2 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
        })
        opts_bd4 = opts_d2 | {"tp16_sq", "w9"}
        rng = np.random.default_rng(3030)

        # 1. Interpret race + needle recall parity for sq_kv_heads=1 (BD4) and sq_kv_heads=2 (D2).
        for sq_h, bd4, opts_c in ((1, True, opts_bd4), (2, False, opts_d2)):
            bkv, tl, pps, n_s, gap, ql = 2048, 512, 96, 4, 4096, 1024
            phys_ps = 512 // (4 if bd4 else 2)
            q_np = rng.normal(0.0, 0.2, (ql, 512 * sq_h))
            q_np[:, :] = 1.5
            kvc_np = rng.normal(0.0, 0.2, (pps, phys_ps, 1, 4, 128))
            ks_np = rng.normal(0.0, 0.2, (pps, 4, 256))
            # Plant strong needle at slice 0..1 of page 0.
            kvc_np[0, :32, 0, :, :] = 1.8
            ks_np[0, 0, :] = 1.8
            q_arr = jnp.asarray(q_np, jnp.bfloat16)
            kv_arr = jnp.asarray(rng.normal(0.0, 0.2, (ql, 128 * sq_h)), jnp.float8_e4m3fn)
            kvc0 = jnp.asarray(kvc_np, jnp.float8_e4m3fn)
            ks0 = jnp.asarray(ks_np, jnp.float8_e4m3fn)
            pg_t = jnp.tile(jnp.arange(pps, dtype=jnp.int32), n_s)
            ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * 512)
            dist_t = jnp.array([0, 0, 1], jnp.int32)
            kl_t = jnp.array([gap + ql, 0, 0, 0], jnp.int32)
            cq_t = jnp.array([0, ql, ql, ql, ql], jnp.int32)

            o_q, _, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_arr, copy=True), jnp.array(kv_arr, copy=True), None, jnp.array(kvc0, copy=True),
                kl_t, pg_t, cq_t, ckv_t, dist_t, None, None,
                sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_c,
                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                _kv_pack_dense2=not bd4, _kv_pack_bd4=bd4, _interpret=interp,
                _prefill_topk_slices=4, _prefill_topk_qstride=16, _prefill_topk_in_kernel=True,
                _prefill_topk_gqa_batch=8, _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
                _prefill_topk_sink_slices=1, _prefill_topk_tail_local=tl, _prefill_topk_kpool=4,
                _prefill_topk_global_k=8, _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                k_summary=jnp.array(ks0, copy=True),
            )
            o_d, _, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_arr, copy=True), jnp.array(kv_arr, copy=True), None, jnp.array(kvc0, copy=True),
                kl_t, pg_t, cq_t, ckv_t, dist_t, None, None,
                sm_scale=0.125, m_block_sizes=(512, bkv, 256, 512), _prefill_opts=opts_c - {"prefix_fast"},
                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                _kv_pack_dense2=not bd4, _kv_pack_bd4=bd4, _interpret=interp,
                k_summary=jnp.array(ks0, copy=True),
            )
            self.assertTrue(bool(np.all(np.isfinite(np.asarray(o_q, np.float32)))))
            self.assertGreater(_cos(o_q, o_d), 0.99)

        # 2. TPU7x AOT IMEM guard across TP=8 (<= 3226 KB) and TP=16 (<= 2560 KB) for gk=16, 32.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
            from jax.experimental import topologies
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            topo = topologies.get_topology_desc(topology_name="tpu7x=2x2x1", platform="tpu")
        except Exception:
            return
        sh = jax.sharding.SingleDeviceSharding(topo.devices[:1][0])
        orig_pc = rpa_v3_mod.pl.pallas_call
        cap_pcs = []

        def _cap(fn, *args, **kwargs):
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
            patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, bd4, opts_a, kp, k1_bq, gk, max_imem in (
                ("tp8_d2_gk32", 2, False, opts_d2, 32, 24576, 32, 3266.0),
                ("tp16_bd4_gk32", 1, True, opts_bd4, 16, 49152, 32, 2560.0),
                ("tp16_bd4_gk16", 1, True, opts_bd4, 16, 49152, 16, 2560.0),
            ):
                cap_pcs.clear()
                jax.clear_caches()
                phys_ps = 512 // (4 if bd4 else 2)
                specs_aot = [
                    jax.ShapeDtypeStruct((65536, 512 * sq_h), jnp.bfloat16, sharding=sh),
                    jax.ShapeDtypeStruct((65536, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((2048, phys_ps, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_s,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s * 544,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((n_s + 1,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((2048, 4, 256), jnp.float8_e4m3fn, sharding=sh),
                ]
                with jax.set_mesh(jax.sharding.Mesh(topo.devices[:1], ("x",))):
                    _ = jax.jit(
                        lambda q_, kv_, kvc_, kl_, pg_, cq_, ckv_, d_, ks_, _sq=sq_h, _bd4=bd4, _o=opts_a, _kp=kp, _kb=k1_bq, _gk=gk: rpa_v3_mod.ragged_paged_attention(
                            q_, kv_, None, kvc_, kl_, pg_, cq_, ckv_, d_, None, None,
                            sm_scale=0.125, m_block_sizes=(4096, 16384, 256, 512),
                            _prefill_opts=_o, _fused_out_pack=_sq, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _kv_pack_dense2=not _bd4, _kv_pack_bd4=_bd4,
                            _prefill_topk_slices=8, _prefill_topk_qstride=32,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=_kp, _prefill_topk_k1_bq=_kb,
                            _prefill_topk_sink_slices=2, _prefill_topk_tail_local=8192,
                            _prefill_topk_kpool=4, _prefill_topk_global_k=_gk,
                            _prefill_topk_quest=True, _prefill_topk_quest_intra=True,
                            k_summary=ks_,
                        )
                    ).lower(*specs_aot)
                seen_k = set()
                for kname, pc_call, pc_args in cap_pcs:
                    if kname in seen_k:
                        continue
                    seen_k.add(kname)
                    comp = jax.jit(pc_call).lower(*pc_args).compile()
                    imem_kb = int(comp.memory_analysis().generated_code_size_in_bytes) / 1024.0
                    print(f"[W30_IMEM:{tag}] {kname}: {imem_kb:.1f} KB", flush=True)
                    self.assertLessEqual(imem_kb, max_imem)
        jax.clear_caches()

    def test_w31_quest_partial_qgrp_q_vmem_mask(self):
        """w31: mask q_64_8w by c_ok_ch before amax so partial q_grp tail VMEM never poisons Quest."""
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp_nan = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        interp_zero = pltpu.InterpretParams(detect_races=True, uninitialized_memory="zero")
        opts_d2 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "staged_qo", "gqa8", "fp8_qk", "bf16_pop", "sub8_l",
            "mk128", "la2", "unroll_up", "bkv_full_unroll", "sb_od",
        })
        opts_bd4 = opts_d2 | {"tp16_sq", "w9"}
        rng = np.random.default_rng(3131)

        bkv, bq, qs, tl, pps, n_s = 2048, 2048, 16, 512, 72, 2
        for label, sq_h, bd4, opts_c in (
            ("bd4", 1, True, opts_bd4),
            ("d2", 2, False, opts_d2),
        ):
            phys_ps = 512 // (4 if bd4 else 2)
            kvc0 = jnp.full((pps, phys_ps, 1, 4, 128), np.nan, dtype=jnp.float8_e4m3fn)
            ks0 = jnp.full((pps, 4, 256), np.nan, dtype=jnp.float8_e4m3fn)
            pg_t = jnp.tile(jnp.arange(pps, dtype=jnp.int32), n_s)
            ckv_t = jnp.arange(n_s + 1, dtype=jnp.int32) * (pps * 512)
            dist_t = jnp.array([0, 0, 1], jnp.int32)

            kv_pref_np = rng.normal(0.0, 0.2, (4096, 128 * sq_h))
            kv_pref_np[10 * 128 : 11 * 128, :16] = 4.0
            kvc_wkv, ks_wkv = rpa_v3_mod.write_kv_only_rpa_v3(
                jnp.asarray(kv_pref_np, jnp.float8_e4m3fn),
                jnp.array(kvc0, copy=True),
                jnp.array([4096, 0], jnp.int32),
                pg_t,
                jnp.array([0, 4096, 4096], jnp.int32),
                ckv_t,
                dist_t,
                interpret=interp_nan,
                kv_pack_dense2=not bd4,
                kv_pack_bd4=bd4,
                k_summary=jnp.array(ks0, copy=True),
                k_summary_mirror_64=(sq_h == 1),
            )

            q_part_np = rng.normal(0.0, 0.2, (640, 512 * sq_h))
            for qh in range(8 * sq_h):
                q_part_np[:, qh * 64 : qh * 64 + 16] = 2.0
            q_pad_np = np.zeros((2048, 512 * sq_h), dtype=np.float32)
            q_pad_np[:640] = q_part_np
            kv_c1_np = rng.normal(0.0, 0.2, (2048, 128 * sq_h))

            def _run_case(q_arr_np, q_len_c, interp_c):
                orig_pc = rpa_v3_mod.pl.pallas_call
                cap = {}

                def _cap(fn, *args, **kwargs):
                    kn = str(kwargs.get("name", ""))
                    c = orig_pc(fn, *args, **kwargs)
                    if "ptk_quest_n4" in kn:
                        def _w(*ca):
                            res = c(*ca)
                            jax.debug.callback(
                                lambda a: cap.setdefault("sc", np.asarray(a, np.float32)),
                                res[0],
                            )
                            return res
                        return _w
                    return c

                with patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_cap):
                    o_out, _, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.asarray(q_arr_np, jnp.bfloat16),
                        jnp.asarray(kv_c1_np[:q_len_c], jnp.float8_e4m3fn),
                        None,
                        jnp.array(kvc_wkv, copy=True),
                        jnp.array([4096 + q_len_c, 0], jnp.int32),
                        pg_t,
                        jnp.array([0, q_len_c, q_len_c], jnp.int32),
                        ckv_t,
                        dist_t,
                        None,
                        None,
                        sm_scale=0.125,
                        m_block_sizes=(bq, bkv, 256, 512),
                        _prefill_opts=opts_c,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_dense2=not bd4,
                        _kv_pack_bd4=bd4,
                        _interpret=interp_c,
                        _prefill_topk_slices=4,
                        _prefill_topk_qstride=qs,
                        _prefill_topk_in_kernel=True,
                        _prefill_topk_gqa_batch=8,
                        _prefill_topk_k_pair=16 if bd4 else 32,
                        _prefill_topk_k1_bq=bq,
                        _prefill_topk_sink_slices=1,
                        _prefill_topk_tail_local=tl,
                        _prefill_topk_kpool=4,
                        _prefill_topk_global_k=4,
                        _prefill_topk_quest=True,
                        _prefill_topk_quest_intra=True,
                        k_summary=jnp.array(ks_wkv, copy=True),
                    )
                jax.effects_barrier()
                self.assertIn("sc", cap, f"{label}: ptk_quest_n4 did not run")
                return o_out, cap["sc"]

            o_part_nan, sc_part_nan = _run_case(q_part_np, 640, interp_nan)
            jax.clear_caches()
            o_part_zero, sc_part_zero = _run_case(q_part_np, 640, interp_zero)
            jax.clear_caches()
            o_full_zero, sc_full_zero = _run_case(q_pad_np, 2048, interp_zero)
            jax.clear_caches()
            # Partial q_grp scores must be invariant between uninitialized_memory="nan" vs "zero"
            # and bit-identical to explicitly zero-padded 2048 on valid prefix pages.
            self.assertEqual(
                float(np.max(np.abs(sc_part_nan[0, :sq_h, :7] - sc_part_zero[0, :sq_h, :7]))),
                0.0,
            )
            self.assertEqual(
                float(np.max(np.abs(sc_part_nan[0, :sq_h, :7] - sc_full_zero[0, :sq_h, :7]))),
                0.0,
            )
            self.assertEqual(
                int(np.sum(
                    np.asarray(jax.lax.bitcast_convert_type(o_part_nan[:640], jnp.uint16))
                    != np.asarray(jax.lax.bitcast_convert_type(o_part_zero[:640], jnp.uint16))
                )),
                0,
            )
            # Full group: nan vs zero must also be 0-ULP identical.
            o_full_nan, sc_full_nan = _run_case(q_pad_np, 2048, interp_nan)
            jax.clear_caches()
            self.assertEqual(
                float(np.max(np.abs(sc_full_nan[0, :sq_h, :7] - sc_full_zero[0, :sq_h, :7]))),
                0.0,
            )
            self.assertEqual(
                int(np.sum(
                    np.asarray(jax.lax.bitcast_convert_type(o_full_nan, jnp.uint16))
                    != np.asarray(jax.lax.bitcast_convert_type(o_full_zero, jnp.uint16))
                )),
                0,
            )
            jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
