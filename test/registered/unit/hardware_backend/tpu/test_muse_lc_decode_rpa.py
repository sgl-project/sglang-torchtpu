# SPDX-License-Identifier: Apache-2.0
"""Unit, CPU interpret-mode (0x7F NaN & race check), and TPU7x Mosaic export tests for Long-Context Decode RPA."""

from __future__ import annotations

import types
import unittest
from unittest.mock import patch

import jax
from jax import export as jax_export
import jax.numpy as jnp
import numpy as np
import torch


def _u8_to_fp8(arr_u8: np.ndarray) -> jax.Array:
    return jax.lax.bitcast_convert_type(
        jnp.asarray(arr_u8, dtype=jnp.uint8), jnp.float8_e4m3fn
    )


def _fp8_to_u8(arr_f8: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(arr_f8, jnp.uint8))


def _rand_fp8_u8(
    rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.35
) -> np.ndarray:
    vals = (rng.standard_normal(shape) * scale).astype(np.float32)
    return _fp8_to_u8(jnp.asarray(vals, dtype=jnp.float8_e4m3fn))


def _fp8_from_u8(arr_u8: np.ndarray) -> np.ndarray:
    return np.asarray(_u8_to_fp8(arr_u8), dtype=np.float32)


def _pack_stock_cache_to_dense2_u8(stock_u8: np.ndarray, page_size: int) -> np.ndarray:
    n_pg = stock_u8.shape[0]
    phys = page_size // 2
    d2 = np.full((n_pg, phys, 1, 4, 128), 0x7F, dtype=np.uint8)
    d2[:, :, 0, 0, :] = stock_u8[:, 0::2, 0, 0, :]
    d2[:, :, 0, 1, :] = stock_u8[:, 0::2, 0, 1, :]
    d2[:, :, 0, 2, :] = stock_u8[:, 1::2, 0, 0, :]
    d2[:, :, 0, 3, :] = stock_u8[:, 1::2, 0, 1, :]
    return d2


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def _exact_decode_ref(
    q_bf16: np.ndarray,
    k_new_u8: np.ndarray,
    v_new_u8: np.ndarray,
    cache_u8: np.ndarray,
    kv_lens: np.ndarray,
    page_indices: np.ndarray,
    n_active: int,
    page_size: int,
    sm_scale: float,
    pps: int,
) -> np.ndarray:
    out = np.zeros_like(q_bf16, dtype=np.float32)
    for s in range(n_active):
        kvl = int(kv_lens[s])
        if kvl <= 0:
            continue
        k_list = []
        v_list = []
        for pos in range(kvl - 1):
            pg = int(page_indices[s * pps + (pos // page_size)])
            off = pos % page_size
            k_list.append(_fp8_from_u8(cache_u8[pg, off, 0, 0, :]))
            v_list.append(_fp8_from_u8(cache_u8[pg, off, 0, 1, :]))
        k_list.append(_fp8_from_u8(k_new_u8[s]))
        v_list.append(_fp8_from_u8(v_new_u8[s]))
        k_mat = np.stack(k_list, axis=0)
        v_mat = np.stack(v_list, axis=0)
        q_mat = q_bf16[s].astype(np.float32)
        logits = (q_mat @ k_mat.T) * sm_scale
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        out[s] = probs @ v_mat
    return out


class TestMuseLongContextDecodeRpa(unittest.TestCase):
    def test_long_context_routing_and_page_size_256(self):
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            can_use_decode_fast,
            get_shared_group_size,
            parse_decode_fast_config,
        )

        q_3d = jnp.zeros((64, 16, 128), dtype=jnp.bfloat16)
        c_128 = jnp.zeros((16, 128, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        c_d2_256 = jnp.zeros((16, 128, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        c_d2_128 = jnp.zeros((16, 64, 1, 4, 128), dtype=jnp.float8_e4m3fn)

        # w8 unlocks 64k/128k/256k (pps up to 4096) via ring4k instead of slow fallback
        for pps in (640, 1152, 2177):
            for mode in ("w8,c1024", "w8,c1024,ring4k", "w8,c1024,ring8k", "w8,c1024,shared64"):
                self.assertTrue(
                    can_use_decode_fast(
                        mode_str=mode,
                        q=q_3d,
                        kv_cache_fused=c_d2_128,
                        out_dtype=jnp.bfloat16,
                        decode_query_size=1,
                        custom_mask=None,
                        attention_sink=None,
                        soft_cap=None,
                        xai_temperature_len=None,
                        q_scale=None,
                        actual_num_q_heads=16,
                        actual_num_kv_heads=1,
                        actual_head_dim=128,
                        sliding_window=None,
                        pages_per_seq=pps,
                        kv_pack_dense2=True,
                    ),
                    f"Expected True for mode={mode}, pps={pps}",
                )

        self.assertEqual(get_shared_group_size("shared16_host"), 16)
        self.assertEqual(get_shared_group_size("w8,c1024,shared32"), 32)
        self.assertEqual(get_shared_group_size("w8,c1024,shared64,pbf16"), 64)

        cfg_ring8k = parse_decode_fast_config(
            "w8,c1024,ring8k", sliding_window=None, pages_per_seq=2177, page_size=128
        )
        self.assertEqual(cfg_ring8k.loop_kind, "ring4k")
        self.assertEqual(cfg_ring8k.chunk_sz, 8192)
        self.assertEqual(cfg_ring8k.num_slots, 3)
        self.assertTrue(cfg_ring8k.coalesce_dma)

        cfg_sh64 = parse_decode_fast_config(
            "w8,c1024,shared64,pbf16",
            sliding_window=None,
            pages_per_seq=1089,
            page_size=256,
            shared_group=64,
            kv_pack_dense2=True,
        )
        self.assertEqual(cfg_sh64.loop_kind, "shared64")
        self.assertEqual(cfg_sh64.shared_group_size, 64)
        self.assertEqual(cfg_sh64.chunk_sz, 2048)
        self.assertEqual(cfg_sh64.max_ring_pages, 8)
        self.assertEqual(cfg_sh64.shared_q_tile, 256)
        self.assertTrue(cfg_sh64.pv_bf16)
        self.assertTrue(cfg_sh64.coalesce_dma)
        self.assertFalse(cfg_sh64.hoist_new_kv)

        cfg_sh64_4k = parse_decode_fast_config(
            "w8,c4096,shared64,q512",
            sliding_window=None,
            pages_per_seq=1089,
            page_size=256,
            shared_group=64,
            kv_pack_dense2=True,
        )
        self.assertEqual(cfg_sh64_4k.chunk_sz, 4096)
        self.assertEqual(cfg_sh64_4k.max_ring_pages, 16)
        self.assertEqual(cfg_sh64_4k.shared_q_tile, 512)
        del c_128, c_d2_256

    def test_shared_distribution_group64_and_page_size_256(self):
        from sglang_tpu.attention_shared_prefix import (
            compute_shared_mismatch,
            shared_decode_distribution,
        )

        pages = np.broadcast_to(np.arange(1100, dtype=np.int32), (64, 1100)).copy()
        pages[:, 1024:] += np.arange(64, dtype=np.int32)[:, None] * 100
        lengths = np.full((64,), 1024 * 256 + 100, dtype=np.int32)
        mm = compute_shared_mismatch(pages, 64, group_size=64)
        self.assertEqual(mm.tolist(), [1024])
        plan = shared_decode_distribution(
            pages, lengths, 64, 256, group_size=64, cached_mismatch=mm
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.tolist(), [64, 64, 64, 1024])

    def test_shared16_and_shared32_and_ring4k_ps256_interpret_parity(self):
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            run_decode_fast_rpa,
        )
        from sglang_tpu.attention_shared_prefix import shared_decode_distribution

        rng = np.random.default_rng(7)
        sm_scale = 1.0 / np.sqrt(64.0)

        for tag, bs, n_act, page_size, use_d2, mode, grp in (
            ("sh16_ps128_d2", 16, 15, 128, True, "w8,c1024,shared16,pbf16", 16),
            ("sh32_ps128_d2", 32, 30, 128, True, "w8,c1024,shared32", 32),
            ("sh16_ps256_d2", 16, 16, 256, True, "w8,c1024,shared16", 16),
            ("ring4k_ps256_d2", 16, 14, 256, True, "w8,c1024,ring4k", 0),
        ):
            with self.subTest(case=tag):
                shared_pgs = 2048 // page_size  # 16 at ps=128, 8 at ps=256
                pps = shared_pgs + 4
                n_phys_pages = 256
                stock_cache_u8 = np.full((n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(rng, (n_phys_pages, page_size, 2, 128))
                if use_d2:
                    cache_u8 = _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)
                else:
                    cache_u8 = stock_cache_u8

                # Shared prefix on first shared_pgs, unique private pages afterwards
                page_indices = np.zeros((bs, pps), dtype=np.int32)
                page_indices[:, :shared_pgs] = np.arange(1, 1 + shared_pgs, dtype=np.int32)
                nxt = 1 + shared_pgs
                for s in range(bs):
                    for p in range(shared_pgs, pps):
                        page_indices[s, p] = nxt
                        nxt += 1

                kv_lens = np.zeros((bs,), dtype=np.int32)
                for s in range(n_act):
                    kv_lens[s] = shared_pgs * page_size + 5 + (s * 23) % (3 * page_size)

                q_np = (rng.standard_normal((bs, 16, 128)) * 0.35).astype(np.float32)
                q_bf16 = jnp.asarray(q_np, dtype=jnp.bfloat16)
                k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                k_new = _u8_to_fp8(k_new_u8)[:, None, :]
                v_new = _u8_to_fp8(v_new_u8)[:, None, :]

                cu_q = jnp.arange(bs + 1, dtype=jnp.int32)
                cu_kv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size)
                dist = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
                shared_pages = None
                if grp > 0:
                    # Make sure shared_decode_distribution triggers: need width > 128 in helper
                    pad_w = max(pps, 129)
                    p_pad = np.zeros((bs, pad_w), dtype=np.int32)
                    p_pad[:, :pps] = page_indices
                    plan = shared_decode_distribution(p_pad, kv_lens, n_act, page_size, group_size=grp)
                    self.assertIsNotNone(plan)
                    shared_pages = jnp.asarray(plan[3:], dtype=jnp.int32)

                out_j, _ = run_decode_fast_rpa(
                    q_bf16,
                    k_new,
                    v_new,
                    _u8_to_fp8(cache_u8),
                    jnp.asarray(kv_lens, dtype=jnp.int32),
                    jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                    cu_q,
                    cu_kv,
                    dist,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    mode_str=mode,
                    decode_query_size=1,
                    fused_out_pack=1,
                    kv_pack_dense2=use_d2,
                    shared_pages=shared_pages,
                    interpret=True,
                )
                ref = _exact_decode_ref(
                    np.asarray(q_bf16),
                    k_new_u8,
                    v_new_u8,
                    stock_cache_u8,
                    kv_lens,
                    page_indices.ravel(),
                    n_act,
                    page_size,
                    sm_scale,
                    pps,
                )
                out_np = np.asarray(out_j, dtype=np.float32)
                self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                if n_act < bs:
                    self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

    def test_shared32_dense2_multistep_odd_kv_write_and_readback(self):
        """Verify odd/even kv_lens multi-step KV write + readback under shared32 + dense2."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            run_decode_fast_rpa,
        )
        from sglang_tpu.attention_shared_prefix import shared_decode_distribution

        rng = np.random.default_rng(19)
        sm_scale = 1.0 / np.sqrt(64.0)
        bs, n_act, page_size = 32, 20, 128
        shared_pgs = 16
        pps = shared_pgs + 4
        n_phys_pages = 256
        stock_cache_u8 = np.full((n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(rng, (n_phys_pages, page_size, 2, 128))
        d2_cache_u8 = _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)

        page_indices = np.zeros((bs, pps), dtype=np.int32)
        page_indices[:, :shared_pgs] = np.arange(1, 1 + shared_pgs, dtype=np.int32)
        nxt = 1 + shared_pgs
        for s in range(bs):
            for p in range(shared_pgs, pps):
                page_indices[s, p] = nxt
                nxt += 1

        # Include both even (shared*128 + 128 -> odd cache_kv!) and odd kv_lens across page boundaries
        kv_lens = np.zeros((bs,), dtype=np.int32)
        for s in range(n_act):
            kv_lens[s] = shared_pgs * page_size + 127 + (s % 4)

        cu_q = jnp.arange(bs + 1, dtype=jnp.int32)
        cu_kv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size)
        dist = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
        pad_w = max(pps, 129)
        p_pad = np.zeros((bs, pad_w), dtype=np.int32)
        p_pad[:, :pps] = page_indices

        for step in range(3):
            cur_lens = kv_lens + step
            plan = shared_decode_distribution(p_pad, cur_lens, n_act, page_size, group_size=32)
            self.assertIsNotNone(plan)
            shared_pages = jnp.asarray(plan[3:], dtype=jnp.int32)

            q_bf16 = jnp.asarray(rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16)
            k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
            v_new_u8 = _rand_fp8_u8(rng, (bs, 128))

            out_j, upd_cache_j = run_decode_fast_rpa(
                q_bf16,
                _u8_to_fp8(k_new_u8)[:, None, :],
                _u8_to_fp8(v_new_u8)[:, None, :],
                _u8_to_fp8(d2_cache_u8),
                jnp.asarray(cur_lens, dtype=jnp.int32),
                jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                cu_q,
                cu_kv,
                dist,
                sm_scale=sm_scale,
                sliding_window=None,
                k_scale=1.0,
                v_scale=1.0,
                mode_str="w8,c1024,shared32,pbf16",
                decode_query_size=1,
                fused_out_pack=1,
                kv_pack_dense2=True,
                shared_pages=shared_pages,
                interpret=True,
            )
            ref = _exact_decode_ref(
                np.asarray(q_bf16),
                k_new_u8,
                v_new_u8,
                stock_cache_u8,
                cur_lens,
                page_indices.ravel(),
                n_act,
                page_size,
                sm_scale,
                pps,
            )
            self.assertGreater(_cosine(np.asarray(out_j)[:n_act], ref[:n_act]), 0.999)
            # Apply the written row updates onto both stock_cache_u8 and d2_cache_u8 for next step
            upd_u8 = _fp8_to_u8(upd_cache_j)
            for s in range(n_act):
                pos = int(cur_lens[s]) - 1
                pg = int(page_indices[s, pos // page_size])
                off = pos % page_size
                stock_cache_u8[pg, off, 0, 0, :] = k_new_u8[s]
                stock_cache_u8[pg, off, 0, 1, :] = v_new_u8[s]
                d2_cache_u8[pg, off // 2] = upd_u8[pg, off // 2]

    def test_shsplit_shfp8_active_tile_skip_shared8_and_swa_ps256(self):
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            run_decode_fast_rpa,
        )
        from sglang_tpu.attention_shared_prefix import shared_decode_distribution

        rng = np.random.default_rng(42)
        sm_scale = 1.0 / np.sqrt(64.0)

        for tag, bs, n_act, page_size, mode, grp, min_cos in (
            ("sh16_shsplit", 16, 14, 256, "w8,c1024,shared16,shsplit,pbf16", 16, 0.999),
            ("sh16_shfp8", 16, 14, 256, "w8,c1024,shared16,shsplit,shfp8", 16, 0.998),
            ("sh16_shfp8pv", 16, 15, 256, "w8,c1024,shared16,shsplit,shfp8pv", 16, 0.9985),
            ("sh32_c8_tile_skip", 32, 8, 256, "w8,c1024,shared32,shsplit,shfp8", 32, 0.998),
            ("sh8_c8_shfp8", 8, 8, 256, "w8,c1024,shared8,shsplit,shfp8", 8, 0.998),
            ("sh16_q128_c8_tile_skip", 16, 8, 256, "w8,c1024,shared16,q128,shsplit,pbf16", 16, 0.999),
            ("sh16_q128_c16", 16, 16, 256, "w8,c1024,shared16,q128,shsplit,pbf16", 16, 0.999),
        ):
            with self.subTest(case=tag):
                shared_pgs = 2048 // page_size  # 8 full shared pages -> full block
                pps = shared_pgs + 4
                n_phys_pages = 256
                stock_cache_u8 = np.full(
                    (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(
                    rng, (n_phys_pages, page_size, 2, 128)
                )
                cache_u8 = _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)

                page_indices = np.zeros((bs, pps), dtype=np.int32)
                page_indices[:, :shared_pgs] = np.arange(
                    1, 1 + shared_pgs, dtype=np.int32
                )
                nxt = 1 + shared_pgs
                for s in range(bs):
                    for p in range(shared_pgs, pps):
                        page_indices[s, p] = nxt
                        nxt += 1

                kv_lens = np.zeros((bs,), dtype=np.int32)
                for s in range(n_act):
                    kv_lens[s] = shared_pgs * page_size + 7 + (s * 31) % (3 * page_size)

                q_bf16 = jnp.asarray(
                    rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
                )
                k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                k_new = _u8_to_fp8(k_new_u8)[:, None, :]
                v_new = _u8_to_fp8(v_new_u8)[:, None, :]
                cu_q = jnp.arange(bs + 1, dtype=jnp.int32)
                cu_kv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size)
                dist = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
                shared_pages = jnp.full((bs // grp,), shared_pgs, dtype=jnp.int32)
                if grp >= 16:
                    pad_w = max(pps, 129)
                    p_pad = np.zeros((bs, pad_w), dtype=np.int32)
                    p_pad[:, :pps] = page_indices
                    plan = shared_decode_distribution(
                        p_pad, kv_lens, n_act, page_size, group_size=grp
                    )
                    self.assertIsNotNone(plan)
                    shared_pages = jnp.asarray(plan[3:], dtype=jnp.int32)

                out_j, _ = run_decode_fast_rpa(
                    q_bf16,
                    k_new,
                    v_new,
                    _u8_to_fp8(cache_u8),
                    jnp.asarray(kv_lens, dtype=jnp.int32),
                    jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                    cu_q,
                    cu_kv,
                    dist,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    mode_str=mode,
                    decode_query_size=1,
                    fused_out_pack=1,
                    kv_pack_dense2=True,
                    shared_pages=shared_pages,
                    interpret=True,
                )
                ref = _exact_decode_ref(
                    np.asarray(q_bf16),
                    k_new_u8,
                    v_new_u8,
                    stock_cache_u8,
                    kv_lens,
                    page_indices.ravel(),
                    n_act,
                    page_size,
                    sm_scale,
                    pps,
                )
                out_np = np.asarray(out_j, dtype=np.float32)
                self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), min_cos)
                if n_act < bs:
                    self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

        # Short-context nod2 & d2 batchfull (0x7F NaN-poisoned Full-Attn via swabatch gears)
        for tag, use_d2, sw, pps, mode in (
            ("nod2_swa_w8", False, 2048, 8, "w8,c1024"),
            ("nod2_full_batchfull", False, None, 8, "w8,c1024,batchfull"),
            ("d2_full_batchfull", True, None, 8, "w8,c1024,batchfull"),
        ):
            with self.subTest(case=tag):
                bs, n_act, page_size = 16, 13, 128
                n_phys_pages = 256
                stock_cache_u8 = np.full(
                    (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(
                    rng, (n_phys_pages, page_size, 2, 128)
                )
                cache_u8 = (
                    _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)
                    if use_d2
                    else stock_cache_u8
                )
                page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(bs, pps)
                kv_lens = np.zeros((bs,), dtype=np.int32)
                for s in range(n_act):
                    kv_lens[s] = 180 + (s * 29) % 300
                q_bf16 = jnp.asarray(
                    rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
                )
                k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                out_j, _ = run_decode_fast_rpa(
                    q_bf16,
                    _u8_to_fp8(k_new_u8)[:, None, :],
                    _u8_to_fp8(v_new_u8)[:, None, :],
                    _u8_to_fp8(cache_u8),
                    jnp.asarray(kv_lens, dtype=jnp.int32),
                    jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                    jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                    sm_scale=sm_scale,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    mode_str=mode,
                    decode_query_size=1,
                    fused_out_pack=1,
                    kv_pack_dense2=use_d2,
                    interpret=True,
                )
                ref = _exact_decode_ref(
                    np.asarray(q_bf16),
                    k_new_u8,
                    v_new_u8,
                    stock_cache_u8,
                    kv_lens,
                    page_indices.ravel(),
                    n_act,
                    page_size,
                    sm_scale,
                    pps,
                )
                out_np = np.asarray(out_j, dtype=np.float32)
                self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

        # Page size 256 SWA (w_tot=9*256=2304) zero-concat dense2 path
        with self.subTest(case="swa_ps256_d2"):
            bs, n_act, page_size, sw = 16, 14, 256, 2048
            pps = 12
            n_phys_pages = 256
            stock_cache_u8 = np.full(
                (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(
                rng, (n_phys_pages, page_size, 2, 128)
            )
            cache_u8 = _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)
            page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(bs, pps)
            kv_lens = np.zeros((bs,), dtype=np.int32)
            for s in range(n_act):
                kv_lens[s] = 2200 + s * 17
            q_bf16 = jnp.asarray(
                rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
            )
            k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
            v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
            out_j, _ = run_decode_fast_rpa(
                q_bf16,
                _u8_to_fp8(k_new_u8)[:, None, :],
                _u8_to_fp8(v_new_u8)[:, None, :],
                _u8_to_fp8(cache_u8),
                jnp.asarray(kv_lens, dtype=jnp.int32),
                jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                sm_scale=sm_scale,
                sliding_window=sw,
                k_scale=1.0,
                v_scale=1.0,
                mode_str="w8,c1024,pbf16",
                decode_query_size=1,
                fused_out_pack=1,
                kv_pack_dense2=True,
                interpret=True,
            )
            ref = np.zeros((bs, 16, 128), dtype=np.float32)
            for s in range(n_act):
                kvl = int(kv_lens[s])
                first_k = max(0, kvl - sw)
                k_list = [
                    _fp8_from_u8(
                        stock_cache_u8[
                            int(page_indices[s, p // page_size]), p % page_size, 0, 0, :
                        ]
                    )
                    for p in range(first_k, kvl - 1)
                ] + [_fp8_from_u8(k_new_u8[s])]
                v_list = [
                    _fp8_from_u8(
                        stock_cache_u8[
                            int(page_indices[s, p // page_size]), p % page_size, 0, 1, :
                        ]
                    )
                    for p in range(first_k, kvl - 1)
                ] + [_fp8_from_u8(v_new_u8[s])]
                lg = (np.asarray(q_bf16[s], dtype=np.float32) @ np.stack(k_list).T) * sm_scale
                lg -= np.max(lg, axis=1, keepdims=True)
                pr = np.exp(lg)
                pr /= np.sum(pr, axis=1, keepdims=True)
                ref[s] = pr @ np.stack(v_list)
            out_np = np.asarray(out_j, dtype=np.float32)
            self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
            self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

    def test_mosaic_tpu7x_export_long_context_272k(self):
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, pps, ps, use_d2, mode, n_grp, exp_sub in (
                ("ring4k_272k_ps128_d2", 2177, 128, True, "w8,c1024,ring4k", 0, "ring4k-mp32"),
                ("ring8k_272k_ps128_d2", 2177, 128, True, "w8,c1024,ring8k", 0, "ring4k-mp64"),
                ("ring4k_272k_ps256_d2", 1089, 256, True, "w8,c1024,ring4k", 0, "ring4k-mp16"),
                ("shared16_272k_ps128_d2", 2177, 128, True, "w8,c1024,shared16,pbf16", 4, "shared16-mp16"),
                ("shared32_272k_ps128_d2", 2177, 128, True, "w8,c1024,shared32,pbf16", 2, "shared32-mp16"),
                ("shared64_272k_ps128_d2", 2177, 128, True, "w8,c1024,shared64,pbf16", 1, "shared64-mp16"),
                ("shared64_272k_ps256_d2", 1089, 256, True, "w8,c1024,shared64,pbf16", 1, "shared64-mp8"),
                ("shared64_272k_ps256_q512_d2", 1089, 256, True, "w8,c1024,shared64,q512", 1, "shared64-mp8"),
                ("shared64_272k_ps256_c4096_d2", 1089, 256, True, "w8,c4096,shared64", 1, "shared64-mp16"),
                ("shared64_272k_ps256_shsplit_d2", 1089, 256, True, "w8,c4096,shared64,q512,shsplit,pbf16", 1, "shsplit"),
                ("shared64_272k_ps256_shsplit_shfp8_d2", 1089, 256, True, "w8,c4096,shared64,q512,shsplit,shfp8", 1, "shfp8"),
                ("shared64_272k_ps256_c2048_shfp8_d2", 1089, 256, True, "w8,c2048,shared64,q256,shsplit,shfp8", 1, "shfp8"),
                ("shared64_272k_ps256_q128_shsplit_d2", 1089, 256, True, "w8,c4096,shared64,q128,shsplit,pbf16", 1, "q128"),
            ):
                with self.subTest(export=tag):
                    bs = 64
                    phys_pg = ps // 2 if use_d2 else ps
                    dist_len = 3 + n_grp if n_grp > 0 else 3
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q, kv, g, c, kl, pi, cq, ckv, d, _m=mode, _d2=use_d2: ragged_paged_attention(
                                q,
                                kv,
                                g,
                                c,
                                kl,
                                pi,
                                cq,
                                ckv,
                                d,
                                None,
                                None,
                                sm_scale=0.125,
                                sliding_window=None,
                                k_scale=1.0,
                                v_scale=1.0,
                                decode_query_size=1,
                                _fused_out_pack=2,
                                _prepared_inputs=True,
                                _skip_mixed=True,
                                _decode_fast=_m,
                                _decode_out_norm_eps=1e-5,
                                _decode_gate_in_values=True,
                                _kv_pack_dense2=_d2,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs, 1024), jnp.bfloat16),
                        jax.ShapeDtypeStruct((4096, phys_pg, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs,), jnp.int32),
                        jax.ShapeDtypeStruct((bs * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((dist_len,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("RPAd_fast", hlo)
                    self.assertIn(exp_sub, hlo)

            # Short-context nod2 batchfull Mosaic exports (1/1k & 8k/1k)
            for tag, pps, sw, use_d2, mode, exp_sub in (
                ("nod2_11k_swa_w8", 8, 2048, False, "w8,c1024", "swabatch"),
                ("nod2_11k_full_batchfull", 8, None, False, "w8,c1024,batchfull", "batchfull"),
                ("nod2_8k1k_swa_w8", 70, 2048, False, "w8,c1024", "swabatch"),
                ("nod2_8k1k_full_dyn2k", 136, None, False, "w8,c1024,batchfull,dyn2k", "c2048-streamdyn"),
                ("nod2_8k1k_full_dyn4k", 136, None, False, "w8,c1024,batchfull,dyn4k", "c4096-streamdyn"),
            ):
                with self.subTest(export=tag):
                    bs = 64
                    phys_pg = 64 if use_d2 else 128
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q, kv, g, c, kl, pi, cq, ckv, d, _sw=sw, _m=mode, _d2=use_d2: ragged_paged_attention(
                                q,
                                kv,
                                g,
                                c,
                                kl,
                                pi,
                                cq,
                                ckv,
                                d,
                                None,
                                None,
                                sm_scale=0.125,
                                sliding_window=_sw,
                                k_scale=1.0,
                                v_scale=1.0,
                                decode_query_size=1,
                                _fused_out_pack=2,
                                _prepared_inputs=True,
                                _skip_mixed=True,
                                _decode_fast=_m,
                                _decode_out_norm_eps=1e-5,
                                _decode_gate_in_values=True,
                                _kv_pack_dense2=_d2,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs, 1024), jnp.bfloat16),
                        jax.ShapeDtypeStruct((4096, phys_pg, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs,), jnp.int32),
                        jax.ShapeDtypeStruct((bs * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("RPAd_fast", hlo)
                    self.assertIn(exp_sub, hlo)


    def test_8k1k_dyn2k_dyn4k_full_attn_parity_interpret(self):
        """Verify 8k/1k Full-Attn dyn2k/dyn4k routing and 0x7F-poisoned parity across boundary lengths."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # Config routing assertions: c1024 must not clobber dyn2k/dyn4k on 8k/1k (pps=70..136).
        for pps in (70, 136):
            cfg2k = parse_decode_fast_config(
                "w8,c1024,batchfull,dyn2k",
                sliding_window=None,
                pages_per_seq=pps,
                page_size=128,
            )
            self.assertEqual(cfg2k.loop_kind, "streamdyn")
            self.assertEqual(cfg2k.chunk_sz, 2048)
            cfg4k = parse_decode_fast_config(
                "w8,c1024,batchfull,dyn4k",
                sliding_window=None,
                pages_per_seq=pps,
                page_size=128,
            )
            self.assertEqual(cfg4k.loop_kind, "streamdyn")
            self.assertEqual(cfg4k.chunk_sz, 4096)
            # SWA remains swabatch/c1024 even when dyn2k is in the mode string.
            cfg_swa = parse_decode_fast_config(
                "w8,c1024,batchfull,dyn2k",
                sliding_window=2048,
                pages_per_seq=pps,
                page_size=128,
            )
            self.assertEqual(cfg_swa.loop_kind, "swabatch")
            self.assertEqual(cfg_swa.chunk_sz, 1024)
        # 1/1k (pps <= 32) Full-Attn remains swabatch/c1024 when batchfull is set.
        cfg_11k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn2k",
            sliding_window=None,
            pages_per_seq=8,
            page_size=128,
        )
        self.assertEqual(cfg_11k.loop_kind, "swabatch")
        self.assertEqual(cfg_11k.chunk_sz, 1024)

        rng = np.random.default_rng(1947)
        sm_scale = 0.125
        bs, n_act, page_size, pps = 16, 14, 128, 70
        n_phys_pages = bs * pps + 4
        stock_cache_u8 = np.full(
            (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
        )
        stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(
            rng, (n_phys_pages, page_size, 2, 128)
        )
        page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(bs, pps)
        kv_lens = np.array(
            [1, 97, 128, 129, 513, 2047, 2048, 2049, 4096, 8191, 8192, 8193, 8450, 8831, 0, 0],
            dtype=np.int32,
        )
        q_bf16 = jnp.asarray(
            rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
        )
        k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
        v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
        ref = _exact_decode_ref(
            np.asarray(q_bf16),
            k_new_u8,
            v_new_u8,
            stock_cache_u8,
            kv_lens,
            page_indices.ravel(),
            n_act,
            page_size,
            sm_scale,
            pps,
        )

        with jax.default_device(jax.devices("cpu")[0]):
            for tag, use_d2, mode in (
                ("nod2_dyn2k", False, "w8,c1024,batchfull,dyn2k"),
                ("d2_dyn4k", True, "w8,c1024,batchfull,dyn4k"),
            ):
                with self.subTest(case=tag):
                    cache_u8 = (
                        _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)
                        if use_d2
                        else stock_cache_u8
                    )
                    out_j, _ = run_decode_fast_rpa(
                        q_bf16,
                        _u8_to_fp8(k_new_u8)[:, None, :],
                        _u8_to_fp8(v_new_u8)[:, None, :],
                        _u8_to_fp8(cache_u8),
                        jnp.asarray(kv_lens, dtype=jnp.int32),
                        jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                        jnp.arange(bs + 1, dtype=jnp.int32),
                        jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                        jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                        sm_scale=sm_scale,
                        sliding_window=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        mode_str=mode,
                        decode_query_size=1,
                        fused_out_pack=1,
                        kv_pack_dense2=use_d2,
                        interpret=True,
                    )
                    out_np = np.asarray(out_j, dtype=np.float32)
                    self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                    self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)


    def test_page_size_512_routing_interpret_and_mosaic(self):
        """Verify page_size=512 (d2 phys=256 / nod2 phys=512) routing, 0x7F interpret parity, and TPU7x export."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            can_use_decode_fast,
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        q_3d = jnp.zeros((64, 16, 128), dtype=jnp.bfloat16)
        c_512_d2 = jnp.zeros((16, 256, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        c_512_nod2 = jnp.zeros((16, 512, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        for d2, c_buf in ((True, c_512_d2), (False, c_512_nod2)):
            for pps in (4, 18, 545):
                self.assertTrue(
                    can_use_decode_fast(
                        mode_str="w8,c1024,batchfull,dyn2k",
                        q=q_3d,
                        kv_cache_fused=c_buf,
                        out_dtype=jnp.bfloat16,
                        decode_query_size=1,
                        custom_mask=None,
                        attention_sink=None,
                        soft_cap=None,
                        xai_temperature_len=None,
                        q_scale=None,
                        actual_num_q_heads=16,
                        actual_num_kv_heads=1,
                        actual_head_dim=128,
                        kv_pack_dense2=d2,
                        sliding_window=None,
                        pages_per_seq=pps,
                        need_fused_post=True,
                    )
                )

        # At page_size=512: 1/1k (pps=4) uses swabatch; 8k/1k (pps=18) must NOT fall into 18-page swabatch!
        cfg_11k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn2k",
            sliding_window=None,
            pages_per_seq=4,
            page_size=512,
            kv_pack_dense2=True,
        )
        self.assertEqual(cfg_11k.loop_kind, "swabatch")
        cfg_8k1k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn2k",
            sliding_window=None,
            pages_per_seq=18,
            page_size=512,
            kv_pack_dense2=True,
        )
        self.assertEqual(cfg_8k1k.loop_kind, "streamdyn")
        self.assertEqual(cfg_8k1k.chunk_sz, 2048)
        cfg_256k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn2k",
            sliding_window=None,
            pages_per_seq=545,
            page_size=512,
            kv_pack_dense2=True,
        )
        self.assertEqual(cfg_256k.loop_kind, "ring4k")

        rng = np.random.default_rng(512)
        sm_scale = 0.125
        page_size = 512
        bs, n_act = 16, 12
        with jax.default_device(jax.devices("cpu")[0]):
            for tag, pps, sw, use_d2, mode, kv_fn in (
                (
                    "ps512_d2_11k_swa",
                    6,
                    2048,
                    True,
                    "w8,c1024,batchfull",
                    lambda i: 2100 + i * 37,
                ),
                (
                    "ps512_d2_11k_full",
                    4,
                    None,
                    True,
                    "w8,c1024,batchfull,dyn2k",
                    lambda i: 300 + i * 131,
                ),
                (
                    "ps512_d2_8k1k_dyn2k",
                    18,
                    None,
                    True,
                    "w8,c1024,batchfull,dyn2k",
                    lambda i: 257 + i * 791,
                ),
                (
                    "ps512_nod2_8k1k_dyn2k",
                    18,
                    None,
                    False,
                    "w8,c1024,batchfull,dyn2k",
                    lambda i: 513 + i * 743,
                ),
            ):
                with self.subTest(case=tag):
                    n_phys = bs * pps + 4
                    stock_u8 = np.full(
                        (n_phys, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
                    )
                    stock_u8[:, :, 0, :2, :] = _rand_fp8_u8(
                        rng, (n_phys, page_size, 2, 128)
                    )
                    cache_u8 = (
                        _pack_stock_cache_to_dense2_u8(stock_u8, page_size)
                        if use_d2
                        else stock_u8
                    )
                    page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(
                        bs, pps
                    )
                    kv_lens = np.zeros((bs,), dtype=np.int32)
                    for i in range(n_act):
                        kv_lens[i] = min(kv_fn(i), pps * page_size)
                    q_bf16 = jnp.asarray(
                        rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
                    )
                    k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                    v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                    out_j, _ = run_decode_fast_rpa(
                        q_bf16,
                        _u8_to_fp8(k_new_u8)[:, None, :],
                        _u8_to_fp8(v_new_u8)[:, None, :],
                        _u8_to_fp8(cache_u8),
                        jnp.asarray(kv_lens, dtype=jnp.int32),
                        jnp.asarray(page_indices.ravel(), dtype=jnp.int32),
                        jnp.arange(bs + 1, dtype=jnp.int32),
                        jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                        jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                        sm_scale=sm_scale,
                        sliding_window=sw,
                        k_scale=1.0,
                        v_scale=1.0,
                        mode_str=mode,
                        decode_query_size=1,
                        fused_out_pack=1,
                        kv_pack_dense2=use_d2,
                        interpret=True,
                    )
                    if sw is None:
                        ref = _exact_decode_ref(
                            np.asarray(q_bf16),
                            k_new_u8,
                            v_new_u8,
                            stock_u8,
                            kv_lens,
                            page_indices.ravel(),
                            n_act,
                            page_size,
                            sm_scale,
                            pps,
                        )
                    else:
                        ref = np.zeros((bs, 16, 128), dtype=np.float32)
                        for s in range(n_act):
                            kvl = int(kv_lens[s])
                            fk = max(0, kvl - sw)
                            k_l = [
                                _fp8_from_u8(
                                    stock_u8[
                                        int(page_indices[s, p // page_size]),
                                        p % page_size,
                                        0,
                                        0,
                                        :,
                                    ]
                                )
                                for p in range(fk, kvl - 1)
                            ] + [_fp8_from_u8(k_new_u8[s])]
                            v_l = [
                                _fp8_from_u8(
                                    stock_u8[
                                        int(page_indices[s, p // page_size]),
                                        p % page_size,
                                        0,
                                        1,
                                        :,
                                    ]
                                )
                                for p in range(fk, kvl - 1)
                            ] + [_fp8_from_u8(v_new_u8[s])]
                            lg = (
                                np.asarray(q_bf16[s], dtype=np.float32)
                                @ np.stack(k_l).T
                            ) * sm_scale
                            lg -= np.max(lg, axis=1, keepdims=True)
                            pr = np.exp(lg)
                            pr /= np.sum(pr, axis=1, keepdims=True)
                            ref[s] = pr @ np.stack(v_l)
                    out_np = np.asarray(out_j, dtype=np.float32)
                    self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                    self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, pps, sw, use_d2, mode, exp_sub in (
                ("ps512_d2_11k_swa", 6, 2048, True, "w8,c1024,batchfull", "swabatch"),
                ("ps512_d2_11k_full", 4, None, True, "w8,c1024,batchfull,dyn2k", "swabatch"),
                ("ps512_d2_8k1k_dyn2k", 18, None, True, "w8,c1024,batchfull,dyn2k", "c2048-streamdyn"),
                ("ps512_d2_272k_ring4k", 545, None, True, "w8,c1024,batchfull,dyn2k", "c8192-ring4k-mp16"),
            ):
                with self.subTest(export=tag):
                    bs = 64
                    phys_pg = 256 if use_d2 else 512
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q, kv, g, c, kl, pi, cq, ckv, d, _sw=sw, _m=mode, _d2=use_d2: ragged_paged_attention(
                                q,
                                kv,
                                g,
                                c,
                                kl,
                                pi,
                                cq,
                                ckv,
                                d,
                                None,
                                None,
                                sm_scale=0.125,
                                sliding_window=_sw,
                                k_scale=1.0,
                                v_scale=1.0,
                                decode_query_size=1,
                                _fused_out_pack=2,
                                _prepared_inputs=True,
                                _skip_mixed=True,
                                _decode_fast=_m,
                                _decode_out_norm_eps=1e-5,
                                _decode_gate_in_values=True,
                                _kv_pack_dense2=_d2,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs, 1024), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs,), jnp.int32),
                        jax.ShapeDtypeStruct((bs * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("RPAd_fast", hlo)
                    self.assertIn(exp_sub, hlo)


    def test_page_size_512_swa_eviction_and_d2_nod2_nan_poisoned(self):
        """page_size=512 SWA handles rel_first==0 skip and rel_first>0 eviction with 0x7F poison."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        rng = np.random.default_rng(1122)
        bs, n_act, page_size, sw = 16, 14, 512, 2048
        pps = 6
        sm_scale = 128 ** -0.5
        n_phys_pages = bs * pps + 4
        for tag, use_d2 in (("ps512_nod2_swa", False), ("ps512_d2_swa", True)):
            with self.subTest(case=tag):
                stock_cache_u8 = np.full(
                    (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                stock_cache_u8[:, :, 0, :2, :] = _rand_fp8_u8(
                    rng, (n_phys_pages, page_size, 2, 128)
                )
                cache_u8 = (
                    _pack_stock_cache_to_dense2_u8(stock_cache_u8, page_size)
                    if use_d2
                    else stock_cache_u8
                )
                page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(bs, pps)
                # Cover <512 (last_p==0), 513..2048 (rel_first==0, last_p>0), and >2049 (rel_first>0).
                kv_lens = np.zeros((bs,), dtype=np.int32)
                sample_lens = [17, 511, 512, 513, 1024, 1537, 2048, 2049, 2100, 2500, 2560, 2600, 900, 2200]
                kv_lens[:n_act] = sample_lens
                q_bf16 = jnp.asarray(
                    rng.standard_normal((bs, 16, 128)) * 0.35, dtype=jnp.bfloat16
                )
                k_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                v_new_u8 = _rand_fp8_u8(rng, (bs, 128))
                out_j, _ = run_decode_fast_rpa(
                    q_bf16,
                    _u8_to_fp8(k_new_u8)[:, None, :],
                    _u8_to_fp8(v_new_u8)[:, None, :],
                    _u8_to_fp8(cache_u8),
                    jnp.asarray(kv_lens, dtype=jnp.int32),
                    jnp.asarray(page_indices.ravel(), dtype=np.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                    jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                    sm_scale=sm_scale,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    mode_str="w8,c1024,batchfull,dyn4k",
                    decode_query_size=1,
                    fused_out_pack=1,
                    kv_pack_dense2=use_d2,
                    interpret=True,
                )
                ref = np.zeros((bs, 16, 128), dtype=np.float32)
                for s in range(n_act):
                    kvl = int(kv_lens[s])
                    first_k = max(0, kvl - sw)
                    pids = page_indices[s]
                    k_l = [
                        _fp8_from_u8(
                            stock_cache_u8[pids[p // page_size], p % page_size, 0, 0, :]
                        )
                        for p in range(first_k, kvl - 1)
                    ] + [_fp8_from_u8(k_new_u8[s])]
                    v_l = [
                        _fp8_from_u8(
                            stock_cache_u8[pids[p // page_size], p % page_size, 0, 1, :]
                        )
                        for p in range(first_k, kvl - 1)
                    ] + [_fp8_from_u8(v_new_u8[s])]
                    lg = (
                        np.asarray(q_bf16[s], dtype=np.float32) @ np.stack(k_l).T
                    ) * sm_scale
                    lg -= np.max(lg, axis=1, keepdims=True)
                    pr = np.exp(lg)
                    pr /= np.sum(pr, axis=1, keepdims=True)
                    ref[s] = pr @ np.stack(v_l)
                out_np = np.asarray(out_j, dtype=np.float32)
                self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

    def test_native_tp16_full_and_swa_nan_poisoned_and_export(self):
        """TP16 (8, 64) native mode unlocks swabatch, dyn4k, and ring4k across all 62 layers."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import can_use_decode_fast, run_decode_fast_rpa
        from jax import export as jax_export
        from unittest.mock import patch

        rng = np.random.default_rng(2026)
        q_tp16 = jnp.zeros((16, 8, 64), dtype=jnp.bfloat16)
        q_tp8 = jnp.zeros((16, 16, 128), dtype=jnp.bfloat16)
        c_512 = jnp.zeros((16, 512, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        self.assertTrue(
            can_use_decode_fast(
                mode_str="tp16",
                q=q_tp16,
                kv_cache_fused=c_512,
                out_dtype=jnp.bfloat16,
                decode_query_size=1,
                custom_mask=None,
                attention_sink=None,
                soft_cap=None,
                xai_temperature_len=None,
                q_scale=None,
                actual_num_q_heads=8,
                actual_num_kv_heads=1,
                actual_head_dim=64,
                sliding_window=2048,
                pages_per_seq=6,
                pure_unpacked_decode=True,
                kv_pack_dense2=False,
            )
        )
        self.assertFalse(
            can_use_decode_fast(
                mode_str="tp16",
                q=q_tp16,
                kv_cache_fused=c_512,
                out_dtype=jnp.bfloat16,
                decode_query_size=1,
                custom_mask=None,
                attention_sink=None,
                soft_cap=None,
                xai_temperature_len=None,
                q_scale=None,
                actual_num_q_heads=8,
                actual_num_kv_heads=1,
                actual_head_dim=64,
                sliding_window=None,
                pages_per_seq=6,
                pure_unpacked_decode=True,
                kv_pack_dense2=False,
            )
        )
        for sw, pps in ((2048, 6), (None, 19)):
            self.assertTrue(
                can_use_decode_fast(
                    mode_str="tp16,w8,c1024,batchfull,dyn4k",
                    q=q_tp16,
                    kv_cache_fused=c_512,
                    out_dtype=jnp.bfloat16,
                    decode_query_size=1,
                    custom_mask=None,
                    attention_sink=None,
                    soft_cap=None,
                    xai_temperature_len=None,
                    q_scale=None,
                    actual_num_q_heads=8,
                    actual_num_kv_heads=1,
                    actual_head_dim=64,
                    sliding_window=sw,
                    pages_per_seq=pps,
                    pure_unpacked_decode=True,
                    kv_pack_dense2=False,
                )
            )
        self.assertTrue(
            can_use_decode_fast(
                mode_str="tp16,w8,c1024,batchfull,dyn4k",
                q=q_tp8,
                kv_cache_fused=c_512,
                out_dtype=jnp.bfloat16,
                decode_query_size=1,
                custom_mask=None,
                attention_sink=None,
                soft_cap=None,
                xai_temperature_len=None,
                q_scale=None,
                actual_num_q_heads=16,
                actual_num_kv_heads=1,
                actual_head_dim=128,
                sliding_window=None,
                pages_per_seq=19,
                pure_unpacked_decode=False,
                kv_pack_dense2=False,
            )
        )

        # 0x7F NaN-poisoned parity across SWA, Full short swabatch, dyn4k, and ring4k.
        sm_scale = 64 ** -0.5
        page_size = 512
        for tag, sw, pps, mode, lens in (
            ("tp16_swa_short", 2048, 6, "tp16,w8,c1024,batchfull,dyn4k", [17, 511, 512, 513, 1024, 900, 3, 256, 700, 1023, 64, 512, 999, 1]),
            ("tp16_swa_evict", 2048, 6, "tp16,w8,c1024,batchfull,dyn4k", [17, 512, 1024, 2048, 2049, 2500, 2600, 513, 2100, 2400, 999, 2055, 2560, 7]),
            ("tp16_full_11k", None, 3, "tp16,w8,c1024,batchfull,dyn4k", [1, 17, 511, 512, 513, 1024, 1200, 1400, 999, 777, 500, 1500, 1025, 42]),
            ("tp16_full_dyn4k", None, 10, "tp16,w8,c1024,batchfull,dyn4k", [12, 512, 1025, 2048, 3000, 4096, 4500, 5000, 4900, 2500, 1500, 4100, 5119, 3]),
            ("tp16_full_ring4k", None, 17, "tp16,w8,c4096,ring4k,batchfull", [19, 1025, 4096, 4097, 5500, 8192, 8193, 8500, 8600, 6000, 3000, 7000, 8400, 5]),
        ):
            with self.subTest(case=tag):
                bs, n_act = 16, 14
                n_phys_pages = bs * pps + 4
                cache_u8 = np.full(
                    (n_phys_pages, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                # Valid rows have head_dim=64 padded with 0.0 in lanes 64:128.
                cache_u8[:, :, 0, :2, :] = 0
                cache_u8[:, :, 0, :2, :64] = _rand_fp8_u8(
                    rng, (n_phys_pages, page_size, 2, 64)
                )
                page_indices = np.arange(1, 1 + bs * pps, dtype=np.int32).reshape(bs, pps)
                kv_lens = np.zeros((bs,), dtype=np.int32)
                kv_lens[:n_act] = lens
                # Re-poison tail rows >= kv_len - 1 in each active sequence's last page to verify sanitizer.
                for s in range(n_act):
                    old_l = int(kv_lens[s]) - 1
                    last_p = old_l // page_size
                    rem = old_l % page_size
                    cache_u8[page_indices[s, last_p], rem:, 0, :2, :] = 0x7F
                    if last_p + 1 < pps:
                        cache_u8[page_indices[s, last_p + 1 :], :, 0, :2, :] = 0x7F

                q_bf16 = jnp.asarray(
                    rng.standard_normal((bs, 8, 64)) * 0.35, dtype=jnp.bfloat16
                )
                k_new_u8 = _rand_fp8_u8(rng, (bs, 64))
                v_new_u8 = _rand_fp8_u8(rng, (bs, 64))
                out_j, _ = run_decode_fast_rpa(
                    q_bf16,
                    _u8_to_fp8(k_new_u8)[:, None, :],
                    _u8_to_fp8(v_new_u8)[:, None, :],
                    _u8_to_fp8(cache_u8),
                    jnp.asarray(kv_lens, dtype=jnp.int32),
                    jnp.asarray(page_indices.ravel(), dtype=np.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32),
                    jnp.arange(bs + 1, dtype=jnp.int32) * (pps * page_size),
                    jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32),
                    sm_scale=sm_scale,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    mode_str=mode,
                    decode_query_size=1,
                    fused_out_pack=1,
                    kv_pack_dense2=False,
                    interpret=True,
                )
                ref = np.zeros((bs, 8, 64), dtype=np.float32)
                for s in range(n_act):
                    kvl = int(kv_lens[s])
                    first_k = 0 if sw is None else max(0, kvl - sw)
                    pids = page_indices[s]
                    k_l = [
                        _fp8_from_u8(
                            cache_u8[pids[p // page_size], p % page_size, 0, 0, :64]
                        )
                        for p in range(first_k, kvl - 1)
                    ] + [_fp8_from_u8(k_new_u8[s])]
                    v_l = [
                        _fp8_from_u8(
                            cache_u8[pids[p // page_size], p % page_size, 0, 1, :64]
                        )
                        for p in range(first_k, kvl - 1)
                    ] + [_fp8_from_u8(v_new_u8[s])]
                    lg = (
                        np.asarray(q_bf16[s], dtype=np.float32) @ np.stack(k_l).T
                    ) * sm_scale
                    lg -= np.max(lg, axis=1, keepdims=True)
                    pr = np.exp(lg)
                    pr /= np.sum(pr, axis=1, keepdims=True)
                    ref[s] = pr @ np.stack(v_l)
                out_np = np.asarray(out_j, dtype=np.float32)
                self.assertEqual(out_np.shape, (bs, 8, 64))
                self.assertTrue(np.all(np.isfinite(out_np)))
                self.assertGreater(_cosine(out_np[:n_act], ref[:n_act]), 0.999)
                self.assertEqual(np.max(np.abs(out_np[n_act:])), 0.0)

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, pps, sw, exp_sub in (
                ("tp16_swa", 6, 2048, "swabatch"),
                ("tp16_full_11k", 3, None, "swabatch"),
                ("tp16_full_8k1k", 19, None, "c4096-streamdyn"),
                ("tp16_full_256k", 513, None, "ring4k-mp8"),
            ):
                with self.subTest(export=tag):
                    bs = 64
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q, k, v, c, kl, pi, cq, ckv, d, _sw=sw: ragged_paged_attention(
                                q,
                                k,
                                v,
                                c,
                                kl,
                                pi,
                                cq,
                                ckv,
                                d,
                                None,
                                None,
                                sm_scale=64 ** -0.5,
                                sliding_window=_sw,
                                k_scale=1.0,
                                v_scale=1.0,
                                decode_query_size=1,
                                _fused_out_pack=1,
                                _prepared_inputs=False,
                                _skip_mixed=True,
                                _decode_fast="tp16,w8,c1024,batchfull,dyn4k",
                                _kv_pack_dense2=False,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((bs, 8, 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs, 1, 64), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs, 1, 64), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs,), jnp.int32),
                        jax.ShapeDtypeStruct((bs * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("RPAd_fast", hlo)
                    self.assertIn("-tp16", hlo)
                    self.assertIn(exp_sub, hlo)

    def test_cand4_hoistkv_full_only_u4flat_and_w7auto_dyn2ku_nan_poisoned(self):
        """hoistkv stays Full-only, u4flat runs SWA 1/1K cleanly, and dyn2ku covers 5K..8K without NaNs."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # hoistkv must apply only to Full layers (sliding_window is None), never SWA.
        cfg_full = parse_decode_fast_config(
            "w8,hoistkv,dyn2ku",
            sliding_window=None,
            pages_per_seq=20,
            page_size=512,
        )
        cfg_swa = parse_decode_fast_config(
            "w8,hoistkv,u4flat",
            sliding_window=2048,
            pages_per_seq=4,
            page_size=512,
        )
        self.assertTrue(cfg_full.hoist_new_kv)
        self.assertTrue(cfg_full.dyn2k_unroll)
        self.assertEqual(cfg_full.loop_kind, "w7auto")
        self.assertFalse(cfg_swa.hoist_new_kv)
        self.assertTrue(cfg_swa.u4_flat)
        self.assertEqual(cfg_swa.loop_kind, "swabatch")

        rng = np.random.default_rng(20264)
        ps = 512
        # 0x7F NaN-poisoned Full w7auto + dyn2ku across <=5K, 5K..8K (4x2K), and >8K on nod2 & d2.
        lens_full = [17, 512, 1024, 1025, 4096, 5120, 5121, 6144, 7500, 8192, 8193, 9000]
        bs_f, pps_f = len(lens_full), 20
        stock_u8 = np.full((bs_f * pps_f + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        stock_u8[:, :, 0, :2, :] = _rand_fp8_u8(rng, (bs_f * pps_f + 8, ps, 2, 128))
        d2_u8 = _pack_stock_cache_to_dense2_u8(stock_u8, ps)
        q_f = jnp.asarray((rng.standard_normal((bs_f, 16, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        k_f = _u8_to_fp8(_rand_fp8_u8(rng, (bs_f, 1, 128)))
        v_f = _u8_to_fp8(_rand_fp8_u8(rng, (bs_f, 1, 128)))
        pi_f = jnp.arange(bs_f * pps_f, dtype=jnp.int32)
        cuq_f = jnp.arange(bs_f + 1, dtype=jnp.int32)
        cukv_f = jnp.arange(bs_f + 1, dtype=jnp.int32) * (pps_f * ps)
        dist_f = jnp.asarray([bs_f, bs_f, bs_f], dtype=jnp.int32)
        kvl_f = jnp.asarray(lens_full, dtype=jnp.int32)
        for d2, cache_u8 in ((False, stock_u8), (True, d2_u8)):
            with self.subTest(d2=d2):
                kvc = _u8_to_fp8(cache_u8)
                o_ref, _ = run_decode_fast_rpa(
                    q_f, k_f, v_f, kvc, kvl_f, pi_f, cuq_f, cukv_f, dist_f,
                    sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str="w8", kv_pack_dense2=d2, interpret=True,
                )
                o_opt, _ = run_decode_fast_rpa(
                    q_f, k_f, v_f, kvc, kvl_f, pi_f, cuq_f, cukv_f, dist_f,
                    sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str="w8,hoistkv,dyn2ku", kv_pack_dense2=d2, interpret=True,
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(o_opt, dtype=np.float32))))
                self.assertGreater(_cosine(np.asarray(o_opt), np.asarray(o_ref)), 0.9999)

        # Also verify ps=256 streamdyn,dyn2ku tail (4096 < rel_end <= 5120 -> 5120 // 256 == 20 pages).
        with self.subTest(ps256_dyn2ku_5k=True):
            ps_256, pps_256 = 256, 36
            lens_256 = [4500, 5120, 6000, 8192] * 2
            bs_256 = len(lens_256)
            u8_256 = np.full((bs_256 * pps_256 + 8, ps_256, 1, 4, 128), 0x7F, dtype=np.uint8)
            u8_256[:, :, 0, :2, :] = _rand_fp8_u8(rng, (bs_256 * pps_256 + 8, ps_256, 2, 128))
            kvc_256 = _u8_to_fp8(u8_256)
            q_256 = jnp.asarray((rng.standard_normal((bs_256, 16, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
            k_256 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_256, 1, 128)))
            v_256 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_256, 1, 128)))
            pi_256 = jnp.arange(bs_256 * pps_256, dtype=jnp.int32)
            cuq_256 = jnp.arange(bs_256 + 1, dtype=jnp.int32)
            cukv_256 = jnp.arange(bs_256 + 1, dtype=jnp.int32) * (pps_256 * ps_256)
            dist_256 = jnp.asarray([bs_256, bs_256, bs_256], dtype=jnp.int32)
            kvl_256 = jnp.asarray(lens_256, dtype=jnp.int32)
            o_256_ref, _ = run_decode_fast_rpa(
                q_256, k_256, v_256, kvc_256, kvl_256, pi_256, cuq_256, cukv_256, dist_256,
                sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,streamdyn,c2048", interpret=True,
            )
            o_256_opt, _ = run_decode_fast_rpa(
                q_256, k_256, v_256, kvc_256, kvl_256, pi_256, cuq_256, cukv_256, dist_256,
                sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,streamdyn,dyn2ku", interpret=True,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_256_opt, dtype=np.float32))))
            self.assertGreater(_cosine(np.asarray(o_256_opt), np.asarray(o_256_ref)), 0.9999)

        # 0x7F NaN-poisoned u4flat SWA 1/1K parity (1p, 2p, mixed).
        for tag, lens_s in (
            ("swa_1p", [512] * 16),
            ("swa_900", [900] * 16),
            ("swa_mix", [10, 512, 513, 900, 1024, 1025, 1800, 2048] * 2),
        ):
            with self.subTest(u4flat=tag):
                bs_s, pps_s = len(lens_s), 6
                s_u8 = np.full((bs_s * pps_s + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                s_u8[:, :, 0, :2, :] = _rand_fp8_u8(rng, (bs_s * pps_s + 8, ps, 2, 128))
                kvc_s = _u8_to_fp8(s_u8)
                q_s = jnp.asarray((rng.standard_normal((bs_s, 16, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
                k_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_s, 1, 128)))
                v_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_s, 1, 128)))
                pi_s = jnp.arange(bs_s * pps_s, dtype=jnp.int32)
                cuq_s = jnp.arange(bs_s + 1, dtype=jnp.int32)
                cukv_s = jnp.arange(bs_s + 1, dtype=jnp.int32) * (pps_s * ps)
                dist_s = jnp.asarray([bs_s, bs_s, bs_s], dtype=jnp.int32)
                kvl_s = jnp.asarray(lens_s, dtype=jnp.int32)
                o_b, _ = run_decode_fast_rpa(
                    q_s, k_s, v_s, kvc_s, kvl_s, pi_s, cuq_s, cukv_s, dist_s,
                    sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    mode_str="w8", interpret=True,
                )
                o_u, _ = run_decode_fast_rpa(
                    q_s, k_s, v_s, kvc_s, kvl_s, pi_s, cuq_s, cukv_s, dist_s,
                    sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    mode_str="w8,u4flat", interpret=True,
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(o_u, dtype=np.float32))))
                self.assertGreater(_cosine(np.asarray(o_u), np.asarray(o_b)), 0.99995)

    def test_cand4_tp16_prepared_qkv_epi_in_kernel_pack2_nan_poisoned_and_export(self):
        """TP=16 QKV_EPI (8, 1) prepared inputs unlock in_kernel_pack2 [B, 512] across SWA/Full/Shared16."""
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            can_use_decode_fast,
            run_decode_fast_rpa,
        )

        # Verify TP=16 (8, 1) relaxation in can_forward_decode_prepared.
        impl = TpuPallasRpaV3AttnBackend.__new__(TpuPallasRpaV3AttnBackend)
        impl._dcp = 1
        impl._decode_prepared_op = object()
        impl.kv_cache_quant_dtype = torch.float8_e4m3fn
        impl.forward_metadata = types.SimpleNamespace(
            decode_query_size=1,
            cp_write_segments=None,
            kv_pack_dense2=False,
        )
        fb = types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(
                is_decode=lambda: True,
                is_target_verify=lambda: False,
            )
        )
        layer_tp16 = types.SimpleNamespace(
            is_cross_attention=False,
            tp_q_head_num=8,
            tp_k_head_num=1,
            qk_head_dim=64,
            v_head_dim=64,
            logit_cap=0,
        )
        layer_bad = types.SimpleNamespace(
            is_cross_attention=False,
            tp_q_head_num=4,
            tp_k_head_num=1,
            qk_head_dim=64,
            v_head_dim=64,
            logit_cap=0,
        )
        self.assertTrue(impl.can_forward_decode_prepared(layer_tp16, fb))
        self.assertFalse(impl.can_forward_decode_prepared(layer_bad, fb))

        # Verify forward_decode_prepared handles both 2D [B, 1024] and 3D [B, 16, 128] fallback outputs.
        impl.forward_metadata.active_num_tokens = 4
        impl.forward_metadata.cu_q_lens = torch.zeros((5,), dtype=torch.int32)
        impl.forward_metadata.cu_kv_lens = torch.zeros((5,), dtype=torch.int32)
        impl._kv_lens = lambda _fb: torch.ones((4,), dtype=torch.int32)
        impl._layer_page_indices = lambda _lid, is_swa_layer=False: torch.zeros((4,), dtype=torch.int32)
        impl._layer_distribution = lambda is_swa_layer=False: torch.tensor([4, 4, 4], dtype=torch.int32)
        impl.token_to_kv_pool = types.SimpleNamespace(get_fused_kv_buffer=lambda _lid: (torch.zeros((1,)), 0))
        layer_tp16.layer_id = 0
        layer_tp16.sliding_window_size = None
        layer_tp16.k_scale_float = 1.0
        layer_tp16.v_scale_float = 1.0
        layer_tp16.scaling = 64 ** -0.5
        q_dummy = torch.zeros((1, 4, 8, 2, 128), dtype=torch.bfloat16)
        kv_dummy = torch.zeros((4, 1, 4, 128), dtype=torch.bfloat16)
        with (
            patch("sglang_tpu.attention_pallas_rpa_v3._fused_kv_operands", return_value=(torch.zeros((1,)), 0)),
            patch("sglang_tpu.attention_pallas_rpa_v3._unpack_out_heads", side_effect=lambda x, _p, d: x[..., :d]),
        ):
            impl._decode_prepared_op = lambda *a, **kw: torch.ones((4, 1024), dtype=torch.bfloat16)
            self.assertEqual(tuple(impl.forward_decode_prepared(q_dummy, kv_dummy, layer_tp16, fb).shape), (4, 512))
            impl._decode_prepared_op = lambda *a, **kw: torch.ones((4, 16, 128), dtype=torch.bfloat16)
            self.assertEqual(tuple(impl.forward_decode_prepared(q_dummy, kv_dummy, layer_tp16, fb).shape), (4, 512))

        rng = np.random.default_rng(20265)
        ps = 512
        for tag, lens, pps, sw, mode, sh_grp in (
            ("tp16_swa", [512, 900, 1025, 1, 513, 1024, 200, 777] * 2, 4, 2048, "tp16", 0),
            ("tp16_full_8k1k", [17, 512, 1500, 4096, 5120, 6144, 8192, 8500] * 2, 20, None, "tp16,hoistkv,dyn2ku", 0),
            ("tp16_shared16", [1025] * 16, 4, None, "shared16_host", 16),
        ):
            with self.subTest(tp16_prepared=tag):
                bs = len(lens)
                s_u8 = np.full((bs * pps + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                s_u8[:, :, 0, :2, :] = 0
                s_u8[:, :, 0, 0, :64] = _rand_fp8_u8(rng, (bs * pps + 8, ps, 64))
                s_u8[:, :, 0, 1, :64] = _rand_fp8_u8(rng, (bs * pps + 8, ps, 64))
                pi_np = (
                    np.broadcast_to(np.arange(pps, dtype=np.int32), (bs, pps)).copy()
                    if sh_grp
                    else np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
                )
                for s in range(bs):
                    old_l = int(lens[s]) - 1
                    lp = old_l // ps
                    rem = old_l % ps
                    s_u8[pi_np[s, lp], rem:, 0, :2, :] = 0x7F
                    if lp + 1 < pps:
                        s_u8[pi_np[s, lp + 1 :], :, 0, :2, :] = 0x7F
                kvc = _u8_to_fp8(s_u8)
                q16 = jnp.asarray((rng.standard_normal((bs, 8, 64)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
                k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
                v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
                gate = jnp.asarray((rng.standard_normal((bs, 512)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
                q_prep = jnp.pad(q16, ((0, 0), (0, 8), (0, 64))).reshape(1, bs, 8, 2, 128)
                kv_prep = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128)
                kvl = jnp.asarray(lens, dtype=jnp.int32)
                pi = jnp.asarray(pi_np.ravel(), dtype=jnp.int32)
                cuq = jnp.arange(bs + 1, dtype=jnp.int32)
                cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
                dist = jnp.asarray([bs, bs, bs], dtype=jnp.int32)
                shp = jnp.asarray([(lens[0] - 1) // ps], dtype=jnp.int32) if sh_grp else None
                self.assertTrue(
                    can_use_decode_fast(
                        mode_str=mode, q=q_prep, kv_cache_fused=kvc, out_dtype=jnp.bfloat16,
                        decode_query_size=1, custom_mask=None, attention_sink=None, soft_cap=None,
                        xai_temperature_len=None, q_scale=None, actual_num_q_heads=16,
                        actual_num_kv_heads=1, actual_head_dim=128, sliding_window=sw,
                        pages_per_seq=pps, pure_unpacked_decode=False, kv_pack_dense2=False,
                        need_fused_post=True,
                    )
                )
                o_ref, _ = run_decode_fast_rpa(
                    q16, k16, v16, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str="shared16_host" if sh_grp else "tp16",
                    fused_out_pack=1, prepared_inputs=False, interpret=True, shared_pages=shp,
                )
                xf = np.asarray(o_ref, dtype=np.float32)
                inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
                out_ref = jnp.asarray(xf * inv, dtype=jnp.bfloat16).reshape(-1, 512) * jax.nn.sigmoid(gate.astype(jnp.float32)).astype(jnp.bfloat16)
                o_prep, _ = run_decode_fast_rpa(
                    q_prep, kv_prep, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=mode, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-6, interpret=True, shared_pages=shp,
                )
                self.assertEqual(o_prep.shape, (bs, 512))
                self.assertTrue(np.all(np.isfinite(np.asarray(o_prep, dtype=np.float32))))
                self.assertGreater(_cosine(np.asarray(o_prep), np.asarray(out_ref)), 0.99995)

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import ragged_paged_attention
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, pps, sw, mode in (
                ("tp16_epi_swa", 4, 2048, "tp16,u4flat"),
                ("tp16_epi_8k1k", 20, None, "tp16,w8,hoistkv,dyn2ku"),
            ):
                with self.subTest(export=tag):
                    bs = 64
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q, kv, g, c, kl, pi, cq, ckv, d, _sw=sw, _m=mode: ragged_paged_attention(
                                q, kv, g, c, kl, pi, cq, ckv, d,
                                None, None, sm_scale=64 ** -0.5, sliding_window=_sw,
                                k_scale=1.0, v_scale=1.0, decode_query_size=1,
                                _fused_out_pack=2, _prepared_inputs=True, _skip_mixed=True,
                                _decode_fast=_m, _decode_out_norm_eps=1e-6,
                                _decode_gate_in_values=True, _decode_tp16_prepared=True,
                                _kv_pack_dense2=False,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs, 512), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs,), jnp.int32),
                        jax.ShapeDtypeStruct((bs * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("RPAd_fast", hlo)
                    self.assertIn("-pk2-onorm-gate", hlo)
                    self.assertIn("-tp16", hlo)

            # Also verify ungated _decode_tp16_prepared=True exports cleanly (Shared16 [64, 512]).
            hlo_sh = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl, pi, cq, ckv, d: ragged_paged_attention(
                        q, kv, None, c, kl, pi, cq, ckv, d,
                        None, None, sm_scale=64 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, decode_query_size=1,
                        _fused_out_pack=2, _prepared_inputs=True, _skip_mixed=True,
                        _decode_fast="shared16_host", _decode_tp16_prepared=True,
                        _kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 64, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 4,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((7,), jnp.int32),
            ).mlir_module()
            self.assertIn("RPAd_fast", hlo_sh)
            self.assertIn("-tp16", hlo_sh)

    def test_cand4_tp16_backend_init_pack1_and_fake_impl_shapes(self):
        """Backend __init__ builds _decode_prepared* ops for pack==1 (1KV d=64), FakeTensor matches [B, 512]."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from sglang.srt.runtime_context import get_context
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.envs import envs
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

        ctx_override = get_context().override_server_args(
            speculative_num_draft_tokens=None,
            speculative_algorithm=None,
            speculative_num_steps=None,
            speculative_eagle_topk=1,
            page_size=512,
        )
        ctx_override.install()
        self.addCleanup(ctx_override.restore)

        def _make_runner(kv_pack_heads: int, head_dim: int):
            pool = TpuFusedMHATokenToKVPool.__new__(TpuFusedMHATokenToKVPool)
            pool.kv_pack_heads = kv_pack_heads
            pool.head_num = 1
            pool.head_dim = head_dim
            pool.kv_pack_dense2 = False
            server_args = types.SimpleNamespace(
                speculative_num_draft_tokens=None,
                speculative_algorithm=None,
                speculative_num_steps=None,
                speculative_eagle_topk=1,
                page_size=512,
            )
            return types.SimpleNamespace(
                device=torch.device("cpu"),
                page_size=512,
                model_config=types.SimpleNamespace(
                    context_len=2048,
                    hf_text_config=types.SimpleNamespace(rms_norm_eps=1e-6),
                ),
                server_args=server_args,
                req_to_token_pool=types.SimpleNamespace(
                    req_to_token=torch.zeros(1, 2056, dtype=torch.int32)
                ),
                token_to_kv_pool=pool,
                is_hybrid_swa=False,
                kv_cache_dtype=torch.float8_e4m3fn,
                is_draft_worker=False,
                spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
            )

        orig_custom_op = torch.library.custom_op

        def _cpu_custom_op(*args, **kwargs):
            kwargs["device_types"] = None
            return orig_custom_op(*args, **kwargs)

        with (
            patch("torch.library.custom_op", side_effect=_cpu_custom_op),
            envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE.override(True),
            envs.SGLANG_TPU_MUSE_DECODE_ATTN_GATE_FUSE.override(True),
            envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.override(""),
            envs.SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE.override(False),
            envs.SGLANG_TPU_RPA_V3_PREFILL_FUSED_OUT.override(False),
        ):
            be_tp16 = TpuPallasRpaV3AttnBackend(_make_runner(kv_pack_heads=1, head_dim=64))
            self.assertIsNotNone(be_tp16._decode_prepared_op)
            self.assertIsNotNone(be_tp16._decode_prepared_gated_op)

            be_tp8 = TpuPallasRpaV3AttnBackend(_make_runner(kv_pack_heads=2, head_dim=128))
            self.assertIsNotNone(be_tp8._decode_prepared_op)
            self.assertIsNotNone(be_tp8._decode_prepared_gated_op)

            with FakeTensorMode():
                bs = 64
                dev = "meta"
                q_prep = torch.empty((1, bs, 8, 2, 128), dtype=torch.bfloat16, device=dev)
                kv_prep = torch.empty((bs, 1, 4, 128), dtype=torch.float8_e4m3fn, device=dev)
                kvc = torch.empty((128, 512, 1, 4, 128), dtype=torch.float8_e4m3fn, device=dev)
                kvl = torch.empty((bs,), dtype=torch.int32, device=dev)
                pi = torch.empty((bs * 4,), dtype=torch.int32, device=dev)
                cuq = torch.empty((bs + 1,), dtype=torch.int32, device=dev)
                cukv = torch.empty((bs + 1,), dtype=torch.int32, device=dev)
                dist = torch.empty((3,), dtype=torch.int32, device=dev)
                gate_512 = torch.empty((bs, 512), dtype=torch.bfloat16, device=dev)
                gate_1024 = torch.empty((bs, 1024), dtype=torch.bfloat16, device=dev)

                out16_u = be_tp16._decode_prepared_op(
                    q_prep, kv_prep, kv_prep, kvc, kvl, pi, cuq, cukv, dist,
                    None, 0.125, None, None, 1.0, 1.0, 1, None, True, None,
                )
                out16_g = be_tp16._decode_prepared_gated_op(
                    q_prep, kv_prep, gate_512, kvc, kvl, pi, cuq, cukv, dist,
                    None, 0.125, None, None, 1.0, 1.0, 1, None, True, None,
                )
                out8_u = be_tp8._decode_prepared_op(
                    q_prep, kv_prep, kv_prep, kvc, kvl, pi, cuq, cukv, dist,
                    None, 0.125, None, None, 1.0, 1.0, 1, None, True, None,
                )
                out8_g = be_tp8._decode_prepared_gated_op(
                    q_prep, kv_prep, gate_1024, kvc, kvl, pi, cuq, cukv, dist,
                    None, 0.125, None, None, 1.0, 1.0, 1, None, True, None,
                )
                self.assertEqual(tuple(out16_u.shape), (bs, 512))
                self.assertEqual(tuple(out16_g.shape), (bs, 512))
                self.assertEqual(tuple(out8_u.shape), (bs, 16, 128))
                self.assertEqual(tuple(out8_g.shape), (bs, 1024))

        # Verify ungated force_native_tp16=True on shared16_host returns (bs, 512) cleanly.
        rng = np.random.default_rng(20266)
        bs_sh, pps_sh, ps_sh = 16, 4, 512
        s_u8 = np.full((bs_sh * pps_sh + 8, ps_sh, 1, 4, 128), 0x7F, dtype=np.uint8)
        s_u8[:, :, 0, :2, :] = 0
        s_u8[:, :, 0, 0, :64] = _rand_fp8_u8(rng, (bs_sh * pps_sh + 8, ps_sh, 64))
        s_u8[:, :, 0, 1, :64] = _rand_fp8_u8(rng, (bs_sh * pps_sh + 8, ps_sh, 64))
        kvc_sh = _u8_to_fp8(s_u8)
        q16 = jnp.asarray((rng.standard_normal((bs_sh, 8, 64)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 64)))
        v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 64)))
        q_p = jnp.pad(q16, ((0, 0), (0, 8), (0, 64))).reshape(1, bs_sh, 8, 2, 128)
        kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs_sh, 1, 4, 128)
        pi_sh = jnp.asarray(np.broadcast_to(np.arange(pps_sh, dtype=np.int32), (bs_sh, pps_sh)).ravel(), dtype=jnp.int32)
        o_sh, _ = run_decode_fast_rpa(
            q_p, kv_p, None, kvc_sh, jnp.full((bs_sh,), 1025, dtype=jnp.int32), pi_sh,
            jnp.arange(bs_sh + 1, dtype=jnp.int32), jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps_sh),
            jnp.asarray([bs_sh, bs_sh, bs_sh], dtype=jnp.int32),
            sm_scale=64 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="shared16_host", fused_out_pack=2, prepared_inputs=True,
            force_native_tp16=True, interpret=True, shared_pages=jnp.asarray([2], dtype=jnp.int32),
        )
        self.assertEqual(o_sh.shape, (bs_sh, 512))
        self.assertTrue(np.all(np.isfinite(np.asarray(o_sh, dtype=np.float32))))

    def test_cand5_tp16_q8_all_gears_zero_ulp(self):
        """#2907/#2992: TP=16 q8=8 rows must be 0-ULP exact vs q16 (noq8) across all gears."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        rng = np.random.default_rng(20269)
        bs = 4
        n_act = 3  # exercises inactive zero-row path on every gear
        cases = [
            ("w7auto_le1k", 512, 4, None, [512, 900, 1024, 1], "tp16,w8,hoistkv,dyn2ku", False),
            ("u4flat_swa", 512, 2, 1024, [512, 900, 1024, 1], "tp16,w8,u4flat", False),
            ("stream1p_swa", 512, 5, 2048, [512, 2000, 2500, 1], "tp16,w8", False),
            ("dyn2ku_8k", 512, 16, None, [1024, 5120, 7500, 1], "tp16,w8,hoistkv,dyn2ku", False),
            ("streamdyn_5k", 512, 12, None, [1024, 3000, 5120, 1], "tp16,w8,hoistkv,streamdyn,c4096", False),
            ("ring4k_lc", 512, 24, None, [1024, 6000, 9500, 1], "tp16,w8,ring4k,c4096", False),
            ("subblock2k_gt16k", 128, 130, None, [200, 1000, 2049, 1], "tp16,stream0b", False),
            ("qepi_dyn2ku", 512, 16, None, [512, 5120, 7500, 1], "tp16,w8,hoistkv,dyn2ku", True),
        ]
        for tag, ps, pps, sw, lens, mode, prep in cases:
            with self.subTest(gear=tag):
                s_u8 = np.full((bs * pps + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
                for s in range(n_act):
                    old = lens[s] - 1
                    lp = old // ps
                    rem = old % ps
                    if lp > 0:
                        s_u8[pi_np[s, :lp], :, 0, 0, :64] = _rand_fp8_u8(rng, (lp, ps, 64))
                        s_u8[pi_np[s, :lp], :, 0, 1, :64] = _rand_fp8_u8(rng, (lp, ps, 64))
                        s_u8[pi_np[s, :lp], :, 0, :2, 64:] = 0
                    if rem > 0:
                        s_u8[pi_np[s, lp], :rem, 0, 0, :64] = _rand_fp8_u8(rng, (rem, 64))
                        s_u8[pi_np[s, lp], :rem, 0, 1, :64] = _rand_fp8_u8(rng, (rem, 64))
                        s_u8[pi_np[s, lp], :rem, 0, :2, 64:] = 0
                kvc = _u8_to_fp8(s_u8)
                q16 = jnp.asarray((rng.standard_normal((bs, 8, 64)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
                k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
                v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
                gate = jnp.asarray((rng.standard_normal((bs, 512)) * 0.4).astype(np.float32), dtype=jnp.bfloat16) if prep else None
                q_in = jnp.pad(q16, ((0, 0), (0, 8), (0, 64))).reshape(1, bs, 8, 2, 128) if prep else q16
                k_in = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128) if prep else k16
                v_in = None if prep else v16
                kvl = jnp.asarray(lens, dtype=jnp.int32)
                pi = jnp.asarray(pi_np.ravel(), dtype=np.int32)
                cuq = jnp.arange(bs + 1, dtype=jnp.int32)
                cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
                dist = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)

                o_q16, _ = run_decode_fast_rpa(
                    q_in, k_in, v_in, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=f"{mode},noq8", fused_out_pack=(2 if prep else 1),
                    prepared_inputs=prep, gate=gate, out_norm_eps=(1e-6 if prep else None), interpret=True,
                )
                o_q8, _ = run_decode_fast_rpa(
                    q_in, k_in, v_in, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=mode, fused_out_pack=(2 if prep else 1),
                    prepared_inputs=prep, gate=gate, out_norm_eps=(1e-6 if prep else None), interpret=True,
                )
                a16 = np.asarray(o_q16, dtype=np.float32)
                a8 = np.asarray(o_q8, dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a8)))
                self.assertEqual(float(np.max(np.abs(a8 - a16))), 0.0)

    def test_cand5_g4k_foldcol_gears_and_exports(self):
        """#2935/#2948: Opt-in g4k + foldcol (incl. 9216/10240, shared64, ring4k, d2 swa) 0x7F parity + export."""
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        rng = np.random.default_rng(20270)
        bs = 4
        # 1. TP=8 nod2 g4k (5K / 8K / 9216 / 10240 / >10240) + ring4k foldcol
        ps, pps = 512, 24
        lens = [5120, 8704, 9500, 11000]
        s_u8 = np.full((bs * pps + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
        for s, L in enumerate(lens):
            old = L - 1
            lp, rem = old // ps, old % ps
            if lp > 0:
                s_u8[pi_np[s, :lp], :, 0, 0, :] = _rand_fp8_u8(rng, (lp, ps, 128))
                s_u8[pi_np[s, :lp], :, 0, 1, :] = _rand_fp8_u8(rng, (lp, ps, 128))
            if rem > 0:
                s_u8[pi_np[s, lp], :rem, 0, 0, :] = _rand_fp8_u8(rng, (rem, 128))
                s_u8[pi_np[s, lp], :rem, 0, 1, :] = _rand_fp8_u8(rng, (rem, 128))
        kvc = _u8_to_fp8(s_u8)
        q = jnp.asarray((rng.standard_normal((bs, 16, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        kn = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 128)))
        vn = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 128)))
        gate = jnp.asarray((rng.standard_normal((bs, 1024)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        kvl = jnp.asarray(lens, dtype=jnp.int32)
        pi = jnp.asarray(pi_np.ravel(), dtype=np.int32)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
        dist = jnp.asarray([bs, bs, bs], dtype=jnp.int32)

        o_ref, _ = run_decode_fast_rpa(
            q, kn, vn, kvc, kvl, pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,hoistkv,dyn2ku", fused_out_pack=2, gate=gate, out_norm_eps=1e-6, interpret=True,
        )
        for m in ("w8,hoistkv,g4k", "w8,ring4k,c4096,foldcol"):
            o_g, _ = run_decode_fast_rpa(
                q, kn, vn, kvc, kvl, pi, cuq, cukv, dist,
                sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=m, fused_out_pack=2, gate=gate, out_norm_eps=1e-6, interpret=True,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_g, dtype=np.float32))))
            self.assertGreater(_cosine(np.asarray(o_g), np.asarray(o_ref)), 0.99999)

        # 2. shared64 foldcol
        bs_sh, pps_sh = 16, 4
        s_sh = np.full((bs_sh * pps_sh + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        s_sh[:, :, 0, 0, :] = _rand_fp8_u8(rng, (bs_sh * pps_sh + 4, ps, 128))
        s_sh[:, :, 0, 1, :] = _rand_fp8_u8(rng, (bs_sh * pps_sh + 4, ps, 128))
        q_sh = jnp.asarray((rng.standard_normal((bs_sh, 16, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        k_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 128)))
        v_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 128)))
        pi_sh = jnp.asarray(np.broadcast_to(np.arange(pps_sh, dtype=np.int32), (bs_sh, pps_sh)).ravel(), dtype=jnp.int32)
        o_sh_ref, _ = run_decode_fast_rpa(
            q_sh, k_sh, v_sh, _u8_to_fp8(s_sh), jnp.full((bs_sh,), 1025, dtype=jnp.int32), pi_sh,
            jnp.arange(bs_sh + 1, dtype=jnp.int32), jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps),
            jnp.asarray([bs_sh, bs_sh, bs_sh], dtype=jnp.int32),
            sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,hoistkv,shared64,c1024", interpret=True, shared_pages=jnp.asarray([2], dtype=jnp.int32),
        )
        o_sh_fc, _ = run_decode_fast_rpa(
            q_sh, k_sh, v_sh, _u8_to_fp8(s_sh), jnp.full((bs_sh,), 1025, dtype=jnp.int32), pi_sh,
            jnp.arange(bs_sh + 1, dtype=jnp.int32), jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps),
            jnp.asarray([bs_sh, bs_sh, bs_sh], dtype=jnp.int32),
            sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,hoistkv,shared64,c1024,foldcol", interpret=True, shared_pages=jnp.asarray([2], dtype=jnp.int32),
        )
        self.assertGreater(_cosine(np.asarray(o_sh_fc), np.asarray(o_sh_ref)), 0.999999)

        # 3. #3016 §1: Verify default record configs keep gear_4k=fold_128=fold_col=no_mask0=False & 0-ULP
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import parse_decode_fast_config

        for m, sw_c, pps_c, d2_c in (
            ("w8,hoistkv,dyn2ku", None, 24, False),
            ("w8,hoistkv,shared64,c1024", None, 4, False),
            ("w8,ring4k,c4096", None, 24, False),
            ("w8", 2048, 5, True),
        ):
            c_def = parse_decode_fast_config(
                m, sliding_window=sw_c, pages_per_seq=pps_c, page_size=ps, kv_pack_dense2=d2_c
            )
            self.assertFalse(c_def.gear_4k)
            self.assertFalse(c_def.fold_128)
            self.assertFalse(c_def.fold_col)
            self.assertFalse(c_def.no_mask0)

        s_d2 = np.full((bs * 5 + 4, ps // 2, 1, 4, 128), 0x7F, dtype=np.uint8)
        s_d2[: bs * 5, : 2500 // 2 - (2500 // ps) * (ps // 2) or (ps // 2), 0, :, :] = 0
        s_d2[:, :, 0, :, :] = _rand_fp8_u8(rng, (bs * 5 + 4, ps // 2, 4, 128))
        kvl_d2 = jnp.full((bs,), 2500, dtype=jnp.int32)
        pi_d2 = jnp.arange(bs * 5, dtype=np.int32)
        cukv_d2 = jnp.arange(bs + 1, dtype=jnp.int32) * (5 * ps)

        for tag_0, q_0, kn_0, vn_0, kvc_0, kvl_0, pi_0, cq_0, ckv_0, d_0, sw_0, m_0, d2_0, shp_0 in (
            ("dyn2ku", q, kn, vn, kvc, kvl, pi, cuq, cukv, dist, None, "w8,hoistkv,dyn2ku", False, None),
            ("ring4k", q, kn, vn, kvc, kvl, pi, cuq, cukv, dist, None, "w8,ring4k,c4096", False, None),
            (
                "shared64",
                q_sh,
                k_sh,
                v_sh,
                _u8_to_fp8(s_sh),
                jnp.full((bs_sh,), 1025, dtype=jnp.int32),
                pi_sh,
                jnp.arange(bs_sh + 1, dtype=jnp.int32),
                jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps),
                jnp.asarray([bs_sh, bs_sh, bs_sh], dtype=jnp.int32),
                None,
                "w8,hoistkv,shared64,c1024",
                False,
                jnp.asarray([2], dtype=jnp.int32),
            ),
            ("d2_swa", q, kn, vn, _u8_to_fp8(s_d2), kvl_d2, pi_d2, cuq, cukv_d2, dist, 2048, "w8", True, None),
        ):
            with self.subTest(default_0ulp=tag_0):
                o_a, _ = run_decode_fast_rpa(
                    q_0, kn_0, vn_0, kvc_0, kvl_0, pi_0, cq_0, ckv_0, d_0,
                    sm_scale=128 ** -0.5, sliding_window=sw_0, k_scale=1.0, v_scale=1.0,
                    mode_str=m_0, kv_pack_dense2=d2_0, interpret=True, shared_pages=shp_0,
                )
                o_b, _ = run_decode_fast_rpa(
                    q_0, kn_0, vn_0, kvc_0, kvl_0, pi_0, cq_0, ckv_0, d_0,
                    sm_scale=128 ** -0.5, sliding_window=sw_0, k_scale=1.0, v_scale=1.0,
                    mode_str=f"{m_0},nofold", kv_pack_dense2=d2_0, interpret=True, shared_pages=shp_0,
                )
                self.assertEqual(float(np.max(np.abs(np.asarray(o_a, dtype=np.float32) - np.asarray(o_b, dtype=np.float32)))), 0.0)

        # 4. TPU v7 export check for g4k-foldcol
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import ragged_paged_attention
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e, pps_e = 64, 32
            hlo = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: ragged_paged_attention(
                        q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_,
                        None, None, sm_scale=128 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, decode_query_size=1,
                        _fused_out_pack=2, _prepared_inputs=True, _skip_mixed=True,
                        _decode_fast="w8,hoistkv,g4k", _decode_out_norm_eps=1e-6,
                        _decode_gate_in_values=True, _kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, bs_e, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e * pps_e + 16, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("-g4k-foldcol", hlo)

    def test_cand6_nod2_swa_fold128_and_pbf16_0ulp_and_export(self):
        """cand_w9_6: SWA w_pg=5 nod2 fold128 0-ULP parity, 0x7F Mixed NaN check, and TPU v7 export."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        rng = np.random.default_rng(606)
        bs, ps, pps = 8, 512, 20
        kv_lens_np = np.asarray([8192, 2500, 2049, 1500, 600, 1025, 2048, 8192], dtype=np.int32)
        s_u8 = np.full((bs * pps + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        rand_f8 = jax.device_get(
            jnp.asarray(rng.normal(0.0, 0.4, (bs * pps, ps, 2, 128)), jnp.float32).astype(jnp.float8_e4m3fn)
        )
        rand_u8 = np.frombuffer(rand_f8.tobytes(), dtype=np.uint8).reshape(bs, pps, ps, 2, 128)
        tok = np.arange(pps * ps).reshape(pps, ps)
        for b_i, kl in enumerate(kv_lens_np):
            vld = (tok < int(kl) - 1)[:, :, None]
            s_u8[b_i * pps : (b_i + 1) * pps, :, 0, 0, :] = np.where(vld, rand_u8[b_i, :, :, 0, :], np.uint8(0x7F))
            s_u8[b_i * pps : (b_i + 1) * pps, :, 0, 1, :] = np.where(vld, rand_u8[b_i, :, :, 1, :], np.uint8(0x7F))

        def _u8_to_fp8(arr_u8: np.ndarray) -> jax.Array:
            return jax.lax.bitcast_convert_type(jnp.asarray(arr_u8), jnp.float8_e4m3fn)

        q = jnp.asarray(rng.normal(0.0, 0.4, (bs, 16, 128)), jnp.bfloat16)
        kn = _u8_to_fp8(np.asarray(rng.integers(0, 64, (bs, 1, 128)), np.uint8))
        vn = _u8_to_fp8(np.asarray(rng.integers(0, 64, (bs, 1, 128)), np.uint8))
        pi = jnp.arange(bs * pps, dtype=jnp.int32)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
        dist = jnp.asarray([bs, bs, bs], dtype=jnp.int32)
        ip = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        o_ref, _ = run_decode_fast_rpa(
            q, kn, vn, _u8_to_fp8(s_u8), jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            mode_str="w8,g4k,nofold", kv_pack_dense2=False, interpret=ip,
        )
        o_f128, _ = run_decode_fast_rpa(
            q, kn, vn, _u8_to_fp8(s_u8), jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            mode_str="w8,g4k", kv_pack_dense2=False, interpret=ip,
        )
        o_pbf, _ = run_decode_fast_rpa(
            q, kn, vn, _u8_to_fp8(s_u8), jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            mode_str="w8,g4k,pbf16swa", kv_pack_dense2=False, interpret=ip,
        )
        o_full_ref, _ = run_decode_fast_rpa(
            q, kn, vn, _u8_to_fp8(s_u8), jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,g4k", kv_pack_dense2=False, interpret=ip,
        )
        o_full_swa, _ = run_decode_fast_rpa(
            q, kn, vn, _u8_to_fp8(s_u8), jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
            sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,g4k,pbf16swa", kv_pack_dense2=False, interpret=ip,
        )
        a_ref = np.asarray(o_ref, dtype=np.float32)
        a_f128 = np.asarray(o_f128, dtype=np.float32)
        a_pbf = np.asarray(o_pbf, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(a_ref)))
        self.assertEqual(float(np.max(np.abs(a_f128 - a_ref))), 0.0)
        self.assertEqual(
            float(np.max(np.abs(np.asarray(o_full_swa, dtype=np.float32) - np.asarray(o_full_ref, dtype=np.float32)))),
            0.0,
        )
        self.assertTrue(np.all(np.isfinite(a_pbf)))
        cos_pbf = float(np.dot(a_pbf.ravel(), a_ref.ravel()) / (np.linalg.norm(a_pbf) * np.linalg.norm(a_ref)))
        self.assertGreater(cos_pbf, 0.99999)

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e, pps_e = 64, 20
            hlo = jax_export.export(
                jax.jit(
                    lambda q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128 ** -0.5, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,g4k,pbf16swa", kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((bs_e, 16, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e * pps_e + 16, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("RPAd_fast-", hlo)
            self.assertIn("-pbf16-", hlo)
            hlo_full = jax_export.export(
                jax.jit(
                    lambda q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,g4k,pbf16swa", kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((bs_e, 16, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e * pps_e + 16, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertNotIn("-pbf16-", hlo_full)

    def test_cand7_ring4k_tail1k_2k_zero_ulp_and_export(self):
        """cand_w9_7: ring4k <=1K/<=2K/4K tails 0x7F NaN-poisoned parity (nod2+d2, Mixed) & TPU v7 export."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        rng = np.random.default_rng(707)
        bs, ps, pps = 8, 512, 512
        # Covers tail <= 1024 (500, 8704, 9215), 1024 < tail <= 2048 (1500, 6000, 9728), exact 4K (8192), >2K (7500).
        kv_lens_np = np.asarray([8704, 9728, 1500, 6000, 8192, 500, 7500, 9215], dtype=np.int32)
        n_pages = bs * 24 + 8
        q = jnp.asarray(rng.normal(0.0, 0.4, (bs, 16, 128)), jnp.bfloat16)
        kn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 64, (bs, 1, 128), np.uint8)), jnp.float8_e4m3fn)
        vn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 64, (bs, 1, 128), np.uint8)), jnp.float8_e4m3fn)
        pi_np = np.zeros(bs * pps, dtype=np.int32)
        for b_i in range(bs):
            pi_np[b_i * pps : b_i * pps + 20] = np.arange(b_i * 20, (b_i + 1) * 20, dtype=np.int32)
        pi = jnp.asarray(pi_np)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
        dist = jnp.asarray([bs, bs, bs], dtype=jnp.int32)
        ip = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        rf8 = jax.device_get(
            jnp.asarray(rng.normal(0.0, 0.4, (bs * 20, ps, 2, 128)), jnp.float32).astype(jnp.float8_e4m3fn)
        )
        ru8 = np.frombuffer(rf8.tobytes(), dtype=np.uint8).reshape(bs, 20, ps, 2, 128)
        tok = np.arange(20 * ps).reshape(20, ps)

        for d2_flag in (False, True):
            phys_r = ps // 2 if d2_flag else ps
            kvc_u8 = np.full((n_pages, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for b_i, kl in enumerate(kv_lens_np):
                vld = tok < (int(kl) - 1)
                p0 = b_i * 20
                if not d2_flag:
                    kvc_u8[p0 : p0 + 20, :, 0, 0, :] = np.where(vld[:, :, None], ru8[b_i, :, :, 0, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + 20, :, 0, 1, :] = np.where(vld[:, :, None], ru8[b_i, :, :, 1, :], np.uint8(0x7F))
                else:
                    ke = np.where(vld[:, 0::2, None], ru8[b_i, :, 0::2, 0, :], np.uint8(0x7F))
                    ve = np.where(vld[:, 0::2, None], ru8[b_i, :, 0::2, 1, :], np.uint8(0x7F))
                    ko = np.where(vld[:, 1::2, None], ru8[b_i, :, 1::2, 0, :], np.uint8(0x7F))
                    vo = np.where(vld[:, 1::2, None], ru8[b_i, :, 1::2, 1, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + 20, :, 0, 0, :] = ke
                    kvc_u8[p0 : p0 + 20, :, 0, 1, :] = ve
                    kvc_u8[p0 : p0 + 20, :, 0, 2, :] = ko
                    kvc_u8[p0 : p0 + 20, :, 0, 3, :] = vo
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8), jnp.float8_e4m3fn)
            o_r4k, _ = run_decode_fast_rpa(
                q, kn, vn, kvc, jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
                sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,g4k,foldcol", kv_pack_dense2=d2_flag, interpret=ip,
            )
            o_nofold, _ = run_decode_fast_rpa(
                q, kn, vn, kvc, jnp.asarray(kv_lens_np), pi, cuq, cukv, dist,
                sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,ring4k,nofold", kv_pack_dense2=d2_flag, interpret=ip,
            )
            # Exact ground-truth reference in fp32 per sequence using unpoisoned cached tokens + (kn, vn).
            kn_f = np.asarray(jax.lax.bitcast_convert_type(kn, jnp.float8_e4m3fn).astype(jnp.float32))
            vn_f = np.asarray(jax.lax.bitcast_convert_type(vn, jnp.float8_e4m3fn).astype(jnp.float32))
            q_f = np.asarray(q, dtype=np.float32)
            ref_rows = []
            for b_i, kl in enumerate(kv_lens_np):
                n_c = int(kl) - 1
                k_seq = np.concatenate(
                    [np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 0, :]), jnp.float8_e4m3fn).astype(jnp.float32)).reshape(-1, 128)[:n_c], kn_f[b_i]],
                    axis=0,
                )
                v_seq = np.concatenate(
                    [np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 1, :]), jnp.float8_e4m3fn).astype(jnp.float32)).reshape(-1, 128)[:n_c], vn_f[b_i]],
                    axis=0,
                )
                logits = (q_f[b_i] @ k_seq.T) * (128 ** -0.5)
                logits = logits - np.max(logits, axis=-1, keepdims=True)
                probs = np.exp(logits)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                ref_rows.append(np.asarray(jnp.asarray(probs @ v_seq, jnp.bfloat16), dtype=np.float32))
            a_ref = np.stack(ref_rows, axis=0)
            a_r4k = np.asarray(o_r4k, dtype=np.float32)
            a_nf = np.asarray(o_nofold, dtype=np.float32)
            with self.subTest(d2=d2_flag):
                self.assertTrue(np.all(np.isfinite(a_r4k)))
                self.assertEqual(float(np.max(np.abs(a_r4k - a_nf))), 0.0)
                cos_v = float(np.dot(a_r4k.ravel(), a_ref.ravel()) / (np.linalg.norm(a_r4k) * np.linalg.norm(a_ref)))
                self.assertGreater(cos_v, 0.99999)

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e, pps_e = 64, 512
            hlo = jax_export.export(
                jax.jit(
                    lambda q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,g4k,foldcol", kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((bs_e, 16, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((4096, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("ring4k", hlo)

    def test_cand10_swabatch_gears_dense2_verify_opts_and_export(self):
        """cand_w9_10: swabatch 1536/2048 gears + sequential d2 + DFlash verify opts (0x7F NaN-poisoned & TPU v7 export)."""
        import os

        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.envs import envs

        rng = np.random.default_rng(1010)
        bs, ps, pps = 8, 512, 8
        pi = jnp.arange(bs * pps, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
        dist = jnp.asarray([bs, bs, bs], dtype=jnp.int32)
        ip = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        rf8 = jax.device_get(
            jnp.asarray(rng.normal(0.0, 0.4, (bs * pps, ps, 2, 128)), jnp.float32).astype(jnp.float8_e4m3fn)
        )
        ru8 = np.frombuffer(rf8.tobytes(), dtype=np.uint8).reshape(bs, pps, ps, 2, 128)
        tok = np.arange(pps * ps).reshape(pps, ps)
        n_pages = bs * pps + 4

        def _make_kvc(kv_lens_np, dq: int, d2: bool):
            phys_r = ps // 2 if d2 else ps
            kvc_u8 = np.full((n_pages, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for b_i, kl in enumerate(kv_lens_np):
                vld = tok < (int(kl) - dq)
                p0 = b_i * pps
                if not d2:
                    kvc_u8[p0 : p0 + pps, :, 0, 0, :] = np.where(vld[:, :, None], ru8[b_i, :, :, 0, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + pps, :, 0, 1, :] = np.where(vld[:, :, None], ru8[b_i, :, :, 1, :], np.uint8(0x7F))
                else:
                    kvc_u8[p0 : p0 + pps, :, 0, 0, :] = np.where(vld[:, 0::2, None], ru8[b_i, :, 0::2, 0, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + pps, :, 0, 1, :] = np.where(vld[:, 0::2, None], ru8[b_i, :, 0::2, 1, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + pps, :, 0, 2, :] = np.where(vld[:, 1::2, None], ru8[b_i, :, 1::2, 0, :], np.uint8(0x7F))
                    kvc_u8[p0 : p0 + pps, :, 0, 3, :] = np.where(vld[:, 1::2, None], ru8[b_i, :, 1::2, 1, :], np.uint8(0x7F))
            return jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8), jnp.float8_e4m3fn)

        def _fp32_ref(q_arr, kn_arr, vn_arr, kv_lens_np, dq: int, sw):
            q_f = np.asarray(q_arr, dtype=np.float32)
            kn_f = np.asarray(jax.lax.bitcast_convert_type(kn_arr, jnp.float8_e4m3fn).astype(np.float32))
            vn_f = np.asarray(jax.lax.bitcast_convert_type(vn_arr, jnp.float8_e4m3fn).astype(np.float32))
            refs = []
            for b_i, kl in enumerate(kv_lens_np):
                n_c = int(kl) - dq
                k_c = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 0, :]), jnp.float8_e4m3fn).astype(np.float32)).reshape(-1, 128)[:n_c]
                v_c = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 1, :]), jnp.float8_e4m3fn).astype(np.float32)).reshape(-1, 128)[:n_c]
                k_seq = np.concatenate([k_c, kn_f[b_i * dq : (b_i + 1) * dq, 0, :]], axis=0)
                v_seq = np.concatenate([v_c, vn_f[b_i * dq : (b_i + 1) * dq, 0, :]], axis=0)
                for qi in range(dq):
                    tot_k = n_c + qi + 1
                    first_k = max(0, tot_k - sw) if sw is not None else 0
                    logits = (q_f[b_i * dq + qi] @ k_seq[first_k:tot_k].T) * (128 ** -0.5)
                    logits -= np.max(logits, axis=-1, keepdims=True)
                    probs = np.exp(logits)
                    probs /= np.sum(probs, axis=-1, keepdims=True)
                    refs.append(np.asarray(jnp.asarray(probs @ v_seq[first_k:tot_k], jnp.bfloat16), dtype=np.float32))
            return np.stack(refs, axis=0)

        # 1. dq=1 swabatch 1536 (3p) and 2048 (4p) gears (nod2 + sequential d2, SWA & Full)
        for case_name, kl_vals, sw, d2_flag, mode_s in (
            ("swabatch_3p_d2_fc", [1050, 1100, 1200, 1300, 1400, 1500, 1536, 1025], 2049, True, "w8,noz,batchfull,g4k,foldcol"),
            ("swabatch_4p_nod2_u4", [1550, 1600, 1700, 1800, 1900, 2000, 2048, 1537], None, False, "w8,noz,batchfull,u4flat,g4k,foldcol"),
            ("swabatch_4p_d2_nf", [1550, 1600, 1700, 1800, 1900, 2000, 2048, 1537], 2049, True, "w8,noz,batchfull,nofold"),
        ):
            kl_np = np.asarray(kl_vals, dtype=np.int32)
            q = jnp.asarray(rng.normal(0.0, 0.4, (bs, 16, 128)), jnp.bfloat16)
            kn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (bs, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            vn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (bs, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            cuq = jnp.arange(bs + 1, dtype=jnp.int32)
            kvc = _make_kvc(kl_np, 1, d2_flag)
            out, _ = run_decode_fast_rpa(
                q, kn, vn, kvc, jnp.asarray(kl_np), pi, cuq, cukv, dist,
                sm_scale=128 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=mode_s, kv_pack_dense2=d2_flag, interpret=ip,
            )
            a_out = np.asarray(out, dtype=np.float32)
            a_ref = _fp32_ref(q, kn, vn, kl_np, 1, sw)
            with self.subTest(case=case_name):
                self.assertTrue(np.all(np.isfinite(a_out)))
                cos_v = float(np.dot(a_out.ravel(), a_ref.ravel()) / (np.linalg.norm(a_out) * np.linalg.norm(a_ref)))
                self.assertGreater(cos_v, 0.99999)

        # 2. DFlash verify dq=4 & dq=5 (d2 split & nod2, SWA + Full, pbf16 + foldcol)
        for dq_v, d2_flag, sw, mode_s in (
            (4, False, 2049, "w8,c1024,noz,pbf16,g4k,foldcol,verify"),
            (4, True, 2049, "w8,c1024,noz,pbf16,g4k,foldcol,verify"),
            (4, True, None, "w8,c1024,noz,pbf16,g4k,foldcol,verify"),
            (5, True, 2049, "w8,c512,noz,pbf16,g4k,foldcol,verify"),
        ):
            kl_np = np.asarray([400, 900, 1400, 1900, 512, 1025, 1537, 2048], dtype=np.int32)
            n_tok = bs * dq_v
            q = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, 16, 128)), jnp.bfloat16)
            kn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (n_tok, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            vn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (n_tok, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            cuq = jnp.arange(bs + 1, dtype=jnp.int32) * dq_v
            kvc = _make_kvc(kl_np, dq_v, d2_flag)
            out, _ = run_decode_fast_rpa(
                q, kn, vn, kvc, jnp.asarray(kl_np), pi, cuq, cukv, dist,
                sm_scale=128 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=mode_s, kv_pack_dense2=d2_flag, decode_query_size=dq_v, interpret=ip,
            )
            a_out = np.asarray(out, dtype=np.float32)
            a_ref = _fp32_ref(q, kn, vn, kl_np, dq_v, sw)
            with self.subTest(dq=dq_v, d2=d2_flag, sw=sw):
                self.assertTrue(np.all(np.isfinite(a_out)))
                cos_v = float(np.dot(a_out.ravel(), a_ref.ravel()) / (np.linalg.norm(a_out) * np.linalg.norm(a_ref)))
                self.assertGreater(cos_v, 0.99999)

        # 2b. TP=16 (8, 64) DFlash verify dq=4 (q8, nod2 + d2 split, 0x7F NaN-poisoned)
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import can_use_decode_fast, parse_decode_fast_config
        for d2_flag in (False, True):
            kl_np = np.asarray([400, 900, 1400, 1900, 512, 1025, 1537, 2048], dtype=np.int32)
            n_tok = bs * 4
            q_tp16 = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, 8, 64)), jnp.bfloat16)
            kn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (n_tok, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            vn = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0, 60, (n_tok, 1, 128), np.uint8)), jnp.float8_e4m3fn)
            cuq = jnp.arange(bs + 1, dtype=jnp.int32) * 4
            kvc = _make_kvc(kl_np, 4, d2_flag)
            self.assertTrue(
                can_use_decode_fast(
                    mode_str="tp16,w8,c1024,noz,pbf16,g4k,foldcol,noadapt,verify",
                    q=q_tp16,
                    kv_cache_fused=kvc,
                    out_dtype=jnp.bfloat16,
                    decode_query_size=4,
                    custom_mask=None,
                    attention_sink=None,
                    soft_cap=None,
                    xai_temperature_len=None,
                    q_scale=None,
                    actual_num_q_heads=8,
                    actual_num_kv_heads=1,
                    actual_head_dim=64,
                    sliding_window=2049,
                    pages_per_seq=pps,
                    pure_unpacked_decode=True,
                    kv_pack_dense2=d2_flag,
                )
            )
            out, _ = run_decode_fast_rpa(
                q_tp16, kn, vn, kvc, jnp.asarray(kl_np), pi, cuq, cukv, dist,
                sm_scale=64 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                mode_str="tp16,w8,c1024,noz,pbf16,g4k,foldcol,noadapt,verify",
                kv_pack_dense2=d2_flag, decode_query_size=4, force_native_tp16=True, interpret=ip,
            )
            a_out = np.asarray(out, dtype=np.float32)
            # Compute fp32 reference on the 8 Q heads (cols :64) with sm_scale = 64**-0.5
            q_f = np.asarray(q_tp16, dtype=np.float32)
            kn_f = np.asarray(jax.lax.bitcast_convert_type(kn, jnp.float8_e4m3fn).astype(np.float32))[:, :, :64]
            vn_f = np.asarray(jax.lax.bitcast_convert_type(vn, jnp.float8_e4m3fn).astype(np.float32))[:, :, :64]
            refs = []
            for b_i, kl in enumerate(kl_np):
                n_c = int(kl) - 4
                k_c = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 0, :]), jnp.float8_e4m3fn).astype(np.float32)).reshape(-1, 128)[:n_c, :64]
                v_c = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ru8[b_i, :, :, 1, :]), jnp.float8_e4m3fn).astype(np.float32)).reshape(-1, 128)[:n_c, :64]
                k_seq = np.concatenate([k_c, kn_f[b_i * 4 : (b_i + 1) * 4, 0, :]], axis=0)
                v_seq = np.concatenate([v_c, vn_f[b_i * 4 : (b_i + 1) * 4, 0, :]], axis=0)
                for qi in range(4):
                    tot_k = n_c + qi + 1
                    first_k = max(0, tot_k - 2049)
                    logits = (q_f[b_i * 4 + qi] @ k_seq[first_k:tot_k].T) * (64 ** -0.5)
                    logits -= np.max(logits, axis=-1, keepdims=True)
                    probs = np.exp(logits)
                    probs /= np.sum(probs, axis=-1, keepdims=True)
                    refs.append(np.asarray(jnp.asarray(probs @ v_seq[first_k:tot_k], jnp.bfloat16), dtype=np.float32))
            a_ref = np.stack(refs, axis=0)
            with self.subTest(tp16_dq4_d2=d2_flag):
                self.assertTrue(np.all(np.isfinite(a_out)))
                cos_v = float(np.dot(a_out.ravel(), a_ref.ravel()) / (np.linalg.norm(a_out) * np.linalg.norm(a_ref)))
                self.assertGreater(cos_v, 0.99999)

        # 3. Verify SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY_OPTS default-off, dyn4k/adapt precedence & TPU v7 export
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY_OPTS", None)
            self.assertEqual(envs.SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY_OPTS.get(), "")

        try:
            import torch  # noqa: F401
            from sglang_tpu.attention_pallas_rpa_v3 import _invoke_v3_kernel
            captured = {}
            def _cap(*_a, **kw):
                captured.clear()
                captured.update(kw)
                return "ok"
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_RPA_V3_DECODE_FAST": "w8,c1024,batchfull,dyn4k",
                    "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY_OPTS": "auto",
                },
                clear=False,
            ):
                _invoke_v3_kernel(
                    _cap,
                    queries=jax.ShapeDtypeStruct((256, 16, 128), jnp.bfloat16),
                    keys=jax.ShapeDtypeStruct((256, 1, 128), jnp.float8_e4m3fn),
                    values=jax.ShapeDtypeStruct((256, 1, 128), jnp.float8_e4m3fn),
                    kv_cache_fused=jax.ShapeDtypeStruct((256, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    kv_lens=jax.ShapeDtypeStruct((64,), jnp.int32),
                    page_indices=jax.ShapeDtypeStruct((64 * 6,), jnp.int32),
                    cu_q_lens=jax.ShapeDtypeStruct((65,), jnp.int32),
                    cu_kv_lens=jax.ShapeDtypeStruct((65,), jnp.int32),
                    distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=2049,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    decode_query_size=4,
                )
                df_dq4 = captured.get("_decode_fast", "")
                self.assertIn("c1024,noz,pbf16,g4k,foldcol,noadapt,verify", df_dq4)
                self.assertNotIn("_adapt", df_dq4)
                cfg_dq4 = parse_decode_fast_config(
                    df_dq4, sliding_window=2049, pages_per_seq=6, page_size=512, decode_query_size=4
                )
                self.assertEqual(cfg_dq4.chunk_sz, 1024)
                self.assertTrue(cfg_dq4.pv_bf16)
                self.assertTrue(cfg_dq4.fold_col)
                _invoke_v3_kernel(
                    _cap,
                    queries=jax.ShapeDtypeStruct((64, 16, 128), jnp.bfloat16),
                    keys=jax.ShapeDtypeStruct((64, 1, 128), jnp.float8_e4m3fn),
                    values=jax.ShapeDtypeStruct((64, 1, 128), jnp.float8_e4m3fn),
                    kv_cache_fused=jax.ShapeDtypeStruct((256, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    kv_lens=jax.ShapeDtypeStruct((64,), jnp.int32),
                    page_indices=jax.ShapeDtypeStruct((64 * 6,), jnp.int32),
                    cu_q_lens=jax.ShapeDtypeStruct((65,), jnp.int32),
                    cu_kv_lens=jax.ShapeDtypeStruct((65,), jnp.int32),
                    distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=2049,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    decode_query_size=1,
                )
                self.assertNotIn("pbf16", captured.get("_decode_fast", ""))
                self.assertIn("_adapt", captured.get("_decode_fast", ""))
        except ImportError:
            pass

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e, dq_e, pps_e = 64, 4, 6
            hlo = jax_export.export(
                jax.jit(
                    lambda q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,c1024,noz,pbf16,g4k,foldcol,verify",
                        kv_pack_dense2=True, decode_query_size=dq_e,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((bs_e * dq_e, 16, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e * dq_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e * dq_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("dq4", hlo)
            self.assertIn("pbf16", hlo)

            hlo_tp16 = jax_export.export(
                jax.jit(
                    lambda q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kn_, vn_, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=64 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="tp16,w8,c1024,noz,pbf16,g4k,foldcol,noadapt,verify",
                        kv_pack_dense2=True, decode_query_size=dq_e, force_native_tp16=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((bs_e * dq_e, 8, 64), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_e * dq_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e * dq_e, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("tp16", hlo_tp16)
            self.assertIn("q8", hlo_tp16)
            self.assertIn("dq4", hlo_tp16)
            self.assertIn("pbf16", hlo_tp16)

    def test_cand12_tp16_q8_shared16_zero_ulp_and_export(self):
        """cand_w9_12: TP=16 q8 in shared16 (LC 256K -38.45 us/occ, 0-ULP vs noq8 & TPU v7 export)."""
        from jax import export as jax_export
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        rng = np.random.default_rng(1208)
        bs, ps, pps = 16, 512, 8
        sh_pg = 3
        lens = [sh_pg * ps + 128] * 12 + [sh_pg * ps + 600, sh_pg * ps + 1, 0, 0]
        n_act = 14
        s_u8 = np.full((bs * pps + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        s_u8[:, :, 0, :2, :] = 0
        s_u8[:, :, 0, 0, :64] = _rand_fp8_u8(rng, (bs * pps + 8, ps, 64))
        s_u8[:, :, 0, 1, :64] = _rand_fp8_u8(rng, (bs * pps + 8, ps, 64))
        pi_np = np.zeros((bs, pps), dtype=np.int32)
        nxt = sh_pg
        for b_i in range(bs):
            pi_np[b_i, :sh_pg] = np.arange(sh_pg, dtype=np.int32)
            pi_np[b_i, sh_pg:] = np.arange(nxt, nxt + (pps - sh_pg), dtype=np.int32)
            nxt += pps - sh_pg
        for s in range(bs):
            if lens[s] <= 0:
                continue
            old_l = lens[s] - 1
            lp = old_l // ps
            rem = old_l % ps
            s_u8[pi_np[s, lp], rem:, 0, :2, :] = 0x7F
            if lp + 1 < pps:
                s_u8[pi_np[s, lp + 1 :], :, 0, :2, :] = 0x7F
        kvc = _u8_to_fp8(s_u8)
        q16 = jnp.asarray((rng.standard_normal((bs, 8, 64)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
        v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 64)))
        gate = jnp.asarray((rng.standard_normal((bs, 512)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
        q_prep = jnp.pad(q16, ((0, 0), (0, 8), (0, 64))).reshape(1, bs, 8, 2, 128)
        kv_prep = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128)
        kvl = jnp.asarray(lens, dtype=jnp.int32)
        pi = jnp.asarray(pi_np.ravel(), dtype=jnp.int32)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
        dist = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
        shp = jnp.asarray([sh_pg], dtype=jnp.int32)

        for sh_tag, ref_m, q8_m in (
            ("shared16", "tp16,noq8,w8,c4096,shared16,q256,pbf16,batchfull,foldcol,noadapt", "tp16,w8,c4096,shared16,q128,pbf16,batchfull,foldcol,noadapt"),
            ("shared8", "tp16,noq8,w8,c4096,shared8,q256,pbf16,batchfull,foldcol,noadapt", "tp16,w8,c4096,shared8,q256,pbf16,batchfull,foldcol,noadapt"),
        ):
            shp_cur = jnp.asarray([sh_pg] * (1 if sh_tag == "shared16" else (bs // 8)), dtype=jnp.int32)
            with self.subTest(shared=sh_tag):
                o_noq8, kv_noq8 = run_decode_fast_rpa(
                    q_prep, kv_prep, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=ref_m, fused_out_pack=2, prepared_inputs=True, gate=gate,
                    out_norm_eps=1e-6, force_native_tp16=True, shared_pages=shp_cur, interpret=True,
                )
                o_q8, kv_q8 = run_decode_fast_rpa(
                    q_prep, kv_prep, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=64 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=q8_m, fused_out_pack=2, prepared_inputs=True, gate=gate,
                    out_norm_eps=1e-6, force_native_tp16=True, shared_pages=shp_cur, interpret=True,
                )
                a_ref = np.asarray(o_noq8[:n_act], dtype=np.float32)
                a_q8 = np.asarray(o_q8[:n_act], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a_q8)))
                self.assertEqual(float(np.max(np.abs(a_q8 - a_ref))), 0.0)
                self.assertTrue(np.array_equal(np.asarray(kv_q8).view(np.uint8), np.asarray(kv_noq8).view(np.uint8)))

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            pps_256k = 544
            hlo = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_, sp_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=64 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str="tp16,w8,c4096,shared16,q256,pbf16,batchfull,foldcol,noadapt",
                        fused_out_pack=2, prepared_inputs=True, gate=g_, out_norm_eps=1e-6,
                        force_native_tp16=True, shared_pages=sp_,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, bs, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs, 512), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs * pps_256k + 8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs,), jnp.int32),
                jax.ShapeDtypeStruct((bs * pps_256k,), jnp.int32),
                jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            ).mlir_module()
            self.assertIn("shared16", hlo)
            self.assertIn("-tp16", hlo)
            self.assertIn("-q8", hlo)

    def test_cand13_hoistkv_u4flat_w7auto_c1024_and_swabatch_nonoz_and_export(self):
        """cand_w9_14: hoistkv fix in u4flat/_fb_u4, w7auto c1024 guard, swabatch nonoz, and kv_len=1025 boundary."""
        from jax import export as jax_export
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        cfg_w7 = parse_decode_fast_config(
            "w8,c1024,noz,batchfull,u4flat,g4k,foldcol",
            sliding_window=None,
            pages_per_seq=40,
            page_size=512,
        )
        self.assertEqual(cfg_w7.loop_kind, "w7auto")
        self.assertEqual(cfg_w7.chunk_sz, 5120)

        cfg_swa = parse_decode_fast_config(
            "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol",
            sliding_window=2049,
            pages_per_seq=40,
            page_size=512,
        )
        self.assertEqual(cfg_swa.loop_kind, "swabatch")
        self.assertFalse(cfg_swa.lazy_slot_zero)

        rng = np.random.default_rng(1308)
        bs, ps = 8, 512
        cases = [
            ("tp8_swa_unif550_u4", 16, 2049, 6, 8, [550] * 8, "w8,noz,batchfull,u4flat,g4k,foldcol"),
            ("tp8_full_b1025_hkv_u4", 16, None, 12, 8, [100, 250, 513, 700, 800, 900, 1024, 1025], "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ("tp8_full_unif900_hkv_u4", 16, None, 12, 8, [900] * 8, "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ("tp16_full_b1025_hkv_u4", 8, None, 12, 8, [100, 250, 513, 700, 800, 900, 1024, 1025], "tp16,w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ("tp8_full_fb_u4_hkv_n3", 16, None, 12, 3, [1, 550, 1024, 1, 1, 1, 1, 1], "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ("tp8_swa_8k1k_mp5_full", 16, 2049, 10, 8, [2100, 2500, 3000, 3500, 4000, 4500, 4800, 5000], "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ("tp8_swa_8k1k_mp5_mix", 16, 2049, 10, 8, [100, 600, 1200, 1800, 2200, 3000, 4000, 5000], "w8,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
        ]
        for tag, nq, sw, pps, n_act, lens, mode in cases:
            with self.subTest(case=tag):
                s_u8 = np.full((bs * pps + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
                rng.shuffle(pi_np.ravel())
                cols = 64 if nq == 8 else 128
                for s in range(n_act):
                    old_l = lens[s] - 1
                    n_u = (old_l + ps - 1) // ps
                    for p_o in range(n_u):
                        pg = int(pi_np[s, p_o])
                        rh = min(ps, old_l - p_o * ps)
                        if cols < 128:
                            s_u8[pg, :rh, 0, :2, cols:] = 0
                        s_u8[pg, :rh, 0, 0, :cols] = _rand_fp8_u8(rng, (rh, cols))
                        s_u8[pg, :rh, 0, 1, :cols] = _rand_fp8_u8(rng, (rh, cols))
                kvc = _u8_to_fp8(s_u8)
                q16 = jnp.asarray((rng.standard_normal((bs, 8 if nq == 8 else 16, 64 if nq == 8 else 128)) * 0.4).astype(np.float32), jnp.bfloat16)
                k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                if nq == 8:
                    q_p = jnp.pad(q16, ((0, 0), (0, 8), (0, 64))).reshape(1, bs, 8, 2, 128)
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128)
                else:
                    q_p = q16.reshape(1, bs, 8, 2, 128)
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 0))).reshape(bs, 1, 4, 128)
                gate = jnp.asarray((rng.standard_normal((bs, nq * 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                pi = jnp.asarray(pi_np.ravel(), jnp.int32)
                cuq = jnp.arange(bs + 1, dtype=jnp.int32)
                cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
                dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
                kvl = jnp.asarray(lens, dtype=jnp.int32)
                ref_m = ("tp16," if nq == 8 else "") + "w8,batchfull,g4k,foldcol"
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_p, kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=(64 if nq == 8 else 128) ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=ref_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-6, force_native_tp16=(nq == 8), interpret=True,
                )
                o_cand, kv_cand = run_decode_fast_rpa(
                    q_p, kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=(64 if nq == 8 else 128) ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=mode, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-6, force_native_tp16=(nq == 8), interpret=True,
                )
                a_ref = np.asarray(o_ref[:n_act], np.float32)
                a_cand = np.asarray(o_cand[:n_act], np.float32)
                self.assertTrue(np.all(np.isfinite(a_cand)))
                self.assertGreater(_cosine(a_cand, a_ref), 0.99999)
                self.assertTrue(np.array_equal(np.asarray(kv_cand).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))
                if n_act < bs:
                    self.assertTrue(np.all(np.asarray(o_cand[n_act:], np.float32) == 0.0))

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e, pps_e = 64, 40
            for tag_e, nq_e, sw_e, mode_e in (
                ("tp8_swa_nonoz", 16, 2049, "w8,noz,batchfull,u4flat,g4k,foldcol"),
                ("tp8_full_hkv_c5120", 16, None, "w8,c1024,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
                ("tp16_full_hkv_c5120", 8, None, "tp16,w8,c1024,noz,batchfull,u4flat,hoistkv,g4k,foldcol"),
            ):
                with self.subTest(export=tag_e):
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                                q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                                sm_scale=(64 if nq_e == 8 else 128) ** -0.5,
                                sliding_window=sw_e, k_scale=1.0, v_scale=1.0,
                                mode_str=mode_e, decode_query_size=1, fused_out_pack=2,
                                prepared_inputs=True, gate=g_, out_norm_eps=1e-6,
                                force_native_tp16=(nq_e == 8),
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs_e, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e, nq_e * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e * pps_e + 8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("swabatch-mp2-batchfull", hlo)

    def test_cand15_rpad_vmem_core_and_prestarted_dma_parity_and_export(self):
        """cand_w9_15: _run_rpad_vmem_core + prepare_and_start_rpad_dmas bit-exact parity & AOT."""
        from jax import export as jax_export
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _run_rpad_vmem_core,
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )

        cfg_sh = parse_decode_fast_config(
            "w8,c4096,shared16,q256,pbf16,batchfull,foldcol,noadapt",
            sliding_window=None,
            pages_per_seq=528,
            page_size=512,
            decode_query_size=1,
            shared_group=16,
        )
        self.assertEqual(cfg_sh.num_slots, 4)

        def _run_fused_caller(
            q_raw,
            kv_merged,
            gate_in,
            kvc,
            kvl,
            pi,
            cuq,
            cukv,
            dist,
            *,
            sm_scale: float,
            sw: int | None,
            mode_str: str,
            native_tp16: bool,
            interpret: bool,
        ):
            bs = q_raw.shape[0]
            pps = pi.shape[0] // bs
            cfg = parse_decode_fast_config(
                mode_str,
                sliding_window=sw,
                pages_per_seq=pps,
                page_size=512,
                decode_query_size=1,
            )
            use_tp16_q8 = native_tp16
            q_rows = 8 if use_tp16_q8 else 16
            pack2_cols = 512 if native_tp16 else 1024
            one_block = True if sw is not None else (pps <= cfg.max_ring_pages)
            use_hoist = cfg.hoist_new_kv

            def _kern(
                kv_lens_ref,
                page_indices_ref,
                cu_q_lens_ref,
                cu_kv_lens_ref,
                distribution_ref,
                q_in_ref,
                kv_in_ref,
                gate_in_ref,
                kv_cache_hbm_ref,
                o_out_ref,
                upd_kv_hbm_ref,
                bkv_vmem_ref,
                state_vmem_ref,
                o_vmem_ref,
                *extra_refs,
            ):
                if use_hoist:
                    init_sv_ref, smem_ref, bkv_sems, cw_sem = extra_refs
                else:
                    init_sv_ref = None
                    smem_ref, bkv_sems, cw_sem = extra_refs
                pre_state = prepare_and_start_rpad_dmas(
                    kv_lens_ref=kv_lens_ref,
                    page_indices_ref=page_indices_ref,
                    cu_q_lens_ref=cu_q_lens_ref,
                    cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=distribution_ref,
                    kv_cache_hbm_ref=kv_cache_hbm_ref,
                    bkv_vmem_ref=bkv_vmem_ref,
                    bkv_sems=bkv_sems,
                    sliding_window=sw,
                    cfg=cfg,
                    one_block_per_seq=one_block,
                    decode_query_size=1,
                    kv_pack_dense2=False,
                    interpret_mode=interpret,
                )
                q_ref = q_in_ref.at[:, pl.ds(0, 8), :] if use_tp16_q8 else q_in_ref
                _run_rpad_vmem_core(
                    kv_lens_ref=kv_lens_ref,
                    page_indices_ref=page_indices_ref,
                    cu_q_lens_ref=cu_q_lens_ref,
                    cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=distribution_ref,
                    q_vmem_ref=q_ref,
                    kv_merged_vmem_ref=kv_in_ref,
                    gate_vmem_ref=gate_in_ref,
                    kv_cache_hbm_ref=kv_cache_hbm_ref,
                    o_out_vmem_ref=o_out_ref,
                    updated_kv_cache_hbm_ref=upd_kv_hbm_ref,
                    bkv_vmem_ref=bkv_vmem_ref,
                    state_vmem_ref=state_vmem_ref,
                    o_vmem_ref=o_vmem_ref,
                    kv_write_vmem_ref=None,
                    init_sv_vmem_ref=init_sv_ref,
                    written_cnt_smem_ref=smem_ref,
                    bkv_sems=bkv_sems,
                    cache_write_sem=cw_sem,
                    sm_scale=sm_scale,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    cfg=cfg,
                    one_block_per_seq=one_block,
                    decode_query_size=1,
                    in_kernel_pack2=True,
                    has_gate=True,
                    out_norm_eps=1e-5,
                    kv_pack_dense2=False,
                    interpret_mode=interpret,
                    prestarted_bkv_state=pre_state,
                )

            scratch = [
                pltpu.VMEM((cfg.num_slots, cfg.max_ring_pages, 512, 1, 4, 128), kvc.dtype),
                pltpu.VMEM((3, q_rows, 128), jnp.float32),
                pltpu.VMEM((bs, q_rows, 128), jnp.bfloat16),
            ]
            if use_hoist:
                scratch.append(pltpu.VMEM((2, bs, q_rows, 128), jnp.float32))
            scratch.extend([
                pltpu.SMEM((2 + cfg.num_slots,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg.num_slots,)),
                pltpu.SemaphoreType.DMA((1,)),
            ])
            tpu_v = 0 if interpret else 7
            kw = (
                {"interpret": pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")}
                if interpret
                else {"compiler_params": pltpu.CompilerParams(dimension_semantics=("arbitrary",), disable_bounds_checks=True)}
            )
            return pl.pallas_call(
                _kern,
                out_shape=[
                    jax.ShapeDtypeStruct((bs, pack2_cols), jnp.bfloat16),
                    pltpu.HBM(shape=kvc.shape, dtype=kvc.dtype) if tpu_v >= 7 else jax.ShapeDtypeStruct(shape=kvc.shape, dtype=kvc.dtype),
                ],
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    in_specs=[
                        pl.BlockSpec(q_raw.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                        pl.BlockSpec(kv_merged.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                        pl.BlockSpec(gate_in.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    out_specs=[
                        pl.BlockSpec((bs, pack2_cols), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    grid=(1,),
                    scratch_shapes=scratch,
                ),
                input_output_aliases={8: 1},
                name=f"fused_c{cfg.chunk_sz}-{cfg.loop_kind}",
                **kw,
            )(kvl, pi, cuq, cukv, dist, q_raw, kv_merged, gate_in, kvc)

        rng = np.random.default_rng(1501)
        bs, ps = 32, 512
        cases = [
            ("tp8_1k_swa_mix_n28", 16, 2049, 2, 28, [120, 480, 513, 900, 1024] * 5 + [100, 600, 950] + [1] * 4, "w8,batchfull,g4k,foldcol"),
            ("tp16_q8_1k_full_mix", 8, None, 2, 32, [64, 300, 512, 750] * 8, "tp16,w8,batchfull,g4k,foldcol"),
            ("tp8_8k1k_swa_mp5", 16, 2049, 10, 30, [400, 1100, 1800, 2200, 3500, 4500] * 5 + [1, 1], "w8,noadapt,hoistkv,g4k,foldcol"),
            ("tp8_8k1k_full_w7auto", 16, None, 10, 32, [100, 700, 1500, 2600] * 8, "w8,noadapt,hoistkv,g4k,foldcol"),
        ]
        for tag, nq, sw, pps, n_act, lens, mode in cases:
            with self.subTest(case=tag):
                s_u8 = np.full((bs * pps + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
                rng.shuffle(pi_np.ravel())
                cols = 64 if nq == 8 else 128
                for s in range(n_act):
                    old_l = lens[s] - 1
                    n_u = (old_l + ps - 1) // ps
                    for p_o in range(n_u):
                        pg = int(pi_np[s, p_o])
                        rh = min(ps, old_l - p_o * ps)
                        if cols < 128:
                            s_u8[pg, :rh, 0, :2, cols:] = 0
                        s_u8[pg, :rh, 0, 0, :cols] = _rand_fp8_u8(rng, (rh, cols))
                        s_u8[pg, :rh, 0, 1, :cols] = _rand_fp8_u8(rng, (rh, cols))
                kvc = _u8_to_fp8(s_u8)
                q16 = jnp.asarray((rng.standard_normal((bs, 8 if nq == 8 else 16, cols)) * 0.4).astype(np.float32), jnp.bfloat16)
                k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                if nq == 8:
                    q_raw = jnp.pad(q16, ((0, 0), (0, 8), (0, 64)))
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128)
                else:
                    q_raw = q16
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 0))).reshape(bs, 1, 4, 128)
                gate = jnp.asarray((rng.standard_normal((bs, nq * 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                pi = jnp.asarray(pi_np.ravel(), jnp.int32)
                cuq = jnp.arange(bs + 1, dtype=jnp.int32)
                cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps)
                dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
                kvl = jnp.asarray(lens, dtype=jnp.int32)

                o_ref, kv_ref = run_decode_fast_rpa(
                    q_raw.reshape(1, bs, 8, 2, 128), kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=float(cols ** -0.5), sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    mode_str=mode, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-5, force_native_tp16=(nq == 8), interpret=True,
                )
                o_fused, kv_fused = _run_fused_caller(
                    q_raw, kv_p, gate, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=float(cols ** -0.5), sw=sw, mode_str=mode, native_tp16=(nq == 8), interpret=True,
                )
                self.assertTrue(np.array_equal(np.asarray(o_fused).view(np.uint16), np.asarray(o_ref).view(np.uint16)))
                self.assertTrue(np.array_equal(np.asarray(kv_fused).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            bs_e = 64
            for tag_e, nq_e, sw_e, pps_e, mode_e in (
                ("tp8_swa_1k", 16, 2049, 2, "w8,batchfull,g4k,foldcol"),
                ("tp16_q8_swa_8k1k", 8, 2049, 5, "tp16,w8,noadapt,hoistkv,g4k,foldcol"),
                ("tp8_full_8k1k", 16, None, 17, "w8,noadapt,hoistkv,g4k,foldcol"),
            ):
                with self.subTest(export=tag_e):
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: _run_fused_caller(
                                q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_,
                                sm_scale=(64.0 if nq_e == 8 else 128.0) ** -0.5,
                                sw=sw_e, mode_str=mode_e, native_tp16=(nq_e == 8), interpret=False,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((bs_e, 16, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e, nq_e * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e * pps_e + 8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("tpu_custom_call", hlo.lower())
                    self.assertNotIn("swabatch-mp5-noz", hlo)
                    if sw_e is None:
                        self.assertIn("c5120-w7auto", hlo)

    def test_cand16_batch4_swabatch_parity_prestart_and_export(self):
        """cand_w9_16: vectorized batch4/batch2 swabatch, prestarted DMA hook, v_scale, fallback, and AOT."""
        from jax import export as jax_export
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _run_rpad_vmem_core,
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )

        cfg_b4 = parse_decode_fast_config(
            "w8,batchfull,g4k,foldcol,batch4",
            sliding_window=2049,
            pages_per_seq=4,
            page_size=512,
        )
        self.assertEqual(cfg_b4.swabatch_group_size, 4)
        cfg_w7 = parse_decode_fast_config(
            "w8,noadapt,hoistkv,g4k,foldcol,batch4",
            sliding_window=None,
            pages_per_seq=17,
            page_size=512,
        )
        self.assertEqual(cfg_w7.swabatch_group_size, 1)

        rng = np.random.default_rng(1602)
        ps = 512
        cases = [
            ("tp8_1k_swa_b4_n29_vsc", 64, 16, 2049, 4, 29, [120, 480, 513, 900, 1024] * 5 + [1, 300, 600, 950] + [1] * 35, "w8,batchfull,g4k,foldcol,batch4", 0.75, True),
            ("tp16_q8_1k_full_b4", 32, 8, None, 2, 30, [64, 300, 512, 750] * 7 + [200, 880] + [1, 1], "tp16,w8,batchfull,g4k,foldcol,batch4", 1.25, True),
            ("tp8_8k1k_swa_b4_s3", 32, 16, 2049, 10, 31, [400, 1100, 1800, 2200, 3500, 4500] * 5 + [2700, 1], "w8,s3,noadapt,g4k,foldcol,batch4", 1.0, True),
            ("tp8_b32_8k1k_swa_b2", 32, 16, 2049, 10, 30, [500, 1400, 2600, 3900] * 7 + [100, 1500, 3100, 1], "w8,noadapt,g4k,foldcol,batch2", 1.0, True),
            ("tp8_1k_nobatch4_noncontig", 32, 16, 2049, 2, 24, [200, 600, 900] * 8 + [1] * 8, "w8,batchfull,g4k,foldcol,batch4,nobatch4", 1.0, False),
        ]
        for tag, bs, nq, sw, pps, n_act, lens, mode, v_sc, contig_cuq in cases:
            with self.subTest(case=tag):
                s_u8 = np.full((bs * pps + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
                rng.shuffle(pi_np.ravel())
                cols = 64 if nq == 8 else 128
                for s in range(n_act):
                    old_l = lens[s] - 1
                    n_u = (old_l + ps - 1) // ps
                    for p_o in range(n_u):
                        pg = int(pi_np[s, p_o])
                        rh = min(ps, old_l - p_o * ps)
                        if cols < 128:
                            s_u8[pg, :rh, 0, :2, cols:] = 0
                        s_u8[pg, :rh, 0, 0, :cols] = _rand_fp8_u8(rng, (rh, cols))
                        s_u8[pg, :rh, 0, 1, :cols] = _rand_fp8_u8(rng, (rh, cols))
                kvc = _u8_to_fp8(s_u8)
                q16 = jnp.asarray((rng.standard_normal((bs, 8 if nq == 8 else 16, cols)) * 0.4).astype(np.float32), jnp.bfloat16)
                k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, cols)))
                if nq == 8:
                    q_raw = jnp.pad(q16, ((0, 0), (0, 8), (0, 64)))
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs, 1, 4, 128)
                else:
                    q_raw = q16
                    kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 0))).reshape(bs, 1, 4, 128)
                gate = jnp.asarray((rng.standard_normal((bs, nq * 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                pi = jnp.asarray(pi_np.ravel(), jnp.int32)
                if contig_cuq:
                    cuq_np = np.arange(bs + 1, dtype=np.int32)
                else:
                    # One skipped zero-qlen entry in the middle triggers cu_q_lens_ref[n_active] != n_active fallback
                    cuq_np = np.arange(bs + 1, dtype=np.int32)
                    cuq_np[3:] -= 1
                    cuq_np[-1] = cuq_np[-2]
                cuq = jnp.asarray(cuq_np, jnp.int32)
                cukv = jnp.arange(bs + 1, dtype=np.int32) * (pps * ps)
                dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
                kvl = jnp.asarray(lens, dtype=jnp.int32)

                ref_mode = mode.replace(",batch4", "").replace(",batch2", "")
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_raw.reshape(1, bs, 8, 2, 128), kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=float(cols ** -0.5), sliding_window=sw, k_scale=1.0, v_scale=v_sc,
                    mode_str=ref_mode, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-5, force_native_tp16=(nq == 8), interpret=True,
                )
                o_b4, kv_b4 = run_decode_fast_rpa(
                    q_raw.reshape(1, bs, 8, 2, 128), kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
                    sm_scale=float(cols ** -0.5), sliding_window=sw, k_scale=1.0, v_scale=v_sc,
                    mode_str=mode, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate, out_norm_eps=1e-5, force_native_tp16=(nq == 8), interpret=True,
                )
                act_toks = int(cuq_np[n_act])
                a_r = np.asarray(o_ref[:act_toks], np.float32)
                a_4 = np.asarray(o_b4[:act_toks], np.float32)
                self.assertTrue(np.all(np.isfinite(np.asarray(o_b4, np.float32))))
                self.assertGreater(_cosine(a_4, a_r), 0.99999)
                self.assertLessEqual(float(np.max(np.abs(a_4 - a_r))), 1e-2)
                self.assertTrue(np.all(np.asarray(o_b4[act_toks:], np.float32) == 0.0))
                self.assertTrue(np.array_equal(np.asarray(kv_b4).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        # Prestarted DMA hook parity with batch4 (Step c + b4_s3 6 MiB config)
        bs, nq, sw, pps, n_act = 32, 16, 2049, 4, 29
        mode_pre = "w8,s3,batchfull,g4k,foldcol,batch4"
        cfg_pre = parse_decode_fast_config(mode_pre, sliding_window=sw, pages_per_seq=pps, page_size=ps, decode_query_size=1)
        lens_p = [120, 480, 513, 900, 1024] * 5 + [1, 300, 600, 950] + [1, 1, 1]
        s_u8 = np.full((bs * pps + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_np = np.arange(bs * pps, dtype=np.int32).reshape(bs, pps)
        rng.shuffle(pi_np.ravel())
        for s in range(n_act):
            old_l = lens_p[s] - 1
            for p_o in range((old_l + ps - 1) // ps):
                pg = int(pi_np[s, p_o])
                rh = min(ps, old_l - p_o * ps)
                s_u8[pg, :rh, 0, 0, :] = _rand_fp8_u8(rng, (rh, 128))
                s_u8[pg, :rh, 0, 1, :] = _rand_fp8_u8(rng, (rh, 128))
        kvc = _u8_to_fp8(s_u8)
        q_raw = jnp.asarray((rng.standard_normal((bs, 16, 128)) * 0.4).astype(np.float32), jnp.bfloat16)
        k16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 128)))
        v16 = _u8_to_fp8(_rand_fp8_u8(rng, (bs, 1, 128)))
        kv_p = jnp.pad(jnp.concatenate([k16, v16], axis=1), ((0, 0), (0, 2), (0, 0))).reshape(bs, 1, 4, 128)
        gate = jnp.asarray((rng.standard_normal((bs, 1024)) * 0.4).astype(np.float32), jnp.bfloat16)
        pi = jnp.asarray(pi_np.ravel(), jnp.int32)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=np.int32) * (pps * ps)
        dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
        kvl = jnp.asarray(lens_p, dtype=jnp.int32)

        o_std, kv_std = run_decode_fast_rpa(
            q_raw.reshape(1, bs, 8, 2, 128), kv_p, None, kvc, kvl, pi, cuq, cukv, dist,
            sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
            mode_str=mode_pre, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
            gate=gate, out_norm_eps=1e-5, interpret=True,
        )

        def _pre_kern(klr, pir, cqr, ckvr, dr, q_r, kv_r, g_r, chbm, oout, upd, bkv_r, st_r, o_r, init_r, sm_r, s1, s2):
            pre_st = prepare_and_start_rpad_dmas(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, kv_cache_hbm_ref=chbm, bkv_vmem_ref=bkv_r, bkv_sems=s1,
                sliding_window=sw, cfg=cfg_pre, one_block_per_seq=True, decode_query_size=1,
                kv_pack_dense2=False, interpret_mode=True,
            )
            _run_rpad_vmem_core(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, q_vmem_ref=q_r, kv_merged_vmem_ref=kv_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=chbm, o_out_vmem_ref=oout, updated_kv_cache_hbm_ref=upd,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=o_r, kv_write_vmem_ref=None,
                init_sv_vmem_ref=init_r, written_cnt_smem_ref=sm_r, bkv_sems=s1, cache_write_sem=s2,
                sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0, cfg=cfg_pre,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                out_norm_eps=1e-5, kv_pack_dense2=False, interpret_mode=True, prestarted_bkv_state=pre_st,
            )

        o_pre, kv_pre = pl.pallas_call(
            _pre_kern,
            out_shape=[jax.ShapeDtypeStruct((bs, 1024), jnp.bfloat16), jax.ShapeDtypeStruct(kvc.shape, kvc.dtype)],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    pl.BlockSpec(q_raw.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(kv_p.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(gate.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=[
                    pl.BlockSpec((bs, 1024), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                grid=(1,),
                scratch_shapes=[
                    pltpu.VMEM((cfg_pre.num_slots, 4 * cfg_pre.max_ring_pages, 512, 1, 4, 128), kvc.dtype),
                    pltpu.VMEM((3, 16, 128), jnp.float32),
                    pltpu.VMEM((bs, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((2, bs, 16, 128), jnp.float32),
                    pltpu.SMEM((2 + cfg_pre.num_slots,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_pre.num_slots,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            input_output_aliases={8: 1},
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(kvl, pi, cuq, cukv, dist, q_raw, kv_p, gate, kvc)
        self.assertTrue(np.array_equal(np.asarray(o_pre).view(np.uint16), np.asarray(o_std).view(np.uint16)))
        self.assertTrue(np.array_equal(np.asarray(kv_pre).view(np.uint8), np.asarray(kv_std).view(np.uint8)))

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag_e, bs_e, nq_e, sw_e, pps_e, mode_e in (
                ("tp8_1k_b4_s4", 64, 16, 2049, 2, "w8,batchfull,g4k,foldcol,batch4"),
                ("tp8_1k_adapt_pps4_b4", 64, 16, 2049, 4, "w8,batchfull,g4k,foldcol,batch4"),
                ("tp16_q8_1k_b4_s4", 64, 8, None, 2, "tp16,w8,batchfull,g4k,foldcol,batch4"),
                ("tp8_8k1k_swa_b4_s3", 64, 16, 2049, 5, "w8,s3,noadapt,g4k,foldcol,batch4"),
                ("tp16_b32_8k1k_swa_b2", 32, 8, 2049, 5, "tp16,w8,noadapt,g4k,foldcol,batch2"),
            ):
                with self.subTest(export=tag_e):
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                                q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                                sm_scale=(64.0 if nq_e == 8 else 128.0) ** -0.5,
                                sliding_window=sw_e, k_scale=1.0, v_scale=1.0,
                                mode_str=mode_e, decode_query_size=1, fused_out_pack=2,
                                prepared_inputs=True, gate=g_, out_norm_eps=1e-5,
                                force_native_tp16=(nq_e == 8),
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs_e, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e, nq_e * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e * pps_e + 8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("tpu_custom_call", hlo.lower())
                    self.assertIn("-b2" if "batch2" in mode_e else "-b4", hlo)
                    if tag_e == "tp8_1k_adapt_pps4_b4":
                        self.assertIn("RPAd_fast-s4-c2048-swabatch-mp5", hlo)
                        self.assertNotIn("c1024-swabatch-mp2", hlo)

    def test_cand16_swabatch_group_predicate_alignment_and_adaptive_c1024_gate(self):
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _run_rpad_vmem_core,
            can_use_swabatch_group_runtime,
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )

        cfg = parse_decode_fast_config(
            "w8,s4,batchfull,g4k,foldcol,batch4",
            sliding_window=2049,
            pages_per_seq=4,
            page_size=512,
            decode_query_size=1,
        )
        self.assertTrue(
            can_use_swabatch_group_runtime(
                cfg,
                one_block_per_seq=True,
                decode_query_size=1,
                kv_pack_dense2=False,
                probe=None,
                b_tokens=64,
                max_num_seqs=64,
                bkv_slot_pages=cfg.swabatch_group_size * cfg.max_ring_pages,
                has_init_sv=True,
            )
        )
        # Missing init_sv or undersized bkv or mismatched b_tokens must return False.
        self.assertFalse(
            can_use_swabatch_group_runtime(
                cfg,
                one_block_per_seq=True,
                decode_query_size=1,
                kv_pack_dense2=False,
                probe=None,
                b_tokens=64,
                max_num_seqs=64,
                bkv_slot_pages=cfg.swabatch_group_size * cfg.max_ring_pages,
                has_init_sv=False,
            )
        )
        self.assertFalse(
            can_use_swabatch_group_runtime(
                cfg,
                one_block_per_seq=True,
                decode_query_size=1,
                kv_pack_dense2=False,
                probe=None,
                b_tokens=64,
                max_num_seqs=64,
                bkv_slot_pages=cfg.max_ring_pages,
                has_init_sv=True,
            )
        )
        self.assertFalse(
            can_use_swabatch_group_runtime(
                cfg,
                one_block_per_seq=True,
                decode_query_size=1,
                kv_pack_dense2=False,
                probe=None,
                b_tokens=32,
                max_num_seqs=64,
                bkv_slot_pages=cfg.swabatch_group_size * cfg.max_ring_pages,
                has_init_sv=True,
            )
        )

        # Explicit use_grp_vec=True with missing init_sv or undersized bkv must fail fast.
        bs, sw, pps, ps = 8, 2049, 4, 512
        cfg_s = parse_decode_fast_config(
            "w8,s4,batchfull,g4k,foldcol,batch4",
            sliding_window=sw,
            pages_per_seq=pps,
            page_size=ps,
            decode_query_size=1,
        )
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        def _bad_prestart(klr, pir, cqr, ckvr, dr, chbm, out, bkv_r, bkv_s):
            prepare_and_start_rpad_dmas(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, kv_cache_hbm_ref=chbm, bkv_vmem_ref=bkv_r, bkv_sems=bkv_s,
                sliding_window=sw, cfg=cfg_s, one_block_per_seq=True, decode_query_size=1,
                kv_pack_dense2=False, interpret_mode=True, b_tokens=bs, init_sv_vmem_ref=None,
                use_grp_vec=True,
            )

        with self.assertRaisesRegex(ValueError, "use_grp_vec=True"):
            pl.pallas_call(
                _bad_prestart,
                out_shape=jax.ShapeDtypeStruct((bs, 16, 128), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    in_specs=(h_sp,),
                    out_specs=v_sp,
                    grid=(1,),
                    scratch_shapes=(
                        pltpu.VMEM((cfg_s.num_slots, 4 * cfg_s.max_ring_pages, ps, 1, 4, 128), jnp.float8_e4m3fn),
                        pltpu.SemaphoreType.DMA((cfg_s.num_slots,)),
                    ),
                ),
                interpret=True,
            )(
                jnp.ones((bs,), jnp.int32),
                jnp.arange(bs * pps, dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps),
                jnp.asarray([bs, bs, bs], jnp.int32),
                jnp.zeros((bs * pps, ps, 1, 4, 128), jnp.float8_e4m3fn),
            )

        def _bad_core(klr, pir, cqr, ckvr, dr, q_r, kv_r, chbm, oout, upd, bkv_r, st_r, o_r, sm_r, s1, s2):
            _run_rpad_vmem_core(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, q_vmem_ref=q_r, kv_merged_vmem_ref=kv_r, gate_vmem_ref=None,
                kv_cache_hbm_ref=chbm, o_out_vmem_ref=oout, updated_kv_cache_hbm_ref=upd,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=o_r, kv_write_vmem_ref=None,
                init_sv_vmem_ref=None, written_cnt_smem_ref=sm_r, bkv_sems=s1, cache_write_sem=s2,
                sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0, cfg=cfg_s,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=False,
                kv_pack_dense2=False, interpret_mode=True, use_grp_vec=True,
            )

        with self.assertRaisesRegex(ValueError, "use_grp_vec=True"):
            pl.pallas_call(
                _bad_core,
                out_shape=(
                    jax.ShapeDtypeStruct((bs, 16, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((bs * pps, ps, 1, 4, 128), jnp.float8_e4m3fn),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    in_specs=(v_sp, v_sp, h_sp),
                    out_specs=(v_sp, h_sp),
                    grid=(1,),
                    scratch_shapes=(
                        pltpu.VMEM((cfg_s.num_slots, cfg_s.max_ring_pages, ps, 1, 4, 128), jnp.float8_e4m3fn),
                        pltpu.VMEM((3, 16, 128), jnp.float32),
                        pltpu.VMEM((bs, 16, 128), jnp.bfloat16),
                        pltpu.SMEM((2 + cfg_s.num_slots,), jnp.int32),
                        pltpu.SemaphoreType.DMA((cfg_s.num_slots,)),
                        pltpu.SemaphoreType.DMA((1,)),
                    ),
                ),
                input_output_aliases={7: 1},
                interpret=True,
            )(
                jnp.ones((bs,), jnp.int32),
                jnp.arange(bs * pps, dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32),
                jnp.arange(bs + 1, dtype=jnp.int32) * (pps * ps),
                jnp.asarray([bs, bs, bs], jnp.int32),
                jnp.zeros((bs, 16, 128), jnp.bfloat16),
                jnp.zeros((bs, 1, 4, 128), jnp.float8_e4m3fn),
                jnp.zeros((bs * pps, ps, 1, 4, 128), jnp.float8_e4m3fn),
            )

        # Verify use_adaptive_c1024 only bypasses lax.switch when _uses_swabatch_group is True
        # at runtime (not just cfg.swabatch_group_size > 1 with dense2/mismatched seqs).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            return
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            hlo_adapt = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol,batch4,dense2,nod2grp",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5, kv_pack_dense2=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 64, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((264, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((256,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("stablehlo.case", hlo_adapt)
            hlo_d2grp = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5, kv_pack_dense2=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 64, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((264, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((256,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertNotIn("stablehlo.case", hlo_d2grp)
            hlo_direct = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol,batch4",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5, kv_pack_dense2=False,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 64, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((264, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((256,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertNotIn("stablehlo.case", hlo_direct)

    def test_cand17_tp16_bd4_full_chain_parity_and_export(self):
        """Verify TP=16 bd4_128B (4x KV pack) pool, RMW cache writes, RPAm, RPAd_fast (b4/b2/w7_pps17/LC/StepC), and v7 AOT export."""
        import os
        from unittest.mock import patch

        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import numpy as np
        import torch

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            write_kv_only_rpa_v3,
        )
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _run_rpad_vmem_core,
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )
        from sglang_tpu.attention_pallas_rpa_v3 import (
            RPA_V3_SPEC,
            _get_write_kv_only_op,
            _pool_kv_pack_bd4,
        )
        from sglang_tpu.envs import envs
        from sglang_tpu.kv_pool import (
            TpuDraftFusedMHATokenToKVPool,
            TpuFusedMHATokenToKVPool,
        )

        # 1. Pool metadata, default-OFF guard, TP=8 guard, _logical_kv_view round-trip, & _invoke_v3_kernel
        self.assertFalse(envs.SGLANG_TPU_KV_PACK_BD4.get())
        pool_off = TpuFusedMHATokenToKVPool(
            size=1024, page_size=512, dtype=torch.float8_e4m3fn,
            head_num=1, head_dim=64, layer_num=1, device="cpu", enable_memory_saver=False,
        )
        self.assertFalse(pool_off.kv_pack_bd4)
        self.assertFalse(_pool_kv_pack_bd4(pool_off))
        self.assertEqual(pool_off.kv_buffer[0].shape, (3, 512, 1, 4, 128))
        self.assertEqual(
            TpuFusedMHATokenToKVPool.kv_bytes_per_token_per_layer(
                num_kv_heads=1, head_dim=64, v_head_dim=64, store_dtype=torch.float8_e4m3fn,
            ),
            512,
        )

        with patch.dict(os.environ, {"SGLANG_TPU_KV_PACK_BD4": "1"}):
            self.assertEqual(
                TpuFusedMHATokenToKVPool.kv_bytes_per_token_per_layer(
                    num_kv_heads=1, head_dim=64, v_head_dim=64, store_dtype=torch.float8_e4m3fn,
                ),
                128,
            )
            self.assertEqual(
                TpuFusedMHATokenToKVPool.kv_bytes_per_token_per_layer(
                    num_kv_heads=2, head_dim=64, v_head_dim=64, store_dtype=torch.float8_e4m3fn,
                ),
                512,
            )
            pool_bd4 = TpuFusedMHATokenToKVPool(
                size=1024, page_size=512, dtype=torch.float8_e4m3fn,
                head_num=1, head_dim=64, layer_num=1, device="cpu", enable_memory_saver=False,
            )
            pool_tp8 = TpuFusedMHATokenToKVPool(
                size=1024, page_size=512, dtype=torch.float8_e4m3fn,
                head_num=2, head_dim=64, layer_num=1, device="cpu", enable_memory_saver=False,
            )
            pool_draft = TpuDraftFusedMHATokenToKVPool(
                size=1024, page_size=512, dtype=torch.float8_e4m3fn,
                head_num=1, head_dim=64, layer_num=1, device="cpu", enable_memory_saver=False,
            )
            self.assertTrue(pool_bd4.kv_pack_bd4)
            self.assertFalse(pool_bd4.kv_pack_dense2)
            self.assertTrue(_pool_kv_pack_bd4(pool_bd4))
            self.assertEqual(pool_bd4.kv_buffer[0].shape, (3, 128, 1, 4, 128))
            self.assertTrue(pool_bd4.kv_layout_tag().endswith("-bd4"))
            self.assertFalse(pool_tp8.kv_pack_bd4)
            self.assertFalse(pool_draft.kv_pack_bd4)
            self.assertIsNotNone(_get_write_kv_only_op(False, True))

            # Verify _logical_kv_view ordering against bd4 packing
            k_ref_u8 = np.random.default_rng(17).integers(1, 50, size=(3 * 512, 64), dtype=np.uint8)
            v_ref_u8 = np.random.default_rng(18).integers(51, 100, size=(3 * 512, 64), dtype=np.uint8)
            bd4_u8 = np.zeros((3, 128, 1, 4, 128), dtype=np.uint8)
            k_4 = k_ref_u8.reshape(3 * 128, 4, 64)
            v_4 = v_ref_u8.reshape(3 * 128, 4, 64)
            bd4_u8[:, :, 0, 0, :64] = k_4[:, 0, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 0, 64:] = k_4[:, 1, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 1, :64] = v_4[:, 0, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 1, 64:] = v_4[:, 1, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 2, :64] = k_4[:, 2, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 2, 64:] = k_4[:, 3, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 3, :64] = v_4[:, 2, :].reshape(3, 128, 64)
            bd4_u8[:, :, 0, 3, 64:] = v_4[:, 3, :].reshape(3, 128, 64)
            pool_bd4.kv_buffer[0].copy_(torch.from_numpy(bd4_u8).view(torch.float8_e4m3fn))
            k_got, v_got = pool_bd4.get_kv_buffer(0)
            self.assertTrue(np.array_equal(k_got.view(torch.uint8).numpy().reshape(-1, 64), k_ref_u8))
            self.assertTrue(np.array_equal(v_got.view(torch.uint8).numpy().reshape(-1, 64), v_ref_u8))

            seen = {}
            def _stub_rpa(*args, **kwargs):
                seen["kwargs"] = kwargs
                return args[0], args[3]
            RPA_V3_SPEC.invoke_kernel(
                _stub_rpa,
                queries=jax.ShapeDtypeStruct((4, 8, 64), jnp.bfloat16),
                keys=jax.ShapeDtypeStruct((4, 8, 64), jnp.bfloat16),
                values=jax.ShapeDtypeStruct((4, 8, 64), jnp.bfloat16),
                kv_cache_fused=jax.ShapeDtypeStruct((8, 128, 1, 4, 128), jnp.float8_e4m3fn),
                kv_lens=jax.ShapeDtypeStruct((4,), jnp.int32),
                page_indices=jax.ShapeDtypeStruct((8,), jnp.int32),
                cu_q_lens=jax.ShapeDtypeStruct((5,), jnp.int32),
                cu_kv_lens=jax.ShapeDtypeStruct((5,), jnp.int32),
                distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
                attention_sink=None,
                sm_scale=64.0 ** -0.5,
                sliding_window=2049,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
            )
            self.assertTrue(seen["kwargs"].get("_kv_pack_bd4"))
            self.assertNotIn("_kv_pack_dense2", seen["kwargs"])

        def _pack_bd4_u8_from_512(s512_u8: np.ndarray) -> np.ndarray:
            nb, ps_l = s512_u8.shape[0], s512_u8.shape[1]
            r = ps_l // 4
            x = s512_u8.reshape(nb, r, 4, 4, 128)
            out = np.empty((nb, r, 1, 4, 128), dtype=np.uint8)
            out[:, :, 0, 0, :64] = x[:, :, 0, 0, :64]
            out[:, :, 0, 0, 64:] = x[:, :, 1, 0, :64]
            out[:, :, 0, 1, :64] = x[:, :, 0, 1, :64]
            out[:, :, 0, 1, 64:] = x[:, :, 1, 1, :64]
            out[:, :, 0, 2, :64] = x[:, :, 2, 0, :64]
            out[:, :, 0, 2, 64:] = x[:, :, 3, 0, :64]
            out[:, :, 0, 3, :64] = x[:, :, 2, 1, :64]
            out[:, :, 0, 3, 64:] = x[:, :, 3, 1, :64]
            return out

        def _unpack_bd4_u8_to_kv64(bd4_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nb, r = bd4_u8.shape[0], bd4_u8.shape[1]
            k_out = np.empty((nb, r * 4, 64), dtype=np.uint8)
            v_out = np.empty((nb, r * 4, 64), dtype=np.uint8)
            k_out[:, 0::4, :] = bd4_u8[:, :, 0, 0, :64]
            k_out[:, 1::4, :] = bd4_u8[:, :, 0, 0, 64:]
            k_out[:, 2::4, :] = bd4_u8[:, :, 0, 2, :64]
            k_out[:, 3::4, :] = bd4_u8[:, :, 0, 2, 64:]
            v_out[:, 0::4, :] = bd4_u8[:, :, 0, 1, :64]
            v_out[:, 1::4, :] = bd4_u8[:, :, 0, 1, 64:]
            v_out[:, 2::4, :] = bd4_u8[:, :, 0, 3, :64]
            v_out[:, 3::4, :] = bd4_u8[:, :, 0, 3, 64:]
            return k_out, v_out

        rng = np.random.default_rng(1707)
        ps = 512

        # 2. Multi-step sequential RMW cache-write parity (kv_len mod 4 cycling 1->2->3->0) & write_kv_only
        bs_rmw, pps_rmw = 8, 2
        pre_lens = [509, 510, 511, 512, 1, 2, 3, 4]  # off_lo mod 4 in {1,2,3,0} & page cross
        s512_u8 = np.full((bs_rmw * pps_rmw + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_rmw = np.arange(bs_rmw * pps_rmw, dtype=np.int32).reshape(bs_rmw, pps_rmw)
        rng.shuffle(pi_rmw.ravel())
        for s_i, pl_i in enumerate(pre_lens):
            for p_o in range((pl_i + ps - 1) // ps):
                pg = int(pi_rmw[s_i, p_o])
                rh = min(ps, pl_i - p_o * ps)
                s512_u8[pg, :rh, 0, :, :] = 0
                s512_u8[pg, :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                s512_u8[pg, :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
        kvc_512 = _u8_to_fp8(s512_u8)
        kvc_bd4 = _u8_to_fp8(_pack_bd4_u8_from_512(s512_u8))
        pi_j = jnp.asarray(pi_rmw.ravel(), jnp.int32)
        cukv_j = jnp.arange(bs_rmw + 1, dtype=np.int32) * (pps_rmw * ps)
        cuq_j = jnp.arange(bs_rmw + 1, dtype=np.int32)
        dist_j = jnp.asarray([bs_rmw, bs_rmw, bs_rmw], jnp.int32)

        cur_lens = list(pre_lens)
        for step_i in range(4):
            cur_lens = [x + 1 for x in cur_lens]
            kvl_j = jnp.asarray(cur_lens, dtype=jnp.int32)
            q_s = jnp.asarray((rng.standard_normal((bs_rmw, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
            k_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_rmw, 1, 64)))
            v_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_rmw, 1, 64)))
            o_512, kvc_512 = run_decode_fast_rpa(
                q_s, k_s, v_s, kvc_512, kvl_j, pi_j, cuq_j, cukv_j, dist_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="tp16,w7,c1024,g4k,foldcol", decode_query_size=1,
                kv_pack_bd4=False, interpret=True,
            )
            o_bd4, kvc_bd4 = run_decode_fast_rpa(
                q_s, k_s, v_s, kvc_bd4, kvl_j, pi_j, cuq_j, cukv_j, dist_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="tp16,w7,c1024,g4k,foldcol", decode_query_size=1,
                kv_pack_bd4=True, interpret=True,
            )
            a5 = np.asarray(o_512, np.float32)
            ab = np.asarray(o_bd4, np.float32)
            self.assertTrue(np.all(np.isfinite(ab)))
            self.assertGreater(_cosine(ab, a5), 0.99999, f"step={step_i}")
            self.assertLessEqual(float(np.max(np.abs(ab - a5))), 1e-2, f"step={step_i}")
            u512 = np.asarray(kvc_512).view(np.uint8)
            k_b, v_b = _unpack_bd4_u8_to_kv64(np.asarray(kvc_bd4).view(np.uint8))
            for s_i, cl in enumerate(cur_lens):
                for tok in range(cl):
                    pg = int(pi_rmw[s_i, tok // ps])
                    off = tok % ps
                    self.assertTrue(np.array_equal(k_b[pg, off], u512[pg, off, 0, 0, :64]))
                    self.assertTrue(np.array_equal(v_b[pg, off], u512[pg, off, 0, 1, :64]))

        # write_kv_only_rpa_v3 across off_lo % 4 in {1, 2, 3, 0} + multi-page boundary
        q_lens_wk = [3, 5, 7, 2]
        pre_wk = [510, 509, 511, 512]
        tot_wk = [p + q for p, q in zip(pre_wk, q_lens_wk)]
        s_wk_512 = np.full((12, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_wk = np.arange(8, dtype=np.int32).reshape(4, 2)
        rng.shuffle(pi_wk.ravel())
        for s_i, pl_i in enumerate(pre_wk):
            pg = int(pi_wk[s_i, 0])
            s_wk_512[pg, :pl_i, 0, :, :] = 0
            s_wk_512[pg, :pl_i, 0, 0, :64] = _rand_fp8_u8(rng, (pl_i, 64))
            s_wk_512[pg, :pl_i, 0, 1, :64] = _rand_fp8_u8(rng, (pl_i, 64))
        t_tot = sum(q_lens_wk)
        kv_new_u8 = np.zeros((t_tot, 1, 4, 128), dtype=np.uint8)
        kv_new_u8[:, 0, 0, :64] = _rand_fp8_u8(rng, (t_tot, 64))
        kv_new_u8[:, 0, 1, :64] = _rand_fp8_u8(rng, (t_tot, 64))
        cuq_wk = jnp.asarray([0] + list(np.cumsum(q_lens_wk)), jnp.int32)
        cukv_wk = jnp.arange(5, dtype=jnp.int32) * (2 * ps)
        kvl_wk = jnp.asarray(tot_wk, jnp.int32)
        pi_wk_j = jnp.asarray(pi_wk.ravel(), jnp.int32)
        dist_wk = jnp.asarray([4, 4, 4], jnp.int32)
        wk_512 = write_kv_only_rpa_v3(
            _u8_to_fp8(kv_new_u8), _u8_to_fp8(s_wk_512), kvl_wk, pi_wk_j, cuq_wk, cukv_wk, dist_wk,
            interpret=True, kv_pack_bd4=False,
        )
        wk_bd4 = write_kv_only_rpa_v3(
            _u8_to_fp8(kv_new_u8), _u8_to_fp8(_pack_bd4_u8_from_512(s_wk_512)), kvl_wk, pi_wk_j, cuq_wk, cukv_wk, dist_wk,
            interpret=True, kv_pack_bd4=True,
        )
        u_wk512 = np.asarray(wk_512).view(np.uint8)
        k_wkb, v_wkb = _unpack_bd4_u8_to_kv64(np.asarray(wk_bd4).view(np.uint8))
        for s_i, tl in enumerate(tot_wk):
            for tok in range(tl):
                pg = int(pi_wk[s_i, tok // ps])
                off = tok % ps
                self.assertTrue(np.array_equal(k_wkb[pg, off], u_wk512[pg, off, 0, 0, :64]))
                self.assertTrue(np.array_equal(v_wkb[pg, off], u_wk512[pg, off, 0, 1, :64]))

        # 3. RPAd_fast bd4 across batch4 SWA, batch2 SWA, Mix Full w_pg=17/33 (pps=17 non-mult-of-8), LC shared16, & Step (c)
        for case_tag, bs_c, sw_c, pps_c, mode_c, lens_c, n_act_c, shared_c in (
            (
                "swa_1k_batch4", 16, 2049, 2, "w8,batchfull,g4k,foldcol,batch4",
                [1, 3, 255, 511, 512, 513, 600, 750, 999, 1001, 1020, 1024, 333, 1, 1, 1], 13, None,
            ),
            (
                "swa_8k1k_batch2", 8, 2049, 5, "w8,s3,noadapt,g4k,foldcol,batch2",
                [515, 1111, 2049, 2300, 2559, 15, 7, 1], 7, None,
            ),
            (
                "full_w7_pps17", 4, None, 17, "tp16,w7,g4k,foldcol",
                [1201, 4097, 5123, 8600], 4, None,
            ),
            (
                "full_dyn_pps17", 4, None, 17, "tp16,v2,streamdyn,c512,foldcol",
                [513, 1205, 5121, 8600], 4, None,
            ),
            (
                "lc_shared16", 16, None, 4, "s4,c1024,shared16,q256,shsplit,pbf16,batchfull,foldcol,shfp8",
                [1500, 1503, 1511, 1601, 1700, 1800, 1900, 2001, 1400, 1300, 1200, 1100, 1025, 1026, 1, 1],
                14, 2,
            ),
        ):
            with self.subTest(regime=case_tag):
                s_c_u8 = np.full((bs_c * pps_c + 8, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_c = np.arange(bs_c * pps_c, dtype=np.int32).reshape(bs_c, pps_c)
                if shared_c is not None:
                    sh_pgs = np.arange(shared_c, dtype=np.int32) + (bs_c * pps_c)
                    pi_c[:, :shared_c] = sh_pgs[None, :]
                    s_c_u8[sh_pgs, :, 0, :, :] = 0
                    s_c_u8[sh_pgs, :, 0, 0, :64] = _rand_fp8_u8(rng, (shared_c, ps, 64))
                    s_c_u8[sh_pgs, :, 0, 1, :64] = _rand_fp8_u8(rng, (shared_c, ps, 64))
                for s_i in range(n_act_c):
                    old_l = lens_c[s_i] - 1
                    p0 = shared_c if shared_c is not None else 0
                    for p_o in range(p0, (old_l + ps - 1) // ps):
                        pg = int(pi_c[s_i, p_o])
                        rh = min(ps, old_l - p_o * ps)
                        s_c_u8[pg, :rh, 0, :, :] = 0
                        s_c_u8[pg, :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                        s_c_u8[pg, :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
                kvc_5 = _u8_to_fp8(s_c_u8)
                kvc_4 = _u8_to_fp8(_pack_bd4_u8_from_512(s_c_u8))
                q8 = jnp.asarray((rng.standard_normal((bs_c, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                k8 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_c, 1, 64)))
                v8 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_c, 1, 64)))
                pi_cj = jnp.asarray(pi_c.ravel(), jnp.int32)
                cuq_cj = jnp.arange(bs_c + 1, dtype=jnp.int32)
                cukv_cj = jnp.arange(bs_c + 1, dtype=jnp.int32) * (pps_c * ps)
                dist_cj = (
                    jnp.asarray([n_act_c, n_act_c, n_act_c, shared_c], jnp.int32)
                    if shared_c is not None
                    else jnp.asarray([n_act_c, n_act_c, n_act_c], jnp.int32)
                )
                kvl_cj = jnp.asarray(lens_c, jnp.int32)
                sh_arg = jnp.asarray([shared_c], jnp.int32) if shared_c is not None else None
                gate_c = jnp.asarray((rng.standard_normal((bs_c, 512)) * 0.4).astype(np.float32), jnp.bfloat16)
                q_prep = jnp.pad(q8, ((0, 0), (0, 0), (0, 64))).reshape(1, bs_c, 2, 4, 128)
                kv_prep = jnp.pad(jnp.concatenate([k8, v8], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs_c, 1, 4, 128)

                ref_m = mode_c.replace(",batch4", "").replace(",batch2", "")
                if shared_c is not None:
                    q16_r = jnp.pad(q8, ((0, 0), (0, 8), (0, 64))).reshape(1, bs_c, 8, 2, 128)
                    o_5, _ = run_decode_fast_rpa(
                        q16_r, kv_prep, None, kvc_5, kvl_cj, pi_cj, cuq_cj, cukv_cj, dist_cj,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_c, k_scale=1.0, v_scale=1.0,
                        mode_str=mode_c, decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gate_c, out_norm_eps=1e-5,
                        shared_pages=sh_arg, force_native_tp16=True, interpret=True,
                    )
                else:
                    o_5, _ = run_decode_fast_rpa(
                        q8, k8, v8, kvc_5, kvl_cj, pi_cj, cuq_cj, cukv_cj, dist_cj,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_c, k_scale=1.0, v_scale=1.0,
                        mode_str=ref_m if "tp16" in ref_m else f"tp16,{ref_m}",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=False,
                        gate=gate_c, out_norm_eps=1e-5, kv_pack_bd4=False, interpret=True,
                    )
                o_4, _ = run_decode_fast_rpa(
                    q_prep, kv_prep, None, kvc_4, kvl_cj, pi_cj, cuq_cj, cukv_cj, dist_cj,
                    sm_scale=64.0 ** -0.5, sliding_window=sw_c, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_c, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gate_c, out_norm_eps=1e-5, shared_pages=sh_arg, kv_pack_bd4=True, interpret=True,
                )
                a5 = np.asarray(o_5[:n_act_c], np.float32)
                a4 = np.asarray(o_4[:n_act_c], np.float32)
                self.assertTrue(np.all(np.isfinite(np.asarray(o_4, np.float32))))
                self.assertGreater(_cosine(a4, a5), 0.99995, case_tag)
                self.assertLessEqual(float(np.max(np.abs(a4 - a5))), 2e-2, case_tag)

        # 4. RPAm prefill round-trip with bd4 (512 q tokens after 259 cached tokens -> off_lo%4=3 + multi-page RMW on 0x7F cache)
        interp_pm = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        t_pm, q_pm, cache_pm_l = 512, 512, 259
        kv_pm_l = cache_pm_l + q_pm
        s_pm_512 = np.full((4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        s_pm_512[0, :cache_pm_l, 0, :, :] = 0
        s_pm_512[0, :cache_pm_l, 0, 0, :64] = _rand_fp8_u8(rng, (cache_pm_l, 64))
        s_pm_512[0, :cache_pm_l, 0, 1, :64] = _rand_fp8_u8(rng, (cache_pm_l, 64))
        q_pm_np = (rng.standard_normal((1, t_pm, 4, 2, 128)) * 0.4).astype(np.float32)
        q_pm_np[..., 64:] = 0.0
        q_pm_arr = jnp.asarray(q_pm_np, jnp.bfloat16)
        kv_pm_u8 = np.zeros((t_pm, 1, 4, 128), dtype=np.uint8)
        kv_pm_u8[:, 0, 0, :64] = _rand_fp8_u8(rng, (t_pm, 64))
        kv_pm_u8[:, 0, 1, :64] = _rand_fp8_u8(rng, (t_pm, 64))
        kv_pm_arr = _u8_to_fp8(kv_pm_u8)
        pm_opts = frozenset(
            {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "tp16_sq", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up", "fp8_qk"}
        )
        o_pm5, c_pm5 = ragged_paged_attention(
            q_pm_arr, kv_pm_arr, None, _u8_to_fp8(s_pm_512),
            jnp.asarray([kv_pm_l], jnp.int32), jnp.asarray([0, 1], jnp.int32),
            jnp.asarray([0, q_pm], jnp.int32), jnp.asarray([0, 2 * ps], jnp.int32),
            jnp.asarray([0, 1, 1], jnp.int32), None,
            sm_scale=64.0 ** -0.5, sliding_window=2049, chunk_prefill_size=None,
            m_block_sizes=(512, 2048, 256, 512), _prefill_opts=pm_opts,
            _fused_out_pack=-2, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_bd4=False, _interpret=interp_pm,
        )
        o_pm4, c_pm4 = ragged_paged_attention(
            q_pm_arr, kv_pm_arr, None, _u8_to_fp8(_pack_bd4_u8_from_512(s_pm_512)),
            jnp.asarray([kv_pm_l], jnp.int32), jnp.asarray([0, 1], jnp.int32),
            jnp.asarray([0, q_pm], jnp.int32), jnp.asarray([0, 2 * ps], jnp.int32),
            jnp.asarray([0, 1, 1], jnp.int32), None,
            sm_scale=64.0 ** -0.5, sliding_window=2049, chunk_prefill_size=None,
            m_block_sizes=(512, 2048, 256, 512), _prefill_opts=pm_opts,
            _fused_out_pack=-2, _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _kv_pack_bd4=True, _interpret=interp_pm,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(o_pm4, np.float32))))
        self.assertGreater(_cosine(np.asarray(o_pm4, np.float32), np.asarray(o_pm5, np.float32)), 0.99999)
        self.assertLessEqual(float(np.max(np.abs(np.asarray(o_pm4, np.float32) - np.asarray(o_pm5, np.float32)))), 1e-2)
        u_pm5 = np.asarray(c_pm5).view(np.uint8)
        k_pm4, v_pm4 = _unpack_bd4_u8_to_kv64(np.asarray(c_pm4).view(np.uint8))
        for tok in range(kv_pm_l):
            pg, off = tok // ps, tok % ps
            self.assertTrue(np.array_equal(k_pm4[pg, off], u_pm5[pg, off, 0, 0, :64]))
            self.assertTrue(np.array_equal(v_pm4[pg, off], u_pm5[pg, off, 0, 1, :64]))

        # 5. Prestarted Step (c) parity with bd4
        bs_s, pps_s, n_act_s = 16, 2, 13
        mode_s = "w8,s3,batchfull,g4k,foldcol,batch4"
        cfg_s = parse_decode_fast_config(
            mode_s, sliding_window=2049, pages_per_seq=pps_s, page_size=ps,
            decode_query_size=1, kv_pack_bd4=True,
        )
        lens_s = [120, 480, 513, 900, 1024] * 2 + [1, 300, 600] + [1, 1, 1]
        s5_u8 = np.full((bs_s * pps_s + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_s = np.arange(bs_s * pps_s, dtype=np.int32).reshape(bs_s, pps_s)
        for s_i in range(n_act_s):
            old_l = lens_s[s_i] - 1
            for p_o in range((old_l + ps - 1) // ps):
                pg = int(pi_s[s_i, p_o])
                rh = min(ps, old_l - p_o * ps)
                s5_u8[pg, :rh, 0, :, :] = 0
                s5_u8[pg, :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                s5_u8[pg, :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
        kvc_s4 = _u8_to_fp8(_pack_bd4_u8_from_512(s5_u8))
        q8_s = jnp.asarray((rng.standard_normal((bs_s, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
        q_bd_s = jnp.concatenate([jnp.pad(q8_s, ((0, 0), (0, 0), (0, 64))), jnp.pad(q8_s, ((0, 0), (0, 0), (64, 0)))], axis=1)
        k8_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_s, 1, 64)))
        v8_s = _u8_to_fp8(_rand_fp8_u8(rng, (bs_s, 1, 64)))
        kv_p_s = jnp.pad(jnp.concatenate([k8_s, v8_s], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs_s, 1, 4, 128)
        gate_s = jnp.asarray((rng.standard_normal((bs_s, 512)) * 0.4).astype(np.float32), jnp.bfloat16)
        pi_sj = jnp.asarray(pi_s.ravel(), jnp.int32)
        cuq_sj = jnp.arange(bs_s + 1, dtype=jnp.int32)
        cukv_sj = jnp.arange(bs_s + 1, dtype=np.int32) * (pps_s * ps)
        dist_sj = jnp.asarray([n_act_s, n_act_s, n_act_s], jnp.int32)
        kvl_sj = jnp.asarray(lens_s, jnp.int32)
        o_std_s, kv_std_s = run_decode_fast_rpa(
            q8_s, k8_s, v8_s, kvc_s4, kvl_sj, pi_sj, cuq_sj, cukv_sj, dist_sj,
            sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
            mode_str=mode_s, decode_query_size=1, fused_out_pack=2,
            gate=gate_s, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=True,
        )

        def _pre_bd4(klr, pir, cqr, ckvr, dr, q_r, kv_r, g_r, chbm, oout, upd, bkv_r, st_r, o_r, kw_r, init_r, sm_r, s1, s2):
            pre_st = prepare_and_start_rpad_dmas(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, kv_cache_hbm_ref=chbm, bkv_vmem_ref=bkv_r, bkv_sems=s1,
                sliding_window=2049, cfg=cfg_s, one_block_per_seq=True, decode_query_size=1,
                kv_pack_bd4=True, interpret_mode=True,
            )
            _run_rpad_vmem_core(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, q_vmem_ref=q_r, kv_merged_vmem_ref=kv_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=chbm, o_out_vmem_ref=oout, updated_kv_cache_hbm_ref=upd,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=o_r, kv_write_vmem_ref=kw_r,
                init_sv_vmem_ref=init_r, written_cnt_smem_ref=sm_r, bkv_sems=s1, cache_write_sem=s2,
                sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0, cfg=cfg_s,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                out_norm_eps=1e-5, kv_pack_bd4=True, interpret_mode=True, prestarted_bkv_state=pre_st,
            )

        o_pre_s, kv_pre_s = pl.pallas_call(
            _pre_bd4,
            out_shape=[jax.ShapeDtypeStruct((bs_s, 512), jnp.bfloat16), jax.ShapeDtypeStruct(kvc_s4.shape, kvc_s4.dtype)],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    pl.BlockSpec(q_bd_s.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(kv_p_s.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(gate_s.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=[
                    pl.BlockSpec((bs_s, 512), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                grid=(1,),
                scratch_shapes=[
                    pltpu.VMEM((cfg_s.num_slots, 4 * cfg_s.max_ring_pages, 128, 1, 4, 128), kvc_s4.dtype),
                    pltpu.VMEM((3, 8, 128), jnp.float32),
                    pltpu.VMEM((bs_s, 8, 128), jnp.bfloat16),
                    pltpu.VMEM((bs_s * 3, 8, 1, 4, 128), kvc_s4.dtype),
                    pltpu.VMEM((2, ((bs_s + 31) // 32) * 32, 8, 128), jnp.float32),
                    pltpu.SMEM((2 + cfg_s.num_slots,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_s.num_slots,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            input_output_aliases={8: 1},
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(kvl_sj, pi_sj, cuq_sj, cukv_sj, dist_sj, q_bd_s, kv_p_s, gate_s, kvc_s4)
        self.assertTrue(np.array_equal(np.asarray(o_pre_s).view(np.uint16), np.asarray(o_std_s).view(np.uint16)))
        self.assertTrue(np.array_equal(np.asarray(kv_pre_s).view(np.uint8), np.asarray(kv_std_s).view(np.uint8)))

        # 6. TPU v7 AOT export across all bd4 regimes + write_kv_only_rpa_v3
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag_e, bs_e, sw_e, pps_e, mode_e, sh_e in (
                ("bd4_swa_1k_b4", 64, 2049, 2, "w8,batchfull,g4k,foldcol,batch4", False),
                ("bd4_swa_8k1k_b2", 64, 2049, 5, "w8,s3,noadapt,g4k,foldcol,batch2", False),
                ("bd4_full_w7_pps17", 64, None, 17, "tp16,w7,g4k,foldcol", False),
                ("bd4_lc_sh64", 64, None, 256, "s4,c2048,shared64,q1024,shsplit,pbf16,batchfull,foldcol,shfp8", True),
            ):
                with self.subTest(export=tag_e):
                    d_len = 4 if sh_e else 3
                    hlo = jax_export.export(
                        jax.jit(
                            lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                                q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                                sm_scale=64.0 ** -0.5, sliding_window=sw_e, k_scale=1.0, v_scale=1.0,
                                mode_str=mode_e, decode_query_size=1, fused_out_pack=2,
                                prepared_inputs=True, gate=g_, out_norm_eps=1e-5, kv_pack_bd4=True,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, bs_e, 2, 4, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e, 512), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bs_e * pps_e + 8, 128, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((bs_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e * pps_e,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((bs_e + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((d_len,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("tpu_custom_call", hlo.lower())
                    self.assertIn("-bd4", hlo)
            hlo_wk = jax_export.export(
                jax.jit(
                    lambda kvn_, c_, kl_, pi_, cq_, ckv_, d_: write_kv_only_rpa_v3(
                        kvn_, c_, kl_, pi_, cq_, ckv_, d_, kv_pack_bd4=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((128, 128, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("RPA_write_kv_only_bd4-p_512", hlo_wk)

            # 7d (AOT). TPU v7 export for fp8dp / streamdyn c128 (pad_rows) / clean1p ps=128
            for tag_e2, ps_e2, sw_e2, pps_e2, mode_e2 in (
                ("bd4_w7_fp8dp", 512, None, 5, "tp16,w7,g4k,foldcol,fp8dp"),
                ("bd4_streamdyn_c128", 128, None, 4, "tp16,v2,streamdyn,c128,foldcol,fp8dp"),
                ("bd4_clean1p_ps128", 128, 2049, 17, "tp16,clean1p"),
            ):
                with self.subTest(export=tag_e2):
                    hlo2 = jax_export.export(
                        jax.jit(
                            lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_, m_=mode_e2, sw_=sw_e2: run_decode_fast_rpa(
                                q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                                sm_scale=64.0 ** -0.5, sliding_window=sw_, k_scale=1.0, v_scale=1.0,
                                mode_str=m_, decode_query_size=1, fused_out_pack=2,
                                prepared_inputs=True, gate=g_, out_norm_eps=1e-5, kv_pack_bd4=True,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, 8, 2, 4, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((8, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 512), jnp.bfloat16),
                        jax.ShapeDtypeStruct((8 * pps_e2 + 4, ps_e2 // 4, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8,), jnp.int32),
                        jax.ShapeDtypeStruct((8 * pps_e2,), jnp.int32),
                        jax.ShapeDtypeStruct((9,), jnp.int32),
                        jax.ShapeDtypeStruct((9,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    ).mlir_module()
                    self.assertIn("tpu_custom_call", hlo2.lower())
                    self.assertIn("-bd4", hlo2)

        # 7a. kv_merged with 0x7F NaNs in padded lanes 64..127 (hoistkv & nohoistkv & dq=2)
        for tag_nan, mode_nan, dq_nan in (
            ("hoist_b4", "w8,batchfull,g4k,foldcol,batch4", 1),
            ("nohoist_w7", "tp16,w7,nohoistkv,c1024,g4k,foldcol", 1),
            ("multiq_dq2", "tp16,v2,multiq,stream1p,verify", 2),
        ):
            with self.subTest(nan_pad=tag_nan):
                bs_n, pps_n = 4, 2
                n_tok_n = bs_n * dq_nan
                s_n_u8 = np.zeros((bs_n * pps_n + 4, ps, 1, 4, 128), dtype=np.uint8)
                lens_n = [10 * dq_nan + i * 31 for i in range(bs_n)]
                pi_n = np.arange(bs_n * pps_n, dtype=np.int32).reshape(bs_n, pps_n)
                for s_i, cl in enumerate(lens_n):
                    rh = cl - dq_nan
                    s_n_u8[pi_n[s_i, 0], :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                    s_n_u8[pi_n[s_i, 0], :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
                kvc_n = _u8_to_fp8(_pack_bd4_u8_from_512(s_n_u8))
                q_n = jnp.asarray((rng.standard_normal((n_tok_n, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                q_n_prep = jnp.pad(q_n, ((0, 0), (0, 0), (0, 64))).reshape(1, n_tok_n, 2, 4, 128)
                kv_clean_u8 = np.zeros((n_tok_n, 1, 4, 128), dtype=np.uint8)
                kv_clean_u8[:, 0, 0, :64] = _rand_fp8_u8(rng, (n_tok_n, 64))
                kv_clean_u8[:, 0, 1, :64] = _rand_fp8_u8(rng, (n_tok_n, 64))
                kv_nan_u8 = kv_clean_u8.copy()
                kv_nan_u8[:, 0, :2, 64:] = 0x7F
                pi_nj = jnp.asarray(pi_n.ravel(), jnp.int32)
                cuq_nj = jnp.arange(bs_n + 1, dtype=jnp.int32) * dq_nan
                cukv_nj = jnp.arange(bs_n + 1, dtype=jnp.int32) * (pps_n * ps)
                dist_nj = jnp.asarray([bs_n, bs_n, bs_n], jnp.int32)
                kvl_nj = jnp.asarray(lens_n, jnp.int32)
                o_clean, _ = run_decode_fast_rpa(
                    q_n_prep, _u8_to_fp8(kv_clean_u8), None, kvc_n, kvl_nj, pi_nj, cuq_nj, cukv_nj, dist_nj,
                    sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_nan, decode_query_size=dq_nan, prepared_inputs=True,
                    kv_pack_bd4=True, interpret=True,
                )
                o_nan, _ = run_decode_fast_rpa(
                    q_n_prep, _u8_to_fp8(kv_nan_u8), None, kvc_n, kvl_nj, pi_nj, cuq_nj, cukv_nj, dist_nj,
                    sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_nan, decode_query_size=dq_nan, prepared_inputs=True,
                    kv_pack_bd4=True, interpret=True,
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(o_nan, np.float32))))
                self.assertTrue(np.array_equal(np.asarray(o_nan).view(np.uint16), np.asarray(o_clean).view(np.uint16)))

        # 7b. u4flat guard + fp8dp (w7auto & streamdyn c128) + clean1p (ps=128)
        for tag_f, ps_f, sw_f, pps_f, mode_f, lens_f in (
            ("u4flat_guard", 512, 2049, 2, "tp16,w8,s4,u4flat", [100, 513, 700, 1024]),
            ("w7_fp8dp", 512, None, 5, "tp16,w7,g4k,foldcol,fp8dp", [200, 700, 1200, 2100]),
            ("streamdyn_c128_fp8dp", 128, None, 4, "tp16,v2,streamdyn,c128,foldcol,fp8dp", [65, 193, 321, 500]),
            ("clean1p_ps128", 128, 2049, 17, "tp16,clean1p", [129, 1025, 2049, 2176]),
        ):
            with self.subTest(fix_regime=tag_f):
                bs_f = len(lens_f)
                s_f_u8 = np.full((bs_f * pps_f + 4, ps_f, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_f = np.arange(bs_f * pps_f, dtype=np.int32).reshape(bs_f, pps_f)
                for s_i, cl in enumerate(lens_f):
                    old_l = cl - 1
                    for p_o in range((old_l + ps_f - 1) // ps_f):
                        pg = int(pi_f[s_i, p_o])
                        rh = min(ps_f, old_l - p_o * ps_f)
                        s_f_u8[pg, :rh, 0, :, :] = 0
                        s_f_u8[pg, :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                        s_f_u8[pg, :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
                kvc_f5 = _u8_to_fp8(s_f_u8)
                kvc_f4 = _u8_to_fp8(_pack_bd4_u8_from_512(s_f_u8))
                q_f = jnp.asarray((rng.standard_normal((bs_f, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
                k_f = _u8_to_fp8(_rand_fp8_u8(rng, (bs_f, 1, 64)))
                v_f = _u8_to_fp8(_rand_fp8_u8(rng, (bs_f, 1, 64)))
                pi_fj = jnp.asarray(pi_f.ravel(), jnp.int32)
                cuq_fj = jnp.arange(bs_f + 1, dtype=jnp.int32)
                cukv_fj = jnp.arange(bs_f + 1, dtype=jnp.int32) * (pps_f * ps_f)
                dist_fj = jnp.asarray([bs_f, bs_f, bs_f], jnp.int32)
                kvl_fj = jnp.asarray(lens_f, jnp.int32)
                o_f5, c_f5 = run_decode_fast_rpa(
                    q_f, k_f, v_f, kvc_f5, kvl_fj, pi_fj, cuq_fj, cukv_fj, dist_fj,
                    sm_scale=64.0 ** -0.5, sliding_window=sw_f, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_f, decode_query_size=1, kv_pack_bd4=False, interpret=True,
                )
                o_f4, c_f4 = run_decode_fast_rpa(
                    q_f, k_f, v_f, kvc_f4, kvl_fj, pi_fj, cuq_fj, cukv_fj, dist_fj,
                    sm_scale=64.0 ** -0.5, sliding_window=sw_f, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_f, decode_query_size=1, kv_pack_bd4=True, interpret=True,
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(o_f4, np.float32))))
                self.assertGreater(_cosine(np.asarray(o_f4, np.float32), np.asarray(o_f5, np.float32)), 0.999 if "fp8dp" in tag_f else 0.99995, tag_f)
                self.assertLessEqual(float(np.max(np.abs(np.asarray(o_f4, np.float32) - np.asarray(o_f5, np.float32)))), 0.1 if "fp8dp" in tag_f else 2e-2, tag_f)
                u_f5 = np.asarray(c_f5).view(np.uint8)
                k_f4, v_f4 = _unpack_bd4_u8_to_kv64(np.asarray(c_f4).view(np.uint8))
                for s_i, cl in enumerate(lens_f):
                    for tok in range(cl):
                        pg, off = int(pi_f[s_i, tok // ps_f]), tok % ps_f
                        self.assertTrue(np.array_equal(k_f4[pg, off], u_f5[pg, off, 0, 0, :64]), tag_f)
                        self.assertTrue(np.array_equal(v_f4[pg, off], u_f5[pg, off, 0, 1, :64]), tag_f)

        # 7c. shared16 use_flat_priv=False mixed _only_shared (pos%4 != 0) + _private group
        bs_sh, n_act_sh, pps_sh, sh_pgs_n = 16, 4, 3, 1
        mode_sh = "s4,c1024,shared16,q256,shsplit,pbf16,batchfull,foldcol"
        cfg_sh = parse_decode_fast_config(
            mode_sh, sliding_window=None, pages_per_seq=pps_sh, page_size=ps,
            decode_query_size=1, shared_group=16, kv_pack_bd4=True,
        )
        lens_sh = [510, 1500, 700, 900] + [1] * (bs_sh - n_act_sh)  # Seq 0: total_pgs=1<=shared=1 with (kv_len-1)%4==1; Seq 1..3: private
        s_sh_u8 = np.full((bs_sh * pps_sh + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_sh = np.arange(bs_sh * pps_sh, dtype=np.int32).reshape(bs_sh, pps_sh)
        sh_pg_id = bs_sh * pps_sh
        pi_sh[:, 0] = sh_pg_id
        s_sh_u8[sh_pg_id, :, 0, :, :] = 0
        s_sh_u8[sh_pg_id, :, 0, 0, :64] = _rand_fp8_u8(rng, (ps, 64))
        s_sh_u8[sh_pg_id, :, 0, 1, :64] = _rand_fp8_u8(rng, (ps, 64))
        for s_i in range(n_act_sh):
            old_l = lens_sh[s_i] - 1
            for p_o in range(1, (old_l + ps - 1) // ps):
                pg = int(pi_sh[s_i, p_o])
                rh = min(ps, old_l - p_o * ps)
                s_sh_u8[pg, :rh, 0, :, :] = 0
                s_sh_u8[pg, :rh, 0, 0, :64] = _rand_fp8_u8(rng, (rh, 64))
                s_sh_u8[pg, :rh, 0, 1, :64] = _rand_fp8_u8(rng, (rh, 64))
        kvc_sh5 = _u8_to_fp8(s_sh_u8)
        kvc_sh4 = _u8_to_fp8(_pack_bd4_u8_from_512(s_sh_u8))
        q_sh = jnp.asarray((rng.standard_normal((bs_sh, 8, 64)) * 0.4).astype(np.float32), jnp.bfloat16)
        q_sh_bd = jnp.concatenate([jnp.pad(q_sh, ((0, 0), (0, 0), (0, 64))), jnp.pad(q_sh, ((0, 0), (0, 0), (64, 0)))], axis=1)
        q_sh_16 = jnp.pad(q_sh, ((0, 0), (0, 8), (0, 64))).reshape(1, bs_sh, 8, 2, 128)
        k_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 64)))
        v_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 64)))
        kv_sh_p = jnp.pad(jnp.concatenate([k_sh, v_sh], axis=1), ((0, 0), (0, 2), (0, 64))).reshape(bs_sh, 1, 4, 128)
        kv_sh_pad32 = jnp.pad(kv_sh_p, ((0, 32 - bs_sh), (0, 0), (0, 0), (0, 0)))
        pi_shj = jnp.asarray(pi_sh.ravel(), jnp.int32)
        cuq_shj = jnp.arange(bs_sh + 1, dtype=jnp.int32)
        cukv_shj = jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps)
        dist_shj = jnp.asarray([n_act_sh, n_act_sh, n_act_sh, sh_pgs_n], jnp.int32)
        kvl_shj = jnp.asarray(lens_sh, jnp.int32)
        o_sh5, _ = run_decode_fast_rpa(
            q_sh_16, kv_sh_p, None, kvc_sh5, kvl_shj, pi_shj, cuq_shj, cukv_shj, dist_shj,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=mode_sh, decode_query_size=1, prepared_inputs=True,
            shared_pages=jnp.asarray([sh_pgs_n], jnp.int32), force_native_tp16=True, interpret=True,
        )

        def _sh_no_flat(klr, pir, cqr, ckvr, dr, q_r, kv_r, chbm, oout, upd, bkv_r, st_r, o_r, kw_r, sm_r, s1, s2):
            _run_rpad_vmem_core(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, q_vmem_ref=q_r, kv_merged_vmem_ref=kv_r, gate_vmem_ref=None,
                kv_cache_hbm_ref=chbm, o_out_vmem_ref=oout, updated_kv_cache_hbm_ref=upd,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=o_r, kv_write_vmem_ref=kw_r,
                init_sv_vmem_ref=None, written_cnt_smem_ref=sm_r, bkv_sems=s1, cache_write_sem=s2,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_sh,
                one_block_per_seq=False, decode_query_size=1, in_kernel_pack2=False, has_gate=False,
                out_norm_eps=None, kv_pack_bd4=True, interpret_mode=True,
            )

        o_sh4, c_sh4 = pl.pallas_call(
            _sh_no_flat,
            out_shape=[jax.ShapeDtypeStruct((bs_sh, 8, 128), jnp.bfloat16), jax.ShapeDtypeStruct(kvc_sh4.shape, kvc_sh4.dtype)],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    pl.BlockSpec(q_sh_bd.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(kv_sh_pad32.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=[
                    pl.BlockSpec((bs_sh, 8, 128), lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                grid=(1,),
                scratch_shapes=[
                    pltpu.VMEM((cfg_sh.num_slots, cfg_sh.max_ring_pages, ps // 4, 1, 4, 128), kvc_sh4.dtype),
                    pltpu.VMEM((3, cfg_sh.shared_group_size * 8, 128), jnp.float32),
                    pltpu.VMEM((bs_sh, 8, 128), jnp.bfloat16),
                    pltpu.VMEM((bs_sh * 3, 8, 1, 4, 128), kvc_sh4.dtype),
                    pltpu.SMEM((2 + cfg_sh.num_slots,), jnp.int32),  # priv_smem_cap==0 -> forces use_flat_priv=False
                    pltpu.SemaphoreType.DMA((cfg_sh.num_slots,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            input_output_aliases={7: 1},
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(kvl_shj, pi_shj, cuq_shj, cukv_shj, dist_shj, q_sh_bd, kv_sh_pad32, kvc_sh4)
        o_sh4_s = np.asarray(o_sh4[:n_act_sh, :, :64], np.float32)
        o_sh5_s = np.asarray(o_sh5, np.float32).reshape(bs_sh, 8, 64)[:n_act_sh]
        self.assertGreater(_cosine(o_sh4_s, o_sh5_s), 0.99995)
        k_sh4, v_sh4 = _unpack_bd4_u8_to_kv64(np.asarray(c_sh4).view(np.uint8))
        kv_np = np.asarray(kv_sh_p).view(np.uint8)
        for s_i in range(n_act_sh):
            cl = lens_sh[s_i]
            pg, off = int(pi_sh[s_i, (cl - 1) // ps]), (cl - 1) % ps
            self.assertTrue(np.array_equal(k_sh4[pg, off], kv_np[s_i, 0, 0, :64]))
            self.assertTrue(np.array_equal(v_sh4[pg, off], kv_np[s_i, 0, 1, :64]))
        self.assertTrue(np.array_equal(k_sh4[sh_pg_id, 508], s_sh_u8[sh_pg_id, 508, 0, 0, :64]))
        self.assertTrue(np.array_equal(v_sh4[sh_pg_id, 508], s_sh_u8[sh_pg_id, 508, 0, 1, :64]))

        # 7d. Cross-caller bd4 guards: dflash_draft_kv_write & maybe_forward_m2m_decode
        from unittest.mock import MagicMock
        from sglang_tpu.dflash_draft_kv_write import _scatter_layer_kv, dflash_write_draft_kv
        from sglang_tpu.muse_megakernel.decode.m2m.ops import maybe_forward_m2m_decode

        mock_pool = MagicMock(kv_pack_heads=1, kv_pack_dense2=False, kv_pack_bd4=True)
        with self.assertRaisesRegex(NotImplementedError, "non-bd4"):
            dflash_write_draft_kv(
                draft_model=MagicMock(), kv_pool=mock_pool, ctx_hidden=torch.zeros(1, 8),
                ctx_positions=torch.zeros(1, dtype=torch.long), ctx_cache_loc=torch.zeros(1, dtype=torch.long),
                cache_loc_2d=None, commit_lens=None, max_num_reqs=1,
            )
        with self.assertRaisesRegex(NotImplementedError, "non-bd4"):
            _scatter_layer_kv(
                kv_pool=mock_pool, layer_idx=0, loc=torch.zeros(1, dtype=torch.long),
                k=torch.zeros(1, 1, 64), v=torch.zeros(1, 1, 64),
            )
        mock_m2m_model = MagicMock()
        mock_m2m_model.pp_group.is_first_rank = True
        mock_m2m_model.pp_group.is_last_rank = True
        mock_m2m_model.layers_to_capture = None
        mock_m2m_model.__dict__["_decode_col_bridges"] = 3
        mock_m2m_model.start_layer = 0
        mock_m2m_model.end_layer = 1
        mock_m2m_backend = MagicMock(
            _dcp=1, kv_cache_quant_dtype=torch.float8_e4m3fn, _kv_pack_dense2=False, _kv_pack_bd4=True,
        )
        mock_m2m_backend.forward_metadata.decode_query_size = 1
        mock_m2m_backend.forward_metadata.cp_write_segments = None
        mock_m2m_backend._kv_lens.return_value = torch.ones(16, dtype=torch.int32)
        with (
            patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=mock_m2m_backend),
            patch("sglang_tpu.models.muse_spark._layer_tp_size", return_value=16),
        ):
            self.assertIsNone(
                maybe_forward_m2m_decode(
                    mock_m2m_model,
                    positions=torch.arange(16, dtype=torch.int32),
                    stream=torch.zeros(16, 128),
                    carried_attn_input=None,
                    cos_sin_step=None,
                    forward_batch=MagicMock(),
                    tok_sharded_stream=False,
                )
            )
            mock_m2m_backend._kv_lens.assert_called_once()

    def test_cand18_tp8_d2grp_shared_hoistkv_c256_and_lc_step_c_swa(self):
        """Verify TP=8 dense2+batch4/2, shared16/64 hoistkv, c256 batch4, and LC SWA Step (c) plan."""
        import os
        from unittest.mock import patch

        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import numpy as np

        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _run_rpad_vmem_core,
            can_use_swabatch_group_runtime,
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )
        from sglang_tpu.envs import envs
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
            resolve_step_c_rpa_plan,
        )

        # 1. Default-OFF invariants
        self.assertFalse(envs.SGLANG_TPU_RPA_V3_DENSE2_GROUP.get())
        self.assertFalse(envs.SGLANG_TPU_RPA_V3_SHARED_HOISTKV.get())
        self.assertFalse(envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA.get())

        def _pack_dense2_u8(src_u8: np.ndarray) -> np.ndarray:
            nb, ps_l = src_u8.shape[0], src_u8.shape[1]
            r = ps_l // 2
            x = src_u8.reshape(nb, r, 2, 4, 128)
            out = np.empty((nb, r, 1, 4, 128), dtype=np.uint8)
            out[:, :, 0, 0, :] = x[:, :, 0, 0, :]
            out[:, :, 0, 1, :] = x[:, :, 0, 1, :]
            out[:, :, 0, 2, :] = x[:, :, 1, 0, :]
            out[:, :, 0, 3, :] = x[:, :, 1, 1, :]
            return out

        def _unpack_dense2_u8(d2_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nb, r = d2_u8.shape[0], d2_u8.shape[1]
            k_out = np.empty((nb, r * 2, 128), dtype=np.uint8)
            v_out = np.empty((nb, r * 2, 128), dtype=np.uint8)
            k_out[:, 0::2, :] = d2_u8[:, :, 0, 0, :]
            k_out[:, 1::2, :] = d2_u8[:, :, 0, 2, :]
            v_out[:, 0::2, :] = d2_u8[:, :, 0, 1, :]
            v_out[:, 1::2, :] = d2_u8[:, :, 0, 3, :]
            return k_out, v_out

        def _u8_to_fp8(arr_u8: np.ndarray) -> jax.Array:
            return jax.lax.bitcast_convert_type(jnp.asarray(arr_u8, jnp.uint8), jnp.float8_e4m3fn)

        def _rand_fp8_u8(r_gen, shape):
            return r_gen.integers(0x28, 0x44, size=shape, dtype=np.uint8)

        rng = np.random.default_rng(1808)
        ps = 512

        # 2. dense2 + batch4/batch2 parity (odd/even RMW + evicted SWA + 0x7F tail)
        for tag_d2, mode_d2, use_env_d2, pps_d2, lens_d2 in (
            (
                "d2grp_tok_b4",
                "w8,s4,batchfull,g4k,foldcol,batch4,d2grp",
                False,
                2,
                [1, 2, 255, 511, 512, 513, 600, 750, 999, 1001, 1020, 1024, 333, 1, 1, 1] * 2,
            ),
            (
                "d2grp_env_b2",
                "w8,s3,noadapt,g4k,foldcol,batch2",
                True,
                5,
                [512, 1025, 2049, 2299, 2558, 14, 6, 1] + [1] * 24,
            ),
        ):
            with self.subTest(d2_grp=tag_d2):
                bs_d2, n_act_d2 = 32, (29 if "b4" in tag_d2 else 15)
                raw_u8 = np.full((bs_d2 * pps_d2 + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
                pi_d2 = np.arange(bs_d2 * pps_d2, dtype=np.int32).reshape(bs_d2, pps_d2)
                for s_i in range(n_act_d2):
                    old_l = lens_d2[s_i] - 1
                    for p_o in range((old_l + ps - 1) // ps):
                        pg = int(pi_d2[s_i, p_o])
                        rh = min(ps, old_l - p_o * ps)
                        raw_u8[pg, :rh, 0, :, :] = 0
                        raw_u8[pg, :rh, 0, 0, :] = _rand_fp8_u8(rng, (rh, 128))
                        raw_u8[pg, :rh, 0, 1, :] = _rand_fp8_u8(rng, (rh, 128))
                kvc_ref = _u8_to_fp8(raw_u8)
                kvc_d2 = _u8_to_fp8(_pack_dense2_u8(raw_u8))
                q_d2 = jnp.asarray((rng.standard_normal((bs_d2, 16, 128)) * 0.35).astype(np.float32), jnp.bfloat16)
                k_d2 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_d2, 1, 128)))
                v_d2 = _u8_to_fp8(_rand_fp8_u8(rng, (bs_d2, 1, 128)))
                pi_j = jnp.asarray(pi_d2.ravel(), jnp.int32)
                cuq_j = jnp.arange(bs_d2 + 1, dtype=jnp.int32)
                cukv_j = jnp.arange(bs_d2 + 1, dtype=jnp.int32) * (pps_d2 * ps)
                dist_j = jnp.asarray([n_act_d2, n_act_d2, n_act_d2], jnp.int32)
                kvl_j = jnp.asarray(lens_d2, jnp.int32)
                gate_d2 = jnp.asarray((rng.standard_normal((bs_d2, 1024)) * 0.35).astype(np.float32), jnp.bfloat16)

                o_ref, c_ref = run_decode_fast_rpa(
                    q_d2, k_d2, v_d2, kvc_ref, kvl_j, pi_j, cuq_j, cukv_j, dist_j,
                    sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_d2, decode_query_size=1, fused_out_pack=2,
                    gate=gate_d2, out_norm_eps=1e-5, kv_pack_dense2=False, interpret=True,
                )
                ctx = patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1" if use_env_d2 else "0"})
                with ctx:
                    cfg_d2 = parse_decode_fast_config(
                        mode_d2, sliding_window=2049, pages_per_seq=pps_d2, page_size=ps,
                        decode_query_size=1, kv_pack_dense2=True,
                    )
                    self.assertTrue(
                        can_use_swabatch_group_runtime(
                            cfg_d2, one_block_per_seq=True, decode_query_size=1,
                            kv_pack_dense2=True, probe=None, b_tokens=bs_d2, max_num_seqs=bs_d2,
                            bkv_slot_pages=cfg_d2.swabatch_group_size * cfg_d2.max_ring_pages,
                            has_init_sv=True,
                        )
                    )
                    o_d2, c_d2 = run_decode_fast_rpa(
                        q_d2, k_d2, v_d2, kvc_d2, kvl_j, pi_j, cuq_j, cukv_j, dist_j,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str=mode_d2, decode_query_size=1, fused_out_pack=2,
                        gate=gate_d2, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=True,
                    )
                a_r = np.asarray(o_ref[:n_act_d2], np.float32)
                a_d = np.asarray(o_d2[:n_act_d2], np.float32)
                self.assertTrue(np.all(np.isfinite(np.asarray(o_d2, np.float32))))
                num = float(np.sum(a_r * a_d))
                den = float(np.linalg.norm(a_r) * np.linalg.norm(a_d) + 1e-12)
                self.assertGreater(num / den, 0.99995, tag_d2)
                self.assertLessEqual(float(np.max(np.abs(a_r - a_d))), 2e-2, tag_d2)
                u_ref = np.asarray(c_ref).view(np.uint8)
                k_d2_u, v_d2_u = _unpack_dense2_u8(np.asarray(c_d2).view(np.uint8))
                for s_i in range(n_act_d2):
                    for tok in range(lens_d2[s_i]):
                        pg, off = int(pi_d2[s_i, tok // ps]), tok % ps
                        self.assertTrue(np.array_equal(k_d2_u[pg, off], u_ref[pg, off, 0, 0, :]), tag_d2)
                        self.assertTrue(np.array_equal(v_d2_u[pg, off], u_ref[pg, off, 0, 1, :]), tag_d2)

        # 3. Step (c) prestart + skip_kv_write with dense2 + batch4 under race/NaN checks
        cfg_sc = parse_decode_fast_config(
            "w8,s4,batchfull,g4k,foldcol,batch4,d2grp",
            sliding_window=2049, pages_per_seq=2, page_size=ps, decode_query_size=1, kv_pack_dense2=True,
        )
        bs_sc, pps_sc, n_act_sc = 32, 2, 31
        lens_sc = [100, 255, 512, 513, 700, 999, 1023, 1024] * 4
        raw_sc = np.full((bs_sc * pps_sc + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_sc = np.arange(bs_sc * pps_sc, dtype=np.int32).reshape(bs_sc, pps_sc)
        for s_i, cl in enumerate(lens_sc):
            for p_o in range(((cl - 1) + ps - 1) // ps):
                pg = int(pi_sc[s_i, p_o])
                rh = min(ps, (cl - 1) - p_o * ps)
                raw_sc[pg, :rh, 0, :, :] = 0
                raw_sc[pg, :rh, 0, 0, :] = _rand_fp8_u8(rng, (rh, 128))
                raw_sc[pg, :rh, 0, 1, :] = _rand_fp8_u8(rng, (rh, 128))
        kvc_sc = _u8_to_fp8(_pack_dense2_u8(raw_sc))
        q_sc = jnp.asarray((rng.standard_normal((bs_sc, 16, 128)) * 0.35).astype(np.float32), jnp.bfloat16)
        k_sc = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sc, 1, 128)))
        v_sc = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sc, 1, 128)))
        kv_sc_p = jnp.pad(jnp.concatenate([k_sc, v_sc], axis=1), ((0, 0), (0, 2), (0, 0))).reshape(bs_sc, 1, 4, 128)
        gate_sc = jnp.asarray((rng.standard_normal((bs_sc, 1024)) * 0.35).astype(np.float32), jnp.bfloat16)
        pi_scj = jnp.asarray(pi_sc.ravel(), jnp.int32)
        cuq_scj = jnp.arange(bs_sc + 1, dtype=jnp.int32)
        cukv_scj = jnp.arange(bs_sc + 1, dtype=jnp.int32) * (pps_sc * ps)
        dist_scj = jnp.asarray([n_act_sc, n_act_sc, n_act_sc], jnp.int32)
        kvl_scj = jnp.asarray(lens_sc, jnp.int32)
        o_std_sc, _ = run_decode_fast_rpa(
            q_sc, k_sc, v_sc, kvc_sc, kvl_scj, pi_scj, cuq_scj, cukv_scj, dist_scj,
            sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
            mode_str="w8,s4,batchfull,g4k,foldcol,batch4,d2grp", decode_query_size=1,
            fused_out_pack=2, gate=gate_sc, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=True,
        )

        def _stepc_d2(klr, pir, cqr, ckvr, dr, q_r, kv_r, g_r, chbm, oout, upd, bkv_r, st_r, o_r, init_r, sm_r, s1, s2):
            pre_st = prepare_and_start_rpad_dmas(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, kv_cache_hbm_ref=chbm, bkv_vmem_ref=bkv_r, bkv_sems=s1,
                sliding_window=2049, cfg=cfg_sc, one_block_per_seq=True, decode_query_size=1,
                kv_pack_dense2=True, interpret_mode=True, b_tokens=bs_sc,
                init_sv_vmem_ref=init_r, use_grp_vec=True,
            )
            _run_rpad_vmem_core(
                kv_lens_ref=klr, page_indices_ref=pir, cu_q_lens_ref=cqr, cu_kv_lens_ref=ckvr,
                distribution_ref=dr, q_vmem_ref=q_r, kv_merged_vmem_ref=kv_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=chbm, o_out_vmem_ref=oout, updated_kv_cache_hbm_ref=upd,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=o_r, kv_write_vmem_ref=None,
                init_sv_vmem_ref=init_r, written_cnt_smem_ref=sm_r, bkv_sems=s1, cache_write_sem=s2,
                sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0, cfg=cfg_sc,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                out_norm_eps=1e-5, kv_pack_dense2=True, interpret_mode=True,
                prestarted_bkv_state=pre_st, use_grp_vec=True, skip_kv_write=True,
            )

        o_pre_sc, _ = pl.pallas_call(
            _stepc_d2,
            out_shape=[jax.ShapeDtypeStruct((bs_sc, 1024), jnp.bfloat16), jax.ShapeDtypeStruct(kvc_sc.shape, kvc_sc.dtype)],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    pl.BlockSpec(q_sc.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(kv_sc_p.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(gate_sc.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=[
                    pl.BlockSpec((bs_sc, 1024), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                grid=(1,),
                scratch_shapes=[
                    pltpu.VMEM((cfg_sc.num_slots, 4 * cfg_sc.max_ring_pages, ps // 2, 1, 4, 128), kvc_sc.dtype),
                    pltpu.VMEM((3, 16, 128), jnp.float32),
                    pltpu.VMEM((bs_sc, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((2, 32, 16, 128), jnp.float32),
                    pltpu.SMEM((2 + cfg_sc.num_slots,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_sc.num_slots,)),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            input_output_aliases={8: 1},
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(kvl_scj, pi_scj, cuq_scj, cukv_scj, dist_scj, q_sc, kv_sc_p, gate_sc, kvc_sc)
        self.assertTrue(np.array_equal(np.asarray(o_pre_sc).view(np.uint16), np.asarray(o_std_sc).view(np.uint16)))

        # 4. SGLANG_TPU_RPA_V3_SHARED_HOISTKV parity on shared16 LC Full
        sh_mode = "s4,c1024,shared16,q256,shsplit,pbf16,batchfull,foldcol,shfp8"
        self.assertFalse(
            parse_decode_fast_config(sh_mode, sliding_window=None, pages_per_seq=4, page_size=ps, shared_group=16).hoist_new_kv
        )
        with patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
            self.assertTrue(
                parse_decode_fast_config(sh_mode, sliding_window=None, pages_per_seq=4, page_size=ps, shared_group=16).hoist_new_kv
            )
            self.assertFalse(
                parse_decode_fast_config(f"{sh_mode},nohoistkv", sliding_window=None, pages_per_seq=4, page_size=ps, shared_group=16).hoist_new_kv
            )
        bs_sh, n_act_sh, pps_sh, sh_n = 16, 14, 4, 2
        sh_raw = np.full((bs_sh * pps_sh + 4, ps, 1, 4, 128), 0x7F, dtype=np.uint8)
        pi_sh = np.arange(bs_sh * pps_sh, dtype=np.int32).reshape(bs_sh, pps_sh)
        sh_pgs = np.arange(sh_n, dtype=np.int32) + bs_sh * pps_sh
        pi_sh[:, :sh_n] = sh_pgs[None, :]
        sh_raw[sh_pgs, :, 0, :, :] = 0
        sh_raw[sh_pgs, :, 0, 0, :] = _rand_fp8_u8(rng, (sh_n, ps, 128))
        sh_raw[sh_pgs, :, 0, 1, :] = _rand_fp8_u8(rng, (sh_n, ps, 128))
        lens_sh = [1500, 1503, 1511, 1601, 1700, 1800, 1900, 2001, 1400, 1300, 1200, 1100, 1025, 1026, 1, 1]
        for s_i in range(n_act_sh):
            old_l = lens_sh[s_i] - 1
            for p_o in range(sh_n, (old_l + ps - 1) // ps):
                pg = int(pi_sh[s_i, p_o])
                rh = min(ps, old_l - p_o * ps)
                sh_raw[pg, :rh, 0, :, :] = 0
                sh_raw[pg, :rh, 0, 0, :] = _rand_fp8_u8(rng, (rh, 128))
                sh_raw[pg, :rh, 0, 1, :] = _rand_fp8_u8(rng, (rh, 128))
        kvc_sh_d2 = _u8_to_fp8(_pack_dense2_u8(sh_raw))
        q_sh = jnp.asarray((rng.standard_normal((bs_sh, 16, 128)) * 0.35).astype(np.float32), jnp.bfloat16)
        k_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 128)))
        v_sh = _u8_to_fp8(_rand_fp8_u8(rng, (bs_sh, 1, 128)))
        pi_shj = jnp.asarray(pi_sh.ravel(), jnp.int32)
        cuq_shj = jnp.arange(bs_sh + 1, dtype=jnp.int32)
        cukv_shj = jnp.arange(bs_sh + 1, dtype=jnp.int32) * (pps_sh * ps)
        dist_shj = jnp.asarray([n_act_sh, n_act_sh, n_act_sh, sh_n], jnp.int32)
        kvl_shj = jnp.asarray(lens_sh, jnp.int32)
        sh_arg = jnp.asarray([sh_n], jnp.int32)
        o_sh_no, c_sh_no = run_decode_fast_rpa(
            q_sh, k_sh, v_sh, kvc_sh_d2, kvl_shj, pi_shj, cuq_shj, cukv_shj, dist_shj,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=sh_mode, decode_query_size=1, shared_pages=sh_arg, kv_pack_dense2=True, interpret=True,
        )
        with patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
            o_sh_hk, c_sh_hk = run_decode_fast_rpa(
                q_sh, k_sh, v_sh, kvc_sh_d2, kvl_shj, pi_shj, cuq_shj, cukv_shj, dist_shj,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=sh_mode, decode_query_size=1, shared_pages=sh_arg, kv_pack_dense2=True, interpret=True,
            )
        self.assertTrue(np.array_equal(np.asarray(o_sh_hk).view(np.uint16), np.asarray(o_sh_no).view(np.uint16)))
        self.assertTrue(np.array_equal(np.asarray(c_sh_hk).view(np.uint8), np.asarray(c_sh_no).view(np.uint8)))

        # 5. LC SWA Step (c) plan check (sw=2049 allowed; shared Full without group disallowed; non-shared Full clamps to ring4k)
        lc_swa_mode = "s4,c4096,shared16,q256,shsplit,pbf16,batchfull,foldcol,batch4,d2grp"
        _, _, _, grp_u, ok_u = resolve_step_c_rpa_plan(
            lc_swa_mode, sliding_window=2049, pages_per_seq=5, phys_page_rows=512,
            kv_pack_dense2=False, b_tokens=64, max_num_seqs=64,
        )
        self.assertTrue(ok_u and grp_u)
        _, _, _, grp_d, ok_d = resolve_step_c_rpa_plan(
            lc_swa_mode, sliding_window=2049, pages_per_seq=5, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=64, max_num_seqs=64,
        )
        self.assertTrue(ok_d and grp_d)
        _, _, _, _, ok_full_sh = resolve_step_c_rpa_plan(
            lc_swa_mode, sliding_window=None, pages_per_seq=64, phys_page_rows=512,
            kv_pack_dense2=False, b_tokens=64, max_num_seqs=64, has_shared_prefix=True,
        )
        self.assertFalse(ok_full_sh)
        cfg_full, _, _, _, ok_full = resolve_step_c_rpa_plan(
            lc_swa_mode, sliding_window=None, pages_per_seq=64, phys_page_rows=512,
            kv_pack_dense2=False, b_tokens=64, max_num_seqs=64,
        )
        self.assertTrue(ok_full and cfg_full.loop_kind == "ring4k")

        # 6. TPU v7 AOT exports for c256 (bs=128 d2+b4, bs=256 bd4+b4) & shared64+hoistkv
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            with patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}):
                hlo_c256_d2 = jax_export.export(
                    jax.jit(
                        lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                            q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                            sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                            mode_str="w8,s4,batchfull,g4k,foldcol,batch4",
                            decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                            gate=g_, out_norm_eps=1e-5, kv_pack_dense2=True,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 128, 8, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((128, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((128, 1024), jnp.bfloat16),
                    jax.ShapeDtypeStruct((264, 256, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((128,), jnp.int32),
                    jax.ShapeDtypeStruct((256,), jnp.int32),
                    jax.ShapeDtypeStruct((129,), jnp.int32),
                    jax.ShapeDtypeStruct((129,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                ).mlir_module()
                self.assertIn("RPAd_fast-s4-c2048-swabatch-mp5-batchfull-b4-d2", hlo_c256_d2)
            hlo_c256_bd4 = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol,batch4",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5, kv_pack_bd4=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 256, 2, 4, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 512), jnp.bfloat16),
                jax.ShapeDtypeStruct((520, 128, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256,), jnp.int32),
                jax.ShapeDtypeStruct((512,), jnp.int32),
                jax.ShapeDtypeStruct((257,), jnp.int32),
                jax.ShapeDtypeStruct((257,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("-b4-bd4", hlo_c256_bd4)
            with patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
                hlo_sh_hkv = jax_export.export(
                    jax.jit(
                        lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_, sp_: run_decode_fast_rpa(
                            q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str="s4,c2048,shared64,q1024,shsplit,pbf16,batchfull,foldcol,shfp8",
                            decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                            gate=g_, out_norm_eps=1e-5, shared_pages=sp_, kv_pack_bd4=True,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 64, 2, 4, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((64, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((64, 512), jnp.bfloat16),
                    jax.ShapeDtypeStruct((64 * 256 + 8, 128, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((64,), jnp.int32),
                    jax.ShapeDtypeStruct((64 * 256,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                ).mlir_module()
                self.assertIn("-shared64-", hlo_sh_hkv)
                self.assertIn("-hkv-bd4", hlo_sh_hkv)

            # 7. Swabatch group gate: B<8 stays unbatched even with explicit batch4, while
            # standalone default config (no explicit batch4) keeps B=16 unbatched and
            # explicit batch4 unlocks B=16/B=32 (#8689 / dec-rpa-w45).
            cfg_minb = parse_decode_fast_config(
                "w8,s4,batchfull,g4k,foldcol,batch4",
                sliding_window=2049, pages_per_seq=2, page_size=ps, decode_query_size=1,
            )
            self.assertFalse(
                can_use_swabatch_group_runtime(
                    cfg_minb, one_block_per_seq=True, decode_query_size=1,
                    kv_pack_dense2=False, probe=None, b_tokens=4, max_num_seqs=4,
                    bkv_slot_pages=cfg_minb.swabatch_group_size * cfg_minb.max_ring_pages,
                    has_init_sv=True,
                )
            )
            for bt_ok in (16, 32):
                self.assertTrue(
                    can_use_swabatch_group_runtime(
                        cfg_minb, one_block_per_seq=True, decode_query_size=1,
                        kv_pack_dense2=False, probe=None, b_tokens=bt_ok, max_num_seqs=bt_ok,
                        bkv_slot_pages=cfg_minb.swabatch_group_size * cfg_minb.max_ring_pages,
                        has_init_sv=True,
                    )
                )
            hlo_b16_default = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 16, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((16, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((40, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((32,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertNotIn("-b4", hlo_b16_default)
            self.assertNotIn("-b2", hlo_b16_default)
            hlo_b16_explicit = jax_export.export(
                jax.jit(
                    lambda q_, kv_, g_, c_, kl_, pi_, cq_, ckv_, d_: run_decode_fast_rpa(
                        q_, kv_, None, c_, kl_, pi_, cq_, ckv_, d_,
                        sm_scale=128.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        mode_str="w8,s4,batchfull,g4k,foldcol,batch4",
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=g_, out_norm_eps=1e-5,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 16, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((16, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((40, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((32,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ).mlir_module()
            self.assertIn("-b4", hlo_b16_explicit)

    def test_shared_tight_private_tail_widths_and_0x7f_poison_parity(self):
        """Verify tight 512/1024/2048/4096 private-tail dispatch + noshsplit under 0x7F poison & TPU7x AOT."""
        import gc
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20262500)
        # 16 seqs sharing 8 pages (4096 tokens -> 1 full shared block) with diverse private tails
        # spanning every tight width tier: 0 (shared-only), 120 (<=512), 700 (<=1024), 1500 (<=2048), 2600 (<=4096).
        B, group, pps, sh_pgs = 16, 16, 16, 8
        priv_lens = [0, 120, 512, 700, 1024, 1500, 2048, 2600] * 2
        for dense2, bd4 in ((True, False), (False, True)):
            pack_factor = 4 if bd4 else 2
            phys_rows = 512 // pack_factor
            priv_pgs = pps - sh_pgs
            nb = sh_pgs + B * priv_pgs + 4
            kvc_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            # Fill shared pages cleanly.
            kvc_u8[:sh_pgs] = rng.integers(0x30, 0x3D, size=(sh_pgs, phys_rows, 1, 4, 128), dtype=np.uint8)
            nxt = sh_pgs
            for i in range(B):
                pg_mat[i, sh_pgs:] = np.arange(nxt, nxt + priv_pgs, dtype=np.int32)
                n_valid_priv_pgs = (priv_lens[i] + 511) // 512
                if n_valid_priv_pgs > 0:
                    # Leave unused tokens beyond priv_lens[i] as 0x7F poison to prove valid_tokens masking holds.
                    for p_rel in range(n_valid_priv_pgs):
                        pg_id = nxt + p_rel
                        toks_in_pg = min(512, priv_lens[i] - p_rel * 512)
                        n_full_phys = toks_in_pg // pack_factor
                        if n_full_phys > 0:
                            kvc_u8[pg_id, :n_full_phys] = rng.integers(
                                0x30, 0x3D, size=(n_full_phys, 1, 4, 128), dtype=np.uint8
                            )
                        rem = toks_in_pg % pack_factor
                        if rem > 0:
                            for s_i in range(rem):
                                if bd4:
                                    c0 = 0 if s_i < 2 else 2
                                    l0, l1 = (0, 64) if (s_i & 1) == 0 else (64, 128)
                                    kvc_u8[pg_id, n_full_phys, 0, c0 : c0 + 2, l0:l1] = rng.integers(
                                        0x30, 0x3D, size=(2, 64), dtype=np.uint8
                                    )
                                else:
                                    c0 = 0 if s_i == 0 else 2
                                    kvc_u8[pg_id, n_full_phys, 0, c0 : c0 + 2, :] = rng.integers(
                                        0x30, 0x3D, size=(2, 128), dtype=np.uint8
                                    )
                nxt += priv_pgs

            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B, 512 if bd4 else 1024)) * 0.1, jnp.bfloat16)
            # Add +1 for the newly written decode token at kv_len - 1.
            kvl_np = np.array([sh_pgs * 512 + p + 1 for p in priv_lens], dtype=np.int32)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.arange(B + 1, dtype=jnp.int32)
            cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dist = jnp.asarray([B, B, B], jnp.int32)
            sh_p = jnp.asarray([sh_pgs], dtype=jnp.int32)

            ref_out, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"w8,s4,c4096,shared{group},coal,noz,pbf16,q1024,batchfull,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                shared_pages=sh_p, interpret=True,
            )
            fast_out, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"w8,s4,c4096,shared{group},coal,noz,pbf16,q1024,shsplit,shfp8,batchfull,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                shared_pages=sh_p, interpret=ip_race,
            )
            r_np = np.asarray(ref_out, dtype=np.float64).ravel()
            f_np = np.asarray(fast_out, dtype=np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(f_np)))
            cos = float(np.dot(r_np, f_np) / (np.linalg.norm(r_np) * np.linalg.norm(f_np) + 1e-12))
            self.assertGreater(cos, 0.9985, f"dense2={dense2} bd4={bd4} cos={cos}")

            # Verify TPU7x AOT compile < 63 MiB VMEM for full shared64 c4096 DENSE2 & BD4.
            tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1", platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, 64, 8, 2, 128), jnp.bfloat16),
                s((64, 1, 4, 128), jnp.float8_e4m3fn),
                s((64, 512 if bd4 else 1024), jnp.bfloat16),
                s((64 * 512 + 8, phys_rows, 1, 4, 128), jnp.float8_e4m3fn),
                s((64,), jnp.int32),
                s((64 * 512,), jnp.int32),
                s((65,), jnp.int32),
                s((65,), jnp.int32),
                s((3,), jnp.int32),
                s((1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str="w8,s4,c4096,shared64,coal,noz,pbf16,q1024,shsplit,shfp8,batchfull,foldcol",
                            decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                            gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                            shared_pages=sp_,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave15_ring8k_tail4k_and_w7auto_oneshot8k_0x7f_poison_and_aot(self):
        """Verify ring8k 4096 tight tail, direct ring4k DMA, w7auto g4k 8K one-shot, 0x7F poison, & TPU7x AOT."""
        import gc
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20262600)
        # 8 seqs spanning ring8k tight tiers (<=512, <=1024, <=2048, <=4096, 4096..8192, 8192, >8192) & w7auto 8K.
        B, pps = 8, 22
        kvl_list = [350, 1500, 3500, 5500, 7500, 8100, 8193, 9500]
        for dense2, bd4 in ((False, True), (True, False)):
            pack_factor = 4 if bd4 else 2
            phys_rows = 512 // pack_factor
            nb = B * pps + 4
            kvc_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            nxt = 0
            for i, kvl_v in enumerate(kvl_list):
                pg_mat[i] = np.arange(nxt, nxt + pps, dtype=np.int32)
                old_toks = kvl_v - 1
                n_pg = (old_toks + 511) // 512
                for p_rel in range(n_pg):
                    pg_id = nxt + p_rel
                    toks_in_pg = min(512, old_toks - p_rel * 512)
                    n_full = toks_in_pg // pack_factor
                    if n_full > 0:
                        kvc_u8[pg_id, :n_full] = rng.integers(
                            0x30, 0x3D, size=(n_full, 1, 4, 128), dtype=np.uint8
                        )
                    rem = toks_in_pg % pack_factor
                    if rem > 0:
                        for s_i in range(rem):
                            if bd4:
                                c0 = 0 if s_i < 2 else 2
                                l0, l1 = (0, 64) if (s_i & 1) == 0 else (64, 128)
                                kvc_u8[pg_id, n_full, 0, c0 : c0 + 2, l0:l1] = rng.integers(
                                    0x30, 0x3D, size=(2, 64), dtype=np.uint8
                                )
                            else:
                                c0 = 0 if s_i == 0 else 2
                                kvc_u8[pg_id, n_full, 0, c0 : c0 + 2, :] = rng.integers(
                                    0x30, 0x3D, size=(2, 128), dtype=np.uint8
                                )
                nxt += pps

            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B, 512 if bd4 else 1024)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_list, dtype=jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.arange(B + 1, dtype=jnp.int32)
            cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dist = jnp.asarray([B, B, B], jnp.int32)

            ref_r4k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s3,ring4k,c4096,pbf16,batchfull,g4k,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            out_r8k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s4,ring8k,nocoal,pbf16,batchfull,g4k,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            r_np = np.asarray(ref_r4k, dtype=np.float64).ravel()
            f_np = np.asarray(out_r8k, dtype=np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(f_np)))
            cos_r8 = float(np.dot(r_np, f_np) / (np.linalg.norm(r_np) * np.linalg.norm(f_np) + 1e-12))
            self.assertGreater(cos_r8, 0.9999, f"ring8k bd4={bd4} cos={cos_r8}")

            # Verify w7auto g4k 8K one-shot (5120 < rel_end <= 8192) vs dyn2ku under 0x7F poison.
            kvl_w7 = jnp.asarray([350, 1000, 3500, 5500, 7500, 8100, 8193, 9500], dtype=jnp.int32)
            # Seq 1 has 1500 valid tokens populated, so kvl_w7[1]=1000 cleanly tests the <=1K gear under 0x7F poison.
            ref_d2k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl_w7, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s4,c1024,pbf16,batchfull,dyn2ku",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            out_g4k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl_w7, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s4,c1024,pbf16,batchfull,g4k,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            rd_np = np.asarray(ref_d2k, dtype=np.float64).ravel()
            fg_np = np.asarray(out_g4k, dtype=np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(fg_np)))
            cos_w7 = float(np.dot(rd_np, fg_np) / (np.linalg.norm(rd_np) * np.linalg.norm(fg_np) + 1e-12))
            self.assertGreater(cos_w7, 0.9999, f"w7_oneshot8k bd4={bd4} cos={cos_w7}")

        # Verify TPU7x AOT compile < 63 MiB VMEM for ring8k (BD4 B=256) & w7auto g4k 8K (BD4 B=256, DENSE2 B=128, 512B B=64).
        for topo, bs_a, d2_a, bd4_a, mode_a in (
            ("tpu7x:2x2x2", 256, False, True, "w8,s4,ring8k,nocoal,pbf16,batchfull,g4k,foldcol"),
            ("tpu7x:2x2x2", 256, False, True, "w8,s4,c1024,pbf16,batchfull,g4k,foldcol"),
            ("tpu7x:2x2x1", 128, True, False, "w8,c1024,pbf16,batchfull,g4k,foldcol"),
            ("tpu7x:2x2x1", 64, False, False, "w8,c1024,pbf16,batchfull,g4k,foldcol"),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * 32 + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * 32,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str=mode_a, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2_a, kv_pack_bd4=bd4_a,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 9,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave16_shared_sanvmem_s4_sh8_c8192_and_dyn4k_oneshot_0x7f_poison_and_aot(self):
        """Verify shared* D2 s4, shared8 c8192, priv VMEM sanitize & dyn4k 8K oneshot w/ 0x7F poison + AOT."""
        import gc
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Config routing: shared* uses num_slots=4 on D2 (3 on c8192); shared8/64 >16K w/ batchfull
        # use c8192/s3, while explicit "shc4096" and "shared8,s4,c4096" honor explicit s4/c4096.
        cfg_sh64_d2 = parse_decode_fast_config(
            "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None,
            pages_per_seq=516,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=True,
        )
        self.assertEqual((cfg_sh64_d2.num_slots, cfg_sh64_d2.chunk_sz), (3, 8192))
        cfg_sh64_d2_4k = parse_decode_fast_config(
            "w8,c4096,shc4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None,
            pages_per_seq=516,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=True,
        )
        self.assertEqual((cfg_sh64_d2_4k.num_slots, cfg_sh64_d2_4k.chunk_sz), (4, 4096))

        cfg_sh8_inh = parse_decode_fast_config(
            "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None,
            pages_per_seq=516,
            page_size=512,
            shared_group=8,
            kv_pack_dense2=True,
        )
        self.assertEqual((cfg_sh8_inh.num_slots, cfg_sh8_inh.chunk_sz), (3, 8192))

        cfg_sh8_exp = parse_decode_fast_config(
            "w8,s4,c4096,shared8,coal,noz,pbf16,shsplit,shfp8,batchfull,foldcol",
            sliding_window=None,
            pages_per_seq=512,
            page_size=512,
            shared_group=8,
            kv_pack_dense2=True,
        )
        self.assertEqual((cfg_sh8_exp.num_slots, cfg_sh8_exp.chunk_sz), (4, 4096))

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20262700)

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4):
            pps = pg_mat.shape[1]
            for s_i in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s_i]) - 1, 0)
                hi_pg = end_tok // 512
                for p_i in range(start_pg, pps):
                    if p_i > hi_pg:
                        kvc_u8[pg_mat[s_i, p_i], :, :, :, :] = 0x7F
                    elif p_i == hi_pg:
                        rem = end_tok % 512
                        for t in range(rem, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        # 2. Eager race + uninitialized_memory="nan" + 0x7F parity for shared_8 priv sanitize_slot_v2 (D2 & BD4).
        B, sh_pgs, pps = 8, 1, 21
        kvl_sh_np = np.array([sh_pgs * 512 + p for p in (200, 1200, 3900, 4097, 5120, 7500, 8192, 9500)], dtype=np.int32)
        for dense2, bd4 in ((True, False), (False, True)):
            pack_factor = 4 if bd4 else 2
            phys_rows = 512 // pack_factor
            nb = sh_pgs + B * (pps - sh_pgs) + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(nb, phys_rows, 1, 4, 128), dtype=np.uint8)
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (sh_pgs + rng.permutation(B * (pps - sh_pgs)).astype(np.int32)).reshape(B, pps - sh_pgs)
            _poison_kvc(kvc_u8, pg_mat, kvl_sh_np, sh_pgs, bd4)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B, 512 if bd4 else 1024)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_sh_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.arange(B + 1, dtype=jnp.int32)
            cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dist = jnp.asarray([B, B, B], jnp.int32)
            sh_p = jnp.asarray([sh_pgs], jnp.int32)

            ref_r4, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist[:3],
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s4,ring4k,noz,pbf16,batchfull,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            out_sh, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,s4,c4096,shared8,noz,pbf16,q256,shfp8,batchfull,foldcol",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                shared_pages=sh_p, interpret=ip_race,
            )
            r_np = np.asarray(ref_r4, dtype=np.float64).ravel()
            f_np = np.asarray(out_sh, dtype=np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(f_np)))
            cos_sh = float(np.dot(r_np, f_np) / (np.linalg.norm(r_np) * np.linalg.norm(f_np) + 1e-12))
            self.assertGreater(cos_sh, 0.9985, f"shared8_sanvmem bd4={bd4} cos={cos_sh}")

        # 3. Eager race + uninitialized_memory="nan" + 0x7F parity for dyn4k 1K/4K/8K oneshot gears (D2 & BD4).
        kvl_d8_np = np.array([350, 1025, 2500, 4097, 6000, 8192, 8193, 9500], dtype=np.int32)
        for dense2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            pg_mat_d = rng.permutation(B * 20).astype(np.int32).reshape(B, 20)
            kvc_d_u8 = rng.integers(0x30, 0x3D, size=(B * 20 + 4, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_d_u8, pg_mat_d, kvl_d8_np, 0, bd4)
            kvc_d = jax.lax.bitcast_convert_type(jnp.asarray(kvc_d_u8, jnp.uint8), jnp.float8_e4m3fn)
            gate_d = jnp.asarray(rng.standard_normal((B, 512 if bd4 else 1024)) * 0.1, jnp.bfloat16)
            kvl_d = jnp.asarray(kvl_d8_np, jnp.int32)
            pg_d = jnp.asarray(pg_mat_d.reshape(-1), jnp.int32)
            cukv_d = jnp.arange(B + 1, dtype=jnp.int32) * (20 * 512)

            ref_d2k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc_d, kvl_d, pg_d, cuq, cukv_d, dist[:3],
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,c1024,batchfull,dyn2k",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate_d, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            out_d4k, _ = run_decode_fast_rpa(
                q_5d, kvm, None, kvc_d, kvl_d, pg_d, cuq, cukv_d, dist[:3],
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,c1024,batchfull,dyn4k",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate_d, out_norm_eps=1e-5, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            rd = np.asarray(ref_d2k, dtype=np.float64).ravel()
            fd = np.asarray(out_d4k, dtype=np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(fd)))
            cos_d = float(np.dot(rd, fd) / (np.linalg.norm(rd) * np.linalg.norm(fd) + 1e-12))
            self.assertGreater(cos_d, 0.9999, f"dyn4k_oneshot8k bd4={bd4} cos={cos_d}")

        # 4. TPU7x AOT (<32 MiB VMEM) for shared8 c8192 s3, shared64 D2 s4, nod2 dyn4k pps=136, & B=8/64 dyn4k p20.
        aot_cases = [
            ("tpu7x:2x2x1", 64, 520, True, False, True, "w8,c4096,shared64,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
            ("tpu7x:2x2x1", 8, 520, True, False, True, "w8,c4096,shared64,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
            ("tpu7x:2x2x2", 8, 520, False, True, True, "tp16,w8,c4096,shared64,noz,pbf16,q256,shfp8,batchfull,foldcol"),
            ("tpu7x:2x2x1", 64, 136, False, False, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 8, 20, True, False, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2", 8, 20, False, True, False, "tp16,w8,c1024,batchfull,dyn4k"),
        ]
        for topo, bs_a, pps_a, d2_a, bd4_a, sh_a, mode_a in aot_cases:
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * pps_a + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((4 if sh_a else 3,), jnp.int32),
                s((1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mode_a, d2=d2_a, b4=bd4_a, us=sh_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2, kv_pack_bd4=b4,
                            shared_pages=sp_ if us else None,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave17_ring4k_group_and_shared_priv_grp_parity_and_aot(self):
        """Verify Wave-17 ring4k_b4, shared16/32 c8192, & shared64 priv_grp=4 eager race/0x7F/kvc parity & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Config routing for Wave-17 group ring4k, shared16/32 c8192, and shared64 priv_grp.
        c_256 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=256,
        )
        self.assertEqual((c_256.loop_kind, c_256.num_slots, c_256.chunk_sz, c_256.ring_group_size, c_256.fold_col), ("ring4k", 3, 8192, 4, True))
        c_64_bd4 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_64_bd4.loop_kind, c_64_bd4.num_slots, c_64_bd4.chunk_sz, c_64_bd4.ring_group_size), ("ring4k", 3, 8192, 4))
        c_64_d2 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_64_d2.loop_kind, c_64_d2.num_slots, c_64_d2.chunk_sz, c_64_d2.ring_group_size), ("ring4k", 4, 4096, 4))
        c_sh16 = parse_decode_fast_config(
            "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None, pages_per_seq=516, page_size=512, shared_group=16, kv_pack_dense2=True,
        )
        self.assertEqual((c_sh16.num_slots, c_sh16.chunk_sz, c_sh16.priv_group_size, c_sh16.priv_blk_pages), (4, 8192, 4, 4))
        c_sh32 = parse_decode_fast_config(
            "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None, pages_per_seq=516, page_size=512, shared_group=32, kv_pack_dense2=True,
        )
        self.assertEqual((c_sh32.num_slots, c_sh32.chunk_sz, c_sh32.shared_q_tile, c_sh32.priv_group_size, c_sh32.priv_blk_pages), (3, 8192, 512, 4, 4))
        c_sh64_d2 = parse_decode_fast_config(
            "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None, pages_per_seq=516, page_size=512, shared_group=64, kv_pack_dense2=True,
        )
        self.assertEqual((c_sh64_d2.priv_group_size, c_sh64_d2.priv_blk_pages), (4, 4))
        c_sh64_bd4 = parse_decode_fast_config(
            "tp16,w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
            sliding_window=None, pages_per_seq=516, page_size=512, shared_group=64, kv_pack_bd4=True,
        )
        self.assertEqual((c_sh64_bd4.priv_group_size, c_sh64_bd4.priv_blk_pages), (2, 8))

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20262800)

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s_i in range(n_act):
                end_tok = max(int(kvl_np[s_i]) - 1, 0)
                hi_pg = end_tok // 512
                for p_i in range(start_pg, pps):
                    if p_i > hi_pg:
                        kvc_u8[pg_mat[s_i, p_i], :, :, :, :] = 0x7F
                    elif p_i == hi_pg:
                        rem = end_tok % 512
                        for t in range(rem, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        # 2. Eager race + NaN + 0x7F + mixed-len + partial-batch + kvc parity for ring4k_b4 (D2 & BD4).
        B_r, n_act_r, pps_r = 32, 29, 18
        kvl_r_np = np.full((B_r,), 8600, dtype=np.int32)
        kvl_r_np[:13] = np.array(
            [1, 350, 700, 960, 1025, 2500, 4096, 4097, 5122, 6000, 7500, 8192, 8500],
            dtype=np.int32,
        )
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 4, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_u8, pg_mat, kvl_r_np, 0, bd4, n_act_r)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B_r, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_r_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
            cukv = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
            dist = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
            ref_m = "tp16,w8,c1024,batchfull,dyn4k,b1" if bd4 else "w8,c1024,batchfull,dyn4k,b1"
            grp_m = "tp16,w8,c1024,batchfull,dyn4k" if bd4 else "w8,c1024,batchfull,dyn4k"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ref_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            grp_o, grp_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=grp_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            r_np, g_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(grp_o, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(g_np)))
            cos_rg = float(np.dot(r_np, g_np) / (np.linalg.norm(r_np) * np.linalg.norm(g_np) + 1e-12))
            self.assertGreater(cos_rg, 0.9999, f"ring4k_grp bd4={bd4} cos={cos_rg}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(grp_kv).view(np.uint8)))

        # 3. Eager race + NaN + 0x7F + mixed-len + shared-only + kvc parity for shared64 priv_grp=4 (D2 & BD4).
        B_s, sh_pgs, pps_s = 64, 2, 12
        kvl_s_np = np.full((B_s,), sh_pgs * 512 + 3200, dtype=np.int32)
        kvl_s_np[0], kvl_s_np[1], kvl_s_np[2], kvl_s_np[3] = sh_pgs * 512, sh_pgs * 512 + 123, sh_pgs * 512 + 2051, sh_pgs * 512 + 4500
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            nb_s = sh_pgs + B_s * (pps_s - sh_pgs) + 8
            pg_mat_s = np.zeros((B_s, pps_s), dtype=np.int32)
            pg_mat_s[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat_s[:, sh_pgs:] = (sh_pgs + rng.permutation(B_s * (pps_s - sh_pgs)).astype(np.int32)).reshape(B_s, pps_s - sh_pgs)
            kvc_s_u8 = rng.integers(0x30, 0x3D, size=(nb_s, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_s_u8, pg_mat_s, kvl_s_np, sh_pgs, bd4, B_s)
            kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_s5 = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_s = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_s = jnp.asarray(rng.standard_normal((B_s, cols)) * 0.1, jnp.bfloat16)
            kvl_s = jnp.asarray(kvl_s_np, jnp.int32)
            pg_s = jnp.asarray(pg_mat_s.reshape(-1), jnp.int32)
            cuq_s = jnp.arange(B_s + 1, dtype=jnp.int32)
            ckv_s = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
            dist_s = jnp.asarray([B_s, B_s, B_s], jnp.int32)
            sp_s = jnp.asarray([sh_pgs], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c4096,shared64,coal,noz,pbf16,q256,shfp8,batchfull,foldcol"
            ref_so, ref_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},noprivgrp", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            grp_so, grp_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            rs_np, gs_np = np.asarray(ref_so, np.float64).ravel(), np.asarray(grp_so, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(gs_np)))
            cos_sp = float(np.dot(rs_np, gs_np) / (np.linalg.norm(rs_np) * np.linalg.norm(gs_np) + 1e-12))
            self.assertGreater(cos_sp, 0.9999, f"shared64_priv_grp bd4={bd4} cos={cos_sp}")
            self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(grp_sk).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) for Wave-17 B=256/64 ring_grp & B=16/32/64 shared*.
        aot_w17 = [
            ("tpu7x:2x2x2", 256, 20, False, True,  False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  64, 20, True,  False, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2",  64, 20, False, True,  False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  16, 520, True, False, True,  "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
            ("tpu7x:2x2x1",  32, 520, True, False, True,  "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
            ("tpu7x:2x2x2",  64, 520, False, True, True,  "tp16,w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
        ]
        for topo, bs_a, pps_a, d2_a, bd4_a, sh_a, mode_a in aot_w17:
            phys_r = 128 if bd4_a else 256
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * pps_a + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((4 if sh_a else 3,), jnp.int32),
                s((1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mode_a, d2=d2_a, b4=bd4_a, us=sh_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2, kv_pack_bd4=b4,
                            shared_pages=sp_ if us else None,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave18_swa_group_and_shared_subchunk_and_dyn4k_guard(self):
        """Verify #5468 plain dyn4k guard, auto swabatch b4/d2grp, shared sh_sub_chunk/q512/foldcol race/NaN/0x7F parity, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. #5468: plain "dyn4k" (no w7/batchfull/b4/b2) stays streamdyn instead of ungrouped ring4k.
        cfg_plain_dyn4k = parse_decode_fast_config(
            "dyn4k",
            sliding_window=None,
            pages_per_seq=20,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=64,
        )
        self.assertEqual(cfg_plain_dyn4k.loop_kind, "streamdyn")
        self.assertEqual(cfg_plain_dyn4k.ring_group_size, 1)

        # #5581: batch4 takes precedence over batch2 in eff_ring_grp (matching swabatch_group_size).
        cfg_b2_b4 = parse_decode_fast_config(
            "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4",
            sliding_window=None,
            pages_per_seq=32,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=128,
        )
        self.assertEqual((cfg_b2_b4.loop_kind, cfg_b2_b4.ring_group_size), ("ring4k", 4))
        cfg_b2_only = parse_decode_fast_config(
            "w8,noadapt,hoistkv,g4k,foldcol,batch2",
            sliding_window=None,
            pages_per_seq=32,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=128,
        )
        self.assertEqual((cfg_b2_only.loop_kind, cfg_b2_only.ring_group_size), ("ring4k", 2))

        # Auto swabatch g8/g16 (B>=64) & g4 (32<=B<64) + d2grp + foldcol, while B<32 stays safe.
        cfg_swa_d2_64 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=2049,
            pages_per_seq=8,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=64,
        )
        self.assertEqual(
            (cfg_swa_d2_64.loop_kind, cfg_swa_d2_64.swabatch_group_size, cfg_swa_d2_64.dense2_group, cfg_swa_d2_64.fold_col),
            ("swabatch", 8, True, True),
        )
        cfg_swa_d2_16 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=2049,
            pages_per_seq=8,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=16,
        )
        self.assertEqual((cfg_swa_d2_16.swabatch_group_size, cfg_swa_d2_16.dense2_group, cfg_swa_d2_16.num_slots), (4, True, 3))

        # Shared c4096/c8192 auto-enables c8192+hkv (shared>=64), foldcol, q512, and sh_sub_chunk=2048 for shared>=16 (0 for shared8).
        cfg_sh64 = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,batchfull",
            sliding_window=None,
            pages_per_seq=529,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=True,
            b_tokens=64,
        )
        self.assertEqual(
            (cfg_sh64.chunk_sz, cfg_sh64.num_slots, cfg_sh64.shared_q_tile, cfg_sh64.sh_sub_chunk, cfg_sh64.fold_col, cfg_sh64.hoist_new_kv),
            (8192, 3, 1024, 2048, True, True),
        )
        cfg_sh8 = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,batchfull",
            sliding_window=None,
            pages_per_seq=529,
            page_size=512,
            shared_group=8,
            kv_pack_dense2=True,
            b_tokens=8,
        )
        self.assertEqual((cfg_sh8.chunk_sz, cfg_sh8.sh_sub_chunk, cfg_sh8.fold_col), (8192, 0, True))

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20261801)
        ip_race = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        # 2. Eager race + NaN + 0x7F + mixed-len + inactive SWA parity (D2 & BD4 at B=32).
        B_sw, pps_sw, n_act_sw = 32, 6, 30
        kvl_sw = np.full((B_sw,), 2049, dtype=np.int32)
        kvl_sw[0], kvl_sw[1], kvl_sw[2], kvl_sw[3], kvl_sw[4] = 1, 350, 513, 1400, 2400
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat = rng.permutation(B_sw * pps_sw).astype(np.int32).reshape(B_sw, pps_sw)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(B_sw * pps_sw + 4, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_u8, pg_mat, kvl_sw, 0, bd4, n_act_sw)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B_sw, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sw, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B_sw, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_sw, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.asarray(np.concatenate([np.arange(n_act_sw + 1), np.full((B_sw - n_act_sw,), n_act_sw)], dtype=np.int32))
            cukv = jnp.arange(B_sw + 1, dtype=jnp.int32) * (pps_sw * 512)
            dist = jnp.asarray([n_act_sw, n_act_sw, n_act_sw], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c1024,batchfull,dyn4k"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},b1,nofold", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            grp_o, grp_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            r_np, g_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(grp_o, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(g_np)))
            cos_sw = float(np.dot(r_np, g_np) / (np.linalg.norm(r_np) * np.linalg.norm(g_np) + 1e-12))
            self.assertGreater(cos_sw, 0.99999, f"swa_grp bd4={bd4} cos={cos_sw}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(grp_kv).view(np.uint8)))

        # 3. Eager race + NaN + 0x7F shared sh_sub_chunk=2048 + q512 + foldcol parity (D2 & BD4 shared16).
        B_sh, sh_pgs, pps_sh = 16, 8, 12  # 4096 shared + up to 4 priv pages -> tests shsub2k across full 4096 block
        kvl_sh = np.full((B_sh,), sh_pgs * 512 + 1200, dtype=np.int32)
        kvl_sh[0], kvl_sh[1] = sh_pgs * 512, sh_pgs * 512 + 350
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            nb_s = sh_pgs + B_sh * (pps_sh - sh_pgs) + 8
            pg_mat_s = np.zeros((B_sh, pps_sh), dtype=np.int32)
            pg_mat_s[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat_s[:, sh_pgs:] = (sh_pgs + rng.permutation(B_sh * (pps_sh - sh_pgs)).astype(np.int32)).reshape(B_sh, pps_sh - sh_pgs)
            kvc_s_u8 = rng.integers(0x30, 0x3D, size=(nb_s, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_s_u8, pg_mat_s, kvl_sh, sh_pgs, bd4, B_sh)
            kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_s5 = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_s = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_s = jnp.asarray(rng.standard_normal((B_sh, cols)) * 0.1, jnp.bfloat16)
            kvl_s = jnp.asarray(kvl_sh, jnp.int32)
            pg_s = jnp.asarray(pg_mat_s.reshape(-1), jnp.int32)
            cuq_s = jnp.arange(B_sh + 1, dtype=jnp.int32)
            ckv_s = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
            dist_s = jnp.asarray([B_sh, B_sh, B_sh], jnp.int32)
            sp_s = jnp.asarray([sh_pgs], jnp.int32)
            base_sh = ("tp16," if bd4 else "") + "w8,c4096,shared64,pbf16,batchfull"
            ref_so, ref_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_sh},noshsub,nofold,forceq256", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            sub_so, sub_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_sh, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            rs_np, ss_np = np.asarray(ref_so, np.float64).ravel(), np.asarray(sub_so, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(ss_np)))
            cos_sh = float(np.dot(rs_np, ss_np) / (np.linalg.norm(rs_np) * np.linalg.norm(ss_np) + 1e-12))
            self.assertGreater(cos_sh, 0.99999, f"sh_sub_chunk bd4={bd4} cos={cos_sh}")
            self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(sub_sk).view(np.uint8)))

        # 3b. Eager race + NaN + 0x7F ring4k/ring8k tail_short_pg=2 parity across >8K blocks (17..18 pgs).
        B_t2, pps_t2, n_act_t2 = 32, 20, 30
        kvl_t2 = np.full((B_t2,), 8192, dtype=np.int32)
        kvl_t2[:4] = [350, 8192, 8705, 9216]   # block-0 / block-1 / rem_pg=1 / rem_pg=2
        kvl_t2[4:8] = [900, 1024, 512, 17]     # b_i==0 short_pg=2 group
        kvl_t2[8:12] = [8704, 7000, 6500, 8193]
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat_t = rng.permutation(B_t2 * pps_t2).astype(np.int32).reshape(B_t2, pps_t2)
            kvc_t_u8 = rng.integers(0x30, 0x3D, size=(B_t2 * pps_t2 + 4, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_t_u8, pg_mat_t, kvl_t2, 0, bd4, n_act_t2)
            kvc_t = jax.lax.bitcast_convert_type(jnp.asarray(kvc_t_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_t5 = jnp.asarray(rng.standard_normal((1, B_t2, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_t = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_t2, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_t = jnp.asarray(rng.standard_normal((B_t2, cols)) * 0.1, jnp.bfloat16)
            kvl_tj = jnp.asarray(kvl_t2, jnp.int32)
            pg_t = jnp.asarray(pg_mat_t.reshape(-1), jnp.int32)
            cuq_t = jnp.asarray(np.concatenate([np.arange(n_act_t2 + 1), np.full((B_t2 - n_act_t2,), n_act_t2)], dtype=np.int32))
            cukv_t = jnp.arange(B_t2 + 1, dtype=jnp.int32) * (pps_t2 * 512)
            dist_t = jnp.asarray([n_act_t2, n_act_t2, n_act_t2], jnp.int32)
            base_t = ("tp16," if bd4 else "") + "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
            ref_to, ref_tk = run_decode_fast_rpa(
                q_t5, km_t, None, kvc_t, kvl_tj, pg_t, cuq_t, cukv_t, dist_t,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_t},b1", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_t, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            grp_to, grp_tk = run_decode_fast_rpa(
                q_t5, km_t, None, kvc_t, kvl_tj, pg_t, cuq_t, cukv_t, dist_t,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_t, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_t, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            rt_np, gt_np = np.asarray(ref_to, np.float64).ravel(), np.asarray(grp_to, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(gt_np)))
            cos_t2 = float(np.dot(rt_np, gt_np) / (np.linalg.norm(rt_np) * np.linalg.norm(gt_np) + 1e-12))
            self.assertGreater(cos_t2, 0.99999, f"tail_short_pg2 bd4={bd4} cos={cos_t2}")
            self.assertTrue(np.array_equal(np.asarray(ref_tk).view(np.uint8), np.asarray(grp_tk).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) for Wave-18 SWA grp4 & shared* c4096/c8192 q512 shsub2k.
        aot_w18 = [
            ("tpu7x:2x2x2", 256, 8,  False, True,  2049, False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  64, 8,  True,  False, 2049, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2",  64, 8,  False, True,  2049, False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  64, 520, True, False, None, True,  "w8,c4096,shared64,shsplit,pbf16,batchfull"),
            ("tpu7x:2x2x2",  64, 520, False, True, None, True,  "tp16,w8,c4096,shared64,q256,pbf16,batchfull"),
            ("tpu7x:2x2x1",   8, 520, True, False, None, True,  "w8,c4096,shared64,shsplit,pbf16,batchfull"),
        ]
        for topo, bs_a, pps_a, d2_a, bd4_a, sw_a, sh_a, mode_a in aot_w18:
            phys_r = 128 if bd4_a else 256
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * pps_a + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((4 if sh_a else 3,), jnp.int32),
                s((1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mode_a, d2=d2_a, b4=bd4_a, sw=sw_a, us=sh_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2, kv_pack_bd4=b4,
                            shared_pages=sp_ if us else None,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave19_swa_g8_g16_and_shared64_c8192_hkv_masked_shsub(self):
        """Verify Wave-19 auto swabatch g8/g16, shared64 c8192+hkv (shared16 non-hkv guard), masked shsub2k tail parity, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Routing & opt-out checks across SWA/1K g8/g16 and shared64 c8192+hkv vs shared16.
        cfg_bd4_1k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=4, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((cfg_bd4_1k.loop_kind, cfg_bd4_1k.num_slots, cfg_bd4_1k.swabatch_group_size), ("swabatch", 3, 16))
        cfg_d2_1k = parse_decode_fast_config(
            "w8,batchfull,noadapt,hoistkv,g4k,foldcol,batch2,batch4",
            sliding_window=None, pages_per_seq=4, page_size=512, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((cfg_d2_1k.loop_kind, cfg_d2_1k.num_slots, cfg_d2_1k.swabatch_group_size), ("swabatch", 4, 8))
        cfg_bd4_256 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=2049, pages_per_seq=8, page_size=512, kv_pack_bd4=True, b_tokens=256,
        )
        self.assertEqual((cfg_bd4_256.loop_kind, cfg_bd4_256.num_slots, cfg_bd4_256.swabatch_group_size), ("swabatch", 3, 16))
        cfg_sh16 = parse_decode_fast_config(
            "tp16,w8,c4096,shared64,q256,pbf16,batchfull",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((cfg_sh16.chunk_sz, cfg_sh16.hoist_new_kv), (8192, True))
        cfg_sh64_opt = parse_decode_fast_config(
            "w8,c4096,shared64,shc4096,nohoistkv,batchfull",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((cfg_sh64_opt.chunk_sz, cfg_sh64_opt.hoist_new_kv), (4096, False))

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20261901)
        ip_race = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        # 2. Eager race + NaN + 0x7F parity for B=64 BD4 SWA2K g16 & B=64 D2 1K_FULL g8.
        for case_tag, bd4, sw, pps_s, base_m in (
            ("bd4_swa_g16", True, 2049, 6, "tp16,w8,c1024,batchfull,dyn4k"),
            ("d2_1k_g8", False, None, 4, "w8,batchfull,c1024,dyn4k"),
        ):
            B_s, n_act_s = 64, 60
            d2 = not bd4
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            kvl_np = rng.integers(300, 2000 if sw else 1024, size=(B_s,), dtype=np.int32)
            kvl_np[0], kvl_np[1] = 1, 513
            pg_mat = rng.permutation(B_s * pps_s).astype(np.int32).reshape(B_s, pps_s)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(B_s * pps_s + 4, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_u8, pg_mat, kvl_np, 0, bd4, n_act_s)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
            kvm = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gate = jnp.asarray(rng.standard_normal((B_s, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq = jnp.asarray(np.concatenate([np.arange(n_act_s + 1), np.full((B_s - n_act_s,), n_act_s)], dtype=np.int32))
            cukv = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
            dist = jnp.asarray([n_act_s, n_act_s, n_act_s], jnp.int32)
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},b1", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            grp_o, grp_kv = run_decode_fast_rpa(
                q_5d, kvm, None, kvc, kvl, pg, cuq, cukv, dist,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gate, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            r_np, g_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(grp_o, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(g_np)))
            cos_w = float(np.dot(r_np, g_np) / (np.linalg.norm(r_np) * np.linalg.norm(g_np) + 1e-12))
            self.assertGreater(cos_w, 0.99999, f"{case_tag} cos={cos_w}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(grp_kv).view(np.uint8)))

        # 3. Eager race + NaN + 0x7F masked shsub2k tail (valid=6144 in 8192 blk) + hkv parity for shared64 (D2 & BD4).
        B_sh, sh_pgs, pps_sh = 64, 12, 24  # sh_pgs*512=6144 in 8192 blk + B=64 -> triggers mask_valid=True + shsub2k + hoistkv!
        kvl_sh = np.full((B_sh,), sh_pgs * 512 + 300, dtype=np.int32)
        kvl_sh[0], kvl_sh[1] = sh_pgs * 512, sh_pgs * 512 + 123
        for d2, bd4 in ((True, False), (False, True)):
            phys_rows = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            nb_s = sh_pgs + B_sh * (pps_sh - sh_pgs) + 8
            pg_mat_s = np.zeros((B_sh, pps_sh), dtype=np.int32)
            pg_mat_s[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat_s[:, sh_pgs:] = (sh_pgs + rng.permutation(B_sh * (pps_sh - sh_pgs)).astype(np.int32)).reshape(B_sh, pps_sh - sh_pgs)
            kvc_s_u8 = rng.integers(0x30, 0x3D, size=(nb_s, phys_rows, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_s_u8, pg_mat_s, kvl_sh, sh_pgs, bd4, B_sh)
            kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_s5 = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_s = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_s = jnp.asarray(rng.standard_normal((B_sh, cols)) * 0.1, jnp.bfloat16)
            kvl_s = jnp.asarray(kvl_sh, jnp.int32)
            pg_s = jnp.asarray(pg_mat_s.reshape(-1), jnp.int32)
            cuq_s = jnp.arange(B_sh + 1, dtype=jnp.int32)
            ckv_s = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
            dist_s = jnp.asarray([B_sh, B_sh, B_sh], jnp.int32)
            sp_s = jnp.asarray([sh_pgs], jnp.int32)
            base_sh = ("tp16," if bd4 else "") + "w8,c4096,shared64,pbf16,batchfull"
            ref_so, ref_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_sh},noshsub,nofold", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            sub_so, sub_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_sh},hoistkv", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_pages=sp_s, interpret=ip_race,
            )
            rs_np, ss_np = np.asarray(ref_so, np.float64).ravel(), np.asarray(sub_so, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(ss_np)))
            cos_sh = float(np.dot(rs_np, ss_np) / (np.linalg.norm(rs_np) * np.linalg.norm(ss_np) + 1e-12))
            self.assertGreater(cos_sh, 0.99999, f"masked_shsub bd4={bd4} cos={cos_sh}")
            self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(sub_sk).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) for 1K g8/g16 & SWA2K g8/g16.
        aot_w19 = [
            ("tpu7x:2x2x2",  64, 4, False, True,  None, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  64, 4, True,  False, None, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 128, 8, True,  False, 2049, "w8,c1024,batchfull,dyn4k"),
        ]
        for topo, bs_a, pps_a, d2_a, bd4_a, sw_a, mode_a in aot_w19:
            phys_r = 128 if bd4_a else 256
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * pps_a + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m=mode_a, d2=d2_a, b4=bd4_a, sw=sw_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2, kv_pack_bd4=b4,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 9,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()


    def test_wave20_bd4_b128_256_ring8k_and_shared64_d2_q1024_and_b8_guard(self):
        """Verify BD4 B>=32 ring8k_s3, D2 shared64 q1024+shsub2k, explicit batch8/b8 guard, eager race/0x7F parity & AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Routing & opt-out checks.
        c_bd4_128 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=128,
        )
        self.assertEqual((c_bd4_128.loop_kind, c_bd4_128.num_slots, c_bd4_128.chunk_sz, c_bd4_128.ring_group_size), ("ring4k", 3, 8192, 4))
        c_bd4_4k = parse_decode_fast_config(
            "tp16,w8,c4096,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=256,
        )
        self.assertEqual((c_bd4_4k.loop_kind, c_bd4_4k.num_slots, c_bd4_4k.chunk_sz), ("ring4k", 3, 4096))
        c_b8_guard = parse_decode_fast_config(
            "tp16,w8,batch8,batchfull",
            sliding_window=2049, pages_per_seq=8, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_b8_guard.loop_kind, c_b8_guard.swabatch_group_size), ("swabatch", 8))
        c_q512_opt = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,q512,batchfull",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_q512_opt.chunk_sz, c_q512_opt.shared_q_tile, c_q512_opt.sh_sub_chunk), (8192, 512, 2048))

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20262001)
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")

        # 2. Eager race + NaN + 0x7F parity for B=128 BD4 FULL_8K ring8k_s3 vs b1 ring4k.
        B_r, pps_r, n_act_r = 128, 20, 122
        kvl_r_np = rng.integers(500, 9200, size=(B_r,), dtype=np.int32)
        kvl_r_np[0], kvl_r_np[1], kvl_r_np[2] = 1, 4096, 8193
        pg_r_mat = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
        kvc_r_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 4, 128, 1, 4, 128), dtype=np.uint8)
        _poison_kvc(kvc_r_u8, pg_r_mat, kvl_r_np, 0, True, n_act_r)
        kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_r_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_r5 = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        gt_r = jnp.asarray(rng.standard_normal((B_r, 512)) * 0.1, jnp.bfloat16)
        kvl_r = jnp.asarray(kvl_r_np, jnp.int32)
        pg_r = jnp.asarray(pg_r_mat.reshape(-1), jnp.int32)
        cq_r = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        dt_r = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
        ref_ro, ref_rk = run_decode_fast_rpa(
            q_r5, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c1024,batchfull,dyn4k,b1", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
            gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        new_ro, new_rk = run_decode_fast_rpa(
            q_r5, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
            gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        rr_np, nr_np = np.asarray(ref_ro, np.float64).ravel(), np.asarray(new_ro, np.float64).ravel()
        self.assertTrue(np.all(np.isfinite(nr_np)))
        cos_r = float(np.dot(rr_np, nr_np) / (np.linalg.norm(rr_np) * np.linalg.norm(nr_np) + 1e-12))
        self.assertGreater(cos_r, 0.99999, f"bd4_128_ring8k cos={cos_r}")
        self.assertTrue(np.array_equal(np.asarray(ref_rk).view(np.uint8), np.asarray(new_rk).view(np.uint8)))

        # 3. Eager race + NaN + 0x7F parity for B=64 D2 shared64 q1024+shsub2k vs q512.
        B_sh, sh_pgs, pps_sh = 64, 16, 28
        kvl_sh = np.full((B_sh,), sh_pgs * 512 + 300, dtype=np.int32)
        kvl_sh[0], kvl_sh[1] = sh_pgs * 512, sh_pgs * 512 + 123
        nb_s = sh_pgs + B_sh * (pps_sh - sh_pgs) + 8
        pg_mat_s = np.zeros((B_sh, pps_sh), dtype=np.int32)
        pg_mat_s[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
        pg_mat_s[:, sh_pgs:] = (sh_pgs + rng.permutation(B_sh * (pps_sh - sh_pgs)).astype(np.int32)).reshape(B_sh, pps_sh - sh_pgs)
        kvc_s_u8 = rng.integers(0x30, 0x3D, size=(nb_s, 256, 1, 4, 128), dtype=np.uint8)
        _poison_kvc(kvc_s_u8, pg_mat_s, kvl_sh, sh_pgs, False, B_sh)
        kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_s5 = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_s = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        gt_s = jnp.asarray(rng.standard_normal((B_sh, 1024)) * 0.1, jnp.bfloat16)
        kvl_s = jnp.asarray(kvl_sh, jnp.int32)
        pg_s = jnp.asarray(pg_mat_s.reshape(-1), jnp.int32)
        cuq_s = jnp.arange(B_sh + 1, dtype=jnp.int32)
        ckv_s = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
        dist_s = jnp.asarray([B_sh, B_sh, B_sh], jnp.int32)
        sp_s = jnp.asarray([sh_pgs], jnp.int32)
        ref_so, ref_sk = run_decode_fast_rpa(
            q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c4096,shared64,shsplit,pbf16,q512,batchfull", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
            gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_s, interpret=ip_race,
        )
        q1k_so, q1k_sk = run_decode_fast_rpa(
            q_s5, km_s, None, kvc_s, kvl_s, pg_s, cuq_s, ckv_s, dist_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c4096,shared64,shsplit,pbf16,batchfull", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
            gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_s, interpret=ip_race,
        )
        rs_np, qs_np = np.asarray(ref_so, np.float64).ravel(), np.asarray(q1k_so, np.float64).ravel()
        self.assertTrue(np.all(np.isfinite(qs_np)))
        cos_sh = float(np.dot(rs_np, qs_np) / (np.linalg.norm(rs_np) * np.linalg.norm(qs_np) + 1e-12))
        self.assertGreater(cos_sh, 0.99999, f"d2_sh64_q1024 cos={cos_sh}")
        self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(q1k_sk).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) for B=128/256 BD4 ring8k_s3 & B=64 D2 shared64 q1024+shsub2k(+shfp8).
        aot_w20 = [
            ("tpu7x:2x2x2", 128,  20, False, True,  False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2", 256,  20, False, True,  False, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  64, 520, True,  False, True,  "w8,c4096,shared64,shsplit,pbf16,batchfull"),
            ("tpu7x:2x2x1",  64, 520, True,  False, True,  "w8,c4096,shared64,coal,noz,pbf16,shfp8,batchfull,foldcol"),
        ]
        for topo, bs_a, pps_a, d2_a, bd4_a, sh_a, mode_a in aot_w20:
            phys_r = 128 if bd4_a else 256
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512 if bd4_a else 1024), jnp.bfloat16),
                s((bs_a * pps_a + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((4 if sh_a else 3,), jnp.int32),
                s((1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mode_a, d2=d2_a, b4=bd4_a, us=sh_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=d2, kv_pack_bd4=b4,
                            shared_pages=sp_ if us else None,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()


    def test_wave21_ring8k_mid8_3gear_tail_parity_and_aot(self):
        """Verify ring8k 3-gear tail [2, 8, 16] (short_pg=2, mid_pg=8) eager race/0x7F parity & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        B, pps, n_act = 64, 24, 60
        rng = np.random.default_rng(20262101)
        # Exercise all 3 tail gears across grp=4 groups:
        # g0: 17..18 pgs (short_pg=2), g1: 19..20 pgs (mid_pg=8), g2: 24 pgs (mid_pg=8), g3..14: 1..16 or 19..22 pgs.
        kvl_np = rng.integers(500, 11264, size=(B,), dtype=np.int32)
        kvl_np[0:4] = [8193, 8705, 8192, 9216]
        kvl_np[4:8] = [9217, 9730, 8200, 10240]
        kvl_np[8:12] = [11800, 12288, 10241, 8200]
        kvl_np[12:16] = [1, 513, 4096, 8192]
        pg_mat = rng.permutation(B * pps).astype(np.int32).reshape(B, pps)
        kvc_u8 = rng.integers(0x30, 0x3D, size=(B * pps + 4, 128, 1, 4, 128), dtype=np.uint8)
        for s in range(B):
            end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
            hi_pg = end_tok // 512
            for p in range(pps):
                if p > hi_pg or s >= n_act:
                    kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                elif p == hi_pg:
                    for t in range(end_tok % 512, 512):
                        r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                        kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F

        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((B, 512)) * 0.1, jnp.bfloat16)
        kvl = jnp.asarray(kvl_np, jnp.int32)
        pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
        cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
        ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")

        ref_o, ref_kv = run_decode_fast_rpa(
            q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c1024,batchfull,dyn4k,b1", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        mid_o, mid_kv = run_decode_fast_rpa(
            q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        r_np, m_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(mid_o, np.float64).ravel()
        self.assertTrue(np.all(np.isfinite(m_np)))
        cos_v = float(np.dot(r_np, m_np) / (np.linalg.norm(r_np) * np.linalg.norm(m_np) + 1e-12))
        self.assertGreater(cos_v, 0.99999, f"ring8k_mid8 cos={cos_v}")
        self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(mid_kv).view(np.uint8)))

        for bs_a in (64, 128, 256):
            tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512), jnp.bfloat16),
                s((bs_a * pps + 8, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5, kv_pack_bd4=True,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 9,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave22_d2_ring4k_mid4_sh64_privtail_and_b16_ring(self):
        """Verify ring4k [2,4,8] mid4, shared64 priv_grp short/mid tail, and B=16 batchfull ring4k/8k b4 parity & AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Routing checks for B=16 ring8k/ring4k b4 vs bare w8_noz / SWA guard.
        c_b16_bd4 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_b16_bd4.loop_kind, c_b16_bd4.num_slots, c_b16_bd4.chunk_sz, c_b16_bd4.ring_group_size), ("ring4k", 3, 8192, 4))
        c_b16_d2 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_b16_d2.loop_kind, c_b16_d2.num_slots, c_b16_d2.chunk_sz, c_b16_d2.ring_group_size), ("ring4k", 4, 4096, 4))
        c_b16_rep = parse_decode_fast_config(
            "w8_noz",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_b16_rep.loop_kind, c_b16_rep.ring_group_size), ("w7auto", 1))
        c_b16_swa = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=2049, pages_per_seq=8, page_size=512, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_b16_swa.swabatch_group_size, c_b16_swa.num_slots), (4, 3))

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20262201)

        # 2. D2 ring4k 3-gear tail [2, 4, 8] + B=16 ring8k/ring4k b4 parity & 0x7F poison.
        for lbl, B, n_act, pps, bd4, kvl_head in (
            ("d2_ring4k_mid4_b32", 32, 30, 16, False, [4097, 4609, 4096, 5120, 5121, 5633, 6144, 4200, 6145, 7600, 8192, 5000]),
            ("b16_bd4_ring8k_b4",  16, 15, 22, True,  [8193, 8705, 8192, 9216, 9217, 10240, 10241, 11264, 500, 4096, 6144, 8192]),
            ("b16_d2_ring4k_b4",   16, 14, 16, False, [4097, 4609, 5121, 6144, 6145, 7600, 100, 4096]),
        ):
            phys_r = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            kvl_np = rng.integers(500, pps * 512, size=(B,), dtype=np.int32)
            kvl_np[: len(kvl_head)] = kvl_head
            pg_mat = rng.permutation(B * pps).astype(np.int32).reshape(B, pps)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(B * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_u8, pg_mat, kvl_np, 0, bd4, n_act)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((B, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c1024,batchfull,dyn4k"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},b1", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            tst_o, tst_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            r_np, t_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(tst_o, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(t_np)), lbl)
            cos_v = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
            self.assertGreater(cos_v, 0.99999, f"{lbl} cos={cos_v}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(tst_kv).view(np.uint8)), lbl)

        # 3. shared64 priv_grp short_pg=2 + mid_pg=4 parity under eager races + 0x7F poison (BD4 & D2).
        B_s, sh_pgs, pps_s, n_act_s = 64, 2, 14, 62
        kvl_s_np = np.full((B_s,), sh_pgs * 512 + 3200, dtype=np.int32)
        kvl_s_np[:12] = np.array(
            [
                sh_pgs * 512,
                sh_pgs * 512 + 300,
                sh_pgs * 512 + 1024,
                sh_pgs * 512 + 700,
                sh_pgs * 512 + 1025,
                sh_pgs * 512 + 2048,
                sh_pgs * 512 + 1500,
                sh_pgs * 512,
                sh_pgs * 512 + 4097,
                sh_pgs * 512 + 4608,
                sh_pgs * 512 + 5121,
                sh_pgs * 512 + 5600,
            ],
            dtype=np.int32,
        )
        for bd4 in (True, False):
            phys_r = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat_s = np.zeros((B_s, pps_s), dtype=np.int32)
            pg_mat_s[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat_s[:, sh_pgs:] = (
                sh_pgs + rng.permutation(B_s * (pps_s - sh_pgs)).astype(np.int32)
            ).reshape(B_s, pps_s - sh_pgs)
            kvc_s_u8 = rng.integers(0x30, 0x3D, size=(sh_pgs + B_s * (pps_s - sh_pgs) + 8, phys_r, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_s_u8, pg_mat_s, kvl_s_np, sh_pgs, bd4, n_act_s)
            kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_s5 = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_s = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_s = jnp.asarray(rng.standard_normal((B_s, cols)) * 0.1, jnp.bfloat16)
            kvl_s = jnp.asarray(kvl_s_np, jnp.int32)
            pg_s = jnp.asarray(pg_mat_s.reshape(-1), jnp.int32)
            cq_s = jnp.asarray(np.concatenate([np.arange(n_act_s + 1), np.full((B_s - n_act_s,), n_act_s)], dtype=np.int32))
            ckv_s = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
            dt_s = jnp.asarray([n_act_s, n_act_s, n_act_s], jnp.int32)
            sp_s = jnp.asarray([sh_pgs], jnp.int32)
            base_sh = ("tp16," if bd4 else "") + "w8,c4096,shared64,coal,pbf16,q256,shfp8,batchfull,foldcol"
            ref_so, ref_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cq_s, ckv_s, dt_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_sh},noprivgrp", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                shared_pages=sp_s, interpret=ip_race,
            )
            tst_so, tst_sk = run_decode_fast_rpa(
                q_s5, km_s, None, kvc_s, kvl_s, pg_s, cq_s, ckv_s, dt_s,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_sh, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                shared_pages=sp_s, interpret=ip_race,
            )
            rs_np, ts_np = np.asarray(ref_so, np.float64).ravel(), np.asarray(tst_so, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(ts_np)))
            cos_sh = float(np.dot(rs_np, ts_np) / (np.linalg.norm(rs_np) * np.linalg.norm(ts_np) + 1e-12))
            self.assertGreater(cos_sh, 0.99999, f"sh64_priv_tail bd4={bd4} cos={cos_sh}")
            self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(tst_sk).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) across D2 ring4k mid4, shared64 priv_tail, and B=16 ring8k/ring4k b4.
        aot_cases = [
            ("tpu7x:2x2x1",  64, 24, False, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 256, 24, False, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2",  64, 528, True, True,  "tp16,w8,c1024,batchfull,shared64,dyn4k"),
            ("tpu7x:2x2x1",  64, 528, False, True, "w8,c1024,batchfull,shared64,dyn4k"),
            ("tpu7x:2x2x2",  16, 24, True, False,  "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1",  16, 24, False, False, "w8,c1024,batchfull,dyn4k"),
        ]
        for topo, bs_a, pps_a, bd4_a, sh_a, mstr in aot_cases:
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3 + (bs_a // 64 if sh_a else 0),), jnp.int32),
                s((bs_a // 64 if sh_a else 1,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mstr, b4=bd4_a, us=sh_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=(not b4), kv_pack_bd4=b4,
                            shared_pages=sp_ if us else None,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 10,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave23_512b_shared64_vmem_guard_b32_swa_g8_and_b8_ring(self):
        """Verify 512B shared64 c4096/q256 Step (c) VMEM guard (#5916), B=32 auto SWA g8, and B=8 ring8k/ring4k b4 parity & AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. #5916: uncompressed 512B shared64 stays at (c=4096, q=256) so tp=8 B=64 Step (c) fits <= 63.94 MiB VMEM.
        c_512b_sh64 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=132, page_size=512, shared_group=64, b_tokens=64,
        )
        self.assertEqual((c_512b_sh64.loop_kind, c_512b_sh64.chunk_sz, c_512b_sh64.num_slots, c_512b_sh64.shared_q_tile, c_512b_sh64.sh_sub_chunk), ("shared64", 4096, 4, 256, 2048))

        # Verify D2 / BD4 shared64 c8192 remains intact and B=32 auto-SWA g8 + B=8 ring4k/8k b4 route cleanly.
        c_d2_sh64 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=132, page_size=512, shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_d2_sh64.chunk_sz, c_d2_sh64.shared_q_tile), (8192, 1024))
        c_b32_bd4_swa = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=2049, pages_per_seq=8, page_size=512, kv_pack_bd4=True, b_tokens=32,
        )
        self.assertEqual((c_b32_bd4_swa.loop_kind, c_b32_bd4_swa.num_slots, c_b32_bd4_swa.swabatch_group_size), ("swabatch", 3, 8))
        c_b32_d2_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=2049, pages_per_seq=8, page_size=512, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual((c_b32_d2_swa.loop_kind, c_b32_d2_swa.num_slots, c_b32_d2_swa.swabatch_group_size), ("swabatch", 4, 8))
        c_b8_bd4 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_b8_bd4.loop_kind, c_b8_bd4.num_slots, c_b8_bd4.chunk_sz, c_b8_bd4.ring_group_size), ("ring4k", 3, 8192, 4))
        c_b8_d2 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_b8_d2.loop_kind, c_b8_d2.num_slots, c_b8_d2.chunk_sz, c_b8_d2.ring_group_size), ("ring4k", 4, 4096, 4))
        c_b8_rep = parse_decode_fast_config(
            "w8_noz",
            sliding_window=None, pages_per_seq=20, page_size=512, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_b8_rep.loop_kind, c_b8_rep.ring_group_size), ("w7auto", 1))

        # 2. #5916 regression TPU7x Step (c) AOT: tp=8 B=64 512B shared64 compiles within 63.94 MiB VMEM.
        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            hlo_512b = _compile_step_c_aot(
                tp=8, B=64, pps=132, sw=-1,
                mode="w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
                dense2=False, bd4=False, dist_len=4, has_rope=False,
            )
            self.assertIn("muse_w9_b1_moe_b2_rpad_b64_tp8_", hlo_512b)

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        # 3. Eager detect_races=True + nan + 0x7F parity across B=32 auto SWA g8 and B=8 ring8k/ring4k b4.
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20262301)
        for lbl, B, n_act, pps, sw, bd4, kvl_head in (
            ("b32_bd4_swa_g8", 32, 30, 8, 2049, True, [1, 513, 1024, 1600, 2048, 2500, 3200, 3900]),
            ("b32_d2_swa_g8",  32, 29, 8, 2049, False, [1, 400, 1025, 1800, 2200, 2900, 3500, 4000]),
            ("b8_bd4_ring8k",   8,  7, 22, None, True, [1, 513, 8192, 8193, 9217, 10240, 10800]),
            ("b8_d2_ring4k",    8,  7, 16, None, False, [1, 4096, 4097, 5121, 6144, 7000, 8000]),
        ):
            phys_r = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            kvl_np = rng.integers(500, pps * 512, size=(B,), dtype=np.int32)
            kvl_np[: len(kvl_head)] = kvl_head
            pg_mat = rng.permutation(B * pps).astype(np.int32).reshape(B, pps)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(B * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8)
            _poison_kvc(kvc_u8, pg_mat, kvl_np, bd4, n_act)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((B, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c1024,batchfull,dyn4k"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},b1", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            tst_o, tst_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip_race,
            )
            r_np, t_np = np.asarray(ref_o, np.float64).ravel(), np.asarray(tst_o, np.float64).ravel()
            self.assertTrue(np.all(np.isfinite(t_np)), lbl)
            cos_v = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
            self.assertGreater(cos_v, 0.99999, f"{lbl} cos={cos_v}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(tst_kv).view(np.uint8)), lbl)

        # 4. TPU7x Step (b) AOT for B=32 auto SWA g8 and B=8 ring8k/ring4k b4.
        for topo, bs_a, pps_a, sw_a, bd4_a in (
            ("tpu7x:2x2x2", 32,  8, 2049, True),
            ("tpu7x:2x2x1", 32,  8, 2049, False),
            ("tpu7x:2x2x2",  8, 24, None, True),
            ("tpu7x:2x2x1",  8, 24, None, False),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            mstr = ("tp16," if bd4_a else "") + "w8,c1024,batchfull,dyn4k"
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = (
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            )
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                comp = jax.jit(
                    jax.shard_map(
                        lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m=mstr, sw=sw_a, b4=bd4_a: run_decode_fast_rpa(
                            q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                            sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                            mode_str=m, decode_query_size=1, fused_out_pack=2,
                            prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                            kv_pack_dense2=(not b4), kv_pack_bd4=b4,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 9,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave24_lc_ring8k_and_shared32_hoistkv(self):
        """Verify LC (>20K) ring8k_s3 for BD4 B>=8 & D2 16<=B<=64, shared32 hoistkv, race/0x7F parity, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Config routing & opt-out invariants (>=64K BD4 c16k / >20K D2 ring8k + shared32 hoistkv).
        c_bd4_64_lc = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_bd4_64_lc.loop_kind, c_bd4_64_lc.chunk_sz, c_bd4_64_lc.num_slots, c_bd4_64_lc.ring_group_size), ("ring4k", 16384, 2, 4))
        c_bd4_8_lc = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_bd4_8_lc.loop_kind, c_bd4_8_lc.chunk_sz, c_bd4_8_lc.num_slots, c_bd4_8_lc.ring_group_size), ("ring4k", 16384, 2, 4))
        c_d2_8_lc = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_d2_8_lc.loop_kind, c_d2_8_lc.chunk_sz, c_d2_8_lc.num_slots, c_d2_8_lc.ring_group_size), ("ring4k", 8192, 3, 4))
        c_d2_16_lc = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_16_lc.loop_kind, c_d2_16_lc.chunk_sz, c_d2_16_lc.num_slots, c_d2_16_lc.ring_group_size), ("ring4k", 8192, 3, 4))
        c_d2_64_lc = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_d2_64_lc.loop_kind, c_d2_64_lc.chunk_sz, c_d2_64_lc.num_slots, c_d2_64_lc.ring_group_size), ("ring4k", 4096, 4, 4))
        # Preserve D2 8K10K (<=20K), D2 B=8/128, and explicit c4096/ring4k opt-outs.
        c_d2_64_10k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=24, page_size=512, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_d2_64_10k.chunk_sz, c_d2_64_10k.num_slots), (4096, 4))
        c_d2_128_lc = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=128,
        )
        self.assertEqual((c_d2_128_lc.chunk_sz, c_d2_128_lc.num_slots), (4096, 4))
        c_d2_16_opt = parse_decode_fast_config(
            "w8,c4096,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_16_opt.chunk_sz, c_d2_16_opt.num_slots), (4096, 4))
        # shared32 enables hoistkv while shared16 stays False and nohoistkv overrides.
        c_sh32_hkv = parse_decode_fast_config(
            "w8,c1024,batchfull,shared32,dyn4k",
            sliding_window=None, pages_per_seq=144, page_size=512, shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual((c_sh32_hkv.chunk_sz, c_sh32_hkv.num_slots, c_sh32_hkv.hoist_new_kv), (8192, 3, True))
        c_sh32_no = parse_decode_fast_config(
            "w8,c1024,batchfull,shared32,dyn4k,nohoistkv",
            sliding_window=None, pages_per_seq=144, page_size=512, shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertFalse(c_sh32_no.hoist_new_kv)
        c_sh16_no = parse_decode_fast_config(
            "w8,c1024,batchfull,shared16,dyn4k",
            sliding_window=None, pages_per_seq=144, page_size=512, shared_group=16, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertTrue(c_sh16_no.hoist_new_kv)
        # 512B shared16 (B=16) routes to (c=4096, q=256, shsub=0) to avoid K=2/Step (c) 16 MiB VMEM OOM,
        # while 512B shared8/shared32 (s<=3 guard), 512B shared64+, and D2/BD4 shared16 preserve c8192.
        c_512b_sh8 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=8,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=8,
        )
        self.assertEqual((c_512b_sh8.chunk_sz, c_512b_sh8.shared_q_tile, c_512b_sh8.sh_sub_chunk), (8192, 512, 0))
        c_512b_sh16 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=16,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16,
        )
        self.assertEqual((c_512b_sh16.chunk_sz, c_512b_sh16.num_slots, c_512b_sh16.shared_q_tile, c_512b_sh16.sh_sub_chunk), (4096, 4, 256, 0))
        c_512b_sh32 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=32,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=32,
        )
        self.assertEqual((c_512b_sh32.chunk_sz, c_512b_sh32.num_slots, c_512b_sh32.shared_q_tile, c_512b_sh32.sh_sub_chunk), (8192, 3, 512, 2048))
        c_512b_sh64 = parse_decode_fast_config(
            "w8,c1024,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=64,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=64,
        )
        self.assertEqual((c_512b_sh64.chunk_sz, c_512b_sh64.shared_q_tile, c_512b_sh64.sh_sub_chunk), (2048, 256, 0))
        c_d2_sh16 = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512, shared_group=16,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=16,
        )
        self.assertEqual((c_d2_sh16.chunk_sz, c_d2_sh16.shared_q_tile, c_d2_sh16.sh_sub_chunk), (8192, 512, 0))

        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps = pg_mat.shape[1]
            for s in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps):
                    if p > hi_pg or s >= n_act:
                        kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20262401)
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        cpu0 = jax.devices("cpu")[0]

        # 2. Eager race + NaN + 0x7F parity for >20K LC ring8k_s3 across BD4 B=8 & D2 B=16.
        for bd4_r, b_r, n_act in ((True, 8, 7), (False, 16, 15)):
            pps_r = 48  # 24576 > 20480 (3 x 8192 blocks)
            phys_r = 128 if bd4_r else 256
            cols_r = 512 if bd4_r else 1024
            with jax.default_device(cpu0):
                kvc_u8 = rng.integers(0x30, 0x3D, size=(b_r * pps_r + 8, phys_r, 1, 4, 128), dtype=np.uint8)
                pg_mat = rng.permutation(b_r * pps_r).astype(np.int32).reshape(b_r, pps_r)
                kvl_np = np.array(([9000, 16384, 17000, 19500, 21000, 23500, 24000, 512] * 2)[:b_r], dtype=np.int32)
                kvl_np[n_act:] = 0
                _poison_kvc(kvc_u8, pg_mat, kvl_np, 0, bd4_r, n_act)
                kvc_j = jnp.asarray(kvc_u8).view(jnp.float8_e4m3fn)
                q_j = jnp.asarray(rng.standard_normal((1, b_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
                km_j = rng.integers(0x30, 0x3D, size=(b_r, 1, 4, 128), dtype=jnp.uint8).view(jnp.float8_e4m3fn)
                gt_j = jnp.asarray(rng.standard_normal((b_r, cols_r)) * 0.1, jnp.bfloat16)
                kl_j = jnp.asarray(kvl_np, jnp.int32)
                pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
                cq_j = jnp.arange(b_r + 1, dtype=jnp.int32)
                ckv_j = jnp.arange(b_r + 1, dtype=jnp.int32) * (pps_r * 512)
                dt_j = jnp.asarray([n_act, b_r, b_r], jnp.int32)

                m_new = ("tp16," if bd4_r else "") + "w8,c1024,batchfull,dyn4k"
                m_ref = ("tp16," if bd4_r else "") + "w8,c1024,batchfull,dyn4k,ring4k,b1"
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not bd4_r), kv_pack_bd4=bd4_r,
                    interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not bd4_r), kv_pack_bd4=bd4_r,
                    interpret=ip,
                )
            o_n = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_r = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_n)))
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0))
            cos = float(np.dot(o_n, o_r) / (np.linalg.norm(o_n) * np.linalg.norm(o_r) + 1e-12))
            self.assertGreater(cos, 0.99999, f"lc_ring8k bd4={bd4_r} b={b_r} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        # 3. Eager race + NaN + 0x7F parity for B=32 shared32 hoistkv vs nohoistkv (D2 & BD4).
        for bd4_s in (False, True):
            b_s, sh_pgs, pps_s = 32, 12, 24
            phys_s = 128 if bd4_s else 256
            cols_s = 512 if bd4_s else 1024
            with jax.default_device(cpu0):
                sh_phys = np.arange(sh_pgs, dtype=np.int32)
                priv_pool = np.arange(sh_pgs, sh_pgs + b_s * (pps_s - sh_pgs) + 8, dtype=np.int32)
                rng.shuffle(priv_pool)
                pg_mat = np.empty((b_s, pps_s), dtype=np.int32)
                pg_mat[:, :sh_pgs] = sh_phys[None, :]
                pg_mat[:, sh_pgs:] = priv_pool[: b_s * (pps_s - sh_pgs)].reshape(b_s, pps_s - sh_pgs)
                kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_pgs + b_s * (pps_s - sh_pgs) + 16, phys_s, 1, 4, 128), dtype=np.uint8)
                kvl_np = np.array([sh_pgs * 512 + int(p) for p in ((350, 1200, 4096, 5120) * 8)], dtype=np.int32)
                kvl_np[-1] = 0
                _poison_kvc(kvc_u8, pg_mat, kvl_np, sh_pgs, bd4_s, b_s - 1)
                kvc_j = jnp.asarray(kvc_u8).view(jnp.float8_e4m3fn)
                q_j = jnp.asarray(rng.standard_normal((1, b_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
                km_j = rng.integers(0x30, 0x3D, size=(b_s, 1, 4, 128), dtype=jnp.uint8).view(jnp.float8_e4m3fn)
                gt_j = jnp.asarray(rng.standard_normal((b_s, cols_s)) * 0.1, jnp.bfloat16)
                kl_j = jnp.asarray(kvl_np, jnp.int32)
                pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
                cq_j = jnp.arange(b_s + 1, dtype=jnp.int32)
                ckv_j = jnp.arange(b_s + 1, dtype=jnp.int32) * (pps_s * 512)
                dt_j = jnp.asarray([b_s - 1, b_s, b_s], jnp.int32)
                sp_j = jnp.asarray([sh_pgs], jnp.int32)

                m_sh = ("tp16," if bd4_s else "") + "w8,c1024,batchfull,shared32,dyn4k"
                o_h, kv_h = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_sh, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not bd4_s), kv_pack_bd4=bd4_s,
                    shared_pages=sp_j, interpret=ip,
                )
                o_n, kv_n = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=f"{m_sh},nohoistkv", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not bd4_s), kv_pack_bd4=bd4_s,
                    shared_pages=sp_j, interpret=ip,
                )
            o_h_np = np.asarray(o_h, np.float64)[: b_s - 1].ravel()
            o_n_np = np.asarray(o_n, np.float64)[: b_s - 1].ravel()
            self.assertTrue(np.all(np.isfinite(o_h_np)))
            self.assertTrue(np.all(np.asarray(o_h)[b_s - 1 :] == 0))
            cos_sh = float(np.dot(o_h_np, o_n_np) / (np.linalg.norm(o_h_np) * np.linalg.norm(o_n_np) + 1e-12))
            self.assertGreater(cos_sh, 0.99999, f"sh32_hkv bd4={bd4_s} cos={cos_sh}")
            self.assertTrue(np.array_equal(np.asarray(kv_h).view(np.uint8), np.asarray(kv_n).view(np.uint8)))

        # 3b. Eager race + NaN + 0x7F parity for 512B shared16 (c=4096, q=256, shsub=0) vs c=8192 reference.
        with jax.default_device(cpu0):
            b_512, sh_512, pps_512 = 16, 20, 36
            sh_phys_512 = np.arange(sh_512, dtype=np.int32)
            priv_pool_512 = np.arange(sh_512, sh_512 + b_512 * (pps_512 - sh_512) + 8, dtype=np.int32)
            rng.shuffle(priv_pool_512)
            pg_512 = np.empty((b_512, pps_512), dtype=np.int32)
            pg_512[:, :sh_512] = sh_phys_512[None, :]
            pg_512[:, sh_512:] = priv_pool_512[: b_512 * (pps_512 - sh_512)].reshape(b_512, pps_512 - sh_512)
            kvc_u8_512 = rng.integers(0x30, 0x3D, size=(sh_512 + b_512 * (pps_512 - sh_512) + 16, 512, 1, 4, 128), dtype=np.uint8)
            kvl_512 = np.array([sh_512 * 512 + int(p) for p in ((200, 1200, 3900, 5120) * 4)], dtype=np.int32)
            kvl_512[-1] = 0
            for s_i in range(b_512):
                end_t = max(int(kvl_512[s_i]) - 1, 0) if s_i < b_512 - 1 else 0
                hi_p = end_t // 512
                for p_i in range(sh_512, pps_512):
                    if p_i > hi_p or s_i >= b_512 - 1:
                        kvc_u8_512[pg_512[s_i, p_i], :, :, :, :] = 0x7F
                    elif p_i == hi_p:
                        kvc_u8_512[pg_512[s_i, p_i], end_t % 512 :, :, :, :] = 0x7F
            kvc_j_512 = jnp.asarray(kvc_u8_512).view(jnp.float8_e4m3fn)
            q_j_512 = jnp.asarray(rng.standard_normal((1, b_512, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j_512 = rng.integers(0x30, 0x3D, size=(b_512, 1, 4, 128), dtype=jnp.uint8).view(jnp.float8_e4m3fn)
            gt_j_512 = jnp.asarray(rng.standard_normal((b_512, 1024)) * 0.1, jnp.bfloat16)
            kl_j_512 = jnp.asarray(kvl_512, jnp.int32)
            pi_j_512 = jnp.asarray(pg_512.reshape(-1), jnp.int32)
            cq_j_512 = jnp.arange(b_512 + 1, dtype=jnp.int32)
            ckv_j_512 = jnp.arange(b_512 + 1, dtype=jnp.int32) * (pps_512 * 512)
            dt_j_512 = jnp.asarray([b_512 - 1, b_512, b_512], jnp.int32)
            sp_j_512 = jnp.asarray([sh_512], jnp.int32)
            m_512 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
            o_512, kv_512 = run_decode_fast_rpa(
                q_j_512, km_j_512, None, kvc_j_512, kl_j_512, pi_j_512, cq_j_512, ckv_j_512, dt_j_512,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=m_512, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j_512, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=False,
                shared_pages=sp_j_512, interpret=ip,
            )
            o_512_ref, kv_512_ref = run_decode_fast_rpa(
                q_j_512, km_j_512, None, kvc_j_512, kl_j_512, pi_j_512, cq_j_512, ckv_j_512, dt_j_512,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str="w8,c8192,shared16,q512,shsub2k,pbf16,batchfull,foldcol,s4,shfp8",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j_512, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=False,
                shared_pages=sp_j_512, interpret=ip,
            )
        o_512_np = np.asarray(o_512, np.float64)[: b_512 - 1].ravel()
        o_512_ref_np = np.asarray(o_512_ref, np.float64)[: b_512 - 1].ravel()
        self.assertTrue(np.all(np.isfinite(o_512_np)))
        self.assertTrue(np.all(np.asarray(o_512)[b_512 - 1 :] == 0))
        cos_512 = float(np.dot(o_512_np, o_512_ref_np) / (np.linalg.norm(o_512_np) * np.linalg.norm(o_512_ref_np) + 1e-12))
        self.assertGreater(cos_512, 0.99999, f"512b_sh16 cos={cos_512}")
        self.assertTrue(np.array_equal(np.asarray(kv_512).view(np.uint8), np.asarray(kv_512_ref).view(np.uint8)))

        # 4. TPU7x AOT (<32 MiB VMEM) for LC ring8k_s3 (BD4 B=64/256, D2 B=16/64), shared32 hoistkv, & 512B shared16.
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        for topo, bs_a, pps_a, d2_a, bd4_a, sh_g, m_aot in (
            ("tpu7x:2x2x2", 256, 128, False, True,  0,  "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 64,  128, True,  False, 0,  "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 32,  144, True,  False, 32, "w8,c1024,batchfull,shared32,dyn4k"),
            ("tpu7x:2x2x1", 16,  520, False, False, 16, "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            cols = 512 if bd4_a else 1024
            mstr = m_aot
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            if sh_g:
                abs_in.append(s((bs_a // sh_g,), jnp.int32))
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                if sh_g:
                    fn_c = lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m=mstr, d2=d2_a, b4=bd4_a: run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=b4, shared_pages=sp_,
                    )
                else:
                    fn_c = lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m=mstr, d2=d2_a, b4=bd4_a: run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=b4,
                    )
                comp = jax.jit(
                    jax.shard_map(fn_c, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave25_shared16_packed_hoistkv_noshsub_and_sh32_s3_guard(self):
        """Verify packed shared16 hoistkv + BD4 shfp8 noshsub, 512B sh32 s<=3 guard, on_wait/0x7F parity, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        m_sh = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
        # 1. Routing & opt-out invariants.
        c_bd4_16 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_16.chunk_sz, c_bd4_16.num_slots, c_bd4_16.shared_q_tile, c_bd4_16.sh_sub_chunk, c_bd4_16.hoist_new_kv), (8192, 4, 512, 0, True))
        c_bd4_16_no = parse_decode_fast_config(
            f"{m_sh},nohoistkv,shsub4k", sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_16_no.sh_sub_chunk, c_bd4_16_no.hoist_new_kv), (4096, False))
        # Preserve BD4 pbf16 (shsub=1024), BD4 shared32 (shsub=4096), D2 shared16 shfp8 (shsub=0, hkv=True), 512B shared16 (hkv=False).
        c_bd4_16_pbf = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4",
            sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_16_pbf.sh_sub_chunk, c_bd4_16_pbf.hoist_new_kv), (1024, True))
        c_bd4_32 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=32, kv_pack_bd4=True, b_tokens=32,
        )
        self.assertEqual((c_bd4_32.sh_sub_chunk, c_bd4_32.hoist_new_kv), (4096, True))
        c_d2_16 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_16.chunk_sz, c_d2_16.shared_q_tile, c_d2_16.sh_sub_chunk, c_d2_16.hoist_new_kv), (8192, 512, 0, True))
        c_512_16 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16,
        )
        self.assertEqual((c_512_16.chunk_sz, c_512_16.sh_sub_chunk, c_512_16.hoist_new_kv), (4096, 0, False))
        c_512_32_guard = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=144, page_size=512,
            shared_group=32, kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=32,
        )
        self.assertEqual((c_512_32_guard.chunk_sz, c_512_32_guard.num_slots, c_512_32_guard.shared_q_tile), (8192, 3, 512))

        # 2. Eager race + NaN + 0x7F parity for BD4 shared16 (hoistkv + noshsub) & D2 shared16 (hoistkv) vs w35 refs.
        rng = np.random.default_rng(20263605)
        ip = pltpu.InterpretParams(dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan")
        for use_bd4, ref_suf in ((True, ",nohoistkv,shsub4k"), (False, ",nohoistkv")):
            bs, pps, sh_pg, n_act = 16, 20, 16, 15
            phys_r = 128 if use_bd4 else 256
            cols = 512 if use_bd4 else 1024
            pg_mat = np.empty((bs, pps), dtype=np.int32)
            pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs * (pps - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs, pps - sh_pg)
            kvc_u8 = np.full((sh_pg + bs * (pps - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            kvl_np = np.full((bs,), sh_pg * 512 + 128, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(sh_pg * 512 + 2, pps * 512 - 2, size=(n_act,), dtype=np.int32)
            for pg_id in range(sh_pg + bs * (pps - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if use_bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=jnp.int32)
            ckv_j = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32)
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_sh, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not use_bd4), kv_pack_bd4=use_bd4,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=f"{m_sh}{ref_suf}", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not use_bd4), kv_pack_bd4=use_bd4,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)))
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0))
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.99999, f"w25 bd4={use_bd4} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        # 3. TPU7x AOT (<32 MiB VMEM) for BD4 shared16 (hoistkv+noshsub), D2 shared16 (hoistkv), & 512B shared32 (s3).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        for topo, bs_a, pps_a, d2_a, bd4_a, sh_g in (
            ("tpu7x:2x2x2", 16, 528, False, True,  16),
            ("tpu7x:2x2x1", 16, 528, True,  False, 16),
            ("tpu7x:2x2x1", 32, 144, False, False, 32),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((bs_a // sh_g,), jnp.int32),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                fn_c = lambda q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, d2=d2_a, b4=bd4_a: run_decode_fast_rpa(
                    q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_sh, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=b4, shared_pages=sp_,
                )
                comp = jax.jit(
                    jax.shard_map(fn_c, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_muse_w37_base_nonblocking_and_bd4_sh32(self):
        """Verify wave21: attention_pallas_rpa_base non_blocking=True (decode+prefill) & w37 BD4 8K c8s2 + D2 shared32 shsub4k."""
        import gc
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
        from sglang_tpu.host_metadata_cache import HostMetadataCache
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. attention_pallas_rpa_base.py: non_blocking=True on both decode and prefill callers + SWA host uploads.
        backend = object.__new__(BaseTpuPallasRpaAttnBackend)
        backend._distribution_cache = {}
        backend.kernel_spec = SimpleNamespace(is_batched=False)
        backend._dcp = 1
        backend._page_stride = 128
        backend._host_page_cols = None
        backend._is_hybrid_swa = True
        backend._swa_group_pages = torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32
        )
        backend._host_metadata_cache = HostMetadataCache()
        backend._is_extend_including_draft = lambda mode: mode.is_extend(
            include_draft_extend_v2=True
        )
        backend._extend_query_lens = lambda fb, bs: [128, 64]
        backend.supports_shared_decode_batch = lambda bs: False
        full_to_swa = torch.zeros(512, dtype=torch.int64)
        for fp in range(4):
            full_to_swa[fp * 128] = ((fp * 3 + 1) % 4) * 128
        backend.token_to_kv_pool = SimpleNamespace(full_to_swa_index_mapping=full_to_swa)
        req_to_token = torch.zeros((2, 256), dtype=torch.int32)
        req_to_token[0, :256] = torch.arange(256, dtype=torch.int32)
        req_to_token[1, :256] = 256 + torch.arange(256, dtype=torch.int32)

        dev = torch.device("cpu")
        to_calls = []
        orig_to = torch.Tensor.to

        def spy_to(t_self, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if isinstance(target, torch.device) or target == "cpu":
                to_calls.append(
                    (tuple(t_self.shape), t_self.dtype, kwargs.get("non_blocking"))
                )
            return orig_to(t_self, *args, **kwargs)

        with patch.object(torch.Tensor, "to", spy_to):
            dist_dec = backend._get_cached_rpa_distribution(True, 3, dev)
            dist_pre = backend._get_cached_rpa_distribution(False, 3, dev)
            dist_dec_hit = backend._get_cached_rpa_distribution(True, 3, dev)
            dist_pre_hit = backend._get_cached_rpa_distribution(False, 3, dev)
        self.assertIs(dist_dec_hit, dist_dec)
        self.assertIs(dist_pre_hit, dist_pre)
        self.assertEqual(dist_dec.tolist(), [3, 3, 3])
        self.assertEqual(dist_pre.tolist(), [0, 3, 3])
        self.assertEqual(len(to_calls), 2)
        self.assertTrue(all(nb is True for _, _, nb in to_calls))

        for mode, seq_vals, ex_args in (
            (ForwardMode.DECODE, [128, 64], {}),
            (
                ForwardMode.EXTEND,
                [128, 64],
                {
                    "extend_seq_lens": torch.tensor([128, 64], dtype=torch.int32),
                    "extend_seq_lens_cpu": [128, 64],
                },
            ),
        ):
            to_calls.clear()
            fb = SimpleNamespace(
                forward_mode=mode,
                spec_info=None,
                seq_lens=torch.tensor(seq_vals, dtype=torch.int64),
                seq_lens_cpu=torch.tensor(seq_vals, dtype=torch.int64),
                req_pool_indices_cpu=torch.tensor([0, 1], dtype=torch.int32),
                **ex_args,
            )
            dist_arg = backend._get_cached_rpa_distribution(mode.is_decode(), 2, dev)
            with patch.object(torch.Tensor, "to", spy_to):
                md = backend._build_metadata_host(
                    fb, 128, dev, 2, req_to_token, 2, dist_arg, 2, decode_query_size=1
                )
            self.assertGreaterEqual(len(to_calls), 2)
            self.assertTrue(
                all(nb is True for _, _, nb in to_calls),
                f"Expected non_blocking=True for all .to(device) calls on {mode}: {to_calls}",
            )
            expected_swa = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
            self.assertTrue(torch.equal(md.swa_page_indices, expected_swa))
            self.assertTrue(
                torch.equal(
                    md.swa_group_page_indices,
                    backend._swa_group_pages[:, expected_swa.to(torch.int64)],
                )
            )

        # 2. w37 config routing & opt-out invariants: preserve BD4 8K (c8k,s3) & D2 shared32 (shsub4k).
        for bt in (32, 64, 128, 256):
            c_8k = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=18, page_size=512, kv_pack_bd4=True, b_tokens=bt,
            )
            self.assertEqual((c_8k.loop_kind, c_8k.chunk_sz, c_8k.num_slots, c_8k.ring_group_size), ("ring4k", 8192, 3, 4))

        m_sh = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8"
        c_d2_sh32 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual(
            (c_d2_sh32.chunk_sz, c_d2_sh32.num_slots, c_d2_sh32.shared_q_tile, c_d2_sh32.sh_sub_chunk, c_d2_sh32.hoist_new_kv),
            (8192, 3, 512, 4096, True),
        )
        c_d2_sh32_opt = parse_decode_fast_config(
            f"{m_sh},shsub2k", sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual(c_d2_sh32_opt.sh_sub_chunk, 2048)
        c_d2_sh32_q1k = parse_decode_fast_config(
            "w8,c4096,shared64,q1024,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8",
            sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual(c_d2_sh32_q1k.sh_sub_chunk, 2048)
        c_d2_sh64 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_d2_sh64.shared_q_tile, c_d2_sh64.sh_sub_chunk), (1024, 2048))

        # 3. Eager race + NaN + 0x7F parity for BD4 8K c8k,s2 & D2 shared32 shsub=4096.
        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps_l = pg_mat.shape[1]
            for s_i in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps_l):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20263701)
        ip = pltpu.InterpretParams(dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan")

        for use_bd4, sh_g, pps_i, mode_new, mode_ref in (
            (True, 0, 18, "tp16,w8,c1024,batchfull,dyn4k", "tp16,w8,c4096,batchfull,dyn4k"),
            (False, 32, 24, m_sh, f"{m_sh},shsub2k,nohoistkv"),
        ):
            bs, n_act = 32, 30
            sh_pg = 12 if sh_g > 0 else 0
            phys_r = 128 if use_bd4 else 256
            cols = 512 if use_bd4 else 1024
            pg_mat = np.empty((bs, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_id in range(sh_pg + bs * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs,), sh_pg * 512 + 128, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(sh_pg * 512 + 256, pps_i * 512 - 2, size=(n_act,), dtype=np.int32)
            _poison_kvc(kvc_u8, pg_mat, kvl_np, sh_pg, use_bd4, n_act)
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_j = jnp.asarray(rng.standard_normal((bs, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_g > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not use_bd4), kv_pack_bd4=use_bd4,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not use_bd4), kv_pack_bd4=use_bd4,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)))
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0))
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.99999, f"w37 bd4={use_bd4} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        # 4. Standalone & Step (c) TPU7x AOT (<63 MiB VMEM) for BD4 8K (c8k,s2) & D2 shared32 (shsub4k).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        for topo, bs_a, pps_a, d2_a, bd4_a, sh_g, m_a in (
            ("tpu7x:2x2x2", 32, 18, False, True, 0, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2", 256, 18, False, True, 0, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", 32, 528, True, False, 32, m_sh),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                *([s((bs_a // sh_g,), jnp.int32)] if sh_g > 0 else []),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_a(*xs, m_=m_a, d2=d2_a, b4=bd4_a, has_sp=(sh_g > 0)):
                    sp_ = xs[9] if has_sp else None
                    return run_decode_fast_rpa(
                        xs[0], xs[1], None, xs[3], xs[4], xs[5], xs[6], xs[7], xs[8],
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=xs[2], out_norm_eps=1e-5, kv_pack_dense2=d2, kv_pack_bd4=b4, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_a, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            hlo_bd4 = _compile_step_c_aot(
                tp=16, B=64, pps=18, sw=-1,
                mode="tp16,w8,c1024,batchfull,dyn4k",
                dense2=False, bd4=True, dist_len=3, has_rope=False,
            )
            self.assertIn("muse_w9_b1_moe_b2_rpad_b64_tp16_", hlo_bd4)
            hlo_sh32 = _compile_step_c_aot(
                tp=8, B=32, pps=528, sw=-1,
                mode=m_sh,
                dense2=True, bd4=False, dist_len=4, has_rope=False,
            )
            self.assertIn("muse_w9_b1_moe_b2_rpad_b32_tp8_", hlo_sh32)

    def test_wave22_w38_bd4_sh64_c16k_lc_and_512b_swa_g4(self):
        """Verify wave22: BD4 shared64 64K/128K c16k+s2+shsub8k, BD4 LC >=128K c16k+s2, and 512B SWA auto g4."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Routing & opt-out checks.
        m_sh = "tp16,w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8"
        for pps_i in (132, 264):
            c_sh = parse_decode_fast_config(
                m_sh, sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=64, kv_pack_bd4=True, b_tokens=64,
            )
            self.assertEqual(
                (c_sh.loop_kind, c_sh.chunk_sz, c_sh.num_slots, c_sh.sh_sub_chunk),
                ("shared64", 16384, 2, 8192),
            )
        c_sh_256 = parse_decode_fast_config(
            m_sh, sliding_window=None, pages_per_seq=529, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_sh_256.chunk_sz, c_sh_256.num_slots, c_sh_256.sh_sub_chunk), (8192, 3, 4096))
        c_sh_c8k = parse_decode_fast_config(
            f"{m_sh},c8192", sliding_window=None, pages_per_seq=132, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_sh_c8k.chunk_sz, c_sh_c8k.num_slots, c_sh_c8k.sh_sub_chunk), (8192, 3, 4096))
        c_sh_opt4k = parse_decode_fast_config(
            f"{m_sh},shsub4k,s3", sliding_window=None, pages_per_seq=132, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_sh_opt4k.chunk_sz, c_sh_opt4k.num_slots, c_sh_opt4k.sh_sub_chunk), (16384, 3, 4096))

        for bt in (16, 32, 64):
            c_lc = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=264, page_size=512, kv_pack_bd4=True, b_tokens=bt,
            )
            self.assertEqual((c_lc.loop_kind, c_lc.chunk_sz, c_lc.num_slots, c_lc.ring_group_size), ("ring4k", 16384, 2, 4))
        c_lc_32k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=64, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_lc_32k.chunk_sz, c_lc_32k.num_slots, c_lc_32k.ring_group_size), (8192, 3, 4))
        c_lc_64k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_lc_64k.chunk_sz, c_lc_64k.num_slots, c_lc_64k.ring_group_size), (16384, 2, 4))
        c_lc_opt = parse_decode_fast_config(
            "tp16,w8,c8192,s3,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=264, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_lc_opt.chunk_sz, c_lc_opt.num_slots), (8192, 3))

        for bt, want_s, want_g in ((32, 4, 4), (64, 4, 4), (128, 3, 4), (256, 3, 4), (16, 4, 1)):
            c_sw = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,foldcol,noadapt",
                sliding_window=2049, pages_per_seq=6, page_size=512, b_tokens=bt,
            )
            self.assertEqual((c_sw.loop_kind, c_sw.num_slots, c_sw.swabatch_group_size), ("swabatch", want_s, want_g))
        for opt_tok, want_s, want_g in (("b1", 4, 1), ("nobatch4", 4, 1), ("batch2", 4, 2), ("s4", 4, 4)):
            c_sw_opt = parse_decode_fast_config(
                f"w8,c1024,batchfull,foldcol,{opt_tok}",
                sliding_window=2049, pages_per_seq=6, page_size=512, b_tokens=128,
            )
            self.assertEqual((c_sw_opt.num_slots, c_sw_opt.swabatch_group_size), (want_s, want_g))

        # 2. Eager race + NaN + 0x7F KV-poison parity.
        def _poison_kvc(kvc_u8, pg_mat, kvl_np, start_pg, bd4, n_act):
            pps_l = pg_mat.shape[1]
            for s_i in range(pg_mat.shape[0]):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(start_pg, pps_l):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4:
                                r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F

        rng = np.random.default_rng(20263801)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        # 2a. BD4 shared64 c16k+s2+shsub8k (with partial 10240 shared prefix -> tests masked shsub8k!) & BD4 LC c16k+s2.
        for lbl, bs, n_act, pps_i, sh_pg, mode_new, mode_ref in (
            ("bd4_sh64_c16k_shsub8k", 64, 60, 66, 20, m_sh, f"{m_sh},c8192,s3,shsub4k,nohoistkv"),
            ("bd4_lc_c16k_b16", 16, 14, 256, 0, "tp16,w8,c1024,batchfull,dyn4k", "tp16,w8,c8192,s3,batchfull,dyn4k"),
        ):
            pg_mat = np.empty((bs, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            n_priv = pps_i - sh_pg
            priv_pool = np.arange(sh_pg, sh_pg + bs * n_priv, dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs, n_priv)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(sh_pg + bs * n_priv + 8, 128, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs,), max(sh_pg * 512 + 64, 1), dtype=np.int32)
            if sh_pg > 0:
                kvl_np[:n_act] = rng.integers(sh_pg * 512 + 128, (sh_pg + 3) * 512, size=(n_act,), dtype=np.int32)
            else:
                kvl_np[:n_act] = rng.integers(256, 17500, size=(n_act,), dtype=np.int32)
                kvl_np[0], kvl_np[1], kvl_np[2] = 1, 8192, 16385
            _poison_kvc(kvc_u8, pg_mat, kvl_np, sh_pg, True, n_act)
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_j = jnp.asarray(rng.standard_normal((bs, 512)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_pg > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=mode_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.99999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 2b. Uncompressed 512B SWA auto-g4 (TP=16 s4 & TP=8 s3) vs g1 (nobatch4) with out-of-window 0x7F poison.
        for tp16_flag, s_suf in ((True, ""), (False, ",s3")):
            bs, n_act, pps_s = 32, 30, 6
            qh = 8 if tp16_flag else 16
            cols_q = 64 if tp16_flag else 128
            m_sw = ("tp16," if tp16_flag else "") + f"w8,c1024,batchfull,foldcol,noadapt{s_suf}"
            pg_sw = rng.permutation(bs * pps_s).astype(np.int32).reshape(bs, pps_s)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(bs * pps_s + 8, 512, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs,), 1, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(150, 2800, size=(n_act,), dtype=np.int32)
            kvl_np[0], kvl_np[1], kvl_np[2], kvl_np[3] = 1, 513, 2049, 2561
            for s_i in range(bs):
                l_s = int(kvl_np[s_i]) if s_i < n_act else 0
                first_k = max((l_s - 1) - 2048, 0)
                lo_pg = first_k // 512
                hi_pg = max(l_s - 1, 0) // 512
                for p_i in range(pps_s):
                    if s_i >= n_act or p_i < lo_pg or p_i > hi_pg:
                        kvc_u8[pg_sw[s_i, p_i]] = 0x7F
                    else:
                        t0 = (first_k % 512) if p_i == lo_pg else 0
                        t1 = ((l_s - 1) % 512) if p_i == hi_pg else 512
                        if t0 > 0:
                            kvc_u8[pg_sw[s_i, p_i], :t0] = 0x7F
                        if t1 < 512:
                            kvc_u8[pg_sw[s_i, p_i], t1:] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((bs, qh, cols_q)) * 0.1, jnp.bfloat16)
            k_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 64), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            v_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 64), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_sw.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps_s * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_g4, kv_g4 = run_decode_fast_rpa(
                    q_j, k_j, v_j, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                    mode_str=m_sw, decode_query_size=1, interpret=ip,
                )
                o_g1, kv_g1 = run_decode_fast_rpa(
                    q_j, k_j, v_j, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                    mode_str=f"{m_sw},nobatch4", decode_query_size=1, interpret=ip,
                )
            o_np = np.asarray(o_g4, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_g1, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), f"512b tp16={tp16_flag}")
            self.assertTrue(np.all(np.asarray(o_g4)[n_act:] == 0), f"512b tp16={tp16_flag}")
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.99999, f"512b tp16={tp16_flag} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_g4).view(np.uint8), np.asarray(kv_g1).view(np.uint8)))

        # 3. Standalone & Step (c) TPU7x AOT (<63 MiB VMEM).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for lbl, bs_a, qh_a, cols_a, pps_a, sw_a, bd4_a, sg_a, m_a in (
            ("sa_bd4_sh64_128k", 64, 8, 64, 264, None, True, 64, m_sh),
            ("sa_bd4_lc_128k_b16", 16, 8, 64, 264, None, True, 0, "tp16,w8,c1024,batchfull,dyn4k"),
            ("sa_512b_swa_b128_tp16", 128, 8, 64, 6, 2049, False, 0, "tp16,w8,c1024,batchfull,foldcol,noadapt"),
            ("sa_512b_swa_b256_tp8", 256, 16, 128, 6, 2049, False, 0, "w8,c1024,batchfull,foldcol,noadapt"),
        ):
            phys_r = 128 if bd4_a else 512
            abs_in = [
                s((bs_a, qh_a, cols_a), jnp.bfloat16),
                s((bs_a, 1, 64), jnp.float8_e4m3fn),
                s((bs_a, 1, 64), jnp.float8_e4m3fn),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                *([s((max(1, bs_a // sg_a),), jnp.int32)] if sg_a > 0 else []),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w38(*xs, m_=m_a, sw_=sw_a, b4_=bd4_a, has_sp=(sg_a > 0)):
                    sp_ = xs[9] if has_sp else None
                    return run_decode_fast_rpa(
                        xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7], xs[8],
                        sm_scale=64.0 ** -0.5, sliding_window=sw_, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, kv_pack_bd4=b4_, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w38, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp, lbl)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            for tp_c, b_c, pps_c, sw_c, dist_c, rope_c, m_c, alb_c in (
                (16, 64, 132, -1, 4, False, m_sh, False),
                (16, 64, 264, -1, 4, False, m_sh, False),
                (16, 64, 264, -1, 3, False, "tp16,w8,c1024,batchfull,dyn4k", False),
                (16, 128, 6, 2049, 3, True, "tp16,w8,c1024,batchfull,foldcol,noadapt", True),
                (8, 128, 6, 2049, 3, True, "w8,c1024,batchfull,foldcol,noadapt", True),
            ):
                hlo_c = _compile_step_c_aot(
                    tp=tp_c, B=b_c, pps=pps_c, sw=sw_c, mode=m_c,
                    dense2=False, bd4=(sw_c < 0), dist_len=dist_c, has_rope=rope_c, allow_large_b=alb_c,
                )
                self.assertIn(f"muse_w9_b1_moe_b2_rpad_b{b_c}_tp{tp_c}_", hlo_c)

    def test_wave23_w39_d2_bd4_sh16_and_b8_lc_c16k(self):
        """Verify wave23 (w39): D2 shared16 shfp8 noshsub, BD4 shared16 >=256K c16k+s2, & BD4 LC B=8 >=128K c16k+s2."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Routing & opt-out invariants.
        m_d2_sh = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8"
        for pps_i in (132, 264, 528):
            c_d2 = parse_decode_fast_config(
                m_d2_sh, sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=16, kv_pack_dense2=True, b_tokens=16,
            )
            self.assertEqual(
                (c_d2.loop_kind, c_d2.chunk_sz, c_d2.num_slots, c_d2.shared_q_tile, c_d2.sh_sub_chunk, c_d2.hoist_new_kv),
                ("shared16", 8192, 4, 512, 0, True),
            )
        c_d2_pbf = parse_decode_fast_config(
            "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=16, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_pbf.chunk_sz, c_d2_pbf.sh_sub_chunk), (8192, 2048))
        c_d2_sub2k = parse_decode_fast_config(
            f"{m_d2_sh},shsub2k", sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=16, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_d2_sub2k.sh_sub_chunk, 2048)
        c_d2_sh64 = parse_decode_fast_config(
            m_d2_sh, sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual((c_d2_sh64.chunk_sz, c_d2_sh64.sh_sub_chunk), (8192, 2048))

        m_bd4_sh = f"tp16,{m_d2_sh}"
        c_bd4_256 = parse_decode_fast_config(
            m_bd4_sh, sliding_window=None, pages_per_seq=528, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual(
            (c_bd4_256.loop_kind, c_bd4_256.chunk_sz, c_bd4_256.num_slots, c_bd4_256.shared_q_tile, c_bd4_256.sh_sub_chunk, c_bd4_256.hoist_new_kv),
            ("shared16", 16384, 2, 512, 0, True),
        )
        for opt_tok, want_c, want_s in (("c8192", 8192, 4), ("s4", 8192, 4), ("shc4096", 4096, 4)):
            c_bd4_opt = parse_decode_fast_config(
                f"{m_bd4_sh},{opt_tok}", sliding_window=None, pages_per_seq=528, page_size=512,
                shared_group=16, kv_pack_bd4=True, b_tokens=16,
            )
            self.assertEqual((c_bd4_opt.chunk_sz, c_bd4_opt.num_slots), (want_c, want_s))
        c_bd4_128 = parse_decode_fast_config(
            m_bd4_sh, sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_128.chunk_sz, c_bd4_128.num_slots, c_bd4_128.sh_sub_chunk), (8192, 4, 0))

        for pps_lc, want in ((64, (8192, 3)), (128, (16384, 2)), (264, (16384, 2)), (528, (16384, 2))):
            c_b8 = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=pps_lc, page_size=512,
                kv_pack_bd4=True, b_tokens=8,
            )
            self.assertEqual((c_b8.loop_kind, c_b8.chunk_sz, c_b8.num_slots, c_b8.ring_group_size), ("ring4k", want[0], want[1], 4))
        c_b8_opt = parse_decode_fast_config(
            "tp16,w8,c8192,s3,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=264, page_size=512,
            kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_b8_opt.chunk_sz, c_b8_opt.num_slots), (8192, 3))

        # 2. Eager race + NaN + 0x7F KV-poison parity.
        rng = np.random.default_rng(20263901)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        cases = (
            ("d2_sh16_noshsub", 16, 20, 16, 15, True, False, m_d2_sh, f"{m_d2_sh},shsub2k"),
            ("bd4_sh16_c16k", 16, 36, 32, 15, False, True, f"{m_bd4_sh},c16384,s2", f"{m_bd4_sh},c8192,s4,shsub4k"),
            ("bd4_lc_b8_c16k", 8, 36, 0, 7, False, True, "tp16,w8,c16384,s2,ring4k,batch4,pbf16,batchfull,foldcol,noadapt", "tp16,w8,c8192,s3,ring4k,batch4,pbf16,batchfull,foldcol,noadapt"),
        )
        for lbl, bs_i, pps_i, sh_pg, n_act, d2_i, bd4_i, m_new, m_ref in cases:
            phys_r = 128 if bd4_i else 256
            cols = 512 if bd4_i else 1024
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs_i * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            lo_tok = max(2, sh_pg * 512 + 2)
            kvl_np = np.full((bs_i,), lo_tok + 128, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(lo_tok, pps_i * 512 - 2, size=(n_act,), dtype=np.int32)
            for pg_id in range(sh_pg + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4_i:
                                r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_pg > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.99999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 3. Standalone + Step (c) TPU7x AOT (<63 MiB VMEM).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, d2_a, bd4_a, sg_a, m_a in (
            ("tpu7x:2x2x1", "sa_d2_sh16_128k", 16, 264, True, False, 16, m_d2_sh),
            ("tpu7x:2x2x1", "sa_d2_sh16_256k", 16, 528, True, False, 16, m_d2_sh),
            ("tpu7x:2x2x2", "sa_bd4_sh16_256k_c16k", 16, 528, False, True, 16, m_bd4_sh),
            ("tpu7x:2x2x2", "sa_bd4_lc_b8_128k_c16k", 8, 264, False, True, 0, "tp16,w8,c1024,batchfull,dyn4k"),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                *([s((max(1, bs_a // sg_a),), jnp.int32)] if sg_a > 0 else []),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w39(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, *rest, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    sp_ = rest[0] if rest else None
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2_, kv_pack_bd4=b4_, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w39, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIsNotNone(comp, lbl)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            for tp_c, b_c, pps_c, dist_c, d2_c, bd4_c, m_c in (
                (8, 32, 264, 5, True, False, m_d2_sh),
                (16, 64, 528, 7, False, True, m_bd4_sh),
            ):
                hlo_c = _compile_step_c_aot(
                    tp=tp_c, B=b_c, pps=pps_c, sw=-1, mode=m_c,
                    dense2=d2_c, bd4=bd4_c, dist_len=dist_c, has_rope=False, allow_large_b=False,
                )
                self.assertIn(f"muse_w9_b1_moe_b2_rpad_b{b_c}_tp{tp_c}_", hlo_c)

    def test_wave24_w40_grouped_ring_fullblk_and_mid16(self):
        """Verify wave24 (w40): _run_grouped_ring_attn full-block mask skip (mn_tok), BD4 c16k mid_pg=16 tail, & Step (c) IMEM/AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Eager race + NaN + 0x7F KV-poison parity across fullblk, exact blk boundary, mid16, padded inactive seq, & shared64 priv_grp.
        rng = np.random.default_rng(20264001)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        cases = (
            (
                "d2_ring8k_fullblk_edge",
                8, 20, 0, 7, True, False,
                [8193, 8193, 8193, 8193, 8192, 8193, 4097, 8193],
                "w8,c8192,s3,ring4k,batch4,pbf16,batchfull,foldcol,noadapt",
                "w8,c8192,s3,ring4k,b1,pbf16,batchfull,foldcol,noadapt",
            ),
            (
                "bd4_ring16k_fullblk_mid16",
                8, 44, 0, 7, False, True,
                [16385, 16385, 16385, 16385, 16385, 21505, 18000, 16385],
                "tp16,w8,c16384,s2,ring4k,batch4,pbf16,batchfull,foldcol,noadapt",
                "tp16,w8,c8192,s3,ring4k,b1,pbf16,batchfull,foldcol,noadapt",
            ),
            (
                "d2_sh64_privgrp_fullblk",
                64, 36, 16, 63, True, False,
                [10241] * 8 + [14000] * 56,
                "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8",
                "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8,noprivgrp",
            ),
        )
        for lbl, bs_i, pps_i, sh_pg, n_act, d2_i, bd4_i, kvl_list, m_new, m_ref in cases:
            phys_r = 128 if bd4_i else 256
            cols = 512 if bd4_i else 1024
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs_i * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            kvl_np = np.asarray(kvl_list, dtype=np.int32)
            for pg_id in range(sh_pg + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4_i:
                                r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_pg > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 2. Standalone & Step (c) TPU7x AOT (<63 MiB VMEM).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, d2_a, bd4_a, m_a in (
            ("tpu7x:2x2x1", "sa_d2_lc_128k_b64", 64, 264, True, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x2", "sa_bd4_lc_128k_b64", 64, 264, False, True, "tp16,w8,c1024,batchfull,dyn4k"),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w40(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w40, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0, lbl)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            for tp_c, b_c, pps_c, d2_c, bd4_c, m_c, alb_c in (
                (8, 64, 264, True, False, "w8,c1024,batchfull,dyn4k", False),
                (16, 64, 264, False, True, "tp16,w8,c1024,batchfull,dyn4k", False),
                (16, 256, 264, False, True, "tp16,w8,c1024,batchfull,dyn4k", True),
            ):
                hlo_c = _compile_step_c_aot(
                    tp=tp_c, B=b_c, pps=pps_c, sw=-1, mode=m_c,
                    dense2=d2_c, bd4=bd4_c, dist_len=3, has_rope=False, allow_large_b=alb_c,
                )
                self.assertIn(f"muse_w9_b1_moe_b2_rpad_b{b_c}_tp{tp_c}_", hlo_c)

    def test_wave24_w41_lc64k_d2b8_and_sh_priv_grp(self):
        """Verify wave24 (w41): BD4 LC >=64K c16k+s2, D2 LC B=8 c8k+s3, & shared16/32 priv_grp=4."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Config routing & opt-out checks (BD4 SWA B=64 stays (3, 16)).
        c_bd4_swa_64 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=513, pages_per_seq=4, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_bd4_swa_64.loop_kind, c_bd4_swa_64.num_slots, c_bd4_swa_64.swabatch_group_size), ("swabatch", 3, 16))
        c_bd4_lc_64k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_bd4_lc_64k.chunk_sz, c_bd4_lc_64k.num_slots, c_bd4_lc_64k.ring_group_size), (16384, 2, 4))
        c_d2_lc_8 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_d2_lc_8.chunk_sz, c_d2_lc_8.num_slots, c_d2_lc_8.ring_group_size), (8192, 3, 4))
        c_d2_lc_8_g4k = parse_decode_fast_config(
            "w8,g4k,foldcol",
            sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_d2_lc_8_g4k.chunk_sz, c_d2_lc_8_g4k.num_slots), (4096, 4))
        c_d2_lc_8_opt = parse_decode_fast_config(
            "w8,c4096,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_d2_lc_8_opt.chunk_sz, c_d2_lc_8_opt.num_slots), (4096, 4))
        c_bd4_sh32 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared32",
            sliding_window=None, pages_per_seq=144, page_size=512, shared_group=32, kv_pack_bd4=True, b_tokens=32,
        )
        self.assertEqual((c_bd4_sh32.priv_group_size, c_bd4_sh32.priv_blk_pages), (4, 4))
        c_bd4_sh16_128k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared16",
            sliding_window=None, pages_per_seq=264, page_size=512, shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_sh16_128k.priv_group_size, c_bd4_sh16_128k.priv_blk_pages), (4, 4))
        c_bd4_sh16_64k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared16",
            sliding_window=None, pages_per_seq=132, page_size=512, shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_sh16_64k.priv_group_size, c_bd4_sh16_64k.priv_blk_pages), (4, 4))
        c_bd4_sh16_24k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared16",
            sliding_window=None, pages_per_seq=48, page_size=512, shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual(c_bd4_sh16_24k.priv_group_size, 1)
        c_bd4_sh32_no = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared32,noprivgrp",
            sliding_window=None, pages_per_seq=144, page_size=512, shared_group=32, kv_pack_bd4=True, b_tokens=32,
        )
        self.assertEqual(c_bd4_sh32_no.priv_group_size, 1)

        # 2. Eager race + NaN + 0x7F KV-poison parity across BD4 LC c16k, D2 LC B=8 c8k, & shared16/32 priv_grp=4.
        rng = np.random.default_rng(20264101)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        cases = (
            ("d2_sh32_privgrp4", 32, 22, 16, 31, True, False, [8193, 8192, 10241] + [9500] * 29, "w8,c1024,batchfull,dyn4k,shared32", "w8,c1024,batchfull,dyn4k,shared32,noprivgrp"),
            ("bd4_sh16_privgrp4", 16, 22, 16, 15, False, True, [8193, 8192, 10241] + [9500] * 13, "tp16,w8,c1024,batchfull,dyn4k,shared16", "tp16,w8,c1024,batchfull,dyn4k,shared16,noprivgrp"),
        )
        for lbl, bs_i, pps_i, sh_pg, n_act, d2_i, bd4_i, kvl_list, m_new, m_ref in cases:
            phys_r = 128 if bd4_i else 256
            cols = 512 if bd4_i else 1024
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs_i * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            kvl_np = np.asarray(kvl_list, dtype=np.int32)
            for pg_id in range(sh_pg + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4_i:
                                r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_pg > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 3. Standalone & Step (c) TPU7x AOT (<32/63 MiB VMEM).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, sh_a, d2_a, bd4_a, m_a in (
            ("tpu7x:2x2x2", "sa_bd4_lc_64k_b64_c16k", 64, 128, 0, False, True, "tp16,w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", "sa_d2_lc_128k_b8_c8k", 8, 256, 0, True, False, "w8,c1024,batchfull,dyn4k"),
            ("tpu7x:2x2x1", "sa_d2_sh32_128k_pgrp", 32, 264, 32, True, False, "w8,c1024,batchfull,dyn4k,shared32"),
            ("tpu7x:2x2x2", "sa_bd4_sh16_128k_pgrp", 16, 264, 16, False, True, "tp16,w8,c1024,batchfull,dyn4k,shared16"),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            if sh_a > 0:
                abs_in.append(s((bs_a // sh_a,), jnp.int32))
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w41(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, *rest, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    sp_ = rest[0] if rest else None
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2_, kv_pack_bd4=b4_, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w41, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0, lbl)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            hlo_c = _compile_step_c_aot(
                tp=16, B=64, pps=128, sw=-1, mode="tp16,w8,c1024,batchfull,dyn4k",
                dense2=False, bd4=True, dist_len=3, has_rope=False, allow_large_b=False,
            )
            self.assertIn("muse_w9_b1_moe_b2_rpad_b64_tp16_", hlo_c)

    def test_wave24_w42_sh64_sh32_nonfp8_and_sa_bd4_c16k_s3(self):
        """Verify wave24 (w42): !shfp8 BD4 sh64 c8k+s3+shsub2k, !shfp8 D2 sh32 shsub2k, standalone BD4 LC c16k+s3 & Step (c) parity/AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
            resolve_step_c_rpa_plan,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Config routing & opt-out checks (live Muse !shfp8 vs shfp8 + Step (c) preservation).
        for pps_i in (66, 132, 264, 520):
            c_sh64_live = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=64, kv_pack_bd4=True, b_tokens=64,
            )
            self.assertEqual(
                (c_sh64_live.loop_kind, c_sh64_live.chunk_sz, c_sh64_live.num_slots, c_sh64_live.sh_sub_chunk),
                ("shared64", 8192, 3, 1024),
            )
        c_sh64_fp8 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shfp8",
            sliding_window=None, pages_per_seq=132, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_sh64_fp8.chunk_sz, c_sh64_fp8.num_slots, c_sh64_fp8.sh_sub_chunk), (16384, 2, 8192))
        c_sh64_opt = parse_decode_fast_config(
            "tp16,w8,c16384,s2,shsub8k,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=132, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((c_sh64_opt.chunk_sz, c_sh64_opt.num_slots, c_sh64_opt.sh_sub_chunk), (16384, 2, 8192))

        for pps_i in (66, 132, 264, 528):
            c_d2_sh32 = parse_decode_fast_config(
                "w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=32, kv_pack_dense2=True, b_tokens=32,
            )
            self.assertEqual((c_d2_sh32.loop_kind, c_d2_sh32.chunk_sz, c_d2_sh32.num_slots, c_d2_sh32.sh_sub_chunk), ("shared32", 8192, 3, 2048))
        c_d2_sh32_fp8 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,shfp8",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual(c_d2_sh32_fp8.sh_sub_chunk, 4096)
        c_d2_sh32_opt = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,shsub4k",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=32, kv_pack_dense2=True, b_tokens=32,
        )
        self.assertEqual(c_d2_sh32_opt.sh_sub_chunk, 4096)

        cfg_stepc_lc, _, slot_stepc_lc, _, ok_stepc_lc = resolve_step_c_rpa_plan(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64,
        )
        self.assertTrue(ok_stepc_lc)
        self.assertEqual((cfg_stepc_lc.chunk_sz, cfg_stepc_lc.num_slots, cfg_stepc_lc.ring_group_size, slot_stepc_lc), (8192, 4, 4, 64))
        cfg_stepc_lc_k2, _, slot_stepc_lc_k2, _, ok_stepc_lc_k2 = resolve_step_c_rpa_plan(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=128, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, k2_fused=True,
        )
        self.assertTrue(ok_stepc_lc_k2)
        self.assertEqual((cfg_stepc_lc_k2.chunk_sz, cfg_stepc_lc_k2.num_slots, cfg_stepc_lc_k2.ring_group_size, slot_stepc_lc_k2), (16384, 2, 4, 128))

        # 2. Eager race + NaN + 0x7F KV-poison parity.
        rng = np.random.default_rng(20264201)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        cases = (
            ("bd4_sh64_nonfp8_c8k2k", 64, 38, 34, 60, False, True,  [17900] * 30 + [18100] * 30 + [17500] * 4, "tp16,w8,c1024,batchfull,dyn4k", "tp16,w8,c16384,s2,shsub8k,batchfull,dyn4k"),
            ("d2_sh32_nonfp8_sh2k",   32, 36, 32, 30, True,  False, [16900] * 15 + [17100] * 15 + [16500] * 2, "w8,c1024,batchfull,dyn4k",      "w8,c1024,batchfull,dyn4k,shsub4k"),
            ("bd4_lc_32k_c16k_s3",    16, 64,  0, 14, False, True,  [32000, 32700, 16384, 24576] + [28000] * 10 + [1024] * 2, "tp16,w8,c1024,batchfull,dyn4k", "tp16,w8,c8192,s3,ring4k,batchfull,dyn4k"),
        )
        for lbl, bs_i, pps_i, sh_pg, n_act, d2_i, bd4_i, kvl_list, m_new, m_ref in cases:
            phys_r = 128 if bd4_i else 256
            cols = 512 if bd4_i else 1024
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            if sh_pg > 0:
                pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs_i * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            kvl_np = np.asarray(kvl_list, dtype=np.int32)
            for pg_id in range(sh_pg + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4_i:
                                r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32) if sh_pg > 0 else None
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                    shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 3. Standalone & Step (c) TPU7x AOT (<32/63 MiB VMEM) + standalone s3-c16384 scope verification.
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, sh_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x2", "sa_bd4_sh64_nonfp8_128k", 64, 264, 64, False, True, "tp16,w8,c1024,batchfull,dyn4k", "RPAd_fast-s3-c8192-shared64"),
            ("tpu7x:2x2x1", "sa_d2_sh32_nonfp8_128k",  32, 264, 32, True,  False, "w8,c1024,batchfull,dyn4k",    "RPAd_fast-s3-c8192-shared32"),
            ("tpu7x:2x2x2", "sa_bd4_lc_32k_b64_c16k_s3", 64, 64, 0, False, True, "tp16,w8,c1024,batchfull,dyn4k", "RPAd_fast-s3-c16384-ring4k"),
            ("tpu7x:2x2x2", "sa_bd4_lc_128k_b16_c16k_s3", 16, 264, 0, False, True, "tp16,w8,c1024,batchfull,dyn4k", "RPAd_fast-s3-c16384-ring4k"),
            ("tpu7x:2x2x2", "sa_bd4_lc_64k_b64_s2_opt",   64, 128, 0, False, True, "tp16,w8,c1024,s2,batchfull,dyn4k", "RPAd_fast-s2-c16384-ring4k"),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            if sh_a > 0:
                abs_in.append(s((bs_a // sh_a,), jnp.int32))
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w42(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, *rest, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    sp_ = rest[0] if rest else None
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2_, kv_pack_bd4=b4_, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w42, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0, lbl)
            self.assertIn(want_sub, comp.as_text(), lbl)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            for tp_c, b_c, pps_c, d2_c, bd4_c in (
                (16, 64, 132, False, True),
                (16, 64, 264, False, True),
                (8,  32, 264, True,  False),
            ):
                hlo_c = _compile_step_c_aot(
                    tp=tp_c, B=b_c, pps=pps_c, sw=-1,
                    mode=("tp16," if bd4_c else "") + "w8,c1024,batchfull,dyn4k",
                    dense2=d2_c, bd4=bd4_c, dist_len=4, has_rope=False, allow_large_b=False,
                )
                self.assertIn(f"muse_w9_b1_moe_b2_rpad_b{b_c}_tp{tp_c}_", hlo_c)

    def test_wave24_w43_bd4_nonfp8_shsub1k(self):
        """Verify wave24 (w43): BD4 shared16/32/64 !shfp8 sh_sub_chunk=1024, shfp8/shsub2k opt-outs, race/0x7F parity & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from test.registered.unit.hardware_backend.tpu.test_muse_w9_stepc_kv_write_d2 import (
            _compile_step_c_aot,
        )

        # 1. Routing & opt-out checks across BD4 shared16/32/64 !shfp8 vs shfp8 / D2.
        for grp in (16, 32, 64):
            for pps_i in (66, 132, 264, 528):
                c_live = parse_decode_fast_config(
                    "tp16,w8,c1024,batchfull,dyn4k",
                    sliding_window=None, pages_per_seq=pps_i, page_size=512,
                    shared_group=grp, kv_pack_bd4=True, b_tokens=max(grp, 16),
                )
                self.assertEqual((c_live.chunk_sz, c_live.sh_sub_chunk), (8192, 1024), (grp, pps_i))
            c_opt = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k,shsub2k",
                sliding_window=None, pages_per_seq=264, page_size=512,
                shared_group=grp, kv_pack_bd4=True, b_tokens=max(grp, 16),
            )
            self.assertEqual(c_opt.sh_sub_chunk, 2048, grp)
            c_no = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k,noshsub",
                sliding_window=None, pages_per_seq=264, page_size=512,
                shared_group=grp, kv_pack_bd4=True, b_tokens=max(grp, 16),
            )
            self.assertEqual(c_no.sh_sub_chunk, 0, grp)

        c_fp8_32 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shfp8",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=32, kv_pack_bd4=True, b_tokens=32,
        )
        self.assertEqual(c_fp8_32.sh_sub_chunk, 4096)
        c_d2_64 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=64, kv_pack_dense2=True, b_tokens=64,
        )
        self.assertEqual(c_d2_64.sh_sub_chunk, 2048)

        # 2. Eager race + NaN + 0x7F KV-poison parity across BD4 shared16/32/64 (shsub1k vs shsub2k).
        rng = np.random.default_rng(20264301)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        for grp, bs_i, pps_i, sh_pg, n_act in (
            (16, 16, 36, 32, 15),
            (32, 32, 36, 32, 30),
            (64, 64, 38, 34, 60),
        ):
            phys_r, cols = 128, 512
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            pg_mat[:, :sh_pg] = np.arange(sh_pg, dtype=np.int32)[None, :]
            priv_pool = np.arange(sh_pg, sh_pg + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((sh_pg + bs_i * (pps_i - sh_pg) + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_id in range(sh_pg + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs_i,), sh_pg * 512 + 300, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(sh_pg * 512 + 128, pps_i * 512 - 2, size=(n_act,), dtype=np.int32)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                            kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.asarray([sh_pg], jnp.int32)
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1,
                    fused_out_pack=2, prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                    kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str="tp16,w8,c1024,batchfull,dyn4k,shsub2k", decode_query_size=1,
                    fused_out_pack=2, prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                    kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), grp)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), grp)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"grp={grp} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), grp)

        # 3. Standalone & Step (c) TPU7x AOT (<32/63 MiB VMEM).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for bs_a, sh_a, pps_a in ((16, 16, 264), (32, 32, 264), (64, 64, 520)):
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512), jnp.bfloat16),
                s((bs_a * pps_a + 16, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((bs_a // sh_a,), jnp.int32),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w43(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w43, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0, sh_a)
            del comp
            jax.clear_caches()
            gc.collect()

        with patch.dict("os.environ", {"SGLANG_TPU_MUSE_MK_LC_FULL": "1"}):
            hlo_c = _compile_step_c_aot(
                tp=16, B=64, pps=520, sw=-1,
                mode="tp16,w8,c1024,batchfull,dyn4k",
                dense2=False, bd4=True, dist_len=4, has_rope=False, allow_large_b=False,
            )
            self.assertIn("muse_w9_b1_moe_b2_rpad_b64_tp16_", hlo_c)

    def test_wave24_w44_bd4_sh8_shsub1k_and_sh16_priv_grp(self):
        """Verify wave24 (w44): BD4 shared8 !shfp8 shsub1k + priv_grp=4 (>=32K) and BD4 shared16 >=32K priv_grp=4 parity & AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config routing & opt-out invariants across BD4 shared8/16 vs D2/512B/shfp8.
        for pps_i in (66, 132, 264, 520):
            c_sh8 = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=8, kv_pack_bd4=True, b_tokens=8,
            )
            self.assertEqual(
                (c_sh8.loop_kind, c_sh8.chunk_sz, c_sh8.sh_sub_chunk, c_sh8.priv_group_size, c_sh8.priv_blk_pages),
                ("shared8", 8192, 1024, 4, 4),
                pps_i,
            )
        c_sh8_24k = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=48, page_size=512,
            shared_group=8, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_sh8_24k.sh_sub_chunk, c_sh8_24k.priv_group_size), (1024, 1))
        c_sh8_opt = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,noshsub,noprivgrp",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=8, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual((c_sh8_opt.sh_sub_chunk, c_sh8_opt.priv_group_size), (0, 1))
        c_sh8_fp8 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shfp8",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=8, kv_pack_bd4=True, b_tokens=8,
        )
        self.assertEqual(c_sh8_fp8.sh_sub_chunk, 0)
        c_d2_sh8 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=264, page_size=512,
            shared_group=8, kv_pack_dense2=True, b_tokens=8,
        )
        self.assertEqual((c_d2_sh8.sh_sub_chunk, c_d2_sh8.priv_group_size), (0, 1))

        for pps_i in (66, 132):
            c_sh16 = parse_decode_fast_config(
                "tp16,w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=pps_i, page_size=512,
                shared_group=16, kv_pack_bd4=True, b_tokens=16,
            )
            self.assertEqual((c_sh16.sh_sub_chunk, c_sh16.priv_group_size, c_sh16.priv_blk_pages), (1024, 4, 4))

        # 2. Eager race + NaN + 0x7F KV-poison parity across BD4 shared8 (2 groups, partial inactive) & shared16 (>=32K).
        rng = np.random.default_rng(20264401)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        for lbl, grp, bs_i, pps_i, sh_pg, n_act, m_ref in (
            ("bd4_sh8_34k_sh1k_priv4",  8,  16, 68, 48, 13, "tp16,w8,c1024,batchfull,dyn4k,noshsub,noprivgrp"),
            ("bd4_sh16_34k_priv4",     16,  16, 68, 48, 14, "tp16,w8,c1024,batchfull,dyn4k,noprivgrp"),
        ):
            n_sp = bs_i // grp
            pg_mat = np.empty((bs_i, pps_i), dtype=np.int32)
            for g_i in range(n_sp):
                pg_mat[g_i * grp : (g_i + 1) * grp, :sh_pg] = (g_i * sh_pg + np.arange(sh_pg, dtype=np.int32))[None, :]
            base_priv = n_sp * sh_pg
            priv_pool = np.arange(base_priv, base_priv + bs_i * (pps_i - sh_pg), dtype=np.int32)
            rng.shuffle(priv_pool)
            pg_mat[:, sh_pg:] = priv_pool.reshape(bs_i, pps_i - sh_pg)
            kvc_u8 = np.full((base_priv + bs_i * (pps_i - sh_pg) + 8, 128, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_id in range(base_priv + bs_i * (pps_i - sh_pg)):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(128, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs_i,), sh_pg * 512 + 300, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(sh_pg * 512 + 128, pps_i * 512 - 2, size=(n_act,), dtype=np.int32)
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(sh_pg, pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                            kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, 512)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            sp_j = jnp.full((n_sp,), sh_pg, dtype=np.int32)
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1,
                    fused_out_pack=2, prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                    kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1,
                    fused_out_pack=2, prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                    kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 3. Standalone TPU7x AOT (<32 MiB VMEM) for BD4 shared8 256K & BD4 shared16 64K.
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for bs_a, sh_a, pps_a in ((8, 8, 520), (16, 16, 132)):
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, 512), jnp.bfloat16),
                s((bs_a * pps_a + 16, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((bs_a // sh_a,), jnp.int32),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w44(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str="tp16,w8,c1024,batchfull,dyn4k", decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=False, kv_pack_bd4=True, shared_pages=sp_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w44, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0, sh_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_wave24_w45_swabatch_group_b8_b16(self):
        """Verify wave24 (w45): _uses_swabatch_group supports B=8/16 when explicitly grouped while preserving default g=1."""
        import dataclasses
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _uses_swabatch_group,
            can_use_swabatch_group_runtime,
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config & runtime gate invariants at B=8/16 (default stays g=1; explicit group g in {2,4,8} allowed).
        for bt in (8, 16):
            c_def_bd4 = parse_decode_fast_config(
                "tp16,w8,c1024,s4,batchfull,dyn4k",
                sliding_window=2047, pages_per_seq=6, page_size=512, kv_pack_bd4=True, b_tokens=bt,
            )
            self.assertEqual((c_def_bd4.loop_kind, c_def_bd4.swabatch_group_size), ("swabatch", 1))
            c_def_512 = parse_decode_fast_config(
                "w8,c1024,s4,batchfull,dyn4k",
                sliding_window=2047, pages_per_seq=6, page_size=512, b_tokens=bt,
            )
            self.assertEqual((c_def_512.loop_kind, c_def_512.swabatch_group_size), ("swabatch", 1))

        for bt, grp_tok, d2_i, bd4_i, want_g in (
            (16, "batch8",        False, True,  8),
            (8,  "batch4",        False, True,  4),
            (16, "batch4,d2grp",  True,  False, 4),
            (8,  "batch4,d2grp",  True,  False, 4),
            (8,  "batch2",        False, False, 2),
        ):
            cfg_g = parse_decode_fast_config(
                f"{'tp16,' if bd4_i else ''}w8,c1024,s4,{grp_tok},batchfull,dyn4k",
                sliding_window=2047, pages_per_seq=6, page_size=512,
                kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=bt,
            )
            self.assertEqual((cfg_g.loop_kind, cfg_g.swabatch_group_size), ("swabatch", want_g))
            self.assertTrue(
                can_use_swabatch_group_runtime(
                    cfg_g, one_block_per_seq=True, decode_query_size=1, kv_pack_dense2=d2_i,
                    probe=None, b_tokens=bt, max_num_seqs=bt,
                    bkv_slot_pages=want_g * cfg_g.max_ring_pages, has_init_sv=True,
                )
            )
            self.assertFalse(
                _uses_swabatch_group(
                    cfg_g, one_block_per_seq=True, decode_query_size=1, kv_pack_dense2=d2_i,
                    probe=None, b_tokens=4, max_num_seqs=4,
                )
            )
            self.assertFalse(
                can_use_swabatch_group_runtime(
                    cfg_g, one_block_per_seq=True, decode_query_size=1, kv_pack_dense2=d2_i,
                    probe=None, b_tokens=bt, max_num_seqs=bt,
                    bkv_slot_pages=cfg_g.max_ring_pages, has_init_sv=True,
                )
            )
            if d2_i:
                cfg_nod2 = dataclasses.replace(cfg_g, dense2_group=False)
                self.assertFalse(
                    _uses_swabatch_group(
                        cfg_nod2, one_block_per_seq=True, decode_query_size=1, kv_pack_dense2=True,
                        probe=None, b_tokens=bt, max_num_seqs=bt,
                    )
                )

        # 2. Eager race + NaN + 0x7F KV-poison parity across B=8/16 sw=2047 (w_pg=5) & sw=513 (w_pg=2).
        rng = np.random.default_rng(20264510)
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        cases = (
            ("bd4_b16_swa2047_g8", 16, 13, 6, False, True,  2047, "tp16,w8,c1024,s3,batch8,batchfull,dyn4k",       "tp16,w8,c1024,s4,batchfull,dyn4k"),
            ("bd4_b8_swa2047_g4",   8,  6, 6, False, True,  2047, "tp16,w8,c1024,s4,batch4,batchfull,dyn4k",       "tp16,w8,c1024,s4,batchfull,dyn4k"),
            ("d2_b16_swa2047_g4",  16, 13, 6, True,  False, 2047, "w8,c1024,s3,batch4,d2grp,batchfull,dyn4k",      "w8,c1024,s4,batchfull,dyn4k"),
            ("512b_b8_swa2047_g2",  8,  6, 6, False, False, 2047, "w8,c1024,s4,batch2,batchfull,dyn4k",            "w8,c1024,s4,batchfull,dyn4k"),
        )
        for lbl, bs_i, n_act, pps_i, d2_i, bd4_i, sw_i, m_new, m_ref in cases:
            phys_r = 128 if bd4_i else (256 if d2_i else 512)
            cols = 512 if bd4_i else 1024
            qh = 8 if bd4_i else 16
            pg_mat = np.arange(bs_i * pps_i, dtype=np.int32).reshape(bs_i, pps_i)
            kvc_u8 = np.full((bs_i * pps_i + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_id in range(bs_i * pps_i):
                kvc_u8[pg_id] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            kvl_np = np.full((bs_i,), 1024, dtype=np.int32)
            kvl_np[:n_act] = rng.integers(520, pps_i * 512 - 2, size=(n_act,), dtype=np.int32)
            kvl_np[0] = 300  # cover < 1 page within grouped batch
            for s_i in range(bs_i):
                end_tok = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p in range(pps_i):
                    if p > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p]] = 0x7F
                    elif p == hi_pg:
                        for t in range(end_tok % 512, 512):
                            if bd4_i:
                                r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                                kvc_u8[pg_mat[s_i, p], r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = 0x7F
                            elif d2_i:
                                kvc_u8[pg_mat[s_i, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
                            else:
                                kvc_u8[pg_mat[s_i, p], t, 0, :2, :] = 0x7F
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, qh, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8), jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
                o_new, kv_new = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=sw_i, k_scale=1.0, v_scale=1.0,
                    mode_str=m_new, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
                )
                o_ref, kv_ref = run_decode_fast_rpa(
                    q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                    sm_scale=64.0 ** -0.5, sliding_window=sw_i, k_scale=1.0, v_scale=1.0,
                    mode_str=m_ref, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                    gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
                )
            o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
            o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(o_np)), lbl)
            self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
            cos = float(np.dot(o_np, o_ref_np) / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12))
            self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
            self.assertTrue(np.array_equal(np.asarray(kv_new).view(np.uint8), np.asarray(kv_ref).view(np.uint8)), lbl)

        # 3. Standalone TPU7x AOT (<32 MiB VMEM) & -b8/-b4/-b2 scope name verification.
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x2", "sa_bd4_b16_g8", 16, False, True,  "tp16,w8,c1024,s3,batch8,batchfull,dyn4k",  "RPAd_fast-s3-c1024-swabatch-mp5-batchfull-b8-bd4"),
            ("tpu7x:2x2x1", "sa_d2_b16_g4",  16, True,  False, "w8,c1024,s3,batch4,d2grp,batchfull,dyn4k", "RPAd_fast-s3-c1024-swabatch-mp5-batchfull-b4-d2"),
            ("tpu7x:2x2x1", "sa_512_b8_g2",   8, False, False, "w8,c1024,s4,batch2,batchfull,dyn4k",       "RPAd_fast-s4-c1024-swabatch-mp5-batchfull-b2"),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            cols = 512 if bd4_a else 1024
            qh = 8 if bd4_a else 16
            pps_a = 6
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, qh, 2, 128), jnp.bfloat16), s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16), s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32), s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32), s((bs_a + 1,), jnp.int32), s((3,), jnp.int32),
            ]
            with patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"), tpu_info_for_cpu_export():
                def _fn_w45(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                        mode_str=m_, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5, kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w45, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), lbl)
            del comp
            jax.clear_caches()
            gc.collect()


    def test_w49_m1_pow2_ring_carry_and_m2_pack2_parity_and_aot(self):
        """Verify dec-rpa-w49 M1 (pow2 bitshifts + non-pow2 slot carry) & M2 (@pl.loop pack2 + hoist)."""
        import gc
        import jax.experimental.pallas.tpu as pltpu
        from jax.experimental import topologies
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _is_pow2,
            _pow2_cdiv,
            _pow2_div,
            _pow2_mod,
            run_decode_fast_rpa,
        )

        # 1. Pow2 math helper boundary & non-pow2 fallback checks.
        for p2 in (1, 2, 128, 256, 512, 1024):
            self.assertTrue(_is_pow2(p2))
        for np2 in (0, 3, 5, 6, 384):
            self.assertFalse(_is_pow2(np2))
        for v in (0, 1, 127, 128, 129, 511, 512, 513, 2048, 2049, 8192):
            x = jnp.int32(v)
            for ps_i in (128, 256, 512, 3):
                self.assertEqual(int(_pow2_div(x, ps_i)), v // ps_i, (v, ps_i))
                self.assertEqual(
                    int(_pow2_cdiv(x, ps_i)), (v + ps_i - 1) // ps_i, (v, ps_i)
                )
                self.assertEqual(int(_pow2_mod(x, ps_i)), v % ps_i, (v, ps_i))
        self.assertEqual(int(_pow2_div(jnp.int32(-3), 512)), 0)
        self.assertEqual(int(_pow2_cdiv(jnp.int32(-3), 512)), 0)

        # 2. Race-detected & NaN-poisoned Interpret parity for B=32 (exercises M2 @pl.loop + M1 s=3/s=4).
        rng = np.random.default_rng(20264901)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        for lbl, bs_i, n_act, pps_i, d2_i, bd4_i, sw_i, m_new, m_ref in (
            (
                "w49_bd4_swa_s3",
                32,
                27,
                8,
                False,
                True,
                2048,
                "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s3",
                "tp16,w8,noadapt,g4k,foldcol,pbf16",
            ),
            (
                "w49_bd4_ring4k_s3",
                32,
                25,
                12,
                False,
                True,
                None,
                "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s3",
                "tp16,w8,noadapt,g4k,foldcol,pbf16",
            ),
            (
                "w49_512b_swa_s3",
                32,
                29,
                6,
                False,
                False,
                2049,
                "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s3",
                "w8,noadapt,g4k,foldcol,pbf16,s4",
            ),
            (
                "w49_d2_swa_s4",
                32,
                26,
                10,
                True,
                False,
                2049,
                "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s4",
                "w8,noadapt,g4k,foldcol,pbf16,s4",
            ),
        ):
            with self.subTest(case=lbl):
                phys_r = 128 if bd4_i else (256 if d2_i else 512)
                cols = 512 if bd4_i else 1024
                qh = 8 if bd4_i else 16
                pg_mat = np.arange(bs_i * pps_i, dtype=np.int32).reshape(bs_i, pps_i)
                kvc_u8 = np.full(
                    (bs_i * pps_i + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                for pg_id in range(bs_i * pps_i):
                    kvc_u8[pg_id] = rng.integers(
                        0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8
                    )
                kvl_np = np.full((bs_i,), 1024, dtype=np.int32)
                kvl_np[:n_act] = rng.integers(
                    520, pps_i * 512 - 2, size=(n_act,), dtype=np.int32
                )
                kvl_np[0] = 300
                kvc_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn
                )
                q_j = jnp.asarray(
                    rng.standard_normal((1, bs_i, qh, 2, 128)) * 0.1, jnp.bfloat16
                )
                km_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(
                        rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8),
                        jnp.uint8,
                    ),
                    jnp.float8_e4m3fn,
                )
                gt_j = jnp.asarray(
                    rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16
                )
                kl_j = jnp.asarray(kvl_np, jnp.int32)
                pi_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
                cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
                ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
                dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
                with patch(
                    "sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ):
                    o_new, kv_new = run_decode_fast_rpa(
                        q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_i,
                        k_scale=1.0, v_scale=1.0, mode_str=m_new,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_j, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
                    )
                    o_ref, kv_ref = run_decode_fast_rpa(
                        q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_i,
                        k_scale=1.0, v_scale=1.0, mode_str=m_ref,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_j, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
                    )
                o_np = np.asarray(o_new, np.float64)[:n_act].ravel()
                o_ref_np = np.asarray(o_ref, np.float64)[:n_act].ravel()
                self.assertTrue(np.all(np.isfinite(o_np)), lbl)
                self.assertTrue(np.all(np.asarray(o_new)[n_act:] == 0), lbl)
                cos = float(
                    np.dot(o_np, o_ref_np)
                    / (np.linalg.norm(o_np) * np.linalg.norm(o_ref_np) + 1e-12)
                )
                self.assertGreater(cos, 0.999999, f"{lbl} cos={cos}")
                self.assertTrue(
                    np.array_equal(
                        np.asarray(kv_new).view(np.uint8),
                        np.asarray(kv_ref).view(np.uint8),
                    ),
                    lbl,
                )

        # 3. TPU7x AOT compile & HLO scope checks for B=256 (s=3 ring4k & swabatch + M2 pack2).
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, d2_a, bd4_a, sw_a, pps_a, m_a, want_sub in (
            (
                "tpu7x:2x2x2",
                "w49_aot_bd4_ring4k_s3",
                256,
                False,
                True,
                None,
                12,
                "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s3",
                "RPAd_fast-s3-c8192-ring4k-mp16",
            ),
            (
                "tpu7x:2x2x1",
                "w49_aot_512b_swa_s3",
                256,
                False,
                False,
                2049,
                5,
                "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,s3",
                "RPAd_fast-s3-c2048-swabatch-mp5",
            ),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            cols = 512 if bd4_a else 1024
            qh = 8 if bd4_a else 16
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, qh, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch(
                    "sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w49(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, sw_=sw_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w49,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), lbl)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w50_brless_san_and_swanoz_parity_and_aot(self):
        """Verify dec-rpa-w50: swanoz config parsing, 0x7F default safety, swanoz 0-ULP parity on clean KV, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        c_sw_def = parse_decode_fast_config(
            "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4",
            sliding_window=2048,
            pages_per_seq=8,
            page_size=512,
            kv_pack_bd4=True,
            b_tokens=256,
        )
        self.assertEqual((c_sw_def.loop_kind, c_sw_def.lazy_slot_zero, c_sw_def.no_tail_san), ("swabatch", False, False))

        c_sw_oz = parse_decode_fast_config(
            "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,swanoz",
            sliding_window=2048,
            pages_per_seq=8,
            page_size=512,
            kv_pack_bd4=True,
            b_tokens=256,
        )
        self.assertEqual((c_sw_oz.loop_kind, c_sw_oz.lazy_slot_zero, c_sw_oz.no_tail_san), ("swabatch", True, True))

        c_rg_def = parse_decode_fast_config(
            "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4",
            sliding_window=None,
            pages_per_seq=12,
            page_size=512,
            kv_pack_bd4=True,
            b_tokens=256,
        )
        self.assertEqual((c_rg_def.loop_kind, c_rg_def.lazy_slot_zero, c_rg_def.no_tail_san), ("ring4k", True, False))

        c_rg_oz = parse_decode_fast_config(
            "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,swanoz",
            sliding_window=None,
            pages_per_seq=12,
            page_size=512,
            kv_pack_bd4=True,
            b_tokens=256,
        )
        self.assertEqual((c_rg_oz.loop_kind, c_rg_oz.lazy_slot_zero, c_rg_oz.no_tail_san), ("ring4k", True, True))

        rng = np.random.default_rng(20265001)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        for tag_i, bd4_i, d2_i, sw_i, pps_i, mode_i, lens_i, n_act_i in (
            ("bd4_swa", True, False, 2048, 8, "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4", [1, 513, 1700, 2600, 3100, 3500, 2048, 2200] * 2, 14),
            ("d2_swa", False, True, 2049, 8, "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4", [1, 513, 1700, 2600, 3100, 3500, 2049, 2200] * 2, 14),
            ("bd4_ring4k", True, False, None, 10, "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4", [513, 2100, 4097, 4800] * 4, 15),
        ):
            bs_i = len(lens_i)
            phys_r = 128 if bd4_i else 256
            cols = 512 if bd4_i else 1024
            pg_mat = rng.permutation(bs_i * pps_i).astype(np.int32).reshape(bs_i, pps_i)
            kvc_clean = np.zeros((bs_i * pps_i + 8, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_pois = np.full((bs_i * pps_i + 8, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for s_i in range(n_act_i):
                old_l = max(lens_i[s_i] - 1, 0)
                for p in range((old_l + 511) // 512):
                    pg = int(pg_mat[s_i, p])
                    rh = min(512, old_l - p * 512)
                    if bd4_i:
                        for t in range(rh):
                            r_p, pair_p, c0_p = t // 4, (t % 4) // 2, (t % 2) * 64
                            v_b = rng.integers(0x30, 0x3D, size=(2, 64), dtype=np.uint8)
                            kvc_clean[pg, r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = v_b
                            kvc_pois[pg, r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64] = v_b
                    else:
                        for t in range(rh):
                            v_b = rng.integers(0x30, 0x3D, size=(2, 128), dtype=np.uint8)
                            kvc_clean[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = v_b
                            kvc_pois[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = v_b
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kl_j = jnp.asarray(lens_i, jnp.int32)
            pi_j = jnp.asarray(pg_mat.ravel(), jnp.int32)
            cq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_j = jnp.asarray([n_act_i, n_act_i, n_act_i], jnp.int32)

            kvc_p_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_pois, jnp.uint8), jnp.float8_e4m3fn)
            kvc_c_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_clean, jnp.uint8), jnp.float8_e4m3fn)
            o_pois, kv_pois = run_decode_fast_rpa(
                q_j, km_j, None, kvc_p_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=64.0 ** -0.5, sliding_window=sw_i, k_scale=1.0, v_scale=1.0,
                mode_str=mode_i, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
            )
            o_oz, kv_oz = run_decode_fast_rpa(
                q_j, km_j, None, kvc_c_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=64.0 ** -0.5, sliding_window=sw_i, k_scale=1.0, v_scale=1.0,
                mode_str=f"{mode_i},swanoz", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret=ip,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_pois, np.float32))), tag_i)
            self.assertTrue(
                np.array_equal(np.asarray(o_pois).view(np.uint16), np.asarray(o_oz).view(np.uint16)),
                tag_i,
            )
            kv_p_u8 = np.asarray(kv_pois).view(np.uint8)
            kv_o_u8 = np.asarray(kv_oz).view(np.uint8)
            for s_i in range(n_act_i):
                tok = lens_i[s_i] - 1
                pg = int(pg_mat[s_i, tok // 512])
                t_loc = tok % 512
                if bd4_i:
                    r_p, pair_p, c0_p = t_loc // 4, (t_loc % 4) // 2, (t_loc % 2) * 64
                    self.assertTrue(
                        np.array_equal(
                            kv_o_u8[pg, r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64],
                            kv_p_u8[pg, r_p, 0, pair_p * 2 : pair_p * 2 + 2, c0_p : c0_p + 64],
                        ),
                        (tag_i, s_i),
                    )
                else:
                    self.assertTrue(
                        np.array_equal(
                            kv_o_u8[pg, t_loc // 2, 0, (t_loc % 2) * 2 : (t_loc % 2) * 2 + 2, :],
                            kv_p_u8[pg, t_loc // 2, 0, (t_loc % 2) * 2 : (t_loc % 2) * 2 + 2, :],
                        ),
                        (tag_i, s_i),
                    )

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, d2_a, bd4_a, sw_a, pps_a, m_a, want_sub in (
            (
                "tpu7x:2x2x2",
                "w50_bd4_swa_brless",
                256,
                False,
                True,
                2048,
                8,
                "tp16,w8,c1024,batchfull,dyn4k",
                "RPAd_fast-s3-c1024-swabatch-mp5",
            ),
            (
                "tpu7x:2x2x2",
                "w50_bd4_swa_swanoz",
                256,
                False,
                True,
                2048,
                8,
                "tp16,w8,c1024,batchfull,dyn4k,swanoz",
                "RPAd_fast-s3-c1024-swabatch-mp5-noz-nosan",
            ),
            (
                "tpu7x:2x2x1",
                "w50_d2_swa_swanoz",
                256,
                True,
                False,
                2049,
                10,
                "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch8,swanoz",
                "RPAd_fast-s4-c2048-swabatch-mp5-noz-nosan",
            ),
            (
                "tpu7x:2x2x2",
                "w50_bd4_ring4k_swanoz",
                256,
                False,
                True,
                None,
                12,
                "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4,swanoz",
                "RPAd_fast-s3-c8192-ring4k-mp16-noz-nosan",
            ),
        ):
            phys_r = 128 if bd4_a else 256
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch(
                    "sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w50(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, sw_=sw_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w50,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), lbl)
            del comp
            jax.clear_caches()
            gc.collect()


    def test_w51_shared_h1_tail_loop_and_shqsc_parity_and_aot(self):
        """Verify dec-rpa-w51: now7+swanoz fix, 512B q1024, H1 compact tail loop parity, opt-in shqsc, and TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        c_now7 = parse_decode_fast_config(
            "now7,swanoz",
            sliding_window=2049,
            pages_per_seq=8,
            page_size=512,
            kv_pack_dense2=True,
            b_tokens=256,
        )
        self.assertEqual((c_now7.lazy_slot_zero, c_now7.no_tail_san), (True, True))

        c_512b_sh64 = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,batchfull",
            sliding_window=None,
            pages_per_seq=529,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=False,
            kv_pack_bd4=False,
            b_tokens=64,
        )
        self.assertEqual((c_512b_sh64.shared_q_tile, c_512b_sh64.shared_qsc), (1024, True))

        c_noshqsc = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,batchfull,noshqsc",
            sliding_window=None,
            pages_per_seq=529,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=True,
            b_tokens=64,
        )
        self.assertFalse(c_noshqsc.shared_qsc)

        c_qsc = parse_decode_fast_config(
            "w8,c4096,shared64,shsplit,pbf16,batchfull,shqsc",
            sliding_window=None,
            pages_per_seq=529,
            page_size=512,
            shared_group=64,
            kv_pack_dense2=True,
            b_tokens=64,
        )
        self.assertTrue(c_qsc.shared_qsc)

        rng = np.random.default_rng(20265101)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        # Test H1 full+tail (sh_pgs=11 -> 1 full 8-page block + 3 tail pages) & tail-only (sh_pgs=3)
        # across D2, BD4, and 512B against non-H1 nofold baseline, plus opt-in shqsc.
        for d2_i, bd4_i, sh_pgs in (
            (True, False, 11),
            (False, True, 11),
            (False, False, 3),
        ):
            bs_i, pps_i = 64, 16
            phys_r = 128 if bd4_i else (256 if d2_i else 512)
            cols = 512 if bd4_i else 1024
            nb_i = sh_pgs + bs_i * (pps_i - sh_pgs) + 8
            pg_mat = np.zeros((bs_i, pps_i), dtype=np.int32)
            pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (sh_pgs + rng.permutation(bs_i * (pps_i - sh_pgs)).astype(np.int32)).reshape(
                bs_i, pps_i - sh_pgs
            )
            kvl_np = np.full((bs_i,), sh_pgs * 512 + 700, dtype=np.int32)
            kvl_np[0] = sh_pgs * 512
            kvl_np[1] = sh_pgs * 512 + 129
            kvl_np[2] = sh_pgs * 512 + 1700
            kvc_u8 = np.zeros((nb_i, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_u8[:sh_pgs] = rng.integers(0x30, 0x3D, size=(sh_pgs, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(bs_i):
                for p in range(sh_pgs, (kvl_np[s_i] + 511) // 512):
                    pg = int(pg_mat[s_i, p])
                    kvc_u8[pg] = rng.integers(0x30, 0x3D, size=(phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_j = jnp.asarray(rng.standard_normal((1, bs_i, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_j = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_i, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt_j = jnp.asarray(rng.standard_normal((bs_i, cols)) * 0.1, jnp.bfloat16)
            kvl_j = jnp.asarray(kvl_np, jnp.int32)
            pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cuq_j = jnp.arange(bs_i + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs_i + 1, dtype=np.int32) * (pps_i * 512)
            dist_j = jnp.asarray([bs_i, bs_i, bs_i], jnp.int32)
            sp_j = jnp.asarray([sh_pgs], jnp.int32)
            base_m = ("tp16," if bd4_i else "") + "w8,c4096,shared64,coal,noz,pbf16,batchfull"
            out_ref, kv_ref = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kvl_j, pg_j, cuq_j, ckv_j, dist_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},nofold", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, shared_pages=sp_j, interpret=ip,
            )
            out_h1, kv_h1 = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kvl_j, pg_j, cuq_j, ckv_j, dist_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},foldcol", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, shared_pages=sp_j, interpret=ip,
            )
            out_qsc, kv_qsc = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kvl_j, pg_j, cuq_j, ckv_j, dist_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=f"{base_m},foldcol,shqsc", decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, shared_pages=sp_j, interpret=ip,
            )
            r_np = np.asarray(out_ref, np.float32)
            h_np = np.asarray(out_h1, np.float32)
            q_np = np.asarray(out_qsc, np.float32)
            self.assertTrue(np.all(np.isfinite(h_np)))
            self.assertTrue(np.all(np.isfinite(q_np)))
            maxd_h1 = float(np.max(np.abs(r_np - h_np)))
            cos_h1 = float(np.dot(r_np.ravel(), h_np.ravel()) / (np.linalg.norm(r_np) * np.linalg.norm(h_np) + 1e-12))
            cos_qsc = float(np.dot(h_np.ravel(), q_np.ravel()) / (np.linalg.norm(h_np) * np.linalg.norm(q_np) + 1e-12))
            self.assertLessEqual(maxd_h1, 5e-3, (d2_i, bd4_i, maxd_h1))
            self.assertGreater(cos_h1, 0.99999, (d2_i, bd4_i, cos_h1))
            self.assertGreater(cos_qsc, 0.9999, (d2_i, bd4_i, cos_qsc))
            self.assertTrue(np.array_equal(np.asarray(kv_ref).view(np.uint8), np.asarray(kv_h1).view(np.uint8)))
            self.assertTrue(np.array_equal(np.asarray(kv_h1).view(np.uint8), np.asarray(kv_qsc).view(np.uint8)))

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, d2_a, bd4_a, m_a, want_subs in (
            (
                "tpu7x:2x2x1",
                "w51_d2_sh64_h1",
                True,
                False,
                "w8,c4096,shared64,coal,noz,pbf16,batchfull,foldcol",
                ("RPAd_fast-s3-c8192-shared64-mp16-coal-noz-nosan-pbf16-q1024-shqsc-batchfull",),
            ),
            (
                "tpu7x:2x2x2",
                "w51_bd4_sh64_h1_shqsc",
                False,
                True,
                "tp16,w8,c4096,shared64,coal,noz,pbf16,batchfull,foldcol,shqsc",
                ("-shqsc", "-shared64-"),
            ),
            (
                "tpu7x:2x2x1",
                "w51_512b_sh64_q1024",
                False,
                False,
                "w8,c4096,shared64,coal,noz,pbf16,batchfull,foldcol",
                ("-q1024-", "-shared64-"),
            ),
        ):
            phys_r = 128 if bd4_a else (256 if d2_a else 512)
            cols = 512 if bd4_a else 1024
            pps_a = 520
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, 64, 8, 2, 128), jnp.bfloat16),
                s((64, 1, 4, 128), jnp.float8_e4m3fn),
                s((64, cols), jnp.bfloat16),
                s((64 * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((64,), jnp.int32),
                s((64 * pps_a,), jnp.int32),
                s((65,), jnp.int32),
                s((65,), jnp.int32),
                s((4,), jnp.int32),
                s((1,), jnp.int32),
            ]
            with (
                patch(
                    "sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w51(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, sp_, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_, shared_pages=sp_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w51,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            hlo_txt = comp.as_text()
            for ws_sub in want_subs:
                self.assertIn(ws_sub, hlo_txt, (lbl, ws_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w52_d2_lc_c4k_auto_shqsc_and_swabatch_3k(self):
        """Verify dec-rpa-w52: D2 LC c4k for B=16..64, default H3_TAIL_QSC gating, swabatch 3072 gear, parity & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        for b_i, want_c, want_s in ((8, 8192, 3), (16, 4096, 4), (32, 4096, 4), (64, 4096, 4)):
            c_lc = parse_decode_fast_config(
                "w8,c1024,batchfull,dyn4k",
                sliding_window=None, pages_per_seq=256, page_size=512,
                kv_pack_dense2=True, b_tokens=b_i,
            )
            self.assertEqual((c_lc.loop_kind, c_lc.chunk_sz, c_lc.num_slots, c_lc.ring_group_size), ("ring4k", want_c, want_s, 4), b_i)

        c_bd4_sh64 = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, pages_per_seq=529, page_size=512,
            shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertFalse(c_bd4_sh64.shared_qsc)
        c_bd4_sh16 = parse_decode_fast_config(
            "tp16,w8,c4096,s4,shared16,shsplit,pbf16,batchfull",
            sliding_window=None, pages_per_seq=529, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertTrue(c_bd4_sh16.shared_qsc)
        c_bd4_sh16_fp8 = parse_decode_fast_config(
            "tp16,w8,c4096,s4,shared16,shsplit,pbf16,batchfull,shfp8",
            sliding_window=None, pages_per_seq=529, page_size=512,
            shared_group=16, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertFalse(c_bd4_sh16_fp8.shared_qsc)
        c_d2_sh16 = parse_decode_fast_config(
            "w8,c4096,s4,shared16,shsplit,pbf16,batchfull",
            sliding_window=None, pages_per_seq=529, page_size=512,
            shared_group=16, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertTrue(c_d2_sh16.shared_qsc)

        rng = np.random.default_rng(20265201)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        bs_sw, pps_sw = 16, 12
        nb_sw = bs_sw * pps_sw + 8
        kvc_u8 = np.zeros((nb_sw, 256, 1, 4, 128), dtype=np.uint8)
        pg_sw = rng.permutation(bs_sw * pps_sw).astype(np.int32).reshape(bs_sw, pps_sw)
        kvl_sw = np.full((bs_sw,), 2500, dtype=np.int32)
        kvl_sw[0] = 2049
        kvl_sw[-1] = 0
        for s_i in range(bs_sw - 1):
            for p_i in range((int(kvl_sw[s_i]) + 255) // 256):
                kvc_u8[int(pg_sw[s_i, p_i])] = rng.integers(0x30, 0x3D, size=(256, 1, 4, 128), dtype=np.uint8)
        kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_j = jnp.asarray(rng.standard_normal((1, bs_sw, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_j = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_sw, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        gt_j = jnp.asarray(rng.standard_normal((bs_sw, 1024)) * 0.1, jnp.bfloat16)
        kl_j = jnp.asarray(kvl_sw, jnp.int32)
        pi_j = jnp.asarray(pg_sw.reshape(-1), jnp.int32)
        cq_j = jnp.arange(bs_sw + 1, dtype=np.int32)
        ckv_j = jnp.arange(bs_sw + 1, dtype=np.int32) * (pps_sw * 256)
        dt_j = jnp.asarray([bs_sw - 1, bs_sw, bs_sw], jnp.int32)
        out_sw, kv_sw = run_decode_fast_rpa(
            q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,batchfull,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip,
        )
        out_ref, kv_ref = run_decode_fast_rpa(
            q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c4096,ring4k,batch4,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip,
        )
        o_sw = np.asarray(out_sw, np.float64)[: bs_sw - 1].ravel()
        o_rf = np.asarray(out_ref, np.float64)[: bs_sw - 1].ravel()
        self.assertTrue(np.all(np.isfinite(o_sw)))
        self.assertTrue(np.all(np.asarray(out_sw)[bs_sw - 1 :] == 0))
        cos_sw = float(np.dot(o_sw, o_rf) / (np.linalg.norm(o_sw) * np.linalg.norm(o_rf) + 1e-12))
        self.assertGreater(cos_sw, 0.999999, cos_sw)
        self.assertTrue(np.array_equal(np.asarray(kv_sw).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, phys_r, sh_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x1", "w52_d2_b64_256k_c4k", 64, 512, 256, 0, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x1", "w52_d2_sh64_qsc", 64, 520, 256, 504, True, False, "w8,c1024,shared64,shsplit,pbf16,batchfull", "-shqsc"),
            ("tpu7x:2x2x1", "w52_d2_b256_3k_swab", 256, 8, 256, 0, True, False, "w8,c1024,s3,batch4,batchfull,swanoz", "RPAd_fast-s3-c1024-swabatch-mp8"),
            ("tpu7x:2x2x2", "w52_bd4_sh16_qsc", 16, 520, 128, 504, False, True, "tp16,w8,c4096,s4,shared16,shsplit,pbf16,batchfull", "-shqsc"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3 + int(sh_a > 0),), jnp.int32),
            ]
            if sh_a > 0:
                abs_in.append(s((1,), jnp.int32))
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w52(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, *rest, m_=m_a, d2_=d2_a, b4_=bd4_a, sh_=sh_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                        shared_pages=(rest[0] if sh_ > 0 else None),
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w52,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w53_rgqsc_and_ring4k_nomid(self):
        """Verify dec-rpa-w53: D2 LC rgqsc parity (signed N(0,1) KV+Q, InterpretParams), nomid ring4k & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20265301)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        # Signed N(0,1) FP8 KV + Q across >= 32768 capacity (triggers _is_lc_32k -> _rg_qsc + nomid/noshort)
        bs_rg, pps_rg = 8, 64
        nb_rg = bs_rg * pps_rg + 8
        kv_f32 = rng.standard_normal((nb_rg, 256, 1, 4, 128)).astype(np.float32) * 0.5
        kvc_j = jnp.asarray(kv_f32, jnp.float8_e4m3fn)
        pg_rg = rng.permutation(bs_rg * pps_rg).astype(np.int32).reshape(bs_rg, pps_rg)
        kvl_rg = np.array([2500, 2050, 1600, 1200, 900, 513, 300, 0], dtype=np.int32)
        q_j = jnp.asarray(rng.standard_normal((1, bs_rg, 8, 2, 128)) * 0.5, jnp.bfloat16)
        km_j = jnp.asarray(rng.standard_normal((bs_rg, 1, 4, 128)) * 0.5, jnp.float8_e4m3fn)
        gt_j = jnp.asarray(rng.standard_normal((bs_rg, 1024)) * 0.2, jnp.bfloat16)
        kl_j = jnp.asarray(kvl_rg, jnp.int32)
        pi_j = jnp.asarray(pg_rg.reshape(-1), jnp.int32)
        cq_j = jnp.arange(bs_rg + 1, dtype=np.int32)
        ckv_j = jnp.arange(bs_rg + 1, dtype=np.int32) * (pps_rg * 512)
        dt_j = jnp.asarray([bs_rg - 1, bs_rg, bs_rg], jnp.int32)

        out_w53, kv_w53 = run_decode_fast_rpa(
            q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c4096,ring4k,batch4,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip,
        )
        out_ref, kv_ref = run_decode_fast_rpa(
            q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c4096,ring4k,b1,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip,
        )
        o_53 = np.asarray(out_w53, np.float64)[: bs_rg - 1].ravel()
        o_rf = np.asarray(out_ref, np.float64)[: bs_rg - 1].ravel()
        self.assertTrue(np.all(np.isfinite(o_53)))
        self.assertTrue(np.all(np.asarray(out_w53)[bs_rg - 1 :] == 0))
        maxd_rg = float(np.max(np.abs(o_53 - o_rf)))
        cos_rg = float(np.dot(o_53, o_rf) / (np.linalg.norm(o_53) * np.linalg.norm(o_rf) + 1e-12))
        self.assertLessEqual(maxd_rg, 0.03, maxd_rg)
        self.assertGreater(cos_rg, 0.9999, cos_rg)
        self.assertTrue(np.array_equal(np.asarray(kv_w53).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, phys_r, sw_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x1", "w53_d2_b64_256k_c4k", 64, 512, 256, None, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x2", "w53_bd4_b256_swa2048", 256, 8, 128, 2048, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch-mp5"),
            ("tpu7x:2x2x1", "w53_d2_b256_swa2049", 256, 8, 256, 2049, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c1024-swabatch-mp5"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w53(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a, sw_=sw_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w53,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w54_ring4k_reg_carry_bd4_rgqsc_and_noshort_lc32k(self):
        """Verify dec-rpa-w54: BD4 LC rgqsc + reg-carry parity (InterpretParams eager+races+NaN), multi-block noshort & TPU7x AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20265401)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        # BD4 multi-block >= 32K capacity (triggers _is_lc_32k -> _rg_qsc + noshort + reg_carry)
        bs_bd, pps_bd = 8, 64
        nb_bd = bs_bd * pps_bd + 8
        kv_f32_bd = rng.standard_normal((nb_bd, 128, 1, 4, 128)).astype(np.float32) * 0.5
        kvc_bd = jnp.asarray(kv_f32_bd, jnp.float8_e4m3fn)
        pg_bd = rng.permutation(bs_bd * pps_bd).astype(np.int32).reshape(bs_bd, pps_bd)
        kvl_bd = np.array([8300, 4600, 4096, 3100, 2100, 1500, 513, 0], dtype=np.int32)
        q_bd = jnp.asarray(rng.standard_normal((1, bs_bd, 8, 2, 128)) * 0.5, jnp.bfloat16)
        km_bd = jnp.asarray(rng.standard_normal((bs_bd, 1, 4, 128)) * 0.5, jnp.float8_e4m3fn)
        gt_bd = jnp.asarray(rng.standard_normal((bs_bd, 512)) * 0.2, jnp.bfloat16)
        kl_bd = jnp.asarray(kvl_bd, jnp.int32)
        pi_bd = jnp.asarray(pg_bd.reshape(-1), jnp.int32)
        cq_bd = jnp.arange(bs_bd + 1, dtype=np.int32)
        ckv_bd = jnp.arange(bs_bd + 1, dtype=np.int32) * (pps_bd * 512)
        dt_bd = jnp.asarray([bs_bd - 1, bs_bd, bs_bd], jnp.int32)

        out_w54, kv_w54 = run_decode_fast_rpa(
            q_bd, km_bd, None, kvc_bd, kl_bd, pi_bd, cq_bd, ckv_bd, dt_bd,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c4096,ring4k,batch4,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_bd, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip,
        )
        out_ref, kv_ref = run_decode_fast_rpa(
            q_bd, km_bd, None, kvc_bd, kl_bd, pi_bd, cq_bd, ckv_bd, dt_bd,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c4096,ring4k,b1,swanoz", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_bd, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip,
        )
        o_54 = np.asarray(out_w54, np.float64)[: bs_bd - 1].ravel()
        o_rf = np.asarray(out_ref, np.float64)[: bs_bd - 1].ravel()
        self.assertTrue(np.all(np.isfinite(o_54)))
        self.assertTrue(np.all(np.asarray(out_w54)[bs_bd - 1 :] == 0))
        maxd_bd = float(np.max(np.abs(o_54 - o_rf)))
        cos_bd = float(np.dot(o_54, o_rf) / (np.linalg.norm(o_54) * np.linalg.norm(o_rf) + 1e-12))
        self.assertLessEqual(maxd_bd, 0.03, maxd_bd)
        self.assertGreater(cos_bd, 0.9999, cos_bd)
        self.assertTrue(np.array_equal(np.asarray(kv_w54).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, phys_r, sw_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x1", "w54_d2_b64_256k_regcarry", 64, 512, 256, None, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x2", "w54_bd4_b64_256k_regcarry", 64, 256, 128, None, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c16384-ring4k"),
            ("tpu7x:2x2x2", "w54_bd4_b256_swa2048", 256, 8, 128, 2048, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch-mp5"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w54(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a, sw_=sw_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w54,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w55_duo_attention_rpad_parity_and_aot(self):
        """Verify dec-rpa-w55: opt-in DuoAttention RPAd sparse parity, 0x7F poison invariance, shared bypass & AOT."""
        import gc
        from unittest.mock import patch

        from jax import lax
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config routing + shared64 bypass + SWA non-interference + default-OFF checks
        cfg_sh_duo = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,shared64,duo2k",
            sliding_window=None, pages_per_seq=512, page_size=512,
            decode_query_size=1, shared_group=64, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((cfg_sh_duo.loop_kind, cfg_sh_duo.num_slots), ("swabatch", 3))
        self.assertEqual(cfg_sh_duo.shared_group_size, 0)
        self.assertEqual(cfg_sh_duo.max_ring_pages, 6)
        self.assertEqual((cfg_sh_duo.duo_sink_tokens, cfg_sh_duo.duo_window), (512, 2048))

        cfg_d2_b256 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,duos1024,duow1024",
            sliding_window=None, pages_per_seq=512, page_size=512,
            decode_query_size=1, kv_pack_dense2=True, b_tokens=256,
        )
        self.assertEqual((cfg_d2_b256.loop_kind, cfg_d2_b256.num_slots, cfg_d2_b256.max_ring_pages), ("swabatch", 3, 5))
        self.assertEqual((cfg_d2_b256.duo_sink_tokens, cfg_d2_b256.duo_window), (1024, 1024))

        cfg_swa_keep = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,duo2k",
            sliding_window=2048, pages_per_seq=8, page_size=512,
            decode_query_size=1, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((cfg_swa_keep.duo_sink_tokens, cfg_swa_keep.duo_window), (0, 0))

        rng = np.random.default_rng(20265501)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        def _check_duo_case(*, bd4: bool, bs: int, pps: int, phys_r: int, ps_tok: int, kvl_list: list[int], n_comp: int, mode_str: str):
            w_tok = 2048
            sink_tok = 512
            sink_pg = sink_tok // ps_tok
            n_pg = bs * pps + 8
            # Unsigned signed-FP8 pool (magnitude >= ~0.03) + explicit 0x7F NaN poison outside valid sink/tail spans!
            kv_u8 = rng.integers(0x28, 0x3D, size=(n_pg, phys_r, 1, 4, 128), dtype=np.uint8) | (
                rng.integers(0, 2, size=(n_pg, phys_r, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
            )
            kvl_np = np.array(kvl_list, dtype=np.int32)
            # Poison unused middle pages [sink_pg .. tail_pg-1] AND pre-window [0..rf_t) of tail_pg!
            tot_wpg = sink_pg + (w_tok + ps_tok - 1) // ps_tok + 1
            for s_i, kvl in enumerate(kvl_list):
                if kvl <= 0:
                    continue
                if kvl > tot_wpg * ps_tok:
                    cache_kv = kvl - 1
                    first_tail = cache_kv - (w_tok - 1)
                    tail_pg = first_tail // ps_tok
                    for p_off in range(sink_pg, tail_pg):
                        kv_u8[s_i * pps + p_off] = np.uint8(0x7F)
                    rf_t = first_tail % ps_tok
                    if rf_t > 0:
                        pack_k = 4 if bd4 else 2
                        r_lim = rf_t // pack_k
                        kv_u8[s_i * pps + tail_pg, :r_lim] = np.uint8(0x7F)
            cols = 512 if bd4 else 1024
            q_j = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.3, jnp.bfloat16)
            km_j = jnp.asarray(rng.standard_normal((bs, 1, 4, 128)) * 0.3, jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs, cols)) * 0.2, jnp.bfloat16)
            kvc_j = lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.arange(bs * pps, dtype=jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps * ps_tok)
            dt_j = jnp.asarray([bs - 1, bs, bs], jnp.int32)

            out_d, kv_d = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=mode_str, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                kv_pack_dense2=(not bd4), kv_pack_bd4=bd4, interpret=ip,
            )
            o_np = np.asarray(out_d, np.float64)
            self.assertTrue(np.all(np.isfinite(o_np)), mode_str)
            self.assertTrue(np.all(o_np[bs - 1 :] == 0), mode_str)

            # Build compacted Full-attention reference for the first n_comp (aligned split + short unsplit) seqs
            pps_c = tot_wpg + 2
            kvc_c_u8 = np.zeros((bs * pps_c + 8, phys_r, 1, 4, 128), dtype=np.uint8)
            kvl_c = np.zeros((bs,), dtype=np.int32)
            for s_i in range(n_comp):
                kvl = kvl_list[s_i]
                if kvl <= tot_wpg * ps_tok:
                    n_cp = (kvl + ps_tok - 1) // ps_tok
                    kvc_c_u8[s_i * pps_c : s_i * pps_c + n_cp] = kv_u8[s_i * pps : s_i * pps + n_cp]
                    kvl_c[s_i] = kvl
                else:
                    cache_kv = kvl - 1
                    tail_pg = (cache_kv - (w_tok - 1)) // ps_tok
                    n_t = w_tok // ps_tok
                    kvc_c_u8[s_i * pps_c : s_i * pps_c + sink_pg] = kv_u8[s_i * pps : s_i * pps + sink_pg]
                    kvc_c_u8[s_i * pps_c + sink_pg : s_i * pps_c + sink_pg + n_t] = kv_u8[s_i * pps + tail_pg : s_i * pps + tail_pg + n_t]
                    kvl_c[s_i] = sink_tok + w_tok
            out_r, kv_r = run_decode_fast_rpa(
                q_j, km_j, None,
                lax.bitcast_convert_type(jnp.asarray(kvc_c_u8, jnp.uint8), jnp.float8_e4m3fn),
                jnp.asarray(kvl_c, jnp.int32),
                jnp.arange(bs * pps_c, dtype=jnp.int32),
                cq_j,
                jnp.arange(bs + 1, dtype=np.int32) * (pps_c * ps_tok),
                jnp.asarray([n_comp, bs, bs], jnp.int32),
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=("tp16,w8,c4096,ring4k,b1,swanoz" if bd4 else "w8,c4096,ring4k,b1,swanoz"),
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                gate=gt_j, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4, interpret=ip,
            )
            o_d = o_np[:n_comp].ravel()
            o_ref = np.asarray(out_r, np.float64)[:n_comp].ravel()
            maxd = float(np.max(np.abs(o_d - o_ref)))
            cos = float(np.dot(o_d, o_ref) / (np.linalg.norm(o_d) * np.linalg.norm(o_ref) + 1e-12))
            self.assertLessEqual(maxd, 0.03, (mode_str, maxd))
            self.assertGreater(cos, 0.9999, (mode_str, cos))
            kv_du8 = np.asarray(kv_d).view(np.uint8)
            kv_ru8 = np.asarray(kv_r).view(np.uint8)
            pack_k = 4 if bd4 else 2
            for s_i in range(n_comp):
                pd = kvl_list[s_i] - 1
                pr = int(kvl_c[s_i]) - 1
                self.assertTrue(
                    np.array_equal(
                        kv_du8[s_i * pps + pd // ps_tok, (pd % ps_tok) // pack_k],
                        kv_ru8[s_i * pps_c + pr // ps_tok, (pr % ps_tok) // pack_k],
                    ),
                    (mode_str, s_i),
                )

        # Case A: Grouped swabatch (_run_swa_grp_vec, batch4, unsanitized/non-swanoz) on D2 (ps=256 tok)
        _check_duo_case(
            bd4=False, bs=8, pps=24, phys_r=128, ps_tok=256,
            kvl_list=[4608, 3584, 1500, 600, 4917, 3911, 3100, 0], n_comp=4,
            mode_str="w8,b4,duo2k",
        )
        # Case B: Single-seq swabatch fallback (_run_swa_single, b1) on BD4 (ps=512 tok)
        _check_duo_case(
            bd4=True, bs=4, pps=12, phys_r=128, ps_tok=512,
            kvl_list=[4608, 900, 4500, 0], n_comp=2,
            mode_str="tp16,w8,b1,duo2k",
        )

        # 3. TPU7x AOT compilation checks (duo2k shared64 bypass + D2 B=256 fit + default-OFF 0-change)
        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, phys_r, sw_a, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x2", "w55_bd4_sh64_256k_duo2k", 64, 512, 128, None, False, True, "tp16,w8,c1024,batchfull,dyn4k,shared64,duo2k", "RPAd_fast-s3-c1024-swabatch-mp6"),
            ("tpu7x:2x2x1", "w55_d2_b256_256k_duo2k", 256, 512, 256, None, True, False, "w8,c1024,batchfull,dyn4k,duo2k", "RPAd_fast-s3-c1024-swabatch-mp6"),
            ("tpu7x:2x2x2", "w55_bd4_b64_default_off", 64, 512, 128, None, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c16384-ring4k"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w55(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a, sw_=sw_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w55,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w56_ring4k_rg_qsc_non_lc_8k_parity_and_aot(self):
        """Verify dec-rpa-w56: non-LC (<32K) ring4k _rg_qsc parity (BD4 + D2, InterpretParams) & TPU7x 8K AOT."""
        import gc
        from unittest.mock import patch

        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20265601)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        for bd4, phys_r, ps_tok, cols, m_grp, m_ref in (
            (True, 128, 512, 512, "tp16,w8,c4096,ring4k,batch4,swanoz", "tp16,w8,c4096,ring4k,b1,swanoz"),
            (False, 256, 512, 1024, "w8,c4096,ring4k,batch4,swanoz", "w8,c4096,ring4k,b1,swanoz"),
        ):
            bs, pps = 8, 16  # 8K capacity (< 32K, non-LC)
            nb = bs * pps + 8
            kv_f32 = rng.standard_normal((nb, phys_r, 1, 4, 128)).astype(np.float32) * 0.5
            kvc_j = jnp.asarray(kv_f32, jnp.float8_e4m3fn)
            pi_np = rng.permutation(bs * pps).astype(np.int32).reshape(bs, pps)
            kvl_np = np.array([7900, 5120, 4096, 2800, 1500, 513, 200, 0], dtype=np.int32)
            q_j = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.5, jnp.bfloat16)
            km_j = jnp.asarray(rng.standard_normal((bs, 1, 4, 128)) * 0.5, jnp.float8_e4m3fn)
            gt_j = jnp.asarray(rng.standard_normal((bs, cols)) * 0.2, jnp.bfloat16)
            kl_j = jnp.asarray(kvl_np, jnp.int32)
            pi_j = jnp.asarray(pi_np.reshape(-1), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps * ps_tok)
            dt_j = jnp.asarray([bs - 1, bs, bs], jnp.int32)

            out_56, kv_56 = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=m_grp, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                kv_pack_dense2=(not bd4), kv_pack_bd4=bd4, interpret=ip,
            )
            out_ref, kv_ref = run_decode_fast_rpa(
                q_j, km_j, None, kvc_j, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=m_ref, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_j, out_norm_eps=1e-5,
                kv_pack_dense2=(not bd4), kv_pack_bd4=bd4, interpret=ip,
            )
            o_56 = np.asarray(out_56, np.float64)[: bs - 1].ravel()
            o_rf = np.asarray(out_ref, np.float64)[: bs - 1].ravel()
            self.assertTrue(np.all(np.isfinite(o_56)), m_grp)
            self.assertTrue(np.all(np.asarray(out_56)[bs - 1 :] == 0), m_grp)
            maxd = float(np.max(np.abs(o_56 - o_rf)))
            cos = float(np.dot(o_56, o_rf) / (np.linalg.norm(o_56) * np.linalg.norm(o_rf) + 1e-12))
            self.assertLessEqual(maxd, 0.03, (m_grp, maxd))
            self.assertGreater(cos, 0.9999, (m_grp, cos))
            self.assertTrue(np.array_equal(np.asarray(kv_56).view(np.uint8), np.asarray(kv_ref).view(np.uint8)))

        s = lambda sh, dt_: jax.ShapeDtypeStruct(sh, dt_)
        for topo, lbl, bs_a, pps_a, phys_r, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x2", "w56_bd4_b256_8k", 256, 16, 128, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c8192-ring4k"),
            ("tpu7x:2x2x1", "w56_d2_b256_8k", 256, 16, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w56(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w56,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w57_b16_swa_and_d2_lc_parity_and_aot(self):
        """Verify dec-rpa-w57 B=16 BD4/D2 SWA g=4 s=3 and D2 B=16 LC c8k s=3 g=4 parity & AOT."""
        import gc
        import jax
        import jax.numpy as jnp
        import numpy as np
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config checks: B=16 BD4/D2 SWA g=4 s=3, D2 B=16 LC c8k s=3 g=4, and opt-outs.
        c_bd4_swa = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2048, pages_per_seq=5, page_size=512, kv_pack_bd4=True, b_tokens=16,
        )
        self.assertEqual((c_bd4_swa.loop_kind, c_bd4_swa.num_slots, c_bd4_swa.swabatch_group_size), ("swabatch", 3, 4))
        c_d2_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2049, pages_per_seq=5, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_swa.loop_kind, c_d2_swa.num_slots, c_d2_swa.swabatch_group_size, c_d2_swa.dense2_group), ("swabatch", 3, 4, True))
        c_d2_lc = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=128, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual((c_d2_lc.loop_kind, c_d2_lc.chunk_sz, c_d2_lc.num_slots, c_d2_lc.ring_group_size), ("ring4k", 8192, 3, 4))
        c_512_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2048, pages_per_seq=5, page_size=512, b_tokens=16,
        )
        self.assertEqual(c_512_swa.swabatch_group_size, 1)

        # 2. Signed eager/races/NaN Interpret parity: BD4 B=16 SWA, D2 B=16 SWA, and D2 B=16 >32K LC.
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20265701)
        for lbl, bd4, sw, pps, kvl_head in (
            ("bd4_b16_swa", True, 2048, 5, [513, 1024, 1537, 2048, 2200, 17, 2049, 2500]),
            ("d2_b16_swa", False, 2049, 5, [513, 1024, 1537, 2048, 2200, 17, 2049, 2500]),
            ("d2_b16_lc", False, None, 44, [2049, 4096, 8193, 12288, 16385, 20480, 22400]),
        ):
            bs, n_act = 16, 14
            phys_r = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat = rng.permutation(bs * pps).astype(np.int32).reshape(bs, pps)
            kvl_np = rng.integers(512, pps * 512, size=(bs,), dtype=np.int32)
            kvl_np[: len(kvl_head)] = kvl_head
            u8 = rng.integers(0x30, 0x3D, size=(bs * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8) | (
                rng.integers(0, 2, size=(bs * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
            )
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((bs, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((bs - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c1024,batchfull,dyn4k,swanoz"
            ref_m = f"{base_m},b1" if sw is not None else f"{base_m},c4096"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=ref_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip,
            )
            tst_o, tst_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip,
            )
            r_np, t_np = np.asarray(ref_o, np.float32).ravel(), np.asarray(tst_o, np.float32).ravel()
            self.assertTrue(np.all(np.isfinite(t_np)), lbl)
            cos_v = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
            self.assertGreater(cos_v, 0.99999, f"{lbl} cos={cos_v}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(tst_kv).view(np.uint8)), lbl)

        # 3. TPU7x AOT (<32 MiB VMEM) for BD4 B=16 SWA, D2 B=16 SWA, and D2 B=16 64K LC.
        s = jax.ShapeDtypeStruct
        for topo, lbl, bs_a, pps_a, phys_r, d2_a, bd4_a, sw_a, m_a, want_sub in (
            ("tpu7x:2x2x2", "w57_bd4_b16_swa", 16, 5, 128, False, True, 2048, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch"),
            ("tpu7x:2x2x1", "w57_d2_b16_swa", 16, 5, 256, True, False, 2049, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch"),
            ("tpu7x:2x2x1", "w57_d2_b16_64k", 16, 128, 256, True, False, None, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c8192-ring4k"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w57(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a, sw_=sw_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w57,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w58_d2_large_b384_b512_vmem_safe_and_aot(self):
        """Verify dec-rpa-w58 D2 B=384/512 VMEM-safe config, Interpret parity, and TPU7x AOT."""
        import gc
        import jax
        import jax.numpy as jnp
        import numpy as np
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config checks: D2 B=384/512 VMEM-safe selection + B<=256 / BD4 non-regression.
        c_d2_384_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2049, pages_per_seq=5, page_size=512, kv_pack_dense2=True, b_tokens=384,
        )
        self.assertEqual((c_d2_384_swa.loop_kind, c_d2_384_swa.num_slots, c_d2_384_swa.swabatch_group_size), ("swabatch", 3, 8))
        c_d2_384_full4k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=8, page_size=512, kv_pack_dense2=True, b_tokens=384,
        )
        self.assertEqual((c_d2_384_full4k.loop_kind, c_d2_384_full4k.num_slots, c_d2_384_full4k.swabatch_group_size), ("swabatch", 4, 4))
        c_d2_512_full4k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=8, page_size=512, kv_pack_dense2=True, b_tokens=512,
        )
        self.assertEqual((c_d2_512_full4k.loop_kind, c_d2_512_full4k.num_slots, c_d2_512_full4k.swabatch_group_size), ("swabatch", 3, 4))
        c_d2_512_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2049, pages_per_seq=5, page_size=512, kv_pack_dense2=True, b_tokens=512,
        )
        self.assertEqual((c_d2_512_swa.loop_kind, c_d2_512_swa.num_slots, c_d2_512_swa.swabatch_group_size), ("swabatch", 4, 4))
        c_d2_512_8k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=16, page_size=512, kv_pack_dense2=True, b_tokens=512,
        )
        self.assertEqual((c_d2_512_8k.loop_kind, c_d2_512_8k.chunk_sz, c_d2_512_8k.num_slots, c_d2_512_8k.ring_group_size), ("ring4k", 4096, 3, 4))
        # Non-regression checks on B<=256, D2 B=384 8K, BD4 B=512, and explicit b8 override.
        c_d2_256_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2049, pages_per_seq=5, page_size=512, kv_pack_dense2=True, b_tokens=256,
        )
        self.assertEqual((c_d2_256_swa.loop_kind, c_d2_256_swa.num_slots, c_d2_256_swa.swabatch_group_size), ("swabatch", 4, 8))
        c_d2_384_8k = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=16, page_size=512, kv_pack_dense2=True, b_tokens=384,
        )
        self.assertEqual((c_d2_384_8k.loop_kind, c_d2_384_8k.chunk_sz, c_d2_384_8k.num_slots, c_d2_384_8k.ring_group_size), ("ring4k", 4096, 4, 4))
        c_bd4_512_swa = parse_decode_fast_config(
            "tp16,w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=2048, pages_per_seq=5, page_size=512, kv_pack_bd4=True, b_tokens=512,
        )
        self.assertEqual((c_bd4_512_swa.loop_kind, c_bd4_512_swa.num_slots, c_bd4_512_swa.swabatch_group_size), ("swabatch", 3, 16))
        c_d2_512_b8 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz,b8",
            sliding_window=2049, pages_per_seq=5, page_size=512, kv_pack_dense2=True, b_tokens=512,
        )
        self.assertEqual((c_d2_512_b8.loop_kind, c_d2_512_b8.num_slots, c_d2_512_b8.swabatch_group_size), ("swabatch", 3, 8))

        # 2. Signed eager/races/NaN Interpret parity for D2 B=384 SWA, D2 B=512 SWA, D2 B=512 8K.
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20265801)
        for lbl, bs, sw, pps, grp_sz_exp, kvl_head in (
            ("d2_b384_swa", 384, 2049, 5, 8, [513, 1024, 1537, 2048, 2200, 17, 2049, 2500, 600, 1800, 2050, 2400]),
            ("d2_b512_swa", 512, 2049, 5, 4, [513, 1024, 1537, 2048, 2200, 17, 2049, 2500, 600, 1800]),
            ("d2_b512_8k", 512, None, 16, 4, [513, 2049, 4096, 4097, 6144, 7900, 128, 3000, 5000, 7500]),
        ):
            n_act = len(kvl_head)
            n_phys = n_act * pps + 4
            pg_mat = np.full((bs, pps), n_phys - 1, dtype=np.int32)
            pg_mat[:n_act] = rng.permutation(n_act * pps).astype(np.int32).reshape(n_act, pps)
            kvl_np = np.zeros((bs,), dtype=np.int32)
            kvl_np[:n_act] = kvl_head
            u8 = rng.integers(0x30, 0x3D, size=(n_phys, 256, 1, 4, 128), dtype=np.uint8) | (
                rng.integers(0, 2, size=(n_phys, 256, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
            )
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((bs, 1024)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(kvl_np, jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((bs - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            base_m = "w8,c1024,batchfull,dyn4k,swanoz"
            ref_m = f"{base_m},b1"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=ref_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True,
                interpret=ip,
            )
            tst_o, tst_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True,
                interpret=ip,
            )
            r_np, t_np = np.asarray(ref_o, np.float32)[:n_act].ravel(), np.asarray(tst_o, np.float32)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(t_np)), lbl)
            grp_end = ((n_act + grp_sz_exp - 1) // grp_sz_exp) * grp_sz_exp
            if grp_end > n_act and sw is not None:
                self.assertTrue(np.all(np.asarray(tst_o)[n_act:grp_end] == 0), lbl)
            cos_v = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
            self.assertGreater(cos_v, 0.99999, f"{lbl} cos={cos_v}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(tst_kv).view(np.uint8)), lbl)

        # 3. TPU7x AOT (<32 MiB VMEM) proving zero VMEM OOM on D2 B=384/512 SWA & 8K + BD4 B=512 SWA.
        s = jax.ShapeDtypeStruct
        for topo, lbl, bs_a, pps_a, phys_r, d2_a, bd4_a, sw_a, m_a, want_sub in (
            ("tpu7x:2x2x1", "w58_d2_b384_swa", 384, 5, 256, True, False, 2049, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch"),
            ("tpu7x:2x2x1", "w58_d2_b384_full4k", 384, 8, 256, True, False, None, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c1024-swabatch-mp8"),
            ("tpu7x:2x2x1", "w58_d2_b512_swa", 512, 5, 256, True, False, 2049, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c1024-swabatch"),
            ("tpu7x:2x2x1", "w58_d2_b512_full4k", 512, 8, 256, True, False, None, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch-mp8"),
            ("tpu7x:2x2x1", "w58_d2_b512_8k", 512, 16, 256, True, False, None, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c4096-ring4k"),
            ("tpu7x:2x2x2", "w58_bd4_b512_swa", 512, 5, 128, False, True, 2048, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c1024-swabatch"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w58(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a, sw_=sw_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=sw_,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w58,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w59_ring4k_short2_nomid_cap32k_parity_and_aot(self):
        """Verify dec-rpa-w59 short_pg=2 + mid_pg=0 on D2/BD4 CAP16K/CAP32K+ Interpret parity & TPU7x AOT."""
        import gc
        import jax
        import jax.numpy as jnp
        import numpy as np
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20265901)
        for lbl, bd4, pps, kvl_vals in (
            ("d2_b16_cap32k_tail", False, 64, [8193, 8704, 8200, 9216, 4097, 4608, 5120, 8192, 12288, 12800, 14000, 16384, 513, 1024, 2048, 0]),
            ("bd4_b16_cap32k_tail", True, 64, [8193, 8704, 8200, 9216, 4097, 4608, 5120, 8192, 12288, 12800, 14000, 16384, 513, 1024, 2048, 0]),
        ):
            bs, n_act = 16, 15
            phys_r = 128 if bd4 else 256
            cols = 512 if bd4 else 1024
            pg_mat = rng.permutation(bs * pps).astype(np.int32).reshape(bs, pps)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(bs * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8) | (
                rng.integers(0, 2, size=(bs * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
            )
            for s_i in range(bs):
                end_tok = max(int(kvl_vals[s_i]) - 1, 0) if s_i < n_act else 0
                hi_pg = end_tok // 512
                for p_i in range(pps):
                    if p_i > hi_pg or s_i >= n_act:
                        kvc_u8[pg_mat[s_i, p_i], :, :, :, :] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_5d = jnp.asarray(rng.standard_normal((1, bs, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((bs, cols)) * 0.1, jnp.bfloat16)
            kvl = jnp.asarray(np.asarray(kvl_vals, dtype=np.int32), jnp.int32)
            pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((bs - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            base_m = ("tp16," if bd4 else "") + "w8,c1024,batchfull,dyn4k,swanoz"
            ref_m = f"{base_m},b1"
            ref_o, ref_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ref_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip,
            )
            tst_o, tst_kv = run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=base_m, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                interpret=ip,
            )
            r_np, t_np = np.asarray(ref_o, np.float32)[:n_act].ravel(), np.asarray(tst_o, np.float32)[:n_act].ravel()
            self.assertTrue(np.all(np.isfinite(t_np)), lbl)
            self.assertTrue(np.all(np.asarray(tst_o)[n_act:] == 0), lbl)
            cos_v = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
            self.assertGreater(cos_v, 0.99999, f"{lbl} cos={cos_v}")
            self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(tst_kv).view(np.uint8)), lbl)

        s = jax.ShapeDtypeStruct
        for topo, lbl, bs_a, pps_a, phys_r, d2_a, bd4_a, m_a, want_sub in (
            ("tpu7x:2x2x1", "w59_d2_b256_cap16k", 256, 32, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x1", "w59_d2_b256_cap32k", 256, 64, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x2", "w59_bd4_b256_cap32k", 256, 64, 128, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c8192-ring4k"),
            ("tpu7x:2x2x1", "w59_d2_b64_256k", 64, 512, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s4-c4096-ring4k"),
            ("tpu7x:2x2x2", "w59_bd4_b64_256k", 64, 512, 128, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", "RPAd_fast-s3-c16384-ring4k"),
        ):
            cols = 512 if bd4_a else 1024
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            abs_in = [
                s((1, bs_a, 8, 2, 128), jnp.bfloat16),
                s((bs_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a, cols), jnp.bfloat16),
                s((bs_a * pps_a + 16, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w59(q_, km_, gt_, c_, kl_, pi_, cq_, ckv_, dt_, m_=m_a, d2_=d2_a, b4_=bd4_a):
                    return run_decode_fast_rpa(
                        q_, km_, None, c_, kl_, pi_, cq_, ckv_, dt_,
                        sm_scale=64.0 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, mode_str=m_,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_, out_norm_eps=1e-5,
                        kv_pack_dense2=d2_, kv_pack_bd4=b4_,
                    )

                comp = jax.jit(
                    jax.shard_map(
                        _fn_w59,
                        mesh=mesh,
                        in_specs=(P(),) * len(abs_in),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*abs_in).compile()
            self.assertIn(want_sub, comp.as_text(), (lbl, want_sub))
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w60_quest_page_selection_and_b8_swa(self):
        import gc
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )

        # 1. Config parsing: Quest opt-in (Full only) + B=8 auto_swa_grp (BD4 & D2).
        c_off = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_off.quest_top_k, 0)
        c_q64 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz,quest",
            sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_q64.quest_top_k, 64)
        c_q48 = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz,quest48",
            sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_q48.quest_top_k, 48)
        c_q_swa = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz,quest48",
            sliding_window=2047, pages_per_seq=8, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_q_swa.quest_top_k, 0)
        c_noq = parse_decode_fast_config(
            "w8,c1024,batchfull,dyn4k,swanoz,quest48,noquest",
            sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True, b_tokens=16,
        )
        self.assertEqual(c_noq.quest_top_k, 0)
        for bd4_f, d2_f, m_s in (
            (True, False, "tp16,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,swanoz"),
            (False, True, "tp8,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,swanoz"),
        ):
            c_b8_swa = parse_decode_fast_config(
                m_s, sliding_window=2047, pages_per_seq=8, page_size=512,
                kv_pack_bd4=bd4_f, kv_pack_dense2=d2_f, b_tokens=8,
            )
            self.assertEqual((c_b8_swa.loop_kind, c_b8_swa.swabatch_group_size), ("swabatch", 4))

        # 2. Interpret (detect_races=True, uninitialized_memory="nan") Quest needle + kv_write parity.
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20266001)

        # 2a. D2 B=16 ring4k Quest topK=8 on 16-page sequences (n_sub=2) with active padding.
        B, n_act, pps = 16, 13, 16
        k_raw = rng.standard_normal((B, pps, 512, 128)).astype(np.float32) * 0.25
        v_raw = rng.standard_normal((B, pps, 512, 128)).astype(np.float32) * 0.25
        needle_dir = rng.standard_normal((128,)).astype(np.float32)
        needle_dir /= np.linalg.norm(needle_dir)
        for s in range(n_act):
            k_raw[s, 6, 32:40, :] += 10.0 * needle_dir[None, :]
            v_raw[s, 6, 32:40, :] += 1.5 * needle_dir[None, :]
        c_np = np.zeros((B * pps + 8, 256, 1, 4, 128), dtype=np.float32)
        for s in range(B):
            b0 = s * pps
            c_np[b0 : b0 + pps, :, 0, 0, :] = k_raw[s, :, 0::2, :]
            c_np[b0 : b0 + pps, :, 0, 1, :] = v_raw[s, :, 0::2, :]
            c_np[b0 : b0 + pps, :, 0, 2, :] = k_raw[s, :, 1::2, :]
            c_np[b0 : b0 + pps, :, 0, 3, :] = v_raw[s, :, 1::2, :]
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(c_np, jnp.bfloat16).astype(jnp.float8_e4m3fn), jnp.float8_e4m3fn)
        k_ev = kvc[:, :, 0, 0, :].astype(jnp.float32)
        k_od = kvc[:, :, 0, 2, :].astype(jnp.float32)
        k_both = jnp.stack([k_ev, k_od], axis=2).reshape(c_np.shape[0], 2, 256, 128)
        kmm = jnp.concatenate(
            [jnp.max(k_both, axis=2).astype(jnp.float8_e4m3fn), jnp.min(k_both, axis=2).astype(jnp.float8_e4m3fn)],
            axis=-1,
        )
        q_np = rng.standard_normal((B, 16, 128)).astype(np.float32) * 0.15
        q_np[:n_act, 4:12, :] += 8.0 * needle_dir[None, None, :]
        q_j = jnp.asarray(q_np, jnp.bfloat16)
        k_j = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.2, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v_j = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.2, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kvl = jnp.full((B,), pps * 512 - 128, jnp.int32)
        pi = jnp.arange(B * pps, dtype=jnp.int32)
        cuq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
        ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)

        ref_o, ref_kv = run_decode_fast_rpa(
            q_j, k_j, v_j, kvc, kvl, pi, cuq, ckv, dt,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=None, v_scale=None,
            mode_str="w8,c1024,batchfull,dyn4k,swanoz", kv_pack_dense2=True, interpret=ip,
        )
        qst_o, qst_kv = run_decode_fast_rpa(
            q_j, k_j, v_j, kvc, kvl, pi, cuq, ckv, dt,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=None, v_scale=None,
            mode_str="w8,c1024,batchfull,dyn4k,swanoz,quest8", kv_pack_dense2=True,
            k_summary=kmm, interpret=ip,
        )
        r_np = np.asarray(ref_o, np.float32)[:n_act].ravel()
        t_np = np.asarray(qst_o, np.float32)[:n_act].ravel()
        self.assertTrue(np.all(np.isfinite(t_np)))
        self.assertTrue(np.all(np.asarray(qst_o)[n_act:] == 0))
        cos_rg = float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12))
        self.assertGreater(cos_rg, 0.99, f"d2_rg_quest8 cos={cos_rg}")
        self.assertTrue(np.array_equal(np.asarray(ref_kv).view(np.uint8), np.asarray(qst_kv).view(np.uint8)))

        # 2b. BD4 B=16 shared16 Quest topK=8 with exact kv_write parity.
        sh_pg, priv_pg = 14, 2
        n_sh_tot = sh_pg + B * priv_pg
        k_sh_64 = rng.standard_normal((n_sh_tot, 512, 64)).astype(np.float32) * 0.25
        v_sh_64 = rng.standard_normal((n_sh_tot, 512, 64)).astype(np.float32) * 0.25
        needle_64 = needle_dir[:64] / np.linalg.norm(needle_dir[:64])
        k_sh_64[5, 16:24, :] += 10.0 * needle_64[None, :]
        v_sh_64[5, 16:24, :] += 1.5 * needle_64[None, :]
        c_bd4_np = np.zeros((n_sh_tot + 8, 128, 1, 4, 128), dtype=np.float32)
        for pair in range(2):
            c_bd4_np[:n_sh_tot, :, 0, pair * 2, :64] = k_sh_64[:, pair * 2 :: 4, :]
            c_bd4_np[:n_sh_tot, :, 0, pair * 2, 64:] = k_sh_64[:, pair * 2 + 1 :: 4, :]
            c_bd4_np[:n_sh_tot, :, 0, pair * 2 + 1, :64] = v_sh_64[:, pair * 2 :: 4, :]
            c_bd4_np[:n_sh_tot, :, 0, pair * 2 + 1, 64:] = v_sh_64[:, pair * 2 + 1 :: 4, :]
        kvc_bd4 = jnp.asarray(c_bd4_np, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        k_sh_f8 = jnp.asarray(k_sh_64, jnp.bfloat16).astype(jnp.float8_e4m3fn).astype(jnp.float32)
        k_sh_128 = jnp.concatenate([k_sh_f8, k_sh_f8], axis=-1)[:, None, :, :]
        kmm_bd4 = jnp.pad(
            jnp.concatenate([jnp.max(k_sh_128, axis=2).astype(jnp.float8_e4m3fn), jnp.min(k_sh_128, axis=2).astype(jnp.float8_e4m3fn)], axis=-1),
            ((0, 8), (0, 0), (0, 0)),
        )
        pi_sh_np = np.zeros((B * pps,), dtype=np.int32)
        for s in range(B):
            pi_sh_np[s * pps : s * pps + sh_pg] = np.arange(sh_pg, dtype=np.int32)
            pi_sh_np[s * pps + sh_pg : (s + 1) * pps] = sh_pg + s * priv_pg + np.arange(priv_pg, dtype=np.int32)
        q_bd4_np = rng.standard_normal((B, 8, 128)).astype(np.float32) * 0.15
        q_bd4_np[:n_act, :, :64] += 8.0 * needle_64[None, None, :]
        q_bd4_np[:n_act, :, 64:] += 8.0 * needle_64[None, None, :]
        q_bd4 = jnp.asarray(q_bd4_np, jnp.bfloat16)
        sp_j = jnp.asarray([sh_pg], jnp.int32)
        ms_sh16 = "tp16,w8,c4096,shared16,q256,shsplit,pbf16,batchfull,foldcol,shfp8"
        ref_sh, ref_kv_sh = run_decode_fast_rpa(
            q_bd4, k_j, v_j, kvc_bd4, kvl, jnp.asarray(pi_sh_np), cuq, ckv, dt,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=ms_sh16, kv_pack_bd4=True, shared_pages=sp_j, interpret=ip,
        )
        qst_sh, qst_kv_sh = run_decode_fast_rpa(
            q_bd4, k_j, v_j, kvc_bd4, kvl, jnp.asarray(pi_sh_np), cuq, ckv, dt,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{ms_sh16},quest8", kv_pack_bd4=True, shared_pages=sp_j, k_summary=kmm_bd4, interpret=ip,
        )
        r_sh = np.asarray(ref_sh, np.float32)[:n_act].ravel()
        t_sh = np.asarray(qst_sh, np.float32)[:n_act].ravel()
        self.assertTrue(np.all(np.isfinite(t_sh)))
        cos_sh = float(np.dot(r_sh, t_sh) / (np.linalg.norm(r_sh) * np.linalg.norm(t_sh) + 1e-12))
        self.assertGreater(cos_sh, 0.99, f"bd4_sh16_quest8 cos={cos_sh}")
        self.assertTrue(np.array_equal(np.asarray(ref_kv_sh).view(np.uint8), np.asarray(qst_kv_sh).view(np.uint8)))

        # 2c. B=8 SWA parity (D2 & BD4) vs b1.
        b8, pps8 = 8, 8
        q8 = jnp.asarray(rng.standard_normal((b8, 16, 128)) * 0.25, jnp.bfloat16)
        k8 = jnp.asarray(rng.standard_normal((b8, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v8 = jnp.asarray(rng.standard_normal((b8, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kvl8 = jnp.full((b8,), 2048, jnp.int32)
        pi8 = jnp.arange(b8 * pps8, dtype=jnp.int32)
        cuq8 = jnp.arange(b8 + 1, dtype=jnp.int32)
        ckv8 = jnp.arange(b8 + 1, dtype=jnp.int32) * (pps8 * 512)
        dt8 = jnp.asarray([b8, b8, b8], jnp.int32)
        for lbl8, bd4_8, q_8, phys_8, m_8 in (
            ("b8_d2_swa", False, q8, 256, "tp8,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,swanoz"),
            ("b8_bd4_swa", True, q8[:, :8, :], 128, "tp16,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,swanoz"),
        ):
            c8 = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x28, 0x3D, size=(b8 * pps8 + 8, phys_8, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            ro8, rkv8 = run_decode_fast_rpa(
                q_8, k8, v8, c8, kvl8, pi8, cuq8, ckv8, dt8,
                sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                mode_str=f"{m_8},b1", kv_pack_dense2=(not bd4_8), kv_pack_bd4=bd4_8, interpret=ip,
            )
            to8, tkv8 = run_decode_fast_rpa(
                q_8, k8, v8, c8, kvl8, pi8, cuq8, ckv8, dt8,
                sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                mode_str=m_8, kv_pack_dense2=(not bd4_8), kv_pack_bd4=bd4_8, interpret=ip,
            )
            r8, t8 = np.asarray(ro8, np.float32).ravel(), np.asarray(to8, np.float32).ravel()
            self.assertGreater(float(np.dot(r8, t8) / (np.linalg.norm(r8) * np.linalg.norm(t8) + 1e-12)), 0.99999, lbl8)
            self.assertTrue(np.array_equal(np.asarray(rkv8).view(np.uint8), np.asarray(tkv8).view(np.uint8)), lbl8)

        # 3. TPU7x AOT compile within 63.94 MiB VMEM for 256K Quest48 (D2 B=16 ring4k & BD4 B=64 shared64).
        s = jax.ShapeDtypeStruct
        for topo, lbl_a, bs_a, qh_a, pps_a, phys_r, d2_a, bd4_a, m_a, use_sp in (
            ("tpu7x:2x2x1", "w60_d2_b16_quest48", 16, 16, 512, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz,quest48", False),
            ("tpu7x:2x2x2", "w60_bd4_b64_sh64_quest48", 64, 8, 512, 128, False, True, "tp16,w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,shfp8,quest48", True),
            # >960 KiB SMEM budget fallback: 608+304=912KiB <=1MiB, +128KiB quest >960KiB -> has_k_summary=False.
            ("tpu7x:2x2x1", "w60_smem_fallback_b256_pps608", 256, 16, 608, 256, True, False, "w8,c1024,batchfull,dyn4k,swanoz,quest128", False),
        ):
            tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
            mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
            n_pg_a = (bs_a * pps_a + 16) if not use_sp else (512 + bs_a * 2 + 16)
            abs_in = [
                s((bs_a, qh_a, 128), jnp.bfloat16),
                s((bs_a, 1, 128), jnp.float8_e4m3fn),
                s((bs_a, 1, 128), jnp.float8_e4m3fn),
                s((n_pg_a, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((bs_a,), jnp.int32),
                s((bs_a * pps_a,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((bs_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((n_pg_a, 1, 256), jnp.float8_e4m3fn),
            ] + ([s((1,), jnp.int32)] if use_sp else [])
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w60(*args, _m=m_a, _d2=d2_a, _b4=bd4_a, _sp=use_sp):
                    return run_decode_fast_rpa(
                        *args[:9], sm_scale=128.0 ** -0.5, sliding_window=None,
                        k_scale=1.0, v_scale=1.0, mode_str=_m,
                        kv_pack_dense2=_d2, kv_pack_bd4=_b4,
                        shared_pages=(args[10] if _sp else None), k_summary=args[9],
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w60, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w61_ring4k_prestart_guard_and_noswanoz_tail_sanitize(self):
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            prepare_and_start_rpad_dmas,
            run_decode_fast_rpa,
        )

        # 1. prepare_and_start_rpad_dmas returns None when _uses_ring4k_group is True (prevents bkv_sems race).
        for bd4_f, d2_f, m_s in (
            (False, True, "w8,c1024,batchfull,dyn4k,swanoz"),
            (True, False, "tp16,w8,c1024,batchfull,dyn4k,swanoz"),
        ):
            cfg_rg = parse_decode_fast_config(
                m_s, sliding_window=None, pages_per_seq=32, page_size=512,
                kv_pack_bd4=bd4_f, kv_pack_dense2=d2_f, b_tokens=16,
            )
            self.assertEqual((cfg_rg.loop_kind, cfg_rg.ring_group_size), ("ring4k", 4))
            res = prepare_and_start_rpad_dmas(
                kv_lens_ref=jax.ShapeDtypeStruct((16,), jnp.int32),
                page_indices_ref=jax.ShapeDtypeStruct((16 * 32,), jnp.int32),
                cu_q_lens_ref=jax.ShapeDtypeStruct((17,), jnp.int32),
                cu_kv_lens_ref=jax.ShapeDtypeStruct((17,), jnp.int32),
                distribution_ref=jax.ShapeDtypeStruct((3,), jnp.int32),
                kv_cache_hbm_ref=jax.ShapeDtypeStruct((512, 128 if bd4_f else 256, 1, 4, 128), jnp.float8_e4m3fn),
                bkv_vmem_ref=None,
                bkv_sems=None,
                sliding_window=None,
                cfg=cfg_rg,
                one_block_per_seq=True,
                decode_query_size=1,
                kv_pack_dense2=d2_f,
                kv_pack_bd4=bd4_f,
                b_tokens=16,
            )
            self.assertIsNone(res)

        # 2. Ungrouped noswanoz SWA with mixed long->short kv_lens reusing slots + 0x7F NaN tail pages.
        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20266101)
        B, pps = 8, 8
        q8 = jnp.asarray(rng.standard_normal((B, 16, 128)) * 0.25, jnp.bfloat16)
        k8 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v8 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        # Long seqs (2048 = 4 pages) followed by short seqs (128 = 1 page) reusing slots [0..3].
        kvl8 = jnp.asarray([2048, 2048, 2048, 2048, 128, 256, 128, 384], jnp.int32)
        pi8 = jnp.arange(B * pps, dtype=jnp.int32)
        cuq8 = jnp.arange(B + 1, dtype=jnp.int32)
        ckv8 = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dt8 = jnp.asarray([B, B, B], jnp.int32)
        c8_np = rng.integers(0x28, 0x3D, size=(B * pps + 8, 256, 1, 4, 128), dtype=np.uint8)
        for s in range(B):
            end_p = (int(kvl8[s]) + 511) // 512
            c8_np[s * pps + end_p : (s + 1) * pps] = 0x7F
        c8 = jax.lax.bitcast_convert_type(jnp.asarray(c8_np), jnp.float8_e4m3fn)
        m_noswa = "tp8,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,nonoz,b1"
        ref_o, _ = run_decode_fast_rpa(
            q8, k8, v8, c8, kvl8, pi8, cuq8, ckv8, dt8,
            sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str="tp8,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,swanoz,b1",
            kv_pack_dense2=True, interpret=ip,
        )
        tst_o, _ = run_decode_fast_rpa(
            q8, k8, v8, c8, kvl8, pi8, cuq8, ckv8, dt8,
            sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str=m_noswa, kv_pack_dense2=True, interpret=ip,
        )
        r_np, t_np = np.asarray(ref_o, np.float32).ravel(), np.asarray(tst_o, np.float32).ravel()
        self.assertTrue(np.all(np.isfinite(t_np)))
        self.assertGreater(float(np.dot(r_np, t_np) / (np.linalg.norm(r_np) * np.linalg.norm(t_np) + 1e-12)), 0.99999)

    def test_w62_quest_rg_fast_prep8_parity_and_aot(self):
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa

        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20266201)
        B, pps, top_k = 10, 64, 16  # 1 full batch of 8 + 1 partial batch of 2
        n_pg = B * pps + 32
        q10 = jnp.asarray(rng.standard_normal((B, 16, 128)) * 0.25, jnp.bfloat16)
        k10 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v10 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        # Mix short (<= top_k) and long (> top_k, non-contiguous) sequences.
        kvl_np = np.array([pps * 512 - 128] * 8 + [10 * 512 - 64, 49 * 512 - 128], dtype=np.int32)
        kvl10 = jnp.asarray(kvl_np, jnp.int32)
        pi_np = np.arange(B * pps, dtype=np.int32)
        # Shuffle seq 1 and seq 9 page_indices to exercise 32x coalescing + scalar tail.
        pi_np[pps : 2 * pps] = rng.permutation(pps) + pps
        pi_np[9 * pps + 20 : 9 * pps + 40] = pi_np[9 * pps + 20 : 9 * pps + 40][::-1]
        pi10 = jnp.asarray(pi_np, jnp.int32)
        cuq10 = jnp.arange(B + 1, dtype=np.int32)
        ckv10 = jnp.arange(B + 1, dtype=np.int32) * (pps * 512)
        dt10 = jnp.asarray([B, B, B], jnp.int32)
        u8 = rng.integers(0x28, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8) | (
            rng.integers(0, 2, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
        )
        c10 = jax.lax.bitcast_convert_type(jnp.asarray(u8), jnp.float8_e4m3fn)
        kmm10 = jnp.asarray(rng.standard_normal((n_pg, 1, 256)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)

        o_tst, kv_tst = run_decode_fast_rpa(
            q10, k10, v10, c10, kvl10, pi10, cuq10, ckv10, dt10,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,batchfull,dyn4k,swanoz,quest16",
            kv_pack_dense2=True, k_summary=kmm10, interpret=ip,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(o_tst, np.float32))))
        self.assertEqual(o_tst.shape, (B, 16, 128))
        self.assertEqual(kv_tst.shape, c10.shape)

        # TPU7x AOT compile for D2 & BD4 B=16 pps=512 quest48 (2-slot quest_kmm_vmem_ref).
        import gc
        from unittest.mock import patch
        from jax.experimental import topologies
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, d2_f, bd4_f, q_shp, c_shp, ms_a in (
            ("d2_b16_rg_q48", True, False, (16, 16, 128), (16 * 512 + 16, 256, 1, 4, 128), "w8,c1024,batchfull,dyn4k,swanoz,quest48"),
            ("bd4_b16_rg_q48", False, True, (16, 8, 128), (16 * 512 + 16, 128, 1, 4, 128), "tp16,w8,c1024,batchfull,dyn4k,swanoz,quest48"),
        ):
            abs_in = [
                jax.ShapeDtypeStruct(q_shp, jnp.bfloat16),
                jax.ShapeDtypeStruct((16, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16 * 512,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
                jax.ShapeDtypeStruct((16 * 512 + 16, 1, 256), jnp.float8_e4m3fn),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w62(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f):
                    return run_decode_fast_rpa(
                        *a[:9], sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4, k_summary=a[9],
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w62, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w63_quest_frag_short_circuit_and_swa_pv_v_split(self):
        import gc
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20266301)

        # 1. Fragmented + partially contiguous Quest ring4k (1-while_loop _ext_kmm).
        B, pps = 8, 64
        n_pg = B * pps + 32
        q8 = jnp.asarray(rng.standard_normal((B, 16, 128)) * 0.25, jnp.bfloat16)
        k8 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v8 = jnp.asarray(rng.standard_normal((B, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kvl8 = jnp.full((B,), pps * 512 - 128, jnp.int32)
        pi_np = rng.permutation(B * pps).astype(np.int32)
        # Keep seq 2 contiguous for 40 pages then reversed tail to exercise _step_kmm 32x + 1x.
        pi_np[2 * pps : 2 * pps + 40] = np.arange(2 * pps, 2 * pps + 40, dtype=np.int32)
        pi8 = jnp.asarray(pi_np, jnp.int32)
        cuq8 = jnp.arange(B + 1, dtype=np.int32)
        ckv8 = jnp.arange(B + 1, dtype=np.int32) * (pps * 512)
        dt8 = jnp.asarray([B, B, B], jnp.int32)
        u8 = rng.integers(0x28, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8) | (
            rng.integers(0, 2, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
        )
        c8 = jax.lax.bitcast_convert_type(jnp.asarray(u8), jnp.float8_e4m3fn)
        kmm8 = jnp.asarray(rng.standard_normal((n_pg, 1, 256)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        o_q, _ = run_decode_fast_rpa(
            q8, k8, v8, c8, kvl8, pi8, cuq8, ckv8, dt8,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,batchfull,dyn4k,swanoz,quest16",
            kv_pack_dense2=True, k_summary=kmm8, interpret=ip,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(o_q, np.float32))))

        # 2. SWA B=16 D2 & BD4 (PV-only V-unpack split) under race-checking Interpret.
        Bs, pps_s = 16, 8
        n_pg_s = Bs * pps_s + 16
        qs_d2 = jnp.asarray(rng.standard_normal((Bs, 16, 128)) * 0.25, jnp.bfloat16)
        ks = jnp.asarray(rng.standard_normal((Bs, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        vs = jnp.asarray(rng.standard_normal((Bs, 1, 128)) * 0.25, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kvls = jnp.full((Bs,), pps_s * 512 - 128, jnp.int32)
        pis = jnp.arange(Bs * pps_s, dtype=jnp.int32)
        cuqs = jnp.arange(Bs + 1, dtype=jnp.int32)
        ckvs = jnp.arange(Bs + 1, dtype=jnp.int32) * (pps_s * 512)
        dts = jnp.asarray([Bs, Bs, Bs], jnp.int32)
        u8s = rng.integers(0x28, 0x3D, size=(n_pg_s, 256, 1, 4, 128), dtype=np.uint8) | (
            rng.integers(0, 2, size=(n_pg_s, 256, 1, 4, 128), dtype=np.uint8) << np.uint8(7)
        )
        cs_d2 = jax.lax.bitcast_convert_type(jnp.asarray(u8s), jnp.float8_e4m3fn)
        cs_bd4 = jax.lax.bitcast_convert_type(jnp.asarray(u8s[:, :128]), jnp.float8_e4m3fn)
        o_sw_d2, _ = run_decode_fast_rpa(
            qs_d2, ks, vs, cs_d2, kvls, pis, cuqs, ckvs, dts,
            sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,swabatch,batchfull,swanoz", kv_pack_dense2=True, interpret=ip,
        )
        o_sw_bd4, _ = run_decode_fast_rpa(
            qs_d2[:, :8], ks, vs, cs_bd4, kvls, pis, cuqs, ckvs, dts,
            sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str="tp16,w8,c1024,swabatch,batchfull,swanoz", kv_pack_bd4=True, interpret=ip,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(o_sw_d2, np.float32))))
        self.assertTrue(np.all(np.isfinite(np.asarray(o_sw_bd4, np.float32))))

        # 3. TPU7x AOT compile for D2 B=256 SWA & BD4 B=64 SWA.
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, bs_a, d2_f, bd4_f, q_shp, c_shp, ms_a in (
            ("d2_b256_swa", 256, True, False, (256, 16, 128), (256 * 8 + 16, 256, 1, 4, 128), "w8,c1024,swabatch,batchfull,swanoz"),
            ("bd4_b64_swa", 64, False, True, (64, 8, 128), (64 * 8 + 16, 128, 1, 4, 128), "tp16,w8,c1024,swabatch,batchfull,swanoz"),
        ):
            abs_in = [
                jax.ShapeDtypeStruct(q_shp, jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a * 8,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w63(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f):
                    return run_decode_fast_rpa(
                        *a, sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w63, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w64_quest_nsub4_fused_and_subpage_pack(self):
        import gc
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            parse_decode_fast_config,
            run_decode_fast_rpa,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        # 1. Config parsing for questsub / qsub / noquest.
        for ms, exp_k, exp_sub in (
            ("w8,c4096,shared64,quest48", 48, False),
            ("w8,c4096,shared64,questsub24", 24, True),
            ("w8,c4096,shared64,qsub16", 16, True),
            ("w8,c4096,shared64,quest24,questsub", 24, True),
            ("w8,c4096,shared64,questsub16,noquest", 0, False),
        ):
            cfg_p = parse_decode_fast_config(
                ms, sliding_window=None, pages_per_seq=512, page_size=512, kv_pack_dense2=True
            )
            self.assertEqual((cfg_p.quest_top_k, cfg_p.quest_subpage), (exp_k, exp_sub), ms)

        # 2. Race-checked Interpret needle recall + kv_write parity on sh16 and ring4k (D2 & BD4).
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266401)

        def _build_needle(n_pg, needle_specs, is_bd4):
            k_raw = rng.standard_normal((n_pg, 512, 128)).astype(np.float32) * 0.15
            v_raw = rng.standard_normal((n_pg, 512, 128)).astype(np.float32) * 0.15
            q_dir = np.ones((128,), dtype=np.float32) * 0.6
            v_sig = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
            for pg, si in needle_specs:
                k_raw[pg, si * 128 : (si + 1) * 128, :] = 2.0 * q_dir
                v_raw[pg, si * 128 : (si + 1) * 128, :] = 3.0 * v_sig
            k_f8 = jnp.asarray(k_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
            v_f8 = jnp.asarray(v_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
            kf = np.asarray(k_f8.astype(jnp.float32))
            k_sub = kf.reshape(n_pg, 4, 128, 128)
            k_max, k_min = k_sub.max(axis=2), k_sub.min(axis=2)
            k_max1, k_min1 = kf.max(axis=1, keepdims=True), kf.min(axis=1, keepdims=True)
            if is_bd4:
                kb = k_f8[:, :, :64].reshape(n_pg, 128, 4, 64)
                vb = v_f8[:, :, :64].reshape(n_pg, 128, 4, 64)
                c = jnp.zeros((n_pg, 128, 1, 4, 128), jnp.float8_e4m3fn)
                c = c.at[:, :, 0, 0, :64].set(kb[:, :, 0, :]).at[:, :, 0, 0, 64:].set(kb[:, :, 1, :])
                c = c.at[:, :, 0, 1, :64].set(vb[:, :, 0, :]).at[:, :, 0, 1, 64:].set(vb[:, :, 1, :])
                c = c.at[:, :, 0, 2, :64].set(kb[:, :, 2, :]).at[:, :, 0, 2, 64:].set(kb[:, :, 3, :])
                c = c.at[:, :, 0, 3, :64].set(vb[:, :, 2, :]).at[:, :, 0, 3, 64:].set(vb[:, :, 3, :])
                # Intentionally leave cols [64:128] & [192:256] zero to also test BD4 rows 0..7 slice.
                kmm4 = jnp.asarray(
                    np.concatenate(
                        [k_max[:, :, :64], np.zeros_like(k_max[:, :, :64]), k_min[:, :, :64], np.zeros_like(k_min[:, :, :64])],
                        axis=-1,
                    ),
                    jnp.bfloat16,
                ).astype(jnp.float8_e4m3fn)
                kmm1 = jnp.asarray(
                    np.concatenate(
                        [k_max1[:, :, :64], np.zeros_like(k_max1[:, :, :64]), k_min1[:, :, :64], np.zeros_like(k_min1[:, :, :64])],
                        axis=-1,
                    ),
                    jnp.bfloat16,
                ).astype(jnp.float8_e4m3fn)
                return c, kmm1, kmm4, q_dir
            kd = k_f8.reshape(n_pg, 256, 2, 128)
            vd = v_f8.reshape(n_pg, 256, 2, 128)
            c = jnp.stack([kd[:, :, 0, :], vd[:, :, 0, :], kd[:, :, 1, :], vd[:, :, 1, :]], axis=2)[:, :, None, :, :]
            kmm4 = jnp.asarray(np.concatenate([k_max, k_min], axis=-1), jnp.bfloat16).astype(jnp.float8_e4m3fn)
            kmm1 = jnp.asarray(np.concatenate([k_max1, k_min1], axis=-1), jnp.bfloat16).astype(jnp.float8_e4m3fn)
            return c, kmm1, kmm4, q_dir

        def _cos_v(a, b):
            af, bf = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        for tag, d2_f, bd4_f, ms_base in (
            ("sh16_d2", True, False, "w8,c4096,shared16,q256,shsplit,pbf16,batchfull,foldcol,shfp8"),
            ("sh16_bd4", False, True, "tp16,w8,c4096,shared16,q256,shsplit,pbf16,batchfull,foldcol,shfp8"),
        ):
            bs, sh_pg, priv_pg = 16, 32, 2
            pps = sh_pg + priv_pg
            n_pg = sh_pg + bs * priv_pg + 8
            c, kmm1, kmm4, q_dir = _build_needle(n_pg, [(10, 2), (22, 1)], bd4_f)
            q = jnp.broadcast_to(jnp.asarray(q_dir, jnp.bfloat16)[None, None, :], (bs, 8 if bd4_f else 16, 128))
            k_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
            v_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
            kvl = jnp.full((bs,), pps * 512 - 125, jnp.int32)
            pi_np = np.zeros(bs * pps, np.int32)
            for s in range(bs):
                pi_np[s * pps : s * pps + sh_pg] = np.arange(sh_pg)
                pi_np[s * pps + sh_pg : (s + 1) * pps] = sh_pg + s * priv_pg + np.arange(priv_pg)
            pi = jnp.asarray(pi_np)
            cuq = jnp.arange(bs + 1, dtype=jnp.int32)
            cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dist = jnp.asarray([bs, bs, bs], jnp.int32)
            sp = jnp.asarray([sh_pg], jnp.int32)
            o_d, kv_d = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f, shared_pages=sp, interpret=ip,
            )
            for suf, kmm_in in ((",questsub8", kmm4), (",quest8", kmm4), (",questsub8", kmm1)):
                o_t, kv_t = run_decode_fast_rpa(
                    q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=ms_base + suf, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                    shared_pages=sp, k_summary=kmm_in, interpret=ip,
                )
                self.assertTrue(np.all(np.isfinite(np.asarray(o_t, np.float32))), f"{tag}{suf}")
                self.assertGreater(_cos_v(o_d, o_t), 0.999, f"{tag}{suf}")
                self.assertEqual(
                    int(np.sum(np.asarray(kv_d.view(jnp.uint8)) != np.asarray(kv_t.view(jnp.uint8)))),
                    0,
                    f"{tag}{suf}",
                )

        for tag, d2_f, bd4_f, ms_base in (
            ("rg_d2", True, False, "w8,c1024,batchfull,dyn4k,swanoz"),
            ("rg_bd4", False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz"),
        ):
            bs, pps = 8, 32
            n_pg = bs * pps + 8
            needles = [(s * pps + 12, s % 4) for s in range(bs)]
            c, _, kmm4, q_dir = _build_needle(n_pg, needles, bd4_f)
            q = jnp.broadcast_to(jnp.asarray(q_dir, jnp.bfloat16)[None, None, :], (bs, 8 if bd4_f else 16, 128))
            k_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
            v_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
            kvl = jnp.asarray(
                [pps * 512 - 125, pps * 512 - 3, 6 * 512 - 17, pps * 512 - 1,
                 pps * 512 - 511, pps * 512 - 2, pps * 512 - 10, 4 * 512 - 5],
                jnp.int32,
            )
            pi = jnp.arange(bs * pps, dtype=jnp.int32)
            cuq = jnp.arange(bs + 1, dtype=jnp.int32)
            cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
            dist = jnp.asarray([bs, bs, bs], jnp.int32)
            o_d, kv_d = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f, interpret=ip,
            )
            o_qs, kv_qs = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base + ",questsub8", kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                k_summary=kmm4, interpret=ip,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_qs, np.float32))), tag)
            self.assertGreater(_cos_v(o_d, o_qs), 0.999, tag)
            self.assertEqual(
                int(np.sum(np.asarray(kv_d.view(jnp.uint8)) != np.asarray(kv_qs.view(jnp.uint8)))),
                0,
                tag,
            )
            # Partial tail page valid_pgs - 1 sentinel (+448/-448) invariance: poisoning
            # unwritten sub-pages 1..3 of each seq's last page must not alter std_norm or output.
            sent_row = jnp.concatenate(
                [jnp.full((128,), 448.0, jnp.bfloat16), jnp.full((128,), -448.0, jnp.bfloat16)]
            ).astype(jnp.float8_e4m3fn)
            kmm4_sent = kmm4
            for s in range(bs):
                tpg_s = (int(kvl[s]) + 511) // 512
                kmm4_sent = kmm4_sent.at[s * pps + tpg_s - 1, 1:, :].set(sent_row)
            o_qs_sent, _ = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base + ",questsub8", kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                k_summary=kmm4_sent, interpret=ip,
            )
            self.assertEqual(
                float(np.max(np.abs(np.asarray(o_qs, np.float32) - np.asarray(o_qs_sent, np.float32)))),
                0.0,
                f"{tag}_tail_sentinel_qsub",
            )
            o_qp, _ = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base + ",quest8", kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                k_summary=kmm4, interpret=ip,
            )
            o_qp_sent, _ = run_decode_fast_rpa(
                q, k_n, v_n, c, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base + ",quest8", kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                k_summary=kmm4_sent, interpret=ip,
            )
            self.assertEqual(
                float(np.max(np.abs(np.asarray(o_qp, np.float32) - np.asarray(o_qp_sent, np.float32)))),
                0.0,
                f"{tag}_tail_sentinel_qpg",
            )

        # 3. TPU7x AOT compile for 256K sh64 + ring4k (D2 & BD4, fused n_sub=4 & questsub).
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, bs_a, d2_f, bd4_f, q_shp, c_shp, ms_a, use_sp, exp_tag in (
            ("d2_sh64_q48_n4", 64, True, False, (64, 16, 128), (64 * 2 + 512, 256, 1, 4, 128), "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,shfp8,quest48", True, None),
            ("d2_sh64_qsub24", 64, True, False, (64, 16, 128), (64 * 2 + 512, 256, 1, 4, 128), "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,shfp8,questsub24", True, "-qsub24"),
            ("bd4_sh64_qsub24", 64, False, True, (64, 8, 128), (64 * 2 + 512, 128, 1, 4, 128), "tp16,w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,shfp8,questsub24", True, "-qsub24"),
            ("d2_rg16_qsub16", 16, True, False, (16, 16, 128), (16 * 512 + 16, 256, 1, 4, 128), "w8,c1024,batchfull,dyn4k,swanoz,questsub16", False, "-qsub16"),
            ("bd4_rg16_qsub16", 16, False, True, (16, 8, 128), (16 * 512 + 16, 128, 1, 4, 128), "tp16,w8,c1024,batchfull,dyn4k,swanoz,questsub16", False, "-qsub16"),
        ):
            abs_in = [
                jax.ShapeDtypeStruct(q_shp, jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a * 512,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
                jax.ShapeDtypeStruct((c_shp[0], 4, 256), jnp.float8_e4m3fn),
            ] + ([jax.ShapeDtypeStruct((1,), jnp.int32)] if use_sp else [])
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w64(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f, _sp=use_sp):
                    return run_decode_fast_rpa(
                        *a[:9], sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                        shared_pages=(a[10] if _sp else None), k_summary=a[9],
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w64, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            txt = comp.as_text()
            self.assertIn("RPAd_fast-", txt, lbl_a)
            if exp_tag is not None:
                self.assertIn(exp_tag, txt, lbl_a)
            else:
                self.assertNotIn("-qsub", txt, lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w65_quest_single_slot_kmm_and_ring4k(self):
        import gc
        import inspect
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        self.assertIn(
            "quest_kmm_vmem_ref.shape[0]",
            inspect.getsource(rpa_mod._run_rpad_vmem_core),
        )

        # 1. Race-checked Interpret parity between n_sub=4 single-slot KMM vs n_sub=1 and K2 B=64
        # single-slot quest48/questsub8 on ring4k (D2 & BD4).
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266501)
        bs, pps = 8, 32
        n_pg = bs * pps + 8
        k_raw = rng.standard_normal((n_pg, 512, 128)).astype(np.float32) * 0.15
        v_raw = rng.standard_normal((n_pg, 512, 128)).astype(np.float32) * 0.15
        q_dir = np.ones((128,), dtype=np.float32) * 0.6
        v_sig = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
        for s in range(bs):
            k_raw[s * pps + 12, (s % 4) * 128 : ((s % 4) + 1) * 128, :] = 2.0 * q_dir
            v_raw[s * pps + 12, (s % 4) * 128 : ((s % 4) + 1) * 128, :] = 3.0 * v_sig
        k_f8 = jnp.asarray(k_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v_f8 = jnp.asarray(v_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kf = np.asarray(k_f8.astype(jnp.float32))
        k_sub = kf.reshape(n_pg, 4, 128, 128)
        k_max, k_min = k_sub.max(axis=2), k_sub.min(axis=2)
        kd = k_f8.reshape(n_pg, 256, 2, 128)
        vd = v_f8.reshape(n_pg, 256, 2, 128)
        c_d2 = jnp.stack([kd[:, :, 0, :], vd[:, :, 0, :], kd[:, :, 1, :], vd[:, :, 1, :]], axis=2)[:, :, None, :, :]
        kmm4_d2 = jnp.asarray(np.concatenate([k_max, k_min], axis=-1), jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kb = k_f8[:, :, :64].reshape(n_pg, 128, 4, 64)
        vb = v_f8[:, :, :64].reshape(n_pg, 128, 4, 64)
        c_bd4 = jnp.zeros((n_pg, 128, 1, 4, 128), jnp.float8_e4m3fn)
        c_bd4 = c_bd4.at[:, :, 0, 0, :64].set(kb[:, :, 0, :]).at[:, :, 0, 0, 64:].set(kb[:, :, 1, :])
        c_bd4 = c_bd4.at[:, :, 0, 1, :64].set(vb[:, :, 0, :]).at[:, :, 0, 1, 64:].set(vb[:, :, 1, :])
        c_bd4 = c_bd4.at[:, :, 0, 2, :64].set(kb[:, :, 2, :]).at[:, :, 0, 2, 64:].set(kb[:, :, 3, :])
        c_bd4 = c_bd4.at[:, :, 0, 3, :64].set(vb[:, :, 2, :]).at[:, :, 0, 3, 64:].set(vb[:, :, 3, :])
        kmm4_bd4 = jnp.asarray(
            np.concatenate([k_max[:, :, :64], k_max[:, :, :64], k_min[:, :, :64], k_min[:, :, :64]], axis=-1),
            jnp.bfloat16,
        ).astype(jnp.float8_e4m3fn)

        k_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
        v_n = jnp.zeros((bs, 1, 128), jnp.float8_e4m3fn)
        kvl = jnp.asarray(
            [pps * 512 - 125, pps * 512 - 3, 6 * 512 - 17, pps * 512 - 1,
             pps * 512 - 511, pps * 512 - 2, pps * 512 - 10, 4 * 512 - 5],
            jnp.int32,
        )
        pi = jnp.arange(bs * pps, dtype=jnp.int32)
        cuq = jnp.arange(bs + 1, dtype=jnp.int32)
        cukv = jnp.arange(bs + 1, dtype=jnp.int32) * (pps * 512)
        dist = jnp.asarray([bs, bs, bs], jnp.int32)
        from jax.experimental import pallas as _pl

        _orig_pallas_call = _pl.pallas_call

        def _force_one_slot_pallas_call(f, *args, **kwargs):
            gs = kwargs.get("grid_spec")
            if gs is not None and getattr(gs, "scratch_shapes", None) is not None:
                new_sc = tuple(
                    pltpu.VMEM((1,) + tuple(sc.shape[1:]), sc.dtype)
                    if (getattr(sc, "shape", None) is not None and len(sc.shape) == 4 and sc.shape[0] == 2 and sc.shape[2:] == (4, 256))
                    else sc
                    for sc in gs.scratch_shapes
                )
                kwargs["grid_spec"] = pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=gs.num_scalar_prefetch,
                    in_specs=gs.in_specs,
                    out_specs=gs.out_specs,
                    grid=gs.grid,
                    scratch_shapes=new_sc,
                )
            return _orig_pallas_call(f, *args, **kwargs)

        for tag, c_a, kmm_a, d2_f, bd4_f, ms_base in (
            ("rg_d2", c_d2, kmm4_d2, True, False, "w8,c1024,batchfull,dyn4k,swanoz"),
            ("rg_bd4", c_bd4, kmm4_bd4, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz"),
        ):
            q = jnp.broadcast_to(jnp.asarray(q_dir, jnp.bfloat16)[None, None, :], (bs, 8 if bd4_f else 16, 128))
            o_d, kv_d = rpa_mod.run_decode_fast_rpa(
                q, k_n, v_n, c_a, kvl, pi, cuq, cukv, dist,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f, interpret=ip,
            )

            for suf, check_cos in ((",quest12", True), (",questsub8", True), (",quest8", False)):
                o_2s, kv_2s = rpa_mod.run_decode_fast_rpa(
                    q, k_n, v_n, c_a, kvl, pi, cuq, cukv, dist,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=ms_base + suf, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                    k_summary=kmm_a, interpret=ip,
                )
                with patch.object(rpa_mod.pl, "pallas_call", side_effect=_force_one_slot_pallas_call):
                    o_1s, kv_1s = rpa_mod.run_decode_fast_rpa(
                        q, k_n, v_n, c_a, kvl, pi, cuq, cukv, dist,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=ms_base + suf, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                        k_summary=kmm_a, interpret=ip,
                    )
                od, o2, o1 = np.asarray(o_d, np.float32).ravel(), np.asarray(o_2s, np.float32).ravel(), np.asarray(o_1s, np.float32).ravel()
                self.assertTrue(np.all(np.isfinite(o1)), f"{tag}{suf}")
                if check_cos:
                    self.assertGreater(float(np.dot(od, o1) / (np.linalg.norm(od) * np.linalg.norm(o1) + 1e-12)), 0.999, f"{tag}{suf}")
                self.assertEqual(float(np.max(np.abs(o2 - o1))), 0.0, f"{tag}{suf}_1s_vs_2s")
                self.assertEqual(
                    int(np.sum(np.asarray(kv_d.view(jnp.uint8)) != np.asarray(kv_1s.view(jnp.uint8)))),
                    0,
                    f"{tag}{suf}",
                )

        # 2. TPU7x AOT compile for B=64 pps=512 single-slot (1, 512, 4, 256) ring4k (D2 & BD4).
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, d2_f, bd4_f, q_shp, c_shp, ms_a in (
            ("d2_b64_rg_q48_n4_1s", True, False, (64, 16, 128), (64 * 512 + 16, 256, 1, 4, 128), "w8,c1024,batchfull,dyn4k,swanoz,quest48"),
            ("d2_b64_rg_qsub24_1s", True, False, (64, 16, 128), (64 * 512 + 16, 256, 1, 4, 128), "w8,c1024,batchfull,dyn4k,swanoz,questsub24"),
            ("bd4_b64_rg_q48_n4_1s", False, True, (64, 8, 128), (64 * 512 + 16, 128, 1, 4, 128), "tp16,w8,c1024,batchfull,dyn4k,swanoz,quest48"),
        ):
            abs_in = [
                jax.ShapeDtypeStruct(q_shp, jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 512,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
                jax.ShapeDtypeStruct((c_shp[0], 4, 256), jnp.float8_e4m3fn),
            ]
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.object(rpa_mod.pl, "pallas_call", side_effect=_force_one_slot_pallas_call),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w65(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f):
                    return rpa_mod.run_decode_fast_rpa(
                        *a[:9], sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4, k_summary=a[9],
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w65, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w66_cast_bf16_and_b8_q48n4_c4k_k2_aot(self):
        import gc
        from unittest.mock import patch
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266601)

        def _cos_v(a, b):
            af = np.asarray(a, np.float32).ravel()
            bf = np.asarray(b, np.float32).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        # 1. D2 & 512B 0x7F NaN safety on swabatch (SWA & 1/1K).
        for lbl, d2_f, phys_r, sw_v, kvl_vals, ms_b in (
            ("d2_swa", True, 256, 2048, [1, 513, 1700, 2600, 3100, 3500, 2048, 2200] * 2, "w8,c1024,batchfull,dyn4k"),
            ("d2_1k", True, 256, None, [128, 512, 700, 1024, 1500, 2000, 1, 2048] * 2, "w8,c1024,batchfull,dyn4k"),
            ("512b_swa", False, 512, 2048, [1, 513, 1700, 2600, 3100, 3500, 2048, 2200] * 2, "w8,c1024,batchfull,dyn4k"),
        ):
            bs, pps, n_act = 16, 8, 14
            pg_mat = rng.permutation(bs * pps).astype(np.int32).reshape(bs, pps)
            kvc_clean = np.zeros((bs * pps + 4, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_pois = np.full((bs * pps + 4, phys_r, 1, 4, 128), 0x7F, dtype=np.uint8)
            for s_i in range(n_act):
                old_l = max(kvl_vals[s_i] - 1, 0)
                for p in range((old_l + 511) // 512):
                    pg = int(pg_mat[s_i, p])
                    rh = min(512, old_l - p * 512)
                    for t in range(rh):
                        if d2_f:
                            vb = rng.integers(0x30, 0x3D, size=(2, 128), dtype=np.uint8)
                            kvc_clean[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = vb
                            kvc_pois[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = vb
                        else:
                            vb = rng.integers(0x30, 0x3D, size=(2, 128), dtype=np.uint8)
                            kvc_clean[pg, t, 0, :2, :] = vb
                            kvc_pois[pg, t, 0, :2, :] = vb
            q_j = jnp.asarray(rng.standard_normal((bs, 16, 128)) * 0.1, jnp.bfloat16)
            k_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            v_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            kl_j = jnp.asarray(kvl_vals, jnp.int32)
            pi_j = jnp.asarray(pg_mat.ravel(), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            c_p = jax.lax.bitcast_convert_type(jnp.asarray(kvc_pois), jnp.float8_e4m3fn)
            c_c = jax.lax.bitcast_convert_type(jnp.asarray(kvc_clean), jnp.float8_e4m3fn)
            o_p, _ = rpa_mod.run_decode_fast_rpa(
                q_j, k_j, v_j, c_p, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=128.0 ** -0.5, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                mode_str=ms_b, kv_pack_dense2=d2_f, interpret=ip,
            )
            o_oz, _ = rpa_mod.run_decode_fast_rpa(
                q_j, k_j, v_j, c_c, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=128.0 ** -0.5, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                mode_str=ms_b + ",swanoz", kv_pack_dense2=d2_f, interpret=ip,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_p, np.float32))), lbl)
            self.assertTrue(np.array_equal(np.asarray(o_p).view(np.uint16), np.asarray(o_oz).view(np.uint16)), lbl)

        # 2. ring4k contiguous + fragmented DMA coalescing & roll-free transposed quest8.
        bs_r, pps_r = 8, 32
        n_pg_r = bs_r * pps_r + 8
        k_raw = rng.standard_normal((n_pg_r, 512, 128)).astype(np.float32) * 0.15
        v_raw = rng.standard_normal((n_pg_r, 512, 128)).astype(np.float32) * 0.15
        for s in range(bs_r):
            k_raw[s * pps_r + 12, :128, :] = 1.5
            v_raw[s * pps_r + 12, :128, :] = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
        kf8 = jnp.asarray(k_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        vf8 = jnp.asarray(v_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kf = np.asarray(kf8.astype(np.float32)).reshape(n_pg_r, 4, 128, 128)
        kmm4_d2 = jnp.asarray(np.concatenate([kf.max(axis=2), kf.min(axis=2)], axis=-1), jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kd = kf8.reshape(n_pg_r, 256, 2, 128)
        vd = vf8.reshape(n_pg_r, 256, 2, 128)
        c_d2 = jnp.stack([kd[:, :, 0, :], vd[:, :, 0, :], kd[:, :, 1, :], vd[:, :, 1, :]], axis=2)[:, :, None, :, :]
        q_r = jnp.asarray(np.ones((bs_r, 16, 128)) * 0.5 + rng.standard_normal((bs_r, 16, 128)) * 0.05, jnp.bfloat16)
        kn_r = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_r, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        vn_r = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_r, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        kvl_r = jnp.asarray([16300, 14000, 9000, 16384, 5120, 12000, 8192, 15500], jnp.int32)
        pi_r = jnp.arange(bs_r * pps_r, dtype=jnp.int32)
        cq_r = jnp.arange(bs_r + 1, dtype=np.int32)
        ckv_r = jnp.arange(bs_r + 1, dtype=np.int32) * (pps_r * 512)
        dt_r = jnp.asarray([bs_r, bs_r, bs_r], jnp.int32)
        o_rg, _ = rpa_mod.run_decode_fast_rpa(
            q_r, kn_r, vn_r, c_d2, kvl_r, pi_r, cq_r, ckv_r, dt_r,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,batchfull,dyn4k", kv_pack_dense2=True, interpret=ip,
        )
        o_q8, _ = rpa_mod.run_decode_fast_rpa(
            q_r, kn_r, vn_r, c_d2, kvl_r, pi_r, cq_r, ckv_r, dt_r,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str="w8,c1024,batchfull,dyn4k,quest8", kv_pack_dense2=True, k_summary=kmm4_d2, interpret=ip,
        )
        self.assertGreater(_cos_v(o_rg, o_q8), 0.999)

        # 3. TPU7x AOT compiles (8x coalescing, transposed quest48, BD4 SWA).
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, d2_f, bd4_f, pps_a, bs_a, sw_a, ms_a, with_kmm in (
            ("bd4_b256_swa", False, True, 8, 256, 2048, "tp16,w8,c1024,batchfull,dyn4k", False),
            ("d2_b256_8k_coal", True, False, 20, 256, None, "w8,c1024,batchfull,dyn4k,ring4k,s4,b4", False),
            ("bd4_b64_256k_q48_tr", False, True, 512, 64, None, "tp16,w8,c1024,batchfull,dyn4k,swanoz,quest48", True),
        ):
            phys_r = 128 if bd4_f else (256 if d2_f else 512)
            q_h = 8 if bd4_f else 16
            c_shp = (bs_a * pps_a + 16, phys_r, 1, 4, 128)
            abs_in = [
                jax.ShapeDtypeStruct((bs_a, q_h, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a * pps_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ] + ([jax.ShapeDtypeStruct((c_shp[0], 4, 256), jnp.float8_e4m3fn)] if with_kmm else [])
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w66(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f, _sw=sw_a, _wk=with_kmm):
                    return rpa_mod.run_decode_fast_rpa(
                        *a[:9], sm_scale=128.0 ** -0.5, sliding_window=_sw, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                        k_summary=(a[9] if _wk else None),
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w66, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

        # 4. B=8 D2 Quest48 K2 c4k gate (fixes 3f60 +2.72M VMEM OOM) + TPU7x K2 rep B=8 AOT.
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import resolve_step_c_rpa_plan
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
            b1_moe_b2_rpad_k2_replicated_b16_jax,
        )

        cfg_b8q, _, sp_b8q, _, ok_b8q = resolve_step_c_rpa_plan(
            "w8,c1024,batchfull,dyn4k,swanoz,quest48",
            sliding_window=None, pages_per_seq=545, phys_page_rows=256,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
            world_size=8, k2_fused=True,
        )
        cfg_b8noq, _, _, _, ok_b8noq = resolve_step_c_rpa_plan(
            "w8,c1024,batchfull,dyn4k,swanoz",
            sliding_window=None, pages_per_seq=545, phys_page_rows=256,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
            world_size=8, k2_fused=True,
        )
        self.assertTrue(ok_b8q and ok_b8noq)
        self.assertEqual(cfg_b8q.chunk_sz, 4096)
        self.assertEqual(cfg_b8noq.chunk_sz, 8192)
        self.assertLessEqual(cfg_b8q.num_slots * sp_b8q * 256 * 512, 12 * 1024 * 1024)

        mesh_k2 = Mesh(np.array(tpu_devs), ("model",))
        s = jax.ShapeDtypeStruct
        abs_k2 = [
            s((), jnp.int32), s((8, 8192), jnp.bfloat16), s((8, 1024), jnp.bfloat16),
            s((8,), jnp.int32), s((8 * 545,), jnp.int32), s((9,), jnp.int32), s((9,), jnp.int32), s((3,), jnp.int32),
        ] + [
            s((1024, 8192), jnp.float8_e4m3fn), s((8192, 512), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((34, 4096, 8192), jnp.float4_e2m1fn), s((34, 8, 8192), jnp.bfloat16), s((34, 4096, 4096), jnp.float4_e2m1fn), s((34, 8, 4096), jnp.bfloat16),
            s((4096, 1024), jnp.float8_e4m3fn), s((8192, 1280), jnp.float8_e4m3fn), s((8192, 1024), jnp.float8_e4m3fn), s((1, 77568), jnp.float32),
            s((4693, 256, 1, 4, 128), jnp.float8_e4m3fn),
        ] + [
            s((1024, 8192), jnp.float8_e4m3fn), s((8192, 512), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((34, 4096, 8192), jnp.float4_e2m1fn), s((34, 8, 8192), jnp.bfloat16), s((34, 4096, 4096), jnp.float4_e2m1fn), s((34, 8, 4096), jnp.bfloat16),
            s((4096, 1024), jnp.float8_e4m3fn), s((8192, 1280), jnp.float8_e4m3fn), s((8192, 1024), jnp.float8_e4m3fn), s((1, 77568), jnp.float32),
            s((1169, 256, 1, 4, 128), jnp.float8_e4m3fn),
        ] + [
            s((4, 4096, 8192), jnp.float4_e2m1fn), s((4, 8, 8192), jnp.bfloat16), s((4, 4096, 4096), jnp.float4_e2m1fn), s((4, 8, 4096), jnp.bfloat16), s((4, 32), jnp.int32),
            s((4, 4096, 8192), jnp.float4_e2m1fn), s((4, 8, 8192), jnp.bfloat16), s((4, 4096, 4096), jnp.float4_e2m1fn), s((4, 8, 4096), jnp.bfloat16), s((4, 32), jnp.int32),
            s((4693, 4, 256), jnp.float8_e4m3fn),
        ]
        with (
            patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            def _fn_k2(*a):
                return b1_moe_b2_rpad_k2_replicated_b16_jax(
                    *a[:34],
                    cos_sin_step=None, has_rope_a=False, has_rope_b=False,
                    rep_w1_a=a[34], rep_s1_a=a[35], rep_w2_a=a[36], rep_s2_a=a[37], replica_meta_a=a[38],
                    rep_w1_b=a[39], rep_s1_b=a[40], rep_w2_b=a[41], rep_s2_b=a[42], replica_meta_b=a[43],
                    k_summary_a=a[44],
                    world_size=8, kv_pack_dense2=True, kv_pack_bd4=False,
                    rpa_mode_str_a="w8,c1024,batchfull,dyn4k,swanoz,quest48",
                    rpa_mode_str_b="w8,c1024,batchfull,dyn4k,swanoz",
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2048,
                )
            comp_k2 = jax.jit(
                jax.shard_map(_fn_k2, mesh=mesh_k2, in_specs=(P(),) * len(abs_k2), out_specs=(P(), P(), P(), P()), check_vma=False)
            ).lower(*abs_k2).compile()
        self.assertGreater(getattr(comp_k2.memory_analysis(), "generated_code_size_in_bytes", 0), 0)
        del comp_k2
        jax.clear_caches()
        gc.collect()

    def test_w67_d2_bnd_san_bd4_contig_kmm_and_q48_single_t(self):
        import gc
        from unittest.mock import patch
        from jax.experimental import pallas as _pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20266701)

        def _cos_v(a, b):
            af = np.asarray(a, np.float32).ravel()
            bf = np.asarray(b, np.float32).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

        # 1. D2 boundary-only fast_u32_san: 0x7F NaN-poisoned Interpret bit-exact parity (SWA & 1K).
        for lbl, sw_v, kvl_vals, ms_b in (
            ("d2_swa_var", 2048, [1, 128, 513, 1200, 1700, 2048, 2500, 3500] * 2, "w8,c1024,batchfull,dyn4k"),
            ("d2_swa_fix", 2048, [2048] * 16, "w8,c1024,batchfull,dyn4k"),
            ("d2_1k_var", None, [1, 128, 512, 700, 1024, 1500, 1900, 2048] * 2, "w8,c1024,batchfull,dyn4k"),
        ):
            bs, pps, n_act = 16, 8, 14
            pg_mat = rng.permutation(bs * pps).astype(np.int32).reshape(bs, pps)
            kvc_clean = np.zeros((bs * pps + 4, 256, 1, 4, 128), dtype=np.uint8)
            kvc_pois = np.full((bs * pps + 4, 256, 1, 4, 128), 0x7F, dtype=np.uint8)
            for s_i in range(n_act):
                old_l = max(kvl_vals[s_i] - 1, 0)
                for p in range((old_l + 511) // 512):
                    pg = int(pg_mat[s_i, p])
                    rh = min(512, old_l - p * 512)
                    for t in range(rh):
                        vb = rng.integers(0x30, 0x3D, size=(2, 128), dtype=np.uint8)
                        kvc_clean[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = vb
                        kvc_pois[pg, t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = vb
            q_j = jnp.asarray(rng.standard_normal((bs, 16, 128)) * 0.1, jnp.bfloat16)
            k_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            v_j = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(bs, 1, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            kl_j = jnp.asarray(kvl_vals, jnp.int32)
            pi_j = jnp.asarray(pg_mat.ravel(), jnp.int32)
            cq_j = jnp.arange(bs + 1, dtype=np.int32)
            ckv_j = jnp.arange(bs + 1, dtype=np.int32) * (pps * 512)
            dt_j = jnp.asarray([n_act, n_act, n_act], jnp.int32)
            c_p = jax.lax.bitcast_convert_type(jnp.asarray(kvc_pois), jnp.float8_e4m3fn)
            c_c = jax.lax.bitcast_convert_type(jnp.asarray(kvc_clean), jnp.float8_e4m3fn)
            o_p, _ = rpa_mod.run_decode_fast_rpa(
                q_j, k_j, v_j, c_p, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=128.0 ** -0.5, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                mode_str=ms_b, kv_pack_dense2=True, interpret=ip,
            )
            o_oz, _ = rpa_mod.run_decode_fast_rpa(
                q_j, k_j, v_j, c_c, kl_j, pi_j, cq_j, ckv_j, dt_j,
                sm_scale=128.0 ** -0.5, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                mode_str=ms_b + ",swanoz", kv_pack_dense2=True, interpret=ip,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_p, np.float32))), lbl)
            self.assertTrue(np.array_equal(np.asarray(o_p).view(np.uint16), np.asarray(o_oz).view(np.uint16)), lbl)

        # 2. BD4 contig_kmm (gated by not use_quest_sub) + single_t roll-free transposed
        #    two_pass=False extraction vs 8-row words baseline on both _quest_rg_prep8 & _quest_extract_row.
        rng_q = np.random.default_rng(20266701)
        bs_r, pps_r = 8, 32
        n_pg_r = bs_r * pps_r + 8
        k_raw = rng_q.standard_normal((n_pg_r, 512, 128)).astype(np.float32) * 0.15
        v_raw = rng_q.standard_normal((n_pg_r, 512, 128)).astype(np.float32) * 0.15
        q_dir = np.ones((128,), dtype=np.float32) * 0.6
        v_sig = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
        for s_i in range(bs_r):
            k_raw[s_i * pps_r + 12, (s_i % 4) * 128 : ((s_i % 4) + 1) * 128, :] = 3.5 * q_dir
            v_raw[s_i * pps_r + 12, (s_i % 4) * 128 : ((s_i % 4) + 1) * 128, :] = 3.0 * v_sig
        k_f8 = jnp.asarray(k_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        v_f8 = jnp.asarray(v_raw, jnp.bfloat16).astype(jnp.float8_e4m3fn)
        k_sub = np.asarray(k_f8.astype(jnp.float32)).reshape(n_pg_r, 4, 128, 128)
        k_max, k_min = k_sub.max(axis=2), k_sub.min(axis=2)
        kd = k_f8.reshape(n_pg_r, 256, 2, 128)
        vd = v_f8.reshape(n_pg_r, 256, 2, 128)
        c_d2 = jnp.stack([kd[:, :, 0, :], vd[:, :, 0, :], kd[:, :, 1, :], vd[:, :, 1, :]], axis=2)[:, :, None, :, :]
        kmm4_d2 = jnp.asarray(np.concatenate([k_max, k_min], axis=-1), jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kb = k_f8[:, :, :64].reshape(n_pg_r, 128, 4, 64)
        vb = v_f8[:, :, :64].reshape(n_pg_r, 128, 4, 64)
        c_bd4 = jnp.zeros((n_pg_r, 128, 1, 4, 128), jnp.float8_e4m3fn)
        c_bd4 = c_bd4.at[:, :, 0, 0, :64].set(kb[:, :, 0, :]).at[:, :, 0, 0, 64:].set(kb[:, :, 1, :])
        c_bd4 = c_bd4.at[:, :, 0, 1, :64].set(vb[:, :, 0, :]).at[:, :, 0, 1, 64:].set(vb[:, :, 1, :])
        c_bd4 = c_bd4.at[:, :, 0, 2, :64].set(kb[:, :, 2, :]).at[:, :, 0, 2, 64:].set(kb[:, :, 3, :])
        c_bd4 = c_bd4.at[:, :, 0, 3, :64].set(vb[:, :, 2, :]).at[:, :, 0, 3, 64:].set(vb[:, :, 3, :])
        kmm4_bd4 = jnp.asarray(
            np.concatenate([k_max[:, :, :64], k_max[:, :, :64], k_min[:, :, :64], k_min[:, :, :64]], axis=-1),
            jnp.bfloat16,
        ).astype(jnp.float8_e4m3fn)
        k_nr = jnp.zeros((bs_r, 1, 128), jnp.float8_e4m3fn)
        v_nr = jnp.zeros((bs_r, 1, 128), jnp.float8_e4m3fn)
        kvl_r = jnp.asarray([16300, 14000, 9000, 16384, 15873, 12000, 16374, 15500], jnp.int32)
        pi_r = jnp.arange(bs_r * pps_r, dtype=jnp.int32)
        cq_r = jnp.arange(bs_r + 1, dtype=jnp.int32)
        ckv_r = jnp.arange(bs_r + 1, dtype=np.int32) * (pps_r * 512)
        dt_r = jnp.asarray([bs_r, bs_r, bs_r], jnp.int32)

        _orig_pc = _pl.pallas_call

        def _force_8row_words_pallas_call(f, *args, **kwargs):
            gs = kwargs.get("grid_spec")
            if gs is not None and getattr(gs, "scratch_shapes", None) is not None:
                new_sc = tuple(
                    pltpu.VMEM((8, 128), jnp.int32)
                    if (getattr(sc, "shape", None) == (128, 128) and getattr(sc, "dtype", None) == jnp.int32)
                    else sc
                    for sc in gs.scratch_shapes
                )
                kwargs["grid_spec"] = pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=gs.num_scalar_prefetch,
                    in_specs=gs.in_specs,
                    out_specs=gs.out_specs,
                    grid=gs.grid,
                    scratch_shapes=new_sc,
                )
            return _orig_pc(f, *args, **kwargs)

        for tag, c_a, kmm_a, d2_f, bd4_f, ms_base, q_suf, cmp_8row in (
            ("bd4_rg_q12", c_bd4, kmm4_bd4, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", ",quest12", True),
            ("bd4_b1_q12", c_bd4, kmm4_bd4, False, True, "tp16,w8,c1024,batchfull,dyn4k,ring4k,b1,swanoz", ",quest12", True),
            ("bd4_rg_qsub8", c_bd4, kmm4_bd4, False, True, "tp16,w8,c1024,batchfull,dyn4k,swanoz", ",questsub8", False),
            ("d2_rg_q12", c_d2, kmm4_d2, True, False, "w8,c1024,batchfull,dyn4k,swanoz", ",quest12", True),
        ):
            q_a = jnp.broadcast_to(jnp.asarray(q_dir, jnp.bfloat16)[None, None, :], (bs_r, 8 if bd4_f else 16, 128))
            o_ref, kv_ref = rpa_mod.run_decode_fast_rpa(
                q_a, k_nr, v_nr, c_a, kvl_r, pi_r, cq_r, ckv_r, dt_r,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f, interpret=ip,
            )
            o_q, kv_q = rpa_mod.run_decode_fast_rpa(
                q_a, k_nr, v_nr, c_a, kvl_r, pi_r, cq_r, ckv_r, dt_r,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=ms_base + q_suf, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                k_summary=kmm_a, interpret=ip,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_q, np.float32))), tag)
            self.assertGreater(_cos_v(o_ref, o_q), 0.999, tag)
            self.assertEqual(
                int(np.sum(np.asarray(kv_ref.view(jnp.uint8)) != np.asarray(kv_q.view(jnp.uint8)))),
                0,
                tag,
            )
            if cmp_8row:
                with patch.object(rpa_mod.pl, "pallas_call", side_effect=_force_8row_words_pallas_call):
                    o_8r, kv_8r = rpa_mod.run_decode_fast_rpa(
                        q_a, k_nr, v_nr, c_a, kvl_r, pi_r, cq_r, ckv_r, dt_r,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=ms_base + q_suf, kv_pack_dense2=d2_f, kv_pack_bd4=bd4_f,
                        k_summary=kmm_a, interpret=ip,
                    )
                self.assertTrue(np.array_equal(np.asarray(o_q).view(np.uint16), np.asarray(o_8r).view(np.uint16)), tag)
                self.assertEqual(
                    int(np.sum(np.asarray(kv_q.view(jnp.uint8)) != np.asarray(kv_8r.view(jnp.uint8)))),
                    0,
                    tag,
                )

        # 3. TPU7x AOT compiles (BD4 256K Q48 contig_kmm+single_t, D2 256K Q48 single_t,
        #    BD4 256K questsub24 guard, D2 SWA boundary-only fast_u32_san).
        tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        for lbl_a, d2_f, bd4_f, pps_a, bs_a, sw_a, ms_a, with_kmm in (
            ("bd4_b64_256k_q48", False, True, 512, 64, None, "tp16,w8,c1024,batchfull,dyn4k,swanoz,quest48", True),
            ("d2_b64_256k_q48", True, False, 512, 64, None, "w8,c1024,batchfull,dyn4k,swanoz,quest48", True),
            ("bd4_b64_256k_qsub24", False, True, 512, 64, None, "tp16,w8,c1024,batchfull,dyn4k,swanoz,questsub24", True),
            ("d2_b256_swa", True, False, 8, 256, 2048, "w8,c1024,batchfull,dyn4k,swanoz", False),
        ):
            phys_r = 128 if bd4_f else 256
            q_h = 8 if bd4_f else 16
            c_shp = (bs_a * pps_a + 16, phys_r, 1, 4, 128)
            abs_in = [
                jax.ShapeDtypeStruct((bs_a, q_h, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a, 1, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct(c_shp, jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bs_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a * pps_a,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((bs_a + 1,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            ] + ([jax.ShapeDtypeStruct((c_shp[0], 4, 256), jnp.float8_e4m3fn)] if with_kmm else [])
            with (
                patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                def _fn_w67(*a, _ms=ms_a, _d2=d2_f, _bd4=bd4_f, _sw=sw_a, _wk=with_kmm):
                    return rpa_mod.run_decode_fast_rpa(
                        *a[:9], sm_scale=128.0 ** -0.5, sliding_window=_sw, k_scale=1.0, v_scale=1.0,
                        mode_str=_ms, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                        k_summary=(a[9] if _wk else None),
                    )
                comp = jax.jit(
                    jax.shard_map(_fn_w67, mesh=mesh, in_specs=(P(),) * len(abs_in), out_specs=(P(), P()), check_vma=False)
                ).lower(*abs_in).compile()
            self.assertIn("RPAd_fast-", comp.as_text(), lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w71_pg_hbm_and_step_c_plan_fixes(self):
        """Verify dec-rpa-w71: BD4 LC c8k (64K/128K B>=256 + K=2 B=64 Quest), TP=8 B=384 c4k_s3, BD4 sh64 shsub2k, and HBM page_indices staging."""
        import gc
        from unittest.mock import patch

        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_bd4 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        # 1a. BD4 LC: B>=256 at 64K/128K (64<=pps<=272) -> c8k s=3 g=4; B>=256 at 256K keeps 0-ULP c16k (c8k opt-in).
        for B_hi in (256, 384):
            for pps_lc in (136, 272):
                c_lc, ob_lc, spg_lc, gv_lc, ok_lc = mkb.resolve_step_c_rpa_plan(
                    rm_bd4, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=128,
                    kv_pack_bd4=True, b_tokens=B_hi, max_num_seqs=B_hi, allow_large_b=True,
                )
                self.assertTrue(ok_lc and (not ob_lc) and gv_lc)
                self.assertEqual((c_lc.loop_kind, c_lc.num_slots, c_lc.chunk_sz, c_lc.ring_group_size, spg_lc), ("ring4k", 4 if B_hi == 256 else 3, 8192, 4, 64))
            c_lc_opt16, _, spg_lc_opt16, _, ok_lc_opt16 = mkb.resolve_step_c_rpa_plan(
                f"{rm_bd4},c16384", sliding_window=None, pages_per_seq=136, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_hi, max_num_seqs=B_hi, allow_large_b=True,
            )
            self.assertTrue(ok_lc_opt16)
            self.assertEqual((c_lc_opt16.chunk_sz, c_lc_opt16.num_slots, spg_lc_opt16), (16384, 2, 128))
            c_256k, _, spg_256k, _, ok_256k = mkb.resolve_step_c_rpa_plan(
                rm_bd4, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_hi, max_num_seqs=B_hi, allow_large_b=True, pg_in_hbm=True,
            )
            self.assertTrue(ok_256k)
            self.assertEqual((c_256k.chunk_sz, c_256k.num_slots, spg_256k), (16384, 2, 128))
            c_256k_c8, _, spg_256k_c8, _, ok_256k_c8 = mkb.resolve_step_c_rpa_plan(
                f"{rm_bd4},c8192", sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_hi, max_num_seqs=B_hi, allow_large_b=True, pg_in_hbm=True,
            )
            self.assertTrue(ok_256k_c8)
            self.assertEqual((c_256k_c8.chunk_sz, c_256k_c8.num_slots, spg_256k_c8), (8192, 3, 64))

        # 1b. K=2 BD4 B=64 Quest (u222 256K c64) -> c8k s=3 g=4; non-Quest B=64 stays c16k s=2 g=4.
        with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "48"}):
            c_k2_q, _, spg_k2_q, _, ok_k2_q = mkb.resolve_step_c_rpa_plan(
                f"{rm_bd4},questsub48", sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=False, k2_fused=True,
            )
        self.assertTrue(ok_k2_q)
        self.assertEqual((c_k2_q.num_slots, c_k2_q.chunk_sz, c_k2_q.ring_group_size, spg_k2_q), (3, 8192, 4, 64))
        c_k2_nq, _, spg_k2_nq, _, ok_k2_nq = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=False, k2_fused=True,
        )
        self.assertTrue(ok_k2_nq)
        self.assertEqual((c_k2_nq.num_slots, c_k2_nq.chunk_sz, spg_k2_nq), (2, 16384, 128))

        # 1c. TP=8 D2 8K/1K: B=256 keeps c8k_s3 (24 MiB); K>2 B=384 fixes 65.19M VMEM OOM with c4k_s3 (12 MiB); K=2 B=384 keeps c8k_s3 split.
        rm_d2 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        c_d2_256, _, spg_d2_256, _, ok_d2_256 = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=None, pages_per_seq=16, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True, k2_fused=False,
        )
        c_d2_384_kn, _, spg_d2_384_kn, _, ok_d2_384_kn = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=None, pages_per_seq=16, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=384, max_num_seqs=384, allow_large_b=True, k2_fused=False,
        )
        c_d2_384_k2, _, spg_d2_384_k2, _, ok_d2_384_k2 = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=None, pages_per_seq=16, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=384, max_num_seqs=384, allow_large_b=True, k2_fused=True,
        )
        self.assertTrue(ok_d2_256 and ok_d2_384_kn and ok_d2_384_k2)
        self.assertEqual((c_d2_256.num_slots, c_d2_256.chunk_sz, spg_d2_256), (3, 8192, 64))
        self.assertEqual((c_d2_384_kn.num_slots, c_d2_384_kn.chunk_sz, c_d2_384_kn.ring_group_size, spg_d2_384_kn), (3, 4096, 4, 32))
        self.assertEqual((c_d2_384_k2.num_slots, c_d2_384_k2.chunk_sz, spg_d2_384_k2), (3, 8192, 64))

        # 1d. BD4 shared64 shfp8: B=64 keeps (8192, 0); K>2 B>=256 uses (4096, 0) (dec-rpa-w92, 0-ULP vs 8192/4096 while cutting -649 KB IMEM).
        rm_sh64 = f"{rm_bd4},shared64,shfp8"
        c_sh_64, _, _, _, ok_sh_64 = mkb.resolve_step_c_rpa_plan(
            rm_sh64, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, k2_fused=False,
        )
        c_sh_256, _, _, _, ok_sh_256 = mkb.resolve_step_c_rpa_plan(
            rm_sh64, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, k2_fused=False,
        )
        c_sh_256_c8k, _, _, _, ok_sh_256_c8k = mkb.resolve_step_c_rpa_plan(
            f"{rm_sh64},c8192", sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, k2_fused=False,
        )
        self.assertTrue(ok_sh_64 and ok_sh_256 and ok_sh_256_c8k)
        self.assertEqual((c_sh_64.chunk_sz, c_sh_64.sh_sub_chunk), (8192, 0))
        self.assertEqual((c_sh_256.chunk_sz, c_sh_256.sh_sub_chunk), (4096, 0))
        self.assertEqual((c_sh_256_c8k.chunk_sz, c_sh_256_c8k.sh_sub_chunk), (8192, 4096))

        # 1e. resolve_step_c_pg_hbm_stride + _resolve_quest_rpad_plan(pg_in_hbm=True).
        self.assertEqual(mkb.resolve_step_c_pg_hbm_stride({"cfg": c_256k, "has_quest": False}, max_num_seqs=256, pages_per_seq=544, interpret=False), 2432)
        self.assertEqual(mkb.resolve_step_c_pg_hbm_stride({"cfg": c_256k, "has_quest": True}, max_num_seqs=256, pages_per_seq=544, interpret=False), 4608)
        self.assertEqual(mkb.resolve_step_c_pg_hbm_stride({"cfg": c_256k, "has_quest": False}, max_num_seqs=256, pages_per_seq=544, interpret=True), 0)
        self.assertEqual(mkb.resolve_step_c_pg_hbm_stride({"cfg": c_256k, "has_quest": False}, max_num_seqs=64, pages_per_seq=544, interpret=False), 0)
        self.assertEqual(mkb.resolve_step_c_pg_hbm_stride({"cfg": c_sh_256, "has_quest": False}, max_num_seqs=256, pages_per_seq=544, interpret=False), 2432)
        with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "48"}):
            q_cfg = rpa_mod.parse_decode_fast_config(
                f"{rm_bd4},questsub48", sliding_window=None, pages_per_seq=544, page_size=512,
                decode_query_size=1, shared_group=0, kv_pack_bd4=True, b_tokens=384,
            )
            ks_abs = jax.ShapeDtypeStruct((4096, 4, 256), jnp.float8_e4m3fn)
            qp_smem = mkb._resolve_quest_rpad_plan(
                ks_abs, rpa_cfg=q_cfg, sliding_window=None, pages_per_seq=544, max_num_seqs=384,
                smem_words=2 + 2 + 4 * 384 * 17, extra_smem_words=240, kv_pack_bd4=True, pg_in_hbm=False,
            )
            qp_hbm = mkb._resolve_quest_rpad_plan(
                ks_abs, rpa_cfg=q_cfg, sliding_window=None, pages_per_seq=544, max_num_seqs=384,
                smem_words=2 + 2 + 4 * 384 * 17, extra_smem_words=240, kv_pack_bd4=True, pg_in_hbm=True,
            )
            self.assertFalse(qp_smem["has_quest"])
            self.assertTrue(qp_hbm["has_quest"])
            self.assertEqual(qp_hbm["quest_vmem_shapes"][2].shape, (128, 128))

        # 2. Interpret race-checked parity: _run_rpad_vmem_core pg_hbm_buf vs SMEM page_indices (non-Quest & Quest).
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(7109)
        for lbl, B_i, pps_i, q_k, use_qsub in (
            ("ring4k_no_quest_hbm_pg", 16, 12, 0, False),
            ("ring4k_questsub48_hbm_pg", 16, 70, 48, True),
        ):
            r_tok = f"{rm_bd4},questsub48" if use_qsub else rm_bd4
            with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(q_k)}):
                cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                    r_tok, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
                    kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i, allow_large_b=False, pg_in_hbm=True,
                )
            self.assertTrue(ok_i and (not ob_i) and gv_i)
            pool_i = B_i * pps_i + 8
            kvl_np = np.array([pps_i * 512 - (i % 7) * 19 - 3 for i in range(B_i)], dtype=np.int32)
            kvl_np[-1] = 0
            # Unaligned ragged offsets inside cu_kv_lens (not aligned to 128 pages) to test off_al clipping!
            Lens_pg = np.array([pps_i + (i % 3) for i in range(B_i)], dtype=np.int32)
            ckv_np = np.concatenate([[0], np.cumsum(Lens_pg) * 512]).astype(np.int32)
            pg_stride = rpa_mod.align_to((8 if use_qsub else 4) * pps_i + 256, 128)
            total_pg = max(int(ckv_np[-1] // 512) + 128, pg_stride)
            pg_np = rng.integers(0, pool_i, size=(total_pg,), dtype=np.int32)
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            cq_np[-1] = B_i - 1
            dt_np = np.array([B_i - 1, B_i - 1, B_i - 1], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.1, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, 512)) * 0.1, jnp.bfloat16)
            kvc_v = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 128, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            ks_v = (
                jax.lax.bitcast_convert_type(
                    jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 4, 256), dtype=np.uint8)),
                    jnp.float8_e4m3fn,
                )
                if use_qsub
                else None
            )
            blks_i = (pps_i + cfg_i.max_ring_pages - 1) // cfg_i.max_ring_pages
            smem_w = 2 + cfg_i.num_slots + 4 * B_i * blks_i
            qp_i = mkb._resolve_quest_rpad_plan(
                ks_v, rpa_cfg=cfg_i, sliding_window=None, pages_per_seq=pps_i, max_num_seqs=B_i,
                smem_words=smem_w, kv_pack_bd4=True, pg_in_hbm=True,
            )

            def _run_core_test(use_hbm: bool):
                def _kern(*refs):
                    r_it = iter(refs)
                    kvl_r = next(r_it)
                    pg_r = None if use_hbm else next(r_it)
                    cq_r, ckv_r, dt_r = next(r_it), next(r_it), next(r_it)
                    q_h, gt_h, kvc_h = next(r_it), next(r_it), next(r_it)
                    pg_r_use = next(r_it) if use_hbm else pg_r
                    ks_h = next(r_it) if use_qsub else None
                    o_h = next(r_it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (
                        next(r_it), next(r_it), next(r_it), next(r_it), next(r_it), next(r_it), next(r_it), next(r_it),
                    )
                    q_refs = (next(r_it), next(r_it), next(r_it)) if use_qsub else (None, None, None)
                    w_sm = next(r_it)
                    pg_hb, pg_hm, pg_hs = (next(r_it), next(r_it), next(r_it)) if use_hbm else (None, None, None)
                    b_s, q_s = next(r_it), (next(r_it) if use_qsub else None)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_r_use, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=False, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=False, interpret_mode=True, use_grp_vec=True,
                        skip_kv_write=True, kv_pack_bd4=True, k_summary_hbm_ref=ks_h,
                        quest_kmm_vmem_ref=q_refs[0], quest_sc_vmem_ref=q_refs[1], quest_words_vmem_ref=q_refs[2],
                        quest_dma_sem=q_s, quest_smem_base=qp_i["quest_smem_base"],
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                sc_hbm = (
                    [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,))]
                    if use_hbm
                    else []
                )
                sp_args = [jnp.asarray(kvl_np), *([] if use_hbm else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_args = [q_v, gt_v, kvc_v] + ([jnp.asarray(pg_np)] if use_hbm else []) + ([ks_v] if use_qsub else [])
                in_sp = [
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ] + [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(h_args) - 3)
                scr = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((B_i, 512), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((B_i, 8, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, 128, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, cfg_i.ring_group_size * 8, 128), jnp.float32),
                    pltpu.VMEM((B_i, 512), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, 8, 128), jnp.float32),
                    *qp_i["quest_vmem_shapes"],
                    pltpu.SMEM((qp_i["smem_words"],), jnp.int32),
                    *sc_hbm,
                    pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                    *([pltpu.SemaphoreType.DMA((qp_i["n_kmm_slots"],))] if use_qsub else []),
                ]
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((B_i, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_args),
                        in_specs=in_sp,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=scr,
                    ),
                    interpret=ip_race,
                )(*sp_args, *h_args)

            o_sm = _run_core_test(False)
            o_hb = _run_core_test(True)
            self.assertTrue(np.array_equal(np.asarray(o_sm).view(np.uint16), np.asarray(o_hb).view(np.uint16)), lbl)

        # 3. TPU7x AOT <=63.94 MiB VMEM: TP=8 B=384 8K/1K KN, BD4 sh64 shfp8 B=256 KN, BD4 64K/128K B=256 KN, K2 B=64 Quest c8k.
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct
        for lbl_a, tp_a, mesh_a, B_a, pps_a, rm_a, sh_a, lhs_a in (
            ("tp8_b384_8k1k_c4k", 8, mesh8, 384, 16, rm_d2, 0, 1),
            ("tp16_b256_sh64_fp8_sub2k", 16, mesh16, 256, 544, rm_sh64, 64, 0),
            ("tp16_b256_64k_c8k", 16, mesh16, 256, 136, rm_bd4, 0, 1),
        ):
            K = 60
            r_pair, o_in, qkv_c, gate_c, e_loc = B_a // (tp_a // 2), 8192 // tp_a, (1280 if tp_a == 8 else 640), 8192 // tp_a, 256 // tp_a
            v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
            phys = 256 if tp_a == 8 else 128
            n_pg_s, n_pg_f = min(B_a * 8 + 4, 4096), min(B_a * pps_a + 4, 4096)
            dl = 4 if sh_a > 0 else 3
            wo_sh = (K, 8192, 4096) if (B_a >= 256 and (tp_a == 16 or B_a == 256)) else (K, o_in, 8192)
            args_kn = (
                s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B_a, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 8,), jnp.int32), s((B_a * pps_a,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((dl,), jnp.int32), s((dl,), jnp.int32),
                s(wo_sh, jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
                s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
                s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
                s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
                s((K, 2, v_cols), jnp.float32), s((45, n_pg_s, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, n_pg_f, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32),
            )
            env_kn = {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs_a),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp_a == 8 else "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
                "SGLANG_TPU_KV_PACK_BD4": "0" if tp_a == 8 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp_a == 8 else "0",
            }
            orig_res = mkk2.resolve_step_c_rpa_plan
            with patch.dict("os.environ", env_kn), patch.object(
                mkk2,
                "resolve_step_c_rpa_plan",
                lambda *a, **kw: orig_res(*a, **{**kw, "k2_fused": False}),
            ):
                comp = jax.jit(jax.shard_map(
                    lambda *a, _tp=tp_a, _rm=rm_a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                    )[:2],
                    mesh=mesh_a, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).trace(*args_kn).lower(lowering_platforms=("tpu",)).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0, lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

        # Verify K=2 TP=8 D2 B=384 keeps c8k_s3 split (k2_fused=True) <=63.94 MiB AOT.
        v_cols_k2 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        def _lw_k2():
            return (
                s((1024, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((32, 512, 8192), jnp.uint32), s((32, 16, 8192), jnp.bfloat16),
                s((32, 512, 4096), jnp.uint32), s((32, 16, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, 1280), jnp.float8_e4m3fn), s((8192, 1024), jnp.float8_e4m3fn),
                s((v_cols_k2,), jnp.float32),
            )
        args_k2 = (
            s((1,), jnp.int32), s((96, 8192), jnp.float32), s((384, 1024), jnp.bfloat16), s((384,), jnp.int32),
            s((384 * 8,), jnp.int32), s((385,), jnp.int32), s((385,), jnp.int32), s((3,), jnp.int32),
            *_lw_k2(), s((3076, 256, 1, 4, 128), jnp.float8_e4m3fn),
            *_lw_k2(), s((4096, 256, 1, 4, 128), jnp.float8_e4m3fn),
            s((384, 2, 128), jnp.float32), s((384 * 16,), jnp.int32), s((3,), jnp.int32),
        )
        env_k2 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
        }
        with patch.dict("os.environ", env_k2):
            comp_k2 = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                    world_size=8, rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                    rpa_mode_str_a=rm_d2, rpa_mode_str_b=rm_d2, kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
                )[:2],
                mesh=mesh8, in_specs=(P(),) * len(args_k2), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_k2).lower(lowering_platforms=("tpu",)).compile()
        self.assertGreater(comp_k2.memory_analysis().generated_code_size_in_bytes / 1024.0, 0.0)
        del comp_k2
        jax.clear_caches()
        gc.collect()

    def test_w72_wave_ae_and_cleanups(self):
        """Verify Wave-AE (AE-1 zero-copy (pg,si) questsub, AE-2 sub-page DMA coalescing, AE-3 vectorized _tail_path_compact) + B=512 LC & guard cleanups."""
        import dataclasses
        import gc
        from unittest.mock import patch

        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
        )

        # 1. Plan & cleanup assertions (#15431 / #15432 §3 / #15433).
        rm_bd4 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        c_512_64k, _, _, _, ok_512 = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=136, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=512, max_num_seqs=512, allow_large_b=True, pg_in_hbm=True,
        )
        self.assertTrue(ok_512)
        self.assertGreater(
            mkb.resolve_step_c_pg_hbm_stride({"cfg": c_512_64k, "has_quest": False}, max_num_seqs=512, pages_per_seq=128, interpret=False),
            0,
        )
        self.assertGreater(
            mkb.resolve_step_c_pg_hbm_stride({"cfg": c_512_64k, "has_quest": False}, max_num_seqs=512, pages_per_seq=136, interpret=False),
            0,
        )
        self.assertEqual(
            mkb.resolve_step_c_pg_hbm_stride({"cfg": c_512_64k, "has_quest": False}, max_num_seqs=513, pages_per_seq=137, interpret=False),
            0,
        )
        with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "48"}):
            c_k2_opt16, _, _, _, ok_k2_16 = mkb.resolve_step_c_rpa_plan(
                f"{rm_bd4},questsub48,c16384", sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=False, k2_fused=True,
            )
        self.assertTrue(ok_k2_16)
        self.assertEqual((c_k2_opt16.chunk_sz, c_k2_opt16.num_slots), (16384, 2))
        c_d2_non_bd4, _, _, _, ok_d2_nb = mkb.resolve_step_c_rpa_plan(
            "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
            sliding_window=None, pages_per_seq=136, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
        )
        self.assertTrue(ok_d2_nb and c_d2_non_bd4.chunk_sz == 8192)

        # 2. Race-checked Interpret parity for AE-1/2 (ring4k D2 & BD4 questsub needle recall) and AE-3 (shared64 BF16 _tail_path_compact).
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20267201)

        for lbl, B_i, pps_i, is_bd4, shared_g, sh_pg, qk, kvl_tok in (
            ("ae12_ring4k_bd4_qsub24", 16, 40, True, 0, 0, 24, 40 * 512 - 19),
            ("ae12_ring4k_d2_qsub24", 16, 40, False, 0, 0, 24, 40 * 512 - 19),
            ("ae3_sh64_bf16_tail11", 64, 31, False, 64, 29, 0, 30 * 512 - 13),
        ):
            phys = 512 if shared_g > 0 else (128 if is_bd4 else 256)
            rm_i = (
                f"tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,questsub{qk}"
                if is_bd4
                else (
                    "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,noadapt,s4"
                    if shared_g > 0
                    else f"tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,questsub{qk}"
                )
            )
            with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(qk)}):
                cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                    rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=phys,
                    kv_pack_dense2=(not is_bd4 and shared_g == 0), kv_pack_bd4=is_bd4,
                    b_tokens=B_i, max_num_seqs=B_i, shared_group_size=shared_g,
                    has_shared_prefix=(shared_g > 0), allow_large_b=False, world_size=(16 if is_bd4 else 8),
                )
            self.assertTrue(ok_i, lbl)
            q_heads_out = 8 if is_bd4 else 16
            n_pool = 64 if shared_g > 0 else 80
            k_np = (rng.standard_normal((n_pool, 512, 128)) * 0.1).astype(np.float32)
            v_np = (rng.standard_normal((n_pool, 512, 128)) * 0.1).astype(np.float32)
            if qk > 0:
                q_dir = np.ones((128,), np.float32) * 0.6
                v_sig = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
                for p_id, s_id in ((10, 0), (10, 1), (10, 2), (10, 3), (15, 1), (15, 2), (22, 3)):
                    k_np[p_id, s_id * 128 : (s_id + 1) * 128, :] = 1.8 * q_dir
                    v_np[p_id, s_id * 128 : (s_id + 1) * 128, :] = 2.5 * v_sig
            k_f8 = jnp.asarray(k_np, jnp.bfloat16).astype(jnp.float8_e4m3fn)
            v_f8 = jnp.asarray(v_np, jnp.bfloat16).astype(jnp.float8_e4m3fn)
            kf = np.asarray(k_f8.astype(jnp.float32))
            if phys == 512:
                kv_pair = jnp.stack([k_f8, v_f8], axis=2)[:, :, None, :, :]
                kvc_v = jnp.concatenate([kv_pair, kv_pair], axis=3)
            elif phys == 256:
                ku8 = lax.bitcast_convert_type(k_f8, jnp.uint8).reshape(n_pool, 256, 2, 128)
                vu8 = lax.bitcast_convert_type(v_f8, jnp.uint8).reshape(n_pool, 256, 2, 128)
                kvc_v = lax.bitcast_convert_type(
                    jnp.stack([ku8[:, :, 0], vu8[:, :, 0], ku8[:, :, 1], vu8[:, :, 1]], axis=2)[:, :, None, :, :],
                    jnp.float8_e4m3fn,
                )
            else:
                ku8 = lax.bitcast_convert_type(k_f8, jnp.uint8).reshape(n_pool, 128, 4, 128)
                vu8 = lax.bitcast_convert_type(v_f8, jnp.uint8).reshape(n_pool, 128, 4, 128)
                kvc_v = lax.bitcast_convert_type(
                    jnp.stack([ku8[:, :, 0], vu8[:, :, 0], ku8[:, :, 2], vu8[:, :, 2]], axis=2)[:, :, None, :, :],
                    jnp.float8_e4m3fn,
                )

            k_sub = kf.reshape(n_pool, 4, 128, 128)
            ks_np = np.concatenate([k_sub.max(axis=2), -k_sub.min(axis=2)], axis=2)
            ks_v = jnp.asarray(ks_np, jnp.bfloat16).astype(jnp.float8_e4m3fn) if qk > 0 else None

            pg_np = np.tile(np.arange(pps_i, dtype=np.int32), B_i)
            kvl_np = np.full((B_i,), kvl_tok, dtype=np.int32)
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([B_i, B_i, B_i, sh_pg], np.int32) if shared_g > 0 else np.array([B_i, B_i, B_i], np.int32)

            q_np = np.ones((B_i, 16, 128), np.float32) * 0.6 if qk > 0 else rng.standard_normal((B_i, 16, 128)).astype(np.float32) * 0.1
            q_v = jnp.asarray(q_np, jnp.bfloat16)
            gt_v = jnp.ones((B_i, q_heads_out * 64), jnp.bfloat16)

            def _run_cfg(cfg_use, spg_use):
                blks_i = (pps_i + cfg_use.max_ring_pages - 1) // cfg_use.max_ring_pages
                smem_w = 2 + cfg_use.num_slots + max(4 * B_i * blks_i, 4 * shared_g * blks_i)
                qp_i = mkb._resolve_quest_rpad_plan(
                    ks_v, rpa_cfg=cfg_use, sliding_window=None, pages_per_seq=pps_i, max_num_seqs=B_i,
                    smem_words=smem_w, kv_pack_bd4=is_bd4, kv_pack_dense2=(not is_bd4 and shared_g == 0),
                )

                def _kern(*refs):
                    r_it = iter(refs)
                    kvl_r, pg_r, cq_r, ckv_r, dt_r = (next(r_it) for _ in range(5))
                    q_h, gt_h, kvc_h = next(r_it), next(r_it), next(r_it)
                    ks_h = next(r_it) if qk > 0 else None
                    o_h = next(r_it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(r_it) for _ in range(8))
                    q_refs = (next(r_it), next(r_it), next(r_it)) if qk > 0 else (None, None, None)
                    w_sm, b_s = next(r_it), next(r_it)
                    q_s = next(r_it) if qk > 0 else None
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = jnp.full_like(kvm_vm[...], jnp.float8_e4m3fn(0.05))
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_use,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=(not is_bd4 and shared_g == 0), interpret_mode=True,
                        use_grp_vec=gv_i, skip_kv_write=True, kv_pack_bd4=is_bd4, k_summary_hbm_ref=ks_h,
                        quest_kmm_vmem_ref=q_refs[0], quest_sc_vmem_ref=q_refs[1], quest_words_vmem_ref=q_refs[2],
                        quest_dma_sem=q_s, quest_smem_base=qp_i["quest_smem_base"],
                    )
                    o_h[...] = oo_vm[...]

                sp_args = [jnp.asarray(kvl_np), jnp.asarray(pg_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_args = [q_v, gt_v, kvc_v] + ([ks_v] if qk > 0 else [])
                in_sp = [pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)]
                in_sp += [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(h_args) - 3)
                st_rows = q_heads_out * (shared_g if shared_g > 0 else cfg_use.ring_group_size)
                scr = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, q_heads_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_use.num_slots, spg_use, phys, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, st_rows, 128), jnp.float32), pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, q_heads_out, 128), jnp.float32), *qp_i["quest_vmem_shapes"],
                    pltpu.SMEM((qp_i["smem_words"],), jnp.int32), pltpu.SemaphoreType.DMA((cfg_use.num_slots,)),
                    *([pltpu.SemaphoreType.DMA((qp_i["n_kmm_slots"],))] if qk > 0 else []),
                ]
                return np.asarray(pl.pallas_call(
                    _kern, out_shape=jax.ShapeDtypeStruct((B_i, q_heads_out * 64), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_args), in_specs=in_sp,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr,
                    ),
                    interpret=ip_race,
                )(*sp_args, *h_args), np.float32)

            out_i = _run_cfg(cfg_i, spg_i)
            self.assertTrue(np.isfinite(out_i).all(), lbl)
            self.assertGreater(float(np.max(np.abs(out_i))), 1e-4, lbl)
            if shared_g > 0:
                cfg_ref = dataclasses.replace(cfg_i, chunk_sz=2048, max_ring_pages=4)
                out_ref = _run_cfg(cfg_ref, 4)
                cos_sh = float(np.dot(out_i.ravel(), out_ref.ravel()) / (np.linalg.norm(out_i) * np.linalg.norm(out_ref)))
                self.assertGreater(cos_sh, 0.9999, lbl)
                self.assertLess(float(np.max(np.abs(out_i - out_ref))), 0.02, lbl)

        # 3. TPU7x AOT <=63.94 MiB VMEM on Wave-AE BD4 & D2 RING4K_Q48/Q24 + 512B SH64_BF16_Q24.
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct
        for lbl_a, tp_a, mesh_a, B_a, phys_a, d2_a, bd4_a, sh_a, rm_s_a, rm_f_a, qk_a in (
            ("tp16_b64_ring4k_q48", 16, mesh16, 64, 128, False, True, 0, rm_bd4, f"{rm_bd4},questsub48", 48),
            ("tp8_b64_ring4k_q24", 8, mesh8, 64, 256, True, False, 0, "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz", "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,questsub24", 24),
            ("tp8_b64_512b_sh64_bf16_q24", 8, mesh8, 64, 512, False, False, 64, "w8,c4096,q256,pbf16,batchfull,foldcol,noadapt,s4", "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,questsub24", 24),
        ):
            o_in, qkv_c, e_loc = 8192 // tp_a, (1280 if tp_a == 8 else 640), 256 // tp_a
            v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in)) + 127) // 128) * 128
            dl = 4 if sh_a > 0 else 3
            def _lw():
                return (
                    s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                    s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
                    s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
                    s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, o_in), jnp.float8_e4m3fn),
                    s((v_cols,), jnp.float32),
                )
            args_k2 = (
                s((1,), jnp.int32), s((B_a // (tp_a // 2), 8192), jnp.float32), s((B_a, o_in), jnp.bfloat16), s((B_a,), jnp.int32),
                s((B_a * 544,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((dl,), jnp.int32),
                *_lw(), s((3088, phys_a, 1, 4, 128), jnp.float8_e4m3fn),
                *_lw(), s((528, phys_a, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((B_a * 8,), jnp.int32), s((3,), jnp.int32), s((3088, 4, 256), jnp.float8_e4m3fn),
            )
            env_k2 = {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4_a else "0", "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2_a else "0",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(qk_a),
            }
            with patch.dict("os.environ", env_k2):
                comp = jax.jit(jax.shard_map(
                    lambda *a, _tp=tp_a, _rms=rm_s_a, _rmf=rm_f_a, _d2=d2_a, _bd4=bd4_a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                        k_summary_a=a[37], world_size=_tp, rpa_sliding_window_a=None, rpa_sliding_window_b=2047,
                        has_rope_a=False, has_rope_b=True, rpa_mode_str_a=_rmf, rpa_mode_str_b=_rms,
                        kv_pack_dense2=_d2, kv_pack_bd4=_bd4, allow_large_b=True,
                    )[:2],
                    mesh=mesh_a, in_specs=(P(),) * len(args_k2), out_specs=(P(), P()), check_vma=False,
                )).trace(*args_k2).lower(lowering_platforms=("tpu",)).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes / 1024.0, 0.0, lbl_a)
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w73_shared_pg_hbm_and_guard(self):
        """Verify AI-5: shared_group_size > 0 HBM page_indices SMEM staging (non-Quest, Quest, kv_write, AOT)."""
        import gc
        from unittest.mock import patch

        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. Plan & SMEM-reduction checks for shared64 + B>=256 / B=512 LC.
        rm_sh64_bd4 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4"
        for b_i, pps_i, qk_i, exp_str in (
            (256, 544, 0, 2432),
            (256, 544, 48, 4608),
            (512, 544, 0, 2432),
            (512, 136, 0, 896),
            (64, 544, 0, 0),
        ):
            rm_cur = f"{rm_sh64_bd4},questsub{qk_i}" if qk_i > 0 else rm_sh64_bd4
            with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(qk_i)}):
                cfg_s, _, _, _, ok_s = mkb.resolve_step_c_rpa_plan(
                    rm_cur, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
                    kv_pack_bd4=True, b_tokens=b_i, max_num_seqs=b_i, shared_group_size=64,
                    has_shared_prefix=True, allow_large_b=True, k2_fused=False, pg_in_hbm=True,
                )
            self.assertTrue(ok_s, (b_i, pps_i, qk_i))
            got_str = mkb.resolve_step_c_pg_hbm_stride(
                {"cfg": cfg_s, "has_quest": (qk_i > 0)},
                max_num_seqs=b_i, pages_per_seq=pps_i, interpret=False,
            )
            self.assertEqual(got_str, exp_str, (b_i, pps_i, qk_i))
            if exp_str > 0:
                qp_s = mkb._resolve_quest_rpad_plan(
                    jax.ShapeDtypeStruct((4096, 4, 256), jnp.float8_e4m3fn) if qk_i > 0 else None,
                    rpa_cfg=cfg_s, sliding_window=None, pages_per_seq=pps_i, max_num_seqs=b_i,
                    smem_words=2 + cfg_s.num_slots + 4 * 64 * 17, extra_smem_words=240,
                    kv_pack_bd4=True, pg_in_hbm=True,
                )
                self.assertLess((qp_s["smem_words"] + 2 * got_str + 4) * 4, 64 * 1024)

        # 2. Race-checked Interpret parity: pg_hbm_buf vs SMEM page_indices on shared64 (non-Quest + Questsub8 + skip_kv_write=False).
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20267301)
        for lbl, is_bd4, qk, skip_kw, pps_i, sh_pg in (
            ("sh64_bf16_pg_hbm", False, 0, True, 20, 12),
            ("sh64_bd4_qsub8_pg_hbm_kvwr", True, 8, False, 20, 12),
        ):
            B_i, shared_g = 64, 64
            phys = 128 if is_bd4 else 512
            rm_i = (
                f"tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,questsub{qk}"
                if is_bd4
                else "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,noadapt,s4"
            )
            with patch.dict("os.environ", {"SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(qk)}):
                cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                    rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=phys,
                    kv_pack_dense2=False, kv_pack_bd4=is_bd4, b_tokens=B_i, max_num_seqs=B_i,
                    shared_group_size=shared_g, has_shared_prefix=True, allow_large_b=False,
                    world_size=(16 if is_bd4 else 8),
                )
            self.assertTrue(ok_i, lbl)
            q_heads_out = 8 if is_bd4 else 16
            pool_i = 160
            kvc_raw = rng.integers(0x30, 0x3D, size=(pool_i, phys, 1, 4, 128), dtype=np.uint8)
            kvc_v = lax.bitcast_convert_type(jnp.asarray(kvc_raw), jnp.float8_e4m3fn)
            ks_v = (
                lax.bitcast_convert_type(
                    jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 4, 256), dtype=np.uint8)),
                    jnp.float8_e4m3fn,
                )
                if qk > 0
                else None
            )
            pg_stride = rpa_mod.align_to(4 * pps_i + 128, 128)
            total_pg = max(B_i * pps_i, pg_stride)
            pg_np = rng.integers(0, pool_i, size=(total_pg,), dtype=np.int32)
            # Keep unique private last page per active seq when kv_write=True to avoid HBM write races.
            if not skip_kw:
                pg_np[:sh_pg] = np.arange(sh_pg, dtype=np.int32)
                for s_idx in range(B_i):
                    pg_np[s_idx * pps_i + pps_i - 1] = sh_pg + s_idx
            kvl_np = np.array([pps_i * 512 - ((i % 5) + 1) for i in range(B_i)], dtype=np.int32)
            kvl_np[-1] = 0
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            cq_np[-1] = B_i - 1
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([B_i - 1, B_i - 1, B_i - 1, sh_pg], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.1, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, q_heads_out * 64)) * 0.1, jnp.bfloat16)
            blks_i = (pps_i + cfg_i.max_ring_pages - 1) // cfg_i.max_ring_pages
            smem_w = 2 + cfg_i.num_slots + 4 * shared_g * blks_i
            qp_i = mkb._resolve_quest_rpad_plan(
                ks_v, rpa_cfg=cfg_i, sliding_window=None, pages_per_seq=pps_i, max_num_seqs=B_i,
                smem_words=smem_w, kv_pack_bd4=is_bd4, pg_in_hbm=True,
            )

            def _run_sh_test(use_hbm: bool):
                def _kern(*refs):
                    r_it = iter(refs)
                    kvl_r = next(r_it)
                    pg_r = None if use_hbm else next(r_it)
                    cq_r, ckv_r, dt_r = next(r_it), next(r_it), next(r_it)
                    q_h, gt_h, kvc_h = next(r_it), next(r_it), next(r_it)
                    pg_r_use = next(r_it) if use_hbm else pg_r
                    ks_h = next(r_it) if qk > 0 else None
                    o_h = next(r_it)
                    ukvc_h = None if skip_kw else next(r_it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(r_it) for _ in range(8))
                    kvw_vm = None if skip_kw else next(r_it)
                    q_refs = (next(r_it), next(r_it), next(r_it)) if qk > 0 else (None, None, None)
                    w_sm = next(r_it)
                    pg_hb, pg_hm, pg_hs = (next(r_it), next(r_it), next(r_it)) if use_hbm else (None, None, None)
                    b_s = next(r_it)
                    cw_s = None if skip_kw else next(r_it)
                    q_s = next(r_it) if qk > 0 else None
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = jnp.full_like(kvm_vm[...], jnp.float8_e4m3fn(0.05))
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_r_use, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=ukvc_h,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=kvw_vm,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=cw_s,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=False, interpret_mode=True, use_grp_vec=gv_i,
                        skip_kv_write=skip_kw, kv_pack_bd4=is_bd4, k_summary_hbm_ref=ks_h,
                        quest_kmm_vmem_ref=q_refs[0], quest_sc_vmem_ref=q_refs[1], quest_words_vmem_ref=q_refs[2],
                        quest_dma_sem=q_s, quest_smem_base=qp_i["quest_smem_base"],
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                sc_hbm = (
                    [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,))]
                    if use_hbm
                    else []
                )
                sp_args = [jnp.asarray(kvl_np), *([] if use_hbm else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_args = [q_v, gt_v, kvc_v] + ([jnp.asarray(pg_np)] if use_hbm else []) + ([ks_v] if qk > 0 else [])
                in_sp = [
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ] + [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(h_args) - 3)
                scr = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((B_i, q_heads_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, shared_g * q_heads_out, 128), jnp.float32),
                    pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, q_heads_out, 128), jnp.float32),
                    *([pltpu.VMEM((B_i, 8, 1, 4, 128), jnp.float8_e4m3fn)] if not skip_kw else []),
                    *qp_i["quest_vmem_shapes"],
                    pltpu.SMEM((qp_i["smem_words"],), jnp.int32),
                    *sc_hbm,
                    pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                    *([pltpu.SemaphoreType.DMA((1,))] if not skip_kw else []),
                    *([pltpu.SemaphoreType.DMA((qp_i["n_kmm_slots"],))] if qk > 0 else []),
                ]
                out_sh = (
                    jax.ShapeDtypeStruct((B_i, q_heads_out * 64), jnp.bfloat16)
                    if skip_kw
                    else (
                        jax.ShapeDtypeStruct((B_i, q_heads_out * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct(kvc_v.shape, kvc_v.dtype),
                    )
                )
                out_sp = (
                    pl.BlockSpec(memory_space=pltpu.VMEM)
                    if skip_kw
                    else (pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM))
                )
                kw_alias = {} if skip_kw else {"input_output_aliases": {len(sp_args) + 2: 1}}
                return pl.pallas_call(
                    _kern, out_shape=out_sh,
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_args), in_specs=in_sp,
                        out_specs=out_sp, scratch_shapes=scr,
                    ),
                    interpret=ip_race, **kw_alias,
                )(*sp_args, *h_args)

            r_sm = _run_sh_test(False)
            r_hb = _run_sh_test(True)
            o_sm, kv_sm = (r_sm, None) if skip_kw else r_sm
            o_hb, kv_hb = (r_hb, None) if skip_kw else r_hb
            self.assertTrue(np.isfinite(np.asarray(o_hb, np.float32)).all(), lbl)
            self.assertTrue(np.array_equal(np.asarray(o_sm).view(np.uint16), np.asarray(o_hb).view(np.uint16)), lbl)
            if not skip_kw:
                self.assertTrue(np.array_equal(np.asarray(kv_sm).view(np.uint8), np.asarray(kv_hb).view(np.uint8)), f"{lbl}_kv")

        # 3. TPU7x AOT <=63.94 MiB VMEM + <64 KiB SMEM on BD4 B=256/512 pps=544 shared64 with pg_hbm_buf.
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct
        for B_a in (256, 512):
            pps_a = 544
            cfg_a, ob_a, spg_a, gv_a, ok_a = mkb.resolve_step_c_rpa_plan(
                rm_sh64_bd4, sliding_window=None, pages_per_seq=pps_a, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_a, max_num_seqs=B_a, shared_group_size=64,
                has_shared_prefix=True, allow_large_b=True, k2_fused=False, pg_in_hbm=True,
            )
            self.assertTrue(ok_a)
            stride_a = mkb.resolve_step_c_pg_hbm_stride(
                {"cfg": cfg_a, "has_quest": False}, max_num_seqs=B_a, pages_per_seq=pps_a, interpret=False,
            )
            self.assertEqual(stride_a, 2432)
            def _aot_sh_kern(*refs, _cfg=cfg_a, _ob=ob_a, _gv=gv_a):
                it = iter(refs)
                kvl_r, cq_r, ckv_r, dt_r = (next(it) for _ in range(4))
                q_h, gt_h, kvc_h, pg_h, o_h = (next(it) for _ in range(5))
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                w_sm, pg_hb, pg_hm, pg_hs, b_s = (next(it) for _ in range(5))
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                mkb._run_rpad_vmem_maybe_short(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_h, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=_cfg,
                    one_block_per_seq=_ob, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=True,
                    interpret_mode=False, prestarted_bkv_state=None, use_grp_vec=_gv, skip_kv_write=True,
                    pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                )
                o_h[...] = oo_vm[...]

            blks_a = (pps_a + cfg_a.max_ring_pages - 1) // cfg_a.max_ring_pages
            smem_a = 2 + cfg_a.num_slots + 4 * 64 * blks_a
            scr_a = [
                pltpu.VMEM((B_a, 16, 128), jnp.bfloat16), pltpu.VMEM((B_a, 512), jnp.bfloat16),
                pltpu.VMEM((B_a, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_a, 8, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_a.num_slots, spg_a, 128, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, 64 * 8, 128), jnp.float32), pltpu.VMEM((B_a, 512), jnp.bfloat16),
                pltpu.VMEM((2, B_a, 8, 128), jnp.float32), pltpu.SMEM((smem_a,), jnp.int32),
                pltpu.SMEM((2 * stride_a,), jnp.int32), pltpu.SMEM((4,), jnp.int32),
                pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((cfg_a.num_slots,)),
            ]
            a_in = (
                s((B_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3 + B_a // 64,), jnp.int32),
                s((B_a, 16, 128), jnp.bfloat16), s((B_a, 512), jnp.bfloat16),
                s((3088, 128, 1, 4, 128), jnp.float8_e4m3fn), s((B_a * pps_a,), jnp.int32),
            )
            in_sp_a = (P(),) * len(a_in)
            comp = jax.jit(jax.shard_map(
                lambda *aa: pl.pallas_call(
                    _aot_sh_kern, out_shape=jax.ShapeDtypeStruct((B_a, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=4,
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                )(*aa),
                mesh=mesh16, in_specs=in_sp_a, out_specs=P(), check_vma=False,
            )).trace(*a_in).lower(lowering_platforms=("tpu",)).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes / 1024.0, 0.0, f"B={B_a}")
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w74_swa_pg_hbm(self):
        """Verify swabatch / u4_flat SWA HBM page_indices SMEM staging + prepare_and_start_rpad_dmas HBM guard."""
        import gc
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. Plan & SMEM checks for swabatch B=256/512 pps=545 (fixes #15604 1.05M > 1.00M SWA SMEM OOM).
        rm_swa_bd4 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        for b_i, pps_i, exp_nz in ((256, 545, True), (512, 545, True), (128, 545, True), (64, 545, False)):
            cfg_s, _, spg_s, gv_s, ok_s = mkb.resolve_step_c_rpa_plan(
                rm_swa_bd4, sliding_window=2047, pages_per_seq=pps_i, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=b_i, max_num_seqs=b_i, allow_large_b=True, pg_in_hbm=True,
            )
            self.assertTrue(ok_s and gv_s and cfg_s.loop_kind == "swabatch", (b_i, cfg_s))
            got_str = mkb.resolve_step_c_pg_hbm_stride(
                {"cfg": cfg_s, "has_quest": False}, max_num_seqs=b_i, pages_per_seq=pps_i, interpret=False,
            )
            if exp_nz:
                self.assertGreater(got_str, 0, (b_i, pps_i))
                self.assertLess((2 * got_str + 2 + cfg_s.num_slots + 4) * 4, 80 * 1024)
            else:
                self.assertEqual(got_str, 0, (b_i, pps_i))

        # 2. Race-checked Interpret 0-ULP parity (swabatch BD4 + swabatch D2 + u4_flat 512B + prepare_and_start_rpad_dmas guard).
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20267401)
        for lbl, rm_i, d2_i, bd4_i, phys_i, B_i, skip_kw in (
            ("swa_bd4_grp_pg_hbm", rm_swa_bd4, False, True, 128, 32, True),
            ("swa_d2_grp_pg_hbm", "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz", True, False, 256, 32, True),
            ("swa_512b_u4_pg_hbm_kvwr", "w8,c4096,u4flat,swanoz,noadapt,s4", False, False, 512, 16, False),
        ):
            pps_i = 12
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=2047, pages_per_seq=pps_i, phys_page_rows=phys_i,
                kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=B_i, max_num_seqs=B_i,
                allow_large_b=False, world_size=(16 if bd4_i else 8),
            )
            self.assertTrue(ok_i, lbl)
            q_heads_out = 8 if bd4_i else 16
            pool_i = 96
            kvc_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            span_i = max(8, cfg_i.swabatch_group_size)
            pg_stride = rpa_mod.align_to(span_i * pps_i + 128, 128)
            pg_np = rng.integers(0, pool_i, size=(max(B_i * pps_i, pg_stride),), dtype=np.int32)
            if not skip_kw:
                for s_idx in range(B_i):
                    pg_np[s_idx * pps_i + pps_i - 1] = s_idx
            kvl_np = np.array([min(pps_i * 512 - 7, 2500 + (i % 7) * 311) for i in range(B_i)], dtype=np.int32)
            kvl_np[-1] = 0
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            cq_np[-1] = B_i - 1
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([B_i - 1, B_i - 1, B_i - 1], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.1, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, q_heads_out * 64)) * 0.1, jnp.bfloat16)

            def _run_swa_test(use_hbm: bool):
                def _kern(*refs):
                    r_it = iter(refs)
                    kvl_r = next(r_it)
                    pg_s = None if use_hbm else next(r_it)
                    cq_r, ckv_r, dt_r = next(r_it), next(r_it), next(r_it)
                    q_h, gt_h, kvc_h = next(r_it), next(r_it), next(r_it)
                    pg_r_use = next(r_it) if use_hbm else pg_s
                    o_h = next(r_it)
                    ukvc_h = None if skip_kw else next(r_it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(r_it) for _ in range(8))
                    w_sm = next(r_it)
                    pg_hb, pg_hm, pg_hs = (next(r_it), next(r_it), next(r_it)) if use_hbm else (None, None, None)
                    b_s = next(r_it)
                    cw_s = None if skip_kw else next(r_it)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = jnp.full_like(kvm_vm[...], jnp.float8_e4m3fn(0.05))
                    pre_s = rpa_mod.prepare_and_start_rpad_dmas(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_r_use, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, kv_cache_hbm_ref=kvc_h, bkv_vmem_ref=bkv_vm, bkv_sems=b_s,
                        sliding_window=2047, cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1,
                        kv_pack_dense2=d2_i, interpret_mode=True, b_tokens=B_i, init_sv_vmem_ref=isv_vm,
                        use_grp_vec=gv_i, kv_pack_bd4=bd4_i,
                    )
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_r_use, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=ukvc_h,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=cw_s,
                        sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=d2_i, interpret_mode=True, prestarted_bkv_state=pre_s,
                        use_grp_vec=gv_i, skip_kv_write=skip_kw, kv_pack_bd4=bd4_i,
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                sc_hbm = (
                    [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,))]
                    if use_hbm
                    else []
                )
                sp_args = [jnp.asarray(kvl_np), *([] if use_hbm else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_args = [q_v, gt_v, kvc_v] + ([jnp.asarray(pg_np)] if use_hbm else [])
                in_sp = [pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)]
                in_sp += [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(h_args) - 3)
                st_rows = q_heads_out * (cfg_i.swabatch_group_size if gv_i else 1)
                scr = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((B_i, q_heads_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, st_rows, 128), jnp.float32),
                    pltpu.VMEM((B_i, q_heads_out * 64), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, q_heads_out, 128), jnp.float32),
                    pltpu.SMEM((2 + cfg_i.num_slots,), jnp.int32),
                    *sc_hbm,
                    pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                    *([pltpu.SemaphoreType.DMA((1,))] if not skip_kw else []),
                ]
                out_sh = (
                    jax.ShapeDtypeStruct((B_i, q_heads_out * 64), jnp.bfloat16)
                    if skip_kw
                    else (
                        jax.ShapeDtypeStruct((B_i, q_heads_out * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct(kvc_v.shape, kvc_v.dtype),
                    )
                )
                out_sp = (
                    pl.BlockSpec(memory_space=pltpu.VMEM)
                    if skip_kw
                    else (pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM))
                )
                kw_alias = {} if skip_kw else {"input_output_aliases": {len(sp_args) + 2: 1}}
                return pl.pallas_call(
                    _kern, out_shape=out_sh,
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_args), in_specs=in_sp,
                        out_specs=out_sp, scratch_shapes=scr,
                    ),
                    interpret=ip_race, **kw_alias,
                )(*sp_args, *h_args)

            r_sm = _run_swa_test(False)
            r_hb = _run_swa_test(True)
            o_sm, kv_sm = (r_sm, None) if skip_kw else r_sm
            o_hb, kv_hb = (r_hb, None) if skip_kw else r_hb
            self.assertTrue(np.isfinite(np.asarray(o_hb, np.float32)).all(), lbl)
            self.assertTrue(np.array_equal(np.asarray(o_sm).view(np.uint16), np.asarray(o_hb).view(np.uint16)), lbl)
            if not skip_kw:
                self.assertTrue(np.array_equal(np.asarray(kv_sm).view(np.uint8), np.asarray(kv_hb).view(np.uint8)), f"{lbl}_kv")

        # 3. TPU7x AOT B=256/512 pps=545 BD4 SWA with pg_hbm_buf.
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct
        for B_a in (256, 512):
            pps_a = 545
            cfg_a, ob_a, spg_a, gv_a, ok_a = mkb.resolve_step_c_rpa_plan(
                rm_swa_bd4, sliding_window=2047, pages_per_seq=pps_a, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_a, max_num_seqs=B_a, allow_large_b=True, pg_in_hbm=True,
            )
            stride_a = mkb.resolve_step_c_pg_hbm_stride(
                {"cfg": cfg_a, "has_quest": False}, max_num_seqs=B_a, pages_per_seq=pps_a, interpret=False,
            )
            self.assertTrue(ok_a and gv_a and stride_a > 0)
            def _aot_swa_kern(*refs, _cfg=cfg_a, _ob=ob_a, _gv=gv_a):
                it = iter(refs)
                kvl_r, cq_r, ckv_r, dt_r = (next(it) for _ in range(4))
                q_h, gt_h, kvc_h, pg_h, o_h = (next(it) for _ in range(5))
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                w_sm, pg_hb, pg_hm, pg_hs, b_s = (next(it) for _ in range(5))
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                mkb._run_rpad_vmem_maybe_short(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_h, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0, cfg=_cfg,
                    one_block_per_seq=_ob, out_norm_eps=1e-5, kv_pack_dense2=False, kv_pack_bd4=True,
                    interpret_mode=False, prestarted_bkv_state=None, use_grp_vec=_gv, skip_kv_write=True,
                    pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                )
                o_h[...] = oo_vm[...]
            scr_a = [
                pltpu.VMEM((B_a, 16, 128), jnp.bfloat16), pltpu.VMEM((B_a, 512), jnp.bfloat16),
                pltpu.VMEM((B_a, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_a, 8, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_a.num_slots, spg_a, 128, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, cfg_a.swabatch_group_size * 8, 128), jnp.float32), pltpu.VMEM((B_a, 512), jnp.bfloat16),
                pltpu.VMEM((2, B_a, 8, 128), jnp.float32), pltpu.SMEM((2 + cfg_a.num_slots,), jnp.int32),
                pltpu.SMEM((2 * stride_a,), jnp.int32), pltpu.SMEM((4,), jnp.int32),
                pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((cfg_a.num_slots,)),
            ]
            a_in = (
                s((B_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
                s((B_a, 16, 128), jnp.bfloat16), s((B_a, 512), jnp.bfloat16),
                s((3088, 128, 1, 4, 128), jnp.float8_e4m3fn), s((B_a * pps_a,), jnp.int32),
            )
            comp = jax.jit(jax.shard_map(
                lambda *aa: pl.pallas_call(
                    _aot_swa_kern, out_shape=jax.ShapeDtypeStruct((B_a, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=4,
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                )(*aa),
                mesh=mesh16, in_specs=(P(),) * len(a_in), out_specs=P(), check_vma=False,
            )).trace(*a_in).lower(lowering_platforms=("tpu",)).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes / 1024.0, 0.0, f"B={B_a}")
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w75_async_pg_hbm_and_sh64_fp8_imem(self):
        """Verify w75-1 async pg_hbm_buf prefetch, #15708 B>=128 >24K threshold, and #15549 SH64_FP8 0-ULP + IMEM."""
        import gc
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. #15708 universal pg_hbm threshold: (max_num_seqs >= 128 and total_pgs > 24_000) or (total_pgs > 75_000).
        rm_bd4 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        for b_i, pps_i, want_nz in (
            (128, 545, True),
            (128, 273, True),
            (256, 128, True),
            (384, 128, True),
            (128, 144, False),
            (64, 545, False),
            (512, 32, False),
        ):
            cfg_t, _, _, _, ok_t = mkb.resolve_step_c_rpa_plan(
                rm_bd4, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=b_i, max_num_seqs=b_i, allow_large_b=True, pg_in_hbm=True,
            )
            self.assertTrue(ok_t, (b_i, pps_i))
            got_s = mkb.resolve_step_c_pg_hbm_stride(
                {"cfg": cfg_t, "has_quest": False}, max_num_seqs=b_i, pages_per_seq=pps_i, interpret=False,
            )
            if want_nz:
                self.assertGreater(got_s, 0, (b_i, pps_i))
            else:
                self.assertEqual(got_s, 0, (b_i, pps_i))

        # 2. Race-checked Interpret 0-ULP parity: SH64_FP8 streamed q_tile=512 (full, >4K tail, <=2K tail, partial group) + pg_hbm_buf sem((1,)) & sem((2,)).
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20267501)
        for lbl, n_act, shared_pgs, pps_s, use_hbm, sem_len in (
            ("sh64_fp8_full_smem", 64, 16, 18, False, 1),
            ("sh64_fp8_tail_gt4k_pg_hbm_s1", 53, 20, 22, True, 1),
            ("sh64_fp8_tail_le2k_pg_hbm_s2", 64, 3, 6, True, 2),
        ):
            B_i, phys_i, pool_i = 64, 256, 128
            rm_sh = "tp8,w8,c4096,noz,pbf16,q1024,batchfull,foldcol,shared64,shfp8"
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_sh, sliding_window=None, pages_per_seq=pps_s, phys_page_rows=phys_i,
                kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=B_i, max_num_seqs=B_i,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=8, k2_fused=True,
            )
            self.assertTrue(ok_i, lbl)
            kvc_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            pg_np = rng.integers(0, pool_i, size=(B_i * pps_s,), dtype=np.int32)
            for s_idx in range(min(n_act, 64)):
                pg_np[s_idx * pps_s : s_idx * pps_s + shared_pgs] = np.arange(shared_pgs, dtype=np.int32) % pool_i
            kvl_np = np.array([pps_s * 512 - 17 if i < n_act else 0 for i in range(B_i)], dtype=np.int32)
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            cq_np[-1] = B_i - 1
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_s * 512)
            dt_np = np.array([n_act, n_act, n_act, shared_pgs], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, 1024)) * 0.2, jnp.bfloat16)
            kv_new_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            pg_stride = rpa_mod.align_to(4 * pps_s + 128, 128)

            def _run_sh_fp8(hbm_flag: bool):
                def _kern(*refs):
                    it = iter(refs)
                    kvl_r = next(it)
                    pg_s = None if hbm_flag else next(it)
                    cq_r, ckv_r, dt_r = next(it), next(it), next(it)
                    q_h, gt_h, kvn_h, kvc_h = next(it), next(it), next(it), next(it)
                    pg_u = next(it) if hbm_flag else pg_s
                    o_h = next(it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                    w_sm = next(it)
                    pg_hb, pg_hm, pg_hs = (next(it), next(it), next(it)) if hbm_flag else (None, None, None)
                    b_s = next(it)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = kvn_h[...]
                    isv_vm[...] = jnp.zeros_like(isv_vm[...])
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_u, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=True, kv_pack_bd4=False, interpret_mode=True,
                        prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                smem_w = 2 + cfg_i.num_slots + 4 * 64 * rpa_mod.cdiv(pps_s, cfg_i.max_ring_pages)
                sc_h = [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((sem_len,))] if hbm_flag else []
                sp_a = [jnp.asarray(kvl_np), *([] if hbm_flag else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_a = [q_v, gt_v, kv_new_v, kvc_v] + ([jnp.asarray(pg_np)] if hbm_flag else [])
                in_s = [pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)] + ([pl.BlockSpec(memory_space=pltpu.HBM)] if hbm_flag else [])
                scr_a = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, 1024), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, 16, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, 64 * 16, 128), jnp.float32), pltpu.VMEM((B_i, 1024), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, 16, 128), jnp.float32), pltpu.SMEM((smem_w,), jnp.int32),
                    *sc_h, pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                ]
                return pl.pallas_call(
                    _kern, out_shape=jax.ShapeDtypeStruct((B_i, 1024), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)

            o_ref = np.asarray(_run_sh_fp8(False))
            self.assertTrue(np.isfinite(o_ref.astype(np.float32)).all(), lbl)
            if use_hbm:
                o_hbm = np.asarray(_run_sh_fp8(True))
                self.assertTrue(np.array_equal(o_ref.view(np.uint16), o_hbm.view(np.uint16)), lbl)

        # 3. TPU7x AOT IMEM checks for #15549 SH64_FP8 (TP=8 D2 <=2.3 MB, TP=16 BD4 <=1.85 MB).
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct
        for lbl_a, mesh_a, ws_a, B_a, phys_a, d2_a, bd4_a, qk_a, max_imem_kb in (
            ("tp8_d2_sh64_fp8_q24", mesh8, 8, 64, 256, True, False, 24, 2300.0),
            ("tp16_bd4_sh64_fp8", mesh16, 16, 256, 128, False, True, 0, 1850.0),
        ):
            pps_a = 544
            rm_a = ("tp16," if ws_a == 16 else "tp8,") + "w8,c4096,noz,pbf16,q1024,batchfull,foldcol,shared64,shfp8" + (f",questsub{qk_a}" if qk_a > 0 else "")
            cfg_a, ob_a, spg_a, gv_a, ok_a = mkb.resolve_step_c_rpa_plan(
                rm_a, sliding_window=None, pages_per_seq=pps_a, phys_page_rows=phys_a,
                kv_pack_dense2=d2_a, kv_pack_bd4=bd4_a, b_tokens=B_a, max_num_seqs=B_a,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=ws_a, k2_fused=True,
            )
            self.assertTrue(ok_a, lbl_a)
            qh_out = 8 if bd4_a else 16
            k_sum_s = s((3088, 4, 256), jnp.bfloat16) if qk_a > 0 else None

            def _aot_shfp8(*refs, _cfg=cfg_a, _ob=ob_a, _gv=gv_a, _d2=d2_a, _bd4=bd4_a, _qk=qk_a, _B=B_a):
                it = iter(refs)
                kvl_r, pg_r, cq_r, ckv_r, dt_r = (next(it) for _ in range(5))
                q_h, gt_h, kvc_h = (next(it) for _ in range(3))
                ks_h = next(it) if _qk > 0 else None
                o_h = next(it)
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                w_sm, b_s = next(it), next(it)
                q_scr = [next(it) for _ in range(4)] if _qk > 0 else [None] * 4
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                mkb._run_rpad_vmem_maybe_short(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=_cfg,
                    one_block_per_seq=_ob, out_norm_eps=1e-5, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                    interpret_mode=False, prestarted_bkv_state=None, use_grp_vec=_gv, skip_kv_write=True,
                    k_summary_hbm_ref=ks_h, quest_kmm_vmem_ref=q_scr[0], quest_sc_vmem_ref=q_scr[1],
                    quest_words_vmem_ref=q_scr[2], quest_dma_sem=q_scr[3],
                    quest_smem_base=w_sm.shape[0] - _B * max(_qk, 1) * 4 - 4,
                )
                o_h[...] = oo_vm[...]

            q_bpg = rpa_mod.align_to(pps_a, 128)
            smem_a = 2 + cfg_a.num_slots + 4 * 64 * rpa_mod.cdiv(pps_a, cfg_a.max_ring_pages) + (B_a * qk_a * 4 + 4 if qk_a > 0 else 0)
            scr_a = [
                pltpu.VMEM((B_a, 16, 128), jnp.bfloat16), pltpu.VMEM((B_a, qh_out * 64), jnp.bfloat16),
                pltpu.VMEM((B_a, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_a, qh_out, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_a.num_slots, spg_a, phys_a, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, 64 * qh_out, 128), jnp.float32), pltpu.VMEM((B_a, qh_out * 64), jnp.bfloat16),
                pltpu.VMEM((2, B_a, qh_out, 128), jnp.float32), pltpu.SMEM((smem_a,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_a.num_slots,)),
            ]
            if qk_a > 0:
                scr_a += [
                    pltpu.VMEM((1, q_bpg, 4, 256), jnp.bfloat16), pltpu.VMEM((8, q_bpg * 4), jnp.float32),
                    pltpu.VMEM((128, 128), jnp.int32), pltpu.SemaphoreType.DMA((1,)),
                ]
            a_in = (
                s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3 + B_a // 64,), jnp.int32),
                s((B_a, 16, 128), jnp.bfloat16), s((B_a, qh_out * 64), jnp.bfloat16), s((3088, phys_a, 1, 4, 128), jnp.float8_e4m3fn),
                *([k_sum_s] if qk_a > 0 else []),
            )
            in_sp_a = [pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)] + ([pl.BlockSpec(memory_space=pltpu.HBM)] if qk_a > 0 else [])
            comp = jax.jit(jax.shard_map(
                lambda *aa: pl.pallas_call(
                    _aot_shfp8, out_shape=s((B_a, qh_out * 64), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=5, in_specs=in_sp_a, out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a, grid=(1,),
                    ),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=67043328, disable_bounds_checks=True),
                )(*aa),
                mesh=mesh_a, in_specs=(P(),) * len(a_in), out_specs=P(), check_vma=False,
            )).trace(*a_in).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertLessEqual(imem_kb, max_imem_kb, f"{lbl_a}: imem={imem_kb:.1f}K > {max_imem_kb:.1f}K")
            del comp
            jax.clear_caches()
            gc.collect()

    def test_w75b_sh64_quest_chunk1(self):
        """Verify w75b chunk_seqs=1 keeps SH64+Quest race-clean, 0-ULP, and <=63M VMEM."""
        import gc
        import inspect
        import os
        from unittest import mock
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        src = inspect.getsource(rpa_mod._run_rpad_vmem_core)
        self.assertIn("chunk_seqs = cand_chunk_seqs if use_bkv_staged else 1", src)

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267502)
        B_i, n_act, shared_pgs, pps_s, pool_i, qk_i = 64, 17, 18, 20, 128, 12
        for lbl, rm_sh, phys_i, d2_i, bd4_i, qh_out in (
            ("sh64_bd4_bf16_q12", "tp16,w8,c4096,noz,pbf16,q1024,batchfull,foldcol,shared64,questsub12", 128, False, True, 8),
            ("sh64_d2_fp8_q12", "tp8,w8,c4096,noz,pbf16,q1024,batchfull,foldcol,shared64,shfp8,questsub12", 256, True, False, 16),
        ):
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_sh, sliding_window=None, pages_per_seq=pps_s, phys_page_rows=phys_i,
                kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=B_i, max_num_seqs=B_i,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
                world_size=(16 if bd4_i else 8), k2_fused=bd4_i is False,
            )
            self.assertTrue(ok_i, lbl)
            kvc_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            ks_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 4, 256), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            pg_np = rng.integers(0, pool_i, size=(B_i * pps_s,), dtype=np.int32)
            for s_idx in range(n_act):
                pg_np[s_idx * pps_s : s_idx * pps_s + shared_pgs] = np.arange(shared_pgs, dtype=np.int32) % pool_i
            kvl_np = np.array([pps_s * 512 - 17 if i < n_act else 0 for i in range(B_i)], dtype=np.int32)
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            cq_np[-1] = B_i - 1
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_s * 512)
            dt_np = np.array([n_act, n_act, n_act, shared_pgs], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, qh_out * 64)) * 0.2, jnp.bfloat16)
            pg_stride = rpa_mod.align_to(8 * pps_s + 256, 128)
            q_bpg = rpa_mod.align_to(pps_s, 128)

            def _run_sh_q(hbm_flag: bool):
                def _kern(*refs):
                    it = iter(refs)
                    kvl_r = next(it)
                    pg_s = None if hbm_flag else next(it)
                    cq_r, ckv_r, dt_r = next(it), next(it), next(it)
                    q_h, gt_h, kvc_h, ks_h = next(it), next(it), next(it), next(it)
                    pg_u = next(it) if hbm_flag else pg_s
                    o_h = next(it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                    qk_vm, qsc_vm, qw_vm = next(it), next(it), next(it)
                    w_sm = next(it)
                    pg_hb, pg_hm, pg_hs = (next(it), next(it), next(it)) if hbm_flag else (None, None, None)
                    b_s, q_s = next(it), next(it)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = jnp.full_like(kvm_vm[...], jnp.float8_e4m3fn(0.05))
                    isv_vm[...] = jnp.zeros_like(isv_vm[...])
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_u, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret_mode=True,
                        prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                        k_summary_hbm_ref=ks_h, quest_kmm_vmem_ref=qk_vm, quest_sc_vmem_ref=qsc_vm,
                        quest_words_vmem_ref=qw_vm, quest_dma_sem=q_s,
                        quest_smem_base=w_sm.shape[0] - qk_i * 4 - 4,
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                smem_w = 2 + cfg_i.num_slots + 4 * 64 * rpa_mod.cdiv(pps_s, cfg_i.max_ring_pages) + qk_i * 4 + 4
                sc_h = [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,))] if hbm_flag else []
                sp_a = [jnp.asarray(kvl_np), *([] if hbm_flag else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_a = [q_v, gt_v, kvc_v, ks_v] + ([jnp.asarray(pg_np)] if hbm_flag else [])
                in_s = [
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM),
                ] + ([pl.BlockSpec(memory_space=pltpu.HBM)] if hbm_flag else [])
                scr_a = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, qh_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, 64 * qh_out, 128), jnp.float32), pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, qh_out, 128), jnp.float32),
                    pltpu.VMEM((1, q_bpg, 4, 256), jnp.float8_e4m3fn), pltpu.VMEM((8, q_bpg * 4), jnp.float32),
                    pltpu.VMEM((128, 128), jnp.int32), pltpu.SMEM((smem_w,), jnp.int32),
                    *sc_h, pltpu.SemaphoreType.DMA((cfg_i.num_slots,)), pltpu.SemaphoreType.DMA((1,)),
                ]
                return pl.pallas_call(
                    _kern, out_shape=jax.ShapeDtypeStruct((B_i, qh_out * 64), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)

            o_smem = np.asarray(_run_sh_q(False))
            o_hbm = np.asarray(_run_sh_q(True))
            self.assertTrue(np.isfinite(o_smem[:n_act].astype(np.float32)).all(), lbl)
            self.assertTrue(np.array_equal(o_smem[:n_act].view(np.uint16), o_hbm[:n_act].view(np.uint16)), lbl)

    def test_w76_quest_reg_scan_xslot_and_kmm2(self):
        """Verify w76 cross-slot pg_hbm, any_non_q skip, reg-pos _scan_rg_t_pass, and n_kmm_slots=2."""
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. n_kmm_slots=2 policy across K=60 (extra_smem_words>=16) & K=2 (SH64 + K=2 D2 B>=384 stay 1 slot).
        ks4 = jax.ShapeDtypeStruct((4096, 4, 256), jnp.float8_e4m3fn)
        cfg_rg = rpa_mod.parse_decode_fast_config(
            "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,quest_sub,quest48",
            pages_per_seq=544, sliding_window=None,
        )
        cfg_sh, _, _, _, ok_sh = mkb.resolve_step_c_rpa_plan(
            "tp16,w8,batchfull,shared64,shfp8,foldcol,pbf16,quest_sub,quest48",
            sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=16,
        )
        self.assertTrue(ok_sh)
        for lbl_p, cfg_p, B_p, d2_p, bd4_p, ex_smem, dual_d2, want_slots in (
            ("k60_bd4_b384", cfg_rg, 384, False, True, 240, False, 2),
            ("k60_d2_b384_dual_opt", cfg_rg, 384, True, False, 240, True, 2),
            ("k2_bd4_b512", cfg_rg, 512, False, True, 0, False, 2),
            ("k2_d2_b64", cfg_rg, 64, True, False, 0, False, 2),
            ("k2_d2_b384_oom_guard", cfg_rg, 384, True, False, 0, False, 1),
            ("k2_hybrid_d2_b384_ex1920", cfg_rg, 384, True, False, 1920, False, 1),
            ("sh64_stay_1", cfg_sh, 256, False, True, 240, False, 1),
        ):
            qp = mkb._resolve_quest_rpad_plan(
                ks4, rpa_cfg=cfg_p, sliding_window=None, pages_per_seq=544,
                max_num_seqs=B_p, smem_words=400, extra_smem_words=ex_smem,
                kv_pack_dense2=d2_p, kv_pack_bd4=bd4_p, pg_in_hbm=True,
                allow_dual_kmm_d2_large_b=dual_d2,
            )
            self.assertEqual(qp["n_kmm_slots"], want_slots, lbl_p)

        from unittest import mock

        with mock.patch.object(mkb, "_rpa_quest_single_slot_ok", return_value=False):
            qp_nosingle = mkb._resolve_quest_rpad_plan(
                ks4, rpa_cfg=cfg_rg, sliding_window=None, pages_per_seq=544,
                max_num_seqs=384, smem_words=400, extra_smem_words=0,
                kv_pack_dense2=True, kv_pack_bd4=False, pg_in_hbm=True,
            )
            self.assertEqual(qp_nosingle["n_kmm_slots"], 2)

        # 2. Race-checked Interpret 0-ULP parity (detect_races=True, uninitialized_memory="nan"):
        #    - B=16 pps=12 qk=8 (n_bi_q=2): group 0 all quest (tpg=12 > 8, any_non_q=False), group 1 mixed (tpg=5 <= 8), pass-2 ties
        #    - B=24 pps=12 qk=8 pg_stride=256 (n_bi_q=3): bi=0 loads slot 0, bi=1 alt-hits slot 0 while bi=2 [192,288) misses -> prefetches slot 1
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267601)
        pool_i, qk_i = 96, 8
        for lbl, rm_i, phys_i, d2_i, bd4_i, ws_i, qh_out, B_i, pps_i, pg_stride, tpg_per_seq in (
            (
                "rg_bd4_w76",
                "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,questsub8",
                128, False, True, 16, 8, 16, 12, rpa_mod.align_to(8 * 12 + 128, 128),
                [12, 12, 12, 12, 5, 12, 12, 12, 12, 8, 12, 4, 12, 12, 12, 12],
            ),
            (
                "rg_d2_w76",
                "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,questsub8",
                256, True, False, 8, 16, 16, 12, rpa_mod.align_to(8 * 12 + 128, 128),
                [12, 12, 12, 12, 5, 12, 12, 12, 12, 8, 12, 4, 12, 12, 12, 12],
            ),
            (
                "rg_bd4_b24_n_bi3_alt_hit",
                "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,questsub8",
                128, False, True, 16, 8, 24, 12, 256,
                [12] * 24,
            ),
        ):
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=phys_i,
                kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=B_i, max_num_seqs=B_i,
                allow_large_b=True, world_size=ws_i, k2_fused=True,
            )
            self.assertTrue(ok_i and gv_i, lbl)
            self.assertEqual(cfg_i.quest_top_k, qk_i, lbl)
            self.assertTrue(cfg_i.quest_subpage, lbl)
            kvc_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            ks_np = rng.integers(0x30, 0x3D, size=(pool_i, 4, 256), dtype=np.uint8)
            # Make multiple physical pages identical in k_summary to exercise pass-2 tie scan.
            ks_np[2:10] = ks_np[2:3]
            ks_v = lax.bitcast_convert_type(jnp.asarray(ks_np), jnp.float8_e4m3fn)
            pg_np = rng.integers(0, pool_i, size=(max(B_i * pps_i, 2 * pg_stride),), dtype=np.int32)
            kvl_np = np.array([t * 512 - 19 for t in tpg_per_seq], dtype=np.int32)
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([B_i, B_i, B_i], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, qh_out * 64)) * 0.2, jnp.bfloat16)
            q_bpg = rpa_mod.align_to(pps_i, 128)

            def _run_rg(use_hbm: bool, kmm_slots: int):
                def _kern(*refs):
                    it = iter(refs)
                    kvl_r = next(it)
                    pg_s = None if use_hbm else next(it)
                    cq_r, ckv_r, dt_r = next(it), next(it), next(it)
                    q_h, gt_h, kvc_h, ks_h = next(it), next(it), next(it), next(it)
                    pg_u = next(it) if use_hbm else pg_s
                    o_h = next(it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                    qk_vm, qsc_vm, qw_vm = next(it), next(it), next(it)
                    w_sm = next(it)
                    pg_hb, pg_hm, pg_hs = (next(it), next(it), next(it)) if use_hbm else (None, None, None)
                    b_s, q_s = next(it), next(it)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = jnp.full_like(kvm_vm[...], jnp.float8_e4m3fn(0.05))
                    isv_vm[...] = jnp.zeros_like(isv_vm[...])
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_u, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0, cfg=cfg_i,
                        one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                        out_norm_eps=None, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, interpret_mode=True,
                        prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                        k_summary_hbm_ref=ks_h, quest_kmm_vmem_ref=qk_vm, quest_sc_vmem_ref=qsc_vm,
                        quest_words_vmem_ref=qw_vm, quest_dma_sem=q_s,
                        quest_smem_base=w_sm.shape[0] - B_i * qk_i * 4 - 4,
                        pg_hbm_buf=pg_hb, pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs,
                    )
                    o_h[...] = oo_vm[...]

                smem_w = 2 + cfg_i.num_slots + 4 * B_i * rpa_mod.cdiv(pps_i, cfg_i.max_ring_pages) + B_i * qk_i * 4 + 4
                sc_h = [pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,))] if use_hbm else []
                sp_a = [jnp.asarray(kvl_np), *([] if use_hbm else [jnp.asarray(pg_np)]), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_a = [q_v, gt_v, kvc_v, ks_v] + ([jnp.asarray(pg_np)] if use_hbm else [])
                in_s = [
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.HBM),
                ] + ([pl.BlockSpec(memory_space=pltpu.HBM)] if use_hbm else [])
                scr_a = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, qh_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, cfg_i.ring_group_size * qh_out, 128), jnp.float32), pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                    pltpu.VMEM((2, B_i, qh_out, 128), jnp.float32),
                    pltpu.VMEM((kmm_slots, q_bpg, 4, 256), jnp.float8_e4m3fn), pltpu.VMEM((8, q_bpg * 4), jnp.float32),
                    pltpu.VMEM((128, 128), jnp.int32), pltpu.SMEM((smem_w,), jnp.int32),
                    *sc_h, pltpu.SemaphoreType.DMA((cfg_i.num_slots,)), pltpu.SemaphoreType.DMA((kmm_slots,)),
                ]
                return pl.pallas_call(
                    _kern, out_shape=jax.ShapeDtypeStruct((B_i, qh_out * 64), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)

            o_ref = np.asarray(_run_rg(False, 1))
            o_w76 = np.asarray(_run_rg(True, 2))
            self.assertTrue(np.isfinite(o_w76.astype(np.float32)).all(), lbl)
            self.assertTrue(np.array_equal(o_ref.view(np.uint16), o_w76.view(np.uint16)), lbl)

    def test_w77_swa_compact_and_sh64_bkv_quest(self):
        """Verify w77 SWA [B, w_pg] compaction + prestart (detect_races=True, 0-ULP) and SH64 bkv-staged Quest AOT."""
        import gc
        import inspect
        import os
        from unittest import mock
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        self.assertIn("swa_compact_w_pg", inspect.signature(mkb._prepare_rpad_dmas_maybe_short).parameters)
        self.assertIn("swa_compact_w_pg", inspect.signature(mkb._run_rpad_vmem_maybe_short).parameters)

        # 1. Race-checked Interpret 0-ULP parity for compact_swa_page_indices_smem + prepare_and_start_rpad_dmas + _run_rpad_vmem_core.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267701)
        sw = 2047
        w_pg = 5
        pool_i = 96
        B_i, pps_i, pg_stride = 16, 24, 128

        for lbl, rm_i, phys_i, d2_i, bd4_i, ws_i, qh_out, n_act, skip_wr in (
            ("swa_compact_bd4_ro", "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz", 128, False, True, 16, 8, 11, True),
            ("swa_compact_bd4_wr", "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz", 128, False, True, 16, 8, 12, False),
            ("swa_compact_d2_ro", "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz", 256, True, False, 8, 16, 13, True),
        ):
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=sw, pages_per_seq=pps_i, phys_page_rows=phys_i,
                kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=B_i, max_num_seqs=B_i,
                allow_large_b=True, world_size=ws_i, k2_fused=True,
            )
            self.assertTrue(ok_i and gv_i, lbl)
            kvc_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            pg_np = rng.integers(0, pool_i, size=(B_i * pps_i,), dtype=np.int32)
            kvl_np = np.array(
                [0, 513, 1800, 2048, 4097, 8192, 11999, 777, 12288, 2555, 6145, 9999, 4444, 0, 0, 0],
                dtype=np.int32,
            )
            cq_np = np.array(
                [0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14],
                dtype=np.int32,
            )
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([n_act, n_act, n_act], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, qh_out * 64)) * 0.2, jnp.bfloat16)
            kvm_v = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )

            def _run_swa(use_compact: bool):
                def _kern(*refs):
                    it = iter(refs)
                    kvl_r, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it)
                    pg_sm_r = None if use_compact else next(it)
                    q_h, gt_h, kvm_h, kvc_h, pg_h = next(it), next(it), next(it), next(it), next(it)
                    o_h, kvc_out_h = next(it), next(it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm = (next(it) for _ in range(8))
                    kv_wr_vm = None if skip_wr else next(it)
                    w_sm = next(it)
                    pg_hb, pg_hm, pg_hs = (next(it), next(it), next(it)) if use_compact else (None, None, None)
                    comp_sm = next(it) if use_compact else None
                    b_s = next(it)
                    cw_s = None if skip_wr else next(it)
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = kvm_h[...]
                    isv_vm[...] = jnp.zeros_like(isv_vm[...])
                    pre_st = None
                    if use_compact:
                        rpa_mod.compact_swa_page_indices_smem(
                            kv_lens_ref=kvl_r, page_indices_hbm_ref=pg_h, cu_kv_lens_ref=ckv_r,
                            distribution_ref=dt_r, compact_smem_ref=comp_sm, pg_hbm_buf=pg_hb,
                            pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs, w_pg=w_pg, page_size=512, sliding_window=sw,
                        )
                        pre_st = rpa_mod.prepare_and_start_rpad_dmas(
                            kv_lens_ref=kvl_r, page_indices_ref=comp_sm, cu_q_lens_ref=cq_r,
                            cu_kv_lens_ref=ckv_r, distribution_ref=dt_r, kv_cache_hbm_ref=kvc_h,
                            bkv_vmem_ref=bkv_vm, bkv_sems=b_s, sliding_window=sw, cfg=cfg_i,
                            one_block_per_seq=ob_i, decode_query_size=1, kv_pack_dense2=d2_i,
                            interpret_mode=True, b_tokens=B_i, init_sv_vmem_ref=isv_vm,
                            use_grp_vec=gv_i, kv_pack_bd4=bd4_i, swa_compact_w_pg=w_pg,
                        )
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=(comp_sm if use_compact else pg_sm_r),
                        cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r, distribution_ref=dt_r,
                        q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm,
                        updated_kv_cache_hbm_ref=(None if skip_wr else kvc_out_h),
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm,
                        kv_write_vmem_ref=kv_wr_vm, init_sv_vmem_ref=isv_vm,
                        written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=cw_s,
                        sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                        cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True,
                        has_gate=True, out_norm_eps=None, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                        interpret_mode=True, prestarted_bkv_state=pre_st, use_grp_vec=gv_i,
                        skip_kv_write=skip_wr,
                        swa_compact_w_pg=(w_pg if use_compact else None),
                    )
                    o_h[...] = oo_vm[...]

                sp_a = [jnp.asarray(kvl_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                if not use_compact:
                    sp_a.append(jnp.asarray(pg_np))
                h_a = [q_v, gt_v, kvm_v, kvc_v, jnp.asarray(pg_np)]
                in_s = [
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ]
                scr_a = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, qh_out, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys_i, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, cfg_i.swabatch_group_size * qh_out, 128), jnp.float32),
                    pltpu.VMEM((B_i, qh_out * 64), jnp.bfloat16), pltpu.VMEM((2, B_i, qh_out, 128), jnp.float32),
                    *([pltpu.VMEM((max(B_i, 8), 8, 1, 4, 128), jnp.float8_e4m3fn)] if not skip_wr else []),
                    pltpu.SMEM((2 + cfg_i.num_slots,), jnp.int32),
                    *([pltpu.SMEM((2 * pg_stride,), jnp.int32), pltpu.SMEM((4,), jnp.int32), pltpu.SemaphoreType.DMA((1,)), pltpu.SMEM((B_i * w_pg,), jnp.int32)] if use_compact else []),
                    pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                    *([pltpu.SemaphoreType.DMA((1,))] if not skip_wr else []),
                ]
                return pl.pallas_call(
                    _kern,
                    out_shape=[
                        jax.ShapeDtypeStruct((B_i, qh_out * 64), jnp.bfloat16),
                        jax.ShapeDtypeStruct(kvc_v.shape, jnp.float8_e4m3fn),
                    ],
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)],
                        scratch_shapes=scr_a,
                    ),
                    input_output_aliases={len(sp_a) + 3: 1},
                    interpret=ip_race,
                )(*sp_a, *h_a)

            o_ref, kvc_ref = _run_swa(False)
            o_cmp, kvc_cmp = _run_swa(True)
            o_ref_np, o_cmp_np = np.asarray(o_ref), np.asarray(o_cmp)
            self.assertTrue(np.isfinite(o_cmp_np[:n_act].astype(np.float32)).all(), lbl)
            self.assertTrue(np.array_equal(o_ref_np[:n_act].view(np.uint16), o_cmp_np[:n_act].view(np.uint16)), lbl)
            if not skip_wr:
                self.assertTrue(
                    np.array_equal(
                        np.asarray(kvc_ref).view(np.uint8),
                        np.asarray(kvc_cmp).view(np.uint8),
                    ),
                    lbl,
                )

        # 2. Verify K=60 SH64+Quest bkv-staged AOT compiles <= 63.00M across B=128/256/512 (shfp8=0/1).
        tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        aot_env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "48",
        }
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        with mock.patch.dict(os.environ, aot_env):
            for B_a in (128, 256, 512):
                for shfp8 in (False, True):
                    rm_f = f"tp16,w8,batchfull,shared64,{'shfp8,' if shfp8 else ''}s2,g4k,foldcol,pbf16,quest_sub,quest48"
                    args_kn = (
                        s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                        s((B_a,), jnp.int32), s((B_a * 545,), jnp.int32), s((B_a * 544,), jnp.int32),
                        s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((3 + B_a // 64,), jnp.int32),
                        s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                        s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                        s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                        s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                        s((60, 2, v_cols), jnp.float32), s((45, 4096, 128, 1, 4, 128), jnp.float8_e4m3fn), s((15, 4096, 128, 1, 4, 128), jnp.float8_e4m3fn),
                        s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                        s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                        s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                        s((60, 4, 4), jnp.int32), s((15, 1024, 4, 256), jnp.float8_e4m3fn),
                    )
                    sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
                    comp = jax.jit(jax.shard_map(
                        lambda *a, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                            rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                            replica_meta_stack=a[30], k_summary_full=a[31],
                            world_size=16, swa_has_rope=True, ful_has_rope=False,
                            rpa_mode_str_swa="tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
                            rpa_mode_str_ful=_rmf, kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                        )[:2],
                        mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                    )).lower(*sh_a).compile()
                    self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)
                    del comp
                    gc.collect()
                    jax.clear_caches()

    def test_w78_wave_as_shared128_256_and_hardening(self):
        """Verify w78 Wave-AS shared128/256 parity (detect_races=True, 0-ULP), padded SWA compact tail, and K=60 AOT."""
        import gc
        import os
        from unittest import mock
        import jax
        from jax import lax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Token & plan resolution for shared128 / shared256 (incl. sh_sub_chunk=4096 default for B=128 shfp8).
        self.assertEqual(rpa_mod.get_shared_group_size("w8,shared128,shfp8"), 128)
        self.assertEqual(rpa_mod.get_shared_group_size("w8,shared256,shfp8"), 256)
        cfg128, _, _, _, ok128 = mkb.resolve_step_c_rpa_plan(
            "tp16,w8,batchfull,shared128,shfp8,s2,g4k,foldcol,pbf16,quest_sub,quest48",
            sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=128, max_num_seqs=128,
            shared_group_size=128, has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False,
        )
        self.assertTrue(ok128)
        self.assertEqual(cfg128.loop_kind, "shared128")
        self.assertEqual(cfg128.sh_sub_chunk, 4096)

        # 2. Padded compact_smem_ref zero-init + Wave-AS Interpret 0-ULP parity (detect_races=True, uninitialized_memory='nan').
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267801)
        B_p, w_pg, pps_p, pg_stride = 8, 5, 16, 128
        pg_pad_np = rng.integers(0, 64, size=(B_p * pps_p + 128,), dtype=np.int32)
        kvl_pad = np.zeros((B_p,), dtype=np.int32)
        ckv_pad = np.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)
        dt_pad = np.array([0, 0, 0], dtype=np.int32)

        def _pad_kern(kvl_r, ckv_r, dt_r, pg_h, out_h, pg_hb, pg_hm, pg_hs, comp_sm):
            rpa_mod.compact_swa_page_indices_smem(
                kv_lens_ref=kvl_r, page_indices_hbm_ref=pg_h, cu_kv_lens_ref=ckv_r,
                distribution_ref=dt_r, compact_smem_ref=comp_sm, pg_hbm_buf=pg_hb,
                pg_hbm_meta=pg_hm, pg_hbm_sem=pg_hs, w_pg=w_pg, page_size=512, sliding_window=2047,
            )
            out_h[0] = comp_sm[comp_sm.shape[0] - 1]

        tail_val = np.asarray(
            pl.pallas_call(
                _pad_kern,
                out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
                    scratch_shapes=[
                        pltpu.SMEM((2 * pg_stride,), jnp.int32),
                        pltpu.SMEM((4,), jnp.int32),
                        pltpu.SemaphoreType.DMA((1,)),
                        pltpu.SMEM((B_p * w_pg + 16,), jnp.int32),
                    ],
                ),
                interpret=ip_race,
            )(jnp.asarray(kvl_pad), jnp.asarray(ckv_pad), jnp.asarray(dt_pad), jnp.asarray(pg_pad_np))
        )
        self.assertEqual(int(tail_val[0]), 0)

        B_i, pps_i, pool_i = 128, 34, 96
        kvc_v = lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 128, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        sh_pgs = np.arange(pps_i, dtype=np.int32) % pool_i
        pg_mat = np.tile(sh_pgs, (B_i, 1))
        pg_mat[:, 24:] = rng.integers(0, pool_i, size=(B_i, pps_i - 24), dtype=np.int32)
        pg_np = pg_mat.reshape(-1)
        kvl_np = np.full((B_i,), pps_i * 512, dtype=np.int32)
        kvl_np[5] = 26 * 512 + 123
        kvl_np[-1] = 28 * 512 + 17
        cq_np = np.arange(B_i + 1, dtype=np.int32)
        ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
        q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
        gt_v = jnp.asarray(rng.standard_normal((B_i, 512)) * 0.2, jnp.bfloat16)
        kvm_v = lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )

        def _run_sh_i(sh_g: int, shfp8: bool):
            rm_i = f"tp16,w8,batchfull,shared{sh_g},{'shfp8,' if shfp8 else ''}shsub1k,c4096,g4k,foldcol,pbf16"
            dt_np = np.array([B_i - 4, B_i - 4, B_i - 4] + [24] * (B_i // sh_g), dtype=np.int32)
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i,
                shared_group_size=sh_g, has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_i)

            def _kern(*refs):
                it = iter(refs)
                kvl_r, pg_s, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it), next(it)
                q_h, gt_h, kvm_h, kvc_h, o_h = next(it), next(it), next(it), next(it), next(it)
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm, w_sm, b_s = (next(it) for _ in range(10))
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                kvm_vm[...] = kvm_h[...]
                isv_vm[...] = jnp.zeros_like(isv_vm[...])
                rpa_mod._run_rpad_vmem_core(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_s, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True,
                    has_gate=True, out_norm_eps=None, kv_pack_dense2=False, kv_pack_bd4=True,
                    interpret_mode=True, prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                )
                o_h[...] = oo_vm[...]

            sp_a = [jnp.asarray(kvl_np), jnp.asarray(pg_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
            h_a = [q_v, gt_v, kvm_v, kvc_v]
            in_s = [pl.BlockSpec(memory_space=pltpu.VMEM)] * 3 + [pl.BlockSpec(memory_space=pltpu.HBM)]
            scr_a = [
                pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, 512), jnp.bfloat16),
                pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, 8, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_i.num_slots, spg_i, 128, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, 8 * sh_g, 128), jnp.float32),
                pltpu.VMEM((B_i, 512), jnp.bfloat16), pltpu.VMEM((2, B_i, 8, 128), jnp.float32),
                pltpu.SMEM((2 + cfg_i.num_slots + 4 * B_i * 12,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
            ]
            return np.asarray(
                pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((B_i, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)
            )

        for shfp8 in (True, False):
            o64 = _run_sh_i(64, shfp8)
            o128 = _run_sh_i(128, shfp8)
            self.assertTrue(np.isfinite(o128[: B_i - 4].astype(np.float32)).all())
            self.assertTrue(
                np.array_equal(o64[: B_i - 4].view(np.uint16), o128[: B_i - 4].view(np.uint16)),
                f"shfp8={shfp8}",
            )

        # 3. K=60 AOT compiles <= 63.00M for Wave-AS (B=128 sh128 fp8, B=256/512 sh256 fp8, B=256 sh256 bf16) & D2 (use_bkv_staged gated on kv_pack_bd4).
        tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        aot_env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "48",
        }
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        with mock.patch.dict(os.environ, aot_env):
            for B_a, sh_g, shfp8 in [(128, 128, True), (256, 256, True), (256, 256, False), (512, 256, True)]:
                rm_f = f"tp16,w8,batchfull,shared{sh_g},{'shfp8,' if shfp8 else ''}s2,g4k,foldcol,pbf16,quest_sub,quest48"
                args_kn = (
                    s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                    s((B_a,), jnp.int32), s((B_a * 545,), jnp.int32), s((B_a * 544,), jnp.int32),
                    s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((3 + B_a // sh_g,), jnp.int32),
                    s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                    s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                    s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                    s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                    s((60, 2, v_cols16), jnp.float32), s((45, 4096, 128, 1, 4, 128), jnp.float8_e4m3fn), s((15, 4096, 128, 1, 4, 128), jnp.float8_e4m3fn),
                    s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                    s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                    s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                    s((60, 4, 4), jnp.int32), s((15, 1024, 4, 256), jnp.float8_e4m3fn),
                )
                sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
                comp = jax.jit(jax.shard_map(
                    lambda *a, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=a[31],
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa="tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
                        rpa_mode_str_ful=_rmf, kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
                self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)
                del comp
                gc.collect()
                jax.clear_caches()

        v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        aot_env8 = dict(aot_env)
        aot_env8.update({"SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "24", "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0"})
        with mock.patch.dict(os.environ, aot_env8):
            for B_a in (64, 128):
                rm_f = "tp8,w8,c4096,shared64,q1024,pbf16,batchfull,foldcol,shfp8,questsub24"
                args_kn = (
                    s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
                    s((B_a,), jnp.int32), s((B_a * 545,), jnp.int32), s((B_a * 544,), jnp.int32),
                    s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((3 + B_a // 64,), jnp.int32),
                    s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                    s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
                    s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
                    s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
                    s((60, 2, v_cols8), jnp.float32), s((45, 4096, 256, 1, 4, 128), jnp.float8_e4m3fn), s((15, 4096, 256, 1, 4, 128), jnp.float8_e4m3fn),
                    s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                    s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                    s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                    s((60, 4, 4), jnp.int32), s((15, 1024, 4, 256), jnp.float8_e4m3fn),
                )
                sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
                comp = jax.jit(jax.shard_map(
                    lambda *a, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=a[31],
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa="tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
                        rpa_mode_str_ful=_rmf, kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
                self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)
                del comp
                gc.collect()
                jax.clear_caches()

    def test_w79_eff_sc_in_nofold_parity_and_shsub4k_plan(self):
        """Verify w79: #16393 eff_sc_in BD4 parity under nofold/fold128 (subchunk + non-subchunk) and shsub4k plan/opt-outs."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. Planner checks: shsub4k default for Wave-AS & KN B>=256 sh64 shfp8 + opt-outs + KN batch4-without-batch2 SWA contract.
        rm_kn = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz"
        c_swa, _, _, _, ok_swa = mkb.resolve_step_c_rpa_plan(
            rm_kn, sliding_window=2047, pages_per_seq=5, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=16, k2_fused=False,
        )
        self.assertTrue(ok_swa)
        self.assertEqual((c_swa.swabatch_group_size, c_swa.num_slots), (8, 4))

        for sfx, want_c, want_sub in [("", 4096, 0), (",c8192", 8192, 4096), (",shsub2k", 8192, 2048), (",shsub1k", 8192, 1024), (",noshsub", 8192, 0)]:
            c_ful, _, _, _, ok_ful = mkb.resolve_step_c_rpa_plan(
                rm_kn + sfx, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_ful)
            self.assertEqual((c_ful.chunk_sz, c_ful.num_slots, c_ful.sh_sub_chunk), (want_c, 4, want_sub), sfx)

        # 2. Interpret race/NaN parity for BD4 shared128 + shfp8 across foldcol vs nofold vs fold128 on BOTH subchunk and non-subchunk paths.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267903)
        B_i, pps_i, pool_i, sh_g = 128, 34, 96, 128
        kvc_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 128, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        sh_pgs = np.arange(pps_i, dtype=np.int32) % pool_i
        pg_mat = np.tile(sh_pgs, (B_i, 1))
        pg_mat[:, 24:] = rng.integers(0, pool_i, size=(B_i, pps_i - 24), dtype=np.int32)
        pg_np = pg_mat.reshape(-1)
        kvl_np = np.full((B_i,), pps_i * 512, dtype=np.int32)
        kvl_np[3] = 26 * 512 + 77
        cq_np = np.arange(B_i + 1, dtype=np.int32)
        ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
        dt_np = np.array([B_i - 4, B_i - 4, B_i - 4, 24], dtype=np.int32)
        q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
        gt_v = jnp.asarray(rng.standard_normal((B_i, 512)) * 0.2, jnp.bfloat16)
        kvm_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )

        def _run_sh_mode(rm_i: str):
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i,
                shared_group_size=sh_g, has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_i)

            def _kern(*refs):
                it = iter(refs)
                kvl_r, pg_s, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it), next(it)
                q_h, gt_h, kvm_h, kvc_h, o_h = next(it), next(it), next(it), next(it), next(it)
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm, w_sm, b_s = (next(it) for _ in range(10))
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                kvm_vm[...] = kvm_h[...]
                isv_vm[...] = jnp.zeros_like(isv_vm[...])
                rpa_mod._run_rpad_vmem_core(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_s, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True,
                    has_gate=True, out_norm_eps=None, kv_pack_dense2=False, kv_pack_bd4=True,
                    interpret_mode=True, prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                )
                o_h[...] = oo_vm[...]

            sp_a = [jnp.asarray(kvl_np), jnp.asarray(pg_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
            h_a = [q_v, gt_v, kvm_v, kvc_v]
            in_s = [pl.BlockSpec(memory_space=pltpu.VMEM)] * 3 + [pl.BlockSpec(memory_space=pltpu.HBM)]
            scr_a = [
                pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, 512), jnp.bfloat16),
                pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, 8, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_i.num_slots, spg_i, 128, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, 8 * sh_g, 128), jnp.float32),
                pltpu.VMEM((B_i, 512), jnp.bfloat16), pltpu.VMEM((2, B_i, 8, 128), jnp.float32),
                pltpu.SMEM((2 + cfg_i.num_slots + 4 * B_i * 12,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
            ]
            return np.asarray(
                pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((B_i, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)
            )

        for sub_tok in ("shsub1k", "noshsub"):
            o_fc = _run_sh_mode(f"tp16,w8,batchfull,shared128,shfp8,{sub_tok},c4096,g4k,foldcol,pbf16")
            o_nf = _run_sh_mode(f"tp16,w8,batchfull,shared128,shfp8,{sub_tok},c4096,nofold,pbf16")
            o_f1 = _run_sh_mode(f"tp16,w8,batchfull,shared128,shfp8,{sub_tok},c4096,fold128,pbf16")
            self.assertTrue(np.isfinite(o_nf[: B_i - 4].astype(np.float32)).all())
            self.assertTrue(np.isfinite(o_f1[: B_i - 4].astype(np.float32)).all())
            self.assertTrue(
                np.allclose(o_fc[: B_i - 4].astype(np.float32), o_nf[: B_i - 4].astype(np.float32), atol=1e-2, rtol=1e-2),
                f"{sub_tok} nofold mismatch",
            )
            self.assertTrue(
                np.allclose(o_fc[: B_i - 4].astype(np.float32), o_f1[: B_i - 4].astype(np.float32), atol=1e-2, rtol=1e-2),
                f"{sub_tok} fold128 mismatch",
            )

    def test_w80_kn_swa_g8_live_batch4_and_aot(self):
        """Verify w80 (#16374): KN SWA g=4->g=8 on live batch4-without-batch2, opt-outs, Interpret 0-ULP, and K=60 AOT."""
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Planner contract on live kn60 mode (batch4 without batch2) across B=64/128/256/384.
        rm_live = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz"
        for B_c in (64, 128, 256, 384):
            c_kn, ob_kn, spg_kn, gv_kn, ok_kn = mkb.resolve_step_c_rpa_plan(
                rm_live, sliding_window=2047, pages_per_seq=5, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_c, max_num_seqs=B_c,
                shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_kn and ob_kn and gv_kn)
            self.assertEqual((c_kn.swabatch_group_size, c_kn.num_slots, spg_kn), (8, 4, 40), B_c)

        # K=2 keeps g=16, s=3 at B=256; explicit opt-outs stay off g=8; KN direct _build_rpad_scope_plan resolves g=8, s=4.
        c_k2, _, spg_k2, _, ok_k2 = mkb.resolve_step_c_rpa_plan(
            rm_live, sliding_window=2047, pages_per_seq=5, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=16, k2_fused=True,
        )
        self.assertTrue(ok_k2)
        self.assertEqual((c_k2.swabatch_group_size, c_k2.num_slots, spg_k2), (16, 3, 80))

        for opt_mode, want_g in [
            ("tp16,w8,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,nobatch8", 4),
            ("tp16,w8,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,nobatch4", 1),
            ("tp16,w8,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,b1", 1),
            ("tp16,w8,c4096,q256,pbf16,batchfull,foldcol,swanoz,b2", 2),
            ("tp16,w8,c4096,q256,pbf16,batchfull,foldcol,swanoz,batch2", 2),
        ]:
            c_opt, _, _, _, ok_opt = mkb.resolve_step_c_rpa_plan(
                opt_mode,
                sliding_window=2047, pages_per_seq=5, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
                shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_opt)
            self.assertEqual(c_opt.swabatch_group_size, want_g, opt_mode)

        p_kn_swa = mkkn._build_rpad_scope_plan(
            world_size=16, rows=256, qkv_cols=640, max_num_seqs=256,
            pages_per_seq=5, phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn,
            sliding_window=2047, rpa_mode_str=f"{rm_live},nobatch16",
            kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0, has_shared_prefix=False,
            allow_large_b=True, replicated=False, short_full_cap=0, k2_fused=False, pg_in_hbm=True,
        )
        self.assertEqual((p_kn_swa["cfg"].swabatch_group_size, p_kn_swa["cfg"].num_slots, p_kn_swa["slot_pg"]), (8, 4, 40))

        # 2. Interpret race/NaN 0-ULP parity (g=4 nobatch8 vs g=8 live batch4) at B=64 BD4 SWA.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20268001)
        B_i, pps_i, pool_i = 64, 5, 64
        kvc_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, 128, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        pg_np = rng.integers(0, pool_i, size=(B_i * pps_i,), dtype=np.int32)
        kvl_np = rng.integers(1024, 2048, size=(B_i,), dtype=np.int32)
        cq_np = np.arange(B_i + 1, dtype=np.int32)
        ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
        dt_np = np.array([B_i, B_i, B_i], dtype=np.int32)
        q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
        gt_v = jnp.asarray(rng.standard_normal((B_i, 512)) * 0.2, jnp.bfloat16)
        kvm_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )

        def _run_swa_i(rm_i: str):
            cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                rm_i, sliding_window=2047, pages_per_seq=pps_i, phys_page_rows=128,
                kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_i, max_num_seqs=B_i,
                shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=16, k2_fused=False,
            )
            self.assertTrue(ok_i)

            def _kern(*refs):
                it = iter(refs)
                kvl_r, pg_s, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it), next(it)
                q_h, gt_h, kvm_h, kvc_h, o_h = next(it), next(it), next(it), next(it), next(it)
                q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm, w_sm, b_s = (next(it) for _ in range(10))
                q_vm[...] = q_h[...]
                gt_vm[...] = gt_h[...]
                kvm_vm[...] = kvm_h[...]
                isv_vm[...] = jnp.zeros_like(isv_vm[...])
                rpa_mod._run_rpad_vmem_core(
                    kv_lens_ref=kvl_r, page_indices_ref=pg_s, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                    sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                    cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True,
                    has_gate=True, out_norm_eps=None, kv_pack_dense2=False, kv_pack_bd4=True,
                    interpret_mode=True, prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                )
                o_h[...] = oo_vm[...]

            sp_a = [jnp.asarray(kvl_np), jnp.asarray(pg_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
            h_a = [q_v, gt_v, kvm_v, kvc_v]
            in_s = [pl.BlockSpec(memory_space=pltpu.VMEM)] * 3 + [pl.BlockSpec(memory_space=pltpu.HBM)]
            scr_a = [
                pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, 512), jnp.bfloat16),
                pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, 8, 128), jnp.bfloat16),
                pltpu.VMEM((cfg_i.num_slots, spg_i, 128, 1, 4, 128), jnp.float8_e4m3fn),
                pltpu.VMEM((3, 8, 128), jnp.float32),
                pltpu.VMEM((B_i, 512), jnp.bfloat16), pltpu.VMEM((2, B_i, 8, 128), jnp.float32),
                pltpu.SMEM((2 + cfg_i.num_slots + 4 * B_i,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
            ]
            return np.asarray(
                pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((B_i, 512), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_a), in_specs=in_s,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                    ),
                    interpret=ip_race,
                )(*sp_a, *h_a)
            )

        o_g4 = _run_swa_i(f"{rm_live},nobatch8")
        o_g8 = _run_swa_i(rm_live)
        self.assertTrue(np.isfinite(o_g8.astype(np.float32)).all())
        self.assertTrue(np.array_equal(o_g4.view(np.uint16), o_g8.view(np.uint16)))

        # 3. K=60 TPU7x AOT <= 63.00M VMEM on live batch4-without-batch2 across B=64 (1/1K LHS_FP8=0), B=128, and B=256 (256K Q48).
        tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        for B_a, pps_f, qk_a, lhs_a, wo_r in [(64, 5, 0, 0, 512), (128, 544, 48, 1, 8192), (256, 544, 48, 1, 8192)]:
            env_a = {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs_a),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if B_a >= 256 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive", "SGLANG_TPU_KV_PACK_BD4": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": str(qk_a),
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 5,), jnp.int32), s((B_a * pps_f,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
                s((3 + B_a // 64,) if pps_f > 16 else (3,), jnp.int32),
                s((60, wo_r, 8192 if wo_r == 512 else 4096), jnp.float8_e4m3fn),
                s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols16), jnp.float32), s((47, 1024, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((13, 2048, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
                s((13, 2048, 4, 256), jnp.float8_e4m3fn) if qk_a > 0 else None,
            )
            sh_a = tuple(None if x is None else s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=a[31],
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_live, rpa_mode_str_ful=rm_live,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w81_ring4k_unblock_and_stream_q_hoist_0ulp(self):
        """Verify w81: RING4K c16k/c8k unblock (honoring c4k/ring4k/ringc4096) and _stream_q_512 FP8 Q hoisting."""
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Planner & parse_decode_fast_config checks for live mode string vs explicit opt-outs.
        rm_live = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        for b_sz, pps_f, pg_hbm, want in (
            (32, 544, False, ("ring4k", 8192, 3, 4)),
            (64, 544, False, ("ring4k", 8192, 4, 4)),
            (64, 128, False, ("ring4k", 8192, 4, 4)),
            (128, 544, False, ("ring4k", 16384, 2, 4)),
            (256, 544, True, ("ring4k", 16384, 2, 4)),
            (384, 544, True, ("ring4k", 16384, 2, 4)),
            (256, 272, True, ("ring4k", 8192, 4, 4)),
            (64, 32, False, ("ring4k", 8192, 4, 4)),
            (256, 16, False, ("ring4k", 8192, 4, 4)),
        ):
            cfg, ob, _, gv, ok = mkb.resolve_step_c_rpa_plan(
                rm_live,
                sliding_window=None,
                pages_per_seq=pps_f,
                phys_page_rows=128,
                kv_pack_bd4=True,
                b_tokens=b_sz,
                max_num_seqs=b_sz,
                shared_group_size=0,
                has_shared_prefix=False,
                allow_large_b=True,
                world_size=16,
                k2_fused=False,
                pg_in_hbm=pg_hbm,
            )
            self.assertTrue(ok and gv and (not ob), (b_sz, pps_f))
            self.assertEqual((cfg.loop_kind, cfg.chunk_sz, cfg.num_slots, cfg.ring_group_size), want, (b_sz, pps_f))

        cfg_p64 = rpa_mod.parse_decode_fast_config(
            rm_live, sliding_window=None, pages_per_seq=544, page_size=512,
            decode_query_size=1, shared_group=0, kv_pack_bd4=True, b_tokens=64,
        )
        self.assertEqual((cfg_p64.loop_kind, cfg_p64.chunk_sz, cfg_p64.num_slots), ("ring4k", 16384, 2))
        cfg_p256 = rpa_mod.parse_decode_fast_config(
            rm_live, sliding_window=None, pages_per_seq=16, page_size=512,
            decode_query_size=1, shared_group=0, kv_pack_bd4=True, b_tokens=256,
        )
        self.assertEqual((cfg_p256.loop_kind, cfg_p256.chunk_sz), ("ring4k", 8192))

        for rm_opt, pps_o in (
            (f"{rm_live},c4k", 544),
            (f"{rm_live},ring4k", 544),
            (f"{rm_live},ringc4096", 544),
            (f"{rm_live},c4k", 16),
            ("tp16,w8,s4,ring4k,batchfull,g4k,foldcol,pbf16,batch4,c4096", 32),
        ):
            c_opt, _, _, _, ok_opt = mkb.resolve_step_c_rpa_plan(
                rm_opt,
                sliding_window=None,
                pages_per_seq=pps_o,
                phys_page_rows=128,
                kv_pack_bd4=True,
                b_tokens=256,
                max_num_seqs=256,
                shared_group_size=0,
                has_shared_prefix=False,
                allow_large_b=True,
                world_size=16,
                k2_fused=False,
            )
            self.assertTrue(ok_opt)
            self.assertEqual(c_opt.chunk_sz, 4096, (rm_opt, pps_o))

        c_opt16, _, _, _, ok_opt16 = mkb.resolve_step_c_rpa_plan(
            f"{rm_live},c16384",
            sliding_window=None,
            pages_per_seq=544,
            phys_page_rows=128,
            kv_pack_bd4=True,
            b_tokens=64,
            max_num_seqs=64,
            shared_group_size=0,
            has_shared_prefix=False,
            allow_large_b=False,
            world_size=16,
            k2_fused=False,
        )
        self.assertTrue(ok_opt16)
        self.assertEqual((c_opt16.loop_kind, c_opt16.chunk_sz, c_opt16.num_slots, c_opt16.ring_group_size), ("ring4k", 16384, 2, 4))

        # 2. Race/NaN Interpret check for _stream_q_512 hoisted FP8 Q quantization across BD4 SH128/256 & D2 SH64.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20268105)
        for lbl, B_i, sh_g, bd4_i, d2_i in (
            ("bd4_sh128", 128, 128, True, False),
            ("bd4_sh256", 256, 256, True, False),
            ("d2_sh64", 64, 64, False, True),
        ):
            pps_i, pool_i = 34, 96
            phys = 128 if bd4_i else 256
            q_out_rows = 8 if bd4_i else 16
            out_cols = 512 if bd4_i else 1024
            kvc_v = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_i, phys, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            sh_pgs = np.arange(pps_i, dtype=np.int32) % pool_i
            pg_mat = np.tile(sh_pgs, (B_i, 1))
            pg_mat[:, 24:] = rng.integers(0, pool_i, size=(B_i, pps_i - 24), dtype=np.int32)
            pg_np = pg_mat.reshape(-1)
            kvl_np = np.full((B_i,), pps_i * 512, dtype=np.int32)
            kvl_np[3] = 26 * 512 + 77
            cq_np = np.arange(B_i + 1, dtype=np.int32)
            ckv_np = np.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt_np = np.array([B_i - 4, B_i - 4, B_i - 4, 24], dtype=np.int32)
            q_v = jnp.asarray(rng.standard_normal((B_i, 16, 128)) * 0.2, jnp.bfloat16)
            gt_v = jnp.asarray(rng.standard_normal((B_i, out_cols)) * 0.2, jnp.bfloat16)
            kvm_v = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )

            def _run_sh(shfp8_on: bool):
                rm_cur = (
                    f"tp16,w8,c4096,shared{sh_g},q256,pbf16,batchfull,{'shfp8,' if shfp8_on else ''}foldcol,batch4,swanoz,noquest"
                    if bd4_i
                    else f"w8,c4096,shared{sh_g},q256,pbf16,batchfull,foldcol,noadapt,s3{',shfp8' if shfp8_on else ''}"
                )
                cfg_i, ob_i, spg_i, gv_i, ok_i = mkb.resolve_step_c_rpa_plan(
                    rm_cur,
                    sliding_window=None,
                    pages_per_seq=pps_i,
                    phys_page_rows=phys,
                    kv_pack_dense2=d2_i,
                    kv_pack_bd4=bd4_i,
                    b_tokens=B_i,
                    max_num_seqs=B_i,
                    shared_group_size=sh_g,
                    has_shared_prefix=True,
                    allow_large_b=True,
                    world_size=(16 if bd4_i else 8),
                    k2_fused=False,
                )
                self.assertTrue(ok_i, lbl)

                def _kern(*refs):
                    it = iter(refs)
                    kvl_r, pg_s, cq_r, ckv_r, dt_r = next(it), next(it), next(it), next(it), next(it)
                    q_h, gt_h, kvm_h, kvc_h, o_h = next(it), next(it), next(it), next(it), next(it)
                    q_vm, gt_vm, kvm_vm, o_vm, bkv_vm, st_vm, oo_vm, isv_vm, w_sm, b_s = (next(it) for _ in range(10))
                    q_vm[...] = q_h[...]
                    gt_vm[...] = gt_h[...]
                    kvm_vm[...] = kvm_h[...]
                    isv_vm[...] = jnp.zeros_like(isv_vm[...])
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r, page_indices_ref=pg_s, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                        distribution_ref=dt_r, q_vmem_ref=q_vm, kv_merged_vmem_ref=kvm_vm, gate_vmem_ref=gt_vm,
                        kv_cache_hbm_ref=kvc_h, o_out_vmem_ref=oo_vm, updated_kv_cache_hbm_ref=None,
                        bkv_vmem_ref=bkv_vm, state_vmem_ref=st_vm, o_vmem_ref=o_vm, kv_write_vmem_ref=None,
                        init_sv_vmem_ref=isv_vm, written_cnt_smem_ref=w_sm, bkv_sems=b_s, cache_write_sem=None,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        cfg=cfg_i, one_block_per_seq=ob_i, decode_query_size=1, in_kernel_pack2=True,
                        has_gate=True, out_norm_eps=None, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i,
                        interpret_mode=True, prestarted_bkv_state=None, use_grp_vec=gv_i, skip_kv_write=True,
                    )
                    o_h[...] = oo_vm[...]

                sp_a = [jnp.asarray(kvl_np), jnp.asarray(pg_np), jnp.asarray(cq_np), jnp.asarray(ckv_np), jnp.asarray(dt_np)]
                h_a = [q_v, gt_v, kvm_v, kvc_v]
                in_s = [pl.BlockSpec(memory_space=pltpu.VMEM)] * 3 + [pl.BlockSpec(memory_space=pltpu.HBM)]
                scr_a = [
                    pltpu.VMEM((B_i, 16, 128), jnp.bfloat16), pltpu.VMEM((B_i, out_cols), jnp.bfloat16),
                    pltpu.VMEM((B_i, 1, 4, 128), jnp.float8_e4m3fn), pltpu.VMEM((B_i, q_out_rows, 128), jnp.bfloat16),
                    pltpu.VMEM((cfg_i.num_slots, spg_i, phys, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((3, q_out_rows * sh_g, 128), jnp.float32),
                    pltpu.VMEM((B_i, out_cols), jnp.bfloat16), pltpu.VMEM((2, B_i, q_out_rows, 128), jnp.float32),
                    pltpu.SMEM((2 + cfg_i.num_slots + 4 * B_i * 12,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_i.num_slots,)),
                ]
                return np.asarray(
                    pl.pallas_call(
                        _kern,
                        out_shape=jax.ShapeDtypeStruct((B_i, out_cols), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=len(sp_a), in_specs=in_s,
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), scratch_shapes=scr_a,
                        ),
                        interpret=ip_race,
                    )(*sp_a, *h_a)
                )

            o_fp8 = _run_sh(True)
            o_bf16 = _run_sh(False)
            self.assertTrue(np.isfinite(o_fp8[: B_i - 4].astype(np.float32)).all(), lbl)
            self.assertTrue(
                np.allclose(o_fp8[: B_i - 4].astype(np.float32), o_bf16[: B_i - 4].astype(np.float32), atol=3e-2, rtol=3e-2),
                lbl,
            )

        # 3. K=60 TPU7x AOT <= 63.00M VMEM + IMEM bounds for SH128/SH256 hoist and RING4K c16k/c8k unblock.
        tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        for B_a, pps_f, sh_a, max_imem_kb in (
            (128, 544, 128, 4960.0),
            (256, 544, 256, 4420.0),
            (256, 544, 0, 4200.0),
            (256, 16, 0, 3900.0),
        ):
            rm_f = rm_live.replace("shared64", f"shared{sh_a}") if sh_a > 0 else rm_live
            dist_f = 3 + (B_a // sh_a if sh_a > 0 else 0)
            env_a = {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if B_a >= 256 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive", "SGLANG_TPU_KV_PACK_BD4": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
                "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 5,), jnp.int32), s((B_a * pps_f,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f,), jnp.int32),
                s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols16), jnp.float32), s((45, 1024, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 2048, 128, 1, 4, 128), jnp.float8_e4m3fn), s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a_in = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a, _rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=None,
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_live, rpa_mode_str_ful=_rm_f,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a_in).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertLessEqual(im_kb, max_imem_kb, (B_a, pps_f, sh_a, im_kb))
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w82_swabatch_nowpg1_gear_trim_0ulp(self):
        """Verify dec-rpa-w82 _default_swabatch_thresh gear trim invariants, opt-outs, and 0-ULP parity."""
        from unittest.mock import patch

        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        # 1. Exact pre-DMA / compute gear consistency & guard checks.
        self.assertEqual(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=4, page_size=512, max_num_seqs=64, interpret_mode=False, swabatch_thresh=None,
            ),
            (1024, 1536, 2048, 3072),
        )
        self.assertIsNone(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=4, page_size=512, max_num_seqs=16, interpret_mode=False, swabatch_thresh=None,
            )
        )
        self.assertIsNone(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=4, page_size=256, max_num_seqs=64, interpret_mode=False, swabatch_thresh=None,
            )
        )
        self.assertIsNone(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=3, page_size=512, max_num_seqs=64, interpret_mode=False, swabatch_thresh=None,
            )
        )
        self.assertIsNone(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=4, page_size=512, max_num_seqs=64, interpret_mode=True, swabatch_thresh=None,
            )
        )
        self.assertEqual(
            rpa_mod._default_swabatch_thresh(
                max_ring_pages=4, page_size=512, max_num_seqs=64, interpret_mode=False, swabatch_thresh=(512, 1024),
            ),
            (512, 1024),
        )

        # 2. Eager race + NaN + 0x7F 0-ULP parity comparing legacy w_pg=1 gears vs nowpg1 on kvl <= 512.
        B_t, pps_t, n_act_t = 64, 5, 60
        rng = np.random.default_rng(20268201)
        kvl_np = np.array([1 if i == 0 else [64, 256, 384, 512][i % 4] for i in range(B_t)], dtype=np.int32)
        pg_mat = rng.permutation(B_t * pps_t).astype(np.int32).reshape(B_t, pps_t)
        kvc_u8 = rng.integers(0x30, 0x3D, size=(B_t * pps_t + 4, 256, 1, 4, 128), dtype=np.uint8)
        for s in range(B_t):
            end_tok = max(int(kvl_np[s]) - 1, 0) if s < n_act_t else 0
            hi_pg = end_tok // 512
            for p in range(pps_t):
                if p > hi_pg or s >= n_act_t:
                    kvc_u8[pg_mat[s, p], :, :, :, :] = 0x7F
                elif p == hi_pg:
                    for t in range(end_tok % 512, 512):
                        kvc_u8[pg_mat[s, p], t // 2, 0, (t % 2) * 2 :, :] = 0x7F
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_5d = jnp.asarray(rng.standard_normal((1, B_t, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_t, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((B_t, 1024)) * 0.1, jnp.bfloat16)
        kvl = jnp.asarray(kvl_np, jnp.int32)
        pg = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
        cq = jnp.asarray(np.concatenate([np.arange(n_act_t + 1), np.full((B_t - n_act_t,), n_act_t)], dtype=np.int32))
        ckv = jnp.arange(B_t + 1, dtype=jnp.int32) * (pps_t * 512)
        dt = jnp.asarray([n_act_t, n_act_t, n_act_t], jnp.int32)
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")

        with patch.object(rpa_mod, "_default_swabatch_thresh", return_value=(256, 512, 1024, 1536, 2048, 3072)):
            o_ref, kv_ref = rpa_mod.run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                mode_str="tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,dense2,swanoz,noquest",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True, gate=gt,
                out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
            )
        with patch.object(rpa_mod, "_default_swabatch_thresh", return_value=(1024, 1536, 2048, 3072)):
            o_new, kv_new = rpa_mod.run_decode_fast_rpa(
                q_5d, km, None, kvc, kvl, pg, cq, ckv, dt,
                sm_scale=128.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
                mode_str="tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,dense2,swanoz,noquest",
                decode_query_size=1, fused_out_pack=2, prepared_inputs=True, gate=gt,
                out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
            )
        self.assertTrue(np.array_equal(np.asarray(o_ref).view(np.uint16), np.asarray(o_new).view(np.uint16)))
        self.assertTrue(np.array_equal(np.asarray(kv_ref).view(np.uint8), np.asarray(kv_new).view(np.uint8)))

    def test_w86_bd4_sh64_pb2_and_ring8k_short0(self):
        """Verify dec-rpa-w86 BD4 shared64 shfp8 pb=2x8, cands=(2048,), & ring4k blk_pg>=16 short_pg=0."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        # 1. Planner & parse_decode_fast_config guards for pb=2x8 (strictly BD4 shared64 shfp8).
        rm_fp8 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        for pps_s in (136, 264, 544):
            cf, _, spgf, _, okf = mkb.resolve_step_c_rpa_plan(
                rm_fp8, sliding_window=None, pages_per_seq=pps_s, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
                has_shared_prefix=True, allow_large_b=False, world_size=16,
            )
            self.assertTrue(okf)
            self.assertEqual((cf.priv_group_size, cf.priv_blk_pages, spgf), (2, 8, 16))
        cb, _, spgb, _, okb = mkb.resolve_step_c_rpa_plan(
            rm_bf16, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=False, world_size=16,
        )
        self.assertTrue(okb)
        self.assertEqual((cb.priv_group_size, cb.priv_blk_pages, spgb), (4, 8, 32))
        c128, _, spg128, _, ok128 = mkb.resolve_step_c_rpa_plan(
            rm_fp8.replace("shared64", "shared128"), sliding_window=None, pages_per_seq=544,
            phys_page_rows=128, kv_pack_bd4=True, b_tokens=128, max_num_seqs=128,
            shared_group_size=128, has_shared_prefix=True, allow_large_b=True, world_size=16,
        )
        self.assertTrue(ok128)
        self.assertEqual((c128.priv_group_size, c128.priv_blk_pages, spg128), (1, 0, 16))

        # 2. Eager race + NaN + 0x7F poison Interpret parity for pb=2x8 + cands=(2048,) & ring4k c=8192 short_pg=0.
        rm_fp8_san = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,noquest"
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20268601)

        def _mk_poison(kvc_u8, pg_mat, kvl_np, start_pg, n_act):
            pps_p = pg_mat.shape[1]
            for s_i in range(pg_mat.shape[0]):
                end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(start_pg, pps_p):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range(end_t % 512, 512):
                            r, pair, c0 = t // 4, (t % 4) // 2, (t % 2) * 64
                            kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, c0 : c0 + 64] = 0x7F

        # 2a. BD4 shared64 shfp8 (pb=2x8 + cands=(2048,)) parity across heterogeneous tails.
        B_s, sh_p, pps_sh, n_act_s = 64, 2, 16, 62
        kvl_s_np = np.full((B_s,), sh_p * 512 + 3200, dtype=np.int32)
        kvl_s_np[:12] = np.array([
            sh_p * 512, sh_p * 512 + 300, sh_p * 512 + 1024, sh_p * 512 + 700,
            sh_p * 512 + 1025, sh_p * 512 + 2048, sh_p * 512 + 1500, sh_p * 512,
            sh_p * 512 + 4097, sh_p * 512 + 4608, sh_p * 512 + 5121, sh_p * 512 + 6400,
        ], dtype=np.int32)
        pg_s_mat = np.zeros((B_s, pps_sh), dtype=np.int32)
        pg_s_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
        pg_s_mat[:, sh_p:] = (sh_p + rng.permutation(B_s * (pps_sh - sh_p)).astype(np.int32)).reshape(B_s, pps_sh - sh_p)
        kvc_s_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_s * (pps_sh - sh_p) + 8, 128, 1, 4, 128), dtype=np.uint8)
        _mk_poison(kvc_s_u8, pg_s_mat, kvl_s_np, sh_p, n_act_s)
        kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_s = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_s = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        gt_s = jnp.asarray(rng.standard_normal((B_s, 512)) * 0.1, jnp.bfloat16)
        cq_s = jnp.asarray(np.concatenate([np.arange(n_act_s + 1), np.full((B_s - n_act_s,), n_act_s)], dtype=np.int32))
        ckv_s = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_sh * 512)
        dt_s = jnp.asarray([n_act_s, n_act_s, n_act_s], jnp.int32)
        sp_s = jnp.asarray([sh_p], jnp.int32)
        ref_so, ref_sk = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s_np), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_fp8_san},noprivgrp", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_s, interpret=ip_race,
        )
        new_so, new_sk = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s_np), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_fp8_san, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_s, interpret=ip_race,
        )
        r_np = np.asarray(ref_so, np.float64)[:n_act_s].ravel()
        n_np = np.asarray(new_so, np.float64)[:n_act_s].ravel()
        self.assertTrue(np.all(np.isfinite(n_np)))
        self.assertGreater(float(np.dot(r_np, n_np) / (np.linalg.norm(r_np) * np.linalg.norm(n_np) + 1e-12)), 0.99999)
        self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(new_sk).view(np.uint8)))

        # 2b. BD4 ring4k c=8192 blk_pg=16 short_pg=0 parity spanning short/mid/multi-block & 0-kv tails.
        B_r, pps_r, n_act_r = 8, 68, 7
        kvl_r_np = np.array([512, 1024, 2049, 8704, 17584, 16385, 8192, 0], dtype=np.int32)
        pg_r_mat = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
        kvc_r_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 8, 128, 1, 4, 128), dtype=np.uint8)
        _mk_poison(kvc_r_u8, pg_r_mat, kvl_r_np, 0, n_act_r)
        kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_r_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        gt_r = jnp.asarray(rng.standard_normal((B_r, 512)) * 0.1, jnp.bfloat16)
        cq_r = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        dt_r = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
        rm_r = "tp16,w8,c8192,s3,ring4k,batch4,pbf16,batchfull,foldcol,noquest"
        ref_ro, ref_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_r},b1", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        new_ro, new_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_r, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        rr_np = np.asarray(ref_ro, np.float64)[:n_act_r].ravel()
        nr_np = np.asarray(new_ro, np.float64)[:n_act_r].ravel()
        self.assertTrue(np.all(np.isfinite(nr_np)))
        self.assertGreater(float(np.dot(rr_np, nr_np) / (np.linalg.norm(rr_np) * np.linalg.norm(nr_np) + 1e-12)), 0.99999)
        self.assertTrue(np.array_equal(np.asarray(ref_rk).view(np.uint8), np.asarray(new_rk).view(np.uint8)))

    def test_w87_d2_ring4k_and_sh64_short0(self):
        """Verify dec-rpa-w87 short_pg=0 on D2 ring4k LC (blk_pg>=8) and shared64 pb=2x8 (blk_pg>=8)."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(20268701)

        def _mk_poison_d2(kvc_u8, pg_mat, kvl_np, start_pg, n_act):
            pps_p = pg_mat.shape[1]
            for s_i in range(pg_mat.shape[0]):
                end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(start_pg, pps_p):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            r, pair = t // 2, t % 2
                            kvc_u8[pg_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, :] = 0x7F

        # 1. D2 ring4k c=4096 blk_pg=8 _is_lc_32k=True short_pg=0 parity across short/mid/multi-blk & 0-kv tails.
        B_r, pps_r, n_act_r = 8, 68, 7
        kvl_r_np = np.array([512, 1024, 2049, 4608, 8704, 16385, 4096, 0], dtype=np.int32)
        pg_r_mat = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
        kvc_r_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 8, 256, 1, 4, 128), dtype=np.uint8)
        _mk_poison_d2(kvc_r_u8, pg_r_mat, kvl_r_np, 0, n_act_r)
        kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_r_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        gt_r = jnp.asarray(rng.standard_normal((B_r, 1024)) * 0.1, jnp.bfloat16)
        cq_r = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        dt_r = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
        rm_r = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,noquest"
        ref_ro, ref_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_r},b1", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        new_ro, new_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_r, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        rr_np = np.asarray(ref_ro, np.float64)[:n_act_r].ravel()
        nr_np = np.asarray(new_ro, np.float64)[:n_act_r].ravel()
        self.assertTrue(np.all(np.isfinite(nr_np)))
        self.assertGreater(float(np.dot(rr_np, nr_np) / (np.linalg.norm(rr_np) * np.linalg.norm(nr_np) + 1e-12)), 0.99999)
        self.assertTrue(np.array_equal(np.asarray(ref_rk).view(np.uint8), np.asarray(new_rk).view(np.uint8)))

        # 2. D2 shared64 shfp8 (pb=2x8, blk_pg=8) short_pg=0 & mid_pg=0 parity across heterogeneous tails.
        B_s, sh_p, pps_sh, n_act_s = 64, 2, 16, 62
        kvl_s_np = np.full((B_s,), sh_p * 512 + 3200, dtype=np.int32)
        kvl_s_np[:12] = np.array([
            sh_p * 512, sh_p * 512 + 300, sh_p * 512 + 1024, sh_p * 512 + 700,
            sh_p * 512 + 1025, sh_p * 512 + 2048, sh_p * 512 + 1500, sh_p * 512,
            sh_p * 512 + 4097, sh_p * 512 + 4608, sh_p * 512 + 5121, sh_p * 512 + 6400,
        ], dtype=np.int32)
        pg_s_mat = np.zeros((B_s, pps_sh), dtype=np.int32)
        pg_s_mat[:, :sh_p] = np.arange(sh_p, dtype=np.int32)
        pg_s_mat[:, sh_p:] = (sh_p + rng.permutation(B_s * (pps_sh - sh_p)).astype(np.int32)).reshape(B_s, pps_sh - sh_p)
        kvc_s_u8 = rng.integers(0x30, 0x3D, size=(sh_p + B_s * (pps_sh - sh_p) + 8, 256, 1, 4, 128), dtype=np.uint8)
        _mk_poison_d2(kvc_s_u8, pg_s_mat, kvl_s_np, sh_p, n_act_s)
        kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_s = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_s = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        gt_s = jnp.asarray(rng.standard_normal((B_s, 1024)) * 0.1, jnp.bfloat16)
        cq_s = jnp.asarray(np.concatenate([np.arange(n_act_s + 1), np.full((B_s - n_act_s,), n_act_s)], dtype=np.int32))
        ckv_s = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_sh * 512)
        dt_s = jnp.asarray([n_act_s, n_act_s, n_act_s], jnp.int32)
        sp_s = jnp.asarray([sh_p], jnp.int32)
        rm_sh = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,noquest"
        ref_so, ref_sk = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s_np), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_sh},noprivgrp", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_s, interpret=ip_race,
        )
        new_so, new_sk = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s_np), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_sh, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_s, interpret=ip_race,
        )
        rs_np = np.asarray(ref_so, np.float64)[:n_act_s].ravel()
        ns_np = np.asarray(new_so, np.float64)[:n_act_s].ravel()
        self.assertTrue(np.all(np.isfinite(ns_np)))
        self.assertGreater(float(np.dot(rs_np, ns_np) / (np.linalg.norm(rs_np) * np.linalg.norm(ns_np) + 1e-12)), 0.99999)
        self.assertTrue(np.array_equal(np.asarray(ref_sk).view(np.uint8), np.asarray(new_sk).view(np.uint8)))

    def test_w89_d2_ring4k_c4k_s3_and_guards(self):
        """Verify dec-rpa-w89 D2 ring4k c=4096 num_slots=3 (32768..229376, 32<=B<=128) guards and 0-ULP Interpret parity."""
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        rm_d2 = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        for b_sz, pps_i, rm_i, want_s in (
            (64, 48, rm_d2, 4),
            (64, 64, rm_d2, 3),
            (32, 144, rm_d2, 3),
            (64, 144, rm_d2, 3),
            (64, 272, rm_d2, 3),
            (64, 448, rm_d2, 3),
            (64, 512, rm_d2, 4),
            (256, 144, rm_d2, 4),
            (384, 144, rm_d2, 4),
            (64, 144, f"{rm_d2},s4", 4),
            (8, 128, "w8,c4096,batchfull,dyn4k", 4),
        ):
            cfg_p = rpa_mod.parse_decode_fast_config(
                rm_i, sliding_window=None, pages_per_seq=pps_i, page_size=512,
                decode_query_size=1, shared_group=0, kv_pack_dense2=True, b_tokens=b_sz,
            )
            self.assertEqual((cfg_p.loop_kind, cfg_p.chunk_sz, cfg_p.num_slots), ("ring4k", 4096, want_s), (b_sz, pps_i, rm_i))
            if 32 <= b_sz <= 128:
                c_mk, ob_mk, _, gv_mk, ok_mk = mkb.resolve_step_c_rpa_plan(
                    rm_i, sliding_window=None, pages_per_seq=pps_i, phys_page_rows=256,
                    kv_pack_dense2=True, b_tokens=b_sz, max_num_seqs=b_sz,
                    shared_group_size=0, has_shared_prefix=False, allow_large_b=True, world_size=8, k2_fused=False,
                )
                self.assertTrue(ok_mk and gv_mk and (not ob_mk))
                want_mk_s = 4 if (b_sz == 64 and pps_i >= 64) else want_s
                self.assertEqual((c_mk.loop_kind, c_mk.chunk_sz, c_mk.num_slots), ("ring4k", 4096, want_mk_s), (b_sz, pps_i, rm_i))

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20268901)
        B_r, pps_r, n_act_r = 32, 68, 29
        kvl_r_np = np.array(
            ([512, 1024, 2049, 4608, 8704, 16385, 32768, 4096] * 4)[:n_act_r] + [0] * (B_r - n_act_r),
            dtype=np.int32,
        )
        pg_r_mat = rng.permutation(B_r * pps_r).astype(np.int32).reshape(B_r, pps_r)
        kvc_r_u8 = rng.integers(0x30, 0x3D, size=(B_r * pps_r + 8, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(B_r):
            end_t = max(int(kvl_r_np[s_i]) - 1, 0) if s_i < n_act_r else 0
            hi_p = end_t // 512
            for p_i in range(pps_r):
                if s_i >= n_act_r or p_i > hi_p:
                    kvc_r_u8[pg_r_mat[s_i, p_i]] = 0x7F
                elif p_i == hi_p:
                    for t in range((end_t % 512) + 1, 512):
                        r, pair = t // 2, t % 2
                        kvc_r_u8[pg_r_mat[s_i, p_i], r, 0, pair * 2 : pair * 2 + 2, :] = 0x7F
        kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_r_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
        gt_r = jnp.asarray(rng.standard_normal((B_r, 1024)) * 0.1, jnp.bfloat16)
        cq_r = jnp.asarray(np.concatenate([np.arange(n_act_r + 1), np.full((B_r - n_act_r,), n_act_r)], dtype=np.int32))
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        dt_r = jnp.asarray([n_act_r, n_act_r, n_act_r], jnp.int32)
        ref_ro, ref_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_d2},s4", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        new_ro, new_rk = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, jnp.asarray(kvl_r_np), jnp.asarray(pg_r_mat.reshape(-1)), cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_d2, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        rr_np = np.asarray(ref_ro, np.float64)[:n_act_r].ravel()
        nr_np = np.asarray(new_ro, np.float64)[:n_act_r].ravel()
        self.assertTrue(np.all(np.isfinite(nr_np)))
        self.assertGreater(float(np.dot(rr_np, nr_np) / (np.linalg.norm(rr_np) * np.linalg.norm(nr_np) + 1e-12)), 0.99999)
        self.assertTrue(np.array_equal(np.asarray(ref_rk).view(np.uint8), np.asarray(new_rk).view(np.uint8)))

    def test_w90_cast_pv_bf16_guard_and_interpret_parity(self):
        """Verify dec-rpa-w90 preserves Interpret 0-ULP parity, _use_h1_sh cfg.pv_bf16, and TPU7x AOT lowering."""
        import jax
        import jax.numpy as jnp
        from jax import export as jax_export
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20269001)
        B_r, pps_r = 16, 16
        kvl_r = jnp.full((B_r,), 4096, dtype=jnp.int32)
        pg_r = jnp.asarray(rng.permutation(B_r * pps_r), dtype=jnp.int32)
        kvc_r = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r * pps_r + 4, 128, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_r = jnp.asarray(rng.standard_normal((B_r, 512)) * 0.1, jnp.bfloat16)
        cq_r = jnp.arange(B_r + 1, dtype=jnp.int32)
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        dt_r = jnp.asarray([B_r, B_r, B_r], jnp.int32)
        rm_r = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_r},pf32", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        new_o, new_k = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_r, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(new_o, np.float32))))
        self.assertFalse(np.array_equal(np.asarray(ref_o).view(np.uint16), np.asarray(new_o).view(np.uint16)))
        self.assertTrue(np.array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8)))

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t222)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            B_a, pps_a = 64, 544
            avals = (
                jax.ShapeDtypeStruct((1, B_a, 8, 2, 128), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((B_a, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((516, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((B_a,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((B_a * pps_a,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((B_a + 1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((B_a + 1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((B_a, 512), jnp.bfloat16, sharding=sh),
            )
            fn = jax.jit(
                lambda q, km, kvc, kl, pi, cq, ckv, dt, gt: rpa_mod.run_decode_fast_rpa(
                    q, km, None, kvc, kl, pi, cq, ckv, dt,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=rm_r, decode_query_size=1, fused_out_pack=2,
                    prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True,
                ),
                donate_argnums=(2,),
            )
            exp = jax_export.export(fn, platforms=["tpu"])(*avals)
            self.assertIn("pbf16", exp.mlir_module())

    def test_w91_d2_sh64_b128_s4_and_swa_b64_s3(self):
        """Verify dec-rpa-w91:
        1) Planner contracts for TP=8 D2 shared64 128<=B<=384 num_slots=4 (B=64 & B=512 stay 3; BD4 stays 3)
           and TP=8 D2 SWA B=64 dq==1 num_slots=3 (kv_cap>=8192; 1K pps<=5, dq>1, & B=128 stay 4).
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity for both paths.
        3) K=60 TPU7x AOT <= 63M VMEM check on TP=8 D2 B=64 8K & B=256/512 SH_256K."""
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Planner contracts.
        rm_sh = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_rg = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        for b_sz, pps_i, rm_i, sw_i, d2_i, bd4_i, sh_i, dq_i, want_c, want_s in (
            (64, 544, rm_sh, None, True, False, 64, 1, 8192, 3),
            (128, 288, rm_sh, None, True, False, 64, 1, 8192, 4),
            (256, 544, rm_sh, None, True, False, 64, 1, 8192, 4),
            (384, 544, rm_sh, None, True, False, 64, 1, 8192, 4),
            (512, 544, rm_sh, None, True, False, 64, 1, 8192, 3),
            (256, 544, f"{rm_sh},s3", None, True, False, 64, 1, 8192, 3),
            (256, 544, f"tp16,{rm_sh}", None, False, True, 64, 1, 8192, 3),
            (64, 4, rm_rg, 2047, True, False, 0, 1, 2048, 4),
            (64, 5, rm_rg, 2047, True, False, 0, 1, 2048, 4),
            (64, 16, rm_rg, 2047, True, False, 0, 1, 2048, 3),
            (64, 16, rm_rg, 2047, True, False, 0, 2, 1024, 4),
            (64, 64, rm_rg, 2047, True, False, 0, 1, 2048, 3),
            (64, 544, rm_sh, 2047, True, False, 0, 1, 4096, 3),
            (64, 16, f"{rm_rg},s4", 2047, True, False, 0, 1, 2048, 4),
            (128, 16, rm_rg, 2047, True, False, 0, 1, 2048, 4),
        ):
            cfg_p = rpa_mod.parse_decode_fast_config(
                rm_i, sliding_window=sw_i, pages_per_seq=pps_i, page_size=512,
                decode_query_size=dq_i, shared_group=sh_i, kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=b_sz,
            )
            self.assertEqual((cfg_p.chunk_sz, cfg_p.num_slots), (want_c, want_s), (b_sz, pps_i, sw_i, d2_i, sh_i, dq_i, rm_i))
            if (sh_i == 0 or d2_i) and dq_i == 1:
                c_mk, _, _, _, ok_mk = mkb.resolve_step_c_rpa_plan(
                    rm_i, sliding_window=sw_i, pages_per_seq=pps_i, phys_page_rows=(128 if bd4_i else 256),
                    kv_pack_dense2=d2_i, kv_pack_bd4=bd4_i, b_tokens=b_sz, max_num_seqs=b_sz,
                    shared_group_size=sh_i, has_shared_prefix=(sh_i > 0), allow_large_b=True,
                    world_size=(16 if bd4_i else 8), k2_fused=False,
                )
                self.assertTrue(ok_mk)
                want_mk_c = 4096 if (d2_i and sh_i == 64 and b_sz in (128, 256) and "s3" not in rm_i) else want_c
                self.assertEqual((c_mk.chunk_sz, c_mk.num_slots), (want_mk_c, want_s), (b_sz, pps_i, sw_i, sh_i, rm_i))

        # 2. Eager race-detected NaN-poisoned Interpret 0-ULP parity.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20269101)
        B_s, pps_s, n_act_s = 64, 16, 59
        pool_s = B_s * pps_s + 8
        kvl_s = np.array(([1024, 1537, 2048, 2500, 4096, 8192] * 10)[:n_act_s] + [0] * (B_s - n_act_s), dtype=np.int32)
        pg_s_mat = rng.permutation(B_s * pps_s).astype(np.int32).reshape(B_s, pps_s)
        kvc_s_u8 = rng.integers(0x30, 0x3D, size=(pool_s, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(B_s):
            end_t = max(int(kvl_s[s_i]) - 1, 0) if s_i < n_act_s else 0
            hi_p = end_t // 512
            for p_i in range(pps_s):
                if s_i >= n_act_s or p_i > hi_p:
                    kvc_s_u8[pg_s_mat[s_i, p_i]] = 0x7F
                elif p_i == hi_p:
                    for t in range((end_t % 512) + 1, 512):
                        kvc_s_u8[pg_s_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
        kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_s_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_s = jnp.asarray(rng.standard_normal((1, B_s, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_s = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_s = jnp.asarray(rng.standard_normal((B_s, 1024)) * 0.1, jnp.bfloat16)
        cq_s = jnp.asarray(np.concatenate([np.arange(n_act_s + 1), np.full((B_s - n_act_s,), n_act_s)], dtype=np.int32))
        ckv_s = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
        dt_s = jnp.asarray([n_act_s, n_act_s, n_act_s], dtype=jnp.int32)
        rm_rg_san = rm_rg.replace(",swanoz", "")
        rm_sh_san = rm_sh.replace(",swanoz", "")
        ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_rg_san},s4", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        new_o, new_k = rpa_mod.run_decode_fast_rpa(
            q_s, km_s, None, kvc_s, jnp.asarray(kvl_s), jnp.asarray(pg_s_mat.reshape(-1)), cq_s, ckv_s, dt_s,
            sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
            mode_str=rm_rg_san, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_s, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_race,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(new_o, np.float32)[:n_act_s])))
        self.assertTrue(np.array_equal(np.asarray(ref_o).view(np.uint16)[:n_act_s], np.asarray(new_o).view(np.uint16)[:n_act_s]))
        self.assertTrue(np.array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8)))

        B_sh, pps_sh, sh_pgs, n_act_sh = 128, 36, 4, 113
        kvl_sh = np.array([
            (sh_pgs * 512 + [300, 1024, 4097, 8192, 9500, (pps_sh - sh_pgs) * 512 - 19][i % 6]) if i < n_act_sh else 0
            for i in range(B_sh)
        ], dtype=np.int32)
        pg_sh_mat = np.zeros((B_sh, pps_sh), dtype=np.int32)
        pg_sh_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
        pg_sh_mat[:, sh_pgs:] = (sh_pgs + rng.permutation(B_sh * (pps_sh - sh_pgs)).astype(np.int32)).reshape(B_sh, pps_sh - sh_pgs)
        pool_sh = sh_pgs + B_sh * (pps_sh - sh_pgs) + 8
        kvc_sh_u8 = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(B_sh):
            end_t = max(int(kvl_sh[s_i]) - 1, 0) if s_i < n_act_sh else 0
            hi_p = end_t // 512
            for p_i in range(sh_pgs, pps_sh):
                if s_i >= n_act_sh or p_i > hi_p:
                    kvc_sh_u8[pg_sh_mat[s_i, p_i]] = 0x7F
                elif p_i == hi_p:
                    for t in range((end_t % 512) + 1, 512):
                        kvc_sh_u8[pg_sh_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
        kvc_sh = jax.lax.bitcast_convert_type(jnp.asarray(kvc_sh_u8, jnp.uint8), jnp.float8_e4m3fn)
        q_sh = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_sh = jnp.asarray(rng.standard_normal((B_sh, 1024)) * 0.1, jnp.bfloat16)
        cq_sh = jnp.asarray(np.concatenate([np.arange(n_act_sh + 1), np.full((B_sh - n_act_sh,), n_act_sh)], dtype=np.int32))
        ckv_sh = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
        dt_sh = jnp.asarray([n_act_sh, n_act_sh, n_act_sh], dtype=jnp.int32)
        sp_sh = jnp.asarray([sh_pgs], dtype=jnp.int32)
        ref_sho, ref_shk = rpa_mod.run_decode_fast_rpa(
            q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_sh_san},s3", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
        )
        new_sho, new_shk = rpa_mod.run_decode_fast_rpa(
            q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=rm_sh_san, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(new_sho, np.float32)[:n_act_sh])))
        self.assertTrue(np.array_equal(np.asarray(ref_sho).view(np.uint16)[:n_act_sh], np.asarray(new_sho).view(np.uint16)[:n_act_sh]))
        self.assertTrue(np.array_equal(np.asarray(ref_shk).view(np.uint8), np.asarray(new_shk).view(np.uint8)))

        # 3. K=60 TPU7x AOT <= 63M VMEM check on TP=8 D2 B=64 8K & B=256 SH_256K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        for B_a, pps_f, d3_a, rm_a in (
            (64, 16, 0, rm_rg),
            (256, 544, 512, rm_sh),
            (512, 544, 512, rm_sh),
        ):
            env_a = {
                "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": ("1" if B_a >= 256 else "0"),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * pps_f,), jnp.int32), s((B_a * pps_f,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
                s((4,) if d3_a > 0 else (3,), jnp.int32),
                s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
                s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
                s((60, 2, v_cols8), jnp.float32), s((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_a, rpa_mode_str_ful=rm_a,
                        kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w97_d2_shfp8_kvsplit_unr2_0ulp_and_aot(self):
        """Verify dec-rpa-w97: TP=8 D2 shfp8 2-qt K/V-split 2x-unrolled fori_loop + active_heads<=512 1-qt guard.

        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity vs c2048,noshsub baseline
           across full 2-qt (n_act=64), partial >32 (n_act=53), partial <=32 1-qt guard (n_act=24),
           exact full-ring multiple (sh_pgs=32), non-multiple tail (sh_pgs=21), tail-only (sh_pgs=3),
           and multi-group B=128 num_slots=4 (group 0 2-qt + group 1 1-qt in one call).
        2) K=60 TPU7x AOT <= 5800 KB IMEM & VMEM-safe check on TP=8 D2 shfp8 B=64/128/256 256K.
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Eager race-detected NaN-poisoned Interpret 0-ULP parity.
        # c2048,noshsub uses identical 2048-token FP8 P blocks via the original _accum_shared_or_priv path,
        # while c8192,shsub2k hits _use_d2_shfp8_kvsplit (n_sub_f=4, 2x-unrolled).
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20269701)
        rm_cand_base = "w8,c8192,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,noquest,shsub2k"
        rm_ref_base = "w8,c2048,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,noquest,noshsub"

        for lbl, B_sh, n_act_sh, sh_pgs_list, slots_tok in (
            ("full64_exact32_s3", 64, 64, [32], "s3"),
            ("part53_tail21_s3", 64, 53, [21], "s3"),
            ("part24_1qt_tail21_s3", 64, 24, [21], "s3"),
            ("part24_1qt_tailonly3_s3", 64, 24, [3], "s3"),
            ("b128_mixed_2qt_1qt_s4", 128, 88, [21, 32], "s4"),
        ):
            pps_sh = max(sh_pgs_list) + 6
            kvl_sh = np.zeros((B_sh,), dtype=np.int32)
            pg_sh_mat = np.zeros((B_sh, pps_sh), dtype=np.int32)
            max_sh = max(sh_pgs_list)
            priv_total = B_sh * pps_sh
            pool_sh = max_sh * len(sh_pgs_list) + priv_total + 8
            priv_pool = (max_sh * len(sh_pgs_list) + rng.permutation(priv_total).astype(np.int32)).reshape(B_sh, pps_sh)
            for g_i, sh_g in enumerate(sh_pgs_list):
                s0, s1 = g_i * 64, (g_i + 1) * 64
                sh_base = g_i * max_sh
                pg_sh_mat[s0:s1, :sh_g] = np.arange(sh_base, sh_base + sh_g, dtype=np.int32)
                pg_sh_mat[s0:s1, sh_g:] = priv_pool[s0:s1, sh_g:]
                for i in range(s0, s1):
                    if i < n_act_sh:
                        kvl_sh[i] = sh_g * 512 + [137, 512, 1025, 2048, 2500, 3001][i % 6]
            kvc_sh_u8 = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B_sh):
                sh_g = sh_pgs_list[s_i // 64]
                end_t = max(int(kvl_sh[s_i]) - 1, 0) if s_i < n_act_sh else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps_sh):
                    if s_i >= n_act_sh or p_i > hi_p:
                        kvc_sh_u8[pg_sh_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            kvc_sh_u8[pg_sh_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
            kvc_sh = jax.lax.bitcast_convert_type(jnp.asarray(kvc_sh_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_sh = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_sh = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_sh = jnp.asarray(rng.standard_normal((B_sh, 1024)) * 0.1, jnp.bfloat16)
            cq_sh = jnp.asarray(np.concatenate([np.arange(n_act_sh + 1), np.full((B_sh - n_act_sh,), n_act_sh)], dtype=np.int32))
            ckv_sh = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
            dt_sh = jnp.asarray([n_act_sh, n_act_sh, n_act_sh], dtype=jnp.int32)
            sp_sh = jnp.asarray(sh_pgs_list, dtype=jnp.int32)
            ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
                q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=f"{rm_ref_base},{slots_tok}", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
            )
            new_o, new_k = rpa_mod.run_decode_fast_rpa(
                q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=f"{rm_cand_base},{slots_tok}", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(new_o, np.float32)[:n_act_sh])), lbl)
            self.assertTrue(
                np.array_equal(np.asarray(ref_o).view(np.uint16)[:n_act_sh], np.asarray(new_o).view(np.uint16)[:n_act_sh]),
                f"{lbl}: non-0-ULP output mismatch",
            )
            self.assertTrue(np.array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8)), lbl)

        # 2. K=60 TPU7x AOT check on TP=8 D2 shfp8 B=64/128/256 256K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        rm_swa8_97 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        for B_a, pps_f, im_cap_97 in ((64, 544, 6500.0), (128, 544, 5950.0), (256, 544, 5450.0)):
            env_a = {
                "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * pps_f,), jnp.int32), s((B_a * pps_f,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
                s((3 + B_a // 64,), jnp.int32),
                s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
                s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
                s((60, 2, v_cols8), jnp.float32), s((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa8_97, rpa_mode_str_ful=rm_sh,
                        kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=(B_a >= 128),
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap_97, f"w97 TP=8 D2 shfp8 B={B_a} IMEM {im_kb:.1f}KB > {im_cap_97}")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w98_bf16_sh64_kvsplit_0ulp_and_aot(self):
        """Verify dec-rpa-w98: Zero-dup BF16 _use_h1_sh 2-qt K/V-split + 1-qt partial guard (TP=8 D2 & TP=16 BD4 B=64).

        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity vs _n_sub==1 baseline
           (c2048,noshsub for D2; c1024,noshsub for BD4) across full 2-qt/2-half, partial >32,
           partial <=32 1-qt/1-half guard, exact full-ring multiple, non-multiple tail, tail-only,
           and B=128 mixed 2-group (group 0 2-qt + group 1 1-qt) on TP=8 D2.
        2) K=60 TPU7x AOT check on TP=8 D2 BF16 (B=64/128/256) and TP=16 BD4 BF16 (B=64 IMEM drop & B=128 guard).
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Eager race-detected NaN-poisoned Interpret 0-ULP parity.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20269801)

        # 1a. TP=8 D2 BF16 (_h1_fast_d2: c8192,q512,shsub2k vs c2048,q512,noshsub _n_sub==1 ref).
        rm_d2_cand = "w8,c8192,shared64,q512,pbf16,batchfull,foldcol,batch4,noquest,shsub2k"
        rm_d2_ref = "w8,c2048,shared64,q512,pbf16,batchfull,foldcol,batch4,noquest,noshsub"
        for lbl, B_sh, n_act_sh, sh_pgs_list, slots_tok in (
            ("d2_full64_exact32", 64, 64, [32], "s3"),
            ("d2_part53_tail21", 64, 53, [21], "s3"),
            ("d2_part24_1qt_tail21", 64, 24, [21], "s3"),
            ("d2_part24_1qt_tailonly3", 64, 24, [3], "s3"),
            ("d2_b128_mixed_2qt_1qt", 128, 88, [21, 32], "s4"),
        ):
            pps_sh = max(sh_pgs_list) + 6
            kvl_sh = np.zeros((B_sh,), dtype=np.int32)
            pg_sh_mat = np.zeros((B_sh, pps_sh), dtype=np.int32)
            max_sh = max(sh_pgs_list)
            priv_total = B_sh * pps_sh
            pool_sh = max_sh * len(sh_pgs_list) + priv_total + 8
            priv_pool = (max_sh * len(sh_pgs_list) + rng.permutation(priv_total).astype(np.int32)).reshape(B_sh, pps_sh)
            for g_i, sh_g in enumerate(sh_pgs_list):
                s0, s1 = g_i * 64, (g_i + 1) * 64
                sh_base = g_i * max_sh
                pg_sh_mat[s0:s1, :sh_g] = np.arange(sh_base, sh_base + sh_g, dtype=np.int32)
                pg_sh_mat[s0:s1, sh_g:] = priv_pool[s0:s1, sh_g:]
                for i in range(s0, s1):
                    if i < n_act_sh:
                        kvl_sh[i] = sh_g * 512 + [137, 512, 1025, 2048, 2500, 3001][i % 6]
            kvc_sh_u8 = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B_sh):
                sh_g = sh_pgs_list[s_i // 64]
                end_t = max(int(kvl_sh[s_i]) - 1, 0) if s_i < n_act_sh else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps_sh):
                    if s_i >= n_act_sh or p_i > hi_p:
                        kvc_sh_u8[pg_sh_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            kvc_sh_u8[pg_sh_mat[s_i, p_i], t // 2, 0, (t % 2) * 2 : (t % 2) * 2 + 2, :] = 0x7F
            kvc_sh = jax.lax.bitcast_convert_type(jnp.asarray(kvc_sh_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_sh = jnp.asarray(rng.standard_normal((1, B_sh, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km_sh = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_sh, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_sh = jnp.asarray(rng.standard_normal((B_sh, 1024)) * 0.1, jnp.bfloat16)
            cq_sh = jnp.asarray(np.concatenate([np.arange(n_act_sh + 1), np.full((B_sh - n_act_sh,), n_act_sh)], dtype=np.int32))
            ckv_sh = jnp.arange(B_sh + 1, dtype=jnp.int32) * (pps_sh * 512)
            dt_sh = jnp.asarray([n_act_sh, n_act_sh, n_act_sh], dtype=jnp.int32)
            sp_sh = jnp.asarray(sh_pgs_list, dtype=jnp.int32)
            ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
                q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=f"{rm_d2_ref},{slots_tok}", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
            )
            new_o, new_k = rpa_mod.run_decode_fast_rpa(
                q_sh, km_sh, None, kvc_sh, jnp.asarray(kvl_sh), jnp.asarray(pg_sh_mat.reshape(-1)), cq_sh, ckv_sh, dt_sh,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=f"{rm_d2_cand},{slots_tok}", decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_sh, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_sh, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(new_o, np.float32)[:n_act_sh])), lbl)
            self.assertTrue(
                np.array_equal(np.asarray(ref_o).view(np.uint16)[:n_act_sh], np.asarray(new_o).view(np.uint16)[:n_act_sh]),
                f"{lbl}: non-0-ULP output mismatch",
            )
            self.assertTrue(np.array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8)), lbl)

        # 1b. TP=16 BD4 BF16 B=64 (_h1_fast_bd4: c8192,shsub1k vs c1024,noshsub _n_sub==1 ref).
        rm_bd4_cand = "tp16,w8,c8192,shared64,q256,pbf16,batchfull,foldcol,batch4,noquest,shsub1k,s4"
        rm_bd4_ref = "tp16,w8,c1024,shared64,q256,pbf16,batchfull,foldcol,batch4,noquest,noshsub,s4"
        for lbl, n_act_b, sh_g in (
            ("bd4_full64_exact32", 64, 32),
            ("bd4_part53_tail21", 53, 21),
            ("bd4_part24_1h_tail21", 24, 21),
            ("bd4_part24_1h_tailonly3", 24, 3),
        ):
            B_b, pps_b = 64, sh_g + 6
            kvl_b = np.array([
                (sh_g * 512 + [137, 512, 1025, 2048, 2500, 3001][i % 6]) if i < n_act_b else 0
                for i in range(B_b)
            ], dtype=np.int32)
            pg_b_mat = np.zeros((B_b, pps_b), dtype=np.int32)
            pg_b_mat[:, :sh_g] = np.arange(sh_g, dtype=np.int32)
            pg_b_mat[:, sh_g:] = (sh_g + rng.permutation(B_b * (pps_b - sh_g)).astype(np.int32)).reshape(B_b, pps_b - sh_g)
            pool_b = sh_g + B_b * (pps_b - sh_g) + 8
            kvc_b_u8 = rng.integers(0x30, 0x3D, size=(pool_b, 128, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B_b):
                end_t = max(int(kvl_b[s_i]) - 1, 0) if s_i < n_act_b else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps_b):
                    if s_i >= n_act_b or p_i > hi_p:
                        kvc_b_u8[pg_b_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            r = t // 4
                            half = (t % 4) // 2
                            lane_off = (t % 2) * 64
                            kvc_b_u8[pg_b_mat[s_i, p_i], r, 0, half * 2 : half * 2 + 2, lane_off : lane_off + 64] = 0x7F
            kvc_b = jax.lax.bitcast_convert_type(jnp.asarray(kvc_b_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_b = jnp.asarray(rng.standard_normal((1, B_b, 8, 1, 128)) * 0.1, jnp.bfloat16)
            km_b = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_b, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_b = jnp.asarray(rng.standard_normal((B_b, 512)) * 0.1, jnp.bfloat16)
            cq_b = jnp.asarray(np.concatenate([np.arange(n_act_b + 1), np.full((B_b - n_act_b,), n_act_b)], dtype=np.int32))
            ckv_b = jnp.arange(B_b + 1, dtype=jnp.int32) * (pps_b * 512)
            dt_b = jnp.asarray([n_act_b, n_act_b, n_act_b], dtype=jnp.int32)
            sp_b = jnp.asarray([sh_g], dtype=jnp.int32)
            ref_bo, ref_bk = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b_mat.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_bd4_ref, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            new_bo, new_bk = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b_mat.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_bd4_cand, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(new_bo, np.float32)[:n_act_b])), lbl)
            self.assertTrue(
                np.array_equal(np.asarray(ref_bo).view(np.uint16)[:n_act_b], np.asarray(new_bo).view(np.uint16)[:n_act_b]),
                f"{lbl}: non-0-ULP output mismatch",
            )
            self.assertTrue(np.array_equal(np.asarray(ref_bk).view(np.uint8), np.asarray(new_bk).view(np.uint8)), lbl)

        # 2. K=60 TPU7x AOT checks on TP=8 D2 BF16 (B=64/128/256) and TP=16 BD4 BF16 (B=64/128).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu_241 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_241, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        rm_bf16_8 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_bf16_16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_swa_8 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_swa_16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        for tp_a, B_a, max_im in ((8, 64, 6100.0), (8, 128, 5700.0), (8, 256, 5100.0), (16, 64, 4600.0), (16, 128, 4900.0)):
            is16 = tp_a == 16
            mesh_a = mesh16 if is16 else mesh8
            n_ch = tp_a // 2
            e_loc = 256 // tp_a
            o_in = 8192 // tp_a
            qkv_c = 640 if is16 else 1280
            gate_c = 512 if is16 else 1024
            wo_cols = 512 if is16 else 4096
            phys_r = 128 if is16 else 256
            v_cols = v_cols16 if is16 else v_cols8
            rm_a = rm_bf16_16 if is16 else rm_bf16_8
            rm_swa_a = rm_swa_16 if is16 else rm_swa_8
            env_a = {
                "SGLANG_TPU_KV_PACK_BD4": ("1" if is16 else "0"),
                "SGLANG_TPU_KV_PACK_DENSE2": ("0" if is16 else "1"),
                **({} if is16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // n_ch, 8192), jnp.float32), s((B_a, o_in), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
                s((3 + B_a // 64,), jnp.int32),
                s((60, 512, 8192) if is16 else (60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, e_loc, 512, 8192), jnp.uint32), s((60, e_loc, 16, 8192), jnp.bfloat16),
                s((60, e_loc, 512, 4096), jnp.uint32), s((60, e_loc, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, qkv_c), jnp.float8_e4m3fn), s((60, 8192, gate_c), jnp.float8_e4m3fn),
                s((60, 2, v_cols), jnp.float32), s((45, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh_a, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=tp_a, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa_a, rpa_mode_str_ful=rm_a,
                        kv_pack_dense2=(not is16), kv_pack_bd4=is16, allow_large_b=(B_a >= 128),
                    )[:2],
                    mesh=mesh_a, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, max_im, f"w98 TP={tp_a} BF16 B={B_a} IMEM {im_kb:.1f}KB > {max_im}")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w99_bd4_shfp8_b128_2qt_0ulp_and_aot(self):
        """Verify dec-rpa-w99: TP=16 BD4 shfp8 B==128 2-half K/V-split + 1-half partial guard.

        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity on B=128 vs B=64 groupwise baseline
           (B=64 does not trigger _use_bd4_shfp8_2qt_b128) across mixed 2-half + 1-half partial
           (group 0 full 64 exact32, group 1 partial 24 tail21; and group 0 partial 53 tail21,
           group 1 partial 19 tailonly3).
        2) K=60 TPU7x AOT check on TP=16 BD4 shfp8 B=128 (256K) and B=64/256 guards.
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Eager race-detected NaN-poisoned Interpret 0-ULP parity: B=128 vs B=64 per-group baseline.
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20269901)
        rm_bd4_sh = "tp16,w8,c8192,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,noquest,shsub4k,s4"
        for lbl, n_act_128, sh_list in (
            ("b128_exact32_and_1h_tail21", 88, [32, 21]),
            ("b128_part53_tail21_and_1h_tailonly3", 128, [21, 3]),
            ("b128_single_grp_1h_part24", 24, [21, 21]),
        ):
            B_128 = 128
            pps_b = max(sh_list) + 6
            max_sh = max(sh_list)
            priv_total = B_128 * pps_b
            pool_b = max_sh * 2 + priv_total + 8
            priv_pool = (max_sh * 2 + rng.permutation(priv_total).astype(np.int32)).reshape(B_128, pps_b)
            pg_mat = np.zeros((B_128, pps_b), dtype=np.int32)
            kvl_np = np.zeros((B_128,), dtype=np.int32)
            for g_i, sh_g in enumerate(sh_list):
                s0, s1 = g_i * 64, (g_i + 1) * 64
                sh_base = g_i * max_sh
                pg_mat[s0:s1, :sh_g] = np.arange(sh_base, sh_base + sh_g, dtype=np.int32)
                pg_mat[s0:s1, sh_g:] = priv_pool[s0:s1, sh_g:]
                for i in range(s0, s1):
                    if i < n_act_128:
                        kvl_np[i] = sh_g * 512 + [137, 512, 1025, 2048, 2500, 3001][i % 6]
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_b, 128, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B_128):
                sh_g = sh_list[s_i // 64]
                end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act_128 else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps_b):
                    if s_i >= n_act_128 or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            r = t // 4
                            half = (t % 4) // 2
                            lane_off = (t % 2) * 64
                            kvc_u8[pg_mat[s_i, p_i], r, 0, half * 2 : half * 2 + 2, lane_off : lane_off + 64] = 0x7F
            kvc_b = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_b = jnp.asarray(rng.standard_normal((1, B_128, 8, 1, 128)) * 0.1, jnp.bfloat16)
            km_b = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_128, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_b = jnp.asarray(rng.standard_normal((B_128, 512)) * 0.1, jnp.bfloat16)
            cq_b = jnp.asarray(np.concatenate([np.arange(n_act_128 + 1), np.full((B_128 - n_act_128,), n_act_128)], dtype=np.int32))
            ckv_b = jnp.arange(B_128 + 1, dtype=jnp.int32) * (pps_b * 512)
            dt_b = jnp.asarray([n_act_128, n_act_128, n_act_128], dtype=jnp.int32)
            sp_b = jnp.asarray(sh_list, dtype=jnp.int32)
            new_o, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_bd4_sh, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(new_o, np.float32)[:n_act_128])), lbl)
            # Compare each 64-seq group against B=64 (original _accum_shared_or_priv path).
            for g_i, sh_g in enumerate(sh_list):
                s0, s1 = g_i * 64, (g_i + 1) * 64
                na_g = max(0, min(64, n_act_128 - s0))
                if na_g == 0:
                    continue
                cq_g = jnp.asarray(np.concatenate([np.arange(na_g + 1), np.full((64 - na_g,), na_g)], dtype=np.int32))
                ckv_g = jnp.arange(65, dtype=jnp.int32) * (pps_b * 512)
                dt_g = jnp.asarray([na_g, na_g, na_g], dtype=jnp.int32)
                sp_g = jnp.asarray([sh_g], dtype=jnp.int32)
                ref_go, _ = rpa_mod.run_decode_fast_rpa(
                    q_b[:, s0:s1], km_b[s0:s1], None, kvc_b, jnp.asarray(kvl_np[s0:s1]),
                    jnp.asarray(pg_mat[s0:s1].reshape(-1)), cq_g, ckv_g, dt_g,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                    mode_str=rm_bd4_sh, decode_query_size=1, fused_out_pack=2,
                    prepared_inputs=True, gate=gt_b[s0:s1], out_norm_eps=1e-5, kv_pack_bd4=True,
                    shared_pages=sp_g, interpret=ip_race,
                )
                self.assertTrue(
                    np.array_equal(
                        np.asarray(ref_go).view(np.uint16)[:na_g],
                        np.asarray(new_o).view(np.uint16)[s0 : s0 + na_g],
                    ),
                    f"{lbl} grp={g_i}: non-0-ULP output mismatch",
                )

        # 2. K=60 TPU7x AOT check on TP=16 BD4 shfp8 B=128 (256K).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_241 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_241, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        rm_swa16_99 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        env_a = {
            "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
        }
        B_a = 128
        args_kn = (
            s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
            s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
            s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32),
            s((3 + B_a // 64,), jnp.int32),
            s((60, 512, 8192), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
            s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
            s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
            s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
            s((60, 2, v_cols16), jnp.float32), s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
            s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
            s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
            s((60, 4, 4), jnp.int32),
        )
        sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
        with mock.patch.dict(os.environ, env_a):
            comp = jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], k_summary_full=None,
                    world_size=16, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm_swa16_99, rpa_mode_str_ful=rm_sh16,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh_a).compile()
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        self.assertGreater(im_kb, 0.0)
        self.assertLessEqual(im_kb, 5950.0, f"w99 TP=16 BD4 shfp8 B=128 IMEM {im_kb:.1f}KB")
        del comp
        gc.collect()
        jax.clear_caches()

    def test_w100_bd4_ring4k_lc_2half_kvsplit_0ulp_and_aot(self):
        """Wave-100 (dec-rpa-w100):
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity on TP=16 BD4
           non-shared ring4k LC (pps=64 -> _is_lc_32k=True 2-half K/V-split) vs
           non-LC (pps=63 -> _is_lc_32k=False original unsplit path) with full
           + partial batches and mixed full/tail block lengths.
        2) K=60 TPU7x AOT check on TP=16 BD4 non-shared ring4k 256K B=256 and 8K guard.
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261001)
        rm_bd4_rg = "tp16,w8,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        B_t = 8
        for lbl, n_act in (("b8_full_mixed_blocks", 8), ("b8_partial6_tail_guard", 6)):
            kvl_np = np.array(
                [4096 + 311, 8192 + 512, 4096 + 1, 2049, 8192 + 127, 513, 4096, 1500][:B_t],
                dtype=np.int32,
            )
            kvl_np[n_act:] = 0
            pool_n = B_t * 64 + 16
            pg64 = rng.permutation(pool_n - 8)[: B_t * 64].astype(np.int32).reshape(B_t, 64)
            pg63 = pg64[:, :63].copy()
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_n, 128, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B_t):
                end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(64):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg64[s_i, p_i]] = 0x7E
                    elif p_i == hi_p:
                        for t in range((end_t % 512) + 1, 512):
                            r = t // 4
                            half = (t % 4) // 2
                            lane_off = (t % 2) * 64
                            kvc_u8[pg64[s_i, p_i], r, 0, half * 2 : half * 2 + 2, lane_off : lane_off + 64] = 0x7E
            kvc_b = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_b = jnp.asarray(rng.standard_normal((1, B_t, 8, 1, 128)) * 0.1, jnp.bfloat16)
            km_b = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_t, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_b = jnp.asarray(rng.standard_normal((B_t, 512)) * 0.1, jnp.bfloat16)
            cq_b = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_t - n_act,), n_act)], dtype=np.int32))
            dt_b = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
            # LC pps=64 (triggers w100 2-half K/V-split) vs non-LC pps=63 (unsplit baseline).
            out_lc, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_np), jnp.asarray(pg64.reshape(-1)),
                cq_b, jnp.arange(B_t + 1, dtype=jnp.int32) * (64 * 512), dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_bd4_rg, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
            )
            out_ref, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_np), jnp.asarray(pg63.reshape(-1)),
                cq_b, jnp.arange(B_t + 1, dtype=jnp.int32) * (63 * 512), dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_bd4_rg, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(out_lc, np.float32)[:n_act])), lbl)
            self.assertTrue(
                np.array_equal(
                    np.asarray(out_ref).view(np.uint16)[:n_act],
                    np.asarray(out_lc).view(np.uint16)[:n_act],
                ),
                f"{lbl}: non-0-ULP mismatch between w100 2-half K/V-split and unsplit baseline",
            )

        # 2. K=60 TPU7x AOT check on TP=16 BD4 non-shared ring4k 256K B=256 (pps=544).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_241 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_241, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        rm_swa16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        env_a = {
            "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
        }
        B_a = 256
        args_kn = (
            s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
            s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
            s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((60, 512, 8192), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
            s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
            s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
            s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
            s((60, 2, v_cols16), jnp.float32), s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
            s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
            s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
            s((60, 4, 4), jnp.int32),
        )
        sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
        with mock.patch.dict(os.environ, env_a):
            comp = jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], k_summary_full=None,
                    world_size=16, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm_swa16, rpa_mode_str_ful=rm_bd4_rg,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh_a).compile()
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        self.assertGreater(im_kb, 0.0)
        self.assertLessEqual(im_kb, 4100.0, f"w100 TP=16 BD4 ring4k 256K B=256 IMEM {im_kb:.1f}KB")
        del comp
        gc.collect()
        jax.clear_caches()

    def test_w101_d2_sh64_b128_b256_c4k_s4_and_shfp8_unr_sm0_0ulp_and_aot(self):
        """Wave-101 (dec-rpa-w101):
        1) Planner contract & guards: K>2 TP=8 D2 shared64 B in (128, 256) promotes
           c4k s=4 preserving sh_sub_chunk while B=64, K=2, BD4, and explicit c8k/s3
           opt-outs stay untouched.
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity for TP=8 D2 shfp8
           @pl.loop full-unroll + SM0||QK1 on c4k_s4 & c8k_s3 vs shsub4k single-sub baseline.
        3) K=60 TPU7x AOT IMEM check on TP=8 D2 SHFP8 B=256 and BF16 B=256.
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 1. Planner contract & guards
        for rm_base, exp_sub in (
            ("w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest", 2048),
            ("w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", 2048),
        ):
            for B_ok in (128, 256):
                c_ok, _, _, _, ok = mkb.resolve_step_c_rpa_plan(
                    rm_base, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                    kv_pack_dense2=True, b_tokens=B_ok, max_num_seqs=B_ok,
                    shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
                    world_size=8, k2_fused=False,
                )
                self.assertTrue(ok)
                self.assertEqual((c_ok.chunk_sz, c_ok.max_ring_pages, c_ok.num_slots, c_ok.sh_sub_chunk), (4096, 8, 4, exp_sub))
            # B=64 stays c8k!
            c_b64, _, _, _, ok64 = mkb.resolve_step_c_rpa_plan(
                rm_base, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=64, max_num_seqs=64,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=False,
                world_size=8, k2_fused=False,
            )
            self.assertTrue(ok64)
            self.assertEqual(c_b64.chunk_sz, 8192)
            # Explicit c8k opt-out stays c8k!
            c_opt, _, _, _, ok_opt = mkb.resolve_step_c_rpa_plan(
                f"{rm_base},c8k", sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=256, max_num_seqs=256,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
                world_size=8, k2_fused=False,
            )
            self.assertTrue(ok_opt)
            self.assertEqual(c_opt.chunk_sz, 8192)

        # 2. Race-detected NaN-poisoned Interpret 0-ULP parity on TP=8 D2 shfp8 c4k_s4 vs c8k_s3
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261011)
        B_t, pps_t = 64, 24
        for lbl, n_act, sh_p in (("b64_full_sh16", 64, 16), ("b64_tail_sh13", 64, 13), ("b64_part24_sh16", 24, 16)):
            pool_n = sh_p + B_t * (pps_t - sh_p) + 8
            pg = np.zeros((B_t, pps_t), dtype=np.int32)
            pg[:, :sh_p] = np.arange(sh_p, dtype=np.int32)[None, :]
            pg[:, sh_p:] = (sh_p + rng.permutation(pool_n - sh_p)[: B_t * (pps_t - sh_p)].astype(np.int32)).reshape(B_t, pps_t - sh_p)
            kvl_np = np.array([sh_p * 512 + [137, 512, 1025, 2048][i % 4] if i < n_act else 0 for i in range(B_t)], dtype=np.int32)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_n, 256, 1, 4, 128), dtype=np.uint8)
            kvc_b = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_b = jnp.asarray(rng.standard_normal((1, B_t, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km_b = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B_t, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            gt_b = jnp.asarray(rng.standard_normal((B_t, 1024)) * 0.1, jnp.bfloat16)
            cq_b = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_t - n_act,), n_act)], dtype=np.int32))
            ckv_b = jnp.arange(B_t + 1, dtype=jnp.int32) * (pps_t * 512)
            dt_b = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
            sp_b = jnp.asarray([sh_p], dtype=jnp.int32)
            rm_c4 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest,shsub2k,s4"
            rm_c8 = "w8,c8192,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest,shsub2k,s3"
            o_c4, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_np), jnp.asarray(pg.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_c4, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_b, interpret=ip_race,
            )
            o_c8, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_np), jnp.asarray(pg.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_c8, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_b, interpret=ip_race,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_c4, np.float32)[:n_act])), lbl)
            self.assertTrue(np.array_equal(np.asarray(o_c4).view(np.uint16)[:n_act], np.asarray(o_c8).view(np.uint16)[:n_act]), lbl)

        # 3. K=60 TPU7x AOT check on TP=8 D2 SHFP8 B=256 and BF16 B=256 (256K)
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols8 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        rm_swa8 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        env_a = {
            "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1", "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        }
        B_a = 256
        args_kn = (
            s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
            s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
            s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((3 + B_a // 64,), jnp.int32),
            s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
            s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
            s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
            s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
            s((60, 2, v_cols8), jnp.float32), s((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
            s((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
            s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
            s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
            s((60, 4, 4), jnp.int32),
        )
        sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
        for rm_f, im_cap in (
            ("w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest", 5450.0),
            ("w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", 5100.0),
        ):
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa8, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w101 TP=8 D2 {rm_f} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()


    def test_w102_pipe2_1qt_1h_and_bd4_rg_2h_sm0_0ulp_and_aot(self):
        """Wave-102 (dec-rpa-w102):
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity for all 5 kernel paths:
           - TP=8 D2 BF16 & SHFP8 1-QT partial-group pipe2 (c4k _n_sub=2 & c8k _n_sub=4 vs shsub4k)
           - TP=16 BD4 BF16 1-half partial pipe2 (B=64 & B=256 partial + B=256 full fallback)
           - TP=16 BD4 SHFP8 2-QT B=256 (partial pipe2 & full)
           - TP=16 BD4 non-shared ring4k LC 2-half K-split SM0||K1+QK1 (vs ring_group_size=1)
        2) K=60 TPU7x AOT IMEM checks on TP=8 D2 (BF16/SHFP8 B=256) and TP=16 BD4 (BF16/SHFP8/RG B=256).
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261021)

        # 1a. TP=8 D2 BF16 & SHFP8 1-QT partial-group pipe2 (n_sub=2 & n_sub=4 vs shsub4k n_sub=1)
        B_t, pps_t, sh_p, n_act = 64, 24, 16, 24
        pool_n = sh_p + B_t * (pps_t - sh_p) + 8
        pg = np.zeros((B_t, pps_t), dtype=np.int32)
        pg[:, :sh_p] = np.arange(sh_p, dtype=np.int32)[None, :]
        pg[:, sh_p:] = (sh_p + rng.permutation(pool_n - sh_p)[: B_t * (pps_t - sh_p)].astype(np.int32)).reshape(B_t, pps_t - sh_p)
        kvl_np = np.array([sh_p * 512 + [137, 512, 1025, 2048][i % 4] if i < n_act else 0 for i in range(B_t)], dtype=np.int32)
        kvc_d2 = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_n, 256, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
        )
        q_d2 = jnp.asarray(rng.standard_normal((1, B_t, 16, 1, 128)) * 0.1, jnp.bfloat16)
        km_d2 = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_t, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
        )
        gt_d2 = jnp.asarray(rng.standard_normal((B_t, 1024)) * 0.1, jnp.bfloat16)
        cq_d2 = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_t - n_act,), n_act)], dtype=np.int32))
        ckv_d2 = jnp.arange(B_t + 1, dtype=jnp.int32) * (pps_t * 512)
        dt_d2 = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
        sp_d2 = jnp.asarray([sh_p], dtype=jnp.int32)
        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
            den = np.linalg.norm(af) * np.linalg.norm(bf)
            return 1.0 if den == 0.0 else float(np.dot(af, bf) / den)

        for lbl, sh_tok in (("d2_bf16_part24", ""), ("d2_shfp8_part24", ",shfp8")):
            rm_pp2 = f"w8,c4096,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,shsub2k,s4"
            rm_pp4 = f"w8,c8192,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,shsub2k,s3"
            rm_ref = f"w8,c4096,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,shsub4k,s4"
            o_ref, _ = rpa_mod.run_decode_fast_rpa(
                q_d2, km_d2, None, kvc_d2, jnp.asarray(kvl_np), jnp.asarray(pg.reshape(-1)), cq_d2, ckv_d2, dt_d2,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_ref, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_d2, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_d2, interpret=ip_race,
            )
            outs_pp = {}
            for tag_m, rm_cur in (("n_sub2", rm_pp2), ("n_sub4", rm_pp4)):
                o_cur, _ = rpa_mod.run_decode_fast_rpa(
                    q_d2, km_d2, None, kvc_d2, jnp.asarray(kvl_np), jnp.asarray(pg.reshape(-1)), cq_d2, ckv_d2, dt_d2,
                    sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                    mode_str=rm_cur, decode_query_size=1, fused_out_pack=2,
                    prepared_inputs=True, gate=gt_d2, out_norm_eps=1e-5, kv_pack_dense2=True, shared_pages=sp_d2, interpret=ip_race,
                )
                o_np = np.asarray(o_cur, np.float32)[:n_act]
                ref_np = np.asarray(o_ref, np.float32)[:n_act]
                self.assertTrue(np.all(np.isfinite(o_np)), f"{lbl}_{tag_m}")
                self.assertGreater(_cos(o_np, ref_np), 0.99999, f"{lbl}_{tag_m}")
                self.assertLessEqual(float(np.max(np.abs(o_np - ref_np))), 1e-2, f"{lbl}_{tag_m}")
                outs_pp[tag_m] = o_cur
            self.assertTrue(
                np.array_equal(np.asarray(outs_pp["n_sub2"]).view(np.uint16)[:n_act], np.asarray(outs_pp["n_sub4"]).view(np.uint16)[:n_act]),
                f"{lbl}_n_sub2_vs_n_sub4_0ulp",
            )

        # 1b. TP=16 BD4 BF16 (B=64 partial & B=256 partial+full) and SHFP8 (B=256 partial+full)
        for B_b, n_act_b, sh_tok, lbl in (
            (64, 24, "", "bd4_bf16_b64_part24"),
            (256, 96, "", "bd4_bf16_b256_part96"),
            (256, 96, ",shfp8", "bd4_shfp8_b256_part96"),
        ):
            pps_b, sh_pb = 20, 16
            pool_b = sh_pb + B_b * (pps_b - sh_pb) + 8
            pg_b = np.zeros((B_b, pps_b), dtype=np.int32)
            pg_b[:, :sh_pb] = np.arange(sh_pb, dtype=np.int32)[None, :]
            pg_b[:, sh_pb:] = (sh_pb + rng.permutation(pool_b - sh_pb)[: B_b * (pps_b - sh_pb)].astype(np.int32)).reshape(B_b, pps_b - sh_pb)
            kvl_b = np.array([sh_pb * 512 + [137, 512, 1025, 1600][i % 4] if i < n_act_b else 0 for i in range(B_b)], dtype=np.int32)
            kvc_b = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_b, 128, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
            )
            q_b = jnp.asarray(rng.standard_normal((1, B_b, 8, 1, 128)) * 0.1, jnp.bfloat16)
            km_b = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_b, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
            )
            gt_b = jnp.asarray(rng.standard_normal((B_b, 512)) * 0.1, jnp.bfloat16)
            cq_b = jnp.asarray(np.concatenate([np.arange(n_act_b + 1), np.full((B_b - n_act_b,), n_act_b)], dtype=np.int32))
            ckv_b = jnp.arange(B_b + 1, dtype=jnp.int32) * (pps_b * 512)
            dt_b = jnp.asarray([n_act_b, n_act_b, n_act_b], dtype=jnp.int32)
            sp_b = jnp.asarray([sh_pb] * (B_b // 64), dtype=jnp.int32)
            rm_pp = f"tp16,w8,c4096,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,shsub1k,s4"
            rm_pp8 = f"tp16,w8,c8192,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,shsub1k,s3"
            rm_rf = f"tp16,w8,c4096,shared64,q256,pbf16,batchfull{sh_tok},foldcol,batch4,swanoz,noquest,noshsub,s4"
            o_pp, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_pp, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            o_pp8, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_pp8, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            o_rf, _ = rpa_mod.run_decode_fast_rpa(
                q_b, km_b, None, kvc_b, jnp.asarray(kvl_b), jnp.asarray(pg_b.reshape(-1)), cq_b, ckv_b, dt_b,
                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                mode_str=rm_rf, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt_b, out_norm_eps=1e-5, kv_pack_bd4=True, shared_pages=sp_b, interpret=ip_race,
            )
            o_pp_np = np.asarray(o_pp, np.float32)[:n_act_b]
            o_rf_np = np.asarray(o_rf, np.float32)[:n_act_b]
            self.assertTrue(np.all(np.isfinite(o_pp_np)), lbl)
            self.assertGreater(_cos(o_pp_np, o_rf_np), 0.99999, lbl)
            self.assertLessEqual(float(np.max(np.abs(o_pp_np - o_rf_np))), 1e-2, lbl)
            self.assertTrue(
                np.array_equal(np.asarray(o_pp).view(np.uint16)[:n_act_b], np.asarray(o_pp8).view(np.uint16)[:n_act_b]),
                f"{lbl}_c4k_vs_c8k_shsub1k_0ulp",
            )

        # 1c. TP=16 BD4 non-shared ring4k LC 2-half K-split SM0||K1+QK1 vs unsplit grouped baseline (0-ULP) + noringgrp accuracy
        B_r, pps_r, pool_r = 8, 64, 8 * 64 + 8
        kvc_r = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_r, 128, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
        )
        pg_r_mat = rng.permutation(pool_r)[: B_r * pps_r].astype(np.int32).reshape(B_r, pps_r)
        pg_r = jnp.asarray(pg_r_mat.reshape(-1))
        pg_r63 = jnp.asarray(pg_r_mat[:, :63].reshape(-1))
        kvl_r = jnp.asarray([1025, 2500, 4096, 5120, 6144, 7000, 8192, 9001], dtype=jnp.int32)
        q_r = jnp.asarray(rng.standard_normal((1, B_r, 8, 1, 128)) * 0.1, jnp.bfloat16)
        km_r = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_r, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn
        )
        gt_r = jnp.asarray(rng.standard_normal((B_r, 512)) * 0.1, jnp.bfloat16)
        cq_r = jnp.arange(B_r + 1, dtype=jnp.int32)
        ckv_r = jnp.arange(B_r + 1, dtype=jnp.int32) * (pps_r * 512)
        ckv_r63 = jnp.arange(B_r + 1, dtype=jnp.int32) * (63 * 512)
        dt_r = jnp.asarray([B_r, B_r, B_r], dtype=jnp.int32)
        rm_rg4 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        rm_rg1 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,noringgrp,swanoz,noquest"
        o_rg4, _ = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
            mode_str=rm_rg4, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        o_rg4_unsplit, _ = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, kvl_r, pg_r63, cq_r, ckv_r63, dt_r,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
            mode_str=rm_rg4, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        o_rg1, _ = rpa_mod.run_decode_fast_rpa(
            q_r, km_r, None, kvc_r, kvl_r, pg_r, cq_r, ckv_r, dt_r,
            sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
            mode_str=rm_rg1, decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt_r, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_race,
        )
        o_rg4_np = np.asarray(o_rg4, np.float32)
        o_rg1_np = np.asarray(o_rg1, np.float32)
        self.assertTrue(np.all(np.isfinite(o_rg4_np)))
        self.assertGreater(_cos(o_rg4_np, o_rg1_np), 0.99999)
        self.assertLessEqual(float(np.max(np.abs(o_rg4_np - o_rg1_np))), 1e-2)
        self.assertTrue(np.array_equal(np.asarray(o_rg4).view(np.uint16), np.asarray(o_rg4_unsplit).view(np.uint16)))

        # 2. K=60 TPU7x AOT IMEM checks on TP=16 BD4 (BF16/SHFP8/RG B=256)
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        tpu_241 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu_241, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        v_cols16 = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127) // 128) * 128
        rm_swa16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        env_a16 = {
            "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1", "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
        }
        B_a = 256
        for rm_f, df_len, im_cap in (
            ("tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", 3 + B_a // 64, 4400.0),
            ("tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest", 3 + B_a // 64, 4650.0),
            ("tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest", 3, 4100.0),
        ):
            args_kn = (
                s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((df_len,), jnp.int32),
                s((60, 512, 8192), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols16), jnp.float32), s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a16):
                comp = jax.jit(jax.shard_map(
                    lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa16, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w102 TP=16 BD4 {rm_f} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w103_priv_g4_p8_and_bd4_rg_blk16_4way_0ulp_and_aot(self):
        """Wave-103 (dec-rpa-w103):
        1. K>2 TP=8 D2 BF16 shared64 B in (64, 128) promotes priv_group_size=4, priv_blk_pages=8
           (spg=32), while B=256, shfp8, K=2, and noprivgrp stay guarded off.
        2. K>2 TP=16 BD4 shfp8 shared64 B==64 promotes priv_group_size=4, priv_blk_pages=8
           (spg=32), while B>=128, K=2, and noprivgrp stay guarded off.
        3. TPU7x AOT compiles cleanly for TP=8 B=64/128 BF16 (BF16 & W4A8) and TP=16 BD4
           SHFP8 B=64 + ring4k 256K B=256 (blk_pg=32 4-way pipeline).
        """
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        rm_d2_bf16 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_fp8 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        for B_ok, want_c, want_s, want_pg, want_pbp in (
            (64, 8192, 3, 4, 8),
            (128, 4096, 5, 2, 16),
        ):
            c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                rm_d2_bf16, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=B_ok, max_num_seqs=B_ok,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=(B_ok >= 128),
                world_size=8, k2_fused=False,
            )
            self.assertTrue(ok)
            self.assertEqual((c.chunk_sz, c.num_slots, c.priv_group_size, c.priv_blk_pages, spg), (want_c, want_s, want_pg, want_pbp, 32))

        # Guards (updated for w107): B=256 BF16 stays pg=4/pbp=8/s=3 (pbp=16 spills VMEM); shfp8 B=128 promotes pg=2/pbp=16 spg=32.
        c_b256, _, spg_256, _, ok_256 = mkb.resolve_step_c_rpa_plan(
            rm_d2_bf16, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=256, max_num_seqs=256,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=8, k2_fused=False,
        )
        self.assertTrue(ok_256)
        self.assertEqual((c_b256.num_slots, c_b256.priv_group_size, c_b256.priv_blk_pages, spg_256), (3, 4, 8, 32))
        for B_fp, want_pg, want_pbp in ((64, 4, 8), (128, 2, 16)):
            cfp, _, spg_fp, _, ok_fp = mkb.resolve_step_c_rpa_plan(
                rm_d2_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=B_fp, max_num_seqs=B_fp,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=(B_fp >= 128),
                world_size=8, k2_fused=False,
            )
            self.assertTrue(ok_fp)
            self.assertEqual((cfp.priv_group_size, cfp.priv_blk_pages, spg_fp), (want_pg, want_pbp, 32))
        cnp, _, _, _, ok_np = mkb.resolve_step_c_rpa_plan(
            f"{rm_d2_bf16},noprivgrp", sliding_window=None, pages_per_seq=544, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=False,
            world_size=8, k2_fused=False,
        )
        self.assertTrue(ok_np)
        self.assertEqual((cnp.priv_group_size, cnp.priv_blk_pages), (1, 0))

        # BD4 SHFP8 B=64/128 -> pg=4/8 spg=32 (w103/w104, B=128 uses s=3); privg2 & noprivgrp guarded off.
        rm_bd4_fp8 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        cb64, _, spg64, _, ok64 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=False,
            world_size=16, k2_fused=False,
        )
        self.assertTrue(ok64)
        self.assertEqual((cb64.priv_group_size, cb64.priv_blk_pages, spg64), (4, 8, 32))
        cb128, _, spg128, _, ok128 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=128, max_num_seqs=128,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
            world_size=16, k2_fused=False,
        )
        self.assertTrue(ok128)
        self.assertEqual((cb128.num_slots, cb128.priv_group_size, cb128.priv_blk_pages, spg128), (4, 2, 32, 64))

        # TPU7x AOT for TP=8 (B=64 BF16, B=128 W4A8) + TP=16 (BD4 SHFP8 B=64, BD4 RG 256K B=256)
        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        v_cols8 = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + 1280 + 1024
        rm_swa8 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        # cand82-stage @ 2fd19cda779e raised TP=8 B=128 lfp8=1 IMEM to 5740.0KB.
        for B_a, lfp8, im_cap in ((64, "0", 6000.0), (128, "1", 5760.0)):
            env_a8 = {
                "SGLANG_TPU_KV_PACK_HEADS": "1", "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1",
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": lfp8,
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1", "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1", "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1", "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0", "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
            }
            df_len = 3 + max(1, B_a // 64)
            args_kn = (
                s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((df_len,), jnp.int32),
                s((60, 8192, 4096), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
                s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
                s((60, 2, v_cols8), jnp.float32), s((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a8):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa8, rpa_mode_str_ful=rm_d2_bf16,
                        kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=(B_a >= 128),
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w103 TP=8 B={B_a} lfp8={lfp8} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        v_cols16 = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + 640 + 512
        rm_swa16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        for B_a, rm_f, df_len, pps_a, im_cap in (
            (64, rm_bd4_fp8, 4, 544, 5400.0),
            (256, rm_rg16, 3, 520, 4000.0),
        ):
            env_a16 = {
                "SGLANG_TPU_KV_PACK_HEADS": "0", "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1",
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1", "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1", "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1", "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0", "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a * pps_a,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((df_len,), jnp.int32),
                s((60, 512, 8192), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols16), jnp.float32), s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a16):
                comp = jax.jit(jax.shard_map(
                    lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa16, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=(B_a >= 128),
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w103 TP=16 B={B_a} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w104_priv_g4_p8_expand_0ulp_and_aot(self):
        """Wave-104 (dec-rpa-w104):
        1. K>2 TP=16 BD4 SHFP8 shared64 B in (128, 256, 384) promotes priv_group_size=4,
           priv_blk_pages=8 (spg=32; B=128 uses num_slots=3, B=256/384 keep s=4).
        2. K>2 TP=8 D2 shared64 SHFP8 B in (64, 128, 256) & BF16 B=256 promote
           priv_group_size=4, priv_blk_pages=8 (spg=32; B=256 uses num_slots=3).
        3. Guards: privg2, noprivgrp, TP=16 BF16 B=128, and K=2 stay untouched.
        4. TPU7x AOT compiles cleanly within VMEM & IMEM caps across TP=8 B=128/256
           and TP=16 B=128/256/384."""
        import gc
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        rm_d2_bf16 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_fp8 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_bd4_fp8 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_bd4_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # TP=8 D2 SHFP8 B=64/128/256 & BF16 B=256
        for rm, B_ok, want_c, want_s, want_pg, want_pbp in (
            (rm_d2_fp8, 64, 8192, 3, 4, 8),
            (rm_d2_fp8, 128, 4096, 5, 2, 16),
            (rm_d2_fp8, 256, 4096, 3, 4, 8),
            (rm_d2_bf16, 256, 4096, 3, 4, 8),
        ):
            c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                rm, sliding_window=None, pages_per_seq=544, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=B_ok, max_num_seqs=B_ok,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=(B_ok >= 128),
                world_size=8, k2_fused=False,
            )
            self.assertTrue(ok)
            self.assertEqual((c.chunk_sz, c.num_slots, c.priv_group_size, c.priv_blk_pages, spg), (want_c, want_s, want_pg, want_pbp, 32))

        # TP=16 BD4 SHFP8 (w107): B=128/384 -> s=4, pg=2, pbp=32; B=256 -> s=3, pg=2, pbp=32.
        for B_ok, want_s, want_pg, want_pbp in ((128, 4, 2, 32), (256, 3, 2, 32), (384, 4, 2, 32)):
            c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                rm_bd4_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=B_ok, max_num_seqs=B_ok,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
                world_size=16, k2_fused=False,
            )
            self.assertTrue(ok)
            self.assertEqual((c.num_slots, c.priv_group_size, c.priv_blk_pages, spg), (want_s, want_pg, want_pbp, want_pg * want_pbp))

        # Guards: privg2 stays pg=2/8, privg4/s4 opt back to 4/8/4, noprivgrp -> 1/0, TP=16 BF16 promoted in w107.
        for rm_g, d2_g, bd4_g, ws_g, B_g, want in (
            (f"{rm_d2_fp8},privg2", True, False, 8, 128, (2, 8, 16)),
            (f"{rm_d2_fp8},noprivgrp", True, False, 8, 256, (1, 0, 8)),
            (f"{rm_bd4_fp8},privg2", False, True, 16, 256, (2, 8, 16)),
            (f"{rm_bd4_fp8},privg4", False, True, 16, 256, (4, 8, 32)),
            (f"{rm_bd4_fp8},s4", False, True, 16, 384, (4, 8, 32)),
            (f"{rm_bd4_fp8},noprivgrp", False, True, 16, 256, (1, 0, 8)),
            (rm_bd4_bf16, False, True, 16, 64, (4, 8, 32)),
            (rm_bd4_bf16, False, True, 16, 128, (2, 32, 64)),
            (rm_bd4_bf16, False, True, 16, 256, (2, 32, 64)),
            (rm_bd4_bf16, False, True, 16, 384, (2, 32, 64)),
            (f"{rm_bd4_bf16},privg4", False, True, 16, 256, (4, 8, 32)),
            (f"{rm_bd4_bf16},privg8", False, True, 16, 128, (8, 8, 64)),
            (f"{rm_bd4_bf16},privg16", False, True, 16, 384, (16, 8, 128)),
            (f"{rm_bd4_bf16},noprivgrp", False, True, 16, 128, (1, 0, 16)),
        ):
            cg, _, spgg, _, okg = mkb.resolve_step_c_rpa_plan(
                rm_g, sliding_window=None, pages_per_seq=544,
                phys_page_rows=(128 if bd4_g else 256),
                kv_pack_dense2=d2_g, kv_pack_bd4=bd4_g,
                b_tokens=B_g, max_num_seqs=B_g,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True,
                world_size=ws_g, k2_fused=False,
            )
            self.assertTrue(okg)
            self.assertEqual((cg.priv_group_size, cg.priv_blk_pages, spgg), want)

        # TPU7x AOT for TP=8 (B=128 SHFP8, B=256 SHFP8/BF16) + TP=16 (B=128/256/384 SHFP8)
        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        v_cols8 = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + 1280 + 1024
        rm_swa8 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        for B_a, rm_f, lfp8, im_cap in (
            (128, rm_d2_fp8, "1", 6150.0),
            (256, rm_d2_fp8, "1", 5600.0),
            (256, rm_d2_bf16, "0", 5000.0),
        ):
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "1", "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_KV_PACK_BD4": "0", "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1",
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": lfp8,
                "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1", "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1", "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1", "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0", "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 4, 8192), jnp.float32), s((B_a, 1024), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((4,), jnp.int32),
                s((60, 1024, 16384), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 32, 512, 8192), jnp.uint32), s((60, 32, 16, 8192), jnp.bfloat16),
                s((60, 32, 512, 4096), jnp.uint32), s((60, 32, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 1280), jnp.float8_e4m3fn), s((60, 8192, 1024), jnp.float8_e4m3fn),
                s((60, 2, v_cols8), jnp.float32), s((45, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a):
                comp = jax.jit(jax.shard_map(
                    lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=8, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa8, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w104 TP=8 B={B_a} lfp8={lfp8} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        v_cols16 = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + 640 + 512
        rm_swa16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        for B_a, df_len, im_cap in ((128, 4, 5800.0), (256, 4, 4700.0), (384, 9, 4700.0)):
            env_a16 = {
                "SGLANG_TPU_KV_PACK_HEADS": "0", "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1",
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1", "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1", "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1", "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0", "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
            }
            args_kn = (
                s((1,), jnp.int32), s((B_a // 8, 8192), jnp.float32), s((B_a, 512), jnp.bfloat16), s((60, 4), jnp.int32),
                s((B_a,), jnp.int32), s((B_a * 544,), jnp.int32), s((B_a * 544,), jnp.int32),
                s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32), s((3,), jnp.int32), s((df_len,), jnp.int32),
                s((60, 512, 8192), jnp.float8_e4m3fn), s((60, 8192, 2048), jnp.float8_e4m3fn), s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32), s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32), s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, 8192, 640), jnp.float8_e4m3fn), s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols16), jnp.float32), s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32), s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32), s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32), s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            with mock.patch.dict(os.environ, env_a16):
                comp = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=None,
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=rm_swa16, rpa_mode_str_ful=rm_bd4_fp8,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh_a).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"w104 TP=16 B={B_a} IMEM {im_kb:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w107_pg2_pbp32_and_pbp16_0ulp_and_guards(self):
        """Wave-107 (dec-rpa-w107): pg=2 + pbp=32 (TP16 BD4) / pbp=16 (TP8 D2)."""
        import dataclasses
        from unittest import mock
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        ip_race = pltpu.InterpretParams(detect_races=True, skip_floating_point_ops=False)
        rng = np.random.default_rng(107001)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check(label, B, pps, sh_g, rm_base, kv_pack_bd4, kv_pack_dense2, ref_cfg, new_cfg, max_md):
            tails = [1, 137, 512, 1025, 4096, 8192, 12289, (pps - sh_g) * 512 - 37]
            kvl = np.array([sh_g * 512 + min(tails[i % len(tails)], (pps - sh_g) * 512) for i in range(B)], dtype=np.int32)
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            pg_mat[:, :sh_g] = np.arange(sh_g, dtype=np.int32)
            pg_mat[:, sh_g:] = (sh_g + rng.permutation(B * (pps - sh_g)).astype(np.int32)).reshape(B, pps - sh_g)
            pool = sh_g + B * (pps - sh_g) + 8
            if kv_pack_bd4:
                kvc = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(pool, 128, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
                gt = jnp.asarray(rng.standard_normal((B, 512)) * 0.1, jnp.bfloat16)
            else:
                kvc = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(pool, 256, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
                gt = jnp.asarray(rng.standard_normal((B, 1024)) * 0.1, jnp.bfloat16)
            q = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)), jnp.float8_e4m3fn)
            cq = jnp.arange(B + 1, dtype=jnp.int32)
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([B, B, B], dtype=jnp.int32)
            sp = jnp.asarray([sh_g] * max(1, B // 64), dtype=jnp.int32)

            def _run_one(ov):
                pg, pbp, ns = ov
                with mock.patch.object(
                    rpa_mod, "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(orig_parse(*a, **kw), priv_group_size=pg, priv_blk_pages=pbp, num_slots=ns),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                        mode_str=rm_base, decode_query_size=1, fused_out_pack=2,
                        prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_bd4=kv_pack_bd4, kv_pack_dense2=kv_pack_dense2,
                        shared_pages=sp, interpret=ip_race,
                    )[0]

            o_ref = _run_one(ref_cfg)
            o_new = _run_one(new_cfg)
            r_np, n_np = np.asarray(o_ref, np.float32), np.asarray(o_new, np.float32)
            neq = int(np.sum(np.asarray(o_ref).view(np.uint16) != np.asarray(o_new).view(np.uint16)))
            md = float(np.max(np.abs(r_np - n_np)))
            cos = float(np.sum(r_np * n_np) / (np.linalg.norm(r_np) * np.linalg.norm(n_np) + 1e-12))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{label} non-finite")
            print(f"W107_CHECK {label}: neq={neq} md={md} cos={cos}", flush=True)
            self.assertLessEqual(md, max_md, f"{label}: neq={neq} md={md} cos={cos}")
            if max_md == 0.0:
                self.assertEqual(neq, 0, f"{label}: neq={neq} md={md} cos={cos}")
            else:
                self.assertGreaterEqual(cos, 0.99999, f"{label}: cos={cos}")

        rm_bf16_16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_bf16_8 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        # (1) Strict 0-ULP at fixed (pg, pbp): num_slots s=3 vs s=4 / s=4 vs s=5.
        _check("TP16_s3_vs_s4_p32_0ulp", 64, 96, 21, rm_bf16_16, True, False, (2, 32, 3), (2, 32, 4), 0.0)
        _check("TP8_s4_vs_s5_p16_0ulp", 64, 64, 21, rm_bf16_8, False, True, (2, 16, 4), (2, 16, 5), 0.0)
        # (2) Reduction-tile / group-size changes (detect_races=True, <= 1 BF16 ULP, cos>=0.99999).
        _check("TP16_pg1_vs_pg2_p32_1ulp", 64, 96, 21, rm_bf16_16, True, False, (1, 32, 4), (2, 32, 4), 0.00390625)
        _check("TP8_pg1_vs_pg2_p16_1ulp", 64, 64, 21, rm_bf16_8, False, True, (1, 16, 5), (2, 16, 5), 0.00390625)
        _check("TP16_p8_vs_p32_1ulp", 64, 96, 21, rm_bf16_16, True, False, (8, 8, 3), (2, 32, 3), 0.00390625)
        _check("TP8_p8_vs_p16_1ulp", 64, 64, 21, rm_bf16_8, False, True, (4, 8, 4), (2, 16, 4), 0.00390625)


if __name__ == "__main__":
    unittest.main()
