# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DSA index/kpool prefill & LC kernel optimizations."""

import importlib.util
import os
import sys
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_HAS_JAX = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

if _HAS_JAX:
    import jax
    import jax.numpy as jnp
    from jax import export

    from sglang_tpu.attention.pallas import dsa_index_topk as dit
    from sglang_tpu.attention.pallas import dsa_kpool_topk as dkp
    from sglang_tpu.attention.pallas import util as pallas_util
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export


def test_quantize_fp8_ue8m0_fast_matches_reference_bit_for_bit():
    rng = np.random.default_rng(7)
    base = rng.standard_normal((16, 128)).astype(np.float32) * 3.5
    base[0] = 0.0
    base[1] = 1e-42  # subnormal float32
    base[2] = 1e-20
    base[3] = 448.0 * np.array([2.0**-3, 2.0**2, 1.75, 1.7501] + [0.0] * 124)
    base[4] = np.array([448.0 * 1.75001] + [0.0] * 127)
    for dtype in (jnp.float32, jnp.bfloat16):
        x = jnp.asarray(base, dtype=dtype)
        ref_v, ref_s, ref_b = pallas_util.quantize_fp8_ue8m0(x)
        got_v, got_s, got_b = dit._quantize_fp8_ue8m0_fast(x)
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got_v, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(ref_v, jnp.uint8)),
        )
        np.testing.assert_array_equal(np.asarray(got_s), np.asarray(ref_s))
        np.testing.assert_array_equal(np.asarray(got_b), np.asarray(ref_b))


def test_quantize_ue8m0_bitcast_matches_reference_bit_for_bit():
    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((32, 128)).astype(np.float32) * 2.0
    x_np[0] = 0.0
    x_np[1] = 1e-6  # below _AMAX_FLOOR (1e-4)
    x_np[2] = 1e-4
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    ref_v, ref_s, ref_b = dkp.quantize_ue8m0(x)
    got_v, got_s, got_b = dkp._quantize_ue8m0_bitcast(x)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_v, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(ref_v, jnp.uint8)),
    )
    np.testing.assert_array_equal(np.asarray(got_b), np.asarray(ref_b))
    # Bitcast power-of-two scale is exact 2**exp, whereas exp2() on CPU has 1-ULP drift.
    exact_s = np.ldexp(np.ones_like(np.asarray(ref_s)), np.asarray(ref_b, dtype=np.int32) - 127)
    np.testing.assert_array_equal(np.asarray(got_s), exact_s.astype(np.float32))
    np.testing.assert_allclose(np.asarray(got_s), np.asarray(ref_s), rtol=1e-6, atol=0.0)


def test_scatter_whole_rows_matches_reference_store_keys():
    rng = np.random.default_rng(19)
    num_tokens = 260
    page_size = 128
    head_dim = 128
    num_pages = 8
    pages_per_seq = 4
    cache = jnp.zeros(
        dit.index_key_cache_shape(num_pages, page_size, head_dim), dtype=jnp.uint8
    )
    k = jnp.asarray(rng.standard_normal((num_tokens, head_dim)) * 0.5, jnp.bfloat16)
    # Two real sequences crossing page boundaries + 1 padded trailing request
    kv_lens = jnp.array([140, 250, 1], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 75, 255, 256], dtype=jnp.int32)
    page_indices = jnp.array(
        [3, 1, 0, 0, 5, 2, 4, 0, 6, 0, 0, 0], dtype=jnp.int32
    )
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    got_cache = dit.store_index_keys(
        cache, k, kv_lens, page_indices, cu_q_lens, distribution, key_store="xla"
    )
    k_fp8, _, k_scale_byte = pallas_util.quantize_fp8_ue8m0(k)
    k_u8 = np.asarray(jax.lax.bitcast_convert_type(k_fp8, jnp.uint8))
    b_u8 = np.asarray(k_scale_byte)
    ref_cache = np.zeros_like(np.asarray(cache))
    pi_2d = np.asarray(page_indices).reshape(3, pages_per_seq)
    for r in range(2):
        q_start, q_end = int(cu_q_lens[r]), int(cu_q_lens[r + 1])
        q_len = q_end - q_start
        start_pos = int(kv_lens[r]) - q_len
        for off in range(q_len):
            tok = q_start + off
            pos = start_pos + off
            pg = int(pi_2d[r, pos // page_size])
            slot = pos % page_size
            ref_cache[pg, slot // 4, slot % 4, :head_dim] = k_u8[tok]
            ref_cache[pg, slot // 4, slot % 4, head_dim] = b_u8[tok, 0]
    np.testing.assert_array_equal(np.asarray(got_cache), ref_cache)


def test_store_pooled_keys_kpool2_scatter_whole_quads_matches_reference():
    rng = np.random.default_rng(29)
    num_tokens = 24
    page_size = 16
    head_dim = 128
    kpool = 2
    num_pages = 8
    pages_per_seq = 2
    raw = jnp.zeros((num_pages, page_size, 2 * head_dim), dtype=jnp.bfloat16)
    pooled = jnp.zeros(
        (num_pages, page_size // kpool // 4, 4, 256), dtype=jnp.uint8
    )
    k = jnp.asarray(rng.standard_normal((num_tokens, head_dim)) * 0.5, jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((num_tokens, head_dim)) * 0.5, jnp.bfloat16)
    ape = jnp.asarray(rng.standard_normal((kpool, head_dim)) * 0.1, jnp.float32)
    # Req 0: kv_len=19, q_len=11 (pos 8..18, crosses page 0->1 and quad boundaries)
    # Req 1: kv_len=10, q_len=10 (pos 0..9, starts fresh and closes 5 pools)
    # Req 2: padded (distribution[2] == 2)
    kv_lens = jnp.array([19, 10, 1], dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 11, 21, 22], dtype=jnp.int32)
    page_indices = jnp.array([2, 5, 4, 1, 7, 0], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    got_raw, got_pooled = dkp.store_pooled_keys(
        k, g, ape, raw, pooled, kv_lens, page_indices, cu_q_lens, distribution, kpool=kpool
    )
    # Compare against generic single-slot scatter reference using bf16->f32 hadamard.
    ref_raw = np.zeros_like(np.asarray(raw))
    pi_2d = np.asarray(page_indices).reshape(3, pages_per_seq)
    k_np, g_np = np.asarray(k), np.asarray(g)
    ref_pooled = np.zeros_like(np.asarray(pooled))
    for r in range(2):
        q_start, q_end = int(cu_q_lens[r]), int(cu_q_lens[r + 1])
        q_len = q_end - q_start
        start_pos = int(kv_lens[r]) - q_len
        for off in range(q_len):
            tok = q_start + off
            pos = start_pos + off
            pg = int(pi_2d[r, pos // page_size])
            sl = pos % page_size
            ref_raw[pg, sl, :head_dim] = k_np[tok]
            ref_raw[pg, sl, head_dim:] = g_np[tok]
        for p_end in range(start_pos, int(kv_lens[r])):
            if p_end % kpool == kpool - 1:
                first = p_end - (kpool - 1)
                ks, gs = [], []
                for mp in range(first, p_end + 1):
                    pg = int(pi_2d[r, mp // page_size])
                    sl = mp % page_size
                    ks.append(ref_raw[pg, sl, :head_dim])
                    gs.append(ref_raw[pg, sl, head_dim:])
                rows_k = jnp.asarray(np.stack(ks)[None, :, :])
                rows_g = jnp.asarray(np.stack(gs)[None, :, :])
                comp = dkp.compress_pools(rows_k, rows_g, ape)
                rec = np.asarray(dkp._pool_records(comp, 256))[0]
                ppg = int(pi_2d[r, first // page_size])
                prec = (first % page_size) // kpool
                ref_pooled[ppg, prec // 4, prec % 4] = rec

    np.testing.assert_array_equal(np.asarray(got_raw), ref_raw)
    np.testing.assert_array_equal(np.asarray(got_pooled), ref_pooled)


def test_hadamard_quantize_query_pallas_lowers_for_tpu7x():
    q_spec = jax.ShapeDtypeStruct((1024, 32, 128), jnp.bfloat16)
    hw_spec = jax.ShapeDtypeStruct((1024, 32), jnp.float32)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        tpu_info_for_cpu_export(),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        ir = export.export(
            jax.jit(lambda q, hw: dkp._hadamard_quantize_query_pallas(q, hw, 0.01)),
            platforms=("tpu",),
        )(q_spec, hw_spec).mlir_module()
    assert "tpu_custom_call" in ir or "stablehlo.custom_call" in ir


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
