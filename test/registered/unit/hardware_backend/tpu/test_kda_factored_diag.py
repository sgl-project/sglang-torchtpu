# SPDX-License-Identifier: Apache-2.0
"""Unit tests for midpoint-anchored factored KDA diagonal GEMM and Hillis-Steele cumsum."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.attention.pallas.gdn import compute_kda, config


@pytest.mark.parametrize("chunk_size", [16, 32, 64])
def test_chunk_cumsum_matches_jnp_cumsum(chunk_size):
    key = jax.random.PRNGKey(chunk_size)
    x = jax.random.normal(key, (4, chunk_size, 128), dtype=jnp.float32)
    got = compute_kda._chunk_cumsum(x, chunk_size)
    want = jnp.cumsum(x, axis=1)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)


def _make_kda_config(gate_lower_bound):
    return config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=jnp.bfloat16,
            act_out=jnp.bfloat16,
            compute=jnp.float32,
            recurrent_state=jnp.float32,
            conv_state=jnp.bfloat16,
        ),
        batch_size=1,
        dim_size=12288,
        kernel_size=4,
        tile_size=64,
        num_kq_heads=16,
        num_v_heads=32,
        kq_head_dim=128,
        v_head_dim=128,
        attention_mode=config.AttentionMode.KDA,
        gate_lower_bound=gate_lower_bound,
    )


def test_triangular_block_size_bounded_gate_guard():
    # GLM-5.3-Flash / Kimi-K3 bounded gate (-5.0): 5.0 * (16 // 2) = 40.0 <= 44.0 -> B=16.
    assert _make_kda_config(-5.0).triangular_block_size == 16
    # Tighter bound (-8.0): B=16 gives 64 > 44, B=8 gives 32 <= 44 -> B=8.
    assert _make_kda_config(-8.0).triangular_block_size == 8
    # Unbounded gate keeps head_groups * B^2 <= 256 (head_groups=4 -> B=8).
    assert _make_kda_config(None).triangular_block_size == 8


def test_factored_diagonal_matches_exact_vpu_path():
    H, C, K = 4, 32, 128
    B = 16
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q = jax.random.normal(k1, (H, B, K), dtype=jnp.float32) * 0.2
    k = jax.random.normal(k2, (H, B, K), dtype=jnp.float32) * 0.2
    beta = jax.nn.sigmoid(jax.random.normal(k3, (H, B, 1), dtype=jnp.float32))
    # Bounded log-decay in [-5.0, 0.0], monotonically decreasing cumsum.
    g_step = -5.0 * jax.nn.sigmoid(jax.random.normal(k4, (H, B, K), dtype=jnp.float32))
    g_cumsum = jnp.cumsum(g_step, axis=1)

    g_mid = g_cumsum[:, B // 2 : B // 2 + 1, :]
    b_aqk_raw, b_L_raw = compute_kda._factored_kda_block(
        q, k, beta, g_cumsum, k, g_cumsum, g_mid
    )
    row_idx = jnp.arange(B)[:, None]
    col_idx = jnp.arange(B)[None, :]
    b_aqk_factored = jnp.where((row_idx >= col_idx)[None, :, :], b_aqk_raw, 0.0)
    b_L_factored = jnp.where((row_idx > col_idx)[None, :, :], b_L_raw, 0.0)

    # Exact pairwise VPU reference.
    delta_g = g_cumsum[:, :, None, :] - g_cumsum[:, None, :, :]
    decay = jnp.exp(jnp.minimum(delta_g, 0.0))
    k_decayed = k[:, None, :, :] * decay
    b_aqk_ref = jnp.where(
        (row_idx >= col_idx)[None, :, :],
        jnp.sum(q[:, :, None, :] * k_decayed, axis=-1),
        0.0,
    )
    b_L_ref = jnp.where(
        (row_idx > col_idx)[None, :, :],
        jnp.sum((k * beta)[:, :, None, :] * k_decayed, axis=-1),
        0.0,
    )

    assert np.all(np.isfinite(np.asarray(b_aqk_raw)))
    assert np.all(np.isfinite(np.asarray(b_L_raw)))
    np.testing.assert_allclose(
        np.asarray(b_aqk_factored), np.asarray(b_aqk_ref), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(b_L_factored), np.asarray(b_L_ref), rtol=1e-4, atol=1e-4
    )
