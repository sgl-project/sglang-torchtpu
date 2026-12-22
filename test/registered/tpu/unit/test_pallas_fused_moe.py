"""Pallas ``_fused_moe_jax`` (production kernel body) vs a pure-JAX
reference MoE.

This file isolates the Pallas kernel's correctness from the
PyTorch <-> JAX <-> torch_tpu shuttle by calling the **production**
``_fused_moe_jax`` directly with JAX inputs (no torch custom op in the
loop), comparing against a dense JAX reference built from
``jnp.einsum`` + one-hot expert masking.

Both sides run on TPU under JAX, and the kernel under test is the
exact function ``_build_fused_moe_op`` exports to ``jax_op``. Any
production drift (sort order, pad amount, activation gating, tile
selection) lands here.

Run as:
    SGLANG_PLATFORM=tpu python \\
      test/manual/tpu/test_pallas_fused_moe.py
"""

from __future__ import annotations

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=25, suite="stage-a-test-tpu-unit", chips=1)

import unittest
from unittest import mock

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except Exception:  # pragma: no cover
    _HAS_JAX = False


def _has_tpu_via_jax() -> bool:
    if not _HAS_JAX:
        return False
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except Exception:
        return False


_SKIP_REASON = "Requires JAX with a TPU backend visible to jax.devices()"


def _call_production_kernel(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    activation: str,
    w1_scale=None,
    w2_scale=None,
    global_num_experts: int = 0,
    expert_group_offset: int = 0,
    use_sc_gather: int = 0,
    permute_dense_threshold: int = 0,
    post_expert_rms_norm_weight=None,
    post_expert_rms_norm_eps: float = 1e-12,
):
    """Invoke the production ``_fused_moe_jax`` kernel body."""
    # Lazy import so the module loads on hosts without JAX (the
    # @skipUnless decorator below will skip the whole class there).
    from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

    topk = int(topk_ids.shape[-1])
    return _fused_moe_jax(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        None,  # w1_bias
        None,  # w2_bias
        topk,
        activation,
        global_num_experts=global_num_experts,
        expert_group_offset=expert_group_offset,
        use_sc_gather=use_sc_gather,
        permute_dense_threshold=permute_dense_threshold,
        post_expert_rms_norm_weight=post_expert_rms_norm_weight,
        post_expert_rms_norm_eps=post_expert_rms_norm_eps,
    )


def _dequant_packed_mxfp4_jax(w_u8, scale_f32):
    """Dequantize packed uint8 MXFP4 weights ``(g, k // 2, n)`` with per-32
    scales ``(g, k // 32, 1, n)`` into dense float32 ``(g, k, n)``."""
    lut = jnp.array(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=jnp.float32,
    )
    lo = w_u8 & jnp.uint8(0x0F)
    hi = (w_u8 >> jnp.uint8(4)) & jnp.uint8(0x0F)
    g, k_half, n = w_u8.shape
    codes = jnp.stack([lo, hi], axis=2).reshape(g, k_half * 2, n)
    vals = lut[codes]
    k = k_half * 2
    return (vals.reshape(g, k // 32, 32, n) * scale_f32).reshape(g, k, n)


def _jax_reference_moe(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    activation: str,
    *,
    expert_group_offset: int = 0,
    post_expert_rms_norm_weight=None,
    post_expert_rms_norm_eps: float = 1e-12,
):
    """Pure-JAX MoE reference -- dense einsum over a one-hot expert mask.

    Algebraically equivalent to ``_fused_moe_jax`` but with no Pallas
    grid, no grouped-matmul, no padding -- the diff vs the kernel can
    only be the kernel's own arithmetic.
    """
    m, k = hidden_states.shape
    g, _k, w1_n = w1.shape
    assert _k == k

    hs = hidden_states.astype(jnp.float32)
    w1f = w1.astype(jnp.float32)
    w2f = w2.astype(jnp.float32)
    tw = topk_weights.astype(jnp.float32)

    local_ids = topk_ids - expert_group_offset
    owned = (local_ids >= 0) & (local_ids < g)
    # one-hot mask: [m, topk, g] picks the routed local expert for each
    # (token, slot); unowned slots map to -1 (all-zero one-hot row).
    onehot = jax.nn.one_hot(
        jnp.where(owned, local_ids, -1), g, dtype=jnp.float32
    )  # [m, topk, g]

    # gmm1[m,j,w1_n] = sum_{e} onehot[m,j,e] * (hs[m,:] @ w1[e])
    gmm1 = jnp.einsum("mjg,mk,gkn->mjn", onehot, hs, w1f)

    if activation == "relu2":
        act = jnp.square(jax.nn.relu(gmm1))
    else:
        n = w1_n // 2
        gate, up = gmm1[..., :n], gmm1[..., n:]
        if activation == "silu":
            act = jax.nn.silu(gate) * up
        elif activation == "gelu":
            act = jax.nn.gelu(gate) * up
        else:
            raise AssertionError(f"unsupported activation in reference: {activation}")

    gmm2 = jnp.einsum("mjg,mjn,gnk->mjk", onehot, act, w2f)  # [m, topk, k]
    if post_expert_rms_norm_weight is not None:
        w_norm = post_expert_rms_norm_weight.astype(jnp.float32)
        slot_w = jnp.einsum("mjg,gk->mjk", onehot, w_norm)
        inv_rms = jax.lax.rsqrt(
            jnp.mean(jnp.square(gmm2), axis=-1, keepdims=True)
            + jnp.asarray(post_expert_rms_norm_eps, dtype=jnp.float32)
        )
        gmm2 = jnp.where(owned[..., None], gmm2 * inv_rms * slot_w, 0.0)
    return jnp.einsum("mj,mjk->mk", tw, gmm2)


def _make_inputs(m, k, n, g, topk, seed, dtype=None, *, gated: bool = True):
    """JAX-on-TPU inputs with magnitudes chosen to stay inside bf16's
    accurate range (sub-saturated gates, sub-overflow accumulators).
    """
    if dtype is None:
        dtype = jnp.bfloat16
    key = jax.random.PRNGKey(seed)
    kh, kw1, kw2, ktw, kids = jax.random.split(key, 5)
    hidden = (jax.random.normal(kh, (m, k), dtype=jnp.float32) * 0.5).astype(dtype)
    w1_n = 2 * n if gated else n
    w1 = (jax.random.normal(kw1, (g, k, w1_n), dtype=jnp.float32) * 0.05).astype(dtype)
    w2 = (jax.random.normal(kw2, (g, n, k), dtype=jnp.float32) * 0.05).astype(dtype)
    topk_ids = jax.random.randint(kids, (m, topk), 0, g, dtype=jnp.int32)
    topk_weights = jax.nn.softmax(
        jax.random.normal(ktw, (m, topk), dtype=jnp.float32), axis=-1
    ).astype(dtype)
    return hidden, w1, w2, topk_weights, topk_ids


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestFusedMoEJaxKernelVsReference(unittest.TestCase):
    """Compare the production ``_fused_moe_jax`` body to a dense JAX
    reference. Any drift in the production kernel's permute / GMM1 /
    activation / GMM2 / un-permute path lands here as a numerics diff,
    independent of the torch_tpu bridge.
    """

    def test_glm_clamped_swiglu(self):
        # Exact projections straddle both clamps. A negative gate must remain
        # negative (only its upper bound is clamped); up is clamped on both sides.
        hidden = jnp.ones((3, 128), dtype=jnp.bfloat16)
        gate = jnp.tile(jnp.array([20.0, -20.0]), 64)
        up = jnp.tile(jnp.array([-20.0, 20.0]), 64)
        w1 = jnp.broadcast_to(jnp.concatenate([gate, up]) / 128, (4, 128, 256)).astype(
            jnp.bfloat16
        )
        w2 = jnp.broadcast_to(jnp.eye(128), (4, 128, 128)).astype(jnp.bfloat16)
        ids = jnp.array([[0, 1], [2, 3], [1, 2]], dtype=jnp.int32)
        weights = jnp.full((3, 2), 0.5, dtype=jnp.bfloat16)
        out = _call_production_kernel(
            hidden, w1, w2, weights, ids, activation="silu_and_mul_clamp:10.0"
        )
        expected = jnp.broadcast_to(
            jnp.array([-100.0, -200.0 / (1.0 + jnp.exp(20.0))] * 64), (3, 128)
        )
        self.assertLess(
            float(jnp.max(jnp.abs(out.astype(jnp.float32) - expected))), 0.001
        )

    def _run_and_diff(self, *, m, k, n, g, topk, activation, seed, tol, force_ids=None):
        hidden, w1, w2, w_tk, ids = _make_inputs(
            m, k, n, g, topk, seed, gated=(activation != "relu2")
        )
        if force_ids is not None:
            ids = force_ids

        out = jax.block_until_ready(
            _call_production_kernel(hidden, w1, w2, w_tk, ids, activation=activation)
        )
        ref = _jax_reference_moe(hidden, w1, w2, w_tk, ids, activation)

        out32 = jnp.asarray(out).astype(jnp.float32)
        ref32 = ref.astype(jnp.float32)

        self.assertEqual(out32.shape, ref32.shape)
        self.assertTrue(
            bool(jnp.all(jnp.isfinite(out32))),
            "Pallas kernel produced non-finite output",
        )
        max_diff = float(jnp.max(jnp.abs(out32 - ref32)))
        self.assertLess(
            max_diff,
            tol,
            f"Pallas vs dense JAX max diff = {max_diff} "
            f"(activation={activation}, m={m}, k={k}, n={n}, g={g}, topk={topk})",
        )
        return out32, ref32, max_diff

    # ---- shape-aligned (no M padding) cases ---------------------------
    def test_silu_aligned_m_matches_reference(self):
        """m*topk = 64 -- a multiple of the 32-row sublane tile, so the
        kernel's ``pad_m=0`` fast path runs. Pinning this avoids a
        regression in the no-pad branch.
        """
        self._run_and_diff(
            m=32,
            k=128,
            n=128,
            g=4,
            topk=2,
            activation="silu",
            seed=0,
            tol=5e-2,
        )

    def test_gelu_aligned_m_matches_reference(self):
        """Same shape, different gate. Catches drift between the silu /
        gelu branches in ``_activation``."""
        self._run_and_diff(
            m=32,
            k=128,
            n=128,
            g=4,
            topk=2,
            activation="gelu",
            seed=1,
            tol=5e-2,
        )

    # ---- M-padding cases ----------------------------------------------
    def test_silu_unaligned_m_pad_path_matches_reference(self):
        """m*topk = 24 -- exercises the pad-to-32 branch.

        Without the pad, ``gmm_v2.zero_out_start`` does
        ``zero_ref.reshape(-1, size_lhs_sublane, num_lanes)`` and raises
        a Pallas ``ValueError`` at JAX trace time. Either failure mode
        is a clean signal.
        """
        self._run_and_diff(
            m=3,
            k=128,
            n=128,
            g=4,
            topk=8,
            activation="silu",
            seed=2,
            tol=5e-2,
        )

    def test_silu_odd_topk_matches_reference(self):
        """topk=3 -- the m*topk % 32 != 0 path with a less symmetric
        ratio (m=8, topk=3 -> 24 rows). Picks up regressions in the
        pad/un-permute path that aligned shapes would miss."""
        self._run_and_diff(
            m=8,
            k=128,
            n=128,
            g=4,
            topk=3,
            activation="silu",
            seed=3,
            tol=5e-2,
        )

    # ---- expert-coverage cases ----------------------------------------
    def test_silu_full_expert_coverage_matches_reference(self):
        """Round-robin routing -- every expert is hit at least once,
        so ``group_sizes`` has no zero entries. Pair with the next
        test to cover both arms of the gmm_v2 empty-group branch.
        """
        m, topk, g = 64, 2, 4
        flat = jnp.arange(m * topk, dtype=jnp.int32) % g
        ids = flat.reshape(m, topk)
        self._run_and_diff(
            m=m,
            k=128,
            n=128,
            g=g,
            topk=topk,
            activation="silu",
            seed=4,
            tol=5e-2,
            force_ids=ids,
        )

    def test_silu_single_expert_dominates_matches_reference(self):
        """All routing collapses to expert 0 -- ``group_sizes`` is
        ``[m*topk, 0, 0, ...]``. The kernel must still process empty
        expert groups without leaking writes into their output rows.
        """
        m, topk, g = 16, 2, 4
        ids = jnp.zeros((m, topk), dtype=jnp.int32)
        self._run_and_diff(
            m=m,
            k=128,
            n=128,
            g=g,
            topk=topk,
            activation="silu",
            seed=5,
            tol=5e-2,
            force_ids=ids,
        )

    def test_non_lane_aligned_hidden_with_padded_weights_matches_reference(self):
        """Exercises pre-gather activation K-padding and post-sum K-slicing
        when model hidden_size (192) is narrower than the 128-lane-padded
        weight width (256) and m (19) is padded to a sublane multiple (20).
        """
        m, k, k_padded, n, g, topk = 19, 192, 256, 128, 4, 4
        hidden, w1, w2, w_tk, ids = _make_inputs(m, k, n, g, topk, seed=6)
        w1_pad = jnp.pad(w1, ((0, 0), (0, k_padded - k), (0, 0)))
        w2_pad = jnp.pad(w2, ((0, 0), (0, 0), (0, k_padded - k)))

        out = jax.block_until_ready(
            _call_production_kernel(
                hidden, w1_pad, w2_pad, w_tk, ids, activation="silu"
            )
        )
        ref = _jax_reference_moe(hidden, w1, w2, w_tk, ids, "silu")

        out32 = jnp.asarray(out).astype(jnp.float32)
        ref32 = ref.astype(jnp.float32)
        self.assertEqual(out32.shape, (m, k))
        self.assertTrue(bool(jnp.all(jnp.isfinite(out32))))
        self.assertLess(float(jnp.max(jnp.abs(out32 - ref32))), 5e-2)

    def test_relu2_bf16_matches_reference(self):
        """Non-gated ReLU^2 path in BF16 (w1 has N columns, not 2*N)."""
        self._run_and_diff(
            m=32,
            k=128,
            n=128,
            g=4,
            topk=2,
            activation="relu2",
            seed=7,
            tol=5e-2,
        )
        # Also exercise the single-token decode bypass with non-gated relu2.
        self._run_and_diff(
            m=1,
            k=128,
            n=128,
            g=4,
            topk=2,
            activation="relu2",
            seed=8,
            tol=5e-2,
        )

    def test_relu2_packed_mxfp4_matches_reference(self):
        """Non-gated ReLU^2 path with packed uint8 MXFP4 weights and fp32
        per-32 block scales, compared against dense dequantized JAX reference.
        """
        m, k, n, g, topk = 32, 128, 128, 4, 2
        key = jax.random.PRNGKey(9)
        kh, kw1, kw2, ks1, ks2, ktw, kids = jax.random.split(key, 7)
        hidden = (jax.random.normal(kh, (m, k), dtype=jnp.float32) * 0.5).astype(
            jnp.bfloat16
        )
        w1_u8 = jax.random.randint(kw1, (g, k // 2, n), 0, 256, dtype=jnp.uint8)
        w2_u8 = jax.random.randint(kw2, (g, n // 2, k), 0, 256, dtype=jnp.uint8)
        # Power-of-two UE8M0 scales in [2^-6, 2^-4] keep accumulations in bf16 range.
        w1_scale = jnp.exp2(
            jax.random.randint(ks1, (g, k // 32, 1, n), -6, -3, dtype=jnp.int32).astype(
                jnp.float32
            )
        )
        w2_scale = jnp.exp2(
            jax.random.randint(ks2, (g, n // 32, 1, k), -6, -3, dtype=jnp.int32).astype(
                jnp.float32
            )
        )
        topk_ids = jax.random.randint(kids, (m, topk), 0, g, dtype=jnp.int32)
        topk_weights = jax.nn.softmax(
            jax.random.normal(ktw, (m, topk), dtype=jnp.float32), axis=-1
        ).astype(jnp.bfloat16)

        out = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )
        )
        w1_deq = _dequant_packed_mxfp4_jax(w1_u8, w1_scale)
        w2_deq = _dequant_packed_mxfp4_jax(w2_u8, w2_scale)
        ref = _jax_reference_moe(
            hidden, w1_deq, w2_deq, topk_weights, topk_ids, "relu2"
        )

        out32 = jnp.asarray(out).astype(jnp.float32)
        ref32 = ref.astype(jnp.float32)
        self.assertEqual(out32.shape, ref32.shape)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out32))))
        max_diff = float(jnp.max(jnp.abs(out32 - ref32)))
        self.assertLess(
            max_diff,
            5e-2,
            f"Pallas MXFP4 relu2 vs dense JAX max diff = {max_diff}",
        )

    def test_relu2_packed_mxfp4_bf16_vs_fp32_scales_exact(self):
        """Power-of-two e8m0 scales are exact in bf16; packed MXFP4 relu2
        with bf16 scales must be bit-identical to fp32 scales."""
        m, k, n, g, topk = 32, 128, 128, 4, 2
        key = jax.random.PRNGKey(10)
        kh, kw1, kw2, ks1, ks2, ktw, kids = jax.random.split(key, 7)
        hidden = (jax.random.normal(kh, (m, k), dtype=jnp.float32) * 0.5).astype(
            jnp.bfloat16
        )
        w1_u8 = jax.random.randint(kw1, (g, k // 2, n), 0, 256, dtype=jnp.uint8)
        w2_u8 = jax.random.randint(kw2, (g, n // 2, k), 0, 256, dtype=jnp.uint8)
        w1_scale_f32 = jnp.exp2(
            jax.random.randint(ks1, (g, k // 32, 1, n), -6, -3, dtype=jnp.int32).astype(
                jnp.float32
            )
        )
        w2_scale_f32 = jnp.exp2(
            jax.random.randint(ks2, (g, n // 32, 1, k), -6, -3, dtype=jnp.int32).astype(
                jnp.float32
            )
        )
        topk_ids = jax.random.randint(kids, (m, topk), 0, g, dtype=jnp.int32)
        topk_weights = jax.nn.softmax(
            jax.random.normal(ktw, (m, topk), dtype=jnp.float32), axis=-1
        ).astype(jnp.bfloat16)

        out_f32 = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_scale_f32,
                w2_scale=w2_scale_f32,
            )
        )
        out_bf16 = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_scale_f32.astype(jnp.bfloat16),
                w2_scale=w2_scale_f32.astype(jnp.bfloat16),
            )
        )
        self.assertTrue(
            bool(jnp.array_equal(out_bf16, out_f32)),
            f"bf16 vs fp32 MXFP4 scales max diff = "
            f"{float(jnp.max(jnp.abs(out_bf16.astype(jnp.float32) - out_f32.astype(jnp.float32))))}",
        )

    def test_relu2_packed_mxfp4_3d_u8_and_bf16_scales_exact(self):
        """3D raw uint8 e8m0 and 3D bf16 scales staged through gmm_v2's f32
        VMEM scratch must be bit-identical to 4D fp32 scales, including e=0."""
        m, k, n, g, topk = 32, 1024, 1024, 4, 2
        key = jax.random.PRNGKey(11)
        kh, kw1, kw2, ks1, ks2, ktw, kids = jax.random.split(key, 7)
        hidden = (jax.random.normal(kh, (m, k), dtype=jnp.float32) * 0.25).astype(
            jnp.bfloat16
        )
        w1_u8 = jax.random.randint(kw1, (g, k // 2, n), 0, 256, dtype=jnp.uint8)
        w2_u8 = jax.random.randint(kw2, (g, n // 2, k), 0, 256, dtype=jnp.uint8)
        w1_e8_3d = (
            jax.random.randint(ks1, (g, k // 32, n), 120, 125, dtype=jnp.uint8)
            .at[0, 0, :128]
            .set(0)
        )
        w2_e8_3d = (
            jax.random.randint(ks2, (g, n // 32, k), 120, 125, dtype=jnp.uint8)
            .at[0, 0, :128]
            .set(0)
        )
        w1_f32_4d = jnp.exp2(
            w1_e8_3d[:, :, None, :].astype(jnp.int32).astype(jnp.float32) - 127.0
        )
        w2_f32_4d = jnp.exp2(
            w2_e8_3d[:, :, None, :].astype(jnp.int32).astype(jnp.float32) - 127.0
        )
        topk_ids = jax.random.randint(kids, (m, topk), 0, g, dtype=jnp.int32)
        topk_weights = jax.nn.softmax(
            jax.random.normal(ktw, (m, topk), dtype=jnp.float32), axis=-1
        ).astype(jnp.bfloat16)

        out_f32 = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_f32_4d,
                w2_scale=w2_f32_4d,
            )
        )
        out_u8_3d = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_e8_3d,
                w2_scale=w2_e8_3d,
            )
        )
        out_bf16_3d = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                topk_weights,
                topk_ids,
                activation="relu2",
                w1_scale=w1_f32_4d[:, :, 0, :].astype(jnp.bfloat16),
                w2_scale=w2_f32_4d[:, :, 0, :].astype(jnp.bfloat16),
            )
        )
        self.assertTrue(bool(jnp.array_equal(out_u8_3d, out_f32)))
        self.assertTrue(bool(jnp.array_equal(out_bf16_3d, out_f32)))

        # Verify make_gmm_configs rejects misaligned tile_k < K for 3D uint8
        # (tile_k=512 -> nqb=16, not a multiple of uint8's 32-sublane tiling).
        from sglang_tpu.moe.pallas import gmm_v2

        with self.assertRaises(ValueError):
            gmm_v2.make_gmm_configs(
                jax.ShapeDtypeStruct((32, k), jnp.bfloat16),
                jax.ShapeDtypeStruct((g, k // 2, n), jnp.uint8),
                jax.ShapeDtypeStruct((g, k // 32, n), jnp.uint8),
                None,
                jax.ShapeDtypeStruct((g,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                tile_info=gmm_v2.TileSizes(tile_m=32, tile_k=512, tile_n=128),
                vmem_limit_bytes=gmm_v2.default_vmem_limit_bytes(),
                out_dtype=jnp.bfloat16,
                acc_dtype=None,
                maybe_quantize_lhs=True,
                zero_initialize=True,
                packed_fp4=True,
            )

    def test_packed_fp4_small_m_tile_m_override_ergo_hit_and_kimi_miss(self):
        """Ergo EP8 packed-MXFP4 shapes use 3-tier tiling (<=128, 129..2304, >2304)
        when vmem >= 48 MiB; low-VMEM chips and Kimi-K3 shapes stay untouched."""
        from sglang_tpu.moe.pallas import gmm_v2
        from sglang_tpu.moe.pallas.fused_moe_op import (
            _dividing_tile_k,
            _gmm2_tile_source,
            _packed_fp4_tile_m_override,
            _vmem_safe_packed_tile_n,
        )

        vmem = gmm_v2.default_vmem_limit_bytes()

        def resolve(
            rows, k, n, g, *, is_gmm1, fuse_act=None, u8_3d=True, vmem_bytes=vmem
        ):
            lhs = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16)
            rhs = jax.ShapeDtypeStruct((g, k // 2, n), jnp.uint8)
            scale = (
                jax.ShapeDtypeStruct((g, k // 32, n), jnp.uint8)
                if u8_3d
                else jax.ShapeDtypeStruct((g, k // 32, 1, n), jnp.float32)
            )
            gs = jax.ShapeDtypeStruct((g,), jnp.int32)
            go = jax.ShapeDtypeStruct((1,), jnp.int32)
            base = (
                gmm_v2.calculate_tiling
                if is_gmm1
                else _gmm2_tile_source(lhs, rhs, scale, g, w2_packed=True)
            )
            tile_fn = _dividing_tile_k(
                _packed_fp4_tile_m_override(_vmem_safe_packed_tile_n(base))
            )
            cfgs = gmm_v2.make_gmm_configs(
                lhs,
                rhs,
                scale,
                None,
                gs,
                go,
                tile_info=tile_fn,
                vmem_limit_bytes=vmem_bytes,
                out_dtype=jnp.bfloat16,
                acc_dtype=jnp.float32,
                maybe_quantize_lhs=True,
                zero_initialize=False,
                fuse_act=fuse_act,
                epilogue_act="relu2" if (is_gmm1 and fuse_act is None) else None,
                packed_fp4=True,
            )
            return cfgs.tiles

        # Ergo EP8 GMM1 (8192, 4096, 32) & GMM2 (4096, 8192, 32):
        # - rows <= 128: tile_m=16 only (tk/tn untouched, bit-exact)
        # - 128 < rows <= 2304 (c=4..32): GMM1 (128, 8192, 1024, row_level=16),
        #   GMM2 (128, 4096, 2048, row_level=16)
        # - rows > 2304 (prefill): GMM1 (256, 8192, 1024, row_level=32),
        #   GMM2 (256, 4096, 2048, row_level=32)
        for rows in (64, 80, 128):
            t1 = resolve(rows, 8192, 4096, 32, is_gmm1=True)
            t2 = resolve(rows, 4096, 8192, 32, is_gmm1=False)
            self.assertEqual((t1.tile_m, t1.row_level), (16, 0))
            self.assertEqual((t2.tile_m, t2.row_level), (16, 0))
        for rows in (129, 288, 576, 1152, 2304):
            t1 = resolve(rows, 8192, 4096, 32, is_gmm1=True)
            t2 = resolve(rows, 4096, 8192, 32, is_gmm1=False)
            self.assertEqual(
                (t1.tile_m, t1.tile_k, t1.tile_n, t1.row_level), (128, 8192, 1024, 16)
            )
            self.assertEqual(
                (t2.tile_m, t2.tile_k, t2.tile_n, t2.row_level), (128, 4096, 2048, 16)
            )
        for rows in (2305, 8192, 16384, 32768):
            t1_pf = resolve(rows, 8192, 4096, 32, is_gmm1=True)
            t2_pf = resolve(rows, 4096, 8192, 32, is_gmm1=False)
            self.assertEqual(
                (t1_pf.tile_m, t1_pf.tile_k, t1_pf.tile_n, t1_pf.row_level),
                (256, 8192, 1024, 32),
            )
            self.assertEqual(
                (t2_pf.tile_m, t2_pf.tile_k, t2_pf.tile_n, t2_pf.row_level),
                (256, 4096, 2048, 32),
            )

        # Constrained VMEM (< 48 MiB) or 4-D fp32 scales skip 64 MiB TPU7x overrides.
        t1_low_vmem = resolve(
            8192, 8192, 4096, 32, is_gmm1=True, vmem_bytes=32 * 1024 * 1024
        )
        self.assertEqual(t1_low_vmem.row_level, 0)
        t1_fp32_scale = resolve(8192, 8192, 4096, 32, is_gmm1=True, u8_3d=False)
        self.assertEqual(t1_fp32_scale.row_level, 0)

        # Kimi-K3 EP8 shapes (3584, 6144 gated / 3072, 3584, 112 local experts): untouched.
        k1 = resolve(80, 3584, 6144, 112, is_gmm1=True, fuse_act="silu", u8_3d=False)
        k2_80 = resolve(80, 3072, 3584, 112, is_gmm1=False, u8_3d=False)
        k2_288 = resolve(288, 3072, 3584, 112, is_gmm1=False, u8_3d=False)
        k2_8192 = resolve(8192, 3072, 3584, 112, is_gmm1=False, u8_3d=False)
        self.assertEqual((k1.tile_m, k1.row_level), (80, 0))
        self.assertEqual((k2_80.tile_m, k2_80.row_level), (80, 0))
        self.assertEqual((k2_288.tile_m, k2_288.row_level), (128, 0))
        self.assertEqual(k2_8192.row_level, 0)

    def test_post_expert_rms_norm_matches_reference(self):
        """Fused per-expert RMSNorm + combine matches dense JAX reference
        across EP=1, EP>1 (offset>0 with unowned experts across ep_route,
        dense_route, and argsort fallback), m=1 single-token, and packed
        MXFP4 with bf16 scales."""
        k, n, g_local, topk = 128, 128, 4, 2
        eps = 1e-12

        # (a) EP=1 (both TensorCore gather and SparseCore gather)
        hidden, w1, w2, w_tk, ids = _make_inputs(
            32, k, n, g_local, topk, seed=21, gated=False
        )
        norm_w = 1.0 + 0.2 * jax.random.normal(
            jax.random.PRNGKey(22), (g_local, k), dtype=jnp.float32
        )
        ref_ep1 = _jax_reference_moe(
            hidden,
            w1,
            w2,
            w_tk,
            ids,
            "relu2",
            post_expert_rms_norm_weight=norm_w,
            post_expert_rms_norm_eps=eps,
        )
        for use_sc in (0, 1):
            with self.subTest(case="ep1", use_sc_gather=use_sc):
                out = jax.block_until_ready(
                    _call_production_kernel(
                        hidden,
                        w1,
                        w2,
                        w_tk,
                        ids,
                        activation="relu2",
                        use_sc_gather=use_sc,
                        post_expert_rms_norm_weight=norm_w,
                        post_expert_rms_norm_eps=eps,
                    )
                )
                out32 = jnp.asarray(out).astype(jnp.float32)
                self.assertTrue(bool(jnp.all(jnp.isfinite(out32))))
                self.assertLess(float(jnp.max(jnp.abs(out32 - ref_ep1))), 5e-2)

        # (b) EP>1 with expert_group_offset > 0 (global experts 0..7, rank owns 4..7)
        global_g, offset = 8, 4
        ids_ep = jax.random.randint(
            jax.random.PRNGKey(23), (32, topk), 0, global_g, dtype=jnp.int32
        )
        ref_ep = _jax_reference_moe(
            hidden,
            w1,
            w2,
            w_tk,
            ids_ep,
            "relu2",
            expert_group_offset=offset,
            post_expert_rms_norm_weight=norm_w,
            post_expert_rms_norm_eps=eps,
        )
        for label, use_sc, dense_thresh in (
            ("argsort_tc", 0, 0),
            ("ep_counting_sc", 1, 0),
            ("dense_route", 0, 512),
        ):
            with self.subTest(case="ep_gt_1", path=label):
                out = jax.block_until_ready(
                    _call_production_kernel(
                        hidden,
                        w1,
                        w2,
                        w_tk,
                        ids_ep,
                        activation="relu2",
                        global_num_experts=global_g,
                        expert_group_offset=offset,
                        use_sc_gather=use_sc,
                        permute_dense_threshold=dense_thresh,
                        post_expert_rms_norm_weight=norm_w,
                        post_expert_rms_norm_eps=eps,
                    )
                )
                out32 = jnp.asarray(out).astype(jnp.float32)
                self.assertTrue(bool(jnp.all(jnp.isfinite(out32))))
                self.assertLess(float(jnp.max(jnp.abs(out32 - ref_ep))), 5e-2)

        # (c) m=1 single-token decode (with EP offset > 0 and single_token path)
        h1, _, _, w_tk1, _ = _make_inputs(1, k, n, g_local, topk, seed=24, gated=False)
        ids_1 = jnp.array([[2, 5]], dtype=jnp.int32)  # 2 is unowned, 5 is local 1
        ref_1 = _jax_reference_moe(
            h1,
            w1,
            w2,
            w_tk1,
            ids_1,
            "relu2",
            expert_group_offset=offset,
            post_expert_rms_norm_weight=norm_w,
            post_expert_rms_norm_eps=eps,
        )
        for dense_thresh in (0, 64):
            with self.subTest(
                case="single_token", permute_dense_threshold=dense_thresh
            ):
                out = jax.block_until_ready(
                    _call_production_kernel(
                        h1,
                        w1,
                        w2,
                        w_tk1,
                        ids_1,
                        activation="relu2",
                        global_num_experts=global_g,
                        expert_group_offset=offset,
                        permute_dense_threshold=dense_thresh,
                        post_expert_rms_norm_weight=norm_w,
                        post_expert_rms_norm_eps=eps,
                    )
                )
                out32 = jnp.asarray(out).astype(jnp.float32)
                self.assertTrue(bool(jnp.all(jnp.isfinite(out32))))
                self.assertLess(float(jnp.max(jnp.abs(out32 - ref_1))), 5e-2)

        # (d) Packed MXFP4 with bf16 scales + EP>1 + fused per-expert RMSNorm
        key = jax.random.PRNGKey(25)
        kw1, kw2, ks1, ks2 = jax.random.split(key, 4)
        w1_u8 = jax.random.randint(kw1, (g_local, k // 2, n), 0, 256, dtype=jnp.uint8)
        w2_u8 = jax.random.randint(kw2, (g_local, n // 2, k), 0, 256, dtype=jnp.uint8)
        w1_s_f32 = jnp.exp2(
            jax.random.randint(
                ks1, (g_local, k // 32, 1, n), -6, -3, dtype=jnp.int32
            ).astype(jnp.float32)
        )
        w2_s_f32 = jnp.exp2(
            jax.random.randint(
                ks2, (g_local, n // 32, 1, k), -6, -3, dtype=jnp.int32
            ).astype(jnp.float32)
        )
        out_fp4 = jax.block_until_ready(
            _call_production_kernel(
                hidden,
                w1_u8,
                w2_u8,
                w_tk,
                ids_ep,
                activation="relu2",
                w1_scale=w1_s_f32.astype(jnp.bfloat16),
                w2_scale=w2_s_f32.astype(jnp.bfloat16),
                global_num_experts=global_g,
                expert_group_offset=offset,
                use_sc_gather=1,
                post_expert_rms_norm_weight=norm_w,
                post_expert_rms_norm_eps=eps,
            )
        )
        ref_fp4 = _jax_reference_moe(
            hidden,
            _dequant_packed_mxfp4_jax(w1_u8, w1_s_f32),
            _dequant_packed_mxfp4_jax(w2_u8, w2_s_f32),
            w_tk,
            ids_ep,
            "relu2",
            expert_group_offset=offset,
            post_expert_rms_norm_weight=norm_w,
            post_expert_rms_norm_eps=eps,
        )
        out_fp4_32 = jnp.asarray(out_fp4).astype(jnp.float32)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out_fp4_32))))
        self.assertLess(float(jnp.max(jnp.abs(out_fp4_32 - ref_fp4))), 5e-2)

    def test_post_expert_rms_norm_nan_safe_on_unowned_rows(self):
        """Rows past num_owned (zero_init=False garbage) poisoned with NaN
        must not leak into owned rows or the dense_route combine output."""
        from sglang_tpu.moe.pallas.fused_moe_op import (
            _apply_post_expert_rms_norm,
            _dense_rank_route,
            _dense_route_combine,
        )

        m, topk, g_local, global_g, offset, hidden = 8, 2, 4, 8, 4, 128
        key = jax.random.PRNGKey(30)
        kg, kw, ktw, kids = jax.random.split(key, 4)
        topk_ids = jax.random.randint(kids, (m, topk), 0, global_g, dtype=jnp.int32)
        topk_weights = jax.nn.softmax(
            jax.random.normal(ktw, (m, topk), dtype=jnp.float32), axis=-1
        ).astype(jnp.bfloat16)
        route = _dense_rank_route(topk_ids.reshape(-1), topk_weights, g_local, offset)
        gmm2 = jax.random.normal(kg, (m * topk, hidden), dtype=jnp.float32).astype(
            jnp.bfloat16
        )
        owned_mask = jnp.arange(m * topk) < route.num_owned
        gmm2_poisoned = jnp.where(owned_mask[:, None], gmm2, jnp.nan)
        norm_w = 1.0 + 0.2 * jax.random.normal(kw, (g_local, hidden), dtype=jnp.float32)

        normed = _apply_post_expert_rms_norm(
            gmm2_poisoned, norm_w, 1e-12, route.group_sizes
        )
        combined = _dense_route_combine(normed, route, m)
        self.assertTrue(bool(jnp.all(jnp.isfinite(combined))))

    def _check_ragged_pallas_rms_norm_parity(
        self, n_rows, g_local, row_start, gs_list, zero_init
    ):
        """Ragged Pallas RMSNorm matches fp32 reference across aligned/unaligned
        row_start, zero_init=True (unowned zeros preserved), zero_init=False
        (unowned NaNs isolated), and zero-owned-rows."""
        from sglang_tpu.moe.pallas.fused_moe_op import (
            _ragged_post_expert_rms_norm_pallas,
        )

        hidden, eps = 256, 1e-12
        key = jax.random.PRNGKey(n_rows + row_start + int(zero_init))
        kx, kw = jax.random.split(key)
        x = jax.random.normal(kx, (n_rows, hidden), jnp.float32).astype(jnp.bfloat16)
        w = 1.0 + 0.2 * jax.random.normal(kw, (g_local, hidden), jnp.float32)
        gs = jnp.array(gs_list, dtype=jnp.int32)
        num_owned = int(sum(gs_list))
        idx = jnp.arange(n_rows, dtype=jnp.int32)
        owned = (idx >= row_start) & (idx < row_start + num_owned)
        unowned_fill = jnp.asarray(0.0 if zero_init else jnp.nan, dtype=jnp.bfloat16)
        x_in = jnp.where(owned[:, None], x, unowned_fill)

        got = jax.block_until_ready(
            jax.jit(
                lambda a, wt, g, rs: _ragged_post_expert_rms_norm_pallas(
                    a, wt, eps, g, row_start=rs
                )
            )(x_in, w, gs, jnp.array(row_start, dtype=jnp.int32))
        )

        # Reference on owned rows.
        if num_owned > 0:
            local_e = jnp.clip(
                jnp.sum(
                    (idx - row_start)[:, None] >= jnp.cumsum(gs)[None, :],
                    axis=1,
                ),
                0,
                g_local - 1,
            )
            x_f32 = jnp.where(owned[:, None], x.astype(jnp.float32), 0.0)
            inv_rms = jax.lax.rsqrt(
                jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps
            )
            ref_owned = (x_f32 * inv_rms * w[local_e]).astype(jnp.bfloat16)
            got_owned = got[row_start : row_start + num_owned].astype(jnp.float32)
            ref_slice = ref_owned[row_start : row_start + num_owned].astype(jnp.float32)
            self.assertTrue(bool(jnp.all(jnp.isfinite(got_owned))))
            max_abs = float(jnp.max(jnp.abs(got_owned - ref_slice)))
            self.assertLess(max_abs, 1e-2)
        if zero_init:
            unowned_vals = got[~owned].astype(jnp.float32)
            if unowned_vals.size > 0:
                self.assertEqual(float(jnp.max(jnp.abs(unowned_vals))), 0.0)

    def test_ragged_pallas_rms_norm_r32_e6_rs0_zi1(self):
        self._check_ragged_pallas_rms_norm_parity(32, 6, 0, [3, 0, 5, 2, 0, 4], True)

    def test_ragged_pallas_rms_norm_r32_e6_rs0_zi0(self):
        self._check_ragged_pallas_rms_norm_parity(32, 6, 0, [3, 0, 5, 2, 0, 4], False)

    def test_ragged_pallas_rms_norm_r48_e8_rs5_zi1(self):
        self._check_ragged_pallas_rms_norm_parity(
            48, 8, 5, [4, 7, 0, 12, 3, 0, 2, 1], True
        )

    def test_ragged_pallas_rms_norm_r48_e8_rs5_zi0(self):
        self._check_ragged_pallas_rms_norm_parity(
            48, 8, 5, [4, 7, 0, 12, 3, 0, 2, 1], False
        )

    def test_ragged_pallas_rms_norm_r256_e16_rs19_zi1(self):
        self._check_ragged_pallas_rms_norm_parity(
            256,
            16,
            19,
            [0, 10, 25, 0, 8, 17, 5, 0, 12, 0, 3, 9, 0, 4, 6, 2],
            True,
        )

    def test_ragged_pallas_rms_norm_r256_e16_rs19_zi0(self):
        self._check_ragged_pallas_rms_norm_parity(
            256,
            16,
            19,
            [0, 10, 25, 0, 8, 17, 5, 0, 12, 0, 3, 9, 0, 4, 6, 2],
            False,
        )

    def test_ragged_pallas_rms_norm_r256_e8_zero_zi1(self):
        self._check_ragged_pallas_rms_norm_parity(256, 8, 16, [0] * 8, True)

    def test_ragged_pallas_rms_norm_r256_e8_zero_zi0(self):
        self._check_ragged_pallas_rms_norm_parity(256, 8, 16, [0] * 8, False)

    def test_apply_post_expert_rms_norm_pallas_dispatch_gate(self):
        """Exercise the n_rows >= 2048 Pallas dispatch gate (called at 2048, not 2047)."""
        from sglang_tpu.moe.pallas import fused_moe_op
        from sglang_tpu.moe.pallas.fused_moe_op import _apply_post_expert_rms_norm

        hidden, eps, g_gate = 256, 1e-12, 8
        gs_gate = jnp.array([32, 0, 64, 16, 0, 48, 32, 64], dtype=jnp.int32)
        num_owned_gate = int(sum(gs_gate))

        # Below threshold (2047): must stay on XLA fallback (Pallas not called).
        kx_lo, kw_lo = jax.random.split(jax.random.PRNGKey(2047))
        x_lo = jax.random.normal(kx_lo, (2047, hidden), jnp.float32).astype(
            jnp.bfloat16
        )
        w_lo = 1.0 + 0.2 * jax.random.normal(kw_lo, (g_gate, hidden), jnp.float32)
        with mock.patch.object(
            fused_moe_op,
            "_ragged_post_expert_rms_norm_pallas",
            wraps=fused_moe_op._ragged_post_expert_rms_norm_pallas,
        ) as spy_lo:
            jax.block_until_ready(
                jax.jit(lambda a, wt, g: _apply_post_expert_rms_norm(a, wt, eps, g))(
                    x_lo, w_lo, gs_gate
                )
            )
        spy_lo.assert_not_called()

        # At threshold (2048): must dispatch to Pallas and match reference.
        n_rows_gate = 2048
        kx, kw = jax.random.split(jax.random.PRNGKey(2048))
        x_gate = jax.random.normal(kx, (n_rows_gate, hidden), jnp.float32).astype(
            jnp.bfloat16
        )
        w_gate = 1.0 + 0.2 * jax.random.normal(kw, (g_gate, hidden), jnp.float32)
        idx_gate = jnp.arange(n_rows_gate, dtype=jnp.int32)
        owned_gate = idx_gate < num_owned_gate
        x_gate_in = jnp.where(
            owned_gate[:, None], x_gate, jnp.asarray(0.0, dtype=jnp.bfloat16)
        )
        with mock.patch.object(
            fused_moe_op,
            "_ragged_post_expert_rms_norm_pallas",
            wraps=fused_moe_op._ragged_post_expert_rms_norm_pallas,
        ) as spy_hi:
            got_gate = jax.block_until_ready(
                jax.jit(lambda a, wt, g: _apply_post_expert_rms_norm(a, wt, eps, g))(
                    x_gate_in, w_gate, gs_gate
                )
            )
        spy_hi.assert_called_once()
        local_e_gate = jnp.clip(
            jnp.sum(idx_gate[:, None] >= jnp.cumsum(gs_gate)[None, :], axis=1),
            0,
            g_gate - 1,
        )
        x_f32_gate = jnp.where(owned_gate[:, None], x_gate.astype(jnp.float32), 0.0)
        inv_rms_gate = jax.lax.rsqrt(
            jnp.mean(jnp.square(x_f32_gate), axis=-1, keepdims=True) + eps
        )
        ref_gate = (x_f32_gate * inv_rms_gate * w_gate[local_e_gate]).astype(
            jnp.bfloat16
        )
        self.assertLess(
            float(
                jnp.max(
                    jnp.abs(
                        got_gate[:num_owned_gate].astype(jnp.float32)
                        - ref_gate[:num_owned_gate].astype(jnp.float32)
                    )
                )
            ),
            1e-2,
        )
        self.assertEqual(
            float(jnp.max(jnp.abs(got_gate[num_owned_gate:].astype(jnp.float32)))),
            0.0,
        )


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestFusedMoEJaxKernelGuards(unittest.TestCase):
    """Negative tests pinning the kernel's documented error contracts
    (raised via the module-level ``_fuse_act_name`` helper)."""

    def test_swiglu_oai_maps_to_kernel_name(self):
        """SGLang spells the GPT-OSS gating ``swiglu_oai``; gmm_v2's
        in-kernel ``fuse_act`` spells it ``swigluoai``. Both spellings must
        map through, since the activation is applied inside GMM1."""
        from sglang_tpu.moe.pallas.fused_moe_op import _fuse_act_name

        self.assertEqual(_fuse_act_name("swiglu_oai"), "swigluoai")
        self.assertEqual(_fuse_act_name("swigluoai"), "swigluoai")

    def test_unknown_activation_raises_not_implemented(self):
        """A typo or future activation name shouldn't fall through to a
        default branch -- it must surface as NotImplementedError naming
        the offending value, so a model that requests a new activation
        gets a clear failure mode.
        """
        from sglang_tpu.moe.pallas.fused_moe_op import _fuse_act_name

        with self.assertRaises(NotImplementedError) as cm:
            _fuse_act_name("relu2")
        self.assertIn("relu2", str(cm.exception))


def _pad_moe_weights(w1, w1_bias, w2, w2_bias, *, k_padded, n_padded):
    """Zero-pad unpadded MoE weights the way ``prepare_tpu_mxfp4_moe_weights``
    lays them out: hidden (w1's K, w2's N) to ``k_padded``, and each of gate
    and up (w1's N halves) and w2's K to ``n_padded``."""
    _, k, two_n = w1.shape
    n = two_n // 2
    w1_pad = ((0, 0), (0, k_padded - k), (0, n_padded - n))
    b1_pad = ((0, 0), (0, 0), (0, n_padded - n))
    w1 = jnp.concatenate(
        [jnp.pad(w1[..., :n], w1_pad), jnp.pad(w1[..., n:], w1_pad)], axis=-1
    )
    w1_bias = jnp.concatenate(
        [jnp.pad(w1_bias[..., :n], b1_pad), jnp.pad(w1_bias[..., n:], b1_pad)],
        axis=-1,
    )
    w2 = jnp.pad(w2, ((0, 0), (0, n_padded - n), (0, k_padded - k)))
    w2_bias = jnp.pad(w2_bias, ((0, 0), (0, 0), (0, k_padded - k)))
    return w1, w1_bias, w2, w2_bias


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestFusedMoEPaddedIntermediate(unittest.TestCase):
    """GPT-OSS's MoE at TP1: hidden = intermediate = 2880. The loader pads the
    intermediate to ``gmm_v2.pad_size_n_to_fewest_tiles`` (3072 on tpu7x)
    rather than the 128-aligned 2944 that GMM1 splits into 128-wide tiles.
    With 128 MiB of VMEM 2944 is one tile and the two widths coincide."""

    HIDDEN = INTER = 2880
    K = 2944  # hidden padded to 128 lanes

    def _padded_inter(self):
        from sglang_tpu.moe.pallas.gmm_v2 import pad_size_n_to_fewest_tiles

        return pad_size_n_to_fewest_tiles(
            self.K, self.INTER, jnp.bfloat16, fuse_act="swigluoai"
        )

    def _gmm1_tile_n(self, size_m, size_n):
        """The N tile make_gmm_configs runs for GMM1 on this chip."""
        from sglang_tpu.moe.pallas import gmm_v2

        spec = jax.ShapeDtypeStruct
        return gmm_v2.make_gmm_configs(
            spec((size_m, self.K), jnp.bfloat16),
            spec((1, self.K, 2 * size_n), jnp.bfloat16),
            None,
            None,
            spec((1,), jnp.int32),
            spec((1,), jnp.int32),
            tile_info=gmm_v2.calculate_tiling,
            vmem_limit_bytes=gmm_v2.default_vmem_limit_bytes(),
            out_dtype=None,
            acc_dtype=None,
            maybe_quantize_lhs=True,
            zero_initialize=True,
            fuse_act="swigluoai",
        ).tiles.tile_n

    def test_padded_width_runs_fewer_gmm1_tiles(self):
        from jax._src.pallas.mosaic import tpu_info
        from jax.experimental.pallas import tpu as pltpu

        # The loader sizes the width against the per-chip metadata
        # tpu_info_for_cpu_export swaps in, so that has to match what the
        # kernel sees in every field the tiling reads.
        chip = tpu_info.chip_version_from_device_kind(jax.devices()[0].device_kind)
        export = tpu_info.get_tpu_info_for_chip(chip, 1)
        runtime = pltpu.get_tpu_info()
        for field in ("vmem_capacity_bytes", "num_lanes", "mxu_column_size"):
            with self.subTest(field=field):
                self.assertEqual(getattr(export, field), getattr(runtime, field))
        self.assertEqual(
            export.get_sublane_tiling(jnp.bfloat16),
            runtime.get_sublane_tiling(jnp.bfloat16),
        )

        padded = self._padded_inter()
        prefill_m = 4096
        tile_n = self._gmm1_tile_n(prefill_m, padded)
        self.assertLessEqual(
            padded // tile_n, self.K // self._gmm1_tile_n(prefill_m, self.K)
        )
        if runtime.vmem_capacity_bytes == 64 * 2**20:
            self.assertEqual((padded, tile_n), (3072, 1024))
        # Decode steps route fewer rows, which only widens the tile.
        for size_m in (16, 32, 128):
            with self.subTest(size_m=size_m):
                self.assertGreaterEqual(self._gmm1_tile_n(size_m, padded), tile_n)

    def test_padded_intermediate_matches_the_128_aligned_width(self):
        """Zero gate/up columns and bias give zero activations, which meet
        zero rows of w2, so only the accumulation order may differ."""
        from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax

        g, topk = 8, 4
        hidden, w1, w2, topk_weights, topk_ids = _make_inputs(
            512, self.HIDDEN, self.INTER, g, topk, seed=0
        )
        kb1, kb2 = jax.random.split(jax.random.PRNGKey(1))
        w1_bias = jax.random.normal(kb1, (g, 1, 2 * self.INTER), jnp.float32) * 0.05
        w2_bias = jax.random.normal(kb2, (g, 1, self.HIDDEN), jnp.float32) * 0.05
        widths = {
            "lane_aligned": self.K,
            "fewest_tiles": self._padded_inter(),
        }
        weights = {
            name: _pad_moe_weights(
                w1, w1_bias, w2, w2_bias, k_padded=self.K, n_padded=n_padded
            )
            for name, n_padded in widths.items()
        }
        # 8 tokens is a decode step (32 routed rows), 512 a prefill chunk.
        for m in (8, 512):
            outs = {}
            for name, (pw1, pb1, pw2, pb2) in weights.items():
                outs[name] = jax.block_until_ready(
                    _fused_moe_jax(
                        hidden[:m],
                        pw1,
                        pw2,
                        topk_weights[:m],
                        topk_ids[:m],
                        None,
                        None,
                        pb1,
                        pb2,
                        topk,
                        "swigluoai",
                    )
                ).astype(jnp.float32)
            base, got = outs["lane_aligned"], outs["fewest_tiles"]
            with self.subTest(m=m, widths=widths):
                self.assertTrue(bool(jnp.all(jnp.isfinite(got))))
                max_diff = float(jnp.max(jnp.abs(got - base)))
                # A couple of bf16 ulps at the output's largest magnitude.
                tol = 2**-6 * max(1.0, float(jnp.max(jnp.abs(base))))
                self.assertLess(max_diff, tol)


if __name__ == "__main__":
    unittest.main()
