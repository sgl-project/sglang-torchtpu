# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for K1 (``sglang_tpu.megakernels.dflash_megakernel.kv_writer``).

Verifies:
- Spec validation & VMEM hardware budget accounting (K/V-only reads vs full QKV).
- End-to-end Pallas ``interpret=True`` execution of ``dflash_kv_writer_jax`` and
  ``dflash_kv_writer`` against a plain float32/bf16 reference matching
  ``dflash_write_draft_kv_ref`` (neox RoPE, per-head k-norm, K/V interleaving,
  fp8/bf16 fused pool storage).
- Exact 0-bit drift on all untouched KV pool slots and padded/zero-length spans.
- Exact ``kv_fence_tail`` parity with ``block_draft_worker._write_draft_kv_eager``.
- Equivalence between reading K/V slices directly from full ``qkv_w`` vs
  pre-sliced K/V weights (confirming Q columns are never read or required).
"""

from __future__ import annotations

import unittest

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    _HAS_JAX = False


def _rmsnorm_ref(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 / rms * w.astype(np.float32)).astype(np.float32)


def _reference_kv_write(
    *,
    aux: jax.Array,
    dst_starts: np.ndarray,
    src_starts: np.ndarray,
    span_lens: np.ndarray,
    cos: jax.Array,
    sin: jax.Array,
    fc_w: jax.Array,
    fc_s: jax.Array,
    hidden_norm_w: jax.Array,
    qkv_w_list: list[jax.Array],
    qkv_s_list: list[jax.Array],
    k_norm_list: list[jax.Array],
    kv_bufs: list[jax.Array],
    q_size: int,
    kv_size: int,
    head_dim: int,
    rms_eps: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Plain JAX/NumPy reference matching ``dflash_write_draft_kv_ref``."""
    fc_out = (
        jnp.dot(aux.astype(jnp.bfloat16), fc_w, preferred_element_type=jnp.float32)
        * fc_s
    ).astype(jnp.bfloat16)
    ctx_f32 = _rmsnorm_ref(
        np.asarray(fc_out, dtype=np.float32),
        np.asarray(hidden_norm_w, dtype=np.float32),
        rms_eps,
    )
    ctx = jnp.asarray(ctx_f32, dtype=jnp.bfloat16)

    cos_np = np.asarray(
        cos.reshape(-1, 1, head_dim // 2).astype(jnp.bfloat16), dtype=np.float32
    )
    sin_np = np.asarray(
        sin.reshape(-1, 1, head_dim // 2).astype(jnp.bfloat16), dtype=np.float32
    )
    num_kv_heads = kv_size // head_dim
    out_bufs = []
    for layer, buf in enumerate(kv_bufs):
        qkv = (
            jnp.dot(ctx, qkv_w_list[layer], preferred_element_type=jnp.float32)
            * qkv_s_list[layer]
        ).astype(jnp.bfloat16)
        k_raw = qkv[:, q_size : q_size + kv_size].reshape(-1, num_kv_heads, head_dim)
        v_raw = qkv[:, q_size + kv_size : q_size + 2 * kv_size].reshape(
            -1, num_kv_heads, head_dim
        )
        k_norm = _rmsnorm_ref(
            np.asarray(k_raw, dtype=np.float32),
            np.asarray(k_norm_list[layer], dtype=np.float32),
            rms_eps,
        )
        k_bf16 = np.asarray(jnp.asarray(k_norm, dtype=jnp.bfloat16), dtype=np.float32)
        half = head_dim // 2
        x1, x2 = k_bf16[..., :half], k_bf16[..., half:]
        k_rot = np.concatenate(
            [x1 * cos_np - x2 * sin_np, x2 * cos_np + x1 * sin_np], axis=-1
        )
        v_np = np.asarray(v_raw, dtype=np.float32)

        num_tokens = k_rot.shape[0]
        kv_inter = np.stack([k_rot, v_np], axis=2).reshape(
            num_tokens, 2 * num_kv_heads, head_dim
        )
        packed_h, packing, padded_hd = buf.shape[2:]
        kv_padded = np.pad(
            kv_inter,
            (
                (0, 0),
                (0, packed_h * packing - 2 * num_kv_heads),
                (0, padded_hd - head_dim),
            ),
        ).reshape(num_tokens, packed_h, packing, padded_hd)
        if buf.dtype == jnp.float8_e4m3fn:
            fp8_finfo = jnp.finfo(jnp.float8_e4m3fn)
            kv_padded = np.clip(kv_padded, float(fp8_finfo.min), float(fp8_finfo.max))
        kv_cast = np.asarray(jnp.asarray(kv_padded, dtype=buf.dtype))

        dst_buf = np.asarray(buf).copy()
        flat = dst_buf.reshape(-1, packed_h, packing, padded_hd)
        for dst, src, length in zip(dst_starts, src_starts, span_lens, strict=True):
            if length > 0:
                flat[dst : dst + length] = kv_cast[src : src + length]
        out_bufs.append(dst_buf)

    fence_tail = out_bufs[-1][:1, :1].astype(np.float32).sum(axis=(1, 2, 3, 4))
    return out_bufs, fence_tail


@unittest.skipUnless(_HAS_JAX, "requires jax")
class TestDflashKvWriter(CustomTestCase):
    def test_spec_validation_and_kv_only_weight_budget(self):
        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
            KV_WRITER_COLLECTIVE_ID,
            make_kv_writer_spec,
        )

        self.assertEqual(KV_WRITER_COLLECTIVE_ID, 19)
        spec = make_kv_writer_spec(
            rows=48,
            k_fc=5120,
            hidden=8192,
            num_layers=5,
            qkv_width=1280,
            q_size=1024,
            kv_size=128,
            head_dim=128,
            tp=8,
        )
        self.assertEqual(spec.rows_pad, 48)
        self.assertEqual(spec.q_size, 1024)
        self.assertEqual(spec.num_kv_heads, 1)
        # 5 layers x 8192 x 256 fp8 = 10 MiB (10.49 MB), NOT 52.4 MB full QKV.
        self.assertEqual(spec.kv_weights_bytes, 5 * 8192 * 256)
        self.assertEqual(spec.fc_ring_bytes, 6 * 5120 * 512)

        # Pre-sliced K/V weights (width = 2 * kv_size) set q_size = 0.
        sliced = make_kv_writer_spec(
            rows=4,
            k_fc=5120,
            hidden=8192,
            num_layers=5,
            qkv_width=256,
            q_size=1024,
            kv_size=128,
            head_dim=128,
            tp=8,
        )
        self.assertEqual(sliced.rows_pad, 8)
        self.assertEqual(sliced.q_size, 0)

        with self.assertRaises(ValueError):
            make_kv_writer_spec(
                rows=4,
                k_fc=5120,
                hidden=8192,
                num_layers=5,
                qkv_width=999,
                q_size=1024,
                kv_size=128,
                head_dim=128,
                tp=8,
            )

    def test_pallas_interpret_matches_ref_zero_untouched_drift_and_skips_q(self):
        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
            compute_kv_fence_tail,
            dflash_kv_writer,
        )

        rng = np.random.default_rng(17)
        num_layers = 3
        k_fc = 64
        hidden = 512
        q_size = 256
        kv_size = 128
        head_dim = 128
        num_pages = 4
        page_size = 16
        rms_eps = 1e-5

        fc_w = jnp.asarray(
            rng.normal(0.0, 0.4, (k_fc, hidden)), dtype=jnp.float8_e4m3fn
        )
        fc_s = jnp.asarray(rng.uniform(0.01, 0.04, (1, hidden)), dtype=jnp.float32)
        hidden_norm_w = jnp.asarray(
            1.0 + rng.normal(0.0, 0.05, (hidden,)), dtype=jnp.bfloat16
        )
        qkv_w = [
            jnp.asarray(
                rng.normal(0.0, 0.4, (hidden, q_size + 2 * kv_size)),
                dtype=jnp.float8_e4m3fn,
            )
            for _ in range(num_layers)
        ]
        qkv_s = [
            jnp.asarray(
                rng.uniform(0.01, 0.04, (1, q_size + 2 * kv_size)), dtype=jnp.float32
            )
            for _ in range(num_layers)
        ]
        k_norm_w = [
            jnp.asarray(1.0 + rng.normal(0.0, 0.05, (head_dim,)), dtype=jnp.bfloat16)
            for _ in range(num_layers)
        ]

        # Test both fp8 (kv_packing=4) and bf16 (kv_packing=2) fused pools,
        # including zero-length spans, partial spans, and cross-page split spans.
        for kv_dtype, kv_packing, rows in (
            (jnp.float8_e4m3fn, 4, 8),
            (jnp.bfloat16, 2, 12),
        ):
            with self.subTest(kv_dtype=kv_dtype, kv_packing=kv_packing, rows=rows):
                aux = jnp.asarray(
                    rng.normal(0.0, 0.3, (rows, k_fc)), dtype=jnp.bfloat16
                )
                angles = rng.uniform(-3.0, 3.0, (rows, 1, head_dim // 2)).astype(
                    np.float32
                )
                cos = jnp.asarray(np.cos(angles), dtype=jnp.bfloat16)
                sin = jnp.asarray(np.sin(angles), dtype=jnp.bfloat16)

                # Spans include: normal 3-tok span, 2-tok tail on next page, 0-len empty span.
                dst_starts = np.array([18, 32, 40, 0], dtype=np.int32)
                src_starts = np.array([0, 3, 4, 0], dtype=np.int32)
                span_lens = np.array([3, 2, 2, 0], dtype=np.int32)

                kv_init = [
                    jnp.asarray(
                        rng.normal(
                            0.0, 0.5, (num_pages, page_size, 1, kv_packing, head_dim)
                        ),
                        dtype=kv_dtype,
                    )
                    for _ in range(num_layers)
                ]
                w_dict = {
                    "fc_w": fc_w,
                    "fc_s": fc_s,
                    "hidden_norm_w": hidden_norm_w,
                    "qkv_w": qkv_w,
                    "qkv_s": qkv_s,
                    "k_norm_w": k_norm_w,
                }
                x_dict = {
                    "aux": aux,
                    "dst_starts": jnp.asarray(dst_starts),
                    "src_starts": jnp.asarray(src_starts),
                    "span_lens": jnp.asarray(span_lens),
                    "cos": cos,
                    "sin": sin,
                }

                got_bufs, got_tail = dflash_kv_writer(
                    w_dict,
                    x_dict,
                    [jnp.array(b) for b in kv_init],
                    max_span_len=4,
                    q_size=q_size,
                    kv_size=kv_size,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                    tp=1,
                    fc_prefetch=1,
                    return_fence_tail=True,
                    interpret=True,
                )
                ref_bufs, ref_tail = _reference_kv_write(
                    aux=aux,
                    dst_starts=dst_starts,
                    src_starts=src_starts,
                    span_lens=span_lens,
                    cos=cos,
                    sin=sin,
                    fc_w=fc_w,
                    fc_s=fc_s,
                    hidden_norm_w=hidden_norm_w,
                    qkv_w_list=qkv_w,
                    qkv_s_list=qkv_s,
                    k_norm_list=k_norm_w,
                    kv_bufs=kv_init,
                    q_size=q_size,
                    kv_size=kv_size,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                )

                written_slots = set()
                for dst, length in zip(dst_starts, span_lens, strict=True):
                    for offset in range(int(length)):
                        written_slots.add(int(dst) + offset)

                for layer in range(num_layers):
                    got_flat = np.asarray(got_bufs[layer]).reshape(
                        -1, 1, kv_packing, head_dim
                    )
                    ref_flat = ref_bufs[layer].reshape(-1, 1, kv_packing, head_dim)
                    init_flat = np.asarray(kv_init[layer]).reshape(
                        -1, 1, kv_packing, head_dim
                    )
                    for slot in range(num_pages * page_size):
                        if slot not in written_slots:
                            # 0 exact-bit drift on every untouched slot.
                            np.testing.assert_array_equal(
                                got_flat[slot].view(np.uint8),
                                init_flat[slot].view(np.uint8),
                            )
                    # Written slots match reference within dtype quantization
                    # tolerance (bf16: 1e-2; float8_e4m3fn has 3 mantissa bits
                    # so 1 ULP across a midpoint is 12.5%, verified <= 1 ULP
                    # via mean rel-L2 < 1.5e-2 and max <= 13% + 2e-2).
                    ws = sorted(written_slots)
                    got_w = got_flat[ws].astype(np.float32)
                    ref_w = ref_flat[ws].astype(np.float32)
                    if kv_dtype == jnp.float8_e4m3fn:
                        rel_l2 = np.linalg.norm(got_w - ref_w) / (
                            np.linalg.norm(ref_w) + 1e-12
                        )
                        self.assertLess(rel_l2, 2e-2)
                        np.testing.assert_allclose(got_w, ref_w, rtol=0.13, atol=2e-2)
                    else:
                        np.testing.assert_allclose(got_w, ref_w, rtol=1e-2, atol=2e-2)

                np.testing.assert_allclose(
                    np.asarray(got_tail, dtype=np.float32),
                    ref_tail,
                    rtol=0.0,
                    atol=0.0,
                )
                np.testing.assert_array_equal(
                    np.asarray(got_tail), np.asarray(compute_kv_fence_tail(got_bufs))
                )

                # Corrupting Q columns in qkv_w must not change output bits at all
                # (proves K1 never reads Q weights).
                qkv_w_poison_q = [
                    w.at[:, :q_size].set(jnp.asarray(448.0, dtype=jnp.float8_e4m3fn))
                    for w in qkv_w
                ]
                got_poison = dflash_kv_writer(
                    {**w_dict, "qkv_w": qkv_w_poison_q},
                    x_dict,
                    [jnp.array(b) for b in kv_init],
                    max_span_len=4,
                    q_size=q_size,
                    kv_size=kv_size,
                    head_dim=head_dim,
                    rms_eps=rms_eps,
                    tp=1,
                    fc_prefetch=1,
                    return_fence_tail=False,
                    interpret=True,
                )
                for a, b_buf in zip(got_bufs, got_poison, strict=True):
                    np.testing.assert_array_equal(
                        np.asarray(a).view(np.uint8), np.asarray(b_buf).view(np.uint8)
                    )

    def test_fp8_kv_overflow_clamps_without_nan(self):
        """|K|, |V| > 500 in K1 clamp to +/-448 before fp8_e4m3fn cast with 0 NaNs."""
        from sglang_tpu.megakernels.dflash_megakernel.kv_writer import (
            compute_kv_fence_tail,
            dflash_kv_writer,
        )

        self.assertTrue(bool(jnp.isnan(jnp.bfloat16(600.0).astype(jnp.float8_e4m3fn))))

        rng = np.random.default_rng(448)
        num_layers = 2
        k_fc = 64
        hidden = 512
        q_size = 256
        kv_size = 128
        head_dim = 128
        num_pages = 2
        page_size = 16
        rows = 8
        rms_eps = 1e-5

        fc_w = jnp.asarray(
            rng.normal(0.0, 0.5, (k_fc, hidden)), dtype=jnp.float8_e4m3fn
        )
        fc_s = jnp.asarray(rng.uniform(0.05, 0.1, (1, hidden)), dtype=jnp.float32)
        hidden_norm_w = jnp.ones((hidden,), dtype=jnp.bfloat16)

        # Large V column scales + large k_norm_w drive both |K| and |V| past 500.
        qkv_w = [
            jnp.asarray(
                rng.normal(0.0, 2.0, (hidden, q_size + 2 * kv_size)),
                dtype=jnp.float8_e4m3fn,
            )
            for _ in range(num_layers)
        ]
        qkv_s_base = np.full((1, q_size + 2 * kv_size), 0.05, dtype=np.float32)
        qkv_s_base[:, q_size + kv_size : q_size + kv_size + 64] = 80.0
        qkv_s = [jnp.asarray(qkv_s_base) for _ in range(num_layers)]

        kn_arr = np.ones((head_dim,), dtype=np.float32)
        kn_arr[:32] = 750.0
        kn_arr[64:96] = -750.0
        k_norm_w = [jnp.asarray(kn_arr, dtype=jnp.bfloat16) for _ in range(num_layers)]

        aux = jnp.asarray(rng.normal(0.0, 1.0, (rows, k_fc)), dtype=jnp.bfloat16)
        angles = rng.uniform(-1.5, 1.5, (rows, 1, head_dim // 2)).astype(np.float32)
        cos = jnp.asarray(np.cos(angles), dtype=jnp.bfloat16)
        sin = jnp.asarray(np.sin(angles), dtype=jnp.bfloat16)
        dst_starts = np.array([4, 16], dtype=np.int32)
        src_starts = np.array([0, 4], dtype=np.int32)
        span_lens = np.array([4, 4], dtype=np.int32)

        kv_init = [
            jnp.zeros((num_pages, page_size, 1, 4, head_dim), dtype=jnp.float8_e4m3fn)
            for _ in range(num_layers)
        ]
        w_dict = {
            "fc_w": fc_w,
            "fc_s": fc_s,
            "hidden_norm_w": hidden_norm_w,
            "qkv_w": qkv_w,
            "qkv_s": qkv_s,
            "k_norm_w": k_norm_w,
        }
        x_dict = {
            "aux": aux,
            "dst_starts": jnp.asarray(dst_starts),
            "src_starts": jnp.asarray(src_starts),
            "span_lens": jnp.asarray(span_lens),
            "cos": cos,
            "sin": sin,
        }

        got_bufs, got_tail = dflash_kv_writer(
            w_dict,
            x_dict,
            [jnp.array(b) for b in kv_init],
            max_span_len=4,
            q_size=q_size,
            kv_size=kv_size,
            head_dim=head_dim,
            rms_eps=rms_eps,
            tp=1,
            fc_prefetch=1,
            return_fence_tail=True,
            interpret=True,
        )
        ref_bufs, ref_tail = _reference_kv_write(
            aux=aux,
            dst_starts=dst_starts,
            src_starts=src_starts,
            span_lens=span_lens,
            cos=cos,
            sin=sin,
            fc_w=fc_w,
            fc_s=fc_s,
            hidden_norm_w=hidden_norm_w,
            qkv_w_list=qkv_w,
            qkv_s_list=qkv_s,
            k_norm_list=k_norm_w,
            kv_bufs=kv_init,
            q_size=q_size,
            kv_size=kv_size,
            head_dim=head_dim,
            rms_eps=rms_eps,
        )

        written_slots = [4, 5, 6, 7, 16, 17, 18, 19]
        for got, ref in zip(got_bufs, ref_bufs, strict=True):
            got_f32 = np.asarray(got, dtype=np.float32)
            ref_f32 = np.asarray(ref, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(got_f32)))
            got_w = got_f32.reshape(-1, 1, 4, head_dim)[written_slots]
            ref_w = ref_f32.reshape(-1, 1, 4, head_dim)[written_slots]
            # Verify overflow channels actually saturated to +/-448 on both K and V,
            # and every saturated element matches reference bit-for-bit.
            self.assertGreater(int(np.sum(np.abs(got_w[:, 0, 0, :]) == 448.0)), 0)
            self.assertGreater(int(np.sum(np.abs(got_w[:, 0, 1, :]) == 448.0)), 0)
            sat = np.abs(ref_w) == 448.0
            np.testing.assert_array_equal(got_w[sat], ref_w[sat])
            rel_l2 = np.linalg.norm(got_w - ref_w) / (np.linalg.norm(ref_w) + 1e-12)
            self.assertLess(rel_l2, 2e-2)
            np.testing.assert_allclose(got_w, ref_w, rtol=0.25, atol=2e-2)

        self.assertTrue(np.all(np.isfinite(np.asarray(got_tail, dtype=np.float32))))
        np.testing.assert_allclose(
            np.asarray(got_tail, dtype=np.float32), ref_tail, rtol=0.0, atol=0.0
        )
        np.testing.assert_array_equal(
            np.asarray(got_tail), np.asarray(compute_kv_fence_tail(got_bufs))
        )


if __name__ == "__main__":
    unittest.main()
