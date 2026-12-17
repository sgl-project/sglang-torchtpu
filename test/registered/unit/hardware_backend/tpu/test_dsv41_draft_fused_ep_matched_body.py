# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the matched draft MoE's expert body (fused_moe_v2's FP4_BQ,
kernel.expert_ffn_blockquant) against the default path's reference arithmetic
(draft_moe_matched_ref), stage by stage and bitwise:

- lhs codes and block scales (gmm_v2's quantizer) for both GEMMs;
- GEMM partial sums (BF16 dot cast, BF16 lhs x weight block scaling, k-tile
  grouping) and the BF16 activation;
- per-(row, expert) outputs at DeepSeek-V4.1 geometry (hidden 5120, padded
  intermediate 2560, logical 2304) for 40/80/120 rows, both k tilings, rows
  whose blocks differ by orders of magnitude, all-zero blocks and all-zero
  (padding) rows. The weight readers hand the body NaN where the padded gate/up
  columns and down rows sit, as the kernel's trimmed slabs leave stale VMEM
  there; the reference reads zeros. So the body never contracts them, and a
  zero-row expert (never visited by the kernel) is not a body case.

Runs the jnp body directly on CPU (no Pallas): the readers are the kernel's
call contract, w(b, n_start, n_end[, block_rows]) -> fp8 [rows, n_end - n_start].

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import sys
import types
import unittest

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"
    # The body runs as a Pallas (Mosaic) kernel on the TPU, whose BF16 converts
    # are explicit; jitted on CPU XLA it must not get excess precision either.
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_allow_excess_precision=false"
    ).strip()

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)


def _stub_torch_tpu():
    """The kernel package imports torch_tpu's jax_op at module level; nothing
    here calls it."""
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from sglang_tpu.models.deepseek_v41 import draft_moe_matched_ref as ref  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2 import kernel as k  # noqa: E402

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
H, IP, LOGICAL, QB = 5120, 2560, 2304, 512


def _fp4_values(rng, shape):
    return E2M1[rng.integers(0, 8, shape)] * rng.choice([-1.0, 1.0], shape)


def _expert(rng, hidden=H, ip=IP, logical=LOGICAL):
    """K512 operands with the gmm layout's zero padding: w1 [hidden, 2 ip] (gate |
    up, each padded logical -> ip), w2 [ip, hidden] (rows past logical zero)."""
    w1 = _fp4_values(rng, (hidden, 2 * ip))
    w1[:, logical:ip] = 0
    w1[:, ip + logical :] = 0
    w2 = _fp4_values(rng, (ip, hidden))
    w2[logical:] = 0
    s1 = rng.uniform(0.002, 0.02, (hidden // QB, 2 * ip)).astype(np.float32)
    s2 = rng.uniform(0.002, 0.02, (ip // QB, hidden)).astype(np.float32)
    s1[:, logical:ip] = 0
    s1[:, ip + logical :] = 0
    return w1, s1, w2, s2


def _nan_padded(w1, w2, logical, ip):
    """The weights as the kernel's trimmed slab copies leave them in VMEM: the
    padded gate/up columns and down rows hold whatever was there (NaN here)."""
    w1n = w1.copy()
    w1n[:, logical:ip] = np.nan
    w1n[:, ip + logical :] = np.nan
    w2n = w2.copy()
    w2n[logical:] = np.nan
    return w1n, w2n


def _rows(rng, m, hidden=H):
    """Rows with very different block magnitudes, all-zero blocks and an
    all-zero (padding) row."""
    x = rng.normal(0, 1, (m, hidden)).astype(np.float32)
    nb = hidden // QB
    x *= (10.0 ** rng.integers(-3, 3, (m, nb))).repeat(QB, axis=1)
    x[0, :QB] = 0  # a zero block
    x[1, 3 * QB : 4 * QB] = 0
    x[2, :] *= 1e-4
    x[-1] = 0  # a padding row
    return jnp.asarray(x, jnp.bfloat16)


def _assert_bitwise(got, want):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_array_equal(got, want)  # +0 == -0, NaN == NaN


class TestStages(unittest.TestCase):
    def test_lhs_codes_and_block_scales(self):
        rng = np.random.default_rng(0)
        x = _rows(rng, 24)
        q, scales = k.quant_lhs_blocks(x, QB)
        rq, rs = ref.quant_blocks(x)
        self.assertEqual(q.dtype, k.FP8)
        _assert_bitwise(q, rq)
        got = jnp.concatenate(scales, axis=-1)
        self.assertEqual(got.dtype, jnp.bfloat16)
        _assert_bitwise(got, rs)

    def test_activation_rounding(self):
        rng = np.random.default_rng(1)
        g = jnp.asarray(rng.normal(0, 8, (16, 256)), jnp.bfloat16)
        u = jnp.asarray(rng.normal(0, 8, (16, 256)), jnp.bfloat16)
        got = k.clamped_swiglu_bf16(g, u, k.BQ_SWIGLU_LIMIT)
        self.assertEqual(got.dtype, jnp.bfloat16)
        _assert_bitwise(got, ref.clamped_swiglu(g, u))

    def test_gemm_partials_and_tile_grouping(self):
        """bq_contract at every k tiling equals block_gemm bitwise (BF16 block
        partials, BF16 scaling, tile grouping), and the tilings differ."""
        rng = np.random.default_rng(2)
        hidden, n = 2048, 512
        x = _rows(rng, 16, hidden)
        wq = jnp.asarray(_fp4_values(rng, (hidden, n)), k.FP8)
        ws = jnp.asarray(rng.uniform(0.002, 0.02, (hidden // QB, n)), jnp.float32)
        q, scales = k.quant_lhs_blocks(x, QB)
        rq, rs = ref.quant_blocks(x)

        def block(b, n0, n1):
            return wq[b * QB : (b + 1) * QB, n0:n1]

        outs = {}
        for tile_k in (512, 1024, 2048):
            got = k.bq_contract(q, scales, block, ws, qb=QB, tile_k=tile_k, n_out=n)
            want = ref.block_gemm(rq, rs, wq, ws, tile_k=tile_k)
            self.assertEqual(got.dtype, jnp.bfloat16)
            _assert_bitwise(got, want)
            outs[tile_k] = np.asarray(want, np.float32)
        # One tile (2048) and one block per tile (512) are both a sequential
        # sum; 1024 groups (b0 + b1) + (b2 + b3).
        self.assertTrue(np.array_equal(outs[512], outs[2048]))
        self.assertFalse(np.array_equal(outs[512], outs[1024]))


class TestExpertOutputs(unittest.TestCase):
    def _check(self, m, tiles, seed, logical=LOGICAL):
        rng = np.random.default_rng(seed)
        w1, s1, w2, s2 = _expert(rng, logical=logical)
        x = _rows(rng, m)
        w1n, w2n = _nan_padded(w1, w2, logical, IP)

        @jax.jit
        def body(x, w1q, w2q, s1, s2):
            def w1_block(b, n0, n1):
                return w1q[b * QB : (b + 1) * QB, n0:n1]

            def w2_block(b, n0, n1, *, block_rows=None):
                return w2q[b * QB : b * QB + (block_rows or QB), n0:n1]

            return k.expert_ffn_blockquant(
                x,
                w1_block,
                w2_block,
                s1,
                s2,
                qb=QB,
                tile_k1=tiles[0],
                tile_k2=tiles[1],
                act_limit=k.BQ_SWIGLU_LIMIT,
                logical_intermediate_size=logical,
            )

        @jax.jit
        def reference(x, w1q, w2q, s1, s2):
            return ref.expert_ffn(
                x,
                w1q,
                s1,
                w2q,
                s2,
                inter_padded=IP,
                tile_k1=tiles[0],
                tile_k2=tiles[1],
            )

        got, row_scale = body(
            x,
            jnp.asarray(w1n, k.FP8),
            jnp.asarray(w2n, k.FP8),
            jnp.asarray(s1),
            jnp.asarray(s2),
        )
        self.assertIsNone(row_scale)
        self.assertEqual(got.dtype, jnp.bfloat16)
        want = reference(
            x,
            jnp.asarray(w1, ref.FP8),
            jnp.asarray(w2, ref.FP8),
            jnp.asarray(s1),
            jnp.asarray(s2),
        )
        _assert_bitwise(got, want)
        self.assertTrue(np.all(np.asarray(got[-1], np.float32) == 0))  # padding row
        self.assertTrue(np.isfinite(np.asarray(got, np.float32)).all())

    def test_40_rows_serving_tiles(self):
        self._check(40, (5120, 512), seed=10)

    def test_80_rows_grouped_tiles(self):
        self._check(80, (2560, 2560), seed=11)

    def test_120_rows(self):
        self._check(120, (1024, 512), seed=12)

    def test_odd_row_count(self):
        self._check(8, (5120, 2560), seed=13)


if __name__ == "__main__":
    unittest.main()
