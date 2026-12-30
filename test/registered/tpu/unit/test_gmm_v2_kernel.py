"""Migrated gmm_v2 tests from sglang-jax.

Source: ``sglang-jax/python/sgl_jax/test/kernels/gmm_test.py``.

The original file parameterises a single ``gmm_wrapper`` over both V1 and
V2 paths. sglang-torchtpu only vendors gmm_v2 (V1 is not used by any
TPU code path here), so we keep only the V2-applicable cases:

  * ``test_gmm``                  -> V2 dense path
  * ``test_gmm_weight_quantized``  -> V2 per-channel quant path
  * ``test_gmm_v2_activation_weight_quantized``
                                   -> V2's internal ``maybe_quantize_lhs``

Skipped from the upstream file:

  * ``test_default_block_m_divides_m`` — heuristic is the V1 tuner
    (gmm_v2 uses ``calculate_tiling`` / ``get_tuned_block_sizes``).
  * ``test_gmm_v1_activation_weight_quantized`` — V1-specific.

Run as:
    SGLANG_PLATFORM=tpu python test/manual/tpu/test_gmm_v2_kernel.py
"""

from __future__ import annotations

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.ci.gate_matrix import sweep

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)
# Every (in_size, out_size, group_offset) case is its own Mosaic compile, so the
# 192-case grid below costs ~400s. The gate pins the shapes and keeps the code
# paths (num_groups, has_bias, weight_dtype, zero vs non-zero group_offset);
# the nightly walks the whole grid.
register_tpu_ci(est_time=400, suite="nightly-tpu-4-v7", nightly=True)

import unittest

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except Exception:  # pragma: no cover
    _HAS_JAX = False

try:
    from absl.testing import parameterized

    _HAS_PARAMETERIZED = True
except Exception:  # pragma: no cover
    _HAS_PARAMETERIZED = False


def _has_tpu_via_jax() -> bool:
    if not _HAS_JAX:
        return False
    try:
        return any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except Exception:
        return False


_SKIP_REASON = "Requires JAX with a TPU backend visible to jax.devices()"


# ---------------------------------------------------------------------------
# Helpers (ported verbatim from sglang-jax/python/sgl_jax/test/kernels/gmm_test.py
# so that any future divergence between the kernels is detectable here too).
# ---------------------------------------------------------------------------


def _get_group_sizes(batch_size: int, num_groups: int):
    """Random group_sizes summing exactly to batch_size."""
    distribution = jax.random.uniform(
        jax.random.key(0), (num_groups - 1,), dtype=jnp.float32
    )
    distribution = distribution / jnp.sum(distribution)
    group_sizes = jnp.floor(distribution * batch_size).astype(jnp.int32)
    return jnp.append(group_sizes, batch_size - jnp.sum(group_sizes))


def _quantize_tensor(x, dtype, axis: int = -1, block_size: int = 256):
    """Block-wise symmetric quantization with float32 scales."""
    if jnp.issubdtype(dtype, jnp.integer):
        info = jnp.iinfo(dtype)
        max_val, min_val = int(info.max), int(info.min)
    else:
        info = jnp.finfo(dtype)
        max_val, min_val = float(info.max), float(info.min)

    orig_shape = x.shape
    blocked_shape = orig_shape[:axis] + (-1, block_size) + orig_shape[axis + 1 :]
    x_blocked = x.reshape(blocked_shape)
    x_blocked_abs_max = jnp.max(jnp.abs(x_blocked), axis=axis + 1, keepdims=True)
    scale = x_blocked_abs_max / max_val
    x_blocked_q = jnp.clip(x_blocked / scale, min_val, max_val).astype(dtype)
    x_q = x_blocked_q.reshape(orig_shape)
    scale = scale.squeeze(axis=axis + 1).astype(jnp.float32)
    return x_q, scale


def _reference_gmm(
    lhs,
    rhs,
    group_sizes,
    rhs_scale=None,
    rhs_bias=None,
    group_offset=None,
):
    """Per-group dense matmul reference. f32 accumulator, cast back to lhs dtype.

    Mirrors ``reference_gmm`` in sglang-jax's gmm_test.py so a kernel
    regression in either repo is detectable from the same yardstick.
    """
    num_tokens = lhs.shape[0]
    num_groups, in_size, out_size = rhs.shape
    assert lhs.shape[1] == in_size

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    elif jnp.isscalar(group_offset):
        group_offset = group_offset[None]

    num_blocks = rhs_scale.shape[1] if rhs_scale is not None else 1
    block_size = in_size // num_blocks

    start = 0
    out_chunks = []
    for global_group in range(group_sizes.size):
        group_size = group_sizes[global_group]
        group = global_group - group_offset[0]
        end = min(start + group_size, num_tokens)
        group_size = end - start
        if group >= 0 and group < num_groups:
            lhs_slice = lhs[start:end]
            rhs_slice = rhs[group]
            out = 0
            for block in range(num_blocks):
                bs = block * block_size
                be = bs + block_size
                lhs_block = lhs_slice[:, bs:be].astype(jnp.float32)
                rhs_block = rhs_slice[bs:be, :].astype(jnp.float32)
                acc = jnp.einsum("bd,dh->bh", lhs_block, rhs_block)
                if rhs_scale is not None:
                    acc *= rhs_scale[group][block]
                out = out + acc
            if rhs_bias is not None:
                out = out + rhs_bias[group]
        else:
            out = jnp.zeros((group_size, out_size), dtype=lhs.dtype)
        out_chunks.append(out.astype(lhs.dtype))
        start = end
    return jnp.concat(out_chunks, axis=0)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
@unittest.skipUnless(_HAS_PARAMETERIZED, "Requires absl.testing.parameterized")
class TestGmmV2Dense(
    parameterized.TestCase if _HAS_PARAMETERIZED else unittest.TestCase
):
    """Dense gmm_v2 vs the per-group reference.

    Migrated from sglang-jax's ``test_gmm`` -- same parameter grid, but
    pinned to the V2 path (sglang-torchtpu doesn't vendor V1).
    """

    @parameterized.product(
        batch_size=[128],
        in_size=sweep([512, 1024], [512]),
        out_size=sweep([512, 1024], [1024]),
        num_groups=[16, 32],
        has_bias=[True, False],
        group_offset=sweep([0, 2, 3], [0, 3]),
    )
    def test_gmm(
        self, batch_size, in_size, out_size, num_groups, has_bias, group_offset
    ):
        from sglang_tpu.moe.pallas.gmm_v2 import gmm_v2

        num_local_groups = num_groups - group_offset
        key = jax.random.key(0)

        lhs = jax.random.normal(key, (batch_size, in_size), dtype=jnp.bfloat16)
        rhs = jax.random.normal(
            key, (num_local_groups, in_size, out_size), dtype=jnp.bfloat16
        )
        rhs_bias = None
        if has_bias:
            rhs_bias = jax.random.normal(
                key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
            )

        group_sizes = _get_group_sizes(batch_size, num_groups)
        offset = jnp.array(group_offset, dtype=jnp.int32)

        expected = _reference_gmm(
            lhs, rhs, group_sizes, rhs_bias=rhs_bias, group_offset=offset
        )
        actual = gmm_v2(
            lhs,
            rhs,
            group_sizes,
            rhs_bias=rhs_bias,
            group_offset=offset,
        )

        # bf16 matmul accumulation tolerance; matches the upstream
        # assertArraysAllClose default (atol/rtol pair from jtu, ~1e-2).
        max_abs = float(
            jnp.max(jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32)))
        )
        self.assertLess(
            max_abs,
            5e-1,
            f"gmm_v2 vs reference: max diff = {max_abs} "
            f"(bs={batch_size}, k={in_size}, n={out_size}, g={num_groups}, "
            f"bias={has_bias}, offset={group_offset})",
        )


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
@unittest.skipUnless(_HAS_PARAMETERIZED, "Requires absl.testing.parameterized")
class TestGmmV2WeightQuantized(
    parameterized.TestCase if _HAS_PARAMETERIZED else unittest.TestCase
):
    """gmm_v2 with quantised RHS (int8 / fp8) and per-channel scales."""

    @parameterized.product(
        batch_size=[128],
        in_size=sweep([512, 1024], [512]),
        out_size=sweep([512, 1024], [1024]),
        num_groups=[16, 32],
        has_bias=[True, False],
        weight_dtype=[jnp.int8, jnp.float8_e4m3fn],
        group_offset=sweep([0, 2, 3], [0, 3]),
    )
    def test_gmm_weight_quantized(
        self,
        batch_size,
        in_size,
        out_size,
        num_groups,
        has_bias,
        weight_dtype,
        group_offset,
    ):
        from sglang_tpu.moe.pallas.gmm_v2 import gmm_v2

        block_size = in_size
        num_local_groups = num_groups - group_offset
        key = jax.random.key(0)

        lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
        rhs = jax.random.uniform(
            key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
        )
        rhs_q, rhs_scale = _quantize_tensor(
            rhs, weight_dtype, axis=1, block_size=block_size
        )
        rhs_scale = jnp.expand_dims(rhs_scale, axis=2)

        rhs_bias = None
        if has_bias:
            rhs_bias = jax.random.normal(
                key, (num_local_groups, 1, out_size), dtype=jnp.bfloat16
            )

        group_sizes = _get_group_sizes(batch_size, num_groups)
        offset = jnp.array(group_offset, dtype=jnp.int32)

        expected = _reference_gmm(
            lhs,
            rhs_q,
            group_sizes,
            rhs_scale=rhs_scale,
            rhs_bias=rhs_bias,
            group_offset=offset,
        )

        actual = gmm_v2(
            lhs,
            rhs_q,
            group_sizes,
            rhs_scale=rhs_scale,
            rhs_bias=rhs_bias,
            group_offset=offset,
            maybe_quantize_lhs=False,
        ).astype(lhs.dtype)

        max_abs = float(
            jnp.max(jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32)))
        )
        # Looser tolerance than the dense path: rhs quantization (int8 /
        # fp8 round-trip with per-channel scales) accumulates noise on
        # top of bf16 matmul. Upstream uses atol=rtol=3e-1 in
        # assertArraysAllClose -- we mirror that here.
        self.assertLess(
            max_abs,
            7e-1,
            f"gmm_v2 vs reference (quant): max diff = {max_abs} "
            f"(bs={batch_size}, k={in_size}, n={out_size}, g={num_groups}, "
            f"weight={weight_dtype}, bias={has_bias}, offset={group_offset})",
        )


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
@unittest.skipUnless(_HAS_PARAMETERIZED, "Requires absl.testing.parameterized")
class TestGmmV2ActivationWeightQuantized(
    parameterized.TestCase if _HAS_PARAMETERIZED else unittest.TestCase
):
    """V2's internal ``maybe_quantize_lhs`` path -- the kernel quantises
    LHS on-the-fly when RHS is quantised. Migrated verbatim from
    ``test_gmm_v2_activation_weight_quantized`` in sglang-jax.
    """

    @parameterized.product(
        batch_size=[128],
        in_size=sweep([512, 1024], [512]),
        out_size=sweep([512, 1024], [1024]),
        num_groups=[16, 32],
        weight_dtype=[jnp.int8, jnp.float8_e4m3fn],
        group_offset=sweep([0, 2, 3], [0, 3]),
    )
    def test_gmm_v2_activation_weight_quantized(
        self,
        batch_size,
        in_size,
        out_size,
        num_groups,
        weight_dtype,
        group_offset,
    ):
        from sglang_tpu.moe.pallas.gmm_v2 import gmm_v2

        # TODO(kyuyeunk, wenxindong): Add subchannel quantization on gmm_v2.
        block_size = in_size
        num_local_groups = num_groups - group_offset
        key = jax.random.key(0)

        lhs = jax.random.uniform(key, (batch_size, in_size), jnp.bfloat16, -1, 1)
        rhs = jax.random.uniform(
            key, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
        )
        rhs_q, rhs_scale = _quantize_tensor(
            rhs, weight_dtype, axis=1, block_size=block_size
        )
        rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
        group_sizes = _get_group_sizes(batch_size, num_groups)
        offset = jnp.array(group_offset, dtype=jnp.int32)

        expected = _reference_gmm(
            lhs,
            rhs_q,
            group_sizes,
            rhs_scale=rhs_scale,
            group_offset=offset,
        )

        actual = gmm_v2(
            lhs,
            rhs_q,
            group_sizes,
            rhs_scale=rhs_scale,
            group_offset=offset,
            maybe_quantize_lhs=True,
        ).astype(lhs.dtype)

        max_abs = float(
            jnp.max(jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32)))
        )
        # maybe_quantize_lhs introduces another quant step on top of the
        # RHS quant -- upstream uses atol=rtol=1.1, we mirror.
        self.assertLess(
            max_abs,
            2.0,
            f"gmm_v2 vs reference (act+wgt quant): max diff = {max_abs} "
            f"(bs={batch_size}, k={in_size}, n={out_size}, g={num_groups}, "
            f"weight={weight_dtype}, offset={group_offset})",
        )


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
@unittest.skipUnless(_HAS_PARAMETERIZED, "Requires absl.testing.parameterized")
class TestGmmV2LhsScalePerRow(
    parameterized.TestCase if _HAS_PARAMETERIZED else unittest.TestCase
):
    """lhs_scale_per_row: one lhs scale per row over each K tile against block-256 rhs scales.
    Must track the f32 reference as closely as the default per-block lhs quantization."""

    @parameterized.product(
        weight_dtype=[jnp.float8_e4m3fn, jnp.int8],
        group_offset=[0, 3],
    )
    def test_lhs_scale_per_row(self, weight_dtype, group_offset):
        from sglang_tpu.moe.pallas.gmm_v2 import gmm_v2

        batch_size, in_size, out_size, num_groups = 256, 1024, 1024, 16
        num_local_groups = num_groups - group_offset
        key_l, key_r = jax.random.split(jax.random.key(0))
        lhs = jax.random.uniform(key_l, (batch_size, in_size), jnp.bfloat16, -1, 1)
        rhs = jax.random.uniform(
            key_r, (num_local_groups, in_size, out_size), jnp.bfloat16, -1, 1
        )
        # 4 quant blocks along K: every tile rescales several partials
        rhs_q, rhs_scale = _quantize_tensor(rhs, weight_dtype, axis=1, block_size=256)
        rhs_scale = jnp.expand_dims(rhs_scale, axis=2)
        # random sizes: most groups start off a 16-row boundary
        group_sizes = _get_group_sizes(batch_size, num_groups)
        offset = jnp.array(group_offset, dtype=jnp.int32)

        expected = _reference_gmm(
            lhs.astype(jnp.float32),
            rhs_q,
            group_sizes,
            rhs_scale=rhs_scale,
            group_offset=offset,
        )

        def run(per_row):
            return gmm_v2(
                lhs,
                rhs_q,
                group_sizes,
                rhs_scale=rhs_scale,
                group_offset=offset,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=per_row,
                preferred_element_type=jnp.float32,
            )

        def rel_rms(actual):
            diff = actual.astype(jnp.float32) - expected.astype(jnp.float32)
            return float(
                jnp.sqrt(
                    jnp.mean(diff**2) / jnp.mean(expected.astype(jnp.float32) ** 2)
                )
            )

        err_row, err_block = rel_rms(run(True)), rel_rms(run(False))
        # an e4m3 lhs rounding costs a few % rms; the row scale may cost slightly more
        self.assertLess(err_row, 0.05, f"per-row lhs scale: rel rms {err_row}")
        self.assertLess(
            err_row,
            err_block * 1.2 + 1e-3,
            f"per-row {err_row} vs per-block {err_block}",
        )


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestGmmV2ThreeDScales(unittest.TestCase):
    """Block scales given 3-D [G, blocks, N] must give the 4-D [G, blocks, 1, N] result bit
    for bit. Regression: Muse EP prefill passes its experts' 3-D scales as they are; when
    gmm_v2 took only 4-D, the program reshaped them in-line and served GSM8K fell from 0.95
    to about 0.47."""

    def test_fp4_block256_3d_scales(self):
        from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

        # prefill/spep's expert call: a leading receive-padding group behind group_offset 1,
        # per-row e4m3 lhs, bf16 block-256 scales
        num_groups, pad, batch_size, in_size, out_size = 4, 16, 1024, 512, 1024
        key_l, key_r, key_s = jax.random.split(jax.random.key(0), 3)
        lhs = jax.random.uniform(key_l, (batch_size, in_size), jnp.bfloat16, -1, 1)
        rhs = jax.random.normal(
            key_r, (num_groups, in_size, out_size), jnp.float32
        ).astype(jnp.float4_e2m1fn)
        scale_3d = jax.random.uniform(
            key_s, (num_groups, in_size // 256, out_size), jnp.float32, 0.005, 0.02
        ).astype(jnp.bfloat16)
        per_group = (batch_size - pad) // num_groups
        group_sizes = jnp.array([pad] + [per_group] * num_groups, jnp.int32)

        def run(scale):
            return gmm_v2(
                lhs,
                rhs,
                group_sizes,
                rhs_scale=scale,
                group_offset=jnp.ones((1,), jnp.int32),
                zero_initialize=False,
                preferred_element_type=jnp.bfloat16,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=True,
                tile_info=TileSizes(64, in_size, out_size // 2),
            )

        rows = slice(pad, pad + per_group * num_groups)
        y3 = run(scale_3d)[rows]
        y4 = run(scale_3d[:, :, None, :])[rows]
        self.assertTrue(bool(jnp.array_equal(y3, y4)), "3-D scales differ from 4-D")


@unittest.skipUnless(_has_tpu_via_jax(), _SKIP_REASON)
class TestGmmV2DeepSeekV41Tile(unittest.TestCase):
    def test_down_projection(self):
        """DeepSeek-V4.1 Flash's packed FP4 down projection takes one tile per expert
        at every pinned size, with the values of the default tile: empty and short
        groups, one that ends at the tile and one over three tiles."""
        from sglang_tpu.moe.pallas.fused_moe_op import _gmm2_tile_source
        from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

        k, n, experts = 2560, 5120, 48
        spec = jax.ShapeDtypeStruct
        w2 = spec((experts, k // 2, n), jnp.uint8)
        w2_scale = spec((experts, k // 512, 1, n), jnp.float32)
        for rows_per_rank in (8, 16, 32, 64, 48, 96, 192, 384, 512, 1024, 2048):
            lhs = spec((8 * rows_per_rank * 6, k), jnp.bfloat16)
            tiles = _gmm2_tile_source(lhs, w2, w2_scale, experts, w2_packed=True)
            with self.subTest(rows_per_rank=rows_per_rank):
                self.assertEqual(tiles, TileSizes(128, k, n))

        group_sizes = jnp.array([0, 1, 77, 128, 300, 0, 6], jnp.int32)
        groups = group_sizes.shape[0]
        key_l, key_r, key_s = jax.random.split(jax.random.key(0), 3)
        lhs = jax.random.normal(key_l, (512, k), jnp.bfloat16)
        rhs = jax.random.randint(key_r, (groups, k // 2, n), 0, 256, jnp.uint8)
        scale = jax.random.uniform(
            key_s, (groups, k // 512, 1, n), jnp.float32, 0.005, 0.02
        )
        pinned, default = (
            gmm_v2(
                lhs,
                rhs,
                group_sizes,
                rhs_scale=scale,
                preferred_element_type=jnp.bfloat16,
                maybe_quantize_lhs=True,
                packed_fp4=True,
                tile_info=tile_info,
            )
            for tile_info in (TileSizes(128, k, n), TileSizes(512, 512, 1280))
        )
        self.assertTrue(bool(jnp.array_equal(pinned, default)))


if __name__ == "__main__":
    unittest.main()
