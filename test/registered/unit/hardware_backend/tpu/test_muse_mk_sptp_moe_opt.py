# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for SPTP fused-RS MoE prefill optimizations."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.fused_rs_pair import (
    gmm_fused_rs_nodedup as frs,
)

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_FAKE_TPU7X = SimpleNamespace(
    num_lanes=128,
    num_sublanes=8,
    mxu_column_size=256,
    vmem_capacity_bytes=64 * 2**20,
    smem_capacity_bytes=1024 * 1024,
    get_sublane_tiling=lambda dt: 16 if jnp.dtype(dt) == jnp.bfloat16 else 8,
)


@pytest.mark.parametrize(
    (
        "size_m",
        "w_dtype",
        "qblock",
        "lhs_is_fp8",
        "device_kind",
        "expected_tile_m",
    ),
    [
        # Muse Spark FP8 block-2048 TP8 experts: tile_m=256 only when prequant FP8 LHS is on TPU7x at >= 4096 rows.
        (262144, jnp.float8_e4m3fn, 2048, True, "TPU7x", 256),
        (524288, jnp.float8_e4m3fn, 2048, True, "TPU7x", 256),
        (262144, jnp.float8_e4m3fn, 2048, False, "TPU7x", 64),
        (524288, jnp.float8_e4m3fn, 2048, False, "TPU7x", 64),
        (131072, jnp.float8_e4m3fn, 2048, True, "TPU7x", 64),
        (524288, jnp.float8_e4m3fn, 2048, True, "TPU v6 lite", 64),
        # Muse Spark FP4 block-256 TP8 experts: tile_m=384 only with prequant FP8 LHS on TPU7x at >= 8192 rows.
        (524288, jnp.float4_e2m1fn, 256, True, "TPU7x", 384),
        (524288, jnp.float4_e2m1fn, 256, False, "TPU7x", 64),
        (262144, jnp.float4_e2m1fn, 256, True, "TPU7x", 64),
        (524288, jnp.float4_e2m1fn, 256, True, "TPU v6 lite", 64),
        # Existing FP4 block-256 2048-token override remains intact.
        (131072, jnp.float4_e2m1fn, 256, False, "TPU7x", 128),
        (131072, jnp.float4_e2m1fn, 256, True, "TPU7x", 128),
    ],
)
def test_select_block_sizes_fp8_prequant_override(
    size_m, w_dtype, qblock, lhs_is_fp8, device_kind, expected_tile_m
):
    base = frs.FusedRsBlockSizes(
        tile_m=64,
        tile_k1=4096,
        tile_n1=512,
        tile_k2=512,
        tile_n2=4096,
        num_w1_bufs=2,
        num_w2_bufs=2,
        padded_k1=4096,
        aligned_n1=1024,
        padded_k2=512,
        aligned_n2=4096,
    )
    with (
        patch.object(frs, "_select_fused_rs_block_sizes", return_value=base),
        patch.object(frs, "_device_kind", return_value=device_kind),
    ):
        got = frs.select_block_sizes(
            size_m=size_m,
            size_k1=4096,
            size_n1=1024,
            size_k2=512,
            size_n2=4096,
            size_group=256,
            size_lhs_group=256,
            ep_size=8,
            out_dtype=jnp.bfloat16,
            w1_dtype=w_dtype,
            w2_dtype=w_dtype,
            is_quantized=True,
            quant_block_size=qblock,
            act_fn="silu",
            lhs_is_fp8=lhs_is_fp8,
        )
    assert got.tile_m == expected_tile_m


@pytest.mark.parametrize(
    ("hidden_dtype", "scale_shape", "err_pattern"),
    [
        (jnp.bfloat16, (512,), "hidden_row_scales requires float8_e4m3fn"),
        (jnp.float8_e4m3fn, (256,), "hidden_row_scales must have shape"),
    ],
)
def test_gmm_v2_fused_rs_hidden_row_scales_validation(
    hidden_dtype, scale_shape, err_pattern
):
    with (
        patch.object(pltpu, "get_tpu_info", return_value=_FAKE_TPU7X),
        pytest.raises(ValueError, match=err_pattern),
    ):
        frs.gmm_v2_fused_rs(
            hidden_states=jnp.zeros((512, 32, 128), dtype=hidden_dtype),
            w1=jnp.zeros((8, 4096, 1024), dtype=jnp.float8_e4m3fn),
            w2=jnp.zeros((8, 512, 4096), dtype=jnp.float8_e4m3fn),
            group_sizes=jnp.zeros((8,), dtype=jnp.int32),
            lhs_indices=jnp.zeros((512,), dtype=jnp.int32),
            output_indices=jnp.zeros((512,), dtype=jnp.int32),
            output_size=512,
            topk_indices=jnp.zeros((512,), dtype=jnp.int32),
            ep_size=8,
            ep_axis_name="model",
            max_num_gm=jnp.array(16, dtype=jnp.int32),
            top_k=8,
            hidden_row_scales=jnp.ones(scale_shape, dtype=jnp.float32),
        )


@pytest.mark.parametrize(
    "scales",
    [
        [0.0, 0.0],
        [0.05, 0.12, 0.0, 0.08],
        [-0.5, 0.01, 2.5, -1.2],
        [1e-4, 1e-2, 1.0, 10.0],
    ],
)
def test_folded_fp4_to_fp8_no_overflow_and_exact_bound(scales):
    """Folded FP4-to-FP8 scale formula never exceeds e4m3fn max (448.0) or produces NaN."""
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    e4m3_safe_target = 440.0
    e4m3_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_fp4 = jnp.array(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ],
        dtype=jnp.bfloat16,
    )
    s_arr = jnp.array(scales, dtype=jnp.float32)
    s_amax = jnp.max(jnp.abs(s_arr))
    rhs_online_scale = s_amax * (fp4_max / e4m3_safe_target)
    safe_amax = jnp.where(s_amax == 0, 1.0, s_amax)
    inv_col = jnp.where(s_amax == 0, 0.0, (e4m3_safe_target / fp4_max) / safe_amax)

    for s_b in s_arr:
        scaled = w_fp4 * (s_b * inv_col).astype(jnp.bfloat16)
        assert bool(jnp.all(jnp.isfinite(scaled)))
        assert float(jnp.max(jnp.abs(scaled))) <= e4m3_max
        q8 = scaled.astype(jnp.float8_e4m3fn)
        assert bool(jnp.all(jnp.isfinite(q8.astype(jnp.float32))))
        recon = q8.astype(jnp.float32) * rhs_online_scale
        exact = w_fp4.astype(jnp.float32) * s_b
        if float(jnp.abs(s_b)) > 0 and float(s_amax) / float(jnp.abs(s_b)) <= 10.0:
            np.testing.assert_allclose(
                np.asarray(recon), np.asarray(exact), rtol=0.08, atol=1e-4
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
