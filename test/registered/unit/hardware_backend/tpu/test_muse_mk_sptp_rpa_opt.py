# SPDX-License-Identifier: Apache-2.0
"""Host-only unit tests for SPTP batched-RPA prefill optimizations."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.attention.pallas.batched_rpa import (
    configs,
    kernel,
    schedule,
    transposed,
    transposed_streams,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_FAKE_TPU7X = SimpleNamespace(
    num_lanes=128,
    num_sublanes=8,
    mxu_column_size=256,
    vmem_capacity_bytes=64 * 2**20,
    smem_capacity_bytes=1024 * 1024,
)


def _muse_cfgs(
    *,
    sliding_window: int | None = None,
    blocks: tuple[int, int] | None = None,
    out_head_norm_eps: float | None = 1e-5,
    streams_fused: bool = False,
) -> configs.RpaConfigs:
    with patch.object(pltpu, "get_tpu_info", return_value=_FAKE_TPU7X):
        return rpa.rpa_configs(
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            total_q_tokens=8192,
            num_seqs=16,
            num_page_indices=8192,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
            page_size=256,
            sm_scale=0.125,
            sliding_window=sliding_window,
            vmem_limit_bytes=64 * 2**20,
            blocks=blocks,
            out_head_norm_eps=out_head_norm_eps,
            streams_fused=streams_fused,
        )


@pytest.mark.parametrize(
    ("sliding_window", "explicit_blocks", "env_overrides", "expected"),
    [
        (None, None, {}, (1024, 2048)),
        (2048, None, {}, (512, 1024)),
        (None, (512, 1024), {}, (512, 1024)),
        (
            None,
            None,
            {"SGLANG_TPU_RPA_PREFILL_BLOCKS": "512:1024"},
            (512, 1024),
        ),
        (
            2048,
            None,
            {"SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS": "512:512"},
            (512, 512),
        ),
    ],
)
def test_resolve_blocks_defaults_and_env_overrides(
    sliding_window, explicit_blocks, env_overrides, expected
):
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "SGLANG_TPU_RPA_PREFILL_BLOCKS",
            "SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS",
        )
    }
    clean_env.update(env_overrides)
    with patch.dict(os.environ, clean_env, clear=True):
        assert rpa._resolve_blocks(sliding_window, explicit_blocks) == expected


@pytest.mark.parametrize(
    ("sliding_window", "expected_bq", "expected_bkv", "expected_max_rows"),
    [
        (None, 1024, 2048, 768),
        (2048, 512, 1024, 256),
    ],
)
def test_rpa_configs_defaults_and_partial_q_cap(
    sliding_window, expected_bq, expected_bkv, expected_max_rows
):
    clean_env = {
        k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_RPA_")
    }
    with patch.dict(os.environ, clean_env, clear=True):
        cfgs = _muse_cfgs(sliding_window=sliding_window)
    assert cfgs.bq_sz == expected_bq
    assert cfgs.bkv_sz == expected_bkv
    assert cfgs.serve.skip_pad_q is True
    assert cfgs.serve.skip_pad_q_group == 64
    assert cfgs.serve.transposed_streams_fused is False
    assert cfgs.serve.out_head_norm_eps == 1e-5
    assert transposed.skip_pad_q_max_rows(cfgs) == expected_max_rows
    assert schedule.use_swa_page_phase(cfgs) == (sliding_window is not None)


@pytest.mark.parametrize(
    ("q_rows", "partial_q", "expected_main", "expected_tail"),
    [
        (1, True, 0, 1),
        (64, True, 0, 1),
        (65, True, 0, 2),
        (256, True, 1, 0),
        (320, True, 1, 1),
        (512, True, 2, 0),
        (768, True, 3, 0),
        (1024, True, 4, 0),
        (64, False, 4, 0),
        (512, False, 4, 0),
    ],
)
def test_partial_q_io_blocks_partition(q_rows, partial_q, expected_main, expected_tail):
    n_main, n_tail = transposed._partial_q_io_blocks(
        jnp.int32(q_rows),
        jnp.bool_(partial_q),
        bq_sz=1024,
        main_tokens=256,
        tail_tokens=64,
    )
    assert int(n_main) == expected_main
    assert int(n_tail) == expected_tail
    live_tokens = int(n_main) * 256 + int(n_tail) * 64
    if partial_q:
        expected_live = min(1024, ((q_rows + 63) // 64) * 64)
        assert live_tokens == expected_live
    else:
        assert live_tokens == 1024


@pytest.mark.parametrize("base_lo", [-768, -512, -448, -256, -193, -192, -64, 0, 64])
@pytest.mark.parametrize("sub_tokens", [64, 128])
def test_grouped_masked_prefix_dead_bounds_exact(base_lo, sub_tokens):
    kc_m, n_kc = 256, 4
    dead_after_1, dead_after_2 = transposed._grouped_masked_prefix_dead_bounds(
        base_lo, sub_tokens, kc_m, n_kc
    )
    q_rel = np.arange(sub_tokens)[:, None]
    k_rel = np.arange(n_kc * kc_m)[None, :]
    # Causal condition: q_rel - k_rel >= base_lo
    causal = (q_rel - k_rel) >= base_lo
    assert bool(dead_after_1) == (not np.any(causal[:, kc_m:]))
    assert bool(dead_after_2) == (not np.any(causal[:, 2 * kc_m :]))


@pytest.mark.parametrize("lo_base", [-2304, -2048, -256, -1, 0, 63, 64, 127, 128, 256])
@pytest.mark.parametrize("window", [None, 2048])
def test_masked_subchunk_live_exact(lo_base, window):
    sub_tokens, kc_m = 128, 256
    live = bool(
        transposed._masked_subchunk_live(jnp.int32(lo_base), sub_tokens, kc_m, window)
    )
    q_rel = np.arange(sub_tokens)[:, None]
    k_rel = np.arange(kc_m)[None, :]
    # Unmasked iff q_rel - k_rel >= lo_base (and < lo_base + window when windowed).
    valid = (q_rel - k_rel) >= lo_base
    if window is not None:
        valid = valid & ((q_rel - k_rel) < (lo_base + window))
    assert live == bool(np.any(valid))


@pytest.mark.parametrize(
    ("bkv", "expected_kc"),
    [(512, 512), (1024, 1024), (1536, 1536), (2048, 2048), (4096, 2048)],
)
def test_key_chunk_size(bkv, expected_kc):
    kc = transposed._key_chunk_size(bkv)
    assert kc == expected_kc
    assert bkv % kc == 0
    assert kc <= transposed._NO_MAX_KEY_CHUNK_CAP


def test_exp2_valu_quad_bf16_ref_exhaustive_accuracy():
    """Every finite BF16 value in [-62, 63] stays within 1 BF16 ULP of exact 2^x."""
    all_u16 = jnp.arange(0, 65536, dtype=jnp.uint16)
    all_bf16 = jax.lax.bitcast_convert_type(all_u16, jnp.bfloat16)
    xs_f32 = all_bf16.astype(jnp.float32)
    mask = jnp.isfinite(xs_f32) & (xs_f32 >= -62.0) & (xs_f32 <= 63.0)
    xs = all_bf16[mask]
    got = transposed_streams.exp2_valu_quad_bf16_ref(xs)
    ref = jnp.exp2(xs.astype(jnp.float32)).astype(jnp.bfloat16)
    got_u16 = jax.lax.bitcast_convert_type(got, jnp.uint16).astype(jnp.int32)
    ref_u16 = jax.lax.bitcast_convert_type(ref, jnp.uint16).astype(jnp.int32)
    max_ulp = int(jnp.max(jnp.abs(got_u16 - ref_u16)))
    assert max_ulp <= 1, f"Expected <= 1 BF16 ULP, got {max_ulp}"


@pytest.mark.parametrize(
    ("val", "expected_clamped"),
    [(-1e30, -62.0), (-100.0, -62.0), (-62.0, -62.0), (63.0, 63.0), (100.0, 63.0)],
)
def test_exp2_valu_quad_bf16_ref_extreme_clamping(val, expected_clamped):
    got = transposed_streams.exp2_valu_quad_bf16_ref(
        jnp.asarray([val], dtype=jnp.bfloat16)
    )
    ref = transposed_streams.exp2_valu_quad_bf16_ref(
        jnp.asarray([expected_clamped], dtype=jnp.bfloat16)
    )
    assert bool(jnp.all(jnp.isfinite(got)))
    assert bool(jnp.array_equal(got, ref))


def test_valu_exp2_unmasked_offload_is_opt_in():
    """The VALU exp2 offload is not bit-exact vs EUP exp2: off unless the env opts in,
    and opting in changes the kernel metadata (so compiled kernels never collide)."""
    env = {
        k: v for k, v in os.environ.items() if k != "SGLANG_TPU_RPA_VALU_EXP2_UNMASKED"
    }
    with patch.dict(os.environ, env, clear=True):
        off = _muse_cfgs()
    assert off.serve.transposed_valu_exp2_unmasked is False
    assert "serve.transposed_valu_exp2_unmasked" not in kernel.get_kernel_metadata(off)
    with patch.dict(
        os.environ, {**env, "SGLANG_TPU_RPA_VALU_EXP2_UNMASKED": "1"}, clear=True
    ):
        on = _muse_cfgs()
    assert on.serve.transposed_valu_exp2_unmasked is True
    assert kernel.get_kernel_metadata(on)["serve.transposed_valu_exp2_unmasked"] == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
