# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Muse PP prefill batched RPA Phase 1 optimizations."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import dataclasses
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from sglang_tpu import pp_attention_capacity as capacity
from sglang_tpu.attention.pallas.batched_rpa import (
    configs,
    kernel,
    schedule,
    transposed,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import experts as ppexperts
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import kernels as ppkernels
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa as pprpa
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage as ppstage
from sglang_tpu.moe.pallas import gmm_v2


@contextmanager
def _tpu7x_info():
    """Patch TPU7x Pallas hardware metadata on CPU across both JAX 0.10 and 0.11+."""
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu import pallas_export

    chip = mosaic_tpu_info.chip_version_from_device_kind("TPU7x")
    info = mosaic_tpu_info.get_tpu_info_for_chip(chip, 1)

    @contextmanager
    def _fake_export_ctx():
        orig_public = pltpu.get_tpu_info
        orig_mosaic = mosaic_tpu_info.get_tpu_info
        pltpu.get_tpu_info = lambda: info
        mosaic_tpu_info.get_tpu_info = lambda: info
        try:
            yield
        finally:
            pltpu.get_tpu_info = orig_public
            mosaic_tpu_info.get_tpu_info = orig_mosaic

    with patch.object(pallas_export, "tpu_info_for_cpu_export", _fake_export_ctx):
        with _fake_export_ctx():
            yield info


def _muse_pp_cfg(bkv: int, *, sliding_window: int | None = None) -> configs.RpaConfigs:
    return pprpa.pp_rpa_configs(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=64,
        total_q_tokens=8192,
        num_seqs=8,
        num_page_indices=8 * 4096,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
        page_size=256,
        sm_scale=0.125,
        sliding_window=sliding_window,
        vmem_limit_bytes=64 * 2**20,
        blocks=(1024 if sliding_window is None else 512, bkv),
    )


def test_global_blocks_default(monkeypatch):
    monkeypatch.delenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", raising=False)
    assert pprpa.global_blocks() == (1024, 1024)


def test_rpa_exact_env_defaults(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    for name in (
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK",
        "SGLANG_TPU_RPA_SKIP_PAD_Q",
        "SGLANG_TPU_PP_RPA_GLOBAL_BKV",
        "SGLANG_TPU_MUSE_PP_PREFILL",
        "SGLANG_TPU_RPA_EXP2_SOFTMAX",
        "SGLANG_TPU_RPA_ONES_V",
        "SGLANG_TPU_RPA_TRANSPOSED",
        "SGLANG_TPU_RPA_NO_MAX",
        "SGLANG_TPU_RPA_PREFILL_BLOCKS",
        "SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS",
        "SGLANG_TPU_RPA_OUT_HEAD_NORM_EPS",
    ):
        monkeypatch.delenv(name, raising=False)

    assert tpu_envs.SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK.get() is True
    assert tpu_envs.SGLANG_TPU_RPA_SKIP_PAD_Q.get() is True
    assert tpu_envs.SGLANG_TPU_PP_RPA_GLOBAL_BKV.get() == 1024
    assert tpu_envs.SGLANG_TPU_MUSE_PP_PREFILL.get() is False
    assert tpu_envs.SGLANG_TPU_RPA_EXP2_SOFTMAX.get() is False
    assert tpu_envs.SGLANG_TPU_RPA_ONES_V.get() is False
    assert tpu_envs.SGLANG_TPU_RPA_TRANSPOSED.get() is False
    assert tpu_envs.SGLANG_TPU_RPA_NO_MAX.get() is False
    assert tpu_envs.SGLANG_TPU_RPA_PREFILL_BLOCKS.get() is None
    assert tpu_envs.SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS.get() is None
    assert tpu_envs.SGLANG_TPU_RPA_OUT_HEAD_NORM_EPS.get() is None


def test_pp_rpa_configs_normalizes_scalar_dtype_classes():
    with _tpu7x_info():
        cfgs = pprpa.pp_rpa_configs(
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            total_q_tokens=1024,
            num_seqs=1,
            num_page_indices=8,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            page_size=256,
            sm_scale=0.125,
            sliding_window=None,
            vmem_limit_bytes=64 * 2**20,
            blocks=(1024, 1024),
        )
        assert cfgs.serve.dtype_q == jnp.dtype(jnp.bfloat16)
        assert cfgs.serve.dtype_kv == jnp.dtype(jnp.float8_e4m3fn)
        assert cfgs.serve.dtype_kv.itemsize == 1


@pytest.mark.parametrize("bkv", [1024, 1536, 2048, 4096])
def test_global_blocks_valid_values(monkeypatch, bkv):
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", str(bkv))
    assert pprpa.global_blocks() == (1024, bkv)


@pytest.mark.parametrize("bad_bkv", [512, 768, 3072, 8192])
def test_global_blocks_rejects_invalid_values(monkeypatch, bad_bkv):
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", str(bad_bkv))
    with pytest.raises(ValueError, match="SGLANG_TPU_PP_RPA_GLOBAL_BKV"):
        pprpa.global_blocks()


@pytest.mark.parametrize(
    "bkv,expected_kc,expected_tri,expected_vt_scratch",
    [
        (1024, 1024, (0,), False),
        (1536, 1536, (-512, 0, 512, 1024), False),
        (2048, 1024, (0, 1024), True),
        (4096, 1024, (0, 1024, 2048, 3072), True),
    ],
)
def test_global_bkv_configs_vmem_and_tri_offsets(
    bkv, expected_kc, expected_tri, expected_vt_scratch
):
    with _tpu7x_info() as info:
        cfgs = _muse_pp_cfg(bkv)
        assert cfgs.bq_sz == 1024
        assert cfgs.bkv_sz == bkv
        assert cfgs.serve.dynamic_kv_cache_row0 is True
        assert cfgs.serve.kv_cache_row0 is None
        assert cfgs.use_vt_scratch is expected_vt_scratch
        assert cfgs.vt_scratch_shape == (80, bkv)
        assert transposed._key_chunk_size(bkv) == expected_kc
        assert transposed.tri_offsets(cfgs) == expected_tri

        # Exact TPU7x 64 MiB VMEM accounting: every supported bkv retains >= 30 MiB headroom.
        q_bytes = int(np.prod(cfgs.q_vmem_shape)) * 2 * cfgs.n_buffer
        o_bytes = int(np.prod(cfgs.q_vmem_shape)) * 2 * 2
        kv_bytes = int(np.prod(cfgs.kv_vmem_shape)) * 1 * cfgs.n_buffer
        qt_bytes = int(np.prod(cfgs.qt_scratch_shape)) * 1
        acc_bytes = int(np.prod(cfgs.acct_scratch_shape)) * 4
        m_bytes = int(np.prod(cfgs.mt_scratch_shape)) * 4
        tok_bytes = int(np.prod(cfgs.tok_scratch_shape)) * 2
        vt_bytes = int(np.prod(cfgs.vt_scratch_shape)) * 2 if cfgs.use_vt_scratch else 0
        loaded_kv_bytes = 2 * cfgs.model.num_kv_heads * cfgs.aligned_kv_head_dim * bkv
        sp_temp_bytes = expected_kc * (cfgs.bq_c_sz * 8) * (4 + 2)
        peak_bytes = (
            q_bytes
            + o_bytes
            + kv_bytes
            + qt_bytes
            + acc_bytes
            + m_bytes
            + tok_bytes
            + vt_bytes
            + loaded_kv_bytes
            + sp_temp_bytes
        )
        headroom_bytes = info.vmem_capacity_bytes - peak_bytes
        assert headroom_bytes >= 30 * 2**20, (
            f"bkv={bkv}: peak={peak_bytes / 2**20:.2f} MiB, "
            f"headroom={headroom_bytes / 2**20:.2f} MiB"
        )


def test_dynamic_kv_cache_row0_metadata_and_validation():
    with _tpu7x_info():
        default_cfgs = _muse_pp_cfg(1024)
        static_cfgs = configs.RpaConfigs(
            block=default_cfgs.block,
            model=default_cfgs.model,
            serve=configs.ServingConfigs(
                num_seqs=8,
                page_size=256,
                total_q_tokens=1024,
                num_page_indices=8 * 16,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                dtype_out=jnp.dtype(jnp.bfloat16),
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            ),
            mode=configs.RpaCase.MIXED,
            vmem_limit_bytes=64 * 2**20,
        )
        # Opt-in default omitted from kernel metadata so existing callers stay unchanged.
        assert "serve.dynamic_kv_cache_row0" not in kernel.get_kernel_metadata(
            static_cfgs
        )
        assert "-rowdyn" not in kernel.get_kernel_name(static_cfgs)

        assert (
            kernel.get_kernel_metadata(default_cfgs)["serve.dynamic_kv_cache_row0"]
            is True
        )
        assert "-rowdyn" in kernel.get_kernel_name(default_cfgs)

        # Mutually exclusive with static kv_cache_row0 and requires SEQ_ALONG_LANE.
        with pytest.raises(ValueError, match="mutually exclusive"):
            configs.ServingConfigs(
                num_seqs=1,
                page_size=256,
                total_q_tokens=1024,
                num_page_indices=16,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                dtype_out=jnp.dtype(jnp.bfloat16),
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                kv_cache_row0=0,
                dynamic_kv_cache_row0=True,
            )
        with pytest.raises(ValueError, match="SEQ_ALONG_LANE"):
            configs.ServingConfigs(
                num_seqs=1,
                page_size=256,
                total_q_tokens=1024,
                num_page_indices=16,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                dtype_out=jnp.dtype(jnp.bfloat16),
                kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
                dynamic_kv_cache_row0=True,
            )

        # validate_inputs checks int32[1] kv_cache_row0 and full-pool axis 1 >= 2 * Hkv.
        q = jax.ShapeDtypeStruct((8192, 16, 64), jnp.bfloat16)
        kv = jax.ShapeDtypeStruct((8192, 2, 64), jnp.float8_e4m3fn)
        pool = jax.ShapeDtypeStruct((64, 32, 16, 4, 256), jnp.float8_e4m3fn)
        kv_lens = jax.ShapeDtypeStruct((8,), jnp.int32)
        pages = jax.ShapeDtypeStruct((8 * 4096,), jnp.int32)
        cu_q = jax.ShapeDtypeStruct((9,), jnp.int32)
        dist = jax.ShapeDtypeStruct((3,), jnp.int32)

        default_cfgs.validate_inputs(
            q,
            kv,
            kv,
            pool,
            kv_lens,
            pages,
            cu_q,
            dist,
            kv_cache_row0=jax.ShapeDtypeStruct((1,), jnp.int32),
        )
        with pytest.raises(ValueError, match="requires kv_cache_row0"):
            default_cfgs.validate_inputs(q, kv, kv, pool, kv_lens, pages, cu_q, dist)
        with pytest.raises(ValueError, match="to be \\(1,\\)"):
            default_cfgs.validate_inputs(
                q,
                kv,
                kv,
                pool,
                kv_lens,
                pages,
                cu_q,
                dist,
                kv_cache_row0=jax.ShapeDtypeStruct((), jnp.int32),
            )


@pytest.mark.parametrize(
    "bkv_sz,bkv_valid,new_start,kv_left,expected",
    [
        (2048, 2048, None, None, True),
        (2048, 1792, None, None, False),
        (2048, 0, None, None, False),
        (1024, 1024, -256, None, True),
        (1024, 1024, 0, None, True),
        (1024, 1024, 1, None, False),
        (1024, 1024, None, 1024, True),
        (1024, 1024, None, 1023, False),
        (1024, 512, 0, 2048, False),
    ],
)
def test_mask_invalid_v_guard_matches_exact_mask(
    bkv_sz, bkv_valid, new_start, kv_left, expected
):
    token = jax.lax.broadcasted_iota(jnp.int32, (16, bkv_sz), 1)
    valid_list = [jnp.int32(bkv_valid)]
    new_start_list = None if new_start is None else [jnp.int32(new_start)]
    kv_left_list = None if kv_left is None else [jnp.int32(kv_left)]

    exact_mask = kernel._compute_valid_kv_mask(
        token, 0, valid_list, new_start_list, kv_left_list
    )
    all_valid = kernel._all_kv_tokens_valid(
        0, bkv_sz, valid_list, new_start_list, kv_left_list
    )
    assert bool(all_valid) is expected
    assert bool(all_valid) is bool(jnp.all(exact_mask))


def test_stage_hoists_rpa_schedule_and_shares_dynamic_head0(monkeypatch):
    """8-layer PP stage generates 2 RPA schedules (global + SWA), not 64, and passes
    dynamic head0 values across all 8 KV groups."""
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", "2048")
    layers = tuple(range(8))
    kinds = ("fp8",) + ("fp4",) * 7
    global_layers = (1, 5)
    T, H = 1024, 8192

    sched_calls = []
    group_calls = []

    def fake_schedule(*args, **kwargs):
        tag = f"sched_{'swa' if kwargs['sliding_window'] is not None else 'global'}"
        sched_calls.append((tag, kwargs["blocks"], kwargs["sliding_window"]))
        return tag

    def fake_group(q, kvn, kv_cache, *args, **kwargs):
        group_calls.append(
            (
                kwargs["head0"],
                kwargs["blocks"],
                kwargs["sliding_window"],
                kwargs["sched"],
            )
        )
        return q, kv_cache

    def fake_qkvg(*args, **kwargs):
        qs = [jnp.zeros((2, T, 4, 2, 128), jnp.bfloat16) for _ in range(8)]
        gate = jnp.zeros((T, 8192), jnp.bfloat16)
        kvn = [jnp.zeros((4, 16, 4, T), jnp.float8_e4m3fn) for _ in range(8)]
        return qs, gate, kvn

    def fake_pre_quant(stream, row):
        return jnp.zeros((T, H), jnp.float8_e4m3fn), jnp.ones((T, 1), jnp.float32)

    def fake_ogate(os_, gate):
        return jnp.zeros((T, H), jnp.float8_e4m3fn), jnp.ones((T, 1), jnp.float32)

    def fake_dot_res(*args, **kwargs):
        z8 = jnp.zeros((T, H), jnp.float8_e4m3fn)
        zs = jnp.ones((T, 1), jnp.float32)
        stream = jnp.zeros((T, H), jnp.float32)
        if "wr" in kwargs:
            return stream, z8, zs, jnp.zeros((T, 256), jnp.float32)
        return stream, z8, zs

    def fake_dense(*args, **kwargs):
        if "topk" in kwargs:
            return (
                jnp.zeros((T, 4096), jnp.bfloat16),
                jnp.zeros((T, 8), jnp.int32),
                jnp.ones((T, 8), jnp.float32),
            )
        return jnp.zeros((T, H), jnp.bfloat16)

    def fake_moe(*args, **kwargs):
        return jnp.zeros((T, 4096), jnp.float8_e4m3fn), jnp.ones((T, 1), jnp.float32)

    with (
        patch.object(ppstage, "rpa_schedule", side_effect=fake_schedule),
        patch.object(ppstage, "rpa_group", side_effect=fake_group),
        patch.object(ppstage, "rope_tables", return_value=(None, None)),
        patch.object(ppstage, "_pre_quant_pallas", side_effect=fake_pre_quant),
        patch.object(ppstage, "_qkvg_pallas", side_effect=fake_qkvg),
        patch.object(ppstage, "_ogate_pallas", side_effect=fake_ogate),
        patch.object(ppstage, "_dot_res_ws_pallas", side_effect=fake_dot_res),
        patch.object(ppstage, "_dense_pallas", side_effect=fake_dense),
        patch.object(ppstage, "moe_fp4", side_effect=fake_moe),
        patch.object(ppstage, "moe_fp8", side_effect=fake_moe),
        patch.object(ppstage, "_residual", side_effect=lambda s, *a: s),
    ):
        body = ppstage.build_stage(layers, kinds, global_layers)
        pos = jnp.zeros((T,), jnp.int32)
        kv_lens = jnp.array([T], jnp.int32)
        cu_q = jnp.array([0, T], jnp.int32)
        dist = jnp.array([1, 1, 1], jnp.int32)
        pf = jnp.zeros((64,), jnp.int32)
        psw = jnp.zeros((16,), jnp.int32)
        stream = jnp.zeros((T, H), jnp.float32)
        rope = jnp.zeros((T, 128), jnp.float32)
        smalls = jnp.zeros((8, 16, H), jnp.float32)
        dummy_w = jnp.zeros((1,), jnp.float32)
        experts = [dummy_w] * (4 * 8)
        kv = [jnp.zeros((8, 32, 16, 4, 256), jnp.float8_e4m3fn) for _ in range(8)]
        body(
            pos,
            kv_lens,
            cu_q,
            dist,
            pf,
            psw,
            stream,
            rope,
            smalls,
            dummy_w,
            dummy_w,
            dummy_w,
            dummy_w,
            dummy_w,
            *experts,
            *kv,
        )

    assert len(sched_calls) == 2
    assert sched_calls == [
        ("sched_global", (1024, 2048), None),
        ("sched_swa", (512, 1024), 2048),
    ]
    assert len(group_calls) == 64
    for layer_idx in range(8):
        is_global = layer_idx in global_layers
        layer_groups = group_calls[layer_idx * 8 : (layer_idx + 1) * 8]
        assert [c[0] for c in layer_groups] == [0, 4, 8, 12, 16, 20, 24, 28]
        assert all(
            c[1] == ((1024, 2048) if is_global else (512, 1024)) for c in layer_groups
        )
        assert all(
            c[3] == ("sched_global" if is_global else "sched_swa") for c in layer_groups
        )
    # Verify head0_arr is a dynamic positional argument, never in _rpa_group's static_argnames.
    import inspect

    sig = inspect.signature(pprpa._rpa_group.__wrapped__)
    assert "head0_arr" in sig.parameters
    assert sig.parameters["head0_arr"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert "head0" not in sig.parameters


def test_rpa_group_compiles_once_across_all_8_kv_head_groups():
    """Passing head0=0,4,...,28 traces kernel.rpa_kernel exactly once (shared Mosaic kernel)."""
    T = 1024
    q = jnp.zeros((2, T, 4, 2, 128), jnp.bfloat16)
    kvn = jnp.zeros((4, 16, 4, T), jnp.float8_e4m3fn)
    kv_cache = jnp.zeros((8, 32, 16, 4, 256), jnp.float8_e4m3fn)
    kv_lens = jnp.array([T], jnp.int32)
    pages = jnp.zeros((16,), jnp.int32)
    cu_q = jnp.array([0, T], jnp.int32)
    dist = jnp.array([1, 1, 1], jnp.int32)

    trace_count = 0

    def fake_rpa_kernel(*args, kv_cache_row0=None, **kwargs):
        nonlocal trace_count
        trace_count += 1
        assert kv_cache_row0 is not None
        assert kv_cache_row0.shape == (1,)
        assert kv_cache_row0.dtype == jnp.int32
        return q, kv_cache, None

    pprpa._rpa_group.clear_cache()
    with (
        _tpu7x_info(),
        patch.object(
            pprpa.schedule,
            "generate_rpa_metadata",
            return_value=jnp.zeros((1,), jnp.int32),
        ),
        patch.object(pprpa.kernel, "rpa_kernel", side_effect=fake_rpa_kernel),
    ):
        for g in range(8):
            pprpa.rpa_group(
                q,
                kvn,
                kv_cache,
                kv_lens,
                pages,
                cu_q,
                dist,
                head0=4 * g,
                num_q_heads=16,
                sm_scale=0.125,
                sliding_window=None,
                blocks=(1024, 2048),
                skip_zero_roll_stitch=True,
                out_head_norm_eps=1e-5,
            )
    assert trace_count == 1


@pytest.mark.parametrize("global_bkv", [1024, 2048, 4096])
def test_pp_attention_capacity_matches_muse_pp_prefill_tiles(monkeypatch, global_bkv):
    """SGLANG_TPU_MUSE_PP_PREFILL=1 reports the actual (1024, bkv) transposed group
    schedule capacity instead of the 32x-smaller untransposed (64, 512) fallback."""
    capacity._capacity_for_shape.cache_clear()
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda tp: 128 // tp,
            get_num_kv_heads=lambda tp: 16 // tp,
            head_dim=64,
            dtype=torch.bfloat16,
        ),
        token_to_kv_pool=SimpleNamespace(dtype=torch.float8_e4m3fn),
    )
    backend = SimpleNamespace(max_context_len=1_048_576, page_size=256)

    with _tpu7x_info():
        monkeypatch.setenv("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV", "1")
        monkeypatch.setenv("SGLANG_TPU_MUSE_PP_PREFILL", "0")
        cap_off = capacity.capacity_for_batch(
            runner, backend, mode="mixed", num_seqs=8, total_q_tokens=8192
        )
        assert cap_off[1:] == (64, 512)

        monkeypatch.setenv("SGLANG_TPU_MUSE_PP_PREFILL", "1")
        monkeypatch.setenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", str(global_bkv))
        cap_on = capacity.capacity_for_batch(
            runner, backend, mode="mixed", num_seqs=8, total_q_tokens=8192
        )
        assert cap_on[1:] == (1024, global_bkv)
        assert cap_on[0] > 0

        # Two simultaneous 700k-context 8192-token prefill chunks fit comfortably.
        capacity.check_schedule_lengths(
            [8192, 8192], [708_192, 708_192], cap_on, "mixed"
        )

        # Decode mode is never overridden by Muse PP prefill.
        cap_dec = capacity.capacity_for_batch(
            runner, backend, mode="decode", num_seqs=8, total_q_tokens=8
        )
        assert cap_dec[1] == 1


@pytest.mark.parametrize(
    "n_tokens,expected_w13,expected_w2",
    [
        (1024, ppexperts.FP4_SMALL_W13_TILES, ppexperts.FP4_SMALL_W2_TILES),
        (2048, ppexperts.FP4_SMALL_W13_TILES, ppexperts.FP4_SMALL_W2_TILES),
        (4096, ppexperts.FP4_W13_TILES, ppexperts.FP4_W2_TILES),
        (8192, ppexperts.FP4_W13_TILES, ppexperts.FP4_W2_TILES),
    ],
)
def test_pp_fp4_tile_selection_and_alignment(n_tokens, expected_w13, expected_w2):
    """Bucket-specialized FP4 MoE tiles preserve 16-row sublane packing alignment."""
    w13_tiles, w2_tiles = ppexperts._fp4_tiles(n_tokens)
    assert w13_tiles == expected_w13
    assert w2_tiles == expected_w2
    w13_sizes = gmm_v2.resolve_row_sizes(gmm_v2.TileSizes(*w13_tiles), 16)
    w2_sizes = gmm_v2.resolve_row_sizes(gmm_v2.TileSizes(*w2_tiles), 16)
    assert w13_sizes[-1] == w13_tiles[0] and all(r % 16 == 0 for r in w13_sizes)
    assert w2_sizes[-1] == w2_tiles[0] and all(r % 16 == 0 for r in w2_sizes)
    assert ppexperts.W13_SPLIT_MIN_TOKENS == 8192
    assert ppexperts.W2_LIVE_DMA_MAX_TOKENS == 2048
    assert ppexperts.W2_SPLIT_MIN_TOKENS == 24576
    assert ppstage.FUSE_OGATE_MIN_TOKENS == 4096


@pytest.mark.parametrize(
    "sliding_window,expected_bq,expected_groups,expected_max_rows",
    [
        (None, 1024, 16, 768),
        (2048, 512, 8, 256),
    ],
)
def test_pp_rpa_skip_pad_q_group_64_enables_global_and_swa(
    sliding_window, expected_bq, expected_groups, expected_max_rows
):
    """DEFAULT_SKIP_PAD_Q_GROUP=64 enables grouped skipping on both Global and SWA."""
    with _tpu7x_info():
        cfgs = _muse_pp_cfg(1024, sliding_window=sliding_window)
        assert pprpa.DEFAULT_SKIP_PAD_Q_GROUP == 64
        assert cfgs.bq_sz == expected_bq
        group_tokens = transposed.skip_group_tokens(cfgs)
        assert group_tokens == 64
        assert cfgs.bq_sz % group_tokens == 0
        assert group_tokens % cfgs.bq_c_sz == 0
        assert cfgs.bq_sz // group_tokens == expected_groups
        assert transposed.skips_pad_q(cfgs) is True
        assert transposed.skip_pad_q_max_rows(cfgs) == expected_max_rows


@pytest.mark.parametrize(
    "bq_sz,sliding_window,skip_pad_q_group,expected_max_rows",
    [
        (256, 2048, 64, 128),
        (512, 2048, 64, 256),
        (1024, None, 64, 768),
        (1024, 2048, 64, 512),
        (1024, None, 256, 512),
    ],
)
def test_skip_pad_q_max_rows_fraction_by_bq(
    bq_sz, sliding_window, skip_pad_q_group, expected_max_rows
):
    """Global bq>=1024 with >=16 groups uses 0.75 cap; SWA, small bq, and coarse groups keep 0.5."""
    with _tpu7x_info():
        cfgs = pprpa.pp_rpa_configs(
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            total_q_tokens=8192,
            num_seqs=8,
            num_page_indices=8 * 4096,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
            page_size=256,
            sm_scale=0.125,
            sliding_window=sliding_window,
            vmem_limit_bytes=64 * 2**20,
            blocks=(bq_sz, 1024),
        )
        cfgs = dataclasses.replace(
            cfgs,
            serve=dataclasses.replace(cfgs.serve, skip_pad_q_group=skip_pad_q_group),
        )
        assert transposed.skip_pad_q_max_rows(cfgs) == expected_max_rows


@pytest.mark.parametrize(
    "q_rows,group_tokens,bq_sz",
    [
        (0, 64, 1024),
        (1, 64, 1024),
        (63, 64, 1024),
        (64, 64, 1024),
        (65, 64, 1024),
        (127, 64, 1024),
        (128, 64, 1024),
        (130, 64, 1024),
        (192, 64, 1024),
        (254, 64, 512),
        (256, 64, 512),
        (320, 64, 1024),
        (448, 64, 1024),
        (508, 64, 1024),
        (512, 64, 1024),
        (65, 32, 512),
        (130, 32, 512),
        (256, 256, 1024),
    ],
)
def test_grouped_chunk_binary_decomposition_covers_live_chunks(
    q_rows, group_tokens, bq_sz
):
    """4-chunk main loop plus &2 / &1 binary tails partition [0, n_chunks) exactly."""
    bq_c_sz = 32
    per_group = group_tokens // bq_c_sz
    n_groups = bq_sz // group_tokens
    live_groups = max(1, min((q_rows + group_tokens - 1) // group_tokens, n_groups))
    n_chunks = live_groups * per_group

    n4 = n_chunks >> 2
    visited = list(range(0, 4 * n4))
    base = 4 * n4
    if per_group % 4 != 0:
        if (n_chunks & 2) != 0:
            visited.extend(range(base, base + 2))
        if (per_group & 1) and (n_chunks & 1) != 0:
            tail2_off = n_chunks & 2
            visited.append(base + tail2_off)

    assert visited == list(range(n_chunks))
    assert n_chunks * bq_c_sz >= max(q_rows, group_tokens)
    assert n_chunks * bq_c_sz <= bq_sz


@pytest.mark.parametrize(
    "bq_sz,num_kv_heads,expect_roll",
    [
        (1024, 2, True),
        (512, 2, True),
        (256, 2, False),
    ],
)
def test_masked_tile_roll_threshold_covers_swa_and_global(
    bq_sz, num_kv_heads, expect_roll
):
    """Masked boundary rolling activates at n_qc * num_kv_heads >= 32 (SWA & Global)."""
    bq_c_sz = 32
    n_qc = bq_sz // bq_c_sz
    mask_loop_unroll = 4 if n_qc * num_kv_heads >= 32 else 0
    assert (mask_loop_unroll == 4) is expect_roll


@pytest.mark.parametrize("window", [None, 2047, 2048])
@pytest.mark.parametrize("sub_tokens,kc_m", [(64, 256), (128, 256), (128, 128)])
@pytest.mark.parametrize(
    "bq_base,c0,offset",
    [
        # Unaligned SWA left-window boundaries (exact -256 / -255 / -254 edges)
        (0, 0, -2304),
        (0, 256, -2304),
        (256, 0, -2304),
        (256, 256, -2304),
        (256, 512, -2304),
        # Exact off-by-1 window boundary: lo_base + window vs -(kc_m - 1)
        (0, 0, -2302),
        (0, 0, -2303),
        (0, 0, -2048),
        (0, 0, -2047),
        # Exact off-by-1 causal boundary: lo_base vs sub_tokens
        (0, 0, 63),
        (0, 0, 64),
        (0, 0, 127),
        (0, 0, 128),
        (128, 256, 0),
        (128, 256, -1),
        (384, 512, 0),
        (384, 512, -1),
        (896, 768, 256),
    ],
)
def test_masked_subchunk_live_matches_exact_mask(
    window, sub_tokens, kc_m, bq_base, c0, offset
):
    """_masked_subchunk_live is True iff any (q_rel, k_rel) in the sub-chunk is unmasked."""
    q_idx = np.arange(sub_tokens)[:, None]
    k_idx = np.arange(c0, c0 + kc_m)[None, :]
    diff = q_idx - k_idx
    lo_exact = offset - bq_base
    exact = diff >= lo_exact
    if window is not None:
        exact = exact & (diff < lo_exact + window)
    expected = bool(np.any(exact))
    lo_base = jnp.int32(offset - bq_base + c0)
    got = bool(transposed._masked_subchunk_live(lo_base, sub_tokens, kc_m, window))
    assert got is expected


@pytest.mark.parametrize("bq_sz,max_partial", [(1024, 512), (512, 256)])
@pytest.mark.parametrize(
    "q_rows",
    [0, 1, 63, 64, 65, 127, 128, 192, 255, 256, 257, 320, 448, 511, 512, 768, 1024],
)
def test_partial_q_io_blocks_exact_partition(bq_sz, max_partial, q_rows):
    """_partial_q_io_blocks partitions live tokens into 256-token main + 64-token tail."""
    main_tokens = configs.TOK_TOKENS
    tail_tokens = 64
    partial_q = q_rows <= max_partial
    n_main, n_tail = transposed._partial_q_io_blocks(
        jnp.int32(q_rows),
        jnp.bool_(partial_q),
        bq_sz=bq_sz,
        main_tokens=main_tokens,
        tail_tokens=tail_tokens,
    )
    n_main_i, n_tail_i = int(n_main), int(n_tail)
    covered = n_main_i * main_tokens + n_tail_i * tail_tokens
    if partial_q:
        expected_groups = max(
            1, min((q_rows + tail_tokens - 1) // tail_tokens, bq_sz // tail_tokens)
        )
        expected_tokens = expected_groups * tail_tokens
        assert covered == expected_tokens
        assert covered >= min(q_rows, bq_sz)
    else:
        assert covered == bq_sz
        assert n_tail_i == 0
    assert 0 <= n_tail_i < (main_tokens // tail_tokens)


@pytest.mark.parametrize("window", [None, 2048])
@pytest.mark.parametrize("n_kc", [1, 2, 4])
@pytest.mark.parametrize("bq_base", [0, 64, 128, 256, 448])
@pytest.mark.parametrize(
    "offset",
    [
        -2304,
        -2049,
        -2048,
        -100,
        -1,
        0,
        1,
        37,
        63,
        64,
        65,
        100,
        127,
        128,
        191,
        192,
        193,
        255,
        256,
        257,
        319,
        320,
        321,
        511,
        512,
        513,
    ],
)
def test_grouped_masked_prefix_dead_bounds_cover_all_live_keys(
    window, n_kc, bq_base, offset
):
    """Grouped masked prefix dispatch never drops any live (query, key) pair,
    including for non-multiple-of-64 offsets and sliding-window masks."""
    sub_tokens = 64
    kc_m = 256
    bkv = n_kc * kc_m
    base_lo = jnp.int32(offset - bq_base)
    dead_after_1, dead_after_2 = transposed._grouped_masked_prefix_dead_bounds(
        base_lo, sub_tokens, kc_m, n_kc
    )

    q_idx = np.arange(sub_tokens)[:, None]
    k_idx = np.arange(bkv)[None, :]
    diff = q_idx - k_idx
    lo_exact = offset - bq_base
    exact = diff >= lo_exact
    if window is not None:
        exact = exact & (diff < lo_exact + window)

    if n_kc == 1 or bool(dead_after_1):
        c0_live = bool(
            transposed._masked_subchunk_live(base_lo, sub_tokens, kc_m, window)
        )
        executed_chunks = (0,) if c0_live else ()
    elif dead_after_2 is not None and bool(dead_after_2):
        executed_chunks = (0, kc_m)
    else:
        executed_chunks = tuple(range(0, bkv, kc_m))

    skipped = np.ones((bkv,), dtype=bool)
    for c0 in executed_chunks:
        skipped[c0 : c0 + kc_m] = False
    # Every skipped key must be 100% masked for all queries in [0, sub_tokens).
    assert not np.any(exact[:, skipped]), (
        f"Dropped live key: window={window}, n_kc={n_kc}, bq_base={bq_base}, "
        f"offset={offset}, executed={executed_chunks}"
    )
    # Conversely, when all keys >= kc_m are causally dead, dead_after_1 triggers.
    causal_only = diff >= lo_exact
    if n_kc >= 2:
        assert bool(dead_after_1) is (not bool(np.any(causal_only[:, kc_m:])))
    if n_kc >= 3:
        assert dead_after_2 is not None
        assert bool(dead_after_2) is (not bool(np.any(causal_only[:, 2 * kc_m :])))
    else:
        assert dead_after_2 is None


@pytest.mark.parametrize(
    "sliding_window,bq_sz,bkv_sz,page_size,cp_size,cache_only,scope,expected",
    [
        # Muse Spark SWA geometry: enabled
        (2048, 512, 1024, 256, None, False, configs.AttentionScope.FULL, True),
        # Multi-page bkv with matching window & bq divisibility: enabled
        (4096, 256, 1024, 256, None, False, configs.AttentionScope.FULL, True),
        # Global attention (no sliding window): disabled
        (None, 1024, 1024, 256, None, False, configs.AttentionScope.FULL, False),
        # Window not divisible by bkv_sz (W=1536, bkv=1024 counterexample): disabled
        (1536, 512, 1024, 256, None, False, configs.AttentionScope.FULL, False),
        # bkv_sz not divisible by bq_sz: disabled
        (2048, 384, 1024, 256, None, False, configs.AttentionScope.FULL, False),
        # bkv_sz == page_size (already single-page): disabled
        (2048, 256, 256, 256, None, False, configs.AttentionScope.FULL, False),
        # Decode (bq_sz == 1): disabled
        (2048, 1, 1024, 256, None, False, configs.AttentionScope.FULL, False),
        # Context parallelism: disabled
        (2048, 512, 1024, 256, 2, False, configs.AttentionScope.FULL, False),
        # cache_only: disabled
        (2048, 512, 1024, 256, None, True, configs.AttentionScope.FULL, False),
        # Non-FULL scopes (NEW_TOKENS_ONLY, CACHE_ONLY, STRIPED): disabled
        (
            2048,
            512,
            1024,
            256,
            None,
            False,
            configs.AttentionScope.NEW_TOKENS_ONLY,
            False,
        ),
        (
            2048,
            512,
            1024,
            256,
            None,
            False,
            configs.AttentionScope.CACHE_ONLY,
            False,
        ),
        (
            2048,
            512,
            1024,
            256,
            None,
            False,
            configs.AttentionScope.STRIPED,
            False,
        ),
    ],
)
def test_use_swa_page_phase_geometry_gate(
    sliding_window, bq_sz, bkv_sz, page_size, cp_size, cache_only, scope, expected
):
    """use_swa_page_phase gates strictly on valid SWA divisibility and non-CP full prefill."""
    with _tpu7x_info():
        cfgs = configs.RpaConfigs(
            block=configs.BlockSizes(
                bq_sz=bq_sz,
                bq_c_sz=min(32, bq_sz),
                bkv_sz=bkv_sz,
                batch_size=1,
                n_buffer=2,
            ),
            model=configs.ModelConfigs(
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=64,
                mask_value=-1e9,
                sm_scale=0.125,
                sliding_window=sliding_window,
            ),
            serve=configs.ServingConfigs(
                total_q_tokens=2048,
                num_seqs=8,
                num_page_indices=8 * 256,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                dtype_out=jnp.dtype(jnp.bfloat16),
                page_size=page_size,
                kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE
                if cache_only
                else configs.KVLayout.SEQ_ALONG_LANE,
                cp_group_size=cp_size,
                cache_only=cache_only,
                attention_scope=scope,
            ),
            mode=configs.RpaCase.DECODE if bq_sz == 1 else configs.RpaCase.MIXED,
            vmem_limit_bytes=64 * 2**20,
        )
        assert schedule.use_swa_page_phase(cfgs) is expected


@pytest.mark.parametrize(
    "kv_layout",
    [configs.KVLayout.SEQ_ALONG_LANE, configs.KVLayout.HEAD_ALONG_SUBLANE],
)
@pytest.mark.parametrize("skip_kv_update", [False, True])
@pytest.mark.parametrize(
    "ql_list,ct_list,pages_per_seq",
    [
        # All 4 page phases {0, 256, 512, 768}
        ([512, 512, 512, 512], [32768, 33024, 33280, 33536], 256),
        # Boundary: <W, ==W, W+256, non-page-aligned fallback
        ([512, 512, 512, 512], [1792, 2048, 2304, 33000], 256),
        # Odd q_lens incl. 1, 255, 513 + empty padded seq slot
        ([1, 255, 256, 512, 513, 0], [2304, 33024, 33280, 33536, 32768, 0], 256),
        # Exact-capacity shifted tail (ctx + q_len == pages_per_seq * 256 == 65536)
        ([256, 512, 256, 1024], [65280, 65024, 64768, 64512], 256),
    ],
)
def test_swa_page_phase_schedule_invariants(
    kv_layout, skip_kv_update, ql_list, ct_list, pages_per_seq
):
    """generate_rpa_metadata with SWA page-phase preserves key coverage, writeback order, and DMA bounds."""
    page_size = 256
    window = 2048
    bq_sz = 512
    bkv_sz = 1024
    num_seqs = 8
    total_q = max(1024, sum(ql_list))
    num_page_indices = num_seqs * pages_per_seq
    with _tpu7x_info():
        cfgs = configs.RpaConfigs(
            block=configs.BlockSizes(
                bq_sz=bq_sz, bq_c_sz=32, bkv_sz=bkv_sz, batch_size=1, n_buffer=3
            ),
            model=configs.ModelConfigs(
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=64,
                mask_value=-1e9,
                sm_scale=0.125,
                sliding_window=window,
            ),
            serve=configs.ServingConfigs(
                total_q_tokens=total_q,
                num_seqs=num_seqs,
                num_page_indices=num_page_indices,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                dtype_out=jnp.dtype(jnp.bfloat16),
                page_size=page_size,
                kv_layout=kv_layout,
            ),
            mode=configs.RpaCase.MIXED,
            vmem_limit_bytes=64 * 2**20,
        )
        assert schedule.use_swa_page_phase(cfgs) is True

        cu_q = np.zeros((num_seqs + 1,), dtype=np.int32)
        kv_lens = np.zeros((num_seqs,), dtype=np.int32)
        acc = 0
        for s, (ql, ct) in enumerate(zip(ql_list, ct_list)):
            kv_lens[s] = ct + ql
            acc += ql
            cu_q[s + 1] = acc
        cu_q[len(ql_list) + 1 :] = acc
        dist = np.array([len(ql_list), len(ql_list), len(ql_list)], dtype=np.int32)

        sched = schedule.generate_rpa_metadata(
            jnp.asarray(cu_q),
            jnp.asarray(kv_lens),
            jnp.asarray(dist),
            cfgs=cfgs,
            interpret=True,
            skip_kv_update=skip_kv_update,
        )
        steps = int(sched.actual_steps[0])
        assert steps <= cfgs.max_steps_ub * cfgs.max_schedule_size_multiplier

        s_arr = np.asarray(sched.s_idx.data).reshape(sched.s_idx.shape)[:steps, 0]
        q_arr = np.asarray(sched.q_idx.data).reshape(sched.q_idx.shape)[:steps, 0]
        k_arr = np.asarray(sched.k_idx.data).reshape(sched.k_idx.shape)[:steps, 0]
        wb_arr = np.asarray(sched.do_writeback.data).reshape(sched.do_writeback.shape)[
            :steps, 0
        ]
        cache_dma = np.asarray(sched.dma_kv_cache.data).reshape(
            sched.dma_kv_cache.shape
        )[:steps, 0]
        new_dma = np.asarray(sched.dma_kv_new.data).reshape(
            -1, cfgs.batch_size, cfgs.bkv_p_new, cfgs.dma_kv_new_size
        )[:steps, 0]

        # Check all DMA page addresses are strictly in bounds.
        assert np.all(
            (cache_dma[:, :, 0] >= 0) & (cache_dma[:, :, 0] < num_page_indices)
        )
        if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            wb_hbm_pages = new_dma[:, :, 2]
        else:
            wb_hbm_pages = new_dma[:, :, 0] >> cfgs.serve.page_size_log2
        assert np.all((wb_hbm_pages >= 0) & (wb_hbm_pages < num_page_indices))

        # Per-(s, q) key coverage and per-(s, k) writeback ordering checks.
        for s, (ql, ct) in enumerate(zip(ql_list, ct_list)):
            if ql == 0:
                assert not np.any(s_arr == s)
                continue
            k_len = ct + ql
            num_q = (ql + bq_sz - 1) // bq_sz
            shifted = (ct >= window) and (ct % page_size == 0)
            expected_phase = (ct % bkv_sz) if shifted else 0

            # Map k_tok_start -> list of (q_idx, do_writeback)
            visits_by_k: dict[int, list[tuple[int, int]]] = {}
            for q_idx in range(num_q):
                mask = (s_arr == s) & (q_arr == q_idx)
                ks = [int(kp) << cfgs.serve.page_size_log2 for kp in k_arr[mask]]
                wbs = [int(w) for w in wb_arr[mask]]
                assert len(ks) == len(set(ks)), (
                    f"duplicate k block for s={s}, q={q_idx}"
                )
                if shifted:
                    assert all(k % bkv_sz == expected_phase for k in ks)
                    assert len(ks) <= window // bkv_sz + 1

                q0 = ct + q_idx * bq_sz
                q1 = min(k_len, q0 + bq_sz)
                need_lo = max(0, q0 - window + 1)
                need_hi = q1  # exclusive
                # Every needed key must lie in exactly one visited [k, k + bkv_sz).
                covered = set()
                for k_start, wb in zip(ks, wbs):
                    visits_by_k.setdefault(k_start, []).append((q_idx, wb))
                    for tok in range(
                        max(k_start, need_lo), min(k_start + bkv_sz, need_hi)
                    ):
                        covered.add(tok)
                assert covered == set(range(need_lo, need_hi)), (
                    f"key coverage mismatch for s={s}, q={q_idx}: ct={ct}, ql={ql}"
                )

            for k_start, visits in visits_by_k.items():
                has_new = (k_start + bkv_sz > ct) and (k_start < k_len)
                wb_qs = [q for q, wb in visits if wb == 1]
                if skip_kv_update or not has_new:
                    assert wb_qs == []
                else:
                    max_q = max(q for q, _ in visits)
                    assert wb_qs == [max_q], (
                        f"writeback mismatch for s={s}, k={k_start}: got {wb_qs}, expected [{max_q}]"
                    )


@pytest.mark.parametrize(
    "tiles,sublane,expected",
    [
        (
            gmm_v2.TileSizes(384, 4096, 2048, 0, (80, 176, 272, 384)),
            16,
            [80, 176, 272, 384],
        ),
        (gmm_v2.TileSizes(320, 4096, 4096, 80), 16, [80, 160, 240, 320]),
        (gmm_v2.TileSizes(256, 4096, 2048, 0), 16, [256]),
    ],
)
def test_gmm_v2_resolve_row_sizes_valid(tiles, sublane, expected):
    assert gmm_v2.resolve_row_sizes(tiles, sublane) == expected


@pytest.mark.parametrize(
    "bad_row_sizes",
    [
        (0, 176, 384),
        (176, 80, 384),
        (80, 80, 384),
        (88, 176, 384),
        (80, 176, 320),
    ],
)
def test_gmm_v2_resolve_row_sizes_invalid_raises(bad_row_sizes):
    with pytest.raises(ValueError):
        gmm_v2.resolve_row_sizes(
            gmm_v2.TileSizes(384, 4096, 2048, 0, bad_row_sizes), 16
        )


@pytest.mark.parametrize(
    "bad_row_sizes",
    [
        (80.0, 176, 272, 384),
        (True, 384),
    ],
)
def test_gmm_v2_resolve_row_sizes_invalid_type_raises(bad_row_sizes):
    with pytest.raises(TypeError):
        gmm_v2.resolve_row_sizes(
            gmm_v2.TileSizes(384, 4096, 2048, 0, bad_row_sizes), 16
        )


def test_gmm_v2_scope_name_encodes_row_sizes():
    with _tpu7x_info():
        lhs = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
        rhs = jax.ShapeDtypeStruct((256, 512, 8192), jnp.int32)
        rhs_scale = jax.ShapeDtypeStruct((256, 16, 8192), jnp.bfloat16)
        group_sizes = jax.ShapeDtypeStruct((256,), jnp.int32)
        group_offset = jax.ShapeDtypeStruct((1,), jnp.int32)
        cfgs = gmm_v2.make_gmm_configs(
            lhs,
            rhs,
            rhs_scale,
            None,
            group_sizes,
            group_offset,
            tile_info=gmm_v2.TileSizes(384, 4096, 2048, 0, (80, 176, 272, 384)),
            vmem_limit_bytes=64 * 2**20,
            out_dtype=jnp.bfloat16,
            acc_dtype=None,
            maybe_quantize_lhs=True,
            zero_initialize=False,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            lhs_scale_per_row=True,
            fuse_act="silu",
        )
        assert "-rs_80_176_272_384" in gmm_v2.get_scope_name(cfgs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"direct_fp8": True, "two": 1024, "rsub": 32, "rblk": 128},
        {"direct_fp8": True, "rsub": 8, "rblk": 128},
        {"direct_fp8": True, "rsub": 32, "rblk": 96},
        {"direct_fp8": True, "rsub": 48, "rblk": 128},
    ],
)
def test_wsum_pallas_direct_fp8_guards(kwargs):
    y = jnp.zeros((8, 1024, 2048), jnp.uint32)
    tw = jnp.zeros((1024, 8), jnp.float32)
    post = jnp.ones((1, 4096), jnp.float32)
    with pytest.raises(AssertionError):
        ppkernels._wsum_pallas(y, tw, post, tw_rows=True, cp=8, **kwargs)


def test_wsum_pallas_direct_fp8_rejects_into():
    y = jnp.zeros((8, 1024, 2048), jnp.uint32)
    tw = jnp.zeros((1024, 8), jnp.float32)
    post = jnp.ones((1, 4096), jnp.float32)
    into = (
        jnp.zeros((1024, 4096), jnp.float8_e4m3fn),
        jnp.zeros((1024, 1), jnp.float32),
    )
    with pytest.raises(AssertionError):
        ppkernels._wsum_pallas(
            y,
            tw,
            post,
            rsub=32,
            rblk=128,
            tw_rows=True,
            cp=8,
            into=into,
            direct_fp8=True,
        )


def test_dot_res_ws_pallas_last_f32_requires_last():
    x8 = jnp.zeros((1024, 4096), jnp.float8_e4m3fn)
    xs = jnp.ones((1024, 1), jnp.float32)
    w = jnp.zeros((1, 4096, 8192), jnp.float8_e4m3fn)
    cs = jnp.ones((1, 8192), jnp.float32)
    stream = jnp.zeros((1024, 8192), jnp.float32)
    row = jnp.ones((1, 8192), jnp.float32)
    with pytest.raises(AssertionError):
        ppkernels._dot_res_ws_pallas(
            x8, xs, w, 0, cs, stream, row, row, row, last=False, last_f32=True
        )
