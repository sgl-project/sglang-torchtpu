# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Muse PP prefill batched RPA Phase 2 optimizations.

Covers dual-MXU fused streaming (transposed_streams.py), 1-ULP VALU BF16 exp2,
split-FP8 padded K^T equivalence, static MRB ring non-overlap across bkv=512..4096,
transposed_kv_loop / streams_fused config gating, and end-to-end math parity.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import dataclasses
from contextlib import contextmanager
from unittest.mock import patch

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp
import numpy as np
import pytest

from sglang_tpu.attention.pallas.batched_rpa import (
    configs,
    kernel,
    schedule,
    transposed,
    transposed_streams,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa as pprpa
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import stage as ppstage


@contextmanager
def _tpu7x_info():
    """Patch TPU7x Pallas hardware metadata on CPU across both JAX 0.10 and 0.11+."""
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
    from jax.experimental.pallas import tpu as pltpu

    chip = mosaic_tpu_info.chip_version_from_device_kind("TPU7x")
    info = mosaic_tpu_info.get_tpu_info_for_chip(chip, 1)
    orig_public = pltpu.get_tpu_info
    orig_mosaic = mosaic_tpu_info.get_tpu_info
    pltpu.get_tpu_info = lambda: info
    mosaic_tpu_info.get_tpu_info = lambda: info
    try:
        yield info
    finally:
        pltpu.get_tpu_info = orig_public
        mosaic_tpu_info.get_tpu_info = orig_mosaic


def _muse_pp_cfg(
    bkv: int,
    *,
    sliding_window: int | None = None,
    streams_fused: bool = False,
    valu_exp2_every: int = 0,
    stream_piece: int = 32,
) -> configs.RpaConfigs:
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
        streams_fused=streams_fused,
        valu_exp2_every=valu_exp2_every,
        stream_piece=stream_piece,
    )


def test_exp2_valu_bf16_ref_exhaustive_accuracy():
    """Verify <= 1 BF16 ULP error across all 34,038 finite BF16 inputs in [-62, 63]."""
    all_u16 = jnp.arange(65536, dtype=jnp.uint16)
    all_bf16 = jax.lax.bitcast_convert_type(all_u16, jnp.bfloat16)
    all_f64 = np.asarray(all_bf16.astype(jnp.float32), dtype=np.float64)
    in_range = np.isfinite(all_f64) & (all_f64 >= -62.0) & (all_f64 <= 63.0)
    xs = all_bf16[in_range]
    assert xs.size == 34038

    got = transposed_streams.exp2_valu_bf16_ref(xs)
    ref_f64 = np.exp2(np.asarray(xs.astype(jnp.float32), dtype=np.float64))
    ref_bf16 = jnp.asarray(ref_f64, dtype=jnp.bfloat16)

    got_u16 = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16), dtype=np.int32)
    ref_u16 = np.asarray(
        jax.lax.bitcast_convert_type(ref_bf16, jnp.uint16), dtype=np.int32
    )
    ulp_err = np.abs(got_u16 - ref_u16)
    got_f64 = np.asarray(got.astype(jnp.float32), dtype=np.float64)
    rel_err = np.abs(got_f64 - ref_f64) / ref_f64

    assert np.all(np.isfinite(got_f64))
    assert int(ulp_err.max()) <= 1
    assert float(rel_err.max()) < 0.005
    assert float(rel_err.mean()) < 5e-4


@pytest.mark.parametrize(
    "val,expected_clamped",
    [
        (-3.0e4, -62.0),
        (-1000.0, -62.0),
        (-128.0, -62.0),
        (-65.0, -62.0),
        (-64.5, -62.0),
        (-62.0, -62.0),
        (63.0, 63.0),
        (64.0, 63.0),
        (100.0, 63.0),
        (1000.0, 63.0),
    ],
)
def test_exp2_valu_bf16_ref_extreme_clamping(val, expected_clamped):
    """Extreme scores clamp cleanly to [-62, 63] without exponent wrap-around."""
    got = transposed_streams.exp2_valu_bf16_ref(jnp.asarray([val], dtype=jnp.bfloat16))
    got_f32 = float(got.astype(jnp.float32)[0])
    expected = float(2.0**expected_clamped)
    assert np.isfinite(got_f32)
    assert np.isclose(got_f32, expected, rtol=1e-2)


@pytest.mark.parametrize("hd,span", [(64, 512), (64, 1024), (128, 512)])
def test_padded_kt_hilo_equivalence(hd, span):
    """Verify [K^T, K^T, 0] @ [hi; lo; 0] equals K^T @ hi + K^T @ lo bit-for-bit."""
    rng = np.random.default_rng(17 + hd + span)
    kh = jnp.asarray(rng.standard_normal((hd, span)) * 0.5, dtype=jnp.float8_e4m3fn)
    hi = jnp.asarray(rng.standard_normal((hd, 256)) * 0.5, dtype=jnp.float8_e4m3fn)
    lo = jnp.asarray(rng.standard_normal((hd, 256)) * 0.05, dtype=jnp.float8_e4m3fn)

    kht = transposed_streams.padded_kt_hilo(kh)
    assert kht.shape == (span, 256)
    assert kht.dtype == jnp.float8_e4m3fn

    qt = jnp.concatenate([hi, lo], axis=0)
    pad = 256 - 2 * hd
    if pad > 0:
        qt = jnp.concatenate([qt, jnp.zeros((pad, 256), qt.dtype)], axis=0)

    got = jnp.matmul(kht.astype(jnp.float32), qt.astype(jnp.float32))
    ref = jnp.matmul(kh.astype(jnp.float32).T, hi.astype(jnp.float32)) + jnp.matmul(
        kh.astype(jnp.float32).T, lo.astype(jnp.float32)
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("bkv", [512, 1024, 1536, 2048, 4096])
@pytest.mark.parametrize("piece", [32, 64])
def test_mrb_plan_and_simulated_ring_non_overlap(bkv, piece):
    """Simulate the full 32-chunk interleaved pop/issue schedule and verify zero MRB hazard."""
    acc_rows = 80
    plan = transposed_streams.compute_mrb_plan(bkv, acc_rows, piece)
    assert sum(plan.macro_spans) == bkv
    assert all(s in (512, 1024) for s in plan.macro_spans)
    assert plan.total_entries_per_mxu <= transposed_streams.ACC_TOTAL_ENTRIES
    assert plan.total_entries_per_mxu <= 100
    assert plan.total_units_per_mxu == plan.total_entries_per_mxu * 2
    assert plan.total_units_per_mxu <= transposed_streams.MRB_TOTAL_UNITS
    assert plan.n_qk_slots >= plan.max_active_pieces + 1

    # Simulate integer MRB address allocation across 2 KV-head iterations and 32 query chunks.
    qk_budget = plan.n_qk_slots * plan.qk_units
    pv_budget = plan.n_pv_slots * plan.pv_units
    qk_rings = [transposed_streams._MrbRing(0, qk_budget) for _ in (0, 1)]
    pv_rings = [transposed_streams._MrbRing(qk_budget, pv_budget) for _ in (0, 1)]
    live_units: list[set[int]] = [set(), set()]
    n_chunks = 32

    def reserve(m: int, addr: int, units: int):
        span_set = set(range(addr, addr + units))
        assert addr + units <= transposed_streams.MRB_TOTAL_UNITS
        assert not (live_units[m] & span_set), (
            f"MRB overwrite on MXU {m}: {addr}+{units} overlaps live {live_units[m]}"
        )
        live_units[m] |= span_set

    def release(m: int, addr: int, units: int):
        span_set = set(range(addr, addr + units))
        assert span_set <= live_units[m], (
            f"Popped unallocated MRB on MXU {m}: {addr}+{units}"
        )
        live_units[m] -= span_set

    for _kv_head in range(2):
        for span in plan.macro_spans:
            half = span // 2
            n_pieces = half // piece
            cur = None
            for c in range(n_chunks + 1):
                nxt = [[], []] if c < n_chunks else None
                pa = None
                if cur is not None:
                    pa = [pv_rings[m].take(plan.pv_units) for m in (0, 1)]
                    for m in (0, 1):
                        reserve(m, pa[m], plan.pv_units)
                ps_count = [0, 0]
                for i in range(n_pieces):
                    for m in (0, 1):
                        if cur is not None:
                            release(m, cur[m][i], plan.qk_units)
                            ps_count[m] += piece
                            if ps_count[m] == transposed_streams.MXU_WIDTH:
                                ps_count[m] = 0
                        if nxt is not None:
                            addr = qk_rings[m].take(plan.qk_units)
                            reserve(m, addr, plan.qk_units)
                            nxt[m].append(addr)
                assert ps_count == [0, 0]
                if cur is not None:
                    for m in (0, 1):
                        release(m, pa[m], plan.pv_units)
                cur = nxt
            assert live_units == [set(), set()]


@pytest.mark.parametrize(
    "bkv,acc_rows,piece",
    [
        (256, 80, 32),
        (768, 80, 32),
        (1024, 80, 16),
        (1024, 80, 128),
        (1024, 72, 32),
    ],
)
def test_mrb_plan_rejects_invalid_inputs(bkv, acc_rows, piece):
    with pytest.raises(ValueError):
        transposed_streams.compute_mrb_plan(bkv, acc_rows, piece)


def test_streams_fused_env_gating_and_metadata(monkeypatch):
    """Default off keeps Phase 1 metadata byte-identical; enabled affects global only."""
    monkeypatch.delenv("SGLANG_TPU_PP_RPA_STREAMS_FUSED", raising=False)
    monkeypatch.delenv("SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY", raising=False)
    monkeypatch.delenv("SGLANG_TPU_PP_RPA_STREAM_PIECE", raising=False)
    assert pprpa.streams_fused_options() == (False, 0, 32)

    with _tpu7x_info():
        cfg_off = _muse_pp_cfg(2048, streams_fused=False)
        meta_off = kernel.get_kernel_metadata(cfg_off)
        name_off = kernel.get_kernel_name(cfg_off)
        for opt in (
            "serve.transposed_kv_loop",
            "serve.transposed_streams_fused",
            "serve.transposed_valu_exp2_every",
            "serve.transposed_stream_piece",
        ):
            assert opt not in meta_off
        assert "-kvl" not in name_off
        assert "-sf" not in name_off

        monkeypatch.setenv("SGLANG_TPU_PP_RPA_STREAMS_FUSED", "1")
        monkeypatch.setenv("SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY", "3")
        monkeypatch.setenv("SGLANG_TPU_PP_RPA_STREAM_PIECE", "64")
        enabled, ve, piece = pprpa.streams_fused_options()
        assert (enabled, ve, piece) == (True, 3, 64)

        cfg_on = _muse_pp_cfg(
            2048, streams_fused=enabled, valu_exp2_every=ve, stream_piece=piece
        )
        assert cfg_on.serve.transposed_kv_loop is True
        assert cfg_on.serve.transposed_streams_fused is True
        assert cfg_on.serve.transposed_valu_exp2_every == 3
        assert cfg_on.serve.transposed_stream_piece == 64
        name_on = kernel.get_kernel_name(cfg_on)
        assert "-kvl-sf64v3" in name_on

        # Validate inputs succeeds on Muse Spark geometry.
        kv = jax.ShapeDtypeStruct((8192, 2, 64), jnp.float8_e4m3fn)
        cfg_on.validate_inputs(
            q=jax.ShapeDtypeStruct((8192, 16, 64), jnp.bfloat16),
            k=kv,
            v=kv,
            kv_cache=jax.ShapeDtypeStruct((16, 32, 16, 4, 256), jnp.float8_e4m3fn),
            kv_lens=jax.ShapeDtypeStruct((8,), jnp.int32),
            page_indices=jax.ShapeDtypeStruct((8 * 4096,), jnp.int32),
            cu_q_lens=jax.ShapeDtypeStruct((9,), jnp.int32),
            distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
            kv_cache_row0=jax.ShapeDtypeStruct((1,), jnp.int32),
        )

        # SWA ignores streams_fused even when passed True.
        cfg_swa = _muse_pp_cfg(
            1024,
            sliding_window=2048,
            streams_fused=True,
            valu_exp2_every=3,
            stream_piece=64,
        )
        assert cfg_swa.serve.transposed_kv_loop is False
        assert cfg_swa.serve.transposed_streams_fused is False
        assert cfg_swa.serve.transposed_valu_exp2_every == 0
        assert cfg_swa.serve.transposed_stream_piece == 32


@pytest.mark.parametrize(
    "env_key,bad_val",
    [
        ("SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY", "-1"),
        ("SGLANG_TPU_PP_RPA_STREAM_PIECE", "16"),
        ("SGLANG_TPU_PP_RPA_STREAM_PIECE", "128"),
    ],
)
def test_streams_fused_options_rejects_bad_env(monkeypatch, env_key, bad_val):
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_STREAMS_FUSED", "1")
    monkeypatch.setenv(env_key, bad_val)
    with pytest.raises(ValueError, match=env_key):
        pprpa.streams_fused_options()


def test_configs_validation_rejects_incompatible_streams_fused():
    base_kwargs = dict(
        num_seqs=8,
        page_size=256,
        total_q_tokens=8192,
        num_page_indices=8 * 4096,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
        dtype_out=jnp.dtype(jnp.bfloat16),
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
    )
    with pytest.raises(ValueError, match="transposed_kv_loop"):
        configs.ServingConfigs(**base_kwargs, transposed_kv_loop=True, no_max=False)
    with pytest.raises(ValueError, match="transposed_streams_fused"):
        configs.ServingConfigs(
            **base_kwargs, transposed_streams_fused=True, transposed=True, no_max=False
        )
    with pytest.raises(ValueError, match="transposed_valu_exp2_every"):
        configs.ServingConfigs(
            **base_kwargs,
            transposed=True,
            no_max=True,
            transposed_valu_exp2_every=-2,
        )
    with pytest.raises(ValueError, match="transposed_stream_piece"):
        configs.ServingConfigs(
            **base_kwargs,
            transposed=True,
            no_max=True,
            transposed_stream_piece=16,
        )

    # RpaConfigs.validate_inputs rejects unsupported bkv_sz or lanes != 256.
    with _tpu7x_info():
        cfg = _muse_pp_cfg(2048, streams_fused=True, valu_exp2_every=3)
        bad_bkv = configs.RpaConfigs(
            block=configs.BlockSizes(
                bq_sz=1024, bq_c_sz=32, bkv_sz=256, batch_size=1, n_buffer=3
            ),
            model=cfg.model,
            serve=cfg.serve,
            mode=cfg.mode,
            vmem_limit_bytes=cfg.vmem_limit_bytes,
        )
        kv = jax.ShapeDtypeStruct((8192, 2, 64), jnp.float8_e4m3fn)
        with pytest.raises(ValueError, match="multiple of 512"):
            bad_bkv.validate_inputs(
                q=jax.ShapeDtypeStruct((8192, 16, 64), jnp.bfloat16),
                k=kv,
                v=kv,
                kv_cache=jax.ShapeDtypeStruct((16, 32, 16, 4, 256), jnp.float8_e4m3fn),
                kv_lens=jax.ShapeDtypeStruct((8,), jnp.int32),
                page_indices=jax.ShapeDtypeStruct((8 * 4096,), jnp.int32),
                cu_q_lens=jax.ShapeDtypeStruct((9,), jnp.int32),
                distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
                kv_cache_row0=jax.ShapeDtypeStruct((1,), jnp.int32),
            )

        bad_lanes = configs.RpaConfigs(
            block=configs.BlockSizes(
                bq_sz=1024, bq_c_sz=16, bkv_sz=2048, batch_size=1, n_buffer=3
            ),
            model=cfg.model,
            serve=cfg.serve,
            mode=cfg.mode,
            vmem_limit_bytes=cfg.vmem_limit_bytes,
        )
        with pytest.raises(ValueError, match="256 query lanes"):
            bad_lanes.validate_inputs(
                q=jax.ShapeDtypeStruct((8192, 16, 64), jnp.bfloat16),
                k=kv,
                v=kv,
                kv_cache=jax.ShapeDtypeStruct((16, 32, 16, 4, 256), jnp.float8_e4m3fn),
                kv_lens=jax.ShapeDtypeStruct((8,), jnp.int32),
                page_indices=jax.ShapeDtypeStruct((8 * 4096,), jnp.int32),
                cu_q_lens=jax.ShapeDtypeStruct((9,), jnp.int32),
                distribution=jax.ShapeDtypeStruct((3,), jnp.int32),
                kv_cache_row0=jax.ShapeDtypeStruct((1,), jnp.int32),
            )


def test_stage_wires_streams_fused_only_to_global_layers(monkeypatch):
    """stage.build_stage forwards streams_fused options to global layers only."""
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_GLOBAL_BKV", "2048")
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_STREAMS_FUSED", "1")
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY", "3")
    monkeypatch.setenv("SGLANG_TPU_PP_RPA_STREAM_PIECE", "64")

    sched_calls = []
    group_calls = []

    def fake_schedule(*_args, **kwargs):
        sched_calls.append(kwargs)
        return ("sched", kwargs["sliding_window"])

    def fake_group(q, _kvn, kv_cache, *_args, **kwargs):
        group_calls.append(kwargs)
        return q, kv_cache

    def fake_pre_quant(stream, _w):
        return stream, jnp.ones((stream.shape[0], 1), jnp.float32)

    def fake_qkvg(*_args, **_kwargs):
        qs = [jnp.zeros((1,), jnp.bfloat16) for _ in range(ppstage.N_KV_GROUPS)]
        kvn = [jnp.zeros((1,), jnp.float8_e4m3fn) for _ in range(ppstage.N_KV_GROUPS)]
        return qs, jnp.zeros((1,), jnp.bfloat16), kvn

    def fake_ogate(*_args, **_kwargs):
        return jnp.zeros((1,), jnp.float8_e4m3fn), jnp.ones((1, 1), jnp.float32)

    def fake_dot_res_ws(*args, **kwargs):
        stream = args[5]
        if "wr" in kwargs:
            return (
                stream,
                jnp.zeros((1,), jnp.float8_e4m3fn),
                jnp.ones((1, 1), jnp.float32),
                jnp.zeros((1,), jnp.float32),
            )
        return (
            stream,
            jnp.zeros((1,), jnp.float8_e4m3fn),
            jnp.ones((1, 1), jnp.float32),
        )

    def fake_dense(*_args, **kwargs):
        if "topk" in kwargs:
            return (
                jnp.zeros((1,), jnp.bfloat16),
                jnp.zeros((1,), jnp.int32),
                jnp.zeros((1,), jnp.float32),
            )
        return jnp.zeros((ppstage.ROW_ALIGN, ppstage.HIDDEN), jnp.float32)

    def fake_moe(*_args, **_kwargs):
        return jnp.zeros((1,), jnp.float8_e4m3fn), jnp.ones((1, 1), jnp.float32)

    def fake_residual(stream, *_args, **_kwargs):
        return stream

    body = ppstage.build_stage(
        layers=(0, 1),
        kinds=("fp8", "fp4"),
        global_layers=(1,),
    )
    T = ppstage.ROW_ALIGN
    xs = [
        jnp.zeros((T,), jnp.int32),  # pos
        jnp.zeros((4,), jnp.int32),  # kv_lens
        jnp.zeros((5,), jnp.int32),  # cu_q
        jnp.array([0, 0, 1], jnp.int32),  # dist
        jnp.zeros((16,), jnp.int32),  # pf
        jnp.zeros((16,), jnp.int32),  # psw
        jnp.zeros((T, ppstage.HIDDEN), jnp.float32),  # stream
        jnp.zeros((16, 64), jnp.float32),  # rope
        jnp.zeros((2, 16, ppstage.HIDDEN), jnp.float32),  # smalls
        jnp.zeros((2,), jnp.float32),  # wqkvg
        jnp.zeros((2,), jnp.float32),  # wo
        jnp.zeros((2,), jnp.float32),  # wpool
        jnp.zeros((2,), jnp.float32),  # wrouter
        jnp.zeros((2,), jnp.float32),  # wunpool
        *[jnp.zeros((1,), jnp.float32) for _ in range(8)],  # 4 experts x 2 layers
        jnp.zeros((4, 32, 16, 4, 256), jnp.float8_e4m3fn),  # kv layer 0 (SWA)
        jnp.zeros((4, 32, 16, 4, 256), jnp.float8_e4m3fn),  # kv layer 1 (Global)
    ]

    with (
        patch.object(ppstage, "rpa_schedule", side_effect=fake_schedule),
        patch.object(ppstage, "rpa_group", side_effect=fake_group),
        patch.object(ppstage, "rope_tables", return_value=jnp.zeros((1,))),
        patch.object(ppstage, "_pre_quant_pallas", side_effect=fake_pre_quant),
        patch.object(ppstage, "_qkvg_pallas", side_effect=fake_qkvg),
        patch.object(ppstage, "_ogate_pallas", side_effect=fake_ogate),
        patch.object(ppstage, "_dot_res_ws_pallas", side_effect=fake_dot_res_ws),
        patch.object(ppstage, "_dense_pallas", side_effect=fake_dense),
        patch.object(ppstage, "moe_fp4", side_effect=fake_moe),
        patch.object(ppstage, "moe_fp8", side_effect=fake_moe),
        patch.object(ppstage, "_residual", side_effect=fake_residual),
        patch.object(ppstage, "_row", return_value=jnp.ones((ppstage.HIDDEN,))),
    ):
        body(*xs)

    assert len(sched_calls) == 2
    glob_sched = next(c for c in sched_calls if c["sliding_window"] is None)
    swa_sched = next(c for c in sched_calls if c["sliding_window"] == ppstage.WINDOW)
    assert glob_sched["streams_fused"] is True
    assert glob_sched["valu_exp2_every"] == 3
    assert glob_sched["stream_piece"] == 64
    assert swa_sched.get("streams_fused", False) is False

    assert len(group_calls) == 2 * ppstage.N_KV_GROUPS
    glob_groups = [c for c in group_calls if c["sliding_window"] is None]
    swa_groups = [c for c in group_calls if c["sliding_window"] == ppstage.WINDOW]
    assert len(glob_groups) == ppstage.N_KV_GROUPS
    assert len(swa_groups) == ppstage.N_KV_GROUPS
    for c in glob_groups:
        assert c["streams_fused"] is True
        assert c["valu_exp2_every"] == 3
        assert c["stream_piece"] == 64
    for c in swa_groups:
        assert c["streams_fused"] is False
        assert c["valu_exp2_every"] == 0
        assert c["stream_piece"] == 32


def _rms_norm_rows(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


@pytest.mark.parametrize(
    "bkv,piece,valu_every",
    [
        (1024, 32, 0),
        (2048, 32, 3),
        (2048, 64, 3),
        (4096, 32, 2),
    ],
)
def test_streams_fused_math_pipeline_matches_phase1_and_f32_ref(bkv, piece, valu_every):
    """Verify dual-MXU macro-chunk + VALU exp2 math matches Phase 1 and F32 attention."""
    rng = np.random.default_rng(42 + bkv + piece + valu_every)
    hd, lanes, sm_scale = 64, 256, 0.125
    log2e = 1.0 / np.log(2.0)

    # QK-normed Muse Spark queries and keys (unit RMS per head -> bounded log2 scores).
    q_f32 = _rms_norm_rows(rng.standard_normal((lanes, hd)).astype(np.float32))
    k_f32 = _rms_norm_rows(rng.standard_normal((bkv, hd)).astype(np.float32))
    v_f32 = rng.standard_normal((bkv, hd)).astype(np.float32) * 0.5

    q_bf16 = jnp.asarray(q_f32, dtype=jnp.bfloat16)
    k_fp8 = jnp.asarray(k_f32.T, dtype=jnp.float8_e4m3fn)  # [hd, bkv]
    v_fp8 = jnp.asarray(v_f32.T, dtype=jnp.float8_e4m3fn)  # [hd, bkv]
    vt_bf16 = jnp.concatenate(
        [v_fp8.astype(jnp.bfloat16), jnp.ones((16, bkv), jnp.bfloat16)], axis=0
    )

    # Split-FP8 Q^T (hi + lo), identical to transposed.refresh_qt.
    qt_scaled = q_bf16.T.astype(jnp.float32) * (sm_scale * log2e)
    fp8_info = jnp.finfo(jnp.float8_e4m3fn)
    qt_scaled = jnp.clip(qt_scaled, float(fp8_info.min), float(fp8_info.max))
    hi = qt_scaled.astype(jnp.float8_e4m3fn)
    lo = (qt_scaled - hi.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
    qt_hilo = jnp.concatenate([hi, lo], axis=0)  # [2 * hd, 256]

    # Phase 1 reference (chunked at kc, exact jnp.exp2 in f32->bf16 matching TPU EUP).
    kc = transposed._key_chunk_size(bkv)
    kq = jnp.concatenate([k_fp8, k_fp8], axis=0)
    acc_p1 = jnp.zeros((80, lanes), jnp.float32)
    for c0 in range(0, bkv, kc):
        s = jnp.matmul(
            kq[:, c0 : c0 + kc].T.astype(jnp.float32), qt_hilo.astype(jnp.float32)
        ).astype(jnp.bfloat16)
        p = jnp.exp2(s.astype(jnp.float32)).astype(jnp.bfloat16)
        acc_p1 = acc_p1 + jnp.matmul(
            vt_bf16[:, c0 : c0 + kc].astype(jnp.float32), p.astype(jnp.float32)
        )
    o_p1 = np.asarray(acc_p1[:hd] / acc_p1[hd : hd + 1], dtype=np.float32).T

    # Phase 2 streams_fused math (macro-chunks, dual-MXU split, mixed EUP/VALU exp2).
    plan = transposed_streams.compute_mrb_plan(bkv, 80, piece)
    qt_pad = jnp.concatenate(
        [qt_hilo, jnp.zeros((256 - 2 * hd, lanes), qt_hilo.dtype)], axis=0
    )
    acc_p2 = jnp.zeros((80, lanes), jnp.float32)
    k0 = 0
    for span in plan.macro_spans:
        half = span // 2
        n_pieces = half // piece
        kht = transposed_streams.padded_kt_hilo(k_fp8[:, k0 : k0 + span])
        pa = [jnp.zeros((80, lanes), jnp.float32), jnp.zeros((80, lanes), jnp.float32)]
        ps = [[], []]
        tiles = [0, 0]
        for i in range(n_pieces):
            for m in (0, 1):
                lhs = kht[m * half + i * piece : m * half + (i + 1) * piece]
                sj = jnp.matmul(
                    lhs.astype(jnp.float32), qt_pad.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                on_valu = valu_every > 0 and (i * 2 + m) % valu_every == valu_every - 1
                if on_valu:
                    pj = transposed_streams.exp2_valu_bf16_ref(sj)
                else:
                    pj = jnp.exp2(sj.astype(jnp.float32)).astype(jnp.bfloat16)
                ps[m].append(pj)
                if len(ps[m]) * piece == 256:
                    t = tiles[m]
                    off = k0 + m * half + t * 256
                    p_tile = jnp.concatenate(ps[m], axis=0)
                    v_lhs = vt_bf16[:, off : off + 256]
                    pa[m] = pa[m] + jnp.matmul(
                        v_lhs.astype(jnp.float32), p_tile.astype(jnp.float32)
                    )
                    ps[m] = []
                    tiles[m] += 1
        acc_p2 = acc_p2 + pa[0] + pa[1]
        k0 += span
    o_p2 = np.asarray(acc_p2[:hd] / acc_p2[hd : hd + 1], dtype=np.float32).T

    # Pure F32 exact softmax attention reference on the quantized FP8 KV cache.
    k_q = np.asarray(k_fp8.astype(jnp.float32)).T
    v_q = np.asarray(v_fp8.astype(jnp.float32)).T
    q_q = np.asarray(q_bf16.astype(jnp.float32))
    logits = (q_q @ k_q.T) * sm_scale
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    o_ref = probs @ v_q

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(
            np.dot(a.ravel(), b.ravel())
            / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()) + 1e-12)
        )

    assert cos_sim(o_p2, o_p1) > 0.99999
    if valu_every == 0:
        assert float(np.max(np.abs(o_p2 - o_p1))) < 5e-4
    else:
        assert float(np.max(np.abs(o_p2 - o_p1))) < 2e-3
    assert cos_sim(o_p2, o_ref) > 0.9998
    assert float(np.max(np.abs(o_p2 - o_ref))) < 1e-2


def test_pp_rpa_configs_normalizes_scalar_dtype_classes():
    """Callers passing jnp.bfloat16 / jnp.float8_e4m3fn classes get normalized dtypes."""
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
            streams_fused=True,
            valu_exp2_every=3,
            stream_piece=32,
        )
        assert cfgs.serve.dtype_q == jnp.dtype(jnp.bfloat16)
        assert cfgs.serve.dtype_kv == jnp.dtype(jnp.float8_e4m3fn)
        assert cfgs.serve.dtype_kv.itemsize == 1


@pytest.mark.parametrize(
    "bkv,piece,expected_entries",
    [
        (1024, 32, 92),
        (1024, 64, 100),
        (1536, 32, 92),
        (2048, 32, 92),
        (4096, 32, 92),
    ],
)
def test_rpa_kernel_allocates_acc_refs_once_at_top_level(bkv, piece, expected_entries):
    """JAX 0.11 pltpu.ACC refs are allocated once at the outermost pallas_call scope
    with <= 100/128 entries per MXU, zero nested ACC allocations, and zero high-level
    dot_general ops anywhere inside the pallas_call jaxpr (Mosaic forbids mixing)."""
    from jax.experimental.pallas import tpu as pltpu

    @dataclasses.dataclass(frozen=True)
    class _FakeACC:
        mxu: int

    def _fake_push(rhs, reg=0, mxu_index=0):
        del rhs, reg, mxu_index

    def _fake_acc(slot, lhs, load_staged_rhs=None):
        del lhs, load_staged_rhs
        slot[...] = slot[...] + jnp.zeros(slot.shape, jnp.float32)

    def _fake_pop(slot):
        return slot[...]

    create_calls = []
    orig_create = transposed_streams.MxuAccPool.create

    @classmethod
    def _spy_create(cls, *, bkv, acc_rows, piece):
        create_calls.append((bkv, acc_rows, piece))
        return orig_create.__func__(cls, bkv=bkv, acc_rows=acc_rows, piece=piece)

    with (
        _tpu7x_info(),
        patch.object(pltpu, "ACC", _FakeACC, create=True),
        patch.object(pltpu, "reciprocal", pl.reciprocal, create=True),
        patch.object(pltpu, "matmul_push_rhs", _fake_push, create=True),
        patch.object(pltpu, "matmul_acc_lhs", _fake_acc, create=True),
        patch.object(pltpu, "matmul_pop", _fake_pop, create=True),
        patch.object(transposed_streams.MxuAccPool, "create", _spy_create),
    ):
        cfgs = pprpa.pp_rpa_configs(
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            total_q_tokens=1024,
            num_seqs=1,
            num_page_indices=16,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            page_size=256,
            sm_scale=0.125,
            sliding_window=None,
            vmem_limit_bytes=64 * 2**20,
            blocks=(1024, bkv),
            out_head_norm_eps=1e-5,
            streams_fused=True,
            valu_exp2_every=3,
            stream_piece=piece,
        )
        cu_q = jnp.array([0, 1024], dtype=jnp.int32)
        kv_lens = jnp.array([1024], dtype=jnp.int32)
        page_idx = jnp.arange(1, 17, dtype=jnp.int32)
        sched_sd = schedule.RpaSchedule.create_shape_dtype(cfgs)
        sched = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), sched_sd)
        q = jnp.zeros((2, 1024, 4, 2, 128), dtype=jnp.bfloat16)
        kvn = jnp.zeros((4, 16, 4, 1024), dtype=jnp.float8_e4m3fn)
        kv_cache = jnp.zeros((20, 32, 16, 4, 256), dtype=jnp.float8_e4m3fn)
        row0 = jnp.array([0], dtype=jnp.int32)

        traced = jax.make_jaxpr(
            lambda *a: kernel.rpa_kernel(*a, cfgs=cfgs, kv_cache_row0=row0)
        )(cu_q, kv_lens, page_idx, sched, q, kvn, kv_cache, None)

    assert len(create_calls) == 1
    pallas_eqn = next(e for e in traced.jaxpr.eqns if e.primitive.name == "pallas_call")
    body_jaxpr = pallas_eqn.params["jaxpr"]

    top_entries = {0: 0, 1: 0}
    nested_acc_refs = 0
    high_level_mxu_ops: list[str] = []

    def _walk_nested(obj):
        nonlocal nested_acc_refs
        if hasattr(obj, "jaxpr"):
            _walk_nested(obj.jaxpr)
        elif hasattr(obj, "eqns"):
            for sub in obj.eqns:
                name = sub.primitive.name
                if name == "dot_general" or "matmul" in name:
                    high_level_mxu_ops.append(name)
                if name == "empty_ref" and isinstance(
                    sub.params.get("memory_space"), _FakeACC
                ):
                    nested_acc_refs += 1
                for val in sub.params.values():
                    _walk_nested(val)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _walk_nested(item)

    for eqn in body_jaxpr.eqns:
        name = eqn.primitive.name
        if name == "dot_general" or "matmul" in name:
            high_level_mxu_ops.append(name)
        if name == "empty_ref" and isinstance(eqn.params.get("memory_space"), _FakeACC):
            m = eqn.params["memory_space"].mxu
            top_entries[m] += eqn.params["ty"].shape[0] // 8
        for val in eqn.params.values():
            _walk_nested(val)

    assert high_level_mxu_ops == [], (
        f"Mosaic forbids mixing high-level MXU ops with explicit MXU ops: {high_level_mxu_ops}"
    )
    assert nested_acc_refs == 0
    assert top_entries == {0: expected_entries, 1: expected_entries}
    assert all(e <= transposed_streams.ACC_TOTAL_ENTRIES for e in top_entries.values())


@pytest.mark.parametrize(
    "bkv,piece,offset,bq_start",
    [
        (1024, 32, 0, 0),
        (1024, 64, 0, 128),
        (1024, 32, -309, 64),
        (2048, 32, -904, 256),
    ],
)
def test_mxu_tile_loop_causal_mask_math_matches_phase1(bkv, piece, offset, bq_start):
    """Verify mxu_tile_loop's [piece, 256] causal mask (base_diff >= offset - bq_start + row0)
    matches Phase 1's full [bkv, 256] causal mask across single- and multi-span bkv."""
    rng = np.random.default_rng(101 + bkv + piece + abs(offset) + bq_start)
    hd, heads, lanes, sm_scale = 64, 8, 256, 0.125
    log2e = 1.0 / np.log(2.0)
    mask_value = float(jnp.finfo(jnp.bfloat16).min)
    mask_val_bf16 = jnp.bfloat16(mask_value)

    q_f32 = _rms_norm_rows(rng.standard_normal((lanes, hd)).astype(np.float32))
    k_f32 = _rms_norm_rows(rng.standard_normal((bkv, hd)).astype(np.float32))
    v_f32 = rng.standard_normal((bkv, hd)).astype(np.float32) * 0.5

    q_bf16 = jnp.asarray(q_f32, dtype=jnp.bfloat16)
    k_fp8 = jnp.asarray(k_f32.T, dtype=jnp.float8_e4m3fn)
    v_fp8 = jnp.asarray(v_f32.T, dtype=jnp.float8_e4m3fn)
    vt_bf16 = jnp.concatenate(
        [v_fp8.astype(jnp.bfloat16), jnp.ones((16, bkv), jnp.bfloat16)], axis=0
    )

    qt_scaled = q_bf16.T.astype(jnp.float32) * (sm_scale * log2e)
    fp8_info = jnp.finfo(jnp.float8_e4m3fn)
    qt_scaled = jnp.clip(qt_scaled, float(fp8_info.min), float(fp8_info.max))
    hi = qt_scaled.astype(jnp.float8_e4m3fn)
    lo = (qt_scaled - hi.astype(jnp.float32)).astype(jnp.float8_e4m3fn)
    qt_hilo = jnp.concatenate([hi, lo], axis=0)

    # Phase 1 reference masked chunk (full [bkv, 256] q_kv_diff).
    kc = transposed._key_chunk_size(bkv)
    kq = jnp.concatenate([k_fp8, k_fp8], axis=0)
    kv_iota_full = jax.lax.broadcasted_iota(jnp.int32, (bkv, lanes), 0)
    q_iota_full = jax.lax.broadcasted_iota(jnp.int32, (bkv, lanes), 1) // heads
    q_kv_diff = q_iota_full - kv_iota_full
    acc_p1 = jnp.zeros((80, lanes), jnp.float32)
    for c0 in range(0, bkv, kc):
        s = jnp.matmul(
            kq[:, c0 : c0 + kc].T.astype(jnp.float32), qt_hilo.astype(jnp.float32)
        ).astype(jnp.bfloat16)
        s = jnp.where(q_kv_diff[c0 : c0 + kc] >= offset - bq_start, s, mask_val_bf16)
        p = jnp.exp2(s.astype(jnp.float32)).astype(jnp.bfloat16)
        acc_p1 = acc_p1 + jnp.matmul(
            vt_bf16[:, c0 : c0 + kc].astype(jnp.float32), p.astype(jnp.float32)
        )

    # Phase 2 mxu_tile_loop math ([piece, 256] base_diff + dual-MXU macro-spans).
    plan = transposed_streams.compute_mrb_plan(bkv, 80, piece)
    qt_pad = jnp.concatenate(
        [qt_hilo, jnp.zeros((256 - 2 * hd, lanes), qt_hilo.dtype)], axis=0
    )
    base_diff = jax.lax.broadcasted_iota(
        jnp.int32, (piece, lanes), 1
    ) // heads - jax.lax.broadcasted_iota(jnp.int32, (piece, lanes), 0)
    acc_p2 = jnp.zeros((80, lanes), jnp.float32)
    k0 = 0
    mask_base = offset - bq_start
    for span in plan.macro_spans:
        half = span // 2
        n_tiles = half // 256
        n_sub = 256 // piece
        kht = transposed_streams.padded_kt_hilo(k_fp8[:, k0 : k0 + span])
        pa = [jnp.zeros((80, lanes), jnp.float32), jnp.zeros((80, lanes), jnp.float32)]
        for t in range(n_tiles):
            for m in (0, 1):
                ps = []
                base_row = m * half + t * 256
                for j in range(n_sub):
                    lhs = kht[base_row + j * piece : base_row + (j + 1) * piece]
                    sj = jnp.matmul(
                        lhs.astype(jnp.float32), qt_pad.astype(jnp.float32)
                    ).astype(jnp.bfloat16)
                    row0 = k0 + base_row + j * piece
                    sj = jnp.where(base_diff >= mask_base + row0, sj, mask_val_bf16)
                    ps.append(jnp.exp2(sj.astype(jnp.float32)).astype(jnp.bfloat16))
                p_tile = jnp.concatenate(ps, axis=0)
                key_off = k0 + base_row
                pa[m] = pa[m] + jnp.matmul(
                    vt_bf16[:, key_off : key_off + 256].astype(jnp.float32),
                    p_tile.astype(jnp.float32),
                )
        acc_p2 = acc_p2 + pa[0] + pa[1]
        k0 += span

    o_p1 = np.asarray(acc_p1[:hd] / jnp.maximum(acc_p1[hd : hd + 1], 1e-30)).T
    o_p2 = np.asarray(acc_p2[:hd] / jnp.maximum(acc_p2[hd : hd + 1], 1e-30)).T
    np.testing.assert_allclose(o_p2, o_p1, rtol=1e-4, atol=5e-4)
