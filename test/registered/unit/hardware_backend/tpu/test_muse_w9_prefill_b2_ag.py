# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pre-gmm-w47: single-pass fused B1+B2 + in-kernel wave-pipelined XOR1_AG."""

from __future__ import annotations

import gc
import os
import re
from unittest.mock import patch

import numpy as np
import pytest

from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

_B2_AG_ENV = {
    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
}


def test_w47_resolve_b2_ag_wave_schedule_contract() -> None:
    """Verify fine/tapered wave schedules sum to num_steps, fit DMA sems, and guard unsupported shapes."""
    for ep_sz, max_waves, expected in (
        (
            16,
            16,
            {
                4: (),
                6: (1, 1, 1, 1, 1, 1),
                8: (1, 1, 1, 1, 1, 1, 1, 1),
                12: (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
                16: (1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1),
                24: (1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1),
            },
        ),
        (
            8,
            32,
            {
                2: (),
                4: (1, 1, 1, 1),
                8: (1,) * 8,
                12: (1,) * 12,
                16: (1,) * 16,
                24: (1,) * 24,
                32: (1,) * 32,
            },
        ),
    ):
        for n_steps, want in expected.items():
            got = kernel_b2.resolve_b2_ag_wave_schedule(n_steps, ep_sz)
            assert got == want, f"ep={ep_sz} n_steps={n_steps}: got {got}, want {want}"
            if want:
                assert sum(got) == n_steps
                assert len(got) <= max_waves
                assert got[-1] == 1
    assert kernel_b2.resolve_b2_ag_wave_schedule(12, 4) == ()
    # Generic fallback for arbitrary valid num_steps >= 6 (EP=16) / >= 4 (EP=8).
    for ep_sz, max_w, n_steps in ((16, 16, 10), (16, 16, 20), (16, 16, 32), (8, 32, 10), (8, 32, 18), (8, 32, 48)):
        got = kernel_b2.resolve_b2_ag_wave_schedule(n_steps, ep_sz)
        assert len(got) >= 2 and len(got) <= max_w and sum(got) == n_steps and min(got) >= 1
        assert got[-1] == 1


def test_w47_b1_b2_in_kernel_xor1_ag_interpret_race_detect_parity() -> None:
    """Verify 0-ULP bit-exact parity and 0 races on TP=8 (xy) & TP=16 (xyz) under Pallas Interpret."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"need 16 CPU devices for TP=8/TP=16 interpret, got {len(cpu_devs)}")

    rng = np.random.default_rng(20261247)
    h_dim, he_dim, n_exp = 8192, 4096, 288
    a_attn = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(
        jnp.bfloat16
    )
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array(
        (rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)
    ).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    # num_steps=6 on both EP=8 (lag 0,1,4) and EP=16 (lag 0,1,3,5) exercises every
    # overlapped mid-loop phase AND epilogue tail + async send/D2D drain under detect_races!
    for ep_sz, t_loc in ((8, 768), (16, 768)):
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        tot_tok = ep_sz * t_loc
        attn = jnp.array(
            (rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)
        ).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.3).astype(np.float32))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(t_loc * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            in_sp = (P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P())
            out_sp = (P(), P("model", None), P("model", None), P("model", None))
            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"TP={ep_sz} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm) - np.asarray(c_sm)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()


def test_w47_b1_b2_in_kernel_xor1_ag_tpu7x_aot_zero_dus_reshape() -> None:
    """Verify TPU7x AOT IMEM <= 2.2 MB and 0 fp8 reshape/DUS/AG/copy across TP=16 & TP=8."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        try:
            for topo_name, ep_sz, t_loc in (
                ("tpu7x=2x2x2", 16, 1536),
                ("tpu7x=2x2x2", 16, 2048),
                ("tpu7x=2x2x2", 16, 3072),
                ("tpu7x=2x2x1", 8, 1024),
                ("tpu7x=2x2x1", 8, 2048),
                ("tpu7x=2x2x1", 8, 3072),
                ("tpu7x=2x2x1", 8, 4096),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep_sz), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m2 = NamedSharding(mesh, P("model", None))
                in_sp = (P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P())
                out_sp = (P(), P("model", None), P("model", None), P("model", None))

                def _body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                    hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                        router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                        topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                        ag_axis_name="model",
                    )
                    return hs_ag, smid, tk_u, tk_w

                args = (
                    sd((ep_sz * t_loc, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_sz * t_loc, 8192), jnp.float32, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 288), jnp.bfloat16, sharding=sh_r),
                    sd((288,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                    )
                    .trace(*args)
                    .lower()
                    .compile()
                )
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem <= 2_200_000, f"TP={ep_sz} t_loc={t_loc} imem={imem}"
                hlo = comp.as_text()
                entry_m = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo, re.S)
                eb = entry_m.group(1) if entry_m else hlo
                assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "reshape(" in l) == 0
                assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "dynamic-update-slice" in l) == 0
                assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "all-gather" in l) == 0
                assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and " copy(" in l) == 0
                del comp
                jax.clear_caches()
                gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


def test_w48_pipe4_3d_m32_interpret_parity_and_aot() -> None:
    """Verify pre-gmm-w48 PIPE4_3D_M32 (direct 3D m0=32 kh=2048 static-FP8 output with dbl_stream=True):
    1. 0-ULP bit-exact parity for row_range chunking vs full-pass under race-detect Interpret.
    2. TPU7x 2x2x1 AOT: 0 physical fp8 reshapes and IMEM <= 1.40 MB across 512/1024 chunks.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    cpu_devs = jax.devices("cpu")
    rng = np.random.default_rng(20261248)
    h_dim, he_dim, n_exp, t_loc = 8192, 4096, 288, 256
    a_attn = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(
        jnp.bfloat16
    )
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array(
        (rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)
    ).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)
    attn = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32)).astype(
        jnp.bfloat16
    )
    stream = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.3).astype(np.float32))

    # 1. Direct 3D m0=32 row_range chunking parity vs full single-call under race-detect Interpret.
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(pl, "pallas_call", _nan_interp),
        jax.default_device(cpu_devs[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        full_fp8, sc_f, sm_f, id_f, tw_f = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        c0_fp8, sc_0, sm_0, id_0, tw_0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(0, 128),
            full_stream_mid=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        c1_fp8, sc_1, sm_1, id_1, tw_1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w,
            router_mode="bf16_hilo_pre", fp8_wpool=True, row_range=(128, 256),
            stream_mid_prev=sm_0, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        assert sc_f is None and sc_0 is None and sc_1 is None
        assert full_fp8.shape == (t_loc, 32, 128)
        cat_u8 = np.asarray(
            jax.lax.bitcast_convert_type(jnp.concatenate([c0_fp8, c1_fp8], axis=0), jnp.uint8)
        )
        full_u8 = np.asarray(jax.lax.bitcast_convert_type(full_fp8, jnp.uint8))
        assert int(np.sum(cat_u8 != full_u8)) == 0
        assert float(np.max(np.abs(np.asarray(sm_1) - np.asarray(sm_f)))) == 0.0
        assert int(np.sum(np.asarray(jnp.concatenate([id_0, id_1], axis=0)) != np.asarray(id_f))) == 0
        assert float(
            np.max(np.abs(np.asarray(jnp.concatenate([tw_0, tw_1], axis=0), np.float32) - np.asarray(tw_f, np.float32)))
        ) == 0.0
    jax.clear_caches()
    gc.collect()

    # 2. TP=8 PIPE4_3D_M32: direct 3D output (no physical fp8 reshape) under TPU7x AOT.
    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(cpu_devs[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        try:
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
            for ck_rows in (512, 1024):
                comp = (
                    jax.jit(
                        lambda a, s, al, be, pf, wr, bi, wp, ws, pe, _r=ck_rows: (
                            kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                a, s, al, be, pf, wr, bi, wp, ws, pe,
                                router_mode="bf16_hilo_pre", fp8_wpool=True,
                                row_range=(0, _r), emit_fp8_gmm=True, static_fp8_scale=8.0,
                            )
                        )
                    )
                    .trace(
                        sd((ck_rows, 8192), jnp.bfloat16, sharding=shd0),
                        sd((ck_rows, 8192), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192, 288), jnp.bfloat16, sharding=shd0),
                        sd((288,), jnp.float32, sharding=shd0),
                        sd((8192, 4096), jnp.float8_e4m3fn, sharding=shd0),
                        sd((4096,), jnp.float32, sharding=shd0),
                        sd((4096,), jnp.bfloat16, sharding=shd0),
                    )
                    .lower()
                    .compile()
                )
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem <= 1_400_000, f"PIPE4_3D_M32 ck={ck_rows} imem={imem}"
                hlo = comp.as_text()
                entry_m = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo, re.S)
                eb = entry_m.group(1) if entry_m else hlo
                assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "reshape(" in l) == 0
                del comp
                jax.clear_caches()
                gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()
