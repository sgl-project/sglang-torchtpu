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
    """Verify tapered wave schedules sum to num_steps, stay <=8 waves, and guard unsupported shapes."""
    for ep_sz, expected in (
        (
            16,
            {
                4: (1, 1, 1, 1),
                6: (1, 1, 1, 1, 1, 1),
                8: (1, 1, 1, 1, 1, 1, 1, 1),
                10: (2, 2, 1, 1, 1, 1, 1, 1),
                12: (2, 2, 2, 2, 1, 1, 1, 1),
                16: (2, 2, 2, 2, 2, 2, 2, 2),
                20: (3, 3, 3, 3, 3, 2, 2, 1),
                24: (3, 3, 3, 3, 3, 3, 3, 3),
                28: (4, 4, 4, 4, 4, 3, 3, 2),
                32: (5, 4, 4, 4, 4, 4, 4, 3),
            },
        ),
        (
            8,
            {
                2: (),
                4: (1, 1, 1, 1),
                6: (1, 1, 1, 1, 1, 1),
                8: (1, 1, 1, 1, 1, 1, 1, 1),
                12: (2, 2, 2, 2, 1, 1, 1, 1),
                16: (3, 3, 2, 2, 2, 2, 1, 1),
                24: (6, 5, 4, 4, 2, 1, 1, 1),
                32: (7, 6, 6, 5, 4, 2, 1, 1),
            },
        ),
    ):
        for n_steps, want in expected.items():
            got = kernel_b2.resolve_b2_ag_wave_schedule(n_steps, ep_sz)
            assert got == want, f"ep={ep_sz} n_steps={n_steps}: got {got}, want {want}"
            if want:
                assert sum(got) == n_steps
                assert len(got) <= 8
                assert all(got[i] >= got[i + 1] for i in range(len(got) - 1))
                assert min(got) >= 1
                if ep_sz == 8 or n_steps <= 12:
                    assert got[-1] == 1
    assert kernel_b2.resolve_b2_ag_wave_schedule(12, 4) == ()
    # Generic fallback for arbitrary valid num_steps >= 6 (EP=16) / >= 4 (EP=8).
    for ep_sz, n_steps in ((16, 10), (16, 18), (8, 10), (8, 18)):
        got = kernel_b2.resolve_b2_ag_wave_schedule(n_steps, ep_sz)
        assert len(got) >= 2 and len(got) <= 8 and sum(got) == n_steps and min(got) >= 1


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

    for ep_sz, t_loc in ((8, 512), (16, 768)):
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


def test_w51_pipe4_3d_dus_interpret_parity() -> None:
    """Verify pre-gmm-w51 3D direct B2 + 3D AG + 3D DUS (and XOR1 3D flatten) 0-ULP parity."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    cpu_devs = jax.devices("cpu")
    ep_sz = 8
    if len(cpu_devs) < ep_sz:
        pytest.skip(f"need {ep_sz} CPU devices for TP=8 interpret, got {len(cpu_devs)}")

    rng = np.random.default_rng(20261251)
    t_loc, h_dim, he_dim, n_exp = 512, 8192, 4096, 288
    tot_tok = ep_sz * t_loc
    mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
    attn = jnp.array(
        (rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)
    ).astype(jnp.bfloat16)
    stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.3).astype(np.float32))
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

    in_sp = (P("model", None), P("model", None)) + (P(),) * 8
    out_sp = (P(), P("model", None), P("model", None), P("model", None))

    def _ref_bm256(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
        fp8_l, sc_l, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
            router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
            topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
        )
        assert sc_l is None and fp8_l.shape == (t_loc, 32, 128)
        hs_ag = jax.lax.all_gather(
            fp8_l.reshape(t_loc * 32, 128)[None, ...],
            axis_name="model", axis=0, tiled=True,
        ).reshape(tot_tok, 32, 128)
        return hs_ag, smid, tk_u, tk_w

    def _pipe_3d_dus(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
        ag_chunks = []
        tk_u_l, tk_w_l = [], []
        smid = None
        off = 0
        for idx, ck in enumerate((256, 256)):
            fp8_c, sc_c, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                row_range=(off, off + ck), full_stream_mid=(idx == 0),
                stream_mid_prev=smid, topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
            )
            assert sc_c is None and fp8_c.shape == (ck, 32, 128)
            ag_c = pipeline._moe_b2_all_gather(fp8_c, axis_name="model", allow_auto=False)
            ag_chunks.append((off, ck, ag_c))
            tk_u_l.append(tk_u)
            tk_w_l.append(tk_w)
            off += ck
        hs_buf = jnp.empty((ep_sz, t_loc * 32, 128), dtype=jnp.float8_e4m3fn)
        for off_c, ck_c, ag_c in ag_chunks:
            hs_buf = jax.lax.dynamic_update_slice(
                hs_buf, ag_c.reshape(ep_sz, ck_c * 32, 128), (0, off_c * 32, 0)
            )
        return (
            hs_buf.reshape(tot_tok, 32, 128),
            smid,
            jnp.concatenate(tk_u_l, axis=0),
            jnp.concatenate(tk_w_l, axis=0),
        )

    base_args = (attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(pl, "pallas_call", _nan_interp),
    ):
        # Strict 0-byte bit-exact reference: unchunked single-call DBL_STREAM="1"
        # (same m0=32 GEMM blocking as _pipe_3d_dus, avoiding CPU AVX-512 vs AVX2
        # midpoint rounding ties between bm=256 and m0=32 reductions).
        ref_dbl_env = dict(_B2_AG_ENV, SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM="1")
        with patch.dict(os.environ, ref_dbl_env):
            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_bm256, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*base_args)
        r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))

        # Cross-check against bm=256 (DBL_STREAM="0"): identical except <= 1 E4M3 ULP at
        # rare FP8 midpoint ties across CPU ISA reduction orders.
        ref_bm256_env = dict(_B2_AG_ENV, SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM="0")
        with patch.dict(os.environ, ref_bm256_env):
            r0_hs, r0_sm, r0_id, r0_tw = jax.jit(
                jax.shard_map(_ref_bm256, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*base_args)
        r0_u8 = np.asarray(jax.lax.bitcast_convert_type(r0_hs, jnp.uint8))
        diff0 = r0_u8 != r_u8
        assert int(np.sum(diff0)) <= 4, f"bm256 vs dbl_stream diff count={int(np.sum(diff0))}"
        if np.any(diff0):
            assert int(np.max(np.abs(r0_u8[diff0].astype(np.int32) - r_u8[diff0].astype(np.int32)))) <= 1
        assert float(np.max(np.abs(np.asarray(r0_sm) - np.asarray(r_sm)))) <= 1e-5
        assert int(np.sum(np.asarray(r0_id) != np.asarray(r_id))) == 0
        assert float(np.max(np.abs(np.asarray(r0_tw, np.float32) - np.asarray(r_tw, np.float32)))) <= 1e-5

        for xor_mode in ("0", "1"):
            cand_env = dict(
                _B2_AG_ENV,
                SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE=xor_mode,
                SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG="0",
            )
            with patch.dict(os.environ, cand_env):
                c_hs, c_sm, c_id, c_tw = jax.jit(
                    jax.shard_map(
                        _pipe_3d_dus, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False
                    )
                )(*base_args)
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"xor={xor_mode} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm) - np.asarray(c_sm)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
            jax.clear_caches()
            gc.collect()


def test_w51_pipe4_3d_dus_tpu7x_aot_zero_pre_ag_reshape() -> None:
    """Verify pre-gmm-w51 TPU7x AOT emits 0 pre-AG fp8 reshapes on 4-chunk 3D B2 + 3D AG."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    sd = jax.ShapeDtypeStruct
    aot_env = dict(
        _B2_AG_ENV,
        SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE="0",
        SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG="0",
    )
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, aot_env),
    ):
        try:
            for topo_name, ep_sz, chunks in (
                ("tpu7x=2x2x2", 16, (256, 512, 512, 256)),
                ("tpu7x=2x2x1", 8, (512, 512, 512, 512)),
            ):
                t_loc = sum(chunks)
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep_sz), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m2 = NamedSharding(mesh, P("model", None))
                in_sp = (P("model", None), P("model", None)) + (P(),) * 8
                out_sp = (P(), P("model", None), P("model", None), P("model", None))

                def _body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _cks=chunks, _ep=ep_sz, _tl=t_loc):
                    ag_chunks = []
                    tk_u_l, tk_w_l = [], []
                    smid = None
                    prev_i8 = None
                    off = 0
                    for idx, ck in enumerate(_cks):
                        if idx == 0:
                            a_in, s_in = att_s, st_s
                        else:
                            a_in, s_in, smid, _ = jax.lax.optimization_barrier(
                                (att_s, st_s, smid, prev_i8)
                            )
                        fp8_c, sc_c, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                            a_in, s_in, aa, ba, pf, wr, bi, wp, wps, pe,
                            router_mode="bf16_hilo_pre", fp8_wpool=True, half_idx=None,
                            row_range=(off, off + ck), full_stream_mid=(idx == 0),
                            stream_mid_prev=smid, topk=8, emit_fp8_gmm=True,
                            static_fp8_scale=8.0,
                        )
                        assert sc_c is None and fp8_c.ndim == 3
                        fp8_c, smid, tk_u, tk_w = jax.lax.optimization_barrier(
                            (fp8_c, smid, tk_u, tk_w)
                        )
                        prev_i8 = fp8_c
                        ag_c = pipeline._moe_b2_all_gather(
                            fp8_c, axis_name="model", allow_auto=False
                        )
                        ag_chunks.append((off, ck, ag_c))
                        tk_u_l.append(tk_u)
                        tk_w_l.append(tk_w)
                        off += ck
                    hs_buf = jnp.empty((_ep, _tl * 32, 128), dtype=jnp.float8_e4m3fn)
                    for off_c, ck_c, ag_c in ag_chunks:
                        hs_buf = jax.lax.dynamic_update_slice(
                            hs_buf, ag_c.reshape(_ep, ck_c * 32, 128), (0, off_c * 32, 0)
                        )
                    return (
                        hs_buf.reshape(_ep * _tl, 32, 128),
                        smid,
                        jnp.concatenate(tk_u_l, axis=0),
                        jnp.concatenate(tk_w_l, axis=0),
                    )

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
                assert 0 < imem <= 5_500_000, f"TP={ep_sz} imem={imem}"
                hlo = comp.as_text()
                entry_m = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo, re.S)
                eb = entry_m.group(1) if entry_m else hlo
                ag_lines = [
                    l for l in hlo.splitlines()
                    if "f8e4m3fn" in l and ("all-gather-start(" in l or "all-gather(" in l)
                ]
                assert len(ag_lines) == 4, f"TP={ep_sz} expected 4 fp8 AGs, got {len(ag_lines)}"
                # Every fp8 all-gather receives a direct 3D [ck,32,128] operand (0 physical pre-AG reshapes).
                for al in ag_lines:
                    assert ",32,128]" in al, f"TP={ep_sz} non-3D fp8 AG line: {al}"
                pre_ag_reshapes = [
                    l for l in eb.splitlines()
                    if "f8e4m3fn" in l and ("reshape(" in l or " copy(" in l) and "all-gather" not in l
                ]
                assert len(pre_ag_reshapes) == 0, f"TP={ep_sz} unexpected fp8 reshape/copy: {pre_ag_reshapes}"
                del comp
                jax.clear_caches()
                gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


def test_b2_ag16_ovl_barrier_subn1024_q32_interpret_and_aot() -> None:
    """Verify overlapped AG entry barrier, EP=16 sub_n=1024, and 32x2048 quantize 0-ULP + TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"need 16 CPU devices for EP=16 interpret, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261252)
    ep_sz, t_loc, h_dim, he_dim, n_exp = 16, 1024, 8192, 4096, 256
    tot_tok = ep_sz * t_loc
    mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
    attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
    stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32))
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        patch.object(pl, "pallas_call", _nan_interp),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
            fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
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
                router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                ag_axis_name="model",
            )
            return hs_ag, smid, tk_u, tk_w

        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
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
            assert int(np.sum(r_u8 != c_u8)) == 0, f"shard {s_i} hs mismatch"
        assert float(np.max(np.abs(np.asarray(r_sm) - np.asarray(c_sm)))) == 0.0
        assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
        assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
    jax.clear_caches()
    gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        aot_mesh = Mesh(np.array(topo.devices).reshape(16), ("model",))
        sh_r = NamedSharding(aot_mesh, P())
        sh_m2 = NamedSharding(aot_mesh, P("model", None))
        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
        out_sp = (P(), P("model", None), P("model", None), P("model", None))
        for t_l, nv4_s in ((768, 0.0), (1024, 0.0), (3584, 0.0), (1024, 1.5)):
            def _aot_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _nv4=nv4_s):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    emit_nvfp4_static_scale=_nv4, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_body, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((16 * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((16 * t_l, 8192), jnp.float32, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"t_loc={t_l} nv4={nv4_s} imem={imem}"
            del comp
            jax.clear_caches()
            gc.collect()


def test_b2_rb128_q64_4k_wps4_parity_and_aot() -> None:
    """Verify row_blk=128 + 64x4096 static_fp8 quantize 0-ULP parity (wps4 + AG16/AG8) and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"need 16 CPU devices for interpret, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261253)
    h_dim, he_dim, n_exp = 8192, 4096, 256
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    for ep_sz, t_loc in ((8, 512), (16, 768)):
        tot_tok = ep_sz * t_loc
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32))
        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
        out_sp = (P(), P("model", None), P("model", None), P("model", None))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _chunked_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _tl=t_loc):
                fp8_0, _, sm0, id0, tw0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    row_range=(0, 256), full_stream_mid=True, stream_mid_prev=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0,
                )
                fp8_1, _, sm1, id1, tw1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    row_range=(256, _tl), full_stream_mid=False, stream_mid_prev=sm0,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0,
                )
                fp8_l = jnp.concatenate([fp8_0, fp8_1], axis=0)
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(_tl * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, sm1, jnp.concatenate([id0, id1], axis=0), jnp.concatenate([tw0, tw1], axis=0)

            def _ag_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_chunked_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_ag_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"EP={ep_sz} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm) - np.asarray(c_sm)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        for topo_name, ep_sz, t_l, rr in (
            ("tpu7x=2x2x2", 16, 8192, (0, 2048)),
            ("tpu7x=2x2x2", 16, 8192, (2048, 5120)),
            ("tpu7x=2x2x1", 8, 8192, (0, 4096)),
        ):
            aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(ep_sz), ("model",))
            sh_r = NamedSharding(aot_mesh, P())
            sh_m2 = NamedSharding(aot_mesh, P("model", None))
            in_sp = (P("model", None), P("model", None)) + (P(),) * 8
            out_sp = (P("model", None),) * 4

            def _aot_chunk(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _rr=rr):
                fp8_h, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    row_range=_rr, full_stream_mid=False, stream_mid_prev=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0,
                )
                return fp8_h, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_chunk, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((ep_sz * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_sz * t_l, 8192), jnp.float32, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"ep={ep_sz} rr={rr} imem={imem}"
            del comp
            jax.clear_caches()
            gc.collect()


def test_b2_w5_ep8_subn1024_and_tapered_waves_parity_and_aot() -> None:
    """Verify pre-b2-5 EP=8 sub_n=1024 (out_rows<=2048) + tapered EP=8/16 waves 0-ULP + TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"need 16 CPU devices for interpret, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261254)
    h_dim, he_dim, n_exp = 8192, 4096, 256
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    for ep_sz, t_loc in ((8, 1024), (16, 1024)):
        tot_tok = ep_sz * t_loc
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32))
        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
        out_sp = (P(), P("model", None), P("model", None), P("model", None))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _tl=t_loc):
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(_tl * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"EP={ep_sz} t_loc={t_loc} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm) - np.asarray(c_sm)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        for topo_name, ep_sz, t_l in (
            ("tpu7x=2x2x1", 8, 512),
            ("tpu7x=2x2x1", 8, 1024),
            ("tpu7x=2x2x1", 8, 2048),
            ("tpu7x=2x2x1", 8, 4096),
            ("tpu7x=2x2x2", 16, 768),
            ("tpu7x=2x2x2", 16, 1024),
            ("tpu7x=2x2x2", 16, 2048),
            ("tpu7x=2x2x2", 16, 4096),
        ):
            aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(ep_sz), ("model",))
            sh_r = NamedSharding(aot_mesh, P())
            sh_m2 = NamedSharding(aot_mesh, P("model", None))
            in_sp = (P("model", None), P("model", None)) + (P(),) * 8
            out_sp = (P(), P("model", None), P("model", None), P("model", None))

            def _aot_ag(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_ag, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((ep_sz * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_sz * t_l, 8192), jnp.float32, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"ep={ep_sz} t_loc={t_l} imem={imem}"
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


def test_b2_w6_ep8_p12_drain_last_q128_and_ep16_c20k_parity_and_aot() -> None:
    """Verify pre-b2-6 EP=8 P12_SW512_R64 + ag_drain_last + q128x4096 (num_steps>=6) + EP=16 C20K."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 8:
        pytest.skip(f"need 8 CPU devices for interpret, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261255)
    ep_sz, t_loc, h_dim, he_dim, n_exp = 8, 768, 8192, 4096, 256
    tot_tok = ep_sz * t_loc
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
    attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
    in_sp = (P("model", None), P("model", None)) + (P(),) * 8
    out_sp = (P(), P("model", None), P("model", None), P("model", None))

    for stream_bf16 in (False, True):
        stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(stm_dt)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(t_loc * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"sbf16={stream_bf16} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm, np.float32) - np.asarray(c_sm, np.float32)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        for topo_name, ep_s, t_l in (
            ("tpu7x=2x2x1", 8, 768),
            ("tpu7x=2x2x1", 8, 1536),
            ("tpu7x=2x2x1", 8, 3072),
            ("tpu7x=2x2x2", 16, 1280),
        ):
            aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(ep_s), ("model",))
            sh_r = NamedSharding(aot_mesh, P())
            sh_m2 = NamedSharding(aot_mesh, P("model", None))

            def _aot_ag(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_ag, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((ep_s * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_s * t_l, 8192), jnp.float32, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"ep={ep_s} t_loc={t_l} imem={imem}"
            del comp
            jax.clear_caches()
            gc.collect()


def test_b2_w7_defw_ilv2_tc_wp4_and_ep16_c40k_parity_and_aot() -> None:
    """Verify pre-b2-7 DEFW + ILV2 + tail_crit + EP=8 WP4/EO1 (<=8) / EO2 (>8) + EP=16 q128x2048 & C40K."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"need 16 CPU devices for interpret, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261257)
    h_dim, he_dim, n_exp = 8192, 4096, 256
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    for ep_sz, t_loc, stream_bf16 in ((8, 512, False), (8, 1536, True), (16, 1536, False)):
        tot_tok = ep_sz * t_loc
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32
        attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(stm_dt)
        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
        out_sp = (P(), P("model", None), P("model", None), P("model", None))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _tl=t_loc, _sb=stream_bf16):
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(_tl * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"EP={ep_sz} t_loc={t_loc} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm, np.float32) - np.asarray(c_sm, np.float32)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        for topo_name, ep_sz, t_l, stream_bf16 in (
            ("tpu7x=2x2x1", 8, 512, False),
            ("tpu7x=2x2x1", 8, 1024, False),
            ("tpu7x=2x2x1", 8, 1536, False),
            ("tpu7x=2x2x1", 8, 2048, True),
            ("tpu7x=2x2x2", 16, 1024, False),
            ("tpu7x=2x2x2", 16, 1536, False),
            ("tpu7x=2x2x2", 16, 2048, False),
            ("tpu7x=2x2x2", 16, 2560, False),
        ):
            aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(ep_sz), ("model",))
            sh_r = NamedSharding(aot_mesh, P())
            sh_m2 = NamedSharding(aot_mesh, P("model", None))
            in_sp = (P("model", None), P("model", None)) + (P(),) * 8
            out_sp = (P(), P("model", None), P("model", None), P("model", None))
            stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32

            def _aot_ag(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_ag, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((ep_sz * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_sz * t_l, 8192), stm_dt, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"ep={ep_sz} t_loc={t_l} sbf16={stream_bf16} imem={imem}"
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


def test_b2_w9_ep8_subn_sbf16_and_ep16_c24k_ilv4_parity_and_aot() -> None:
    """Verify pre-b2-9 EP=8 sub_n=1024 (>2K)/2048 (C16K_SBF16)+p12(32,1024) & EP=16 C24K (non-SBF16) P12/DL/EO2/ILV4."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    assert len(cpu_devs) >= 16, f"need 16 CPU devices for interpret, got {len(cpu_devs)}"

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261259)
    h_dim, he_dim, n_exp = 8192, 4096, 256
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8 = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    for ep_sz, t_loc, stream_bf16 in (
        (8, 2048, True),
        (16, 1536, False),
    ):
        tot_tok = ep_sz * t_loc
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32
        attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(stm_dt)
        in_sp = (P("model", None), P("model", None)) + (P(),) * 8
        out_sp = (P(), P("model", None), P("model", None), P("model", None))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _tl=t_loc, _sb=stream_bf16):
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(_tl * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"EP={ep_sz} t_loc={t_loc} sbf16={stream_bf16} shard {s_i} hs mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm, np.float32) - np.asarray(c_sm, np.float32)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        for topo_name, ep_sz, t_l, stream_bf16 in (
            ("tpu7x=2x2x1", 8, 2048, True),
            ("tpu7x=2x2x1", 8, 3072, False),
            ("tpu7x=2x2x1", 8, 4096, False),
            ("tpu7x=2x2x2", 16, 1280, True),
            ("tpu7x=2x2x2", 16, 1536, False),
            ("tpu7x=2x2x2", 16, 1536, True),
        ):
            aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(ep_sz), ("model",))
            sh_r = NamedSharding(aot_mesh, P())
            sh_m2 = NamedSharding(aot_mesh, P("model", None))
            in_sp = (P("model", None), P("model", None)) + (P(),) * 8
            out_sp = (P(), P("model", None), P("model", None), P("model", None))
            stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32

            def _aot_ag(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_ag, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((ep_sz * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((ep_sz * t_l, 8192), stm_dt, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"ep={ep_sz} t_loc={t_l} sbf16={stream_bf16} imem={imem}"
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


def test_b2_w11_ep16_ag4_wp_async_and_q128_parity_and_aot() -> None:
    """Verify EP=16 num_steps=4 AG16, num_steps<=8 4-slab async wpool + ILV4/EO2, and num_steps>=12 q128x4096."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    cpu_devs = jax.devices("cpu")
    assert len(cpu_devs) >= 16, f"need 16 CPU devices for interpret, got {len(cpu_devs)}"

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(20261261)
    h_dim, he_dim, n_exp = 8192, 4096, 256
    a_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    b_attn = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    pffn_w = jnp.array(rng.uniform(0.6, 1.4, (h_dim,)).astype(np.float32))
    w_r = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    bias = jnp.array((rng.standard_normal((n_exp,)) * 0.1).astype(np.float32))
    wp_fp8_2d = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_fp8_3d = jnp.array((rng.standard_normal((3, h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wp_sc = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32))
    pe_w = jnp.array(rng.uniform(0.6, 1.4, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

    for t_loc, stream_bf16, use_3d in (
        (512, False, False),
        (512, True, True),
        (1024, True, True),
        (1536, False, False),
    ):
        ep_sz = 16
        tot_tok = ep_sz * t_loc
        mesh = Mesh(np.array(cpu_devs[:ep_sz]), ("model",))
        stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32
        attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.2).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(stm_dt)
        wp_arg = wp_fp8_3d if use_3d else wp_fp8_2d
        wp_idx_arg = jnp.asarray(1, dtype=jnp.int32)
        in_sp = (P("model", None), P("model", None)) + (P(),) * (9 if use_3d else 8)
        out_sp = (P(), P("model", None), P("model", None), P("model", None))

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.object(pl, "pallas_call", _nan_interp),
            patch.dict(os.environ, _B2_AG_ENV),
        ):
            def _ref_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, *extra, _tl=t_loc, _sb=stream_bf16):
                w_idx = extra[0] if extra else None
                fp8_l, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, wpool_layer_idx=w_idx,
                )
                hs_ag = jax.lax.all_gather(
                    fp8_l.reshape(_tl * 32, 128)[None, ...],
                    axis_name="model", axis=0, tiled=True,
                ).reshape(tot_tok, 32, 128)
                return hs_ag, smid, tk_u, tk_w

            def _cand_body(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, *extra, _sb=stream_bf16):
                w_idx = extra[0] if extra else None
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                    wpool_layer_idx=w_idx,
                )
                return hs_ag, smid, tk_u, tk_w

            call_args = (attn, stream, a_attn, b_attn, pffn_w, w_r, bias, wp_arg, wp_sc, pe_w)
            if use_3d:
                call_args = call_args + (wp_idx_arg,)
            r_hs, r_sm, r_id, r_tw = jax.jit(
                jax.shard_map(_ref_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*call_args)
            c_hs, c_sm, c_id, c_tw = jax.jit(
                jax.shard_map(_cand_body, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*call_args)

            r_u8 = np.asarray(jax.lax.bitcast_convert_type(r_hs, jnp.uint8))
            for s_i, sh in enumerate(c_hs.addressable_shards):
                c_u8 = np.asarray(jax.lax.bitcast_convert_type(sh.data, jnp.uint8))
                assert int(np.sum(r_u8 != c_u8)) == 0, f"t_loc={t_loc} sbf16={stream_bf16} 3d={use_3d} shard {s_i} mismatch"
            assert float(np.max(np.abs(np.asarray(r_sm, np.float32) - np.asarray(c_sm, np.float32)))) == 0.0
            assert int(np.sum(np.asarray(r_id) != np.asarray(c_id))) == 0
            assert float(np.max(np.abs(np.asarray(r_tw, np.float32) - np.asarray(c_tw, np.float32)))) == 0.0
        jax.clear_caches()
        gc.collect()

    sd = jax.ShapeDtypeStruct
    with (
        patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
        patch.dict(os.environ, _B2_AG_ENV),
    ):
        aot_mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices).reshape(16), ("model",))
        sh_r = NamedSharding(aot_mesh, P())
        sh_m2 = NamedSharding(aot_mesh, P("model", None))
        in_sp = (P("model", None), P("model", None)) + (P(),) * 9
        out_sp = (P(), P("model", None), P("model", None), P("model", None))
        for t_l, stream_bf16 in (
            (512, False),
            (512, True),
            (768, False),
            (1024, False),
            (1024, True),
            (1536, False),
            (2048, False),
        ):
            stm_dt = jnp.bfloat16 if stream_bf16 else jnp.float32

            def _aot_ag(att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe, wp_i, _sb=stream_bf16):
                hs_ag, _, smid, tk_u, tk_w = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    att_s, st_s, aa, ba, pf, wr, bi, wp, wps, pe,
                    router_mode="bf16_pre", fp8_wpool=True, half_idx=None,
                    topk=8, emit_fp8_gmm=True, static_fp8_scale=8.0,
                    static_wpool_fp8_scale=4.0, stream_bf16=_sb, ag_axis_name="model",
                    wpool_layer_idx=wp_i,
                )
                return hs_ag, smid, tk_u, tk_w

            comp = (
                jax.jit(
                    jax.shard_map(_aot_ag, mesh=aot_mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )
                .trace(
                    sd((16 * t_l, 8192), jnp.bfloat16, sharding=sh_m2),
                    sd((16 * t_l, 8192), stm_dt, sharding=sh_m2),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((3, 8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((), jnp.int32, sharding=sh_r),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= 2_200_000, f"t_loc={t_l} sbf16={stream_bf16} imem={imem}"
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
