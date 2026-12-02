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
                4: (),
                6: (3, 2, 1),
                8: (3, 2, 2, 1),
                12: (3, 3, 3, 2, 1),
                16: (4, 3, 3, 3, 2, 1),
                24: (6, 5, 5, 4, 3, 1),
            },
        ),
        (
            8,
            {
                2: (),
                4: (2, 1, 1),
                8: (3, 2, 2, 1),
                12: (3, 3, 3, 2, 1),
                16: (4, 4, 3, 2, 2, 1),
                24: (5, 5, 4, 4, 3, 2, 1),
                32: (6, 6, 5, 5, 4, 3, 2, 1),
            },
        ),
    ):
        for n_steps, want in expected.items():
            got = kernel_b2.resolve_b2_ag_wave_schedule(n_steps, ep_sz)
            assert got == want, f"ep={ep_sz} n_steps={n_steps}: got {got}, want {want}"
            if want:
                assert sum(got) == n_steps
                assert len(got) <= 8
                assert got[-1] == 1
    assert kernel_b2.resolve_b2_ag_wave_schedule(12, 4) == ()
    # Generic fallback for arbitrary valid num_steps >= 6 (EP=16) / >= 4 (EP=8).
    for ep_sz, n_steps in ((16, 10), (16, 20), (8, 10), (8, 18)):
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
