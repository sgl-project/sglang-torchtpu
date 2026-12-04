"""Unit tests for Wave-61 Prefill Kernel D w_pack + Phase 4 1024-step & Entry fused VMEM A2A+RMSNorm."""

import ast
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


def test_pre_dcomb_and_entry_module_invariants() -> None:
    """Verify valid AST and zero raw os.environ additions on kernel_d.py and entry_exit.py."""
    root = Path(__file__).resolve().parents[5] / "sglang_tpu" / "muse_prefill_kernels"
    for rel in (
        "moe_bridge_kernels/kernel_d.py",
        "attn_kernels/entry_exit.py",
    ):
        p = root / rel
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
        assert "os.environ" not in src, f"Raw os.environ forbidden in {rel}"
        if rel == "attn_kernels/entry_exit.py":
            # Keep Entry Pallas collective_ids disjoint from fp8_lm_head_fused (11..22),
            # decode_collective_bridges_w8 (40..115), and kernel_a3 (10..265).
            assert "collective_id=21 " not in src
            assert "collective_id=22 " not in src
            assert "collective_id=300 " in src
            assert "collective_id=301 " in src


def test_kernel_d_wpack_p4_1024_interpret_and_hlo_aot() -> None:
    """Verify Kernel D use_wpack + Phase 4 1024-col step: 0-ULP Interpret parity, partial rows, zero external HLO mul/eye, and TPU7x IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import SingleDeviceSharding

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026)

    def _run_case(cs: int, *, sfp8: str, tw_dtype, row_start: int = 0, num_rows: int | None = None, use_zs: bool = False):
        m_rows = max(cs * 8 + 64, 128)
        o3d = jnp.asarray((rng.standard_normal((m_rows, 32, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)
        invp = jnp.asarray(rng.integers(0, m_rows, size=(cs, 8), dtype=np.int32))
        tw = jnp.asarray(rng.uniform(0.05, 0.5, size=(cs, 8)).astype(np.float32), tw_dtype)
        smid = jnp.asarray(rng.standard_normal((cs, 8192)).astype(np.float32))
        wunp = jnp.asarray((rng.standard_normal((4096, 8192)) * 0.03).astype(np.float32), jnp.float8_e4m3fn)
        v_sc = jnp.asarray(rng.uniform(0.2, 0.8, size=(8192,)).astype(np.float32))
        v_nw = jnp.asarray(rng.uniform(0.5, 1.5, size=(8192,)).astype(np.float32))
        v_a = jnp.asarray(rng.uniform(0.8, 1.2, size=(8192,)).astype(np.float32))
        v_b = jnp.asarray(rng.uniform(0.3, 0.9, size=(8192,)).astype(np.float32))
        s_init_ref = jnp.zeros((cs, 8192), jnp.float32) if num_rows is not None else None
        s_init_got = jnp.zeros((cs, 8192), jnp.float32) if num_rows is not None else None

        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": sfp8,
        }
        with patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1"}):
            with pltpu.force_tpu_interpret_mode(ip):
                got_ns, got_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    row_start=row_start,
                    num_rows=num_rows,
                    stream_out=s_init_got,
                    zero_spill=use_zs,
                    emit_static_fp8_attn_in=True,
                    scrub_mxu_nan=False,
                )
        # Compare against non-wpack / zero_spill baseline with matching tok_tile (256-col Phase 3 order)
        ref_env = {**base_env, "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1"}
        if cs >= 128:
            ref_env["SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE"] = "0"
        with patch.dict(os.environ, ref_env):
            with pltpu.force_tpu_interpret_mode(ip):
                ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    row_start=row_start,
                    num_rows=num_rows,
                    stream_out=s_init_ref,
                    zero_spill=True,
                    emit_static_fp8_attn_in=True,
                    scrub_mxu_nan=False,
                )
        sl = slice(row_start, row_start + (cs if num_rows is None else num_rows))
        assert np.array_equal(np.asarray(got_ns)[sl], np.asarray(ref_ns)[sl])
        assert np.array_equal(
            np.asarray(got_ni.astype(jnp.float32)),
            np.asarray(ref_ni.astype(jnp.float32)),
        )

    # Full cs=512 (t128, _d_4slab_kernel) in both bf16 and f32 weights + static-fp8=6.0 & 0.0
    _run_case(512, sfp8="6.0", tw_dtype=jnp.bfloat16)
    _run_case(512, sfp8="6.0", tw_dtype=jnp.float32)
    _run_case(512, sfp8="0.0", tw_dtype=jnp.bfloat16)
    # Partial rows (row_start=512, num_rows=512, stream_out alias)
    _run_case(1024, sfp8="6.0", tw_dtype=jnp.bfloat16, row_start=512, num_rows=512)
    # Zero-spill t128 (cs=256) & small cs=64 guard (use_wpack=False)
    _run_case(256, sfp8="6.0", tw_dtype=jnp.bfloat16, use_zs=True)
    _run_case(64, sfp8="6.0", tw_dtype=jnp.bfloat16, use_zs=True)

    # Verify pallas_combine_unpool_residual_nextnorm_4slab emits 0 external weight multiply ops & fits TPU7x IMEM.
    sd = jax.ShapeDtypeStruct
    kd_live_env = {
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
    }
    try:
        with patch.dict(os.environ, kd_live_env):
            topo_d = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            shd_d = SingleDeviceSharding(topo_d.devices[0])
            for t_loc in (1536, 2048, 3072):
                m_rows = t_loc * 8 + 128
                low_s4 = (
                    jax.jit(
                        lambda ob, ip_c, tw_in, sm, wu, sc, nw, a, b, nin: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob, ip_c, tw_in, sm, wu, sc, nw, a, b, nin,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=True,
                            scrub_mxu_nan=False,
                        )
                    )
                    .trace(
                        sd((m_rows, 32, 128), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((t_loc, 8), jnp.int32, sharding=shd_d),
                        sd((t_loc, 8), jnp.bfloat16, sharding=shd_d),
                        sd((t_loc, 8192), jnp.float32, sharding=shd_d),
                        sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                        sd((8192,), jnp.float32, sharding=shd_d),
                    )
                    .lower()
                )
                hlo_txt = low_s4.as_text("stablehlo")
                assert "pallas_d_combine_unpool_4slab_t128" in hlo_txt
                # Ensure no top-level stablehlo.multiply remains outside custom_call/pallas_call
                top_muls = [ln for ln in hlo_txt.splitlines() if "stablehlo.multiply" in ln]
                assert not top_muls, f"Unexpected external multiply ops in stage4: {top_muls}"
                comp = low_s4.compile()
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem <= 1_960_000, f"t_loc={t_loc} imem={imem}"
    finally:
        jax.clear_caches()


def test_entry_fused_vmem_interpret_and_aot() -> None:
    """Verify sp_entry_col_a2a fused VMEM A2A+RMSNorm: 8-dev Interpret 0-race/0-ULP vs aa2a & TP=8/16 AOT IMEM."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit

    cpu_devs = jax.devices("cpu")
    for tp_n in (8, 16):
        if len(cpu_devs) < tp_n:
            continue
        mesh_cpu = Mesh(np.array(cpu_devs[:tp_n]), ("model",))
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(77 + tp_n)
        vocab, h_col = 256, 8192 // tp_n
        emb_col = jnp.asarray((rng.standard_normal((vocab, tp_n * h_col)) * 0.1).astype(np.float32), jnp.bfloat16)

        def _ref_aa2a(i_full, e_col, *, start_is_zero: bool):
            valid = (i_full >= 0) & (i_full < vocab)
            safe_ids = jnp.where(valid, i_full, 0)
            ec = jnp.where(valid[:, None], e_col[safe_ids], jnp.bfloat16(0.0))
            tp_deg = 8192 // h_col
            t_sh = i_full.shape[0] // tp_deg
            r3d = entry_exit.pallas_async_all_to_all_entry(ec.reshape(tp_deg, t_sh, h_col), tp_axis="model")
            esh = jnp.swapaxes(r3d, 0, 1).reshape(t_sh, 8192)
            nrm = entry_exit.pallas_embed_rmsnorm_bf16(esh)
            if start_is_zero:
                return nrm.astype(jnp.float32).reshape(i_full.shape[0], h_col)
            return jax.lax.all_gather(nrm, axis_name="model", axis=0, tiled=True).astype(jnp.float32)

        t_cases = (tp_n * 64, tp_n * 128, tp_n * 256) if tp_n == 16 else (512, 1024, 2048, 3072, 4096)
        for t_tot in t_cases:
            ids_np = rng.integers(0, vocab, size=(t_tot,), dtype=np.int32)
            ids_np[0] = -1
            ids_np[-1] = vocab + 5
            ids = jnp.asarray(ids_np)
            for s0 in (True, False):
                out_sp = P("model", None) if s0 else P()
                with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"}):
                    with pltpu.force_tpu_interpret_mode(ip):
                        got = jax.jit(
                            jax.shard_map(
                                lambda x, e: entry_exit.sp_entry_col_a2a(
                                    x, e, org_vocab_size=vocab, start_is_zero=s0, tp_axis="model"
                                ),
                                mesh=mesh_cpu,
                                in_specs=(P(), P(None, "model")),
                                out_specs=out_sp,
                                check_vma=False,
                            )
                        )(ids, emb_col)
                        ref = jax.jit(
                            jax.shard_map(
                                lambda x, e: _ref_aa2a(x, e, start_is_zero=s0),
                                mesh=mesh_cpu,
                                in_specs=(P(), P(None, "model")),
                                out_specs=out_sp,
                                check_vma=False,
                            )
                        )(ids, emb_col)
                assert np.max(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32))) == 0.0

    # TPU7x AOT compile & HLO verification across TP=8 (2x2x1) & TP=16 (2x2x2)
    try:
        for topo_name, tp_ws, t_list in (
            ("tpu7x=2x2x1", 8, (2048, 8192, 16384, 24576)),
            ("tpu7x=2x2x2", 16, (8192, 24576, 32768)),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices[:tp_ws]), ("model",))
            h_col = 8192 // tp_ws
            for t_tot in t_list:
                with patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"}):
                    low = (
                        jax.jit(
                            jax.shard_map(
                                lambda x, e: entry_exit.sp_entry_col_a2a(
                                    x, e, org_vocab_size=202048, start_is_zero=True, tp_axis="model"
                                ),
                                mesh=mesh,
                                in_specs=(P(), P(None, "model")),
                                out_specs=P("model", None),
                                check_vma=False,
                            )
                        )
                        .trace(
                            jax.ShapeDtypeStruct((t_tot,), jnp.int32),
                            jax.ShapeDtypeStruct((202048, 8192), jnp.bfloat16),
                        )
                        .lower()
                    )
                    hlo = low.as_text("stablehlo")
                    assert "pallas_embed_rmsnorm_bf16_a2a_tm128" in hlo
                    comp = low.compile()
                    imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                    assert 0 < imem <= 2_500_000, f"{topo_name} T={t_tot} h_col={h_col} imem={imem}"
    finally:
        jax.clear_caches()
