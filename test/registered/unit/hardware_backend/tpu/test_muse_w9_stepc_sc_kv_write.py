# SPDX-License-Identifier: Apache-2.0
"""Unit & TPU7x AOT tests for Step (c) SparseCore KV write offload & wave-batched fallback."""

from unittest import mock

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np


def test_step_c_sc_routing_guards_and_tpu7x_aot_hlo():
    """Verify SC offload vs TC fallback guards, non-collective HLO, zero 1.6GB copy, and AOT."""
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        write_decode_kv_unified_6d_stack_jax,
    )

    f8 = ml_dtypes.float8_e4m3fn
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x4")
    mesh = Mesh(np.array(topo.devices), ("model",))

    class _SCInfo:
        num_cores = 2
        num_subcores = 16
        num_lanes = 16

    class _TpuInfo:
        sparse_core = _SCInfo()
        version = 7
        generation = 7

    def _run_aot(
        B: int,
        t_toks: int,
        *,
        bd4: bool = True,
        d2: bool = False,
        assume_q1: bool = True,
        has_ksum: bool = False,
        phys_override: int | None = None,
        nb_override: int | None = None,
    ):
        n_swa, n_ful, n_stack = 46, 16, 60
        nb = nb_override if nb_override is not None else max(32, B + 8)
        phys = phys_override if phys_override is not None else (256 if d2 else 128)
        pps = 544
        ks_s = jax.ShapeDtypeStruct((n_stack, t_toks, 1, 4, 128), f8)
        e0_s = jax.ShapeDtypeStruct((t_toks, 1, 4, 128), f8)
        e1_s = jax.ShapeDtypeStruct((t_toks, 1, 4, 128), f8)
        cs_s = jax.ShapeDtypeStruct((nb, n_swa, phys, 1, 4, 128), f8)
        cf_s = jax.ShapeDtypeStruct((nb, n_ful, phys, 1, 4, 128), f8)
        kvl_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        pg_s = jax.ShapeDtypeStruct((B * pps,), jnp.int32)
        cq_s = jax.ShapeDtypeStruct((B + 1,), jnp.int32)
        dist_s = jax.ShapeDtypeStruct((3,), jnp.int32)
        sr_s = jax.ShapeDtypeStruct((n_swa + n_ful,), jnp.int32)
        li_s = jax.ShapeDtypeStruct((n_swa + n_ful,), jnp.int32)
        kr_s = jax.ShapeDtypeStruct((nb * n_ful, 4, 256), f8) if has_ksum else None
        in_s = (
            (ks_s, e0_s, e1_s, cs_s, cf_s, kr_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, sr_s, li_s)
            if has_ksum
            else (ks_s, e0_s, e1_s, cs_s, cf_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, sr_s, li_s)
        )
        seen_tc, seen_sc = [], []
        orig_pc, orig_pk = pl.pallas_call, pl.kernel

        def _spy_pc(fn, *a, **kw):
            seen_tc.append(str(kw.get("name", "")))
            return orig_pc(fn, *a, **kw)

        def _spy_pk(fn, *a, **kw):
            seen_sc.append(str(kw.get("name", "")))
            return orig_pk(fn, *a, **kw)

        with (
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pltpu, "get_tpu_info", return_value=_TpuInfo()),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            mock.patch.object(pl, "kernel", side_effect=_spy_pk),
        ):
            if has_ksum:
                comp = jax.jit(
                    jax.shard_map(
                        lambda ks, e0, e1, cs, cf, kr, k, ps, pf, c, ck, d, s, l: write_decode_kv_unified_6d_stack_jax(
                            ks,
                            (e0, e1),
                            cs,
                            cf,
                            k,
                            ps,
                            pf,
                            c,
                            ck,
                            d,
                            s,
                            l,
                            n_swa=n_swa,
                            n_ful=n_ful,
                            kv_pack_dense2=d2,
                            kv_pack_bd4=bd4,
                            assume_decode_q1=assume_q1,
                            k_summary_root=kr,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 14,
                        out_specs=(P(), P(), P()),
                        check_vma=False,
                    ),
                    donate_argnums=(3, 4, 5),
                ).lower(*in_s).compile()
            else:
                comp = jax.jit(
                    jax.shard_map(
                        lambda ks, e0, e1, cs, cf, k, ps, pf, c, ck, d, s, l: write_decode_kv_unified_6d_stack_jax(
                            ks,
                            (e0, e1),
                            cs,
                            cf,
                            k,
                            ps,
                            pf,
                            c,
                            ck,
                            d,
                            s,
                            l,
                            n_swa=n_swa,
                            n_ful=n_ful,
                            kv_pack_dense2=d2,
                            kv_pack_bd4=bd4,
                            assume_decode_q1=assume_q1,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * 13,
                        out_specs=(P(), P()),
                        check_vma=False,
                    ),
                    donate_argnums=(3, 4),
                ).lower(*in_s).compile()
        return comp, seen_tc, seen_sc

    # 1. SC offload targets: B >= 64 with assume_decode_q1=True, has_ksum=False across BD4, Dense2, Unpacked, t_toks != B
    for B, t_toks, bd4, d2, has_ks in (
        (64, 64, True, False, False),
        (128, 128, True, False, False),
        (384, 384, True, False, False),
        (512, 512, True, False, False),
        (384, 512, True, False, False),
        (384, 384, False, True, False),
        (384, 384, False, False, False),
    ):
        comp, seen_tc, seen_sc = _run_aot(B, t_toks, bd4=bd4, d2=d2, has_ksum=has_ks)
        hlo = comp.as_text()
        ms = comp.memory_analysis()
        assert len(seen_sc) == 1 and seen_sc[0].startswith("StepC_write_kv_unified_6d_stack_sc_"), seen_sc
        assert "StepC_write_kv_unified_6d_stack_" in hlo
        assert 'async_execution_thread="sparsecore"' in hlo
        assert "all-gather" not in hlo and "all-reduce" not in hlo
        if not has_ks:
            assert not seen_tc, seen_tc
        # Confirm zero 1.5GB+ KV cache copy in HBM temp buffer (only small src_layers slice)
        assert ms.temp_size_in_bytes < 64 * 1024 * 1024, (B, ms.temp_size_in_bytes)

    # 2. TC fallback guards: B <= 32, assume_decode_q1=False, odd phys_page_size, has_ksum=True
    for B, aq1, phys_ov, has_ks in (
        (32, True, None, False),
        (384, False, None, False),
        (128, True, 127, False),
        (384, True, None, True),
    ):
        comp, seen_tc, seen_sc = _run_aot(
            B, B, assume_q1=aq1, phys_override=phys_ov, has_ksum=has_ks
        )
        assert not seen_sc, (B, aq1, phys_ov, has_ks, seen_sc)
        assert any(n.startswith("StepC_write_kv_unified_6d_stack_") for n in seen_tc), seen_tc

    # 3. >16 GiB per-tensor SparseCore cap falls back cleanly to TC (0-copy, <=16 GiB stays on SC).
    # 6272 * 46 * 128 * 4 * 128 = 18,907,922,432 bytes (~17.61 GiB > 16 GiB).
    for B_lg, nb_lg, expect_sc in (
        (64, 5696, True),   # 5696 * 46 * 65536 = 17,170,432,000 (~15.99 GiB <= 16 GiB)
        (64, 6272, False),  # 17.61 GiB > 16 GiB -> clean TC fallback
        (384, 6272, False),
    ):
        comp, seen_tc, seen_sc = _run_aot(B_lg, B_lg, nb_override=nb_lg)
        if expect_sc:
            assert len(seen_sc) == 1 and not seen_tc, (B_lg, nb_lg, seen_sc, seen_tc)
        else:
            assert not seen_sc, (B_lg, nb_lg, seen_sc)
            assert any(n.startswith("StepC_write_kv_unified_6d_stack_") for n in seen_tc), seen_tc
            assert comp.memory_analysis().temp_size_in_bytes < 64 * 1024 * 1024


def test_step_c_wave_scalar_interpret_0ulp_parity():
    """Verify wave-batched TC fallback & SC dispatch guards under detect_races=True Interpret."""
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_multi_layer_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        write_decode_kv_unified_6d_stack_jax,
    )

    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    f8 = ml_dtypes.float8_e4m3fn
    rng = np.random.default_rng(20261220)
    B, n_swa, n_ful, n_stack, phys, pps = 24, 4, 2, 4, 128, 2
    psize = phys * 4
    nb = B * pps + 4
    kvl_np = np.array(([10, 11, 12, 13, 1, 2, 3, 4] * 3)[:B], dtype=np.int32)
    pg_s = rng.permutation(nb)[: B * pps].astype(np.int32)
    pg_f = rng.permutation(nb)[: B * pps].astype(np.int32)
    cq_np = np.concatenate([[0], np.cumsum([0 if (i % 5 == 2) else 1 for i in range(B)], dtype=np.int32)])
    ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * psize)
    dist = jnp.asarray([B, B, B], dtype=jnp.int32)
    cs = jax.lax.bitcast_convert_type(jnp.full((nb, n_swa, phys, 1, 4, 128), 0x38, np.uint8), f8)
    cf = jax.lax.bitcast_convert_type(jnp.full((nb, n_ful, phys, 1, 4, 128), 0x38, np.uint8), f8)
    ks = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(n_stack, B, 1, 4, 128), dtype=np.uint8)), f8)
    e0 = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(B, 1, 4, 128), dtype=np.uint8)), f8)
    e1 = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(B, 1, 4, 128), dtype=np.uint8)), f8)
    all_kv = tuple(ks[i] for i in range(n_stack)) + (e0, e1)
    src_l = [n_stack, 0, 1, 2, 3, n_stack + 1]

    ref_s = write_decode_kv_multi_layer_jax(
        tuple(all_kv[i] for i in src_l[:n_swa]),
        cs,
        jnp.asarray(kvl_np),
        jnp.asarray(pg_s),
        jnp.asarray(cq_np),
        ckv,
        dist,
        layer_ids=jnp.arange(n_swa, dtype=np.int32),
        kv_pack_bd4=True,
        assume_decode_q1=True,
        interpret=ip,
    )
    ref_f = write_decode_kv_multi_layer_jax(
        tuple(all_kv[i] for i in src_l[n_swa:]),
        cf,
        jnp.asarray(kvl_np),
        jnp.asarray(pg_f),
        jnp.asarray(cq_np),
        ckv,
        dist,
        layer_ids=jnp.arange(n_ful, dtype=np.int32),
        kv_pack_bd4=True,
        assume_decode_q1=True,
        interpret=ip,
    )
    got_s, got_f = write_decode_kv_unified_6d_stack_jax(
        ks,
        (e0, e1),
        cs,
        cf,
        jnp.asarray(kvl_np),
        jnp.asarray(pg_s),
        jnp.asarray(pg_f),
        jnp.asarray(cq_np),
        ckv,
        dist,
        jnp.asarray(src_l, np.int32),
        jnp.asarray(list(range(n_swa)) + list(range(n_ful)), np.int32),
        n_swa=n_swa,
        n_ful=n_ful,
        kv_pack_bd4=True,
        assume_decode_q1=True,
        interpret=ip,
    )
    assert np.array_equal(np.asarray(ref_s).view(np.uint8), np.asarray(got_s).view(np.uint8))
    assert np.array_equal(np.asarray(ref_f).view(np.uint8), np.asarray(got_f).view(np.uint8))
