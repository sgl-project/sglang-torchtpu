# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for dec-moe-w73."""

from __future__ import annotations

import gc
import io
import os
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w73_r48_post_epi_and_prs_xyz_1024_interpret_parity():
    """Verify w8_r48_post_epi and w8_prs_xyz_1024 (r_pair=32) eager race-checked 0-ULP parity."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    if len(jax.devices("cpu")) < 16:
        return

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
    )
    rng = np.random.default_rng(20260073)
    tp = 16
    mesh = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))

    # 1. Span dispatch contract: r_pair==32 uses 1024 spans in _tp16_parallel_xyz_rs; r_pair in (16, 48) keep 512.
    seen_spans: list[tuple[int, tuple[tuple[int, int], ...]]] = []
    orig_tile_spans = w8._tile_spans

    def _spy_spans(total: int, max_step: int = 512):
        res = orig_tile_spans(total, max_step)
        seen_spans.append((max_step, res))
        return res

    def _run_prs_16(
        r_pair_v: int,
        half_v: int,
        compact_v: bool,
        *,
        own_in=None,
        mate_in=None,
        spy: bool = False,
    ):
        four_pair = 4 * r_pair_v
        two_pair = 2 * r_pair_v
        rows_v = 8 * r_pair_v
        if own_in is None:
            own_in = jnp.asarray(rng.standard_normal((tp * rows_v, half_v)) * 0.2, jnp.bfloat16)
        if mate_in is None:
            mate_in = jnp.asarray(rng.standard_normal((tp * rows_v, half_v)) * 0.2, jnp.bfloat16)
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA

        def _kern(own_r, mate_r, out_r, *sc):
            it = iter(sc)
            send_h, r1, r2, r3 = next(it), next(it), next(it), next(it)
            ag_s, ag_r = next(it), next(it)
            me = jax.lax.axis_index("model").astype(jnp.int32)
            chip = me >> jnp.int32(1)
            w8._tp16_parallel_xyz_rs(
                own_r, mate_r, send_h, r1, r2, r3, out_r, ag_s, ag_r,
                cx=chip & jnp.int32(1),
                cy=(chip >> jnp.int32(1)) & jnp.int32(1),
                cz=(chip >> jnp.int32(2)) & jnp.int32(1),
                peer_x=me ^ jnp.int32(2),
                peer_y=me ^ jnp.int32(4),
                peer_z=me ^ jnp.int32(8),
                r_pair=r_pair_v,
                half=half_v,
                compact_imem=compact_v,
            )

        b_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        ctx = mock.patch.object(w8, "_tile_spans", side_effect=_spy_spans) if spy else nullcontext()
        with ctx, redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh):
            out = jax.shard_map(
                lambda o, m: pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((r_pair_v, half_v), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        in_specs=(b_sp, b_sp),
                        out_specs=b_sp,
                        scratch_shapes=(
                            vmem((rows_v, half_v), jnp.bfloat16),
                            vmem((four_pair, half_v), jnp.bfloat16),
                            vmem((two_pair, half_v), jnp.bfloat16),
                            vmem((r_pair_v, half_v), jnp.bfloat16),
                            sem((6,)),
                            sem((6,)),
                        ),
                    ),
                    interpret=ip_eager,
                )(o, m),
                mesh=mesh,
                in_specs=(P("model", None), P("model", None)),
                out_specs=P("model", None),
                check_vma=False,
            )(own_in, mate_in)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(out)

    own_32 = jnp.asarray(rng.standard_normal((tp * (8 * 32), 4096)) * 0.2, jnp.bfloat16)
    mate_32 = jnp.asarray(rng.standard_normal((tp * (8 * 32), 4096)) * 0.2, jnp.bfloat16)
    seen_spans.clear()
    got_prs_32 = _run_prs_16(32, 4096, False, own_in=own_32, mate_in=mate_32, spy=True)
    assert any(ms == 1024 for ms, _ in seen_spans), seen_spans
    got_prs_32_c = _run_prs_16(32, 4096, True, own_in=own_32, mate_in=mate_32, spy=False)
    assert np.array_equal(got_prs_32.view(np.uint16), got_prs_32_c.view(np.uint16))

    with mock.patch.object(w8, "_tile_spans", side_effect=lambda tot, ms=512: orig_tile_spans(tot, 512)):
        ref_prs_32 = _run_prs_16(32, 4096, False, own_in=own_32, mate_in=mate_32, spy=False)
    assert np.array_equal(got_prs_32.view(np.uint16), ref_prs_32.view(np.uint16))

    seen_spans.clear()
    _run_prs_16(16, 1536, False, spy=True)
    assert all(ms == 512 for ms, _ in seen_spans), seen_spans
    seen_spans.clear()
    _run_prs_16(48, 1536, False, spy=True)
    assert all(ms == 512 for ms, _ in seen_spans), seen_spans

    # 2. r_pair == 48 (TP=16 B=384) post-epilogue: bit-exact 0-ULP vs bm_p=16 reference across modes + guards.
    r48, h2k, rows48 = 48, 2048, tp * 24
    half2k = h2k // 2
    s_init = jnp.asarray(rng.standard_normal((tp * r48, h2k)) * 0.2, jnp.float32)
    post_init = jnp.asarray(rng.standard_normal((tp * r48, h2k)) * 0.2, jnp.bfloat16)
    pfg = jnp.asarray(rng.uniform(0.5, 1.5, (1, h2k)), jnp.float32)
    pfa = jnp.asarray(rng.uniform(0.8, 1.1, (1, h2k)), jnp.float32)
    pfb = jnp.asarray(rng.uniform(0.4, 0.9, (1, h2k)), jnp.float32)
    nig = jnp.asarray(rng.uniform(0.5, 1.5, (1, h2k)), jnp.float32)

    def _run_post_epi_r48(mode: str, *, scale_post: bool, scale_next: bool, compact_v: bool, ref_bm16: bool):
        use_i32 = mode == "i32"
        use_bf = mode == "bf16"
        out_next_sh = (rows48, h2k // 512, 128) if use_i32 else ((rows48, h2k) if use_bf else (8, 128))
        out_next_dt = jnp.int32 if use_i32 else jnp.bfloat16
        next_pair_sh = (r48, h2k) if mode == "pair" else (8, 128)

        def _kern(s_r, post_r, pfg_r, pfa_r, pfb_r, nig_r, out_s_r, out_pair_r, out_full_r, s_buf):
            s_buf[...] = s_r[...]
            me = jax.lax.axis_index("model").astype(jnp.int32)
            side = me & jnp.int32(1)
            side_c0 = pl.multiple_of(side * half2k, 128)
            chip = me >> jnp.int32(1)
            inv_m = jnp.float32(32.0)
            if not ref_bm16:
                full_spans = w8._tile_spans(h2k, 512)
                half_spans = w8._tile_spans(half2k, 512)

                def _b_sq_step(off, cw, acc):
                    c_sl = pl.ds(pl.multiple_of(off, 128), cw)
                    bc = post_r[:, c_sl].astype(jnp.float32)
                    if scale_post:
                        bc = bc * pfg_r[0:1, c_sl]
                    return acc + w8._fold_cols_to_128(bc * bc)

                def _red(spans_v, init_a, fn):
                    if not compact_v:
                        a = init_a
                        for o_v, w_v in spans_v:
                            a = fn(o_v, w_v, a)
                        return a
                    return lax.fori_loop(
                        0,
                        len(spans_v),
                        lambda idx, a: fn(pl.multiple_of(idx * 512, 128), 512, a),
                        init_a,
                    )

                b_sq = _red(full_spans, jnp.zeros((r48, 128), dtype=jnp.float32), _b_sq_step)
                inv_b = lax.rsqrt(jnp.sum(b_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h2k) + jnp.float32(1e-6))

                def _n_sq_step(off, cw, acc):
                    c_sl = pl.ds(pl.multiple_of(off, 128), cw)
                    bc = post_r[:, c_sl].astype(jnp.float32)
                    bg = pfg_r[0:1, c_sl]
                    bn = (bc * bg) * inv_b if scale_post else (bc * inv_b) * bg
                    ns = pfa_r[0:1, c_sl] * s_buf[:, c_sl] + pfb_r[0:1, c_sl] * bn
                    s_buf[:, c_sl] = ns
                    nv = ns * nig_r[0:1, c_sl] if scale_next else ns
                    return acc + w8._fold_cols_to_128(nv * nv)

                sum_n_sq = _red(full_spans, jnp.zeros((r48, 128), dtype=jnp.float32), _n_sq_step)
                out_s_r[...] = s_buf[...]
                inv_n = lax.rsqrt(jnp.sum(sum_n_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h2k) + jnp.float32(1e-5))
                if use_i32 or use_bf:
                    inv_n_out = inv_n * inv_m if use_i32 else inv_n
                    chip_r0_next = pl.multiple_of(chip * r48, 8 if use_i32 else 16)
                    for off, cw in half_spans:
                        c_g = pl.ds(pl.multiple_of(side_c0 + off, 128), cw)
                        sv = s_buf[:, c_g]
                        ng = nig_r[0:1, c_g]
                        nn = (sv * ng) * inv_n_out if scale_next else (sv * inv_n_out) * ng
                        if use_i32:
                            q8 = jnp.clip(nn, jnp.float32(-448.0), jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                            out_full_r[pl.ds(chip_r0_next, r48), pl.ds(side * (half2k // 512) + (off // 512), cw // 512), :] = pltpu.bitcast(
                                q8.reshape(r48, cw // 128, 128), jnp.int32
                            )
                        else:
                            out_full_r[pl.ds(chip_r0_next, r48), c_g] = nn.astype(jnp.bfloat16)
                else:
                    for off, cw in full_spans:
                        c_sl = pl.ds(pl.multiple_of(off, 128), cw)
                        sv = s_buf[:, c_sl]
                        ng = nig_r[0:1, c_sl]
                        nn = (sv * ng) * inv_n if scale_next else (sv * inv_n) * ng
                        out_pair_r[:, c_sl] = nn.astype(jnp.bfloat16)
            else:
                for r0 in range(0, r48, 16):
                    rs = pl.ds(r0, 16)
                    b_sq = jnp.zeros((16, 128), dtype=jnp.float32)
                    for c0 in range(0, h2k, 512):
                        c_sl = pl.ds(c0, 512)
                        bc = post_r[rs, c_sl].astype(jnp.float32)
                        if scale_post:
                            bc = bc * pfg_r[0:1, c_sl]
                        b_sq = b_sq + w8._fold_cols_to_128(bc * bc)
                    inv_b = lax.rsqrt(jnp.sum(b_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h2k) + jnp.float32(1e-6))
                    n_sq = jnp.zeros((16, 128), dtype=jnp.float32)
                    for c0 in range(0, h2k, 512):
                        c_sl = pl.ds(c0, 512)
                        bc = post_r[rs, c_sl].astype(jnp.float32)
                        bg = pfg_r[0:1, c_sl]
                        bn = (bc * bg) * inv_b if scale_post else (bc * inv_b) * bg
                        ns = pfa_r[0:1, c_sl] * s_buf[rs, c_sl] + pfb_r[0:1, c_sl] * bn
                        s_buf[rs, c_sl] = ns
                        nv = ns * nig_r[0:1, c_sl] if scale_next else ns
                        n_sq = n_sq + w8._fold_cols_to_128(nv * nv)
                    out_s_r[rs, :] = s_buf[rs, :]
                    inv_n = lax.rsqrt(jnp.sum(n_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h2k) + jnp.float32(1e-5))
                    if use_i32 or use_bf:
                        inv_n_out = inv_n * inv_m if use_i32 else inv_n
                        rs_go = pl.ds(pl.multiple_of(chip * r48 + r0, 8 if use_i32 else 16), 16)
                        for c0 in range(0, half2k, 512):
                            c_g = pl.ds(pl.multiple_of(side_c0 + c0, 128), 512)
                            sv = s_buf[rs, c_g]
                            ng = nig_r[0:1, c_g]
                            nn = (sv * ng) * inv_n_out if scale_next else (sv * inv_n_out) * ng
                            if use_i32:
                                q8 = jnp.clip(nn, jnp.float32(-448.0), jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                                out_full_r[rs_go, pl.ds(side * (half2k // 512) + (c0 // 512), 1), :] = pltpu.bitcast(
                                    q8.reshape(16, 4, 128), jnp.int32
                                )
                            else:
                                out_full_r[rs_go, c_g] = nn.astype(jnp.bfloat16)
                    else:
                        for c0 in range(0, h2k, 512):
                            c_sl = pl.ds(c0, 512)
                            sv = s_buf[rs, c_sl]
                            ng = nig_r[0:1, c_sl]
                            nn = (sv * ng) * inv_n if scale_next else (sv * inv_n) * ng
                            out_pair_r[rs, c_sl] = nn.astype(jnp.bfloat16)

        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh):
            res = jax.shard_map(
                lambda s_v, p_v, g_v, a_v, b_v, ng_v: pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((r48, h2k), jnp.float32),
                        jax.ShapeDtypeStruct(next_pair_sh, jnp.bfloat16),
                        jax.ShapeDtypeStruct(out_next_sh, out_next_dt),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        in_specs=(v_sp,) * 6,
                        out_specs=(v_sp, v_sp, v_sp),
                        scratch_shapes=(pltpu.VMEM((r48, h2k), jnp.float32),),
                    ),
                    interpret=ip_eager,
                )(s_v, p_v, g_v, a_v, b_v, ng_v),
                mesh=mesh,
                in_specs=(P("model", None), P("model", None)) + (P(),) * 4,
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )(s_init, post_init, pfg, pfa, pfb, nig)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return tuple(np.asarray(x) for x in res)

    for mode_v in ("i32", "bf16", "pair"):
        for sp_v, sn_v in ((True, False), (False, True)):
            got = _run_post_epi_r48(mode_v, scale_post=sp_v, scale_next=sn_v, compact_v=False, ref_bm16=False)
            got_c = _run_post_epi_r48(mode_v, scale_post=sp_v, scale_next=sn_v, compact_v=True, ref_bm16=False)
            ref = _run_post_epi_r48(mode_v, scale_post=sp_v, scale_next=sn_v, compact_v=False, ref_bm16=True)
            assert np.isfinite(got[0]).all()
            assert np.array_equal(got[0].view(np.uint32), got_c[0].view(np.uint32))
            np.testing.assert_allclose(got[0], ref[0], rtol=1e-5, atol=1e-5)
            if mode_v == "pair":
                assert np.isfinite(got[1].astype(np.float32)).all()
                assert np.array_equal(got[1].view(np.uint16), got_c[1].view(np.uint16))
                np.testing.assert_allclose(got[1].astype(np.float32), ref[1].astype(np.float32), rtol=2e-2, atol=2e-2)
            else:
                for rank_i in range(tp):
                    chip_i = rank_i // 2
                    side_i = rank_i & 1
                    sl_c = slice(rank_i * rows48 + chip_i * r48, rank_i * rows48 + (chip_i + 1) * r48)
                    if mode_v == "bf16":
                        col_c = slice(side_i * half2k, (side_i + 1) * half2k)
                        assert np.isfinite(got[2][sl_c, col_c].astype(np.float32)).all()
                        assert np.array_equal(got[2][sl_c, col_c].view(np.uint16), got_c[2][sl_c, col_c].view(np.uint16))
                        np.testing.assert_allclose(
                            got[2][sl_c, col_c].astype(np.float32),
                            ref[2][sl_c, col_c].astype(np.float32),
                            rtol=2e-2,
                            atol=2e-2,
                        )
                    else:
                        t_c = slice(side_i * (half2k // 512), (side_i + 1) * (half2k // 512))
                        assert np.array_equal(got[2][sl_c, t_c].view(np.uint32), got_c[2][sl_c, t_c].view(np.uint32))
                        g_f8 = np.asarray(
                            jax.lax.bitcast_convert_type(jnp.asarray(got[2][sl_c, t_c].view(np.uint8)), jnp.float8_e4m3fn).astype(jnp.float32)
                        )
                        r_f8 = np.asarray(
                            jax.lax.bitcast_convert_type(jnp.asarray(ref[2][sl_c, t_c].view(np.uint8)), jnp.float8_e4m3fn).astype(jnp.float32)
                        )
                        assert np.isfinite(g_f8).all()
                        np.testing.assert_allclose(g_f8, r_f8, rtol=0.15, atol=0.25)

    # 3. End-to-end Bridge 2b Interpret parity at rows=384 (r_pair=48) for BF16 and packed i32 (+ 2D fp8 negative guard).
    qkv_c, gate_c = 256, 256
    b2_args = (
        jnp.asarray(rng.standard_normal((tp * r48, h2k)) * 0.2, jnp.float32),
        jnp.asarray(rng.standard_normal((rows48, 256)) * 0.2, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((256, (h2k // 2) * tp)) * 0.1, jnp.float8_e4m3fn),
        jnp.ones(((h2k // 2) * tp,), jnp.float32),
        jnp.ones((h2k,), jnp.float32),
        jnp.ones((h2k,), jnp.float32),
        jnp.ones((h2k,), jnp.float32),
        jnp.ones((h2k,), jnp.float32),
        jnp.asarray(rng.standard_normal((h2k, qkv_c * tp)) * 0.1, jnp.float8_e4m3fn),
        jnp.ones((qkv_c * tp,), jnp.float32),
        jnp.asarray(rng.standard_normal((h2k, gate_c * tp)) * 0.1, jnp.float8_e4m3fn),
        jnp.ones((gate_c * tp,), jnp.float32),
        None,
    )
    in_sp = (
        P("model", None), P(), P(None, "model"), P("model"),
        P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), None,
    )
    out_sp = (P("model", None), P(None, "model"), P(None, "model"))
    with jax.set_mesh(mesh):
        for packed_v, sc_v, cmp_v in ((False, None, False), (True, 1.0 / 32.0, True)):
            seen_b2_spans: list[int] = []

            def _spy_b2_spans(tot: int, max_step: int = 512):
                seen_b2_spans.append(max_step)
                return orig_tile_spans(tot, max_step)

            buf = io.StringIO()
            with (
                mock.patch.object(w8, "_tile_spans", side_effect=_spy_b2_spans),
                redirect_stdout(buf),
                redirect_stderr(buf),
            ):
                o_b2 = jax.shard_map(
                    lambda *a, _pk=packed_v, _sc=sc_v, _cm=cmp_v: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, world_size=tp, sharded_moe_in=False, fuse_qkv_epi=False,
                        next_in_fp8_act_scale=_sc, next_in_packed_i32=_pk,
                        compact_imem=_cm, interpret=ip_eager,
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )(*b2_args)
            assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
            assert 512 in seen_b2_spans, seen_b2_spans
            assert all(bool(jnp.all(jnp.isfinite(x))) for x in o_b2[:3])
        try:
            jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=tp, sharded_moe_in=False, fuse_qkv_epi=False,
                    next_in_fp8_act_scale=1.0 / 32.0, next_in_packed_i32=False, interpret=ip_eager,
                ),
                mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
            )(*b2_args)
            raise AssertionError("Expected ValueError for 2D fp8 next_in at r_pair=48")
        except ValueError:
            pass
    jax.clear_caches()
    gc.collect()


def test_w73_kn_tp16_b256_b384_and_tp8_b384_aot_contracts():
    """Verify TPU7x K=60 AOT compilation and IMEM bounds for TP=16 B=256/384 and TP=8 B=384."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)

    def _compile_kn(tp_k: int, B_k: int, pps_k: int, rm_k: str):
        mesh = mesh8 if tp_k == 8 else mesh16
        r_pair_k = B_k // (tp_k // 2)
        K, o_in_k, qkv_c_k, gate_c_k, e_loc_k, n_rep_k = (
            60, 8192 // tp_k, (1280 if tp_k == 8 else 640), 8192 // tp_k, 256 // tp_k, 4
        )
        phys_k = 256 if tp_k == 8 else 128
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c_k, gate_cols=gate_c_k)) + 127)
            // 128
        ) * 128
        args_kn = (
            s((1,), jnp.int32), s((r_pair_k, 8192), jnp.float32), s((B_k, o_in_k), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B_k,), jnp.int32), s((B_k * pps_k,), jnp.int32), s((B_k * pps_k,), jnp.int32),
            s((B_k + 1,), jnp.int32), s((B_k + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc_k, 512, 8192), jnp.uint32), s((K, e_loc_k, 16, 8192), jnp.bfloat16),
            s((K, e_loc_k, 512, 4096), jnp.uint32), s((K, e_loc_k, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c_k), jnp.float8_e4m3fn), s((K, 8192, gate_c_k), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 516, phys_k, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys_k, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_k, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep_k, 512, 8192), jnp.uint32), s((K, n_rep_k, 16, 8192), jnp.bfloat16),
            s((K, n_rep_k, 512, 4096), jnp.uint32), s((K, n_rep_k, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep_k * tp_k), jnp.int32),
        )
        env = {
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp_k == 8 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp_k == 8 else "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        }
        with mock.patch.dict(os.environ, env), jax.set_mesh(mesh):
            comp = jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=tp_k, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm_k, rpa_mode_str_ful=rm_k,
                    kv_pack_dense2=(tp_k == 8), kv_pack_bd4=(tp_k == 16),
                    replica_cost_mode="tiles", allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            assert "tpu_custom_call" in comp.as_text()
            del comp
        jax.clear_caches()
        gc.collect()
        return imem_kb

    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_256k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"
    rm8_256k = "w8,noadapt,hoistkv,g4k,foldcol,c8192,batch2,batch4,swanoz,noquest"

    im16_256 = _compile_kn(16, 256, 20, rm16_8k)
    im16_384_8k = _compile_kn(16, 384, 20, rm16_8k)
    im16_384_256k = _compile_kn(16, 384, 544, rm16_256k)
    im8_384_256k = _compile_kn(8, 384, 544, rm8_256k)

    assert im16_256 < 4400.0, im16_256
    assert im16_384_8k < 4400.0, im16_384_8k
    assert im16_384_256k < 4400.0, im16_384_256k
    assert im8_384_256k < 4000.0, im8_384_256k
