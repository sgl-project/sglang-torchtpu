# SPDX-License-Identifier: Apache-2.0
"""Wave-9 pre-gmm-w96 tests:
1. `pack_u16_lhs_pallas` strict 0-ULP Interpret parity across full 32K blocks,
   partial 2K-aligned remainders, and small fallback sizes (0 races).
2. `inter32` + `packed_u16=True` strict 0-ULP Interpret gather parity across
   EP=8 (`tile_m=256`, `tile_m=128`) and EP=16 (`tile_m=256`), Modes 0/1/2,
   even & odd `m_start` / block bases, `compact_inter32`, `half_fast`, and
   parity-hoisted non-inter32 u16 gather (0 races).
3. TPU7x AOT compilation + HLO contract & guard verification across EP=16
   (`M=131K/262K/393K`) and EP=8 (`M=262K`) with `pack_u16_lhs_pallas_` +
   `-u16w-` + `-i32_12`, zero `(N//2, 2)` reshape blowup, and negative guards.
"""

from __future__ import annotations

import gc
import os
from unittest.mock import patch

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def test_w96_pack_u16_lhs_pallas_interpret_0ulp() -> None:
    """Verify pack_u16_lhs_pallas matches XLA u16x2 bitpack + 0 tail bit-for-bit."""
    from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
        pack_u16_lhs_pallas,
    )

    rng = np.random.default_rng(20261211)
    real_pc = pl.pallas_call
    interp_calls: list[str] = []

    def _interp_pc(*args, **kwargs):
        interp_calls.append(str(kwargs.get("name", "")))
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    with (
        jax.default_device(jax.devices("cpu")[0]),
        patch.object(pl, "pallas_call", _interp_pc),
    ):
        for n, expect_pallas in (
            (1024, False),
            (2048, True),
            (6144, True),
            (32768, True),
            (34816, True),
            (65536, True),
        ):
            arr = rng.integers(0, 65536, size=(n,), dtype=np.int32)
            # Inject edge u16 values (0, 1, 32767, 32768, 65535) at even/odd positions.
            edge = np.array([0, 65535, 65535, 0, 32767, 32768, 1, 65534], dtype=np.int32)
            arr[: len(edge)] = edge
            arr[-len(edge) :] = edge[::-1]

            u_ref = arr.astype(np.uint32).reshape(n // 2, 2)
            ref = np.pad(
                ((u_ref[:, 0] & np.uint32(0xFFFF)) | (u_ref[:, 1] << np.uint32(16))).astype(
                    np.int32
                ),
                (0, 1),
            )
            before = len(interp_calls)
            got = np.asarray(pack_u16_lhs_pallas(jnp.asarray(arr), use_pallas=True))
            used_pallas = len(interp_calls) > before
            assert used_pallas is expect_pallas, (
                f"n={n}: expected pallas={expect_pallas}, got {used_pallas}"
            )
            if expect_pallas:
                assert got.shape == (n // 2 + 1024,), f"n={n}: bad shape {got.shape}"
                assert np.all(got[n // 2 :] == 0), f"n={n}: non-zero tail"
            else:
                assert got.shape == (n // 2 + 1,)
            assert np.array_equal(got[: n // 2 + 1], ref), (
                f"n={n}: mismatch at {np.flatnonzero(got[: n // 2 + 1] != ref)[:5]}"
            )


def test_w96_inter32_packed_u16_gather_interpret_0ulp() -> None:
    """Verify packed_u16=True matches packed_u16=False 0-ULP across all gather paths."""
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        _precompute_block_scatter_meta_closed_form,
        _precompute_fused_rs_metadata,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
        MetadataRef,
        dma_gather_gm_start,
        dma_gather_gm_start_half_fast,
        dma_gather_gm_wait,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    rng = np.random.default_rng(20261212)

    def _pack_u16_np(idx: np.ndarray) -> np.ndarray:
        assert len(idx) % 2 == 0
        u = idx.astype(np.uint32).reshape(-1, 2)
        p = ((u[:, 0] & np.uint32(0xFFFF)) | (u[:, 1] << np.uint32(16))).astype(np.int32)
        return np.pad(p, (0, 8))

    def _run_case(
        *,
        ep_sz: int,
        tm: int,
        my_id_v: int,
        cnt_gc: np.ndarray,
        inter32_min_kf: int,
        loc_start: int,
        test_split2: bool,
    ) -> None:
        sz_g = cnt_gc.shape[0]
        rot = [(my_id_v + 1 + c) % ep_sz for c in range(ep_sz)]
        total_tok = ep_sz * 64
        idx_parts = [np.zeros((loc_start,), dtype=np.int32)]
        for g_i in range(sz_g):
            for c_tgt in rot:
                n_r = int(cnt_gc[g_i, c_tgt])
                if n_r > 0:
                    idx_parts.append(
                        (c_tgt * 64 + rng.integers(0, 64, size=(n_r,), dtype=np.int32)).astype(
                            np.int32
                        )
                    )
        loc_cnt = int(cnt_gc.sum())
        tail_pad = 64 + ((loc_start + loc_cnt) % 2)
        idx_parts.append(np.zeros((tail_pad,), dtype=np.int32))
        lhs_idx = np.concatenate(idx_parts, axis=0)
        lhs_u16 = _pack_u16_np(lhs_idx)

        gs_all = np.zeros((ep_sz * sz_g,), dtype=np.int32)
        gs_all[my_id_v * sz_g : (my_id_v + 1) * sz_g] = cnt_gc.sum(axis=1)
        gstart_raw = np.concatenate(
            [
                np.array([loc_start, loc_cnt], dtype=np.int32),
                np.zeros((ep_sz,), dtype=np.int32),
                cnt_gc.reshape(-1),
            ]
        )
        n_slots = sz_g + pl.cdiv(len(lhs_idx), tm) + 2
        with jax.default_device(jax.devices("cpu")[0]):
            fused_meta = np.asarray(
                _precompute_fused_rs_metadata(
                    jnp.asarray(gs_all),
                    jnp.asarray([my_id_v * sz_g], jnp.int32),
                    jnp.asarray(gstart_raw),
                    jnp.asarray(lhs_idx),
                    size_group=sz_g,
                    tile_m=tm,
                    sublane=8,
                    chunk_size=64,
                    num_slots=n_slots,
                )
            )
            bs_meta = np.asarray(
                _precompute_block_scatter_meta_closed_form(
                    jnp.asarray(gs_all),
                    jnp.asarray([my_id_v * sz_g], jnp.int32),
                    jnp.asarray(gstart_raw),
                    size_group=sz_g,
                    tile_m=tm,
                    num_slots=n_slots,
                    ep_size=ep_sz,
                    rotate_rs=True,
                    inter32_min_kf=inter32_min_kf,
                )
            ).reshape(-1)
            n_gm = int(fused_meta[3])
            assert n_gm > 0
            aux = bs_meta[(n_slots + 1) * (3 * ep_sz + 2) :].reshape(n_slots, 1 + ep_sz)
            modes_seen = {int(x) for x in aux[:n_gm, 0]}
            assert {0, 1, 2}.issubset(modes_seen), (
                f"Expected modes 0,1,2 (ep={ep_sz}, tm={tm}), got {modes_seen}"
            )
            gid_v = fused_meta[4 : 4 + n_slots]
            moff_v = fused_meta[4 + n_slots :]
            hs_src = jnp.asarray(
                rng.integers(-60, 60, size=(total_tok, 1, 128), dtype=np.int32),
                jnp.float8_e4m3fn,
            )

            def _exec(mode: str, packed: bool) -> np.ndarray:
                def _gker(lhs_r, gid_r, moff_r, bs_r, hs_r, out_r, buf_r, tidx_r, gsem_r):
                    out_r[...] = jnp.zeros_like(out_r)
                    mref = MetadataRef(gm_id_to_group_id=gid_r, gm_id_to_m_offset=moff_r)

                    def _step(gm_i, _u):
                        buf_r[...] = jnp.zeros_like(buf_r)
                        if mode == "half":
                            for h_i in (0, 1):
                                dma_gather_gm_start_half_fast(
                                    hs_r,
                                    buf_r,
                                    lhs_r,
                                    gsem_r.at[0],
                                    gm_i,
                                    mref,
                                    half=h_i,
                                    divisor=1,
                                    packed_u16=packed,
                                    bs_meta_ref=bs_r,
                                    ep_size=ep_sz,
                                    my_id=jnp.int32(my_id_v),
                                    tile_idx_smem_ref=tidx_r,
                                )
                        elif mode == "plain":
                            dma_gather_gm_start(
                                hs_r,
                                buf_r,
                                lhs_r,
                                gsem_r.at[0],
                                gm_i,
                                mref,
                                divisor=1,
                                packed_u16=packed,
                            )
                        else:
                            dma_gather_gm_start(
                                hs_r,
                                buf_r,
                                lhs_r,
                                gsem_r.at[0],
                                gm_i,
                                mref,
                                divisor=1,
                                packed_u16=packed,
                                bs_meta_ref=bs_r,
                                ep_size=ep_sz,
                                my_id=jnp.int32(my_id_v),
                                tile_idx_smem_ref=tidx_r,
                                compact_inter32=(mode == "compact"),
                            )
                        dma_gather_gm_wait(buf_r, gsem_r.at[0], gm_i, mref)
                        out_r[gm_i, :, :] = buf_r[:, 0, :]
                        return _u

                    lax.fori_loop(0, n_gm, _step, jnp.int32(0))

                with (
                    patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    ),
                    tpu_info_for_cpu_export(),
                ):
                    c_g = pl.pallas_call(
                        _gker,
                        out_shape=jax.ShapeDtypeStruct((n_gm, tm, 128), jnp.float8_e4m3fn),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=4,
                            grid=(1,),
                            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=[
                                pltpu.VMEM((tm, 1, 128), jnp.float8_e4m3fn),
                                pltpu.SMEM((4, tm), jnp.int32),
                                pltpu.SemaphoreType.DMA((1,)),
                            ],
                        ),
                        interpret=pltpu.InterpretParams(
                            detect_races=True, uninitialized_memory="nan"
                        ),
                    )
                    idx_arr = jnp.asarray(lhs_u16 if packed else lhs_idx, jnp.int32)
                    return np.asarray(
                        c_g(
                            idx_arr,
                            jnp.asarray(gid_v, jnp.int32),
                            jnp.asarray(moff_v, jnp.int32),
                            jnp.asarray(bs_meta, jnp.int32),
                            hs_src,
                        )
                    )

            ref_std = _exec("std", packed=False)
            for m_name in ("std", "compact", *(["half"] if test_split2 else [])):
                got_u16 = _exec(m_name, packed=True)
                assert np.array_equal(got_u16, ref_std), (
                    f"inter32 u16 mismatch: ep={ep_sz} tm={tm} start={loc_start} mode={m_name}"
                )
            ref_plain = _exec("plain", packed=False)
            got_plain_u16 = _exec("plain", packed=True)
            assert np.array_equal(got_plain_u16, ref_plain), (
                f"plain u16 parity-hoist mismatch: ep={ep_sz} tm={tm} start={loc_start}"
            )

    # EP=8, tm=256 (blk_m=32) with BOTH even (16) and odd (17) loc_start + odd per-chip counts.
    cnt_ep8_256 = np.array(
        [
            [67, 71, 65, 69, 64, 73, 66, 70],  # inter32 mode 1 + mode 2 tail
            [11, 13, 9, 7, 15, 5, 19, 12],  # mode 0 partial tile
            [33, 35, 32, 34, 31, 36, 33, 37],  # mode 0 spanning 2 tiles
        ],
        dtype=np.int32,
    )
    for ls in (16, 17):
        _run_case(
            ep_sz=8, tm=256, my_id_v=3, cnt_gc=cnt_ep8_256,
            inter32_min_kf=2, loc_start=ls, test_split2=True,
        )

    # EP=16, tm=256 (blk_m=16) with odd loc_start=19.
    cnt_ep16_256 = np.array(
        [
            [35, 33, 37, 34, 32, 39, 33, 35, 36, 33, 38, 34, 35, 33, 37, 34],
            [5, 3, 7, 4, 6, 2, 5, 3, 4, 7, 3, 5, 6, 4, 2, 5],
        ],
        dtype=np.int32,
    )
    _run_case(
        ep_sz=16, tm=256, my_id_v=5, cnt_gc=cnt_ep16_256,
        inter32_min_kf=2, loc_start=19, test_split2=True,
    )

    # EP=8, tm=128 (blk_m=16 -> exercises _full128 & _partial128 under packed_u16=True).
    cnt_ep8_128 = np.array(
        [
            [35, 33, 37, 34, 32, 39, 33, 35],
            [7, 5, 9, 3, 6, 4, 8, 5],
        ],
        dtype=np.int32,
    )
    _run_case(
        ep_sz=8, tm=128, my_id_v=2, cnt_gc=cnt_ep8_128,
        inter32_min_kf=2, loc_start=17, test_split2=False,
    )


def test_w96_u16w_inter32_tpu7x_aot_and_guards() -> None:
    """Verify TPU7x AOT emits pack_u16_lhs_pallas_ + -u16w- + -i32_12 and preserves guards."""
    from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
        gmm_v2_fused_rs,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W4A8_K_CHAIN": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_W2_FP8_CACHE": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "0",
    }

    with (
        patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        try:
            sd = jax.ShapeDtypeStruct
            in_sp_base = (
                P(), P("model"), P("model"), P("model"), P("model"), P("model"), P("model"),
                P(), P(), P(), P("model"), P(), P(),
            )
            cases = (
                # (topo, ep, e_loc, num_tok, u16_s, ext_sc, exp_u16, exp_i32, do_compile)
                ("tpu7x=2x2x2", 16, 22, 16384, "0", False, True, True, True),
                ("tpu7x=2x2x2", 16, 24, 32768, "0", False, True, True, True),
                ("tpu7x=2x2x2", 16, 24, 49152, "0", False, True, True, True),
                ("tpu7x=2x2x1", 8, 38, 32768, "0", False, True, True, True),
                # Negative guard 1: dynamic external LHS scales + u16 keeps inter32 OFF.
                ("tpu7x=2x2x2", 16, 24, 32768, "0", True, True, False, False),
                # Negative guard 2: u16=-1 at EP=16 T=32768 keeps u16 OFF (w46 contract).
                ("tpu7x=2x2x2", 16, 24, 32768, "-1", False, False, False, False),
            )
            for (
                topo_name, ep_sz, e_loc, num_tok, u16_s,
                ext_sc, exp_u16, exp_i32, do_compile,
            ) in cases:
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices), ("model",))
                e_glob = ep_sz * e_loc
                m_tot = num_tok * 8
                hdr_len = 2 + ep_sz + e_loc * ep_sz
                sh_r, sh_m = NamedSharding(mesh, P()), NamedSharding(mesh, P("model"))
                env_map = {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": u16_s}
                if ext_sc:
                    env_map["SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS"] = "0.0"
                    env_map["SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8"] = "1"
                with patch.dict(os.environ, env_map):
                    jax.clear_caches()
                    in_sp = (*in_sp_base, P()) if ext_sc else in_sp_base

                    def _fn(*a, _nt=num_tok, _ep=ep_sz, _ext=ext_sc):
                        h, w1, w1s, w2, w2s, w1gs, w2gs, gs, li, g_st, go, mn, pnw = a[:13]
                        hs_sc = a[13] if _ext else None
                        return gmm_v2_fused_rs(
                            h, w1, w2, gs, li, li,
                            w1_scale=w1s, w2_scale=w2s, w1_global_scale=w1gs, w2_global_scale=w2gs,
                            act_fn="silu", group_offset=go, group_start=g_st, output_size=_nt,
                            topk_indices=jnp.zeros((1,), jnp.int32), ep_size=_ep, ep_axis_name="model",
                            max_num_gm=mn[0], caller_tile_m=256, top_k=8, post_expert_norm_weight=pnw,
                            block_scatter=True,
                            hidden_states_scale=hs_sc,
                            static_fp8_lhs_scale=(0.0 if _ext else 8.0),
                        )

                    specs = [
                        sd((num_tok, 32, 128), jnp.float8_e4m3fn, sharding=sh_r),
                        sd((e_glob, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 8, 8192), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                        sd((e_glob, 8, 4096), jnp.bfloat16, sharding=sh_m),
                        sd((e_glob, 2), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.float32, sharding=sh_m),
                        sd((e_glob,), jnp.int32, sharding=sh_r),
                        sd((m_tot,), jnp.int32, sharding=sh_r),
                        sd((hdr_len,), jnp.int32, sharding=sh_r),
                        sd((ep_sz,), jnp.int32, sharding=sh_m),
                        sd((1,), jnp.int32, sharding=sh_r),
                        sd((4096,), jnp.bfloat16, sharding=sh_r),
                    ]
                    if ext_sc:
                        specs.append(sd((num_tok,), jnp.float32, sharding=sh_r))

                    lowered = (
                        jax.jit(
                            jax.shard_map(
                                _fn,
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=P("model", None, None),
                                check_vma=False,
                            )
                        )
                        .trace(*specs)
                        .lower()
                    )
                    hlo_txt = lowered.as_text("stablehlo")
                    assert ("-u16w" in hlo_txt) is exp_u16, (
                        f"w96 {topo_name} T={num_tok} u16={u16_s} ext={ext_sc}: expected -u16w={exp_u16}"
                    )
                    assert ("-i32_12" in hlo_txt) is exp_i32, (
                        f"w96 {topo_name} T={num_tok} u16={u16_s} ext={ext_sc}: expected -i32_12={exp_i32}"
                    )
                    if exp_u16:
                        assert "pack_u16_lhs_pallas_" in hlo_txt, (
                            f"w96 {topo_name} T={num_tok}: missing pack_u16_lhs_pallas_ in StableHLO"
                        )
                        assert "x2xui32" not in hlo_txt and ",2]" not in hlo_txt, (
                            f"w96 {topo_name} T={num_tok}: legacy (N//2, 2) u16 reshape leaked into HLO"
                        )
                    if do_compile:
                        comp = lowered.compile()
                        imem = int(
                            getattr(
                                comp.memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        assert imem > 0, f"w96 {topo_name} T={num_tok}: invalid imem={imem}"
                        del comp
                    del lowered
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()
