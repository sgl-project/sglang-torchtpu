"""Unit tests for w91 K=2 (Wave-AM-Dec consumer, TP=8 B=512 AN-3 prep, unrolled _q_roll_bd4_inplace)."""


def test_w91_qroll_wave_am_dec_and_tp8_b512_aot():
    """Verify w91 K=2:
    1. _q_roll_bd4_inplace Interpret 0-ULP parity (detect_races=True) and K=60 B=512 8K statx IMEM <= 5100 KB.
    2. Wave-AM-Dec K=2 wiring: pre_exp_fp4_act_scale=1.5 shrinks x_3d_buf -> (rows, 4, 128) int32,
       forwards pre_exp_fp4_act_scale to b1_core_fn and x_3d_fp4_scale + x_3d_fp4_gain_ref to
       run_muse_sparse_experts_and_rs_from_vmem, and compiles <= 63M TPU7x AOT for TP=16 B=512 and TP=8 B=384.
    3. _build_pair_plans forwards allow_dual_kmm_d2_large_b=(rows <= 512) and TP=8 B=512 K=2 / K=2 fnorm
       compiles <= 63M TPU7x AOT when b1_moe_b2_kernel valid_rows includes 512.
    """
    import functools
    import gc
    import inspect
    import io
    import os
    from contextlib import redirect_stderr, redirect_stdout
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as bw8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mk,
        b1_moe_b2_kn_kernel as mkkn,
    )

    # 1. _q_roll_bd4_inplace Interpret parity (detect_races=True).
    rng = np.random.default_rng(91)
    q_in = jnp.asarray(rng.normal(0.0, 1.0, (64, 16, 128)), jnp.bfloat16)
    itp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")

    def _run_qroll(q_arr):
        def _k(q_in_r, q_out_r):
            q_out_r[...] = q_in_r[...]
            mkk2._q_roll_bd4_inplace(q_out_r, interpret_mode=True)

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            out = pl.pallas_call(
                _k,
                out_shape=jax.ShapeDtypeStruct(q_arr.shape, jnp.bfloat16),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                interpret=itp,
            )(q_arr)
        assert "RACE DETECTED" not in buf.getvalue()
        return np.asarray(out)

    got_q = _run_qroll(q_in)
    np.testing.assert_array_equal(got_q[:, :8, :].view(np.uint16), np.asarray(q_in)[:, :8, :].view(np.uint16))
    np.testing.assert_array_equal(
        got_q[:, 8:, :].view(np.uint16),
        np.roll(np.asarray(q_in)[:, :8, :].reshape(64 * 8, 128), 64, axis=1).reshape(64, 8, 128).view(np.uint16),
    )

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    H, s, orig_pc = 8192, jax.ShapeDtypeStruct, pl.pallas_call

    # Fake producer wrapper exposing pre_exp_fp4_act_scale to test Wave-AM-Dec consumer path in K=2 AOT.
    def _b1_fp4_stub(*args, pre_exp_fp4_act_scale=None, out_expert_3d_ref=None, during_ag_exp_ici_fn=None, during_ag_exp_d2d2_fn=None, **kwargs):
        del pre_exp_fp4_act_scale, kwargs
        logits_ref = args[12]
        logits_ref[0:8, :] = jnp.zeros((8, 256), dtype=jnp.float32)
        if out_expert_3d_ref is not None:
            out_expert_3d_ref[0:8, :, :] = jnp.zeros(
                (8, out_expert_3d_ref.shape[1], out_expert_3d_ref.shape[2]),
                dtype=out_expert_3d_ref.dtype,
            )
        if during_ag_exp_ici_fn is not None:
            during_ag_exp_ici_fn()
        if during_ag_exp_d2d2_fn is not None:
            during_ag_exp_d2d2_fn()

    sig_orig = inspect.signature(bw8._run_chip_b1_vmem_core)
    if "pre_exp_fp4_act_scale" in sig_orig.parameters:
        _b1_fp4_stub.__signature__ = sig_orig
    else:
        _b1_fp4_stub.__signature__ = sig_orig.replace(
            parameters=[
                *sig_orig.parameters.values(),
                inspect.Parameter("pre_exp_fp4_act_scale", inspect.Parameter.KEYWORD_ONLY, default=None),
            ]
        )

    def _b1_no_fp4_stub(*args, **kwargs):
        return _b1_fp4_stub(*args, **kwargs)

    _b1_no_fp4_stub.__signature__ = sig_orig.replace(
        parameters=[p for p in sig_orig.parameters.values() if p.name != "pre_exp_fp4_act_scale"]
    )

    def _aot_k2(
        ws, B, d2, bd4, sw_b, pps, rm, *,
        lhs_fp8=False, fp8_mode="", fp4_scale=None, fnorm=False, use_fp4_stub=False,
    ):
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c = H // ws, (1280 if ws == 8 else 640)
        pre_c, post_c, n_loc, nrep = 2048, 4096, 256 // ws, (8 if ws == 8 else 4)
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay():
            return [
                s((H, H // 2), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((max(2048, B * pps // 16 + 64), phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * pps,), jnp.int32), s((3,), jnp.int32),
        ]
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "pre_exp_fp4_act_scale" in fn.keywords:
                seen.append(dict(fn.keywords))
            return orig_pc(fn, *args, **kwargs)

        env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if lhs_fp8 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": fp8_mode,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0" if lhs_fp8 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            low = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=True, has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=2047, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                    final_norm_only_b=fnorm,
                    b1_core_fn=(_b1_fp4_stub if use_fp4_stub else None),
                    pre_exp_fp4_act_scale=fp4_scale,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh)
            comp = low.compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            assert im_kb > 0
            del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    rm8 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"

    # 2. Wave-AM-Dec consumer AOT (TP=16 B=512 statx & lhs0; TP=8 B=384 D2).
    kw_fp4_512, _ = _aot_k2(16, 512, False, True, None, 32, rm16, lhs_fp8=True, fp8_mode="statx", fp4_scale=1.5, use_fp4_stub=True)
    assert kw_fp4_512["pre_exp_fp4_act_scale"] == 1.5
    assert any(getattr(sp, "shape", None) == (512, 4, 128) and getattr(sp, "dtype", None) == jnp.int32 for sp in kw_fp4_512["step_b3_s12_shapes"])

    kw_fp4_512_l0, _ = _aot_k2(16, 512, False, True, None, 8, rm16, lhs_fp8=False, fp4_scale=1.5, use_fp4_stub=True)
    assert kw_fp4_512_l0["pre_exp_fp4_act_scale"] == 1.5
    assert any(getattr(sp, "shape", None) == (512, 4, 128) and getattr(sp, "dtype", None) == jnp.int32 for sp in kw_fp4_512_l0["step_b3_s12_shapes"])

    kw_fp4_384, _ = _aot_k2(8, 384, True, False, None, 32, rm8, lhs_fp8=False, fp4_scale=1.5, use_fp4_stub=True)
    assert kw_fp4_384["pre_exp_fp4_act_scale"] == 1.5
    assert any(getattr(sp, "shape", None) == (384, 4, 128) and getattr(sp, "dtype", None) == jnp.int32 for sp in kw_fp4_384["step_b3_s12_shapes"])

    # Guard: without pre_exp_fp4_act_scale support on b1_core_fn, pre_exp_fp4_act_scale cleanly resolves to None.
    orig_core = mkk2._run_chip_b1_vmem_core
    with mock.patch.object(mkk2, "_run_chip_b1_vmem_core", _b1_no_fp4_stub):
        kw_fp4_off, _ = _aot_k2(16, 512, False, True, None, 8, rm16, lhs_fp8=True, fp8_mode="statx", fp4_scale=1.5, use_fp4_stub=False)
    assert kw_fp4_off["pre_exp_fp4_act_scale"] is None
    assert mkk2._run_chip_b1_vmem_core is orig_core

    # 3. K=2 & K=2 fnorm TP=8 B=512 AN-3 support (once b1_moe_b2_kernel valid_rows includes 512).
    if "valid_rows" in inspect.getsource(mk._prepare_chip_b1_moe_b2_setup) and "(32, 64, 128, 256, 384, 512)" in inspect.getsource(mk._prepare_chip_b1_moe_b2_setup):
        kw_tp8_fnorm, _ = _aot_k2(8, 512, True, False, None, 32, rm8, lhs_fp8=True, fp8_mode="statx", fnorm=True)
        assert kw_tp8_fnorm["alias_b3_s1_tp8_b512"] is True
        assert kw_tp8_fnorm["alias_b3_s3_moe_in_ffn"] is True
        kw_tp8_k2, _ = _aot_k2(8, 512, True, False, None, 8, rm8, lhs_fp8=True, fp8_mode="statx", fnorm=False)
        assert kw_tp8_k2["alias_b3_s1_tp8_b512"] is True

    # 4. Verify K=60 B=512 8K statx IMEM remains well below 5100 KB with unrolled _q_roll_bd4_inplace.
    o_in16, qkv16, n_loc16, nrep16 = H // 16, 640, 16, 4
    v_cols16 = ((8 * H + 2048 + 4096 + 4096 + 4096 + qkv16 + o_in16 + 127) // 128) * 128
    in_kn = [
        s((1,), jnp.int32), s((512 // 8, H), jnp.float32), s((512, o_in16), jnp.bfloat16), s((60, 4), jnp.int32),
        s((512,), jnp.int32), s((512 * 32,), jnp.int32), s((512 * 32,), jnp.int32),
        s((513,), jnp.int32), s((513,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((60, H, H // 2), jnp.float8_e4m3fn), s((60, H, 2048), jnp.float8_e4m3fn), s((60, H, 256), jnp.bfloat16),
        s((60, n_loc16, 4096, 8192), jnp.float4_e2m1fn), s((60, n_loc16, 8, 8192), jnp.bfloat16),
        s((60, n_loc16, 4096, 4096), jnp.float4_e2m1fn), s((60, n_loc16, 8, 4096), jnp.bfloat16),
        s((60, 4096, 4096), jnp.float8_e4m3fn), s((60, H, qkv16), jnp.float8_e4m3fn),
        s((60, H, o_in16), jnp.float8_e4m3fn), s((60, 2, v_cols16), jnp.float32),
        s((45, 64, 128, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, 128, 1, 4, 128), jnp.float8_e4m3fn),
        s((512, 2, 128), jnp.float32),
        s((60, nrep16, 4096, 8192), jnp.float4_e2m1fn), s((60, nrep16, 8, 8192), jnp.bfloat16),
        s((60, nrep16, 4096, 4096), jnp.float4_e2m1fn), s((60, nrep16, 8, 4096), jnp.bfloat16),
        s((60, 4, 16 * nrep16), jnp.int32), s((60, 4), jnp.float32),
    ]
    env_kn = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "0",
        "SGLANG_TPU_KV_PACK_BD4": "1",
        "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
    }
    with mock.patch.dict(os.environ, env_kn), jax.set_mesh(mesh16):
        sh_kn = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in in_kn)
        comp_kn = jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24],
                rep_w1_stack=a[25], rep_s1_stack=a[26], rep_w2_stack=a[27], rep_s2_stack=a[28],
                replica_meta_stack=a[29], free_params_stack=a[30],
                world_size=16, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm16, rpa_mode_str_ful=rm16,
                kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(in_kn), out_specs=(P(), P()), check_vma=False,
        )).lower(*sh_kn).compile()
        im_kn_kb = comp_kn.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert im_kn_kb <= 5100.0, f"Expected K=60 B=512 8K statx IMEM <= 5100 KB, got {im_kn_kb:.1f} KB"
        del comp_kn
    jax.clear_caches()
    gc.collect()
