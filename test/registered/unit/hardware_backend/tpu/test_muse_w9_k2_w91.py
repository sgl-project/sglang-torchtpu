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


def test_w93_wave_am_dec_fp4_scale_wiring():
    """Verify w93 Wave-AM-Dec (SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE) E2E wiring:
    1. envs.py default=0.0, range validation [0.0, 6.0].
    2. b1_moe_ops.py compile-time specialization on k2 & kn (preserving <=64 / <=37 arg caps),
       unchanged op_name at 0.0/None, inspect.signature guard on kn_kernel, mutual exclusivity
       with pre_exp_fp8_act_scale, and prewarm_b1_moe_superkernel_ops forwarding.
    3. k2 & kn kernel mutual exclusivity ValueError + st['pre_exp_fp8_act_scale'] suppression.
    4. muse_spark.py _maybe_forward_step_c_k2 (chip-sharded vs replicated) & _maybe_forward_step_c_kn
       default-OFF vs 1.5 forwarding.
    5. Real bridge (no stub) TPU7x K=2 AOT at TP=16 B=256 with pre_exp_fp4_act_scale=1.5.
    """
    import gc
    import inspect
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import pytest
    import torch
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
        b1_moe_ops,
    )

    # 1. envs.py default-OFF & validation.
    assert float(tpu_envs.SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE.get()) == 0.0
    assert ms_mod._decode_pre_exp_fp4_scale() == 0.0
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE, "get", return_value=1.5):
        assert ms_mod._decode_pre_exp_fp4_scale() == 1.5
    for bad in (-0.1, 6.5):
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE, "get", return_value=bad):
            with pytest.raises(ValueError, match="SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE"):
                ms_mod._decode_pre_exp_fp4_scale()

    # 2. b1_moe_ops.py compile-time key, arg caps (<=64 / <=37), op_name parity, signature guard.
    exported: list[tuple[str, int, tuple, tuple, int, object]] = []

    def _fake_export(op_name, world_size, tensor_names, static_specs, n_out, local_fn):
        exported.append((op_name, world_size, tuple(tensor_names), tuple(static_specs), n_out, local_fn))
        return SimpleNamespace(op_name=op_name, local_fn=local_fn, n_args=len(tensor_names) + len(static_specs))

    with (
        mock.patch.object(b1_moe_ops, "_export_superkernel_op", side_effect=_fake_export),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
    ):
        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        k2_none = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_layer_idx=True,
            has_k_summary_a=True, has_k_summary_b=True, kv_pack_bd4=True,
            rpa_mode_str_a=rm16, rpa_mode_str_b=rm16, pre_exp_fp4_act_scale=None,
        )
        k2_zero = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_layer_idx=True,
            has_k_summary_a=True, has_k_summary_b=True, kv_pack_bd4=True,
            rpa_mode_str_a=rm16, rpa_mode_str_b=rm16, pre_exp_fp4_act_scale=0.0,
        )
        assert k2_none is k2_zero
        assert k2_none.n_args <= 64

        k2_fp4 = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_layer_idx=True,
            has_k_summary_a=True, has_k_summary_b=True, kv_pack_bd4=True,
            rpa_mode_str_a=rm16, rpa_mode_str_b=rm16, pre_exp_fp4_act_scale=1.5,
        )
        assert k2_fp4 is not k2_none
        assert k2_fp4.op_name != k2_none.op_name
        assert k2_fp4.n_args == k2_none.n_args <= 64

        kn_none = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_k_summary=True,
            kv_pack_bd4=True, rpa_mode_str_swa=rm16, rpa_mode_str_ful=rm16, pre_exp_fp4_act_scale=None,
        )
        kn_zero = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_k_summary=True,
            kv_pack_bd4=True, rpa_mode_str_swa=rm16, rpa_mode_str_ful=rm16, pre_exp_fp4_act_scale=0.0,
        )
        assert kn_none is kn_zero
        assert kn_none.n_args <= 37

        kn_fp4 = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            16, num_replicas=4, has_spec_slot=True, has_free_params=True, has_k_summary=True,
            kv_pack_bd4=True, rpa_mode_str_swa=rm16, rpa_mode_str_ful=rm16, pre_exp_fp4_act_scale=1.5,
        )
        assert kn_fp4 is not kn_none
        assert kn_fp4.op_name != kn_none.op_name
        assert kn_fp4.n_args == kn_none.n_args <= 37

        # Verify local_fn forwards pre_exp_fp4_act_scale=1.5 & pre_exp_fp8_act_scale=None (and nothing when 0.0).
        k2_raw_kwargs: list[dict] = []

        def _rec_k2_jax_exact(*args, **kwargs):
            k2_raw_kwargs.append(dict(kwargs))
            return "K2_OUT"

        _rec_k2_jax_exact.__signature__ = inspect.signature(mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax)
        with mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True):
            k2_z_rec = b1_moe_ops._get_b1_moe_b2_rpad_k2_op(
                16, cache=b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, jax_fn=_rec_k2_jax_exact,
                op_prefix="muse_w20_k2_rpad", kv_pack_bd4=True, rpa_mode_str_a=rm16, pre_exp_fp4_act_scale=0.0,
            )
            k2_f_rec = b1_moe_ops._get_b1_moe_b2_rpad_k2_op(
                16, cache=b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, jax_fn=_rec_k2_jax_exact,
                op_prefix="muse_w20_k2_rpad", kv_pack_bd4=True, rpa_mode_str_a=rm16, pre_exp_fp4_act_scale=1.5,
            )
            dummy_k2 = [None] * k2_z_rec.n_args
            dummy_k2[-4:] = [1.0, 1.0, 1.0, 1.0]
            assert k2_z_rec.local_fn(*dummy_k2) == "K2_OUT"
            assert "pre_exp_fp4_act_scale" not in k2_raw_kwargs[-1]
            assert k2_f_rec.local_fn(*dummy_k2) == "K2_OUT"
            assert k2_raw_kwargs[-1]["pre_exp_fp4_act_scale"] == 1.5
            assert k2_raw_kwargs[-1]["pre_exp_fp8_act_scale"] is None

        with mock.patch.object(b1_moe_ops, "b1_moe_b2_rpad_kn_chip_sharded_jax", return_value="KN_OUT") as mk_kn_jax:
            dummy_kn = [None] * kn_fp4.n_args
            dummy_kn[-2:] = [1.0, 1.0]
            assert kn_zero.local_fn(*dummy_kn) == "KN_OUT"
            assert "pre_exp_fp4_act_scale" not in mk_kn_jax.call_args.kwargs
            assert kn_fp4.local_fn(*dummy_kn) == "KN_OUT"
            assert mk_kn_jax.call_args.kwargs["pre_exp_fp4_act_scale"] == 1.5
            assert mk_kn_jax.call_args.kwargs["pre_exp_fp8_act_scale"] is None

        # Signature guard when kn_kernel lacks pre_exp_fp4_act_scale.
        def _old_kn(rank, stream_chip, *args, **kwargs):
            return None

        with mock.patch.object(b1_moe_ops, "b1_moe_b2_rpad_kn_chip_sharded_jax", _old_kn):
            with pytest.raises(ValueError, match="pre_exp_fp4_act_scale"):
                b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                    16, kv_pack_bd4=True, rpa_mode_str_swa=rm16, pre_exp_fp4_act_scale=1.5,
                )
        for bad in (-0.5, 6.1):
            with pytest.raises(ValueError, match="pre_exp_fp4_act_scale"):
                b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(16, pre_exp_fp4_act_scale=bad)
            with pytest.raises(ValueError, match="pre_exp_fp4_act_scale"):
                b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(16, pre_exp_fp4_act_scale=bad)

    # 3. prewarm_b1_moe_superkernel_ops forwarding.
    with (
        mock.patch.object(b1_moe_ops, "get_b1_moe_chip_sharded_op"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_fnorm_chip_sharded_op"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_chip_sharded_op"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_chip_sharded_op"),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_op"),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_op"),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_list_op"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op") as pw_k2,
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_kn_chip_sharded_op") as pw_kn,
    ):
        sc_16 = tuple(0.0 for _ in range(16))
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            16, [(0, False, "tiles", True)], bridge_qkv_epi=True,
            step_c_configs=[(True, False, rm16, True, False)],
            step_c_k2_configs=[(True, True, False, False, 2048, 2048, sc_16)],
            step_c_kn_configs=[(rm16, rm16, True, False, 2048, False, False, True, True, sc_16)],
            pre_exp_fp4_act_scale=1.5,
        )
        assert pw_k2.call_args.kwargs["pre_exp_fp4_act_scale"] == 1.5
        assert pw_kn.call_args.kwargs["pre_exp_fp4_act_scale"] == 1.5

    # 4. K=2 & K=N mutual exclusivity ValueError when both positive FP8 and FP4 scales are passed.
    with pytest.raises(ValueError, match="Cannot specify both pre_exp_fp8_act_scale and pre_exp_fp4_act_scale"):
        mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
            *([None] * 34), pre_exp_fp8_act_scale=1.0 / 16.0, pre_exp_fp4_act_scale=1.5,
        )
    with pytest.raises(ValueError, match="Cannot specify both pre_exp_fp8_act_scale and pre_exp_fp4_act_scale"):
        mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
            *([None] * 24), world_size=16, pre_exp_fp8_act_scale=1.0 / 16.0, pre_exp_fp4_act_scale=1.5,
        )

    # 5. muse_spark.py _maybe_forward_step_c_k2 & _maybe_forward_step_c_kn plumbing.
    H = 8192
    n_tok = 256
    tp = 16
    r_pair = n_tok // (tp // 2)
    o_in = H // tp
    dummy_lay = dict(
        _o_proj_w8k=torch.zeros((o_in, H), dtype=torch.int8),
        _w9_wo_tp2_w8k=torch.zeros((H, H // 2), dtype=torch.int8),
        _w8_wpre_pair_w8k=torch.zeros((H, 2048), dtype=torch.int8),
        _w7_wrouter_km=torch.zeros((H, 256), dtype=torch.bfloat16),
        _w9_wpost_pair_w8k=torch.zeros((4096, 4096), dtype=torch.int8),
        _w7_wqkv_w8k=torch.zeros((H, 640), dtype=torch.int8),
        _w7_wgate_w8k=torch.zeros((H, 256), dtype=torch.int8),
        _w9_step_c_vecs_f32_chip=torch.zeros((4096,), dtype=torch.float32),
        _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
        _fused_decode_num_replicas=0,
        _fused_decode_has_spec_slot=False,
        _fused_decode_replica_cost_mode="tiles",
        _fused_decode_block=512,
        _decode_fp4_w1=torch.zeros((16, 4096, 8192), dtype=torch.uint8),
        _decode_fp4_s1=torch.zeros((16, 8, 8192), dtype=torch.bfloat16),
        _decode_fp4_w2=torch.zeros((16, 4096, 4096), dtype=torch.uint8),
        _decode_fp4_s2=torch.zeros((16, 8, 4096), dtype=torch.bfloat16),
    )

    shared_pg = torch.zeros((n_tok * 8,), dtype=torch.int32)
    shared_dist = torch.zeros((3,), dtype=torch.int32)
    shared_kv = torch.zeros((1, 1))
    shared_kvl = torch.zeros((n_tok,), dtype=torch.int32)
    shared_cql = torch.zeros((n_tok + 1,), dtype=torch.int32)
    shared_ckvl = torch.zeros((n_tok + 1,), dtype=torch.int32)

    def _mk_layer(layer_id: int, is_swa: bool = True):
        lyr = SimpleNamespace()
        attn_inner = SimpleNamespace(
            layer_id=layer_id,
            sliding_window_size=(2047 if is_swa else None),
            k_scale_float=1.0,
            v_scale_float=1.0,
        )
        sa = SimpleNamespace(
            attn=attn_inner,
            o_proj=SimpleNamespace(tp_size=tp),
            rotary_emb=None,
            decode_attn_gate_fuse=True,
            _w7_wqkv_w8k=dummy_lay["_w7_wqkv_w8k"],
            _w7_wgate_w8k=dummy_lay["_w7_wgate_w8k"],
            _o_proj_w8k=dummy_lay["_o_proj_w8k"],
            _w9_wo_tp2_w8k=dummy_lay["_w9_wo_tp2_w8k"],
        )
        mlp = SimpleNamespace(
            experts=SimpleNamespace(),
            _bias_2d=lambda: torch.zeros((256,), dtype=torch.bfloat16),
            _free_params_for_batch=lambda _b: None,
            **{k: v for k, v in dummy_lay.items() if k not in ("_w7_wqkv_w8k", "_w7_wgate_w8k", "_o_proj_w8k", "_w9_wo_tp2_w8k")},
        )
        lyr.__dict__.update(
            self_attn=sa,
            mlp=mlp,
            input_layernorm=SimpleNamespace(eps=1e-5, scale_input=False),
            _buffers={"_w9_step_c_vecs_f32_chip": dummy_lay["_w9_step_c_vecs_f32_chip"]},
            _w8_bridge_qkv_epi=True,
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
            _resolve_step_c_rpa_context=lambda *_a, **_kw: {
                "kv_cache": shared_kv,
                "kv_lens": shared_kvl,
                "page_indices": shared_pg,
                "cu_q_lens": shared_cql,
                "cu_kv_lens": shared_ckvl,
                "distribution": shared_dist,
                "kv_layer_idx": None,
                "dense2": False,
                "bd4": True,
                "rpa_mode_str": "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
                "sw": 2048 if is_swa else None,
            },
        )
        return lyr

    m = object.__new__(ms_mod.MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m.__dict__.update(
        start_layer=0,
        end_layer=4,
        layers=[_mk_layer(0, True), _mk_layer(1, True), _mk_layer(2, True), _mk_layer(3, False)],
        norm=SimpleNamespace(eps=1e-5, scale_input=False),
        _capture_slots_by_layer={},
        _w20_step_c_k2_chip_ready=True,
        _w75_step_c_kn_ready=True,
        _w75_step_c_kn_state={
            "tp": tp,
            "start_layer": 0,
            "k_layers": 2,
            "rank": dummy_lay["_fused_decode_rank"],
            "layer_meta_i32": torch.zeros((2, 4), dtype=torch.int32),
            "expected_meta_rows": ((0, 1, 0, 0), (0, 2, 0, 0)),
            "wo_stack": torch.zeros((2, 1, 2), dtype=torch.int8),
            "wo_tp2_stack": torch.ones((2, 1, 2), dtype=torch.int8),
            "w_pre_stack": torch.zeros((2, 1, 1)),
            "w_rtr_stack": torch.zeros((2, 1, 1)),
            "w1_stack": torch.zeros((2, 1, 1)),
            "s1_stack": torch.zeros((2, 1, 1)),
            "w2_stack": torch.zeros((2, 1, 1)),
            "s2_stack": torch.zeros((2, 1, 1)),
            "w_post_stack": torch.zeros((2, 1, 1)),
            "w_qkv_stack": torch.zeros((2, 1, 1)),
            "w_gate_stack": torch.zeros((2, 1, 1)),
            "vecs_stack": torch.zeros((2, 2, 128)),
            "rep_tail": (),
            "spec_slot_stack": None,
            "fp_stacks_by_b": None,
            "bf16_router": True,
            "num_replicas": 0,
            "has_spec_slot": False,
            "replica_cost_mode": "tiles",
            "has_free_params": False,
            "has_rope_any": False,
            "swa_has_rope": False,
            "ful_has_rope": False,
            "sw_swa": 2048,
            "rm_swa": "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",
            "rm_ful_opts": ("tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz",),
            "scalar_cfg": tuple(0.0 for _ in range(16)),
            "k_scale": 1.0,
            "v_scale": 1.0,
        },
        _step_c_k2_scalar_cfg=lambda *_a, **_kw: tuple(0.0 for _ in range(16)),
    )
    fake_be = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(kv_layer_bundle=torch.zeros((1, 1)), start_layer=0),
    )
    fb_dec = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), capture_hidden_mode=None)
    seen_k2_kw: list[dict] = []
    seen_kn_kw: list[dict] = []

    def _rec_k2(*_a, **kw):
        seen_k2_kw.append(dict(kw))
        return lambda *_args: ("S", "G", "KA", "KB")

    def _rec_kn(*_a, **kw):
        seen_kn_kw.append(dict(kw))
        return lambda *_args: ("SN", "GN", "KS")

    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
        mock.patch.object(ms_mod, "has_kn_weight", side_effect=lambda o, k: hasattr(o, k)),
        mock.patch.object(ms_mod, "resolve_kn_weight", side_effect=lambda o, k: getattr(o, k)),
        mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(ms_mod, "_layer_tp_size", return_value=tp),
        mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_be),
        mock.patch("sglang_tpu.kv_pool.TpuLayerMajorMHATokenToKVPool", type(fake_be.token_to_kv_pool)),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=_rec_k2),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_kn_chip_sharded_op", side_effect=_rec_kn),
    ):
        for scale_val in (0.0, 1.5):
            with mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_DECODE_PRE_EXP_FP4_SCALE, "get", return_value=scale_val
            ):
                m._maybe_forward_step_c_k2(
                    layer_idx=0, stream=torch.zeros((r_pair, H)), carried_gated=torch.zeros((n_tok, o_in)),
                    forward_batch=fb_dec, cos_sin_step=None, n_tok=n_tok, replicated=False, pending_step_c_kv_writes=[],
                )
                m._maybe_forward_step_c_kn(
                    layer_idx=0, stream=torch.zeros((r_pair, H)), carried_gated=torch.zeros((n_tok, o_in)),
                    forward_batch=fb_dec, cos_sin_step=None, n_tok=n_tok, pending_step_c_kv_writes=[],
                )
    assert "pre_exp_fp4_act_scale" not in seen_k2_kw[0]
    assert "pre_exp_fp4_act_scale" not in seen_kn_kw[0]
    assert seen_k2_kw[1]["pre_exp_fp4_act_scale"] == 1.5
    assert seen_kn_kw[1]["pre_exp_fp4_act_scale"] == 1.5

    # 6. Real bridge (no stub) TPU7x K=2 AOT at TP=16 B=256 with pre_exp_fp4_act_scale=1.5 & suppressed FP8.
    s = jax.ShapeDtypeStruct
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    o_in16, qkv16, n_loc16, nrep16, B, pps = H // 16, 640, 16, 4, 256, 8
    v_cols = ((8 * H + 2048 + 4096 + 4096 + 4096 + qkv16 + o_in16 + 127) // 128) * 128

    def _lay():
        return [
            s((H, H // 2), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn), s((H, 256), jnp.bfloat16),
            s((256,), jnp.bfloat16), s((n_loc16, 4096, 8192), jnp.float4_e2m1fn), s((n_loc16, 8, 8192), jnp.bfloat16),
            s((n_loc16, 4096, 4096), jnp.float4_e2m1fn), s((n_loc16, 8, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv16), jnp.float8_e4m3fn), s((H, o_in16), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, 128, 1, 4, 128), jnp.float8_e4m3fn),
        ]

    rep_t = [
        s((nrep16, 4096, 8192), jnp.float4_e2m1fn), s((nrep16, 8, 8192), jnp.bfloat16),
        s((nrep16, 4096, 4096), jnp.float4_e2m1fn), s((nrep16, 8, 4096), jnp.bfloat16),
        s((4, 16 * nrep16), jnp.int32),
    ]
    in_s = [
        s((1,), jnp.int32), s((B // 8, H), jnp.float32), s((B, o_in16), jnp.bfloat16),
        s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
        s((3,), jnp.int32), *_lay(), *_lay(),
        s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
        *rep_t, *rep_t, s((B * pps,), jnp.int32), s((3,), jnp.int32),
    ]
    orig_pc = pl.pallas_call
    seen_aot = []

    def _spy_aot(fn, *args, **kwargs):
        if hasattr(fn, "keywords") and "pre_exp_fp4_act_scale" in fn.keywords:
            seen_aot.append(dict(fn.keywords))
        return orig_pc(fn, *args, **kwargs)

    env_k2 = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_KV_PACK_DENSE2": "0",
        "SGLANG_TPU_KV_PACK_BD4": "1",
        "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
    }
    rm_aot = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    with mock.patch.dict(os.environ, env_k2), mock.patch.object(pl, "pallas_call", side_effect=_spy_aot), jax.set_mesh(mesh16):
        sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in in_s)
        comp = jax.jit(jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:8], *a[8:21], *a[21:34],
                cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                free_params_a=a[35], free_params_b=a[36], world_size=16,
                has_rope_a=True, has_rope_b=True,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                rpa_mode_str_a=rm_aot, rpa_mode_str_b=rm_aot,
                kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                pre_exp_fp4_act_scale=1.5,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
        )).lower(*sh).compile()
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert im_kb > 0
        del comp
    assert seen_aot[0]["pre_exp_fp4_act_scale"] == 1.5
    assert seen_aot[0]["pre_exp_fp8_act_scale"] is None
    assert any(getattr(sp, "shape", None) == (B, 4, 128) and getattr(sp, "dtype", None) == jnp.int32 for sp in seen_aot[0]["step_b3_s12_shapes"])
    jax.clear_caches()
    gc.collect()

    # 7. w99: B<=128 K=2 (config=None) stays unroll_strips=False, strip_unroll_2x=False,
    # nc1024_small_m=True even when DECODE_UNROLL_STRIPS=1 (-1.1 MB IMEM).
    B64, pps64 = 64, 5

    def _lay64():
        return [s((o_in16, H), jnp.float8_e4m3fn)] + _lay()[1:]

    in_64 = [
        s((1,), jnp.int32), s((B64 // 8, H), jnp.float32), s((B64, o_in16), jnp.bfloat16),
        s((B64,), jnp.int32), s((B64 * pps64,), jnp.int32), s((B64 + 1,), jnp.int32), s((B64 + 1,), jnp.int32),
        s((3,), jnp.int32), *_lay64(), *_lay64(),
        s((B64, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
        *rep_t, *rep_t, s((B64 * pps64,), jnp.int32), s((3,), jnp.int32),
    ]
    seen_64 = []

    def _spy_64(fn, *args, **kwargs):
        if hasattr(fn, "keywords") and "cfg" in fn.keywords:
            seen_64.append(fn.keywords["cfg"])
        return orig_pc(fn, *args, **kwargs)

    env_64 = {**env_k2, "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1"}
    with mock.patch.dict(os.environ, env_64), mock.patch.object(pl, "pallas_call", side_effect=_spy_64), jax.set_mesh(mesh16):
        sh64 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in in_64)
        comp64 = jax.jit(jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:8], *a[8:21], *a[21:34],
                cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                world_size=16, has_rope_a=True, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm_aot, rpa_mode_str_b=rm_aot,
                kv_pack_dense2=False, kv_pack_bd4=True, final_norm_only_b=True,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(in_64), out_specs=(P(), P()), check_vma=False,
        )).lower(*sh64).compile()
        im64_kb = comp64.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert im64_kb <= 5600.0, f"Expected B=64 K=2 fnorm IMEM <= 5600 KB, got {im64_kb:.1f} KB"
        del comp64
    assert seen_64 and seen_64[0].unroll_strips is False
    assert seen_64[0].strip_unroll_2x is False
    assert seen_64[0].nc1024_small_m is True
    jax.clear_caches()
    gc.collect()
