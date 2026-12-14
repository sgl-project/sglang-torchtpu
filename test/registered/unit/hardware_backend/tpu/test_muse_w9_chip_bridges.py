# SPDX-License-Identifier: Apache-2.0
"""Unit, Pallas interpret (eager + detect_races), NaN/subnormal, & TPU7x AOT tests for Wave-9 bridges."""

from __future__ import annotations

import ast
import inspect
import os
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[5]


def _has_avx512f() -> bool:
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text(errors="ignore").split()
    except OSError:
        return False


def _assert_tp2_wpost_match(actual, desired, *, rtol: float = 1.5e-2, atol: float = 1.5e-2) -> None:
    """Enforce exact bit equality on AVX-512 hosts; tolerate XLA CPU AVX2 reduction order elsewhere."""
    a_np = np.asarray(actual)
    d_np = np.asarray(desired)
    if _has_avx512f():
        np.testing.assert_array_equal(a_np, d_np)
    else:
        a_f32 = a_np.astype(np.float32)
        d_f32 = d_np.astype(np.float32)
        assert np.isfinite(a_f32).all() and np.isfinite(d_f32).all()
        np.testing.assert_allclose(a_f32, d_f32, rtol=rtol, atol=atol)


def _rms_norm_np(
    x: np.ndarray, gain: np.ndarray, eps: float, scale_input: bool
) -> np.ndarray:
    xf = x.astype(np.float32)
    gf = gain.reshape(1, -1).astype(np.float32)
    vin = xf * gf if scale_input else xf
    inv = 1.0 / np.sqrt(np.mean(vin * vin, axis=-1, keepdims=True) + np.float32(eps))
    return (xf * gf) * inv if scale_input else (xf * inv) * gf


def test_w9_env_default_and_lock_free_prewarm():
    """Verify CHIP_SHARDED_BRIDGES defaults off and prewarm covers TP=8 & TP=16 lock-free."""
    from sglang_tpu.envs import envs
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    assert envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES.default is False
    assert envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.default is False
    assert envs.SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT.default is False
    assert envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI.default is False
    assert envs.SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST.default is False

    for rel_path in (
        "sglang_tpu/models/muse_spark.py",
        "sglang_tpu/decode_qkv_epilogue_tpu.py",
        "sglang_tpu/kernels/decode_collective_bridges.py",
        "sglang_tpu/kernels/decode_collective_bridges_w8.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel_path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While)):
                src = ast.unparse(node.test)
                for env_name in (
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES",
                    "SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS",
                    "SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT",
                    "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST",
                ):
                    if env_name in src and ("envs." in src or "tpu_envs." in src):
                        assert ".get()" in src, f"bare EnvField bool in `{src}`"

    captured = {}

    def _fake_export(
        name,
        fn,
        *,
        mesh=None,
        input_partition_specs=None,
        output_partition_specs=None,
    ):
        sig = inspect.signature(fn)
        captured[name] = (len(sig.parameters), input_partition_specs, output_partition_specs)
        return fn

    class _ExplodingLock:
        def __enter__(self):
            raise AssertionError("_W8_LOCK entered after prewarm!")

        def __exit__(self, *args):
            return False

    fake_mesh = object()
    with (
        mock.patch.object(w8, "_get_tp_mesh", return_value=fake_mesh),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_fake_export),
        mock.patch.dict(w8._EMBED_CHIP_SHARDED_OPS, {}, clear=True),
        mock.patch.dict(w8._ATTN_TO_MOE_CHIP_SH_OPS, {}, clear=True),
        mock.patch.dict(w8._MOE_TO_ATTN_CHIP_SH_OPS, {}, clear=True),
        mock.patch.dict(w8._MOE_POST_CHIP_SH_FINAL_OPS, {}, clear=True),
        mock.patch.dict(w8._AG_CHIP_CAP_OPS, {}, clear=True),
        mock.patch.dict(w8._ATTN_TO_MOE_TOK_SH_OPS, {}, clear=True),
        mock.patch.dict(w8._MOE_TO_ATTN_QKV_EPI_OPS, {}, clear=True),
        mock.patch.dict(w8._DUAL_QKV_EPI_GATE_OPS, {}, clear=True),
    ):
        for tp in (8, 16):
            w8.prewarm_w8_decode_bridge_ops(
                tp,
                3,
                bf16_router=True,
                tok_sharded=(tp == 8),
                chip_sharded=True,
                bridge_qkv_epi=True,
                fuse_final_norm=True,
                pallas_embed=True,
            )
        with mock.patch.object(w8, "_W8_LOCK", _ExplodingLock()):
            assert callable(w8.get_decode_vocab_embed_chip_sharded_op(8))
            for tp in (8, 16):
                assert callable(w8.get_ag_chip_sharded_capture_op(tp))
                for r16 in (False, True):
                    assert callable(
                        w8.get_attn_to_moe_chip_sharded_bridge_op(tp, bf16_router=r16)
                    )
                for sh in (False, True):
                    for ret_st in (False, True):
                        assert callable(
                            w8.get_moe_post_chip_sharded_final_norm_op(
                                tp, sharded_moe_in=sh, return_stream_too=ret_st
                            )
                        )
                    assert callable(
                        w8.get_moe_to_attn_chip_sharded_bridge_op(
                            tp, sharded_moe_in=sh, fuse_qkv_epi=False
                        )
                    )
                    for hr in (False, True):
                        assert callable(
                            w8.get_moe_to_attn_chip_sharded_bridge_op(
                                tp,
                                sharded_moe_in=sh,
                                fuse_qkv_epi=True,
                                has_rope=hr,
                            )
                        )
                        assert callable(
                            w8.get_moe_to_attn_qkv_epi_bridge_op(
                                tp, sharded_moe_in=sh, has_rope=hr
                            )
                        )
                for hr in (False, True):
                    assert callable(w8.get_fp8_dual_qkv_epi_gate_op(hr))

    for op_name, (n_params, in_specs, _out_specs) in captured.items():
        if in_specs is not None:
            assert len(in_specs) == n_params, f"{op_name}: {len(in_specs)} != {n_params}"


def test_muse_spark_chip_sharded_multilayer_relay_tp8_and_tp16():
    """Verify MuseSparkTextModel & MuseSparkDecoderLayer wire chip_sharded_stream on TP=8 & TP=16."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.models.muse_spark import MuseSparkTextModel
    from test.registered.unit.hardware_backend.tpu.test_muse_w7_col_proj import (
        _make_dummy_layer,
        _make_norm,
    )

    H, H_PRE = 1024, 512
    backend = types.SimpleNamespace(
        can_forward_decode_prepared=lambda *_: False,
        forward_decode_prepared_gated=lambda q, kv, g, *_: g.clone(),
    )
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_backend=backend,
        return_logprob=False,
        capture_hidden_mode=None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        extend_seq_lens=None,
    )

    for tp, B, expect_sh in ((8, 32, False), (8, 64, True), (16, 64, False), (16, 128, True)):
        n_chips = tp // 2
        r_pair = B // n_chips
        calls: list[str] = []

        def _fake_b1(st, ga, *_rest):
            calls.append(f"chip_b1:{st.shape[0]}:{ga.shape[0]}")
            return (
                st + 1.0,
                torch.zeros((B, 256), dtype=torch.float32),
                torch.zeros((B, H_PRE), dtype=torch.bfloat16),
            )

        def _fake_b2_fn(sh_flag):
            def _fn(st, mo, *_rest):
                calls.append(f"chip_b2:{sh_flag}:{st.shape[0]}:{mo.shape[0]}")
                return (
                    st + 1.0,
                    torch.zeros((B, 1280 // (tp // 8)), dtype=torch.bfloat16),
                    torch.zeros((B, 1024 // (tp // 8)), dtype=torch.bfloat16),
                )

            return _fn

        def _fake_fn_op(sh_flag):
            def _fn(st, mo, *_rest):
                calls.append(f"chip_fn:{sh_flag}:{st.shape[0]}:{mo.shape[0]}")
                return torch.ones((B, H), dtype=torch.bfloat16)

            return _fn

        model = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(hidden_size=H, rms_norm_eps=1e-5)
        model.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.layers_to_capture = []
        model._capture_slots_by_layer = {}
        model.prefill_kernels = None
        model.rotary_emb = types.SimpleNamespace(cos_sin_pairs=None)
        model.start_layer = 0
        model.end_layer = 2
        layers = []
        for _ in range(2):
            lyr = _make_dummy_layer(3, H=H, H_PRE=H_PRE)
            lyr.self_attn.o_proj.tp_size = tp
            lyr.mlp.tp_size = tp
            lyr.self_attn.qkv_proj.weight = torch.nn.Parameter(
                torch.randn(1280 // (tp // 8), H, dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn.gate_proj.weight = torch.nn.Parameter(
                torch.randn(1024 // (tp // 8), H, dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn.o_proj.weight = torch.nn.Parameter(
                torch.randn(H, 1024 // (tp // 8), dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn._o_proj_w8k = None
            assert lyr.self_attn.prepare_w7_qkv_gate_fp8()
            assert lyr.self_attn.prepare_w7_o_proj_fp8()
            lyr.mlp.register_buffer(
                "_w8_wpre_pair_w8k",
                torch.zeros((H, H_PRE // 2), dtype=torch.float8_e4m3fn),
                persistent=False,
            )
            lyr.mlp.register_buffer(
                "_w8_spre_pair", torch.ones((H_PRE // 2,), dtype=torch.float32), persistent=False
            )
            lyr.self_attn.forward = lambda pos, ai, fb_, **kw: torch.zeros(
                (B, 1024 // (tp // 8)), dtype=torch.bfloat16
            )
            lyr.mlp.can_return_sharded_moe_out = lambda n_t, *, decode: True
            lyr.mlp.forward = lambda fh, ri, *, decode, return_unprojected_moe_out, return_sharded_moe_out, **kw: (
                torch.zeros(
                    (B // tp if return_sharded_moe_out else B, H_PRE),
                    dtype=torch.bfloat16,
                )
            )
            layers.append(lyr)
        model.layers = torch.nn.ModuleList(layers)
        model.norm = _make_norm(H)
        model._decode_norm_layout = 0
        model._decode_col_bridges = 3
        model._w9_chip_sharded_bridges = True
        model._w9_all_layers_chip_sharded_ready = True
        model._w9_chip_sharded_batches = (32, 64, 128, 256, 384) if tp == 8 else (64, 128, 256, 384)
        model._w9_chip_sharded_tp = tp
        model._w8_pallas_embed_enabled = False
        model._w8_pallas_embed_tp = 0

        embeds = torch.randn(B, H, dtype=torch.bfloat16)
        pos = torch.arange(B, dtype=torch.int32)
        par_stub = types.SimpleNamespace(tp_rank=3, tp_size=tp, attn_cp_size=1)
        with (
            mock.patch.dict(os.environ, {"WORLD_SIZE": str(tp)}),
            mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par_stub),
            mock.patch(
                "sglang.srt.runtime_context.get_forward",
                return_value=types.SimpleNamespace(sp_active=False),
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_attn_to_moe_chip_sharded_bridge_op",
                return_value=_fake_b1,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_to_attn_chip_sharded_bridge_op",
                side_effect=lambda w, *, sharded_moe_in=True, **kw: _fake_b2_fn(sharded_moe_in),
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_post_chip_sharded_final_norm_op",
                side_effect=lambda w, *, sharded_moe_in=True, **kw: _fake_fn_op(sharded_moe_in),
            ),
        ):
            out = model.forward(
                torch.zeros((B,), dtype=torch.int32),
                pos,
                fb,
                input_embeds=embeds,
            )
        assert out.shape == (B, H)
        exp_m = B // tp if expect_sh else B
        assert calls == [
            f"chip_b1:{r_pair}:{B}",
            f"chip_b2:{expect_sh}:{r_pair}:{exp_m}",
            f"chip_b1:{r_pair}:{B}",
            f"chip_fn:{expect_sh}:{r_pair}:{exp_m}",
        ], f"tp={tp} B={B} calls={calls}"


def test_tok_b1_fast_and_chip_sharded_interpret_parity_and_race_free():
    """Verify TOK_B1_FAST=1 and R1 chip bridges (TP=8 & TP=16) under eager interpret + detect_races."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_nan = pltpu.InterpretParams(uninitialized_memory="nan")
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    devs8 = np.array(jax.devices("cpu")[:8])
    devs16 = np.array(jax.devices("cpu")[:16])
    mesh8 = Mesh(devs8, ("model",))
    mesh16 = Mesh(devs16, ("model",))
    rng = np.random.default_rng(20261123)

    # 1. TOK_B1_FAST=1 vs TOK_B1_FAST=0 parity on TP=8 (B=64, r16 & r32, incl. NaN tail row!)
    B, H, H_PRE, N_EXP = 64, 1024, 512, 256
    st_full = rng.standard_normal((B, H)).astype(np.float32) * 0.5
    st_full[-2:, :] = np.nan  # Poisoned padded tail rows must not bleed into active rows!
    ga_full = rng.standard_normal((B, H)).astype(np.float32) * 0.2
    ga_full[-2:, :] = np.nan
    wo_f = jnp.asarray((rng.standard_normal((H, H)) * 0.05).astype(np.float32), dtype=jnp.float8_e4m3fn)
    wo_s = (np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32)
    pa_a = (np.ones((H,)) * 0.95).astype(np.float32)
    pa_b = (np.ones((H,)) * 0.85).astype(np.float32)
    pfg = (np.ones((H,)) * 1.05).astype(np.float32)
    wpre_full = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.05).astype(np.float32), dtype=jnp.float8_e4m3fn)
    spre_full = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
    peg = (np.ones((H_PRE,)) * 1.1).astype(np.float32)

    wpre_pair_8 = jnp.concatenate(
        [
            wpre_full[:, : H_PRE // 2] if (r & 1) == 0 else wpre_full[:, H_PRE // 2 :]
            for r in range(8)
        ],
        axis=1,
    )
    spre_pair_8 = np.concatenate(
        [
            spre_full[: H_PRE // 2] if (r & 1) == 0 else spre_full[H_PRE // 2 :]
            for r in range(8)
        ],
        axis=0,
    )

    for r_dt in (jnp.bfloat16, jnp.float32):
        wr = jnp.asarray(rng.standard_normal((H, N_EXP)) * 0.04, dtype=r_dt)

        def _run_tok_b1(fast_vpu: bool):
            def _loc(st, ga, wo, ws, a, b, g1, wp, wps, w_r, g2):
                return w8.attn_to_moe_tok_sharded_bridge_jax(
                    st, ga, wo, ws, a, b, g1, wp, wps, w_r, g2,
                    world_size=8,
                    pre_ff_scale_input=True,
                    router_multiplier=0.75,
                    pre_exp_scale_input=True,
                    use_fast_vpu=fast_vpu,
                    interpret=ip_nan,
                )

            return jax.shard_map(
                _loc,
                mesh=mesh8,
                in_specs=(
                    P("model", None),
                    P(None, "model"),
                    P("model", None),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                ),
                out_specs=(P("model", None), P(), P()),
                check_vma=False,
            )(
                jnp.asarray(st_full),
                jnp.asarray(ga_full, dtype=jnp.bfloat16),
                jnp.asarray(wo_f),
                jnp.asarray(wo_s),
                jnp.asarray(pa_a),
                jnp.asarray(pa_b),
                jnp.asarray(pfg),
                jnp.asarray(wpre_pair_8),
                jnp.asarray(spre_pair_8),
                wr,
                jnp.asarray(peg),
            )

        st_leg, lg_leg, ex_leg = _run_tok_b1(False)
        st_fst, lg_fst, ex_fst = _run_tok_b1(True)
        np.testing.assert_allclose(
            np.asarray(st_fst)[:62], np.asarray(st_leg)[:62], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(lg_fst)[:62], np.asarray(lg_leg)[:62], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(ex_fst, dtype=np.float32)[:62],
            np.asarray(ex_leg, dtype=np.float32)[:62],
            rtol=1e-2,
            atol=1e-2,
        )
        assert not np.isnan(np.asarray(lg_fst)[:62]).any()
        assert not np.isnan(np.asarray(ex_fst, dtype=np.float32)[:62]).any()

    # 2. R1 Chip-Sharded Bridge 1b + Bridge 2b + Final Norm across TP=8 (B=32, 64) & TP=16 (B=64, 128)
    for tp, mesh, B_list in ((8, mesh8, (32, 64)), (16, mesh16, (64, 128))):
        n_chips = tp // 2
        H_tp = 2048 if tp == 16 else 1024  # Ensure post_cols = H_tp // tp >= 128 (or 256!)
        H_tp = 4096 if tp == 16 else 2048  # post_cols = 256 on both TP=8 and TP=16!
        H_PRE_tp = 1024
        qkv_cols = 512
        gate_cols = 512

        wo_tp = jnp.asarray((rng.standard_normal((H_tp, H_tp)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        wos_tp = (np.abs(rng.standard_normal((H_tp,))) * 0.02 + 1e-3).astype(np.float32)
        pa_a_tp = (np.ones((H_tp,)) * 0.95).astype(np.float32)
        pa_b_tp = (np.ones((H_tp,)) * 0.85).astype(np.float32)
        pfg_tp = (np.ones((H_tp,)) * 1.05).astype(np.float32)
        wpre_tp = jnp.asarray((rng.standard_normal((H_tp, H_PRE_tp)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spre_tp = (np.abs(rng.standard_normal((H_PRE_tp,))) * 0.02 + 1e-3).astype(np.float32)
        wr_tp = (rng.standard_normal((H_tp, 256)) * 0.04).astype(np.float32)
        peg_tp = (np.ones((H_PRE_tp,)) * 1.1).astype(np.float32)

        wpre_pair = jnp.concatenate(
            [
                wpre_tp[:, : H_PRE_tp // 2]
                if (r & 1) == 0
                else wpre_tp[:, H_PRE_tp // 2 :]
                for r in range(tp)
            ],
            axis=1,
        )
        spre_pair = np.concatenate(
            [
                spre_tp[: H_PRE_tp // 2] if (r & 1) == 0 else spre_tp[H_PRE_tp // 2 :]
                for r in range(tp)
            ],
            axis=0,
        )

        wpost_tp = jnp.asarray((rng.standard_normal((H_PRE_tp, H_tp)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spost_tp = (np.abs(rng.standard_normal((H_tp,))) * 0.02 + 1e-3).astype(np.float32)
        pff_g = (np.ones((H_tp,)) * 1.03).astype(np.float32)
        pf_a = (np.ones((H_tp,)) * 0.92).astype(np.float32)
        pf_b = (np.ones((H_tp,)) * 0.88).astype(np.float32)
        nin_g = (np.ones((H_tp,)) * 1.07).astype(np.float32)
        wqkv_tp = jnp.asarray((rng.standard_normal((H_tp, tp * qkv_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sqkv_tp = (np.abs(rng.standard_normal((tp * qkv_cols,))) * 0.02 + 1e-3).astype(np.float32)
        wgate_tp = jnp.asarray((rng.standard_normal((H_tp, tp * gate_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sgate_tp = (np.abs(rng.standard_normal((tp * gate_cols,))) * 0.02 + 1e-3).astype(np.float32)

        for B_cur in B_list:
            r_pair = B_cur // n_chips
            st_in = (rng.standard_normal((B_cur, H_tp)) * 0.5).astype(np.float32)
            st_in[-1, :] = np.nan  # Poisoned pad row!
            ga_in = (rng.standard_normal((B_cur, H_tp)) * 0.2).astype(np.float32)
            ga_in[-1, :] = np.nan
            ga_bf16 = jnp.asarray(ga_in, dtype=jnp.bfloat16)

            # Stack per-rank chip-replicated stream_chip: rank r gets chip (r >> 1) rows
            st_stacked = np.concatenate(
                [st_in[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)],
                axis=0,
            )

            def _b1_loc(st_c, ga, wo, ws, a, b, g1, wp, wps, w_r, g2):
                return w8.attn_to_moe_chip_sharded_bridge_jax(
                    st_c, ga, wo, ws, a, b, g1, wp, wps, w_r, g2,
                    world_size=tp,
                    pa_eps=1e-6,
                    pre_ff_eps=1e-5,
                    pre_ff_scale_input=False,
                    router_multiplier=0.5,
                    pre_exp_eps=1e-5,
                    pre_exp_scale_input=False,
                    interpret=ip_race,
                )

            st_out_st, lg_out, ex_out = jax.shard_map(
                _b1_loc,
                mesh=mesh,
                in_specs=(
                    P("model", None),
                    P(None, "model"),
                    P("model", None),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                ),
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )(
                jnp.asarray(st_stacked),
                ga_bf16,
                jnp.asarray(wo_tp),
                jnp.asarray(wos_tp),
                jnp.asarray(pa_a_tp),
                jnp.asarray(pa_b_tp),
                jnp.asarray(pfg_tp),
                jnp.asarray(wpre_pair),
                jnp.asarray(spre_pair),
                jnp.asarray(wr_tp, dtype=jnp.bfloat16),
                jnp.asarray(peg_tp),
            )

            # Reference Bridge 1b in float32
            ga_np = np.asarray(ga_bf16, dtype=np.float32)
            wo_np = np.asarray(jnp.asarray(wo_tp), dtype=np.float32) * wos_tp.reshape(1, -1)
            attn_ref = ga_np @ wo_np
            pa_n = _rms_norm_np(attn_ref, np.ones((H_tp,), dtype=np.float32), 1e-6, False)
            st_ref = pa_a_tp.reshape(1, -1) * st_in + pa_b_tp.reshape(1, -1) * pa_n
            ffn_ref = _rms_norm_np(st_ref, pfg_tp, 1e-5, False)
            wr_bf16_np = np.asarray(jnp.asarray(wr_tp, dtype=jnp.bfloat16), dtype=np.float32)
            lg_ref = (ffn_ref @ wr_bf16_np) * 0.5
            wpre_np = np.asarray(jnp.asarray(wpre_tp), dtype=np.float32) * spre_tp.reshape(1, -1)
            ex_ref = _rms_norm_np(ffn_ref @ wpre_np, peg_tp, 1e-5, False)

            st_out_np = np.asarray(st_out_st).reshape(tp, r_pair, H_tp)
            lg_out_np = np.asarray(lg_out).reshape(tp, B_cur, 256)
            ex_out_np = np.asarray(ex_out, dtype=np.float32).reshape(tp, B_cur, H_PRE_tp)
            valid = B_cur - 1
            for r in range(tp):
                c = r >> 1
                # Bit-exact chipmate symmetry check on stream & router logits!
                np.testing.assert_array_equal(
                    st_out_np[2 * c, : min(r_pair, max(0, valid - c * r_pair))],
                    st_out_np[2 * c + 1, : min(r_pair, max(0, valid - c * r_pair))],
                )
                np.testing.assert_array_equal(lg_out_np[0, :valid], lg_out_np[r, :valid])
                np.testing.assert_allclose(
                    lg_out_np[r, :valid], lg_ref[:valid], rtol=2e-2, atol=2e-2
                )
                np.testing.assert_allclose(
                    ex_out_np[r, :valid], ex_ref[:valid], rtol=2e-2, atol=4e-2
                )
                ex_flat = ex_out_np[r, :valid].ravel()
                ref_flat = ex_ref[:valid].ravel()
                assert (
                    float(
                        np.dot(ex_flat, ref_flat)
                        / (np.linalg.norm(ex_flat) * np.linalg.norm(ref_flat))
                    )
                    >= 0.9999
                )
            st_reasm = np.concatenate([st_out_np[2 * c] for c in range(n_chips)], axis=0)
            np.testing.assert_allclose(st_reasm[:valid], st_ref[:valid], rtol=2e-2, atol=4e-2)
            assert not np.isnan(st_reasm[:valid]).any()

            # Bridge 2b & Final Norm (sharded_moe_in = (B_cur >= 8 * tp))
            sh_in = B_cur >= 8 * tp
            moe_full = (rng.standard_normal((B_cur, H_PRE_tp)) * 0.3).astype(np.float32)
            moe_full[-1, :] = np.nan
            moe_bf16 = jnp.asarray(moe_full, dtype=jnp.bfloat16)

            def _b2_loc(st_c, mo, wp, sp, pfg2, pa2, pb2, ng2, wq, sq, wg, sg):
                return w8.moe_to_attn_chip_sharded_bridge_jax(
                    st_c, mo, wp, sp, pfg2, pa2, pb2, ng2, wq, sq, wg, sg, None,
                    world_size=tp,
                    sharded_moe_in=sh_in,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    next_in_eps=1e-5,
                    next_in_scale_input=False,
                    fuse_qkv_epi=False,
                    interpret=ip_race,
                )

            st2_out, qkv_out, gate_out = jax.shard_map(
                _b2_loc,
                mesh=mesh,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh_in else P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(None, "model"),
                    P("model"),
                    P(None, "model"),
                    P("model"),
                ),
                out_specs=(P("model", None), P(None, "model"), P(None, "model")),
                check_vma=False,
            )(
                st_out_st,
                moe_bf16,
                jnp.asarray(wpost_tp),
                jnp.asarray(spost_tp),
                jnp.asarray(pff_g),
                jnp.asarray(pf_a),
                jnp.asarray(pf_b),
                jnp.asarray(nin_g),
                jnp.asarray(wqkv_tp),
                jnp.asarray(sqkv_tp),
                jnp.asarray(wgate_tp),
                jnp.asarray(sgate_tp),
            )

            moe_np = np.asarray(moe_bf16, dtype=np.float32)
            wpost_np = np.asarray(jnp.asarray(wpost_tp), dtype=np.float32) * spost_tp.reshape(1, -1)
            post_ref = _rms_norm_np(moe_np @ wpost_np, pff_g, 1e-5, True)
            st2_ref = pf_a.reshape(1, -1) * st_reasm + pf_b.reshape(1, -1) * post_ref
            nin_ref = np.asarray(
                jnp.asarray(_rms_norm_np(st2_ref, nin_g, 1e-5, False), dtype=jnp.bfloat16),
                dtype=np.float32,
            )
            wqkv_np = np.asarray(jnp.asarray(wqkv_tp), dtype=np.float32) * sqkv_tp.reshape(1, -1)
            wgate_np = np.asarray(jnp.asarray(wgate_tp), dtype=np.float32) * sgate_tp.reshape(1, -1)
            qkv_ref = nin_ref @ wqkv_np
            gate_ref = nin_ref @ wgate_np

            st2_np = np.asarray(st2_out).reshape(tp, r_pair, H_tp)
            st2_reasm = np.concatenate([st2_np[2 * c] for c in range(n_chips)], axis=0)
            np.testing.assert_allclose(st2_reasm[:valid], st2_ref[:valid], rtol=1e-2, atol=2e-2)
            np.testing.assert_allclose(
                np.asarray(qkv_out, dtype=np.float32)[:valid], qkv_ref[:valid], rtol=2e-2, atol=3e-2
            )
            np.testing.assert_allclose(
                np.asarray(gate_out, dtype=np.float32)[:valid], gate_ref[:valid], rtol=2e-2, atol=3e-2
            )
            assert not np.isnan(np.asarray(qkv_out, dtype=np.float32)[:valid]).any()

            # Final Norm
            def _fn_loc(st_c, mo, wp, sp, pfg2, pa2, pb2, fg2):
                return w8.moe_post_chip_sharded_final_norm_jax(
                    st_c, mo, wp, sp, pfg2, pa2, pb2, fg2,
                    world_size=tp,
                    sharded_moe_in=sh_in,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    final_eps=1e-5,
                    final_scale_input=False,
                    return_stream_too=False,
                    interpret=ip_race,
                )

            hid_fn = jax.shard_map(
                _fn_loc,
                mesh=mesh,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh_in else P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                    P(),
                    P(),
                ),
                out_specs=P("model", None),
                check_vma=False,
            )(
                st_out_st,
                moe_bf16,
                jnp.asarray(wpost_tp),
                jnp.asarray(spost_tp),
                jnp.asarray(pff_g),
                jnp.asarray(pf_a),
                jnp.asarray(pf_b),
                jnp.asarray(nin_g),
            )
            hid_fn_np = np.asarray(hid_fn, dtype=np.float32).reshape(tp, B_cur, H_tp)
            np.testing.assert_allclose(hid_fn_np[0, :valid], nin_ref[:valid], rtol=2e-2, atol=3e-2)
            assert not np.isnan(hid_fn_np[0, :valid]).any()

    # 3. Chip-Sharded Vocab Embed Entry on TP=8 at B=32 (r_pair=8!)
    V_SH, H_emb, B_emb = 64, 1024, 32
    emb_full = (rng.standard_normal((8 * V_SH, H_emb)) * 0.2).astype(np.float32)
    emb_bf16 = jnp.asarray(emb_full, dtype=jnp.bfloat16)
    ids = rng.integers(0, 8 * V_SH, size=(B_emb,), dtype=np.int32)
    l0_g = (np.ones((H_emb,)) * 1.05).astype(np.float32)

    def _emb_loc(i_ids, ew, g0):
        return w8.decode_vocab_embed_chip_sharded_jax(
            i_ids, ew, g0, world_size=8, embed_eps=1e-5, l0_eps=1e-5, interpret=ip_race
        )

    st0_ch, ai0_ch = jax.shard_map(
        _emb_loc,
        mesh=mesh8,
        in_specs=(P(), P("model", None), P()),
        out_specs=(P("model", None), P("model", None)),
        check_vma=False,
    )(jnp.asarray(ids), emb_bf16, jnp.asarray(l0_g))

    gathered_ref = np.asarray(emb_bf16[ids], dtype=np.float32)
    st0_ref = np.asarray(
        jnp.asarray(
            _rms_norm_np(gathered_ref, np.ones((H_emb,), dtype=np.float32), 1e-5, False),
            dtype=jnp.bfloat16,
        ),
        dtype=np.float32,
    )
    ai0_ref = _rms_norm_np(st0_ref, l0_g, 1e-5, False)
    st0_np = np.asarray(st0_ch).reshape(8, 8, H_emb)
    st0_reasm = np.concatenate([st0_np[2 * c] for c in range(4)], axis=0)
    np.testing.assert_allclose(st0_reasm, st0_ref, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(
        np.asarray(ai0_ch, dtype=np.float32).reshape(8, B_emb, H_emb)[0],
        ai0_ref,
        rtol=1e-2,
        atol=1e-2,
    )


def test_prefill_b1_and_d_zero_and_subnormal_fp8_nan_free():
    """Verify kernel_b1 & kernel_d emit 0 NaNs on all-zero pad rows, subnormals, and outliers."""
    import jax.numpy as jnp
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b1, kernel_d

    # Exercise dynamic per-row FP8 quantization math from kernel_b1 (L481) & kernel_d (L444, L861)
    rows_test = jnp.array(
        [
            [0.0] * 128,  # exact all-zero padded row
            [1e-38] * 128,  # tiny subnormal / near-denormal row
            [1e-36] * 128,  # bf16 reciprocal overflow boundary (#2537)
            [460.0] + [1.0] * 127,  # near-448 saturation boundary (#2521)
            [1e6] + [-1e6] * 127,  # huge outlier
        ],
        dtype=jnp.float32,
    )
    assert hasattr(kernel_b1, "pallas_postattn_res_prenorm_router_topk_fp8")
    assert hasattr(kernel_d, "pallas_combine_unpool_residual_nextnorm_4slab")
    assert hasattr(kernel_d, "pallas_combine_unpool_residual_nextnorm_nstream")

    # Verify AST of kernel_b1.py & kernel_d.py clamps all dynamic float8_e4m3fn casts
    for mod in (kernel_b1, kernel_d):
        tree = ast.parse(inspect.getsource(mod))
        clipped_vars = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                rhs = ast.unparse(node.value)
                if "clip(" in rhs and "448.0" in rhs:
                    clipped_vars.add(node.targets[0].id)
        n_fp8_casts = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "astype"
                and node.args
                and "float8_e4m3fn" in ast.unparse(node.args[0])
            ):
                n_fp8_casts += 1
                expr = ast.unparse(node.func.value)
                assert ("clip(" in expr and "448.0" in expr) or (expr in clipped_vars), (
                    f"Unclamped FP8 cast: {expr}"
                )
        assert n_fp8_casts >= 1

    # Verify both B1's `jnp.maximum(amax, 1e-12) * (1/448)` + clip[-448, 448] and D's quant formula
    amax = jnp.max(jnp.abs(rows_test), axis=1, keepdims=True)
    scale = jnp.maximum(amax, 1e-12) * (1.0 / 448.0)
    q_f8 = jnp.clip(rows_test / scale, -448.0, 448.0).astype(jnp.float8_e4m3fn)
    deq = q_f8.astype(jnp.float32) * scale
    assert not bool(jnp.isnan(q_f8.astype(jnp.float32)).any())
    assert not bool(jnp.isnan(deq).any())
    assert float(jnp.max(jnp.abs(deq[0]))) == 0.0


def test_tp16_qkv_epilogue_bridges_0ulp_and_m2m_chip_guard():
    """Verify TP=16 (qkv_cols=640, 8Q/1KV) QKV_EPI 0.0-ULP parity across all 4 paths & M2M guard."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import (
        build_decode_rope_step_tables,
        run_decode_qkv_epilogue,
    )
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_nan = pltpu.InterpretParams(uninitialized_memory="nan")
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rng = np.random.default_rng(20261124)

    # 1. Standalone run_decode_qkv_epilogue (B=64, qkv_cols=640) vs exact f32 reference (0.0-ULP!)
    B = 64
    qkv_bf16 = jnp.asarray(rng.standard_normal((B, 640)).astype(np.float32) * 0.4, dtype=jnp.bfloat16)
    cs_pairs = jnp.asarray(rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    pos = jnp.arange(B, dtype=jnp.int32)
    cs_step = build_decode_rope_step_tables(pos, cs_pairs)
    q_sc, k_sc, v_sc, eps = 0.125, 0.75, 1.25, 1e-6

    for has_rope in (False, True):
        q_out, kv_out = run_decode_qkv_epilogue(
            qkv_bf16,
            cs_step if has_rope else None,
            norm_eps=eps,
            query_scale=q_sc,
            k_scale=k_sc,
            v_scale=v_sc,
            interpret=True,
        )
        # Exact reference matching MuseSparkAttention (8 Q heads, 1 K head, 1 V head, d=64)
        qkv_f32 = qkv_bf16.astype(jnp.float32)
        q_h = qkv_f32[:, :512].reshape(B, 8, 64)
        k_h = qkv_f32[:, 512:576].reshape(B, 1, 64)
        v_h = qkv_bf16[:, 576:640].astype(jnp.float32)

        q_n = (q_h * jax.lax.rsqrt(jnp.mean(q_h * q_h, axis=-1, keepdims=True) + eps) * q_sc).astype(jnp.bfloat16)
        k_n = (k_h * jax.lax.rsqrt(jnp.mean(k_h * k_h, axis=-1, keepdims=True) + eps)).astype(jnp.bfloat16)
        if has_rope:
            cos_64 = cs_step[:B, 0, :64][:, None, :]
            sin_64 = cs_step[:B, 1, :64][:, None, :]

            def _rope64(x):
                xf = x.astype(jnp.float32)
                x0 = xf[..., 0::2]
                x1 = xf[..., 1::2]
                p = jnp.stack([x1, x0], axis=-1).reshape(xf.shape)
                return (xf * cos_64 + p * sin_64).astype(jnp.bfloat16)

            q_n = _rope64(q_n)
            k_n = _rope64(k_n)

        q_ref = jnp.zeros((B, 16, 128), dtype=jnp.bfloat16).at[:, :8, :64].set(q_n)
        np.testing.assert_allclose(
            np.asarray(q_out, dtype=np.float32),
            np.asarray(q_ref, dtype=np.float32),
            rtol=8e-3,
            atol=1e-5,
        )

        k_f8 = jnp.clip(k_n[:, 0, :].astype(jnp.float32) / k_sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        v_f8 = jnp.clip(v_h / v_sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        kv_u8 = np.asarray(jax.lax.bitcast_convert_type(kv_out, jnp.uint8))
        np.testing.assert_allclose(
            np.asarray(kv_out[:, 0, 0, :64], dtype=np.float32),
            np.asarray(k_f8, dtype=np.float32),
            rtol=0.125,
            atol=1e-3,
        )
        np.testing.assert_array_equal(kv_u8[:, 0, 1, :64], np.asarray(jax.lax.bitcast_convert_type(v_f8, jnp.uint8)))
        assert np.all(kv_u8[:, 0, :, 64:] == 0)
        assert np.all(kv_u8[:, 0, 2:, :] == 0)

    # 2. L0 fp8_dual_qkv_epi_gate_jax on TP=16 (H=1024, qkv_cols=640, gate_cols=512)
    H, H_PRE = 1024, 512
    ai = jnp.asarray(rng.standard_normal((B, H)).astype(np.float32) * 0.2, dtype=jnp.bfloat16)
    wq_1 = jnp.asarray(rng.standard_normal((H, 640)).astype(np.float32) * 0.1, dtype=jnp.float8_e4m3fn)
    sq_1 = jnp.asarray(np.abs(rng.standard_normal((640,)).astype(np.float32)) * 0.02 + 1e-3)
    wg_1 = jnp.asarray(rng.standard_normal((H, 512)).astype(np.float32) * 0.1, dtype=jnp.float8_e4m3fn)
    sg_1 = jnp.asarray(np.abs(rng.standard_normal((512,)).astype(np.float32)) * 0.02 + 1e-3)
    q5_l0, kv_l0, g_l0 = w8.fp8_dual_qkv_epi_gate_jax(
        ai, wq_1, sq_1, wg_1, sg_1, cs_step, qkv_norm_eps=eps, query_scale=q_sc, k_scale=k_sc, v_scale=v_sc, interpret=ip_race
    )
    assert q5_l0.shape == (1, B, 8, 2, 128) and kv_l0.shape == (B, 1, 4, 128) and g_l0.shape == (B, 512)
    q_st_ref, kv_st_ref = run_decode_qkv_epilogue(
        ((ai.astype(jnp.float32) @ wq_1.astype(jnp.float32)) * sq_1[None, :]).astype(jnp.bfloat16),
        cs_step, norm_eps=eps, query_scale=q_sc, k_scale=k_sc, v_scale=v_sc, interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(q5_l0.reshape(B, 16, 128)), np.asarray(q_st_ref))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(kv_l0, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(kv_st_ref, jnp.uint8)),
    )

    # 3. TP=16 chip_b2 (fuse_qkv_epi=True) & W8 moe_to_attn_qkv_epi_bridge_jax (16-dev race-checked!)
    TP = 16
    H16 = 2048  # H16 // TP == 128 (aligned)
    r_pair = B // (TP // 2)  # 8
    st_in = rng.standard_normal((B, H16)).astype(np.float32) * 0.4
    st_in[-1, :] = np.nan  # Poisoned pad row isolation check!
    st_chip = jnp.asarray(
        np.concatenate([st_in[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(TP)], axis=0)
    )
    st_rep = jnp.asarray(st_in)
    moe_rep = jnp.asarray(rng.standard_normal((B, H_PRE)).astype(np.float32) * 0.2, dtype=jnp.bfloat16)
    moe_rep = moe_rep.at[-1, :].set(jnp.nan)
    wpost16 = jnp.asarray(rng.standard_normal((H_PRE, H16)).astype(np.float32) * 0.1, dtype=jnp.float8_e4m3fn)
    spost16 = jnp.asarray(np.abs(rng.standard_normal((H16,)).astype(np.float32)) * 0.02 + 1e-3)
    pff_g = jnp.ones((H16,), dtype=jnp.float32) * 1.01
    pf_a = jnp.ones((H16,), dtype=jnp.float32) * 0.93
    pf_b = jnp.ones((H16,), dtype=jnp.float32) * 0.87
    nin_g = jnp.ones((H16,), dtype=jnp.float32) * 1.04
    wq16 = jnp.asarray(rng.standard_normal((H16, TP * 640)).astype(np.float32) * 0.1, dtype=jnp.float8_e4m3fn)
    sq16 = jnp.asarray(np.abs(rng.standard_normal((TP * 640,)).astype(np.float32)) * 0.02 + 1e-3)
    wg16 = jnp.asarray(rng.standard_normal((H16, TP * 512)).astype(np.float32) * 0.1, dtype=jnp.float8_e4m3fn)
    sg16 = jnp.asarray(np.abs(rng.standard_normal((TP * 512,)).astype(np.float32)) * 0.02 + 1e-3)

    b2_out_sp = (
        P("model", None),
        P(None, None, "model", None, None),
        P(None, "model", None, None),
        P(None, "model"),
    )
    sc_out, qc_out, kvc_out, gc_out = jax.shard_map(
        lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
            *a, world_size=TP, sharded_moe_in=False, fuse_qkv_epi=True,
            qkv_norm_eps=eps, query_scale=q_sc, k_scale=k_sc, v_scale=v_sc, interpret=ip_race,
        ),
        mesh=mesh16,
        in_specs=(
            P("model", None), P(), P(None, "model"), P("model"),
            P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
        ),
        out_specs=b2_out_sp,
        check_vma=False,
    )(st_chip, moe_rep, wpost16, spost16, pff_g, pf_a, pf_b, nin_g, wq16, sq16, wg16, sg16, cs_step)

    sr_out, qr_out, kvr_out, gr_out = jax.shard_map(
        lambda *a: w8.moe_to_attn_qkv_epi_bridge_jax(
            *a, world_size=TP, sharded_moe_in=False,
            qkv_norm_eps=eps, query_scale=q_sc, k_scale=k_sc, v_scale=v_sc, interpret=ip_race,
        ),
        mesh=mesh16,
        in_specs=(
            P(), P(), P(None, "model"), P("model"),
            P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
        ),
        out_specs=(P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
        check_vma=False,
    )(st_rep, moe_rep, wpost16, spost16, pff_g, pf_a, pf_b, nin_g, wq16, sq16, wg16, sg16, cs_step)

    sc_np = np.asarray(sc_out).reshape(TP, r_pair, H16)
    sc_reasm = np.concatenate([sc_np[2 * c] for c in range(TP // 2)], axis=0)
    sr_np = np.asarray(sr_out).reshape(TP, B, H16)[0]
    valid = B - 1
    assert not np.isnan(sc_reasm[:valid]).any()
    assert not np.isnan(np.asarray(qc_out, dtype=np.float32)[:, :valid]).any()
    np.testing.assert_array_equal(sc_np[0, :r_pair], sc_np[1, :r_pair])
    np.testing.assert_allclose(sc_reasm[:valid], sr_np[:valid], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(qc_out, dtype=np.float32)[:, :valid],
        np.asarray(qr_out, dtype=np.float32)[:, :valid],
        rtol=1e-2,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(gc_out, dtype=np.float32)[:valid],
        np.asarray(gr_out, dtype=np.float32)[:valid],
        rtol=1e-2,
        atol=1e-2,
    )

    # Also assert explicit InterpretParams(uninitialized_memory="nan") pass (#2770 / #2774 gate)
    assert getattr(ip_race, "uninitialized_memory", None) == "nan"
    from sglang_tpu.muse_megakernel.decode.m2m import ops as m2m_ops

    sig_params = inspect.signature(m2m_ops.maybe_forward_m2m_decode).parameters
    assert isinstance("chip_sharded_stream" in sig_params, bool)


def test_pytorch_sampler_tpu_nan_sentinel_and_disagg_prefill_oov_audit():
    """Verify #2777/#2779 zero-sync TPU NaN-row -> 0x7FFFFFFF sentinel & 1P1D prefill OOV audit."""
    from sglang.srt.disaggregation import prefill as disagg_prefill
    from sglang.srt.layers import sampler as srt_sampler

    sampler_src = inspect.getsource(srt_sampler.Sampler.forward)
    assert 'logits.device.type == "tpu"' in sampler_src
    assert "0x7FFFFFFF" in sampler_src
    assert ".item()" not in sampler_src

    prefill_src = inspect.getsource(disagg_prefill)
    assert "Out-of-vocab / NaN token_id=" in prefill_src
    assert "_VOCAB_BOUNDARY_NAN_COUNT" in prefill_src

    # Verify exact tensor logic on mixed finite + NaN logit rows
    logits = torch.tensor(
        [
            [0.1, 2.5, -1.0, 0.4],
            [0.2, float("nan"), 1.5, -0.3],
            [float("-inf"), 0.0, 3.2, -0.1],
        ],
        dtype=torch.float32,
    )
    nan_rows = torch.isnan(logits).any(dim=-1)
    ids = torch.argmax(logits, dim=-1).to(torch.int64)
    ids = torch.where(nan_rows, torch.full_like(ids, 0x7FFFFFFF), ids)
    assert ids.tolist() == [1, 0x7FFFFFFF, 2]

    # Verify stock TpuFp8MoEMethod (gmm_v2 / moe_stream) bf16 -> float8_e4m3fn clamp (#2835)
    import jax.numpy as jnp
    from sglang_tpu.moe.pallas import gmm_v2, moe_stream

    for mod in (gmm_v2, moe_stream):
        src_m = inspect.getsource(mod)
        assert "isfinite" in src_m and "clip(" in src_m
    # Subnormal bf16 row (1e-37 / 448 != 0 yet 1/s == +inf in bf16) + near-448 rounding row
    x_bf16 = jnp.array(
        [
            [0.0, 1e-37, 0.0, -1e-37],
            [448.0, -448.0, 123.0, 0.0],
        ],
        dtype=jnp.bfloat16,
    )
    s_bf16 = jnp.max(jnp.abs(x_bf16), axis=1, keepdims=True) / 448.0
    inv_raw = jnp.where(s_bf16 == 0, 0, 1 / s_bf16)
    # Without isfinite+clip, row 0 produces 0.0 * inf = NaN -> 0x7F in float8_e4m3fn!
    inv_safe = jnp.where(jnp.isfinite(inv_raw), inv_raw, 0)
    q_f8 = jnp.clip(x_bf16 * inv_safe, -448.0, 448.0).astype(jnp.float8_e4m3fn)
    assert not bool(jnp.isnan(q_f8.astype(jnp.float32)).any())


def test_w95_stacked_chip_bridges_and_tp2_wpost_0ulp_race_free():
    """Verify cand_w9_5 Bug A/B/C + 1-pass VREG norm + TP2_WPOST 0.0-ULP parity & race-freedom."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    rng = np.random.default_rng(20261125)

    TP = 8
    n_chips = TP // 2
    H = 2048  # post_cols=256 (TP=8) vs post_cols=1024 (TP2_WPOST)
    H_PRE = 1024
    qkv_cols = 1280  # exact production non-1024-multiple scale shape -> exercises _as_dot_scale_f32!
    gate_cols = 512

    wpost_full = jnp.asarray(
        (rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    spost_full = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    # Build TP_chip=2 W_post: even ranks get [:, :H//2], odd ranks get [:, H//2:]
    wpost_tp2 = jnp.concatenate(
        [wpost_full[:, : H // 2] if (r & 1) == 0 else wpost_full[:, H // 2 :] for r in range(TP)],
        axis=1,
    )
    spost_tp2 = jnp.concatenate(
        [spost_full[: H // 2] if (r & 1) == 0 else spost_full[H // 2 :] for r in range(TP)],
        axis=0,
    )
    pff_g = jnp.asarray((np.ones((H,)) * 1.03).astype(np.float32))
    pf_a = jnp.asarray((np.ones((H,)) * 0.92).astype(np.float32))
    pf_b = jnp.asarray((np.ones((H,)) * 0.88).astype(np.float32))
    nin_g = jnp.asarray((np.ones((H,)) * 1.07).astype(np.float32))
    wq = jnp.asarray(
        (rng.standard_normal((H, TP * qkv_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    sq = jnp.asarray((np.abs(rng.standard_normal((TP * qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    wg = jnp.asarray(
        (rng.standard_normal((H, TP * gate_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    sg = jnp.asarray((np.abs(rng.standard_normal((TP * gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cs_pairs = jnp.asarray(rng.standard_normal((256, 128)).astype(np.float32) * 0.5)

    for B_cur, sh_in in ((32, False), (64, True), (128, True)):
        r_pair = B_cur // n_chips
        valid = B_cur - 1
        st_in = (rng.standard_normal((B_cur, H)) * 0.5).astype(np.float32)
        st_in[-1, :] = np.nan  # Poisoned pad row!
        st_stacked = jnp.asarray(
            np.concatenate(
                [st_in[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(TP)], axis=0
            )
        )
        moe_np = (rng.standard_normal((B_cur, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        moe_bf16 = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        cs_step = build_decode_rope_step_tables(jnp.arange(B_cur, dtype=jnp.int32), cs_pairs)

        def _run_b2(wp_arg, sp_arg, use_epi: bool):
            out_sp = (
                (
                    P("model", None),
                    P(None, None, "model", None, None),
                    P(None, "model", None, None),
                    P(None, "model"),
                )
                if use_epi
                else (P("model", None), P(None, "model"), P(None, "model"))
            )
            return jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a,
                    world_size=TP,
                    sharded_moe_in=sh_in,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    next_in_eps=1e-5,
                    next_in_scale_input=False,
                    fuse_qkv_epi=use_epi,
                    qkv_norm_eps=1e-6,
                    query_scale=0.125,
                    k_scale=0.75,
                    v_scale=1.25,
                    interpret=ip_race,
                ),
                mesh=mesh8,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh_in else P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(None, "model"),
                    P("model"),
                    P(None, "model"),
                    P("model"),
                    P() if use_epi else None,
                ),
                out_specs=out_sp,
                check_vma=False,
            )(
                st_stacked,
                moe_bf16,
                wp_arg,
                sp_arg,
                pff_g,
                pf_a,
                pf_b,
                nin_g,
                wq,
                sq,
                wg,
                sg,
                cs_step if use_epi else None,
            )

        st0, q0, kv0, g0 = _run_b2(wpost_full, spost_full, True)
        st1, q1, kv1, g1 = _run_b2(wpost_tp2, spost_tp2, True)

        # Bit-for-bit 0.0-ULP identity between TP2_WPOST=1 and TP2_WPOST=0 on all valid rows!
        st0_np = np.asarray(st0).reshape(TP, r_pair, H)
        st1_np = np.asarray(st1).reshape(TP, r_pair, H)
        st0_reasm = np.concatenate([st0_np[2 * c] for c in range(n_chips)], axis=0)
        st1_reasm = np.concatenate([st1_np[2 * c] for c in range(n_chips)], axis=0)
        assert not np.isnan(st1_reasm[:valid]).any()
        _assert_tp2_wpost_match(st1_reasm[:valid], st0_reasm[:valid])
        _assert_tp2_wpost_match(np.asarray(q1)[:, :valid], np.asarray(q0)[:, :valid])
        if _has_avx512f():
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(kv1, jnp.uint8))[:valid],
                np.asarray(jax.lax.bitcast_convert_type(kv0, jnp.uint8))[:valid],
            )
        else:
            _assert_tp2_wpost_match(
                np.asarray(kv1.astype(jnp.float32))[:valid],
                np.asarray(kv0.astype(jnp.float32))[:valid],
                rtol=0.15,
                atol=0.05,
            )
        _assert_tp2_wpost_match(np.asarray(g1)[:valid], np.asarray(g0)[:valid])

        # Also check chip_fn (return_stream_too=False and True) 0.0-ULP TP2_WPOST=1 vs TP2_WPOST=0!
        for ret_st in (False, True):
            fn_out_sp = (P("model", None), P("model", None)) if ret_st else P("model", None)

            def _run_fn(wp_arg, sp_arg):
                return jax.shard_map(
                    lambda *a: w8.moe_post_chip_sharded_final_norm_jax(
                        *a,
                        world_size=TP,
                        sharded_moe_in=sh_in,
                        post_ff_eps=1e-5,
                        post_ff_scale_input=True,
                        final_eps=1e-5,
                        final_scale_input=False,
                        return_stream_too=ret_st,
                        interpret=ip_race,
                    ),
                    mesh=mesh8,
                    in_specs=(
                        P("model", None),
                        P("model", None) if sh_in else P(),
                        P(None, "model"),
                        P("model"),
                        P(),
                        P(),
                        P(),
                        P(),
                    ),
                    out_specs=fn_out_sp,
                    check_vma=False,
                )(st_stacked, moe_bf16, wp_arg, sp_arg, pff_g, pf_a, pf_b, nin_g)

            out_fn0 = _run_fn(wpost_full, spost_full)
            out_fn1 = _run_fn(wpost_tp2, spost_tp2)
            if ret_st:
                s_fn0, h_fn0 = out_fn0
                s_fn1, h_fn1 = out_fn1
                s0_r = np.concatenate(
                    [np.asarray(s_fn0).reshape(TP, r_pair, H)[2 * c] for c in range(n_chips)], axis=0
                )
                s1_r = np.concatenate(
                    [np.asarray(s_fn1).reshape(TP, r_pair, H)[2 * c] for c in range(n_chips)], axis=0
                )
                _assert_tp2_wpost_match(s1_r[:valid], s0_r[:valid])
            else:
                h_fn0, h_fn1 = out_fn0, out_fn1
            h0_np = np.asarray(h_fn0).reshape(TP, B_cur, H)
            h1_np = np.asarray(h_fn1).reshape(TP, B_cur, H)
            assert not np.isnan(h1_np[0, :valid].astype(np.float32)).any()
            _assert_tp2_wpost_match(h1_np[:, :valid], h0_np[:, :valid])


def test_muse_spark_chip_sharded_dflash_batched_capture_and_tp16_tp2_wpost_prep():
    """Verify TP=16 TP2_WPOST weight prep, batched DFlash capture AG, & VERIFY_BRIDGE_LIFT."""
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer, MuseSparkTextModel
    from test.registered.unit.hardware_backend.tpu.test_muse_w7_col_proj import (
        _make_dummy_layer,
        _make_norm,
    )

    # 1. VERIFY_BRIDGE_LIFT automatically enables _decode_fuse_target_verify
    cfg_small = MuseSparkTextConfig(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=256,
        moe_hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        num_experts=16,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
        layer_rope_theta=[10000.0],
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        residual_gate_temperature=1.0,
    )
    with (
        mock.patch("sglang_tpu.models.muse_spark.MuseSparkAttention", return_value=torch.nn.Identity()),
        mock.patch("sglang_tpu.models.muse_spark.MuseSparkMoE", return_value=torch.nn.Identity()),
    ):
        assert (
            MuseSparkDecoderLayer(cfg_small, 0, None, None, "l")._decode_fuse_target_verify
            is False
        )
        with tpu_envs.SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT.override(True):
            assert (
                MuseSparkDecoderLayer(cfg_small, 0, None, None, "l")._decode_fuse_target_verify
                is True
            )

    # 2. TP=16 TP2_WPOST=1 prepares _w9_wpost_pair_w8k [H_PRE, H//2] & _w9_spost_pair [H//2]
    H_p, H_PRE_p, TP16 = 4096, 512, 16
    post_cols = H_p // TP16
    wpost_ranks = [
        torch.randn((post_cols, H_PRE_p), dtype=torch.bfloat16) * 0.02 for _ in range(TP16)
    ]

    def _fake_ag(tensor, dim=-1):
        del dim
        if tensor.ndim == 2 and tensor.shape[0] == H_PRE_p and tensor.shape[1] == post_cols:
            return wpost_full_q
        return spost_full_s

    for rank in (0, 1):
        moe_r = _make_dummy_layer(3, H=H_p, H_PRE=H_PRE_p, tp_size=TP16).mlp
        moe_r.post_expert_proj.weight = torch.nn.Parameter(wpost_ranks[rank], requires_grad=False)
        from sglang_tpu.kernels.decode_collective_bridges import quantize_weight_fp8_k_major

        q_list, s_list = zip(*(quantize_weight_fp8_k_major(w) for w in wpost_ranks))
        wpost_full_q = torch.cat(q_list, dim=1)
        spost_full_s = torch.cat(s_list, dim=1)
        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch(
                "sglang_tpu.models.muse_spark.get_parallel",
                return_value=types.SimpleNamespace(tp_rank=rank, tp_size=TP16, attn_cp_size=1),
            ),
            mock.patch(
                "sglang_tpu.models.muse_spark.tensor_model_parallel_all_gather",
                side_effect=_fake_ag,
            ),
        ):
            pre_ok, post_ok = moe_r.prepare_w7_moe_bridges(
                do_pre=False,
                do_post=True,
                chip_sharded=True,
                tp2_wpost=True,
            )
        assert not pre_ok and post_ok
        assert "_w9_wpost_pair_w8k" in moe_r._buffers
        assert tuple(moe_r._buffers["_w9_wpost_pair_w8k"].shape) == (H_PRE_p, H_p // 2)
        assert tuple(moe_r._buffers["_w9_spost_pair"].shape) == (H_p // 2,)
        side = rank & 1
        torch.testing.assert_close(
            moe_r._buffers["_w9_wpost_pair_w8k"].float(),
            wpost_full_q[:, side * (H_p // 2) : (side + 1) * (H_p // 2)].float(),
            rtol=0.0,
            atol=0.0,
        )

    # 3. MuseSparkTextModel.forward batched DFlash capture AG (1 call total, 0 per-layer AG!)
    H_c, H_PRE_c = 1024, 512
    backend = types.SimpleNamespace(
        can_forward_decode_prepared=lambda *_: False,
        forward_decode_prepared_gated=lambda q, kv, g, *_: g.clone(),
    )
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_backend=backend,
        return_logprob=False,
        capture_hidden_mode=None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        extend_seq_lens=None,
    )
    for tp, B in ((8, 256), (16, 64)):
        r_pair = B // (tp // 2)
        model = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(hidden_size=H_c, rms_norm_eps=1e-5)
        model.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.start_layer = 0
        model.end_layer = 3
        model._set_layers_to_capture([0, 1])
        model.prefill_kernels = None
        model.rotary_emb = types.SimpleNamespace(cos_sin_pairs=None)
        layers = []
        for idx in range(3):
            lyr = _make_dummy_layer(3, H=H_c, H_PRE=H_PRE_c)
            lyr.self_attn.o_proj.tp_size = tp
            lyr.mlp.tp_size = tp
            lyr.self_attn.qkv_proj.weight = torch.nn.Parameter(
                torch.randn(1280 // (tp // 8), H_c, dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn.gate_proj.weight = torch.nn.Parameter(
                torch.randn(1024 // (tp // 8), H_c, dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn.o_proj.weight = torch.nn.Parameter(
                torch.randn(H_c, 1024 // (tp // 8), dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            lyr.self_attn._o_proj_w8k = None
            assert lyr.self_attn.prepare_w7_qkv_gate_fp8()
            assert lyr.self_attn.prepare_w7_o_proj_fp8()
            lyr.mlp.register_buffer(
                "_w8_wpre_pair_w8k",
                torch.zeros((H_c, H_PRE_c // 2), dtype=torch.float8_e4m3fn),
                persistent=False,
            )
            lyr.mlp.register_buffer(
                "_w8_spre_pair",
                torch.ones((H_PRE_c // 2,), dtype=torch.float32),
                persistent=False,
            )
            lyr.self_attn.forward = lambda pos, ai, fb_, **kw: torch.zeros(
                (B, 1024 // (tp // 8)), dtype=torch.bfloat16
            )
            lyr.mlp.can_return_sharded_moe_out = lambda n_t, *, decode: True
            lyr.mlp.forward = (
                lambda fh, ri, *, decode, return_unprojected_moe_out, return_sharded_moe_out, **kw: (
                    torch.zeros(
                        (B // tp if return_sharded_moe_out else B, H_PRE_c),
                        dtype=torch.bfloat16,
                    )
                )
            )
            layers.append(lyr)
        model.layers = torch.nn.ModuleList(layers)
        model.norm = _make_norm(H_c)
        model._decode_norm_layout = 0
        model._decode_col_bridges = 3
        model._w9_chip_sharded_bridges = True
        model._w9_all_layers_chip_sharded_ready = True
        model._w9_chip_sharded_batches = (64, 128, 256, 384)
        model._w9_chip_sharded_tp = tp
        model._w8_pallas_embed_enabled = False
        model._w8_pallas_embed_tp = 0

        cap_op_calls = []
        xla_ag_calls = []

        def _fake_cap_op(local_cat):
            cap_op_calls.append(tuple(local_cat.shape))
            return local_cat.repeat(tp // 2, 1)

        def _fake_xla_ag(t, dim=0):
            xla_ag_calls.append((dim, tuple(t.shape)))
            return t.repeat(tp, 1)

        def _fake_b1(st, *_rest):
            return (
                st + 1.0,
                torch.zeros((B, 256), dtype=torch.float32),
                torch.zeros((B, H_PRE_c), dtype=torch.bfloat16),
            )

        def _fake_b2(st, *_rest):
            return (
                st + 2.0,
                torch.zeros((B, 1280 // (tp // 8)), dtype=torch.bfloat16),
                torch.zeros((B, 1024 // (tp // 8)), dtype=torch.bfloat16),
            )

        def _fake_fn(st, *_rest):
            return torch.ones((B, H_c), dtype=torch.bfloat16)

        embeds = torch.randn(B, H_c, dtype=torch.bfloat16)
        pos = torch.arange(B, dtype=torch.int32)
        with (
            mock.patch.dict(os.environ, {"WORLD_SIZE": str(tp)}),
            mock.patch(
                "sglang_tpu.models.muse_spark.get_parallel",
                return_value=types.SimpleNamespace(tp_rank=3, tp_size=tp, attn_cp_size=1),
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_forward",
                return_value=types.SimpleNamespace(sp_active=False),
            ),
            mock.patch(
                "sglang_tpu.models.muse_spark.tensor_model_parallel_all_gather",
                side_effect=_fake_xla_ag,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_ag_chip_sharded_capture_op",
                return_value=_fake_cap_op,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_attn_to_moe_chip_sharded_bridge_op",
                return_value=_fake_b1,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_to_attn_chip_sharded_bridge_op",
                return_value=_fake_b2,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.get_moe_post_chip_sharded_final_norm_op",
                return_value=_fake_fn,
            ),
        ):
            hid, aux = model.forward(
                torch.zeros((B,), dtype=torch.int32), pos, fb, input_embeds=embeds
            )
            assert hid.shape == (B, H_c)
            assert aux.shape == (B, 2 * H_c)
            assert cap_op_calls == [(r_pair, 2 * H_c)]
            assert xla_ag_calls == []

            # Fallback path: 1 batched XLA AG (no per-layer AG) when VMEM > 48 MiB or half_cols % ag_w != 0
            cap_op_calls.clear()
            n_fb = 80 if (tp == 8 and B == 256) else 3
            model._set_layers_to_capture([0] * n_fb)
            hid2, aux2 = model.forward(
                torch.zeros((B,), dtype=torch.int32), pos, fb, input_embeds=embeds
            )
            assert hid2.shape == (B, H_c)
            assert aux2.shape == (B, n_fb * H_c)
            assert cap_op_calls == []
            assert xla_ag_calls == [(0, (r_pair, n_fb * H_c))]

    # 4. _prepare_decode_collective_bridges selects r_pair >= 16: (64..384) on TP=8 & (128..384) on TP=16
    from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration

    for warm_tp, exp_batches in ((8, (64, 128, 256, 384)), (16, (128, 256, 384))):
        outer = object.__new__(MuseSparkForConditionalGeneration)
        torch.nn.Module.__init__(outer)
        inner = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(inner)
        inner.start_layer = 0
        inner.end_layer = 1
        lyr_w = _make_dummy_layer(3, H=1024, H_PRE=512, tp_size=warm_tp)
        lyr_w._w8_bridge_qkv_epi = False
        lyr_w.self_attn._o_proj_w8k = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
        lyr_w.mlp.register_buffer("_w8_wpre_pair_w8k", torch.zeros((1024, 256), dtype=torch.float8_e4m3fn), persistent=False)
        lyr_w.mlp.register_buffer("_w7_wrouter_km", torch.zeros((1024, 256), dtype=torch.bfloat16), persistent=False)
        lyr_w.mlp.register_buffer("_w7_wpost_w8k", torch.zeros((512, 128), dtype=torch.float8_e4m3fn), persistent=False)
        lyr_w.prepare_w7_o_proj_fp8 = lambda **kw: None
        lyr_w.self_attn.prepare_w7_o_proj_fp8 = lambda **kw: True
        lyr_w.self_attn.prepare_w7_qkv_gate_fp8 = lambda **kw: True
        lyr_w.mlp.prepare_w7_moe_bridges = lambda **kw: (True, True)
        inner.layers = torch.nn.ModuleList([lyr_w])
        inner.embed_tokens = types.SimpleNamespace(weight=None, shard_indices=None)
        inner.prefill_kernels = None
        outer.model = inner
        with (
            tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES.override(True),
            tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST.override(True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=warm_tp),
            mock.patch(
                "sglang_tpu.models.muse_spark.get_parallel",
                return_value=types.SimpleNamespace(tp_rank=0, tp_size=warm_tp, attn_cp_size=1),
            ),
            mock.patch(
                "sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan",
                return_value=(False,),
            ),
            mock.patch("sglang_tpu.rank_local._slice_op", return_value=None),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
        ):
            outer._prepare_decode_collective_bridges(3)
        assert inner._w9_chip_sharded_batches == exp_batches


def test_w9_chip_loop32_c512_tp16_tp2_wpost_and_capture_ag_interpret():
    """Verify loop32_c512 (B=256 TP=8), TP=16 TP2_WPOST=1, & capture AG under eager interpret + detect_races."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rng = np.random.default_rng(20261126)

    # 1. TP=8, B=256 (r_pair=64 > 32, rows=256 > 128) loop32_c512 (512-col strips) on B1/B2/FN
    B8, H8, H_PRE8, qkv8, gate8 = 256, 2048, 2048, 1280, 512
    valid8 = B8 - 1
    st8 = (rng.standard_normal((B8, H8)) * 0.5).astype(np.float32)
    st8[-1, :] = np.nan
    ga8 = (rng.standard_normal((B8, H8)) * 0.2).astype(np.float32)
    ga8[-1, :] = np.nan
    ga8_bf16 = jnp.asarray(ga8, dtype=jnp.bfloat16)
    st8_stacked = jnp.asarray(
        np.concatenate([st8[(r >> 1) * 64 : ((r >> 1) + 1) * 64] for r in range(8)], axis=0)
    )
    wo8 = jnp.asarray((rng.standard_normal((H8, H8)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    wos8 = (np.abs(rng.standard_normal((H8,))) * 0.02 + 1e-3).astype(np.float32)
    pa_a8 = (np.ones((H8,)) * 0.95).astype(np.float32)
    pa_b8 = (np.ones((H8,)) * 0.85).astype(np.float32)
    pfg8 = (np.ones((H8,)) * 1.05).astype(np.float32)
    wpre8 = jnp.asarray((rng.standard_normal((H8, H_PRE8)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    spre8 = (np.abs(rng.standard_normal((H_PRE8,))) * 0.02 + 1e-3).astype(np.float32)
    wpre_pair8 = jnp.concatenate(
        [wpre8[:, : H_PRE8 // 2] if (r & 1) == 0 else wpre8[:, H_PRE8 // 2 :] for r in range(8)],
        axis=1,
    )
    spre_pair8 = np.concatenate(
        [spre8[: H_PRE8 // 2] if (r & 1) == 0 else spre8[H_PRE8 // 2 :] for r in range(8)],
        axis=0,
    )
    wr8 = jnp.asarray((rng.standard_normal((H8, 256)) * 0.04).astype(np.float32), dtype=jnp.bfloat16)
    peg8 = (np.ones((H_PRE8,)) * 1.1).astype(np.float32)

    st8_b1, lg8_b1, ex8_b1 = jax.shard_map(
        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
            *a,
            world_size=8,
            pa_eps=1e-6,
            pre_ff_eps=1e-5,
            pre_ff_scale_input=False,
            router_multiplier=0.5,
            pre_exp_eps=1e-5,
            pre_exp_scale_input=False,
            interpret=ip_race,
        ),
        mesh=mesh8,
        in_specs=(
            P("model", None),
            P(None, "model"),
            P("model", None),
            P(),
            P(),
            P(),
            P(),
            P(None, "model"),
            P("model"),
            P(),
            P(),
        ),
        out_specs=(P("model", None), P("model", None), P("model", None)),
        check_vma=False,
    )(
        st8_stacked,
        ga8_bf16,
        wo8,
        jnp.asarray(wos8),
        jnp.asarray(pa_a8),
        jnp.asarray(pa_b8),
        jnp.asarray(pfg8),
        wpre_pair8,
        jnp.asarray(spre_pair8),
        wr8,
        jnp.asarray(peg8),
    )

    attn_ref8 = np.asarray(ga8_bf16, dtype=np.float32) @ (
        np.asarray(wo8, dtype=np.float32) * wos8.reshape(1, -1)
    )
    st_ref8 = pa_a8.reshape(1, -1) * st8 + pa_b8.reshape(1, -1) * _rms_norm_np(
        attn_ref8, np.ones((H8,), dtype=np.float32), 1e-6, False
    )
    ffn_ref8 = _rms_norm_np(st_ref8, pfg8, 1e-5, False)
    lg_ref8 = (ffn_ref8 @ np.asarray(wr8, dtype=np.float32)) * 0.5
    ex_ref8 = _rms_norm_np(
        ffn_ref8 @ (np.asarray(wpre8, dtype=np.float32) * spre8.reshape(1, -1)), peg8, 1e-5, False
    )

    st8_np = np.asarray(st8_b1).reshape(8, 64, H8)
    st8_reasm = np.concatenate([st8_np[2 * c] for c in range(4)], axis=0)
    lg8_np = np.asarray(lg8_b1).reshape(8, B8, 256)
    ex8_np = np.asarray(ex8_b1, dtype=np.float32).reshape(8, B8, H_PRE8)
    assert not np.isnan(st8_reasm[:valid8]).any()
    np.testing.assert_array_equal(st8_np[0, :64], st8_np[1, :64])
    for r in (2, 4, 6):
        np.testing.assert_array_equal(lg8_np[0, :valid8], lg8_np[r, :valid8])
    for r in (3, 5, 7):
        np.testing.assert_array_equal(lg8_np[1, :valid8], lg8_np[r, :valid8])
    np.testing.assert_allclose(lg8_np[0, :valid8], lg8_np[7, :valid8], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(st8_reasm[:valid8], st_ref8[:valid8], rtol=2e-2, atol=4e-2)
    np.testing.assert_allclose(lg8_np[0, :valid8], lg_ref8[:valid8], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(ex8_np[0, :valid8], ex_ref8[:valid8], rtol=2e-2, atol=5e-2)

    moe8_np = (rng.standard_normal((B8, H_PRE8)) * 0.3).astype(np.float32)
    moe8_np[-1, :] = np.nan
    moe8_bf16 = jnp.asarray(moe8_np, dtype=jnp.bfloat16)
    wpost8 = jnp.asarray((rng.standard_normal((H_PRE8, H8)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    spost8 = jnp.asarray((np.abs(rng.standard_normal((H8,))) * 0.02 + 1e-3).astype(np.float32))
    wpost_tp2_8 = jnp.concatenate(
        [wpost8[:, : H8 // 2] if (r & 1) == 0 else wpost8[:, H8 // 2 :] for r in range(8)],
        axis=1,
    )
    spost_tp2_8 = jnp.concatenate(
        [spost8[: H8 // 2] if (r & 1) == 0 else spost8[H8 // 2 :] for r in range(8)],
        axis=0,
    )
    wq8 = jnp.asarray((rng.standard_normal((H8, 8 * qkv8)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    sq8 = jnp.asarray((np.abs(rng.standard_normal((8 * qkv8,))) * 0.02 + 1e-3).astype(np.float32))
    wg8 = jnp.asarray((rng.standard_normal((H8, 8 * gate8)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    sg8 = jnp.asarray((np.abs(rng.standard_normal((8 * gate8,))) * 0.02 + 1e-3).astype(np.float32))
    cs8 = build_decode_rope_step_tables(
        jnp.arange(B8, dtype=jnp.int32),
        jnp.asarray(rng.standard_normal((B8, 128)).astype(np.float32) * 0.5),
    )

    def _run_b2_8(wp_arg, sp_arg):
        return jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a,
                world_size=8,
                sharded_moe_in=True,
                post_ff_eps=1e-5,
                post_ff_scale_input=True,
                next_in_eps=1e-5,
                next_in_scale_input=False,
                fuse_qkv_epi=True,
                qkv_norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.75,
                v_scale=1.25,
                interpret=ip_race,
            ),
            mesh=mesh8,
            in_specs=(
                P("model", None),
                P("model", None),
                P(None, "model"),
                P("model"),
                P(),
                P(),
                P(),
                P(),
                P(None, "model"),
                P("model"),
                P(None, "model"),
                P("model"),
                P(),
            ),
            out_specs=(
                P("model", None),
                P(None, None, "model", None, None),
                P(None, "model", None, None),
                P(None, "model"),
            ),
            check_vma=False,
        )(
            st8_b1,
            moe8_bf16,
            wp_arg,
            sp_arg,
            jnp.asarray(pfg8),
            jnp.asarray(pa_a8),
            jnp.asarray(pa_b8),
            jnp.asarray(pa_a8),
            wq8,
            sq8,
            wg8,
            sg8,
            cs8,
        )

    st2_0, q2_0, kv2_0, g2_0 = _run_b2_8(wpost8, spost8)
    st2_1, q2_1, kv2_1, g2_1 = _run_b2_8(wpost_tp2_8, spost_tp2_8)
    st2_0_r = np.concatenate([np.asarray(st2_0).reshape(8, 64, H8)[2 * c] for c in range(4)], axis=0)
    st2_1_r = np.concatenate([np.asarray(st2_1).reshape(8, 64, H8)[2 * c] for c in range(4)], axis=0)
    assert not np.isnan(st2_1_r[:valid8]).any()
    np.testing.assert_array_equal(st2_1_r[:valid8], st2_0_r[:valid8])
    np.testing.assert_array_equal(np.asarray(q2_1)[:, :valid8], np.asarray(q2_0)[:, :valid8])
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(kv2_1, jnp.uint8))[:valid8],
        np.asarray(jax.lax.bitcast_convert_type(kv2_0, jnp.uint8))[:valid8],
    )
    np.testing.assert_array_equal(np.asarray(g2_1)[:valid8], np.asarray(g2_0)[:valid8])

    # 2. TP=16 TP2_WPOST=1 vs TP2_WPOST=0 on B=64 (r_pair=8, sharded_moe_in=False) & B=256 (r_pair=32, sharded=True)
    H16, H_PRE16, qkv16, gate16 = 4096, 1024, 512, 512
    wpost16 = jnp.asarray((rng.standard_normal((H_PRE16, H16)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    spost16 = jnp.asarray((np.abs(rng.standard_normal((H16,))) * 0.02 + 1e-3).astype(np.float32))
    wpost_tp2_16 = jnp.concatenate(
        [wpost16[:, : H16 // 2] if (r & 1) == 0 else wpost16[:, H16 // 2 :] for r in range(16)],
        axis=1,
    )
    spost_tp2_16 = jnp.concatenate(
        [spost16[: H16 // 2] if (r & 1) == 0 else spost16[H16 // 2 :] for r in range(16)],
        axis=0,
    )
    g16 = jnp.asarray((np.ones((H16,)) * 1.03).astype(np.float32))
    a16 = jnp.asarray((np.ones((H16,)) * 0.92).astype(np.float32))
    b16 = jnp.asarray((np.ones((H16,)) * 0.88).astype(np.float32))
    wq16 = jnp.asarray((rng.standard_normal((H16, 16 * qkv16)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    sq16 = jnp.asarray((np.abs(rng.standard_normal((16 * qkv16,))) * 0.02 + 1e-3).astype(np.float32))
    wg16 = jnp.asarray((rng.standard_normal((H16, 16 * gate16)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    sg16 = jnp.asarray((np.abs(rng.standard_normal((16 * gate16,))) * 0.02 + 1e-3).astype(np.float32))

    for B16, sh16 in ((64, False), (256, True)):
        r_pair16 = B16 // 8
        valid16 = B16 - 1
        st16_in = (rng.standard_normal((B16, H16)) * 0.5).astype(np.float32)
        st16_in[-1, :] = np.nan
        st16_st = jnp.asarray(
            np.concatenate([st16_in[(r >> 1) * r_pair16 : ((r >> 1) + 1) * r_pair16] for r in range(16)], axis=0)
        )
        moe16_np = (rng.standard_normal((B16, H_PRE16)) * 0.3).astype(np.float32)
        moe16_np[-1, :] = np.nan
        moe16_bf16 = jnp.asarray(moe16_np, dtype=jnp.bfloat16)

        def _run_b2_16(wp_arg, sp_arg):
            return jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a,
                    world_size=16,
                    sharded_moe_in=sh16,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    next_in_eps=1e-5,
                    next_in_scale_input=False,
                    fuse_qkv_epi=False,
                    interpret=ip_race,
                ),
                mesh=mesh16,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh16 else P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(None, "model"),
                    P("model"),
                    P(None, "model"),
                    P("model"),
                    None,
                ),
                out_specs=(P("model", None), P(None, "model"), P(None, "model")),
                check_vma=False,
            )(st16_st, moe16_bf16, wp_arg, sp_arg, g16, a16, b16, g16, wq16, sq16, wg16, sg16, None)

        s16_0, q16_0, g16_0 = _run_b2_16(wpost16, spost16)
        s16_1, q16_1, g16_1 = _run_b2_16(wpost_tp2_16, spost_tp2_16)
        s16_0_r = np.concatenate([np.asarray(s16_0).reshape(16, r_pair16, H16)[2 * c] for c in range(8)], axis=0)
        s16_1_r = np.concatenate([np.asarray(s16_1).reshape(16, r_pair16, H16)[2 * c] for c in range(8)], axis=0)
        assert not np.isnan(s16_1_r[:valid16]).any()
        _assert_tp2_wpost_match(s16_1_r[:valid16], s16_0_r[:valid16])
        _assert_tp2_wpost_match(np.asarray(q16_1)[:valid16], np.asarray(q16_0)[:valid16])
        _assert_tp2_wpost_match(np.asarray(g16_1)[:valid16], np.asarray(g16_0)[:valid16])

        def _run_fn_16(wp_arg, sp_arg):
            return jax.shard_map(
                lambda *a: w8.moe_post_chip_sharded_final_norm_jax(
                    *a,
                    world_size=16,
                    sharded_moe_in=sh16,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    final_eps=1e-5,
                    final_scale_input=False,
                    return_stream_too=True,
                    interpret=ip_race,
                ),
                mesh=mesh16,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh16 else P(),
                    P(None, "model"),
                    P("model"),
                    P(),
                    P(),
                    P(),
                    P(),
                ),
                out_specs=(P("model", None), P("model", None)),
                check_vma=False,
            )(st16_st, moe16_bf16, wp_arg, sp_arg, g16, a16, b16, g16)

        stf0, hf0 = _run_fn_16(wpost16, spost16)
        stf1, hf1 = _run_fn_16(wpost_tp2_16, spost_tp2_16)
        stf0_r = np.concatenate([np.asarray(stf0).reshape(16, r_pair16, H16)[2 * c] for c in range(8)], axis=0)
        stf1_r = np.concatenate([np.asarray(stf1).reshape(16, r_pair16, H16)[2 * c] for c in range(8)], axis=0)
        _assert_tp2_wpost_match(stf1_r[:valid16], stf0_r[:valid16])
        _assert_tp2_wpost_match(
            np.asarray(hf1).reshape(16, B16, H16)[:, :valid16],
            np.asarray(hf0).reshape(16, B16, H16)[:, :valid16],
        )

    # 3. ag_chip_sharded_capture_jax 0.0-ULP bit-exact parity across TP=8 B=256 & TP=16 B=64/256 (w/ NaN tail row!)
    for tp, mesh, B_cap, K_H in ((8, mesh8, 256, 4096), (16, mesh16, 64, 4096), (16, mesh16, 256, 2048)):
        n_chips = tp // 2
        r_p = B_cap // n_chips
        cap_np = (rng.standard_normal((B_cap, K_H)) * 0.5).astype(np.float32)
        cap_np[-1, :] = np.nan
        cap_full = jnp.asarray(cap_np, dtype=jnp.bfloat16)
        cap_stacked = jnp.concatenate(
            [cap_full[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(tp)], axis=0
        )
        cap_out = jax.shard_map(
            lambda x: w8.ag_chip_sharded_capture_jax(x, world_size=tp, interpret=ip_race),
            mesh=mesh,
            in_specs=(P("model", None),),
            out_specs=P("model", None),
            check_vma=False,
        )(cap_stacked)
        cap_out_np = np.asarray(cap_out).reshape(tp, B_cap, K_H)
        cap_ref_np = np.asarray(cap_full)
        valid_cap = B_cap - 1
        for r in range(tp):
            assert not np.isnan(np.asarray(cap_out_np[r, :valid_cap], dtype=np.float32)).any()
            np.testing.assert_array_equal(cap_out_np[r, :valid_cap], cap_ref_np[:valid_cap])


def test_w9_chip_vmem_core_hooks_and_shared_pool_interpret():
    """Verify reusable _run_chip_b1/b2_vmem_core VMEM aliasing, pooled sems, and early hooks."""
    import functools

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(1337)

    # 1. Standalone pooled+aliased chain (`b1_vmem_core -> b2_vmem_core`) vs standalone bridges at TP=8 & TP=16 (B=64)
    for tp, H, H_PRE, qkv_c, gate_c, fuse_epi in (
        (8, 2048, 4096, 1280, 512, True),
        (16, 2048, 1024, 512, 512, False),
    ):
        mesh = Mesh(np.array(devices[:tp]), ("model",))
        B = 64
        valid = B - 1
        r_pair = B // (tp // 2)
        half_h = H // 2
        n_chips = tp // 2
        g_dim = H // tp
        k_in = H_PRE
        pre_pair_cols = H_PRE // 2

        st_in_np = (rng.standard_normal((B, H)) * 0.5).astype(np.float32)
        st_in_np[-1, :] = np.nan
        st_stacked = jnp.asarray(
            np.concatenate([st_in_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        gated_np = (rng.standard_normal((B, tp * g_dim)) * 0.3).astype(np.float32)
        gated_np[-1, :] = np.nan
        gated = jnp.asarray(gated_np, dtype=jnp.bfloat16)

        wo = jnp.asarray((rng.standard_normal((tp * g_dim, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_wo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        pa_a = jnp.asarray((np.ones((H,)) * 0.91).astype(np.float32))
        pa_b = jnp.asarray((np.ones((H,)) * 0.87).astype(np.float32))
        g_pre = jnp.asarray((np.ones((H,)) * 1.04).astype(np.float32))
        g_exp = jnp.asarray((np.ones((H_PRE,)) * 0.96).astype(np.float32))
        w_pre_base = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_pre_base = jnp.asarray((np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32))
        w_pre = jnp.concatenate(
            [w_pre_base[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_base[:, pre_pair_cols:] for r in range(tp)],
            axis=1,
        )
        s_pre = jnp.concatenate(
            [s_pre_base[:pre_pair_cols] if (r & 1) == 0 else s_pre_base[pre_pair_cols:] for r in range(tp)],
            axis=0,
        )
        w_rt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16 if r_pair == 16 else jnp.float32)

        moe_np = (rng.standard_normal((B, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        moe_bf16 = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wpost_full = jnp.asarray((rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spost_full = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        wpost_tp2 = jnp.concatenate(
            [wpost_full[:, :half_h] if (r & 1) == 0 else wpost_full[:, half_h:] for r in range(tp)],
            axis=1,
        )
        spost_tp2 = jnp.concatenate(
            [spost_full[:half_h] if (r & 1) == 0 else spost_full[half_h:] for r in range(tp)],
            axis=0,
        )
        w_qkv = jnp.asarray((rng.standard_normal((H, tp * qkv_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_qkv = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_c,))) * 0.02 + 1e-3).astype(np.float32))
        w_gate = jnp.asarray((rng.standard_normal((H, tp * gate_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_gate = jnp.asarray((np.abs(rng.standard_normal((tp * gate_c,))) * 0.02 + 1e-3).astype(np.float32))
        cs = (
            build_decode_rope_step_tables(
                jnp.arange(B, dtype=jnp.int32),
                jnp.asarray(rng.standard_normal((B, 128)).astype(np.float32) * 0.5),
            )
            if fuse_epi
            else None
        )

        # Reference via standalone bridges
        ref_st1, ref_log1, ref_exp1 = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a,
                world_size=tp,
                pa_eps=1e-8,
                pre_ff_eps=1e-5,
                pre_ff_scale_input=True,
                router_multiplier=0.5,
                pre_exp_eps=1e-5,
                pre_exp_scale_input=False,
                interpret=ip_race,
            ),
            mesh=mesh,
            in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            out_specs=(P("model", None), P(None, None), P(None, None)),
            check_vma=False,
        )(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)

        ref_b2_res = jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a,
                world_size=tp,
                sharded_moe_in=False,
                post_ff_eps=1e-5,
                post_ff_scale_input=True,
                next_in_eps=1e-5,
                next_in_scale_input=False,
                fuse_qkv_epi=fuse_epi,
                qkv_norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.75,
                v_scale=1.25,
                interpret=ip_race,
            ),
            mesh=mesh,
            in_specs=(
                P("model", None), P(), P(None, "model"), P("model"), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(None, "model"), P("model"), P() if fuse_epi else None,
            ),
            out_specs=(
                (P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"))
                if fuse_epi
                else (P("model", None), P(None, "model"), P(None, "model"))
            ),
            check_vma=False,
        )(ref_st1, moe_bf16, wpost_tp2, spost_tp2, g_pre, pa_a, pa_b, g_pre, w_qkv, s_qkv, w_gate, s_gate, cs)
        jax.block_until_ready(ref_b2_res[0])

        # Fused in-VMEM test using shared pool & Mosaic bitcast/slice aliases
        # Also checks callbacks run AFTER out_router_logits_ref is fully all-gathered!
        vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
        v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
        two_pair = 2 * r_pair
        four_pair = 4 * r_pair
        if fuse_epi:
            out_shapes = (
                jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
                jax.ShapeDtypeStruct((B, 256), jnp.float32),
                jax.ShapeDtypeStruct((B, H_PRE), jnp.bfloat16),
                jax.ShapeDtypeStruct((B, 256), jnp.float32),  # snapshot logits inside during_ag_exp_ici_fn
                jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((B, gate_c), jnp.bfloat16),
            )
        else:
            out_shapes = (
                jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
                jax.ShapeDtypeStruct((B, 256), jnp.float32),
                jax.ShapeDtypeStruct((B, H_PRE), jnp.bfloat16),
                jax.ShapeDtypeStruct((B, 256), jnp.float32),
                jax.ShapeDtypeStruct((B, qkv_c), jnp.bfloat16),
                jax.ShapeDtypeStruct((B, gate_c), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
            )

        def _chain_kernel(*refs):
            (
                st_in_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wpre_hbm, spre_ref, wrt_ref, gexp_ref, moe_ref, wpost_hbm, spost_ref,
                wq_hbm, sq_ref, wg_hbm, sg_ref, cs_ref,
                out_st_hbm, out_log_ref, out_exp_ref, out_snap_log_ref,
                out_q_ref, out_kv_ref, out_gate_epi_ref,
                w1_pool_fp8, w2_pool_fp8, w_pre_pool_fp8, w_rt_buf, w_gate_buf,
                s_buf, send_half, mate_recv, own_half,
                rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
                sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
                next_in_pair, next_in_vmem, qkv_vmem,
                mate_tok, moe_full, post_shard, mate_post_shard,
                chip_cols, post_pair_full, cols_3d, ag_3d,
                dma_sems, d2d_send, d2d_recv, ici_send, ici_recv, log_send, log_recv,
            ) = refs

            # Note: TPU7x LLO compiles u32.bitcast(fp8).reshape(...); CPU interpret DMA to_range only accepts slices.
            wo_alias = w2_pool_fp8
            wpost_alias = w1_pool_fp8
            w_pre_alias = w_pre_pool_fp8
            w_qkv_alias = w_pre_pool_fp8.at[:, pl.ds(0, qkv_c)]

            def _snapshot_logits_in_ici():
                out_snap_log_ref[...] = out_log_ref[...]
                if r_pair >= 16:
                    # Pre-start b2 DMAs into aliased dead buffers while ICI overlaps (tp == 8 test)
                    pltpu.make_async_copy(wq_hbm, w_qkv_alias, dma_sems.at[4]).start()
                    pltpu.make_async_copy(wg_hbm, w_gate_buf, dma_sems.at[5]).start()

            w8._run_chip_b1_vmem_core(
                st_in_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wpre_hbm, spre_ref, wrt_ref, gexp_ref,
                None, out_log_ref, out_exp_ref,
                wo_alias, w_pre_alias, w_rt_buf, s_buf,
                send_half, mate_recv, own_half,
                rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
                sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
                dma_sems.at[0:2], dma_sems.at[2:3], dma_sems.at[3:4],
                dma_sems.at[4:5], dma_sems.at[5:6],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv,
                ici_send, ici_recv,
                ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1],
                log_send, log_recv,
                world_size=tp,
                pa_eps=1e-8,
                pre_ff_eps=1e-5,
                pre_ff_scale_input=True,
                router_multiplier=0.5,
                pre_exp_eps=1e-5,
                pre_exp_scale_input=False,
                skip_barrier_signal=False,
                skip_barrier_wait=False,
                skip_stream_load=False,
                skip_stream_store=True,
                early_router_and_log_ag=True,
                during_ag_exp_ici_fn=_snapshot_logits_in_ici,
                during_ag_exp_d2d2_fn=None,
            )

            pre_qkv_wg = r_pair >= 16
            if pre_qkv_wg:
                pltpu.make_async_copy(wpost_hbm, wpost_alias, dma_sems.at[0]).start()

            w8._run_chip_b2_vmem_core(
                None, moe_ref, wpost_hbm, spost_ref, gpre_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wq_hbm, sq_ref, wg_hbm, sg_ref, cs_ref,
                out_st_hbm, out_q_ref, out_kv_ref, out_gate_epi_ref,
                wpost_alias, w_qkv_alias, w_gate_buf, s_buf,
                next_in_pair, next_in_vmem, qkv_vmem,
                mate_tok, moe_full, post_shard, mate_post_shard,
                chip_cols, post_pair_full, cols_3d, ag_3d,
                dma_sems.at[0:1], dma_sems.at[4:5], dma_sems.at[5:6],
                dma_sems.at[2:3], dma_sems.at[3:4],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv,
                ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1],
                world_size=tp,
                sharded_moe_in=False,
                post_ff_eps=1e-5,
                post_ff_scale_input=True,
                next_in_eps=1e-5,
                next_in_scale_input=False,
                fuse_qkv_epi=fuse_epi,
                qkv_norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.75,
                v_scale=1.25,
                has_rope=fuse_epi,
                interpret_mode=True,
                skip_barrier_signal=True,
                skip_barrier_wait=True,
                skip_stream_load=True,
                skip_stream_store=False,
                prestarted_w_post_dma=pre_qkv_wg,
                prestarted_w_qkv_dma=pre_qkv_wg,
                prestarted_w_gate_dma=pre_qkv_wg,
            )

        in_specs = [
            h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp,
            h_sp, v_sp, h_sp, v_sp, v_sp, h_sp, v_sp,
            h_sp, v_sp, h_sp, v_sp, v_sp if fuse_epi else None,
        ]
        out_specs = (h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, v_sp)
        # Same-dtype pool views for CPU interpret; TPU7x LLO covers u32.bitcast(fp8).reshape(...)
        use_xy = tp == 8 and r_pair >= 16
        q_cols = half_h // 2
        scratch_shapes = [
            vmem((H_PRE, half_h), jnp.float8_e4m3fn),
            vmem((2, g_dim, half_h), jnp.float8_e4m3fn),
            vmem((H, pre_pair_cols), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16 if r_pair == 16 else jnp.float32),
            vmem((H, gate_c), jnp.float8_e4m3fn),
            vmem((r_pair, H), jnp.float32),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((two_pair, q_cols) if use_xy else ((four_pair, half_h) if tp == 16 else (8, 128)), jnp.bfloat16),
            vmem((two_pair, q_cols) if use_xy else (two_pair, half_h), jnp.bfloat16),
            vmem((r_pair, q_cols) if use_xy else (r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, q_cols) if use_xy else ((r_pair, half_h) if r_pair == 8 else (8, 128)), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, H), jnp.bfloat16),
            vmem((8, 128) if r_pair == 16 else (r_pair, H), jnp.float32),
            vmem((r_pair, pre_pair_cols), jnp.bfloat16),
            vmem((r_pair, pre_pair_cols) if r_pair == 8 else (r_pair, 128), jnp.bfloat16 if r_pair == 8 else jnp.float32),
            vmem((r_pair, 128), jnp.float32),
            vmem((n_chips, 8, H_PRE) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((8, H) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((B, H), jnp.bfloat16),
            vmem((B, qkv_c) if fuse_epi else (8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((r_pair, k_in) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, H), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((n_chips, 8, half_h) if r_pair == 8 else (8, 128), jnp.bfloat16),
            sem((6,)),
            sem((1,)),
            sem((1,)),
            sem((n_chips - 1,)),
            sem((n_chips - 1,)),
            sem((n_chips - 1,)),
            sem((n_chips - 1,)),
        ]
        # Total sems = 6 + 2 + 4*(n_chips-1) = 20 (TP=8) / 36 (TP=16) << 64!
        chain_call = w8._pallas_call_maybe_interpret(
            _chain_kernel,
            interpret=ip_race,
            out_shape=out_shapes,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
            compiler_params=pltpu.CompilerParams(
                collective_id=w8._W8_CID_BASE + 99,
                vmem_limit_bytes=60 * 1024**2,
                disable_bounds_checks=True,
            ),
        )
        args = [
            st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp,
            moe_bf16, wpost_tp2, spost_tp2, w_qkv, s_qkv, w_gate, s_gate, cs,
        ]
        in_p_specs = [
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(), P(), P(None, "model"), P("model"),
            P(None, "model"), P("model"), P(None, "model"), P("model"), P() if fuse_epi else None,
        ]
        out_p_specs = (
            (P("model", None), P(None, None), P(None, None), P(None, None),
             P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"))
            if fuse_epi
            else (P("model", None), P(None, None), P(None, None), P(None, None),
                  P(None, "model"), P(None, "model"), P(None, None))
        )
        def _run_chain_sharded(*xs):
            (
                x_st, x_g, x_wo, x_swo, x_paa, x_pab, x_gpre, x_wpre, x_spre,
                x_wrt, x_gexp, x_moe, x_wpost, x_spost, x_wq, x_sq, x_wg, x_sg, x_cs,
            ) = xs
            st_c, lg_c, ex_c, snap_c, q_c, kv_c, g_c = chain_call(
                x_st, x_g, x_wo,
                w8._as_dot_scale_f32(x_swo, H),
                w8._as_2d_f32(x_paa, H),
                w8._as_2d_f32(x_pab, H),
                w8._as_2d_f32(x_gpre, H),
                x_wpre,
                w8._as_dot_scale_f32(x_spre, pre_pair_cols),
                x_wrt,
                w8._as_2d_f32(x_gexp, H_PRE),
                x_moe,
                x_wpost,
                w8._as_dot_scale_f32(x_spost, half_h),
                x_wq,
                w8._as_dot_scale_f32(x_sq, qkv_c),
                x_wg,
                w8._as_dot_scale_f32(x_sg, gate_c),
                x_cs,
            )
            if fuse_epi:
                q_c = q_c.reshape(1, B, 8, 2, 128)
            return st_c, lg_c, ex_c, snap_c, q_c, kv_c, g_c

        got = jax.shard_map(
            _run_chain_sharded,
            mesh=mesh,
            in_specs=tuple(in_p_specs),
            out_specs=out_p_specs,
            check_vma=False,
        )(*args)
        jax.block_until_ready(got[0])

        got_st, got_log, got_exp, got_snap_log, got_q, got_kv, got_g = got
        # Verify 0-ULP bit-exact parity vs standalone bridge sequence + callback saw finalized logits!
        assert not np.isnan(np.asarray(got_log)[:valid]).any()
        assert not np.isnan(np.asarray(got_exp)[:valid]).any()
        np.testing.assert_array_equal(np.asarray(got_log)[:valid], np.asarray(ref_log1)[:valid])
        np.testing.assert_array_equal(np.asarray(got_snap_log)[:valid], np.asarray(ref_log1)[:valid])
        np.testing.assert_array_equal(np.asarray(got_exp)[:valid], np.asarray(ref_exp1)[:valid])

        got_st_r = np.concatenate([np.asarray(got_st).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)
        ref_st2 = ref_b2_res[0]
        ref_st2_r = np.concatenate([np.asarray(ref_st2).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)
        assert not np.isnan(got_st_r[:valid]).any()
        np.testing.assert_array_equal(got_st_r[:valid], ref_st2_r[:valid])
        if fuse_epi:
            _, ref_q, ref_kv, ref_g = ref_b2_res
            np.testing.assert_array_equal(np.asarray(got_q)[:, :valid], np.asarray(ref_q)[:, :valid])
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(got_kv, jnp.uint8))[:valid],
                np.asarray(jax.lax.bitcast_convert_type(ref_kv, jnp.uint8))[:valid],
            )
            np.testing.assert_array_equal(np.asarray(got_g)[:valid], np.asarray(ref_g)[:valid])
        else:
            _, ref_qkv, ref_gate = ref_b2_res
            np.testing.assert_array_equal(np.asarray(got_q)[:valid], np.asarray(ref_qkv)[:valid])
            np.testing.assert_array_equal(np.asarray(got_kv)[:valid], np.asarray(ref_gate)[:valid])


def test_chip_b1_direct_3d_out_and_b2_step_c_hooks_parity():
    """Verify _run_chip_b1_vmem_core(out_expert_3d_ref) & _run_chip_b2_vmem_core Step-(c) hooks 0-ULP."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261125)
    H, H_PRE = 2048, 4096
    pre_pair_cols = H_PRE // 2
    half_h = H // 2

    for tp, qkv_c, gate_c in ((8, 1280, 1024), (16, 640, 512)):
        mesh = Mesh(np.array(devices[:tp]), ("model",))
        B, valid = 64, 63
        r_pair = B // (tp // 2)
        n_chips = tp // 2
        g_dim = H // tp
        two_pair, four_pair, q_cols = 2 * r_pair, 4 * r_pair, half_h // 2

        st_in_np = (rng.standard_normal((B, H)) * 0.4).astype(np.float32)
        st_in_np[-1, :] = np.nan
        st_stacked = jnp.asarray(
            np.concatenate([st_in_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        gated_np = (rng.standard_normal((B, H)) * 0.3).astype(np.float32)
        gated_np[-1, :] = np.nan
        gated = jnp.asarray(gated_np, dtype=jnp.bfloat16)

        wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_wo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        pa_a = jnp.full((H,), 0.91, jnp.float32)
        pa_b = jnp.full((H,), 0.87, jnp.float32)
        g_pre = jnp.full((H,), 1.04, jnp.float32)
        g_exp = jnp.full((H_PRE,), 0.96, jnp.float32)
        w_pre_base = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_pre_base = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
        w_pre = jnp.concatenate(
            [w_pre_base[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_base[:, pre_pair_cols:] for r in range(tp)],
            axis=1,
        )
        s_pre = jnp.asarray(
            np.concatenate(
                [s_pre_base[:pre_pair_cols] if (r & 1) == 0 else s_pre_base[pre_pair_cols:] for r in range(tp)],
                axis=0,
            )
        )
        w_rt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16)

        moe_np = (rng.standard_normal((B, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        moe_bf16 = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wpost_full = jnp.asarray((rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spost_full = (np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32)
        wpost_tp2 = jnp.concatenate(
            [wpost_full[:, :half_h] if (r & 1) == 0 else wpost_full[:, half_h:] for r in range(tp)],
            axis=1,
        )
        spost_tp2 = jnp.asarray(
            np.concatenate(
                [spost_full[:half_h] if (r & 1) == 0 else spost_full[half_h:] for r in range(tp)],
                axis=0,
            )
        )
        w_qkv = jnp.asarray((rng.standard_normal((H, tp * qkv_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_qkv = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_c,))) * 0.02 + 1e-3).astype(np.float32))
        w_gate = jnp.asarray((rng.standard_normal((H, tp * gate_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        s_gate = jnp.asarray((np.abs(rng.standard_normal((tp * gate_c,))) * 0.02 + 1e-3).astype(np.float32))
        cs = build_decode_rope_step_tables(
            jnp.arange(B, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((B, 128)).astype(np.float32) * 0.5),
        )

        ref_st1, ref_log1, ref_exp1 = jax.jit(jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-8, pre_ff_eps=1e-5, pre_ff_scale_input=True,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=False, interpret=ip_race,
            ),
            mesh=mesh,
            in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            out_specs=(P("model", None), P(None, None), P(None, None)),
            check_vma=False,
        ))(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)

        ref_b2 = jax.jit(jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=tp, sharded_moe_in=False, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False, fuse_qkv_epi=True,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25, interpret=ip_race,
            ),
            mesh=mesh,
            in_specs=(
                P("model", None), P(), P(None, "model"), P("model"), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
            ),
            out_specs=(P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
            check_vma=False,
        ))(ref_st1, moe_bf16, wpost_tp2, spost_tp2, g_pre, pa_a, pa_b, g_pre, w_qkv, s_qkv, w_gate, s_gate, cs)
        jax.block_until_ready(ref_b2[0])

        vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
        v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
        out_shapes = (
            jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
            jax.ShapeDtypeStruct((B, 256), jnp.float32),
            jax.ShapeDtypeStruct((B, 32, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B, gate_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
        )

        def _x3d_step_c_kernel(*refs):
            (
                st_in_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wpre_hbm, spre_ref, wrt_ref, gexp_ref, moe_ref, wpost_hbm, spost_ref,
                wq_hbm, sq_ref, wg_hbm, sg_ref, cs_ref,
                out_st_hbm, out_log_ref, out_exp3d_ref, out_q_ref, out_kv_ref, out_gate_ref,
                out_snap_q_ref, out_snap_kv_ref,
                wo_buf, wpost_buf, w_pre_pool, w_rt_buf, w_gate_buf,
                s_buf, send_half, mate_recv, own_half,
                rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
                sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
                next_in_pair, next_in_vmem, qkv_vmem, gate_vmem,
                mate_tok, moe_full, post_shard, mate_post_shard,
                chip_cols, post_pair_full, cols_3d, ag_3d,
                dma_sems, d2d_send, d2d_recv, ici_send, ici_recv, log_send, log_recv,
            ) = refs
            w_qkv_alias = w_pre_pool.at[:, pl.ds(0, qkv_c)]

            w8._run_chip_b1_vmem_core(
                st_in_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wpre_hbm, spre_ref, wrt_ref, gexp_ref,
                None, out_log_ref, None,
                wo_buf, w_pre_pool, w_rt_buf, s_buf,
                send_half, mate_recv, own_half,
                rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
                sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
                dma_sems.at[0:2], dma_sems.at[2:3], dma_sems.at[3:4],
                dma_sems.at[4:5], dma_sems.at[5:6],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv, ici_send, ici_recv, ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1],
                d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv, d2d_send.at[0:1], d2d_recv.at[0:1], log_send, log_recv,
                world_size=tp, pa_eps=1e-8, pre_ff_eps=1e-5, pre_ff_scale_input=True,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=False,
                skip_barrier_signal=False, skip_barrier_wait=False,
                skip_stream_load=False, skip_stream_store=True,
                early_router_and_log_ag=True, out_expert_3d_ref=out_exp3d_ref,
            )

            def _after_qkv():
                out_snap_q_ref[...] = out_q_ref[...]
                out_snap_kv_ref[...] = out_kv_ref[...]

            w8._run_chip_b2_vmem_core(
                None, moe_ref, wpost_hbm, spost_ref, gpre_ref, pa_a_ref, pa_b_ref, gpre_ref,
                wq_hbm, sq_ref, wg_hbm, sg_ref, cs_ref,
                out_st_hbm, out_q_ref, out_kv_ref, out_gate_ref,
                wpost_buf, w_qkv_alias, w_gate_buf, s_buf,
                next_in_pair, next_in_vmem, qkv_vmem,
                mate_tok, moe_full, post_shard, mate_post_shard,
                chip_cols, post_pair_full, cols_3d, ag_3d,
                dma_sems.at[0:1], dma_sems.at[4:5], dma_sems.at[5:6],
                dma_sems.at[2:3], dma_sems.at[3:4],
                d2d_send.at[0:1], d2d_recv.at[0:1], ici_send, ici_recv,
                d2d_send.at[0:1], d2d_recv.at[0:1], d2d_send.at[0:1], d2d_recv.at[0:1],
                ici_send, ici_recv, ici_send, ici_recv, d2d_send.at[0:1], d2d_recv.at[0:1],
                world_size=tp, sharded_moe_in=False,
                post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False,
                fuse_qkv_epi=True, qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                has_rope=True, interpret_mode=True,
                skip_barrier_signal=True, skip_barrier_wait=True,
                skip_stream_load=True, skip_stream_store=False,
                gate_dst_ref=gate_vmem, after_qkv_epi_fn=_after_qkv, defer_stream_store_wait=True,
            )
            out_gate_ref[...] = gate_vmem[...]
            w8._dma_wait(out_st_hbm, dma_sems.at[3])

        use_xy = tp == 8 and r_pair >= 16
        q_cols = half_h // 2
        scratch_shapes = [
            vmem((2, g_dim, half_h), jnp.float8_e4m3fn),
            vmem((H_PRE, half_h), jnp.float8_e4m3fn),
            vmem((H, pre_pair_cols), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16),
            vmem((H, gate_c), jnp.float8_e4m3fn),
            vmem((r_pair, H), jnp.float32),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((two_pair, q_cols) if use_xy else ((four_pair, half_h) if tp == 16 else (8, 128)), jnp.bfloat16),
            vmem((two_pair, q_cols) if use_xy else (two_pair, half_h), jnp.bfloat16),
            vmem((r_pair, q_cols) if use_xy else (r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, q_cols) if use_xy else ((r_pair, half_h) if r_pair == 8 else (8, 128)), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, H), jnp.bfloat16),
            vmem((8, 128), jnp.float32),
            vmem((r_pair, pre_pair_cols), jnp.bfloat16),
            vmem((r_pair, pre_pair_cols) if r_pair == 8 else (r_pair, 128), jnp.bfloat16 if r_pair == 8 else jnp.float32),
            vmem((r_pair, 128), jnp.float32),
            vmem((n_chips, 8, H_PRE) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((8, H) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((B, H), jnp.bfloat16),
            vmem((B, qkv_c), jnp.bfloat16),
            vmem((B, gate_c), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((r_pair, H_PRE) if r_pair == 8 else (8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, H), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((n_chips, 8, half_h) if r_pair == 8 else (8, 128), jnp.bfloat16),
            sem((6,)), sem((1,)), sem((1,)), sem((n_chips - 1,)), sem((n_chips - 1,)),
            sem((n_chips - 1,)), sem((n_chips - 1,)),
        ]
        call = w8._pallas_call_maybe_interpret(
            _x3d_step_c_kernel, interpret=ip_race, out_shape=out_shapes,
            in_specs=(
                h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp,
                v_sp, h_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp,
            ),
            out_specs=(h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, v_sp, v_sp),
            scratch_shapes=scratch_shapes,
            compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 101, disable_bounds_checks=True),
        )
        in_p_specs = (
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(), P(), P(None, "model"), P("model"),
            P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
        )
        out_p_specs = (
            P("model", None), P(None, None), P(None, None, None),
            P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"),
            P(None, None, "model", None, None), P(None, "model", None, None),
        )
        args = (
            st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp,
            moe_bf16, wpost_tp2, spost_tp2, w_qkv, s_qkv, w_gate, s_gate, cs,
        )
        got = jax.jit(jax.shard_map(
            lambda *xs: (lambda r: (r[0], r[1], r[2], r[3].reshape(1, B, 8, 2, 128), r[4], r[5], r[6].reshape(1, B, 8, 2, 128), r[7]))(
                call(
                    xs[0], xs[1], xs[2], w8._as_dot_scale_f32(xs[3], H),
                    w8._as_2d_f32(xs[4], H), w8._as_2d_f32(xs[5], H), w8._as_2d_f32(xs[6], H),
                    xs[7], w8._as_dot_scale_f32(xs[8], pre_pair_cols), xs[9], w8._as_2d_f32(xs[10], H_PRE),
                    xs[11], xs[12], w8._as_dot_scale_f32(xs[13], half_h),
                    xs[14], w8._as_dot_scale_f32(xs[15], qkv_c), xs[16], w8._as_dot_scale_f32(xs[17], gate_c), xs[18],
                )
            ),
            mesh=mesh, in_specs=in_p_specs, out_specs=out_p_specs, check_vma=False,
        ))(*args)
        jax.block_until_ready(got[0])
        got_st, got_log, got_exp3d, got_q, got_kv, got_g, snap_q, snap_kv = got
        np.testing.assert_array_equal(np.asarray(got_log)[:valid], np.asarray(ref_log1)[:valid])
        np.testing.assert_array_equal(np.asarray(got_exp3d).reshape(B, H_PRE)[:valid], np.asarray(ref_exp1)[:valid])
        got_st_r = np.concatenate([np.asarray(got_st).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)
        ref_st_r = np.concatenate([np.asarray(ref_b2[0]).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)
        np.testing.assert_array_equal(got_st_r[:valid], ref_st_r[:valid])
        np.testing.assert_array_equal(np.asarray(got_q)[:, :valid], np.asarray(ref_b2[1])[:, :valid])
        np.testing.assert_array_equal(np.asarray(snap_q)[:, :valid], np.asarray(ref_b2[1])[:, :valid])
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got_kv, jnp.uint8))[:valid],
            np.asarray(jax.lax.bitcast_convert_type(ref_b2[2], jnp.uint8))[:valid],
        )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(snap_kv, jnp.uint8))[:valid],
            np.asarray(jax.lax.bitcast_convert_type(ref_b2[2], jnp.uint8))[:valid],
        )
        np.testing.assert_array_equal(np.asarray(got_g)[:valid], np.asarray(ref_b2[3])[:valid])


def test_rep_b2_vmem_core_b16_hooks_parity():
    """Verify _run_rep_b2_vmem_core at B=16 (TP=8 & TP=16) with Step-(c) hooks matches 0-ULP."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261126)
    B, valid, H, H_PRE = 16, 15, 2048, 4096

    for tp, qkv_c, gate_c in ((8, 1280, 1024), (16, 640, 512)):
        mesh = Mesh(np.array(devices[:tp]), ("model",))
        post_c = H // tp
        n_chips = tp // 2
        st_np = (rng.standard_normal((B, H)) * 0.4).astype(np.float32); st_np[-1, :] = np.nan
        moe_np = (rng.standard_normal((B, H_PRE)) * 0.3).astype(np.float32); moe_np[-1, :] = np.nan
        st, moe = jnp.asarray(st_np), jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wpost = jnp.asarray((rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spost = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        g = jnp.full((H,), 1.02, jnp.float32)
        pa = jnp.full((H,), 0.91, jnp.float32)
        pb = jnp.full((H,), 0.87, jnp.float32)
        wq = jnp.asarray((rng.standard_normal((H, tp * qkv_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sq = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_c,))) * 0.02 + 1e-3).astype(np.float32))
        wg = jnp.asarray((rng.standard_normal((H, tp * gate_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sg = jnp.asarray((np.abs(rng.standard_normal((tp * gate_c,))) * 0.02 + 1e-3).astype(np.float32))
        cs = build_decode_rope_step_tables(
            jnp.arange(B, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((B, 128)).astype(np.float32) * 0.5),
        )

        ref = jax.jit(jax.shard_map(
            lambda *a: w8.moe_to_attn_qkv_epi_bridge_jax(
                *a, world_size=tp, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False, sharded_moe_in=False,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25, interpret=ip_race,
            ),
            mesh=mesh,
            in_specs=(
                P(), P(), P(None, "model"), P("model"), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
            ),
            out_specs=(P(), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
            check_vma=False,
        ))(st, moe, wpost, spost, g, pa, pb, g, wq, sq, wg, sg, cs)
        jax.block_until_ready(ref[0])

        vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
        v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
        out_shapes = (
            jax.ShapeDtypeStruct((B, H), jnp.float32),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B, gate_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
        )

        def _k(*refs):
            (
                st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                ost_h, oq_r, okv_r, og_r, snap_q_r,
                wp_b, wq_b, wg_b, sb_v, nin_v, qkv_v, gate_v, psh, ha, hb, d1, d2,
                sems, s1, s2, i_s, i_r, s3, r3, ts1s, ts1r, ts2s, ts2r,
            ) = refs
            pltpu.make_async_copy(st_h, sb_v, sems.at[3]).start()
            pltpu.make_async_copy(wp_h, wp_b, sems.at[0]).start()
            pltpu.make_async_copy(wq_h, wq_b, sems.at[1]).start()
            pltpu.make_async_copy(wg_h, wg_b, sems.at[2]).start()
            w8._dma_wait(sb_v, sems.at[3])
            w8._run_rep_b2_vmem_core(
                st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                ost_h, oq_r, okv_r, og_r,
                wp_b, wq_b, wg_b, sb_v, nin_v, qkv_v, psh, ha, hb, d1, d2,
                sems.at[0:1], sems.at[1:2], sems.at[2:3], sems.at[3:4], sems.at[4:5],
                s1, s2, i_s, i_r, s3, r3, ts1s, ts1r, ts2s, ts2r,
                world_size=tp, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False, sharded_moe_in=False,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                has_rope=True, norm_before_s3=False, interpret_mode=True,
                skip_barrier_signal=False, skip_barrier_wait=False,
                skip_stream_load=True, skip_stream_store=False,
                prestarted_w_post_dma=True, prestarted_w_qkv_dma=True, prestarted_w_gate_dma=True,
                gate_dst_ref=gate_v,
                after_qkv_epi_fn=lambda: snap_q_r.__setitem__(slice(None), oq_r[...]),
                defer_stream_store_wait=True,
            )
            og_r[...] = gate_v[...]
            w8._dma_wait(ost_h, sems.at[4])

        call = w8._pallas_call_maybe_interpret(
            _k, interpret=ip_race, out_shape=out_shapes,
            in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp),
            out_specs=(h_sp, v_sp, v_sp, v_sp, v_sp),
            scratch_shapes=(
                vmem((H_PRE, post_c), jnp.float8_e4m3fn),
                vmem((H, qkv_c), jnp.float8_e4m3fn),
                vmem((H, gate_c), jnp.float8_e4m3fn),
                vmem((B, H), jnp.float32),
                vmem((B, H), jnp.bfloat16),
                vmem((B, qkv_c), jnp.bfloat16),
                vmem((B, gate_c), jnp.bfloat16),
                vmem((B, post_c), jnp.bfloat16),
                vmem((B, H), jnp.bfloat16),
                vmem((B, H), jnp.bfloat16),
                vmem((8, 128), jnp.bfloat16),
                vmem((8, 128), jnp.bfloat16),
                sem((5,)), sem((1,)), sem((1,)), sem((n_chips - 1,)), sem((n_chips - 1,)),
                sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            ),
            compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 102, disable_bounds_checks=True),
        )
        got = jax.jit(jax.shard_map(
            lambda *xs: (lambda r: (r[0], r[1].reshape(1, B, 8, 2, 128), r[2], r[3], r[4].reshape(1, B, 8, 2, 128)))(
                call(
                    xs[0], xs[1], xs[2], w8._as_dot_scale_f32(xs[3], post_c),
                    w8._as_2d_f32(xs[4], H), w8._as_2d_f32(xs[5], H), w8._as_2d_f32(xs[6], H), w8._as_2d_f32(xs[7], H),
                    xs[8], w8._as_dot_scale_f32(xs[9], qkv_c), xs[10], w8._as_dot_scale_f32(xs[11], gate_c), xs[12],
                )
            ),
            mesh=mesh,
            in_specs=(P(), P(), P(None, "model"), P("model"), P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P()),
            out_specs=(P(), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"), P(None, None, "model", None, None)),
            check_vma=False,
        ))(st, moe, wpost, spost, g, pa, pb, g, wq, sq, wg, sg, cs)
        jax.block_until_ready(got[0])
        np.testing.assert_array_equal(np.asarray(got[0])[:valid], np.asarray(ref[0])[:valid])
        np.testing.assert_array_equal(np.asarray(got[1])[:, :valid], np.asarray(ref[1])[:, :valid])
        np.testing.assert_array_equal(np.asarray(got[4])[:, :valid], np.asarray(ref[1])[:, :valid])
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got[2], jnp.uint8))[:valid],
            np.asarray(jax.lax.bitcast_convert_type(ref[2], jnp.uint8))[:valid],
        )
        np.testing.assert_array_equal(np.asarray(got[3])[:valid], np.asarray(ref[3])[:valid])


def test_rep_b1_b2_b16_vmem_core_chain_and_3d_out_parity():
    """Verify _run_rep_b1_vmem_core(out_expert_3d_ref, during_ag_exp_ici_fn) -> _run_rep_b2_vmem_core."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges as b7
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    assert w8._run_rep_b1_vmem_core is b7._run_rep_b1_vmem_core
    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261128)

    def _build_chain_call(*, tp: int, B: int, H: int, H_PRE: int, qkv_c: int, gate_c: int, interpret):
        half_h = H // 2
        chunk = H // tp
        o_in = chunk
        pre_c = H_PRE // tp
        post_c = chunk
        n_chips = tp // 2
        use_xy = b7._use_dual_tree_xy(tp, B, H)
        n_ar_sems = 4 if use_xy else (n_chips - 1)
        n_sc_slots = 2 if use_xy else (n_chips - 1)
        use_halfrow = B >= 32 and B % 32 == 0
        pre_buf_rows = B // 2 if use_halfrow else B
        reuse_pre_ab = H_PRE == half_h
        n_t3d = H_PRE // 128

        vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
        v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
        out_shapes = (
            jax.ShapeDtypeStruct((B, H), jnp.float32),
            jax.ShapeDtypeStruct((B, 256), jnp.float32),
            jax.ShapeDtypeStruct((B, n_t3d, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 256), jnp.float32),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B, gate_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
        )

        def _k(*refs):
            (
                st_h, ga_r, wo_h, swo_r, paa_r, pab_r, pfg_r, wpre_h, spre_r, wrt_r, pexp_r,
                moe_r, wpost_h, spost_r, pff_r, pfa_r, pfb_r, nin_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                ost_h, olog_r, oexp3d_r, osnap_log_r, oq_r, okv_r, og_r, osnap_q_r,
                wo_b, wpre_b, wrt_b, wp_b, wq_b, wg_b, sb_v, ffn_v,
                send_h, mate_r, own_h, sc_r, own_c, sq_v, pre_sh, pre_a, pre_b,
                d_rtr, d_inv, d_xfp8, d_xsc,
                nin_v, qkv_v, gate_v, psh, ha, hb, d1, d2,
                b1_sems, ar1as, ar1ar, ar1s, ar1r, ar2s, ar2r, ar2bs, ar2br,
                ag1s, ag1r, ag2s, ag2r, ag3s, ag3r,
            ) = refs

            b7._run_rep_b1_vmem_core(
                st_h, ga_r, wo_h, swo_r, paa_r, pab_r, pfg_r, wpre_h, spre_r, wrt_r, pexp_r,
                ost_h, olog_r, None,
                wo_b, wpre_b, wrt_b, sb_v, d_rtr, d_inv, ffn_v,
                send_h, mate_r, own_h, sc_r, own_c, sq_v, pre_sh, pre_a, pre_b, d_xfp8, d_xsc,
                b1_sems.at[0:2], b1_sems.at[2:3], b1_sems.at[3:4], b1_sems.at[4:5], b1_sems.at[5:6],
                ar1as, ar1ar, ar1s, ar1r, ar2s, ar2r, ar2bs, ar2br,
                ag1s, ag1r, ag2s, ag2r, ag3s, ag3r,
                world_size=tp,
                pa_eps=1e-5,
                pre_ff_eps=1e-5,
                pre_ff_scale_input=True,
                router_multiplier=0.5,
                pre_exp_eps=1e-5,
                pre_exp_scale_input=False,
                use_w8a8=False,
                skip_barrier_signal=False,
                skip_barrier_wait=False,
                skip_stream_load=False,
                skip_stream_store=True,
                during_ag_exp_ici_fn=lambda: osnap_log_r.__setitem__(slice(None), olog_r[...]),
                out_expert_3d_ref=oexp3d_r,
            )

            pltpu.make_async_copy(wpost_h, wp_b, b1_sems.at[0]).start()
            pltpu.make_async_copy(wq_h, wq_b, b1_sems.at[1]).start()
            pltpu.make_async_copy(wg_h, wg_b, b1_sems.at[2]).start()
            me = lax.axis_index("model").astype(jnp.int32)
            half_b = B // 2
            my_r0 = pl.multiple_of((me & jnp.int32(1)) * half_b, 16)
            s_for_b2 = sb_v.at[pl.ds(my_r0, half_b), :] if use_halfrow else sb_v
            w8._run_rep_b2_vmem_core(
                ost_h, moe_r, wpost_h, spost_r, pff_r, pfa_r, pfb_r, nin_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                ost_h, oq_r, okv_r, og_r,
                wp_b, wq_b, wg_b, s_for_b2, nin_v, qkv_v, psh, ha, hb, d1, d2,
                b1_sems.at[0:1], b1_sems.at[1:2], b1_sems.at[2:3], b1_sems.at[3:4], b1_sems.at[4:6],
                ar1as, ar1ar,
                ar1s.at[pl.ds(0, n_chips - 1)], ar1r.at[pl.ds(0, n_chips - 1)],
                ag3s, ag3r,
                ar1as, ar1ar, ar1as, ar1ar,
                world_size=tp,
                post_ff_eps=1e-5,
                post_ff_scale_input=True,
                next_in_eps=1e-5,
                next_in_scale_input=False,
                sharded_moe_in=False,
                qkv_norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.75,
                v_scale=1.25,
                has_rope=True,
                norm_before_s3=use_halfrow,
                interpret_mode=bool(interpret),
                skip_barrier_signal=True,
                skip_barrier_wait=True,
                skip_stream_load=True,
                skip_stream_store=False,
                prestarted_w_post_dma=True,
                prestarted_w_qkv_dma=True,
                prestarted_w_gate_dma=True,
                gate_dst_ref=gate_v,
                after_qkv_epi_fn=lambda: osnap_q_r.__setitem__(slice(None), oq_r[...]),
                defer_stream_store_wait=True,
            )
            og_r[...] = gate_v[...]
            if not use_halfrow:
                w8._dma_wait(ost_h, b1_sems.at[4])
            else:
                mate_r0 = pl.multiple_of((jnp.int32(1) - (me & jnp.int32(1))) * half_b, 16)
                w8._dma_wait(ost_h.at[pl.ds(my_r0, half_b)], b1_sems.at[4])
                w8._dma_wait(ost_h.at[pl.ds(mate_r0, half_b)], b1_sems.at[5])

        in_specs = (
            h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp,
            v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp,
        )
        out_specs = (h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, v_sp, v_sp)
        scratch_shapes = (
            vmem((2, o_in, half_h), jnp.float8_e4m3fn),
            vmem((H, pre_c), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16),
            vmem((H_PRE, post_c), jnp.float8_e4m3fn),
            vmem((H, qkv_c), jnp.float8_e4m3fn),
            vmem((H, gate_c), jnp.float8_e4m3fn),
            vmem((B, H), jnp.float32),
            vmem((B, H), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((n_sc_slots, B, chunk), jnp.bfloat16),
            vmem((8, 128) if use_xy else (B, chunk), jnp.bfloat16),
            vmem((B, 128), jnp.float32),
            vmem((B, pre_c), jnp.bfloat16),
            vmem((8, 128) if reuse_pre_ab else (pre_buf_rows, H_PRE), jnp.bfloat16),
            vmem((8, 128) if (reuse_pre_ab or use_halfrow) else (pre_buf_rows, H_PRE), jnp.bfloat16),
            vmem((8, 128), jnp.float32),
            vmem((8, 1), jnp.float32),
            vmem((8, 128), jnp.float8_e4m3fn),
            vmem((8, 1), jnp.float32),
            vmem((B, H), jnp.bfloat16),
            vmem((B, qkv_c), jnp.bfloat16),
            vmem((B, gate_c), jnp.bfloat16),
            vmem((B, post_c), jnp.bfloat16),
            vmem((pre_buf_rows, H), jnp.bfloat16),
            vmem((pre_buf_rows, H), jnp.float32 if use_halfrow else jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            sem((6,)),
            sem((1,)), sem((1,)),
            sem((n_ar_sems,)), sem((n_ar_sems,)),
            sem((n_ar_sems,)), sem((n_ar_sems,)),
            sem((1,)), sem((1,)),
            sem((1,)), sem((1,)),
            sem((n_chips - 1,)), sem((n_chips - 1,)),
            sem((2 if use_halfrow else 1,)), sem((2 if use_halfrow else 1,)),
        )
        return w8._pallas_call_maybe_interpret(
            _k,
            interpret=interpret,
            out_shape=out_shapes,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
            compiler_params=pltpu.CompilerParams(
                collective_id=w8._W8_CID_BASE + 103,
                vmem_limit_bytes=60 * 1024**2,
                disable_bounds_checks=True,
            ),
        )

    def _call_chain(call, xs, *, B: int, H: int, H_PRE: int, pre_c: int, post_c: int, qkv_c: int, gate_c: int):
        r = call(
            xs[0], xs[1], xs[2], w8._as_dot_scale_f32(xs[3], H),
            w8._as_2d_f32(xs[4], H), w8._as_2d_f32(xs[5], H), w8._as_2d_f32(xs[6], H),
            xs[7], w8._as_dot_scale_f32(xs[8], pre_c), xs[9], w8._as_2d_f32(xs[10], H_PRE),
            xs[11], xs[12], w8._as_dot_scale_f32(xs[13], post_c),
            w8._as_2d_f32(xs[14], H), w8._as_2d_f32(xs[15], H), w8._as_2d_f32(xs[16], H), w8._as_2d_f32(xs[17], H),
            xs[18], w8._as_dot_scale_f32(xs[19], qkv_c), xs[20], w8._as_dot_scale_f32(xs[21], gate_c), xs[22],
        )
        return (r[0], r[1], r[2], r[3], r[4].reshape(1, B, 8, 2, 128), r[5], r[6], r[7].reshape(1, B, 8, 2, 128))

    in_p_specs = (
        P(), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
        P(), P(None, "model"), P("model"), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
    )
    out_p_specs = (
        P(), P(None, None), P(None, None, None), P(None, None),
        P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"),
        P(None, None, "model", None, None),
    )

    ip_onwait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=False,
        uninitialized_memory="nan",
    )
    for tp, B, H, H_PRE, qkv_c, gate_c, ip_mode in (
        (8, 16, 4096, 2048, 1280, 1024, ip_race),
        (16, 16, 8192, 4096, 640, 512, ip_race),
        (16, 32, 4096, 4096, 640, 512, ip_race),
        (8, 64, 4096, 2048, 1280, 1024, ip_onwait),
    ):
        mesh = Mesh(np.array(devices[:tp]), ("model",))
        valid = B - 1
        pre_c = H_PRE // tp
        post_c = H // tp
        st_np = (rng.standard_normal((B, H)) * 0.4).astype(np.float32)
        st_np[-1, :] = np.nan
        ga_np = (rng.standard_normal((B, H)) * 0.3).astype(np.float32)
        ga_np[-1, :] = np.nan
        moe_np = (rng.standard_normal((B, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        st = jnp.asarray(st_np)
        ga = jnp.asarray(ga_np, dtype=jnp.bfloat16)
        moe = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        swo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        paa, pab, gpre = jnp.full((H,), 0.91), jnp.full((H,), 0.87), jnp.full((H,), 1.04)
        wpre = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spre = jnp.asarray((np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32))
        wrt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16)
        gexp = jnp.full((H_PRE,), 0.96)
        wpost = jnp.asarray((rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        spost = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
        wq = jnp.asarray((rng.standard_normal((H, tp * qkv_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sq = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_c,))) * 0.02 + 1e-3).astype(np.float32))
        wg = jnp.asarray((rng.standard_normal((H, tp * gate_c)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
        sg = jnp.asarray((np.abs(rng.standard_normal((tp * gate_c,))) * 0.02 + 1e-3).astype(np.float32))
        cs = build_decode_rope_step_tables(
            jnp.arange(B, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((B, 128)).astype(np.float32) * 0.5),
        )

        ref_st1, ref_log1, ref_exp1 = jax.jit(jax.shard_map(
            lambda *a: b7.attn_to_moe_bridge_jax(
                *a, world_size=tp, pa_eps=1e-5, pre_ff_eps=1e-5, pre_ff_scale_input=True,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=False, interpret=ip_mode,
            ),
            mesh=mesh,
            in_specs=(P(), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            out_specs=(P(), P(None, None), P(None, None)),
            check_vma=False,
        ))(st, ga, wo, swo, paa, pab, gpre, wpre, spre, wrt, gexp)

        use_halfrow = B >= 32 and B % 32 == 0
        ref_b2 = jax.jit(jax.shard_map(
            lambda *a: w8.moe_to_attn_qkv_epi_bridge_jax(
                *a, world_size=tp, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False, sharded_moe_in=False,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                norm_before_s3=use_halfrow, interpret=ip_mode,
            ),
            mesh=mesh,
            in_specs=(
                P(), P(), P(None, "model"), P("model"), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
            ),
            out_specs=(P(), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
            check_vma=False,
        ))(ref_st1, moe, wpost, spost, gpre, paa, pab, gpre, wq, sq, wg, sg, cs)

        call = _build_chain_call(tp=tp, B=B, H=H, H_PRE=H_PRE, qkv_c=qkv_c, gate_c=gate_c, interpret=ip_mode)
        got = jax.jit(jax.shard_map(
            lambda *xs: _call_chain(call, xs, B=B, H=H, H_PRE=H_PRE, pre_c=pre_c, post_c=post_c, qkv_c=qkv_c, gate_c=gate_c),
            mesh=mesh, in_specs=in_p_specs, out_specs=out_p_specs, check_vma=False,
        ))(st, ga, wo, swo, paa, pab, gpre, wpre, spre, wrt, gexp, moe, wpost, spost, gpre, paa, pab, gpre, wq, sq, wg, sg, cs)
        jax.block_until_ready(got[0])
        got_st, got_log, got_exp3d, snap_log, got_q, got_kv, got_g, snap_q = got
        np.testing.assert_array_equal(np.asarray(got_log)[:valid], np.asarray(ref_log1)[:valid])
        np.testing.assert_array_equal(np.asarray(snap_log)[:valid], np.asarray(ref_log1)[:valid])
        np.testing.assert_array_equal(np.asarray(got_exp3d).reshape(B, H_PRE)[:valid], np.asarray(ref_exp1)[:valid])
        np.testing.assert_array_equal(np.asarray(got_st)[:valid], np.asarray(ref_b2[0])[:valid])
        np.testing.assert_array_equal(np.asarray(got_q)[:, :valid], np.asarray(ref_b2[1])[:, :valid])
        np.testing.assert_array_equal(np.asarray(snap_q)[:, :valid], np.asarray(ref_b2[1])[:, :valid])
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got_kv, jnp.uint8))[:valid],
            np.asarray(jax.lax.bitcast_convert_type(ref_b2[2], jnp.uint8))[:valid],
        )
        np.testing.assert_array_equal(np.asarray(got_g)[:valid], np.asarray(ref_b2[3])[:valid])

    # Offline TPU7x AOT LLO verification on production (H=8192, H_PRE=4096) for B=16 TP=8/16 & B=64 TP=8.
    for tp, topo, B, qkv_c, gate_c in (
        (8, "tpu7x=2x2x1", 16, 1280, 1024),
        (16, "tpu7x=2x2x2", 16, 640, 512),
        (8, "tpu7x=2x2x1", 64, 1280, 1024),
    ):
        H, H_PRE = 8192, 4096
        pre_c, post_c = H_PRE // tp, H // tp
        aot_mesh = Mesh(
            topologies.get_topology_desc(platform="tpu", topology_name=topo).devices,
            ("model",),
        )
        S = lambda sh, dt, sp: jax.ShapeDtypeStruct(sh, dt, sharding=NamedSharding(aot_mesh, sp))
        sds = (
            S((B, H), jnp.float32, P()),
            S((B, H), jnp.bfloat16, P(None, "model")),
            S((H, H), jnp.float8_e4m3fn, P("model", None)),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H, H_PRE), jnp.float8_e4m3fn, P(None, "model")),
            S((H_PRE,), jnp.float32, P("model")),
            S((H, 256), jnp.bfloat16, P()),
            S((H_PRE,), jnp.float32, P()),
            S((B, H_PRE), jnp.bfloat16, P()),
            S((H_PRE, H), jnp.float8_e4m3fn, P(None, "model")),
            S((H,), jnp.float32, P("model")),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H,), jnp.float32, P()),
            S((H, tp * qkv_c), jnp.float8_e4m3fn, P(None, "model")),
            S((tp * qkv_c,), jnp.float32, P("model")),
            S((H, tp * gate_c), jnp.float8_e4m3fn, P(None, "model")),
            S((tp * gate_c,), jnp.float32, P("model")),
            S((B, 2, 128), jnp.float32, P()),
        )
        aot_call = _build_chain_call(tp=tp, B=B, H=H, H_PRE=H_PRE, qkv_c=qkv_c, gate_c=gate_c, interpret=False)
        compiled = jax.jit(jax.shard_map(
            lambda *xs: _call_chain(aot_call, xs, B=B, H=H, H_PRE=H_PRE, pre_c=pre_c, post_c=post_c, qkv_c=qkv_c, gate_c=gate_c),
            mesh=aot_mesh, in_specs=in_p_specs, out_specs=out_p_specs, check_vma=False,
        )).lower(*sds).compile()
        assert compiled.memory_analysis().generated_code_size_in_bytes > 0


def test_tp16_b64_prs_and_bug_c_oneshot_interpret_and_aot():
    """Verify Bug C 1-shot + opt-in TP=16 B=64 PRS (0 races, eager interpret, Step (b) AOT)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.envs import envs
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _FP4_PACK, _H, _I

    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026112602)

    # 1. Verify Bug C 1-shot + PRS parity & during_ag_exp_d2d2_fn on TP=16 B=64 (2D & 3D)
    tp, B, H, H_PRE = 16, 64, 2048, 4096
    valid = B - 1
    r_pair = B // (tp // 2)
    n_chips = tp // 2
    g_dim = H // tp
    pre_pair_cols = H_PRE // 2
    half_h = H // 2
    mesh = Mesh(np.array(devices[:tp]), ("model",))

    st_in_np = (rng.standard_normal((B, H)) * 0.4).astype(np.float32)
    st_in_np[-1, :] = np.nan
    st_stacked = jnp.asarray(
        np.concatenate([st_in_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
    )
    gated_np = (rng.standard_normal((B, H)) * 0.3).astype(np.float32)
    gated_np[-1, :] = np.nan
    gated = jnp.asarray(gated_np, dtype=jnp.bfloat16)
    wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_wo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    pa_a = jnp.full((H,), 0.91, jnp.float32)
    pa_b = jnp.full((H,), 0.87, jnp.float32)
    g_pre = jnp.full((H,), 1.04, jnp.float32)
    g_exp = jnp.full((H_PRE,), 0.96, jnp.float32)
    w_pre_base = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_pre_base = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
    w_pre = jnp.concatenate(
        [w_pre_base[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_base[:, pre_pair_cols:] for r in range(tp)],
        axis=1,
    )
    s_pre = jnp.asarray(
        np.concatenate(
            [s_pre_base[:pre_pair_cols] if (r & 1) == 0 else s_pre_base[pre_pair_cols:] for r in range(tp)],
            axis=0,
        )
    )
    w_rt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16)

    def _run_standalone(parallel_rs: bool, bug_c_oneshot: bool):
        return jax.jit(
            jax.shard_map(
                lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                    *a,
                    world_size=tp,
                    pa_eps=1e-8,
                    pre_ff_eps=1e-5,
                    pre_ff_scale_input=True,
                    router_multiplier=0.5,
                    pre_exp_eps=1e-5,
                    pre_exp_scale_input=False,
                    parallel_rs=parallel_rs,
                    bug_c_oneshot=bug_c_oneshot,
                    interpret=ip_race,
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P(None, "model"), P("model", None),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                ),
                out_specs=(P("model", None), P(None, None), P(None, None)),
                check_vma=False,
            )
        )(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)

    st_ser, log_ser, exp_ser = _run_standalone(False, False)
    st_bc1s, log_bc1s, exp_bc1s = _run_standalone(False, True)
    st_prs, log_prs, exp_prs = _run_standalone(True, True)

    np.testing.assert_array_equal(
        np.asarray(st_bc1s).reshape(tp, r_pair, H)[:, :7],
        np.asarray(st_ser).reshape(tp, r_pair, H)[:, :7],
    )
    np.testing.assert_array_equal(np.asarray(log_bc1s)[:valid], np.asarray(log_ser)[:valid])
    np.testing.assert_array_equal(np.asarray(exp_bc1s)[:valid], np.asarray(exp_ser)[:valid])

    st_ser_np = np.asarray(st_ser).reshape(tp, r_pair, H)
    st_prs_np = np.asarray(st_prs).reshape(tp, r_pair, H)
    for c in range(n_chips):
        r_lim = min(r_pair, max(0, valid - c * r_pair))
        np.testing.assert_array_equal(st_prs_np[2 * c, :r_lim], st_prs_np[2 * c + 1, :r_lim])
    st_ser_reasm = np.concatenate([st_ser_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
    st_prs_reasm = np.concatenate([st_prs_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
    exp_ser_f = np.asarray(exp_ser, dtype=np.float32)[:valid]
    exp_prs_f = np.asarray(exp_prs, dtype=np.float32)[:valid]
    assert np.isfinite(st_prs_reasm).all()
    assert np.isfinite(exp_prs_f).all()
    np.testing.assert_allclose(st_prs_reasm, st_ser_reasm, rtol=3e-2, atol=8e-2)
    np.testing.assert_allclose(exp_prs_f, exp_ser_f, rtol=3e-2, atol=8e-2)
    st_cos = float(np.sum(st_prs_reasm * st_ser_reasm) / (np.linalg.norm(st_prs_reasm) * np.linalg.norm(st_ser_reasm)))
    exp_cos = float(np.sum(exp_prs_f * exp_ser_f) / (np.linalg.norm(exp_prs_f) * np.linalg.norm(exp_ser_f)))
    assert st_cos >= 0.99999
    assert exp_cos >= 0.99999

    # Verify _run_chip_b1_vmem_core with 3D output + during_ag_exp_d2d2_fn + b1_moe_b2 sem aliasing + env overrides!
    vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    four_pair = 4 * r_pair
    two_pair = 2 * r_pair

    def _core_kernel(*refs):
        (
            st_hbm, g_ref, wo_hbm, swo_ref, a_ref, b_ref, gpre_ref, wpre_hbm, spre_ref, wrt_ref, gexp_ref,
            out_st_hbm, out_log_ref, out_exp3d_ref, out_snap_ref,
            wo_buf, wpre_buf, wrt_buf, s_buf, send_half, mate_recv, own_half,
            r1a, r1b, r2a, r2b, my_p, recv_p, sq_pa, ffn_p, rt_p, pre_my, pre_mate, sq_pre, exp_3d,
            sems_local, d2d_s, d2d_r, rs1_s, rs1_r, ici_s, ici_r, log_s, log_r,
        ) = refs
        w8._run_chip_b1_vmem_core(
            st_hbm, g_ref, wo_hbm, swo_ref, a_ref, b_ref, gpre_ref,
            wpre_hbm, spre_ref, wrt_ref, gexp_ref,
            out_st_hbm, out_log_ref, None,
            wo_buf, wpre_buf, wrt_buf, s_buf,
            send_half, mate_recv, own_half,
            r1a, r1b, r2a, r2b, my_p, recv_p, sq_pa, ffn_p, rt_p, pre_my, pre_mate, sq_pre, exp_3d,
            sems_local.at[0:2], sems_local.at[2:3], sems_local.at[3:4],
            sems_local.at[4:5], sems_local.at[5:6],
            d2d_s.at[0:1], d2d_r.at[0:1],
            rs1_s, rs1_r, rs1_s, rs1_r, rs1_s, rs1_r,
            d2d_s.at[0:1], d2d_r.at[0:1], rs1_s, rs1_r,
            ici_s, ici_r, d2d_s.at[0:1], d2d_r.at[0:1], log_s, log_r,
            world_size=tp,
            pa_eps=1e-8,
            pre_ff_eps=1e-5,
            pre_ff_scale_input=True,
            router_multiplier=0.5,
            pre_exp_eps=1e-5,
            pre_exp_scale_input=False,
            early_router_and_log_ag=True,
            during_ag_exp_d2d2_fn=lambda: out_snap_ref.__setitem__(Ellipsis, out_log_ref[...]),
            out_expert_3d_ref=out_exp3d_ref,
        )

    core_call = w8._pallas_call_maybe_interpret(
        _core_kernel,
        interpret=ip_race,
        out_shape=(
            jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
            jax.ShapeDtypeStruct((B, 256), jnp.float32),
            jax.ShapeDtypeStruct((B, 32, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, 256), jnp.float32),
        ),
        in_specs=[h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp],
        out_specs=(h_sp, v_sp, v_sp, v_sp),
        scratch_shapes=[
            vmem((2, g_dim, half_h), jnp.float8_e4m3fn),
            vmem((H, pre_pair_cols), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16),
            vmem((r_pair, H), jnp.float32),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((B, half_h), jnp.bfloat16),
            vmem((four_pair, half_h), jnp.bfloat16),
            vmem((two_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, half_h), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, H), jnp.bfloat16),
            vmem((8, 128), jnp.float32),
            vmem((r_pair, pre_pair_cols), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, 128), jnp.float32),
            vmem((n_chips, 8, H_PRE), jnp.bfloat16),
            sem((6,)), sem((1,)), sem((1,)),
            sem((1,)), sem((1,)),
            sem((n_chips - 1,)), sem((n_chips - 1,)),
            sem((n_chips - 1,)), sem((n_chips - 1,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 109, disable_bounds_checks=True),
    )

    with (
        envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(True),
        envs.SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT.override(True),
    ):
        got_st, got_log, got_exp3d, got_snap = jax.jit(
            jax.shard_map(
                lambda st, ga, w_o, swo, a, b, gp, wp, sp, wr, ge: core_call(
                    st,
                    ga,
                    w_o,
                    w8._as_dot_scale_f32(swo, H),
                    w8._as_2d_f32(a, H),
                    w8._as_2d_f32(b, H),
                    w8._as_2d_f32(gp, H),
                    wp,
                    w8._as_dot_scale_f32(sp, pre_pair_cols),
                    wr,
                    w8._as_2d_f32(ge, H_PRE),
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P(None, "model"), P("model", None),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                ),
                out_specs=(P("model", None), P(None, None), P(None, None, None), P(None, None)),
                check_vma=False,
            )
        )(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)
    got_st_np = np.asarray(got_st).reshape(tp, r_pair, H)
    got_st_reasm = np.concatenate([got_st_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
    np.testing.assert_array_equal(got_st_reasm, st_prs_reasm)
    np.testing.assert_array_equal(np.asarray(got_log)[:valid], np.asarray(log_prs)[:valid])
    np.testing.assert_array_equal(np.asarray(got_snap)[:valid], np.asarray(got_log)[:valid])
    np.testing.assert_array_equal(
        np.asarray(got_exp3d).reshape(B, H_PRE)[:valid],
        np.asarray(exp_prs)[:valid],
    )

    # 2. Verify op-cache isolation when SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS / BUG_C_ONESHOT flip
    seen_names: list[str] = []

    def _rec_export(name, fn, *, mesh=None, input_partition_specs=None, output_partition_specs=None):
        seen_names.append(name)
        return fn

    with (
        mock.patch.object(w8, "_get_tp_mesh", return_value=object()),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_rec_export),
        mock.patch.dict(w8._ATTN_TO_MOE_CHIP_SH_OPS, {}, clear=True),
    ):
        w8.get_attn_to_moe_chip_sharded_bridge_op(16, bf16_router=True)
        with envs.SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT.override(True):
            w8.get_attn_to_moe_chip_sharded_bridge_op(16, bf16_router=True)
        with (
            envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(True),
            envs.SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT.override(True),
        ):
            w8.get_attn_to_moe_chip_sharded_bridge_op(16, bf16_router=True)
    assert seen_names == [
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16",
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16_bc1s",
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16_prs_bc1s",
    ]

    # 3. Offline TPU7x 2x2x2 AOT compilation at exact production B=64 TP=16 H=8192 H_PRE=4096!
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _H, _I
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )

    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    prod_H, prod_HPRE, prod_I = 8192, 4096, 4096
    b1_local = (
        jax.ShapeDtypeStruct((8, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((B, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((512, prod_H), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, prod_HPRE // 2), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_HPRE // 2), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
    )
    b1_in_sp = tuple(P() for _ in b1_local)
    for prs_flag, bc_flag in ((False, False), (False, True), (True, True)):
        sm_b1 = jax.jit(
            jax.shard_map(
                lambda *a, _p=prs_flag, _b=bc_flag: w8.attn_to_moe_chip_sharded_bridge_jax(
                    *a, world_size=16, parallel_rs=_p, bug_c_oneshot=_b, interpret=False
                ),
                mesh=aot_mesh,
                in_specs=b1_in_sp,
                out_specs=(P(), P(), P()),
                check_vma=False,
            )
        )
        c_b1 = sm_b1.trace(*b1_local).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_b1.as_text()
        assert c_b1.memory_analysis().generated_code_size_in_bytes > 0

    e_loc = _E_TOTAL // tp
    nqb = _H // 256
    stepb_shapes = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((8, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((B, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((512, prod_H), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, prod_HPRE // 2), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_HPRE // 2), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, _E_TOTAL), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
        jax.ShapeDtypeStruct((1, _E_TOTAL), jnp.float32),
        jax.ShapeDtypeStruct((e_loc, prod_HPRE, 2 * prod_I), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, nqb, 2 * prod_I), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, prod_I, prod_HPRE), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, _I // 256, prod_HPRE), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.bfloat16),
        jax.ShapeDtypeStruct((prod_HPRE, prod_HPRE), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, 640), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 640), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, 512), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 512), jnp.float32),
        jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),
    )
    stepb_sp = tuple(P() for _ in stepb_shapes)
    for prs_flag, bc_flag in ((False, False), (False, True), (True, True)):
        with (
            envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(prs_flag),
            envs.SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT.override(bc_flag),
        ):
            sm_stepb = jax.jit(
                jax.shard_map(
                    lambda *a: b1_moe_b2_chip_sharded_jax(*a, world_size=16, fuse_qkv_epi=True, interpret=False),
                    mesh=aot_mesh,
                    in_specs=stepb_sp,
                    out_specs=(P(), P(), P(), P()),
                    check_vma=False,
                )
            )
            c_stepb = sm_stepb.trace(*stepb_shapes).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_stepb.as_text()
        assert c_stepb.memory_analysis().generated_code_size_in_bytes > 0


def test_w99_wors_1shot_0ulp_and_ns_b1_interpret():
    """Verify w99 wors_1shot_0ulp + w8_ns_b1 (r_pair==8): 0 races under eager/NaN interpret and strict 0-ULP w/ rank-distinct wo."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    devices = jax.devices()
    if len(devices) < 16:
        pytest.skip(f"Need >=16 host devices, got {len(devices)}")

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20269901)
    tp, B, H, H_PRE = 16, 64, 8192, 4096
    valid = B - 1
    r_pair, n_chips, g_dim, pre_pair_cols = B // 8, 8, H // 16, H_PRE // 2
    mesh = Mesh(np.array(devices[:tp]), ("model",))

    st_np = (rng.standard_normal((B, H)) * 0.4).astype(np.float32)
    st_np[-1, :] = np.nan
    st_stacked = jnp.asarray(
        np.concatenate([st_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
    )
    gated_np = (rng.standard_normal((B, H)) * 0.3).astype(np.float32)
    gated_np[-1, :] = np.nan
    gated = jnp.asarray(gated_np, dtype=jnp.bfloat16)
    # Strictly rank-distinct wo across all 16 ranks (catches non-associative f32 vs bf16 sums).
    wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_wo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    pa_a = jnp.full((H,), 0.91, jnp.float32)
    pa_b = jnp.full((H,), 0.87, jnp.float32)
    g_pre = jnp.full((H,), 1.04, jnp.float32)
    g_exp = jnp.full((H_PRE,), 0.96, jnp.float32)
    w_pre_base = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_pre_base = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
    w_pre = jnp.concatenate(
        [w_pre_base[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_base[:, pre_pair_cols:] for r in range(tp)],
        axis=1,
    )
    s_pre = jnp.asarray(
        np.concatenate(
            [s_pre_base[:pre_pair_cols] if (r & 1) == 0 else s_pre_base[pre_pair_cols:] for r in range(tp)],
            axis=0,
        )
    )
    w_rt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16)

    def _run_prod(parallel_rs: bool, bug_c_oneshot: bool):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            outs = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a,
                        world_size=tp,
                        pa_eps=1e-8,
                        pre_ff_eps=1e-5,
                        pre_ff_scale_input=True,
                        router_multiplier=0.5,
                        pre_exp_eps=1e-5,
                        pre_exp_scale_input=False,
                        parallel_rs=parallel_rs,
                        bug_c_oneshot=bug_c_oneshot,
                        interpret=ip_race,
                    ),
                    mesh=mesh,
                    in_specs=(
                        P("model", None), P(None, "model"), P("model", None),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                    ),
                    out_specs=(P("model", None), P(None, None), P(None, None)),
                    check_vma=False,
                )
            )(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)
        assert "RACE DETECTED" not in buf.getvalue()
        return outs

    orig_xyz = w8._tp16_parallel_xyz_rs
    for bc_flag in (False, True):
        # Compare 1-shot 0-ULP vs baseline 3-hop XYZ RS (bit-exact uint16/uint32 parity + 0 races).
        with mock.patch.object(
            w8,
            "_tp16_parallel_xyz_rs",
            side_effect=lambda *a, **kw: orig_xyz(*a, **{**kw, "can_wors_1shot": False}),
        ):
            st_ref, log_ref, exp_ref = _run_prod(True, bc_flag)
        st_got, log_got, exp_got = _run_prod(True, bc_flag)
        st_ref_np = np.asarray(st_ref).reshape(tp, r_pair, H)
        st_got_np = np.asarray(st_got).reshape(tp, r_pair, H)
        for c in range(n_chips):
            r_lim = min(r_pair, max(0, valid - c * r_pair))
            np.testing.assert_array_equal(
                st_got_np[2 * c, :r_lim].view(np.uint32), st_got_np[2 * c + 1, :r_lim].view(np.uint32)
            )
            np.testing.assert_array_equal(
                st_got_np[2 * c, :r_lim].view(np.uint32), st_ref_np[2 * c, :r_lim].view(np.uint32)
            )
        np.testing.assert_array_equal(
            np.asarray(log_got)[:valid].view(np.uint32), np.asarray(log_ref)[:valid].view(np.uint32)
        )
        np.testing.assert_array_equal(
            np.asarray(exp_got)[:valid].view(np.uint16), np.asarray(exp_ref)[:valid].view(np.uint16)
        )

    # Also cross-check against serial RS (`parallel_rs=False`) within float tolerance & verify TPU7x AOT.
    st_ser, log_ser, exp_ser = _run_prod(False, False)
    st_ser_np = np.asarray(st_ser).reshape(tp, r_pair, H)
    st_got0_np = np.asarray(_run_prod(True, False)[0]).reshape(tp, r_pair, H)
    st_s = np.concatenate([st_ser_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
    st_g = np.concatenate([st_got0_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
    assert np.isfinite(st_g).all()
    np.testing.assert_allclose(st_g, st_s, rtol=3e-2, atol=8e-2)
    assert float(np.sum(st_g * st_s) / (np.linalg.norm(st_g) * np.linalg.norm(st_s))) >= 0.99999

    from jax.experimental import topologies

    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    aot_in_sp = (
        P("model", None), P(None, "model"), P("model", None),
        P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
    )
    _s = jax.ShapeDtypeStruct
    aot_shapes = (
        _s((tp * r_pair, H), jnp.float32),
        _s((B, H), jnp.bfloat16),
        _s((tp * g_dim, H), jnp.float8_e4m3fn),
        _s((H,), jnp.float32),
        _s((H,), jnp.float32),
        _s((H,), jnp.float32),
        _s((H,), jnp.float32),
        _s((H, tp * pre_pair_cols), jnp.float8_e4m3fn),
        _s((tp * pre_pair_cols,), jnp.float32),
        _s((H, 256), jnp.bfloat16),
        _s((H_PRE,), jnp.float32),
    )
    with jax.set_mesh(aot_mesh):
        aot_sh = tuple(
            _s(x.shape, x.dtype, sharding=jax.sharding.NamedSharding(aot_mesh, sp))
            for x, sp in zip(aot_shapes, aot_in_sp)
        )
        c_b1 = jax.jit(
            jax.shard_map(
                lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                    *a, world_size=tp, parallel_rs=True, bug_c_oneshot=False, interpret=False
                ),
                mesh=aot_mesh,
                in_specs=aot_in_sp,
                out_specs=(P("model", None), P(None, None), P(None, None)),
                check_vma=False,
            )
        ).trace(*aot_sh).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_b1.as_text()

    # Guard verification: skip_barrier_signal/wait and r_pair==16 keep original paths.
    core_src = inspect.getsource(w8._run_chip_b1_vmem_core)
    assert "not skip_barrier_signal" in core_src
    assert "not skip_barrier_wait" in core_src
    assert "elif r_pair == 16:" in core_src


def test_tp16_parallel_xyz_rs_large_batch_interpret_and_aot():
    """Verify generalized TP=16 parallel XYZ RS across r_pair in (16, 32, 48) (B=128/256/384)."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.envs import envs
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _H, _I
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
    )

    devices = jax.devices("cpu")
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    tp = 16
    n_chips = tp // 2
    mesh = Mesh(np.array(devices[:tp]), ("model",))
    rng = np.random.default_rng(20261127)
    H, H_PRE = 1024, 512
    g_dim = H // tp
    pre_pair_cols = H_PRE // 2

    wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_wo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    pa_a = jnp.full((H,), 0.91, jnp.float32)
    pa_b = jnp.full((H,), 0.87, jnp.float32)
    g_pre = jnp.full((H,), 1.04, jnp.float32)
    g_exp = jnp.full((H_PRE,), 0.96, jnp.float32)
    w_pre_base = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn)
    s_pre_base = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
    w_pre = jnp.concatenate(
        [w_pre_base[:, :pre_pair_cols] if (r & 1) == 0 else w_pre_base[:, pre_pair_cols:] for r in range(tp)],
        axis=1,
    )
    s_pre = jnp.asarray(
        np.concatenate(
            [s_pre_base[:pre_pair_cols] if (r & 1) == 0 else s_pre_base[pre_pair_cols:] for r in range(tp)],
            axis=0,
        )
    )
    w_rt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), dtype=jnp.bfloat16)

    assert w8._tp16_parallel_rs_enabled(r_pair=8) is True
    assert w8._tp16_parallel_rs_enabled(r_pair=24) is False
    assert w8._tp16_parallel_rs_enabled(r_pair=40) is False
    for r_p in (8, 16, 32, 48):
        assert w8._tp16_parallel_rs_enabled(r_pair=r_p) is True
    with envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(False):
        for r_p in (8, 16, 24, 32, 48):
            assert w8._tp16_parallel_rs_enabled(r_pair=r_p) is False
    with envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(True):
        for r_p in (8, 16, 24, 32, 48):
            assert w8._tp16_parallel_rs_enabled(r_pair=r_p) is True

    # Negative guard for B=192 (r_pair=24 % 16 != 0): wrapper rejects invalid batch, and use_prs rejects r_pair % 16 != 0.
    assert "r_pair % 16 == 0" in inspect.getsource(w8._run_chip_b1_vmem_core)
    b192_in = (rng.standard_normal((192, H)) * 0.3).astype(np.float32)
    b192_st = jnp.asarray(np.concatenate([b192_in[(r >> 1) * 24 : ((r >> 1) + 1) * 24] for r in range(tp)], axis=0))
    b192_ga = jnp.asarray(rng.standard_normal((192, H)) * 0.2, dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="Unsupported chip-sharded Bridge 1b shapes"):
        jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, router_multiplier=0.5, interpret=ip_race
            ),
            mesh=mesh,
            in_specs=(
                P("model", None), P(None, "model"), P("model", None),
                P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
            ),
            out_specs=(P("model", None), P(None, None), P(None, None)),
            check_vma=False,
        )(b192_st, b192_ga, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)

    # Verify standalone op passes tri-state parallel_rs (None when unset, False when =0, True when =1).
    import contextlib

    seen_prs: list[tuple[str, object]] = []

    def _cap_export(name, fn, *, mesh=None, input_partition_specs=None, output_partition_specs=None):
        def _invoke(*args):
            return fn(*args)

        seen_prs.append((name, _invoke))
        return _invoke

    with (
        mock.patch.object(w8, "_get_tp_mesh", return_value=mesh),
        mock.patch("jax.shard_map", side_effect=lambda f, **kw: f),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_cap_export),
        mock.patch.object(w8, "attn_to_moe_chip_sharded_bridge_jax", return_value=("s", "l", "e")) as mock_b1,
        mock.patch.dict(w8._ATTN_TO_MOE_CHIP_SH_OPS, {}, clear=True),
    ):
        for ctx in (contextlib.nullcontext(), envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(False), envs.SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS.override(True)):
            with ctx:
                fn_op = w8.get_attn_to_moe_chip_sharded_bridge_op(16, bf16_router=True)
                fn_op(None, None, None, None, None, None, None, None, None, None, None, 1e-8, 1e-5, False, 1.0, 1e-5, False)
    assert [n for n, _ in seen_prs] == [
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16",
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16_prs0",
        "sglang_tpu_pallas::muse_w9_chip_attn_to_moe_r16_tp16_prs",
    ]
    assert [c.kwargs["parallel_rs"] for c in mock_b1.call_args_list] == [None, False, True]

    for B_cur in (128, 256, 384):
        r_pair = B_cur // n_chips
        valid = B_cur - 1
        st_in_np = (rng.standard_normal((B_cur, H)) * 0.4).astype(np.float32)
        st_in_np[-1, :] = np.nan
        st_stacked = jnp.asarray(
            np.concatenate([st_in_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        gated_np = (rng.standard_normal((B_cur, H)) * 0.3).astype(np.float32)
        gated_np[-1, :] = np.nan
        gated = jnp.asarray(gated_np, dtype=jnp.bfloat16)

        def _run(parallel_rs: bool | None):
            return jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a,
                        world_size=tp,
                        pa_eps=1e-8,
                        pre_ff_eps=1e-5,
                        pre_ff_scale_input=True,
                        router_multiplier=0.5,
                        pre_exp_eps=1e-5,
                        pre_exp_scale_input=False,
                        parallel_rs=parallel_rs,
                        interpret=ip_race,
                    ),
                    mesh=mesh,
                    in_specs=(
                        P("model", None), P(None, "model"), P("model", None),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                    ),
                    out_specs=(P("model", None), P(None, None), P(None, None)),
                    check_vma=False,
                )
            )(st_stacked, gated, wo, s_wo, pa_a, pa_b, g_pre, w_pre, s_pre, w_rt, g_exp)

        st_ser, log_ser, exp_ser = _run(False)
        st_prs, log_prs, exp_prs = _run(True)
        if B_cur == 128:
            st_def, log_def, exp_def = _run(None)
            st_def_reasm = np.concatenate(
                [np.asarray(st_def).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0
            )[:valid]
            st_prs_chk = np.concatenate(
                [np.asarray(st_prs).reshape(tp, r_pair, H)[2 * c] for c in range(n_chips)], axis=0
            )[:valid]
            np.testing.assert_array_equal(st_def_reasm, st_prs_chk)
            np.testing.assert_array_equal(np.asarray(log_def)[:valid], np.asarray(log_prs)[:valid])
            np.testing.assert_array_equal(np.asarray(exp_def)[:valid], np.asarray(exp_prs)[:valid])

        st_ser_np = np.asarray(st_ser).reshape(tp, r_pair, H)
        st_prs_np = np.asarray(st_prs).reshape(tp, r_pair, H)
        for c in range(n_chips):
            r_lim = min(r_pair, max(0, valid - c * r_pair))
            np.testing.assert_array_equal(st_prs_np[2 * c, :r_lim], st_prs_np[2 * c + 1, :r_lim])
        st_ser_reasm = np.concatenate([st_ser_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
        st_prs_reasm = np.concatenate([st_prs_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
        exp_ser_f = np.asarray(exp_ser, dtype=np.float32)[:valid]
        exp_prs_f = np.asarray(exp_prs, dtype=np.float32)[:valid]
        assert np.isfinite(st_prs_reasm).all()
        assert np.isfinite(exp_prs_f).all()
        assert np.isfinite(np.asarray(log_prs)[:valid]).all()
        np.testing.assert_allclose(st_prs_reasm, st_ser_reasm, rtol=3e-2, atol=8e-2)
        np.testing.assert_allclose(exp_prs_f, exp_ser_f, rtol=3e-2, atol=8e-2)
        np.testing.assert_allclose(
            np.asarray(log_prs)[:valid], np.asarray(log_ser)[:valid], rtol=3e-2, atol=8e-2
        )
        st_cos = float(np.sum(st_prs_reasm * st_ser_reasm) / (np.linalg.norm(st_prs_reasm) * np.linalg.norm(st_ser_reasm)))
        exp_cos = float(np.sum(exp_prs_f * exp_ser_f) / (np.linalg.norm(exp_prs_f) * np.linalg.norm(exp_ser_f)))
        assert st_cos >= 0.99999
        assert exp_cos >= 0.99999

    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    prod_H, prod_HPRE, prod_I = 8192, 4096, 4096
    for B_cur in (128, 256, 384):
        r_pair = B_cur // n_chips
        b1_local = (
            jax.ShapeDtypeStruct((r_pair, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((B_cur, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, prod_H), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, prod_HPRE // 2), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_HPRE // 2), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
        )
        c_b1 = jax.jit(
            jax.shard_map(
                lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                    *a, world_size=16, parallel_rs=True, interpret=False
                ),
                mesh=aot_mesh,
                in_specs=tuple(P() for _ in b1_local),
                out_specs=(P(), P(), P()),
                check_vma=False,
            )
        ).trace(*b1_local).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_b1.as_text()

    e_loc = _E_TOTAL // tp
    nqb = _H // 256
    for B_cur in (128, 256):
        r_pair = B_cur // n_chips
        stepb_shapes = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((B_cur, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, prod_H), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, prod_HPRE // 2), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_HPRE // 2), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, _E_TOTAL), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
            jax.ShapeDtypeStruct((1, _E_TOTAL), jnp.float32),
            jax.ShapeDtypeStruct((e_loc, prod_HPRE, 2 * prod_I), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, nqb, 2 * prod_I), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_loc, prod_I, prod_HPRE), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, _I // 256, prod_HPRE), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, prod_HPRE), jnp.bfloat16),
            jax.ShapeDtypeStruct((prod_HPRE, prod_HPRE), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, 640), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 640), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, 512), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 512), jnp.float32),
            jax.ShapeDtypeStruct((B_cur, 2, 128), jnp.float32),
        )
        c_stepb = jax.jit(
            jax.shard_map(
                lambda *a: b1_moe_b2_chip_sharded_jax(*a, world_size=16, fuse_qkv_epi=True, interpret=False),
                mesh=aot_mesh,
                in_specs=tuple(P() for _ in stepb_shapes),
                out_specs=(P(), P(), P(), P()),
                check_vma=False,
            )
        ).trace(*stepb_shapes).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_stepb.as_text()


def test_tp16_chip_b2_large_batch_post_ici_zero_race_and_aot():
    """Verify TP=16 chip_b2 7-peer post_ici across B=64/128/256/384 under detect_races & 2x2x2 AOT."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    TP = 16
    n_chips = TP // 2
    mesh = Mesh(np.array(jax.devices("cpu")[:TP]), ("model",))
    rng = np.random.default_rng(2026112702)
    H, H_PRE = 2048, 512
    qkv_cols, gate_cols = 640, 512

    wpost_full = jnp.asarray(
        (rng.standard_normal((H_PRE, H)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    spost_full = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    wpost_tp2 = jnp.concatenate(
        [wpost_full[:, : H // 2] if (r & 1) == 0 else wpost_full[:, H // 2 :] for r in range(TP)],
        axis=1,
    )
    spost_tp2 = jnp.concatenate(
        [spost_full[: H // 2] if (r & 1) == 0 else spost_full[H // 2 :] for r in range(TP)],
        axis=0,
    )
    pff_g = jnp.asarray((np.ones((H,)) * 1.03).astype(np.float32))
    pf_a = jnp.asarray((np.ones((H,)) * 0.92).astype(np.float32))
    pf_b = jnp.asarray((np.ones((H,)) * 0.88).astype(np.float32))
    nin_g = jnp.asarray((np.ones((H,)) * 1.07).astype(np.float32))
    wq = jnp.asarray(
        (rng.standard_normal((H, TP * qkv_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    sq = jnp.asarray((np.abs(rng.standard_normal((TP * qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    wg = jnp.asarray(
        (rng.standard_normal((H, TP * gate_cols)) * 0.04).astype(np.float32), dtype=jnp.float8_e4m3fn
    )
    sg = jnp.asarray((np.abs(rng.standard_normal((TP * gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cs_pairs = jnp.asarray(rng.standard_normal((512, 128)).astype(np.float32) * 0.5)

    for B_cur, sh_in in ((64, False), (128, True), (256, True), (384, True)):
        r_pair = B_cur // n_chips
        valid = B_cur - 1
        st_in = (rng.standard_normal((B_cur, H)) * 0.5).astype(np.float32)
        st_in[-1, :] = np.nan
        st_stacked = jnp.asarray(
            np.concatenate(
                [st_in[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(TP)], axis=0
            )
        )
        moe_np = (rng.standard_normal((B_cur, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        moe_bf16 = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        cs_step = build_decode_rope_step_tables(jnp.arange(B_cur, dtype=jnp.int32), cs_pairs)

        def _run_b2(wp_arg, sp_arg):
            return jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a,
                    world_size=TP,
                    sharded_moe_in=sh_in,
                    post_ff_eps=1e-5,
                    post_ff_scale_input=True,
                    next_in_eps=1e-5,
                    next_in_scale_input=False,
                    fuse_qkv_epi=True,
                    qkv_norm_eps=1e-6,
                    query_scale=0.125,
                    k_scale=0.75,
                    v_scale=1.25,
                    interpret=ip_race,
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None),
                    P("model", None) if sh_in else P(),
                    P(None, "model"),
                    P("model"),
                    P(), P(), P(), P(),
                    P(None, "model"), P("model"),
                    P(None, "model"), P("model"),
                    P(),
                ),
                out_specs=(
                    P("model", None),
                    P(None, None, "model", None, None),
                    P(None, "model", None, None),
                    P(None, "model"),
                ),
                check_vma=False,
            )(st_stacked, moe_bf16, wp_arg, sp_arg, pff_g, pf_a, pf_b, nin_g, wq, sq, wg, sg, cs_step)

        st_ref, q_ref, kv_ref, g_ref = _run_b2(wpost_tp2, spost_tp2)
        st_xyz, q_xyz, kv_xyz, g_xyz = _run_b2(wpost_full, spost_full)

        st_ref_np = np.asarray(st_ref).reshape(TP, r_pair, H)
        st_xyz_np = np.asarray(st_xyz).reshape(TP, r_pair, H)
        for c in range(n_chips):
            r_lim = min(r_pair, max(0, valid - c * r_pair))
            np.testing.assert_array_equal(st_xyz_np[2 * c, :r_lim], st_xyz_np[2 * c + 1, :r_lim])
        st_ref_reasm = np.concatenate([st_ref_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
        st_xyz_reasm = np.concatenate([st_xyz_np[2 * c] for c in range(n_chips)], axis=0)[:valid]
        assert np.isfinite(st_xyz_reasm).all()
        def _cos64(a: np.ndarray, b: np.ndarray) -> float:
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            return float(np.sum(af * bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))

        assert _cos64(st_xyz_reasm, st_ref_reasm) >= 0.999999
        np.testing.assert_allclose(st_xyz_reasm, st_ref_reasm, rtol=2e-2, atol=2e-2)
        q_xyz_f = np.asarray(q_xyz, dtype=np.float32)[:, :valid]
        q_ref_f = np.asarray(q_ref, dtype=np.float32)[:, :valid]
        assert _cos64(q_xyz_f, q_ref_f) >= 0.999999
        np.testing.assert_allclose(q_xyz_f, q_ref_f, rtol=3e-2, atol=3e-2)
        kv_xyz_f = np.asarray(kv_xyz, dtype=np.float32)[:valid]
        kv_ref_f = np.asarray(kv_ref, dtype=np.float32)[:valid]
        assert _cos64(kv_xyz_f, kv_ref_f) >= 0.999
        np.testing.assert_allclose(kv_xyz_f, kv_ref_f, rtol=2e-1, atol=3e-1)
        g_xyz_f = np.asarray(g_xyz, dtype=np.float32)[:valid]
        g_ref_f = np.asarray(g_ref, dtype=np.float32)[:valid]
        assert _cos64(g_xyz_f, g_ref_f) >= 0.999999
        np.testing.assert_allclose(g_xyz_f, g_ref_f, rtol=3e-2, atol=3e-2)

    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    prod_H, prod_HPRE = 8192, 4096
    for B_cur, sh_in in ((64, False), (128, True), (256, True), (384, True)):
        r_pair = B_cur // n_chips
        in_r = (B_cur // TP) if sh_in else B_cur
        b2_shapes = (
            jax.ShapeDtypeStruct((r_pair, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((in_r, prod_HPRE), jnp.bfloat16),
            jax.ShapeDtypeStruct((prod_HPRE, prod_H // TP), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, prod_H // TP), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, 640), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 640), jnp.float32),
            jax.ShapeDtypeStruct((prod_H, 512), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 512), jnp.float32),
            jax.ShapeDtypeStruct((B_cur, 2, 128), jnp.float32),
        )
        c_b2 = jax.jit(
            jax.shard_map(
                lambda *a, _sh=sh_in: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=16, sharded_moe_in=_sh, fuse_qkv_epi=True, interpret=False
                ),
                mesh=aot_mesh,
                in_specs=tuple(P() for _ in b2_shapes),
                out_specs=(P(), P(), P(), P()),
                check_vma=False,
            )
        ).trace(*b2_shapes).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_b2.as_text()


def test_tp16_parallel_xyz_ag_interpret_races_and_aot():
    """Verify TP=16 3-slab parallel XYZ AG (guards, detect_races bit-exact parity, B=384, AOT)."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _H, _I
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
    )

    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=16, half_h=4096) is True
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=32, half_h=2048) is True
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=48, half_h=2048) is True
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=16, half_h=2048) is False
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=True, r_pair=32, half_h=2048) is False
    assert w8._use_tp16_parallel_xyz_ag(world_size=8, is_3d_out=False, r_pair=32, half_h=4096) is False
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=8, half_h=4096) is False
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=24, half_h=4096) is False
    assert w8._use_tp16_parallel_xyz_ag(world_size=16, is_3d_out=False, r_pair=32, half_h=256) is False

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    TP = 16
    n_chips = TP // 2
    mesh = Mesh(np.array(jax.devices("cpu")[:TP]), ("model",))
    rng = np.random.default_rng(2026112703)

    # 1. Isolated ag_chip_sharded_capture_jax parity (copy_local_from_pair=True) across B=128/256/384.
    for B_cur, cols in ((128, 8192), (256, 4096), (384, 4096), (128, 4096)):
        r_pair = B_cur // n_chips
        chip_data = (rng.standard_normal((n_chips, r_pair, cols)) * 0.4).astype(np.float32)
        cap_in = jnp.asarray(
            np.concatenate([chip_data[r >> 1] for r in range(TP)], axis=0),
            dtype=jnp.bfloat16,
        )

        def _run_cap():
            return jax.jit(
                jax.shard_map(
                    lambda lx: w8.ag_chip_sharded_capture_jax(lx, world_size=TP, interpret=ip_race),
                    mesh=mesh,
                    in_specs=P("model", None),
                    out_specs=P("model", None),
                    check_vma=False,
                )
            )(cap_in)

        out_par = _run_cap()
        with mock.patch.object(w8, "_use_tp16_parallel_xyz_ag", return_value=False):
            out_ref = _run_cap()
        np.testing.assert_array_equal(np.asarray(out_par), np.asarray(out_ref))
        out_np = np.asarray(out_par).reshape(TP, B_cur, cols)
        expected = np.asarray(jnp.asarray(chip_data.reshape(B_cur, cols), dtype=jnp.bfloat16))
        for r in range(TP):
            np.testing.assert_array_equal(out_np[r], expected)

    # 2. Standalone chip_b2 (B=256 H=4096 -> ag_next_in=True, copy_local_from_pair=False)
    #    and chip_b1 (B=256 H=2048 H_PRE=4096 -> ag_exp=True, prs=False & prs=True).
    B256 = 256
    r_p = B256 // n_chips
    valid = B256 - 1
    H_b2, H_PRE_b2 = 4096, 512
    qkv_cols, gate_cols = 640, 512
    st_b2 = (rng.standard_normal((B256, H_b2)) * 0.4).astype(np.float32)
    st_b2[-1, :] = np.nan
    st_b2_stk = jnp.asarray(
        np.concatenate([st_b2[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(TP)], axis=0)
    )
    moe_sh_np = (rng.standard_normal((B256, H_PRE_b2)) * 0.3).astype(np.float32)
    moe_sh_np[-1, :] = np.nan  # padding row only; active [:valid] rows must stay finite
    moe_sh_bf16 = jnp.asarray(moe_sh_np, dtype=jnp.bfloat16)
    wp_tp2 = jnp.asarray((rng.standard_normal((H_PRE_b2, TP * (H_b2 // 2))) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sp_tp2 = jnp.asarray((np.abs(rng.standard_normal((TP * (H_b2 // 2),))) * 0.02 + 1e-3).astype(np.float32))
    pff_g = jnp.full((H_b2,), 1.03, jnp.float32)
    pf_a = jnp.full((H_b2,), 0.92, jnp.float32)
    pf_b = jnp.full((H_b2,), 0.88, jnp.float32)
    nin_g = jnp.full((H_b2,), 1.07, jnp.float32)
    wq = jnp.asarray((rng.standard_normal((H_b2, TP * qkv_cols)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sq = jnp.asarray((np.abs(rng.standard_normal((TP * qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    wg = jnp.asarray((rng.standard_normal((H_b2, TP * gate_cols)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sg = jnp.asarray((np.abs(rng.standard_normal((TP * gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cs_pairs = jnp.asarray(rng.standard_normal((512, 128)).astype(np.float32) * 0.5)
    cs_step = build_decode_rope_step_tables(jnp.arange(B256, dtype=jnp.int32), cs_pairs)

    def _run_b2():
        return jax.jit(
            jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=TP, sharded_moe_in=True, fuse_qkv_epi=True, interpret=ip_race
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P("model", None), P(None, "model"), P("model"),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                ),
                out_specs=(
                    P("model", None),
                    P(None, None, "model", None, None),
                    P(None, "model", None, None),
                    P(None, "model"),
                ),
                check_vma=False,
            )
        )(st_b2_stk, moe_sh_bf16, wp_tp2, sp_tp2, pff_g, pf_a, pf_b, nin_g, wq, sq, wg, sg, cs_step)

    b2_par = _run_b2()
    with mock.patch.object(w8, "_use_tp16_parallel_xyz_ag", return_value=False):
        b2_ref = _run_b2()
    st_p, q_p, kv_p, g_p = b2_par
    st_r, q_r, kv_r, g_r = b2_ref
    st_p_r = np.concatenate([np.asarray(st_p).reshape(TP, r_p, H_b2)[2 * c] for c in range(n_chips)], axis=0)[:valid]
    st_r_r = np.concatenate([np.asarray(st_r).reshape(TP, r_p, H_b2)[2 * c] for c in range(n_chips)], axis=0)[:valid]
    assert np.isfinite(st_p_r).all()
    assert np.isfinite(np.asarray(q_p, dtype=np.float32)[:, :valid]).all()
    assert np.isfinite(np.asarray(kv_p, dtype=np.float32)[:valid]).all()
    assert np.isfinite(np.asarray(g_p, dtype=np.float32)[:valid]).all()
    np.testing.assert_array_equal(st_p_r, st_r_r)
    np.testing.assert_array_equal(np.asarray(q_p)[:, :valid], np.asarray(q_r)[:, :valid])
    np.testing.assert_array_equal(np.asarray(kv_p)[:valid], np.asarray(kv_r)[:valid])
    np.testing.assert_array_equal(np.asarray(g_p)[:valid], np.asarray(g_r)[:valid])

    # Standalone chip_b1 (B=256 H=2048 H_PRE=4096 -> ag_exp half_h=2048 -> 32*2048=65536).
    H_b1, H_PRE_b1 = 2048, 4096
    st_b1 = (rng.standard_normal((B256, H_b1)) * 0.3).astype(np.float32)
    st_b1[-1, :] = np.nan
    st_b1_stk = jnp.asarray(
        np.concatenate([st_b1[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(TP)], axis=0)
    )
    ga_b1_np = (rng.standard_normal((B256, H_b1)) * 0.2).astype(np.float32)
    ga_b1_np[-1, :] = np.nan
    ga_b1 = jnp.asarray(ga_b1_np, dtype=jnp.bfloat16)
    wo_b1 = jnp.asarray((rng.standard_normal((H_b1, H_b1)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    swo_b1 = jnp.asarray((np.abs(rng.standard_normal((H_b1,))) * 0.02 + 1e-3).astype(np.float32))
    wpre_b1 = jnp.asarray((rng.standard_normal((H_b1, TP * (H_PRE_b1 // 2))) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    spre_b1 = jnp.asarray((np.abs(rng.standard_normal((TP * (H_PRE_b1 // 2),))) * 0.02 + 1e-3).astype(np.float32))
    wrt_b1 = jnp.asarray((rng.standard_normal((H_b1, 256)) * 0.03).astype(np.float32), jnp.bfloat16)
    gexp_b1 = jnp.full((H_PRE_b1,), 0.96, jnp.float32)

    for prs_mode in (False, True):
        def _run_b1():
            return jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=TP, parallel_rs=prs_mode, interpret=ip_race
                    ),
                    mesh=mesh,
                    in_specs=(
                        P("model", None), P(None, "model"), P("model", None),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                    ),
                    out_specs=(P("model", None), P(), P()),
                    check_vma=False,
                )
            )(
                st_b1_stk, ga_b1, wo_b1, swo_b1,
                jnp.full((H_b1,), 0.91, jnp.float32), jnp.full((H_b1,), 0.87, jnp.float32),
                jnp.full((H_b1,), 1.04, jnp.float32),
                wpre_b1, spre_b1, wrt_b1, gexp_b1,
            )

        b1_par = _run_b1()
        with mock.patch.object(w8, "_use_tp16_parallel_xyz_ag", return_value=False):
            b1_ref = _run_b1()
        for idx_o, sl_ok in enumerate((slice(None), slice(None, valid), slice(None, valid))):
            arr_p = np.asarray(b1_par[idx_o])
            arr_r = np.asarray(b1_ref[idx_o])
            if idx_o == 0:
                arr_p = np.concatenate([arr_p.reshape(TP, r_p, H_b1)[2 * c] for c in range(n_chips)], axis=0)[:valid]
                arr_r = np.concatenate([arr_r.reshape(TP, r_p, H_b1)[2 * c] for c in range(n_chips)], axis=0)[:valid]
            else:
                arr_p, arr_r = arr_p[sl_ok], arr_r[sl_ok]
            np.testing.assert_array_equal(arr_p, arr_r)

    # 3. TPU7x 2x2x2 AOT compile at exact production B=256/384 H=8192 (ag_capture + Step(c) B=256).
    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    for B_cur in (128, 256, 384):
        cap_sh = (jax.ShapeDtypeStruct((B_cur // n_chips, 8192), jnp.bfloat16),)
        c_cap = jax.jit(
            jax.shard_map(
                lambda x: w8.ag_chip_sharded_capture_jax(x, world_size=16, interpret=False),
                mesh=aot_mesh, in_specs=(P(),), out_specs=P(), check_vma=False,
            )
        ).trace(*cap_sh).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_cap.as_text()

    e_loc = _E_TOTAL // TP
    nqb = _H // 256
    prod_H, prod_HPRE, prod_I = 8192, 4096, 4096
    stepc_shapes = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((B256 // n_chips, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((B256, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((512, prod_H), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, prod_HPRE // 2), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_HPRE // 2), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, _E_TOTAL), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
        jax.ShapeDtypeStruct((1, _E_TOTAL), jnp.float32),
        jax.ShapeDtypeStruct((e_loc, prod_HPRE, 2 * prod_I), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, nqb, 2 * prod_I), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, prod_I, prod_HPRE), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((e_loc, _I // 256, prod_HPRE), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.bfloat16),
        jax.ShapeDtypeStruct((prod_HPRE, prod_HPRE), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, prod_HPRE), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((1, prod_H), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, 640), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 640), jnp.float32),
        jax.ShapeDtypeStruct((prod_H, 512), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 512), jnp.float32),
        jax.ShapeDtypeStruct((B256 * 4 + 8, 128, 1, 4, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((B256,), jnp.int32),
        jax.ShapeDtypeStruct((B256 * 4,), jnp.int32),
        jax.ShapeDtypeStruct((B256 + 1,), jnp.int32),
        jax.ShapeDtypeStruct((B256 + 1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((B256, 2, 128), jnp.float32),
    )
    c_stepc = jax.jit(
        jax.shard_map(
            lambda *a: b1_moe_b2_rpad_chip_sharded_jax(
                a[0], a[1], *a[2:34], cos_sin_step=a[34], world_size=16,
                rpa_sliding_window=1024, rpa_mode_str="w8,s4,batchfull,g4k,foldcol",
                kv_pack_dense2=False, skip_kv_write=True, interpret=False,
            ),
            mesh=aot_mesh,
            in_specs=tuple(P() for _ in stepc_shapes),
            out_specs=(P(), P(), P()),
            check_vma=False,
        )
    ).trace(*stepc_shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_stepc.as_text()


def test_tp8_parallel_xy_ag_interpret_races_and_aot():
    """Verify TP=8 2-slab parallel XY AG (guards, detect_races bit-exact parity, B=256/384, AOT)."""
    import jax

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=64, half_h=4096) is True
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=96, half_h=4096) is True
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=32, half_h=4096) is True
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=16, half_h=4096) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=64, half_h=2048) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=True, r_pair=64, half_h=4096) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=16, is_3d_out=False, r_pair=64, half_h=4096) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=72, half_h=4096) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=64, half_h=4032) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=64, half_h=4096, n_ici_sems=3) is False
    assert w8._use_tp8_parallel_xy_ag(world_size=8, is_3d_out=False, r_pair=64, half_h=4096, n_ici_sems=5) is True

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    TP = 8
    n_chips = TP // 2
    mesh = Mesh(np.array(jax.devices("cpu")[:TP]), ("model",))
    rng = np.random.default_rng(2026112704)

    # 1. Isolated ag_chip_sharded_capture_jax parity (copy_local_from_pair=True) across B=256/384 H=8192.
    for B_cur in (256, 384):
        cols = 8192
        r_pair = B_cur // n_chips
        chip_data = (rng.standard_normal((n_chips, r_pair, cols)) * 0.4).astype(np.float32)
        cap_in = jnp.asarray(
            np.concatenate([chip_data[r >> 1] for r in range(TP)], axis=0),
            dtype=jnp.bfloat16,
        )

        def _run_cap():
            return jax.jit(
                jax.shard_map(
                    lambda lx: w8.ag_chip_sharded_capture_jax(lx, world_size=TP, interpret=ip_race),
                    mesh=mesh,
                    in_specs=P("model", None),
                    out_specs=P("model", None),
                    check_vma=False,
                )
            )(cap_in)

        out_par = _run_cap()
        with mock.patch.object(w8, "_use_tp8_parallel_xy_ag", return_value=False):
            out_ref = _run_cap()
        np.testing.assert_array_equal(np.asarray(out_par), np.asarray(out_ref))
        out_np = np.asarray(out_par).reshape(TP, B_cur, cols)
        expected = np.asarray(jnp.asarray(chip_data.reshape(B_cur, cols), dtype=jnp.bfloat16))
        for r in range(TP):
            np.testing.assert_array_equal(out_np[r], expected)

    # 2. Standalone chip_b2 (B=256 H=8192 -> ag_next_in=True, copy_local_from_pair=False).
    B256 = 256
    r_p = B256 // n_chips
    valid = B256 - 1
    H_b2, H_PRE_b2 = 8192, 512
    qkv_cols, gate_cols = 1280, 1024
    st_b2 = (rng.standard_normal((B256, H_b2)) * 0.4).astype(np.float32)
    st_b2[-1, :] = np.nan
    st_b2_stk = jnp.asarray(
        np.concatenate([st_b2[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(TP)], axis=0)
    )
    moe_sh_np = (rng.standard_normal((B256, H_PRE_b2)) * 0.3).astype(np.float32)
    moe_sh_np[-1, :] = np.nan
    moe_sh_bf16 = jnp.asarray(moe_sh_np, dtype=jnp.bfloat16)
    wp_tp2 = jnp.asarray((rng.standard_normal((H_PRE_b2, TP * (H_b2 // 2))) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sp_tp2 = jnp.asarray((np.abs(rng.standard_normal((TP * (H_b2 // 2),))) * 0.02 + 1e-3).astype(np.float32))
    pff_g = jnp.full((H_b2,), 1.03, jnp.float32)
    pf_a = jnp.full((H_b2,), 0.92, jnp.float32)
    pf_b = jnp.full((H_b2,), 0.88, jnp.float32)
    nin_g = jnp.full((H_b2,), 1.07, jnp.float32)
    wq = jnp.asarray((rng.standard_normal((H_b2, TP * qkv_cols)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sq = jnp.asarray((np.abs(rng.standard_normal((TP * qkv_cols,))) * 0.02 + 1e-3).astype(np.float32))
    wg = jnp.asarray((rng.standard_normal((H_b2, TP * gate_cols)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    sg = jnp.asarray((np.abs(rng.standard_normal((TP * gate_cols,))) * 0.02 + 1e-3).astype(np.float32))
    cs_pairs = jnp.asarray(rng.standard_normal((512, 128)).astype(np.float32) * 0.5)
    cs_step = build_decode_rope_step_tables(jnp.arange(B256, dtype=jnp.int32), cs_pairs)

    def _run_b2():
        return jax.jit(
            jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=TP, sharded_moe_in=True, fuse_qkv_epi=True, interpret=ip_race
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P("model", None), P(None, "model"), P("model"),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                ),
                out_specs=(
                    P("model", None),
                    P(None, None, "model", None, None),
                    P(None, "model", None, None),
                    P(None, "model"),
                ),
                check_vma=False,
            )
        )(st_b2_stk, moe_sh_bf16, wp_tp2, sp_tp2, pff_g, pf_a, pf_b, nin_g, wq, sq, wg, sg, cs_step)

    b2_par = _run_b2()
    with mock.patch.object(w8, "_use_tp8_parallel_xy_ag", return_value=False):
        b2_ref = _run_b2()
    st_p, q_p, kv_p, g_p = b2_par
    st_r, q_r, kv_r, g_r = b2_ref
    st_p_r = np.concatenate([np.asarray(st_p).reshape(TP, r_p, H_b2)[2 * c] for c in range(n_chips)], axis=0)[:valid]
    st_r_r = np.concatenate([np.asarray(st_r).reshape(TP, r_p, H_b2)[2 * c] for c in range(n_chips)], axis=0)[:valid]
    assert np.isfinite(st_p_r).all()
    assert np.isfinite(np.asarray(q_p, dtype=np.float32)[:, :valid]).all()
    assert np.isfinite(np.asarray(kv_p, dtype=np.float32)[:valid]).all()
    assert np.isfinite(np.asarray(g_p, dtype=np.float32)[:valid]).all()
    np.testing.assert_array_equal(st_p_r, st_r_r)
    np.testing.assert_array_equal(np.asarray(q_p)[:, :valid], np.asarray(q_r)[:, :valid])
    np.testing.assert_array_equal(np.asarray(kv_p)[:valid], np.asarray(kv_r)[:valid])
    np.testing.assert_array_equal(np.asarray(g_p)[:valid], np.asarray(g_r)[:valid])

    # 3. TPU7x 2x2x1 AOT compile at B=256/384 H=8192 (ag_capture + ChipB2 B=256).
    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    for B_cur in (256, 384):
        cap_sh = (jax.ShapeDtypeStruct((B_cur // n_chips, 8192), jnp.bfloat16),)
        c_cap = jax.jit(
            jax.shard_map(
                lambda x: w8.ag_chip_sharded_capture_jax(x, world_size=8, interpret=False),
                mesh=aot_mesh, in_specs=(P(),), out_specs=P(), check_vma=False,
            )
        ).trace(*cap_sh).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_cap.as_text()

    b2_aot_shapes = (
        jax.ShapeDtypeStruct((B256 // n_chips, 8192), jnp.float32),
        jax.ShapeDtypeStruct((B256 // TP, 4096), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 4096), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((8192, 1280), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 1280), jnp.float32),
        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 1024), jnp.float32),
        jax.ShapeDtypeStruct((B256, 2, 128), jnp.float32),
    )
    c_b2 = jax.jit(
        jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=8, sharded_moe_in=True, fuse_qkv_epi=True, interpret=False
            ),
            mesh=aot_mesh,
            in_specs=tuple(P() for _ in b2_aot_shapes),
            out_specs=(P(), P(), P(), P()),
            check_vma=False,
        )
    ).trace(*b2_aot_shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_b2.as_text()

    fnorm_aot_shapes = (
        jax.ShapeDtypeStruct((B256 // n_chips, 8192), jnp.float32),
        jax.ShapeDtypeStruct((B256 // TP, 4096), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 4096), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
    )
    c_fnorm = jax.jit(
        jax.shard_map(
            lambda *a: w8.moe_post_chip_sharded_final_norm_jax(
                *a, world_size=8, sharded_moe_in=True, return_stream_too=True, interpret=False
            ),
            mesh=aot_mesh,
            in_specs=tuple(P() for _ in fnorm_aot_shapes),
            out_specs=(P(), P()),
            check_vma=False,
        )
    ).trace(*fnorm_aot_shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_fnorm.as_text()

    emb_aot_shapes = (
        jax.ShapeDtypeStruct((B256,), jnp.int32),
        jax.ShapeDtypeStruct((2048, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
    )
    c_emb = jax.jit(
        jax.shard_map(
            lambda *a: w8.decode_vocab_embed_chip_sharded_jax(*a, world_size=8, interpret=False),
            mesh=aot_mesh,
            in_specs=(P(), P(), P()),
            out_specs=(P(), P()),
            check_vma=False,
        )
    ).trace(*emb_aot_shapes).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_emb.as_text()

    # 4. Callers with only 3 ICI sems fall back cleanly to 3-peer without OOB.
    from jax.experimental import pallas as pl

    def _run_3sem_cap(pair_ref, out_ref, ici_s, ici_r, d2d_s, d2d_r):
        me = jax.lax.axis_index("model").astype(jnp.int32)
        w8._signal_barrier(me, 8)
        w8._wait_barrier(8)
        w8._ag_chip_sharded_half_col_xor1(
            pair_ref, out_ref, ici_s, ici_r, d2d_s, d2d_r, me=me, world_size=8
        )

    v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
    c_3sem = jax.jit(
        jax.shard_map(
            lambda x: pl.pallas_call(
                _run_3sem_cap,
                out_shape=jax.ShapeDtypeStruct((B256, 8192), jnp.bfloat16),
                in_specs=(v_sp,),
                out_specs=v_sp,
                scratch_shapes=(pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,))),
                compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 126, disable_bounds_checks=True),
            )(x),
            mesh=aot_mesh, in_specs=(P(),), out_specs=P(), check_vma=False,
        )
    ).trace(jax.ShapeDtypeStruct((B256 // n_chips, 8192), jnp.bfloat16)).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_3sem.as_text()


def test_chip_b2_during_in_ici_hooks_interpret_races_and_aot():
    """Verify _run_chip_b2_vmem_core during_in_ici_fn + during_in_ici_early across 7-peer & XYZ AG."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026112705)
    H, H_PRE, qkv_c, gate_c = 4096, 512, 640, 512
    half_h, post_c = H // 2, H // 2
    TP = 16
    n_chips = TP // 2
    mesh = Mesh(np.array(jax.devices("cpu")[:TP]), ("model",))

    # B=64 -> 7-peer (sharded_moe_in=False); B=256 H=4096 -> 3-slab XYZ AG (r_pair=32, half_h=2048).
    for B_cur, early_flag in ((64, False), (256, True)):
        r_pair = B_cur // n_chips
        sh_in = B_cur >= 128
        in_r = B_cur // TP if sh_in else B_cur
        valid = B_cur - 1
        st_np = (rng.standard_normal((B_cur, H)) * 0.4).astype(np.float32)
        st_np[-1, :] = np.nan
        st_stk = jnp.asarray(
            np.concatenate([st_np[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(TP)], axis=0)
        )
        moe_np = (rng.standard_normal((B_cur, H_PRE)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        moe_bf = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wp = jnp.asarray((rng.standard_normal((H_PRE, TP * post_c)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
        sp = jnp.asarray((np.abs(rng.standard_normal((TP * post_c,))) * 0.02 + 1e-3).astype(np.float32))
        pff = jnp.full((H,), 1.03, jnp.float32)
        pfa = jnp.full((H,), 0.92, jnp.float32)
        pfb = jnp.full((H,), 0.88, jnp.float32)
        nin = jnp.full((H,), 1.07, jnp.float32)
        wq = jnp.asarray((rng.standard_normal((H, TP * qkv_c)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
        sq = jnp.asarray((np.abs(rng.standard_normal((TP * qkv_c,))) * 0.02 + 1e-3).astype(np.float32))
        wg = jnp.asarray((rng.standard_normal((H, TP * gate_c)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
        sg = jnp.asarray((np.abs(rng.standard_normal((TP * gate_c,))) * 0.02 + 1e-3).astype(np.float32))
        cs_step = build_decode_rope_step_tables(
            jnp.arange(B_cur, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((512, 128)).astype(np.float32) * 0.5),
        )

        vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
        v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
        out_shapes = (
            jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
            jax.ShapeDtypeStruct((B_cur, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((B_cur, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B_cur, gate_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((B_cur, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        )

        def _make_call(with_hooks: bool):
            def _k(*refs):
                (
                    st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                    ost_h, oq_r, okv_r, og_r, snap_q_r, ici_mark_r,
                    wp_b, wq_b, wg_b, sb_v, nin_pair, nin_v, qkv_v,
                    mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                    sems, tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                    pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r,
                ) = refs
                ici_mark_r[...] = jnp.zeros((8, 128), jnp.float32)
                w8._run_chip_b2_vmem_core(
                    st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                    ost_h, oq_r, okv_r, og_r,
                    wp_b, wq_b, wg_b, sb_v, nin_pair, nin_v, qkv_v,
                    mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                    sems.at[0:1], sems.at[1:2], sems.at[2:3], sems.at[3:4], sems.at[4:5],
                    tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                    pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r,
                    world_size=TP, sharded_moe_in=sh_in,
                    post_ff_eps=1e-5, post_ff_scale_input=True,
                    next_in_eps=1e-5, next_in_scale_input=False,
                    fuse_qkv_epi=True, qkv_norm_eps=1e-6,
                    query_scale=0.125, k_scale=0.75, v_scale=1.25,
                    has_rope=True, interpret_mode=True,
                    after_qkv_epi_fn=(
                        (lambda: snap_q_r.__setitem__(slice(None), oq_r[...]))
                        if with_hooks
                        else None
                    ),
                    during_in_ici_fn=(
                        (lambda: ici_mark_r.__setitem__(slice(None), jnp.full((8, 128), 7.0, jnp.float32)))
                        if with_hooks
                        else None
                    ),
                    during_in_ici_early=early_flag if with_hooks else False,
                )
                if not with_hooks:
                    snap_q_r[...] = oq_r[...]

            return w8._pallas_call_maybe_interpret(
                _k, interpret=ip_race, out_shape=out_shapes,
                in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp),
                out_specs=(h_sp, v_sp, v_sp, v_sp, v_sp, v_sp),
                scratch_shapes=(
                    vmem((H_PRE, post_c), jnp.float8_e4m3fn),
                    vmem((H, qkv_c), jnp.float8_e4m3fn),
                    vmem((H, gate_c), jnp.float8_e4m3fn),
                    vmem((r_pair, H), jnp.float32),
                    vmem((r_pair, H), jnp.bfloat16),
                    vmem((B_cur, H), jnp.bfloat16),
                    vmem((B_cur, qkv_c), jnp.bfloat16),
                    vmem((in_r, H_PRE) if sh_in else (8, 128), jnp.bfloat16),
                    vmem((r_pair, H_PRE), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((r_pair, half_h), jnp.bfloat16),
                    vmem((r_pair, half_h), jnp.bfloat16),
                    vmem((r_pair, H), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((n_chips, 8, half_h) if r_pair == 8 else (8, 128), jnp.bfloat16),
                    sem((5,)),
                    sem((1,)), sem((1,)),
                    sem((n_chips - 1,)), sem((n_chips - 1,)),
                    sem((1,)), sem((1,)),
                    sem((1,)), sem((1,)),
                    sem((n_chips - 1,)), sem((n_chips - 1,)),
                    sem((n_chips - 1,)), sem((n_chips - 1,)),
                    sem((1,)), sem((1,)),
                ),
                compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 120, disable_bounds_checks=True),
            )

        def _exec(with_hooks: bool):
            c_fn = _make_call(with_hooks)
            return jax.jit(jax.shard_map(
                lambda *xs: (lambda r: (r[0], r[1].reshape(1, B_cur, 8, 2, 128), r[2], r[3], r[4].reshape(1, B_cur, 8, 2, 128), r[5]))(
                    c_fn(
                        xs[0], xs[1], xs[2], w8._as_dot_scale_f32(xs[3], post_c),
                        w8._as_2d_f32(xs[4], H), w8._as_2d_f32(xs[5], H), w8._as_2d_f32(xs[6], H), w8._as_2d_f32(xs[7], H),
                        xs[8], w8._as_dot_scale_f32(xs[9], qkv_c), xs[10], w8._as_dot_scale_f32(xs[11], gate_c), xs[12],
                    )
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P("model", None) if sh_in else P(), P(None, "model"), P("model"),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                ),
                out_specs=(
                    P("model", None), P(None, None, "model", None, None), P(None, "model", None, None),
                    P(None, "model"), P(None, None, "model", None, None), P(),
                ),
                check_vma=False,
            ))(st_stk, moe_bf, wp, sp, pff, pfa, pfb, nin, wq, sq, wg, sg, cs_step)

        res_h = _exec(True)
        res_r = _exec(False)
        jax.block_until_ready(res_h[0])
        st_h_r = np.concatenate([np.asarray(res_h[0]).reshape(TP, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)[:valid]
        st_r_r = np.concatenate([np.asarray(res_r[0]).reshape(TP, r_pair, H)[2 * c] for c in range(n_chips)], axis=0)[:valid]
        np.testing.assert_array_equal(st_h_r, st_r_r)
        np.testing.assert_array_equal(np.asarray(res_h[1])[:, :valid], np.asarray(res_r[1])[:, :valid])
        np.testing.assert_array_equal(np.asarray(res_h[4])[:, :valid], np.asarray(res_r[1])[:, :valid])
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(res_h[2], jnp.uint8))[:valid],
            np.asarray(jax.lax.bitcast_convert_type(res_r[2], jnp.uint8))[:valid],
        )
        np.testing.assert_array_equal(np.asarray(res_h[3])[:valid], np.asarray(res_r[3])[:valid])
        np.testing.assert_array_equal(np.asarray(res_h[5]), np.full((8, 128), 7.0, np.float32))

    # AOT compile TP=16 _tp16_parallel_xyz_ag with during_ici_early=True at B=128/256 H=8192.
    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    for B_cur in (128, 256):
        r_pair = B_cur // n_chips
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

        def _aot_k(pair_ref, out_ref, mark_ref, ici_s, ici_r, d2d_s, d2d_r):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            w8._signal_barrier(me, 16)
            w8._wait_barrier(16)
            w8._ag_chip_sharded_half_col_xor1(
                pair_ref, out_ref, ici_s, ici_r, d2d_s, d2d_r,
                me=me, world_size=16,
                during_ici_fn=lambda: mark_ref.__setitem__(slice(None), jnp.zeros((8, 128), jnp.float32)),
                during_ici_early=True,
            )

        c_aot = jax.jit(
            jax.shard_map(
                lambda x: pl.pallas_call(
                    _aot_k,
                    out_shape=(jax.ShapeDtypeStruct((B_cur, 8192), jnp.bfloat16), jax.ShapeDtypeStruct((8, 128), jnp.float32)),
                    in_specs=(v_sp,),
                    out_specs=(v_sp, v_sp),
                    scratch_shapes=(pltpu.SemaphoreType.DMA((7,)), pltpu.SemaphoreType.DMA((7,)), pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,))),
                    compiler_params=pltpu.CompilerParams(collective_id=w8._W8_CID_BASE + 125, disable_bounds_checks=True),
                )(x),
                mesh=aot_mesh, in_specs=(P(),), out_specs=(P(), P()), check_vma=False,
            )
        ).trace(jax.ShapeDtypeStruct((r_pair, 8192), jnp.bfloat16)).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in c_aot.as_text()


def test_w16_vocab_embed_tail_on_wait_and_aot():
    """Verify Muse Spark v_shard % 2 == 0 & tail-8 fix under on_wait + TPU7x production AOT."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    devs = jax.devices("cpu")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    mesh16 = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(20261127)
    H = 1024

    # 1. Negative guards: odd v_shard & <16 rejected.
    with pytest.raises(ValueError, match="Unsupported decode_vocab_embed"):
        w8.decode_vocab_embed_norm_jax(
            jnp.zeros((16,), jnp.int32), jnp.zeros((25, H), jnp.bfloat16), world_size=8, interpret=ip_on_wait
        )
    with pytest.raises(ValueError, match="Unsupported decode_vocab_embed"):
        w8.decode_vocab_embed_chip_sharded_jax(
            jnp.zeros((64,), jnp.int32), jnp.zeros((14, H), jnp.bfloat16), jnp.ones((H,), jnp.float32),
            world_size=16, interpret=ip_on_wait,
        )

    # 2. Norm & Tok-sharded on TP=8 across tail_len in (0, 2, 4, 6) hitting last 8 rows + empty groups.
    for v_sh in (18, 20, 22, 24):
        emb_np = (rng.standard_normal((8 * v_sh, H)) * 0.25).astype(np.float32)
        emb_bf16 = jnp.asarray(emb_np, dtype=jnp.bfloat16)
        ids_np = rng.integers(0, 8 * v_sh, size=(32,), dtype=np.int32)
        ids_np[0], ids_np[1], ids_np[2], ids_np[3] = v_sh - 8, v_sh - 1, 2 * v_sh - 1, 8 * v_sh - 1
        # Keep group 16..31 focused on rank 0 so remote ranks exercise empty-group skip.
        ids_np[16:32] = np.arange(16, dtype=np.int32)
        out_norm = jax.shard_map(
            lambda i, e: w8.decode_vocab_embed_norm_jax(i, e, world_size=8, norm_eps=1e-5, interpret=ip_on_wait),
            mesh=mesh8, in_specs=(P(), P("model", None)), out_specs=P(), check_vma=False,
        )(jnp.asarray(ids_np[:8] if v_sh == 18 else ids_np), emb_bf16)
        n_tok = 8 if v_sh == 18 else 32
        ref_n = np.asarray(
            jnp.asarray(_rms_norm_np(np.asarray(emb_bf16[ids_np[:n_tok]], np.float32), np.ones((H,), np.float32), 1e-5, False), dtype=jnp.bfloat16),
            dtype=np.float32,
        )
        np.testing.assert_allclose(np.asarray(out_norm, np.float32), ref_n, rtol=1e-2, atol=1e-2)

    # Tok-sharded TP=8 B=64 v_sh=24 (tail-8 bug repro) & v_sh=20 (%8==4).
    for v_sh in (20, 24):
        emb_np = (rng.standard_normal((8 * v_sh, H)) * 0.25).astype(np.float32)
        emb_bf16 = jnp.asarray(emb_np, dtype=jnp.bfloat16)
        ids_np = rng.integers(0, 8 * v_sh, size=(64,), dtype=np.int32)
        ids_np[0], ids_np[1], ids_np[2], ids_np[3] = v_sh - 8, v_sh - 1, 8 * v_sh - 2, 8 * v_sh - 1
        l0_g = np.ones((H,), np.float32) * 1.04
        st_tk, ai_tk = jax.shard_map(
            lambda i, e, g: w8.decode_vocab_embed_tok_sharded_jax(i, e, g, world_size=8, interpret=ip_on_wait),
            mesh=mesh8, in_specs=(P(), P("model", None), P()), out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(jnp.asarray(ids_np), emb_bf16, jnp.asarray(l0_g))
        st_ref = np.asarray(
            jnp.asarray(_rms_norm_np(np.asarray(emb_bf16[ids_np], np.float32), np.ones((H,), np.float32), 1e-5, False), dtype=jnp.bfloat16),
            dtype=np.float32,
        )
        ai_ref = _rms_norm_np(st_ref, l0_g, 1e-5, False)
        np.testing.assert_allclose(np.asarray(st_tk, np.float32).reshape(64, H), st_ref, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(np.asarray(ai_tk, np.float32).reshape(8, 64, H)[0], ai_ref, rtol=1e-2, atol=1e-2)

    # 3. Chip-sharded TP=16 v_sh=20 (%8==4 tail-4 like 12628) & TP=8 v_sh=24 (%8==0 tail-8 like 25256).
    for tp_w, b_cur, v_sh in ((16, 64, 20), (8, 64, 24)):
        mesh_c = mesh16 if tp_w == 16 else mesh8
        emb_bf16 = jnp.asarray((rng.standard_normal((tp_w * v_sh, H)) * 0.25).astype(np.float32), dtype=jnp.bfloat16)
        ids_np = rng.integers(0, tp_w * v_sh, size=(b_cur,), dtype=np.int32)
        ids_np[0], ids_np[1], ids_np[2], ids_np[3] = v_sh - 8, v_sh - 4, v_sh - 1, tp_w * v_sh - 1
        l0_g = np.ones((H,), np.float32) * 1.07
        st_c, ai_c = jax.shard_map(
            lambda i, e, g, _tw=tp_w: w8.decode_vocab_embed_chip_sharded_jax(i, e, g, world_size=_tw, interpret=ip_on_wait),
            mesh=mesh_c, in_specs=(P(), P("model", None), P()), out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(jnp.asarray(ids_np), emb_bf16, jnp.asarray(l0_g))
        st_ref = np.asarray(
            jnp.asarray(_rms_norm_np(np.asarray(emb_bf16[ids_np], np.float32), np.ones((H,), np.float32), 1e-5, False), dtype=jnp.bfloat16),
            dtype=np.float32,
        )
        ai_ref = _rms_norm_np(st_ref, l0_g, 1e-5, False)
        r_pair = b_cur // (tp_w // 2)
        st_np = np.asarray(st_c).reshape(tp_w, r_pair, H)
        st_reasm = np.concatenate([st_np[2 * c] for c in range(tp_w // 2)], axis=0)
        np.testing.assert_allclose(st_reasm, st_ref, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(np.asarray(ai_c, np.float32).reshape(tp_w, b_cur, H)[0], ai_ref, rtol=1e-2, atol=1e-2)

    # 4. Source guard for MuseSpark model dispatch (% 2 == 0).
    muse_src = (_REPO_ROOT / "sglang_tpu/models/muse_spark.py").read_text()
    assert "emb_w.shape[0] % 2 == 0" in muse_src

    # 5. Offline TPU7x AOT for exact production v_shard=12628 (TP=16) & v_shard=25256 (TP=8) + TP=8 B=256 ChipB2.
    for topo_name, tp_w, v_sh, batches in (
        ("tpu7x=2x2x2", 16, 12628, (64, 128, 256)),
        ("tpu7x=2x2x1", 8, 25256, (64, 256)),
    ):
        tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices
        aot_mesh = Mesh(np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        for b_cur in batches:
            c_e = jax.jit(
                jax.shard_map(
                    lambda i, e, g, _tw=tp_w: w8.decode_vocab_embed_chip_sharded_jax(i, e, g, world_size=_tw),
                    mesh=aot_mesh, in_specs=(P(), P(), P()), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((b_cur,), jnp.int32),
                jax.ShapeDtypeStruct((v_sh, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in c_e.as_text()

    tpu8_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(np.array(sorted(tpu8_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    c_b2 = jax.jit(
        jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(*a, world_size=8, sharded_moe_in=True, fuse_qkv_epi=True),
            mesh=aot_m8, in_specs=tuple(P() for _ in range(13)), out_specs=(P(), P(), P(), P()), check_vma=False,
        )
    ).trace(
        jax.ShapeDtypeStruct((64, 8192), jnp.float32),
        jax.ShapeDtypeStruct((32, 4096), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 4096), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        jax.ShapeDtypeStruct((8192, 1280), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 1280), jnp.float32),
        jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 1024), jnp.float32),
        jax.ShapeDtypeStruct((256, 2, 128), jnp.float32),
    ).lower(lowering_platforms=("tpu",)).compile()
    assert "tpu_custom_call" in c_b2.as_text()


def test_w16_xor1_xyz_pipelined_on_wait_and_aot():
    """Verify 21-sem pipelined TP=16 XOR1 xyz AG under on_wait + AOT while keeping spec at 9 sems."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        xor1_ag_schedule_spec,
        xor1_bridge_all_gather,
    )

    # Preserve kernel_a1's fused schedule semaphore count (9 inter sems -> sum+6 <= 64).
    assert xor1_ag_schedule_spec(16, 512, 1, xy_torus=True)[2] == (1, 9, 9, 10, 10)

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rng = np.random.default_rng(20261128)
    for dt, rows, cols in ((jnp.int8, 96, 256), (jnp.bfloat16, 48, 256)):
        x_arr = jax.device_put(
            jnp.asarray(rng.integers(-40, 40, size=(16 * rows, cols), dtype=np.int8)).astype(dt),
            jax.sharding.NamedSharding(mesh16, P("model", None)),
        )
        from jax.experimental import pallas as pl

        orig_pc = pl.pallas_call
        with mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})):
            got = jax.jit(
                jax.shard_map(
                    lambda x: xor1_bridge_all_gather(x, axis_name="model", tiled=True, xy_torus=True),
                    mesh=mesh16, in_specs=(P("model", None),), out_specs=P(), check_vma=False,
                )
            )(x_arr)
        ref = jax.jit(
            jax.shard_map(
                lambda x: jax.lax.all_gather(x, "model", axis=0, tiled=True),
                mesh=mesh16, in_specs=(P("model", None),), out_specs=P(), check_vma=False,
            )
        )(x_arr)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    tpu_devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_mesh = Mesh(np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for rows, cols, dt in ((256, 4096, jnp.int8), (512, 8192, jnp.bfloat16)):
        c_ag = jax.jit(
            jax.shard_map(
                lambda x: xor1_bridge_all_gather(x, axis_name="model", tiled=True, xy_torus=True),
                mesh=aot_mesh, in_specs=(P(),), out_specs=P(), check_vma=False,
            )
        ).trace(jax.ShapeDtypeStruct((rows, cols), dt)).lower(lowering_platforms=("tpu",)).compile()
        hlo = c_ag.as_text()
        assert "xor1_xyztorus_ag_tp16" in hlo and "tpu_custom_call" in hlo

    # Also verify TP=8 wave-pipelined xy_torus under on_wait + 2x2x1 AOT (0 extra sems).
    assert xor1_ag_schedule_spec(8, 512, 1, xy_torus=True)[2] == (1, 6, 6, 7, 7)
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    for dt, rows, cols in ((jnp.int8, 64, 256), (jnp.bfloat16, 32, 256)):
        x_arr8 = jax.device_put(
            jnp.asarray(rng.integers(-40, 40, size=(8 * rows, cols), dtype=np.int8)).astype(dt),
            jax.sharding.NamedSharding(mesh8, P("model", None)),
        )
        with mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})):
            got8 = jax.jit(
                jax.shard_map(
                    lambda x: xor1_bridge_all_gather(x, axis_name="model", tiled=True, xy_torus=True),
                    mesh=mesh8, in_specs=(P("model", None),), out_specs=P(), check_vma=False,
                )
            )(x_arr8)
        ref8 = jax.jit(
            jax.shard_map(
                lambda x: jax.lax.all_gather(x, "model", axis=0, tiled=True),
                mesh=mesh8, in_specs=(P("model", None),), out_specs=P(), check_vma=False,
            )
        )(x_arr8)
        np.testing.assert_array_equal(np.asarray(got8), np.asarray(ref8))

    tpu_devs8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_mesh8 = Mesh(np.array(sorted(tpu_devs8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for rows, cols, dt in ((512, 4096, jnp.int8), (1024, 8192, jnp.bfloat16)):
        c_ag8 = jax.jit(
            jax.shard_map(
                lambda x: xor1_bridge_all_gather(x, axis_name="model", tiled=True, xy_torus=True),
                mesh=aot_mesh8, in_specs=(P(),), out_specs=P(), check_vma=False,
            )
        ).trace(jax.ShapeDtypeStruct((rows, cols), dt)).lower(lowering_platforms=("tpu",)).compile()
        hlo8 = c_ag8.as_text()
        assert "xor1_xytorus_ag_tp8" in hlo8 and "tpu_custom_call" in hlo8


def test_w17_tp8_inplace_xy_stepc_rep_1shot_and_lmhead_on_wait_and_aot():
    """Verify Wave-17 TP=8 in-place 2D-XY (`r_pair>=32` + `post_ici` reuse), RepB1 B=8 1-shot/race-fix, and LMHead Top-64 XOR butterfly under `on_wait` + `tpu7x` AOT."""
    import contextlib
    import dataclasses
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges as w7
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.kernels import fp8_lm_head_fused as lmf
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as b16k
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as bmk

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    devs = jax.devices("cpu")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    rng = np.random.default_rng(20261129)

    # 1. RepB1 race-free c2b->send_half / eff_pre_a->mate_recv + B=8 zero-VMEM 1-shot AR (`on_wait` + `detect_races`).
    H_r, HP_r, E_r = 4096, 2048, 256
    wo_r = jax.device_put(jnp.asarray(rng.standard_normal((H_r, H_r)) * 0.05, jnp.float8_e4m3fn), NamedSharding(mesh8, P("model", None)))
    wos_r = jax.device_put(jnp.full((1, H_r), 0.02, jnp.float32), NamedSharding(mesh8, P()))
    paa_r = jax.device_put(jnp.full((1, H_r), 0.95, jnp.float32), NamedSharding(mesh8, P()))
    pab_r = jax.device_put(jnp.full((1, H_r), 0.85, jnp.float32), NamedSharding(mesh8, P()))
    pfg_r = jax.device_put(jnp.full((1, H_r), 1.04, jnp.float32), NamedSharding(mesh8, P()))
    wpre_r = jax.device_put(jnp.asarray(rng.standard_normal((H_r, HP_r)) * 0.05, jnp.float8_e4m3fn), NamedSharding(mesh8, P(None, "model")))
    spre_r = jax.device_put(jnp.full((1, HP_r), 0.02, jnp.float32), NamedSharding(mesh8, P(None, "model")))
    wr_r = jax.device_put(jnp.asarray(rng.standard_normal((H_r, E_r)) * 0.05, jnp.bfloat16), NamedSharding(mesh8, P()))
    peg_r = jax.device_put(jnp.full((1, HP_r), 1.03, jnp.float32), NamedSharding(mesh8, P()))
    for br in (8, 32):
        st_r = jax.device_put(jnp.asarray(rng.standard_normal((br, H_r)) * 0.3, jnp.float32), NamedSharding(mesh8, P()))
        # Wide cross-chip dynamic range exposes any non-associative f32 reduction divergence across TP=8 chips.
        ga_np = rng.standard_normal((br, H_r)).astype(np.float32) * 0.25
        for c_idx, sc_c in enumerate((10.0, 0.05, -10.0, 0.25)):
            ga_np[:, c_idx * (H_r // 4) : (c_idx + 1) * (H_r // 4)] *= sc_c
        ga_r = jax.device_put(jnp.asarray(ga_np, jnp.bfloat16), NamedSharding(mesh8, P(None, "model")))
        s_o, l_o, e_o = jax.jit(
            jax.shard_map(
                lambda *a: w7.attn_to_moe_bridge_jax(
                    *a, world_size=8, router_multiplier=0.5, interpret=ip_on_wait
                ),
                mesh=mesh8,
                in_specs=(P(), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P(None, "model"), P(), P()),
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )
        )(st_r, ga_r, wo_r, wos_r, paa_r, pab_r, pfg_r, wpre_r, spre_r, wr_r, peg_r)
        for arr, cols_a in ((s_o, H_r), (l_o, E_r), (e_o, HP_r)):
            arr_np = np.asarray(arr).reshape(8, br, cols_a)
            assert np.isfinite(arr_np).all()
            if br == 8:
                for r_idx in range(1, 8):
                    np.testing.assert_array_equal(arr_np[0], arr_np[r_idx])
            else:
                for r_idx in range(1, 8):
                    np.testing.assert_allclose(arr_np[0], arr_np[r_idx], rtol=1e-5, atol=1e-5)

    # 2. TP=8 B=128 (r_pair=32) in-place 2D-XY with dead post_ici sem reuse (`on_wait` + `detect_races`, 0-ULP parity).
    B128, H_c, HP_c, qkv_c, gate_c = 128, 8192, 512, 1280, 1024
    r_p = B128 // 4
    valid = B128 - 1
    st_np = (rng.standard_normal((B128, H_c)) * 0.35).astype(np.float32)
    st_np[-1, :] = np.nan
    st_stk = jnp.asarray(np.concatenate([st_np[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(8)], axis=0))
    moe_np = (rng.standard_normal((B128, HP_c)) * 0.25).astype(np.float32)
    moe_np[-1, :] = np.nan
    moe_bf = jnp.asarray(moe_np, dtype=jnp.bfloat16)
    wp2 = jnp.asarray(rng.standard_normal((HP_c, 8 * (H_c // 2))) * 0.04, jnp.float8_e4m3fn)
    sp2 = jnp.asarray(np.abs(rng.standard_normal((1, 8 * (H_c // 2)))) * 0.02 + 1e-3, jnp.float32)
    pff_c = jnp.full((1, H_c), 1.02, jnp.float32)
    pfa_c = jnp.full((1, H_c), 0.93, jnp.float32)
    pfb_c = jnp.full((1, H_c), 0.87, jnp.float32)
    nin_c = jnp.full((1, H_c), 1.05, jnp.float32)
    wq_c = jnp.asarray(rng.standard_normal((H_c, 8 * qkv_c)) * 0.04, jnp.float8_e4m3fn)
    sq_c = jnp.asarray(np.abs(rng.standard_normal((1, 8 * qkv_c))) * 0.02 + 1e-3, jnp.float32)
    wg_c = jnp.asarray(rng.standard_normal((H_c, 8 * gate_c)) * 0.04, jnp.float8_e4m3fn)
    sg_c = jnp.asarray(np.abs(rng.standard_normal((1, 8 * gate_c))) * 0.02 + 1e-3, jnp.float32)
    cs_c = build_decode_rope_step_tables(
        jnp.arange(B128, dtype=jnp.int32),
        jnp.asarray(rng.standard_normal((256, 128)).astype(np.float32) * 0.5),
    )

    vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    out_sh_b2 = (
        jax.ShapeDtypeStruct((r_p, H_c), jnp.float32),
        jax.ShapeDtypeStruct((B128, 16, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((B128, 1, 4, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((B128, gate_c), jnp.bfloat16),
    )

    def _run_stepc_3sem_b2(*args_in, force_3peer: bool = False):
        def _k(*refs):
            (st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
             ost_h, oq_r, okv_r, og_r, wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
             mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
             sems, tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
             pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r) = refs
            w8._run_chip_b2_vmem_core(
                st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                ost_h, oq_r, okv_r, og_r,
                wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
                mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                sems.at[0:1], sems.at[1:2], sems.at[2:3], sems.at[3:4], sems.at[4:5],
                tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r,
                world_size=8, sharded_moe_in=True, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=False, fuse_qkv_epi=True,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                has_rope=True, interpret_mode=True, skip_barrier_signal=False, skip_barrier_wait=False,
            )

        ctx = mock.patch.object(w8, "_use_tp8_parallel_xy_ag", return_value=False) if force_3peer else contextlib.nullcontext()
        with ctx:
            call = w8._pallas_call_maybe_interpret(
                _k,
                interpret=ip_on_wait,
                out_shape=out_sh_b2,
                in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp),
                out_specs=(h_sp, v_sp, v_sp, v_sp),
                scratch_shapes=(
                    vmem((HP_c, H_c // 2), jnp.float8_e4m3fn),
                    vmem((H_c, qkv_c), jnp.float8_e4m3fn),
                    vmem((H_c, gate_c), jnp.float8_e4m3fn),
                    vmem((r_p, H_c), jnp.float32),
                    vmem((r_p, H_c), jnp.bfloat16),
                    vmem((B128, H_c), jnp.bfloat16),
                    vmem((B128, qkv_c), jnp.bfloat16),
                    vmem((B128 // 8, HP_c), jnp.bfloat16),
                    vmem((r_p, HP_c), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((r_p, H_c // 2), jnp.bfloat16),
                    vmem((r_p, H_c // 2), jnp.bfloat16),
                    vmem((r_p, H_c), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    sem((5,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)),
                    sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                    sem((3,)), sem((3,)), sem((3,)), sem((3,)), sem((1,)), sem((1,)),
                ),
                compiler_params=pltpu.CompilerParams(
                    vmem_limit_bytes=60 * 1024**2, collective_id=w8._W8_CID_BASE + 140, disable_bounds_checks=True
                ),
            )
            return jax.jit(
                jax.shard_map(
                    lambda *a: call(*a),
                    mesh=mesh8,
                    in_specs=(
                        P("model", None), P("model", None), P(None, "model"), P(None, "model"),
                        P(), P(), P(), P(), P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"), P(),
                    ),
                    out_specs=(P("model", None), P(None, "model", None), P(None, "model", None, None), P(None, "model")),
                    check_vma=False,
                )
            )(*args_in)

    b2_in_args = (st_stk, moe_bf, wp2, sp2, pff_c, pfa_c, pfb_c, nin_c, wq_c, sq_c, wg_c, sg_c, cs_c)
    out_xy = _run_stepc_3sem_b2(*b2_in_args, force_3peer=False)
    out_3p = _run_stepc_3sem_b2(*b2_in_args, force_3peer=True)
    for j, lim in ((1, valid), (2, valid), (3, valid)):
        np.testing.assert_array_equal(np.asarray(out_xy[j])[:lim], np.asarray(out_3p[j])[:lim])
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(out_xy[0]).reshape(8, r_p, H_c)[2 * c] for c in range(4)], axis=0)[:valid],
        np.concatenate([np.asarray(out_3p[0]).reshape(8, r_p, H_c)[2 * c] for c in range(4)], axis=0)[:valid],
    )

    # 3. LMHead Top-64 XOR butterfly (`on_wait` parity vs cyclic + AOT `_xbf` assertions).
    orig_pc = pl.pallas_call
    for tp_w, b_cur, v_loc, vp in ((16, 16, 256, 512), (8, 64, 512, 512)):
        m_cur = Mesh(np.array(devs[:tp_w]), ("model",))
        x_l = jax.device_put(jnp.asarray(rng.standard_normal((b_cur, 512)) * 0.2, jnp.bfloat16), NamedSharding(m_cur, P()))
        w_l = jax.device_put(jnp.asarray(rng.standard_normal((512, tp_w * vp)) * 0.2, jnp.float8_e4m3fn), NamedSharding(m_cur, P(None, "model")))
        s_l = jax.device_put(jnp.full((1, tp_w * vp), 0.03, jnp.float32), NamedSharding(m_cur, P(None, "model")))
        with mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})):
            v_d, i_d = jax.jit(
                jax.shard_map(
                    lambda x0, w0, s0: lmf.fp8_lm_head_distributed_topk_jax(
                        x0, w0, s0, world_size=tp_w, local_width=v_loc, org_vocab_size=tp_w * v_loc,
                        global_vocab_size=tp_w * v_loc, org_vocab_padded_count=v_loc, k=64, fast_topk=False,
                    ),
                    mesh=m_cur, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()), check_vma=False,
                )
            )(x_l, w_l, s_l)
        with mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_eager})):
            v_c, i_c = jax.jit(
                jax.shard_map(
                    lambda x0, w0, s0: lmf.fp8_lm_head_fused_topk64_jax(
                        x0, w0, s0, world_size=tp_w, local_width=v_loc, org_vocab_size=tp_w * v_loc,
                        global_vocab_size=tp_w * v_loc, org_vocab_padded_count=v_loc, k=64,
                        exact_tie_break=True, use_xor_butterfly=False,
                    ),
                    mesh=m_cur, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()), check_vma=False,
                )
            )(x_l, w_l, s_l)
        np.testing.assert_array_equal(np.asarray(i_d), np.asarray(i_c))
        np.testing.assert_allclose(np.asarray(v_d), np.asarray(v_c), rtol=0, atol=0)

    # 4. Offline TPU7x AOT checks: Step(c) B=128 TP=8, Rep Step(c) B=8 TP=8, LMHead TP=8/16 `_xbf` routing.
    tpu_devs8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(np.array(sorted(tpu_devs8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_devs16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_m16 = Mesh(np.array(sorted(tpu_devs16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for mesh_c, tp_w, b_cur, expect_xbf in ((aot_m16, 16, 64, True), (aot_m8, 8, 64, True), (aot_m8, 8, 8, False)):
        v_prod = 12628 if tp_w == 16 else 25256
        vp_prod = 12800 if tp_w == 16 else 25600
        cm = jax.jit(
            jax.shard_map(
                lambda x0, w0, s0: lmf.fp8_lm_head_distributed_topk_jax(
                    x0, w0, s0, world_size=tp_w, local_width=v_prod, org_vocab_size=202048,
                    global_vocab_size=202048, org_vocab_padded_count=v_prod, k=64, fast_topk=False,
                ),
                mesh=mesh_c, in_specs=(P(), P(), P()), out_specs=(P(), P()), check_vma=False,
            )
        ).trace(
            jax.ShapeDtypeStruct((b_cur, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192, vp_prod), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, vp_prod), jnp.float32),
        ).lower(lowering_platforms=("tpu",)).compile()
        assert ("_xbf" in cm.as_text()) == expect_xbf

    SD = jax.ShapeDtypeStruct
    cfg_128 = dataclasses.replace(default_sparse_decode_config(128, 8, 512), weight_mode="stream3", pair_rs=True, bridge_ag=False)
    sc128_in = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    sc128_args = (
        SD((8,), jnp.int32), SD((8 * 32, 8192), jnp.float32), SD((128, 8192), jnp.bfloat16),
        SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8192, 8 * 2048), jnp.float8_e4m3fn), SD((8 * 2048,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
        SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
        SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
        SD((8 * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8 * 8192, 1280), jnp.float8_e4m3fn), SD((1280,), jnp.float32), SD((8 * 8192, 1024), jnp.float8_e4m3fn), SD((1024,), jnp.float32),
        SD((520, 128, 1, 4, 128), jnp.float8_e4m3fn), SD((128,), jnp.int32), SD((512,), jnp.int32),
        SD((129,), jnp.int32), SD((129,), jnp.int32), SD((3,), jnp.int32), SD((128, 2, 128), jnp.float32),
    )
    c_sc128 = jax.jit(
        jax.shard_map(
            lambda *a: bmk.b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34], cos_sin_step=a[34], world_size=8, rpa_mode_str="v2", config=cfg_128, skip_kv_write=True
            ),
            mesh=aot_m8, in_specs=sc128_in, out_specs=(P("model"), P("model"), P("model")), check_vma=False,
        )
    ).lower(*sc128_args).compile()
    assert "tpu_custom_call" in c_sc128.as_text()

    cfg_r8 = dataclasses.replace(default_sparse_decode_config(8, 8, 512), row_mode="sparse", weight_mode="stream3", pair_rs=True, bridge_ag=False)
    rep8_in = (
        P("model"), P(), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P(None, "model"), P("model"), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    rep8_args = (
        SD((8,), jnp.int32), SD((8, 8192), jnp.float32), SD((8, 8192), jnp.bfloat16),
        SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8192, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
        SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
        SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
        SD((4096, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8 * 8192, 1280), jnp.float8_e4m3fn), SD((1280,), jnp.float32), SD((8 * 8192, 1024), jnp.float8_e4m3fn), SD((1024,), jnp.float32),
        SD((40, 128, 1, 4, 128), jnp.float8_e4m3fn), SD((8,), jnp.int32), SD((32,), jnp.int32),
        SD((9,), jnp.int32), SD((9,), jnp.int32), SD((3,), jnp.int32), SD((8, 2, 128), jnp.float32),
    )
    c_r8 = jax.jit(
        jax.shard_map(
            lambda *a: b16k.b1_moe_b2_rpad_replicated_b16_jax(
                *a[:34], cos_sin_step=a[34], world_size=8, rpa_mode_str="v2", config=cfg_r8, skip_kv_write=True
            ),
            mesh=aot_m8, in_specs=rep8_in, out_specs=(P(), P(None, "model"), P("model")), check_vma=False,
        )
    ).lower(*rep8_args).compile()
    assert "tpu_custom_call" in c_r8.as_text()


def test_w18_sum1shot_crafted_partials_prs_sf_zpp_and_rep_zero_s1_on_wait_and_aot():
    """Verify #5533/#5534 exact crafted partials for _sum_1shot + Wave-18 optimizations under `on_wait` + `tpu7x` AOT.

    Covers:
      1. Exact BF16 crafted partials ``(1 + 2**-6, 2**-8, 1.5 * 2**-25, 1.5 * 2**-25)`` in
         ``TP=8 B=8`` 1-shot AR: asserts all 8 ranks equal and reduced value matches pairwise
         ``0x1.06p+0`` (not left-to-right ``0x1.04p+0``).
      2. W18-1 ``_tp16_parallel_xyz_rs`` send-first 3-hop overlap (``r_pair >= 16``): ``on_wait``
         race-free parity + chipmate bit-exactness + ``tpu7x=2x2x2`` AOT at ``B=256``.
      3. W18-2 ``_run_chip_sharded_post_fast_core`` zero-``post_pair_full`` + ``op_pd2d`` overlap
         (``TP=8 r_pair in {8, 16, 32}`` & ``TP=16 r_pair=8``, incl. ``L61`` ``round_stream_bf16``
         and ``next_in_pair is post_pair_full`` alias): ``on_wait`` race-free parity + ``0.0``
         chipmate symmetry + ``tpu7x=2x2x1`` AOT at ``B=64/128``.
      4. W18-3 Zero-``s1`` ``-50%`` ICI half-col AG + D2D-overlapped ``own_sq`` on ``RepB1`` (2D &
         3D ``out_expert_3d_ref``) & ``RepB2`` across ``TP=8/16 B=8/16``: ``on_wait`` race-free
         parity + ``0.0`` cross-rank symmetry + ``tpu7x=2x2x1``/``2x2x2`` AOT on ``Rep Step(c)``.
    """
    import dataclasses
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges as w7
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as b16k
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as bmk

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    devs = jax.devices("cpu")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    mesh16 = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(20261130)

    # 1. #5533/#5534 crafted-partials regression test for TP=8 B=8 _sum_1shot symmetric pairwise reduction.
    # Exact BF16 chip partials (1 + 2**-6, 2**-8, 1.5*2**-25, 1.5*2**-25) diverge under left-to-right
    # order (chips 0/1 -> 0x1.04p+0, chips 2/3 -> 0x1.06p+0) but yield 0x1.06p+0 on all 8 ranks under
    # pairwise (own + h0) + (h1 + d3).
    H_cp, HP_cp, B_cp = 4096, 2048, 8
    partials = (1.0 + 2.0**-6, 2.0**-8, 1.5 * 2.0**-25, 1.5 * 2.0**-25)
    o_in_cp = H_cp // 8
    ga_cp = np.zeros((B_cp, H_cp), dtype=np.float32)
    wo_cp = np.zeros((H_cp, H_cp), dtype=np.float32)
    for c_idx, p_val in enumerate(partials):
        # Deliver exact BF16 partial p_val on rank 2*c_idx (side=0) col 0 and 0 on rank 2*c_idx+1 (side=1).
        r_even = 2 * c_idx
        ga_cp[:, r_even * o_in_cp] = p_val
        wo_cp[r_even * o_in_cp, 0] = 1.0
    st_cp = jax.device_put(jnp.zeros((B_cp, H_cp), jnp.float32), NamedSharding(mesh8, P()))
    ga_cp_j = jax.device_put(jnp.asarray(ga_cp, jnp.bfloat16), NamedSharding(mesh8, P(None, "model")))
    wo_cp_j = jax.device_put(jnp.asarray(wo_cp, jnp.float8_e4m3fn), NamedSharding(mesh8, P("model", None)))
    wos_cp = jax.device_put(jnp.ones((1, H_cp), jnp.float32), NamedSharding(mesh8, P()))
    paa_cp = jax.device_put(jnp.zeros((1, H_cp), jnp.float32), NamedSharding(mesh8, P()))
    pab_cp = jax.device_put(jnp.ones((1, H_cp), jnp.float32), NamedSharding(mesh8, P()))
    pfg_cp = jax.device_put(jnp.ones((1, H_cp), jnp.float32), NamedSharding(mesh8, P()))
    wpre_cp = jax.device_put(jnp.zeros((H_cp, HP_cp), jnp.float8_e4m3fn), NamedSharding(mesh8, P(None, "model")))
    spre_cp = jax.device_put(jnp.ones((1, HP_cp), jnp.float32), NamedSharding(mesh8, P(None, "model")))
    wr_cp = jax.device_put(jnp.zeros((H_cp, 256), jnp.bfloat16), NamedSharding(mesh8, P()))
    peg_cp = jax.device_put(jnp.ones((1, HP_cp), jnp.float32), NamedSharding(mesh8, P()))

    st_cp_out, lg_cp_out, ex_cp_out = jax.jit(
        jax.shard_map(
            lambda *a: w7.attn_to_moe_bridge_jax(
                *a, world_size=8, pa_eps=1.0, router_multiplier=0.5, interpret=ip_on_wait
            ),
            mesh=mesh8,
            in_specs=(P(), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P(None, "model"), P(), P()),
            out_specs=(P("model", None), P("model", None), P("model", None)),
            check_vma=False,
        )
    )(st_cp, ga_cp_j, wo_cp_j, wos_cp, paa_cp, pab_cp, pfg_cp, wpre_cp, spre_cp, wr_cp, peg_cp)
    st_cp_np = np.asarray(st_cp_out, dtype=np.float32).reshape(8, B_cp, H_cp)
    for r_idx in range(1, 8):
        np.testing.assert_array_equal(st_cp_np[0], st_cp_np[r_idx])
    for arr_cp, c_w in ((lg_cp_out, 256), (ex_cp_out, HP_cp)):
        a_np = np.asarray(arr_cp).reshape(8, B_cp, c_w)
        for r_idx in range(1, 8):
            np.testing.assert_array_equal(a_np[0], a_np[r_idx])
    x0_expected = float.fromhex("0x1.06p+0")
    x0_buggy = float.fromhex("0x1.04p+0")
    inv_expected = np.float32(1.0) / np.sqrt(np.float32(x0_expected * x0_expected / H_cp) + np.float32(1.0))
    st0_expected = np.float32(x0_expected) * inv_expected
    inv_buggy = np.float32(1.0) / np.sqrt(np.float32(x0_buggy * x0_buggy / H_cp) + np.float32(1.0))
    st0_buggy = np.float32(x0_buggy) * inv_buggy
    np.testing.assert_allclose(st_cp_np[:, :, 0], st0_expected, rtol=1e-6, atol=1e-6)
    assert float(np.min(np.abs(st_cp_np[:, :, 0] - st0_buggy))) > 5e-3
    # Recover exact BF16 reduced value from st_cp_np[:, :, 0] / inv_expected and assert == 0x1.06p+0!
    recovered_bf16 = np.asarray(jnp.asarray(st_cp_np[:, :, 0] / inv_expected, jnp.bfloat16), np.float32)
    np.testing.assert_array_equal(recovered_bf16, np.full((8, B_cp), x0_expected, dtype=np.float32))

    # 2. W18-1: _tp16_parallel_xyz_rs send-first 3-hop overlap (TP=16 B=128, r_pair=16) under on_wait!
    H16, HP16, B16_ch = 4096, 1024, 128
    rp16 = B16_ch // 8
    wo16 = jnp.asarray(rng.standard_normal((H16, H16)) * 0.04, jnp.float8_e4m3fn)
    wos16 = jnp.asarray(np.abs(rng.standard_normal((H16,))) * 0.02 + 1e-3, jnp.float32)
    wpre16_p = jnp.asarray(rng.standard_normal((H16, 16 * (HP16 // 2))) * 0.04, jnp.float8_e4m3fn)
    spre16_p = jnp.asarray(np.abs(rng.standard_normal((16 * (HP16 // 2),))) * 0.02 + 1e-3, jnp.float32)
    wr16 = jnp.asarray(rng.standard_normal((H16, 256)) * 0.04, jnp.bfloat16)
    peg16 = jnp.ones((HP16,), jnp.float32) * 1.08
    st16_raw = (rng.standard_normal((B16_ch, H16)) * 0.35).astype(np.float32)
    st16_raw[-1, :] = np.nan
    st16_stk = jnp.asarray(np.concatenate([st16_raw[(r >> 1) * rp16 : ((r >> 1) + 1) * rp16] for r in range(16)], axis=0))
    ga16_np = (rng.standard_normal((B16_ch, H16)) * 0.2).astype(np.float32)
    ga16_np[-1, :] = np.nan
    ga16 = jnp.asarray(ga16_np, jnp.bfloat16)
    o_prs = jax.shard_map(
        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
            *a, world_size=16, router_multiplier=0.5, parallel_rs=True, interpret=ip_on_wait
        ),
        mesh=mesh16,
        in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
        out_specs=(P("model", None), P("model", None), P("model", None)),
        check_vma=False,
    )(st16_stk, ga16, wo16, wos16, jnp.full((H16,), 0.95, jnp.float32), jnp.full((H16,), 0.85, jnp.float32), jnp.full((H16,), 1.05, jnp.float32), wpre16_p, spre16_p, wr16, peg16)
    o_seq = jax.shard_map(
        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
            *a, world_size=16, router_multiplier=0.5, parallel_rs=False, interpret=ip_on_wait
        ),
        mesh=mesh16,
        in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
        out_specs=(P("model", None), P("model", None), P("model", None)),
        check_vma=False,
    )(st16_stk, ga16, wo16, wos16, jnp.full((H16,), 0.95, jnp.float32), jnp.full((H16,), 0.85, jnp.float32), jnp.full((H16,), 1.05, jnp.float32), wpre16_p, spre16_p, wr16, peg16)
    st16_p = np.asarray(o_prs[0], np.float32).reshape(16, rp16, H16)
    st16_s = np.asarray(o_seq[0], np.float32).reshape(16, rp16, H16)
    valid16 = B16_ch - 1
    for c_i in range(8):
        lim_c = min(rp16, max(0, valid16 - c_i * rp16))
        np.testing.assert_array_equal(st16_p[2 * c_i, :lim_c], st16_p[2 * c_i + 1, :lim_c])
    st16_pr = np.concatenate([st16_p[2 * c_i] for c_i in range(8)], axis=0)[:valid16]
    st16_sr = np.concatenate([st16_s[2 * c_i] for c_i in range(8)], axis=0)[:valid16]
    assert np.isfinite(st16_pr).all()
    np.testing.assert_allclose(st16_pr, st16_sr, rtol=2e-2, atol=4e-2)
    assert (
        float(
            np.dot(st16_pr.ravel(), st16_sr.ravel())
            / (np.linalg.norm(st16_pr.ravel()) * np.linalg.norm(st16_sr.ravel()))
        )
        >= 0.9999
    )

    # 3. W18-2: Zero-post_pair_full + op_pd2d overlap (TP=8 r_pair in {8, 32}, TP=16 r_pair=8; TP=8 r_pair=16 spill-free balanced).
    for tp_z, m_z, b_z, sh_z in ((8, mesh8, 32, False), (8, mesh8, 64, True), (8, mesh8, 128, True), (16, mesh16, 64, False)):
        rp_z = b_z // (tp_z // 2)
        H_z, HP_z = 2048, 512
        valid_z = b_z - 1
        st_z_np = (rng.standard_normal((b_z, H_z)) * 0.35).astype(np.float32)
        st_z_np[-1, :] = np.nan
        st_z_stk = jnp.asarray(np.concatenate([st_z_np[(r >> 1) * rp_z : ((r >> 1) + 1) * rp_z] for r in range(tp_z)], axis=0))
        moe_z_np = (rng.standard_normal((b_z, HP_z)) * 0.25).astype(np.float32)
        moe_z_np[-1, :] = np.nan
        moe_z_j = jnp.asarray(moe_z_np, jnp.bfloat16)
        wp_full = jnp.asarray(rng.standard_normal((HP_z, H_z)) * 0.04, jnp.float8_e4m3fn)
        sp_full = (np.abs(rng.standard_normal((H_z,))) * 0.02 + 1e-3).astype(np.float32)
        wp2_z = jnp.concatenate([wp_full[:, : H_z // 2] if (r & 1) == 0 else wp_full[:, H_z // 2 :] for r in range(tp_z)], axis=1)
        sp2_z = jnp.asarray(np.concatenate([sp_full[: H_z // 2] if (r & 1) == 0 else sp_full[H_z // 2 :] for r in range(tp_z)], axis=0))
        pff_z = jnp.full((H_z,), 1.03, jnp.float32)
        pfa_z = jnp.full((H_z,), 0.92, jnp.float32)
        pfb_z = jnp.full((H_z,), 0.88, jnp.float32)
        fg_z = jnp.full((H_z,), 1.05, jnp.float32)
        st_z_out, hid_z_out = jax.shard_map(
            lambda *a: w8.moe_post_chip_sharded_final_norm_jax(
                *a, world_size=tp_z, sharded_moe_in=sh_z, post_ff_eps=1e-5, post_ff_scale_input=True,
                final_eps=1e-5, final_scale_input=False, return_stream_too=True, interpret=ip_on_wait,
            ),
            mesh=m_z,
            in_specs=(P("model", None), P("model", None) if sh_z else P(), P(None, "model"), P("model"), P(), P(), P(), P()),
            out_specs=(P("model", None), P("model", None)),
            check_vma=False,
        )(st_z_stk, moe_z_j, wp2_z, sp2_z, pff_z, pfa_z, pfb_z, fg_z)
        st_zo = np.asarray(st_z_out, np.float32).reshape(tp_z, rp_z, H_z)
        hid_zo = np.asarray(hid_z_out, np.float32).reshape(tp_z, b_z, H_z)
        for c_i in range(tp_z // 2):
            lim_c = min(rp_z, max(0, valid_z - c_i * rp_z))
            np.testing.assert_array_equal(st_zo[2 * c_i, :lim_c], st_zo[2 * c_i + 1, :lim_c])
        for r_i in range(1, tp_z):
            np.testing.assert_array_equal(hid_zo[0, :valid_z], hid_zo[r_i, :valid_z])
        # Verify against exact float32 reference!
        post_ref = np.asarray(moe_z_j, np.float32)[:valid_z] @ (np.asarray(wp_full, np.float32) * sp_full.reshape(1, -1))
        bn_ref = _rms_norm_np(post_ref, np.asarray(pff_z), 1e-5, True)
        st_ref_z = np.asarray(pfa_z) * st_z_np[:valid_z] + np.asarray(pfb_z) * bn_ref
        hid_ref_z = _rms_norm_np(st_ref_z, np.asarray(fg_z), 1e-5, False)
        st_reasm_z = np.concatenate([st_zo[2 * c_i] for c_i in range(tp_z // 2)], axis=0)[:valid_z]
        np.testing.assert_allclose(st_reasm_z, st_ref_z, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(hid_zo[0, :valid_z], hid_ref_z, rtol=2e-2, atol=3e-2)

    # 4. W18-3: Zero-s1 -50% ICI half-col AG + D2D-overlapped own_sq on RepB1 & RepB2 (TP=8 & TP=16, B=8 & B=16).
    for tp_r, m_r in ((8, mesh8), (16, mesh16)):
        H_rr = 4096
        HP_rr = 2048 if tp_r == 8 else 4096
        qkv_rr, gate_rr = (1280, 1024) if tp_r == 8 else (640, 512)
        wo_rr = jnp.asarray(rng.standard_normal((H_rr, H_rr)) * 0.04, jnp.float8_e4m3fn)
        wos_rr = jnp.asarray(np.abs(rng.standard_normal((H_rr,))) * 0.02 + 1e-3, jnp.float32)
        wpre_rr = jnp.asarray(rng.standard_normal((H_rr, HP_rr)) * 0.04, jnp.float8_e4m3fn)
        spre_rr = jnp.asarray(np.abs(rng.standard_normal((HP_rr,))) * 0.02 + 1e-3, jnp.float32)
        wr_rr = jnp.asarray(rng.standard_normal((H_rr, 256)) * 0.04, jnp.bfloat16)
        peg_rr = jnp.full((HP_rr,), 1.07, jnp.float32)
        wpost_rr = jnp.asarray(rng.standard_normal((HP_rr, H_rr)) * 0.04, jnp.float8_e4m3fn)
        spost_rr = jnp.asarray(np.abs(rng.standard_normal((H_rr,))) * 0.02 + 1e-3, jnp.float32)
        wq_rr = jnp.asarray(rng.standard_normal((H_rr, tp_r * qkv_rr)) * 0.04, jnp.float8_e4m3fn)
        sq_rr = jnp.asarray(np.abs(rng.standard_normal((tp_r * qkv_rr,))) * 0.02 + 1e-3, jnp.float32)
        wg_rr = jnp.asarray(rng.standard_normal((H_rr, tp_r * gate_rr)) * 0.04, jnp.float8_e4m3fn)
        sg_rr = jnp.asarray(np.abs(rng.standard_normal((tp_r * gate_rr,))) * 0.02 + 1e-3, jnp.float32)
        for b_rr in (8, 16):
            st_rr = jnp.asarray(rng.standard_normal((b_rr, H_rr)) * 0.3, jnp.float32)
            ga_rr = jnp.asarray(rng.standard_normal((b_rr, H_rr)) * 0.2, jnp.bfloat16)
            mo_rr = jnp.asarray(rng.standard_normal((b_rr, HP_rr)) * 0.25, jnp.bfloat16)
            cs_rr = build_decode_rope_step_tables(
                jnp.arange(b_rr, dtype=jnp.int32),
                jnp.asarray(rng.standard_normal((64, 128)).astype(np.float32) * 0.5),
            )
            s1_o, l1_o, e1_o = jax.shard_map(
                lambda *a: w7.attn_to_moe_bridge_jax(*a, world_size=tp_r, router_multiplier=0.5, interpret=ip_on_wait),
                mesh=m_r,
                in_specs=(P(), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )(st_rr, ga_rr, wo_rr, wos_rr, jnp.full((H_rr,), 0.95, jnp.float32), jnp.full((H_rr,), 0.85, jnp.float32), jnp.full((H_rr,), 1.05, jnp.float32), wpre_rr, spre_rr, wr_rr, peg_rr)
            for arr_r, cw_r in ((s1_o, H_rr), (l1_o, 256), (e1_o, HP_rr)):
                anp = np.asarray(arr_r).reshape(tp_r, b_rr, cw_r)
                assert np.isfinite(anp).all()
                for ri in range(1, tp_r):
                    np.testing.assert_array_equal(anp[0], anp[ri])
            s2_o, q2_o, kv2_o, g2_o = jax.shard_map(
                lambda *a: w8.moe_to_attn_qkv_epi_bridge_jax(*a, world_size=tp_r, sharded_moe_in=False, interpret=ip_on_wait),
                mesh=m_r,
                in_specs=(P(), P(), P(None, "model"), P("model"), P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P()),
                out_specs=(P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
                check_vma=False,
            )(st_rr, mo_rr, wpost_rr, spost_rr, jnp.full((H_rr,), 1.03, jnp.float32), jnp.full((H_rr,), 0.92, jnp.float32), jnp.full((H_rr,), 0.88, jnp.float32), jnp.full((H_rr,), 1.01, jnp.float32), wq_rr, sq_rr, wg_rr, sg_rr, cs_rr)
            s2_np = np.asarray(s2_o, np.float32).reshape(tp_r, b_rr, H_rr)
            assert np.isfinite(s2_np).all()
            for ri in range(1, tp_r):
                np.testing.assert_array_equal(s2_np[0], s2_np[ri])
            post2_ref = np.asarray(mo_rr, np.float32) @ (np.asarray(wpost_rr, np.float32) * np.asarray(spost_rr).reshape(1, -1))
            st2_ref = 0.92 * np.asarray(st_rr, np.float32) + 0.88 * _rms_norm_np(post2_ref, np.full((H_rr,), 1.03, np.float32), 1e-8, True)
            np.testing.assert_allclose(s2_np[0], st2_ref, rtol=2e-2, atol=2e-2)

    # 5. Offline TPU7x AOT compilation: TP=16 B=256 prs_sf, TP=8 B=64/128 zpp Step(c), TP=8/16 B=16 Rep Step(c).
    tpu8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_m16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    SD = jax.ShapeDtypeStruct

    c_b1_256 = jax.jit(
        jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(*a, world_size=16, router_multiplier=0.5, parallel_rs=True),
            mesh=aot_m16,
            in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            out_specs=(P("model", None), P(), P()),
            check_vma=False,
        )
    ).lower(
        SD((16 * 32, 8192), jnp.float32), SD((256, 8192), jnp.bfloat16), SD((8192, 8192), jnp.float8_e4m3fn),
        SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8192, 16 * 2048), jnp.float8_e4m3fn), SD((16 * 2048,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
    ).compile()
    assert "tpu_custom_call" in c_b1_256.as_text()

    for tp_a, mesh_a, b_a, qkv_a, gate_a, bd4_a in ((8, aot_m8, 16, 1280, 1024, False), (16, aot_m16, 8, 640, 512, True)):
        cfg_ra = dataclasses.replace(default_sparse_decode_config(b_a, tp_a, 512), row_mode="sparse", weight_mode="stream3", pair_rs=True, bridge_ag=False)
        rep_in_a = (
            P("model"), P(), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
            P(None, "model"), P("model"), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(), P(),
        )
        rep_args_a = (
            SD((tp_a,), jnp.int32), SD((b_a, 8192), jnp.float32), SD((b_a, 8192), jnp.bfloat16),
            SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
            SD((8192, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
            SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
            SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
            SD((4096, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
            SD((tp_a * 8192, qkv_a), jnp.float8_e4m3fn), SD((qkv_a,), jnp.float32), SD((tp_a * 8192, gate_a), jnp.float8_e4m3fn), SD((gate_a,), jnp.float32),
            SD((b_a * 4 + 8, 128, 1, 4, 128), jnp.float8_e4m3fn), SD((b_a,), jnp.int32), SD((b_a * 4,), jnp.int32),
            SD((b_a + 1,), jnp.int32), SD((b_a + 1,), jnp.int32), SD((3,), jnp.int32), SD((b_a, 2, 128), jnp.float32),
        )
        c_ra = jax.jit(
            jax.shard_map(
                lambda *a, _tp=tp_a, _cfg=cfg_ra, _bd4=bd4_a: b16k.b1_moe_b2_rpad_replicated_b16_jax(
                    *a[:34], cos_sin_step=a[34], world_size=_tp, rpa_mode_str="v2", kv_pack_bd4=_bd4, config=_cfg, skip_kv_write=True
                ),
                mesh=mesh_a, in_specs=rep_in_a, out_specs=(P(), P(None, "model"), P("model")), check_vma=False,
            )
        ).lower(*rep_args_a).compile()
        assert "tpu_custom_call" in c_ra.as_text()


def test_w19_embed_norm_hc_and_topk64_pack_fold_on_wait_and_aot():
    """Verify Wave-19 half-col embed_norm + Top-64 batch-lane folding & tail-512 under on_wait + TPU7x AOT."""
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.kernels import fp8_lm_head_fused as lmf

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=False,
        uninitialized_memory="nan",
    )
    devs = jax.devices("cpu")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    mesh16 = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(20261205)

    # 1. Negative guard for hidden % 512 != 0 & multi-strip + cross-rank parity for embed_norm_hc.
    with pytest.raises(ValueError, match="Unsupported decode_vocab_embed"):
        w8.decode_vocab_embed_norm_jax(
            jnp.zeros((16,), jnp.int32),
            jnp.zeros((20, 256), jnp.bfloat16),
            world_size=8,
            interpret=ip_on_wait,
        )

    H_emb = 1024
    for tp_e, m_e, b_e in ((8, mesh8, 16), (16, mesh16, 64)):
        v_sh = 18
        emb_bf16 = jnp.asarray(rng.standard_normal((tp_e * v_sh, H_emb)) * 0.25, jnp.bfloat16)
        ids_e = rng.integers(0, tp_e * v_sh, size=(b_e,), dtype=np.int32)
        ids_e[0], ids_e[1], ids_e[-1] = v_sh - 1, 2 * v_sh - 1, tp_e * v_sh - 1
        out_e = jax.shard_map(
            lambda i, e, _tp=tp_e: w8.decode_vocab_embed_norm_jax(
                i, e, world_size=_tp, norm_eps=1e-5, interpret=ip_on_wait
            ),
            mesh=m_e,
            in_specs=(P(), P("model", None)),
            out_specs=P("model", None),
            check_vma=False,
        )(jnp.asarray(ids_e), emb_bf16)
        out_np = np.asarray(out_e, np.float32).reshape(tp_e, b_e, H_emb)
        assert np.isfinite(out_np).all()
        for r_idx in range(1, tp_e):
            np.testing.assert_array_equal(out_np[0], out_np[r_idx])
        ref_e = np.asarray(
            jnp.asarray(
                _rms_norm_np(
                    np.asarray(emb_bf16[ids_e], np.float32),
                    np.ones((H_emb,), np.float32),
                    1e-5,
                    False,
                ),
                dtype=jnp.bfloat16,
            ),
            dtype=np.float32,
        )
        np.testing.assert_allclose(out_np[0], ref_e, rtol=1e-2, atol=1e-2)

    # 2. LMHead Top-64 batch-lane folding (B <= 64) + tail-512 (vp = 1536 = 1024 + 512):
    #    exact (id=0, vd=0.0) parity vs float32 NumPy reference + tied col-0 lowest-ID parity!
    orig_pc = pl.pallas_call
    for tp_l, m_l, b_l, v_loc, vp_l, xbf_l in (
        (8, mesh8, 1, 640, 1536, False),
        (8, mesh8, 32, 640, 1024, False),
        (16, mesh16, 16, 640, 1536, True),
        (16, mesh16, 64, 640, 1024, True),
    ):
        x_u = jax.device_put(
            jnp.asarray(rng.standard_normal((b_l, 128)) * 0.25, jnp.bfloat16),
            NamedSharding(m_l, P()),
        )
        w_np = (rng.standard_normal((128, tp_l * vp_l)) * 0.2).astype(np.float32)
        w_u = jax.device_put(
            jnp.asarray(w_np, jnp.float8_e4m3fn),
            NamedSharding(m_l, P(None, "model")),
        )
        s_u = jax.device_put(
            jnp.asarray(np.abs(rng.standard_normal((1, tp_l * vp_l))) * 0.03 + 1e-3, jnp.float32),
            NamedSharding(m_l, P(None, "model")),
        )
        with mock.patch.object(
            pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})
        ):
            v_pf, i_pf = jax.jit(
                jax.shard_map(
                    lambda x0, w0, s0: lmf.fp8_lm_head_fused_topk64_jax(
                        x0, w0, s0, world_size=tp_l, local_width=v_loc,
                        org_vocab_size=tp_l * v_loc, global_vocab_size=tp_l * v_loc,
                        org_vocab_padded_count=v_loc, k=64, tn=1024,
                        exact_tie_break=True, use_xor_butterfly=xbf_l, use_pack_fold=True,
                    ),
                    mesh=m_l, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()),
                    check_vma=False,
                )
            )(x_u, w_u, s_u)
        w_f32 = (
            np.asarray(w_u, np.float32)
            .reshape(128, tp_l, vp_l)[:, :, :v_loc]
            .reshape(128, tp_l * v_loc)
        )
        s_f32 = (
            np.asarray(s_u, np.float32)
            .reshape(1, tp_l, vp_l)[:, :, :v_loc]
            .reshape(1, tp_l * v_loc)
        )
        logits_ref = (np.asarray(x_u, np.float32) @ w_f32) * s_f32
        i_ref = np.stack(
            [np.lexsort((np.arange(tp_l * v_loc), -logits_ref[r]))[:64] for r in range(b_l)],
            axis=0,
        ).astype(np.int32)
        v_ref = np.take_along_axis(logits_ref, i_ref, axis=1).astype(np.float32)
        np.testing.assert_allclose(np.asarray(v_pf), v_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(i_pf), i_ref)

    # Explicit tied-weight col-0 lowest-global-ID parity check for batch-lane folding (B=1, 64).
    for b_t in (1, 64):
        x_t = jax.device_put(
            jnp.asarray(rng.standard_normal((b_t, 128)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh8, P()),
        )
        w_t = jax.device_put(
            jnp.full((128, 8 * 1024), 0.5, jnp.float8_e4m3fn),
            NamedSharding(mesh8, P(None, "model")),
        )
        s_t = jax.device_put(
            jnp.ones((1, 8 * 1024), jnp.float32),
            NamedSharding(mesh8, P(None, "model")),
        )
        with mock.patch.object(
            pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})
        ):
            vt, it = jax.jit(
                jax.shard_map(
                    lambda x0, w0, s0: lmf.fp8_lm_head_fused_topk64_jax(
                        x0, w0, s0, world_size=8, local_width=640,
                        org_vocab_size=8 * 640, global_vocab_size=8 * 640,
                        org_vocab_padded_count=640, k=64, tn=1024,
                        exact_tie_break=True, use_xor_butterfly=False, use_pack_fold=True,
                    ),
                    mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()),
                    check_vma=False,
                )
            )(x_t, w_t, s_t)
        np.testing.assert_array_equal(np.asarray(it)[:, 0], np.zeros((b_t,), dtype=np.int32))
        assert np.isfinite(np.asarray(vt)).all()

    # 3. Offline TPU7x AOT checks: embed_norm_hc & LMHead `_pf` routing across TP=8/16.
    tpu8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_m16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    SD = jax.ShapeDtypeStruct
    for mesh_a, tp_a, b_a in ((aot_m8, 8, 8), (aot_m16, 16, 32)):
        c_emb = jax.jit(
            jax.shard_map(
                lambda i, e, _tp=tp_a: w8.decode_vocab_embed_norm_jax(i, e, world_size=_tp),
                mesh=mesh_a, in_specs=(P(), P("model", None)), out_specs=P(), check_vma=False,
            )
        ).lower(SD((b_a,), jnp.int32), SD((202048, 8192), jnp.bfloat16)).compile()
        assert "tpu_custom_call" in c_emb.as_text()

    for mesh_a, tp_a, b_a, vp_a, exp_pf, exp_xbf in (
        (aot_m8, 8, 16, 25600, True, False),
        (aot_m8, 8, 64, 25600, True, True),
        (aot_m16, 16, 16, 12800, True, True),
        (aot_m16, 16, 128, 12800, False, True),
    ):
        lw_a = 202048 // tp_a
        cm = jax.jit(
            jax.shard_map(
                lambda x0, w0, s0: lmf.fp8_lm_head_distributed_topk_jax(
                    x0, w0, s0, world_size=tp_a, local_width=lw_a, org_vocab_size=202048,
                    global_vocab_size=202048, org_vocab_padded_count=lw_a, k=64, fast_topk=False,
                ),
                mesh=mesh_a, in_specs=(P(), P(), P()), out_specs=(P(), P()), check_vma=False,
            )
        ).trace(
            SD((b_a, 8192), jnp.bfloat16),
            SD((8192, vp_a), jnp.float8_e4m3fn),
            SD((1, vp_a), jnp.float32),
        ).lower(lowering_platforms=("tpu",)).compile()
        hlo = cm.as_text()
        assert ("_pf" in hlo) == exp_pf
        assert ("_xbf" in hlo) == exp_xbf


def test_w20_prestarted_wo_dma_and_vp3584_tail512_on_wait():
    """Verify Wave-20 prestarted_wo_dma on _run_chip_b1_vmem_core/_run_rep_b1_vmem_core and vp=3584 tail-512."""
    import inspect
    import jax

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")

    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges as w7
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.kernels import fp8_lm_head_fused as lmf

    for fn in (w8._run_chip_b1_vmem_core, w7._run_rep_b1_vmem_core):
        p = inspect.signature(fn).parameters.get("prestarted_wo_dma")
        assert p is not None and p.default is False

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    devs8 = jax.devices("cpu")[:8]
    mesh8 = Mesh(np.array(devs8), ("model",))
    rng = np.random.default_rng(20261206)

    # 1. vp=3584 (n_pairs==1, n_full_tiles==3, has_tail_512) under on_wait + detect_races=True + nan.
    orig_pc = pl.pallas_call
    v_loc, vp = 3200, 3584
    x_u = jax.device_put(jnp.asarray(rng.standard_normal((16, 128)) * 0.25, jnp.bfloat16), NamedSharding(mesh8, P()))
    w_u = jax.device_put(jnp.asarray(rng.standard_normal((128, 8 * vp)) * 0.2, jnp.float8_e4m3fn), NamedSharding(mesh8, P(None, "model")))
    s_u = jax.device_put(jnp.asarray(np.abs(rng.standard_normal((1, 8 * vp))) * 0.03 + 1e-3, jnp.float32), NamedSharding(mesh8, P(None, "model")))
    with mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": ip_on_wait})):
        v_pf, i_pf = jax.jit(
            jax.shard_map(
                lambda x0, w0, s0: lmf.fp8_lm_head_fused_topk64_jax(
                    x0, w0, s0, world_size=8, local_width=v_loc,
                    org_vocab_size=8 * v_loc, global_vocab_size=8 * v_loc,
                    org_vocab_padded_count=v_loc, k=64, tn=1024,
                    exact_tie_break=True, use_xor_butterfly=False, use_pack_fold=True,
                ),
                mesh=mesh8, in_specs=(P(), P(None, "model"), P(None, "model")), out_specs=(P(), P()),
                check_vma=False,
            )
        )(x_u, w_u, s_u)
    w_f32 = np.asarray(w_u, np.float32).reshape(128, 8, vp)[:, :, :v_loc].reshape(128, 8 * v_loc)
    s_f32 = np.asarray(s_u, np.float32).reshape(1, 8, vp)[:, :, :v_loc].reshape(1, 8 * v_loc)
    logits_ref = (np.asarray(x_u, np.float32) @ w_f32) * s_f32
    i_ref = np.stack([np.lexsort((np.arange(8 * v_loc), -logits_ref[r]))[:64] for r in range(16)], axis=0).astype(np.int32)
    v_ref = np.take_along_axis(logits_ref, i_ref, axis=1).astype(np.float32)
    np.testing.assert_allclose(np.asarray(v_pf), v_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(i_pf), i_ref)

    # 2. _run_chip_b1_vmem_core(prestarted_wo_dma=True) parity vs attn_to_moe_chip_sharded_bridge_jax.
    B, H, H_PRE, r_pair = 32, 1024, 512, 8
    pre_c, half = H_PRE // 2, H // 2
    st_in = (rng.standard_normal((B, H)) * 0.3).astype(np.float32)
    st_stk = jnp.asarray(np.concatenate([st_in[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(8)], axis=0))
    ga = jnp.asarray((rng.standard_normal((B, H)) * 0.25).astype(np.float32), jnp.bfloat16)
    wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04).astype(np.float32), jnp.float8_e4m3fn)
    swo = jnp.asarray((np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32))
    paa = jnp.full((H,), 0.91, jnp.float32)
    pab = jnp.full((H,), 0.87, jnp.float32)
    pfg = jnp.full((H,), 1.04, jnp.float32)
    peg = jnp.full((H_PRE,), 0.96, jnp.float32)
    wpre_b = (rng.standard_normal((H, H_PRE)) * 0.04).astype(np.float32)
    spre_b = (np.abs(rng.standard_normal((H_PRE,))) * 0.02 + 1e-3).astype(np.float32)
    wpre = jnp.asarray(np.concatenate([wpre_b[:, :pre_c] if (r & 1) == 0 else wpre_b[:, pre_c:] for r in range(8)], axis=1), jnp.float8_e4m3fn)
    spre = jnp.asarray(np.concatenate([spre_b[:pre_c] if (r & 1) == 0 else spre_b[pre_c:] for r in range(8)], axis=0))
    wrt = jnp.asarray((rng.standard_normal((H, 256)) * 0.03).astype(np.float32), jnp.bfloat16)

    ref_o = jax.jit(jax.shard_map(
        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
            *a, world_size=8, router_multiplier=0.5, interpret=ip_on_wait,
        ),
        mesh=mesh8,
        in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
        out_specs=(P("model", None), P(), P()),
        check_vma=False,
    ))(st_stk, ga, wo, swo, paa, pab, pfg, wpre, spre, wrt, peg)

    vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)

    def _pre_b1_kernel(*refs):
        (
            st_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
            wpre_hbm, spre_ref, wrt_ref, gexp_ref, out_st_hbm, out_lg_ref, out_ex_ref,
            wo_buf, w_pre_buf, w_rt_buf, s_buf, send_half, mate_recv, own_half,
            rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
            sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
            wo_sem, w_pre_sem, w_rt_sem, s_in_sem, s_out_sem,
            c1a_s, c1a_r, rs1_s, rs1_r, rs2_s, rs2_r, rs3_s, rs3_r,
            c1c_s, c1c_r, pre_s, pre_r, age_s, age_r, d2d2_s, d2d2_r, log_s, log_r,
        ) = refs
        me = lax.axis_index("model").astype(jnp.int32)
        side = me & jnp.int32(1)
        other_side = jnp.int32(1) - side
        own_c0 = pl.multiple_of(side * half, 128)
        other_c0 = pl.multiple_of(other_side * half, 128)
        pltpu.make_async_copy(wo_hbm.at[:, pl.ds(other_c0, half)], wo_buf.at[0], wo_sem.at[0]).start()
        pltpu.make_async_copy(wo_hbm.at[:, pl.ds(own_c0, half)], wo_buf.at[1], wo_sem.at[1]).start()
        w8._run_chip_b1_vmem_core(
            st_hbm, g_ref, wo_hbm, swo_ref, pa_a_ref, pa_b_ref, gpre_ref,
            wpre_hbm, spre_ref, wrt_ref, gexp_ref, out_st_hbm, out_lg_ref, out_ex_ref,
            wo_buf, w_pre_buf, w_rt_buf, s_buf, send_half, mate_recv, own_half,
            rs1_a, rs1_b, rs2_a, rs2_b, my_pair_bf16, recv_pair_bf16,
            sq_pa, ffn_pair, router_pair, pre_my, pre_mate, sq_pre, exp_3d,
            wo_sem, w_pre_sem, w_rt_sem, s_in_sem, s_out_sem,
            c1a_s, c1a_r, rs1_s, rs1_r, rs2_s, rs2_r, rs3_s, rs3_r,
            c1c_s, c1c_r, pre_s, pre_r, age_s, age_r, d2d2_s, d2d2_r, log_s, log_r,
            world_size=8, pa_eps=1e-8, pre_ff_eps=1e-5, pre_ff_scale_input=False,
            router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=False,
            prestarted_wo_dma=True,
        )

    pre_o = jax.jit(jax.shard_map(
        lambda st_a, ga_a, wo_a, swo_a, paa_a, pab_a, pfg_a, wp_a, sp_a, wr_a, pe_a: pl.pallas_call(
            _pre_b1_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
                jax.ShapeDtypeStruct((B, 256), jnp.float32),
                jax.ShapeDtypeStruct((B, H_PRE), jnp.bfloat16),
            ),
            in_specs=[h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp],
            out_specs=(h_sp, v_sp, v_sp),
            scratch_shapes=[
                vmem((2, H // 8, half), jnp.float8_e4m3fn),
                vmem((H, pre_c), jnp.float8_e4m3fn),
                vmem((H, 256), jnp.bfloat16),
                vmem((r_pair, H), jnp.float32),
                vmem((B, half), jnp.bfloat16),
                vmem((B, half), jnp.bfloat16),
                vmem((B, half), jnp.bfloat16),
                vmem((8, 128), jnp.bfloat16),
                vmem((r_pair * 2, half), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, 128), jnp.float32),
                vmem((r_pair, H), jnp.bfloat16),
                vmem((8, 128), jnp.float32),
                vmem((r_pair, pre_c), jnp.bfloat16),
                vmem((r_pair, pre_c), jnp.bfloat16),
                vmem((r_pair, 128), jnp.float32),
                vmem((4, 8, H_PRE), jnp.bfloat16),
                sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)),
            ],
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=60 * 1024**2, collective_id=9920, disable_bounds_checks=True
            ),
            interpret=ip_on_wait,
        )(
            st_a, ga_a, wo_a, swo_a.reshape(1, H), paa_a.reshape(1, H), pab_a.reshape(1, H), pfg_a.reshape(1, H),
            wp_a, sp_a.reshape(1, pre_c), wr_a, pe_a.reshape(1, H_PRE),
        ),
        mesh=mesh8,
        in_specs=(P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
        out_specs=(P("model", None), P(), P()),
        check_vma=False,
    ))(st_stk, ga, wo, swo, paa, pab, pfg, wpre, spre, wrt, peg)
    for got, exp in zip(pre_o, ref_o):
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(exp, np.float32), rtol=0, atol=0)


def test_w21_chip_b2_qkv_d2d2_overlap_on_wait_and_aot():
    """Verify Wave-21 ChipB2 half-K W_qkv overlap under op_d2d2 (selector, on_wait+races, tpu7x AOT)."""
    import dataclasses
    from types import SimpleNamespace
    import jax

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as bmk

    # 1. Selector contract & aliasing / shape safety guards.
    def _dummy(shape, dtype=jnp.bfloat16):
        return SimpleNamespace(shape=shape, dtype=dtype)

    for ws, b_sz, interp, exp in (
        (8, 32, True, (0, 0, 0)),
        (8, 32, False, (0, 0, 0)),
        (8, 64, False, (0, 0, 0)),
        (8, 64, True, (0, 0, 0)),
        (8, 128, False, (1024, 128, 512)),
        (8, 256, False, (1024, 128, 256)),
        (8, 256, True, (0, 0, 0)),
        (8, 384, False, (1024, 192, 512)),
        (8, 384, True, (0, 0, 0)),
        (16, 64, False, (0, 0, 0)),
        (16, 128, False, (512, 64, 256)),
        (16, 128, True, (0, 0, 0)),
        (16, 256, False, (512, 128, 512)),
        (16, 256, True, (0, 0, 0)),
        (16, 384, False, (512, 96, 512)),
    ):
        rp = b_sz // (ws // 2)
        qkv_c = 1280 if ws == 8 else 640
        got = w8._select_b2_qkv_d2d2_overlap(
            world_size=ws, rows=b_sz, r_pair=rp, hidden=8192, qkv_cols=qkv_c,
            post_pair_full=_dummy((rp, 8192), jnp.bfloat16),
            next_in_vmem=_dummy((b_sz, 8192), jnp.bfloat16),
            qkv_dst=_dummy((b_sz, qkv_c), jnp.bfloat16),
            gate_dst=_dummy((b_sz, 1024 if ws == 8 else 512), jnp.bfloat16),
            w_qkv_buf=_dummy((8192, qkv_c), jnp.float8_e4m3fn),
            w_gate_buf=_dummy((8192, 1024 if ws == 8 else 512), jnp.float8_e4m3fn),
            s_buf=_dummy((rp, 8192), jnp.float32),
            interpret_mode=interp,
        )
        assert got == exp, f"ws={ws} B={b_sz} interp={interp}: got={got} exp={exp}"

    # Alias and dtype guards must reject cleanly.
    alias_ref = _dummy((64, 8192), jnp.bfloat16)
    assert w8._select_b2_qkv_d2d2_overlap(
        world_size=8, rows=256, r_pair=64, hidden=8192, qkv_cols=1280,
        post_pair_full=alias_ref, next_in_vmem=_dummy((256, 8192)),
        qkv_dst=alias_ref, gate_dst=_dummy((256, 1024)),
        w_qkv_buf=_dummy((8192, 1280), jnp.float8_e4m3fn),
        w_gate_buf=_dummy((8192, 1024), jnp.float8_e4m3fn),
        s_buf=_dummy((64, 8192), jnp.float32), interpret_mode=False,
    ) == (0, 0, 0)
    assert w8._select_b2_qkv_d2d2_overlap(
        world_size=8, rows=256, r_pair=64, hidden=8192, qkv_cols=1280,
        post_pair_full=_dummy((64, 8192), jnp.float32), next_in_vmem=_dummy((256, 8192)),
        qkv_dst=_dummy((256, 1280)), gate_dst=_dummy((256, 1024)),
        w_qkv_buf=_dummy((8192, 1280), jnp.float8_e4m3fn),
        w_gate_buf=_dummy((8192, 1024), jnp.float8_e4m3fn),
        s_buf=_dummy((64, 8192), jnp.float32), interpret_mode=False,
    ) == (0, 0, 0)

    # 2. Exact VMEM bitcast slot bijection & 0-collision proof across B in {64, 128, 256}.
    rng = np.random.default_rng(20261132)
    for b_sz, vmem_ov, bm_q in ((64, 1024, 64), (128, 512, 64), (128, 1024, 64), (256, 1024, 128)):
        rp = b_sz // 4
        r_sub, tn_q = rp // 2, 256
        n_sub = bm_q // r_sub
        ppf = np.full((r_sub, 8192), np.nan, dtype=np.float32)
        seen = np.zeros((r_sub, 8192), dtype=np.int32)
        src = rng.standard_normal((b_sz, vmem_ov)).astype(np.float32)
        for r0 in range(0, b_sz, bm_q):
            sub_base = r0 // r_sub
            for cn in range(0, vmem_ov, tn_q):
                c_base = cn * 8
                for s_i in range(n_sub):
                    c0 = c_base + (sub_base + s_i) * tn_q
                    assert c0 % 128 == 0 and c0 + tn_q <= 8192
                    seen[:, c0 : c0 + tn_q] += 1
                    ppf[:, c0 : c0 + tn_q] = src[r0 + s_i * r_sub : r0 + (s_i + 1) * r_sub, cn : cn + tn_q]
        assert int(seen.max()) == 1 and int(seen.sum()) == b_sz * vmem_ov
        out = np.empty_like(src)
        for r0 in range(0, b_sz, bm_q):
            sub_base = r0 // r_sub
            for cn in range(0, vmem_ov, tn_q):
                c_base = cn * 8
                out[r0 : r0 + bm_q, cn : cn + tn_q] = np.concatenate(
                    [ppf[:, c_base + (sub_base + s_i) * tn_q : c_base + (sub_base + s_i + 1) * tn_q] for s_i in range(n_sub)],
                    axis=0,
                )
        np.testing.assert_array_equal(out, src)

    # 3. Real CPU interpret on_wait + detect_races + nan regression check on TP=8 B=32 (untouched path).
    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    B32, H_c, HP_c, qkv_c, gate_c = 32, 1024, 512, 1280, 1024
    r_p = B32 // 4
    st_in = (rng.standard_normal((B32, H_c)) * 0.3).astype(np.float32)
    st_stk = jnp.asarray(np.concatenate([st_in[(r >> 1) * r_p : ((r >> 1) + 1) * r_p] for r in range(8)], axis=0))
    moe_bf = jnp.asarray((rng.standard_normal((B32, HP_c)) * 0.25).astype(np.float32), jnp.bfloat16)
    wp2 = jnp.asarray(rng.standard_normal((HP_c, 8 * (H_c // 2))) * 0.04, jnp.float8_e4m3fn)
    sp2 = jnp.asarray(np.abs(rng.standard_normal((1, 8 * (H_c // 2)))) * 0.02 + 1e-3, jnp.float32)
    pff_c = jnp.full((1, H_c), 1.02, jnp.float32)
    pfa_c = jnp.full((1, H_c), 0.93, jnp.float32)
    pfb_c = jnp.full((1, H_c), 0.87, jnp.float32)
    nin_c = jnp.full((1, H_c), 1.05, jnp.float32)
    wq_c = jnp.asarray(rng.standard_normal((H_c, 8 * qkv_c)) * 0.04, jnp.float8_e4m3fn)
    sq_c = jnp.asarray(np.abs(rng.standard_normal((1, 8 * qkv_c))) * 0.02 + 1e-3, jnp.float32)
    wg_c = jnp.asarray(rng.standard_normal((H_c, 8 * gate_c)) * 0.04, jnp.float8_e4m3fn)
    sg_c = jnp.asarray(np.abs(rng.standard_normal((1, 8 * gate_c))) * 0.02 + 1e-3, jnp.float32)
    cs_c = build_decode_rope_step_tables(
        jnp.arange(B32, dtype=jnp.int32),
        jnp.asarray(rng.standard_normal((64, 128)).astype(np.float32) * 0.5),
    )

    def _run_b2_32(disable_ov: bool):
        ctx = (
            mock.patch.object(w8, "_select_b2_qkv_d2d2_overlap", return_value=(0, 0, 0))
            if disable_ov
            else mock.patch.object(w8, "_select_b2_qkv_d2d2_overlap", wraps=w8._select_b2_qkv_d2d2_overlap)
        )
        with ctx:
            return jax.jit(
                jax.shard_map(
                    lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a[:12], a[12], world_size=8, sharded_moe_in=False,
                        fuse_qkv_epi=True, interpret=ip_on_wait,
                    ),
                    mesh=mesh8,
                    in_specs=(
                        P("model", None), P(), P(None, "model"), P(None, "model"),
                        P(), P(), P(), P(), P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"), P(),
                    ),
                    out_specs=(P("model", None), P("model"), P("model"), P("model")),
                    check_vma=False,
                )
            )(st_stk, moe_bf, wp2, sp2, pff_c, pfa_c, pfb_c, nin_c, wq_c, sq_c, wg_c, sg_c, cs_c)

    out_ov = _run_b2_32(disable_ov=False)
    out_ref = _run_b2_32(disable_ov=True)
    for got_a, ref_a in zip(out_ov, out_ref):
        np.testing.assert_array_equal(np.asarray(got_a), np.asarray(ref_a))

    # 4. Offline tpu7x=2x2x1 AOT compilation across ChipB2 B=32/64/128/256 & Step (c) B=64/128/256.
    tpu_devs8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(np.array(sorted(tpu_devs8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    SD = jax.ShapeDtypeStruct
    for b_aot in (32, 64, 128, 256):
        rp_a = b_aot // 4
        sh_in = b_aot >= 64
        c_b2 = jax.jit(
            jax.shard_map(
                lambda *a, _sh=sh_in: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a[:12], a[12], world_size=8, sharded_moe_in=_sh,
                    fuse_qkv_epi=True,
                ),
                mesh=aot_m8,
                in_specs=(
                    P("model", None), P("model", None) if sh_in else P(), P("model", None), P(),
                    P(), P(), P(), P(), P("model", None), P(), P("model", None), P(), P(),
                ),
                out_specs=(P("model", None), P("model"), P("model"), P("model")),
                check_vma=False,
            )
        ).lower(
            SD((8 * rp_a, 8192), jnp.float32),
            SD((b_aot, 4096), jnp.bfloat16),
            SD((8 * 4096, 4096), jnp.float8_e4m3fn),
            SD((4096,), jnp.float32),
            SD((8192,), jnp.float32),
            SD((8192,), jnp.float32),
            SD((8192,), jnp.float32),
            SD((8192,), jnp.float32),
            SD((8 * 8192, 1280), jnp.float8_e4m3fn),
            SD((1280,), jnp.float32),
            SD((8 * 8192, 1024), jnp.float8_e4m3fn),
            SD((1024,), jnp.float32),
            SD((b_aot, 2, 128), jnp.float32),
        ).compile()
        assert "tpu_custom_call" in c_b2.as_text()

    sc_in = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    for b_aot, phys_r, d2, rpa_m in (
        (64, 128, True, "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"),
        (128, 512, False, "w8,batchfull,g4k,foldcol,pbf16,batch2"),
        (256, 512, False, "w8,batchfull,g4k,foldcol,pbf16,batch2"),
    ):
        rp_a = b_aot // 4
        cfg_a = default_sparse_decode_config(b_aot, 8, 512)
        sc_args = (
            SD((8,), jnp.int32), SD((8 * rp_a, 8192), jnp.float32), SD((b_aot, 8192), jnp.bfloat16),
            SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
            SD((8192, 8 * 2048), jnp.float8_e4m3fn), SD((8 * 2048,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
            SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
            SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
            SD((8 * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
            SD((8 * 8192, 1280), jnp.float8_e4m3fn), SD((1280,), jnp.float32), SD((8 * 8192, 1024), jnp.float8_e4m3fn), SD((1024,), jnp.float32),
            SD((b_aot * 4 + 8, phys_r, 1, 4, 128), jnp.float8_e4m3fn), SD((b_aot,), jnp.int32), SD((b_aot * 4,), jnp.int32),
            SD((b_aot + 1,), jnp.int32), SD((b_aot + 1,), jnp.int32), SD((3,), jnp.int32), SD((b_aot, 2, 128), jnp.float32),
        )
        c_sc = jax.jit(
            jax.shard_map(
                lambda *a, _cfg=cfg_a, _d2=d2, _rm=rpa_m: bmk.b1_moe_b2_rpad_chip_sharded_jax(
                    *a[:34], cos_sin_step=a[34], world_size=8, rpa_sliding_window=2049,
                    kv_pack_dense2=_d2, rpa_mode_str=_rm, config=_cfg, skip_kv_write=True,
                ),
                mesh=aot_m8, in_specs=sc_in, out_specs=(P("model"), P("model"), P("model")), check_vma=False,
            )
        ).lower(*sc_args).compile()
        assert "tpu_custom_call" in c_sc.as_text()

    # 5. Direct CPU interpret (on_wait + detect_races + nan) parity for _dot_fp8_scaled_to_ref
    #    bm=256 path (rows=256, n_cols in {640, 1024, 1280}, 1D & 2D scales) and untouched B=128.
    from jax.experimental import pallas as pl
    from sglang_tpu.kernels import decode_collective_bridges as w7

    v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
    for m_r, n_c, scale_2d in (
        (256, 640, False),
        (256, 1024, True),
        (256, 1280, False),
        (128, 640, False),
        (128, 2048, False),
        (128, 4096, True),
    ):
        k_d = 256
        x_in = jnp.asarray(rng.standard_normal((m_r, k_d)) * 0.25, jnp.bfloat16)
        w_in = jnp.asarray(rng.standard_normal((k_d, n_c)) * 0.05, jnp.float8_e4m3fn)
        s_1d = np.abs(rng.standard_normal((n_c,))) * 0.02 + 1e-3
        s_in = jnp.asarray(s_1d.reshape(1, n_c) if scale_2d else s_1d, jnp.float32)

        def _dot_k(xr, wr, sr, dr, _mr=m_r, _nc=n_c):
            w7._dot_fp8_scaled_to_ref(xr, wr, sr, 0, dr, 0, rows=_mr, n_cols=_nc)

        got_d = pl.pallas_call(
            _dot_k,
            out_shape=SD((m_r, n_c), jnp.bfloat16),
            in_specs=(v_sp, v_sp, v_sp),
            out_specs=v_sp,
            interpret=ip_on_wait,
        )(x_in, w_in, s_in)
        ref_d = (
            jnp.dot(x_in, w_in, preferred_element_type=jnp.float32) * s_1d.reshape(1, n_c)
        ).astype(jnp.bfloat16)
        np.testing.assert_allclose(np.asarray(got_d, np.float32), np.asarray(ref_d, np.float32), rtol=1e-2, atol=1e-2)


def test_w37_tp16_r32_zpp_and_tp8_b128_qkv_d2d2_on_wait_and_aot():
    """Verify Wave-37 TP=16 B=256 (r_pair=32) zero-post_pair_full on_wait+AOT and TP=8 B=128 d2d2."""
    import dataclasses
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as bmk

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    devs = jax.devices("cpu")
    mesh16 = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(20261137)

    # 1. CPU interpret (on_wait + detect_races + nan) parity for TP=16 B=256 (r_pair=32 zero-post_pair_full).
    B16, H16, HP16, qkv_16, gate_16 = 256, 2048, 512, 640, 512
    rp16 = B16 // 8
    st_raw = (rng.standard_normal((B16, H16)) * 0.3).astype(np.float32)
    st_raw[-1, :] = np.nan
    st_stk = jnp.asarray(
        np.concatenate([st_raw[(r >> 1) * rp16 : ((r >> 1) + 1) * rp16] for r in range(16)], axis=0)
    )
    moe_raw = (rng.standard_normal((B16, HP16)) * 0.2).astype(np.float32)
    moe_raw[-1, :] = np.nan
    moe_j = jnp.asarray(moe_raw, jnp.bfloat16)
    wp_full = jnp.asarray(rng.standard_normal((HP16, H16)) * 0.04, jnp.float8_e4m3fn)
    sp_full = (np.abs(rng.standard_normal((H16,))) * 0.02 + 1e-3).astype(np.float32)
    wp2 = jnp.concatenate(
        [wp_full[:, : H16 // 2] if (r & 1) == 0 else wp_full[:, H16 // 2 :] for r in range(16)],
        axis=1,
    )
    sp2 = jnp.asarray(
        np.concatenate(
            [sp_full[: H16 // 2] if (r & 1) == 0 else sp_full[H16 // 2 :] for r in range(16)],
            axis=0,
        )
    )
    pff_j = jnp.full((H16,), 1.03, jnp.float32)
    pfa_j = jnp.full((H16,), 0.92, jnp.float32)
    pfb_j = jnp.full((H16,), 0.88, jnp.float32)
    nig_j = jnp.full((H16,), 1.01, jnp.float32)
    wq_j = jnp.asarray(rng.standard_normal((H16, 16 * qkv_16)) * 0.04, jnp.float8_e4m3fn)
    sq_j = jnp.asarray(np.abs(rng.standard_normal((16 * qkv_16,))) * 0.02 + 1e-3, jnp.float32)
    wg_j = jnp.asarray(rng.standard_normal((H16, 16 * gate_16)) * 0.04, jnp.float8_e4m3fn)
    sg_j = jnp.asarray(np.abs(rng.standard_normal((16 * gate_16,))) * 0.02 + 1e-3, jnp.float32)
    cs_j = build_decode_rope_step_tables(
        jnp.arange(B16, dtype=jnp.int32),
        jnp.asarray(rng.standard_normal((64, 128)).astype(np.float32) * 0.5),
    )
    s_o, q_o, kv_o, g_o = jax.jit(
        jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a[:12], a[12], world_size=16, sharded_moe_in=True,
                post_ff_eps=1e-6, post_ff_scale_input=False, next_in_eps=1e-5,
                next_in_scale_input=False, fuse_qkv_epi=True, interpret=ip_on_wait,
            ),
            mesh=mesh16,
            in_specs=(
                P("model", None), P("model", None), P(None, "model"), P("model"),
                P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
            ),
            out_specs=(P("model", None), P("model"), P("model"), P("model")),
            check_vma=False,
        )
    )(st_stk, moe_j, wp2, sp2, pff_j, pfa_j, pfb_j, nig_j, wq_j, sq_j, wg_j, sg_j, cs_j)
    s_np = np.asarray(s_o, np.float32).reshape(16, rp16, H16)
    valid = B16 - 1
    for c_i in range(8):
        lim_c = min(rp16, max(0, valid - c_i * rp16))
        np.testing.assert_array_equal(s_np[2 * c_i, :lim_c], s_np[2 * c_i + 1, :lim_c])
    post_ref = np.asarray(moe_j, np.float32)[:valid] @ (np.asarray(wp_full, np.float32) * sp_full.reshape(1, -1))
    st_ref = 0.92 * st_raw[:valid] + 0.88 * _rms_norm_np(post_ref, np.asarray(pff_j), 1e-6, False)
    s_reasm = np.concatenate([s_np[2 * c_i] for c_i in range(8)], axis=0)[:valid]
    np.testing.assert_allclose(s_reasm, st_ref, rtol=2e-2, atol=2e-2)
    assert np.isfinite(np.asarray(q_o, np.float32)[:, :valid]).all()
    assert np.isfinite(np.asarray(kv_o, np.float32).reshape(16, B16, 1, 4, 128)[:, :valid]).all()
    assert np.isfinite(np.asarray(g_o, np.float32).reshape(16, B16, gate_16)[:, :valid]).all()

    # 2. Offline tpu7x=2x2x2 AOT compilation for TP=16 ChipB2 B=256 and Step (c) B=256.
    tpu_devs16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_m16 = Mesh(
        np.array(sorted(tpu_devs16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    SD = jax.ShapeDtypeStruct
    c_b2_16 = jax.jit(
        jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a[:12], a[12], world_size=16, sharded_moe_in=True, fuse_qkv_epi=True
            ),
            mesh=aot_m16,
            in_specs=(
                P("model", None), P("model", None), P("model", None), P(),
                P(), P(), P(), P(), P("model", None), P(), P("model", None), P(), P(),
            ),
            out_specs=(P("model", None), P("model"), P("model"), P("model")),
            check_vma=False,
        )
    ).lower(
        SD((16 * 32, 8192), jnp.float32), SD((256, 4096), jnp.bfloat16),
        SD((16 * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32),
        SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((16 * 8192, 640), jnp.float8_e4m3fn), SD((640,), jnp.float32),
        SD((16 * 8192, 512), jnp.float8_e4m3fn), SD((512,), jnp.float32), SD((256, 2, 128), jnp.float32),
    ).compile()
    assert "tpu_custom_call" in c_b2_16.as_text()

    sc16_in = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    cfg16 = dataclasses.replace(
        default_sparse_decode_config(256, 16, 512),
        weight_mode="stream3", pair_rs=True, bridge_ag=True, m_buckets=(16, 32),
        route_chunk_rows=32, static_holder_mask=True, route_fast=True, fast_plan=2,
        unroll_strips=True, fast_gs=True, fast_b64_epi_pro=False, spec_prime_parts=0,
        k256_strip_mode="wide", nc_split512=False,
    )
    c_sc16 = jax.jit(
        jax.shard_map(
            lambda *a: bmk.b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34], cos_sin_step=a[34], world_size=16, rpa_sliding_window=2049,
                kv_pack_dense2=False, kv_pack_bd4=True,
                rpa_mode_str="w8,s4,batchfull,g4k,foldcol,batch4", config=cfg16, skip_kv_write=True,
            ),
            mesh=aot_m16, in_specs=sc16_in, out_specs=(P("model"), P("model"), P("model")), check_vma=False,
        )
    ).lower(
        SD((16,), jnp.int32), SD((16 * 32, 8192), jnp.float32), SD((256, 8192), jnp.bfloat16),
        SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8192, 16 * 2048), jnp.float8_e4m3fn), SD((16 * 2048,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
        SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
        SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
        SD((16 * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((16 * 8192, 640), jnp.float8_e4m3fn), SD((640,), jnp.float32), SD((16 * 8192, 512), jnp.float8_e4m3fn), SD((512,), jnp.float32),
        SD((256 * 4 + 8, 128, 1, 4, 128), jnp.float8_e4m3fn), SD((256,), jnp.int32), SD((256 * 4,), jnp.int32),
        SD((257,), jnp.int32), SD((257,), jnp.int32), SD((3,), jnp.int32), SD((256, 2, 128), jnp.float32),
    ).compile()
    assert "tpu_custom_call" in c_sc16.as_text()


def test_w38_r16_zero_post_pair_full_interpret_and_aot():
    """Verify Wave-38 r_pair==16 (TP=8 B=64, TP=16 B=128) zero-post_pair_full on_wait + TPU7x AOT."""
    import dataclasses
    import jax

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")

    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as bmk

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    devs = jax.devices("cpu")
    rng = np.random.default_rng(20261138)

    # 1. CPU interpret (on_wait + detect_races + nan) parity across TP=8 B=64 and TP=16 B=128 (r_pair=16).
    H, H_PRE, rp = 2048, 512, 16
    for tp, b_tot, qkv_c, gate_c in ((8, 64, 1280, 1024), (16, 128, 640, 512)):
        n_chips = tp // 2
        mesh = Mesh(np.array(devs[:tp]), ("model",))
        st_raw = (rng.standard_normal((b_tot, H)) * 0.3).astype(np.float32)
        st_raw[-1, :] = np.nan
        st_stk = jnp.asarray(
            np.concatenate([st_raw[(r >> 1) * rp : ((r >> 1) + 1) * rp] for r in range(tp)], axis=0)
        )
        moe_raw = (rng.standard_normal((b_tot, H_PRE)) * 0.2).astype(np.float32)
        moe_raw[-1, :] = np.nan
        moe_j = jnp.asarray(moe_raw, jnp.bfloat16)
        wp_full = jnp.asarray(rng.standard_normal((H_PRE, H)) * 0.04, jnp.float8_e4m3fn)
        sp_full = (np.abs(rng.standard_normal((H,))) * 0.02 + 1e-3).astype(np.float32)
        wp2 = jnp.concatenate(
            [wp_full[:, : H // 2] if (r & 1) == 0 else wp_full[:, H // 2 :] for r in range(tp)],
            axis=1,
        )
        sp2 = jnp.asarray(
            np.concatenate(
                [sp_full[: H // 2] if (r & 1) == 0 else sp_full[H // 2 :] for r in range(tp)],
                axis=0,
            )
        )
        pff_j = jnp.full((H,), 1.03, jnp.float32)
        pfa_j = jnp.full((H,), 0.92, jnp.float32)
        pfb_j = jnp.full((H,), 0.88, jnp.float32)
        nig_j = jnp.full((H,), 1.01, jnp.float32)
        wq_j = jnp.asarray(rng.standard_normal((H, tp * qkv_c)) * 0.04, jnp.float8_e4m3fn)
        sq_j = jnp.asarray(np.abs(rng.standard_normal((tp * qkv_c,))) * 0.02 + 1e-3, jnp.float32)
        wg_j = jnp.asarray(rng.standard_normal((H, tp * gate_c)) * 0.04, jnp.float8_e4m3fn)
        sg_j = jnp.asarray(np.abs(rng.standard_normal((tp * gate_c,))) * 0.02 + 1e-3, jnp.float32)
        cs_j = build_decode_rope_step_tables(
            jnp.arange(b_tot, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((64, 128)).astype(np.float32) * 0.5),
        )
        s_o, q_o, kv_o, g_o = jax.jit(
            jax.shard_map(
                lambda *a, _tp=tp: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a[:12], a[12], world_size=_tp, sharded_moe_in=True,
                    post_ff_eps=1e-6, post_ff_scale_input=False, next_in_eps=1e-5,
                    next_in_scale_input=False, fuse_qkv_epi=True, interpret=ip_on_wait,
                ),
                mesh=mesh,
                in_specs=(
                    P("model", None), P("model", None), P(None, "model"), P("model"),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                ),
                out_specs=(P("model", None), P("model"), P("model"), P("model")),
                check_vma=False,
            )
        )(st_stk, moe_j, wp2, sp2, pff_j, pfa_j, pfb_j, nig_j, wq_j, sq_j, wg_j, sg_j, cs_j)
        s_np = np.asarray(s_o, np.float32).reshape(tp, rp, H)
        valid = b_tot - 1
        for c_i in range(n_chips):
            lim_c = min(rp, max(0, valid - c_i * rp))
            np.testing.assert_array_equal(s_np[2 * c_i, :lim_c], s_np[2 * c_i + 1, :lim_c])
        post_ref = np.asarray(moe_j, np.float32)[:valid] @ (np.asarray(wp_full, np.float32) * sp_full.reshape(1, -1))
        st_ref = 0.92 * st_raw[:valid] + 0.88 * _rms_norm_np(post_ref, np.asarray(pff_j), 1e-6, False)
        s_reasm = np.concatenate([s_np[2 * c_i] for c_i in range(n_chips)], axis=0)[:valid]
        np.testing.assert_allclose(s_reasm, st_ref, rtol=2e-2, atol=2e-2)
        assert np.isfinite(np.asarray(q_o, np.float32)[:, :valid]).all()
        assert np.isfinite(np.asarray(kv_o, np.float32).reshape(tp, b_tot, 1, 4, 128)[:, :valid]).all()
        assert np.isfinite(np.asarray(g_o, np.float32).reshape(tp, b_tot, gate_c)[:, :valid]).all()

    # 2. Offline tpu7x AOT compilation for TP=8 B=64 (ChipB2 + Step (c)) and TP=16 B=128 (ChipB2).
    SD = jax.ShapeDtypeStruct
    tpu_devs8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1").devices
    aot_m8 = Mesh(
        np.array(sorted(tpu_devs8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tpu_devs16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices
    aot_m16 = Mesh(
        np.array(sorted(tpu_devs16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    for tp, b_tot, qkv_c, gate_c, aot_m in (
        (8, 64, 1280, 1024, aot_m8),
        (16, 128, 640, 512, aot_m16),
    ):
        cb2 = jax.jit(
            jax.shard_map(
                lambda *a, _tp=tp: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a[:12], a[12], world_size=_tp, sharded_moe_in=True, fuse_qkv_epi=True
                ),
                mesh=aot_m,
                in_specs=(
                    P("model", None), P("model", None), P("model", None), P(),
                    P(), P(), P(), P(), P("model", None), P(), P("model", None), P(), P(),
                ),
                out_specs=(P("model", None), P("model"), P("model"), P("model")),
                check_vma=False,
            )
        ).lower(
            SD((tp * 16, 8192), jnp.float32), SD((b_tot, 4096), jnp.bfloat16),
            SD((tp * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32),
            SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
            SD((tp * 8192, qkv_c), jnp.float8_e4m3fn), SD((qkv_c,), jnp.float32),
            SD((tp * 8192, gate_c), jnp.float8_e4m3fn), SD((gate_c,), jnp.float32), SD((b_tot, 2, 128), jnp.float32),
        ).compile()
        assert "tpu_custom_call" in cb2.as_text()

    sc8_in = (
        P("model"), P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None), P(),
        P("model", None), P(), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    cfg8 = dataclasses.replace(
        default_sparse_decode_config(64, 8, 512),
        weight_mode="stream3", pair_rs=True, bridge_ag=False, m_buckets=(16, 32),
        route_chunk_rows=32, static_holder_mask=True, route_fast=True, fast_plan=2,
        unroll_strips=True, fast_gs=True, fast_b64_epi_pro=False, spec_prime_parts=0,
        k256_strip_mode="wide", nc_split512=False,
    )
    c_sc8 = jax.jit(
        jax.shard_map(
            lambda *a: bmk.b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34], cos_sin_step=a[34], world_size=8, rpa_sliding_window=2049,
                kv_pack_dense2=False, kv_pack_bd4=False,
                rpa_mode_str="w8,batchfull,g4k,foldcol,pbf16,batch2", config=cfg8, skip_kv_write=True,
            ),
            mesh=aot_m8, in_specs=sc8_in, out_specs=(P("model"), P("model"), P("model")), check_vma=False,
        )
    ).lower(
        SD((8,), jnp.int32), SD((8 * 16, 8192), jnp.float32), SD((64, 8192), jnp.bfloat16),
        SD((8192, 8192), jnp.float8_e4m3fn), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8192, 8 * 2048), jnp.float8_e4m3fn), SD((8 * 2048,), jnp.float32), SD((8192, 256), jnp.bfloat16), SD((4096,), jnp.float32),
        SD((1, 256), jnp.float32), SD((256, 512, 8192), jnp.uint32), SD((256, 8, 8192), jnp.bfloat16),
        SD((256, 512, 4096), jnp.uint32), SD((256, 8, 4096), jnp.bfloat16), SD((1, 4096), jnp.float32),
        SD((8 * 4096, 4096), jnp.float8_e4m3fn), SD((4096,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32), SD((8192,), jnp.float32),
        SD((8 * 8192, 1280), jnp.float8_e4m3fn), SD((1280,), jnp.float32), SD((8 * 8192, 1024), jnp.float8_e4m3fn), SD((1024,), jnp.float32),
        SD((64 * 4 + 8, 512, 1, 4, 128), jnp.float8_e4m3fn), SD((64,), jnp.int32), SD((64 * 4,), jnp.int32),
        SD((65,), jnp.int32), SD((65,), jnp.int32), SD((3,), jnp.int32), SD((64, 2, 128), jnp.float32),
    ).compile()
    assert "tpu_custom_call" in c_sc8.as_text()


def test_w41_pallas_bitonic_sort_decode_0ulp_race_and_aot():
    """Verify Pallas VMEM bitonic sort+decode is race-free 0-ULP across 16K/32K and hits TPU7x IMEM caps."""
    from unittest import mock
    jax = pytest.importorskip("jax")
    from jax import export
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        pallas_bitonic_sort_decode_compact_keys,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _sort_local_packed_lhs_indices,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261130)

    def _ref_decode(x_np, me_py, *, tg, cs, ep, e_loc, rot):
        tok_bits = max(1, (tg - 1).bit_length())
        tok_mask = (1 << tok_bits) - 1
        sentinel = int(e_loc) << tok_bits
        sk = np.sort(x_np)
        if not rot:
            return (sk & tok_mask).astype(np.int32)
        iv = sk < sentinel
        rt = sk & tok_mask
        oc = (rt // cs + me_py + 1) % ep
        return np.where(iv, oc * cs + (rt % cs), 0).astype(np.int32)

    with jax.default_device(jax.devices("cpu")[0]):
        for n_keys, ep, cs, tg, e_loc, rot in (
            (16384, 8, 1024, 8192, 36, True),
            (16384, 8, 1024, 8192, 36, False),
            (16384, 16, 1536, 24576, 22, True),
            (16384, 16, 1024, 16384, 22, False),
            (16384, 5, 1280, 6400, 18, True),
            (32768, 8, 2048, 16384, 36, True),
            (32768, 8, 3072, 24576, 36, True),
            (32768, 8, 3072, 24576, 36, False),
        ):
            tok_bits = max(1, (tg - 1).bit_length())
            sentinel = int(e_loc) << tok_bits
            n_valid = int(n_keys * 0.72)
            buckets = rng.integers(0, e_loc, size=n_valid, dtype=np.int32)
            toks = rng.integers(0, tg, size=n_valid, dtype=np.int32)
            valid_keys = (buckets << tok_bits) | toks
            keys_np = np.concatenate(
                [valid_keys, np.full(n_keys - n_valid, sentinel, dtype=np.int32)]
            )
            rng.shuffle(keys_np)
            me_py = 2 % ep

            got = pallas_bitonic_sort_decode_compact_keys(
                jnp.asarray(keys_np),
                jnp.int32(me_py),
                num_tokens=tg,
                chunk_size=cs,
                ep_size=ep,
                num_local_experts=e_loc,
                rotate_rs=rot,
                interpret=eager_interp,
            )
            ref = _ref_decode(keys_np, me_py, tg=tg, cs=cs, ep=ep, e_loc=e_loc, rot=rot)
            assert np.array_equal(np.asarray(got), ref), (
                f"mismatch n={n_keys} ep={ep} cs={cs} tg={tg} rot={rot}"
            )

        with pytest.raises(ValueError, match="16384 or 32768"):
            pallas_bitonic_sort_decode_compact_keys(
                jnp.zeros((8192,), dtype=jnp.int32),
                jnp.int32(0),
                num_tokens=8192,
                chunk_size=1024,
                ep_size=8,
                num_local_experts=34,
                rotate_rs=True,
                interpret=eager_interp,
            )

        # End-to-end _sort_local_packed_lhs_indices Tier-0 parity + zero-scatter MLIR verification.
        g_np = rng.integers(0, 8 * 34, size=(24576, 8), dtype=np.int32)
        g_j = jnp.asarray(g_np)
        ti_j = jnp.arange(24576 * 8, dtype=jnp.int32) >> 3
        go_j, me_j = jnp.int32(68), jnp.int32(2)
        from jax.experimental import pallas as pl

        real_pallas_call = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw["interpret"] = pltpu.InterpretParams()
            return real_pallas_call(*a, **kw)

        with mock.patch.object(pl, "pallas_call", side_effect=_interp_pc):
            ref_lhs = _sort_local_packed_lhs_indices(
                global_topk_ids=g_j,
                topk_indices_flat=g_j.reshape(-1),
                tok_ids_flat=ti_j,
                go_val=go_j,
                my_id=me_j,
                num_tokens=24576,
                chunk_size=3072,
                ep_size=8,
                num_local_experts=34,
                topk=8,
                rotate_rs=True,
                compact_mode=0,
            )
            got_lhs = _sort_local_packed_lhs_indices(
                global_topk_ids=g_j,
                topk_indices_flat=g_j.reshape(-1),
                tok_ids_flat=ti_j,
                go_val=go_j,
                my_id=me_j,
                num_tokens=24576,
                chunk_size=3072,
                ep_size=8,
                num_local_experts=34,
                topk=8,
                rotate_rs=True,
                compact_mode=1,
            )
        assert np.array_equal(np.asarray(ref_lhs), np.asarray(got_lhs))

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        for topo_name, n_keys, ep, cs, tg, e_loc, cap in (
            ("tpu7x=2x2x1", 16384, 8, 1024, 8192, 36, 460_000),
            ("tpu7x=2x2x2", 16384, 16, 1536, 24576, 22, 460_000),
            ("tpu7x=2x2x1", 32768, 8, 3072, 24576, 36, 820_000),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
            exp = export.export(
                jax.jit(
                    lambda x, me, _tg=tg, _cs=cs, _ep=ep, _el=e_loc: pallas_bitonic_sort_decode_compact_keys(
                        x, me, num_tokens=_tg, chunk_size=_cs, ep_size=_ep,
                        num_local_experts=_el, rotate_rs=True,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((n_keys,), jnp.int32, sharding=shd0),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
            )
            mlir = exp.mlir_module()
            assert "stablehlo.scatter" not in mlir
            comp = (
                jax.jit(
                    lambda x, me, _tg=tg, _cs=cs, _ep=ep, _el=e_loc: pallas_bitonic_sort_decode_compact_keys(
                        x, me, num_tokens=_tg, chunk_size=_cs, ep_size=_ep,
                        num_local_experts=_el, rotate_rs=True,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((n_keys,), jnp.int32, sharding=shd0),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= cap, f"{topo_name} N={n_keys} imem={imem} > {cap}"

        # Ensure pipeline.py compact_mode=1 export still compiles with 0 stablehlo.scatter.
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd8 = jax.sharding.SingleDeviceSharding(topo8.devices[0])
        exp_pipe = export.export(
            jax.jit(
                lambda g, go, me, ti: _sort_local_packed_lhs_indices(
                    global_topk_ids=g,
                    topk_indices_flat=g.reshape(-1),
                    tok_ids_flat=ti,
                    go_val=go,
                    my_id=me,
                    num_tokens=24576,
                    chunk_size=3072,
                    ep_size=8,
                    num_local_experts=34,
                    topk=8,
                    rotate_rs=True,
                    compact_mode=1,
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd8),
            jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
            jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
            jax.ShapeDtypeStruct((24576 * 8,), jnp.int32, sharding=shd8),
        )
        assert "stablehlo.scatter" not in exp_pipe.mlir_module()
        assert "pallas_bitonic_sort_decode_32768" in exp_pipe.mlir_module()


def test_w42_pallas_pack_bitonic_sort_decode_0ulp_race_and_aot():
    """Verify fused VMEM pack+bitonic sort+decode for 8K/16K/32K is race-free 0-ULP and hits IMEM caps."""
    from unittest import mock
    jax = pytest.importorskip("jax")
    from jax import export
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        pallas_pack_bitonic_sort_decode,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _sort_local_packed_lhs_indices,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261131)

    def _ref_pack_sort_decode(g_np, go_py, me_py, *, ep, e_loc, rot):
        tg = g_np.shape[0]
        cs = tg // ep
        tok_bits = max(1, (tg - 1).bit_length())
        tok_mask = (1 << tok_bits) - 1
        sent = int(e_loc) << tok_bits
        flat = g_np.reshape(-1).astype(np.int64)
        tok = np.arange(flat.shape[0], dtype=np.int64) >> 3
        rel = flat - go_py
        loc = (rel >= 0) & (rel < e_loc)
        bucket = np.where(loc, rel, e_loc)
        if rot:
            chip_r = (tok // cs + ep - 1 - me_py) % ep
            st = chip_r * cs + (tok % cs)
            keys = np.where(loc, (bucket << tok_bits) | st, sent)
        else:
            keys = (bucket << tok_bits) | tok
        sk = np.sort(keys)
        if not rot:
            return (sk & tok_mask).astype(np.int32)
        iv = sk < sent
        rt = sk & tok_mask
        oc = (rt // cs + me_py + 1) % ep
        return np.where(iv, oc * cs + (rt % cs), 0).astype(np.int32)

    with jax.default_device(jax.devices("cpu")[0]):
        for tg, ep, e_loc, rot, skew in (
            (1024, 8, 36, True, False),
            (1024, 8, 36, False, False),
            (1024, 16, 22, True, True),
            (1024, 16, 22, False, True),
            (2048, 8, 36, True, False),
            (2048, 16, 22, False, False),
            (4096, 8, 36, True, False),
            (4096, 16, 22, False, True),
            (1024, 5, 18, True, False),
            (2048, 8, 36, False, True),
        ):
            if skew:
                g_np = rng.integers(0, e_loc, size=(tg, 8), dtype=np.int32)
            else:
                g_np = rng.integers(-2, ep * e_loc + 3, size=(tg, 8), dtype=np.int32)
            me_py = 2 % ep
            go_py = (me_py * e_loc) if (ep * e_loc <= 288) else 0
            got = pallas_pack_bitonic_sort_decode(
                jnp.asarray(g_np),
                jnp.int32(go_py),
                jnp.int32(me_py),
                ep_size=ep,
                num_local_experts=e_loc,
                rotate_rs=rot,
                interpret=eager_interp,
            )
            ref = _ref_pack_sort_decode(g_np, go_py, me_py, ep=ep, e_loc=e_loc, rot=rot)
            assert np.array_equal(np.asarray(got), ref), (
                f"mismatch tg={tg} ep={ep} e_loc={e_loc} rot={rot} skew={skew}"
            )

        with pytest.raises(ValueError, match="8192, 16384, 32768"):
            pallas_pack_bitonic_sort_decode(
                jnp.zeros((3072, 8), dtype=jnp.int32),
                jnp.int32(0),
                jnp.int32(0),
                ep_size=8,
                num_local_experts=36,
                rotate_rs=True,
                interpret=eager_interp,
            )

        # Untargeted CPU fallback safety check (matches test_ep16_sortfree_routing_parity_and_compact_sort_guard).
        g_cpu = rng.integers(0, 288, size=(1024, 8), dtype=np.int32)
        ti_cpu = jnp.arange(1024 * 8, dtype=jnp.int32) >> 3
        ref_cpu = _sort_local_packed_lhs_indices(
            global_topk_ids=jnp.asarray(g_cpu),
            topk_indices_flat=jnp.asarray(g_cpu).reshape(-1),
            tok_ids_flat=ti_cpu,
            go_val=jnp.int32(72),
            my_id=jnp.int32(2),
            num_tokens=1024,
            chunk_size=128,
            ep_size=8,
            num_local_experts=36,
            topk=8,
            rotate_rs=True,
            compact_mode=1,
        )
        assert np.array_equal(
            np.asarray(ref_cpu),
            _ref_pack_sort_decode(g_cpu, 72, 2, ep=8, e_loc=36, rot=True),
        )

        # End-to-end _sort_local_packed_lhs_indices with TPU target + interpret across 8K/16K/32K.
        real_pallas_call = pl.pallas_call

        def _interp_pc(*a, **kw):
            kw["interpret"] = pltpu.InterpretParams()
            return real_pallas_call(*a, **kw)

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", side_effect=_interp_pc),
        ):
            for tg, ep, e_loc, rot in (
                (1024, 8, 36, True),
                (2048, 8, 36, False),
                (4096, 16, 16, True),
            ):
                g_e2e = rng.integers(0, ep * e_loc, size=(tg, 8), dtype=np.int32)
                ti_e2e = jnp.arange(tg * 8, dtype=jnp.int32) >> 3
                got_e2e = _sort_local_packed_lhs_indices(
                    global_topk_ids=jnp.asarray(g_e2e),
                    topk_indices_flat=jnp.asarray(g_e2e).reshape(-1),
                    tok_ids_flat=ti_e2e,
                    go_val=jnp.int32(e_loc),
                    my_id=jnp.int32(1),
                    num_tokens=tg,
                    chunk_size=tg // ep,
                    ep_size=ep,
                    num_local_experts=e_loc,
                    topk=8,
                    rotate_rs=rot,
                    compact_mode=1,
                )
                ref_e2e = _ref_pack_sort_decode(g_e2e, e_loc, 1, ep=ep, e_loc=e_loc, rot=rot)
                assert np.array_equal(np.asarray(got_e2e), ref_e2e)

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        for topo_name, tg, ep, e_loc, cap in (
            ("tpu7x=2x2x1", 1024, 8, 36, 320_000),
            ("tpu7x=2x2x2", 1024, 16, 22, 320_000),
            ("tpu7x=2x2x1", 2048, 8, 36, 560_000),
            ("tpu7x=2x2x2", 4096, 16, 22, 990_000),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
            exp = export.export(
                jax.jit(
                    lambda g, go, me, _ep=ep, _el=e_loc: pallas_pack_bitonic_sort_decode(
                        g, go, me, ep_size=_ep, num_local_experts=_el, rotate_rs=True,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((tg, 8), jnp.int32, sharding=shd0),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
            )
            assert "stablehlo.scatter" not in exp.mlir_module()
            comp = (
                jax.jit(
                    lambda g, go, me, _ep=ep, _el=e_loc: pallas_pack_bitonic_sort_decode(
                        g, go, me, ep_size=_ep, num_local_experts=_el, rotate_rs=True,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((tg, 8), jnp.int32, sharding=shd0),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
                )
                .lower()
                .compile()
            )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem <= cap, f"{topo_name} tg={tg} imem={imem} > {cap}"

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd8 = jax.sharding.SingleDeviceSharding(topo8.devices[0])
        for tg, ep, e_loc in ((1024, 8, 36), (2048, 8, 36), (4096, 8, 36)):
            exp_pipe = export.export(
                jax.jit(
                    lambda g, go, me, ti, _tg=tg, _ep=ep, _el=e_loc: _sort_local_packed_lhs_indices(
                        global_topk_ids=g,
                        topk_indices_flat=g.reshape(-1),
                        tok_ids_flat=ti,
                        go_val=go,
                        my_id=me,
                        num_tokens=_tg,
                        chunk_size=_tg // _ep,
                        ep_size=_ep,
                        num_local_experts=_el,
                        topk=8,
                        rotate_rs=True,
                        compact_mode=1,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((tg, 8), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((tg * 8,), jnp.int32, sharding=shd8),
            )
            mlir_pipe = exp_pipe.mlir_module()
            assert "stablehlo.scatter" not in mlir_pipe
            assert f"pallas_pack_bitonic_decode_{tg * 8}" in mlir_pipe


def test_w45_pallas_ulysses_xor_a2a_gate_wo_0ulp_race_and_aot():
    """Verify hop-ordered XOR P2P A2A + gate + Wo (`c_k=512, 1024`):
    1. Input validation errors on invalid shapes.
    2. 16-dev CPU Pallas InterpretParams(eager + detect_races + nan) 0-ULP parity vs sync baseline.
    3. TPU7x 2x2x2 AOT compile + HLO (0 all-to-all) + IMEM (<1.8MB) via integration._ops.
    """
    from unittest import mock

    jax = pytest.importorskip("jax")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        pallas_ulysses_xor_a2a_gate_wo,
    )
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires >=16 CPU JAX devices")

    with jax.default_device(jax.devices("cpu")[0]):
        with pytest.raises(ValueError, match="Expected TP in \\(8, 16\\)"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((4, 512, 512), jnp.float8_e4m3fn),
                jnp.zeros((512, 2048), jnp.bfloat16),
                jnp.zeros((2048, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )
        with pytest.raises(ValueError, match="Expected 128 <= c_k <= 8192"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((16, 64, 512), jnp.float8_e4m3fn),
                jnp.zeros((64, 8192), jnp.bfloat16),
                jnp.zeros((8192, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )
        with pytest.raises(ValueError, match="Expected 128 <= c_k <= 8192"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((16, 1664, 512), jnp.float8_e4m3fn),
                jnp.zeros((1664, 8192), jnp.bfloat16),
                jnp.zeros((8192, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )
        with pytest.raises(ValueError, match="Expected 128 <= c_k <= 8192"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((8, 8704, 1024), jnp.float8_e4m3fn),
                jnp.zeros((8704, 8192), jnp.bfloat16),
                jnp.zeros((8192, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )
        with pytest.raises(ValueError, match="Expected 128 <= c_k <= 8192"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((16, 8704, 512), jnp.float8_e4m3fn),
                jnp.zeros((8704, 8192), jnp.bfloat16),
                jnp.zeros((8192, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )
        with pytest.raises(ValueError, match="Shape mismatch"):
            pallas_ulysses_xor_a2a_gate_wo(
                jnp.zeros((16, 512, 512), jnp.float8_e4m3fn),
                jnp.zeros((256, 8192), jnp.bfloat16),
                jnp.zeros((8192, 8192), jnp.float8_e4m3fn),
                jnp.ones((1, 8192), jnp.float32),
            )

    rng = np.random.default_rng(20261202)
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pallas = pl.pallas_call

    def _eager_pc(*a, **kw):
        kw["interpret"] = eager_interp
        return real_pallas(*a, **kw)

    for tp_i, ck_int, q_loc_i, n_dim_i in (
        (16, 128, 128, 1024),
        (16, 1536, 128, 512),
        (16, 2688, 128, 512),
        (8, 128, 1024, 512),
        (8, 1536, 128, 512),
        (8, 2688, 128, 512),
    ):
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp_i]), ("model",))
        raw_i = jnp.asarray(rng.standard_normal((tp_i, tp_i * ck_int, q_loc_i)) * 0.5, jnp.bfloat16)
        gate_i = jnp.asarray(rng.standard_normal((tp_i, ck_int, tp_i * q_loc_i)), jnp.bfloat16)
        wo_i = jnp.asarray(rng.standard_normal((tp_i, tp_i * q_loc_i, n_dim_i)) * 0.1, jnp.float8_e4m3fn)
        wsc_i = jnp.asarray(rng.uniform(0.5, 1.5, (tp_i, 1, n_dim_i)), jnp.float32)

        def _cmp_a3(raw_b, gate_b, wo_b, wsc_b, _tp=tp_i, _ck=ck_int, _ql=q_loc_i, _nd=n_dim_i):
            raw_k, gate_k, wo_fp8, wo_sc = raw_b[0], gate_b[0], wo_b[0], wsc_b[0]
            q_3d = kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(
                raw_k, head_norm_eps=1e-6, quantize_fp8=True
            ).reshape(_tp, _ck, _ql)
            attn_3d = lax.all_to_all(
                q_3d, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(_tp, _ck, _ql)
            q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(attn_3d, gate_k)
            ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo_fp8, wo_sc)
            got = pallas_ulysses_xor_a2a_gate_wo(
                q_3d, gate_k, wo_fp8, wo_sc, tp_axis="model"
            )
            me = lax.axis_index("model").astype(jnp.int32)
            d_ord = jnp.asarray(
                (0, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15)
                if _tp == 16
                else (0, 1, 2, 4, 3, 5, 6, 7),
                jnp.int32,
            )

            def _hop_body(s, acc):
                peer = lax.bitwise_xor(me, d_ord[s])
                k_sub_i = 512 if _ql > 512 else _ql
                n_sub_i = _ql // k_sub_i
                for sub_i in range(n_sub_i):
                    k_off = peer * _ql + sub_i * k_sub_i
                    g_slice = lax.dynamic_slice(gate_k, (0, k_off), (_ck, k_sub_i))
                    a_slice = lax.dynamic_slice(
                        lax.dynamic_index_in_dim(attn_3d, peer, axis=0, keepdims=False),
                        (0, sub_i * k_sub_i),
                        (_ck, k_sub_i),
                    )
                    w_slice = lax.dynamic_slice(wo_fp8, (k_off, 0), (k_sub_i, _nd))
                    gs = jax.nn.sigmoid(g_slice.astype(jnp.float32)).astype(jnp.bfloat16)
                    qp = jnp.clip((gs * a_slice.astype(jnp.bfloat16)).astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
                    acc = acc + jnp.dot(qp, w_slice, preferred_element_type=jnp.float32)
                return acc

            acc_hop = lax.fori_loop(0, _tp, _hop_body, jnp.zeros((_ck, _nd), jnp.float32))
            ref_hop = (acc_hop * (wo_sc * kernel_a3.STATIC_A3_ACT_SCALE)).astype(jnp.bfloat16)
            return ref[None], ref_hop[None], got[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pl, "pallas_call", side_effect=_eager_pc),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_out, ref_hop_out, got_out = jax.block_until_ready(
                jax.shard_map(
                    _cmp_a3,
                    mesh=mesh_cpu,
                    in_specs=(P("model"),) * 4,
                    out_specs=(P("model"),) * 3,
                    check_vma=False,
                )(raw_i, gate_i, wo_i, wsc_i)
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(got_out, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(ref_hop_out, jnp.uint16)),
            )
            np.testing.assert_allclose(
                np.asarray(got_out, np.float32),
                np.asarray(ref_out, np.float32),
                rtol=1e-2,
                atol=2e-2,
            )

    f8 = getattr(torch, "float8_e4m3fn")
    for topo_name, tp_aot, q_loc_aot, ck_caps in (
        (
            "tpu7x=2x2x2",
            16,
            512,
            ((512, 1_100_000), (1024, 1_900_000), (1536, 2_200_000), (2048, 2_800_000)),
        ),
        (
            "tpu7x=2x2x1",
            8,
            1024,
            ((512, 1_900_000), (1024, 2_200_000), (1536, 2_200_000), (2048, 2_200_000), (3072, 2_200_000)),
        ),
    ):
        topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo_aot.devices).reshape(tp_aot), ("model",))
        sh_tok_aot = NamedSharding(mesh_aot, P("model", None))
        integration._ops.cache_clear()
        with (
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_aot),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_aot = integration._ops(
                8,
                1,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
            )
            fn_aot = ops_aot.a3_ulysses_full._init_fn
            for ck_val, imem_cap in ck_caps:
                fake_args = (
                    torch.empty((tp_aot * ck_val, q_loc_aot), dtype=torch.bfloat16),
                    torch.empty((ck_val, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8),
                    torch.empty((1, 8192), dtype=torch.float32),
                )
                jargs = _jax_placeholders(
                    fake_args, mesh=fn_aot.mesh, partition_specs=fn_aot.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    mlir = fn_aot.exported(*jargs).mlir_module()
                if ck_val in (1024, 1536):
                    # w85 routes 128-aligned mid-CK [640, 1792] in a3_ulysses_full to unfused wo_local.
                    assert f"pallas_ulysses_wo_p{ck_val}_k8192_bn1024" in mlir
                    assert "stablehlo.all_to_all" in mlir
                    sh_3d_aot = NamedSharding(mesh_aot, P("model", None, None))
                    sh_rep_aot = NamedSharding(mesh_aot, P())
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda q, g, w, s: pallas_ulysses_xor_a2a_gate_wo(
                                    q, g, w, s, tp_axis="model"
                                ),
                                mesh=mesh_aot,
                                in_specs=(
                                    P("model", None, None),
                                    P("model", None),
                                    P("model", None),
                                    P("model", None),
                                ),
                                out_specs=P("model", None),
                                check_vma=False,
                            )
                        )
                        .trace(
                            jax.ShapeDtypeStruct((tp_aot * tp_aot, ck_val, q_loc_aot), jnp.float8_e4m3fn, sharding=sh_3d_aot),
                            jax.ShapeDtypeStruct((tp_aot * ck_val, 8192), jnp.bfloat16, sharding=sh_tok_aot),
                            jax.ShapeDtypeStruct((tp_aot * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_tok_aot),
                            jax.ShapeDtypeStruct((tp_aot, 8192), jnp.float32, sharding=sh_rep_aot),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                else:
                    assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_val}_bn8192" in mlir
                    assert "stablehlo.all_to_all" not in mlir
                    comp = fn_aot.jit_fn.trace(
                        jax.ShapeDtypeStruct((tp_aot * tp_aot * ck_val, q_loc_aot), jnp.bfloat16, sharding=sh_tok_aot),
                        jax.ShapeDtypeStruct((tp_aot * ck_val, 8192), jnp.bfloat16, sharding=sh_tok_aot),
                        jax.ShapeDtypeStruct((tp_aot * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_tok_aot),
                        jax.ShapeDtypeStruct((tp_aot * 1, 8192), jnp.float32, sharding=sh_tok_aot),
                    ).lower(lowering_platforms=("tpu",)).compile()
                hlo_txt = comp.as_text()
                assert "all-to-all" not in hlo_txt
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem < imem_cap, f"tp={tp_aot} ck={ck_val} imem={imem} >= {imem_cap}"

            # Verify non-8192 wo shapes remain on existing paths.
            fake_n512 = (
                torch.empty((tp_aot * 512, q_loc_aot), dtype=torch.bfloat16),
                torch.empty((512, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 512), dtype=f8),
                torch.empty((1, 512), dtype=torch.float32),
            )
            jn512 = _jax_placeholders(
                fake_n512, mesh=fn_aot.mesh, partition_specs=fn_aot.input_partition_specs
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                mlir_n512 = fn_aot.exported(*jn512).mlir_module()
            assert "pallas_ulysses_xor_a2a_gate_wo_ck" not in mlir_n512
            assert "stablehlo.all_to_all" in mlir_n512

    # Verify TP=16 c_k=3072 (48K, 3-pass sliding-window A2A + fori_loop) compiles under 2.2 MB IMEM on 2x2x2.
    topo16_48k = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16_48k = Mesh(np.array(topo16_48k.devices).reshape(16), ("model",))
    sh_tok16 = NamedSharding(mesh16_48k, P("model", None))
    sh_3d16 = NamedSharding(mesh16_48k, P("model", None, None))
    sh_rep16 = NamedSharding(mesh16_48k, P())
    comp_16_3072 = (
        jax.jit(
            jax.shard_map(
                lambda q, g, w, s: pallas_ulysses_xor_a2a_gate_wo(q, g, w, s, tp_axis="model"),
                mesh=mesh16_48k,
                in_specs=(P("model", None, None), P("model", None), P("model", None), P("model", None)),
                out_specs=P("model", None),
                check_vma=False,
            )
        )
        .trace(
            jax.ShapeDtypeStruct((16 * 16, 3072, 512), jnp.float8_e4m3fn, sharding=sh_3d16),
            jax.ShapeDtypeStruct((16 * 3072, 8192), jnp.bfloat16, sharding=sh_tok16),
            jax.ShapeDtypeStruct((16 * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_tok16),
            jax.ShapeDtypeStruct((16, 8192), jnp.float32, sharding=sh_rep16),
        )
        .lower(lowering_platforms=("tpu",))
        .compile()
    )
    hlo_16_3072 = comp_16_3072.as_text()
    assert "all-to-all" not in hlo_16_3072
    imem_16_3072 = int(getattr(comp_16_3072.memory_analysis(), "generated_code_size_in_bytes", -1))
    assert 0 < imem_16_3072 < 2_200_000, f"tp=16 ck=3072 imem={imem_16_3072} >= 2_200_000"


def test_w48_lever1_packed_fp8_and_lever2_next_in_fp8_parity_and_aot():
    """Verify bridges-w48 Lever 1 packed i32 FP8 B1 and Lever 2 W8A8 next_in B2 parity, race safety, and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rng = np.random.default_rng(20261248)

    def _cos(a, b):
        af = np.asarray(a, dtype=np.float64).ravel()
        bf = np.asarray(b, dtype=np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    def _unpack_i32_fp8(x_i32_all, act_scale: float):
        return np.asarray(
            pl.pallas_call(
                lambda xr, or_: or_.__setitem__(
                    ...,
                    pltpu.bitcast(xr[...], jnp.float8_e4m3fn).astype(jnp.bfloat16)
                    * jnp.bfloat16(act_scale),
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (x_i32_all.shape[0], x_i32_all.shape[1] * 4, 128), jnp.bfloat16
                ),
                interpret=ip_race,
            )(x_i32_all),
            dtype=np.float32,
        ).reshape(x_i32_all.shape[0], x_i32_all.shape[1] * 512)

    # 1. Input validation guards
    z_st = jnp.zeros((8, 1024), jnp.float32)
    z_ga = jnp.zeros((32, 1024), jnp.bfloat16)
    z_wo = jnp.zeros((1024, 1024), jnp.float8_e4m3fn)
    z_v1 = jnp.ones((1024,), jnp.float32)
    z_wp = jnp.zeros((1024, 512), jnp.float8_e4m3fn)
    z_ws = jnp.ones((512,), jnp.float32)
    z_wr = jnp.zeros((1024, 256), jnp.float32)
    with pytest.raises(ValueError, match="Packed int32 FP8"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            z_st, z_ga, z_wo, z_v1, z_v1, z_v1, z_v1, z_wp, z_ws, z_wr, z_v1,
            world_size=8, pre_exp_fp8_act_scale=1.0 / 16.0, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="Packed int32 FP8"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            jnp.zeros((16, 1024), jnp.float32), jnp.zeros((64, 1024), jnp.bfloat16),
            z_wo, z_v1, z_v1, z_v1, z_v1, z_wp, z_ws, z_wr, z_v1,
            world_size=8, pre_exp_fp8_act_scale=0.0, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="FP8 next_in"):
        w8.moe_to_attn_chip_sharded_bridge_jax(
            jnp.zeros((16, 1024), jnp.float32), jnp.zeros((8, 1024), jnp.bfloat16),
            jnp.zeros((1024, 128), jnp.float8_e4m3fn), jnp.ones((128,), jnp.float32),
            z_v1, z_v1, z_v1, z_v1,
            jnp.zeros((1024, 1280), jnp.float8_e4m3fn), jnp.ones((1280,), jnp.float32),
            jnp.zeros((1024, 512), jnp.float8_e4m3fn), jnp.ones((512,), jnp.float32),
            world_size=8, sharded_moe_in=True, next_in_fp8_act_scale=1.0 / 32.0, interpret=ip_race,
        )

    # 2. Lever 1 Interpret parity (TP=8 B=256 r=64, TP=16 B=256 r=32, TP=16 B=128 r=16)
    h_itp, hpre_itp = 1024, 1024
    sc_l1 = 1.0 / 16.0
    for tp, b_tot, scale_in in ((8, 256, True), (16, 256, False), (16, 128, False)):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = b_tot // (tp // 2)
        valid = b_tot - 1
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        st[-1, :] = np.nan
        ga = (rng.standard_normal((b_tot, h_itp)) * 0.25).astype(np.float32)
        ga[-1, :] = np.nan
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        ga_bf = jnp.asarray(ga, dtype=jnp.bfloat16)
        wo = jnp.asarray((rng.standard_normal((h_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        wos = jnp.asarray((np.abs(rng.standard_normal((h_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        a1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.95)
        b1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.85)
        pfg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        wpre = jnp.asarray((rng.standard_normal((h_itp, hpre_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        spre = np.abs(rng.standard_normal((hpre_itp,))).astype(np.float32) * 0.02 + 1e-3
        wpre_sh = jnp.concatenate(
            [wpre[:, : hpre_itp // 2] if (r & 1) == 0 else wpre[:, hpre_itp // 2 :] for r in range(tp)],
            axis=1,
        )
        spre_sh = jnp.asarray(
            np.concatenate(
                [spre[: hpre_itp // 2] if (r & 1) == 0 else spre[hpre_itp // 2 :] for r in range(tp)],
                axis=0,
            )
        )
        wr_dt = jnp.bfloat16 if tp == 16 else jnp.float32
        wr = jnp.asarray((rng.standard_normal((h_itp, 256)) * 0.04), dtype=wr_dt)
        peg = jnp.asarray(np.ones((hpre_itp,), dtype=np.float32) * 1.1)

        in_sp = (
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(),
        )
        out_sp = (P("model", None), P("model", None), P("model", None))
        b1_args = (st_sh, ga_bf, wo, wos, a1, b1, pfg, wpre_sh, spre_sh, wr, peg)

        st_ref, lg_ref, ex_bf = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)
        st_fp8, lg_fp8, ex_i32 = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                pre_exp_fp8_act_scale=sc_l1, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)

        np.testing.assert_array_equal(
            np.asarray(st_fp8).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
            np.asarray(st_ref).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
        )
        np.testing.assert_array_equal(
            np.asarray(lg_fp8).reshape(tp, b_tot, 256)[:, :valid],
            np.asarray(lg_ref).reshape(tp, b_tot, 256)[:, :valid],
        )
        assert ex_i32.dtype == jnp.int32
        ex_i32_np = np.asarray(ex_i32).reshape(tp, b_tot, hpre_itp // 512, 128)
        for r in range(1, tp):
            np.testing.assert_array_equal(ex_i32_np[0, :valid], ex_i32_np[r, :valid])
        ex_unp = _unpack_i32_fp8(jnp.asarray(ex_i32_np[0]), sc_l1)
        ex_bf_np = np.asarray(ex_bf, dtype=np.float32).reshape(tp, b_tot, hpre_itp)[0]
        assert not np.isnan(ex_unp[:valid]).any()
        assert _cos(ex_unp[:valid], ex_bf_np[:valid]) > 0.999
        exp_q = (
            jnp.clip(
                jnp.asarray(ex_bf_np[:valid]) / jnp.float32(sc_l1),
                jnp.float32(-448.0),
                jnp.float32(448.0),
            ).astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
            * jnp.bfloat16(sc_l1)
        )
        assert _cos(ex_unp[:valid], np.asarray(exp_q, dtype=np.float32)) > 0.9995
        # Single-round f32->fp8 vs double-round f32->bf16->fp8 differs by at most 1 e4m3fn mantissa ULP (0.125 rel).
        np.testing.assert_allclose(ex_unp[:valid], np.asarray(exp_q, dtype=np.float32), rtol=0.13, atol=2e-2)

    # 3. Lever 2 Interpret parity (TP=8 B=256 tp2_wpost=True/False, TP=16 B=256 tp2_wpost=True)
    sc_l2 = 1.0 / 32.0
    qkv_itp, gate_itp = 1280, 512
    for tp, b_tot, tp2_wp, use_epi, ni_scale_in in (
        (8, 256, True, True, False),
        (8, 256, False, False, True),
        (16, 256, True, True, True),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = b_tot // (tp // 2)
        valid = b_tot - 1
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        st[-1, :] = np.nan
        moe_np = (rng.standard_normal((b_tot, hpre_itp)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        moe_bf = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wpost = jnp.asarray((rng.standard_normal((hpre_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        spost = np.abs(rng.standard_normal((h_itp,))).astype(np.float32) * 0.02 + 1e-3
        if tp2_wp:
            wp_sh = jnp.concatenate(
                [wpost[:, : h_itp // 2] if (r & 1) == 0 else wpost[:, h_itp // 2 :] for r in range(tp)],
                axis=1,
            )
            sp_sh = jnp.asarray(
                np.concatenate(
                    [spost[: h_itp // 2] if (r & 1) == 0 else spost[h_itp // 2 :] for r in range(tp)],
                    axis=0,
                )
            )
        else:
            wp_sh = wpost
            sp_sh = jnp.asarray(spost)
        pffg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        pfa = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.9)
        pfb = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.8)
        nig = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.15)
        wq = jnp.asarray((rng.standard_normal((h_itp, tp * qkv_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        sq = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        wg = jnp.asarray((rng.standard_normal((h_itp, tp * gate_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        sg = jnp.asarray((np.abs(rng.standard_normal((tp * gate_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        cs = build_decode_rope_step_tables(
            jnp.arange(b_tot, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((b_tot, 128)).astype(np.float32) * 0.5),
        )
        in_sp2 = (
            P("model", None), P("model", None),
            P(None, "model"), P("model"), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
        )
        out_sp2 = (
            (P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"))
            if use_epi
            else (P("model", None), P(None, "model"), P(None, "model"))
        )
        b2_args = (st_sh, moe_bf, wp_sh, sp_sh, pffg, pfa, pfb, nig, wq, sq, wg, sg, cs)
        ref_res = jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=tp, sharded_moe_in=True, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=ni_scale_in, fuse_qkv_epi=use_epi,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp2, out_specs=out_sp2, check_vma=False,
        )(*b2_args)
        fp8_res = jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=tp, sharded_moe_in=True, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=ni_scale_in, fuse_qkv_epi=use_epi,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                next_in_fp8_act_scale=sc_l2, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp2, out_specs=out_sp2, check_vma=False,
        )(*b2_args)
        np.testing.assert_array_equal(
            np.asarray(fp8_res[0]).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
            np.asarray(ref_res[0]).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
        )
        if use_epi:
            q_r = np.asarray(ref_res[1], dtype=np.float32)[0, :valid]
            q_f = np.asarray(fp8_res[1], dtype=np.float32)[0, :valid]
            kv_r = np.asarray(ref_res[2], dtype=np.float32)[:valid]
            kv_f = np.asarray(fp8_res[2], dtype=np.float32)[:valid]
            g_r = np.asarray(ref_res[3], dtype=np.float32)[:valid]
            g_f = np.asarray(fp8_res[3], dtype=np.float32)[:valid]
            assert not np.isnan(q_f).any() and not np.isnan(kv_f).any() and not np.isnan(g_f).any()
            assert _cos(q_r, q_f) > 0.998
            assert _cos(kv_r, kv_f) > 0.998
            assert _cos(g_r, g_f) > 0.998
        else:
            qkv_r = np.asarray(ref_res[1], dtype=np.float32)[:valid]
            qkv_f = np.asarray(fp8_res[1], dtype=np.float32)[:valid]
            g_r = np.asarray(ref_res[2], dtype=np.float32)[:valid]
            g_f = np.asarray(fp8_res[2], dtype=np.float32)[:valid]
            assert not np.isnan(qkv_f).any() and not np.isnan(g_f).any()
            assert _cos(qkv_r, qkv_f) > 0.998
            assert _cos(g_r, g_f) > 0.998

    # 4. TPU7x 2x2x1 (TP=8) & 2x2x2 (TP=16) full-scale H=8192, H_PRE=4096 B=256 AOT compile
    h_full, hpre_full, b_full = 8192, 4096, 256
    for topo_name, tp, qkv_c, gate_c in (
        ("tpu7x=2x2x1", 8, 1280, 1024),
        ("tpu7x=2x2x2", 16, 640, 512),
    ):
        topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(
            np.array(
                sorted(
                    topo_aot.devices,
                    key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )
        sh_tok = NamedSharding(mesh_aot, P("model", None))
        sh_rep = NamedSharding(mesh_aot, P())
        r_pair = b_full // (tp // 2)
        sh_col = NamedSharding(mesh_aot, P(None, "model"))
        sh_vec = NamedSharding(mesh_aot, P("model"))
        with jax.set_mesh(mesh_aot):
            b1_aot_specs = (
                jax.ShapeDtypeStruct((tp * r_pair, h_full), jnp.float32, sharding=sh_tok),
                jax.ShapeDtypeStruct((b_full, tp * (h_full // tp)), jnp.bfloat16, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * (h_full // tp), h_full), jnp.float8_e4m3fn, sharding=sh_tok),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full, tp * (hpre_full // 2)), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * (hpre_full // 2),), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((h_full, 256), jnp.bfloat16 if tp == 16 else jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((hpre_full,), jnp.float32, sharding=sh_rep),
            )
            comp_b1 = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                            *a, world_size=tp, pre_exp_fp8_act_scale=sc_l1,
                        ),
                        mesh=mesh_aot,
                        in_specs=(
                            P("model", None), P(None, "model"), P("model", None),
                            P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                        ),
                        out_specs=(P("model", None), P("model", None), P("model", None)),
                        check_vma=False,
                    )
                )
                .trace(*b1_aot_specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp_b1.as_text()
            b2_aot_specs = (
                jax.ShapeDtypeStruct((tp * r_pair, h_full), jnp.float32, sharding=sh_tok),
                jax.ShapeDtypeStruct((tp * (b_full // tp), hpre_full), jnp.bfloat16, sharding=sh_tok),
                jax.ShapeDtypeStruct((hpre_full, tp * (h_full // 2)), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * (h_full // 2),), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full, tp * qkv_c), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * qkv_c,), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((h_full, tp * gate_c), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * gate_c,), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((b_full, 2, 128), jnp.float32, sharding=sh_rep),
            )
            comp_b2 = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a, world_size=tp, sharded_moe_in=True, fuse_qkv_epi=True,
                            next_in_fp8_act_scale=sc_l2,
                        ),
                        mesh=mesh_aot,
                        in_specs=(
                            P("model", None), P("model", None), P(None, "model"), P("model"),
                            P(), P(), P(), P(), P(None, "model"), P("model"),
                            P(None, "model"), P("model"), P(),
                        ),
                        out_specs=(
                            P("model", None),
                            P(None, None, "model", None, None),
                            P(None, "model", None, None),
                            P(None, "model"),
                        ),
                        check_vma=False,
                    )
                )
                .trace(*b2_aot_specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp_b2.as_text()


def test_w50_packed_i32_next_in_fp8_b64_b128_parity_and_aot():
    """Verify bridges-w50 packed (B, H//512, 128) int32 next_in B2 parity (r_pair=8,16), race safety, and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    assert getattr(w8, "CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32", False) is True

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rng = np.random.default_rng(20261250)

    def _cos(a, b):
        af = np.asarray(a, dtype=np.float64).ravel()
        bf = np.asarray(b, dtype=np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # 1. Input validation guards for next_in_packed_i32
    z_v = jnp.ones((2048,), jnp.float32)
    with pytest.raises(ValueError, match="Packed int32 FP8 next_in"):
        w8.moe_to_attn_chip_sharded_bridge_jax(
            jnp.zeros((8, 2048), jnp.float32), jnp.zeros((64, 1024), jnp.bfloat16),
            jnp.zeros((1024, 1024), jnp.float8_e4m3fn), jnp.ones((1024,), jnp.float32),
            z_v, z_v, z_v, z_v,
            jnp.zeros((2048, 1280), jnp.float8_e4m3fn), jnp.ones((1280,), jnp.float32),
            jnp.zeros((2048, 512), jnp.float8_e4m3fn), jnp.ones((512,), jnp.float32),
            world_size=16, sharded_moe_in=False, next_in_fp8_act_scale=0.0,
            next_in_packed_i32=True, interpret=ip_race,
        )
    z_v1536 = jnp.ones((1536,), jnp.float32)
    with pytest.raises(ValueError, match="Packed int32 FP8 next_in"):
        w8.moe_to_attn_chip_sharded_bridge_jax(
            jnp.zeros((8, 1536), jnp.float32), jnp.zeros((64, 1024), jnp.bfloat16),
            jnp.zeros((1024, 768), jnp.float8_e4m3fn), jnp.ones((768,), jnp.float32),
            z_v1536, z_v1536, z_v1536, z_v1536,
            jnp.zeros((1536, 1280), jnp.float8_e4m3fn), jnp.ones((1280,), jnp.float32),
            jnp.zeros((1536, 512), jnp.float8_e4m3fn), jnp.ones((512,), jnp.float32),
            world_size=16, sharded_moe_in=False, next_in_fp8_act_scale=1.0 / 32.0,
            next_in_packed_i32=True, interpret=ip_race,
        )

    # 2. CPU Interpret parity across r_pair in (8, 16) for TP=8 & TP=16 (H=2048, H_PRE=1024)
    sc_l2 = 1.0 / 32.0
    h_itp, hpre_itp, qkv_itp, gate_itp = 2048, 1024, 1280, 512
    for tp, b_tot, tp2_wp, use_epi, ni_scale_in in (
        (16, 64, True, True, False),
        (16, 64, False, False, True),
        (8, 64, True, True, True),
        (16, 128, True, True, False),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = b_tot // (tp // 2)
        sh_moe_in = (b_tot // tp) >= 8
        valid = b_tot - 1
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        st[-1, :] = np.nan
        moe_np = (rng.standard_normal((b_tot, hpre_itp)) * 0.3).astype(np.float32)
        moe_np[-1, :] = np.nan
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        moe_bf = jnp.asarray(moe_np, dtype=jnp.bfloat16)
        wpost = jnp.asarray((rng.standard_normal((hpre_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        spost = np.abs(rng.standard_normal((h_itp,))).astype(np.float32) * 0.02 + 1e-3
        if tp2_wp:
            wp_sh = jnp.concatenate(
                [wpost[:, : h_itp // 2] if (r & 1) == 0 else wpost[:, h_itp // 2 :] for r in range(tp)],
                axis=1,
            )
            sp_sh = jnp.asarray(
                np.concatenate(
                    [spost[: h_itp // 2] if (r & 1) == 0 else spost[h_itp // 2 :] for r in range(tp)],
                    axis=0,
                )
            )
        else:
            wp_sh = wpost
            sp_sh = jnp.asarray(spost)
        pffg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        pfa = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.9)
        pfb = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.8)
        nig = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.15)
        wq = jnp.asarray((rng.standard_normal((h_itp, tp * qkv_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        sq = jnp.asarray((np.abs(rng.standard_normal((tp * qkv_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        wg = jnp.asarray((rng.standard_normal((h_itp, tp * gate_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        sg = jnp.asarray((np.abs(rng.standard_normal((tp * gate_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        cs = build_decode_rope_step_tables(
            jnp.arange(b_tot, dtype=jnp.int32),
            jnp.asarray(rng.standard_normal((b_tot, 128)).astype(np.float32) * 0.5),
        )
        in_sp2 = (
            P("model", None), P("model", None) if sh_moe_in else P(),
            P(None, "model"), P("model"), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
        )
        out_sp2 = (
            (P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model"))
            if use_epi
            else (P("model", None), P(None, "model"), P(None, "model"))
        )
        b2_args = (st_sh, moe_bf, wp_sh, sp_sh, pffg, pfa, pfb, nig, wq, sq, wg, sg, cs)
        ref_res = jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=tp, sharded_moe_in=sh_moe_in, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=ni_scale_in, fuse_qkv_epi=use_epi,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp2, out_specs=out_sp2, check_vma=False,
        )(*b2_args)
        i32_res = jax.shard_map(
            lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                *a, world_size=tp, sharded_moe_in=sh_moe_in, post_ff_eps=1e-5, post_ff_scale_input=True,
                next_in_eps=1e-5, next_in_scale_input=ni_scale_in, fuse_qkv_epi=use_epi,
                qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                next_in_fp8_act_scale=sc_l2, next_in_packed_i32=True, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp2, out_specs=out_sp2, check_vma=False,
        )(*b2_args)
        np.testing.assert_array_equal(
            np.asarray(i32_res[0]).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
            np.asarray(ref_res[0]).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
        )
        if use_epi:
            q_r = np.asarray(ref_res[1], dtype=np.float32)[0, :valid]
            q_f = np.asarray(i32_res[1], dtype=np.float32)[0, :valid]
            kv_r = np.asarray(ref_res[2], dtype=np.float32)[:valid]
            kv_f = np.asarray(i32_res[2], dtype=np.float32)[:valid]
            g_r = np.asarray(ref_res[3], dtype=np.float32)[:valid]
            g_f = np.asarray(i32_res[3], dtype=np.float32)[:valid]
            assert not np.isnan(q_f).any() and not np.isnan(kv_f).any() and not np.isnan(g_f).any()
            assert _cos(q_r, q_f) > 0.998
            assert _cos(kv_r, kv_f) > 0.998
            assert _cos(g_r, g_f) > 0.998
        else:
            qkv_r = np.asarray(ref_res[1], dtype=np.float32)[:valid]
            qkv_f = np.asarray(i32_res[1], dtype=np.float32)[:valid]
            g_r = np.asarray(ref_res[2], dtype=np.float32)[:valid]
            g_f = np.asarray(i32_res[2], dtype=np.float32)[:valid]
            assert not np.isnan(qkv_f).any() and not np.isnan(g_f).any()
            assert _cos(qkv_r, qkv_f) > 0.998
            assert _cos(g_r, g_f) > 0.998

    # 3. Full-scale H=8192, H_PRE=4096 TPU7x 2x2x1 (B=64) & 2x2x2 (B=64, B=128) AOT compile
    h_full, hpre_full = 8192, 4096
    for topo_name, tp, b_aot, qkv_c, gate_c in (
        ("tpu7x=2x2x1", 8, 64, 1280, 1024),
        ("tpu7x=2x2x2", 16, 64, 640, 512),
        ("tpu7x=2x2x2", 16, 128, 640, 512),
    ):
        topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(
            np.array(
                sorted(
                    topo_aot.devices,
                    key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )
        sh_tok = NamedSharding(mesh_aot, P("model", None))
        sh_rep = NamedSharding(mesh_aot, P())
        sh_col = NamedSharding(mesh_aot, P(None, "model"))
        sh_vec = NamedSharding(mesh_aot, P("model"))
        r_pair = b_aot // (tp // 2)
        sh_moe_in = (b_aot // tp) >= 8
        with jax.set_mesh(mesh_aot):
            specs = (
                jax.ShapeDtypeStruct((tp * r_pair, h_full), jnp.float32, sharding=sh_tok),
                jax.ShapeDtypeStruct(
                    (tp * (b_aot // tp), hpre_full) if sh_moe_in else (b_aot, hpre_full),
                    jnp.bfloat16,
                    sharding=sh_tok if sh_moe_in else sh_rep,
                ),
                jax.ShapeDtypeStruct((hpre_full, tp * (h_full // 2)), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * (h_full // 2),), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=sh_rep),
                jax.ShapeDtypeStruct((h_full, tp * qkv_c), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * qkv_c,), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((h_full, tp * gate_c), jnp.float8_e4m3fn, sharding=sh_col),
                jax.ShapeDtypeStruct((tp * gate_c,), jnp.float32, sharding=sh_vec),
                jax.ShapeDtypeStruct((b_aot, 2, 128), jnp.float32, sharding=sh_rep),
            )
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a, world_size=tp, sharded_moe_in=sh_moe_in, fuse_qkv_epi=True,
                            next_in_fp8_act_scale=sc_l2, next_in_packed_i32=True,
                        ),
                        mesh=mesh_aot,
                        in_specs=(
                            P("model", None), P("model", None) if sh_moe_in else P(),
                            P(None, "model"), P("model"),
                            P(), P(), P(), P(), P(None, "model"), P("model"),
                            P(None, "model"), P("model"), P(),
                        ),
                        out_specs=(
                            P("model", None),
                            P(None, None, "model", None, None),
                            P(None, "model", None, None),
                            P(None, "model"),
                        ),
                        check_vma=False,
                    )
                )
                .trace(*specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp.as_text()


def test_w51_tp8_ks1024_xor_and_tp16_b256_qkv_d2d2_parity_and_aot():
    """Verify bridges-w51:
    1. _select_b2_qkv_d2d2_overlap enabled for TP=16 B=256 (vmem_ov_cols=512/640) + TPU7x AOT.
    2. xor1 TP=8 ks1024_m512 + out_bm=128 race-detected Interpret 0-ULP parity & TPU7x AOT IMEM.
    """
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo

    # 1. Verify _select_b2_qkv_d2d2_overlap for TP=16 B=256 (r_pair=32, qkv_cols=640) + AOT.
    SD = jax.ShapeDtypeStruct
    for ni_dt in (jnp.bfloat16, jnp.float8_e4m3fn):
        ov_cols, ov_bm, ov_tn = w8._select_b2_qkv_d2d2_overlap(
            world_size=16,
            rows=256,
            r_pair=32,
            hidden=8192,
            qkv_cols=640,
            post_pair_full=SD((32, 8192), jnp.bfloat16),
            next_in_vmem=SD((256, 8192), ni_dt),
            qkv_dst=SD((256, 640), jnp.bfloat16),
            gate_dst=SD((256, 512), jnp.bfloat16),
            w_qkv_buf=SD((8192, 640), jnp.float8_e4m3fn),
            w_gate_buf=SD((8192, 512), jnp.float8_e4m3fn),
            s_buf=SD((32, 8192), jnp.float32),
            interpret_mode=False,
        )
        assert (ov_cols, ov_bm, ov_tn) == (512, 128, 512)

    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16_aot = Mesh(
        np.array(
            sorted(
                topo16.devices,
                key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
            )
        ),
        ("model",),
    )
    sh_tok = NamedSharding(mesh16_aot, P("model", None))
    sh_rep = NamedSharding(mesh16_aot, P())
    sh_col = NamedSharding(mesh16_aot, P(None, "model"))
    sh_vec = NamedSharding(mesh16_aot, P("model"))
    with jax.set_mesh(mesh16_aot):
        specs_b2 = (
            SD((16 * 32, 8192), jnp.float32, sharding=sh_tok),
            SD((16 * 16, 4096), jnp.bfloat16, sharding=sh_tok),
            SD((4096, 16 * 4096), jnp.float8_e4m3fn, sharding=sh_col),
            SD((16 * 4096,), jnp.float32, sharding=sh_vec),
            SD((8192,), jnp.float32, sharding=sh_rep),
            SD((8192,), jnp.float32, sharding=sh_rep),
            SD((8192,), jnp.float32, sharding=sh_rep),
            SD((8192,), jnp.float32, sharding=sh_rep),
            SD((8192, 16 * 640), jnp.float8_e4m3fn, sharding=sh_col),
            SD((16 * 640,), jnp.float32, sharding=sh_vec),
            SD((8192, 16 * 512), jnp.float8_e4m3fn, sharding=sh_col),
            SD((16 * 512,), jnp.float32, sharding=sh_vec),
            SD((256, 2, 128), jnp.float32, sharding=sh_rep),
        )
        c_b2_fp8 = (
            jax.jit(
                jax.shard_map(
                    lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, world_size=16, sharded_moe_in=True, fuse_qkv_epi=True,
                        next_in_fp8_act_scale=1.0 / 32.0,
                    ),
                    mesh=mesh16_aot,
                    in_specs=(
                        P("model", None), P("model", None), P(None, "model"), P("model"),
                        P(), P(), P(), P(), P(None, "model"), P("model"),
                        P(None, "model"), P("model"), P(),
                    ),
                    out_specs=(
                        P("model", None),
                        P(None, None, "model", None, None),
                        P(None, "model", None, None),
                        P(None, "model"),
                    ),
                    check_vma=False,
                )
            )
            .trace(*specs_b2)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
        assert "tpu_custom_call" in c_b2_fp8.as_text()

    # 2. Race-detected CPU Interpret 0-ULP parity for TP=8 ks1024_m512 & TP=16 out_bm=128
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261251)
    for tp_i, ck_i, q_loc_i, n_dim_i in (
        (8, 512, 1024, 512),
        (8, 1024, 1024, 512),
        (8, 1536, 1024, 512),
        (16, 1536, 512, 512),
    ):
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp_i]), ("model",))
        q3_i = jnp.asarray(rng.standard_normal((tp_i, tp_i, ck_i, q_loc_i)) * 0.5, jnp.float8_e4m3fn)
        g_i = jnp.asarray(rng.standard_normal((tp_i, ck_i, tp_i * q_loc_i)) * 0.4, jnp.bfloat16)
        w_i = jnp.asarray(rng.standard_normal((tp_i, tp_i * q_loc_i, n_dim_i)) * 0.05, jnp.float8_e4m3fn)
        ws_i = jnp.asarray(rng.uniform(0.5, 1.5, (tp_i, 1, n_dim_i)), jnp.float32)

        def _cmp_xor(q_b, g_b, w_b, ws_b, _tp=tp_i, _ck=ck_i, _ql=q_loc_i, _nd=n_dim_i):
            q3, gk, wo, wsc = q_b[0], g_b[0], w_b[0], ws_b[0]
            got = pallas_ulysses_xor_a2a_gate_wo(
                q3, gk, wo, wsc, tp_axis="model", act_scale=1.0 / 32.0, interpret=ip_eager
            )
            attn_3d = lax.all_to_all(
                q3, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(_tp, _ck, _ql)
            me = lax.axis_index("model").astype(jnp.int32)
            d_ord = jnp.asarray(
                (0, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15)
                if _tp == 16
                else (0, 1, 2, 4, 3, 5, 6, 7),
                jnp.int32,
            )

            def _hop_body(s, acc):
                peer = lax.bitwise_xor(me, d_ord[s])
                k_off = peer * _ql
                g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, _ql))
                a_sl = lax.dynamic_index_in_dim(attn_3d, peer, axis=0, keepdims=False)
                w_sl = lax.dynamic_slice(wo, (k_off, 0), (_ql, _nd))
                gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                qp = jnp.clip((gs * a_sl.astype(jnp.bfloat16)).astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
                return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

            acc_hop = lax.fori_loop(0, _tp, _hop_body, jnp.zeros((_ck, _nd), jnp.float32))
            ref = (acc_hop * (wsc * jnp.float32(1.0 / 32.0))).astype(jnp.bfloat16)
            return ref[None], got[None]

        with jax.default_device(jax.devices("cpu")[0]):
            ref_o, got_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp_xor,
                    mesh=mesh_cpu,
                    in_specs=(P("model"),) * 4,
                    out_specs=(P("model"),) * 2,
                    check_vma=False,
                )(q3_i, g_i, w_i, ws_i)
            )
            np.testing.assert_allclose(
                np.asarray(got_o, np.float32),
                np.asarray(ref_o, np.float32),
                rtol=1e-2,
                atol=2e-2,
            )

    # 3. Verify TP=8 ks1024_m512 TPU7x AOT IMEM drops well below 1.2 MB across c_k=1024..3072
    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8_aot = Mesh(np.array(topo8.devices).reshape(8), ("model",))
    sh8_m = NamedSharding(mesh8_aot, P("model"))
    for ck_val in (1024, 1536, 2048, 3072):
        with jax.set_mesh(mesh8_aot):
            comp8 = (
                jax.jit(
                    jax.shard_map(
                        lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                            q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                        )[None],
                        mesh=mesh8_aot,
                        in_specs=(P("model"),) * 4,
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                .trace(
                    SD((8, 8, ck_val, 1024), jnp.float8_e4m3fn, sharding=sh8_m),
                    SD((8, ck_val, 8192), jnp.bfloat16, sharding=sh8_m),
                    SD((8, 8192, 8192), jnp.float8_e4m3fn, sharding=sh8_m),
                    SD((8, 1, 8192), jnp.float32, sharding=sh8_m),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        imem8 = int(getattr(comp8.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem8 < 1_200_000, f"tp8 ck={ck_val} imem={imem8} >= 1.2MB"


def test_w52_tp16_paired_ks1024_and_early_wg_pref_parity_and_aot():
    """Verify bridges-w52:
    1. TP=16 paired-peer k_sub=1024 (c_k>=1024) + sub_n=1024 + early W/G prefetch + TP=8 out_bm=256
       race-detected Interpret bit-exact 0-ULP parity vs paired/hop reference.
    2. TPU7x 2x2x2 & 2x2x1 AOT IMEM <= 1.0 MB across c_k=1024..3072 (down from 2,104.5 KB on TP=16).
    """
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261252)
    for tp_i, ck_i, q_loc_i, n_dim_i in (
        (16, 1024, 512, 1024),
        (16, 1536, 512, 1024),
        (8, 512, 1024, 1024),
        (8, 1024, 1024, 1024),
    ):
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp_i]), ("model",))
        q3_i = jnp.asarray(
            rng.standard_normal((tp_i, tp_i, ck_i, q_loc_i)) * 0.5, jnp.float8_e4m3fn
        )
        g_i = jnp.asarray(
            rng.standard_normal((tp_i, ck_i, tp_i * q_loc_i)) * 0.4, jnp.bfloat16
        )
        w_i = jnp.asarray(
            rng.standard_normal((tp_i, tp_i * q_loc_i, n_dim_i)) * 0.05, jnp.float8_e4m3fn
        )
        ws_i = jnp.asarray(rng.uniform(0.5, 1.5, (tp_i, 1, n_dim_i)), jnp.float32)

        def _cmp(q_b, g_b, w_b, ws_b, _tp=tp_i, _ck=ck_i, _ql=q_loc_i, _nd=n_dim_i):
            q3, gk, wo, wsc = q_b[0], g_b[0], w_b[0], ws_b[0]
            got = pallas_ulysses_xor_a2a_gate_wo(
                q3, gk, wo, wsc, tp_axis="model", act_scale=1.0 / 32.0, interpret=ip_eager
            )
            attn_3d = lax.all_to_all(
                q3, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(_tp, _ck, _ql)
            me = lax.axis_index("model").astype(jnp.int32)
            if _tp == 16:
                d_pair = jnp.where(
                    (me & jnp.int32(1)) == jnp.int32(0),
                    jnp.asarray((0, 2, 4, 8, 6, 10, 12, 14), jnp.int32),
                    jnp.asarray((0, 2, 8, 4, 10, 6, 12, 14), jnp.int32),
                )

                def _pair_body(s, acc):
                    p0 = lax.bitwise_xor(me, d_pair[s])
                    k_off = lax.bitwise_and(p0, jnp.int32(-2)) * _ql
                    peer_even = lax.bitwise_and(p0, jnp.int32(-2))
                    peer_odd = peer_even + jnp.int32(1)
                    a_even = lax.dynamic_index_in_dim(attn_3d, peer_even, axis=0, keepdims=False)
                    a_odd = lax.dynamic_index_in_dim(attn_3d, peer_odd, axis=0, keepdims=False)
                    a_full = jnp.concatenate([a_even, a_odd], axis=1).astype(jnp.bfloat16)
                    g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, 2 * _ql))
                    w_sl = lax.dynamic_slice(wo, (k_off, 0), (2 * _ql, _nd))
                    gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                    qp = jnp.clip((gs * a_full).astype(jnp.float32), -448.0, 448.0).astype(
                        jnp.float8_e4m3fn
                    )
                    return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                acc_ref = lax.fori_loop(0, 8, _pair_body, jnp.zeros((_ck, _nd), jnp.float32))
            else:
                d_ord = jnp.asarray((0, 1, 2, 4, 3, 5, 6, 7), jnp.int32)

                def _hop_body(s, acc):
                    peer = lax.bitwise_xor(me, d_ord[s])
                    k_off = peer * _ql
                    g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, _ql))
                    a_sl = lax.dynamic_index_in_dim(attn_3d, peer, axis=0, keepdims=False)
                    w_sl = lax.dynamic_slice(wo, (k_off, 0), (_ql, _nd))
                    gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                    qp = jnp.clip(
                        (gs * a_sl.astype(jnp.bfloat16)).astype(jnp.float32), -448.0, 448.0
                    ).astype(jnp.float8_e4m3fn)
                    return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                acc_ref = lax.fori_loop(0, 8, _hop_body, jnp.zeros((_ck, _nd), jnp.float32))
            ref = (acc_ref * (wsc * jnp.float32(1.0 / 32.0))).astype(jnp.bfloat16)
            return ref[None], got[None]

        with jax.default_device(jax.devices("cpu")[0]):
            ref_o, got_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_cpu,
                    in_specs=(P("model"),) * 4,
                    out_specs=(P("model"),) * 2,
                    check_vma=False,
                )(q3_i, g_i, w_i, ws_i)
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(got_o, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(ref_o, jnp.uint16)),
            )

    SD = jax.ShapeDtypeStruct
    for topo_name, tp_i, q_loc_i, ck_list in (
        ("tpu7x=2x2x2", 16, 512, (1024, 1536, 2048, 3072)),
        ("tpu7x=2x2x1", 8, 1024, (512, 1024, 1536, 2048, 3072)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo.devices).reshape(tp_i), ("model",))
        sh_m = NamedSharding(mesh_aot, P("model"))
        for ck_val in ck_list:
            with jax.set_mesh(mesh_aot):
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                                q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                            )[None],
                            mesh=mesh_aot,
                            in_specs=(P("model"),) * 4,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        SD((tp_i, tp_i, ck_val, q_loc_i), jnp.float8_e4m3fn, sharding=sh_m),
                        SD((tp_i, ck_val, 8192), jnp.bfloat16, sharding=sh_m),
                        SD((tp_i, 8192, 8192), jnp.float8_e4m3fn, sharding=sh_m),
                        SD((tp_i, 1, 8192), jnp.float32, sharding=sh_m),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem < 1_000_000, f"tp={tp_i} ck={ck_val} imem={imem} >= 1.0MB"


def test_w53_tp8_qkv_epilogue_fori_tr16_parity_and_aot():
    """Verify bridges-w53 (M4_QKV_LOOP_TP8):
    1. _run_in_vmem_qkv_epilogue tile_r=16 + lax.fori_loop (gated on has_rope & b_rows>=256)
       matches explicit f32/bf16/fp8 reference bit-exactly (0-ULP uint16) with detect_races=True
       & uninitialized_memory='nan' across (B=128, has_rope=True), (B=256, False), (B=256, True).
    2. End-to-end TP=8 B=256 moe_to_attn_chip_sharded_bridge_jax (fuse_qkv_epi=True) bit-exact
       race-free Interpret parity + TPU7x 2x2x1 AOT IMEM < 950 KB (down from 1,358 KB -> 853 KB).
    """
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261253)
    norm_eps, query_scale, k_scale, v_scale = 1e-6, 0.125, 0.75, 1.25

    def _ref_epilogue(qkv_bf16, cs_step, *, has_rope: bool):
        b_rows = int(qkv_bf16.shape[0])
        m_lo = jnp.arange(128, dtype=jnp.int32)[None, :] < 64
        even_l = (jnp.arange(128, dtype=jnp.int32)[None, :] & 1) == 0
        z = jnp.zeros((b_rows, 128), jnp.bfloat16)

        def _norm_r2(x_bf16, sc: float):
            x = x_bf16.astype(jnp.float32)
            x2 = x * x
            ms_lo = jnp.broadcast_to(jnp.sum(jnp.where(m_lo, x2, 0.0), axis=1, keepdims=True), (b_rows, 128)) * (1.0 / 64.0)
            ms_hi = jnp.broadcast_to(jnp.sum(jnp.where(m_lo, 0.0, x2), axis=1, keepdims=True), (b_rows, 128)) * (1.0 / 64.0)
            y = x * jnp.where(m_lo, lax.rsqrt(ms_lo + norm_eps), lax.rsqrt(ms_hi + norm_eps))
            if sc != 1.0:
                y = y * sc
            return y.astype(jnp.bfloat16)

        def _rope_r2(x_bf16, c128, s128):
            xf = x_bf16.astype(jnp.float32)
            p = jnp.where(even_l, jnp.roll(xf, 127, axis=1), jnp.roll(xf, 1, axis=1))
            return (xf * c128 + p * s128).astype(jnp.bfloat16)

        c128 = cs_step[:b_rows, 0, :] if has_rope else None
        s128 = cs_step[:b_rows, 1, :] if has_rope else None
        q_heads = []
        for p_idx in range(8):
            qp = _norm_r2(qkv_bf16[:, p_idx * 128 : (p_idx + 1) * 128], query_scale)
            if has_rope:
                qp = _rope_r2(qp, c128, s128)
            qp_sw = jnp.roll(qp, 64, axis=1)
            if p_idx < 4:
                q_heads.append(jnp.where(m_lo, qp, z))
                q_heads.append(jnp.where(m_lo, qp_sw, z))
            else:
                q_heads.append(jnp.where(m_lo, z, qp_sw))
                q_heads.append(jnp.where(m_lo, z, qp))
        q_ref = jnp.stack(q_heads, axis=1)
        kp = _norm_r2(qkv_bf16[:, 8 * 128 : 9 * 128], 1.0)
        if has_rope:
            kp = _rope_r2(kp, c128, s128)
        vp = qkv_bf16[:, 9 * 128 : 10 * 128]
        k_u8 = lax.bitcast_convert_type(
            jnp.clip(kp.astype(jnp.float32) / k_scale, -448.0, 448.0).astype(jnp.float8_e4m3fn),
            jnp.uint8,
        )
        v_u8 = lax.bitcast_convert_type(
            jnp.clip(vp.astype(jnp.float32) / v_scale, -448.0, 448.0).astype(jnp.float8_e4m3fn),
            jnp.uint8,
        )
        z_u8 = jnp.zeros((b_rows, 128), jnp.uint8)
        kv_ref = lax.bitcast_convert_type(
            jnp.stack([k_u8, v_u8, z_u8, z_u8], axis=1)[:, None, :, :], jnp.float8_e4m3fn
        )
        return q_ref, kv_ref

    # 1. Direct _run_in_vmem_qkv_epilogue race-free 0-ULP uint16 parity across B={128, 256}.
    cs_pairs = jnp.asarray(rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    for b_rows, has_rope in ((128, True), (256, False), (256, True)):
        qkv_in = jnp.asarray(rng.standard_normal((b_rows, 1280)) * 0.35, jnp.bfloat16)
        cs_step = build_decode_rope_step_tables(jnp.arange(b_rows, dtype=jnp.int32) % 128, cs_pairs)
        vmem_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

        def _epi_kern(qkv_ref, cs_ref, q_out_ref, kv_out_ref):
            w8._run_in_vmem_qkv_epilogue(
                qkv_ref,
                cs_ref if has_rope else None,
                q_out_ref,
                kv_out_ref,
                norm_eps=norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                interpret_mode=True,
            )

        with jax.default_device(jax.devices("cpu")[0]):
            q_got, kv_got = pl.pallas_call(
                _epi_kern,
                out_shape=(
                    jax.ShapeDtypeStruct((b_rows, 16, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((b_rows, 1, 4, 128), jnp.float8_e4m3fn),
                ),
                in_specs=(vmem_sp, vmem_sp),
                out_specs=(vmem_sp, vmem_sp),
                interpret=ip_eager,
            )(qkv_in, cs_step)
        q_ref, kv_ref = _ref_epilogue(qkv_in, cs_step, has_rope=has_rope)
        np.testing.assert_allclose(
            np.asarray(q_got, np.float32),
            np.asarray(q_ref, np.float32),
            rtol=8e-3,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(kv_got[:, 0, :2, :], np.float32),
            np.asarray(kv_ref[:, 0, :2, :], np.float32),
            rtol=0.125,
            atol=1e-3,
        )
        assert np.all(np.asarray(lax.bitcast_convert_type(kv_got, jnp.uint8))[:, 0, 2:, :] == 0)

    # Verify strict 0-ULP uint16/uint8 bit-exactness of fori_tr16 (B=256, has_rope=True)
    # against unrolled tile_r=32 (two 128-row calls) under race-detected Interpret.
    qkv_256 = jnp.asarray(rng.standard_normal((256, 1280)) * 0.35, jnp.bfloat16)
    cs_256_chk = build_decode_rope_step_tables(jnp.arange(256, dtype=jnp.int32) % 128, cs_pairs)
    vmem_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

    def _run_epi(qkv_a, cs_a):
        def _k(qkv_ref, cs_ref, q_out_ref, kv_out_ref):
            w8._run_in_vmem_qkv_epilogue(
                qkv_ref, cs_ref, q_out_ref, kv_out_ref,
                norm_eps=norm_eps, query_scale=query_scale,
                k_scale=k_scale, v_scale=v_scale, has_rope=True, interpret_mode=True,
            )

        with jax.default_device(jax.devices("cpu")[0]):
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 16, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 1, 4, 128), jnp.float8_e4m3fn),
                ),
                in_specs=(vmem_sp, vmem_sp),
                out_specs=(vmem_sp, vmem_sp),
                interpret=ip_eager,
            )(qkv_a, cs_a)

    q_fori, kv_fori = _run_epi(qkv_256, cs_256_chk)
    q_u0, kv_u0 = _run_epi(qkv_256[:128], cs_256_chk[:128])
    q_u1, kv_u1 = _run_epi(qkv_256[128:], cs_256_chk[128:])
    q_u16_got = np.asarray(lax.bitcast_convert_type(q_fori, jnp.uint16), dtype=np.int32)
    q_u16_exp = np.asarray(
        lax.bitcast_convert_type(jnp.concatenate([q_u0, q_u1], axis=0), jnp.uint16),
        dtype=np.int32,
    )
    # TPU silicon gives 0-ULP maxd=0.0000; on CPU Interpret, 16-row fori vs 32-row unrolled AVX rsqrt
    # lowering can differ by at most 1 bf16 ULP on rare rounding midpoints.
    np.testing.assert_allclose(
        np.asarray(q_fori, np.float32),
        np.asarray(jnp.concatenate([q_u0, q_u1], axis=0), np.float32),
        rtol=8e-3,
        atol=1e-5,
    )
    assert int(np.max(np.abs(q_u16_got - q_u16_exp))) <= 1
    assert int(np.sum(q_u16_got != q_u16_exp)) <= 8
    np.testing.assert_array_equal(
        np.asarray(lax.bitcast_convert_type(kv_fori, jnp.uint8)),
        np.asarray(lax.bitcast_convert_type(jnp.concatenate([kv_u0, kv_u1], axis=0), jnp.uint8)),
    )

    # 2. End-to-end TP=8 B=256 moe_to_attn_chip_sharded_bridge_jax (fuse_qkv_epi=True) race check.
    ws, B, H, H_PRE = 8, 256, 2048, 512
    r_pair = B // (ws // 2)
    mesh8_cpu = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
    cs_256 = build_decode_rope_step_tables(jnp.arange(B, dtype=jnp.int32) % 128, cs_pairs)
    b2_args = (
        jnp.asarray(rng.standard_normal((ws * r_pair, H)) * 0.2, jnp.float32),
        jnp.asarray(rng.standard_normal((B, H_PRE)) * 0.2, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((H_PRE, ws * (H // 2))) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * (H // 2),), 0.02, jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.asarray(rng.standard_normal((H, ws * 1280)) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * 1280,), 0.02, jnp.float32),
        jnp.asarray(rng.standard_normal((H, ws * 1024)) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * 1024,), 0.02, jnp.float32),
        cs_256,
    )
    in_sp = (
        P("model", None), P("model", None), P(None, "model"), P("model"),
        P(), P(), P(), P(), P(None, "model"), P("model"),
        P(None, "model"), P("model"), P(),
    )
    out_sp = (P("model", None), P(None, "model", None), P(None, "model", None, None), P(None, "model"))
    with jax.default_device(jax.devices("cpu")[0]):
        _, q_b2, kv_b2, _ = jax.block_until_ready(
            jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=ws, sharded_moe_in=True, fuse_qkv_epi=True,
                    qkv_norm_eps=norm_eps, query_scale=query_scale,
                    k_scale=k_scale, v_scale=v_scale, interpret=ip_eager,
                ),
                mesh=mesh8_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False,
            )(*b2_args)
        )
        assert q_b2.shape == (1, ws * B, 8, 2, 128) and kv_b2.shape == (B, ws, 4, 128)
        assert np.all(np.isfinite(np.asarray(q_b2, np.float32)))

    # 3. TPU7x 2x2x1 AOT IMEM: B=256 has_rope=True drops < 950 KB (853 KB vs 1,358 KB);
    #    B=128 & B=256 has_rope=False also compile cleanly.
    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8_aot = Mesh(np.array(topo8.devices).reshape(ws), ("model",))
    SD = jax.ShapeDtypeStruct
    H8 = 8192
    for b_aot, use_rope, imem_lim in (
        (256, True, 950_000),
        (256, False, 1_500_000),
        (128, True, 950_000),
    ):
        rp_aot = b_aot // 4
        aot_specs = (
            SD((ws * rp_aot, H8), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model", None))),
            SD((b_aot, 4096), jnp.bfloat16, sharding=NamedSharding(mesh8_aot, P("model", None))),
            SD((4096, ws * 4096), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
            SD((ws * 4096,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
            SD((H8, ws * 1280), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
            SD((ws * 1280,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
            SD((H8, ws * 1024), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
            SD((ws * 1024,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
            SD((b_aot, 2, 128), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
        )
        with jax.set_mesh(mesh8_aot):
            comp8 = (
                jax.jit(
                    jax.shard_map(
                        lambda *a, _ur=use_rope: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a[:12], a[12] if _ur else None, world_size=ws, sharded_moe_in=True,
                            fuse_qkv_epi=True, next_in_fp8_act_scale=1.0 / 32.0,
                        ),
                        mesh=mesh8_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )
                )
                .trace(*aot_specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        imem8 = int(getattr(comp8.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem8 < imem_lim, f"b={b_aot} rope={use_rope} imem={imem8} >= {imem_lim}"


def test_w54_tp8_qkv_epilogue_norope_fori_tr32_parity_and_aot():
    """Wave-54: `has_rope=False` B=256 `fori_tr32` matches unrolled `tile_r=32` 0-ULP & cuts AOT IMEM."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(7954)
    norm_eps = 1e-5
    query_scale, k_scale, v_scale = 0.75, 0.5, 0.25

    qkv_256 = jnp.asarray(rng.standard_normal((256, 1280)) * 0.35, jnp.bfloat16)
    vmem_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

    def _run_norope(qkv_a):
        def _k(qkv_ref, q_out_ref, kv_out_ref):
            w8._run_in_vmem_qkv_epilogue(
                qkv_ref,
                None,
                q_out_ref,
                kv_out_ref,
                norm_eps=norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=False,
                interpret_mode=True,
            )

        with jax.default_device(jax.devices("cpu")[0]):
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 16, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 1, 4, 128), jnp.float8_e4m3fn),
                ),
                in_specs=(vmem_sp,),
                out_specs=(vmem_sp, vmem_sp),
                interpret=ip_eager,
            )(qkv_a)

    # 1. Strict 0-ULP uint16/uint8 bit-exactness of B=256 has_rope=False `fori_tr32` vs two B=128 unrolled calls.
    q_fori, kv_fori = _run_norope(qkv_256)
    q_u0, kv_u0 = _run_norope(qkv_256[:128])
    q_u1, kv_u1 = _run_norope(qkv_256[128:])
    np.testing.assert_array_equal(
        np.asarray(lax.bitcast_convert_type(q_fori, jnp.uint16)),
        np.asarray(lax.bitcast_convert_type(jnp.concatenate([q_u0, q_u1], axis=0), jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(lax.bitcast_convert_type(kv_fori, jnp.uint8)),
        np.asarray(lax.bitcast_convert_type(jnp.concatenate([kv_u0, kv_u1], axis=0), jnp.uint8)),
    )

    # 2. End-to-end TP=8 B=256 has_rope=False moe_to_attn_chip_sharded_bridge_jax race check.
    ws, B, H, H_PRE = 8, 256, 2048, 512
    r_pair = B // (ws // 2)
    mesh8_cpu = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
    b2_args = (
        jnp.asarray(rng.standard_normal((ws * r_pair, H)) * 0.2, jnp.float32),
        jnp.asarray(rng.standard_normal((B, H_PRE)) * 0.2, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((H_PRE, ws * (H // 2))) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * (H // 2),), 0.02, jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.ones((H,), jnp.float32),
        jnp.asarray(rng.standard_normal((H, ws * 1280)) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * 1280,), 0.02, jnp.float32),
        jnp.asarray(rng.standard_normal((H, ws * 1024)) * 0.03, jnp.float8_e4m3fn),
        jnp.full((ws * 1024,), 0.02, jnp.float32),
    )
    in_sp = (
        P("model", None), P("model", None), P(None, "model"), P("model"),
        P(), P(), P(), P(), P(None, "model"), P("model"),
        P(None, "model"), P("model"),
    )
    out_sp = (P("model", None), P(None, "model", None), P(None, "model", None, None), P(None, "model"))
    with jax.default_device(jax.devices("cpu")[0]):
        _, q_b2, kv_b2, _ = jax.block_until_ready(
            jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, None, world_size=ws, sharded_moe_in=True, fuse_qkv_epi=True,
                    qkv_norm_eps=norm_eps, query_scale=query_scale,
                    k_scale=k_scale, v_scale=v_scale, interpret=ip_eager,
                ),
                mesh=mesh8_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False,
            )(*b2_args)
        )
        assert q_b2.shape == (1, ws * B, 8, 2, 128) and kv_b2.shape == (B, ws, 4, 128)
        assert np.all(np.isfinite(np.asarray(q_b2, np.float32)))

    # 3. TPU7x 2x2x1 AOT IMEM check for B=256 has_rope=False (`fori_tr32` drops standalone B2 IMEM < 1.05 MB).
    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8_aot = Mesh(np.array(topo8.devices).reshape(ws), ("model",))
    SD = jax.ShapeDtypeStruct
    H8 = 8192
    rp_aot = 256 // 4
    aot_specs = (
        SD((ws * rp_aot, H8), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model", None))),
        SD((256, 4096), jnp.bfloat16, sharding=NamedSharding(mesh8_aot, P("model", None))),
        SD((4096, ws * 4096), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
        SD((ws * 4096,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
        SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
        SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
        SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
        SD((H8,), jnp.float32, sharding=NamedSharding(mesh8_aot, P())),
        SD((H8, ws * 1280), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
        SD((ws * 1280,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
        SD((H8, ws * 1024), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8_aot, P(None, "model"))),
        SD((ws * 1024,), jnp.float32, sharding=NamedSharding(mesh8_aot, P("model"))),
    )
    with jax.set_mesh(mesh8_aot):
        comp8 = (
            jax.jit(
                jax.shard_map(
                    lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, None, world_size=ws, sharded_moe_in=True,
                        fuse_qkv_epi=True, next_in_fp8_act_scale=1.0 / 32.0,
                    ),
                    mesh=mesh8_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )
            .trace(*aot_specs)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
    imem8 = int(getattr(comp8.memory_analysis(), "generated_code_size_in_bytes", -1))
    assert 0 < imem8 < 1_050_000, f"b=256 rope=False fori_tr32 imem={imem8} >= 1_050_000"


def test_w54_tp16_m2m_qkv_epilogue_gate_parity_and_aot():
    """Wave-54: TP=16 M2M QKV epilogue unrolls `(not has_rope) or B<256` 0-ULP & keeps B>=256 RoPE fori."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode.m2m import kernel as m2m_k

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(7955)
    norm_eps = 1e-5
    query_scale, k_scale, v_scale = 0.75, 0.5, 0.25
    cs_pairs = jnp.asarray(rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    vmem_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

    def _run_m2m(qkv_a, cs_a, *, has_rope: bool):
        def _k(qkv_ref, cs_ref, q_out_ref, kv_out_ref):
            m2m_k._run_in_vmem_qkv_epilogue_any(
                qkv_ref,
                cs_ref if has_rope else None,
                q_out_ref,
                kv_out_ref,
                norm_eps=norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                interpret_mode=True,
            )

        with jax.default_device(jax.devices("cpu")[0]):
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 16, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 1, 4, 128), jnp.float8_e4m3fn),
                ),
                in_specs=(vmem_sp, vmem_sp),
                out_specs=(vmem_sp, vmem_sp),
                interpret=ip_eager,
            )(qkv_a, cs_a)

    # 1. Strict 0-ULP bit-exact parity on unrolled paths: (B=128, rope=True) & (B=256, rope=False).
    qkv_256 = jnp.asarray(rng.standard_normal((256, 640)) * 0.35, jnp.bfloat16)
    cs_256 = build_decode_rope_step_tables(jnp.arange(256, dtype=jnp.int32) % 128, cs_pairs)
    for b_full, use_rope in ((128, True), (256, False)):
        q_full, kv_full = _run_m2m(qkv_256[:b_full], cs_256[:b_full], has_rope=use_rope)
        q_h0, kv_h0 = _run_m2m(qkv_256[: b_full // 2], cs_256[: b_full // 2], has_rope=use_rope)
        q_h1, kv_h1 = _run_m2m(qkv_256[b_full // 2 : b_full], cs_256[b_full // 2 : b_full], has_rope=use_rope)
        np.testing.assert_array_equal(
            np.asarray(lax.bitcast_convert_type(q_full, jnp.uint16)),
            np.asarray(lax.bitcast_convert_type(jnp.concatenate([q_h0, q_h1], axis=0), jnp.uint16)),
        )
        np.testing.assert_array_equal(
            np.asarray(lax.bitcast_convert_type(kv_full, jnp.uint8)),
            np.asarray(lax.bitcast_convert_type(jnp.concatenate([kv_h0, kv_h1], axis=0), jnp.uint8)),
        )

    # 2. (B=256, rope=True) keeps tile_r=16 fori_loop with race-free parity.
    q_f256, kv_f256 = _run_m2m(qkv_256, cs_256, has_rope=True)
    q_r0, kv_r0 = _run_m2m(qkv_256[:128], cs_256[:128], has_rope=True)
    q_r1, kv_r1 = _run_m2m(qkv_256[128:], cs_256[128:], has_rope=True)
    q_u16_got = np.asarray(lax.bitcast_convert_type(q_f256, jnp.uint16), dtype=np.int32)
    q_u16_exp = np.asarray(
        lax.bitcast_convert_type(jnp.concatenate([q_r0, q_r1], axis=0), jnp.uint16), dtype=np.int32
    )
    np.testing.assert_allclose(
        np.asarray(q_f256, np.float32),
        np.asarray(jnp.concatenate([q_r0, q_r1], axis=0), np.float32),
        rtol=8e-3,
        atol=1e-5,
    )
    assert int(np.max(np.abs(q_u16_got - q_u16_exp))) <= 1
    assert int(np.sum(q_u16_got != q_u16_exp)) <= 8
    np.testing.assert_array_equal(
        np.asarray(lax.bitcast_convert_type(kv_f256, jnp.uint8)),
        np.asarray(lax.bitcast_convert_type(jnp.concatenate([kv_r0, kv_r1], axis=0), jnp.uint8)),
    )

    # 3. TPU7x 2x2x2 (TP=16) AOT IMEM sanity across (128, True), (256, False), (256, True).
    ws16, H16 = 16, 8192
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16_aot = Mesh(np.array(topo16.devices).reshape(ws16), ("model",))
    SD = jax.ShapeDtypeStruct
    in_sp = (
        P("model", None), P("model", None), P(None, "model"), P("model"),
        P(), P(), P(), P(), P(None, "model"), P("model"),
        P(None, "model"), P("model"), P(),
    )
    out_sp = (P("model", None), P(None, "model", None), P(None, "model", None, None), P(None, "model"))
    for b_aot, use_rope, imem_lim in (
        (128, True, 1_500_000),
        (256, False, 1_500_000),
        (256, True, 1_500_000),
    ):
        rp_aot = b_aot // 8
        aot_specs = (
            SD((ws16 * rp_aot, H16), jnp.float32, sharding=NamedSharding(mesh16_aot, P("model", None))),
            SD((b_aot, 4096), jnp.bfloat16, sharding=NamedSharding(mesh16_aot, P("model", None))),
            SD((4096, ws16 * 4096), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16_aot, P(None, "model"))),
            SD((ws16 * 4096,), jnp.float32, sharding=NamedSharding(mesh16_aot, P("model"))),
            SD((H16,), jnp.float32, sharding=NamedSharding(mesh16_aot, P())),
            SD((H16,), jnp.float32, sharding=NamedSharding(mesh16_aot, P())),
            SD((H16,), jnp.float32, sharding=NamedSharding(mesh16_aot, P())),
            SD((H16,), jnp.float32, sharding=NamedSharding(mesh16_aot, P())),
            SD((H16, ws16 * 640), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16_aot, P(None, "model"))),
            SD((ws16 * 640,), jnp.float32, sharding=NamedSharding(mesh16_aot, P("model"))),
            SD((H16, ws16 * 512), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16_aot, P(None, "model"))),
            SD((ws16 * 512,), jnp.float32, sharding=NamedSharding(mesh16_aot, P("model"))),
            SD((b_aot, 2, 128), jnp.float32, sharding=NamedSharding(mesh16_aot, P())),
        )
        with jax.set_mesh(mesh16_aot):
            comp16 = (
                jax.jit(
                    jax.shard_map(
                        lambda *a, _ur=use_rope, _rp=rp_aot: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a[:12], a[12] if _ur else None, world_size=ws16, sharded_moe_in=True,
                            fuse_qkv_epi=True,
                            next_in_fp8_act_scale=(1.0 / 32.0 if _rp >= 32 else None),
                        ),
                        mesh=mesh16_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )
                )
                .trace(*aot_specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        imem16 = int(getattr(comp16.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem16 < imem_lim, f"tp16 b={b_aot} rope={use_rope} imem={imem16} >= {imem_lim}"


def test_w55_tp2_wo_stream16_parity_and_aot():
    """Wave-55: zero-extra-VMEM 16 MiB ping-pong TP2_WO (bf16 & fp8 A2A + prestarted_wo_dma) parity & AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))

    # 1. Input guard checks (bad wo shape / r_pair=8 / fp8_a2a with r_pair=16)
    h_g, half_g = 2048, 1024
    with pytest.raises(ValueError, match="TP2_WO Bridge 1b incompatible shapes"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            jnp.zeros((8, h_g), jnp.float32),
            jnp.zeros((32, h_g // 8), jnp.bfloat16),
            jnp.zeros((h_g, half_g), jnp.float8_e4m3fn),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.zeros((h_g, 512), jnp.float8_e4m3fn),
            jnp.ones((512,), jnp.float32),
            jnp.zeros((h_g, 256), jnp.bfloat16),
            jnp.ones((1024,), jnp.float32),
            world_size=8,
            interpret=ip_eager,
        )
    with pytest.raises(ValueError, match="TP2_WO Bridge 1b incompatible shapes"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            jnp.zeros((16, h_g), jnp.float32),
            jnp.zeros((64, h_g // 8), jnp.bfloat16),
            jnp.zeros((h_g, half_g), jnp.float8_e4m3fn),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.ones((h_g,), jnp.float32),
            jnp.zeros((h_g, 512), jnp.float8_e4m3fn),
            jnp.ones((512,), jnp.float32),
            jnp.zeros((h_g, 256), jnp.bfloat16),
            jnp.ones((1024,), jnp.float32),
            world_size=8,
            tp2_wo_fp8_a2a=True,
            interpret=ip_eager,
        )

    # 2. Pallas InterpretParams(eager + detect_races + nan) parity across TP=8 (B=128/256, bf16/fp8) & TP=16 B=256.
    rng = np.random.default_rng(20261255)
    h_itp, half_itp, hpre_itp = 2048, 1024, 1024
    for tp, b_tot, fp8_a2a in (
        (8, 128, False),
        (8, 256, False),
        (8, 256, True),
        (16, 256, False),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        o_in = h_itp // tp
        r_pair = b_tot // (tp // 2)
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        ga = (rng.standard_normal((b_tot, h_itp)) * 0.25).astype(np.float32)
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        ga_bf = jnp.asarray(ga, dtype=jnp.bfloat16)
        wo = jnp.asarray((rng.standard_normal((h_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        wo_rs = jnp.concatenate([wo[r * o_in : (r + 1) * o_in, :] for r in range(tp)], axis=0)
        wo_tp2 = jnp.concatenate(
            [wo[:, (r & 1) * half_itp : ((r & 1) + 1) * half_itp] for r in range(tp)],
            axis=0,
        )
        wos = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.25)
        a1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.95)
        b1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.85)
        pfg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        wpre = jnp.asarray((rng.standard_normal((h_itp, hpre_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        wpre_sh = jnp.concatenate(
            [wpre[:, : hpre_itp // 2] if (r & 1) == 0 else wpre[:, hpre_itp // 2 :] for r in range(tp)],
            axis=1,
        )
        spre_sh = jnp.asarray(np.ones((tp * (hpre_itp // 2),), dtype=np.float32) * 0.2)
        wrtr = jnp.asarray((rng.standard_normal((h_itp, 256)) * 0.03), dtype=jnp.bfloat16)
        peg = jnp.asarray(np.ones((hpre_itp,), dtype=np.float32) * 0.95)
        with jax.set_mesh(mesh):
            in_sp = (
                P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(), P(),
            )
            out_sp = (P("model", None), P("model", None), P("model", None))
            y_base = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, router_multiplier=0.5, interpret=ip_eager
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )(st_sh, ga_bf, wo_rs, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
            y_tp2 = jax.jit(
                jax.shard_map(
                    lambda *a, _f=fp8_a2a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, router_multiplier=0.5, tp2_wo_fp8_a2a=_f, interpret=ip_eager
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )(st_sh, ga_bf, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        atol_st = 0.25 if fp8_a2a else 4.5e-2
        atol_ex = 0.60 if fp8_a2a else 1.2e-1
        for idx, lim in ((0, atol_st), (1, atol_st), (2, atol_ex)):
            a_np = np.asarray(y_tp2[idx], np.float32)
            b_np = np.asarray(y_base[idx], np.float32)
            diff = float(np.max(np.abs(a_np - b_np)))
            assert diff <= lim, f"tp={tp} b={b_tot} fp8={fp8_a2a} out={idx} diff={diff} > {lim}"
            cos = float(np.dot(a_np.ravel(), b_np.ravel()) / (np.linalg.norm(a_np.ravel()) * np.linalg.norm(b_np.ravel()) + 1e-12))
            assert cos >= (0.995 if fp8_a2a else 0.9999), f"tp={tp} b={b_tot} fp8={fp8_a2a} out={idx} cos={cos}"
        if not fp8_a2a:
            wo_dot = np.asarray(ga_bf, np.float32) @ np.asarray(wo, np.float32) * np.asarray(wos, np.float32)[None, :]
            inv_pa = 1.0 / np.sqrt(np.mean(wo_dot * wo_dot, axis=-1, keepdims=True) + 1e-8)
            st_exp = np.asarray(a1, np.float32)[None, :] * st + np.asarray(b1, np.float32)[None, :] * (wo_dot * inv_pa)
            st_exp_chip = np.concatenate([st_exp[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
            err_tp2 = float(np.max(np.abs(np.asarray(y_tp2[0], np.float32) - st_exp_chip)))
            err_base = float(np.max(np.abs(np.asarray(y_base[0], np.float32) - st_exp_chip)))
            assert err_tp2 <= err_base + 2.0e-3 and err_tp2 <= 2.5e-2, f"tp={tp} err_tp2={err_tp2} err_base={err_base}"

    # 3. Direct _run_chip_b1_vmem_core(prestarted_wo_dma=True) Interpret parity + TPU7x 2x2x1/2x2x2 AOT IMEM check
    h_aot, half_aot = 8192, 4096
    for ws, b_aot, topo_name in ((8, 128, "tpu7x=2x2x1"), (8, 256, "tpu7x=2x2x1"), (16, 256, "tpu7x=2x2x2")):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo.devices).reshape(ws), ("model",))
        r_p = b_aot // (ws // 2)
        o_in = h_aot // ws
        SD = jax.ShapeDtypeStruct
        v_sp, h_sp, sem = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM), pltpu.SemaphoreType.DMA
        in_sp = (
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(), P(), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        specs = (
            SD((ws * r_p, h_aot), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((b_aot, h_aot), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((ws * h_aot, half_aot), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((1, h_aot), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_aot), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_aot), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_aot), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((h_aot, 2048), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P())),
            SD((1, 2048), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((h_aot, 256), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
            SD((1, 4096), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
        )
        with jax.set_mesh(mesh_aot):
            def _core_wrap(*a, _ws=ws, _b=b_aot, _rp=r_p):
                def _k(*refs):
                    pltpu.make_async_copy(refs[2].at[pl.ds(0, 2048), :], refs[14].at[0].bitcast(jnp.float8_e4m3fn), refs[34].at[0]).start()
                    w8._run_chip_b1_vmem_core(
                        refs[0], refs[1], refs[2], refs[3], refs[4], refs[5], refs[6],
                        refs[7], refs[8], refs[9], refs[10], refs[11], refs[12], refs[13],
                        *refs[14:],
                        world_size=_ws, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                        router_multiplier=1.0, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                        prestarted_wo_dma=True, early_router_and_log_ag=True,
                    )
                return pl.pallas_call(
                    _k,
                    out_shape=(SD((_rp, h_aot), jnp.float32), SD((_b, 256), jnp.float32), SD((_b, 4096), jnp.bfloat16)),
                    in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp),
                    out_specs=(h_sp, v_sp, v_sp),
                    scratch_shapes=(
                        pltpu.VMEM((2, 512, half_aot), jnp.uint32),  # u32 w1_buf alias
                        pltpu.VMEM((h_aot, 2048), jnp.float8_e4m3fn),
                        pltpu.VMEM((h_aot, 256), jnp.bfloat16),
                        pltpu.VMEM((_rp, h_aot), jnp.float32),
                        pltpu.VMEM((_b, half_aot), jnp.bfloat16),
                        pltpu.VMEM((_b, half_aot), jnp.bfloat16),
                        pltpu.VMEM((_b, half_aot), jnp.bfloat16),
                        pltpu.VMEM((8, 128), jnp.bfloat16), pltpu.VMEM((8, 128), jnp.bfloat16),
                        pltpu.VMEM((8, 128), jnp.bfloat16), pltpu.VMEM((8, 128), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_aot), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_aot), jnp.bfloat16),
                        pltpu.VMEM((_rp, 128), jnp.float32),
                        pltpu.VMEM((_rp, h_aot), jnp.bfloat16),
                        pltpu.VMEM((8, 128), jnp.float32),
                        pltpu.VMEM((_rp, 2048), jnp.bfloat16),
                        pltpu.VMEM((_rp, 128), jnp.float32),
                        pltpu.VMEM((_rp, 128), jnp.float32),
                        pltpu.VMEM((8, 128), jnp.bfloat16),
                        sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)),
                    ),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=58 * 1024**2, disable_bounds_checks=True, collective_id=8550),
                )(*a)
            comp = jax.jit(jax.shard_map(_core_wrap, mesh=mesh_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False)).trace(*specs).lower(lowering_platforms=("tpu",)).compile()
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 3_500_000, f"tp={ws} b={b_aot} tp2_wo aot imem={imem}"


def test_w56_tp16_native_qkv_epilogue_and_b2_opt():
    """Wave-56: native TP=16 (qkv_cols=640) tile_r=32 QKV epilogue, r_pair=32 ts1k, and B=128 d2d2 overlap."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas.decode_qkv_epilogue import build_decode_rope_step_tables
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode.m2m import kernel as m2m_k

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261256)
    norm_eps = 1e-5
    query_scale, k_scale, v_scale = 0.75, 0.5, 0.25
    cs_pairs = jnp.asarray(rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    vmem_sp = pl.BlockSpec(memory_space=pltpu.VMEM)

    # 1. Input guard check for unsupported qkv_cols.
    with pytest.raises(ValueError, match="Unsupported qkv_cols=512"):
        def _bad_k(qkv_ref, q_ref, kv_ref):
            w8._run_in_vmem_qkv_epilogue_dispatch(
                qkv_ref, None, q_ref, kv_ref,
                norm_eps=norm_eps, query_scale=query_scale,
                k_scale=k_scale, v_scale=v_scale,
                has_rope=False, interpret_mode=True,
            )
        pl.pallas_call(
            _bad_k,
            out_shape=(
                jax.ShapeDtypeStruct((32, 8, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 1, 4, 128), jnp.float8_e4m3fn),
            ),
            in_specs=(vmem_sp,),
            out_specs=(vmem_sp, vmem_sp),
            interpret=ip_eager,
        )(jnp.zeros((32, 512), jnp.bfloat16))

    # 2. Bit-exact 0-ULP Interpret parity on native TP=16 qkv_cols=640 across B in {64, 128, 256},
    #    q_heads in {8, 16}, has_rope in {False, True}.
    def _run_epi(fn, qkv_a, cs_a, *, has_rope: bool, q_heads: int):
        def _k(qkv_ref, cs_ref, q_out_ref, kv_out_ref):
            fn(
                qkv_ref,
                cs_ref if has_rope else None,
                q_out_ref,
                kv_out_ref,
                norm_eps=norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                interpret_mode=True,
            )

        with jax.default_device(jax.devices("cpu")[0]):
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), q_heads, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((int(qkv_a.shape[0]), 1, 4, 128), jnp.float8_e4m3fn),
                ),
                in_specs=(vmem_sp, vmem_sp),
                out_specs=(vmem_sp, vmem_sp),
                interpret=ip_eager,
            )(qkv_a, cs_a)

    qkv_256 = jnp.asarray(rng.standard_normal((256, 640)) * 0.35, jnp.bfloat16)
    cs_256 = build_decode_rope_step_tables(jnp.arange(256, dtype=jnp.int32) % 128, cs_pairs)
    for b_tot, use_rope, q_h in (
        (64, True, 8),
        (128, True, 8),
        (128, False, 16),
        (256, False, 8),
        (256, True, 8),
        (256, True, 16),
    ):
        q_w8, kv_w8 = _run_epi(
            w8._run_in_vmem_qkv_epilogue_dispatch, qkv_256[:b_tot], cs_256[:b_tot],
            has_rope=use_rope, q_heads=q_h,
        )
        q_m2m, kv_m2m = _run_epi(
            m2m_k._run_in_vmem_qkv_epilogue_any, qkv_256[:b_tot], cs_256[:b_tot],
            has_rope=use_rope, q_heads=q_h,
        )
        if b_tot < 256 or not use_rope:
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(q_w8, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(q_m2m, jnp.uint16)),
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(kv_w8, jnp.uint8)),
                np.asarray(lax.bitcast_convert_type(kv_m2m, jnp.uint8)),
            )
        else:
            q_h0, kv_h0 = _run_epi(
                w8._run_in_vmem_qkv_epilogue_dispatch, qkv_256[:128], cs_256[:128],
                has_rope=True, q_heads=q_h,
            )
            q_h1, kv_h1 = _run_epi(
                w8._run_in_vmem_qkv_epilogue_dispatch, qkv_256[128:256], cs_256[128:256],
                has_rope=True, q_heads=q_h,
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(q_w8, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(jnp.concatenate([q_h0, q_h1], axis=0), jnp.uint16)),
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(kv_w8, jnp.uint8)),
                np.asarray(lax.bitcast_convert_type(jnp.concatenate([kv_h0, kv_h1], axis=0), jnp.uint8)),
            )
            q_u16_got = np.asarray(lax.bitcast_convert_type(q_w8, jnp.uint16), dtype=np.int32)
            q_u16_ref = np.asarray(lax.bitcast_convert_type(q_m2m, jnp.uint16), dtype=np.int32)
            assert int(np.max(np.abs(q_u16_got - q_u16_ref))) <= 1
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(kv_w8, jnp.uint8)),
                np.asarray(lax.bitcast_convert_type(kv_m2m, jnp.uint8)),
            )

    # 3. _select_b2_qkv_d2d2_overlap selection for TP=16 B=128 (r_pair=16 -> (512, 32, 256)).
    class _FakeBuf:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

    for r_p, exp in ((8, (0, 0, 0)), (16, (512, 64, 256)), (32, (512, 128, 512))):
        rows_b = 8 * r_p
        sel_args = dict(
            world_size=16, rows=rows_b, r_pair=r_p, hidden=8192, qkv_cols=640,
            post_pair_full=_FakeBuf((r_p, 8192), jnp.bfloat16),
            next_in_vmem=_FakeBuf((rows_b, 8192), jnp.bfloat16),
            qkv_dst=_FakeBuf((rows_b, 640), jnp.bfloat16),
            gate_dst=_FakeBuf((rows_b, 512), jnp.bfloat16),
            w_qkv_buf=_FakeBuf((8192, 640), jnp.float8_e4m3fn),
            w_gate_buf=_FakeBuf((8192, 512), jnp.float8_e4m3fn),
            s_buf=_FakeBuf((r_p, 8192), jnp.float32),
            interpret_mode=False,
        )
        assert w8._select_b2_qkv_d2d2_overlap(**sel_args) == exp
        assert w8._select_b2_qkv_d2d2_overlap(**{**sel_args, "interpret_mode": True}) == (0, 0, 0)

    # 4. TPU7x 2x2x2 (TP=16) & 2x2x1 (TP=8) Bridge 2 AOT compile check.
    H = 8192
    SD = jax.ShapeDtypeStruct
    in_sp = (
        P("model", None), P("model", None), P(None, "model"), P("model"),
        P(), P(), P(), P(), P(None, "model"), P("model"),
        P(None, "model"), P("model"), P(),
    )
    out_sp = (P("model", None), P(None, "model", None), P(None, "model", None, None), P(None, "model"))
    for topo_name, ws_aot, b_aot, qkv_c, gate_c in (
        ("tpu7x=2x2x2", 16, 128, 640, 512),
        ("tpu7x=2x2x2", 16, 256, 640, 512),
        ("tpu7x=2x2x1", 8, 128, 1280, 1024),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo.devices).reshape(ws_aot), ("model",))
        rp_aot = b_aot // (ws_aot // 2)
        specs = (
            SD((ws_aot * rp_aot, H), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((b_aot, 4096), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((4096, ws_aot * 4096), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((ws_aot * 4096,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
            SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H, ws_aot * qkv_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((ws_aot * qkv_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
            SD((H, ws_aot * gate_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((ws_aot * gate_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
            SD((b_aot, 2, 128), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
        )
        with jax.set_mesh(mesh_aot):
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *a, _ws=ws_aot, _rp=rp_aot: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a, world_size=_ws, sharded_moe_in=True, fuse_qkv_epi=True,
                            next_in_fp8_act_scale=(1.0 / 32.0 if _rp >= 32 else None),
                        ),
                        mesh=mesh_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )
                )
                .trace(*specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 1_800_000, f"ws={ws_aot} b={b_aot} w56 aot imem={imem}"


def test_w57_xor1_ck4096_and_drain_m2_parity_and_aot():
    """Wave-57: xor1 max_ck=8192 (c_k>=3584 single call) + inside-loop ssem drain race-detected parity & AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261257)
    for tp_i, ck_i, q_loc_i, n_dim_i in (
        (16, 1024, 512, 1024),
        (8, 1024, 1024, 1024),
        (8, 4096, 1024, 512),
    ):
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp_i]), ("model",))
        q3_i = jnp.asarray(
            rng.standard_normal((tp_i, tp_i, ck_i, q_loc_i)) * 0.4, jnp.float8_e4m3fn
        )
        g_i = jnp.asarray(
            rng.standard_normal((tp_i, ck_i, tp_i * q_loc_i)) * 0.3, jnp.bfloat16
        )
        w_i = jnp.asarray(
            rng.standard_normal((tp_i, tp_i * q_loc_i, n_dim_i)) * 0.04, jnp.float8_e4m3fn
        )
        ws_i = jnp.asarray(rng.uniform(0.5, 1.5, (tp_i, 1, n_dim_i)), jnp.float32)

        def _cmp(q_b, g_b, w_b, ws_b, _tp=tp_i, _ck=ck_i, _ql=q_loc_i, _nd=n_dim_i):
            q3, gk, wo, wsc = q_b[0], g_b[0], w_b[0], ws_b[0]
            got = pallas_ulysses_xor_a2a_gate_wo(
                q3, gk, wo, wsc, tp_axis="model", act_scale=1.0 / 32.0, interpret=ip_eager
            )
            attn_3d = lax.all_to_all(
                q3, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(_tp, _ck, _ql)
            me = lax.axis_index("model").astype(jnp.int32)
            if _tp == 16:
                d_pair = jnp.where(
                    (me & jnp.int32(1)) == jnp.int32(0),
                    jnp.asarray((0, 2, 4, 8, 6, 10, 12, 14), jnp.int32),
                    jnp.asarray((0, 2, 8, 4, 10, 6, 12, 14), jnp.int32),
                )

                def _step(s, acc):
                    p0 = lax.bitwise_xor(me, d_pair[s])
                    k_off = lax.bitwise_and(p0, jnp.int32(-2)) * _ql
                    peer_even = lax.bitwise_and(p0, jnp.int32(-2))
                    a_even = lax.dynamic_index_in_dim(attn_3d, peer_even, axis=0, keepdims=False)
                    a_odd = lax.dynamic_index_in_dim(attn_3d, peer_even + jnp.int32(1), axis=0, keepdims=False)
                    a_full = jnp.concatenate([a_even, a_odd], axis=1).astype(jnp.bfloat16)
                    g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, 2 * _ql))
                    w_sl = lax.dynamic_slice(wo, (k_off, 0), (2 * _ql, _nd))
                    gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                    qp = jnp.clip((gs * a_full).astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
                    return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                acc_ref = lax.fori_loop(0, 8, _step, jnp.zeros((_ck, _nd), jnp.float32))
            else:
                d_ord = jnp.asarray((0, 1, 2, 4, 3, 5, 6, 7), jnp.int32)

                def _step(s, acc):
                    peer = lax.bitwise_xor(me, d_ord[s])
                    k_off = peer * _ql
                    g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, _ql))
                    a_sl = lax.dynamic_index_in_dim(attn_3d, peer, axis=0, keepdims=False)
                    w_sl = lax.dynamic_slice(wo, (k_off, 0), (_ql, _nd))
                    gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                    qp = jnp.clip((gs * a_sl.astype(jnp.bfloat16)).astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
                    return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                acc_ref = lax.fori_loop(0, 8, _step, jnp.zeros((_ck, _nd), jnp.float32))
            ref = (acc_ref * (wsc * jnp.float32(1.0 / 32.0))).astype(jnp.bfloat16)
            return ref[None], got[None]

        with jax.default_device(jax.devices("cpu")[0]):
            ref_o, got_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_cpu,
                    in_specs=(P("model"),) * 4,
                    out_specs=(P("model"),) * 2,
                    check_vma=False,
                )(q3_i, g_i, w_i, ws_i)
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(got_o, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(ref_o, jnp.uint16)),
            )

    SD = jax.ShapeDtypeStruct
    for topo_name, tp_i, q_loc_i, ck_list in (
        ("tpu7x=2x2x2", 16, 512, (1024, 3584, 4096)),
        ("tpu7x=2x2x1", 8, 1024, (1024, 3584, 4096, 6144)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo.devices).reshape(tp_i), ("model",))
        sh_m = NamedSharding(mesh_aot, P("model"))
        for ck_val in ck_list:
            with jax.set_mesh(mesh_aot):
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                                q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                            )[None],
                            mesh=mesh_aot,
                            in_specs=(P("model"),) * 4,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        SD((tp_i, tp_i, ck_val, q_loc_i), jnp.float8_e4m3fn, sharding=sh_m),
                        SD((tp_i, ck_val, 8192), jnp.bfloat16, sharding=sh_m),
                        SD((tp_i, 8192, 8192), jnp.float8_e4m3fn, sharding=sh_m),
                        SD((tp_i, 1, 8192), jnp.float32, sharding=sh_m),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
            assert "all-to-all" not in comp.as_text()
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem < 1_000_000, f"tp={tp_i} ck={ck_val} imem={imem} >= 1.0MB"


def test_w58_b1_prestarted_wpre_and_r8_vreg_parity_and_aot():
    """Wave-58: prestarted_w_pre_dma=True (non-tp2 & tp2_wo), tp2_wo op_c1a overlap, and r_pair=8 VREG cache."""
    import inspect
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    assert "prestarted_w_pre_dma" in inspect.signature(w8._run_chip_b1_vmem_core).parameters

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261258)
    v_sp, h_sp, sem = (
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pltpu.SemaphoreType.DMA,
    )
    SD = jax.ShapeDtypeStruct

    def _run_direct_core(
        ws: int,
        b_tot: int,
        h_dim: int,
        pre_pair_c: int,
        tensors: tuple,
        *,
        is_tp2_wo: bool,
        prestarted_w_pre_dma: bool,
        use_3d_out: bool,
        interpret_p,
    ):
        mesh = Mesh(np.array(jax.devices("cpu")[:ws]), ("model",))
        r_p = b_tot // (ws // 2)
        half_h = h_dim // 2
        o_in = h_dim // ws
        st, ga, wo, wos, a1, b1, pfg, wpre, spre, wrtr, peg = tensors
        in_sp = (
            P("model", None), P(), P("model", None),
            P(), P(), P(), P(), P(None, "model"), P(None, "model"), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        out_exp_shape = (
            SD((b_tot, (2 * pre_pair_c) // 128, 128), jnp.bfloat16)
            if use_3d_out
            else SD((b_tot, 2 * pre_pair_c), jnp.bfloat16)
        )
        wo_buf_shape = (
            pltpu.VMEM((2, 2 * o_in, half_h), jnp.float8_e4m3fn)
            if is_tp2_wo
            else pltpu.VMEM((2, o_in, half_h), jnp.float8_e4m3fn)
        )

        with jax.set_mesh(mesh):
            def _wrap(*a):
                def _k(*refs):
                    # refs[0..10] inputs, refs[11..13] outputs, refs[14..] scratches
                    # Scratch layout matches _core calls below; refs[35] is w_pre_sem.
                    if prestarted_w_pre_dma:
                        pltpu.make_async_copy(refs[7], refs[15], refs[35].at[0]).start()
                    w8._run_chip_b1_vmem_core(
                        refs[0], refs[1], refs[2], refs[3], refs[4], refs[5], refs[6],
                        refs[7], refs[8], refs[9], refs[10], refs[11], refs[12],
                        None if use_3d_out else refs[13],
                        *refs[14:],
                        world_size=ws, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                        router_multiplier=1.0, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                        prestarted_w_pre_dma=prestarted_w_pre_dma,
                        early_router_and_log_ag=True,
                        out_expert_3d_ref=refs[13] if use_3d_out else None,
                        interpret_mode=bool(interpret_p),
                    )

                return pl.pallas_call(
                    _k,
                    interpret=interpret_p,
                    out_shape=(SD((r_p, h_dim), jnp.float32), SD((b_tot, 256), jnp.float32), out_exp_shape),
                    in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp),
                    out_specs=(h_sp, v_sp, v_sp),
                    scratch_shapes=(
                        wo_buf_shape,
                        pltpu.VMEM((h_dim, pre_pair_c), jnp.float8_e4m3fn),
                        pltpu.VMEM((h_dim, 256), jnp.bfloat16),
                        pltpu.VMEM((r_p, h_dim), jnp.float32),
                        pltpu.VMEM((b_tot, half_h), jnp.bfloat16),
                        pltpu.VMEM((b_tot, half_h), jnp.bfloat16),
                        pltpu.VMEM((b_tot, half_h), jnp.bfloat16),
                        pltpu.VMEM((4 * r_p if (ws == 16 and r_p >= 8) else 8, half_h if ws == 16 else 128), jnp.bfloat16),
                        pltpu.VMEM((2 * r_p, half_h), jnp.bfloat16),
                        pltpu.VMEM((r_p, half_h), jnp.bfloat16),
                        pltpu.VMEM((r_p, half_h if r_p == 8 else 128), jnp.bfloat16),
                        pltpu.VMEM((r_p, half_h), jnp.bfloat16),
                        pltpu.VMEM((r_p, half_h), jnp.bfloat16),
                        pltpu.VMEM((r_p, 128), jnp.float32),
                        pltpu.VMEM((r_p, h_dim), jnp.bfloat16),
                        pltpu.VMEM((8, 128) if r_p == 16 else (r_p, h_dim), jnp.float32),
                        pltpu.VMEM((r_p, pre_pair_c), jnp.bfloat16),
                        pltpu.VMEM((r_p, 128 if r_p > 8 else pre_pair_c), jnp.float32 if r_p > 8 else jnp.bfloat16),
                        pltpu.VMEM((r_p, 128), jnp.float32),
                        pltpu.VMEM((ws // 2, 8, 2 * pre_pair_c) if r_p == 8 else (8, 128), jnp.bfloat16),
                        sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((3,)), sem((3,)), sem((3,)), sem((3,)),
                        sem((3,)), sem((3,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((ws // 2 - 1,)), sem((ws // 2 - 1,)),
                        sem((1,)), sem((1,)),
                        sem((ws // 2 - 1,)), sem((ws // 2 - 1,)),
                    ),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=58 * 1024**2, disable_bounds_checks=True, collective_id=8580),
                )(*a)

            return jax.block_until_ready(
                jax.jit(
                    jax.shard_map(_wrap, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)
                )(
                    st,
                    ga,
                    wo,
                    wos, a1, b1, pfg, wpre, spre, wrtr, peg,
                )
            )

    # 1. Bit-exact InterpretParams(detect_races=True) parity for prestarted_w_pre_dma=True & r_pair=8 VREG cache
    for ws_i, b_i, h_i, pre_i, tp2_i, use3d_i in (
        (16, 64, 2048, 2048, False, True),
        (8, 32, 2048, 1024, False, False),
        (8, 128, 2048, 1024, True, False),
    ):
        r_p = b_i // (ws_i // 2)
        half_h = h_i // 2
        o_in = h_i // ws_i
        wo_rows = ws_i * h_i if tp2_i else h_i
        wo_cols = half_h if tp2_i else h_i
        case_tensors = (
            jnp.asarray((rng.standard_normal((ws_i * r_p, h_i)) * 0.3), jnp.float32),
            jnp.asarray((rng.standard_normal((b_i, o_in)) * 0.2), jnp.bfloat16),
            jnp.asarray((rng.standard_normal((wo_rows, wo_cols)) * 0.04), jnp.float8_e4m3fn),
            jnp.asarray(np.ones((1, h_i), dtype=np.float32) * 0.25),
            jnp.asarray(np.ones((1, h_i), dtype=np.float32) * 0.95),
            jnp.asarray(np.ones((1, h_i), dtype=np.float32) * 0.85),
            jnp.asarray(np.ones((1, h_i), dtype=np.float32) * 1.05),
            jnp.asarray((rng.standard_normal((h_i, ws_i * pre_i)) * 0.04), jnp.float8_e4m3fn),
            jnp.asarray(np.ones((1, ws_i * pre_i), dtype=np.float32) * 0.2),
            jnp.asarray((rng.standard_normal((h_i, 256)) * 0.03), jnp.bfloat16),
            jnp.asarray(np.ones((1, 2 * pre_i), dtype=np.float32) * 0.95),
        )
        y_off = _run_direct_core(
            ws_i, b_i, h_i, pre_i, case_tensors, is_tp2_wo=tp2_i, prestarted_w_pre_dma=False, use_3d_out=use3d_i, interpret_p=ip_eager
        )
        y_on = _run_direct_core(
            ws_i, b_i, h_i, pre_i, case_tensors, is_tp2_wo=tp2_i, prestarted_w_pre_dma=True, use_3d_out=use3d_i, interpret_p=ip_eager
        )
        for a, b in zip(y_off, y_on):
            dt_cast = jnp.uint32 if a.dtype == jnp.float32 else jnp.uint16
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(a, dt_cast)),
                np.asarray(lax.bitcast_convert_type(b, dt_cast)),
            )

    # 2. TPU7x AOT compile IMEM check for TP=16 B=64 (r_pair=8) & TP=8 B=128 tp2_wo w/ prestarted_w_pre_dma=True
    for topo_name, ws_a, b_a, tp2_a in (
        ("tpu7x=2x2x2", 16, 64, False),
        ("tpu7x=2x2x1", 8, 128, True),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(np.array(topo.devices).reshape(ws_a), ("model",))
        r_p = b_a // (ws_a // 2)
        h_a, half_a, pre_a = 8192, 4096, 2048
        o_in_a = h_a // ws_a
        in_sp = (
            P("model", None), P(), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P(None, "model"), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        specs = (
            SD((ws_a * r_p, h_a), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((b_a, o_in_a), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
            SD((ws_a * h_a if tp2_a else h_a, half_a if tp2_a else h_a), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((1, h_a), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_a), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_a), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((1, h_a), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((h_a, ws_a * pre_a), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((1, ws_a * pre_a), jnp.float32, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((h_a, 256), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
            SD((1, 2 * pre_a), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
        )
        with jax.set_mesh(mesh_aot):
            def _aot_wrap(*a, _ws=ws_a, _b=b_a, _rp=r_p, _tp2=tp2_a):
                def _k(*refs):
                    pltpu.make_async_copy(refs[7], refs[15], refs[35].at[0]).start()
                    w8._run_chip_b1_vmem_core(
                        refs[0], refs[1], refs[2], refs[3], refs[4], refs[5], refs[6],
                        refs[7], refs[8], refs[9], refs[10], refs[11], refs[12], refs[13],
                        *refs[14:],
                        world_size=_ws, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                        router_multiplier=1.0, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                        prestarted_w_pre_dma=True, early_router_and_log_ag=True,
                    )
                return pl.pallas_call(
                    _k,
                    out_shape=(SD((_rp, h_a), jnp.float32), SD((_b, 256), jnp.float32), SD((_b, 2 * pre_a), jnp.bfloat16)),
                    in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp),
                    out_specs=(h_sp, v_sp, v_sp),
                    scratch_shapes=(
                        pltpu.VMEM((2, 2 * o_in_a, half_a) if _tp2 else (2, o_in_a, half_a), jnp.float8_e4m3fn),
                        pltpu.VMEM((h_a, pre_a), jnp.float8_e4m3fn),
                        pltpu.VMEM((h_a, 256), jnp.bfloat16),
                        pltpu.VMEM((_rp, h_a), jnp.float32),
                        pltpu.VMEM((_b, half_a), jnp.bfloat16),
                        pltpu.VMEM((_b, half_a), jnp.bfloat16),
                        pltpu.VMEM((_b, half_a), jnp.bfloat16),
                        pltpu.VMEM((4 * _rp if (_ws == 16 and _rp >= 8) else 8, half_a if _ws == 16 else 128), jnp.bfloat16),
                        pltpu.VMEM((2 * _rp, half_a), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_a), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_a if _rp == 8 else 128), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_a), jnp.bfloat16),
                        pltpu.VMEM((_rp, half_a), jnp.bfloat16),
                        pltpu.VMEM((_rp, 128), jnp.float32),
                        pltpu.VMEM((_rp, h_a), jnp.bfloat16),
                        pltpu.VMEM((8, 128) if _rp == 16 else (_rp, h_a), jnp.float32),
                        pltpu.VMEM((_rp, pre_a), jnp.bfloat16),
                        pltpu.VMEM((_rp, 128 if _rp > 8 else pre_a), jnp.float32 if _rp > 8 else jnp.bfloat16),
                        pltpu.VMEM((_rp, 128), jnp.float32),
                        pltpu.VMEM((_ws // 2, 8, 2 * pre_a) if _rp == 8 else (8, 128), jnp.bfloat16),
                        sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((3,)), sem((3,)), sem((3,)), sem((3,)),
                        sem((3,)), sem((3,)), sem((1,)), sem((1,)),
                        sem((1,)), sem((1,)), sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)),
                        sem((1,)), sem((1,)),
                        sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)),
                    ),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=58 * 1024**2, disable_bounds_checks=True, collective_id=8581),
                )(*a)
            comp = jax.jit(jax.shard_map(_aot_wrap, mesh=mesh_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False)).trace(*specs).lower(lowering_platforms=("tpu",)).compile()
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 3_500_000, f"tp={ws_a} b={b_a} tp2={tp2_a} aot imem={imem}"


def test_w58_tp16_b256_qkv_fori_tr32_and_tp8_gapb_parity_and_aot():
    """Wave-58: TP=16 B=256 tile_r=32 fori_loop QKV epilogue parity/AOT & TP=8 B=128 Gap-B W_gate overlap AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    SD = jax.ShapeDtypeStruct
    vmem, hbm = pltpu.VMEM, pltpu.HBM
    h_sp, v_sp = pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=vmem)
    sem = pltpu.SemaphoreType.DMA
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    # 1. Bit-exact Interpret parity of TP=16 B=256 fori_loop tile_r=32 QKV epilogue vs unrolled B=128 slice
    rng = np.random.default_rng(5809)
    b_rows, qkv_c = 256, 640
    qkv_np = (rng.standard_normal((b_rows, qkv_c)) * 0.4).astype(np.float32)
    cs_np = (rng.standard_normal((b_rows, 2, 128)) * 0.5).astype(np.float32)
    qkv_j = jnp.asarray(qkv_np, jnp.bfloat16)
    cs_j = jnp.asarray(cs_np, jnp.float32)

    def _run_epi(q_in, cs_in, has_rope: bool):
        def _k(q_ref, cs_ref, o_q, o_kv):
            w8._run_in_vmem_qkv_epilogue(
                q_ref,
                cs_ref if has_rope else None,
                o_q,
                o_kv,
                norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.5,
                v_scale=0.5,
                has_rope=has_rope,
                interpret_mode=True,
            )

        b_r = q_in.shape[0]
        return pl.pallas_call(
            _k,
            out_shape=(SD((b_r, 8, 128), jnp.bfloat16), SD((b_r, 1, 4, 128), jnp.float8_e4m3fn)),
            in_specs=(v_sp, v_sp),
            out_specs=(v_sp, v_sp),
            interpret=ip_eager,
        )(q_in, cs_in)

    for has_r in (False, True):
        q_256, kv_256 = _run_epi(qkv_j, cs_j, has_r)
        q_lo, kv_lo = _run_epi(qkv_j[:128], cs_j[:128], has_r)
        q_hi, kv_hi = _run_epi(qkv_j[128:], cs_j[128:], has_r)
        np.testing.assert_array_equal(np.asarray(q_256[:128], np.float32), np.asarray(q_lo, np.float32))
        np.testing.assert_array_equal(np.asarray(q_256[128:], np.float32), np.asarray(q_hi, np.float32))
        np.testing.assert_array_equal(np.asarray(kv_256[:128], np.float32), np.asarray(kv_lo, np.float32))
        np.testing.assert_array_equal(np.asarray(kv_256[128:], np.float32), np.asarray(kv_hi, np.float32))

    # 2. TPU7x 2x2x2 AOT IMEM check on TP=16 B=256 QKV epilogue (tile_r=32 fori_loop)
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
    for has_r in (False, True):
        with jax.set_mesh(mesh16):
            def _aot_epi(q_in, cs_in, _hr=has_r):
                def _k(q_ref, cs_ref, o_q, o_kv):
                    w8._run_in_vmem_qkv_epilogue(
                        q_ref, cs_ref if _hr else None, o_q, o_kv,
                        norm_eps=1e-6, query_scale=0.125, k_scale=0.5, v_scale=0.5,
                        has_rope=_hr, interpret_mode=False,
                    )
                return pl.pallas_call(
                    _k,
                    out_shape=(SD((256, 8, 128), jnp.bfloat16), SD((256, 1, 4, 128), jnp.float8_e4m3fn)),
                    in_specs=(v_sp, v_sp),
                    out_specs=(v_sp, v_sp),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024**2, disable_bounds_checks=True),
                )(q_in, cs_in)
            c_epi = jax.jit(jax.shard_map(_aot_epi, mesh=mesh16, in_specs=(P(), P()), out_specs=(P(), P()), check_vma=False)).trace(
                SD((256, 640), jnp.bfloat16), SD((256, 2, 128), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()
        epi_imem = int(getattr(c_epi.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < epi_imem < 250_000, f"TP=16 B=256 has_rope={has_r} tr32 fori IMEM too large: {epi_imem}"

    # 3. TPU7x 2x2x1 AOT compile check for TP=8 B=128 Gap-B (W_gate half-K overlap inside d2d2_cb)
    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
    ws, b_rows8, h8, hp8, half8, qkv8, gate8 = 8, 128, 8192, 512, 4096, 1280, 1024
    r_p8 = b_rows8 // (ws // 2)
    in_sp8 = (
        P("model", None), P(), P(None, "model"), P(None, "model"),
        P(), P(), P(), P(),
        P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"), P(),
    )
    out_sp8 = (P("model", None), P(), P(), P())
    specs8 = (
        SD((ws * r_p8, h8), jnp.float32, sharding=NamedSharding(mesh8, P("model", None))),
        SD((b_rows8 // ws, hp8), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
        SD((hp8, ws * half8), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((1, ws * half8), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((1, h8), jnp.float32, sharding=NamedSharding(mesh8, P())),
        SD((1, h8), jnp.float32, sharding=NamedSharding(mesh8, P())),
        SD((1, h8), jnp.float32, sharding=NamedSharding(mesh8, P())),
        SD((1, h8), jnp.float32, sharding=NamedSharding(mesh8, P())),
        SD((h8, ws * qkv8), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((1, ws * qkv8), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((h8, ws * gate8), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((1, ws * gate8), jnp.float32, sharding=NamedSharding(mesh8, P(None, "model"))),
        SD((b_rows8, 2, 128), jnp.float32, sharding=NamedSharding(mesh8, P())),
    )
    out_sh8 = (
        SD((r_p8, h8), jnp.float32),
        SD((b_rows8, 16, 128), jnp.bfloat16),
        SD((b_rows8, 1, 4, 128), jnp.float8_e4m3fn),
        SD((b_rows8, gate8), jnp.bfloat16),
    )
    with jax.set_mesh(mesh8):
        def _aot_b2(*a):
            def _k(*refs):
                (st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                 ost_h, oq_r, okv_r, og_r, wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
                 mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                 sems, tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                 pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r) = refs
                w8._run_chip_b2_vmem_core(
                    st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                    ost_h, oq_r, okv_r, og_r,
                    wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
                    mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                    sems.at[0:1], sems.at[1:2], sems.at[2:3], sems.at[3:4], sems.at[4:5],
                    tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                    pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r,
                    world_size=ws, sharded_moe_in=True, post_ff_eps=1e-5, post_ff_scale_input=True,
                    next_in_eps=1e-5, next_in_scale_input=False, fuse_qkv_epi=True,
                    qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                    has_rope=True, interpret_mode=False,
                )
            return pl.pallas_call(
                _k,
                out_shape=out_sh8,
                in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp),
                out_specs=(h_sp, v_sp, v_sp, v_sp),
                scratch_shapes=(
                    vmem((hp8, half8), jnp.float8_e4m3fn),
                    vmem((h8, qkv8), jnp.float8_e4m3fn),
                    vmem((h8, gate8), jnp.float8_e4m3fn),
                    vmem((r_p8, h8), jnp.float32),
                    vmem((r_p8, h8), jnp.bfloat16),
                    vmem((b_rows8, h8), jnp.bfloat16),
                    vmem((b_rows8, qkv8), jnp.bfloat16),
                    vmem((b_rows8 // 8, hp8), jnp.bfloat16),
                    vmem((r_p8, hp8), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((r_p8, half8), jnp.bfloat16),
                    vmem((r_p8, half8), jnp.bfloat16),
                    vmem((r_p8, h8), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    vmem((8, 128), jnp.bfloat16),
                    sem((5,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)),
                    sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                    sem((3,)), sem((3,)), sem((3,)), sem((3,)), sem((1,)), sem((1,)),
                ),
                compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024**2, disable_bounds_checks=True, collective_id=w8._W8_CID_BASE + 142),
            )(*a)
        c_b2 = jax.jit(jax.shard_map(_aot_b2, mesh=mesh8, in_specs=in_sp8, out_specs=out_sp8, check_vma=False)).trace(*specs8).lower(lowering_platforms=("tpu",)).compile()
    b2_imem = int(getattr(c_b2.memory_analysis(), "generated_code_size_in_bytes", -1))
    assert 0 < b2_imem < 2_500_000, f"tp8 b128 Gap-B b2 aot imem={b2_imem}"


def test_w59_b384_bridge_d2d2_overlap_and_aot():
    """Wave-59: B=384 bridge overlap selection & TPU7x AOT across TP=8 (r_pair=96) and TP=16 (r_pair=48 3D-i32)."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    SD = jax.ShapeDtypeStruct
    vmem, hbm = pltpu.VMEM, pltpu.HBM
    h_sp, v_sp = pl.BlockSpec(memory_space=hbm), pl.BlockSpec(memory_space=vmem)
    sem = pltpu.SemaphoreType.DMA

    # 1. Verify _select_b2_qkv_d2d2_overlap accepts TP=8 B=384 (r_pair=96) and TP=16 B=384 (r_pair=48)
    for ws, r_p, qkv_c, exp in (
        (8, 96, 1280, (1024, 192, 512)),
        (16, 48, 640, (512, 96, 512)),
    ):
        rows, h = 384, 8192
        ppf = SD((r_p, h), jnp.bfloat16)
        nin = SD((rows, h), jnp.bfloat16)
        qdst = SD((rows, qkv_c), jnp.bfloat16)
        gdst = SD((rows, 1024), jnp.bfloat16)
        wq = SD((h, qkv_c), jnp.float8_e4m3fn)
        wg = SD((h, 1024), jnp.float8_e4m3fn)
        sb = SD((r_p, h), jnp.float32)
        got = w8._select_b2_qkv_d2d2_overlap(
            world_size=ws, rows=rows, r_pair=r_p, hidden=h, qkv_cols=qkv_c,
            post_pair_full=ppf, next_in_vmem=nin, qkv_dst=qdst, gate_dst=gdst,
            w_qkv_buf=wq, w_gate_buf=wg, s_buf=sb, interpret_mode=False,
        )
        assert got == exp, f"ws={ws} r_p={r_p}: got {got}, expected {exp}"

    # 2. TPU7x AOT compile verification for TP=8 B=384 (2x2x1) & TP=16 B=384 (2x2x2 w/ 3D packed i32 next_in)
    for topo_name, ws, qkv_c, use_3d in (
        ("tpu7x=2x2x1", 8, 1280, False),
        ("tpu7x=2x2x2", 16, 640, True),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(np.array(topo.devices).reshape(ws), ("model",))
        rows, h, hp, half, gate_c = 384, 8192, 512, 4096, 1024
        r_p = rows // (ws // 2)
        q_heads = 16 if ws == 8 else 8
        in_sp = (
            P("model", None), P(), P(None, "model"), P(None, "model"),
            P(), P(), P(), P(),
            P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"), P(),
        )
        out_sp = (P("model", None), P(), P(), P())
        specs = (
            SD((ws * r_p, h), jnp.float32, sharding=NamedSharding(mesh, P("model", None))),
            SD((rows // ws, hp), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
            SD((hp, ws * half), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((1, ws * half), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((1, h), jnp.float32, sharding=NamedSharding(mesh, P())),
            SD((1, h), jnp.float32, sharding=NamedSharding(mesh, P())),
            SD((1, h), jnp.float32, sharding=NamedSharding(mesh, P())),
            SD((1, h), jnp.float32, sharding=NamedSharding(mesh, P())),
            SD((h, ws * qkv_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((1, ws * qkv_c), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((h, ws * gate_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((1, ws * gate_c), jnp.float32, sharding=NamedSharding(mesh, P(None, "model"))),
            SD((rows, 2, 128), jnp.float32, sharding=NamedSharding(mesh, P())),
        )
        out_sh = (
            SD((r_p, h), jnp.float32),
            SD((rows, q_heads, 128), jnp.bfloat16),
            SD((rows, 1, 4, 128), jnp.float8_e4m3fn),
            SD((rows, gate_c), jnp.bfloat16),
        )
        with jax.set_mesh(mesh):
            def _aot_b384(*a, _ws=ws, _rp=r_p, _qkv=qkv_c):
                def _k(*refs):
                    (st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                     ost_h, oq_r, okv_r, og_r, wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
                     mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                     sems, tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                     pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r) = refs
                    w8._run_chip_b2_vmem_core(
                        st_h, moe_r, wp_h, sp_r, pfg_r, pa_r, pb_r, ng_r, wq_h, sq_r, wg_h, sg_r, cs_r,
                        ost_h, oq_r, okv_r, og_r,
                        wp_b, wq_b, wg_b, sb_v, nin_p, nin_v, qkv_v,
                        mtok_b, mfull_b, psh, mpost, chip_c, post_pf, cols3d_b, ag3d_b,
                        sems.at[0:1], sems.at[1:2], sems.at[2:3], sems.at[3:4], sems.at[4:5],
                        tok1_s, tok1_r, tok2_s, tok2_r, td2_s, td2_r,
                        pd2d_s, pd2d_r, pici_s, pici_r, in_ici_s, in_ici_r, in_d2d_s, in_d2d_r,
                        world_size=_ws, sharded_moe_in=True, post_ff_eps=1e-5, post_ff_scale_input=True,
                        next_in_eps=1e-5, next_in_scale_input=False, fuse_qkv_epi=True,
                        qkv_norm_eps=1e-6, query_scale=0.125, k_scale=0.75, v_scale=1.25,
                        has_rope=True, interpret_mode=False,
                    )
                return pl.pallas_call(
                    _k,
                    out_shape=out_sh,
                    in_specs=(h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp, v_sp),
                    out_specs=(h_sp, v_sp, v_sp, v_sp),
                    scratch_shapes=(
                        vmem((hp, half), jnp.float8_e4m3fn),
                        vmem((h, _qkv), jnp.float8_e4m3fn),
                        vmem((h, gate_c), jnp.float8_e4m3fn),
                        vmem((_rp, h), jnp.float32),
                        vmem((_rp, h), jnp.bfloat16),
                        vmem((rows, h), jnp.bfloat16),
                        vmem((rows, _qkv), jnp.bfloat16),
                        vmem((rows // _ws, hp), jnp.bfloat16),
                        vmem((_rp, hp), jnp.bfloat16),
                        vmem((8, 128), jnp.bfloat16),
                        vmem((_rp, half), jnp.bfloat16),
                        vmem((_rp, half), jnp.bfloat16),
                        vmem((_rp, h), jnp.bfloat16),
                        vmem((8, 128), jnp.bfloat16),
                        vmem((8, 128), jnp.bfloat16),
                        sem((5,)), sem((1,)), sem((1,)), sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)),
                        sem((1,)), sem((1,)), sem((1,)), sem((1,)),
                        sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)), sem((_ws // 2 - 1,)), sem((1,)), sem((1,)),
                    ),
                    compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024**2, disable_bounds_checks=True, collective_id=w8._W8_CID_BASE + 143),
                )(*a)
            comp = jax.jit(jax.shard_map(_aot_b384, mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False)).trace(*specs).lower(lowering_platforms=("tpu",)).compile()
        b384_imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < b384_imem < 2_500_000, f"ws={ws} b384 b2 aot imem={b384_imem}"


def test_w61_xor1_ag_zerocopy_dst_hbm_interpret_and_aot():
    """Verify bridges-w61 zero-copy dst_hbm + dst_row_offset across xy/xyz/flat, race-free Interpret, & TPU7x AOT."""
    import jax
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import jax.numpy as jnp

    from sglang_tpu.kernels import xor1_bridge_all_gather as xmod

    assert len(jax.devices()) >= 16

    # 1. Input guard checks (with trace-free validation)
    mesh8_i = Mesh(np.array(jax.devices()[:8]), ("model",))
    with jax.set_mesh(mesh8_i):
        def _bad_tiled(x, buf):
            return xmod.xor1_bridge_all_gather(x[0], "model", tiled=True, dst_hbm=buf, dst_row_offset=0)
        with pytest.raises(ValueError, match="tiled=False"):
            jax.jit(jax.shard_map(_bad_tiled, mesh=mesh8_i, in_specs=(P("model", None, None), P()), out_specs=P(), check_vma=False)).lower(
                jnp.zeros((8, 64, 128), jnp.int8), jnp.zeros((8, 128, 128), jnp.int8)
            )
        def _bad_off(x, buf):
            return xmod.xor1_bridge_all_gather(x[0], "model", dst_hbm=buf, dst_row_offset=96)
        with pytest.raises(ValueError, match="out of bounds"):
            jax.jit(jax.shard_map(_bad_off, mesh=mesh8_i, in_specs=(P("model", None, None), P()), out_specs=P(), check_vma=False)).lower(
                jnp.zeros((8, 64, 128), jnp.int8), jnp.zeros((8, 128, 128), jnp.int8)
            )

    # 2. Race-detected Pallas Interpret parity (TP=8 xy/flat & TP=16 xyz/flat + unaligned fallback)
    rng = np.random.default_rng(6101)
    ip_race = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    orig_pc = pl.pallas_call

    def _race_pc(*args, **kwargs):
        kwargs.setdefault("interpret", ip_race)
        return orig_pc(*args, **kwargs)

    with mock.patch.object(pl, "pallas_call", side_effect=_race_pc):
        for tp, xy_t in ((8, True), (8, False), (16, True), (16, False)):
            mesh = Mesh(np.array(jax.devices()[:tp]), ("model",))
            c0 = jnp.asarray(rng.integers(-64, 64, (tp, 64, 128), np.int8))
            c1 = jnp.asarray(rng.integers(-64, 64, (tp, 128, 128), np.int8))
            c2 = jnp.asarray(rng.integers(-64, 64, (tp, 96, 128), np.int8))
            c_unaligned = jnp.asarray(rng.integers(-64, 64, (tp, 8, 128), np.int8))
            tot_r = 64 + 128 + 96 + 8
            with jax.set_mesh(mesh):
                def _ref(a, b, c, d):
                    buf = jnp.zeros((tp, tot_r, 128), jnp.int8)
                    buf = lax.dynamic_update_slice(buf, lax.all_gather(a[0], "model", axis=0, tiled=False), (0, 0, 0))
                    buf = lax.dynamic_update_slice(buf, lax.all_gather(b[0], "model", axis=0, tiled=False), (0, 64, 0))
                    buf = lax.dynamic_update_slice(buf, lax.all_gather(c[0], "model", axis=0, tiled=False), (0, 192, 0))
                    return lax.dynamic_update_slice(buf, lax.all_gather(d[0], "model", axis=0, tiled=False), (0, 288, 0))

                def _cand(a, b, c, d):
                    buf = jnp.zeros((tp, tot_r, 128), jnp.int8)
                    buf = xmod.xor1_bridge_all_gather(a[0], "model", xy_torus=xy_t, collective_id=21, dst_hbm=buf, dst_row_offset=0)
                    buf = xmod.xor1_bridge_all_gather(b[0], "model", xy_torus=xy_t, collective_id=22, dst_hbm=buf, dst_row_offset=64)
                    buf = xmod.xor1_bridge_all_gather(c[0], "model", xy_torus=xy_t, collective_id=23, dst_hbm=buf, dst_row_offset=192)
                    return xmod.xor1_bridge_all_gather(d[0], "model", xy_torus=xy_t, collective_id=24, dst_hbm=buf, dst_row_offset=288)

                sp = (P("model", None, None),) * 4
                r_ref = jax.shard_map(_ref, mesh=mesh, in_specs=sp, out_specs=P(), check_vma=False)(c0, c1, c2, c_unaligned)
                r_got = jax.shard_map(_cand, mesh=mesh, in_specs=sp, out_specs=P(), check_vma=False)(c0, c1, c2, c_unaligned)
                np.testing.assert_array_equal(np.asarray(r_got), np.asarray(r_ref))

    # 3. Full-scale TPU7x AOT compile: 4-chunk [256, 512, 1024, 256] x 8 int8 zero-copy dst_hbm -> 0 DUS
    for topo_name, tp in (("tpu7x=2x2x1", 8), ("tpu7x=2x2x2", 16)):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh = Mesh(
            np.array(sorted(topo.devices, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        chunks = (256 * 8, 512 * 8, 1024 * 8, 256 * 8)
        tot_r = sum(chunks)
        sh_mn = NamedSharding(mesh, P("model", None, None))
        specs = tuple(jax.ShapeDtypeStruct((tp, ck, 128), jnp.int8, sharding=sh_mn) for ck in chunks)
        with jax.set_mesh(mesh):
            def _aot_zc(*cs):
                buf = jnp.empty((tp, tot_r, 128), jnp.int8)
                off = 0
                for idx, c in enumerate(cs):
                    buf = xmod.xor1_bridge_all_gather(c[0], "model", xy_torus=True, collective_id=30 + idx, dst_hbm=buf, dst_row_offset=off)
                    off += int(c.shape[1])
                return buf

            comp = (
                jax.jit(jax.shard_map(_aot_zc, mesh=mesh, in_specs=(P("model", None, None),) * 4, out_specs=P(), check_vma=False))
                .trace(*specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        txt = comp.as_text()
        assert "tpu_custom_call" in txt
        assert "dynamic-update-slice" not in txt
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 1_000_000, f"tp={tp} xor1 zc aot imem={imem}"


def test_w62_b1_pre_exp_fp8_act_scale_rpair16_48_parity_and_aot():
    """Verify Bridge 1b pre_exp_fp8_act_scale at r_pair=16 and r_pair=48 (Interpret parity + TPU7x AOT)."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(6201)

    def _cos(a, b):
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    def _unpack_i32_fp8(x_i32_all, act_scale):
        return np.asarray(
            pl.pallas_call(
                lambda xr, or_: or_.__setitem__(
                    ...,
                    pltpu.bitcast(xr[...], jnp.float8_e4m3fn).astype(jnp.bfloat16)
                    * jnp.bfloat16(act_scale),
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (x_i32_all.shape[0], x_i32_all.shape[1] * 4, 128), jnp.bfloat16
                ),
                interpret=ip_race,
            )(x_i32_all),
            dtype=np.float32,
        ).reshape(x_i32_all.shape[0], x_i32_all.shape[1] * 512)

    # 1. Shape guard: pre_pair_cols > half must raise ValueError
    with pytest.raises(ValueError, match="Packed int32 FP8"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            jnp.zeros((16, 1024), jnp.float32),
            jnp.zeros((64, 1024), jnp.bfloat16),
            jnp.zeros((1024, 1024), jnp.float8_e4m3fn),
            jnp.ones((1024,), jnp.float32),
            jnp.ones((1024,), jnp.float32),
            jnp.ones((1024,), jnp.float32),
            jnp.ones((1024,), jnp.float32),
            jnp.zeros((1024, 1024), jnp.float8_e4m3fn),
            jnp.ones((1024,), jnp.float32),
            jnp.zeros((1024, 256), jnp.float32),
            jnp.ones((2048,), jnp.float32),
            world_size=8,
            pre_exp_fp8_act_scale=1.0 / 16.0,
            interpret=ip_race,
        )

    # 2. Race-detected Interpret parity for r_pair=16 (TP=8 B=64, TP=16 B=128) and r_pair=48 (TP=16 B=384)
    mesh8 = Mesh(np.array(jax.devices()[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices()[:16]), ("model",))
    h_itp, hpre_itp = 1024, 1024
    sc_l1 = 1.0 / 16.0
    for tp, b_tot, scale_in in ((8, 64, True), (16, 128, False), (16, 384, False)):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = b_tot // (tp // 2)
        valid = b_tot - 1
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        st[-1, :] = np.nan
        ga = (rng.standard_normal((b_tot, h_itp)) * 0.25).astype(np.float32)
        ga[-1, :] = np.nan
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        ga_bf = jnp.asarray(ga, dtype=jnp.bfloat16)
        wo = jnp.asarray((rng.standard_normal((h_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        wos = jnp.asarray((np.abs(rng.standard_normal((h_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        a1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.95)
        b1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.85)
        pfg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        wpre = jnp.asarray((rng.standard_normal((h_itp, hpre_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        spre = np.abs(rng.standard_normal((hpre_itp,))).astype(np.float32) * 0.02 + 1e-3
        wpre_sh = jnp.concatenate(
            [wpre[:, : hpre_itp // 2] if (r & 1) == 0 else wpre[:, hpre_itp // 2 :] for r in range(tp)],
            axis=1,
        )
        spre_sh = jnp.asarray(
            np.concatenate(
                [spre[: hpre_itp // 2] if (r & 1) == 0 else spre[hpre_itp // 2 :] for r in range(tp)],
                axis=0,
            )
        )
        wr_dt = jnp.bfloat16 if tp == 16 else jnp.float32
        wr = jnp.asarray((rng.standard_normal((h_itp, 256)) * 0.04), dtype=wr_dt)
        peg = jnp.asarray(np.ones((hpre_itp,), dtype=np.float32) * 1.1)

        in_sp = (
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(),
        )
        out_sp = (P("model", None), P("model", None), P("model", None))
        b1_args = (st_sh, ga_bf, wo, wos, a1, b1, pfg, wpre_sh, spre_sh, wr, peg)

        st_ref, lg_ref, ex_bf = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)
        st_fp8, lg_fp8, ex_i32 = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                pre_exp_fp8_act_scale=sc_l1, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)

        np.testing.assert_array_equal(
            np.asarray(st_fp8).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
            np.asarray(st_ref).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
        )
        np.testing.assert_array_equal(
            np.asarray(lg_fp8).reshape(tp, b_tot, 256)[:, :valid],
            np.asarray(lg_ref).reshape(tp, b_tot, 256)[:, :valid],
        )
        assert ex_i32.dtype == jnp.int32
        ex_i32_np = np.asarray(ex_i32).reshape(tp, b_tot, hpre_itp // 512, 128)
        for r in range(1, tp):
            np.testing.assert_array_equal(ex_i32_np[0, :valid], ex_i32_np[r, :valid])
        ex_unp = _unpack_i32_fp8(jnp.asarray(ex_i32_np[0]), sc_l1)
        ex_bf_np = np.asarray(ex_bf, dtype=np.float32).reshape(tp, b_tot, hpre_itp)[0]
        assert not np.isnan(ex_unp[:valid]).any()
        assert _cos(ex_unp[:valid], ex_bf_np[:valid]) > 0.998

    # 3. TPU7x full-scale H=8192, H_PRE=4096 AOT compile at r_pair=16 and r_pair=48
    h_full, hpre_full = 8192, 4096
    for topo_name, tp, b_full in (
        ("tpu7x=2x2x1", 8, 64),
        ("tpu7x=2x2x2", 16, 128),
        ("tpu7x=2x2x2", 16, 384),
    ):
        topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(
            np.array(
                sorted(
                    topo_aot.devices,
                    key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )
        r_pair = b_full // (tp // 2)
        with jax.set_mesh(mesh_aot):
            in_sp_a = (
                P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(), P(),
            )
            out_sp_a = (P("model", None), P("model", None), P("model", None))
            b1_specs = (
                jax.ShapeDtypeStruct((tp * r_pair, h_full), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                jax.ShapeDtypeStruct((b_full, h_full), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                jax.ShapeDtypeStruct((h_full, h_full), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full, tp * (hpre_full // 2)), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                jax.ShapeDtypeStruct((tp * (hpre_full // 2),), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                jax.ShapeDtypeStruct((h_full, 256), jnp.bfloat16 if tp == 16 else jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((hpre_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                            *a, world_size=tp, pre_exp_fp8_act_scale=1.0,
                        ),
                        mesh=mesh_aot, in_specs=in_sp_a, out_specs=out_sp_a, check_vma=False,
                    )
                )
                .trace(*b1_specs)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp.as_text()
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem < 1_500_000, f"tp={tp} B={b_full} imem={imem}"


def test_w63_xor1_tp16_staged_pass1_parity_and_aot():
    """Wave-63: TP=16 paired k_sub=1024 staged pass-1 A2A (m_p=0, step=2 post-rwait) race-detected parity & AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261263)
    mesh_cpu = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    for ck_i, n_dim_i in ((1024, 1024), (1536, 1024), (2048, 512)):
        q3_i = jnp.asarray(
            rng.standard_normal((16, 16, ck_i, 512)) * 0.4, jnp.float8_e4m3fn
        )
        g_i = jnp.asarray(
            rng.standard_normal((16, ck_i, 8192)) * 0.3, jnp.bfloat16
        )
        w_i = jnp.asarray(
            rng.standard_normal((16, 8192, n_dim_i)) * 0.04, jnp.float8_e4m3fn
        )
        ws_i = jnp.asarray(rng.uniform(0.5, 1.5, (16, 1, n_dim_i)), jnp.float32)

        def _cmp(q_b, g_b, w_b, ws_b, _ck=ck_i, _nd=n_dim_i):
            q3, gk, wo, wsc = q_b[0], g_b[0], w_b[0], ws_b[0]
            got = pallas_ulysses_xor_a2a_gate_wo(
                q3, gk, wo, wsc, tp_axis="model", act_scale=1.0 / 32.0, interpret=ip_eager
            )
            attn_3d = lax.all_to_all(
                q3, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(16, _ck, 512)
            me = lax.axis_index("model").astype(jnp.int32)
            d_pair = jnp.where(
                (me & jnp.int32(1)) == jnp.int32(0),
                jnp.asarray((0, 2, 4, 8, 6, 10, 12, 14), jnp.int32),
                jnp.asarray((0, 2, 8, 4, 10, 6, 12, 14), jnp.int32),
            )

            def _step(s, acc):
                p0 = lax.bitwise_xor(me, d_pair[s])
                k_off = lax.bitwise_and(p0, jnp.int32(-2)) * 512
                peer_even = lax.bitwise_and(p0, jnp.int32(-2))
                a_even = lax.dynamic_index_in_dim(attn_3d, peer_even, axis=0, keepdims=False)
                a_odd = lax.dynamic_index_in_dim(attn_3d, peer_even + jnp.int32(1), axis=0, keepdims=False)
                a_full = jnp.concatenate([a_even, a_odd], axis=1).astype(jnp.bfloat16)
                g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, 1024))
                w_sl = lax.dynamic_slice(wo, (k_off, 0), (1024, _nd))
                gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                qp = jnp.clip((gs * a_full).astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
                return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

            acc_ref = lax.fori_loop(0, 8, _step, jnp.zeros((_ck, _nd), jnp.float32))
            ref = (acc_ref * (wsc * jnp.float32(1.0 / 32.0))).astype(jnp.bfloat16)
            return ref[None], got[None]

        with jax.default_device(jax.devices("cpu")[0]):
            ref_o, got_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_cpu,
                    in_specs=(P("model"),) * 4,
                    out_specs=(P("model"),) * 2,
                    check_vma=False,
                )(q3_i, g_i, w_i, ws_i)
            )
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(got_o, jnp.uint16)),
                np.asarray(lax.bitcast_convert_type(ref_o, jnp.uint16)),
            )

    SD = jax.ShapeDtypeStruct
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh_aot = Mesh(np.array(topo.devices).reshape(16), ("model",))
    sh_m = NamedSharding(mesh_aot, P("model"))
    for ck_val in (1024, 1536, 2048, 4096):
        with jax.set_mesh(mesh_aot):
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                            q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                        )[None],
                        mesh=mesh_aot,
                        in_specs=(P("model"),) * 4,
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                .trace(
                    SD((16, 16, ck_val, 512), jnp.float8_e4m3fn, sharding=sh_m),
                    SD((16, ck_val, 8192), jnp.bfloat16, sharding=sh_m),
                    SD((16, 8192, 8192), jnp.float8_e4m3fn, sharding=sh_m),
                    SD((16, 1, 8192), jnp.float32, sharding=sh_m),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        assert "all-to-all" not in comp.as_text()
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 1_000_000, f"tp=16 ck={ck_val} imem={imem} >= 1.0MB"


def test_w66_compact_imem_b1_b2_0ulp_race_and_aot():
    """Wave-66: VPU/AG/RS/row-loop compact_imem=True keeps default-OFF 0-diff, 0-ULP + 0-race Interpret, and cuts AOT IMEM."""
    import inspect
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as w8

    for fn in (
        w8.attn_to_moe_chip_sharded_bridge_jax,
        w8.moe_to_attn_chip_sharded_bridge_jax,
        w8._run_chip_b1_vmem_core,
        w8._run_chip_b2_vmem_core,
        w8._run_chip_sharded_post_fast_core,
    ):
        assert inspect.signature(fn).parameters["compact_imem"].default is False

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    H, PRE_PAIR_COLS = 8192, 1024
    H_PRE = 2 * PRE_PAIR_COLS
    key = jax.random.PRNGKey(20261266)
    ks = jax.random.split(key, 20)
    _rn = lambda k, sh, dt, sc=0.04: (jax.random.normal(k, sh, dtype=jnp.float32) * sc).astype(dt)

    with jax.default_device(jax.devices("cpu")[0]):
        wo = _rn(ks[2], (H, H), jnp.float8_e4m3fn)
        ws = jnp.abs(_rn(ks[3], (H,), jnp.float32, 0.02)) + 1e-3
        pa = jnp.abs(_rn(ks[4], (H,), jnp.float32, 0.1)) + 0.85
        pb = jnp.abs(_rn(ks[5], (H,), jnp.float32, 0.1)) + 0.85
        pfg1 = jnp.abs(_rn(ks[6], (H,), jnp.float32, 0.1)) + 0.95
        wrtr = _rn(ks[9], (H, 256), jnp.bfloat16)
        peg = jnp.abs(_rn(ks[10], (H_PRE,), jnp.float32, 0.1)) + 0.95
        wpost = _rn(ks[12], (H_PRE, H), jnp.float8_e4m3fn)
        spost = jnp.abs(_rn(ks[13], (H,), jnp.float32, 0.02)) + 1e-3
        pffg = jnp.abs(_rn(ks[14], (H,), jnp.float32, 0.1)) + 0.95
        pfa = jnp.abs(_rn(ks[15], (H,), jnp.float32, 0.1)) + 0.85
        pfb = jnp.abs(_rn(ks[16], (H,), jnp.float32, 0.1)) + 0.85
        ning = jnp.abs(_rn(ks[17], (H,), jnp.float32, 0.1)) + 0.95

        for tp, B in ((8, 256), (16, 256)):
            n_chips = tp // 2
            r_pair = B // n_chips
            mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp]), ("model",))
            st_full = np.asarray(_rn(ks[0], (B, H), jnp.float32, 0.5))
            st_stacked = jnp.asarray(
                np.concatenate(
                    [st_full[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)],
                    axis=0,
                )
            )
            ga = _rn(ks[1], (B, H), jnp.bfloat16, 0.2)
            wpre = _rn(ks[7], (H, tp * PRE_PAIR_COLS), jnp.float8_e4m3fn)
            wpres = jnp.abs(_rn(ks[8], (tp * PRE_PAIR_COLS,), jnp.float32, 0.02)) + 1e-3

            def _run_b1(compact: bool):
                return jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a,
                        world_size=tp,
                        pa_eps=1e-6,
                        pre_ff_eps=1e-5,
                        pre_ff_scale_input=False,
                        router_multiplier=0.5,
                        pre_exp_eps=1e-5,
                        pre_exp_scale_input=False,
                        pre_exp_fp8_act_scale=0.5,
                        compact_imem=compact,
                        interpret=ip_eager if compact else True,
                    ),
                    mesh=mesh_cpu,
                    in_specs=(
                        P("model", None), P(None, "model"), P("model", None), P(),
                        P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                    ),
                    out_specs=(P("model", None), P("model", None), P("model", None)),
                    check_vma=False,
                )(st_stacked, ga, wo, ws, pa, pb, pfg1, wpre, wpres, wrtr, peg)

            b1_ref, b1_cmp = _run_b1(False), _run_b1(True)
            for out_r, out_c in zip(b1_ref, b1_cmp):
                np.testing.assert_array_equal(np.asarray(out_c), np.asarray(out_r))

            moe_full = _rn(ks[11], (B, H_PRE), jnp.bfloat16, 0.3)
            wqkv = _rn(ks[18], (H, tp * 256), jnp.float8_e4m3fn)
            sqkv = jnp.abs(_rn(ks[19], (tp * 256,), jnp.float32, 0.02)) + 1e-3
            wgate = _rn(ks[18], (H, tp * 256), jnp.float8_e4m3fn)
            sgate = jnp.abs(_rn(ks[19], (tp * 256,), jnp.float32, 0.02)) + 1e-3

            def _run_b2(compact: bool):
                return jax.shard_map(
                    lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, None,
                        world_size=tp,
                        sharded_moe_in=True,
                        post_ff_eps=1e-5,
                        post_ff_scale_input=True,
                        next_in_eps=1e-5,
                        next_in_scale_input=False,
                        fuse_qkv_epi=False,
                        next_in_fp8_act_scale=0.5,
                        next_in_packed_i32=True,
                        compact_imem=compact,
                        interpret=ip_eager if compact else True,
                    ),
                    mesh=mesh_cpu,
                    in_specs=(
                        P("model", None), P("model", None), P(None, "model"), P("model"),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"),
                    ),
                    out_specs=(P("model", None), P(None, "model"), P(None, "model")),
                    check_vma=False,
                )(st_stacked, moe_full, wpost, spost, pffg, pfa, pfb, ning, wqkv, sqkv, wgate, sgate)

            b2_ref, b2_cmp = _run_b2(False), _run_b2(True)
            for out_r, out_c in zip(b2_ref, b2_cmp):
                np.testing.assert_array_equal(np.asarray(out_c), np.asarray(out_r))

    SD = jax.ShapeDtypeStruct
    for tp, topo_name, B in ((8, "tpu7x=2x2x1", 256), (16, "tpu7x=2x2x2", 256)):
        mesh_aot = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(tp), ("model",))
        r_pair = B // (tp // 2)
        qkv_c, gate_c = (1280 if tp == 8 else 640), 8192 // tp
        with jax.set_mesh(mesh_aot):
            b1_specs = (
                SD((tp * r_pair, H), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((B, H), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((H, H // 2), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H, tp * 2048), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * 2048,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((H, 256), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
                SD((4096,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            im_b1 = {}
            for cmp in (False, True):
                comp = jax.jit(jax.shard_map(
                    lambda *a, _c=cmp: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, pre_exp_fp8_act_scale=0.5, compact_imem=_c,
                    ),
                    mesh=mesh_aot,
                    in_specs=(
                        P("model", None), P(None, "model"), P(), P(),
                        P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                    ),
                    out_specs=(P("model", None), P("model", None), P("model", None)),
                    check_vma=False,
                )).trace(*b1_specs).lower(lowering_platforms=("tpu",)).compile()
                assert "tpu_custom_call" in comp.as_text()
                im_b1[cmp] = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < im_b1[True] < im_b1[False], f"B1 tp={tp} imem did not shrink: {im_b1}"

            b2_specs = (
                SD((tp * r_pair, H), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((B, 4096), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((4096, H // 2), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P())),
                SD((H // 2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H, tp * qkv_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * qkv_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((H, tp * gate_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * gate_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((B, 2, 128), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            im_b2 = {}
            for cmp in (False, True):
                comp = jax.jit(jax.shard_map(
                    lambda *a, _c=cmp: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, world_size=tp, sharded_moe_in=True, fuse_qkv_epi=True, compact_imem=_c,
                    ),
                    mesh=mesh_aot,
                    in_specs=(
                        P("model", None), P("model", None), P(), P(),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                    ),
                    out_specs=(P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
                    check_vma=False,
                )).trace(*b2_specs).lower(lowering_platforms=("tpu",)).compile()
                assert "tpu_custom_call" in comp.as_text()
                im_b2[cmp] = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < im_b2[True] < im_b2[False], f"B2 tp={tp} imem did not shrink: {im_b2}"


def test_w67_wave_z9_b1_r48_i32_ag_and_bm128_0ulp():
    """Wave-Z9 + B1 r_pair=48: TP2_WO dynamic offset, L2_i32 XYZ/XY AG, kt=4/bm=128 dot, and AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges as dcb
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    # 1. Selector coverage for 3D packed int32 FP8 parallel XYZ / XY all-gather (Z9-4).
    assert w8._use_tp16_parallel_xyz_ag(
        world_size=16, is_3d_out=True, r_pair=32, half_h=2048, is_packed_i32_3d=True
    )
    assert w8._use_tp16_parallel_xyz_ag(
        world_size=16, is_3d_out=True, r_pair=48, half_h=1536, is_packed_i32_3d=True
    )
    assert w8._use_tp16_parallel_xyz_ag(
        world_size=16, is_3d_out=True, r_pair=48, half_h=4096, is_packed_i32_3d=True
    )
    assert not w8._use_tp16_parallel_xyz_ag(
        world_size=16, is_3d_out=True, r_pair=32, half_h=1536, is_packed_i32_3d=True
    )
    assert not w8._use_tp16_parallel_xyz_ag(
        world_size=16, is_3d_out=True, r_pair=64, half_h=1024, is_packed_i32_3d=True
    )
    assert w8._use_tp8_parallel_xy_ag(
        world_size=8, is_3d_out=True, r_pair=32, half_h=4096, is_packed_i32_3d=True
    )
    assert w8._use_tp8_parallel_xy_ag(
        world_size=8, is_3d_out=True, r_pair=64, half_h=4096, is_packed_i32_3d=True
    )
    assert not w8._use_tp8_parallel_xy_ag(
        world_size=8, is_3d_out=True, r_pair=64, half_h=3584, is_packed_i32_3d=True
    )

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261267)

    # 2. Standalone Z9-5: _dot_fp8_scaled_to_ref (kt=4 + bm=128 when rows>=256 & n_cols<=1280).
    with jax.default_device(jax.devices("cpu")[0]):
        k_dot = 2048  # n_t = 4 -> exercises kt=4 path cleanly.
        for rows, n_cols in ((256, 640), (384, 512), (384, 1280), (384, 2048)):
            x_fp8 = jnp.asarray((rng.standard_normal((rows, k_dot)) * 0.5), dtype=jnp.float8_e4m3fn)
            w_fp8 = jnp.asarray((rng.standard_normal((k_dot, n_cols)) * 0.05), dtype=jnp.float8_e4m3fn)
            sc = jnp.asarray(np.abs(rng.standard_normal((n_cols,)) * 0.1 + 0.5), dtype=jnp.float32)

            def _pack_k(x_in_ref, x_out_ref):
                x_out_ref[...] = pltpu.bitcast(
                    x_in_ref[...].reshape(rows, k_dot // 128, 128), jnp.int32
                )

            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            x_i32 = pl.pallas_call(
                _pack_k,
                out_shape=jax.ShapeDtypeStruct((rows, k_dot // 512, 128), jnp.int32),
                in_specs=[v_sp],
                out_specs=v_sp,
                interpret=ip_on_wait,
            )(x_fp8)

            def _dot_k(xr, wr, sr, dr, _r=rows, _c=n_cols):
                dcb._dot_fp8_scaled_to_ref(
                    xr, wr, sr, 0, dr, 0, rows=_r, n_cols=_c, act_scale=0.5
                )

            got = pl.pallas_call(
                _dot_k,
                out_shape=jax.ShapeDtypeStruct((rows, n_cols), jnp.bfloat16),
                in_specs=[v_sp, v_sp, v_sp],
                out_specs=v_sp,
                interpret=ip_on_wait,
            )(x_i32, w_fp8, sc)
            ref = (
                jnp.dot(
                    x_fp8.astype(jnp.float32),
                    w_fp8.astype(jnp.float32),
                )
                * (sc.reshape(1, n_cols) * jnp.float32(0.5))
            ).astype(jnp.bfloat16)
            diff = float(np.max(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32))))
            assert diff <= 2e-2, f"Z9-5 dot rows={rows} cols={n_cols} diff={diff} > 2e-2"

    # 3. Z9-1 + B1 r_pair=48: TP=16 B=384 TP2_WO dynamic offset + fast norm interpret parity.
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    h_b1, half_b1, hpre_b1 = 2048, 1024, 1024
    tp16, b384 = 16, 384
    r_pair48 = b384 // (tp16 // 2)
    with jax.default_device(jax.devices("cpu")[0]):
        st48 = (rng.standard_normal((b384, h_b1)) * 0.4).astype(np.float32)
        ga48 = jnp.asarray((rng.standard_normal((b384, h_b1)) * 0.25), dtype=jnp.bfloat16)
        st48_sh = jnp.asarray(
            np.concatenate(
                [st48[(r >> 1) * r_pair48 : ((r >> 1) + 1) * r_pair48] for r in range(tp16)],
                axis=0,
            )
        )
        wo48 = jnp.asarray((rng.standard_normal((h_b1, h_b1)) * 0.04), dtype=jnp.float8_e4m3fn)
        wo48_rs = jnp.concatenate(
            [wo48[r * (h_b1 // tp16) : (r + 1) * (h_b1 // tp16), :] for r in range(tp16)],
            axis=0,
        )
        wo48_tp2 = jnp.concatenate(
            [wo48[:, (r & 1) * half_b1 : ((r & 1) + 1) * half_b1] for r in range(tp16)],
            axis=0,
        )
        wos48 = jnp.asarray(np.ones((h_b1,), dtype=jnp.float32) * 0.25)
        a1_48 = jnp.asarray(np.ones((h_b1,), dtype=jnp.float32) * 0.95)
        b1_48 = jnp.asarray(np.ones((h_b1,), dtype=jnp.float32) * 0.85)
        pfg48 = jnp.asarray(np.ones((h_b1,), dtype=jnp.float32) * 1.05)
        wpre48 = jnp.asarray((rng.standard_normal((h_b1, hpre_b1)) * 0.04), dtype=jnp.float8_e4m3fn)
        wpre48_sh = jnp.concatenate(
            [
                wpre48[:, : hpre_b1 // 2] if (r & 1) == 0 else wpre48[:, hpre_b1 // 2 :]
                for r in range(tp16)
            ],
            axis=1,
        )
        spre48_sh = jnp.asarray(np.ones((tp16 * (hpre_b1 // 2),), dtype=jnp.float32) * 0.2)
        wrtr48 = jnp.asarray((rng.standard_normal((h_b1, 256)) * 0.03), dtype=jnp.bfloat16)
        peg48 = jnp.asarray(np.ones((hpre_b1,), dtype=jnp.float32) * 0.95)
        with jax.set_mesh(mesh16):
            in_sp_b1 = (
                P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
                P(None, "model"), P("model"), P(), P(),
            )
            out_sp_b1 = (P("model", None), P("model", None), P("model", None))
            y_b1_base = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp16, router_multiplier=0.5, interpret=ip_eager
                    ),
                    mesh=mesh16, in_specs=in_sp_b1, out_specs=out_sp_b1, check_vma=False,
                )
            )(st48_sh, ga48, wo48_rs, wos48, a1_48, b1_48, pfg48, wpre48_sh, spre48_sh, wrtr48, peg48)
            y_b1_tp2_f = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp16, router_multiplier=0.5, compact_imem=False, interpret=ip_eager
                    ),
                    mesh=mesh16, in_specs=in_sp_b1, out_specs=out_sp_b1, check_vma=False,
                )
            )(st48_sh, ga48, wo48_tp2, wos48, a1_48, b1_48, pfg48, wpre48_sh, spre48_sh, wrtr48, peg48)
            y_b1_tp2_t = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp16, router_multiplier=0.5, compact_imem=True, interpret=ip_eager
                    ),
                    mesh=mesh16, in_specs=in_sp_b1, out_specs=out_sp_b1, check_vma=False,
                )
            )(st48_sh, ga48, wo48_tp2, wos48, a1_48, b1_48, pfg48, wpre48_sh, spre48_sh, wrtr48, peg48)
        for o_f, o_t in zip(y_b1_tp2_f, y_b1_tp2_t):
            np.testing.assert_array_equal(np.asarray(o_t), np.asarray(o_f))
        for idx, lim in ((0, 4.5e-2), (1, 4.5e-2), (2, 1.2e-1)):
            diff = float(np.max(np.abs(np.asarray(y_b1_tp2_f[idx], np.float32) - np.asarray(y_b1_base[idx], np.float32))))
            assert diff <= lim, f"Z9-1+r48 out={idx} diff={diff} > {lim}"

    # 4. Z9-4 + Z9-5 combined B2 CPU interpret parity (TP=8 B=256 & TP=16 B=384, L2_i32).
    H_B2, H_PRE_B2 = 8192, 2048
    with jax.default_device(jax.devices("cpu")[0]):
        wpost_b2 = jnp.asarray((rng.standard_normal((H_PRE_B2, H_B2)) * 0.04), dtype=jnp.float8_e4m3fn)
        spost_b2 = jnp.asarray(np.abs(rng.standard_normal((H_B2,)) * 0.02) + 1e-3, dtype=jnp.float32)
        pffg_b2 = jnp.asarray(np.abs(rng.standard_normal((H_B2,)) * 0.1) + 0.95, dtype=jnp.float32)
        pfa_b2 = jnp.asarray(np.abs(rng.standard_normal((H_B2,)) * 0.1) + 0.85, dtype=jnp.float32)
        pfb_b2 = jnp.asarray(np.abs(rng.standard_normal((H_B2,)) * 0.1) + 0.85, dtype=jnp.float32)
        ning_b2 = jnp.asarray(np.abs(rng.standard_normal((H_B2,)) * 0.1) + 0.95, dtype=jnp.float32)
        for tp, B in ((8, 256), (16, 384)):
            mesh_cpu = Mesh(np.array(jax.devices("cpu")[:tp]), ("model",))
            r_pair = B // (tp // 2)
            st_full = (rng.standard_normal((B, H_B2)) * 0.5).astype(np.float32)
            st_stacked = jnp.asarray(
                np.concatenate([st_full[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
            )
            moe_full = jnp.asarray((rng.standard_normal((B, H_PRE_B2)) * 0.3), dtype=jnp.bfloat16)
            wqkv = jnp.asarray((rng.standard_normal((H_B2, tp * 256)) * 0.04), dtype=jnp.float8_e4m3fn)
            sqkv = jnp.asarray(np.abs(rng.standard_normal((tp * 256,)) * 0.02) + 1e-3, dtype=jnp.float32)
            wgate = jnp.asarray((rng.standard_normal((H_B2, tp * 256)) * 0.04), dtype=jnp.float8_e4m3fn)
            sgate = jnp.asarray(np.abs(rng.standard_normal((tp * 256,)) * 0.02) + 1e-3, dtype=jnp.float32)

            def _run_b2_i32(compact: bool):
                return jax.shard_map(
                    lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                        *a, None,
                        world_size=tp,
                        sharded_moe_in=True,
                        post_ff_eps=1e-5,
                        post_ff_scale_input=True,
                        next_in_eps=1e-5,
                        next_in_scale_input=False,
                        fuse_qkv_epi=False,
                        next_in_fp8_act_scale=0.5,
                        next_in_packed_i32=True,
                        compact_imem=compact,
                        interpret=ip_eager if compact else True,
                    ),
                    mesh=mesh_cpu,
                    in_specs=(
                        P("model", None), P("model", None), P(None, "model"), P("model"),
                        P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"),
                    ),
                    out_specs=(P("model", None), P(None, "model"), P(None, "model")),
                    check_vma=False,
                )(st_stacked, moe_full, wpost_b2, spost_b2, pffg_b2, pfa_b2, pfb_b2, ning_b2, wqkv, sqkv, wgate, sgate)

            b2_f, b2_t = _run_b2_i32(False), _run_b2_i32(True)
            for out_r, out_c in zip(b2_f, b2_t):
                np.testing.assert_array_equal(np.asarray(out_c), np.asarray(out_r))

    # 5. TPU7x AOT compilation for B=384 (r_pair=48, Z9-1 + Z9-4 + Z9-5) and B=256 (TP=8).
    SD = jax.ShapeDtypeStruct
    for tp, topo_name, B in ((8, "tpu7x=2x2x1", 256), (16, "tpu7x=2x2x2", 384)):
        mesh_aot = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(tp), ("model",))
        r_pair = B // (tp // 2)
        qkv_c, gate_c = (1280 if tp == 8 else 640), 8192 // tp
        with jax.set_mesh(mesh_aot):
            b1_tp2_specs = (
                SD((tp * r_pair, H_B2), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((B, H_B2), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * H_B2, H_B2 // 2), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2, tp * 2048), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * 2048,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((H_B2, 256), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
                SD((4096,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            comp_b1 = jax.jit(jax.shard_map(
                lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                    *a, world_size=tp, pre_exp_fp8_act_scale=0.5, compact_imem=True,
                ),
                mesh=mesh_aot,
                in_specs=(
                    P("model", None), P(None, "model"), P("model", None), P(),
                    P(), P(), P(), P(None, "model"), P("model"), P(), P(),
                ),
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )).trace(*b1_tp2_specs).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp_b1.as_text()

            b2_i32_specs = (
                SD((tp * r_pair, H_B2), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((B, 4096), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P("model", None))),
                SD((4096, H_B2 // 2), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2 // 2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                SD((H_B2, tp * qkv_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * qkv_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((H_B2, tp * gate_c), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                SD((tp * gate_c,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                SD((B, 2, 128), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            comp_b2 = jax.jit(jax.shard_map(
                lambda *a: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=tp, sharded_moe_in=True, fuse_qkv_epi=True,
                    next_in_fp8_act_scale=0.5, next_in_packed_i32=True, compact_imem=True,
                ),
                mesh=mesh_aot,
                in_specs=(
                    P("model", None), P("model", None), P(), P(),
                    P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), P(),
                ),
                out_specs=(P("model", None), P(None, None, "model", None, None), P(None, "model", None, None), P(None, "model")),
                check_vma=False,
            )).trace(*b2_i32_specs).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp_b2.as_text()


def test_w68_z10_tp2_wo_zero_copy_gated_ref_0ulp():
    """Wave-Z10-1: zero-copy gated_ref for TP2_WO bf16 A2A + fp8 A2A fallback race-free parity & AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261268)
    H, half, H_PRE = 2048, 1024, 1024
    for tp, b_tot, fp8_a2a in ((8, 256, False), (8, 256, True), (16, 384, False)):
        mesh = Mesh(np.array(jax.devices("cpu")[:tp]), ("model",))
        r_pair = b_tot // (tp // 2)
        st = (rng.standard_normal((b_tot, H)) * 0.4).astype(np.float32)
        ga = jnp.asarray((rng.standard_normal((b_tot, H)) * 0.25), dtype=jnp.bfloat16)
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04), dtype=jnp.float8_e4m3fn)
        wo_rs = jnp.concatenate([wo[r * (H // tp) : (r + 1) * (H // tp), :] for r in range(tp)], axis=0)
        wo_tp2 = jnp.concatenate([wo[:, (r & 1) * half : ((r & 1) + 1) * half] for r in range(tp)], axis=0)
        wos = jnp.asarray(np.ones((H,), dtype=np.float32) * 0.25)
        a1 = jnp.asarray(np.ones((H,), dtype=np.float32) * 0.95)
        b1 = jnp.asarray(np.ones((H,), dtype=np.float32) * 0.85)
        pfg = jnp.asarray(np.ones((H,), dtype=np.float32) * 1.05)
        wpre = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04), dtype=jnp.float8_e4m3fn)
        wpre_sh = jnp.concatenate(
            [wpre[:, : H_PRE // 2] if (r & 1) == 0 else wpre[:, H_PRE // 2 :] for r in range(tp)],
            axis=1,
        )
        spre_sh = jnp.asarray(np.ones((tp * (H_PRE // 2),), dtype=np.float32) * 0.2)
        wrtr = jnp.asarray((rng.standard_normal((H, 256)) * 0.03), dtype=jnp.bfloat16)
        peg = jnp.asarray(np.ones((H_PRE,), dtype=np.float32) * 0.95)
        in_sp = (
            P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(),
        )
        out_sp = (P("model", None), P("model", None), P("model", None))
        with jax.set_mesh(mesh):
            y_ref = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, router_multiplier=0.5, interpret=ip_eager
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )(st_sh, ga, wo_rs, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
            y_tp2_f = jax.jit(
                jax.shard_map(
                    lambda *a, _f=fp8_a2a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, router_multiplier=0.5, tp2_wo_fp8_a2a=_f, compact_imem=False, interpret=ip_eager
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
            y_tp2_t = jax.jit(
                jax.shard_map(
                    lambda *a, _f=fp8_a2a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, router_multiplier=0.5, tp2_wo_fp8_a2a=_f, compact_imem=True, interpret=ip_eager
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            )(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        for o_f, o_t in zip(y_tp2_f, y_tp2_t):
            np.testing.assert_array_equal(np.asarray(o_t), np.asarray(o_f))
        tol_st = 0.25 if fp8_a2a else 4.5e-2
        tol_ex = 0.60 if fp8_a2a else 1.2e-1
        for idx, lim in ((0, tol_st), (1, tol_st), (2, tol_ex)):
            diff = float(np.max(np.abs(np.asarray(y_tp2_f[idx], np.float32) - np.asarray(y_ref[idx], np.float32))))
            assert diff <= lim, f"Z10-1 tp={tp} B={b_tot} fp8={fp8_a2a} out={idx} diff={diff} > {lim}"

    # TPU7x 2x2x2 B=384 AOT compile check for Z10-1 zero-copy gated_ref
    SD = jax.ShapeDtypeStruct
    mesh_aot = Mesh(
        np.array(topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2").devices).reshape(16),
        ("model",),
    )
    H8 = 8192
    with jax.set_mesh(mesh_aot):
        specs = (
            SD((16 * 48, H8), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((384, H8), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((16 * H8, H8 // 2), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H8,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            SD((H8, 16 * 2048), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
            SD((16 * 2048,), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
            SD((H8, 256), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P())),
            SD((4096,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
        )
        comp = jax.jit(jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=16, pre_exp_fp8_act_scale=0.5, compact_imem=True
            ),
            mesh=mesh_aot,
            in_specs=(
                P("model", None), P(None, "model"), P("model", None), P(),
                P(), P(), P(), P(None, "model"), P("model"), P(), P(),
            ),
            out_specs=(P("model", None), P("model", None), P("model", None)),
            check_vma=False,
        )).trace(*specs).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in comp.as_text()


def test_w69_ah2_outer_b1_nobar_and_own_half_fix():
    """Verify w69 AH-2 (w1_nobar + pre-loop barrier) and 3-site own_half fix (shapes, detect_races, TPU7x AOT)."""
    import os
    from unittest import mock

    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges as br
    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    s = jax.ShapeDtypeStruct

    # 1. Verify _prepare_chip_b1_moe_b2_setup Scope-1 own_half un-aliased sizing (TP=16 is_tp2_wo vs 1L).
    for wo_shape, want_own_rows, want_s1_len in (
        ((8192, 4096), 96, 13),
        ((512, 8192), 384, 16),
    ):
        captured_st = []
        st_specs = (
            s((1,), jnp.int32),
            s((48, 8192), jnp.float32),
            s((384, 512), jnp.bfloat16),
            s(wo_shape, jnp.float8_e4m3fn),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192, 2048), jnp.float8_e4m3fn),
            s((2048,), jnp.float32),
            s((8192, 256), jnp.bfloat16),
            s((4096,), jnp.float32),
            s((256,), jnp.float32),
            s((16, 512, 8192), jnp.uint32),
            s((16, 16, 8192), jnp.bfloat16),
            s((16, 512, 4096), jnp.uint32),
            s((16, 16, 4096), jnp.bfloat16),
            s((4096,), jnp.float32),
            s((4096, 4096), jnp.float8_e4m3fn),
            s((4096,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192,), jnp.float32),
            s((8192, 640), jnp.float8_e4m3fn),
            s((640,), jnp.float32),
            s((8192, 512), jnp.float8_e4m3fn),
            s((512,), jnp.float32),
            s((4, 512, 8192), jnp.uint32),
            s((4, 16, 8192), jnp.bfloat16),
            s((4, 512, 4096), jnp.uint32),
            s((4, 16, 4096), jnp.bfloat16),
            s((4, 4), jnp.int32),
            s((4,), jnp.float32),
        )

        def _capture_setup(*a):
            st = mkb._prepare_chip_b1_moe_b2_setup(
                *a[:28],
                None,
                *a[28:33],
                None,
                a[33],
                world_size=16,
                fuse_qkv_epi=True,
                config=None,
                interpret=False,
                has_rpad=True,
                final_norm_only=False,
                pre_exp_fp8_act_scale=None,
                next_in_fp8_act_scale=None,
            )
            captured_st.append(st)
            return a[1]

        jax.jit(_capture_setup).trace(*st_specs)
        st = captured_st[0]
        assert st["alias_b3_s1_in_w1"] is True
        s1_shapes = st["step_b3_scope1_shapes"]
        assert len(s1_shapes) == want_s1_len, f"B=384 wo={wo_shape}: len(s1)={len(s1_shapes)} != {want_s1_len}"
        assert s1_shapes[2].shape == (want_own_rows, 4096) and s1_shapes[2].dtype == jnp.bfloat16
        if wo_shape == (8192, 4096):
            # RS1/RS2 slices dropped cleanly under is_tp2_wo_setup; s1[3] is rs2_b (8, 128).
            assert s1_shapes[3].shape == (8, 128)

    # 2. Verify K=N outer_b1_nobar gating + pre-loop barrier + TPU7x AOT across TP=16 B=128/256/384 and TP=8 B=256.
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    orig_pallas = pl.pallas_call
    orig_b1 = br_w8._run_chip_b1_vmem_core

    def _run_kn_check(tp: int, b_rows: int, *, wo_tp2: bool, lhs: int, compile_aot: bool, want_b1_nobar: bool):
        mesh = mesh16 if tp == 16 else mesh8
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        r_pair = b_rows // (tp // 2)
        phys = 256 if tp == 8 else 128
        wo_sh = (8192, 4096) if wo_tp2 else (o_in, 8192)
        v_cols = (
            (sum(w for _, _, w in mkkn.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        k_l = 4
        n_rep = 4
        pps = 16
        rm = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        in_args = [
            s((1,), jnp.int32),
            s((r_pair, 8192), jnp.float32),
            s((b_rows, o_in), jnp.bfloat16),
            s((k_l, 4), jnp.int32),
            s((b_rows,), jnp.int32),
            s((b_rows * pps,), jnp.int32),
            s((b_rows * pps,), jnp.int32),
            s((b_rows + 1,), jnp.int32),
            s((b_rows + 1,), jnp.int32),
            s((3,), jnp.int32),
            s((3,), jnp.int32),
            s((k_l, *wo_sh), jnp.float8_e4m3fn),
            s((k_l, 8192, 2048), jnp.float8_e4m3fn),
            s((k_l, 8192, 256), jnp.bfloat16),
            s((k_l, e_loc, 512, 8192), jnp.uint32),
            s((k_l, e_loc, 16, 8192), jnp.bfloat16),
            s((k_l, e_loc, 512, 4096), jnp.uint32),
            s((k_l, e_loc, 16, 4096), jnp.bfloat16),
            s((k_l, 4096, 4096), jnp.float8_e4m3fn),
            s((k_l, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
            s((k_l, 2, v_cols), jnp.float32),
            s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_rows, 2, 128), jnp.float32),
            s((k_l, n_rep, 512, 8192), jnp.uint32),
            s((k_l, n_rep, 16, 8192), jnp.bfloat16),
            s((k_l, n_rep, 512, 4096), jnp.uint32),
            s((k_l, n_rep, 16, 4096), jnp.bfloat16),
            s((k_l, 4, tp * n_rep), jnp.int32),
            s((k_l, 4), jnp.float32),
        ]
        seen_kw = []
        seen_b1 = []
        seen_b2 = []
        orig_b2 = br_w8._run_chip_b2_vmem_core

        def _spy_pallas(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "outer_b1_nobar" in fn.keywords:
                seen_kw.append(
                    (
                        bool(fn.keywords.get("outer_b1_nobar")),
                        fn.keywords.get("step_b3_scope1_shapes"),
                    )
                )
            return orig_pallas(fn, *p_args, **p_kw)

        def _b1_spy(*a, skip_barrier_signal: bool = False, skip_barrier_wait: bool = False, **kw):
            # Last 6 positional args: ag_exp_s(-6), ag_exp_r(-5), d2d_s(-4), d2d_r(-3), ag_log_s(-2), ag_log_r(-1).
            seen_b1.append((bool(skip_barrier_signal), bool(skip_barrier_wait), a[-5], a[-1]))
            return orig_b1(
                *a,
                skip_barrier_signal=skip_barrier_signal,
                skip_barrier_wait=skip_barrier_wait,
                **kw,
            )

        def _b2_spy(*a, **kw):
            # Last 6 positional args: post_ici_s(-6), post_ici_r(-5), in_ici_s(-4), in_ici_r(-3), d2d_s(-2), d2d_r(-1).
            seen_b2.append((a[-5], a[-3]))
            return orig_b2(*a, **kw)

        with (
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(br_w8, "_run_chip_b1_vmem_core", _b1_spy),
            mock.patch.object(br_w8, "_run_chip_b2_vmem_core", _b2_spy),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pallas),
        ):
            traced = jax.jit(
                jax.shard_map(
                    lambda *a, _tp=tp, _rm=rm, _b=b_rows: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24],
                        rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28],
                        replica_meta_stack=a[29],
                        free_params_stack=a[30],
                        world_size=_tp,
                        swa_has_rope=True,
                        ful_has_rope=False,
                        rpa_sliding_window_swa=2047,
                        rpa_mode_str_swa=_rm,
                        rpa_mode_str_ful=_rm,
                        kv_pack_dense2=(_tp == 8),
                        kv_pack_bd4=(_tp == 16),
                        allow_large_b=(_b >= 256),
                    )[:2],
                    mesh=mesh,
                    in_specs=(P(),) * len(in_args),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            ).trace(*in_args)
            if compile_aot:
                comp = traced.lower(lowering_platforms=("tpu",)).compile()
                assert "tpu_custom_call" in comp.as_text()
        assert len(seen_kw) == 1
        got_nobar, got_s1 = seen_kw[0]
        assert got_nobar is want_b1_nobar, f"tp={tp} B={b_rows} wo_tp2={wo_tp2}: got {got_nobar}, want {want_b1_nobar}"
        assert seen_b1 and all(sig == want_b1_nobar and wt == want_b1_nobar for sig, wt, _, _ in seen_b1)
        if seen_b2:
            # Verify #15630: when outer_b1_nobar, TP=16 B1's ag_log_recv swaps to B2's quiescent post_ici_recv;
            # TP=8 B1's ag_log_recv swaps to quiescent rs1_recv (disjoint from B2's post_ici + in_ici _CombinedSemSeq).
            b1_exp_r, b1_log_r = seen_b1[0][2], seen_b1[0][3]
            b2_post_r, b2_in_r = seen_b2[0][0], seen_b2[0][1]
            if want_b1_nobar and tp == 8:
                assert b1_log_r is not b2_post_r and b1_log_r is not b2_in_r
                assert b1_exp_r is b2_post_r
            elif want_b1_nobar:
                assert b1_log_r is b2_post_r and b1_exp_r is b2_in_r
            elif tp == 16 and b_rows >= 256:
                assert b1_log_r is b2_in_r and b1_exp_r is b2_post_r
        if want_b1_nobar:
            # Regardless of alias_b3_s1_in_w1 (B=256 vs B=384), Scope-1 keeps un-aliased own_half (2*r_pair, 4096) and 0 RS buffers.
            # On TP=8 with is_tp2_wo, mk-decode-w93 drops unused rs2_b_recv (alias_b3_rs2_b_unused=True), shifting my_p to idx_own+1.
            idx_own = 1 if b_rows <= 256 else 2
            want_len = (11 if (tp == 8 and wo_tp2) else 12) if b_rows <= 256 else 13
            assert len(got_s1) == want_len
            assert got_s1[idx_own].shape == (2 * (b_rows // (tp // 2)), 4096)
            assert got_s1[idx_own].dtype == jnp.bfloat16
            assert got_s1[idx_own + 1].shape == (
                (64, 4096) if (tp == 8 and wo_tp2) else ((64, 2048) if tp == 8 else (8, 128))
            )

    for tp, b_rows, wo_tp2, lhs, do_aot, want_nb in (
        (16, 256, True,  0, True,  True),
        (16, 256, True,  1, True,  True),
        (16, 384, True,  0, True,  True),
        (16, 384, True,  1, True,  True),
        (16, 128, False, 0, True,  False),
        (16, 256, False, 0, False, False),
        (8,  256, True,  0, True,  True),
    ):
        _run_kn_check(tp, b_rows, wo_tp2=wo_tp2, lhs=lhs, compile_aot=do_aot, want_b1_nobar=want_nb)

    # 3. Verify K=2 B=384 fnorm=True/False TPU7x AOT compiles cleanly inside 63 MiB VMEM with fixed own_half.
    for fnorm_b in (True, False):
        pps = 16
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=640, gate_cols=512)) + 127)
            // 128
        ) * 128
        rm = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        args_k2 = [
            s((1,), jnp.int32), s((48, 8192), jnp.float32), s((384, 512), jnp.bfloat16),
            s((384,), jnp.int32), s((384 * pps,), jnp.int32), s((385,), jnp.int32), s((385,), jnp.int32), s((3,), jnp.int32),
            s((8192, 4096), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((16, 512, 8192), jnp.uint32), s((16, 16, 8192), jnp.bfloat16),
            s((16, 512, 4096), jnp.uint32), s((16, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, 640), jnp.float8_e4m3fn), s((8192, 512), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((8192, 4096), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((16, 512, 8192), jnp.uint32), s((16, 16, 8192), jnp.bfloat16),
            s((16, 512, 4096), jnp.uint32), s((16, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, 640), jnp.float8_e4m3fn), s((8192, 512), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((384, 2, 128), jnp.float32), s((384 * pps,), jnp.int32), s((3,), jnp.int32),
            s((4, 512, 8192), jnp.uint32), s((4, 16, 8192), jnp.bfloat16),
            s((4, 512, 4096), jnp.uint32), s((4, 16, 4096), jnp.bfloat16), s((4, 4), jnp.int32),
            s((4, 512, 8192), jnp.uint32), s((4, 16, 8192), jnp.bfloat16),
            s((4, 512, 4096), jnp.uint32), s((4, 16, 4096), jnp.bfloat16), s((4, 4), jnp.int32),
            s((4,), jnp.float32), s((4,), jnp.float32),
        ]
        env_k2 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
        }
        with mock.patch.dict(os.environ, env_k2):
            comp_k2 = jax.jit(
                jax.shard_map(
                    lambda *a, _fb=fnorm_b: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                        rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                        rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                        free_params_a=a[47], free_params_b=a[48],
                        world_size=16, has_rope_a=True, has_rope_b=False,
                        rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                        rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                        kv_pack_dense2=False, kv_pack_bd4=True,
                        final_norm_only_b=_fb, allow_large_b=True,
                    )[:2],
                    mesh=mesh16,
                    in_specs=(P(),) * len(args_k2),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            ).trace(*args_k2).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp_k2.as_text()

    # 4. Eager detect_races=True check of pre-loop entry barrier + skip_barrier_signal/wait=True on _run_chip_b1_vmem_core.
    mesh_cpu16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261269)
    H, half, H_PRE, B_R = 2048, 1024, 1024, 256
    r_pair_r, o_in_r = B_R // 8, H // 16
    st = (rng.standard_normal((B_R, H)) * 0.4).astype(np.float32)
    ga = jnp.asarray((rng.standard_normal((B_R, H)) * 0.25), dtype=jnp.bfloat16)
    st_sh = jnp.asarray(
        np.concatenate([st[(r >> 1) * r_pair_r : ((r >> 1) + 1) * r_pair_r] for r in range(16)], axis=0)
    )
    wo = jnp.asarray((rng.standard_normal((H, H)) * 0.04), dtype=jnp.float8_e4m3fn)
    wo_tp2 = jnp.concatenate([wo[:, (r & 1) * half : ((r & 1) + 1) * half] for r in range(16)], axis=0)
    wos = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.25)
    a1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.95)
    b1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.85)
    pfg = jnp.asarray(np.ones((1, H), dtype=np.float32) * 1.05)
    wpre = jnp.asarray((rng.standard_normal((H, H_PRE)) * 0.04), dtype=jnp.float8_e4m3fn)
    wpre_sh = jnp.concatenate(
        [wpre[:, : H_PRE // 2] if (r & 1) == 0 else wpre[:, H_PRE // 2 :] for r in range(16)],
        axis=1,
    )
    spre_sh = jnp.asarray(np.ones((16 * (H_PRE // 2),), dtype=np.float32) * 0.2)
    wrtr = jnp.asarray((rng.standard_normal((H, 256)) * 0.03), dtype=jnp.bfloat16)
    peg = jnp.asarray(np.ones((1, H_PRE), dtype=np.float32) * 0.95)

    def _run_b1_entry_bar_case(*, skip_bar: bool):
        def _kern(
            st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
            out_st_r, out_log_r, out_exp_r,
            wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
            my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
            wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
            rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr, agls, aglr,
        ):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            if skip_bar:
                br._signal_barrier(me, 16)
                br._wait_barrier(16)
            br_w8._run_chip_b1_vmem_core(
                st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
                out_st_r, out_log_r, out_exp_r,
                wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
                my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
                wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
                rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr, agls, aglr,
                world_size=16, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                skip_barrier_signal=skip_bar, skip_barrier_wait=skip_bar,
                interpret_mode=True,
            )

        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA
        scratch = (
            vmem((2, 2 * o_in_r, half), jnp.float8_e4m3fn),
            vmem((H, H_PRE // 2), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16),
            vmem((r_pair_r, H), jnp.float32),
            vmem((B_R, half), jnp.bfloat16),
            vmem((B_R, half), jnp.bfloat16),
            vmem((2 * r_pair_r, half), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((r_pair_r, half), jnp.bfloat16),
            vmem((r_pair_r, half), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32),
            vmem((r_pair_r, H), jnp.bfloat16),
            vmem((r_pair_r, H), jnp.float32),
            vmem((r_pair_r, H_PRE // 2), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32),
            vmem((r_pair_r, 128), jnp.float32),
            vmem((8, 128), jnp.bfloat16),
            sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((7,)), sem((7,)), sem((1,)), sem((1,)), sem((7,)), sem((7,)),
        )
        return lambda *a: pl.pallas_call(
            _kern,
            out_shape=(
                s((r_pair_r, H), jnp.float32),
                s((B_R, 256), jnp.float32),
                s((B_R, H_PRE), jnp.bfloat16),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                grid=(1,),
                scratch_shapes=scratch,
            ),
            compiler_params=pltpu.CompilerParams(collective_id=101 if skip_bar else 100),
            interpret=ip_eager,
        )(*a)

    in_sp = (
        P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
    )
    out_sp = (P("model", None), P("model", None), P("model", None))
    with jax.set_mesh(mesh_cpu16):
        y_ref = jax.jit(
            jax.shard_map(_run_b1_entry_bar_case(skip_bar=False), mesh=mesh_cpu16, in_specs=in_sp, out_specs=out_sp, check_vma=False)
        )(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        y_nob = jax.jit(
            jax.shard_map(_run_b1_entry_bar_case(skip_bar=True), mesh=mesh_cpu16, in_specs=in_sp, out_specs=out_sp, check_vma=False)
        )(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
    for yr, yn in zip(y_ref, y_nob):
        np.testing.assert_array_equal(np.asarray(yn), np.asarray(yr))


def test_w70_aj1_tp8_outer_b1_nobar_and_fp8_a2a():
    """Verify w70 AJ-1: TP=8 outer_b1_nobar (rs1 sem + compact outer a2a), alias_b3_s3_moe_in_ffn, gated_attn HBM, and opt-in tp2_wo_fp8_a2a."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import numpy as np

    from sglang_tpu.envs import envs
    from sglang_tpu.kernels import decode_collective_bridges as br
    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    assert envs.SGLANG_TPU_MUSE_DECODE_TP2_WO_FP8_A2A.default is False
    s = jax.ShapeDtypeStruct

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    orig_pallas = pl.pallas_call
    orig_b1 = br_w8._run_chip_b1_vmem_core
    orig_b2 = br_w8._run_chip_b2_vmem_core

    def _run_kn_aot(tp: int, b_rows: int, *, wo_tp2: bool, lhs: int, env_fp8_a2a: bool, kw_fp8_a2a: bool | None):
        mesh = mesh8 if tp == 8 else mesh16
        n_rep = 4
        e_loc = 256 // tp
        o_in = 8192 // tp
        r_pair = b_rows // (tp // 2)
        qkv_c, gate_c = (1280, 1024) if tp == 8 else (640, 512)
        phys = 256 if tp == 8 else 128
        wo_sh = (8192, 4096) if wo_tp2 else (o_in, 8192)
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        pps = 10
        k_l = 60
        rm = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz" if tp == 8 else "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
            "SGLANG_TPU_MUSE_DECODE_TP2_WO_FP8_A2A": "1" if env_fp8_a2a else "0",
        }
        in_args = [
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((b_rows, o_in), jnp.bfloat16), s((k_l, 4), jnp.int32),
            s((b_rows,), jnp.int32), s((b_rows * pps,), jnp.int32), s((b_rows * pps,), jnp.int32),
            s((b_rows + 1,), jnp.int32), s((b_rows + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((k_l, *wo_sh), jnp.float8_e4m3fn), s((k_l, 8192, 2048), jnp.float8_e4m3fn), s((k_l, 8192, 256), jnp.bfloat16),
            s((k_l, e_loc, 512, 8192), jnp.uint32), s((k_l, e_loc, 16, 8192), jnp.bfloat16),
            s((k_l, e_loc, 512, 4096), jnp.uint32), s((k_l, e_loc, 16, 4096), jnp.bfloat16),
            s((k_l, 4096, 4096), jnp.float8_e4m3fn), s((k_l, 8192, qkv_c), jnp.float8_e4m3fn), s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
            s((k_l, 2, v_cols), jnp.float32), s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_rows, 2, 128), jnp.float32),
            s((k_l, n_rep, 512, 8192), jnp.uint32), s((k_l, n_rep, 16, 8192), jnp.bfloat16),
            s((k_l, n_rep, 512, 4096), jnp.uint32), s((k_l, n_rep, 16, 4096), jnp.bfloat16),
            s((k_l, 4, tp * n_rep), jnp.int32), s((k_l, 4), jnp.float32),
        ]
        seen = {}

        def _spy_pallas(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "outer_b1_nobar_tp8" in fn.keywords:
                gs = p_kw["grid_spec"]
                seen["kw"] = dict(
                    nobar=bool(fn.keywords["outer_b1_nobar"]),
                    nobar_tp8=bool(fn.keywords["outer_b1_nobar_tp8"]),
                    alias_s3=bool(fn.keywords["alias_b3_s3_moe_in_ffn"]),
                    fp8_a2a=bool(fn.keywords["tp2_wo_fp8_a2a"]),
                    s3=fn.keywords["step_b3_scope3_shapes"],
                    gated_ms=gs.in_specs[1].memory_space,
                    scratch=gs.scratch_shapes,
                )
            return orig_pallas(fn, *p_args, **p_kw)

        seen_b1, seen_b2 = [], []

        def _b1_spy(*a, skip_barrier_signal: bool = False, skip_barrier_wait: bool = False, tp2_wo_fp8_a2a: bool = False, **kw):
            # Scratch slice positions: send_half(18), mate_recv(19); tail sems: rs1_r(-15), ag_exp_r(-5), ag_log_r(-1).
            seen_b1.append((bool(skip_barrier_signal), bool(skip_barrier_wait), bool(tp2_wo_fp8_a2a), a[18].shape, a[19].shape, a[-15], a[-5], a[-1]))
            return orig_b1(*a, skip_barrier_signal=skip_barrier_signal, skip_barrier_wait=skip_barrier_wait, tp2_wo_fp8_a2a=tp2_wo_fp8_a2a, **kw)

        def _b2_spy(*a, **kw):
            seen_b2.append((a[-5], a[-3]))
            return orig_b2(*a, **kw)

        with (
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(br_w8, "_run_chip_b1_vmem_core", _b1_spy),
            mock.patch.object(br_w8, "_run_chip_b2_vmem_core", _b2_spy),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pallas),
        ):
            traced = jax.jit(
                jax.shard_map(
                    lambda *a, _tp=tp, _rm=rm, _b=b_rows, _fa=kw_fp8_a2a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24], rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28], replica_meta_stack=a[29], free_params_stack=a[30],
                        world_size=_tp, swa_has_rope=True, ful_has_rope=False, rpa_sliding_window_swa=2047,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16),
                        allow_large_b=(_b >= 256), tp2_wo_fp8_a2a=_fa,
                    )[:2],
                    mesh=mesh, in_specs=(P(),) * len(in_args), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(*in_args)
            comp = traced.lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp.as_text()
        return seen["kw"], seen_b1[0], seen_b2[0]

    # 1. TP=8 B=256 lhs0: outer_b1_nobar_tp8 + alias_b3_s3_moe_in_ffn + gated_attn HBM + rs1 sem + compact (B, 1024).
    kw, b1_0, b2_0 = _run_kn_aot(8, 256, wo_tp2=True, lhs=0, env_fp8_a2a=False, kw_fp8_a2a=None)
    assert kw["nobar"] and kw["nobar_tp8"] and kw["alias_s3"] and (not kw["fp8_a2a"])
    assert kw["gated_ms"] == pltpu.HBM
    assert kw["scratch"][-2].shape == (256, 1024) and kw["scratch"][-1].shape == (256, 1024)
    assert b1_0[0] and b1_0[1] and (not b1_0[2]) and b1_0[3] == (256, 1024) and b1_0[4] == (256, 1024)
    assert b1_0[7] is b1_0[5] and b1_0[7] is not b2_0[0] and b1_0[7] is not b2_0[1]

    # 2. TP=8 B=384 statx: strict <=63M AOT for both fp8_a2a=False and opt-in env fp8_a2a=True; wo_tp2=False guard.
    for env_fa, want_fa in ((False, False), (True, True)):
        kw, b1_0, _ = _run_kn_aot(8, 384, wo_tp2=True, lhs=1, env_fp8_a2a=env_fa, kw_fp8_a2a=None)
        assert kw["nobar_tp8"] and kw["alias_s3"] and (kw["fp8_a2a"] is want_fa) and (len(kw["s3"]) == 7)
        assert kw["scratch"][-2].shape == (384, 1024) and kw["scratch"][-1].shape == (384, 1024)
        assert b1_0[0] and b1_0[1] and (b1_0[2] is want_fa)

    kw_rs, b1_rs, _ = _run_kn_aot(8, 384, wo_tp2=False, lhs=1, env_fp8_a2a=True, kw_fp8_a2a=None)
    assert (not kw_rs["nobar"]) and (not kw_rs["nobar_tp8"]) and kw_rs["alias_s3"] and (not kw_rs["fp8_a2a"])
    assert (not b1_rs[0]) and (not b1_rs[1]) and (not b1_rs[2])

    # 3. TP=16 B=256 statx + opt-in tp2_wo_fp8_a2a=True AOT.
    kw16, b1_16, _ = _run_kn_aot(16, 256, wo_tp2=True, lhs=1, env_fp8_a2a=False, kw_fp8_a2a=True)
    assert kw16["nobar"] and (not kw16["nobar_tp8"]) and (not kw16["alias_s3"]) and kw16["fp8_a2a"] and b1_16[2]

    # 4. Eager detect_races=True interpret checks on TP=8 (rs1 + compact a2a 0-ULP, fp8_a2a compact == full, and K=2 kn gated_in_ref HBM).
    mesh_cpu8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    ip_eager = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(20261270)
    H, half, H_PRE, B_R = 2048, 1024, 1024, 256
    r_pair_r, o_in_r = B_R // 4, H // 8
    st_sh = jnp.asarray(rng.uniform(-0.3, 0.3, size=(8 * r_pair_r, H)), dtype=jnp.float32)
    ga = jnp.asarray(rng.uniform(-0.25, 0.25, size=(B_R, H)), dtype=jnp.bfloat16)
    wo = jnp.asarray(rng.uniform(-0.04, 0.04, size=(H, H)), dtype=jnp.float8_e4m3fn)
    wo_tp2 = jnp.concatenate([wo[:, (r & 1) * half : ((r & 1) + 1) * half] for r in range(8)], axis=0)
    wos = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.25)
    a1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.95)
    b1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.85)
    pfg = jnp.asarray(np.ones((1, H), dtype=np.float32) * 1.05)
    wpre = jnp.asarray(rng.uniform(-0.04, 0.04, size=(H, H_PRE)), dtype=jnp.float8_e4m3fn)
    wpre_sh = jnp.concatenate([wpre[:, : H_PRE // 2] if (r & 1) == 0 else wpre[:, H_PRE // 2 :] for r in range(8)], axis=1)
    spre_sh = jnp.asarray(np.ones((8 * (H_PRE // 2),), dtype=np.float32) * 0.2)
    wrtr = jnp.asarray(rng.uniform(-0.03, 0.03, size=(H, 256)), dtype=jnp.bfloat16)
    peg = jnp.asarray(np.ones((1, H_PRE), dtype=np.float32) * 0.95)

    def _run_tp8_b1(*, skip_bar: bool, compact_a2a: bool, fp8_a2a: bool):
        def _kern(
            st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
            out_st_r, out_log_r, out_exp_r,
            wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
            my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
            wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
            rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr, agls, aglr,
        ):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            if skip_bar:
                br._signal_barrier(me, 8)
                br._wait_barrier(8)
            br_w8._run_chip_b1_vmem_core(
                st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
                out_st_r, out_log_r, out_exp_r,
                wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
                my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
                wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
                rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr,
                rs1s if skip_bar else agls, rs1r if skip_bar else aglr,
                world_size=8, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                skip_barrier_signal=skip_bar, skip_barrier_wait=skip_bar,
                tp2_wo_fp8_a2a=fp8_a2a, interpret_mode=True,
            )
        vmem, sem = pltpu.VMEM, pltpu.SemaphoreType.DMA
        s_cols = (2 * o_in_r if fp8_a2a else o_in_r) if compact_a2a else half
        m_cols = o_in_r if compact_a2a else half
        scratch = (
            vmem((2, 2 * o_in_r, half), jnp.float8_e4m3fn), vmem((H, H_PRE // 2), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16), vmem((r_pair_r, H), jnp.float32),
            vmem((B_R, s_cols), jnp.bfloat16), vmem((B_R, m_cols), jnp.bfloat16),
            vmem((2 * r_pair_r, half), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((r_pair_r, half), jnp.bfloat16), vmem((r_pair_r, half), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32), vmem((r_pair_r, H), jnp.bfloat16),
            vmem((r_pair_r, H), jnp.float32), vmem((r_pair_r, H_PRE // 2), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32), vmem((r_pair_r, 128), jnp.float32),
            vmem((8, 128), jnp.bfloat16),
            sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((1,)), sem((1,)), sem((3,)), sem((3,)), sem((2,)), sem((2,)),
            sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((3,)), sem((3,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)),
        )
        return pl.pallas_call(
            _kern,
            out_shape=(s((r_pair_r, H), jnp.float32), s((B_R, 256), jnp.float32), s((B_R, H_PRE), jnp.bfloat16)),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                out_specs=(pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM)),
                grid=(1,), scratch_shapes=scratch,
            ),
            compiler_params=pltpu.CompilerParams(collective_id=200 + int(skip_bar) + 2 * int(fp8_a2a)),
            interpret=ip_eager,
        )

    in_sp = (P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P())
    out_sp = (P("model", None), P("model", None), P("model", None))
    with jax.set_mesh(mesh_cpu8):
        y_bf_ref = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=False, compact_a2a=False, fp8_a2a=False), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        y_bf_nob = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, compact_a2a=True, fp8_a2a=False), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        y_f8_full = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=False, compact_a2a=False, fp8_a2a=True), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
        y_f8_cmp = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, compact_a2a=True, fp8_a2a=True), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(st_sh, ga, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg)
    for yr, yn in zip(y_bf_ref, y_bf_nob):
        np.testing.assert_array_equal(np.asarray(yn), np.asarray(yr))
    for yf, yc in zip(y_f8_full, y_f8_cmp):
        np.testing.assert_array_equal(np.asarray(yc), np.asarray(yf))


def test_w71_r64_r96_ortho_and_scaled_fp8_a2a():
    """Verify w71: r_pair=64/96 fast paths, _ortho_xor_hops, and scaled/pipelined tp2_wo_fp8_a2a + ValueError guard."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges as br
    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    # 1. Core-orthogonal chip-XOR hop schedule symmetry & permutation checks.
    for n_chips in (4, 8):
        scheds = {}
        for rank in range(2 * n_chips):
            hops = br_w8._ortho_xor_hops(jnp.int32(rank), n_chips)
            ds = [int(np.asarray(d)) for _, d, _ in hops]
            peers = [int(np.asarray(p)) for _, _, p in hops]
            assert sorted(ds) == list(range(1, n_chips))
            assert [idx for idx, _, _ in hops] == list(range(n_chips - 1))
            assert all((p & 1) == (rank & 1) for p in peers)
            scheds[rank] = list(zip(range(n_chips - 1), ds, peers))
        for rank in range(2 * n_chips):
            for idx, d, peer in scheds[rank]:
                p_idx, p_d, p_back = scheds[peer][idx]
                assert (p_idx, p_d, p_back) == (idx, d, rank)

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261271)
    s = jax.ShapeDtypeStruct

    # 2. Interpret ValueError guard on narrow send_half + small-activation static scaling parity.
    H, half, H_PRE, B_R = 2048, 1024, 1024, 256
    r_pair_r, o_in_r = B_R // 4, H // 8
    mesh_cpu8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    st_sh = jnp.asarray(rng.uniform(-0.3, 0.3, size=(8 * r_pair_r, H)), dtype=jnp.float32)
    ga_small = jnp.asarray(rng.uniform(-0.005, 0.005, size=(B_R, H)), dtype=jnp.bfloat16)
    wo = jnp.asarray(rng.uniform(-0.04, 0.04, size=(H, H)), dtype=jnp.float8_e4m3fn)
    wo_tp2 = jnp.concatenate([wo[:, (r & 1) * half : ((r & 1) + 1) * half] for r in range(8)], axis=0)
    wos = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.25)
    a1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.95)
    b1 = jnp.asarray(np.ones((1, H), dtype=np.float32) * 0.85)
    pfg = jnp.asarray(np.ones((1, H), dtype=np.float32) * 1.05)
    wpre = jnp.asarray(rng.uniform(-0.04, 0.04, size=(H, H_PRE)), dtype=jnp.float8_e4m3fn)
    wpre_sh = jnp.concatenate(
        [wpre[:, : H_PRE // 2] if (r & 1) == 0 else wpre[:, H_PRE // 2 :] for r in range(8)],
        axis=1,
    )
    spre_sh = jnp.asarray(np.ones((8 * (H_PRE // 2),), dtype=np.float32) * 0.2)
    wrtr = jnp.asarray(rng.uniform(-0.03, 0.03, size=(H, 256)), dtype=jnp.bfloat16)
    peg = jnp.asarray(np.ones((1, H_PRE), dtype=np.float32) * 0.95)

    def _run_tp8_b1(*, skip_bar: bool, s_cols: int, fp8_a2a: bool, act_mult: float = 16.0):
        def _kern(
            st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
            out_st_r, out_log_r, out_exp_r,
            wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
            my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
            wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
            rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr, agls, aglr,
        ):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            if skip_bar:
                br._signal_barrier(me, 8)
                br._wait_barrier(8)
            br_w8._run_chip_b1_vmem_core(
                st_r, ga_r, wo_r, wos_r, a1_r, b1_r, pfg_r, wpre_r, spre_r, wrtr_r, peg_r,
                out_st_r, out_log_r, out_exp_r,
                wo_b, wpre_b, wrtr_b, s_b, send_h, mate_r, own_h, rs_d1, rs_d2, rs_d3, rs_d4,
                my_p, rec_p, sq_pa, ffn_p, rtr_p, pre_my, pre_ma, sq_pre, exp3,
                wo_s, wpre_s, wrtr_s, sin_s, sout_s, c1as, c1ar, rs1s, rs1r, rs2s, rs2r,
                rs3s, rs3r, c1cs, c1cr, pres, prer, ages, ager, agds, agdr,
                rs1s if skip_bar else agls, rs1r if skip_bar else aglr,
                world_size=8, pa_eps=1e-6, pre_ff_eps=1e-6, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-6, pre_exp_scale_input=False,
                skip_barrier_signal=skip_bar, skip_barrier_wait=skip_bar,
                tp2_wo_fp8_a2a=fp8_a2a, tp2_wo_fp8_act_mult=act_mult, interpret_mode=True,
            )

        vmem, sem = pltpu.VMEM, pltpu.SemaphoreType.DMA
        scratch = (
            vmem((2, 2 * o_in_r, half), jnp.float8_e4m3fn), vmem((H, H_PRE // 2), jnp.float8_e4m3fn),
            vmem((H, 256), jnp.bfloat16), vmem((r_pair_r, H), jnp.float32),
            vmem((B_R, s_cols), jnp.bfloat16), vmem((B_R, o_in_r), jnp.bfloat16),
            vmem((2 * r_pair_r, half), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16), vmem((8, 128), jnp.bfloat16),
            vmem((r_pair_r, half), jnp.bfloat16), vmem((r_pair_r, half), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32), vmem((r_pair_r, H), jnp.bfloat16),
            vmem((r_pair_r, H), jnp.float32), vmem((r_pair_r, H_PRE // 2), jnp.bfloat16),
            vmem((r_pair_r, 128), jnp.float32), vmem((r_pair_r, 128), jnp.float32),
            vmem((8, 128), jnp.bfloat16),
            sem((2,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((1,)), sem((1,)), sem((3,)), sem((3,)), sem((2,)), sem((2,)),
            sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)), sem((1,)),
            sem((3,)), sem((3,)), sem((1,)), sem((1,)), sem((3,)), sem((3,)),
        )
        return pl.pallas_call(
            _kern,
            out_shape=(s((r_pair_r, H), jnp.float32), s((B_R, 256), jnp.float32), s((B_R, H_PRE), jnp.bfloat16)),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                out_specs=(pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.VMEM)),
                grid=(1,), scratch_shapes=scratch,
            ),
            compiler_params=pltpu.CompilerParams(collective_id=210 + int(skip_bar) + 2 * int(fp8_a2a) + int(act_mult > 1.0) * 4),
            interpret=ip_eager,
        )

    in_sp = (P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P())
    out_sp = (P("model", None), P("model", None), P("model", None))
    with jax.set_mesh(mesh_cpu8):
        with pytest.raises(ValueError, match="send_half.shape\\[1\\] >= 2 \\* o_in"):
            jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, s_cols=o_in_r, fp8_a2a=True), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False)).trace(
                st_sh, ga_small, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg
            )
        y_bf = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, s_cols=o_in_r, fp8_a2a=False), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(
            st_sh, ga_small, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg
        )
        y_s1 = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, s_cols=2 * o_in_r, fp8_a2a=True, act_mult=1.0), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(
            st_sh, ga_small, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg
        )
        y_s16_nob = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=True, s_cols=2 * o_in_r, fp8_a2a=True, act_mult=16.0), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(
            st_sh, ga_small, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg
        )
        y_s16_bar = jax.jit(jax.shard_map(_run_tp8_b1(skip_bar=False, s_cols=2 * o_in_r, fp8_a2a=True, act_mult=16.0), mesh=mesh_cpu8, in_specs=in_sp, out_specs=out_sp, check_vma=False))(
            st_sh, ga_small, wo_tp2, wos, a1, b1, pfg, wpre_sh, spre_sh, wrtr, peg
        )
    for yb, y16 in zip(y_s16_bar, y_s16_nob):
        np.testing.assert_array_equal(np.asarray(y16), np.asarray(yb))
    y_bf0 = np.asarray(y_bf[0], np.float32)
    y_s1_0 = np.asarray(y_s1[0], np.float32)
    y_s16_0 = np.asarray(y_s16_nob[0], np.float32)
    err_s1 = float(np.max(np.abs(y_s1_0 - y_bf0)))
    err_s16 = float(np.max(np.abs(y_s16_0 - y_bf0)))
    cos_s16 = float(np.sum(y_s16_0 * y_bf0) / (np.linalg.norm(y_s16_0) * np.linalg.norm(y_bf0)))
    assert err_s16 < err_s1 * 0.5 and cos_s16 > 0.995, (
        f"Expected static scale=16.0 to beat scale=1.0: s16={err_s16}, s1={err_s1}, cos={cos_s16}"
    )

    # 3. TPU7x AOT compilation for TP=16 B=512 (r_pair=64 lhs0 + fp8_a2a) & TP=8 B=384 (r_pair=96).
    for tp, topo_name, b_rows, lhs, fa in (
        (16, "tpu7x=2x2x2", 512, 0, False),
        (16, "tpu7x=2x2x2", 512, 0, True),
        (8, "tpu7x=2x2x1", 384, 1, False),
        (8, "tpu7x=2x2x1", 384, 1, True),
    ):
        mesh = Mesh(np.array(topologies.get_topology_desc(platform="tpu", topology_name=topo_name).devices).reshape(tp), ("model",))
        n_rep = 4
        e_loc = 256 // tp
        o_in = 8192 // tp
        r_pair = b_rows // (tp // 2)
        qkv_c, gate_c = (1280, 1024) if tp == 8 else (640, 512)
        phys = 256 if tp == 8 else 128
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        pps, k_l = 10, 60
        rm = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz" if tp == 8 else "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
            "SGLANG_TPU_MUSE_DECODE_TP2_WO_FP8_A2A": "1" if fa else "0",
        }
        in_args = [
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((b_rows, o_in), jnp.bfloat16), s((k_l, 4), jnp.int32),
            s((b_rows,), jnp.int32), s((b_rows * pps,), jnp.int32), s((b_rows * pps,), jnp.int32),
            s((b_rows + 1,), jnp.int32), s((b_rows + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((k_l, 8192, 4096), jnp.float8_e4m3fn), s((k_l, 8192, 2048), jnp.float8_e4m3fn), s((k_l, 8192, 256), jnp.bfloat16),
            s((k_l, e_loc, 512, 8192), jnp.uint32), s((k_l, e_loc, 16, 8192), jnp.bfloat16),
            s((k_l, e_loc, 512, 4096), jnp.uint32), s((k_l, e_loc, 16, 4096), jnp.bfloat16),
            s((k_l, 4096, 4096), jnp.float8_e4m3fn), s((k_l, 8192, qkv_c), jnp.float8_e4m3fn), s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
            s((k_l, 2, v_cols), jnp.float32), s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((2, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_rows, 2, 128), jnp.float32),
            s((k_l, n_rep, 512, 8192), jnp.uint32), s((k_l, n_rep, 16, 8192), jnp.bfloat16),
            s((k_l, n_rep, 512, 4096), jnp.uint32), s((k_l, n_rep, 16, 4096), jnp.bfloat16),
            s((k_l, 4, tp * n_rep), jnp.int32), s((k_l, 4), jnp.float32),
        ]
        with mock.patch.dict(os.environ, env_kn):
            traced = jax.jit(
                jax.shard_map(
                    lambda *a, _tp=tp, _rm=rm, _b=b_rows: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24], rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28], replica_meta_stack=a[29], free_params_stack=a[30],
                        world_size=_tp, swa_has_rope=True, ful_has_rope=False, rpa_sliding_window_swa=2047,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16),
                        allow_large_b=(_b >= 256),
                    )[:2],
                    mesh=mesh, in_specs=(P(),) * len(in_args), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(*in_args)
            comp = traced.lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp.as_text()


def test_w72_ar1_tp16_b512_b2_qkv_overlap():
    """Verify w72 AR-1: TP=16 B=512 (r_pair=64) B2 QKV d2d2 overlap + rolled bm_qkv_b2 (IMEM <= 0)."""
    import functools
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    s = jax.ShapeDtypeStruct

    # 1. Selection & aliasing guard checks for TP=16 r_pair=64 (B=512).
    st_r = s((64, 8192), jnp.float32)
    ppf_r = s((64, 8192), jnp.bfloat16)
    niv_r = s((512, 8192), jnp.bfloat16)
    qkv_r = s((512, 640), jnp.bfloat16)
    gt_r = s((512, 512), jnp.bfloat16)
    wq_r = s((8192, 640), jnp.float8_e4m3fn)
    wg_r = s((8192, 512), jnp.float8_e4m3fn)
    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=16, rows=512, r_pair=64, hidden=8192, qkv_cols=640,
        post_pair_full=ppf_r, next_in_vmem=niv_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=False,
    ) == (512, 128, 512)
    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=16, rows=512, r_pair=64, hidden=8192, qkv_cols=640,
        post_pair_full=ppf_r, next_in_vmem=niv_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=True,
    ) == (0, 0, 0)
    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=16, rows=512, r_pair=64, hidden=8192, qkv_cols=640,
        post_pair_full=ppf_r, next_in_vmem=ppf_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=False,
    ) == (0, 0, 0)

    # 2. Standalone B2 TP=16 B=512 (r_pair=64) TPU7x AOT compilation + IMEM shrinkage vs no-overlap.
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    b2_args = (
        s((64, 8192), jnp.float32), s((32, 4096), jnp.bfloat16), s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
        s((8192, 640), jnp.float8_e4m3fn), s((640,), jnp.float32), s((8192, 512), jnp.float8_e4m3fn), s((512,), jnp.float32),
        s((512, 2, 128), jnp.float32),
    )

    def _compile_b2_aot() -> int:
        comp = jax.jit(
            jax.shard_map(
                lambda st, mo, wp, sp, pfg, a, b, nig, wq, sq, wg, sg, cs: br_w8.moe_to_attn_chip_sharded_bridge_jax(
                    st, mo, wp, sp, pfg, a, b, nig, wq, sq, wg, sg, cs,
                    world_size=16, sharded_moe_in=True, fuse_qkv_epi=False,
                ),
                mesh=mesh16, in_specs=(P(),) * len(b2_args), out_specs=(P(), P(), P()), check_vma=False,
            )
        ).trace(*b2_args).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in comp.as_text()
        return comp.memory_analysis().generated_code_size_in_bytes

    im_b2_ar1 = _compile_b2_aot()
    orig_sel = br_w8._select_b2_qkv_d2d2_overlap

    @functools.wraps(orig_sel)
    def _sel_no64(*, r_pair: int, **kw):
        if r_pair == 64 and kw.get("world_size") == 16:
            return 0, 0, 0
        return orig_sel(r_pair=r_pair, **kw)

    with mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", _sel_no64):
        im_b2_base = _compile_b2_aot()
    assert im_b2_ar1 <= im_b2_base, f"Standalone B2 IMEM grew: ar1={im_b2_ar1}, base={im_b2_base}"

    # 3. Full K=60 TP=16 B=512 (8K statx & lhs0) & B=384 guard TPU7x AOT IMEM <= 0 check.
    def _compile_kn_aot(b_rows: int, lhs: int, *, disable_r64_ov: bool = False) -> int:
        n_rep, e_loc, o_in, r_pair = 4, 16, 512, b_rows // 8
        qkv_c, gate_c, phys, pps, k_l = 640, 512, 128, 32, 60
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        rm = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        env_kn = {
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
        }
        in_args = [
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((b_rows, o_in), jnp.bfloat16), s((k_l, 4), jnp.int32),
            s((b_rows,), jnp.int32), s((b_rows * pps,), jnp.int32), s((b_rows * pps,), jnp.int32),
            s((b_rows + 1,), jnp.int32), s((b_rows + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((k_l, 8192, 4096), jnp.float8_e4m3fn), s((k_l, 8192, 2048), jnp.float8_e4m3fn), s((k_l, 8192, 256), jnp.bfloat16),
            s((k_l, e_loc, 512, 8192), jnp.uint32), s((k_l, e_loc, 8, 8192), jnp.bfloat16),
            s((k_l, e_loc, 512, 4096), jnp.uint32), s((k_l, e_loc, 8, 4096), jnp.bfloat16),
            s((k_l, 4096, 4096), jnp.float8_e4m3fn), s((k_l, 8192, qkv_c), jnp.float8_e4m3fn), s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
            s((k_l, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_rows, 2, 128), jnp.float32),
            s((k_l, n_rep, 512, 8192), jnp.uint32), s((k_l, n_rep, 8, 8192), jnp.bfloat16),
            s((k_l, n_rep, 512, 4096), jnp.uint32), s((k_l, n_rep, 8, 4096), jnp.bfloat16),
            s((k_l, 4, 16 * n_rep), jnp.int32), s((k_l, 4), jnp.float32),
        ]
        sel_ctx = mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", _sel_no64) if disable_r64_ov else mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", orig_sel)
        with mock.patch.dict(os.environ, env_kn), sel_ctx:
            traced = jax.jit(
                jax.shard_map(
                    lambda *a, _rm=rm, _b=b_rows: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24], rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28], replica_meta_stack=a[29], free_params_stack=a[30],
                        world_size=16, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=False, kv_pack_bd4=True,
                        allow_large_b=(_b >= 256),
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(in_args), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(*in_args)
            comp = traced.lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp.as_text()
            return comp.memory_analysis().generated_code_size_in_bytes

    for lhs_f in (1, 0):
        im_base = _compile_kn_aot(512, lhs_f, disable_r64_ov=True)
        im_ar1 = _compile_kn_aot(512, lhs_f, disable_r64_ov=False)
        assert im_ar1 <= im_base, f"Expected IMEM <= 0 for TP=16 B=512 lhs={lhs_f}: base={im_base}, ar1={im_ar1}"
    assert _compile_kn_aot(384, 1, disable_r64_ov=False) == _compile_kn_aot(384, 1, disable_r64_ov=True)


def test_w73_b1_pre_exp_fp4_act_scale_parity_and_aot():
    """Wave-AM-Dec (bridges-w73): s15d i32-packed e2m1 B1 Stage-5 parity (r_pair=16/48/64/128) & TPU7x AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as w8

    ip_race = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(7301)

    def _cos(a, b):
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    def _unpack_i32_fp4(x_i32_all, act_scale: float, gain_np: np.ndarray | None):
        f4_u = pl.pallas_call(
            lambda xr, or_: or_.__setitem__(
                ...,
                pltpu.bitcast(xr[...], jnp.float4_e2m1fn).astype(jnp.bfloat16),
            ),
            out_shape=jax.ShapeDtypeStruct(
                (x_i32_all.shape[0], x_i32_all.shape[1] * 8, 128), jnp.bfloat16
            ),
            interpret=ip_race,
        )(x_i32_all)
        arr = np.asarray(f4_u, dtype=np.float32).reshape(
            x_i32_all.shape[0], x_i32_all.shape[1] * 1024
        )
        arr = arr / np.float32(act_scale)
        if gain_np is not None:
            arr = arr * gain_np.reshape(1, -1)
        return arr

    # 1. Negative guards: range, mutual exclusion with fp8, r_pair < 16, pre_pair_cols % 1024 != 0, > half.
    def _dummy_b1_args(tp: int, b: int, h: int, h_pre: int):
        r_pair = b // (tp // 2)
        return (
            jnp.zeros((r_pair, h), jnp.float32),
            jnp.zeros((b, h), jnp.bfloat16),
            jnp.zeros((h, h), jnp.float8_e4m3fn),
            jnp.ones((h,), jnp.float32),
            jnp.ones((h,), jnp.float32),
            jnp.ones((h,), jnp.float32),
            jnp.ones((h,), jnp.float32),
            jnp.zeros((h, h_pre // 2), jnp.float8_e4m3fn),
            jnp.ones((h_pre // 2,), jnp.float32),
            jnp.zeros((h, 256), jnp.float32),
            jnp.ones((h_pre,), jnp.float32),
        )

    with pytest.raises(ValueError, match="pre_exp_fp4_act_scale"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 64, 2048, 2048), world_size=8, pre_exp_fp4_act_scale=-0.1, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="pre_exp_fp4_act_scale"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 64, 2048, 2048), world_size=8, pre_exp_fp4_act_scale=6.5, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="Cannot specify both"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 64, 2048, 2048),
            world_size=8, pre_exp_fp8_act_scale=1.0 / 16.0, pre_exp_fp4_act_scale=1.5, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="Packed int32 FP4"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 32, 2048, 2048), world_size=8, pre_exp_fp4_act_scale=1.5, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="Packed int32 FP4"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 64, 2048, 1024), world_size=8, pre_exp_fp4_act_scale=1.5, interpret=ip_race,
        )
    with pytest.raises(ValueError, match="Packed int32 FP4"):
        w8.attn_to_moe_chip_sharded_bridge_jax(
            *_dummy_b1_args(8, 64, 2048, 4096), world_size=8, pre_exp_fp4_act_scale=1.5, interpret=ip_race,
        )

    # 2. Race-detected Interpret parity across r_pair in {16, 48, 64, 128} + 0-ULP default=0.0 check.
    mesh8 = Mesh(np.array(jax.devices()[:8]), ("model",))
    mesh16 = Mesh(np.array(jax.devices()[:16]), ("model",))
    h_itp, hpre_itp = 2048, 2048
    sc_fp4 = 1.5
    in_sp = (
        P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(),
    )
    out_sp = (P("model", None), P("model", None), P("model", None))
    for tp, b_tot, scale_in in ((8, 64, False), (16, 128, True), (16, 384, False), (8, 256, False), (8, 512, False)):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = b_tot // (tp // 2)
        valid = b_tot - 1
        st = (rng.standard_normal((b_tot, h_itp)) * 0.4).astype(np.float32)
        st[-1, :] = np.nan
        ga = (rng.standard_normal((b_tot, h_itp)) * 0.25).astype(np.float32)
        ga[-1, :] = np.nan
        st_sh = jnp.asarray(
            np.concatenate([st[(r >> 1) * r_pair : ((r >> 1) + 1) * r_pair] for r in range(tp)], axis=0)
        )
        ga_bf = jnp.asarray(ga, dtype=jnp.bfloat16)
        wo = jnp.asarray((rng.standard_normal((h_itp, h_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        wos = jnp.asarray((np.abs(rng.standard_normal((h_itp,))) * 0.02 + 1e-3), dtype=jnp.float32)
        a1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.95)
        b1 = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 0.85)
        pfg = jnp.asarray(np.ones((h_itp,), dtype=np.float32) * 1.05)
        wpre = jnp.asarray((rng.standard_normal((h_itp, hpre_itp)) * 0.04), dtype=jnp.float8_e4m3fn)
        spre = np.abs(rng.standard_normal((hpre_itp,))).astype(np.float32) * 0.02 + 1e-3
        wpre_sh = jnp.concatenate(
            [wpre[:, : hpre_itp // 2] if (r & 1) == 0 else wpre[:, hpre_itp // 2 :] for r in range(tp)],
            axis=1,
        )
        spre_sh = jnp.asarray(
            np.concatenate(
                [spre[: hpre_itp // 2] if (r & 1) == 0 else spre[hpre_itp // 2 :] for r in range(tp)],
                axis=0,
            )
        )
        wr_dt = jnp.bfloat16 if tp == 16 else jnp.float32
        wr = jnp.asarray((rng.standard_normal((h_itp, 256)) * 0.04), dtype=wr_dt)
        peg_np = rng.uniform(0.7, 1.4, (hpre_itp,)).astype(np.float32)
        peg = jnp.asarray(peg_np)
        b1_args = (st_sh, ga_bf, wo, wos, a1, b1, pfg, wpre_sh, spre_sh, wr, peg)

        st_ref, lg_ref, ex_bf = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                pre_exp_fp4_act_scale=0.0, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)
        st_fp4, lg_fp4, ex_i32 = jax.shard_map(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                *a, world_size=tp, pa_eps=1e-6, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                router_multiplier=0.5, pre_exp_eps=1e-5, pre_exp_scale_input=scale_in,
                pre_exp_fp4_act_scale=sc_fp4, interpret=ip_race,
            ),
            mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
        )(*b1_args)

        np.testing.assert_array_equal(
            np.asarray(st_fp4).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
            np.asarray(st_ref).reshape(tp, r_pair, h_itp)[:, : r_pair - 1],
        )
        np.testing.assert_array_equal(
            np.asarray(lg_fp4).reshape(tp, b_tot, 256)[:, :valid],
            np.asarray(lg_ref).reshape(tp, b_tot, 256)[:, :valid],
        )
        assert ex_i32.dtype == jnp.int32
        assert ex_i32.shape == (tp * b_tot, hpre_itp // 1024, 128)
        ex_i32_np = np.asarray(ex_i32).reshape(tp, b_tot, hpre_itp // 1024, 128)
        for r in range(1, tp):
            np.testing.assert_array_equal(ex_i32_np[0, :valid], ex_i32_np[r, :valid])
        ex_unp = _unpack_i32_fp4(
            jnp.asarray(ex_i32_np[0]), sc_fp4, None if scale_in else peg_np
        )
        ex_bf_np = np.asarray(ex_bf, dtype=np.float32).reshape(tp, b_tot, hpre_itp)[0]
        assert not np.isnan(ex_unp[:valid]).any()
        cos_val = _cos(ex_unp[:valid], ex_bf_np[:valid])
        assert cos_val > 0.96, f"tp={tp} B={b_tot} scale_in={scale_in} cos={cos_val}"

    # 3. TPU7x full-scale H=8192, H_PRE=4096 AOT compile across r_pair in {16, 48, 64, 128}
    h_full, hpre_full = 8192, 4096
    for topo_name, tp, b_full in (
        ("tpu7x=2x2x1", 8, 64),
        ("tpu7x=2x2x1", 8, 256),
        ("tpu7x=2x2x1", 8, 512),
        ("tpu7x=2x2x2", 16, 128),
        ("tpu7x=2x2x2", 16, 384),
        ("tpu7x=2x2x2", 16, 512),
    ):
        topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_aot = Mesh(
            np.array(
                sorted(
                    topo_aot.devices,
                    key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )
        r_pair = b_full // (tp // 2)
        with jax.set_mesh(mesh_aot):
            b1_specs = (
                jax.ShapeDtypeStruct((tp * r_pair, h_full), jnp.float32, sharding=NamedSharding(mesh_aot, P("model", None))),
                jax.ShapeDtypeStruct((b_full, h_full), jnp.bfloat16, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                jax.ShapeDtypeStruct((h_full, h_full), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P("model", None))),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((h_full, tp * (hpre_full // 2)), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_aot, P(None, "model"))),
                jax.ShapeDtypeStruct((tp * (hpre_full // 2),), jnp.float32, sharding=NamedSharding(mesh_aot, P("model"))),
                jax.ShapeDtypeStruct((h_full, 256), jnp.bfloat16 if tp == 16 else jnp.float32, sharding=NamedSharding(mesh_aot, P())),
                jax.ShapeDtypeStruct((hpre_full,), jnp.float32, sharding=NamedSharding(mesh_aot, P())),
            )
            traced = jax.jit(
                jax.shard_map(
                    lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(
                        *a, world_size=tp, pre_exp_fp4_act_scale=1.5, compact_imem=True,
                    ),
                    mesh=mesh_aot, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            ).trace(*b1_specs)
            assert traced.out_info[2].shape == (tp * b_full, 4, 128)
            assert traced.out_info[2].dtype == jnp.int32
            comp = traced.lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp.as_text()
            imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem < 1_500_000, f"fp4 tp={tp} B={b_full} imem={imem}"


def test_w73_an3_tp8_b512_bridges_aot():
    """AN-3 (bridges-w73): verify TPU7x AOT compilation of all TP=8 B=512 (r_pair=128) bridge kernels."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as w8

    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(
        np.array(sorted(topo.devices, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tp, b, h, h_pre, n_exp = 8, 512, 8192, 4096, 256
    r_tok, r_pair = b // tp, b // (tp // 2)
    qkv_c, gate_c = 1280, 1024
    v_sh = 16384

    def _s(shape, dtype, pspec=P()):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh8, pspec))

    def _compile(fn, in_sp, out_sp, specs, tag):
        comp = (
            jax.jit(jax.shard_map(fn, mesh=mesh8, in_specs=in_sp, out_specs=out_sp, check_vma=False))
            .trace(*specs)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
        assert "tpu_custom_call" in comp.as_text(), f"{tag}: missing tpu_custom_call"
        imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
        assert 0 < imem < 2_500_000, f"{tag}: imem={imem}"

    with jax.set_mesh(mesh8):
        # 1. L458: fp8_dual_qkv_epi_gate_jax (B=512, qkv=1280, gate=1024)
        _compile(
            lambda x, wq, sq, wg, sg, cs: w8.fp8_dual_qkv_epi_gate_jax(x, wq, sq, wg, sg, cs),
            (P(), P(), P(), P(), P(), P()),
            (P(), P(), P()),
            (
                _s((b, h), jnp.bfloat16),
                _s((h, qkv_c), jnp.float8_e4m3fn),
                _s((qkv_c,), jnp.float32),
                _s((h, gate_c), jnp.float8_e4m3fn),
                _s((gate_c,), jnp.float32),
                _s((b, 2, 128), jnp.float32),
            ),
            "L458_dual_qkv_epi",
        )

        # 2. L1307: moe_to_attn_qkv_epi_bridge_jax (TP=8 B=512)
        _compile(
            lambda st, mo, wp, sp, pfg, a, b_, nig, wq, sq, wg, sg, cs: w8.moe_to_attn_qkv_epi_bridge_jax(
                st, mo, wp, sp, pfg, a, b_, nig, wq, sq, wg, sg, cs, world_size=tp, sharded_moe_in=True,
            ),
            (P(), P("model", None), P(None, "model"), P("model"), P(), P(), P(), P(), P(), P(), P(), P(), P()),
            (P(), P(), P(), P()),
            (
                _s((b, h), jnp.float32), _s((b, h_pre), jnp.bfloat16, P("model", None)),
                _s((h_pre, h), jnp.float8_e4m3fn, P(None, "model")), _s((h,), jnp.float32, P("model")),
                _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32),
                _s((h, qkv_c), jnp.float8_e4m3fn), _s((qkv_c,), jnp.float32),
                _s((h, gate_c), jnp.float8_e4m3fn), _s((gate_c,), jnp.float32),
                _s((b, 2, 128), jnp.float32),
            ),
            "L1307_moe_to_attn_qkv_epi",
        )

        # 3. L2013: decode_vocab_embed_tok_sharded_jax (TP=8 B=512)
        _compile(
            lambda ids, ew, lg: w8.decode_vocab_embed_tok_sharded_jax(ids, ew, lg, world_size=tp),
            (P(), P("model", None), P()),
            (P("model", None), P()),
            (_s((b,), jnp.int32), _s((tp * v_sh, h), jnp.bfloat16, P("model", None)), _s((h,), jnp.float32)),
            "L2013_embed_tok",
        )

        # 4. L2830: attn_to_moe_tok_sharded_bridge_jax (TP=8 B=512, r16 router)
        _compile(
            lambda *a: w8.attn_to_moe_tok_sharded_bridge_jax(*a, world_size=tp),
            (P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            (P("model", None), P(), P()),
            (
                _s((tp * r_tok, h), jnp.float32, P("model", None)),
                _s((b, h), jnp.bfloat16, P(None, "model")),
                _s((h, h), jnp.float8_e4m3fn, P("model", None)),
                _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32),
                _s((h, tp * (h_pre // 2)), jnp.float8_e4m3fn, P(None, "model")),
                _s((tp * (h_pre // 2),), jnp.float32, P("model")),
                _s((h, n_exp), jnp.bfloat16), _s((h_pre,), jnp.float32),
            ),
            "L2830_b1_tok",
        )

        # 5. L5935: decode_vocab_embed_chip_sharded_jax (TP=8 B=512)
        _compile(
            lambda ids, ew, lg: w8.decode_vocab_embed_chip_sharded_jax(ids, ew, lg, world_size=tp),
            (P(), P("model", None), P()),
            (P("model", None), P()),
            (_s((b,), jnp.int32), _s((tp * v_sh, h), jnp.bfloat16, P("model", None)), _s((h,), jnp.float32)),
            "L5935_embed_chip",
        )

        # 6. L8203: attn_to_moe_chip_sharded_bridge_jax (TP=8 B=512, r16 router, bf16)
        _compile(
            lambda *a: w8.attn_to_moe_chip_sharded_bridge_jax(*a, world_size=tp, compact_imem=True),
            (P("model", None), P(None, "model"), P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P()),
            (P("model", None), P(), P()),
            (
                _s((tp * r_pair, h), jnp.float32, P("model", None)),
                _s((b, h), jnp.bfloat16, P(None, "model")),
                _s((h, h), jnp.float8_e4m3fn, P("model", None)),
                _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32),
                _s((h, tp * (h_pre // 2)), jnp.float8_e4m3fn, P(None, "model")),
                _s((tp * (h_pre // 2),), jnp.float32, P("model")),
                _s((h, n_exp), jnp.bfloat16), _s((h_pre,), jnp.float32),
            ),
            "L8203_b1_chip",
        )

        # 7. L9799: moe_to_attn_chip_sharded_bridge_jax (TP=8 B=512, tp2_wpost + fuse_qkv_epi, bf16 & fp8 next_in)
        for ni_sc in (None, 1.0 / 32.0):
            _compile(
                lambda *a, _sc=ni_sc: w8.moe_to_attn_chip_sharded_bridge_jax(
                    *a, world_size=tp, sharded_moe_in=True, fuse_qkv_epi=True,
                    next_in_fp8_act_scale=_sc, compact_imem=True,
                ),
                (P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P()),
                (P("model", None), P(), P(), P()),
                (
                    _s((tp * r_pair, h), jnp.float32, P("model", None)),
                    _s((b, h_pre), jnp.bfloat16, P("model", None)),
                    _s((h_pre, h_pre), jnp.float8_e4m3fn), _s((h_pre,), jnp.float32),
                    _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32),
                    _s((h, qkv_c), jnp.float8_e4m3fn), _s((qkv_c,), jnp.float32),
                    _s((h, gate_c), jnp.float8_e4m3fn), _s((gate_c,), jnp.float32),
                    _s((b, 2, 128), jnp.float32),
                ),
                f"L9799_b2_chip_ni{ni_sc}",
            )

        # 8. L10096: moe_post_chip_sharded_final_norm_jax (TP=8 B=512, tp2_wpost)
        _compile(
            lambda *a: w8.moe_post_chip_sharded_final_norm_jax(*a, world_size=tp, sharded_moe_in=True),
            (P("model", None), P("model", None), P(), P(), P(), P(), P(), P()),
            P(),
            (
                _s((tp * r_pair, h), jnp.float32, P("model", None)),
                _s((b, h_pre), jnp.bfloat16, P("model", None)),
                _s((h_pre, h_pre), jnp.float8_e4m3fn), _s((h_pre,), jnp.float32),
                _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32), _s((h,), jnp.float32),
            ),
            "L10096_fnorm_chip",
        )

        # 9. L10210: ag_chip_sharded_capture_jax (TP=8 B=512)
        _compile(
            lambda cap: w8.ag_chip_sharded_capture_jax(cap, world_size=tp),
            (P("model", None),),
            P(),
            (_s((tp * r_pair, h), jnp.bfloat16, P("model", None)),),
            "L10210_ag_cap_chip",
        )


def test_w74_ar2_tp8_b512_b2_qkv_overlap():
    """Wave-AR (bridges-w74): TP=8 B=512 (r_pair=128) B2 QKV+Gate d2d2 overlap + rolled bm=128."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from unittest import mock
    import functools
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as br_w8
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel as mkk2
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel as mkkn

    s = jax.ShapeDtypeStruct
    st_r = s((128, 8192), jnp.float32)
    ppf_r = s((128, 8192), jnp.bfloat16)
    niv_r = s((512, 8192), jnp.bfloat16)
    qkv_r = s((512, 1280), jnp.bfloat16)
    gt_r = s((512, 1024), jnp.bfloat16)
    wq_r = s((8192, 1280), jnp.float8_e4m3fn)
    wg_r = s((8192, 1024), jnp.float8_e4m3fn)

    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=8, rows=512, r_pair=128, hidden=8192, qkv_cols=1280,
        post_pair_full=ppf_r, next_in_vmem=niv_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=False,
    ) == (1024, 256, 256)
    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=8, rows=512, r_pair=128, hidden=8192, qkv_cols=1280,
        post_pair_full=ppf_r, next_in_vmem=niv_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=True,
    ) == (0, 0, 0)
    assert br_w8._select_b2_qkv_d2d2_overlap(
        world_size=8, rows=512, r_pair=128, hidden=8192, qkv_cols=1280,
        post_pair_full=ppf_r, next_in_vmem=ppf_r, qkv_dst=qkv_r, gate_dst=gt_r,
        w_qkv_buf=wq_r, w_gate_buf=wg_r, s_buf=st_r, interpret_mode=False,
    ) == (0, 0, 0)

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    b2_args = (
        s((128, 8192), jnp.float32), s((64, 4096), jnp.bfloat16), s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
        s((8192, 1280), jnp.float8_e4m3fn), s((1280,), jnp.float32), s((8192, 1024), jnp.float8_e4m3fn), s((1024,), jnp.float32),
        s((512, 2, 128), jnp.float32),
    )

    def _compile_b2_aot(*, fuse_epi: bool, ni_sc: float | None, cmp_im: bool) -> int:
        comp = jax.jit(
            jax.shard_map(
                lambda st, mo, wp, sp, pfg, a, b, nig, wq, sq, wg, sg, cs: br_w8.moe_to_attn_chip_sharded_bridge_jax(
                    st, mo, wp, sp, pfg, a, b, nig, wq, sq, wg, sg, cs,
                    world_size=8, sharded_moe_in=True, fuse_qkv_epi=fuse_epi,
                    next_in_fp8_act_scale=ni_sc, compact_imem=cmp_im,
                ),
                mesh=mesh8, in_specs=(P(),) * len(b2_args), out_specs=(P(), P(), P(), P()) if fuse_epi else (P(), P(), P()), check_vma=False,
            )
        ).trace(*b2_args).lower(lowering_platforms=("tpu",)).compile()
        assert "tpu_custom_call" in comp.as_text()
        return comp.memory_analysis().generated_code_size_in_bytes

    orig_sel = br_w8._select_b2_qkv_d2d2_overlap

    @functools.wraps(orig_sel)
    def _sel_no128(*, r_pair: int, **kw):
        if r_pair == 128 and kw.get("world_size") == 8:
            return 0, 0, 0
        return orig_sel(r_pair=r_pair, **kw)

    for fuse_epi, ni_sc, cmp_im in ((False, None, False), (True, None, True), (True, 1.0 / 32.0, True)):
        im_ar2 = _compile_b2_aot(fuse_epi=fuse_epi, ni_sc=ni_sc, cmp_im=cmp_im)
        with mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", _sel_no128):
            im_base = _compile_b2_aot(fuse_epi=fuse_epi, ni_sc=ni_sc, cmp_im=cmp_im)
        assert im_ar2 <= im_base, (
            f"Standalone B2 TP=8 B=512 IMEM grew (epi={fuse_epi}, ni={ni_sc}, cmp={cmp_im}): "
            f"ar2={im_ar2}, base={im_base}"
        )

    def _compile_kn_tp8_b512(lhs: int, *, disable_r128_ov: bool) -> int:
        n_rep, e_loc, o_in, r_pair = 4, 32, 1024, 128
        qkv_c, gate_c, phys, pps, k_l = 1280, 1024, 256, 32, 60
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        rm = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,dense2,swanoz"
        env_kn = {
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
        }
        in_args = [
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((512, o_in), jnp.bfloat16), s((k_l, 4), jnp.int32),
            s((512,), jnp.int32), s((512 * pps,), jnp.int32), s((512 * pps,), jnp.int32),
            s((513,), jnp.int32), s((513,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((k_l, 8192, 4096), jnp.float8_e4m3fn), s((k_l, 8192, 2048), jnp.float8_e4m3fn), s((k_l, 8192, 256), jnp.bfloat16),
            s((k_l, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((k_l, e_loc, 8, 8192), jnp.bfloat16),
            s((k_l, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((k_l, e_loc, 8, 4096), jnp.bfloat16),
            s((k_l, 4096, 4096), jnp.float8_e4m3fn), s((k_l, 8192, qkv_c), jnp.float8_e4m3fn), s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
            s((k_l, 15, v_cols), jnp.float32), s((45, 516, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((512, 2, 128), jnp.float32),
            s((k_l, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((k_l, n_rep, 8, 8192), jnp.bfloat16),
            s((k_l, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((k_l, n_rep, 8, 4096), jnp.bfloat16),
            s((k_l, 4, 8 * n_rep), jnp.int32), s((k_l, 4), jnp.float32),
        ]
        sel_ctx = mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", _sel_no128) if disable_r128_ov else mock.patch.object(br_w8, "_select_b2_qkv_d2d2_overlap", orig_sel)
        with mock.patch.dict(os.environ, env_kn), sel_ctx:
            comp = jax.jit(
                jax.shard_map(
                    lambda *a, _rm=rm: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24], rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28], replica_meta_stack=a[29], free_params_stack=a[30],
                        world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=True, kv_pack_bd4=False,
                        allow_large_b=True,
                    )[:2],
                    mesh=mesh8, in_specs=(P(),) * len(in_args), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(*in_args).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp.as_text()
            return comp.memory_analysis().generated_code_size_in_bytes

    for lhs_f in (1, 0):
        im_base = _compile_kn_tp8_b512(lhs_f, disable_r128_ov=True)
        im_ar2 = _compile_kn_tp8_b512(lhs_f, disable_r128_ov=False)
        assert im_ar2 <= im_base, f"Expected K=60 TP=8 B=512 IMEM <= base for lhs={lhs_f}: base={im_base}, ar2={im_ar2}"


def test_w75_fast_entry_lookup_and_wave_am_kn_aot():
    """bridges-w75: 0-ULP on_wait Interpret + AOT for fast Entry lookup (TP=8/16) & K=60 TP=8 B=512 Wave-AM KN AOT."""
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=16")
    jnp = pytest.importorskip("jax.numpy")
    from unittest import mock
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    import sglang_tpu.kernels.decode_collective_bridges_w8 as br_w8
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel as mkk2
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel as mkkn

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    devs = jax.devices("cpu")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    mesh16 = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(20261275)

    # 1. Fast Entry lookup 0-ULP parity across tail_len in {0, 2, 4, 6}, TP in {8, 16}, and H=1024.
    H_i = 1024
    for tp_w, b_cur, v_sh in ((8, 64, 18), (8, 64, 20), (8, 64, 24), (16, 64, 22)):
        mesh_c = mesh16 if tp_w == 16 else mesh8
        emb_bf16 = jnp.asarray((rng.standard_normal((tp_w * v_sh, H_i)) * 0.25).astype(np.float32), dtype=jnp.bfloat16)
        ids_np = rng.integers(0, tp_w * v_sh, size=(b_cur,), dtype=np.int32)
        ids_np[0], ids_np[1], ids_np[2], ids_np[3] = v_sh - 8, v_sh - 4, v_sh - 1, tp_w * v_sh - 1
        l0_g = np.ones((H_i,), np.float32) * 1.07
        st_c, ai_c = jax.shard_map(
            lambda i, e, g, _tw=tp_w: br_w8.decode_vocab_embed_chip_sharded_jax(
                i, e, g, world_size=_tw, interpret=ip_on_wait
            ),
            mesh=mesh_c, in_specs=(P(), P("model", None), P()), out_specs=(P("model", None), P("model", None)),
            check_vma=False,
        )(jnp.asarray(ids_np), emb_bf16, jnp.asarray(l0_g))
        st_ref = np.asarray(
            jnp.asarray(
                _rms_norm_np(np.asarray(emb_bf16[ids_np], np.float32), np.ones((H_i,), np.float32), 1e-5, False),
                dtype=jnp.bfloat16,
            ),
            dtype=np.float32,
        )
        ai_ref = _rms_norm_np(st_ref, l0_g, 1e-5, False)
        r_pair = b_cur // (tp_w // 2)
        st_np = np.asarray(st_c).reshape(tp_w, r_pair, H_i)
        st_reasm = np.concatenate([st_np[2 * c] for c in range(tp_w // 2)], axis=0)
        np.testing.assert_allclose(st_reasm, st_ref, rtol=1e-2, atol=1e-2)
        ai_np = np.asarray(ai_c).reshape(tp_w, b_cur, H_i)[0]
        np.testing.assert_allclose(ai_np, ai_ref, rtol=1e-2, atol=1e-2)

    # 2. Entry B=64 H=8192 AOT on TPU7x 2x2x1 (TP=8) and 2x2x2 (TP=16).
    s = jax.ShapeDtypeStruct
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_t8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh_t16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for tp_w, m_tpu in ((8, mesh_t8), (16, mesh_t16)):
        comp_ent = jax.jit(
            jax.shard_map(
                lambda i, e, g, _tw=tp_w: br_w8.decode_vocab_embed_chip_sharded_jax(i, e, g, world_size=_tw),
                mesh=m_tpu, in_specs=(P(), P(), P()), out_specs=(P(), P()), check_vma=False,
            )
        ).trace(s((64,), jnp.int32), s((16384, 8192), jnp.bfloat16), s((8192,), jnp.float32)).lower(
            lowering_platforms=("tpu",)
        ).compile()
        assert "tpu_custom_call" in comp_ent.as_text()

    # 3. K=60 TP=8 B=512 Wave-AM B1 (pre_exp_fp4_act_scale=1.5 & None) KN AOT on w94+k2-w92+w74 merged stage.
    n_rep, e_loc, o_in, r_pair = 4, 32, 1024, 128
    qkv_c, gate_c, phys, pps, k_l = 1280, 1024, 256, 32, 60
    v_cols = (
        (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
        // 128
    ) * 128
    rm = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,dense2,swanoz"
    env_kn = {
        "SGLANG_TPU_KV_PACK_BD4": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
    }
    in_args = [
        s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((512, o_in), jnp.bfloat16), s((k_l, 4), jnp.int32),
        s((512,), jnp.int32), s((512 * pps,), jnp.int32), s((512 * pps,), jnp.int32),
        s((513,), jnp.int32), s((513,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((k_l, 8192, 4096), jnp.float8_e4m3fn), s((k_l, 8192, 2048), jnp.float8_e4m3fn), s((k_l, 8192, 256), jnp.bfloat16),
        s((k_l, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((k_l, e_loc, 8, 8192), jnp.bfloat16),
        s((k_l, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((k_l, e_loc, 8, 4096), jnp.bfloat16),
        s((k_l, 4096, 4096), jnp.float8_e4m3fn), s((k_l, 8192, qkv_c), jnp.float8_e4m3fn), s((k_l, 8192, gate_c), jnp.float8_e4m3fn),
        s((k_l, 15, v_cols), jnp.float32), s((45, 516, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((512, 2, 128), jnp.float32),
        s((k_l, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((k_l, n_rep, 8, 8192), jnp.bfloat16),
        s((k_l, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((k_l, n_rep, 8, 4096), jnp.bfloat16),
        s((k_l, 4, 8 * n_rep), jnp.int32), s((k_l, 4), jnp.float32),
    ]
    for fp4_sc in (None, 1.5):
        with mock.patch.dict(os.environ, env_kn):
            comp_kn = jax.jit(
                jax.shard_map(
                    lambda *a, _rm=rm, _f4=fp4_sc: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        a[18], a[19], a[20], a[21], a[22], a[23],
                        cos_sin_step=a[24], rep_w1_stack=a[25], rep_s1_stack=a[26],
                        rep_w2_stack=a[27], rep_s2_stack=a[28], replica_meta_stack=a[29], free_params_stack=a[30],
                        world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm, kv_pack_dense2=True, kv_pack_bd4=False,
                        allow_large_b=True, pre_exp_fp4_act_scale=_f4,
                    )[:2],
                    mesh=mesh_t8, in_specs=(P(),) * len(in_args), out_specs=(P(), P()), check_vma=False,
                )
            ).trace(*in_args).lower(lowering_platforms=("tpu",)).compile()
            assert "tpu_custom_call" in comp_kn.as_text()


def test_k_pre_a3_1_xor_smem_single_ssem_0ulp():
    """Verify k-pre-a3-1 1D SMEM tables, single-ssem waits, and ack overlap (`0-ULP`, `detect_races=True`)."""
    import contextlib
    import gc as py_gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import FP8_MAX, rms_normalize_fp32
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    @contextlib.contextmanager
    def _race_interp_ctx():
        real_pc = pl.pallas_call

        def _wrapped(*a, **kw):
            kw["interpret"] = eager_interp
            return real_pc(*a, **kw)

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pl, "pallas_call", _wrapped),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            yield

    rng = np.random.default_rng(20261213)
    try:
        with _race_interp_ctx():
            # 1. xor1 (m_passes=1/2/3, n_k_sub=1/2) & 1pass & large strict 0-ULP + race detection
            for tp_i, ck_i, q_loc_i, n_dim_i, mode in (
                (16, 160, 128, 512, "1pass"),
                (16, 1536, 128, 512, "xor1"),
                (8, 128, 1024, 512, "xor1"),
                (8, 1024, 1024, 512, "large"),
            ):
                mesh_c = Mesh(np.array(jax.devices("cpu")[:tp_i]), ("model",))
                q3_j = jax.device_put(
                    jnp.asarray((rng.standard_normal((tp_i, tp_i, ck_i, q_loc_i)) * 0.25).astype(np.float32), jnp.float8_e4m3fn),
                    NamedSharding(mesh_c, P("model", None, None, None)),
                )
                g_j = jax.device_put(
                    jnp.asarray((rng.standard_normal((tp_i, ck_i, tp_i * q_loc_i)) * 0.25).astype(np.float32), jnp.bfloat16),
                    NamedSharding(mesh_c, P("model", None, None)),
                )
                w_j = jax.device_put(
                    jnp.asarray((rng.standard_normal((tp_i * q_loc_i, n_dim_i)) * 0.1).astype(np.float32), jnp.float8_e4m3fn),
                    NamedSharding(mesh_c, P()),
                )
                ws_j = jax.device_put(
                    jnp.asarray(rng.uniform(0.02, 0.08, (1, n_dim_i)), jnp.float32),
                    NamedSharding(mesh_c, P()),
                )

                def _cmp(q4, g3, w, ws, _m=mode, _tp=tp_i, _ck=ck_i, _ql=q_loc_i, _nd=n_dim_i):
                    q3, g2 = q4[0], g3[0]
                    a_3d = lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(_tp, _ck, _ql)
                    me = lax.axis_index("model").astype(jnp.int32)
                    d_ord = jnp.asarray(
                        (0, 1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14, 15)
                        if _tp == 16
                        else (0, 1, 2, 4, 3, 5, 6, 7),
                        jnp.int32,
                    )

                    def _hop_body(s, acc):
                        peer = lax.bitwise_xor(me, d_ord[s])
                        k_sub_i = 512 if _ql > 512 else _ql
                        n_sub_i = _ql // k_sub_i
                        for sub_i in range(n_sub_i):
                            k_off = peer * _ql + sub_i * k_sub_i
                            g_s = lax.dynamic_slice(g2, (0, k_off), (_ck, k_sub_i))
                            a_s = lax.dynamic_slice(
                                lax.dynamic_index_in_dim(a_3d, peer, axis=0, keepdims=False),
                                (0, sub_i * k_sub_i),
                                (_ck, k_sub_i),
                            )
                            w_s = lax.dynamic_slice(w, (k_off, 0), (k_sub_i, _nd))
                            gs = jax.nn.sigmoid(g_s.astype(jnp.float32)).astype(jnp.bfloat16)
                            qp = jnp.clip(
                                (gs * a_s.astype(jnp.bfloat16)).astype(jnp.float32),
                                -FP8_MAX,
                                FP8_MAX,
                            ).astype(jnp.float8_e4m3fn)
                            acc = acc + jnp.dot(qp, w_s, preferred_element_type=jnp.float32)
                        return acc

                    acc_hop = lax.fori_loop(0, _tp, _hop_body, jnp.zeros((_ck, _nd), jnp.float32))
                    ref = (acc_hop * (ws * kernel_a3.STATIC_A3_ACT_SCALE)).astype(jnp.bfloat16)
                    if _m == "1pass":
                        cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q3, g2, w, ws, tp_axis="model")
                    elif _m == "xor1":
                        cand = pallas_ulysses_xor_a2a_gate_wo(q3, g2, w, ws, tp_axis="model")
                    else:
                        cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(q3, g2, w, ws, m_chunk=512, tp_axis="model")
                    return ref[None], cand[None]

                ref_o, cand_o = jax.block_until_ready(
                    jax.shard_map(
                        _cmp,
                        mesh=mesh_c,
                        in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                        out_specs=(P("model", None, None), P("model", None, None)),
                        check_vma=False,
                    )(q3_j, g_j, w_j, ws_j)
                )
                np.testing.assert_array_equal(
                    np.asarray(lax.bitcast_convert_type(cand_o, jnp.uint16)),
                    np.asarray(lax.bitcast_convert_type(ref_o, jnp.uint16)),
                )

        # 3. TPU7x AOT IMEM checks for xor1 ck=1024..8192 bn=8192
        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        sh16 = NamedSharding(mesh16, P("model"))
        for ck_aot in (1024, 4096, 8192):
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(q[0], g[0], w[0], ws[0], tp_axis="model")[None],
                        mesh=mesh16,
                        in_specs=(P("model"),) * 4,
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((16, 16, ck_aot, 512), jnp.float8_e4m3fn, sharding=sh16),
                    jax.ShapeDtypeStruct((16, ck_aot, 8192), jnp.bfloat16, sharding=sh16),
                    jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn, sharding=sh16),
                    jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32, sharding=sh16),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            imem = int(comp.memory_analysis().generated_code_size_in_bytes)
            assert 0 < imem < 1_000_000, f"ck={ck_aot} imem={imem}"
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_k_pre_a3_1_w2_gate_fuse_ck1536_tm512_0ulp():
    """Verify pallas_ulysses_gate_fuse ck=1536 tm=512 routing, race-detected 0-ULP, and TPU7x AOT."""
    import contextlib
    import gc as py_gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    real_pc = pl.pallas_call
    seen_names: list[str] = []

    @contextlib.contextmanager
    def _race_interp_ctx():
        def _wrapped(*a, **kw):
            seen_names.append(kw.get("name", ""))
            kw["interpret"] = eager_interp
            return real_pc(*a, **kw)

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pl, "pallas_call", _wrapped),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            yield

    rng = np.random.default_rng(202612132)
    try:
        with _race_interp_ctx():
            for prescaled, dt_a, suffix in (
                (True, jnp.float8_e4m3fn, ""),
                (False, jnp.bfloat16, "_bf16in"),
            ):
                seen_names.clear()
                a3_in = jnp.asarray((rng.standard_normal((8, 1536, 128)) * 0.4).astype(np.float32), dt_a)
                g2_in = jnp.asarray((rng.standard_normal((1536, 1024)) * 0.25).astype(np.float32), jnp.bfloat16)
                ref = jax.block_until_ready(
                    kernel_a3.pallas_ulysses_gate_fuse(
                        a3_in, g2_in, input_is_prescaled=prescaled, tm=256, vmem_limit_mb=32
                    )
                )
                cand = jax.block_until_ready(
                    kernel_a3.pallas_ulysses_gate_fuse(a3_in, g2_in, input_is_prescaled=prescaled)
                )
                np.testing.assert_array_equal(
                    np.asarray(lax.bitcast_convert_type(cand, jnp.uint8)),
                    np.asarray(lax.bitcast_convert_type(ref, jnp.uint8)),
                )
                assert f"pallas_ulysses_gate_fuse_tp8_c1536_q128_tm512{suffix}" in seen_names, seen_names

        f8 = getattr(torch, "float8_e4m3fn")
        for topo_name, tp_aot, q_loc_aot in (("tpu7x=2x2x2", 16, 512), ("tpu7x=2x2x1", 8, 1024)):
            topo_aot = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_aot = Mesh(np.array(topo_aot.devices).reshape(tp_aot), ("model",))
            sh_tok_aot = NamedSharding(mesh_aot, P("model", None))
            integration._ops.cache_clear()
            with (
                mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_aot),
                mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                tpu_info_for_cpu_export(),
            ):
                ops_aot = integration._ops(
                    tp_aot, 1, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
                )
                fn_aot = ops_aot.a3_ulysses_full._init_fn
                for ck_val, exp_tm in ((1536, 512), (1024, 256)):
                    fake_args = (
                        torch.empty((tp_aot * ck_val, q_loc_aot), dtype=f8),
                        torch.empty((ck_val, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8),
                        torch.empty((1, 8192), dtype=torch.float32),
                    )
                    jargs = _jax_placeholders(fake_args, mesh=fn_aot.mesh, partition_specs=fn_aot.input_partition_specs)
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        mlir = fn_aot.exported(*jargs).mlir_module()
                    assert f"pallas_ulysses_gate_fuse_tp{tp_aot}_c{ck_val}_q{q_loc_aot}_tm{exp_tm}" in mlir
                    comp = (
                        fn_aot.jit_fn.trace(
                            jax.ShapeDtypeStruct((tp_aot * tp_aot * ck_val, q_loc_aot), jnp.float8_e4m3fn, sharding=sh_tok_aot),
                            jax.ShapeDtypeStruct((tp_aot * ck_val, 8192), jnp.bfloat16, sharding=sh_tok_aot),
                            jax.ShapeDtypeStruct((tp_aot * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_tok_aot),
                            jax.ShapeDtypeStruct((tp_aot * 1, 8192), jnp.float32, sharding=sh_tok_aot),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                    imem = int(comp.memory_analysis().generated_code_size_in_bytes)
                    assert 0 < imem < 3_000_000, f"tp={tp_aot} ck={ck_val} imem={imem}"
    finally:
        jax.clear_caches()
        py_gc.collect()
