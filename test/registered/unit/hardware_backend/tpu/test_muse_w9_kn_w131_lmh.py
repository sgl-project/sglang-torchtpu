# SPDX-License-Identifier: Apache-2.0
"""Unit tests + TPU7x K=62 AOT + Interpret race/0-ULP parity for w131:
  1. 2-scope `kn_k62_fnorm -> #19 fp8_lm_head_argmax` epilogue fusion (`lmh_prefetch=True`, `tn=512/1024`)
  2. `final_norm_only_last=True` `fast_plan=1` IMEM reductions (`TP=8 B=384 8K_w4 <4096KB`, `TP=16 B=512 1K_w4 -174KB`)
"""

from __future__ import annotations

import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np


def test_w131_ops_routing_guards_and_muse_spark_wiring():
    """Verify b1_moe_ops (`_fnlmh`, <=37 args, unpack, 14-tuple prewarm) and muse_spark routing/guards/forward."""
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
        LogitsOutputMode,
    )
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
        _FusedGreedyLogits,
        _select_kn_fused_lm_head_tn,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. Exact silicon-gated 2-scope/3-scope routing matrix (_select_kn_fused_lm_head_tn, updated by w142/w153/w170)
    #    (w170 promotes TP=8 B=128 non-shared 3<=pps<=5 -> 1024; <=2 stays unfused)
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=544, is_shared_ful=True) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=18, is_shared_ful=False) == 512
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=9, is_shared_ful=False) == 512
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=24, is_shared_ful=False) == 512
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=8, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=4, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=2, is_shared_ful=False) is None
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=25, is_shared_ful=False) == 512
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=128, is_shared_ful=False) == 512

    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=544, is_shared_ful=True) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=8, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=18, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=128, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=512, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=4, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=5, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=36, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=0, is_shared_ful=False) is None

    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=4, is_shared_ful=False) is None
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=7, is_shared_ful=False) is None
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=8, is_shared_ful=False) is None  # 3-scope!
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=18, is_shared_ful=False) is None  # 3-scope!
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=544, is_shared_ful=True) is None
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=64, pps_ful=18, is_shared_ful=False) is None
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=64, pps_ful=544, is_shared_ful=True) is None

    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=4, is_shared_ful=False) == 256
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=544, is_shared_ful=True) == 512

    for b_bad in (256, 384, 512):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_bad, pps_ful=4, is_shared_ful=False) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_bad, pps_ful=18, is_shared_ful=False) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_bad, pps_ful=544, is_shared_ful=True) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_bad, pps_ful=544, is_shared_ful=True, sh_grp_ful=32) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_bad, pps_ful=544, is_shared_ful=True, sh_grp_ful=128) is None
        assert _select_kn_fused_lm_head_tn(tp=16, n_tok=b_bad, pps_ful=18, is_shared_ful=False) is None
        assert _select_kn_fused_lm_head_tn(tp=16, n_tok=b_bad, pps_ful=544, is_shared_ful=True) is None

    # 2. b1_moe_ops: schema limit <=37 with ALL optional args + lmh, distinct cache keys,
    #    14-tuple prewarm, ValueError guards, and packed -> (B, 1) unpack.
    lmh_cfg_1024 = (25256, 202048, 202048, 25256, 0.5, 1024, True)
    lmh_cfg_512 = (25256, 202048, 202048, 25256, 0.5, 512, True)
    exported: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda nm, ws, tn, ss, n_out, fn: exported.append((nm, ws, tn, ss, n_out, fn)) or (nm, n_out),
        ),
    ):
        # Guard: lm_head_argmax_cfg without final_norm_only_last
        for bad_kw in (
            dict(final_norm_only_last=False, lm_head_argmax_cfg=lmh_cfg_1024),
            dict(final_norm_only_last=True, lm_head_argmax_cfg=(25256, 202048)),
            dict(final_norm_only_last=True, lm_head_argmax_cfg=(25256, 202048, 202048, 25256, 0.5, 128, True)),
            dict(final_norm_only_last=True, lm_head_argmax_cfg=(25256, 202048, 202048, 25256, 0.0, 1024, True)),
        ):
            raised = False
            try:
                b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(8, **bad_kw)
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for {bad_kw}"

        # Worst-case ALL optional tensors enabled + lmh_w8k/lmh_scale -> 35 tensors + 2 scalars = 37 <= 37!
        op_full = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            num_replicas=4,
            has_spec_slot=True,
            has_free_params=True,
            has_k_summary=True,
            swa_has_rope=True,
            kv_pack_dense2=True,
            rpa_mode_str_swa="w8",
            final_norm_only_last=True,
            lm_head_argmax_cfg=lmh_cfg_1024,
        )
        op_512 = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            num_replicas=4,
            has_spec_slot=True,
            has_free_params=True,
            has_k_summary=True,
            swa_has_rope=True,
            kv_pack_dense2=True,
            rpa_mode_str_swa="w8",
            final_norm_only_last=True,
            lm_head_argmax_cfg=lmh_cfg_512,
        )
        assert op_full != op_512
        nm0, _ws0, tnames0, sspecs0, nout0, local_fn0 = exported[0]
        assert "_fnlmh_" in nm0 and nout0 == 3
        assert tnames0[-2:] == ("lmh_w8k", "lmh_scale")
        assert len(tnames0) + len(sspecs0) == 37

        # Verify _local_step_c_kn unpacks (8, 128) packed argmax -> (B, 1) for B=64 and B=128
        import jax.numpy as jnp

        for b_test in (64, 128):
            pv = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
            pi = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128) + 100
            kv_dummy = jnp.zeros((1, b_test, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            fake_t = [jnp.zeros((1,), dtype=jnp.float32) for _ in tnames0]
            fake_t[2] = jnp.zeros((b_test, 1024), dtype=jnp.bfloat16)  # gated_attn
            seen_call: dict = {}

            def _fake_jax(*_a, **kw):
                seen_call.update(kw)
                return pv, pi, kv_dummy

            with mock.patch.object(b1_moe_ops, "b1_moe_b2_rpad_kn_chip_sharded_jax", side_effect=_fake_jax):
                ov, oi, okv = local_fn0(*fake_t, 0.1, 0.1)
            assert ov.shape == (b_test, 1) and oi.shape == (b_test, 1) and okv.shape == kv_dummy.shape
            np.testing.assert_array_equal(np.asarray(ov[:, 0]), np.arange(b_test, dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(oi[:, 0]), np.arange(b_test, dtype=np.int32) + 100)
            assert seen_call["lmh_tn"] == 1024 and seen_call["lmh_prefetch"] is True
            assert seen_call["lmh_compact_imem"] is True and seen_call["lmh_logit_scale"] == 0.5

        # Prewarm accepts 10-, 13-, and 14-tuple step_c_kn_configs seamlessly
        sc = b1_moe_ops._K2_DEFAULT_SCALARS
        exported.clear()
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            8,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            step_c_kn_configs=[
                ("w8", "w8", True, False, 2048, False, True, False, True, sc),
                ("w8", "w8", True, False, 2048, False, True, False, True, sc, True, 1e-6, False),
                ("w8", "w8", True, False, 2048, False, True, False, True, sc, True, 1e-6, False, lmh_cfg_512),
            ],
        )
        kn_exp = [e for e in exported if "muse_w75_kn_rpad" in e[0]]
        assert len(kn_exp) == 3
        assert "_fn_" not in kn_exp[0][0] and "_fnlmh_" not in kn_exp[0][0] and kn_exp[0][4] == 3
        assert "_fn_" in kn_exp[1][0] and kn_exp[1][4] == 2
        assert "_fnlmh_" in kn_exp[2][0] and kn_exp[2][4] == 3

    # 3. MuseSparkForConditionalGeneration guards + end-to-end forward bypass of logits_processor
    gen = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen)
    m = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m.layers_to_capture = []
    m._w75_step_c_kn_ready = True
    gen.model = m
    gen._megakernel = None
    gen.capture_aux_hidden_states = False
    gen.pp_group = SimpleNamespace(is_last_rank=True)
    gen.text_config = SimpleNamespace(hidden_size=8192)
    gen.lm_head = SimpleNamespace(
        bias=None,
        fp8_w8k=torch.zeros((8192, 25600), dtype=torch.int8),
        fp8_scale=torch.ones((25600,), dtype=torch.float32),
    )
    lp_called = {"n": 0}

    class _FakeLP:
        logit_scale = 0.5
        final_logit_softcapping = None
        use_attn_tp_group = False
        compute_input_logprobs = False
        expected_aux_hidden_states = None

        def __call__(self, *_a, **_k):
            lp_called["n"] += 1
            return "UNFUSED_LP"

    gen.logits_processor = _FakeLP()

    fake_shard = SimpleNamespace(
        width=25256,
        org_vocab_size=202048,
        global_vocab_size=202048,
        org_vocab_padded_count=25256,
    )
    fake_group = SimpleNamespace(world_size=8, rank_in_group=0)
    fb_ok = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        logits_output_mode=LogitsOutputMode.DISTRIBUTED_GREEDY,
        draft_extend_select_index=None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        return_logprob=False,
        return_hidden_states=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        mm_input_embeds=None,
    )

    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_group=fake_group, attn_tp_group=fake_group)),
        mock.patch("sglang_tpu.sampler.distributed_top_k_candidate_width", return_value=64),
        mock.patch("sglang_tpu.top_k.TpuVocabShard.from_lm_head", return_value=fake_shard),
        mock.patch("sglang_tpu.top_k._group_spans_world", return_value=True),
        mock.patch("sglang_tpu.top_k._is_canonical_pallas_shard", return_value=True),
        mock.patch("sglang_tpu.top_k._pallas_shards_cover_vocab", return_value=True),
        mock.patch("sglang.srt.layers.layernorm_sp.runs_sp", return_value=False),
    ):
        ctx = gen._resolve_fused_kn_lm_head_ctx(fb_ok, 128)
        assert ctx is not None and ctx["world_size"] == 8 and ctx["logit_scale"] == 0.5
        assert gen._resolve_fused_kn_lm_head_ctx(fb_ok, 256) is None
        assert gen._resolve_fused_kn_lm_head_ctx(fb_ok, 128, autotune_run_lm_head=False) is None

        # Negative serving guards
        for bad_fb_kw in (
            dict(forward_mode=ForwardMode.EXTEND),
            dict(forward_mode=ForwardMode.TARGET_VERIFY),
            dict(logits_output_mode=LogitsOutputMode.DISTRIBUTED_TOP_K),
            dict(return_logprob=True),
            dict(return_hidden_states=True),
            dict(capture_hidden_mode=CaptureHiddenMode.FULL),
        ):
            bad_fb = SimpleNamespace(**{**fb_ok.__dict__, **bad_fb_kw})
            assert gen._resolve_fused_kn_lm_head_ctx(bad_fb, 128) is None, bad_fb_kw

        # End-to-end MuseSparkForConditionalGeneration.forward returns LogitsProcessorOutput directly
        seen_ctx = {}
        tv = torch.ones((128, 1), dtype=torch.float32) * 3.5
        ti = torch.arange(128, dtype=torch.int32).reshape(128, 1)

        class _FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers_to_capture = []
                self._w75_step_c_kn_ready = True

            def forward(self, _ids, _pos, _fb, input_embeds=None, pp_proxy_tensors=None, fused_lm_head_ctx=None):
                seen_ctx["ctx"] = fused_lm_head_ctx
                return _FusedGreedyLogits(tv, ti)

        gen.model = _FakeModel()
        out = gen.forward(torch.zeros((128,), dtype=torch.int32), torch.zeros((128,), dtype=torch.int32), fb_ok)
        assert isinstance(out, LogitsProcessorOutput)
        assert out.next_token_logits is None
        assert out.next_token_global_top_k_logits.dtype == torch.float32
        assert out.next_token_global_top_k_token_ids.dtype == torch.int64
        assert torch.equal(out.next_token_global_top_k_logits, tv)
        assert torch.equal(out.next_token_global_top_k_token_ids, ti.to(torch.int64))
        assert lp_called["n"] == 0 and seen_ctx["ctx"] is not None


def test_w131_kn_lmh_and_fp1_k62_tpu7x_aot_and_guards():
    """Verify w131 K=62 TPU7x AOT contracts: fast_plan=1 IMEM wins, 3-scope/arg guards, and 2-scope _fnlmh_ AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.fp8_lm_head_fused import fp8_lm_head_argmax_pack_rows
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
        "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
        "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
        "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
        "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
    }

    def _run_case(
        tp: int,
        B_w: int,
        pps_f: int,
        *,
        K_tot: int = 62,
        lhs_fp8: bool = False,
        fnorm: bool = True,
        with_lmh: bool = False,
        lmh_tn: int = 1024,
        lmh_only_w: bool = False,
        compile_aot: bool = True,
    ):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        rm = ("tp16," if bd4 else "") + "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        e_loc, n_rep, phys = 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        r_pair = B_w // (tp // 2)
        wo_shape = (K_tot, 8192, 4096) if (B_w >= 256 and r_pair >= 16) else (K_tot, o_in, 8192)
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        k_qkv = (K_tot - 1) if fnorm else K_tot
        vp = 12800 if bd4 else 25600
        lw = 12628 if bd4 else 25256
        raw_args = [
            s((k_qkv, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_f,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((K_tot, 8192, 2048), jnp.float8_e4m3fn),
            s((K_tot, 8192, 256), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 8192), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 4096), jnp.bfloat16),
            s((K_tot, 4096, 4096), jnp.float8_e4m3fn), s((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
            s((K_tot, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((K_tot, 4), jnp.float32),
            s((K_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 8192), jnp.bfloat16),
            s((K_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 4096), jnp.bfloat16),
            s((K_tot, 4, tp * n_rep), jnp.int32),
            s((8192, vp), jnp.float8_e4m3fn), s((vp,), jnp.float32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
        }
        seen_pc = []
        seen_names = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
                seen_names.append(pkw.get("name", ""))
            return orig_pc(fn, *pa, **pkw)

        out_sp = (P(), P(), P()) if (with_lmh or not fnorm) else (P(), P())
        im_kb = 0.0
        with (
            mock.patch.dict(os.environ, env_case),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            jax.set_mesh(mesh),
        ):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            lowered = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[1], a[2], a[0], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                        a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                        a[20], a[21], a[22],
                        cos_sin_step=a[23], free_params_stack=a[24],
                        rep_w1_stack=a[25], rep_s1_stack=a[26], rep_w2_stack=a[27], rep_s2_stack=a[28],
                        replica_meta_stack=a[29], k_summary_full=None,
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                        kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                        replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=(B_w >= 128),
                        final_norm_only_last=fnorm, final_eps=1e-5, final_scale_input=False,
                        lmh_w8k=(a[30] if (with_lmh or lmh_only_w) else None),
                        lmh_scale=(a[31] if with_lmh else None),
                        lmh_local_width=lw,
                        lmh_org_vocab_size=202048,
                        lmh_global_vocab_size=202048,
                        lmh_org_vocab_padded_count=lw,
                        lmh_logit_scale=0.5,
                        lmh_tn=lmh_tn,
                        lmh_prefetch=True,
                        lmh_compact_imem=True,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=out_sp, check_vma=False,
                )
            ).lower(*sh)
            if with_lmh:
                exp_pr = fp8_lm_head_argmax_pack_rows(B_w)
                assert lowered.out_info[0].shape == (exp_pr, 128) and lowered.out_info[0].dtype == jnp.float32
                assert lowered.out_info[1].shape == (exp_pr, 128) and lowered.out_info[1].dtype == jnp.int32
                assert lowered.out_info[2].shape == (k_qkv, B_w, 1, 4, 128)
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], seen_names[0], im_kb

    # Negative guards: mismatched w/scale and fnorm=False raise ValueError; 3-scope now supports fused lmh (w154)
    for bad_args in (
        dict(tp=8, B_w=128, pps_f=18, fnorm=True, with_lmh=False, lmh_only_w=True),
        dict(tp=8, B_w=128, pps_f=18, fnorm=False, with_lmh=True),
    ):
        raised = False
        try:
            _run_case(**bad_args, K_tot=4, lhs_fp8=True, compile_aot=False)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_args}"

    for s3_args in (
        dict(tp=8, B_w=256, pps_f=18, fnorm=True, with_lmh=True),
        dict(tp=8, B_w=128, pps_f=4, fnorm=True, with_lmh=True),
        dict(tp=16, B_w=128, pps_f=18, fnorm=True, with_lmh=True),
    ):
        kw_s3, nm_s3, _ = _run_case(**s3_args, K_tot=4, lhs_fp8=True, compile_aot=False)
        assert kw_s3["fuse_lm_head_argmax"] is True and kw_s3["use_3scope"] is True
        assert "_fnlmh_" in nm_s3, nm_s3

    # fast_plan=2->1 demotion active win on TP=16 B=512 1K_w4 (w133 Pillar 1 upgrades both fnorm=True/False)
    kw_384_fn, _, _ = _run_case(8, 384, 18, lhs_fp8=True, fnorm=True, compile_aot=False)
    kw_384_no, _, _ = _run_case(8, 384, 18, lhs_fp8=True, fnorm=False, compile_aot=False)
    assert int(kw_384_fn["cfg"].fast_plan) == int(kw_384_no["cfg"].fast_plan) == 2

    kw_512_fn, _, im_512_fn = _run_case(16, 512, 4, lhs_fp8=True, fnorm=True, compile_aot=True)
    assert int(kw_512_fn["cfg"].fast_plan) == 1
    # w161 TP=16 B=512 <=2K unroll_strips=True -> 4419.5KB (<= 4500KB)
    assert im_512_fn <= 4500.0, f"TP16 B512 1K_w4 fnorm IMEM={im_512_fn:.1f}KB > 4500KB"
    kw_512_no, _, _ = _run_case(16, 512, 4, lhs_fp8=True, fnorm=False, compile_aot=False)
    assert int(kw_512_no["cfg"].fast_plan) == 1
    assert kw_512_no["cfg"].tile_m == 64 and kw_512_no["cfg"].replica_tile_m == 128

    # Fused 2-scope #19 lm_head_argmax K=62 TPU7x AOT contracts (incl. tn=256 for B<=64 pps<=5)
    for tp_i, B_i, pps_i, fp8_v, tn_i, im_cap in (
        (8, 128, 128, True, 512, 4250.0),
        (8, 64, 4, False, 256, 3750.0),
        (8, 64, 18, False, 1024, 4220.0),
        # k-dec-moe-53: B=64 U1M16 adds +652KB (3670.5KB < 4096KB) for -2.25ms (-9.51%) 0-ULP win
        (8, 64, 128, False, 512, 3750.0),
        (8, 32, 4, False, 256, 3750.0),
        (16, 128, 4, True, 1024, 4220.0),
    ):
        kw, nm, im = _run_case(
            tp_i, B_i, pps_i, K_tot=62, lhs_fp8=fp8_v, fnorm=True, with_lmh=True, lmh_tn=tn_i, compile_aot=True
        )
        assert kw["fuse_lm_head_argmax"] is True and kw["use_3scope"] is False
        assert kw["lmh_prefetch"] is True and kw["lmh_tn"] == tn_i
        assert "_fnlmh_" in nm, nm
        assert im <= im_cap, (tp_i, B_i, pps_i, tn_i, im, im_cap)


def test_w131_fused_lmh_epilogue_interpret_race_and_0ulp_parity():
    """Verify race-checked NaN Interpret strict 0-ULP parity of _run_fused_lmh_epilogue (pf1 & pf0, tn=256/512/1024, B=32/64/128)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import (
        _run_fused_lmh_epilogue,
    )

    ws, H = 8, 512
    local_width = 960
    vp = 1024
    org_v = ws * local_width
    glob_v = org_v
    org_pad = local_width
    cpus = jax.devices("cpu")
    assert len(cpus) >= ws, f"Need >= {ws} CPU devices, got {len(cpus)}"
    mesh = Mesh(np.array(cpus[:ws]), ("model",))
    rng = np.random.default_rng(131019)
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    w_full = jnp.asarray((rng.standard_normal((H, ws * vp)) * 0.1).astype(np.float32), jnp.float8_e4m3fn)
    sc_full = jnp.asarray(rng.uniform(0.02, 0.08, size=(1, ws * vp)).astype(np.float32))
    orig_pc = pl.pallas_call

    def _pc_interp(fn, *a, **kw):
        kw = dict(kw)
        cp = kw.get("compiler_params")
        cid = getattr(cp, "collective_id", 0) if cp is not None else 0
        kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
        kw["interpret"] = ip
        return orig_pc(fn, *a, **kw)

    with mesh:
        for b_pad, tn_v in ((32, 256), (64, 256), (64, 1024), (128, 1024), (128, 512)):
            x = jnp.asarray((rng.standard_normal((b_pad, H)) * 0.25).astype(np.float32), jnp.bfloat16)

            with mock.patch.object(pl, "pallas_call", side_effect=_pc_interp):
                ref_v, ref_i = jax.shard_map(
                    lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                        xr, wr, sr,
                        world_size=ws,
                        local_width=local_width,
                        org_vocab_size=org_v,
                        global_vocab_size=glob_v,
                        org_vocab_padded_count=org_pad,
                        logit_scale=0.5,
                        tn=1024,
                        fp8_act=False,
                    ),
                    mesh=mesh,
                    in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()),
                    check_vma=False,
                )(x, w_full, sc_full)

            eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
                b_pad=b_pad, h=H, vp=vp, world_size=ws, tn=tn_v, include_scale_vmem=True
            )
            pack_rows = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)
            v_shapes_t = tuple(v_shapes)
            s_shapes_t = tuple(s_shapes)

            for prefetch in (False, True):
                def _run_epi(xr, wr, sr, *, _pf=prefetch):
                    def _kern(x_ref, w_hbm, sc_hbm, ov_ref, oi_ref):
                        if _pf:
                            def _outer(w_b, sc_v, w_s, sc_s):
                                lmh_mod.prestart_fp8_lm_head_w_dma(
                                    w_hbm, w_b, w_s,
                                    tn=eff_tn, vp=vp,
                                    scale_hbm_ref=sc_hbm, scale_vmem_ref=sc_v, scale_sem=sc_s,
                                )
                                _run_fused_lmh_epilogue(
                                    x_ref, w_hbm, sc_hbm, ov_ref, oi_ref,
                                    world_size=ws,
                                    local_width=local_width,
                                    org_vocab_size=org_v,
                                    global_vocab_size=glob_v,
                                    org_vocab_padded_count=org_pad,
                                    logit_scale=0.5,
                                    tn=eff_tn,
                                    bm_mxu=bm_mxu,
                                    use_vreg_carry=use_vreg,
                                    vmem_shapes=v_shapes_t,
                                    sem_shapes=s_shapes_t,
                                    prestarted_w_buf=w_b,
                                    prestarted_scale_vmem=sc_v,
                                    prestarted_w_sem=w_s,
                                    prestarted_scale_sem=sc_s,
                                    compact_imem=True,
                                )

                            pl.run_scoped(_outer, v_shapes_t[0], v_shapes_t[-1], s_shapes_t[0], s_shapes_t[-1])
                        else:
                            _run_fused_lmh_epilogue(
                                x_ref, w_hbm, sc_hbm, ov_ref, oi_ref,
                                world_size=ws,
                                local_width=local_width,
                                org_vocab_size=org_v,
                                global_vocab_size=glob_v,
                                org_vocab_padded_count=org_pad,
                                logit_scale=0.5,
                                tn=eff_tn,
                                bm_mxu=bm_mxu,
                                use_vreg_carry=use_vreg,
                                vmem_shapes=v_shapes_t,
                                sem_shapes=s_shapes_t,
                                compact_imem=True,
                            )

                    pv, pi = pl.pallas_call(
                        _kern,
                        out_shape=(
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.float32),
                            jax.ShapeDtypeStruct((pack_rows, 128), jnp.int32),
                        ),
                        in_specs=(
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                        ),
                        out_specs=(
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=1),
                        interpret=ip,
                    )(xr, wr, sr)
                    return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)

                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    got_v, got_i = jax.shard_map(
                        _run_epi,
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )(x, w_full, sc_full)
                assert "race" not in buf.getvalue().lower(), buf.getvalue()
                assert np.all(np.isfinite(np.asarray(got_v, dtype=np.float32)))
                np.testing.assert_array_equal(
                    np.asarray(ref_v, dtype=np.float32).view(np.uint32),
                    np.asarray(got_v, dtype=np.float32).view(np.uint32),
                )
                np.testing.assert_array_equal(
                    np.asarray(ref_i, dtype=np.int32),
                    np.asarray(got_i, dtype=np.int32),
                )
    jax.clear_caches()
    gc.collect()
