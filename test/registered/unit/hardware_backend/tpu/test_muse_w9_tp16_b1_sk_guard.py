# SPDX-License-Identifier: Apache-2.0
"""Guard tests for replicated small-batch (B=1,2,4) superkernel bridge fallback."""

from __future__ import annotations

import os
import types
import unittest
from unittest import mock

import torch


def _make_norm(width: int):
    from sglang_tpu.models.muse_spark import MuseSparkRMSNorm

    n = MuseSparkRMSNorm(width, eps=1e-5, scale_input=True)
    n.weight = torch.nn.Parameter(torch.ones((width,), dtype=torch.bfloat16))
    return n


def _make_tp_layer(tp: int):
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer

    h_dim, h_pre = 8192, 4096
    lyr = object.__new__(MuseSparkDecoderLayer)
    torch.nn.Module.__init__(lyr)
    lyr._decode_col_bridges = 3
    lyr._decode_fused_o_proj_ar = 0
    lyr._decode_norm_layout = 0
    lyr._w9_b1_moe_b2_superkernel = True
    lyr._w8_bridge_qkv_epi = True

    op = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(op)
    op.tp_size = tp
    op.reduce_results = True
    op.bias = None
    op.output_size = h_dim

    attn = types.SimpleNamespace(
        o_proj=op,
        _o_proj_w8k=torch.zeros((h_dim // tp, h_dim), dtype=torch.float8_e4m3fn),
        _o_proj_scale=torch.ones((h_dim,), dtype=torch.float32),
        q_size=1024 if tp == 8 else 512,
        kv_size=128 if tp == 8 else 64,
        decode_qkv_epilogue=True,
        rotary_emb=object(),
    )

    class _AttnCallable:
        def __init__(self, ns):
            self.__dict__.update(ns.__dict__)
            self.call_log: list[dict] = []
            self.oproj_log: list[tuple[int, bool]] = []

        def __call__(
            self,
            _pos,
            attn_in,
            _fb,
            *,
            return_gated_attn: bool = False,
            precomputed_qkv_gate=None,
            precomputed_prepared_qkvg=None,
            skip_o_proj_all_reduce: bool = False,
            **_kw,
        ):
            self.call_log.append(
                {
                    "attn_in_is_none": attn_in is None,
                    "precomputed_qkv_gate": precomputed_qkv_gate,
                    "precomputed_prepared_qkvg": precomputed_prepared_qkvg,
                    "skip_o_proj_all_reduce": skip_o_proj_all_reduce,
                }
            )
            if precomputed_prepared_qkvg is not None:
                b = int(precomputed_prepared_qkvg[0].shape[0])
            elif precomputed_qkv_gate is not None:
                b = int(precomputed_qkv_gate[0].shape[0])
            else:
                b = int(attn_in.shape[0])
            if return_gated_attn:
                return torch.ones((b, h_dim // tp), dtype=torch.bfloat16)
            return torch.ones((b, h_dim), dtype=torch.bfloat16)

        def _forward_o_proj(self, gated, _fb, *, skip_o_proj_all_reduce: bool = False):
            self.oproj_log.append((int(gated.shape[0]), skip_o_proj_all_reduce))
            return torch.full((int(gated.shape[0]), h_dim), 2.0, dtype=torch.bfloat16)

    lyr.self_attn = _AttnCallable(attn)

    e_local = 256 // tp
    mlp = types.SimpleNamespace(
        tp_size=tp,
        router_multiplier=1.0,
        fuses_pre_gather=lambda *_a, **_kw: False,
        fuses_post_gather=lambda *_a, **_kw: False,
        pre_expert_norm=_make_norm(h_pre),
        _fused_decode_mode="sparse",
        _fused_decode_op=object(),
        _fused_decode_batches=(8, 16, 64),
        _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
        _fused_decode_num_replicas=0,
        _fused_decode_has_spec_slot=False,
        _fused_decode_replica_cost_mode="tiles",
        _free_params_for_batch=lambda _b: None,
        _norm_2d=lambda: torch.ones((1, h_pre), dtype=torch.bfloat16),
        _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
        experts=types.SimpleNamespace(),
        _buffers={
            "_w7_wpre_w8k": torch.zeros((h_dim, h_pre // tp), dtype=torch.float8_e4m3fn),
            "_w7_spre": torch.ones((h_pre // tp,), dtype=torch.float32),
            "_w7_wrouter_km": torch.zeros((h_dim, 256), dtype=torch.bfloat16),
            "_w7_wpost_w8k": torch.zeros((h_pre, h_dim // tp), dtype=torch.float8_e4m3fn),
            "_w7_spost": torch.ones((h_dim // tp,), dtype=torch.float32),
            "_decode_fp4_w1": torch.zeros((1,), dtype=torch.uint8)
            .view(torch.float4_e2m1fn_x2)
            .expand(e_local, 4096, 4096),
            "_decode_fp4_s1": torch.ones((1,), dtype=torch.bfloat16).expand(e_local, 8, 8192),
            "_decode_fp4_w2": torch.zeros((1,), dtype=torch.uint8)
            .view(torch.float4_e2m1fn_x2)
            .expand(e_local, 4096, 2048),
            "_decode_fp4_s2": torch.ones((1,), dtype=torch.bfloat16).expand(e_local, 8, 4096),
        },
    )

    class _MlpCallable:
        def __init__(self, ns):
            self.__dict__.update(ns.__dict__)

        def __call__(self, x, *_a, **_kw):
            return x.to(torch.float32)

    lyr.mlp = _MlpCallable(mlp)
    lyr.input_layernorm = _make_norm(h_dim)
    lyr.post_attention_layernorm = _make_norm(h_dim)
    lyr.pre_feedforward_layernorm = _make_norm(h_dim)
    lyr.post_feedforward_layernorm = _make_norm(h_dim)
    gate = lambda s, x: s + x.to(s.dtype)
    gate.alpha = torch.ones((h_dim,), dtype=torch.float32)
    gate.beta = torch.ones((h_dim,), dtype=torch.float32)
    lyr.post_attention_residual_gate = gate
    lyr.post_feedforward_residual_gate = gate

    next_attn = types.SimpleNamespace(
        _buffers={
            "_w7_wqkv_w8k": torch.zeros((h_dim, (1280 if tp == 8 else 640)), dtype=torch.float8_e4m3fn),
            "_w7_sqkv": torch.ones((1280 if tp == 8 else 640,), dtype=torch.float32),
            "_w7_wgate_w8k": torch.zeros((h_dim, (1024 if tp == 8 else 512)), dtype=torch.float8_e4m3fn),
            "_w7_sgate": torch.ones((1024 if tp == 8 else 512,), dtype=torch.float32),
        },
        q_size=1024 if tp == 8 else 512,
        kv_size=128 if tp == 8 else 64,
        decode_qkv_epilogue=True,
        rotary_emb=object(),
        norm_eps=1e-5,
        query_scale=1.0,
        attn=types.SimpleNamespace(k_scale_float=1.0, v_scale_float=1.0),
    )
    return lyr, next_attn


def _make_decode_fb():
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    return types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        attn_backend=types.SimpleNamespace(can_forward_decode_prepared=lambda *_: True),
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        extend_seq_lens=None,
    )


class TestMuseW9Tp16B1SkGuard(unittest.TestCase):
    """Ensure B in (1, 2, 4) never falls into rows>=8 Wave-7 bridges or drops precomputed attn."""

    def test_tp16_small_rep_disabled_without_tp16_qkv_epi_or_b2_support(self):
        from sglang_tpu.kernels import decode_collective_bridges as dcb

        fb = _make_decode_fb()
        lyr16, next_attn16 = _make_tp_layer(16)
        next_in = _make_norm(8192)

        for n_tok in (1, 2, 4):
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "WORLD_SIZE": "16",
                        "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "0",
                        "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                    },
                ),
                mock.patch.object(
                    dcb,
                    "get_attn_to_moe_bridge_op",
                    side_effect=AssertionError("must not enter rows>=8 bridge"),
                ),
                mock.patch.object(
                    lyr16,
                    "_try_b1_moe_replicated_b16_superkernel",
                    side_effect=AssertionError("must not enter superkernel without TP16_QKV_EPI"),
                ),
            ):
                self.assertEqual(
                    lyr16._active_w7_bridges(
                        n_tok,
                        fb,
                        is_dec_step=True,
                        next_input_layernorm=next_in,
                        next_layer_attn=next_attn16,
                        sharded_stream=False,
                    ),
                    (0, 0),
                )
                out = lyr16.forward(
                    positions=torch.zeros((n_tok,), dtype=torch.int32),
                    stream=torch.zeros((n_tok, 8192), dtype=torch.float32),
                    forward_batch=fb,
                    next_input_layernorm=next_in,
                    cos_sin_step=torch.zeros((n_tok, 2, 128), dtype=torch.float32),
                    next_layer_attn=next_attn16,
                )
                self.assertEqual(tuple(out.shape), (n_tok, 8192))

            # mode=2 sets b1_kind=0, b2_kind=3 -> must return (0, 0) for valid_small_rep.
            prev_mode = lyr16._decode_col_bridges
            lyr16._decode_col_bridges = 2
            try:
                with mock.patch.dict(
                    os.environ,
                    {"WORLD_SIZE": "16", "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1"},
                ):
                    self.assertEqual(
                        lyr16._active_w7_bridges(
                            n_tok,
                            fb,
                            is_dec_step=True,
                            next_input_layernorm=next_in,
                            next_layer_attn=next_attn16,
                            sharded_stream=False,
                        ),
                        (0, 0),
                    )
            finally:
                lyr16._decode_col_bridges = prev_mode

            # Missing next_layer_attn weights (b2_kind=2) or FUSE_L61=0 on last layer (b2_kind=1)
            # must also return (0, 0) instead of falling through to get_attn_to_moe_bridge_op.
            with mock.patch.dict(
                os.environ,
                {
                    "WORLD_SIZE": "16",
                    "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "0",
                },
            ):
                self.assertEqual(
                    lyr16._active_w7_bridges(
                        n_tok,
                        fb,
                        is_dec_step=True,
                        next_input_layernorm=next_in,
                        next_layer_attn=None,
                        sharded_stream=False,
                    ),
                    (0, 0),
                )
                self.assertEqual(
                    lyr16._active_w7_bridges(
                        n_tok,
                        fb,
                        is_dec_step=True,
                        next_input_layernorm=None,
                        next_layer_attn=None,
                        sharded_stream=False,
                    ),
                    (0, 0),
                )

            # Even if _active_w7_bridges allows (2, 3), runtime None from
            # _try_b1_moe_replicated_b16_superkernel (e.g. cos_sin_step=None) must fall back cleanly
            # without calling get_attn_to_moe_bridge_op or duplicate input_layernorm.
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "WORLD_SIZE": "16",
                        "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                        "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                    },
                ),
                mock.patch.object(
                    dcb,
                    "get_attn_to_moe_bridge_op",
                    side_effect=AssertionError("must not fall through to rows>=8 bridge"),
                ),
                mock.patch.object(
                    lyr16.input_layernorm,
                    "forward",
                    wraps=lyr16.input_layernorm.forward,
                ) as ln_spy,
            ):
                self.assertEqual(
                    lyr16._active_w7_bridges(
                        n_tok,
                        fb,
                        is_dec_step=True,
                        next_input_layernorm=next_in,
                        next_layer_attn=next_attn16,
                        sharded_stream=False,
                    ),
                    (2, 3),
                )
                out_fb = lyr16.forward(
                    positions=torch.zeros((n_tok,), dtype=torch.int32),
                    stream=torch.zeros((n_tok, 8192), dtype=torch.float32),
                    forward_batch=fb,
                    next_input_layernorm=next_in,
                    cos_sin_step=None,
                    next_layer_attn=next_attn16,
                )
                self.assertEqual(tuple(out_fb.shape), (n_tok, 8192))
                self.assertEqual(ln_spy.call_count, 1)

        # TP=8 with _w8_bridge_qkv_epi=True still activates (2, 3) and calls the superkernel.
        lyr8, next_attn8 = _make_tp_layer(8)
        with (
            mock.patch.dict(
                os.environ,
                {"WORLD_SIZE": "8", "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "0"},
            ),
            mock.patch.object(
                lyr8,
                "_try_b1_moe_replicated_b16_superkernel",
                return_value=("SK_OK",),
            ) as sk_mock,
        ):
            self.assertEqual(
                lyr8._active_w7_bridges(
                    1,
                    fb,
                    is_dec_step=True,
                    next_input_layernorm=next_in,
                    next_layer_attn=next_attn8,
                    sharded_stream=False,
                ),
                (2, 3),
            )
            res8 = lyr8.forward(
                positions=torch.zeros((1,), dtype=torch.int32),
                stream=torch.zeros((1, 8192), dtype=torch.float32),
                forward_batch=fb,
                next_input_layernorm=next_in,
                cos_sin_step=torch.zeros((1, 2, 128), dtype=torch.float32),
                next_layer_attn=next_attn8,
            )
            self.assertEqual(res8, ("SK_OK",))
            self.assertEqual(sk_mock.call_count, 1)

    def test_small_rep_fallback_preserves_precomputed_gated_and_qkvg(self):
        from sglang_tpu.kernels import decode_collective_bridges as dcb

        fb = _make_decode_fb()
        next_in = _make_norm(8192)
        for tp in (8, 16):
            for n_tok in (1, 2, 4):
                lyr, next_attn = _make_tp_layer(tp)
                # 1. precomputed_gated on final layer with FUSE_L61=0 / final_layernorm=None
                # must call _forward_o_proj and never re-invoke self_attn.__call__.
                lyr.self_attn.call_log.clear()
                lyr.self_attn.oproj_log.clear()
                pre_gated = torch.ones((n_tok, 8192 // tp), dtype=torch.bfloat16)
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "WORLD_SIZE": str(tp),
                            "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                            "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "0",
                        },
                    ),
                    mock.patch.object(
                        dcb,
                        "get_attn_to_moe_bridge_op",
                        side_effect=AssertionError("must not enter rows>=8 bridge"),
                    ),
                ):
                    out_g = lyr.forward(
                        positions=torch.zeros((n_tok,), dtype=torch.int32),
                        stream=torch.zeros((n_tok, 8192), dtype=torch.float32),
                        forward_batch=fb,
                        precomputed_gated=pre_gated,
                        next_input_layernorm=None,
                        next_layer_attn=None,
                        final_layernorm=None,
                    )
                self.assertEqual(tuple(out_g.shape), (n_tok, 8192))
                self.assertEqual(lyr.self_attn.call_log, [])
                self.assertEqual(lyr.self_attn.oproj_log, [(n_tok, False)])

                # 2. precomputed_prepared_qkvg & precomputed_qkv_gate must be forwarded when
                # sk16_out returns None (e.g. cos_sin_step=None).
                lyr.self_attn.call_log.clear()
                prep_qkvg = (
                    torch.zeros((n_tok, 4, 128), dtype=torch.bfloat16),
                    torch.zeros((n_tok, 2, 128), dtype=torch.bfloat16),
                    torch.zeros((n_tok, 512), dtype=torch.bfloat16),
                )
                qkv_gate = (
                    torch.zeros((n_tok, 768), dtype=torch.bfloat16),
                    torch.zeros((n_tok, 512), dtype=torch.bfloat16),
                )
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "WORLD_SIZE": str(tp),
                            "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                            "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                        },
                    ),
                    mock.patch.object(
                        dcb,
                        "get_attn_to_moe_bridge_op",
                        side_effect=AssertionError("must not enter rows>=8 bridge"),
                    ),
                ):
                    lyr.forward(
                        positions=torch.zeros((n_tok,), dtype=torch.int32),
                        stream=torch.zeros((n_tok, 8192), dtype=torch.float32),
                        forward_batch=fb,
                        precomputed_prepared_qkvg=prep_qkvg,
                        next_input_layernorm=next_in,
                        cos_sin_step=None,
                        next_layer_attn=next_attn,
                    )
                    lyr.forward(
                        positions=torch.zeros((n_tok,), dtype=torch.int32),
                        stream=torch.zeros((n_tok, 8192), dtype=torch.float32),
                        forward_batch=fb,
                        precomputed_qkv_gate=qkv_gate,
                        next_input_layernorm=next_in,
                        cos_sin_step=None,
                        next_layer_attn=next_attn,
                    )
                self.assertEqual(len(lyr.self_attn.call_log), 2)
                self.assertTrue(lyr.self_attn.call_log[0]["attn_in_is_none"])
                self.assertIs(lyr.self_attn.call_log[0]["precomputed_prepared_qkvg"], prep_qkvg)
                self.assertTrue(lyr.self_attn.call_log[1]["attn_in_is_none"])
                self.assertIs(lyr.self_attn.call_log[1]["precomputed_qkv_gate"], qkv_gate)

    def test_text_model_small_rep_fuse_final_norm_off_preserves_carried_gated(self):
        from sglang_tpu.models.muse_spark import MuseSparkTextModel

        fb = _make_decode_fb()
        for tp in (8, 16):
            lyr0, _ = _make_tp_layer(tp)
            lyr1, _ = _make_tp_layer(tp)
            carried_g = torch.ones((2, 8192 // tp), dtype=torch.bfloat16)

            def _lyr0_fwd(*_a, **_kw):
                return (
                    torch.zeros((2, 8192), dtype=torch.float32),
                    carried_g,
                    None,
                    None,
                    None,
                )

            lyr0.forward = _lyr0_fwd

            m = object.__new__(MuseSparkTextModel)
            torch.nn.Module.__init__(m)
            m.config = types.SimpleNamespace(rms_norm_eps=1e-5, hidden_size=8192)
            m.prefill_kernels = None
            m.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
            m.start_layer = 0
            m.end_layer = 2
            m.layers = torch.nn.ModuleList([lyr0, lyr1])
            m.norm = _make_norm(8192)
            m.rotary_emb = types.SimpleNamespace(cos_sin_pairs=None)
            m.layers_to_capture = []
            m._capture_slots_by_layer = {}
            m._decode_col_bridges = 3
            m._decode_norm_layout = 0
            m._w20_step_c_k2_rep_b16_ready = True
            m._w8_fuse_final_norm = False
            m._w75_step_c_kn_ready = False
            m._w9_m2m_supports_chip_sh = False
            m._w8_pallas_embed_enabled = False
            m._w9_chip_sharded_bridges = False
            m._w8_tok_sharded_bridges = False
            m.embed_tokens = lambda ids: torch.zeros((int(ids.shape[0]), 8192), dtype=torch.bfloat16)

            with mock.patch.dict(
                os.environ,
                {
                    "WORLD_SIZE": str(tp),
                    "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                    "SGLANG_TPU_MUSE_DECODE_FUSE_FINAL_NORM": "0",
                    "SGLANG_TPU_MUSE_MK_M2M": "0",
                },
            ):
                out = m.forward(
                    input_ids=torch.zeros((2,), dtype=torch.int32),
                    positions=torch.zeros((2,), dtype=torch.int32),
                    forward_batch=fb,
                )
            self.assertEqual(tuple(out.shape), (2, 8192))
            self.assertEqual(lyr1.self_attn.call_log, [])
            self.assertEqual(lyr1.self_attn.oproj_log, [(2, False)])


if __name__ == "__main__":
    unittest.main()
