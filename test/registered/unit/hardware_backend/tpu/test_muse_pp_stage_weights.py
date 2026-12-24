"""Muse PP prefill stage weight conversions on small synthetic tensors (host-only)."""

import unittest

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.fp4_moe import _transpose_packed_fp4
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.weights import (
    fp4_bytes_to_words,
    fp4_stock_chunks,
    fp8_bytes_to_words,
    fp8_channel_scales,
    fp8_stock_chunks,
    qkvg_k_major,
    requant_stock_fp4,
    rope_table,
)
from sglang_tpu.moe.nvfp4_requant import requant_nvfp4_blocks

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

E, K, N = 2, 512, 256


def _fp4_codes_from_words(words: torch.Tensor) -> torch.Tensor:
    """int32 [e, K/8, N] -> codes [e, K, N]: nibble p of word r is K row 8r + p."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)[None, None, :, None]
    codes = (words[:, :, None, :] >> shifts) & 0xF
    return codes.reshape(words.shape[0], words.shape[1] * 8, words.shape[2])


def _stock_codes(packed: torch.Tensor) -> torch.Tensor:
    """Stock u8 [e, K/2, N] -> codes [e, K, N] (low nibble = even K row)."""
    e, half_k, n = packed.shape
    return torch.stack((packed & 0xF, packed >> 4), dim=2).reshape(e, 2 * half_k, n)


def _stock_fp4(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (E, K // 2, N), dtype=torch.uint8, generator=g)
    scale = torch.rand(E, K // 16, 1, N, generator=g).to(torch.bfloat16) + 0.01
    return packed, scale


class TestMusePPStageWeights(CustomTestCase):
    def test_fp4_words_round_trip(self) -> None:
        packed, _ = _stock_fp4(0)
        words = fp4_bytes_to_words(packed)
        self.assertEqual(words.dtype, torch.int32)
        self.assertEqual(tuple(words.shape), (E, K // 8, N))
        torch.testing.assert_close(
            _fp4_codes_from_words(words), _stock_codes(packed).to(torch.int32)
        )
        # the little-endian u32 view of the stock bytes along K, as gmm_v2's ref bitcast
        le = packed.permute(0, 2, 1).contiguous().view(torch.int32).permute(0, 2, 1)
        torch.testing.assert_close(words, le)

    def test_fp8_words_round_trip(self) -> None:
        w = (torch.randn(E, K, N, generator=torch.Generator().manual_seed(1)) * 50).to(
            torch.float8_e4m3fn
        )
        (words,) = fp8_stock_chunks(w)
        self.assertEqual(tuple(words.shape), (E, K // 4, N))
        torch.testing.assert_close(words, fp8_bytes_to_words(w.view(torch.uint8)))
        b = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=2)
        torch.testing.assert_close(
            b.reshape(E, K, N).to(torch.uint8), w.view(torch.uint8)
        )

    def test_requant_matches_fused_rs_requant(self) -> None:
        packed, scale = _stock_fp4(2)
        words, sb = requant_stock_fp4(packed, scale[:, :, 0])
        # stock is the checkpoint [E, N, K/2] byte-transposed; fused-RS is [E, K, N/2]
        checkpoint = packed.permute(0, 2, 1).contiguous()
        fused = _transpose_packed_fp4(checkpoint)
        ref_packed, ref_sb = requant_nvfp4_blocks(fused, scale[:, :, 0], 256)
        torch.testing.assert_close(sb, ref_sb, rtol=0, atol=0)
        ref_codes = torch.stack((ref_packed & 0xF, ref_packed >> 4), dim=-1).reshape(
            E, K, N
        )
        torch.testing.assert_close(
            _fp4_codes_from_words(words), ref_codes.to(torch.int32)
        )

    def test_chunks_match_whole(self) -> None:
        packed, scale = _stock_fp4(3)
        words, scales = fp4_stock_chunks(packed, scale, chunk=1)
        self.assertEqual(len(words), E)
        ref_w, ref_s = requant_stock_fp4(packed, scale[:, :, 0])
        torch.testing.assert_close(torch.cat(words), ref_w)
        torch.testing.assert_close(torch.cat(scales), ref_s)

    def test_block256_input_only_repacks(self) -> None:
        packed, _ = _stock_fp4(4)
        scale = torch.rand(E, K // 256, 1, N, dtype=torch.float32)
        words, scales = fp4_stock_chunks(packed, scale)
        torch.testing.assert_close(torch.cat(words), fp4_bytes_to_words(packed))
        torch.testing.assert_close(torch.cat(scales), scale[:, :, 0].to(torch.bfloat16))

    def test_unexpected_fp4_group_raises(self) -> None:
        packed, _ = _stock_fp4(5)
        with self.assertRaises(NotImplementedError):
            fp4_stock_chunks(packed, torch.ones(E, K // 32, 1, N))

    def test_qkvg_column_order(self) -> None:
        h, q, kv = 16, 8, 4
        qkv = torch.arange((q + 2 * kv) * h, dtype=torch.float32).reshape(q + 2 * kv, h)
        gate = -torch.arange(q * h, dtype=torch.float32).reshape(q, h) - 1
        out = qkvg_k_major(qkv, gate, kv)
        self.assertEqual(tuple(out.shape), (h, 2 * q + 2 * kv))
        torch.testing.assert_close(out[:, :q], qkv[:q].t())
        torch.testing.assert_close(out[:, q : 2 * q], gate.t())
        torch.testing.assert_close(out[:, 2 * q : 2 * q + kv], qkv[q : q + kv].t())
        torch.testing.assert_close(out[:, 2 * q + kv :], qkv[q + kv :].t())

    def test_rope_table(self) -> None:
        cos, sin = torch.rand(5, 32), torch.rand(5, 32)
        t = rope_table(cos, sin)
        self.assertEqual(tuple(t.shape), (5, 128))
        torch.testing.assert_close(t[:, :32], cos)
        torch.testing.assert_close(t[:, 32:64], sin)
        self.assertTrue(bool((t[:, 64:] == 0).all()))

    def test_fp8_channel_scales(self) -> None:
        s = torch.rand(E, 1, 1, N, dtype=torch.float32)
        out = fp8_channel_scales(s)
        self.assertEqual((tuple(out.shape), out.dtype), ((E, 2, 1, N), torch.bfloat16))
        torch.testing.assert_close(out[:, 0], s[:, 0].to(torch.bfloat16))
        torch.testing.assert_close(out[:, 1], s[:, 0].to(torch.bfloat16))

    def test_build_stage_rejects_foreign_capture_layers(self) -> None:
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.stage import build_stage

        with self.assertRaisesRegex(ValueError, "capture layers"):
            build_stage(
                layers=(0, 1),
                kinds=("fp8", "fp4"),
                global_layers=(1,),
                capture_layers=(5,),
            )

    def test_forward_pp_stage_captures_and_relays_aux_hidden_states(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
        from sglang_tpu.models.muse_spark import (
            AUX_HIDDEN_STATES_PROXY_KEY,
            MuseSparkForConditionalGeneration,
            MuseSparkTextModel,
        )

        T, H = 8, 16
        model = MuseSparkForConditionalGeneration.__new__(
            MuseSparkForConditionalGeneration
        )
        torch.nn.Module.__init__(model)
        text = MuseSparkTextModel.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(text)
        text.config = SimpleNamespace(hidden_size=H)
        text.start_layer = 7
        text.end_layer = 15
        text._set_layers_to_capture([3, 9, 13, 30])
        text.norm = lambda x: x

        model.text_config = SimpleNamespace(hidden_size=H, rms_norm_eps=1e-6)
        model.model = text
        model.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
        model.capture_aux_hidden_states = False

        snap_9 = torch.full((T, H), 9.0, dtype=torch.bfloat16)
        snap_13 = torch.full((T, H), 13.0, dtype=torch.bfloat16)
        stage_out = torch.full((T, H), 2.0, dtype=torch.float32)
        stage = MagicMock()
        stage.handles.return_value = True
        stage.forward.return_value = (stage_out, torch.cat([snap_9, snap_13], dim=-1))
        model._pp_stage = stage

        incoming_aux = torch.zeros((T, 4 * H), dtype=torch.bfloat16)
        incoming_aux[:, :H] = 3.0
        proxy = PPProxyTensors(
            {
                "hidden_states": torch.ones((T, H), dtype=torch.float32),
                "residual": torch.zeros((T, H), dtype=torch.float32),
                AUX_HIDDEN_STATES_PROXY_KEY: incoming_aux,
            }
        )
        out = model._forward_pp_stage(
            input_ids=torch.zeros((T,), dtype=torch.int64),
            positions=torch.arange(T, dtype=torch.int64),
            forward_batch=SimpleNamespace(),
            input_embeds=None,
            pp_proxy_tensors=proxy,
        )
        stage.forward.assert_called_once()
        self.assertEqual(stage.forward.call_args.kwargs["capture_layers"], (9, 13))
        relayed = out.tensors[AUX_HIDDEN_STATES_PROXY_KEY]
        self.assertEqual(tuple(relayed.shape), (T, 4 * H))
        torch.testing.assert_close(
            relayed[:, 0:H], torch.full((T, H), 3.0, dtype=torch.bfloat16)
        )
        torch.testing.assert_close(relayed[:, H : 2 * H], snap_9)
        torch.testing.assert_close(relayed[:, 2 * H : 3 * H], snap_13)
        torch.testing.assert_close(
            relayed[:, 3 * H : 4 * H], torch.zeros((T, H), dtype=torch.bfloat16)
        )


if __name__ == "__main__":
    unittest.main()
