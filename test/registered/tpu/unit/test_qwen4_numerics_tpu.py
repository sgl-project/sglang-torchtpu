"""Qwen4 n-gram ids and FP4 K/V round trip on TPU equal their CPU results.

Both feed the model silently: a wrong n-gram id gathers another embedding row,
a different FP4 rounding shifts every cached K/V. Needs a TPU device.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.test.test_utils import CustomTestCase

# Released Qwen4-35B-A3B config.json values.
_VOCAB = 248320
_EOS = 248044
_NGRAM_SIZE = 3
_HEADS_PER_NGRAM = 8
_NGRAM_VOCAB_BASE = 10_000_000
_HEAD_DIM = 256


def _no_tpu() -> bool:
    return importlib.util.find_spec("torch_tpu") is None


def _ngram_hasher(*, ple_layer_index: int, device: str):
    from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding

    # Only the hash state; the embedding table needs a TP group.
    hasher = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
    nn.Module.__init__(hasher)
    hasher.config = SimpleNamespace()  # no "seed", as in the released config
    hasher.ngram_size = _NGRAM_SIZE
    hasher.heads_per_ngram = _HEADS_PER_NGRAM
    hasher.ngram_heads = (_NGRAM_SIZE - 1) * _HEADS_PER_NGRAM
    hasher.ple_layer_index = ple_layer_index
    hasher.unigram_vocab_size = _VOCAB
    hasher.ngram_vocab_size_base = _NGRAM_VOCAB_BASE
    hasher.eos_token_id = _EOS
    hasher.enable_ple_fusion = False
    sizes, offsets, _ = hasher._build_head_vocab_and_offsets()
    hasher.layer_multipliers = hasher._build_layer_multipliers(_NGRAM_SIZE).to(device)
    hasher.ngram_heads_vocab_sizes = torch.tensor(sizes, device=device)
    hasher.ngram_heads_offsets = torch.tensor(offsets, device=device)
    return hasher


def _ngram_contexts(rows: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    contexts = torch.randint(0, _VOCAB, (rows, _NGRAM_SIZE), generator=generator)
    contexts[: rows // 8] = _VOCAB - 1  # largest products
    contexts[rows // 8 : rows // 4, 0] = _EOS  # segment boundaries
    return contexts


def _kv_rows(tokens: int) -> torch.Tensor:
    """bf16 K/V rows whose 16-wide blocks span the E4M3 scale clamps."""
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(tokens, 2 * _HEAD_DIM, generator=generator)
    exponents = torch.randint(
        -12, 6, (tokens, 2 * _HEAD_DIM // 16, 1), generator=generator
    )
    values = (values.unflatten(-1, (-1, 16)) * 10.0**exponents).flatten(-2)
    values[0] = 0
    return values.to(torch.bfloat16)


def _tie_rows() -> torch.Tensor:
    """Blocks holding every E2M1 midpoint times their E4M3 scale exactly."""
    scales = torch.tensor([2.0**-9, 0.0390625, 0.875, 1.25, 3.25, 13.0, 104.0, 448.0])
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    pattern = torch.cat([torch.tensor([6.0]), midpoints, -midpoints, torch.zeros(1)])
    blocks = (scales[:, None] * pattern).repeat(2 * _HEAD_DIM // 128, 1)
    return blocks.reshape(1, 2 * _HEAD_DIM).to(torch.bfloat16)


@unittest.skipIf(_no_tpu(), "Requires torch_tpu / a TPU device")
class TestQwen4NumericsTpu(CustomTestCase):
    def test_ngram_ids_match_cpu(self):
        """int64 multiply-XOR then remainder by ~1e7 primes; a 32-bit step
        on device would change the ids."""
        contexts = _ngram_contexts(4096)
        no_window_cache = SimpleNamespace(ple_window_cache=None)
        with patch(
            "sglang.srt.models.qwen4_exp.get_req_to_token_pool",
            return_value=no_window_cache,
        ):
            for ple_layer_index in (0, 1):
                with self.subTest(ple_layer_index=ple_layer_index):
                    cpu = _ngram_hasher(ple_layer_index=ple_layer_index, device="cpu")
                    tpu = _ngram_hasher(ple_layer_index=ple_layer_index, device="tpu")
                    expected = cpu._hash_contexts(contexts)
                    actual = tpu._hash_contexts(contexts.to("tpu")).cpu()
                    self.assertTrue(torch.equal(actual, expected))

    def test_fp4_kv_round_trip_matches_cpu(self):
        """E2M1 values with E4M3 block scales, bit for bit, through the
        model's dispatch with the TPU hook installed; ties go to even."""
        from sglang.srt.models import qwen4_exp
        from sglang_tpu.hooks.fp4_kv_exact import fake_quant_compressed_kv

        rows = torch.cat([_kv_rows(512), _tie_rows()])
        expected = qwen4_exp._kv_fp4_round_trip(rows, _HEAD_DIM)
        with patch.object(
            qwen4_exp, "fake_quant_compressed_kv", fake_quant_compressed_kv
        ):
            actual = qwen4_exp._kv_fp4_round_trip(rows.to("tpu"), _HEAD_DIM).cpu()
        self.assertTrue(
            torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        )


if __name__ == "__main__":
    unittest.main()
