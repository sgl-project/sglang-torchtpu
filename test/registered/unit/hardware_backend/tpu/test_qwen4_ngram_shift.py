"""The TPU N-gram shift equals Qwen4-Exp's cummax form and runs no scan.

EOS-heavy random rows, every shift the model uses. Pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest import mock

import torch

from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.qwen4_ngram_shift import shift_right_ignore_eos

EOS = 7


def _embedding() -> Qwen4ExpNGramEmbedding:
    embedding = Qwen4ExpNGramEmbedding.__new__(Qwen4ExpNGramEmbedding)
    embedding.eos_token_id = EOS
    return embedding


class TestQwen4NGramShift(CustomTestCase):
    def setUp(self):
        self.embedding = _embedding()
        self.reference = Qwen4ExpNGramEmbedding._shift_right_ignore_eos

    def _assert_equal(self, rows: torch.Tensor, n: int):
        expected = self.reference(self.embedding, rows, n)
        actual = shift_right_ignore_eos(self.embedding, rows, n)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected), (rows, n))

    def test_random_rows(self):
        generator = torch.Generator().manual_seed(0)
        for _ in range(300):
            batch = int(torch.randint(1, 5, (1,), generator=generator))
            seq = int(torch.randint(1, 40, (1,), generator=generator))
            rows = torch.randint(0, 9, (batch, seq), generator=generator)
            for n in (0, 1, 2, 3):
                self._assert_equal(rows, n)

    def test_model_window_shape(self):
        """compute_ngram_ids shifts [tokens, ngram_size] int64 windows."""
        generator = torch.Generator().manual_seed(1)
        rows = torch.randint(0, 12, (2048, 3), generator=generator)
        rows[::5, 1] = EOS
        for n in (1, 2):
            self._assert_equal(rows, n)

    def test_all_eos_and_no_eos(self):
        for rows in (torch.full((2, 6), EOS), torch.arange(12).view(2, 6) + 10):
            for n in (1, 2, 3):
                self._assert_equal(rows, n)

    def test_runs_no_scan(self):
        rows = torch.randint(0, 9, (4, 16))
        with (
            mock.patch("torch.cummax", side_effect=AssertionError("cummax")),
            mock.patch("torch.cumsum", side_effect=AssertionError("cumsum")),
        ):
            shift_right_ignore_eos(self.embedding, rows, 2)


if __name__ == "__main__":
    unittest.main()
