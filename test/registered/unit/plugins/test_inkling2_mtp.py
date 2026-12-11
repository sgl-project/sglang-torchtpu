"""Inkling2's TPU MTP draft: the per-request f_rnn seed, the host lm_head fold and the target capture."""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestInkling2Mtp(CustomTestCase):
    def test_seed_writes_each_request_row_from_its_last_target_row(self):
        from sglang_tpu.models.inkling2_small.mtp import _mix_rmsnorm, _seed_f_rnn

        torch.manual_seed(0)
        hidden, taps = 4, 2
        f_rnn = torch.full((5, hidden), 7.0)
        fuse_alpha = torch.softmax(torch.randn(3, taps), dim=-1)
        weight = torch.rand(hidden) + 0.5
        target_hidden = torch.randn(9, taps * hidden)
        # Verify commit: 3 requests of 3 rows; the padded one has last row -1.
        seeded = _seed_f_rnn(
            f_rnn,
            fuse_alpha,
            weight,
            target_hidden,
            torch.tensor([2, 0, -1]),
            torch.tensor([3, 1, 0]),
            3,
            eps=1e-6,
        )
        targets = target_hidden.view(9, taps, hidden)
        for pool_row, row in ((3, 2), (1, 3)):
            expected = _mix_rmsnorm(
                targets[row : row + 1], fuse_alpha[-1], weight, 1e-6
            )
            torch.testing.assert_close(seeded[pool_row], expected[0])
        # Rows no request owns keep their state; row 0 is the padding row.
        torch.testing.assert_close(seeded[[2, 4]], f_rnn[[2, 4]])

    def test_host_fold_matches_the_f64_projection(self):
        from sglang_tpu.models.inkling2_small.mtp import _TpuInkling2MTPHead

        torch.manual_seed(0)
        head = _TpuInkling2MTPHead(10, 4, 8, 1e-6)
        lm_head = torch.randn(10, 8)
        head.attach_fold(lm_head, 2.0)
        # Buffers: direct_compile lifts only registered tensors as graph inputs.
        self.assertIn("_fold_weight", dict(head.named_buffers()))
        torch.testing.assert_close(
            head._fold_weight,
            (lm_head.double() @ head.hidden_out.weight.double() / 2).float(),
        )
        torch.testing.assert_close(
            head._fold_bias,
            (lm_head.double() @ head.hidden_out.bias.double() / 2).float(),
        )

    def test_draft_implements_the_seeded_dspark_interface(self):
        from sglang_tpu.experimental.models.dspark import SeededDsparkDraft
        from sglang_tpu.models.inkling2_mtp import EntryClass

        self.assertEqual(EntryClass.__name__, "Inkling2ForConditionalGenerationMTP")
        self.assertTrue(issubclass(EntryClass, SeededDsparkDraft))
        self.assertFalse(EntryClass.__abstractmethods__)

    def test_target_captures_sorted_layers_ending_at_the_final_norm(self):
        from sglang_tpu.models.inkling2_small.model import (
            Inkling2ForConditionalGeneration,
        )

        model = types.SimpleNamespace(
            llm=types.SimpleNamespace(layers=[None] * 4, layers_to_capture=[])
        )
        Inkling2ForConditionalGeneration.set_dspark_layers_to_capture(model, [1, 2, 4])
        self.assertEqual(model.llm.layers_to_capture, [1, 2, 4])
        for bad in ([], [2, 1, 4], [1, 2], [-1, 4]):
            with self.assertRaises(ValueError):
                Inkling2ForConditionalGeneration.set_dspark_layers_to_capture(
                    model, bad
                )


if __name__ == "__main__":
    unittest.main()
