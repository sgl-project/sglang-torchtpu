"""CPU unit tests for Kimi-K3 TP logits gather (sglang_tpu/kimi_k3/logits_gather.py)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kimi_k3.logits_gather import _OneshotLogitsGatherer


class TestOneshotLogitsGatherer(CustomTestCase):
    def test_reconstructs_vocab_dim_for_single_and_multi_row(self):
        world = 4
        n = 128
        for m in (1, 8, 16, 48):
            with self.subTest(m=m):
                shards = [
                    torch.arange(
                        r * m * n, (r + 1) * m * n, dtype=torch.bfloat16
                    ).reshape(m, n)
                    for r in range(world)
                ]
                gathered_dim0 = torch.cat(shards, dim=0)  # [world * m, n]
                expected = torch.cat(shards, dim=-1)  # [m, world * n]

                fake_oneshot = MagicMock(return_value=gathered_dim0)
                orig = MagicMock(side_effect=AssertionError("should not fall back"))
                holder = SimpleNamespace(
                    _tpu_logits_tp_rank=torch.tensor([0], dtype=torch.int32)
                )
                gatherer = _OneshotLogitsGatherer(orig, holder, world=world)
                fake_mod = SimpleNamespace(oneshot_all_gather=fake_oneshot)
                with patch.dict(sys.modules, {"sglang_tpu.oneshot_collectives": fake_mod}):
                    out = gatherer(shards[0])

                fake_oneshot.assert_called_once()
                self.assertEqual(tuple(out.shape), (m, world * n))
                self.assertTrue(torch.equal(out, expected))

    def test_falls_back_to_orig_outside_supported_shapes(self):
        world = 4
        holder = SimpleNamespace(
            _tpu_logits_tp_rank=torch.tensor([0], dtype=torch.int32)
        )
        cases = [
            ("rows_gt_48", torch.zeros((49, 128), dtype=torch.bfloat16)),
            ("rows_0", torch.zeros((0, 128), dtype=torch.bfloat16)),
            ("non_bf16", torch.zeros((8, 128), dtype=torch.float32)),
            ("unaligned_cols", torch.zeros((8, 64), dtype=torch.bfloat16)),
            ("rank_3", torch.zeros((1, 8, 128), dtype=torch.bfloat16)),
            # 48 * 5504 * 2 B = 528,384 B > 512 KiB (_MAX_SHARD_BYTES)
            ("payload_gt_512k", torch.zeros((48, 5504), dtype=torch.bfloat16)),
        ]
        for label, x in cases:
            with self.subTest(case=label):
                fake_oneshot = MagicMock(
                    side_effect=AssertionError("oneshot_all_gather should not be called")
                )
                orig = MagicMock(return_value="fallback")
                gatherer = _OneshotLogitsGatherer(orig, holder, world=world)
                fake_mod = SimpleNamespace(oneshot_all_gather=fake_oneshot)
                with patch.dict(sys.modules, {"sglang_tpu.oneshot_collectives": fake_mod}):
                    res = gatherer(x)
                self.assertEqual(res, "fallback")
                orig.assert_called_once_with(x)
                fake_oneshot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
