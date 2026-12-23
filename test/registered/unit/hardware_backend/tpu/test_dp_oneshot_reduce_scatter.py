"""CPU contract for the one-shot DP-MoE combine (sglang_tpu.dp_oneshot_reduce_scatter).

Simulates a TP group on CPU: every rank's all-to-all returns block ``rank`` of
every rank's input, as the Pallas kernel does on TPU.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import dp_oneshot_reduce_scatter as dors
from sglang_tpu import oneshot_collectives
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WORLD, ROWS, HIDDEN = 4, 3, 256


def _parallel(**overrides):
    fields = dict(
        pp_size=1, attn_tp_size=1, attn_cp_size=1, attn_dp_size=WORLD, tp_size=WORLD
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestDpOneshotReduceScatter(CustomTestCase):
    def setUp(self):
        super().setUp()
        generator = torch.Generator().manual_seed(0)
        # Rank r's partial sums for every rank's rows: [WORLD * ROWS, HIDDEN].
        self.inputs = [
            (torch.randn(WORLD * ROWS, HIDDEN, generator=generator) * 4).to(
                torch.bfloat16
            )
            for _ in range(WORLD)
        ]

    def _run(self, rank, *, max_rows=16, parallel=None, gatherv=False):
        def all_to_all(x, *, world_size):
            # Row i: rank i's block for this rank.
            return torch.stack(
                [inp.reshape(world_size, -1)[rank] for inp in self.inputs]
            )

        original = mock.Mock()
        output = torch.empty(ROWS, HIDDEN, dtype=torch.bfloat16)
        with (
            tpu_envs.SGLANG_TPU_DP_ONESHOT_REDUCE_SCATTER_MAX_ROWS.override(max_rows),
            mock.patch.object(
                dors, "get_parallel", return_value=parallel or _parallel()
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.is_dp_gatherv_active",
                return_value=gatherv,
            ),
            mock.patch.object(oneshot_collectives, "oneshot_all_to_all", all_to_all),
        ):
            dors.dp_reduce_scatter_tensor_around(original, output, self.inputs[rank])
        return output, original

    def test_each_rank_gets_the_correctly_rounded_sum_of_its_rows(self):
        """The combine sums the ranks' bf16 partials in f32 and rounds once, unlike a
        bf16 running sum (XLA's ring), which rounds at every hop."""
        for rank in range(WORLD):
            with self.subTest(rank=rank):
                output, original = self._run(rank)
                original.assert_not_called()
                block = slice(rank * ROWS, (rank + 1) * ROWS)
                want = torch.stack([inp[block].float() for inp in self.inputs]).sum(0)
                self.assertTrue(torch.equal(output, want.to(torch.bfloat16)))

    def test_ineligible_calls_keep_the_original(self):
        cases = {
            "off": dict(max_rows=0),
            "over the row cap": dict(max_rows=ROWS - 1),
            "attention TP 2": dict(parallel=_parallel(attn_tp_size=2, attn_dp_size=2)),
            "pipeline stages": dict(parallel=_parallel(pp_size=2)),
            "variable-length gatherv": dict(gatherv=True),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                _, original = self._run(0, **kwargs)
                original.assert_called_once()


if __name__ == "__main__":
    unittest.main()
