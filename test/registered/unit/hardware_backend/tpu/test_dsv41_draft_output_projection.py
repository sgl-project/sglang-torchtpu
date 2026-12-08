# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the DSpark draft's grouped o-projection (wo_a per local group,
then wo_b) matches the full projection at attention TP 1, and under attention TP
(the TP8 layout) each rank's wo_b partial goes through the layer's own reduce
once, the partials summing to the full projection."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41.dspark import project_draft_output

T, HEADS, D, GROUPS, R, HID = 5, 8, 16, 4, 6, 12  # small, same structure


class _WoB:
    """RowParallelLinear stand-in: local matmul, then (unless skipped) the
    implicit attention-TP reduce, counted."""

    def __init__(self, weight, reduce):
        self.weight, self.reduce = weight, reduce

    def __call__(self, x, skip_all_reduce=False):
        y = x @ self.weight.T
        return (y if skip_all_reduce else self.reduce(y)), None


def _full():
    g = torch.Generator().manual_seed(0)
    o = torch.randn(T, HEADS, D, generator=g, dtype=torch.float64)
    wo_a = torch.randn(
        GROUPS * R, (HEADS // GROUPS) * D, generator=g, dtype=torch.float64
    )
    wo_b = torch.randn(HID, GROUPS * R, generator=g, dtype=torch.float64)
    return o, wo_a, wo_b


def _attn(rank, tp, reduce):
    """Rank's slice: heads / groups split by rank, wo_b rows (K) split by rank."""
    o, wo_a, wo_b = _full()
    h, g = HEADS // tp, GROUPS // tp
    attn = SimpleNamespace(
        n_local_heads=h,
        n_local_groups=g,
        o_lora_rank=R,
        wo_a=SimpleNamespace(weight=wo_a[rank * g * R : (rank + 1) * g * R]),
        wo_b=_WoB(wo_b[:, rank * g * R : (rank + 1) * g * R], reduce),
    )
    return attn, o[:, rank * h : (rank + 1) * h]


class TestDraftOutputProjection(CustomTestCase):
    def _want(self):
        o_full, wo_a, wo_b = _full()
        return (
            torch.einsum(
                "tgd,grd->tgr", o_full.reshape(T, GROUPS, -1), wo_a.view(GROUPS, R, -1)
            ).reshape(T, -1)
        ) @ wo_b.T

    def test_tp1_path_unchanged(self):
        calls = []
        attn, o = _attn(0, 1, lambda y: calls.append(1) or y)
        out = project_draft_output(attn, o, None)
        self.assertTrue(torch.allclose(out, self._want()))
        self.assertEqual(calls, [1])  # TP1: the layer's own reduce, as before

    def test_rank_partials_take_the_layers_reduce_once(self):
        tp = GROUPS
        calls, partials = [], []
        for rank in range(tp):
            attn, o = _attn(rank, tp, lambda y, r=rank: calls.append(r) or y)
            partials.append(project_draft_output(attn, o, None))
        self.assertEqual(calls, list(range(tp)))  # one implicit reduce per rank
        self.assertTrue(torch.allclose(sum(partials), self._want()))


if __name__ == "__main__":
    unittest.main()
