"""CPU contract for the cross-rank graph check and the lifted-rank slice."""

import json
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import rank_invariance

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_INNER_BACKEND = "rank_invariance_test_eager"


def _check_worker(rank: int, root: str, mode: str, rank_constant: bool) -> None:
    os.environ["SGLANG_TPU_CHECK_RANK_INVARIANCE"] = mode
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/store", rank=rank, world_size=2
    )
    try:
        from torch._dynamo.backends.registry import register_backend

        register_backend(name=_INNER_BACKEND)(lambda gm, inputs: gm.forward)
        backend = rank_invariance.recording_backend(_INNER_BACKEND)
        offset = rank if rank_constant else 0
        torch.compile(lambda x: x * 2 + offset, backend=backend)(torch.ones(3))
        torch.compile(lambda x: x - 1, backend=backend)(torch.ones(4))
        try:
            rank_invariance.check(dist.group.WORLD)
            outcome = {"raised": False, "message": ""}
        except RuntimeError as error:
            outcome = {"raised": True, "message": str(error)}
        with open(f"{root}/rank{rank}.json", "w") as f:
            json.dump(outcome, f)
    finally:
        dist.destroy_process_group()


class TestCrossRankGraphCheck(CustomTestCase):
    def _run(self, *, mode: str, rank_constant: bool) -> list[dict]:
        with TemporaryDirectory() as root:
            mp.spawn(_check_worker, args=(root, mode, rank_constant), nprocs=2)
            outcomes = []
            for rank in range(2):
                with open(f"{root}/rank{rank}.json") as f:
                    outcomes.append(json.load(f))
            return outcomes

    def test_rank_constant_in_a_graph_fails_startup_and_names_the_lines(self):
        """A Python rank value baked into a traced graph made the ranks' XLA
        buffer layouts differ, so Pallas remote DMAs corrupted peer memory
        silently; startup must fail and show the differing graph lines."""
        outcomes = self._run(mode="error", rank_constant=True)
        self.assertTrue(all(o["raised"] for o in outcomes))
        message = outcomes[0]["message"]
        self.assertIn("- add = mul + 0", message)
        self.assertIn("+ add = mul + 1", message)

    def test_identical_graphs_pass(self):
        outcomes = self._run(mode="error", rank_constant=False)
        self.assertFalse(any(o["raised"] for o in outcomes))

    def test_warn_mode_does_not_fail_startup(self):
        outcomes = self._run(mode="warn", rank_constant=True)
        self.assertFalse(any(o["raised"] for o in outcomes))


class TestLiftedRankSlice(CustomTestCase):
    def _slice(self, tensor, *, dim, parts, rank, attn_tp_size):
        parallel = SimpleNamespace(attn_tp_size=attn_tp_size, attn_tp_rank=rank)
        with (
            mock.patch.object(torch.compiler, "is_dynamo_compiling", return_value=True),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention._rank_tensor",
                return_value=torch.tensor(rank),
            ),
        ):
            return rank_invariance.slice_chunk(tensor, dim=dim, parts=parts, rank=rank)

    def test_matches_tensor_split_for_every_rank(self):
        cases = [((3, 40), -1, 8), ((16, 5, 6), 1, 5), ((8, 4), 0, 2)]
        for shape, dim, parts in cases:
            tensor = torch.randn(shape)
            for rank in range(parts):
                with self.subTest(shape=shape, dim=dim, rank=rank):
                    got = self._slice(
                        tensor, dim=dim, parts=parts, rank=rank, attn_tp_size=parts
                    )
                    self.assertTrue(
                        torch.equal(got, tensor.tensor_split(parts, dim)[rank])
                    )

    def test_split_over_another_group_keeps_the_constant_path(self):
        got = self._slice(torch.randn(4, 8), dim=-1, parts=2, rank=1, attn_tp_size=8)
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
