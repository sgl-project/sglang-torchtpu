"""Sampler._sync_token_ids_across_tp skips the all-reduce on a one-rank TP sync group."""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.sampler import Sampler

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_GRAMMAR_BATCH = SimpleNamespace(grammars=[object()])
_PLAIN_BATCH = SimpleNamespace(grammars=None)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sampler(group) -> Sampler:
    # Only the attribute _sync_token_ids_across_tp reads; the constructor needs a model.
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = group
    return s


def _two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{_free_port()}",
            rank=0,
            world_size=1,
        )

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    def _sync(self, batch, sync_env=False):
        ids = torch.tensor([5, 1, 7])
        with (
            mock.patch.object(sampler_module, "SYNC_TOKEN_IDS_ACROSS_TP", sync_env),
            mock.patch.object(
                torch.distributed, "all_reduce", wraps=torch.distributed.all_reduce
            ) as all_reduce,
        ):
            _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, batch)
        return ids, all_reduce

    def test_one_rank_group_skips_the_all_reduce_for_grammar_batches(self):
        ids, all_reduce = self._sync(_GRAMMAR_BATCH)
        all_reduce.assert_not_called()
        self.assertEqual(ids.tolist(), [5, 1, 7])

    def test_one_rank_group_skips_the_all_reduce_under_sync_env(self):
        ids, all_reduce = self._sync(_PLAIN_BATCH, sync_env=True)
        all_reduce.assert_not_called()
        self.assertEqual(ids.tolist(), [5, 1, 7])

    def test_plain_batches_never_sync(self):
        _, all_reduce = self._sync(_PLAIN_BATCH)
        all_reduce.assert_not_called()

    def test_two_rank_group_still_reduces_with_min(self):
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(target=_two_rank_worker, args=(rank, port, results))
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            self.assertEqual(dict(results), {0: [3, 1, 7], 1: [3, 1, 7]})


class TestTpuSamplerSyncHook(CustomTestCase):
    def test_tpu_hook_passes_non_tpu_tensors_to_original_and_broadcasts_tpu(self):
        from contextlib import contextmanager

        from sglang_tpu.hooks.spec_tp_sync import sampler_sync_undeferred

        # Non-TPU (CPU) tensors must pass through to core Sampler's original method.
        cpu_ids = torch.tensor([5, 1, 7], dtype=torch.int64)
        sampler = _sampler(None)
        passthrough = mock.Mock(return_value="core-sync")
        result = sampler_sync_undeferred(passthrough, sampler, cpu_ids, _GRAMMAR_BATCH)
        self.assertEqual(result, "core-sync")
        passthrough.assert_called_once_with(sampler, cpu_ids, _GRAMMAR_BATCH)

        # TPU tensors use undeferred broadcast via sync_tpu_token_ids_across_tp.
        modes = []

        class _FakeEagerMode:
            DEFER_NEVER = "DEFER_NEVER"

        @contextmanager
        def _set_eager_mode(mode):
            modes.append(mode)
            yield

        class _FakeTpuTensor:
            device = SimpleNamespace(type="tpu")

            def __init__(self, backing: torch.Tensor):
                self._backing = backing

            def copy_(self, other: torch.Tensor):
                return self._backing.copy_(other)

        fake_tpu = SimpleNamespace(
            EagerMode=_FakeEagerMode,
            set_eager_mode=_set_eager_mode,
        )
        backing = torch.tensor([5, 1, 7], dtype=torch.int64)
        tpu_ids = _FakeTpuTensor(backing)
        tp_group = SimpleNamespace(
            broadcast=mock.Mock(
                side_effect=lambda t, src: t.copy_(torch.tensor([9, 8, 7]))
            )
        )
        original = mock.Mock(side_effect=AssertionError("core all_reduce called"))
        with (
            mock.patch.object(torch, "tpu", fake_tpu, create=True),
            mock.patch(
                "sglang_tpu.sampler.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group, attn_tp_group=tp_group),
            ),
            mock.patch(
                "sglang_tpu.sampler.is_dp_attention_enabled", return_value=False
            ),
        ):
            sampler_sync_undeferred(original, sampler, tpu_ids, _GRAMMAR_BATCH)

        self.assertEqual(modes, ["DEFER_NEVER"])
        tp_group.broadcast.assert_called_once()
        self.assertEqual(tp_group.broadcast.call_args.kwargs, {"src": 0})
        self.assertEqual(backing.tolist(), [9, 8, 7])
        original.assert_not_called()

        # Under DP attention without SYNC_TOKEN_IDS_ACROSS_TP, grammar-only
        # sync is skipped so asymmetric DP groups cannot hang.
        tp_group.broadcast.reset_mock()
        with (
            mock.patch.object(torch, "tpu", fake_tpu, create=True),
            mock.patch("sglang_tpu.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False),
            mock.patch(
                "sglang_tpu.sampler.get_parallel",
                return_value=SimpleNamespace(tp_group=tp_group, attn_tp_group=tp_group),
            ),
            mock.patch("sglang_tpu.sampler.is_dp_attention_enabled", return_value=True),
        ):
            sampler_sync_undeferred(original, sampler, tpu_ids, _GRAMMAR_BATCH)
        tp_group.broadcast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
