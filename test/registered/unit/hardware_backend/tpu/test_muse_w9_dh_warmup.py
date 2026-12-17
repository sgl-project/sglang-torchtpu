# SPDX-License-Identifier: Apache-2.0
"""Unit tests for direct-handoff relay warmup & shrink/reorder overlay turnover."""

from __future__ import annotations

from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.compilation.host_padding_warmup import warmup_host_relay
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.host_padding_relay import HostPaddingFutureMap


@contextmanager
def _temp_env(**kwargs: str):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TestDirectHandoffWarmupAndShrink(unittest.TestCase):
    def test_warmup_host_relay_forces_index_copy_under_direct_handoff(self):
        bucketer = Bucketer("batch", [1, 2, 4, 8])
        runner = SimpleNamespace(
            device="cpu",
            spec_algorithm=SpeculativeAlgorithm.NONE,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((17, 1), dtype=torch.int32),
                _tpu_relay_bucketer=bucketer,
            ),
        )
        seen_dh_in_stash: list[bool] = []
        seen_dh_in_gather: list[bool] = []
        seen_widths: set[tuple[int, torch.dtype]] = set()
        seen_index_copy_widths: set[tuple[int, torch.dtype]] = set()
        index_copy_calls = 0
        orig_stash = HostPaddingFutureMap.stash
        orig_gather = HostPaddingFutureMap.gather
        orig_index_copy = torch.Tensor.index_copy_

        def spy_stash(self_fm, indices, payload):
            seen_dh_in_stash.append(self_fm._direct_handoff_enabled)
            seen_widths.add((len(payload.bonus_tokens), payload.bonus_tokens.dtype))
            return orig_stash(self_fm, indices, payload)

        def spy_gather(self_fm, indices):
            seen_dh_in_gather.append(self_fm._direct_handoff_enabled)
            self.assertIsNone(self_fm._direct_handoff)
            return orig_gather(self_fm, indices)

        def spy_index_copy(self_t, dim, index, source):
            nonlocal index_copy_calls
            index_copy_calls += 1
            seen_index_copy_widths.add((len(source), source.dtype))
            return orig_index_copy(self_t, dim, index, source)

        with (
            _temp_env(SGLANG_TPU_SPEC_DIRECT_HANDOFF="1"),
            patch.object(tpu_envs.SGLANG_TPU_SPEC_DIRECT_HANDOFF, "get", return_value=True),
            patch.object(overlap_utils, "_DEBUG_ASSERT", False),
            patch.object(HostPaddingFutureMap, "stash", spy_stash),
            patch.object(HostPaddingFutureMap, "gather", spy_gather),
            patch.object(torch.Tensor, "index_copy_", spy_index_copy),
        ):
            warmup_host_relay(runner, bucketer, max_live=4, extend_cap=6)

        self.assertTrue(seen_dh_in_stash)
        self.assertTrue(seen_dh_in_gather)
        self.assertTrue(all(flag is False for flag in seen_dh_in_stash))
        self.assertTrue(all(flag is False for flag in seen_dh_in_gather))
        self.assertEqual(index_copy_calls, 12)
        for rows in (1, 2, 3, 4, 6, 8):
            for dtype in (torch.int64, torch.int32):
                self.assertIn((rows, dtype), seen_widths)
                self.assertIn((bucketer.next_bucket(rows), torch.int64), seen_index_copy_widths)

    def test_shrink_and_reorder_turnover_uses_single_overlay_op(self):
        rpool = ReqToTokenPool(size=16, max_context_len=64, device="cpu", enable_memory_saver=False)
        rpool._tpu_relay_bucketer = Bucketer("relay", [4, 8])
        with (
            _temp_env(SGLANG_TPU_SPEC_DIRECT_HANDOFF="1"),
            patch.object(tpu_envs.SGLANG_TPU_SPEC_DIRECT_HANDOFF, "get", return_value=True),
            patch.object(overlap_utils, "_DEBUG_ASSERT", False),
        ):
            fm = HostPaddingFutureMap(
                torch.device("cpu"),
                SpeculativeAlgorithm.NONE,
                rpool,
                needs_cpu_seq_lens=False,
            )
            idx_copies = []
            orig_copy = fm.output_tokens_buf.index_copy_

            def spy_copy(dim, idx, val):
                idx_copies.append((idx.clone(), val.clone()))
                return orig_copy(dim, idx, val)

            fm.output_tokens_buf.index_copy_ = spy_copy

            # Running batch at width=4 (3 live reqs) shrinks to 2 reordered reqs with NO _cpu_pending.
            fm.stash_bonus_tokens(torch.tensor([2, 5, 7]), torch.tensor([101, 202, 303, 0]))
            out_shrunk = fm.gather(torch.tensor([7, 2]))
            self.assertEqual(len(idx_copies), 0)
            self.assertEqual(out_shrunk.tolist(), [303, 101, 0, 0])

            # Same-order shrink (request 5 finished at end) also stays 1 fused overlay op.
            fm.stash_bonus_tokens(torch.tensor([7, 2]), torch.tensor([404, 505, 0, 0]))
            out_tail_drop = fm.gather(torch.tensor([7]))
            self.assertEqual(len(idx_copies), 0)
            self.assertEqual(out_tail_drop.tolist(), [404, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
