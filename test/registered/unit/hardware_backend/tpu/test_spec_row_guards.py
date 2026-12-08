"""SGLANG_TPU_SPEC_ROW_GUARDS: verify-row selection for a device-resident chain.
Rows inside their candidate window select the same slots as today; with the flag a
row past window - block or before the window start writes nothing (cache_loc 0)
instead of being clamped onto an earlier slot, and a wider window than today's
2 x block is addressed in full. select_verify_rows zeroes the cache_locs of rows a
live_mask marks dead, keeping positions (the fixed per-slot stride)."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dflash_utils_tpu import select_dflash_verify_cache_locs_tpu
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.spec_ops import select_verify_rows

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

FLAG = tpu_envs.SGLANG_TPU_SPEC_ROW_GUARDS


def _window(bs, width, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 10_000, (bs, width), generator=g)


def _reference(candidates, seq_lens, committed, block):
    """Today's selector, written out: offset clamped to half the window."""
    off = (seq_lens - committed).clamp(0, candidates.shape[1] // 2)
    return torch.stack(
        [candidates[i, off[i] : off[i] + block] for i in range(candidates.shape[0])]
    )


class RowGuardsTest(CustomTestCase):
    def test_in_window_rows_match_today(self):
        # Today's invariant: window 2 x cap, offset in [0, cap], block <= cap.
        for seed in range(20):
            cap, block, bs = 6, 6 - seed % 3, 5
            cand = _window(bs, 2 * cap, seed)
            committed = torch.randint(0, 1000, (bs,))
            seq = committed + torch.randint(0, cap + 1, (bs,))
            want = _reference(cand, seq, committed, block)
            for on in (False, True):
                with FLAG.override(on):
                    got = select_dflash_verify_cache_locs_tpu(
                        cand, seq, committed, block
                    )
                self.assertTrue(torch.equal(got, want), (seed, on))

    def test_out_of_window_rows_write_nothing_with_the_flag(self):
        block, width = 6, 36  # a segment window wider than 2 x block
        cand = _window(4, width, 7)
        committed = torch.tensor([100, 100, 100, 100])
        # offsets: deep inside (> width // 2, today's clamp would bite), at the
        # last valid start, one past it, negative.
        seq = committed + torch.tensor([25, width - block, width - block + 1, -3])
        with FLAG.override(True):
            got = select_dflash_verify_cache_locs_tpu(cand, seq, committed, block)
        self.assertTrue(torch.equal(got[0], cand[0, 25 : 25 + block]))
        self.assertTrue(torch.equal(got[1], cand[1, width - block :]))
        self.assertTrue((got[2] == 0).all())
        self.assertTrue((got[3] == 0).all())
        # Without the flag, the deep row is clamped onto earlier slots (the bug the
        # guard prevents in a multi-cycle window).
        with FLAG.override(False):
            old = select_dflash_verify_cache_locs_tpu(cand, seq, committed, block)
        self.assertFalse(torch.equal(old[0], cand[0, 25 : 25 + block]))

    def test_host_mirror_matches_the_device_selector(self):
        from sglang_tpu.experimental.speculative.host_verify_rows import (
            host_verify_rows,
        )

        block, width = 6, 36
        cand = _window(4, width, 9)
        committed = torch.tensor([100, 100, 100, 100])
        seq = committed + torch.tensor([3, 25, width - block + 1, -1])
        for on in (False, True):
            with FLAG.override(on):
                dev = select_dflash_verify_cache_locs_tpu(cand, seq, committed, block)
                host = host_verify_rows(
                    seq_lens=seq,
                    candidates_cpu=cand,
                    committed_lens_cpu=committed,
                    req_pool_indices_cpu=torch.arange(1, 5),
                    num_rows=block,
                )
            self.assertTrue(torch.equal(host.out_cache_loc, dev.reshape(-1)), on)

    def test_live_mask_zeroes_dead_rows_and_keeps_positions(self):
        cand = _window(3, 12, 3)
        committed = torch.tensor([10, 20, 30])
        seq = committed + torch.tensor([2, 3, 4])
        base = select_verify_rows(cand, committed, seq, 6)
        live = torch.tensor([True, False, True])
        with FLAG.override(False):
            ignored = select_verify_rows(cand, committed, seq, 6, live_mask=live)
        self.assertTrue(torch.equal(ignored.cache_locs, base.cache_locs))
        with FLAG.override(True):
            masked = select_verify_rows(cand, committed, seq, 6, live_mask=live)
        self.assertTrue(torch.equal(masked.positions, base.positions))
        self.assertTrue(torch.equal(masked.cache_locs[0], base.cache_locs[0]))
        self.assertTrue(torch.equal(masked.cache_locs[2], base.cache_locs[2]))
        self.assertTrue((masked.cache_locs[1] == 0).all())
        self.assertTrue(
            torch.equal(masked.flat_cache_locs, masked.cache_locs.reshape(-1))
        )

    def test_host_mirror_never_calls_the_compiled_selector(self):
        """host_verify_rows runs on host tensors: calling the @compiled_op there
        would compile a CPU specialization at serving time on TPU. It must use the
        uncompiled math. The patch targets the module attribute the old call path
        resolved at call time (the old code fails this test)."""
        from sglang_tpu import dflash_utils_tpu
        from sglang_tpu.experimental.speculative import host_verify_rows as hvr

        seq = torch.tensor([10, 20, 0, 0], dtype=torch.int64)
        cand = torch.arange(2 * 12).reshape(2, 12) + 100
        committed = torch.tensor([9, 18], dtype=torch.int64)
        with mock.patch.object(
            dflash_utils_tpu,
            "select_dflash_verify_cache_locs_tpu",
            side_effect=AssertionError("compiled selector called on host tensors"),
        ) as compiled:
            rows = hvr.host_verify_rows(
                seq_lens=seq,
                candidates_cpu=cand,
                committed_lens_cpu=committed,
                req_pool_indices_cpu=torch.tensor([3, 4]),
                num_rows=6,
            )
        compiled.assert_not_called()
        # Fixed expectation: offsets seq - committed = 1 and 2 into each row's
        # candidates; zero-padded rows select zeros.
        want = torch.tensor(
            [
                [101, 102, 103, 104, 105, 106],
                [114, 115, 116, 117, 118, 119],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
        )
        self.assertTrue(torch.equal(rows.out_cache_loc, want.reshape(-1)))
        self.assertTrue(
            torch.equal(rows.positions, (seq[:, None] + torch.arange(6)).reshape(-1))
        )


if __name__ == "__main__":
    unittest.main()
