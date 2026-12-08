"""SGLANG_TPU_DSV41_SIM_FIXED_TOKEN_IDS (diagnostic): the fixed simulated-acceptance tokens
TpuSpecWorker commits follow a cycled list of ids; unset keeps the constant id 100."""

import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as bsw

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

IDS = tpu_envs.SGLANG_TPU_DSV41_SIM_FIXED_TOKEN_IDS
BUCKETS = (1, 2, 4, 8)
NUM_DRAFTS = 5


def _worker():
    """A TpuSpecWorker with only what the fixed simulated accept reads."""
    cls = type("_FixedSimOnly", (bsw.TpuSpecWorker,), {})
    cls.__abstractmethods__ = frozenset()  # the abstract hooks are never called
    w = object.__new__(cls)
    w.device = torch.device("cpu")
    w.num_drafts = NUM_DRAFTS
    w.num_verify_rows = NUM_DRAFTS + 1
    w._simulate_acc_len = 3.51
    w._b_bucketer = lambda: types.SimpleNamespace(buckets=BUCKETS)
    bsw.TpuSpecWorker._build_simulated_tensors(w)
    return w


def _committed(w, pbs, commit_len=NUM_DRAFTS + 1):
    # The serving entry: TpuSpecWorker._simulated_accept(padded_bs), as verify calls it.
    with mock.patch.object(bsw, "sample_simulated_acc_len", return_value=commit_len):
        correct, bonus, drafts = w._simulated_accept(pbs)
    return correct, bonus, drafts


class TestSimFixedTokenIds(CustomTestCase):
    def test_unset_is_the_constant_100_with_old_shapes_and_dtypes(self):
        with IDS.override(""):
            w = _worker()
        for pbs in BUCKETS:
            _, bonus, drafts = _committed(w, pbs)
            self.assertTrue(torch.equal(drafts, torch.full((pbs, NUM_DRAFTS), 100)))
            self.assertTrue(torch.equal(bonus, torch.full((pbs,), 100)))
            self.assertEqual((drafts.dtype, bonus.dtype), (torch.int64, torch.int64))

    def test_pattern_cycles_by_row_and_commit_position_through_the_serving_entry(self):
        ids = [0, 0, 0, 0, 0, 0, 0, 5, 5, 5]
        with (
            IDS.override(",".join(map(str, ids))),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            w = _worker()
        self.assertTrue(
            any("site=sim_fixed_token_ids used=True" in r for r in logs.output)
        )
        slots = NUM_DRAFTS + 1
        for pbs in BUCKETS:
            _, bonus, drafts = _committed(w, pbs)
            for r in range(pbs):
                want = [ids[(r * slots + c) % len(ids)] for c in range(slots)]
                self.assertEqual(drafts[r].tolist(), want[:NUM_DRAFTS])
                self.assertEqual(int(bonus[r]), want[NUM_DRAFTS])
        # The 8-row bucket covers 48 commit slots: ~70/30 id 0 / id 5, as configured.
        _, bonus, drafts = _committed(w, 8)
        flat = torch.cat([drafts.flatten(), bonus])
        self.assertEqual(int((flat == 0).sum()) + int((flat == 5).sum()), flat.numel())
        self.assertGreater(int((flat == 0).sum()), int((flat == 5).sum()))

    def test_committed_stream_follows_the_pattern_for_every_accept_length(self):
        # Finalize commits the num_correct accepted drafts, then the bonus: the stream for
        # row r must be the pattern's positions 0..commit_len-1 whatever length is drawn.
        ids = [0, 1, 2, 3, 4, 5]
        with IDS.override(",".join(map(str, ids))):
            w = _worker()
        slots = NUM_DRAFTS + 1
        for pbs in BUCKETS:
            for commit_len in range(1, slots + 1):
                correct, bonus, drafts = _committed(w, pbs, commit_len)
                for r in range(pbs):
                    n = int(correct[r])
                    self.assertEqual(n, commit_len - 1)
                    stream = drafts[r, :n].tolist() + [int(bonus[r])]
                    want = [ids[(r * slots + c) % len(ids)] for c in range(commit_len)]
                    self.assertEqual(stream, want, (pbs, commit_len, r))

    def test_values_change_but_shapes_and_dtypes_do_not(self):
        # The ids are uploaded data, never baked into a program: switching patterns must
        # not change any tensor's shape or dtype (no new compiled-program signature).
        with IDS.override(""):
            a = _worker()
        with IDS.override("0,5"):
            b = _worker()
        for pbs in BUCKETS:
            for x, y in zip(_committed(a, pbs), _committed(b, pbs)):
                self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
            self.assertFalse(torch.equal(_committed(a, pbs)[2], _committed(b, pbs)[2]))

    def test_single_id(self):
        with IDS.override("0"):
            w = _worker()
        _, bonus, drafts = _committed(w, 4)
        self.assertTrue(
            torch.equal(drafts, torch.zeros((4, NUM_DRAFTS), dtype=torch.int64))
        )
        self.assertTrue(torch.equal(bonus, torch.zeros((4,), dtype=torch.int64)))

    def test_whitespace_and_contiguity(self):
        with IDS.override(" 0 , 5 "):
            self.assertEqual(bsw.simulated_token_ids(), [0, 5])
            w = _worker()
        with IDS.override("   "):
            self.assertEqual(bsw.simulated_token_ids(), [100])
        for pbs in BUCKETS:
            _, bonus, drafts = _committed(w, pbs)
            self.assertEqual(drafts.stride(), (NUM_DRAFTS, 1))
            self.assertEqual(bonus.stride(), (1,))

    def test_rejects_non_ids(self):
        for bad in ("a", "1,-2", "1,,2", "3.5", "0,5,", "\u00b2", "\u0662"):
            with IDS.override(bad), self.assertRaises(ValueError):
                bsw.simulated_token_ids()


if __name__ == "__main__":
    unittest.main()
