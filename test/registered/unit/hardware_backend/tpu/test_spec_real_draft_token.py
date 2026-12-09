"""SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token inputs for TpuSpecWorker's forced accept."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    accept_simulated_real_step,
    accept_simulated_real_top_k_step,
    simulated_real_draft_accept_inputs,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSimulatedRealDraftAcceptInputs(CustomTestCase):
    def test_bonus_is_target_token_at_forced_row(self):
        # bs=3, N=3 drafts -> 4 verify rows per request.
        target = torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=torch.int32
        )
        drafts = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64)
        forced = torch.tensor([2, 2, 2], dtype=torch.int64)
        num_verify = torch.tensor([3, 3, 3], dtype=torch.int32)
        num_correct, bonus = simulated_real_draft_accept_inputs(
            target, drafts, forced, num_verify
        )
        self.assertEqual(num_correct.tolist(), [2, 2, 2])
        self.assertEqual(bonus.tolist(), [12, 22, 32])
        self.assertEqual(bonus.dtype, drafts.dtype)
        self.assertEqual(num_correct.dtype, forced.dtype)

    def test_forced_length_is_clamped_to_verifiable_drafts(self):
        target = torch.arange(8, dtype=torch.int32).reshape(2, 4) + 100
        drafts = torch.zeros((2, 3), dtype=torch.int64)
        forced = torch.tensor([3, 3], dtype=torch.int64)
        # The second request can only verify one draft (e.g. at its length limit).
        num_verify = torch.tensor([3, 1], dtype=torch.int32)
        num_correct, bonus = simulated_real_draft_accept_inputs(
            target, drafts, forced, num_verify
        )
        self.assertEqual(num_correct.tolist(), [3, 1])
        self.assertEqual(bonus.tolist(), [103, 105])

    def test_zero_accept_takes_first_row(self):
        target = torch.tensor([[7, 8, 9, 10]], dtype=torch.int32)
        drafts = torch.tensor([[1, 2, 3]], dtype=torch.int64)
        num_correct, bonus = simulated_real_draft_accept_inputs(
            target,
            drafts,
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int32),
        )
        self.assertEqual(num_correct.tolist(), [0])
        self.assertEqual(bonus.tolist(), [7])

    def test_accept_steps_commit_drafts_then_target_bonus(self):
        # bs=2, N=3: request 0 accepts 2 drafts, request 1 is capped at 1 verifiable draft.
        draft = torch.tensor([[5, 6, 7], [8, 9, 4]], dtype=torch.int64)
        target = torch.tensor([[50, 51, 52, 53], [60, 61, 62, 63]], dtype=torch.int64)
        forced = torch.tensor([2, 3], dtype=torch.int64)
        caps = torch.tensor([3, 1], dtype=torch.int32)
        seq_lens = torch.tensor([100, 200], dtype=torch.int64)
        live = torch.tensor([True, True])
        vocab = 64
        logits = torch.nn.functional.one_hot(target.reshape(-1), vocab).float()
        top_ids = torch.zeros((8, TARGET_CANDIDATES), dtype=torch.int32)
        top_ids[:, 0] = target.reshape(-1).to(torch.int32)
        args = (
            draft,
            forced,
            caps,
            seq_lens,
            live,
            torch.zeros((1,), dtype=torch.int64),
        )
        for out, rng in (
            accept_simulated_real_step(logits, *args),
            accept_simulated_real_top_k_step(top_ids, *args),
        ):
            self.assertEqual(rng.tolist(), [1])
            self.assertEqual(out.num_correct_drafts.tolist(), [2, 1])
            self.assertEqual(out.bonus_tokens.tolist(), [52, 61])
            self.assertEqual(
                out.accept_tokens.tolist(), [[5, 6, 52, -1], [8, 61, -1, -1]]
            )
            self.assertEqual(out.accept_lens.tolist(), [3, 2])
            self.assertEqual(out.next_seq_lens.tolist(), [103, 202])

    def test_real_draft_token_uses_distributed_top_k_for_sampled_batches(self):
        from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker

        worker = SimpleNamespace(
            _verify_top_k_width=TARGET_CANDIDATES,
            _simulate_acc_len=3.0,
            _simulate_real_tokens=True,
        )
        sampled_bucket = SimpleNamespace(temperatures=torch.ones(2))
        draft_result = SimpleNamespace(draft_candidates=None)
        self.assertIs(
            TpuSpecWorker._verify_logits_output_mode(
                worker, sampled_bucket, draft_result
            ),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        # Fixed-token mode keeps serving's mode (FULL_VOCAB for dense sampled batches).
        worker._simulate_real_tokens = False
        self.assertIs(
            TpuSpecWorker._verify_logits_output_mode(
                worker, sampled_bucket, draft_result
            ),
            LogitsOutputMode.FULL_VOCAB,
        )


if __name__ == "__main__":
    unittest.main()
