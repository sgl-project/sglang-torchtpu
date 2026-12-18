# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION (CPU): off (default) keeps the top-1
verify to simulated real-draft-token acceptance, with every width-1 verify
reading the top-1 and no attention-DP vote; on takes it for eligible greedy
batches in real serving as well."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace

from sglang.srt.environ import envs as core_envs
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.models.deepseek_v41 import decoder_replay_sync
from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _envs(stack, *, production, acc_len, mode="real-draft-token"):
    for env, value in (
        (tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8, True),
        (tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1, True),
        (tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION, production),
        (tpu_envs.SGLANG_TPU_DSV41_WRITER_IN_TAIL, False),
        (core_envs.SGLANG_SIMULATE_ACC_LEN, acc_len),
        (core_envs.SGLANG_SIMULATE_ACC_TOKEN_MODE, mode),
    ):
        stack.enter_context(env.override(value))


class _Worker:
    """The two TpuSpecWorker methods under test, on plain attributes."""

    _verify_logits_output_mode = TpuSpecWorker._verify_logits_output_mode
    _verify_reads_top_k = TpuSpecWorker._verify_reads_top_k


def _worker(*, production, dp_attention=False):
    worker = _Worker()
    worker._verify_top_k_width = 1
    worker._top1_production = production
    worker._dp_attention = dp_attention
    worker._dp_step_sampled = False
    return worker


def _sampled_batch():
    return SimpleNamespace(
        sampling_info=SimpleNamespace(is_all_greedy=False),
        return_logprob=False,
        has_grammar=False,
        is_tpu_sampled_in_batch=True,
    )


class TestVerifyTop1Production(unittest.TestCase):
    def test_default_is_off(self):
        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION.get())

    def test_off_wants_top1_only_under_simulated_real_draft_tokens(self):
        cases = {
            (0.0, "real-draft-token"): False,
            (3.5, "real-draft-token"): True,
            (3.5, "match-expected"): False,
        }
        for (acc_len, mode), want in cases.items():
            with self.subTest(acc_len=acc_len, mode=mode), ExitStack() as stack:
                _envs(stack, production=False, acc_len=acc_len, mode=mode)
                self.assertEqual(vph.verify_top1_wanted(), want)

    def test_on_wants_top1_in_real_serving(self):
        with ExitStack() as stack:
            _envs(stack, production=True, acc_len=0.0)
            self.assertTrue(vph.verify_top1_wanted())

    def test_off_adds_no_dp_vote_column(self):
        with ExitStack() as stack:
            _envs(stack, production=False, acc_len=3.5)
            self.assertIsNone(decoder_replay_sync._local_sampled(_sampled_batch()))
        with ExitStack() as stack:
            _envs(stack, production=True, acc_len=3.5)
            self.assertEqual(decoder_replay_sync._local_sampled(_sampled_batch()), 1)

    def test_off_reads_top1_for_every_width1_verify(self):
        """Off: a sampled batch under attention DP still takes the top-1 (the
        simulated accept reads only it); on: it keeps the full logits."""
        bucket = SimpleNamespace(temperatures=[1.0], top_ks=None)
        draft = SimpleNamespace(draft_candidates=None)
        off = _worker(production=False, dp_attention=True)
        self.assertIs(
            off._verify_logits_output_mode(bucket, draft, _sampled_batch()),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        self.assertTrue(off._verify_reads_top_k(greedy=False, candidates=False))
        on = _worker(production=True, dp_attention=True)
        self.assertIs(
            on._verify_logits_output_mode(bucket, draft, _sampled_batch()),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertFalse(on._verify_reads_top_k(greedy=False, candidates=False))


if __name__ == "__main__":
    unittest.main()
