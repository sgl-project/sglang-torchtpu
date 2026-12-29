# SPDX-License-Identifier: Apache-2.0
"""A chain spec step without drafts (one verify row per request) must compile
through the server's direct tracer at every batch bucket that runs it, warmups
included, and accept like a plain decode step: the bonus is the target argmax
for greedy rows and a draw from the filtered target for sampled rows; padded
rows commit nothing.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.experimental.speculative.adaptive_width import AdaptiveVerifyWidth
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    select_verify_rows,
)
from sglang_tpu.experimental.speculative.spec_types import BucketState, SpecState

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

DEV = torch.device("tpu")
PBS, LIVE, VOCAB = 8, 5, 4096
# MTP 5/1/6 up to 4 requests, no drafts from bucket 8 (GLM_LOOP_MTP_MAX_BS=4).
BUCKETS = (4, 8, 16)


class _Worker(TpuChainSpecWorker):
    verify_window_rows = 6


def _worker(*, top_k_verify: bool) -> TpuChainSpecWorker:
    """A chain worker carrying only what the decode-step accept and its warmups read."""
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump({"1": {"candidate_steps": [5]}, "5": {"candidate_steps": [0]}}, f)
    worker = object.__new__(_Worker)
    worker.device = DEV
    worker.num_drafts = 5
    worker.num_verify_rows = 6
    worker._adaptive_width = AdaptiveVerifyWidth(
        buckets=BUCKETS, num_drafts=5, cfg_path=path
    )
    bucketer = Bucketer("bs", list(BUCKETS))
    worker._b_bucketer = lambda: bucketer
    worker._dp_attention = False
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            max_running_requests=max(BUCKETS),
            model_config=SimpleNamespace(vocab_size=VOCAB),
        )
    )
    worker._verify_top_k_width = TARGET_CANDIDATES if top_k_verify else None
    worker._sampled_drafts = False
    worker._simulate_acc_len = 0
    worker._accept_threshold_single = 1.0
    worker._accept_threshold_acc = 1.0
    worker._rng_step = torch.zeros((1,), dtype=torch.int64).to(DEV)
    return worker


class TestChainSpecNoDraftAccept(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # The server's route: compiled ops lower through the direct tracer.
        cls.enterClassContext(
            get_context().override_server_args(tpu_compile_tracer="direct")
        )
        cls.enterClassContext(envs.SGLANG_ENABLE_TORCH_COMPILE.override(True))
        cls.enterClassContext(envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False))
        gen = torch.Generator().manual_seed(0)
        cls.logits = torch.randn((PBS, VOCAB), generator=gen) * 4
        cls.seq_lens = torch.tensor([7, 30, 2, 5, 9, 0, 0, 0])
        cls.live = torch.arange(PBS) < LIVE

    def test_warmups_compile_every_bucket_without_drafts(self):
        """The boot's warmups: bs 5 and 9 pad to buckets 8 and 16, which verify one row."""
        for top_k_verify in (False, True):
            with self.subTest(top_k_verify=top_k_verify):
                worker = _worker(top_k_verify=top_k_verify)
                self.assertEqual(
                    worker.verify_cases([4, 8, 16]), [(6, 4), (1, 8), (1, 16)]
                )
                TpuSpecWorker._warmup_logical_bs_ops(worker, batch_sizes=[3, 5, 9])
                TpuSpecWorker._warmup_no_draft_accept(worker)
                TpuSpecWorker._warmup_target_only_accept(worker)
                for pbs in (8, 16):
                    accept = TpuSpecWorker._warmup_accept(worker, pbs, 1)
                    self.assertEqual(tuple(accept.accept_tokens.shape), (pbs, 1))
                    self.assertEqual(accept.next_seq_lens.cpu().tolist(), [1] * pbs)

    def _step(self, worker, logits_output, **sampling):
        state = SpecState(
            bonus_tokens=torch.zeros((PBS,), dtype=torch.int64).to(DEV),
            seq_lens=self.seq_lens.to(DEV),
            req_pool_indices=torch.zeros((PBS,), dtype=torch.int64).to(DEV),
        )
        bucket = BucketState(
            key=state.req_pool_indices,
            state=state,
            live_mask=self.live.to(DEV),
            temperatures=sampling.get("temperatures"),
            top_ks=sampling.get("top_ks"),
            top_ps=sampling.get("top_ps"),
            min_ps=sampling.get("min_ps"),
        )
        width = worker.step_verify_width(PBS)
        self.assertEqual(width, 1)
        rows = select_verify_rows(
            torch.zeros((PBS, 12), dtype=torch.int64).to(DEV),
            state.seq_lens,
            state.seq_lens,
            width,
        )
        draft_result = TpuChainSpecWorker.draft(worker, None, bucket, rows, None)
        self.assertIsNone(draft_result.draft_tokens)
        self.assertIs(draft_result.verify_tokens, state.bonus_tokens)
        return TpuSpecWorker._accept(worker, bucket, draft_result, logits_output)

    def _assert_greedy(self, accept):
        argmax = self.logits.argmax(dim=-1)
        self.assertEqual(accept.bonus_tokens.cpu().tolist(), argmax.tolist())
        self.assertEqual(accept.accept_tokens.cpu().view(-1).tolist(), argmax.tolist())
        self.assertEqual(
            accept.accept_lens.cpu().tolist(), [1] * LIVE + [0] * (PBS - LIVE)
        )
        self.assertEqual(
            accept.next_seq_lens.cpu().tolist(),
            (self.seq_lens + self.live.long()).tolist(),
        )
        self.assertEqual(accept.num_correct_drafts.cpu().tolist(), [0] * PBS)
        self.assertEqual(
            accept.last_steps.cpu().tolist(), [0] * LIVE + [-1] * (PBS - LIVE)
        )

    def test_greedy_takes_the_target_argmax(self):
        worker = _worker(top_k_verify=False)
        accept = self._step(
            worker, LogitsProcessorOutput(next_token_logits=self.logits.to(DEV))
        )
        self._assert_greedy(accept)

    def test_greedy_top_k_verify_takes_the_top_id(self):
        worker = _worker(top_k_verify=True)
        top = self.logits.topk(TARGET_CANDIDATES, dim=-1)
        accept = self._step(
            worker,
            LogitsProcessorOutput(
                next_token_logits=None,
                next_token_global_top_k_logits=top.values.to(DEV),
                next_token_global_top_k_token_ids=top.indices.to(torch.int32).to(DEV),
            ),
        )
        self._assert_greedy(accept)

    def test_sampled_rows_draw_inside_the_filtered_target(self):
        worker = _worker(top_k_verify=False)
        # Rows alternate greedy (top_k 1) and top_k 3 at temperature 1.
        top_ks = torch.tensor([1, 3] * (PBS // 2), dtype=torch.int32)
        top3 = self.logits.topk(3, dim=-1).indices
        sampling = dict(
            temperatures=torch.ones(PBS).to(DEV),
            top_ks=top_ks.to(DEV),
            top_ps=torch.ones(PBS).to(DEV),
            min_ps=torch.zeros(PBS).to(DEV),
        )
        drawn = set()
        for _ in range(16):
            accept = self._step(
                worker,
                LogitsProcessorOutput(next_token_logits=self.logits.to(DEV)),
                **sampling,
            )
            bonus = accept.bonus_tokens.cpu()
            for row in range(PBS):
                if top_ks[row] == 1:
                    self.assertEqual(bonus[row].item(), top3[row, 0].item())
                else:
                    self.assertIn(bonus[row].item(), top3[row].tolist())
                    drawn.add((row, bonus[row].item()))
            self.assertEqual(accept.num_correct_drafts.cpu().tolist(), [0] * PBS)
        self.assertEqual(worker._rng_step.cpu().item(), 16)
        # The draws move with the step counter instead of repeating one token.
        self.assertGreater(len(drawn), PBS // 2)


if __name__ == "__main__":
    unittest.main()
