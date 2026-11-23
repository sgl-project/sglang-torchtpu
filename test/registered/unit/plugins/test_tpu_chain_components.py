# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for shared chain acceptance and verify request features."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.experimental.speculative import base_spec_worker
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier, SpecOps
from sglang_tpu.experimental.speculative.request_features import (
    REQUEST_CAPABILITIES,
    VerifyRequestFeatures,
)
from sglang_tpu.experimental.speculative.spec_types import (
    BucketState,
    DraftResult,
    SpecState,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _worker() -> TpuBlockSpecWorker:
    worker = object.__new__(TpuBlockSpecWorker)
    worker.num_verify_rows = 3
    worker._accept_threshold_single = worker._accept_threshold_acc = 1.0
    worker._block_verification = False
    worker._simulate_acc_len = 0
    worker._verify_top_k_width = None
    worker._verify_argmax_only = False
    worker._rank_check_interval = 0
    worker._rng_step = torch.zeros((1,), dtype=torch.int64)
    worker.make_verify_input = Mock()
    return worker


def _greedy_step():
    state = SpecState(torch.tensor([0, 0]), torch.tensor([10, 0]), torch.tensor([2, 0]))
    bucket = BucketState(
        torch.tensor([2]), state, torch.tensor([True, False]), None, None
    )
    draft = DraftResult(
        torch.tensor([[1, 2], [3, 2]]), None, torch.tensor([2, 2], dtype=torch.int32)
    )
    return bucket, draft


class TestChainComponents(CustomTestCase):
    def test_greedy_verify_commits_live_rows_and_preserves_bucket_rows(self):
        worker = _worker()
        winners = torch.tensor([[1, 2, 3], [3, 2, 1]])
        logits = torch.nn.functional.one_hot(winners, 5).float().reshape(6, 5)
        worker._forward_target_verify = Mock(
            return_value=LogitsProcessorOutput(next_token_logits=logits)
        )
        bucket, draft = _greedy_step()
        rng_step = worker._rng_step
        out, accept = worker.verify(None, bucket, None, draft, None)
        self.assertIs(out.next_token_logits, logits)
        self.assertEqual(accept.accept_tokens.tolist(), [[1, 2, 3], [3, 2, 1]])
        self.assertEqual(accept.accept_lens.tolist(), [3, 0])
        self.assertEqual(accept.next_seq_lens.tolist(), [13, 0])
        # Greedy acceptance draws no randoms, so the rank-shared counter stays.
        self.assertIs(worker._rng_step, rng_step)

    def test_verify_runs_the_ops_its_verifier_bundles(self):
        worker = _worker()
        logits = torch.zeros((6, 5))
        worker._forward_target_verify = Mock(
            return_value=LogitsProcessorOutput(next_token_logits=logits)
        )
        accepted = object()
        greedy = Mock(return_value=accepted)
        worker.verifier = ChainVerifier(ops=SpecOps(accept_greedy_step=greedy))
        bucket, draft = _greedy_step()
        _, accept = worker.verify(None, bucket, None, draft, None)
        self.assertIs(accept, accepted)
        greedy.assert_called_once()
        self.assertIs(greedy.call_args.args[0], logits)

    def test_sampled_verify_advances_the_rank_shared_counter(self):
        """Every rank draws hash_uniforms from rng_step; a sampled step that left
        it in place would reuse the same randoms on every later step."""
        worker = _worker()
        vocab = 5
        worker._forward_target_verify = Mock(
            return_value=LogitsProcessorOutput(
                next_token_logits=torch.zeros((3, vocab))
            )
        )
        state = SpecState(torch.tensor([0]), torch.tensor([4]), torch.tensor([1]))
        bucket = BucketState(
            torch.tensor([1]),
            state,
            torch.tensor([True]),
            torch.ones((1,)),
            torch.full((1,), vocab, dtype=torch.int32),
        )
        draft = DraftResult(
            torch.tensor([[1, 2]]),
            torch.zeros((1, 2, vocab)),
            torch.tensor([2], dtype=torch.int32),
        )
        worker.verify(None, bucket, None, draft, None)
        self.assertEqual(worker._rng_step.tolist(), [1])

    def test_verifier_ops_replacing_registry_defaults_are_warmed(self):
        """precompile_spec_v2_ops warms only the default op objects; a verifier
        bundling another op would otherwise compile it at serving time."""
        worker = _worker()
        worker.device = torch.device("cpu")
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    vocab_size=8, hidden_size=4, dtype=torch.float32
                )
            )
        )
        calls = []
        with (
            patch.object(
                worker, "_b_bucketer", return_value=SimpleNamespace(buckets=[1, 4])
            ),
            patch.object(worker, "verify_widths", return_value=(2, 3)),
            patch.object(
                base_spec_worker,
                "warmup_compiled_op",
                lambda op, *args: calls.append((op, args[0].shape)),
            ),
        ):
            worker._warmup_swapped_registry_ops()
            self.assertEqual(calls, [])
            greedy = Mock()
            worker.verifier = ChainVerifier(ops=SpecOps(accept_greedy_step=greedy))
            worker._warmup_swapped_registry_ops()
        self.assertEqual(
            set(calls),
            {(greedy, (pbs * width, 8)) for pbs in (1, 4) for width in (2, 3)},
        )

    def test_request_features_are_opt_in_per_worker_class(self):
        """A subclass of a worker whose shared verify applies features is an adapter
        verifying on its own unless it opts in: inheriting the stage would apply its
        own penalties a second time and overwrite its logprobs."""

        class Featured(TpuBlockSpecWorker):
            request_features = VerifyRequestFeatures()
            supports_grammar = True

        class Adapter(Featured):
            supports_logprobs = True

        class OptedIn(Featured):
            request_features = Featured.request_features

        self.assertIs(Adapter.request_features, TpuSpecWorker.request_features)
        self.assertEqual(
            {name: getattr(Adapter, name) for name in REQUEST_CAPABILITIES},
            {
                **{name: getattr(TpuSpecWorker, name) for name in REQUEST_CAPABILITIES},
                "supports_logprobs": True,
            },
        )
        self.assertIs(OptedIn.request_features, Featured.request_features)
        self.assertTrue(OptedIn.supports_grammar)
        # Every request capability the base declares is one the opt-in rule resets;
        # supports_draft_step_schedule is about drafting, not request admission.
        self.assertEqual(
            {name for name in vars(TpuSpecWorker) if name.startswith("supports_")}
            - {"supports_draft_step_schedule"},
            set(REQUEST_CAPABILITIES),
        )


if __name__ == "__main__":
    unittest.main()
