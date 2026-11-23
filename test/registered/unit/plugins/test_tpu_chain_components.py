# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for shared chain acceptance."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.experimental.speculative import base_spec_worker, request_features
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_verifier import ChainVerifier, SpecOps
from sglang_tpu.experimental.speculative.request_features import (
    BUILT_IN_REQUEST_FEATURES,
    REQUEST_CAPABILITIES,
    VerifyRequestFeatures,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    apply_token_bitmask,
    apply_verify_logit_bias,
    apply_verify_logit_modifiers,
    verify_token_logprobs,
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
    worker._rank_check_interval = 0
    worker._rng_step = torch.zeros((1,), dtype=torch.int64)
    worker.make_verify_input = Mock()
    return worker


class _LiveInfo(SimpleNamespace):
    """A sampling info with live requests and no request feature unless given."""

    def __init__(self, live=2, **fields):
        defaults = dict(
            logit_bias=None,
            acc_additive_penalties=None,
            acc_scaling_penalties=None,
            has_custom_logit_processor=False,
        )
        super().__init__(live=live, **{**defaults, **fields})

    def __len__(self):
        return self.live


def _target_returning(worker, logits):
    """worker.verify's target forward returns logits; returns the target mock."""
    target = Mock(
        return_value=SimpleNamespace(
            logits_output=LogitsProcessorOutput(next_token_logits=logits)
        )
    )
    worker._target_worker = SimpleNamespace(forward_batch_generation=target)
    return target


class _PackedChainGrammar:
    """A packed-bitmask FSM allowing only the token after its accepted count.

    Its own apply raises: the backends' TPU apply is a torch.compile kernel that
    nothing warms, so verify must mask through the plugin's warmed op.
    """

    def __init__(self):
        self.tokens = []
        self.finished = False

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        return torch.full((batch_size, 1), -1, dtype=torch.int32)

    def fill_vocab_mask(self, mask, idx):
        mask[idx, 0] = 1 << (len(self.tokens) + 1)

    def accept_token(self, token):
        if token != len(self.tokens) + 1:
            raise ValueError(token)
        self.tokens.append(token)

    def rollback(self, n):
        del self.tokens[-n:]

    def is_terminated(self):
        return len(self.tokens) >= 3

    def apply_vocab_mask(self, logits, vocab_mask):
        raise AssertionError("verify must mask through the warmed plugin op")


def _reference_bitmask(logits, bitmask):
    expected = logits.clone()
    for row in range(logits.shape[0]):
        for token in range(min(logits.shape[1], 32 * bitmask.shape[1])):
            word = int(bitmask[row, token // 32]) & 0xFFFFFFFF
            if not (word >> (token % 32)) & 1:
                expected[row, token] = -float("inf")
    return expected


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

    def test_shared_bias_repeats_per_request_without_modifying_padding(self):
        logits = torch.tensor([[3.0, 1.0, 0.0]]).repeat(12, 1)
        bias = torch.zeros((4, 3))
        bias[0, 1] = 5.0
        bias[1, 2] = 6.0
        adjusted = apply_verify_logit_bias(logits, bias, 3)
        self.assertEqual(adjusted.argmax(-1).tolist(), [1] * 3 + [2] * 3 + [0] * 6)
        torch.testing.assert_close(adjusted[6:], logits[6:])
        self.assertTrue(torch.all(logits[:, 0] == 3.0))

    def test_biased_verify_accepts_on_full_vocab_logits(self):
        """A worker that verifies greedy steps on the target's distributed top-k
        must gather every logit once a bias can lift a token into the top-k."""
        worker = _worker()
        worker._verify_top_k_width = 4
        winners = torch.tensor([[1, 2, 3], [3, 2, 1]])
        logits = torch.nn.functional.one_hot(winners, 5).float().reshape(6, 5)
        target = Mock(
            return_value=SimpleNamespace(
                logits_output=LogitsProcessorOutput(next_token_logits=logits)
            )
        )
        worker._target_worker = SimpleNamespace(forward_batch_generation=target)
        bias = torch.zeros((2, 5))
        bias[0, 4] = 5.0
        sampling_info = _LiveInfo(
            logit_bias=torch.zeros((1, 5)), device_logit_bias=Mock(return_value=bias)
        )
        bucket, draft = _greedy_step()
        with patch.object(
            worker,
            "_build_verify_batch",
            return_value=SimpleNamespace(spec_info=SimpleNamespace()),
        ):
            _, accept = worker.verify(
                SimpleNamespace(
                    has_grammar=False, return_logprob=False, sampling_info=sampling_info
                ),
                bucket,
                None,
                draft,
                None,
            )
        sampling_info.device_logit_bias.assert_called_once_with(2)
        forward_batch = target.call_args.kwargs["forward_batch"]
        self.assertEqual(forward_batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)
        self.assertEqual(accept.accept_tokens[0].tolist(), [4, -1, -1])
        self.assertEqual(accept.accept_lens.tolist(), [1, 0])

    def test_unbiased_verify_keeps_the_top_k_mode_and_ops(self):
        """Without a bias, a worker that verifies greedy steps on the target's
        distributed top-k must keep doing so; full-vocabulary verify gathers
        every logit on the hot path."""
        worker = _worker()
        worker._verify_top_k_width = 4
        top_ids = torch.zeros((6, TARGET_CANDIDATES), dtype=torch.int32)
        logits_output = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_global_top_k_logits=torch.zeros((6, TARGET_CANDIDATES)),
            next_token_global_top_k_token_ids=top_ids,
        )
        target = Mock(return_value=SimpleNamespace(logits_output=logits_output))
        worker._target_worker = SimpleNamespace(forward_batch_generation=target)
        accepted = object()
        greedy_top_k = Mock(return_value=accepted)
        worker.verifier = ChainVerifier(
            ops=SpecOps(accept_greedy_top_k_step=greedy_top_k)
        )
        sampling_info = _LiveInfo(device_logit_bias=Mock())
        bucket, draft = _greedy_step()
        with (
            patch.object(
                worker,
                "_build_verify_batch",
                return_value=SimpleNamespace(spec_info=SimpleNamespace()),
            ),
            patch.object(request_features, "apply_verify_logit_bias") as add_bias,
            patch.object(
                request_features, "apply_verify_logit_modifiers"
            ) as add_penalties,
        ):
            out, accept = worker.verify(
                SimpleNamespace(
                    has_grammar=False, return_logprob=False, sampling_info=sampling_info
                ),
                bucket,
                None,
                draft,
                None,
            )
        forward_batch = target.call_args.kwargs["forward_batch"]
        self.assertEqual(
            forward_batch.logits_output_mode, LogitsOutputMode.DISTRIBUTED_TOP_K
        )
        sampling_info.device_logit_bias.assert_not_called()
        add_bias.assert_not_called()
        add_penalties.assert_not_called()
        self.assertIs(out, logits_output)
        self.assertIs(accept, accepted)
        self.assertIs(greedy_top_k.call_args.args[0], top_ids)

    def test_verify_bias_warmup_covers_every_bucket_and_width(self):
        for grammar_backend in ("xgrammar", "none"):
            with self.subTest(grammar_backend=grammar_backend):
                self._check_feature_warmup(grammar_backend)

    def _check_feature_warmup(self, grammar_backend):
        worker = _worker()
        worker.device = torch.device("cpu")
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=8))
        )
        worker._pad_bs = lambda bs: bs
        calls = []
        with (
            patch.object(torch.accelerator, "current_stream"),
            patch.object(
                worker, "_b_bucketer", return_value=SimpleNamespace(buckets=[1, 4])
            ),
            patch.object(worker, "verify_widths", return_value=(2, 3)),
            patch.object(
                base_spec_worker,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(grammar_backend=grammar_backend)
                ),
            ),
            patch.object(
                request_features,
                "warmup_compiled_op",
                lambda op, *args: calls.append((op, *args)),
            ),
        ):
            worker._warmup_request_features()

        def key(op, logits, arg, *rest):
            if isinstance(arg, torch.Tensor):
                rest = tuple(
                    r.shape if isinstance(r, torch.Tensor) else r for r in rest
                )
                return op, logits.shape, arg.shape, *rest
            # A penalty kind is warmed alone, as serving applies it.
            (name,) = [n for n, v in zip(arg._fields, arg) if v is not None]
            return op, logits.shape, getattr(arg, name).shape, name, *rest

        expected = set()
        for pbs, width in itertools.product((1, 4), (2, 3)):
            rows = (pbs * width, 8)
            expected |= {
                (apply_verify_logit_bias, rows, (pbs, 8), width),
                (
                    apply_verify_logit_modifiers,
                    rows,
                    (pbs, 8),
                    "acc_additive_penalties",
                    width,
                ),
                (
                    apply_verify_logit_modifiers,
                    rows,
                    (pbs, 8),
                    "acc_scaling_penalties",
                    width,
                ),
                (verify_token_logprobs, rows, (pbs,), (pbs, width), width),
            }
            if grammar_backend != "none":
                # One packed int32 word covers the 8-token vocabulary.
                expected.add((apply_token_bitmask, rows, (pbs * width, 1)))
        self.assertEqual({key(*call) for call in calls}, expected)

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
        own penalties or bias a second time and overwrite its logprobs."""
        from sglang_tpu.experimental.speculative.base_spec_worker import (
            TpuSpecWorker,
        )

        class Featured(TpuBlockSpecWorker):
            request_features = VerifyRequestFeatures(logit_bias=False)
            supports_logit_bias = False
            supports_grammar = True

        class Adapter(Featured):
            supports_logprobs = True

        class OptedIn(Featured):
            request_features = Featured.request_features

        self.assertEqual(Adapter.request_features, VerifyRequestFeatures())
        self.assertEqual(
            {name: getattr(Adapter, name) for name in REQUEST_CAPABILITIES},
            {
                **{name: getattr(TpuSpecWorker, name) for name in REQUEST_CAPABILITIES},
                "supports_logprobs": True,
            },
        )
        self.assertIs(OptedIn.request_features, Featured.request_features)
        self.assertFalse(OptedIn.supports_logit_bias)
        self.assertTrue(OptedIn.supports_grammar)
        # Every capability the base declares is one the opt-in rule resets.
        self.assertEqual(
            {name for name in vars(TpuSpecWorker) if name.startswith("supports_")},
            set(REQUEST_CAPABILITIES),
        )

    def test_featured_verify_applies_penalties_bias_then_processors_on_live_rows(self):
        """The shared verify applies a request's penalty snapshots and bias to its
        verify rows in the sampler's order (additive, scaling, bias, then custom
        processors), leaves bucket padding alone, and reads every logit."""
        from sglang.srt.sampling.sampling_batch_info import ProcessorEntry

        worker = _worker()
        worker._verify_top_k_width = 4
        vocab = 5
        logits = torch.arange(30, dtype=torch.float32).reshape(6, 5) % 7 - 2
        target = _target_returning(worker, logits.clone())
        additive = torch.full((1, vocab), -1.0)
        scaling = torch.ones((1, vocab))
        scaling[0, 3] = 2.0
        bias = torch.zeros((2, vocab))
        bias[0, 1] = 0.5
        seen = []

        def processor(rows, params):
            # Sees the penalized, biased rows; bans token 4 for its request.
            seen.append(rows.clone())
            rows[:, 4] = float("-inf")
            return rows

        info = _LiveInfo(
            live=1,
            acc_additive_penalties=additive,
            acc_scaling_penalties=scaling,
            logit_bias=torch.zeros((1, vocab)),
            device_logit_bias=Mock(return_value=bias),
            has_custom_logit_processor=True,
            custom_logit_processor={
                "ban": ProcessorEntry(
                    processor=processor, rows=[0], indices=torch.tensor([0])
                )
            },
            custom_params=[None],
            device="cpu",
        )
        bucket, draft = _greedy_step()
        with patch.object(
            worker,
            "_build_verify_batch",
            return_value=SimpleNamespace(spec_info=SimpleNamespace()),
        ):
            out, _ = worker.verify(
                SimpleNamespace(
                    has_grammar=False, return_logprob=False, sampling_info=info
                ),
                bucket,
                None,
                draft,
                None,
            )
        forward_batch = target.call_args.kwargs["forward_batch"]
        self.assertEqual(forward_batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)
        live = logits[:3] - 1.0
        live = torch.where(live > 0, live / scaling, live * scaling) + bias[0]
        torch.testing.assert_close(seen[0], live)
        live[:, 4] = float("-inf")
        torch.testing.assert_close(out.next_token_logits[:3], live)
        torch.testing.assert_close(out.next_token_logits[3:], logits[3:])

    def test_packed_bitmask_follows_the_xgrammar_bit_rule(self):
        generator = torch.Generator().manual_seed(5)
        # Two words with the sign bit set; logits wider and narrower than 64 columns.
        bitmask = torch.randint(
            -(2**31), 2**31 - 1, (4, 2), dtype=torch.int32, generator=generator
        )
        bitmask[0] = -1
        bitmask[1, 1] = -(2**31)
        for vocab in (70, 64, 50):
            logits = torch.randn(4, vocab, generator=generator)
            actual = apply_token_bitmask(logits, bitmask)
            self.assertEqual(actual.shape, logits.shape)
            torch.testing.assert_close(actual, _reference_bitmask(logits, bitmask))

    def test_constrained_verify_masks_after_the_barrier_through_the_warmed_op(self):
        """The grammar reads the previous step's tokens, so the barrier runs before
        traversal (and after the target launch, which it overlaps); the mask goes
        through the warmed op, and padded rows stay unconstrained."""
        worker = _worker()
        worker._verify_top_k_width = 4
        grammar = _PackedChainGrammar()
        logits = torch.zeros(6, 5)
        logits[:, 4] = 100.0
        order = []
        target = _target_returning(worker, logits)
        target.side_effect = lambda **kw: (
            order.append("target")
            or SimpleNamespace(
                logits_output=LogitsProcessorOutput(next_token_logits=logits.clone())
            )
        )

        def barrier():
            order.append("barrier")

        bucket, _ = _greedy_step()
        draft = DraftResult(
            torch.tensor([[1, 2], [0, 0]]),
            None,
            torch.tensor([2, 2], dtype=torch.int32),
        )
        with patch.object(
            worker,
            "_build_verify_batch",
            return_value=SimpleNamespace(spec_info=SimpleNamespace()),
        ):
            out, accept = worker.verify(
                SimpleNamespace(
                    has_grammar=True,
                    return_logprob=False,
                    reqs=[SimpleNamespace(grammar=grammar)],
                    sampling_info=_LiveInfo(live=1, vocab_size=5),
                ),
                bucket,
                None,
                draft,
                None,
                grammar_barrier=barrier,
            )
        self.assertEqual(order, ["target", "barrier"])
        forward_batch = target.call_args.kwargs["forward_batch"]
        self.assertEqual(forward_batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)
        # Traversal rolls back; result processing commits the accepted tokens.
        self.assertEqual(grammar.tokens, [])
        self.assertEqual(accept.accept_tokens[0].tolist(), [1, 2, 3])
        self.assertTrue(torch.isneginf(out.next_token_logits[:3, 4]).all())
        torch.testing.assert_close(out.next_token_logits[3:], logits[3:])

    def test_logprobs_include_the_bonus_at_live_temperatures(self):
        """Committed-token logprobs match compute_spec_logprobs on the live rows,
        bonus included; the -1 after a request's accepted tokens stays in the
        tokens the scheduler sees, and its slot gathers in vocabulary."""
        from sglang.srt.layers.logprob_processor import compute_spec_logprobs

        width, vocab = 3, 5
        logits = torch.randn(9, vocab, generator=torch.Generator().manual_seed(3))
        # Row 0 accepted no draft (bonus 1); row 1 both drafts and its bonus.
        tokens = torch.tensor([[1, -1, -1], [4, 0, 1], [-1, -1, -1]])
        temperatures = torch.tensor([0.5, 2.0, 1.0])
        batch = SimpleNamespace(
            reqs=[object(), object()],
            top_logprobs_nums=[2, 0],
            token_ids_logprobs=None,
        )
        out = LogitsProcessorOutput(next_token_logits=logits)
        BUILT_IN_REQUEST_FEATURES.attach_logprobs(
            batch=batch,
            logits_output=out,
            accept_tokens=tokens,
            temperatures=temperatures,
            unit_temperatures=torch.ones(3),
        )
        self.assertEqual(tokens[0].tolist(), [1, -1, -1])
        expected = LogitsProcessorOutput(next_token_logits=logits[:6])
        compute_spec_logprobs(
            SimpleNamespace(
                seq_lens=torch.zeros(2),
                sampling_info=SimpleNamespace(
                    temperatures=temperatures[:2, None], is_all_greedy=False
                ),
                top_logprobs_nums=[2, 0],
                token_ids_logprobs=None,
            ),
            expected,
            tokens[:2].clamp_min(0).reshape(-1),
            chain_stride=width,
        )
        live = tokens[:2] >= 0
        torch.testing.assert_close(
            out.next_token_logprobs[:2][live], expected.next_token_logprobs[live]
        )
        for actual, reference in zip(
            out.next_token_top_logprobs_idx, expected.next_token_top_logprobs_idx
        ):
            self.assertEqual(actual.tolist(), reference.tolist())

    def test_logprob_verify_reads_full_vocab_logits(self):
        """A worker verifying on the target's distributed top-k still needs every
        logit to return logprobs, with no logit adjustment in the batch."""
        worker = _worker()
        worker._verify_top_k_width = 4
        target = _target_returning(worker, torch.zeros(6, 5))
        bucket, draft = _greedy_step()
        with patch.object(
            worker,
            "_build_verify_batch",
            return_value=SimpleNamespace(spec_info=SimpleNamespace()),
        ):
            worker.verify(
                SimpleNamespace(
                    has_grammar=False, return_logprob=True, sampling_info=_LiveInfo()
                ),
                bucket,
                None,
                draft,
                None,
            )
        forward_batch = target.call_args.kwargs["forward_batch"]
        self.assertEqual(forward_batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)

    def test_built_in_workers_admit_exactly_what_their_shared_verify_applies(self):
        """A supports_* capability without the stage feature would admit requests
        whose feature nothing applies; the stage without it would double an
        adapter's own application."""
        from sglang_tpu.experimental.speculative.base_spec_worker import (
            TpuSpecWorker,
        )
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )

        capabilities = {
            "logit_bias": ("supports_logit_bias",),
            "penalties": (
                "supports_additive_penalties",
                "supports_scaling_penalties",
            ),
            "custom_logit_processor": ("supports_custom_logit_processor",),
            "grammar": ("supports_grammar",),
            "logprobs": ("supports_logprobs",),
        }
        for cls in (TpuSpecWorker, TpuChainSpecWorker, TpuBlockSpecWorker):
            for feature, flags in capabilities.items():
                with self.subTest(worker=cls.__name__, feature=feature):
                    applied = getattr(cls.request_features, feature)
                    self.assertEqual(
                        [getattr(cls, flag) for flag in flags], [applied] * len(flags)
                    )
        # An adapter on the base keeps owning every feature but the bias.
        self.assertEqual(TpuSpecWorker.request_features, VerifyRequestFeatures())


if __name__ == "__main__":
    unittest.main()
