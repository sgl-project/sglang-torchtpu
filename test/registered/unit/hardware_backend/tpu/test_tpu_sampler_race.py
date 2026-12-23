import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang_tpu.sampler as tpu_sampler
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import OutputLogprobProcessor
from sglang.srt.layers.sampler import sampling_from_probs_torch
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.sampler import (
    Sampler,
    TpuOutputLogprobProcessor,
    TpuSampler,
    sample_exponential_race,
)

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


class TestExponentialRaceSampler(unittest.TestCase):
    def test_unseeded_dispatch_and_seed_precedence(self):
        probs = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
        expected = torch.tensor([[1], [0]], dtype=torch.int64)
        callback = Mock(return_value=expected)
        with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False):
            with patch(
                "sglang.srt.layers.sampler.torch.multinomial", return_value=expected
            ) as default:
                result = sampling_from_probs_torch(probs)
                default.assert_called_once_with(probs, num_samples=1)
                self.assertEqual(result.tolist(), [1, 0])
                self.assertEqual(result.dtype, torch.int32)
        with patch("sglang.srt.layers.sampler.torch.multinomial") as default:
            result = sampling_from_probs_torch(probs, unseeded_sampling_fn=callback)
            callback.assert_called_once_with(probs)
            default.assert_not_called()
            self.assertEqual(result.tolist(), [1, 0])
        callback.reset_mock()
        seeds, positions = torch.tensor([10, 20]), torch.tensor([5, 6])
        with patch(
            "sglang.srt.layers.sampler.multinomial_with_seed", return_value=expected
        ) as seeded:
            result = sampling_from_probs_torch(
                probs, seeds, positions, unseeded_sampling_fn=callback
            )
            callback.assert_not_called()
            seeded.assert_called_once()
            logprobs, actual_seeds, actual_positions = seeded.call_args.args
            torch.testing.assert_close(logprobs, torch.log(probs))
            self.assertIs(actual_seeds, seeds)
            self.assertIs(actual_positions, positions)
            self.assertEqual(result.tolist(), [1, 0])
            self.assertEqual(result.dtype, torch.int32)

    def test_matches_the_target_distribution(self):
        torch.manual_seed(0)
        p = torch.tensor([0.5, 0.3, 0.15, 0.05, 0.0])
        n = 40000
        draws = sample_exponential_race(p.expand(n, -1).contiguous())
        self.assertEqual(draws.dtype, torch.int32)
        freq = torch.bincount(draws.long(), minlength=5).float() / n
        # 3-sigma band for n=40000 is about +-0.0075 on the largest entry
        torch.testing.assert_close(freq[:4], p[:4], atol=0.012, rtol=0)
        self.assertEqual(
            int(freq[4] * n), 0
        )  # zero-probability entries are never drawn

    def test_rows_are_independent_and_shape_preserving(self):
        torch.manual_seed(1)
        p = torch.zeros(6, 10)
        p[torch.arange(6), torch.arange(6)] = 1.0  # one-hot rows
        draws = sample_exponential_race(p)
        self.assertEqual(tuple(draws.shape), (6,))
        self.assertEqual(draws.tolist(), list(range(6)))

    def test_all_zero_row_does_not_produce_nan(self):
        draws = sample_exponential_race(torch.zeros(2, 8))
        self.assertEqual(tuple(draws.shape), (2,))
        self.assertTrue(bool(((draws >= 0) & (draws < 8)).all()))


class TestTokenSynchronizationContract(unittest.TestCase):
    def test_grammar_broadcast_preserves_input_alias_and_dtype(self):
        import torch_tpu  # noqa: F401

        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                tokens = torch.tensor([91, 92, 93, 94], dtype=dtype)
                alias = tokens

                def receive(wire, src):
                    self.assertEqual(wire.dtype, dtype)
                    self.assertEqual(
                        torch.tpu.eager_mode, torch.tpu.EagerMode.DEFER_NEVER
                    )
                    self.assertEqual(src, 0)
                    wire.copy_(torch.tensor([7, 8, 9, 10], dtype=torch.int32))

                group = SimpleNamespace(broadcast=Mock(side_effect=receive))
                with (
                    patch(
                        "sglang_tpu.sampler.get_parallel",
                        return_value=SimpleNamespace(tp_group=group),
                    ),
                    patch(
                        "sglang_tpu.sampler.is_dp_attention_enabled", return_value=False
                    ),
                ):
                    with torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_AND_FUSE):
                        TpuSampler._sync_token_ids_across_tp(
                            None, tokens, SimpleNamespace(grammars=[object()])
                        )
                        self.assertEqual(
                            torch.tpu.eager_mode,
                            torch.tpu.EagerMode.DEFER_AND_FUSE,
                        )
                group.broadcast.assert_called_once()
                self.assertIs(alias, tokens)
                self.assertEqual(tokens.dtype, dtype)
                self.assertEqual(alias.tolist(), [7, 8, 9, 10])

    def test_grammar_only_dp_sync_remains_disabled(self):
        tokens = torch.tensor([7], dtype=torch.int64)
        group = SimpleNamespace(broadcast=Mock())
        with (
            patch("sglang_tpu.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False),
            patch(
                "sglang_tpu.sampler.get_parallel",
                return_value=SimpleNamespace(attn_tp_group=group),
            ),
            patch("sglang_tpu.sampler.is_dp_attention_enabled", return_value=True),
        ):
            TpuSampler._sync_token_ids_across_tp(
                None, tokens, SimpleNamespace(grammars=[object()])
            )
        group.broadcast.assert_not_called()
        self.assertEqual(tokens.tolist(), [7])


def _tpu_available() -> bool:
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    return True


def _logprobs(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    logprobs = torch.log_softmax(torch.randn(5, 97), dim=-1)
    # A zero probability gives -inf, which both paths must clamp to finfo.min.
    logprobs[1, 3] = -torch.inf
    token_ids = torch.tensor([0, 3, 50, 96, 7], dtype=torch.int64)
    return logprobs.to(device), token_ids.to(device)


class TestTpuOutputLogprobProcessor(unittest.TestCase):
    def _check_sampled_token_only_matches_the_base_processor(self, device):
        if device == "tpu" and not _tpu_available():
            self.skipTest("torch_tpu is not installed")
        logprobs, token_ids = _logprobs(device)
        expected = OutputLogprobProcessor().compute_logprobs(
            logprobs.clone(), [0] * 5, [None] * 5, token_ids
        )
        result = TpuOutputLogprobProcessor().compute_logprobs(
            logprobs, [0] * 5, [None] * 5, token_ids
        )
        self.assertTrue(
            torch.equal(result.token_logprobs.cpu(), expected.token_logprobs.cpu())
        )
        self.assertEqual(
            result.token_logprobs[1].item(), torch.finfo(logprobs.dtype).min
        )
        self.assertIsNone(result.top_logprobs_val)
        self.assertIsNone(result.token_ids_logprobs_val)

    def test_sampled_token_only_matches_the_base_processor(self):
        for device in ("cpu", "tpu"):
            with self.subTest(device=device):
                self._check_sampled_token_only_matches_the_base_processor(device)

    def _check_other_logprob_requests_keep_the_base_path(
        self, _name, top_nums, token_id_lists
    ):
        logprobs, token_ids = _logprobs("cpu")
        with patch.object(
            OutputLogprobProcessor,
            "compute_logprobs",
            autospec=True,
            return_value="base",
        ) as base:
            processor = TpuOutputLogprobProcessor()
            result = processor.compute_logprobs(
                logprobs, top_nums, token_id_lists, token_ids
            )
        base.assert_called_once_with(
            processor, logprobs, top_nums, token_id_lists, token_ids
        )
        self.assertEqual(result, "base")

    def test_other_logprob_requests_keep_the_base_path(self):
        for case in [
            ("top_logprobs", [0, 2, 0, 0, 0], [None] * 5),
            ("token_ids_logprobs", [0] * 5, [None, [1, 2], None, None, None]),
        ]:
            with self.subTest(case=case):
                self._check_other_logprob_requests_keep_the_base_path(*case)


def _sampling_info(bs, vocab, top_p):
    return SamplingBatchInfo(
        temperatures=torch.full((bs, 1), 0.7),
        top_ps=torch.full((bs,), top_p),
        top_ks=torch.full((bs,), vocab, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=top_p < 1.0,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=vocab,
        device="cpu",
    )


class TestSampledTokenLogprobFromProbs(unittest.TestCase):
    def _check_matches_the_full_vocabulary_log(self, _name, top_p):
        bs, vocab = 5, 97
        torch.manual_seed(0)
        logits = torch.randn(bs, vocab) * 4
        results = {}
        with (
            get_context().override_server_args(sampling_backend="pytorch"),
            patch(
                "sglang.srt.layers.sampler.get_parallel",
                return_value=SimpleNamespace(
                    tp_group=SimpleNamespace(device_group=None)
                ),
            ),
            patch.object(TpuSampler, "_sync_token_ids_across_tp"),
        ):
            for from_probs in (False, True):
                sampler = TpuSampler()
                output = LogitsProcessorOutput(next_token_logits=logits.clone())
                with (
                    patch.object(
                        TpuSampler,
                        "_sampled_logprob_from_probs",
                        return_value=from_probs,
                    ),
                    patch.object(
                        Sampler, "forward", wraps=Sampler.forward, autospec=True
                    ) as base_forward,
                ):
                    torch.manual_seed(123)
                    token_ids = sampler.forward(
                        output,
                        _sampling_info(bs, vocab, top_p),
                        True,
                        [0] * bs,
                        [None] * bs,
                        torch.arange(bs),
                    )
                # The new path asks the base sampler for no logprobs at all.
                self.assertEqual(base_forward.call_args.args[3], not from_probs)
                results[from_probs] = (token_ids, output.next_token_logprobs)
        self.assertTrue(torch.equal(results[True][0], results[False][0]))
        self.assertTrue(torch.equal(results[True][1], results[False][1]))

    def test_matches_the_full_vocabulary_log(self):
        for case in [("plain", 1.0), ("top_p", 0.8)]:
            with self.subTest(case=case):
                self._check_matches_the_full_vocabulary_log(*case)

    def _check_eligibility(self, _name, case, expected):
        sampler = SimpleNamespace(
            enable_deterministic=case.get("enable_deterministic", False),
            rl_on_policy_target=case.get("rl_on_policy_target"),
        )
        info = SimpleNamespace(
            is_all_greedy=case.get("is_all_greedy", False),
            sampling_mask_batch_indices=case.get("sampling_mask_batch_indices"),
        )
        with (
            patch(
                "sglang_tpu.sampler.SGLANG_RETURN_ORIGINAL_LOGPROB",
                case.get("original", False),
            ),
            tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.override(
                case.get("true_on_policy", False)
            ),
        ):
            result = TpuSampler._sampled_logprob_from_probs(
                sampler,
                info,
                case.get("top_nums", [0, 0]),
                case.get("token_ids", [None, None]),
            )
        self.assertEqual(result, expected)

    def test_eligibility(self):
        for case in [
            ("sampled_only", {}, True),
            ("greedy", {"is_all_greedy": True}, False),
            ("sampling_mask", {"sampling_mask_batch_indices": [0]}, False),
            ("deterministic", {"enable_deterministic": True}, False),
            ("rl_on_policy", {"rl_on_policy_target": "fsdp"}, False),
            ("original_logprob", {"original": True}, False),
            ("top_logprobs", {"top_nums": [0, 3]}, False),
            ("token_ids_logprobs", {"token_ids": [None, [1]]}, False),
            ("true_on_policy", {"true_on_policy": True}, False),
        ]:
            with self.subTest(case=case):
                self._check_eligibility(*case)


class TestDrawRowBuckets(unittest.TestCase):
    """SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS: the spec-op precompile warms the compiled
    draw at every row bucket for the full vocabulary and the gathered top-k width,
    and those draws then take the compiled program."""

    def _warm(self, *, enabled, vocab_size=200):
        warmed = set()
        with (
            patch.object(tpu_sampler, "_warmed_sampling_draws", warmed),
            tpu_envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.override(enabled),
        ):
            tpu_sampler.warmup_sample_draw_rows(
                device=torch.device("cpu"), row_buckets=(4, 1, 2), vocab_size=vocab_size
            )
        return warmed

    def test_warms_every_bucket_and_width(self):
        cpu = torch.device("cpu")
        expected = {
            (torch.Size([rows, width]), torch.float32, cpu)
            for rows in (1, 2, 4)
            for width in (200, tpu_sampler.MAX_DISTRIBUTED_TOP_K)
        }
        self.assertEqual(self._warm(enabled=True), expected)
        # A vocabulary below the top-k width warms one width.
        self.assertEqual(
            {k[0][1] for k in self._warm(enabled=True, vocab_size=32)}, {32}
        )
        self.assertEqual(self._warm(enabled=False), set())
        # The SPMD verify pass compiles no rng helper: nothing is marked warmed.
        with patch(
            "sglang_tpu.compilation.warmup_queue.current_warmup_queue",
            return_value=SimpleNamespace(verify=True),
        ):
            self.assertEqual(self._warm(enabled=True), set())

    def test_warmed_shape_takes_the_compiled_draw(self):
        probs = torch.rand(2, 200)
        warmed = {(probs.shape, probs.dtype, probs.device)}
        with (
            patch.object(tpu_sampler, "_warmed_sampling_draws", warmed),
            patch.object(
                tpu_sampler,
                "_compiled_sample_exponential_race",
                return_value="compiled",
            ),
            patch.object(tpu_sampler, "_sample_exponential_race", return_value="eager"),
        ):
            self.assertEqual(sample_exponential_race(probs), "compiled")
            self.assertEqual(sample_exponential_race(torch.rand(3, 200)), "eager")


if __name__ == "__main__":
    unittest.main()
