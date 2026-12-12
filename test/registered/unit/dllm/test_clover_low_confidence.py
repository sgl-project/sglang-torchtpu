from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import GenerationConfig

from sglang.srt.arg_groups.model_overrides.clover_moe import _clover_overrides
from sglang.srt.arg_groups.overrides import _dllm_attention_backend, resolution_result
from sglang.srt.dllm.algorithm import get_algorithm, import_algorithms
from sglang.srt.dllm.algorithm.clover_low_confidence import (
    CloverLowConfidence,
    apply_clover_penalties,
    predict_with_confidence,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_config(*, block_size=4, mask_id=7, fdfo=False, **algorithm_config):
    return DllmConfig(
        algorithm="CloverLowConfidence",
        algorithm_config=algorithm_config,
        block_size=block_size,
        mask_id=mask_id,
        max_running_requests=4,
        first_done_first_out_mode=fdfo,
        requires_separate_context_encoding=True,
    )


def _make_req(
    rid="r0",
    output_ids=(),
    eos_token_ids=(9,),
    vocab_size=16,
    **sp_kwargs,
):
    return SimpleNamespace(
        rid=rid,
        output_ids=list(output_ids),
        eos_token_ids=set(eos_token_ids),
        vocab_size=vocab_size,
        sampling_params=SamplingParams(**sp_kwargs),
        return_logprob=False,
        logprob=SimpleNamespace(top_logprobs_num=0, token_ids_logprob=None),
        return_flat_raw_top_logprobs=False,
        custom_logit_processor=None,
        return_sampling_mask=False,
    )


def _make_batch(reqs, block_size, *, forward_mode=ForwardMode.DLLM_EXTEND):
    orchestrator = SimpleNamespace(reqs=lambda: list(reqs))
    return SimpleNamespace(
        batch_size=len(reqs),
        input_ids=torch.zeros((len(reqs) * block_size,), dtype=torch.long),
        sampling_info=SimpleNamespace(penalizer_orchestrator=orchestrator),
        forward_mode=forward_mode,
    )


class _ScriptedRunner:
    def __init__(
        self,
        scripted_logits,
        vocab_size=16,
        block_size=4,
        threshold=0.95,
        generation_config=None,
    ):
        self.scripted_logits = list(scripted_logits)
        self.call_inputs = []
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=vocab_size,
                block_size=block_size,
                pad_token_id=None,
                denoising_config={
                    "algorithm": "low_confidence",
                    "threshold": threshold,
                },
            ),
            hf_generation_config=generation_config,
        )

    def forward(self, forward_batch, pp_proxy_tensors=None):
        self.call_inputs.append(forward_batch.input_ids.clone())
        idx = min(len(self.call_inputs) - 1, len(self.scripted_logits) - 1)
        return SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=self.scripted_logits[idx]),
            can_run_graph=True,
        )


class TestCloverLowConfidenceConfig(CustomTestCase):
    def test_algorithm_discovery_and_dllm_config(self):
        self.assertIn("CloverLowConfidence", import_algorithms())
        algo = get_algorithm(_make_config())
        self.assertIsInstance(algo, CloverLowConfidence)
        self.assertTrue(algo.requires_separate_context_encoding)

        fake_mc = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["CloverMoeModelLM"], block_size=32, mask_token_id=151669
            )
        )
        fake_view = SimpleNamespace(
            dllm_algorithm="CloverLowConfidence",
            dllm_algorithm_config=None,
            dllm_fdfo=False,
            model_path="/fake/clover",
            revision=None,
            max_running_requests=4,
        )
        with (
            patch("sglang.srt.dllm.config.resolving_view", return_value=fake_view),
            patch(
                "sglang.srt.dllm.config.ModelConfig.from_server_args",
                return_value=fake_mc,
            ),
        ):
            resolved = DllmConfig.from_server_args(SimpleNamespace())
            self.assertEqual(resolved.block_size, 32)
            self.assertEqual(resolved.mask_id, 151669)
            self.assertTrue(resolved.requires_separate_context_encoding)

            fake_view.dllm_algorithm = "LowConfidence"
            with self.assertRaisesRegex(ValueError, "requires the CloverLowConfidence"):
                DllmConfig.from_server_args(SimpleNamespace())

    def test_unknown_algorithm_config_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "presence_penalty"):
            CloverLowConfidence(_make_config(presence_penalty=0.9))

    def test_dllm_attention_backend_leaves_disabled_cudagraph_backend_untouched(self):
        from sglang.srt.model_executor.cuda_graph_config import Backend

        fake_non_gpu = SimpleNamespace(is_hip=False, is_npu=False)
        with patch(
            "sglang.srt.arg_groups.overrides.get_platform", return_value=fake_non_gpu
        ):
            out = _dllm_attention_backend(
                SimpleNamespace(
                    dllm_algorithm="CloverLowConfidence",
                    attention_backend="pallas_tpu_rpa_v3",
                    cuda_graph_config=SimpleNamespace(
                        decode=SimpleNamespace(backend=Backend.DISABLED)
                    ),
                )
            )
        self.assertEqual(out, {})

    def test_configure_server_args_prefers_clover_penalties_under_user_values(self):
        def resolved_preferred(preferred):
            args = SimpleNamespace(
                preferred_sampling_params=preferred,
                cuda_graph_config=default_cuda_graph_config(),
            )
            CloverLowConfidence.configure_server_args(args)
            self.assertTrue(resolution_result(args, "disable_radix_cache"))
            return resolution_result(args, "preferred_sampling_params")

        self.assertEqual(
            resolved_preferred(None),
            {"presence_penalty": 0.9, "repetition_penalty": 1.05},
        )
        self.assertEqual(
            resolved_preferred('{"presence_penalty": 0.5, "temperature": 0.7}'),
            {"presence_penalty": 0.5, "repetition_penalty": 1.05, "temperature": 0.7},
        )

    def test_model_override_requires_the_dllm_algorithm_and_one_stage(self):
        def args(**overrides):
            fields = dict(
                dllm_algorithm="CloverLowConfidence",
                pp_size=1,
                dcp_size=1,
                attn_cp_size=1,
            )
            fields.update(overrides)
            return SimpleNamespace(**fields)

        self.assertEqual(_clover_overrides(args(), hf_config=None), {})
        for overrides, error in (
            ({"dllm_algorithm": None}, "requires --dllm-algorithm"),
            ({"pp_size": 2}, "pipeline parallel"),
            ({"dcp_size": 2}, "DCP"),
            ({"attn_cp_size": 2}, "attention CP"),
        ):
            with self.subTest(**overrides):
                with self.assertRaisesRegex(ValueError, error):
                    _clover_overrides(args(**overrides), hf_config=None)


class TestCloverLowConfidenceRequests(CustomTestCase):
    def test_validate_request_allows_clover_penalties_and_rejects_unsupported(self):
        ok_req = _make_req(
            presence_penalty=0.9,
            frequency_penalty=0.25,
            repetition_penalty=1.05,
            temperature=0.7,
            top_k=20,
            top_p=0.9,
            sampling_seed=42,
            custom_params={
                "threshold": 0.9,
                "pad_token_id": 9,
                "dllm_length_penalty": 10.0,
                "dllm_length_penalty_start": 64,
                "dllm_length_penalty_window": 64,
                "dllm_think_end_bias": 5.0,
                "dllm_think_end_start": 32,
                "dllm_think_end_window": 32,
                "dllm_think_end_token_id": 12,
            },
        )
        self.assertIsNone(CloverLowConfidence.validate_request(ok_req))
        # generation_config may supply the think-end token ID.
        self.assertIsNone(
            CloverLowConfidence.validate_request(
                _make_req(custom_params={"dllm_think_end_bias": 5.0})
            )
        )

        for kwargs, error in (
            ({"presence_penalty": 2.5}, "presence_penalty"),
            ({"repetition_penalty": 0.0}, "repetition_penalty"),
            ({"min_p": 0.1}, "min_p"),
            ({"custom_params": {"unknown_knob": 1}}, "unknown_knob"),
            ({"custom_params": {"thinking_budget": 128}}, "dllm_think_end"),
            ({"custom_params": {"pad_token_id": 16}}, "pad_token_id"),
            (
                {
                    "custom_params": {
                        "dllm_think_end_bias": 5.0,
                        "dllm_think_end_token_id": None,
                    }
                },
                "requires dllm_think_end_token_id",
            ),
        ):
            with self.subTest(**kwargs):
                self.assertIn(
                    error, CloverLowConfidence.validate_request(_make_req(**kwargs))
                )

    def test_missing_penalizer_orchestrator_raises(self):
        algo = CloverLowConfidence(_make_config())
        batch = _make_batch([_make_req()], block_size=4)
        batch.sampling_info.penalizer_orchestrator = None
        with self.assertRaisesRegex(RuntimeError, "penalizer orchestrator"):
            algo.run(_ScriptedRunner([torch.zeros(4, 16)]), batch)


class TestCloverLowConfidenceSampling(CustomTestCase):
    def test_response_only_penalties_match_hf_order_and_exclude_prompt_and_canvas(self):
        # Committed response holds token 3 twice and token 4 once. Uncommitted
        # canvas token 5 must not be penalized, and a visible close token 12
        # in the canvas must disable the think-end bias.
        vocab_size, block_size, mask_id, close_id = 16, 4, 7, 12
        stop_ids = [9, 10]
        counts = torch.zeros(vocab_size, dtype=torch.int64)
        counts[3] = 2
        counts[4] = 1
        committed_len = 3
        settings = {
            "frequency_penalty": 0.5,
            "presence_penalty": 0.9,
            "repetition_penalty": 1.25,
            "dllm_length_penalty": 8.0,
            "dllm_length_penalty_start": 2,
            "dllm_length_penalty_window": 4,
            "dllm_think_end_bias": 6.0,
            "dllm_think_end_start": 1,
            "dllm_think_end_window": 4,
            "dllm_think_end_token_id": close_id,
        }

        torch.manual_seed(0)
        raw = torch.randn(block_size, vocab_size, dtype=torch.float32)
        raw[0, 3] = 2.5  # positive after the additive penalties
        raw[1, 3] = -0.5  # negative after the additive penalties
        block_no_close = torch.tensor([5, mask_id, mask_id, mask_id])

        # HF sampling_clover_moe.py, line by line.
        ref = raw.clone()
        seen = counts > 0
        ref.sub_(counts.float() * settings["frequency_penalty"])
        ref.sub_(seen * settings["presence_penalty"])
        vals = ref[:, seen]
        ref[:, seen] = torch.where(
            vals < 0,
            vals * settings["repetition_penalty"],
            vals / settings["repetition_penalty"],
        )
        positions = committed_len + torch.arange(1, block_size + 1)
        ref[:, stop_ids] += (((positions.float() - 2) / 4).clamp(0, 1) * 8.0)[:, None]
        ref[:, close_id] += ((positions.float() - 1) / 4).clamp(0, 1) * 6.0

        def apply(block, **overrides):
            return apply_clover_penalties(
                row_logits=raw.clone(),
                block=block,
                mask_id=mask_id,
                counts=counts,
                committed_len=overrides.get("committed_len", committed_len),
                settings={**settings, **overrides.get("settings", {})},
                stop_ids=torch.tensor(stop_ids),
            )

        got = apply(block_no_close)
        torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(got[:, 5], raw[:, 5], atol=0.0, rtol=0.0)

        block_with_close = torch.tensor([5, close_id, mask_id, mask_id])
        torch.testing.assert_close(
            apply(block_with_close)[:, close_id], raw[:, close_id], atol=0.0, rtol=0.0
        )

        # Ramps that cannot fire yet are skipped without changing any bit.
        late = {"dllm_length_penalty_start": 100, "dllm_think_end_start": 100}
        no_ramps = {"dllm_length_penalty": 0.0, "dllm_think_end_bias": 0.0}
        torch.testing.assert_close(
            apply(block_no_close, settings=late),
            apply(block_no_close, settings=no_ramps),
            atol=0.0,
            rtol=0.0,
        )

    def test_t1_confidence_under_temperature(self):
        logits = torch.tensor([[2.0, 1.0, -1.0, 0.0], [0.2, 0.1, 0.0, -0.5]])
        gen = torch.Generator(device="cpu").manual_seed(123)
        pred, conf = predict_with_confidence(
            logits, temperature=0.25, top_k=2, top_p=1.0, generator=gen
        )
        expected = logits.softmax(dim=-1).gather(-1, pred[:, None]).squeeze(-1)
        torch.testing.assert_close(conf, expected, atol=1e-6, rtol=1e-6)

    def test_greedy_breaks_exact_ties_by_lowest_token_id(self):
        logits = torch.tensor([[0.0, 3.0, 1.0, 3.0], [5.0, 5.0, 5.0, 5.0]])
        greedy = SamplingParams(temperature=0.0)
        self.assertEqual(greedy.top_k, 1)
        for seed in range(8):
            with self.subTest(seed=seed):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                pred, _ = predict_with_confidence(
                    logits,
                    temperature=greedy.temperature,
                    top_k=greedy.top_k,
                    top_p=greedy.top_p,
                    generator=gen,
                )
                self.assertEqual(pred.tolist(), [1, 0])

    def test_sampling_never_draws_zero_probability_tokens(self):
        logits = torch.tensor([[-float("inf"), 0.0, -float("inf"), 0.0, -float("inf")]])
        gen = torch.Generator(device="cpu").manual_seed(0)
        drawn = {
            int(
                predict_with_confidence(
                    logits, temperature=1.0, top_k=TOP_K_ALL, top_p=1.0, generator=gen
                )[0]
            )
            for _ in range(200)
        }
        self.assertEqual(drawn, {1, 3})


class TestCloverLowConfidenceRun(CustomTestCase):
    VOCAB, BLOCK, MASK = 12, 3, 7

    def _scripted_logits(self):
        v, b, m = self.VOCAB, self.BLOCK, self.MASK
        # Step 0: pos 0 is confident (token 2), and the mask logit is ignored.
        l0 = torch.full((b, v), -10.0)
        l0[0, m] = 50.0
        l0[0, 2] = 6.0
        l0[1, 3], l0[1, 4] = 0.4, 0.2
        l0[2, 5], l0[2, 6] = 0.3, 0.2
        # Step 1: nothing passes 0.95, so the most confident pending pos 1 commits.
        l1 = torch.full((b, v), -10.0)
        l1[0, 1] = 8.0  # pos 0 is already committed
        l1[1, 4], l1[1, 3] = 1.2, 0.0
        l1[2, 6], l1[2, 5] = 0.3, 0.0
        # Step 2: pos 2 is confident, and the block is done.
        l2 = torch.full((b, v), -10.0)
        l2[2, 6] = 6.0
        return [l0, l1, l2]

    def _req(self, **kwargs):
        return _make_req(
            vocab_size=self.VOCAB, temperature=0.0, presence_penalty=0.9, **kwargs
        )

    def _runner(self, logits, **kwargs):
        return _ScriptedRunner(
            logits, vocab_size=self.VOCAB, block_size=self.BLOCK, **kwargs
        )

    def test_sync_and_fdfo_unmasking_and_causal_passthrough(self):
        algo = CloverLowConfidence(
            _make_config(block_size=self.BLOCK, mask_id=self.MASK)
        )
        req = self._req()
        runner = self._runner(self._scripted_logits())
        _, next_tokens, accept_lens, states_out, can_run_graph = algo.run(
            runner, _make_batch([req], self.BLOCK)
        )
        self.assertTrue(can_run_graph)
        self.assertIsNone(accept_lens)
        self.assertIsNone(states_out)
        # Three forwards, without a fourth one to persist KV.
        self.assertEqual(
            [ids.tolist() for ids in runner.call_inputs],
            [[7, 7, 7], [2, 7, 7], [2, 4, 7]],
        )
        self.assertEqual(next_tokens[0].tolist(), [2, 4, 6])

        causal_runner = self._runner(self._scripted_logits()[:1])
        causal_batch = _make_batch([req], self.BLOCK, forward_mode=ForwardMode.EXTEND)
        _, causal_tokens, _, _, _ = algo.run(causal_runner, causal_batch)
        self.assertEqual(causal_tokens, [])
        self.assertEqual(len(causal_runner.call_inputs), 1)

        fdfo_algo = CloverLowConfidence(
            _make_config(block_size=self.BLOCK, mask_id=self.MASK, fdfo=True)
        )
        fdfo_runner = self._runner(self._scripted_logits())
        fdfo_batch = _make_batch([req], self.BLOCK)
        carried = None
        for expected_accept in (0, 0, self.BLOCK):
            _, toks, acc, carried, _ = fdfo_algo.run(fdfo_runner, fdfo_batch, carried)
            self.assertEqual(acc, [expected_accept])
        self.assertEqual(toks[0], [2, 4, 6])
        self.assertEqual(carried, [None])

    def test_padded_full_logits_are_sliced_after_the_host_copy(self):
        # The TPU runner pads the batch to a bucket. Padded rows hold junk.
        junk = torch.full((self.BLOCK, self.VOCAB), -10.0)
        junk[:, 5] = 50.0
        logits = [torch.cat([step, junk]) for step in self._scripted_logits()]
        algo = CloverLowConfidence(
            _make_config(block_size=self.BLOCK, mask_id=self.MASK)
        )
        _, next_tokens, _, _, _ = algo.run(
            self._runner(logits), _make_batch([self._req()], self.BLOCK)
        )
        self.assertEqual(next_tokens[0].tolist(), [2, 4, 6])

    def test_finished_blocks_wait_unchanged_for_the_batch(self):
        # Row 0 resolves in one step. Row 1 follows the three-step script.
        v, b = self.VOCAB, self.BLOCK
        row0 = torch.full((b, v), -10.0)
        row0[:, 1] = 8.0
        logits = [torch.cat([row0, step]) for step in self._scripted_logits()]
        logits[1][:b, 5] = 50.0  # would overwrite row 0 if it were stepped again
        algo = CloverLowConfidence(_make_config(block_size=b, mask_id=self.MASK))
        _, next_tokens, _, _, _ = algo.run(
            self._runner(logits),
            _make_batch([self._req(rid="a"), self._req(rid="b")], b),
        )
        self.assertEqual(next_tokens[0].tolist(), [1, 1, 1])
        self.assertEqual(next_tokens[1].tolist(), [2, 4, 6])

    def test_step_limit_raises_with_unresolved_masks(self):
        algo = CloverLowConfidence(
            _make_config(block_size=self.BLOCK, mask_id=self.MASK)
        )
        flat = torch.zeros(self.BLOCK, self.VOCAB)
        with patch.object(CloverLowConfidence, "max_steps", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "unresolved masks"):
                algo.run(self._runner([flat]), _make_batch([self._req()], self.BLOCK))

    def test_block_size_must_divide_the_configured_block_size(self):
        algo = CloverLowConfidence(
            _make_config(block_size=self.BLOCK, mask_id=self.MASK)
        )
        runner = _ScriptedRunner(
            self._scripted_logits(), vocab_size=self.VOCAB, block_size=4
        )
        with self.assertRaisesRegex(ValueError, "must divide"):
            algo.run(runner, _make_batch([self._req()], self.BLOCK))

    def test_model_defaults_come_from_generation_config_then_the_yaml(self):
        generation = GenerationConfig(
            pad_token_id=10,
            dllm_length_penalty=10.0,
            dllm_length_penalty_start=64,
            dllm_think_end_bias=4.0,
            dllm_think_end_token_id=11,
        )
        algo = CloverLowConfidence(
            _make_config(
                block_size=self.BLOCK,
                mask_id=self.MASK,
                threshold=0.5,
                dllm_length_penalty_start=128,
            )
        )
        runner = self._runner(self._scripted_logits(), generation_config=generation)
        algo.run(runner, _make_batch([self._req()], self.BLOCK))
        defaults = algo._model_defaults
        self.assertEqual(defaults["threshold"], 0.5)
        self.assertEqual(defaults["dllm_length_penalty"], 10.0)
        self.assertEqual(defaults["dllm_length_penalty_start"], 128)
        self.assertEqual(defaults["dllm_think_end_token_id"], 11)
        self.assertEqual(algo._model_pad_id, 10)


if __name__ == "__main__":
    import unittest

    unittest.main()
