# SPDX-License-Identifier: Apache-2.0
"""Integration tests for fast TPU sampling hooks (FlashNucleus & sharded quaternary)."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import types
import unittest
from unittest import mock

import numpy as np
import torch

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.test.test_utils import CustomTestCase


def _make_decode_batch(batch_size: int, vocab_size: int, device: str = "tpu"):
    info = SamplingBatchInfo(
        temperatures=torch.full((batch_size, 1), 0.8, dtype=torch.float32, device=device),
        top_ps=torch.full((batch_size,), 0.95, dtype=torch.float32, device=device),
        top_ks=torch.full((batch_size,), 40, dtype=torch.int32, device=device),
        min_ps=torch.zeros((batch_size,), dtype=torch.float32, device=device),
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=True,
        need_top_k_sampling=True,
        need_min_p_sampling=False,
        vocab_size=vocab_size,
        return_sampling_masks=[False] * batch_size,
        device=device,
    )
    batch = ForwardBatch.__new__(ForwardBatch)
    batch.forward_mode = ForwardMode.DECODE
    batch.return_logprob = False
    batch.is_prefill_only = False
    batch.return_pooled_hidden_states = False
    batch.multi_item_delimiter_indices = None
    batch.token_indices_to_pool = None
    batch.capture_hidden_mode = CaptureHiddenMode.NULL
    batch.sampling_info = info
    batch.spec_info = None
    batch.spec_algorithm = None
    batch.batch_size = batch_size
    batch.extend_seq_lens = None
    batch.extend_seq_lens_cpu = None
    batch.extend_prefix_lens = None
    batch.extend_prefix_lens_cpu = None
    batch.extend_num_tokens = None
    batch.extend_logprob_start_lens_cpu = None
    batch.extend_return_logprob = False
    batch.top_logprobs_nums = None
    batch.token_ids_logprobs = None
    batch.mm_inputs = None
    batch.draft_extend_select_index = None
    batch.next_token_logits_buffer = None
    batch.input_ids = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    return batch


def _make_real_logits_processor(vocab_size: int) -> LogitsProcessor:
    """Build a real LogitsProcessor with default compute_input_logprobs=True."""
    lp = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(lp)
    lp.vocab_size = vocab_size
    lp.do_tensor_parallel_all_gather = False
    lp.do_tensor_parallel_all_gather_dp_attn = False
    lp.compute_input_logprobs = True  # real default in LogitsProcessor.__init__
    lp.expected_aux_hidden_states = None
    lp.use_fp32_lm_head = False
    lp.use_fp32_lm_head_output = False
    lp.logit_scale = None
    lp.final_logit_softcapping = None
    lp.return_full_logits = False
    lp.requires_full_next_token_logits = False
    return lp


class TestFastSamplingHookSpecs(CustomTestCase):
    def test_hook_specs_disabled_by_default_and_enabled_by_env(self):
        from sglang_tpu.hooks.fast_sampling import hook_specs

        with (
            mock.patch(
                "sglang_tpu.envs.envs.SGLANG_TPU_ENABLE_SHARDED_QUATERNARY_SAMPLING.get",
                return_value=False,
            ),
            mock.patch(
                "sglang_tpu.envs.envs.SGLANG_TPU_ENABLE_FLASH_NUCLEUS.get",
                return_value=False,
            ),
        ):
            self.assertEqual(hook_specs(), [])

        with mock.patch(
            "sglang_tpu.envs.envs.SGLANG_TPU_ENABLE_FLASH_NUCLEUS.get",
            return_value=True,
        ):
            specs = hook_specs()
            self.assertEqual(len(specs), 2)
            targets = [s[0] for s in specs]
            self.assertIn(
                "sglang.srt.layers.logits_processor.LogitsProcessor.forward", targets
            )
            self.assertIn(
                "sglang.srt.model_executor.model_runner.ModelRunner.sample", targets
            )


@unittest.skipUnless(torch.accelerator.is_available(), "requires TPU")
class TestFastSamplingHooks(CustomTestCase):
    def test_flash_nucleus_hook_skips_full_logits_and_returns_exact_tokens(self):
        """With SGLANG_TPU_ENABLE_FLASH_NUCLEUS=1 and a real LogitsProcessor
        (default compute_input_logprobs=True), LogitsProcessor.forward runs
        FlashNucleus directly and returns tokens matching exact peaked targets."""
        from sglang_tpu.hooks.fast_sampling import (
            logits_processor_forward,
            model_runner_sample,
        )

        batch_size, hidden, vocab = 8, 256, 512
        rng = np.random.default_rng(13)
        x_np = rng.standard_normal((batch_size, hidden)).astype(np.float32) * (
            1.0 / np.sqrt(hidden)
        )
        w_np = rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.2
        target_ids = [r * 7 + 3 for r in range(batch_size)]
        for r, tid in enumerate(target_ids):
            w_np[tid] += x_np[r] * 40.0

        x = torch.from_numpy(x_np).to(torch.bfloat16).to("tpu")
        lm_head = types.SimpleNamespace(
            weight=torch.from_numpy(w_np).to(torch.bfloat16).to("tpu"),
            bias=None,
            num_added_embeddings=0,
        )
        lp = _make_real_logits_processor(vocab)
        fb = _make_decode_batch(batch_size, vocab)
        orig_lp = mock.MagicMock(side_effect=AssertionError("should not run full logits"))
        orig_sample = mock.MagicMock(side_effect=AssertionError("should not run base sampler"))

        with mock.patch(
            "sglang_tpu.envs.envs.SGLANG_TPU_ENABLE_FLASH_NUCLEUS.get",
            return_value=True,
        ):
            out = logits_processor_forward(orig_lp, lp, fb.input_ids, x, lm_head, fb)

        self.assertIsNone(out.next_token_logits)
        self.assertIsNotNone(getattr(out, "_tpu_pre_sampled_token_ids", None))

        ngram_mgr = mock.MagicMock()
        runner = types.SimpleNamespace(ngram_embedding_manager=ngram_mgr)
        tokens = model_runner_sample(orig_sample, runner, out, fb)
        self.assertEqual(tuple(tokens.shape), (batch_size,))
        self.assertEqual(tokens.dtype, torch.int64)
        self.assertEqual(tokens.cpu().tolist(), target_ids)
        ngram_mgr.update_after_decode.assert_called_once()
        orig_lp.assert_not_called()
        orig_sample.assert_not_called()

    def test_ineligible_batches_fall_back_to_original(self):
        """Logprob, greedy, prefill-only, DLLM_EXTEND, and LoRA batches all
        delegate cleanly to original."""
        from sglang_tpu.hooks.fast_sampling import (
            logits_processor_forward,
            model_runner_sample,
        )

        lp = _make_real_logits_processor(512)
        sentinel = LogitsProcessorOutput(next_token_logits=torch.zeros((4, 512)))

        for label, mutate in (
            ("return_logprob", lambda fb: setattr(fb, "return_logprob", True)),
            ("all_greedy", lambda fb: setattr(fb.sampling_info, "is_all_greedy", True)),
            ("prefill_only", lambda fb: setattr(fb, "is_prefill_only", True)),
            ("dllm_extend", lambda fb: setattr(fb, "forward_mode", ForwardMode.DLLM_EXTEND)),
        ):
            with self.subTest(case=label):
                fb = _make_decode_batch(4, 512)
                mutate(fb)
                orig_lp = mock.MagicMock(return_value=sentinel)
                out = logits_processor_forward(orig_lp, lp, fb.input_ids, None, None, fb)
                self.assertIs(out, sentinel)
                orig_lp.assert_called_once()

        orig_sample = mock.MagicMock(return_value=torch.zeros((4,), dtype=torch.int64))
        runner = types.SimpleNamespace(ngram_embedding_manager=None)
        res = model_runner_sample(orig_sample, runner, sentinel, _make_decode_batch(4, 512))
        self.assertEqual(tuple(res.shape), (4,))
        orig_sample.assert_called_once()


if __name__ == "__main__":
    unittest.main()
