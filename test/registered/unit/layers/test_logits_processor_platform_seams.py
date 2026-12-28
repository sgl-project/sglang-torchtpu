"""LogitsProcessor seams a platform or sampling backend fills in: the eager
LM-head row bucket (SRTPlatform.get_lm_head_row_bucket_fn) and the distributed
top-k backend (register_distributed_top_k_backend). Fake, non-TPU providers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt import platforms
from sglang.srt.layers import logits_processor as lp_module
from sglang.srt.layers.logits_processor import (
    DistributedTopKBackend,
    LogitsProcessor,
)
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.platforms.interface import SRTPlatform
from sglang.test.test_utils import CustomTestCase


def _bucket_to_8(rows: int) -> int:
    return 8 * max(1, -(-rows // 8))


class _BucketingPlatform(SRTPlatform):
    def get_lm_head_row_bucket_fn(self):
        return _bucket_to_8


class _FakeTopK(DistributedTopKBackend):
    def __init__(self):
        self.prepared = []
        self.merged = []

    def prepare(self, logits_processor):
        self.prepared.append(logits_processor)

    def select_logits_output_mode(self, forward_batch, model):
        return LogitsOutputMode.DISTRIBUTED_TOP_K

    def candidate_width(self, logits_processor, lm_head):
        return 4

    def top_k(self, local_logits, lm_head, k, *, group):
        self.merged.append((local_logits.clone(), group))
        return torch.topk(local_logits, k)


def _build_processor(*, platform, sampling_backend, backends, **kwargs):
    execution = SimpleNamespace(
        features=SimpleNamespace(
            enable_fp32_lm_head=False,
            enable_mis=False,
            aux_hidden_state_capture=None,
            return_aux_hidden_state_layer_ids=None,
        ),
        deterministic=SimpleNamespace(rl_on_policy_target=None),
        kernel=SimpleNamespace(sampling_backend=sampling_backend),
    )
    parallel = SimpleNamespace(
        enable_dp_lm_head=False,
        enable_tp_lm_head_all_to_all=False,
        tp_size=1,
        attn_dp_size=1,
        tp_group=SimpleNamespace(cpu_group=None),
    )
    with (
        patch.object(platforms, "current_platform", platform),
        patch.dict(lp_module._DISTRIBUTED_TOP_K_BACKENDS, backends, clear=True),
        patch.object(lp_module, "get_exec", return_value=execution),
        patch.object(lp_module, "get_parallel", return_value=parallel),
        patch.object(
            lp_module.triton_symm_mem_ag, "recommended_max_tokens", return_value=128
        ),
        patch.object(
            lp_module.triton_symm_mem_ag, "MultimemAllGatherer", return_value=object()
        ),
    ):
        return LogitsProcessor(SimpleNamespace(vocab_size=32), **kwargs)


def _record_lm_head_rows(test):
    seen = []
    original = LogitsProcessor._compute_lm_head_rows

    def record(self_, hidden_states, head, bias=None, *, out=None):
        seen.append(hidden_states.shape[0])
        return original(self_, hidden_states, head, bias, out=out)

    patcher = patch.object(LogitsProcessor, "_compute_lm_head_rows", record)
    patcher.start()
    test.addCleanup(patcher.stop)
    return seen


class TestDistributedTopKBackendResolution(CustomTestCase):
    def test_backend_follows_the_sampling_backend_and_full_logits_opt_out(self):
        backend = _FakeTopK()
        for sampling_backend, full_logits, expected in (
            ("fake", False, backend),
            ("fake", True, None),
            ("pytorch", False, None),
        ):
            with self.subTest(backend=sampling_backend, full_logits=full_logits):
                backend.prepared.clear()
                processor = _build_processor(
                    platform=SRTPlatform(),
                    sampling_backend=sampling_backend,
                    backends={"fake": backend},
                    requires_full_next_token_logits=full_logits,
                )
                self.assertIs(processor.distributed_top_k_backend, expected)
                self.assertEqual(
                    backend.prepared, [processor] if expected is not None else []
                )

    def test_merge_scales_before_and_softcaps_after_the_backend(self):
        backend = _FakeTopK()
        processor = _build_processor(
            platform=SRTPlatform(),
            sampling_backend="fake",
            backends={"fake": backend},
            logit_scale=2.0,
        )
        processor.final_logit_softcapping = 3.0
        torch.manual_seed(0)
        hidden = torch.randn(3, 16)
        lm_head = SimpleNamespace(weight=torch.randn(32, 16))
        group = object()

        with patch.object(
            lp_module,
            "get_parallel",
            return_value=SimpleNamespace(tp_group=group, attn_tp_group=None),
        ):
            values, ids = processor._get_distributed_top_k(hidden, lm_head, 4)

        local, merged_group = backend.merged[0]
        self.assertIs(merged_group, group)
        torch.testing.assert_close(local, 2.0 * (hidden @ lm_head.weight.T))
        expected_values, expected_ids = torch.topk(local, 4)
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(values, 3.0 * torch.tanh(expected_values / 3.0))

    def test_runner_sets_the_output_mode_only_with_a_backend(self):
        batch = SimpleNamespace(logits_output_mode=LogitsOutputMode.FULL_VOCAB)
        runner = object.__new__(EagerRunner)
        runner.model_runner = SimpleNamespace(model=object())

        runner._distributed_top_k_backend = None
        runner._set_logits_output_mode(batch)
        self.assertIs(batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)

        runner._distributed_top_k_backend = _FakeTopK()
        runner._set_logits_output_mode(batch)
        self.assertIs(batch.logits_output_mode, LogitsOutputMode.DISTRIBUTED_TOP_K)


class TestLmHeadRowBucket(CustomTestCase):
    """Rows run at the platform's bucket outside torch.compile; the caller still
    gets its own row count back."""

    def setUp(self):
        torch.manual_seed(1)
        self.hidden = torch.randn(5, 16)
        self.lm_head = SimpleNamespace(weight=torch.randn(32, 16))
        self.seen = _record_lm_head_rows(self)

    def _processor(self, platform):
        processor = _build_processor(
            platform=platform, sampling_backend="pytorch", backends={}
        )
        processor.final_logit_softcapping = 30.0
        return processor

    def test_lm_head_runs_at_the_bucket_and_slices_back(self):
        logits = self._processor(_BucketingPlatform())._compute_lm_head(
            self.hidden, self.lm_head
        )
        unbucketed = self._processor(SRTPlatform())._compute_lm_head(
            self.hidden, self.lm_head
        )

        self.assertEqual(self.seen, [8, 5])
        torch.testing.assert_close(logits, self.hidden @ self.lm_head.weight.T)
        torch.testing.assert_close(unbucketed, logits)

    def test_a_traced_graph_keeps_its_own_row_count(self):
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            logits = self._processor(_BucketingPlatform())._compute_lm_head(
                self.hidden, self.lm_head
            )

        self.assertEqual(self.seen, [5])
        self.assertEqual(tuple(logits.shape), (5, 32))

    def test_get_logits_pads_through_the_softcap_and_slices_back(self):
        processor = self._processor(_BucketingPlatform())
        metadata = SimpleNamespace(
            next_token_logits_buffer=None, forward_mode=ForwardMode.DECODE
        )
        scoped = MagicMock()
        with (
            # The torch softcap; the fused one is a Triton kernel.
            patch.object(lp_module, "_is_cpu", True),
            patch.object(lp_module, "get_forward", return_value=scoped),
            patch.object(
                lp_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=1, attn_dp_size=1),
            ),
            patch.object(
                LogitsProcessor,
                "_gather_dp_attn_hidden_states",
                lambda self_, h, m: (h, h),
            ),
        ):
            logits = processor._get_logits(self.hidden, self.lm_head, metadata)

        self.assertEqual(self.seen, [8])
        expected = 30.0 * torch.tanh((self.hidden @ self.lm_head.weight.T) / 30.0)
        torch.testing.assert_close(logits, expected)


if __name__ == "__main__":
    unittest.main()
