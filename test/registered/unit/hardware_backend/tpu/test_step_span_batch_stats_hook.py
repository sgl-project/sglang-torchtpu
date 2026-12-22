"""CPU tests for the step-span batch-composition stats hook."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import sys
import types
import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability import profile_utils as profile_utils_mod
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.nvtx_utils import profile_range
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import profile_batch_stats
from sglang_tpu.compilation.bucketer import PowerBucketer
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks import step_span_batch_stats as hook_mod
from sglang_tpu.hooks import step_span_request_ids as req_id_hook_mod

_TARGET = "sglang.srt.observability.profile_utils.build_step_span_name"


@contextlib.contextmanager
def _applied_step_span_hook(*extra_importers: types.ModuleType):
    """Apply the AFTER hook through HookRegistry and restore bindings after."""
    original = profile_utils_mod.build_step_span_name
    saved_hooks = dict(HookRegistry._hooks)
    saved_patched = set(HookRegistry._patched)
    HookRegistry.reset()
    try:
        HookRegistry.register(
            _TARGET, hook_mod.append_batch_stats_to_step_span, HookType.AFTER
        )
        HookRegistry.apply_hooks()
        yield original
    finally:
        profile_utils_mod.build_step_span_name = original
        for mod in extra_importers:
            mod.build_step_span_name = original
        HookRegistry.reset()
        HookRegistry._hooks.update(saved_hooks)
        HookRegistry._patched.update(saved_patched)


class TestStepSpanBatchStatsHook(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_parallel().override(attn_dp_enabled=False))
        profile_batch_stats.set_target_compile_policy(None)
        profile_batch_stats.clear_active_steps()
        self.addCleanup(profile_batch_stats.set_target_compile_policy, None)
        self.addCleanup(profile_batch_stats.clear_active_steps)

    def test_hook_registered_in_tpu_hooks(self):
        self.assertIn(
            (_TARGET, hook_mod.append_batch_stats_to_step_span, HookType.AFTER),
            HOOKS,
        )

    @parameterized.expand(
        [
            (
                "req_ids_then_batch_stats",
                (
                    req_id_hook_mod.append_request_ids_to_step_span,
                    hook_mod.append_batch_stats_to_step_span,
                ),
            ),
            (
                "batch_stats_then_req_ids",
                (
                    hook_mod.append_batch_stats_to_step_span,
                    req_id_hook_mod.append_request_ids_to_step_span,
                ),
            ),
        ]
    )
    def test_request_id_and_batch_stats_hooks_compose(self, _name, order):
        """#2465 and #2479 hooks emit distinct keys (`num_rids` vs `num_reqs`)
        and merge cleanly into one trailing `#...#` block in either order.
        """
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=3,
            seq_lens_cpu=torch.tensor([32, 16, 48]),
            spec_info=None,
            rids=["r1", None, "r2"],
        )
        profile_batch_stats.enqueue_active_step(7)
        with patch.object(torch.autograd, "_profiler_enabled", return_value=True):
            span = "step[DECODE bs=3]"
            for fn in order:
                span = fn(span, batch, forward_id=99)
        self.assertEqual(span.count("#"), 2)
        kv = dict(entry.split("=", 1) for entry in span.split("#")[1].split(","))
        self.assertEqual(kv["num_rids"], "2")
        self.assertEqual(kv["num_reqs"], "3")
        self.assertEqual(kv["request_id1"], "r1")
        self.assertEqual(kv["request_id2"], "r2")
        self.assertEqual(kv["phase"], "DECODE_ONLY")
        self.assertEqual(kv["batch_id"], "7")

    @parameterized.expand(
        [
            (
                "extend",
                dict(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=2,
                    extend_num_tokens=20,
                    extend_prefix_lens_cpu=[4, 12],
                    extend_seq_lens_cpu=[10, 10],
                    spec_info=None,
                ),
                dict(
                    phase="PREFILL_ONLY",
                    num_reqs=2,
                    num_prefill_tokens=20,
                    num_decode_tokens=0,
                    total_num_scheduled_tokens=20,
                    padded_total_num_scheduled_tokens=32,
                    min_kv_len=14,
                ),
            ),
            (
                "decode",
                dict(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=3,
                    seq_lens_cpu=torch.tensor([32, 16, 48]),
                    spec_info=None,
                ),
                dict(
                    phase="DECODE_ONLY",
                    num_reqs=3,
                    num_prefill_tokens=0,
                    num_decode_tokens=3,
                    total_num_scheduled_tokens=3,
                    padded_total_num_scheduled_tokens=4,
                    min_kv_len=16,
                ),
            ),
            (
                "mixed",
                dict(
                    forward_mode=ForwardMode.MIXED,
                    batch_size=3,
                    seq_lens_cpu=torch.tensor([100]),
                    prefix_lens=torch.tensor([90, 5, 20]),
                    extend_lens=torch.tensor([10, 1, 1]),
                    spec_info=None,
                ),
                dict(
                    phase="MIXED",
                    num_reqs=3,
                    num_prefill_tokens=10,
                    num_decode_tokens=2,
                    total_num_scheduled_tokens=12,
                    padded_total_num_scheduled_tokens=16,
                    min_kv_len=6,
                ),
            ),
            (
                "target_verify_padded_with_live_seq_lens",
                dict(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=8,
                    seq_lens_cpu=torch.tensor([32, 20, 48, 0, 0, 0, 0, 0]),
                    spec_info=types.SimpleNamespace(
                        num_tokens_per_req=-1,
                        draft_token_num=4,
                        live_seq_lens_cpu=torch.tensor([32, 20, 48]),
                    ),
                ),
                dict(
                    phase="DECODE_ONLY",
                    num_reqs=3,
                    num_prefill_tokens=0,
                    num_decode_tokens=12,
                    total_num_scheduled_tokens=12,
                    padded_total_num_scheduled_tokens=32,
                    min_kv_len=20,
                ),
            ),
            (
                "target_verify_padded_without_live_seq_lens",
                dict(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=8,
                    seq_lens_cpu=torch.tensor([32, 20, 0, 0, 0, 0, 0, 0]),
                    spec_info=types.SimpleNamespace(num_tokens_per_req=4),
                ),
                dict(
                    phase="DECODE_ONLY",
                    num_reqs=2,
                    num_prefill_tokens=0,
                    num_decode_tokens=8,
                    total_num_scheduled_tokens=8,
                    padded_total_num_scheduled_tokens=32,
                    min_kv_len=20,
                ),
            ),
        ]
    )
    def test_batch_composition_stats_by_mode(self, _name, batch_fields, expected):
        policy = types.SimpleNamespace(
            t_bucketer=PowerBucketer("t", min_val=16, max_val=256),
            b_bucketer=PowerBucketer("b", min_val=1, max_val=64),
            extend_bs=8,
        )
        profile_batch_stats.set_target_compile_policy(policy)
        stats = profile_batch_stats.get_batch_composition_stats(
            types.SimpleNamespace(**batch_fields), batch_id=1
        )
        for key, val in expected.items():
            self.assertEqual(stats[key], val, msg=f"mismatch on {key}")

    def test_dp_attention_spec_verify_prefers_global_num_tokens_cpu(self):
        policy = types.SimpleNamespace(
            t_bucketer=PowerBucketer("t", min_val=16, max_val=256),
            b_bucketer=PowerBucketer("b", min_val=1, max_val=64),
            extend_bs=8,
        )
        profile_batch_stats.set_target_compile_policy(policy)
        # DP=2, verify width=4: global_num_tokens_cpu is already scaled [8, 32],
        # while original_global_num_tokens_cpu is unscaled [2, 8].
        verify_batch = types.SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=8,
            seq_lens_cpu=torch.tensor([20, 32, 0, 0, 0, 0, 0, 0]),
            global_num_tokens_cpu=[8, 32],
            original_global_num_tokens_cpu=[2, 8],
            spec_info=types.SimpleNamespace(
                num_tokens_per_req=4,
                live_seq_lens_cpu=torch.tensor([20, 32]),
            ),
        )
        with patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled", return_value=True
        ):
            stats = profile_batch_stats.get_batch_composition_stats(verify_batch)
        self.assertEqual(stats["padded_total_num_scheduled_tokens"], 32)
        self.assertEqual(stats["min_kv_len"], 20)

    def test_non_cpu_tensor_is_ignored_without_d2h(self):
        meta_tensor = torch.empty(2, device="meta")
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            seq_lens_cpu=meta_tensor,
        )
        stats = profile_batch_stats.get_batch_composition_stats(batch, batch_id=5)
        self.assertEqual(stats["min_kv_len"], 0)
        self.assertEqual(stats["phase"], "DECODE_ONLY")

    def test_step_span_records_batch_stats_with_cpu_profiler(self):
        policy = types.SimpleNamespace(
            t_bucketer=PowerBucketer("t", min_val=16, max_val=256),
            b_bucketer=PowerBucketer("b", min_val=1, max_val=64),
            extend_bs=8,
        )
        profile_batch_stats.set_target_compile_policy(policy)

        fake_importer = types.ModuleType("_test_fake_batch_stats_importer")
        fake_importer.build_step_span_name = profile_utils_mod.build_step_span_name

        decode_batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=3,
            seq_lens_cpu=torch.tensor([32, 16, 48]),
            spec_info=None,
        )

        with (
            patch.dict(sys.modules, {fake_importer.__name__: fake_importer}),
            _applied_step_span_hook(fake_importer),
        ):
            # Off-profile fast path leaves step[...] untouched.
            self.assertEqual(
                fake_importer.build_step_span_name(
                    decode_batch, detailed_annotations=False, forward_id=7
                ),
                "step[DECODE bs=3]",
            )

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as prof:
                # FIFO queue preserves order even when overlap scheduling queues
                # batch N+1 before batch N enters ModelRunner.forward.
                profile_batch_stats.enqueue_active_step(19)
                profile_batch_stats.enqueue_active_step(20)
                # Draft worker must not consume the target batch_id or annotate.
                with profile_range(
                    fake_importer.build_step_span_name(
                        decode_batch,
                        detailed_annotations=False,
                        is_draft_worker=True,
                        forward_id=99,
                    )
                ):
                    pass
                with profile_range(
                    fake_importer.build_step_span_name(
                        decode_batch,
                        detailed_annotations=False,
                        forward_id=99,
                    )
                ):
                    pass
                with profile_range(
                    fake_importer.build_step_span_name(
                        decode_batch,
                        detailed_annotations=False,
                        forward_id=99,
                    )
                ):
                    pass
                # Non-scheduler-sourced capture (empty queue) omits batch_id
                # instead of mixing ModelRunner.forward_pass_id.
                with profile_range(
                    fake_importer.build_step_span_name(
                        decode_batch,
                        detailed_annotations=False,
                        forward_id=42,
                    )
                ):
                    pass

        step_keys = sorted(
            evt.key for evt in prof.key_averages() if evt.key.startswith("step[")
        )
        self.assertEqual(
            step_keys,
            sorted(
                [
                    "step[DRAFT bs=3]",
                    "step[DECODE bs=3]#num_reqs=3,num_prefill_tokens=0,num_decode_tokens=3,phase=DECODE_ONLY,batch_id=19,total_num_scheduled_tokens=3,padded_total_num_scheduled_tokens=4,min_kv_length=16#",
                    "step[DECODE bs=3]#num_reqs=3,num_prefill_tokens=0,num_decode_tokens=3,phase=DECODE_ONLY,batch_id=20,total_num_scheduled_tokens=3,padded_total_num_scheduled_tokens=4,min_kv_length=16#",
                    "step[DECODE bs=3]#num_reqs=3,num_prefill_tokens=0,num_decode_tokens=3,phase=DECODE_ONLY,total_num_scheduled_tokens=3,padded_total_num_scheduled_tokens=4,min_kv_length=16#",
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
