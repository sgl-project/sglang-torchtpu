# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the DSV4.1 attention backend's attention-TP gate. attn_tp 1 passes;
attn_tp > 1 needs the TP8 layout and whole CSA2-sized local heads, then meets
the refusals of the paths that read a rank as a Python int (TBO prefill, a MoE
a2a backend, elastic EP)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attn_tp_runtime
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_tp

CFG = SimpleNamespace(num_attention_heads=64, o_groups=8, num_key_value_heads=1)


def _par(attn_tp):
    return SimpleNamespace(attn_tp_size=attn_tp)


def _tp8(stack, enabled=True):
    """The TP8 layout predicate, with what its own check reads satisfied."""
    stack.enter_context(
        mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=enabled
        )
    )
    stack.enter_context(
        tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(True)
    )
    stack.enter_context(
        mock.patch(
            "sglang.srt.layers.dp_attention.require_gathered_buffer",
            return_value=False,
        )
    )


class TestAttentionTpGate(CustomTestCase):
    def test_tp1_passes_untouched(self):
        with mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", side_effect=AssertionError
        ):
            attention_tp.check_attention_tp(CFG, _par(1))  # never asks the policy

    def test_needs_the_policy(self):
        with ExitStack() as stack:
            _tp8(stack, enabled=False)
            with self.assertRaisesRegex(NotImplementedError, "TP8 layout"):
                attention_tp.check_attention_tp(CFG, _par(8))

    def test_shape_rules(self):
        bad = [
            SimpleNamespace(num_attention_heads=60, o_groups=8, num_key_value_heads=1),
            SimpleNamespace(num_attention_heads=64, o_groups=4, num_key_value_heads=1),
            SimpleNamespace(num_attention_heads=32, o_groups=8, num_key_value_heads=1),
            SimpleNamespace(num_attention_heads=64, o_groups=8, num_key_value_heads=2),
        ]
        with ExitStack() as stack:
            _tp8(stack)
            for cfg in bad:
                with self.assertRaises(ValueError, msg=str(cfg)):
                    attention_tp.check_attention_tp(cfg, _par(8))

    def test_enabled_tp8_passes(self):
        with ExitStack() as stack:
            _tp8(stack)
            attention_tp.check_attention_tp(CFG, _par(8))  # no DSpark

    def test_two_batch_overlap_refused(self):
        with ExitStack() as stack:
            _tp8(stack)
            stack.enter_context(
                mock.patch(
                    "sglang.srt.layers.moe.utils.is_tbo_enabled", return_value=True
                )
            )
            with self.assertRaisesRegex(NotImplementedError, "two-batch-overlap"):
                attention_tp.check_attention_tp(CFG, _par(8))

    def test_rank_indexed_moe_paths_refused(self):
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        def check(a2a=MoeA2ABackend.NONE, elastic=None):
            with ExitStack() as stack:
                _tp8(stack)
                stack.enter_context(
                    mock.patch(
                        "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                        return_value=a2a,
                    )
                )
                stack.enter_context(
                    mock.patch(
                        "sglang.srt.runtime_context.get_server_args",
                        return_value=mock.Mock(elastic_ep_backend=elastic),
                    )
                )
                attention_tp.check_attention_tp(CFG, _par(8))

        check()  # no a2a backend, no elastic EP: passes
        with self.assertRaisesRegex(NotImplementedError, "moe-a2a-backend"):
            check(a2a=MoeA2ABackend.DEEPEP)
        with self.assertRaisesRegex(NotImplementedError, "elastic EP"):
            check(elastic="mooncake")

    def test_dspark_needs_the_group_sampling_sync(self):
        from sglang.srt.environ import envs as srt_envs

        with ExitStack() as stack:
            _tp8(stack)
            with srt_envs.SGLANG_SPEC_TP_SYNC.override("init"):
                with self.assertRaisesRegex(ValueError, "SGLANG_SPEC_TP_SYNC=rng"):
                    attention_tp.check_attention_tp(CFG, _par(8), dspark=True)
            with srt_envs.SGLANG_SPEC_TP_SYNC.override("rng"):
                attention_tp.check_attention_tp(CFG, _par(8), dspark=True)


if __name__ == "__main__":
    unittest.main()
