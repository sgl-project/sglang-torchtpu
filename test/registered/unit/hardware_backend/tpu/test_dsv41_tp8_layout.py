# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the DSV4.1 TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT; attention TP8
with no DP attention). The policy predicate, the attention backend's gate, the 8-way sink slices, and the compile policy's
per-rank compile, all inert with the switch off."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu import attn_tp_runtime
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import attention_tp, compile_policy

WORLD = 8
CFG = SimpleNamespace(num_attention_heads=64, o_groups=8, num_key_value_heads=1)


def _par(**changes):
    values = dict(
        attn_tp_size=WORLD,
        tp_size=WORLD,
        attn_dp_size=1,
        attn_dp_enabled=False,
        pp_size=1,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def _layout(stack, *, on=True, parallel=None, dsv41=True):
    """Enter the TP8 switch, a parallel namespace and the served-model answer."""
    stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(on))
    stack.enter_context(
        mock.patch.object(attn_tp_runtime, "_parallel", return_value=parallel or _par())
    )
    stack.enter_context(
        mock.patch.object(attn_tp_runtime, "_serves_dsv41", return_value=dsv41)
    )


class TestTp8LayoutPolicy(CustomTestCase):
    def test_off_by_default_reads_nothing(self):
        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.get())
        with mock.patch.object(
            attn_tp_runtime, "_parallel", side_effect=AssertionError
        ):
            self.assertFalse(attn_tp_runtime.dsv41_tp8_layout_enabled())

    def test_enabled_only_in_its_layout(self):
        cases = {
            "tp8 dp1": (dict(), True),
            "DP attention": (dict(attn_dp_enabled=True), False),
            "attn_dp 4 x attn_tp 2": (dict(attn_tp_size=2, attn_dp_size=4), False),
            "tp16": (dict(attn_tp_size=16, tp_size=16), False),
            "attn_tp 8 under tp16": (dict(tp_size=16, attn_dp_size=2), False),
            "pp 2": (dict(pp_size=2), False),
            "dp 2 (data-parallel replicas)": (dict(dp_size=2), False),
        }
        for name, (changes, want) in cases.items():
            with self.subTest(name), ExitStack() as stack:
                _layout(stack, parallel=_par(**changes))
                self.assertEqual(attn_tp_runtime.dsv41_tp8_layout_enabled(), want)
        with ExitStack() as stack:
            _layout(stack, dsv41=False)
            self.assertFalse(attn_tp_runtime.dsv41_tp8_layout_enabled())


class TestTp8LayoutGate(CustomTestCase):
    def _check(
        self, *, dspark=False, vocab=True, gathered=False, parallel=None, engram="off"
    ):
        with ExitStack() as stack:
            _layout(stack, parallel=parallel)
            stack.enter_context(
                tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(vocab)
            )
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(engram))
            stack.enter_context(
                mock.patch(
                    "sglang.srt.layers.dp_attention.require_gathered_buffer",
                    return_value=gathered,
                )
            )
            attention_tp.check_attention_tp(CFG, parallel or _par(), dspark=dspark)

    def test_input_scattering_refused(self):
        with self.assertRaisesRegex(ValueError, "input-scattered"):
            self._check(parallel=_par(enable_attn_tp_input_scattered=True))

    def test_tp8_admits_eight_local_heads(self):
        self._check()

    def test_tp8_admits_engram_hbm(self):
        self._check(engram="all")

    def test_switch_off_keeps_the_refusal(self):
        with ExitStack() as stack:
            _layout(stack, on=False)
            with self.assertRaisesRegex(NotImplementedError, "TP8 layout"):
                attention_tp.check_attention_tp(CFG, _par())

    def _check_dspark(self, *, sync="init", deterministic=False, **flags):
        from sglang.srt.environ import envs as srt_envs

        with ExitStack() as stack:
            stack.enter_context(srt_envs.SGLANG_SPEC_TP_SYNC.override(sync))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.override(deterministic)
            )
            for name in ("DRAFT_FUSED_OPROJ", "MARKOV_LIVE_ROWS"):
                env = getattr(tpu_envs, "SGLANG_TPU_DSV41_" + name)
                stack.enter_context(env.override(flags.get(name.lower(), False)))
            self._check(dspark=True)

    def test_dspark_needs_the_group_sampling_sync(self):
        # Default "init" covers DSPARK_MEM only: the first token could differ.
        with self.assertRaisesRegex(ValueError, "TP8 layout with DSpark.*spec-target"):
            self._check_dspark()
        self._check_dspark(sync="rng")
        self._check_dspark(deterministic=True)

    def test_dspark_refuses_the_pair_only_draft_options(self):
        for flag in ("draft_fused_oproj", "markov_live_rows"):
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(NotImplementedError, flag.upper()):
                    self._check_dspark(deterministic=True, **{flag: True})

    def test_drafts_stay_greedy(self):
        """Without DP attention the spec worker samples drafts, except under the
        TP8 layout: the DSpark Markov head has no sampled-block path."""
        from sglang_tpu.experimental.speculative.base_spec_worker import (
            drafts_sample,
        )

        with ExitStack() as stack:
            _layout(stack)
            self.assertFalse(drafts_sample(False))
        with ExitStack() as stack:
            _layout(stack, on=False)
            self.assertTrue(drafts_sample(False))
            self.assertFalse(drafts_sample(True))

    def test_requests_need_no_alignment(self):
        with ExitStack() as stack:
            _layout(stack)
            self.assertEqual(attn_tp_runtime.attn_tp_request_align(), 1)
        with ExitStack() as stack:
            _layout(stack, on=False)
            self.assertEqual(attn_tp_runtime.attn_tp_request_align(), WORLD)

    def test_vocab_parallel_head_required(self):
        with self.assertRaisesRegex(ValueError, "VOCAB_PARALLEL_HEAD"):
            self._check(vocab=False)

    def test_scattered_rows_refused(self):
        with self.assertRaisesRegex(ValueError, "replicates the rows"):
            self._check(gathered=True)

    def test_kv_heads_must_be_one(self):
        cfg = SimpleNamespace(num_attention_heads=64, o_groups=8, num_key_value_heads=8)
        with ExitStack() as stack:
            _layout(stack)
            with self.assertRaisesRegex(ValueError, "single MQA KV head"):
                attention_tp.check_attention_tp(cfg, _par())


class _Mqa(torch.nn.Module):
    def __init__(self, rank, heads=64):
        super().__init__()
        self.attn_tp_rank = rank
        self.attn_tp_size = WORLD
        self.n_heads = heads
        self.n_local_heads = heads // WORLD
        self.attn_sink = torch.nn.Parameter(
            torch.arange(heads, dtype=torch.float32), requires_grad=False
        )


class TestTp8Sinks(CustomTestCase):
    def test_each_rank_binds_its_eight_heads(self):
        from sglang.srt.models import deepseek_v4

        for rank in range(WORLD):
            module = _Mqa(rank)
            model = torch.nn.Sequential(module)
            with (
                ExitStack() as stack,
                mock.patch.object(deepseek_v4, "MqaAttentionBase", _Mqa),
            ):
                _layout(stack)
                self.assertEqual(attention_tp.bind_local_attn_sinks(model), 1)
            sink = module._attn_sink_local
            self.assertEqual(tuple(sink.shape), (64,))
            want = torch.zeros(64)
            want[:8] = torch.arange(rank * 8, rank * 8 + 8, dtype=torch.float32)
            torch.testing.assert_close(sink, want, rtol=0, atol=0)

    def test_switch_off_binds_nothing(self):
        with ExitStack() as stack:
            _layout(stack, on=False)
            self.assertEqual(
                attention_tp.bind_local_attn_sinks(torch.nn.Sequential(_Mqa(0))), 0
            )


class TestTp8Hooks(CustomTestCase):
    def test_tp8_registers_the_sink_refresh_only(self):
        with tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(True):
            targets = [spec[0] for spec in attention_tp.hook_specs()]
        self.assertEqual(len(targets), 1)
        self.assertTrue(targets[0].endswith("_model_load_weights_direct"))
        with tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(False):
            self.assertEqual(attention_tp.hook_specs(), [])


class TestTp8CompilePolicy(CustomTestCase):
    def setUp(self):
        compile_policy._TP8_PER_RANK_LOGGED.clear()

    def test_per_rank_compile_only_in_the_layout(self):
        with ExitStack() as stack:
            _layout(stack)
            self.assertTrue(compile_policy._tp8_layout_compiles_per_rank())
        with ExitStack() as stack:
            _layout(stack, on=False)
            self.assertFalse(compile_policy._tp8_layout_compiles_per_rank())

    def _policy(self, scattered=False):
        p = object.__new__(compile_policy.DeepseekV4DecoderTpuCompilePolicy)
        p.is_v41 = True
        sharded = SimpleNamespace(tp_size=WORLD)
        p.model_runner = SimpleNamespace(
            device="cpu",
            model=SimpleNamespace(get_input_embeddings=lambda: sharded),
            server_args=SimpleNamespace(enable_attn_tp_input_scattered=scattered),
        )
        return p

    def _install_check(self, policy, on=True):
        from sglang.srt.layers import dp_attention

        par = SimpleNamespace(enable_attn_tp_input_scattered=False)
        with ExitStack() as stack:
            _layout(stack, on=on)
            stack.enter_context(mock.patch.object(dp_attention, "_RANK_TENSORS", {}))
            init = stack.enter_context(
                mock.patch.object(dp_attention, "_init_rank_tensors")
            )
            stack.enter_context(
                mock.patch.object(compile_policy, "get_parallel", return_value=par)
            )
            policy._check_attention_tp()
        return init

    def test_sharded_embedding_is_fine_and_scattering_refused(self):
        # The 8-way embedding stays in graph; the rank tensors are lifted eagerly.
        init = self._install_check(self._policy())
        init.assert_called_once_with(torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "input-scattered"):
            self._install_check(self._policy(scattered=True))

    def test_install_check_inert_off_the_layout(self):
        init = self._install_check(self._policy(scattered=True), on=False)
        init.assert_not_called()


if __name__ == "__main__":
    unittest.main()
