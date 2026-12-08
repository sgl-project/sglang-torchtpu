"""DSV4.1 attention-TP runtime policy: the served-model answer and the TP8
layout's request/row alignment (none: every rank holds every row)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang_tpu import attn_tp_runtime
from sglang_tpu.attn_tp_runtime import attn_tp_request_align
from sglang_tpu.envs import envs as tpu_envs


@contextlib.contextmanager
def _tp8_on(dsv41=True):
    """The TP8 switch, a DSV4.1 target and plain TP8 (no DP attention)."""
    par = SimpleNamespace(
        attn_tp_size=8,
        tp_size=8,
        attn_dp_size=1,
        dp_size=1,
        attn_dp_enabled=False,
        pp_size=1,
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(True),
        patch.object(attn_tp_runtime, "_serves_dsv41", return_value=dsv41),
        patch.object(attn_tp_runtime, "_parallel", return_value=par),
    ):
        yield


class TestAttnTpRequestAlign(unittest.TestCase):
    def test_off_the_layout_keeps_attn_tp_alignment(self):
        self.assertEqual(attn_tp_request_align(2), 2)
        self.assertEqual(attn_tp_request_align(8), 8)
        self.assertEqual(attn_tp_request_align(1), 1)
        with _tp8_on(dsv41=False):
            self.assertEqual(attn_tp_request_align(8), 8)

    def test_tp8_layout_aligns_nothing(self):
        with _tp8_on():
            self.assertEqual(attn_tp_request_align(8), 1)
            self.assertEqual(attn_tp_request_align(), 1)
            # Another attention-TP size is not the layout's.
            self.assertEqual(attn_tp_request_align(4), 4)


class TestServesDsv41(unittest.TestCase):
    def _serves(self, archs, model_type):
        cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=archs, model_type=model_type)
        )
        attn_tp_runtime._serves_dsv41.cache_clear()
        try:
            with (
                patch(
                    "sglang.srt.arg_groups.model_override_base.model_config_of",
                    return_value=cfg,
                ),
                patch("sglang.srt.runtime_context.get_server_args", return_value=None),
            ):
                return attn_tp_runtime._serves_dsv41()
        finally:
            attn_tp_runtime._serves_dsv41.cache_clear()

    def test_v41_only(self):
        self.assertTrue(self._serves(["DeepseekV4ForCausalLM"], "deepseek_v41"))
        # DeepSeek-V4.0 shares the architecture name: not V4.1.
        self.assertFalse(self._serves(["DeepseekV4ForCausalLM"], "deepseek_v4"))
        self.assertFalse(self._serves(["Glm4MoeForCausalLM"], "deepseek_v41"))

    @staticmethod
    def _model(model_type="deepseek_v41"):
        return SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV4ForCausalLM"], model_type=model_type
            )
        )

    def test_failed_model_lookup_is_not_cached(self):
        attn_tp_runtime._serves_dsv41.cache_clear()
        try:
            with patch(
                "sglang.srt.runtime_context.get_server_args",
                side_effect=RuntimeError("not published"),
            ):
                self.assertFalse(attn_tp_runtime._serves_dsv41())
            cfg = SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v41"
                )
            )
            with (
                patch(
                    "sglang.srt.arg_groups.model_override_base.model_config_of",
                    return_value=cfg,
                ),
                patch("sglang.srt.runtime_context.get_server_args", return_value=None),
            ):
                self.assertTrue(attn_tp_runtime._serves_dsv41())  # not stuck at False
        finally:
            attn_tp_runtime._serves_dsv41.cache_clear()

    def test_resolved_lookup_is_cached(self):
        attn_tp_runtime._serves_dsv41.cache_clear()
        try:
            with (
                patch(
                    "sglang.srt.arg_groups.model_override_base.model_config_of",
                    return_value=self._model(),
                ) as lookup,
                patch("sglang.srt.runtime_context.get_server_args", return_value=None),
            ):
                self.assertTrue(attn_tp_runtime._serves_dsv41())
                self.assertTrue(attn_tp_runtime._serves_dsv41())
            self.assertEqual(lookup.call_count, 1)
            # An unloaded config (hf_config None) is not cached as False.
            attn_tp_runtime._serves_dsv41.cache_clear()
            with (
                patch(
                    "sglang.srt.arg_groups.model_override_base.model_config_of",
                    return_value=SimpleNamespace(hf_config=None),
                ),
                patch("sglang.srt.runtime_context.get_server_args", return_value=None),
            ):
                self.assertFalse(attn_tp_runtime._serves_dsv41())
            self.assertIsNone(attn_tp_runtime._SERVES_DSV41)
        finally:
            attn_tp_runtime._serves_dsv41.cache_clear()

    def test_republished_engine_is_asked_again(self):
        """One process may re-publish a new engine's args (last-publish-wins):
        a V4.0 answer must not stick to the V4.1 engine that follows (a cached
        False padded to 2 under a grid reconciled to 1)."""
        attn_tp_runtime._serves_dsv41.cache_clear()
        try:
            for model_type, expect in (("deepseek_v4", False), ("deepseek_v41", True)):
                with (
                    patch(
                        "sglang.srt.arg_groups.model_override_base.model_config_of",
                        return_value=self._model(model_type),
                    ),
                    patch(
                        "sglang.srt.runtime_context.get_server_args",
                        return_value=SimpleNamespace(model=model_type),
                    ),
                ):
                    self.assertEqual(attn_tp_runtime._serves_dsv41(), expect)
        finally:
            attn_tp_runtime._serves_dsv41.cache_clear()


if __name__ == "__main__":
    unittest.main()
