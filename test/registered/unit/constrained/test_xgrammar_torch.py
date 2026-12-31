"""CPU unit tests for xgrammar constrained decoding platform dispatch.

Verifies that xgrammar dispatches compiled-platform tensors through the
torch_compile fallback (TPU Mode A & Mode B) while keeping CPU and unsupported
devices unchanged.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt import platforms
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(1.0, "base-a-test-cpu")


class TestXGrammarTpuDispatch(unittest.TestCase):
    def _get_backend_module(self):
        try:
            from sglang.srt.constrained import xgrammar_backend
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"xgrammar backend unavailable: {exc}")
        return xgrammar_backend

    def _call_both(self, mod, logits, mask):
        mod.XGrammarGrammar.apply_vocab_mask(None, logits, mask)
        mod.XGrammarGrammarBackend.apply_vocab_mask(logits, mask)

    def test_compiled_platform_routes_through_torch_compile_fallback(self):
        mod = self._get_backend_module()
        fake_logits = SimpleNamespace(device=SimpleNamespace(type="privateuseone"))
        fake_mask = object()

        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            with (
                self.subTest(platform=platform_cls.__name__),
                patch.object(platforms, "_current_platform", platform_cls()),
                patch.object(mod, "apply_token_bitmask_inplace") as apply_fn,
            ):
                self._call_both(mod, fake_logits, fake_mask)
                self.assertEqual(apply_fn.call_count, 2)
                for call in apply_fn.call_args_list:
                    self.assertEqual(call.args, (fake_logits, fake_mask))
                    self.assertEqual(call.kwargs, {"backend": "torch_compile"})

    def test_cpu_tensors_keep_cpu_backend_even_on_tpu_platform(self):
        mod = self._get_backend_module()
        cpu_logits = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        fake_mask = object()

        with (
            patch.object(platforms, "_current_platform", TpuSRTPlatform()),
            patch.object(mod, "apply_token_bitmask_inplace") as apply_fn,
        ):
            self._call_both(mod, cpu_logits, fake_mask)
            self.assertEqual(apply_fn.call_count, 2)
            for call in apply_fn.call_args_list:
                self.assertEqual(call.kwargs, {"backend": "cpu"})

    def test_non_compiled_platform_rejects_unknown_device(self):
        mod = self._get_backend_module()
        unknown_logits = SimpleNamespace(device=SimpleNamespace(type="meta"))
        with (
            patch.object(platforms, "_current_platform", CpuSRTPlatform()),
            self.assertRaisesRegex(RuntimeError, "Unsupported device: meta"),
        ):
            mod.XGrammarGrammar.apply_vocab_mask(None, unknown_logits, object())


if __name__ == "__main__":
    unittest.main()
