"""GLM-5.3-Flash fused mHC hooks (sglang_tpu/hooks/mhc.py), with a stand-in for
the kernel module."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import inspect
import pkgutil
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.models.glm5_next import Glm5NextDecoderLayer
from sglang.srt.plugins.hook_registry import HookType
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks import mhc as hooks

_FLAG = tpu_envs.SGLANG_TPU_ENABLE_GLM5_NEXT_FUSED_MHC
_MHC_HOOKS = [h for h in HOOKS if h[1].__module__ == hooks.__name__]


def _layer():
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    layer.__dict__["config"] = SimpleNamespace(
        mhc=True, hc_mult=4, rms_norm_eps=1e-5, hc_eps=1e-6, hc_sinkhorn_iters=20
    )
    for name in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
        layer.__dict__[name] = object()
    return layer


class TestGlm5NextMhcHooks(CustomTestCase):
    def test_around_hooks_mirror_target_signatures(self):
        """The AROUND hooks name their targets' parameters, so a core signature
        change fails here instead of misrouting arguments."""
        arounds = [h for h in _MHC_HOOKS if h[2] is HookType.AROUND]
        self.assertEqual(len(arounds), 5)
        for target, hook, _ in arounds:
            with self.subTest(target=target):
                params = list(inspect.signature(hook).parameters)
                original = inspect.signature(pkgutil.resolve_name(target))
                self.assertEqual(params[0], "original")
                self.assertEqual(params[1:], list(original.parameters))

    def test_post_pre_wired_only_for_glm_layers_with_the_flag(self):
        layer = _layer()
        other = SimpleNamespace(hc_ffn_pre=lambda: None)
        for flag, owner_pre, wired in (
            (True, layer.hc_ffn_pre, True),
            (False, layer.hc_ffn_pre, False),
            (True, other.hc_ffn_pre, False),
        ):
            with self.subTest(flag=flag, wired=wired), _FLAG.override(flag):
                _, kwargs = hooks.wire_hc_ffn_post_pre(
                    "state", hc_ffn_pre=owner_pre, hc_ffn_post_pre=None
                )
                post_pre = kwargs["hc_ffn_post_pre"]
                if wired:
                    self.assertEqual(post_pre, layer.hc_ffn_post_pre)
                else:
                    self.assertIsNone(post_pre)

    def test_next_layer_linked_only_with_the_kernel(self):
        layers = [_layer() for _ in range(3)]
        states = [SimpleNamespace(is_last_layer=i == 2) for i in range(3)]
        for layer, state in zip(layers, states):
            with _FLAG.override(True):
                hooks.wire_hc_ffn_post_pre(
                    state, hc_ffn_pre=layer.hc_ffn_pre, hc_ffn_post_pre=None
                )
        model = SimpleNamespace(layers=layers, start_layer=0, end_layer=3)
        with patch.object(hooks, "_kernel", None):
            hooks.link_next_layers(None, model)
            self.assertFalse(hasattr(states[0], "_tpu_next"))
        with patch.object(hooks, "_kernel", MagicMock()):
            hooks.link_next_layers(None, model)
        self.assertEqual(states[0]._tpu_next, (layers[1], states[1]))
        self.assertEqual(states[1]._tpu_next, (layers[2], states[2]))
        self.assertFalse(hasattr(states[2], "_tpu_next"))

    def test_ffn_update_runs_the_next_read(self):
        layer, following = _layer(), _layer()
        for name in ("hc_attn_fn", "hc_attn_scale", "hc_attn_base"):
            following.__dict__[name] = object()
        norm = SimpleNamespace(weight=SimpleNamespace(data="w"), variance_epsilon=1e-6)
        following.__dict__["input_layernorm"] = norm
        state = MagicMock(h_post="post0", h_res="res0")
        following_state = SimpleNamespace(_tpu_read=None)
        state._tpu_next = (following, following_state)
        update = SimpleNamespace(state=state)
        streams, x = MagicMock(shape=(4, 16)), MagicMock(shape=(4, 4))
        original = MagicMock(return_value="unfused")
        kernel = MagicMock()
        kernel.hc_post_pre.return_value = ("layer_in", streams, "comb", "post", True)
        with patch.object(hooks, "_kernel", kernel):
            self.assertIs(
                hooks.hc_ffn_post_next_pre(original, update, x, "res"), streams
            )
        original.assert_not_called()
        state.clear_coefficients.assert_called_once()
        kw = kernel.hc_post_pre.call_args.kwargs
        self.assertIs(kw["hc_fn"], following.hc_attn_fn)
        self.assertEqual((kw["h_post"], kw["h_res"]), ("post0", "res0"))
        self.assertEqual((kw["out_norm_weight"], kw["out_norm_eps"]), ("w", 1e-6))

        # The next read takes it only for the streams and norm it ran with.
        read = MagicMock(return_value="read")
        pending = following_state._tpu_read
        for hidden, out_norm, taken in (
            (streams, norm, True),
            (MagicMock(), norm, False),
            (streams, SimpleNamespace(), False),
        ):
            with self.subTest(taken=taken):
                following_state._tpu_read = pending
                result = hooks.read_attn_input(read, following_state, hidden, out_norm)
                self.assertIsNone(following_state._tpu_read)
                if taken:
                    self.assertEqual(result, ("layer_in", streams))
                    self.assertEqual(
                        (following_state.h_res, following_state.h_post),
                        ("comb", "post"),
                    )
                else:
                    self.assertEqual(result, "read")

        # A declined call, and a state with no next layer, run the original.
        kernel.hc_post_pre.return_value = None
        with patch.object(hooks, "_kernel", kernel):
            self.assertEqual(
                hooks.hc_ffn_post_next_pre(original, update, x, "r"), "unfused"
            )
        last = SimpleNamespace(state=SimpleNamespace())
        self.assertEqual(hooks.hc_ffn_post_next_pre(original, last, x, "r"), "unfused")

    def test_layer_without_mhc_keeps_kernel_off(self):
        layer = SimpleNamespace(config=SimpleNamespace(mhc=False))
        with _FLAG.override(True), patch.object(hooks, "_kernel", None):
            hooks.register_mhc_ops(None, layer)
            self.assertIsNone(hooks._kernel)

    def test_routing(self):
        layer = _layer()
        original = MagicMock(return_value="torch")
        kernel = MagicMock()
        args = ("a", "b", "c", "d")

        with patch.object(hooks, "_kernel", None):
            self.assertEqual(hooks.hc_post(original, layer, *args), "torch")
            self.assertEqual(
                hooks.hc_ffn_post_pre(original, layer, *args, None, None), "torch"
            )

        with patch.object(hooks, "_kernel", kernel):
            kernel.hc_post.return_value = "kernel"
            self.assertEqual(hooks.hc_post(original, layer, *args), "kernel")
            kernel.hc_post.return_value = None
            self.assertEqual(hooks.hc_post(original, layer, *args), "torch")

            kernel.hc_pre.return_value = None
            self.assertEqual(hooks.hc_pre(original, layer, *args, None, None), "torch")
            # A declined fused site runs the unfused chain, not the GPU original.
            kernel.hc_post_pre.return_value = None
            original.reset_mock()
            self.assertIsNone(hooks.hc_ffn_post_pre(original, layer, *args, None, None))
            original.assert_not_called()

            # Scattered (sequence-parallel) batches also route to the kernel.
            with patch(
                "sglang.srt.layers.layer_boundary.adapters.attention.get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=True),
            ):
                kernel.hc_pre.return_value = "kernel_pre"
                kernel.hc_post_pre.return_value = "kernel_seam"
                kernel.hc_post.return_value = "kernel_post"
                self.assertEqual(
                    hooks.hc_pre(original, layer, *args, None, None), "kernel_pre"
                )
                self.assertEqual(
                    hooks.hc_ffn_post_pre(original, layer, *args, None, None),
                    "kernel_seam",
                )
                self.assertEqual(hooks.hc_post(original, layer, *args), "kernel_post")


if __name__ == "__main__":
    unittest.main()
