"""Qwen3-MoE TPU QK-norm + RoPE hooks (sglang_tpu/hooks/qwen3_moe_qk_norm_rope.py), on CPU."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import inspect
import pkgutil
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import torch

from sglang.srt.plugins.hook_registry import HookType
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks.qwen3_moe_qk_norm_rope import (
    select_tpu_qk_norm_rope,
    tpu_apply_qk_norm_rope,
)

_TARGET = "sglang.srt.models.qwen3_moe.Qwen3MoeAttention."


def _op_module(**functions):
    """Stand-in for sglang_tpu.qk_norm_rope, which imports torch_tpu."""
    return patch.dict(
        sys.modules, {"sglang_tpu.qk_norm_rope": SimpleNamespace(**functions)}
    )


def _exec(enabled):
    return SimpleNamespace(kernel=SimpleNamespace(enable_fused_qk_norm_rope=enabled))


def _attn(*, compatible=True, selected=None):
    attn = SimpleNamespace(
        compatible_with_fused_qk_norm_rope=compatible,
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(8, 128)),
        head_dim=128,
        num_heads=4,
        num_kv_heads=2,
        q_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.full((128,), 2.0)),
        _used_fused_qk_norm_rope_last_call=False,
    )
    if selected is not None:
        attn._tpu_fused_qk_norm_rope = selected
    return attn


class TestQwen3MoeQkNormRopeHooks(CustomTestCase):
    def test_hooks_target_qwen3_moe_attention(self):
        specs = {
            (target, hook_type)
            for target, hook, hook_type in HOOKS
            if hook in (select_tpu_qk_norm_rope, tpu_apply_qk_norm_rope)
        }
        self.assertEqual(
            specs,
            {
                (_TARGET + "__init__", HookType.AFTER),
                (_TARGET + "apply_qk_norm_rope", HookType.AROUND),
            },
        )
        apply = pkgutil.resolve_name(_TARGET + "apply_qk_norm_rope")
        # The AROUND hook forwards exactly these arguments to core.
        self.assertEqual(
            list(inspect.signature(apply).parameters),
            ["self", "qkv", "positions", "forward_batch"],
        )

    def test_select_registers_the_op_for_an_eligible_layer(self):
        for enabled, compatible, eligible in (
            (True, True, True),
            (True, True, False),
            (True, False, True),
            (False, True, True),
        ):
            with self.subTest(
                enabled=enabled, compatible=compatible, eligible=eligible
            ):
                attn = _attn(compatible=compatible)
                can_use = MagicMock(return_value=eligible)
                register = MagicMock()
                with (
                    patch(
                        "sglang.srt.runtime_context.get_exec",
                        return_value=_exec(enabled),
                    ),
                    _op_module(
                        can_use_tpu_fused_qk_norm_rope=can_use,
                        register_tpu_qk_norm_rope_op=register,
                    ),
                ):
                    self.assertIsNone(select_tpu_qk_norm_rope(None, attn))
                selected = enabled and compatible and eligible
                self.assertIs(attn._tpu_fused_qk_norm_rope, selected)
                self.assertEqual(register.call_count, int(selected))
                if enabled and compatible:
                    can_use.assert_called_once_with(
                        rotary_emb=attn.rotary_emb,
                        dtype=torch.bfloat16,
                        head_dim=128,
                    )
                else:
                    can_use.assert_not_called()

    def test_selected_bf16_layer_runs_the_tpu_op(self):
        attn = _attn(selected=True)
        qkv = torch.zeros(3, 8 * 128, dtype=torch.bfloat16)
        positions = torch.arange(3)
        original = MagicMock()
        out = (torch.zeros(1), torch.ones(1), torch.full((1,), 2.0))
        op = MagicMock(return_value=out)
        with _op_module(tpu_fused_qk_norm_rope=op):
            result = tpu_apply_qk_norm_rope(original, attn, qkv, positions, None)
        self.assertEqual(result, out)
        original.assert_not_called()
        op.assert_called_once_with(
            qkv,
            positions,
            attn.rotary_emb.cos_sin_cache,
            attn.q_norm.weight,
            attn.k_norm.weight,
            1e-6,
            4,
            2,
            128,
        )
        self.assertTrue(attn._used_fused_qk_norm_rope_last_call)

    def test_other_calls_go_to_core(self):
        for selected, dtype in ((False, torch.bfloat16), (True, torch.float32)):
            with self.subTest(selected=selected, dtype=dtype):
                attn = _attn(selected=selected)
                qkv = torch.zeros(3, 8 * 128, dtype=dtype)
                sentinel = object()
                original = MagicMock(return_value=sentinel)
                op = MagicMock()
                with _op_module(tpu_fused_qk_norm_rope=op):
                    result = tpu_apply_qk_norm_rope(
                        original, attn, qkv, torch.arange(3), "batch"
                    )
                self.assertIs(result, sentinel)
                original.assert_called_once_with(attn, qkv, ANY, "batch")
                op.assert_not_called()
                self.assertFalse(attn._used_fused_qk_norm_rope_last_call)


if __name__ == "__main__":
    unittest.main()
