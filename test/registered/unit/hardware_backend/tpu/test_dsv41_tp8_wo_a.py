"""DSV4.1 TP8 layout: wo_a as an FP8 GEMV (SGLANG_TPU_DSV41_TP8_WO_A_FP8), on CPU."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import tp8_wo_a

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

R, D = 32, 64  # o_lora_rank, one group's 8 heads x head_dim (scaled down)


class MQALayer(torch.nn.Module):
    def __init__(self, groups=1, dtype=torch.bfloat16):
        super().__init__()
        self.is_dsv41 = True
        self.n_local_groups = groups
        self.o_lora_rank = R
        self.layer_id = 0
        self.wo_a = torch.nn.Module()
        g = torch.Generator().manual_seed(0)
        self.wo_a.weight = torch.nn.Parameter(
            torch.randn(groups * R, D, generator=g).to(dtype), requires_grad=False
        )

    def _project_wo_a(self, o, **kwargs):
        # The default TPU path's result for one group: the BF16 einsum.
        return o.reshape(o.shape[0], -1) @ self.wo_a.weight.t()


class DeepseekV4ForCausalLM(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer


def _on(stack_layout=True):
    return (
        tpu_envs.SGLANG_TPU_DSV41_TP8_WO_A_FP8.override(True),
        mock.patch(
            "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
            return_value=stack_layout,
        ),
    )


class TestTp8WoAFp8(CustomTestCase):
    def test_prepares_only_one_group_layers_under_the_layout(self):
        for layout, groups, want in ((True, 1, 1), (False, 1, 0), (True, 8, 0)):
            with self.subTest(layout=layout, groups=groups):
                attn = MQALayer(groups)
                env, lay = _on(layout)
                with env, lay:
                    self.assertEqual(
                        tp8_wo_a.prepare_model(DeepseekV4ForCausalLM(attn)), want
                    )
                if want:
                    self.assertEqual(tuple(attn.dsv41_tp8_wa.shape), (D, R))
                    self.assertEqual(attn.dsv41_tp8_wa.dtype, torch.float8_e4m3fn)
                    self.assertEqual(attn.wo_a.weight.numel(), 0)  # BF16 released
        with tpu_envs.SGLANG_TPU_DSV41_TP8_WO_A_FP8.override(False):
            self.assertEqual(
                tp8_wo_a.prepare_model(DeepseekV4ForCausalLM(MQALayer())), 0
            )

    def test_forward_is_the_fp8_linear_after_the_inverse_rope(self):
        """Through the public entry: prepare, then the AROUND hook. The output is the
        TPU dense FP8 linear of the inverse-rotated rows, close to the BF16 einsum."""
        from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

        attn = MQALayer()
        bf16 = attn.wo_a.weight.detach().clone()
        env, lay = _on()
        with env, lay:
            tp8_wo_a.prepare_model(DeepseekV4ForCausalLM(attn))
        o = torch.randn(6, 8, D // 8).bfloat16()
        backend = SimpleNamespace(apply_mqa_inv_rope=lambda a, x, p: x * 2)
        with mock.patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=backend,
        ):
            got = tp8_wo_a.project_wo_a(
                MQALayer._project_wo_a,
                attn,
                o,
                positions=None,
                forward_batch=None,
                inv_rope=None,
                wo_a_quant_freqs=None,
            )
        x = (o * 2).reshape(6, -1)
        torch.testing.assert_close(
            got, apply_tpu_fp8_linear(x, attn.dsv41_tp8_wa, attn.dsv41_tp8_sa)
        )
        ref = x.float() @ bf16.float().t()
        self.assertLess(
            float((got.float() - ref).abs().max()), 0.1 * float(ref.abs().max())
        )

    def test_row_mask_is_deferred_to_the_wo_a_output(self):
        """The layer's attn_mqa defers the row mask
        and project_wo_a zeroes the padded rows of wo_a's output."""
        from sglang_tpu.models.deepseek_v41 import output_projection as op

        attn = MQALayer()
        attn.attn_mqa = torch.nn.Module()
        env, lay = _on()
        with env, lay:
            tp8_wo_a.prepare_model(DeepseekV4ForCausalLM(attn))
        self.assertTrue(getattr(attn.attn_mqa, op.DEFER_ROW_MASK_ATTR, False))
        o = torch.randn(4, 8, D // 8).bfloat16()
        valid = torch.tensor([True, True, False, False])
        backend = SimpleNamespace(apply_mqa_inv_rope=lambda a, x, p: x)
        with (
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            mock.patch.object(op, "_deferred_valid", return_value=valid),
        ):
            got = tp8_wo_a.project_wo_a(
                MQALayer._project_wo_a,
                attn,
                o,
                positions=None,
                forward_batch=None,
                inv_rope=None,
                wo_a_quant_freqs=None,
            )
        self.assertTrue((got[2:] == 0).all())
        self.assertTrue((got[:2] != 0).any())

    def test_unprepared_layer_keeps_the_default(self):
        attn = MQALayer()
        o = torch.randn(3, 8, D // 8).bfloat16()
        got = tp8_wo_a.project_wo_a(
            MQALayer._project_wo_a,
            attn,
            o,
            positions=None,
            forward_batch=None,
            inv_rope=None,
            wo_a_quant_freqs=None,
        )
        torch.testing.assert_close(got, MQALayer._project_wo_a(attn, o))


if __name__ == "__main__":
    unittest.main()
