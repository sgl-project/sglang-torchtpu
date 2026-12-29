"""TPU tests for online FP4 routed experts: on-device quantization bytes and the W4A8 gmm_v2 MoE."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

import importlib.util
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.rl.online_fp4_moe import (
    FP4_BLOCK_SIZE,
    dequantize_fp4_kmajor,
    pack_fp4_kmajor,
    prepare_tpu_online_fp4_moe_weights,
    quantize_fp4_e2m1_kblock,
)


def _skip_if_no_tpu() -> bool:
    try:
        return importlib.util.find_spec("torch_tpu") is None
    except Exception:
        return True


@unittest.skipIf(_skip_if_no_tpu(), "torch_tpu not available")
class TestOnlineFp4MoeTpu(CustomTestCase):
    # Qwen3.5-35B-A3B expert shapes (hidden 2048, MoE intermediate 512), 4 local experts.
    num_experts, inter, hidden = 4, 512, 2048

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch_tpu  # noqa: F401

        cls.device = torch.device("tpu")

    def _experts(self, seed: int):
        gen = torch.Generator().manual_seed(seed)
        e, i, h = self.num_experts, self.inter, self.hidden
        w13 = (torch.randn(e, 2 * i, h, generator=gen) * 0.02).to(torch.bfloat16)
        w2 = (torch.randn(e, h, i, generator=gen) * 0.02).to(torch.bfloat16)
        return w13, w2

    def _device_layer(self, w13, w2):
        layer = nn.Module()
        for name, tensor in (("w13_weight", w13), ("w2_weight", w2)):
            layer.register_parameter(
                name, nn.Parameter(tensor.to(self.device), requires_grad=False)
            )
        layer.register_parameter(
            "w13_weight_scale",
            nn.Parameter(
                torch.ones(self.num_experts, 2, device=self.device), requires_grad=False
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            nn.Parameter(
                torch.ones(self.num_experts, device=self.device), requires_grad=False
            ),
        )
        return layer

    def test_device_quantization_equals_the_cpu_bytes(self):
        """The trainer-side reference is the CPU (MaxText) result; the engine quantizes on TPU."""
        w13, w2 = self._experts(seed=0)
        # Exact ties and signed zeros, where rounding rules differ.
        w13[0, 0, :8] = torch.tensor([6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) * 2.0**-7
        w13[0, 0, 8:256] = -0.0
        layer = self._device_layer(w13, w2)
        prepare_tpu_online_fp4_moe_weights(layer)
        for name, bf16 in (("w13_weight", w13), ("w2_weight", w2)):
            packed, scale = pack_fp4_kmajor(
                *quantize_fp4_e2m1_kblock(bf16, block_size=FP4_BLOCK_SIZE)
            )
            self.assertTrue(torch.equal(getattr(layer, name).cpu(), packed), name)
            self.assertTrue(
                torch.equal(getattr(layer, f"{name}_scale").cpu(), scale), name
            )

    def test_w4a8_moe_matches_a_bf16_reference_of_the_dequantized_experts(self):
        from sglang_tpu.moe.pallas.fused_moe_op import fused_moe_call

        num_tokens, topk = 32, 2
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(num_tokens, self.hidden, generator=gen).to(torch.bfloat16)
        topk_ids = (
            torch.arange(num_tokens * topk, dtype=torch.int32).reshape(num_tokens, topk)
            % self.num_experts
        )
        topk_weights = torch.softmax(
            torch.randn(num_tokens, topk, generator=gen), dim=-1
        ).to(torch.bfloat16)
        w13, w2 = self._experts(seed=2)
        layer = self._device_layer(w13, w2)
        prepare_tpu_online_fp4_moe_weights(layer)

        w13_ref = dequantize_fp4_kmajor(
            layer.w13_weight.cpu(), layer.w13_weight_scale.cpu()
        ).to(torch.bfloat16)
        w2_ref = dequantize_fp4_kmajor(
            layer.w2_weight.cpu(), layer.w2_weight_scale.cpu()
        ).to(torch.bfloat16)
        ref = torch.zeros(num_tokens, self.hidden)
        for t in range(num_tokens):
            for k in range(topk):
                e = int(topk_ids[t, k])
                gate_up = F.linear(x[t : t + 1], w13_ref[e]).float()
                act = (F.silu(gate_up[:, : self.inter]) * gate_up[:, self.inter :]).to(
                    torch.bfloat16
                )
                ref[t] += (
                    float(topk_weights[t, k]) * F.linear(act, w2_ref[e]).float()[0]
                )

        out = fused_moe_call(
            hidden_states=x.to(self.device),
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights.to(self.device),
            topk_ids=topk_ids.to(self.device),
            topk=topk,
            activation="silu",
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        ).cpu()
        self.assertFalse(torch.isnan(out).any().item())
        # The FP8 activations cost a few % rms; a wrong layout or scale gives ~0.
        cos = F.cosine_similarity(
            out.float().flatten()[None], ref.flatten()[None]
        ).item()
        self.assertGreater(cos, 0.99)


if __name__ == "__main__":
    unittest.main()
