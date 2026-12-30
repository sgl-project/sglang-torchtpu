"""GLM interleaved MRoPE on the native (torch) path that TPU and CPU run."""

import unittest
from unittest import mock

import torch

import sglang.srt.layers.rotary_embedding.base as rope_base
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# GLM LoopLM: 64-dim rope slice, sections t/h/w = 8/12/12, GPT-J pairs.
_HEAD = 64
_SECTION = [8, 12, 12]


def _glm_rope() -> MRotaryEmbedding:
    # Skip the CUDA/vllm fallback kernel lookup the base class does off-CPU.
    with mock.patch.object(rope_base, "_is_cpu", True):
        return MRotaryEmbedding(
            _HEAD,
            _HEAD,
            4096,
            1_000_000,
            False,
            torch.float32,
            mrope_section=_SECTION,
            mrope_interleaved=True,
            mrope_interleaved_glm=True,
        )


def _reference(rope, positions, x):
    """Rotate ``x`` [T, heads * 64]: lane i reads position axis ``axis_map[i]``."""
    cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)  # [3, T, 32]
    lanes = range(_HEAD // 2)
    axes = rope.axis_map.tolist()
    cos = torch.stack([cos[axes[i], :, i] for i in lanes], dim=-1)
    sin = torch.stack([sin[axes[i], :, i] for i in lanes], dim=-1)
    rotated = apply_rotary_emb(x.view(x.shape[0], -1, _HEAD), cos, sin, False)
    return rotated.reshape(x.shape)


class TestGlmInterleavedMRoPENative(CustomTestCase):
    def test_3d_positions_follow_axis_map(self):
        """3-D positions rope each lane at its GLM axis, not Qwen3-VL's interleave."""
        rope = _glm_rope()
        torch.manual_seed(0)
        positions = torch.tensor([[3, 3, 3, 9], [3, 4, 5, 9], [3, 7, 2, 9]])
        query = torch.randn(4, 2 * _HEAD)
        key = torch.randn(4, _HEAD)
        out_q, out_k = rope.forward_native(positions, query.clone(), key.clone())
        torch.testing.assert_close(out_q, _reference(rope, positions, query))
        torch.testing.assert_close(out_k, _reference(rope, positions, key))

    def test_text_rows_match_1d_rope_bitwise(self):
        # Text tokens carry three equal rows; they must rope exactly as the
        # 1-D positions of a language-only server do.
        rope = _glm_rope()
        torch.manual_seed(1)
        flat = torch.arange(17, 40)
        query = torch.randn(flat.numel(), 4 * _HEAD)
        key = torch.randn(flat.numel(), _HEAD)
        q1, k1 = rope.forward_native(flat, query.clone(), key.clone())
        q3, k3 = rope.forward_native(
            flat.unsqueeze(0).repeat(3, 1), query.clone(), key.clone()
        )
        self.assertTrue(torch.equal(q1, q3))
        self.assertTrue(torch.equal(k1, k3))

    def test_cos_sin_with_position_follows_axis_map(self):
        rope = _glm_rope()
        positions = torch.tensor([[1, 2], [5, 6], [9, 10]])
        rope.get_cos_sin_with_position(positions)
        cos, _ = rope.cos_sin_cache[positions].chunk(2, dim=-1)
        axes = rope.axis_map.tolist()
        expected = torch.stack([cos[axes[i], :, i] for i in range(_HEAD // 2)], -1)
        self.assertTrue(
            torch.equal(rope.position_cos.view(2, -1)[:, : _HEAD // 2], expected)
        )


if __name__ == "__main__":
    unittest.main()
