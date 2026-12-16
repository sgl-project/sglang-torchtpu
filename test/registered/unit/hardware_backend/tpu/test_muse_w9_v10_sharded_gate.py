# SPDX-License-Identifier: Apache-2.0
"""Unit tests for opt-in SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE (0-ULP)."""
from __future__ import annotations

import ast
import pathlib
import unittest


class TestMuseW9V10ShardedGate(unittest.TestCase):
    """Default-OFF, AST hygiene, memory layout, and 0-ULP parity tests for A1_V10_SHARDED_GATE."""

    def test_flag_default_off_and_get_hygiene(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.muse_prefill_kernels import integration as integ

        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE.get(), False)

        integ_path = pathlib.Path(integ.__file__).resolve()
        tree = ast.parse(integ_path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE"
            ):
                found_get = any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "get"
                    and call.func.value is node
                    for call in ast.walk(tree)
                )
                self.assertTrue(
                    found_get,
                    f"{integ_path}:{node.lineno} accesses SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_GATE without .get()",
                )

    def test_layer_weights_sharded_gate_0ulp_and_boundary_parity(self):
        import torch
        from sglang_tpu.muse_prefill_kernels.integration import (
            MusePrefillKernels,
            _LayerWeights,
        )

        tp_size = 8
        h_dim = 128
        q_loc = 16
        kv_loc = 16
        torch.manual_seed(2026)

        qkv_shards = [
            torch.randn((q_loc + 2 * kv_loc, h_dim), dtype=torch.bfloat16)
            for _ in range(tp_size)
        ]
        gate_shards = [
            torch.randn((q_loc, h_dim), dtype=torch.bfloat16) for _ in range(tp_size)
        ]
        o_shards = [
            torch.randn((h_dim, q_loc), dtype=torch.bfloat16) for _ in range(tp_size)
        ]

        class _Norm:
            def __init__(self):
                self.weight = torch.zeros(h_dim, dtype=torch.bfloat16)

        class _WeightHolder:
            def __init__(self, w):
                self.weight = w

        class _Attn:
            def __init__(self, r: int):
                self.q_size = q_loc
                self.kv_size = kv_loc
                self.qkv_proj = _WeightHolder(qkv_shards[r])
                self.gate_proj = _WeightHolder(gate_shards[r])
                self.o_proj = _WeightHolder(o_shards[r])

        class _Experts:
            w13_weight = torch.zeros(1)

        class _Mlp:
            def __init__(self):
                self.experts = _Experts()
                self.pre_expert_proj = _WeightHolder(
                    torch.randn((16, h_dim), dtype=torch.bfloat16)
                )
                self.post_expert_proj = _WeightHolder(
                    torch.randn((h_dim, 16), dtype=torch.bfloat16)
                )
                self.gate = _WeightHolder(torch.randn((16, h_dim), dtype=torch.float32))

        class _Layer:
            def __init__(self, r: int):
                self.self_attn = _Attn(r)
                self.mlp = _Mlp()
                self.input_layernorm = _Norm()

        def _make_gather(rank_id: int):
            def _gather(t: torch.Tensor) -> torch.Tensor:
                if t.dtype == torch.uint8 and t.shape == (q_loc, h_dim):
                    # Reconstruct full [tp*q_loc, h_dim] in rank order from gate_shards.
                    parts = [
                        _fp8_t_u8(gate_shards[r]) for r in range(tp_size)
                    ]
                    return torch.cat(parts, dim=0)
                if t.shape == (1, h_dim, q_loc + 2 * kv_loc):
                    from sglang_tpu.muse_prefill_kernels.integration import _fp8_k_major

                    return torch.stack(
                        [_fp8_k_major(qkv_shards[r])[0] for r in range(tp_size)], dim=0
                    )
                if t.shape == (1, q_loc + 2 * kv_loc):
                    from sglang_tpu.muse_prefill_kernels.integration import _fp8_k_major

                    return torch.stack(
                        [_fp8_k_major(qkv_shards[r])[1] for r in range(tp_size)], dim=0
                    )
                if t.shape == (q_loc,):
                    from sglang_tpu.muse_prefill_kernels.integration import _fp8_k_major

                    return torch.cat(
                        [_fp8_k_major(gate_shards[r])[1] for r in range(tp_size)], dim=0
                    )
                if t.shape == (q_loc, h_dim) and t.dtype == torch.bfloat16:
                    return torch.cat([s.t().contiguous() for s in o_shards], dim=0)
                return torch.cat([t] * tp_size, dim=0)

            return _gather

        def _fp8_t_u8(w: torch.Tensor) -> torch.Tensor:
            from sglang_tpu.muse_prefill_kernels.integration import _fp8_k_major

            wg, _ = _fp8_k_major(w)
            return wg.t().contiguous().view(torch.uint8)

        lw_rep = _LayerWeights(
            _Layer(0),
            _make_gather(0),
            "v16",
            tp_rank=0,
            a1_variant="v10_sp",
            a1_v10_sharded_gate=False,
        )
        self.assertTrue(hasattr(lw_rep, "w_gate"))
        self.assertFalse(hasattr(lw_rep, "w_gate_t_u8"))

        lw_sg_ranks = [
            _LayerWeights(
                _Layer(r),
                _make_gather(r),
                "v16",
                tp_rank=r,
                a1_variant="v10_sp",
                a1_v10_sharded_gate=True,
            )
            for r in range(tp_size)
        ]
        for lw_sg in lw_sg_ranks:
            self.assertFalse(hasattr(lw_sg, "w_gate"))
            self.assertTrue(hasattr(lw_sg, "w_gate_t_u8"))
            self.assertEqual(lw_sg.w_gate_t_u8.dtype, torch.uint8)
            self.assertEqual(tuple(lw_sg.w_gate_t_u8.shape), (q_loc, h_dim))
            self.assertIsNone(lw_sg.w_gate_t_u8._base)

        # Verify _prepare_ulysses_chunks produces bit-exact w_gate vs replicated w_gate.
        pk = MusePrefillKernels.__new__(MusePrefillKernels)

        class _FakeOps:
            @staticmethod
            def gather(t: torch.Tensor) -> torch.Tensor:
                self.assertEqual(tuple(t.shape), (q_loc, h_dim))
                return torch.cat([lw.w_gate_t_u8 for lw in lw_sg_ranks], dim=0)

        pk.ops = _FakeOps()
        attn_in = torch.randn((4, h_dim), dtype=torch.bfloat16)
        rope = (torch.ones((4, 128)), torch.zeros((4, 128)))
        _, _, _, _, _, w_gate_rep, w_gate_sc_rep = pk._prepare_ulysses_chunks(
            lw_rep, attn_in, rope, None, None, None
        )
        _, _, _, _, _, w_gate_sg, w_gate_sc_sg = pk._prepare_ulysses_chunks(
            lw_sg_ranks[0], attn_in, rope, None, None, None
        )
        self.assertTrue(torch.equal(w_gate_sg.view(torch.uint8), w_gate_rep.view(torch.uint8)))
        self.assertTrue(torch.equal(w_gate_sc_sg, w_gate_sc_rep))

        # Verify boundary-layer per-rank slice equivalence (muse_spark.py _pk_qkvg_ctx path).
        xf = torch.randn((4, h_dim), dtype=torch.bfloat16)
        for r in range(tp_size):
            c0 = r * q_loc
            c1 = c0 + q_loc
            gate_rep = (
                torch.matmul(xf, lw_rep.w_gate[:, c0:c1].to(xf.dtype)).float()
                * lw_rep.w_gate_scale[c0:c1]
            ).to(xf.dtype)
            gate_sg = (
                torch.matmul(
                    xf, lw_sg_ranks[r].w_gate_t_u8.view(torch.float8_e4m3fn).t().to(xf.dtype)
                ).float()
                * lw_sg_ranks[r].w_gate_scale[c0:c1]
            ).to(xf.dtype)
            self.assertTrue(torch.equal(gate_sg.view(torch.uint16), gate_rep.view(torch.uint16)))


if __name__ == "__main__":
    unittest.main()
