# SPDX-License-Identifier: Apache-2.0
"""Unit tests for opt-in SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV (0-ULP)."""
from __future__ import annotations

import ast
import pathlib
import unittest


class TestMuseW9V10ShardedQkv(unittest.TestCase):
    """Default-OFF, AST hygiene, memory layout, and 0-ULP parity tests for A1_V10_SHARDED_QKV."""

    def test_flag_default_off_and_get_hygiene(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.muse_prefill_kernels import integration as integ

        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV.get(), False)

        integ_path = pathlib.Path(integ.__file__).resolve()
        tree = ast.parse(integ_path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV"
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
                    f"{integ_path}:{node.lineno} accesses SGLANG_TPU_MUSE_KERNEL_A1_V10_SHARDED_QKV without .get()",
                )

    def test_layer_weights_sharded_qkv_0ulp_and_boundary_parity(self):
        import torch
        from sglang_tpu.muse_prefill_kernels.integration import (
            MusePrefillKernels,
            _LayerWeights,
            _fp8_k_major,
        )

        tp_size = 8
        h_dim = 128
        q_loc = 16
        kv_loc = 16
        qkv_cols = q_loc + 2 * kv_loc
        torch.manual_seed(20260902)

        qkv_shards = [
            torch.randn((qkv_cols, h_dim), dtype=torch.bfloat16)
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
                if t.dtype == torch.uint8 and t.shape == (h_dim, q_loc):
                    return torch.cat(
                        [_fp8_k_major(gate_shards[r])[0].view(torch.uint8) for r in range(tp_size)],
                        dim=0,
                    )
                if t.dtype == torch.uint8 and t.shape == (h_dim, qkv_cols):
                    return torch.cat(
                        [_fp8_k_major(qkv_shards[r])[0].view(torch.uint8) for r in range(tp_size)],
                        dim=0,
                    )
                if t.shape == (qkv_cols,):
                    return torch.cat(
                        [_fp8_k_major(qkv_shards[r])[1] for r in range(tp_size)], dim=0
                    )
                if t.shape == (1, qkv_cols):
                    return torch.stack(
                        [_fp8_k_major(qkv_shards[r])[1] for r in range(tp_size)], dim=0
                    )
                if t.shape == (q_loc,):
                    return torch.cat(
                        [_fp8_k_major(gate_shards[r])[1] for r in range(tp_size)], dim=0
                    )
                if t.shape == (q_loc, h_dim) and t.dtype == torch.bfloat16:
                    return torch.cat([s.t().contiguous() for s in o_shards], dim=0)
                return torch.cat([t] * tp_size, dim=0)

            return _gather

        lw_rep = _LayerWeights(
            _Layer(0),
            _make_gather(0),
            "v16",
            tp_rank=0,
            a1_variant="v10_sp",
            a1_v10_sharded_gate=False,
            a1_v10_sharded_qkv=False,
        )
        self.assertTrue(hasattr(lw_rep, "wqkvg"))
        self.assertFalse(hasattr(lw_rep, "wqkv_fp8"))

        lw_sqkv_ranks = [
            _LayerWeights(
                _Layer(r),
                _make_gather(r),
                "v16",
                tp_rank=r,
                a1_variant="v10_sp",
                a1_v10_sharded_gate=True,
                a1_v10_sharded_qkv=True,
            )
            for r in range(tp_size)
        ]
        for lw_sq in lw_sqkv_ranks:
            self.assertFalse(hasattr(lw_sq, "wqkvg"))
            self.assertTrue(hasattr(lw_sq, "wqkv_fp8"))
            self.assertEqual(lw_sq.wqkv_fp8.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(lw_sq.wqkv_fp8.shape), (h_dim, qkv_cols))
            self.assertIsNone(lw_sq.wqkv_fp8._base)

        pk = MusePrefillKernels.__new__(MusePrefillKernels)
        pk.tp_size = tp_size

        class _FakeOps:
            @staticmethod
            def gather(t: torch.Tensor) -> torch.Tensor:
                self.assertEqual(tuple(t.shape), (h_dim, qkv_cols))
                return torch.cat([lw.wqkv_fp8.view(torch.uint8) for lw in lw_sqkv_ranks], dim=0)

        pk.ops = _FakeOps()
        resolved_rep = pk._resolve_wqkvg(lw_rep)
        resolved_sq = pk._resolve_wqkvg(lw_sqkv_ranks[0])
        self.assertEqual(tuple(resolved_sq.shape), (tp_size, h_dim, qkv_cols))
        self.assertTrue(
            torch.equal(resolved_sq.view(torch.uint8), resolved_rep.view(torch.uint8))
        )

        # Verify boundary-layer per-rank slice equivalence (muse_spark.py _pk_qkvg_ctx path).
        xf = torch.randn((4, h_dim), dtype=torch.bfloat16)
        for r in range(tp_size):
            qkv_rep = (
                torch.matmul(xf, lw_rep.wqkvg[r].to(xf.dtype)).float()
                * lw_rep.wqkvg_scale[r]
            ).to(xf.dtype)
            qkv_sq = (
                torch.matmul(xf, lw_sqkv_ranks[r].wqkv_fp8.to(xf.dtype)).float()
                * lw_sqkv_ranks[r].wqkvg_scale[r]
            ).to(xf.dtype)
            self.assertTrue(torch.equal(qkv_sq.view(torch.uint16), qkv_rep.view(torch.uint16)))

    def test_sharded_qkv_moe_prefetch_aot(self):
        from unittest import mock
        import jax
        from jax import lax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sds = lambda s, dt, p=P("model"): jax.ShapeDtypeStruct(
                s, dt, sharding=NamedSharding(mesh8, p)
            )
            sm_ag = jax.shard_map(
                lambda x, dep: (
                    lambda xb, db: (lax.all_gather(xb, "model", axis=0, tiled=False), db)
                )(*lax.optimization_barrier((x, dep))),
                mesh=mesh8,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )
            hlo_ag = (
                jax.jit(sm_ag)
                .lower(
                    sds((8 * 8192, 1280), jnp.float8_e4m3fn),
                    sds((8 * 1024, 8192), jnp.bfloat16),
                )
                .compile()
                .as_text()
            )
            self.assertIn("f8e4m3fn[65536,1280]", hlo_ag)

    def test_l61_pruned_prefetched_wqkvg_handoff(self):
        from types import SimpleNamespace
        from unittest import mock
        import torch
        from sglang_tpu.muse_prefill_kernels import integration as integ
        from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels

        for sharded_qkv in (False, True):
            gather_calls = 0
            seen_prefetched = []

            class _FakeOps:
                sum_stream = staticmethod(lambda x: x)

                @staticmethod
                def gather(t: torch.Tensor) -> torch.Tensor:
                    nonlocal gather_calls
                    gather_calls += 1
                    return torch.cat([t, t], dim=0)

                @staticmethod
                def gather_fp8_3d(t: torch.Tensor) -> torch.Tensor:
                    return torch.stack([t, t], dim=0)

            pk = MusePrefillKernels.__new__(MusePrefillKernels)
            torch.nn.Module.__init__(pk)
            pk.start = 0
            pk.end = 2
            pk.tp_size = 2
            pk.tp_rank = 0
            pk.a1_variant = "v10_sp"
            pk.a1_v10_sharded_gate = False
            pk.a1_v10_sharded_qkv = sharded_qkv
            pk.a1_rpa_layout = True
            pk.a1_ag_under_d = False
            pk.causal_chunk_stream = False
            pk.causal_chunk_spec = ""
            pk.l61_prune = True
            pk.debug_compare = False
            pk.debug_count = 0
            pk.debug_stats = False
            pk.eplb_calib_active = False
            pk._a1_skip = False
            pk._all_layers_on_kernels = False
            pk.exit_gather_bf16 = False
            pk.use_cm_perm = False
            pk.use_fp8_layers = False
            pk.stream_bf16 = False
            pk.rope_op = None
            pk.rope_own_op = None
            pk.ops = _FakeOps()
            pk.no_next_norm = torch.ones((4,), dtype=torch.bfloat16)

            w0 = SimpleNamespace(
                wqkv_fp8=torch.ones((4, 8), dtype=torch.float8_e4m3fn) if sharded_qkv else None,
                wqkvg=None if sharded_qkv else torch.ones((2, 4, 8), dtype=torch.float8_e4m3fn),
                wqkvg_scale=torch.ones((2, 1, 8), dtype=torch.float32),
                w_gate=torch.ones((2, 4, 4), dtype=torch.float8_e4m3fn),
                w_gate_fp8=None,
            )
            w1 = SimpleNamespace(
                wqkv_fp8=torch.full((4, 8), 2.0, dtype=torch.float8_e4m3fn) if sharded_qkv else None,
                wqkvg=None if sharded_qkv else torch.ones((2, 4, 8), dtype=torch.float8_e4m3fn),
                wqkvg_scale=torch.ones((2, 1, 8), dtype=torch.float32),
                w_gate=torch.ones((2, 4, 4), dtype=torch.float8_e4m3fn),
                w_gate_fp8=None,
            )
            pk.weights = [w0, w1]

            def _fake_layer(**kw):
                next_wq = kw.get("next_wqkv_fp8")
                if next_wq is None:
                    return kw["stream_shard"], kw["attn_in"]
                pf = torch.stack([next_wq, next_wq], dim=0)
                return kw["stream_shard"], kw["attn_in"], (None, pf)

            def _fake_l61_attn(**kw):
                seen_prefetched.append(kw.get("prefetched_wqkvg"))
                wqkvg_used = pk._resolve_wqkvg(kw["weights"], kw.get("prefetched_wqkvg"))
                self.assertEqual(tuple(wqkvg_used.shape), (2, 4, 8))
                return (
                    torch.zeros((128, 1, 2, 64), dtype=torch.bfloat16),
                    torch.zeros((128, 4), dtype=torch.bfloat16),
                    torch.zeros((128, 4), dtype=torch.float8_e4m3fn),
                )

            pk._layer = _fake_layer
            pk._l61_pruned_ulysses_v10_attn_inputs = _fake_l61_attn
            pk._prepare_valid_tokens = lambda *_a, **_kw: None
            pk._prepare_eplb_calib_tokens = lambda *_a, **_kw: None
            pk._init_nan_trap = lambda **_kw: None
            pk._emit_nan_trap = lambda *_a, **_kw: None
            pk._rope_tables = lambda *_a, **_kw: (
                torch.zeros((256, 128), dtype=torch.float32),
                torch.zeros((256, 128), dtype=torch.float32),
            )
            pk._gather = lambda t: torch.cat([t, t], dim=0)

            class _LayerNorm:
                def __init__(self):
                    self.weight = torch.ones((4,), dtype=torch.bfloat16)

                def __call__(self, x: torch.Tensor) -> torch.Tensor:
                    return x

            layer_obj = SimpleNamespace(
                self_attn=SimpleNamespace(
                    rotary_emb=object(),
                    num_heads=2,
                    attn=SimpleNamespace(k_scale=None, v_scale=None, layer_id=1),
                ),
                input_layernorm=_LayerNorm(),
            )
            decoder = SimpleNamespace(layers=[layer_obj, layer_obj], rotary_emb=object())
            fake_be = SimpleNamespace(
                write_kv_only=True,
                forward_metadata=SimpleNamespace(
                    kv_lens=torch.ones((1,), dtype=torch.int32),
                    cu_kv_lens=torch.tensor([0, 1], dtype=torch.int32),
                    page_indices=torch.zeros((4,), dtype=torch.int32),
                    distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
                ),
            )
            fwd_batch = SimpleNamespace(extend_seq_lens=torch.ones((1,), dtype=torch.int32))
            stream = torch.zeros((256, 4), dtype=torch.bfloat16)
            positions = torch.arange(256, dtype=torch.int32)
            exit_last_idx = torch.tensor([0], dtype=torch.int32)

            with (
                mock.patch.object(integ, "get_attn_backend", return_value=fake_be),
                mock.patch.object(
                    pk,
                    "_layer_l61_pruned",
                    wraps=pk._layer_l61_pruned,
                ) as wrap_l61,
            ):
                # Short-circuit after _l61_pruned_ulysses_v10_attn_inputs via sentinel on sum_stream
                try:
                    pk.ops.sum_stream = lambda _r: (_ for _ in ()).throw(RuntimeError("AFTER_HANDOFF"))
                    with self.assertRaisesRegex(RuntimeError, "AFTER_HANDOFF"):
                        pk.forward(
                            decoder,
                            positions,
                            stream,
                            fwd_batch,
                            exit_last_index=exit_last_idx,
                        )
                finally:
                    pk.ops.sum_stream = _FakeOps.sum_stream
                self.assertEqual(wrap_l61.call_count, 1)
                self.assertEqual(len(seen_prefetched), 1)
                if sharded_qkv:
                    self.assertIsNotNone(seen_prefetched[0])
                    self.assertEqual(gather_calls, 0)
                else:
                    self.assertIsNone(seen_prefetched[0])


if __name__ == "__main__":
    unittest.main()
