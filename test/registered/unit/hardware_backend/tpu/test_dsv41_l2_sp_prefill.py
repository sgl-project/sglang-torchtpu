# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_L2_SP_PREFILL (sp_prefill, sp_collectives): off by default with
no hook registered and the module not imported; on, its five hooks name targets
that exist; the ring reduce-scatter sums each rank's rows in the ring's order with
bf16 hops, the row all-gather is exact, neither lowers to partition-id and both
export for TPU on 8 CPU devices; through a 6-layer stack on 8 gloo ranks
(dsv41_l2_sp_prefill_cpu.py) the SP path writes the TP8 path's SWA, main-KV and
index-K pools and gives its logits bit for bit with an exact reduce, and drifts no
more than a bf16 ring all-reduce TP8 path with the bf16 ring; the boot gate names
what a layer lacks."""

import importlib
import json
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[5]
_HELPER = Path(__file__).with_name("dsv41_l2_sp_prefill_cpu.py")


def _env():
    env = dict(os.environ)
    paths = [str(ROOT / "python"), str(ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    env["JAX_PLATFORMS"] = "cpu"
    return env


def _results(proc) -> dict:
    if proc.returncode != 0 or "RESULTS" not in proc.stdout:
        raise AssertionError(proc.stderr[-4000:])
    return json.loads(proc.stdout.split("RESULTS", 1)[1])


class TestRegistration(CustomTestCase):
    def test_off_registers_nothing_and_imports_nothing(self):
        script = textwrap.dedent(
            """
            import sys
            from sglang_tpu.models.deepseek_v41 import hooks
            specs = hooks._sp_prefill_hook_specs()
            print("RESULTS", specs == [],
                  "sglang_tpu.models.deepseek_v41.sp_prefill" in sys.modules)
            """
        )
        env = _env()
        env.pop("SGLANG_TPU_DSV41_L2_SP_PREFILL", None)
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600
        )  # fmt: skip
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual(proc.stdout.split("RESULTS", 1)[1].split(), ["True", "False"])

    def test_on_hooks_name_existing_targets(self):
        from sglang_tpu.models.deepseek_v41 import hooks

        with tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True):
            specs = hooks._sp_prefill_hook_specs()
        self.assertEqual(len(specs), 5)
        for target, _, _ in specs:
            module, owner, name = target.rsplit(".", 2)
            cls = getattr(importlib.import_module(module), owner)
            self.assertTrue(callable(getattr(cls, name)), target)

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
        ):
            specs_lr = hooks._sp_prefill_hook_specs()
        self.assertEqual(len(specs_lr), 6)
        for target, _, _ in specs_lr:
            module, owner, name = target.rsplit(".", 2)
            cls = getattr(importlib.import_module(module), owner)
            self.assertTrue(callable(getattr(cls, name)), target)

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM.override(True),
        ):
            specs_le = hooks._sp_prefill_hook_specs()
        self.assertEqual(len(specs_le), 7)
        for target, _, _ in specs_le:
            module, owner, name = target.rsplit(".", 2)
            cls = getattr(importlib.import_module(module), owner)
            self.assertTrue(callable(getattr(cls, name)), target)


class TestCollectives(CustomTestCase):
    def test_ring_reduce_scatter_and_all_gather_on_8_devices(self):
        script = textwrap.dedent(
            """
            import os, json
            os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
            import jax, jax.numpy as jnp, numpy as np, ml_dtypes
            from jax import export
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.models.deepseek_v41 import sp_collectives as sc
            W, T, D = 8, 256, 640
            R = T // W
            mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
            put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("model")))
            rng = np.random.default_rng(0)
            parts = rng.standard_normal((W, T, D)).astype(ml_dtypes.bfloat16)
            rank = put(np.arange(W, dtype=np.int32))
            rs = jax.jit(sc.build_reduce_scatter(mesh, world=W))
            got = np.asarray(rs(put(parts.reshape(W * T, D)), rank)).reshape(W, R, D)
            # Block r's sum starts at rank r + 1 and goes round the ring; f32 adds, bf16 hops.
            want = np.empty_like(got)
            for r in range(W):
                acc = parts[(r + 1) % W, r * R:(r + 1) * R]
                for s in range(1, W):
                    acc = (acc.astype(np.float32)
                           + parts[(r + 1 + s) % W, r * R:(r + 1) * R].astype(np.float32)
                           ).astype(ml_dtypes.bfloat16)
                want[r] = acc
            rows = parts[0, :R * W].reshape(W * R, D)
            ag = jax.jit(sc.build_all_gather(mesh))
            out = {
                "rs": bool(np.array_equal(got, want)),
                "ag": bool(np.array_equal(np.asarray(ag(put(rows))), rows)),
            }
            rs_hlo = rs.lower(put(parts.reshape(W * T, D)), rank).as_text()
            ag_hlo = ag.lower(put(rows)).as_text()
            out["permutes"] = rs_hlo.count("collective_permute")
            out["partition_id"] = sum(h.count("partition_id") for h in (rs_hlo, ag_hlo))
            export.export(rs, platforms=["tpu"])(put(parts.reshape(W * T, D)), rank)
            export.export(ag, platforms=["tpu"])(put(rows))
            # Packed s32[256, 12] all-gather used by SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.
            packed = rng.integers(-1000, 1000, size=(W * 256, 12), dtype=np.int32)
            out["ag_i32"] = bool(np.array_equal(np.asarray(ag(put(packed))), packed))
            ag_i32_hlo = ag.lower(put(packed)).as_text()
            out["partition_id"] += ag_i32_hlo.count("partition_id")
            export.export(ag, platforms=["tpu"])(put(packed))
            # Packed f32[256, 1024] (ratio-2) and bf16[256, 640] (ratio-1) all-gathers
            # used by SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP.
            kv_r2 = rng.standard_normal((W * 256, 1024)).astype(np.float32)
            out["ag_f32_r2"] = bool(np.array_equal(np.asarray(ag(put(kv_r2))), kv_r2))
            out["partition_id"] += ag.lower(put(kv_r2)).as_text().count("partition_id")
            export.export(ag, platforms=["tpu"])(put(kv_r2))
            kv_r1 = rng.standard_normal((W * 256, 640)).astype(ml_dtypes.bfloat16)
            out["ag_bf16_r1"] = bool(np.array_equal(np.asarray(ag(put(kv_r1))), kv_r1))
            out["partition_id"] += ag.lower(put(kv_r1)).as_text().count("partition_id")
            export.export(ag, platforms=["tpu"])(put(kv_r1))
            print("RESULTS" + json.dumps(out))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=_env(), timeout=900
        )  # fmt: skip
        r = _results(proc)
        self.assertEqual(
            r,
            {
                "rs": True,
                "ag": True,
                "ag_i32": True,
                "ag_f32_r2": True,
                "ag_bf16_r1": True,
                "permutes": 7,
                "partition_id": 0,
            },
        )


class TestSpMatchesTp8(CustomTestCase):
    def _run(self, ring):
        proc = subprocess.run(
            [sys.executable, str(_HELPER), json.dumps({"ring": ring})],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r = _results(proc)
        self.assertNotIn("error", r, r.get("error"))
        self.assertTrue(r["ranks_identical_pools"] and r["ranks_identical_logits"])
        # Narrowed at L0, L2 (after the capture gather), L3 (after Engram); gathered
        # before L2 (capture), L3 (Engram) and L4 (late_layer_start).
        self.assertEqual(r["calls"], {"narrow": 3, "gather": 3})
        self.assertEqual(r["chunk_rows_written"], 230 * 6)
        return r

    def test_exact_reduce_is_bitwise(self):
        r = self._run("exact")
        for name in ("residual", "logits", "main", "index_k"):
            self.assertTrue(r[name]["bitwise"], (name, r[name]))
        self.assertEqual(len(r["swa"]), 6)
        for i, swa in enumerate(r["swa"]):
            self.assertTrue(swa["bitwise"], (i, swa))
        self.assertEqual(len(r["aux"]), 2)
        self.assertTrue(all(a["bitwise"] for a in r["aux"]))

    def test_bf16_ring_drifts_as_a_bf16_all_reduce(self):
        r = self._run("bf16")
        base = r["tp8_bf16_ring_ar"]
        # Pools written before any reduction stay bitwise (layer 0, its main KV).
        self.assertTrue(r["swa"][0]["bitwise"] and r["main"]["bitwise"])
        self.assertLessEqual(r["logits"]["rel_l2"], 1.1 * base["logits"]["rel_l2"])
        for got, ref in zip(r["swa"][1:], base["swa_rel_l2"][1:]):
            self.assertLessEqual(got["rel_l2"], 1.1 * ref)

    def test_sp25_local_cuts_exact_reduce_is_bitwise(self):
        proc = subprocess.run(
            [sys.executable, str(_HELPER), json.dumps({"ring": "exact", "sp25": True})],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r = _results(proc)
        self.assertNotIn("error", r, r.get("error"))
        self.assertTrue(r["ranks_identical_pools"] and r["ranks_identical_logits"])
        # L3 Engram stays local: narrowed at L0 and L2 (after capture), gathered
        # only before L2 (capture) and L4 (late_layer_start).
        self.assertEqual(r["calls"], {"narrow": 2, "gather": 2})
        self.assertEqual(r["engram_seen_rows"], [32])
        for name in ("residual", "logits", "main", "index_k"):
            self.assertTrue(r[name]["bitwise"], (name, r[name]))
        self.assertEqual(len(r["swa"]), 6)
        for i, swa in enumerate(r["swa"]):
            self.assertTrue(swa["bitwise"], (i, swa))
        self.assertEqual(len(r["aux"]), 2)
        self.assertTrue(all(a["bitwise"] for a in r["aux"]))


class TestBootGate(CustomTestCase):
    def test_layer_problems_name_what_is_missing(self):
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        f8 = torch.float8_e4m3fn

        class MQALayer:
            is_dsv41, use_mega_attention, fuse_wqa_wkv = True, False, True
            n_heads, n_local_heads, n_local_groups, head_dim, q_lora_rank = 64, 8, 1, 512, 1280

        class DeepseekV2MoE:
            reduce_results, _shared_expert_tp1, dp_local_forward = True, True, None

        attn = MQALayer()
        attn.wq_b = SimpleNamespace(
            weight=torch.empty(1280, 4096, dtype=f8), weight_scale=torch.empty(4096)
        )
        attn.wo_b = SimpleNamespace(
            linear=SimpleNamespace(weight=torch.empty(1024, 5120, dtype=f8), weight_scale=torch.empty(5120))
        )  # fmt: skip
        attn.attn_sink = torch.empty(64)
        layer = SimpleNamespace(self_attn=attn, mlp=DeepseekV2MoE())
        self.assertEqual(
            sp.layer_problems(layer),
            [
                "no TP8 FP8 wo_a (SGLANG_TPU_DSV41_TP8_WO_A_FP8=1)",
                "replicated (TP1) shared expert",
            ],
        )
        attn.dsv41_tp8_wa = torch.empty(4096, 1024, dtype=f8)
        layer.mlp._shared_expert_tp1 = False
        self.assertEqual(sp.layer_problems(layer), [])

    def test_build_layer_copies_base_contiguous_and_bitwise(self):
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        gen = torch.Generator().manual_seed(7)
        q_lora, local_q, o_lora, hidden = 16, 32, 8, 24
        f8 = torch.float8_e4m3fn

        shards = {
            "wq_b": torch.randn(sp.WORLD, q_lora, local_q, generator=gen).to(f8),
            "wq_b_s": torch.randn(sp.WORLD, local_q, generator=gen).abs() + 0.1,
            "wa": torch.randn(sp.WORLD, local_q, o_lora, generator=gen).to(f8),
            "sa": torch.randn(sp.WORLD, o_lora, generator=gen).abs() + 0.1,
            "wb": torch.randn(sp.WORLD, o_lora, hidden, generator=gen).to(f8),
            "sb": torch.randn(sp.WORLD, hidden, generator=gen).abs() + 0.1,
        }
        attn = SimpleNamespace(
            wq_b=SimpleNamespace(
                weight=shards["wq_b"][0],
                weight_scale=shards["wq_b_s"][0].reshape(local_q, 1),
            ),
            dsv41_tp8_wa=shards["wa"][0],
            dsv41_tp8_sa=shards["sa"][0].reshape(o_lora, 1),
            wo_b=SimpleNamespace(
                linear=SimpleNamespace(
                    weight=shards["wb"][0],
                    weight_scale=shards["sb"][0].reshape(hidden, 1),
                )
            ),
        )
        # Return per-key stacked shards matching rank order (simulate _gather_shards).
        by_shape = {
            (q_lora, local_q): shards["wq_b"],
            (local_q,): shards["wq_b_s"],
            (local_q, o_lora): shards["wa"],
            (o_lora,): shards["sa"],
            (o_lora, hidden): shards["wb"],
            (hidden,): shards["sb"],
        }

        def fake_gather(t):
            self.assertEqual(t.device.type, "cpu")
            return by_shape[tuple(t.shape)].clone()

        extra = sp.build_layer_copies(attn, fake_gather)
        ref_wq_b = shards["wq_b"].permute(1, 0, 2).reshape(q_lora, -1).contiguous()
        ref_wq_b_s = shards["wq_b_s"].reshape(-1).contiguous()
        expected = {
            sp.WQ_B: ref_wq_b,
            sp.WQ_B_SCALE: ref_wq_b_s,
            sp.WO_A: shards["wa"],
            sp.WO_A_SCALE: shards["sa"],
            sp.WO_B: shards["wb"],
            sp.WO_B_SCALE: shards["sb"],
        }
        self.assertEqual(
            extra, sum(v.numel() * v.element_size() for v in expected.values())
        )
        for name, ref in expected.items():
            param = getattr(attn, name)
            self.assertIsInstance(param, torch.nn.Parameter)
            self.assertTrue(param.is_contiguous(), name)
            self.assertIsNone(param.data._base, f"{name} must be a plain base tensor")
            self.assertEqual(param.dtype, ref.dtype, name)
            self.assertEqual(tuple(param.shape), tuple(ref.shape), name)
            self.assertTrue(
                torch.equal(param.data.view(torch.uint8), ref.view(torch.uint8)),
                f"{name} bit mismatch",
            )


class TestLocalSpRouter(CustomTestCase):
    """SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER: each rank runs the MoE router
    (gate + vision_topk) on its own local rows and all-gathers the packed
    (topk_weights, topk_ids) pair; bitwise identical to the 2048-row router
    across all 8 ranks (including padding bounds crossing a rank boundary) and
    untouched on decode/verify."""

    def test_local_router_matches_full_2048_router_bitwise(self):
        from unittest import mock

        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe.topk import TopKConfig
        from sglang.srt.models.deepseek_v2 import MoEOutput
        from sglang.srt.multimodal.dsv41 import vl_routing
        from sglang_tpu.hooks import moe_topk as moe_topk_hook
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.get())
        W, T, H, E, K, IMAGE = sp.WORLD, 2048, 64, 384, 6, 99
        R = T // W  # 256 local rows per rank
        g = torch.Generator().manual_seed(17)
        x_full = torch.randn(T, H, generator=g).bfloat16()
        input_ids = torch.where(torch.rand(T, generator=g) < 0.25, IMAGE, 7)
        # Padding boundary inside rank 5 (5 * 256 + 113 = 1393).
        non_padded = torch.tensor(5 * R + 113, dtype=torch.int32)
        gate_w = torch.randn(H, E, generator=g) * (H ** -0.5)
        bias_text = (torch.randn(E, generator=g) * 0.05).bfloat16()
        bias_vl = (torch.randn(E, generator=g) * 0.05).bfloat16()

        topk_cfg = TopKConfig(
            top_k=K,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0),
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
            scoring_func="sqrtsoftplus",
        )
        gate_seen_rows = []

        class _Gate:
            e_score_correction_bias = bias_text
            e_score_correction_bias_vl = bias_vl

            def __call__(self, x, alloc=None):
                del alloc
                gate_seen_rows.append(int(x.shape[0]))
                return x.float() @ gate_w

        class _Experts:
            should_fuse_routed_scaling_factor_in_topk = True
            quant_method = object()
            moe_runner_config = SimpleNamespace(inplace=False)

            def __call__(self, h, topk_output):
                # Deterministic row-wise function of (h, topk_weights, topk_ids).
                scale = (
                    topk_output.topk_weights
                    * (topk_output.topk_ids.float() + 2.0) * 1e-3
                ).sum(dim=-1, keepdim=True)
                return (h.float() * scale).to(h.dtype)

        class _MLP:
            is_hash = False
            _fuse_shared_experts_inside_sbo = False
            _shared_expert_tp1 = False
            routed_scaling_factor = 2.5
            layer_id = 0
            config = SimpleNamespace(image_token_id=IMAGE)
            gate = _Gate()
            topk = SimpleNamespace(
                routing_inputs=lambda: (non_padded, None), topk_config=topk_cfg
            )
            experts = _Experts()

            def _forward_shared_experts(self, h, alloc=None):
                del alloc
                return (h.float() * 0.25).to(h.dtype)

            def forward_normal(
                self,
                h,
                gemm_output_zero_allocator=None,
                input_ids=None,
                input_ids_global=None,
                skip_shared_experts=False,
                use_vision_topk=True,
                return_moe_output=False,
                leave_output_sum=False,
            ):
                logits = self.gate(h, gemm_output_zero_allocator)
                tk = vl_routing.vision_topk(self, logits, input_ids_global)
                routed = self.experts(h, tk)
                shared = (
                    None
                    if skip_shared_experts
                    else self._forward_shared_experts(h, gemm_output_zero_allocator)
                )
                return MoEOutput(routed, shared, self.experts, self.routed_scaling_factor, False)

        mlp = _MLP()
        layer = SimpleNamespace(mlp=mlp)

        def run_moe_dp_sync(lyr, h, fb, *, input_ids=None, input_ids_global=None, return_moe_output=False):
            return sp.moe_forward_normal(
                _MLP.forward_normal,
                lyr.mlp,
                h,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                use_vision_topk=True,
                return_moe_output=return_moe_output,
            )

        # Decode/verify (no active SP forward): moe_forward_normal passes straight through.
        orig_mock = mock.Mock(return_value="decode_passthrough")
        self.assertEqual(
            sp.moe_forward_normal(orig_mock, mlp, x_full[:6], return_moe_output=True),
            "decode_passthrough",
        )
        orig_mock.assert_called_once()

        # Reference: replicated 2048-row router + experts + shared.
        with mock.patch.object(vl_routing, "is_cuda", return_value=False):
            ref_logits = mlp.gate(x_full)
            ref_tk = vl_routing.vision_topk(mlp, ref_logits, input_ids)
            ref_out = mlp.forward_normal(
                x_full, input_ids=input_ids, input_ids_global=input_ids, return_moe_output=True
            ).get_merged()

            # Test both plain vision_topk and composed with ROUTER_TOPK_PREFILL_NO_GATHER=1.
            orig_vision_topk = getattr(
                vl_routing.vision_topk, "__wrapped__", vl_routing.vision_topk
            )

            def hooked_vision_topk(*a, **kw):
                return moe_topk_hook.vision_topk(orig_vision_topk, *a, **kw)

            for no_gather in (False, True):
                with (
                    self.subTest(prefill_no_gather=no_gather),
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.override(no_gather),
                    mock.patch.object(vl_routing, "vision_topk", hooked_vision_topk),
                ):
                    gate_seen_rows.clear()
                    # Run local router on each of the 8 ranks' 256-row slices, then simulate all_gather.
                    local_packed = []
                    for r in range(W):
                        model_stub = SimpleNamespace(
                            dspark_layers_to_capture=(),
                            layers=[SimpleNamespace(engram=None)],
                        )
                        captured = []

                        def capture_ag(t):
                            captured.append(t)
                            # Return dummy gathered shape for the first pass; verify below.
                            return t.repeat(W, *([1] * (t.dim() - 1)))

                        fwd = sp._Forward(
                            model_stub,
                            T,
                            torch.tensor(r, dtype=torch.int64),
                            1,
                            sp.Collectives(capture_ag, lambda t, rk: t[:R]),
                        )
                        sp._run_local_router(fwd, mlp, x_full[r * R : (r + 1) * R], input_ids)
                        self.assertEqual(len(captured), 1)
                        self.assertEqual(tuple(captured[0].shape), (R, 2 * K))
                        self.assertEqual(captured[0].dtype, torch.int32)
                        local_packed.append(captured[0])
                    # Gate only ever saw 256 local rows, never 2048.
                    self.assertEqual(gate_seen_rows, [R] * W)

                    # True 8-rank all_gather of the packed [256, 12] slices -> [2048, 12].
                    gathered_all = torch.cat(local_packed, dim=0)
                    got_w = gathered_all[:, :K].contiguous().view(torch.float32)
                    got_ids = gathered_all[:, K:].contiguous()
                    self.assertTrue(torch.equal(got_ids, ref_tk.topk_ids))
                    self.assertTrue(
                        torch.equal(got_w.view(torch.int32), ref_tk.topk_weights.view(torch.int32))
                    )
                    self.assertEqual((got_w - ref_tk.topk_weights).abs().max().item(), 0.0)

                    # End-to-end sp_moe + moe_forward_normal for rank 0 with real gathered slices.
                    gate_seen_rows.clear()

                    def sim_ag(t):
                        if t.dtype == torch.int32 and t.shape == (R, 2 * K):
                            return gathered_all
                        return x_full

                    model_stub = SimpleNamespace(
                        dspark_layers_to_capture=(),
                        layers=[SimpleNamespace(engram=None)],
                    )
                    fwd = sp._Forward(
                        model_stub,
                        T,
                        torch.tensor(0, dtype=torch.int64),
                        1,
                        sp.Collectives(sim_ag, lambda t, rk: t[:R]),
                    )
                    sp._ACTIVE.append(fwd)
                    try:
                        out_r0 = sp.sp_moe(
                            fwd,
                            run_moe_dp_sync,
                            layer,
                            x_full[:R],
                            None,
                            input_ids=input_ids,
                            input_ids_global=input_ids,
                        )
                    finally:
                        sp._ACTIVE.remove(fwd)
                    self.assertTrue(fwd.local_router)
                    self.assertEqual(gate_seen_rows, [R])
                    self.assertTrue(torch.equal(out_r0, ref_out[:R]))
                    self.assertEqual((out_r0.float() - ref_out[:R].float()).abs().max().item(), 0.0)


class TestSp25BitwiseLocalCuts(CustomTestCase):
    """SP Prefill v2.5 bitwise, zero-Pallas local-row cuts:
    - SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP (ratio-2 & ratio-1)
    - SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM (HBM-staged & host-staged)
    - SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK (incl. NaN/inf pad rows)
    All default off, excluded from MEGA_V4_BITWISE_BUNDLE, compile-cache keyed,
    0.0 bit-exact at T=2048 (256 rows/rank x 8 ranks) across bs=1..4 extend
    shapes, and zero impact on decode/verify (bs=1,2,3,4)."""

    def test_flags_default_off_excluded_from_bundle_and_compile_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        flags = (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP,
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM,
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK,
        )
        for f in flags:
            self.assertFalse(f.get(), f.name)
            self.assertNotIn(f.name, compile_cache._ENV_FIELDS_NOT_KEYED)

        # Excluded from MEGA_V4_BITWISE_BUNDLE even when L2_SP_PREFILL=1.
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        ):
            self.assertFalse(sp.local_kv_comp_enabled())
            self.assertFalse(sp.local_engram_enabled())
            self.assertFalse(sp.defer_oproj_mask_enabled())

        # Each flag changes the compile-cache TPU env digest.
        base_digest = compile_cache.tpu_kernel_inputs_digest()
        for f in flags:
            with f.override(True):
                self.assertNotEqual(
                    compile_cache.tpu_kernel_inputs_digest(), base_digest, f.name
                )

    def test_local_kv_comp_ratio2_and_ratio1_bitwise_2048_bs1_to_4(self):
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
            DeepseekV41Compressor,
            RMSNorm,
        )
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp
        from sglang_tpu.models.deepseek_v41.attention_backend import (
            DSV41TPUAttnBackend,
            DSV41TPUForwardMetadata,
            LowRatioMetadata,
        )

        W, T = sp.WORLD, 2048
        R = T // W  # 256 local rows/rank
        H, D, DK, RING = 64, 128, 64, 2
        g = torch.Generator().manual_seed(42)

        angles = torch.arange(4096)[:, None] * (10000.0 ** (-torch.arange(32) / 32))[None]
        freqs_cis = torch.polar(torch.ones(4096, 32), angles.float())

        class _StateRing:
            def __init__(self, num_reqs, ring_size, width, init_buf):
                self.ring_size = ring_size
                self.num_reqs = num_reqs
                self.kv_score_buffer = SimpleNamespace(kv_score=init_buf.clone())

            def translate_from_req_position_to_state_loc(self, req, pos):
                valid = (req > 0) & (pos >= 0)
                slot = (req * self.ring_size + (pos % self.ring_size)).clamp(min=0)
                return torch.where(valid, slot, torch.full_like(slot, -1))

            def get_state_by_state_loc(self, locs):
                buf = self.kv_score_buffer.kv_score
                safe = locs.clamp(min=0).long()
                gathered = buf[safe]
                zero = torch.zeros_like(gathered)
                kv_score = torch.where((locs >= 0)[:, None], gathered, zero)
                return SimpleNamespace(
                    kv_score=kv_score,
                    kv=kv_score[:, :D],
                    score=kv_score[:, D:],
                )

        class _Pool:
            def __init__(self, n_slots, init_ring):
                self.main_words = torch.zeros(n_slots, D, dtype=torch.bfloat16)
                self.main_scales = torch.ones(n_slots, dtype=torch.float32)
                self.index_k = torch.zeros(n_slots, DK, dtype=torch.bfloat16)
                self.state = _StateRing(8, RING, 2 * D, init_ring)

            def get_main_kv(self, layer_id):
                del layer_id
                return self.main_words, self.main_scales

            def get_index_k(self, layer_id):
                del layer_id
                return self.index_k

            def index_k_layout(self, layer_id):
                del layer_id
                return (0, 0, 0, 128)

            def index_source(self, layer_id):
                return (2, layer_id)

            def get_attention_compress_states(self, layer_id):
                del layer_id
                return self.state

        class _Csa2Ops:
            def publish_main(self, words, scales, records, latent):
                out_w = words.clone()
                out_s = scales.clone()
                keep = records >= 0
                out_w[records[keep].long()] = latent[keep].to(out_w.dtype)
                out_s[records[keep].long()] = latent[keep].float().abs().amax(dim=-1)
                return out_w, out_s

            def write_rows(self, buf, slots, values, _carried):
                out = buf.clone()
                keep = slots >= 0
                out[slots[keep].long()] = values[keep].to(out.dtype)
                return out

        class _IndexerOps:
            def write_index_k(self, index_k, records, keys, _layout):
                out = index_k.clone()
                keep = records >= 0
                out[records[keep].long()] = keys[keep].to(out.dtype)
                return out

        # Exercise single-req (bs=1) and multi-req (bs=2, 3, 4) shapes straddling
        # 256-row rank boundaries with odd/even prefix offsets, folded replay
        # compress_valid=False holes, and trailing padding rows.
        shapes = [
            ("bs1_full", [(13, 2048)]),
            ("bs2_straddle_pad", [(101, 777), (0, 1003)]),
            ("bs3_mixed", [(500, 311), (17, 640), (204, 513)]),
            ("bs4_multi_boundary", [(0, 255), (99, 257), (31, 512), (400, 600)]),
        ]
        init_ring = torch.randn(20, 2 * D, generator=g, dtype=torch.float32)

        for ratio in (2, 1):
            comp = DeepseekV41Compressor(
                H, D, compress_ratio=ratio, eps=1e-6, fused_compress=False
            )
            with torch.no_grad():
                comp.wkv.weight.copy_(torch.randn(D, H, generator=g).bfloat16() * 0.1)
                if ratio == 2:
                    comp.wgate.weight.copy_(torch.randn(D, H, generator=g).bfloat16() * 0.1)
                comp.norm.weight.copy_((1.0 + 0.05 * torch.randn(D, generator=g)))
            wk = torch.nn.Linear(D, DK, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                wk.weight.copy_(torch.randn(DK, D, generator=g).bfloat16() * 0.1)
            k_norm = RMSNorm(DK, 1e-6)
            with torch.no_grad():
                k_norm.weight.copy_(1.0 + 0.05 * torch.randn(DK, generator=g))
            indexer = SimpleNamespace(owns_k=True, wk=wk, k_norm=k_norm)
            attn = SimpleNamespace(
                layer_id=2,
                compress_ratio=ratio,
                compressor=comp,
                indexer=indexer,
                freqs_cis=freqs_cis,
            )

            for shape_name, reqs in shapes:
                with self.subTest(ratio=ratio, shape=shape_name):
                    positions, req_ids, starts = [], [], [0]
                    for idx, (pref, n) in enumerate(reqs):
                        positions.extend(range(pref, pref + n))
                        req_ids.extend([idx] * n)
                        starts.append(starts[-1] + n)
                    real = len(positions)
                    positions.extend([0] * (T - real))
                    req_ids.extend([-1] * (T - real))
                    pos = torch.tensor(positions, dtype=torch.int32)
                    tok_rows = torch.tensor(req_ids, dtype=torch.int32)
                    valid = tok_rows >= 0
                    # Mark a few interior positions compress_valid=False (folded replay).
                    compress_valid = valid.clone()
                    if real > 300:
                        compress_valid[254:258] = False
                    out_loc = torch.where(
                        valid,
                        torch.arange(T, dtype=torch.int32) + 1,
                        torch.full((T,), -1, dtype=torch.int32),
                    )
                    if ratio == 2:
                        # Only odd positions write compressed ratio-2 records.
                        out_loc = torch.where(
                            valid & ((pos % 2) == 1),
                            (torch.arange(T, dtype=torch.int32) // 2) + 1,
                            torch.full((T,), -1, dtype=torch.int32),
                        )
                    md = DSV41TPUForwardMetadata(
                        positions=pos,
                        query_start_loc=torch.tensor(starts, dtype=torch.int32),
                        token_rows=tok_rows,
                        token_req_pool=torch.where(valid, tok_rows + 1, torch.zeros_like(tok_rows)),
                        valid=valid,
                        compress_valid=compress_valid,
                        out_cache_loc=out_loc.clamp(min=0),
                        full_pages=torch.zeros(len(reqs), 8, dtype=torch.int32),
                        swa_pages=torch.zeros(len(reqs), 32, dtype=torch.int32),
                        swa_minimum=torch.zeros(len(reqs), dtype=torch.int32),
                        low_ratio={
                            ratio: LowRatioMetadata(
                                out_loc=out_loc,
                                lengths=torch.where(valid, pos + 1, torch.zeros_like(pos)),
                                index_pages=torch.zeros(len(reqs), 16, dtype=torch.int32),
                            )
                        },
                    )
                    x_full = torch.randn(T, H, generator=g).bfloat16()

                    # Baseline: L2_SP_PREFILL=1 full-row _compress_and_publish.
                    ref_pool = _Pool(T + 16, init_ring)
                    ref_be = object.__new__(DSV41TPUAttnBackend)
                    ref_be.token_to_kv_pool = ref_pool
                    ref_be.csa2_ops = _Csa2Ops()
                    ref_be.indexer_ops = _IndexerOps()
                    ref_be._compress_and_publish(layer=attn, x=x_full, metadata=md)

                    # Local KV compressor across all 8 ranks: record exact AG shapes & inputs.
                    ag_slices = []
                    ag_shapes = []
                    seen_proj_rows = []
                    orig_project = comp.project

                    def spy_project(inp):
                        seen_proj_rows.append(int(inp.shape[0]))
                        return orig_project(inp)

                    comp.project = spy_project
                    try:
                        # Pass 1: collect every rank's local AG payload.
                        for r in range(W):
                            model_stub = SimpleNamespace(
                                dspark_layers_to_capture=(),
                                layers=[SimpleNamespace(engram=None)],
                            )
                            captured = []

                            def cap_ag(t):
                                captured.append(t.clone())
                                ag_shapes.append((tuple(t.shape), t.dtype))
                                return t.repeat(W, *([1] * (t.dim() - 1)))

                            fwd = sp._Forward(
                                model_stub,
                                T,
                                torch.tensor(r, dtype=torch.int64),
                                1,
                                sp.Collectives(cap_ag, lambda t, rk: t[:R]),
                            )
                            tmp_pool = _Pool(T + 16, init_ring)
                            tmp_be = object.__new__(DSV41TPUAttnBackend)
                            tmp_be.token_to_kv_pool = tmp_pool
                            tmp_be.csa2_ops = _Csa2Ops()
                            tmp_be.indexer_ops = _IndexerOps()
                            sp._compress_and_publish_local(
                                fwd, tmp_be, attn, x_full[r * R : (r + 1) * R], fwd.local_metadata(md), md
                            )
                            self.assertEqual(len(captured), 1)
                            ag_slices.append(captured[0])
                    finally:
                        comp.project = orig_project

                    if ratio == 2:
                        self.assertEqual(seen_proj_rows, [R] * W)
                        self.assertTrue(all(s == ((R, 2 * D), torch.float32) for s in ag_shapes))
                    else:
                        self.assertTrue(all(s == ((R, D + DK), torch.bfloat16) for s in ag_shapes))

                    # Pass 2: real 8-rank concatenated AG payload verified on rank 0 & rank 7.
                    gathered = torch.cat(ag_slices, dim=0)
                    for r in (0, W - 1):
                        model_stub = SimpleNamespace(
                            dspark_layers_to_capture=(),
                            layers=[SimpleNamespace(engram=None)],
                        )
                        fwd = sp._Forward(
                            model_stub,
                            T,
                            torch.tensor(r, dtype=torch.int64),
                            1,
                            sp.Collectives(lambda _t: gathered, lambda t, rk: t[:R]),
                        )
                        got_pool = _Pool(T + 16, init_ring)
                        got_be = object.__new__(DSV41TPUAttnBackend)
                        got_be.token_to_kv_pool = got_pool
                        got_be.csa2_ops = _Csa2Ops()
                        got_be.indexer_ops = _IndexerOps()
                        sp._compress_and_publish_local(
                            fwd, got_be, attn, x_full[r * R : (r + 1) * R], fwd.local_metadata(md), md
                        )
                        self.assertTrue(
                            torch.equal(
                                got_pool.main_words.view(torch.uint8),
                                ref_pool.main_words.view(torch.uint8),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                got_pool.main_scales.view(torch.int32),
                                ref_pool.main_scales.view(torch.int32),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                got_pool.index_k.view(torch.uint8),
                                ref_pool.index_k.view(torch.uint8),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                got_pool.state.kv_score_buffer.kv_score.view(torch.int32),
                                ref_pool.state.kv_score_buffer.kv_score.view(torch.int32),
                            )
                        )

    def test_local_engram_hbm_and_host_staged_bitwise_2048_and_decode_untouched(self):
        from unittest import mock

        from sglang.srt.layers import engram as engram_mod
        from sglang_tpu.models.deepseek_v41 import engram_host, sp_prefill as sp

        W, T, HEADS, EDIM, HC, DIM, IMAGE = sp.WORLD, 2048, 24, 32, 4, 64, 999
        R = T // W  # 256 local rows/rank
        g = torch.Generator().manual_seed(77)

        # Verify full_rows_before drops Engram-only layers, keeps capture + stop.
        layers = [SimpleNamespace(engram=None) for _ in range(20)]
        layers[1].engram = object()
        layers[14].engram = object()
        model_stub = SimpleNamespace(layers=layers, dspark_layers_to_capture=[37, 38, 39])
        self.assertEqual(sp.full_rows_before(model_stub, 20, local_engram=False), frozenset({1, 14, 20}))
        self.assertEqual(sp.full_rows_before(model_stub, 20, local_engram=True), frozenset({20}))
        # If an Engram layer were also captured, it stays in full_rows_before.
        model_cap = SimpleNamespace(layers=layers, dspark_layers_to_capture=[14])
        self.assertEqual(sp.full_rows_before(model_cap, 20, local_engram=True), frozenset({14, 20}))

        # Build finite synthetic MXFP4 packed words for all 2048 tokens (valid
        # E8M0 scale bytes in [120, 134] so unpacked values are 100% finite).
        row_words = engram_host.packed_row_words(HEADS, EDIM, 1, mxfp4=True)
        raw_bytes = HEADS * (EDIM // 2)
        scale_bytes = HEADS * (EDIM // 32)
        tail_bytes = row_words * 4 - raw_bytes - scale_bytes
        raw_u8 = torch.randint(0, 256, (T, raw_bytes), dtype=torch.uint8, generator=g)
        scale_u8 = torch.randint(120, 135, (T, scale_bytes), dtype=torch.uint8, generator=g)
        parts = [raw_u8, scale_u8]
        if tail_bytes > 0:
            parts.append(torch.full((T, tail_bytes), 255, dtype=torch.uint8))
        full_packed = torch.cat(parts, dim=1).contiguous().view(torch.int32).reshape(-1)
        full_hash_ids = torch.arange(T, dtype=torch.int32).unsqueeze(1).expand(T, HEADS).contiguous()
        x_full = torch.randn(T, HC, DIM, generator=g).bfloat16()
        input_ids = torch.where(torch.rand(T, generator=g) < 0.1, IMAGE, 42)

        wkv_w = torch.randn(HEADS * EDIM, (HC + 1) * DIM, generator=g).bfloat16() * 0.05
        q_w = (1.0 + 0.1 * torch.randn(HC, DIM, generator=g)).bfloat16()
        k_w = (1.0 + 0.1 * torch.randn(HC, DIM, generator=g)).bfloat16()
        wkv_seen = []

        class _FakeEmbed:
            dim = EDIM
            mxfp4 = True
            tpu_hash_index = 0
            staged_by_scheduler = False
            tpu_hbm_rank = torch.zeros(1, 1, dtype=torch.int32)
            tpu_hbm_table = torch.zeros(1, dtype=torch.int32)
            tpu_hbm_scales = torch.zeros(1, dtype=torch.int32)

            def __init__(self, use_hbm):
                self.tpu_hbm_op = (lambda h, *_: full_packed) if use_hbm else None

            def __call__(self, indices, forward_batch, cp_all_tokens=False):
                del cp_all_tokens
                return engram_host.staged_lookup(self, indices, forward_batch.staged)

        class _FakeEngram:
            def __init__(self, use_hbm):
                self.embed = _FakeEmbed(use_hbm)
                self.q_weight = q_w
                self.k_weight = k_w
                self.eps = 1e-6
                self.clamp_value = 1e-6
                self.image_token_id = IMAGE

            def wkv(self, inp):
                wkv_seen.append(int(inp.shape[0]))
                return (inp.float() @ wkv_w.float()).to(torch.bfloat16), None

            def forward(self, x, hash_ids, forward_batch=None, *, input_ids, cp_all_tokens=False):
                emb = self.embed(hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)
                kv, _ = self.wkv(emb.flatten(-2))
                return engram_mod.engram_gate(
                    x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value,
                    input_ids, self.image_token_id,
                )

        for use_hbm in (True, False):
            with (
                self.subTest(use_hbm=use_hbm),
                tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(65536),
            ):
                eng = _FakeEngram(use_hbm)
                staged_word = full_hash_ids.reshape(-1) if use_hbm else full_packed
                fb = SimpleNamespace(staged=[staged_word])
                ref_out = eng.forward(x_full, full_hash_ids, fb, input_ids=input_ids)

                # Decode/verify (bs=1,2,3,4 -> 6,12,18,24 rows): no active SP
                # forward, engram_forward passes straight through untouched.
                with (
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM.override(True),
                ):
                    for bs in (1, 2, 3, 4):
                        rows_v = bs * 6
                        self.assertIsNone(sp.local_engram_forward(rows_v))
                        orig_mock = mock.Mock(return_value="decode_ok")
                        got = sp.engram_forward(
                            orig_mock,
                            eng,
                            x_full[:rows_v],
                            full_hash_ids[:rows_v],
                            fb,
                            input_ids=input_ids[:rows_v],
                        )
                        self.assertEqual(got, "decode_ok")
                        orig_mock.assert_called_once()

                # Active SP forward at T=2048: every rank runs on 256 local rows.
                wkv_seen.clear()
                with (
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM.override(True),
                ):
                    for r in range(W):
                        fwd = sp._Forward(
                            model_stub,
                            T,
                            torch.tensor(r, dtype=torch.int64),
                            20,
                            sp.Collectives(lambda t: t, lambda t, rk: t),
                        )
                        sp._ACTIVE.append(fwd)
                        try:
                            got_r = sp.engram_forward(
                                _FakeEngram.forward,
                                eng,
                                x_full[r * R : (r + 1) * R],
                                full_hash_ids,
                                fb,
                                input_ids=input_ids,
                            )
                        finally:
                            sp._ACTIVE.remove(fwd)
                        self.assertTrue(fwd.local_engram)
                        ref_r = ref_out[r * R : (r + 1) * R]
                        self.assertTrue(torch.isfinite(got_r).all())
                        self.assertTrue(
                            torch.equal(got_r.view(torch.uint8), ref_r.view(torch.uint8))
                        )
                        self.assertEqual((got_r.float() - ref_r.float()).abs().max().item(), 0.0)
                self.assertEqual(wkv_seen, [R] * W)

    def test_defer_oproj_mask_bitwise_2048_with_nan_inf_padding(self):
        from unittest import mock

        from sglang_tpu import fp8_linear as fp8_module
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        W, R, H_PER_G, D, OL, HID = sp.WORLD, 256, 8, 64, 32, 64
        g = torch.Generator().manual_seed(123)
        f8 = torch.float8_e4m3fn

        def fp8_ref(x, weight, weight_scale, bias=None):
            del bias
            x2 = x.reshape(-1, x.shape[-1]).float()
            xs = torch.clamp(x2.abs().amax(1, keepdim=True) / 448.0, min=1e-12)
            xq = (x2 / xs).to(f8)
            out = (xq.float() @ weight.float()) * xs * weight_scale.reshape(1, -1).float()
            return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[1])

        attn = SimpleNamespace(
            dsv41_sp_wo_a=(torch.randn(W, H_PER_G * D, OL, generator=g).clamp(-448, 448)).to(f8),
            dsv41_sp_wo_a_scale=torch.randn(W, OL, generator=g).abs() * 0.05 + 0.01,
            dsv41_sp_wo_b=(torch.randn(W, OL, HID, generator=g).clamp(-448, 448)).to(f8),
            dsv41_sp_wo_b_scale=torch.randn(W, HID, generator=g).abs() * 0.05 + 0.01,
        )
        out = torch.randn(R, W * H_PER_G, D, generator=g).bfloat16()
        # Inject adversarial garbage (non-zero, NaN, +inf, -inf) into padded rows.
        for n_valid in (256, 200, 113, 0):
            with self.subTest(n_valid=n_valid):
                valid = torch.arange(R) < n_valid
                noisy = out.clone()
                if n_valid < R:
                    noisy[n_valid:] = float("nan")
                    if n_valid + 1 < R:
                        noisy[n_valid + 1] = float("inf")
                    if n_valid + 2 < R:
                        noisy[n_valid + 2] = -float("inf")
                    if n_valid + 3 < R:
                        noisy[n_valid + 3] = 42.0
                with mock.patch.object(fp8_module, "apply_tpu_fp8_linear", fp8_ref):
                    ref = sp._project_output(
                        attn,
                        noisy.masked_fill(~valid[:, None, None], 0),
                        valid,
                        defer_mask=False,
                    )
                    got = sp._project_output(attn, noisy, valid, defer_mask=True)
                self.assertTrue(torch.equal(got.view(torch.uint8), ref.view(torch.uint8)))
                self.assertEqual((got.float() - ref.float()).abs().max().item(), 0.0)


class TestTwoLevelReduceScatter(CustomTestCase):
    """SP Prefill v2.5 Wave 4 B (SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL):
    0-Pallas 2-level pure-JAX ppermute reduce-scatter over TPU7x 2x2x1 whole
    chips (Stage 1 intra-chip pair swap + Stage 2 2-step orthogonal 1-hop ICI
    butterfly; 3 collective_permutes, 0 partition_id, 0 gather)."""

    def test_flag_default_off_excluded_from_bundle_and_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL
        self.assertFalse(flag.get())
        self.assertFalse(sp.rs_2level_enabled())
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

        # Excluded from MEGA_V4_BITWISE_BUNDLE even when L2_SP_PREFILL=1.
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        ):
            self.assertFalse(sp.rs_2level_enabled())

        # Requires both L2_SP_PREFILL=1 and RS_2LEVEL=1.
        with flag.override(True):
            self.assertFalse(sp.rs_2level_enabled())
            with tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True):
                self.assertTrue(sp.rs_2level_enabled())

        base_digest = compile_cache.tpu_kernel_inputs_digest()
        with flag.override(True):
            self.assertNotEqual(compile_cache.tpu_kernel_inputs_digest(), base_digest)

    def test_chip_grid_2x2_topology_and_link_orthogonality(self):
        from sglang_tpu.models.deepseek_v41 import sp_collectives as sc

        chip_xy = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))

        def locs_from_order(order, flip_cores=False):
            out = []
            for d in order:
                core = (d % 2) ^ (1 if flip_cores else 0)
                out.append(((0, chip_xy[d // 2]), core))
            return out

        # Canonical TPU7x 2x2x1 serving order: rank -> dev [0, 1, 4, 5, 6, 7, 2, 3].
        serving_locs = locs_from_order((0, 1, 4, 5, 6, 7, 2, 3))
        serving_grid = sc.chip_grid_2x2(serving_locs)
        self.assertEqual(serving_grid, sc.DEFAULT_CHIP_GRID_2X2)

        # Verify zero-hop Stage 1 and 1-hop uncontended Stage 2 for serving,
        # ascending, and flipped-core / permuted-chip placements.
        placements = [
            ("serving", serving_locs),
            ("ascending", locs_from_order((0, 1, 2, 3, 4, 5, 6, 7))),
            ("flipped_cores", locs_from_order((6, 7, 0, 1, 2, 3, 4, 5), flip_cores=True)),
        ]
        for label, locs in placements:
            with self.subTest(placement=label):
                grid = sc.chip_grid_2x2(locs)
                pair_perm, step0_perm, step1_perm, _, _, _, _ = sc.two_level_tables(grid)
                coords_of = [c for (_, c), _ in locs]
                # Stage 1: every (src, dst) is intra-chip (Manhattan distance 0).
                for src, dst in pair_perm:
                    self.assertEqual(coords_of[src], coords_of[dst])
                    self.assertNotEqual(src, dst)
                # Stage 2 Step 0 & Step 1: every (src, dst) is a 1-hop ICI neighbor
                # and no two pairs share the same directed chip-to-chip link!
                for step_perm in (step0_perm, step1_perm):
                    directed_links = set()
                    for src, dst in step_perm:
                        dist_1 = sum(abs(a - b) for a, b in zip(coords_of[src], coords_of[dst]))
                        self.assertEqual(dist_1, 1, (label, src, dst))
                        link = (coords_of[src], coords_of[dst])
                        self.assertNotIn(link, directed_links, f"link contention on {link}")
                        directed_links.add(link)
                    self.assertEqual(len(directed_links), 8)

        # Reject invalid topologies (1x4 line, partial chip, multi-slice, bad world).
        line_locs = [((0, (i // 2, 0, 0)), i % 2) for i in range(8)]
        with self.assertRaises(ValueError):
            sc.chip_grid_2x2(line_locs)
        dup_core = list(serving_locs)
        dup_core[1] = (dup_core[1][0], 0)
        with self.assertRaises(ValueError):
            sc.chip_grid_2x2(dup_core)
        two_slices = list(serving_locs)
        two_slices[0] = ((1, two_slices[0][0][1]), two_slices[0][1])
        with self.assertRaises(ValueError):
            sc.chip_grid_2x2(two_slices)
        with self.assertRaises(ValueError):
            sc.chip_grid_2x2(serving_locs[:4])

    def test_two_level_rs_jax_layout_numerics_and_tpu_export(self):
        script = textwrap.dedent(
            """
            import os, json
            os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
            import jax, jax.numpy as jnp, numpy as np, ml_dtypes
            from jax import export
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.models.deepseek_v41 import sp_collectives as sc

            W, T, D = 8, 2048, 5120
            R = T // W
            mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
            put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("model")))
            rank = put(np.arange(W, dtype=np.int32))

            def ref_tree(parts, grid, dtype):
                # Explicit 3-stage binary-tree reference for any 2x2x2 chip_grid.
                out = np.empty((W, R, parts.shape[2]), dtype=dtype)
                add = lambda a, b: (a.astype(np.float32) + b.astype(np.float32)).astype(dtype)
                for gx in range(2):
                    for gy in range(2):
                        r0, r1 = grid[gx][gy]
                        # Core 0 reduces gy then gx; core 1 reduces gx then gy.
                        for p, r_own in ((0, r0), (1, r1)):
                            blk = lambda rk: parts[rk, r_own * R : (r_own + 1) * R]
                            pair_sums = {
                                (ix, iy): add(blk(grid[ix][iy][0]), blk(grid[ix][iy][1]))
                                for ix in range(2) for iy in range(2)
                            }
                            if p == 0:
                                s0 = {ix: add(pair_sums[(ix, 0)], pair_sums[(ix, 1)]) for ix in range(2)}
                                out[r_own] = add(s0[0], s0[1])
                            else:
                                s0 = {iy: add(pair_sums[(0, iy)], pair_sums[(1, iy)]) for iy in range(2)}
                                out[r_own] = add(s0[0], s0[1])
                return out

            grids = {
                "serving": sc.DEFAULT_CHIP_GRID_2X2,
                "ascending": (((0, 1), (4, 5)), ((2, 3), (6, 7))),
                "permuted": (((6, 7), (2, 3)), ((0, 1), (4, 5))),
            }

            # 1. Exact integer layout identity on all 3 grids (f32 -> 0.0 exact).
            idx_parts = np.zeros((W, T, 8), dtype=np.float32)
            for rk in range(W):
                for row in range(T):
                    idx_parts[rk, row, :] = (rk + 1) * 10000 + row
            want_idx = np.stack([idx_parts[:, r * R : (r + 1) * R].sum(axis=0) for r in range(W)], axis=0)
            layout_ok = {}
            for name, grid in grids.items():
                fn = jax.jit(sc.build_two_level_reduce_scatter(mesh, chip_grid=grid))
                got = np.asarray(fn(put(idx_parts.reshape(W * T, 8)), rank)).reshape(W, R, 8)
                layout_ok[name] = float(np.max(np.abs(got - want_idx)))

            # 2. Full serving shape [2048, 5120] bf16: exact match to 3-stage tree,
            #    numerical comparison vs f32 exact and 7-hop ring, and TPU AOT export.
            rng = np.random.default_rng(42)
            parts = (rng.standard_normal((W, T, D)) * 0.1).astype(ml_dtypes.bfloat16)
            inp = put(parts.reshape(W * T, D))
            rs2 = jax.jit(sc.build_two_level_reduce_scatter(mesh, chip_grid=sc.DEFAULT_CHIP_GRID_2X2))
            rs_ring = jax.jit(sc.build_reduce_scatter(mesh, world=W))
            got_2l = np.asarray(rs2(inp, rank)).reshape(W, R, D)
            got_ring = np.asarray(rs_ring(inp, rank)).reshape(W, R, D)
            want_tree = ref_tree(parts, sc.DEFAULT_CHIP_GRID_2X2, ml_dtypes.bfloat16)
            ref_f32 = np.stack(
                [parts[:, r * R : (r + 1) * R].astype(np.float32).sum(axis=0) for r in range(W)],
                axis=0,
            )

            def metrics(a, b):
                af, bf = a.astype(np.float32), b.astype(np.float32)
                diff = np.abs(af - bf)
                return {
                    "max_abs": float(diff.max()),
                    "rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(bf)),
                    "cos_sim": float(np.sum(af * bf) / (np.linalg.norm(af) * np.linalg.norm(bf))),
                }

            hlo = rs2.lower(inp, rank).as_text()
            export.export(rs2, platforms=["tpu"])(inp, rank)
            out = {
                "layout_max_abs": layout_ok,
                "tree_bitwise": bool(np.array_equal(got_2l, want_tree)),
                "vs_f32": metrics(got_2l, ref_f32),
                "ring_vs_f32": metrics(got_ring, ref_f32),
                "vs_ring": metrics(got_2l, got_ring),
                "permutes": hlo.count("collective_permute"),
                "partition_id": hlo.count("partition_id"),
                "gather": hlo.count("gather"),
            }
            print("RESULTS" + json.dumps(out))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=_env(), timeout=900
        )  # fmt: skip
        r = _results(proc)
        for name, err in r["layout_max_abs"].items():
            self.assertEqual(err, 0.0, (name, err))
        self.assertTrue(r["tree_bitwise"])
        self.assertEqual(r["permutes"], 3)
        self.assertEqual(r["partition_id"], 0)
        self.assertEqual(r["gather"], 0)
        # Balanced binary tree (depth 3) is strictly closer to f32 than 7-hop ring.
        self.assertGreaterEqual(r["vs_f32"]["cos_sim"], 0.99999)
        self.assertLessEqual(r["vs_f32"]["max_abs"], 1e-2)
        self.assertLess(r["vs_f32"]["rel_l2"], r["ring_vs_f32"]["rel_l2"])
        self.assertGreaterEqual(r["vs_ring"]["cos_sim"], 0.99998)

    def test_build_collectives_dispatches_ring_vs_two_level(self):
        import types
        from unittest import mock

        from sglang_tpu.models.deepseek_v41 import sp_collectives as sc, sp_prefill as sp

        mesh_stub = object()
        seen_checks = []
        seen_ops = []

        def fake_check(mesh, *, site, whole_chips):
            seen_checks.append((mesh is mesh_stub, site, whole_chips))

        def fake_export(name, body, *, mesh, input_partition_specs, output_partition_specs):
            del body, input_partition_specs, output_partition_specs
            seen_ops.append((name, mesh is mesh_stub))
            return f"op:{name}"

        fake_pallas = types.ModuleType("torch_tpu._internal.pallas")
        fake_pallas.get_pallas_mesh = lambda *a, **k: mesh_stub
        fake_internal = types.ModuleType("torch_tpu._internal")
        fake_internal.pallas = fake_pallas
        fake_tt = types.ModuleType("torch_tpu")
        fake_tt._internal = fake_internal
        fake_pjo = types.ModuleType("sglang_tpu.pallas_jax_op")
        fake_pjo.cpu_export_jax_op = fake_export

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "torch_tpu": fake_tt,
                    "torch_tpu._internal": fake_internal,
                    "torch_tpu._internal.pallas": fake_pallas,
                    "sglang_tpu.pallas_jax_op": fake_pjo,
                },
            ),
            mock.patch(
                "sglang_tpu.models.deepseek_v41.fused_ep_mesh_check.check_pallas_mesh",
                side_effect=fake_check,
            ),
            mock.patch.object(sp, "_resolve_chip_grid_2x2", return_value=sc.DEFAULT_CHIP_GRID_2X2),
            mock.patch.object(sc, "all_gather_op_body", return_value="ag_body"),
            mock.patch.object(sc, "reduce_scatter_op_body", return_value="ring_body"),
            mock.patch.object(sc, "two_level_reduce_scatter_op_body", return_value="2l_body"),
        ):
            with (
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL.override(False),
            ):
                coll_ring = sp._build_collectives()
            self.assertEqual(coll_ring.reduce_scatter, f"op:{sp._OP_REDUCE_SCATTER}")
            self.assertEqual(seen_checks[-1], (True, sp.SITE, False))

            with (
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL.override(True),
            ):
                coll_2l = sp._build_collectives()
            self.assertEqual(coll_2l.reduce_scatter, f"op:{sp._OP_REDUCE_SCATTER_2LEVEL}")
            self.assertEqual(seen_checks[-1], (True, sp.SITE, True))

    def test_two_level_rs_8rank_gloo_e2e_f32_and_bf16(self):
        # 1. Exact f32 stage accumulation proves row-slice layout identity across all 8 gloo ranks.
        proc_f32 = subprocess.run(
            [
                sys.executable,
                str(_HELPER),
                json.dumps({"ring": "two_level_f32", "sp25": True, "rs_2level": True}),
            ],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r_f32 = _results(proc_f32)
        self.assertNotIn("error", r_f32, r_f32.get("error"))
        self.assertTrue(r_f32["ranks_identical_pools"] and r_f32["ranks_identical_logits"])
        self.assertEqual(r_f32["calls"], {"narrow": 2, "gather": 2})
        self.assertEqual(r_f32["engram_seen_rows"], [32])
        self.assertTrue(any("two_level_reduce_scatter" in k for k in r_f32["log_keys"]))
        self.assertGreaterEqual(r_f32["logits"]["cos_sim"], 0.999999)
        self.assertLessEqual(r_f32["residual"]["max_abs"], 1e-2)

        # 2. Realistic bf16 stage rounding (exact TPU behavior) on 8 gloo ranks:
        #    6-layer stacked drift is strictly at or below TP8 bf16 ring all-reduce.
        proc_bf16 = subprocess.run(
            [
                sys.executable,
                str(_HELPER),
                json.dumps({"ring": "two_level_bf16", "sp25": True, "rs_2level": True}),
            ],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r_bf16 = _results(proc_bf16)
        self.assertNotIn("error", r_bf16, r_bf16.get("error"))
        self.assertTrue(r_bf16["ranks_identical_pools"] and r_bf16["ranks_identical_logits"])
        self.assertEqual(r_bf16["calls"], {"narrow": 2, "gather": 2})
        self.assertTrue(any("two_level_reduce_scatter" in k for k in r_bf16["log_keys"]))
        base = r_bf16["tp8_bf16_ring_ar"]
        self.assertTrue(r_bf16["swa"][0]["bitwise"] and r_bf16["main"]["bitwise"])
        self.assertLessEqual(r_bf16["logits"]["rel_l2"], 1.1 * base["logits"]["rel_l2"])
        self.assertGreaterEqual(r_bf16["logits"]["cos_sim"], base["logits"]["cos_sim"] - 1e-4)
        for got, ref in zip(r_bf16["swa"][1:], base["swa_rel_l2"][1:]):
            self.assertLessEqual(got["rel_l2"], 1.1 * ref)


class TestFp8MoeAllGather(CustomTestCase):
    """SP Prefill v2.5 Wave 4 C (SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG):
    0-Pallas local FP8 rowquant + AllGather of (f8e4m3fn[256, 5120], f32[256, 1])
    feeding pre-quantized (q_all, scale_all) directly into local_expert_moe
    (0.0 bitwise) and the FP8 shared expert gate_up_proj."""

    def test_flag_default_off_excluded_from_bundle_and_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG
        self.assertFalse(flag.get())
        self.assertFalse(sp.fp8_moe_ag_enabled())
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

        # Excluded from MEGA_V4_BITWISE_BUNDLE even with L2_SP_PREFILL + LOCAL_ROUTER.
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        ):
            self.assertFalse(sp.fp8_moe_ag_enabled())

        # Requires all three: L2_SP_PREFILL=1, L2_SP_LOCAL_ROUTER=1, FP8_MOE_AG=1.
        with flag.override(True):
            self.assertFalse(sp.fp8_moe_ag_enabled())
            with tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True):
                self.assertFalse(sp.fp8_moe_ag_enabled())
                with tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True):
                    self.assertTrue(sp.fp8_moe_ag_enabled())

        base_digest = compile_cache.tpu_kernel_inputs_digest()
        with flag.override(True):
            self.assertNotEqual(compile_cache.tpu_kernel_inputs_digest(), base_digest)

    def test_quant_all_gather_fp8_jax_bitwise_and_tpu_export(self):
        script = textwrap.dedent(
            """
            import os, json
            os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
            import jax, jax.numpy as jnp, numpy as np
            from jax import export
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.models.deepseek_v41 import sp_collectives as sc

            mesh = Mesh(np.array(jax.devices()[:8]), (sc.AXIS,))
            fn = sc.quant_all_gather_fp8_op_body(mesh)

            # 1. Exact bit-identity at [2048, 5120] (256 rows/rank x 8),
            #    including all-zero and non-finite padding rows.
            rng = np.random.default_rng(123)
            x_np = rng.standard_normal((2048, 5120), dtype=np.float32)
            x_np[0] = 0.0
            x_np[255] = 0.0
            x_np[777, 13] = np.inf
            x_np[1536, 42] = np.nan
            x_full = jnp.asarray(x_np, dtype=jnp.bfloat16)
            x_sharded = jax.device_put(x_full, NamedSharding(mesh, P(sc.AXIS)))

            q_ag, s_ag = jax.jit(fn)(x_sharded)
            q_ref, s_ref = sc.rowquant_fp8_local(x_full)
            q_bits_eq = bool(
                np.array_equal(
                    np.asarray(q_ag.view(jnp.uint8)),
                    np.asarray(q_ref.view(jnp.uint8)),
                )
            )
            s_bits_eq = bool(
                np.array_equal(
                    np.asarray(s_ag.view(jnp.uint32)),
                    np.asarray(s_ref.view(jnp.uint32)),
                )
            )
            zero_ok = bool(
                not np.asarray(q_ag[0]).astype(np.float32).any()
                and float(np.asarray(s_ag[0, 0])) == 0.0
                and not np.asarray(q_ag[777]).astype(np.float32).any()
                and float(np.asarray(s_ag[777, 0])) == 0.0
                and not np.asarray(q_ag[1536]).astype(np.float32).any()
                and float(np.asarray(s_ag[1536, 0])) == 0.0
            )

            # 2. TPU AOT export check at serving shape bf16[2048, 5120] sharded P("model").
            exp = export.export(jax.jit(fn), platforms=["tpu"])(
                jax.ShapeDtypeStruct((2048, 5120), jnp.bfloat16)
            )
            ir = exp.mlir_module()
            out_avals = [(tuple(a.shape), str(a.dtype)) for a in exp.out_avals]
            print("RESULTS" + json.dumps({
                "q_bits_eq": q_bits_eq,
                "s_bits_eq": s_bits_eq,
                "zero_ok": zero_ok,
                "out_avals": out_avals,
                "partition_id": ir.count("partition_id"),
                "gather": ir.count("stablehlo.gather"),
                "all_gather": ir.count("all_gather"),
            }))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, env=_env(), timeout=120,
        )  # fmt: skip
        r = _results(proc)
        self.assertTrue(r["q_bits_eq"])
        self.assertTrue(r["s_bits_eq"])
        self.assertTrue(r["zero_ok"])
        self.assertEqual(r["out_avals"], [[[2048, 5120], "float8_e4m3fn"], [[2048, 1], "float32"]])
        self.assertEqual(r["partition_id"], 0)
        self.assertEqual(r["gather"], 0)
        self.assertGreaterEqual(r["all_gather"], 2)

    def test_apply_tpu_fp8_linear_and_moe_prequant_paths(self):
        from types import SimpleNamespace
        from unittest import mock

        from sglang_tpu import fp8_linear, fp8_moe
        from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

        g = torch.Generator().manual_seed(99)
        w_f32 = torch.randn(64, 32, generator=g) * (64**-0.5)
        ws = (w_f32.abs().amax(0) / 448.0).clamp(min=1e-12).float()
        wq = (w_f32 / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        def fake_scaled_mm(a, b, *, scale_a, scale_b, out_dtype):
            del scale_a, scale_b
            return (a.float() @ b.float()).to(out_dtype)

        with mock.patch.object(torch, "_scaled_mm", side_effect=fake_scaled_mm):
            # Exact bitwise match for both aligned (32) and unaligned (21) rows + zero row.
            for rows in (32, 21):
                x = torch.randn(rows, 64, generator=g).to(torch.bfloat16)
                x[0] = 0.0
                ref = fp8_linear.apply_tpu_fp8_linear(x, wq, ws)
                xq, xs = fp8_linear._quantize_activation_per_row(x, wq.dtype)
                got = fp8_linear.apply_tpu_fp8_linear((xq, xs), wq, ws)
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(got, ref), f"rows={rows}")

            # Validation rejects wrong tuple length / dtype / row mismatch.
            with self.assertRaises(ValueError):
                fp8_linear.apply_tpu_fp8_linear((xq,), wq, ws)
            with self.assertRaises(ValueError):
                fp8_linear.apply_tpu_fp8_linear((x, xs), wq, ws)
            with self.assertRaises(ValueError):
                fp8_linear.apply_tpu_fp8_linear((xq, xs[:1]), wq, ws)

        # apply_tpu_fp8_moe forwards hidden_states_pre_quant and rounds topk_weights to bf16.
        seen = {}

        def fake_local_apply(layer, hidden_states, topk_weights, topk_ids, **kw):
            seen["hidden_states"] = hidden_states
            seen["topk_weights_dtype"] = topk_weights.dtype
            seen["pre_quant_input"] = kw.get("pre_quant_input")
            return torch.zeros((hidden_states.shape[0], 64), dtype=torch.bfloat16)

        layer_stub = SimpleNamespace(num_fused_shared_experts=0)
        setattr(layer_stub, lem.READY_ATTR, True)
        xq_in = torch.zeros((16, 64), dtype=torch.float8_e4m3fn)
        xs_in = torch.ones((16, 1), dtype=torch.float32)
        dispatch_out = SimpleNamespace(
            hidden_states=xq_in,
            hidden_states_pre_quant=(xq_in, xs_in),
            topk_output=(
                torch.ones((16, 2), dtype=torch.float32),
                torch.zeros((16, 2), dtype=torch.int32),
                None,
            ),
        )
        with mock.patch.object(lem, "apply", side_effect=fake_local_apply):
            fp8_moe.apply_tpu_fp8_moe(
                layer=layer_stub,
                dispatch_output=dispatch_out,
                activation="silu",
                block_quant=False,
                apply_router_weight_on_input=False,
                swiglu_limit=10.0,
            )
        self.assertEqual(seen["topk_weights_dtype"], torch.bfloat16)
        self.assertEqual(seen["pre_quant_input"], (xq_in, xs_in))

    def test_build_collectives_dispatches_quant_ag(self):
        import types
        from unittest import mock

        from sglang_tpu.models.deepseek_v41 import sp_collectives as sc, sp_prefill as sp

        mesh_stub = object()
        seen_ops = []

        def fake_export(name, body, *, mesh, input_partition_specs, output_partition_specs):
            del body
            seen_ops.append((name, mesh is mesh_stub, len(input_partition_specs), len(output_partition_specs)))
            return f"op:{name}"

        fake_pallas = types.ModuleType("torch_tpu._internal.pallas")
        fake_pallas.get_pallas_mesh = lambda *a, **k: mesh_stub
        fake_internal = types.ModuleType("torch_tpu._internal")
        fake_internal.pallas = fake_pallas
        fake_tt = types.ModuleType("torch_tpu")
        fake_tt._internal = fake_internal
        fake_pjo = types.ModuleType("sglang_tpu.pallas_jax_op")
        fake_pjo.cpu_export_jax_op = fake_export

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "torch_tpu": fake_tt,
                    "torch_tpu._internal": fake_internal,
                    "torch_tpu._internal.pallas": fake_pallas,
                    "sglang_tpu.pallas_jax_op": fake_pjo,
                },
            ),
            mock.patch(
                "sglang_tpu.models.deepseek_v41.fused_ep_mesh_check.check_pallas_mesh",
                side_effect=lambda *a, **k: None,
            ),
            mock.patch.object(sp, "_resolve_chip_grid_2x2", return_value=sc.DEFAULT_CHIP_GRID_2X2),
            mock.patch.object(sc, "all_gather_op_body", return_value="ag_body"),
            mock.patch.object(sc, "reduce_scatter_op_body", return_value="ring_body"),
            mock.patch.object(sc, "two_level_reduce_scatter_op_body", return_value="2l_body"),
            mock.patch.object(sc, "quant_all_gather_fp8_op_body", return_value="qag_body"),
        ):
            with (
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG.override(False),
            ):
                coll_off = sp._build_collectives()
            self.assertIsNone(coll_off.quant_all_gather_fp8)

            with (
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL.override(True),
                tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG.override(True),
            ):
                coll_on = sp._build_collectives()
            self.assertEqual(coll_on.quant_all_gather_fp8, f"op:{sp._OP_QUANT_ALL_GATHER_FP8}")
            self.assertEqual(coll_on.reduce_scatter, f"op:{sp._OP_REDUCE_SCATTER_2LEVEL}")
            self.assertEqual(seen_ops[-1], (sp._OP_QUANT_ALL_GATHER_FP8, True, 1, 2))

    def test_fp8_moe_ag_8rank_gloo_e2e_and_wave4_composition(self):
        # 1. Isolated C with exact reduction: proves 0.0 bit-exact routed experts
        #    at L0 and measures exact 6-layer shared-expert rounding diff.
        proc_exact = subprocess.run(
            [
                sys.executable,
                str(_HELPER),
                json.dumps({"ring": "exact", "sp25": True, "fp8_moe_ag": True}),
            ],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r_ex = _results(proc_exact)
        self.assertNotIn("error", r_ex, r_ex.get("error"))
        self.assertTrue(r_ex["ranks_identical_pools"] and r_ex["ranks_identical_logits"])
        self.assertEqual(r_ex["calls"], {"narrow": 2, "gather": 2})
        self.assertEqual(r_ex["engram_seen_rows"], [32])
        # Pre-quantized path fired on all 4 SP encoder layers [0..3], untouched on L4..5.
        self.assertEqual(r_ex["prequant_calls"], [1, 1, 1, 1, 0, 0])
        # L0 routed MoE partial is 100% bit-exact (0.0 diff)!
        self.assertTrue(r_ex["moe_l0_routed"]["bitwise"], r_ex["moe_l0_routed"])
        self.assertEqual(r_ex["moe_l0_routed"]["max_abs"], 0.0)
        # Single-layer post-MoE state (L0 routed exact + L0 shared bf16-sinv vs f32-div)
        # stays >= 0.99999 cosine similarity, and 6-layer stacked drift matches TP8 bf16 ring AR.
        base_ex = r_ex["tp8_bf16_ring_ar"]
        self.assertTrue(r_ex["swa"][0]["bitwise"] and r_ex["main"]["bitwise"])
        self.assertGreaterEqual(r_ex["swa"][1]["cos_sim"], 0.99999)
        self.assertLessEqual(r_ex["logits"]["rel_l2"], 1.10 * base_ex["logits"]["rel_l2"])
        self.assertGreaterEqual(r_ex["logits"]["cos_sim"], base_ex["logits"]["cos_sim"] - 5e-4)

        # 2. Full Wave 4 composition: A1+A2+A3 (sp25) + B (two_level_bf16) + C (fp8_moe_ag) + LOCAL_ROUTER.
        proc_full = subprocess.run(
            [
                sys.executable,
                str(_HELPER),
                json.dumps({
                    "ring": "two_level_bf16",
                    "sp25": True,
                    "rs_2level": True,
                    "fp8_moe_ag": True,
                }),
            ],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r_full = _results(proc_full)
        self.assertNotIn("error", r_full, r_full.get("error"))
        self.assertTrue(r_full["ranks_identical_pools"] and r_full["ranks_identical_logits"])
        self.assertEqual(r_full["calls"], {"narrow": 2, "gather": 2})
        self.assertEqual(r_full["engram_seen_rows"], [32])
        self.assertEqual(r_full["prequant_calls"], [1, 1, 1, 1, 0, 0])
        self.assertTrue(r_full["moe_l0_routed"]["bitwise"], r_full["moe_l0_routed"])
        self.assertTrue(any("two_level_reduce_scatter" in k for k in r_full["log_keys"]))
        base = r_full["tp8_bf16_ring_ar"]
        self.assertTrue(r_full["swa"][0]["bitwise"] and r_full["main"]["bitwise"])
        self.assertGreaterEqual(r_full["swa"][1]["cos_sim"], 0.99999)
        self.assertGreaterEqual(r_full["logits"]["cos_sim"], base["logits"]["cos_sim"] - 2e-4)
        self.assertLessEqual(r_full["logits"]["rel_l2"], 1.15 * base["logits"]["rel_l2"])


class TestSpPrefillFusedOproj(CustomTestCase):
    """SP Prefill v2.5 Wave 4 A5 (SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ):
    dispatch the 256-row encoder attention output projection to the existing
    single-core fused wo_a + wo_b Pallas kernel (dsv41_output_projection, 1 tile
    of 256 <= MAX_TILE=320) with 0 new Pallas kernels and 0 B extra HBM."""

    def test_flag_default_off_excluded_from_bundle_and_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        flag = tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ
        self.assertFalse(flag.get())
        self.assertFalse(sp.fused_oproj_enabled())
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

        # Excluded from MEGA_V4_BITWISE_BUNDLE even with L2_SP_PREFILL=1.
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        ):
            self.assertFalse(sp.fused_oproj_enabled())

        # Requires both L2_SP_PREFILL=1 and L2_SP_PREFILL_FUSED_OPROJ=1.
        with flag.override(True):
            self.assertFalse(sp.fused_oproj_enabled())
            with tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True):
                self.assertTrue(sp.fused_oproj_enabled())

        base_digest = compile_cache.tpu_kernel_inputs_digest()
        with flag.override(True):
            self.assertNotEqual(compile_cache.tpu_kernel_inputs_digest(), base_digest)

    def test_build_layer_copies_fused_oproj_packing_and_hbm_delta(self):
        from sglang_tpu.models.deepseek_v41 import sp_prefill as sp

        gen = torch.Generator().manual_seed(29)
        q_lora, local_q, o_lora, hidden = 16, 32, 8, 24
        f8 = torch.float8_e4m3fn

        for same_sb in (True, False):
            sb_base = torch.randn(1, hidden, generator=gen).abs() + 0.1
            sb_shards = (
                sb_base.expand(sp.WORLD, hidden).contiguous()
                if same_sb
                else torch.randn(sp.WORLD, hidden, generator=gen).abs() + 0.1
            )
            shards = {
                "wq_b": torch.randn(sp.WORLD, q_lora, local_q, generator=gen).to(f8),
                "wq_b_s": torch.randn(sp.WORLD, local_q, generator=gen).abs() + 0.1,
                "wa": torch.randn(sp.WORLD, local_q, o_lora, generator=gen).to(f8),
                "sa": torch.randn(sp.WORLD, o_lora, generator=gen).abs() + 0.1,
                "wb": torch.randn(sp.WORLD, o_lora, hidden, generator=gen).to(f8),
                "sb": sb_shards,
            }

            def make_attn():
                return SimpleNamespace(
                    wq_b=SimpleNamespace(
                        weight=shards["wq_b"][0],
                        weight_scale=shards["wq_b_s"][0].reshape(local_q, 1),
                    ),
                    dsv41_tp8_wa=shards["wa"][0],
                    dsv41_tp8_sa=shards["sa"][0].reshape(o_lora, 1),
                    wo_b=SimpleNamespace(
                        linear=SimpleNamespace(
                            weight=shards["wb"][0],
                            weight_scale=shards["sb"][0].reshape(hidden, 1),
                        )
                    ),
                )

            by_shape = {
                (q_lora, local_q): shards["wq_b"],
                (local_q,): shards["wq_b_s"],
                (local_q, o_lora): shards["wa"],
                (o_lora,): shards["sa"],
                (o_lora, hidden): shards["wb"],
                (hidden,): shards["sb"],
            }
            fake_gather = lambda t: by_shape[tuple(t.shape)].clone()

            attn_stack = make_attn()
            attn_fused = make_attn()
            bytes_stack = sp.build_layer_copies(attn_stack, fake_gather, fused_oproj=False)
            bytes_fused = sp.build_layer_copies(attn_fused, fake_gather, fused_oproj=True)

            # Strictly smaller HBM than stacked: saves (W - 1) * hidden * 4 B of wo_b scales.
            self.assertEqual(bytes_stack - bytes_fused, (sp.WORLD - 1) * hidden * 4)
            self.assertEqual(tuple(attn_fused.dsv41_sp_wo_a.shape), (local_q, sp.WORLD * o_lora))
            self.assertEqual(tuple(attn_fused.dsv41_sp_wo_a_scale.shape), (sp.WORLD * o_lora,))
            self.assertEqual(tuple(attn_fused.dsv41_sp_wo_b.shape), (sp.WORLD * o_lora, hidden))
            self.assertEqual(tuple(attn_fused.dsv41_sp_wo_b_scale.shape), (hidden,))
            for name in sp.SP_PARAMS:
                param = getattr(attn_fused, name)
                self.assertTrue(param.is_contiguous(), name)
                self.assertIsNone(param.data._base, f"{name} must be a plain base tensor")

            # wo_a / sa are always bit-exact.
            ref_wa = shards["wa"].permute(1, 0, 2).reshape(local_q, sp.WORLD * o_lora).contiguous()
            ref_sa = shards["sa"].reshape(sp.WORLD * o_lora).contiguous()
            self.assertTrue(torch.equal(attn_fused.dsv41_sp_wo_a.data.view(torch.uint8), ref_wa.view(torch.uint8)))
            self.assertTrue(torch.equal(attn_fused.dsv41_sp_wo_a_scale.data, ref_sa))

            # wo_b / sb: bit-exact when all ranks share one scale; accurate FP8 requant otherwise.
            deq_ref = (shards["wb"].float() * shards["sb"][:, None, :].float()).reshape(sp.WORLD * o_lora, hidden)
            deq_got = attn_fused.dsv41_sp_wo_b.float() * attn_fused.dsv41_sp_wo_b_scale.float().unsqueeze(0)
            if same_sb:
                self.assertTrue(torch.equal(deq_got, deq_ref))
            else:
                rel = float((deq_got - deq_ref).norm() / deq_ref.norm())
                self.assertLess(rel, 3e-2)

    def test_layer_problems_and_project_output_dispatch(self):
        from unittest import mock

        from sglang_tpu.models.deepseek_v41 import output_projection as oproj, sp_prefill as sp

        class MQALayer:
            pass

        class DeepseekV2MoE:
            reduce_results = True
            _shared_expert_tp1 = False
            dp_local_forward = None

        f8 = torch.float8_e4m3fn
        attn = MQALayer()
        attn.is_dsv41 = True
        attn.use_mega_attention = False
        attn.n_heads, attn.n_local_heads, attn.n_local_groups = 64, 8, 1
        attn.head_dim, attn.q_lora_rank, attn.o_lora_rank = 512, 1280, 1024
        attn.fuse_wqa_wkv = True
        attn.wq_b = SimpleNamespace(
            weight=torch.empty(1280, 4096, dtype=f8), weight_scale=torch.empty(4096)
        )
        attn.dsv41_tp8_wa = torch.empty(4096, 1024, dtype=f8)
        attn.wo_b = SimpleNamespace(
            linear=SimpleNamespace(
                weight=torch.empty(1024, 5120, dtype=f8), weight_scale=torch.empty(5120)
            )
        )
        attn.attn_sink = torch.empty(64)
        layer = SimpleNamespace(self_attn=attn, mlp=DeepseekV2MoE())

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ.override(True),
        ):
            self.assertEqual(sp.layer_problems(layer), [])
            attn.o_lora_rank = 512
            probs = sp.layer_problems(layer)
            self.assertTrue(any("fused o-proj" in p for p in probs), probs)

        # Verify _project_output routes to register_op / register_masked_op cleanly.
        seen = []

        def fake_unmasked(x, wa, sa, wb, sb):
            seen.append(("unmasked", tuple(x.shape)))
            return torch.ones((x.shape[0], wb.shape[1]), dtype=torch.bfloat16)

        def fake_masked(x, wa, sa, wb, sb, valid):
            seen.append(("masked", tuple(x.shape), tuple(valid.shape), valid.dtype))
            out = torch.ones((x.shape[0], wb.shape[1]), dtype=torch.bfloat16)
            return out.masked_fill(valid[:, None] == 0, 0)

        stub_attn = SimpleNamespace(
            dsv41_sp_wo_a=torch.zeros((32, 64), dtype=f8),
            dsv41_sp_wo_a_scale=torch.ones((64,), dtype=torch.float32),
            dsv41_sp_wo_b=torch.zeros((64, 16), dtype=f8),
            dsv41_sp_wo_b_scale=torch.ones((16,), dtype=torch.float32),
        )
        x_in = torch.ones((8, 16, 4), dtype=torch.bfloat16)
        valid = torch.tensor([True, True, True, True, True, False, False, False])
        with (
            mock.patch.object(oproj, "register_op", return_value=fake_unmasked),
            mock.patch.object(oproj, "register_masked_op", return_value=fake_masked),
        ):
            with tpu_envs.SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL.override(False):
                y_defer = sp._project_output(
                    stub_attn, x_in, valid, defer_mask=True, fused_oproj=True
                )
            self.assertEqual(seen[-1], ("unmasked", (8, 16, 4)))
            self.assertTrue((y_defer[:5] == 1).all() and (y_defer[5:] == 0).all())

            with tpu_envs.SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL.override(True):
                y_in_k = sp._project_output(
                    stub_attn, x_in, valid, defer_mask=True, fused_oproj=True
                )
            self.assertEqual(seen[-1], ("masked", (8, 16, 4), (8,), torch.int32))
            self.assertTrue(torch.equal(y_in_k, y_defer))

    def test_fused_oproj_tpu_aot_export_t256(self):
        script = textwrap.dedent(
            """
            import json
            import jax, jax.numpy as jnp
            from jax import export
            from sglang_tpu import pallas_export as pe
            from sglang_tpu.models.deepseek_v41 import output_projection as oproj

            pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
            with pe.tpu_info_for_cpu_export():
                specs = (
                    jax.ShapeDtypeStruct((256, 64, 512), jnp.bfloat16),
                    jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192, 5120), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((5120,), jnp.float32),
                )
                exp_u = export.export(
                    jax.jit(lambda x, wa, sa, wb, sb: oproj.fused_any_tokens(x, wa, sa, wb, sb)),
                    platforms=["tpu"],
                )(*specs)
                ir_u = exp_u.mlir_module()
                exp_m = export.export(
                    jax.jit(
                        lambda x, wa, sa, wb, sb, v: oproj.fused_any_tokens(
                            x, wa, sa, wb, sb, v
                        )
                    ),
                    platforms=["tpu"],
                )(*specs, jax.ShapeDtypeStruct((256,), jnp.int32))
                ir_m = exp_m.mlir_module()

            print("RESULTS" + json.dumps({
                "unmasked_out": [list(exp_u.out_avals[0].shape), str(exp_u.out_avals[0].dtype)],
                "unmasked_calls": ir_u.count("tpu_custom_call"),
                "unmasked_pid": ir_u.count("partition_id"),
                "unmasked_gather": ir_u.count("stablehlo.gather"),
                "masked_out": [list(exp_m.out_avals[0].shape), str(exp_m.out_avals[0].dtype)],
                "masked_calls": ir_m.count("tpu_custom_call"),
                "masked_pid": ir_m.count("partition_id"),
                "masked_gather": ir_m.count("stablehlo.gather"),
            }))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, env=_env(), timeout=120,
        )  # fmt: skip
        r = _results(proc)
        self.assertEqual(r["unmasked_out"], [[256, 5120], "bfloat16"])
        self.assertEqual(r["unmasked_calls"], 1)
        self.assertEqual(r["unmasked_pid"], 0)
        self.assertEqual(r["unmasked_gather"], 0)
        self.assertEqual(r["masked_out"], [[256, 5120], "bfloat16"])
        self.assertEqual(r["masked_calls"], 1)
        self.assertEqual(r["masked_pid"], 0)
        self.assertEqual(r["masked_gather"], 0)

    def test_fused_oproj_8rank_gloo_e2e_wave4_full(self):
        # Full Wave 4 composition: A1+A2+A3 (sp25) + B (two_level_bf16) + C (fp8_moe_ag) + A5 (fused_oproj).
        proc = subprocess.run(
            [
                sys.executable,
                str(_HELPER),
                json.dumps({
                    "ring": "two_level_bf16",
                    "sp25": True,
                    "rs_2level": True,
                    "fp8_moe_ag": True,
                    "fused_oproj": True,
                }),
            ],
            capture_output=True, text=True, env=_env(), timeout=1800,
        )  # fmt: skip
        r = _results(proc)
        self.assertNotIn("error", r, r.get("error"))
        self.assertTrue(r["ranks_identical_pools"] and r["ranks_identical_logits"])
        self.assertEqual(r["calls"], {"narrow": 2, "gather": 2})
        self.assertEqual(r["engram_seen_rows"], [32])
        self.assertEqual(r["prequant_calls"], [1, 1, 1, 1, 0, 0])
        # Fused o-proj fired on all 4 SP encoder layers [0..3] only (L4..5 untouched).
        self.assertEqual(r["fused_oproj_calls"], 4)
        self.assertTrue(any("two_level_reduce_scatter" in k for k in r["log_keys"]))
        self.assertTrue(r["swa"][0]["bitwise"] and r["main"]["bitwise"])
        # High single-layer and 6-layer cosine similarity vs TP8 reference.
        self.assertGreaterEqual(r["swa"][1]["cos_sim"], 0.999)
        self.assertGreaterEqual(r["residual"]["cos_sim"], 0.99)
        self.assertGreaterEqual(r["logits"]["cos_sim"], 0.99)


if __name__ == "__main__":
    unittest.main()
