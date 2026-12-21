# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for what GLM-5.3-Flash runs on TPU: the torch mHC path, the
gated norm and the checkpoint config."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.layernorm.mhc import (
    _use_aiter_mhc,
    _use_tilelang_mhc_post,
    _use_tilelang_mhc_pre,
    hc_post,
    hc_pre,
)
from sglang.srt.configs.glm5_next import Glm5NextConfig
from sglang.srt.configs.hybrid_arch import glm5_next_config
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.config import HfModelConfigParser
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MHC_ENVS = (
    envs.SGLANG_OPT_USE_TILELANG_MHC_PRE,
    envs.SGLANG_OPT_USE_TILELANG_MHC_POST,
    envs.SGLANG_OPT_FUSE_MHC_POST_PRE,
)


class TestGlm5NextTpu(unittest.TestCase):
    def test_full_glm_explicit_rotary_width_survives_head_dim_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "glm_moe_dsa",
                        "architectures": ["GlmMoeDsaForCausalLM"],
                        "head_dim": 192,
                        "qk_nope_head_dim": 192,
                        "qk_rope_head_dim": 64,
                    }
                )
            )
            config = HfModelConfigParser().parse(directory, trust_remote_code=False)
        self.assertEqual(config.qk_rope_head_dim, 64)
        self.assertEqual(config.qk_head_dim, 256)

    def test_pipeline_stage_hands_on_every_mhc_stream(self):
        from sglang_tpu.pp_wave import pp_transfer_hidden_size

        mhc = SimpleNamespace(hidden_size=4096, hc_hidden_size=4 * 4096)
        self.assertEqual(pp_transfer_hidden_size(mhc), 4 * 4096)
        # ModelConfig leaves hc_hidden_size None for a model that runs no mHC.
        plain = SimpleNamespace(hidden_size=4096, hc_hidden_size=None)
        self.assertEqual(pp_transfer_hidden_size(plain), 4096)
        self.assertEqual(pp_transfer_hidden_size(SimpleNamespace(hidden_size=64)), 64)

    def test_server_pp8_recipe_validates_under_launch_server(self):
        import sys

        repo_root = str(Path(__file__).resolve().parents[5])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from benchmark.tpu.launch_server import load_recipe, plan_launch

        plan = plan_launch(
            load_recipe("recipe/configs/glm_5_3_flash/server_pp8.py"), inherited={}
        )
        args = plan.config.server_args
        self.assertEqual((args["tp_size"], args["pp_size"], args["ep_size"]), (1, 8, 1))
        self.assertFalse(args["enable_attn_tp_input_scattered"])
        self.assertNotIn("enable_hierarchical_cache", args)
        partition = [int(n) for n in plan.env["SGLANG_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual((len(partition), sum(partition)), (8, 45))

    def test_attention_tp_recipes_use_the_direct_tracer(self):
        # Under Dynamo every graph compiles to a different program on each rank,
        # which returns garbage on libtpu 0.0.50 (torch_tpu#7450), so every
        # attention-TP recipe traces with the direct tracer.
        import sys

        repo_root = str(Path(__file__).resolve().parents[5])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from benchmark.tpu.launch_server import load_recipe, plan_launch
        from benchmark.tpu.recipe.configs.glm_5_3_flash import (
            accuracy,
            mtp,
            mtp_mk,
            pd,
            pd_pp8_tp8,
            perf_mtp_mk,
            server,
            server_mk,
            server_quark_mxfp4,
        )
        from benchmark.tpu.recipe.configs.glm_5_3_flash.experimental import (
            agentx_1m_pd,
        )

        attention_tp = {
            "server": server.CONFIG,
            "mtp": mtp.CONFIG,
            "accuracy": accuracy.CONFIG,
            "server_mk": server_mk.CONFIG,
            "server_quark_mxfp4": server_quark_mxfp4.CONFIG,
            "mtp_mk": mtp_mk.CONFIG,
            "perf_mtp_mk": perf_mtp_mk.CONFIG,
            "pd prefill": pd.PREFILL_CONFIG,
            "pd decode": pd.DECODE_CONFIG,
            "pd_pp8_tp8 decode": pd_pp8_tp8.DECODE_CONFIG,
            "agentx_1m_pd decode": agentx_1m_pd.DECODE_CONFIG,
        }
        for name, config in attention_tp.items():
            with self.subTest(name):
                self.assertEqual(config["server_args"]["tpu_compile_tracer"], "direct")
        # Attention-DP roles keep the Dynamo whole-model fallback.
        for name, config in zip(
            ("prefill", "decode"), pd.roles(prefill_dp=True, decode_dp=True)
        ):
            with self.subTest(f"pd attention-DP {name}"):
                self.assertEqual(config["server_args"]["tpu_compile_tracer"], "dynamo")

        command = plan_launch(
            load_recipe("recipe/configs/glm_5_3_flash/mtp.py"), inherited={}
        ).command
        tracer = command.index("--tpu-compile-tracer")
        self.assertEqual(command[tracer + 1], "direct")

    def test_pd_prefill_keeps_a_host_only_prefix_cache(self):
        # pd.py's prefill caches prefixes with KDA states in the host pool only;
        # its running requests must not be capped by the state slots, its KV pool
        # must not outgrow the states a hit needs, and the decode and every other
        # role built from pd.py stay without the cache.
        import sys
        from copy import deepcopy

        repo_root = str(Path(__file__).resolve().parents[5])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from benchmark.tpu.launch_server import load_recipe, plan_launch
        from benchmark.tpu.recipe.configs.glm_5_3_flash import (
            accuracy,
            pd,
            pd_pp8_tp8,
            server_mk,
            server_pp8,
        )
        from benchmark.tpu.recipe.configs.glm_5_3_flash.experimental import (
            agentx_1m_pd,
        )
        from sglang.srt import runtime_context as rc
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        host_only = "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT"
        plan = plan_launch(
            load_recipe("recipe/configs/glm_5_3_flash/pd.py:PREFILL_CONFIG"),
            # Unset, the launcher resolves the machine's own hostname.
            inherited={"SGLANG_HOST_IP": "10.0.0.1"},
        )
        args = plan.config.server_args
        self.assertEqual(plan.env[host_only], "1")
        self.assertFalse(args["disable_radix_cache"])
        self.assertEqual(args["mamba_radix_cache_strategy"], "extra_buffer")
        self.assertEqual(args["hybrid_cache_checkpoints_level"], 2)
        self.assertTrue(args["enable_hierarchical_cache"])
        self.assertEqual(args["hicache_io_backend"], "raiden")
        host_states = round(args["max_mamba_cache_size"] * args["hicache_ratio"])
        self.assertLessEqual(
            args["max_total_tokens"], host_states * args["context_length"]
        )
        self.assertEqual(args["max_total_tokens"] % args["page_size"], 0)

        # At MR 1 any slot count passes. At 34 (accuracy.py's) the 5 slots a
        # device-snapshot request holds would cap it at 33.
        raised = deepcopy(pd.roles()[0])
        raised["server_args"]["max_running_requests"] = 34
        raised = pd.with_prefix_cache(raised)
        raised_args = raised["server_args"]
        with (
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(
                raised["runtime_env"].get(host_only) == "1"
            ),
            rc.get_context().override_server_args(
                disable_radix_cache=raised_args["disable_radix_cache"],
                mamba_radix_cache_strategy=raised_args["mamba_radix_cache_strategy"],
                enable_hierarchical_cache=raised_args["enable_hierarchical_cache"],
                disable_overlap_schedule=False,
            ),
        ):
            slots_per_request = KVCacheConfigurator._calculate_mamba_ratio(
                SimpleNamespace()
            )
        self.assertGreaterEqual(
            raised_args["max_mamba_cache_size"] // slots_per_request, 34
        )

        # Sized for any recipe's request slots and context, the pool stays within
        # the largest the TP8 prefill has run with; uncapped, MR 34 alone would exceed it.
        operating_points = {
            "pd MR 34": raised,
            "accuracy": accuracy.CONFIG,
            "server_mk": server_mk.CONFIG,
            "server_pp8": server_pp8.CONFIG,
            "pd_pp8_tp8": pd_pp8_tp8.PREFILL_CONFIG,
        }
        for point in agentx_1m_pd.POINTS:
            agentx = agentx_1m_pd.get_config(point)
            operating_points[f"agentx prefill {point}"] = agentx["prefill"]
            operating_points[f"agentx decode {point}"] = agentx["decode"]
        for name, config in operating_points.items():
            with self.subTest(name):
                role = deepcopy(pd.roles()[0])
                for key in ("max_running_requests", "context_length"):
                    role["server_args"][key] = config["server_args"][key]
                sized = pd.with_prefix_cache(role)["server_args"]
                self.assertLessEqual(sized["max_total_tokens"], 2_977_152)

        others = {
            "pd decode": pd.DECODE_CONFIG,
            "pd_pp8_tp8 prefill": pd_pp8_tp8.PREFILL_CONFIG,
            "pd attention-DP prefill": pd.roles(prefill_dp=True, decode_dp=True)[0],
        }
        for name, config in others.items():
            with self.subTest(name):
                self.assertTrue(config["server_args"]["disable_radix_cache"])
                self.assertNotIn("enable_hierarchical_cache", config["server_args"])
                self.assertNotIn(host_only, config["runtime_env"])
        # The AgentX P/D prefill keeps its own device-snapshot cache.
        self.assertNotIn(host_only, agentx_1m_pd.PREFILL_CONFIG["runtime_env"])

    def test_mhc_envs_off_select_the_traceable_torch_path(self):
        with ExitStack() as stack:
            for env in _MHC_ENVS:
                stack.enter_context(env.override(False))
            self.assertFalse(_use_aiter_mhc())
            self.assertFalse(_use_tilelang_mhc_pre())
            self.assertFalse(_use_tilelang_mhc_post())

    def test_nested_checkpoint_config_preserves_attention_types_and_gate(self):
        cfg = Glm5NextConfig(
            text_config={
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention"] * 3 + ["deepseek_sparse_attention"],
                "linear_attn_config": {
                    "num_heads": 64,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0,
                    "kda_layers": [0, 1, 2],
                    "full_attn_layers": [3],
                },
            }
        )
        text = glm5_next_config(SimpleNamespace(hf_config=cfg, is_draft_model=False))
        self.assertIs(text, cfg.text_config)
        self.assertEqual(text.linear_layer_ids, [0, 1, 2])
        self.assertEqual(text.full_attention_layer_ids, [3])
        self.assertEqual(text.layer_types[-1], "deepseek_sparse_attention")
        self.assertEqual(text.linear_attn_config["gate_lower_bound"], -5.0)

    def test_gated_rms_norm_matches_high_precision_reference(self):
        generator = torch.Generator().manual_seed(53)
        norm = FusedRMSNormGated(8, eps=1e-6, activation="sigmoid")
        with torch.no_grad():
            norm.weight.copy_(torch.randn(8, generator=generator))
        for tokens in (1, 5):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(tokens=tokens, dtype=dtype):
                    x = torch.randn(tokens, 2, 8, generator=generator).to(dtype)
                    gate = torch.linspace(-20, 20, x.numel()).reshape_as(x).to(dtype)
                    xf = x.double()
                    expected = (
                        xf / (xf.square().mean(-1, keepdim=True) + norm.eps).sqrt()
                    )
                    expected = (
                        expected * norm.weight.double() / (1 + (-gate.double()).exp())
                    ).to(dtype)
                    output = norm.forward_native(x, gate)
                    torch.testing.assert_close(output, expected)
                    self.assertEqual(output.dtype, dtype)

    def test_torch_mhc_matches_numpy(self):
        rng = np.random.default_rng(53)
        h, d, tokens = 4, 8, 3
        rms_eps, hc_eps, iters = 1e-5, 1e-6, 20
        x = rng.normal(size=(tokens, h, d))
        fn = rng.normal(scale=0.1, size=((2 + h) * h, h * d))
        scale = np.array([0.8, 1.1, 1.3])
        base = rng.normal(scale=0.3, size=(2 + h) * h)
        branch = rng.normal(size=(tokens, d))
        expected, expected_post, expected_comb, expected_output = [], [], [], []
        for row, branch_row in zip(x, branch):
            normalized = row.ravel() / np.sqrt(np.mean(row**2) + rms_eps)
            logits = fn @ normalized
            pre = 1 / (1 + np.exp(-(logits[:h] * scale[0] + base[:h]))) + hc_eps
            post = 2 / (1 + np.exp(-(logits[h : 2 * h] * scale[1] + base[h : 2 * h])))
            matrix = (logits[2 * h :] * scale[2] + base[2 * h :]).reshape(h, h)
            matrix = np.exp(matrix - matrix.max(axis=1, keepdims=True))
            matrix = matrix / matrix.sum(axis=1, keepdims=True) + hc_eps
            matrix /= matrix.sum(axis=0, keepdims=True) + hc_eps
            for _ in range(iters - 1):
                matrix /= matrix.sum(axis=1, keepdims=True) + hc_eps
                matrix /= matrix.sum(axis=0, keepdims=True) + hc_eps
            expected.append(pre @ row)
            expected_post.append(post)
            expected_comb.append(matrix.ravel())
            # H_res mixes streams as matrix.T @ row: a transposed mixer fails here.
            expected_output.append(
                (matrix.T @ row + post[:, None] * branch_row).ravel()
            )
        x_t, fn_t, scale_t, base_t, branch_t = (
            torch.tensor(value, dtype=torch.float32)
            for value in (x, fn, scale, base, branch)
        )
        residual = x_t.reshape(tokens, h * d)
        with ExitStack() as stack:
            for env in _MHC_ENVS:
                stack.enter_context(env.override(False))
            collapsed, comb, post, norm_fused = hc_pre(
                residual,
                fn_t,
                scale_t,
                base_t,
                hc_mult=h,
                rms_eps=rms_eps,
                hc_eps=hc_eps,
                sinkhorn_iters=iters,
            )
            output = hc_post(branch_t, residual, post, comb, hc_mult=h)
        self.assertFalse(norm_fused)
        for actual, reference in zip(
            (collapsed, post, comb, output),
            (expected, expected_post, expected_comb, expected_output),
        ):
            np.testing.assert_allclose(actual.numpy(), reference, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
