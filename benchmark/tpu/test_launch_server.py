"""CPU-only regression checks for launcher topology and runtime defaults."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from benchmark.tpu.launch_server import (
    LaunchConfig,
    load_recipe,
    plan_launch,
    resolve_server,
)


class TestRuntimeEnvironment(unittest.TestCase):
    def test_nightly_checks_final_extra_args_before_enabling_prefetch(self):
        for extra_args, enabled in (
            (["--base-gpu-id", "4"], False),
            (["--use-ray"], False),
            (["--weight-loader-disable-mmap"], False),
            (["--weight-loader-drop-cache-after-load"], True),
        ):
            with self.subTest(extra_args=extra_args):
                plan = plan_launch(
                    {
                        "server_args": {"model_path": "checkpoint", "tp_size": 8},
                        "extra_args": extra_args,
                    },
                    {"CI_WEIGHT_LOADER_PREFETCH": "1"},
                )
                self.assertEqual(
                    "--weight-loader-prefetch-checkpoints" in plan.command, enabled
                )
                if enabled:
                    self.assertNotIn(
                        "--weight-loader-drop-cache-after-load", plan.command
                    )
                    self.assertFalse(
                        plan.config.server_args["weight_loader_drop_cache_after_load"]
                    )
                else:
                    self.assertNotIn("LOCAL_SIZE", plan.env)

    def test_recipe_mmap_opt_out_keeps_the_launch_unchanged(self):
        plan = plan_launch(
            {
                "server_args": {
                    "model_path": "checkpoint",
                    "tp_size": 8,
                    "weight_loader_disable_mmap": True,
                }
            },
            {"CI_WEIGHT_LOADER_PREFETCH": "1"},
        )
        self.assertNotIn("--weight-loader-prefetch-checkpoints", plan.command)
        self.assertIn("--weight-loader-disable-mmap", plan.command)
        self.assertNotIn("LOCAL_SIZE", plan.env)

    def config(self, **runtime_envs):
        return LaunchConfig(
            {
                "model_path": "openai/gpt-oss-120b",
                "tp_size": 8,
                "enable_torch_compile": True,
            },
            runtime_envs,
        )

    def test_single_host_preserves_hardware_metadata_not_cross_host_rendezvous(self):
        inherited = {
            "TPU_TOPOLOGY": "2x2x1",
            "TPU_ACCELERATOR_TYPE": "v7x",
            "TPU_WORKER_HOSTNAMES": "prefill,decode",
            "TPU_WORKER_ID": "1",
            "TPU_PROCESS_ADDRESSES": "prefill:8470,decode:8470",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": "prefill:8070,decode:8070",
            "TORCH_TPU_TOPOLOGY": "4,2,1,2",
            "MEGASCALE_COORDINATOR_ADDRESS": "prefill:8080",
            "TPU_VISIBLE_CHIPS": "0",
        }
        resolved, env = resolve_server(self.config(), inherited, single_host=True)
        self.assertEqual(resolved.server_args["nnodes"], 1)
        for name in ("TPU_TOPOLOGY", "TPU_ACCELERATOR_TYPE"):
            self.assertEqual(env[name], inherited[name])
        for name in inherited.keys() - {"TPU_TOPOLOGY", "TPU_ACCELERATOR_TYPE"}:
            self.assertNotIn(name, env)
        self.assertIn("TPU_WORKER_HOSTNAMES", inherited)

    def test_multihost_preserves_topology(self):
        config = self.config()
        config.server_args.update(nnodes=2, node_rank=1)
        inherited = {"TPU_TOPOLOGY": "4x2x1", "TPU_WORKER_HOSTNAMES": "host0,host1"}
        resolved, env = resolve_server(config, inherited)
        self.assertEqual(env["TPU_TOPOLOGY"], "4x2x1")
        self.assertEqual(env["TPU_WORKER_HOSTNAMES"], "host0,host1")
        self.assertEqual(resolved.server_args["dist_init_addr"], "host0:10011")

    def test_ci_prefetch_reaches_the_server_command_and_metadata(self):
        plan = plan_launch(
            {"server_args": self.config().server_args},
            inherited={"CI_WEIGHT_LOADER_PREFETCH": "1"},
        )
        self.assertIn("--weight-loader-prefetch-checkpoints", plan.command)
        self.assertEqual(plan.env["LOCAL_SIZE"], "8")
        self.assertTrue(plan.config.server_args["weight_loader_prefetch_checkpoints"])

    def test_cache_defaults_follow_resolved_model_and_home(self):
        _, env = resolve_server(
            self.config(), {"MODEL": "Qwen/Model-FP8", "HOME": "/tmp/launcher-home"}
        )
        self.assertEqual(
            env["TORCH_TPU_TIER2_COMPILATION_CACHE"], "torchtpu_qwen_model_fp8"
        )
        self.assertEqual(
            env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"],
            "/tmp/launcher-home/.cache/torch_tpu_compile_cache",
        )

    def test_cache_overrides_and_explicit_removal(self):
        tier2 = "TORCH_TPU_TIER2_COMPILATION_CACHE"
        tier3 = "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"
        _, env = resolve_server(
            self.config(**{tier2: None, tier3: "/tmp/explicit-cache"}),
            {tier2: "inherited"},
        )
        self.assertNotIn(tier2, env)
        self.assertEqual(env[tier3], "/tmp/explicit-cache")
        _, env = resolve_server(self.config(), {tier2: "retained"})
        self.assertEqual(env[tier2], "retained")
        _, env = resolve_server(self.config(), {"ENABLE_COMPILE_CACHE": "0"})
        self.assertEqual(env[tier2], "disabled")
        self.assertNotIn(tier3, env)

    def test_cache_off_disables_torch_tpu_implicit_tier2(self):
        # With no tier-2 name torch_tpu falls back to an implicit "default"
        # tier-2 cache whenever WORLD_SIZE > 1; off must say "disabled".
        sentinel = "TORCH_TPU_TIER2_COMPILATION_CACHE"
        _, env = resolve_server(self.config(), {"ENABLE_COMPILE_CACHE": "0"})
        self.assertEqual(env[sentinel], "disabled")
        _, env = resolve_server(
            self.config(), {"ENABLE_COMPILE_CACHE": "0", sentinel: "explicit"}
        )
        self.assertEqual(env[sentinel], "explicit")
        _, env = resolve_server(
            self.config(**{sentinel: None}), {"ENABLE_COMPILE_CACHE": "0"}
        )
        self.assertNotIn(sentinel, env)
        _, env = resolve_server(self.config(), {})
        self.assertNotEqual(env[sentinel], "disabled")

    def test_migrated_recipes_include_shell_runtime_defaults(self):
        for recipe in (
            "gpt_oss_120b/singlehost_spec.py",
            "qwen3_coder_30b_a3b_fp8.py",
            "qwen3_5_397b/server.py",
        ):
            with self.subTest(recipe=recipe):
                recipe_config = load_recipe("recipe/configs/" + recipe)
                _, env = resolve_server(LaunchConfig.from_dict(recipe_config), {})
                for name, expected in {
                    "TPU_ENABLE_DIAGNOSTIC_COORDINATOR": "0",
                    "TPU_DISABLE_DIAGNOSTIC_COORDINATOR": "1",
                    "TPU_DIAGNOSTIC_HARVESTER_INTERVAL_SEC": "86400",
                    "TORCH_LOGS": "+recompiles",
                    "HF_HUB_OFFLINE": "0",
                    "TRANSFORMERS_OFFLINE": "0",
                }.items():
                    self.assertEqual(env[name], expected)
                self.assertIn("TORCH_TPU_TIER2_COMPILATION_CACHE", env)
                _, overridden = resolve_server(
                    LaunchConfig.from_dict(
                        recipe_config,
                        {"HF_HUB_OFFLINE": "1", "TORCH_LOGS": None},
                    ),
                    {},
                )
                self.assertEqual(overridden["HF_HUB_OFFLINE"], "1")
                self.assertNotIn("TORCH_LOGS", overridden)

    def test_concurrency_selects_get_config(self):
        recipe = "recipe/configs/muse_spark/agentic.py"
        config = load_recipe(recipe, 24)
        self.assertEqual(config["server_args"]["max_running_requests"], 6)
        self.assertEqual(config["runtime_env"]["SGLANG_TPU_MUSE_MK_MAX_ROWS"], "48")
        for name, concurrency in (
            (recipe, 2),
            (recipe, None),
            ("recipe/configs/muse_spark/server.py", 16),
        ):
            with self.subTest(name=name, concurrency=concurrency):
                with self.assertRaises(ValueError):
                    load_recipe(name, concurrency)

    def test_agentx_pd_modes(self):
        """A PP prefill must run without the megakernel (the model rejects it under PP)."""
        from benchmark.tpu.recipe.configs.muse_spark.agentic import get_config

        prefill, decode = (get_config(24, mode=m) for m in ("prefill", "decode"))
        self.assertEqual(prefill["server_args"]["pp_size"], 2)
        for config in (prefill, decode):
            # A rank != 0 in a one-host group makes launch_server start nothing.
            self.assertEqual(config["runtime_env"]["SGLANG_LAUNCHER_RANK"], "0")
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_MUSE_MEGAKERNEL"], "0")
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_MUSE_MEGAKERNEL"], "1")
        self.assertEqual(decode["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"], "1")
        for config, mode in ((prefill, "prefill"), (decode, "decode")):
            self.assertEqual(config["server_args"]["disaggregation_mode"], mode)
        self.assertNotIn("disaggregation_mode", get_config(24)["server_args"])
        with self.assertRaises(ValueError):
            get_config(24, mode="router")

    def test_agentx_mk_prefill(self):
        """--mk-prefill adds its envs on the fp8 SAL pool and refuses what it cannot run."""
        from benchmark.tpu.recipe.configs.muse_spark.agentic import (
            MK_PREFILL_ENV,
            get_config,
        )

        env = get_config(24, mk_prefill=True)["runtime_env"]
        for name, value in MK_PREFILL_ENV.items():
            self.assertEqual(env[name], value)
        self.assertNotIn("SGLANG_TPU_MUSE_MK_PREFILL", get_config(24)["runtime_env"])
        for concurrency, mode in ((8, "mixed"), (24, "decode"), (24, "prefill")):
            with self.subTest(concurrency=concurrency, mode=mode):
                with self.assertRaises(ValueError):
                    get_config(concurrency, mode=mode, mk_prefill=True)


class TestDeepSeekV41FlashAgentXRecipes(unittest.TestCase):
    """CPU checks for DeepSeek-V4.1-Flash AgentX configs, proxy router, and sweep script."""

    PKG = "recipe/configs/deepseek_v41_flash_agx"
    CONCS = (1, 4, 8, 16, 32, 64, 128, 256)
    # c1, c4 and c8 run layout 2 (TP8 attention, EP4 local MoE); c16 and up DP8 / EP8.
    LAYOUT2_CONCS = (1, 4, 8)

    def test_per_concurrency_recipes_and_loader_match(self):
        agentx_recipe = f"{self.PKG}/deepseek_v41_flash_dspark_agentx.py"
        expected_max_running = {
            1: 1,
            4: 4,
            8: 8,
            16: 128,
            32: 128,
            64: 256,
            128: 384,
            256: 512,
        }
        base_before = deepcopy(load_recipe(agentx_recipe))
        for conc in self.CONCS:
            with self.subTest(concurrency=conc):
                direct = load_recipe(f"{self.PKG}/deepseek_v41_flash_dspark_c{conc}.py")
                via_selector = load_recipe(agentx_recipe, conc)
                self.assertEqual(direct, via_selector)

                plan = plan_launch(direct, inherited={})
                args = plan.config.server_args
                if conc in self.LAYOUT2_CONCS:
                    self.assertEqual(args["attn_dp_size"], 1)
                    self.assertEqual(args["tp_size"], 8)
                    self.assertEqual(args["ep_size"], 4)
                else:
                    self.assertEqual(args["attn_dp_size"], 8)
                    self.assertEqual(args["ep_size"], 8)
                    self.assertEqual(plan.env["SGLANG_TPU_DSV41_FUSED_EP"], "1")
                    self.assertEqual(
                        plan.env["SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED"], "1"
                    )
                    self.assertIn(
                        plan.env["SGLANG_TPU_DSV41_EXPERT_FORMAT"], ("k512", "k32z")
                    )
                self.assertEqual(args["tpu_compile_tracer"], "direct")
                self.assertTrue(args["use_spmd_compile"])
                self.assertEqual(args["speculative_algorithm"], "DSPARK")
                self.assertTrue(args["enable_encoder_swa_bounded_replay"])
                self.assertTrue(args["enable_decoder_swa_bounded_replay"])
                self.assertEqual(
                    args["max_running_requests"], expected_max_running[conc]
                )
                self.assertIn("--no-enable-multimodal", plan.command)

                # Tuned values (compile buckets, chunk size, prefill/decode
                # interval, CPU affinity) change often; check only invariants.
                self.assertGreaterEqual(args["max_running_requests"], conc)
                self.assertEqual(
                    args["chunked_prefill_size"], args["max_prefill_tokens"]
                )
                compile_bs = args["tpu_compile_bs"]
                self.assertEqual(compile_bs, sorted(set(compile_bs)))
                self.assertGreaterEqual(compile_bs[-1], min(conc, 64))
                # 0 turns the interval off (c4 does).
                self.assertGreaterEqual(args["prefill_decode_interval"], 0)
        self.assertEqual(load_recipe(agentx_recipe), base_before)
        with self.assertRaises(ValueError):
            load_recipe(agentx_recipe, 12)

    def test_affinity_proxy_router_pins_sessions_and_subagents(self):
        from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.affinity_proxy import (
            Router,
        )

        router = Router(dp=4, active_s=300.0)
        r0 = router.pick("root-a", None)
        router.inflight[r0] += 1
        # Repeat turn for root-a stays on the same rank.
        self.assertEqual(router.pick("root-a", None), r0)
        # Subagent pins to its parent's rank even while r0 has higher inflight.
        self.assertEqual(router.pick("child-a1", "root-a"), r0)
        # New independent root avoids the busy rank r0.
        r1 = router.pick("root-b", None)
        self.assertNotEqual(r1, r0)
        summary = router.summary()
        self.assertEqual(summary["dp"], 4)
        self.assertEqual(summary["roots"][r0], 1)
        self.assertEqual(summary["children"][r0], 1)
        self.assertEqual(summary["roots"][r1], 1)
        self.assertEqual(summary["sessions"], 3)

    def test_run_agentx_print_only_renders_server_proxy_and_aiperf(self):
        repo_root = Path(__file__).resolve().parents[2]
        script = (
            repo_root
            / "benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh"
        )
        with tempfile.TemporaryDirectory() as tmp:
            engram_dir = "gs://bucket/dsv41-engram-mxfp4"
            base_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("ENGRAM_TABLE_DIR", "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR")
            }
            env = {
                **base_env,
                "PRINT_ONLY": "1",
                "CONCS": "4 64",
                "RUN_DIR": tmp,
                "PYTHON": sys.executable,
                "ENGRAM_TABLE_DIR": engram_dir,
            }
            subprocess.run(["bash", str(script)], env=env, check=True)
            for conc, expected_max, dp in ((4, 4, 1), (64, 256, 8)):
                out = Path(tmp) / f"c{conc}"
                cfg = json.loads((out / "server_config.json").read_text())
                self.assertEqual(
                    cfg["server_args"]["max_running_requests"], expected_max
                )
                self.assertTrue(cfg["server_args"]["enable_metrics"])
                self.assertTrue(cfg["server_args"]["enable_cache_report"])
                self.assertEqual(cfg["runtime_env"]["SGLANG_TIMEOUT_KEEP_ALIVE"], "900")
                self.assertEqual(cfg["runtime_env"]["SGLANG_SIMULATE_ACC_LEN"], "3.51")

                plan = json.loads((out / "launch_plan.json").read_text())
                self.assertIn("--enable-metrics", plan["command"])
                self.assertIn("--enable-cache-report", plan["command"])

                proxy_cmd = (out / "proxy_command.txt").read_text()
                self.assertIn("affinity_proxy.py", proxy_cmd)
                self.assertIn("--port 30001", proxy_cmd)
                self.assertIn("--upstream-port 30000", proxy_cmd)
                self.assertIn(f"--dp {dp}", proxy_cmd)

                bench_cmd = (out / "benchmark_command.txt").read_text()
                self.assertIn(
                    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true",
                    bench_cmd,
                )
                self.assertIn("--url http://localhost:30001", bench_cmd)
                self.assertIn(
                    "--server-metrics http://localhost:30000/metrics", bench_cmd
                )
                self.assertIn(f"--concurrency {conc}", bench_cmd)

            # EVAL=1 disables simulated acceptance length; USE_PROXY=0 hits server directly.
            eval_dir = Path(tmp) / "eval_direct"
            subprocess.run(
                ["bash", str(script)],
                env={
                    **env,
                    "CONCS": "32",
                    "RUN_DIR": str(eval_dir),
                    "EVAL": "1",
                    "USE_PROXY": "0",
                },
                check=True,
            )
            eval_cfg = json.loads((eval_dir / "c32/server_config.json").read_text())
            self.assertNotIn("SGLANG_SIMULATE_ACC_LEN", eval_cfg["runtime_env"])
            self.assertFalse((eval_dir / "c32/proxy_command.txt").exists())
            self.assertIn(
                "--url http://localhost:30000",
                (eval_dir / "c32/benchmark_command.txt").read_text(),
            )

            # The recipes load Engram from the checkpoint: without a table export
            # the config renders with no placeholder and no warning.
            unset_dir = Path(tmp) / "engram_unset"
            unset_env = {k: v for k, v in env.items() if k != "ENGRAM_TABLE_DIR"}
            result = subprocess.run(
                ["bash", str(script)],
                env={**unset_env, "CONCS": "32", "RUN_DIR": str(unset_dir)},
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertNotIn("ENGRAM_TABLE_DIR is not set", result.stderr)
            unset_cfg = json.loads((unset_dir / "c32/server_config.json").read_text())
            self.assertFalse(
                unset_cfg["runtime_env"]
                .get("SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR", "")
                .startswith("REQUIRED:")
            )


if __name__ == "__main__":
    unittest.main()
