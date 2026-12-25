"""Unit tests for Python recipe dictionaries and CLI flag conversion."""

import importlib
import json
import os
import shlex
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

# Keep Bazel's runfiles path instead of following its symlink to the checkout.
ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import load_recipe, plan_launch
from benchmark.tpu.recipe.configs import base, config_eval
from benchmark.tpu.recipe.configs.base import CONFIG as BASE_CONFIG
from benchmark.tpu.recipe.configs.qwen3_0_6b import CONFIG
from scripts.ci.tpu import render_recipe
from sglang.srt.disaggregation.registry import (
    TransferBackend,
    unregister_transfer_backend,
)
from sglang_tpu.disaggregation import register_tpu_transfer_backend

_REGISTERED_TPU_TRANSFER_BACKEND = False


def setUpModule():
    global _REGISTERED_TPU_TRANSFER_BACKEND
    try:
        TransferBackend("tpu-sync")
        _REGISTERED_TPU_TRANSFER_BACKEND = False
    except ValueError:
        register_tpu_transfer_backend()
        _REGISTERED_TPU_TRANSFER_BACKEND = True


def tearDownModule():
    if _REGISTERED_TPU_TRANSFER_BACKEND:
        unregister_transfer_backend("tpu-sync")


def _server_argv(command):
    """Strip either the Python module launcher or the Bazel executable prefix."""
    start = next(i for i, argument in enumerate(command) if argument.startswith("--"))
    return command[start:]


class TestTpuConfigEval(unittest.TestCase):
    def test_example_config(self):
        self.assertEqual(CONFIG["server_args"]["context_length"], 128)
        self.assertEqual(CONFIG["server_args"]["max_running_requests"], 1)
        self.assertEqual(CONFIG["runtime_env"]["TPU_VISIBLE_CHIPS"], "0")
        self.assertNotIn("model_path", BASE_CONFIG["server_args"])
        self.assertEqual(list(BASE_CONFIG["runtime_env"]), ["SGLANG_PLATFORM"])

    def test_inherited_platform_reaches_recipe_servers(self):
        """Recipes default to mode B (tpu_oot) and forward any inherited override."""
        env = {k: v for k, v in os.environ.items() if k != "SGLANG_PLATFORM"}
        try:
            for inherited, expected in (
                (None, "tpu_oot"),
                ("tpu", "tpu"),
                ("tpu_oot", "tpu_oot"),
            ):
                case = (
                    env if inherited is None else {**env, "SGLANG_PLATFORM": inherited}
                )
                with (
                    self.subTest(inherited=inherited),
                    patch.dict(os.environ, case, clear=True),
                ):
                    runtime_env = importlib.reload(base).CONFIG["runtime_env"]
                    self.assertEqual(runtime_env["SGLANG_PLATFORM"], expected)
        finally:
            importlib.reload(base)

    def test_config_overrides_do_not_modify_shared_defaults(self):
        original = deepcopy(CONFIG)
        original_base = deepcopy(BASE_CONFIG)
        config = deepcopy(CONFIG)
        config["server_args"].update(port=30001, context_length=256)
        config["server_args"]["tpu_compile_bs"].append(4)
        config["runtime_env"]["TPU_VISIBLE_CHIPS"] = "1"
        args = config_eval.server_args_to_cli(config["server_args"])
        self.assertEqual(args[args.index("--port") + 1], "30001")
        self.assertEqual(args[args.index("--context-length") + 1], "256")
        start = args.index("--tpu-compile-bs")
        self.assertEqual(args[start : start + 3], ["--tpu-compile-bs", "1", "4"])
        self.assertEqual(CONFIG, original)
        self.assertEqual(BASE_CONFIG, original_base)

    def test_cli_value_types(self):
        settings = {
            "model_path": "a b; $(not-a-command)",
            "port": 30000,
            "enable_torch_compile": True,
            "disable_radix_cache": False,
            "quantization": None,
            "cuda_graph_bs": [1, 4, 8],
            "json_model_override_args": {"rope_scaling": {"factor": 2}},
        }
        original = deepcopy(settings)
        args = config_eval.server_args_to_cli(settings)
        self.assertEqual(
            args[:-2],
            [
                "--model-path",
                "a b; $(not-a-command)",
                "--port",
                "30000",
                "--enable-torch-compile",
                "--cuda-graph-bs",
                "1",
                "4",
                "8",
            ],
        )
        flag, value = args[-2:]
        self.assertEqual(flag, "--json-model-override-args")
        self.assertEqual(json.loads(value), settings["json_model_override_args"])
        self.assertEqual(settings, original)

    def test_flags_are_visible_to_existing_ci_argument_checks(self):
        args = config_eval.server_args_to_cli(
            {"quantization": "modelopt_fp8", "lora_paths": {"adapter": "/tmp/adapter"}}
        )
        self.assertEqual(args[:2], ["--quantization", "modelopt_fp8"])
        self.assertEqual(args[2], "--lora-paths")
        self.assertEqual(json.loads(args[3]), {"adapter": "/tmp/adapter"})


class TestMultiHostPDEngines(unittest.TestCase):
    """A P/D engine that spans a slice launches as a multi-node server on each
    of the slice's hosts, with its role and the Raiden backend."""

    RECIPE = "recipe/configs/kimi_k3/pd.py"

    def test_each_engine_plans_one_rank_of_a_four_host_server(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        topology = {"TPU_WORKER_ID": "2", "TPU_WORKER_HOSTNAMES": "h0,h1,h2,h3"}
        for export, role in (
            ("PREFILL_CONFIG", "prefill"),
            ("DECODE_CONFIG", "decode"),
        ):
            with self.subTest(engine=export):
                plan = plan_launch(
                    load_recipe(f"{self.RECIPE}:{export}"), inherited=topology
                )
                args = plan.config.server_args
                self.assertEqual((args["nnodes"], args["node_rank"]), (4, 2))
                self.assertEqual(args["dist_init_addr"], "h0:10011")
                self.assertEqual(args["disaggregation_mode"], role)
                self.assertEqual(args["disaggregation_transfer_backend"], "raiden")
                self.assertIsNone(plan.router)
                argv = _server_argv(plan.command)
                parser = argparse.ArgumentParser()
                ServerArgs.add_cli_args(parser)
                parser.parse_args(argv)

    def test_a_recipe_without_engines_cannot_be_selected(self):
        with self.assertRaisesRegex(ValueError, "Select PREFILL_CONFIG"):
            load_recipe("recipe/configs/kimi_k26/mmmu.py:PREFILL_CONFIG")


class TestAccuracyRecipes(unittest.TestCase):
    MULTIHOST = (
        "recipe/configs/deepseek_r1_0528/accuracy.py",
        "recipe/configs/deepseek_v3_1/accuracy.py",
        "recipe/configs/kimi_k26/mmmu.py",
    )
    SINGLE_HOST = (
        "recipe/configs/qwen3_5_397b/server.py",
        "recipe/configs/gpt_oss_20b/accuracy.py",
        "recipe/configs/gemma4_31b/accuracy.py",
        "recipe/configs/gemma4_26b_a4b/accuracy.py",
        "recipe/configs/gpt_oss_120b/accuracy_aime.py",
        "recipe/configs/gpt_oss_120b/accuracy_gpqa.py",
        "recipe/configs/gpt_oss_120b/accuracy_gsm8k.py",
        "recipe/configs/gpt_oss_120b/accuracy_mmlupro.py",
    )

    def test_multihost_rank_resolves_from_jobset_topology(self):
        topology = {"TPU_WORKER_ID": "1", "TPU_WORKER_HOSTNAMES": "rank0,rank1"}
        for recipe in self.MULTIHOST:
            with self.subTest(recipe=recipe):
                plan = plan_launch(load_recipe(recipe), inherited=topology)
                args = plan.config.server_args
                self.assertEqual((args["nnodes"], args["node_rank"]), (2, 1))
                self.assertEqual(args["dist_init_addr"], "rank0:10011")
                self.assertEqual((args["tp_size"], args["ep_size"]), (16, 16))
                # DP attention is all-or-nothing: --dp-size without
                # --enable-dp-attention silently serves one attention group.
                dp_size = args.get("dp_size", 1)
                if dp_size > 1:
                    self.assertTrue(args.get("enable_dp_attention"), recipe)
                    self.assertEqual(args["tp_size"] % dp_size, 0, recipe)
                    # attention TP > 1 needs the LM head split the same way.
                    self.assertTrue(args.get("enable_dp_lm_head"), recipe)
                    self.assertIn("--dp-size", plan.command)
                else:
                    self.assertNotIn("--dp-size", plan.command)
                    self.assertNotIn("--enable-dp-attention", plan.command)

    def test_derived_recipe_does_not_mutate_its_base(self):
        from benchmark.tpu.recipe.configs.deepseek_r1_0528.accuracy import CONFIG as R1
        from benchmark.tpu.recipe.configs.deepseek_v3_1.accuracy import CONFIG as V31

        self.assertEqual(R1["server_args"]["model_path"], "/weights/DeepSeek-R1-0528")
        self.assertEqual(R1["server_args"]["reasoning_parser"], "deepseek-r1")
        self.assertEqual(V31["server_args"]["reasoning_parser"], "deepseek-v3")
        self.assertEqual(
            {
                k: v
                for k, v in V31["server_args"].items()
                if k not in ("model_path", "reasoning_parser")
            },
            {
                k: v
                for k, v in R1["server_args"].items()
                if k not in ("model_path", "reasoning_parser")
            },
        )

    def test_recipes_include_shell_runtime_defaults(self):
        for recipe in self.MULTIHOST + self.SINGLE_HOST:
            with self.subTest(recipe=recipe):
                plan = plan_launch(load_recipe(recipe), inherited={})
                self.assertEqual(plan.env["TORCH_LOGS"], "+recompiles")
                self.assertEqual(plan.env["SGLANG_TPU_PRELOAD_TELEMETRY_STUB"], "1")
                self.assertIn("--enable-torch-compile", plan.command)

    def test_every_recipe_still_parses_as_server_args(self):
        """Every flag a recipe emits must exist on ServerArgs at this revision.

        An upstream rename leaves the recipe emitting a flag the server no
        longer takes, and the job dies in bring-up on the slice: the sync that
        split --cuda-graph-bs into -decode/-prefill made the bare flag an
        ambiguous prefix, which argparse rejects.
        """
        import argparse

        from sglang.srt.server_args import ServerArgs

        topology = {"TPU_WORKER_ID": "0", "TPU_WORKER_HOSTNAMES": "h0,h1"}
        for recipe in self.MULTIHOST + self.SINGLE_HOST:
            with self.subTest(recipe=recipe):
                plan = plan_launch(load_recipe(recipe), inherited=topology)
                argv = _server_argv(plan.command)
                parser = argparse.ArgumentParser()
                ServerArgs.add_cli_args(parser)
                try:
                    parser.parse_args(argv)
                except SystemExit as exit_code:
                    self.fail(f"{recipe}: server rejects its own flags ({exit_code})")

    def test_every_multihost_accuracy_test_launches_one_of_these_recipes(self):
        """The JobSet runs MULTIHOST_LAUNCH["launch_script"] on every host.

        A .py value is handed to the Python launcher by jobset-tpu.yaml; a typo
        would only surface as a JobSet that never serves.
        """
        import ast

        declared = set()
        for path in sorted(
            (ROOT / "test/registered/tpu/nightly-accuracy").glob("test_*.py")
        ):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == "MULTIHOST_LAUNCH" for t in node.targets
                ):
                    script = ast.literal_eval(node.value)["launch_script"]
                    self.assertTrue(
                        (ROOT / "benchmark/tpu" / script).is_file(), f"{path}: {script}"
                    )
                    declared.add(script)
        self.assertEqual(declared, set(self.MULTIHOST))


class TestKimiK3Recipes(unittest.TestCase):
    def test_host_launch_switches_stay_on_the_k31_native_decode(self):
        """The host-side decode launch switches and the VMEM right-size were
        validated only on the Kimi-K3.1 per-op native decode (the right-size
        changes Kimi-K3's greedy output); no Kimi-K3 recipe may set them."""
        from benchmark.tpu.recipe.configs.kimi_k3_1.server import (
            NATIVE_DECODE_HOST_ENV,
        )

        self.assertEqual(len(NATIVE_DECODE_HOST_ENV), 4)
        native = load_recipe("recipe/configs/kimi_k3_1/server.py")
        for key, value in NATIVE_DECODE_HOST_ENV.items():
            self.assertEqual(native["runtime_env"][key], value)
        for recipe in ("server.py", "server_mk.py", "dspark.py", "dspark_mk.py"):
            with self.subTest(recipe=recipe):
                config = load_recipe(f"recipe/configs/kimi_k3/{recipe}")
                self.assertFalse(
                    set(NATIVE_DECODE_HOST_ENV) & set(config["runtime_env"])
                )


class TestWorkloadProfiles(unittest.TestCase):
    """A profile sizes a workload; it must not restate how a model is served."""

    def test_profiles_set_only_sizing_keys(self):
        """A stray key here would silently re-serve the model.

        apply_profile() feeds the cookbook generator, so that would publish a
        different parallelism or backend than the gates validated.
        """
        from benchmark.tpu.recipe.configs.profiles import PROFILE_KEYS, PROFILES

        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                self.assertEqual(set(profile["server_args"]) - set(PROFILE_KEYS), set())

    def test_apply_profile_does_not_modify_its_inputs(self):
        from benchmark.tpu.recipe.configs.profiles import PROFILES, apply_profile

        config = deepcopy(CONFIG)
        original, profile = deepcopy(config), PROFILES["chat_1k1k"]
        original_profile = deepcopy(profile)
        sized = apply_profile(config, profile)
        self.assertEqual(config, original)
        self.assertEqual(profile, original_profile)
        self.assertEqual(sized["server_args"]["max_running_requests"], 64)
        # The chunk follows the profile's prefill bucket, not the base's.
        self.assertEqual(
            sized["server_args"]["chunked_prefill_size"], profile["prefill_tokens"]
        )


class TestRenderedCookbookCommands(unittest.TestCase):
    """Every generated cookbook command must be one the server accepts.

    The page tells a reader to paste it on a clean host, so a flag the server
    has since renamed is a bring-up failure nobody sees in CI.
    """

    PAGES = (
        "docs/cookbook/autoregressive/OpenAI/GPT-OSS.mdx",
        "docs/cookbook/autoregressive/Moonshotai/Kimi-K3.mdx",
        "docs/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro.mdx",
    )

    def test_a_selected_engine_command_exports_the_engine_env(self):
        from benchmark.tpu.recipe.configs.kimi_k3_1.pd import DECODE_CONFIG

        block = render_recipe.render(
            "recipe/configs/kimi_k3_1/pd.py:DECODE_CONFIG", "long_128k_c64"
        )
        env = render_recipe.extra_runtime_env(DECODE_CONFIG["runtime_env"])
        self.assertIn("LIBTPU_INIT_ARGS", env)
        for name, value in env.items():
            with self.subTest(name=name):
                self.assertIn(f"export {name}={shlex.quote(str(value))}\n", block)
        # The recipe launcher's own settings are not the server's.
        for name in ("HEALTH_TIMEOUT", "LB_PORT"):
            self.assertIn(name, DECODE_CONFIG["runtime_env"])
            self.assertNotIn(f"export {name}=", block)

    def test_generated_blocks_parse_as_server_args(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        for page in self.PAGES:
            text = (ROOT / page).read_text()
            markers = list(render_recipe.MARKER.finditer(text))
            self.assertTrue(markers, page)
            for match in markers:
                attrs = render_recipe.parse_attrs(match.group("attrs"))
                with self.subTest(page=page, **attrs):
                    block = render_recipe.render(attrs["config"], attrs["profile"])
                    argv = []
                    for line in block.splitlines():
                        line = line.strip().removesuffix(" \\")
                        if line.startswith("--"):
                            argv.extend(line.split())
                    parser = argparse.ArgumentParser()
                    ServerArgs.add_cli_args(parser)
                    try:
                        parser.parse_args(argv)
                    except SystemExit as exit_code:
                        self.fail(
                            f"{page}: server rejects its own command ({exit_code})"
                        )


class TestMuseSparkPDPP8Recipe(unittest.TestCase):
    """Muse Spark PP8 standalone and 1P(PP8)+1D(TP8) DFlash recipes parse cleanly."""

    STANDALONE_RECIPE = "recipe/configs/muse_spark/server_pp8.py"
    PD_RECIPE = (
        "recipe/configs/muse_spark/pd_singlehost_pp8_prefix_cache_kv_offload_dflash.py"
    )

    def test_standalone_pp8_recipe_parses_as_server_args(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        plan = plan_launch(load_recipe(self.STANDALONE_RECIPE), inherited={})
        args = plan.config.server_args
        self.assertEqual((args["pp_size"], args["tp_size"], args["ep_size"]), (8, 1, 1))
        self.assertEqual(args["moe_runner_backend"], "auto")
        self.assertTrue(args["disable_overlap_schedule"])
        self.assertEqual(plan.env["SGLANG_PP_LAYER_PARTITION"], "7,8,8,8,8,8,8,7")
        argv = _server_argv(plan.command)
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parser.parse_args(argv)

    def test_pd_pp8_dflash_recipe_plans_prefill_router_and_decode(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        group_topology = {
            "SGLANG_LAUNCHER_HOSTNAMES": "prefill-0,decode-0",
            "SGLANG_LAUNCHER_RANK": "0",
            "SGLANG_HOST_IP": "10.0.0.1",
        }
        prefill_plan = plan_launch(
            load_recipe(self.PD_RECIPE), inherited=group_topology
        )
        p_args = prefill_plan.config.server_args
        self.assertEqual(p_args["disaggregation_mode"], "prefill")
        self.assertEqual(
            (p_args["pp_size"], p_args["tp_size"], p_args["ep_size"]), (8, 1, 1)
        )
        self.assertEqual(p_args["kv_cache_dtype"], "bfloat16")
        self.assertEqual(p_args["speculative_algorithm"], "DFLASH")
        self.assertEqual(
            p_args["speculative_draft_model_path"],
            "/weights/Muse-Spark-Open-DFlash2",
        )
        self.assertTrue(p_args["enable_hierarchical_cache"])
        self.assertEqual(p_args["hicache_ratio"], 3)
        self.assertEqual(p_args["swa_full_tokens_ratio"], 1.0)
        self.assertEqual(
            prefill_plan.env["SGLANG_PP_LAYER_PARTITION"], "7,8,8,8,8,8,8,7"
        )
        self.assertEqual(
            prefill_plan.env["SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER"], "1"
        )
        self.assertIsNotNone(prefill_plan.router)
        self.assertEqual(
            prefill_plan.health_urls,
            ("http://prefill-0:30000", "http://decode-0:30000"),
        )

        decode_plan = plan_launch(
            load_recipe(f"{self.PD_RECIPE}:DECODE_CONFIG"),
            inherited={"SGLANG_LAUNCHER_RANK": "0", "SGLANG_HOST_IP": "10.0.0.2"},
        )
        d_args = decode_plan.config.server_args
        self.assertEqual(d_args["disaggregation_mode"], "decode")
        self.assertEqual(
            (d_args.get("pp_size", 1), d_args["tp_size"], d_args["ep_size"]), (1, 8, 1)
        )
        self.assertEqual(d_args["kv_cache_dtype"], "bfloat16")
        self.assertEqual(
            d_args["disaggregation_decode_retraction_backup"], "cpu_tensor"
        )
        self.assertEqual(decode_plan.env["SGLANG_RAIDEN_PIPELINE_TRANSFER"], "1")
        self.assertIsNone(decode_plan.router)

        for label, plan in (("prefill", prefill_plan), ("decode", decode_plan)):
            with self.subTest(role=label):
                argv = _server_argv(plan.command)
                parser = argparse.ArgumentParser()
                ServerArgs.add_cli_args(parser)
                parser.parse_args(argv)


class TestQwen38MtpPDRecipe(unittest.TestCase):
    RECIPE = "recipe/configs/qwen3_8_27b/pd_singlehost_mtp.py"

    def test_decode_keeps_no_retraction_backup(self):
        """The decode engine must start: TpuSpecWorker refuses a cpu_tensor backup
        of the MTP draft's KV pool, which is also a TPU decode server's default."""
        plan = plan_launch(
            load_recipe(f"{self.RECIPE}:DECODE_CONFIG"),
            inherited={"SGLANG_LAUNCHER_RANK": "0", "SGLANG_HOST_IP": "10.0.0.2"},
        )
        argv = _server_argv(plan.command)
        flag = argv.index("--disaggregation-decode-retraction-backup")
        self.assertEqual(argv[flag + 1], "none")


class TestMuseSparkAgentXRecipe(unittest.TestCase):
    """Muse Spark Dec 2 AgentX TP8 configs parse cleanly through prepare_server_args
    and carry only canonical origin/main CLI flags and active env vars."""

    SWEPT_CONCS = (1, 4, 8, 16, 22, 32)
    DEAD_OR_DEPRECATED_ENVS = frozenset(
        {
            "SGLANG_PREFILL_DECODE_INTERVAL_SKIP_IDLE",
            "SGLANG_PREFILL_CHUNK_SHARE_MIN_TOKENS",
            "SGLANG_HICACHE_SWA_HOST_FRACTION",
            "SGLANG_PREFILL_DECODE_INTERVAL_ADAPTIVE",
            "SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST",
        }
    )

    def test_swept_agentx_configs_prepare_server_args_and_use_canonical_knobs(self):
        from sglang.srt.environ import Envs
        from sglang.srt.server_args import prepare_server_args
        from sglang_tpu.envs import TpuEnvs

        declared_sglang_envs = set(dir(Envs)) | set(TpuEnvs.names())
        expected_intervals = {1: 128, 4: 128, 8: 128, 16: 256, 22: 256, 32: 64}

        for conc in self.SWEPT_CONCS:
            recipe = f"recipe/configs/muse_spark/agentx_c{conc}.py"
            with self.subTest(conc=conc):
                cfg = load_recipe(recipe)
                cfg["server_args"]["model_path"] = "/tmp/dummy-muse-model"
                cfg["server_args"]["speculative_draft_model_path"] = (
                    "/tmp/dummy-muse-draft"
                )
                plan = plan_launch(cfg, inherited={})
                argv = _server_argv(plan.command)
                sa = prepare_server_args(argv)

                self.assertEqual(sa.prefill_chunk_share_min_tokens, 1024)
                self.assertEqual(sa.prefill_decode_interval, expected_intervals[conc])
                self.assertEqual(sa.kv_cache_dtype, "fp8_e4m3")
                self.assertEqual(sa.attention_backend, "pallas_tpu_rpa_batched")
                self.assertEqual(
                    sa.speculative_draft_attention_backend, "pallas_tpu_rpa_v3"
                )
                self.assertEqual(plan.env["SGLANG_HICACHE_QUIET_SYNC_EVERY"], "50")

                if conc >= 16:
                    self.assertEqual(sa.hicache_swa_fraction, 0.3)
                    self.assertTrue(sa.enable_session_radix_cache)
                    self.assertNotIn(
                        "SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST", cfg["runtime_env"]
                    )
                    self.assertNotIn(
                        "SGLANG_OPT_SWA_DEMOTE_FINAL_WINDOWS", cfg["runtime_env"]
                    )
                else:
                    self.assertIsNone(sa.hicache_swa_fraction)
                    self.assertFalse(sa.enable_session_radix_cache)

                if conc in (22, 32):
                    self.assertEqual(sa.prefill_decode_interval_min_bs, 6)
                    self.assertEqual(sa.prefill_decode_interval_below_min_bs, 8)
                else:
                    self.assertEqual(sa.prefill_decode_interval_min_bs, 0)
                    self.assertEqual(sa.prefill_decode_interval_below_min_bs, 0)

                env_keys = set(cfg["runtime_env"])
                self.assertEqual(env_keys & self.DEAD_OR_DEPRECATED_ENVS, set())
                base_launcher_envs = set(base._FP8_BASE_CONFIG["runtime_env"]) | {
                    "SGLANG_HICACHE_QUIET_SYNC_EVERY",
                }
                undeclared = {
                    k
                    for k in env_keys - base_launcher_envs
                    if k.startswith("SGLANG_") and k not in declared_sglang_envs
                }
                self.assertEqual(undeclared, set(), f"undeclared envs: {undeclared}")

    def test_eval_mode_strips_simulated_acceptance_and_ep_mode_parses(self):
        from benchmark.tpu.recipe.configs.muse_spark.agentx import config_for
        from sglang.srt.server_args import prepare_server_args

        eval_cfg = config_for(22, simulate_acceptance=False)
        for k in eval_cfg["runtime_env"]:
            self.assertFalse(k.startswith("SGLANG_SIMULATE_ACC_"), k)

        ep_cfg = config_for(22, moe_mode="ep")
        ep_cfg["server_args"]["model_path"] = "/tmp/dummy-muse-model"
        ep_cfg["server_args"]["speculative_draft_model_path"] = "/tmp/dummy-muse-draft"
        plan = plan_launch(ep_cfg, inherited={})
        argv = _server_argv(plan.command)
        sa = prepare_server_args(argv)
        self.assertEqual(sa.ep_size, 8)
        self.assertEqual(sa.speculative_num_draft_tokens, 8)


if __name__ == "__main__":
    unittest.main()
