"""Kimi-K3.1 P/D greedy parity on a tiny dummy-weight model, one TPU host per engine.

The prefill pod first serves the prompts on one colocated engine
(kimi_k3_1/tiny.py), then starts the P/D roles (kimi_k3_1/pd_tiny.py) and the
router, and serves them again; the decode pod runs the decode role from the
start. Each prompt's P/D output must equal the colocated engine's token for
token. The decode's DSA indexer reads the index keys the prefill sent, its
sparse MLA reads the sent NoPE and RoPE pages, and its KDA layers resume from
the sent state. The weights are dummy, so the greedy tokens barely depend on
those contents: the job checks that the handoff registers, sends and reads
every pool at Kimi-K3.1's shapes.

The prompts: 300 tokens (under the DSA top-k of 2048), 3000 (over it), 10000
(three prefill chunks), then the 10000-token prompt again, after the prefill's
radix cache holds it.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import unittest
import urllib.request
from collections.abc import Mapping
from typing import Any, ClassVar

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.testing.evals.eval_support import wait_for_health
from sglang_tpu.testing.utils.pd_singlehost_base import (
    PDSingleHostTestCase,
    peer_hostname,
)

register_tpu_ci(
    # Two tiny-model starts on the prefill pod (colocated, then prefill) while
    # the decode pod starts once; a few minutes of requests.
    est_time=1800,
    suite="tpu-integration",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "pd"],
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 4))
BENCH = os.path.join(REPO, "benchmark", "tpu")
RENDER_JOBSET = os.path.join(REPO, ".github", "tpu-ci", "render_jobset.py")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmark.tpu.recipe.configs.kimi_k3_1 import tiny  # noqa: E402
from sglang_tpu.disaggregation import TPU_DISAGG_TRANSFER_BACKEND  # noqa: E402

COLOCATED_CONFIG_MODULE = "recipe/configs/kimi_k3_1/tiny.py"
PD_CONFIG_MODULE = "recipe/configs/kimi_k3_1/pd_tiny.py"

E = os.environ.get

PREFILL_ROLE = "prefill"
DECODE_ROLE = "decode"
SELF_HOST_ENV = "PD_SELF_HOST"
DECODE_HOST_ENV = "PD_DECODE_HOST"

# A v7x host has four physical chips and eight addressable TPU devices.
HOSTS_PER_ENGINE = 1
TP_SIZE = 8
EP_SIZE = 8

# The roles live in different pods, so their HTTP ports may match. The
# colocated engine serves on the prefill's port before the prefill starts.
PREFILL_PORT = int(E("PREFILL_PORT", "30000"))
DECODE_PORT = int(E("DECODE_PORT", "30000"))
LOCAL_HOST = "127.0.0.1"

WAIT_SECS = int(E("WAIT_SECS", "3600"))
HEALTH_TIMEOUT = float(E("HEALTH_TIMEOUT", "3600"))
PYTHON = E("PYTHON", "python3")

# Local dry-run name only; CI derives the run name from the file path. Peer
# discovery swaps the "-prefill-" and "-decode-" hostname segments, so the
# name cannot contain either role.
RUN_NAME = "pd-sh-kimi-k31-tiny"

COLOCATED_LOG = "/tmp/pd_kimi_k31_tiny_colocated.log"
PREFILL_LOG = "/tmp/pd_kimi_k31_tiny_prefill.log"
DECODE_LOG = "/tmp/pd_kimi_k31_tiny_decode.log"

# The launch plan names the backend "raiden"; a running server reports the
# name the alias resolves to.
DISAGG_TRANSFER_BACKEND = "raiden"
SERVED_TRANSFER_BACKEND = TPU_DISAGG_TRANSFER_BACKEND
ATTENTION_BACKEND = "pallas_tpu_mla_sparse"
KV_CACHE_DTYPE = "fp8_e4m3"
RETRACTION_BACKUP = "none"
MAX_NEW_TOKENS = 32
GENERATE_TIMEOUT = 600
# The colocated engine's JobSet endpoint variables describe the router.
COLOCATED_RUNTIME_ENVS = {"HOST": None, "PORT": None}


def _prompt(length: int, seed: int) -> list[int]:
    return [(i * 7919 + seed * 104729) % 50000 + 100 for i in range(length)]


PROMPTS = [_prompt(300, 1), _prompt(3000, 2), _prompt(10000, 3)]
PROMPTS.append(PROMPTS[-1])


def self_hostname(env: Mapping[str, str] | None = None) -> str:
    values = os.environ if env is None else env
    if values.get(SELF_HOST_ENV):
        return values[SELF_HOST_ENV]
    hostnames = [h for h in values.get("TPU_WORKER_HOSTNAMES", "").split(",") if h]
    return hostnames[0] if hostnames else socket.gethostname()


def model_dir() -> str:
    return E(tiny.MODEL_ENV) or tiny.DEFAULT_MODEL_PATH


def check_model(path: str) -> None:
    """Fail before any launch unless sglang reads the config as Kimi-K3.1's."""
    from sglang.srt.configs.model_config import is_kimi_k31
    from sglang.srt.hf_transformers.config import get_config

    config = get_config(path, trust_remote_code=True)
    # The decoder layers build their DSA indexers from the text config.
    if not (is_kimi_k31(config) and is_kimi_k31(config.text_config)):
        raise RuntimeError(f"{path} does not load as Kimi-K3.1")
    if list(config.text_config.dsa_layers) != tiny.MLA_LAYERS:
        raise RuntimeError(f"{path} has DSA layers {config.text_config.dsa_layers}")


def _get_json(url: str, timeout: int = 30) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def generate(base_url: str, input_ids: list[int]) -> list[int]:
    """One greedy request; its output token ids."""
    request = urllib.request.Request(
        f"{base_url}/generate",
        data=json.dumps(
            {
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "ignore_eos": True,
                },
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=GENERATE_TIMEOUT) as response:
        return list(json.loads(response.read().decode("utf-8"))["output_ids"])


def engine_configuration_failures(
    *, prefill_info: Mapping[str, Any], decode_info: Mapping[str, Any], model: str
) -> list[str]:
    failures = []

    def expect(role, info, key, value):
        if info.get(key) != value:
            failures.append(
                f"{role} reports {key}={info.get(key)!r}, expected {value!r}"
            )

    for role, info in ((PREFILL_ROLE, prefill_info), (DECODE_ROLE, decode_info)):
        expect(role, info, "disaggregation_mode", role)
        expect(role, info, "disaggregation_transfer_backend", SERVED_TRANSFER_BACKEND)
        expect(role, info, "model_path", model)
        expect(role, info, "load_format", "dummy")
        expect(role, info, "tp_size", TP_SIZE)
        expect(role, info, "ep_size", EP_SIZE)
        expect(role, info, "nnodes", HOSTS_PER_ENGINE)
        expect(role, info, "attention_backend", ATTENTION_BACKEND)
        expect(role, info, "kv_cache_dtype", KV_CACHE_DTYPE)
    expect(PREFILL_ROLE, prefill_info, "disable_radix_cache", False)
    expect(DECODE_ROLE, decode_info, "disable_radix_cache", True)
    expect(
        DECODE_ROLE,
        decode_info,
        "disaggregation_decode_retraction_backup",
        RETRACTION_BACKUP,
    )
    return failures


class TestKimiK31TinyPdParityIntegration(PDSingleHostTestCase):
    """Serve the prompts colocated, then through the P/D pair, and compare."""

    config_module = PD_CONFIG_MODULE
    repo_root = REPO
    cwd = BENCH
    log_path = PREFILL_LOG
    decode_log_path = DECODE_LOG
    self_hostname = staticmethod(self_hostname)
    decode_host_env = DECODE_HOST_ENV
    tag = "pd-singlehost-kimi-k31-tiny"
    health_timeout = 2 * WAIT_SECS + 300
    health_generate_timeout = HEALTH_TIMEOUT
    colocated_outputs: ClassVar[list[list[int]]] = []

    @classmethod
    def serve_colocated(cls) -> list[list[int]]:
        launcher = cls._start_launcher(
            COLOCATED_CONFIG_MODULE, COLOCATED_RUNTIME_ENVS, log_path=COLOCATED_LOG
        )
        try:
            url = f"http://{LOCAL_HOST}:{PREFILL_PORT}"
            wait_for_health(
                url, cls.health_timeout, process=launcher.process, tag=cls.tag
            )
            return [generate(url, prompt) for prompt in PROMPTS]
        finally:
            # The prefill engine takes this host's TPU next.
            launcher.shutdown()

    @classmethod
    def check_server_configuration(cls) -> None:
        failures = engine_configuration_failures(
            prefill_info=_get_json(f"http://{LOCAL_HOST}:{PREFILL_PORT}/server_info"),
            decode_info=_get_json(
                f"http://{cls.decode_hostname()}:{DECODE_PORT}/server_info"
            ),
            model=model_dir(),
        )
        if failures:
            raise RuntimeError("; ".join(failures))

    @classmethod
    def setUpClass(cls) -> None:
        # Each pod writes its own copy; the launcher reads the variable.
        os.environ[tiny.MODEL_ENV] = tiny.prepare_model(model_dir())
        check_model(model_dir())
        if os.environ.get("CI_PD_ROLE") == PREFILL_ROLE:
            cls.colocated_outputs = cls.serve_colocated()
        super().setUpClass()

    def test_pd_output_equals_colocated(self) -> None:
        if self.role == DECODE_ROLE:
            self.run_evaluations()
            return
        self.assertEqual(len(self.colocated_outputs), len(PROMPTS))
        for index, prompt in enumerate(PROMPTS):
            with self.subTest(prompt=index, tokens=len(prompt)):
                output = generate(self.base_url, prompt)
                self.assertEqual(len(output), MAX_NEW_TOKENS)
                self.assertEqual(output, self.colocated_outputs[index])


def render_jobset_yaml(
    image: str = "us-central1-docker.pkg.dev/sgl-project/tpu-ci/sglang:latest",
    lane: str = "nightly",
    weights_pvc: str = "model-weights",
    run_name: str = RUN_NAME,
) -> str:
    """Render one prefill host plus one decode host."""
    rel_path = os.path.relpath(__file__, REPO)
    cmd = [
        PYTHON,
        RENDER_JOBSET,
        "--pd-prefill-hosts",
        str(HOSTS_PER_ENGINE),
        "--pd-decode-hosts",
        str(HOSTS_PER_ENGINE),
        "--lane",
        lane,
        "--image",
        image,
        "--weights-pvc",
        weights_pvc,
        "--name",
        run_name,
        "--files",
        rel_path,
        "--exec",
        f"python3 {rel_path} integration",
    ]
    return subprocess.check_output(cmd, text=True)


class TestKimiK31TinyPdParityConfiguration(unittest.TestCase):
    """Launch-contract tests that do not initialize TPU hardware."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.plans = {}
        for name, config in (
            ("colocated", COLOCATED_CONFIG_MODULE),
            (PREFILL_ROLE, PD_CONFIG_MODULE + ":PREFILL_CONFIG"),
            (DECODE_ROLE, PD_CONFIG_MODULE + ":DECODE_CONFIG"),
        ):
            output = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "benchmark.tpu.launch_server",
                    "--config",
                    config,
                    "--runtime-envs",
                    json.dumps(
                        {"FORCE_SINGLE_HOST": "1", "SGLANG_HOST_IP": "127.0.0.1"}
                    ),
                    "--dry-run",
                ],
                cwd=REPO,
                text=True,
            )
            cls.plans[name] = json.loads(output)

    def test_each_engine_owns_one_full_host_without_ray(self) -> None:
        for plan in self.plans.values():
            args = plan["server_args"]
            self.assertEqual((args["tp_size"], args["ep_size"]), (TP_SIZE, EP_SIZE))
            self.assertEqual(args["nnodes"], 1)
            self.assertFalse(args.get("use_ray", False))

    def test_pd_engines_serve_the_colocated_settings(self) -> None:
        # Only the handoff differs from the reference the outputs are compared to.
        reference = self.plans["colocated"]["server_args"]
        role_keys = {"host", "port", "disable_radix_cache"}
        for role in (PREFILL_ROLE, DECODE_ROLE):
            args = self.plans[role]["server_args"]
            for key, value in reference.items():
                if key not in role_keys:
                    self.assertEqual(args.get(key), value, f"{role}: {key}")
            self.assertEqual(args["disaggregation_mode"], role)
            self.assertEqual(
                args["disaggregation_transfer_backend"], DISAGG_TRANSFER_BACKEND
            )
        self.assertFalse(reference["disable_radix_cache"])
        self.assertFalse(self.plans[PREFILL_ROLE]["server_args"]["disable_radix_cache"])
        decode = self.plans[DECODE_ROLE]["server_args"]
        self.assertTrue(decode["disable_radix_cache"])
        self.assertEqual(
            decode["disaggregation_decode_retraction_backup"], RETRACTION_BACKUP
        )

    def test_engines_serve_the_k31_native_path(self) -> None:
        for plan in self.plans.values():
            args = plan["server_args"]
            self.assertEqual(args["attention_backend"], ATTENTION_BACKEND)
            self.assertEqual(args["kv_cache_dtype"], KV_CACHE_DTYPE)
            self.assertEqual(args["load_format"], "dummy")
            self.assertEqual(args["sampling_backend"], "pytorch")
            self.assertEqual(args["model_path"], model_dir())

    def test_tiny_config_is_k31(self) -> None:
        from sglang.srt.configs.kimi_k3 import KimiK31Config
        from sglang.srt.configs.model_config import is_kimi_k31

        source = {
            "architectures": ["KimiK3ForConditionalGeneration"],
            "model_type": "kimi_k3",
            "text_config": {"hidden_size": 1024, "kv_lora_rank": 128},
        }
        config = tiny.k31_config(source)
        self.assertEqual(config["architectures"], ["KimiK31ForConditionalGeneration"])
        self.assertEqual(config["model_type"], "kimi_k31")
        text = config["text_config"]
        self.assertEqual(text["architectures"], ["KimiLinearForCausalLM"])
        self.assertEqual(text["hidden_size"], 1024)
        self.assertEqual(text["kv_lora_rank"], 512)
        self.assertEqual(text["dsa_config"]["dsa_layers"], tiny.MLA_LAYERS)
        self.assertEqual(
            text["linear_attn_config"]["full_attn_layers"], tiny.MLA_LAYERS
        )
        self.assertEqual(source["text_config"]["kv_lora_rank"], 128)
        # The decoder layers build their DSA indexers from the text config.
        self.assertTrue(is_kimi_k31(KimiK31Config(**config).text_config))

    def test_prompts_cover_selection_chunks_and_the_context(self) -> None:
        args = self.plans["colocated"]["server_args"]
        topk = tiny.TEXT_CONFIG["dsa_config"]["index_topk"]
        lengths = [len(prompt) for prompt in PROMPTS]
        self.assertLess(lengths[0], topk)
        self.assertGreater(lengths[1], topk)
        self.assertGreater(lengths[2], 2 * args["chunked_prefill_size"])
        self.assertEqual(PROMPTS[3], PROMPTS[2])
        self.assertLessEqual(max(lengths) + MAX_NEW_TOKENS, args["context_length"])

    def test_peer_hostname_resolution(self) -> None:
        prefill = f"tpu-ci-{RUN_NAME}-prefill-0-0"
        self.assertEqual(
            peer_hostname(prefill, from_role=PREFILL_ROLE, to_role=DECODE_ROLE),
            f"tpu-ci-{RUN_NAME}-decode-0-0",
        )
        self.assertEqual(
            self_hostname({SELF_HOST_ENV: "retained-prefill.example"}),
            "retained-prefill.example",
        )

    @unittest.skipUnless(
        os.path.exists(RENDER_JOBSET), "renderer is not shipped in the runtime image"
    )
    def test_dry_run_renders_one_host_per_role(self) -> None:
        yaml_content = render_jobset_yaml()
        self.assertIn("name: prefill", yaml_content)
        self.assertIn("name: decode", yaml_content)
        self.assertIn("completions: 1", yaml_content)
        self.assertNotIn("name: router", yaml_content)
        self.assertIn("CI_PD_ROLE", yaml_content)
        self.assertIn(
            "python3 test/registered/tpu/e2e/"
            "test_tpu_kimi_k3_1_tiny_pd_singlehost_parity.py integration",
            yaml_content,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One-host-per-engine tiny Kimi-K3.1 P/D greedy parity test"
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="unittest",
        choices=["unittest", "integration", "integration_dry_run"],
    )
    args, extra_args = parser.parse_known_args()

    if args.mode == "integration_dry_run":
        print(render_jobset_yaml())
        sys.exit(0)
    test_case = (
        TestKimiK31TinyPdParityIntegration
        if args.mode == "integration"
        else TestKimiK31TinyPdParityConfiguration
    )
    unittest.main(
        defaultTest=test_case.__name__,
        argv=[sys.argv[0], *extra_args],
        verbosity=2,
    )
