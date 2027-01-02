"""Run the launch contract tests locally, without a server or an accelerator."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class RecipeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.env = {
            "PATH": temp.name + os.pathsep + os.defpath,
            "MODEL_PATH": "/model with spaces",
            "DRAFT_PATH": "/draft",
            "SGLANG_HOST_IP": "192.0.2.1",
            "PREFILL_URL": "http://192.0.2.1:30001",
            "DECODE_A_URL": "http://192.0.2.2:30002",
            "DECODE_B_URL": "http://192.0.2.3:30002",
        }
        for name in ("sglang", "python3"):
            command = Path(temp.name, name)
            command.write_text(
                "#!/bin/sh\n"
                f"exec {shlex.quote(sys.executable)} -c '"
                "import json, os, sys\n"
                'print(json.dumps([sys.argv[1:], dict(os.environ)]))\' "$@"\n'
            )
            command.chmod(0o700)

    def launch(self, *args, **env):
        return subprocess.run(
            ["bash", ROOT / "run.sh", *args],
            env={**self.env, **env},
            cwd="/",
            capture_output=True,
            text=True,
        )

    def command(self, *args):
        result = self.launch(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_production_and_replay(self):
        for role, group in (("prefill", "--pp-size"), ("decode", "--tp-size")):
            with self.subTest(role=role):
                args, env = self.command("serve", role)
                replay_args, replay = self.command("agentx", role)
                self.assertEqual(args, replay_args)
                for settings in (env, replay):
                    self.assertNotIn(
                        "xla_tpu_dvfs_p_state", settings["LIBTPU_INIT_ARGS"]
                    )
                self.assertEqual(args[0], "serve")
                self.assertEqual(args[args.index("--disaggregation-mode") + 1], role)
                self.assertEqual(
                    args[args.index("--model-path") + 1], self.env["MODEL_PATH"]
                )
                self.assertEqual(args[args.index(group) + 1], "8")
                self.assertEqual(
                    args[args.index("--speculative-num-draft-tokens") + 1], "8"
                )
                self.assertNotIn("--speculative-draft-kv-cache-dtype", args)
                self.assertEqual(env["SGLANG_TPU_DFLASH_FP8_DRAFT"], "0")
                self.assertEqual(env["SGLANG_TPU_DFLASH2_MEGAKERNEL"], "0")
                self.assertFalse(any(k.startswith("SGLANG_SIMULATE_") for k in env))
                self.assertEqual(replay["SGLANG_SIMULATE_ACC_LEN"], "4.05")
                self.assertEqual(replay["SGLANG_SIMULATE_ACC_METHOD"], "match-expected")
                self.assertEqual(replay["SGLANG_SIMULATE_ACC_TOKEN_MODE"], "fixed")
                self.assertEqual(
                    {k: v for k, v in env.items() if k.startswith("SGLANG_")},
                    {
                        k: v
                        for k, v in replay.items()
                        if k.startswith("SGLANG_")
                        and not k.startswith("SGLANG_SIMULATE_")
                    },
                )

    def test_gateway_container_example(self):
        args, env = self.command("serve", "router")
        readme = (ROOT / "README.md").read_text()
        block = readme.split("```bash\ndocker run ", 1)[1].split("```", 1)[0]
        cmd = shlex.split(block.replace("\\\n", ""))
        self.assertEqual(cmd[:3], ["--rm", "--network", "host"])
        index = cmd.index("$ROUTER_IMAGE")
        self.assertEqual(cmd[3:index:2], ["-e"] * ((index - 3) // 2))
        self.assertEqual(
            dict(v.split("=", 1) for v in cmd[4:index:2]),
            {
                k: v
                for k, v in env.items()
                if k.startswith("SGLANG_") and k not in self.env
            },
        )
        self.assertEqual(
            [self.env[v[1:]] if v.startswith("$") else v for v in cmd[index + 1 :]],
            args[2:],
        )

    def test_router(self):
        args, env = self.command("serve", "router")
        self.assertEqual(args[:2], ["-m", "sglang_router.launch_router"])
        self.assertEqual(args.count("--decode"), 2)
        self.assertEqual(args[args.index("--prefill") + 2], "8998")
        self.assertNotIn("--mini-lb-wait-for-prefill", args)
        self.assertEqual(env["SGLANG_MINI_LB_DECODE_LOAD_METRIC"], "decode_resident_kv")
        self.assertNotIn("SGLANG_SIMULATE_ACC_LEN", env)

    def test_tuned_requires_both_upstream_features(self):
        for mode in ("serve", "agentx"):
            for role in ("prefill", "decode"):
                with self.subTest(role=role, mode=mode):
                    base, _ = self.command(mode, role)
                    tuned, _ = self.command("--tuned", mode, role)
                    index = base.index("--schedule-policy") + 1
                    self.assertEqual(base[index], "fcfs")
                    base[index] = "lpf"
                    self.assertEqual(tuned, base)
        args, _ = self.command("--tuned", "serve", "router")
        self.assertIn("--mini-lb-wait-for-prefill", args)
        self.assertEqual(args[args.index("--queue-size") + 1], "100")
        self.assertEqual(args[args.index("--queue-timeout-secs") + 1], "1200")

    def test_reject_overrides(self):
        for name in (
            "SGLANG_TORCHTPU_SRC",
            "SGLANG_SIMULATE_ACC_LEN",
            "SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS",
            "SGLANG_TPU_DFLASH_FP8_DRAFT",
            "SGLANG_TPU_DFLASH2_MEGAKERNEL",
            "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
            "SGLANG_MINI_LB_DECODE_PREALLOC_BACKLOG",
        ):
            with self.subTest(name=name):
                result = self.launch("serve", "decode", **{name: "1"})
                self.assertEqual(result.returncode, 2)
                self.assertIn(name, result.stderr)
                self.assertFalse(result.stdout)

    def test_reject_invalid_routes(self):
        self.assertEqual(self.launch("agentx", "router").returncode, 2)
        for key, value in (
            ("DECODE_B_URL", self.env["DECODE_A_URL"]),
            ("PREFILL_URL", "http://192.0.2.1:30001/"),
            ("DECODE_B_URL", "http://192.0.2.3:30001"),
            ("SGLANG_MINI_LB_DECODE_MAX_WAITING", "1"),
        ):
            with self.subTest(key=key):
                result = self.launch("serve", "router", **{key: value})
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
