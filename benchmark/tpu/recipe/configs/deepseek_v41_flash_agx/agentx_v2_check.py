#!/usr/bin/env python3
"""Check that each AgentX v2 recipe renders to the config its source Perf Lab trial booted (CPU only, no server).

    python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/agentx_v2_check.py [--verbose]

Run from the repository root of this branch, with its git history (the trial trees are ancestors of the branch).

Expected side, as the Perf Lab DSv4.1 kit rendered the trial (pod-r30 / pod-t7 perflab_trial.sh + render_config.py):
the trial tree's deepseek_v41_flash_dspark_c<N> (`git archive <tree commit> benchmark/tpu/recipe`), then
model_path, enable_metrics false, decode_log_interval 40, the log / offline env and simulated acceptance, then the
trial's SGLANG_* env (--env) and SERVER_ARGS_PATCH (--set), then at c4 the kit's max_total_tokens pin.
Actual side: the v2 recipe's CONFIG at HEAD. Both are rendered in fresh interpreters with the same environment.

Left out of the comparison, because the kit takes them from the pod (agentx-v2.md says how to set them):
the Engram table dir, the admin key, the host-timing plugin's DSV41_P0_TIMING_DIR, and the pod's Rust TreeCore
extension path; a trial's SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION(_SHA256)="" equals unset (rust_tree_core.py
load_prebuilt_extension). The kit-side settings (CPU_PIN, DURATION, CONCS) are compared with the recipe's
KIT_SETTINGS and SOURCE. Exit 0 when every diff is empty.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
TRIALS_JSON = HERE / "agentx_v2_trials.json"
RECIPES = (
    "deepseek_v41_flash_agx_v2_c4",
    "deepseek_v41_flash_agx_v2_c4_r15n_m",
    "deepseek_v41_flash_agx_v2_c4_r11x",
    "deepseek_v41_flash_agx_v2_c8",
    "deepseek_v41_flash_agx_v2_c16",
    "deepseek_v41_flash_agx_v2_c16_pdi32",
    "deepseek_v41_flash_agx_v2_c16_pdi48",
    "deepseek_v41_flash_agx_v2_c32",
    "deepseek_v41_flash_agx_v2_c32_pdi12",
    "deepseek_v41_flash_agx_v2_c32_pdi24",
)
# render_config.py's patches on every boot (pod-r30 = pod-t7).
KIT_SERVER_ARGS = {"enable_metrics": False, "decode_log_interval": 40}
KIT_ENV = {
    "SGLANG_LOG_MS": "1",
    "SGLANG_LOG_FORWARD_ITERS": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
SIM_ENV = {
    "SGLANG_SIMULATE_ACC_LEN": "3.51",
    "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
}
KIT_C4_POOL_PIN = (
    10800128  # perflab_trial.sh DSV41_PIN_MAX_TOTAL_TOKENS default (pod-r30)
)
EMPTY_IS_UNSET = (
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256",
)
POD_ENV = ("SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR", "DSV41_P0_TIMING_DIR")
POD_SERVER_ARGS = ("admin_api_key",)
KIT_ONLY_KEYS = ("CONCS", "CPU_PIN", "DURATION", "TREE", "SERVER_ARGS_PATCH")
# Switches for logic the trial trees ran unconditionally and the merged tree keeps
# behind a flag (deepseek_v41_flash_layout2_wide_env.V2_LOGIC_ENV): every recipe
# must set each to "1"; the trial configs do not name them.
TREE_LOGIC_ENV = {
    "SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD": "1",
    "SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM": "1",
    "SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE": "1",
    "SGLANG_TPU_TWOSHOT_PER_PEER_READY": "1",
    "SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP": "1",
    "SGLANG_TPU_DSV41_TAIL_TABLES_ONE_REPLACE": "1",
}
MODEL = "/model"  # any path: both sides read the MODEL environment variable

_RENDER = """
import importlib, json, sys
sys.path.insert(0, sys.argv[1])
cfg = importlib.import_module(sys.argv[2]).CONFIG
print(json.dumps(cfg, sort_keys=True))
"""


def render_module(*, root: Path, module: str) -> dict:
    """A recipe module's CONFIG, imported from `root` in a fresh interpreter."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SGLANG_", "LD_PRELOAD"))
    }
    env["MODEL"] = MODEL
    out = subprocess.run(
        [sys.executable, "-I", "-c", _RENDER, str(root), f"{PACKAGE}.{module}"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def extract_recipes(*, commit: str, dest: Path) -> Path:
    """benchmark/tpu/recipe at `commit`, unpacked under `dest`."""
    root = dest / commit
    if root.exists():
        return root
    root.mkdir(parents=True)
    archive = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "archive",
            "--format=tar",
            commit,
            "benchmark/tpu/recipe",
        ],
        capture_output=True,
        check=True,
    ).stdout
    archive_path = dest / f"{commit}.tar"
    archive_path.write_bytes(archive)
    with tarfile.open(archive_path) as tar:
        tar.extractall(root, filter="data")
    return root


def trial_render(*, trial: dict, base: dict) -> dict:
    """The config the kit booted for `trial` from its tree's base recipe CONFIG `base`."""
    cfg = json.loads(json.dumps(base))
    sa, env = cfg["server_args"], cfg.setdefault("runtime_env", {})
    sa["model_path"] = MODEL
    sa.update(KIT_SERVER_ARGS)
    env.update(KIT_ENV)
    env.update(SIM_ENV)
    conf = trial["config"]
    for key in sorted(conf):
        if key.startswith("SGLANG_"):
            value = conf[key]
            env[key] = value if isinstance(value, str) else json.dumps(value)
    patch = conf.get("SERVER_ARGS_PATCH") or {}
    if isinstance(patch, str):
        patch = json.loads(patch) if patch.strip() else {}
    for key in sorted(patch):
        sa[key] = patch[key]
    every_boot_c4 = str(conf.get("RECIPE_C") or conf.get("CONCS")) == "4"
    if every_boot_c4 and "max_total_tokens" not in patch:
        sa["max_total_tokens"] = KIT_C4_POOL_PIN
    return {
        "server_args": sa,
        "runtime_env": env,
        "extra_args": cfg.get("extra_args", []),
    }


def normalize(cfg: dict) -> dict:
    sa = {k: v for k, v in cfg["server_args"].items() if k not in POD_SERVER_ARGS}
    env = {k: str(v) for k, v in cfg.get("runtime_env", {}).items() if k not in POD_ENV}
    for key in EMPTY_IS_UNSET:
        if env.get(key) == "":
            del env[key]
    return {
        "server_args": sa,
        "runtime_env": env,
        "extra_args": list(cfg.get("extra_args", [])),
    }


def tree_logic_diff(actual: dict) -> list[str]:
    """Check and remove TREE_LOGIC_ENV from the recipe's normalized render."""
    env = actual["runtime_env"]
    lines = [
        f"runtime_env.{key}: recipe {env.get(key, '<unset>')!r} != {value!r}"
        for key, value in TREE_LOGIC_ENV.items()
        if env.get(key) != value
    ]
    for key in TREE_LOGIC_ENV:
        env.pop(key, None)
    return lines


def diff(*, expected: dict, actual: dict) -> list[str]:
    lines = []
    for part in ("server_args", "runtime_env"):
        exp, act = expected[part], actual[part]
        for key in sorted(set(exp) | set(act)):
            if exp.get(key, "<unset>") != act.get(key, "<unset>"):
                lines.append(
                    f"{part}.{key}: trial {exp.get(key, '<unset>')!r} != recipe {act.get(key, '<unset>')!r}"
                )
    if expected["extra_args"] != actual["extra_args"]:
        lines.append(
            f"extra_args: trial {expected['extra_args']} != recipe {actual['extra_args']}"
        )
    return lines


def kit_diff(*, trial: dict, meta: dict) -> list[str]:
    """The recipe's SOURCE / KIT_SETTINGS against the trial's kit-side settings."""
    conf, source, kit = trial["config"], meta["SOURCE"], meta["KIT_SETTINGS"]
    lines = []
    extra = sorted(
        k for k in conf if not k.startswith("SGLANG_") and k not in KIT_ONLY_KEYS
    )
    if extra:
        lines.append(f"trial sets kit settings the recipe does not carry: {extra}")
    checks = [
        ("TREE", conf.get("TREE"), source["tree"]),
        (
            "tree commit",
            trial["tree_commit"][: len(source["commit"])],
            source["commit"],
        ),
        ("CONCS", str(conf.get("CONCS")), str(source["concurrency"])),
        (
            "base recipe",
            f"deepseek_v41_flash_dspark_c{conf.get('RECIPE_C') or conf.get('CONCS')}",
            source["base_recipe"],
        ),
        ("CPU_PIN", conf.get("CPU_PIN") or "off", kit.get("CPU_PIN", "off")),
        ("DURATION", int(conf.get("DURATION", 3600)), int(kit.get("DURATION", 3600))),
        ("run", trial["run"], source["run"]),
    ]
    for name, want, have in checks:
        if want != have:
            lines.append(f"{name}: trial {want!r} != recipe {have!r}")
    return lines


def recipe_meta(module: str) -> dict:
    sys.path.insert(0, str(ROOT))
    import importlib

    mod = importlib.import_module(f"{PACKAGE}.{module}")
    return {"SOURCE": mod.SOURCE, "KIT_SETTINGS": mod.KIT_SETTINGS}


def check(*, verbose: bool) -> int:
    trials = json.loads(TRIALS_JSON.read_text())["trials"]
    failed = 0
    with tempfile.TemporaryDirectory(prefix="agentx_v2_check_") as tmp:
        for module in RECIPES:
            meta = recipe_meta(module)
            trial_id = meta["SOURCE"]["trial"]
            trial = trials[trial_id]
            base_root = extract_recipes(commit=trial["tree_commit"], dest=Path(tmp))
            base = render_module(root=base_root, module=meta["SOURCE"]["base_recipe"])
            expected = normalize(trial_render(trial=trial, base=base))
            actual = normalize(render_module(root=ROOT, module=module))
            lines = (
                kit_diff(trial=trial, meta=meta)
                + tree_logic_diff(actual)
                + diff(expected=expected, actual=actual)
            )
            n_env, n_sa = len(actual["runtime_env"]), len(actual["server_args"])
            status = "EMPTY DIFF" if not lines else f"{len(lines)} DIFFERENCE(S)"
            print(
                f"{module:42s} <- {trial_id} ({trial['run']}, {trial['tree']} {trial['tree_commit'][:10]}):"
                f" {status} ({n_sa} server args, {n_env} env keys compared)"
            )
            for line in lines:
                print(f"    {line}")
            if verbose:
                print(json.dumps(actual, indent=2, sort_keys=True))
            failed += bool(lines)
    print(f"{len(RECIPES) - failed} of {len(RECIPES)} recipes match their trial")
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--verbose", action="store_true", help="print each recipe's rendered config"
    )
    args = ap.parse_args(argv)
    return check(verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
