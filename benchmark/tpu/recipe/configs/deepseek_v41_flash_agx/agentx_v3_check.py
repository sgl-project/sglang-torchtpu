#!/usr/bin/env python3
"""Check that each AgentX v3 recipe renders to the config its source Perf Lab trial booted (CPU only, no server).

    python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/agentx_v3_check.py [--verbose]

Run from the repository root of this branch, with its git history.

The v2 check (agentx_v2_check.py) with the v3 trials: the v3 trials ran kit pod-r33 / pod-t10, whose render is
pod-r30's (render_config.py unchanged; the c4 pool pin and the kit's patches as before). Four differences:
- The trial's base recipe comes from the git tree of benchmark/tpu/recipe recorded per trial in
  agentx_v3_trials.json (`recipe_tree`), not from the trial's tree commit: the v14-n2 and v14-split trees are on this
  branch as cherry-picks, so their commits need not be in a clone. Where a tree commit is in the clone, the check
  confirms that its recipe tree is the recorded one.
- SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR is compared: the FP8 trials set it to "" over the pod's MXFP4 table dir.
- Every kit-side key a trial sets (CPU_PIN, DURATION, DSV41_TIER2) must equal the recipe's KIT_SETTINGS.
- The tree-logic switches (V2_LOGIC_ENV) are compared like any env key: the v3 trials set them as trial keys.
Exit 0 when every diff is empty.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agentx_v2_check as v2  # noqa: E402

ROOT = v2.ROOT
PACKAGE = v2.PACKAGE
TRIALS_JSON = HERE / "agentx_v3_trials.json"
RECIPES = (
    "deepseek_v41_flash_agx_v3_c4",
    "deepseek_v41_flash_agx_v3_c8",
    "deepseek_v41_flash_agx_v3_c16",
    "deepseek_v41_flash_agx_v3_c16_split",
    "deepseek_v41_flash_agx_v3_c4_n2",
    "deepseek_v41_flash_agx_v3_c8_n2",
    "deepseek_v41_flash_agx_v3_c16_n2",
)
POD_ENV = ("DSV41_P0_TIMING_DIR",)
# Trial keys that are neither server env (SGLANG_*) nor kit settings.
TRIAL_KEYS = ("CONCS", "TREE", "SERVER_ARGS_PATCH")


def extract_recipe_tree(*, tree: str, dest: Path) -> Path:
    """The git tree `tree` (a benchmark/tpu/recipe), unpacked as benchmark/tpu/recipe under `dest`."""
    root = dest / tree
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
            "--prefix=benchmark/tpu/recipe/",
            tree,
        ],
        capture_output=True,
        check=True,
    ).stdout
    archive_path = dest / f"{tree}.tar"
    archive_path.write_bytes(archive)
    with tarfile.open(archive_path) as tar:
        tar.extractall(root, filter="data")
    return root


def recipe_tree_diff(trial: dict) -> list[str]:
    """Where the trial's tree commit is in this clone, its benchmark/tpu/recipe against the recorded tree."""
    out = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "rev-parse",
            "--verify",
            "-q",
            f"{trial['tree_commit']}:benchmark/tpu/recipe",
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or out.stdout.strip() == trial["recipe_tree"]:
        return []
    return [
        f"recipe tree of {trial['tree_commit'][:10]}: {out.stdout.strip()} != recorded {trial['recipe_tree']}"
    ]


def normalize(cfg: dict) -> dict:
    sa = {k: v for k, v in cfg["server_args"].items() if k not in v2.POD_SERVER_ARGS}
    env = {k: str(v) for k, v in cfg.get("runtime_env", {}).items() if k not in POD_ENV}
    for key in v2.EMPTY_IS_UNSET:
        if env.get(key) == "":
            del env[key]
    return {
        "server_args": sa,
        "runtime_env": env,
        "extra_args": list(cfg.get("extra_args", [])),
    }


def kit_diff(*, trial: dict, meta: dict) -> list[str]:
    """The recipe's SOURCE / KIT_SETTINGS against the trial's kit-side settings."""
    conf, source, kit = trial["config"], meta["SOURCE"], meta["KIT_SETTINGS"]
    trial_kit = {
        k: v
        for k, v in conf.items()
        if not k.startswith("SGLANG_") and k not in TRIAL_KEYS
    }
    lines = [
        f"kit setting {key}: trial {trial_kit.get(key, '<unset>')!r} != recipe {kit.get(key, '<unset>')!r}"
        for key in sorted(set(trial_kit) | set(kit))
        if trial_kit.get(key, "<unset>") != kit.get(key, "<unset>")
    ]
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
        ("run", trial["run"], source["run"]),
    ]
    for name, want, have in checks:
        if want != have:
            lines.append(f"{name}: trial {want!r} != recipe {have!r}")
    return lines


def check(*, verbose: bool) -> int:
    trials = json.loads(TRIALS_JSON.read_text())["trials"]
    failed = 0
    with tempfile.TemporaryDirectory(prefix="agentx_v3_check_") as tmp:
        for module in RECIPES:
            meta = v2.recipe_meta(module)
            trial_id = meta["SOURCE"]["trial"]
            trial = trials[trial_id]
            base_root = extract_recipe_tree(tree=trial["recipe_tree"], dest=Path(tmp))
            base = v2.render_module(
                root=base_root, module=meta["SOURCE"]["base_recipe"]
            )
            expected = normalize(v2.trial_render(trial=trial, base=base))
            actual = normalize(v2.render_module(root=ROOT, module=module))
            lines = (
                recipe_tree_diff(trial)
                + kit_diff(trial=trial, meta=meta)
                + v2.diff(expected=expected, actual=actual)
            )
            n_env, n_sa = len(actual["runtime_env"]), len(actual["server_args"])
            status = "EMPTY DIFF" if not lines else f"{len(lines)} DIFFERENCE(S)"
            print(
                f"{module:38s} <- {trial_id} ({trial['run']}, {trial['tree']} {trial['tree_commit'][:10]}):"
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
