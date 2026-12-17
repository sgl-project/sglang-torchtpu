"""Check stage-a TPU unit sharding balance, determinism, and workflow wiring."""

import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TPU_CI = ROOT / ".github" / "tpu-ci"
if str(TPU_CI) not in sys.path:
    sys.path.insert(0, str(TPU_CI))

import render_jobset  # noqa: E402
from ci_register_loader import ci_register as _ci_register  # noqa: E402


def _make_tests(specs, prefix="test/registered/tpu/unit/"):
    return [
        _ci_register.CIRegistry(
            backend=_ci_register.HWBackend.TPU,
            filename=f"{prefix}{name}",
            est_time=est,
            suite="stage-a-test-tpu-unit",
            chips=chips,
        )
        for name, est, chips in specs
    ]


def _predicted_wall(tests, chip_workers):
    serial = sum(t.est_time for t in tests if t.chips != 1)
    pinned = sum(t.est_time for t in tests if t.chips == 1)
    if chip_workers > 1:
        return serial + pinned / chip_workers
    return serial + pinned


class TestStageASharding(unittest.TestCase):
    def test_partition_completeness_disjointness_and_determinism(self):
        specs = [
            ("test_ser_a.py", 240, 4),
            ("test_ser_b.py", 120, 4),
            ("test_ser_c.py", 120, 0),
            ("test_ser_d.py", 90, 4),
            ("test_c1_a.py", 300, 1),
            ("test_c1_b.py", 180, 1),
            ("test_c1_c.py", 180, 1),
            ("test_c1_d.py", 90, 1),
            ("test_c1_e.py", 60, 1),
            ("test_c1_f.py", 30, 1),
        ]
        tests = _make_tests(specs)
        all_names = {t.filename for t in tests}

        for chip_workers in (0, 4):
            for size in (1, 2, 3, 4):
                with self.subTest(chip_workers=chip_workers, size=size):
                    shards = [
                        _ci_register.auto_partition(
                            tests, rank, size, chip_workers=chip_workers
                        )
                        for rank in range(size)
                    ]
                    seen = [t.filename for shard in shards for t in shard]
                    self.assertEqual(len(seen), len(tests))
                    self.assertEqual(set(seen), all_names)

                    # Input order (e.g. glob order) must not change shard membership.
                    reversed_shards = [
                        _ci_register.auto_partition(
                            list(reversed(tests)),
                            rank,
                            size,
                            chip_workers=chip_workers,
                        )
                        for rank in range(size)
                    ]
                    self.assertEqual(
                        [[t.filename for t in s] for s in shards],
                        [[t.filename for t in s] for s in reversed_shards],
                    )

                    # Runner relative paths and pod absolute paths must agree.
                    abs_prefix = "/sgl-workspace/sglang/test/registered/tpu/unit/"
                    abs_tests = _make_tests(specs, prefix=abs_prefix)
                    abs_shards = [
                        _ci_register.auto_partition(
                            abs_tests, rank, size, chip_workers=chip_workers
                        )
                        for rank in range(size)
                    ]
                    self.assertEqual(
                        [[os.path.basename(t.filename) for t in s] for s in shards],
                        [[os.path.basename(t.filename) for t in s] for s in abs_shards],
                    )

        # Out-of-range rank and single-shard degradation.
        self.assertEqual(_ci_register.auto_partition(tests, -1, 2, chip_workers=4), [])
        self.assertEqual(_ci_register.auto_partition(tests, 2, 2, chip_workers=4), [])
        self.assertEqual(
            {
                t.filename
                for t in _ci_register.auto_partition(tests, 0, 1, chip_workers=4)
            },
            all_names,
        )

    def test_chip_parallel_wall_time_balance_beats_naive_lpt(self):
        # One heavy serial test plus parallel chips=1 tests: naive raw-est_time
        # LPT cannot see that chips=1 runs 4x faster per wall-second.
        specs = [
            ("test_ser_heavy.py", 300, 4),
            ("test_ser_med_a.py", 120, 4),
            ("test_ser_med_b.py", 120, 0),
            ("test_ser_small_a.py", 90, 4),
            ("test_ser_small_b.py", 90, 4),
            *[(f"test_c1_{i:02d}.py", 160, 1) for i in range(12)],
            *[(f"test_c1_small_{i:02d}.py", 40, 1) for i in range(8)],
        ]
        tests = _make_tests(specs)

        balanced = [
            _ci_register.auto_partition(tests, r, 2, chip_workers=4) for r in range(2)
        ]
        walls = [_predicted_wall(shard, chip_workers=4) for shard in balanced]
        self.assertLessEqual(abs(walls[0] - walls[1]), 15.0)

        # Single unsplittable serial test: chips=1 work shifts to the lighter shard.
        skewed_specs = [
            ("test_ser_only.py", 400, 4),
            *[(f"test_c1_{i:02d}.py", 200, 1) for i in range(12)],
        ]
        skewed = _make_tests(skewed_specs)
        skewed_shards = [
            _ci_register.auto_partition(skewed, r, 2, chip_workers=4) for r in range(2)
        ]
        skewed_walls = [_predicted_wall(s, chip_workers=4) for s in skewed_shards]
        self.assertEqual(skewed_walls[0], skewed_walls[1])

    def test_chip_workers_zero_preserves_raw_est_time_lpt(self):
        specs = [
            ("test_ser.py", 400, 4),
            ("test_c1_a.py", 200, 1),
            ("test_c1_b.py", 200, 1),
        ]
        tests = _make_tests(specs)
        s0 = _ci_register.auto_partition(tests, 0, 2, chip_workers=0)
        s1 = _ci_register.auto_partition(tests, 1, 2, chip_workers=0)
        self.assertEqual(sum(t.est_time for t in s0), 400)
        self.assertEqual(sum(t.est_time for t in s1), 400)

    def test_live_est_overrides_in_source_est_time_with_chip_workers(self):
        tests = _make_tests(
            [
                ("test_ser_a.py", 10, 4),
                ("test_ser_b.py", 10, 4),
                ("test_c1_a.py", 10, 1),
                ("test_c1_b.py", 10, 1),
            ]
        )
        live_est = {
            tests[0].filename: 500.0,
            tests[1].filename: 100.0,
            tests[2].filename: 800.0,
            tests[3].filename: 800.0,
        }
        shards = [
            _ci_register.auto_partition(tests, r, 2, live_est=live_est, chip_workers=4)
            for r in range(2)
        ]
        # Shard 0 takes the 500s serial test; Shard 1 takes 100s serial + both
        # 800s chips=1 tests (200s wall each) -> 500s vs 500s wall time.
        self.assertEqual([t.filename for t in shards[0]], [tests[0].filename])
        self.assertEqual(
            {t.filename for t in shards[1]},
            {tests[1].filename, tests[2].filename, tests[3].filename},
        )

    def test_render_jobset_partition_flags_and_balanced_wait_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tests_dir = Path(tmp)
            entries = [
                ("test_ser_heavy.py", 400, 4),
                ("test_c1_a.py", 200, 1),
                ("test_c1_b.py", 200, 1),
                ("test_c1_c.py", 200, 1),
                ("test_c1_d.py", 200, 1),
                ("test_c1_e.py", 200, 1),
                ("test_c1_f.py", 200, 1),
                ("test_c1_g.py", 200, 1),
                ("test_c1_h.py", 200, 1),
            ]
            for name, est, chips in entries:
                (tests_dir / name).write_text(
                    f'register_tpu_ci(est_time={est}, suite="stage-a-test-tpu-unit", chips={chips})\n'
                )

            wait_s = [
                render_jobset.suite_wait_seconds(
                    "stage-a-test-tpu-unit",
                    str(tests_dir),
                    partition_id=r,
                    partition_size=2,
                    chip_workers=4,
                )
                for r in range(2)
            ]
            # Balanced shards should get comparable runtime budgets, not one huge
            # shard and one tiny shard.
            self.assertLessEqual(abs(wait_s[0] - wait_s[1]), 300)

            generate_names = []
            for rank in range(2):
                result = subprocess.run(
                    [
                        sys.executable,
                        ".github/tpu-ci/render_jobset.py",
                        "--image",
                        "test:img",
                        "--suite",
                        "stage-a-test-tpu-unit",
                        "--tests-dir",
                        str(tests_dir),
                        "--tpu-chip-workers",
                        "4",
                        "--partition-id",
                        str(rank),
                        "--partition-size",
                        "2",
                        "--execution-budget-minutes",
                        "30",
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                job = yaml.safe_load(result.stdout)
                generate_names.append(job["metadata"]["generateName"])
                script = job["spec"]["replicatedJobs"][0]["template"]["spec"][
                    "template"
                ]["spec"]["containers"][0]["args"][0]
                cmd = shlex.split(
                    next(
                        line.strip()
                        for line in script.splitlines()
                        if "exec python3 test/run_suite.py" in line
                    )
                )
                self.assertIn("--auto-partition-id", cmd)
                self.assertEqual(cmd[cmd.index("--auto-partition-id") + 1], str(rank))
                self.assertIn("--auto-partition-size", cmd)
                self.assertEqual(cmd[cmd.index("--auto-partition-size") + 1], "2")
                self.assertIn("--tpu-chip-workers", cmd)
                self.assertEqual(cmd[cmd.index("--tpu-chip-workers") + 1], "4")
                self.assertIn("--execution-budget-minutes", cmd)
                self.assertEqual(cmd[cmd.index("--execution-budget-minutes") + 1], "30")
            self.assertEqual(len(set(generate_names)), 2)

    def test_pr_test_tpu_workflow_sharding_and_budget_contract(self):
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows/pr-test-tpu.yml").read_text()
        )
        jobs = workflow["jobs"]
        unit = jobs["unit"]
        strategy = unit["strategy"]
        self.assertIs(strategy["fail-fast"], False)

        includes = strategy["matrix"]["include"]
        self.assertEqual([row["partition_id"] for row in includes], [0, 1])
        self.assertEqual(len({row["run_suffix"] for row in includes}), 2)
        self.assertEqual(len({row["label"] for row in includes}), 2)

        unit_with = unit["with"]
        self.assertEqual(unit_with["suite"], "stage-a-test-tpu-unit")
        self.assertEqual(unit_with["partition_size"], 2)
        self.assertEqual(unit_with["partition_id"], "${{ matrix.partition_id }}")
        # Distinct run_name prevents _tpu-test.yml concurrency collision.
        self.assertIn("matrix.run_suffix", unit_with["run_name"])
        # Hard constraints: 4 chip workers (never 8) and no persistent_tier3 on stage-a.
        self.assertEqual(unit_with["tpu_chip_workers"], 4)
        self.assertFalse(unit_with.get("persistent_tier3", False))

        # Per-shard budget must be tightened to 30m and isolated from the legacy
        # unsharded TPU_PR_GATE_BUDGET_MINUTES=45 repo variable.
        budget_expr = str(unit_with["execution_budget_minutes"])
        self.assertIn("TPU_PR_GATE_UNIT_SHARD_BUDGET_MINUTES", budget_expr)
        self.assertNotIn("TPU_PR_GATE_BUDGET_MINUTES", budget_expr)
        self.assertIn("'30'", budget_expr)

        # Required check aggregator stays intact and still gates on unit.
        self.assertIn("pr-test-tpu-finish", jobs)
        self.assertIn("unit", jobs["pr-test-tpu-finish"]["needs"])


if __name__ == "__main__":
    unittest.main()
