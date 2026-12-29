"""Regression checks for per-commit CPU shard sizing."""

import unittest

import compute_partitions as planner


class TestColdBuildBudget(unittest.TestCase):
    def test_cold_build_reserve_applies_only_to_fitted_cpu_suite(self):
        cpu = "base-a-test-cpu"
        gpu = "base-b-test-1-gpu"
        suites = {cpu: planner.HWBackend.CPU, gpu: planner.HWBackend.CUDA}
        tests = [
            planner._ci_register.CIRegistry(
                backend=backend, filename=f"{suite}-{i}.py", est_time=10, suite=suite
            )
            for suite, backend in suites.items()
            for i in range(1000)
        ]
        timeouts = dict.fromkeys(suites, 15)
        model = {"fit": dict.fromkeys(suites, {"coeff": 0.32, "bias": 117})}
        fitted = planner.compute_partitions(tests, ".", timeouts, model)
        # Each shard has 675s, of which the fit accounts for 117s of startup.
        # Split 3200s of work over 408s per CPU shard or 558s per GPU shard.
        self.assertEqual(fitted[cpu]["size"], 8)
        self.assertEqual(fitted[gpu]["size"], 6)

        # A short stage can spend at most its fit discount on the cold build.
        short = planner.compute_partitions(tests, ".", {cpu: 5}, model)
        self.assertEqual(short[cpu]["size"], 93)

        static = planner.compute_partitions(tests, ".", timeouts)
        self.assertEqual(static[cpu]["size"], 15)
