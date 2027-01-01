# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the GLM-5.3-Flash P/D serving recipe across all
InferenceX TPU v7x concurrency points."""

import os
import unittest
from unittest.mock import patch

from benchmark.tpu.recipe.configs.glm_5_3_flash.experimental import agentx_1m_pd
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGlm53FlashPdRecipe(CustomTestCase):
    def test_all_points_build_with_even_dense_buckets(self):
        required_points = (
            "1pp8-3tp8-c24",
            "1pp8-3tp8-c36",
            "1pp8-3tp8-c48",
            "1pp8-3tp8-c120",
            "1pp8-2tp8-c128",
            "2pp8-5tp8-c180",
            "2pp8-3tp8-c210",
        )
        for point in required_points:
            self.assertIn(point, agentx_1m_pd.POINTS)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TPU_RAIDEN_DATA_NICS", None)
            os.environ.pop("AGENTX_TPU_DVFS_P_STATE", None)
            for point in agentx_1m_pd.POINTS:
                cfg = agentx_1m_pd.get_config(point)
                decode_sa = cfg["decode"]["server_args"]
                buckets = decode_sa["tpu_compile_bs"]
                self.assertEqual(buckets, sorted(set(buckets)))
                self.assertTrue(all(b == 1 or b % 2 == 0 for b in buckets))
                self.assertEqual(decode_sa["sampling_backend"], "tpu")
                self.assertTrue(decode_sa["disaggregation_decode_enable_radix_cache"])
                self.assertEqual(
                    cfg["decode"]["runtime_env"]["SGLANG_DECODE_STATE_FREE_RADIX"], "1"
                )
                self.assertNotIn("TPU_RAIDEN_DATA_NICS", cfg["decode"]["runtime_env"])
                self.assertNotIn(
                    "--xla_tpu_dvfs_p_state",
                    cfg["decode"]["runtime_env"]["LIBTPU_INIT_ARGS"],
                )
                self.assertIn(
                    "--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true",
                    cfg["decode"]["runtime_env"]["LIBTPU_INIT_ARGS"],
                )

    def test_env_guards_for_raiden_nics_and_dvfs(self):
        with patch.dict(
            os.environ,
            {
                "TPU_RAIDEN_DATA_NICS": "eth0:0,eth1:1",
                "AGENTX_TPU_DVFS_P_STATE": "7",
            },
            clear=False,
        ):
            cfg = agentx_1m_pd.get_config("1pp8-3tp8-c120")
            self.assertEqual(
                cfg["prefill"]["runtime_env"]["TPU_RAIDEN_DATA_NICS"], "eth0:0,eth1:1"
            )
            self.assertEqual(
                cfg["decode"]["runtime_env"]["TPU_RAIDEN_DATA_NICS"], "eth0:0,eth1:1"
            )
            self.assertIn(
                "--xla_tpu_dvfs_p_state=7",
                cfg["decode"]["runtime_env"]["LIBTPU_INIT_ARGS"],
            )

    def test_set_libtpu_flags_replaces_in_place_and_is_idempotent(self):
        base = "--flag_a=false --flag_b=1 --flag_a=false"
        once = agentx_1m_pd._set_libtpu_flags(
            base, {"--flag_a": "true", "--flag_c": "7"}
        )
        self.assertEqual(once, "--flag_a=true --flag_b=1 --flag_c=7")
        twice = agentx_1m_pd._set_libtpu_flags(
            once, {"--flag_a": "true", "--flag_c": "7"}
        )
        self.assertEqual(twice, once)


if __name__ == "__main__":
    unittest.main()
