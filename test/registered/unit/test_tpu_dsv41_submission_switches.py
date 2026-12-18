"""DSV4.1 AgentX submission points: the switches each point sets, and the ones it keeps
off stay off when the parent environment exports them (CPU only)."""

import importlib
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark.tpu.launch_server import plan_launch  # noqa: E402

PACKAGE = "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx"
P = "SGLANG_TPU_DSV41_"
SWITCHES = (
    P + "VERIFY_TOP1_PRODUCTION",
    P + "OPROJ_TILE_384_UNLOCK",
    P + "OPROJ_T1_ROW_MASK_GUARD",
    P + "DROP_GENERIC_ROPE",
)
# point -> (recipe module, configs, switches set to "1")
POINTS = {
    "c4": (
        "agx_v3_c4",
        ("CONFIG", "PRODUCTION_CONFIG"),
        {"VERIFY_TOP1_PRODUCTION"},
    ),
    "c8": (
        "agx_v3_c8",
        ("CONFIG", "PRODUCTION_CONFIG"),
        {"VERIFY_TOP1_PRODUCTION"},
    ),
    "c16": (
        "agx_v3_c16",
        ("CONFIG", "PRODUCTION_CONFIG"),
        {"VERIFY_TOP1_PRODUCTION", "DROP_GENERIC_ROPE"},
    ),
    **{
        f"c{c}": (f"draft_matched_c{c}", ("CONFIG",), {"VERIFY_TOP1_PRODUCTION"})
        for c in (64, 128, 192, 256, 320, 352)
    },
}


def _config(module, attr):
    return getattr(
        importlib.import_module(f"{PACKAGE}.deepseek_v41_flash_{module}"), attr
    )


class TestSubmissionSwitches(unittest.TestCase):
    def test_each_point_launches_exactly_its_switches_under_an_exporting_parent(self):
        inherited = {key: "1" for key in SWITCHES}
        for point, (module, attrs, on) in POINTS.items():
            for attr in attrs:
                with self.subTest(point=point, config=attr):
                    env = plan_launch(_config(module, attr), inherited=inherited).env
                    launched = {k[len(P) :] for k in SWITCHES if env.get(k) == "1"}
                    self.assertEqual(launched, on)
                    for key in SWITCHES:
                        self.assertIn(env.get(key), (None, "1"), key)

    def test_c32_keeps_the_shared_matched_env(self):
        """draft_matched_c32 is not a submission point: no switch entry."""
        env = _config("draft_matched_c32", "CONFIG")["runtime_env"]
        for key in SWITCHES:
            self.assertNotIn(key, env)


if __name__ == "__main__":
    unittest.main()
