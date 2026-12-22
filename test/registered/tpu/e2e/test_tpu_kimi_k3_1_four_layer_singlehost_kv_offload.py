"""Kimi-K3.1 prefix cache with the host KV tier on TPU, on its real weights cut to four layers.

Serves kimi_k3_1/four_layer_kv_offload.py (four_layer.py with HiCache over
Raiden) and runs the shared KV-offload probe: a cold read, an immediate re-send
served from the device cache, and a re-send after filler prompts evicted it,
which must reload the whole cached prefix, sparse-MLA pages, DSA index keys and
KDA state, from host and decode exactly as the device hit did. Decode tails
check the same for KV written during decode.
"""

import os
import sys
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.testing.utils.kv_offload_probe import kv_offload_runner
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

register_tpu_ci(
    est_time=1200,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "prefix-cache", "kv-offload"],
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmark.tpu.recipe.configs.kimi_k3_1 import four_layer_kv_offload  # noqa: E402

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
PROBE_TOKENS = 4096


class TestKimiK31FourLayerKvOffload(TPULauncherTestCase):
    config_module = "recipe/configs/kimi_k3_1/four_layer_kv_offload.py"
    base_url = BASE_URL

    def test_host_reload_decodes_as_the_device_hit(self):
        server_args = four_layer_kv_offload.CONFIG["server_args"]
        run = kv_offload_runner(
            test_name="kimi-k3.1-four-layer-kv-offload",
            device_pool_tokens=server_args["max_total_tokens"],
            page_size=128,
            probe_tokens=PROBE_TOKENS,
            hicache_ratio=server_args["hicache_ratio"],
            decode_tails=True,
        )
        result = run(BASE_URL)
        self.assertGreater(result["score"], 0)
        self.assertEqual(result["_failures"], [])


if __name__ == "__main__":
    unittest.main()
