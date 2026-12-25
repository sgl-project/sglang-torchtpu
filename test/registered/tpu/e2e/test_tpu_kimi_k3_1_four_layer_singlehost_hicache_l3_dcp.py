"""Kimi-K3.1 HiCache L3 file storage across a restart, with decode context parallelism on TPU.

The restart checks of test_tpu_kimi_k3_1_four_layer_singlehost_hicache_l3.py on
the L3 tiers with DCP over the host's eight ranks: each rank backs its stripe of
every 1024-token page and its own KDA state up to the files, and after a restart
reads them back from the files alone. TestKimiK31FourLayerHiCacheL3Dcp serves the
L3 recipe with DCP (kimi_k3_1/four_layer_hicache_l3_dcp.py),
TestKimiK31FourLayerLongDcpHiCacheL3 the 1M-context DCP recipe with the L3 tiers
(kimi_k3_1/four_layer_long_dcp_hicache_l3.py).
"""

import unittest

import test_tpu_kimi_k3_1_four_layer_singlehost_hicache_l3 as hicache_l3

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=3600,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "prefix-cache", "kv-offload", "l3-file", "dcp"],
)


class TestKimiK31FourLayerHiCacheL3Dcp(hicache_l3.TestKimiK31FourLayerHiCacheL3):
    config_module = "recipe/configs/kimi_k3_1/four_layer_hicache_l3_dcp.py"


class TestKimiK31FourLayerLongDcpHiCacheL3(hicache_l3.TestKimiK31FourLayerHiCacheL3):
    config_module = "recipe/configs/kimi_k3_1/four_layer_long_dcp_hicache_l3.py"


if __name__ == "__main__":
    unittest.main()
