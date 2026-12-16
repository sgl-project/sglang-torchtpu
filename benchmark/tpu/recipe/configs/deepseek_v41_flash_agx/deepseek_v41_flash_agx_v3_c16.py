"""AgentX v3, concurrency 16 (the c16 default): FP8 Engram with both layers in HBM, pdi 64, the segment token cache.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c16.py

Trial T-520, run R-208: 28,877 tok/s/chip at p50 / p90 interactivity 804.5 / 607.9, p90 TTFT 6.7 s, p90 E2E 8.9 s,
3600 s AgentX window on a dev host, tree base-4ab73fc910. Without the token cache (T-497, R-198): 28,549 at p90 607.1.
The old-base MXFP4 best (T-444, R-185): 29,938 at p90 623.7, p90 TTFT 2.8 s. FP8 tables leave a 3.72M-token KV pool
(MXFP4: 8.60M), so prefix hits fall from 97.3% to 92.4% and TTFT grows (agentx-v3.md).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    C16_SERVER_ARGS,
    EXPECT_NONE_ENV,
    SEGMENT_TOKEN_CACHE_ENV,
    V3_ENV,
    build,
    server_args,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-520",
    "run": "R-208",
    "adoption": None,
    "tree": "base-4ab73fc910",
    "commit": "4ab73fc91019",
    "base_recipe": "deepseek_v41_flash_dspark_c16",
    "concurrency": 16,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **SEGMENT_TOKEN_CACHE_ENV}
SERVER_ARGS = server_args(_BASE, pdi=64, **C16_SERVER_ARGS)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
