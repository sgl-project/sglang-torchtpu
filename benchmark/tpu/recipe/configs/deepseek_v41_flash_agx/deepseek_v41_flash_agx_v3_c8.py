"""AgentX v3, concurrency 8 (the c8 default): r15n-m + FP8 Engram + the segment token cache, pdi 48.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c8.py

Trial T-519, run R-210: 17,907 tok/s/chip at p50 / p90 interactivity 899.7 / 672.7, p90 TTFT 0.78 s, p90 E2E 4.1 s,
3600 s AgentX window on a tpuq host, tree base-4ab73fc910. T-495's settings (R-200: 18,052 at p90 676.6) plus
SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE: flat, kept for one setting across concurrencies (it is host-only and bitwise).
Buckets above 4 requests run the megakernel's segments unfused (EXPECT_NONE_ENV).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    EXPECT_NONE_ENV,
    SEGMENT_TOKEN_CACHE_ENV,
    V3_ENV,
    build,
    server_args,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c8 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-519",
    "run": "R-210",
    "adoption": None,
    "tree": "base-4ab73fc910",
    "commit": "4ab73fc91019",
    "base_recipe": "deepseek_v41_flash_dspark_c8",
    "concurrency": 8,
}
# DSV41_TIER2 places the kit's compile cache (boot only). It did not reach T-519's kit: Perf Lab passes it from
# 2026-12-16 01:33 UTC.
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600, "DSV41_TIER2": "shm"}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **SEGMENT_TOKEN_CACHE_ENV}
SERVER_ARGS = server_args(_BASE, pdi=48)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
