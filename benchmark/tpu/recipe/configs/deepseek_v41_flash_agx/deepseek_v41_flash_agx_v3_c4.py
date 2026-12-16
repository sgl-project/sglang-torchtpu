"""AgentX v3, concurrency 4 (the c4 default): r15n-m + FP8 Engram + the segment token cache.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c4.py

Trial T-501, run R-206: 11,403 tok/s/chip at p50 / p90 interactivity 1018.5 / 837.8, p90 TTFT 0.35 s, p90 E2E 3.9 s,
3600 s AgentX window on a tpuq host, tree base-4ab73fc910. The v2 c4 settings (r15n-m) with both Engram tables in HBM
at FP8 and SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE. Same host type and base: without the token cache (T-491, R-201)
10,709 at p90 835.7; with MXFP4 Engram (T-490, R-202) 11,007 at p90 827.7. FP8 accuracy gate (T-502, R-203, GSM8K-1319
x3, real acceptance): 1278 / 1273 / 1275, real AL 4.27.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    SEGMENT_TOKEN_CACHE_ENV,
    V3_ENV,
    build,
    server_args,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-501",
    "run": "R-206",
    "adoption": None,
    "tree": "base-4ab73fc910",
    "commit": "4ab73fc91019",
    "base_recipe": "deepseek_v41_flash_dspark_c4",
    "concurrency": 4,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**V3_ENV, **SEGMENT_TOKEN_CACHE_ENV}
SERVER_ARGS = server_args(_BASE, pdi=32)
CONFIG = build(_BASE, ENV, SERVER_ARGS, c4=True)
