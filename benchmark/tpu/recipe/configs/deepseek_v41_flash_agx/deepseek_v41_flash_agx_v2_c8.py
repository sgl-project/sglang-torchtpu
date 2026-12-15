"""AgentX v2, concurrency 8: Layout 2 with the c4 r11x set, prefill_decode_interval 48.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c8.py

Trial T-414, run R-172: 17,554 tok/s/chip at p50 / p90 interactivity 895.6 / 659.2, 3600 s AgentX window on a tpuq
host, tree b4-mk2-cov-l2c16c32 (4206f88c44). The base deepseek_v41_flash_dspark_c8 (max_running 8, decode buckets
1 / 2 / 4 / 8) plus R11X_ENV; buckets above 4 requests run the megakernel's segments unfused (EXPECT_NONE_ENV).
Not adopted: no c8 adoption record yet (pdi 32, T-404 / R-166: 17,629 at p90 625.0).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    EXPECT_NONE_ENV,
    R11X_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c8 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-414",
    "run": "R-172",
    "adoption": None,
    "tree": "b4-mk2-cov-l2c16c32",
    "commit": "4206f88c4464",
    "base_recipe": "deepseek_v41_flash_dspark_c8",
    "concurrency": 8,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**R11X_ENV, **EXPECT_NONE_ENV}
SERVER_ARGS = {
    "prefill_decode_interval": 48,
    "decode_log_interval": 40,
    "enable_metrics": False,
}
CONFIG = build(_BASE, ENV, SERVER_ARGS)
