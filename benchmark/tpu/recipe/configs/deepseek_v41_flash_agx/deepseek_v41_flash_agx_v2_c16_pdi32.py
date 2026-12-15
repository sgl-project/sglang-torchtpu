"""AgentX v2, concurrency 16, prefill_decode_interval 32: Perf Lab AD-15 (adopted at c16).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c16_pdi32.py

Trial T-410, run R-168: 30,039 tok/s/chip at p50 / p90 interactivity 780.8 / 524.0, p90 TTFT 1.73 s, 3600 s AgentX
window on a dev host, tree b4-mk2-cov-l2c16c32 (4206f88c44). The base deepseek_v41_flash_dspark_c16 (layout 2 + the
wide env) plus R11X_ENV, max_running 16 and decode buckets 1 / 2 / 4 / 8 / 16 (with the base recipe's 6 bucket, T-408
died on host memory). Adopted 2026-12-15 (AD-15). pdi 48 (deepseek_v41_flash_agx_v2_c16_pdi48) trades TTFT for p90
interactivity.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    EXPECT_NONE_ENV,
    R11X_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-410",
    "run": "R-168",
    "adoption": "AD-15",
    "tree": "b4-mk2-cov-l2c16c32",
    "commit": "4206f88c4464",
    "base_recipe": "deepseek_v41_flash_dspark_c16",
    "concurrency": 16,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**R11X_ENV, **EXPECT_NONE_ENV}
SERVER_ARGS = {
    "decode_log_interval": 40,
    "enable_metrics": False,
    "prefill_decode_interval": 32,
    "max_running_requests": 16,
    "tpu_compile_bs": [1, 2, 4, 8, 16],
    "torch_compile_max_bs": 16,
}
CONFIG = build(_BASE, ENV, SERVER_ARGS)
