"""AgentX v3, concurrency 16, opt-in: N2 (SGLANG_OPT_STREAM_BEFORE_RETIRE), measured flat.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c16_n2.py

Trial T-512, run R-207: 28,616 tok/s/chip at p50 / p90 interactivity 812.7 / 599.3, p90 TTFT 7.3 s, p90 E2E 9.9 s,
3600 s AgentX window on a dev host, tree v14-n2 (base + the scheduler's stream-before-retire, 17d3ac9071). The c16
default without the segment token cache, plus N2: a decode step streams its outputs before it releases its finished
requests (host only, same releases in the same order). Without N2 (T-497, R-198): 28,549 at p90 607.1.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    C16_SERVER_ARGS,
    EXPECT_NONE_ENV,
    V3_ENV,
    build,
    server_args,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16 import (
    CONFIG as _BASE,
)

N2_ENV: dict = {"SGLANG_OPT_STREAM_BEFORE_RETIRE": "1"}

SOURCE = {
    "trial": "T-512",
    "run": "R-207",
    "adoption": None,
    "tree": "v14-n2",
    "commit": "17d3ac90718b",
    "base_recipe": "deepseek_v41_flash_dspark_c16",
    "concurrency": 16,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **N2_ENV}
SERVER_ARGS = server_args(_BASE, pdi=64, **C16_SERVER_ARGS)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
