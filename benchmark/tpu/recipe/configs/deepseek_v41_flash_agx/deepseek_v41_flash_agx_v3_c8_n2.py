"""AgentX v3, concurrency 8, opt-in: N2 (SGLANG_OPT_STREAM_BEFORE_RETIRE), measured flat.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c8_n2.py

Trial T-518, run R-209: 17,876 tok/s/chip at p50 / p90 interactivity 920.2 / 687.9, p90 TTFT 0.81 s, p90 E2E 4.2 s,
3600 s AgentX window on a tpuq host, tree v14-n2 (base + the scheduler's stream-before-retire, 17d3ac9071). The c8
default without the segment token cache, plus N2: a decode step streams its outputs before it releases its finished
requests (host only, same releases in the same order). Without N2 (T-495, R-200): 18,052 at p90 676.6. N2 with the
token cache: T-522, running.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    EXPECT_NONE_ENV,
    V3_ENV,
    build,
    server_args,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c8 import (
    CONFIG as _BASE,
)

N2_ENV: dict = {"SGLANG_OPT_STREAM_BEFORE_RETIRE": "1"}

SOURCE = {
    "trial": "T-518",
    "run": "R-209",
    "adoption": None,
    "tree": "v14-n2",
    "commit": "17d3ac90718b",
    "base_recipe": "deepseek_v41_flash_dspark_c8",
    "concurrency": 8,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **N2_ENV}
SERVER_ARGS = server_args(_BASE, pdi=48)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
