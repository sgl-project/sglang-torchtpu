"""AgentX v3, concurrency 8, opt-in: the c8 default plus N2 (SGLANG_OPT_STREAM_BEFORE_RETIRE), flat on p90.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c8_n2.py

Trial T-522, run R-213: 17,816 tok/s/chip at p50 / p90 interactivity 896.4 / 665.5, p90 TTFT 0.70 s, p90 E2E 4.1 s,
3600 s AgentX window on a tpuq host, tree v14-n2 (base + the scheduler's stream-before-retire, 17d3ac9071). N2: a
decode step streams its outputs before it releases its finished requests (host only, same releases in the same
order). Against the c8 default (T-519, R-210): 17,907 at p90 672.7. Without the token cache, N2 (T-518, R-209) gave
17,876 at p90 687.9 against 18,052 at p90 676.6 (T-495, R-200).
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

N2_ENV: dict = {"SGLANG_OPT_STREAM_BEFORE_RETIRE": "1"}

SOURCE = {
    "trial": "T-522",
    "run": "R-213",
    "adoption": None,
    "tree": "v14-n2",
    "commit": "17d3ac90718b",
    "base_recipe": "deepseek_v41_flash_dspark_c8",
    "concurrency": 8,
}
# DSV41_TIER2 places the kit's compile cache (boot only). It did not reach T-522's kit: Perf Lab passes it from
# 2026-12-16 01:33 UTC.
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600, "DSV41_TIER2": "shm"}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **SEGMENT_TOKEN_CACHE_ENV, **N2_ENV}
SERVER_ARGS = server_args(_BASE, pdi=48)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
