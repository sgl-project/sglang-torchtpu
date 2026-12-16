"""AgentX v3, concurrency 4, opt-in: the c4 default plus N2 (SGLANG_OPT_STREAM_BEFORE_RETIRE), flat on p90.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c4_n2.py

Trial T-521, run R-211: 11,764 tok/s/chip at p50 / p90 interactivity 1008.2 / 837.7, p90 TTFT 0.40 s, p90 E2E 4.2 s,
3600 s AgentX window on a tpuq host, tree v14-n2 (base + the scheduler's stream-before-retire, 17d3ac9071). N2: a
decode step streams its outputs before it releases its finished requests (host only, same releases in the same
order). Against the c4 default (T-501, R-206): 11,403 at p90 837.8. Without the token cache, N2 (T-500, R-204) gave
11,084 at p90 837.5 against 10,709 at p90 835.7 (T-491, R-201).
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

N2_ENV: dict = {"SGLANG_OPT_STREAM_BEFORE_RETIRE": "1"}

SOURCE = {
    "trial": "T-521",
    "run": "R-211",
    "adoption": None,
    "tree": "v14-n2",
    "commit": "17d3ac90718b",
    "base_recipe": "deepseek_v41_flash_dspark_c4",
    "concurrency": 4,
}
# DSV41_TIER2 places the kit's compile cache (boot only). It did not reach T-521's kit: Perf Lab passes it from
# 2026-12-16 01:33 UTC.
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600, "DSV41_TIER2": "shm"}
ENV = {**V3_ENV, **SEGMENT_TOKEN_CACHE_ENV, **N2_ENV}
SERVER_ARGS = server_args(_BASE, pdi=32)
CONFIG = build(_BASE, ENV, SERVER_ARGS, c4=True)
