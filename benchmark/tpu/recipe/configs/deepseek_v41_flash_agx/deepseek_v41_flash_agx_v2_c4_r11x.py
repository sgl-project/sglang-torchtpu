"""AgentX v2, concurrency 4, r11x variant: Perf Lab AD-14, the adopted c4 settings.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c4_r11x.py

Trial T-364 (adopted as AD-14), run R-158: 10,998 tok/s/chip at p50 / p90 interactivity 987.8 / 809.4, 3600 s AgentX
window on a dev host, tree b4-mk2-cov-r11 (b656208b66). Layout 2 (TP8 attention, attn_dp 1, EP4 local expert loop),
the verify megakernel on 6 / 12 / 18 / 24 rows.
Simulated acceptance (AL 3.51, deepseek_v41_flash_agx_v2_common). The kit placed the threads with CPU_PIN
(KIT_SETTINGS; agentx-v2.md). Its GSM8K-1319 gate passed (T-344 / T-345 / T-348). The c4 default
(deepseek_v41_flash_agx_v2_c4) is the r15n-m variant.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    R11X_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-364",
    "run": "R-158",
    "adoption": "AD-14",
    "tree": "b4-mk2-cov-r11",
    "commit": "b656208b6624",
    "base_recipe": "deepseek_v41_flash_dspark_c4",
    "concurrency": 4,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = dict(R11X_ENV)
SERVER_ARGS = {
    "prefill_decode_interval": 32,
    "decode_log_interval": 40,
    "enable_metrics": False,
}
CONFIG = build(_BASE, ENV, SERVER_ARGS, c4=True)
