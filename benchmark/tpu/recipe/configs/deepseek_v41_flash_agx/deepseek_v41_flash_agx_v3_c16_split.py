"""AgentX v3, concurrency 16, opt-in: the Engram split (layer 14's FP8 table on the host). Worse p90 than the default.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c16_split.py

Trial T-503, run R-205: 29,256 tok/s/chip at p50 / p90 interactivity 650.4 / 549.6, p90 TTFT 4.7 s, p90 E2E 7.8 s,
3600 s AgentX window on a dev host, tree v14-split (base + the megakernel writer flush in an ENGRAM_SPLIT_CUT head,
85b67f65f1). The c16 FP8 settings without the token cache, with only the first Engram layer in HBM and the split cut.
The KV pool is 11.36M tokens. Against T-497 (R-198, both layers in HBM, same settings otherwise): tok/s +2.5%, p90
interactivity -9.5%.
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

# Layer 14's table stays on the host; the verify program is cut before it and its rows staged early.
SPLIT_ENV: dict = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "first",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "0",
}

SOURCE = {
    "trial": "T-503",
    "run": "R-205",
    "adoption": None,
    "tree": "v14-split",
    "commit": "85b67f65f196",
    "base_recipe": "deepseek_v41_flash_dspark_c16",
    "concurrency": 16,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**V3_ENV, **EXPECT_NONE_ENV, **SPLIT_ENV}
SERVER_ARGS = server_args(_BASE, pdi=64, **C16_SERVER_ARGS)
CONFIG = build(_BASE, ENV, SERVER_ARGS)
