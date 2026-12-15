"""AgentX v2, concurrency 32, prefill_decode_interval 24: higher p90 interactivity, lower throughput.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c32_pdi24.py

Trial T-415, run R-171: 57,627 tok/s/chip at p50 / p90 interactivity 438.7 / 289.0, p90 TTFT 11.9 s, 3600 s AgentX
window on a dev host, tree b4-mk2-cov-l2c16c32 (4206f88c44). The base deepseek_v41_flash_dspark_c32 (layout 2 + the
wide env) plus R11X_ENV and C32_ENV, max_running 16 and decode buckets 1 / 2 / 4 / 6 / 8 / 16 (with a 12 bucket as
well, T-405 hit the 832 GiB host memory guard). TP8 c32 is prefill-bound (prefill on 4.2% of decode steps, queue > 0
17.6% of the time), so its TTFT is high. Against pdi 12 (R-169): tok/s -2.5%, p90 interactivity +42%, p90 TTFT +4.0 s.
Not adopted.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    EXPECT_NONE_ENV,
    R11X_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c32 import (
    CONFIG as _BASE,
)

# The c32 trials' keys on top of the r11x set: the earlier DP8 c32 adoption's host cuts (AD-8, with MARKOV_LIVE_ROWS
# off, which the TP8 layout refuses) and the Engram host-table release that fits the 832 GiB host memory guard.
C32_ENV: dict = {
    "SGLANG_TPU_CACHED_DECODE_GRAPH_METRIC": "1",
    "SGLANG_TPU_DSV41_DRAFT_QA_EPILOGUE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES": "1",
    "SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW": "1",
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER": "1",
    "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS": "0",
    "SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET": "589824",
    "SGLANG_TPU_LEAN_BATCH_COPY": "1",
    "SGLANG_TPU_LEAN_FORWARD_ISOLATION": "1",
}

SOURCE = {
    "trial": "T-415",
    "run": "R-171",
    "adoption": None,
    "tree": "b4-mk2-cov-l2c16c32",
    "commit": "4206f88c4464",
    "base_recipe": "deepseek_v41_flash_dspark_c32",
    "concurrency": 32,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {**R11X_ENV, **EXPECT_NONE_ENV, **C32_ENV}
SERVER_ARGS = {
    "decode_log_interval": 40,
    "enable_metrics": False,
    "prefill_decode_interval": 24,
    "max_running_requests": 16,
    "tpu_compile_bs": [1, 2, 4, 6, 8, 16],
    "torch_compile_max_bs": 16,
}
CONFIG = build(_BASE, ENV, SERVER_ARGS)
