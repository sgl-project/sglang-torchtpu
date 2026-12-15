"""AgentX v2, concurrency 4, r15n-m (the c4 default): not bitwise (expert replicas, FP8 Markov head).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c4_r15n_m.py

Trial T-412, run R-170: 11,149 tok/s/chip at p50 / p90 interactivity 1003.6 / 831.1, 3600 s AgentX window on a tpuq
host, tree b4-mk2-cov-r15n-m (23e8cae59c). The AD-14 settings (_c4_r11x) plus seven default-off paths of that tree:
- L2_MK_REPLICAS: R4 expert replicas with the in-kernel replica plan (hot set
  expert_layouts/dsv41_flash_ep4_c4_replicas_r4.json; not bitwise where an expert moves);
- COMMIT_IN_VERIFY (+ _BUCKETS 2,4): the commit's fused accept writer as the verify program's tail;
- MARKOV_FP8_HEAD: the FP8 Markov draft head (allowed at c4 only, DRAFT_PRECISION_EXCEPTIONS);
- L2_MK_TROW_OPERANDS, L2_VERIFY_MK_TOPK_FILL 36, EMBED_REPLICATED.
The c4 default since 2026-12-15, ahead of its accuracy gate (GSM8K-1319 x3 with real acceptance, trial T-426,
pending) and not adopted in Perf Lab. The AD-14 settings, gated, are deepseek_v41_flash_agx_v2_c4_r11x.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    R11X_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    CONFIG as _BASE,
)

SOURCE = {
    "trial": "T-412",
    "run": "R-170",
    "adoption": None,
    "tree": "b4-mk2-cov-r15n-m",
    "commit": "23e8cae59c5e",
    "base_recipe": "deepseek_v41_flash_dspark_c4",
    "concurrency": 4,
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {
    **R11X_ENV,
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS": "2,4",
    "SGLANG_TPU_DSV41_EMBED_REPLICATED": "1",
    "SGLANG_TPU_DSV41_L2_MK_REPLICAS": "dsv41_flash_ep4_c4_replicas_r4.json",
    "SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL": "36",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
}
SERVER_ARGS = {
    "prefill_decode_interval": 32,
    "decode_log_interval": 40,
    "enable_metrics": False,
}
CONFIG = build(_BASE, ENV, SERVER_ARGS, c4=True)
