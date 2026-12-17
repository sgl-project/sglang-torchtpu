"""AgentX v3, concurrency 4: Wave 4b + opt-in R4 + strict BF16 whole-draft megakernel.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c4.py

Layout 2 (TP8 attention / attn_dp 1 / EP4 local MoE), max_running_requests 4, decode buckets
[1, 2, 4], extend bucket [2048], mem_fraction_static 0.86, prefill_decode_interval 32,
prefill_max_requests 4, HiCache off, all 8 verify megakernel segments checked at boot.

Draft precision: strict BF16 draft head (MARKOV_FP8_HEAD=0, VOCAB_PARALLEL_FP8_DROP_BF16=0).
R4 expert replicas (dsv41_flash_ep4_c4_replicas_r4.json) are opt-in via ``build_v3(...,
include_r4_replicas=False)`` if HBM headroom is preferred on non-AgentX routing.
For real serving or accuracy gates (no simulated acceptance), use ``PRODUCTION_CONFIG``.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    HICACHE_OFF_ENV,
    build_v3,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    CONFIG as _BASE,
)

SOURCE = {
    "reference_runs": ["R-267", "T-662", "R-281", "R-282"],
    "tree": "v14-clean-consolidated",
    "base_recipe": "deepseek_v41_flash_dspark_c4",
    "concurrency": 4,
    "draft_head_precision": "bf16",
    "r4_replicas": "opt_in_enabled",
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {
    **HICACHE_OFF_ENV,
    # All 8 verify MK segments checked on every bs in [1, 2, 4] (rows <= 24).
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT": "",
}
SERVER_ARGS = {
    "max_running_requests": 4,
    "tpu_compile_bs": [1, 2, 4],
    "torch_compile_max_bs": 4,
    "tpu_compile_tokens": [2048],
    "mem_fraction_static": 0.86,
    "prefill_decode_interval": 32,
    "prefill_max_requests": 4,
}

CONFIG = build_v3(_BASE, ENV, SERVER_ARGS, c4=True, include_r4_replicas=True, simulate_acceptance=True)
PRODUCTION_CONFIG = build_v3(
    _BASE, ENV, SERVER_ARGS, c4=True, include_r4_replicas=True, simulate_acceptance=False
)
