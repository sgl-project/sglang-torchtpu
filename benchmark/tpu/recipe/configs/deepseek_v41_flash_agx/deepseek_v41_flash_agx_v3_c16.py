"""AgentX v3, concurrency 16: Wave 4b + opt-in R4 + HiCache 20M + strict BF16 draft megakernel.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c16.py

Layout 2 (TP8 attention / attn_dp 1 / EP4 local MoE), max_running_requests 16, decode buckets
[1, 2, 4, 8, 16] (no bs=3), extend bucket [2048], mem_fraction_static 0.90,
prefill_decode_interval 32 (alt 48/64), prefill_max_requests 4, Raiden host KV tier
(HICACHE=1, 20M host tokens, HICACHE_POLL_STRIDE=8 with submission-triggered immediate polling
and evict shortfall drain). Buckets above 4 requests run unfused by design (EXPECT_NONE_ENV).

Draft precision: strict BF16 draft head (MARKOV_FP8_HEAD=0, VOCAB_PARALLEL_FP8_DROP_BF16=0).
Accuracy gate: 2-boot GSM8K-1319 x6 pooled (R-281 + R-282) 0.966768, real AL 4.2852, 0 errors.
R4 expert replicas (dsv41_flash_ep4_c4_replicas_r4.json) are opt-in via ``build_v3(...,
include_r4_replicas=False)`` if HBM headroom is preferred on non-AgentX routing.
For real serving or accuracy gates (no simulated acceptance), use ``PRODUCTION_CONFIG``.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v3_common import (
    EXPECT_NONE_ENV,
    HICACHE_C16_ENV,
    build_v3,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c16 import (
    CONFIG as _BASE,
)

SOURCE = {
    "reference_runs": ["T-663", "R-275", "T-662", "R-281", "R-282"],
    "tree": "v14-clean-final",
    "base_recipe": "deepseek_v41_flash_dspark_c16",
    "concurrency": 16,
    "draft_head_precision": "bf16",
    "r4_replicas": "opt_in_enabled",
}
KIT_SETTINGS = {"CPU_PIN": "main-isolate", "DURATION": 3600}
ENV = {
    **HICACHE_C16_ENV,
    **EXPECT_NONE_ENV,
    # Free the unused generic RoPE tables (about 0.5 GiB per rank) before the KV
    # pool is sized; the BF16 draft vocab slice stays (strict BF16 draft head).
    "SGLANG_TPU_DSV41_DROP_GENERIC_ROPE": "1",
}
SERVER_ARGS = {
    "max_running_requests": 16,
    "tpu_compile_bs": [1, 2, 4, 8, 16],
    "torch_compile_max_bs": 16,
    "tpu_compile_tokens": [2048],
    "mem_fraction_static": 0.90,
    "prefill_decode_interval": 32,
    "prefill_max_requests": 4,
}

CONFIG = build_v3(_BASE, ENV, SERVER_ARGS, include_r4_replicas=True, simulate_acceptance=True)
PRODUCTION_CONFIG = build_v3(
    _BASE, ENV, SERVER_ARGS, include_r4_replicas=True, simulate_acceptance=False
)
