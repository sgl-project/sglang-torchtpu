"""AgentX v2, concurrency 32 (the c32 default): deepseek_v41_flash_agx_v2_c32_pdi24 (trial T-415).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c32.py

The default is pdi 24 (chosen 2026-12-15): +42% p90 interactivity for -2.5% tok/s, +4.0 s p90 TTFT
against pdi 12 (deepseek_v41_flash_agx_v2_c32_pdi12, the highest throughput). Neither is adopted in Perf Lab.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_c32_pdi24 import (  # noqa: F401
    CONFIG,
    ENV,
    KIT_SETTINGS,
    SERVER_ARGS,
    SOURCE,
)
