"""AgentX v2, concurrency 16 (the c16 default): deepseek_v41_flash_agx_v2_c16_pdi48 (trial T-417).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c16.py

The default is pdi 48 (chosen 2026-12-15): +10.8% p90 interactivity at the same tok/s, +0.53 s p90 TTFT.
Perf Lab's adopted c16 config, AD-15, is pdi 32 (deepseek_v41_flash_agx_v2_c16_pdi32).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_c16_pdi48 import (  # noqa: F401
    CONFIG,
    ENV,
    KIT_SETTINGS,
    SERVER_ARGS,
    SOURCE,
)
