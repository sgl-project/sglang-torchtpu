"""AgentX v2, concurrency 16 (the c16 default): deepseek_v41_flash_agx_v2_c16_pdi32 (Perf Lab AD-15).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c16.py
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_c16_pdi32 import (  # noqa: F401
    CONFIG,
    ENV,
    KIT_SETTINGS,
    SERVER_ARGS,
    SOURCE,
)
