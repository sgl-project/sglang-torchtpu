"""AgentX v2, concurrency 32 (the c32 default): deepseek_v41_flash_agx_v2_c32_pdi12 (the highest throughput).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c32.py
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_c32_pdi12 import (  # noqa: F401
    CONFIG,
    ENV,
    KIT_SETTINGS,
    SERVER_ARGS,
    SOURCE,
)
