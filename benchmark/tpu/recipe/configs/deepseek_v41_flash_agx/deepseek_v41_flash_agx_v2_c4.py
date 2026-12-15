"""AgentX v2, concurrency 4 (the c4 default): deepseek_v41_flash_agx_v2_c4_r15n_m (trial T-412).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c4.py

The default is r15n-m (chosen 2026-12-15). On tpuq hosts it ran +5.2% tok/s and +3.4% p90 interactivity over the
AD-14 settings (R-170 vs R-157).
Not bitwise, and its accuracy gate (T-426) is pending; the gated AD-14 settings are deepseek_v41_flash_agx_v2_c4_r11x.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_c4_r15n_m import (  # noqa: F401
    CONFIG,
    ENV,
    KIT_SETTINGS,
    SERVER_ARGS,
    SOURCE,
)
