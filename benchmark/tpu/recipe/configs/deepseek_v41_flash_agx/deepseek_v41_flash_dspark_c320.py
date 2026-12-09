"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 320 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c320.py

The c256 recipe unchanged. Its max_running_requests 512 (64 per rank, the
largest compiled bucket) already covers 320 clients, and throughput per chip
keeps rising from 256 to about 320 concurrent requests before the waiting
queue grows; no setting is specific to this point.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c256 import (
    CONFIG as _C256,
)

CONFIG = deepcopy(_C256)
