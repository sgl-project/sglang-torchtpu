"""GLM-5.3-Flash with the decode megakernel, one tpu7x host (tp8).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/server_mk.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash.server import CONFIG as BASE_CONFIG

# The megakernel compacts DSA score rows of 512 tokens 8 at a time, so its
# context is a multiple of 4096 tokens: the base recipe's 10240, rounded up.
CONTEXT_LENGTH = 12288

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"]["max_running_requests"] = 1
CONFIG["server_args"]["context_length"] = CONTEXT_LENGTH
CONFIG["runtime_env"]["SGLANG_TPU_GLM_FLASH_MEGAKERNEL"] = "1"
