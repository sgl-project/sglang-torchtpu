"""DeepSeek-V4.1-Flash + DSpark for AgentX at c256 with FP8 Engram, split cut.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_fp8e_c256.py

deepseek_v41_flash_dspark_c256.py with the FP8 Engram variant
(deepseek_v41_flash_fp8_engram.apply_fp8_engram) where only the first Engram layer
is in HBM: two FP8 layers in HBM do not leave a usable KV pool at c256. The second
(last) layer's table stays on the host; its rows are staged into HBM while the head
of a forward cut at that layer runs (SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT, the device
n-gram history and hash, staging gathered early on a worker). RELEASE_HOST_TABLES
frees only the HBM layer's host table. SPLIT_GUARD aborts a step's requests on a
staging failure (rows bounded by a 5 s deadline) instead of failing the rank.
STAGE_IN_VERIFY stays off (the split refuses it). mem_fraction_static as shipped
(0.85).
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c256 import (
    CONFIG as _C256,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    apply_fp8_engram,
)

SPLIT_ENV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "first",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD": "1",
    "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_DEADLINE_S": "5.0",
}

if _C256["runtime_env"].get("SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY") not in (
    None,
    "0",
):
    raise ValueError("the split cut refuses ENGRAM_STAGE_IN_VERIFY")
CONFIG = apply_fp8_engram(_C256)
CONFIG["runtime_env"].update(SPLIT_ENV)
