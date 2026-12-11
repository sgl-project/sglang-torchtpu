"""AgentX c256 with single-graph verify prefetch from shared checkpoint FP8 tables."""

import json
from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c256 import (
    CONFIG as C256,
)

CONFIG = deepcopy(C256)
args = CONFIG["server_args"]
# Match the measured v12 c256 pool on v7x-8 before comparing verify schedules.
args["max_total_tokens"] = 14_068_992
override = json.loads(args["json_model_override_args"])
override["quantization_config"]["engram_embed_quant"] = "fp8"
args["json_model_override_args"] = json.dumps(override)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_ENGRAM_HBM": "off",
        "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "0",
        "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "0",
        "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "0",
        "SGLANG_TPU_DSV41_ENGRAM_HOST_SIGNAL": "1",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "0",
        "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": "",
    }
)
