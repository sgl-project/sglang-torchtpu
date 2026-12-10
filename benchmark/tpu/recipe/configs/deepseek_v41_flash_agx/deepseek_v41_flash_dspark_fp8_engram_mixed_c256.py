"""DeepSeek-V4.1-Flash + DSpark c256 with FP8 Engram tables placed per layer (control recipe).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_fp8_engram_mixed_c256.py

deepseek_v41_flash_dspark_c256.py (A: both Engram tables MXFP4 in HBM, device
history) with only the Engram placement changed (B):

- Both Engram tables stay at the checkpoint's FP8 (``engram_embed_quant``
  dropped from the model override; every other quantization key, the FP4
  experts and K32Z included, is unchanged).
- ENGRAM_HBM=first: hash index 0 (model Layer 1) is uploaded to HBM, split
  over the 8 attention-DP ranks; hash index 1 (model Layer 14) stays in the
  shared host table and is packed on the host each step (engram_host).
- DEVICE_HASH=1: a verify hashes Layer 1's ids on the device from the history
  mirror (engram_mirror); Layer 14 is hashed on the host from the host history.
- DEVICE_HISTORY=0: the device-owned history needs every layer in HBM
  (engram_hbm.check_mode refuses it with "first").
- SC_GATHER=0: the SparseCore gather reads packed MXFP4 shards only
  (engram_hbm.attach_shard refuses it on an FP8 table).

Keys that stay set but have no effect under B (each is read only by the
device history or the MXFP4 word lookup): ENGRAM_ASYNC_UPLOAD,
ENGRAM_FUSED_CASTS, ENGRAM_STAGE_COMPILED (engram_device_history) and
ENGRAM_HBM_SPREAD_PAD (MXFP4 only). The host path uploads Layer 14's packed
rows through its own double-buffered async DMA (PreparedEngramUpload).
ENGRAM_HBM_MAX_TOKENS stays 65536, so Layer 1 is looked up in HBM at every
bucket (verify, decode and the 4096-row extend).

KV: the same mem_fraction_static and request slots as c256; the pool takes
whatever HBM the single FP8 table leaves. Do not lower it to make B fit: an
OOM at this cap is a result.
"""

import json
from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (
    deepseek_v41_flash_dspark_c256 as _c256,
)

# Env keys B sets differently from c256, with B's values.
ENGRAM_MIXED_RUNTIME_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "first",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "0",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "0",
}
# The quantization_config key B drops (the FP8 checkpoint tables load as they are).
DROPPED_QUANT_KEY = "engram_embed_quant"


def build(base: dict) -> dict:
    """B from A: a copy of ``base`` with the Engram placement above."""
    config = deepcopy(base)
    config["runtime_env"].update(ENGRAM_MIXED_RUNTIME_ENV)
    override = json.loads(config["server_args"]["json_model_override_args"])
    quant = override["quantization_config"]
    if quant.pop(DROPPED_QUANT_KEY, None) != "mxfp4":
        raise ValueError("expected the base recipe to run MXFP4 Engram tables")
    config["server_args"]["json_model_override_args"] = json.dumps(override)
    return config


CONFIG = build(_c256.CONFIG)
