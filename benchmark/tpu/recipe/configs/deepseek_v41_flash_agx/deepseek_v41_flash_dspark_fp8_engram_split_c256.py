"""DeepSeek-V4.1-Flash + DSpark c256, FP8 Engram mixed placement, target forward split at the host Engram layer.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_fp8_engram_split_c256.py

deepseek_v41_flash_dspark_fp8_engram_mixed_c256.py (Layer 1 FP8 table in HBM,
Layer 14 FP8 table in host RAM) with two changes:

- SGLANG_TPU_DSV41_ENGRAM_SPLIT=1: the target forward runs as two compiled
  programs, layers [0, 14) then [14, 40) (engram_split.py). Layer 14's host
  hash, pack and upload run while the head program executes.
- mem_fraction_static 0.85 -> 0.83: about 1.9 GB of HBM per rank left for the
  extra programs and the head-to-tail carry. At 0.85 the unsplit mixed recipe
  ran out of HBM during warmup (931 MB requested, 154 MB free).

deepseek_v41_flash_dspark_fp8_engram_mixed_083_c256 is the same recipe with
the split off, as its baseline.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx import (
    deepseek_v41_flash_dspark_fp8_engram_mixed_c256 as _mixed,
)

MEM_FRACTION_STATIC = 0.83


def build(base: dict, *, split: bool) -> dict:
    config = deepcopy(base)
    config["server_args"]["mem_fraction_static"] = MEM_FRACTION_STATIC
    config["runtime_env"]["SGLANG_TPU_DSV41_ENGRAM_SPLIT"] = "1" if split else "0"
    return config


CONFIG = build(_mixed.CONFIG, split=True)
