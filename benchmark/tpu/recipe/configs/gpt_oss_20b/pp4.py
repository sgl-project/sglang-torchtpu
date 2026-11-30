"""GPT-OSS-20B (MXFP4 MoE) on one tpu7x host as four single-device pipeline
stages (PP4 x TP1). The PR gate's pipeline-parallel configuration.

A one-device stage runs no collective inside the stage, so it does not need the
standalone process subgroups that pp4_tp2 and pp4_pcp2 wait for (torch_tpu
#4387). Everything else is pp4_tp2's, so the two differ only in the stage layout.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/gpt_oss_20b/pp4.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.gpt_oss_20b.pp4_tp2 import CONFIG as PP4_TP2_CONFIG

CONFIG = deepcopy(PP4_TP2_CONFIG)
CONFIG["server_args"].update({"tp_size": 1})
