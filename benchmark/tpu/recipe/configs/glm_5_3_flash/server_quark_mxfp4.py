"""GLM-5.3-Flash from the AMD Quark MXFP4 checkpoint, one tpu7x host (tp8).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/server_quark_mxfp4.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash.server import CONFIG as BASE_CONFIG

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"]["model_path"] = "/weights/GLM-5.3-Flash-Quark-MXFP4"
CONFIG["server_args"]["quantization"] = "quark"
# Packed MXFP4 experts decode through moe_tp_decode; the default backend has
# no fused decode path for them.
CONFIG["server_args"]["moe_runner_backend"] = "pallas_tpu_fused_decode"
