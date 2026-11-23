"""mtp_gate with the request features a TPU spec worker serves turned on: a grammar
backend and custom logit processors.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen3_8_27b/mtp_request_features.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.qwen3_8_27b import mtp_gate

CONFIG = deepcopy(mtp_gate.CONFIG)
CONFIG["server_args"].update(
    {
        "grammar_backend": "xgrammar",
        "enable_custom_logit_processor": True,
    }
)
