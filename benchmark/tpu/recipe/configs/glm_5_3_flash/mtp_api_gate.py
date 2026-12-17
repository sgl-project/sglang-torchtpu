"""GLM-5.3-Flash MTP (mtp.py) with the OpenAI-API parsers the cookbook serves it with:
the glm45 reasoning parser, the glm47 tool-call parser and cache reporting. One
tpu7x host, tp8.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/mtp_api_gate.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash.mtp import CONFIG as MTP_CONFIG

CONFIG = deepcopy(MTP_CONFIG)
CONFIG["server_args"].update(
    {
        "served_model_name": "zai-org/GLM-5.3-Flash",
        "reasoning_parser": "glm45",
        "tool_call_parser": "glm47",
        # usage.prompt_tokens_details.cached_tokens is reported only with this on.
        "enable_cache_report": True,
    }
)
