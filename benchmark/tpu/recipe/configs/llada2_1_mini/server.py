"""LLaDA2.1-mini (16B MoE dLLM) on one tpu7x host, tp8 / ep8, JointThreshold.

GSM8K (200 examples, 16 concurrent): ~0.85 at ~1.95k tok/s.

Usage (from the repo root):

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/llada2_1_mini/server.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import CONFIG as _BASE_CONFIG

MODEL_PATH = "inclusionAI/LLaDA2.1-mini"

CONFIG = deepcopy(_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": MODEL_PATH,
        "trust_remote_code": True,
        "dllm_algorithm": "JointThreshold",
        "tp_size": 8,
        "ep_size": 8,
        "context_length": 32768,
        "max_running_requests": 16,
        "mem_fraction_static": 0.75,
        "enable_torch_compile": True,
        "torch_compile_max_bs": 16,
    }
)
