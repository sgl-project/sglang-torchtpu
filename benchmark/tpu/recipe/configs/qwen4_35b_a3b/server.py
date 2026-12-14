"""Qwen4-35B-A3B (bf16, text only) on one tpu7x chip, 2 cores = tp2.

QSA layers run as dense attention here, so the context stops at the indexer
budget.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/qwen4_35b_a3b/server.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG

CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": "/weights/Qwen4-35B-A3B",
        "served_model_name": "Qwen/Qwen4-35B-A3B",
        "trust_remote_code": True,
        "tp_size": 2,
        "language_model_only": True,  # skip the vision tower
        "quantization": None,  # bf16 checkpoint
        "kv_cache_dtype": None,  # the QSA policy resolves bf16; fp8 would re-round FP4 K/V
        "page_size": None,  # platform default (64)
        "context_length": 2048,  # dense QSA is exact only up to the 2048 indexer budget
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "max_running_requests": 4,
        "torch_compile_max_bs": 4,
        "tpu_compile_bs": [1, 2, 4],
        "tpu_compile_tokens": [512, 2048],
        "mem_fraction_static": 0.85,
        "disable_radix_cache": False,  # serve with prefix caching
        "grammar_backend": "xgrammar",  # structured output (json_schema)
        "reasoning_parser": "qwen4",
        "tool_call_parser": "qwen4",
        "watchdog_timeout": 3600,  # precompile outlasts the 300 s default
        "tpu_compile_tracer": "direct",  # no Dynamo frame-entry host gap per step
    }
)
