"""Amazon Ergo (1.1T-A55B BF16) serving recipe on 4-host TPU7x (2x4x2).

Ergo uses 3:1 hybrid sliding-window (512-token) / global NoPE attention with
256 non-gated ReLU-squared routed experts (top-8, per-expert output RMSNorm)
plus 1 shared expert. Pure expert parallelism (`ep_size == tp_size`) avoids an
extra all-reduce before per-expert output RMSNorm.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/ergo/server.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG, LIBTPU_FLAGS

CONTEXT_LENGTH = 131072

CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": "Amazon-FMR/Ergo-bf16",
        "nnodes": 4,
        "tp_size": 32,
        "ep_size": 32,
        "quantization": None,
        "kv_cache_dtype": "bfloat16",
        "context_length": CONTEXT_LENGTH,
        "max_running_requests": 16,
        "torch_compile_max_bs": 16,
        "tpu_compile_bs": [1, 2, 4, 8, 16],
        "tpu_compile_tokens": [1024, 2048, 4096],
        "swa_full_tokens_ratio": 0.25,
        "mem_fraction_static": 0.90,
        "disable_radix_cache": False,
        "weight_loader_prefetch_checkpoints": True,
        "watchdog_timeout": 3600,
    }
)
CONFIG["runtime_env"].update(
    {
        # Divide checkpoint prefetch across each TPU7x host's eight ranks.
        "LOCAL_SIZE": "8",
        "LIBTPU_INIT_ARGS": " ".join(
            LIBTPU_FLAGS
            + ("--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",)
        ),
    }
)
