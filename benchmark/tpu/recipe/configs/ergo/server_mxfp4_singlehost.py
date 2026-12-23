"""Amazon Ergo (1.1T-A55B serialized MXFP4) serving recipe on 1-host TPU7x (2x2x1).

Ergo uses 3:1 hybrid sliding-window (512-token) / global NoPE attention with
256 non-gated ReLU-squared routed experts (top-8, per-expert output RMSNorm)
plus 1 shared expert. Pure expert parallelism (`ep_size == tp_size == 8`)
runs per-expert output RMSNorm inside the fused Pallas MoE path with
`no_combine=False`.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/ergo/server_mxfp4_singlehost.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG, LIBTPU_FLAGS

CONTEXT_LENGTH = 131072

CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": "Amazon-FMR/Ergo",
        "nnodes": 1,
        "tp_size": 8,
        "ep_size": 8,
        "quantization": None,
        "kv_cache_dtype": "bfloat16",
        "context_length": CONTEXT_LENGTH,
        "max_running_requests": 64,
        "torch_compile_max_bs": 64,
        "tpu_compile_bs": [1, 8, 32, 64],
        "tpu_compile_tokens": [1024, 4096],
        "swa_full_tokens_ratio": 0.25,
        "mem_fraction_static": 0.94,
        "disable_radix_cache": False,
        "weight_loader_prefetch_checkpoints": True,
        "watchdog_timeout": 3600,
    }
)
CONFIG["runtime_env"].update(
    {
        # Divide checkpoint prefetch across the TPU7x host's eight ranks.
        "LOCAL_SIZE": "8",
        # Raw 3-D uint8 e8m0 MXFP4 scales (~11.8 GiB/core HBM saved; bit-exact
        # at kernel level vs 4-D fp32).
        "SGLANG_TPU_MXFP4_COMPACT_U8_SCALES": "1",
        # Lossless decode/MoE fast paths verified on 1-host TPU7x 2x2x1 (c=1..64).
        "SGLANG_TPU_ENABLE_TWOLEVEL_ALLREDUCE": "1",
        "SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD": "128",
        "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
        "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
        "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS": "2",
        "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": "1",
        "LIBTPU_INIT_ARGS": " ".join(
            LIBTPU_FLAGS
            + ("--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",)
        ),
    }
)
