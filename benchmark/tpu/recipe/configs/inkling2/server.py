"""Inkling-2-Small on one tpu7x host (4 chips, 8 TensorCores), tp8 / ep8.

Text serving: NVFP4 routed experts on the fused reduce-scatter kernel, MXFP8
layers as channelwise FP8, Pallas ragged paged attention with an FP8 KV cache,
Pallas short convolutions, the full 1M-token window. Prefix cache off.

Sample usage (from the repo root):

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/inkling2/server.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import CONFIG as _BASE_CONFIG

MODEL_PATH = "thinkingmachines/Inkling-2-Small"

CONFIG = deepcopy(_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": MODEL_PATH,
        "host": "0.0.0.0",
        "tp_size": 8,
        "ep_size": 8,
        "attention_backend": "pallas_tpu_rpa_v3",
        "moe_runner_backend": "pallas_tpu_fused_rs",
        "kv_cache_dtype": "fp8_e4m3",
        # 512-token pages keep the attention page table of 64 requests at 1M
        # tokens inside the kernel's scalar memory.
        "page_size": 512,
        "context_length": 1048576,
        "chunked_prefill_size": 8192,
        "max_running_requests": 64,
        "mem_fraction_static": 0.85,
        "disable_radix_cache": True,
        "swa_full_tokens_ratio": 0.05,
        "enable_torch_compile": True,
        # The Dynamo tracer miscompiles this model.
        "tpu_compile_tracer": "direct",
        "tpu_compile_bs": [1, 8, 16, 32, 64],
        "tpu_compile_tokens": [1024, 2048, 4096, 8192],
        "reasoning_parser": "inkling",
        "tool_call_parser": "inkling",
    }
)
CONFIG["runtime_env"].update(
    {
        "LIBTPU_INIT_ARGS": "--xla_tpu_user_reserved_hbm_bytes=8589934592",
        "SGLANG_TPU_INKLING2_NVFP4_EXPERTS": "1",
        "SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD": "1024",
        "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": "1024",
    }
)
