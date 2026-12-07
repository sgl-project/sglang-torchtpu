"""AgentX (SemiAnalysis cc-traces) at the model's full 1M context, P/D disaggregated
serving: PP8 prefill host(s) feeding TP8/EP1 decode hosts on tpu7x (4 chips per host).

Select an operating point with AGENTX_PD_POINT (default 1pp8-2tp8-c112) and launch
each role on its host:

    AGENTX_PD_POINT=1pp8-2tp8-c112 python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/experimental/agentx_1m_pd.py:PREFILL_CONFIG
    AGENTX_PD_POINT=1pp8-2tp8-c112 python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/experimental/agentx_1m_pd.py:DECODE_CONFIG

Front the engines with ``sglang_router.launch_router --pd-disaggregation`` passing
``ROUTER_ARGS`` before ``--prefill`` and ``--decode``. Prefill always uses sticky
session routing (``--prefill-policy manual --assignment-mode min_load`` keyed on
``X-Correlation-ID``) so multi-turn sessions stay on the same prefill RadixCache.

Then ``agentx profile --concurrency <c> --public-dataset semianalysis_cc_traces_weka_062126
--benchmark-duration 3600 ...`` against the router port.

MTP acceptance is simulated at InferenceX's golden accept length for the draft length
(glm-5.3-flash__mtp__native__default-default.yaml, thinking_on), so draft lengths compare
on speed only. Drop ``SGLANG_SIMULATE_ACC_*`` for accuracy runs.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash.experimental.agentx_1m import (
    CHUNK_SIZE,
    CONTEXT_LENGTH,
    GOLDEN_AL,
    PAGE_SIZE,
)
from benchmark.tpu.recipe.configs.glm_5_3_flash.pd_pp8_tp8 import (
    DECODE_CONFIG as _BASE_DECODE,
    PREFILL_CONFIG as _BASE_PREFILL,
)

MODEL_PATH = os.environ.get("GLM53F_MODEL_PATH", "/vllm-cache/zai-org/GLM-5.3-Flash")
POINT = os.environ.get("AGENTX_PD_POINT", "1pp8-2tp8-c112")
PREFILL_MAX_TOTAL_TOKENS = 20_000_000
PREFILL_MAX_RUNNING = 32
PREFILL_MAMBA_SLOTS = 400
DECODE_MAMBA_SLOTS = 384

# Operating points that beat the colocated curve, in curve order (not sorted by
# concurrency because 1pp8-3tp8 bends back between c=96 and c=120):
#   point: (prefill_engines, decode_engines, conc, decode_mr, decode_extra_slots,
#           decode_buckets, nextn, dynamic_steps)
POINTS = {
    "1pp8-2tp8-c112": (1, 2, 112, 72, 48, [1, 2, 4, 8, 16, 32, 48, 64, 72], 3, None),
    "1pp8-3tp8-c96": (1, 3, 96, 48, 48, [1, 2, 4, 8, 16, 32, 48], 3, None),
    "1pp8-3tp8-c120": (1, 3, 120, 32, 48, [1, 2, 4, 8, 16, 32], 3, None),
    "1pp8-3tp8-c60": (1, 3, 60, 20, 24, [1, 2, 4, 8, 16, 20], 5, None),
    "1pp8-3tp8-c48": (1, 3, 48, 16, 12, [1, 2, 4, 8, 16], 7, "1:7,13:5"),
}


def router_args(model_path: str = MODEL_PATH) -> list[str]:
    """Router flags for ``sglang_router.launch_router --pd-disaggregation``.

    Always enables sticky session routing on prefill (``manual`` + ``min_load`` on
    ``X-Correlation-ID``) and ``cache_aware`` routing on decode.
    """
    return [
        "--prefill-policy",
        "manual",
        "--assignment-mode",
        "min_load",
        "--decode-policy",
        "cache_aware",
        "--tokenizer-path",
        model_path,
        "--tokenizer-cache-enable-l0",
        "--tokenizer-cache-enable-l1",
        "--request-id-headers",
        "x-correlation-id",
    ]


def _dynamic_acc_len_spec(dynamic_steps: str) -> str:
    steps = sorted({int(pair.split(":")[1]) for pair in dynamic_steps.split(",")})
    return ",".join(f"{s}:{GOLDEN_AL[s]:.2f}" for s in steps)


def get_config(point: str) -> dict:
    """Build group, prefill, decode, and router configs for one P/D operating point."""
    if point not in POINTS:
        raise ValueError(
            f"Unknown AGENTX_PD_POINT={point!r}; expected one of {list(POINTS)}"
        )
    (
        prefill_engines,
        decode_engines,
        conc,
        decode_mr,
        decode_extra_slots,
        decode_buckets,
        nextn,
        dyn,
    ) = POINTS[point]
    nextn = int(os.environ.get("AGENTX_NEXTN", nextn))
    if "AGENTX_NEXTN" in os.environ:
        dyn = None

    common_sa = {
        "served_model_name": "zai-org/GLM-5.3-Flash",
        "reasoning_parser": "glm45",
        "tool_call_parser": "glm47",
        "context_length": CONTEXT_LENGTH,
        "page_size": PAGE_SIZE,
        "disable_radix_cache": False,
        "mamba_radix_cache_strategy": "extra_buffer",
        "mamba_track_interval": CONTEXT_LENGTH,
        "speculative_num_steps": nextn,
        "speculative_num_draft_tokens": nextn + 1,
        "enable_metrics": True,
        "enable_cache_report": True,
        "weight_loader_prefetch_checkpoints": True,
        "weight_loader_drop_cache_after_load": True,
    }
    common_env = {
        "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600",
        "SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S": "600",
        "SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES": "4096",
        "SGLANG_RAIDEN_RESHARD": "0",
        "SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM": "1",
        "SGLANG_SIMULATE_ACC_LEN": str(GOLDEN_AL[nextn]),
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
    }
    if dyn is not None:
        common_env["SGLANG_TPU_SPEC_STEPS_BY_RUNNING"] = dyn
        common_env["SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS"] = _dynamic_acc_len_spec(
            dyn
        )

    prefill = deepcopy(_BASE_PREFILL)
    prefill["server_args"].update(
        {
            **common_sa,
            "chunked_prefill_size": CHUNK_SIZE,
            "max_prefill_tokens": CHUNK_SIZE,
            "tpu_compile_tokens": [1024, 2048, 3072, 4096],
            "max_running_requests": PREFILL_MAX_RUNNING,
            "torch_compile_max_bs": PREFILL_MAX_RUNNING,
            "tpu_compile_bs": [1, 2, 4],
            "max_mamba_cache_size": PREFILL_MAMBA_SLOTS,
            "max_total_tokens": PREFILL_MAX_TOTAL_TOKENS,
            "schedule_policy": "lpm",
            "enable_hierarchical_cache": True,
            "hicache_io_backend": "raiden",
            "hicache_mem_layout": "page_first_fused",
            "hicache_write_policy": "write_through",
            "hicache_ratio": 2.52,
            "hybrid_cache_checkpoints_level": 2,
        }
    )
    prefill["runtime_env"].update(
        {
            **common_env,
            "SGLANG_RAIDEN_HOST_POOL_GB": "120",
            "SGLANG_TPU_RAIDEN_COALESCE_PAGES": "1",
            "SGLANG_TPU_PP_DYNAMIC_CHUNKS": "0",
            "SGLANG_PP_LAYER_PARTITION": "6,6,6,6,6,5,5,5",
            "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF": "1",
            "SGLANG_TPU_HICACHE_SKIP_RAW_ROWS": "1",
            "SGLANG_TPU_HICACHE_STATE_RATIO": "5.0",
            "SGLANG_TPU_ROUTER_TOPK_KERNEL_PREFILL": "1",
        }
    )

    decode = deepcopy(_BASE_DECODE)
    decode["server_args"].update(
        {
            **common_sa,
            "ep_size": 1,
            "max_running_requests": decode_mr,
            "torch_compile_max_bs": decode_mr,
            "tpu_compile_bs": list(decode_buckets),
            "max_mamba_cache_size": 512 if decode_mr >= 64 else DECODE_MAMBA_SLOTS,
            "scheduler_recv_interval": 8,
            "disaggregation_decode_extra_slots": decode_extra_slots,
        }
    )
    # The decode KV pool fills the rest of HBM.
    decode["server_args"].pop("max_total_tokens", None)
    decode["runtime_env"].update(
        {
            **common_env,
            "SGLANG_RAIDEN_HOST_POOL_GB": "300",
            "SGLANG_RAIDEN_PIPELINE_COORD_WORKERS": "6",
            "SGLANG_TPU_DSA_MLA_KV_SHARDS": "8",
            "SGLANG_TPU_DSA_MLA_KV_SHARD_BF16_MERGE": "1",
            "SGLANG_TPU_DSA_INDEX_KV_SHARD": "1",
            "SGLANG_TPU_DSA_KPOOL_RAW_RING": "1",
            "SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK": "128",
            "SGLANG_TPU_DSA_OWNED_ROWS_KERNEL": "1",
            "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": "1",
            "SGLANG_TPU_ENABLE_MOE_RING_KERNEL": "1",
            "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
            "SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION": "8",
            "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
            "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
            "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": "1",
            "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS": "2",
            "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": "1",
        }
    )

    return {
        "group": {
            "hosts": prefill_engines + decode_engines,
            "prefill_engines": prefill_engines,
            "decode_engines": decode_engines,
        },
        "concurrency": conc,
        "prefill": prefill,
        "decode": decode,
        "router_args": router_args(),
    }


_SELECTED = get_config(POINT)
GROUP = _SELECTED["group"]
PREFILL_CONFIG = _SELECTED["prefill"]
DECODE_CONFIG = _SELECTED["decode"]
ROUTER_ARGS = _SELECTED["router_args"]
