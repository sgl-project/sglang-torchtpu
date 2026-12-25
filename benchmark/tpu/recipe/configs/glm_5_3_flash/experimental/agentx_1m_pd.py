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
)
from benchmark.tpu.recipe.configs.glm_5_3_flash.pd_pp8_tp8 import (
    PREFILL_CONFIG as _BASE_PREFILL,
)

MODEL_PATH = os.environ.get("GLM53F_MODEL_PATH", "/vllm-cache/zai-org/GLM-5.3-Flash")
POINT = os.environ.get("AGENTX_PD_POINT", "1pp8-2tp8-c112")
PREFILL_MAX_TOTAL_TOKENS = 20_000_000
PREFILL_MAX_RUNNING = 32
PREFILL_MAMBA_SLOTS = 400
DECODE_DCP_SIZE = 8
DECODE_MAMBA_SLOTS = 384

# Operating points covering the InferenceX TPU v7x FP8 curve:
#   point: (prefill_engines, decode_engines, conc, decode_mr, decode_buckets,
#           nextn, dynamic_steps)
# Even-only dense decode buckets keep every MTP verify T>=8 divisible by 8
# (avoiding odd-batch padding waste and sublane misalignment).
_DENSE_BUCKETS_48 = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 48]
_DENSE_BUCKETS_16 = [1, 2, 4, 6, 8, 10, 12, 14, 16]

POINTS = {
    "2pp8-3tp8-c210": (2, 3, 210, 72, _DENSE_BUCKETS_48 + [56, 64, 72], 3, None),
    "1pp8-2tp8-c128": (1, 2, 128, 64, _DENSE_BUCKETS_48 + [56, 64], 3, None),
    "1pp8-2tp8-c112": (1, 2, 112, 48, _DENSE_BUCKETS_48, 3, None),
    "1pp8-3tp8-c96": (1, 3, 96, 48, _DENSE_BUCKETS_48, 3, None),
    "1pp8-3tp8-c120": (1, 3, 120, 48, _DENSE_BUCKETS_48, 3, None),
    "2pp8-5tp8-c180": (2, 5, 180, 48, _DENSE_BUCKETS_48, 3, None),
    "1pp8-3tp8-c60": (1, 3, 60, 32, [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32], 5, None),
    "1pp8-3tp8-c48": (1, 3, 48, 16, _DENSE_BUCKETS_16, 7, "1:7,13:5"),
    "1pp8-3tp8-c36": (1, 3, 36, 16, _DENSE_BUCKETS_16, 7, None),
    "1pp8-3tp8-c24": (1, 3, 24, 16, _DENSE_BUCKETS_16, 7, None),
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


def _set_libtpu_flags(args: str, overrides: dict[str, str]) -> str:
    """Substitute --flag=value entries in place (or append if absent)."""
    seen: set[str] = set()
    updated: list[str] = []
    for token in args.split():
        name = token.split("=", 1)[0]
        if name in overrides:
            if name not in seen:
                updated.append(f"{name}={overrides[name]}")
                seen.add(name)
        else:
            updated.append(token)
    for name, value in overrides.items():
        if name not in seen:
            updated.append(f"{name}={value}")
    return " ".join(updated)


def _dynamic_acc_len_spec(dynamic_steps: str) -> str:
    steps = sorted({int(pair.split(":")[1]) for pair in dynamic_steps.split(",")})
    return ",".join(f"{s}:{GOLDEN_AL[s]:.2f}" for s in steps)


def get_config(point: str) -> dict:
    """Build group, prefill, decode, and router configs for one P/D operating point."""
    if point not in POINTS:
        raise ValueError(
            f"Unknown AGENTX_PD_POINT={point!r}; expected one of {list(POINTS)}"
        )
    prefill_engines, decode_engines, conc, decode_mr, decode_buckets, nextn, dyn = (
        POINTS[point]
    )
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
    # Preserve an environment-provided Raiden data NIC allowlist when running on
    # multi-rail hosts whose virtual NICs lack PCI BDF discovery; leave unset on
    # standard GCP TPU VMs so tpu-sync auto-discovers NICs.
    if os.environ.get("TPU_RAIDEN_DATA_NICS"):
        common_env["TPU_RAIDEN_DATA_NICS"] = os.environ["TPU_RAIDEN_DATA_NICS"]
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
            # Short warm turns share prefill passes with a long cold prompt,
            # which keeps >= 512 tokens of each 4096-token pass.
            "prefill_chunk_share_min_tokens": 512,
            "enable_hierarchical_cache": True,
            "hicache_io_backend": "raiden",
            "hicache_mem_layout": "page_first_fused",
            "hicache_write_policy": "write_through",
            # Rebalance host KV vs. host Mamba state so sessions resuming after
            # idle gaps still hit their KDA checkpoint instead of recomputing.
            "hicache_ratio": 2.75,
            "hicache_state_ratio": 4.8,
            "hybrid_cache_checkpoints_level": 2,
            # Session-aware host LRU eviction keyed on the replay's session ID.
            "enable_session_radix_cache": True,
            "session_id_header": "X-Correlation-ID",
            "session_coverage_host_only": True,
            "session_leaf_at_prompt_end": True,
            "session_release_evicted_leaf": True,
        }
    )
    prefill["runtime_env"].update(
        {
            **common_env,
            "SGLANG_RAIDEN_HOST_POOL_GB": "140",
            "SGLANG_RAIDEN_PIPELINE_COORD_WORKERS": "6",
            "SGLANG_TPU_RAIDEN_COALESCE_PAGES": "1",
            "SGLANG_TPU_PP_DYNAMIC_CHUNKS": "0",
            "SGLANG_TPU_HICACHE_SKIP_RAW_ROWS": "1",
        }
    )

    decode = deepcopy(_BASE_DECODE)
    decode["server_args"].update(
        {
            **common_sa,
            "ep_size": 1,
            "dcp_size": DECODE_DCP_SIZE,
            "moe_runner_backend": "pallas_tpu_fused_decode",
            "tpu_compile_tracer": "direct",
            "max_running_requests": decode_mr,
            "torch_compile_max_bs": decode_mr,
            "tpu_compile_bs": list(decode_buckets),
            "max_mamba_cache_size": DECODE_MAMBA_SLOTS,
            "mem_fraction_static": 0.88,
            "scheduler_recv_interval": 1,
            # TPU sampler: distributed top-k/argmax on TARGET_VERIFY instead of
            # all-gathering the full vocabulary.
            "sampling_backend": "tpu",
            # Keep a state-free FULL-KV radix cache on decode (paired with
            # SGLANG_DECODE_STATE_FREE_RADIX=1 below) so multi-turn sessions
            # skip re-transferring already-cached prompt pages over Raiden.
            "disaggregation_decode_enable_radix_cache": True,
        }
    )
    # With sharded draft KV (SGLANG_TPU_DCP_SHARD_DRAFT=1), the decode KV pool
    # fills the rest of HBM (~37M+ global tokens across 8 DCP ranks).
    decode["server_args"].pop("max_total_tokens", None)
    decode["runtime_env"].update(
        {
            **common_env,
            "SGLANG_RAIDEN_HOST_POOL_GB": "300",
            "SGLANG_RAIDEN_PIPELINE_COORD_WORKERS": "6",
            # Hybrid-SSM PD decode: cache FULL KV only (no tree-held KDA state;
            # prefill sends each request's final KDA state fresh).
            "SGLANG_DECODE_STATE_FREE_RADIX": "1",
            "SGLANG_TPU_DCP_SHARDED_INDEX": "1",
            "SGLANG_TPU_DCP_SHARD_DRAFT": "1",
            "SGLANG_TPU_DCP_SPEC_VERIFY": "1",
            "SGLANG_TPU_DSA_KPOOL_RAW_RING": "1",
            "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
        }
    )

    # Offload XLA all-reduce and reduce-scatter collectives to TPU v7x
    # SparseCore (in-place substitution preserves base.py's compile-cache flag
    # ordering and keeps gather offload off).
    libtpu_overrides = {
        "--xla_tpu_enable_sparse_core_collective_offload_all_reduce": "true",
        "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter": "true",
    }
    dvfs_p_state = os.environ.get("AGENTX_TPU_DVFS_P_STATE")
    if dvfs_p_state:
        libtpu_overrides["--xla_tpu_dvfs_p_state"] = dvfs_p_state
    for role_cfg in (prefill, decode):
        role_cfg["runtime_env"]["LIBTPU_INIT_ARGS"] = _set_libtpu_flags(
            role_cfg["runtime_env"].get("LIBTPU_INIT_ARGS", ""),
            libtpu_overrides,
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
