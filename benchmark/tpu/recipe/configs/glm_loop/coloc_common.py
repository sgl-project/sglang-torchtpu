"""Shared builders for GLM LoopLM (GLM-5.4) colocated single-server 2x2x2 tpu7x recipes.

Each per-concurrency recipe (``coloc_c1.py``, ``coloc_c4.py``, ``coloc_c8.py``,
``coloc_c16.py``, ``coloc_c32.py``, ``coloc_c64.py``) builds a single colocated
server tuned for both long-context prefill (89,984-token cached prefix + 10,000
new tokens) and long-context decode (90k context, MTP depth 3 / 1 / 4) on a
2x2x2 tpu7x slice (8 chips / 16 TensorCores, 2 hosts).

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c<N>.py

By default MTP runs with real draft acceptance (for serving and GSM8K accuracy
verification). For GB300-aligned acceptance benchmarks (AL=2.67), export:

    SGLANG_SIMULATE_ACC_LEN=2.67 \\
    SGLANG_SIMULATE_ACC_METHOD=match-expected \\
    SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
"""

from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_loop.server_tp16 import (
    CONFIG as _TP16_BASE_CONFIG,
)

# Shared block-union FP8=3 + STK12 prefill defaults used across DP+EP recipes.
_DP_PREFILL_ENV: dict[str, str] = {
    "SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL": "0",
    "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": "0",
    "SGLANG_TPU_DSA_BLOCK_UNION_EMIT_TRANSPOSE": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_FP8": "3",
    "SGLANG_TPU_DSA_BLOCK_UNION_GATHER_FIRST": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_MEAN_PIECES": "14",
    "SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_SPLIT": "0.08,0.25,0.55",
    "SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_TILE_ROWS": "1",
    "SGLANG_TPU_DSA_BLOCK_UNION_TRIM": "1",
    "SGLANG_TPU_DSA_HEAD_MAJOR_ATTN": "1",
    "SGLANG_TPU_DSA_INDEX_KEY_GROUP_STORE": "1",
    "SGLANG_TPU_DSA_INDEX_MIXED_KV_PAGES": "32",
    "SGLANG_TPU_DSA_INDEX_MIXED_QUERIES": "256",
    "SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES": "1",
    "SGLANG_TPU_DSA_INDEX_QUERY_PREP": "1",
    "SGLANG_TPU_DSA_INDEX_TAIL_QUERY": "1",
    "SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA": "1",
    "SGLANG_TPU_DSA_INDEX_TOPK_CHUNK_TOKENS": "256",
    "SGLANG_TPU_DSA_MERGE_BANKS_LANE_DENSE": "1",
    "SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS": "1024",
    "SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS": "1024",
    "SGLANG_TPU_DSA_QUERY_PREP_HEAD_MAJOR": "1",
    "SGLANG_TPU_DSA_QUERY_PREP_KEY_FIRST": "1",
    "SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE": "1",
    "SGLANG_TPU_DSA_QUERY_PREP_TOKEN_MAJOR_OUT": "1",
    "SGLANG_TPU_DSA_ROPE_GROUP_STORE": "1",
    "SGLANG_TPU_DSA_STORE_WORD_ROWS": "1",
    "SGLANG_TPU_DSA_WINDOW_BAND": "1",
    "SGLANG_TPU_DSA_WINDOW_BAND_MERGE": "1",
    "SGLANG_TPU_FP8_LINEAR_PALLAS_GEMM_MIN_TOKENS": "1024",
    "SGLANG_TPU_FP8_LINEAR_PALLAS_QUANT_MIN_TOKENS": "1024",
    "SGLANG_TPU_FP8_LINEAR_STASH_OWN_QUANT": "1",
    "SGLANG_TPU_FUSED_EP_MOE_DISPATCH_INT4": "1",
    "SGLANG_TPU_FUSED_EP_MOE_EARLY_PUSH": "1",
    "SGLANG_TPU_FUSED_EP_MOE_FENCE_QUANTIZED_INPUT": "1",
    "SGLANG_TPU_FUSED_EP_MOE_ONE_COMMIT": "1",
    "SGLANG_TPU_FUSED_EP_MOE_PUSH_ROTATE": "1",
    "SGLANG_TPU_FUSED_EP_MOE_WEIGHT_RING": "1",
    "SGLANG_TPU_FUSED_EP_MOE_XHOST_FP4": "0",
    "SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_IN_GMM": "0",
    "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_COMBINE_SCALES": "1",
    "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_GATHER_DEVICE_ORDER": "1",
    "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_PREQUANT_ROWS": "1",
    "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_SHARED_IN_OP": "1",
    "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED": "replicated",
    "SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS": "1024",
    "SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_FP8": "1",
    "SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_MIN_TOKENS": "1024",
    "SGLANG_TPU_HICACHE_HOST_LOAD_INDICES": "1",
    "SGLANG_TPU_HOST_EXTEND_POSITIONS": "1",
    "SGLANG_TPU_SPLIT_MLA_KV_OFFLOAD": "1",
    # Decode speedups
    "SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD": "2048",
    "SGLANG_TPU_FUSED_MOE_DECODE_ALLOW_VERIFY": "1",
    "SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS": "256",
    "SGLANG_TPU_FUSED_MOE_DECODE_FAST_AR": "0",
    "SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL": "1",
    "SGLANG_TPU_FP8_LINEAR_SMALL_M_MAX_TOKENS": "64",
    "SGLANG_TPU_FP8_LINEAR_SMALL_M_PAD_N": "1",
    "SGLANG_TPU_RMSNORM_SMALL_M_MAX_ROWS": "64",
    "SGLANG_TPU_SCTOPK_COMPACT": "1",
    "SGLANG_TPU_SCTOPK_FLAT_SCORES": "1",
    "SGLANG_TPU_LOGITS_ONESHOT_GATHER": "1",
    "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": "1",
    "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
    "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
    "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": "1",
    "SGLANG_TPU_SPEC_REQUEST_FEATURES": "0",
    "SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS": "0",
    "SGLANG_TPU_DP_ATTN_SAMPLING_WARMUP": "1",
    "SGLANG_TPU_DP_IDLE_EXTEND_SPREAD_IDS": "1",
    "SGLANG_TPU_DRAFT_TARGET_PLACEMENT": "1",
    "SGLANG_TPU_DSA_DECODE_INDEX_STRIDE_SHARDS": "0",
    "SGLANG_TPU_DSA_STRIDED_MERGE_SC": "0",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
}


def _mtp_adaptive_config(num_steps: int = 3) -> str:
    """Write core's adaptive MTP config (``1:num_steps`` across all batch buckets)."""
    path = os.path.join(
        tempfile.gettempdir(), f"glm_loop_coloc_mtp_adaptive_1-{num_steps}.json"
    )
    with open(path, "w") as f:
        json.dump({"1": {"candidate_steps": [num_steps]}}, f)
    return path


def _drop_rs_offload_false(libtpu_args: str) -> str:
    """Allow SparseCore reduce-scatter offload when SP prefill is enabled."""
    return " ".join(
        flag
        for flag in libtpu_args.split()
        if flag
        != "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
    )


def build_coloc_base(
    *,
    ep_size: int,
    max_running_requests: int,
    compile_bs: list[int],
    compile_tokens: list[int],
    chunked_prefill_size: int,
    mem_fraction_static: float,
    attn_dp_size: int = 1,
    mtp_steps: int = 3,
    mtp_index_share: bool = False,
    max_total_tokens: int | None = None,
    enable_sp: bool = False,
    extra_server_args: dict | None = None,
    extra_runtime_env: dict[str, str] | None = None,
    use_dp_prefill_defaults: bool = True,
) -> dict:
    """Build a self-contained colocated GLM LoopLM 2x2x2 server config."""
    config = deepcopy(_TP16_BASE_CONFIG)
    args = config["server_args"]
    env = config["runtime_env"]

    context_length = int(os.environ.get("GLM_LOOP_CONTEXT_LEN", "101376"))
    max_position = int(os.environ.get("GLM_LOOP_MAX_POSITION", "262144"))
    per_rank_bs = max(compile_bs)

    overrides = json.loads(args.get("json_model_override_args") or "{}")
    text_override = dict(overrides.get("text_config", {}))
    overrides["max_position_embeddings"] = max_position
    text_override["max_position_embeddings"] = max_position
    if mtp_index_share:
        overrides["index_share_for_mtp_iteration"] = True
        text_override["index_share_for_mtp_iteration"] = True
    overrides["text_config"] = text_override

    args.update(
        {
            "nnodes": 2,
            "tp_size": 16,
            "ep_size": ep_size,
            "context_length": context_length,
            "max_running_requests": max_running_requests,
            "torch_compile_max_bs": per_rank_bs,
            "tpu_compile_bs": compile_bs,
            "chunked_prefill_size": chunked_prefill_size,
            "max_prefill_tokens": chunked_prefill_size,
            "tpu_compile_tokens": compile_tokens,
            "mem_fraction_static": float(
                os.environ.get("GLM_LOOP_MEM_FRACTION", str(mem_fraction_static))
            ),
            "disable_radix_cache": False,
            "moe_runner_backend": "pallas_tpu_fused_decode",
            "json_model_override_args": json.dumps(overrides),
            # MTP linear NEXTN draft (depth 3 / topk 1 / 4 draft tokens).
            "speculative_algorithm": "NEXTN",
            "speculative_draft_model_path": args["model_path"],
            "speculative_eagle_topk": 1,
            "speculative_num_steps": mtp_steps,
            "speculative_num_draft_tokens": mtp_steps + 1,
            "speculative_adaptive": True,
            "speculative_adaptive_config": _mtp_adaptive_config(mtp_steps),
            "gc_threshold": [50000, 100, 100],
        }
    )
    if attn_dp_size > 1:
        args.update(
            {
                "attn_dp_size": attn_dp_size,
                "enable_dp_lm_head": True,
                "load_balance_method": "round_robin",
                "enable_prefill_delayer": True,
            }
        )
    if max_total_tokens is not None:
        args["max_total_tokens"] = int(
            os.environ.get("GLM_LOOP_MAX_TOTAL_TOKENS", str(max_total_tokens))
        )
    if extra_server_args:
        args.update(extra_server_args)

    env.update(
        {
            "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
            "SGLANG_TPU_SPEC_REQUEST_FEATURES": "0",
            "SGLANG_SPEC_TP_SYNC": "rng",
            "SGLANG_SET_CPU_AFFINITY": "1",
            "SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS": "0",
            "SGLANG_TPU_RELEASE_CHECKPOINT_PAGE_CACHE": "0",
            "SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S": "2400",
        }
    )
    if use_dp_prefill_defaults:
        env.update(_DP_PREFILL_ENV)
    if enable_sp:
        env["LIBTPU_INIT_ARGS"] = _drop_rs_offload_false(env["LIBTPU_INIT_ARGS"])
    if extra_runtime_env:
        env.update(extra_runtime_env)

    return config
