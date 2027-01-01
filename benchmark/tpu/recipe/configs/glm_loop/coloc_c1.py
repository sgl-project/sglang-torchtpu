"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=1 on 2x2x2 tpu7x.

Layout: TP16 + EP1, 10240-token prefill chunk with sequence-parallel prefill
over all 16 ranks (SP16), u32 SparseCore MoE combine (U32_COMBINE=1), local FP8
FFN prequant + packed all-gather (SP_FP8_FFN_AG=1), token-split fused query
(TOKEN_SPLIT_FUSED_QUERY=1), replicated-weight local attention
(SP_LOCAL_ATTN=1), unused decode input pruning (PRUNE_UNUSED_INPUTS=1),
262144-token KV pool (preserves default VMEM weight prefetching), two-level AR
for M<=4 verify, and 24 MiB decode MLA VMEM cap.

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c1.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 TP4):
- Prefill ext10k (c=1): 0.660 s TTFT (3,788 new / 37,875 total tok/s/card = 89.7% of GB300)
- Decode 90k (c=1, MTP depth 3, AL=2.67): 4.42 ms TPOT (56.6 tok/s/card = 88.0% of GB300; i=2: 4.52 ms / 86.0%)
"""

import os

from benchmark.tpu.recipe.configs.glm_loop.coloc_common import build_coloc_base

_ENABLE_PREFILL_OPTS = os.environ.get("GLM_LOOP_C1_PREFILL_OPTS", "1") == "1"
_ENABLE_LOCAL_ATTN = (
    _ENABLE_PREFILL_OPTS and os.environ.get("GLM_LOOP_C1_LOCAL_ATTN", "1") == "1"
)

CONFIG = build_coloc_base(
    ep_size=1,
    attn_dp_size=1,
    max_running_requests=2,
    compile_bs=[1, 2],
    compile_tokens=[1024, 2048, 4096, 10240],
    chunked_prefill_size=10240,
    mem_fraction_static=0.88,
    max_total_tokens=262144,
    mtp_steps=3,
    mtp_index_share=True,
    enable_sp=True,
    use_dp_prefill_defaults=False,
    extra_runtime_env={
        # Sequence-parallel prefill over TP16 + token-split attention.
        "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": "1",
        "SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A": "1",
        "SGLANG_TPU_DSA_GATHER_AHEAD": "1",
        # c=1 kernel optimizations (all env-gated).
        "SGLANG_TPU_FUSED_MOE_U32_COMBINE": "1" if _ENABLE_PREFILL_OPTS else "0",
        "SGLANG_TPU_PREFILL_SP_FP8_FFN_AG": "1" if _ENABLE_PREFILL_OPTS else "0",
        "SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY": "1" if _ENABLE_PREFILL_OPTS else "0",
        "SGLANG_TPU_PREFILL_SP_LOCAL_ATTN": "1" if _ENABLE_LOCAL_ATTN else "0",
        "SGLANG_TPU_GLM_LOOP_PRUNE_UNUSED_INPUTS": "1" if _ENABLE_LOCAL_ATTN else "0",
        # Decode kernels + host fast paths.
        "SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS": "64",
        "SGLANG_TPU_DSA_DECODE_INDEX_STRIDE_SHARDS": "16",
        "SGLANG_TPU_DSA_DECODE_VMEM_LIMIT_MB": "24",
        "SGLANG_TPU_TWOLEVEL_ALLREDUCE_SPLIT_BARRIER": "1",
        "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": "1",
        "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
        "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
        "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": "1",
        "SGLANG_TPU_LOGITS_ONESHOT_GATHER": "1",
        "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
        # Strictly prefill-only block-union flags.
        "SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL": "0",
        "SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT": "0",
    },
)
