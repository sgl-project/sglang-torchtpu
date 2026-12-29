"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=4 on 2x2x2 tpu7x.

Layout: DP4 x TP4 + EP16, 5120-token per-rank prefill chunk with sequence-parallel
prefill over attn_tp=4 (SP4) + GlmLoopFusedMoe (replicated shared experts), plus
DP decode unaligned padding (DP_NO_ATTN_TP_ALIGN=1) and hidden-sliced all-gather
(DP_GATHER_HIDDEN_AG=1).

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c4.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 DEP4):
- Prefill ext10k (c=4): 1.50 s wall (66,667 total tok/s/card = 85.5% of GB300)
- Decode 90k (c=4, MTP depth 3, AL=2.67): 10.10-10.20 ms TPOT (98.0-99.0 tok/s/card = 86.5-87.4% of GB300)
- GSM8K-200 (real MTP acceptance, no SGLANG_SIMULATE_ACC_LEN): 0.935 accuracy, 0.000 invalid
"""

from benchmark.tpu.recipe.configs.glm_loop.coloc_common import build_coloc_base

CONFIG = build_coloc_base(
    ep_size=16,
    attn_dp_size=4,
    max_running_requests=8,
    compile_bs=[1, 2],
    compile_tokens=[1024, 5120],
    chunked_prefill_size=5120 * 4,
    mem_fraction_static=0.80,
    enable_sp=True,
    extra_runtime_env={
        # Sequence-parallel prefill over attn_tp=4 + GlmLoopFusedMoe:
        # - switches o_proj all_reduce(4) -> SparseCore reduce_scatter(4)
        # - eliminates post-MoE all_gather(4)
        # - cuts norms, qkv_a_proj, index_k_proj by 4x (1280 rows/rank vs 5120)
        "SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS": "1024",
        "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS": "1024",
        "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED": "replicated",
        "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS": "0",
        "SGLANG_TPU_DP_GREEDY_LM_HEAD": "0",
        "SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS": "64",
        "SGLANG_TPU_DP_NO_ATTN_TP_ALIGN": "1",
        "SGLANG_TPU_DP_GATHER_HIDDEN_AG": "1",
    },
)
