"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=8 on 2x2x2 tpu7x.

Layout: DP8 x TP2 + EP16, 2048-token per-rank prefill chunk with DP prefill
fused MoE, plus DP decode unaligned padding (DP_NO_ATTN_TP_ALIGN=1) and
hidden-sliced all-gather (DP_GATHER_HIDDEN_AG=1).

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c8.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 DEP4):
- Prefill ext10k (c=8): 2.19 s wall (91,324 total tok/s/card = 101.7% of GB300)
- Decode 90k (c=8, MTP depth 3, AL=2.67): 12.88 ms TPOT (steady 12.84 ms, 155.3 tok/s/card = 81.2% of GB300)
- GSM8K-200 (real MTP acceptance, no SGLANG_SIMULATE_ACC_LEN): 0.945 accuracy, 0.000 invalid
"""

from benchmark.tpu.recipe.configs.glm_loop.coloc_common import build_coloc_base

CONFIG = build_coloc_base(
    ep_size=16,
    attn_dp_size=8,
    max_running_requests=16,
    compile_bs=[1, 2],
    compile_tokens=[1024, 2048],
    chunked_prefill_size=2048 * 8,
    mem_fraction_static=0.86,
    extra_runtime_env={
        "SGLANG_TPU_DP_GREEDY_LM_HEAD": "0",
        "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS": "1024",
        "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS": "0",
        "SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS": "0",
        "SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS": "64",
        "SGLANG_TPU_FUSED_MOE_DECODE_SCATTER_FOLD": "0",
        "SGLANG_TPU_DP_NO_ATTN_TP_ALIGN": "1",
        "SGLANG_TPU_DP_GATHER_HIDDEN_AG": "1",
    },
)
