"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=16 on 2x2x2 tpu7x.

Layout: DP16 + EP16 (no hicache), 2048-token per-rank prefill chunk with DP
prefill fused MoE, and decode-clean prefill flags (disabling prefill-only flags
that otherwise leak overhead into decode graphs).

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c16.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 DEP4):
- Prefill ext10k (c=16): 3.53 s wall (11,335 new / 113,347 total tok/s/card = 118.5% of GB300)
- Decode 90k (c=16, MTP depth 3, AL=2.67): 15.65 ms TPOT (255.6 tok/s/card = 81.1% of GB300)
- GSM8K-200 (real MTP acceptance, no SGLANG_SIMULATE_ACC_LEN): verified
"""

from benchmark.tpu.recipe.configs.glm_loop.coloc_common import build_coloc_base

CONFIG = build_coloc_base(
    ep_size=16,
    attn_dp_size=16,
    max_running_requests=32,
    compile_bs=[1, 2],
    compile_tokens=[1024, 2048],
    chunked_prefill_size=2048 * 16,
    mem_fraction_static=0.90,
    extra_runtime_env={
        "SGLANG_TPU_DP_GREEDY_LM_HEAD": "0",
        "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS": "1024",
        "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS": "0",
        "SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS": "0",
        "SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS": "64",
        # Keep decode graphs free of leaking prefill-only flags.
        "SGLANG_TPU_DSA_INDEX_KEY_GROUP_STORE": "0",
        "SGLANG_TPU_DSA_ROPE_GROUP_STORE": "0",
        "SGLANG_TPU_DSA_WINDOW_BAND": "0",
        "SGLANG_TPU_DSA_WINDOW_BAND_MERGE": "0",
        "SGLANG_TPU_DSA_INDEX_TAIL_QUERY": "0",
        "SGLANG_TPU_FP8_LINEAR_STASH_OWN_QUANT": "0",
        "SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_FP8": "0",
    },
)
