"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=32 on 2x2x2 tpu7x.

Layout: DP16 + EP16 with 48 GiB Raiden hierarchical KV cache, 2048-token
per-rank prefill chunk, DP prefill fused MoE, and DP greedy LM head.
Shares the same server architecture as ``coloc_c64.py`` (max_running=64).

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c32.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 DEP4):
- Prefill ext10k (c=32): 6.12 s wall (130,719 total tok/s/card = 133.6% of GB300)
- Decode 90k (c=32, MTP depth 3, AL=2.67): 17.79 ms TPOT (449.7 tok/s/card = 88.6% of GB300)
- GSM8K-200 (real MTP acceptance, no SGLANG_SIMULATE_ACC_LEN): verified
"""

from benchmark.tpu.recipe.configs.glm_loop.coloc_common import build_coloc_base

CONFIG = build_coloc_base(
    ep_size=16,
    attn_dp_size=16,
    max_running_requests=64,
    compile_bs=[1, 2, 4],
    compile_tokens=[1024, 2048],
    chunked_prefill_size=2048 * 16,
    mem_fraction_static=0.90,
    extra_server_args={
        "enable_hierarchical_cache": True,
        "hicache_io_backend": "raiden",
        "hicache_mem_layout": "page_first_fused",
        "hicache_size": 48,
        "hicache_write_policy": "write_through",
        "moe_dense_tp_size": 1,
    },
    extra_runtime_env={
        "SGLANG_TPU_DP_GREEDY_LM_HEAD": "1",
        "SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS": "1024",
    },
)
