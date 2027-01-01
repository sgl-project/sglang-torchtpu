"""GLM LoopLM (GLM-5.4) colocated single-server recipe for concurrency c=64 on 2x2x2 tpu7x.

Layout: DP16 + EP16 with 48 GiB Raiden hierarchical KV cache, 2048-token
per-rank prefill chunk, DP prefill fused MoE, and DP greedy LM head.

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/coloc_c64.py

Verified single-server colocated performance (2x2x2 tpu7x, ÷4 per-card vs GB300 DEP4):
- Prefill ext10k (c=64): 12.34 s wall (129,660 total tok/s/card = 135.5% of GB300)
- Decode 90k (c=64, MTP depth 3, AL=2.67): 24.94 ms TPOT (641.5 tok/s/card = 140.2% of GB300)
- GSM8K-200 (real MTP acceptance, no SGLANG_SIMULATE_ACC_LEN): verified
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_loop.coloc_c32 import CONFIG as _C32_CONFIG

CONFIG = deepcopy(_C32_CONFIG)
