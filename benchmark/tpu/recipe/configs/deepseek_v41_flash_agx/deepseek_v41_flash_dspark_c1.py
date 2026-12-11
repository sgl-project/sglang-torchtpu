"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 1: LAYOUT 2 (TP8 attention / attn_dp 1 / EP4 local MoE).

The c4 recipe (layout 2 with the full c4 runtime env, including the baked package, accept-in-writer and the Engram TP8
split), with the same numerics, sized for one request: one running request, decode bucket bs 1 only (no larger decode
buckets to warm up), torch.compile capped at bs 1. Prefill token buckets stay as at c4 (chunked prefill 2048).
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    CONFIG as _C4,
)

CONFIG = deepcopy(_C4)
CONFIG["server_args"].update(
    {
        "max_running_requests": 1,
        "tpu_compile_bs": [1],
        "torch_compile_max_bs": 1,
    }
)
# Host-side cuts (lean forward isolation, lean verify window, lean batch copy) and the top-k router choice; all
# bitwise (router ids, including forced ties, are unchanged).
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_LEAN_FORWARD_ISOLATION": "1",
        "SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW": "1",
        "SGLANG_TPU_LEAN_BATCH_COPY": "1",
        "SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE": "1",
    }
)
# Draft step-start rows built inside the draft program (bitwise).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_STEP_START_IN_DRAFT"] = "1"
# Prompt segment token cache: each text segment between the chat template's special tokens takes its token ids from
# an LRU keyed by the exact segment text, so a multi-turn request tokenizes only its new text (bitwise).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE"] = "1"
