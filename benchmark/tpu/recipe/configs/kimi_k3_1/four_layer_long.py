"""four_layer.py at Kimi-K3.1's full context: one 2x2x1 tpu7x host, requests of up to 1M tokens.

The same model and serving path as four_layer.py (the sparse-MLA/DSA backend,
fp8 MLA KV, the radix cache, the DSA indexer token split), sized for two
running requests of up to max_position_embeddings (1,048,576) tokens.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_long.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer import CONFIG as FOUR_LAYER
from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer import PREFILL_TOKENS

# Kimi-K3.1's max_position_embeddings.
CONTEXT_LENGTH = 1048576
CONCURRENCY = 2

CONFIG = deepcopy(FOUR_LAYER)
CONFIG["server_args"].update(
    {
        "context_length": CONTEXT_LENGTH,
        "max_running_requests": CONCURRENCY,
        "torch_compile_max_bs": CONCURRENCY,
        "tpu_compile_bs": [1, CONCURRENCY],
        "max_total_tokens": CONCURRENCY * CONTEXT_LENGTH + PREFILL_TOKENS,
    }
)
