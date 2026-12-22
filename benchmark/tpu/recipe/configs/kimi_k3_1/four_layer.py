"""Kimi-K3.1's real weights cut to four decoder layers, on one 2x2x1 tpu7x host (tp8/ep8).

RadixArk/Kimi-K3.1-4layer-64experts keeps decoder layers 0-3 of Kimi-K3.1-Pro,
one of each block type: KDA + dense MLP (layer 0), KDA + MoE (layers 1-2) and
MLA with the DSA indexer + MoE (layer 3). It keeps the first 64 routed experts
(MXFP4) of each MoE layer, every non-decoder tensor (embeddings, LM head, vision
tower) and the tokenizer, byte for byte. Its generations are meaningless, but
its logits come from Kimi-K3.1's own weights, so the cached MLA pages, index
keys and KDA state a request reads decide its next tokens.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer.py

It serves on server.py's path (the sparse-MLA/DSA backend, fp8 MLA KV, the radix
cache, XGrammar, the kimi_k3 tool and reasoning parsers, server.py's decode
flags) at one host's size: up to 8 running requests of up to 16K tokens. The
DSA top-k (2048) lies below the longer prompts, so their decode attends a
selected subset of the context.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.server import CONFIG as K31_CONFIG

MODEL_PATH = "RadixArk/Kimi-K3.1-4layer-64experts"
MODEL_REVISION = "d117c70ac855c5f1be813981fa663e9d244fcf64"
# Decoder layer 3 (1-indexed 4) is the MLA layer with the DSA indexer.
MLA_LAYERS = [4]
KDA_LAYERS = [1, 2, 3]

CONCURRENCY = 8
PREFILL_TOKENS = 4096
CONTEXT_LENGTH = 16384
DECODE_BS = [1, 2, 4, CONCURRENCY]

CONFIG = deepcopy(K31_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": MODEL_PATH,
        "revision": MODEL_REVISION,
        # A v7x host has four chips and eight addressable TPU devices.
        "nnodes": 1,
        "tp_size": 8,
        "ep_size": 8,
        "context_length": CONTEXT_LENGTH,
        "max_running_requests": CONCURRENCY,
        "torch_compile_max_bs": CONCURRENCY,
        "tpu_compile_bs": DECODE_BS,
        "chunked_prefill_size": PREFILL_TOKENS,
        "max_prefill_tokens": PREFILL_TOKENS,
        "tpu_compile_tokens": [PREFILL_TOKENS],
        "max_total_tokens": 8 * CONTEXT_LENGTH,
        "mem_fraction_static": 0.5,
    }
)
CONFIG["runtime_env"].update(
    {
        # The two-level all-reduce splits a multi-host TP group by host.
        "SGLANG_TPU_ENABLE_TWOLEVEL_ALLREDUCE": "0",
        "SGLANG_TPU_TWOLEVEL_ALLREDUCE_SPLIT_BARRIER": None,
        # The model_path above, not a generic MODEL override.
        "MODEL": None,
    }
)
