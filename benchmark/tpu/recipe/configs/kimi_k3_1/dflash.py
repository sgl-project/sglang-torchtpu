"""Kimi-K3.1 + DFlash speculative decoding on four tpu7x hosts, 1-64 agents.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/dflash.py [--concurrency N]

server.py plus the RadixArk/Kimi-K3.1-Dflash2-Preview draft on the experimental
TPU spec worker with the cookbook's DFlash flags, sized for N running requests
(16 without --concurrency). Decode buckets are the powers of two below N, and N.
The verify block per request (proposals + the anchor) follows the GPU cookbook:
8 tokens at 1-4 agents, 6 below 16 and 5 from 16; a verify runs N x block rows.

Memory per rank at TP32:
- KV: the 5-layer MLA draft is served as MHA (3 heads, K and V padded to 256
  lanes, bf16), 15,360 B per position. Its layers attend the last 1024
  positions, so each request row keeps a ring of 1280 positions
  (SGLANG_TPU_DFLASH_DRAFT_KV_RING), charged to the KV budget: 0.31 GiB at 16
  agents and 1.19 GiB at 64, leaving ~516K and ~473K target tokens of the
  native server's ~532K (a draft slot per target token leaves ~310K).
- KDA: the state pool keeps one fp32 state per verify row of every request slot,
  (N + 1) x block rows of 13.85 MiB (69 KDA layers): 85 rows (1.15 GiB) at 16
  agents, 325 (4.4 GiB) at 64. Auto sizing reserves them while N is at most a
  third of the KDA slots.

The spec worker answers a request asking for logprobs, a grammar (tool calls,
response_format), a penalty, min_new_tokens or logit_bias with a 400; serve
those on server.py.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.server import CONFIG as SERVER_CONFIG

CONCURRENCY = 16
MAX_CONCURRENCY = 64
DRAFT = "RadixArk/Kimi-K3.1-Dflash2-Preview"


def draft_tokens(concurrency: int) -> int:
    """Verify rows per request at this concurrency, as the GPU cookbook picks."""
    return 8 if concurrency <= 4 else 6 if concurrency < 16 else 5


def with_dflash(config, concurrency: int, *, draft=DRAFT, block=None) -> dict:
    """A copy of config serving DFlash to up to `concurrency` requests at a time."""
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency {concurrency} is outside 1..{MAX_CONCURRENCY}")
    buckets = [1 << i for i in range(concurrency.bit_length()) if 1 << i < concurrency]
    config = deepcopy(config)
    config["server_args"].update(
        {
            "max_running_requests": concurrency,
            "torch_compile_max_bs": concurrency,
            "tpu_compile_bs": buckets + [concurrency],
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": draft,
            "speculative_num_draft_tokens": block or draft_tokens(concurrency),
            # The server expands the MLA draft's latent and serves it as MHA.
            "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
            "speculative_draft_kv_cache_dtype": "bf16",
        }
    )
    config["runtime_env"].update(
        {
            "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
            "SGLANG_RAGGED_VERIFY_MODE": "static",
            "SGLANG_SPEC_TP_SYNC": "rng",
            # Shards the draft's context projection over TP (gathered output).
            "SGLANG_DFLASH_COLUMN_PARALLEL_FC": "1",
            # The draft KV in a per-request ring (every draft layer slides).
            "SGLANG_TPU_DFLASH_DRAFT_KV_RING": "1",
        }
    )
    if config["server_args"].get("enable_hierarchical_cache"):
        # A host KV tier frees pages behind the KV free fence, which DFlash
        # retires through the async copy worker's draft-tail copy
        # (sglang_tpu/kv_free_fence.py); the server recipe turns the worker off.
        config["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"] = "1"
    if config["server_args"].get("dcp_size", 1) > 1:
        # Under decode context parallelism the TPU platform serves DFlash only
        # with target verify on the sparse MLA DCP forward, behind this switch.
        config["runtime_env"]["SGLANG_TPU_DCP_SPEC_VERIFY"] = "1"
    return config


def get_config(concurrency: int) -> dict:
    return with_dflash(SERVER_CONFIG, concurrency)


CONFIG = get_config(CONCURRENCY)
