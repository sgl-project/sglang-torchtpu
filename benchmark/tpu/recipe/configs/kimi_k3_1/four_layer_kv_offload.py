"""four_layer.py with the host KV tier (HiCache over Raiden), sized for the KV-offload probe.

The device pool holds four of the probe's 4096-token prompts, so the next ones
evict it; the host tier, three times the device pool, keeps every evicted page
and the KDA state cached with it.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_kv_offload.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer import CONFIG as FOUR_LAYER

CONTEXT_LENGTH = 8192
# The probe reads these back.
DEVICE_POOL_TOKENS = 16384
HICACHE_RATIO = 3.0

CONFIG = deepcopy(FOUR_LAYER)
CONFIG["server_args"].update(
    {
        "context_length": CONTEXT_LENGTH,
        "max_total_tokens": DEVICE_POOL_TOKENS,
        "enable_hierarchical_cache": True,
        # TPU GDN/KDA prefix caching offloads state to host only over a DMA
        # engine; the split sparse-MLA pool and the KDA pool both register their
        # page-major tensors with it.
        "hicache_io_backend": "raiden",
        "hicache_mem_layout": "page_first_fused",
        "hicache_ratio": HICACHE_RATIO,
        # Back up each prefix before eviction, so the probe measures a reload
        # rather than a recompute.
        "hicache_write_policy": "write_through",
        # A KDA state at every prefill chunk and every page of decode, so the
        # probe's immediate re-send and each decode tail's last page are in the
        # tree: level 2 keeps a state only at branching points and request ends,
        # and decode tracks one every 256 tokens.
        "hybrid_cache_checkpoints_level": 3,
        "mamba_track_interval": 128,
    }
)
