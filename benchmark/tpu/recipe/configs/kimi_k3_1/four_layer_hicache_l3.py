"""four_layer_kv_offload.py with an L3 tier: HiCache file storage behind the host tier.

Write-through backs every cached page up from host to files: the sparse-MLA
pages (latent and DSA index keys) and the KDA conv and recurrent state cached
with them. A device and host miss prefetches the prefix back from the files,
also after a restart on the same directory.

    SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/path/to/l3 \\
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_hicache_l3.py

Without SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR the files go to /tmp/hicache.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_kv_offload import (
    CONFIG as KV_OFFLOAD,
)

CONFIG = deepcopy(KV_OFFLOAD)
CONFIG["server_args"].update(
    {
        "hicache_storage_backend": "file",
        # A request waits for its whole storage hit, so a restored prefix is
        # served in full rather than as far as a timeout allowed.
        "hicache_storage_prefetch_policy": "wait_complete",
        # sglang:cached_tokens_total{cache_source="storage"}, backuped and
        # prefetched token counters.
        "enable_metrics": True,
    }
)
