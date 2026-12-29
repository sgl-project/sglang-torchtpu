"""GLM LoopLM tp16 with the page-sharded latent cache (server_tp16_kvshard.py) and
its MTP head as a linear NEXTN draft (server_tp16_mtp.py).

The draft's own latent cache is sharded the same way: the pool reads one shard
count for every layer, so the draft costs 40 + 256 B/token/rank instead of 896.

Text only by default (--language-model-only). GLM_LOOP_VISION=1 serves image and
video input (server.py with_vision): the ViT compiles once per
GLM_LOOP_VIT_PATCH_BUCKETS patch bucket at startup, every prefill enters the
compiled forward as input_embeds and every graph takes 3-D MRoPE positions. It
also lowers the loop prefix stash to 8192 MiB (GLM_LOOP_PREFIX_STASH_MIB
overrides) so warmup ends without a program-load OOM.

    GLM_LOOP_CONTEXT_LEN=92160 MODEL_PATH=<checkpoint> \\
        python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server_tp16_kvshard_mtp.py
"""

import os

from benchmark.tpu.recipe.configs.glm_loop.server import with_vision
from benchmark.tpu.recipe.configs.glm_loop.server_tp16_kvshard import (
    CONFIG as _KVSHARD_CONFIG,
)
from benchmark.tpu.recipe.configs.glm_loop.server_tp16_mtp import with_mtp

CONFIG = with_mtp(_KVSHARD_CONFIG)
if os.environ.get("GLM_LOOP_VISION", "0") == "1":
    CONFIG = with_vision(CONFIG)
