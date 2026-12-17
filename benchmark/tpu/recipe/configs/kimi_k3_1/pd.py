"""Kimi-K3.1 Raiden P/D: one 2x2x4 tpu7x slice (16 chips, four hosts, tp32/ep8) per engine.

Each engine serves kimi_k3_1/server.py (the native path: sparse-MLA/DSA backend,
fp8 MLA KV) on its own slice; launch the matching config on every host of that
slice:

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/pd.py:PREFILL_CONFIG   # prefill slice
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/pd.py:DECODE_CONFIG    # decode slice
    # node_rank / dist_init_addr come from TPU_WORKER_ID / TPU_WORKER_HOSTNAMES.

and front them with the P/D router (``sglang_router.launch_router
--pd-disaggregation --mini-lb``). At equal attention TP, Raiden pulls each
request's sparse-MLA pages, which hold the latent NoPE and RoPE caches and the
DSA index keys of all 24 MLA layers, together with its KDA conv / recurrent
state. Every attention-TP rank holds whole pages, so each decode rank pulls
from the prefill rank of the same TP index.

The prefill keeps server.py's prefix cache, so a later turn of a conversation
prefills only its new tokens; the decode keeps none.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import pd_singlehost_role_configs
from benchmark.tpu.recipe.configs.kimi_k3_1.server import CONFIG as K31_SERVER_CONFIG

_SERVER = deepcopy(K31_SERVER_CONFIG)
# The sampler every TPU P/D gate pins; greedy picks the argmax either way.
_SERVER["server_args"]["sampling_backend"] = "pytorch"
# Log any XLA compile while serving.
_SERVER["runtime_env"]["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"

# The role settings every Raiden P/D recipe shares (ports, bootstrap, backend);
# nnodes from server.py makes each engine span its slice. A disaggregated
# engine's warmup request needs its peer and the router, and server.py already
# skips it.
PREFILL_CONFIG, DECODE_CONFIG = pd_singlehost_role_configs(_SERVER)
DECODE_CONFIG["server_args"].update(
    {
        # The P/D decode keeps no prefix cache.
        "disable_radix_cache": True,
        # The split sparse-MLA pool and the KDA state pool have no host copy, so
        # decode retraction cannot back a request up; it aborts it (503) for the
        # client to retry.
        "disaggregation_decode_retraction_backup": "none",
    }
)
