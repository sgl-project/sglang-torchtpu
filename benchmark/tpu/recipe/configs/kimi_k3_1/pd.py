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
from typing import Any

from benchmark.tpu.recipe.configs.base import pd_singlehost_role_configs
from benchmark.tpu.recipe.configs.kimi_k3_1.server import CONFIG as K31_SERVER_CONFIG


def roles(server: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The Raiden prefill and decode configs of a Kimi-K3.1 server config.

    Both engines keep the server's model, layout, kernels and sizing; its
    nnodes makes each engine span its own slice.
    """
    server = deepcopy(server)
    server["server_args"].update(
        {
            # The sampler every TPU P/D gate pins; greedy picks the argmax
            # either way.
            "sampling_backend": "pytorch",
            # A disaggregated engine's warmup request needs its peer and the
            # router.
            "skip_server_warmup": True,
        }
    )
    # Log any XLA compile while serving.
    server["runtime_env"]["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"
    # The role settings every Raiden P/D recipe shares: ports, bootstrap and
    # transfer backend.
    prefill, decode = pd_singlehost_role_configs(server)
    decode["server_args"].update(
        {
            # The P/D decode keeps no prefix cache.
            "disable_radix_cache": True,
            # The split sparse-MLA pool and the KDA state pool have no host
            # copy, so decode retraction cannot back a request up; it aborts it
            # (503) for the client to retry.
            "disaggregation_decode_retraction_backup": "none",
        }
    )
    if decode["server_args"].get("speculative_algorithm"):
        # Under overlap scheduling the decode frees KV pages through the KV
        # free fence, which covers the spec worker's draft KV writes once the
        # result copy also copies the step's draft tail.
        decode["runtime_env"]["SGLANG_TPU_ASYNC_COPY_WORKER"] = "1"
        if decode["runtime_env"].get("SGLANG_TPU_DFLASH_DRAFT_KV_RING") == "1":
            # The draft KV ring keeps rows by request, which the KV transfer does
            # not carry: the prefill ships the draft's target hidden rows, from
            # which the decode builds each request's ring.
            for role in (prefill, decode):
                role["runtime_env"]["SGLANG_TPU_PD_DECODE_DRAFT_PREFILL"] = "1"
    return prefill, decode


PREFILL_CONFIG, DECODE_CONFIG = roles(K31_SERVER_CONFIG)
