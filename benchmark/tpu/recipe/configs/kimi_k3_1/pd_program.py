"""Kimi-K3.1-Pro P/D on the megakernel programs (K3_PROGRAM): the prefill
program on one 2x2x4 tpu7x slice and the decode program on another (16 chips,
four hosts, tp32 each).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/pd_program.py:PREFILL_CONFIG   # prefill slice
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/pd_program.py:DECODE_CONFIG    # decode slice
    # node_rank / dist_init_addr come from TPU_WORKER_ID / TPU_WORKER_HOSTNAMES.

and front them with the P/D router (``sglang_router.launch_router
--pd-disaggregation --mini-lb``). Both engines take colocated_program.py's
model, DSpark draft, pre-shard, kernel and serving settings, and read its
environment variables. Raiden moves each request's KV pages (the 24 MLA pools
and the DSA index-key pools) and its slot's KDA state, which holds the draft's
context ring, from each prefill rank to the decode rank of the same TP index.

The prefill keeps the colocated prefix cache: a KDA checkpoint per page-aligned
chunk, and the prefix tails. The decode keeps none.
"""

from copy import deepcopy
from typing import Any

from benchmark.tpu.recipe.configs.base import pd_singlehost_role_configs
from benchmark.tpu.recipe.configs.kimi_k3_1.colocated_program import (
    CONFIG as COLOCATED_CONFIG,
)


def roles(colocated: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The Raiden prefill and decode configs of a K3_PROGRAM colocated config."""
    server = deepcopy(colocated)
    # Colocated scheduling only: decode steps between prefill batches, and a
    # prefill waiting for decoding requests.
    server["server_args"].pop("prefill_decode_interval", None)
    server["runtime_env"].pop("SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS", None)
    # The role settings every Raiden P/D recipe shares: ports, bootstrap and
    # transfer backend.
    prefill, decode = pd_singlehost_role_configs(server)
    running = decode["server_args"]["max_running_requests"]
    decode["server_args"].update(
        {
            # The decode program keeps each request's KDA state in its slot.
            "disable_radix_cache": True,
            # A KDA state slot per running request, and as many for requests
            # still arriving over the transfer.
            "max_mamba_cache_size": 2 * running,
            # The unified pools have no host copy and the programs resume no
            # request: a retracted request is aborted (503) for the client to
            # retry.
            "disaggregation_decode_retraction_backup": "none",
        }
    )
    # Prefix tails serve the prefill's cache.
    decode["runtime_env"]["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"] = "0"
    return prefill, decode


PREFILL_CONFIG, DECODE_CONFIG = roles(COLOCATED_CONFIG)
