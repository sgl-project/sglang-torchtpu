"""GLM-5.3-Flash Raiden P/D with the MTP head on decode: one tpu7x host
(tp8) per engine.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/pd.py:PREFILL_CONFIG   # prefill host
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/pd.py:DECODE_CONFIG    # decode host

and front them with the P/D router (``sglang_router.launch_router
--pd-disaggregation --mini-lb``). At equal attention TP, Raiden pulls each
request's sparse-MLA pages (target and MTP layers) and its KDA conv /
recurrent state; the aux blob carries the draft's hidden seed and, with MTP
index sharing (mtp.py's default; GLM_FLASH_MTP_INDEX_SHARE=0 turns it off on
both engines), the draft's DSA top-k at the last prompt row.

roles() also builds either engine with attention DP: eight workers of
attention TP 1 on the same host.

PREFILL_CONFIG keeps a prefix cache whose KDA states live only in the HiCache
host pool, so a later turn of a conversation prefills only its new tokens; the
decode keeps none, and roles() builds both engines without one.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import (
    PD_SINGLEHOST_GROUP,
    pd_singlehost_role_configs,
)
from benchmark.tpu.recipe.configs.glm_5_3_flash.mtp import CONFIG as MTP_CONFIG
from benchmark.tpu.recipe.configs.glm_5_3_flash.server import HICACHE_ARGS

_SERVER = deepcopy(MTP_CONFIG)
_args = _SERVER["server_args"]
for _key in HICACHE_ARGS:
    _args.pop(_key, None)
# No prefix cache in roles(): the P/D decode never keeps one, and with KDA
# snapshot slots on the device (extra_buffer) a prefill's running requests are
# capped at a fifth of max_mamba_cache_size. PREFILL_CONFIG adds a host-only one.
_args["disable_radix_cache"] = True
_args.pop("mamba_radix_cache_strategy", None)
_args.update(
    {
        # The sampler every TPU P/D gate pins; greedy picks the argmax either way.
        "sampling_backend": "pytorch",
        # A disaggregated engine's warmup request needs its peer and the router.
        "skip_server_warmup": True,
    }
)
# Log any XLA compile while serving.
_SERVER["runtime_env"]["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"

GROUP = deepcopy(PD_SINGLEHOST_GROUP)
# Attention DP over the host's eight chips. The MTP draft shares the target's
# lm_head and runs in a worker's attention-TP group, so the head follows it.
# Attention DP compiles through the whole-model fallback; the direct tracer is
# not validated on it, so it keeps the Dynamo tracer it was brought up on.
_ATTN_DP = {
    "dp_size": 8,
    "enable_dp_attention": True,
    "enable_dp_lm_head": True,
    "tpu_compile_tracer": "dynamo",
}


def roles(*, prefill_dp: bool = False, decode_dp: bool = False):
    """(PREFILL_CONFIG, DECODE_CONFIG), each tp8 or with attention DP."""
    if prefill_dp and not decode_dp:
        raise ValueError(
            "prefill_dp=True with decode_dp=False is not supported: Raiden pool "
            "transfer requires prefill attention TP > 1 or PP > 1"
        )
    prefill, decode = pd_singlehost_role_configs(_SERVER)
    # The split MLA pools (target and draft) and the KDA state pool have no host
    # copy, so decode retraction cannot back a request up; it aborts it instead.
    decode["server_args"]["disaggregation_decode_retraction_backup"] = "none"
    for role, attn_dp in ((prefill, prefill_dp), (decode, decode_dp)):
        if attn_dp:
            role["server_args"].update(_ATTN_DP)
    if prefill_dp != decode_dp:
        # Attention TP differs, so the request moves as a pool transfer.
        for role in (prefill, decode):
            role["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"] = "1"
    return prefill, decode


# Cap on the pool with_prefix_cache derives: the largest this TP8 prefill has run
# with on tpu7x. With 67 state slots it left 18.3 GB of a TensorCore's 94.7 GB HBM
# for programs; each further slot takes 18 MB.
PREFILL_MAX_TOTAL_TOKENS = 2_977_152


def with_prefix_cache(prefill):
    """Give a TP8 prefill role the host-only prefix cache, sized for its
    max_running_requests and context_length."""
    args = prefill["server_args"]
    # A running request holds 3 state slots (live + 2 ping-pong snapshots). The other
    # 64 (server.py's headroom) cover Raiden sends still holding slots.
    state_slots = 3 * args["max_running_requests"] + 64
    # A hit needs a state, each prompt leaves one, and they live in the host pool:
    # hicache_ratio x state_slots. One full context per state is all the KV a hit can
    # reach. At 134 x 10,240 tokens, per tpu7x TensorCore (94.7 GB HBM): 15.3 GB target
    # and 1.4 GB draft KV, 39.0 GB weights, 1.2 GB states, 37.8 GB left for programs;
    # on the host, all 8 ranks: 152 GB KV (hicache_ratio x the device pool, so half
    # of it is out of reach) and 21 GB states.
    max_total_tokens = min(
        HICACHE_ARGS["hicache_ratio"] * state_slots * args["context_length"],
        PREFILL_MAX_TOTAL_TOKENS,
    )
    args.update(HICACHE_ARGS)
    args.update(
        {
            "disable_radix_cache": False,
            "mamba_radix_cache_strategy": "extra_buffer",
            # A P/D prefill publishes the state at the end of the prompt, where
            # the next turn branches off.
            "hybrid_cache_checkpoints_level": 2,
            "max_mamba_cache_size": state_slots,
            "max_total_tokens": max_total_tokens,
        }
    )
    prefill["runtime_env"]["SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT"] = "1"
    return prefill


PREFILL_CONFIG, DECODE_CONFIG = roles()
PREFILL_CONFIG = with_prefix_cache(PREFILL_CONFIG)
