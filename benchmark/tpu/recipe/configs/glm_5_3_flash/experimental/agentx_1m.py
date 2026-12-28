"""AgentX (SemiAnalysis cc-traces) at the model's full 1M context, tp8 on one tpu7x host,
one server config per client concurrency.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_5_3_flash/experimental/agentx_1m.py --concurrency 16

(AGENTX_CONC=16 without --concurrency builds the same config.)

Then `agentx profile --concurrency 16 --public-dataset semianalysis_cc_traces_weka_062126
--benchmark-duration 3600 ...` against port 30000.

MTP acceptance is simulated at InferenceX's golden accept length for the draft length
(glm-5.3-flash__mtp__native__default-default.yaml, thinking_on), so draft lengths compare
on speed only. The golden AL is not a knob.

The decode megakernel runs at concurrencies <= AGENTX_MK_MAX_CONC (default 0: off).
It needs EP1.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_5_3_flash.mtp import CONFIG as MTP_CONFIG

CONTEXT_LENGTH = int(os.environ.get("AGENTX_CTX", 1048576))
PAGE_SIZE = 128
CHUNK_SIZE = 4096
EP_SIZE = int(os.environ.get("AGENTX_EP", 1))
DCP_SIZE = int(os.environ.get("AGENTX_DCP", 8))
# Concurrencies up to this threshold run with the decode megakernel, the rest without.
MK_MAX_CONC = int(os.environ.get("AGENTX_MK_MAX_CONC", 0))
# With context-parallel DSA (#2139) the kernel covers the whole 1M context.
MEGAKERNEL_MAX_LEN = int(os.environ.get("AGENTX_MK_MAX_LEN", CONTEXT_LENGTH))

# InferenceX golden accept length per NextN draft length.
GOLDEN_AL = {1: 1.86, 2: 2.52, 3: 3.00, 4: 3.35, 5: 3.60, 6: 3.79, 7: 3.93, 8: 3.99}


# Tuned best knobs per point, keyed by the largest client concurrency the row serves
# (the last row also serves beyond): running requests, KDA state slots, host-tier ratio,
# prefill/decode interval, scattered prefill input, and the NextN draft length at EP1 / EP8.
#        conc: (mr, slots, ratio, pdi, scattered, nextn_ep1, nextn_ep8)
_POINTS = {
    1: (2, 74, 2.0, 16, False, 7, 7),
    2: (2, 74, 2.0, 16, False, 5, 5),
    4: (4, 384, 2.0, 16, False, 4, 6),
    8: (8, 800, 1.5, 16, True, 3, 5),
    16: (12, 1400, 1.7, 16, True, 3, 3),
    32: (32, 1400, 2.0, 0, True, 3, 3),
}


def _decode_buckets(mr):
    # Every batch size up to 16, then steps of 4.
    if mr <= 16:
        return list(range(1, mr + 1))
    return [1, 2, 4, 8, *range(12, mr + 1, 4)]


def get_config(concurrency):
    cap = next((c for c in sorted(_POINTS) if concurrency <= c), max(_POINTS))
    mr, slots, ratio, pdi, scattered, nextn_ep1, nextn_ep8 = _POINTS[cap]
    nextn = int(
        os.environ.get("AGENTX_NEXTN", nextn_ep1 if EP_SIZE == 1 else nextn_ep8)
    )
    megakernel = concurrency <= MK_MAX_CONC
    if megakernel and EP_SIZE != 1:
        raise ValueError("the decode megakernel needs EP1 (AGENTX_EP=1)")

    config = deepcopy(MTP_CONFIG)
    sa = config["server_args"]
    sa.update(
        {
            "served_model_name": "zai-org/GLM-5.3-Flash",
            "reasoning_parser": "glm45",
            "tool_call_parser": "glm47",
            "ep_size": EP_SIZE,
            "context_length": CONTEXT_LENGTH,
            "page_size": PAGE_SIZE,
            "max_running_requests": mr,
            "torch_compile_max_bs": mr,
            "tpu_compile_bs": _decode_buckets(mr),
            "chunked_prefill_size": CHUNK_SIZE,
            "max_prefill_tokens": CHUNK_SIZE,
            "tpu_compile_tokens": [1024, 2048, 3072, 4096],
            "tpu_compile_tracer": "direct",  # trace graphs from the module, not through Dynamo
            # SPMD compile (one rank compiles, the rest receive) now works with
            # scattered prefill (#2838).
            "enable_attn_tp_input_scattered": scattered,
            "use_spmd_compile": True,
            "max_mamba_cache_size": slots,
            "prefill_decode_interval": pdi,
            "scheduler_recv_interval": 8,
            "speculative_num_steps": nextn,
            "speculative_num_draft_tokens": nextn + 1,
            "hicache_write_policy": "write_through",
            "hicache_ratio": ratio,
            "hicache_state_ratio": 2.5,
            # A state at every prefill chunk: the next turn of a session diverges at the
            # previous prompt end, where level 2 keeps none.
            "hybrid_cache_checkpoints_level": 3,
            # Session-aware host KV eviction on the replay's correlation ID (#2369 / #2371).
            "enable_session_radix_cache": True,
            "session_id_header": "X-Correlation-ID",
            "session_coverage_host_only": True,
            "session_leaf_at_prompt_end": True,
            "session_release_evicted_leaf": True,
            "enable_metrics": True,
            "enable_cache_report": True,
            # NFS checkpoint load: 454 s with prefetch against ~19 min without.
            "weight_loader_prefetch_checkpoints": True,
            # Each rank's host-tier replica plus the load's page cache evicts the pod: drop it.
            "weight_loader_drop_cache_after_load": True,
        }
    )
    # The KV pool fills the rest of HBM.
    sa.pop("max_total_tokens", None)
    env = config["runtime_env"]
    env.update(
        {
            "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
            "SGLANG_SIMULATE_ACC_LEN": str(GOLDEN_AL[nextn]),
            "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
            # Commit the target's own tokens at the forced accept length (#2192).
            "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            # Pooled DSA indexer raw-row ring (#2213).
            "SGLANG_TPU_DSA_KPOOL_RAW_RING": "1",
            "SGLANG_TPU_RAIDEN_COALESCE_PAGES": "1",
            # 1M context: the StreamIndex page table stays in HBM.
            "SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM": "1",
            "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
        }
    )
    if DCP_SIZE > 1:
        sa.update(
            {
                "dcp_size": DCP_SIZE,
                "dcp_comm_backend": "ag_rs",
                "dcp_replicate_q_proj": True,
            }
        )
        env.update(
            {
                "SGLANG_TPU_DCP_SHARDED_INDEX": "1",
                "SGLANG_TPU_DCP_SPEC_VERIFY": "1",
            }
        )
    if "--xla_tpu_use_enhanced_launch_barrier=" not in env.get("LIBTPU_INIT_ARGS", ""):
        env["LIBTPU_INIT_ARGS"] = (
            env.get("LIBTPU_INIT_ARGS", "")
            + " --xla_tpu_use_enhanced_launch_barrier=true"
        ).strip()
    if megakernel:
        if scattered:
            sa["enable_attn_tp_input_scattered"] = False
            sa["use_spmd_compile"] = True
        # The auto-sized pool leaves too little HBM for the 256-row logits copy at 0.9.
        sa["mem_fraction_static"] = 0.88
        env.update(
            {
                "SGLANG_TPU_GLM_FLASH_MEGAKERNEL": "1",
                "SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_LEN": str(MEGAKERNEL_MAX_LEN),
                # The kernel must see a whole verify step.
                "SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_ROWS": str(mr * (nextn + 1)),
            }
        )
    return config


if "AGENTX_CONC" in os.environ:
    CONFIG = get_config(int(os.environ["AGENTX_CONC"]))
