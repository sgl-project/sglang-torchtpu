"""DeepSeek-V4.1-Flash TP layout 2: the shared base of the layout-2 recipes (c4, c8).

One tpu7x-8 host:
- attention TP8 (attn_dp_size 1) with physical TP8 weight shards and the W=8 vocab-parallel head;
- the two-shot TP all-reduce taking the rank as an input;
- MoE EP4: the routed experts as one push call at ep 1 per rank (SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE) with
  trivial expert placement (the seam refuses EPLB / redundant experts), fused EP off, decode / verify
  buckets up to 64 rows on the expert loop, and only the live rows routed;
- DSpark on the experimental TPU spec worker with group-deterministic draws;
- host Engram with the MXFP4 Engram tables (ENGRAM_HBM refuses attention TP > 1);
- context_length 1M.

Not a serving recipe on its own: the per-c recipes (deepseek_v41_flash_layout2_c4 / _c8 and the
production deepseek_v41_flash_dspark_c4 / _c8) add their batch sizing and runtime env.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash import (
    CONFIG as _BASE,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    THINKING_RUNTIME_ENV,
    THINKING_SERVER_ARGS,
    UNIVERSAL_SERVER_ARGS,
)

CONFIG = deepcopy(_BASE)

# --- TP8 layout ----------------------------------------------------------------
CONFIG["server_args"].update(
    {
        "tp_size": 8,
        "attn_dp_size": 1,
        "ep_size": 4,
        "enable_dp_lm_head": False,
        # dp 1: request slots are not divided by 8; size for c <= 4.
        "max_running_requests": 4,
        # The pool is replicated per rank at dp 1. Cap below the SparseCore 16 GiB per-tensor
        # bound (ratio-1 source: <= 33.5M tokens); the profiled HBM capacity takes the minimum.
        "max_total_tokens": 25165824,
        "chunked_prefill_size": 2048,
        "max_prefill_tokens": 2048,
        "tpu_compile_bs": [1, 2, 4],
        "tpu_compile_tokens": [512, 1024, 2048],
        "torch_compile_max_bs": 4,
        "watchdog_timeout": 600,
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_TP8_LAYOUT": "1",
        "SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD": "1",
        "SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT": "1",
        "SGLANG_OPT_SCHEDULER_SHM_SYNC": "1",
        "SGLANG_TPU_CHECK_RECOMPILATION": "1",
        "SGLANG_TPU_CHECK_RECOMPILATION_SITES": "1",
    }
)
CONFIG["runtime_env"].pop("SGLANG_TPU_DSV41_ENGRAM_HBM", None)

# --- Local MoE seam ------------------------------------------------------------
CONFIG["server_args"]["init_expert_location"] = "trivial"
CONFIG["runtime_env"].pop("SGLANG_TPU_DSV41_FUSED_EP", None)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS": "33",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": "1024",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
        "SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES": "1",
        "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": "1",
        "SGLANG_TPU_FUSED_EP_V2_COMBINE_FUSE_SCALES": "1",
        "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": "1024",
    }
)

# --- DSpark ----------------------------------------------------------------------
# From the base DSpark recipe: the speculative args, mem_fraction_static and the spec
# host-pipelining envs, the SWA request-window / bounded-replay args; not its fused-EP or
# dp-routing keys. DRAFT_FUSED_OPROJ and MARKOV_LIVE_ROWS stay unset (the TP8 layout check refuses them).
CONFIG["server_args"].update(
    {
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 5,
        "mem_fraction_static": 0.83,
        # The served DSpark path (paged SWA + DSpark + SPEC_DEVICE_ROWS indexes a device
        # swa_valid_from with host row indices without these).
        "disable_radix_cache": False,
        "enable_encoder_swa_bounded_replay": True,
        "enable_decoder_swa_bounded_replay": True,
        "enable_prefill_delayer": False,
        "prefill_decode_interval": 4,
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
        "SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC": "1",
        "SGLANG_TPU_ENABLE_BSEARCH_SAMPLING": "1",
        "SGLANG_TPU_DSV41_PACKED_METADATA": "1",
        "SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA": "1",
        "SGLANG_TPU_SPEC_DEVICE_ROWS": "1",
        "SGLANG_TPU_DSV41_VERIFY_SWA_RING": "1",
        "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE": "1",
        "SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS": "prompt",
    }
)
for _key in ("SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ", "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS"):
    CONFIG["runtime_env"].pop(_key, None)

# --- Thinking on, as the DP8 recipes (shared set) ----------------------------------
CONFIG["server_args"].update(THINKING_SERVER_ARGS)
CONFIG["runtime_env"].update(THINKING_RUNTIME_ENV)

# --- Expert loop ------------------------------------------------------------------
# Decode / verify buckets up to 64 rows run the expert loop (dsv41_local_expert_loop_t<rows>_g96_i1152_d3);
# extend and larger buckets run the push op. The draft MoE (top-3) runs the same seam.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS"] = "64"

# --- As in the DP8 c4 recipe: 1M context, MXFP4 Engram tables, libtpu flags, live rows ----
CONFIG["server_args"].update(
    {
        "context_length": 1048576,
        "json_model_override_args": UNIVERSAL_SERVER_ARGS["json_model_override_args"],
    }
)
CONFIG["runtime_env"].update(
    {
        # the local MoE routes only the live rows (as FUSED_EP_LIVE_ROWS on DP8).
        "SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS": "1",
        # The DP8 c4 recipe's six flags plus the layout-2 SparseCore collective-offload-off set (no conflict
        # with the two-shot AR, the vocab-head collectives or EP4; the remote-DMA kernels need
        # multicore remote DMA).
        "LIBTPU_INIT_ARGS": (
            "--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_offloading_sort_to_sparsecore=true"
            " --xla_tpu_enable_async_all_to_all=true --xla_tpu_enable_deduplicated_calls=false"
            " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
            " --xla_tpu_enable_latency_hiding_scheduler=true"
            " --xla_tpu_offload_gather_to_sparsecore=false"
            " --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false"
            " --xla_tpu_enable_sparse_core_collective_offload_all_gather=false"
            " --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
        ),
    }
)
