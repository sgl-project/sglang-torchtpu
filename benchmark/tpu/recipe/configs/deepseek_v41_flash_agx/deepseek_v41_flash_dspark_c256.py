"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 256 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c256.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 512 (64 per rank).

Why 64 per rank: 32 per rank on average; with session-affinity routing the
busiest rank carries well above the average. 64 is the largest compiled bucket
(torch_compile_max_bs 64), so it is the ceiling without new compile shapes; at
this concurrency the relative imbalance is smaller than at lower concurrency.

Capacity, computed (the boot log checks it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank. The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~960 MiB more per
  rank at 64 requests, so the pool shrinks by a few percent. 64 requests x
  ~140k average context is 9.0M (45%).
- Compile buckets: tpu_compile_bs [8, 16, 32, 64] covers 64 per rank; no new
  compile shapes.
- HBM: the bs 64 programs are compiled at the base cap too, so 64 per rank adds
  only the request-scaled buffers above.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(512)
# Poll the tokenizer for new requests every 8 scheduler steps instead of every
# step: fewer host-side receives in the decode loop.
CONFIG["server_args"]["scheduler_recv_interval"] = 8
# Mixed prefill + verify: a step runs the running requests' verify and then a
# prefill chunk, so a rank's prefill no longer stalls decode on every DP rank.
CONFIG["server_args"]["enable_mixed_chunk"] = True
# The base recipe's XLA overlap flags (async collective fusion, latency-hiding
# scheduler, collective matmul) on top of the DSV4.1 pair; the SparseCore gather
# offload stays off. Part of the compile-cache key: first boot compiles cold.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_enable_async_collective_fusion=true"
    " --xla_tpu_overlap_compute_collective_tc=true"
    " --xla_tpu_enable_async_collective_fusion_multiple_steps=true"
    " --xla_tpu_enable_latency_hiding_scheduler=true"
    " --xla_latency_hiding_scheduler_rerun=10"
    " --xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative"
    " --xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative"
    " --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false"
    " --xla_tpu_offload_gather_to_sparsecore=false"
    " --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
    " --xla_tpu_dvfs_p_state=7"
    # libtpu flags (as at c4): XLA sorts on SparseCore, async all-to-all, no
    # deduplicated calls.
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)
# Finer compile buckets: [8, 16, 32, 64] padded many busy-rank steps to bs 32. Needs
# the sublane-aligned RoPE token tile.
CONFIG["server_args"]["tpu_compile_bs"] = [8, 16, 24, 32, 40, 48, 64]
# 2048 prefill tokens per rank and step: c256 is prefill-bound, and the larger chunk
# amortizes the fixed host work around each extend (raised below).
CONFIG["server_args"]["chunked_prefill_size"] = 16384
CONFIG["server_args"]["max_prefill_tokens"] = 16384
# Decode interval with the prefill attention-work cap (W = 800M token-pairs while any
# DP rank decodes) and shortest-prefill-first ordering (both raised below).
CONFIG["server_args"]["prefill_decode_interval"] = 16
CONFIG["runtime_env"]["SGLANG_DP_ATTN_WORK_CAP"] = "800000000"
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
# Shortest-prefill-first aging, a starvation guard for SPF: each prefill token a
# request waits lowers its rank by one token (overridden below).
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0

# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25)
# with push's in-kernel remote DMAs allowed.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
# K32Z experts (the checkpoint's FP4 codes and per-32 scales, lossless) on the
# K512 push path; overrides the AgentX base's K512.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_EXPERT_FORMAT"] = "k32z"
# Scheduling: 18 verify rounds per prefill step instead of 17.
CONFIG["server_args"]["prefill_decode_interval"] = 17

# Host-path keys (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing), replaced by
# the ext1 layout below.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"
# The decode-aware extend layout (ext1, packaged JSON, gate routing).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_c256_extend_decode.json"
)

# Shared env set (deepseek_v41_flash_dspark_universal.py), minus what c256 does not run.
apply_universal(
    CONFIG,
    name="c256",
    except_={
        "SGLANG_TPU_DSV41_SWA_PLAN_TRIM": (
            "no-op at >= 64 request slots per rank: the plan already covers the fixed extend batch"
        ),
        "SGLANG_TPU_EAGER_MODE": (
            "DEFER_AND_FUSE compiles new index_copy / index / execute_as_strided programs while"
            " serving at c256 (the FutureMap relay shapes follow host padding to buckets); it"
            " needs an op-level precompile of those families first"
        ),
    },
)

# Combined c256 set (c256 only): held-match calc_priority (now in the universal
# SPF-coupled set) + the device kernels that engage at c256 + small host changes.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
        "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
        "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
        "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
        "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
        "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
        "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
        "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    }
)

# c256 additions, steps 1-3: branch-free indexer select + consumers, qa overlap, SPF admission reserve, decode even
# rows, raw chunk billing (prefill admission bills only the rows a chunk executes) and the rest below.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE": "1",
        "SGLANG_TPU_SPF_ADMISSION_RESERVE": "1",
        "SGLANG_TPU_DSV41_IDX_EVEN_ROWS": "1",
        "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS": "96",
        "SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8": "1",
        "SGLANG_TPU_SCTOPK_ROW_GROUPS": "16",
        "SGLANG_TPU_RAW_CHUNK_BILLING": "1",
    }
)

# c256 additions, step 5: mem_fraction_static 0.86 (a larger KV pool) and the items below. All items exact.
CONFIG["server_args"]["mem_fraction_static"] = 0.86
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM": "1",
        "SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR": "1",
        "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
        "SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT": "1",
    }
)

# c256 additions, step 6: QB_ROPE_MID_ROWS_EXACT, FP8 vocab head with the BF16 slice dropped, Markov live rows and
# in-batch prefix trim. MARKOV_FP8_HEAD is the lossy draft head (needs VOCAB_PARALLEL_FP8);
# VOCAB_PARALLEL_FP8_DROP_BF16 needs MARKOV_FP8_HEAD; the rest are exact.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8": "1",
        "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
        "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "1",
        "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS": "1",
        "SGLANG_TPU_INBATCH_PREFIX_TRIM": "2",
    }
)
# Synchronous KV-fence draft-tail D2H (SGLANG_TPU_SYNC_DRAFT_TAIL_D2H): a failed non_blocking
# copy is only logged by torch_tpu, so the KV free fence could free pages whose draft KV write
# never confirmed.
CONFIG["runtime_env"]["SGLANG_TPU_SYNC_DRAFT_TAIL_D2H"] = "1"
# c256 additions, step 8: T4096 prefill. Larger prefill chunks (4096 rows per rank, one compiled extend bucket), at
# most 4 new requests per extend with the decoder tail capped at 512 rows (DECODER_TAIL_CAP; full-width decoder
# buckets above 2048 tokens exceed the SparseCore 16 GiB tensor cap), CSA2 metadata streamed above 2048 rows (scoped
# VMEM), DP attention work cap 1.6e9, mem 0.85.
CONFIG["server_args"]["chunked_prefill_size"] = 32768
CONFIG["server_args"]["max_prefill_tokens"] = 32768
CONFIG["server_args"]["tpu_compile_tokens"] = [4096]
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 0.05
CONFIG["server_args"]["mem_fraction_static"] = 0.85
CONFIG["runtime_env"]["SGLANG_DP_ATTN_WORK_CAP"] = "1600000000"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS"] = "2048"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_DECODER_TAIL_CAP"] = "1"
# c256 additions, step 9: 4 tokenizer worker processes (each loads the sglang_tpu plugins) and parallel prompt
# encode (exact; needs TOKENIZERS_PARALLELISM on, which is safe: sglang spawns, never forks).
CONFIG["server_args"]["tokenizer_worker_num"] = 4
CONFIG["runtime_env"]["TOKENIZERS_PARALLELISM"] = "true"
CONFIG["runtime_env"]["RAYON_NUM_THREADS"] = "8"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE"] = "1"
# c256 additions, step 10: pure shortest-prefill-first (no aging).
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 0.0
# c256 additions, step 11: prefill-decode interval keyed on the global live decoder count (threshold 82, high 18,
# low 14, hysteresis 3).
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_THRESHOLD"] = "82"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HIGH"] = "18"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_LOW"] = "14"
CONFIG["runtime_env"]["SGLANG_TPU_PDI_LIVE_HYSTERESIS"] = "3"
# Shortest-prefill-first runs at aging 0, which has no age cap of its own; the SPF age guard backstops it: a waiting
# request older than 200 s is promoted ahead of the shortest-prefill order on its rank.
CONFIG["runtime_env"]["SGLANG_TPU_SPF_AGE_GUARD_S"] = "200"
# Gated giant-prompt deadline: a waiting request with >= 150K uncached tokens
# (SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS default) is promoted at 120 s instead of 200 s, but only when the
# rank's chunked request will not finish this pass (no-holder condition).
CONFIG["runtime_env"]["SGLANG_TPU_SPF_AGE_GUARD_BIG_S"] = "120"

# c128's exact host/device keys at c256 + wide-pairs cap (WIDE_PAIRS_MAX 24576; the 4096-row extend takes the rowmap
# path).
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
        "SGLANG_TPU_DP_DEVICE_COUNTS_CACHE": "1",
        "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": "1",
        "SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL": "1",
        "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
        "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
        "SGLANG_TPU_DSV41_EMBED_ROWS": "1",
        "SGLANG_TPU_DSV41_EMBED_ROWS_CHECK": "1",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
        "SGLANG_TPU_DSV41_FREEZE_ENV_READS": "1",
        "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": "1",
        "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER": "1",
        "SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER": "1",
        "SGLANG_TPU_DSV41_MLP_SYNC_PYINTS": "1",
        "SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS": "4",
        "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
        "SGLANG_TPU_DSV41_STEP_START_ROWS": "1",
        "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
        "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
        "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER": "1",
        "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    }
)
# Small-batch push schedule + draft fused o-proj + fresh relay rows. SMALL_RUNG builds the 16-row push schedule only
# for decode push programs of <= 64 rows per rank. DRAFT_FUSED_OPROJ is lossy (wo_a per-channel FP8).
# SPEC_FRESH_RELAY_ROWS avoids the serving-time index_copy_as_strided compiles.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG"] = "16"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_SPEC_FRESH_RELAY_ROWS"] = "1"
# Packed result D2H + accept in the draft-KV writer (exact). ACCEPT_IN_WRITER needs PACKED_RESULT_D2H.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_PACKED_RESULT_D2H"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_ACCEPT_IN_WRITER"] = "1"
# Small-batch push schedule up to 192 rows.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG_MAX_ROWS"] = "192"
# 4096-token extend kernels: SC pre-gathered combine scales + o-proj row mask in the kernel epilogue + Engram prefill
# gate as one Pallas pass + one-pass Pallas per-row activation quant.
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_ROWQUANT_PALLAS"] = "1"
