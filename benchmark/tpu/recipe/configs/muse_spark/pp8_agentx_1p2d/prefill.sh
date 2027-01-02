export LIBTPU_INIT_ARGS='--xla_tpu_enable_async_collective_fusion=true --xla_tpu_overlap_compute_collective_tc=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_enable_latency_hiding_scheduler=true --xla_latency_hiding_scheduler_rerun=10 --xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative --xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_dvfs_p_state=7 --xla_tpu_buffer_assignment_enable_fast_merge_fallback=false --xla_tpu_offload_gather_to_sparsecore=true'
export SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST=1
export SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE=16384
export SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1
export SGLANG_RAIDEN_HOST_POOL_GB=128
export SGLANG_RAIDEN_MAX_BLOCKS=512
export SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1
export SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES=64
export SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS=524288
export SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1
export SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION=0.0
export SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK=1
export SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS=1
export SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS=0
export SGLANG_TPU_MUSE_PP_PREFILL=1
export SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES=2
export SGLANG_TPU_PP_BUFFERED_SEND_DEPTH=5
export SGLANG_TPU_PP_CHUNK_SPREAD=1.0
export SGLANG_TPU_PP_CHUNK_TARGET_MS=300
export SGLANG_TPU_PP_DYNAMIC_CHUNKS=1
export SGLANG_TPU_PP_RPA_GLOBAL_BKV=1024
export SGLANG_TPU_PP_RPA_STREAMS_FUSED=0
export SGLANG_TPU_PP_SKIP_BUCKETS=7168
export SGLANG_TPU_PREFILL_EARLY_STREAM_HEADERS=1
export SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO=0.25
export SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS=0
export SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT=16
export SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS=0
export SGLANG_TPU_RPA_EXP2_SOFTMAX=1
export SGLANG_TPU_RPA_ONES_V=1
export SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1
export SGLANG_TPU_RPA_TRANSPOSED=1
export SGLANG_WARMUP_TIMEOUT=3600
sglang serve "${common[@]}" \
  --port 30001 \
  --chunked-prefill-size 8192 \
  --disable-overlap-schedule \
  --disaggregation-bootstrap-port 8998 \
  --disaggregation-mode prefill \
  --enable-session-radix-cache \
  --hicache-ratio 4.6 \
  --hicache-size 80 \
  --hicache-swa-fraction 0.17 \
  --max-prefill-tokens 8192 \
  --max-running-requests 32 \
  --mem-fraction-static 0.92 \
  --moe-runner-backend auto \
  --pp-async-batch-depth 5 \
  --pp-max-micro-batch-size 16 \
  --pp-size 8 \
  --prefill-chunk-share-min-tokens 1024 \
  --session-coverage-host-only \
  --session-leaf-at-prompt-end \
  --session-release-evicted-leaf \
  --torch-compile-max-bs 8 \
  --tp-size 1 \
  --tpu-compile-bs 1 2 4 8 \
  --tpu-compile-tokens 1024 2048 4096 8192
