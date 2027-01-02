export LIBTPU_INIT_ARGS='--xla_tpu_enable_async_collective_fusion=true --xla_tpu_overlap_compute_collective_tc=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_enable_latency_hiding_scheduler=true --xla_latency_hiding_scheduler_rerun=10 --xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative --xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_enable_sparse_core_collective_offload_all_gather=false --xla_tpu_dvfs_p_state=7 --xla_tpu_buffer_assignment_enable_fast_merge_fallback=false'
export SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8
export SGLANG_DISAGGREGATION_POLL_CHECK_COUNT=0
export SGLANG_INIT_NEW_TOKEN_RATIO=1.0
export SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR=1.0
export SGLANG_RAIDEN_HOST_POOL_GB=40
export SGLANG_RAIDEN_MAX_BLOCKS=128
export SGLANG_RAIDEN_PIPELINE_COORD_WORKERS=1
export SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS=1
export SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR=4.0
export SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S=1.5
export SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS=0
export SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES=64
export SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE=wspt
export SGLANG_RAIDEN_PIPELINE_TRANSFER=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_TPU_ALLOC_DECODE_FAST_PATH=1
export SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP=2
export SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC=2
export SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC=6
export SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP=0
export SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC=16
export SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO=0.60
export SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP=2
export SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ=2000000
export SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE=0.85
export SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS=4
export SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST=1
export SGLANG_TPU_DECODE_STAGGER_PREALLOC=0
export SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE=64
export SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE=8
export SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING=1
export SGLANG_TPU_MK_FOLD_ATTN_SCALE=1
export SGLANG_TPU_MK_SAL_FP8_DOT=2
export SGLANG_TPU_MUSE_MEGAKERNEL=1
export SGLANG_TPU_MUSE_MK_ATTN_COL_MASK=1
export SGLANG_TPU_MUSE_MK_EXPERT_GROUP=15
export SGLANG_TPU_MUSE_MK_MAX_ROWS=256
export SGLANG_TPU_MUSE_MK_OPT=1
export SGLANG_TPU_MUSE_MK_QBLOCK=256
export SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS=512
sglang serve "${common[@]}" \
  --port 30002 \
  --chunked-prefill-size 4096 \
  --disaggregation-decode-enable-radix-cache \
  --disaggregation-decode-polling-interval 4 \
  --disaggregation-mode decode \
  --hicache-size 100 \
  --hicache-swa-fraction 0.32 \
  --max-prefill-tokens 4096 \
  --max-running-requests 4 \
  --mem-fraction-static 0.9 \
  --moe-runner-backend pallas_tpu_fused_rs \
  --scheduler-recv-interval 4 \
  --torch-compile-max-bs 4 \
  --tp-size 8 \
  --tpu-compile-bs 1 2 3 4 \
  --tpu-compile-tokens 1024 2048 3072 4096
