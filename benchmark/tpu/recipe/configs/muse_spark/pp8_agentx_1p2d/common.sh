set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the local NVFP4 snapshot}"
: "${DRAFT_PATH:?Set DRAFT_PATH to the prepared DFlash2 directory}"
: "${SGLANG_HOST_IP:?Set the routable IP of this worker}"
export SGLANG_HOST_IP
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=900
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=900
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1
export SGLANG_HICACHE_QUIET_SYNC_EVERY=50
export SGLANG_PLATFORM=tpu
export SGLANG_PP_LAYER_PARTITION=7,8,8,8,8,8,8,7
export SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=180
export SGLANG_RAIDEN_KV_PORT=31000
export SGLANG_SPEC_TP_SYNC=rng
export SGLANG_TIMEOUT_KEEP_ALIVE=900
export SGLANG_TPU_ALLOW_SPEC_RECOMPILE=1
export SGLANG_TPU_DFLASH2_MEGAKERNEL=0
export SGLANG_TPU_DFLASH_FP8_DRAFT=0
export SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT=8
export SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM=1
export SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1
export SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM=8
export SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
export TPU_PREMAPPED_BUFFER_SIZE=4294967296

common=(
  --model-path "$MODEL_PATH"
  --served-model-name meta-models/Muse-Spark-Open-816B-A42B-NVFP4
  --speculative-draft-model-path "$DRAFT_PATH"
  --host 0.0.0.0
  --attention-backend pallas_tpu_rpa_batched
  --context-length 1048576
  --device tpu
  --disaggregation-transfer-backend raiden
  --dist-timeout 3600
  --dtype bfloat16
  --enable-cache-report
  --enable-hierarchical-cache
  --enable-metrics
  --enable-torch-compile
  --ep-size 1
  --gc-threshold 50000 100 100
  --grammar-backend none
  --hicache-io-backend raiden
  --hicache-mem-layout page_first_fused
  --hicache-write-policy write_through
  --kv-cache-dtype fp8_e4m3
  --page-size 256
  --quantization modelopt_fp4
  --reasoning-parser muse
  --sampling-backend pytorch
  --schedule-policy "$schedule"
  --session-id-header X-Correlation-ID
  --speculative-algorithm DFLASH
  --speculative-draft-attention-backend pallas_tpu_rpa_v3
  --speculative-num-draft-tokens 8
  --swa-full-tokens-ratio 0.0625
  --tool-call-parser muse
  --watchdog-timeout 3600
  --weight-loader-drop-cache-after-load
  --weight-loader-prefetch-checkpoints
)
