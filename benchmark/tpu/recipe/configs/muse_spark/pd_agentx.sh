#!/usr/bin/env bash
# One Muse Spark AgentX P/D engine, with the settings the TPU v7 runs used.
#
#   pd_agentx.sh <spep|pp> <prefill|decode> [--dry-run]
#
# spep: TP8 prefill on the SP + EP megakernel. pp: PP8 prefill with the buffered hand-off.
# Run one prefill and its decodes on separate tpu7x 2x2x1 hosts, with the same first
# argument on all of them, and a P/D router in front. The runs used 1 prefill, 2 decodes
# and 80 client lanes. The KV offload to decode DRAM is on in both.
# Model paths and ports are those of agentic.py.
set -euo pipefail
usage() { echo "usage: $0 <spep|pp> <prefill|decode> [--dry-run]" >&2; exit 2; }
[ $# -ge 2 ] || usage
arm=$1 role=$2
shift 2

case "$arm $role" in
  "spep decode")
    export MUSE_PD_ARGS_JSON='{
      "schedule_policy": "lpf",
      "hicache_size": 84
    }'
    export MUSE_PD_ENV_JSON='{
      "SGLANG_DECODE_MAX_TRANSFER_REQS": "12",
      "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
      "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1",
      "SGLANG_TPU_DFLASH_FP8_DRAFT": "0",
      "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL": "0",
      "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK": "0",
      "SGLANG_TPU_DFLASH_FUSED_KV_WRITER": "0",
      "SGLANG_RAIDEN_MAX_BLOCKS": "3072",
      "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
      "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600"
    }'
    export MUSE_PD_PREFILL_TP8=1
    export MUSE_PD_PROFILE=16:4:64
    export SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600
    export SGLANG_RAIDEN_HOST_POOL_GB=96
    export SGLANG_RAIDEN_MAX_MODEL_LEN=1048576
    ;;
  "spep prefill")
    export MUSE_PD_ARGS_JSON='{
      "hicache_size": 80,
      "hicache_swa_fraction": 0.3,
      "max_running_requests": 16,
      "schedule_policy": "lpf",
      "ep_size": 8,
      "hicache_write_policy": "write_back"
    }'
    export MUSE_PD_ENV_JSON='{
      "SGLANG_TPU_MUSE_EP_PLACE_FILE": "ep_place_agentx_tp8.json",
      "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1",
      "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
      "SGLANG_TPU_DFLASH_FP8_DRAFT": "0",
      "SGLANG_TPU_MUSE_MOE_MODE": "ep",
      "SGLANG_TPU_MUSE_MK_PREFILL_SP": "1",
      "SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT": "1",
      "SGLANG_TPU_MUSE_MK_EP_ARM": "mixed",
      "SGLANG_TPU_MUSE_MK_PREFILL_FP8_GATHER": "0"
    }'
    export MUSE_PD_PREFILL_TP8=1
    export MUSE_PD_PROFILE=16:4:64
    export SGLANG_CACHE_WAIT_DIAG=1
    export SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1
    export SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES=1
    export SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1
    export SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600
    export SGLANG_RAIDEN_HOST_POOL_GB=96
    export SGLANG_RAIDEN_MAX_MODEL_LEN=1048576
    export SGLANG_RECOMPUTE_DIAG_MIN_TOKENS=4096
    export SGLANG_TIMEOUT_KEEP_ALIVE=900
    export SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON=1
    export SGLANG_TPU_HICACHE_FREE_AHEAD=262144
    ;;
  "pp decode")
    export MUSE_PD_ARGS_JSON='{
      "schedule_policy": "lpf",
      "hicache_size": 6
    }'
    export MUSE_PD_ENV_JSON='{
      "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL": "0",
      "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK": "0",
      "SGLANG_TPU_DFLASH_FUSED_KV_WRITER": "0",
      "SGLANG_RAIDEN_DECODE_COPY_MIB": "32",
      "SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE": "16",
      "SGLANG_PD_OFFLOAD_STAGE_STORE_GB": "72",
      "SGLANG_TPU_DFLASH_FP8_DRAFT": "0",
      "SGLANG_DECODE_MAX_TRANSFER_REQS": "0",
      "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
      "SGLANG_RAIDEN_MAX_BLOCKS": "3072",
      "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
      "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600"
    }'
    export MUSE_PD_PREFILL=pp
    export MUSE_PD_PREFILL_TP8=1
    export MUSE_PD_PROFILE=16:4:64
    export SGLANG_PD_OFFLOAD_TRACE=1
    export SGLANG_PD_OFFLOAD_VERIFY_PAGES=0
    export SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600
    export SGLANG_RAIDEN_HOST_POOL_GB=96
    export SGLANG_RAIDEN_MAX_MODEL_LEN=1048576
    ;;
  "pp prefill")
    export MUSE_PD_ARGS_JSON='{
      "hicache_size": 80,
      "hicache_swa_fraction": 0.3,
      "max_running_requests": 32,
      "schedule_policy": "lpf"
    }'
    export MUSE_PD_ENV_JSON='{
      "SGLANG_RECOMPUTE_DIAG_MIN_TOKENS": "4096",
      "SGLANG_CACHE_WAIT_DIAG": "1",
      "SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED": "1",
      "SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES": "1",
      "SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON": "1",
      "SGLANG_TPU_HICACHE_FREE_AHEAD": "262144",
      "SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS": "32768",
      "SGLANG_RAIDEN_DECODE_COPY_MIB": "32",
      "SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS": "1600000",
      "SGLANG_PP_LAYER_PARTITION": "8,8,8,8,8,8,8,6",
      "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF": "1",
      "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "3600",
      "SGLANG_RAIDEN_MAX_BLOCKS": "3072",
      "SGLANG_TPU_PP_CHUNK_TARGET_MS": "300",
      "SGLANG_TPU_DFLASH_FP8_DRAFT": "0"
    }'
    export MUSE_PD_PREFILL=pp
    export MUSE_PD_PREFILL_TP8=1
    export MUSE_PD_PROFILE=16:4:64
    export SGLANG_PD_OFFLOAD_TRACE=1
    export SGLANG_PD_OFFLOAD_VERIFY_PAGES=0
    export SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S=600
    export SGLANG_RAIDEN_HOST_POOL_GB=96
    export SGLANG_RAIDEN_MAX_MODEL_LEN=1048576
    export SGLANG_TIMEOUT_KEEP_ALIVE=900
    ;;
  *) usage ;;
esac

cd "$(dirname "$0")/../../../../.."
exec python3 -m benchmark.tpu.recipe.configs.muse_spark.agentic "$role" 32 "$@"
