#!/usr/bin/env bash
# Multi-host engine-DP CI recipe: 2 hosts (2x2x2, 16 cores) running two
# independent 2x2x1 TP=8 / EP=8 engine replicas (--dp-size 2 without DP
# attention) with --tpu-node-normalization enabled (the default).
set -euo pipefail
cd "$(dirname "$0")/.."   # recipe/ -> benchmark/tpu
exec env \
  MODEL="${MODEL:-/weights/Qwen3-30B-A3B-FP8}" \
  SGLANG_TPU_DP_REPLICA_SHAPE="${SGLANG_TPU_DP_REPLICA_SHAPE:-2x2x1}" \
  TP_SIZE="${TP_SIZE:-8}" \
  EP_SIZE="${EP_SIZE:-8}" \
  MAX_RUNNING="${MAX_RUNNING:-16}" \
  CONTEXT_LEN="${CONTEXT_LEN:-4096}" \
  CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-512}" \
  TPU_COMPILE_TOKENS="${TPU_COMPILE_TOKENS:-64 512}" \
  TPU_COMPILE_BS="${TPU_COMPILE_BS:-4 16}" \
  QUANTIZATION= \
  KV_CACHE_DTYPE= \
  EXTRA_ARGS="--dp-size 2 ${EXTRA_ARGS:-}" \
  bash launch_server.sh
