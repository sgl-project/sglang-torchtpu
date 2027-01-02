set -euo pipefail
: "${PREFILL_URL:?Set the prefill URL including port 30001}"
: "${DECODE_A_URL:?Set the first decode URL including port 30002}"
: "${DECODE_B_URL:?Set the second decode URL including port 30002}"
export SGLANG_MINI_LB_DECODE_SESSION_AFFINITY=1
export SGLANG_MINI_LB_DECODE_LOAD_METRIC=decode_resident_kv
export SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER=1.25
export SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS=60
export SGLANG_MINI_LB_LOAD_POLL_INTERVAL_SECS=0.5
export SGLANG_TIMEOUT_KEEP_ALIVE=900

python3 -m sglang_router.launch_router \
  --pd-disaggregation --mini-lb \
  --mini-lb-policy session_affinity \
  "${admission[@]}" \
  --request-timeout-secs 1800 \
  --prefill "$PREFILL_URL" 8998 \
  --decode "$DECODE_A_URL" \
  --decode "$DECODE_B_URL" \
  --host 127.0.0.1 --port 30000
