#!/usr/bin/env bash
# Boot one recipe; record smoke, fixed-token greedy outputs, the c256 bench and
# host RAM; with a second argument also run a long c256 load for
# capture_decode.sh to profile. Usage: RECIPE=<recipe> run_recipe.sh <label> [both]
set -Eeuo pipefail
ARM=$1; PROFILE=${2:-}
# ARM is a run label; RECIPE (env) is the recipe basename.
RECIPE=${RECIPE:?set RECIPE}
SRC=/sgl-workspace/sglang-split
RUN=/tmp/tpu_logs/engram_split/run_$ARM${PROFILE:+_prof}
mkdir -p "$RUN"
export TMPDIR=/tmp/tpu_logs/tmp MODEL=/models/DeepSeek-V4.1-Flash
cd "$SRC"
export PATH="$HOME/.cargo/bin:$PATH"
# /start_profile is an admin endpoint: refused (403) unless the server has an admin key.
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-engram-split-profile}
cargo --version --verbose > "$RUN/cargo.txt" 2>&1 || { echo "cargo missing"; exit 5; }
[ -f /tmp/tpu_logs/engram_split/setup.ok ] || { echo "setup not done"; exit 3; }
fuser /dev/vfio/* 2>/dev/null && { echo "TPU busy"; exit 4; } || true

# Host RAM sampler: MemAvailable min, Shmem max, server-tree RSS max.
( while :; do
    printf '%s %s\n' "$(date +%s)" "$(awk '/^(MemTotal|MemAvailable|Shmem|Cached|AnonPages):/{printf "%s=%s ",$1,$2}' /proc/meminfo)"
    sleep 5
  done ) > "$RUN/meminfo.log" &
MEM_PID=$!

setsid nohup python3 -m benchmark.tpu.launch_server \
  --config "recipe/configs/deepseek_v41_flash_agx/$RECIPE.py" \
  > "$RUN/server.log" 2>&1 < /dev/null &
echo $! > "$RUN/launcher.pid"
LPID=$(cat "$RUN/launcher.pid")
cleanup() {
  kill -TERM "$LPID" 2>/dev/null || true
  for i in $(seq 1 120); do kill -0 "$LPID" 2>/dev/null || break; sleep 2; done
  kill -0 "$LPID" 2>/dev/null && kill -KILL -- -"$LPID" 2>/dev/null || true
  kill "$MEM_PID" 2>/dev/null || true
  grep -E "DSV4.1 Engram HBM|DSV41 TPU pool|TPU global warmup|engram_split|Load weight end|Memory pool end|KV Cache is allocated|max_total_num_tokens=|engram host table|engram verify staging|Traceback|Error|OOM|RESOURCE_EXHAUSTED|ready to roll" \
    "$RUN/server.log" > "$RUN/key.log" 2>/dev/null || true
  python3 - "$RUN" <<'PY' || true
import sys, json
run = sys.argv[1]; rows = []
for l in open(f"{run}/meminfo.log"):
    ts, *kv = l.split()
    d = {k.rstrip(':='): int(v) for k, v in (x.split('=') for x in kv if '=' in x)}
    rows.append(d)
if rows:
    gib = lambda kb: round(kb / 2**20, 2)
    out = {"MemTotal_GiB": gib(rows[0]["MemTotal"]),
           "peak_used_GiB": gib(max(r["MemTotal"] - r["MemAvailable"] for r in rows)),
           "peak_Shmem_GiB": gib(max(r["Shmem"] for r in rows)),
           "peak_AnonPages_GiB": gib(max(r["AnonPages"] for r in rows)),
           "samples": len(rows)}
    json.dump(out, open(f"{run}/host_ram.json", "w"), indent=1); print(out)
PY
}
trap cleanup EXIT

echo "waiting for server ($RECIPE)"
for i in $(seq 1 1440); do
  grep -q "ready to roll" "$RUN/server.log" && break
  kill -0 "$LPID" 2>/dev/null || { echo "launcher died"; tail -50 "$RUN/server.log"; exit 5; }
  sleep 5
done
grep -q "ready to roll" "$RUN/server.log" || { echo "boot timeout"; exit 6; }
echo "ready after $((i*5))s"

# Smoke.
curl -sS -m 600 http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"max_tokens":256,"temperature":0}' \
  > "$RUN/smoke.json"
python3 -c "import json;d=json.load(open('$RUN/smoke.json'));m=d['choices'][0]['message'];print('SMOKE',repr((m.get('content') or '')[:200]),'| reasoning',len(m.get('reasoning_content') or ''))"

# Fixed-token greedy outputs for the A/B correctness comparison.
python3 - "$RUN" <<'PY' || true
import json, sys, urllib.request
run = sys.argv[1]
prompts = [[0] + list(range(1000, 1000 + n)) for n in (17, 64, 300)] + [[0, 12, 34, 56, 78, 90] * 40]
res = []
for ids in prompts:
    body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": 64}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:30000/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    mi = r["meta_info"]
    res.append({"n": len(ids), "out": r.get("output_ids"),                 "spec_accept": mi.get("spec_accept_length"), "text": r["text"][:120]})
json.dump(res, open(f"{run}/fixed_tokens.json", "w"))
print("FIXED", [len(x["out"] or []) for x in res])
PY
[ -s "$RUN/fixed_tokens.json" ] || echo "fixed tokens failed (continuing)"

if [ -z "$PROFILE" ] || [ "$PROFILE" = both ]; then
  # c256 throughput / ITL (DSpark, random 2048 in / 1024 out, 2 waves).
  python3 -m sglang.benchmark.serving --backend sglang --base-url http://127.0.0.1:30000 \
    --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer "$MODEL" \
    --dataset-name random --random-input-len 2048 --random-output-len 1024 --random-range-ratio 1.0 \
    --num-prompts 512 --max-concurrency 256 --warmup-requests 32 --seed 1 \
    --output-file "$RUN/bench.jsonl" > "$RUN/bench.txt" 2>&1 || echo "bench failed"
  tail -40 "$RUN/bench.txt"
fi
if [ -n "$PROFILE" ]; then
  # Steady c256 load, then one decode-phase capture (all ranks traced: host+TPU).
  python3 -m sglang.benchmark.serving --backend sglang --base-url http://127.0.0.1:30000 \
    --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer "$MODEL" \
    --dataset-name random --random-input-len 2048 --random-output-len 2048 --random-range-ratio 1.0 \
    --num-prompts 256 --max-concurrency 256 --seed 2 > "$RUN/load.txt" 2>&1 &
  BPID=$!
  # The decode capture is taken by capture_decode.sh (triggered off this load's
  # prefill wave); here the load just runs to completion.
  wait "$BPID" 2>/dev/null || true
  tail -5 "$RUN/load.txt"
fi
grep -E "engram verify staging" "$RUN/server.log" | tail -3 || true
echo "RUN_DONE $ARM"
