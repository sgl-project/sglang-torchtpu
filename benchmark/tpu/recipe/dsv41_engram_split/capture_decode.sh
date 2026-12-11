#!/usr/bin/env bash
# Capture one decode xprof while the run's c256 load is decoding (after its prefill wave).
# $1 run dir, $2 label, $3 own|reuse. own: start our own long c256 load; reuse: wait for run_recipe's load.txt.
R=$1; LBL=$2; MODE=$3; f=$R/server.log; MODEL=/models/DeepSeek-V4.1-Flash
KEY=${SGLANG_ADMIN_API_KEY:-engram-split-profile}
st=$R/capture.status; echo "waiting $(date -u +%T)" > $st
cd /sgl-workspace/sglang-split
if [ "$MODE" = reuse ]; then
  for i in $(seq 1 2400); do grep -q "Max ITL" $R/bench.txt 2>/dev/null && [ -f $R/load.txt ] && break; sleep 2; done
  [ -f $R/load.txt ] || { echo "no load phase" > $st; exit 1; }
else
  python3 -m sglang.benchmark.serving --backend sglang --base-url http://127.0.0.1:30000 \
    --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer $MODEL \
    --dataset-name random --random-input-len 2048 --random-output-len 4096 --random-range-ratio 1.0 \
    --num-prompts 256 --max-concurrency 256 --seed 4 > $R/load_capture.txt 2>&1 &
  LOADPID=$!
fi
L0=$(wc -l < $f)
# Decode steady state: the load's prefill wave has started and then no new
# "Prefill batch" line for 6 s ("Decode batch" lines are too sparse to count).
for i in $(seq 1 900); do tail -n +$L0 $f | grep -q "Prefill batch" && break; sleep 1; done
last=$(tail -n +$L0 $f | grep -c "Prefill batch"); quiet=0
for i in $(seq 1 300); do
  sleep 1; c=$(tail -n +$L0 $f | grep -c "Prefill batch")
  if [ "$c" = "$last" ]; then quiet=$((quiet+1)); else quiet=0; last=$c; fi
  [ $quiet -ge 6 ] && break
done
n="prefill_lines=$last quiet=$quiet"
echo "decode=$n at $(date -u +%T)" >> $st
mkdir -p $R/xprof_cap
curl -sS -f http://127.0.0.1:30000/start_profile -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
  -d "{\"output_dir\": \"$R/xprof_cap\", \"num_steps\": 6, \"profile_prefix\": \"decode_$LBL\"}" >> $st 2>&1
echo " start rc=$? $(date -u +%T)" >> $st
for i in $(seq 1 120); do
  c=$(find $R/xprof_cap -name '*.xplane.pb' -size +1k 2>/dev/null | wc -l); [ "$c" -ge 8 ] && break; sleep 2
done
sleep 20
echo "xplane files=$(find $R/xprof_cap -name '*.xplane.pb' | wc -l) $(date -u +%T)" >> $st
find $R/xprof_cap -type f -printf '%s %p\n' >> $st
[ -n "$LOADPID" ] && kill $LOADPID 2>/dev/null
echo CAPTURE_DONE >> $st
