#!/usr/bin/env bash
# AgentX sweep for DeepSeek-V4.1-Flash + DSpark on one tpu7x-8 host (DP8/EP8).
# For each concurrency: render deepseek_v41_flash_dspark_c<N>.py with the AgentX
# harness settings, boot the server, start affinity_proxy.py in front of it,
# replay the AgentX traces with pinned SemiAnalysis AIPerf, summarize, and stop.
# README.md in this directory explains the setup and knobs.
#
#   benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
#   CONCS="32 64" benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
#   FAST=1 CONCS=4 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
#   PRINT_ONLY=1 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$HERE/../../../../.." && pwd)
CONCS=${CONCS:-"1 4 8 16 32 64 128 256"}
SERVER_PORT=${SERVER_PORT:-30000}
PROXY_PORT=${PROXY_PORT:-30001}
# USE_PROXY=1 starts affinity_proxy.py on PROXY_PORT -> SERVER_PORT so each
# conversation (and its subagents) stays pinned to one DP rank.
USE_PROXY=${USE_PROXY:-1}
# Seconds of profiling per point; AgentX requires at least 900. FAST=1 is
# AIPerf's short mode: 20 minutes, one warmup request per lane.
DURATION=${DURATION:-3600}
WARMUP_REQUESTS_PER_LANE=${WARMUP_REQUESTS_PER_LANE:-10}
if [[ "${FAST:-0}" == 1 ]]; then
    DURATION=1200
    WARMUP_REQUESTS_PER_LANE=1
fi
RUN_DIR=${RUN_DIR:-$REPO/agentx_runs/deepseek_v41_flash/$(date -u +%Y%m%d_%H%M%SZ)}
# Weights: local path, HF cache id, or gs://... (streamed via runai_streamer).
# When streaming from gs://..., set TOKENIZER to a local copy or HF repo id.
MODEL=${MODEL:-/weights/DeepSeek-V4.1-Flash}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash}
TOKENIZER=${TOKENIZER:-$MODEL}
# Optional MXFP4 Engram table export (engram_mxfp4_convert --layout engram-only):
# a local directory or gs://... holding one file per Engram table, named like the
# checkpoint shard it replaces. Exported as SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR
# before rendering, for a recipe that reads it; the current recipes load the
# Engram tables from the checkpoint. A rendered config that still holds a
# "REQUIRED:" placeholder stops before booting.
ENGRAM_TABLE_DIR=${ENGRAM_TABLE_DIR:-${SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR:-}}
if [ -n "$ENGRAM_TABLE_DIR" ]; then
    export SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=$ENGRAM_TABLE_DIR
fi
# Simulated DSpark acceptance length for AgentX throughput sweeps (recorded
# assistant turns). Set EVAL=1 or SIMULATE_ACC_LEN="" for real acceptance.
SIMULATE_ACC_LEN=${SIMULATE_ACC_LEN-3.51}
if [[ "${EVAL:-0}" == 1 ]]; then
    SIMULATE_ACC_LEN=""
fi
# The server reads weights from the local cache or object storage without Hub calls.
SERVER_HF_OFFLINE=${SERVER_HF_OFFLINE:-1}
CHIPS=${CHIPS:-4}
# AIPerf at the revision the AgentX harness pinned, in its own venv so it never
# shares site-packages with the server.
AIPERF_REPO=https://github.com/SemiAnalysisAI/aiperf.git
AIPERF_COMMIT=754356e9a39acc6cc6afb242d123bb57c3fb6f75
AIPERF_HOME=${AIPERF_HOME:-$HOME/.cache/agentx-aiperf}
AIPERF_VENV=$AIPERF_HOME/venv-${AIPERF_COMMIT:0:12}
TRACES=semianalysis_cc_traces_weka_062126
TRACES_DATASET=semianalysisai/cc-traces-weka-062126
PYTHON=${PYTHON:-python3}
SUMMARY_SCRIPT=$REPO/benchmark/tpu/recipe/configs/muse_spark_ax/agentx_summary.py

render() {  # conc out_dir: build server_config.json and dry-run launch_plan.json
    local conc=$1 out=$2
    mkdir -p "$out"
    (cd "$REPO" && HF_HUB_OFFLINE=$SERVER_HF_OFFLINE TRANSFORMERS_OFFLINE=$SERVER_HF_OFFLINE \
        MODEL="$MODEL" "$PYTHON" - "$conc" "$out/server_config.json" \
        "$SERVED_MODEL_NAME" "$SIMULATE_ACC_LEN" <<'PY'
import json
import sys

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    get_config,
)

conc = int(sys.argv[1])
out_path, served_model_name, sim_acc = sys.argv[2], sys.argv[3], sys.argv[4]
cfg = get_config(conc)
server_args = cfg["server_args"]
runtime_env = cfg["runtime_env"]

server_args.setdefault("enable_metrics", True)
server_args.setdefault("enable_cache_report", True)
server_args["host"] = "0.0.0.0"
server_args["served_model_name"] = served_model_name

runtime_env.setdefault("SGLANG_TIMEOUT_KEEP_ALIVE", "900")
if sim_acc:
    runtime_env.setdefault("SGLANG_SIMULATE_ACC_LEN", sim_acc)
    runtime_env.setdefault("SGLANG_SIMULATE_ACC_METHOD", "match-expected")
    runtime_env.setdefault("SGLANG_SIMULATE_ACC_TOKEN_MODE", "fixed")

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY
    )
    # SERVER_ARGS_PATCH: JSON merged into server_args.
    if [ -n "${SERVER_ARGS_PATCH:-}" ]; then
        "$PYTHON" - "$out/server_config.json" "$SERVER_ARGS_PATCH" <<'PY'
import json, sys
path, patch = sys.argv[1], json.loads(sys.argv[2])
cfg = json.load(open(path))
cfg["server_args"].update(patch)
json.dump(cfg, open(path, "w"), indent=2)
PY
    fi
    # SERVER_ARGS_DROP: space-separated server_args keys to remove.
    if [ -n "${SERVER_ARGS_DROP:-}" ]; then
        "$PYTHON" - "$out/server_config.json" $SERVER_ARGS_DROP <<'PY'
import json, sys
path, keys = sys.argv[1], sys.argv[2:]
cfg = json.load(open(path))
for k in keys:
    cfg["server_args"].pop(k, None)
json.dump(cfg, open(path, "w"), indent=2)
PY
    fi
    # RUNTIME_ENV_PATCH: JSON merged into runtime_env.
    if [ -n "${RUNTIME_ENV_PATCH:-}" ]; then
        "$PYTHON" - "$out/server_config.json" "$RUNTIME_ENV_PATCH" <<'PY'
import json, sys
path, patch = sys.argv[1], json.loads(sys.argv[2])
cfg = json.load(open(path))
cfg["runtime_env"].update(patch)
json.dump(cfg, open(path, "w"), indent=2)
PY
    fi
    # RUNTIME_ENV_DROP: space-separated runtime_env keys to remove.
    if [ -n "${RUNTIME_ENV_DROP:-}" ]; then
        "$PYTHON" - "$out/server_config.json" $RUNTIME_ENV_DROP <<'PY'
import json, sys
path, keys = sys.argv[1], sys.argv[2:]
cfg = json.load(open(path))
for k in keys:
    cfg["runtime_env"].pop(k, None)
json.dump(cfg, open(path, "w"), indent=2)
PY
    fi
    (cd "$REPO" && HF_HUB_OFFLINE=$SERVER_HF_OFFLINE TRANSFORMERS_OFFLINE=$SERVER_HF_OFFLINE \
        MODEL="$MODEL" PORT="$SERVER_PORT" \
        "$PYTHON" -m benchmark.tpu.launch_server --config "@$out/server_config.json" --dry-run \
        > "$out/launch_plan.json")
    check_engram_table_dir "$out/server_config.json"
}

check_engram_table_dir() {  # server_config.json: stop before booting without the export
    local value
    value=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["runtime_env"].get("SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR", ""))' "$1")
    if [[ "$value" == REQUIRED:* ]]; then
        if [[ "${PRINT_ONLY:-0}" == 1 ]]; then
            echo "[agentx] warning: ENGRAM_TABLE_DIR is not set; the server would refuse to start" >&2
        else
            echo "[agentx] set ENGRAM_TABLE_DIR (or SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR) to the MXFP4 Engram table export (engram_mxfp4_convert --layout engram-only)" >&2
            exit 1
        fi
    fi
}

endpoint_port() {
    if [[ "$USE_PROXY" == 1 ]]; then
        echo "$PROXY_PORT"
    else
        echo "$SERVER_PORT"
    fi
}

config_dp_size() {  # server_config.json
    "$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["server_args"].get("attn_dp_size", 8))' "$1"
}

aiperf_command() {  # conc out_dir: the replay, as the AgentX harness builds it
    local conc=$1 out=$2
    local target_port
    target_port=$(endpoint_port)
    AIPERF_CMD=(
        "$AIPERF_VENV/bin/aiperf" profile --scenario inferencex-agentx-mvp
        --url "http://localhost:$target_port" --endpoint /v1/chat/completions --endpoint-type chat
        --streaming --model "$SERVED_MODEL_NAME" --tokenizer "$TOKENIZER"
        --concurrency "$conc" --benchmark-duration "$DURATION" --stats-interval 30
        --random-seed 42 --failed-request-threshold 0.10
        --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75
        --warmup-requests-per-lane "$WARMUP_REQUESTS_PER_LANE"
        --trace-idle-gap-cap-seconds 300 --warmup-grace-period 3600
        --use-server-token-count --no-gpu-telemetry --tokenizer-trust-remote-code
        --num-dataset-entries 393 --slice-duration 1.0
        --output-artifact-dir "$out/aiperf_artifacts"
    )
    # Shorter than the scenario's minimum: allowed, but flagged submission_valid=false.
    if [ "$DURATION" -lt 900 ]; then AIPERF_CMD+=(--unsafe-override); fi
    AIPERF_CMD+=(--public-dataset "$TRACES" --server-metrics "http://localhost:$SERVER_PORT/metrics")
}

# Recorded assistant turns build later prompts (live responses are discarded);
# Dynamo session headers let affinity_proxy.py pin conversations and subagents
# to their DP rank; dataset setup can take many minutes; and warmup can leave
# bytes unacknowledged past the 30 s TCP default.
AIPERF_ENV=(
    AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
    AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
    AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
    AIPERF_UI_REALTIME_METRICS_ENABLED=true
    AIPERF_HTTP_TCP_USER_TIMEOUT=900000
    AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
)

install_aiperf() {
    if [ -x "$AIPERF_VENV/bin/aiperf" ]; then return; fi
    command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
    local src=$AIPERF_HOME/aiperf-${AIPERF_COMMIT:0:12}
    if [ ! -f "$src/pyproject.toml" ]; then
        git init -q "$src"
        git -C "$src" fetch -q --depth 1 "$AIPERF_REPO" "$AIPERF_COMMIT"
        git -C "$src" checkout -q FETCH_HEAD
    fi
    uv venv -q --python 3.11 "$AIPERF_VENV"
    uv pip install -q --python "$AIPERF_VENV/bin/python" -e "$src" \
        "datasets>=4.7.0" "huggingface_hub[cli]>=0.25.0" urllib3 requests \
        "numpy>=1.24" "pandas>=2.0.0" "aiohttp>=3.10" "transformers>=4.46" \
        "xlsxwriter>=3.2.1" "tqdm>=4.66" tiktoken matplotlib
}

SERVER_PID=
PROXY_PID=
stop_proxy() {
    if [ -n "$PROXY_PID" ] && kill -0 "$PROXY_PID" 2>/dev/null; then
        kill -TERM "$PROXY_PID"
        wait "$PROXY_PID" || true
    fi
    PROXY_PID=
}
stop_server() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID"
        wait "$SERVER_PID" || true
    fi
    SERVER_PID=
}
stop_all() {
    stop_proxy
    stop_server
}
trap stop_all EXIT

boot() {  # out_dir: start the server and wait for /health
    local out=$1
    (cd "$REPO" && exec env HF_HUB_OFFLINE=$SERVER_HF_OFFLINE TRANSFORMERS_OFFLINE=$SERVER_HF_OFFLINE \
        MODEL="$MODEL" PORT="$SERVER_PORT" HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-7200}" \
        "$PYTHON" -m benchmark.tpu.launch_server --config "@$out/server_config.json") \
        > "$out/server.log" 2>&1 &
    SERVER_PID=$!
    echo "[agentx] booting server on :$SERVER_PORT (log: $out/server.log)"
    local deadline=$(( $(date +%s) + ${BOOT_TIMEOUT:-3600} ))
    until curl -sf "http://127.0.0.1:$SERVER_PORT/health" >/dev/null; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "[agentx] server exited; see $out/server.log" >&2; exit 1; }
        [ "$(date +%s)" -lt "$deadline" ] || { echo "[agentx] no /health after ${BOOT_TIMEOUT:-3600}s" >&2; exit 1; }
        sleep 10
    done
}

start_proxy() {  # out_dir: start affinity_proxy.py and verify /health through it
    local out=$1
    [[ "$USE_PROXY" == 1 ]] || return 0
    local dp
    dp=$(config_dp_size "$out/server_config.json")
    "$PYTHON" "$HERE/affinity_proxy.py" \
        --host 127.0.0.1 --port "$PROXY_PORT" \
        --upstream-host 127.0.0.1 --upstream-port "$SERVER_PORT" \
        --dp "$dp" \
        --log "$out/proxy.jsonl" \
        --summary "$out/proxy_summary.json" \
        > "$out/proxy.log" 2>&1 &
    PROXY_PID=$!
    echo "[agentx] starting affinity proxy :$PROXY_PORT -> :$SERVER_PORT (dp=$dp, log: $out/proxy.log)"
    local deadline=$(( $(date +%s) + 30 ))
    until curl -sf "http://127.0.0.1:$PROXY_PORT/health" >/dev/null; do
        kill -0 "$PROXY_PID" 2>/dev/null || { echo "[agentx] proxy exited; see $out/proxy.log" >&2; exit 1; }
        [ "$(date +%s)" -lt "$deadline" ] || { echo "[agentx] proxy /health timed out" >&2; exit 1; }
        sleep 1
    done
}

mkdir -p "$RUN_DIR"
echo "[agentx] run dir $RUN_DIR"
if [[ "${PRINT_ONLY:-0}" == 1 ]]; then
    for conc in $CONCS; do
        out=$RUN_DIR/c$conc
        render "$conc" "$out"
        aiperf_command "$conc" "$out"
        printf '%s ' "${AIPERF_ENV[@]}" "${AIPERF_CMD[@]}" > "$out/benchmark_command.txt"
        if [[ "$USE_PROXY" == 1 ]]; then
            dp=$(config_dp_size "$out/server_config.json")
            printf '%s ' "$PYTHON" "$HERE/affinity_proxy.py" \
                --host 127.0.0.1 --port "$PROXY_PORT" \
                --upstream-host 127.0.0.1 --upstream-port "$SERVER_PORT" \
                --dp "$dp" --log "$out/proxy.jsonl" --summary "$out/proxy_summary.json" \
                > "$out/proxy_command.txt"
        fi
        echo "[agentx] conc $conc: $out/launch_plan.json, $out/benchmark_command.txt"
    done
    exit 0
fi

install_aiperf
# Fetch the traces once into the HF cache; AIPerf reads them from there.
"$AIPERF_VENV/bin/hf" download --repo-type dataset "$TRACES_DATASET" >/dev/null

for conc in $CONCS; do
    out=$RUN_DIR/c$conc
    render "$conc" "$out"
    boot "$out"
    start_proxy "$out"
    aiperf_command "$conc" "$out"
    printf '%s ' "${AIPERF_ENV[@]}" "${AIPERF_CMD[@]}" > "$out/benchmark_command.txt"
    echo "[agentx] conc $conc: replaying for ${DURATION}s after warmup"
    set +e
    env "${AIPERF_ENV[@]}" "${AIPERF_CMD[@]}" > "$out/benchmark.log" 2>&1 &
    AIPERF_PID=$!
    # Stop AIPerf early if either the server or the proxy exits.
    while kill -0 "$AIPERF_PID" 2>/dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[agentx] conc $conc: server exited during the replay; stopping AIPerf" >&2
            kill -TERM "$AIPERF_PID" 2>/dev/null
            sleep 30
            kill -KILL "$AIPERF_PID" 2>/dev/null
            break
        fi
        if [ -n "$PROXY_PID" ] && ! kill -0 "$PROXY_PID" 2>/dev/null; then
            echo "[agentx] conc $conc: proxy exited during the replay; stopping AIPerf" >&2
            kill -TERM "$AIPERF_PID" 2>/dev/null
            sleep 30
            kill -KILL "$AIPERF_PID" 2>/dev/null
            break
        fi
        sleep 10
    done
    wait "$AIPERF_PID"
    rc=$?
    set -e
    stop_all
    [ "$rc" -eq 0 ] || echo "[agentx] conc $conc: AIPerf exited $rc; see $out/benchmark.log" >&2
    "$PYTHON" "$SUMMARY_SCRIPT" "$out/aiperf_artifacts" --chips "$CHIPS" \
        --concurrency "$conc" | tee "$out/summary.txt" || true
done
