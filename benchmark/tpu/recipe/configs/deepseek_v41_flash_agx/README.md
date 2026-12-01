# DeepSeek-V4.1-Flash AgentX recipes

`deepseek_v41_flash_dspark_c<N>.py` is the AgentX serving recipe for concurrency `N`
(`c4` … `c256`) on one `tpu7x` 2x2x1 host (4 chips / 8 TensorCores), attention DP8 /
EP8 with bundled DSpark speculative decoding. Each builds on:

- `deepseek_v41_flash.py` — 1M-context text serving (DP8/EP8, direct tracer, SPMD
  compile, shared host Engram table).
- `deepseek_v41_flash_dspark.py` — bundled DSpark (block size 5), fused EP MoE v2,
  vocab-parallel LM head, encoder + decoder SWA bounded replay, DP prompt-backlog
  routing (`SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED=1`), spec-step host pipelining, and
  optional `tcmalloc` preload.
- `deepseek_v41_flash_dspark_agentx.py` — AgentX sizing (`context_length=1048576`,
  radix cache + encoder SWA replay, `chunked_prefill_size=8192`,
  `max_running_requests=128`, `schedule_policy="fcfs"`).

Each per-concurrency file overrides only what its concurrency needs:

| Recipe | `max_running_requests` (per rank) | `tpu_compile_bs` | `chunked_prefill_size` (per rank) | Extra overrides |
| --- | --- | --- | --- | --- |
| `deepseek_v41_flash_dspark_c4.py` | 128 (16) | `[1, 2, 4, 8, 16, 32, 64]` | 16384 (2048) | `prefill_decode_interval_min_bs=8` |
| `deepseek_v41_flash_dspark_c8.py` | 128 (16) | `[8, 16, 32, 64]` | 8192 (1024) | — (base AgentX) |
| `deepseek_v41_flash_dspark_c16.py` | 128 (16) | `[1, 2, 4, 8, 16, 32, 64]` | 16384 (2048) | — |
| `deepseek_v41_flash_dspark_c32.py` | 128 (16) | `[8, 16, 32, 64]` | 8192 (1024) | `SGLANG_SET_CPU_AFFINITY=1` |
| `deepseek_v41_flash_dspark_c64.py` | 256 (32) | `[8, 16, 32, 64]` | 8192 (1024) | `SGLANG_SET_CPU_AFFINITY=1` |
| `deepseek_v41_flash_dspark_c128.py` | 384 (48) | `[8, 16, 32, 64]` | 8192 (1024) | `SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE=131072`, `SGLANG_SET_CPU_AFFINITY=1` |
| `deepseek_v41_flash_dspark_c256.py` | 512 (64) | `[8, 16, 32, 64]` | 8192 (1024) | `SGLANG_SET_CPU_AFFINITY=1` |

After its own lines, each per-concurrency recipe calls
`apply_universal(CONFIG, name="c<N>", except_={...})` from
`deepseek_v41_flash_dspark_universal.py`, which adds the env set and server args
shared by every concurrency (including `SGLANG_SET_CPU_AFFINITY=1`, the HBM MXFP4
Engram tables and the Rust radix TreeCore); `except_` names the shared keys a recipe
skips, with the reason.

## One-command AgentX sweep (`run_agentx.sh`)

`run_agentx.sh` runs the full loop for each concurrency point: renders the config
with AgentX harness settings (`--enable-metrics`, `--enable-cache-report`,
`SGLANG_TIMEOUT_KEEP_ALIVE=900`, `SGLANG_SIMULATE_ACC_LEN=3.51`), boots the server
on `:30000`, starts `affinity_proxy.py` on `:30001`, replays
`semianalysis_cc_traces_weka_062126` with the pinned SemiAnalysis AIPerf revision
(`754356e9a39a`) in an isolated `uv` venv, writes `summary.txt` / `summary.json`,
and stops both processes.

The shared env set (`deepseek_v41_flash_dspark_universal.py`) serves MXFP4 Engram
tables, so every run needs `ENGRAM_TABLE_DIR` (or
`SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR`): the directory, local or `gs://...`, of the
table export from
`python sglang_tpu/models/deepseek_v41/engram_mxfp4_convert.py --layout engram-only`
(one file per Engram table, named like the checkpoint shard it replaces). The examples
below assume it is exported in the shell.

```bash
export ENGRAM_TABLE_DIR=gs://bucket/dsv41-engram-mxfp4

# Full canonical sweep (c4 .. c256, 3600s profiling per point):
MODEL=/weights/DeepSeek-V4.1-Flash \
    benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh

# Single concurrency or subset:
CONCS="32 64" MODEL=/weights/DeepSeek-V4.1-Flash \
    benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh

# Fast 20-minute smoke run (1 warmup request per lane):
FAST=1 CONCS=4 MODEL=/weights/DeepSeek-V4.1-Flash \
    benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh

# Streaming weights from GCS with a local tokenizer copy:
MODEL=gs://bucket/DeepSeek-V4.1-Flash TOKENIZER=/local/DeepSeek-V4.1-Flash \
    CONCS=32 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh

# Real DSpark acceptance (disables SGLANG_SIMULATE_ACC_LEN):
EVAL=1 CONCS=32 MODEL=/weights/DeepSeek-V4.1-Flash \
    benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh

# CPU dry-run: render server_config.json, launch_plan.json, proxy_command.txt,
# and benchmark_command.txt without touching TPU hardware or installing AIPerf:
PRINT_ONLY=1 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
```

Useful environment overrides:

- `ENGRAM_TABLE_DIR`: the MXFP4 Engram table export (required; see above). The
  runner exports it as `SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR` before rendering and stops
  before booting when the rendered config still holds the recipe's `REQUIRED:`
  placeholder (`PRINT_ONLY=1` only warns).
- `CONCS`: space-separated concurrencies (default `"4 8 16 32 64 128 256"`).
- `SERVER_PORT` / `PROXY_PORT`: server and proxy ports (default `30000` / `30001`).
- `USE_PROXY`: `1` (default) routes AIPerf through `affinity_proxy.py`; `0` sends
  requests straight to the server.
- `DURATION` / `WARMUP_REQUESTS_PER_LANE`: profiling duration in seconds (default
  `3600`; AgentX requires `>= 900` for `submission_valid=true`) and warmup per lane
  (default `10`). `FAST=1` sets `1200` and `1`.
- `SIMULATE_ACC_LEN`: simulated DSpark acceptance length (default `3.51`); set
  `EVAL=1` or `SIMULATE_ACC_LEN=""` to use real acceptance.
- `SERVER_ARGS_PATCH` / `SERVER_ARGS_DROP` / `RUNTIME_ENV_PATCH` / `RUNTIME_ENV_DROP`:
  JSON objects (patch) or space-separated key lists (drop) applied before dry-run
  and launch.
- `RUN_DIR`: output directory (default `agentx_runs/deepseek_v41_flash/<utc-stamp>`).
  Each `c<N>/` directory contains `server_config.json`, `launch_plan.json`,
  `server.log`, `proxy.log`, `proxy.jsonl`, `proxy_summary.json`,
  `benchmark_command.txt`, `benchmark.log`, `aiperf_artifacts/`, `summary.txt`,
  and `summary.json`.

## Manual server + session affinity (`affinity_proxy.py`)

You can launch any concurrency recipe directly (either by file or via
`--concurrency`):

```bash
python3 -m benchmark.tpu.launch_server \
    --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c64.py

# Equivalent via --concurrency:
python3 -m benchmark.tpu.launch_server \
    --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_agentx.py \
    --concurrency 64
```

With attention DP every rank keeps its own radix cache, so an agentic session must
reach the same rank turn after turn to hit its prefix. `affinity_proxy.py` (stdlib
`asyncio`, no extra dependencies) sits in front of the server and pins each
conversation (and its subagents) to one DP rank through the `X-Data-Parallel-Rank`
header, using the Dynamo session headers AIPerf sends. Combined with
`SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED=1` on the server, continuations stay on their
cached rank while uncached prompts can still rebalance away from backlogged ranks.

```bash
# Server on :30000 (one of the recipes above), proxy on :30001
python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/affinity_proxy.py \
    --port 30001 --upstream-port 30000 --dp 8 \
    --log proxy.jsonl --summary proxy_summary.json

# Client: point AIPerf at the proxy and have it send the session headers
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
    aiperf profile --url http://localhost:30001 \
    --server-metrics http://localhost:30000/metrics ...
```

`--dp` must match the server's attention DP size. Requests without a session header
are forwarded unpinned (the server's DP dispatcher places them).

## Testing

CPU-only checks (no TPU required):

```bash
# Unit tests for recipe resolution, per-concurrency invariants, proxy routing,
# and run_agentx.sh PRINT_ONLY rendering:
python3 -m unittest benchmark.tpu.test_launch_server -v

# Syntax check + dry-run plan for all concurrencies:
bash -n benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
PRINT_ONLY=1 RUN_DIR=/tmp/dsv41_agx_dryrun \
    benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/run_agentx.sh
```
