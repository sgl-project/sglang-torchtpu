# Muse Spark AgentX on one TPU v7 host

These files reproduce the Muse Spark Dec 2 AgentX TP8 sweep at concurrency 1,
4, 8, 16, 22 and 32 on one tpu7x 2x2x1 host (4 chips, 8 TensorCores, tp8).

| File | What it is |
| --- | --- |
| `agentx.py` | Profile table and `config_for(conc)`, on top of `agentx_base.py` and `server.py`. |
| `agentx_c<N>.py` | Server config of one swept point (`CONFIG = config_for(N)`). |
| `windowed_draft.py` | Writes the windowed DFlash2 draft directory (`is_hybrid_swa`, all-SWA pattern). |
| `run_agentx.sh` | Sweep driver: render, boot, replay with AIPerf, summarize, stop. |
| `agentx_summary.py` | Headline metrics from one AIPerf run. |
| `pd_agentx.sh` | One P/D engine with the settings of the P/D runs (below). |

`agentx_base.py` is the single-session (cc=1, 256K) base; `agentic.py` is the
P/D-capable `get_config(concurrency, mode)` recipe. The EP megakernel single-host
AgentX recipe lives in `../muse_spark_ax/`.

## Per-concurrency config

All points: tp8, ep1 (TP mode), fp8 KV in `SEQ_ALONG_LANE`, 256-token pages,
`mem_fraction_static` 0.95, `prefill_chunk_share_min_tokens` 1024, DFlash2 draft
(windowed) on the experimental spec worker with acceptance pinned to the AgentX
golden length (`--eval` / `EVAL_ONLY=1` verifies for real).

| Conc | Running | Verify tokens | Simulated AL | Interval (adaptive) | Prefill chunk | `tpu_compile_bs` | `MK_MAX_ROWS` | Host KV (HiCache) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 8 | 4.05 | 128 | 4096 | 1-2 | - | ratio 2.0, write-back |
| 4 | 1 | 4 | 3.06 | 128 | 4096 | 1 | - | ratio 2.0, write-back |
| 8 | 2 | 4 | 3.06 | 128 | 4096 | 1-2 | - | ratio 2.0, write-back |
| 16 | 16 | 4 | 3.06 | 256 | 8192 | 1-12, 16 | 64 | 72 GB/rank (SWA 0.3), write-through, sessions |
| 22 | 16 | 4 | 3.06 | 256 (min-bs 6 -> 8) | 8192 | 1-12, 16 | 64 | 72 GB/rank (SWA 0.3), write-through, sessions |
| 32 | 20 | 4 | 3.06 | 64 (min-bs 6 -> 8) | 8192 | 1-20 | 80 | 72 GB/rank (SWA 0.3), write-through, sessions |

## Running

From the repo root, inside the TPU container image:

```bash
benchmark/tpu/recipe/configs/muse_spark/run_agentx.sh
```

Useful overrides:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CONCS` | `1 4 8 16 22 32` | Concurrencies to sweep |
| `DURATION` | `3600` | Profiling seconds (AgentX requires >= 900) |
| `FAST` | `0` | `1`: 1200 s profiling, 1 warmup request per lane |
| `EVAL_ONLY` | `0` | `1`: verify for real (`agentx.py --eval`, strips simulated AL) |
| `MK_PREFILL` | `1` | `0`: disable megakernel prefill (`--no-mk-prefill`) |
| `MK_QBLOCK` | `256` | Block-256 requantized fp4 experts (`0` off) |
| `MOE_MODE` | `tp` | `ep`: EP8 experts on `decode/spep` and `prefill/spep` |
| `PRINT_ONLY` | `0` | `1`: render launch plan and AIPerf command without booting |

### One point by hand

```bash
python3 -m benchmark.tpu.recipe.configs.muse_spark.windowed_draft
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python3 -m benchmark.tpu.launch_server --config recipe/configs/muse_spark/agentx_c22.py
```

## P/D disaggregation

`pd_agentx.sh <spep|pp> <prefill|decode>` starts one P/D engine on one tpu7x 2x2x1
host. `spep` is a TP8 prefill on the SP + EP megakernel, `pp` a PP8 prefill with the
buffered hand-off. The decode is TP8 in both. Use the same first argument on every host.

```bash
benchmark/tpu/recipe/configs/muse_spark/pd_agentx.sh pp prefill            # host 0
benchmark/tpu/recipe/configs/muse_spark/pd_agentx.sh pp decode             # hosts 1 and 2
benchmark/tpu/recipe/configs/muse_spark/pd_agentx.sh pp decode --dry-run   # print the config
```

The runs behind these settings used one prefill, two decodes, 80 client lanes, 900 s, a
router that keeps each session on its decode, and `tpu-sync-torch`
`0.0.1.dev20261112081648`. Draft acceptance is pinned to the AgentX golden length (3.06 at
4 verify tokens), as in the table above.

| Setting | `spep` | `pp` |
| --- | --- | --- |
| Prefill running requests | 16 | 32 |
| Prefill host KV | 80 GB/rank, write-back | 80 GB/rank, write-back with copy-ahead |
| Decode host KV | 84 GB/rank | 72 GB/rank for pushed branches + 6 GB/rank |
| Decode transfer slots | 12 | no limit |
| KV offload to decode DRAM | on | on |
