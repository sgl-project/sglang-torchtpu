# DeepSeek-V4.1-Flash AgentX c4-c16 on tpu7x: FP8 Engram on the v14 base (v3, 2026-12-16)

Branch `agentx/dsv41-flash-v14-v3-20261216`. It holds one recipe per concurrency that reproduces the best AgentX
points measured on the v14 merged base with FP8 Engram tables, at c4, c8 and c16, on one tpu7x 2x2x1 host (4 chips,
8 devices). It also holds opt-in variants for two default-off changes. All points come from the Perf Lab AgentX case
AX-2 (loop CAM-2), and each was one 3600 s window.

The tree is the base `agentx/dsv41-flash-v14-merged-v2-20261215` (`4ab73fc910`, Perf Lab base B5, which contains the
v2 branch and its recipes, see `agentx-v2.md`) plus three commits:

| Commit | Perf Lab tree | What it adds | Points |
|---|---|---|---|
| (base) `4ab73fc910` | `base-4ab73fc910` | layout 2 + verify megakernel + r15n-m paths + FP8 Engram recipe helpers + `SEGMENT_TOKEN_CACHE`, all on the v14 stack | c4, c8, c16 defaults |
| `6d3109b02f` = cherry-pick of `17d3ac9071` | `v14-n2` | N2: `SGLANG_OPT_STREAM_BEFORE_RETIRE`, default off. A decode step streams its outputs before it releases its finished requests (host only) | `c4_n2`, `c8_n2`, `c16_n2` |
| `6b5303b073` = cherry-pick of `85b67f65f1` | `v14-split` | The verify megakernel flushes the deferred writer's rows in an `ENGRAM_SPLIT_CUT` head (only reached with `SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT=1`) | `c16_split` |
| tip | | the v3 recipes, this file, the check script and its test | |

Each Perf Lab tree is the base plus one commit. Both cherry-picks applied without conflict and have the same patch-id
as the tree's commit.

**Status.** The defaults follow the user's decision of 2026-12-15: FP8 Engram at every concurrency, no MXFP4. None of
them is adopted in Perf Lab (the last adoptions are AD-14, c4 r11x, and AD-15, c16 pdi 32, both MXFP4 on older
trees). Every point ran with **simulated** speculative acceptance (`SGLANG_SIMULATE_ACC_LEN=3.51`). The c4 / c8 / c16
defaults ran exactly this code with the two opt-in flags off.

## Results

AgentX (AIPerf `inferencex-agentx-mvp`), 3600 s window, 10 warmup requests per lane, simulated acceptance (AL 3.51),
0 failed requests in every window. tok/s/chip is total (input + output) tokens per second over the 4 chips.
Interactivity is the per-user decode rate (tokens/s), higher is better. Host type: `dev` = tpu-dev 8-chip workers,
`tpuq` = tpuq reservations (both tpu7x 2x2x1, different hosts: **compare points within one host type**).

### Defaults (FP8 Engram)

| Conc | Recipe (`deepseek_v41_flash_agx_v3_...`) | Run | Trial | Host | tok/s/chip | out tok/s/chip | p50 / p90 interactivity | p90 TTFT (s) | p90 E2E (s) | KV pool (tokens) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| c4 | `c4` | R-206 | T-501 | tpuq | 11,403 | 76.8 | 1018.5 / 837.8 | 0.35 | 3.9 | 3,958,016 |
| c8 | `c8` | R-210 | T-519 | tpuq | 17,907 | 120.0 | 899.7 / 672.7 | 0.78 | 4.1 | 3,902,720 |
| c16 | `c16` | R-208 | T-520 | dev | 28,877 | 185.1 | 804.5 / 607.9 | 6.70 | 8.9 | 3,723,264 |
| c32 | none (see below) | | | | | | | | | |

The defaults share one env: the v2 c4 default's (r15n-m = `R11X_ENV` + `R15N_M_ENV`), the tree-logic switches, FP8
Engram with both layers in HBM (`FP8_ENV`, `mem_fraction_static` 0.87, `prefill_max_requests` 4) and
`SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE=1`. Per concurrency: pdi 32 / 48 / 64; c8 and c16 add
`L2_VERIFY_MK_EXPECT=none`; c16 runs `max_running_requests` 16 with buckets 1 / 2 / 4 / 8 / 16.

Comparisons (same host type, same base unless named):

- **c4:** without the token cache (T-491, R-201) 10,709 at p90 835.7, TTFT 0.67 s: the cache gives +6.5% tok/s and
  halves TTFT at flat p90. The same settings with MXFP4 Engram (T-490, R-202, the v2 c4 default on this base) 11,007 at
  p90 827.7, E2E 4.4 s. The v2 c4 point on its own tree (R-170, tpuq) was 11,149 at p90 831.1.
- **c8:** T-495 (R-200), the same settings without the token cache: 18,052 at p90 676.6, TTFT 0.88 s. The cache is flat
  at c8 (-0.8% tok/s, -0.6% p90). It stays on for one setting across concurrencies: it is host-only and bitwise.
- **c16:** without the token cache (T-497, R-198) 28,549 at p90 607.1, TTFT 7.0 s, E2E 9.5 s. The old-base MXFP4 best
  (T-444, R-185, tree `b4-mk2-cov-r15n-m-l2`, pdi 64): 29,938 at p90 623.7, TTFT 2.77 s, E2E 5.8 s. Against it, the
  FP8 default gives -3.5% tok/s, -2.5% p90 interactivity, p90 TTFT +3.9 s and p90 E2E +3.1 s (under the 7 s callout).

**c16: FP8 shrinks the KV pool, so prefix hits fall.** FP8 tables take more HBM per rank than MXFP4. At c16 the pool is
3.72M tokens against 8.60M for MXFP4 (R-185), and the prefix-cache hit rate (TP0, profiling window) falls from 97.3%
(T-444) to 92.4% (T-497): 2.7x the new tokens to prefill (518K vs 191K per minute). That is the TTFT and E2E gap above.
It also widens over the hour: per 10-minute bucket, T-497's hit rate went 93.9 / 91.1 / 92.6 / 93.2 / 93.1 / 90.3%
while its new tokens per bucket rose from 3.37M to 7.59M (running contexts grow, the cache shrinks); a longer run is
likely worse. c4 and c8 do not show this: their FP8 runs track the MXFP4 runs bucket by bucket (97-99% hits; pools
3.96M / 3.90M, peak use 0.25-0.36). Host-RAM KV offload (DSv4.1 HiCache, pending below) is the lever being built for it.

**c32: no v3 recipe.** No FP8 point was measured at c32, and c32 work is stopped (user, 2026-12-15). With both FP8
Engram layers in HBM, the c32 pool would be about 3.7M tokens, under 32 x 128K = 4.19M. The c32 recipe stays the v2
one, unchanged: `deepseek_v41_flash_agx_v2_c32` (MXFP4, R-171, tree `b4-mk2-cov-l2c16c32`).

### Opt-in variants (flags default off)

| Conc | Recipe | Run | Trial | Tree | Host | tok/s/chip | p50 / p90 interactivity | p90 TTFT (s) | p90 E2E (s) | Against (same settings without it) |
|---|---|---|---|---|---|---:|---:|---:|---:|---|
| c4 | `c4_n2` | R-211 | T-521 | `v14-n2` | tpuq | 11,764 | 1008.2 / 837.7 | 0.40 | 4.2 | R-206 (the c4 default): 11,403 @ 837.8: +3.2% tok/s, flat p90 |
| c8 | `c8_n2` | R-213 | T-522 | `v14-n2` | tpuq | 17,816 | 896.4 / 665.5 | 0.70 | 4.1 | R-210 (the c8 default): 17,907 @ 672.7: -0.5% tok/s, -1.1% p90 |
| c16 | `c16_n2` | R-207 | T-512 | `v14-n2` | dev | 28,616 | 812.7 / 599.3 | 7.31 | 9.9 | R-198: 28,549 @ 607.1: +0.2% tok/s, -1.3% p90 |
| c16 | `c16_split` | R-205 | T-503 | `v14-split` | dev | 29,256 | 650.4 / 549.6 | 4.74 | 7.8 | R-198: 28,549 @ 607.1: +2.5% tok/s, -9.5% p90 |

- **N2** measured flat on p90 at every concurrency (same-config windows vary by about +-4% in tok/s and ~2% in p90).
  `c4_n2` and `c8_n2` are the default plus N2 (T-521, T-522). The c16 N2 trial ran without the segment token cache,
  so `c16_n2` is the c16 default **without** the cache, plus N2. Without the cache, N2 gave at c4 11,084 at p90 837.5
  (T-500, R-204) against 10,709 at p90 835.7 (R-201), and at c8 17,876 at p90 687.9 (T-518, R-209) against 18,052 at
  p90 676.6 (R-200).
- **Engram split** (`c16_split`): layer 14's FP8 table stays on the host (`ENGRAM_HBM=first`, the verify cut before it,
  its rows staged early, `ENGRAM_STAGE_IN_VERIFY=0`), which leaves an 11.36M-token pool and MXFP4-like prefix hits. It
  wins tok/s and TTFT but loses 9.5% p90 interactivity: the split adds ~1 ms of host work per decode step (two launches
  instead of one, the hash program and glue, single-threaded gathers) and loses commit-in-verify. Not the default; the
  split-fix ladder (pending below) works on that step cost.

## Accuracy

| Config | Gate (GSM8K-1319 x3 on one boot, real acceptance, chat, thinking off, max_tokens 1024, temperature 0) |
|---|---|
| FP8 Engram c4 (T-502, R-203, tpuq) | 1278 / 1273 / 1275 of 1319 (96.89 / 96.51 / 96.66%, mean 96.69%); real AL 4.268 / 4.266 / 4.267; megakernel 8 of 8 segments engaged; checks ok |
| r15n-m MXFP4 c4, reference (T-436, R-181) | 1278 / 1279 / 1279; real AL 4.280 / 4.264 / 4.264 |
| FP8 Engram c4, second boot (T-526, R-212, tpuq, same config as T-502) | 1275 / 1275 / 1274 (96.66 / 96.66 / 96.59%); real AL 4.256 / 4.287 / 4.270; megakernel 8 of 8 segments engaged; checks ok |

Over both FP8 boots: 7,650 of 7,914 (96.66%), against R-181's 3,836 of 3,957 (96.94%), -0.28 pt (about 4 questions
per pass); Perf Lab recorded T-502 as a provisional pass (-0.05 pt against the r15n-m MXFP4 family). Both FP8 gates
ran T-491's settings without `mem_fraction_static` 0.87 (pool size only) and without the token cache (bitwise, host
only). The gate runs the c4 recipe (`max_running_requests` 4, verify buckets up to 24 rows), so the c8 / c16 buckets
(36+ rows, megakernel unfused) have no GSM8K gate, nor does the split.

## Pending (not on this branch)

As of 2026-12-16 ~02:00 UTC:

- **DSv4.1 HiCache** (host-RAM KV tier for c16): branches `agentx/A-1697-dsv41-hicache` (`81164e6ca0`) and
  `agentx/A-1706-dsv41-hicache2` (`35ebbc3a40`, Perf Lab tree `v14-hicache2`), flags `SGLANG_TPU_DSV41_HICACHE*`
  default off, CPU-proven. Its c16 window T-528 (FP8 + HiCache, 6M host tokens per rank, write-through) started on
  tpuq at 01:59 UTC (its tpuq reference T-527, c16 FP8 both-in-HBM, failed: the benchmark exited 6). Left out until
  T-528 has booted, served and been measured.
- **Engram split-fix ladder** (Perf Lab workers A-1723 / A-1724 / A-1725, started 01:09 UTC): worker-issued H2D,
  prefill host hash + prefetch, and the layer-14 hash in the draft program with one verify program, each a default-off
  flag on its own branch off `v14-split` (e.g. `a1723/v14-split-w1`). The builds are done; their step-harness arms
  (T-539, T-540 running, T-541 queued) and the baselines (T-534 both-in-HBM, T-536 split) have no result yet, and no
  AgentX window has run on them.

## Recipes

Each recipe is its source trial as one launcher config (`deepseek_v41_flash_agx_v2_common.build`, as in v2):

1. the base recipe `deepseek_v41_flash_dspark_c<N>` (on this branch it renders as on the trial's tree);
2. what the Perf Lab kit adds to every AgentX boot: `enable_metrics` false, `decode_log_interval` 40, the log /
   offline env and simulated acceptance (`SIM_ACCEPTANCE_ENV`);
3. the trial's runtime env (`ENV`) and `SERVER_ARGS_PATCH` (`SERVER_ARGS`; the FP8 server args come from
   `deepseek_v41_flash_fp8_engram.apply_fp8_engram(cfg, prefill_max_requests=4, mem_fraction_static=0.87)` on the
   base recipe);
4. at c4 only, the kit's KV pool pin `max_total_tokens` 10800128. Under FP8 it does not bind (the HBM-sized pool is
   ~3.96M tokens), so it changes nothing; the recipes keep it because the kit passed it.

`SOURCE` names the trial, run, tree and base recipe. `KIT_SETTINGS` holds the kit-side settings that are not in the
server config: `CPU_PIN=main-isolate`, the 3600 s window and, on `c8`, `c4_n2` and `c8_n2`, `DSV41_TIER2=shm`, which
places the kit's compile cache (boot only) and did not take effect on T-519, T-521 or T-522 (Perf Lab passes it to the
kit from 2026-12-16 01:33 UTC).

| Recipe | Env on top of the base (`SGLANG_TPU_DSV41_` prefix left out) | Server args |
|---|---|---|
| `c4` | `V3_ENV` + `SEGMENT_TOKEN_CACHE=1` | FP8, pdi 32, max_total_tokens 10800128 |
| `c8` | `V3_ENV` + `L2_VERIFY_MK_EXPECT=none` + `SEGMENT_TOKEN_CACHE=1` | FP8, pdi 48 |
| `c16` | `V3_ENV` + `L2_VERIFY_MK_EXPECT=none` + `SEGMENT_TOKEN_CACHE=1` | FP8, pdi 64, max_running 16, `tpu_compile_bs` [1, 2, 4, 8, 16], `torch_compile_max_bs` 16 |
| `c4_n2` / `c8_n2` | as `c4` / `c8`, plus `SGLANG_OPT_STREAM_BEFORE_RETIRE=1` | as `c4` / `c8` |
| `c16_n2` | as `c16` without `SEGMENT_TOKEN_CACHE`, plus `SGLANG_OPT_STREAM_BEFORE_RETIRE=1` | as `c16` |
| `c16_split` | as `c16` without `SEGMENT_TOKEN_CACHE`, plus `SPLIT_ENV` (`ENGRAM_HBM=first`, `ENGRAM_HBM_DEVICE_HASH=1`, `ENGRAM_SPLIT_CUT=1`, `ENGRAM_SPLIT_STAGING_EARLY=1`, `ENGRAM_STAGE_IN_VERIFY=0`) | as `c16` |

`V3_ENV` = `R11X_ENV` + `R15N_M_ENV` (the v2 c4 default's seven r15n-m keys) + `V2_LOGIC_ENV` + `FP8_ENV`.
`FP8_ENV` = `ENGRAM_HBM_FP8_WORDS`, `ENGRAM_HBM_HOST_ASSEMBLE`, `ENGRAM_HBM_RELEASE_HOST_TABLES`, `DECODER_TAIL_CAP`,
`ENGRAM_HBM_SC_GATHER`, `ENGRAM_HBM_SPREAD_PAD` (all 1) and `ENGRAM_TABLE_DIR=""`. FP8 = the model override without
`engram_embed_quant` (the tables stay the checkpoint's FP8), `mem_fraction_static` 0.87 (the HBM the decoder-tail cap
gives back) and `prefill_max_requests` 4 (the tail cap's precondition). The v2 recipes and the
`deepseek_v41_flash_dspark_c<N>` recipes are unchanged.

### Check: each recipe renders to its trial's config

`agentx_v3_check.py` renders each trial as the kit did: the base recipe from the git tree of `benchmark/tpu/recipe`
recorded for the trial (`recipe_tree` in `agentx_v3_trials.json`; all seven trial trees have the base's, `977a44b18c`),
then the kit's patches, the trial's `--env` / `--set` overrides and the c4 pool pin. It then renders the v3 recipe at
HEAD and diffs every server arg and env key, including the Engram table dir and the tree-logic switches, and compares
the kit-side keys with `KIT_SETTINGS`. The trial configs are in `agentx_v3_trials.json`, copied from the Perf Lab
database (read 2026-12-16 ~02:00 UTC), with the comparison points under `references`. The v3 trials ran kit
pod-r33 / pod-t10, whose `render_config.py` is byte-identical to pod-r30's, which v2 checked against a real as-run
render (R-112); the c4 pin logic is unchanged.

    $ python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/agentx_v3_check.py
    deepseek_v41_flash_agx_v3_c4           <- T-501 (R-206, base-4ab73fc910 4ab73fc910): EMPTY DIFF (45 server args, 176 env keys compared)
    deepseek_v41_flash_agx_v3_c8           <- T-519 (R-210, base-4ab73fc910 4ab73fc910): EMPTY DIFF (45 server args, 170 env keys compared)
    deepseek_v41_flash_agx_v3_c16          <- T-520 (R-208, base-4ab73fc910 4ab73fc910): EMPTY DIFF (45 server args, 177 env keys compared)
    deepseek_v41_flash_agx_v3_c16_split    <- T-503 (R-205, v14-split 85b67f65f1): EMPTY DIFF (45 server args, 178 env keys compared)
    deepseek_v41_flash_agx_v3_c4_n2        <- T-521 (R-211, v14-n2 17d3ac9071): EMPTY DIFF (45 server args, 177 env keys compared)
    deepseek_v41_flash_agx_v3_c8_n2        <- T-522 (R-213, v14-n2 17d3ac9071): EMPTY DIFF (45 server args, 171 env keys compared)
    deepseek_v41_flash_agx_v3_c16_n2       <- T-512 (R-207, v14-n2 17d3ac9071): EMPTY DIFF (45 server args, 177 env keys compared)
    7 of 7 recipes match their trial

Left out of the comparison because they come from the pod: `model_path`, the admin key and the host-timing plugin's
`DSV41_P0_TIMING_DIR`. `test/registered/unit/test_tpu_dsv41_agentx_v3_recipes.py` runs this check, and it also checks
each recipe's `ENV` / `SERVER_ARGS` / `KIT_SETTINGS` against the snapshot without git history.

## Reproduce

As in `agentx-v2.md` (server venv pins, model snapshot, Rust TreeCore, tcmalloc, the kit or the by-hand server +
affinity proxy + AIPerf steps), with these changes:

- **No MXFP4 table conversion.** The v3 recipes read the checkpoint's own FP8 Engram tables and set
  `SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=""`, which overrides an exported MXFP4 table dir. Do not export one for v3.
- **Kit:** the v3 points ran kit `/cache/work3/dsv41/kit/pod-r33` (dev) and `/work/haolin/dsv41/kit/pod-t10` (tpuq).
  Stage this branch as a tree and set `PERFLAB_TRIAL_CONFIG` to the trial's `config` from `agentx_v3_trials.json`, with
  `TREE` set to the staged name.
- **By hand:** `python3 -m benchmark.tpu.launch_server --config
  recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v3_c16.py` (or `_c4`, `_c8`, an opt-in variant). Run
  AIPerf at the recipe's concurrency; keep the window plus its tail clear of 00:00 UTC.
- **Boot time:** FP8 cold boots took 5,786-6,227 s on tpuq (T-495, T-491; tier-2 cache on NFS, per-entry lock
  staircases) and 2,402-2,643 s on dev (T-499, T-497).

## Known caveats

- **Not bitwise at any concurrency.** r15n-m's expert replicas move some expert picks to another rank, whose bf16
  partial sum rounds differently, and the FP8 Markov head can change drafts at near-ties. The GSM8K gate covers c4.
- **c8 and c16 run the FP8 Markov head.** The universal recipe's stored-precision rule (`DRAFT_PRECISION_EXCEPTIONS`)
  allows `MARKOV_FP8_HEAD` at c4 only; the c8 / c16 trials set it. Under simulated acceptance the draft's precision
  does not change the measured AL, so its real-acceptance cost at c8 / c16 is unmeasured.
- **c16 TTFT and prefix hits** (above): the c16 FP8 default trades ~3.9 s of p90 TTFT and ~5 pt of prefix hits
  against MXFP4 for the FP8 tables.
- **c8 and above need the megakernel boot check relaxed** (`L2_VERIFY_MK_EXPECT=none`), as in v2.
- **Code on this branch vs where a point ran.** The defaults ran on the base (`4ab73fc910`); this branch adds N2 (flag
  off: host only, and the TPU compile-cache digest is unchanged) and the split flush (reached only with
  `ENGRAM_SPLIT_CUT=1`). Each opt-in variant ran on the base plus its own commit; here it also carries the other one,
  flag off. No AgentX window has run on this exact tree.
- **Simulated acceptance.** Real acceptance on GSM8K was AL ~4.27 (above the simulated 3.51), but that is a different
  workload; the AgentX numbers are only for AL 3.51.
- **Measurement harness.** The measured boots also loaded the kit's host-timing plugin and the lowered-graph store
  (boot time only), as in v2.

## Files

- `deepseek_v41_flash_agx_v3_common.py`: `R15N_M_ENV`, `FP8_ENV`, `SEGMENT_TOKEN_CACHE_ENV`, `V3_ENV`,
  `fp8_server_args`, `server_args`, `C16_SERVER_ARGS` (on top of v2's `R11X_ENV`, kit settings and `build`).
- `deepseek_v41_flash_agx_v3_c4.py`, `_c8.py`, `_c16.py`: the defaults. `_c4_n2.py`, `_c8_n2.py`, `_c16_n2.py`,
  `_c16_split.py`: the opt-in variants.
- `agentx_v3_trials.json`: the source trials' configs and metrics, and the comparison points (Perf Lab, 2026-12-16).
- `agentx_v3_check.py`: the render check above (reuses `agentx_v2_check.py`).
- `test/registered/unit/test_tpu_dsv41_agentx_v3_recipes.py`: its CPU test.
