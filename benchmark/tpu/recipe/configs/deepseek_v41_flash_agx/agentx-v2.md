# DeepSeek-V4.1-Flash AgentX c4-c32 on tpu7x: Layout 2 + verify megakernel (v2, 2026-12-15)

Branch `agentx/dsv41-flash-v13-v2-20261215`. It holds one recipe per concurrency that reproduces the best AgentX
points measured so far at c4, c8, c16 and c32, on one tpu7x 2x2x1 host (4 chips, 8 devices). All points come from
the Perf Lab AgentX case AX-2 (loop CAM-2), and each was one 3600 s window.

The tree is 96 commits on `c0573d5a94` (on `agentx/dsv41-flash-v13`), which merge the three Perf Lab trees the points
ran on. Nothing was rebased:

| Perf Lab tree | Commit | What it adds | Points |
|---|---|---|---|
| `b4-mk2-cov-r11` | `b656208b66` | Layout-2 verify megakernel (r11x: MK knobs, index scorer V-382, Engram / Markov TP8 paths, host cuts); 83 commits on the base | c4 `c4_r11x` (AD-14) |
| `b4-mk2-cov-r15n-m` | `23e8cae59c` | r11 + lowered-graph store trace notes (`8655b4bd46`) + 10 commits: R4 expert replicas, commit-in-verify, FP8 Markov head allowed at c4, TROW operands, top-k fill, replicated embedding, publish top-k defer / slice; all default off | c4 default |
| `b4-mk2-cov-l2c16c32` | `4206f88c44` | r11 + `8655b4bd46` + the c16 / c32 recipes on Layout 2 (DP8 kept as `_c16_dp8` / `_c32_dp8`) | c8, c16, c32 |

`05458f898a` merges `4206f88c44` into `23e8cae59c`. Both are built on `8655b4bd46`, so the merge brings only the
recipe commit, with no conflict. The tip commit adds the v2 recipes, this file, the check script and its test.

**Status.** Adopted in Perf Lab: c4 r11x (AD-14) and c16 at pdi 32 (AD-15). Not adopted: c8, c32 and the c4 r15n-m
config. The defaults were chosen on 2026-12-15: at c4 the r15n-m config, which is **not bitwise and whose accuracy
gate (T-426) is still running**; at c16 pdi 48 (not AD-15's pdi 32) and at c32 pdi 24, both for higher p90
interactivity. Every point ran with **simulated** speculative acceptance
(`SGLANG_SIMULATE_ACC_LEN=3.51`).

## Results

AgentX (AIPerf `inferencex-agentx-mvp`), 3600 s window, 10 warmup requests per lane, simulated acceptance (AL 3.51).
tok/s/chip is total (input + output) tokens per second over the 4 chips. Interactivity is the per-user decode rate
(tokens/s); higher is better. Host type: `dev` = tpu-dev 8-chip workers, `tpuq` = tpuq reservations (both tpu7x
2x2x1).

| Conc | Recipe (`deepseek_v41_flash_agx_v2_...`) | Run | Trial | Tree @ commit | Host | tok/s/chip | out tok/s/chip | p50 / p90 interactivity | p90 TTFT (s) | Window end (UTC) |
|---|---|---|---|---|---|---:|---:|---:|---:|---|
| c4 | `c4_r11x` | R-158 | T-364 = AD-14 | r11 @ `b656208b66` | dev | 10,998 | 74.5 | 987.8 / 809.4 | 0.69 | 12-14 ~07:00 |
| c4 | `c4` = `c4_r15n_m` (default, not bitwise) | R-170 | T-412 | r15n-m @ `23e8cae59c` | tpuq | 11,149 | 75.7 | 1003.6 / 831.1 | 0.67 | 12-15 05:47 |
| c8 | `c8` | R-172 | T-414 | l2c16c32 @ `4206f88c44` | tpuq | 17,554 | 119.1 | 895.6 / 659.2 | 0.84 | 12-15 06:10 |
| c16 | `c16_pdi32` | R-168 | T-410 = AD-15 | l2c16c32 @ `4206f88c44` | dev | 30,039 | 194.8 | 780.8 / 524.0 | 1.73 | 12-15 03:51 |
| c16 | `c16` = `c16_pdi48` (default) | R-173 | T-417 | l2c16c32 @ `4206f88c44` | dev | 29,945 | 194.5 | 800.6 / 580.6 | 2.27 | 12-15 06:37 |
| c32 | `c32_pdi12` | R-169 | T-411 | l2c16c32 @ `4206f88c44` | dev | 59,131 | 341.3 | 405.0 / 203.9 | 7.89 | 12-15 04:09 |
| c32 | `c32` = `c32_pdi24` (default) | R-171 | T-415 | l2c16c32 @ `4206f88c44` | dev | 57,627 | 337.1 | 438.7 / 289.0 | 11.91 | 12-15 06:03 |

Every listed window finished with 0 failed requests. Same-config dev windows vary by about +-4% in tok/s and about
2% in p90: R-158, R-159 and R-160 ran the c4 settings at 10,998, 11,288 and 10,529 tok/s/chip.
dev and tpuq hosts are the same hardware but different hosts, so compare points within one host type.

Trade-offs between the variants:

- c4: r15n-m (R-170) against the AD-14 settings on the same host type (R-157, T-362 = AD-14 on tpuq: 10,593 at p90
  803.8) gives +5.2% tok/s and +3.4% p90 interactivity.
- c16: pdi 48 against pdi 32 gives -0.3% tok/s, +10.8% p90 interactivity and +0.53 s p90 TTFT.
- c32: pdi 24 against pdi 12 gives -2.5% tok/s, +42% p90 interactivity and +4.0 s p90 TTFT.
- c8: the listed pdi 48 point (R-172) against pdi 32 (R-166, T-404: 17,629 at p90 625.0) gives -0.4% tok/s and +5.5%
  p90 interactivity.

Still running when this branch was cut (Perf Lab, 2026-12-15 07:24 UTC): T-419 (c32 pdi 12 +
`SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS=96`), T-428 (c32 pdi 32, queued), T-429 (c8 pdi 64), T-425 (c8 with an
18-row bucket), T-431 (c8 on r15n-m), T-423 (c4 r15n-m without replicas) and T-426 (the r15n-m accuracy gate, below).

## Adoption and accuracy

| Recipe | Perf Lab adoption | Accuracy gate (GSM8K-1319, real acceptance, same boot settings) |
|---|---|---|
| `c4_r11x` | AD-14, on at c4 (2026-12-14) | Passed: T-344 / T-345 / T-348 (AD-14 + `EVAL`): 96.44 / 96.59 / 96.59%, real AL 4.289 / 4.278 / 4.271, megakernel engaged. Reference trees: b4-hostcut3 96.36-96.44%, AL 4.27-4.29 |
| `c4` = `c4_r15n_m` | none (chosen as default 2026-12-15) | Pending: T-426 (3 GSM8K passes on one boot) is running. Not bitwise: an expert that moves to its replica lands in another rank's bf16 partial, and the FP8 Markov head scores in FP8 |
| `c8` | none | None run at c8. Its env is AD-14's (gated at c4) on buckets up to 8 requests |
| `c16_pdi32` | AD-15, on at c16 (2026-12-15) | None run at c16. The base recipe's wide env adds the c4-only keys (Engram TP8 split, not bitwise) at every bucket |
| `c16` = `c16_pdi48`, `c32` = `c32_pdi24`, `c32_pdi12` | none (chosen as defaults 2026-12-15) | None run. pdi is host-only scheduling; the c32 env adds the DP8 c32 adoption's host cuts and `MARKOV_FP8_PRE_GATHER` |

The c4 gate runs at the c4 recipe's `max_running_requests` 4, so it covers verify buckets up to 24 rows only. The
c8 / c16 / c32 buckets above 4 requests (36+ rows, the megakernel unfused) have no GSM8K gate.

## Recipes

Each recipe is its source trial as one launcher config (`deepseek_v41_flash_agx_v2_common.build`):

1. the trial's base recipe `deepseek_v41_flash_dspark_c<N>` (on this branch it renders identically to the trial's
   tree; the check below covers that);
2. what the Perf Lab kit adds to every AgentX boot: `enable_metrics` false, `decode_log_interval` 40,
   `SGLANG_LOG_MS` / `SGLANG_LOG_FORWARD_ITERS` / `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`, and simulated
   acceptance (`SIM_ACCEPTANCE_ENV`);
3. the trial's runtime env (`ENV`) and `SERVER_ARGS_PATCH` (`SERVER_ARGS`);
4. at c4 only, the kit's KV pool pin `max_total_tokens` 10800128.

`SOURCE` names the trial, run, tree and base recipe. `KIT_SETTINGS` holds the kit-side settings that are not in the
server config: `CPU_PIN=main-isolate` and the 3600 s window.

| Recipe | Env on top of the base | Server args |
|---|---|---|
| `deepseek_v41_flash_agx_v2_c4_r11x` | `R11X_ENV` (AD-14) | pdi 32, max_total_tokens 10800128 |
| `deepseek_v41_flash_agx_v2_c4_r15n_m` | `R11X_ENV` + `COMMIT_IN_VERIFY=1`, `COMMIT_IN_VERIFY_BUCKETS=2,4`, `EMBED_REPLICATED=1`, `L2_MK_REPLICAS=dsv41_flash_ep4_c4_replicas_r4.json`, `L2_MK_TROW_OPERANDS=1`, `L2_VERIFY_MK_TOPK_FILL=36`, `MARKOV_FP8_HEAD=1` | pdi 32, max_total_tokens 10800128 |
| `deepseek_v41_flash_agx_v2_c8` | `R11X_ENV` + `L2_VERIFY_MK_EXPECT=none` | pdi 48 (base: max_running 8, buckets 1/2/4/8) |
| `deepseek_v41_flash_agx_v2_c16_pdi32` / `_pdi48` | `R11X_ENV` + `L2_VERIFY_MK_EXPECT=none` | pdi 32 / 48, max_running 16, `tpu_compile_bs` [1, 2, 4, 8, 16], `torch_compile_max_bs` 16 |
| `deepseek_v41_flash_agx_v2_c32_pdi12` / `_pdi24` | `R11X_ENV` + `L2_VERIFY_MK_EXPECT=none` + `C32_ENV` (9 keys) | pdi 12 / 24, max_running 16, `tpu_compile_bs` [1, 2, 4, 6, 8, 16], `torch_compile_max_bs` 16 |

`deepseek_v41_flash_agx_v2_c4`, `_c16` and `_c32` re-export the default variant (`_c4_r15n_m`, `_c16_pdi48`,
`_c32_pdi24`). The `SGLANG_TPU_DSV41_`
prefix is left out above. The existing `deepseek_v41_flash_dspark_c<N>` recipes are unchanged, so Perf Lab trials on
this tree boot what they booted before.

### Check: each recipe renders to its trial's config

`agentx_v2_check.py` renders each trial as the kit did: the trial tree's base recipe from git (`git archive <tree
commit>`), then the kit's patches, the trial's `--env` / `--set` overrides and the c4 pool pin. It then renders the v2
recipe at HEAD and diffs every server arg and env key. The trial configs are in `agentx_v2_trials.json`, copied from
the Perf Lab database. The emulated render was checked against a real one: v1's "as run" config (R-112) re-renders
with an empty diff, pod paths aside.

    $ python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/agentx_v2_check.py
    deepseek_v41_flash_agx_v2_c4               <- T-412 (R-170, b4-mk2-cov-r15n-m 23e8cae59c): EMPTY DIFF (44 server args, 162 env keys compared)
    deepseek_v41_flash_agx_v2_c4_r15n_m        <- T-412 (R-170, b4-mk2-cov-r15n-m 23e8cae59c): EMPTY DIFF (44 server args, 162 env keys compared)
    deepseek_v41_flash_agx_v2_c4_r11x          <- T-364 (R-158, b4-mk2-cov-r11 b656208b66): EMPTY DIFF (44 server args, 155 env keys compared)
    deepseek_v41_flash_agx_v2_c8               <- T-414 (R-172, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 149 env keys compared)
    deepseek_v41_flash_agx_v2_c16              <- T-417 (R-173, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 156 env keys compared)
    deepseek_v41_flash_agx_v2_c16_pdi32        <- T-410 (R-168, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 156 env keys compared)
    deepseek_v41_flash_agx_v2_c16_pdi48        <- T-417 (R-173, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 156 env keys compared)
    deepseek_v41_flash_agx_v2_c32              <- T-415 (R-171, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 162 env keys compared)
    deepseek_v41_flash_agx_v2_c32_pdi12        <- T-411 (R-169, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 162 env keys compared)
    deepseek_v41_flash_agx_v2_c32_pdi24        <- T-415 (R-171, b4-mk2-cov-l2c16c32 4206f88c44): EMPTY DIFF (44 server args, 162 env keys compared)
    10 of 10 recipes match their trial

Left out of the comparison because they come from the pod: `model_path`, the Engram table dir, the admin key, the
host-timing plugin's `DSV41_P0_TIMING_DIR` and the pod's Rust TreeCore extension path. The c32 trials set
`SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION(_SHA256)=""`, which means unset (the image-built extension;
`sglang_tpu/rust_tree_core.py`). `test/registered/unit/test_tpu_dsv41_agentx_v2_recipes.py` runs this check, and it
also checks each recipe's `ENV` / `SERVER_ARGS` against the snapshot without git history.

## Layout

Layout 2 at every concurrency: attention TP8 (attention DP 1), routed experts EP4 x TP2 (`ep_size` 4 of `tp_size` 8,
the local EP4 expert loop up to 64 rows, the push op above), and DSpark speculative decoding with block size 5 (verify
rows 6 per request). The verify's plain layers run in the Layout-2 verify megakernel, one call per segment
(`2-7,8-13,14-19,20-23,24-27,28-31,32-35,36-39`), with the index layers split around the calls. The megakernel
serves 6 / 12 / 18 / 24 verify rows (1-4 requests). Larger decode buckets run the same layers unfused.

## Reproduce

### Setup (once per host)

- Server venv pins, as on the Perf Lab pods: torch_tpu 0.2.1.dev20261028201649, libtpu 0.0.50, jax 0.11.2,
  torch 2.11.0, tpu-sync-torch 1112, transformers 5.19.0.
- Model: DeepSeek-V4.1-Flash snapshot `314113f8a7dadb388215396ba5fbee2c610a04d6`. Export `MODEL=<snapshot dir>`; the
  recipes read it.
- MXFP4 Engram tables: convert them once with `sglang_tpu/models/deepseek_v41/engram_mxfp4_convert.py --layout
  engram-only` per checkpoint shard (the kit's `v11_setup.sh` step 4), then export
  `SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=<dir>`. The pods use `/cache/work3/dsv41/engram-mxfp4-v11`.
- Rust TreeCore: `python3 scripts/tpu/build_rust_tree_core.py` (see `README.md`). Every recipe requires it.
- tcmalloc: the recipes `LD_PRELOAD` `/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4`. Without the library, the
  server runs glibc malloc and can run out of host memory.

### A. With the Perf Lab DSv4.1 kit (how the points were measured)

The kit lives at `/cache/work3/dsv41/kit/pod-r30` on the dev pods and `/work/haolin/dsv41/kit/pod-t7` on tpuq. Stage
this branch as a tree (`pod/stage_tree.sh`), then run one trial per point with `perflab_trial.sh`. Set
`PERFLAB_TRIAL_CONFIG` to the trial's `config` from `agentx_v2_trials.json`, with `TREE` set to the staged name. The kit
boots `deepseek_v41_flash_dspark_c<N>` with those overrides, which renders to the same config as the v2 recipe (see
the check). It also adds `CPU_PIN`, the c4 pool pin, the 00:00 UTC wait and the lowered-graph store.

### B. By hand

1. Start the server (port 30000) with one recipe:

       export MODEL=... SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=...
       python3 -m benchmark.tpu.launch_server \
           --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_agx_v2_c16.py

   `--dry-run` prints the launch plan. A cold boot took ~40-45 min on the pods (T-410: 2,642 s).
2. Optional, as measured: once the server is healthy, place its threads as the kit's `cpu_pin.py --mode main-isolate`
   does. Each scheduler's main thread gets a core of its rank to itself, away from the TPU IRQ targets. The rank's
   other threads go on its other cores, and the rest on one housekeeping core per rank. The recipes set
   `SGLANG_SET_CPU_AFFINITY=1`, which this needs.
3. Start the session-affinity proxy on :30001 with `--dp 1` (attention DP 1):

       python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/affinity_proxy.py \
           --port 30001 --upstream-port 30000 --dp 1 --log proxy.jsonl --summary proxy_summary.json

4. Run AIPerf (SemiAnalysisAI/aiperf @ `754356e9a39a`) at concurrency N. Set N and the window, and **do not let the
   window plus ~15 min of tail cross 00:00 UTC**: the prompts carry the date, so every prefix misses the cache after
   midnight (Perf Lab F-0087).

       AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
       AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 AIPERF_UI_REALTIME_METRICS_ENABLED=true \
       AIPERF_HTTP_TCP_USER_TIMEOUT=900000 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
       aiperf profile --scenario inferencex-agentx-mvp --url http://localhost:30001 \
           --endpoint /v1/chat/completions --endpoint-type chat --streaming \
           --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer "$MODEL" \
           --concurrency N --benchmark-duration 3600 --stats-interval 30 \
           --random-seed 42 --failed-request-threshold 0.10 \
           --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
           --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 --warmup-grace-period 3600 \
           --use-server-token-count --no-gpu-telemetry --tokenizer-trust-remote-code \
           --num-dataset-entries 393 --slice-duration 1.0 \
           --output-artifact-dir <out>/aiperf_artifacts \
           --public-dataset semianalysis_cc_traces_weka_062126

5. Summarize per chip:
   `python3 benchmark/tpu/recipe/configs/muse_spark_ax/agentx_summary.py <out>/aiperf_artifacts --chips 4 --concurrency N`.

For real acceptance or an accuracy run, delete the three `SGLANG_SIMULATE_ACC_*` keys from the recipe's
`runtime_env`. The kit's gate runs `sgl-eval gsm8k` on all 1319 questions (chat, thinking off, max_tokens 1024,
temperature 0, 128 threads) with `decode_log_interval` 1, and reads the real accept length from the Decode lines.

## Known caveats

- **TP8 c32 is prefill-bound.** At c32, prefill runs on 4.2% of decode steps (c16 1.9%, c4 1.0%), and requests queue
  17.6% of the time with `max_running_requests` 16 not binding. The result is a high TTFT: p90 7.9 s at pdi 12 and
  11.9 s at pdi 24. SP prefill on the TP8 recipe is the open lever (tree `b4-mk2-cov-l2c16c32-sp`, unmeasured, not on
  this branch).
- **c8 and above need the megakernel boot check relaxed.** The megakernel fails the boot after warmup when an
  expected segment stays unfused in any verify bucket (`l2_verify_mk.check_engagement`). Buckets of 6 or more requests
  (36+ rows) are unfused by design, so the c8 / c16 / c32 recipes set `SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT=none`
  (l2c16c32 tree). Check the boot log's `site=l2_verify_mk used=...` lines to see what engaged.
- **Host memory.** c16 with the base recipe's 6-request bucket (T-408) and c32 with a 12 bucket (T-405) died on host
  memory (tpuq's 832 GiB guard), hence the 5- and 6-bucket lists. c32 also releases the Engram host tables
  (`ENGRAM_HBM_RELEASE_HOST_TABLES=1`).
- **The c4 default is not bitwise.** Expert replicas move some expert picks to another rank, whose bf16 partial sum
  rounds differently, and the FP8 Markov head can change drafts at near-ties (real accept length). Until T-426's
  GSM8K-1319 and real-AL gate passes, use `c4_r11x` where accuracy must match AD-14.
- **Code on this branch vs where a point ran.** c4 AD-14 ran on r11, and c8-c32 on l2c16c32. On this branch they also
  carry r15n-m's 10 commits with every r15n-m flag off. An independent CPU review compared this tree with
  `8655b4bd46` (r11 + trace notes) under the c4 and c8-c32 envs. TPU exports of the megakernel and the flush were
  identical in 40 of 40 cases (Mosaic bodies, custom-call configs, StableHLO), and traces of the indexer selection
  in 70 of 70 (rows 6-96). The remaining differences are benign: the compile cache and graph store start cold on this
  tree, sub-microsecond host overhead per step, three indexer ops registered but never called, and ` trow=False` on
  the megakernel's boot line. No AgentX window has run on this merged tree yet. To run exactly the measured code,
  check out the tree commit in the table.
- **Two c32 keys are inert.** `SGLANG_TPU_DSV41_DRAFT_QA_EPILOGUE` and `SGLANG_TPU_CACHED_DECODE_GRAPH_METRIC` are read
  by no code on this branch, nor on the measured l2c16c32 tree. They stay in the c32 recipes because the trials set
  them.
- **Measurement harness.** The measured boots also loaded the kit's host-timing plugin (`dsv41_p0_timing`, scheduler
  timers, writes off the main thread since kit pod-r21) and the lowered-graph store (boot time only). Their effect on
  the numbers was not measured separately.
- **c32 runs a draft-precision key.** The c32 trials set `SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER=1` (from the DP8 c32
  adoption AD-8). The universal recipe's stored-precision rule lists it in `DRAFT_PRECISION_KEYS`, and
  `DRAFT_PRECISION_EXCEPTIONS` allows only c4's `MARKOV_FP8_HEAD`. Under simulated acceptance the draft's precision
  does not change the measured AL, so its real-acceptance cost at c32 is unmeasured. The c32 recipes keep it to
  reproduce the measured points.
- **Simulated acceptance.** Real acceptance at c4 was AL ~4.28 on GSM8K (above the simulated 3.51), but that is a
  different workload; the AgentX numbers are only for AL 3.51.
- **Not on this branch:** `b4-mk2-cov-l2c16c32-mk48` (`e2575fb617`, 48-row megakernel, parked) and
  `b4-mk2-cov-l2c16c32-sp` (`8e874a6ff2`, SP prefill, unmeasured).

## Files

- `deepseek_v41_flash_agx_v2_common.py`: `R11X_ENV`, the kit settings, `build`.
- `deepseek_v41_flash_agx_v2_c4.py` (= `_c4_r15n_m.py`), `_c4_r11x.py`, `_c8.py`, `_c16.py` (= `_c16_pdi48.py`), `_c16_pdi32.py`,
  `_c32.py` (= `_c32_pdi24.py`), `_c32_pdi12.py`: the recipes.
- `agentx_v2_trials.json`: the source trials' configs and metrics (Perf Lab, 2026-12-15).
- `agentx_v2_check.py`: the render check above.
- `test/registered/unit/test_tpu_dsv41_agentx_v2_recipes.py`: its CPU test.
