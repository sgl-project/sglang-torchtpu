"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 64 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c64.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 256 (32 per rank).

Why 32 per rank: session-affinity routing pins each conversation and its
subagents to one rank, so ranks are uneven. At c32 the busiest rank peaked at
11 running requests vs 4 on average (2.75x; canonical c32
j-3e6d0e27-2566-49c7-aca4). At c64 (8 per rank on average) that is ~22, above
the base cap of 16, so the base would queue sessions on the busy ranks.

Capacity, computed (the boot log and smoke run check it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank (canonical c32 j-3e6d0e27-2566-49c7-aca4). The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~320 MiB more per
  rank at 32 requests, so the pool shrinks by a few percent. 32 requests x
  ~140k average context is 4.5M (22%).
- Compile buckets: tpu_compile_bs [1, 2, 4, 8, 16, 32, 64] (per-c line below)
  covers 32 per rank; the small buckets are the ones c4/c16/c32 already run.
- HBM: 14.7 GB was free after precompile at 16 per rank, with the bs 64
  programs compiled. Headroom at 32 per rank is not measured yet.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(256)
# 8 decode rounds after each prefill step (the DSpark base runs 4), and at most one
# new request per prefill step. AgentX canonical c64, same tree and image:
# pdi 8 + prefill_max_requests 1 (j-7629e917-d728-46f0-b13f) vs pdi 8 alone
# (j-635c72bc-c100-46ea-8f46): paired p90 interactivity ratio 1.033 (95% CI
# 1.026-1.042), tok/s/chip 69,280 -> 70,003. Vs the fused candidate
# (j-47da0ee3): p90 interactivity 50.2 -> 65.1, paired p90 ratio 1.303 (95% CI
# 1.292-1.313), tok/s/chip 67,120 -> 70,003, p90 TTFT 13.1 s. pdi 6 gave 1.214
# (FAST). Policy: tok/s and p90 interactivity decide, TTFT is reported only.
# Raised to 16 by the product rule (tok/s x p90 interactivity): AgentX c64
# real-draft canonical, pdi 16 + cap 1 (j-fccd5074-1ed1-460c-97d8) vs pdi 8 +
# cap 1 (j-625ee78d-2fab-4067-b5f1): paired p90 ratio 1.231 (95% CI
# 1.224-1.240), tok/s/chip 66,825 -> 60,780; product 1.119
# (pdi 12: 1.105).
# Raised to 32: c64 tune same-pod FAST pair j-d10b424e-26f3-4dc9-a1b8 (order b a, fold
# 71c4fb46d6), only this differs: product x1.098 (tok/s/chip 91,857 -> 88,971, p90
# interactivity 169.0 -> 191.5), paired p90 interactivity 1.134 [1.128, 1.138], median
# 1.130; p90 TTFT 3.0 -> 7.8 s (within the <= 10 s preference); 0 serving compiles.
# Extends/min 158.6 -> 109.2, ranks per prefill pass 2.73 -> 3.74.
CONFIG["server_args"]["prefill_decode_interval"] = 32
# TTFT pin (c64 tune SPF arm, tree 1da81788c2): shortest-prefill-first
# with aging 1.0, up to 4 new requests and 16384-token chunks per prefill step.
# SPF arm j-b6b6e35a-37c7-430a-89b0 vs the same stack without them (control
# j-6f1ff1d5-09f6-4694-b738): p90 TTFT 10.7 -> 3.8 s (paired 0.353 [0.329, 0.381]),
# product 16.19M -> 16.00M (x0.988, a tie within noise) -> TTFT tie-break (3.8 vs
# 10.7 s; TTFT <= 10 s is a preference, not a gate: decided 2026-11-29).
# SPF also turns on the SPF-coupled hold-back fix (universal).
# Final c64 recipe accuracy: GSM8K-1319 0.908 (j-4c4d19bc-a29a-458d-8451; Rust, drafter
# fused-EP, hold-back, universal set) vs 0.911 with the drafter off (j-11c3309c-f443-4f5c-b73c):
# paired diff -0.0038 (7 vs 12 discordant, McNemar p=0.359); gate >= 0.90 and >= -0.01 met.
CONFIG["server_args"]["prefill_max_requests"] = 4
CONFIG["server_args"]["chunked_prefill_size"] = 16384
CONFIG["server_args"]["max_prefill_tokens"] = 16384
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
# libtpu flags (as at c4/c16/c256): XLA sorts on
# SparseCore, async all-to-all, no deduplicated calls. Replaces the inherited
# string: the flags are part of the compile-cache key. AgentX c64, only this
# differs (j-8f83d190-5bae-436c-8a6e vs j-d7edaa78-a9a7-41ac-828b): paired p90
# interactivity ratio 1.041 (95% CI 1.036-1.045), median 1.046 (1.044-1.048),
# p90 TTFT 0.907, tok/s/chip 68,800 -> 71,479; product 1.082. No SparseCore halt.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)

# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25)
# with the all-gather plan kernel off and push's in-kernel remote DMAs allowed.
# Adopted at every c: same-slot A/B at c4 (no loss: p90 0.995 n.s., median +2.2%) and c256 (merged tip
# 9e490d50b8, j-3838320f-fb7d-4db8-a5c0 vs j-0afca8ae-f063-4e6a-8ff2: p90
# interactivity 1.044 [1.040, 1.047], tok/s +0.8%, product ~1.052); in-between c by
# mechanism (device: t48 ~neutral, t96-512 0.81-0.96x all-gather time). GSM8K 0.903.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"
# Latency-hiding scheduler, as in the c64 tune measured arms (c256 stack libtpu line).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)

# Shared env set (deepseek_v41_flash_dspark_universal.py). Pinned to the c64 tune's SPF arm
# arm j-b6b6e35a-37c7-430a-89b0: the c256-style stack (vs base j-802be728: x1.577 at
# chunk 8192, j-7e8b5fb2) + the TTFT lines above; plus the universal Rust TreeCore
# lines (c64 tune pair 4: Rust arm j-491910db-c090-465a-aea0 vs control
# j-09985a00-4ba1-4127-92da, same tree/image: product x1.072, paired p90 1.044
# [1.039, 1.049], tok/s +2.6%, RustTpuTreeCore 8/8, 0 fallbacks). Needs the Rust image
# sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196 (or a staged
# .so + /payload override). Shared-set bundle pair (c64 tune j-d57514bb, same pod,
# FAST): B = A + DP_COUNT_CACHE, ENGRAM_BATCH_INT64, ENGRAM_PACK_THREADS, PUSH_PAD_ROWS,
# PUSH_SPLIT_EXCHANGE, MHC_SIX_ROWS, QB_ROPE_SMALL_ROWS, SWA_PUBLISH_PLAN,
# RAGGED_GATHER_REDUCE_TC_MAX_BYTES, SPEC_IDLE_INPUT_CACHE: product x1.002, paired p90
# 1.000 [0.997, 1.003], median 1.004 [1.002, 1.006], p90 TTFT 0.891 [0.797, 0.978],
# 0 serving compiles (small-row lines not exercised at c64's bs-8 floor). c64 runs the
# whole shared set except EAGER_MODE.
# Decode buckets from 1 (per-c; c4/c16/c32 run the same list): lightly loaded ranks
# stop padding verify rows up to bs 8. c64 tune same-pod FAST pair j-718b1583-4c28-4154-af63
# (order b a, tree 854562162e, image b87b6272): product x1.027 (tok/s/chip 90,702 ->
# 92,013), paired p90 interactivity 1.012 [1.008, 1.016], median 1.020, p90 TTFT 0.877
# [0.754, 0.994], 0 serving-time compiles; S-step p50 14.97 -> 14.21 ms (0-7 decoding
# 12.59 -> 11.38 ms). MHC_SIX_ROWS / QB_ROPE_SMALL_ROWS engage only with these buckets.
# c128/c256 untested (heavier per-rank load).
CONFIG["server_args"]["tpu_compile_bs"] = [1, 2, 4, 8, 16, 32, 64]
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing). c64 tune
# same-pod FAST pair j-0b950a8b-ade0-4c44-9e14 (order b a, tree 89bffd9dc2), only this
# differs: product x1.017, paired p90 interactivity 1.013 [1.008, 1.018], median 1.013,
# 0 serving compiles; 40 MoE layers placed on ep ranks 0-7. GSM8K-1319 on it
# j-617edad3-d5fc-4457-88c8: 0.906 (vs 0.9075, McNemar p 0.905).
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_agentx_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"

apply_universal(
    CONFIG,
    name="c64",
    except_={
        "SGLANG_TPU_EAGER_MODE": (
            "unmeasured at c64; host-side mode with compile families, not priced"
            " (excepted unless someone prices it)"
        ),
    },
)
