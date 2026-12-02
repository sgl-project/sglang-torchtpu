"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 256 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c256.py

deepseek_v41_flash_dspark_agentx.py with max_running_requests 512 (64 per rank,
as many sequences per engine as vLLM-TPU runs on this host).

Why 64 per rank: 32 per rank on average; with session-affinity routing the
busiest rank peaked at 2.75x the average at c32 (canonical c32
j-3e6d0e27-2566-49c7-aca4). 64 is the largest compiled bucket
(torch_compile_max_bs 64), so it is the ceiling without new compile shapes; at
this concurrency the relative imbalance should be smaller than at c32.

Capacity, computed (the boot log and smoke run check it on hardware):
- KV pool: ~20.2M tokens per rank at mem_fraction_static 0.83 and 16 requests
  per rank (canonical c32 j-3e6d0e27-2566-49c7-aca4). The request-scaled SWA
  windows, draft ring and state come out of the same budget, ~960 MiB more per
  rank at 64 requests, so the pool shrinks by a few percent. 64 requests x
  ~140k average context is 9.0M (45%).
- Compile buckets: tpu_compile_bs [8, 16, 32, 64] covers 64 per rank; no new
  compile shapes.
- HBM: 14.7 GB was free after precompile at 16 per rank, with the bs 64
  programs compiled. Headroom at 64 per rank is not measured yet.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    with_max_running_requests,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = with_max_running_requests(512)
# Poll the tokenizer for new requests every 8 scheduler steps instead of every
# step: fewer host-side receives in the decode loop. AgentX canonical c256, only
# this differs from the fused candidate (j-b01658da-4e8e-46d2-9f49 vs
# j-b24a56fa-10a1-4e00-a850): p90 interactivity 30.2 -> 30.5, paired p90 ratio
# 1.0085 (95% CI 1.0014-1.0145, 12,956 matched requests), tok/s/chip
# 111,559 -> 112,874. Neutral at c4/c32 with worse TTFT, so c256 only.
CONFIG["server_args"]["scheduler_recv_interval"] = 8
# Stage A mixed prefill + verify (needs the Stage A scheduler and TPU spec-worker
# commits; SGLANG_TPU_MIXED_VERIFY_FUSED unset selects Stage A): a prefill chunk
# and the other requests' verify run in one forward, so a rank's prefill no longer
# stalls decode on every DP rank. AgentX canonical c256 on the fused candidate,
# only this differs (j-06f9ca04-d086-4057-abbb vs j-b24a56fa-10a1-4e00-a850):
# paired p90 interactivity ratio 1.123 (95% CI 1.116-1.130), tok/s/chip -9.2%,
# p90 TTFT x1.19. Adopted at c256 despite the throughput loss (user, 2026-11-24).
CONFIG["server_args"]["enable_mixed_chunk"] = True
# The base recipe's XLA overlap flags (async collective fusion, latency-hiding
# scheduler, collective matmul) on top of the DSV4.1 pair; the SparseCore gather
# offload stays off. AgentX canonical c256 on the fused candidate, only this
# differs (j-0d1ba031-0ed9-41c4-a0cc vs j-b24a56fa-10a1-4e00-a850): paired p90
# interactivity ratio 1.018 (95% CI 1.012-1.025), tok/s/chip 111,559 -> 114,548.
# Neutral at c4/c32. Part of the compile-cache key: first boot compiles cold.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_enable_async_collective_fusion=true"
    " --xla_tpu_overlap_compute_collective_tc=true"
    " --xla_tpu_enable_async_collective_fusion_multiple_steps=true"
    " --xla_tpu_enable_latency_hiding_scheduler=true"
    " --xla_latency_hiding_scheduler_rerun=10"
    " --xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative"
    " --xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative"
    " --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false"
    " --xla_tpu_offload_gather_to_sparsecore=false"
    " --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
    " --xla_tpu_dvfs_p_state=7"
    # libtpu flags (adopted at c4): XLA sorts on SparseCore, async
    # all-to-all, no deduplicated calls. AgentX c256, only these differ
    # (j-4f877116-38c7-4d98-9e85 vs j-3de577be-cb70-41e4-9684): paired p90
    # interactivity ratio 1.022 (95% CI 1.013-1.031), median 1.018
    # (1.014-1.020), tok/s/chip 154,710 -> 157,951; product 1.044. No
    # SparseCore halt.
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)
# Finer compile buckets: the busiest rank runs 18 (p50) / 25 (p90) requests, and
# [8, 16, 32, 64] padded 63% of steps to bs 32. AgentX c256 real-draft canonical,
# only this differs (j-38a4957a-116b-4ce9-9762 vs j-70937ca0-946c-4d53-a4f8):
# paired p90 interactivity ratio 1.091 (95% CI 1.081-1.099), tok/s/chip
# 103,221 -> 111,162; product 1.175. Needs the sublane-aligned RoPE token tile.
CONFIG["server_args"]["tpu_compile_bs"] = [8, 16, 24, 32, 40, 48, 64]
# 2048 prefill tokens per rank and step, 6 decode rounds after each prefill: c256
# is prefill-bound, and the larger chunk amortizes the fixed host work around
# each extend. AgentX c256 real-draft canonical, with the finer buckets above
# (j-90290162-3add-43cd-9de0 vs j-70937ca0-946c-4d53-a4f8): tok/s/chip
# 103,221 -> 139,662, paired p90 interactivity ratio 0.995
# (95% CI 0.985-1.002); product 1.346 (buckets alone 1.175).
CONFIG["server_args"]["chunked_prefill_size"] = 16384
CONFIG["server_args"]["max_prefill_tokens"] = 16384
# Decode interval raised from 6 to 12, with the prefill attention-work cap
# (W = 800M token-pairs while any DP rank decodes) and shortest-prefill-first
# ordering. AgentX c256 real-draft canonical, only these differ
# (j-4baee8c1-4a23-43f3-b28d vs j-3de577be-cb70-41e4-9684): paired p90
# interactivity ratio 1.403 (95% CI 1.388-1.419), tok/s/chip 154,710 -> 149,536;
# p90 TTFT 46.6 -> 32.8 s; product 1.356. pdi 12 alone
# (j-5e265a35-4468-41fa-a9bb) lost 15% tok/s; the cap + SPF recover it.
# Raised again to 16 (same cap and SPF). AgentX c256 real-draft canonical, same
# slot and tree (j-8743703e-b4c7-4112-956f vs j-54e3d3de-de67-4e75-9ec8, pdi 12):
# paired p90 interactivity ratio 1.112 (95% CI 1.102-1.121), tok/s/chip
# 161,772 -> 155,300; product 1.067; 0 failed. Far-tail cost of shortest-prefill-first:
# >=32K-prompt TTFT p90 38.0 -> 33.8 s but p99 387 -> 477 s (+23%) and the worst
# request 49 -> 54 min; add a starvation guard if that tail matters.
CONFIG["server_args"]["prefill_decode_interval"] = 16
CONFIG["runtime_env"]["SGLANG_DP_ATTN_WORK_CAP"] = "800000000"
CONFIG["runtime_env"]["SGLANG_PREFILL_SPF"] = "1"
# Shortest-prefill-first aging, a starvation guard for SPF: each prefill token a
# request waits lowers its rank by one token, so a 100-200K-uncached prompt waits
# about 1-1.5 min of its rank's prefill. AgentX c256 real-draft, tree 9e490d50b8
# (pdi 16), only this differs, cross-slot (j-85b986ba-01e3-41fd-b0b0 vs arm a of
# j-38e8579f-5c9e-4815-b1ac): tok/s/chip 105,046 -> 120,713, paired p90
# interactivity 1.015 (95% CI 1.012-1.018), median 0.994; product 1.17. Worst TTFT
# 33.4 -> 5.4 min, >=32K-uncached p99 21.1 -> 3.3 min; <20K TTFT p50 3.2 -> 6.3 s.
CONFIG["server_args"]["shortest_prefill_aging_factor"] = 1.0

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
# Round 4 scheduling line (AgentX single arm c256
# j-347d0bad: 142,473 tok/s/chip, p90 129.0, product ~1.06 vs v3, cross-run).
# - 18 verify rounds per prefill step instead of 17 (scheduling)
CONFIG["server_args"]["prefill_decode_interval"] = 17

# Round 7 host cuts (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs; TPU bitwise parity j-0349340e).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing). Same-pod
# FAST pair j-bf4e37b7-3a04-49c7-91e5 (order b a, tree 89bffd9dc2), only this differs:
# product x1.121 (tok/s/chip 171,533 -> 177,800), paired p90 interactivity 1.078
# [1.062, 1.088], p90 TTFT 0.897 [0.877, 0.922]; 40 MoE layers placed on ep ranks 0-7.
# Numerics path covered by c128's GSM8K (same file + routing); c64 GSM8K 0.906 on it.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_agentx_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"

# Shared env set (deepseek_v41_flash_dspark_universal.py), minus what c256 does not run.
# Shared-set pair j-5d9b65d0-de50-4efd-a1b9 (same pod, FAST, tree 787fac4386): B = A +
# DP_COUNT_CACHE, SPEC_IDLE_INPUT_CACHE, ENGRAM_BATCH_INT64, PUSH_PAD_ROWS,
# PUSH_SPLIT_EXCHANGE, MHC_SIX_ROWS, QB_ROPE_SMALL_ROWS, SHIFTED_MHC_MIN_ROWS,
# SWA_PUBLISH_PLAN: paired p90 1.021 [1.013, 1.027], median 1.014 [1.013, 1.016], median
# TPOT -1.7%. Caveat: FAST total tok/s/chip -5.7% (171,709 -> 161,906) from window
# composition (cached prompt tokens -3.0%); server prefill_compute tok/s +0.4%, decode
# tokens -2.6% tracking completions (7102 -> 6854). Re-check: the v9 sweep's canonical
# c256 point vs the v8 c256 point (194,024) after the other folds.
apply_universal(
    CONFIG,
    name="c256",
    except_={
        "SGLANG_TPU_DSV41_SWA_PLAN_TRIM": (
            "no-op at >=64 slots/rank (exact); kept off as recorded"
        ),
        "SGLANG_TPU_EAGER_MODE": (
            "c256 audit j-292202fb-db80-46b6-8c86 (same-pod FAST): product x0.911, paired p90"
            " 0.933 [0.920, 0.946]; 429 post-warmup compiles vs 17 (index_copy / index /"
            " execute_as_strided). Re-audit only after an op-level precompile AND a"
            " fix for the FutureMap relay index_copy / index families (376 of the 429; host"
            " padding to buckets)"
        ),
    },
)

# Combined c256 set (c256 only): held-match calc_priority on the Rust TreeCore (needs the
# extension the universal pin names) + the device kernels that engage at c256 + host
# riders. c256 pair #2
# (j-f4f55040-ccd1-4f5d-a862, same pod, FAST): product 1.083, paired p90 interactivity
# 1.036 [1.027, 1.046], median 1.040; boundary device idle 16.9 -> 3.5 ms, T96 decode
# device -0.52 ms (CSA2 prologue + padding DMA -0.45 ms); 0 failed. Pair #2 also ran
# IDX_TOPK_PREFETCH, which is not enabled (est. +0.014 ms/step at c256). GSM8K-1319
# with real acceptance on this set (j-3edfb09d-8040-4a4e-872f): 0.913, accepted length 3.551.
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_CALC_PRIORITY_HELD_MATCH": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
        "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
        "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
        "SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS": "1",
        "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
        "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
        "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
        "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
        "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
        "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    }
)
