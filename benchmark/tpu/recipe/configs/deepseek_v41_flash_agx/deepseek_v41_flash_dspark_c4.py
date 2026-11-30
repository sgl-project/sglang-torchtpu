"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 4 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c4.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) with
three low-concurrency settings, measured together:

- prefill_decode_interval_min_bs 8: under attention DP, the 4-round decode
  interval after any rank's extend made every rank skip prefill (~4 x 51 ms per
  1024-token chunk at c4). Ranks with fewer than 8 running requests now admit
  prefill every round; the interval still applies at high load.
- tpu_compile_bs from 1 (inherited [8, 16, 32, 64]): a rank holds at most ~2
  requests at c4, so every verify/draft step padded to bs 8 (48 rows per rank).
  GSM8K-1319 with bs 1 compiled and used: 0.912 (parallel 8) / 0.906 (parallel
  128), no NaN (j-516f79b6-4fb7-4e75-9ba1).
- chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to
  match; the 2048 token bucket is already compiled).

Shared compile owners from a trace-cost profile
(sglang_tpu/compilation/cost_profiles/dsv41_flash_agentx_c4.json, built with
`python -m sglang_tpu.compilation.shared_compile_cost` from the c4 startup logs of
j-fecb900b and j-066b785d): the heavy 2048-token forwards are spread, and graphs
sharing kernel shapes stay on one rank (a repeat traced in ~13% of the first).
Startup 1223 -> 1011 s, slowest rank's tracing 734 -> 438 s, serving unchanged
(j-ee92835e boot 1 vs j-fecb900b). A missing or stale profile falls back to
round-robin.

AgentX canonical c4 on the fused-EP tree, only these settings vs the default
recipe (j-20e8c9d3-e157-40e8-9a18 vs j-a9903e34-edd8-494f-b8dc): 5,107 -> 5,600
tok/s/chip, p90 interactivity 89.1 -> 104.4, TTFT p90 1,457 -> 1,171 ms, TPOT
p50 9.39 -> 7.84 ms; paired per-request interactivity 1.207 (95% CI
1.195-1.215), TTFT 0.882 (0.864-0.893).
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
CONFIG["runtime_env"]["SGLANG_TPU_SHARED_COMPILE_COST_PROFILE"] = (
    "dsv41_flash_agentx_c4.json"
)
CONFIG["server_args"].update(
    {
        # prefill_decode_interval off. The inherited pdi 4 with min_bs 8 never
        # engaged at c4: _should_defer_prefill resets the countdown whenever this
        # rank's running batch is below min_bs, and a c4 rank never holds 8
        # running requests. Same
        # scheduler decisions as before; a c4 pdi retune is pending.
        "prefill_decode_interval": 0,
        "tpu_compile_bs": [1, 2, 4, 8, 16, 32, 64],
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
    }
)
# libtpu flags: XLA sorts on SparseCore (the indexer's
# candidate sorts run async beside TensorCore work), async all-to-all, and no
# deduplicated calls (no per-layer code reloads). Replaces the inherited string:
# the flags are part of the compile-cache key. AgentX c4, only this differs
# (j-9c4698b0-8b70-4490-a9c2 vs j-19dc4fd2-12df-481a-b85c): paired p90
# interactivity ratio 1.103 (95% CI 1.046-1.135), median 1.076 (1.068-1.082),
# tok/s/chip 6,581 -> 6,729; product 1.128. No SparseCore halt.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    # Push dispatch's in-kernel remote DMAs (below).
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
# fused_moe_v2 plan kernel for the EP dispatch plan: engages at t_local <= 42
# (c4 verify buckets: 6/12/24), self-gates above. AgentX c4, only this differs
# (j-9ebcf26c-8e0b-407e-ae77 vs j-624728b3-4914-4b44-b24d): median per-request
# interactivity ratio 1.0145 (95% CI 1.0107-1.0178), p90 1.012 (n.s.), median
# TTFT 0.977. Superseded at c4 by push dispatch (below), which turns it off.
# Fused EP push dispatch (K512 push build: decode combine,
# pair kernels, one-hot scale slab; K512 dispatch_ahead 25) with the all-gather
# plan kernel off, as measured. AgentX c4, only this differs (same tree,
# j-1109e6fc-7260-4e8e-8500 vs j-975364bf-bf27-4719-b80d): p90 interactivity
# ratio 0.995 (n.s.), median 1.0225 (95% CI 1.018-1.026): neutral to slightly
# positive (the run's +6.1% tok/s/chip was client completion order, not serving
# speed: matched latency 0.997). GSM8K 0.910 vs base 0.904 (McNemar p=0.39). No
# SparseCore halt.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"
# libtpu latency-hiding scheduler (round 6; c256 already has it);
# changes compile caches.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)

# Round 7 host cuts (per-c, not universal; see the universal file): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs; TPU bitwise parity j-0349340e).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set (deepseek_v41_flash_dspark_universal.py), minus what c4 does not run.
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196
# (or later): on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
# c4 runs the whole shared set (shared-set pair j-acc2df73-78a8-48e5-8a09, same pod,
# canonical: B = A + ENGRAM_PACK_THREADS, FUSED_ID_CLAMP, FUSED_DP_COUNTS,
# PUBLISH_CLAMP_PREFILL, SWA_PUBLISH_PLAN, RAGGED_GATHER_REDUCE_TC_MAX_BYTES: paired p90
# 1.021 [0.987, 1.057] n.s., median 1.005 [1.001, 1.010], ITL -0.008 ms/tok, busy-rank
# host cycle 10.01 -> 9.96 ms). Caveat: unpaired tok/s 8,513 -> 8,190 (-3.8%) follows the
# completed-request count in the replay window (651 -> 629, -3.4%), not per-request speed;
# re-check if the next canonical c4 point shows tok/s down > 3% vs that arm A.
apply_universal(CONFIG, name="c4")
