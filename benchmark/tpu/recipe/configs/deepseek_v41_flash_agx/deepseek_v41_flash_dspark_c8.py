"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 8 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c8.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) on the
same low-concurrency settings as its neighbours c4 and c16, plus the shared env
set (deepseek_v41_flash_dspark_universal.py). Before this, c8 ran only the
AgentX base + push dispatch + SWA_PLAN_TRIM, without the shared env set (Engram
on HBM, Rust TreeCore, DP lockstep cuts, ...) that c4 and c16 run.

At c8 a rank holds ~1 request on average (busiest rank a few, session-affinity
routing), between c4 (~0.5) and c16 (~2), so c8 takes the settings that c4 and
c16 share (each measured there; see those recipes):

- tpu_compile_bs from 1 (inherited [8, 16, 32, 64] pads every verify/draft step
  to bs 8);
- chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to
  match);
- libtpu flags: XLA sorts on SparseCore, async all-to-all, no deduplicated
  calls, push dispatch's in-kernel remote DMAs, latency-hiding scheduler;
- fused EP push dispatch with the all-gather plan kernel off;
- round 7 host cuts (SGLANG_TPU_INGRESS_SHM, fast direct_compile runner);
- the whole shared env set, as at c4 (no exceptions).

prefill_decode_interval 48, as at c16 (tuned there 16 -> 24 -> 48 by the product
rule tok/s x p90 interactivity). Under attention DP the interval is synchronized
across ranks and, with prefill_decode_interval_min_bs 0, applies at any batch
size. Not measured at c8 yet; a c8 pdi A/B is the first c8 tuning step.

Not taken from c16: the visit-balanced expert layout (c4 regresses with it,
c16 gains; c8 unmeasured) and c16's two shared-set exceptions (measured only at
c16; c4 runs them).
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_agentx import (
    CONFIG as _AGENTX,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_universal import (
    apply_universal,
)

CONFIG = deepcopy(_AGENTX)
CONFIG["server_args"].update(
    {
        "tpu_compile_bs": [1, 2, 4, 8, 16, 32, 64],
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
        "prefill_decode_interval": 48,
    }
)
# libtpu flags as at c4/c16/c256. Replaces the inherited string: the flags are
# part of the compile-cache key.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
    # Push dispatch's in-kernel remote DMAs (below).
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
    # Latency-hiding scheduler (c4 round 6, c16 tune final arm, c256 stack).
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)
# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25) with the
# all-gather plan kernel off. Adopted at every c (c4 and c256 same-slot A/Bs;
# see deepseek_v41_flash_dspark_c4.py). GSM8K 0.903.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"

# Round 7 host cuts (per-c, not universal; see the universal file), as at c4 and
# c16 (c16: x1.016): scheduler ingress under DP attention through shared memory +
# one-poll idle drain check; direct_compile launches through torch_tpu's
# pre-bound runner (same executable and outputs).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set, as at c4 (no exceptions). It now carries SWA_PLAN_TRIM, which
# this recipe used to set itself. The set includes the Rust TreeCore with
# REQUIRED=1 and the extension path in the TPU image
# sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196 (or
# later): on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
apply_universal(CONFIG, name="c8")

# Combined c16 set at c8 (the 29 keys of the c16 recipe's combined set; none is a
# universal key). AgentX canonical c8, only this differs, same image (v11 + this recipe):
# j-3257b833-bfbd-4b36-a555 and repeat j-6bfffaee-bac2-4eeb-a497 vs control
# j-d5c56dda-e794-46b8-aa58: tok/s/chip 14,740 -> 15,633 / 15,360, p90 interactivity
# 309.3 -> 366.5 / 373.3, product x1.257 / x1.258; TTFT p90 1.9 -> 1.7 / 1.4 s.
# GSM8K-200 with real acceptance on this set (j-559b950b-ce60-4365-9d0b): 0.985.
_C8_SET = {
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE": "1",
    "SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN": "1",
    "SGLANG_TPU_DIRECT_COMPILE_KV_SWAP": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS": "1",
    "SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE": "1",
    "SGLANG_TPU_DSV41_CSA2_PADDING_DMA": "1",
    "SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS": "1",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM": "1",
    "SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED": "1",
    "SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE": "1",
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": "1",
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": "1",
    "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE": "1",
    "SGLANG_TPU_DSV41_HOST_PAD_PREP": "1",
    "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": "1",
    "SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS": "1",
    "SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE": "1",
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": "1",
    "SGLANG_TPU_DSV41_SLOT_TABLE_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE": "1",
    "SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE": "1",
    "SGLANG_TPU_SPEC_COMPILED_TAIL": "1",
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": "1",
}
CONFIG["runtime_env"].update(_C8_SET)
