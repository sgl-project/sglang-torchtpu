"""DeepSeek-V4.1-Flash + DSpark for AgentX at concurrency 16 (one tpu7x-8 host).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c16.py

deepseek_v41_flash_dspark_agentx.py (128 running requests, 16 per rank) with
compile batch sizes from 1 and 2048-token prefill chunks per rank.

Why: at c16 a rank holds ~2 requests on average, so the inherited [8, 16, 32,
64] buckets padded most verify/draft steps to bs 8. AgentX canonical c16 on the
fused-EP tree, only tpu_compile_bs differs (j-04766568-bda9-4168-a3b9 vs
j-1805fb3a-fbc1-4bb7-8108): 17,873 -> 18,529 tok/s/chip, p90 interactivity
62.8 -> 67.0, TTFT p90 2,836 -> 2,538 ms, TPOT p50 12.11 -> 10.93 ms; paired
per-request interactivity 1.106 (95% CI 1.098-1.113), TTFT 0.947
(0.938-0.955). GSM8K with this bucket set: 0.912 / 0.906
(j-516f79b6-4fb7-4e75-9ba1). KV capacity unchanged; ~2 min more compile at boot.

Chunked prefill 2048 tokens per rank (16384 global, max_prefill_tokens to match;
the 2048 token bucket is already compiled), measured together with the buckets
(j-2995b11f-1e80-4f19-9eda): 19,008 tok/s/chip, p90 interactivity 66.1, TTFT
p90 1,749 ms; paired vs the buckets alone TTFT 0.783 (0.771-0.791),
interactivity 1.009 (1.005-1.018); vs the default recipe TTFT 0.737,
interactivity 1.131.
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
        # 16 decode rounds after each prefill step (the DSpark base runs 4): the
        # slowest users' decode is interrupted less often. AgentX c16 FAST, same
        # tree and image, only this differs (j-1241559f-f38a-471b-b2d4 vs
        # j-ee096c09-bf08-4a65-8ae9): p90 interactivity 84.3 -> 114.2, p90 TTFT
        # 1.6 -> 3.7 s, tok/s/chip flat (16,498 -> 16,540); paired per-request
        # interactivity 1.027 (95% CI 1.003-1.046), paired p90 ratio 1.357
        # (95% CI 1.280-1.445), TTFT 1.52. Policy: tok/s and p90 interactivity
        # decide, TTFT is reported only.
        # Raised to 24 by the product rule (tok/s x p90 interactivity): AgentX
        # c16 real-draft canonical, pdi 24 (j-794d1c25-81da-45ab-95ac) vs 16
        # (j-d5b8421b-6cc3-4ef0-8f1c): paired p90 ratio 1.083 (95% CI
        # 1.071-1.093), tok/s/chip 21,517 -> 21,479; product 1.081.
        # Raised to 48 on the stack (c16 tune): stack + pdi 48
        # j-970457cb-57d9-4096-ac1e vs stack pdi 24 j-87cb13a6-075c-44cc-a564:
        # product x1.084, p90 TTFT 3.4 s.
        "prefill_decode_interval": 48,
    }
)
# libtpu flags (as at c4/c256): XLA sorts on SparseCore,
# async all-to-all, no deduplicated calls. Replaces the inherited string: the
# flags are part of the compile-cache key. AgentX c16, only this differs
# (j-5ec851c8-0016-40a6-9975 vs j-ac7604f3-1b27-4b51-8632): paired p90
# interactivity ratio 1.071 (95% CI 1.063-1.079), median 1.081 (1.076-1.086),
# p90 TTFT 0.852, tok/s/chip 22,198 -> 23,279; product 1.123. No SparseCore halt.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = (
    "--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7"
    " --xla_tpu_enable_offloading_sort_to_sparsecore=true"
    " --xla_tpu_enable_async_all_to_all=true"
    " --xla_tpu_enable_deduplicated_calls=false"
)

# fused_moe_v2 plan kernel: engages at t_local 6/12/24/48, self-gates above.
# AgentX c16 fixed-mode, only this differs (j-1c6b06f9-3440-492a-bc7c vs
# j-b88c5e84-2ada-4a11-9a0f): paired p90 interactivity ratio 1.025 (95% CI
# 1.015-1.032), median 1.022.
# (plan kernel: superseded by push dispatch below, which turns it off)
# Fused EP push dispatch (K512 push build, K512 dispatch_ahead 25)
# with the all-gather plan kernel off and push's in-kernel remote DMAs allowed.
# Adopted at every c: same-slot A/B at c4 (no loss: p90 0.995 n.s., median +2.2%) and c256 (merged tip
# 9e490d50b8, j-3838320f-fb7d-4db8-a5c0 vs j-0afca8ae-f063-4e6a-8ff2: p90
# interactivity 1.044 [1.040, 1.047], tok/s +0.8%, product ~1.052); in-between c by
# mechanism (device: t48 ~neutral, t96-512 0.81-0.96x all-gather time). GSM8K 0.903.
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_mosaic_unsafe_allow_multicore_remote_dma=true"
)
# Latency-hiding scheduler, as in the c16 tune final arm (c256 stack libtpu line).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_enable_latency_hiding_scheduler=true"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_DISPATCH"] = "push"
CONFIG["runtime_env"]["SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL"] = "0"

# Round 7 host cuts (per-c, not universal; see the universal file; c16: ctl
# j-30683fcb vs v7 j-76163c94 x1.016): scheduler
# ingress under DP attention as a control-broadcast handshake through shared memory
# + one-poll idle drain check; direct_compile launches through torch_tpu's pre-bound
# runner (same executable and outputs; TPU bitwise parity j-0349340e).
CONFIG["runtime_env"]["SGLANG_TPU_INGRESS_SHM"] = "1"
CONFIG["runtime_env"]["SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER"] = "1"

# Shared env set (deepseek_v41_flash_dspark_universal.py). Pinned to the c16 tune's final
# arm j-76163c94-d53d-46c6-9abd (tree 8d9a00e93c: 27,481
# tok/s/chip, p90 276.2, product 7.59M, TTFT p90 3.4 s): the stack (vs base
# j-1ec3b3e2: x1.457 at pdi 24, j-87cb13a6) + pdi 48 + the v7 host cuts (vs ctl
# j-30683fcb: x1.016, p90 1.002, tok/s 1.014). GSM8K-1319: j-fb5aea08-26d8-4749-b56f.
# The arm ran all of the shared set except the keys below, and the folded recipe
# equalled the measured arm until the universal Rust TreeCore lines were added on top
# (c16 mechanism-positive, same boundary path as c32; not
# measured at c16).
# The shared set includes the Rust TreeCore with REQUIRED=1 and the extension path in
# the TPU image sha256:b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196
# (or later): on an older image this recipe fails at startup unless the .so is staged
# in the payload and _EXTENSION overridden to /payload/<file>.
# Shared-set bundle pair j-eacd500b (c16 tune, same pod, FAST): B = A + 6 keys: tok/s x0.998,
# paired p90 (pct10) x0.984 [0.976, 0.997] (significant), median x1.004 n.s.; steady cycles equal,
# extend-hit +0.6 ms/token (+3.3%). Engagement: ENGRAM_PACK_THREADS, FUSED_ID_CLAMP,
# FUSED_DP_COUNTS, RAGGED_GATHER_REDUCE_TC_MAX_BYTES inert at c16 (used=False / no path) ->
# run them; the 2 engaged keys stay excepted (split not measured; parked < 5%).
_C16_ENGAGED = (
    "c16 bundle pair j-eacd500b: paired p90 0.984 [0.976, 0.997], extend-hit +3.3%/token;"
    " one of the 2 engaged keys (split not measured; parked < 5%)"
)
# Visit-balanced fused-EP expert layout (c128's packaged JSON, gate routing). c16 tune
# same-pod FAST pair j-fa72e4ff (tree 04a067eae2, b first), only this differs: product
# x1.037, paired p90 interactivity 1.046 [1.020, 1.069] (conversation-cluster bootstrap),
# median 1.011 n.s., 0 serving compiles; 40 MoE layers placed on ep ranks 0-7. Not
# universal: c4 regresses (j-9a1e6ae7-322f-4d89-aa4c: steady ITL +1.0-1.3%, paired median
# 0.9945 [0.987, 0.998]); c32/c128 run their own visit files.
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT"] = (
    "dsv41_flash_dp8_agentx_c128_visit.json"
)
CONFIG["runtime_env"]["SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING"] = "gate"

apply_universal(
    CONFIG,
    name="c16",
    except_={
        "SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL": _C16_ENGAGED,
        "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": _C16_ENGAGED,
    },
)

# Combined c16 set (c16 only): device kernels, absmax reuse, router tile, host riders
# + the launch-prep cut / extend stage and sample cuts +
# native launch path (MLP-sync caches, compiled tail, slot table, compiled device rows,
# compiled Engram stage) + KV handback lean / direct prefix cache + skip dead DP uploads /
# draft emits verify tokens / Engram stage in verify. Single canonical arm
# j-cb4da87a-2c0b-4e32-b769 vs the published v10 c16 baseline j-ab2d4039-c6e2-4ed1-981a: product 1.135
# (8.88M vs 7.82M), paired p90 interactivity 1.105 [1.097, 1.114], live1 cycle -2.2 ms.
# GSM8K-1319 with real acceptance on this set (j-bcbaf46e-cd27-4a9e-99b1): 0.911, accepted
# length 3.555.
CONFIG["runtime_env"].update(
    {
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
)
