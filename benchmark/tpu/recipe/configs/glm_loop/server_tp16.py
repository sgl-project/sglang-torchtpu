"""GLM LoopLM (GLM-5-1028-Provider) text serving on a 2x2x2 tpu7x slice (tp16, two hosts).

Run the same command on both hosts; node_rank / dist_init_addr come from
TPU_WORKER_ID / TPU_WORKER_HOSTNAMES:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server_tp16.py

Same model flags as server.py (tp8); tp16 halves the weights per core, which
buys a large KV pool, 8192-token prefill chunks and more running requests.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_loop.server import CONFIG as _TP8_CONFIG

MAX_RUNNING = int(os.environ.get("GLM_LOOP_MAX_RUNNING", "32"))
# Past 32768 (256 pages) prefill leaves the static q-block kernel (token split below);
# the page table width follows the context.
CONTEXT_LENGTH = int(os.environ.get("GLM_LOOP_CONTEXT_LEN", "16384"))
# 8192 at every context: compiles at ctx 92160 with a sharded latent and index-key cache
# (pool 64 x 90K); the replicated layout at 8192 is not re-tested since it overflowed HBM.
PREFILL_CHUNK = int(os.environ.get("GLM_LOOP_PREFILL_CHUNK", "8192"))
# Optional fixed KV pool (tokens): every graph's shapes then stay the same across
# mem fractions, so the persistent compile cache keeps hitting.
MAX_TOTAL_TOKENS = os.environ.get("GLM_LOOP_MAX_TOTAL_TOKENS")
SPLIT_XLA_A2A = os.environ.get("GLM_LOOP_SPLIT_XLA_A2A", "1")

CONFIG = deepcopy(_TP8_CONFIG)
CONFIG["server_args"].update(
    {
        "nnodes": 2,
        "tp_size": 16,
        # Node normalization may move rank 0 to the other host; the input leader
        # forwards this port there, so it must listen beyond loopback.
        "host": "0.0.0.0",
        "context_length": CONTEXT_LENGTH,
        "chunked_prefill_size": PREFILL_CHUNK,
        "max_prefill_tokens": PREFILL_CHUNK,
        # Smaller buckets so short prompts and tail chunks skip a full-chunk prefill.
        "tpu_compile_tokens": sorted(
            {t for t in (1024, 2048, 4096) if t < PREFILL_CHUNK} | {PREFILL_CHUNK}
        ),
        "max_running_requests": MAX_RUNNING,
        "torch_compile_max_bs": MAX_RUNNING,
        "tpu_compile_bs": sorted(
            {b for b in (1, 2, 4, 8, 16, 32) if b < MAX_RUNNING} | {MAX_RUNNING}
        ),
        # Weights 45.7 of 94.7 GB per core: 0.9 gives a 580k-token KV pool
        # (6 requests of 90k + 1k), 5.5 GB/core free after warmup at context 92160.
        "mem_fraction_static": float(os.environ.get("GLM_LOOP_MEM_FRACTION", "0.9")),
    }
)
if MAX_TOTAL_TOKENS:
    CONFIG["server_args"]["max_total_tokens"] = int(MAX_TOTAL_TOKENS)
# Prefix reuse on by default (long shared prompts); GLM_LOOP_RADIX=0 turns it off.
CONFIG["server_args"]["disable_radix_cache"] = (
    os.environ.get("GLM_LOOP_RADIX", "1") != "1"
)
CONFIG["runtime_env"].update(
    {
        # Decode / verify batches up to this many tokens stream their experts; wider take gmm_v2
        # (TP16, us per layer stream vs gmm_v2: 265 vs 437 at 32 tokens, 513 vs 551 at 64).
        "SGLANG_TPU_STREAMING_MOE_MAX_TOKENS": os.environ.get(
            "GLM_LOOP_STREAMING_MOE_MAX_TOKENS", "64"
        ),
        # Those batches through the one-pass expert ring kernel (same bits): 50 vs 91
        # us per layer at 8 tokens, 200 vs 530 at 64.
        "SGLANG_TPU_ENABLE_STREAMING_MOE_RING": os.environ.get(
            "GLM_LOOP_STREAMING_MOE_RING", "1"
        ),
        # Dense FP8 linears of decode batches as one W8A8 kernel; same math.
        "SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL": os.environ.get(
            "GLM_LOOP_SMALL_M_LINEAR", "1"
        ),
        # Row cap of that kernel: 64 rows (16 x width 4, TP8) step 66.8 vs 68.1 ms at cap 16.
        "SGLANG_TPU_FP8_LINEAR_SMALL_M_MAX_TOKENS": os.environ.get(
            "GLM_LOOP_SMALL_M_MAX_TOKENS", "64"
        ),
        # bs1 decode all-reduces as a host-local then cross-host one-shot Pallas exchange.
        "SGLANG_TPU_ENABLE_TWOLEVEL_ALLREDUCE": os.environ.get(
            "GLM_LOOP_TWOLEVEL_AR", "1"
        ),
        # Rows that all-reduce takes (decode batch / MTP verify); more keep XLA's.
        "SGLANG_TPU_TWOLEVEL_ALLREDUCE_MAX_ROWS": os.environ.get(
            "GLM_LOOP_TWOLEVEL_AR_MAX_ROWS", "1"
        ),
        # Rows above that, up to this many, take the flat two-shot Pallas all-reduce
        # (not bit-exact with XLA's). TP16 [R, 6144] bf16, us two-shot vs XLA: 10.4 vs
        # 14.2 at 8 rows, 20.5 vs 22.9 at 48, 24.4 vs 23.6 at 64.
        "SGLANG_TPU_TWOSHOT_ALLREDUCE_MAX_ROWS": os.environ.get(
            "GLM_LOOP_TWOSHOT_AR_MAX_ROWS", "48"
        ),
        # Past 32k context, prefill attention splits by token over the 16 ranks: each
        # gathers its 1/16 of the chunk's Top-K rows once, for every head.
        "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": os.environ.get(
            "GLM_LOOP_ATTN_TOKEN_SPLIT", "1"
        ),
        # Its query / output exchange as one XLA all-to-all each (same bits): -4.7%
        # uncached prefill time, ~65 ms per 8192-token chunk.
        "SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A": SPLIT_XLA_A2A,
        # With page-sharded latent caches (server_tp16_kvshard*.py): build that query
        # exchange's operand in one Pallas kernel (rope + W_UK + 640 pad) and unpack it
        # with one Pallas copy instead of XLA's relayout copies (same bits): -32 ms per
        # uncached 8192-token chunk at TP16 and EP16, decode unchanged. Needs the XLA
        # all-to-all; no effect on a replicated latent cache.
        "SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY": os.environ.get(
            "GLM_LOOP_SPLIT_FUSED_QUERY", SPLIT_XLA_A2A
        ),
        # Sparse MLA in native FP8 (QK and PV) where a call has >= 32 heads: the
        # token split's window and the kv-shard ops. Off: no faster than BF16 on tpu7x
        # (sharded-cache decode at 1-64 rows, the 8192-token window), and not bit-exact.
        "SGLANG_TPU_DSA_FP8_QK_PV": os.environ.get("GLM_LOOP_FP8_QKPV", "0"),
        # Sparse MLA chunk loop: chunk i + 1's SparseCore gather runs under chunk i - 1's
        # attention (bit-identical).
        "SGLANG_TPU_DSA_GATHER_AHEAD": os.environ.get("GLM_LOOP_GATHER_AHEAD", "1"),
        # With the split off, past 32k: q-block for batches of <= 256 live pages.
        "SGLANG_TPU_QBLOCK_SPARSE_MLA_PREFILL_LIVE_PAGES": os.environ.get(
            "GLM_LOOP_QBLOCK_LIVE_PAGES", "256"
        ),
        # Prefill MoE: quantize activations once per token and gather fp8 rows by pure
        # DMA (same bits); -0.8 ms per MoE layer at 8192 tokens, -150 ms per chunk.
        "SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH": os.environ.get(
            "GLM_LOOP_MOE_PREQUANT", "1"
        ),
    }
)
# libtpu >= 0.0.46 bug (#1137, fixed in 0.0.51): with large KV pools the fast-merge
# fallback corrupts SparseCore buffers (SparseCore halt or NaN routing).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_buffer_assignment_enable_fast_merge_fallback=false"
)
# Memory-space assignment skips prefetches that buy little per copied byte: same
# bits; DEP c64 TPOT 22.98 -> 22.52 ms, one-host c1 step 16.48 -> 16.17 ms (tpu7x).
CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] += (
    " --xla_tpu_msa_inefficient_use_to_copy_ratio=0.5"
)
# Opt-in sequence-parallel prefill (sglang_tpu/glm_loop_prefill_sp.py) for EXTEND batches
# of at least this many tokens (multiples of 2048): residual stream sharded over the 16
# ranks, o_proj / FFN sums by reduce-scatter. Not bit-exact. Its reduce-scatters need the
# SparseCore offload: with the base set's offload=false they lower to an all-reduce plus
# permutes (1356 vs 458 us at [8192, 6144] bf16). Today's graph has no other taken
# reduce-scatter; dropping the flag alone left serving outputs bit-identical.
PREFILL_SP_MIN_TOKENS = int(os.environ.get("GLM_LOOP_PREFILL_SP_MIN_TOKENS", "0"))
if PREFILL_SP_MIN_TOKENS > 0:
    CONFIG["runtime_env"]["SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS"] = str(
        PREFILL_SP_MIN_TOKENS
    )
    CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"] = " ".join(
        flag
        for flag in CONFIG["runtime_env"]["LIBTPU_INIT_ARGS"].split()
        if flag
        != "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
    )
# Opt-in, under that SP prefill at EP16 (GLM_LOOP_EP=16): MoE slots of batches of at least
# this many tokens run the fused EP MoE kernel on the token shard
# (sglang_tpu/glm_loop_fused_ep_moe.py). GLM_LOOP_PREFILL_FUSED_MOE_SHARED: "tp" (TP16
# shared expert reduce-scattered) or "replicated" (+37.7 MB per MoE layer per rank: cut
# the KV pool). Not bit-exact.
PREFILL_FUSED_MOE_MIN_TOKENS = int(
    os.environ.get("GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS", "0")
)
if PREFILL_SP_MIN_TOKENS > 0 and PREFILL_FUSED_MOE_MIN_TOKENS > 0:
    CONFIG["runtime_env"].update(
        {
            "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS": str(
                PREFILL_FUSED_MOE_MIN_TOKENS
            ),
            "SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED": os.environ.get(
                "GLM_LOOP_PREFILL_FUSED_MOE_SHARED", "tp"
            ),
        }
    )
