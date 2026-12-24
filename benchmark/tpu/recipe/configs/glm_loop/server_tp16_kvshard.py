"""GLM LoopLM tp16 (2x2x2) with the sparse-MLA latent cache sharded by page over the
attention-TP group: each rank stores 1/16 of the latent pages (9,616 instead of
73,216 B/token/rank), so long contexts run many more concurrent requests.

    GLM_LOOP_CONTEXT_LEN=92160 MODEL_PATH=<checkpoint> \\
        python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server_tp16_kvshard.py

The fixed pool fits GLM_LOOP_FIT_REQUESTS requests of decode90k's 90,000 + 1,024
tokens up to context 92,160 and of the whole context past it, e.g. 792 pages each at
GLM_LOOP_CONTEXT_LEN=101376 (extend10k: 89,984 cached + 10,000 new + 1 output).

Prefill-heavy serving (expert parallel, sequence-parallel prefill): decode is slower
than the default TP16 experts (decode90k TPOT +35% at cc8, +4% at cc64), so this is a
boot option for prefill-bound traffic, not the default.

    GLM_LOOP_EP=16 GLM_LOOP_EXPERT_LOCATION=<ep16 R=0 file from \\
        benchmark/tpu/glm_loop/ep_placement.py> \\
    GLM_LOOP_PREFILL_SP_MIN_TOKENS=2048 \\
    GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS=2048 \\
    GLM_LOOP_PREFILL_FUSED_MOE_SHARED=replicated \\
    GLM_LOOP_CONTEXT_LEN=101376 MODEL_PATH=<checkpoint> \\
        python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server_tp16_kvshard.py

Uncached 8192-token chunk on a 2x2x2 tpu7x slice, MTP recipe unless noted: TP16
0.964 s; EP16 + placement 0.792 s; + SP 0.692 s; + fused EP MoE 0.601 s (0.558 s
without MTP). The fused token-split query (on by default) saves another 32 ms at
TP16, EP16 and EP16 + SP. A placement fitted with ep_placement.py --objective
per-chunk (needs per-step routing records) saves another ~5 ms per chunk at EP16. SP and the fused MoE are not bit-exact (GSM8K-1319 within
noise). With the MTP draft (server_tp16_kvshard_mtp.py) and its 51,200-page pool the
replicated shared expert (+2.64 GiB per rank) leaves the 8192-token program short of
HBM: it loads through libtpu's defragment-and-retry and XLA schedules it under a
tighter memory limit. GLM_LOOP_PREFILL_FUSED_MOE_SHARED=tp measured as fast there
(0.603 s) without the extra HBM (GSM8K-1319 not yet run with it).
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_loop.server_tp16 import CONFIG as _TP16_CONFIG
from benchmark.tpu.recipe.configs.glm_loop.server_tp16 import CONTEXT_LENGTH

KV_SHARDS = int(os.environ.get("GLM_LOOP_MLA_KV_SHARDS", "16"))
# Index keys sharded like the latent: 4,576 instead of 9,616 B/token/rank.
INDEX_SHARDS = KV_SHARDS > 1 and os.environ.get("GLM_LOOP_INDEX_KEY_SHARDS", "1") == "1"
PAGE_SIZE = _TP16_CONFIG["server_args"]["page_size"]
# 92,160: the context decode90k runs at (its 91,024 tokens rounded up to 1,024).
FIT_REQUEST_TOKENS = int(
    os.environ.get(
        "GLM_LOOP_FIT_REQUEST_TOKENS",
        str(CONTEXT_LENGTH if CONTEXT_LENGTH > 92160 else 90000 + 1024),
    )
)
FIT_REQUEST_PAGES = -(-FIT_REQUEST_TOKENS // PAGE_SIZE)
# Requests of 90,000 + 1,024 (712 pages each) the fixed pool holds at 16 shards: 44
# at 9,616 B/token/rank (35.9 GiB, ~3.7 GiB of mem 0.9's budget left for prefill
# transients); with index shards the chunk-8192 compile bounds it (80 overflowed HBM at
# compile: 99.27 of 94.74 GB; 64 fits).
FIT_REQUESTS = int(
    os.environ.get("GLM_LOOP_FIT_REQUESTS", "64" if INDEX_SHARDS else "44")
)
MAX_RUNNING = int(os.environ.get("GLM_LOOP_MAX_RUNNING", str(max(48, FIT_REQUESTS))))
# Fixed pool: keeps the compile cache hitting. 512 pages of slack: at exactly FIT x 712
# pages a cached cc=FIT run admitted FIT - 1 (eviction of a waiting request's prefix).
MAX_TOTAL_TOKENS = os.environ.get(
    "GLM_LOOP_MAX_TOTAL_TOKENS",
    str((FIT_REQUESTS * FIT_REQUEST_PAGES + 512) * PAGE_SIZE)
    if KV_SHARDS == 16
    else None,
)

CONFIG = deepcopy(_TP16_CONFIG)
CONFIG["server_args"].update(
    {
        "max_running_requests": MAX_RUNNING,
        "torch_compile_max_bs": MAX_RUNNING,
        "tpu_compile_bs": sorted(
            {b for b in (1, 2, 4, 8, 16, 32, 48, 64) if b < MAX_RUNNING} | {MAX_RUNNING}
        ),
    }
)
if MAX_TOTAL_TOKENS:
    CONFIG["server_args"]["max_total_tokens"] = int(MAX_TOTAL_TOKENS)
CONFIG["runtime_env"]["SGLANG_TPU_DSA_MLA_KV_SHARDS"] = str(KV_SHARDS)
# Decode attention gathers and attends only each row's own candidates, 128 slots
# per block: a rank holds ~128 of a row's 2048 Top-K (1 block for most rows). Per
# layer at 8 / 64 rows: 58 -> 51 / 150 -> 111 us.
CONFIG["runtime_env"]["SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK"] = os.environ.get(
    "GLM_LOOP_KV_SHARD_RAGGED_BLOCK", "128"
)
# Rows that ragged path takes (MTP verify batches up to this size).
CONFIG["runtime_env"]["SGLANG_TPU_DSA_KV_SHARD_RAGGED_MAX_ROWS"] = os.environ.get(
    "GLM_LOOP_KV_SHARD_RAGGED_MAX_ROWS", "64"
)
# Decode batches of at least this many rows gather the q_b output and absorb W_UK
# for all heads here (+1 GB HBM per rank); 0 keeps the absorbed-query gather.
CONFIG["runtime_env"]["SGLANG_TPU_DSA_KV_SHARD_RAW_Q_MIN_ROWS"] = os.environ.get(
    "GLM_LOOP_KV_SHARD_RAW_Q_MIN_ROWS", "0"
)
# The token split (on from server_tp16.py) gathers each prefill batch's live latent
# pages unsharded on every rank per layer, then attends its window there.
if INDEX_SHARDS:
    CONFIG["runtime_env"].update(
        {
            "SGLANG_TPU_DSA_INDEX_KEY_SHARDS": "1",
            # Candidates per rank in the decode top-k merge (2048 = exact).
            "SGLANG_TPU_DSA_INDEX_SHARD_TOPK": os.environ.get(
                "GLM_LOOP_INDEX_SHARD_TOPK", "1024"
            ),
        }
    )
# Decode-sized batches: one-shot query all-gather and one one-shot all-to-all of
# bf16 partials + f32 lse instead of XLA's all-gathers and f32 reduce-scatter.
CONFIG["runtime_env"]["SGLANG_TPU_DSA_MLA_KV_SHARD_A2A_MERGE"] = os.environ.get(
    "GLM_LOOP_KV_SHARD_A2A", "1"
)
# Later loop cycles keep at most this many MiB per rank of cycle 0's gathered Top-K
# rows alive; past it they gather again (same bits). 10240 rebuilds 12 of 28 loop
# slots at 8192 tokens and none at <= 4096: the 8192-token extend program's temp drops
# from 21.7 to ~14.8 GiB, so MTP + chunk 8192 boots at 46,080 pages (>= 5 rebuilt
# slots needed) and at ctx 101,376 with 51,200 pages (>= 9). No measured cost.
CONFIG["runtime_env"]["SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB"] = os.environ.get(
    "GLM_LOOP_PREFIX_STASH_MIB", "10240"
)
