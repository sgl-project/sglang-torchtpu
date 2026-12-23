"""Amazon Ergo (1.1T-A55B MXFP4) + Ergo-dspark high-concurrency AgentX recipe (c=8..32).

Layered on top of `agentx_dspark.py` so low-concurrency (`c=1/c=4`) serving stays
100% untouched. Targets 1-host TPU7x (`2x2x1`, TP8/EP8) at `c=8, 16, 32` with:
- Expanded HBM KV capacity (`mem_fraction_static=0.96`, `swa_full_tokens_ratio=0.05`):
  ~2.34M full-attention tokens (+16% vs 2.02M) and ~116.7K device SWA tokens (+73% vs 67.6K
  at r=0.03), reducing SWA-only eviction at c=8 (HBM hit 75.3% -> 81.9%) while keeping
  ~3.78 GB/core free post-compile.
- Decoupled host HiCache (`hicache_size=48` GB/rank target = 40.8 GB full [9.96M tok,
  1.64x] + 7.2 GB SWA [586K tok, 1.56x] at `hicache_swa_fraction=0.15`, plus ~25.5 GB/rank
  DSpark draft host pool = 73.5 GB/rank total = 588 GB across 8 ranks on 945 GiB host RAM)
  + `weight_loader_drop_cache_after_load=True` to drop post-load OS page cache before
  HiCache allocation.
- Session-aware host RadixCache (`enable_session_radix_cache=True` keyed on
  `X-Correlation-ID`, which `aiperf` sends per conversation/subagent; `session_coverage_host_only`
  keeps device eviction LRU while protecting active sessions in host HiCache).
- Finer compile buckets (`tpu_compile_bs=[1, 4, 8, 12, 16, 24, 32]`,
  `tpu_compile_tokens=[1024, 2048, 4096]`) to reduce verify and incremental-turn prefill
  padding.
- Keeps `SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE="131072"` (do not lower to 16384
  alongside reduced `swa_full_tokens_ratio`; A/B stride independently).
- Prefill `batched_rpa` tiling (`SGLANG_TPU_FORCE_RPA_PREFILL_BQ=1024`,
  `SGLANG_TPU_FORCE_RPA_PREFILL_BKV=1024`, `SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1`):
  eliminates 25% `q1280` tail-row waste on 1024/2048/4096 chunks and skips full-tile
  causal masks (1.45x on 340K full-attention prefill; only enable `SKIP_FULL_TILE_MASK`
  with `(1024, 1024)`, NOT with auto `(1280, 1280)`).

- Prefill MoE `2 RS + 1 AG` with sharded `shared_norm` + residual add
  (`SGLANG_TPU_ERGO_PREFILL_MOE_RS_AG=1`): replaces 2× full-tensor MoE AllReduces on prefill
  (`T > 512`, `T % tp == 0`) with 2× ReduceScatter + sharded norm/add + 1× AllGather
  (-10.1% on EXTEND-4096 @ 300K, 580.7 -> 522.0 ms; T <= 512 decode/verify bit-identical).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/ergo/agentx_dspark_hc.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.ergo.agentx_dspark import CONFIG as BASE_CONFIG

CONFIG = deepcopy(BASE_CONFIG)

# Explicit `hicache_size` (GB/rank) overrides `hicache_ratio` and enables
# `hicache_swa_fraction` to decouple host SWA capacity from device SWA ratio.
CONFIG["server_args"].pop("hicache_ratio", None)

CONFIG["server_args"].update(
    {
        "mem_fraction_static": 0.96,
        "swa_full_tokens_ratio": 0.05,
        "tpu_compile_bs": [1, 4, 8, 12, 16, 24, 32],
        "tpu_compile_tokens": [1024, 2048, 4096],
        "hicache_size": 48,
        "hicache_swa_fraction": 0.15,
        "weight_loader_drop_cache_after_load": True,
        "enable_session_radix_cache": True,
        "session_id_header": "X-Correlation-ID",
        "session_leaf_at_prompt_end": True,
        "session_coverage_host_only": True,
        "session_release_evicted_leaf": True,
    }
)
CONFIG["runtime_env"].update(
    {
        "TPU_PREMAPPED_BUFFER_SIZE": "4294967296",
        "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
        "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
        # (1024, 1024) + SKIP_FULL_TILE_MASK=1: 1.45x on 340K MIXED prefill (-108.6 ms/16L).
        # Do NOT enable SKIP_FULL_TILE_MASK with auto (1280, 1280) (VREG spill -> 0.52x).
        "SGLANG_TPU_FORCE_RPA_PREFILL_BQ": "1024",
        "SGLANG_TPU_FORCE_RPA_PREFILL_BKV": "1024",
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
        # Prefill MoE (T > 512, T % tp == 0): 2 RS + sharded shared_norm/add + 1 AG (-10.1% EXTEND-4096).
        "SGLANG_TPU_ERGO_PREFILL_MOE_RS_AG": "1",
    }
)
