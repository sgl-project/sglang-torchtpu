"""Amazon Ergo (1.1T-A55B MXFP4) + Ergo-dspark AgentX serving recipe on 1-host TPU7x (2x2x1).

Combines:
- Target `Amazon-FMR/Ergo` (TP8/EP8, 3:1 SWA-512 + global NoPE) with:
  - 3-D raw uint8 e8m0 MXFP4 scales (`SGLANG_TPU_MXFP4_COMPACT_U8_SCALES=1`, -11.8 GiB/core HBM)
  - `pallas_tpu_rpa_batched` + `fp8_e4m3` sequence-along-lane KV (`SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1`,
    `SGLANG_TPU_RPA_BATCHED_MULTI_QUERY_DECODE=1`, `page_size=256`, `swa_full_tokens_ratio=0.0625`,
    ~1.95M HBM full-attention tokens, +65.5% vs `rpa_v3` bf16)
  - Fused non-gated `few_token_moe_nongated` (`SGLANG_TPU_FEW_TOKEN_MOE_MAX_TOKENS=16`) +
    merged routed/shared bf16 MoE all-reduce + `tpu_compile_tracer="direct"` (~22.7 ms/step at 340K ctx)
  - Prefill-decode interleaving (`prefill_decode_interval=16`, `min_bs=4`, `below_min_bs=4`)
    and 3x host-RAM HiCache (`tpu-sync` / `write_through`,
    `SGLANG_HICACHE_QUIET_SYNC_EVERY=50`)
- Draft `Amazon-FMR/Ergo-dspark` (`DSparkDraftModel`, `block_size=8` -> 9 verify rows,
  `target_layer_ids=[1, 16, 31, 46, 61]`) on the experimental TPU spec worker with
  TP-sharded `fc` (`SGLANG_DFLASH_ROW_PARALLEL_FC=1`) and `pallas_tpu_rpa_v3` in `bfloat16`
  (token-major `rpa_v3` at 1 KV head/rank uses identical 512 B/tok/layer for `bf16` and `fp8`,
  while `bf16` preserves full DSpark acceptance length).

Verified on 1-host TPU7x (2x2x1):
- GSM8K-200 greedy: 92.0% (vs 91.0% pre-stack baseline), 200-prompt mean_AL=5.478 (vs 5.476)
- AgentX (`cc-traces-weka-062126`, c=1..32, 240/600s windows): 0% failures, 0 retractions, 0 OOMs
  - c=1 ~22.7 ms/step at 340K ctx; see `agentx_dspark_hc.py` for c=8..32 tuning.
  - Keep `SGLANG_TPU_DFLASH_FP8_DRAFT=0` (-3% AL) and `SGLANG_TPU_DFLASH_DRAFT_KV_RING=0` (-11% AL).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/ergo/agentx_dspark.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.ergo.server_mxfp4_singlehost import (
    CONFIG as BASE_CONFIG,
)

CONTEXT_LENGTH = 1048576

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "context_length": CONTEXT_LENGTH,
        "attention_backend": "pallas_tpu_rpa_batched",
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        "max_running_requests": 32,
        "torch_compile_max_bs": 32,
        "tpu_compile_bs": [1, 4, 8, 16, 32],
        "swa_full_tokens_ratio": 0.0625,
        "tpu_compile_tracer": "direct",
        "prefill_chunk_share_min_tokens": 1024,
        "prefill_decode_interval": 16,
        "prefill_decode_interval_min_bs": 4,
        "prefill_decode_interval_below_min_bs": 4,
        "scheduler_recv_interval": 8,
        "enable_cache_report": True,
        "enable_metrics": True,
        # 3x host-RAM HiCache for multi-turn AgentX prefix reuse.
        "enable_hierarchical_cache": True,
        "hicache_ratio": 3.0,
        "hicache_write_policy": "write_through",
        "hicache_io_backend": "tpu-sync",
        "hicache_mem_layout": "page_first_fused",
        "speculative_algorithm": "DSPARK",
        "speculative_draft_model_path": "Amazon-FMR/Ergo-dspark",
        # 8 draft tokens per step: verify runs 9 rows per request.
        "speculative_dspark_block_size": 8,
        "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
        "speculative_draft_kv_cache_dtype": "bfloat16",
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
        "SGLANG_TPU_RPA_BATCHED_MULTI_QUERY_DECODE": "1",
        "SGLANG_TPU_FEW_TOKEN_MOE_MAX_TOKENS": "16",
        # Cover DSpark verify batches on the dense MoE permute path.
        "SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD": "512",
        "SGLANG_HICACHE_QUIET_SYNC_EVERY": "50",
        "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
        "SGLANG_RAGGED_VERIFY_MODE": "static",
        "SGLANG_SPEC_TP_SYNC": "rng",
        # Shards fc.weight [8192, 40960] across TP8 (~84 MB vs 671 MB/core).
        "SGLANG_DFLASH_ROW_PARALLEL_FC": "1",
        "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": "131072",
        "SGLANG_INIT_NEW_TOKEN_RATIO": "1.0",
        "SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR": "1.0",
    }
)
