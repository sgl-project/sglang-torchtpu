"""Single-host Muse Spark 1M-context AgentX recipe (TPU v7x, 4 chips / TP8).

Reproduces the 1-hour single-host AgentX submission configuration (`SUBMIT1H-v1`,
c=48, 3600s, W10, seed=42): FP8 SEQ_ALONG_LANE KV with lossless Huffman HiCache
compression, async lookahead H2D load-back with readiness-gated deferral,
Strategy-Z (Stratz) prefill duty-cycle pacing, SPTP prefill kernels, Wave-7 TP8
decode megakernel, and fused FP8 DFlash2 megakernel.

Env override knobs (defaults match `SUBMIT1H-v1`):
    MUSE_MODEL_PATH                     Target model path
                                        (default: /models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4)
    MUSE_DRAFT_MODEL_PATH               Windowed DFlash2 draft model path
                                        (default: /tmp/muse-spark-open-dflash2-windowed)
    STRATZ_DUTY_U                       Stratz prefill duty-cycle ceiling u (default: 0.148)
    HICACHE_SIZE_GB                     Per-rank host HiCache pool size in GiB (default: 80)
    MUSE_SPARK_SIMULATE_ACC_LEN         Simulated speculative acceptance length (default: 3.06;
                                        set "0", "off", or "" to omit SGLANG_SIMULATE_ACC_LEN
                                        and SGLANG_SIMULATE_ACC_TOKEN_MODE for unsimulated
                                        speculative decoding)
    MUSE_SPARK_SIMULATE_ACC_TOKEN_MODE  Simulated acceptance token mode
                                        (default: real-draft-token)

1. Stage the all-SWA windowed DFlash2 draft directory locally (3-line config patch):

    SWA_DRAFT=/tmp/muse-spark-open-dflash2-windowed
    DRAFT_SRC=/models/RadixArk/Muse-Spark-Open-DFlash2
    mkdir -p "$SWA_DRAFT" && for f in "$DRAFT_SRC"/*; do
      [ "$(basename "$f")" = "config.json" ] || ln -sfn "$f" "$SWA_DRAFT/$(basename "$f")"
    done
    python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); c.update(is_hybrid_swa=True, hybrid_layer_pattern=[1]*c["num_hidden_layers"]); json.dump(c,open(sys.argv[2],"w"),indent=2)' \
      "$DRAFT_SRC/config.json" "$SWA_DRAFT/config.json"

2. Launch the server from the repo root:

    python3 -m benchmark.tpu.launch_server \
        --config recipe/configs/muse_spark/singlehost_agentx_1h_dflash_compress.py

3. Sanity check with curl (`max_tokens=512` allows ~217 reasoning tokens):

    curl -s http://127.0.0.1:30000/v1/chat/completions \
      -H 'Content-Type: application/json' -d '{
        "model": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 512, "temperature": 0
      }'

4. Run the 1-hour AgentX benchmark (c=48, 3600s, W10, seed=42):

    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_DATASETS_OFFLINE \
      AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 \
      AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
      AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
      AIPERF_UI_REALTIME_METRICS_ENABLED=true \
      AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
      aiperf profile --scenario inferencex-agentx-mvp \
      --url http://127.0.0.1:30000 --endpoint /v1/chat/completions \
      --endpoint-type chat --streaming \
      --model meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
      --tokenizer /models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
      --concurrency 48 --benchmark-duration 3600 --stats-interval 30 \
      --random-seed 42 --failed-request-threshold 0.10 \
      --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
      --warmup-requests-per-lane 10 --trace-idle-gap-cap-seconds 300 \
      --warmup-grace-period 3600 --use-server-token-count --no-gpu-telemetry \
      --tokenizer-trust-remote-code --num-dataset-entries 393 \
      --slice-duration 1.0 --public-dataset semianalysis_cc_traces_weka_062126 \
      --server-metrics http://127.0.0.1:30000/metrics
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG

MODEL_PATH = os.environ.get(
    "MUSE_MODEL_PATH", "/models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
)
DRAFT_MODEL_PATH = os.environ.get(
    "MUSE_DRAFT_MODEL_PATH", "/tmp/muse-spark-open-dflash2-windowed"
)
STRATZ_DUTY_U = os.environ.get("STRATZ_DUTY_U", "0.148")
HICACHE_SIZE_GB = int(os.environ.get("HICACHE_SIZE_GB", "80"))
SIMULATE_ACC_LEN = os.environ.get("MUSE_SPARK_SIMULATE_ACC_LEN", "3.06").strip()
SIMULATE_ACC_TOKEN_MODE = os.environ.get(
    "MUSE_SPARK_SIMULATE_ACC_TOKEN_MODE", "real-draft-token"
)


def _is_simulate_acc_enabled(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("", "0", "off"):
        return False
    try:
        return float(normalized) > 0.0
    except ValueError:
        return True


_SIMULATE_ACC_ENABLED = _is_simulate_acc_enabled(SIMULATE_ACC_LEN)

# Single-host TP8 compile flags: pin DVFS P-state 7, disable fast-merge buffer
# assignment fallback, and offload gather collectives to SparseCore.
_LIBTPU_FLAGS = (
    "--xla_tpu_enable_async_collective_fusion=true",
    "--xla_tpu_overlap_compute_collective_tc=true",
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true",
    "--xla_tpu_enable_latency_hiding_scheduler=true",
    "--xla_latency_hiding_scheduler_rerun=10",
    "--xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative",
    "--xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative",
    "--xla_tpu_dvfs_p_state=7",
    "--xla_tpu_buffer_assignment_enable_fast_merge_fallback=false",
    "--xla_tpu_offload_gather_to_sparsecore=true",
)

CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "host": "0.0.0.0",
        "port": 30000,
        "model_path": MODEL_PATH,
        "served_model_name": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        "tp_size": 8,
        "ep_size": 1,
        "quantization": "modelopt_fp4",
        "moe_runner_backend": "pallas_tpu_fused_rs",
        "attention_backend": "pallas_tpu_rpa_batched",
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        # Keep the model's native 1M context for AgentX trajectories.
        "context_length": None,
        "max_running_requests": 22,
        "torch_compile_max_bs": 22,
        # Compile bs=1..20 plus bs=22 (skipping 21 saves one decode graph while
        # keeping bs=22 aligned to the R=96 megakernel bucket at q=4).
        "tpu_compile_bs": [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            22,
        ],
        "chunked_prefill_size": 8192,
        "max_prefill_tokens": 8192,
        "tpu_compile_tokens": [4096, 8192],
        "swa_full_tokens_ratio": 0.0625,
        # Leave 7% HBM headroom for the R=96 decode and 8192-token prefill graphs.
        "mem_fraction_static": 0.93,
        "disable_radix_cache": False,
        "reasoning_parser": "muse",
        "tool_call_parser": "muse",
        "weight_loader_prefetch_checkpoints": True,
        "watchdog_timeout": 3600,
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": DRAFT_MODEL_PATH,
        "speculative_num_draft_tokens": 4,
        "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
        "schedule_policy": "fcfs",
        "scheduler_recv_interval": 8,
        "prefill_decode_interval": 128,
        "prefill_decode_interval_min_bs": 10,
        "prefill_decode_interval_below_min_bs": 8,
        "prefill_chunk_share_min_tokens": 1024,
        "enable_cache_report": True,
        "enable_metrics": True,
        # Write-through Raiden HiCache with lossless host compression and
        # X-Correlation-ID session radix retention.
        "enable_hierarchical_cache": True,
        "hicache_io_backend": "raiden",
        "hicache_mem_layout": "page_first_fused",
        "hicache_ratio": 3.0,
        "hicache_size": HICACHE_SIZE_GB,
        "hicache_write_policy": "write_through",
        "hicache_swa_fraction": 0.2,
        "enable_session_radix_cache": True,
        "session_id_header": "X-Correlation-ID",
        "session_leaf_at_prompt_end": True,
        "session_coverage_host_only": True,
    }
)
CONFIG["runtime_env"].update(
    {
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "1"),
        "LIBTPU_INIT_ARGS": " ".join(_LIBTPU_FLAGS),
        "FORCE_SINGLE_HOST": "1",
        "LOCAL_SIZE": "8",
        # Muse TP8 decode megakernel, SPTP prefill, and FP8 SEQ_ALONG_LANE KV.
        "SGLANG_TPU_MUSE_MEGAKERNEL": "1",
        "SGLANG_TPU_KV_PACK_HEADS": "1",
        "SGLANG_DFLASH_ROW_PARALLEL_FC": "1",
        "SGLANG_DFLASH_CONV_MATMUL_EXPAND": "1",
        "SGLANG_TPU_DFLASH_FP8_DRAFT": "1",
        "SGLANG_SPEC_TP_SYNC": "rng",
        "SGLANG_TPU_ALLOW_SPEC_RECOMPILE": "1",
        "SGLANG_INIT_NEW_TOKEN_RATIO": "1.0",
        "SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR": "1.0",
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
        "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": "16384",
        "SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS": "512",
        "SGLANG_TPU_MK_FOLD_ATTN_SCALE": "1",
        "SGLANG_TPU_MK_SAL_FP8_DOT": "2",
        "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
        "SGLANG_TPU_RPA_ONES_V": "1",
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
        "SGLANG_TPU_RPA_TRANSPOSED": "1",
        "SGLANG_HICACHE_QUIET_SYNC_EVERY": "50",
        "TPU_PREMAPPED_BUFFER_SIZE": "4294967296",
        "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
        # 22 running requests x 4 verify tokens = 88 rows, padded to 96.
        "SGLANG_TPU_MUSE_MK_MAX_ROWS": "96",
        **(
            {
                # AgentX golden acceptance length for 4-token verify (3 draft tokens).
                "SGLANG_SIMULATE_ACC_LEN": SIMULATE_ACC_LEN,
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": SIMULATE_ACC_TOKEN_MODE,
            }
            if _SIMULATE_ACC_ENABLED
            else {}
        ),
        "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "15",
        "SGLANG_TPU_MUSE_MK_OPT": "1",
        "SGLANG_TPU_MUSE_MK_PREFILL": "1",
        "SGLANG_TPU_MUSE_MK_QBLOCK": "256",
        "SGLANG_TPU_MUSE_MK_ATTN_COL_MASK": "1",
        # Host launch, scheduler affinity, and fused FP8 DFlash2 megakernel.
        "SGLANG_SET_CPU_AFFINITY": "1",
        "SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING": "1",
        "SGLANG_TPU_ALLOC_DECODE_FAST_PATH": "1",
        "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
        "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": "1",
        "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS": "2",
        "SGLANG_TPU_DFLASH2_MEGAKERNEL": "1",
        "SGLANG_TPU_DFLASH2_MK_WEIGHT_DTYPE": "fp8",
        "SGLANG_TPU_DFLASH2_MK_TARGET_LM_DTYPE": "fp8",
        # Lossless FP8 Huffman host KV compression (0.845 compressed slot ratio
        # expands the 80 GiB/rank pool within the 800 GB host anon RAM budget;
        # 785.07 GB / 731.15 GiB peak).
        "SGLANG_TPU_HICACHE_COMPRESS": "1",
        "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO": "0.845",
        "SGLANG_TPU_HICACHE_COMPRESS_THREADS": "16",
        "SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES": "256",
        "SGLANG_TPU_HICACHE_COMPRESS_ORDERED_SLOTS": "1",
        "SGLANG_TPU_HICACHE_COMPRESS_MAX_WAVE": "128",
        # Async lookahead H2D load-back and readiness-gated admission deferral.
        "SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK": "1",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK": "1",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS": "2",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS": "1048576",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT": "2",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_SLOT_HEADROOM": "2",
        "SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK": "1",
        "SGLANG_TPU_HICACHE_DEFER_MAX_STEPS": "128",
        "SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS": "5",
        # Strategy-Z (Stratz) prefill duty-cycle pacing and P90-P50 interactivity
        # Band-Pass thresholds (targets a <20% p90-p50 interactivity gap;
        # SUBMIT1H-v1 achieved 19.75%, Arm 13A'-1H achieved 20.05%).
        "SGLANG_TPU_SINGLEHOST_P90_SHADOW": "1",
        "SGLANG_TPU_SINGLEHOST_SHADOW_LOG_EVERY_STEPS": "500",
        "SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS": "15.8",
        "SGLANG_TPU_SINGLEHOST_ISO_T_MID_MS": "15.3",
        "SGLANG_TPU_SINGLEHOST_ISO_T_HARD_MS": "17.6",
        "SGLANG_TPU_SINGLEHOST_ISO_MAX_WAIT_STEPS": "850",
        "SGLANG_TPU_SINGLEHOST_ISO_AGED_CADENCE_STEPS": "16",
        "SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U": STRATZ_DUTY_U,
        "SGLANG_TPU_SINGLEHOST_STRATZ_MIN_BS": "7",
        "SGLANG_TPU_SINGLEHOST_STRATZ_REFILL_MIN_MS": "350.0",
        "SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE": "0",
        "SGLANG_TPU_SINGLEHOST_ISO_QUEUE_SLOPE_MS": "0.04",
    }
)
