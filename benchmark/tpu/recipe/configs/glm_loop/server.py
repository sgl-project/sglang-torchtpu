"""GLM LoopLM (GLM-5-1028-Provider) text serving on one tpu7x host (tp8), DSA.

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server.py

First version: later loop cycles attend on a torch path (sglang_tpu/glm_loop_attention),
so prefill chunks stay short.
"""

import json
import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG

MODEL_PATH = os.environ.get("MODEL_PATH")
if not MODEL_PATH:
    raise RuntimeError(
        "Set MODEL_PATH to the GLM-5-1028-Provider checkpoint directory."
    )
CONTEXT_LENGTH = 16384
MAX_RUNNING = 16
PREFILL_CHUNK = int(os.environ.get("GLM_LOOP_PREFILL_CHUNK", "4096"))
# Routed experts over GLM_LOOP_EP expert-parallel groups (expert TP of tp_size / EP inside
# each); 1 = expert TP over all ranks.
EP_SIZE = int(os.environ.get("GLM_LOOP_EP", "1"))

CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": MODEL_PATH,
        "served_model_name": "zai-org/GLM-5-1028-Provider",
        "tp_size": 8,
        "ep_size": EP_SIZE,
        "language_model_only": True,
        "context_length": CONTEXT_LENGTH,
        "chunked_prefill_size": PREFILL_CHUNK,
        "max_prefill_tokens": PREFILL_CHUNK,
        "tpu_compile_tokens": [PREFILL_CHUNK],
        "max_running_requests": MAX_RUNNING,
        "torch_compile_max_bs": MAX_RUNNING,
        "tpu_compile_bs": [1, 2, 4, 8, 16],
        "attention_backend": "pallas_tpu_mla_sparse",
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 128,
        "disable_radix_cache": os.environ.get("GLM_LOOP_RADIX", "0") != "1",
        # Weights take ~88.2 of 94.7 GiB per core: 0.96 leaves ~3.8 GiB slack, ~2.5 GiB KV.
        "mem_fraction_static": float(os.environ.get("GLM_LOOP_MEM_FRACTION", "0.96")),
        "disable_shared_experts_fusion": True,
        "watchdog_timeout": 3600,
        # Parallel page-cache prefetch: the checkpoint sits on HDD NFS.
        "weight_loader_prefetch_checkpoints": True,
        "weight_loader_prefetch_num_threads": 8,
        "reasoning_parser": "glm45",
        "tool_call_parser": "glm47",
        # Direct tracing; SPMD compile builds each warmup graph once for all tp ranks.
        "tpu_compile_tracer": os.environ.get("GLM_LOOP_TRACER", "direct"),
        "moe_runner_backend": os.environ.get("GLM_LOOP_MOE_BACKEND", "auto"),
        "use_spmd_compile": os.environ.get("GLM_LOOP_SPMD_COMPILE", "1") == "1",
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_ENABLE_STREAMING_MOE_KERNEL": os.environ.get(
            "GLM_LOOP_STREAMING_MOE", "1"
        ),
        # Every decode batch streams its experts (1.8-4.2x over gmm_v2 at 16..1 tokens).
        "SGLANG_TPU_STREAMING_MOE_MAX_TOKENS": str(MAX_RUNNING),
        "SGLANG_TPU_FP8_MOE_FP32_SCALES": "1",
        # The requant chain peaks at several f32 chunks: free / 4 OOMed with ~6 GiB free.
        "SGLANG_TPU_FP8_MOE_REQUANT_FREE_DIVISOR": "16",
        # Prefill attention fetches a query block's pages once (1.9x per 2048-token chunk).
        "SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL": os.environ.get(
            "GLM_LOOP_QBLOCK_PREFILL", "1"
        ),
        # Keep the checkpoint in host page cache so a reboot skips the slow NFS read.
        "SGLANG_TPU_RELEASE_CHECKPOINT_PAGE_CACHE": "0",
    }
)
if EP_SIZE > 1:
    # EP decode / verify batches (< 1024 tokens) take the sort-free one-hot rank route
    # instead of the counting route's SparseCore row gather (50-80 us per layer); prefill
    # buckets (>= 1024 tokens) are unchanged. EP8xTP2 decode90k TPOT cc8 29.8 -> 24.3 ms,
    # cc64 74.1 -> 70.9. 0 turns it off.
    CONFIG["runtime_env"]["SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD"] = (
        os.environ.get("GLM_LOOP_EP_DENSE_THRESHOLD", "1024")
    )
# Vision-encoder patch buckets (one compiled ViT program each; a frame pads to the
# smallest that holds it). 32,400 covers the checkpoint processor's
# max_image_tokens=8000 (32,000 patches); a larger frame runs the tower eagerly
# and compiles at serving time.
VIT_PATCH_BUCKETS = os.environ.get(
    "GLM_LOOP_VIT_PATCH_BUCKETS", "1024,4096,9216,16384,32400"
)


def with_vision(config: dict) -> dict:
    """``config`` serving image (and video) input through the checkpoint's ViT.

    The tower (~0.65B BF16 params, TP-sharded) and 3-D MRoPE positions come back;
    every prefill enters the compiled forward as input_embeds
    (sglang_tpu/compilation/glm_loop_compile_policy.py).
    """
    config = deepcopy(config)
    config["server_args"]["language_model_only"] = False
    runtime_env = config["runtime_env"]
    runtime_env["SGLANG_TPU_VIT_PRECOMPILE_SIZES"] = VIT_PATCH_BUCKETS
    if (
        "SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB" in runtime_env
        and "GLM_LOOP_PREFIX_STASH_MIB" not in os.environ
    ):
        # The tower's weights and programs (ViT buckets, draft input_embeds
        # extends) left the text-only budget short: every vision boot hit a
        # program-load OOM at the end of warmup and libtpu unloaded programs to
        # retry. A 640 MiB cycle-0 slot per rank at 8192 tokens, so 8192 keeps
        # 12 of 28 loop slots (4 more rebuild their Top-K gather, same bits;
        # 3 more at 4096 tokens) and the 8192-token extend temp drops ~2.5 GiB.
        runtime_env["SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB"] = "8192"
    return config


# Static expert placement: a core --init-expert-location file (physical_to_logical_map,
# no redundant experts), e.g. from benchmark/tpu/glm_loop/ep_placement.py. Unset keeps
# the contiguous layout.
EXPERT_LOCATION = os.environ.get("GLM_LOOP_EXPERT_LOCATION")
if EXPERT_LOCATION:
    CONFIG["server_args"]["init_expert_location"] = EXPERT_LOCATION
# Rope tables hold max_position_embeddings rows per core; a lower cap (>= context length) frees HBM.
MAX_POSITION = os.environ.get("GLM_LOOP_MAX_POSITION")
if MAX_POSITION:
    cap = {"max_position_embeddings": int(MAX_POSITION)}
    CONFIG["server_args"]["json_model_override_args"] = json.dumps(
        {**cap, "text_config": cap}
    )
# Text only by default; GLM_LOOP_VISION=1 builds the vision tower.
if os.environ.get("GLM_LOOP_VISION", "0") == "1":
    CONFIG = with_vision(CONFIG)
