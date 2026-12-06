"""Kimi-K3.1-Pro on the megakernel programs, both programs in one engine per
2x2x4 tpu7x slice (tp32), for InferenceX AgentX.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/colocated_program.py

Each engine prefills and decodes (sglang_tpu/k3_programs/sglang_colocated.py):
the prefill program shares the decode program's routed experts (both at expert
parallelism 8), and a request goes from prefill to decode in place. Weights
come pre-sharded per host (python -m sglang_tpu.k3_programs.tools preshard).
``_program.colocated_defaults`` sets Kimi-K3.1-Pro's model, its DSpark draft
at a pinned revision, the pre-shard, the kernel settings, host-side
bookkeeping, a 150-round prefill wait, the TensorCore's highest clock,
Prometheus metrics and no reasoning or tool-call parser.

Environment:
    K3_PROGRAM_CONCURRENCY          this engine's share of the client concurrency
                                    (default 1: 4 running requests, 32 KDA
                                    checkpoints and 32 prefix tails; others:
                                    size_for_concurrency)
    K3_PROGRAM_RUNNING              running requests
    K3_PROGRAM_PREFILL_CHECKPOINTS  KDA checkpoints
    K3_PROGRAM_PREFIX_TAILS         prefix tails
    K3_PROGRAM_PREFILL_DECODE_INTERVAL  decode steps after a prefill batch (32)
    K3_PROGRAM_SCHEDULE_POLICY      lpm (default) or fcfs
    K3_PROGRAM_PREFILL_WAIT         scheduler rounds a prefill waits for
                                    decoding requests (default 150, 0: off):
                                    the waiting request's time to first token
                                    traded for the decoding requests'
                                    inter-token latency
                                    (sglang_tpu/hooks/k3_program.py)
    K3_PROGRAM_OVERLAP              overlap scheduling (default 1)
    K3_PROGRAM_SPEC_SCHEDULE        the DSpark drafts per batch size
                                    (default 1:1:7,2:16:3,17:64:0)
    K3_PROGRAM_SIMULATE_ACC_LENGTHS curve, or drafts:length,... (unset: the
                                    decode verifies its drafts; see _program)
    K3_PROGRAM_LIBTPU_EXTRA         libtpu flags on top of the recipe's
                                    (default --xla_tpu_dvfs_p_state=7, empty
                                    for none)
    SGLANG_TPU_K3_PROGRAM_PRESHARDED pre-sharded weights directory (default
                                    /presharded-k31)
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3.server import CONFIG as SERVER_CONFIG
from benchmark.tpu.recipe.configs.kimi_k3_1 import _program

CONCURRENCY = int(os.environ.get("K3_PROGRAM_CONCURRENCY", "1"))
CONTEXT_LENGTH = 1 << 20
KV_DTYPE = "fp8_e4m3"
# One logical block: 512 FP8 tokens on each of the 32 ranks.
PAGE_SIZE = 32 * 512


def size_for_concurrency(
    config: dict,
    concurrency: int,
    *,
    checkpoints: int | None = None,
    tails: int | None = None,
) -> dict:
    """``config``'s running requests, KDA state slots and prefix tails for
    ``concurrency``, this engine's share of the client concurrency, or the
    given ``checkpoints`` / ``tails`` (each follows its environment variable
    when set)."""
    # Decoding requests, up to the 64 rows the programs' plain decode is
    # checked to; the prefill takes its share of the same slots.
    running = min(64, max(4, 2 * concurrency))
    # A session has one request in flight: K3_PROGRAM_RUNNING (e.g. the
    # concurrency) frees the state slots planned for the second (three blocks
    # each, sglang plans up to five a running request).
    running = int(os.environ.get("K3_PROGRAM_RUNNING", running))
    # Both programs' weights take ~80 GB of a rank's 96 GB: the pools are
    # small, and every KDA state (a checkpoint, a running request's slot) takes
    # three of their blocks, a tail four -- each block a page of KV. A prefix
    # hit resumes only at a checkpoint, and running requests hold several slots
    # each (sglang plans five), so a burst evicts checkpoints: at concurrency 8,
    # 24 checkpoints left long sessions matching a few pages of their contexts
    # while most of the KV pool sat idle, and 64 checkpoints with 48 tails left
    # too little KV (sessions evicted each other's pages). Eight checkpoints
    # and three tails a session, up to 64 checkpoints.
    if checkpoints is None:
        checkpoints = min(64, max(16, 8 * concurrency))
    checkpoints = int(os.environ.get("K3_PROGRAM_PREFILL_CHECKPOINTS", checkpoints))
    config["server_args"].update(
        max_running_requests=running,
        # sglang caps max_running_requests at a fifth of the slots under
        # overlap scheduling.
        max_mamba_cache_size=max(checkpoints + 2 * running, 5 * running),
    )
    if tails is None:
        tails = max(8, 3 * concurrency)
    config["runtime_env"]["SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS"] = os.environ.get(
        "K3_PROGRAM_PREFIX_TAILS", str(tails)
    )
    return config


CONFIG = deepcopy(SERVER_CONFIG)
server_args = CONFIG["server_args"]
for key in (
    "tpu_compile_tokens",
    "tpu_compile_bs",
    "torch_compile_max_bs",
    "enable_torch_compile",
    "mamba_ssm_dtype",
):
    server_args.pop(key, None)
server_args.update(
    {
        "host": "0.0.0.0",
        "speculative_algorithm": "K3_PROGRAM",
        "kv_cache_dtype": KV_DTYPE,
        "page_size": PAGE_SIZE,
        "context_length": CONTEXT_LENGTH,
        "chunked_prefill_size": PAGE_SIZE,
        "max_prefill_tokens": PAGE_SIZE,
        "mem_fraction_static": 0.92,
        "skip_server_warmup": True,
        # AgentX traces reach 990k tokens: a long prompt's max_tokens is cut to
        # what the context leaves, rather than the request (and the run) failing.
        "allow_auto_truncate": True,
        # usage.prompt_tokens_details.cached_tokens, for AgentX's cache metrics.
        "enable_cache_report": True,
        # The prefix cache: KV pages, a KDA checkpoint per page-aligned prefill
        # chunk, and tails past the last full page (sglang_tails). The running
        # requests' slots come out of the same state slots.
        "disable_radix_cache": False,
        "mamba_radix_cache_strategy": "extra_buffer",
        # Checkpoints at the prefill's page-sized chunks only (the decode
        # program keeps its requests' KDA state; K3ProgramAlgo sets the same).
        "mamba_track_interval": PAGE_SIZE * (1 << 16),
        "max_total_tokens": None,
        # Decode steps between prefill batches: a long prompt's chunks would
        # otherwise stop every decoding request on the engine until it ends.
        # 32 (with lpm) against 16 (fcfs) at AgentX concurrency 8 on hardware:
        # the same throughput, lower ITL and higher TTFT.
        "prefill_decode_interval": int(
            os.environ.get("K3_PROGRAM_PREFILL_DECODE_INTERVAL", "32")
        ),
        # Waiting prefills by arrival (fcfs) or longest cached prefix first
        # (lpm: a session's next turn, a few pages of new work, before a cold
        # prompt that starts from scratch).
        "schedule_policy": os.environ.get("K3_PROGRAM_SCHEDULE_POLICY", "lpm"),
    }
)
runtime_env = CONFIG["runtime_env"]
for key in (
    "SGLANG_TPU_K3_STATIC_FP8",
    "SGLANG_TPU_ENABLE_K3_HOST_SPLIT_GEMV",
    "SGLANG_TPU_ENABLE_TWOLEVEL_ALLREDUCE",
    "SGLANG_K3_MERGE_MOE_ALLREDUCE",
    "SGLANG_TPU_ENABLE_K3_ATTN_RES_KERNEL",
    "SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER",
    "SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD",
):
    runtime_env.pop(key, None)
runtime_env.update(
    {
        "SGLANG_TPU_EAGER_MODE": "DEFER_NEVER",
        # Keep the compile cache (tmpfs) after warmup: an executable compiled
        # while serving is then loaded, not compiled again, after a restart.
        "SGLANG_TPU_RELEASE_COMPILE_ARTIFACTS": "0",
        "SGLANG_TPU_K3_PROGRAM_SPEC_SCHEDULE": os.environ.get(
            "K3_PROGRAM_SPEC_SCHEDULE", "1:1:7,2:16:3,17:64:0"
        ),
        # Overlap scheduling: the decode program's next step launches while
        # the scheduler processes the last one's tokens.
        "SGLANG_TPU_K3_PROGRAM_OPT_OVERLAP": os.environ.get("K3_PROGRAM_OVERLAP", "1"),
    }
)
# One session's sub-agents prefill beside it: 32 KDA checkpoints keep its path,
# and 32 prefix tails keep the turn before last's tail for a rollback turn.
size_for_concurrency(
    CONFIG,
    CONCURRENCY,
    **({"checkpoints": 32, "tails": 32} if CONCURRENCY == 1 else {}),
)
_program.colocated_defaults(CONFIG)
