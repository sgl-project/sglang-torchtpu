"""DeepSeek-V4.1-Flash + its bundled DSpark draft on one tpu7x-8 host.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark.py

The deepseek_v41_flash.py deployment with DSpark on the
experimental TPU spec worker: the target and draft graphs are traced by the
direct tracer and each compiled once on an owner rank (--use-spmd-compile).
The draft's MoE shards over the target's EP8 group (~1.6 GB/device). The
target graphs and the four draft block graphs are SPMD-safe
(VERIFY_SPMD_SAFE=1 checks every rank), so they share the owner-rank compile.
MODEL may point at object storage (gs://...); weights and Engram tables stream
from it.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash import (
    CONFIG as BASE_CONFIG,
)

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"].update(
    {
        # The draft weights are the mtp.* tensors of the target checkpoint.
        "speculative_algorithm": "DSPARK",
        # 5 draft tokens per step: the verify runs 6 rows per request.
        "speculative_dspark_block_size": 5,
        # At 0.85 the larger KV pool leaves the 2048-token extend program
        # ~280 MB short of HBM at load; 0.83 loads every graph.
        "mem_fraction_static": 0.83,
        # Under attention DP any rank's prefill chunk stalls all 8 ranks' spec
        # decode. The prefill delayer holds a lone request up to 30 passes,
        # re-matching its prefix each pass, which only adds TTFT on agentic
        # traffic. Instead, run 4 decode rounds after each prefill step.
        "enable_prefill_delayer": False,
        "prefill_decode_interval": 4,
        # Keeps only request-owned SWA windows, so prefix hits replay the
        # bounded SWA tail instead of reserving an SWA pool.
        "disable_radix_cache": False,
        "enable_encoder_swa_bounded_replay": True,
        # Decoder SWA bounded replay (CED prefill): a prefix hit recomputes only
        # the late-layer rows each request keeps ("prompt" rows below).
        "enable_decoder_swa_bounded_replay": True,
        # Session-aware radix eviction (#2369) stays off: the DeepSeek-V4.1
        # validator rejects --enable-session-radix-cache together with
        # --enable-encoder-swa-bounded-replay ("does not support radix sessions
        # yet"), and this recipe needs encoder replay.
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
        # Each rank holds 1/8 of the LM head; the target verify and the draft
        # score their rows through one all-to-all pair.
        "SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD": "1",
        # Decoder replay keeps each extend request's prompt tail rows.
        "SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS": "prompt",
        # DP routing by pending uncached prompt tokens; routed_dp_rank is an
        # affinity hint (new prompts may move, continuations follow their cache).
        "SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN": "0.25",
        "SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED": "1",
        # Routed experts on fused EP MoE v2 (#2267): local routing, no DP gather
        # or all-reduce of the padded batch. It needs the shared expert on TP1.
        "SGLANG_TPU_DSV41_FUSED_EP": "1",
        "SGLANG_SHARED_EXPERT_TP1": "1",
        # K32Z experts keep the checkpoint's FP4 codes and per-32 scales
        # (lossless). "auto" pushes up to 1024 rows per rank (K512's push path,
        # 128-row tiles; only the expert FFN differs) and all-gathers above
        # (256-row tiles).
        "SGLANG_TPU_DSV41_EXPERT_FORMAT": "k32z",
        "SGLANG_TPU_DSV41_FUSED_EP_DISPATCH": "auto",
        # Spec-step host pipelining: upload the DSV4.1 metadata fields in one
        # packed transfer, build the slot-only draft/verify attention metadata
        # ahead of the blocking reads, and build the position-dependent rows on
        # the device so the step skips its sequence-length read.
        "SGLANG_TPU_DSV41_PACKED_METADATA": "1",
        "SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA": "1",
        "SGLANG_TPU_SPEC_DEVICE_ROWS": "1",
        # DSpark verify attends the request-window SWA rings directly (exact).
        "SGLANG_TPU_DSV41_VERIFY_SWA_RING": "1",
        # mHC flat stream collapse: sum the four column slices instead of an FP32
        # [T, 4, D] reduce. NOT bitwise vs the view combine (the view path rounds
        # each pre*x product to BF16 before the FP32 sum; this one sums FP32
        # products).
        "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE": "1",
    }
)

# tcmalloc for the host side (scheduler, tokenizer, metadata building) when the
# image ships it. The recipe is evaluated on the serving host, so images without
# the library still start with the default allocator.
_TCMALLOC = "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
if os.path.exists(_TCMALLOC):
    _preload = os.environ.get("LD_PRELOAD", "")
    if _TCMALLOC not in _preload.split(":"):
        CONFIG["runtime_env"]["LD_PRELOAD"] = ":".join(
            p for p in (_TCMALLOC, _preload) if p
        )
