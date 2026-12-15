"""The DSV4.1 AgentX env set that every per-concurrency recipe runs.

An optimization that helps at every concurrency goes in every per-c recipe
(deepseek_v41_flash_dspark_c{4,16,32,64,128,256}.py). Each of those calls

    apply_universal(CONFIG, name="c<N>", except_={KEY: "reason", ...})

after its own env lines. A recipe that does not (yet) run a universal key names it
in ``except_`` with the reason; the exceptions are recorded in
``UNIVERSAL_EXCEPTIONS[name]``, not in CONFIG (launch_server rejects unknown
top-level config fields). A per-c recipe never sets a universal key itself.
Keys in ``SPF_COUPLED_RUNTIME_ENV`` follow SGLANG_PREFILL_SPF instead (set SPF first).
"""

import json

UNIVERSAL_RUNTIME_ENV: dict[str, str] = {
    # --- Host scheduler and DP lockstep ---------------------------------------
    # Pin each rank's scheduler process to its own CPUs, which shortens the
    # MLP-sync wait across DP ranks.
    "SGLANG_SET_CPU_AFFINITY": "1",
    # DP lockstep host overhead: MLP-sync rows through shared memory instead of
    # gloo (identical rows), DP token counts kept on device.
    "SGLANG_TPU_DP_SYNC_SHM": "1",
    "SGLANG_TPU_DP_COUNT_CACHE": "1",
    # Attention-DP device token counts built in the padding program.
    "SGLANG_TPU_FUSED_DP_COUNTS": "1",
    # --- Host radix / prefix matching (exact) ---------------------------------
    # Prefix matching without the origin_input_ids + output_ids copy (exact).
    "SGLANG_OPT_PREFIX_MATCH_NO_COPY": "1",
    # --- Eager mode -----------------------------------------------------------
    # Defer-and-fuse for the host-side eager ops.
    "SGLANG_TPU_EAGER_MODE": "DEFER_AND_FUSE",
    # Outside-graph embedding id clamp as one program under attention DP.
    # Inert under EAGER_MODE=DEFER_AND_FUSE.
    "SGLANG_TPU_DSV41_FUSED_ID_CLAMP": "1",
    # Engram on HBM for every Engram layer, history hashed on the device
    # (DEVICE_HISTORY), int32 MXFP4 row lookup, MXFP4 Engram tables (OCP export;
    # needs json_model_override_args below). The host table still loads as the
    # upload source; the host pack/staging keys are inert with DEVICE_HISTORY.
    # MAX_TOKENS must cover the largest forward incl. verify buckets x draft width
    # (the install check enforces it). MXFP4 tables are lossy relative to the FP8
    # checkpoint tables.
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "all",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS": "65536",
    # Engram HBM lookup rows gathered on the SparseCore (bitwise; >= SC_MIN_TOKENS
    # rows).
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    # Engram history: host extend rows cast on the host and uploaded without
    # waiting (exact).
    "SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD": "1",
    # --- Spec slot tables / spec rows -----------------------------------------
    # Spec slot tables built on the device (same int32 ring table as the host
    # upload) and gathered only up to the step's KV-length bound (columns past it
    # hold the never-read null page). Exact: bitwise-identical attention inputs
    # (the _CHECK mode compares them against the host tables). Act on the spec
    # device-rows path (SPEC_DEVICE_ROWS + VERIFY_SWA_RING, base recipe).
    "SGLANG_TPU_DSV41_DEVICE_RING_TABLE": "1",
    "SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES": "1",
    # Draft SWA ring rows computed on device in commit(), no host window build.
    "SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS": "1",
    # Simulated real-draft-token accept as one compiled op per bucket (bitwise).
    "SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED": "1",
    # Hybrid-architecture probe cached per model config (host, exact).
    "SGLANG_TPU_MAMBAISH_CONFIG_CACHE": "1",
    # Precompiled sampler draw at the extend buckets (non-bitwise draws).
    "SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS": "1",
    # --- Exact host/kernel schedule keys ----------------------------------------
    # - push MoE K512: upstream's 1024-row kernel schedule at >= 1024 rows (bitwise)
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": "1024",
    # - SWA history/commit as whole-page copies (readable rows bitwise)
    "SGLANG_TPU_DSV41_SWA_PAGE_MOVES": "1",
    # --- Attention / mHC / indexer --------------------------------------------
    # Fused attention output projection (FP8 wo_a + wo_b in one Pallas kernel;
    # wo_a requantized to per-channel FP8, BF16 wo_a released). Removes the BF16
    # wo_a weight stream and frees its HBM for KV.
    "SGLANG_TPU_DSV41_FUSED_OPROJ": "1",
    # Shifted mHC row floor 1 (exact).
    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": "1",
    # Prefill counterpart of the indexer publication live-length clamp.
    "SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL": "1",
    # mHC six-row mode at rows {6,12,18,24} (bitwise; engages only at small
    # verify row counts).
    "SGLANG_TPU_DSV41_MHC_SIX_ROWS": "1",
    # kv RoPE in the MHC_QA_EPILOGUE qa_chain epilogue (bitwise; needs
    # MHC_QA_EPILOGUE).
    "SGLANG_TPU_DSV41_QA_KV_ROPE": "1",
    # Decode indexer: compact-free block top-k + scorer maxima, verify-sized
    # programs only (IDX_MAXIMA_MAX_ROWS default 384); non-bitwise.
    "SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT": "1",
    "SGLANG_TPU_DSV41_IDX_MAXIMA": "1",
    # Decoder tail starts at L20 (last kv_source layer); non-bitwise.
    "SGLANG_TPU_DSV41_TAIL_AT_SOURCE": "1",
    # Prefill indexer: no compact sort on streaming top-k ids (same set;
    # non-bitwise order).
    "SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT": "1",
    # qb_rope admits the 6- and 12-row verify buckets.
    "SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS": "1",
    # CSA2: one packed scalar-prefetch operand (bitwise).
    "SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS": "1",
    # --- SWA plans ------------------------------------------------------------
    # Extend SWA window plan sized to this rank's request slots instead of the
    # fixed extend batch of 64 (exact; a no-op at >= 64 slots per rank).
    "SGLANG_TPU_DSV41_SWA_PLAN_TRIM": "1",
    # SWA publish plan: plan a forward's write records once, pack each layer
    # against it (exact).
    "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": "1",
    # --- Fused EP / MoE -------------------------------------------------------
    # TP1 shared expert inside the push MoE op (non-bitwise).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP": "1",
    # Chunked one-pass decode combine, only at >= 128 rows a shard (bitwise).
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": "1",
    # Fused EP push: padded push rows (bitwise on live rows).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
    # Fused MoE: SparseCore gather only from 1024 routed rows (smaller buckets use
    # the TensorCore gather, which is faster there). Row-gated per bucket (the same
    # TC/SC decision for a given routed-row count at every concurrency).
    "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": "1024",
    # DSpark draft MoE on fused EP (default-off switch, live rows only, dispatch
    # from the padded push size; startup fails if no draft layer engages; DSpark
    # drafters only).
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "1",
    # Fused EP verify routes only the live rows (padding rows skip dispatch and
    # the expert matmuls).
    "SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS": "1",
    # DSpark draft MoE combine on the SparseCore above 30 MB of input+output
    # (>= ~1465 rows x 5120 bf16, e.g. a 1920-row draft combine); smaller
    # combines keep the TensorCore fallback. Non-bitwise.
    "SGLANG_TPU_RAGGED_GATHER_REDUCE_TC_MAX_BYTES": "30000000",
}

UNIVERSAL_SERVER_ARGS: dict = {
    # MXFP4 Engram tables, requantized from the checkpoint's FP8 tables while loading.
    "json_model_override_args": json.dumps(
        {
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
                "engram_embed_quant": "mxfp4",
            }
        }
    ),
}

RUST_TREE_CORE_RUNTIME_ENV: dict[str, str] = {
    # Rust radix TreeCore on the host (exact). The release TPU image builds the
    # extension from rust/sglang-radix-tree against its own torch; a custom image
    # must do the same (scripts/tpu/build_rust_tree_core.py). _REQUIRED fails
    # startup instead of falling back to the Python TreeCore (the server logs
    # "Tree Core: RustTpuTreeCore" on each rank). The extension carries the
    # held-match touch API that SGLANG_TPU_CALC_PRIORITY_HELD_MATCH uses. A release
    # image run with a source checkout mapped over it does not load the bundled build
    # by itself: set SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION and _SHA256 to the
    # image's .so path and sha256.
    "SGLANG_TPU_DSV41_RUST_TREE_CORE": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1",
}
UNIVERSAL_RUNTIME_ENV.update(RUST_TREE_CORE_RUNTIME_ENV)

# AgentX serves chat requests with thinking on: requests that set no thinking
# mode or reasoning effort get thinking and high effort in the rendered prompt,
# and responses are split into reasoning, content and tool calls. Applied by
# both layouts (apply_universal here; the layout-2 base sets them directly).
THINKING_RUNTIME_ENV: dict[str, str] = {
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV41_REASONING_EFFORT": "high",
}
THINKING_SERVER_ARGS: dict = {
    "reasoning_parser": "auto",
    "tool_call_parser": "auto",
}
UNIVERSAL_RUNTIME_ENV.update(THINKING_RUNTIME_ENV)

# The draft runs at its stored precision: no recipe lowers the DSpark draft's
# weights or scoring below the checkpoint's own handling (the draft wo_a stays
# BF16; the Markov head scores against the BF16 vocab slice, which is kept),
# except where DRAFT_PRECISION_EXCEPTIONS names the recipe and key.
DRAFT_PRECISION_KEYS: tuple[str, ...] = (
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD",
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16",
)
# Recipe name -> {draft precision key: why that recipe may run it}.
DRAFT_PRECISION_EXCEPTIONS: dict[str, dict[str, str]] = {
    "c4": {
        "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": (
            "user decision 2026-12-14: the FP8 Markov head may run at c4, "
            "gated on real accept length and GSM8K-1319"
        ),
    },
}
UNIVERSAL_SERVER_ARGS.update(THINKING_SERVER_ARGS)

# Coupled to shortest-prefill-first (SGLANG_PREFILL_SPF=1): set by apply_universal
# exactly when the recipe runs SPF (set SPF before calling it).
# Per-c keys, not in this set:
# - SGLANG_PREFILL_SPF (shortest-prefill-first): c256 only.
# - enable_mixed_chunk (mixed prefill + verify step): c128/c256 only.
# - host-path keys SGLANG_TPU_INGRESS_SHM + SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER:
#   per-c (c4, c16, c256).
# - prefill_decode_interval and the chunk/compile buckets: scheduling knobs.
SPF_COUPLED_RUNTIME_ENV: dict[str, str] = {
    # SPF hold-back escape: back off from reservations admission does not use.
    # Scheduling-only, exact.
    "SGLANG_TPU_SPF_HOLDBACK_FIX": "1",
    # Held calc_priority matches on the Rust TreeCore
    # (sglang_tpu/calc_priority_held_match.py): without them every SPF pass
    # re-walks every waiting prompt. Exact. Needs the held-match extension the
    # Rust pin above names.
    "SGLANG_TPU_CALC_PRIORITY_HELD_MATCH": "1",
}

# Recipe name -> {universal key: reason it is not applied there}.
UNIVERSAL_EXCEPTIONS: dict[str, dict[str, str]] = {}


def apply_universal(
    config: dict, *, name: str, except_: dict[str, str] | None = None
) -> None:
    """Set every universal key on ``config`` except those in ``except_``.

    ``except_`` maps a universal key to the (non-empty) reason the recipe does
    not run it; it is recorded in ``UNIVERSAL_EXCEPTIONS[name]``.
    """
    except_ = dict(except_ or {})
    universal = UNIVERSAL_RUNTIME_ENV.keys() | UNIVERSAL_SERVER_ARGS.keys()
    unknown = sorted(except_.keys() - universal)
    if unknown:
        raise ValueError(f"{name}: not universal keys: {unknown}")
    for key, reason in except_.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{name}: exception {key} needs a non-empty reason")
    # A per-c recipe never sets a universal key itself (neither to override it
    # nor for an excepted key): the universal set and the exceptions are the
    # only source of these keys.
    preset = sorted(
        k
        for k in (*UNIVERSAL_RUNTIME_ENV, *SPF_COUPLED_RUNTIME_ENV)
        if k in config.get("runtime_env", {})
    ) + sorted(k for k in UNIVERSAL_SERVER_ARGS if k in config.get("server_args", {}))
    if preset:
        raise ValueError(f"{name}: universal keys already set by the recipe: {preset}")
    for key, value in UNIVERSAL_RUNTIME_ENV.items():
        if key not in except_:
            config["runtime_env"][key] = value
    for key, value in UNIVERSAL_SERVER_ARGS.items():
        if key not in except_:
            config["server_args"][key] = value
    if config["runtime_env"].get("SGLANG_PREFILL_SPF") == "1":
        config["runtime_env"].update(SPF_COUPLED_RUNTIME_ENV)
    UNIVERSAL_EXCEPTIONS[name] = except_
