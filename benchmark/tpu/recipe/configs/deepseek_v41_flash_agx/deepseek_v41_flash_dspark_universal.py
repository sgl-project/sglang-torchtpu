"""The DSV4.1 AgentX env set that every per-concurrency recipe runs.

An optimization that helps at every concurrency goes in every per-c recipe
(deepseek_v41_flash_dspark_c{4,8,16,32,64,128,256}.py). Each of those calls

    apply_universal(CONFIG, name="c<N>", except_={KEY: "reason", ...})

after its own env lines. A recipe that does not (yet) run a universal key names it
in ``except_`` with the reason; the exceptions are recorded in
``UNIVERSAL_EXCEPTIONS[name]``, not in CONFIG (launch_server rejects unknown
top-level config fields). A per-c recipe never sets a universal key itself.
Keys in ``SPF_COUPLED_RUNTIME_ENV`` follow SGLANG_PREFILL_SPF instead (set SPF first).

Evidence: AgentX pairs on one tpu7x-8 host (DP8/EP8, DSpark). "product" is
tok/s/chip x p90 interactivity; "paired" ratios are per-request with 95% CIs;
GSM8K is GSM8K-1319 unless noted.
"""

import json
import os

# Placeholder for SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR when the environment does not
# set it; the loader refuses to start with it (same prefix as loader.py).
ENGRAM_TABLE_DIR_REQUIRED = (
    "REQUIRED: export SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=<directory of the MXFP4 "
    "Engram table export (engram_mxfp4_convert --layout engram-only)>"
)

UNIVERSAL_RUNTIME_ENV: dict[str, str] = {
    # --- Host scheduler and DP lockstep ---------------------------------------
    # Pin each rank's scheduler process to its own CPUs: the MLP-sync wait across
    # DP ranks halves, per-op costs unchanged. Paired interactivity: c16 p90 1.048
    # [1.003, 1.087] (j-854a9645-4110-4669-9b1b vs j-684a79db-2c0a-408d-86d3),
    # c32 +2.9% (j-fff55c92 vs j-b29f6ac4), c64 +2.3% (j-10b94a15-88dd-40a2-af97
    # vs j-b598a23c-9c0b-4fef-87d2); neutral at c4 (j-6643e364-2d36-454b-ae78 vs
    # j-eecd8be6-a630-4b97-879e). c4 adopted 2026-11-29 under the user's universal
    # rule (neutral = no regression; approved).
    "SGLANG_SET_CPU_AFFINITY": "1",
    # DP lockstep host overhead: MLP-sync rows through shared memory instead of
    # gloo (identical rows), an idle DP rank's spec inputs and attention metadata
    # reused per shape, DP token counts kept on device. c4: decode step wall
    # 15.28 -> 14.34 ms, DP gather wait 1.57 -> 0.56 ms; paired median 1.046
    # [1.039, 1.053] and 1.008 [1.002, 1.011], p90 1.010 / 1.014 n.s.
    # (j-115506ff-d740-4c11-abfb vs j-3cf9d790-7db7-4ccd-82cd;
    # j-27880e24-e456-42fc-a85b vs j-5c1cdf9e-08e7-45c9-9ebf); GSM8K 0.906
    # (j-45978f7e). c16 alone: product 0.990 (j-0b7878ea-05b5-430a-8a29 vs
    # j-b47e7127-a384-4059-b636). DP_SYNC_SHM is in the c128/c256 stacks (v6) and
    # all three in c32 tune (j-8c58e85e-6bc7-40c1-8a93).
    "SGLANG_TPU_DP_SYNC_SHM": "1",
    "SGLANG_TPU_SPEC_IDLE_INPUT_CACHE": "1",
    "SGLANG_TPU_DP_COUNT_CACHE": "1",
    # Attention-DP device token counts built in the padding program (round 4,
    # c256 j-347d0bad; c128 stack).
    "SGLANG_TPU_FUSED_DP_COUNTS": "1",
    # --- Host radix / prefix matching (exact) ---------------------------------
    # Prefix matching without the origin_input_ids + output_ids copy (part of the
    # exact bundle below: c4 j-ee0522c9, c256 j-64c7a577 / j-dffff5c3).
    "SGLANG_OPT_PREFIX_MATCH_NO_COPY": "1",
    # --- Eager mode -----------------------------------------------------------
    # Defer-and-fuse for the host-side eager ops. c4 product 1.057, GSM8K 0.905 vs
    # 0.907 (flips 36/34, p=0.905), accept 3.56; c16 (j-7fb46912 vs sweep c16) p90
    # 1.031, tok/s +0.8%, product 1.040.
    "SGLANG_TPU_EAGER_MODE": "DEFER_AND_FUSE",
    # Outside-graph embedding id clamp as one program under attention DP (stack
    # v4 at c256 j-347d0bad). Inert under EAGER_MODE=DEFER_AND_FUSE.
    "SGLANG_TPU_DSV41_FUSED_ID_CLAMP": "1",
    # --- Engram ---------------------------------------------------------------
    # Host Engram batch read with int64 indices: numerics-exact (16/16). c4, only
    # this differs (j-402c28f8 vs j-20dcea16): p90 1.020, median 1.012 [1.008,
    # 1.017]; product 1.022.
    "SGLANG_TPU_DSV41_ENGRAM_BATCH_INT64": "1",
    # Host Engram pack on 4 threads: c256 paired vs the sweep c256 point: p90
    # 1.015 (significant), tok/s/chip +2.6%; product 1.042.
    "SGLANG_TPU_DSV41_ENGRAM_PACK_THREADS": "4",
    # Engram on HBM for every Engram layer, history hashed on the device
    # (DEVICE_HISTORY), int32 MXFP4 row lookup, MXFP4 Engram tables (OCP export;
    # needs json_model_override_args below). The host table still loads as the
    # upload source; the host pack/staging keys are inert with DEVICE_HISTORY.
    # MAX_TOKENS must cover the largest forward incl. verify buckets x draft width
    # (the install check enforces it). Same pod, on vs off: c4 p90 1.144 [1.102,
    # 1.217], product ~1.23; c256 (j-edb71881) p90 1.145 [1.134, 1.157], median
    # 1.087, tok/s 0.977, product ~1.12. GSM8K 0.920 vs fp8 tables 0.908 (sign test
    # 36 vs 53, p=0.089 toward fp4).
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "all",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS": "65536",
    # The MXFP4 Engram table export (engram_mxfp4_convert --layout engram-only):
    # taken from the environment when the recipe is rendered; unset, the server
    # fails at weight load with a message naming this env (loader.engram_shard_of).
    "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": os.environ.get(
        "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR", ENGRAM_TABLE_DIR_REQUIRED
    ),
    # Engram HBM lookup rows gathered on the SparseCore (bitwise; >= SC_MIN_TOKENS
    # rows). Round 3: c256 j-70d2a752 141,297 tok/s/chip, p90 122.7 (product ~1.11
    # vs v2, cross-run); c4 j-29a46c98 neutral; GSM8K 0.914 vs 0.906 (p=0.29).
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    # Engram history: host extend rows cast on the host and uploaded without
    # waiting (exact; round 5, see SPEC_SIM_ACCEPT_COMPILED).
    "SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD": "1",
    # --- Spec slot tables / spec rows -----------------------------------------
    # Spec slot tables built on the device (same int32 ring table as the host
    # upload) and gathered only up to the step's KV-length bound (columns past it
    # hold the never-read null page). Exact: bitwise-identical attention inputs
    # (TPU _CHECK runs: 0 misses), GSM8K 0.917. Act on the spec device-rows path
    # (SPEC_DEVICE_ROWS + VERIFY_SWA_RING, base recipe). Same-pod pairs: c4 p90
    # 1.048 [0.969, 1.166], median 1.021 [1.012, 1.029]; c256 p90 1.015 [1.012,
    # 1.019], median 1.007 [1.005, 1.010].
    "SGLANG_TPU_DSV41_DEVICE_RING_TABLE": "1",
    "SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES": "1",
    # Spec device rows: reuse the host row layout and its upload while it repeats
    # (exact; round 5).
    "SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE": "1",
    # Draft SWA ring rows computed on device in commit(), no host window build
    # (round 6).
    "SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS": "1",
    # Simulated real-draft-token accept as one compiled op per bucket (bitwise).
    # Round 5 (with MAMBAISH_CONFIG_CACHE, ENGRAM_ASYNC_UPLOAD, ROW_LAYOUT_CACHE,
    # CSA2_PACKED_OPERANDS): c4 j-2f6f72aa product ~1.05 vs v4 (cross-run; paired
    # p90 1.029, median 1.089), GSM8K 0.913 vs 0.912 (p=1.0); c256 same-pod
    # j-bc7de026 p90 1.027 [1.026, 1.029], p90 TTFT 0.875, tok/s 1.006, product
    # ~1.033.
    "SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED": "1",
    # Hybrid-architecture probe cached per model config (host, exact; round 5).
    "SGLANG_TPU_MAMBAISH_CONFIG_CACHE": "1",
    # Precompiled sampler draw at the extend buckets (non-bitwise draws; round 4:
    # c4 j-212427c8 product ~1.03 vs v3; c256 j-347d0bad 142,473 tok/s/chip, p90
    # 129.0, product ~1.06 vs v3; GSM8K 0.912 vs 0.914, p=0.55).
    "SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS": "1",
    # DSpark sharded Markov drafts with fewer collectives (bitwise; round 4).
    "SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES": "1",
    # --- Exact bundle (measured together with Engram HBM and the slot tables) --
    # c4 same-pod j-ee0522c9 p90 1.280 [1.236, 1.331], tok/s 1.027, product
    # ~1.315; c256 cross-pod (j-64c7a577 / j-dffff5c3) p90 1.178 [1.176, 1.180],
    # tok/s 1.020, product ~1.20.
    # - push MoE K512: upstream's 1024-row kernel schedule at >= 1024 rows (bitwise)
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": "1024",
    # - fused o-proj: zero padded rows after the projection (bitwise)
    "SGLANG_TPU_DSV41_OPROJ_ROW_MASK": "1",
    # - SWA history/commit as whole-page copies (readable rows bitwise)
    "SGLANG_TPU_DSV41_SWA_PAGE_MOVES": "1",
    # --- Attention / mHC / indexer --------------------------------------------
    # Fused attention output projection (FP8 wo_a + wo_b in one Pallas kernel;
    # wo_a requantized to per-channel FP8, BF16 wo_a released). c4 (j-549beab4-
    # 4ff0-4e16-b660 vs j-73bf53ac-44d7-436e-96c1): paired median 1.023 [1.017,
    # 1.031], p90 1.062 n.s., median TTFT 0.959; o-proj 42.4 -> 24.7 us per layer
    # per verify (XProf j-cf23a401-c328-475d-ac85, ~1.03x the HBM floor). c64
    # (j-48518c8c-9c54-42dd-b883 vs j-44717140-1cc1-4baf-a65d) p90 1.054 [1.043,
    # 1.064], tok/s +1.1%, KV +4.4%; c128 (j-461ef6c2-2b2f-49ea-bc9d vs
    # j-0ec4825d-5b1a-4893-bb4b) p90 1.025 [1.021, 1.030], tok/s +2.1%, KV +4.5%,
    # GSM8K 0.911/0.908 vs 0.910/0.914 off; c256 (j-5fa78565-fffd-4f9f-99ed vs
    # j-9bcca990-173d-45cb-9ae1) p90 1.022 [1.012, 1.033], tok/s -0.3%, product
    # 1.019. c16/c32 adopted by mechanism (removes the ~0.4 ms/cycle BF16 wo_a
    # stream). Caveat: the c4 pair's tok/s/chip was -6.7%, attributed to the
    # client's replay schedule (one 300 s idle cap, 26 of 28 missing requests in
    # one trace; matched requests all faster), within c4 run-to-run noise.
    "SGLANG_TPU_DSV41_FUSED_OPROJ": "1",
    # Shifted mHC row floor 1 (exact). Measured with the indexer publication clamp:
    # c4 product 1.093, GSM8K 0.917 (flips 40/27, p=0.14), accept 3.48; c64
    # (j-0d42aad8 vs j-d7edaa78) p90 1.0015 n.s., median +1.5%, TTFT -5%, tok/s
    # +0.5%, product ~1.007. c16/c32 on the same basis.
    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": "1",
    # Indexer publication live-length clamp (dev line; measured with the shifted
    # mHC row floor and push dispatch), and its prefill counterpart.
    "SGLANG_TPU_DSV41_PUBLISH_CLAMP": "1",
    "SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL": "1",
    # mHC six-row mode at rows {6,12,18,24} (bitwise; engages at small verify rows
    # only, c256 verify rows never engage). Round 3, see ENGRAM_HBM_SC_GATHER.
    "SGLANG_TPU_DSV41_MHC_SIX_ROWS": "1",
    # Round 2 (c4 same-pod j-5d5c4fde vs 9fbc12cfd3: p90 1.026 [1.005, 1.052],
    # tok/s 0.975, product ~1.00; c256 j-8aac4535 130,690 tok/s/chip, p90 120.0,
    # product ~1.14 vs v1 cross-run; GSM8K 0.906 vs 0.904, p=0.81):
    # - kv RoPE in the G-B-lite qa_chain epilogue (bitwise; needs MHC_QA_EPILOGUE)
    "SGLANG_TPU_DSV41_QA_KV_ROPE": "1",
    # - decode indexer: compact-free block top-k + scorer maxima, verify-sized
    #   programs only (IDX_MAXIMA_MAX_ROWS default 384); non-bitwise (GSM8K)
    "SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT": "1",
    "SGLANG_TPU_DSV41_IDX_MAXIMA": "1",
    # - index-K writer: merge packed FP8 pages per run of slots (bitwise)
    "SGLANG_TPU_DSV41_IDX_KWRITE_RUNS": "1",
    # - decoder tail starts at L20 (last kv_source layer); non-bitwise, GSM8K via
    #   the stack
    "SGLANG_TPU_DSV41_TAIL_AT_SOURCE": "1",
    # Prefill indexer: no compact sort on streaming top-k ids (same set;
    # non-bitwise order; round 4).
    "SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT": "1",
    # qb_rope admits the 6- and 12-row verify buckets (round 6).
    "SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS": "1",
    # CSA2: one packed scalar-prefetch operand (bitwise; round 5).
    "SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS": "1",
    # --- SWA plans ------------------------------------------------------------
    # Extend SWA window plan sized to this rank's request slots instead of the
    # fixed extend batch of 64 (exact; a no-op at >= 64 slots per rank). c4
    # (j-13a56955 / j-7d1cea83) product x0.997 (flat), median TTFT -2.9%; c64
    # (j-0f04009f / j-d8028ecf) product x1.029, p90 x1.022 [1.019, 1.025]. GSM8K
    # 0.904 vs 0.903.
    "SGLANG_TPU_DSV41_SWA_PLAN_TRIM": "1",
    # SWA publish plan: plan a forward's write records once, pack each layer
    # against it (equivalence 16/16). c32 same-cluster pair: p90 1.0125, median
    # 1.007; product 1.016.
    "SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN": "1",
    # --- Fused EP / MoE -------------------------------------------------------
    # TP1 shared expert inside the push MoE op (non-bitwise; GSM8K via the stack;
    # round 3).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP": "1",
    # Chunked one-pass decode combine, only at >= 128 rows a shard (bitwise; v3).
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": "1",
    # Fused EP push: split exchange + padded push rows (round 6; kernel A/B, bitwise
    # on live rows: t6 split+pad16 -2.07 us/layer, t24 split+pad32 -2.14..-2.54
    # us/layer).
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SPLIT_EXCHANGE": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS": "16,32",
    # Fused MoE: SparseCore gather only from 1024 routed rows (small buckets on the
    # TensorCore gather: kernel A/B j-a62f8a6c TC -97 us/step at the c256 960-row
    # bucket; 1920+ stays on SC). Row-gated per bucket (the same TC/SC decision for
    # a given routed-row count at every c); c128 adopted 2026-11-29 by mechanism.
    "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": "1024",
    # DSpark draft MoE on fused EP (default-off switch, live rows only, dispatch
    # from the padded push size; startup fails if no draft layer engages; DSpark
    # drafters only). c128 pair x1.058, paired p90 1.030 [1.028, 1.032]; GSM8K-1319
    # 0.908 (j-8c3f0711) vs 0.914 base (j-ca410cc6), paired diff -0.0061 (5 vs 13
    # discordant, p=0.096 n.s.; watch item), real AL x1.0005. c256 v9 pair (B
    # j-c01ba622-0d37-4544-8064 vs A j-43ccb8cb-4570-44b7-b0e5) product x1.093
    # [1.073, 1.114], drafter ~x1.047 by subtraction; c4/c16/c32/c64 faster-or-equal on
    # kernel A/B at t 5-40 with numerics within bound. Drafter padding ratio
    # 0.63-0.83 at every c. The indexer SC-outside-cond (C1) is not in this series.
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "1",
    # Fused EP verify routes only the live rows. c4 same-tree j-1f0d4003
    # p90 1.060 [1.031, 1.083], median 1.017, tok/s 1.012, product
    # ~1.073, GSM8K 0.915 vs 0.913 (p=0.63); c256 j-059e59e3 p90 1.038 [1.037,
    # 1.040], median 1.055, tok/s 1.002, product ~1.040 (push -17% per core);
    # c256 p90 TTFT 1.113 (non-gating at c256).
    "SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS": "1",
    # DSpark draft MoE combine on the SparseCore above 30 MB of input+output
    # (>= ~1465 rows x 5120 bf16: the 1920-row c128-c256 draft combine); smaller
    # combines keep the TensorCore fallback (kernel A/B: SC loses at 960 rows).
    # Non-bitwise; round 3 at c256.
    "SGLANG_TPU_RAGGED_GATHER_REDUCE_TC_MAX_BYTES": "30000000",
}

UNIVERSAL_SERVER_ARGS: dict = {
    # MXFP4 Engram tables (the ENGRAM_TABLE_DIR export above).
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
    # Rust radix TreeCore on the host (exact: shadow 0 mismatches). c256 same-tree
    # pair j-d3b0f472 product ~1.052 (per-cycle pre 3.61 -> 2.54 ms); c32 same-pod
    # pair j-0129ab08-2a3a-45c8-84f6 product x1.068, p90 1.050 [1.043, 1.057] (queued
    # admission adm q1-4 1.59 -> 0.30 ms, calc_priority q5-16 0.68 -> 0.11 ms with
    # match reuse off). The extension (sha-pinned) ships at the path below in the TPU
    # image sha256:
    # b87b62723ca6b9c4c18f8b65f5c9c1990fbcc29ad4c28125447d09d1835a9196 and later
    # (smoke j-91a53fbc-e26e-4727-b917). An older image needs the .so staged in the
    # job payload and _EXTENSION overridden to /payload/<file>. _REQUIRED fails
    # startup instead of serving on the Python TreeCore (trees before the flag
    # ignore it: check "Tree Core: RustTpuTreeCore" on all 8 ranks there).
    # Pin moved 2026-11-30 to the build with the held-match touch API that
    # SGLANG_TPU_CALC_PRIORITY_HELD_MATCH uses (other calls unchanged), shipped at
    # /opt/sglang-rust-tree-core-fixa/ in image sha256:
    # aa6666cf87efb020850d8a9f5397e0bca82fa3f5077f960d15115df367ba1e61 (= b87b6272 + this
    # file; the previous 001f9b4a build stays at /opt/sglang-rust-tree-core/ for rollback).
    # c256 pairs j-8788634f / j-f4f55040 ran this file in both lanes.
    "SGLANG_TPU_DSV41_RUST_TREE_CORE": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION": (
        "/opt/sglang-rust-tree-core-fixa/mem_cache.cpython-312-x86_64-linux-gnu.so"
    ),
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256": (
        "277016365ec6bcec60ea133faf1ff31cc392e6015173246b7bcdd732815a043d"
    ),
}
UNIVERSAL_RUNTIME_ENV.update(RUST_TREE_CORE_RUNTIME_ENV)

# Coupled to shortest-prefill-first (SGLANG_PREFILL_SPF=1): set by apply_universal
# exactly when the recipe runs SPF (set SPF before calling it).
# The Python TreeCore's radix match memo / reuse (SGLANG_OPT_RADIX_MATCH_MEMO,
# SGLANG_OPT_TREE_MATCH_REUSE[_IDENTITY_CHECK]) are not set: every SPF recipe serves
# the Rust TreeCore (REQUIRED), where they do not apply.
# Not universal (per-c, recorded reasons):
# - SGLANG_PREFILL_SPF (shortest-prefill-first): c256 only. Core SPF alone measured
#   -3 % at c64 (c64 tune hol j-7abcb41d, SPF hold-back bug); with the hold-back
#   escape (SGLANG_TPU_SPF_HOLDBACK_FIX=1) it prices neutral at c4-c64 (+-2-3 pp), so it is not a universal add.
# - enable_mixed_chunk (Stage A): c128/c256 only (c32 product 0.971, j-f2c7f774).
# - v7 host cuts SGLANG_TPU_INGRESS_SHM + SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER:
#   per-c (c4, c8, c16, c256). c32 measured neutral (c32 tune v7lines j-06dacc35: p90
#   0.995 n.s., steady step -0.24 ms but pre tail-excess 0.41 -> 0.83 ms/cycle);
#   c64/c128 device-paced, unmeasured.
# - prefill_decode_interval and the chunk/compile buckets: scheduling knobs.
SPF_COUPLED_RUNTIME_ENV: dict[str, str] = {
    # SPF hold-back escape: back off
    # from reservations admission does not use. c64 pair 5 x1.010 (p90 n.s., engaged
    # 8/8; pre-agreed >= 1.00 rule); c256 adopts it (v9). Scheduling-only, exact.
    "SGLANG_TPU_SPF_HOLDBACK_FIX": "1",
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
