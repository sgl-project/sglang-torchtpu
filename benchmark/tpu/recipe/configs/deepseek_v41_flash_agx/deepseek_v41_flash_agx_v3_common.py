"""AgentX v3 (2026-12-17): clean, composable Layout-2 recipes for DeepSeek-V4.1-Flash + DSpark.

Replaces flat env-var overrides with self-documenting, layered dictionaries covering the
verified Wave 4b + R4 + BF16 whole-draft megakernel + generalized production greedy top-1
verify head stack on ``v14-clean-final``:

- ``BF16_DRAFT_HEAD_ENV`` (mandatory on EVERY concurrency): enforces strict BF16 draft head
  (``SGLANG_TPU_DSV41_MARKOV_FP8_HEAD="0"``, ``SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16="0"``).
- ``V15_VERIFY_DRAFT_MK_ENV``: Layout-2 verify megakernel (L0+L1 fusion, L14 Engram exit,
  V-619/V-631 knobs), whole-draft megakernel (auto-BF16 head), FP8-word HBM Engram, generalized
  production greedy top-1 verify head (``SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS="1"``; the
  unset ``HEAD_TOP1_PALLAS`` is turned on by ``MEGA_V4_BITWISE_BUNDLE``, so eligible rows take the
  Pallas top-1 kernel; active in both ``CONFIG`` and ``PRODUCTION_CONFIG`` for greedy
  ``temp == 0`` batches and always falling back to full-vocab FP8 logits on ``temp > 0`` or
  logprobs/penalties/grammar/bias), and clean ``MEGA_V4_BITWISE_BUNDLE`` (verified bitwise
  kernels only; zero dead regressions).
- ``V15_HOST_FAST_ENV``: verified bitwise steady-decode and extend host fast paths
  (``STREAM_BEFORE_RETIRE``, ``COMMIT_IN_VERIFY``, ``LEAN_VERIFY``, ``LEAN_DRAFT``,
  ``C4_HOST_TAIL_BUNDLE``, ``HOST_CEILING_CUT`` with ``INGEST_STRIDE`` kept at default ``1``,
  ``HOST3_FAST``, ``EXTEND_HOST_FAST``).
- ``V15_SP_PREFILL_ENV``: Wave 3 + Wave 4 + Wave 4b sequence-parallel encoder prefill stack
  (2-level RS, FP8 MoE AG, fused single-core o-proj, local/no-gather router, draft extend KV
  skip, MoE nowhere select no-gather; p2048 21.80 ms in T-662 / B-368).
- ``AGENTX_R4_REPLICAS_ENV`` (opt-in): R4 expert replicas (``dsv41_flash_ep4_c4_replicas_r4.json``,
  +1.84 GB HBM/device). Exact weight copies (mathematically general; validated on GSM8K-1319 x6
  R-281+R-282 mean 0.966768, real AL 4.2852); hot-expert set was fitted to AgentX c4 routing so
  non-AgentX traffic may see smaller load-balance gains for the HBM cost. Pass
  ``include_r4_replicas=False`` to disable.
- ``SIM_ACCEPTANCE_ENV`` (benchmark-only): simulated acceptance (AL 3.51) for AgentX curve runs.
  Omitted in ``PRODUCTION_CONFIG`` (``simulate_acceptance=False``) for real serving and accuracy gates.
"""

from __future__ import annotations

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (
    C4_KIT_SERVER_ARGS,
    EXPECT_NONE_ENV,
    KIT_ENV,
    KIT_SERVER_ARGS,
    R11X_ENV,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_dspark_c4 import (
    LAYOUT2_ENV,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
    V2_LOGIC_ENV,
    WIDE_ENV,
)

# 1. Mandatory strict BF16 draft-head policy (applied last on every concurrency).
BF16_DRAFT_HEAD_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "0",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "0",
}

# Base R11X env without the benchmark-only SIM_ACCEPT_ON_DEVICE switch.
_R11X_PRODUCTION_ENV: dict[str, str] = {
    k: v for k, v in R11X_ENV.items() if k != "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE"
}

# 2. Layout-2 verify & whole-draft megakernels + verified bitwise kernels + FP8-word Engram.
V15_VERIFY_DRAFT_MK_ENV: dict[str, str] = {
    **_R11X_PRODUCTION_ENV,
    # The buckets of 6 and 8 requests (36 / 48 verify rows) too.
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS": "48",
    # L2 verify megakernel: L0+L1 fusion, L14 fused Engram exit, T-row operands, topk fill.
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_L01": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT": "0",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED": "1",
    "SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL": "36",
    # V-619 + V-631 verified segment megakernel knobs.
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS": (
        "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,"
        "mk_dedup_vec=1,mk_combine1=1,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,"
        "mk_stage_par=1,mk_slab_split=1,mk_att_entry_order=1,mk_ar1_topo=1,"
        "mk_c1_bf16=1,mk_trow_out=1,mk_drop_shw13t=1,mk_hide_cmeta=1,mk_hoist_cs=1,"
        "mk_att_vreg_opt=1,mk_att_flat_u32=1,mk_att_stack_96r=1"
    ),
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS": (
        "3:mk_layer_loop=0,mk_rec_bufs=6,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,"
        "mk_shared_after_dedup=1,mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,"
        "mk_no_bounds=1,mk_stage_par=1,mk_slab_split=1,mk_att_entry_order=1,"
        "mk_ar1_topo=1,mk_c1_bf16=1,mk_trow_out=1,mk_drop_shw13t=1,mk_hide_cmeta=1,"
        "mk_hoist_cs=1,mk_att_vreg_opt=1,mk_att_flat_u32=1,mk_att_stack_96r=1;"
        "4:mk_layer_loop=0,mk_rec_bufs=12,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,"
        "mk_shared_after_dedup=1,mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,"
        "mk_no_bounds=1,mk_stage_par=1,mk_slab_split=1,mk_att_entry_order=1,"
        "mk_ar1_topo=1,mk_c1_bf16=1,mk_trow_out=1,mk_drop_shw13t=1,mk_hide_cmeta=1,"
        "mk_hoist_cs=1,mk_att_vreg_opt=1,mk_att_flat_u32=1,mk_att_stack_96r=1"
    ),
    # Single-call whole-draft megakernel (auto-selects BF16 LM head via MARKOV_FP8_HEAD=0).
    "SGLANG_TPU_DSV41_L2_DRAFT_MK": "1",
    # Generalized production greedy top-1 verify head (enabled in CONFIG & PRODUCTION_CONFIG;
    # never bypasses full-vocab FP8 logits on temp > 0 / logprobs / penalties / grammar / bias;
    # HEAD_TOP1_PALLAS is unset here, and MEGA_V4_BITWISE_BUNDLE below turns it on).
    "SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS": "1",
    # The top-1 verify for eligible greedy batches in real serving too (above).
    "SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION": "1",
    # Verified bitwise verify/seam/indexer/Engram kernel bundle (zero dead regressions,
    # does NOT enable HOST_CEILING_CUT or INGEST_STRIDE).
    "SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1": "1",
    "SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC": "1",
    "SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA": "1",
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST": "1",
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": "12",
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL": "1",
    "SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH": "1",
    "SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8": "1",
    "SGLANG_TPU_SCTOPK_SINGLE_CORE": "1",
    # Layout-2 replicated embeddings, decoder tail cap, CSA2/SWA/indexer serving cuts.
    "SGLANG_TPU_DSV41_EMBED_REPLICATED": "1",
    "SGLANG_TPU_DSV41_DECODER_TAIL_CAP": "1",
    "SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS": "1",
    "SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER": "1",
    "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES": "1",
    "SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS": "384",
    "SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER": "1",
    "SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE": "1",
    "SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM": "1",
    "SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND": "1",
    "SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN": "early",
    # FP8-word HBM Engram (replaces MXFP4 checkpoint sidecar; validated on GSM8K-1319 R-281/R-282).
    "SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": "",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
    "SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS": "1",
}

# 3. Verified bitwise host fast paths (steady decode + extend prep; INGEST_STRIDE stays default 1).
V15_HOST_FAST_ENV: dict[str, str] = {
    "SGLANG_OPT_STREAM_BEFORE_RETIRE": "1",
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS": "1,2,4",
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED": "1",
    "SGLANG_TPU_DSV41_LEAN_VERIFY": "1",
    "SGLANG_TPU_DSV41_LEAN_DRAFT": "1",
    "SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE": "1",
    "SGLANG_TPU_DSV41_HOST_CEILING_CUT": "1",
    "SGLANG_TPU_DSV41_HOST3_FAST": "1",
    "SGLANG_TPU_DSV41_EXTEND_HOST_FAST": "1",
}

# 4. Sequence-parallel encoder prefill stack (Wave 3 + Wave 4 + Wave 4b; p2048 21.80 ms).
V15_SP_PREFILL_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_L2_SP_PREFILL": "1",
    "SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER": "1",
    "SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG": "1",
    "SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ": "1",
    "SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD": "1",
    "SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER": "1",
}

# 5. Opt-in R4 expert replicas (exact weight copies, +1.84 GB HBM/device; hot set fitted to
# AgentX c4 routing). Mathematically general; disable on HBM-constrained non-AgentX deployments.
AGENTX_R4_REPLICAS_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_L2_MK_REPLICAS": "dsv41_flash_ep4_c4_replicas_r4.json",
}

# 6. Benchmark-only simulated acceptance (AL 3.51). Never included in real serving / accuracy gates.
SIM_ACCEPTANCE_ENV: dict[str, str] = {
    "SGLANG_SIMULATE_ACC_LEN": "3.51",
    "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
    "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE": "1",
}

# 7. Raiden host KV tier for c16 (20M host tokens, strided polling with Audit Fix 3).
HICACHE_C16_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_HICACHE": "1",
    "SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS": "20000000",
    "SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE": "8",
}

HICACHE_OFF_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_HICACHE": "0",
}

# Switches these recipes keep off, cleared against an inherited value (c16 sets
# DROP_GENERIC_ROPE in its own ENV, applied after this).
CLEARED_SWITCHES_ENV: dict[str, None] = {
    "SGLANG_TPU_DSV41_OPROJ_TILE_384_UNLOCK": None,
    "SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD": None,
    "SGLANG_TPU_DSV41_DROP_GENERIC_ROPE": None,
}

# Quantization override matching FP8-word HBM Engram (no MXFP4 sidecar) + FP4 routed experts.
FP8_ENGRAM_FP4_MOE_SERVER_ARGS: dict = {
    "json_model_override_args": (
        '{"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", '
        '"weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}}'
    ),
    "prefill_max_requests": 4,
    "tpu_compile_tokens": [2048],
}


def build_v3(
    base: dict,
    env: dict[str, str],
    server_args: dict,
    *,
    c4: bool = False,
    include_r4_replicas: bool = True,
    simulate_acceptance: bool = True,
) -> dict:
    """Assemble a clean v3 launcher config with strict BF16 draft-head enforcement."""
    config = deepcopy(base)
    config["server_args"].update(KIT_SERVER_ARGS)
    config["server_args"].update(FP8_ENGRAM_FP4_MOE_SERVER_ARGS)
    config["runtime_env"].update(KIT_ENV)
    config["runtime_env"].update(LAYOUT2_ENV)
    config["runtime_env"].update(WIDE_ENV)
    config["runtime_env"].update(V2_LOGIC_ENV)
    config["runtime_env"].update(V15_VERIFY_DRAFT_MK_ENV)
    config["runtime_env"].update(V15_HOST_FAST_ENV)
    config["runtime_env"].update(V15_SP_PREFILL_ENV)
    if include_r4_replicas:
        config["runtime_env"].update(AGENTX_R4_REPLICAS_ENV)
    if simulate_acceptance:
        config["runtime_env"].update(SIM_ACCEPTANCE_ENV)
    else:
        # None unsets the key in the launched server's environment, so a value
        # inherited from the parent shell cannot turn simulation back on. The
        # on-device switch is only removed from the recipe: it does nothing
        # without SGLANG_SIMULATE_ACC_LEN, and a harness that re-binds the
        # simulation keys for a benchmark point keeps its own value.
        for key in SIM_ACCEPTANCE_ENV:
            if key == "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE":
                config["runtime_env"].pop(key, None)
            else:
                config["runtime_env"][key] = None
    config["runtime_env"].update(CLEARED_SWITCHES_ENV)
    config["runtime_env"].update(env)
    # Strict BF16 draft head is mandatory on every concurrency and cannot be overridden.
    config["runtime_env"].update(BF16_DRAFT_HEAD_ENV)
    config["server_args"].update(server_args)
    if c4:
        config["server_args"].update(C4_KIT_SERVER_ARGS)
    return config


__all__ = [
    "AGENTX_R4_REPLICAS_ENV",
    "BF16_DRAFT_HEAD_ENV",
    "CLEARED_SWITCHES_ENV",
    "EXPECT_NONE_ENV",
    "FP8_ENGRAM_FP4_MOE_SERVER_ARGS",
    "HICACHE_C16_ENV",
    "HICACHE_OFF_ENV",
    "SIM_ACCEPTANCE_ENV",
    "V15_HOST_FAST_ENV",
    "V15_SP_PREFILL_ENV",
    "V15_VERIFY_DRAFT_MK_ENV",
    "build_v3",
]
