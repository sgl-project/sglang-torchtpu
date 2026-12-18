"""The served DSV4.1 AgentX points with the DSpark draft on its default precision paths.

Each ``deepseek_v41_flash_draft_default_c<N>`` recipe is that point's served recipe
plus the draft keys below; the target keeps every setting. The draft then runs
the checkpoint's draft at the image's default handling:
- the Markov head and the draft's base logits score the LM head's BF16 vocab
  slice (no FP8 head, BF16 slice kept);
- c4-c16 (layout 2): the draft's routed MoE stays on gmm_v2 instead of the target's
  local expert loop;
- c32-c352 (DP8): the draft's wo_a stays the BF16 einsum, its routed MoE takes
  gmm_v2 instead of fused EP, and its shared experts are TP-sharded although the
  target's stay replicated for fused EP.

A ``None`` value clears the key in the launched server's environment (the
launcher drops it, so neither the base recipe nor an inherited value applies):
the prohibited SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE, a draft expert format override,
and SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS, so the mHC seams (the draft's rows
included) take the image's default kernel dispatch (96 rows). Layout 2 also clears
the replicated shared experts and sets the draft fusion switches off.
"""

from copy import deepcopy

DRAFT_DEFAULT_ENV: dict[str, str | None] = {
    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE": None,
    "SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT": None,
    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": None,
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "0",
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER": "0",
    "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "0",
}
LAYOUT2_DRAFT_DEFAULT_ENV: dict[str, str | None] = {
    **DRAFT_DEFAULT_ENV,
    "SGLANG_SHARED_EXPERT_TP1": None,
    # DP8-only settings the TP8 layout refuses (cleared against an inherited value).
    "SGLANG_TPU_DSV41_FUSED_EP": None,
    "SGLANG_TPU_DSV41_EXPERT_FORMAT": None,
    "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS": None,
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "0",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "0",
    "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE": "1",
    # The whole-draft megakernel reads the draft's local expert tables, which the
    # default MoE path does not build (refused at startup).
    "SGLANG_TPU_DSV41_L2_DRAFT_MK": "0",
}
DP8_DRAFT_DEFAULT_ENV: dict[str, str | None] = {
    **DRAFT_DEFAULT_ENV,
    # The layout-2 local expert loop, which fused EP refuses.
    "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE": None,
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "0",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "0",
    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP": "1",
}


def with_default_draft(base: dict, env: dict[str, str | None]) -> dict:
    """A copy of the served ``base`` CONFIG with the draft keys ``env`` set."""
    config = deepcopy(base)
    config["runtime_env"].update(env)
    return config


# DP8 with the draft's routed MoE on the precision-matched fused EP
# (SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED): fused routing, dispatch and combine with
# the default path's K512 weights, per-512-column FP8 activations and BF16
# accumulation, BF16 transport, and the shared experts in the op with the default
# TP placement's per-K-shard quantization (so no TP-sharded copy is built).
DP8_DRAFT_MATCHED_ENV: dict[str, str | None] = {
    **DP8_DRAFT_DEFAULT_ENV,
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED": "1",
    # The k tiles always come from gmm_v2's own tiling; no inherited check value.
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K": None,
    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP": None,
}

# The six DP8 submission points (draft_matched_c64 ... c352) on top of
# DP8_DRAFT_MATCHED_ENV: the target's top-1 verify for eligible greedy batches in
# real serving as well (non-greedy or ineligible batches keep the full logits;
# attention-DP ranks vote so every rank takes the same head form), and the
# switches these points keep off cleared against an inherited value.
DP8_SUBMISSION_ENV: dict[str, str | None] = {
    "SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION": "1",
    "SGLANG_TPU_DSV41_OPROJ_TILE_384_UNLOCK": None,
    "SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD": None,
    "SGLANG_TPU_DSV41_DROP_GENERIC_ROPE": None,
}
