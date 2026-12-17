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
"""

from copy import deepcopy

DRAFT_DEFAULT_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "0",
    "SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER": "0",
    "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS": "1",
    "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16": "0",
}
LAYOUT2_DRAFT_DEFAULT_ENV: dict[str, str] = {
    **DRAFT_DEFAULT_ENV,
    "SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE": "1",
}
DP8_DRAFT_DEFAULT_ENV: dict[str, str] = {
    **DRAFT_DEFAULT_ENV,
    "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ": "0",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "0",
    "SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP": "1",
}


def with_default_draft(base: dict, env: dict[str, str]) -> dict:
    """A copy of the served ``base`` CONFIG with the draft keys ``env`` set."""
    config = deepcopy(base)
    config["runtime_env"].update(env)
    return config
