# SPDX-License-Identifier: Apache-2.0
"""Worker-side helpers of a mixed prefill + verify DP step.

A MIXED step (``sglang.srt.speculative.mixed_verify``) runs on every DP rank as
its verify half (a decode at the plan's verify bucket) then its prompt half (an
extend at the step's MLP-synced token counts). A rank without a part runs that
half idle, so it still enters the half's collectives.
"""

# The fields the DP MLP sync writes on a batch (scheduler_components/dp_attn.py),
# carried onto an idle stand-in so its forward joins the same step.
_MLP_SYNC_FIELDS = (
    "global_num_tokens",
    "global_num_tokens_for_logprob",
    "draft_global_num_tokens",
    "draft_global_num_tokens_for_logprob",
    "is_extend_in_batch",
    "is_tpu_mm_extend_in_batch",
    "is_tpu_sampled_in_batch",
    "tbo_split_seq_index",
    "global_forward_mode",
    "can_run_decode_cuda_graph",
    "can_run_dp_draft_cuda_graph",
    "can_run_dp_prefill_cuda_graph",
    "dp_prefill_cuda_graph_max_prefix_len",
    "dp_cooperation_info",
    # DSV4.1 decoder replay's MLP-sync column (decoder_replay_sync.batch_decoder_rows):
    # it picks the extend's decoder-row bucket, which every rank must agree on.
    "global_decoder_rows",
)


def idle_like(batch, **overrides):
    """An IDLE ScheduleBatch on ``batch``'s pools, with its DP sync fields, for a
    rank that has no part of one half of a mixed step but must enter that half's
    collectives. ``overrides`` replace sync fields (e.g. the verify half's
    ``global_num_tokens``)."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    idle = ScheduleBatch.init_new(
        [],
        batch.req_to_token_pool,
        batch.token_to_kv_pool_allocator,
        batch.tree_cache,
        batch.model_config,
        batch.enable_overlap,
        batch.spec_algorithm,
    )
    idle.prepare_for_idle()
    for name in _MLP_SYNC_FIELDS:
        if hasattr(batch, name):
            setattr(idle, name, getattr(batch, name))
    for name, value in overrides.items():
        setattr(idle, name, value)
    return idle


def verify_sync_fields(plan) -> dict:
    """The DP sync fields of a mixed step's verify half: every rank's verify
    request count, so the decode bucket (_decode_bucket) is the plan's verify
    bucket on every rank."""
    counts = list(plan.global_verify_bs)
    return dict(
        global_num_tokens=counts,
        global_num_tokens_for_logprob=counts,
        is_extend_in_batch=False,
    )
