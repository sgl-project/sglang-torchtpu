# SPDX-License-Identifier: Apache-2.0
"""Trace the routed-experts capture writes on every rank.

Why: core gives only the io rank a device cache, so TPU ranks compile different
     programs and warmup hangs at TP>1 with --enable-return-routed-experts.
     EagerRunner also buckets a copy of the batch, so the original batch
     understates the stride between attention-DP ranks in the capture buffer.
How: every rank gets a device cache; ranks without a host cache skip the
     readback unless pipelined. Use the decoder's padded DP stride for readback.
Upstream PR or issue: not filed.
Remove when: core lets the platform choose device cache placement and the capture stride.
"""

from __future__ import annotations


def device_cache_on_every_rank(*args, **kwargs):
    return args, {**kwargs, "allocate_device_cache": True}


def read_routed_experts_on_forward_end(
    original,
    capturer,
    forward_batch,
    can_run_graph=False,
    cuda_graph_batch=None,
    no_copy_to_cpu=False,
):
    if not capturer.has_host_cache and not capturer.is_pipelined:
        return None
    if (
        not can_run_graph
        and forward_batch is not None
        and forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
        and forward_batch.global_num_tokens_cpu is not None
        and len(forward_batch.global_num_tokens_cpu) > 1
    ):
        from sglang.srt.layers.dp_attention import get_local_dp_buffer_len

        # The fixed-stride branch of get_dp_local_slice_cpu uses the bucket
        # only for the start offset. Keep the original length for out_cache_loc.
        dp_stride = get_local_dp_buffer_len()
        max_rank_tokens = max(forward_batch.global_num_tokens_cpu)
        if dp_stride < max_rank_tokens:
            raise RuntimeError(
                f"Attention-DP capture stride {dp_stride} is smaller than "
                f"max per-rank token count {max_rank_tokens}."
            )
        can_run_graph = True
        cuda_graph_batch = dp_stride
    return original(
        capturer,
        forward_batch=forward_batch,
        can_run_graph=can_run_graph,
        cuda_graph_batch=cuda_graph_batch,
        no_copy_to_cpu=no_copy_to_cpu,
    )
