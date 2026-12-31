# SPDX-License-Identifier: Apache-2.0
"""Trace the routed-experts capture writes on every rank.

Why: core gives only the io rank a device cache, so TPU ranks compile different
     programs and warmup hangs at TP>1 with --enable-return-routed-experts.
How: every rank gets a device cache; ranks without a host cache skip the
     readback unless pipelined. DP readback uses the compiled gather stride
     and the unbucketed batch's live row count.
Upstream PR or issue: not filed.
Remove when: core lets the platform choose where the device cache lives.
"""

from __future__ import annotations


def device_cache_on_every_rank(*args, **kwargs):
    return args, {**kwargs, "allocate_device_cache": True}


def skip_readback_without_host_cache(
    original,
    capturer,
    forward_batch,
    can_run_graph=False,
    cuda_graph_batch=None,
    no_copy_to_cpu=False,
    **kwargs,
):
    if not capturer.has_host_cache and not capturer.is_pipelined:
        return None
    counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    if not can_run_graph and counts and len(counts) > 1:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        # EagerRunner buckets a copy. The gathered rows use the compiled stride,
        # while the original batch still owns the live row counts and KV slots.
        padded = get_dp_global_num_tokens()
        if padded and len(padded) == len(counts) and min(padded) == max(padded):
            # Reuse core's fixed-stride slice without changing the batch itself.
            can_run_graph, cuda_graph_batch = True, padded[0]
    return original(
        capturer,
        forward_batch=forward_batch,
        can_run_graph=can_run_graph,
        cuda_graph_batch=cuda_graph_batch,
        no_copy_to_cpu=no_copy_to_cpu,
        **kwargs,
    )
