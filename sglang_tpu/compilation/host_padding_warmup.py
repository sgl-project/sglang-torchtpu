"""Warm the scheduler relay using scratch buffers and the serving entry point."""

import torch

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang_tpu.host_padding_relay import (
    HostPaddingFutureMap,
    _overlay_direct_handoff_tokens,
)


@torch.no_grad()
def warmup_sequence_lengths(device, batch_buckets):
    # RPA converts uploaded scheduler lengths to its int32 kernel metadata.
    for rows in batch_buckets:
        torch.zeros(rows, dtype=torch.int64).to(device).to(torch.int32).cpu()


@torch.no_grad()
def warmup_host_relay(runner, bucketer, max_live, *, extend_cap):
    relay = HostPaddingFutureMap(
        runner.device,
        runner.spec_algorithm,
        runner.req_to_token_pool,
        needs_cpu_seq_lens=False,
    )
    # Prefill sampling can return any live count, without decode bucket padding.
    widths = set(bucketer.buckets) | {extend_cap}
    widths.update(range(1, min(extend_cap, max_live) + 1))
    orig_direct_handoff = relay._direct_handoff_enabled
    relay._direct_handoff_enabled = False
    try:
        for rows in sorted(widths):
            live = min(rows, max_live)
            indices = torch.arange(1, live + 1, dtype=torch.int64)
            for dtype in (torch.int64, torch.int32):
                values = torch.arange(rows, dtype=dtype).to(runner.device)
                relay.stash(indices, RelayPayload(bonus_tokens=values))
                relay.gather(indices).cpu()
    finally:
        relay._direct_handoff_enabled = orig_direct_handoff
    for rows in sorted(bucketer.buckets):
        pos = torch.zeros(rows, dtype=torch.int64).to(runner.device)
        overlay = torch.full((rows,), -1, dtype=torch.int64).to(runner.device)
        for dtype in (torch.int64, torch.int32):
            prev_vals = torch.zeros(rows, dtype=dtype).to(runner.device)
            warmup_compiled_op(
                _overlay_direct_handoff_tokens, prev_vals, pos, overlay
            )
