# SPDX-License-Identifier: Apache-2.0
"""Fused EP TARGET_VERIFY: route only the live verify rows (idle DP ranks none).

Why: set_live_verify_rows (models/deepseek_v41/fused_ep_op.py) runs in
     _build_verify_batch, before ModelRunner.forward derives the LOCAL
     num_token_non_padded from the global count. Its guard then saw no local
     count and returned, and the derived count was every bucket row, so fused EP
     routed the padding rows and every row of an idle rank (c4: an idle rank's
     dummy verify rows set the busiest rank's visited experts).
How: pass-through unless SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS is set; then
     set_live_verify_rows keeps the live count on the batch and, AROUND
     ForwardBatch.set_local_num_token_non_padded, apply_live_verify_rows sets the
     local count from it with core's own host-int derivation (same per-DP width
     and attn-TP shard bounds; no eager sub/clamp on such a batch); every other
     batch runs core's derivation. The global count is
     unchanged. Live rows are bitwise unchanged; masked rows only drop out of
     routing.
Upstream PR or issue: none.
Remove when: the verify batch carries its live row count through ForwardBatch.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType


def lower_local_count(original, forward_batch, *args, sharded: bool, **kwargs):
    """AROUND ForwardBatch.set_local_num_token_non_padded."""
    from sglang_tpu.models.deepseek_v41.fused_ep_op import apply_live_verify_rows

    if apply_live_verify_rows(forward_batch, sharded=sharded):
        return None
    return original(forward_batch, *args, sharded=sharded, **kwargs)


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch"
            ".set_local_num_token_non_padded",
            lower_local_count,
            HookType.AROUND,
        ),
    ]
