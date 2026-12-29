# SPDX-License-Identifier: Apache-2.0
"""One-shot DP-MoE combine under attention DP (opt-in).

dp_reduce_scatter_tensor
  Why: the DP-attention MoE combine is a TP-wide bf16 reduce-scatter of
       [world * rows, H]. XLA's ring rounds every hop (49% of outputs differ
       from the correctly rounded sum at 8 ranks) and is latency bound at
       decode sizes: 45.5 us at 12 rows per rank on tpu7x 2x2x1, vs 18.6 us
       for a one-shot all-to-all + f32 sum.
  How: AROUND sglang.srt.layers.dp_attention.dp_reduce_scatter_tensor; calls
       of at most SGLANG_TPU_DP_ONESHOT_REDUCE_SCATTER_MAX_ROWS rows per rank
       at attention TP 1 over a world-wide TP group go to
       sglang_tpu.dp_oneshot_reduce_scatter; everything else calls the original.
  Upstream PR or issue: sgl-project/sglang-torchtpu#1444 (platform collective
       provider).
  Remove when: GroupCoordinator takes a platform reduce-scatter provider, per
       #1444.

_dp_gather_via_all_gather
  Why: the matching DP-MoE dispatch is an XLA all-gather of [rows, H] per rank,
       also latency bound at decode sizes.
  How: AROUND sglang.srt.layers.dp_attention._dp_gather_via_all_gather; under
       the same conditions, at most SGLANG_TPU_DP_ONESHOT_ALL_GATHER_MAX_ROWS
       rows per rank go through sglang_tpu.oneshot_collectives.oneshot_all_gather.
  Upstream PR or issue / Remove when: as above, with an all-gather provider.
"""

from sglang_tpu.dp_oneshot_reduce_scatter import (
    dp_gather_via_all_gather_around as dp_gather_via_all_gather,
)
from sglang_tpu.dp_oneshot_reduce_scatter import (
    dp_reduce_scatter_tensor_around as dp_reduce_scatter_tensor,
)

__all__ = ["dp_gather_via_all_gather", "dp_reduce_scatter_tensor"]
