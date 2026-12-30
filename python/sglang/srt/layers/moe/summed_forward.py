"""A platform kernel that runs a whole MoE block and sums its output itself.

A MoE block (router top-k, routed experts, shared experts) leaves its output
for the decoder layer's FFN boundary to sum over the block's TP/EP group. A
platform may serve some batches with one kernel that also completes that sum,
for example with an in-kernel all-reduce. The block then returns an output
that is already summed, and its decoder layer must pass that to the boundary
as ``summed_by_compute``, or the boundary sums it a second time.

A platform plugin registers one ``SummedMoEForward`` from ``init_backend()``,
before the model is built. A block without one runs its own forward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import msgspec

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.moe.topk import TopKOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class SummedMoEForward(msgspec.Struct, frozen=True, kw_only=True):
    """The two halves of a platform's summed-output MoE block forward.

    ``applies(block, hidden_states, forward_batch)`` says whether this batch
    runs the kernel. The block asks before dispatching and its decoder layer
    asks before the FFN runs, to set ``summed_by_compute``, so the answer may
    depend only on the arguments and on state fixed after weight loading. It
    must be False for a block whose ``allow_summed_by_compute`` is False: that
    block's decoder layer does not tell its boundary the sum is done.

    ``forward(block, hidden_states, topk_output)`` returns the block's output,
    routed and shared experts included, summed over the block's TP/EP group.
    The block computes ``topk_output`` with its own router.
    """

    applies: Callable[[torch.nn.Module, torch.Tensor, Optional[ForwardBatch]], bool]
    forward: Callable[[torch.nn.Module, torch.Tensor, TopKOutput], torch.Tensor]


_summed_moe_forward: Optional[SummedMoEForward] = None


def register_summed_moe_forward(summed_forward: SummedMoEForward) -> None:
    """Install the platform's summed-output MoE forward; once per process."""
    global _summed_moe_forward
    if _summed_moe_forward is not None and _summed_moe_forward is not summed_forward:
        raise ValueError("A summed MoE forward is already registered")
    _summed_moe_forward = summed_forward


def get_summed_moe_forward() -> Optional[SummedMoEForward]:
    """The registered summed-output MoE forward, or None."""
    return _summed_moe_forward
