# SPDX-License-Identifier: Apache-2.0
"""Column-parallel MTP embedding/hidden fusion projection (``eh_proj``).

In DeepSeek-family NextN / MTP draft models (DeepSeek-V3/R1, GLM-5, GLM-5.3-Flash),
``eh_proj`` fuses the normed draft token embedding ``e`` and normed previous
hidden state ``h`` via a ``2 * H -> H`` linear projection before the MTP decoder
layer. Checkpoints keep ``eh_proj`` in unquantized bf16, and core builds it as a
replicated ``nn.Linear`` unless ``quant_config`` is ``quark``.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

from sglang.srt.distributed import tensor_model_parallel_all_gather
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.runtime_context import get_forward, get_parallel

# Decode-sized column shards ([T, H / tp], e.g. bf16 [bs, 512] at TP8) take the
# one-shot Pallas all-gather; larger ones keep XLA's bandwidth-oriented gather.
_ONESHOT_MAX_SHARD_BYTES = 64 * 1024

logger = logging.getLogger(__name__)


class ColumnParallelMtpFusionProj(ColumnParallelLinear):
    """Column-sharded unquantized MTP fusion projection returning a single tensor.

    ``DeepseekModelNextN.forward`` unpacks ``(output, _)`` only when
    ``isinstance(self.eh_proj, ReplicatedLinear)`` and expects a single tensor
    otherwise (matching ``nn.Linear``). Under DP attention, ranks outside the
    attention-TP group hold distinct token batches, so the column shard and
    all-gather stay within ``attn_tp_group``.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        params_dtype: torch.dtype,
        prefix: str,
        use_attn_tp_group: bool,
    ) -> None:
        self.prefix = prefix
        self._use_attn_tp_group = use_attn_tp_group
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=not use_attn_tp_group,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=prefix,
            # Under attention TP, forward gathers on attn_tp_group itself.
            parallel_group="attn_tp" if use_attn_tp_group else None,
        )
        # TP world size once bind_oneshot_gather moved the output gather onto the
        # one-shot Pallas all-gather; 0 keeps ColumnParallelLinear's gather.
        self._oneshot_world = 0

    def bind_oneshot_gather(self) -> bool:
        """Gather decode-sized outputs with the one-shot Pallas all-gather.

        Call eagerly after the weights load, outside any trace: the TP rank
        becomes a buffer (an input of every compiled draft graph, so one
        executable serves every rank) and the Pallas op is built before tracing.
        The kernel's mesh is every device, so TP must span the world in order.
        """
        if self._oneshot_world:
            return True
        if self._use_attn_tp_group or not self.gather_output:
            return False
        import torch.distributed as dist

        parallel = get_parallel()
        world_size = int(parallel.tp_size)
        if (
            world_size <= 1
            or not dist.is_initialized()
            or world_size != dist.get_world_size()
            or int(parallel.tp_rank) != dist.get_rank()
            or self.weight.device.type != "tpu"
        ):
            return False
        from sglang_tpu.oneshot_collectives import get_oneshot_all_gather_op

        get_oneshot_all_gather_op(world_size)  # build before tracing
        self.register_buffer(
            "_oneshot_rank",
            torch.tensor(
                [int(parallel.tp_rank)], dtype=torch.int32, device=self.weight.device
            ),
            persistent=False,
        )
        self.gather_output = False
        self._oneshot_world = world_size
        return True

    def _gather_columns(self, shard: torch.Tensor) -> torch.Tensor:
        """[T, N / tp] column shard -> [T, N], rank r's columns at [r * N / tp, ...)."""
        if (
            shard.dim() != 2
            or shard.shape[0] == 0
            or shard.numel() * shard.element_size() > _ONESHOT_MAX_SHARD_BYTES
        ):
            # What ColumnParallelLinear's gather_output=True path runs.
            return tensor_model_parallel_all_gather(shard)
        from sglang_tpu.oneshot_collectives import oneshot_all_gather

        world_size = self._oneshot_world
        tokens, cols = shard.shape
        full = oneshot_all_gather(
            shard.contiguous(), rank_input=self._oneshot_rank, world_size=world_size
        )
        return (
            full.view(world_size, tokens, cols)
            .transpose(0, 1)
            .reshape(tokens, world_size * cols)
        )

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        output, _ = super().forward(input_)
        if self._use_attn_tp_group:
            output = get_parallel().attn_tp_group.all_gather(output, dim=-1)
        elif self._oneshot_world and not get_forward().sp_active:
            # Under sequence parallelism ColumnParallelLinear returns early
            # without its output gather either way.
            output = self._gather_columns(output)
        return output


def bind_oneshot_eh_proj_gather(draft_model: Any) -> bool:
    """Move a NextN draft's sharded ``eh_proj`` output gather to the one-shot kernel."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_MTP_ONESHOT_GATHER.get():
        return False
    eh_proj = getattr(getattr(draft_model, "model", None), "eh_proj", None)
    if not isinstance(eh_proj, ColumnParallelMtpFusionProj):
        return False
    bound = eh_proj.bind_oneshot_gather()
    if get_parallel().tp_rank == 0:
        logger.info(
            "MTP eh_proj output gather: %s",
            "one-shot Pallas" if bound else "XLA all-gather",
        )
    return bound


def shard_nextn_eh_proj(
    result: None,
    model: Any,
    config: Any = None,
    quant_config: Any = None,
    prefix: str = "",
    *args: Any,
    **kwargs: Any,
) -> None:
    """Replace a NextN draft model's replicated ``nn.Linear`` ``eh_proj``
    with ``ColumnParallelMtpFusionProj`` when token-sharing TP divides it."""
    del config, quant_config, args, kwargs
    eh_proj = getattr(model, "eh_proj", None)
    if type(eh_proj) is not nn.Linear or eh_proj.bias is not None:
        return result

    parallel = get_parallel()
    sub_tp = is_dp_attention_enabled() or getattr(parallel, "attn_cp_size", 1) > 1
    tp_size = parallel.attn_tp_size if sub_tp else parallel.tp_size
    if tp_size <= 1 or eh_proj.out_features % tp_size != 0:
        return result

    with torch.device(eh_proj.weight.device):
        model.eh_proj = ColumnParallelMtpFusionProj(
            eh_proj.in_features,
            eh_proj.out_features,
            params_dtype=eh_proj.weight.dtype,
            prefix=add_prefix("eh_proj", prefix),
            use_attn_tp_group=sub_tp,
        )
    return result
