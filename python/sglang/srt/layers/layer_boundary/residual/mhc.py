# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Hyper-connection residual streams."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

from sglang.kernels.ops.layernorm.mhc import hc_contract, hc_expand
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.facts import ReadFacts, UpdateFacts
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import LayerResidualOps
from sglang.srt.layers.moe.utils import (
    can_merge_post_experts_all_reduce,
    post_experts_output_is_complete,
)
from sglang.srt.runtime_context import get_parallel


def _sum_group_matches_tp(group: SumGroup) -> bool:
    """Whether completing ``group`` is a single full-TP all-reduce."""
    parallel = get_parallel()
    if group is SumGroup.TP:
        return parallel.tp_size > 1
    if group is SumGroup.ATTN_TP:
        return parallel.attn_tp_size > 1 and parallel.attn_tp_group is parallel.tp_group
    if group is SumGroup.MOE_OUTPUT:
        reduce_ep = parallel.moe_ep_size > 1 and not post_experts_output_is_complete(
            is_tp_path=False
        )
        reduce_tp = parallel.moe_tp_size > 1 and not post_experts_output_is_complete(
            is_tp_path=True
        )
        if reduce_ep and reduce_tp:
            return can_merge_post_experts_all_reduce()
        if reduce_ep:
            return parallel.moe_ep_group is parallel.tp_group
        if reduce_tp:
            return parallel.moe_tp_group is parallel.tp_group
        return False
    return False


@dataclass
class MHCState:
    """A layer's residual as hyper-connection streams: the residual is hc_mult
    streams, a stage's output is written in with hc_post and the next stage's
    input read with hc_pre and the norm. A read produces the h_res / h_post the
    next write-back consumes; they move with the tokens. ``residual_ops()``
    gives the reads and updates the layer's two stages declare. Parameters
    belong to the owning layer; this state only holds scratch shared across
    communication stages."""

    hc_mult: int
    hc_attn_pre: Callable
    hc_ffn_pre: Callable
    hc_post: Callable
    hc_ffn_post_pre: Optional[Callable] = None
    hc_attn_post_pre: Optional[Callable] = None
    # Single-host TP8 decode: the TP8 all-reduce fused with hc_post_pre /
    # hc_post (see sglang_tpu/kernels/mhc_all_reduce.py); each returns None to
    # decline, and the unfused all-reduce + mhc chain runs.
    hc_ar_ffn_post_pre: Optional[Callable] = None
    hc_ar_post: Optional[Callable] = None
    # When True on a non-terminal layer, defer FFN hc_post into the next
    # layer's attention readout (fused via hc_attn_post_pre when wired).
    defer_ffn_post: bool = False
    # The last layer's write-back also contracts the streams into the hidden
    # states the layer stack hands on.
    is_last_layer: bool = False
    h_res: Optional[torch.Tensor] = None
    h_post: Optional[torch.Tensor] = None

    @staticmethod
    def _resolve_out_norm(out_norm):
        if out_norm is None:
            return None, None
        return out_norm.weight.data, out_norm.variance_epsilon

    def read_attn_input(
        self, hidden_states, out_norm: Optional[torch.nn.Module] = None
    ):
        residual = hidden_states
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        hidden_states, self.h_res, self.h_post, norm_fused = self.hc_attn_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def update_and_read_attn_input(
        self,
        hidden_states,
        residual,
        h_res,
        h_post,
        out_norm: Optional[torch.nn.Module] = None,
        hc_post: Optional[Callable] = None,
    ):
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        if self.hc_attn_post_pre is not None and hidden_states.shape[0] != 0:
            # Returns None when it declines -- no fused kernel for this platform
            # or shape, or a shape the fusion is slower at -- and the chain runs.
            fused = self.hc_attn_post_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_res=h_res,
                h_post=h_post,
                out_norm_weight=out_norm_weight,
                out_norm_eps=out_norm_eps,
            )
            if fused is not None:
                hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
                if out_norm is not None and not norm_fused:
                    hidden_states = out_norm(hidden_states)
                return hidden_states, residual

        post = self.hc_post if hc_post is None else hc_post
        residual = post(hidden_states, residual, h_res, h_post)
        return self.read_attn_input(residual, out_norm=out_norm)

    def update_and_read_ffn_input(
        self, hidden_states, residual, out_norm: Optional[torch.nn.Module] = None
    ):
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        if self.hc_ffn_post_pre is not None and hidden_states.shape[0] != 0:
            # Returns None when it declines -- no fused kernel for this platform
            # or shape, or a shape the fusion is slower at -- and the chain runs.
            fused = self.hc_ffn_post_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_res=self.h_res,
                h_post=self.h_post,
                out_norm_weight=out_norm_weight,
                out_norm_eps=out_norm_eps,
            )
            if fused is not None:
                hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
                if out_norm is not None and not norm_fused:
                    hidden_states = out_norm(hidden_states)
                return hidden_states, residual

        hidden_states = self.hc_post(hidden_states, residual, self.h_res, self.h_post)
        residual = hidden_states
        hidden_states, self.h_res, self.h_post, norm_fused = self.hc_ffn_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def apply_post(self, hidden_states, residual):
        return self.hc_post(hidden_states, residual, self.h_res, self.h_post)

    def reduce_update_and_read_ffn_input(
        self, hidden_states, residual, out_norm: Optional[torch.nn.Module] = None
    ):
        if (
            self.hc_ar_ffn_post_pre is None
            or residual is None
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.shape[0] == 0
        ):
            return None
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        fused = self.hc_ar_ffn_post_pre(
            hidden_states=hidden_states,
            residual=residual,
            h_res=self.h_res,
            h_post=self.h_post,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
        )
        if fused is None:
            return None
        hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
        if out_norm is not None and not norm_fused:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def reduce_and_apply_post(self, hidden_states, residual):
        if (
            self.hc_ar_post is None
            or residual is None
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.shape[0] == 0
        ):
            return None
        return self.hc_ar_post(hidden_states, residual, self.h_res, self.h_post)

    def clear_coefficients(self):
        self.h_res = None
        self.h_post = None

    def slice_residual_attn_tp(self, residual):
        parallel = get_parallel()
        rank, size = parallel.attn_tp_rank, parallel.attn_tp_size
        from sglang.srt.layers.dp_attention import attn_tp_rows

        self.h_res = attn_tp_rows(self.h_res, size, rank)
        self.h_post = attn_tp_rows(self.h_post, size, rank)
        return attn_tp_rows(residual, size, rank)

    def gather_residual_attn_tp(self, residual):
        raise NotImplementedError(
            "Unsupported: h_res/h_post allgather not implemented."
        )

    def residual_ops(self) -> LayerResidualOps:
        return LayerResidualOps(
            attn_readout=_AttnReadout(self),
            attn_update=_AttnUpdate(self),
            ffn_readout=_FfnReadout(self),
            ffn_update=_FfnUpdate(self),
        )

    @staticmethod
    def facts(defer_ffn_post: bool = False) -> LayerResidualOps:
        """What residual_ops() declares (see facts_of): the capabilities
        of its reads and updates, so the stages of a layer that is not built
        declare them too."""
        ffn_update = UpdateFacts.of(_FfnUpdate)
        if defer_ffn_post:
            ffn_update = UpdateFacts(
                is_plain_add=ffn_update.is_plain_add,
                applied_at_exit=False,
                outlives_layer=True,
                writes_stream=ffn_update.writes_stream,
                quantized_sum=ffn_update.quantized_sum,
            )
        return LayerResidualOps(
            attn_readout=ReadFacts.of(_AttnReadout),
            attn_update=UpdateFacts.of(_AttnUpdate),
            ffn_readout=ReadFacts.of(_FfnReadout),
            ffn_update=ffn_update,
        )


class _AttnReadout:
    """hc_pre and the input norm, from streams that already hold the previous
    layer's output or fused with the previous layer's deferred FFN hc_post via
    hc_attn_post_pre. A ``post_residual_addition`` is not applied."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state

    def init_residual(self, hidden_states):
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if quant_format:
            raise NotImplementedError(f"an MHC attention input in {quant_format=}")
        return self.state.read_attn_input(residual, out_norm=norm)

    def update_and_read(self, update, hidden_states, residual, norm, **kwargs):
        if not isinstance(update, _FfnUpdate):
            raise NotImplementedError(f"an MHC attention input after {update=}")
        quant_format = kwargs.get("quant_format", "")
        if quant_format:
            raise NotImplementedError(f"an MHC attention input in {quant_format=}")
        prev_state = update.state
        h_res, h_post = prev_state.h_res, prev_state.h_post
        prev_state.clear_coefficients()
        return self.state.update_and_read_attn_input(
            hidden_states,
            residual,
            h_res,
            h_post,
            out_norm=norm,
            hc_post=prev_state.hc_post,
        )


class _AttnUpdate:
    """hc_post with the coefficients the attention's read produced. It is not a
    plain add, so it runs only once the sum it writes in is complete."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = False
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state

    def update(self, hidden_states, residual):
        return self.state.apply_post(hidden_states, residual)

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)


class _FfnReadout:
    """The attention output's hc_post and the FFN input's hc_pre and norm, fused
    in hc_ffn_post_pre when it takes the batch."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state
        if state.hc_ar_ffn_post_pre is not None:
            self.completing_fusions: Tuple[ReadoutFusion, ...] = (
                ReadoutFusion(
                    SumGroup.TP,
                    self._reduce_update_and_read,
                    reads=True,
                    accepts_update=self._accepts_update,
                ),
                ReadoutFusion(
                    SumGroup.ATTN_TP,
                    self._reduce_update_and_read,
                    reads=True,
                    accepts_update=self._accepts_update,
                ),
            )

    def _accepts_update(self, update) -> bool:
        return isinstance(update, _AttnUpdate) and update.state is self.state

    def _reduce_update_and_read(
        self, hidden_states, residual, forward_batch, norm, *, update
    ):
        return self.state.reduce_update_and_read_ffn_input(
            hidden_states, residual, out_norm=norm
        )

    def init_residual(self, hidden_states):
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        raise NotImplementedError("an MHC FFN input read without its attention")

    def update_and_read(self, update, hidden_states, residual, norm, **kwargs):
        if not isinstance(update, _AttnUpdate) or update.state is not self.state:
            raise NotImplementedError(f"an MHC FFN input after {update=}")
        return self.state.update_and_read_ffn_input(
            hidden_states, residual, out_norm=norm
        )


class _FfnUpdate:
    """hc_post with the coefficients the FFN input's read produced. When
    ``defer_ffn_post`` is set on a non-terminal layer, the write-back is
    deferred to the next layer's attention readout; otherwise this layer runs
    it at exit, and the last layer also contracts the streams into the hidden
    states the layer stack hands on."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = True
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state
        if state.defer_ffn_post and not state.is_last_layer:
            self.applied_at_exit = False
            self.outlives_layer = True

    def update(self, hidden_states, residual):
        hidden_states = self.state.apply_post(hidden_states, residual)
        self.state.clear_coefficients()
        if self.state.is_last_layer:
            hidden_states = hc_contract(hidden_states, self.state.hc_mult)
        return hidden_states

    def reduce_and_update(self, hidden_states, residual, group):
        if self.state.hc_ar_post is None or not _sum_group_matches_tp(group):
            return None
        out = self.state.reduce_and_apply_post(hidden_states, residual)
        if out is None:
            return None
        self.state.clear_coefficients()
        if self.state.is_last_layer:
            out = hc_contract(out, self.state.hc_mult)
        return out

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)
