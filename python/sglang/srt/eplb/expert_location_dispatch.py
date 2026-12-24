# Copyright 2023-2025 SGLang Team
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

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import nn

from sglang.kernels.ops.moe.eplb_map_record import eplb_map_and_record
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.runtime_context import get_exec


@dataclass
class ExpertLocationDispatchInfo:
    ep_dispatch_algorithm: Literal["static", "dynamic", "fake", "lp"]
    # (num_logical_experts,)
    partial_logical_to_rank_dispatch_physical_map: Optional[torch.Tensor]
    # (num_logical_experts, X)
    partial_logical_to_all_physical_map: torch.Tensor
    # (num_logical_experts,)
    partial_logical_to_all_physical_map_num_valid: torch.Tensor
    num_physical_experts: int
    # Whether every rank must pick the same physical expert for a token. True
    # without an a2a backend: all EP ranks then run the MoE over the same tokens
    # and sum their partial outputs, so a rank-dependent pick counts a replicated
    # logical expert several times. With one, each rank dispatches only its own
    # tokens and is free to disagree.
    rank_invariant: bool = False
    # This layer's MegaGate int32 (physical map, replica count); None casts per call.
    mega_gate_maps: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    @classmethod
    def init_new(cls, layer_id: int, *, is_draft: bool = False):
        if is_draft:
            return None
        ep_dispatch_algorithm = get_exec().moe.ep_dispatch_algorithm
        if ep_dispatch_algorithm is None:
            return None
        expert_location_metadata = get_global_expert_location_metadata()
        assert expert_location_metadata is not None, (
            "Expert dispatch requires placement metadata"
        )

        expert_location_metadata = get_global_expert_location_metadata()
        assert expert_location_metadata is not None

        return cls(
            ep_dispatch_algorithm=ep_dispatch_algorithm,
            rank_invariant=get_exec().moe.moe_a2a_backend == "none",
            partial_logical_to_rank_dispatch_physical_map=(
                expert_location_metadata.logical_to_rank_dispatch_physical_map[
                    layer_id, :
                ]
                if expert_location_metadata.logical_to_rank_dispatch_physical_map
                is not None
                else None
            ),
            partial_logical_to_all_physical_map=expert_location_metadata.logical_to_all_physical_map[
                layer_id, :
            ],
            partial_logical_to_all_physical_map_num_valid=expert_location_metadata.logical_to_all_physical_map_num_valid[
                layer_id, :
            ],
            num_physical_experts=expert_location_metadata.num_physical_experts,
            mega_gate_maps=(
                tuple(
                    m[layer_id]
                    for m in expert_location_metadata.mega_gate_maps(
                        ep_dispatch_algorithm
                    )
                )
                if envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()
                and ep_dispatch_algorithm in ("static", "dynamic")
                else None
            ),
        )


class FrozenExpertLocationDispatch(nn.Module):
    """One MoE layer's dispatch tables for a placement fixed at boot.

    Buffers, so whole-graph tracers lift them and the memory saver keeps them
    like other module state; ``info()`` rebuilds the dispatch info from them on
    every call because a tracer swaps the buffer entries. The tables are copies
    read from the metadata's host copy, trimmed to the layer's largest replica
    count, int32.
    """

    def __init__(
        self,
        *,
        ep_dispatch_algorithm: str,
        rank_invariant: bool,
        num_physical_experts: int,
        logical_to_all_physical_map: torch.Tensor,
        logical_to_all_physical_map_num_valid: torch.Tensor,
        logical_to_rank_dispatch_physical_map: Optional[torch.Tensor],
    ):
        super().__init__()
        self.ep_dispatch_algorithm = ep_dispatch_algorithm
        self.rank_invariant = rank_invariant
        self.num_physical_experts = num_physical_experts
        self.register_buffer(
            "logical_to_all_physical_map", logical_to_all_physical_map, persistent=False
        )
        self.register_buffer(
            "logical_to_all_physical_map_num_valid",
            logical_to_all_physical_map_num_valid,
            persistent=False,
        )
        self.register_buffer(
            "logical_to_rank_dispatch_physical_map",
            logical_to_rank_dispatch_physical_map,
            persistent=False,
        )

    @classmethod
    def for_layer(cls, layer_id: int) -> Optional["FrozenExpertLocationDispatch"]:
        """The layer's tables, or None when there is no static placement to
        freeze: no dispatch algorithm, no metadata (the loader then places
        experts by identity too), EPLB (it rewrites the global tables at
        runtime; use ``ExpertLocationDispatchInfo.init_new`` per forward),
        ``lp`` (its solver picks over the global table at dispatch time),
        ``fake`` (per-rank random logits, which ranks summing one MoE output
        cannot agree on), an a2a backend (its paths remap with ``init_new``), or
        a layer past the placement (identity, as ``logical_to_all_physical``)."""
        moe = get_exec().moe
        metadata = get_global_expert_location_metadata()
        if (
            moe.ep_dispatch_algorithm in (None, "lp", "fake")
            or moe.enable_eplb
            or moe.moe_a2a_backend != "none"
            or metadata is None
            or layer_id >= metadata.num_layers
        ):
            return None

        device = metadata.logical_to_all_physical_map.device
        candidates = metadata.logical_to_all_physical_map_cpu[layer_id]
        num_valid = (candidates != -1).sum(dim=-1)
        rank_dispatch_map = metadata.logical_to_rank_dispatch_physical_map

        def frozen(table: torch.Tensor) -> torch.Tensor:
            return table.to(device=device, dtype=torch.int32, copy=True)

        return cls(
            ep_dispatch_algorithm=moe.ep_dispatch_algorithm,
            # No a2a (above): every EP rank runs the MoE over the same tokens.
            rank_invariant=True,
            num_physical_experts=metadata.num_physical_experts,
            logical_to_all_physical_map=frozen(candidates[:, : int(num_valid.max())]),
            logical_to_all_physical_map_num_valid=frozen(num_valid),
            logical_to_rank_dispatch_physical_map=(
                frozen(rank_dispatch_map[layer_id].cpu())
                if rank_dispatch_map is not None
                else None
            ),
        )

    def info(self) -> ExpertLocationDispatchInfo:
        return ExpertLocationDispatchInfo(
            ep_dispatch_algorithm=self.ep_dispatch_algorithm,
            partial_logical_to_rank_dispatch_physical_map=(
                self.logical_to_rank_dispatch_physical_map
            ),
            partial_logical_to_all_physical_map=self.logical_to_all_physical_map,
            partial_logical_to_all_physical_map_num_valid=(
                self.logical_to_all_physical_map_num_valid
            ),
            num_physical_experts=self.num_physical_experts,
            rank_invariant=self.rank_invariant,
        )


def router_foldable_placement(
    layer_id: int, *, num_expert_group: Optional[int]
) -> Optional[torch.Tensor]:
    """The layer's physical -> logical expert map (CPU int64 ``[E]``) when its
    router can absorb the static placement, else None.

    Without replicas a placement permutes the experts, and a gate holding its
    per-expert rows in physical order makes top-k return physical ids (equal up
    to the order of exactly tied scores). Grouped top-k needs every group of
    physical slots to hold one whole logical group. No-a2a path only: the a2a
    paths remap with ``ExpertLocationDispatchInfo.init_new`` on their own.
    """
    moe = get_exec().moe
    metadata = get_global_expert_location_metadata()
    if (
        moe.ep_dispatch_algorithm not in ("static", "dynamic")
        or moe.enable_eplb
        or moe.moe_a2a_backend != "none"
        or metadata is None
        or metadata.num_physical_experts != metadata.num_logical_experts
        or layer_id >= metadata.num_layers
    ):
        return None
    physical_to_logical = metadata.physical_to_logical_map_cpu[layer_id].long()
    num_experts = physical_to_logical.numel()
    identity = torch.arange(num_experts, device=physical_to_logical.device)
    if not torch.equal(physical_to_logical.sort().values, identity):
        return None
    if num_expert_group is not None and num_expert_group > 1:
        groups = (physical_to_logical // (num_experts // num_expert_group)).view(
            num_expert_group, -1
        )
        if not bool((groups == groups[:, :1]).all()):
            return None
    return physical_to_logical.clone()


def transform_select_experts_inputs(
    router_logits: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    info: Optional[ExpertLocationDispatchInfo],
):
    if (info is not None) and (info.ep_dispatch_algorithm == "fake"):
        router_logits.uniform_(5, 10)
        if correction_bias is not None:
            correction_bias = torch.zeros_like(correction_bias)
    return router_logits, correction_bias


def topk_ids_logical_to_physical(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
    log2phy_prob: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if info is None:
        return topk_ids

    if info.ep_dispatch_algorithm == "static":
        return _topk_ids_logical_to_physical_static(topk_ids, info)
    if info.ep_dispatch_algorithm in ["dynamic", "fake"]:
        return _topk_ids_logical_to_physical_dynamic(topk_ids, info)
    if info.ep_dispatch_algorithm == "lp":
        if log2phy_prob is None:
            raise RuntimeError(
                "ep_dispatch_algorithm='lp' but log2phy_prob is None at dispatch "
                f"time (topk_ids.shape={tuple(topk_ids.shape)})."
            )
        return _topk_ids_logical_to_physical_probability(topk_ids, info, log2phy_prob)
    raise NotImplementedError(f"Unknown algorithm {info.ep_dispatch_algorithm}")


def topk_ids_logical_to_physical_and_record(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if info is not None and info.ep_dispatch_algorithm != "static":
        return None
    dispatch = (
        info.partial_logical_to_rank_dispatch_physical_map if info is not None else None
    )
    return eplb_map_and_record(topk_ids, dispatch, load_buffer, num_token_non_padded)


def _topk_ids_logical_to_physical_static(
    topk_ids: torch.Tensor, info: Optional[ExpertLocationDispatchInfo]
) -> torch.Tensor:
    physical_topk_ids = info.partial_logical_to_rank_dispatch_physical_map[topk_ids]
    if physical_topk_ids.dtype != topk_ids.dtype:
        physical_topk_ids = physical_topk_ids.to(topk_ids.dtype)
    return physical_topk_ids


def _topk_ids_logical_to_physical_dynamic(
    topk_ids: torch.Tensor, info: Optional[ExpertLocationDispatchInfo]
) -> torch.Tensor:
    """Spread each (token, logical expert) over that logical expert's replicas.

    Under ``rank_invariant`` the replica is picked by token row rather than at
    random: ``torch.randint`` reads the default CUDA generator, so agreement
    across ranks would rest on their philox offsets staying aligned, which
    nothing asserts, and it would make greedy requests non-reproducible. Both
    pick evenly, which is the load split EPLB's placement solver assumes.

    Row indexing leaves replicas unused for a single-row batch, where there is no
    imbalance to fix anyway.
    """
    topk_ids_original_shape = topk_ids.shape
    original_dtype = topk_ids.dtype
    device = topk_ids.device
    topk_ids = topk_ids.flatten()

    num_valid = info.partial_logical_to_all_physical_map_num_valid[topk_ids]
    if info.rank_invariant:
        slots_per_token = (
            topk_ids_original_shape[-1] if len(topk_ids_original_shape) > 1 else 1
        )
        row_index = (
            torch.arange(topk_ids.shape[0], dtype=num_valid.dtype, device=device)
            // slots_per_token
        )
        chosen_dispatch_index = row_index % num_valid
    else:
        chosen_dispatch_index = (
            torch.randint(0, 65536, topk_ids.shape, dtype=torch.int32, device=device)
            % num_valid
        )
    topk_ids = info.partial_logical_to_all_physical_map[topk_ids, chosen_dispatch_index]
    if topk_ids.dtype != original_dtype:
        topk_ids = topk_ids.to(original_dtype)

    topk_ids = topk_ids.view(topk_ids_original_shape)
    return topk_ids


def _topk_ids_logical_to_physical_probability(
    topk_ids: torch.Tensor,
    info: ExpertLocationDispatchInfo,
    log2phy_prob: torch.Tensor,
) -> torch.Tensor:
    """Select physical experts via the JIT-compiled CUDA dispatch kernel.

    Raises if ``topk_ids`` isn't on CUDA — the LP path requires the fused
    kernel and there is no torch reference fallback at runtime.
    """
    if not topk_ids.is_cuda:
        raise RuntimeError(
            f"LP dispatch requires CUDA tensors; got topk_ids on {topk_ids.device}."
        )
    from sglang.kernels.ops.lplb import cuda_solver

    return cuda_solver.dispatch_probability(
        topk_ids, log2phy_prob, info.partial_logical_to_all_physical_map
    )
