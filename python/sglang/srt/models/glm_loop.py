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
"""GLM LoopLM: the GLM-5 DSA/MLA MoE backbone run as repeated layer cycles.

The checkpoint's loop region is executed ``loop_cycles`` times. Each repeat is
its own effective layer slot with its own KV cache layer, sharing every
parameter with the first cycle (see ``configs/glm_loop``). A cycle's output is
blended back into its input by a per-token damp gate, and later cycles reuse
the Top-K the paired cycle-0 slot selected instead of running the indexer. A
later-cycle slot attends the paired cycle-0 slot's KV at that Top-K plus its own
KV over the last ``loop_swa_window`` positions, in one softmax.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, Iterator, List, Optional, Tuple, Union

import torch
from torch import nn

from sglang.srt.configs.glm_loop import (
    LAYER_NAME_RE,
    GlmLoopConfig,
    GlmLoopLayout,
    GlmLoopTextConfig,
    normalize_glm_loop_weight_name,
    resolve_glm_loop_layout,
)
from sglang.srt.configs.model_config import get_dsa_index_topk
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.glm5_next import (
    Glm5NextDecoderLayer,
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
)

logger = logging.getLogger(__name__)

# `loop_region_gate_<region>_<cycle>`: region 1 is the single loop region of
# this generation; cycle indexes the damp gate of that cycle.
_GATE_RE = re.compile(r"^loop_region_gate_(\d+)_(\d+)\.(weight|bias)$")
_DAMP_GATE_RE = re.compile(r"^model\.loop_damp_gates\.(\d+)\.(weight|bias)$")


def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> Optional[str]:
    """Map one checkpoint tensor name into the expanded-slot namespace.

    Returns ``None`` for the MTP/NextN keys (physical layer id at or past
    ``physical_layers``); they are filtered before the coda shift, so a physical
    layer 78 cannot masquerade as effective slot 78 (a later-cycle slot).
    """
    name = normalize_glm_loop_weight_name(name)

    gate_match = _GATE_RE.match(name)
    if gate_match is not None:
        region, cycle, param = gate_match.groups()
        if int(region) != 1:
            raise ValueError(f"GLM LoopLM gate region must be 1, got {name!r}")
        if int(cycle) >= layout.cycles:
            raise ValueError(
                f"GLM LoopLM gate cycle {cycle} exceeds loop_cycles="
                f"{layout.cycles} in {name!r}"
            )
        return f"model.loop_damp_gates.{cycle}.{param}"

    layer_match = LAYER_NAME_RE.match(name)
    if layer_match is None:
        return name
    physical, suffix = int(layer_match.group(1)), layer_match.group(2)
    if physical >= layout.physical_layers:
        return None
    first_coda_physical = layout.first_cycle_start + layout.loop_layers
    if physical >= first_coda_physical:
        return f"model.layers.{physical + layout.coda_shift}.{suffix}"
    return name


def iter_glm_loop_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Wrap a ``(name, tensor)`` iterator with LoopLM name remapping."""
    for name, loaded_weight in weights:
        remapped = remap_glm_loop_weight_name(name, layout)
        if remapped is None:
            continue
        yield remapped, loaded_weight


def iter_glm_loop_nextn_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Keep only the MTP/NextN layer, renamed to the draft's own layer id.

    The checkpoint stores the draft at physical layer ``P + L + C``; the shared
    NextN loader looks for it at the expanded ``num_hidden_layers``.
    """
    prefix = f"model.layers.{layout.physical_layers}."
    effective_prefix = f"model.layers.{layout.effective_layers}."
    for name, loaded_weight in weights:
        normalized = normalize_glm_loop_weight_name(name)
        if normalized.startswith(prefix):
            yield effective_prefix + normalized[len(prefix) :], loaded_weight


def glm_loop_damp_gate_cycles(weight_names: Iterable[str]) -> set:
    """Cycles whose damp gate the checkpoint supplies, by remapped name."""
    seen: dict = {}
    for name in weight_names:
        match = _DAMP_GATE_RE.match(name)
        if match is not None:
            seen.setdefault(int(match.group(1)), set()).add(match.group(2))
    complete = set()
    for cycle, params in seen.items():
        if params != {"weight", "bias"}:
            raise ValueError(
                f"GLM LoopLM damp gate {cycle} is incomplete: loaded "
                f"{sorted(params)}, need weight and bias"
            )
        complete.add(cycle)
    return complete


class GlmLoopState:
    """Per-forward state shared by the slots of one loop pass.

    ``cycle0_topk[offset]`` is the Top-K that cycle-0's slot at ``offset``
    attended; the paired later-cycle slots read it instead of running the
    indexer. ``cycle_input`` and ``beta`` carry the damp blend across a region.
    """

    __slots__ = ("cycle0_topk", "cycle_input", "beta")

    def __init__(self, layout: GlmLoopLayout):
        self.cycle0_topk: List[Optional[torch.Tensor]] = [None] * layout.loop_layers
        self.cycle_input: Optional[torch.Tensor] = None
        self.beta: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.cycle0_topk = [None] * len(self.cycle0_topk)
        self.cycle_input = None
        self.beta = None


class GlmLoopSlot:
    """One effective slot's part in the Top-K schedule.

    A prelude or coda slot keeps the plain adjacent chain. A cycle-0 slot
    publishes the Top-K it attended for its paired later-cycle slots, and a
    later-cycle slot reads that instead of running the indexer.
    """

    __slots__ = (
        "_state",
        "_offset",
        "_index_topk",
        "_slot",
        "is_cycle0",
        "is_later_cycle",
        "_is_last_cycle",
    )

    def __init__(
        self,
        state: GlmLoopState,
        *,
        slot: int,
        offset: int = 0,
        index_topk: int = 0,
        is_cycle0: bool = False,
        is_later_cycle: bool = False,
        is_last_cycle: bool = False,
    ):
        self._state = state
        self._slot = slot
        self._offset = offset
        self._index_topk = index_topk
        self.is_cycle0 = is_cycle0
        self.is_later_cycle = is_later_cycle
        self._is_last_cycle = is_last_cycle

    def before(self, prev_topk_indices: Optional[torch.Tensor]):
        """The Top-K this slot attends: its paired snapshot, or the chain's."""
        if not self.is_later_cycle:
            return prev_topk_indices
        paired = self._state.cycle0_topk[self._offset]
        if paired is None:
            raise RuntimeError(
                f"GLM LoopLM slot {self._slot} has no cycle-0 Top-K to reuse "
                f"for loop offset {self._offset}"
            )
        return paired

    def after(
        self,
        topk_indices: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        """The Top-K this slot hands to the next one, publishing cycle 0's."""
        if self.is_cycle0:
            anchor = _cycle0_topk(
                topk_indices,
                forward_batch=forward_batch,
                index_topk=self._index_topk,
                slot=self._slot,
            )
            self._state.cycle0_topk[self._offset] = anchor
            return anchor
        if not self.is_later_cycle:
            return topk_indices
        # A later cycle's successor is another paired slot or a full indexer
        # layer, so it hands on the cycle-0 Top-K of its own offset.
        paired = self._state.cycle0_topk[self._offset]
        if self._is_last_cycle:
            self._state.cycle0_topk[self._offset] = None
        return paired


def damp_beta(gate: nn.Module, cycle_input: torch.Tensor) -> torch.Tensor:
    """Per-token damp coefficient ``beta = sigmoid(gate(rms_norm(x)))``.

    The RMSNorm is parameter-free with torch's dtype-default eps, matching the
    training reference rather than the transformer's rms_norm_eps.
    """
    gate_input = torch.nn.functional.rms_norm(cycle_input, (cycle_input.size(-1),))
    return torch.sigmoid(gate(gate_input))


def blend_cycle_output(
    cycle_output: torch.Tensor,
    cycle_input: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
) -> torch.Tensor:
    """Commit one loop cycle: ``x_{k+1} = x_k + beta_k * (z_k - x_k)``."""
    if cycle_input is None or beta is None:
        raise RuntimeError("GLM LoopLM cycle commit is missing its input or beta")
    return cycle_input + beta * (cycle_output - cycle_input)


def alias_module_parameters(dst: nn.Module, src: nn.Module) -> None:
    """Point every registered Parameter of ``dst`` at ``src``'s Parameter.

    Only parameters are shared; the module objects (and so layer ids and KV
    cache layer ids) stay independent. ``remove_duplicate=False`` keeps every
    registration path, so a parameter under two attribute names is aliased
    under both.
    """
    src_params = {
        name: parameter
        for name, parameter in src.named_parameters(remove_duplicate=False)
        if not (name.startswith("self_attn.indexer.") and dst.self_attn.indexer is None)
    }
    dst_params = dict(dst.named_parameters(remove_duplicate=False))
    if src_params.keys() != dst_params.keys():
        raise RuntimeError(
            "GLM LoopLM alias layers have different parameter trees: "
            f"src={sorted(src_params.keys())} dst={sorted(dst_params.keys())}"
        )
    for name, parameter in src_params.items():
        parent_name, _, leaf_name = name.rpartition(".")
        parent = dst.get_submodule(parent_name) if parent_name else dst
        setattr(parent, leaf_name, parameter)


def check_glm_loop_expert_location(
    layout: GlmLoopLayout, physical_to_logical_map: torch.Tensor
) -> None:
    """Reject an EP placement that differs between alias slots.

    A later-cycle slot runs on its cycle-0 slot's expert weights, which the
    loader places by the cycle-0 row, so it must route with the same row.
    """
    for dst_slot, src_slot in layout.alias_pairs:
        if not torch.equal(
            physical_to_logical_map[dst_slot], physical_to_logical_map[src_slot]
        ):
            raise ValueError(
                f"GLM LoopLM expert placement: slot {dst_slot} shares the "
                f"expert weights of slot {src_slot}, so its physical_to_logical_map "
                "row must equal that slot's row"
            )


def _sync_moe_correction_bias(layer: nn.Module) -> None:
    """Re-point the router-bias copies that ``named_parameters()`` cannot see.

    ``DeepseekV2MoE.__init__`` captures ``gate.e_score_correction_bias`` in the
    TopK config (and as ``.data`` on a2a backends); after aliasing both still
    point at the alias layer's own tensor, which the loader never fills.
    """
    mlp = layer.mlp
    if not isinstance(mlp, DeepseekV2MoE):
        return  # a dense slot has no router
    gate_bias = mlp.gate.e_score_correction_bias
    if gate_bias is None:
        return
    mlp.topk.topk_config.correction_bias = gate_bias
    if mlp.correction_bias is not None:
        mlp.correction_bias = gate_bias.data


class GlmLoopSharedSlots:
    """The loop's parameter sharing, as the loader's weight-sharing contract.

    The quantization postprocess must run once per physical layer: re-running
    it on an alias would transform the shared storage twice. Alias modules
    carry ``quantized_parameters_are_shared``, which the loader's module walk
    skips. :meth:`snapshot_sources` records the source modules before the
    postprocess and :meth:`rebind` then hands each alias whatever the
    postprocess changed: replaced Parameters, new scale buffers, and the plain
    attributes a kernel backend materializes once per layer.
    """

    def __init__(self, layers: nn.ModuleList, layout: GlmLoopLayout) -> None:
        self._layers = layers
        self._alias_pairs = layout.alias_pairs
        self._source_states: Optional[dict] = None
        for dst_slot, _ in self._alias_pairs:
            for module in layers[dst_slot].modules():
                module.quantized_parameters_are_shared = True

    def snapshot_sources(self) -> None:
        """Record each quantized source module once the checkpoint is loaded."""
        self._source_states = {}
        for _, src_slot in self._alias_pairs:
            for src in self._layers[src_slot].modules():
                if getattr(src, "quant_method", None) is not None:
                    self._source_states[id(src)] = (
                        dict(vars(src)),
                        dict(vars(src.quant_method)),
                    )

    def rebind(self) -> None:
        if self._source_states is None:
            raise RuntimeError(
                "GLM LoopLM alias rebind needs the pre-postprocess snapshot "
                "that load_weights takes"
            )
        for dst_slot, src_slot in self._alias_pairs:
            src_layer, dst_layer = self._layers[src_slot], self._layers[dst_slot]
            # Later cycles reuse Top-K and have no indexer, even when their
            # paired cycle-0 layer owns one.
            for name, dst in dst_layer.named_modules():
                src = src_layer.get_submodule(name) if name else src_layer
                # Copy the registration dicts, not the module: layer ids and KV
                # cache layer ids stay independent.
                dst._parameters = src._parameters.copy()
                if getattr(src, "quant_method", None) is None:
                    continue
                if type(src.quant_method) is not type(dst.quant_method):
                    raise RuntimeError(
                        f"GLM LoopLM quantization differs across aliases at {name}"
                    )
                dst._buffers = src._buffers.copy()
                dst._non_persistent_buffers_set = src._non_persistent_buffers_set.copy()
                module_state, method_state = self._source_states[id(src)]
                _mirror_changed_attributes(dst, src, module_state)
                _mirror_changed_attributes(
                    dst.quant_method, src.quant_method, method_state
                )
            _sync_moe_correction_bias(dst_layer)
            _sync_mla_derived_tensors(dst_layer.self_attn, src_layer.self_attn)
        self._source_states = None


# Shared or re-registered by GlmLoopSharedSlots.rebind itself.
_MODULE_REGISTRIES = frozenset(
    ("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set")
)


def _mirror_changed_attributes(dst, src, before: dict) -> None:
    """Give ``dst`` every plain attribute ``src`` gained or rebound since ``before``."""
    for key, value in vars(src).items():
        if key in _MODULE_REGISTRIES:
            continue
        if key not in before or before[key] is not value:
            vars(dst)[key] = value


def _sync_mla_derived_tensors(dst_attn: nn.Module, src_attn: nn.Module) -> None:
    """Share the post-load MLA tensors derived from ``kv_b_proj.weight``.

    The loader derives them only for slots whose weights appear in the
    checkpoint; an alias holds the shared ``kv_b_proj`` Parameter but its own
    derived tensors stay None.
    """
    for attr in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
        setattr(dst_attn, attr, getattr(src_attn, attr))
    dst_attn.use_deep_gemm_bmm = src_attn.use_deep_gemm_bmm
    # TPU binds kv_b_proj onto the MHA module at load time for whole-graph
    # tracing (deepseek_weight_loader.post_load_weights).
    if src_attn.attn_mha.kv_b_proj is not None:
        dst_attn.attn_mha.kv_b_proj = dst_attn.kv_b_proj


class GlmLoopDecoderLayer(Glm5NextDecoderLayer):
    """One effective slot: a GLM-5-Next layer plus its loop role.

    The role is installed once after construction (see
    :meth:`GlmLoopModel._configure_loop_slots`); a prelude or coda slot keeps
    the plain behavior of the base layer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_slot: Optional[GlmLoopSlot] = None
        self.loop_layout: Optional[GlmLoopLayout] = None
        self.loop_state: Optional[GlmLoopState] = None
        self.loop_damp_gates: Optional[nn.ModuleList] = None
        self.loop_region_entry = False

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
        gemm_output_zero_allocator=None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        capture_output=None,
    ):
        if self.loop_region_entry:
            hidden_states = self._enter_region(hidden_states, forward_batch)
        attended_topk = self.loop_slot.before(prev_topk_indices)

        hidden_states, topk_indices = super().forward(
            positions,
            hidden_states,
            forward_batch,
            zero_allocator,
            gemm_output_zero_allocator,
            prev_topk_indices=attended_topk,
            capture_output=capture_output,
        )

        return hidden_states, self.loop_slot.after(topk_indices, forward_batch)

    def _enter_region(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Commit the previous region and open this one on a raw residual.

        The damp blend and the gate need the materialized residual stream, so
        the fused output/residual pair is folded first and the blended value
        becomes the next region's written residual.
        """
        hidden_states = residual_batch.fold(hidden_states, forward_batch)
        hidden_states = self.open_region(hidden_states)
        return residual_batch.set_written(hidden_states, forward_batch)

    def open_region(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Blend the folded residual into the previous region's commit and
        record this region's cycle input and beta; returns the new residual.
        Per-token only, so sequence-parallel prefill runs it on its shard."""
        layout, state = self.loop_layout, self.loop_state
        if self.layer_id != layout.first_cycle_start:
            hidden_states = blend_cycle_output(
                hidden_states, state.cycle_input, state.beta
            )

        if self.layer_id < layout.first_coda_slot:
            cycle = layout.cycle_index(self.layer_id)
            state.beta = damp_beta(self.loop_damp_gates[cycle], hidden_states)
            # The layer's fused residual path may reuse the input storage,
            # while the blend still needs the unmodified cycle input.
            state.cycle_input = hidden_states
            hidden_states = hidden_states.clone()
        else:
            state.cycle_input = None
            state.beta = None
        return hidden_states


def _cycle0_topk(
    topk_indices: Optional[torch.Tensor],
    *,
    forward_batch: ForwardBatch,
    index_topk: int,
    slot: int,
) -> torch.Tensor:
    """The cycle-0 anchor its paired later-cycle slots read."""
    if topk_indices is None:
        if forward_batch.forward_mode.is_idle():
            # An idle DP rank has no query to select Top-K for, but still runs
            # every slot for the MoE collectives.
            return torch.empty(
                (0, index_topk),
                dtype=torch.int32,
                device=forward_batch.input_ids.device,
            )
        raise RuntimeError(f"GLM LoopLM cycle-0 slot {slot} returned no Top-K")
    return topk_indices


def build_glm_loop_prefill_sp(model: nn.Module):
    """Seam: a platform's sequence-parallel prefill for ``model``, or None (off).

    The object answers ``plan_for(forward_batch, num_tokens=, captures_aux=)``
    with a layout or None, and runs ``forward(model, plan=, input_ids=,
    positions=, forward_batch=, input_embeds=)`` for the forwards it planned,
    returning the final norm's output on every row.
    """
    return None


def build_glm_loop_token_local_moe(model: nn.Module):
    """Seam: a platform's MoE route on each rank's own tokens under attention DP
    for ``model``'s sparse slots (``Glm5NextDecoderLayer.token_local_moe``), or
    None (off)."""
    return None


def require_loop_prefix_attention(backend) -> None:
    """Refuse a backend that would attend a later cycle over its own cache only."""
    if not backend.supports_loop_prefix_attention:
        raise RuntimeError(
            "GLM LoopLM later cycles attend their cycle-0 layer's cache "
            "(RadixAttention.loop_prefix_layer_id), which attention backend "
            f"{type(backend).__name__} does not support "
            "(supports_loop_prefix_attention)."
        )


class GlmLoopModel(Glm5NextModel):
    """The backbone with cycle-1.. slots aliased onto the cycle-0 parameters."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError("GlmLoopModel requires a GLM LoopLM config")
        expert_location = get_global_expert_location_metadata()
        if expert_location is not None:
            check_glm_loop_expert_location(
                self.loop_layout, expert_location.physical_to_logical_map_cpu
            )
        # Read by _build_layers during super().__init__().
        self._loop_alias_sources: dict = {}
        self._loop_alias_of = dict(self.loop_layout.alias_pairs)
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._loop_alias_sources.clear()

        self.loop_state = GlmLoopState(self.loop_layout)
        self.loop_damp_gates = self._build_damp_gates(config)
        self._configure_loop_slots()
        self.shared_slots = GlmLoopSharedSlots(self.layers, self.loop_layout)
        self.prefill_sp = build_glm_loop_prefill_sp(self)
        self.token_local_moe = build_glm_loop_token_local_moe(self)
        if self.token_local_moe is not None:
            for layer in self.layers:
                if layer.is_layer_sparse:
                    layer.token_local_moe = self.token_local_moe

    def _build_layers(self, config, quant_config, prefix: str):
        def build_layer(idx: int, layer_prefix: str) -> nn.Module:
            layer = GlmLoopDecoderLayer(
                config=self.config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=layer_prefix,
                alt_stream=self.alt_stream,
            )
            source_slot = self._loop_alias_of.get(idx)
            if source_slot is not None:
                # One duplicate layer is allocated transiently before its
                # parameters are dropped for the cycle-0 storage.
                alias_module_parameters(layer, self._loop_alias_sources[source_slot])
                _sync_moe_correction_bias(layer)
            elif self.loop_layout.is_loop_slot(idx):
                self._loop_alias_sources[idx] = layer
            return layer

        return make_pp_layers(
            config.num_hidden_layers,
            build_layer,
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: GlmLoopDecoderLayer.stage_facts(config, idx),
        )

    def _build_damp_gates(self, config: GlmLoopTextConfig) -> Optional[nn.ModuleList]:
        """One gate per cycle; a single-cycle model runs one plain pass."""
        if self.loop_layout.cycles <= 1:
            return None
        return nn.ModuleList(
            [
                nn.Linear(config.hidden_size, 1, bias=True)
                for _ in range(self.loop_layout.cycles)
            ]
        )

    def _configure_loop_slots(self) -> None:
        layout = self.loop_layout
        index_topk = get_dsa_index_topk(self.config)
        last_cycle = layout.cycles - 1
        for slot, layer in enumerate(self.layers):
            if not isinstance(layer, GlmLoopDecoderLayer):
                continue
            layer.loop_state = self.loop_state
            layer.loop_layout = layout
            # Registered only on the model, so the loader keeps the
            # checkpoint's model.loop_damp_gates.* paths.
            object.__setattr__(layer, "loop_damp_gates", self.loop_damp_gates)
            layer.loop_region_entry = (
                layout.cycles > 1 and slot in layout.region_boundaries
            )
            cycle = (
                layout.cycle_index(slot)
                if layout.cycles > 1 and layout.is_loop_slot(slot)
                else None
            )
            offset = layout.loop_offset(slot) if cycle is not None else 0
            layer.loop_slot = GlmLoopSlot(
                self.loop_state,
                slot=slot,
                offset=offset,
                index_topk=index_topk,
                is_cycle0=cycle == 0,
                is_later_cycle=cycle is not None and cycle > 0,
                is_last_cycle=cycle == last_cycle,
            )
            if cycle is None:
                continue
            attn = layer.self_attn
            attn.loop_return_topk = cycle == 0
            if cycle > 0:
                attn.attn_mqa.loop_prefix_layer_id = layout.first_cycle_start + offset
                attn.attn_mqa.loop_window = self.config.loop_swa_window

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.loop_layout.cycles > 1:
            # The first forward is the startup warmup / graph capture.
            require_loop_prefix_attention(get_attn_backend())
        try:
            sp_plan = self._prefill_sp_plan(input_ids, input_embeds, forward_batch)
            if sp_plan is not None:
                return self.prefill_sp.forward(
                    self,
                    plan=sp_plan,
                    input_ids=input_ids,
                    positions=positions,
                    forward_batch=forward_batch,
                    input_embeds=input_embeds,
                )
            return super().forward(
                input_ids,
                positions,
                forward_batch,
                input_embeds=input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        finally:
            self.loop_state.reset()

    def _prefill_sp_plan(self, input_ids, input_embeds, forward_batch):
        if self.prefill_sp is None:
            return None
        rows = input_ids if input_embeds is None else input_embeds
        return self.prefill_sp.plan_for(
            forward_batch,
            num_tokens=rows.shape[0],
            captures_aux=bool(self.layers_to_capture),
        )


class GlmLoopForConditionalGeneration(Glm5NextForConditionalGeneration):
    """GLM-5 LoopLM, with the GLM-5-Next vision tower."""

    def __init__(
        self,
        config: GlmLoopConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError(
                "GlmLoopForConditionalGeneration requires the loop_* layout "
                "fields in the checkpoint config"
            )
        super().__init__(config, quant_config=quant_config, prefix=prefix)

    def _build_model(self, text_config, quant_config, prefix: str) -> nn.Module:
        return GlmLoopModel(text_config, quant_config, prefix=prefix)

    def rebind_shared_parameters(self) -> None:
        """Re-point the later cycles after the loader's quantization postprocess."""
        # An encoder-only server builds the vision tower alone.
        if self.model is None:
            return
        self.model.shared_slots.rebind()

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn: bool = False
    ):
        if is_nextn:
            raise ValueError(
                "GLM LoopLM NextN weights load through "
                "GlmLoopForConditionalGenerationNextN"
            )
        gate_names: set = set()

        def remapped():
            # Streamed: the checkpoint's tensors must not all be held at once.
            for name, loaded_weight in iter_glm_loop_weights(weights, self.loop_layout):
                if name.startswith("model.loop_damp_gates."):
                    gate_names.add(name)
                yield name, loaded_weight

        result = super().load_weights(remapped(), is_nextn=False)
        self._check_damp_gates(gate_names)
        if self.model is not None:
            # The loader's quantization postprocess runs next.
            self.model.shared_slots.snapshot_sources()
        return result

    def _check_damp_gates(self, weight_names: Iterable[str]) -> None:
        if self.loop_layout.cycles <= 1:
            return
        expected = set(range(self.loop_layout.cycles))
        present = glm_loop_damp_gate_cycles(weight_names)
        if present != expected:
            raise RuntimeError(
                "GLM LoopLM damp gates incomplete: the checkpoint supplies "
                f"cycles {sorted(present)}, the layout needs {sorted(expected)}"
            )


EntryClass = [GlmLoopForConditionalGeneration]
