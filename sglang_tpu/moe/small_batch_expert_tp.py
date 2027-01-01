# SPDX-License-Identifier: Apache-2.0
"""An expert-TP copy of EP-sharded FP8 routed experts for small token batches.

Under expert parallelism a rank streams the whole weights of every local expert
that some token picked, and the layer's cross-rank sum waits for the rank whose
experts were picked most. At decode sizes the picks are few, so that rank varies
from layer to layer and the others idle. In the expert-TP layout every rank holds
1/ep of every expert's intermediate dim, so each rank streams the same bytes: the
touched experts' slices.

``SGLANG_TPU_MOE_EXPERT_TP_COPY_LAYERS=N`` keeps, for the first N MoE layers
loaded (the target's, then the MTP draft's), such a copy next to the EP weights.
Calls of at most ``SGLANG_TPU_MOE_EXPERT_TP_COPY_MAX_TOKENS`` tokens (decode,
verify, draft steps) run on the copy; larger ones (prefill) keep the EP weights,
where each rank's slice of every expert would multiply the rows per rank by ep.
``SGLANG_TPU_MOE_EXPERT_TP_ONLY_LAYERS=M`` turns the next M MoE layers loaded to
expert-TP only: their EP weights are freed and every call, prefill included, runs
on the expert-TP weights, for no extra memory.
The copy's output is this rank's partial sum over its intermediate slice, which
the layer's existing reduction over the EP (= TP) group completes, as it
completes the EP partial sums. It costs one layer's EP share of routed-expert
bytes per copied layer per rank, which the KV pool gives up.

The copy is built once at load from the processed (channelwise FP8, gmm_v2
layout) EP weights by all-gathers, so both paths use the same FP8 weights and
scales. Outputs are not bit-identical to the EP path: the down projection's input
is quantized per 512-column block of the rank's slice rather than of the whole
intermediate, each expert's output is summed from ep bf16 partials, and small
calls run moe_ring where the EP path runs gmm_v2.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch

from sglang.srt.runtime_context import get_exec, get_parallel
from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs

logger = get_logger(__name__)

_COPY_ATTRS = (
    "w13_weight_expert_tp",
    "w13_weight_scale_expert_tp",
    "w2_weight_expert_tp",
    "w2_weight_scale_expert_tp",
)

# MoE layers that reached maybe_add_expert_tp_copy in this process, in load order.
_layers_seen = 0


class ExpertTpWeights(NamedTuple):
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def slice_gate_up(w13: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Rank ``rank``'s expert-TP slice of ``[..., 2n]`` gate|up columns: its
    n/world gate columns then its n/world up columns (the FusedMoE TP layout)."""
    n = w13.shape[-1] // 2
    s = n // world
    gate = w13[..., rank * s : (rank + 1) * s]
    up = w13[..., n + rank * s : n + (rank + 1) * s]
    return torch.cat([gate, up], dim=-1)


def slice_down(w2: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Rank ``rank``'s expert-TP rows of ``[E, n, H]`` down weights."""
    s = w2.shape[1] // world
    return w2[:, rank * s : (rank + 1) * s, :].contiguous()


def requested_layers() -> tuple[int, int]:
    """(layers with both weight sets, layers after them with expert-TP only)."""
    return (
        int(envs.SGLANG_TPU_MOE_EXPERT_TP_COPY_LAYERS.get()),
        int(envs.SGLANG_TPU_MOE_EXPERT_TP_ONLY_LAYERS.get()),
    )


def _check_supported(layer: torch.nn.Module, runs_apply_tpu_fp8_moe: bool) -> None:
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend

    parallel = get_parallel()
    reasons = []
    if not runs_apply_tpu_fp8_moe or not get_moe_runner_backend().is_pallas_tpu():
        reasons.append("only --moe-runner-backend pallas_tpu runs the copy")
    if parallel.moe_ep_size <= 1:
        reasons.append(
            f"moe_ep_size={parallel.moe_ep_size} (the layer is expert-TP already)"
        )
    if parallel.moe_ep_size != parallel.tp_size:
        reasons.append(
            f"moe_ep_size={parallel.moe_ep_size} != tp_size={parallel.tp_size}"
        )
    if not get_moe_a2a_backend().is_none():
        reasons.append("a MoE all-to-all backend (ranks see different tokens)")
    moe_args = get_exec().moe
    if moe_args.enable_eplb or moe_args.elastic_ep_backend is not None:
        reasons.append(
            "runtime expert rebalancing (EPLB / elastic EP) moves EP weights"
        )
    if parallel.pp_size > 1:
        reasons.append("pipeline parallelism")
    if getattr(layer, "weight_block_size", None) is not None:
        reasons.append("block-FP8 runtime scales (needs --tpu-fp8-runtime=channelwise)")
    if layer.w13_weight.dtype != torch.float8_e4m3fn:
        reasons.append(f"expert dtype {layer.w13_weight.dtype}")
    if getattr(layer, "w13_weight_bias", None) is not None:
        reasons.append("expert biases")
    n = layer.w2_weight.shape[1]
    if n % (parallel.moe_ep_size * 128):
        reasons.append(
            f"intermediate {n} not a multiple of 128 x {parallel.moe_ep_size}"
        )
    if reasons:
        raise ValueError(
            "SGLANG_TPU_MOE_EXPERT_TP_{COPY,ONLY}_LAYERS is set but layer "
            f"{getattr(layer, 'layer_id', '?')} cannot take an expert-TP copy: "
            + "; ".join(reasons)
        )


def _gather_experts(group, local: torch.Tensor) -> torch.Tensor:
    """Every rank's ``local`` concatenated along dim 0, in group rank order.

    FP8 travels as its bytes (a same-size uint8 view): the all-gather only moves it.
    """
    src = local.contiguous()
    if local.dtype.itemsize == 1:
        src = src.view(torch.uint8)
    out = src.new_empty((group.world_size * src.shape[0], *src.shape[1:]))
    group.all_gather_into_tensor(out, src)
    return out.view(local.dtype)


def _fingerprint(t: torch.Tensor) -> torch.Tensor:
    """A per-expert fingerprint: the sum of up to ~4096 sampled bytes, exact in
    float32 (at most 4097 * 255 < 2**24)."""
    rows = t.contiguous().view(torch.uint8).reshape(t.shape[0], -1)
    sample = rows[:, :: max(1, rows.shape[1] // 4096)][:, :4097]
    return sample.to(torch.int32).sum(dim=1).to(torch.float32)


def _check_gathered(group, local: torch.Tensor, gathered: torch.Tensor) -> None:
    """Fails unless every block of ``gathered`` matches its owner's fingerprint.

    The owners' fingerprints travel by all-reduce (each rank fills its own row of
    a zero table), which is checked independently of the all-gather.
    """
    e = local.shape[0]
    table = torch.zeros((group.world_size, e), dtype=torch.float32, device=local.device)
    table[group.rank_in_group] = _fingerprint(local)
    table = group.all_reduce(table)
    got = _fingerprint(gathered).reshape(group.world_size, e)
    if not torch.equal(got, table):
        bad = (got != table).any(dim=1).nonzero().flatten().tolist()
        raise RuntimeError(
            f"expert-TP copy: the all-gather returned wrong blocks for ranks {bad}"
        )


_EP_NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
# Gathered bytes per chunk: a fraction of the copy, under the load-time
# transient cap of fp8_moe._requantize_tpu_fp8_moe_block_to_channelwise.
_GATHER_CHUNK_BYTES = 1 << 30


def _slice_for(name: str, full: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    if name.startswith("w13"):
        return slice_gate_up(full, rank, world)
    if name == "w2_weight":
        return slice_down(full, rank, world)
    return full


def build_expert_tp_copy(
    layer: torch.nn.Module,
    gather: Callable[[torch.Tensor], torch.Tensor],
    rank: int,
    world: int,
    chunk_bytes: int = _GATHER_CHUNK_BYTES,
) -> ExpertTpWeights:
    """The copy from this rank's EP tensors; ``gather`` concatenates every rank's
    tensor along dim 0 in rank order. Gathers a few local experts at a time, so
    the transient is a chunk, not ep x the local share."""
    parts = []
    for name in _EP_NAMES:
        # A private copy: no view (slice, dtype) of the EP parameter outlives this
        # call, so the parameter the compiled programs take stays a plain buffer.
        local = getattr(layer, name).data.clone()
        e_local = local.shape[0]
        per_expert = world * local[0].numel() * local.element_size()
        chunk = max(1, chunk_bytes // per_expert)
        out = None
        for c0 in range(0, e_local, chunk):
            c1 = min(c0 + chunk, e_local)
            part = _slice_for(name, gather(local[c0:c1]), rank, world)
            rest = part.shape[1:]
            if out is None:
                out = part.new_empty((world * e_local, *rest))
            out.view(world, e_local, *rest)[:, c0:c1] = part.view(world, c1 - c0, *rest)
            del part
        parts.append(out)
    return ExpertTpWeights(*parts)


def _free_ep_weights(layer: torch.nn.Module) -> None:
    from sglang_tpu.fp8_moe import _free_replaced_storage

    for name in _EP_NAMES:
        param = getattr(layer, name)
        old = param.data
        param.data = torch.empty(0, dtype=old.dtype, device=old.device)
        _free_replaced_storage(old, param.data)
    layer.tpu_expert_tp_only = True


def maybe_add_expert_tp_copy(
    layer: torch.nn.Module, *, runs_apply_tpu_fp8_moe: bool
) -> None:
    """Give ``layer`` its expert-TP weights if its place in the load order asks for
    them (requested_layers), and refresh those of a layer that has them (a weight
    reload). Call after the EP weights are in their runtime layout;
    ``runs_apply_tpu_fp8_moe`` says whether the layer's forward is
    ``apply_tpu_fp8_moe``, the only caller of the copy."""
    global _layers_seen
    refresh = hasattr(layer, _COPY_ATTRS[0])
    if refresh and getattr(layer, "tpu_expert_tp_only", False):
        raise RuntimeError(
            f"MoE layer {getattr(layer, 'layer_id', '?')} keeps only expert-TP "
            "weights (SGLANG_TPU_MOE_EXPERT_TP_ONLY_LAYERS), which a weight "
            "reload cannot refresh"
        )
    n_copy, n_only = requested_layers()
    index = _layers_seen
    if not refresh:
        _layers_seen += 1
        if index >= n_copy + n_only:
            return
    _check_supported(layer, runs_apply_tpu_fp8_moe)
    group = get_parallel().tp_group
    rank, world = group.rank_in_group, group.world_size

    def gather(local: torch.Tensor) -> torch.Tensor:
        gathered = _gather_experts(group, local)
        _check_gathered(group, local, gathered)
        return gathered

    from sglang_tpu.fp8_moe import _free_replaced_storage, _own_storage

    # The copy derives from uint8 views (the gather), and torch_tpu keeps a
    # tensor derived from a dtype view bound to it, bitcasting it with an
    # as_strided program before every compiled call (576 MiB per w13 in warmup:
    # out of HBM). A buffer moved from the host is free of that (_own_storage),
    # so every copy tensor, and the EP weights the gathers read, are re-owned
    # through the host.
    copy = ExpertTpWeights(
        *(_own_storage(t) for t in build_expert_tp_copy(layer, gather, rank, world))
    )
    only = not refresh and index >= n_copy
    if only:
        _free_ep_weights(layer)
    else:
        # Rebound like prepare_tpu_fp8_moe_weights rebinds them on a reload: the
        # runner refreshes its compiled programs' parameter inputs after loading.
        for name in _EP_NAMES:
            param = getattr(layer, name)
            old = param.data
            param.data = _own_storage(old)
            _free_replaced_storage(old, param.data)
    if refresh:
        # Written in place: the buffers' identity is what the compiled
        # programs were traced with.
        for name, tensor in zip(_COPY_ATTRS, copy):
            getattr(layer, name).copy_(tensor)
        return
    for name, tensor in zip(_COPY_ATTRS, copy):
        # A buffer, so compiled programs take it as an input; not persistent, so
        # checkpoint loading and state_dict never see it.
        layer.register_buffer(name, tensor, persistent=False)
    if rank == 0:
        gib = sum(t.numel() * t.element_size() for t in copy) / 1024**3
        logger.info(
            "MoE layer %s (%d in load order): %s, w13 %s, w2 %s, %.3f GiB per rank",
            getattr(layer, "layer_id", "?"),
            index,
            "expert-TP only" if only else "expert-TP copy beside EP",
            tuple(copy.w13.shape),
            tuple(copy.w2.shape),
            gib,
        )


def expert_tp_weights_for(
    layer: torch.nn.Module, num_tokens: int
) -> ExpertTpWeights | None:
    """The expert-TP weights when ``layer`` has them and either has nothing else or
    the call is small enough, else None (run on the EP weights)."""
    if not hasattr(layer, _COPY_ATTRS[0]):
        return None
    if (
        not getattr(layer, "tpu_expert_tp_only", False)
        and num_tokens > envs.SGLANG_TPU_MOE_EXPERT_TP_COPY_MAX_TOKENS.get()
    ):
        return None
    return ExpertTpWeights(*(getattr(layer, name) for name in _COPY_ATTRS))
