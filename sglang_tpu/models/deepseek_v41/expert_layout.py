# SPDX-License-Identifier: Apache-2.0
"""Static expert placement for DeepSeek-V4.1 fused EP: a per-layer permutation
of the routed experts over the EP ranks, optionally with replica slots.

SGLANG_TPU_DSV41_FUSED_EP_LAYOUT names a JSON file (expert_placements
format)::

    {"experts": 384, "shards": 8, "slots": 48,
     "layers": {"<layer id>": [[48 logical expert ids of rank 0], ..., [rank 7]]}}

Physical slot ``r * slots + j`` of a listed layer holds logical expert
``layers[l][r][j]``; unlisted layers keep the contiguous order. Each shard's
first ``experts / shards`` entries are its home experts (together a
permutation); a shard may list more, replica copies of experts it does not
hold yet, every shard of a layer the same length. Replicas need "slot"
routing: the kernel splits an expert's rows over its copies (_to_slots). The target
model's loader reads each rank's listed experts (``keep_expert``) and its
FusedMoE layers store them in that slot order (``place_expert_ids``, AROUND
FusedMoE._weight_loader_expert_ids); fused EP then passes the kernel the
logical -> physical table (``expert_slot_table``). Gate logits, the score
bias and the routing stay in logical order, so the outputs match the
unplaced model ("gate" routing permutes the router columns instead, which can
order exactly tied scores differently).
"""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)
# Set by the V4.1 loader on the target model's FusedMoE layers: this EP rank.
LAYOUT_RANK_ATTR = "_dsv41_layout_rank"
# Local slots each tagged layer has received a routed-expert tensor for.
FILLED_ATTR = "_dsv41_layout_filled"
# Per-expert tensors a tagged layer must see written for every slot.
EXPECTED_ATTR = "_dsv41_layout_expected"

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"^(.*)\.experts\.(\d+)\.")

Layout = dict[int, list[list[int]]]


# Layouts shipped with the package; the env may name one by file name.
PACKAGED_DIR = Path(__file__).parent / "expert_layouts"


def layout_path() -> Optional[str]:
    """The env's layout file: a path, or the name of a packaged layout."""
    from sglang_tpu.envs import envs as tpu_envs

    path = tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.get()
    if not path:
        return None
    if not Path(path).exists() and (PACKAGED_DIR / path).exists():
        return str(PACKAGED_DIR / path)
    return path


@functools.cache
def _read(path: str) -> Layout:
    data = json.loads(Path(path).read_text())
    return {int(k): [[int(e) for e in s] for s in v] for k, v in data["layers"].items()}


def active_layout() -> Optional[Layout]:
    """The layout to load and route with. Only fused EP places experts by it
    (place_expert_ids is a fused EP hook), so without SGLANG_TPU_DSV41_FUSED_EP
    the loader must keep the contiguous experts and the layout is ignored."""
    from sglang_tpu.envs import envs as tpu_envs

    path = layout_path()
    if path is None:
        return None
    if not tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.get():
        _warn_layout_ignored(path)
        return None
    return _read(path)


@functools.cache
def _warn_layout_ignored(path: str) -> None:
    logger.warning(
        "SGLANG_TPU_DSV41_FUSED_EP_LAYOUT=%s ignored: expert layouts need "
        "SGLANG_TPU_DSV41_FUSED_EP=1",
        path,
    )


# Copies of one expert a replica layout may list (its table is [E, MAX_COPIES]
# at most); arbitrary, any small bound keeps the table narrow.
MAX_COPIES = 4


def validate(layout: Layout, n_experts: int, ep: int) -> None:
    """Each listed layer: ``ep`` shards of equal length, whose first
    ``n_experts / ep`` entries hold every logical expert exactly once; any
    further entries are replicas, at most one copy of an expert per shard and
    ``MAX_COPIES`` copies in all."""
    if n_experts % ep:
        raise ValueError(f"{n_experts} experts do not divide EP {ep}")
    per = n_experts // ep
    widths = {len(shards[0]) for shards in layout.values() if shards}
    if len(widths) > 1:
        # Every placed layer shares one op shape (g_local = slots).
        raise ValueError(
            f"expert layout: shards differ in length across layers {sorted(widths)}"
        )
    for layer, shards in layout.items():
        slots = len(shards[0]) if shards else 0
        if len(shards) != ep or slots < per or any(len(s) != slots for s in shards):
            raise ValueError(
                f"expert layout layer {layer}: expected {ep} shards of {per} "
                f"slots, got {[len(s) for s in shards]}"
            )
        if sorted(e for s in shards for e in s[:per]) != list(range(n_experts)):
            raise ValueError(
                f"expert layout layer {layer}: the first {per} slots of its "
                f"shards are not a permutation of {n_experts} experts"
            )
        copies = [0] * n_experts
        for r, shard in enumerate(shards):
            if len(set(shard)) != slots:
                raise ValueError(
                    f"expert layout layer {layer}: shard {r} lists an expert twice"
                )
            for e in shard:
                if not 0 <= e < n_experts:
                    raise ValueError(f"expert layout layer {layer}: expert {e}")
                copies[e] += 1
        if max(copies) > MAX_COPIES:
            raise ValueError(
                f"expert layout layer {layer}: an expert has more than "
                f"{MAX_COPIES} copies"
            )


def slots_per_shard(layout: Layout, layer: int) -> int:
    return len(layout[int(layer)][0])


def rank_experts(layout: Layout, layer: int, rank: int) -> Optional[list[int]]:
    shards = layout.get(int(layer))
    return None if shards is None else shards[rank]


def max_copies(layout: Layout) -> int:
    """The widest expert's copy count over all listed layers: every placed
    layer's table takes this width, so all layers share one op shape."""
    widest = 1
    for shards in layout.values():
        counts: dict[int, int] = {}
        for shard in shards:
            for e in shard:
                counts[e] = counts.get(e, 0) + 1
        widest = max(widest, max(counts.values()))
    return widest


def expert_slot_table(
    layout: Layout, layer: int, n_experts: int, *, home_only: bool = False
) -> torch.Tensor:
    """int32 [E, R]: the physical slots of each logical expert, home first,
    then its replicas in rank order, -1 past its copies (kernel
    ``expert_slot``; R = max_copies(layout), 1 for a permutation). ``home_only`` keeps the width
    and leaves only the home column, so routing matches the permutation."""
    shards = layout[int(layer)]
    slots, per = len(shards[0]), n_experts // len(shards)
    copies: list[list[int]] = [[] for _ in range(n_experts)]
    for r, shard in enumerate(shards):
        for j, e in enumerate(shard[:per]):
            copies[e].insert(0, r * slots + j)
    for r, shard in enumerate(shards):
        for j, e in enumerate(shard[per:], start=per):
            copies[e].append(r * slots + j)
    width = max_copies(layout)
    table = torch.full((n_experts, width), -1, dtype=torch.int32)
    for e, c in enumerate(copies):
        for k, slot in enumerate(c[:1] if home_only else c):
            table[e, k] = slot
    return table


def routing_mode() -> str:
    from sglang_tpu.envs import envs as tpu_envs

    mode = tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.get() or "slot"
    if mode not in ("slot", "gate"):
        raise ValueError(
            f"SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING must be slot or gate, got {mode!r}"
        )
    return mode


def physical_order(layout: Layout, layer: int) -> list[int]:
    """Logical expert of each physical slot (the flattened shards)."""
    return [e for shard in layout[int(layer)] for e in shard]


def permute_router_to_slots(gate: torch.nn.Module, order: list[int]) -> None:
    """ "gate" routing: router weight rows and score bias in physical-slot order,
    so the logits' column p is logical expert ``order[p]``. Each logit column
    is the same dot product as before, so the values are unchanged."""
    index = torch.tensor(order, dtype=torch.long, device=gate.weight.device)
    gate.weight.data = gate.weight.data.index_select(0, index).contiguous()
    for name in ("e_score_correction_bias", "e_score_correction_bias_vl"):
        bias = getattr(gate, name, None)
        if bias is not None:
            bias.data = bias.data.index_select(0, index.to(bias.device)).contiguous()


def keep_expert(
    name: str,
    layout: Layout,
    rank: int,
    expert_range: Optional[tuple[int, int]],
) -> Optional[bool]:
    """Whether this rank reads checkpoint tensor ``name``: None for a tensor
    that is not a routed expert; listed layers keep this rank's layout experts,
    others the contiguous ``expert_range`` (None keeps every expert)."""
    m = _EXPERT_RE.match(name)
    if m is None:
        return None
    eid = int(m.group(2))
    layer = _LAYER_RE.search(m.group(1) + ".")
    experts = (
        None
        if layer is None or m.group(1).startswith("mtp")
        else rank_experts(layout, int(layer.group(1)), rank)
    )
    if experts is not None:
        return eid in experts
    return expert_range is None or expert_range[0] <= eid < expert_range[1]


def tag_target_layers(model: torch.nn.Module, layout: Layout) -> int:
    """Mark the target model's FusedMoE layers listed in ``layout`` with their
    EP rank (``place_expert_ids`` then stores experts in slot order)."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang_tpu.envs import envs as tpu_envs

    # With the draft fused-EP switch on, draft (NextN) stages that reuse target
    # layer ids keep logical expert order (prepare_moe_layer_for_fused_ep refuses
    # a placed one); off, tagging is unchanged. getattr: model.modules() spans
    # every module type, MoE blocks of any family.
    draft_experts = (
        {
            id(m.experts)
            for m in model.modules()
            if getattr(m, "is_nextn", False) and getattr(m, "experts", None) is not None
        }
        if tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.get()
        else set()
    )
    # Replica layers must be ones fused EP runs: a hash-routed or NextN block
    # keeps gmm_v2, which reads neither the grown slots nor the slot table.
    gmm_blocks = {
        id(m.experts)
        for m in model.modules()
        if getattr(m, "experts", None) is not None
        and (getattr(m, "is_hash", False) or getattr(m, "is_nextn", False))
    }
    targets = [
        m
        for m in model.modules()
        if isinstance(m, FusedMoE)
        and int(m.layer_id) in layout
        and id(m) not in draft_experts
    ]
    if targets:
        # Whole-file rules (one slot count for all layers) before any layer moves.
        validate(layout, int(targets[0].num_experts), int(targets[0].moe_ep_size))
    # Every refusal runs before the first layer is grown or tagged.
    for m in targets:
        slots = slots_per_shard(layout, int(m.layer_id))
        replicas = slots * int(m.moe_ep_size) > int(m.num_experts)
        if replicas:
            if id(m) in gmm_blocks:
                raise ValueError(
                    f"expert layout: layer {m.layer_id} is hash-routed or NextN "
                    "and runs gmm_v2; replica slots need a fused EP layer"
                )
            if routing_mode() != "slot":
                raise ValueError(
                    f"expert layout: layer {m.layer_id} has replica slots, which "
                    "need SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING=slot"
                )
        ep = int(m.moe_ep_size)
        validate({int(m.layer_id): layout[int(m.layer_id)]}, int(m.num_experts), ep)
        if getattr(m, "num_fused_shared_experts", 0):
            raise ValueError("expert layout: fused shared experts are not supported")
    for m in targets:
        slots = slots_per_shard(layout, int(m.layer_id))
        expected = {"w13_weight", "w2_weight"}
        if slots * int(m.moe_ep_size) > int(m.num_experts):
            grown = grow_local_experts(m, slots)
            # Checkpoint-backed tensors only: the loader writes Parameters;
            # buffers and plain tensors keep their grown copies of row 0.
            expected |= {
                n for n in grown if n in dict(m.named_parameters(recurse=False))
            }
        setattr(m, LAYOUT_RANK_ATTR, int(m.moe_ep_rank))
        setattr(m, FILLED_ATTR, {})
        setattr(m, EXPECTED_ATTR, frozenset(expected))
    return len(targets)


def grow_local_experts(moe: torch.nn.Module, slots: int) -> list[str]:
    """Before loading: give a FusedMoE layer ``slots`` local expert slots (a
    replica layout lists more than experts / EP per rank). Every per-expert
    tensor (dim 0 == the local expert count) gets fresh rows of the same dtype
    and device; the loader fills each slot, which prepare checks. Returns the
    grown tensor names (each must then be written for every slot)."""
    n = int(moe.num_local_experts)
    if slots < n:
        raise ValueError(f"expert layout: {slots} slots < {n} local experts")
    names = ["w13_weight", "w2_weight"] + [
        name for name, _ in moe.named_per_expert_tensors(n)
    ]
    for name in names:
        old = getattr(moe, name)
        # The new rows start as copies of row 0 as created, so any padding the
        # quant method pre-filled keeps its value in every slot.
        spare = old[:1].expand((slots - n,) + tuple(old.shape[1:]))
        moe.replace_expert_tensor(name, torch.cat([old, spare]).contiguous())
    moe.num_local_experts = slots
    moe._num_local_routed = slots
    moe.moe_runner_config.num_local_experts = slots
    dispatcher = getattr(moe, "dispatcher", None)
    if dispatcher is not None:
        dispatcher.num_local_experts = slots
        dispatcher.num_local_routed_experts = slots
    return names


def place_expert_ids(original, moe, param, expert_id):
    """AROUND FusedMoE._weight_loader_expert_ids: a tagged layer stores
    logical expert ``expert_id`` in its layout slot on this rank, or skips it."""
    rank = getattr(moe, LAYOUT_RANK_ATTR, None)
    if (
        rank is None
        or expert_id is None
        or getattr(param, "_sglang_require_global_experts", False)
    ):
        return original(moe, param, expert_id)
    experts = rank_experts(active_layout() or {}, moe.layer_id, rank)
    if experts is None:
        return original(moe, param, expert_id)
    return _slot_of(moe, experts, int(expert_id), _param_name(moe, param))


def _param_name(moe, param) -> str:
    if isinstance(moe, torch.nn.Module):
        for name, p in moe.named_parameters(recurse=False):
            if p is param:
                return name
    return f"<param {id(param)}>"


def _slot_of(moe, experts, expert_id, name):
    if expert_id in experts:
        slot = experts.index(expert_id)
        writes = getattr(moe, FILLED_ATTR).setdefault(name, {})
        writes[slot] = writes.get(slot, 0) + 1
        yield slot


def unfilled(moe, n_local: int) -> dict[str, str]:
    """Tagged tensors whose slots the loader did not all write equally often
    (every slot of a tensor takes the same checkpoint pieces, e.g. both w13
    halves); the expected tensors must appear. Empty when all is filled."""
    filled = getattr(moe, FILLED_ATTR, {})
    names = (
        set(filled) | set(getattr(moe, EXPECTED_ATTR, ())) | {"w13_weight", "w2_weight"}
    )
    bad = {}
    for name in sorted(names):
        counts = [filled.get(name, {}).get(slot, 0) for slot in range(n_local)]
        if min(counts) == 0 or min(counts) != max(counts):
            missing = sum(c == 0 for c in counts)
            bad[name] = f"{missing} unwritten, writes {min(counts)}..{max(counts)}"
    return bad


def solve_lpt(counts: list[int], ep: int) -> list[list[int]]:
    """Greedy longest-processing-time permutation: heaviest expert first onto
    the least loaded rank with a free slot. Each shard is sorted by expert id."""
    per = len(counts) // ep
    load, shards = [0] * ep, [[] for _ in range(ep)]
    for e in sorted(range(len(counts)), key=lambda i: (-counts[i], i)):
        r = min((b for b in range(ep) if len(shards[b]) < per), key=lambda b: load[b])
        shards[r].append(e)
        load[r] += counts[e]
    return [sorted(s) for s in shards]
