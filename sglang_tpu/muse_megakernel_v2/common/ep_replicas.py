# SPDX-License-Identifier: Apache-2.0
"""Hot-expert replicas of the EP gather arm (SGLANG_TPU_MUSE_MK_EP_REPLICAS).

Each rank holds its E / tp experts, then `slots` copies of other ranks' experts, per layer.
Every step, an active replicated expert runs on its owner or on its holder (decode/spep
gather._replica_moves). The table is JSON, inline or a file path:

    {"slots": 2, "layers": [[[e, e], [e, e], ...one list per rank], ...one entry per layer]}

-1 pads an unused slot. A layer list may be empty (no replicas on that layer).
"""

import json
import os

import msgspec

from sglang_tpu.envs import envs as tpu_envs


class ReplicaTable(msgspec.Struct, frozen=True):
    slots: int
    # [layer][rank][slot]: global expert ids, -1 for an unused slot
    layers: tuple

    def rank_experts(self, layer: int, rank: int) -> tuple[int, ...]:
        """The experts rank holds after its own on layer, -1 padded to `slots`."""
        if not self.layers[layer]:
            return (-1,) * self.slots
        return tuple(self.layers[layer][rank])

    def row(self, layer: int, tp: int) -> list[int]:
        """The layer's [tp * slots] smalls row: slot j of rank h at h * slots + j."""
        return [e for h in range(tp) for e in self.rank_experts(layer, h)]


def replica_slots() -> int:
    """Replica slots per rank (0: off), read at trace time like the table itself."""
    spec = tpu_envs.SGLANG_TPU_MUSE_MK_EP_REPLICAS.get()
    return int(_parse(spec)["slots"]) if spec else 0


def load_replica_table(
    *, n_layers: int, n_experts: int, tp: int
) -> ReplicaTable | None:
    spec = tpu_envs.SGLANG_TPU_MUSE_MK_EP_REPLICAS.get()
    if not spec:
        return None
    raw = _parse(spec)
    table = ReplicaTable(
        slots=int(raw["slots"]),
        layers=tuple(tuple(tuple(g) for g in layer) for layer in raw["layers"]),
    )
    _validate(table, n_layers=n_layers, n_experts=n_experts, tp=tp)
    return table


def _parse(spec: str) -> dict:
    if spec.lstrip().startswith("{"):
        return json.loads(spec)
    with open(os.path.expanduser(spec)) as f:
        return json.load(f)


def _validate(table: ReplicaTable, *, n_layers: int, n_experts: int, tp: int) -> None:
    el = n_experts // tp
    if table.slots < 1:
        raise ValueError(f"EP replicas: slots must be positive, got {table.slots}")
    if table.slots * tp > 128:
        raise ValueError("EP replicas: slots * tp must fit one 128-lane smalls row")
    if len(table.layers) != n_layers:
        raise ValueError(f"EP replicas: {n_layers} layers, got {len(table.layers)}")
    for li, layer in enumerate(table.layers):
        if not layer:
            continue
        if len(layer) != tp or any(len(g) != table.slots for g in layer):
            raise ValueError(
                f"EP replicas: layer {li} needs {tp} lists of {table.slots}"
            )
        held = [e for g in layer for e in g if e >= 0]
        if len(set(held)) != len(held) or not all(e < n_experts for e in held):
            raise ValueError(f"EP replicas: layer {li} repeats or overflows an expert")
        if any(e >= 0 and e // el == h for h, g in enumerate(layer) for e in g):
            raise ValueError(f"EP replicas: layer {li} replicates a rank's own expert")
