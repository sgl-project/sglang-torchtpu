# SPDX-License-Identifier: Apache-2.0
"""A fixed expert placement for the SP + EP prefill.

SGLANG_TPU_MUSE_EP_PLACE_FILE names a JSON table
{"tp", "n_experts", "n_layers", "slot_of": [layer][expert]}, slot_of = rank * (n_experts / tp)
+ local slot (a relative path is taken next to this file). The loader stacks each rank's experts
in that order (take_experts) and the prefill program maps the router's expert ids through the
same table (table), so the outputs do not change; only which rank computes an expert does.
Unset: the contiguous blocks.

Built from measured routing (the popular experts of a layer spread over the ranks), it evens
out the pairs per rank, which is what an EP rank's time follows. Only prefill/spep reads it:
the decode EP program refuses to build while it is set.
"""

import functools
import json
import os

ENV = "SGLANG_TPU_MUSE_EP_PLACE_FILE"


def _env_value() -> str:
    try:
        from sglang_tpu.envs import envs as tpu_envs

        return tpu_envs.SGLANG_TPU_MUSE_EP_PLACE_FILE.get() or ""
    except ImportError:
        return os.environ.get(ENV, "")


def active() -> bool:
    return bool(_env_value())


def _path() -> str:
    """The table's path; a relative one is taken next to this file (tables shipped in the tree)."""
    p = _env_value()
    if p and not os.path.isabs(p):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), p)
    return p


@functools.lru_cache(maxsize=None)
def _load(path: str) -> dict:
    with open(path) as f:
        t = json.load(f)
    tp, n_e, slot_of = int(t["tp"]), int(t["n_experts"]), t["slot_of"]
    if n_e % tp:
        raise ValueError(f"{ENV}={path}: {n_e} experts do not split over {tp} ranks")
    if int(t.get("n_layers", len(slot_of))) != len(slot_of):
        raise ValueError(f"{ENV}={path}: n_layers does not match slot_of")
    want = list(range(n_e))
    for l, row in enumerate(slot_of):
        if sorted(int(x) for x in row) != want:
            raise ValueError(
                f"{ENV}={path}: layer {l} is not a permutation of {n_e} slots"
            )
    el = n_e // tp
    # experts[layer][rank]: global expert ids in local slot order
    experts = []
    for row in slot_of:
        inv = [0] * n_e
        for e, s in enumerate(row):
            inv[int(s)] = e
        experts.append(tuple(tuple(inv[r * el : (r + 1) * el]) for r in range(tp)))
    return {
        "tp": tp,
        "n_experts": n_e,
        "slot_of": tuple(tuple(int(x) for x in row) for row in slot_of),
        "experts": tuple(experts),
    }


def _checked(n_layers: int, n_experts: int, tp: int):
    path = _path()
    if not path:
        return None
    t = _load(path)
    if (t["tp"], t["n_experts"], len(t["slot_of"])) != (tp, n_experts, n_layers):
        raise ValueError(
            f"{ENV}={path}: table is for tp {t['tp']}, {t['n_experts']} experts, "
            f"{len(t['slot_of'])} layers; the model runs tp {tp}, {n_experts} experts, "
            f"{n_layers} layers"
        )
    return t


def table(n_layers: int, n_experts: int, tp: int):
    """slot_of[layer][expert] (tuples), or None when no table is set."""
    t = _checked(n_layers, n_experts, tp)
    return None if t is None else t["slot_of"]


def experts_of(layer: int, rank: int, n_layers: int, n_experts: int, tp: int):
    """Global ids of the experts ``rank`` holds at ``layer``, in local slot order; None when no
    table is set."""
    t = _checked(n_layers, n_experts, tp)
    return None if t is None else t["experts"][layer][rank]


def take_experts(weight, ids):
    """``weight[ids]`` along dim 0 for any element type (fp8 / packed fp4 included): the rows
    are selected as bytes."""
    import torch

    n = weight.shape[0]
    idx = torch.as_tensor(list(ids), dtype=torch.long, device=weight.device)
    raw = weight.contiguous().reshape(n, -1).view(torch.uint8)
    out = raw.index_select(0, idx).view(weight.dtype)
    return out.reshape(len(ids), *weight.shape[1:])


def refuse(what: str) -> None:
    """For the programs that keep the contiguous blocks."""
    if active():
        raise NotImplementedError(
            f"{ENV}: only the SP + EP prefill program reads the "
            f"placement table; {what} would compute with the wrong experts"
        )
