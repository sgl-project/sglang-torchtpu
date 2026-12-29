"""Static expert-parallel placement for a MoE checkpoint, as an --init-expert-location file.

Fits which experts each EP rank holds from recorded routing, so per-rank MoE load is
even, and writes core's placement format:

    {"physical_to_logical_map": [[...], ...]}   # [effective layer slots, experts + R]

Physical slots are rank-major: EP rank r owns slots r*P/e .. (r+1)*P/e - 1 for
P = experts + R physical experts. Serve it with

    --ep-size <e> --init-expert-location <out.json> [--ep-num-redundant-experts <R>]

(no --enable-eplb). A sidecar <out>.summary.json and stdout carry the held-out
imbalance prediction and the per-rank HBM cost.

Method (joint vector LPT): for every MoE weight layer, one load vector per
(effective slot, traffic group), each normalised to mean 1. A weight layer shared by
several slots (GLM LoopLM cycle twins) keeps its slots as separate vectors: twins route
differently, and one placement must balance each. Fitting one traffic type does nothing
for another, so pass every type the server will see as its own group. R redundant
copies go one at a time to the expert with the largest summed load per copy; copies
are packed in decreasing load onto the rank (equal slot count, no expert twice) that
minimises the largest normalised per-vector load. Shared slots get identical rows,
dense slots the trivial row.

--objective per-chunk (vllm #2523's packer objective) fits the per-step imbalance
instead: one load vector per CHUNK_TOKENS prefill chunk of every prefill group (raw
token counts, so a group weighs what it routes), and each copy goes to the rank that
minimises the sum over vectors of the busiest rank's load. Chunks of one document share
hot experts, so this spreads experts that are hot together, which an aggregate cannot
see. Decode groups and --loads arrays enter as their aggregate counts, each scaled to
AGGREGATE_GROUP_SHARE of the prefill chunk tokens: decode imbalance is a per-step draw
that no static placement fits, so they only keep the aggregate balanced.
--group-weight NAME=W scales one group's vectors (0 leaves it out of the fit).

Inputs (any mix; every array or (phase, traffic) pair is one load group):

- --prefill NAME=a.npz,b.npz / --decode NAME=a.npz,b.npz: per-step routing records,
  one npz per recording with
    moe_slots [ns] effective slot ids of the recorded MoE layers, rids [nr] request ids,
    seg_counts [S, ns, E] routed-token counts per prefill segment (one request's
    tokens in one forward), seg_rid [S], seg_len [S],
    dec_ids [N, ns, K] top-k ids per decode row, dec_rid [N], dec_j [N] row within its
    request in the step (only j == 0 rows count: MTP verify rows repeat the request).
  Requests split into a calibration and a held-out half by crc32(file stem:rid) parity;
  the summary reports the held-out imbalance of a calibration-half fit.
- --loads NAME=counts.npz: aggregate counts, arrays [ns, E] (one group each) plus
  moe_slots [ns]. No per-step held-out evaluation.

Example (GLM-5-1028 at EP8 x TP2, no replicas; add --objective per-chunk for the
per-chunk fit):

    python3 benchmark/tpu/glm_loop/ep_placement.py \\
        --model-config <checkpoint>/config.json --ep-size 8 --tp-size 16 \\
        --prefill d90k=prep/d64.npz,prep/d8b.npz,prep/e64.npz,prep/e8.npz \\
        --decode d90k=prep/d64.npz,prep/d8b.npz \\
        --prefill generic=prep/gsm.npz,prep/chat.npz \\
        --decode generic=prep/gsm.npz,prep/chat.npz \\
        --drop-decode-requests 'decode-warmup|warm-prefix' \\
        --output glm_loop_ep8_r0.json

Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

# The serving chunked-prefill size the per-chunk imbalance is measured at.
CHUNK_TOKENS = 8192
DECODE_BATCH_SIZES = (8, 64)
NUM_DECODE_BATCHES = 1000
# Per-chunk objective: each aggregate (decode / --loads) group's mass as a share of all
# prefill chunk tokens. Arbitrary, not tuned; the measured gain was simulated and
# served with it.
AGGREGATE_GROUP_SHARE = 0.25


class Layout(NamedTuple):
    """Effective layer slots of the served model and what each holds."""

    # effective slot -> checkpoint (weight) layer
    effective_to_physical: tuple
    moe_slots: tuple
    num_experts: int
    # one routed expert's weight bytes (gate, up, down + block scales)
    expert_bytes: int

    @property
    def num_slots(self) -> int:
        return len(self.effective_to_physical)

    def weight_layer_slots(self) -> dict:
        """MoE weight layer -> its effective slots, in slot order."""
        out: dict = {}
        for slot in self.moe_slots:
            out.setdefault(self.effective_to_physical[slot], []).append(slot)
        return out


def layout_from_config(config: dict) -> Layout:
    """Read the checkpoint config.json; GLM LoopLM repeats its loop region."""
    text = config.get("text_config", config)
    physical_layers = text["num_hidden_layers"]
    prelude = text.get("loop_prelude_layers")
    if prelude is None:
        effective_to_physical = tuple(range(physical_layers))
    else:
        loop, cycles = text["loop_layers"], text["loop_cycles"]
        coda = text["loop_coda_layers"]
        assert prelude + loop + coda == physical_layers
        effective_to_physical = (
            tuple(range(prelude))
            + tuple(prelude + i for _ in range(cycles) for i in range(loop))
            + tuple(range(prelude + loop, physical_layers))
        )
    if "mlp_layer_types" in text:
        sparse = [kind == "sparse" for kind in text["mlp_layer_types"]]
    else:
        first_moe = text["first_k_dense_replace"]
        sparse = [layer >= first_moe for layer in range(physical_layers)]
    moe_slots = tuple(
        slot for slot, layer in enumerate(effective_to_physical) if sparse[layer]
    )
    return Layout(
        effective_to_physical=effective_to_physical,
        moe_slots=moe_slots,
        num_experts=text["n_routed_experts"],
        expert_bytes=_expert_bytes(config, text),
    )


def _expert_bytes(config: dict, text: dict) -> int:
    """Block-scaled fp8 checkpoints are served as stored; anything else is
    counted as bf16, which overstates 4-bit formats."""
    hidden, inter = text["hidden_size"], text["moe_intermediate_size"]
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    if quant.get("quant_method") != "fp8":
        return 3 * hidden * inter * 2
    block_n, block_k = quant.get("weight_block_size") or (hidden, inter)
    scales = 3 * -(-hidden // block_n) * -(-inter // block_k)
    return 3 * hidden * inter + 4 * scales


# ---------------------------------------------------------------- fit


def fit_weight_layer(loads: np.ndarray, ep_size: int, num_redundant: int) -> list:
    """Joint vector LPT for one weight layer.

    loads [D, E]: one load vector per row. Returns each rank's sorted logical experts.
    """
    num_experts = loads.shape[1]
    x = loads.astype(np.float64) + 1e-9
    x = x / x.sum(axis=1, keepdims=True) * num_experts
    copies, items, order = _lpt_items(x.sum(axis=0), ep_size, num_redundant)
    slots_per_rank = len(items) // ep_size
    ranks = [[] for _ in range(ep_size)]
    rank_load = np.zeros((x.shape[0], ep_size))
    for i in order:
        e = items[i]
        add = x[:, e] / copies[e]
        best, best_peak = None, None
        for r in range(ep_size):
            if len(ranks[r]) >= slots_per_rank or e in ranks[r]:
                continue
            peak = (rank_load[:, r] + add).max()
            if best_peak is None or peak < best_peak:
                best, best_peak = r, peak
        if best is None:
            raise ValueError(
                f"greedy packing found no rank with a free slot that lacks expert {e}; "
                "try fewer redundant experts"
            )
        ranks[best].append(e)
        rank_load[:, best] += add
    return [sorted(rank) for rank in ranks]


def _lpt_items(total: np.ndarray, ep_size: int, num_redundant: int):
    """R copies to the largest summed load per copy -> (copies [E], items, packing order)."""
    num_experts = total.shape[0]
    copies = np.ones(num_experts, dtype=np.int64)
    for _ in range(num_redundant):
        per_copy = np.where(copies < ep_size, total / copies, -1.0)
        copies[np.argmax(per_copy)] += 1
    items = [e for e in range(num_experts) for _ in range(copies[e])]
    order = np.argsort(-np.array([total[e] / copies[e] for e in items]), kind="stable")
    assert len(items) % ep_size == 0, "experts + R must divide by the EP size"
    return copies, items, order


def fit_weight_layer_per_chunk(
    loads: np.ndarray, ep_size: int, num_redundant: int
) -> list:
    """Per-chunk LPT for one weight layer: loads [V, E] raw (weighted) load vectors;
    each copy goes to the rank that minimises the sum over vectors of the busiest rank."""
    x = loads.astype(np.float64) + 1e-9
    copies, items, order = _lpt_items(x.sum(axis=0), ep_size, num_redundant)
    slots_per_rank = len(items) // ep_size
    held = np.zeros((ep_size, x.shape[1]), dtype=bool)
    rank_load = np.zeros((ep_size, x.shape[0]))
    peak = np.zeros(x.shape[0])
    for i in order:
        e = items[i]
        add = x[:, e] / copies[e]
        blocked = (held.sum(axis=1) >= slots_per_rank) | held[:, e]
        if blocked.all():
            raise ValueError(
                f"greedy packing found no rank with a free slot that lacks expert {e}; "
                "try fewer redundant experts"
            )
        score = np.maximum(rank_load + add, peak).sum(axis=1)
        best = int(np.argmin(np.where(blocked, np.inf, score)))
        held[best, e] = True
        rank_load[best] += add
        np.maximum(peak, rank_load[best], out=peak)
    return [np.flatnonzero(rank).tolist() for rank in held]


def fit_placement(
    layout: Layout, slot_loads: dict, ep_size: int, num_redundant: int
) -> dict:
    """slot_loads: {group: {slot: [E] counts}} -> {weight layer: ranks}."""
    for name, loads in slot_loads.items():
        missing = sorted(set(layout.moe_slots) - set(loads))
        assert not missing, f"{name} has no routing for MoE slots {missing}"
    placement = {}
    for layer, slots in layout.weight_layer_slots().items():
        vectors = [loads[slot] for loads in slot_loads.values() for slot in slots]
        placement[layer] = fit_weight_layer(np.stack(vectors), ep_size, num_redundant)
    return placement


def fit_placement_per_chunk(
    layout: Layout, slot_vectors: dict, ep_size: int, num_redundant: int
) -> dict:
    """slot_vectors: {slot: [V, E]} -> {weight layer: ranks}; a weight layer shared by
    several slots fits all their vectors at once."""
    missing = sorted(set(layout.moe_slots) - set(slot_vectors))
    assert not missing, f"no load vectors for MoE slots {missing}"
    return {
        layer: fit_weight_layer_per_chunk(
            np.concatenate([slot_vectors[slot] for slot in slots]),
            ep_size,
            num_redundant,
        )
        for layer, slots in layout.weight_layer_slots().items()
    }


def per_chunk_vectors(
    records: dict, aggregates: dict, num_experts: int, half, weights: dict
) -> dict:
    """{slot: [V, E]} for the per-chunk objective, over one half (None = all): every
    prefill group's chunks, then one vector per aggregate group scaled to
    AGGREGATE_GROUP_SHARE of the prefill chunk tokens; times the group weight (default 1)."""
    chunks, totals = {}, dict(aggregates)
    for name, (phase, rec) in records.items():
        if phase == "prefill":
            chunks[name] = (rec.moe_slots, prefill_chunks(rec, half))
        else:
            totals[name] = records_loads(rec, num_experts, half)
    assert chunks, "the per-chunk objective needs a --prefill group"
    chunk_tokens = sum(float(c.sum()) for _, c in chunks.values())
    vectors: dict = {}
    for name, (slots, c) in chunks.items():
        weight = weights.get(name, 1.0)
        if weight and len(c):
            for i, slot in enumerate(slots):
                vectors.setdefault(slot, []).append(weight * c[:, i].astype(np.float64))
    for name, loads in totals.items():
        weight = weights.get(name, 1.0)
        mass = sum(float(v.sum()) for v in loads.values())
        if not weight or not mass:
            continue
        scale = weight * AGGREGATE_GROUP_SHARE * chunk_tokens / mass
        for slot, v in loads.items():
            vectors.setdefault(slot, []).append(scale * v[None].astype(np.float64))
    return {slot: np.concatenate(v) for slot, v in vectors.items()}


def contiguous_placement(layout: Layout, ep_size: int) -> dict:
    per_rank = layout.num_experts // ep_size
    ranks = [list(range(r * per_rank, (r + 1) * per_rank)) for r in range(ep_size)]
    return {layer: ranks for layer in layout.weight_layer_slots()}


def physical_to_logical_map(
    layout: Layout, placement: dict, num_redundant: int
) -> np.ndarray:
    """[effective slots, E + R]: shared slots repeat their weight layer's row."""
    num_physical = layout.num_experts + num_redundant
    rows = np.tile(np.arange(num_physical) % layout.num_experts, (layout.num_slots, 1))
    for slot in layout.moe_slots:
        ranks = placement[layout.effective_to_physical[slot]]
        rows[slot] = [e for rank in ranks for e in rank]
    return rows


def check_physical_to_logical_map(
    layout: Layout, rows: np.ndarray, ep_size: int
) -> None:
    num_physical = rows.shape[1]
    assert rows.shape[0] == layout.num_slots and num_physical % ep_size == 0
    per_rank = num_physical // ep_size
    for slot in layout.moe_slots:
        row = rows[slot]
        assert set(row.tolist()) == set(range(layout.num_experts)), slot
        for r in range(ep_size):
            window = row[r * per_rank : (r + 1) * per_rank]
            assert len(set(window.tolist())) == per_rank, (slot, r)
    for slots in layout.weight_layer_slots().values():
        for slot in slots[1:]:
            assert (rows[slot] == rows[slots[0]]).all(), slot


# ---------------------------------------------------------------- inputs


class Records(NamedTuple):
    """Per-step routing of one (phase, traffic) group, in recording order."""

    moe_slots: tuple
    # prefill: [S, ns, E] counts, decode: [N, ns, K] ids
    data: np.ndarray
    # split half (0 calibration, 1 held-out) and request key per segment / row
    half: np.ndarray
    request: np.ndarray
    # prefill segment token counts, None for decode
    length: Optional[np.ndarray]


def _split_half(stem: str, rids: np.ndarray, index: np.ndarray) -> np.ndarray:
    halves = np.array([zlib.crc32(f"{stem}:{rid}".encode()) % 2 for rid in rids])
    return halves[index].astype(np.int8)


def read_prefill(paths: list) -> Records:
    parts = []
    for path in paths:
        z = np.load(path, allow_pickle=False)
        stem = Path(path).stem
        parts.append(
            (
                tuple(int(s) for s in z["moe_slots"]),
                z["seg_counts"],
                _split_half(stem, z["rids"], z["seg_rid"]),
                np.array([f"{stem}:{i}" for i in z["seg_rid"]]),
                z["seg_len"].astype(np.int64),
            )
        )
    return _concat(parts)


def read_decode(paths: list, drop_requests: Optional[str]) -> Records:
    parts = []
    drop = re.compile(drop_requests) if drop_requests else None
    for path in paths:
        z = np.load(path, allow_pickle=False)
        stem, rids = Path(path).stem, z["rids"]
        rid_index = z["dec_rid"]
        keep = (z["dec_j"] == 0) & (rid_index >= 0)
        if drop is not None:
            dropped = np.array([bool(drop.search(rid)) for rid in rids])
            keep &= ~dropped[np.maximum(rid_index, 0)]
        parts.append(
            (
                tuple(int(s) for s in z["moe_slots"]),
                z["dec_ids"][keep],
                _split_half(stem, rids, rid_index[keep]),
                np.array([f"{stem}:{i}" for i in rid_index[keep]]),
                None,
            )
        )
    return _concat(parts)


def _concat(parts: list) -> Records:
    slots = {p[0] for p in parts}
    assert len(slots) == 1, "recordings disagree on moe_slots"
    return Records(
        moe_slots=parts[0][0],
        data=np.concatenate([p[1] for p in parts]),
        half=np.concatenate([p[2] for p in parts]),
        request=np.concatenate([p[3] for p in parts]),
        length=None if parts[0][4] is None else np.concatenate([p[4] for p in parts]),
    )


def records_loads(records: Records, num_experts: int, half=None) -> dict:
    """{slot: [E] routed-token counts} over the given half (None = all)."""
    mask = np.ones(len(records.half), bool) if half is None else records.half == half
    data = records.data[mask]
    if records.length is not None:
        counts = data.sum(axis=0, dtype=np.int64)
    else:
        counts = np.stack(
            [
                np.bincount(data[:, i].ravel(), minlength=num_experts)
                for i in range(len(records.moe_slots))
            ]
        )
    return {slot: counts[i] for i, slot in enumerate(records.moe_slots)}


def read_loads(path: str) -> dict:
    """{array name: {slot: [E] counts}} from an aggregate-counts npz."""
    z = np.load(path, allow_pickle=False)
    slots = [int(s) for s in z["moe_slots"]]
    return {
        name: {slot: z[name][i] for i, slot in enumerate(slots)}
        for name in z.files
        if name != "moe_slots"
    }


# ---------------------------------------------------------------- evaluation


def _rank_holders(ranks: list, num_experts: int) -> list:
    holders = [[] for _ in range(num_experts)]
    for r, experts in enumerate(ranks):
        for e in experts:
            holders[e].append(r)
    return holders


def rank_token_loads(counts: np.ndarray, ranks: list) -> np.ndarray:
    """counts [S, E] -> routed tokens per rank [S, ep]; replicas split a count evenly."""
    loads = np.zeros((counts.shape[0], len(ranks)))
    for e, holders in enumerate(_rank_holders(ranks, counts.shape[1])):
        c = counts[:, e].astype(np.int64)
        base, extra = c // len(holders), c % len(holders)
        for j, r in enumerate(holders):
            loads[:, r] += base + (extra > j)
    return loads


def rank_distinct_experts(counts: np.ndarray, ranks: list) -> np.ndarray:
    """counts [S, E] -> distinct physical experts touched per rank [S, ep]."""
    touched = np.zeros((counts.shape[0], len(ranks)))
    for e, holders in enumerate(_rank_holders(ranks, counts.shape[1])):
        for j, r in enumerate(holders):
            touched[:, r] += counts[:, e] > j
    return touched


def _ratio(loads: list) -> float:
    """Sum over steps and slots of the busiest rank / of the rank mean."""
    peak = sum(float(x.max(axis=1).sum()) for x in loads)
    mean = sum(float(x.mean(axis=1).sum()) for x in loads)
    return peak / max(mean, 1e-12)


def _mean_peak(loads: list) -> float:
    """Busiest rank's load, averaged over steps and slots (absolute, so extra
    replicas that raise every rank's load show up)."""
    return float(np.mean([x.max(axis=1).mean() for x in loads]))


def prefill_chunks(records: Records, half) -> np.ndarray:
    """One half's segments (None = all) in recording order, packed into chunks of
    <= CHUNK_TOKENS; chunks under a quarter of that are dropped."""
    groups, current, tokens = [], [], 0
    selected = (
        np.ones(len(records.half), bool) if half is None else records.half == half
    )
    for i in np.flatnonzero(selected):
        n = int(records.length[i])
        if current and tokens + n > CHUNK_TOKENS:
            groups.append(current)
            current, tokens = [], 0
        current.append(i)
        tokens += n
    if current:
        groups.append(current)
    kept = [g for g in groups if records.length[g].sum() >= CHUNK_TOKENS // 4]
    return np.array([records.data[g].sum(axis=0, dtype=np.int64) for g in kept])


def decode_batches(
    records: Records, half: int, batch_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Synthetic decode steps: one held-out row from each of batch_size requests."""
    rows = np.flatnonzero(records.half == half)
    _, request_of_row = np.unique(records.request[rows], return_inverse=True)
    by_request = [rows[request_of_row == q] for q in range(request_of_row.max() + 1)]
    picks = np.empty((NUM_DECODE_BATCHES, batch_size), dtype=np.int64)
    for b in range(NUM_DECODE_BATCHES):
        requests = rng.choice(
            len(by_request), size=batch_size, replace=batch_size > len(by_request)
        )
        picks[b] = [by_request[q][rng.integers(len(by_request[q]))] for q in requests]
    return picks


def _step_counts(ids: np.ndarray, num_experts: int) -> np.ndarray:
    """ids [S, B, K] -> counts [S, E]."""
    steps = ids.shape[0]
    flat = (
        ids.reshape(steps, -1).astype(np.int64)
        + np.arange(steps)[:, None] * num_experts
    )
    return np.bincount(flat.ravel(), minlength=steps * num_experts).reshape(
        steps, num_experts
    )


def evaluate(
    layout: Layout,
    groups: dict,
    placements: dict,
    seed: int,
) -> dict:
    """Held-out imbalance per (group, metric) for each named placement."""
    out = {}
    for name, (phase, records) in groups.items():
        slot_layers = [layout.effective_to_physical[s] for s in records.moe_slots]
        if phase == "prefill":
            chunks = prefill_chunks(records, half=1)
            if len(chunks) == 0:
                continue
            out[f"{name} per-chunk tokens"] = {
                label: _ratio(
                    [
                        rank_token_loads(chunks[:, i], pl[layer])
                        for i, layer in enumerate(slot_layers)
                    ]
                )
                for label, pl in placements.items()
            }
            continue
        if not (records.half == 1).any():
            continue
        rng = np.random.default_rng(seed)
        for batch_size in DECODE_BATCH_SIZES:
            picks = decode_batches(records, 1, batch_size, rng)
            counts = [
                _step_counts(records.data[picks, i, :], layout.num_experts)
                for i in range(len(slot_layers))
            ]
            for metric, fn, reduce in (
                ("tokens", rank_token_loads, _ratio),
                ("distinct experts", rank_distinct_experts, _ratio),
                ("busiest-rank experts (abs)", rank_distinct_experts, _mean_peak),
            ):
                out[f"{name} B={batch_size} {metric}"] = {
                    label: reduce(
                        [fn(c, pl[layer]) for c, layer in zip(counts, slot_layers)]
                    )
                    for label, pl in placements.items()
                }
    return out


# ---------------------------------------------------------------- HBM


def hbm_cost(layout: Layout, ep_size: int, tp_size: int, num_redundant: int) -> dict:
    """Per-rank bytes for the routed experts and the expert-location tables."""
    moe_layers = len(layout.weight_layer_slots())
    assert tp_size % ep_size == 0, "the EP size must divide the TP size"
    tp_per_ep = tp_size // ep_size
    per_slot = layout.expert_bytes // tp_per_ep
    num_physical = layout.num_experts + num_redundant
    # Core keeps [slots, E, P] int64 candidates plus [slots, P] and [slots, E].
    tables = (
        8
        * layout.num_slots
        * (layout.num_experts * num_physical + num_physical + layout.num_experts)
    )
    return {
        "moe_weight_layers": moe_layers,
        "expert_bytes_per_rank_slot": per_slot,
        "slots_per_rank": num_physical // ep_size,
        "routed_expert_bytes": moe_layers * (num_physical // ep_size) * per_slot,
        "redundant_bytes": moe_layers * (num_redundant // ep_size) * per_slot,
        "expert_location_table_bytes": tables,
    }


# ---------------------------------------------------------------- CLI


def _named_paths(values: list) -> list:
    out = []
    for value in values or ():
        name, _, paths = value.partition("=")
        assert name and paths, f"expected NAME=path[,path...], got {value!r}"
        out.append((name, paths.split(",")))
    return out


def _parse_args(argv):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model-config", required=True, help="checkpoint config.json")
    p.add_argument("--ep-size", type=int, required=True)
    p.add_argument("--tp-size", type=int, default=None, help="default: ep size")
    p.add_argument("--num-redundant-experts", type=int, default=0)
    p.add_argument("--prefill", action="append", metavar="NAME=a.npz,b.npz")
    p.add_argument("--decode", action="append", metavar="NAME=a.npz,b.npz")
    p.add_argument("--loads", action="append", metavar="PREFIX=counts.npz")
    p.add_argument(
        "--drop-decode-requests",
        metavar="REGEX",
        help="skip decode rows of matching request ids (e.g. warmup repeats)",
    )
    p.add_argument(
        "--fit-on",
        choices=("all", "calibration"),
        default="all",
        help="data the written placement is fitted on (held-out numbers always "
        "come from a calibration-half fit)",
    )
    p.add_argument(
        "--objective",
        choices=("aggregate", "per-chunk"),
        default="aggregate",
        help="aggregate: balance each group's total load (joint vector LPT); "
        "per-chunk: balance every prefill chunk (see the module docstring)",
    )
    p.add_argument(
        "--group-weight",
        action="append",
        metavar="NAME=W",
        help="per-chunk objective: scale load group NAME (e.g. generic/prefill) by W",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def _load_groups(args, num_experts: int):
    """-> ({name: (phase, Records)}, {name: aggregate slot loads})."""
    records = {}
    for phase, specs in (("prefill", args.prefill), ("decode", args.decode)):
        for name, paths in _named_paths(specs):
            records[f"{name}/{phase}"] = (
                phase,
                read_prefill(paths)
                if phase == "prefill"
                else read_decode(paths, args.drop_decode_requests),
            )
    aggregates = {}
    for prefix, paths in _named_paths(args.loads):
        for path in paths:
            for name, loads in read_loads(path).items():
                aggregates[f"{prefix}/{name}"] = loads
    assert records or aggregates, "no routing input"
    return records, aggregates


def _group_weights(values: list, groups: dict) -> dict:
    out = {}
    for value in values or ():
        name, _, weight = value.partition("=")
        assert name in groups, f"--group-weight {name!r}: no such load group"
        out[name] = float(weight)
    return out


def main(argv=None) -> None:
    args = _parse_args(argv)
    layout = layout_from_config(json.loads(Path(args.model_config).read_text()))
    tp_size = args.tp_size or args.ep_size
    num_redundant = args.num_redundant_experts
    records, aggregates = _load_groups(args, layout.num_experts)
    weights = _group_weights(args.group_weight, {**records, **aggregates})
    assert not weights or args.objective == "per-chunk", (
        "--group-weight is per-chunk only"
    )

    def fit(half, objective):
        if objective == "per-chunk":
            vectors = per_chunk_vectors(
                records, aggregates, layout.num_experts, half, weights
            )
            return fit_placement_per_chunk(layout, vectors, args.ep_size, num_redundant)
        loads = {
            name: records_loads(rec, layout.num_experts, half)
            for name, (_, rec) in records.items()
        }
        return fit_placement(
            layout, {**loads, **aggregates}, args.ep_size, num_redundant
        )

    calibration_fit = fit(0, args.objective)
    placement = (
        calibration_fit if args.fit_on == "calibration" else fit(None, args.objective)
    )
    rows = physical_to_logical_map(layout, placement, num_redundant)
    check_physical_to_logical_map(layout, rows, args.ep_size)
    Path(args.output).write_text(json.dumps({"physical_to_logical_map": rows.tolist()}))

    compared = {"contiguous": contiguous_placement(layout, args.ep_size)}
    if args.objective != "aggregate":
        compared["aggregate"] = fit(0, "aggregate")
    compared["fitted"] = calibration_fit
    heldout = evaluate(layout, records, compared, args.seed)
    summary = {
        "ep_size": args.ep_size,
        "tp_size": tp_size,
        "num_redundant_experts": num_redundant,
        "load_groups": sorted({**records, **aggregates}),
        "fit_on": args.fit_on,
        "objective": args.objective,
        "group_weights": weights,
        "heldout": heldout,
        "hbm_per_rank": hbm_cost(layout, args.ep_size, tp_size, num_redundant),
    }
    Path(args.output).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=1)
    )
    _print_summary(summary, layout, args.output)


def _print_summary(summary: dict, layout: Layout, output: str) -> None:
    hbm = summary["hbm_per_rank"]
    e, t, r = summary["ep_size"], summary["tp_size"], summary["num_redundant_experts"]
    print(
        f"wrote {output}: EP{e} x TP{t // e}, R={r}, {hbm['slots_per_rank']} "
        f"physical experts per rank, {hbm['moe_weight_layers']} MoE weight layers "
        f"on {len(layout.moe_slots)} of {layout.num_slots} slots"
    )
    print(f"load groups: {', '.join(summary['load_groups'])}")
    if summary["heldout"]:
        print(
            "held-out, calibration-half fit (busiest rank / rank mean, except the "
            "absolute experts the busiest rank streams per slot and step):"
        )
        labels = list(next(iter(summary["heldout"].values())))
        widths = [max(8, len(label)) for label in labels]
        header = "".join(f" {lab:>{w}}" for lab, w in zip(labels, widths))
        print(f"  {'group / metric':<48}{header}")
        for key, v in summary["heldout"].items():
            cells = "".join(f" {v[lab]:>{w}.3f}" for lab, w in zip(labels, widths))
            print(f"  {key:<48}{cells}")
    gb = 1e9
    print(
        "HBM per rank: routed experts "
        f"{hbm['routed_expert_bytes'] / gb:.2f} GB "
        f"({hbm['slots_per_rank']} x {hbm['expert_bytes_per_rank_slot'] / 1e6:.1f} MB "
        f"x {hbm['moe_weight_layers']} layers), of which redundant "
        f"{hbm['redundant_bytes'] / gb:.2f} GB; expert-location tables "
        f"{hbm['expert_location_table_bytes'] / 1e6:.0f} MB"
    )


if __name__ == "__main__":
    sys.exit(main())
