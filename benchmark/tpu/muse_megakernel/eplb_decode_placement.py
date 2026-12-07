"""Static expert placement for the Muse Spark EP megakernel from decode routing logs.

eplb_placement.py balances counts of the SP prefill program's routing. Decode routes
differently: on AgentX c22, the top-16 experts of prefill and decode share only 2 to 9 per
layer. This tool reads per-step decode routing instead, so it can balance the cost that the
EP decode step pays.

Input: route_<k>.npz files, each holding ``log`` int32 [1 + NS, L, E]. ``log[0, 0, 0]`` counts
the steps seen, and step s sits at ``log[1 + s % NS]`` as the slots routed to each expert per
layer. A debug build of the EP gather arm dumps them; the tool reads any source of that shape.
Overlapping dumps are deduplicated by step number.

A rank's per-layer cost follows the distinct experts it streams in a step, and the step waits
on the busiest rank. Per layer:
  1. LPT: assign experts by their chance of being active in a step, largest first, each to the
     rank with the least expected load that still has a free slot.
  2. Local search: swap experts between ranks while the summed busiest-rank load over the
     logged steps drops. This uses co-activation, which per-expert rates cannot see.
The report scores both on the second half of the steps, built from the first half. The written
placement is built from all steps.

    python benchmark/tpu/muse_megakernel/eplb_decode_placement.py LOG_DIR --out placement.json \\
        [--ranks 8] [--iters 3000] [--baseline placement_prefill.json]
"""

import argparse
import glob
import json
import os

import numpy as np


def load_steps(log_dir: str) -> np.ndarray:
    """[S, L, E] int32 routed slots per step, layer and expert (unique steps, in order)."""
    files = sorted(glob.glob(os.path.join(log_dir, "route_*.npz")))
    if not files:
        raise SystemExit(f"no route_*.npz under {log_dir}")
    steps: dict[int, np.ndarray] = {}
    for f in files:
        log = np.load(f)["log"]
        n, ns = int(log[0, 0, 0]), log.shape[0] - 1
        for s in range(max(0, n - ns), n):
            steps.setdefault(s, log[1 + s % ns])
    return np.stack([steps[s] for s in sorted(steps)])


def lpt(weight: np.ndarray, ranks: int) -> np.ndarray:
    """[L, E] expected per-step cost -> [L, E] rank of each expert, E / ranks per rank."""
    n_layers, n_experts = weight.shape
    per = n_experts // ranks
    rank = np.zeros((n_layers, n_experts), np.int64)
    for layer in range(n_layers):
        load, room = np.zeros(ranks), np.full(ranks, per)
        for e in np.argsort(-weight[layer], kind="stable"):
            free = np.where(room > 0)[0]
            r = free[np.argmin(load[free])]
            rank[layer, e] = r
            load[r] += weight[layer, e]
            room[r] -= 1
    return rank


def local_search(
    active: np.ndarray, rank: np.ndarray, ranks: int, iters: int, seed: int = 0
) -> np.ndarray:
    """Random expert swaps across ranks, kept while sum over steps of max-rank load drops.

    active: [S, L, E] 0/1 (expert e streamed on layer l in step s)."""
    rng = np.random.default_rng(seed)
    rank = rank.copy()
    _, n_layers, n_experts = active.shape
    for layer in range(n_layers):
        act = active[:, layer, :].astype(np.float32)
        load = np.stack([(act * (rank[layer] == r)).sum(1) for r in range(ranks)], 1)
        best = load.max(1).sum()
        for _ in range(iters):
            a, b = rng.integers(0, n_experts, 2)
            ra, rb = rank[layer, a], rank[layer, b]
            if ra == rb:
                continue
            d = act[:, b] - act[:, a]
            load[:, ra] += d
            load[:, rb] -= d
            score = load.max(1).sum()
            if score < best:
                best = score
                rank[layer, a], rank[layer, b] = rb, ra
            else:
                load[:, ra] -= d
                load[:, rb] += d
    return rank


def busiest(active: np.ndarray, rank: np.ndarray, ranks: int) -> tuple[float, float]:
    """Mean over steps of (sum over layers of the busiest rank's, the mean rank's) experts."""
    per = np.stack([(active * (rank[None] == r)).sum(-1) for r in range(ranks)], -1)
    return float(per.max(-1).sum(1).mean()), float(per.mean(-1).sum(1).mean())


def to_rank(placement: list, n_experts: int, ranks: int) -> np.ndarray:
    """A placement JSON's slot -> expert rows -> [L, E] rank of each expert."""
    rank = np.empty((len(placement), n_experts), np.int64)
    for layer, row in enumerate(placement):
        rank[layer, np.asarray(row)] = np.arange(n_experts) // (n_experts // ranks)
    return rank


def to_placement(rank: np.ndarray, ranks: int) -> list:
    """[L, E] rank of each expert -> slot -> expert rows (each rank's experts ascending)."""
    return [
        [int(e) for r in range(ranks) for e in np.where(rank[layer] == r)[0]]
        for layer in range(rank.shape[0])
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--iters", type=int, default=3000, help="swap attempts per layer")
    p.add_argument("--baseline", help="a placement JSON to score against")
    args = p.parse_args()

    steps = load_steps(args.log_dir)
    active = steps > 0
    n_steps, n_layers, n_experts = steps.shape
    print(f"{n_steps} decode steps, {n_layers} layers, {n_experts} experts")

    train, test = active[: n_steps // 2], active[n_steps // 2 :]
    rank_lpt = lpt(train.mean(0), args.ranks)
    rank_ls = local_search(train, rank_lpt, args.ranks, args.iters)
    contiguous = np.tile(
        np.arange(n_experts) // (n_experts // args.ranks), (n_layers, 1)
    )
    arms = {
        "checkpoint order": contiguous,
        "LPT": rank_lpt,
        "LPT + local search": rank_ls,
    }
    if args.baseline:
        with open(args.baseline) as f:
            arms["baseline"] = to_rank(json.load(f)["placement"], n_experts, args.ranks)
    print("held-out half: busiest rank's experts per step (summed over layers)")
    for name, rank in arms.items():
        hi, mean = busiest(test, rank, args.ranks)
        print(
            f"  {name:20s} {hi:8.1f}  (mean rank {mean:.1f}, max / mean {hi / mean:.3f})"
        )

    rank = local_search(active, lpt(active.mean(0), args.ranks), args.ranks, args.iters)
    with open(args.out, "w") as f:
        json.dump(
            {"placement": to_placement(rank, args.ranks), "source": args.log_dir}, f
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
