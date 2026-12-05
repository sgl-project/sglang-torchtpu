"""Hot-expert replica table for the Muse Spark EP megakernel from decode routing logs.

The EP gather arm can hold `slots` copies of other ranks' experts per rank per layer
(SGLANG_TPU_MUSE_MK_EP_REPLICAS, muse_megakernel_v2/common/ep_replicas.py). Each step, an
active replicated expert moves from its owner to its holder while the owner has at least two
more active experts than the holder (decode/spep/gather.py _replica_moves, in table order).

The table names expert slots, so it is built on top of a placement (eplb_decode_placement.py):
per layer, the hottest experts by step-active rate first, each onto the rank with the least
expected load that has a free slot. The report scores the table on the second half of the
steps with the kernel's rule, built from the first half; the written table uses all steps.

    python benchmark/tpu/muse_megakernel/eplb_decode_replicas.py LOG_DIR PLACEMENT_JSON \\
        --slots 2 --out replicas.json [--ranks 8] [--skip-layers 0,61]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eplb_decode_placement import load_steps  # noqa: E402


def replica_table(
    rate: np.ndarray, rank: np.ndarray, ranks: int, slots: int
) -> list[tuple[int, int, int]]:
    """[(slot, owner, holder)]: hottest first, each onto the lightest other rank with room."""
    load = np.bincount(rank, weights=rate, minlength=ranks).astype(float)
    free = np.full(ranks, slots)
    reps = []
    for e in np.argsort(-rate):
        if len(reps) == slots * ranks:
            break
        owner = rank[e]
        cand = [h for h in range(ranks) if h != owner and free[h] > 0]
        if not cand:
            continue
        holder = min(cand, key=lambda r: load[r])
        reps.append((int(e), int(owner), int(holder)))
        free[holder] -= 1
        # the step's choice splits the expert's load between the two
        load[owner] -= rate[e] / 2
        load[holder] += rate[e] / 2
    return reps


def busiest(active: np.ndarray, rank: np.ndarray, ranks: int, reps: list) -> np.ndarray:
    """[steps] busiest rank's distinct experts after the kernel's replica moves."""
    cnt = np.stack([(active & (rank == r)).sum(1) for r in range(ranks)], 1)
    for e, owner, holder in sorted(reps, key=lambda x: x[2]):  # kernel order: by holder
        move = active[:, e] & (cnt[:, owner] - cnt[:, holder] >= 2)
        cnt[:, owner] -= move
        cnt[:, holder] += move
    return cnt.max(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log_dir")
    p.add_argument("placement", help="the placement JSON the table's slots refer to")
    p.add_argument("--slots", type=int, default=2, help="replica slots per rank")
    p.add_argument("--out", required=True)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument(
        "--skip-layers", default="0,61", help="layers without replicas (fp8 experts)"
    )
    args = p.parse_args()

    with open(args.placement) as f:
        placement = np.asarray(json.load(f)["placement"])  # [L, slot] -> expert
    skip = {int(x) for x in args.skip_layers.split(",") if x}
    steps = load_steps(args.log_dir)
    n_steps, n_layers, n_experts = steps.shape
    # route logs carry checkpoint expert ids: columns into slot space
    active = np.stack(
        [(steps[:, layer] > 0)[:, placement[layer]] for layer in range(n_layers)], 1
    )
    rank = np.arange(n_experts) // (n_experts // args.ranks)  # slot s on rank s // el
    train, test = active[: n_steps // 2], active[n_steps // 2 :]
    base = new = 0.0
    for layer in range(n_layers):
        none = busiest(test[:, layer], rank, args.ranks, []).mean()
        base += none
        if layer in skip:
            new += none
            continue
        reps = replica_table(train[:, layer].mean(0), rank, args.ranks, args.slots)
        new += busiest(test[:, layer], rank, args.ranks, reps).mean()
    print(
        f"{n_steps} decode steps; held-out busiest rank's experts per step (summed over "
        f"layers): placement {base:.1f}, + x{args.slots} replicas {new:.1f} "
        f"({new / base - 1:+.1%})"
    )

    layers = []
    for layer in range(n_layers):
        if layer in skip:
            layers.append([])
            continue
        held = [[] for _ in range(args.ranks)]
        for e, _, holder in replica_table(
            active[:, layer].mean(0), rank, args.ranks, args.slots
        ):
            held[holder].append(e)
        layers.append([g + [-1] * (args.slots - len(g)) for g in held])
    with open(args.out, "w") as f:
        json.dump({"slots": args.slots, "layers": layers, "source": args.log_dir}, f)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
