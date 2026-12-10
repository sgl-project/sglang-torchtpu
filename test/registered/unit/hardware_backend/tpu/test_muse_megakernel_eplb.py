"""Online EPLB of the Muse EP megakernel: plans, transfer schedule and the device programs'
bodies on 8 host devices (host-only; needs jax)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.megakernels.muse_megakernel.common import eplb as E

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

TP, EL, SLOTS = 8, 4, 2
N_EXPERTS = TP * EL


def _skewed_active(rng, steps: int, n_experts: int, hot: list[int]) -> np.ndarray:
    """[steps, E] 0/1: the hot experts nearly always active, the rest at 20%."""
    p = np.full(n_experts, 0.2)
    p[hot] = 0.95
    return rng.random((steps, n_experts)) < p


class TestPlans(CustomTestCase):
    def test_swaps_spread_hot_experts(self):
        rng = np.random.default_rng(0)
        act = _skewed_active(rng, 512, N_EXPERTS, hot=[0, 1, 2, 3])  # all on rank 0
        swaps = E.plan_swaps(act, EL, TP, max_swaps=8)
        self.assertTrue(swaps)
        slots = [s for xy in swaps for s in xy]
        self.assertEqual(len(slots), len(set(slots)))  # each slot in one swap
        self.assertTrue(all(x // EL != y // EL for x, y in swaps))
        before = E.busiest_sum(act, EL, TP)
        after = E.busiest_sum(E.apply_swaps(act, swaps), EL, TP)
        self.assertLess(after, before)

    def test_replicas_off_owner_and_unique(self):
        rng = np.random.default_rng(2)
        act = _skewed_active(rng, 512, N_EXPERTS, hot=[0, 5, 9, 13])
        held = E.plan_replicas(act.mean(0), EL, TP, SLOTS)
        flat = [e for g in held for e in g if e >= 0]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertTrue(
            all(e // EL != h for h, g in enumerate(held) for e in g if e >= 0)
        )
        self.assertIn(0, flat)

    def test_joint_objective_balances_prefill(self):
        """With a prefill term, swaps spread the prefill-hot experts off their rank while decode
        (here balanced) stays within the swap threshold of where it was."""
        rng = np.random.default_rng(6)
        act = rng.random((512, N_EXPERTS)) < 0.3
        tok = np.full(N_EXPERTS, 200.0)
        tok[:EL] = 1200.0  # rank 0 holds the prefill-hot experts
        rank_cost = lambda t: max(
            E.pf_rank_cost(t[r * EL : (r + 1) * EL]) for r in range(TP)
        )
        swaps = E.plan_swaps(act, EL, TP, max_swaps=8, tok=tok, lam=1.0)
        t2 = tok.copy()
        for x, y in swaps:
            t2[[x, y]] = t2[[y, x]]
        self.assertLess(rank_cost(t2), 0.7 * rank_cost(tok))
        self.assertLessEqual(
            E.busiest_sum(E.apply_swaps(act, swaps), EL, TP),
            1.02 * E.busiest_sum(act, EL, TP),
        )
        self.assertEqual(
            E.plan_swaps(act, EL, TP, max_swaps=8, tok=tok, lam=0.0),
            E.plan_swaps(act, EL, TP, max_swaps=8),
        )

    def test_held_replicas_stay_put(self):
        """A replica still among the hottest keeps its (holder, slot): no weight reload."""
        rng = np.random.default_rng(5)
        act = _skewed_active(rng, 512, N_EXPERTS, hot=[0, 5, 9, 13])
        first = E.plan_replicas(act.mean(0), EL, TP, SLOTS)
        rate = act.mean(0) * rng.uniform(
            0.9, 1.1, N_EXPERTS
        )  # same hot set, reshuffled
        again = E.plan_replicas(rate, EL, TP, SLOTS, prev=first)
        for e in (0, 5, 9, 13):
            where = [
                (h, j) for h, g in enumerate(first) for j, x in enumerate(g) if x == e
            ]
            self.assertTrue(where)
            h, j = where[0]
            self.assertEqual(again[h][j], e)


def _mesh():
    return Mesh(np.array(jax.devices()[:TP]), ("model",))


def _run_moves(
    weights: np.ndarray, gtabs, wtabs, stacked: bool, n_buf: int
) -> np.ndarray:
    """gather_body then write_body over TP host devices, as the server runs one layer.
    weights [TP, (n,) EL + SLOTS, D]; one table pair per rank. The ref is passed 4 times (the
    programs take w13, s13, w2, s2)."""
    gather, write = E.gather_body(TP, stacked, n_buf), E.write_body(stacked)

    def step(gt, wt, w):
        refs = (w[0],) * 4
        bufs = gather(gt[0], *refs)
        return write(wt[0], *bufs, *refs)[0][None]

    f = jax.jit(
        jax.shard_map(
            step,
            mesh=_mesh(),
            in_specs=(P("model"),) * 3,
            out_specs=P("model"),
            check_vma=False,
        )
    )
    return np.asarray(
        f(
            jnp.asarray(np.stack(gtabs)),
            jnp.asarray(np.stack(wtabs)),
            jnp.asarray(weights),
        )
    )


class TestTransfers(CustomTestCase):
    def _check(self, stacked: bool):
        rng = np.random.default_rng(3)
        n_layers = 3 if stacked else 1
        layers = tuple(range(n_layers))
        perm = np.tile(np.arange(N_EXPERTS), (n_layers, 1))
        replica = np.full((n_layers, TP, SLOTS), -1, np.int64)
        # each expert slot holds its checkpoint expert id (+ 1000 * layer) in every lane
        w = np.zeros((TP, n_layers, EL + SLOTS, 8), np.float32)
        for r in range(TP):
            for li in layers:
                w[r, li, :EL] = (1000 * li + r * EL + np.arange(EL))[:, None]
                w[r, li, EL:] = w[r, li, 0]
        rounds, n_buf = 8 + TP * SLOTS, 8 + SLOTS
        moved = 0
        for _ in range(3):  # successive rebalances on top of each other
            plans = {}
            for li in layers:
                hot = list(rng.choice(N_EXPERTS, 5, replace=False))
                # checkpoint ids -> the current slot space
                act = _skewed_active(rng, 256, N_EXPERTS, hot)[:, perm[li]]
                plans[li] = E.plan_layer(act, EL, TP, max_swaps=8, slots=SLOTS)
            perm, replica, moves, n = E.plan_transfers(
                plans=plans, perm=perm, replica=replica, el=EL, tp=TP
            )
            moved += n
            for li in layers:
                if not moves[li].sends:
                    continue
                tabs = [
                    E.move_tables(
                        mv=moves[li],
                        rank=r,
                        layer=li if stacked else 0,
                        rounds=rounds,
                        n_buf=n_buf,
                    )
                    for r in range(TP)
                ]
                src = w if stacked else w[:, li]
                out = _run_moves(
                    src, [g for g, _ in tabs], [t for _, t in tabs], stacked, n_buf
                )
                if stacked:
                    w = out
                else:
                    w[:, li] = out
            for li in layers:
                for r in range(TP):
                    own = w[r, li, :EL, 0] - 1000 * li
                    np.testing.assert_array_equal(own, perm[li, r * EL : (r + 1) * EL])
                    for j in range(SLOTS):
                        if replica[li, r, j] >= 0:
                            self.assertEqual(
                                w[r, li, EL + j, 0] - 1000 * li, replica[li, r, j]
                            )

        self.assertGreater(moved, 0)

    def test_replica_of_expert_swapped_away(self):
        """A rank swaps an expert away and holds its replica in the same rebalance: the replica
        is read from the rank's own old slot."""
        w = np.zeros((TP, EL + SLOTS, 8), np.float32)
        for r in range(TP):
            w[r, :EL] = (r * EL + np.arange(EL))[:, None]
            w[r, EL:] = w[r, 0]
        perm = np.arange(N_EXPERTS)[None]
        replica = np.full((1, TP, SLOTS), -1, np.int64)
        x, y = 3, EL + 1  # expert 3 (rank 0, slot 3) <-> expert EL + 1 (rank 1, slot 1)
        held = [[-1] * SLOTS for _ in range(TP)]
        held[0][0] = y  # rank 0 keeps a replica of expert 3, now at slot y on rank 1
        plan = E.LayerPlan(swaps=[(x, y)], held=held)
        perm, replica, moves, _ = E.plan_transfers(
            plans={0: plan}, perm=perm, replica=replica, el=EL, tp=TP
        )
        n_buf = 8 + SLOTS
        tabs = [
            E.move_tables(
                mv=moves[0], rank=r, layer=0, rounds=8 + TP * SLOTS, n_buf=n_buf
            )
            for r in range(TP)
        ]
        out = _run_moves(w, [g for g, _ in tabs], [t for _, t in tabs], False, n_buf)
        self.assertEqual(out[0, x, 0], y)
        self.assertEqual(out[1, y - EL, 0], x)
        self.assertEqual(out[0, EL, 0], x)  # rank 0's replica slot 0

    def test_per_layer_unit(self):
        self._check(stacked=False)

    def test_stacked_unit(self):
        self._check(stacked=True)


class TestTables(CustomTestCase):
    def test_router_bias_follow_experts(self):
        rng = np.random.default_rng(4)
        n_layers, H, n_cols = 2, 160, 128
        old = np.stack([rng.permutation(N_EXPERTS) for _ in range(n_layers)])
        new = old.copy()
        new[0, [1, 9]] = new[0, [9, 1]]
        plans = {0: E.LayerPlan(swaps=[(1, 9)], held=[[3, -1]] + [[-1, -1]] * 7)}
        colidx, reprow = E.table_inputs(
            old_perm=old, perm=new, plans=plans, n_cols=n_cols
        )
        router = rng.standard_normal((n_layers, H, n_cols)).astype(np.float32)
        smalls = rng.standard_normal((n_layers, 16, H)).astype(np.float32)
        body = E.table_body(bias_row=5, rep_row=14, lanes=E.REPLICA_LANES)
        s2, r2 = jax.jit(body)(
            jnp.asarray(colidx),
            jnp.asarray(reprow),
            jnp.asarray(smalls),
            jnp.asarray(router),
        )
        s2, r2 = np.asarray(s2), np.asarray(r2)
        for li in range(n_layers):
            for s in range(
                N_EXPERTS
            ):  # the column of slot s scores checkpoint expert new[s]
                c = int(np.where(old[li] == new[li, s])[0][0])
                np.testing.assert_array_equal(r2[li, :, s], router[li, :, c])
                self.assertEqual(s2[li, 5, s], smalls[li, 5, c])
        self.assertEqual(s2[0, 14, 0], 3.0)
        self.assertEqual(s2[0, 14, 1], -1.0)
        np.testing.assert_array_equal(s2[1, 14, :128], -1.0)
        np.testing.assert_array_equal(s2[:, 0], smalls[:, 0])


if __name__ == "__main__":
    unittest.main()
