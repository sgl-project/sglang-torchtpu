"""benchmark/tpu/glm_loop/ep_placement.py: the offline static EP balancer that writes
--init-expert-location files."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TOOL = Path(__file__).resolve().parents[4] / "benchmark/tpu/glm_loop/ep_placement.py"
_spec = importlib.util.spec_from_file_location("ep_placement", TOOL)
ep_placement = importlib.util.module_from_spec(_spec)
sys.modules["ep_placement"] = ep_placement
_spec.loader.exec_module(ep_placement)

NUM_EXPERTS, TOP_K = 32, 4
HIDDEN, INTER = 256, 128
# 3 prelude layers (2 dense), a 4-layer loop run twice, 2 coda layers:
# 9 checkpoint layers on 13 effective slots, slots 7..10 share layers 3..6.
CONFIG = {
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    "text_config": {
        "num_hidden_layers": 9,
        "loop_prelude_layers": 3,
        "loop_layers": 4,
        "loop_cycles": 2,
        "loop_coda_layers": 2,
        "mlp_layer_types": ["dense"] * 2 + ["sparse"] * 7,
        "n_routed_experts": NUM_EXPERTS,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
    },
}


def _skewed_profile(rng, num_experts=NUM_EXPERTS):
    return rng.permutation(np.geomspace(8.0, 1.0, num_experts))


def _write_recording(path, layout, rng, requests=24, steps=6):
    """One routing recording in the --prefill / --decode npz format."""
    slots = np.array(layout.moe_slots)
    # Each slot routes by its own skewed profile, so cycle twins differ.
    profiles = np.stack([_skewed_profile(rng) for _ in slots])
    probs = profiles / profiles.sum(axis=1, keepdims=True)

    def route(n):
        # Gumbel top-k: K distinct experts per token, drawn by the profile.
        keys = np.log(probs)[None] + rng.gumbel(size=(n, *probs.shape))
        return np.argsort(-keys, axis=-1)[..., :TOP_K].astype(np.uint8)

    seg_counts, seg_rid, seg_len = [], [], []
    dec_ids, dec_rid, dec_j = [], [], []
    for q in range(requests):
        tokens = route(1000)
        seg_counts.append(
            np.stack(
                [
                    np.bincount(tokens[:, i].ravel(), minlength=NUM_EXPERTS)
                    for i in range(len(slots))
                ]
            )
        )
        seg_rid.append(q)
        seg_len.append(1000)
        rows = route(steps)
        dec_ids.extend(rows)
        dec_rid.extend([q] * steps)
        dec_j.extend([0] * steps)
    np.savez(
        path,
        moe_slots=slots,
        rids=np.array([f"req-{q}" for q in range(requests)]),
        seg_counts=np.array(seg_counts, dtype=np.uint16),
        seg_rid=np.array(seg_rid, dtype=np.int32),
        seg_len=np.array(seg_len, dtype=np.int32),
        dec_ids=np.array(dec_ids, dtype=np.uint8),
        dec_rid=np.array(dec_rid, dtype=np.int32),
        dec_j=np.array(dec_j, dtype=np.int16),
    )


class TestEpPlacementTool(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = ep_placement.layout_from_config(CONFIG)
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.config_path = tmp / "config.json"
        cls.config_path.write_text(json.dumps(CONFIG))
        cls.recording = tmp / "rec.npz"
        _write_recording(cls.recording, cls.layout, np.random.default_rng(0))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, output, *extra):
        ep_placement.main(
            [
                "--model-config",
                str(self.config_path),
                "--prefill",
                f"t={self.recording}",
                "--decode",
                f"t={self.recording}",
                "--output",
                str(output),
                *extra,
            ]
        )
        return json.loads(Path(output).read_text())

    def test_written_map_is_core_placement_format(self):
        """The core loader passes every key as an init_by_mapping argument and
        routes alias slots by their own row, which must match the shared weights."""
        ep_size, redundant = 4, 4
        doc = self._run(
            Path(self.tmp.name) / "r4.json",
            "--ep-size",
            str(ep_size),
            "--num-redundant-experts",
            str(redundant),
        )
        self.assertEqual(list(doc), ["physical_to_logical_map"])
        rows = np.array(doc["physical_to_logical_map"])
        num_physical = NUM_EXPERTS + redundant
        self.assertEqual(rows.shape, (13, num_physical))
        trivial = np.arange(num_physical) % NUM_EXPERTS
        for dense_slot in (0, 1):
            self.assertEqual(rows[dense_slot].tolist(), trivial.tolist())
        for twin in range(7, 11):
            self.assertEqual(rows[twin].tolist(), rows[twin - 4].tolist())
        per_rank = num_physical // ep_size
        for slot in self.layout.moe_slots:
            self.assertEqual(set(rows[slot].tolist()), set(range(NUM_EXPERTS)))
            windows = rows[slot].reshape(ep_size, per_rank)
            # A replica on the rank that already holds the expert adds nothing.
            for window in windows:
                self.assertEqual(len(set(window.tolist())), per_rank)

    def test_output_is_deterministic(self):
        tmp = Path(self.tmp.name)
        first = self._run(tmp / "a.json", "--ep-size", "8")
        second = self._run(tmp / "b.json", "--ep-size", "8")
        self.assertEqual(first, second)
        self.assertEqual(
            (tmp / "a.summary.json").read_text(), (tmp / "b.summary.json").read_text()
        )

    def test_aggregate_counts_fit_like_the_records_they_sum(self):
        """--loads takes per-slot totals; they must give the placement that the
        per-step records give (decode counts one row per request per step)."""
        tmp = Path(self.tmp.name)
        from_records = self._run(tmp / "rec.json", "--ep-size", "8")
        z = np.load(self.recording)
        decode = z["dec_ids"][z["dec_j"] == 0]
        np.savez(
            tmp / "counts.npz",
            moe_slots=z["moe_slots"],
            prefill=z["seg_counts"].sum(axis=0, dtype=np.int64),
            decode=np.stack(
                [
                    np.bincount(decode[:, i].ravel(), minlength=NUM_EXPERTS)
                    for i in range(len(z["moe_slots"]))
                ]
            ),
        )
        ep_placement.main(
            [
                "--model-config",
                str(self.config_path),
                "--loads",
                f"t={tmp / 'counts.npz'}",
                "--ep-size",
                "8",
                "--output",
                str(tmp / "agg.json"),
            ]
        )
        self.assertEqual(json.loads((tmp / "agg.json").read_text()), from_records)

    def test_joint_fit_balances_each_twin_vector(self):
        """Twins route differently: the fit must balance both vectors, not their
        sum, which can hide a hot expert of one twin behind a cold one."""
        rng = np.random.default_rng(1)
        twins = np.stack([_skewed_profile(rng, 64), _skewed_profile(rng, 64)])
        ranks = ep_placement.fit_weight_layer(twins, ep_size=8, num_redundant=0)
        contiguous = [list(range(r * 8, (r + 1) * 8)) for r in range(8)]
        for vector in twins:
            fitted = ep_placement.rank_token_loads(vector[None] * 1000, ranks)
            baseline = ep_placement.rank_token_loads(vector[None] * 1000, contiguous)
            self.assertLess(fitted.max() / fitted.mean(), 1.05)
            self.assertGreater(baseline.max() / baseline.mean(), 1.2)

    def test_per_chunk_objective_splits_experts_hot_in_the_same_chunks(self):
        """Each request's chunks share a hot set (document locality) while the sum
        over requests is flat: the per-chunk fit must put each hot set on distinct
        ranks, which an aggregate fit cannot see (it stacks them by expert id here)."""
        ep_size, topics, tokens = 4, 4, 8192
        hot = [list(range(t, 16, topics)) for t in range(topics)]
        slots = np.array(self.layout.moe_slots)
        seg_counts = []
        for q in range(2 * topics):
            counts = np.full(NUM_EXPERTS, 300)
            counts[hot[q % topics]] = (tokens * TOP_K - 300 * (NUM_EXPERTS - 4)) // 4
            seg_counts.append(np.tile(counts, (len(slots), 1)))
        tmp = Path(self.tmp.name)
        np.savez(
            tmp / "topics.npz",
            moe_slots=slots,
            rids=np.array([f"req-{q}" for q in range(2 * topics)]),
            seg_counts=np.array(seg_counts, dtype=np.uint16),
            seg_rid=np.arange(2 * topics, dtype=np.int32),
            seg_len=np.full(2 * topics, tokens, dtype=np.int32),
        )

        def ranks_of_hot_sets(objective):
            out = tmp / f"topics-{objective}.json"
            ep_placement.main(
                [
                    "--model-config",
                    str(self.config_path),
                    "--prefill",
                    f"t={tmp / 'topics.npz'}",
                    "--ep-size",
                    str(ep_size),
                    "--objective",
                    objective,
                    "--output",
                    str(out),
                ]
            )
            rows = np.array(json.loads(out.read_text())["physical_to_logical_map"])
            rank_of = np.empty((len(rows), NUM_EXPERTS), dtype=int)
            per_rank = NUM_EXPERTS // ep_size
            for p in range(NUM_EXPERTS):
                rank_of[np.arange(len(rows)), rows[:, p]] = p // per_rank
            return [[set(rank_of[s, h]) for h in hot] for s in slots]

        for slot_sets in ranks_of_hot_sets("per-chunk"):
            self.assertEqual([len(s) for s in slot_sets], [4] * topics)
        for slot_sets in ranks_of_hot_sets("aggregate"):
            self.assertEqual([len(s) for s in slot_sets], [1] * topics)

    def test_redundant_hbm_does_not_depend_on_the_ep_split(self):
        """Each replica adds one expert per weight layer, spread over all TP x EP
        ranks: R x expert bytes x layers / tp, whatever EP_e x TP_t is."""
        expert = 3 * HIDDEN * INTER + 4 * 3 * 2 * 1
        for ep_size in (4, 8, 16):
            cost = ep_placement.hbm_cost(
                self.layout, ep_size=ep_size, tp_size=16, num_redundant=16
            )
            self.assertEqual(cost["redundant_bytes"], 16 * expert * 7 // 16)


if __name__ == "__main__":
    unittest.main()
