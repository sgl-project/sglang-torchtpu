"""SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED: the SparseCore writer's rolled lane loop
starts lane i's write right after its own read-modify-write, instead of after
every lane's read. That is only equal to the unrolled writer when no two slots of
a call write one pair row. This pins that precondition on the plan the writer
consumes (`swa_publish_plan` -> `_sc_pack_rows`), for every record layout where
lanes could share a row: both parities, both halves of a pair, consecutive runs
with even and odd starts, several requests' rows, records the publish drops, and
duplicate records (outside the contract; a duplicate must still not add a second
writer). Also: the flag's gate and engagement line. The kernel itself is checked
bitwise against the unrolled writer and the native publish on TPU (on-device A/B).
Runs on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest

import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels import paged_swa

PAGES, PAGE, LANES, CORES = 72, 64, 16, 32
CAP = PAGES * PAGE


def _layouts():
    rng = np.random.default_rng(7)
    starts = rng.choice(np.arange(PAGE, CAP - 2, 2), 8, replace=False)
    layouts = {
        "random6": rng.choice(np.arange(PAGE, CAP), 6, replace=False),
        "even_only": rng.choice(np.arange(PAGE, CAP, 2), 16, replace=False),
        "odd_only": rng.choice(np.arange(PAGE + 1, CAP, 2), 16, replace=False),
        "both_halves": np.concatenate([starts, starts + 1]),
        "run_even_start": np.arange(PAGE, PAGE + 128),
        "run_odd_start": np.arange(PAGE + 1, PAGE + 129),
        "requests": np.concatenate(
            [np.arange(s, s + 6) for s in (130, 641, 1999, 3001)]
        ),
        "dropped": np.array([-1, 5, 0, CAP + 7, PAGE + 3, PAGE + 4, PAGE + 9]),
        "duplicates": np.array([PAGE + 2, PAGE + 2, PAGE + 3, PAGE + 3, PAGE + 11]),
        # 17 records from an odd start: slot 16's odd token pairs with slot 15's
        # even one, so writer block 1 holds only a consumed half (writes nothing).
        "dead_tail_block": np.arange(PAGE + 1, PAGE + 18),
    }
    return {k: rng.permutation(v).astype(np.int32) for k, v in layouts.items()}


class SwaScPackRolledTest(CustomTestCase):
    def test_every_pair_row_has_at_most_one_writer(self):
        pages = jnp.zeros((PAGES, PAGE, 512), jnp.bfloat16)
        for name, records in _layouts().items():
            for plan in paged_swa.swa_publish_plan(pages, jnp.asarray(records)):
                destinations, _, low, high = paged_swa._sc_pack_rows(plan, LANES, CORES)
                dst = np.asarray(destinations)
                # The rolled body's `active` gate: a block's first low row is >= 0
                # exactly when some lane of it writes, and then every lane gathers
                # a real row.
                for b, block in enumerate(dst.reshape(-1, LANES)):
                    lows = np.asarray(low)[b * LANES : (b + 1) * LANES]
                    highs = np.asarray(high)[b * LANES : (b + 1) * LANES]
                    self.assertEqual(bool(lows[0] >= 0), bool((block >= 0).any()), name)
                    if lows[0] >= 0:
                        for rows in (lows, highs):
                            self.assertTrue(
                                ((rows >= 0) & (rows < len(records))).all(), name
                            )
                written = dst[dst >= 0]
                self.assertEqual(len(written), len(set(written.tolist())), name)
                # Per writer block (one lane vector) too, which is what the rolled
                # loop's per-lane write order could otherwise observe.
                for block in dst.reshape(-1, LANES):
                    live = block[block >= 0]
                    self.assertEqual(len(live), len(set(live.tolist())), name)
                # Every valid record's pair row is written exactly once.
                valid = records[(records >= PAGE) & (records < CAP)]
                self.assertEqual(
                    set(written.tolist()), set((valid // 2).tolist()), name
                )

    def test_two_banks(self):
        pages = (
            jnp.zeros((PAGES, PAGE, 512), jnp.bfloat16),
            jnp.zeros((PAGES - 3, PAGE, 512), jnp.bfloat16),
        )
        for records in (
            np.arange(CAP - 40, CAP + 40, dtype=np.int32),
            # Every record in bank 0: bank 1 writes nothing (all blocks inactive).
            np.arange(PAGE, PAGE + 24, dtype=np.int32),
        ):
            plans = paged_swa.swa_publish_plan(pages, jnp.asarray(records))
            for plan in plans:
                dst, _, low, _ = paged_swa._sc_pack_rows(plan, LANES, CORES)
                dst = np.asarray(dst)
                written = dst[dst >= 0]
                self.assertEqual(len(written), len(set(written.tolist())))
                if not len(written):
                    self.assertTrue((np.asarray(low) == -1).all())

    def test_flag_gate_and_engagement_line(self):
        paged_swa._SC_PACK_ROLLED_LOGGED.clear()
        flag = tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED
        with flag.override(False):
            self.assertFalse(paged_swa._sc_pack_rolled(512))
        with flag.override(True):
            with self.assertLogs(paged_swa.__name__, "INFO") as logs:
                self.assertTrue(paged_swa._sc_pack_rolled(512))
                self.assertTrue(paged_swa._sc_pack_rolled(512))
        self.assertEqual(len(logs.output), 1)  # once per slot count
        self.assertIn("site=swa_sc_pack_rolled used=True slots=512", logs.output[0])


if __name__ == "__main__":
    unittest.main()
