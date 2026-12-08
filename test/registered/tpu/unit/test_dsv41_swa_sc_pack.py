"""SGLANG_TPU_DSV41_SWA_SC_PACK: the SparseCore writer's gather + pack plan.

The writer gathers each written slot's low and high value rows by the indices
`paged_swa._sc_pack_rows` plans, packs ``low | high << 16`` and applies the
slot's BF16-half mask. That arithmetic is simulated here in plain JAX and must
reproduce `_planned_prepare`'s words on every slot that writes, so the SC path
writes the same words as the TensorCore path (an on-device A/B checks the kernel
itself bitwise on TPU). Runs on CPU.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels import paged_swa

PAGES, PAGE, LANES, CORES = 9, 64, 16, 4


def _plans(records, banks=1):
    """One plan per bank (two unequal banks when banks=2)."""
    if banks == 1:
        pages = jnp.zeros((PAGES, PAGE, 512), jnp.bfloat16)
    else:
        pages = (
            jnp.zeros((PAGES, PAGE, 512), jnp.bfloat16),
            jnp.zeros((PAGES - 3, PAGE, 512), jnp.bfloat16),
        )
    return paged_swa.swa_publish_plan(pages, jnp.asarray(records, jnp.int32))


def _values(rows, seed):
    bits = np.random.default_rng(seed).integers(0, 1 << 16, (rows, 512), np.uint16)
    bits[0, :4] = (0x7FC1, 0xFFA3, 0x0001, 0x8000)  # NaN payloads, denormal, -0
    return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)


def _sc_words(plan, values):
    """What the SC writer computes per slot: gathered rows packed and masked."""
    destinations, masks, low, high = paged_swa._sc_pack_rows(plan, LANES, CORES)
    wide = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.int32)
    safe = lambda rows: jnp.maximum(rows, 0)  # -1 rows: a block that writes nothing
    words = wide[safe(low)] | (wide[safe(high)] << 16)
    return destinations, masks, low, words & masks[:, None]


def _reference(plan, values):
    destinations, masks, words = paged_swa._planned_prepare(
        plan, values, lanes_cores=LANES * CORES
    )
    return destinations, masks[:, 0], words


class SwaScPackPlanTest(CustomTestCase):
    def _check(self, records, seed=0, banks=1):
        values = _values(len(records), seed)
        for plan in _plans(records, banks):
            self._check_bank(plan, values)

    def _check_bank(self, plan, values):
        rows = values.shape[0]
        dst, masks, low, words = _sc_words(plan, values)
        _, _, low_rows, high_rows = paged_swa._sc_pack_rows(plan, LANES, CORES)
        ref_dst, ref_masks, ref_words = _reference(plan, values)
        np.testing.assert_array_equal(dst, ref_dst)
        np.testing.assert_array_equal(masks, ref_masks)
        written = np.asarray(dst) >= 0
        # Same words in every row the writer writes (masked halves included).
        np.testing.assert_array_equal(
            np.asarray(words)[written],
            (np.asarray(ref_words) & np.asarray(ref_masks)[:, None])[written],
        )
        # A block with a write gathers real rows in every lane; others skip.
        blocks = written.reshape(-1, LANES).any(axis=1)
        low_blocks = np.asarray(low).reshape(-1, LANES)
        high_blocks = np.asarray(high_rows).reshape(-1, LANES)
        self.assertTrue((low_blocks[blocks] >= 0).all())
        self.assertTrue((low_blocks[~blocks] == -1).all())
        self.assertTrue((high_blocks[~blocks] == -1).all())
        # Every gathered row is a real input row (no reliance on ignored lanes).
        for idx in (np.asarray(low_rows), np.asarray(high_rows)):
            live = idx[np.repeat(blocks, LANES)]
            self.assertTrue(((live >= 0) & (live < rows)).all())

    def test_odd_start_partial_pairs(self):
        self._check(np.r_[4 * PAGE + 11 + np.arange(6), [-1, -1]])

    def test_shuffled_isolated_halves_null_page_out_of_range(self):
        cap = PAGES * PAGE
        records = np.array(
            [5 * PAGE - 1, 5 * PAGE, 300, 401, 3, 10, cap + 2, cap + 9, 100, 101, -1],
            np.int32,
        )
        self._check(np.random.default_rng(1).permutation(records), seed=1)

    def test_pair_split_across_writer_blocks(self):
        # Sorted slots 15 / 16 hold one pair (even token at slot 15): its high
        # half comes from the next block, which also has later writes ...
        start = 4 * PAGE + 1  # odd start: slot 0 is a lone odd half, then pairs
        self._check(np.arange(start, start + 30, dtype=np.int32))
        # ... and where the next block holds only that consumed odd half.
        self._check(
            np.r_[np.arange(start, start + 17), np.full(15, -1)].astype(np.int32)
        )

    def test_two_unequal_banks(self):
        cap = PAGES * PAGE
        records = np.r_[np.arange(cap - 5, cap + 7), [PAGE + 1, cap + PAGE]].astype(
            np.int32
        )
        self._check(np.random.default_rng(3).permutation(records), seed=3, banks=2)

    def test_all_padding(self):
        self._check(np.full(8, -1, np.int32))

    def test_many_records_cross_blocks(self):
        rng = np.random.default_rng(2)
        records = rng.choice(np.arange(PAGE, PAGES * PAGE), 100, replace=False)
        self._check(records.astype(np.int32), seed=2)


def _on_tpu() -> bool:
    try:
        return jax.devices()[0].platform == "tpu"
    except RuntimeError:
        return False


RECORD_CASES = {
    "odd_start": np.r_[4 * PAGE + 11 + np.arange(6), [-1, -1]],
    "split_pair": np.arange(4 * PAGE + 1, 4 * PAGE + 31),
    "isolated_null_out_of_range": np.array(
        [5 * PAGE - 1, 5 * PAGE, 300, 401, 3, 10, PAGES * PAGE + 2, 100, 101, -1]
    ),
    "padding": np.full(8, -1),
}


@unittest.skipUnless(_on_tpu(), "needs a TPU with SparseCore")
class SwaScPackKernelTest(CustomTestCase):
    """The real SparseCore writer, bitwise vs the old TensorCore pack path."""

    def _pages(self, seed, rows):
        bits = np.random.default_rng(seed).integers(
            0, 1 << 16, (rows, PAGE, 512), np.uint16
        )
        return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)

    def _run(self, records, banks, rolled=False):
        records = jnp.asarray(records, jnp.int32)
        values = _values(records.shape[0], 5)
        shapes = (PAGES,) if banks == 1 else (PAGES, PAGES - 3)
        pages = tuple(self._pages(10 + i, n) for i, n in enumerate(shapes))
        pages = pages[0] if banks == 1 else pages
        plan = paged_swa.swa_publish_plan(pages, records)
        from jax.experimental.pallas import tpu as pltpu

        info = pltpu.get_tpu_info().sparse_core
        lc = info.num_lanes * info.num_cores * info.num_subcores
        prepared = tuple(
            paged_swa._planned_prepare(p, values, lanes_cores=lc) for p in plan
        )
        # prepared= is its own jit trace: the env is not a jit cache key.
        old = paged_swa.write_swa_pages(
            jax.tree.map(jnp.copy, pages), records, values, prepared=prepared
        )
        with (
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.override(True),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED.override(rolled),
        ):
            # The flags are read at trace time; drop any trace of the other form.
            jax.clear_caches()
            new = paged_swa.write_swa_pages(
                jax.tree.map(jnp.copy, pages), records, values, plan=plan
            )
        jax.clear_caches()
        for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new)):
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(b, jnp.uint16)),
            )

    def test_record_patterns_one_bank(self):
        # SWA_SC_PACK_ROLLED (rolled lane loops) must write the same words.
        for rolled in (False, True):
            for name, records in RECORD_CASES.items():
                with self.subTest(case=name, rolled=rolled):
                    self._run(records, banks=1, rolled=rolled)

    def test_two_banks(self):
        cap = PAGES * PAGE
        for rolled in (False, True):
            with self.subTest(rolled=rolled):
                self._run(
                    np.r_[np.arange(cap - 5, cap + 7), [PAGE + 1, -1]],
                    banks=2,
                    rolled=rolled,
                )


if __name__ == "__main__":
    unittest.main()
