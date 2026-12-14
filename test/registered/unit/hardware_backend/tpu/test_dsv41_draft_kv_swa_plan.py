"""SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN: the DSpark draft-KV write plans its SWA
publish once for all draft stages and publishes every stage through the planned
path (the same csa2 ops the forwards use under SWA_PUBLISH_PLAN, whose pool
contents equal the native publish); flag off, and at the fused swa_pack buckets,
every stage keeps the native publish. Checked through the public entry
(dspark.write_target_hidden_kv) with the csa2 ops recorded; the published pages
with the plan on equal those with it off, with the SparseCore writers emulated
(DraftKvSwaPlanOutputTest; the kernels themselves on TPU in
test/registered/tpu/unit/test_dsv41_draft_kv_swa_plan_tpu.py)."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Stage:
    def __init__(self, layer_id):
        attn = mock.Mock(layer_id=layer_id)
        attn.wkv = lambda x, i=layer_id: (x[:, :8] + i, None)
        attn.kv_norm = lambda kv: kv
        attn.freqs_cis = None
        self.self_attn = attn


class _Pool:
    def __init__(self, shape, last_shape=None):
        self.pages = {i: torch.zeros(shape) for i in (10, 11, 12)}
        if last_shape is not None:
            self.pages[12] = torch.zeros(last_shape)

    def get_swa_pages(self, layer_id):
        return self.pages[layer_id]


class DraftKvSwaPlanTest(unittest.TestCase):
    def _run(
        self,
        flag,
        tokens,
        shape=(4, 2, 8),
        last_shape=None,
        sc_pack=True,
        buckets=False,
    ):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark
        from sglang_tpu.models.deepseek_v41.ops import csa2

        calls = []
        plan = (torch.tensor([7]),)
        dspark._DRAFT_KV_PLAN_LOGGED.clear()

        def publish(pages, records, kv):
            self.assertEqual(records.dtype, torch.int32)
            calls.append(("native", records.tolist(), float(kv[0, 0])))
            return torch.full_like(pages, float(kv[0, 0]))

        def swa_plan(pages, records):
            self.assertEqual(records.dtype, torch.int32)
            calls.append(("plan", tuple(pages.shape), records.tolist()))
            return plan

        def planned(pages, got_plan, kv):
            calls.append(("planned", got_plan is plan, float(kv[0, 0])))
            return torch.full_like(pages, float(kv[0, 0]))

        model = mock.Mock()
        model.stages = [_Stage(10), _Stage(11), _Stage(12)]
        model.project_target_hidden = lambda h: h
        pool = _Pool(shape, last_shape)
        # Valid records past the null page 0 (page_size 2 here).
        records = torch.arange(tokens, dtype=torch.int64) + 2
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.override(flag),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.override(sc_pack),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS.override(buckets),
            mock.patch.object(csa2, "publish_swa", side_effect=publish),
            mock.patch.object(csa2, "swa_plan", side_effect=swa_plan),
            mock.patch.object(csa2, "publish_swa_planned", side_effect=planned),
            mock.patch.object(dspark, "apply_rope", side_effect=lambda kv, p, f: kv),
        ):
            dspark.write_target_hidden_kv(
                model,
                main_hidden=torch.zeros(tokens, 16),
                swa_loc=records,
                positions=torch.zeros(tokens, dtype=torch.int64),
                pool=pool,
            )
        # Every stage's result reaches its own pages (copy_ of the op output).
        for i, layer in enumerate((10, 11, 12)):
            self.assertTrue(bool((pool.pages[layer] == float(layer)).all()), (i, calls))
        return calls

    def test_flag_off_keeps_the_native_publish(self):
        calls = self._run(False, 6)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        self.assertEqual(calls[0][1], list(range(2, 8)))

    def test_flag_on_plans_once_and_publishes_every_stage_planned(self):
        calls = self._run(True, 6)
        self.assertEqual(
            [c[0] for c in calls], ["plan", "planned", "planned", "planned"]
        )
        self.assertEqual(calls[0], ("plan", (4, 2, 8), list(range(2, 8))))
        self.assertTrue(all(c[1] for c in calls[1:]))
        self.assertEqual([c[2] for c in calls[1:]], [10.0, 11.0, 12.0])

    def test_fused_swa_pack_buckets_keep_the_native_publish(self):
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            SWA_PACK_TOKENS,
        )

        for tokens in sorted(SWA_PACK_TOKENS):
            calls = self._run(True, tokens, shape=(400, 2, 8))
            self.assertEqual([c[0] for c in calls], ["native"] * 3, tokens)

    def test_swa_sc_pack_buckets_plan_the_decode_sized_buckets(self):
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            SWA_PACK_TOKENS,
        )
        from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

        for tokens in sorted(SWA_PACK_TOKENS):
            calls = self._run(True, tokens, shape=(400, 2, 8), buckets=True)
            # The draft keeps its own row limit: 192 / 288 stay native.
            want = "plan" if tokens <= SC_PACK_MAX_ROWS else "native"
            self.assertEqual(calls[0][0], want, tokens)
        # Without the SparseCore pack the buckets keep the native publish.
        calls = self._run(True, 96, shape=(400, 2, 8), sc_pack=False, buckets=True)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)

    def test_needs_sc_pack_and_decode_sized_publishes(self):
        from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

        # Without the SparseCore pack the planned path buys nothing: stay native.
        calls = self._run(True, 6, sc_pack=False)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        # Extend-sized publishes keep the native path; the bound itself plans.
        big = SC_PACK_MAX_ROWS + 1
        calls = self._run(True, big, shape=(400, 2, 8))
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        calls = self._run(True, SC_PACK_MAX_ROWS, shape=(400, 2, 8))
        self.assertEqual(calls[0][0], "plan")

    def test_a_stage_with_other_pages_shape_gets_its_own_plan(self):
        calls = self._run(True, 6, last_shape=(5, 2, 8))
        self.assertEqual(
            [c[0] for c in calls], ["plan", "planned", "planned", "plan", "planned"]
        )
        self.assertEqual(calls[3][1], (5, 2, 8))


def _v14_recipe_env(name):
    """The SGLANG_* runtime env of the v14 c64 / c128 recipe, rendered."""
    import importlib
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[5])
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(
        "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx."
        f"deepseek_v41_flash_v14_{name}"
    )
    env = module.CONFIG["runtime_env"]
    return {k: str(v) for k, v in env.items() if k.startswith("SGLANG_")}


PAGE = 64
WIDTH = 6  # verify rows per request (DSpark block 5 + 1)
STAGE_IDS = (10, 11, 12)
# Writer padding only (TPU7x SparseCore: 16 lanes, 2 cores x 16 subcores).
LANES, CORES = 16, 32


def _commit_records(rows, seed):
    """rows // WIDTH requests on two SWA pages each past the null page, each
    committing its first 0..WIDTH rows at consecutive records from a random start
    (-1 for the rest), plus one null-page and one out-of-range record."""
    import numpy as np

    rng = np.random.default_rng(seed)
    requests = rows // WIDTH
    pages = 2 * requests + 2
    records = np.full(rows, -1, np.int64)
    for r in range(requests):
        start = (1 + 2 * r) * PAGE + int(rng.integers(0, 2 * PAGE - WIDTH))
        commit = int(rng.integers(0, WIDTH + 1)) if r else WIDTH
        records[r * WIDTH : r * WIDTH + commit] = start + np.arange(commit)
    free = np.flatnonzero(records < 0)
    if free.size >= 2:
        records[free[0]] = 3
        records[free[-1]] = pages * PAGE + 5
    return records, pages


class _EmulatedSwaWriters:
    """csa2 ops with each SparseCore writer emulated in NumPy on the real
    TensorCore-side inputs: publish_swa feeds paged_swa._native_prepare's
    (destinations, masks, words) to the TensorCore-pack writer's row update
    (old & ~mask) | words; swa_plan is the real csa2._swa_plan; publish_swa_planned
    feeds paged_swa._sc_pack_rows' (destinations, masks, low / high rows) to the SC
    pack writer's update (old & ~mask) | ((low | high << 16) & mask). Word row k
    holds token rows 2k (low half) and 2k + 1 (high half), as in the kernels."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def _jax(t):
        import jax
        import jax.numpy as jnp

        if t.dtype == torch.bfloat16:
            bits = jnp.asarray(t.contiguous().view(torch.int16).numpy())
            return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)
        return jnp.asarray(t.contiguous().numpy())

    @staticmethod
    def _apply(pages, destinations, update):
        import numpy as np

        flat = pages.view(torch.int16).numpy().reshape(-1, 512).view(np.uint16)
        words = flat[0::2].astype(np.uint32) | (flat[1::2].astype(np.uint32) << 16)
        destinations = np.asarray(destinations)
        live = np.flatnonzero(destinations >= 0)
        words[destinations[live]] = update(words[destinations[live]], live)
        out = np.empty_like(flat)
        out[0::2] = (words & 0xFFFF).astype(np.uint16)
        out[1::2] = (words >> 16).astype(np.uint16)
        return torch.from_numpy(out.view(np.int16).reshape(pages.shape).copy()).view(
            torch.bfloat16
        )

    def op(self, name):
        import numpy as np

        from sglang_tpu.models.deepseek_v41.kernels import paged_swa
        from sglang_tpu.models.deepseek_v41.ops import csa2

        def publish_swa(pages, records, kv):
            capacity = pages.shape[0] * pages.shape[1]
            dst, masks, words = paged_swa._native_prepare(
                self._jax(records),
                self._jax(kv),
                base=0,
                capacity=capacity,
                page_size=pages.shape[1],
                lanes_cores=LANES * CORES,
            )
            masks = np.asarray(masks).astype(np.uint32)
            words = np.asarray(words).astype(np.uint32)
            return self._apply(pages, dst, lambda old, i: (old & ~masks[i]) | words[i])

        def swa_plan(pages, records):
            plan = csa2._swa_plan(self._jax(pages), self._jax(records))
            return tuple(torch.from_numpy(np.array(a)) for a in plan)

        def publish_swa_planned(pages, kv, *plan):
            dst, masks, low, high = paged_swa._sc_pack_rows(
                tuple(self._jax(p) for p in plan), LANES, CORES
            )
            wide = kv.contiguous().view(torch.int16).numpy().view(np.uint16)
            wide = wide.astype(np.uint32)
            masks = np.asarray(masks).astype(np.uint32)[:, None]
            low, high = np.asarray(low), np.asarray(high)

            def update(old, i):
                word = wide[low[i]] | (wide[high[i]] << 16)
                return (old & ~masks[i]) | (word & masks[i])

            return self._apply(pages, dst, update)

        ops = {
            "publish_swa": publish_swa,
            "swa_plan": swa_plan,
            "publish_swa_planned": publish_swa_planned,
        }

        def run(*args):
            self.calls.append(name)
            return ops[name](*args)

        return run


@unittest.skipIf(__import__("importlib").util.find_spec("jax") is None, "requires JAX")
class DraftKvSwaPlanOutputTest(unittest.TestCase):
    """Output equality on CPU at the draft publish sizes of the v14 c64 / c128
    recipes, with the SparseCore writers emulated (_EmulatedSwaWriters); the
    kernels themselves are compared on TPU in
    test/registered/tpu/unit/test_dsv41_draft_kv_swa_plan_tpu.py."""

    def _publish(self, env, rows, kv_bits, page_bits, records, plan):
        import os

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark
        from sglang_tpu.models.deepseek_v41.ops import csa2

        writers = _EmulatedSwaWriters()
        stages = []
        for i, layer in enumerate(STAGE_IDS):
            kv = torch.from_numpy(kv_bits[i].copy()).view(torch.bfloat16)
            attn = mock.Mock(layer_id=layer)
            attn.wkv = lambda x, kv=kv: (kv, None)
            attn.kv_norm = lambda kv: kv
            attn.freqs_cis = None
            stage = mock.Mock()
            stage.self_attn = attn
            stages.append(stage)
        model = mock.Mock()
        model.stages = stages
        model.project_target_hidden = lambda h: h
        store = {
            layer: torch.from_numpy(page_bits[i].copy()).view(torch.bfloat16)
            for i, layer in enumerate(STAGE_IDS)
        }
        pool = mock.Mock()
        pool.get_swa_pages = lambda layer: store[layer]
        dspark._DRAFT_KV_PLAN_LOGGED.clear()
        with (
            mock.patch.dict(os.environ, env),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.override(plan),
            mock.patch.object(csa2, "_op", side_effect=writers.op),
            mock.patch.object(dspark, "apply_rope", side_effect=lambda kv, p, f: kv),
        ):
            dspark.write_target_hidden_kv(
                model,
                main_hidden=torch.zeros(rows, 16),
                swa_loc=torch.from_numpy(records),
                positions=torch.zeros(rows, dtype=torch.int64),
                pool=pool,
            )
        pages = [store[layer].view(torch.int16).numpy().copy() for layer in STAGE_IDS]
        return pages, writers.calls

    def test_plan_on_publishes_the_same_pages_as_off(self):
        """Compared, as raw int16 bits: each of three draft stages' SWA pages
        [P, 64, 512] BF16 after one dspark.write_target_hidden_kv of bs x 6 rows
        (per-rank decode buckets bs 1..32) with DRAFT_KV_SWA_PLAN off and on,
        under the rendered SGLANG_* env of each recipe, from the same random
        initial pages and per-stage random KV bits; both also equal the expected
        scatter (records in [64, capacity) hold their rows, nothing else moves).
        The plan path is taken at <= 128 rows and declined at 192. Positive
        control: one flipped KV bit at a committed row changes that stage's pages."""
        import numpy as np

        from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

        for recipe in ("c64", "c128"):
            env = _v14_recipe_env(recipe)
            self.assertEqual(env.get("SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN"), "1")
            for rows in (6, 12, 24, 48, 96, 192):
                with self.subTest(recipe=recipe, rows=rows):
                    rng = np.random.default_rng(rows)
                    records, pages = _commit_records(rows, seed=rows)
                    kv_bits = rng.integers(
                        -(1 << 15), 1 << 15, (3, rows, 512), np.int16
                    )
                    page_bits = rng.integers(
                        -(1 << 15), 1 << 15, (3, pages, PAGE, 512), np.int16
                    )
                    args = (env, rows, kv_bits, page_bits, records)
                    off, off_calls = self._publish(*args, plan=False)
                    on, on_calls = self._publish(*args, plan=True)
                    self.assertEqual(off_calls, ["publish_swa"] * 3)
                    if rows <= SC_PACK_MAX_ROWS:
                        want = ["swa_plan"] + ["publish_swa_planned"] * 3
                    else:
                        want = ["publish_swa"] * 3
                    self.assertEqual(on_calls, want)
                    valid = (records >= PAGE) & (records < pages * PAGE)
                    self.assertGreater(int(valid.sum()), 0)
                    for i in range(3):
                        expected = page_bits[i].reshape(-1, 512).copy()
                        expected[records[valid]] = kv_bits[i][valid]
                        expected = expected.reshape(page_bits[i].shape)
                        self.assertFalse(np.array_equal(expected, page_bits[i]))
                        np.testing.assert_array_equal(on[i], off[i])
                        np.testing.assert_array_equal(off[i], expected)
                    row = int(np.flatnonzero(valid)[0])
                    flipped = kv_bits.copy()
                    flipped[1, row, 9] ^= 1 << 4
                    again, _ = self._publish(
                        env, rows, flipped, page_bits, records, plan=True
                    )
                    self.assertFalse(np.array_equal(again[1], on[1]))
                    np.testing.assert_array_equal(again[0], on[0])


if __name__ == "__main__":
    unittest.main()
