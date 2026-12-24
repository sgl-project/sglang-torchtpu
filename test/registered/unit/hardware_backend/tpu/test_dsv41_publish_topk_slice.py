# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE and SGLANG_TPU_SCTOPK_SINGLE_CORE: the
candidate publication's top-2048 runs on the widest single-subcore slice outside
any conditional instead of inside SCTOPK_SHORT_ROWS' width switch, and can
target 1 SparseCore core when <= 16 rows fit on one core."""

import os
import re
import unittest
from unittest import mock

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

N, K = 131072, 2048


def _reference(
    scores,
    k,
    row_lengths,
    *,
    p=1,
    write_empty=True,
    return_scores=False,
    width=None,
    **_,
):
    del p, write_empty
    if width is not None:
        scores = scores[:, :width]
    masked = jnp.where(
        jnp.arange(scores.shape[1])[None, :] < row_lengths[:, None], scores, -jnp.inf
    )
    values, ids = jax.lax.top_k(masked, k)
    ids = jnp.where(values > -jnp.inf, ids, -1)
    if return_scores:
        return ids, jax.lax.bitcast_convert_type(values, jnp.int32)
    return ids


def _calls_in(jaxpr, inside=False, out=None):
    """(score width, inside a cond/switch) of every reference top_k in ``jaxpr``."""
    try:
        from jax.extend.core import jaxprs_in_params
    except ImportError:  # older JAX
        jaxprs_in_params = jax.core.jaxprs_in_params
    out = [] if out is None else out
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "top_k":
            out.append((int(eqn.invars[0].aval.shape[1]), inside))
        for sub in jaxprs_in_params(eqn.params):
            _calls_in(sub, inside or eqn.primitive.name == "cond", out)
    return out


class TestPublishTopkSlice(CustomTestCase):
    def _run(self, lengths, on, executed=None):
        from sglang_tpu.dsv4 import sparsecore_topk as m
        from sglang_tpu.envs import envs as tpu_envs

        rng = np.random.default_rng(len(lengths))
        # Few distinct values: many ties at the k-th score.
        scores = jnp.asarray(rng.integers(0, 64, (len(lengths), N)), jnp.float32)

        def spy(scores, k, row_lengths, **kw):
            if executed is not None:
                width = kw.get("width") or scores.shape[1]
                p = kw.get("p", 1)
                jax.debug.callback(lambda w=width, p=p: executed.append((w, p)))
            return _reference(scores, k, row_lengths, **kw)

        with (
            tpu_envs.SGLANG_TPU_SCTOPK_SHORT_ROWS.override(True),
            tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.override(0),
            mock.patch.object(m, "_sc_topk_direct", spy),
        ):
            fn = jax.jit(
                lambda s, n: m.sparsecore_topk.__wrapped__(s, K, n, short_slice=on)
            )
            lengths = jnp.asarray(lengths, jnp.int32)
            got = np.asarray(fn(scores, lengths))
            jaxpr = jax.make_jaxpr(
                lambda s, n: m.sparsecore_topk.__wrapped__(s, K, n, short_slice=on)
            )(scores, lengths)
        jax.effects_barrier()
        return got, _calls_in(jaxpr.jaxpr)

    def test_every_branch_width_gets_the_switchs_ids(self):
        """6 and 12 rows at contexts in each width branch, at the bucket and
        slice boundaries, past the slice, and with empty rows: the same IDs in
        the same order as the switch."""
        from sglang_tpu.dsv4 import sparsecore_topk as m

        for rows in (6, 12):
            p_long = m._pick_partition(rows, N, K)
            for top in (0, 2048, 4096, 4097, 20480, 32767, 32768, 32769, 131072):
                lengths = [max(0, top - (i % 6)) for i in range(rows)]
                with self.subTest(rows=rows, top=top):
                    want, _ = self._run(lengths, on=False)
                    executed = []
                    got, _ = self._run(lengths, on=True, executed=executed)
                    np.testing.assert_array_equal(got, want)
                    long = top > 32768
                    self.assertEqual(
                        sorted(executed), sorted([(32768, 1)] + [(N, p_long)] * long)
                    )

    def test_the_slice_call_runs_outside_any_conditional(self):
        """With short_slice=True the slice call runs outside any conditional;
        only the partitioned full-width call sits inside a cond."""
        _, off = self._run([20000] * 12, on=False)
        self.assertTrue(off and all(inside for _, inside in off))
        _, on = self._run([20000] * 12, on=True)
        self.assertEqual(sorted(on), [(32768, False), (N, True)])


class TestPublishSite(CustomTestCase):
    def test_flags_are_off_by_default_and_keyed(self):
        """Both flags change the lowered verify program: compile_cache must key
        them so a boot never replays the other arm's programs."""
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        for flag in (
            tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE,
            tpu_envs.SGLANG_TPU_SCTOPK_SINGLE_CORE,
        ):
            self.assertFalse(flag.default, flag.name)
            self.assertIn(flag.name, fields)
            self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

    def test_publication_engages_on_verify_programs_only(self):
        """The candidate publication passes short_slice at most
        IDX_MAXIMA_MAX_ROWS rows; extend programs keep the switch."""
        from sglang_tpu.dsv4 import sparsecore_topk as m
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.kernels.index_candidates import publication
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        seen = []

        def topk(scores, k, row_lengths, **kw):
            del row_lengths
            seen.append(kw.get("short_slice", False))
            return jnp.zeros((scores.shape[0], k), jnp.int32)

        limit = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
        flag = tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE
        cases = ((False, 12, False), (True, 12, True), (True, limit + 1, False))
        for on, rows, want in cases:
            avals = (
                jax.ShapeDtypeStruct((rows, 8 * N), jnp.float32),
                jax.ShapeDtypeStruct((rows, N), jnp.float32),
                jax.ShapeDtypeStruct((rows,), jnp.int32),
            )
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                    return_value="TPU7x",
                ),
                tpu_info_for_cpu_export(),
                flag.override(on),
                mock.patch.object(m, "sparsecore_topk", topk),
            ):
                jax.eval_shape(
                    lambda s, b, n: publication.publish_candidate_blocks(
                        s, n, K, 8, True, block_scores=b
                    ),
                    *avals,
                )
            self.assertEqual(seen.pop(), want, (on, rows))


class TestSingleCoreTopk(CustomTestCase):
    def test_single_core_export_tpu7x(self):
        """SGLANG_TPU_SCTOPK_SINGLE_CORE=1 lowers b=6/12 p=1 short slice to
        num_cores=1 (16 subcores, 32768-element output) while keeping long
        partitioned calls and b=24 on num_cores=2 (identical to flag off)."""
        from jax import export as jexport

        from sglang_tpu import pallas_export
        from sglang_tpu.dsv4 import sparsecore_topk as m
        from sglang_tpu.envs import envs as tpu_envs

        def export_mlir(rows, single_core):
            scores = jax.ShapeDtypeStruct((rows, N), jnp.float32)
            lengths = jax.ShapeDtypeStruct((rows,), jnp.int32)
            with (
                mock.patch.object(
                    pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
                ),
                pallas_export.tpu_info_for_cpu_export(),
                tpu_envs.SGLANG_TPU_SCTOPK_SHORT_ROWS.override(True),
                tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.override(0),
                tpu_envs.SGLANG_TPU_SCTOPK_SINGLE_CORE.override(single_core),
            ):
                fn = jax.jit(
                    lambda s, n: m.sparsecore_topk.__wrapped__(
                        s, K, n, short_slice=True
                    )
                )
                return jexport.export(fn, platforms=("tpu",))(
                    scores, lengths
                ).mlir_module()

        for rows in (6, 12):
            p_long = m._pick_partition(rows, N, K)
            off = export_mlir(rows, False)
            on = export_mlir(rows, True)
            self.assertIn(f"sc_topk_direct_b{rows}_n32768_k2048_p1_s{N}_c1", on)
            self.assertNotIn("_c1", off)
            self.assertIn("tensor<32768xi32>", on)
            self.assertIn("tensor<65536xi32>", off)
            self.assertIn(f"sc_topk_direct_b{rows}_n131072_k2048_p{p_long}", on)
        off24 = re.sub(r"loc\([^)]*\)", "", export_mlir(24, False))
        on24 = re.sub(r"loc\([^)]*\)", "", export_mlir(24, True))
        self.assertEqual(off24, on24)


if __name__ == "__main__":
    unittest.main()
