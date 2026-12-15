# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER: the 1M candidate source's select returns
its publication top-2048's operands and a second op issues it after the source's
record gather; the first consumer reads the blocks through a barrier. Here: the
two ops give the one op's selected IDs and published blocks bit for bit (the
scorer, the top-512 and the SparseCore top-2048 replaced by exact references,
the same in both arms: CPU cannot run the SparseCore kernels), where the barrier
sits, and the backend / hook wiring. The scheduling it buys is measured on TPU."""

import inspect
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGES, PAGE, BLOCK, TOPK, CAND = 8192, 128, 8, 512, 2048
WIDTH = 1 << 20
_ENV = dict(
    SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT=True,
    SGLANG_TPU_DSV41_IDX_MAXIMA=True,
    SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE=True,
    SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE=True,
)


def _scorer(base):
    def scorer(
        q, kv, weights, context_lens, block_table, *, max_model_len, block_maxima=0, **_
    ):
        rows = q.shape[0]
        tilt = jnp.floor(jnp.abs(q.astype(jnp.float32).sum(axis=(1, 2)))) % 3
        scores = base[:rows, :max_model_len] + tilt[:, None]
        scores = jnp.where(
            jnp.arange(max_model_len)[None, :] < context_lens[:, None], scores, -jnp.inf
        )
        if not block_maxima:
            return scores
        maxima = scores.reshape(rows, -1, block_maxima).max(axis=-1)
        return scores, maxima

    scorer.__wrapped__ = scorer
    return scorer


def _top(scores, lengths, k):
    cols = jnp.arange(scores.shape[1])[None, :]
    values, ids = jax.lax.top_k(jnp.where(cols < lengths[:, None], scores, -jnp.inf), k)
    return values, ids


def _top512(scores, lengths, *, k, publish=0, **_):
    assert not publish
    values, ids = _top(scores, lengths, k)
    big = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(values > -jnp.inf, ids, big), axis=-1)
    return jnp.where(ids == big, -1, ids).astype(jnp.int32)


def _top2048(scores, k, row_lengths, **_):
    values, ids = _top(scores, row_lengths, k)
    return jnp.where(values > -jnp.inf, ids, -1)


class _References:
    """The env, the backend gates' "tpu" answer and the three kernel references."""

    def __enter__(self):
        from sglang_tpu import pallas_export as pe
        from sglang_tpu.dsv4 import sparsecore_topk as sct
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import (
            block_topk_maxima,
            selection,
        )

        rng = np.random.default_rng(0)
        base = jnp.asarray(rng.integers(0, 48, (12, WIDTH)).astype(np.float32))
        self._stack = [getattr(tpu_envs, k).override(v) for k, v in _ENV.items()]
        self._stack += [
            mock.patch.object(jax, "default_backend", lambda: "tpu"),
            mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x"),
            mock.patch.object(selection, "fp8_paged_mqa_logits", _scorer(base)),
            mock.patch.object(block_topk_maxima, "block_topk", _top512),
            mock.patch.object(sct, "_sc_topk_direct", _top2048),
            pe.tpu_info_for_cpu_export(),
        ]
        for ctx in self._stack:
            ctx.__enter__()
        return self

    def __exit__(self, *exc):
        for ctx in reversed(self._stack):
            ctx.__exit__(*exc)


def _inputs(rows, tops, seed=0):
    """Verify rows of rows // 6 request slots; slots past len(tops) are padding."""
    rng = np.random.default_rng(seed)
    slots = rows // 6
    requests = [s if s < len(tops) else -1 for s in range(slots) for _ in range(6)]
    lengths = [
        max(0, tops[s] - 5 + i) if s < len(tops) else 0
        for s in range(slots)
        for i in range(6)
    ]
    q = jnp.asarray(rng.normal(size=(rows, 32, 128)), jnp.float32).astype(jnp.bfloat16)
    return (
        q,
        jnp.asarray(rng.normal(size=(rows, 32)), jnp.float32),
        jnp.zeros((64, 128), jnp.int32),
        jnp.asarray(rng.integers(0, PAGES, (slots, WIDTH // PAGE)), jnp.int32),
        jnp.asarray(requests, jnp.int32),
        jnp.asarray(lengths, jnp.int32),
        jnp.full((rows, CAND), -1, jnp.int32),
    )


_STATIC = (PAGES, 33, 0, PAGE, TOPK, BLOCK)


class TestDeferredOps(CustomTestCase):
    def test_two_ops_give_the_one_ops_ids_and_blocks(self):
        """6 and 12 rows (one or two requests, a padding slot), a short batch,
        contexts inside the 32K-block slice, past it (the partitioned call) and at
        1M: the same selected IDs and published blocks, bit for bit."""
        from sglang_tpu.models.deepseek_v41.ops import indexer

        cases = [(6, [300]), (6, [300000]), (12, [20000, 150000]), (12, [1048575])]
        with _References():
            for rows, tops in cases:
                args = _inputs(rows, tops)
                with self.subTest(rows=rows, tops=tops):
                    sel0, pub0 = jax.jit(
                        lambda *a: indexer._select(*a, *_STATIC, True, False)
                    )(*args)
                    sel1, _, scores, lengths = jax.jit(
                        lambda *a: indexer._select_deferred(*a, *_STATIC)
                    )(*args)
                    self.assertEqual(scores.shape, (rows, WIDTH // BLOCK))
                    pub1 = jax.jit(
                        lambda *a: indexer._publish_deferred(
                            *a, rows // 6, WIDTH, TOPK, BLOCK, CAND
                        )
                    )(scores, lengths, args[4], args[5], jnp.zeros(4, jnp.int32))
                    np.testing.assert_array_equal(np.asarray(sel1), np.asarray(sel0))
                    np.testing.assert_array_equal(np.asarray(pub1), np.asarray(pub0))
                    self.assertGreater(int((np.asarray(pub0) >= 0).sum()), 0)

    def test_the_top2048_moves_to_the_fenced_op(self):
        """The deferred select issues no top-2048; the publication op passes its
        operands and the fence through one barrier before the top-2048."""
        from sglang_tpu.models.deepseek_v41.ops import indexer

        with _References():
            args = _inputs(12, [150000])
            deferred = jax.make_jaxpr(
                lambda *a: indexer._select_deferred(*a, *_STATIC)
            )(*args)
            self.assertNotIn(CAND, _top_k_widths(deferred.jaxpr))
            avals = (
                jax.ShapeDtypeStruct((12, WIDTH // BLOCK), jnp.float32),
                jax.ShapeDtypeStruct((12,), jnp.int32),
                args[4],
                args[5],
                jax.ShapeDtypeStruct((4,), jnp.int32),
            )
            publish = jax.make_jaxpr(
                lambda *a: indexer._publish_deferred(*a, 2, WIDTH, TOPK, BLOCK, CAND)
            )(*avals)
        names = [eqn.primitive.name for eqn in publish.jaxpr.eqns]
        self.assertEqual(names.count("optimization_barrier"), 1)
        barrier = names.index("optimization_barrier")
        fence = publish.jaxpr.invars[4]
        self.assertIn(fence, publish.jaxpr.eqns[barrier].invars)
        first_call = min(
            i for i, eqn in enumerate(publish.jaxpr.eqns) if _top_k_widths(eqn)
        )
        self.assertLess(barrier, first_call)


def _top_k_widths(node):
    """k of every top_k inside a jaxpr or an equation (sub-jaxprs included)."""
    try:
        from jax.extend.core import jaxprs_in_params
    except ImportError:  # older JAX
        jaxprs_in_params = jax.core.jaxprs_in_params
    eqns = node.eqns if hasattr(node, "eqns") else [node]
    out = []
    for eqn in eqns:
        if eqn.primitive.name == "top_k":
            out.append(int(eqn.params["k"]))
        for sub in jaxprs_in_params(eqn.params):
            out += _top_k_widths(sub)
    return out


class TestWiring(CustomTestCase):
    def test_arming_needs_both_flags(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import publish_defer

        cases = ((False, True, None), (True, False, None), (True, True, Pending))
        for defer, slice_, want in cases:
            with (
                tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER.override(defer),
                tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.override(slice_),
                publish_defer.armed(20, 12) as pending,
            ):
                if want is None:
                    self.assertIsNone(pending)
                    self.assertIsNone(publish_defer.take())
                else:
                    self.assertIs(publish_defer.take(), pending)
                    self.assertIsNone(publish_defer.take())  # once
            self.assertIsNone(publish_defer.take())

    def test_backend_defers_then_the_first_consumer_fences(self):
        """The source's select keeps the operands; finish issues the publication
        with the gather's fence; only the first consumer's prepare reads the blocks
        through the barrier, and blocks published another way are never fenced."""
        from sglang_tpu.models.deepseek_v41 import publish_defer
        from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

        calls = []
        scores = torch.zeros(12, WIDTH // BLOCK)
        ops = SimpleNamespace(
            select_deferred=lambda *a, **k: (
                "selected", a[6], scores, torch.zeros(12, dtype=torch.int32)
            ),
            publish_deferred=lambda *a, **k: calls.append(("publish", a[4], k)) or "blocks",
            prepare_candidates=lambda *a, **k: calls.append(("prepare", a[2])) or ("p",),
            fused_topk_reason=lambda **k: "off",
            select_prepared=lambda *a, **k: "ids",
        )  # fmt: skip
        pool = SimpleNamespace(
            get_index_k=lambda i: "k", index_k_layout=lambda i: (1, 33, 0, 128),
            index_source=lambda i: 20,
        )  # fmt: skip
        backend = SimpleNamespace(
            token_to_kv_pool=pool, indexer_ops=ops, index_topk=TOPK,
            last_candidate_consumer={20: 36},
        )  # fmt: skip
        low = SimpleNamespace(index_pages=torch.zeros(2, 8192), lengths="lens")
        metadata = SimpleNamespace(
            low_ratio={1: low},
            token_rows="rows",
            candidates=None,
            prepared_candidates={},
        )
        layer = SimpleNamespace(layer_id=20, compress_ratio=1)
        cand = torch.full((12, CAND), -1, dtype=torch.int32)
        pending = publish_defer.Pending(20, 12)
        pending.taken = True
        selected, blocks = DSV41TPUAttnBackend._select_deferred(
            backend, pending, layer=layer, q="q", weights="w", candidates=cand,
            metadata=metadata, block_size=BLOCK, width=WIDTH,
        )  # fmt: skip
        self.assertEqual((selected, blocks), ("selected", None))
        fenced = []
        with mock.patch.object(
            publish_defer, "_fence", lambda x, dep: fenced.append(dep) or "fenced"
        ):
            publish_defer.finish(pending, "gathered_words")
            self.assertEqual(metadata.candidates, "blocks")
            self.assertEqual(calls[0][1], "gathered_words")
            self.assertEqual(calls[0][2]["count"], CAND)
            consumer = SimpleNamespace(layer_id=24, compress_ratio=1)
            DSV41TPUAttnBackend._select_prepared(
                backend, layer=consumer, q="q", weights="w24", candidates="blocks",
                metadata=metadata, block_size=BLOCK, width=WIDTH,
            )  # fmt: skip
            self.assertEqual(calls[1], ("prepare", "fenced"))
            self.assertEqual(fenced, ["w24"])
            # Not deferred blocks (or already read): no barrier.
            self.assertEqual(publish_defer.after("other", "w"), "other")
            self.assertEqual(publish_defer.after("blocks", "w"), "blocks")
        self.assertEqual(fenced, ["w24"])
        # A path that published itself returns its blocks and is not finished.
        scores = torch.zeros(12, 0)
        pending = publish_defer.Pending(20, 12)
        _, blocks = DSV41TPUAttnBackend._select_deferred(
            backend, pending, layer=layer, q="q", weights="w", candidates=cand,
            metadata=metadata, block_size=BLOCK, width=WIDTH,
        )  # fmt: skip
        self.assertIs(blocks, cand)
        self.assertEqual((pending.why, pending.finish), ("path", None))

    def test_hook_finishes_after_the_gather(self):
        from sglang_tpu.models.deepseek_v41 import attention_backend, l2_verify_mk

        src = inspect.getsource(l2_verify_mk._index_entry)
        self.assertLess(
            src.index("publish_defer.armed("), src.index("_forward_prepare(")
        )
        self.assertLess(
            src.index("gather_main_group("), src.index("publish_defer.finish(")
        )
        select = inspect.getsource(attention_backend.DSV41TPUAttnBackend._select)
        self.assertIn("publish_defer.take()", select)
        prepared = inspect.getsource(
            attention_backend.DSV41TPUAttnBackend._select_prepared
        )
        self.assertLess(
            prepared.index("publish_defer.after("),
            prepared.index("prepare_candidates("),
        )

    def test_flag_is_off_by_default_and_keyed(self):
        """The flag changes the lowered verify program: compile_cache must key it
        (F-0086)."""
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        flag = tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER
        self.assertFalse(flag.default)
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)


from sglang_tpu.models.deepseek_v41.publish_defer import Pending  # noqa: E402

if __name__ == "__main__":
    import unittest

    unittest.main()
