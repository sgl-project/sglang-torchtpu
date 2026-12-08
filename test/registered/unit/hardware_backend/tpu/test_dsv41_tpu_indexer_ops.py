# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 indexer page-table masking."""

import importlib.util
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

if _HAS_JAX:
    import jax
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.ops import indexer


def test_mask_pages_past_rows_invalidates_trailing_and_idle_columns():
    index_pages = jnp.array(
        [
            [6, 7, 10, 11, 0, 1, 0, 1],
            [4, 5, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=jnp.int32,
    )
    requests = jnp.array([0, 0, 1, -1], dtype=jnp.int32)
    # Row 0 max visible length = 300 -> ceil(300/128) = 3 pages (cols 0..2 kept)
    # Row 1 max visible length = 128 -> ceil(128/128) = 1 page  (col 0 kept)
    # Row 2 has no live queries -> all -1
    lengths = jnp.array([250, 300, 128, 999], dtype=jnp.int32)
    masked = np.asarray(
        indexer._mask_pages_past_rows(index_pages, requests, lengths, 128)
    )
    np.testing.assert_array_equal(
        masked,
        np.array(
            [
                [6, 7, 10, -1, -1, -1, -1, -1],
                [4, -1, -1, -1, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1],
            ],
            dtype=np.int32,
        ),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


def test_compact_ids_matches_ops_compact():
    """selection.compact_ids (IDX_BLOCK_COMPACT) is the ops-level _compact."""
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
        compact_ids,
    )

    rng = np.random.default_rng(0)
    ids = rng.integers(-1, 1 << 20, size=(37, 512)).astype(np.int32)
    ids[3] = -1
    ids[5, ::2] = -1
    np.testing.assert_array_equal(
        np.asarray(compact_ids(jnp.asarray(ids))),
        np.asarray(indexer._compact(jnp.asarray(ids))),
    )
    already = np.asarray(indexer._compact(jnp.asarray(ids)))
    np.testing.assert_array_equal(
        np.asarray(compact_ids(jnp.asarray(already))), already
    )


@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_maxima_never_engages_on_extend_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert not selection.maxima_rows_allowed(tokens)


@pytest.mark.parametrize("tokens", [6, 12, 48, 96, 192, 384])
def test_maxima_engages_on_verify_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert selection.maxima_rows_allowed(tokens)
    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: False)
    assert not selection.maxima_rows_allowed(tokens)


def test_maxima_gate_is_wired_into_selection():
    import inspect

    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    src = inspect.getsource(selection._select_fp8_indexer_jax)
    assert "maxima_env = decode_tiles and maxima_rows_allowed(tokens)" in src


@pytest.mark.parametrize(
    "tokens,limit,expected",
    [
        (384, 384, True),
        (385, 384, False),
        (0, 384, False),
        (192, 96, False),
        (96, 96, True),
        (512, 1024, True),
    ],
)
def test_maxima_rows_boundary_and_override(monkeypatch, tokens, limit, expected):
    """The cap is inclusive, zero rows never engage, and MAX_ROWS overrides the default."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    monkeypatch.setattr(
        tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS, "get", lambda: limit
    )
    assert selection.maxima_rows_allowed(tokens) is expected


def test_maxima_max_rows_default_is_384():
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.default == 384


# SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND. The SparseCore selection needs a TPU,
# so a JAX stand-in replaces select_fp8_indexer_jax; like the pipelined path, it
# is wrong on ungrouped rows once query_start_loc is supplied.
_PAGE, _TOPK, _BLOCK = 128, 512, 8


def _stand_in_select(
    q8, banks, pages, weights, lengths, candidates, requests, batch_max,
    layout_args, topk, block_size, candidate_write, sparse_logits, unordered,
    score_width, *, query_start_loc=None, compact=False,
):  # fmt: skip
    width, publish = score_width, candidate_write
    rows = pages.shape[0]
    safe = jnp.where(requests >= 0, jnp.minimum(requests, rows - 1), rows - 1)
    if not isinstance(lengths, jax.core.Tracer):
        # The scorer's preconditions (checked when run eagerly).
        assert int(batch_max.max()) == int(lengths.max()), "batch_max != longest row"
        if query_start_loc is not None:
            assert bool(jnp.all(safe[1:] >= safe[:-1])), (
                "ungrouped rows, explicit offsets"
            )
            # The explicit offsets are the ones the scorer would derive.
            np.testing.assert_array_equal(
                np.asarray(query_start_loc),
                np.asarray(indexer._query_start_loc(requests, rows)),
            )
    cols = jnp.arange(width)
    paged = pages[safe][:, cols // _PAGE] >= 0
    # Integer arithmetic: exact whatever XLA fuses.
    base = jax.lax.bitcast_convert_type(q8, jnp.uint8).astype(jnp.int32).sum((1, 2))
    base = base + (jax.lax.bitcast_convert_type(weights, jnp.int32) & 255).sum(-1)
    scores = ((base[:, None] * (cols[None, :] + 1) + paged) % 1009).astype(jnp.float32)
    scores = jnp.where(cols[None, :] < lengths[:, None], scores, -jnp.inf)
    values, ids = jax.lax.top_k(scores, min(topk, width))
    selected = jnp.where(values > -jnp.inf, ids, -1).astype(jnp.int32)
    published = candidates
    if publish:
        published = jnp.sort(selected[:, : candidates.shape[1]] // block_size, -1)
    if query_start_loc is not None:
        grouped = jnp.all(safe[1:] >= safe[:-1])
        selected = jnp.where(grouped, selected, 12345)
    return selected, published


def _select_inputs(case, publish):
    rng = np.random.default_rng(7)
    tokens, rows, cols = 12, 4, 8
    width = cols * _PAGE
    requests = np.repeat(np.arange(rows), 3).astype(np.int32)
    requests[-2:] = -1
    lengths = rng.integers(600, width, tokens).astype(np.int32)
    if case == "short":
        lengths = rng.integers(0, _TOPK + 1, tokens).astype(np.int32)
    elif case == "idle":
        requests[:] = -1
        lengths[:] = 0
    elif case == "ungrouped":
        requests[:3], requests[3:6] = 1, 0
    elif case == "holes":
        # Invalid rows (cache slot 0) are -1 in place, inside the batch.
        requests[0], requests[4] = -1, -1
    count = _TOPK // _BLOCK if publish else 1
    return (
        jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.bfloat16),
        jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32),
        jnp.zeros((16, 128), jnp.int32),
        jnp.asarray(rng.integers(0, 16, (rows, cols)), jnp.int32),
        jnp.asarray(requests),
        jnp.asarray(lengths),
        jnp.full((tokens, count), -1, jnp.int32),
        16,
        33,
        0,
        _PAGE,
        _TOPK,
        _BLOCK,
        publish,
        False,
    )


@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
@pytest.mark.parametrize("case", ["long", "short", "idle", "ungrouped"])
def test_sc_outside_cond_selects_bitwise_like_the_cond(monkeypatch, case, publish):
    """Every rank kind gets today's selected and published ids: long grouped
    batches from the lifted path, short and idle batches every visible id, long
    ungrouped batches today's scored path."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
    args = _select_inputs(case, publish)
    arrays, static = args[:7], args[7:]
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND
    with switch.override(False):
        want = jax.jit(lambda *a: indexer._select(*a, *static))(*arrays)
    with switch.override(True):
        got = jax.jit(lambda *a: indexer._select(*a, *static))(*arrays)
        # Eagerly, so the stand-in checks the inputs every scoring call gets.
        with jax.disable_jit():
            eager = indexer._select(*args)
    for w, g, e in zip(want, got, eager):
        assert w.dtype == g.dtype
        np.testing.assert_array_equal(np.asarray(w), np.asarray(g))
        np.testing.assert_array_equal(np.asarray(w), np.asarray(e))


def _top_k_outside_cond(jaxpr) -> bool:
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "top_k":
            return True
        if eqn.primitive.name == "pjit" and _top_k_outside_cond(
            eqn.params["jaxpr"].jaxpr
        ):
            return True
    return False


def test_sc_outside_cond_keeps_the_selection_out_of_conds(monkeypatch):
    """The point of the switch: the selection (the stand-in's top_k) is no
    longer only inside a lax.cond, where XLA cannot overlap its waits."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
    args = _select_inputs("long", True)
    arrays, static = args[:7], args[7:]
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND
    for on in (False, True):
        with switch.override(on):
            jaxpr = jax.make_jaxpr(lambda *a: indexer._select(*a, *static))(*arrays)
        assert _top_k_outside_cond(jaxpr.jaxpr) is on


# SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE (with SC_OUTSIDE_COND): no conditional at
# all in the select of plain and publishing layers; grouped rows by contract.
@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
@pytest.mark.parametrize("case", ["long", "short", "idle", "holes"])
def test_branch_free_selects_bitwise_like_the_cond(monkeypatch, case, publish):
    """Every rank kind gets today's selected and published ids, including
    batches with invalid (-1) rows inside them."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
    args = _select_inputs(case, publish)
    arrays, static = args[:7], args[7:]
    lifted = tpu_envs.SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND
    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    with lifted.override(False):
        want = jax.jit(lambda *a: indexer._select(*a, *static))(*arrays)
    with lifted.override(True), free.override(True):
        got = jax.jit(lambda *a: indexer._select(*a, *static))(*arrays)
        with jax.disable_jit():
            eager = indexer._select(*args)
    for w, g, e in zip(want, got, eager):
        assert w.dtype == g.dtype
        np.testing.assert_array_equal(np.asarray(w), np.asarray(g))
        np.testing.assert_array_equal(np.asarray(w), np.asarray(e))


def _conds(jaxpr) -> int:
    try:
        from jax.extend.core import jaxprs_in_params
    except ImportError:  # older JAX
        jaxprs_in_params = jax.core.jaxprs_in_params
    n = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
            n += 1
        for sub in jaxprs_in_params(eqn.params):
            n += _conds(sub)
    return n


@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
def test_branch_free_select_has_no_conditional(monkeypatch, publish):
    """The point of the switch: every conditional costs device time whether or not
    its branch runs; SC_OUTSIDE_COND alone keeps a fallback one per layer."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
    args = _select_inputs("long", publish)
    arrays, static = args[:7], args[7:]
    lifted = tpu_envs.SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND
    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    counts = {}
    for name, on_free in (("lifted", False), ("free", True)):
        with lifted.override(True), free.override(on_free):
            jaxpr = jax.make_jaxpr(lambda *a: indexer._select(*a, *static))(*arrays)
        counts[name] = _conds(jaxpr.jaxpr)
    assert counts["lifted"] >= 1
    assert counts["free"] == 0


def test_branch_free_default_off():
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE.default is False


def test_branch_free_implies_sc_outside_cond_and_skips_extend_programs(monkeypatch):
    """BRANCH_FREE alone engages the lifted path; programs above
    IDX_MAXIMA_MAX_ROWS rows (extend) keep today's cond."""
    from sglang_tpu.envs import envs as tpu_envs

    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    with free.override(True):
        assert indexer._sc_outside_cond(consume=False, tokens=6, width=1024)
        assert indexer._sc_outside_cond(consume=False, tokens=rows, width=1024)
        assert not indexer._sc_outside_cond(consume=False, tokens=rows + 1, width=1024)
        assert not indexer._sc_outside_cond(consume=True, tokens=6, width=1024)
    assert not indexer._sc_outside_cond(consume=False, tokens=6, width=1024)


# SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS: the prepared-candidate select
# of consumer layers runs with no conditional.
def _stand_in_scored(q, weights, lengths, gathered, topk, block_size, unordered, width):
    """Deterministic integer 'scores' -> top ids within each row's length (exact)."""
    rows = q.shape[0]
    k = min(topk, width)
    base = jax.lax.bitcast_convert_type(q, jnp.uint8).astype(jnp.int32).sum((1, 2))
    cols = jnp.arange(width)
    scores = (base[:, None] * (cols[None, :] + 3)) % 997
    scores = jnp.where(cols[None, :] < lengths[:, None], scores, -1)
    _, ids = jax.lax.top_k(scores, k)
    vals = jnp.take_along_axis(scores, ids, 1)
    return jnp.where(vals >= 0, ids, -1).astype(jnp.int32).reshape(rows, k)


def _prepared_inputs(case):
    from sglang_tpu.kernels.index_selection.fp8.cache import (
        quantize_index_rows,
    )

    rng = np.random.default_rng(13)
    tokens, width = 12, 4096
    q8, scales, _ = quantize_index_rows(
        jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.bfloat16)
    )
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32) * scales
    lengths = rng.integers(600, width, tokens).astype(np.int32)
    valid = np.ones(tokens, bool)
    if case == "short":
        lengths = rng.integers(0, _TOPK + 1, tokens).astype(np.int32)
    elif case == "idle":
        lengths[:], valid[:] = 0, False
    elif case in ("at_topk", "above_topk"):
        # The short/scored boundary: max length exactly topk (short) or topk + 1.
        lengths = rng.integers(0, _TOPK, tokens).astype(np.int32)
        lengths[3] = _TOPK if case == "at_topk" else _TOPK + 1
    elif case == "holes":
        # Invalid rows keep raw lengths above topk; validity masks them first.
        valid[[2, 7]] = False
        lengths[[2, 7]] = width - 1
        lengths[valid] = rng.integers(0, _TOPK + 1, int(valid.sum()))
    gathered = (
        jnp.zeros((1, 128), jnp.int32),
        jnp.zeros((tokens, 64), jnp.int32),
        jnp.zeros(2, jnp.int32),
        jnp.asarray(valid),
        jnp.zeros((tokens, 2), jnp.int32),
    )
    return q8, weights, jnp.asarray(lengths), gathered, width


@pytest.mark.parametrize(
    "case", ["long", "short", "idle", "at_topk", "above_topk", "holes"]
)
def test_branch_free_consumers_bitwise_like_the_cond(monkeypatch, case):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    q8, weights, lengths, gathered, width = _prepared_inputs(case)
    run = lambda: jax.jit(  # noqa: E731
        lambda q, w, n, g: selection.select_fp8_prepared(
            q, w, n, g, _TOPK, _BLOCK, True, width
        )
    )(q8, weights, lengths, gathered)
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS
    with switch.override(False):
        want = run()
    with switch.override(True):
        got = run()
    assert want.dtype == got.dtype
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))


def test_branch_free_consumers_have_no_conditional(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    q8, weights, lengths, gathered, width = _prepared_inputs("long")
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS
    assert switch.default is False
    counts = {}
    for on in (False, True):
        with switch.override(on):
            jaxpr = jax.make_jaxpr(
                lambda q, w, n, g: selection.select_fp8_prepared(
                    q, w, n, g, _TOPK, _BLOCK, True, width
                )
            )(q8, weights, lengths, gathered)
        counts[on] = _conds(jaxpr.jaxpr)
    assert counts[False] >= 1 and counts[True] == 0


def test_branch_free_consumers_decode_programs_only():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS
    rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    with switch.override(True):
        assert selection._branch_free_consumers(6)
        assert selection._branch_free_consumers(rows)
        assert not selection._branch_free_consumers(rows + 1)
        assert not selection._branch_free_consumers(0)
    with switch.override(False):
        assert not selection._branch_free_consumers(6)


# SGLANG_TPU_DSV41_IDX_EVEN_ROWS: decode programs above the untiled score cap
# split their rows evenly, so they keep the pipelined path.
@pytest.mark.parametrize(
    "tokens, limit, chunk, want",
    [
        (144, 128, 48, 48),  # c256 b24 at the 1M publisher
        (192, 128, 96, 96),  # b32
        (288, 256, 96, 96),  # b48 at a 512K plain layer
        (384, 256, 96, 192),  # b64
        (160, 128, 160, None),  # chunk is the whole program: nothing to split
        (96, 128, 96, None),
    ],
)
def test_even_untiled_rows(tokens, limit, chunk, want):
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates.selection import (
        even_untiled_rows,
    )

    got = even_untiled_rows(tokens, limit, chunk)
    assert got == want
    if got is not None:
        assert tokens % got == 0 and got % chunk == 0 and got <= limit


def test_even_rows_gate(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import selection

    monkeypatch.setattr(selection, "indexer_query_rows", lambda tokens, tile: 48)
    even = tpu_envs.SGLANG_TPU_DSV41_IDX_EVEN_ROWS
    assert even.default is False
    with even.override(False):
        assert selection._even_untiled_rows(144, 128) is None
    with even.override(True):
        assert selection._even_untiled_rows(144, 128) == 48
        # Never for extend programs.
        rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
        assert selection._even_untiled_rows(rows + 96, 128) is None
