# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 indexer ops, gates, fused top-k, and branch-free paths."""

import importlib.util
import inspect
import logging
import os
import sys

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="requires JAX")

if _HAS_JAX:
    import jax
    import jax.numpy as jnp

    from sglang_tpu.kernels.index_selection import selection, streaming_topk
    from sglang_tpu.models.deepseek_v41.ops import indexer


def test_indexer_env_flag_defaults():
    """Pure-Python check of promoted vs opt-in DSv4.1 indexer flags."""
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA.default is True
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_SITES.default == "all"
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.default == 384
    assert tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE.default is True
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_SCORER_V382.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS.default == 0
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL.default is False
    assert tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.default is False
    assert tpu_envs.SGLANG_TPU_SCTOPK_ROW_GROUPS.default == 0
    assert tpu_envs.SGLANG_TPU_SCTOPK_SINGLE_CORE.default is False


@needs_jax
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
            dtype=jnp.int32,
        ),
    )


@needs_jax
@pytest.mark.parametrize(
    "tokens,limit,chunk,expected",
    [
        (144, 128, 48, 48),
        (192, 128, 96, 96),
        (288, 128, 96, 96),
        (288, 256, 96, 96),
        (384, 256, 96, 192),
        (256, 128, 96, None),
        (160, 128, 160, None),
        (96, 128, 96, None),
    ],
)
def test_even_untiled_rows(tokens, limit, chunk, expected):
    got = selection.even_untiled_rows(tokens, limit, chunk)
    assert got == expected
    if got is not None:
        assert tokens % got == 0 and got % chunk == 0 and got <= limit


@needs_jax
@pytest.mark.parametrize("width", [65536, 524288, 1048576, 131072])
def test_streaming_topk_config_wide_contexts(width):
    cfg = streaming_topk._streaming_topk_config(7, width, 512, 16)
    assert cfg == streaming_topk.StreamingTopKConfig(4, 8, True)


@needs_jax
def test_streaming_topk_config_bounds_bitonic_for_large_k():
    cfg = streaming_topk._streaming_topk_config(7, 131072, 2048, 16)
    assert cfg == streaming_topk.StreamingTopKConfig(4, 8, False)


@needs_jax
def test_compact_ids_matches_ops_compact():
    """selection.compact_ids is the ops-level _compact."""
    rng = np.random.default_rng(0)
    ids = rng.integers(-1, 1 << 20, size=(37, 512)).astype(np.int32)
    ids[3] = -1
    ids[5, ::2] = -1
    np.testing.assert_array_equal(
        np.asarray(selection.compact_ids(jnp.asarray(ids))),
        np.asarray(indexer._compact(jnp.asarray(ids))),
    )
    already = np.asarray(indexer._compact(jnp.asarray(ids)))
    np.testing.assert_array_equal(
        np.asarray(selection.compact_ids(jnp.asarray(already))), already
    )


@needs_jax
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_maxima_never_engages_on_extend_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert not selection.maxima_rows_allowed(tokens)


@needs_jax
@pytest.mark.parametrize("tokens", [6, 12, 48, 96, 192, 384])
def test_maxima_engages_on_verify_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert selection.maxima_rows_allowed(tokens)
    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: False)
    assert not selection.maxima_rows_allowed(tokens)


@needs_jax
def test_maxima_gate_is_wired_into_selection():
    src = inspect.getsource(selection._select_topk_indices)
    assert "maxima_env = decode_tiles and maxima_rows_allowed(tokens)" in src


@needs_jax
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

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    monkeypatch.setattr(
        tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS, "get", lambda: limit
    )
    assert selection.maxima_rows_allowed(tokens) is expected


# SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE. The SparseCore selection needs a TPU,
# so a JAX stand-in replaces select_indices_and_blocks; like the pipelined path,
# it is wrong on ungrouped rows once query_start_loc is supplied.
_PAGE, _TOPK, _BLOCK = 128, 512, 8


def _stand_in_select(
    q8,
    cache,
    pages,
    weights,
    lengths,
    candidates,
    requests,
    batch_max,
    topk,
    block_size,
    candidate_write,
    unordered,
    score_width,
    *,
    query_start_loc=None,
    page_stride=None,
    compact=False,
):
    del cache, unordered, page_stride, compact
    width, publish = score_width, candidate_write
    rows = pages.shape[0]
    safe = jnp.where(requests >= 0, jnp.minimum(requests, rows - 1), rows - 1)
    if not isinstance(lengths, jax.core.Tracer):
        assert int(batch_max.max()) == int(lengths.max()), "batch_max != longest row"
        if query_start_loc is not None:
            assert bool(jnp.all(safe[1:] >= safe[:-1])), (
                "ungrouped rows, explicit offsets"
            )
            np.testing.assert_array_equal(
                np.asarray(query_start_loc),
                np.asarray(indexer._query_start_loc(requests, rows)),
            )
    cols = jnp.arange(width)
    paged = pages[safe][:, cols // _PAGE] >= 0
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
        jnp.zeros((16 * 36, _PAGE), jnp.int32),
        jnp.asarray(rng.integers(0, 16, (rows, cols)), jnp.int32),
        jnp.asarray(requests),
        jnp.asarray(lengths),
        jnp.full((tokens, count), -1, jnp.int32),
        _TOPK,
        _BLOCK,
        publish,
        36,
    )


def _top_k_outside_cond(jaxpr) -> bool:
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "top_k":
            return True
        if eqn.primitive.name == "pjit" and _top_k_outside_cond(
            eqn.params["jaxpr"].jaxpr
        ):
            return True
    return False


@needs_jax
def test_branch_free_keeps_the_selection_out_of_conds(monkeypatch):
    """The selection (the stand-in's top_k) is no longer only inside a
    lax.cond, where XLA cannot overlap its waits."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_indices_and_blocks", _stand_in_select)
    args = _select_inputs("long", True)
    arrays, static = args[:7], args[7:]
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    for on in (False, True):
        with switch.override(on):
            jaxpr = jax.make_jaxpr(lambda *a: indexer._select(*a, *static))(*arrays)
        assert _top_k_outside_cond(jaxpr.jaxpr) is on


@needs_jax
@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
@pytest.mark.parametrize("case", ["long", "short", "idle", "holes"])
def test_branch_free_selects_bitwise_like_the_cond(monkeypatch, case, publish):
    """Every rank kind gets the same selected and published ids, including
    batches with invalid (-1) rows inside them."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_indices_and_blocks", _stand_in_select)
    args = _select_inputs(case, publish)
    arrays, static = args[:7], args[7:]
    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    with free.override(False):
        want = jax.jit(lambda *a: indexer._select(*a, *static))(*arrays)
    with free.override(True):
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


@needs_jax
@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
def test_branch_free_select_has_no_conditional(monkeypatch, publish):
    """The point of the switch: every conditional costs device time whether or not
    its branch runs."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_indices_and_blocks", _stand_in_select)
    args = _select_inputs("long", publish)
    arrays, static = args[:7], args[7:]
    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    counts = {}
    for on in (False, True):
        with free.override(on):
            jaxpr = jax.make_jaxpr(lambda *a: indexer._select(*a, *static))(*arrays)
        counts[on] = _conds(jaxpr.jaxpr)
    assert counts[False] >= 1
    assert counts[True] == 0


@needs_jax
def test_branch_free_implies_sc_outside_cond_and_skips_extend_programs():
    """BRANCH_FREE alone engages the lifted path; programs above
    IDX_MAXIMA_MAX_ROWS rows (extend) keep the cond."""
    from sglang_tpu.envs import envs as tpu_envs

    free = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    with free.override(True):
        assert indexer._sc_outside_cond(consume=False, tokens=6, width=1024)
        assert indexer._sc_outside_cond(consume=False, tokens=rows, width=1024)
        assert not indexer._sc_outside_cond(consume=False, tokens=rows + 1, width=1024)
        assert not indexer._sc_outside_cond(consume=True, tokens=6, width=1024)
    with free.override(False):
        assert not indexer._sc_outside_cond(consume=False, tokens=6, width=1024)


# Decode / verify programs: the prepared-candidate select of consumer layers
# runs with no conditional; extend programs keep the cond.
def _stand_in_scored(q, weights, lengths, gathered, topk, block_size, unordered, width):
    """Deterministic integer 'scores' -> top ids within each row's length (exact)."""
    del weights, gathered, block_size, unordered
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
    from sglang_tpu.kernels.index_selection.fp8.cache import quantize_index_rows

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
        lengths = rng.integers(0, _TOPK, tokens).astype(np.int32)
        lengths[3] = _TOPK if case == "at_topk" else _TOPK + 1
    elif case == "holes":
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


@needs_jax
@pytest.mark.parametrize(
    "case", ["long", "short", "idle", "at_topk", "above_topk", "holes"]
)
def test_branch_free_consumers_bitwise_like_the_cond(monkeypatch, case):
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import (
        selection as cand_selection,
    )

    monkeypatch.setattr(
        cand_selection, "_score_and_select_candidates", _stand_in_scored
    )
    q8, weights, lengths, gathered, width = _prepared_inputs(case)
    run = lambda: jax.jit(  # noqa: E731
        lambda q, w, n, g: cand_selection.select_from_prepared_candidates(
            q, w, n, g, _TOPK, _BLOCK, True, width
        )
    )(q8, weights, lengths, gathered)
    got = run()
    monkeypatch.setattr(cand_selection, "_branch_free_consumers", lambda rows: False)
    want = run()
    assert want.dtype == got.dtype
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))


@needs_jax
def test_branch_free_consumers_have_no_conditional(monkeypatch):
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import (
        selection as cand_selection,
    )

    monkeypatch.setattr(
        cand_selection, "_score_and_select_candidates", _stand_in_scored
    )
    q8, weights, lengths, gathered, width = _prepared_inputs("long")

    def conds():
        jaxpr = jax.make_jaxpr(
            lambda q, w, n, g: cand_selection.select_from_prepared_candidates(
                q, w, n, g, _TOPK, _BLOCK, True, width
            )
        )(q8, weights, lengths, gathered)
        return _conds(jaxpr.jaxpr)

    assert conds() == 0
    monkeypatch.setattr(cand_selection, "_branch_free_consumers", lambda rows: False)
    assert conds() >= 1


@needs_jax
def test_branch_free_consumers_decode_programs_only():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import (
        selection as cand_selection,
    )

    rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    assert cand_selection._branch_free_consumers(6)
    assert cand_selection._branch_free_consumers(rows)
    assert not cand_selection._branch_free_consumers(rows + 1)
    assert not cand_selection._branch_free_consumers(0)


@needs_jax
def test_query_start_loc_handles_trailing_and_inplace_holes():
    trailing = jnp.array([0, 0, 1, 1, -1, -1], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(selection._query_start_loc(trailing, 4)),
        np.array([0, 2, 4, 4, 6], dtype=jnp.int32),
    )
    idle = jnp.array([-1, -1, -1, -1], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(selection._query_start_loc(idle, 4)),
        np.array([0, 0, 0, 0, 4], dtype=jnp.int32),
    )
    holes = jnp.array([-1, 0, 0, 1, -1, 1, 2, 2, -1], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(selection._query_start_loc(holes, 4)),
        np.array([0, 3, 6, 8, 9], dtype=jnp.int32),
    )


# SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS: candidate consumers of programs up
# to that many rows select through the TensorCore top-k fused into the scorer.
def _stand_in_fused(q, weights, lengths, gathered, topk, block, width, tables):
    del tables
    return indexer._compact(
        _stand_in_scored(q, weights, lengths, gathered, topk, block, True, width)
    )


@needs_jax
@pytest.mark.parametrize(
    "case", ["long", "short", "idle", "at_topk", "above_topk", "holes"]
)
@pytest.mark.parametrize("branch_free", [True, False])
def test_fused_topk_select_wraps_the_scorer_like_the_sparsecore_select(
    monkeypatch, case, branch_free
):
    """select_fp8_prepared_topk takes the short / scored decision, the validity
    mask and the branch-free form exactly as select_from_prepared_candidates +
    _compact."""
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import (
        selection as cand_selection,
    )

    monkeypatch.setattr(
        cand_selection, "_score_and_select_candidates", _stand_in_scored
    )
    monkeypatch.setattr(cand_selection, "_score_and_select_fused", _stand_in_fused)
    monkeypatch.setattr(
        cand_selection, "_branch_free_consumers", lambda rows: branch_free
    )
    q8, weights, lengths, gathered, width = _prepared_inputs(case)
    want = jax.jit(
        lambda q, w, n, g: indexer._compact(
            cand_selection.select_from_prepared_candidates(
                q, w, n, g, _TOPK, _BLOCK, True, width
            )
        )
    )(q8, weights, lengths, gathered)
    got = jax.jit(
        lambda q, w, n, g: cand_selection.select_fp8_prepared_topk(
            q, w, n, g, _TOPK, _BLOCK, width
        )
    )(q8, weights, lengths, gathered)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))


@needs_jax
def test_fused_topk_gate(caplog):
    """Off by default; on, only programs of at most MAX_ROWS rows whose k is
    the fused kernel's (a power of two, a multiple of 128) take it, and the
    torch op dispatches to select_prepared_topk with one engagement line per
    rows and decision."""
    import torch

    from sglang_tpu import compile_cache
    from sglang_tpu.envs import envs as tpu_envs

    flag = tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS
    assert flag.default == 0
    _, fields = compile_cache._scan_kernel_sources(compile_cache.kernel_source_roots())
    assert flag.name in fields and flag.name not in compile_cache._ENV_FIELDS_NOT_KEYED
    shape = dict(count=2048, block_size=8, width=1 << 20, topk=512)
    assert indexer.fused_topk_reason(rows=6, **shape) == "off"
    calls = []

    def fake_op(name):
        return lambda *args: calls.append((name, args[-3:])) or name

    q = lambda rows: torch.zeros(rows, 32, 128)  # noqa: E731
    prepared = (torch.zeros(1), torch.zeros(6, 2048, dtype=torch.int32))
    indexer._FUSED_TOPK_LOGGED.clear()
    with flag.override(6), caplog.at_level(logging.INFO):
        assert indexer.fused_topk_reason(rows=6, **shape) is None
        assert indexer.fused_topk_reason(rows=12, **shape) == "rows>6"
        assert indexer.fused_topk_reason(rows=6, **{**shape, "count": 48}) == "k=384"
        assert indexer.fused_topk_reason(rows=6, **{**shape, "width": 300}) == "k=300"
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(indexer, "_op", fake_op)
            for rows in (6, 6, 12):
                indexer.select_prepared(
                    q(rows),
                    torch.zeros(rows, 32),
                    torch.zeros(rows),
                    prepared,
                    width=1 << 20,
                )
    assert [name for name, _ in calls] == [
        "select_prepared_topk",
        "select_prepared_topk",
        "select_prepared",
    ]
    assert calls[0][1] == (1 << 20, 512, 8)
    lines = [
        r.getMessage() for r in caplog.records if "idx_fused_topk" in r.getMessage()
    ]
    assert [line.split("[dsv41] ", 1)[1] for line in lines] == [
        "site=idx_fused_topk rows=6 used=True",
        "site=idx_fused_topk rows=12 used=False why=rows>6",
    ]


def _top_ids_in_visit_order(scores, block_ids, order, k, block):
    """Sorted logical IDs of each row's top-k finite scores, ties in `order`."""
    width = scores.shape[1]
    position = np.empty(width, np.int64)
    position[np.concatenate([np.arange(s, s + n) for s, n in order])] = np.arange(width)
    out = np.full((scores.shape[0], k), -1, np.int32)
    for row in range(scores.shape[0]):
        cols = np.flatnonzero(np.isfinite(scores[row]))
        picked = cols[np.lexsort((position[cols], -scores[row, cols]))[:k]]
        ids = np.sort(block_ids[row, picked // block] * block + picked % block)
        out[row, : ids.size] = ids
    return out


@needs_jax
def test_fused_select_rows_takes_ties_in_the_sparsecore_visit_order():
    """fused_topk.select_rows ranks ties at the k-th score across score rows by
    the visit order it is given."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.kernels.index_selection.fp8 import fused_topk

    rows, width, k, block = 2, 2048 * 8, 512, 8
    order = streaming_topk.unordered_visit_order(width, k, generation=7)
    rng = np.random.default_rng(3)
    scores = rng.integers(0, 40, (rows, width)).astype(np.float32) / 8
    scores[:, :8192] -= 1000.0
    scores[rng.random((rows, width)) < 0.2] = -np.inf
    block_ids = np.full((rows, width // block), -1, np.int32)
    splits = []
    for row in range(rows):
        used = width // block - 40
        split = int(rng.integers(1, used))
        ids = rng.choice(1 << 17, used, replace=False)
        block_ids[row, :split] = np.sort(ids[:split])
        block_ids[row, split:used] = np.sort(ids[split:])
        scores[row, used * block :] = -np.inf
        splits.append(split * block)
    keys = fused_topk.order_keys(jnp.asarray(scores)).reshape(rows, -1, 128)
    tables = fused_topk.candidate_byte_table(jnp.asarray(block_ids), block)

    def kernel(keys_ref, tables_ref, out_ref):
        selected = fused_topk.select_rows(
            keys_ref,
            splits,
            [tables_ref[r] for r in range(rows)],
            k=k,
            block=block,
            visit_order=order,
        )
        for r in range(rows):
            for c, chunk in enumerate(selected[r]):
                out_ref[r : r + 1, c * 128 : (c + 1) * 128] = chunk

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    with pltpu.force_tpu_interpret_mode():
        got = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((rows, k), jnp.int32),
            in_specs=[vmem, vmem],
            out_specs=vmem,
        )(keys, tables)
    want = _top_ids_in_visit_order(scores, block_ids, order, k, block)
    by_column = _top_ids_in_visit_order(scores, block_ids, ((0, width),), k, block)
    assert np.any(want != by_column), "fixture does not tell the orders apart"
    np.testing.assert_array_equal(np.asarray(got), want)


def _primitives(eqn) -> list:
    """``eqn``'s primitive and those of the jaxprs inside it, in order."""
    try:
        from jax.extend.core import jaxprs_in_params
    except ImportError:  # older JAX
        jaxprs_in_params = jax.core.jaxprs_in_params
    out = [eqn.primitive.name]
    for sub in jaxprs_in_params(eqn.params):
        for inner in sub.eqns:
            out += _primitives(inner)
    return out


@needs_jax
def test_fenced_consumer_select_is_bitwise_and_fences_the_raw_ids(monkeypatch):
    """The fenced select returns the plain select's IDs and the fenced tensor
    bit for bit, and the barrier holds the IDs before their sort."""
    from sglang_tpu.models.deepseek_v41.kernels.index_candidates import (
        selection as cand_selection,
    )

    monkeypatch.setattr(
        cand_selection, "_score_and_select_candidates", _stand_in_scored
    )
    q8, weights, lengths, gathered, width = _prepared_inputs("long")
    rng = np.random.default_rng(5)
    q = jnp.asarray(rng.normal(size=q8.shape), jnp.bfloat16)
    pool = jnp.asarray(rng.normal(size=(2, 64, 512)), jnp.bfloat16)
    static = (width, _TOPK, _BLOCK)
    want = jax.jit(lambda *a: indexer._select_prepared(*a, *static))(
        q, weights, lengths, *gathered
    )
    fenced = lambda *a: indexer._select_prepared_fenced(*a, *static)  # noqa: E731
    got, passed = jax.jit(fenced)(q, weights, lengths, *gathered, pool)
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))
    np.testing.assert_array_equal(
        np.asarray(pool).view(np.uint16), np.asarray(passed).view(np.uint16)
    )
    eqns = jax.make_jaxpr(fenced)(q, weights, lengths, *gathered, pool).jaxpr.eqns
    names = [_primitives(e) for e in eqns]
    barrier = names.index(["optimization_barrier"])
    assert not any("sort" in n for n in names[:barrier])
    assert any("sort" in n for n in names[barrier:])
    assert eqns[barrier].invars[1].aval.shape == pool.shape


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
