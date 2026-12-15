# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 indexer page-table masking."""

import importlib.util
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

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
    from sglang_tpu.kernels.deepseek_v41.index_selection.selection import compact_ids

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
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert not selection.maxima_rows_allowed(tokens)


@pytest.mark.parametrize("tokens", [6, 12, 48, 96, 192, 384])
def test_maxima_engages_on_verify_programs(monkeypatch, tokens):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    assert selection.maxima_rows_allowed(tokens)
    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: False)
    assert not selection.maxima_rows_allowed(tokens)


def test_maxima_gate_is_wired_into_selection():
    import inspect

    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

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
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA, "get", lambda: True)
    monkeypatch.setattr(
        tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS, "get", lambda: limit
    )
    assert selection.maxima_rows_allowed(tokens) is expected


# SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE. The SparseCore selection needs a TPU,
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


def _top_k_outside_cond(jaxpr) -> bool:
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "top_k":
            return True
        if eqn.primitive.name == "pjit" and _top_k_outside_cond(
            eqn.params["jaxpr"].jaxpr
        ):
            return True
    return False


def test_branch_free_keeps_the_selection_out_of_conds(monkeypatch):
    """The selection (the stand-in's top_k) is no longer only inside a
    lax.cond, where XLA cannot overlap its waits."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
    args = _select_inputs("long", True)
    arrays, static = args[:7], args[7:]
    switch = tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE
    for on in (False, True):
        with switch.override(on):
            jaxpr = jax.make_jaxpr(lambda *a: indexer._select(*a, *static))(*arrays)
        assert _top_k_outside_cond(jaxpr.jaxpr) is on


# No conditional at all in the select of plain and publishing layers; grouped
# rows by contract.
@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
@pytest.mark.parametrize("case", ["long", "short", "idle", "holes"])
def test_branch_free_selects_bitwise_like_the_cond(monkeypatch, case, publish):
    """Every rank kind gets today's selected and published ids, including
    batches with invalid (-1) rows inside them."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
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


@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
def test_branch_free_select_has_no_conditional(monkeypatch, publish):
    """The point of the switch: every conditional costs device time whether or not
    its branch runs."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(indexer, "select_fp8_indexer_jax", _stand_in_select)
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


# Decode / verify programs: the prepared-candidate select of consumer layers
# runs with no conditional; extend programs keep the cond.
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
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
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
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    q8, weights, lengths, gathered, width = _prepared_inputs(case)
    run = lambda: jax.jit(  # noqa: E731
        lambda q, w, n, g: selection.select_fp8_prepared(
            q, w, n, g, _TOPK, _BLOCK, True, width
        )
    )(q8, weights, lengths, gathered)
    got = run()
    monkeypatch.setattr(selection, "_branch_free_consumers", lambda rows: False)
    want = run()
    assert want.dtype == got.dtype
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))


def test_branch_free_consumers_have_no_conditional(monkeypatch):
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    q8, weights, lengths, gathered, width = _prepared_inputs("long")

    def conds():
        jaxpr = jax.make_jaxpr(
            lambda q, w, n, g: selection.select_fp8_prepared(
                q, w, n, g, _TOPK, _BLOCK, True, width
            )
        )(q8, weights, lengths, gathered)
        return _conds(jaxpr.jaxpr)

    assert conds() == 0
    monkeypatch.setattr(selection, "_branch_free_consumers", lambda rows: False)
    assert conds() >= 1


def test_branch_free_consumers_decode_programs_only():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
    assert selection._branch_free_consumers(6)
    assert selection._branch_free_consumers(rows)
    assert not selection._branch_free_consumers(rows + 1)
    assert not selection._branch_free_consumers(0)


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
    from sglang_tpu.kernels.deepseek_v41.index_selection.selection import (
        even_untiled_rows,
    )

    got = even_untiled_rows(tokens, limit, chunk)
    assert got == want
    if got is not None:
        assert tokens % got == 0 and got % chunk == 0 and got <= limit


def test_even_rows_gate_and_tile8_coexist(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(selection, "indexer_query_rows", lambda tokens, tile: 48)
    even = tpu_envs.SGLANG_TPU_DSV41_IDX_EVEN_ROWS
    assert even.default is False
    with even.override(False):
        assert selection._even_untiled_rows(144, 128) is None
    with even.override(True):
        assert selection._even_untiled_rows(144, 128) == 48
        # Also with the prefill tile-8 option (it keeps applying to extends);
        # never for extend programs.
        with tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8.override(True):
            assert selection._even_untiled_rows(144, 128) == 48
        rows = tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS.get()
        assert selection._even_untiled_rows(rows + 96, 128) is None


# SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS: candidate consumers of programs up to
# that many rows select through the TensorCore top-k fused into the scorer.
def _stand_in_fused(q, weights, lengths, gathered, topk, block, width, tables):
    return indexer._compact(
        _stand_in_scored(q, weights, lengths, gathered, topk, block, True, width)
    )


@pytest.mark.parametrize(
    "case", ["long", "short", "idle", "at_topk", "above_topk", "holes"]
)
@pytest.mark.parametrize("branch_free", [True, False])
def test_fused_topk_select_wraps_the_scorer_like_the_sparsecore_select(
    monkeypatch, case, branch_free
):
    """select_fp8_prepared_topk takes the short / scored decision, the validity
    mask and the branch-free form exactly as select_fp8_prepared + _compact (the
    scorers are stand-ins: the fused kernel's own check runs on TPU)."""
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    monkeypatch.setattr(selection, "_score_and_select_fused", _stand_in_fused)
    monkeypatch.setattr(selection, "_branch_free_consumers", lambda rows: branch_free)
    q8, weights, lengths, gathered, width = _prepared_inputs(case)
    want = jax.jit(
        lambda q, w, n, g: indexer._compact(
            selection.select_fp8_prepared(q, w, n, g, _TOPK, _BLOCK, True, width)
        )
    )(q8, weights, lengths, gathered)
    got = jax.jit(
        lambda q, w, n, g: selection.select_fp8_prepared_topk(
            q, w, n, g, _TOPK, _BLOCK, width
        )
    )(q8, weights, lengths, gathered)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(np.asarray(want), np.asarray(got))


def test_fused_topk_gate(caplog):
    """Off by default; on, only programs of at most MAX_ROWS rows whose k is
    the fused kernel's (a power of two, a multiple of 128) take it, and the
    torch op dispatches to select_prepared_topk with one engagement line per
    rows and decision."""
    import logging

    import torch

    from sglang_tpu import compile_cache
    from sglang_tpu.envs import envs as tpu_envs

    flag = tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS
    assert flag.default == 0
    # It changes the lowered selection: compile_cache must key it (F-0086).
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
                    q(rows), torch.zeros(rows, 32), torch.zeros(rows), prepared,
                    width=1 << 20,
                )  # fmt: skip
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


def test_fused_select_rows_takes_ties_in_the_sparsecore_visit_order():
    """fused_topk.select_rows ranks ties at the k-th score across score rows by
    the visit order it is given. At the serving width (2048 x 8 columns) the
    SparseCore top-k scans columns 12288.. before 8192..; with the winners and
    ties only past column 8192, column order would pick other IDs."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.kernels.deepseek_v41.index_selection import streaming_topk
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import fused_topk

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
            keys_ref, splits, [tables_ref[r] for r in range(rows)], k=k,
            block=block, visit_order=order,
        )  # fmt: skip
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


# SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL: a consumer's select with independent
# TensorCore work fenced to its raw SparseCore top-k IDs (Perf Lab LF-0094).
def _fenced_inputs():
    q8, weights, lengths, gathered, width = _prepared_inputs("long")
    rng = np.random.default_rng(5)
    q = jnp.asarray(rng.normal(size=q8.shape), jnp.bfloat16)
    pool = jnp.asarray(rng.normal(size=(2, 64, 512)), jnp.bfloat16)
    return q, weights, lengths, gathered, pool, width


def test_fenced_consumer_select_is_bitwise_and_fences_the_raw_ids(monkeypatch):
    """The fenced select returns the plain select's IDs and the fenced tensor bit
    for bit, and the barrier holds the IDs before their sort: XLA fills the
    SparseCore top-k's wait only when the work is tied to that call's own output
    (LF-0094: 87% hidden at the raw IDs, 33% after the sort)."""
    from sglang_tpu.kernels.deepseek_v41.index_selection import selection

    monkeypatch.setattr(selection, "_score_and_select_candidates", _stand_in_scored)
    q, weights, lengths, gathered, pool, width = _fenced_inputs()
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


def test_backend_fills_only_the_sparsecore_top_k():
    """The attention backend's consumer select takes an armed fill only on the
    SparseCore top-k (the fenced op); the fused TensorCore top-k
    (IDX_FUSED_TOPK_MAX_ROWS) has no wait and refuses it; without a fill the
    select is today's."""
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import topk_fill
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    calls = []
    ops = SimpleNamespace(
        fused_topk_reason=indexer.fused_topk_reason,
        select_prepared=lambda *a, **k: calls.append("plain") or "plain_ids",
        select_prepared_fenced=lambda *a, **k: calls.append("fenced") or ("ids", a[4]),
    )
    pool = SimpleNamespace(index_source=lambda layer_id: 20)
    backend = SimpleNamespace(
        token_to_kv_pool=pool, indexer_ops=ops, index_topk=512,
        last_candidate_consumer={20: 36},
    )  # fmt: skip
    prepared = (torch.zeros(1), torch.zeros(1, 2048, dtype=torch.int32))
    fenced = []

    def select(rows, fill):
        metadata = SimpleNamespace(
            low_ratio={4: SimpleNamespace(lengths=torch.zeros(rows))},
            prepared_candidates={20: prepared},
        )
        with topk_fill.armed(fill):
            return DSV41TPUAttnBackend._select_prepared(
                backend, layer=SimpleNamespace(layer_id=24, compress_ratio=4),
                q=torch.zeros(rows, 32, 128), weights=torch.zeros(rows, 32),
                candidates=None, metadata=metadata, block_size=8, width=1 << 20,
            )  # fmt: skip

    def flush(fence):
        fenced.append(fence("pool"))

    with tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS.override(6):
        fill = topk_fill.Fill(flush)
        assert select(12, fill) == "ids" and fill.why is None
        fill = topk_fill.Fill(flush)
        assert select(6, fill) == "plain_ids" and fill.why == "fused_topk"
        assert select(12, None) == "plain_ids"
    assert calls == ["fenced", "plain", "plain"] and fenced == ["pool"]
    with pytest.raises(ValueError, match="no SparseCore wait"):
        with tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS.override(6):
            indexer.select_prepared_fenced(
                torch.zeros(6, 32, 128), torch.zeros(6, 32), torch.zeros(6),
                prepared, torch.zeros(1), width=1 << 20,
            )  # fmt: skip
