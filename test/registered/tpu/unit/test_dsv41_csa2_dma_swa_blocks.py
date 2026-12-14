# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS: ``prepare_swa_metadata(...,
dma_blocks=True)`` (one DMA per request for its window of block-table columns)
equals the [R, columns] gather bit for bit (metadata, bounds and write records),
at the served table width (16384 pages) and decode / extend rows, with empty
requests, padding rows, windows clamped at the table end (first page near W),
positions past the table, a table exactly as wide as the window, and a table
narrower than the window (the gather is kept). A positive control (a changed
block table) changes the metadata. On TPU the kernel runs compiled; elsewhere
in the Pallas interpreter."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy"],
)

import functools  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

PAGE = 64
CASES = [  # (tokens, requests, table width)
    (24, 4, 16384),
    (96, 16, 16384),
    (192, 32, 16384),
    (256, 64, 16384),
    (1024, 64, 16384),
    (4096, 64, 16384),
    (1024, 8, 256),  # width == the DMA's 256 lanes
    (4096, 8, 2048),
    (1024, 32, 300),  # not whole lane tiles: the gather path
    (1024, 32, 12),  # narrower than the window: the gather path
]


@pytest.fixture(autouse=True)
def _interpret_off_tpu(monkeypatch):
    if jax.default_backend() != "tpu":
        from jax.experimental import pallas as pl

        monkeypatch.setattr(
            pl, "pallas_call", functools.partial(pl.pallas_call, interpret=True)
        )
        jax.clear_caches()
    yield
    jax.clear_caches()


def _inputs(tokens, requests, width, seed):
    rng = np.random.default_rng(seed)
    if tokens <= 192:  # verify: equal rows per request, a few short or empty
        counts = np.full(requests, tokens // requests)
        counts[rng.integers(0, requests, 2)] = rng.integers(0, 3, 2)
    else:  # extend: one long chunk plus short ones, ~95 % filled
        weights = [0.7] + [0.3 / (requests - 1)] * (requests - 1)
        counts = rng.multinomial(int(tokens * 0.95), weights)
        counts[rng.integers(3, requests)] = 0
    counts[-1] = 0  # an empty last request: its rows are padding
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    positions = rng.integers(0, 1 << 24, tokens).astype(np.int32)  # padding rows
    for r in range(requests):
        n = int(counts[r])
        if not n:
            continue
        if r == 0:
            first = max(width * PAGE - n, 0)  # window clamped at the table end
        elif r == 1:
            first = width * PAGE + 300  # past the table: min(page, W - 1)
        elif r == 2:
            first = int(rng.integers(0, 100))  # left clamps to 0
        elif r == 3:
            first = max(width * PAGE - n - 5 * PAGE, 0)  # first page near W
        else:
            first = int(rng.integers(0, max(width * PAGE - n, 1)))
        positions[starts[r] : starts[r + 1]] = first + np.arange(n)
    table = rng.integers(0, 1 << 22, (requests, width)).astype(np.int32)
    table[:, -2:] = rng.integers(-(1 << 30), 1 << 30, (requests, 2))
    minimum = rng.integers(0, 128, requests).astype(np.int32)
    return table, starts, positions, minimum


def _bits(x):
    return np.asarray(x).view(np.uint32)


@pytest.mark.parametrize("tokens,requests,width", CASES)
@pytest.mark.parametrize("non_causal", [False, True])
def test_dma_blocks_bitwise(tokens, requests, width, non_causal, monkeypatch):
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache
    from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
        prepare_swa_metadata,
    )

    calls = []
    real = cache._window_blocks_dma
    monkeypatch.setattr(
        cache, "_window_blocks_dma", lambda *a: calls.append(1) or real(*a)
    )

    table, starts, positions, minimum = _inputs(tokens, requests, width, tokens)
    kw = dict(
        page_size=PAGE,
        page_stride=PAGE,
        row_offset=0,
        non_causal=non_causal,
        onehot_requests=True,
    )
    args = [jnp.asarray(a) for a in (table, starts, positions, minimum)]
    # The DMA form engages exactly where the table admits it.
    columns = (tokens + 128 + PAGE - 1) // PAGE + 1
    admitted = width % 128 == 0 and width >= cache._window_lanes(columns)
    for onehot in (False, True):
        ref = prepare_swa_metadata(*args, onehot_current=onehot, **kw)
        assert not calls  # the flag-off form never takes the DMA path
        got = prepare_swa_metadata(*args, onehot_current=onehot, dma_blocks=True, **kw)
        assert bool(calls) == admitted
        calls.clear()
        for name, a, b in zip(("metadata", "bounds", "records"), ref, got):
            np.testing.assert_array_equal(_bits(a), _bits(b), err_msg=name)
    # Positive control: other blocks change the metadata.
    ctl = prepare_swa_metadata(jnp.asarray(table + 1), *args[1:], dma_blocks=True, **kw)
    assert not np.array_equal(_bits(ctl[0]), _bits(got[0]))


def test_window_blocks_clamped_rows():
    """First pages around the last aligned DMA start (W - 256) and every first
    page from W - columns - 1 to W - 1: unclamped, last unclamped, and every
    clamped shift."""
    from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
        _window_blocks_dma,
    )

    width, columns = 512, 19  # 256-lane DMA
    first = np.concatenate(
        [np.arange(width - 258, width - 254), np.arange(width - columns - 1, width)]
    ).astype(np.int32)
    rng = np.random.default_rng(7)
    table = rng.integers(0, 1 << 30, (first.size, width)).astype(np.int32)
    ref = np.take_along_axis(
        table, np.minimum(first[:, None] + np.arange(columns), width - 1), axis=1
    )
    got = jax.jit(_window_blocks_dma, static_argnums=2)(
        jnp.asarray(table), jnp.asarray(first), columns
    )
    np.testing.assert_array_equal(_bits(ref), _bits(got))


def test_bridge_reads_flag(monkeypatch):
    from sglang_tpu.models.deepseek_v41.ops import csa2

    monkeypatch.delenv("SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS", raising=False)
    assert csa2._dma_swa_blocks() is False
    monkeypatch.setenv("SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS", "1")
    assert csa2._dma_swa_blocks() is True


def test_engagement_lines_logged_once(caplog):
    """Each flag logs one '[dsv41] site=... used=... rows=... width=...' line per
    traced shape: DMA used=True at an admitted width, used=False on the fallback."""
    import logging

    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    cache._LOGGED.clear()
    with caplog.at_level(logging.INFO, logger=cache.__name__):
        for width in (2048, 2048, 300):
            cache._log_site("csa2_dma_swa_blocks", width % 128 == 0, 96, width)
        cache._log_site("csa2_onehot_swa_records", True, 96, 2048)
    lines = [r.getMessage() for r in caplog.records if "site=csa2" in r.getMessage()]
    assert lines == [
        "[dsv41] site=csa2_dma_swa_blocks used=True rows=96 width=2048",
        "[dsv41] site=csa2_dma_swa_blocks used=False rows=96 width=300",
        "[dsv41] site=csa2_onehot_swa_records used=True rows=96 width=2048",
    ]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
