# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS: ``prepare_swa_metadata(...,
onehot_current=True)`` equals the per-token block-table gather bit for bit
(metadata, bounds and write records), at decode (T 24 / 96 / 192) and extend
(T 1024 / 4096) rows, with empty requests, padding rows, a window clamped at the
table end, positions past the table and negative block ids. A positive control
(a changed block table) changes the records. Runs on the default JAX backend
(TPU in CI, CPU locally)."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy"],
)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

PAGE = 64
CASES = [  # (tokens, requests, table width)
    (24, 6, 2048),
    (96, 24, 2048),
    (192, 48, 64),
    (1024, 8, 2048),
    (1024, 32, 20),
    (4096, 8, 2048),
    (4096, 64, 4096),
]


def _inputs(tokens, requests, width, seed):
    rng = np.random.default_rng(seed)
    if tokens <= 192:  # verify: 4 rows per request, a few short or empty
        counts = np.full(requests, tokens // requests)
        counts[rng.integers(0, requests, 3)] = rng.integers(0, 3, 3)
    else:  # extend: one long chunk plus short ones, ~95 % filled
        weights = [0.7] + [0.3 / (requests - 1)] * (requests - 1)
        counts = rng.multinomial(int(tokens * 0.95), weights)
        counts[rng.integers(1, requests)] = 0
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    positions = rng.integers(0, 1 << 20, tokens).astype(np.int32)  # padding rows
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
def test_onehot_records_bitwise(tokens, requests, width, non_causal, monkeypatch):
    from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
        prepare_swa_metadata,
    )

    table, starts, positions, minimum = _inputs(tokens, requests, width, tokens)
    kw = dict(
        page_size=PAGE,
        page_stride=PAGE,
        row_offset=0,
        non_causal=non_causal,
        onehot_requests=True,
    )
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    calls = []
    real = cache._onehot_current_blocks
    monkeypatch.setattr(
        cache,
        "_onehot_current_blocks",
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    jax.clear_caches()  # trace both forms here, so the spy sees the on form
    args = [jnp.asarray(a) for a in (table, starts, positions, minimum)]
    ref = prepare_swa_metadata(*args, **kw)
    assert not calls  # the flag-off form never takes the one-hot path
    got = prepare_swa_metadata(*args, onehot_current=True, **kw)
    assert calls  # engagement: the on form takes it
    for name, a, b in zip(("metadata", "bounds", "records"), ref, got):
        np.testing.assert_array_equal(_bits(a), _bits(b), err_msg=name)
    # Positive control: other blocks change the records.
    other = jnp.asarray(table + 1)
    ctl = prepare_swa_metadata(other, *args[1:], onehot_current=True, **kw)
    assert not np.array_equal(_bits(ctl[2]), _bits(got[2]))


def test_bridge_reads_flag(monkeypatch):
    from sglang_tpu.models.deepseek_v41.ops import csa2

    monkeypatch.delenv("SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS", raising=False)
    assert csa2._onehot_swa_records() is False
    monkeypatch.setenv("SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS", "1")
    assert csa2._onehot_swa_records() is True


@pytest.mark.parametrize("tokens,requests,columns", [(24, 6, 3), (4096, 64, 66)])
def test_onehot_helper_keeps_every_bit(tokens, requests, columns):
    """The helper returns blocks[req, positions // S - first_page[req]] for full
    int32 block ids (incl. -1 / INT32_MIN / INT32_MAX): the records' page stride
    would hide errors in the ids' upper bits, so this checks the raw ids."""
    from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
        _onehot_current_blocks,
    )

    rng = np.random.default_rng(tokens)
    info = np.iinfo(np.int32)
    blocks = rng.integers(info.min, info.max, (requests, columns), dtype=np.int64)
    blocks = blocks.astype(np.int32)
    blocks[0, :3] = (-1, info.min, info.max)
    first_page = rng.integers(0, 1 << 20, requests).astype(np.int32)
    req = np.sort(rng.integers(0, requests, tokens)).astype(np.int32)
    column = rng.integers(0, columns, tokens).astype(np.int32)
    positions = (first_page[req] + column) * PAGE + rng.integers(0, PAGE, tokens)
    got = _onehot_current_blocks(
        jnp.asarray(blocks),
        jnp.asarray(first_page),
        jnp.asarray(req),
        jnp.asarray(positions.astype(np.int32)),
        PAGE,
    )
    np.testing.assert_array_equal(_bits(got), _bits(blocks[req, column]))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
