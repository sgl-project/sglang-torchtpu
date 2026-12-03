"""The device Engram hash equals hash_on_host bit for bit, including blocked
lookbacks (sequence start, image and multimodal-pad sentinels, negative ids),
the largest token id and prime the device arithmetic admits, and refuses tables
whose int64 products could go negative (its remainder is unsigned)."""

import numpy as np
import pytest

from sglang.srt.layers.engram import compute_hash_multipliers
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41.engram_host import (
    _MM_PAD_SHIFT_VALUE,
    HostEngramInputs,
    hash_on_host,
)
from sglang_tpu.models.deepseek_v41.kernels import engram_hash

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

LAYERS, NGRAM, HEADS = (1, 14), 4, 8
VOCAB = 99092  # DSV4.1 engram_compressed_vocab_size
IMAGE = 129264


def _tables(rng):
    token_map = rng.integers(0, VOCAB - 1, size=130000, dtype=np.int64)
    token_map[-1] = VOCAB - 1  # the largest mapped id
    multipliers = compute_hash_multipliers(LAYERS, NGRAM, VOCAB).numpy()
    # Largest prime below 2^24, small primes, and primes in between.
    pool = np.asarray([16777213, 16777199, 16777183, 11, 13, 1000003, 9999991, 65521])
    primes = rng.choice(pool, size=(len(LAYERS), NGRAM - 1, HEADS))
    primes[0, 0, 0] = 16777213
    width = (NGRAM - 1) * HEADS
    offsets = np.concatenate(
        [
            np.zeros((len(LAYERS), 1), np.int64),
            np.cumsum(primes.reshape(len(LAYERS), width), 1)[:, :-1],
        ],
        axis=1,
    )
    return dict(
        token_map=token_map,
        multipliers=multipliers,
        primes=primes,
        offsets=offsets,
        pad_id=VOCAB - 1,
    )


def _windows(rng, count):
    tokens = rng.integers(0, 130000, size=(count, NGRAM), dtype=np.int64)
    positions = rng.integers(0, 50000, size=count, dtype=np.int64)
    positions[:8] = np.arange(8) % NGRAM  # lookbacks before sequence start
    tokens[8:16, 2] = -1
    tokens[16:24, 1] = _MM_PAD_SHIFT_VALUE + 7
    tokens[24:32, 3] = IMAGE
    tokens[32:40, 0] = IMAGE  # the current token itself blocked
    tokens[40:48] = 129999  # largest token id -> largest mapped id
    return tokens, positions


def _device(tables, tokens, positions):
    token_map, limbs, primes, offsets = engram_hash.hash_tables(**tables)
    out = engram_hash.hash_windows(
        token_map,
        limbs,
        primes,
        offsets,
        tokens.astype(np.int32),
        positions.astype(np.int32),
        pad_id=tables["pad_id"],
        image_token_id=IMAGE,
        mm_pad_shift=_MM_PAD_SHIFT_VALUE,
    )
    return np.asarray(out).astype(np.int64)


@pytest.mark.parametrize("seed", [0, 1])
def test_device_hash_matches_host_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    tables = _tables(rng)
    tokens, positions = _windows(rng, 512)
    want = hash_on_host(
        HostEngramInputs(tokens=tokens, positions=positions),
        image_token_id=IMAGE,
        **tables,
    ).numpy()
    got = _device(tables, tokens, positions)
    np.testing.assert_array_equal(got, want)


def test_tables_whose_products_could_go_negative_are_refused():
    tables = _tables(np.random.default_rng(0))
    tables["multipliers"] = tables["multipliers"].copy()
    tables["multipliers"][0, 0] = (2**63) // (
        VOCAB - 1
    ) + 1  # x the largest id crosses 2^63
    with pytest.raises(ValueError):
        engram_hash.hash_tables(**tables)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
