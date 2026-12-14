"""SGLANG_TPU_DSV41_SWA_PACK_144: the c256 144-row (bs 24) decode bucket takes the
fused SWA sort + pack (decode_preparation.swa_pack) instead of the native prepare.

CPU: the admission follows the flag, every reader of the buckets asks the same
helper, and the module constant is unchanged. TPU: at 144 rows the fused pack writes
the same page words as the native path (one and two banks, padding and null-page
records), with the already admitted 96 as a control."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_tpu_ci(
    est_time=60,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

PAGE = 64


def test_admission_follows_the_flag():
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

    flag = tpu_envs.SGLANG_TPU_DSV41_SWA_PACK_144
    with flag.override(False):
        assert prep.swa_pack_tokens() == prep.SWA_PACK_TOKENS
        assert 144 not in prep.swa_pack_tokens()
    with flag.override(True):
        assert prep.swa_pack_tokens() == prep.SWA_PACK_TOKENS | {144}
        assert 120 not in prep.swa_pack_tokens()
    assert 144 not in prep.SWA_PACK_TOKENS  # the module constant is unchanged


def test_readers_ask_the_helper():
    """The three readers of the buckets (pack admission, planned publish, draft-KV
    plan) agree because none reads the constant directly."""
    import inspect

    from sglang_tpu.models.deepseek_v41 import attention_backend, dspark
    from sglang_tpu.models.deepseek_v41.kernels import paged_swa

    for module in (paged_swa, attention_backend, dspark):
        src = inspect.getsource(module)
        assert "swa_pack_tokens()" in src, module.__name__
        assert "SWA_PACK_TOKENS" not in src, module.__name__


tpu_only = pytest.mark.skipif(jax.default_backend() != "tpu", reason="requires a TPU")


def _pages(seed, rows):
    bits = np.random.default_rng(seed).integers(
        0, 1 << 16, (rows, PAGE, 512), np.uint16
    )
    return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)


def _values(rows, seed):
    bits = np.random.default_rng(seed).integers(0, 1 << 16, (rows, 512), np.uint16)
    bits[0, :4] = (0x7FC1, 0xFFA3, 0x0001, 0x8000)  # NaN payloads, denormal, -0
    return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)


def _records(tokens, capacity, seed):
    """Unique records over the concatenated banks: runs of adjacent rows (paired
    halves), isolated rows, null-page and out-of-range records and padding (-1)."""
    rng = np.random.default_rng(seed)
    live = tokens - 12
    starts = rng.choice(np.arange(PAGE, capacity - 8, 8), live // 4, replace=False)
    rows = np.unique((starts[:, None] + np.arange(4)[None, :]).ravel())[:live]
    extra = [3, 10, capacity + 2, capacity + 100]  # null page and out of range
    records = np.r_[rows, extra, np.full(tokens - rows.size - len(extra), -1)]
    return jnp.asarray(rng.permutation(records).astype(np.int32))


@tpu_only
@pytest.mark.parametrize("tokens", [144, 96])
@pytest.mark.parametrize("banks", [1, 2])
def test_swa_pack_is_bitwise_native(tokens, banks):
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep
    from sglang_tpu.models.deepseek_v41.kernels import paged_swa

    shapes = (40,) if banks == 1 else (40, 37)
    pages = tuple(_pages(10 + i, n) for i, n in enumerate(shapes))
    pages = pages[0] if banks == 1 else pages
    capacity = sum(n * PAGE for n in shapes)
    records = _records(tokens, capacity, seed=tokens + banks)
    values = _values(tokens, seed=5)

    def write():
        # The buckets are read at trace time; drop any trace of the other form.
        jax.clear_caches()
        return paged_swa.write_swa_pages(jax.tree.map(jnp.copy, pages), records, values)

    with tpu_envs.SGLANG_TPU_DSV41_SWA_PACK_144.override(True):
        assert tokens in prep.swa_pack_tokens()
        fused = write()
    saved = prep.SWA_PACK_TOKENS
    try:
        prep.SWA_PACK_TOKENS = saved - {tokens}
        with tpu_envs.SGLANG_TPU_DSV41_SWA_PACK_144.override(False):
            assert tokens not in prep.swa_pack_tokens()
            native = write()
    finally:
        prep.SWA_PACK_TOKENS = saved
        jax.clear_caches()
    for a, b in zip(jax.tree.leaves(fused), jax.tree.leaves(native)):
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(b, jnp.uint16)),
        )
    # Positive control: the write changed the pages (a no-op would pass trivially).
    before = jax.tree.leaves(pages)
    assert any(
        not np.array_equal(
            np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(b, jnp.uint16)),
        )
        for a, b in zip(jax.tree.leaves(fused), before)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
