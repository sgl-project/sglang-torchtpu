# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_SHARED_ROPE_ROWS on a TPU (JAX): each consumer's rows-taking
variant equals today's ``(positions, table)`` form bit for bit, at T 48 / 1024 / 4096,
on a lane-packed table, positions past the table included:

- CSA2: ``_inverse_rope_rows(_rope_rows(table, p))`` == ``_inverse_rope(table, p)``;
- Pallas RoPE: ``rope_rows(x, rows)`` == ``rope(x, p, table)``;
- qb_rope: ``project_q*_from_rows(..., rows)`` == ``project_q*(..., p, table)``.

Each has a positive control (rows of other positions change the result). JAX on TPU
in its own module, as test_dsv41_qb_rope_pair_jax.py."""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=240,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import pytest  # noqa: E402

pytest.importorskip("torch_tpu", reason="requires TorchTPU")
pytest.importorskip("jax")

import numpy as np  # noqa: E402

MAX_POS = 8193  # odd: the lane table's padding slot is in play
# Decode / verify buckets (48 - 192) and extend rows.
TOKENS = [48, 96, 144, 192, 1024, 4096]


def bits(x) -> np.ndarray:
    a = np.asarray(x)
    return a.view(np.dtype(f"u{a.dtype.itemsize}"))


def _require_tpu():
    import jax

    if jax.default_backend() != "tpu":
        pytest.skip("requires a JAX TPU backend")


def _table():
    import jax.numpy as jnp

    inv = 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
    ang = np.outer(np.arange(MAX_POS, dtype=np.float32), inv)
    cos_sin = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    cos_sin = np.concatenate([cos_sin, cos_sin[-1:]])  # odd max_pos: repeat last
    return jnp.asarray(cos_sin.reshape(-1, 128))


def _positions(tokens, seed):
    import jax.numpy as jnp

    p = np.random.default_rng(seed).integers(0, MAX_POS, tokens)
    p[:8] = (0, 1, MAX_POS - 2, MAX_POS - 1, -1, MAX_POS, MAX_POS + 1, MAX_POS + 9)
    return jnp.asarray(p.astype(np.int32))


@pytest.mark.parametrize("tokens", TOKENS)
def test_csa2_rotation_from_rows(tokens):
    _require_tpu()
    import jax
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.ops import csa2

    table, positions = _table(), _positions(tokens, tokens)
    today = jax.jit(csa2._inverse_rope)(table, positions)
    rows = jax.jit(csa2._rope_rows)(table, positions)
    shared = jax.jit(csa2._inverse_rope_rows)(rows)
    np.testing.assert_array_equal(bits(shared), bits(today))
    other = jax.jit(csa2._rope_rows)(table, (positions + 1) % MAX_POS)
    control = jax.jit(csa2._inverse_rope_rows)(other)
    assert not np.array_equal(bits(control), bits(today))
    assert rows.dtype == jnp.float32 and rows.shape == (tokens, 64)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("shape", [(512,), (64, 512), (64, 128)])
def test_pallas_rope_from_rows(tokens, shape):
    _require_tpu()
    import jax
    import jax.numpy as jnp

    from sglang_tpu.dsv4.rope import cos_sin_rows, rope, rope_rows
    from sglang_tpu.models.deepseek_v41.ops import csa2

    if tokens == 4096 and shape == (64, 512):
        pytest.skip("q-sized RoPE at 4096 rows runs in qb_rope")
    table, positions = _table(), _positions(tokens, tokens + 1)
    rng = np.random.default_rng(tokens)
    x = jnp.asarray(rng.standard_normal((tokens, *shape)), jnp.bfloat16)
    rows = jax.jit(csa2._rope_rows)(table, positions)
    for inverse in (False, True):
        today = rope(jnp.copy(x), positions, table, inverse=inverse)
        shared = rope_rows(jnp.copy(x), rows, inverse=inverse)
        np.testing.assert_array_equal(bits(shared), bits(today))
    control = rope_rows(jnp.copy(x), cos_sin_rows(table, (positions + 1) % MAX_POS))
    assert not np.array_equal(bits(control), bits(rope(jnp.copy(x), positions, table)))


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("variant", ["project_q", "project_q_any_rows"])
def test_qb_rope_from_rows(tokens, variant):
    _require_tpu()
    import jax
    import jax.numpy as jnp

    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.models.deepseek_v41.ops import csa2
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    rng = np.random.default_rng(tokens + 7)
    x = jnp.asarray(rng.standard_normal((tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    table, positions = _table(), _positions(tokens, tokens + 2)
    rows = jax.jit(csa2._rope_rows)(table, positions)
    today = jax.jit(getattr(qb_rope, variant))(x, w, s, positions, table)
    from_rows = jax.jit(getattr(qb_rope, variant + "_from_rows"))
    np.testing.assert_array_equal(bits(from_rows(x, w, s, rows)), bits(today))
    other = cos_sin_rows(table, (positions + 1) % MAX_POS)
    assert not np.array_equal(bits(from_rows(x, w, s, other)), bits(today))


@pytest.mark.parametrize("tokens", [48, 64])
@pytest.mark.parametrize("variant", ["project_q_head", "project_q_any_rows_head"])
def test_qb_rope_head_from_rows(tokens, variant):
    """The resident-head ops (<= 64 rows read the head)."""
    _require_tpu()
    import jax
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.models.deepseek_v41.ops import csa2
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    rng = np.random.default_rng(tokens + 9)
    x = jnp.asarray(rng.standard_normal((tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    head = w[:, :4096]
    table, positions = _table(), _positions(tokens, tokens + 3)
    rows = jax.jit(csa2._rope_rows)(table, positions)
    today = jax.jit(getattr(qb_rope, variant))(x, w, s, positions, table, head)
    from_rows = jax.jit(getattr(qb_rope, variant + "_from_rows"))
    np.testing.assert_array_equal(bits(from_rows(x, w, s, rows, head)), bits(today))
    other = jax.jit(csa2._rope_rows)(table, (positions + 1) % MAX_POS)
    assert not np.array_equal(bits(from_rows(x, w, s, other, head)), bits(today))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
