# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm-torchtpu (Apache-2.0): src/vllm_torchtpu/kernels/engram_hash.py
"""Device V4.1 Engram n-gram hash, equal to engram_host.hash_on_host.

The host hash multiplies mapped token ids by 63-bit multipliers in int64. With
JAX's 64-bit types off this computes the same integers on uint32 pairs: products
from 15-bit multiplier limbs, the rolling XOR on both halves, and the remainder
by feeding the 64-bit value to the prime one byte at a time.
compute_hash_multipliers bounds every product below
2^63, so the int64 values are never negative and the unsigned remainder equals
NumPy's floor modulo; hash_tables rejects tables that break that.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

LIMB_BITS = 15
LIMBS = 4
MAX_SOURCE = (2**32 - 1) // (2**LIMB_BITS - 1)
MAX_PRIME = 2**24


def hash_tables(
    token_map: np.ndarray,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """INT32 token map [V], multiplier limbs [L, N, LIMBS], primes [L, N-1, H], offsets [L, C]."""
    token_map = np.asarray(token_map, dtype=np.int64)
    multipliers = np.asarray(multipliers, dtype=np.int64)
    primes = np.asarray(primes, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    largest_source = max(int(token_map.max()), pad_id)
    if (
        token_map.min() < 0
        or largest_source >= MAX_SOURCE
        or pad_id < 0
        or multipliers.min() < 0
        or multipliers.max() >= 2 ** (LIMB_BITS * LIMBS)
        # Non-negative int64 products: the device remainder is unsigned.
        or int(multipliers.max()) * largest_source >= 2**63
        or primes.min() < 2
        or primes.max() >= MAX_PRIME
        or offsets.min() < 0
        or int(offsets.max()) + int(primes.max()) >= 2**31
    ):
        raise ValueError("Engram tables exceed the device hash's exact range")
    mask = (1 << LIMB_BITS) - 1
    limbs = np.stack(
        [(multipliers >> (LIMB_BITS * i)) & mask for i in range(LIMBS)], axis=-1
    )
    return (
        token_map.astype(np.int32),
        limbs.astype(np.int32),
        primes.astype(np.int32),
        offsets.astype(np.int32),
    )


def _product(value, limbs):
    """64-bit ``value * multiplier`` as (high, low) uint32."""
    high = jnp.zeros_like(value)
    low = jnp.zeros_like(value)
    for i in range(LIMBS):
        part = value * limbs[..., i]
        shift = LIMB_BITS * i
        if shift == 0:
            part_high, part_low = jnp.zeros_like(part), part
        elif shift < 32:
            part_high, part_low = part >> (32 - shift), part << shift
        else:
            part_high, part_low = part << (shift - 32), jnp.zeros_like(part)
        total = low + part_low
        high = high + part_high + (total < low).astype(jnp.uint32)
        low = total
    return high, low


def _remainder(high, low, prime):
    """(high * 2^32 + low) mod prime, prime < 2^24."""
    rest = jnp.zeros_like(prime)
    for word in (high, low):
        for shift in (24, 16, 8, 0):
            rest = (rest * 256 + ((word >> shift) & 0xFF)) % prime
    return rest


@functools.partial(
    jax.jit, static_argnames=("pad_id", "image_token_id", "mm_pad_shift")
)
def hash_windows(
    token_map: jax.Array,
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    tokens: jax.Array,
    positions: jax.Array,
    *,
    pad_id: int,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> jax.Array:
    """INT32 [T, L, (N-1)*H] hash ids of ``tokens`` [T, N] (newest first), as hash_on_host."""
    count, ngram = tokens.shape
    layers = limbs.shape[0]
    tokens = tokens.astype(jnp.int32)
    sentinel = (tokens < 0) | (tokens >= mm_pad_shift)
    if image_token_id is not None:
        sentinel = sentinel | (tokens == image_token_id)
    # A lookback past sequence start or an image/pad sentinel blocks that shift
    # and every older one in the window.
    start = positions.astype(jnp.int32)[:, None] < jnp.arange(ngram, dtype=jnp.int32)
    blocked = jnp.cumsum((start | sentinel).astype(jnp.int32), axis=1) > 0
    mapped = jnp.take(token_map, jnp.where(blocked, 0, tokens), mode="clip")
    source = jnp.where(blocked, pad_id, mapped).astype(jnp.uint32)
    # Every (layer, shift) at once, tokens on lanes: [L, N, T] products.
    high, low = _product(source.T[None], limbs.astype(jnp.uint32)[:, :, None])
    roll_high, roll_low = high[:, 0], low[:, 0]
    highs, lows = [], []
    for shift in range(1, ngram):
        roll_high = roll_high ^ high[:, shift]
        roll_low = roll_low ^ low[:, shift]
        highs.append(roll_high)
        lows.append(roll_low)
    # [L, N-1, 1, T] against primes [L, N-1, H, 1] -> [L, N-1, H, T].
    rest = _remainder(
        jnp.stack(highs, axis=1)[:, :, None],
        jnp.stack(lows, axis=1)[:, :, None],
        primes.astype(jnp.uint32)[..., None],
    )
    hashed = rest.reshape(-1, count).T.reshape(count, layers, -1)
    return hashed.astype(jnp.int32) + offsets[None].astype(jnp.int32)


def blocked_windows(
    tokens: jax.Array,
    positions: jax.Array,
    *,
    image_token_id: int | None,
    mm_pad_shift: int,
) -> jax.Array:
    """hash_windows' blocked mask [T, N] of ``tokens`` [T, N] (newest first)."""
    ngram = tokens.shape[1]
    tokens = tokens.astype(jnp.int32)
    sentinel = (tokens < 0) | (tokens >= mm_pad_shift)
    if image_token_id is not None:
        sentinel = sentinel | (tokens == image_token_id)
    start = positions.astype(jnp.int32)[:, None] < jnp.arange(ngram, dtype=jnp.int32)
    return jnp.cumsum((start | sentinel).astype(jnp.int32), axis=1) > 0


def hash_mapped_windows(
    limbs: jax.Array,
    primes: jax.Array,
    offsets: jax.Array,
    mapped: jax.Array,
    blocked: jax.Array,
    *,
    pad_id: int,
) -> jax.Array:
    """hash_windows from the windows' token_map ids ``mapped`` [T, N] (each id
    looked up once, ``mode="clip"``) and ``blocked_windows``: the same ids, since
    a blocked shift's lookup is overwritten by ``pad_id`` either way. The
    arithmetic below is hash_windows' (kept apart so decode and verify trace
    hash_windows unchanged)."""
    count = mapped.shape[0]
    ngram = mapped.shape[1]
    layers = limbs.shape[0]
    source = jnp.where(blocked, pad_id, mapped).astype(jnp.uint32)
    high, low = _product(source.T[None], limbs.astype(jnp.uint32)[:, :, None])
    roll_high, roll_low = high[:, 0], low[:, 0]
    highs, lows = [], []
    for shift in range(1, ngram):
        roll_high = roll_high ^ high[:, shift]
        roll_low = roll_low ^ low[:, shift]
        highs.append(roll_high)
        lows.append(roll_low)
    rest = _remainder(
        jnp.stack(highs, axis=1)[:, :, None],
        jnp.stack(lows, axis=1)[:, :, None],
        primes.astype(jnp.uint32)[..., None],
    )
    hashed = rest.reshape(-1, count).T.reshape(count, layers, -1)
    return hashed.astype(jnp.int32) + offsets[None].astype(jnp.int32)
