"""Per-request sampling seeds on TPU.

A request's ``seed`` makes each of its sampled tokens a function of (seed,
position, token id, probabilities): the draw is the exponential race
argmax(p / E), E = -log(u), with uniforms u hashed from the first three. A
row's tokens therefore depend neither on the other rows of its batch nor on its
row index or the step count, and a seeded request repeats itself.

Rows carry seeds as int64: a request's seed kept non-negative, and a negative
seed hashed from the request id for an unseeded request that shares a batch with
a seeded one, so the host tensor itself tells whether a seeded row remains, and
every tensor-parallel rank, building its batches from the same requests, draws a
row from the same seed.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch

_USER_SEED_MASK = (1 << 63) - 1
_UNSEEDED_MASK = (1 << 62) - 1
_UNIFORM_SCALE = 1.0 / (1 << 23)


def user_seed(seed: int) -> int:
    """A request's seed as the non-negative int64 its row carries."""
    return int(seed) & _USER_SEED_MASK


def unseeded_row_seed(rid: str) -> int:
    """The negative int64 an unseeded request's row carries in a seeded batch.

    A hash of the request id, so every rank draws the row from the same seed:
    seeds drawn on each rank part the ranks' tokens for the row (and a spec
    worker's accept lengths, which then hang the ranks' collectives)."""
    digest = hashlib.blake2b(str(rid).encode(), digest_size=8).digest()
    return -1 - (int.from_bytes(digest, "little") & _UNSEEDED_MASK)


def row_seeds(reqs: Sequence, *, pin_memory: bool = False) -> torch.Tensor | None:
    """[len(reqs)] int64 host row seeds when some request is seeded, else None."""
    seeds = [req.sampling_params.sampling_seed for req in reqs]
    if all(seed is None for seed in seeds):
        return None
    return torch.tensor(
        [
            unseeded_row_seed(req.rid) if seed is None else user_seed(seed)
            for req, seed in zip(reqs, seeds)
        ],
        dtype=torch.int64,
        pin_memory=pin_memory,
    )


def unseeded_row_seeds(reqs: Sequence, *, pin_memory: bool = False) -> torch.Tensor:
    """[len(reqs)] int64 host seeds for unseeded requests joining a seeded batch."""
    return torch.tensor(
        [unseeded_row_seed(req.rid) for req in reqs],
        dtype=torch.int64,
        pin_memory=pin_memory,
    )


def has_user_seed(seeds: torch.Tensor, rows: int) -> bool:
    """Whether one of the first ``rows`` rows of a host seed tensor is seeded."""
    return bool((seeds[:rows] >= 0).any())


def _u32(value: int) -> int:
    """A uint32 constant as the int32 with the same bits."""
    return value - (1 << 32) if value >= 1 << 31 else value


def _fmix32(x: torch.Tensor) -> torch.Tensor:
    # MurmurHash3's finalizer on int32 lanes holding uint32 bits: products wrap
    # mod 2^32 and masked shifts are logical (as in spec_ops.hash_uniforms).
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * _u32(0x85EBCA6B)
    x = x ^ ((x >> 13) & 0x7FFFF)
    x = x * _u32(0xC2B2AE35)
    return x ^ ((x >> 16) & 0xFFFF)


def seeded_uniforms(
    seeds: torch.Tensor, positions: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """float32 uniforms in (0, 1) hashed from (seed, position, token id).

    seeds [B] int64; positions [B] or [B, R]; token_ids broadcast against
    positions with one trailing vocabulary axis ([V], or [B, (R,) V] candidate
    ids). The result has that broadcast shape.
    """
    low = seeds & 0xFFFFFFFF
    # The int32 with low's bits, without an overflowing int64 -> int32 cast.
    low = torch.where(low >= 1 << 31, low - (1 << 32), low).to(torch.int32)
    high = (seeds >> 32).to(torch.int32)
    key = _fmix32(_fmix32(low + _u32(0x9E3779B1)) ^ high)
    positions = positions.to(torch.int32)
    key = key.view(key.shape + (1,) * (positions.dim() - 1))
    key = _fmix32(key + positions * _u32(0xC2B2AE3D)).unsqueeze(-1)
    bits = _fmix32(_fmix32(token_ids.to(torch.int32) * _u32(0x632BE5AB) + key) ^ key)
    # 23 bits and a half step: u = (2k + 1) / 2^24 is exact in float32 and lies
    # in (0, 1). (24 bits plus a half step round the top bucket to 1.0.)
    return ((bits >> 9) & 0x7FFFFF).to(torch.float32) * _UNIFORM_SCALE + (
        0.5 * _UNIFORM_SCALE
    )


def seeded_exponential_race(
    weights: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """argmax(w / E) along the last axis, E = -log(u) with seeded_uniforms.

    weights [B, V] (positions [B]) or [B, R, V] (positions [B, R]), unnormalized;
    token_ids name the vocabulary entries (default: column indices), so a race
    over a permuted or gathered vocabulary draws the same token.
    """
    if token_ids is None:
        token_ids = torch.arange(
            weights.shape[-1], dtype=torch.int32, device=weights.device
        )
    # E stays above zero even where log rounds to 0, so a filtered entry (w = 0)
    # scores 0 rather than NaN, which argmax would pick.
    noise = seeded_uniforms(seeds, positions, token_ids).log().neg()
    noise = noise.clamp_min(torch.finfo(torch.float32).tiny)
    return torch.argmax(weights.float() / noise, dim=-1)


def filter_probs_reference(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor:
    """Unnormalized top-k / top-p / min-p filtered probs of [B, V], by sorting.

    The fallback where tpu_filter_probs is unavailable (CPU, bsearch sampling
    off); each cutoff is taken on the unfiltered probabilities.
    """
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    ranks = torch.arange(probs.shape[-1], device=probs.device)
    keep = ranks[None, :] < top_ks.view(-1, 1)
    keep &= (sorted_probs.cumsum(dim=-1) - sorted_probs) < top_ps.view(-1, 1)
    keep &= sorted_probs >= sorted_probs[:, :1] * min_ps.view(-1, 1)
    mask = torch.zeros_like(keep).scatter(1, order, keep)
    return torch.where(mask, probs, 0)
