# SPDX-License-Identifier: Apache-2.0
"""Pure-Python / Torch layout specs for paged sparse-MLA KV caches.

Kept free of top-level JAX imports so ``TpuSplitMLATokenToKVPool`` and CPU-only
pool sizing tests can query SparseCore vs TensorCore buffer shapes and dtypes
without requiring JAX on CPU runners.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import jax.numpy as jnp

NOPE_DIM = 512
ROPE_DIM = 64

# Both layouts store a token as 32-bit words: the native SparseCore cache holds
# them as uint32, the TensorCore-tiled cache as WORD_BYTES uint8 rows that
# `ref.bitcast(jnp.int32)` folds into one word row inside the kernel.
WORD_BYTES = 4
TILE_LANE_BYTES = 128  # lane width of a TensorCore tile, in bytes
# Minimum SparseCore indirect-gather width: 16 vector lanes of uint32 words.
SC_ROPE_ALIGN_BYTES = 16 * WORD_BYTES


class KVCacheLayout(enum.Enum):
    """Physical HBM layout of a paged KV cache.

    TENSORCORE: uint8, 2D-tiled. 4 sublanes fold into 32-bit words via hardware
    TC tiling.
    SPARSECORE: uint32, 1D-flat. The writer explicitly bit-packs `WORD_BYTES`
    byte bands into 32-bit words (pack_tokens) for native SC DMA.
    """

    SPARSECORE = "sparsecore"
    TENSORCORE = "tensorcore"


class KVCacheType(enum.Enum):
    """The type of a paged KV cache."""

    NOPE = "nope"
    ROPE = "rope"


_LAYOUT_TORCH_DTYPES = {
    KVCacheLayout.TENSORCORE: torch.uint8,
    KVCacheLayout.SPARSECORE: torch.uint32,
}


def align_to(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _xla_unpadded_word_rows(rows: int) -> bool:
    """Whether `rows` 128-word rows per page avoid XLA `(8, 128)` tile padding."""
    return rows > 0 and (rows % 8 == 0 or (rows < 8 and (rows & (rows - 1)) == 0))


@dataclasses.dataclass(frozen=True)
class SparseMLAKVCacheSpec:
    cache_type: KVCacheType
    layout: KVCacheLayout
    num_pages: int
    page_size: int
    head_dim: int
    kv_packing: int

    @classmethod
    def create(
        cls,
        cache_type: KVCacheType,
        layout: KVCacheLayout,
        num_pages: int,
        page_size: int,
        head_dim: int,
        kv_packing: int = 4,
    ) -> SparseMLAKVCacheSpec:
        """Builds a spec with the kernel's page/head-dim padding applied."""
        unpadded_head_dim = head_dim
        packed_page_size = align_to(page_size, kv_packing) // kv_packing
        head_dim = align_to(head_dim, TILE_LANE_BYTES)
        page_size = packed_page_size * kv_packing

        if cache_type is KVCacheType.ROPE and layout is KVCacheLayout.SPARSECORE:
            # Native SparseCore ROPE packs whole tokens into 128-word (512B)
            # rows at the 16-lane vector granularity (64B) rather than padding
            # each token to a 128B TensorCore lane row, whenever the resulting
            # per-page row count stays unpadded under XLA's (8, 128) HBM tile.
            row_bytes = WORD_BYTES * TILE_LANE_BYTES
            sc_head_dim = align_to(unpadded_head_dim, SC_ROPE_ALIGN_BYTES)
            if (
                0 < sc_head_dim <= TILE_LANE_BYTES
                and row_bytes % sc_head_dim == 0
                and page_size % (row_bytes // sc_head_dim) == 0
                and _xla_unpadded_word_rows(page_size // (row_bytes // sc_head_dim))
            ):
                head_dim = sc_head_dim

        if layout is KVCacheLayout.SPARSECORE:
            assert head_dim % WORD_BYTES == 0, (
                f"head_dim {head_dim} must be a multiple of {WORD_BYTES}"
            )
            if cache_type is KVCacheType.ROPE:
                row_bytes = WORD_BYTES * TILE_LANE_BYTES
                if (
                    head_dim > TILE_LANE_BYTES
                    or row_bytes % head_dim
                    or page_size % (row_bytes // head_dim)
                ):
                    raise ValueError(
                        f"SparseCore ROPE head_dim {head_dim} must not exceed "
                        f"{TILE_LANE_BYTES} or fail to divide {row_bytes}, and "
                        f"page_size {page_size} must hold whole {row_bytes}-byte rows"
                    )
        elif layout is KVCacheLayout.TENSORCORE:
            if cache_type is KVCacheType.NOPE:
                assert head_dim == WORD_BYTES * TILE_LANE_BYTES, (
                    f"NOPE TC head_dim {head_dim} must equal"
                    f" {WORD_BYTES * TILE_LANE_BYTES}"
                    f" ({WORD_BYTES * TILE_LANE_BYTES}B per token)"
                )

        return cls(
            cache_type=cache_type,
            layout=layout,
            num_pages=num_pages,
            page_size=page_size,
            head_dim=head_dim,
            kv_packing=kv_packing,
        )

    @property
    def jax_dtype(self) -> jnp.dtype:
        import jax.numpy as jnp

        return jnp.uint32 if self.layout is KVCacheLayout.SPARSECORE else jnp.uint8

    @property
    def torch_dtype(self) -> torch.dtype:
        return _LAYOUT_TORCH_DTYPES[self.layout]

    @property
    def token_bytes(self) -> int:
        """Bytes reserved per token slot (assumes 1 byte/element for FP8)."""
        return self.head_dim

    @property
    def tokens_per_row(self) -> int:
        """Tokens sharing one `TILE_LANE_BYTES`-word row of a ROPE/SC cache."""
        return WORD_BYTES * TILE_LANE_BYTES // self.token_bytes

    @property
    def shape(self) -> tuple[int, ...]:
        if self.cache_type is KVCacheType.NOPE:
            if self.layout is KVCacheLayout.TENSORCORE:
                return (
                    self.num_pages,
                    self.page_size,
                    self.head_dim // TILE_LANE_BYTES,
                    TILE_LANE_BYTES,
                )
            return (self.num_pages, self.page_size, self.head_dim // WORD_BYTES)
        if self.cache_type is KVCacheType.ROPE:
            if self.layout is KVCacheLayout.TENSORCORE:
                return (
                    self.num_pages,
                    self.page_size // self.kv_packing,
                    self.kv_packing,
                    self.head_dim,
                )
            # `tokens_per_row` tokens of `head_dim // WORD_BYTES` words each
            # fill one 128-lane row, so the tiled HBM allocation carries no
            # per-token padding.
            return (
                self.num_pages,
                self.page_size // self.tokens_per_row,
                TILE_LANE_BYTES,
            )
        raise ValueError(f"unsupported cache type {self.cache_type}")


def split_mla_kv_specs(
    num_pages: int,
    page_size: int,
    layout: KVCacheLayout = KVCacheLayout.TENSORCORE,
) -> tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]:
    """Describe one layer's NoPE and RoPE buffers."""
    return (
        SparseMLAKVCacheSpec.create(
            KVCacheType.NOPE, layout, num_pages, page_size, NOPE_DIM
        ),
        SparseMLAKVCacheSpec.create(
            KVCacheType.ROPE, layout, num_pages, page_size, ROPE_DIM
        ),
    )
