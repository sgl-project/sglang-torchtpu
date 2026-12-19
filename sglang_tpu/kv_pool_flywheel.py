# SPDX-License-Identifier: Apache-2.0
"""KV pools for ``--attention-backend flywheel`` (flywheel-tpu's cache layouts)."""

import torch

from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool


class TpuFlywheelSplitMLATokenToKVPool(TpuSplitMLATokenToKVPool):
    """The split DSA pool with flywheel-tpu's latent cache layout.

    flywheel's ``dsa_cache_shapes``: per layer an int32 NoPE buffer
    ``[num_pages, page_size, 128]`` (a token's 512 fp8 dims, banded four to a
    word) and an int32 RoPE buffer ``[num_pages, page_size // 8, 128]`` (64
    bytes a token). flywheel writes and reads the RoPE buffer even for a model
    without RoPE dims, so it is always a full page buffer. The index-key and
    raw buffers are the in-tree indexer's, unchanged.
    """

    # flywheel_tpu.sparse_attention.dsa.kernels.gather.ROPE_TOKENS_PER_ROW.
    ROPE_TOKENS_PER_ROW = 8
    ROPE_BYTES = 64
    WORDS_PER_ROW = 128

    @classmethod
    def rope_bytes_per_token(cls, qk_rope_head_dim: int) -> int:
        return cls.ROPE_BYTES

    def _latent_cache_shapes(self) -> tuple[tuple, tuple, torch.dtype]:
        if self.page_size % self.ROPE_TOKENS_PER_ROW or (
            self.page_size & (self.page_size - 1)
        ):
            raise ValueError(
                f"page_size ({self.page_size}) must be a power of two and a "
                f"multiple of {self.ROPE_TOKENS_PER_ROW} for flywheel's DSA cache."
            )
        nope_shape = (self.num_pages, self.page_size, self.WORDS_PER_ROW)
        rope_shape = (
            self.num_pages,
            self.page_size // self.ROPE_TOKENS_PER_ROW,
            self.WORDS_PER_ROW,
        )
        return nope_shape, rope_shape, torch.int32
