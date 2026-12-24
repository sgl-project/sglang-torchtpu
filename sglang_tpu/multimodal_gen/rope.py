# SPDX-License-Identifier: Apache-2.0
"""Rotary embedding without stride-2 lane access or complex arithmetic, for TPU workers.

Runtime patch, tracked debt:
- Why: ``apply_rotary_embedding_native`` reads the last dim with stride 2, and
  torch_tpu re-lays out those lane slices (~0.13 s per Wan2.2-A14B step).
  Z-Image (and Ming-Image, on its blocks) builds a complex table for its
  ``[S, D/2]`` RoPE caches, which ``RotaryEmbedding.forward_native`` rotates as
  complex64 products over q and k (``view_as_complex``): 0.092 s per Z-Image
  denoise step against 0.054 s with the pair swap (tpu7x, Ulysses 8, CFG).
- How: :func:`install` rebinds ``apply_rotary_embedding`` in
  ``sglang.multimodal_gen.runtime.layers.rotary_embedding.utils``, the name the
  non-neox ``_apply_rotary_emb`` path calls; builds Z-Image's ``[S, D/2]`` RoPE
  caches without the complex table (:func:`build_rope_cache_without_complex`);
  and registers :func:`rotary_embedding_forward_tpu` as ``RotaryEmbedding``'s
  ``tpu`` forward, which rotates the cos|sin cache those calls then pass
  through that path. The compiled Z-Image and Ming-Image blocks carry no
  complex tensors.
- Upstream PR or issue: none.
- Remove when: the diffusion kernel registry accepts a platform-provided rotary
  implementation, or torch_tpu lowers stride-2 lane slices without a relayout
  and complex64 products as fast as the pair swap.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from sglang.kernels.ops.diffusion.common.fallback_torch import (
    apply_rotary_embedding_native,
)


def _build_pair_swap_matrix(dim: int, dtype: torch.dtype, device) -> Tensor:
    # Block diagonal of [[0, 1], [-1, 0]], from an identity and a product
    # rather than scatters, so a compiled graph can fold it to a constant.
    pair = torch.tensor([[0, 1], [-1, 0]], dtype=dtype, device=device)
    return torch.kron(torch.eye(dim // 2, dtype=dtype, device=device), pair)


_PAIR_SWAP_MATRICES: dict[tuple, Tensor] = {}


def _pair_swap_matrix(dim: int, dtype: torch.dtype, device) -> Tensor:
    """R with (x @ R)[2i] = -x[2i + 1] and (x @ R)[2i + 1] = x[2i]."""
    # A compiled graph folds the construction; eager builds it once.
    if torch.compiler.is_compiling():
        return _build_pair_swap_matrix(dim, dtype, device)
    key = (dim, dtype, torch.device(device))
    if key not in _PAIR_SWAP_MATRICES:
        _PAIR_SWAP_MATRICES[key] = _build_pair_swap_matrix(dim, dtype, device)
    return _PAIR_SWAP_MATRICES[key]


def apply_rotary_embedding_pair_swap(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    """``apply_rotary_embedding_native`` without stride-2 access to the last dim.

    Rotates adjacent pairs as ``x * cos + (x @ R) * sin`` with R a signed pair
    swap. In bfloat16 each output of ``x @ R`` is a single +-1 product
    accumulated in float32, so it is exact. The rotation itself runs in float32
    with float32 tables and rounds once, as the CUDA kernel does; the bf16
    strided form rounds the tables and each product (38% of outputs differ from
    the CUDA kernel at Wan2.2-A14B shapes, against 0.002% here). TPU float16 and
    float32 matmuls are not exact; other dtypes keep the strided form. A non-finite input spreads NaN
    (0 * inf) across its whole head through ``x @ R``, where the strided form
    touches only its pair.
    """
    if x.dtype != torch.bfloat16:
        return apply_rotary_embedding_native(x, cos, sin, interleaved)
    if interleaved and cos.shape[-1] == x.shape[-1]:
        cos = cos[..., ::2]
        sin = sin[..., ::2]
    cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2).float()
    sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2).float()
    rot = _pair_swap_matrix(x.shape[-1], x.dtype, x.device)
    return (x.float() * cos + torch.matmul(x, rot).float() * sin).to(x.dtype)


# bfloat16 rotates through the pair swap and float32 through the strided form,
# both in float32 with one rounding, as the complex product does. float16 calls
# keep forward_native.
_CACHE_ROTATION_DTYPES = (torch.bfloat16, torch.float32)


def rotary_embedding_forward_tpu(
    self,
    positions: Optional[Tensor] = None,
    query: Optional[Tensor] = None,
    key: Optional[Tensor] = None,
    position_offset: int = 0,
    cos: Optional[Tensor] = None,
    sin: Optional[Tensor] = None,
    complex_freqs: Optional[Tensor] = None,
    cos_sin_cache: Optional[Tensor] = None,
    offsets: Optional[Tensor] = None,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """``RotaryEmbedding.forward_native`` with cos|sin-cache-only calls through the pair swap.

    With caches from :func:`build_rope_cache_without_complex`, Z-Image's
    attention passes a ``[rows, D]`` float32 cos|sin cache with
    ``positions=None`` and neither ``complex_freqs`` nor cos/sin. For a full
    interleaved rotation of 4D bfloat16 or float32 q/k, cos and sin are the
    cache rows forward_native reads (``position_offset`` onward), rotated
    through ``_apply_cos_sin``: one float32 evaluation and one rounding, as
    ``_apply_rotary_emb_complex`` rotates the complex table built from the same
    rows. Other calls run ``forward_native``.
    """
    if (
        cos is None
        and sin is None
        and complex_freqs is None
        and positions is None
        and cos_sin_cache is not None
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[-1] == self.rotary_dim
        and not self.use_precomputed_cache
        and self._is_complex_style
        and self._is_full_rotation
        and query is not None
        and key is not None
        and query.dim() == 4
        and key.dim() == 4
        and query.dtype in _CACHE_ROTATION_DTYPES
        and key.dtype == query.dtype
        and cos_sin_cache.shape[0] >= position_offset + query.shape[1]
    ):
        rows = cos_sin_cache[position_offset : position_offset + query.shape[1]]
        cos, sin = rows.chunk(2, dim=-1)
        return self._apply_cos_sin(query, key, cos, sin)
    return self.forward_native(
        positions=positions,
        query=query,
        key=key,
        position_offset=position_offset,
        cos=cos,
        sin=sin,
        complex_freqs=complex_freqs,
        cos_sin_cache=cos_sin_cache,
        offsets=offsets,
        **kwargs,
    )


_ORIGINAL_BUILD_ROPE_CACHE = None


def build_rope_cache_without_complex(freqs_cis):
    """``ZImageTransformer2DModel._build_rope_cache`` without the complex table.

    The attention then passes the float32 cos|sin cache alone, which
    :func:`rotary_embedding_forward_tpu` rotates from.
    """
    cos_sin_cache, positions, _ = _ORIGINAL_BUILD_ROPE_CACHE(freqs_cis)
    return cos_sin_cache, positions, None


def install() -> None:
    """Route diffusion RoPE through :func:`apply_rotary_embedding_pair_swap`."""
    global _ORIGINAL_BUILD_ROPE_CACHE
    from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp
    from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
        RotaryEmbedding,
        utils,
    )
    from sglang.multimodal_gen.runtime.models.dits.zimage import (
        ZImageTransformer2DModel,
    )

    utils.apply_rotary_embedding = apply_rotary_embedding_pair_swap
    # TpuOOTPlatform.get_dispatch_key_name(); RotaryEmbedding modules built
    # after this (the worker installs before it loads a model) take it.
    CustomOp.register_oot_forward(
        RotaryEmbedding, fn=rotary_embedding_forward_tpu, platform_key="tpu"
    )
    if _ORIGINAL_BUILD_ROPE_CACHE is None:
        _ORIGINAL_BUILD_ROPE_CACHE = ZImageTransformer2DModel._build_rope_cache
    ZImageTransformer2DModel._build_rope_cache = staticmethod(
        build_rope_cache_without_complex
    )
