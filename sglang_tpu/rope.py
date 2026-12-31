# SPDX-License-Identifier: Apache-2.0
"""TPU OOT forward and precomputed tables for DeepseekScalingRotaryEmbedding."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.environ import envs


def _rotate_rows(x: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """``x @ rot`` as one [rows, rd] x [rd, rd] dot."""
    return (x.reshape(-1, x.shape[-1]) @ rot).reshape(x.shape)


def _rows_at_axes(rows: torch.Tensor, column_axes: torch.Tensor) -> torch.Tensor:
    """[T, C] from [3, T, C] table rows: column c read at axis ``column_axes[c]``."""
    index = column_axes.view(1, 1, -1).expand(1, rows.shape[1], -1)
    return rows.gather(0, index).squeeze(0)


def build_tpu_rope_tables(rope) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interleave-expanded cos/sin table and the rotation as a +-1 matrix.

    rotate_neox/rotate_gptj (slices, negate, stack/cat, flatten) plus the
    per-call cos/sin repeat are five or six sub-5us launches per tensor on
    TPU. Done once here, the per-step path is a gather, one [rd, rd] dot and
    one elementwise fusion per tensor. The dot is exact: each output is a
    single +-input. cos/sin keep the cache dtype so products round as in
    forward_native.
    """
    rd = rope.rotary_dim
    cos, sin = rope.cos_sin_cache.chunk(2, dim=-1)
    if rope.is_neox_style:
        cos_e, sin_e = cos.repeat(1, 2), sin.repeat(1, 2)
    else:
        cos_e = cos.repeat_interleave(2, dim=-1)
        sin_e = sin.repeat_interleave(2, dim=-1)
    cos_sin = torch.cat((cos_e, sin_e), dim=-1)
    rot = torch.zeros(rd, rd, dtype=rope.dtype, device=cos_sin.device)
    idx = torch.arange(rd, device=cos_sin.device)
    if rope.is_neox_style:
        half = rd // 2
        rot[idx[half:], idx[:half]] = -1.0  # out[k] = -x[k + half], k < half
        rot[idx[:half], idx[half:]] = 1.0  # out[k] = x[k - half], k >= half
    else:
        rot[idx[1::2], idx[0::2]] = -1.0  # out[2i] = -x[2i + 1]
        rot[idx[0::2], idx[1::2]] = 1.0  # out[2i + 1] = x[2i]
    return cos_sin, rot


def ensure_tpu_rope_tables(rope) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached TPU RoPE tables, lazily building and buffering if absent."""
    cos_sin = getattr(rope, "_tpu_cos_sin", None)
    rot = getattr(rope, "_tpu_rot", None)
    if (
        cos_sin is None
        or rot is None
        or cos_sin.shape[0] != rope.cos_sin_cache.shape[0]
        or cos_sin.device != rope.cos_sin_cache.device
    ):
        cos_sin, rot = build_tpu_rope_tables(rope)
        # Register non-persistent buffers outside torch.compile so .to(device)
        # moves them; post_load_model pre-populates every model's tables eagerly.
        if not torch.compiler.is_compiling():
            rope.register_buffer("_tpu_cos_sin", cos_sin, persistent=False)
            rope.register_buffer("_tpu_rot", rot, persistent=False)
    return cos_sin, rot


def _tpu_rows(rope, cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """[T, 2 * rotary_dim] rows of the interleave-expanded table at 1-D
    positions, or at each column's MRoPE axis for 3-D [3, T] positions."""
    rows = cos_sin[positions]
    if positions.ndim == 2 and rope._mrope_expanded_columns is not None:
        return _rows_at_axes(rows, rope._mrope_expanded_columns)
    return rows


def tpu_rope_tables(rope, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[T, 2 * rotary_dim] [cos | sin] rows of ``positions`` and the +-1 rotation,
    the operands ``forward_tpu_deepseek_rope`` applies, for fused indexer kernels."""
    cos_sin, rot = ensure_tpu_rope_tables(rope)
    return _tpu_rows(rope, cos_sin, positions), rot


def forward_tpu_deepseek_rope(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """TPU OOT forward for ``DeepseekScalingRotaryEmbedding``."""
    cos_sin, rot_buf = ensure_tpu_rope_tables(self)
    dtype = query.dtype
    rd = self.rotary_dim
    rot = rot_buf.to(dtype)
    idx = torch.add(positions, offsets) if offsets is not None else positions
    cs = _tpu_rows(self, cos_sin, idx).unsqueeze(-2)  # [T, 1, 2 * rotary_dim]
    cos, sin = cs[..., :rd], cs[..., rd:]
    query_rot = query[..., :rd]
    key_rot = key[..., :rd]
    if envs.SGLANG_TPU_ROPE_FLAT_ROTATE.get():
        query_rot = query_rot * cos + _rotate_rows(query_rot, rot) * sin
        key_rot = key_rot * cos + _rotate_rows(key_rot, rot) * sin
    else:
        query_rot = query_rot * cos + (query_rot @ rot) * sin
        key_rot = key_rot * cos + (key_rot @ rot) * sin
    if rd < self.head_size:
        query = torch.cat((query_rot, query[..., rd:]), dim=-1)
        key = torch.cat((key_rot, key[..., rd:]), dim=-1)
    else:
        query, key = query_rot, key_rot
    return query.to(dtype), key.to(dtype)


def prepare_tpu_rope_tables(model: torch.nn.Module) -> None:
    """Pre-populate TPU RoPE buffers on all DeepseekScalingRotaryEmbedding modules."""
    from sglang.srt.layers.rotary_embedding.rope_variant import (
        DeepseekScalingRotaryEmbedding,
    )

    for module in model.modules():
        if isinstance(module, DeepseekScalingRotaryEmbedding):
            ensure_tpu_rope_tables(module)


def register_deepseek_rope_oot() -> None:
    """Register the TPU eager and compile OOT forwards for DeepseekScalingRotaryEmbedding."""
    from sglang.srt.layers.rotary_embedding.rope_variant import (
        DeepseekScalingRotaryEmbedding,
    )

    # Eager OOT forward covers both Mode B and Mode A (including TpuGraphRunner,
    # which resolves eager dispatch); compile OOT forward covers Mode B enter_torch_compile.
    BaseFusedOp.register_oot_forward(
        DeepseekScalingRotaryEmbedding, forward_tpu_deepseek_rope, "tpu"
    )
    BaseFusedOp.register_oot_compile_forward(
        DeepseekScalingRotaryEmbedding, forward_tpu_deepseek_rope, "tpu"
    )
