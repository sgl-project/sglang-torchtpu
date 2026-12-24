# SPDX-License-Identifier: Apache-2.0
"""Layout of the packed KDA kernel weights.

Kimi-K3 packs its conv weight, dt_bias and A_log into one f32 operand after
load (``pack_kda_weights``); the GDN/KDA Pallas kernel reads it back
(``layers/attention/pallas/gdn/memory_ref.unpack_kda_weights``). Pure Python at
import, so it loads on hosts without JAX.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def kda_packed_dt_bias_is_horizontal(
    dim_size: int,
    num_v_heads: int,
    kq_head_dim: int,
) -> bool:
    """Whether dt_bias packs horizontally into one 128-lane-aligned row.

    When ``kq_head_dim`` is a positive multiple of 128 (TPU lane width) and
    ``num_v_heads * kq_head_dim`` fits within the packed row width, flattening
    ``dt_bias`` into row ``K`` cols ``[0, n_v * d_k)`` preserves Mosaic's
    rank>=2 lane-aligned shape cast while shrinking ``packed_weights`` from
    ``O(n_v)`` rows to 1 row (e.g. ``f32[72, 24576]`` -> ``f32[8, 24576]``,
    saving 6.00 MiB of persistent VMEM on TP=1).
    """
    width = -(-max(dim_size, kq_head_dim, num_v_heads) // 128) * 128
    return (
        kq_head_dim > 0
        and kq_head_dim % 128 == 0
        and num_v_heads * kq_head_dim <= width
    )


def kda_packed_weights_shape(
    kernel_size: int,
    dim_size: int,
    num_v_heads: int,
    kq_head_dim: int,
    has_onorm: bool = False,
) -> tuple[int, int]:
    """[rows, width] of the packed f32 KDA weights: conv [K, dim] in rows
    [0, K), then either compact horizontal layout (when
    ``kda_packed_dt_bias_is_horizontal`` holds: flattened dt_bias in row K
    cols [0, n_v * d_k), A_log in row K + 1, optional o_norm weight in row
    K + 2) or vertical layout (dt_bias [n_v, d_k] in rows [K, K + n_v), A_log
    in row K + n_v, optional o_norm weight in row K + n_v + 1). Rows round up
    to the f32 sublane tile (8), width to the lane tile (128)."""
    width = -(-max(dim_size, kq_head_dim, num_v_heads) // 128) * 128
    dt_bias_rows = (
        1
        if kda_packed_dt_bias_is_horizontal(dim_size, num_v_heads, kq_head_dim)
        else num_v_heads
    )
    extra_rows = 2 if has_onorm else 1
    rows = -(-(kernel_size + dt_bias_rows + extra_rows) // 8) * 8
    return rows, width


def pack_kda_weights(
    conv_weight: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    num_v_heads: int,
    kq_head_dim: int,
    onorm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Host f32 array in the ``kda_packed_weights_shape`` layout from the
    depthwise conv weight [dim, 1, K], dt_bias (n_v * d_k values), A_log
    (n_v values), and optional o_norm weight (d_v values). Built on the host
    and moved once: slice-assigning into a device tensor leaves a view chain
    that torch_tpu re-materializes before every forward."""
    import torch

    dim, kernel_size = conv_weight.shape[0], conv_weight.shape[-1]
    rows, width = kda_packed_weights_shape(
        kernel_size,
        dim,
        num_v_heads,
        kq_head_dim,
        has_onorm=onorm_weight is not None,
    )
    horizontal = kda_packed_dt_bias_is_horizontal(dim, num_v_heads, kq_head_dim)
    packed = torch.zeros(rows, width, dtype=torch.float32)
    with torch.no_grad():
        packed[:kernel_size, :dim] = (
            conv_weight.detach().float().reshape(dim, kernel_size).t().cpu()
        )
        if horizontal:
            packed[kernel_size, : num_v_heads * kq_head_dim] = (
                dt_bias.detach().float().reshape(num_v_heads * kq_head_dim).cpu()
            )
            a_log_row = kernel_size + 1
        else:
            packed[kernel_size : kernel_size + num_v_heads, :kq_head_dim] = (
                dt_bias.detach().float().reshape(num_v_heads, kq_head_dim).cpu()
            )
            a_log_row = kernel_size + num_v_heads
        packed[a_log_row, :num_v_heads] = (
            a_log.detach().float().reshape(num_v_heads).cpu()
        )
        if onorm_weight is not None:
            onorm_w = onorm_weight.detach().float().reshape(-1).cpu()
            assert onorm_w.numel() <= width, (onorm_w.numel(), width)
            packed[a_log_row + 1, : onorm_w.numel()] = onorm_w
    return packed
