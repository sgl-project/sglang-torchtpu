# Uses the latest vllm-torchtpu gmm_v2 kernel
#   (https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/kernels/megablox/gmm_v2.py).
# This cut adds in-kernel fused activation (``fuse_act``: silu / gelu /
# swigluoai / situ) and fused gate+up weight support over the prior sglang-jax
# vendor.
# The Pallas fused-MoE bridge (``fused_moe_op.py``) passes ``fuse_act`` so the
# GMM1 gated activation runs in-kernel instead of as a separate JAX pass.
# The ``swigluoai`` activation in particular is required for GPT-OSS.
#
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import functools
from typing import Any, Callable, NamedTuple, Tuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs

_FP32_MOE_SCALES = envs.SGLANG_TPU_FP8_MOE_FP32_SCALES.get()


def _block_scale(ref, b_id: int):
    """[1, tn] scales of quant block b_id from a [blocks, 1, tn] or 3-D [blocks, tn] block."""
    if len(ref.shape) == 2:
        return ref[pl.ds(b_id, 1), :]
    return ref[..., b_id, :, :]


def _scale_quantized_partial(partial, lhs_scale, rhs_scale, *, scales_dtype):
    """Apply scales without changing dot-result rounding or accumulator dtype."""
    scaled = partial.astype(scales_dtype) * lhs_scale.astype(scales_dtype)
    if rhs_scale is not None:
        scaled = scaled * rhs_scale.astype(scales_dtype)
    return scaled.astype(partial.dtype)


def _quantize_lhs_block(block_lhs, lhs_q_dtype, dtype_max):
    """Per-row quantization of one lhs block -> (quantized values, per-row scale).

    ``prequantize_lhs_fp8`` must run exactly these ops to stay bit-identical.
    """
    block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
    block_scale = block_abs_max / dtype_max

    # If block_scale=0, it will cause division by zero and return either
    # NaN or Inf. Since this can cause numeric issue when downcasting to
    # quantized value, we convert them into 0.
    block_scale_inv = jnp.where(block_scale == 0, 0, 1 / block_scale)
    # Convert lhs into quantized dtype.
    block_lhs_q = (block_lhs * block_scale_inv).astype(lhs_q_dtype)
    return block_lhs_q, block_scale


# One 32-bit word holds the fp8 bytes of 4 columns, one per 128-lane quarter of a quant
# block: packing is shifts and lane-aligned slices, and a row gathers as plain words.
PREQUANT_BLOCK = 512
PREQUANT_SCALE_LANES = 128


def _pack_fp8_block(block_q):
    """Pack fp8 [rows, 512] -> u32 [rows, 128] (cols j, +128, +256, +384 per word)."""
    u = pltpu.bitcast(block_q, jnp.uint8).astype(jnp.uint32)
    word = u[:, 0:128]
    for i in range(1, 4):
        word = word | (u[:, 128 * i : 128 * (i + 1)] << (8 * i))
    return word


def _unpack_fp8_block(words, q_dtype):
    """Inverse of ``_pack_fp8_block``: u32 [rows, 128] -> fp8 [rows, 512]."""
    parts = [
        pltpu.bitcast((words >> (8 * i)).astype(jnp.uint8), q_dtype) for i in range(4)
    ]
    return jnp.concatenate(parts, axis=1)


def _unpack_row_tiles(data_ref, rows: int, q_dtype):
    """_unpack_fp8_block of the first rows rows of row tiles [n, sublane, W / 128, 128] u32, from
    one strided load per word column: no [rows, W] word copy in VMEM."""
    lanes = data_ref.shape[-1]
    nw = data_ref.shape[-2]
    w2 = data_ref.reshape(-1, lanes)
    words = [w2[pl.ds(t, rows, stride=nw), :] for t in range(nw)]
    parts = [
        pltpu.bitcast((w >> (8 * i)).astype(jnp.uint8), q_dtype)
        for i in range(4)
        for w in words
    ]
    return jnp.concatenate(parts, axis=1)


def _lane_dense_column(s_ref, m0, rows: int):
    """f32 [rows, 1] column of lane-dense scales s_ref [M / 128, 128] from row m0 (traced)."""
    lanes = s_ref.shape[-1]
    nq = pl.cdiv(rows, lanes)
    assert nq <= 8, rows
    r0 = m0 // lanes
    sh = m0 - r0 * lanes
    last = s_ref.shape[0] - 1
    src = [s_ref[pl.ds(jnp.minimum(r0 + q, last), 1), :] for q in range(nq + 1)]
    pad = [jnp.zeros((8 - nq, lanes), jnp.float32)] if nq < 8 else []
    # lane l of row q = scale m0 + q * 128 + l: rows q and q + 1 rotated into place
    lo = pltpu.roll(jnp.concatenate(src[:nq] + pad, axis=0), (lanes - sh) % lanes, 1)
    hi = pltpu.roll(jnp.concatenate(src[1:] + pad, axis=0), (lanes - sh) % lanes, 1)
    lane = lax.broadcasted_iota(jnp.int32, lo.shape, 1)
    t = jnp.where(lane < lanes - sh, lo, hi).T  # [128, 8]
    return jnp.concatenate([t[:, q : q + 1] for q in range(nq)], axis=0)[:rows]


def _transpose8(vs):
    """8 x 8 sublane transpose of 8 (8, 128) arrays: out[r] sublane j = vs[j] sublane r (3 roll /
    select stages)."""
    vs = list(vs)
    sl = lax.broadcasted_iota(jnp.int32, vs[0].shape, 0)
    for k in (4, 2, 1):
        hi = (sl & k) != 0
        for g in range(8):
            if g & k:
                continue
            a, b = vs[g], vs[g | k]
            vs[g] = jnp.where(hi, pltpu.roll(b, k, 0), a)
            vs[g | k] = jnp.where(hi, b, pltpu.roll(a, 8 - k, 0))
    return vs


def _pack_row_tiles(stage_ref, rows: int, out_ref) -> None:
    """bf16 stage_ref[:rows] [rows, N] -> u32 row tiles out_ref [n, sub, N / 256, 128] (a2a.pack_y
    word order), 16 rows per loop step: words transposed in registers, whole-tile stores."""
    lanes = out_ref.shape[-1]
    ns = out_ref.shape[-2]
    tiles = ns // 8
    o3 = out_ref.reshape(-1, 8, lanes)

    def strip(q, carry):
        r0 = pl.multiple_of(q * 16, 16)
        words = []
        for g in range(ns):
            a = stage_ref[pl.ds(r0, 16), 2 * g * lanes : (2 * g + 1) * lanes]
            b = stage_ref[pl.ds(r0, 16), (2 * g + 1) * lanes : (2 * g + 2) * lanes]
            a = pltpu.bitcast(a.astype(jnp.float32), jnp.uint32)
            b = pltpu.bitcast(b.astype(jnp.float32), jnp.uint32)
            words.append((a >> 16) | ((b >> 16) << 16))
        for h in range(2):
            for half in range(tiles):
                ts = _transpose8(
                    [w[h * 8 : (h + 1) * 8] for w in words[half * 8 : half * 8 + 8]]
                )
                for r in range(8):
                    o3[(r0 + 8 * h + r) * tiles + half] = ts[r]
        return carry

    lax.fori_loop(0, rows // 16, strip, 0)


class _RowTileOut(NamedTuple):
    """out_row_tiles epilogue state: out_ref [n, sub, N / 256, 128] u32 rows, word g * 128 + l =
    bf16 bits of y[256 g + l] | y[256 g + 128 + l] << 16 (a2a.pack_y)."""

    o2: Any  # out_ref as [n * sub * N / 256, 128]
    ns: int  # words (sublanes) per row
    keep: jax.Array  # [rows, 1] rows of this tile's group
    first: jax.Array  # first tile of the grid: no carried partial row
    partial_ref: Any
    sub: int

    @classmethod
    def make(
        cls,
        out_ref,
        partial_ref,
        rows: int,
        m_start_local,
        m_end_local,
        first,
        sub: int,
    ):
        iota = lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        keep = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
        o2 = out_ref.reshape(-1, out_ref.shape[-1])
        return cls(o2, out_ref.shape[-2], keep, first, partial_ref, sub)

    def store(self, acc_n, col0: int) -> None:
        """Masks, rounds to bf16 and stores out columns [col0, col0 + width) (256-aligned),
        the bf16 epilogue's values; the carried partial row adds to the first sublane row."""
        rows, sub, ns = acc_n.shape[0], self.sub, self.ns

        def hi_bits(
            c,
        ):  # (first sublane row, the rest) of out column block c, bf16 bits << 16
            y = jnp.where(self.keep, acc_n[:, c * 128 : (c + 1) * 128], 0)
            y = y.astype(self.partial_ref.dtype)
            c1 = col0 // 128 + c
            prev = jnp.where(
                self.first, 0, self.partial_ref[:, c1 * 128 : (c1 + 1) * 128]
            )
            bits = [
                pltpu.bitcast(
                    (y[:sub] + prev.astype(y.dtype)).astype(jnp.float32), jnp.uint32
                )
            ]
            if rows > sub:
                bits.append(pltpu.bitcast(y[sub:].astype(jnp.float32), jnp.uint32))
            return bits

        for gl in range(acc_n.shape[1] // 256):
            g = col0 // 256 + gl
            a, b = hi_bits(2 * gl), hi_bits(2 * gl + 1)
            self.o2[pl.ds(g, sub, stride=ns), :] = (a[0] >> 16) | ((b[0] >> 16) << 16)
            if rows > sub:
                self.o2[pl.ds(sub * ns + g, rows - sub, stride=ns), :] = (
                    a[1] >> 16
                ) | ((b[1] >> 16) << 16)

    def carry(self, m_end_local) -> None:
        """partial_ref = the last (partly filled) sublane row back in bf16 (exact: its bits)."""
        sub, ns = self.sub, self.ns
        r0 = (m_end_local // sub) * sub * ns
        cols = []
        for g in range(ns):
            w = self.o2[pl.ds(r0 + g, sub, stride=ns), :]
            cols.append(
                pltpu.bitcast(w << 16, jnp.float32).astype(self.partial_ref.dtype)
            )
            cols.append(
                pltpu.bitcast((w >> 16) << 16, jnp.float32).astype(
                    self.partial_ref.dtype
                )
            )
        self.partial_ref[...] = jnp.where(
            m_end_local % sub == 0,
            jnp.zeros_like(self.partial_ref),
            jnp.concatenate(cols, axis=1),
        )
# Util.


def swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
    """Activation used in some models such as GPT-OSS."""
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    glu = gate * jax.nn.sigmoid(alpha * gate)
    return (up + 1.0) * glu


def situ_and_mul(
    gate: jax.Array, up: jax.Array, *, beta: float, linear_beta: float | None
) -> jax.Array:
    """SiTU gated activation used by Kimi-K3 (see SituAndMul in activation.py)."""
    gate_act = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * jnp.tanh(up / linear_beta)
    return gate_act * up


def silu_and_mul_clamp(
    gate: jax.Array, up: jax.Array, *, limit: float = 10.0
) -> jax.Array:
    """Clamped SwiGLU activation used in DeepSeek-V4."""
    gate = jnp.minimum(gate, limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return jax.nn.silu(gate) * up


_MXFP4_BLOCK_SIZE = 32
_PACKED_FP4_BLOCK_SIZES = (16, _MXFP4_BLOCK_SIZE, 64, 128, 256, 512)


def apply_act_fn(acc: jax.Array, tile_n: int, fuse_act: str | None):
    """Applies a fused activation function to the accumulator.

    This function is used when an activation function is fused with the matrix
    multiplication. The input accumulator `acc` is expected to contain
    concatenated results for both the 'gate' and 'up' projections.

    Args:
      acc: The accumulator array, with the last dimension being 2 * tile_n.
      tile_n: The size of the 'n' dimension for a single projection (gate or up).
      fuse_act: The name of the activation function to apply. Supported values are
        "silu", "silu_and_mul_clamp", "gelu", "swigluoai", and
        "situ:{beta}:{linear_beta|none}". If None, no activation is applied.

    Returns:
      The result of applying the activation function.

    Raises:
      NotImplementedError: If an unsupported `fuse_act` is provided.
    """
    if fuse_act is None:
        return acc
    chunk = act_chunk(fuse_act)
    if chunk:
        # columns are per-chunk [gate | up]; f32 SiLU like a2a.silu_mul_chunks
        outs = []
        for j in range(acc.shape[-1] // (2 * chunk)):
            g = acc[..., 2 * j * chunk : (2 * j + 1) * chunk].astype(jnp.float32)
            u = acc[..., (2 * j + 1) * chunk : (2 * j + 2) * chunk].astype(jnp.float32)
            outs.append((jax.nn.silu(g) * u).astype(acc.dtype))
        return jnp.concatenate(outs, axis=-1)

    acc_gate = acc[..., :tile_n]
    acc_up = acc[..., tile_n:]
    match fuse_act:
        case "silu":
            return jax.nn.silu(acc_gate) * acc_up
        case "silu_and_mul_clamp":
            return silu_and_mul_clamp(acc_gate, acc_up)
        case str() if fuse_act.startswith("silu_and_mul_clamp:"):
            limit = float(fuse_act.split(":")[1])
            # SiLU in f32 whatever the accumulator dtype, as moe_stream does.
            gate = jnp.minimum(acc_gate, limit)
            up = jnp.clip(acc_up, -limit, limit)
            return (jax.nn.silu(gate.astype(jnp.float32)) * up).astype(acc.dtype)
        case "gelu":
            return jax.nn.gelu(acc_gate) * acc_up
        case "swigluoai":
            return swigluoai(acc_gate, acc_up)
        case str() if fuse_act.startswith("situ:"):
            _, beta, linear_beta = fuse_act.split(":")
            linear_beta = None if linear_beta == "none" else float(linear_beta)
            return situ_and_mul(
                acc_gate, acc_up, beta=float(beta), linear_beta=linear_beta
            )
        case _:
            raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def act_chunk(fuse_act: str | None) -> int:
    """Chunk width of a "silu_chunks:{chunk}" activation (rhs columns per-chunk [gate | up]),
    else 0."""
    if fuse_act is not None and fuse_act.startswith("silu_chunks:"):
        return int(fuse_act.split(":")[1])
    return 0


def align_to(x, a):
    return pl.cdiv(x, a) * a


def lhs_sublane_tiling(dtype) -> int:
    """The LHS sublane tiling the kernel requires ``size_m`` to be a multiple of.

    8 native sublanes times the dtype's packing factor: 8 for f32, 16 for bf16,
    32 for 8-bit, 64 for 4-bit. Callers that have to align ``size_m`` *before*
    the call (``fused_moe_op`` pads its token count so that ``m_pad * topk``
    lands on this) go through here rather than hardcoding the bf16 16, so the
    constant has exactly one definition.
    """
    return pltpu.get_tpu_info().get_sublane_tiling(dtype)


# Define data classes.


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    gm_id_to_group_id: jax.Array
    gm_id_to_m_offset: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef:
    weight: Any
    scale: Any | None
    bias: Any | None

    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.weight[...]
        if packing_dtype is not None:
            w = pltpu.bitcast(w, packing_dtype)
        return w

    def get_scale(self, b_id: int, scale_block_n: int = 1):
        # Quantization subchannel scale per quant block
        s = _block_scale(self.scale, b_id)
        if scale_block_n != 1:
            s = jnp.repeat(s, scale_block_n, axis=-1)
        return s

    def get_bias(self):
        b = self.bias[...]
        return b


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightsRef:
    """Dataclass for weights used in fused activation operations.
    This class holds references to the 'gate' and 'up' projection weights,
    which are used together when an activation function is fused into the
    matrix multiplication.
    """

    gate: WeightsRef
    up: WeightsRef

    def has_scale(self) -> bool:
        """Returns true if the gate weights have a scale component."""
        return self.gate.scale is not None

    def has_bias(self) -> bool:
        return self.gate.bias is not None

    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.gate.weight[...]
        w_up = self.up.weight[...]
        if packing_dtype is not None:
            w = pltpu.bitcast(w, packing_dtype)
            w_up = pltpu.bitcast(w_up, packing_dtype)

        w = jnp.concatenate([w, w_up], axis=-1)

        return w

    def get_scale(self, b_id: int, scale_block_n: int = 1):
        # Quantization subchannel scale per quant block
        s = _block_scale(self.gate.scale, b_id)
        s_up = _block_scale(self.up.scale, b_id)
        if scale_block_n != 1:
            s = jnp.repeat(s, scale_block_n, axis=-1)
            s_up = jnp.repeat(s_up, scale_block_n, axis=-1)
        s = jnp.concatenate([s, s_up], axis=-1)
        return s

    def get_bias(self):
        b = self.gate.bias[...]
        b_up = self.up.bias[...]
        b = jnp.concatenate([b, b_up], axis=-1)
        return b


RhsRef = WeightsRef | FusedWeightsRef


class PrequantLhsRef(NamedTuple):
    """An lhs already quantized by ``prequantize_lhs_fp8`` (arrays, specs or refs)."""

    # u32 [size_m, size_k // 4], the fp8 container (see _pack_fp8_block).
    data: Any
    # f32 [size_m, 128]; lane b holds quant block b's scale (a bf16 value).
    scale: Any


@dataclasses.dataclass(frozen=True)
class TileSizes:
    tile_m: int
    tile_k: int
    tile_n: int
    # > 0: also compile bodies for tile_m rounded down in steps of row_level rows; a tile runs the
    # smallest body covering its group's rows (ragged expert tails). Needs a single k step.
    row_level: int = 0


def recover_quant_block_size(size_k: int, num_blocks: int) -> int:
    """Recover a power-of-two quantization block size from its block count."""
    if num_blocks <= 1:
        return size_k
    approximate_size = -(-size_k // num_blocks)
    return 1 << (approximate_size - 1).bit_length()


def _largest_aligned_divisor_at_most(size: int, limit: int, alignment: int) -> int:
    """Return the largest aligned divisor of ``size`` that is <= ``limit``."""

    limit = min(size, limit)
    for candidate in range(limit - (limit % alignment), 0, -alignment):
        if size % candidate == 0:
            return candidate
    raise ValueError(
        f"no {alignment}-aligned divisor of {size} is <= {limit}; pad the dim "
        "to an aligned, divisor-rich width at load time"
    )


def _largest_compact_scale_tile_n_at_most(
    size_n: int,
    limit: int,
    scale_block_n: int,
    alignment: int,
) -> int:
    """Return a legal N tile for compact block scales.

    The compact scale layout stores the scale blocks for each 512 output-column
    tile in a 128-slot record. A single RHS scale BlockSpec load can therefore
    cover at most one 512-column output tile.
    """

    compact_output_tile_n = 4 * scale_block_n
    limit = min(limit, compact_output_tile_n)
    limit = min(size_n, limit)
    for candidate in range(limit - (limit % alignment), 0, -alignment):
        if size_n % candidate != 0:
            continue
        scale_tile_n = pl.cdiv(candidate, scale_block_n)
        if alignment % scale_tile_n == 0:
            return candidate
    return scale_block_n


@dataclasses.dataclass(frozen=True)
class Dimensions:
    size_m: int
    size_k: int
    size_n: int
    size_group: int
    size_lhs_group: int
    size_lhs_sublane: int


@dataclasses.dataclass(frozen=True)
class InputConfigs:
    quant_dtype: jnp.dtype | None
    quant_block_size: int | None
    dtype: jnp.dtype
    has_bias: bool = False
    has_scale: bool = False
    packing: int = 1
    num_quant_blocks: int = 1
    scale_size_n: int = 0
    scale_block_n: int = 1
    # dtype of the per-block scale tensor (fp32/bf16/fp8); drives the scale's
    # share of the cost-model byte estimate. None when the rhs is unscaled.
    scale_dtype: jnp.dtype | None = None
    dequantize_in_vmem: bool = False
    requantize_in_vmem: bool = False
    # lhs only: one quantization scale per row over the whole tile_k; each rhs block's partial
    # then takes only its rhs scale, and the row scale multiplies once per tile.
    row_scale: bool = False
    # rhs_scale given as [G, num_blocks, N] instead of [G, num_blocks, 1, N]: a caller holding
    # 3-D scales then skips the unit-dim relayout copy (it pads each (1, N) tile 8x).
    scale_3d: bool = False
    # lhs only: the lhs arrives quantized (PrequantLhsRef) instead of in ``dtype``.
    lhs_is_quantized: bool = False
    # lhs only: u32 rows [K / 4 + 128] (byte b of word c = e4m3 element b * K / 4 + c, word K / 4
    # = the f32 row scale), read as data and scale views of one array; implies row_scale.
    packed_rows: bool = False
    # lhs only: u32 row tiles [K / 512, 128] in the packed_rows byte order (no scale word), f32
    # row scales lane-dense [M / 128, 128]: the a2a receive buffer read as is.
    row_tiles: bool = False


@dataclasses.dataclass(frozen=True)
class GmmConfigs:
    tiles: TileSizes
    dims: Dimensions
    lhs_cfgs: InputConfigs
    rhs_cfgs: InputConfigs
    out_dtype: jnp.dtype
    acc_dtype: jnp.dtype
    zero_init: bool
    fuse_act: str | None = None
    # out u32 row tiles [N / 256, 128] of bf16 pairs (a2a.pack_y)
    out_row_tiles: bool = False
    # out_row_tiles via the bf16 tile staged in acc_ref, packed per 16-row strip in a loop (whole
    # tile stores, no strided ones in the matmul's schedule)
    out_row_tiles_staged: bool = False
    out_pack_u32: bool = False

    @property
    def num_quant_blocks_per_tile_k(self) -> int:
        return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)


TileFn = Callable[[Dimensions, InputConfigs, InputConfigs, int, str | None], TileSizes]


class IndexMaps:
    """Index maps for GMM kernel."""

    def __init__(self, metadata_ref: MetadataRef, cfgs: GmmConfigs):
        self.metadata_ref = metadata_ref
        self.cfgs = cfgs

    def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, k_id)

    def rhs_weight_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        k_id: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, k_id, offset + n_id)

    def rhs_bias_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        _: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        return (group_id, 0, offset + n_id)

    def rhs_scale_index_map(
        self,
        n_id: jax.Array,
        gm_id: jax.Array,
        k_id: jax.Array,
        *,
        offset: int = 0,
    ):
        group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
        b_id = (k_id * self.cfgs.tiles.tile_k) // self.cfgs.rhs_cfgs.quant_block_size
        b_tile_id = b_id // self.cfgs.num_quant_blocks_per_tile_k
        return (group_id, b_tile_id, 0, offset + n_id)

    def rhs_scale_index_map_3d(self, n_id, gm_id, k_id, *, offset: int = 0):
        g, b, _, n = self.rhs_scale_index_map(n_id, gm_id, k_id, offset=offset)
        return (g, b, n)

    def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
        is_last_gm = gm_id == (pl.num_programs(1) - 1)
        m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

        row_start = m_start // self.cfgs.dims.size_lhs_sublane
        capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
        last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
        row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
        row_size = row_end - row_start

        return (pl.ds(row_start, row_size), 0, n_id)


def create_rhs_spec(index_map: IndexMaps, cfgs: GmmConfigs) -> RhsRef:
    """Creates a RhsRef with BlockSpecs for Pallas.

    Args:
      index_map: An instance of IndexMaps containing index mapping functions.
      cfgs: An instance of GmmConfigs.

    Returns:
      A RhsRef instance with BlockSpec objects for gate and up weights,
      scales, and biases, configured based on the provided GmmConfigs.
    """
    chunked = act_chunk(cfgs.fuse_act) > 0
    rhs_tile_n = 2 * cfgs.tiles.tile_n if chunked else cfgs.tiles.tile_n
    rhs_weight_spec = pl.BlockSpec(
        (None, cfgs.tiles.tile_k // cfgs.rhs_cfgs.packing, rhs_tile_n),
        index_map.rhs_weight_index_map,
        pipeline_mode=pl.Buffered(buffer_count=3),
    )

    rhs_scale_spec = rhs_bias_spec = None
    if cfgs.rhs_cfgs.has_bias:
        rhs_bias_spec = pl.BlockSpec(
            (None, 1, rhs_tile_n),
            index_map.rhs_bias_index_map,
        )
    if cfgs.rhs_cfgs.has_scale:
        if cfgs.rhs_cfgs.scale_block_n != 1 and cfgs.rhs_cfgs.scale_size_n >= 128:
            scale_tile_n = 128
        else:
            scale_tile_n = pl.cdiv(rhs_tile_n, cfgs.rhs_cfgs.scale_block_n)
        if cfgs.rhs_cfgs.scale_3d:
            rhs_scale_spec = pl.BlockSpec(
                (None, cfgs.num_quant_blocks_per_tile_k, scale_tile_n),
                index_map.rhs_scale_index_map_3d,
            )
        else:
            rhs_scale_spec = pl.BlockSpec(
                (
                    None,
                    cfgs.num_quant_blocks_per_tile_k,
                    1,
                    scale_tile_n,
                ),
                index_map.rhs_scale_index_map,
            )

    rhs_block_spec = WeightsRef(
        weight=rhs_weight_spec,
        scale=rhs_scale_spec,
        bias=rhs_bias_spec,
    )
    if cfgs.fuse_act is None or chunked:
        return rhs_block_spec
    # Up half's column offset comes from a sub-view in kernel_main; both
    # halves share this BlockSpec.
    return FusedWeightsRef(gate=rhs_block_spec, up=rhs_block_spec)


def generate_block_specs(
    metadata_ref: MetadataRef, cfgs: GmmConfigs
) -> Tuple[Tuple[pl.BlockSpec, RhsRef], pl.BlockSpec]:
    """Generates block specs for the given lhs, rhs, and out refs."""

    index_map = IndexMaps(metadata_ref, cfgs)
    bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)

    if cfgs.lhs_cfgs.row_tiles:
        lanes = pltpu.get_tpu_info().num_lanes
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (
                    bounded_slice_gm,
                    cfgs.dims.size_lhs_sublane,
                    cfgs.dims.size_k // 4 // lanes,
                    lanes,
                ),
                lambda n_id, gm_id, k_id: (
                    index_map.lhs_index_map(n_id, gm_id, 0) + (0,)
                ),
            ),
            # whole lane-dense scale array, fetched once
            scale=pl.BlockSpec(
                (pl.cdiv(cfgs.dims.size_m, lanes), lanes),
                lambda n_id, gm_id, k_id: (0, 0),
            ),
        )
    elif cfgs.lhs_cfgs.packed_rows:
        scale_block = cfgs.dims.size_k // 4 // PREQUANT_SCALE_LANES
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k // 4),
                index_map.lhs_index_map,
            ),
            scale=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, PREQUANT_SCALE_LANES),
                lambda n_id, gm_id, k_id: (
                    index_map.lhs_index_map(n_id, gm_id, 0)[:2] + (scale_block,)
                ),
            ),
        )
    elif cfgs.lhs_cfgs.lhs_is_quantized:
        lhs_block_spec = PrequantLhsRef(
            data=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k // 4),
                index_map.lhs_index_map,
            ),
            scale=pl.BlockSpec(
                (bounded_slice_gm, cfgs.dims.size_lhs_sublane, PREQUANT_SCALE_LANES),
                lambda n_id, gm_id, k_id: index_map.lhs_index_map(n_id, gm_id, 0),
            ),
        )
    else:
        lhs_block_spec = pl.BlockSpec(
            (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
            index_map.lhs_index_map,
        )

    rhs_block_spec = create_rhs_spec(index_map, cfgs)

    if cfgs.out_row_tiles:
        lanes = pltpu.get_tpu_info().num_lanes
        out_block_spec = pl.BlockSpec(
            (
                bounded_slice_gm,
                cfgs.dims.size_lhs_sublane,
                cfgs.dims.size_n // (2 * lanes),
                lanes,
            ),
            lambda n_id, gm_id, k_id: index_map.out_index_map(n_id, gm_id, k_id) + (0,),
        )
    else:
        out_tile_n = cfgs.tiles.tile_n // 2 if cfgs.out_pack_u32 else cfgs.tiles.tile_n
        out_block_spec = pl.BlockSpec(
            (
                bounded_slice_gm,
                cfgs.dims.size_lhs_sublane,
                out_tile_n,
            ),
            index_map.out_index_map,
        )

    in_specs = (lhs_block_spec, rhs_block_spec)
    return in_specs, out_block_spec


class GatherRefs(NamedTuple):
    """Refs of the lhs row gather (``gmm_v2(lhs_gather_rows=...)``)."""

    rows: Any  # SMEM i32[size_m]: lhs row of each GMM row
    lhs: PrequantLhsRef  # HBM, rows in source order
    data_buf: Any  # VMEM [2, tile_m, size_k // 4]: one slot per in-flight tile
    scale_buf: Any  # VMEM f32[2, tile_m, 128]
    sems: Any  # DMA semaphores [2 slots, (data, scale)]


class CombineRefs(NamedTuple):
    """Refs of the weighted row combine (``gmm_v2(combine_rows=...)``)."""

    rows: Any  # SMEM i32[size_m]: output row of each GMM row
    weights: Any  # SMEM f32[size_m]
    acc: Any  # VMEM f32[num_n, combine_num_rows, tile_n], live for the whole grid
    stage: Any  # VMEM f32[tile_m, tile_n]: one tile's rows for dynamic row reads


def _start_row_gather(gather: GatherRefs, metadata_ref, gm_id, slot, *, sublane):
    """One data and one scale DMA per row of gm tile ``gm_id`` into ``slot``."""
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    # Buffer row i holds GMM row m_start - m_start % sublane + i, as the lhs tile does.
    local = m_start % sublane

    def start_row(i, carry):
        src = gather.rows[m_start + i]
        dst = pl.ds(local + i, 1)
        pltpu.make_async_copy(
            gather.lhs.data.at[pl.ds(src, 1)],
            gather.data_buf.at[slot, dst],
            gather.sems.at[slot, 0],
        ).start()
        pltpu.make_async_copy(
            gather.lhs.scale.at[pl.ds(src, 1)],
            gather.scale_buf.at[slot, dst],
            gather.sems.at[slot, 1],
        ).start()
        return carry

    lax.fori_loop(0, m_end - m_start, start_row, 0)


def _wait_row_gather(gather: GatherRefs, metadata_ref, gm_id, slot):
    """Waits for the tile's row DMAs: their byte count as static row blocks at row 0."""
    num_rows = (
        metadata_ref.gm_id_to_m_offset[gm_id + 1]
        - metadata_ref.gm_id_to_m_offset[gm_id]
    )
    # Mosaic slices a tiled dim only at aligned offsets with static sizes.
    for bit in range(gather.data_buf.shape[1].bit_length()):
        rows = pl.ds(0, 1 << bit)

        @pl.when((num_rows >> bit) & 1 == 1)
        def _():
            for kind, buf in enumerate((gather.data_buf, gather.scale_buf)):
                pltpu.make_async_copy(
                    buf.at[slot, rows], buf.at[slot, rows], gather.sems.at[slot, kind]
                ).wait()


def _gathered_lhs_tile(gather: GatherRefs, metadata_ref, *, cfgs: GmmConfigs):
    """This tile's gathered lhs; the next tile's rows are fetched while it runs."""
    gm_id = pl.program_id(1)
    num_gm = pl.num_programs(1)
    # Tiles run n-major: after the last gm tile comes gm 0 of the next n.
    step = pl.program_id(0) * num_gm + gm_id
    slot = step % 2
    sublane = cfgs.dims.size_lhs_sublane

    @pl.when(pl.program_id(2) == 0)
    def _():
        # Tile 0's rows were started before the pipeline (kernel_main).
        @pl.when(step + 1 < pl.num_programs(0) * num_gm)
        def _():
            next_gm = jnp.where(gm_id + 1 < num_gm, gm_id + 1, 0)
            _start_row_gather(gather, metadata_ref, next_gm, 1 - slot, sublane=sublane)

        _wait_row_gather(gather, metadata_ref, gm_id, slot)

    return PrequantLhsRef(
        data=gather.data_buf.at[slot], scale=gather.scale_buf.at[slot]
    )


def _combine_tile_rows(
    acc, *, m_offset, m_start_local, m_end_local, combine: CombineRefs, cfgs
):
    """out_acc[rows[r]] += weights[r] * out_dtype(acc[r]) for this tile's rows, in f32."""
    n_id = pl.program_id(0)
    # Rounded as the unfused kernel writes its output.
    combine.stage[...] = acc.astype(cfgs.out_dtype).astype(jnp.float32)

    # The n pass's first tile; the grid is sequential, so acc lives across tiles.
    @pl.when(pl.program_id(1) == 0)
    def _():
        combine.acc[n_id] = jnp.zeros(combine.acc.shape[1:], jnp.float32)

    def add_row(i, carry):
        row = m_offset + i
        combine.acc[n_id, pl.ds(combine.rows[row], 1), :] += (
            combine.stage[pl.ds(i, 1), :] * combine.weights[row]
        )
        return carry

    lax.fori_loop(m_start_local, m_end_local, add_row, 0)


def _fused_inner_kernel(
    *refs, cfgs, gather: GatherRefs | None, combine: CombineRefs | None
):
    """``inner_kernel`` with the lhs from the row gather and/or no pipelined output."""
    refs = list(refs)
    metadata_ref = refs[-1]
    if gather is None:
        tiled_lhs_ref = refs.pop(0)
    else:
        tiled_lhs_ref = _gathered_lhs_tile(gather, metadata_ref, cfgs=cfgs)
    tiled_rhs_ref = refs.pop(0)
    tiled_out_ref = refs.pop(0) if combine is None else None
    inner_kernel(
        tiled_lhs_ref, tiled_rhs_ref, tiled_out_ref, *refs, cfgs=cfgs, combine=combine
    )


def _write_combined(combine: CombineRefs, out_ref, num_gm, *, cfgs: GmmConfigs):
    """Casts the f32 combine accumulator into the output once, after the grid."""

    # No tile ran (no rows in any group): every output row is zero.
    @pl.when(num_gm == 0)
    def _():
        combine.acc[...] = jnp.zeros(combine.acc.shape, jnp.float32)

    tile_n = cfgs.tiles.tile_n
    for n_id in range(combine.acc.shape[0]):
        out_ref[:, n_id * tile_n : (n_id + 1) * tile_n] = combine.acc[n_id].astype(
            out_ref.dtype
        )


# Define kernels.


def inner_kernel(
    # In
    tiled_lhs_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: RhsRef,  # [tile_k, tile_n]
    # Out
    tiled_out_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Scratch
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
    combine: CombineRefs | None = None,
):
    """Inner kernel invoked by emit_pipeline to perform matmul.

    tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
    Additionally, m_start and m_end does not have to align with tile boundaries
    [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
    [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
    invalid data and needs to be masked out.

    Args:
        tiled_lhs_ref: Contains value lhs[m_start:m_end, k_start:k_end]
        tiled_rhs_ref: Contains value rhs[g_id, k_start:k_end, n_start:n_end]. where
            g_id is the group associated with lhs[m_start:m_end, :]
        tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
        partial_out_ref: Contains last size_lhs_sublane rows of the previous output.
            Will be initialized to zero if this is first tile for grid[n_id, :, :].
        acc_ref: Reference to the accumulator.
        metadata_ref: Reference to the metadata.
        cfgs: GmmConfigs.
    """

    def _matmul(is_first_k_step: bool, is_last_k_step: bool, rows: int | None = None):
        if cfgs.out_row_tiles and not (is_first_k_step and is_last_k_step):
            return  # never runs: out_row_tiles has one k step (make_gmm_configs)
        tile_m = cfgs.tiles.tile_m if rows is None else rows
        n_sub = tile_m // cfgs.dims.size_lhs_sublane
        lhs_is_quantized = cfgs.lhs_cfgs.lhs_is_quantized
        if cfgs.lhs_cfgs.row_tiles:
            tiled_lhs = None  # unpacked straight from the tiles below
        elif lhs_is_quantized and len(tiled_lhs_ref.data.shape) == 2:
            # Gathered rows: [tile_m, tile_k // 4] and [tile_m, 128] slot views.
            tiled_lhs = tiled_lhs_ref.data[:tile_m]
            tiled_lhs_scale = tiled_lhs_ref.scale[:tile_m]
        elif lhs_is_quantized:
            tiled_lhs = tiled_lhs_ref.data[:n_sub].reshape(-1, cfgs.tiles.tile_k // 4)
            tiled_lhs_scale = tiled_lhs_ref.scale[:n_sub].reshape(
                -1, PREQUANT_SCALE_LANES
            )
        else:
            tiled_lhs = tiled_lhs_ref[:n_sub].reshape(-1, cfgs.tiles.tile_k)
        num_quant_blocks_per_tile_k = cfgs.num_quant_blocks_per_tile_k
        # When rhs is packed (quantized dtype packed into uint32), unpack it
        # back to the original dtype using pltpu.bitcast which operates on K
        # axis. This expands the K dimension back to tile_k.
        tiled_rhs = tiled_rhs_ref.get_weight(cfgs.rhs_cfgs.quant_dtype)

        if cfgs.rhs_cfgs.dequantize_in_vmem or cfgs.rhs_cfgs.requantize_in_vmem:
            # Zero-stride load broadcasts each group scale over its K rows.
            group_k = cfgs.rhs_cfgs.quant_block_size

            def load_group_scales(ref):
                # Mosaic strided loads need 32-bit elements; bf16 scales fall back.
                if ref.dtype == jnp.float32:
                    return ref[:, pl.ds(0, group_k, 0), :]
                return jnp.broadcast_to(
                    ref[...], (ref.shape[0], group_k, ref.shape[-1])
                )

            if isinstance(tiled_rhs_ref, FusedWeightsRef):
                scales = jnp.concatenate(
                    [
                        load_group_scales(tiled_rhs_ref.gate.scale),
                        load_group_scales(tiled_rhs_ref.up.scale),
                    ],
                    axis=-1,
                )
            else:
                scales = load_group_scales(tiled_rhs_ref.scale)
            rhs_shape = tiled_rhs.shape
            tiled_rhs = (
                tiled_rhs.astype(tiled_lhs.dtype).reshape(
                    num_quant_blocks_per_tile_k, group_k, rhs_shape[-1]
                )
                * scales.astype(tiled_lhs.dtype)
            ).reshape(rhs_shape)
            if cfgs.rhs_cfgs.requantize_in_vmem:
                # Group scales are pre-divided by the channel scale; fp8 lives only in VMEM.
                tiled_rhs = jnp.clip(tiled_rhs, -448, 448).astype(jnp.float8_e4m3fn)
            else:
                num_quant_blocks_per_tile_k = 1

        valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
        if is_last_k_step and valid_k != 0:
            mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, 0) < valid_k
            tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)

        if cfgs.lhs_cfgs.quant_dtype is None:
            # Weight-only (W4A16): upcast the rhs in VMEM and let the MXU run
            # a full-precision matmul; the rhs scale below dequantizes.
            if cfgs.rhs_cfgs.quant_dtype is not None:
                tiled_rhs = tiled_rhs.astype(tiled_lhs.dtype)
            acc_list = []
            mxu_size = pltpu.get_tpu_info().mxu_column_size
            rhs_qbs = (
                cfgs.tiles.tile_k
                if cfgs.rhs_cfgs.dequantize_in_vmem
                else cfgs.rhs_cfgs.quant_block_size
            )
            rhs_cols = tiled_rhs.shape[1]
            for start_n in range(0, rhs_cols, mxu_size):
                end_n = min(rhs_cols, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((tile_m, col_size), dtype=acc_ref.dtype)
                for b_id in range(num_quant_blocks_per_tile_k):
                    k_start = b_id * rhs_qbs
                    k_end = (b_id + 1) * rhs_qbs
                    partial_result = jnp.matmul(
                        tiled_lhs[:, k_start:k_end],
                        tiled_rhs[k_start:k_end, start_n:end_n],
                        preferred_element_type=jnp.float32,
                    )
                    if cfgs.rhs_cfgs.has_scale and not cfgs.rhs_cfgs.dequantize_in_vmem:
                        tiled_rhs_scale = tiled_rhs_ref.get_scale(
                            b_id, cfgs.rhs_cfgs.scale_block_n
                        )
                        scale = tiled_rhs_scale[..., start_n:end_n]
                        assert scale.shape[0] == 1
                        scale = jnp.tile(scale, (tile_m, 1))
                        partial_result *= scale
                    acc_n = acc_n + partial_result
                acc_list.append(acc_n.astype(acc_ref.dtype))
            acc = jnp.concatenate(acc_list, axis=1)
        else:
            # Quantized matmul path.
            lhs_q_dtype = cfgs.lhs_cfgs.quant_dtype
            q_block_size = cfgs.lhs_cfgs.quant_block_size

            if jnp.issubdtype(lhs_q_dtype, jnp.floating):
                dtype_max = float(jnp.finfo(lhs_q_dtype).max)
                preferred_element_type = jnp.float32
            else:
                dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
                preferred_element_type = jnp.int32

            # Without n outer loop, result of quantized matmul becomes available only
            # at the last iteration of the loop. This means [tile_m, tile_n] value
            # needs to be stored until the last iteration. By adding n outer loop,
            # result of [tile_m, mxu_size] becomes available at the end of every k
            # inner loop which can be used to pipeline subsequent VPU or VST ops with
            # MXU ops for the next [tile_m, mxu_size].
            acc_list = []
            mxu_size = pltpu.get_tpu_info().mxu_column_size
            rhs_cols = tiled_rhs.shape[1]
            row_scale = cfgs.lhs_cfgs.row_scale
            k_step = q_block_size
            scales_dtype = jnp.float32 if _FP32_MOE_SCALES else acc_ref.dtype
            row_out = None
            staged = cfgs.out_row_tiles_staged
            if cfgs.out_row_tiles:
                # each MXU column chunk is stored as soon as it is done (make_gmm_configs: one k
                # step, no bias / fuse_act): no whole-tile accumulator live in the epilogue
                assert mxu_size % 256 == 0, mxu_size
                gm_id = pl.program_id(1)
                m_start = metadata_ref.gm_id_to_m_offset[gm_id]
                m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane
                m_end_local = metadata_ref.gm_id_to_m_offset[gm_id + 1] - m_offset
                row_out = _RowTileOut.make(
                    tiled_out_ref, partial_out_ref, tile_m, m_start - m_offset, m_end_local,
                    gm_id == 0, cfgs.dims.size_lhs_sublane,
                )  # fmt: skip
            if cfgs.lhs_cfgs.row_tiles:
                lhs_q_all = _unpack_row_tiles(tiled_lhs_ref.data, tile_m, lhs_q_dtype)
                gm_id = pl.program_id(1)
                m_start = metadata_ref.gm_id_to_m_offset[gm_id]
                row_s = _lane_dense_column(
                    tiled_lhs_ref.scale,
                    m_start - m_start % cfgs.dims.size_lhs_sublane,
                    tile_m,
                )
                k_step = cfgs.rhs_cfgs.quant_block_size
            elif cfgs.lhs_cfgs.packed_rows:
                # quarter b of the row is byte b of its words; scale = word K / 4's f32
                lhs_q_all = _unpack_fp8_block(tiled_lhs, lhs_q_dtype)
                row_s = pltpu.bitcast(tiled_lhs_scale, jnp.float32)[:, :1]
                k_step = cfgs.rhs_cfgs.quant_block_size
            elif row_scale:
                # one scale per row over the tile's K: partials need only their rhs scale
                row_abs_max = jnp.max(jnp.abs(tiled_lhs), axis=1, keepdims=True)
                row_s = row_abs_max / dtype_max
                row_s_inv = jnp.where(row_s == 0, 0, 1 / row_s)
                lhs_q_all = (tiled_lhs * row_s_inv).astype(lhs_q_dtype)
                k_step = cfgs.rhs_cfgs.quant_block_size
            for start_n in range(0, rhs_cols, mxu_size):
                end_n = min(rhs_cols, start_n + mxu_size)
                col_size = end_n - start_n

                acc_n = jnp.zeros((tile_m, col_size), dtype=acc_ref.dtype)
                for start_k in range(0, cfgs.tiles.tile_k, k_step):
                    end_k = min(cfgs.tiles.tile_k, start_k + k_step)
                    block_rhs = tiled_rhs[start_k:end_k, start_n:end_n]
                    if row_scale:
                        block_acc = jnp.matmul(
                            lhs_q_all[:, start_k:end_k],
                            block_rhs,
                            preferred_element_type=preferred_element_type,
                        ).astype(acc_ref.dtype)
                        b_id = start_k // cfgs.rhs_cfgs.quant_block_size
                        rs = tiled_rhs_ref.get_scale(b_id, cfgs.rhs_cfgs.scale_block_n)
                        acc_n += (
                            block_acc.astype(scales_dtype)
                            * rs[..., start_n:end_n].astype(scales_dtype)
                        ).astype(acc_ref.dtype)
                        continue
                    if lhs_is_quantized:
                        # tile_k == size_k (make_gmm_configs), so start_k is global.
                        b = start_k // q_block_size
                        w0 = b * (q_block_size // 4)
                        block_lhs_q = _unpack_fp8_block(
                            tiled_lhs[:, w0 : w0 + q_block_size // 4], lhs_q_dtype
                        )
                        block_scale = tiled_lhs_scale[:, b : b + 1]
                    else:
                        block_lhs = tiled_lhs[:, start_k:end_k]

                        # Perform lhs quantization. Note that for every block_lhs,
                        # same computation will be performed tiles_n//mxu_size times.
                        # But we can let compiler perform CSE and avoid recomputation.
                        block_lhs_q, block_scale = _quantize_lhs_block(
                            block_lhs, lhs_q_dtype, dtype_max
                        )

                    block_acc = jnp.matmul(
                        block_lhs_q,
                        block_rhs,
                        preferred_element_type=preferred_element_type,
                    ).astype(acc_ref.dtype)

                    rhs_scale = None
                    # Apply rhs subchannel scale per quant block.
                    if cfgs.rhs_cfgs.has_scale and not cfgs.rhs_cfgs.requantize_in_vmem:
                        b_id = start_k // cfgs.rhs_cfgs.quant_block_size
                        rhs_scale_slice = tiled_rhs_ref.get_scale(
                            b_id, cfgs.rhs_cfgs.scale_block_n
                        )
                        rhs_scale = rhs_scale_slice[..., start_n:end_n]

                    acc_n += _scale_quantized_partial(
                        block_acc,
                        block_scale,
                        rhs_scale,
                        scales_dtype=scales_dtype,
                    )
                if row_scale:
                    acc_n = (
                        acc_n.astype(scales_dtype) * row_s.astype(scales_dtype)
                    ).astype(acc_ref.dtype)
                if row_out is not None and staged:
                    acc_ref[:tile_m, start_n:end_n] = jnp.where(
                        row_out.keep, acc_n, 0
                    ).astype(acc_ref.dtype)
                    continue
                if row_out is not None:
                    row_out.store(acc_n, start_n)
                    continue
                acc_list.append(acc_n)
            if row_out is not None and staged:
                # the bf16 epilogue on the staged tile (acc_ref, free with one k step), then packed
                sub = cfgs.dims.size_lhs_sublane
                prev = jnp.where(
                    gm_id == 0, jnp.zeros_like(partial_out_ref), partial_out_ref[...]
                )
                acc_ref[:sub] = acc_ref[:sub] + prev.astype(acc_ref.dtype)
                last = pl.multiple_of((m_end_local // sub) * sub, sub)
                partial_out_ref[...] = jnp.where(
                    m_end_local % sub == 0,
                    jnp.zeros_like(partial_out_ref),
                    acc_ref[pl.ds(last, sub), :].astype(partial_out_ref.dtype),
                )
                _pack_row_tiles(acc_ref, tile_m, tiled_out_ref)
                return
            if row_out is not None:
                row_out.carry(m_end_local)
                return
            acc = jnp.concatenate(acc_list, axis=1)

        if not is_first_k_step:
            assert rows is None
            acc += acc_ref[...]

        if is_last_k_step:
            if cfgs.rhs_cfgs.has_bias:
                tiled_rhs_bias = tiled_rhs_ref.get_bias()
                if cfgs.rhs_cfgs.requantize_in_vmem:
                    # FP8 mode: this buffer is rhs_channel_scale, applied per column.
                    acc *= tiled_rhs_bias.astype(acc.dtype)
                else:
                    acc += tiled_rhs_bias.astype(acc.dtype)

            gm_id = pl.program_id(1)

            # Mask out rows that does not belong to the current group.
            m_start = metadata_ref.gm_id_to_m_offset[gm_id]
            m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]

            m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

            m_start_local = m_start - m_offset
            m_end_local = m_end - m_offset

            if combine is not None:
                _combine_tile_rows(
                    acc,
                    m_offset=m_offset,
                    m_start_local=m_start_local,
                    m_end_local=m_end_local,
                    combine=combine,
                    cfgs=cfgs,
                )
                return

            acc = apply_act_fn(acc, cfgs.tiles.tile_n, cfgs.fuse_act)
            iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
            mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
            sub = cfgs.dims.size_lhs_sublane
            bf_shape = (n_sub, sub, cfgs.tiles.tile_n)
            acc_masked = jnp.where(mask, acc, 0).reshape(bf_shape)
            partial_out_zeros = jnp.zeros_like(partial_out_ref)
            last_row = m_end_local // sub
            if cfgs.out_pack_u32:
                bf = acc_masked.astype(jnp.bfloat16)
                prev = jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])
                # Pack directly to u32 in tiled_out_ref, then add prev into row-block 0 and read last_row from tiled_out_ref (ZERO f32 reduction!)
                half = cfgs.tiles.tile_n // 2
                lo = lax.bitcast_convert_type(bf[:, :, :half], jnp.uint16).astype(jnp.uint32)
                hi = lax.bitcast_convert_type(bf[:, :, half:], jnp.uint16).astype(jnp.uint32)
                tiled_out_ref[:n_sub] = lax.bitwise_or(lo, lax.shift_left(hi, jnp.uint32(16)))
                u0 = tiled_out_ref[0]
                b0_lo = lax.bitcast_convert_type(lax.shift_left(u0, jnp.uint32(16)), jnp.float32).astype(jnp.bfloat16) + prev[:, :half]
                b0_hi = lax.bitcast_convert_type(lax.bitwise_and(u0, jnp.uint32(0xFFFF0000)), jnp.float32).astype(jnp.bfloat16) + prev[:, half:]
                tiled_out_ref[0] = lax.bitwise_or(
                    lax.bitcast_convert_type(b0_lo, jnp.uint16).astype(jnp.uint32),
                    lax.shift_left(lax.bitcast_convert_type(b0_hi, jnp.uint16).astype(jnp.uint32), jnp.uint32(16)),
                )
                ul = tiled_out_ref[last_row]
                bl_lo = lax.bitcast_convert_type(lax.shift_left(ul, jnp.uint32(16)), jnp.float32).astype(jnp.bfloat16)
                bl_hi = lax.bitcast_convert_type(lax.bitwise_and(ul, jnp.uint32(0xFFFF0000)), jnp.float32).astype(jnp.bfloat16)
                last_block = jnp.concatenate([bl_lo, bl_hi], axis=-1)
                partial_out_ref[...] = jnp.where(m_end_local % sub == 0, partial_out_zeros, last_block)
            else:
                # Write the final output to the output ref; rows past a short body's rows are past the
                # group and get written by a later tile (or are never read).
                tiled_out_ref[:n_sub] = acc_masked.astype(tiled_out_ref.dtype)
                tiled_out_ref[0] += jnp.where(
                    gm_id == 0, partial_out_zeros, partial_out_ref[...]
                )
                partial_out_ref[...] = jnp.where(
                    m_end_local % sub == 0,
                    partial_out_zeros,
                    tiled_out_ref[last_row],
                )
        else:
            acc_ref[...] = acc

    # Define matmul wrapper functions.
    @jax.named_scope("matmul_first_last")
    def matmul_first_last():
        level = cfgs.tiles.row_level
        if not level:
            _matmul(is_first_k_step=True, is_last_k_step=True)
            return
        gm_id = pl.program_id(1)
        m_start = metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
        m_end_local = m_end - (m_start - m_start % cfgs.dims.size_lhs_sublane)
        sizes = list(range(level, cfgs.tiles.tile_m, level)) + [cfgs.tiles.tile_m]
        for i, r in enumerate(sizes):
            lo = sizes[i - 1] if i else 0
            cond = (
                m_end_local > lo
                if r == sizes[-1]
                else jnp.logical_and(m_end_local > lo, m_end_local <= r)
            )
            pl.when(cond)(functools.partial(_matmul, True, True, r))

    @jax.named_scope("matmul_first")
    def matmul_first():
        _matmul(is_first_k_step=True, is_last_k_step=False)

    @jax.named_scope("matmul")
    def matmul():
        _matmul(is_first_k_step=False, is_last_k_step=False)

    @jax.named_scope("matmul_last")
    def matmul_last():
        _matmul(is_first_k_step=False, is_last_k_step=True)

    # Select and execute matmul function based on the current step.
    num_k = pl.num_programs(2)
    k_id = pl.program_id(2)

    is_first_k_step = k_id == 0
    is_last_k_step = k_id == (num_k - 1)

    lax.cond(
        is_first_k_step,
        lambda: lax.cond(
            is_last_k_step,
            matmul_first_last,
            matmul_first,
        ),
        lambda: lax.cond(
            is_last_k_step,
            matmul_last,
            matmul,
        ),
    )


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
    """Fills the metadata for the given lhs group sizes and group offset.

    Iterates over the lhs group sizes and if the group id is valid, determines
    the number of gm tiles that are needed to process the current group. Then,
    it fills starting and ending offset (gm_id_to_m_offset), and the group id
    (gm_id_to_group_id) for each gm tile.

    Args:
        lhs_group_sizes_ref: The group sizes of lhs.
        group_offset_ref: Offset of the first group to process.
        metadata_ref: Metadata that is used to determine the group id and m offsets
            for each gmm tile.
        cfgs: GmmConfigs.

    Returns:
        The number of gm tiles to process lhs with given group offset.
    """

    group_offset = group_offset_ref[0]
    max_num_group = group_offset + cfgs.dims.size_group
    metadata_ref.gm_id_to_m_offset[0] = 0

    @jax.named_scope("inner_tm_loop")
    def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id):
        local_offset = curr_m_offset % cfgs.dims.size_lhs_sublane
        tm_size = jnp.minimum(
            cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset
        )

        metadata_ref.gm_id_to_group_id[tm_id] = group_id

        next_m_offset = curr_m_offset + tm_size
        metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
        metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset

        return next_m_offset

    @jax.named_scope("outer_group_loop")
    def outer_group_loop(lhs_group_id, carry):
        num_gm, start_m_offset = carry

        group_id = lhs_group_id - group_offset
        group_size = lhs_group_sizes_ref[lhs_group_id]
        end_m_offset = start_m_offset + group_size

        # Assume following arguments:
        # - size_lhs_sublane & tile_m = 4
        # - group_size = 3
        # - start_m_offset = 7
        #
        # If we visualize it, it will look like this where:
        # - |: denotes boundaries between sublanes
        # - 0: denotes values for other groups
        # - 1: denotes values for the current group
        # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
        #
        # In this example, we see that we require processing 2 m tiles.
        # But, performing a naive cdiv(group_size, tile_m) will return 1.
        # Instead, adding local_offset will give us the correct value.
        local_offset = start_m_offset % cfgs.dims.size_lhs_sublane
        aligned_group_size = group_size + local_offset
        curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)

        # We need to handle cases where we should not process the group.
        # 1. Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
        # 2. If group comes before the group_offset, we should not process it.
        should_process = jnp.logical_and(group_size > 0, group_id >= 0)
        curr_num_gm = jnp.where(should_process, curr_num_gm, 0)
        next_num_gm = num_gm + curr_num_gm

        tm_loop_fn = functools.partial(
            inner_tm_loop,
            end_m_offset=end_m_offset,
            group_id=group_id,
        )
        lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

        return next_num_gm, end_m_offset

    num_gm, _ = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0))
    return num_gm


def zero_out_start(
    out_ref: jax.Array,  # [size_m, size_n]
    zero_ref: jax.Array,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    dims: Dimensions,
):
    """Zero out output rows that are not used in the computation."""

    num_lanes = pltpu.get_tpu_info().num_lanes
    assert num_lanes == zero_ref.shape[-1]
    zero_ref[...] = jnp.zeros_like(zero_ref)

    zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    row_size = zero_dma.shape[0]

    compute_start = metadata_ref.gm_id_to_m_offset[0]
    compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

    left_zero_start = 0
    left_zero_end = compute_start // dims.size_lhs_sublane
    left_zero_size = left_zero_end - left_zero_start
    left_num_loops = pl.cdiv(left_zero_size, row_size)

    right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
    right_zero_end = out_dma.shape[0]
    right_zero_size = right_zero_end - right_zero_start
    right_num_loops = pl.cdiv(right_zero_size, row_size)

    def fill_zero(i, zero_size, *, start, end):
        dma_start = start + i * row_size
        dma_end = jnp.minimum(dma_start + row_size, end)
        dma_size = dma_end - dma_start

        # Static loop. Will be unrolled during compile time.
        for n_start in range(0, out_ref.shape[-1], num_lanes):
            n_end = n_start + num_lanes
            pltpu.make_async_copy(
                src_ref=zero_dma.at[pl.ds(0, dma_size)],
                dst_ref=out_dma.at[pl.ds(dma_start, dma_size), :, n_start:n_end],
                sem=semaphore_ref.at[0],
            ).start(priority=1)

        return zero_size + dma_size

    @jax.named_scope("left_fill_zero")
    def left_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=left_zero_start, end=left_zero_end)

    @jax.named_scope("right_fill_zero")
    def right_fill_zero(i, zero_size):
        return fill_zero(i, zero_size, start=right_zero_start, end=right_zero_end)

    zero_size = lax.fori_loop(0, left_num_loops, left_fill_zero, 0)
    zero_size = lax.fori_loop(0, right_num_loops, right_fill_zero, zero_size)
    return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
    pltpu.make_async_copy(
        src_ref=out_dma.at[pl.ds(0, zero_size)],
        dst_ref=out_dma.at[pl.ds(0, zero_size)],
        sem=semaphore_ref.at[0],
    ).wait()


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: jax.Array,  # [size_m, size_k]
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    # Out
    out_ref: jax.Array,  # [size_m, size_n]
    # Scratch memory
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | None,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | None,  # [1]
    *,
    cfgs: GmmConfigs,
    gather: GatherRefs | None = None,
    combine: CombineRefs | None = None,
):
    """Entry point for GMM kernel.

    Computes metadata to determine which rows of lhs needs processing and how
    they will be tiled. And then, invoke inner kernel using metadata.

     Uses the following notation:
    - g: rhs group dimension
    - m: Batch dimension
    - gm: Batch tiling dimension. Aligned to size_lhs_sublane and has tile size
        of tile_m. Skips over empty groups and accounts for revisited tiles.
    - k: in dimension
    - n: out dimension

    Args:
        lhs_group_sizes_ref: Reference to the group sizes of lhs.
        group_offset_ref: Reference to the group offset.
        lhs_ref: Reference to the lhs.
        rhs_ref: Reference to the rhs.
        out_ref: Reference to the out.
        partial_out_ref: Reference to the partial output.
        acc_ref: Reference to the accumulator.
        metadata_ref: Reference to the metadata.
        zero_ref: Scratch memory for storing zero values used in initialization.
        semaphore_ref: Semaphore for zero initialization DMAs.
        cfgs: GmmConfigs.
    """

    if cfgs.fuse_act is not None:
        assert acc_ref.shape[1] == 2 * cfgs.tiles.tile_n, (
            f"acc_ref's n dimension {acc_ref.shape[1]} should be 2x of tile_n"
            f" {cfgs.tiles.tile_n} when fuse_act is not None"
        )
        assert partial_out_ref.shape[1] == cfgs.tiles.tile_n, (
            f"partial_out_ref's n dimension {partial_out_ref.shape[1]} should match"
            f" tile_n {cfgs.tiles.tile_n} when fuse_act is not None"
        )

    num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
    assert num_k * cfgs.tiles.tile_k < cfgs.dims.size_k + cfgs.tiles.tile_k, (
        f"num_k {num_k} * tile_k {cfgs.tiles.tile_k} should be greater than or"
        f" equal to size_k {cfgs.dims.size_k}"
    )
    num_n = pl.cdiv(cfgs.dims.size_n, cfgs.tiles.tile_n)
    assert num_n * cfgs.tiles.tile_n < cfgs.dims.size_n + cfgs.tiles.tile_n, (
        f"num_n {num_n} * tile_n {cfgs.tiles.tile_n} should be greater than or"
        f" equal to size_n {cfgs.dims.size_n}"
    )

    # Pack along K (2nd minor dim) so that pltpu.bitcast can unpack inside the
    # kernel.
    # [G, K, N] -> [G, K//packing, N] uint32
    if cfgs.rhs_cfgs.quant_dtype is not None:
        rhs_weight = rhs_ref.weight
        rhs_weight = rhs_weight.bitcast(jnp.uint32)
        assert rhs_weight.shape == (
            cfgs.dims.size_group,
            cfgs.dims.size_k // cfgs.rhs_cfgs.packing,
            cfgs.dims.size_n * (2 if cfgs.fuse_act else 1),
        )
        rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)

    # Fill metadata buffer and return number of group & m iterations.
    num_gm = fill_metadata(
        lhs_group_sizes_ref,
        group_offset_ref,
        metadata_ref,
        cfgs=cfgs,
    )

    in_specs, out_specs = generate_block_specs(metadata_ref, cfgs)
    body = functools.partial(inner_kernel, cfgs=cfgs)
    if gather is not None or combine is not None:
        body = functools.partial(
            _fused_inner_kernel, cfgs=cfgs, gather=gather, combine=combine
        )
        if gather is not None:
            in_specs = in_specs[1:]
        if combine is not None:
            out_specs = ()

    if gather is not None:
        # Overlaps the pipeline's first weight fetch.
        @pl.when(num_gm > 0)
        def _():
            _start_row_gather(
                gather, metadata_ref, 0, 0, sublane=cfgs.dims.size_lhs_sublane
            )

    if cfgs.zero_init:
        zero_size = zero_out_start(
            out_ref,
            zero_ref,
            semaphore_ref,
            metadata_ref,
            num_gm,
            dims=cfgs.dims,
        )

    # Execute the inner kernel.
    pipeline_fn = pltpu.emit_pipeline(
        body,
        grid=(num_n, num_gm, num_k),
        in_specs=in_specs,
        out_specs=out_specs,
    )

    # Bounded slice requires second last dim to be aligned to the sublane size.
    # rhs_ref uses static tiling thus reshape is not needed.
    if gather is not None:
        lhs_in = None
    elif cfgs.lhs_cfgs.row_tiles:
        lhs_in = PrequantLhsRef(
            data=lhs_ref.data.reshape(
                -1, cfgs.dims.size_lhs_sublane, *lhs_ref.data.shape[1:]
            ),
            scale=lhs_ref.scale,
        )
    elif cfgs.lhs_cfgs.lhs_is_quantized:
        lhs_in = PrequantLhsRef(
            data=lhs_ref.data.reshape(
                -1, cfgs.dims.size_lhs_sublane, lhs_ref.data.shape[-1]
            ),
            scale=lhs_ref.scale.reshape(
                -1, cfgs.dims.size_lhs_sublane, lhs_ref.scale.shape[-1]
            ),
        )
    else:
        lhs_in = lhs_ref.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.shape[-1])
    if combine is None:
        out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, *out_ref.shape[1:])
    scratches = [partial_out_ref, acc_ref, metadata_ref]
    if cfgs.fuse_act is not None and not act_chunk(cfgs.fuse_act):
        # Up half = sub-view of rhs_ref at column size_n.
        rhs_up_ref = WeightsRef(
            weight=rhs_ref.weight.at[..., cfgs.dims.size_n :],
            # The scale ref must be offset to point to the up half's columns
            # like the weight ref.
            scale=(
                rhs_ref.scale.at[..., cfgs.dims.size_n // cfgs.rhs_cfgs.scale_block_n :]
                if rhs_ref.scale is not None
                else None
            ),
            bias=(
                rhs_ref.bias.at[..., cfgs.dims.size_n :]
                if rhs_ref.bias is not None
                else None
            ),
        )
        rhs_inner_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)
    else:
        rhs_inner_ref = rhs_ref
    if gather is None and combine is None:
        pipeline_fn(lhs_in, rhs_inner_ref, out_in, scratches=scratches)
    else:
        pipeline_refs = ([] if gather is not None else [lhs_in]) + [rhs_inner_ref]
        if combine is None:
            pipeline_refs.append(out_in)
        pipeline_fn(*pipeline_refs, scratches=scratches)
        if combine is not None:
            _write_combined(combine, out_ref, num_gm, cfgs=cfgs)

    if cfgs.zero_init:
        zero_out_end(out_ref, semaphore_ref, zero_size, dims=cfgs.dims)


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
) -> TileSizes:
    """Calculate optimal tile sizes for GMM kernel."""

    lhs_dtype = lhs_cfgs.quant_dtype or lhs_cfgs.dtype
    rhs_dtype = rhs_cfgs.dtype
    lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
    rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
    if rhs_cfgs.requantize_in_vmem:
        rhs_bits = max(rhs_bits, 8)
    if rhs_cfgs.dequantize_in_vmem:
        # Reserve room for the unpacked compute tile as well as packed DMA.
        rhs_bits = max(rhs_bits, jax.dtypes.itemsize_bits(lhs_cfgs.dtype))
    base_rhs_bytes_multiplier = 2 if fuse_act else 1

    # When using bf16 for lhs and rhs, 128 is the largest tile_m value that is
    # safe to use for most scenarios. But if lower bitwidth is used, we need
    # to tweak tile_m to account for using faster hardware unit.
    # TODO(kyuyeunk): Account for different TPU hardware specs.
    bf16_bf16_tile_m = 128
    lhs_mod = min(pl.cdiv(16, lhs_bits), 2)
    rhs_mod = min(pl.cdiv(16, rhs_bits), 2)
    tile_m = bf16_bf16_tile_m * lhs_mod // rhs_mod
    tile_m = min(tile_m, dims.size_m)

    # Per-buffer VMEM target for triple-buffered RHS.
    num_rhs_buffers = 3
    base_rhs_size_bytes = (
        dims.size_k * dims.size_n * rhs_bits // 8 * base_rhs_bytes_multiplier
    )
    if lhs_cfgs.quant_dtype is None and rhs_cfgs.quant_dtype is not None:
        # Weight-only kernels unpack one RHS tile to the LHS dtype before the dot;
        # charge that temporary and the per-buffer scales, not just the packed bytes.
        unpacked_rhs_bytes = (
            dims.size_k * dims.size_n * lhs_bits // 8 * base_rhs_bytes_multiplier
        )
        base_rhs_size_bytes += pl.cdiv(unpacked_rhs_bytes, num_rhs_buffers)
        if rhs_cfgs.has_scale:
            scale_bits = jax.dtypes.itemsize_bits(rhs_cfgs.scale_dtype)
            base_rhs_size_bytes += (
                pl.cdiv(dims.size_k, rhs_cfgs.quant_block_size)
                * pl.cdiv(dims.size_n, rhs_cfgs.scale_block_n)
                * scale_bits
                // 8
                * base_rhs_bytes_multiplier
            )

    scratch_reserve_bytes = 0
    if fuse_act:
        acc_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4  # bf16 vs f32 acc
        out_bytes = 2  # bf16 output / partial-out tile
        lhs_bytes = lhs_bits // 8
        scratch_bytes_per_m = (
            (
                2 * dims.size_n * acc_bytes  # gate||up accumulator
                + 2 * dims.size_k * lhs_bytes  # lhs tile + double buffer
                + 2 * dims.size_n * out_bytes  # out tile + double buffer
            )
            * 3
            // 2
        )
        scratch_reserve_bytes = tile_m * scratch_bytes_per_m

        scratch_budget = vmem_limit_bytes // 2
        if scratch_reserve_bytes > scratch_budget:
            sublane = dims.size_lhs_sublane
            fit_tile_m = scratch_budget // scratch_bytes_per_m // sublane * sublane
            if fit_tile_m < sublane:
                raise ValueError(
                    f"fuse_act={fuse_act!r}: even the minimum tile_m={sublane} "
                    f"needs {sublane * scratch_bytes_per_m} B of VMEM scratch, over "
                    f"half the {vmem_limit_bytes} B budget "
                    f"(size_n={dims.size_n}, size_k={dims.size_k}); raise "
                    "vmem_limit_bytes or shrink the per-expert n/k."
                )
            tile_m = fit_tile_m
            scratch_reserve_bytes = tile_m * scratch_bytes_per_m

    rhs_vmem_target = (vmem_limit_bytes - scratch_reserve_bytes) // num_rhs_buffers

    # To avoid stalling MXU, we add some buffer room where tile_n cannot go
    # smaller than 2x of mxu_column_size.
    # we concat up and gate weight together when fuse_act is not None,
    # so min tile_n can be 1x of mxu_column_size in that case.
    # resulting in multiplying with 2x mxu_column_size in both cases.
    base_tile_n_multiple = 2 if not fuse_act else 1
    tile_n_limit = pltpu.get_tpu_info().mxu_column_size * base_tile_n_multiple
    tile_n_limit = min(tile_n_limit, dims.size_n)

    def _is_tile_k_quant_block_compatible(tk: int) -> bool:
        if tk % rhs_cfgs.quant_block_size != 0 and rhs_cfgs.quant_block_size % tk != 0:
            return False
        return True

    # Initialize tile_k and tile_n to their maximum valid values.
    num_k_tiles = num_n_tiles = 1
    num_lanes = pltpu.get_tpu_info().num_lanes
    tile_k = align_to(dims.size_k, num_lanes)
    tile_n = align_to(dims.size_n, num_lanes)

    # Multiple k tiles will introduce accumulation overhead. Thus, we first try
    # to fit rhs into vmem by only adjusting tile_n.

    # Decrease tile_n until rhs fits in vmem target.
    while (
        pl.cdiv(base_rhs_size_bytes, num_n_tiles) > rhs_vmem_target
        and tile_n > tile_n_limit
    ):
        num_n_tiles += 1
        tile_n = align_to(dims.size_n, num_n_tiles * num_lanes) // num_n_tiles

    rhs_tile_size_bytes = pl.cdiv(base_rhs_size_bytes, num_n_tiles)

    # If decreasing tile_n is no longer possible, we decrease tile_k instead.
    if tile_n < tile_n_limit:
        num_n_tiles -= 1
        tile_n = align_to(dims.size_n, num_n_tiles * num_lanes) // num_n_tiles
        rhs_tile_size_bytes = pl.cdiv(base_rhs_size_bytes, num_n_tiles)

    # Decrease tile_k until rhs fits in vmem target and tile_k is valid.
    # The tile_n loop can stop exactly at tile_n_limit while the RHS tile is
    # still too large, so this cannot be nested only under tile_n < tile_n_limit.
    if rhs_tile_size_bytes > rhs_vmem_target:
        while pl.cdiv(
            rhs_tile_size_bytes, num_k_tiles
        ) > rhs_vmem_target or not _is_tile_k_quant_block_compatible(tile_k):
            num_k_tiles += 1
            tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

    if tile_n == 0 or tile_k == 0:
        raise ValueError(
            f"Could not find valid tile sizes for {dims=} and {rhs_vmem_target=}."
        )

    return TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n)


def default_vmem_limit_bytes() -> int:
    """The VMEM budget ``gmm_v2`` sizes tiles against when given none."""
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)


# ``calculate_tiling`` reads ``size_m`` only to cap tile_m (at most 256 rows),
# so any M this large gets the large-M (prefill) tiling.
_LARGE_SIZE_M = 1 << 20


def _dividing_tile_n(size_n: int, tile_n: int) -> int:
    """The N tile ``make_gmm_configs`` runs for a requested ``tile_n``:
    ``tile_n`` when it divides ``size_n``, else the largest lane-aligned divisor
    of ``size_n`` below it."""
    return _largest_aligned_divisor_at_most(
        size_n, tile_n, pltpu.get_tpu_info().num_lanes
    )


def pad_size_n_to_fewest_tiles(
    size_k: int,
    size_n: int,
    dtype: jnp.dtype = jnp.bfloat16,
    *,
    fuse_act: str | None = None,
    vmem_limit_bytes: int | None = None,
) -> int:
    """Width to zero-pad a weight's N to at load time for fewer N tiles.

    ``make_gmm_configs`` shrinks an N tile that does not divide ``size_n`` to
    the largest lane-aligned divisor of ``size_n``, and a width with few
    divisors drops far: 2944 = 23 * 128 (GPT-OSS's intermediate 2880 padded to
    the lane width) has only 128 and itself, so with 64 MiB of VMEM its fused
    gate/up GEMM runs 23 N tiles of 128 instead of the 3 of 1024 that
    ``calculate_tiling`` asks for.

    Of the lane-aligned widths from ``size_n``'s lane-aligned width to an
    eighth past it, returns the narrowest whose large-M (prefill) tiling runs
    the fewest N tiles: 3072 for 2944 above, three tiles of 1024. Padding costs
    weight bytes and FLOPs in proportion to the width, hence the bound, and a
    wider width is only taken when it runs fewer tiles. Smaller M only lowers
    tile_m, which frees VMEM for wider N tiles, and the large-M tile divides
    the returned width, so no M falls back below that tile.

    Covers the unquantized GEMM: ``dtype`` is both the lhs and the rhs dtype
    and the rhs has no scales. ``size_n`` is per projection when ``fuse_act``
    is set, like ``Dimensions.size_n``. Zero rhs columns (and zero bias) give
    zero outputs, which the fused activations keep at zero.
    """
    if vmem_limit_bytes is None:
        vmem_limit_bytes = default_vmem_limit_bytes()
    # Mirrors make_gmm_configs for an unquantized rhs.
    lhs_cfgs = InputConfigs(quant_dtype=None, quant_block_size=512, dtype=dtype)
    rhs_cfgs = InputConfigs(quant_dtype=None, quant_block_size=size_k, dtype=dtype)

    def num_n_tiles(width: int) -> int:
        dims = Dimensions(
            size_m=_LARGE_SIZE_M,
            size_k=size_k,
            size_n=width,
            size_group=1,
            size_lhs_group=1,
            size_lhs_sublane=lhs_sublane_tiling(dtype),
        )
        tile_n = calculate_tiling(
            dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act
        ).tile_n
        return width // _dividing_tile_n(width, tile_n)

    num_lanes = pltpu.get_tpu_info().num_lanes
    lane_aligned = align_to(size_n, num_lanes)
    widths = range(lane_aligned, lane_aligned + lane_aligned // 8 + 1, num_lanes)
    return min(widths, key=lambda width: (num_n_tiles(width), width))


def validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    fuse_act: str | None = None,
    packed_fp4: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
    lhs_prequant: bool = False,
    lhs_packed_rows: bool = False,
    lhs_row_tiles: bool = False,
    num_gathered_rows: int | None = None,
) -> Dimensions:
    """Validates the inputs for the GMM kernel."""

    # A gathered lhs has any row count; the GMM runs over the gathered rows.
    lhs_rows = lhs.shape[0]
    size_m = lhs_rows if num_gathered_rows is None else num_gathered_rows
    size_group, size_k_raw, size_n = rhs.shape
    if packed_fp4:
        # uint8-packed float4: 2 codes per byte, so real K = shape[1] * 2.
        size_k = size_k_raw * 2
    elif rhs_quant_dtype is not None and rhs.dtype in (jnp.uint32, jnp.int32):
        # Pre-packed 32-bit words [G, K//packing, N]: recover the unpacked K.
        size_k = size_k_raw * (32 // jax.dtypes.itemsize_bits(rhs_quant_dtype))
    else:
        size_k = size_k_raw
    size_lhs_group = group_sizes.shape[0]

    assert size_group <= size_lhs_group
    if lhs_row_tiles:
        assert lhs.dtype in (jnp.uint32, jnp.int32), lhs.dtype
        assert lhs.shape == (lhs_rows, size_k // 512, 128), (lhs.shape, size_k)
    elif lhs_packed_rows:
        assert lhs.dtype in (jnp.uint32, jnp.int32), lhs.dtype
        assert lhs.shape == (lhs_rows, size_k // 4 + PREQUANT_SCALE_LANES), (
            lhs.shape,
            size_k,
        )
    elif lhs_prequant:
        assert lhs.dtype in (jnp.uint32, jnp.int32), lhs.dtype
        assert lhs.shape == (lhs_rows, size_k // 4), (lhs.shape, size_k)
    else:
        assert lhs.shape == (lhs_rows, size_k)
    assert rhs.shape == (size_group, size_k_raw, size_n)
    if rhs_bias is not None:
        assert rhs_bias.shape == (size_group, 1, size_n)
    if rhs_scale is not None:
        num_quant_blocks = rhs_scale.shape[1]
        if rhs_scale.ndim == 3:
            assert rhs_scale.shape[:2] == (size_group, num_quant_blocks)
        else:
            assert rhs_scale.shape[:3] == (size_group, num_quant_blocks, 1)
        assert size_n % rhs_scale.shape[-1] == 0
        assert size_k % num_quant_blocks == 0

    assert group_offset.shape == (1,)

    # A pre-quantized lhs keeps the bf16 row tiling of the activations it came from.
    size_lhs_sublane = lhs_sublane_tiling(
        jnp.bfloat16 if lhs_prequant or lhs_packed_rows or lhs_row_tiles else lhs.dtype
    )
    size_lhs_sublane = min(size_lhs_sublane, size_m)
    if fuse_act is not None:
        assert size_n % 2 == 0, (
            f"size_n {size_n} should be divisible by 2 when fuse_act is not None"
            " since we need to split n dimension for gate and up projection"
        )
        assert (
            fuse_act in ("gelu", "silu", "silu_and_mul_clamp", "swigluoai")
            or fuse_act.startswith("silu_and_mul_clamp:")
            or fuse_act.startswith("situ:")
            or act_chunk(fuse_act) > 0
        ), (
            f"Unsupported fuse_act {fuse_act}. Supported values are 'gelu', 'silu',"
            " 'silu_and_mul_clamp', 'silu_and_mul_clamp:{limit}',"
            " 'swigluoai', and 'situ:{beta}:{linear_beta|none}'."
        )
        size_n //= 2

    return Dimensions(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=size_group,
        size_lhs_group=size_lhs_group,
        size_lhs_sublane=size_lhs_sublane,
    )


def get_cost_estimate(cfgs: GmmConfigs):
    """Returns the cost estimate for the GMM kernel."""
    dims = cfgs.dims
    lhs_dtype = cfgs.lhs_cfgs.quant_dtype or cfgs.lhs_cfgs.dtype
    rhs_dtype = cfgs.rhs_cfgs.dtype

    flops = 2 * dims.size_m * dims.size_k * dims.size_n

    lhs_bytes = dims.size_m * dims.size_k * lhs_dtype.itemsize

    rhs_bytes = (
        dims.size_group
        * dims.size_k
        * dims.size_n
        * jax.dtypes.itemsize_bits(rhs_dtype)
    ) // 8
    if cfgs.rhs_cfgs.has_scale:
        # Honor the scale's real dtype (fp8/bf16/fp32) so the cost model reflects
        # a narrower per-block scale stream instead of assuming fp32.
        scale_itemsize = jnp.dtype(cfgs.rhs_cfgs.scale_dtype or jnp.float32).itemsize
        rhs_bytes += (
            dims.size_group
            * cfgs.rhs_cfgs.num_quant_blocks
            * dims.size_n
            * scale_itemsize
        )
    if cfgs.rhs_cfgs.has_bias:
        rhs_bytes += dims.size_group * dims.size_n * jnp.dtype(jnp.float32).itemsize

    out_bytes = dims.size_m * dims.size_n * jnp.dtype(cfgs.out_dtype).itemsize

    total_bytes = lhs_bytes + rhs_bytes + out_bytes

    return pl.CostEstimate(
        flops=flops,
        bytes_accessed=total_bytes,
        transcendentals=0,
    )


def get_scope_name(cfgs: GmmConfigs) -> str:
    dims = cfgs.dims
    tiles = cfgs.tiles
    return (
        f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
        f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
        + (f"-rl_{tiles.row_level}" if tiles.row_level else "")
        + ("-pq" if cfgs.lhs_cfgs.lhs_is_quantized else "")
        + ("-lt" if cfgs.lhs_cfgs.row_tiles else "")
        + ("-ot" if cfgs.out_row_tiles else "")
    )


def make_gmm_configs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    tile_info: TileSizes | TileFn,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    fuse_act: str | None = None,
    packed_fp4: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,
    dequantize_rhs: bool = False,
    requantize_rhs: bool = False,
    lhs_scale_per_row: bool = False,
    lhs_prequant: bool = False,
    lhs_packed_rows: bool = False,
    lhs_row_tiles: bool = False,
    out_row_tiles: bool = False,
    out_row_tiles_staged: bool = False,
    num_gathered_rows: int | None = None,
    out_pack_u32: bool = False,
):
    """Fills the GMM config for the GMM kernel."""

    dims = validate_inputs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        fuse_act,
        packed_fp4=packed_fp4,
        rhs_quant_dtype=rhs_quant_dtype,
        lhs_prequant=lhs_prequant,
        lhs_packed_rows=lhs_packed_rows,
        lhs_row_tiles=lhs_row_tiles,
        num_gathered_rows=num_gathered_rows,
    )

    if rhs_scale is not None:
        has_scale = True
        # Logical rhs dtype: config decisions treat the rhs as unpacked in it.
        if packed_fp4:
            rhs_quant_dtype = jnp.float4_e2m1fn.dtype
        elif rhs_quant_dtype is None:
            rhs_quant_dtype = rhs.dtype
        num_blocks = rhs_scale.shape[1]
        scale_size_n = rhs_scale.shape[-1]
        block_size = dims.size_k // num_blocks
        if rhs_scale.shape[-1] != rhs.shape[2] and rhs_scale.shape[-1] % 128 == 0:
            scale_block_n = 128
        else:
            scale_block_n = rhs.shape[2] // rhs_scale.shape[-1]
        if fuse_act is not None:
            assert dims.size_n % scale_block_n == 0, (
                f"fused activation requires the gate/up boundary "
                f"({dims.size_n}) to align with the RHS scale block size "
                f"({scale_block_n})"
            )
        # When rhs is quantized, pack elements into uint32 along the K axis.
        # In kernel_main we bitcast [G, K, N] -> [G, K//packing, N] uint32,
        # and in inner_kernel we unpack back to the original dtype via
        # pltpu.bitcast. Elements per uint32 follows from the logical dtype.
        rhs_packing = 32 // jax.dtypes.itemsize_bits(rhs_quant_dtype)
    else:
        has_scale = False
        rhs_quant_dtype = None
        num_blocks = 1
        scale_size_n = 0
        block_size = dims.size_k
        scale_block_n = 1
        rhs_packing = 1

    lhs_quant_block_size = 512
    if packed_fp4 and block_size not in _PACKED_FP4_BLOCK_SIZES:
        raise NotImplementedError(
            "Packed FP4 GMM requires quantization block size in "
            f"{_PACKED_FP4_BLOCK_SIZES}, got {block_size}."
        )

    # FP4 scale blocks up to 128 run W4A16 via VMEM dequantization; 256/512 run W4A8.
    fp4_w4a16 = packed_fp4 and block_size <= 128
    if fp4_w4a16 and scale_block_n == 1:
        # Narrow FP4 blocks would split the matmul into short-K products;
        # dequantize in VMEM and run one tile_k matmul instead.
        dequantize_rhs = True

    rhs_cfgs = InputConfigs(
        quant_dtype=rhs_quant_dtype,
        quant_block_size=block_size,
        dtype=rhs_quant_dtype if rhs_quant_dtype is not None else rhs.dtype,
        has_bias=rhs_bias is not None,
        has_scale=has_scale,
        packing=rhs_packing,
        num_quant_blocks=num_blocks,
        scale_size_n=scale_size_n,
        scale_block_n=scale_block_n,
        scale_dtype=rhs_scale.dtype if has_scale else None,
        dequantize_in_vmem=dequantize_rhs,
        requantize_in_vmem=requantize_rhs,
        scale_3d=has_scale and rhs_scale.ndim == 3,
    )
    if requantize_rhs and has_scale and rhs_scale.ndim == 3:
        raise ValueError("requantize_in_vmem reads [G, blocks, 1, N] scales; got 3-D")

    if requantize_rhs:
        if dequantize_rhs or packed_fp4:
            raise ValueError(
                "INT4-to-FP8 cannot be combined with BF16 dequantization or FP4"
            )
        if (
            rhs_quant_dtype != jnp.int4.dtype
            or rhs.dtype not in (jnp.int32, jnp.uint32)
            or not has_scale
            or block_size != 32
            or scale_block_n != 1
            or rhs_scale.dtype != jnp.float32
            or lhs.dtype != jnp.bfloat16
            or not maybe_quantize_lhs
        ):
            raise ValueError(
                "INT4-to-FP8 requires packed INT4, FP32 normalized group-32 scales, "
                "BF16 activations and activation quantization"
            )

    if dequantize_rhs:
        if (
            rhs_quant_dtype not in (jnp.int4.dtype, jnp.float4_e2m1fn.dtype)
            or not has_scale
            or scale_block_n != 1
        ):
            raise ValueError(
                "VMEM dequantization requires per-channel group-scaled INT4 or FP4 "
                "weights"
            )
        maybe_quantize_lhs = False

    lhs_q_dtype = None
    if maybe_quantize_lhs and rhs_quant_dtype is not None and not fp4_w4a16:
        # Choose lhs quantization dtype based on TPU hardware support.
        is_rhs_float = jnp.issubdtype(rhs_quant_dtype, jnp.floating)
        tpu_info = pltpu.get_tpu_info()
        # Check if there is hardware compute support for rhs dtype group.
        if is_rhs_float:
            if tpu_info.fp8_ops_per_second > 0:
                lhs_q_dtype = jnp.float8_e4m3fn.dtype
        else:
            if tpu_info.int8_ops_per_second > 0:
                lhs_q_dtype = jnp.int8.dtype

    if requantize_rhs:
        if pltpu.get_tpu_info().fp8_ops_per_second <= 0:
            raise NotImplementedError("INT4-to-FP8 requires TPU FP8 compute support")
        lhs_q_dtype = jnp.float8_e4m3fn.dtype

    if packed_fp4 and not fp4_w4a16 and lhs_q_dtype != jnp.float8_e4m3fn.dtype:
        raise NotImplementedError(
            "Packed FP4 GMM requires TPU FP8 activation quantization support."
        )

    row_scale = lhs_scale_per_row and lhs_q_dtype is not None and not requantize_rhs
    if row_scale and rhs_scale is None:
        raise ValueError("lhs_scale_per_row needs a block-scaled rhs (rhs_scale)")
    if (
        lhs_q_dtype is not None
        and num_blocks > 1
        and not requantize_rhs
        and not row_scale
    ):
        lhs_quant_block_size = min(lhs_quant_block_size, block_size)

    if lhs_prequant and (
        lhs_q_dtype != jnp.float8_e4m3fn.dtype
        or row_scale
        or requantize_rhs
        or dequantize_rhs
        or packed_fp4
        or lhs_quant_block_size != PREQUANT_BLOCK
        or dims.size_k % PREQUANT_BLOCK
        or dims.size_k // PREQUANT_BLOCK > PREQUANT_SCALE_LANES
    ):
        raise ValueError(
            "A pre-quantized lhs needs an fp8 rhs whose quant blocks are multiples "
            f"of {PREQUANT_BLOCK} and a plain per-block activation quantization"
        )

    if (lhs_packed_rows or lhs_row_tiles) and (
        lhs_prequant
        or (lhs_packed_rows and lhs_row_tiles)
        or lhs_q_dtype != jnp.float8_e4m3fn.dtype
        or not row_scale
    ):
        raise ValueError(
            "Packed lhs rows need fp8 activation quantization with lhs_scale_per_row"
        )

    lhs_cfgs = InputConfigs(
        quant_dtype=lhs_q_dtype,
        # Input quantization involves reading all elements in a block to compute
        # scale value. Since this operation is very memory intensive, we use a
        # block size that is small enough to minimize memory overhead but large
        # enough to minimize compute overhead of quantization.
        quant_block_size=dims.size_k if row_scale else lhs_quant_block_size,
        dtype=jnp.bfloat16.dtype
        if lhs_prequant or lhs_packed_rows or lhs_row_tiles
        else lhs.dtype,
        row_scale=row_scale,
        lhs_is_quantized=lhs_prequant or lhs_packed_rows or lhs_row_tiles,
        packed_rows=lhs_packed_rows,
        row_tiles=lhs_row_tiles,
    )
    # For block quantization (num_blocks > 1), rhs block size must be a
    # multiple of lhs block size. Per-channel quantization (num_blocks == 1)
    # is always safe because a single scale covers the full contracting dim.
    if (
        lhs_q_dtype is not None
        and num_blocks > 1
        and not requantize_rhs
        and not row_scale
    ):
        assert rhs_cfgs.quant_block_size % lhs_cfgs.quant_block_size == 0, (
            "Unsupported quantization configuration: rhs_quant_block_size must "
            "be a multiple of lhs_quant_block_size for block quantization. Got "
            f"lhs={lhs_cfgs.quant_block_size}, rhs={rhs_cfgs.quant_block_size}. "
            "If rhs uses smaller blocks than lhs, the current kernel applies "
            "an incorrect rhs scale across multiple rhs quant blocks."
        )

    if out_dtype is None:
        out_dtype = lhs.dtype

    if acc_dtype is None:
        if lhs_cfgs.quant_dtype is None:
            acc_dtype = jnp.float32.dtype
        else:
            # Input quantization requires elementwise ops which can put pressure on
            # VPUs. Using faster bf16 hardware during accumulation can help offset the
            # pressure.
            acc_dtype = jnp.bfloat16.dtype

    if isinstance(tile_info, TileSizes):
        tiles = tile_info
    else:
        tiles = tile_info(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
    # The kernel uses fixed-size BlockSpecs and disables bounds checks. A
    # partial final N tile would read/write past the RHS/output buffers, so
    # constrain N tiling to cleanly divide the logical output width.
    tile_n = _dividing_tile_n(dims.size_n, tiles.tile_n)
    if tile_n != tiles.tile_n:
        tiles = dataclasses.replace(tiles, tile_n=tile_n)
    # A non-128-multiple N (e.g. GPT-OSS hidden = 2880) needs no caller padding:
    # the output is over-allocated to a 128-aligned width and sliced back (see
    # ``aligned_n`` below), and the partial final N tile's out-of-bounds RHS read
    # is discarded because bounds checks are disabled — matching the tpu-inference
    # kernel.
    if rhs_cfgs.has_scale and rhs_cfgs.scale_block_n != 1:
        compact_tile_n = _largest_compact_scale_tile_n_at_most(
            dims.size_n,
            tiles.tile_n,
            rhs_cfgs.scale_block_n,
            pltpu.get_tpu_info().num_lanes,
        )
        if compact_tile_n != tiles.tile_n:
            tiles = dataclasses.replace(tiles, tile_n=compact_tile_n)

    if (dequantize_rhs or requantize_rhs) and tiles.tile_k % block_size != 0:
        raise ValueError(
            "VMEM dequantization requires tile_k to be a multiple of the INT4 group size"
        )

    if requantize_rhs and tiles.tile_k % min(lhs_quant_block_size, dims.size_k):
        raise ValueError(
            "INT4-to-FP8 tile_k must preserve activation quantization groups"
        )

    if (
        lhs_prequant or lhs_packed_rows or lhs_row_tiles
    ) and tiles.tile_k != dims.size_k:
        # The kernel indexes the scale lanes with the in-tile block id.
        raise ValueError(
            f"A pre-quantized lhs needs tile_k == size_k ({dims.size_k}), got "
            f"{tiles.tile_k}"
        )

    chunk = act_chunk(fuse_act)
    if chunk and (tiles.tile_n % chunk or rhs_cfgs.scale_block_n != 1):
        raise ValueError(
            f"fuse_act={fuse_act!r} needs tile_n {tiles.tile_n} a multiple of the chunk and"
            " per-column rhs scales"
        )

    if out_row_tiles and (
        out_dtype != jnp.bfloat16.dtype
        or zero_initialize
        or fuse_act is not None
        or lhs_q_dtype is None
        or rhs_cfgs.has_bias
        or tiles.tile_k != dims.size_k
        or tiles.tile_n != dims.size_n
        or dims.size_n % 256
        or dims.size_lhs_sublane != 16
    ):
        raise ValueError(
            "out_row_tiles needs bf16 out, a quantized lhs, no zero init / fuse_act / bias,"
            " tile_k == size_k, tile_n == size_n (a multiple of 256) and 16-row sublanes:"
            f" {out_dtype} {tiles} {dims}"
        )

    if out_row_tiles_staged and (not out_row_tiles or acc_dtype != out_dtype):
        raise ValueError(
            "out_row_tiles_staged needs out_row_tiles and a bf16 accumulator (acc_ref holds the"
            f" bf16 tile): {acc_dtype}"
        )

    return GmmConfigs(
        dims=dims,
        tiles=tiles,
        lhs_cfgs=lhs_cfgs,
        rhs_cfgs=rhs_cfgs,
        out_dtype=out_dtype,
        acc_dtype=acc_dtype,
        zero_init=zero_initialize,
        fuse_act=fuse_act,
        out_row_tiles=out_row_tiles,
        out_row_tiles_staged=out_row_tiles_staged,
        out_pack_u32=out_pack_u32,
    )


def get_metadata(cfgs: GmmConfigs):
    cfgs_dict = dataclasses.asdict(cfgs)
    ret = {}
    for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
        key = jax.tree_util.keystr(path, simple=True, separator=".")
        # Coerce dtypes to their string name so the metadata is JSON
        # serializable: cfg dtypes may be ``jnp.dtype`` instances *or*
        # ``_ScalarMeta`` type objects (e.g. ``jnp.bfloat16``); the latter
        # slip past an ``isinstance(val, jnp.dtype)`` check.
        if isinstance(val, jnp.dtype):
            val = val.name
        elif isinstance(val, type):
            try:
                val = jnp.dtype(val).name
            except TypeError:
                pass
        ret[key] = val
    # kernels without the row-tile layouts keep their metadata
    for key in ("lhs_cfgs.row_tiles", "out_row_tiles", "out_row_tiles_staged"):
        if not ret[key]:
            del ret[key]
    return ret


def _check_fused_args(
    *,
    lhs,
    lhs_scale,
    rhs,
    lhs_gather_rows,
    combine_rows,
    combine_weights,
    combine_num_rows,
    fuse_act,
):
    size_m = lhs.shape[0]
    if lhs_gather_rows is not None:
        if lhs_scale is None:
            # Row DMAs need 32-bit rows; packed bf16 rows share words.
            raise ValueError("lhs_gather_rows needs a pre-quantized lhs (lhs_scale)")
        if lhs_gather_rows.ndim != 1:
            raise ValueError(f"lhs_gather_rows must be 1-D: {lhs_gather_rows.shape}")
        size_m = lhs_gather_rows.shape[0]
    if combine_rows is None:
        return
    if combine_weights is None or combine_num_rows is None:
        raise ValueError("combine_rows needs combine_weights and combine_num_rows")
    if combine_rows.shape != (size_m,) or combine_weights.shape != (size_m,):
        raise ValueError(
            f"combine rows / weights must be [{size_m}]: "
            f"{combine_rows.shape} / {combine_weights.shape}"
        )
    if fuse_act is not None:
        raise ValueError("combine_rows does not take a fused activation")
    if rhs.shape[2] % pltpu.get_tpu_info().num_lanes:
        raise ValueError(f"combine_rows needs a lane-aligned N: {rhs.shape[2]}")


def _combine_vmem_bytes(*, size_m, size_n, combine_num_rows, out_dtype) -> int:
    """VMEM of the combine: f32 accumulator, resident output, f32 stage of a tile."""
    out_bytes = jnp.dtype(out_dtype).itemsize
    # 256 rows is calculate_tiling's largest tile_m.
    return combine_num_rows * size_n * (4 + out_bytes) + min(256, size_m) * size_n * 4


def _fused_scratch_shapes(cfgs: GmmConfigs, *, lhs_dtype, combine_num_rows):
    """Scratch of the row gather (``lhs_dtype`` set) and the combine; [] for neither."""
    tiles, dims = cfgs.tiles, cfgs.dims
    shapes = []
    if lhs_dtype is not None:
        shapes += [
            pltpu.VMEM((2, tiles.tile_m, dims.size_k // 4), lhs_dtype),
            pltpu.VMEM((2, tiles.tile_m, PREQUANT_SCALE_LANES), jnp.float32),
            pltpu.SemaphoreType.DMA((2, 2)),
        ]
    if combine_num_rows is not None:
        num_n = dims.size_n // tiles.tile_n
        shapes += [
            pltpu.VMEM((num_n, combine_num_rows, tiles.tile_n), jnp.float32),
            pltpu.VMEM((tiles.tile_m, tiles.tile_n), jnp.float32),
        ]
    return shapes


def _fused_kernel_entry(
    lhs_group_sizes_ref, group_offset_ref, *refs, cfgs, gather: bool, combine: bool
):
    """``kernel_main`` with the gather / combine scalar prefetch and scratch refs."""
    refs = list(refs)
    gather_rows = refs.pop(0) if gather else None
    combine_rows = refs.pop(0) if combine else None
    combine_weights = refs.pop(0) if combine else None
    (lhs_ref, rhs_ref, out_ref, partial_out_ref, acc_ref, metadata_ref) = refs[:6]
    zero_ref, semaphore_ref, *extra = refs[6:]
    gather_refs = combine_refs = None
    if gather:
        data_buf, scale_buf, sems, *extra = extra
        gather_refs = GatherRefs(
            rows=gather_rows,
            lhs=lhs_ref,
            data_buf=data_buf,
            scale_buf=scale_buf,
            sems=sems,
        )
    if combine:
        combine_acc, stage = extra
        combine_refs = CombineRefs(
            rows=combine_rows, weights=combine_weights, acc=combine_acc, stage=stage
        )
    kernel_main(
        lhs_group_sizes_ref,
        group_offset_ref,
        lhs_ref,
        rhs_ref,
        out_ref,
        partial_out_ref,
        acc_ref,
        metadata_ref,
        zero_ref,
        semaphore_ref,
        cfgs=cfgs,
        gather=gather_refs,
        combine=combine_refs,
    )


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "zero_initialize",
        "fuse_act",
        "packed_fp4",
        "rhs_quant_dtype",
        "dequantize_rhs",
        "lhs_scale_per_row",
        "lhs_packed_rows",
        "out_row_tiles",
        "out_row_tiles_staged",
        "combine_num_rows",
        "out_pack_u32",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n]
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    group_offset: jax.Array | None = None,  # int32[1]
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    packed_fp4: bool = False,
    rhs_quant_dtype: jnp.dtype | None = None,  # set when rhs is pre-packed
    dequantize_rhs: bool = False,
    rhs_channel_scale: jax.Array | None = None,
    lhs_scale_per_row: bool = False,
    lhs_scale: jax.Array | None = None,
    lhs_packed_rows: bool = False,
    lhs_row_scales: jax.Array | None = None,
    out_row_tiles: bool = False,
    out_prev: jax.Array | None = None,
    out_row_tiles_staged: bool = False,
    lhs_gather_rows: jax.Array | None = None,
    combine_rows: jax.Array | None = None,
    combine_weights: jax.Array | None = None,
    combine_num_rows: int | None = None,
    out_pack_u32: bool = False,
) -> jax.Array:
    """GMM kernel implemented with emit_pipeline.

    Dynamically calculate offset lhs/out tiles to reduce redundant computations.
    Additionally, it adjusts dma size based on number of valid rows and utilize
    triple buffering on weights to better utilize memory.

    Args:
        lhs: lhs with shape [size_m, size_k].
        rhs: rhs with shape [size_group, size_k, size_n].
        group_sizes: The group sizes of lhs rows of shape [size_lhs_group,].
        rhs_scale: The rhs scale of shape [size_group, num_blocks, 1, out_size], or 3-D
            [size_group, num_blocks, out_size] (no relayout copy of the unit dim).
        rhs_bias: The rhs bias of shape [size_group, 1, out_size].
        rhs_channel_scale: Opt-in INT4-to-FP8 compute. Per-channel multipliers
            [size_group, 1, out_size]; rhs_scale must contain FP32 group-32 scales
            divided by these multipliers. Additive rhs_bias is unsupported in
            this mode. Weights stay packed INT4 in HBM.
        lhs_scale: Optional f32 [size_m, 128]. When given, ``lhs`` is the u32
            [size_m, size_k // 4] fp8 container of ``prequantize_lhs_fp8`` and these are
            its per-512-block scales: the kernel skips the activation quantization and
            computes exactly what it would have computed from the bf16 rows.
        lhs_packed_rows: lhs is u32 [size_m, size_k // 4 + 128] e4m3 rows with an f32 row scale
            (byte b of word c = element b * size_k // 4 + c, word size_k // 4 = the scale; the
            a2a.pack_rows format): the codes feed the MXU as is, the scale multiplies once per
            tile (no requantization). Needs lhs_scale_per_row and tile_k == size_k.
        lhs_row_scales: f32 [size_m / 128, 128] lane-dense row scales. When given, lhs is u32
            row tiles [size_m, size_k / 512, 128] in the lhs_packed_rows byte order without the
            scale word (the a2a receive buffer); same requirements as lhs_packed_rows.
        out_row_tiles: return u32 row tiles [size_m, size_n / 256, 128], word g * 128 + l = bf16
            bits of out[256 g + l] | out[256 g + 128 + l] << 16 (a2a.pack_y), instead of bf16
            [size_m, size_n].
        out_prev: with out_row_tiles, an earlier output written into in place: rows outside
            this call's groups keep its values.
        out_row_tiles_staged: with out_row_tiles, pack from the bf16 tile staged in VMEM in a
            loop (whole-tile stores) instead of strided stores in the matmul (VMEM: an fp8 rhs
            with tile_m 256 left too little).
        lhs_scale_per_row: Optional. Quantize lhs with one scale per row over each K tile
            instead of per 512 columns: each rhs block's partial then takes only its rhs scale
            and the row scale multiplies once per tile (fewer VALU ops on block-scaled rhs).
        group_offset: Optional. The group offset of shape [1,].
        tile_info: The tile sizes or tile function to use.
        vmem_limit_bytes: Optional vmem limit in bytes.
        precision: Unused. Exists for compatibility reasons.
        preferred_element_type: Optional jnp.dtype for the output matrix.
        acc_dtype: Optional jnp.dtype for the accumulator.
        maybe_quantize_lhs: Quantize lhs if set to True and rhs is quantized.
        dequantize_rhs: Dequantize INT4 groups in VMEM before BF16 matmul;
            keeps activations unquantized and avoids short-K group products.
            Always on for packed FP4 with 32-wide (MXFP4) blocks.
        zero_initialize: Whether to initialize unvisited output elements to zero.
        fuse_act: Activation function to fuse with GMM, None if no fusion.
        lhs_gather_rows: Optional i32 [size_m]. GMM row r reads lhs row
            lhs_gather_rows[r], fetched by DMA per row of each computed tile, so ``lhs``
            (with ``lhs_scale``, required) keeps any row count and only computed rows move.
        combine_rows: Optional i32 [size_m], with ``combine_weights`` (f32 [size_m]) and
            ``combine_num_rows``. Returns [combine_num_rows, size_n]: output row t is the
            f32 sum over computed GMM rows r with combine_rows[r] == t of
            combine_weights[r] * (row r as the plain kernel writes it), cast once.
            Rows with no computed GMM row are zero. Requires fuse_act None.

    Returns:
        Output of shape [size_m, size_n].
    """

    del precision

    requantize_rhs = rhs_channel_scale is not None
    if requantize_rhs:
        if rhs_bias is not None:
            raise ValueError("rhs_bias and rhs_channel_scale are mutually exclusive")
        # Channel scale rides the bias buffer; requantize_in_vmem says which it is.
        rhs_bias = rhs_channel_scale

    if group_offset is None:
        group_offset = jnp.array([0], dtype=jnp.int32)
    else:
        if jnp.isscalar(group_offset):
            group_offset = group_offset[None]

    if vmem_limit_bytes is None:
        vmem_limit_bytes = default_vmem_limit_bytes()

    gather = lhs_gather_rows is not None
    combine = combine_rows is not None
    tiling_vmem_bytes = vmem_limit_bytes
    if gather or combine:
        _check_fused_args(
            lhs=lhs,
            lhs_scale=lhs_scale,
            rhs=rhs,
            lhs_gather_rows=lhs_gather_rows,
            combine_rows=combine_rows,
            combine_weights=combine_weights,
            combine_num_rows=combine_num_rows,
            fuse_act=fuse_act,
        )
    if combine:
        # No [size_m, size_n] output to zero.
        zero_initialize = False
        # Tiles leave room for the combine accumulator, output and stage.
        tiling_vmem_bytes -= _combine_vmem_bytes(
            size_m=lhs.shape[0],
            size_n=rhs.shape[2],
            combine_num_rows=combine_num_rows,
            out_dtype=preferred_element_type or lhs.dtype,
        )

    cfgs = make_gmm_configs(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        tile_info=tile_info,
        vmem_limit_bytes=tiling_vmem_bytes,
        out_dtype=preferred_element_type,
        acc_dtype=acc_dtype,
        maybe_quantize_lhs=maybe_quantize_lhs,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        packed_fp4=packed_fp4,
        rhs_quant_dtype=rhs_quant_dtype,
        dequantize_rhs=dequantize_rhs,
        requantize_rhs=requantize_rhs,
        lhs_scale_per_row=lhs_scale_per_row,
        lhs_prequant=lhs_scale is not None,
        lhs_packed_rows=lhs_packed_rows,
        lhs_row_tiles=lhs_row_scales is not None,
        out_row_tiles=out_row_tiles,
        out_row_tiles_staged=out_row_tiles_staged,
        num_gathered_rows=lhs_gather_rows.shape[0] if gather else None,
        out_pack_u32=out_pack_u32,
    )
    dims = cfgs.dims
    tiles = cfgs.tiles

    # Prepare block specs.
    rhs_scale_spec = rhs_bias_spec = None
    if rhs_scale is not None:
        # Keep a narrow (fp8/bf16) per-block scale narrow through HBM/VMEM so its
        # stream isn't inflated to fp32; the inner kernel upcasts to the
        # accumulator dtype at multiply time (see ``block_acc *= ...astype``).
        # fp32 scales are unchanged; any non-float scale normalizes to fp32.
        if not jnp.issubdtype(rhs_scale.dtype, jnp.floating):
            rhs_scale = rhs_scale.astype(jnp.float32)
        rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if rhs_bias is not None:
        rhs_bias = rhs_bias.astype(jnp.float32)
        rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    # Initialize scratch shapes.
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
    acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
    scratch_shapes = [
        # partial_out_ref
        pltpu.VMEM((dims.size_lhs_sublane, tiles.tile_n), cfgs.out_dtype),
        # acc_ref
        pltpu.VMEM((tiles.tile_m, acc_cols), cfgs.acc_dtype),
        # metadata_ref
        MetadataRef(
            gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
            gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        ),
    ]

    num_lanes = pltpu.get_tpu_info().num_lanes
    if cfgs.zero_init:
        # TODO(kyuyeunk): Create better heuristics for determining this value.
        target_zero_ref_bytes = 2 * 1024 * 1024

        # Zero initialization is done by tiling size_m dim where each tile invokes
        # zero initializing DMA for up-to tile_zero_m rows. This means larger
        # tile_zero_m will result in fewer number of tiles and lead to smaller
        # overhead. However, in order to invoke DMA call up-to tile_zero_m rows, we
        # need to store equivalent sized memory in VMEM buffer for the duration of
        # DMA. Storing [tile_zero_m, size_n] in buffer will trigger OOM if
        # tile_zero_m is too large. Instead, if we set column size as num_lanes
        # (which is smallest allowed column size for DMA) and reuse the buffer by
        # size_n//num_lanes times in a single tile, we can significantly increase
        # tile_zero_m without triggering OOM.
        z_dtype = jnp.uint32 if cfgs.out_pack_u32 else cfgs.out_dtype
        out_bytes = jnp.dtype(z_dtype).itemsize
        tile_zero_m = target_zero_ref_bytes // num_lanes // out_bytes
        tile_zero_m = min(tile_zero_m, dims.size_m)

        scratch_shapes += [
            pltpu.VMEM((tile_zero_m, num_lanes), z_dtype),
            pltpu.SemaphoreType.DMA((1,)),
        ]
    else:
        scratch_shapes += [None, None]
    scratch_shapes += _fused_scratch_shapes(
        cfgs,
        lhs_dtype=lhs.dtype if gather else None,
        combine_num_rows=combine_num_rows if combine else None,
    )

    aligned_n = align_to(dims.size_n, num_lanes)
    if out_row_tiles:
        out_init = jax.ShapeDtypeStruct(
            (dims.size_m, dims.size_n // (2 * num_lanes), num_lanes), jnp.uint32
        )
    elif out_prev is not None:
        raise ValueError("out_prev needs out_row_tiles")
    elif cfgs.out_pack_u32:
        assert (
            cfgs.out_dtype == jnp.bfloat16
            and cfgs.tiles.tile_n == dims.size_n
            and (dims.size_n // 2) % num_lanes == 0
        )
        out_init = jax.ShapeDtypeStruct((dims.size_m, dims.size_n // 2), jnp.uint32)
    else:
        out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n), cfgs.out_dtype)
    rhs_weights = WeightsRef(
        weight=rhs,
        scale=rhs_scale,
        bias=rhs_bias,
    )

    lhs_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    if lhs_row_scales is not None:
        assert lhs_row_scales.shape == (pl.cdiv(dims.size_m, num_lanes), num_lanes), (
            lhs_row_scales.shape
        )
        lhs = PrequantLhsRef(data=lhs, scale=lhs_row_scales.astype(jnp.float32))
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)
    elif lhs_packed_rows:
        lhs = PrequantLhsRef(data=lhs, scale=lhs)
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)
    elif lhs_scale is not None:
        assert lhs_scale.shape == (lhs.shape[0], PREQUANT_SCALE_LANES), lhs_scale.shape
        lhs = PrequantLhsRef(data=lhs, scale=lhs_scale.astype(jnp.float32))
        lhs_spec = PrequantLhsRef(data=lhs_spec, scale=lhs_spec)

    in_specs = [
        lhs_spec,
        WeightsRef(
            weight=pl.BlockSpec(memory_space=pltpu.HBM),
            scale=rhs_scale_spec,
            bias=rhs_bias_spec,
        ),
    ]
    scalar_prefetch = [group_sizes, group_offset]
    out_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    name = get_scope_name(cfgs)
    metadata = get_metadata(cfgs)
    kernel = functools.partial(kernel_main, cfgs=cfgs)
    if gather or combine:
        kernel = functools.partial(
            _fused_kernel_entry, cfgs=cfgs, gather=gather, combine=combine
        )
        if gather:
            scalar_prefetch.append(lhs_gather_rows.astype(jnp.int32))
            name += "-gather"
            metadata["lhs_gather"] = True
        if combine:
            scalar_prefetch += [
                combine_rows.astype(jnp.int32),
                combine_weights.astype(jnp.float32),
            ]
            # Whole output resident in VMEM; written back once after the kernel.
            out_init = jax.ShapeDtypeStruct(
                (combine_num_rows, dims.size_n), cfgs.out_dtype
            )
            out_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
            name += "-combine"
            metadata["combine_num_rows"] = combine_num_rows
    operands = (*scalar_prefetch, lhs, rhs_weights)
    aliases = {}
    if out_prev is not None:
        assert out_prev.shape == out_init.shape and out_prev.dtype == out_init.dtype
        aliases = {len(jax.tree.leaves(operands)): 0}
        operands += (out_prev,)
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

        def kernel(gs, go, lhs_ref, rhs_ref, _prev, *refs):
            kernel_main(gs, go, lhs_ref, rhs_ref, *refs, cfgs=cfgs)

    out = pl.pallas_call(
        kernel,
        out_shape=out_init,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_prefetch),
            in_specs=in_specs,
            out_specs=out_spec,
            scratch_shapes=scratch_shapes,
        ),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
        cost_estimate=get_cost_estimate(cfgs),
        metadata=metadata,
    )(*operands)
    if out_row_tiles:
        return out
    return out[:, : (dims.size_n // 2 if cfgs.out_pack_u32 else dims.size_n)]


def prequant_supported(
    size_m: int,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    num_lhs_groups: int,
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,
    fuse_act: str | None = None,
    out_dtype: jnp.dtype | None = jnp.bfloat16,
    vmem_limit_bytes: int | None = None,
) -> bool:
    """Whether ``gmm_v2(lhs_scale=...)`` runs this GMM (trace-time, no device work).

    Builds the configs a pre-quantized lhs of ``size_m`` rows would get: fp8 rhs with
    quant blocks of a multiple of 512, fp8 activation support, and a tiling whose
    tile_k covers K (the kernel reads every block scale of a row from one tile).
    """
    if rhs_scale is None or rhs.dtype != jnp.float8_e4m3fn:
        return False
    size_k = rhs.shape[1]
    if size_k % PREQUANT_BLOCK:
        return False
    if vmem_limit_bytes is None:
        vmem_limit_bytes = default_vmem_limit_bytes()
    try:
        make_gmm_configs(
            jax.ShapeDtypeStruct((size_m, size_k // 4), jnp.uint32),
            rhs,
            rhs_scale,
            None,
            jax.ShapeDtypeStruct((num_lhs_groups,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            tile_info=tile_info,
            vmem_limit_bytes=vmem_limit_bytes,
            out_dtype=out_dtype,
            acc_dtype=None,
            maybe_quantize_lhs=True,
            zero_initialize=False,
            fuse_act=fuse_act,
            lhs_prequant=True,
        )
    except (ValueError, AssertionError, NotImplementedError):
        return False
    return True


def _prequantize_kernel(x_ref, q_ref, s_ref, *, q_dtype, zero_non_finite=False):
    x = x_ref[...]
    if zero_non_finite:
        # NaN and +-inf fail the compare.
        x = jnp.where(jnp.abs(x) <= jnp.finfo(x.dtype).max, x, 0)
    rows, size_k = x.shape
    dtype_max = float(jnp.finfo(q_dtype).max)
    lane = lax.broadcasted_iota(jnp.int32, (rows, PREQUANT_SCALE_LANES), 1)
    scales = jnp.zeros((rows, PREQUANT_SCALE_LANES), jnp.float32)
    for b in range(size_k // PREQUANT_BLOCK):
        block_q, block_scale = _quantize_lhs_block(
            x[:, b * PREQUANT_BLOCK : (b + 1) * PREQUANT_BLOCK], q_dtype, dtype_max
        )
        w0 = b * (PREQUANT_BLOCK // 4)
        q_ref[:, w0 : w0 + PREQUANT_BLOCK // 4] = _pack_fp8_block(block_q)
        scales = jnp.where(lane == b, block_scale.astype(jnp.float32), scales)
    s_ref[...] = scales


# Number of token rows processed per VMEM tile in prequantize_lhs_fp8.
_PREQUANT_ROW_TILE = 256


@functools.partial(jax.jit, static_argnames=("tile_m", "zero_non_finite"))
def prequantize_lhs_fp8(
    x: jax.Array, tile_m: int = _PREQUANT_ROW_TILE, zero_non_finite: bool = False
):
    """Quantize bf16 activations [M, K] once per row for ``gmm_v2(lhs_scale=...)``.

    Same per-row, per-512-column fp8 e4m3 quantization as the GMM's in-kernel one
    (``_quantize_lhs_block``), so quantizing before a row gather gives bit-identical GMM
    results while the gather moves half the bytes and the GMM skips the quantization.
    ``zero_non_finite`` quantizes NaN and +-inf elements as zeros.

    Returns (u32 [M, K // 4] fp8 container, f32 [M, 128] scales in lanes 0..K/512-1).
    """
    m, size_k = x.shape
    assert x.dtype == jnp.bfloat16, x.dtype
    assert size_k % PREQUANT_BLOCK == 0, size_k
    assert size_k // PREQUANT_BLOCK <= PREQUANT_SCALE_LANES, size_k
    tile_m = min(tile_m, m)
    kernel = functools.partial(_prequantize_kernel, q_dtype=jnp.float8_e4m3fn)
    if zero_non_finite:
        kernel = functools.partial(kernel, zero_non_finite=True)
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, size_k // 4), jnp.uint32),
            jax.ShapeDtypeStruct((m, PREQUANT_SCALE_LANES), jnp.float32),
        ),
        grid=(pl.cdiv(m, tile_m),),
        in_specs=[pl.BlockSpec((tile_m, size_k), lambda i: (i, 0))],
        out_specs=(
            pl.BlockSpec((tile_m, size_k // 4), lambda i: (i, 0)),
            pl.BlockSpec((tile_m, PREQUANT_SCALE_LANES), lambda i: (i, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="prequantize_lhs_fp8",
    )(x)
