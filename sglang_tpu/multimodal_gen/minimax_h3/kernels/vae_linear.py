# SPDX-License-Identifier: Apache-2.0
"""fp16-faithful matmul pieces of the MiniMax-H3 video VAE's Pallas kernels.

The H3 ViT decoder runs its block linears under fp16 autocast. XLA runs that
fp16 dot as three bf16 MXU passes (hi*hi + hi*lo + lo*hi of the operands' exact
bf16 parts) with float32 accumulation. Mosaic has no fp16 vector type on
tpu7x, so the kernels (vae_fused.py, vae_attention.py) take
fp16 values as their bits (int16) and share:

- the codec: fp16 bits to float32 exactly (subnormals through an integer to
  float conversion, which float32 flush-to-zero never sees), and float32 to its
  fp16 rounding (to nearest even, with subnormals, overflow to inf and NaN);
- :func:`split_bf16`: a value of at most 16 significant bits as bf16 hi
  (rounded to nearest) plus lo (the exact rest);
- :func:`three_products`: hi*hi + hi*lo + lo*hi of a row block and a weight
  block over K chunks, bf16 MXU passes with float32 sums. The dropped lo*lo
  (at most 2^-18 |x w| a product) would cost a fourth MXU pass;
- :func:`weight_parts`: a weight block's bf16 parts, split from fp16 bits on
  the VPU beside the MXU's work, or read from an exact split held outside;
- the K chunks, the row pieces of a grid step and the row blocks that fit VMEM.
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu's
# _infer_static_argnums identifies tensor arguments by `annotation is
# jax.Array`, which needs evaluated annotations on registered functions.

import jax.numpy as jnp
from jax import lax

# An MXU pass is 256 wide: a grid step's output columns go through the MXU and
# the epilogue in chunks of it.
GRANULE = 256
# Contraction chunks of the splits (bounds the float32 temporaries); the first
# is a single pass deep, so the MXU starts after a short split.
K_CHUNK = 512
FIRST_K_CHUNK = 256
# Rows a grid step takes at most: 2 blocks a 1,797-row unit.
MAX_ROW_BLOCK = 912
# Row pieces of a step's last column chunk at k <= 2048: each piece's epilogue
# overlaps the next piece's passes.
LAST_CHUNK_PIECES = 4
# VMEM a call may use (tpu7x has 64 MiB a TensorCore).
VMEM_LIMIT_BYTES = 56 << 20
NT_DIMS = (((1,), (1,)), ((), ()))


def round_up(x: int, multiple: int) -> int:
    return (x + multiple - 1) // multiple * multiple


def decode_fp16(h):
    """int32 holding fp16 bits -> float32, exactly."""
    a = h & 0x7FFF
    sign = (h & 0x8000) << 16
    # Rebias the exponent (inf/NaN to 255); subnormals are a * 2^-24.
    normal = (a << 13) + jnp.where(a >= 0x7C00, 0x70000000, 0x38000000)
    sub = lax.bitcast_convert_type(a.astype(jnp.float32) * 2.0**-24, jnp.int32)
    return lax.bitcast_convert_type(
        jnp.where(a < 0x400, sub, normal) | sign, jnp.float32
    )


def encode_fp16(f):
    """float32 -> int32 holding its fp16 rounding's bits (to nearest even)."""
    u = lax.bitcast_convert_type(f, jnp.int32)
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFFFFFF
    normal = (a + ((a >> 13) & 1) + (0xFFF - 0x38000000)) >> 13
    # Below 2^-14: the float32 sum with 0.5 rounds to a multiple of 2^-24.
    sub = (
        lax.bitcast_convert_type(
            lax.bitcast_convert_type(a, jnp.float32) + 0.5, jnp.int32
        )
        - 0x3F000000
    )
    h = jnp.where(a < 0x38800000, sub, normal)
    h = jnp.where(a >= 0x477FF000, 0x7C00, h)
    h = jnp.where(a > 0x7F800000, 0x7E00, h)
    return h | sign


def split_bf16(f):
    """float32 holding at most 16 significant bits (an fp16 value, or a bf16
    product of two) -> bf16 (hi, lo) with hi + lo == f exactly.

    A non-finite f gives a non-finite hi (inf - inf leaves lo NaN). The kernels
    keep that: an infinite operand's products and sums come out non-finite
    either way, and a select here would sit in the weight-split and softmax
    loops."""
    hi = f.astype(jnp.bfloat16)
    return hi, (f - hi.astype(jnp.float32)).astype(jnp.bfloat16)


def row_pieces(rows: int, pieces: int) -> list[tuple[int, int]]:
    """``rows`` cut into ``pieces`` runs of whole bf16 sublane tiles (16)."""
    size = rows // pieces // 16 * 16
    if size == 0:
        return [(0, rows)]
    cuts = [size * p for p in range(pieces)] + [rows]
    return list(zip(cuts[:-1], cuts[1:]))


def step_pieces(tm: int, k: int, last: bool = True, pieces: int | None = None):
    """Row slices of a grid step's column chunk: LAST_CHUNK_PIECES of them on
    its last chunk at k <= 2048 (each piece's epilogue overlaps the next
    piece's passes), else the whole block."""
    if pieces is None:
        pieces = LAST_CHUNK_PIECES if k <= 2048 else 1
    return [slice(r0, r1) for r0, r1 in row_pieces(tm, pieces if last else 1)]


def k_chunks(k: int) -> list[slice]:
    starts = [0] + list(range(FIRST_K_CHUNK, k, K_CHUNK))
    return [slice(c, e) for c, e in zip(starts, starts[1:] + [k])]


def row_block(rows: int, per_row: int, fixed: int, budget: int) -> int:
    """Rows a grid step takes: the fewest blocks of at most MAX_ROW_BLOCK rows
    (multiples of 16) whose VMEM (``per_row`` bytes a row plus ``fixed``) fits
    ``budget``."""
    cap = MAX_ROW_BLOCK
    while cap > 16 and cap * per_row + fixed > budget:
        cap -= 16
    blocks = -(-rows // cap)
    return min(round_up(-(-rows // blocks), 16), round_up(rows, 16))


def dot(a, b):
    return lax.dot_general(a, b, NT_DIMS, preferred_element_type=jnp.float32)


def weight_parts(w_ref, *index):
    """The weight's bf16 (hi, lo) at ``index``: fp16 bits split here, or its
    exact split held outside (a leading hi/lo axis, bf16): the same values."""
    if w_ref.dtype == jnp.bfloat16:
        hi, lo = (w_ref[(part, *index)] for part in (0, 1))
        return hi.reshape(-1, hi.shape[-1]), lo.reshape(-1, lo.shape[-1])
    f = decode_fp16(w_ref[index].astype(jnp.int32))
    return split_bf16(f.reshape(-1, f.shape[-1]))


def three_products(xh_ref, xl_ref, rows, chunks, parts):
    """hi*hi + hi*lo + lo*hi of the row block's parts (scratch refs) and the
    weight's parts over the contraction chunks, float32."""
    acc = None
    for chunk, (wh, wl) in zip(chunks, parts):
        xh = xh_ref[rows, chunk]
        part = dot(xh, wh) + dot(xh, wl) + dot(xl_ref[rows, chunk], wh)
        acc = part if acc is None else acc + part
    return acc
