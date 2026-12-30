# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 index keys: four channels per word, followed by one FP32 scale.
Byte b of field f at slot t is stored at cache[page, f, b, t].
"""

WORD_BYTES = 4
TOKENS_PER_ROW = 128
TPU_SUBLANE_ALIGN = 8


def key_fields(head_dim: int) -> int:
    return head_dim // WORD_BYTES + 1


def cache_shape(pages: int, page_size: int, head_dim: int) -> tuple[int, ...]:
    fields = key_fields(head_dim)
    if head_dim % WORD_BYTES or page_size % TOKENS_PER_ROW:
        raise ValueError("Packed keys require whole words and pages of whole TPU rows")
    if pages * fields * page_size >= 1 << 31:
        raise ValueError("Packed FP8 cache word addresses exceed int32")
    return pages, fields, WORD_BYTES, page_size


def page_rows(shape: tuple[int, ...]) -> int:
    return shape[1] * shape[-1] // TOKENS_PER_ROW


def cache_layout(
    shape: tuple[int, ...],
    dtype,
    *,
    page_stride: int | None = None,
    head_dim: int = TOKENS_PER_ROW,
) -> tuple[int, int, int, int, int]:
    """Return ``(pages, fields, page_size, live_rows, row_stride)``.

    Args:
        shape: Cache tensor shape — either tight packed bytes
            ``uint8 [pages, fields, 4, page_size]`` or word-row-padded
            ``int32 [full_pages, rows_per_full, 128]`` (with ``rows_per_full``
            divisible by 8 for contiguous TPU ``(8, 128)`` HBM tiling) or
            flat ``int32 [total_rows, 128]``.
        dtype: Cache element dtype (JAX, NumPy, or PyTorch).
        page_stride: Word rows between consecutive physical index pages. Required
            for padded ``int32`` caches when multiple subpages share a root page;
            defaults to tightly packed ``live_rows`` for ``uint8`` caches.
        head_dim: Index key head dimension used to derive ``fields`` for
            ``int32`` word-row caches (default 128).
    """
    if len(shape) == 4:
        pages, fields, word_bytes, page_size = shape
        if word_bytes != WORD_BYTES:
            raise ValueError(f"Expected {WORD_BYTES} bytes per word, got {word_bytes}")
        rows = fields * page_size // TOKENS_PER_ROW
        if page_stride is not None and page_stride != rows:
            raise ValueError(
                f"Tight uint8 index cache has {rows} rows/page, got page_stride={page_stride}"
            )
        return pages, fields, page_size, rows, rows
    if (
        len(shape) in (2, 3)
        and shape[-1] == TOKENS_PER_ROW
        and str(dtype).endswith("int32")
    ):
        if len(shape) == 3 and shape[1] % TPU_SUBLANE_ALIGN != 0:
            raise ValueError(
                f"3D int32 packed FP8 cache dim 1 ({shape[1]}) must be a multiple of "
                f"{TPU_SUBLANE_ALIGN} for contiguous TPU ({TPU_SUBLANE_ALIGN}, "
                f"{TOKENS_PER_ROW}) HBM tiling; pass a 2D [total_rows, "
                f"{TOKENS_PER_ROW}] view or {TPU_SUBLANE_ALIGN}-row-aligned full pages"
            )
        fields = key_fields(head_dim)
        total_rows = shape[0] if len(shape) == 2 else shape[0] * shape[1]
        default_stride = fields if len(shape) == 2 else shape[1]
        row_stride = default_stride if page_stride is None else int(page_stride)
        if row_stride < fields:
            raise ValueError(
                f"int32 packed FP8 cache row_stride {row_stride} < fields {fields}"
            )
        if total_rows % row_stride != 0:
            raise ValueError(
                f"int32 packed FP8 cache total rows {total_rows} not divisible by "
                f"page_stride {row_stride}"
            )
        return total_rows // row_stride, fields, TOKENS_PER_ROW, fields, row_stride
    raise ValueError(f"Unsupported packed FP8 index cache shape={shape} dtype={dtype}")
