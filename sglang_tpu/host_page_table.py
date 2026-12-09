"""Version-checked contiguous host page-table mirror for TPU RPA metadata."""

from __future__ import annotations

from typing import Any

import torch


class HostPageTableMirror:
    """Compact ``[alloc_size, pages_per_seq]`` int32 mirror of page-start entries.

    Mirrors ``req_to_token[:, ::stride] // stride``. Every incremental update
    checks ``req_to_token._version`` before and after the write. Any direct
    mutation that bypasses ``pool.write()`` or uses an unhandled index pattern
    leaves ``synced_r2t_version`` stale so the next read rebuilds the table
    exactly.
    """

    def __init__(
        self,
        req_to_token: torch.Tensor,
        pages_per_seq: int,
        page_stride: int,
    ) -> None:
        self.req_to_token = req_to_token
        self.pages_per_seq = pages_per_seq
        self.page_stride = page_stride
        self.table = torch.empty(
            (req_to_token.shape[0], pages_per_seq), dtype=torch.int32
        )
        self.synced_r2t_version = -1
        self.page_version = 0

    def ensure_synced(self, req_to_token: torch.Tensor) -> None:
        """Rebuild the mirror from ``req_to_token`` if any write was missed."""
        ver = req_to_token._version
        if self.req_to_token is req_to_token and self.synced_r2t_version == ver:
            return
        self.req_to_token = req_to_token
        page_cols = torch.arange(
            0, self.pages_per_seq * self.page_stride, self.page_stride, dtype=torch.long
        )
        self.table = (
            (req_to_token[:, page_cols] // self.page_stride)
            .to(torch.int32)
            .contiguous()
        )
        self.synced_r2t_version = ver
        self.page_version += 1

    def on_write(
        self,
        req_to_token: torch.Tensor,
        ver_before: int,
        indices: Any,
        values: Any,
    ) -> None:
        """Apply an incremental ``pool.write()`` update when safe, else leave stale."""
        if (
            self.req_to_token is not req_to_token
            or self.synced_r2t_version != ver_before
            or not isinstance(indices, tuple)
            or len(indices) != 2
            or (torch.is_tensor(values) and values.device.type != "cpu")
        ):
            return
        row_idx, col_idx = indices
        stride = self.page_stride
        ver_after = req_to_token._version
        is_scalar_row = isinstance(row_idx, int) or (
            torch.is_tensor(row_idx) and row_idx.ndim == 0
        )

        # (scalar_row, slice): prefill, radix cache, P/D prealloc, spec decode.
        if isinstance(col_idx, slice):
            start, stop, step = col_idx.indices(req_to_token.shape[1])
            if step != 1 or not is_scalar_row:
                return
            first_col = ((start + stride - 1) // stride) * stride
            if first_col < stop:
                p_start = first_col // stride
                p_stop = min((stop - 1) // stride + 1, self.pages_per_seq)
                if p_start < p_stop:
                    n_pages = p_stop - p_start
                    if torch.is_tensor(values):
                        if values.ndim == 0 or (
                            values.ndim == 1 and values.numel() == 1
                        ):
                            self.table[row_idx, p_start:p_stop] = (
                                int(values.item()) // stride
                            )
                        elif values.ndim == 1:
                            vals = values[first_col - start : stop - start : stride][
                                :n_pages
                            ]
                            if vals.numel() != n_pages:
                                return
                            self.table[row_idx, p_start:p_stop] = (vals // stride).to(
                                torch.int32
                            )
                        else:
                            return
                    elif isinstance(values, int):
                        self.table[row_idx, p_start:p_stop] = values // stride
                    else:
                        return
                    self.page_version += 1
            self.synced_r2t_version = ver_after
            return

        # (row, int_col): single column update.
        if isinstance(col_idx, int) or (torch.is_tensor(col_idx) and col_idx.ndim == 0):
            col = int(col_idx.item()) if torch.is_tensor(col_idx) else col_idx
            if col < 0:
                col += req_to_token.shape[1]
            if col < 0 or col >= req_to_token.shape[1]:
                return
            is_1d_row = torch.is_tensor(row_idx) and row_idx.ndim == 1
            if not (is_scalar_row or is_1d_row):
                return
            if (col % stride) == 0:
                page = col // stride
                if page < self.pages_per_seq:
                    if torch.is_tensor(values):
                        if values.ndim > 1:
                            return
                        v_page = (values // stride).to(torch.int32)
                    elif isinstance(values, int):
                        v_page = values // stride
                    else:
                        return
                    rows = row_idx.to(torch.int64) if is_1d_row else row_idx
                    self.table[rows, page] = v_page
                    self.page_version += 1
            self.synced_r2t_version = ver_after
            return

        # (rows_1d_or_scalar, cols_1d): per-step decode slot scatter.
        if torch.is_tensor(col_idx) and col_idx.ndim == 1:
            is_1d_row = torch.is_tensor(row_idx) and row_idx.ndim == 1
            if not (is_scalar_row or is_1d_row):
                return
            if is_1d_row and row_idx.numel() != col_idx.numel():
                return
            if torch.is_tensor(values):
                if values.ndim > 1 or (
                    values.ndim == 1 and values.numel() != col_idx.numel()
                ):
                    return
            elif not isinstance(values, int):
                return
            if col_idx.numel() > 0:
                if int(col_idx.min().item()) < 0:
                    return
                mask = ((col_idx % stride) == 0) & (
                    col_idx < self.pages_per_seq * stride
                )
                if bool(mask.any().item()):
                    pages = (col_idx[mask] // stride).to(torch.int64)
                    rows = row_idx[mask].to(torch.int64) if is_1d_row else row_idx
                    if torch.is_tensor(values):
                        vals = values[mask] if values.ndim == 1 else values
                        v_page = (vals // stride).to(torch.int32)
                    else:
                        v_page = values // stride
                    self.table[rows, pages] = v_page
                    self.page_version += 1
            self.synced_r2t_version = ver_after


def get_or_create_page_table_mirror(
    pool: Any,
    req_to_token: torch.Tensor,
    pages_per_seq: int,
    page_stride: int,
) -> HostPageTableMirror:
    """Return a version-checked host page-table mirror attached to ``pool``."""
    mirrors: dict | None = getattr(pool, "_tpu_page_table_mirrors", None)
    if mirrors is None:
        mirrors = {}
        pool._tpu_page_table_mirrors = mirrors

        def _on_write(
            r2t: torch.Tensor, ver_before: int, indices: Any, values: Any
        ) -> None:
            if r2t.device.type != "cpu":
                return
            for mirror in mirrors.values():
                mirror.on_write(r2t, ver_before, indices, values)

        pool._on_write = _on_write

    key = (id(req_to_token), pages_per_seq, page_stride)
    mirror = mirrors.get(key)
    if mirror is None or mirror.req_to_token is not req_to_token:
        mirror = HostPageTableMirror(req_to_token, pages_per_seq, page_stride)
        mirrors[key] = mirror
    mirror.ensure_synced(req_to_token)
    return mirror
