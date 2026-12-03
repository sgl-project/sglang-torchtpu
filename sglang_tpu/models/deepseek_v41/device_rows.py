# SPDX-License-Identifier: Apache-2.0
"""Row metadata of a spec draft / verify forward from its device positions.

A spec step's rows sit at the device sequence lengths, which the host would only
learn by reading them back, and that read waits for the previous verify. The
fields that depend on the positions are elementwise on the positions and cache
slots, so they are built here with device ops; whatever depends only on the
batch layout (row counts, slots) still comes from the host. Every function gives
the same values as its host counterpart in attention_backend / request_window.
"""

from typing import Optional, Tuple

import torch

from sglang_tpu.models.deepseek_v41.request_window import (
    SWA_PAGE_TOKENS,
    WINDOW_TOKENS,
    WindowPlan,
    live_plan_rows,
    page_moves_enabled,
    ring_rows,
    window_page_moves,
)


def token_rows(
    *,
    host_rows: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """attention_backend._token_rows with the cache slots on the device.

    ``host_rows``: [T] batch row of each request-contiguous row (-1 past the
    counts) and ``req_pool_indices``: [B], both already on the slots' device.
    """
    valid = (host_rows >= 0) & (out_cache_loc > 0)
    rows = host_rows.masked_fill(~valid, -1)
    req = req_pool_indices[rows.clamp_min(0)].masked_fill(~valid, 0)
    return rows, valid, req


def low_ratio_rows(
    *,
    ratio: int,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """attention_backend._low_ratio_rows in the inputs' dtype (int32 on TPU)."""
    seq = positions + 1
    completes = (seq % ratio == 0) & compress_valid
    out_loc = torch.where(completes, out_cache_loc // ratio, -1)
    return out_loc, torch.where(valid, seq // ratio, 0)


def window_live(slots: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """[B] bool on the host: the request moves window rows (extend_window_pages'
    rule: it has rows, a real slot, and is its slot's first request)."""
    first_of_slot = torch.ones_like(slots, dtype=torch.bool)
    if slots.numel() > 1:
        order = torch.argsort(slots, stable=True)
        sorted_slots = slots[order]
        repeat = torch.zeros_like(first_of_slot)
        repeat[1:] = sorted_slots[1:] == sorted_slots[:-1]
        first_of_slot[order] = ~repeat
    return (counts > 0) & (slots != 0) & first_of_slot


def window_pages(
    *,
    first: torch.Tensor,
    counts: torch.Tensor,
    live: torch.Tensor,
    slots: torch.Tensor,
    minimum: torch.Tensor,
    columns: int,
    base_page: int,
    requests: Optional[int] = None,
) -> Tuple[torch.Tensor, WindowPlan]:
    """request_window.extend_window_pages with ``first`` on the device.

    ``counts``, ``slots``, ``minimum`` ([B]) and ``live`` ([B] bool: the slot's
    request moves rows) come from the host layout, uploaded to ``first``'s device.
    The workspace capacity and SWA-table bound checks of the host function are
    the caller's: spec rows add at most a few pages per request.
    """
    lane = torch.arange(WINDOW_TOKENS, dtype=first.dtype, device=first.device)[None, :]
    pages = _workspace_pages(
        first=first, counts=counts, columns=columns, base_page=base_page
    )
    live = live[:, None]
    slot = slots[:, None]

    history = first[:, None] - WINDOW_TOKENS + lane
    history_ok = live & (history >= 0) & (history >= minimum[:, None])
    safe = history.clamp(min=0)
    page = pages.gather(1, (safe // SWA_PAGE_TOKENS).clamp(max=columns - 1))
    history_dst = torch.where(
        history_ok, page * SWA_PAGE_TOKENS + safe % SWA_PAGE_TOKENS, -1
    )
    history_src = torch.where(history_ok, ring_rows(slot, safe), 0)

    kept = (first + counts)[:, None] - WINDOW_TOKENS + lane
    kept_ok = live & (kept >= first[:, None])
    # cumsum would promote int32 to int64, which the TPU vector units do not lower.
    row_start = (torch.cumsum(counts, 0, dtype=counts.dtype) - counts)[:, None]
    commit_token = torch.where(kept_ok, row_start + kept - first[:, None], 0)
    commit_dst = torch.where(kept_ok, ring_rows(slot, kept.clamp(min=0)), -1)
    keep = live_plan_rows(live[:, 0], requests)
    if page_moves_enabled():
        return pages, window_page_moves(
            pages=pages,
            slots=slots,
            first=first,
            counts=counts,
            minimum=minimum,
            live=live[:, 0],
            keep=keep,
        )
    if keep is not None:
        history_src, history_dst, commit_token, commit_dst = (
            t.index_select(0, keep)
            for t in (history_src, history_dst, commit_token, commit_dst)
        )

    # All int32: casting to int64 on the device does not lower on TPU, so with
    # device rows the host plan is uploaded as int32 too (window_plan_upload).
    # Fresh 1-D tensors, not views of the [B, 128] results: TorchTPU compiles a
    # view input as its base buffer, unlike the host plan's uploads.
    plan = WindowPlan(
        *(
            t.to(torch.int32).reshape(-1).clone()
            for t in (history_src, history_dst, commit_token, commit_dst)
        )
    )
    return pages, plan


def _workspace_pages(
    *, first: torch.Tensor, counts: torch.Tensor, columns: int, base_page: int
) -> torch.Tensor:
    """request_window._assign_workspace_pages without the per-request loop: each
    request with rows takes the next fresh pages over [first - 128, first + count)."""
    has_rows = counts > 0
    low = (first - WINDOW_TOKENS).clamp(min=0) // SWA_PAGE_TOKENS
    high = (first + counts - 1) // SWA_PAGE_TOKENS
    width = torch.where(has_rows, high - low + 1, 0)
    offset = torch.cumsum(width, 0, dtype=width.dtype) - width
    col = torch.arange(columns, dtype=first.dtype, device=first.device)[None, :]
    inside = has_rows[:, None] & (col >= low[:, None]) & (col <= high[:, None])
    return torch.where(inside, base_page + offset[:, None] + col - low[:, None], 0)


def ring_window_pages(slots: torch.Tensor, columns: int) -> torch.Tensor:
    """request_window.decode_window_pages as int32 device ops, from device slots."""
    from sglang_tpu.models.deepseek_v41.request_window import (
        RESERVED_PAGES,
        RING_PAGES,
    )

    logical = torch.arange(columns, dtype=torch.int32, device=slots.device)
    ring = slots.to(torch.int32)[:, None] * RING_PAGES + RESERVED_PAGES
    return ring + logical[None, :] % RING_PAGES


# SGLANG_TPU_DSV41_FUSED_DEVICE_ROWS: _device_row_fields' position-dependent math as
# one exported JAX program. Mirrors token_rows, ring_window_pages, window_pages,
# window_page_moves, live_plan_rows and low_ratio_rows above; keep them in step.
def fused_device_row_fields(
    *,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    host_rows: torch.Tensor,
    req_pool_indices: torch.Tensor,
    window: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    columns: int,
    base_page: int,
    requests: Optional[int],
    ring_columns: int,
    ratios: Tuple[int, ...],
) -> Tuple[torch.Tensor, ...]:
    """``(rows, valid, req, [swa_pages, 4 window tensors], [out_loc, lengths]
    per ratio)``; ``window`` is ``(counts, live, first_row, swa_minimum)`` or None.
    ``swa_pages`` is the ring table (ring_columns) or the workspace table (window)."""
    op = _fused_fields_op(
        window is not None,
        page_moves_enabled(),
        int(columns),
        int(base_page),
        requests,
        int(ring_columns),
        tuple(ratios),
    )
    args = [
        t.to(torch.int32).contiguous()
        for t in (positions, out_cache_loc, host_rows, req_pool_indices)
    ]
    if window is not None:
        counts, live, first_row, minimum = window
        args += [
            counts.to(torch.int32).contiguous(),
            live.to(torch.int32).contiguous(),
            first_row.to(torch.int32).contiguous(),
            minimum.to(torch.int32).contiguous(),
        ]
    return op(*args)


_FUSED_FIELDS_OPS: dict = {}


def _fused_fields_op(window, page_moves, columns, base_page, requests, ring, ratios):
    key = (window, page_moves, columns, base_page, requests, ring, ratios)
    op = _FUSED_FIELDS_OPS.get(key)
    if op is None:
        op = _build_fused_fields_op(*key)
        _FUSED_FIELDS_OPS[key] = op
    return op


def _plan_rows(batch: int, requests: Optional[int]) -> int:
    return batch if requests is None or requests >= batch else requests


def _fused_fields_fn(window, page_moves, columns, base_page, requests, ring, ratios):
    """The exported JAX body and its output count."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.request_window import (
        PAGE_MOVES,
        RESERVED_PAGES,
        RING_PAGES,
    )

    i32 = jnp.int32

    def ring_rows_j(slot, pos):
        page = RESERVED_PAGES + slot * RING_PAGES + pos // SWA_PAGE_TOKENS % RING_PAGES
        return page * SWA_PAGE_TOKENS + pos % SWA_PAGE_TOKENS

    def keep_rows(live):
        batch = live.shape[0]
        if requests is None or requests >= batch:
            return None
        on = live.astype(i32)
        rank = jnp.where(
            live,
            jnp.cumsum(on) - 1,
            on.sum() + jnp.cumsum(1 - on) - 1,
        ).astype(i32)
        rows = jnp.arange(batch, dtype=i32)
        return jnp.zeros_like(rows).at[rank].set(rows)[:requests]

    def window_fields(pos, slots, counts, live, first_row, minimum):
        first = pos[first_row]
        has_rows = counts > 0
        low = jnp.maximum(first - WINDOW_TOKENS, 0) // SWA_PAGE_TOKENS
        high = (first + counts - 1) // SWA_PAGE_TOKENS
        width = jnp.where(has_rows, high - low + 1, 0)
        offset = jnp.cumsum(width) - width
        col = jnp.arange(columns, dtype=i32)[None, :]
        inside = has_rows[:, None] & (col >= low[:, None]) & (col <= high[:, None])
        pages = jnp.where(
            inside, base_page + offset[:, None] + col - low[:, None], 0
        ).astype(i32)
        keep = keep_rows(live)
        live2 = live[:, None]
        if page_moves:
            lane = jnp.arange(PAGE_MOVES, dtype=i32)[None, :]

            def ring_page(column):
                return RESERVED_PAGES + slots[:, None] * RING_PAGES + column % RING_PAGES

            def workspace_page(column):
                return jnp.take_along_axis(
                    pages, jnp.clip(column, 0, columns - 1), axis=1
                )

            hlow = jnp.maximum(first - WINDOW_TOKENS, 0)
            column = (hlow // SWA_PAGE_TOKENS)[:, None] + lane
            history_ok = (
                live2
                & (hlow < first)[:, None]
                & (column <= ((first - 1) // SWA_PAGE_TOKENS)[:, None])
            )
            moves = [
                jnp.where(history_ok, ring_page(column), -1),
                jnp.where(history_ok, workspace_page(column), -1),
            ]
            end = first + counts
            clow = jnp.maximum(first, end - WINDOW_TOKENS)
            column = (clow // SWA_PAGE_TOKENS)[:, None] + lane
            commit_ok = (
                live2
                & has_rows[:, None]
                & (column <= ((end - 1) // SWA_PAGE_TOKENS)[:, None])
            )
            moves += [
                jnp.where(commit_ok, workspace_page(column), -1),
                jnp.where(commit_ok, ring_page(column), -1),
            ]
        else:
            lane = jnp.arange(WINDOW_TOKENS, dtype=i32)[None, :]
            slot = slots[:, None]
            history = first[:, None] - WINDOW_TOKENS + lane
            history_ok = live2 & (history >= 0) & (history >= minimum[:, None])
            safe = jnp.maximum(history, 0)
            page = jnp.take_along_axis(
                pages, jnp.minimum(safe // SWA_PAGE_TOKENS, columns - 1), axis=1
            )
            kept = (first + counts)[:, None] - WINDOW_TOKENS + lane
            kept_ok = live2 & (kept >= first[:, None])
            row_start = (jnp.cumsum(counts) - counts)[:, None]
            moves = [
                jnp.where(history_ok, ring_rows_j(slot, safe), 0),
                jnp.where(
                    history_ok, page * SWA_PAGE_TOKENS + safe % SWA_PAGE_TOKENS, -1
                ),
                jnp.where(kept_ok, row_start + kept - first[:, None], 0),
                jnp.where(kept_ok, ring_rows_j(slot, jnp.maximum(kept, 0)), -1),
            ]
        if keep is not None:
            moves = [m[keep] for m in moves]
        return [pages] + [m.astype(i32).reshape(-1) for m in moves]

    def common(pos, loc, hrows, slots):
        valid = (hrows >= 0) & (loc > 0)
        rows = jnp.where(valid, hrows, -1)
        req = jnp.where(valid, slots[jnp.maximum(rows, 0)], 0)
        return [rows, valid, req]

    def ratio_fields(pos, loc, valid):
        seq = pos + 1
        outs = []
        for ratio in ratios:
            completes = (seq % ratio == 0) & valid
            outs.append(jnp.where(completes, loc // ratio, -1).astype(i32))
            outs.append(jnp.where(valid, seq // ratio, 0).astype(i32))
        return outs

    def ring_fields(slots):
        if not ring or window:
            return []
        logical = jnp.arange(ring, dtype=i32)
        return [slots[:, None] * RING_PAGES + RESERVED_PAGES + logical[None, :] % RING_PAGES]

    n_out = 3 + (0 if window or not ring else 1) + (5 if window else 0) + 2 * len(ratios)

    if window:

        def fn(
            positions: jax.Array,
            out_cache_loc: jax.Array,
            host_rows: jax.Array,
            req_pool_indices: jax.Array,
            counts: jax.Array,
            live: jax.Array,
            first_row: jax.Array,
            swa_minimum: jax.Array,
        ):
            base = common(positions, out_cache_loc, host_rows, req_pool_indices)
            win = window_fields(
                positions, req_pool_indices, counts, live != 0, first_row, swa_minimum
            )
            return tuple(base + win + ratio_fields(positions, out_cache_loc, base[1]))

    else:

        def fn(
            positions: jax.Array,
            out_cache_loc: jax.Array,
            host_rows: jax.Array,
            req_pool_indices: jax.Array,
        ):
            base = common(positions, out_cache_loc, host_rows, req_pool_indices)
            return tuple(
                base
                + ring_fields(req_pool_indices)
                + ratio_fields(positions, out_cache_loc, base[1])
            )

    fn.__annotations__["return"] = tuple[(jax.Array,) * n_out]
    return fn, n_out


def _build_fused_fields_op(window, page_moves, columns, base_page, requests, ring, ratios):
    from sglang_tpu.models.deepseek_v41.request_window import PAGE_MOVES
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    fn, _ = _fused_fields_fn(
        window, page_moves, columns, base_page, requests, ring, ratios
    )
    tag = (
        f"w{int(window)}m{int(page_moves)}_c{columns}_b{base_page}"
        f"_q{-1 if requests is None else requests}_g{ring}"
        f"_r{'_'.join(map(str, ratios)) or 'none'}"
    )
    op = cpu_export_jax_op(f"sglang_tpu_pallas::dsv41_fused_device_rows_{tag}", fn)

    def fake(positions, out_cache_loc, host_rows, req_pool_indices, *rest):
        tokens, batch = positions.shape[0], req_pool_indices.shape[0]

        def empty(*shape, dtype=torch.int32):
            return positions.new_empty(shape, dtype=dtype)

        res = [empty(tokens), empty(tokens, dtype=torch.bool), empty(tokens)]
        if window:
            per = PAGE_MOVES if page_moves else WINDOW_TOKENS
            plan = _plan_rows(batch, requests) * per
            res += [empty(batch, columns)] + [empty(plan) for _ in range(4)]
        elif ring:
            res.append(empty(batch, ring))
        for _ in ratios:
            res += [empty(tokens), empty(tokens)]
        return tuple(res)

    op.register_fake(fake)
    return op
