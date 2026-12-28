# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image VAE decode on TPU workers: tiles split over the ranks,
assembled a tile row at a time.

Runtime patch, tracked debt:
- Why: the image VAE (``MiniMaxH3ImageVAE``) decodes overlapping 256-pixel
  tiles: 121 at a 2048x2048 canvas (every 1K and 2K request), 441 at
  4096x4096. On requests whose quality tier enables its fast path
  ("lossless", the default) it deals the tiles over the decode group and
  all-gathers them, but only when ``tiles[0].is_cuda``; on TPU every rank
  decodes every tile, in calls of ``decoder_tile_batch`` (64) tiles. The tile
  assembly then blends and writes each tile with its own eager ops (about
  nine a tile: ~1,100 programs at 2048x2048, ~4,000 at 4096x4096), on every
  rank.
- How: :func:`install` (``TpuOOTPlatform.optimize_vae``) rebinds the loaded
  image VAE's ``_run_tile_tasks`` and ``_assemble_tiles``. While the decode's
  fast-path gate is on:
  - decoder tiles are dealt round-robin over the decode group
    (``_local_tile_indices``); a rank decodes its share in calls of up to
    ``decoder_tile_batch`` tiles, and the outputs are all-gathered once
    (``_all_gather_tiled_results``). These are the conditions and helpers of
    the CUDA path; only the device check differs;
  - :func:`assemble_rows` runs the stock assembly a tile row at a time: the
    stock ``blend`` on the row's stacked tiles (one call per run of equal
    overlaps) and one concatenation a row. Each output element takes the same
    elementwise ops on the same operands as in the per-tile loop, so the
    image is bit-identical to it.
  "exact" requests (gate off) and encodes keep the stock path.
- Upstream PR or issue: none.
- Remove when: the H3 image VAE splits its decoder tiles over the decode group
  on every device and assembles its tiles in batches.
"""

from __future__ import annotations

import types

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def install(vae) -> None:
    """Rebind the tile decode and the tile assembly of a loaded image VAE."""
    vae._run_tile_tasks = types.MethodType(run_tile_tasks, vae)
    vae._assemble_tiles = types.MethodType(assemble_tiles, vae)
    logger.info(
        "MiniMax H3 image VAE: decoder tiles split over the decode ranks and "
        "assembled a row at a time (requests at quality lossless)"
    )


def _splits_decode(vae, tiles, tile_indices, forward_fn, world: int) -> bool:
    """The CUDA path's conditions (``MiniMaxH3ImageVAE._run_tile_tasks``)
    without its ``tiles[0].is_cuda``."""
    return (
        vae.decode_fast_path_gate.enabled
        and not vae.training
        and forward_fn == vae.decode
        and vae.use_parallel_decode
        and vae.sglang_config.use_parallel_tiling
        and not vae.parallel_tiling
        and 1 < world <= len(tiles)
        and tile_indices == list(range(len(tiles)))
    )


def run_tile_tasks(
    vae, tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch: int = 1
):
    """``_run_tile_tasks``: under the gate, this rank's decoder tiles, then
    every rank's, in tile order."""
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
        klvae,
    )

    stock = type(vae)._run_tile_tasks
    rank, world = klvae.get_tile_parallel_state()
    if not _splits_decode(vae, tiles, tile_indices, forward_fn, world):
        return stock(
            vae, tiles, tile_indices, forward_fn, cls_agg, tile_batch=tile_batch
        )
    local = vae._local_tile_indices(len(tiles), rank, world)
    outputs = stock(vae, tiles, local, forward_fn, cls_agg, tile_batch=tile_batch)
    return vae._all_gather_tiled_results(outputs, len(tiles))


def assemble_tiles(vae, rows, y_overlap, x_overlap):
    """``_assemble_tiles``: :func:`assemble_rows` under the gate."""
    if vae.decode_fast_path_gate.enabled:
        return assemble_rows(vae, rows, y_overlap, x_overlap)
    return type(vae)._assemble_tiles(vae, rows, y_overlap, x_overlap)


def _runs(overlaps) -> list[tuple[int, int]]:
    """[start, stop) of each run of equal values in ``overlaps``."""
    runs = []
    start = 0
    for index in range(1, len(overlaps) + 1):
        if index == len(overlaps) or overlaps[index] != overlaps[start]:
            runs.append((start, index))
            start = index
    return runs


def assemble_rows(vae, rows, y_overlap, x_overlap):
    """The stock ``_assemble_tiles`` with a tile row's blends batched.

    The stock loop visits tile (i, j) and blends, in this order: the bottom of
    the tile above as decoded, ``rows[i - 1][j]``, into its top
    (``y_overlap[i - 1]`` rows), then the right of the tile on its left as
    decoded, ``rows[i][j - 1]``, into its left (``x_overlap[j - 1]`` columns).
    It crops the overlaps the next tiles blend and writes the rest. Here a
    row's tiles are one stacked tensor: one vertical ``blend`` a row, one
    horizontal ``blend`` per run of equal ``x_overlap`` (split_tiles widens
    the first overlaps of an axis, so an axis has at most two runs), then
    one concatenation of the row's cropped tiles and one of the rows. Tiles
    of different shapes (not made by the tiled decode) take the stock loop.
    """
    shape = rows[0][0].shape
    if any(tile.shape != shape for row in rows for tile in row):
        return type(vae)._assemble_tiles(vae, rows, y_overlap, x_overlap)
    num_rows, num_cols = len(rows), len(rows[0])
    tiles = torch.stack([tile for row in rows for tile in row])
    strips = []
    for i in range(num_rows):
        decoded = tiles[i * num_cols : (i + 1) * num_cols]
        if i > 0:
            above = tiles[(i - 1) * num_cols : i * num_cols]
            vertical = vae.blend(above, decoded, y_overlap[i - 1], dim=-2)
        else:
            vertical = decoded
        # Tile j of the row: vertical[0] for j = 0, else run k's output row
        # j - start - 1.
        blended = [vertical[0]]
        for start, stop in _runs(x_overlap):
            horizontal = vae.blend(
                decoded[start:stop],
                vertical[start + 1 : stop + 1],
                x_overlap[start],
                dim=-1,
            )
            blended.extend(horizontal.unbind(0))
        if i < num_rows - 1:
            blended = [tile[..., : -y_overlap[i], :] for tile in blended]
        cropped = [
            tile[..., :, : -x_overlap[j]] if j < num_cols - 1 else tile
            for j, tile in enumerate(blended)
        ]
        strips.append(torch.cat(cropped, dim=-1))
    return torch.cat(strips, dim=-2)
