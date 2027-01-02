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
  - With ``SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE`` (off by default;
    moves rounding), :func:`parallel_encode_stage` (registered via
    ``tpu_oot_hooks`` around ``MiniMaxH3VisualEncodingStage.forward``)
    scopes ``parallel_tiling=True`` to requests whose quality tier allows
    "lossless" (when ``use_parallel_tiling`` is set), so every replica rank
    enters ``tiled_encode`` instead of only rank 0 (and ``cached_vae_call``
    receives the replica group). Inside that scope, each rank's local
    encoder tiles run in uniform padded, ``torch.compile``-d batches of
    ``SGLANG_TPU_OPT_H3_IMAGE_VAE_ENCODE_BATCH`` (default 8; bypassing
    per-tile ``cached_vae_encode`` while keeping ``cached_vae_call``), and
    latent tiles are assembled with :func:`assemble_rows`. Outside the hook
    scope ``parallel_tiling`` stays unchanged, so ``tiled_encode`` never
    enters a collective without every rank participating.
  "exact" requests (gate off) keep the stock path.
- Upstream PR or issue: none.
- Remove when: the H3 image VAE splits its decoder tiles over the decode group
  on every device and assembles its tiles in batches.
"""

from __future__ import annotations

import contextlib
import dataclasses
import types
from collections import OrderedDict
from collections.abc import Callable

import torch
import torch.nn as nn
from torch._dynamo.exc import FailOnRecompileLimitHit

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.envs import envs as tpu_envs

logger = init_logger(__name__)


def install(vae) -> None:
    """Rebind the tile decode and the tile assembly of a loaded image VAE."""
    vae._run_tile_tasks = types.MethodType(run_tile_tasks, vae)
    vae._assemble_tiles = types.MethodType(assemble_tiles, vae)
    if bool(tpu_envs.SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE.get()):
        encode_batch = max(
            1, int(tpu_envs.SGLANG_TPU_OPT_H3_IMAGE_VAE_ENCODE_BATCH.get() or 1)
        )
        vae._sgl_tpu_encode_path = ParallelEncodePath(encode_batch=encode_batch)
        logger.info(
            "MiniMax H3 image VAE: parallel batched tiled_encode enabled "
            "(encode_batch=%d, via tpu_oot_hooks at quality lossless)",
            encode_batch,
        )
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
    if _batches_encode(vae, forward_fn):
        return _run_encode_tiles(vae, tiles, tile_indices, cls_agg, stock)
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
    if vae.decode_fast_path_gate.enabled or _encode_active(vae):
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


# ---------------------------------------------------------------------------
# Optional parallel, batched, compiled tiled_encode
# ---------------------------------------------------------------------------

_MAX_CACHE_ENTRIES = 16


def _lru_get(cache: OrderedDict, key: tuple):
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _lru_put(cache: OrderedDict, key: tuple, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _MAX_CACHE_ENTRIES:
        cache.popitem(last=False)


def _has_forward_hooks(*roots: nn.Module) -> bool:
    return any(
        mod._forward_hooks or mod._forward_pre_hooks
        for root in roots
        for mod in root.modules()
    )


def _wait_for(tensor: torch.Tensor) -> None:
    if tensor.device.type == "tpu":
        torch.accelerator.synchronize()


def _run_with_fallback(
    compiled: Callable | None,
    eager: Callable,
    args: tuple,
    key: tuple,
    skipped: OrderedDict,
    verified: OrderedDict,
    on_disable: Callable[[], None],
    label: str,
) -> torch.Tensor:
    """Run ``compiled(*args)`` with eager fallback on failure.

    Synchronizes once on the first call per key to catch deferred TPU runtime
    errors without steady-state sync overhead. A shape past Dynamo's recompile
    limit skips only that key; other failures rerun eagerly outside the handler
    and disable the compiled call only if the eager rerun succeeds.
    """
    if compiled is None or _lru_get(skipped, key) is not None:
        return eager(*args)
    error = None
    try:
        output = compiled(*args)
        if _lru_get(verified, key) is None:
            _wait_for(output)
            _lru_put(verified, key, True)
        return output
    except FailOnRecompileLimitHit:
        _lru_put(skipped, key, True)
        logger.warning(
            "MiniMax H3 image VAE: compiled %s hit Dynamo recompile limit; "
            "running this shape eagerly",
            label,
        )
        return eager(*args)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    output = eager(*args)
    _wait_for(output)
    on_disable()
    logger.warning(
        "MiniMax H3 image VAE: compiled %s failed (%s); running eagerly", label, error
    )
    return output


@dataclasses.dataclass
class ParallelEncodePath:
    """Per-VAE state for the optional parallel, batched ``tiled_encode``."""

    encode_batch: int
    active: bool = False
    compile_tried: bool = False
    compiled_encode: Callable | None = None
    encode_disabled: bool = False
    skipped_keys: OrderedDict = dataclasses.field(default_factory=OrderedDict)
    verified_keys: OrderedDict = dataclasses.field(default_factory=OrderedDict)


def _encode_active(vae) -> bool:
    path = getattr(vae, "_sgl_tpu_encode_path", None)
    return path is not None and path.active and not vae.training


def _batches_encode(vae, forward_fn) -> bool:
    if not (
        _encode_active(vae)
        and forward_fn == vae.encode
        and not hasattr(vae.encoder, "loss_info")
        and not _has_forward_hooks(vae.encoder, vae.quant_conv)
    ):
        return False
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        is_layerwise_offloaded_module,
    )

    return not is_layerwise_offloaded_module(vae)


@contextlib.contextmanager
def enable_parallel_encode(vae):
    """Scope ``parallel_tiling=True`` (when allowed) and batched tile encoding
    to one visual encoding call. Must be entered symmetrically by every replica
    rank so ``tiled_encode``'s all-gather cannot deadlock."""
    path: ParallelEncodePath | None = getattr(vae, "_sgl_tpu_encode_path", None)
    if path is None or vae.training:
        yield
        return
    prev_parallel = vae.parallel_tiling
    prev_active = path.active
    if vae.sglang_config.use_parallel_tiling:
        vae.parallel_tiling = True
    path.active = True
    try:
        yield
    finally:
        path.active = prev_active
        vae.parallel_tiling = prev_parallel


def parallel_encode_stage(original, stage, batch, server_args):
    """``HookRegistry`` AROUND hook on ``MiniMaxH3VisualEncodingStage.forward``."""
    from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows

    vae = getattr(stage, "video_vae", None)
    if (
        vae is None
        or getattr(vae, "_sgl_tpu_encode_path", None) is None
        or not quality_allows(batch.quality, "lossless")
    ):
        return original(stage, batch, server_args)
    with enable_parallel_encode(vae):
        return original(stage, batch, server_args)


parallel_encode_stage.__wrapped_by_sglang_tpu__ = True


def _ensure_encode_compiled(vae, path: ParallelEncodePath) -> None:
    if path.compile_tried:
        return
    from sglang.multimodal_gen.runtime.platforms import current_platform

    path.compile_tried = True
    encoder, quant_conv = vae.encoder, vae.quant_conv

    def _encode_chunk(x: torch.Tensor) -> torch.Tensor:
        return quant_conv(encoder(x))

    # Static shapes without fullgraph (as in vae_opt.py) so a variant past
    # Dynamo's recompile limit runs eagerly instead of dropping the compile.
    try:
        path.compiled_encode = torch.compile(
            _encode_chunk,
            backend=current_platform.get_compile_backend(),
            dynamic=False,
        )
    except Exception as exc:
        path.compiled_encode = None
        path.encode_disabled = True
        logger.warning(
            "MiniMax H3 image VAE: encoder torch.compile setup failed (%s: %s); "
            "running eagerly",
            type(exc).__name__,
            exc,
        )


def _run_encode_chunk(
    vae, path: ParallelEncodePath, chunk: torch.Tensor
) -> torch.Tensor:
    def _disable() -> None:
        path.compiled_encode = None
        path.encode_disabled = True

    key = ("encode", tuple(chunk.shape), chunk.dtype, chunk.device)
    return _run_with_fallback(
        path.compiled_encode,
        lambda x: vae.quant_conv(vae.encoder(x)),
        (chunk,),
        key,
        path.skipped_keys,
        path.verified_keys,
        _disable,
        "encoder",
    )


def _run_encode_tiles(vae, tiles, tile_indices, cls_agg, stock):
    local = [tiles[index] for index in tile_indices]
    if not local:
        return []
    shape = local[0].shape
    if any(tile.shape != shape for tile in local):
        return stock(vae, tiles, tile_indices, vae.encode, cls_agg, tile_batch=1)

    path: ParallelEncodePath = vae._sgl_tpu_encode_path
    # Respect --performance-mode memory (which resets decoder_tile_batch to 1).
    chunk_size = 1 if vae.decoder_tile_batch == 1 else path.encode_batch
    batch_size = int(shape[0])
    _ensure_encode_compiled(vae, path)

    with torch.no_grad():
        stacked = torch.cat(local, dim=0)
        total = int(stacked.shape[0])
        outputs = []
        for offset in range(0, total, chunk_size):
            piece = stacked[offset : offset + chunk_size]
            valid = int(piece.shape[0])
            if valid < chunk_size:
                pad = piece[:1].expand(chunk_size - valid, *piece.shape[1:])
                piece = torch.cat([piece, pad], dim=0)
            elif total > chunk_size:
                # Own storage at offset 0 so multi-chunk slices reuse one compile.
                piece = piece.clone()
            outputs.append(_run_encode_chunk(vae, path, piece)[:valid])
        encoded = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return list(encoded.split(batch_size, dim=0))
