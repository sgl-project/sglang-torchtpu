# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 video VAE decode on TPU workers: one flat (clip, tile) unit schedule.

Runtime patch, tracked debt:
- Why: the stock tiled decode deals each clip's tiles over the decode group
  and gathers them clip by clip. At 1344x768x124 a clip has 28 tiles, so on 8
  ranks every clip splits 4/3 and the busiest rank decodes 28 of the 196
  (clip, tile) units where 24.5 is the even share.
- How: :func:`install` (``TpuOOTPlatform.optimize_vae``) wraps the loaded video
  VAE's ``decode_temporal``, ``_run_tile_tasks`` and
  ``_all_gather_tiled_results``. Every unit of the decode is dealt over the
  decode group in one list (:func:`plan_waves`) and the outputs are gathered in
  waves of about a clip. The stock ``decode_temporal`` then runs as it is; while
  the call's :class:`FlatDecodeState` is set on the VAE, the two tile methods
  answer each clip from the gathered units: slicing, assembly, blending and
  ``on_frames`` are the stock code, and every tile it slices is checked against
  the unit decoded for it, value for value. Each unit is one ``vae.decode``
  call, as in the stock tiled decode, so the frames are bit-identical; with
  SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH, on requests whose quality tier allows
  the VAE fast path (minimax_h3/vae_opt.py), a rank decodes its units of a wave in
  calls of several units, which moves rounding.
- Upstream PR or issue: https://github.com/sgl-project/sglang/issues/55529
  (a tile decode schedule hook in the H3 video VAE).
- Remove when: the H3 VAE's tiled decode schedules its units across clips or
  takes a pluggable schedule (the issue above).
"""

from __future__ import annotations

import dataclasses
import math
import types
from collections.abc import Callable, Sequence

import torch


def install(vae) -> None:
    """Wrap a loaded MiniMax-H3 video VAE's decode in the flat unit schedule.

    The bound originals are captured once. ``vae._tpu_flat_state`` is the
    running flat decode, None outside one: the two tile methods answer from it
    while it is set and call the originals otherwise.
    """
    stock_decode = vae.decode_temporal
    stock_run_tiles = vae._run_tile_tasks
    stock_gather = vae._all_gather_tiled_results
    vae._tpu_flat_state = None

    def decode_temporal(self, z, on_frames=None):
        from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
            get_tile_parallel_state,
        )

        rank, world = get_tile_parallel_state()
        plan = plan_units(self, z, world)
        if plan is None:
            return stock_decode(z, on_frames=on_frames)
        from sglang.multimodal_gen.runtime.distributed import (
            get_decode_parallel_group_coordinator,
        )
        from sglang_tpu.multimodal_gen.minimax_h3.vae_opt import decode_batch_units

        group = get_decode_parallel_group_coordinator()
        state = FlatDecodeState(
            self,
            plan,
            plan_waves(
                len(plan.units), plan.tiles_per_clip, world, _output_rank(group)
            ),
            rank,
            lambda tensor: group.all_gather(tensor, separate_tensors=True),
            batch=decode_batch_units(self),
        )
        self._tpu_flat_state = state
        try:
            output = stock_decode(z, on_frames=on_frames)
        finally:
            self._tpu_flat_state = None
        state.finish()
        return output

    def _run_tile_tasks(self, tiles, tile_indices, *args, **kwargs):
        if self._tpu_flat_state is None:
            return stock_run_tiles(tiles, tile_indices, *args, **kwargs)
        return self._tpu_flat_state.next_clip_tiles(tiles, tile_indices)

    def _all_gather_tiled_results(self, *args, **kwargs):
        if self._tpu_flat_state is None:
            return stock_gather(*args, **kwargs)
        return self._tpu_flat_state.pop_gathered_tiles()

    vae.decode_temporal = types.MethodType(decode_temporal, vae)
    vae._run_tile_tasks = types.MethodType(_run_tile_tasks, vae)
    vae._all_gather_tiled_results = types.MethodType(_all_gather_tiled_results, vae)


def _output_rank(group) -> int | None:
    """The rank of ``group`` that writes the MP4: the replica's rank 0."""
    from sglang.multimodal_gen.runtime import distributed

    if not distributed.model_parallel_is_initialized():
        return None
    owner = distributed.get_replica_group().ranks[0]
    return group.ranks.index(owner) if owner in group.ranks else None


@dataclasses.dataclass
class UnitPlan:
    """Every (clip, tile) unit of one decode_temporal call, in stock order."""

    units: list[torch.Tensor]
    num_clips: int
    tiles_per_clip: int


def _clip_inputs(vae, z: torch.Tensor) -> list[torch.Tensor]:
    """The clip latents decode_temporal hands to ``_adaptive_decode``: its
    padding and chunk count, decode_windows' slices (no isolated frames)."""
    chunk = vae.tokens_chunk_size
    pseudo_total_tokens = z.shape[2] + vae.token_drop
    pad_tokens = (-pseudo_total_tokens) % chunk
    if pad_tokens:
        pad_z = z[:, :, -1:, :, :].expand(-1, -1, pad_tokens, -1, -1)
        z = torch.cat([z, pad_z], dim=2)
    num_chunks = (pseudo_total_tokens + pad_tokens) // chunk - int(vae.token_drop > 0)
    return [
        z[:, :, i * chunk : i * chunk + chunk + vae.token_overlap, :, :]
        for i in range(num_chunks)
    ]


def _tile_inputs(vae, clip_z: torch.Tensor) -> list[torch.Tensor]:
    """tiled_decode's tiles of one clip, in its order."""
    ratio = vae.vae_ratio
    y_idx, y_len, _ = vae.split_tiles(clip_z.shape[-2] * ratio, True)
    x_idx, x_len, _ = vae.split_tiles(clip_z.shape[-1] * ratio, True)
    tiles = []
    for i_pos, i_len in zip(y_idx, y_len):
        i_pos, i_len = i_pos // ratio, i_len // ratio
        for j_pos, j_len in zip(x_idx, x_len):
            j_pos, j_len = j_pos // ratio, j_len // ratio
            tiles.append(clip_z[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len])
    return tiles


def plan_units(vae, z: torch.Tensor, world: int) -> UnitPlan | None:
    """The units of ``z``'s decode, or None where the stock path must run."""
    if (
        world <= 1
        or vae.training
        or not vae.decoder_tiling
        or not vae.parallel_tiling
        or vae._batch_caps() != (1, 1)
        or vae.isolated_first_frame
        or vae.isolated_last_frame
    ):
        return None
    clips = _clip_inputs(vae, z)
    units: list[torch.Tensor] = []
    counts = set()
    for clip_z in clips:
        tiles = _tile_inputs(vae, clip_z)
        counts.add(len(tiles))
        units.extend(tiles)
    if (
        not clips
        or len(units) < world
        or len(counts) != 1
        or len({tuple(u.shape) for u in units}) != 1
    ):
        return None
    return UnitPlan(units, len(clips), counts.pop())


@dataclasses.dataclass(frozen=True)
class Wave:
    """Units [start, stop) gathered together; ``counts[r]`` of them are rank r's."""

    start: int
    stop: int
    counts: tuple[int, ...]

    def owners(self) -> list[int]:
        """The rank of each unit: dealt in turn to the ranks with units left."""
        left = list(self.counts)
        owners: list[int] = []
        rank = 0
        for _ in range(self.stop - self.start):
            while left[rank] == 0:
                rank = (rank + 1) % len(left)
            owners.append(rank)
            left[rank] -= 1
            rank = (rank + 1) % len(left)
        return owners

    def units_of(self, rank: int) -> list[int]:
        return [
            self.start + i for i, owner in enumerate(self.owners()) if owner == rank
        ]


def plan_waves(
    num_units: int, tiles_per_clip: int, world: int, out_rank: int | None = None
) -> list[Wave]:
    """The gather waves of a flat decode: ``world * ceil(tiles_per_clip /
    world)`` units each (about a clip), dealt in turn over every rank; a tail
    shorter than one unit a rank joins the wave before it.

    ``out_rank`` also writes the MP4. It hands one unit of each wave before
    the last (wave 0 last) to the last wave's free slots while there are any
    and every clip still completes in its wave, so no wave gets wider."""
    if world < 2 or num_units < world:
        raise ValueError(f"{num_units} units cannot be dealt over {world} ranks")
    step = world * math.ceil(tiles_per_clip / world)
    bounds = list(range(0, num_units, step)) + [num_units]
    regular = list(zip(bounds[:-1], bounds[1:]))
    if len(regular) > 1 and regular[-1][1] - regular[-1][0] < world:
        tail = regular.pop()
        regular[-1] = (regular[-1][0], tail[1])
    sizes = [hi - lo for lo, hi in regular]
    waves = _waves(sizes, world)
    if out_rank is None or len(waves) < 2:
        return waves
    free = max(waves[-1].counts) * world - sizes[-1]
    order = [*range(1, len(waves) - 1), 0]
    lighter = [i for i in order if waves[i].counts[out_rank] > 1][:free]
    sizes[-1] += len(lighter)
    for i in lighter:
        sizes[i] -= 1
    shed = _waves(sizes, world, out_rank, lighter)
    clip_ends = range(tiles_per_clip - 1, num_units, tiles_per_clip)

    def completing(plan):
        return [
            next(i for i, w in enumerate(plan) if end < w.stop) for end in clip_ends
        ]

    return shed if completing(shed) == completing(waves) else waves


def _waves(sizes, world, out_rank=None, lighter=()) -> list[Wave]:
    """Waves of ``sizes`` dealt evenly, ``out_rank`` one unit short in ``lighter``."""
    waves, start = [], 0
    for i, size in enumerate(sizes):
        if i in lighter:
            counts = [(size + 1) // world] * world
            counts[out_rank] -= 1
        else:
            counts = [size // world + int(r < size % world) for r in range(world)]
        waves.append(Wave(start, start + size, tuple(counts)))
        start += size
    return waves


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit pattern (NaN latents compare equal to themselves)."""
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return t.view(dtype[t.element_size()])


@dataclasses.dataclass
class FlatDecodeState:
    """One flat decode_temporal call on this rank: the wave cursor and the
    gathered units the stock tiled decode takes each clip's tiles from.

    Each unit runs alone through ``vae.decode`` as in the stock tiled decode,
    and every rank's outputs come from equal-shape all-gathers, so the result
    is bit-identical to the stock path; a larger ``batch`` decodes a rank's
    units of a wave in calls of up to that many (minimax_h3/vae_opt.py
    unit_calls), which moves only rounding. The tiles the stock code slices
    must equal the decoded units: shapes are checked at once, values on the
    device and read once after the decode (:meth:`finish`).
    """

    vae: object
    plan: UnitPlan
    waves: Sequence[Wave]
    rank: int
    all_gather: Callable[[torch.Tensor], Sequence[torch.Tensor]]
    batch: int = 1  # units a decoder call takes (vae_opt.decode_batch_units)
    results: dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)
    mismatches: list[torch.Tensor] = dataclasses.field(default_factory=list)
    template: torch.Tensor | None = None
    unit_meta: tuple | None = None  # a batched unit's (shape, dtype, device)
    wave: int = 0  # the next wave to decode
    clip: int = 0  # the next clip the stock tiled decode asks for
    tiles: list[torch.Tensor] | None = None  # that clip's tiles until its gather

    def _decode_wave(self, index: int, wave: Wave) -> None:
        width = max(wave.counts)
        if self.batch > 1:
            self._gather(wave, self._decode_batched(index, wave, width))
            return
        local = [self.vae.decode(self.plan.units[u]) for u in wave.units_of(self.rank)]
        if local:
            self.template = local[0]
        if self.template is None:
            raise RuntimeError(
                f"MiniMax H3 flat decode: rank {self.rank} has no unit to pad "
                f"wave {index}"
            )
        if len(local) == width:
            stacked = torch.stack(local, dim=0)
        else:
            stacked = self.template.new_empty((width, *self.template.shape))
            if local:
                torch.stack(local, dim=0, out=stacked[: len(local)])
            stacked[len(local) :].zero_()
        del local
        self._gather(wave, stacked)

    def _gather(self, wave: Wave, stacked: torch.Tensor) -> None:
        for src, tensors in enumerate(self.all_gather(stacked)):
            for k, unit in enumerate(wave.units_of(src)):
                self.results[unit] = tensors[k]

    def _decode_batched(self, index: int, wave: Wave, width: int) -> torch.Tensor:
        """This rank's units of the wave in calls of up to ``batch`` units
        (vae_opt.unit_calls), stacked [width, 1, ...] for the gather."""
        from sglang_tpu.multimodal_gen.minimax_h3.vae_opt import unit_calls

        mine = wave.units_of(self.rank)
        stacked = None
        latents = [self.plan.units[u] for u in mine]
        for start, out in unit_calls(self.vae, latents, self.batch):
            if stacked is None and out.shape[0] == width:
                # One call holds the rank's whole wave: gather its output as is.
                stacked = out.unsqueeze(1)
                continue
            if stacked is None:
                stacked = out.new_empty((width, 1, *out.shape[1:]))
            stacked[start : start + out.shape[0]].copy_(out.unsqueeze(1))
        if stacked is None:
            if self.unit_meta is None:
                raise RuntimeError(
                    f"MiniMax H3 flat decode: rank {self.rank} has no unit to pad "
                    f"wave {index}"
                )
            shape, dtype, device = self.unit_meta
            return torch.zeros((width, *shape), dtype=dtype, device=device)
        self.unit_meta = (tuple(stacked.shape[1:]), stacked.dtype, stacked.device)
        if len(mine) < width:
            stacked[len(mine) :].zero_()
        return stacked

    def next_clip_tiles(self, tiles, tile_indices) -> list[torch.Tensor]:
        """The stock tiled decode's ``_run_tile_tasks``: the next clip's decoded
        tiles at ``tile_indices``."""
        plan, count = self.plan, self.plan.tiles_per_clip
        start = self.clip * count
        planned = plan.units[start : start + count]
        if (
            self.clip >= plan.num_clips
            or len(tiles) != count
            or any(t.shape != u.shape for t, u in zip(tiles, planned))
        ):
            raise RuntimeError(
                f"MiniMax H3 flat decode: clip {self.clip} has {len(tiles)} tiles of "
                f"{tuple(tiles[0].shape) if tiles else ()}; the plan has "
                f"{plan.num_clips} clips of {count} tiles of "
                f"{tuple(plan.units[0].shape)}"
            )
        # A read here would stall the host on the device at every clip.
        self.mismatches.append(
            torch.ne(_bits(torch.stack(list(tiles))), _bits(torch.stack(planned))).any()
        )
        waves = self.waves
        while self.wave < len(waves) and waves[self.wave].start < start + count:
            self.wave += 1
            self._decode_wave(self.wave - 1, waves[self.wave - 1])
        decoded = [self.results.pop(start + i) for i in range(count)]
        self.clip += 1
        # Kept only for the stock gather: with more ranks than tiles the stock
        # tiled decode asks for every tile here and does not gather.
        self.tiles = None if len(tile_indices) == count else decoded
        return [decoded[i] for i in tile_indices]

    def pop_gathered_tiles(self) -> list[torch.Tensor] | None:
        """The stock tiled decode's ``_all_gather_tiled_results``: the clip's
        decoded tiles, in tile order."""
        tiles, self.tiles = self.tiles, None
        return tiles

    def finish(self) -> None:
        """Check the decode once the stock ``decode_temporal`` has returned."""
        if self.clip != self.plan.num_clips or self.results:
            raise RuntimeError(
                f"MiniMax H3 flat decode ran {self.clip} of {self.plan.num_clips} clips"
            )
        if bool(torch.stack(self.mismatches).any()):
            raise RuntimeError(
                "MiniMax H3 flat decode: the tiles the stock tiled decode sliced "
                "differ from the planned units"
            )
