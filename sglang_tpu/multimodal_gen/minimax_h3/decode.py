# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 video VAE decode on TPU workers: one flat (clip, tile) unit schedule.

Runtime patch, tracked debt:
- Why: the stock tiled decode deals each clip's tiles over the decode group
  and gathers them clip by clip. At 1344x768x124 a clip has 28 tiles, so on 8
  ranks every clip splits 4/3 and the busiest rank decodes 28 of the 196
  (clip, tile) units where 24.5 is the even share.
- How: :func:`install` (``TpuOOTPlatform.optimize_vae``) binds the loaded video
  VAE's ``decode_temporal``. Every unit of the decode is dealt over the decode
  group in one list (:func:`plan_waves`) and the outputs are gathered in waves
  of about a clip. The stock ``decode_temporal`` then runs as it is, with the
  instance's ``_run_tile_tasks`` and ``_all_gather_tiled_results`` answering
  each clip from the gathered units: slicing, assembly, blending and
  ``on_frames`` are the stock code, and every tile it slices is checked against
  the unit decoded for it, value for value. Each unit is one ``vae.decode``
  call, as in the stock tiled decode, so the frames are bit-identical; with
  SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH, on requests whose quality tier allows
  the VAE fast path (minimax_h3/vae_opt.py), a rank decodes its units of a wave in
  calls of several units, which moves rounding.
- Upstream PR or issue: none.
- Remove when: the H3 VAE's tiled decode schedules its units across clips.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
from collections.abc import Callable, Sequence

import torch


def install(vae) -> None:
    """Bind the flat unit schedule to a loaded MiniMax-H3 video VAE."""
    vae.decode_temporal = types.MethodType(flat_decode_temporal, vae)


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


def _deal(num: int, ranks: Sequence[int], world: int) -> tuple[int, ...]:
    """``num`` units dealt in turn over ``ranks``: each rank's count."""
    counts = [0] * world
    for k, rank in enumerate(ranks):
        counts[rank] = num // len(ranks) + int(k < num % len(ranks))
    return tuple(counts)


def plan_waves(
    num_units: int,
    tiles_per_clip: int,
    world: int,
    *,
    lead_rank: int | None = None,
    lead_units: int = 1,
) -> list[Wave]:
    """The gather waves of a flat decode: ``world * ceil(tiles_per_clip /
    world)`` units each (about a clip), dealt in turn over every rank; a tail
    shorter than one unit a rank joins the wave before it. With a
    ``lead_rank``, the first wave gives it ``lead_units`` units (at least one,
    at most a clip's share) and every other rank a clip's share: the rank that
    streams the mp4 starts its save after its first unit (minimax_h3/stream.py)."""
    if world < 2 or num_units < world:
        raise ValueError(f"{num_units} units cannot be dealt over {world} ranks")
    per_rank = math.ceil(tiles_per_clip / world)
    waves = []
    start = 0
    if lead_rank is not None:
        if not 0 <= lead_rank < world:
            raise ValueError(f"lead rank {lead_rank} outside {world} ranks")
        lead = min(max(int(lead_units), 1), per_rank)
        size = min(num_units, (world - 1) * per_rank + lead)
        # Every other rank keeps at least one unit of the wave.
        lead = max(1, min(lead, size - (world - 1)))
        others = [rank for rank in range(world) if rank != lead_rank]
        counts = list(_deal(size - lead, others, world))
        counts[lead_rank] = lead
        waves.append(Wave(0, size, tuple(counts)))
        start = size
    step = world * per_rank
    bounds = list(range(start, num_units, step)) + [num_units]
    regular = list(zip(bounds[:-1], bounds[1:]))
    if len(regular) > 1 and regular[-1][1] - regular[-1][0] < world:
        tail = regular.pop()
        regular[-1] = (regular[-1][0], tail[1])
    for lo, hi in regular:
        waves.append(Wave(lo, hi, _deal(hi - lo, range(world), world)))
    return waves


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bit pattern (NaN latents compare equal to themselves)."""
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return t.view(dtype[t.element_size()])


def run_flat_decode(
    vae,
    z: torch.Tensor,
    plan: UnitPlan,
    waves: Sequence[Wave],
    decode_temporal: Callable[[object, torch.Tensor], torch.Tensor],
    rank: int,
    all_gather: Callable[[torch.Tensor], Sequence[torch.Tensor]],
    *,
    batch: int = 1,
    after_first_unit: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Decode this rank's units wave by wave and run the stock decode on them.

    ``decode_temporal`` (the stock one) runs with ``_run_tile_tasks`` and
    ``_all_gather_tiled_results`` of this VAE answering each clip's tiles from
    the gathered units, so the tiled decode's slicing, assembly and blend are
    the stock ones. Each unit runs alone through ``vae.decode`` as in the stock
    tiled decode, and every rank's outputs come from equal-shape all-gathers,
    so the result is bit-identical to the stock path; a larger ``batch``
    decodes a rank's units of a wave in calls of up to that many
    (minimax_h3/vae_opt.py unit_calls), which moves only rounding. The tiles the
    stock code slices must equal the decoded units: shapes are checked at
    once, values on the device and read once after the decode.
    ``after_first_unit`` runs once, after this rank's first unit (or call) of
    the first wave.
    """
    results: dict[int, torch.Tensor] = {}
    template: list[torch.Tensor] = []
    mismatches: list[torch.Tensor] = []
    state: dict = {"wave": 0, "clip": 0, "tiles": None}
    count = plan.tiles_per_clip
    # Batched decode: (shape, dtype, device) of one unit's output, to pad a
    # wave in which this rank has no unit.
    unit_meta: list[tuple] = []

    def decode_wave_batched(index: int, wave: Wave, mine: list[int], hook):
        from sglang_tpu.multimodal_gen.minimax_h3.vae_opt import unit_calls

        width = max(wave.counts)
        # A lighter first wave (the output rank's, plan_waves) decodes its
        # first unit alone: the stream starts after it.
        alone = index == 0 and wave.counts[rank] < width
        latents = [plan.units[unit] for unit in mine]
        stacked = None
        for start, out in unit_calls(vae, latents, batch, first_alone=alone):
            if hook is not None:
                hook()
                hook = None
            if stacked is None and out.shape[0] == width:
                # One call holds the rank's whole wave: gather its output as is.
                stacked = out.unsqueeze(1)
                continue
            if stacked is None:
                stacked = out.new_empty((width, 1, *out.shape[1:]))
            stacked[start : start + out.shape[0]].copy_(out.unsqueeze(1))
        if hook is not None:
            hook()
        if stacked is None:
            if not unit_meta:
                raise RuntimeError(
                    f"MiniMax H3 flat decode: rank {rank} has no unit to pad wave {index}"
                )
            shape, dtype, device = unit_meta[0]
            return torch.zeros((width, *shape), dtype=dtype, device=device)
        unit_meta[:] = [(tuple(stacked.shape[1:]), stacked.dtype, stacked.device)]
        if len(mine) < width:
            stacked[len(mine) :].zero_()
        return stacked

    def decode_wave(index: int, wave: Wave) -> None:
        owners = wave.owners()
        mine = [wave.start + i for i, owner in enumerate(owners) if owner == rank]
        width = max(wave.counts)
        hook = after_first_unit if index == 0 else None
        if batch > 1:
            stacked = decode_wave_batched(index, wave, mine, hook)
            gathered = all_gather(stacked)
            del stacked
        else:
            local = []
            for unit in mine:
                local.append(vae.decode(plan.units[unit]))
                if hook is not None:
                    hook()
                    hook = None
            if hook is not None:
                hook()
            if local:
                template[:] = local[:1]
            if not template:
                raise RuntimeError(
                    f"MiniMax H3 flat decode: rank {rank} has no unit to pad wave {index}"
                )
            if len(local) == width:
                stacked = torch.stack(local, dim=0)
            else:
                stacked = template[0].new_empty((width, *template[0].shape))
                if local:
                    torch.stack(local, dim=0, out=stacked[: len(local)])
                stacked[len(local) :].zero_()
            del local
            gathered = all_gather(stacked)
        for src, tensors in enumerate(gathered):
            src_units = [
                wave.start + i for i, owner in enumerate(owners) if owner == src
            ]
            for k, unit in enumerate(src_units):
                results[unit] = tensors[k]

    def gather_through(stop: int) -> None:
        while state["wave"] < len(waves) and waves[state["wave"]].start < stop:
            index = state["wave"]
            state["wave"] += 1
            decode_wave(index, waves[index])

    def run_tile_tasks(tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch=1):
        clip = state["clip"]
        start = clip * count
        planned = plan.units[start : start + count]
        if (
            clip >= plan.num_clips
            or len(tiles) != count
            or any(t.shape != u.shape for t, u in zip(tiles, planned))
        ):
            raise RuntimeError(
                f"MiniMax H3 flat decode: clip {clip} has {len(tiles)} tiles of "
                f"{tuple(tiles[0].shape) if tiles else ()}; the plan has "
                f"{plan.num_clips} clips of {count} tiles of "
                f"{tuple(plan.units[0].shape)}"
            )
        # A read here would stall the host on the device at every clip.
        mismatches.append(
            torch.ne(_bits(torch.stack(list(tiles))), _bits(torch.stack(planned))).any()
        )
        gather_through(start + count)
        state["tiles"] = [results.pop(start + i) for i in range(count)]
        state["clip"] += 1
        return [state["tiles"][i] for i in tile_indices]

    def all_gather_tiled_results(tasks, num_tiles):
        tiles, state["tiles"] = state["tiles"], None
        return tiles

    names = ("_run_tile_tasks", "_all_gather_tiled_results")
    saved = {name: vars(vae).get(name) for name in names}
    vars(vae)["_run_tile_tasks"] = run_tile_tasks
    vars(vae)["_all_gather_tiled_results"] = all_gather_tiled_results
    try:
        output = decode_temporal(vae, z)
    finally:
        for name, previous in saved.items():
            if previous is None:
                vars(vae).pop(name, None)
            else:
                vars(vae)[name] = previous
    if state["clip"] != plan.num_clips or results:
        raise RuntimeError(
            f"MiniMax H3 flat decode ran {state['clip']} of {plan.num_clips} clips"
        )
    if bool(torch.stack(mismatches).any()):
        raise RuntimeError(
            "MiniMax H3 flat decode: the tiles the stock tiled decode sliced "
            "differ from the planned units"
        )
    return output


def flat_decode_temporal(vae, z, on_frames=None):
    """``decode_temporal`` of an installed VAE: the flat schedule where it
    applies (:func:`plan_units`), the stock decode otherwise."""
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
        get_tile_parallel_state,
    )

    rank, world = get_tile_parallel_state()
    plan = plan_units(vae, z, world)
    if plan is None:
        return type(vae).decode_temporal(vae, z, on_frames=on_frames)
    from sglang.multimodal_gen.runtime.distributed import (
        get_decode_parallel_group_coordinator,
    )
    from sglang_tpu.multimodal_gen.minimax_h3 import stream as minimax_h3_stream
    from sglang_tpu.multimodal_gen.minimax_h3.vae_opt import decode_batch_units

    group = get_decode_parallel_group_coordinator()
    batch = decode_batch_units(vae)
    output_rank = minimax_h3_stream.output_rank(group)
    writer = None
    if output_rank == rank and on_frames is None:
        # The output rank streams the mp4 from the frames decode_temporal finishes.
        writer = minimax_h3_stream.clip_writer(vae)
    waves = plan_waves(
        len(plan.units),
        plan.tiles_per_clip,
        world,
        lead_rank=minimax_h3_stream.lead_rank(group, output_rank),
        # The output rank's first unit alone, then one call.
        lead_units=1 + batch if batch > 1 else 1,
    )
    output = run_flat_decode(
        vae,
        z,
        plan,
        waves,
        functools.partial(
            type(vae).decode_temporal,
            on_frames=on_frames if writer is None else writer,
        ),
        rank,
        lambda tensor: group.all_gather(tensor, separate_tensors=True),
        after_first_unit=writer.start if writer is not None else None,
        batch=batch,
    )
    if writer is not None:
        writer.finish()
    return output
