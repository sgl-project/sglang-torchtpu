# SPDX-License-Identifier: Apache-2.0
"""The block stack as one torch op over the Ulysses group (torch_tpu).

``cpu_export_jax_op`` exports ``kernel.stack`` under a ``shard_map`` over a
1-D ``"sp"`` mesh whose position ``i`` is world rank ``i``
(``get_pallas_mesh``). Each process passes its local tensors: its row shard
of ``x``, ``onehot``, ``cos`` and ``sin`` (``P("sp")``) and its full copy of
the tables, the live length and the packed weights (``P()``, global ==
local). The live length is a ``[1]`` int32 operand, so every prompt length
of one padded row count shares one program. Nothing is donated; the exchange
buffers live inside the call.

The vouched variant (``vouch_margin``, :func:`local_vouched_stack`) also
takes the heads a step tries at a fixed max and returns the heads its own
peaks vouch for next; it checks its result on device and recomputes it with
the proven layers only when a tried head left the fixed-max bound.

A structured op (``structured``) also takes a static structure, the live
length whose loop structure its loops take (:func:`static_structure`; 0: the
generic walk). Each call's tiling and kernel options come from one
:func:`call_plan`, which the caller's static structure also reads, so the
two cannot disagree.
"""

# No `from __future__ import annotations`: cpu_export_jax_op reads the
# signature's jax.Array annotations to tell tensors from static arguments.

import dataclasses
import functools
import inspect
import math
import re
import types
from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import lax

from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel, pack
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

AXIS = "sp"
# The kernel's tiling bounds for padding: padded_rows picks the packed row
# count from these.
ROWS_TILING = tl.Tiling(sub_rows=640, stage_slots=24, block_kv_compute_online=1024)
# What the kernel runs with: those bounds plus the MLP tiling (mlp_rows 640,
# chunk_rows 80); stack() cuts them down to divide each row count
# (Tiling.fit). qkv_rows 704: with 24 staging slots a 768-row phase A tile
# does not fit VMEM.
STACK_TILING = dataclasses.replace(
    ROWS_TILING, qkv_rows=704, mlp_rows=640, chunk_rows=80
)
# The call's softmax options, pinned: the kernel runs a fixed-max softmax on
# exactly the layers its own fixed_max_layers proves from the packed q/k norm
# weights (a bound that holds for every input) and the online softmax
# elsewhere. No heads vouched by measured activations, no peaks.
STACK_KWARGS = types.MappingProxyType(
    {"fixed_heads": None, "return_peaks": False, "narrow_tail": False}
)
# The generic walk's (no static structure) phase B options: the structured
# calls' mask_scores and cast_first levers, which keep the bits, at any rows.
GENERIC_KWARGS = types.MappingProxyType({"mask_scores": True, "cast_first": True})
# Row counts a structured server pads to in place of padded_rows': 19,456
# rows at 2 devices take 2,432-row query tiles, not 512-row ones. At 8 devices
# the rule has no tiling for these four; its call at the next count it covers
# is 2-11% faster than the generic walk at them.
STRUCTURED_ROWS = {
    (2, 18944): 19456,
    (8, 8448): 8704,
    (8, 9856): 9984,
    (8, 14336): 14592,
    (8, 14848): 14976,
}
# The structured shapes (devices, rows a device) structured_tiling's rule does
# not give, with the tiling each was measured with. 2 x 19,200 rows run 4 x
# 9,600's 3,200-row query tiles and 640-row phase tiles with 2,048-key tiles.
STRUCTURED_TILINGS = {
    (16, 2432): STACK_TILING,
    (8, 4864): STACK_TILING,
    (4, 9600): STACK_TILING,
    (2, 19456): STACK_TILING,
    (2, 19200): dataclasses.replace(STACK_TILING, block_q=3200, key_tile=2048),
}
# The row counts the rule's tiling was timed at, by device count: 1-17% faster
# than the generic walk at each, 2.6x at 14,208. It applies at no other.
RULE_ROWS = {
    8: frozenset(
        {
            *(1792, 2048, 2304, 2560, 2688, 3072, 3584, 3840, 4096, 4352, 4992),
            *(5120, 5376, 5632, 5760, 6144, 6272, 6400, 6528, 6656, 7168, 7424),
            *(6912, 7296, 7680, 7936, 8064, 8704, 8832, 8960, 9216, 9600, 9728),
            *(9984, 10240, 10368, 10752, 11136, 11264, 11520, 12288, 12544),
            *(13056, 13440, 13824, 14208, 14592, 14976),
        }
    )
}
# The kernel levers of the structured calls (lever_applies says which calls
# take each). Each maps to kernel.stack's option of the same idea (see its
# docstring): lean_cut cut_kv_compute, split_items, epilogue_chunks
# epilogue_chunk, wide_kv kv_group 2, wide_kv_online kv_group (1, 2) (the two
# are exclusive), modulate_pieces, prefetch_down, uniform_adaln, zero_ahead,
# mask_scores, cast_first, step_tables, slab_modulate (with uniform_adaln
# only); sum_vouch: sum_bounds (the vouched op only). All but sum_vouch keep
# the bits.
LEVERS = frozenset(
    {
        "lean_cut",
        "split_items",
        "epilogue_chunks",
        "wide_kv",
        "wide_kv_online",
        "modulate_pieces",
        "prefetch_down",
        "uniform_adaln",
        "zero_ahead",
        "mask_scores",
        "sum_vouch",
        "cast_first",
        "step_tables",
        "slab_modulate",
    }
)
# Key grouping goes with a measured tiling, so no rule gives it: the shapes
# each flag was measured at.
KV_GROUP_SHAPES = {
    "wide_kv": frozenset({(16, 2432), (8, 4864), (2, 19456), (2, 19200)}),
    "wide_kv_online": frozenset(
        {
            (16, 2432),
            (8, 4864),
            (8, 4352),
            (8, 2048),
            (4, 9600),
            (2, 19456),
            (2, 19200),
        }
    ),
}
# sum_vouch: the margin (log2 units) inside kernel.sum_safe_heads' window a
# head's sums need to be tried at a fixed max the next step.
SUM_VOUCH_MARGIN = 8.0
# lean_cut's smallest sub-block: whole 256-key MXU passes.
CUT_KV_COMPUTE = 256
EPILOGUE_CHUNK = 64
KV_GROUP = 2
# Scoped VMEM (bytes) tiling overrides leave free by kernel.scoped_vmem, which
# is an estimate.
OVERRIDE_VMEM_MARGIN = 2**20
# A structured call's static structure is the first live length of the step
# that holds the call's live length, and one program serves the step. 128 rows
# (query tiles start on multiples of 128) at the STRUCTURED_TILINGS shapes; at
# the rule's rows structure_step's, at most 512: each step's first request
# compiles for 25-40 s, while the generic walk compiles once a row count. The
# padding rows and keys a step of 512 adds cost up to 1.1% of a call, one of
# 1,024 up to 3.3%.
STRUCTURE_STEP = 128
MAX_STRUCTURE_STEP = 512


# Tiling bounds a structured call's overrides may set (parse_tiling).
TILING_FIELDS = frozenset(
    {
        "block_q",
        "split_q_tiles",
        "key_tile",
        "block_kv",
        "block_kv_compute",
        "block_kv_compute_online",
        "qkv_rows",
        "mlp_rows",
        "sub_rows",
        "chunk_rows",
        "epilogue_rows",
        "stage_slots",
    }
)


def parse_tiling(text: str | None) -> tuple:
    """Tiling bounds written as ``name=value`` items joined by ``+``, ``,`` or
    spaces (e.g. ``"block_q=3840+key_tile=0"``): sorted (field, value) pairs
    (hashable), () for none.

    Raises:
      ValueError: On a field outside ``TILING_FIELDS`` or a value that is not
        a whole number (split_q_tiles: 0 or 1).
    """
    pairs = {}
    for item in re.split(r"[,+\s]+", (text or "").strip()):
        if not item:
            continue
        name, sep, value = item.partition("=")
        if not sep or name not in TILING_FIELDS or not value.isdigit():
            raise ValueError(
                f"tiling bound {item!r}: takes name=<whole number>, name one of"
                f" {', '.join(sorted(TILING_FIELDS))}"
            )
        pairs[name] = bool(int(value)) if name == "split_q_tiles" else int(value)
    return tuple(sorted(pairs.items()))


def _rule_tiling(
    devices: int, rows: int, tiling: tl.Tiling, config: ref.Config, group: int
) -> tl.Tiling | None:
    """The rule's tiling at ``rows`` a device: the fewest query tiles a device
    that fit VMEM over whole 1,024 / 512-key sub-blocks, with (measured)
    3,072-key tiles under query tiles past 5,376 rows where they fit, else
    2,048."""
    for tiles in (1, 2, 3):
        if rows % (128 * tiles):
            continue
        block_q = rows // tiles
        for key_tile in (3072, 2048) if block_q > 5376 else (2048,):
            own = dataclasses.replace(
                tiling,
                block_q=block_q,
                key_tile=key_tile,
                block_kv_compute=1024,
                block_kv_compute_online=512,
            )
            fitted = own.fit(config, rows, devices)
            if _whole_sub_blocks(own, fitted) and (
                kernel.scoped_vmem(config, fitted, group)
                <= fitted.vmem_limit_bytes - kernel.SCOPED_VMEM_RESERVED
            ):
                return own
    return None


def _whole_sub_blocks(tiling: tl.Tiling, fitted: tl.Tiling) -> bool:
    """Whether ``fitted`` (``tiling`` fitted) keeps its key sub-blocks."""
    computes = (tiling.block_kv_compute, tiling.block_kv_compute_online)
    return all(fitted.block_kv % compute == 0 for compute in computes)


def structured_tiling(
    devices: int,
    rows: int,
    tiling: tl.Tiling = STACK_TILING,
    overrides=(),
    config: ref.Config | None = None,
) -> tl.Tiling | None:
    """The tiling of a structured call (a nonzero static structure) at
    ``rows`` a device, or None: the generic walk only.

    ``STRUCTURED_TILINGS``' or, at ``RULE_ROWS``, the rule's, with
    ``overrides`` (``parse_tiling``'s pairs) unless the call would then be
    over VMEM (``OVERRIDE_VMEM_MARGIN``) or, at the rule's rows, lose its
    query tiles or whole key sub-blocks.
    """
    config = config or ref.Config()
    group = pack.tile_widths(config)["qkv_heads"]
    own = STRUCTURED_TILINGS.get((devices, rows))
    ruled = own is None and rows in RULE_ROWS.get(devices, ())
    if ruled:
        own = _rule_tiling(devices, rows, tiling, config, group)
    if own is None or not overrides:
        return own
    asked = dataclasses.replace(own, **dict(overrides))
    before, after = (each.fit(config, rows, devices) for each in (own, asked))
    if ruled and not (
        after.block_q == before.block_q and _whole_sub_blocks(asked, after)
    ):
        return own
    # No test compiles a user's bounds: they leave a margin or take no more
    # than the tiles they replace.
    limit = after.vmem_limit_bytes - kernel.SCOPED_VMEM_RESERVED
    room = max(limit - OVERRIDE_VMEM_MARGIN, kernel.scoped_vmem(config, before, group))
    return asked if kernel.scoped_vmem(config, after, group) <= room else own


def structure_step(devices: int, rows: int) -> int:
    """The live lengths one structured program serves at ``rows`` a device: at
    the rule's rows the largest power of two up to 1/64 of the packed rows,
    from STRUCTURE_STEP to MAX_STRUCTURE_STEP."""
    if (devices, rows) in STRUCTURED_TILINGS:
        return STRUCTURE_STEP
    step = STRUCTURE_STEP
    while step < MAX_STRUCTURE_STEP and 128 * step <= rows * devices:
        step *= 2
    return step


def structure_span(used: int, step: int, fitted: tl.Tiling) -> tuple[int, int]:
    """The first and last live length of the ``step``-row step that holds
    ``used``, within ``used``'s query tile and key tile (which the packed rows
    are whole numbers of, in the dense walk: query tiles)."""
    tiles = (step, fitted.block_q, fitted.block_kv)
    return (
        max((used - 1) // tile * tile for tile in tiles) + 1,
        min(((used - 1) // tile + 1) * tile for tile in tiles),
    )


def structured_rows(devices: int) -> list[int]:
    """The rows a device whose calls may take a static structure."""
    table = {rows for count, rows in STRUCTURED_TILINGS if count == devices}
    return sorted(table | set(RULE_ROWS.get(devices, ())))


def leaves_query_tile(
    used: int,
    devices: int,
    rows: int,
    config: ref.Config,
    overrides=(),
    tiling: tl.Tiling = STACK_TILING,
) -> bool:
    """Whether a structured call at ``rows`` a device would have a query tile
    of padding alone for ``used`` live rows, at a device count the rule
    covers. Such a call is not the dense walk: measured 1.2x to 3.2x the
    generic walk's time."""
    if devices not in RULE_ROWS:
        return False
    own = structured_tiling(devices, rows, tiling, overrides, config)
    if own is None:
        return False
    return rows * devices - used >= own.fit(config, rows, devices).block_q


def lever_applies(lever: str, devices: int, rows: int, fitted: tl.Tiling) -> bool:
    """Whether a structured call at ``rows`` a device takes ``lever``;
    ``fitted``: the call's tiling, fitted to the rows."""
    if lever in KV_GROUP_SHAPES:
        return (devices, rows) in KV_GROUP_SHAPES[lever]
    if lever == "epilogue_chunks":
        # A row tile of whole chunks already runs its epilogue in them.
        return fitted.qkv_rows % EPILOGUE_CHUNK != 0
    if lever == "prefetch_down":
        # stack_kwargs turns the prefetch off at 4 devices only.
        return devices == 4
    return True


def modulate_pieces(
    devices: int, rows: int, tiling: tl.Tiling | None = None, config=None
) -> int:
    """kernel.stack's modulate_pieces for a structured call at ``rows`` a
    device: one piece a chunk of its phase A row tile (``tiling``: the call's,
    default the structured call's), at most one a head group step."""
    config = config or ref.Config()
    tiling = tiling or call_tiling(devices, rows, 1, config=config)
    tiling = tiling.fit(config, rows, devices)
    chunks = tiling.qkv_rows // tiling.chunk_rows
    groups = config.heads // pack.tile_widths(config)["qkv_heads"]
    return max(p for p in range(1, min(chunks, groups) + 1) if chunks % p == 0)


def check_levers(levers) -> None:
    """Refuses lever sets no call takes: wide_kv and wide_kv_online are
    exclusive (each sets the call's key groups), and every lever is one of
    ``LEVERS``.

    Raises:
      ValueError: If ``levers`` holds both, or an unknown lever.
    """
    unknown = set(levers) - LEVERS
    if unknown:
        raise ValueError(
            f"MiniMax H3 megakernel levers {sorted(unknown)} are not among"
            f" {sorted(LEVERS)}"
        )
    if {"wide_kv", "wide_kv_online"} <= set(levers):
        raise ValueError(
            "MiniMax H3 megakernel levers wide_kv and wide_kv_online are"
            " exclusive (each sets the key groups)"
        )


def effective_levers(levers, vouched: bool) -> frozenset:
    """``levers`` without the ones that would change nothing: sum_vouch
    outside the vouched op (its sums certify only the vouched op's tried
    heads) and slab_modulate without uniform_adaln (it modulates uniform
    tiles only)."""
    levers = set(levers)
    if not vouched:
        levers.discard("sum_vouch")
    if "uniform_adaln" not in levers:
        levers.discard("slab_modulate")
    return frozenset(levers)


def stack_kwargs(
    devices: int,
    structure: int | None = None,
    rows: int | None = None,
    levers=frozenset(),
    tiling: tl.Tiling | None = None,
    config=None,
) -> Mapping:
    """The call's kernel options; ``structure`` for a structured op: the
    static live length whose loop structure the loops take (0: none, the
    generic walk). A structured op also passes narrow_tail, which only a
    static structure shapes, and at 4 devices turns off the phase C
    down-weight prefetch (VMEM headroom at 9,600 rows a device; the same
    bits). And each of ``levers`` that ``lever_applies`` to the call;
    ``tiling`` and ``config``: the call's."""
    check_levers(levers)
    if structure is None:
        return types.MappingProxyType(dict(STACK_KWARGS, **GENERIC_KWARGS))
    kwargs = dict(STACK_KWARGS, narrow_tail=True, static_structure=structure or None)
    if not structure:
        kwargs.update(GENERIC_KWARGS)
    if devices == 4:
        kwargs["prefetch_down"] = False
    # Only a static structure's calls (the generic walk keeps its program).
    if not structure or rows is None:
        return kwargs
    config = config or ref.Config()
    tiling = tiling or call_tiling(devices, rows, structure, config=config)
    fitted = tiling.fit(config, rows, devices)
    step = structure_step(devices, rows)
    if step > STRUCTURE_STEP:
        first, last = structure_span(structure, step, fitted)
        kwargs["structure_rows"] = last - first + 1
    on = {lever for lever in levers if lever_applies(lever, devices, rows, fitted)}
    if "lean_cut" in on:
        kwargs["cut_kv_compute"] = CUT_KV_COMPUTE
    if "split_items" in on:
        kwargs["split_items"] = True
    if "epilogue_chunks" in on:
        kwargs["epilogue_chunk"] = EPILOGUE_CHUNK
    if "wide_kv" in on:
        kwargs["kv_group"] = KV_GROUP
    elif "wide_kv_online" in on:
        kwargs["kv_group"] = (1, KV_GROUP)
    if "modulate_pieces" in on:
        kwargs["modulate_pieces"] = modulate_pieces(devices, rows, tiling, config)
    if "prefetch_down" in on:
        kwargs["prefetch_down"] = True
    if "uniform_adaln" in on:
        kwargs["uniform_adaln"] = True
    if "zero_ahead" in on:
        kwargs["zero_ahead"] = True
    if "mask_scores" in on:
        kwargs["mask_scores"] = True
    if "sum_vouch" in on:
        kwargs["sum_bounds"] = True
    if "cast_first" in on:
        kwargs["cast_first"] = True
    if "step_tables" in on:
        kwargs["step_tables"] = True
    if "slab_modulate" in on:
        kwargs["slab_modulate"] = True
    return kwargs


def call_tiling(
    devices: int,
    rows: int,
    structure: int | None,
    tiling: tl.Tiling = STACK_TILING,
    overrides=(),
    span_q_tiles: bool = False,
    config: ref.Config | None = None,
) -> tl.Tiling:
    """The tiling of one call at ``rows`` a device: a structured call's
    (``structured_tiling``, with the overrides), else ``tiling``. The
    overrides tune the structured shapes they were measured at; the generic
    walk (structure 0 or None) keeps the default tiling, with query tiles of
    several devices' rows only under ``span_q_tiles``, which changes
    rounding.

    Raises:
      ValueError: On a structure at rows no structured call takes.
    """
    if not structure:
        if span_q_tiles:
            return dataclasses.replace(tiling, span_q_tiles=True)
        return tiling
    own = structured_tiling(devices, rows, tiling, overrides, config)
    if own is None:
        raise ValueError(
            f"MiniMax H3 megakernel has no structured tiling for {rows} rows a"
            f" device on {devices} devices"
        )
    return own


@dataclasses.dataclass(frozen=True)
class CallPlan:
    """One call: its tiling bounds (``tl.Tiling``, before ``fit``) and its
    ``kernel.stack`` options."""

    tiling: tl.Tiling
    options: Mapping


def call_plan(
    devices: int,
    rows: int,
    structure: int | None,
    levers=frozenset(),
    overrides=(),
    config=None,
    tiling: tl.Tiling = STACK_TILING,
    span_q_tiles: bool = False,
) -> CallPlan:
    """The call at ``rows`` a device with static structure ``structure``
    (``stack_kwargs``): its tiling from ``call_tiling`` and its options from
    ``stack_kwargs``, the plan of the op's programs and of
    :func:`static_structure`."""
    tiling_ = call_tiling(
        devices, rows, structure, tiling, overrides, span_q_tiles, config
    )
    options = stack_kwargs(
        devices, structure, rows=rows, levers=levers, tiling=tiling_, config=config
    )
    return CallPlan(tiling_, types.MappingProxyType(dict(options)))


def static_structure(
    used: int,
    devices: int,
    rows: int,
    config,
    levers=frozenset(),
    overrides=(),
    tiling: tl.Tiling = STACK_TILING,
) -> int:
    """The static structure a structured op's call over ``rows`` a device
    passes for ``used`` live rows: the first live length whose
    ``kernel.loop_structure`` under the structured call's plan
    (:func:`call_plan`: its tiling and lean cut) is ``used``'s, so one program
    serves every live length of the structure (the live length itself stays
    a traced operand, the masks).

    0, the generic walk, where the kernel takes no static structure: rows
    ``structured_tiling`` has no tiling for, padding :func:`leaves_query_tile`
    refuses, or a key tile that does not divide the rows (``kernel.stack``
    runs one only in the dense walk) with a structure that leaves a query tile
    of padding.
    """
    if structured_tiling(devices, rows, tiling, overrides, config) is None:
        return 0
    total = rows * devices
    if not 0 < used <= total:
        raise ValueError(f"static_structure takes 0 < used <= {total}; got {used}")
    if leaves_query_tile(used, devices, rows, config, overrides, tiling):
        return 0
    plan = call_plan(devices, rows, total, levers, overrides, config, tiling)
    fitted = plan.tiling.fit(config, rows, devices)
    step = structure_step(devices, rows)
    if step > STRUCTURE_STEP:
        # The rule's rows: the dense walk only (leaves_query_tile).
        return structure_span(used, step, fitted)[0]
    cut = plan.options.get("cut_kv_compute", 0)

    def structure(value: int) -> tuple[int, ...]:
        return kernel.loop_structure(
            value, rows, devices, config, plan.tiling, cut_kv_compute=cut
        )

    # A structure holds an interval of live lengths within one 128-row step:
    # bisect the step for its first.
    want = structure(used)
    first, last = (used - 1) // STRUCTURE_STEP * STRUCTURE_STEP + 1, used
    while first < last:
        middle = (first + last) // 2
        if structure(middle) == want:
            last = middle
        else:
            first = middle + 1
    if total % fitted.block_kv and total - first >= fitted.block_q:
        return 0
    return first


def check_structured(
    config: ref.Config,
    devices: int,
    tiling: tl.Tiling = STACK_TILING,
    levers=frozenset(),
    overrides=(),
) -> None:
    """Runs ``kernel.check_options`` on the structured call at each of
    ``structured_rows`` (:func:`call_plan` with the ``overrides`` and
    ``levers``): a bound the kernel refuses fails here, at
    registration, rather than at a request's first call after the blocks
    were packed.

    Raises:
      ValueError: If a structured shape's tiling or options do not fit.
    """
    group = pack.tile_widths(config)["qkv_heads"]
    checked = (
        "cut_kv_compute",
        "epilogue_chunk",
        "modulate_pieces",
        "kv_group",
        "step_tables",
    )
    for rows in structured_rows(devices):
        try:
            if structured_tiling(devices, rows, tiling, overrides, config) is None:
                continue
            # Any nonzero structure: the structured tiling and levers.
            plan = call_plan(
                devices, rows, rows * devices, levers, overrides, config, tiling
            )
            kernel.check_options(
                config,
                plan.tiling,
                rows,
                devices,
                group,
                **{key: plan.options[key] for key in checked if key in plan.options},
            )
        except ValueError as error:
            raise ValueError(f"{rows} rows a device: {error}") from error


def local_stack(
    x,
    onehot,
    cos,
    sin,
    tables,
    used,
    *weights,
    config: ref.Config,
    tiling: tl.Tiling,
    axis: str | None,
    interpret=False,
    options: Mapping = STACK_KWARGS,
):
    """One device's call: ``used`` is a ``[1]`` int32 array (traced),
    ``weights`` in ``pack.WEIGHT_ORDER``, ``options`` from ``stack_kwargs``."""
    return kernel.stack(
        x,
        dict(zip(pack.WEIGHT_ORDER, weights)),
        tables,
        onehot,
        cos,
        sin,
        used[0],
        config=config,
        tiling=tiling,
        axis=axis,
        interpret=interpret,
        **options,
    )


def _check_sum_vouch_margin(margin: float) -> float:
    """A finite, non-negative ``sum_vouch`` margin (log2 units), ``-0.0`` as ``0.0``."""
    value = float(margin)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"sum_vouch_margin must be a finite number >= 0; got {margin!r}"
        )
    return 0.0 if value == 0.0 else value


def local_vouched_stack(
    x,
    onehot,
    cos,
    sin,
    tables,
    used,
    vouch,
    tally,
    *weights,
    config: ref.Config,
    tiling: tl.Tiling,
    axis: str | None,
    margin: float,
    interpret=False,
    options: Mapping = STACK_KWARGS,
    sum_vouch_margin: float = SUM_VOUCH_MARGIN,
):
    """One device's call of a step that also tries ``vouch``'s heads at a
    fixed max: ``local_stack``'s kernel call (``options``), with
    ``fixed_heads`` and the kernel's peaks, in a loop that runs it at most
    twice.

    The kernel records, for every head of the layers the norm weights leave
    online, the largest squared norms of the bf16 q and k rows its phase B
    multiplies; by Cauchy-Schwarz no score of the head exceeds the root of
    their product, the largest over every device (``kernel.layer_bounds``).
    A fixed-max softmax is the softmax up to rounding while every score
    stays within ``kernel._FIXED_BOUND`` (``kernel.safe_heads``, the check
    ``stack`` asks of a caller's ``fixed_heads``). The first attempt runs
    the tried heads at a fixed max; if its own peaks leave any of them
    outside the bound, its result is dropped and the second attempt runs the
    proven layers only, the call ``local_stack`` makes, on the same rows.
    Both attempts run the one compiled kernel: the heads reach it as scalar
    flags.

    Args:
      vouch: ``[L, heads]`` int32, nonzero for each head to try at a fixed
        max (the caller's previous step's ``next`` output, zeros on a
        request's first step); heads of norm-proven layers are ignored, and
        so is any head a device was not given (the devices try the heads all
        of them were given, as the kernel's head order needs).
      tally: ``[2]`` int32, the request's recomputed steps and tried heads
        so far.
      margin: The factor on this step's bounds a head needs to be tried at
        the next step: ``kernel.safe_heads(peaks, margin)``.
      options: The kernel options of both attempts besides those two, from
        ``stack_kwargs`` (the structured op's under the static-structure
        option).

    Returns:
      ``[T_l, H]`` bf16 rows (the accepted attempt's), ``[L, heads]`` int32
      ``next`` (1: the heads this step's accepted peaks vouch for, outside
      the norm-proven layers) and ``tally`` plus this step's (1 if it was
      recomputed, the heads its accepted attempt ran at a fixed max).
    """
    named = dict(zip(pack.WEIGHT_ORDER, weights))
    unproven = ~kernel.fixed_max_layers(named, config)[:, None]
    tried = ((vouch != 0) & unproven).astype(jnp.int32)
    if axis is not None:
        tried = lax.pmin(tried, axis)
    tried = tried != 0
    options = dict(options, return_peaks=True)
    # sum_vouch (options' sum_bounds): the peaks are the heads' fixed-max row
    # sums; a head is inside while they stay in kernel.sum_safe_heads' window,
    # and tried next while they stay sum_vouch_margin inside it.
    sum_margin = _check_sum_vouch_margin(sum_vouch_margin)
    sums = bool(options.get("sum_bounds"))

    def safe(peaks, next_step=False):
        if sums:
            return kernel.sum_safe_heads(peaks, sum_margin if next_step else 0.0)
        return kernel.safe_heads(peaks, margin if next_step else 1.0)

    def attempt(carry):
        index = carry[0]
        fixed = tried & (index == 0)
        out, peaks = kernel.stack(
            x,
            named,
            tables,
            onehot,
            cos,
            sin,
            used[0],
            config=config,
            tiling=tiling,
            axis=axis,
            interpret=interpret,
            **dict(options, fixed_heads=fixed),
        )
        # Row 0 holds each head's (lane's) peaks; the bound takes them over
        # every device's rows.
        peaks = peaks[:, :, :1]
        if axis is not None:
            peaks = lax.pmax(peaks, axis)
        inside = safe(peaks)[:, : config.heads]
        return index + 1, out, peaks, jnp.all(inside | ~fixed)

    layers = tables.shape[0]
    start = (
        jnp.int32(0),
        jnp.zeros_like(x),
        jnp.zeros((layers, 2, 1, kernel.TABLE_LANES), jnp.float32),
        jnp.bool_(False),
    )
    attempts, out, peaks, _ = lax.while_loop(lambda c: ~c[3], attempt, start)
    redone = attempts - 1
    vouched = safe(peaks, next_step=True)[:, : config.heads] & unproven
    ran = jnp.where(redone == 0, tried.sum(dtype=jnp.int32), 0)
    step = jnp.stack((redone, ran)).astype(jnp.int32)
    return out, vouched.astype(jnp.int32), tally + step


def partition_specs():
    """(input specs, output spec): rows split over ``AXIS`` for ``x``,
    ``onehot``, ``cos`` and ``sin``; the rest replicated."""
    from jax.sharding import PartitionSpec as P

    rows, replicated = P(AXIS), P()
    return (rows,) * 4 + (replicated,) * (2 + len(pack.WEIGHT_ORDER)), rows


def vouched_partition_specs():
    """(input specs, output specs) of the vouched op: ``partition_specs``'s,
    the heads to try and the tally replicated after the live length; the
    rows, then the vouched heads and the tally, replicated."""
    from jax.sharding import PartitionSpec as P

    rows, replicated = P(AXIS), P()
    return (
        (rows,) * 4 + (replicated,) * (4 + len(pack.WEIGHT_ORDER)),
        (rows, replicated, replicated),
    )


def sharded_stack(
    mesh,
    config: ref.Config,
    tiling: tl.Tiling,
    interpret=False,
    options: Mapping = STACK_KWARGS,
):
    """``local_stack`` under ``shard_map`` over ``mesh``'s ``"sp"`` axis."""
    in_specs, out_spec = partition_specs()
    return jax.shard_map(
        functools.partial(
            local_stack,
            config=config,
            tiling=tiling,
            axis=AXIS,
            interpret=interpret,
            options=options,
        ),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_spec,
        check_vma=False,
    )


def sharded_vouched_stack(
    mesh,
    config: ref.Config,
    tiling: tl.Tiling,
    margin: float,
    interpret=False,
    options: Mapping = STACK_KWARGS,
    sum_vouch_margin: float = SUM_VOUCH_MARGIN,
):
    """``local_vouched_stack`` under ``shard_map`` over ``mesh``'s ``"sp"``
    axis."""
    in_specs, out_specs = vouched_partition_specs()
    return jax.shard_map(
        functools.partial(
            local_vouched_stack,
            config=config,
            tiling=tiling,
            axis=AXIS,
            margin=margin,
            interpret=interpret,
            options=options,
            sum_vouch_margin=sum_vouch_margin,
        ),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )


def op_name(
    config: ref.Config,
    devices: int,
    structured: bool = False,
    vouched: bool = False,
    levers=frozenset(),
    tiled: bool = False,
    span_q_tiles: bool = False,
    trace: int = 0,
    sum_vouch_margin: float = SUM_VOUCH_MARGIN,
) -> str:
    sum_margin = _check_sum_vouch_margin(sum_vouch_margin)
    name = f"sglang_tpu_pallas::minimax_h3_stack_sp{devices}_L{config.layers}"
    name += ("_vouch" if vouched else "") + ("_structured" if structured else "")
    name += "".join(f"_{lever}" for lever in sorted(levers))
    if sum_margin != SUM_VOUCH_MARGIN:
        tag = f"{sum_margin!r}".replace(".", "d").replace("+", "p").replace("-", "m")
        name += f"_svm{tag}"
    name += ("_tiled" if tiled else "") + ("_span_q" if span_q_tiles else "")
    return name + (f"_trace{trace}" if trace else "")


def traced(options: Mapping, trace: int = 0) -> Mapping:
    """``options`` with kernel.stack's xprof trace regions at ``trace``
    (profiling only; 0 leaves them, and so the program, unchanged)."""
    return dict(options, trace=trace) if trace else options


# The op's tensor arguments, in order; the vouched op takes the tried heads and
# the tally after the live length; a structured op takes the static structure
# (an int, one program per value) last.
_TENSORS = ("x", "onehot", "cos", "sin", "tables", "used")
_VOUCH_TENSORS = ("vouch", "tally")


def _op_signature(vouched: bool, structured: bool) -> inspect.Signature:
    """The exported function's signature: cpu_export_jax_op tells tensors from
    static arguments by its annotations."""
    names = _TENSORS + (_VOUCH_TENSORS if vouched else ()) + pack.WEIGHT_ORDER
    params = [
        inspect.Parameter(
            name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
        )
        for name in names
    ]
    if structured:
        params.append(
            inspect.Parameter(
                "structure", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=int
            )
        )
    returns = tuple[jax.Array, jax.Array, jax.Array] if vouched else jax.Array
    return inspect.Signature(params, return_annotation=returns)


def stack_function(
    mesh,
    config: ref.Config,
    devices: int,
    tiling: tl.Tiling = STACK_TILING,
    margin: float | None = None,
    structured: bool = False,
    levers=frozenset(),
    overrides=(),
    span_q_tiles: bool = False,
    trace: int = 0,
    sum_vouch_margin: float = SUM_VOUCH_MARGIN,
):
    """The op's JAX function over ``mesh``: one ``sharded_stack`` program (or
    ``sharded_vouched_stack`` with ``margin``) per row count, and with
    ``structured`` per static structure (its last, static argument); each
    call's tiling and options from :func:`call_plan`."""

    @functools.lru_cache(maxsize=None)
    def program(structure, rows):
        plan = call_plan(
            devices, rows, structure, levers, overrides, config, tiling, span_q_tiles
        )
        options = traced(plan.options, trace)
        if margin is None:
            return sharded_stack(mesh, config, plan.tiling, options=options)
        return sharded_vouched_stack(
            mesh,
            config,
            plan.tiling,
            margin,
            options=options,
            sum_vouch_margin=sum_vouch_margin,
        )

    def stack(*args):
        structure = args[-1] if structured else None
        tensors = args[:-1] if structured else args
        return program(structure, tensors[0].shape[0] // devices)(*tensors)

    stack.__signature__ = _op_signature(margin is not None, structured)
    return stack


def build_stack_op(
    config: ref.Config,
    devices: int,
    tiling: tl.Tiling = STACK_TILING,
    mesh=None,
    structured: bool = False,
    vouch_margin: float | None = None,
    levers=frozenset(),
    tiling_overrides=(),
    span_q_tiles: bool = False,
    trace: int = 0,
    sum_vouch_margin: float = SUM_VOUCH_MARGIN,
):
    """Register the torch op; call on every rank, after distributed init.

    ``mesh`` defaults to the world's Pallas mesh (rank ``i`` at position
    ``i``). ``structured`` (the static-structure option): the op takes the
    static structure as a last, static int argument (``stack_kwargs``), one
    program per value. With ``vouch_margin`` the op is the vouched variant
    (``local_vouched_stack``): it takes the heads to try and the tally after
    the live length and returns the rows, the vouched heads and the tally.
    ``levers``: the kernel levers of the structured calls (of ``LEVERS``,
    ``effective_levers``); ``tiling_overrides``: their tiling bounds
    (``parse_tiling``). ``span_q_tiles``: the generic walk's calls may take
    query tiles of several devices' rows (``call_tiling``). ``trace``: the
    kernel's xprof trace regions (``kernel.stack``'s ``trace``; profiling
    only).
    """
    # At registration (server start), before any call is traced.
    check_levers(levers)
    sum_vouch_margin = _check_sum_vouch_margin(sum_vouch_margin)
    vouched = vouch_margin is not None
    levers = effective_levers(levers, vouched) if structured else frozenset()
    overrides = tuple(tiling_overrides) if structured else ()
    if structured:
        check_structured(config, devices, tiling, levers, overrides)
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    if mesh is None:
        import torch

        mesh = torch.tpu.pallas.get_pallas_mesh((AXIS,), (devices,))
    in_specs, out_specs = vouched_partition_specs() if vouched else partition_specs()
    return cpu_export_jax_op(
        op_name(
            config,
            devices,
            structured=structured,
            vouched=vouched,
            levers=levers,
            tiled=bool(overrides),
            span_q_tiles=span_q_tiles,
            trace=trace,
            sum_vouch_margin=sum_vouch_margin,
        ),
        stack_function(
            mesh,
            config,
            devices,
            tiling,
            vouch_margin,
            structured=structured,
            levers=levers,
            overrides=overrides,
            span_q_tiles=span_q_tiles,
            trace=trace,
            sum_vouch_margin=sum_vouch_margin,
        ),
        mesh=mesh,
        # The static structure is a static argument: no partition.
        input_partition_specs=(*in_specs, None) if structured else in_specs,
        output_partition_specs=out_specs if vouched else (out_specs,),
    )
