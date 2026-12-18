# SPDX-License-Identifier: Apache-2.0
"""Derive SGLANG_TPU_PP_WIRE_TILES from the stages' captured forward modules.

Run both steps in the serving image. Step 2 runs on a host without TPU chips,
loads serving's libtpu (the same TPU_LIBRARY_PATH) and exports the
LIBTPU_INIT_ARGS and XLA_FLAGS the capture recorded (on a chip host these
include the flag JAX's import appends there): those decide the layouts it
reads, and the tool refuses a capture whose sidecars record another libtpu
fingerprint or other flags, printing the values to export::

    # 1. Start the server with the table off and the capture on, into a fresh
    #    directory; stop it once warmup is done. Each stage writes
    #    <dir>/stage<k>/rows<r>-*.mlir/.json and, once the stage hand-off is
    #    built, <dir>/stage<k>/launch.json.
    SGLANG_TPU_PP_WIRE_TILES_CAPTURE=<dir> python -m sglang.launch_server ...
    # 2. Derive the table on a host without TPU chips, with the recorded
    #    LIBTPU_INIT_ARGS and XLA_FLAGS exported.
    python -m sglang_tpu.tools.derive_pp_wire_tiles <dir> --topology tpu7x:2x2x1 \\
        [--out report.json]

It prints ``compiler=<compiler tag>;<rows>:<order>,...`` and writes a JSON
report of every module's reading and every row count left off, and why. The
sidecars of one server share a config digest (model and draft configs,
resolved server arguments without host- and launch-specific ones, PP and TP
sizes, widths, dtypes and compile buckets; ``pp_wire.capture_config_digest``);
every stage
must be captured and the stages' layer ranges must partition the model. The
digest also covers the process's TPU compile-cache key (kernel sources and
every env knob they read), so equal digests mean equal programs. A directory
holds one launch's capture: the server refuses to start into a directory
with another launch's modules, every stage writes a launch record naming
its launch's writers once the buffered hand-off is built, and the tool
refuses a directory whose records or sidecars mix launches. Capture with
one data-parallel replica (or one directory per replica): replicas are
separate launches, so a shared directory refuses to start. A lockstep
hand-off capture has no such guard and can mix launches; it gives a report
only.

The report is diagnostic only, with no table, when the replay would not
compile as serving does or serving would refuse the table: the model does not
opt in (``pp_wire_tiles``); TP > 1 (modules compile for one chip, without the
tensor-parallel partition); serving set TORCH_TPU_INTERNAL_XLA_OPTIONS, which
the replay does not apply; the capture ran with the lockstep hand-off, which
refuses a wire table; serving compiled each forward for more than one
partition and the replay cannot stand for it (see below); the transfer width
is one serving refuses
(``pp_wire.wire_width_refusal``); or the capture's chip kind differs from the
``--topology`` chips. A module that fails to compile leaves its row count off
with the error.

torch_tpu compiles each forward for WORLD_SIZE partitions with SPMD
partitioning on, while the replay compiles for one chip. With TP 1, and no
module carrying a sharding annotation other than replicated (a maximal one
places a value on one device, and SPMD may broadcast it, which the replay
never sees), any Shardy construct or mesh with device ids, a collective
(all-reduce, all-gather, reduce-scatter, all-to-all, collective-permute or
-broadcast, or their async halves), or a partition or replica id (zero in
the replay), the partitioner has nothing to split or exchange: every
partition runs the same per-device program, which the one-chip replay
compiles. Otherwise the report is diagnostic only and names the count and
the reason (TP > 1, or what the module carries).

Method:

1. Compile. Each captured module compiles deviceless for one chip of the
   topology with this process's libtpu: a placeholder with the module's
   signature is lowered for that chip, and the captured module replaces its
   StableHLO before compiling (``compile_deviceless``). Serving's compile
   interface is replayed from the sidecar: donated arguments (the KV pool)
   alias their outputs, and every layout serving gives (an explicit row-major
   one included; only ``[]`` is free) constrains its argument; the compiled
   parameters are checked to carry it. torch_tpu's own compile options
   (SERVING_COMPILER_OPTIONS: excess precision off unless XLA_FLAGS sets it,
   VMEM scavenging SAFE_IFF_KERNEL_REQUIRED) are passed too, and the report
   lists those replayed and those not. A row count whose stream arguments
   (received hidden state and residual) serving binds in a non-default layout
   is left off. Modules with the same
   text and interface (the middle stages) compile once.
2. Read the optimized HLO at the stage boundary, for the [rows, width]
   float32 activation the sidecar points at, along the chain of ops that
   carry that value unchanged: get-tuple-element, bitcast, copies (also to
   another memory space), transposes, async ``-done`` halves, SparseCore
   data-format calls, and fusions whose root is a copy, transpose or bitcast
   of a parameter (``_step``). Other operands of an op that computes (a dot,
   a reduction, a fusion with a compute root) are other values and are never
   read, so a square weight that happens to be [rows, width] cannot pass for
   the activation.

   The reader tracks which dimension holds the tokens along the chain: a
   transpose permutes it, a bitcast keeps it on the dimension with the same
   size and stride (it moves no bytes), other ops keep their dimensions.

   - send: follow the hidden-state output (the root tuple's element at the
     sidecar's output index) back along that chain to the op that computes
     it. A 2-D token-minor activation ([rows, width]{0,1} or
     [width, rows]{1,0}) on the chain, the computed value included, means
     the forward holds the activation token-minor: ``col``. A chain of
     row-major activations, or views of one, means ``row``. A relayout (a
     transpose, or a copy to another dimension order) whose other side is not
     a 2-D token-minor activation, a view that splits or merges the token
     dimension, or any other op leaving another shape (a 4-D data-format
     result, say) reads unknown.
   - receive: follow the hidden-state parameter, which the executable takes
     row-major {1,0}, forward along such chains to each op that computes on
     it. ``col`` when every chain reaches a 2-D token-minor activation before
     that op, ``row`` when every chain reaches it as the row-major activation,
     unknown when they disagree or a chain reads unknown as for send.

   Both orders list (8, 128) tiles, so the wire reproduces only the
   (8, 128)-tiled activation: every step on a chain other than a bitcast must
   keep the physical tiles (memory space aside), and the 2-D activation, row-
   major or token-minor, must have (8, 128) tiles. A step that changes them
   ({1,0:T(8,128)} to {1,0:T(8,128)(2,1)}, or a relayout to {0,1:T(4,128)},
   say) is a relayout no wire order removes: a send chain through one reads
   unknown, and a receive branch through one votes unknown. An activation
   in other tiles is not one the readers recognize either.

   Asking whether any [rows, width] value anywhere is token-minor is not this
   test: forwards transpose internally at every size, so it reads ``col`` for
   every row count.
3. Resolve per row count: every boundary (stage k's send, stage k+1's
   receive), in every module at that count, must read the same order. A
   disagreement, an unknown reading, a module that does not compile, a stage
   without a module at that count, a 16-bit transfer dtype (whose tiles hold
   16 rows) or a count that does not tile in the order (``pp_wire.tiles_fit``)
   leaves the count off: the plain wire.
4. Emit ``compiler=<pp_wire.compiler_tag>;``, the tag serving computes for
   this libtpu with the capture's chip kind, torch_tpu release,
   LIBTPU_INIT_ARGS, XLA_FLAGS and TORCH_TPU_INTERNAL_XLA_OPTIONS (so a
   redeploy with another chip, release or flags turns the wire off), and the
   counts that have an order, largest first. Counts without an entry travel
   plain. With ``--accept-torch-tpu`` naming the capture's
   torch_tpu release, the table is emitted despite a release mismatch; the
   report and a ``#`` line above the table record the override.

torch_tpu writes a ``result_tilings`` attribute on its Mosaic
``tpu_custom_call`` ops, and the StableHLO serializer of some JAX releases
rejects it ("failed to legalize vhlo.custom_call_v2"). An all-empty one
(``[[]]``, ``[[], []]``) states no tiling, so stripping it changes nothing; a
module with a non-empty one is refused rather than compiled without its tiling
(``strip_empty_result_tilings``).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shlex
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from sglang_tpu import pp_wire

_EMPTY_RESULT_TILINGS = re.compile(r", result_tilings = \[\[\](?:, \[\])*\]")
_INSTRUCTION = re.compile(r"^\s*(ROOT\s+)?%([\w.\-]+)\s*=\s*(.*)$", re.DOTALL)
_OPCODE = re.compile(r"([\w\-]+)\(")
_OPERAND = re.compile(r"%([\w.\-]+)")
_CALLS = re.compile(r"calls=%?([\w.\-]+)")
# A custom call's target in StableHLO text: Pallas kernels are tpu_custom_call.
_CUSTOM_CALL = re.compile(r"custom_call @([\w.$\-]+)")
_ARGUMENT = re.compile(r"%arg(\d+):\s*tensor<([^>]*)>")
_PAIRS = {"(": ")", "{": "}", "[": "]"}
_CLOSERS = frozenset(_PAIRS.values())
# An escape (taken whole, so an escaped quote stays inside its string), a
# quote, or a bracket.
_BRACKET_TOKENS = re.compile(r'\\.|"|[(){}\[\]]')
# Async op halves a copy or a SparseCore data-format call runs as (libtpu
# releases differ in which they emit); the "-done" half ends every pair.
_ASYNC_HALVES = frozenset(
    {
        "call-start",
        "call-update",
        "custom-call-start",
        "custom-call-update",
        "async-start",
        "async-update",
    }
)
# Element types of the StableHLO signature, as jax.numpy names them.
_ELEMENT_TYPES = {
    "i1": "bool_",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "ui8": "uint8",
    "ui16": "uint16",
    "ui32": "uint32",
    "ui64": "uint64",
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "f4E2M1FN": "float4_e2m1fn",
    "f8E4M3FN": "float8_e4m3fn",
    "f8E5M2": "float8_e5m2",
    "f8E8M0FNU": "float8_e8m0fnu",
}
DIAGNOSTIC_ONLY = "diagnostic only: model does not opt in (pp_wire_tiles)"


def strip_empty_result_tilings(text: str) -> str:
    """``text`` without its all-empty ``result_tilings`` attributes; raises
    ValueError on a non-empty one."""
    stripped = _EMPTY_RESULT_TILINGS.sub("", text)
    if "result_tilings" in stripped:
        raise ValueError(
            "the module has a non-empty result_tilings attribute; only empty "
            "ones are stripped"
        )
    return stripped


def _brackets(
    text: str, start: int = 0, *, depth: int = 0, quoted: bool = False
) -> Iterable[tuple[int, int, bool]]:
    """(index, depth, quoted) after each bracket or quote of ``text`` from
    ``start``; brackets inside double-quoted strings do not count. Scanning
    only these characters keeps a 10 MB module fast."""
    for match in _BRACKET_TOKENS.finditer(text, start):
        token = match.group()
        if quoted:
            quoted = token != '"'
        elif token == '"':
            quoted = True
        elif token in _PAIRS:
            depth += 1
        elif token in _CLOSERS:
            depth -= 1
        yield match.start(), depth, quoted


def _closing(text: str, start: int) -> int:
    """The index of the bracket closing the one at ``text[start]``."""
    for index, depth, quoted in _brackets(text, start):
        if depth == 0 and not quoted:
            return index
    raise ValueError(f"unbalanced {text[start]} in {text[start : start + 200]!r}")


def _main_arguments(text: str) -> tuple[int, int]:
    """The span of ``@main``'s argument list (inside its parentheses)."""
    start = text.index("@main(") + len("@main")
    return start + 1, _closing(text, start)


def main_signature(text: str) -> tuple[list[tuple[tuple[int, ...], str]], ...]:
    """The (dims, element type) of each argument and each result of a StableHLO
    module's ``@main``."""
    start, end = _main_arguments(text)
    rest = text[end + 1 :].lstrip()
    if not rest.startswith("->"):
        raise ValueError("@main has no result types")
    rest = rest[2:].lstrip()
    if rest.startswith("("):
        results = rest[1 : _closing(rest, 0)]
    else:
        results = rest.split(" ", 1)[0]

    def parse(type_text: str) -> tuple[tuple[int, ...], str]:
        *dims, element = type_text.split("x")
        return tuple(int(d) for d in dims), element

    return (
        [parse(m.group(2)) for m in _ARGUMENT.finditer(text[start:end])],
        [parse(m.group(1)) for m in re.finditer(r"tensor<([^>]*)>", results)],
    )


def is_default_layout(layout: Sequence[int], rank: int) -> bool:
    """Whether an argument layout as the capture records it (minor-to-major
    dimensions, ``[]`` for the default) is the default row-major one."""
    return not layout or list(layout) == list(range(rank - 1, -1, -1))


def apply_serving_interface(
    text: str,
    *,
    argument_layouts: Sequence[Sequence[int]],
    donated_inputs: Iterable[int],
) -> str:
    """``text`` with serving's compile interface on ``@main``'s arguments: each
    donated one marked ``jax.buffer_donor`` (unless the module already aliases
    it), each layout serving gives as ``mhlo.layout_mode``: an explicit one
    as given, ``[]`` as ``default``, the PJRT client's default layout for the
    shape, which TorchTPU means by ``[]``. Results need nothing: donated ones alias their argument's layout,
    fresh ones carry none, and a module passing an argument through is not
    replayed (``read_module``)."""
    donated = set(donated_inputs)
    start, end = _main_arguments(text)
    arguments = text[start:end]
    pieces, position = [], 0
    for match in _ARGUMENT.finditer(arguments):
        index = int(match.group(1))
        pieces.append(arguments[position : match.end()])
        position = match.end()
        attributes = ""
        lead = len(arguments[position:]) - len(arguments[position:].lstrip())
        if arguments[position + lead : position + lead + 1] == "{":
            close = _closing(arguments, position + lead)
            attributes = arguments[position + lead + 1 : close].strip()
            position = close + 1
        added = []
        if index in donated and not re.search(
            r"jax\.buffer_donor|tf\.aliasing_output", attributes
        ):
            added.append("jax.buffer_donor = true")
        layout = argument_layouts[index] if index < len(argument_layouts) else []
        if "mhlo.layout_mode" not in attributes:
            # [] is the PJRT client's default layout for the shape, which
            # TorchTPU binds an unmaterialized argument in (and not always
            # the descending order: f32[256,2] defaults to {0,1:T(2,128)}).
            mode = ",".join(map(str, layout))
            added.append(
                f'mhlo.layout_mode = "{{{mode}}}"'
                if layout
                else 'mhlo.layout_mode = "default"'
            )
        merged = ", ".join(part for part in (attributes, *added) if part)
        if merged:
            pieces.append(f" {{{merged}}}")
    pieces.append(arguments[position:])
    return text[:start] + "".join(pieces) + text[end:]


# The compile options torch_tpu applies in its default (fast-runtime) compile
# mode, the one direct_compile's traverse_and_compile uses: excess precision off
# unless XLA_FLAGS sets it, and VMEM scavenging SAFE_IFF_KERNEL_REQUIRED. They
# are mirrored from the torch_tpu release below; a capture made with another
# release gives a report only. TORCH_TPU_INTERNAL_XLA_OPTIONS overrides are not
# replayed (the capture is then diagnostic only).
SERVING_COMPILER_OPTIONS_TORCH_TPU = "0.2.1.dev20261028201649"
SERVING_COMPILER_OPTIONS: Mapping[str, str | bool] = {
    "xla_allow_excess_precision": False,
    "xla_tpu_vmem_scavenging_mode": "SAFE_IFF_KERNEL_REQUIRED",
}
# torch_tpu leaves this one to XLA_FLAGS when XLA_FLAGS names it.
_XLA_FLAGS_DECIDE = frozenset({"xla_allow_excess_precision"})
# Options torch_tpu turns into executable build options rather than passing on;
# JAX's compiler_options cannot carry them.
_BUILD_OPTION_KEYS = frozenset({"xla_optimization_level", "xla_memory_fitting_level"})


class CompilerOptions(NamedTuple):
    """torch_tpu's compile options for one capture: those the replay passes,
    those XLA_FLAGS (exported as serving had it) decides, and those the replay
    cannot pass through JAX."""

    replayed: dict[str, str | bool]
    set_by_xla_flags: list[str]
    not_replayed: list[str]


def serving_compiler_options(
    xla_flags: str | None, options: Mapping[str, str | bool] | None = None
) -> CompilerOptions:
    """The SERVING_COMPILER_OPTIONS (or ``options``) for a capture whose
    XLA_FLAGS were ``xla_flags``."""
    options = SERVING_COMPILER_OPTIONS if options is None else options
    by_flags = sorted(
        key for key in options if key in _XLA_FLAGS_DECIDE and key in (xla_flags or "")
    )
    not_replayed = sorted(key for key in options if key in _BUILD_OPTION_KEYS)
    replayed = {
        key: value
        for key, value in options.items()
        if key not in by_flags and key not in not_replayed
    }
    return CompilerOptions(replayed, by_flags, not_replayed)


def compile_deviceless(
    text: str,
    topology: str,
    *,
    argument_layouts: Sequence[Sequence[int]] = (),
    donated_inputs: Iterable[int] = (),
    compiler_options: Mapping[str, str | bool] | None = None,
) -> str:
    """The optimized HLO text of a StableHLO module compiled for one chip of
    ``topology`` (a ``jax.experimental.topologies`` name) with this process's
    libtpu, serving's argument layouts and donation, and torch_tpu's compile
    options (``compiler_options``, else SERVING_COMPILER_OPTIONS), without a
    device."""
    import jax
    import jax.numpy as jnp
    from jax._src.interpreters import mlir
    from jax.experimental import topologies
    from jax.sharding import SingleDeviceSharding

    chip = topologies.get_topology_desc(platform="tpu", topology_name=topology).devices[
        0
    ]
    arguments, results = main_signature(text)

    def dtype(element: str):
        if element not in _ELEMENT_TYPES:
            raise ValueError(f"unsupported element type {element}")
        return getattr(jnp, _ELEMENT_TYPES[element])

    def placeholder(*_args):
        return tuple(jnp.zeros(dims, dtype(element)) for dims, element in results)

    lowered = jax.jit(placeholder, keep_unused=True).lower(
        *(
            jax.ShapeDtypeStruct(
                dims, dtype(element), sharding=SingleDeviceSharding(chip)
            )
            for dims, element in arguments
        )
    )
    module = apply_serving_interface(
        strip_empty_result_tilings(text),
        argument_layouts=argument_layouts,
        donated_inputs=donated_inputs,
    )
    with mlir.make_ir_context():
        # The placeholder fixes the signature; the module replaces its body.
        lowered._lowering._hlo = mlir.ir.Module.parse(module)
        return compile_lowered(lowered, compiler_options)


def compile_lowered(
    lowered: Any, compiler_options: Mapping[str, str | bool] | None = None
) -> str:
    """Compile a lowered module with torch_tpu's compile options (else
    SERVING_COMPILER_OPTIONS), less those JAX cannot carry; the optimized HLO
    text."""
    options = SERVING_COMPILER_OPTIONS if compiler_options is None else compiler_options
    passed = {k: v for k, v in options.items() if k not in _BUILD_OPTION_KEYS}
    return lowered.compile(compiler_options=passed).as_text()


class Instruction(NamedTuple):
    name: str
    shape: str
    opcode: str
    operands: tuple[str, ...]
    # The operand list as written, e.g. a parameter's number.
    operand_text: str
    attributes: str
    root: bool


class HloModule(NamedTuple):
    entry: dict[str, Instruction]
    # Every computation's instructions by name, the fused ones included.
    computations: dict[str, dict[str, Instruction]]


def _instruction(name: str, rhs: str, root: bool) -> Instruction:
    if rhs.startswith("("):
        end = _closing(rhs, 0)
        shape, rest = rhs[: end + 1], rhs[end + 1 :].lstrip()
    else:
        shape, _, rest = rhs.partition(" ")
    match = _OPCODE.match(rest)
    if match is None:
        raise ValueError(f"no opcode in %{name} = {rhs[:200]}")
    close = _closing(rest, match.end() - 1)
    operand_text = rest[match.end() : close]
    return Instruction(
        name=name,
        shape=shape,
        opcode=match.group(1),
        operands=tuple(_OPERAND.findall(operand_text)),
        operand_text=operand_text,
        attributes=rest[close + 1 :],
        root=root,
    )


def parse_module(hlo: str) -> HloModule:
    """The computations of an optimized HLO module text. An instruction runs on
    over continuation lines (a wrapped backend config, a custom call body with
    a bare brace) until its brackets close; a closing brace outside any
    instruction ends the computation."""
    computations: dict[str, dict[str, Instruction]] = {}
    entry_name = None
    current: dict[str, Instruction] | None = None
    pending: list[str] = []
    depth, quoted = 0, False
    for line in hlo.splitlines():
        if current is None:
            header = line.strip()
            if header.endswith("{") and not header.startswith("HloModule"):
                name = header.removeprefix("ENTRY ").split()[0].lstrip("%")
                current = computations.setdefault(name, {})
                if header.startswith("ENTRY "):
                    entry_name = name
            continue
        if not pending:
            # A computation closes with "}", maybe followed by attributes
            # ('}, execution_thread="sparsecore"').
            if line.strip().startswith("}"):
                current = None
                continue
            if not line.strip():
                continue
        pending.append(line)
        for _, depth, quoted in _brackets(line, depth=depth, quoted=quoted):
            pass
        if depth > 0 or quoted:
            continue
        match = _INSTRUCTION.match("\n".join(pending))
        if match is not None:
            root, name, rhs = match.groups()
            current[name] = _instruction(name, rhs, root is not None)
        pending, depth, quoted = [], 0, False
    if entry_name is None:
        raise ValueError("the HLO module has no ENTRY computation")
    return HloModule(computations[entry_name], computations)


def parse_entry(hlo: str) -> dict[str, Instruction]:
    """The ENTRY computation's instructions of an optimized HLO module text."""
    return parse_module(hlo).entry


def _order(layout: str) -> str:
    """The dimension order of a layout, without tiling or memory space."""
    return layout.split(":")[0]


_ARRAY = re.compile(r"(\w+)\[([^\]]*)\]\{([^}:]*)(?::([^}]*))?\}")
_TILES = re.compile(r"T((?:\(\d+(?:,\d+)*\))+)")
# The float32 tiles both wire orders list (pp_wire.to_wire_tiles).
_WIRE_TILES = f"({pp_wire.TILE_ROWS},{pp_wire.WIRE_WIDTH})"


class _Array(NamedTuple):
    element: str
    dims: tuple[int, ...]
    # Dimension numbers minor to major, as the layout lists them.
    order: tuple[int, ...]
    # The physical tiles, e.g. "(8,128)(2,1)"; empty without tiling. Memory
    # space and other layout attributes are left out.
    tiles: str


def _array(shape: str) -> _Array | None:
    """An array shape's element type, dims, dimension order and tiles; None
    for a tuple or a shape without a full layout."""
    if shape.startswith("("):
        return None
    match = _ARRAY.match(shape)
    if match is None:
        return None
    dims = tuple(int(d) for d in match.group(2).split(",") if d)
    order = tuple(int(d) for d in match.group(3).split(",") if d)
    if sorted(order) != list(range(len(dims))):
        return None
    tiles = _TILES.search(match.group(4) or "")
    return _Array(match.group(1), dims, order, tiles.group(1) if tiles else "")


def _first_array_order(shape: str) -> tuple[int, ...] | None:
    """The dimension order of an array shape, or of a tuple's first element
    (a copy-start's destination)."""
    array = _array(shape.removeprefix("(").lstrip())
    return array.order if array else None


def _is_data_format(op: Instruction, entry: Mapping[str, Instruction]) -> bool:
    """A SparseCore data-format call, or one half of one: the update half
    names its call in the start op it takes first."""
    marked = [op]
    if op.opcode.endswith("-update") and op.operands and op.operands[0] in entry:
        marked.append(entry[op.operands[0]])
    return any(
        "data-format" in m.name or "OFFLOAD_DATA_FORMATTING" in m.attributes
        for m in marked
    )


def _relays_out(op: Instruction, source: Instruction | None) -> bool:
    """A transpose, or a copy to another dimension order: an op that moves
    bytes into another order. A copy that only changes memory space does
    not; the walks check tiles (``_keeps_tiles``)."""
    if op.opcode == "transpose":
        return True
    return (
        op.opcode in ("copy", "copy-start")
        and source is not None
        and _first_array_order(source.shape) != _first_array_order(op.shape)
    )


def _keeps_tiles(op: Instruction, before: str, after: str) -> bool:
    """Whether ``op``, taking the array ``before`` to ``after``, keeps its
    physical tiles. A bitcast keeps the bytes whatever its layout says."""
    if op.opcode == "bitcast":
        return True
    source, target = _array(before), _array(after)
    return source is not None and target is not None and source.tiles == target.tiles


def _fusion_path(op: Instruction, module: HloModule) -> list[Instruction] | None:
    """For a fusion whose root, through bitcasts, copies and transposes, is one
    of its parameters: that path, parameter first. None for a fusion that
    computes."""
    called = _CALLS.search(op.attributes)
    computation = module.computations.get(called.group(1)) if called else None
    if not computation:
        return None
    node = next((i for i in computation.values() if i.root), None)
    path: list[Instruction] = []
    while node is not None:
        path.append(node)
        if node.opcode == "parameter":
            return path[::-1]
        if node.opcode not in ("bitcast", "copy", "transpose") or not node.operands:
            return None
        node = computation.get(node.operands[0])
    return None


class _Step(NamedTuple):
    """A value-preserving op: the operand whose value it carries on (None when
    that is ambiguous), whether it relays the value out, the ops the value
    passes through (the op itself, or a fusion's path from its parameter), and
    which of those relay it out."""

    source: str | None
    relaid: bool
    path: tuple[Instruction, ...]
    relays: tuple[bool, ...]


def _step(op: Instruction, module: HloModule) -> _Step | None:
    """How ``op`` carries a value on, or None when it computes: only
    get-tuple-element, bitcast, copies, transposes, async ``-done`` halves,
    data-format calls and fusions whose root is a copy, transpose or bitcast
    of a parameter preserve the boundary activation."""
    first = op.operands[0] if op.operands else None
    if op.opcode in ("get-tuple-element", "bitcast", "transpose", "copy", "copy-start"):
        source = module.entry.get(first) if first else None
        relays = _relays_out(op, source)
        return _Step(first, relays, (op,), (relays,))
    if op.opcode.endswith("-done"):
        return _Step(first, False, (op,), (False,))
    if op.opcode in _ASYNC_HALVES or op.opcode == "custom-call":
        if not _is_data_format(op, module.entry):
            return None
        # An update half takes its start op first, then the data; one that
        # takes only its start carries on what the start took.
        data = op.operands[1:] if op.opcode.endswith("-update") else op.operands
        if op.opcode.endswith("-update") and not data:
            data = op.operands[:1]
        return _Step(data[0] if len(data) == 1 else None, False, (op,), (False,))
    if op.opcode == "fusion":
        path = _fusion_path(op, module)
        if path is None:
            return None
        index = int(path[0].operand_text.strip())
        if index >= len(op.operands):
            return None
        computation = {node.name: node for node in path}
        relays = tuple(
            _relays_out(node, computation.get(node.operands[0])) for node in path[1:]
        )
        return _Step(op.operands[index], any(relays), tuple(path[1:]), relays)
    return None


class _Axis(NamedTuple):
    """Where the activation's token axis is in an array: its dimension number
    and the array's shape. A tuple-valued op (an async start or update) carries
    the axis of the array it moves on to its "-done" half."""

    dim: int
    shape: str


def _minor_stride(array: _Array, dim: int) -> int:
    """The product of the dims laid out more minor than ``dim``."""
    position = array.order.index(dim)
    return math.prod(array.dims[d] for d in array.order[:position])


def _bitcast_dim(source: _Array, target: _Array, dim: int) -> int | None:
    """The dimension of ``target`` holding ``source``'s dimension ``dim`` across
    a bitcast (same bytes): the one with the same size and stride; None when
    the bitcast splits or merges it, or the match is not unique."""
    want = (source.dims[dim], _minor_stride(source, dim))
    hits = [
        d
        for d in range(len(target.dims))
        if (target.dims[d], _minor_stride(target, d)) == want
    ]
    return hits[0] if len(hits) == 1 else None


def _transpose_permutation(op: Instruction) -> list[int] | None:
    match = re.search(r"dimensions=\{([\d,\s]*)\}", op.attributes)
    if match is None:
        return None
    return [int(d) for d in match.group(1).split(",") if d.strip()]


def _result_shape(op: Instruction) -> str | None:
    """The array ``op`` produces: its shape, or a copy-start's destination (its
    tuple's first element); None for another tuple, which carries the value on
    to its "-done" half."""
    if not op.shape.startswith("("):
        return op.shape
    if op.opcode != "copy-start":
        return None
    inner = op.shape[1:].lstrip()
    return inner[: inner.index("}") + 1] if "}" in inner else None


def _map_dim(
    op: Instruction, source: _Array, target: _Array, dim: int, *, forward: bool
) -> int | None:
    """The token dimension across ``op`` from its operand ``source`` to its
    result ``target`` (``forward``), or back; None where it is lost."""
    if op.opcode == "transpose":
        permutation = _transpose_permutation(op)
        if permutation is None or sorted(permutation) != list(range(len(source.dims))):
            return None
        return permutation.index(dim) if forward else permutation[dim]
    if op.opcode == "bitcast":
        if forward:
            return _bitcast_dim(source, target, dim)
        return _bitcast_dim(target, source, dim)
    return dim if target.dims == source.dims else None


def _forward(op: Instruction, axis: _Axis) -> _Axis | None:
    """The token axis in ``op``'s result, given it in the operand ``op``
    carries on; None where it is lost."""
    result = _result_shape(op)
    if result is None:
        return axis
    source, target = _array(axis.shape), _array(result)
    if source is None or target is None:
        return None
    dim = _map_dim(op, source, target, axis.dim, forward=True)
    return None if dim is None else _Axis(dim, result)


def _backward(op: Instruction, axis: _Axis, source_shape: str) -> _Axis | None:
    """The token axis in the operand ``op`` carries on, given it in ``op``'s
    result; None where it is lost."""
    source, target = _array(source_shape), _array(axis.shape)
    if source is None:
        # A tuple operand (an async start or update) carries the value on.
        return axis
    if target is None:
        return None
    dim = _map_dim(op, source, target, axis.dim, forward=False)
    return None if dim is None else _Axis(dim, source_shape)


class _Walk(NamedTuple):
    """The token axis on the far side of a step (None: lost), whether every
    relayout on its path is between the 2-D token-minor activation and the
    other side, and whether every node on the path keeps the tiles."""

    axis: _Axis | None
    relayouts_ok: bool = True
    tiles_kept: bool = True


def _through_forward(step: _Step, axis: _Axis, rows: int, width: int) -> _Walk:
    """The walk from the value ``step``'s op carries on to its result, through
    its whole path (a fusion's root has the fusion's shape); each relayout
    must make the 2-D token-minor activation, as it must in an unfused
    chain."""
    for node, relays in zip(step.path, step.relays):
        before = axis.shape
        axis = _forward(node, axis)
        if axis is None:
            return _Walk(None)
        if not _keeps_tiles(node, before, axis.shape):
            return _Walk(axis, tiles_kept=False)
        if relays and _activation(axis, rows, width) != "token":
            return _Walk(axis, relayouts_ok=False)
    return _Walk(axis)


def _through_backward(
    step: _Step, axis: _Axis, source: Instruction, rows: int, width: int
) -> _Walk:
    """The walk from the op's result back to ``source`` (the operand ``step``
    carries on); each relayout must take the 2-D token-minor activation."""
    nodes = list(step.path)
    for index in range(len(nodes) - 1, -1, -1):
        node = nodes[index]
        after = axis.shape
        axis = _backward(node, axis, nodes[index - 1].shape if index else source.shape)
        if axis is None:
            return _Walk(None)
        if not _keeps_tiles(node, axis.shape, after):
            return _Walk(axis, tiles_kept=False)
        if step.relays[index] and _activation(axis, rows, width) != "token":
            return _Walk(axis, relayouts_ok=False)
    return _Walk(axis)


def _activation(axis: _Axis | None, rows: int, width: int) -> str | None:
    """ "row" when the array is the float32 activation laid out tokens-major,
    "token" when it is a 2-D one laid out token-minor, both in the (8, 128)
    tiles the wire's orders list; None for any other array: another shape or
    tiling, or a view in which the token axis is lost."""
    if axis is None:
        return None
    array = _array(axis.shape)
    if array is None or array.element != "f32" or len(array.dims) != 2:
        return None
    if array.dims[axis.dim] != rows or array.dims[1 - axis.dim] != width:
        return None
    if array.tiles != _WIRE_TILES:
        return None
    return "token" if array.order[0] == axis.dim else "row"


class Reading(NamedTuple):
    """One side of a stage boundary: its order (None: unknown) and the ops the
    reading rests on."""

    order: str | None
    evidence: str


def read_send(
    module: HloModule, *, output_index: int, rows: int, width: int
) -> Reading:
    """The order the hidden-state output's chain implies: follow it back
    through value-preserving ops (``_step``), tracking where the token axis
    is and checking tiles, to the op that computes it, then classify the
    values' layouts from the output back (``_classify_send``). A relayout
    whose input is not a 2-D token-minor activation, a value whose token axis
    is lost, an untracked reshape or an ambiguous source reads unknown."""
    entry = module.entry
    root = next((op for op in entry.values() if op.root), None)
    if root is None:
        return Reading(None, "no ROOT instruction")
    if root.opcode == "tuple":
        if output_index >= len(root.operands):
            return Reading(None, f"the root has no element {output_index}")
        name = root.operands[output_index]
    elif output_index == 0:
        name = root.name
    else:
        return Reading(None, f"the root is not a tuple: no element {output_index}")
    output = entry.get(name)
    if output is None:
        return Reading(None, f"{name}: not in ENTRY")
    axis: _Axis | None = _Axis(0, output.shape)
    if _activation(axis, rows, width) != "row":
        return Reading(None, f"the output leaves as {output.shape}")
    chain: list[str] = []
    # Each 2-D activation on the chain, output first: (value, "row"/"token").
    values: list[tuple[str, str]] = []
    for _ in range(len(entry) + 1):
        op = entry.get(name)
        if op is None:
            return Reading(None, f"{' <- '.join(chain)} <- {name}: not in ENTRY")
        chain.append(f"{name} ({op.opcode})")
        evidence = " <- ".join(chain)
        kind = _activation(axis, rows, width)
        if kind is not None:
            values.append((name, kind))
        if op.opcode in _UNTRACKED:
            return Reading(None, f"{evidence}: an untracked {op.opcode}")
        step = _step(op, module)
        if step is None:
            # The op that computes the activation; its operands are other
            # values. A tuple here is read through the get-tuple-element.
            if kind is None:
                return Reading(None, f"{evidence}: computes {op.shape}")
            return _classify_send(values, evidence)
        source = entry.get(step.source) if step.source else None
        if source is None:
            return Reading(None, f"{evidence}: ambiguous source")
        walk = _through_backward(step, axis, source, rows, width)
        before = walk.axis
        if not walk.tiles_kept:
            return Reading(None, f"{evidence}: changes the tiling")
        if step.relaid and not (
            walk.relayouts_ok and _activation(before, rows, width) == "token"
        ):
            return Reading(
                None,
                f"{evidence}: a relayout from {source.shape}, not a 2-D "
                "token-minor activation",
            )
        if before is None:
            return Reading(None, f"{evidence}: loses the token axis")
        if kind is None and op.opcode != "bitcast" and _array(op.shape) is not None:
            # A bitcast keeps the bytes in place, so the chain goes on to see
            # whether an op reorders them; any other op leaving another shape
            # is one this reader cannot follow.
            return Reading(None, f"{evidence}: carries {op.shape}")
        axis, name = before, step.source
    return Reading(None, "the producer chain does not end")


def _classify_send(values: Sequence[tuple[str, str]], evidence: str) -> Reading:
    """``row`` when every activation on the send chain is row-major; ``col``
    when row-major ones give way, once, to token-minor ones back to a
    token-minor producer; unknown for any other sequence (a token-minor value
    turned row-major and back, through data-format calls, say)."""
    kinds = [kind for _, kind in values]
    changes = sum(a != b for a, b in zip(kinds, kinds[1:]))
    if changes == 0 and kinds[-1] == "row":
        return Reading(pp_wire.ROW, evidence)
    if changes == 1 and kinds[-1] == "token":
        first = next(name for name, kind in values if kind == "token")
        return Reading(pp_wire.COL, f"{evidence}: token-minor from {first}")
    return Reading(
        None, f"{evidence}: layouts {' <- '.join(kinds)} change more than once"
    )


# Ops that keep the values but whose token axis this reader does not track.
_UNTRACKED = ("reshape",)


def _votes(
    module: HloModule,
    name: str,
    axis: _Axis,
    rows: int,
    width: int,
    *,
    token_minor_before: bool = False,
) -> list[tuple[str, str | None]]:
    """(op, order) for each end of the chains that carry the value ``name``
    (token axis ``axis``) forward to an op that computes on it: ``col`` when
    that op takes the 2-D token-minor activation, ``row`` when it takes the
    row-major one and no token-minor value came before
    (``token_minor_before``), None for a relayout to anything else, a
    token-minor value relaid back to row-major, or a value the reader cannot
    follow. A token-minor value is followed to every consumer, so one branch
    that turns it back row-major makes the reading unknown."""
    votes = []
    for op in module.entry.values():
        if name not in op.operands:
            continue
        if op.opcode in _UNTRACKED:
            votes.append((op.name, None))
            continue
        step = _step(op, module)
        if step is not None and step.source is None:
            # A value-preserving op with no one operand it carries on (a
            # data-format call taking several): this reader cannot follow it.
            votes.append((op.name, None))
            continue
        if step is None or step.source != name:
            # Computes on the value (or takes it as another operand).
            kind = _activation(axis, rows, width)
            if kind == "token":
                votes.append((op.name, pp_wire.COL))
            elif kind == "row" and not token_minor_before:
                votes.append((op.name, pp_wire.ROW))
            else:
                votes.append((op.name, None))
            continue
        walk = _through_forward(step, axis, rows, width)
        after = walk.axis
        kind = _activation(after, rows, width)
        if not walk.tiles_kept or not walk.relayouts_ok:
            # A retiling no wire order removes, or a relayout inside a fusion
            # that does not make the 2-D token-minor activation (unknown as
            # it is unfused).
            votes.append((op.name, None))
        elif kind == "token":
            votes.extend(
                _votes(module, op.name, after, rows, width, token_minor_before=True)
            )
        elif step.relaid or after is None or (token_minor_before and kind == "row"):
            # A relayout that does not make the 2-D activation token-minor, or
            # any step back to row-major after a token-minor value (a
            # data-format call, say).
            votes.append((op.name, None))
        elif kind == "row" or op.opcode == "bitcast" or _array(op.shape) is None:
            votes.extend(
                _votes(
                    module,
                    op.name,
                    after,
                    rows,
                    width,
                    token_minor_before=token_minor_before,
                )
            )
        else:
            votes.append((op.name, None))
    return votes


def entry_parameter(module: HloModule, index: int) -> Instruction | None:
    """The ENTRY value holding executable argument ``index``: its
    ``parameter(index)``, or, when the compiler passes the arguments as one
    tuple (as it does past a couple of thousand), the get-tuple-element of
    ``parameter(0)`` at that index."""
    params = [op for op in module.entry.values() if op.opcode == "parameter"]
    for op in params:
        if op.operand_text.strip() == str(index):
            if not op.shape.startswith("("):
                return op
            break
    tupled = [op for op in params if op.shape.startswith("(")]
    if len(params) != 1 or len(tupled) != 1:
        return None
    (param,) = tupled
    for op in module.entry.values():
        if (
            op.opcode == "get-tuple-element"
            and op.operands == (param.name,)
            and re.search(rf"\bindex={index}\b", op.attributes)
        ):
            return op
    return None


def read_receive(
    module: HloModule, *, input_index: int, rows: int, width: int
) -> Reading:
    """The order the hidden-state parameter's chains imply: follow it forward
    through value-preserving ops, tracking where the token axis is; ``col``
    when every chain reaches a 2-D token-minor activation before an op
    computes on it, ``row`` when every chain reaches it as the row-major
    activation, unknown when they disagree, a relayout makes anything else,
    or a chain loses the token axis."""
    param = entry_parameter(module, input_index)
    if param is None:
        return Reading(None, f"no parameter({input_index})")
    axis = _Axis(0, param.shape)
    if _activation(axis, rows, width) != "row":
        return Reading(None, f"parameter({input_index}) is {param.shape}")
    votes = _votes(module, param.name, axis, rows, width)
    if not votes:
        return Reading(None, f"parameter({input_index}) is unused")
    evidence = ", ".join(f"{op}: {order}" for op, order in votes)
    orders = {order for _, order in votes}
    return Reading(orders.pop() if len(orders) == 1 else None, evidence)


def _replay_error(
    module: HloModule, argument_layouts: Sequence[Sequence[int]]
) -> str | None:
    """Why the compiled parameters do not carry every layout serving gives
    (an explicit row-major one included), or None."""
    for index, layout in enumerate(argument_layouts):
        if not layout:
            continue
        param = entry_parameter(module, index)
        if param is None:
            continue
        match = re.search(r"\]\{([^}]*)\}", param.shape)
        want = ",".join(map(str, layout))
        if match is None or _order(match.group(1)) != want:
            return (
                f"parameter({index}) compiled as {param.shape}, serving binds "
                f"layout {{{want}}}"
            )
    return None


class ModuleReading(NamedTuple):
    stage: int
    rows: int
    module: str
    # None where the stage has no such side (stage 0 receives nothing).
    send: Reading | None
    receive: Reading | None
    error: str | None
    # The custom calls the captured module makes.
    custom_calls: tuple[str, ...] = ()
    # What would make its partitions differ (partition_blockers).
    partition_blockers: tuple[str, ...] = ()


# The one sharding annotation that leaves every partition the whole array. A
# maximal one ({maximal device=N}) places a value on one device; with several
# partitions SPMD may broadcast it, which the one-chip replay never sees.
_PLAIN_SHARDING = re.compile(r"\{\s*replicated\s*\}")
_MHLO_SHARDING = re.compile(r'mhlo\.sharding\s*=\s*"([^"]*)"')
# Any Shardy construct (sharding, mesh, reshard, manual computation or
# collective) and any mesh naming its devices: this reader does not tell the
# replicated ones apart.
_SHARDY = re.compile(r"\bsdy\.(\w+)|\b(device_ids)\s*=")
# Collective ops, as StableHLO writes them and as HLO does (with async halves).
_COLLECTIVE = re.compile(
    r"\bstablehlo\.(all_reduce|all_gather|reduce_scatter|all_to_all"
    r"|collective_permute|collective_broadcast)\b"
    r"|\s(all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute"
    r"|collective-broadcast)(?:-start|-done)?\("
)
# Ops whose value differs per partition; the one-chip replay sees zero.
_PARTITION_INDEX = re.compile(
    r"\bstablehlo\.(partition_id|replica_id)\b|\s(partition-id|replica-id)\("
)


def partition_blockers(text: str) -> tuple[str, ...]:
    """What in a captured module could make its SPMD partitions run different
    programs: a sharding annotation other than replicated (a maximal one
    included), any Shardy construct, a collective, or a partition or replica
    id. Empty when there is none. Only consulted when serving compiled for
    several partitions."""
    found = []
    for value in _MHLO_SHARDING.findall(text):
        if not _PLAIN_SHARDING.fullmatch(value.strip()):
            found.append(f"sharding {value}")
    for match in _SHARDY.finditer(text):
        found.append(
            f"Shardy sdy.{match.group(1)}"
            if match.group(1)
            else "a mesh with device_ids"
        )
    for match in _COLLECTIVE.finditer(text):
        found.append(f"collective {match.group(1) or match.group(2)}")
    for match in _PARTITION_INDEX.finditer(text):
        found.append(f"per-partition value {match.group(1) or match.group(2)}")
    return tuple(dict.fromkeys(found))


def partition_reason(run: Mapping, readings: Sequence[ModuleReading]) -> str | None:
    """Why a capture compiled for several partitions gives a report only, or
    None. torch_tpu compiles each forward for WORLD_SIZE partitions with SPMD
    partitioning on; with TP 1, and no module carrying a partition blocker,
    the partitioner leaves every partition the same per-device program,
    which the one-chip replay compiles."""
    count = run["num_partitions"]
    if count == 1:
        return None
    prefix = (
        f"diagnostic only: serving compiled each forward for {count} "
        "partitions (WORLD_SIZE)"
    )
    if run["tp_size"] > 1:
        return f"{prefix} with tp > 1; the replay compiles for one"
    for reading in readings:
        if reading.partition_blockers:
            return (
                f"{prefix}, and {reading.module} has "
                f"{', '.join(reading.partition_blockers[:3])}; the replay "
                "compiles for one"
            )
    return None


_ARG_LAYOUT_MODES = re.compile(r'arg_layout_modes="([^"]*)"')


def _default_layout_error(
    hlo: str, argument_layouts: Sequence[Sequence[int]]
) -> str | None:
    """Why an argument serving binds in the default layout (``[]``) did not
    compile in the default layout mode, or None."""
    match = _ARG_LAYOUT_MODES.search(hlo)
    if match is None:
        return "the compiled module records no argument layout modes"
    modes = match.group(1).split(";")
    if len(modes) != len(argument_layouts):
        return (
            f"{len(modes)} argument layout modes for {len(argument_layouts)} arguments"
        )
    for index, (layout, mode) in enumerate(zip(argument_layouts, modes)):
        if not layout and mode != "default":
            return (
                f"argument {index} compiled in layout mode {mode!r}, serving "
                "binds the default"
            )
    return None


def read_module(hlo: str, sidecar: Mapping, module_name: str) -> ModuleReading:
    """Both boundary readings of one stage module's optimized HLO."""
    module = parse_module(hlo)
    rows, width = int(sidecar["rows"]), int(sidecar["width"])
    layouts = sidecar["argument_layouts"]
    error = _replay_error(module, layouts) or _default_layout_error(hlo, layouts)
    if sidecar["passthrough_results"]:
        # torch_tpu pins such a result to its argument's layout, which the
        # replay does not reproduce.
        error = (
            f"results {sidecar['passthrough_results']} pass an argument "
            "through, which serving may pin to that argument's layout"
        )
    if error is not None:
        return ModuleReading(sidecar["stage"], rows, module_name, None, None, error)
    send = receive = None
    if sidecar["hidden_output"] is not None:
        send = read_send(
            module, output_index=sidecar["hidden_output"], rows=rows, width=width
        )
        if sidecar["residual_output"] is not None:
            send = _with_residual(
                module,
                send,
                output_index=sidecar["residual_output"],
                rows=rows,
                width=width,
            )
    if sidecar["hidden_input"] is not None:
        receive = read_receive(
            module, input_index=sidecar["hidden_input"], rows=rows, width=width
        )
    return ModuleReading(sidecar["stage"], rows, module_name, send, receive, None)


def _with_residual(
    module: HloModule, send: Reading, *, output_index: int, rows: int, width: int
) -> Reading:
    """The send reading of a stage that also hands on a residual: with the
    table on, the forward encodes hidden + residual, which keeps the hidden's
    layout only if the residual's agrees. A residual broadcast from a scalar
    (the zeros a forward that folds the residual in returns) takes any layout
    for free, so it agrees with either."""
    if send.order is None or _uniform_output(module, output_index):
        return send
    residual = read_send(module, output_index=output_index, rows=rows, width=width)
    if residual.order == send.order:
        return send
    return Reading(
        None,
        f"{send.evidence}; the residual output reads {residual.order} "
        f"({residual.evidence})",
    )


def _uniform_output(module: HloModule, output_index: int) -> bool:
    """Whether output ``output_index`` is a constant or a broadcast of a
    scalar: a uniform value with no layout of its own to keep."""
    root = next((op for op in module.entry.values() if op.root), None)
    if root is None or root.opcode != "tuple" or output_index >= len(root.operands):
        return False
    op = module.entry.get(root.operands[output_index])
    if op is None:
        return False
    if op.opcode == "constant":
        return True
    scalar = re.search(r"dimensions=\{\s*\}", op.attributes) is not None
    return op.opcode == "broadcast" and scalar


# The brace that opens a function body ends its line; an attribute dict
# (result attributes, ``attributes {...}``) does not.
_BODY_BRACE = re.compile(r"\{[ \t]*\n")


def returned_arguments(text: str, *, donated: Iterable[int]) -> list[int]:
    """The ``@main`` arguments a StableHLO module returns as they are, less
    the donated ones. Raises when ``@main`` has no top-level ``return`` this
    reader finds (a generic-form return, say), so the module is not read."""
    _, end = _main_arguments(text)
    position = end + 1
    while True:
        brace = text.index("{", position)
        if _BODY_BRACE.match(text, brace):
            break
        position = _closing(text, brace) + 1
    body = text[brace : _closing(text, brace)]
    returns = re.findall(r"(?m)^\s*(?:func\.)?return\s+([^:\n]*)", body)
    if not returns:
        raise ValueError("@main has no top-level return")
    returned = set()
    for operands in returns:
        returned.update(int(n) for n in re.findall(r"%arg(\d+)\b", operands))
    return sorted(returned - set(donated))


def stream_layout_error(sidecar: Mapping) -> str | None:
    """Why serving binds a stream argument (received hidden state or residual)
    in a non-default layout, which the wire's row-major landing buffer is not;
    None when it binds them all row-major."""
    layouts = sidecar["argument_layouts"]
    for index in sidecar["stream_inputs"]:
        layout = layouts[index] if index < len(layouts) else []
        if not is_default_layout(layout, 2):
            return f"serving binds stream argument {index} in layout {list(layout)}"
    return None


def _resolve_rows(
    readings: list[ModuleReading], *, rows: int, pp_size: int, width: int
) -> tuple[str | None, str]:
    """One row count's order across every stage boundary, and why."""
    missing = sorted(set(range(pp_size)) - {r.stage for r in readings})
    if missing:
        return None, f"stages {missing} not captured"
    failed = [f"{r.module}: {r.error}" for r in readings if r.error is not None]
    if failed:
        return None, f"modules failed: {failed}"
    votes = []
    for r in readings:
        if r.stage < pp_size - 1:
            votes.append((f"stage {r.stage} send ({r.module})", r.send))
        if r.stage > 0:
            votes.append((f"stage {r.stage} receive ({r.module})", r.receive))
    orders = {reading.order if reading else None for _, reading in votes}
    if len(orders) != 1 or None in orders:
        detail = {side: reading.order if reading else None for side, reading in votes}
        return None, f"boundaries disagree or are unknown: {detail}"
    (order,) = orders
    if not pp_wire.tiles_fit(order, rows, width):
        return None, f"{rows} rows do not tile in {order} order"
    return order, f"every boundary reads {order}"


def resolve(
    readings: Iterable[ModuleReading], *, pp_size: int, width: int, dtype: str
) -> dict[int, tuple[str | None, str]]:
    """Each captured row count's order (None: off) and the reason."""
    by_rows: dict[int, list[ModuleReading]] = {}
    for reading in readings:
        by_rows.setdefault(reading.rows, []).append(reading)
    if dtype != "float32":
        reason = f"a {dtype} transfer: only 32-bit tiles hold the 8-row order"
        return {rows: (None, reason) for rows in by_rows}
    return {
        rows: _resolve_rows(group, rows=rows, pp_size=pp_size, width=width)
        for rows, group in sorted(by_rows.items())
    }


def emit_table(orders: Mapping[int, str | None], tag: str) -> str:
    """The SGLANG_TPU_PP_WIRE_TILES value: the compiler tag, then each count
    that has an order, largest first."""
    entries = ",".join(
        f"{rows}:{order}"
        for rows, order in sorted(orders.items(), reverse=True)
        if order is not None
    )
    return f"compiler={tag};{entries}"


# Sidecar fields every module of one capture shares.
_RUN_FIELDS = (
    "config_digest",
    "pp_size",
    "tp_size",
    "width",
    "dtype",
    "libtpu",
    "chip",
    "xla_options",
    "handoff",
    "torch_tpu",
    "num_partitions",
)
# Every key pp_wire.WireCapture writes; the tool reads them all.
SIDECAR_KEYS = (
    *_RUN_FIELDS,
    "compiler_flags",
    "stage",
    "layers",
    "pp_wire_tiles",
    "rows",
    "hidden_input",
    "hidden_output",
    "stream_inputs",
    "argument_layouts",
    "donated_inputs",
    "module_sha256",
    "writer",
    "passthrough_results",
    "residual_output",
)
TP_REPLAY_UNSUPPORTED = (
    "diagnostic only: TP > 1 replay unsupported (modules compile for one chip, "
    "without the tensor-parallel partition)"
)
LOCKSTEP_HANDOFF = (
    "diagnostic only: the capture ran with the lockstep hand-off, which "
    "refuses a wire table; capture with SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF"
)
XLA_OPTIONS_NOT_REPLAYED = (
    "diagnostic only: serving XLA options not replayed "
    f"({pp_wire.XLA_OPTIONS_ENV_VAR} is set)"
)


def _load_capture(directory: Path) -> tuple[list[tuple[Path, dict]], dict]:
    """Each module with its sidecar, and the run fields every sidecar shares;
    raises on a directory that mixes captures (another config digest, libtpu
    or compiler flags) or whose stages do not partition the layers."""
    captured = []
    for sidecar_path in sorted(directory.glob("stage*/rows*.json")):
        sidecar = json.loads(sidecar_path.read_text())
        missing = [key for key in SIDECAR_KEYS if key not in sidecar]
        if missing:
            raise ValueError(
                f"{sidecar_path} lacks {missing}: it was written by an older "
                "capture; recapture with this release"
            )
        captured.append((sidecar_path.with_suffix(".mlir"), sidecar))
    if not captured:
        raise ValueError(f"no captured modules under {directory}/stage*/")
    runs = {
        (
            *(sidecar[key] for key in _RUN_FIELDS),
            # Unset and empty are the same flag value, as in the compiler tag.
            tuple(
                pp_wire.normalized_flags(
                    sidecar["compiler_flags"], names=pp_wire.COMPILER_FLAG_ENV_VARS
                ).items()
            ),
        )
        for _, sidecar in captured
    }
    if len(runs) != 1:
        raise ValueError(
            f"the capture mixes runs ({(*_RUN_FIELDS, 'compiler_flags')}: "
            f"{sorted(runs, key=repr)})"
        )
    (run,) = runs
    _check_stages(captured, pp_size=run[_RUN_FIELDS.index("pp_size")])
    _check_layer_partition(captured)
    if run[_RUN_FIELDS.index("handoff")] == "buffered":
        _check_launch(directory, captured, pp_size=run[_RUN_FIELDS.index("pp_size")])
    return captured, {
        **dict(zip(_RUN_FIELDS, run)),
        "compiler_flags": dict(run[-1]),
        "model_opts_in": all(sidecar["pp_wire_tiles"] for _, sidecar in captured),
    }


def _check_launch(
    directory: Path, captured: list[tuple[Path, dict]], *, pp_size: int
) -> None:
    """Raise unless every stage wrote a launch record of one launch and that
    launch's writers wrote every module (pp_wire.record_capture_launch). The
    buffered hand-off build writes the records; a lockstep capture, which
    gives a report only, has none."""
    records = []
    for stage in range(pp_size):
        path = directory / f"stage{stage}" / pp_wire.LAUNCH_RECORD
        if not path.exists():
            raise ValueError(
                f"{path} is missing: that launch stopped before the stage "
                "hand-off was built, so its capture may be incomplete; capture "
                "into a fresh directory and let the server finish starting"
            )
        records.append(json.loads(path.read_text()))
    if len({json.dumps(record, sort_keys=True) for record in records}) != 1:
        raise ValueError(
            f"the capture mixes launches (stage launch records {records}); "
            "capture each launch into a fresh directory"
        )
    writers = set(records[0]["writers"])
    stale = [
        str(path) for path, sidecar in captured if sidecar["writer"] not in writers
    ]
    if stale:
        raise ValueError(
            f"the capture mixes launches: {stale[:3]} were written by another "
            "launch or server; capture each launch into a fresh directory"
        )


def _check_stages(captured: list[tuple[Path, dict]], *, pp_size: int) -> None:
    """Raise unless every stage of the run wrote modules."""
    stages = {sidecar["stage"] for _, sidecar in captured}
    for stage in range(pp_size):
        if stage not in stages:
            raise ValueError(f"stage {stage} not captured (of {pp_size})")
    extra = sorted(stages - set(range(pp_size)))
    if extra:
        raise ValueError(f"stages {extra} are outside a {pp_size}-stage run")


def _check_layer_partition(captured: list[tuple[Path, dict]]) -> None:
    """Raise unless each stage has one layer range and the captured stages'
    ranges run on from layer 0 without overlap or gap."""
    ranges: dict[int, set[tuple[int, int]]] = {}
    for _, sidecar in captured:
        ranges.setdefault(sidecar["stage"], set()).add(tuple(sidecar["layers"]))
    if any(len(r) > 1 for r in ranges.values()):
        raise ValueError(f"a stage has several layer ranges: {ranges}")
    end = 0
    for stage in sorted(ranges):
        ((first, last),) = ranges[stage]
        if first != end:
            raise ValueError(
                f"stage {stage} starts at layer {first}, after layer {end}: the "
                f"stages overlap or leave a gap ({dict(sorted(ranges.items()))})"
            )
        end = last


# What JAX's Cloud TPU init appends to LIBTPU_INIT_ARGS on a host with chips
# when the variable does not name the flag.
_JAX_INIT_FLAG = "--xla_tpu_use_enhanced_launch_barrier=true"


def _check_compiler(run: Mapping, fingerprint: str) -> None:
    """Raise unless this process compiles as the capture did: same libtpu, same
    LIBTPU_INIT_ARGS and XLA_FLAGS."""
    if run["libtpu"] != fingerprint:
        raise ValueError(
            f"the capture ran with libtpu {run['libtpu']}, this process loads "
            f"{fingerprint}: run with serving's TPU_LIBRARY_PATH"
        )
    # Unset and empty are the same flag value, as in the compiler tag; other
    # values compare as the raw strings the tag hashes (whitespace counts).
    names = pp_wire.COMPILER_FLAG_ENV_VARS
    flags = pp_wire.normalized_flags(os.environ, names=names)
    recorded = pp_wire.normalized_flags(run["compiler_flags"], names=names)
    if flags == recorded:
        return
    recorded_args = recorded["LIBTPU_INIT_ARGS"]
    jax_appended = {**recorded, "LIBTPU_INIT_ARGS": f"{recorded_args} {_JAX_INIT_FLAG}"}
    export = " ".join(
        f"{name}={shlex.quote(value)}" for name, value in recorded.items()
    )
    if _JAX_INIT_FLAG not in recorded_args.split() and flags == jax_appended:
        raise ValueError(
            f"importing JAX appended {_JAX_INIT_FLAG} to LIBTPU_INIT_ARGS, as it "
            "does on a host with TPU chips, and serving ran without it: run "
            f"this tool on a host without TPU chips, with export {export}"
        )
    raise ValueError(
        f"the capture ran with {run['compiler_flags']}, this process has "
        f"{flags}: run on a host without TPU chips, with export {export}"
    )


# TorchTPU spellings serving_chip_kind keeps (it maps v6e and v7 already), as
# jax topologies name the same chips; for the comparison with --topology only
# (the tag keeps serving's own).
_TOPOLOGY_CHIP = {"TPU v5e": "TPU v5 lite", "TPU v5p": "TPU v5"}


def same_chip(captured: str | None, topology_kind: str) -> bool:
    """Whether the capture's chip kind and a topology's name one chip."""
    if captured is None:
        return False
    return _TOPOLOGY_CHIP.get(captured, captured) == topology_kind


def topology_device_kind(topology: str) -> str:
    """The device kind of a ``jax.experimental.topologies`` topology's chips,
    as jax spells it (pp_wire.WireCapture records serving's alike)."""
    from jax.experimental import topologies

    desc = topologies.get_topology_desc(platform="tpu", topology_name=topology)
    return desc.devices[0].device_kind


def _accepted(run: Mapping, accept_torch_tpu: str | None) -> bool:
    """Whether ``--accept-torch-tpu`` names the capture's torch_tpu release; a
    capture without one (None) never matches."""
    return accept_torch_tpu is not None and run["torch_tpu"] == accept_torch_tpu


def torch_tpu_mismatch(run: Mapping) -> str | None:
    """How the capture's torch_tpu differs from the release the compile
    options are mirrored from, or None."""
    if run["torch_tpu"] == SERVING_COMPILER_OPTIONS_TORCH_TPU:
        return None
    return (
        f"compile options mirrored from torch_tpu "
        f"{SERVING_COMPILER_OPTIONS_TORCH_TPU}, capture used {run['torch_tpu']}"
    )


def diagnostic_reasons(
    run: Mapping,
    *,
    topology: str,
    device_kind: str,
    accept_torch_tpu: str | None = None,
) -> list[str]:
    """Why a capture's readings can only be a report, not a table: each is a
    replay that would not compile as serving does, or a table serving would
    refuse. ``accept_torch_tpu`` names a capture torch_tpu release to take as
    if it were the mirrored one (``--accept-torch-tpu``)."""
    reasons = []
    if not run["model_opts_in"]:
        # A table would only be refused at start-up.
        reasons.append(DIAGNOSTIC_ONLY)
    if run["tp_size"] > 1:
        reasons.append(TP_REPLAY_UNSUPPORTED)
    if run["xla_options"]:
        reasons.append(XLA_OPTIONS_NOT_REPLAYED)
    options = serving_compiler_options(run["compiler_flags"].get("XLA_FLAGS"))
    if options.not_replayed:
        reasons.append(
            f"diagnostic only: serving compile options {options.not_replayed} "
            "cannot be replayed through JAX"
        )
    mismatch = torch_tpu_mismatch(run)
    if mismatch is not None and not _accepted(run, accept_torch_tpu):
        reasons.append(f"diagnostic only: {mismatch}")
    if run["handoff"] != "buffered":
        reasons.append(LOCKSTEP_HANDOFF)
    width_refusal = pp_wire.wire_width_refusal(run["width"])
    if width_refusal is not None:
        reasons.append(f"diagnostic only: serving refuses the width: {width_refusal}")
    if not same_chip(run["chip"], device_kind):
        reasons.append(
            f"diagnostic only: the capture ran on {run['chip']!r}, --topology "
            f"{topology} has {device_kind!r} chips"
        )
    return reasons


def _this_libtpu_fingerprint() -> tuple[str, str]:
    path = pp_wire.libtpu_library_path()
    if path is None:
        raise SystemExit("no libtpu: set TPU_LIBRARY_PATH or install libtpu")
    return pp_wire.libtpu_fingerprint(path), path


def _compile_key(sidecar: Mapping) -> str:
    """What one compile serves: the module text and its interface (ranks can
    bind one module text with other layouts)."""
    return json.dumps(
        [
            sidecar["module_sha256"],
            sidecar["argument_layouts"],
            sidecar["donated_inputs"],
        ]
    )


def _read_captured(
    module_path: Path,
    sidecar: Mapping,
    *,
    name: str,
    topology: str,
    compiled: dict[str, str | Exception],
    compiler_options: Mapping[str, str | bool] | None = None,
) -> ModuleReading:
    """One captured module's reading; a module that cannot be read, does not
    compile, does not compile as serving does, or does not parse reads as an
    error."""
    custom_calls: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    try:
        text = module_path.read_text()
        custom_calls = tuple(sorted(set(_CUSTOM_CALL.findall(text))))
        blockers = partition_blockers(text)
        # The compile cache is keyed by the sidecar's hash: check it is this
        # module's.
        actual = hashlib.sha256(text.encode()).hexdigest()
        if actual != sidecar["module_sha256"]:
            raise ValueError(
                f"the module's sha256 is {actual}, its sidecar records "
                f"{sidecar['module_sha256']}"
            )
        error = stream_layout_error(sidecar)
        if error is not None:
            raise ValueError(error)
        passed = returned_arguments(text, donated=sidecar["donated_inputs"])
        if passed:
            # torch_tpu pins such a result to its argument's layout, which the
            # replay does not reproduce (aliases the trace cannot see included).
            raise ValueError(
                f"@main returns arguments {passed} it does not donate, which "
                "serving may pin to their layouts"
            )
        key = _compile_key(sidecar)
        if key not in compiled:
            try:
                compiled[key] = compile_deviceless(
                    text,
                    topology,
                    argument_layouts=sidecar["argument_layouts"],
                    donated_inputs=sidecar["donated_inputs"],
                    compiler_options=compiler_options,
                )
            except Exception as exc:  # reported per module, the count stays off
                compiled[key] = exc
        hlo = compiled[key]
        if isinstance(hlo, Exception):
            raise hlo
        return read_module(hlo, sidecar, name)._replace(
            custom_calls=custom_calls, partition_blockers=blockers
        )
    except Exception as exc:  # reported per module, the count stays off
        return ModuleReading(
            sidecar["stage"],
            int(sidecar["rows"]),
            name,
            None,
            None,
            f"{type(exc).__name__}: {str(exc)[:500]}",
            custom_calls,
            blockers,
        )


def capture_compiler_tag(library: str, run: Mapping) -> str:
    """The ``compiler`` field serving computes for this libtpu with the
    capture's chip, torch_tpu release and compiler flags
    (pp_wire.compiler_tag). Serving that cannot resolve its chip or release
    keeps no table, so an empty one here matches nothing it computes."""
    env = {**run["compiler_flags"], pp_wire.XLA_OPTIONS_ENV_VAR: run["xla_options"]}
    return pp_wire.compiler_tag(
        pp_wire.libtpu_digest(library),
        env,
        chip=run["chip"] or "",
        torch_tpu=run["torch_tpu"] or "",
    )


def derive(
    directory: Path, *, topology: str, accept_torch_tpu: str | None = None
) -> dict:
    """Compile and read every captured module; the table and the report."""
    fingerprint, library = _this_libtpu_fingerprint()
    # Importing JAX for the topology runs its Cloud TPU init, which can append
    # a flag to LIBTPU_INIT_ARGS; compare the flags the replay then runs with.
    device_kind = topology_device_kind(topology)
    captured, run = _load_capture(directory)
    _check_compiler(run, fingerprint)
    tag = capture_compiler_tag(library, run)
    notes = diagnostic_reasons(
        run,
        topology=topology,
        device_kind=device_kind,
        accept_torch_tpu=accept_torch_tpu,
    )
    mismatch = torch_tpu_mismatch(run)
    overrides = (
        [f"{mismatch}; accepted by --accept-torch-tpu {accept_torch_tpu}"]
        if mismatch is not None and _accepted(run, accept_torch_tpu)
        else []
    )
    options = serving_compiler_options(run["compiler_flags"].get("XLA_FLAGS"))
    compiled: dict[str, str | Exception] = {}
    # Each optimized HLO is dropped after the last module that reads it.
    pending = collections.Counter(_compile_key(sidecar) for _, sidecar in captured)
    readings, modules = [], []
    for module_path, sidecar in captured:
        name = str(module_path.relative_to(directory))
        reading = _read_captured(
            module_path,
            sidecar,
            name=name,
            topology=topology,
            compiled=compiled,
            compiler_options=options.replayed,
        )
        key = _compile_key(sidecar)
        pending[key] -= 1
        if not pending[key]:
            compiled.pop(key, None)
        readings.append(reading)
        modules.append(
            {
                "module": name,
                "stage": reading.stage,
                "rows": reading.rows,
                "layers": sidecar["layers"],
                "send": reading.send._asdict() if reading.send else None,
                "receive": reading.receive._asdict() if reading.receive else None,
                "error": reading.error,
                "custom_calls": list(reading.custom_calls),
            }
        )
    partitions = partition_reason(run, readings)
    if partitions is not None:
        notes.append(partitions)
    resolved = resolve(
        readings, pp_size=run["pp_size"], width=run["width"], dtype=run["dtype"]
    )
    orders = {rows: order for rows, (order, _) in resolved.items()}
    return {
        # Any diagnostic reason withholds the table; the readings stay below.
        "table": None if notes else emit_table(orders, tag),
        "notes": notes,
        "overrides": overrides,
        "libtpu": {"path": library, "fingerprint": fingerprint, "compiler_tag": tag},
        "compiler_options": {
            **options._asdict(),
            "torch_tpu": SERVING_COMPILER_OPTIONS_TORCH_TPU,
        },
        "topology": topology,
        "run": run,
        "rows": {
            str(rows): {"order": order, "reason": reason}
            for rows, (order, reason) in resolved.items()
        },
        "modules": modules,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Derive SGLANG_TPU_PP_WIRE_TILES from captured stage modules."
    )
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument(
        "--topology", required=True, help="slice topology, e.g. tpu7x:2x2x1"
    )
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    parser.add_argument(
        "--accept-torch-tpu",
        metavar="VERSION",
        help="emit the table for a capture made with this torch_tpu release "
        "although the compile options are mirrored from another",
    )
    args = parser.parse_args(argv)
    report = derive(
        args.capture_dir,
        topology=args.topology,
        accept_torch_tpu=args.accept_torch_tpu,
    )
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=1))
    for rows, entry in report["rows"].items():
        print(f"{rows}: {entry['order'] or 'off'} ({entry['reason']})", file=sys.stderr)
    for note in report["notes"]:
        print(note, file=sys.stderr)
    if report["table"] is not None:
        for override in report["overrides"]:
            print(f"# {override}")
        print(report["table"])


if __name__ == "__main__":
    main()
