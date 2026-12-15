# SPDX-License-Identifier: Apache-2.0
"""Derive SGLANG_TPU_PP_WIRE_TILES from the stages' captured forward modules.

Run both steps in the serving image. Step 2 must load serving's libtpu (the
same TPU_LIBRARY_PATH) and export serving's LIBTPU_INIT_ARGS and XLA_FLAGS:
those decide the layouts it reads, and the tool refuses a capture whose
sidecars record another libtpu fingerprint or other flags::

    # 1. Start the server with the table off and the capture on; stop it once
    #    warmup is done. Each stage writes <dir>/stage<k>/rows<r>-*.mlir/.json.
    SGLANG_TPU_PP_WIRE_TILES_CAPTURE=<dir> python -m sglang.launch_server ...
    # 2. Derive the table.
    python -m sglang_tpu.tools.derive_pp_wire_tiles <dir> --topology tpu7x:2x2x1 \\
        [--out report.json]

It prints ``compiler=<libtpu fingerprint>;<rows>:<order>,...`` and writes a JSON
report of every module's reading and every row count left off, and why. A
capture of a model that does not opt in (``pp_wire_tiles``) gives the report
only, marked diagnostic.

Method:

1. Compile. Each captured module compiles deviceless for one chip of the
   topology with this process's libtpu: a placeholder with the module's
   signature is lowered for that chip, and the captured module replaces its
   StableHLO before compiling (``compile_deviceless``). Serving's compile
   interface is replayed from the sidecar: donated arguments (the KV pool)
   alias their outputs, and arguments serving binds in a non-default layout
   compile in that layout; the compiled parameters are checked to carry it.
   A row count whose stream arguments (received hidden state and residual)
   serving binds in a non-default layout is left off. Modules with the same
   text and interface (the middle stages) compile once.
2. Read the optimized HLO at the stage boundary, by layout, for the
   [rows, width] float32 activation the sidecar points at:

   - send: follow the hidden-state output (the root tuple's element at the
     sidecar's output index) back through get-tuple-element, bitcast, async
     start/update/done ops and memory-space copies (same dimension order) to
     the op that produces it. It is a relayout, ``col``, when one of its
     [rows, width] operands is token-minor ({0,1...}) or it is a fusion whose
     root is a copy or transpose: the forward holds the activation token-minor
     and converts it for the output. Otherwise ``row``.
   - receive: follow the hidden-state parameter, which the executable takes
     row-major {1,0}, forward through bitcasts, async ops and memory-space
     copies to the ops that use it. One that produces a token-minor
     [rows, width] value, or a fusion whose root is a copy or transpose, is a
     relayout: ``col``. One that takes it as it is: ``row``. Uses that
     disagree: unknown.

   Asking whether any [rows, width] value anywhere is token-minor is not this
   test: forwards transpose internally at every size, so it reads ``col`` for
   every row count.
3. Resolve per row count: every boundary (stage k's send, stage k+1's
   receive), in every module at that count, must read the same order. A
   disagreement, an unknown reading, a module that does not compile, a stage
   not captured, a 16-bit transfer dtype (whose tiles hold 16 rows) or a count
   that does not tile in the order (``pp_wire.tiles_fit``) leaves the count
   off: the plain wire.
4. Emit ``compiler=<pp_wire.libtpu_fingerprint of this libtpu>;`` and the counts
   that have an order, largest first. Counts without an entry travel plain.

torch_tpu writes a ``result_tilings`` attribute on its Mosaic
``tpu_custom_call`` ops, and the StableHLO serializer of some JAX releases
rejects it ("failed to legalize vhlo.custom_call_v2"). An all-empty one
(``[[]]``, ``[[], []]``) states no tiling, so stripping it changes nothing; a
module with a non-empty one is refused rather than compiled without its tiling
(``strip_empty_result_tilings``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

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
# Ops a value passes through unchanged.
_PASS_THROUGH = frozenset({"get-tuple-element", "bitcast"})
# Ops that move a value without computing on it: copies, and the async op
# pairs a copy or a SparseCore data-format call runs as (libtpu releases
# differ in which they emit).
_MOVES = frozenset(
    {
        "copy",
        "copy-start",
        "transpose",
        "call-start",
        "call-update",
        "custom-call-start",
        "custom-call-update",
        "async-start",
        "async-update",
    }
)
_ROW_MAJOR = "1,0"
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
    it), each non-default layout as ``mhlo.layout_mode``."""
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
        rank = len(match.group(2).split("x")) - 1
        if not is_default_layout(layout, rank) and "mhlo.layout_mode" not in attributes:
            added.append(f'mhlo.layout_mode = "{{{",".join(map(str, layout))}}}"')
        merged = ", ".join(part for part in (attributes, *added) if part)
        if merged:
            pieces.append(f" {{{merged}}}")
    pieces.append(arguments[position:])
    return text[:start] + "".join(pieces) + text[end:]


def compile_deviceless(
    text: str,
    topology: str,
    *,
    argument_layouts: Sequence[Sequence[int]] = (),
    donated_inputs: Iterable[int] = (),
) -> str:
    """The optimized HLO text of a StableHLO module compiled for one chip of
    ``topology`` (a ``jax.experimental.topologies`` name) with this process's
    libtpu and serving's argument layouts and donation, without a device."""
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
        # The placeholder fixes the compile options; the module replaces its body.
        lowered._lowering._hlo = mlir.ir.Module.parse(module)
        return lowered.compile().as_text()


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


def _layouts(shape: str, rows: int, width: int) -> list[str]:
    return re.findall(rf"f32\[{rows},{width}\]\{{([^}}]*)\}}", shape)


def _order(layout: str) -> str:
    """The dimension order of a layout, without tiling or memory space."""
    return layout.split(":")[0]


def _token_minor(layout: str) -> bool:
    return _order(layout).startswith("0,1")


def _fusion_root_relayouts(op: Instruction, module: HloModule) -> bool:
    """Whether ``op`` is a fusion whose root, through bitcasts, is a copy or a
    transpose: a relayout whatever shape its operand has."""
    if op.opcode != "fusion":
        return False
    called = _CALLS.search(op.attributes)
    computation = module.computations.get(called.group(1)) if called else None
    if not computation:
        return False
    root = next((i for i in computation.values() if i.root), None)
    while root is not None and root.opcode == "bitcast" and root.operands:
        root = computation.get(root.operands[0])
    return root is not None and root.opcode in ("copy", "transpose")


class Reading(NamedTuple):
    """One side of a stage boundary: its order (None: unknown) and the ops the
    reading rests on."""

    order: str | None
    evidence: str


def read_send(
    module: HloModule, *, output_index: int, rows: int, width: int
) -> Reading:
    """The order the producer of the hidden-state output implies."""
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
        return Reading(None, f"the output {name} is not defined in ENTRY")
    layouts = _layouts(output.shape, rows, width)
    if not layouts or any(_order(layout) != _ROW_MAJOR for layout in layouts):
        return Reading(None, f"the output {name} leaves as {output.shape}")
    chain = [name]
    for _ in range(len(entry)):
        op = entry.get(name)
        if op is None:
            return Reading(None, f"{' <- '.join(chain)}: not defined in ENTRY")
        if op.opcode in _PASS_THROUGH or op.opcode.endswith("-done"):
            if not op.operands:
                return Reading(None, f"{' <- '.join(chain)}: no operand")
            name = op.operands[0]
            chain.append(name)
            continue
        # An async update takes its start op first, then the data.
        skip = 1 if op.opcode.endswith("-update") else 0
        sources = [
            (operand, _layouts(entry[operand].shape, rows, width))
            for operand in op.operands[skip:]
            if operand in entry and _layouts(entry[operand].shape, rows, width)
        ]
        token_minor = [
            f"{operand} {{{layout}}}"
            for operand, layouts in sources
            for layout in layouts
            if _token_minor(layout)
        ]
        evidence = f"{' <- '.join(chain)} ({op.opcode})"
        if token_minor:
            return Reading(pp_wire.COL, f"{evidence} <- {token_minor[0]}")
        if _fusion_root_relayouts(op, module):
            return Reading(pp_wire.COL, f"{evidence}: its root relayouts")
        if op.opcode in _MOVES and sources:
            # A memory-space copy (same dimension order): look further back.
            name = sources[0][0]
            chain.append(name)
            continue
        return Reading(pp_wire.ROW, evidence)
    return Reading(None, "the producer chain does not end")


def _uses(module: HloModule, name: str, rows: int, width: int) -> list[Instruction]:
    """The ops that use ``name``, seen through bitcasts, get-tuple-element, and
    moves that keep it row-major (async ops, memory-space copies)."""
    found = []
    for op in module.entry.values():
        if name not in op.operands:
            continue
        layouts = _layouts(op.shape, rows, width)
        keeps_order = all(_order(layout) == _ROW_MAJOR for layout in layouts)
        if op.opcode in _PASS_THROUGH or (
            (op.opcode in _MOVES or op.opcode.endswith("-done")) and keeps_order
        ):
            found.extend(_uses(module, op.name, rows, width))
        else:
            found.append(op)
    return found


def read_receive(
    module: HloModule, *, input_index: int, rows: int, width: int
) -> Reading:
    """The order the uses of the hidden-state parameter imply."""
    param = next(
        (
            op
            for op in module.entry.values()
            if op.opcode == "parameter" and op.operand_text.strip() == str(input_index)
        ),
        None,
    )
    if param is None:
        return Reading(None, f"no parameter({input_index})")
    layouts = _layouts(param.shape, rows, width)
    if not layouts or any(_order(layout) != _ROW_MAJOR for layout in layouts):
        return Reading(None, f"parameter({input_index}) is {param.shape}")
    votes = {}
    for op in _uses(module, param.name, rows, width):
        relaid = any(
            _token_minor(layout) for layout in _layouts(op.shape, rows, width)
        ) or _fusion_root_relayouts(op, module)
        votes[op.name] = pp_wire.COL if relaid else pp_wire.ROW
    if not votes:
        return Reading(None, f"parameter({input_index}) is unused")
    evidence = ", ".join(
        f"{name} ({module.entry[name].opcode}): {order}"
        for name, order in votes.items()
    )
    orders = set(votes.values())
    return Reading(orders.pop() if len(orders) == 1 else None, evidence)


def _replay_error(
    module: HloModule, argument_layouts: Sequence[Sequence[int]]
) -> str | None:
    """Why the compiled parameters do not carry serving's non-default layouts,
    or None."""
    params = {
        op.operand_text.strip(): op
        for op in module.entry.values()
        if op.opcode == "parameter"
    }
    for index, layout in enumerate(argument_layouts):
        param = params.get(str(index))
        if param is None or not layout:
            continue
        match = re.search(r"\]\{([^}]*)\}", param.shape)
        rank = param.shape.split("]")[0].count(",") + 1
        if is_default_layout(layout, rank):
            continue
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


def read_module(hlo: str, sidecar: Mapping, module_name: str) -> ModuleReading:
    """Both boundary readings of one stage module's optimized HLO."""
    module = parse_module(hlo)
    rows, width = int(sidecar["rows"]), int(sidecar["width"])
    error = _replay_error(module, sidecar["argument_layouts"])
    if error is not None:
        return ModuleReading(sidecar["stage"], rows, module_name, None, None, error)
    send = receive = None
    if sidecar["hidden_output"] is not None:
        send = read_send(
            module, output_index=sidecar["hidden_output"], rows=rows, width=width
        )
    if sidecar["hidden_input"] is not None:
        receive = read_receive(
            module, input_index=sidecar["hidden_input"], rows=rows, width=width
        )
    return ModuleReading(sidecar["stage"], rows, module_name, send, receive, None)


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


def emit_table(orders: Mapping[int, str | None], fingerprint: str) -> str:
    """The SGLANG_TPU_PP_WIRE_TILES value: the compiler tag, then each count
    that has an order, largest first."""
    entries = ",".join(
        f"{rows}:{order}"
        for rows, order in sorted(orders.items(), reverse=True)
        if order is not None
    )
    return f"compiler={fingerprint};{entries}"


# Sidecar fields every module of one capture shares.
_RUN_FIELDS = ("run_id", "pp_size", "tp_size", "width", "dtype", "libtpu")


def _load_capture(directory: Path) -> tuple[list[tuple[Path, dict]], dict]:
    """Each module with its sidecar, and the run fields every sidecar shares;
    raises on a directory that mixes captures (another run ID, model layout,
    libtpu or compiler flags)."""
    captured = []
    for sidecar_path in sorted(directory.glob("stage*/rows*.json")):
        sidecar = json.loads(sidecar_path.read_text())
        captured.append((sidecar_path.with_suffix(".mlir"), sidecar))
    if not captured:
        raise ValueError(f"no captured modules under {directory}/stage*/")
    runs = {
        (
            *(sidecar[key] for key in _RUN_FIELDS),
            json.dumps(sidecar["compiler_flags"], sort_keys=True),
        )
        for _, sidecar in captured
    }
    if len(runs) != 1:
        raise ValueError(
            f"the capture mixes runs ({(*_RUN_FIELDS, 'compiler_flags')}: "
            f"{sorted(runs, key=repr)})"
        )
    (run,) = runs
    return captured, {
        **dict(zip(_RUN_FIELDS, run)),
        "compiler_flags": json.loads(run[-1]),
        "model_opts_in": all(sidecar["pp_wire_tiles"] for _, sidecar in captured),
    }


def _check_compiler(run: Mapping, fingerprint: str) -> None:
    """Raise unless this process compiles as the capture did: same libtpu, same
    LIBTPU_INIT_ARGS and XLA_FLAGS."""
    if run["libtpu"] != fingerprint:
        raise ValueError(
            f"the capture ran with libtpu {run['libtpu']}, this process loads "
            f"{fingerprint}: run with serving's TPU_LIBRARY_PATH"
        )
    flags = {name: os.environ.get(name) for name in pp_wire.COMPILER_FLAG_ENV_VARS}
    if flags != run["compiler_flags"]:
        raise ValueError(
            f"the capture ran with {run['compiler_flags']}, this process has "
            f"{flags}: export serving's compiler flags"
        )


def _this_libtpu_fingerprint() -> tuple[str, str]:
    path = pp_wire.libtpu_library_path()
    if path is None:
        raise SystemExit("no libtpu: set TPU_LIBRARY_PATH or install libtpu")
    return pp_wire.libtpu_fingerprint(path), path


def _read_captured(
    module_path: Path,
    sidecar: Mapping,
    *,
    name: str,
    topology: str,
    compiled: dict[str, str | Exception],
) -> ModuleReading:
    """One captured module's reading; a module that does not compile, does not
    compile as serving does, or does not parse reads as an error."""
    try:
        error = stream_layout_error(sidecar)
        if error is not None:
            raise ValueError(error)
        # Ranks can bind one module text with other layouts.
        key = json.dumps(
            [
                sidecar["module_sha256"],
                sidecar["argument_layouts"],
                sidecar["donated_inputs"],
            ]
        )
        if key not in compiled:
            try:
                compiled[key] = compile_deviceless(
                    module_path.read_text(),
                    topology,
                    argument_layouts=sidecar["argument_layouts"],
                    donated_inputs=sidecar["donated_inputs"],
                )
            except Exception as exc:  # reported per module, the count stays off
                compiled[key] = exc
        hlo = compiled[key]
        if isinstance(hlo, Exception):
            raise hlo
        return read_module(hlo, sidecar, name)
    except Exception as exc:  # reported per module, the count stays off
        return ModuleReading(
            sidecar["stage"],
            int(sidecar["rows"]),
            name,
            None,
            None,
            f"{type(exc).__name__}: {str(exc)[:500]}",
        )


def derive(directory: Path, *, topology: str) -> dict:
    """Compile and read every captured module; the table and the report."""
    fingerprint, library = _this_libtpu_fingerprint()
    captured, run = _load_capture(directory)
    _check_compiler(run, fingerprint)
    compiled: dict[str, str | Exception] = {}
    readings, modules = [], []
    for module_path, sidecar in captured:
        name = str(module_path.relative_to(directory))
        reading = _read_captured(
            module_path, sidecar, name=name, topology=topology, compiled=compiled
        )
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
                "custom_calls": sorted(
                    set(_CUSTOM_CALL.findall(module_path.read_text()))
                ),
            }
        )
    resolved = resolve(
        readings, pp_size=run["pp_size"], width=run["width"], dtype=run["dtype"]
    )
    orders = {rows: order for rows, (order, _) in resolved.items()}
    return {
        # Without the model's opt-in a table would only be refused at start-up.
        "table": emit_table(orders, fingerprint) if run["model_opts_in"] else None,
        "note": None if run["model_opts_in"] else DIAGNOSTIC_ONLY,
        "libtpu": {"path": library, "fingerprint": fingerprint},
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
    args = parser.parse_args(argv)
    report = derive(args.capture_dir, topology=args.topology)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=1))
    for rows, entry in report["rows"].items():
        print(f"{rows}: {entry['order'] or 'off'} ({entry['reason']})", file=sys.stderr)
    if report["table"] is None:
        print(report["note"], file=sys.stderr)
    else:
        print(report["table"])


if __name__ == "__main__":
    main()
