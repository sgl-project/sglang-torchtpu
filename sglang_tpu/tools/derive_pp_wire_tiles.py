# SPDX-License-Identifier: Apache-2.0
"""Derive SGLANG_TPU_PP_WIRE_TILES from the stages' captured forward modules.

Run both steps in the serving image, so the libtpu that compiles here is the
one serving loads::

    # 1. Start the server with the table off and the capture on; stop it once
    #    warmup is done. Each stage writes <dir>/stage<k>/rows<r>-*.mlir/.json.
    SGLANG_TPU_PP_WIRE_TILES_CAPTURE=<dir> python -m sglang.launch_server ...
    # 2. Derive the table.
    python -m sglang_tpu.tools.derive_pp_wire_tiles <dir> --topology tpu7x:2x2x1 \\
        [--out report.json]

It prints ``compiler=<libtpu fingerprint>;<rows>:<order>,...`` and writes a JSON
report of every module's reading and every row count left off, and why.

Method:

1. Compile. Each captured module compiles deviceless for one chip of the
   topology with this process's libtpu: a placeholder with the module's
   signature is lowered for that chip, and the captured module replaces its
   StableHLO before compiling (``compile_deviceless``). Modules with the same
   text (the middle stages) compile once.
2. Read the optimized HLO's ENTRY computation at the stage boundary, for the
   [rows, width] float32 activation the sidecar points at:

   - send: what produces the hidden-state output (the root tuple's element at
     the sidecar's output index), followed back through get-tuple-element,
     bitcast, async ``*-done`` ops and memory-space copies. A relayout (copy,
     transpose or SparseCore data-format call) from a token-minor {0,1} source
     means the forward holds the activation token-minor and converts it for the
     output: ``col``. A compute op that writes it row-major: ``row``.
   - receive: the direct consumers of the hidden-state parameter, which the
     executable takes row-major {1,0}. A relayout into a token-minor layout:
     ``col``. Consumers that take it as it is (a fusion, a memory-space copy):
     ``row``. Consumers that disagree: unknown.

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
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

from sglang_tpu import pp_wire

_EMPTY_RESULT_TILINGS = re.compile(r", result_tilings = \[\[\](?:, \[\])*\]")
_INSTRUCTION = re.compile(r"^\s*(ROOT\s+)?%([\w.\-]+)\s*=\s*(.*)$")
_OPCODE = re.compile(r"([\w\-]+)\(")
_OPERAND = re.compile(r"%([\w.\-]+)")
# A custom call's target in StableHLO text: Pallas kernels are tpu_custom_call.
_CUSTOM_CALL = re.compile(r"custom_call @([\w.$\-]+)")
# Ops a value passes through unchanged on its way to the root.
_PASS_THROUGH = frozenset({"get-tuple-element", "bitcast"})
_COPIES = frozenset({"copy", "copy-start", "transpose"})
# Async op pairs a SparseCore data-format call can run as; libtpu releases
# differ in which they emit.
_ASYNC_CALLS = frozenset(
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


def _closing(text: str, start: int) -> int:
    """The index of the parenthesis closing the one at ``text[start]``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError(f"unbalanced parentheses in {text[:200]!r}")


def main_signature(text: str) -> tuple[list[tuple[tuple[int, ...], str]], ...]:
    """The (dims, element type) of each argument and each result of a StableHLO
    module's ``@main``."""
    start = text.index("@main(") + len("@main")
    end = _closing(text, start)
    arguments = text[start + 1 : end]
    rest = text[end + 1 :].lstrip()
    if not rest.startswith("->"):
        raise ValueError("@main has no result types")
    rest = rest[2:].lstrip()
    if rest.startswith("("):
        results = rest[1 : _closing(rest, 0)]
    else:
        results = rest.split(" ", 1)[0]

    def types(segment: str, pattern: str) -> list[tuple[tuple[int, ...], str]]:
        out = []
        for match in re.finditer(pattern, segment):
            *dims, element = match.group(1).split("x")
            out.append((tuple(int(d) for d in dims), element))
        return out

    return (
        types(arguments, r"%arg\d+:\s*tensor<([^>]*)>"),
        types(results, r"tensor<([^>]*)>"),
    )


def compile_deviceless(text: str, topology: str) -> str:
    """The optimized HLO text of a StableHLO module compiled for one chip of
    ``topology`` (a ``jax.experimental.topologies`` name) with this process's
    libtpu, without a device."""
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
    with mlir.make_ir_context():
        # The placeholder fixes the compile options; the module replaces its body.
        lowered._lowering._hlo = mlir.ir.Module.parse(strip_empty_result_tilings(text))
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


def parse_entry(hlo: str) -> dict[str, Instruction]:
    """The ENTRY computation's instructions of an optimized HLO module text, by
    name."""
    lines = hlo.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("ENTRY ")]
    if not starts:
        raise ValueError("the HLO module has no ENTRY computation")
    instructions: dict[str, Instruction] = {}
    for line in lines[starts[0] + 1 :]:
        # A backend config can wrap onto lines that start with "}".
        if line.rstrip() == "}":
            break
        match = _INSTRUCTION.match(line)
        if match is not None:
            root, name, rhs = match.groups()
            instructions[name] = _instruction(name, rhs, root is not None)
    return instructions


def _layouts(shape: str, rows: int, width: int) -> list[str]:
    return re.findall(rf"f32\[{rows},{width}\]\{{([^}}]*)\}}", shape)


def _token_minor(layout: str) -> bool:
    return layout.startswith("0,1")


def _row_major(layout: str) -> bool:
    return layout.startswith("1,0")


def _is_relayout(
    instruction: Instruction, instructions: Mapping[str, Instruction]
) -> bool:
    """A copy, transpose or SparseCore data-format call; an async update names
    its call in the start op it takes first."""
    if instruction.opcode in _COPIES:
        return True
    if instruction.opcode not in _ASYNC_CALLS:
        return False
    marked = [instruction]
    if instruction.opcode.endswith("-update") and instruction.operands:
        start = instructions.get(instruction.operands[0])
        if start is not None:
            marked.append(start)
    return any(
        "data-format" in op.name or "OFFLOAD_DATA_FORMATTING" in op.attributes
        for op in marked
    )


class Reading(NamedTuple):
    """One side of a stage boundary: its order (None: unknown) and the ops the
    reading rests on."""

    order: str | None
    evidence: str


def read_send(
    instructions: Mapping[str, Instruction],
    *,
    output_index: int,
    rows: int,
    width: int,
) -> Reading:
    """The order the producer of the hidden-state output implies."""
    root = next((op for op in instructions.values() if op.root), None)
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
    output = instructions.get(name)
    if output is None:
        return Reading(None, f"the output {name} is not defined in ENTRY")
    layouts = _layouts(output.shape, rows, width)
    if not layouts or not all(_row_major(layout) for layout in layouts):
        return Reading(None, f"the output {name} leaves as {output.shape}")
    chain = [name]
    for _ in range(len(instructions)):
        op = instructions.get(name)
        if op is None:
            return Reading(None, f"{' <- '.join(chain)}: not defined in ENTRY")
        if op.opcode in _PASS_THROUGH or op.opcode.endswith("-done"):
            if not op.operands:
                return Reading(None, f"{' <- '.join(chain)}: no operand")
            name = op.operands[0]
            chain.append(name)
            continue
        if not _is_relayout(op, instructions):
            return Reading(pp_wire.ROW, f"{' <- '.join(chain)} ({op.opcode})")
        skip = 1 if op.opcode.endswith("-update") else 0
        sources = [
            operand
            for operand in op.operands[skip:]
            if operand in instructions
            and _layouts(instructions[operand].shape, rows, width)
        ]
        if not sources:
            return Reading(None, f"{op.name} relayouts no {rows}x{width} value")
        source_layouts = _layouts(instructions[sources[0]].shape, rows, width)
        if any(_token_minor(layout) for layout in source_layouts):
            chain.append(f"{sources[0]} {{{source_layouts[0]}}}")
            return Reading(pp_wire.COL, " <- ".join(chain))
        # A memory-space copy: the producer is further back.
        name = sources[0]
        chain.append(name)
    return Reading(None, "the producer chain does not end")


def _consumers(instructions: Mapping[str, Instruction], name: str) -> list[Instruction]:
    """The direct consumers of ``name``, seen through bitcasts."""
    found = []
    for op in instructions.values():
        if name not in op.operands:
            continue
        if op.opcode == "bitcast":
            found.extend(_consumers(instructions, op.name))
        else:
            found.append(op)
    return found


def read_receive(
    instructions: Mapping[str, Instruction],
    *,
    input_index: int,
    rows: int,
    width: int,
) -> Reading:
    """The order the consumers of the hidden-state parameter imply."""
    param = next(
        (
            op
            for op in instructions.values()
            if op.opcode == "parameter" and op.operand_text.strip() == str(input_index)
        ),
        None,
    )
    if param is None:
        return Reading(None, f"no parameter({input_index})")
    layouts = _layouts(param.shape, rows, width)
    if not layouts or not all(_row_major(layout) for layout in layouts):
        return Reading(None, f"parameter({input_index}) is {param.shape}")
    votes = {}
    for op in _consumers(instructions, param.name):
        relaid = _is_relayout(op, instructions) and any(
            _token_minor(layout) for layout in _layouts(op.shape, rows, width)
        )
        votes[op.name] = pp_wire.COL if relaid else pp_wire.ROW
    if not votes:
        return Reading(None, f"parameter({input_index}) is unused")
    evidence = ", ".join(
        f"{name} ({instructions[name].opcode}): {order}"
        for name, order in votes.items()
    )
    orders = set(votes.values())
    return Reading(orders.pop() if len(orders) == 1 else None, evidence)


class ModuleReading(NamedTuple):
    stage: int
    rows: int
    module: str
    # None where the stage has no such side (stage 0 receives nothing).
    send: Reading | None
    receive: Reading | None
    error: str | None


def read_module(hlo: str, sidecar: Mapping, module: str) -> ModuleReading:
    """Both boundary readings of one stage module's optimized HLO."""
    instructions = parse_entry(hlo)
    rows, width = int(sidecar["rows"]), int(sidecar["width"])
    send = receive = None
    if sidecar["hidden_output"] is not None:
        send = read_send(
            instructions, output_index=sidecar["hidden_output"], rows=rows, width=width
        )
    if sidecar["hidden_input"] is not None:
        receive = read_receive(
            instructions, input_index=sidecar["hidden_input"], rows=rows, width=width
        )
    return ModuleReading(sidecar["stage"], rows, module, send, receive, None)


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


def _load_capture(directory: Path) -> tuple[list[tuple[Path, dict]], dict]:
    """Each module with its sidecar, and the run fields every sidecar shares."""
    captured = []
    for sidecar_path in sorted(directory.glob("stage*/rows*.json")):
        sidecar = json.loads(sidecar_path.read_text())
        captured.append((sidecar_path.with_suffix(".mlir"), sidecar))
    if not captured:
        raise ValueError(f"no captured modules under {directory}/stage*/")
    run_keys = ("pp_size", "tp_size", "width", "dtype")
    runs = {tuple(sidecar[key] for key in run_keys) for _, sidecar in captured}
    if len(runs) != 1:
        raise ValueError(f"the capture mixes runs ({run_keys}: {sorted(runs)})")
    return captured, dict(zip(run_keys, runs.pop()))


def _this_libtpu_fingerprint() -> tuple[str, str]:
    path = pp_wire.libtpu_library_path()
    if path is None:
        raise SystemExit("no libtpu: set TPU_LIBRARY_PATH or install libtpu")
    return pp_wire.libtpu_fingerprint(path), path


def derive(directory: Path, *, topology: str) -> dict:
    """Compile and read every captured module; the table and the report."""
    fingerprint, library = _this_libtpu_fingerprint()
    captured, run = _load_capture(directory)
    compiled: dict[str, str | Exception] = {}
    readings, modules = [], []
    for module_path, sidecar in captured:
        name = str(module_path.relative_to(directory))
        text = module_path.read_text()
        key = sidecar["module_sha256"]
        if key not in compiled:
            try:
                compiled[key] = compile_deviceless(text, topology)
            except Exception as exc:  # reported per module, the count stays off
                compiled[key] = exc
        hlo = compiled[key]
        try:
            if isinstance(hlo, Exception):
                raise hlo
            reading = read_module(hlo, sidecar, name)
        except Exception as exc:  # reported per module, the count stays off
            reading = ModuleReading(
                sidecar["stage"],
                int(sidecar["rows"]),
                name,
                None,
                None,
                f"{type(exc).__name__}: {str(exc)[:500]}",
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
                "custom_calls": sorted(set(_CUSTOM_CALL.findall(text))),
            }
        )
    resolved = resolve(
        readings, pp_size=run["pp_size"], width=run["width"], dtype=run["dtype"]
    )
    table = emit_table(
        {rows: order for rows, (order, _) in resolved.items()}, fingerprint
    )
    return {
        "table": table,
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
    print(report["table"])


if __name__ == "__main__":
    main()
