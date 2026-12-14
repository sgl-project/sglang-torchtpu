"""Queue SPMD-safe graphs for cross-rank verification or shared compilation."""

from __future__ import annotations

import gzip
import importlib.metadata
import math
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, NoReturn, TypeVar

import torch
import torch.distributed as dist
import zstandard
from jax import tree_util
from torch_tpu._internal.compile import tpu_torch_compile as tc
from torch_tpu._internal.distributed import device_mesh

from sglang_tpu._logging import get_logger
from sglang_tpu.compilation.graph_identity import canonical, digest
from sglang_tpu.compilation.shared_compile_cost import CostProfile, profile_from_env

logger = get_logger(__name__)
T = TypeVar("T")


class InputSpec(NamedTuple):
    """Logical view metadata for one materialized executable input."""

    shape: tuple[int, ...]
    """Logical tensor dimensions."""
    dtype: str
    """Stable string representation of the Torch dtype."""
    stride: tuple[int, ...]
    """Element strides of the logical view."""
    storage_offset: int
    """Element offset from the underlying storage."""


@dataclass(frozen=True)
class ExecutableInterface:
    """Tensor-free bindings needed to load another rank's executable."""

    input_digest: str
    """Digest of the ordered input bindings, excluding tensor values."""
    input_specs: tuple[InputSpec, ...]
    """Logical views of the owner's retained materialized inputs."""
    argument_layouts: list[list[int]]
    """Physical TPU layouts in executable input order."""
    model_indices: tuple[int, ...]
    """Indices of model tensors retained after unused-input pruning."""
    output_treespec: tree_util.PyTreeDef
    """Structure used to rebuild the callable's returned tensor tree."""
    callback_factories: bytes
    """Pickled factories that bind output callbacks to each rank's model."""
    trace_notes: tuple[tuple[str, str], ...] = ()
    """Facts the owner's trace noted (``trace_notes.record``); a rank that
    binds this executable without tracing replays them."""


@dataclass
class Submission:
    """Per-key state held on every rank until a shared executable is usable.

    The owner sets ``pending`` to its native compile future and publishes
    ``interface``. Consumers instead set ``bind`` to validate that interface
    and attach local inputs and callbacks without tracing. During ``finish``,
    consumers bind, the owner serializes its executable, and distribution sets
    ``executable`` on every rank. ``get`` is valid only after that completes.
    """

    owner: int
    """Group rank assigned to trace and compile this graph."""
    bind: Callable[[ExecutableInterface], None] | None = None
    """Consumer-only binding callback, cleared after interface validation."""
    interface: ExecutableInterface | None = None
    """Owner-only metadata distributed before executable transfer."""
    pending: Any = None
    """Owner-only native compilation future, cleared after retrieval."""
    record: Callable[[Any, bytes | None], None] | None = None
    """Owner-only callback given the executable and its distribution bytes."""
    executable: Any = None
    """Locally compiled or loaded executable available after distribution."""

    def get(self) -> Any:
        if self.executable is None:
            raise RuntimeError("Shared compilation must finish before graph execution")
        return self.executable


def serialize_executable(executable: Any) -> bytes:
    """Serialize an executable for another process: zstd-compressed TorchTPU bytes."""
    return zstandard.ZstdCompressor(level=1).compress(
        tc.serialize_executable(executable)
    )


def load_serialized_executable(serialized: bytes, subslice_origin: Any = None) -> Any:
    """Load an executable written by ``serialize_executable``. The bytes omit
    the TPU subslice's chip coordinates: pass the original executable's
    ``subslice_origin()``."""
    return tc.load_serialized_executable(
        zstandard.ZstdDecompressor().decompress(serialized),
        subslice_origin=subslice_origin,
    )


class _LoadedExecutable:
    """A pending compilation that already holds its executable."""

    def __init__(self, executable: Any) -> None:
        self._executable = executable

    def get(self) -> Any:
        return self._executable


def _prepare_executable(
    submission: Submission, serialize: bool
) -> tuple[Any, bytes | None]:
    try:
        executable = submission.pending.get()
    finally:
        submission.pending = None
    serialized = None
    if serialize:
        serialized = serialize_executable(executable)
    if submission.record is not None:
        submission.record(executable, serialized)
    return executable, serialized


class SPMDCompiler:
    """Coordinate shared compilation or graph verification for a warmup queue.

    Sharing assigns each named specialization to one rank: under a cost
    profile (``shared_compile_cost``), the owner its up-front plan gives a
    listed graph, else the rank with the least estimated trace work so far;
    without a profile, round-robin. Only that rank traces and
    compiles it; ``finish`` distributes the executable
    and binds it to every rank's local inputs and callbacks. All ranks must
    enqueue the same keys in the same order.

    Verification instead traces every specialization on every rank. ``compile``
    records MLIR and physical input layouts; ``finish`` compares those records,
    writes diagnostics, and exits successfully or raises on a mismatch. The
    coordinator acts as a pending compilation in this mode but never produces
    an executable.
    """

    def __init__(
        self, group: dist.ProcessGroup, *, verify_spmd_safe: bool = False
    ) -> None:
        """Bind this queue to its collective group and verification output directory."""
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.verify_spmd_safe = verify_spmd_safe
        self.submissions: dict[str, Submission] = {}
        self.mlirs: dict[str, str] = {}
        self.argument_layouts: dict[str, list[list[int]]] = {}
        # Trace-cost profile, or None for round-robin owners. Verification
        # never assigns owners, so only sharing loads a profile.
        self._profile: CostProfile | None = None
        self._planned_owner: dict[str, int] = {}
        self._estimated_load = [0.0] * self.size
        self.trace_seconds: dict[str, float] = {}
        """Owner-only trace time of each graph this rank traced."""
        self.directory = (
            Path(os.environ["VERIFY_SPMD_SAFE_DUMP_DIR"]) if verify_spmd_safe else None
        )
        self._serializer: ThreadPoolExecutor | None = None
        self._verification_group = None
        if verify_spmd_safe:
            # All engines must finish tracing before any worker exits: the
            # serving launcher treats an early worker exit as startup failure.
            if self.size != self.world_size:
                self._verification_group = dist.new_group(backend="gloo")
            return
        runtime = None
        error: str | None = None
        # Ranks assign owners independently, so they compare profile digests
        # below; a missing, invalid or differing profile on any rank means
        # round-robin on every rank, never a failed startup.
        profile_digest: str | None = None
        profile_error = ""
        try:
            self._profile, profile_digest = profile_from_env()
        except Exception as caught:
            profile_error = f"{type(caught).__name__}: {caught}"
        stage = "identify the compiler runtime"
        try:
            mapping = [int(value) for value in device_mesh.get_device_assignment()]
            runtime = dict(
                device_assignment=mapping,
                versions={
                    n: importlib.metadata.version(n)
                    for n in ("torch", "torch-tpu", "jax", "libtpu")
                },
                XLA_FLAGS=os.environ.get("XLA_FLAGS", ""),
                LIBTPU_INIT_ARGS=os.environ.get("LIBTPU_INIT_ARGS", ""),
            )
            if len(mapping) != self.world_size:
                error = "the TPU session and distributed world must have the same size"
        except Exception as caught:
            error = f"cannot {stage}: {type(caught).__name__}: {caught}"
        records = self.gather((runtime, error, (profile_digest, profile_error)))
        reasons = [
            f"rank {rank}: {reason}"
            for rank, (_, reason, _) in enumerate(records)
            if reason is not None
        ]
        if not reasons:
            for field in runtime:
                values = [peer[field] for peer, _, _ in records]
                if any(value != values[0] for value in values):
                    reasons.append(f"{field} differs across ranks: {values}")
        if reasons:
            raise ValueError(
                f"Incompatible SPMD compilation configuration: {'; '.join(reasons)}. "
                "Fix the configuration or remove --use-spmd-compile."
            )
        self._agree_on_profile([profile for _, _, profile in records])
        self._serializer = ThreadPoolExecutor(thread_name_prefix="tpu-serialize")

    def _agree_on_profile(self, profiles: list[tuple[str | None, str]]) -> None:
        """Plan owners from the profile every rank loaded identically; else
        fall back to round-robin on every rank (all ranks see the same list)."""
        digests = {digest for digest, _ in profiles}
        if None in digests or len(digests) > 1:
            if self._profile is not None or any(e for _, e in profiles):
                problems = [
                    f"rank {rank}: {error or (digest or 'none')[:12]}"
                    for rank, (digest, error) in enumerate(profiles)
                ]
                logger.warning(
                    "Shared compile cost profile not usable on every rank; "
                    "round-robin owners (%s)",
                    "; ".join(problems),
                )
            self._profile = None
        if self._profile is not None:
            self._planned_owner, self._estimated_load = self._profile.plan(self.size)

    def gather(self, value: T) -> list[T]:
        """Exchange a value with every rank, preserving group-rank order."""
        result: list[Any] = [None] * self.size
        dist.all_gather_object(result, value, group=self.group)
        return result

    @contextmanager
    def coordinate_errors(self, stage: str) -> Iterator[None]:
        """Report local failures to every rank before the next collective stage."""
        error: str | None = None
        try:
            yield
        except Exception as caught:
            logger.exception("Shared compile %s failed on rank %d", stage, self.rank)
            error = f"{type(caught).__name__}: {str(caught)[:512]}"
        errors = self.gather(error)
        if any(error is not None for error in errors):
            raise RuntimeError(f"Shared compile {stage} failed: {errors}")

    def enqueue(self, graph: str) -> None:
        """Reject duplicate identities and assign an owner when sharing executables."""
        if self.verify_spmd_safe:
            if graph in self.mlirs:
                raise ValueError(f"Duplicate SPMD verification graph name: {graph}")
            return
        if graph in self.submissions:
            raise ValueError(f"Duplicate shared TPU graph name: {graph}")
        if self._profile is None:
            owner = len(self.submissions) % self.size
        elif graph in self._planned_owner:
            owner = self._planned_owner[graph]
        else:
            cost = float(self._profile.estimate(graph))
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"Invalid shared TPU graph cost {cost!r}: {graph}")
            owner = min(range(self.size), key=self._estimated_load.__getitem__)
            self._estimated_load[owner] += cost
        self.submissions[graph] = Submission(owner=owner)

    def record_trace(self, graph: str, seconds: float) -> None:
        """Record how long the owner took to trace and submit ``graph``."""
        self.trace_seconds[graph] = seconds

    def compile(
        self,
        outputs,
        inputs,
        *,
        argument_layouts: list[list[int]],
        interface: ExecutableInterface | None = None,
        graph: str,
        donated_inputs: list[int] | None = None,
    ) -> Submission | SPMDCompiler:
        """Capture MLIR/layouts for verification or submit the owner's compilation."""
        if self.verify_spmd_safe:
            module = tc.build_mlir(outputs, inputs)
            self.mlirs[graph] = tc.serialize_mlir_text(module, enable_debug_info=False)
            self.argument_layouts[graph] = argument_layouts
            return self
        submission = self.submissions[graph]
        if interface is None:
            raise ValueError("Shared TPU compilation requires an executable interface")
        if submission.owner != self.rank:
            raise ValueError(f"Invalid TPU compile owner: {graph}")
        submission.interface = interface
        submission.pending = tc.async_traverse_and_compile(
            outputs,
            inputs,
            argument_layouts=interface.argument_layouts,
            donated_inputs=donated_inputs,
        )
        return submission

    def provide(
        self, graph: str, *, interface: ExecutableInterface, executable: Any
    ) -> Submission:
        """Submit the owner's executable without compiling it, e.g. one loaded
        from a store. Distribution and consumer binding are unchanged."""
        submission = self.submissions[graph]
        if self.verify_spmd_safe or submission.owner != self.rank:
            raise ValueError(f"Invalid TPU executable provider: {graph}")
        submission.interface = interface
        submission.pending = _LoadedExecutable(executable)
        return submission

    def get(self) -> Any:
        """Raise if an async caller tries to retrieve a verification executable.

        ``finish`` must exit or raise before the warmup queue waits on its calls.
        Reaching this method means that verification lifecycle was bypassed.
        """
        raise RuntimeError("SPMD verification does not produce an executable")

    def finish(self, error: str | None = None) -> None:
        """Finish verification or distribute all successfully compiled submissions."""
        if self.verify_spmd_safe:
            self._finish_verification(error)
        errors = self.gather(error)
        if any(error is not None for error in errors):
            raise RuntimeError(f"Shared compile tracing failed: {errors}")
        assignments = [(graph, item.owner) for graph, item in self.submissions.items()]
        if any(peer != assignments for peer in self.gather(assignments)):
            raise ValueError("Shared TPU graph order or owners differ across ranks")
        traces = self.gather(self.trace_seconds)
        start = time.perf_counter()
        if self.rank == 0:
            for graph, owner in assignments:
                logger.info(
                    "[shared_compile] owner=%d trace=%.3fs graph=%s",
                    owner,
                    traces[owner].get(graph, math.nan),
                    graph,
                )
        self._distribute()
        logger.info(
            "[shared_compile] compile/distribute wait=%.3fs",
            time.perf_counter() - start,
        )

    def _finish_verification(self, error: str | None) -> NoReturn:
        """Check all ranks' graphs/layouts, retain diagnostics, and exit or raise."""
        mlir_hashes = {graph: digest(mlir) for graph, mlir in self.mlirs.items()}
        records = self.gather(
            {
                "mlir_hashes": mlir_hashes,
                "argument_layouts": self.argument_layouts,
                "error": error,
            }
        )
        errors = [
            f"rank {rank}: {item['error']}"
            for rank, item in enumerate(records)
            if item["error"] is not None
        ]
        keys = sorted({key for item in records for key in item["mlir_hashes"]})
        if not keys:
            errors.append("No SPMD-safe policy graphs were traced")
        differences = {}
        layout_differences = {}
        for graph in keys:
            peers = [item["mlir_hashes"].get(graph) for item in records]
            if any(item != peers[0] for item in peers):
                differences[graph] = peers
            layouts = [item["argument_layouts"].get(graph) for item in records]
            if any(item != layouts[0] for item in layouts):
                layout_differences[graph] = layouts
        if differences:
            errors.append(
                f"MLIR differs or is missing across ranks: {canonical(differences)}"
            )
        if layout_differences:
            errors.append(
                "Input layouts differ or are missing across ranks (rank order): "
                f"{canonical(layout_differences)}"
            )
        for graph in self.mlirs.keys() & (
            differences.keys() | layout_differences.keys()
        ):
            prefix = self.directory / f"{digest(graph)}-rank-{self.global_rank}"
            with gzip.open(f"{prefix}.mlir.gz", "wt") as output:
                output.write(self.mlirs[graph])
        result = {
            "passed": not errors,
            "world_size": self.world_size,
            "rank": self.global_rank,
            "group_ranks": [
                dist.get_global_rank(self.group, i) for i in range(self.size)
            ],
            "pid": os.getpid(),
            "keys": keys,
            "mlir_hashes": mlir_hashes,
            "argument_layouts": self.argument_layouts,
            "differences": differences,
            "layout_differences": layout_differences,
            "errors": errors,
        }
        marker = self.directory / f"worker-{self.global_rank}.json.tmp"
        marker.write_text(canonical(result) + "\n")
        # Parents may stop the launcher as soon as all local results are visible.
        # Retain every rank's diagnostics and finish collectives before publishing.
        dist.barrier(group=self._verification_group or self.group)
        marker.replace(self.directory / f"worker-{self.global_rank}.json")
        if self.rank == 0:
            logger.info("SPMD_VERIFICATION_GRAPHS %s", canonical(result))
        # Verification never executes pending calls or announces server readiness.
        if errors:
            raise RuntimeError(f"SPMD verification failed: {canonical(result)}")
        raise SystemExit(0)

    def _distribute(self) -> None:
        """Bind local consumers and broadcast executables in agreed queue order."""
        owned = {
            graph: item.interface
            for graph, item in self.submissions.items()
            if item.owner == self.rank
        }
        interfaces = self.gather(owned)
        with self.coordinate_errors("consumer bindings"):
            for graph, item in self.submissions.items():
                if item.owner == self.rank:
                    continue
                interface = interfaces[item.owner][graph]
                if interface is None or item.bind is None:
                    raise ValueError(f"Incomplete shared executable interface: {graph}")
                item.bind(interface)
                item.bind = None
        logger.info(
            "[shared_compile] traced=%d reused=%d cases=%d",
            len(owned),
            len(self.submissions) - len(owned),
            len(self.submissions),
        )
        # Serialize concurrently, then broadcast in the agreed queue order.
        prepared = {
            graph: self._serializer.submit(_prepare_executable, item, self.size > 1)
            for graph, item in self.submissions.items()
            if item.owner == self.rank
        }
        for graph, item in self.submissions.items():
            executable = serialized = buffer = None
            header = [None]
            if self.rank == item.owner:
                try:
                    executable, serialized = prepared.pop(graph).result()
                    header[0] = (
                        True,
                        len(serialized) if serialized is not None else None,
                        executable.subslice_origin(),
                    )
                except Exception as caught:
                    header[0] = (
                        False,
                        f"{type(caught).__name__}: {str(caught)[:512]}",
                        None,
                    )
            source = dist.get_global_rank(self.group, item.owner)
            dist.broadcast_object_list(header, src=source, group=self.group)
            success, length, subslice_origin = header[0]
            with self.coordinate_errors("preparing transfer"):
                if not success:
                    raise RuntimeError(length)
                if length is not None:
                    buffer = (
                        torch.frombuffer(bytearray(serialized), dtype=torch.uint8)
                        if self.rank == item.owner
                        else torch.empty(length, dtype=torch.uint8, device="cpu")
                    )
            if buffer is not None:
                dist.broadcast(buffer, src=source, group=self.group)
            with self.coordinate_errors("loading executable"):
                if executable is None:
                    # Serialized bytes omit the TPU subslice's chip coordinates.
                    # Preserve the owner's origin when loading on its TP peers.
                    executable = load_serialized_executable(
                        buffer.numpy().tobytes(), subslice_origin
                    )
                item.executable = executable

    def clear(self) -> None:
        """Wait for native work and release this queue's graphs and submissions."""
        if self._verification_group is not None:
            dist.destroy_process_group(self._verification_group)
            self._verification_group = None
        if self._serializer is not None:
            self._serializer.shutdown(wait=True, cancel_futures=True)
        for item in self.submissions.values():
            if item.pending is not None:
                try:
                    item.pending.get()
                except Exception:
                    logger.exception("TPU compilation failed during cleanup")
            item.pending = item.bind = item.interface = None
        self.submissions.clear()
        self.mlirs.clear()
        self.argument_layouts.clear()
        self.trace_seconds.clear()
        self._estimated_load = [0.0] * self.size
