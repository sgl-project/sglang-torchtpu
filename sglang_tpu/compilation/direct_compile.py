"""Direct TorchTPU compilation without Dynamo or AOTAutograd."""

from __future__ import annotations

import functools
import inspect
import itertools
import logging
import operator
import pickle
import time
import types
from collections.abc import Callable, Hashable, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple, Protocol

import torch
from jax import tree_util
from torch._dynamo import eval_frame
from torch._dynamo.utils import dynamo_timed
from torch.nn.utils.stateless import _reparametrize_module
from torch_tpu._internal import execution_mode, sync
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.sync.sync import synchronize

from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
)
from sglang_tpu.attention_flywheel import FlywheelForwardMetadata
from sglang_tpu.attention_pallas_rpa_base import (
    PallasForwardMetadata,
)
from sglang_tpu.compilation import baked_constants, trace_notes
from sglang_tpu.compilation.call_router import NOT_ROUTED
from sglang_tpu.compilation.call_router import ROUTER as _CALL_ROUTER
from sglang_tpu.compilation.graph_identity import digest, graph_name
from sglang_tpu.compilation.kv_handback import KVHandback
from sglang_tpu.compilation.lowered_graph import (
    NO_CALLBACKS,
    LoweredGraph,
    LoweredGraphRequest,
)
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.compilation.pp_proxy_pytree import (
    register_pp_proxy_pytree,
)
from sglang_tpu.compilation.spmd_compiler import (
    ExecutableInterface,
    InputSpec,
    SPMDCompiler,
    load_serialized_executable,
    serialize_executable,
)
from sglang_tpu.compilation.tensor_rebind import rebind_tensor
from sglang_tpu.compilation.warmup_queue import (
    current_lowered_graph_store,
    current_warmup_queue,
)
from sglang_tpu.rank_local import trace_rank

if TYPE_CHECKING:
    from sglang_tpu.compilation.lowered_graph_cache import FileLoweredGraphStore

logger = logging.getLogger(__name__)

CallbackFactory = Callable[[torch.nn.Module | None], Callable[[torch.Tensor], None]]


@dataclass(frozen=True)
class _InsertedCallback:
    tensor: torch.Tensor
    callback: Callable[[torch.Tensor], None]
    callback_factory: CallbackFactory | None


_ACTIVE_CALLBACKS: ContextVar[list[_InsertedCallback] | None] = ContextVar(
    "tpu_direct_compile_callbacks", default=None
)


@contextmanager
def _collect_callbacks() -> Iterator[list[_InsertedCallback]]:
    callbacks: list[_InsertedCallback] = []
    token = _ACTIVE_CALLBACKS.set(callbacks)
    try:
        yield callbacks
    finally:
        _ACTIVE_CALLBACKS.reset(token)


def insert_callback(
    tensor: torch.Tensor,
    callback: Callable[[torch.Tensor], None],
    *,
    callback_factory: CallbackFactory | None = None,
) -> bool:
    """Register a callback for a tensor produced during direct compilation.

    This is intended for module forward hooks::

        def hook(_module, _args, output):
            if not insert_callback(output, consume_output):
                raise RuntimeError("direct compilation is not active")

    Returns ``True`` while a direct-compile trace is collecting callbacks.
    Otherwise returns ``False`` without invoking ``callback`` eagerly.

    Shared compilation requires ``callback_factory(model)`` to bind a callback
    to each rank's local model without tracing it. The factory must be picklable
    (a module-level function or partial) and capture only tensor-free,
    rank-independent metadata, never a model or recorder instance.

    The lowered-graph store binds a stored graph's callbacks the same way, so it
    stores a graph only if every callback has a factory that is a
    ``functools.partial`` of a module-level function with scalar, enum, tuple
    or list arguments (``lowered_graph_cache.encode_callback_factory``); other
    graphs are traced at every boot.
    """
    callbacks = _ACTIVE_CALLBACKS.get()
    if callbacks is None:
        return False
    callbacks.append(_InsertedCallback(tensor, callback, callback_factory))
    return True


SpecializationKey = Callable[..., Hashable]
_STATIC_INPUT_TYPES = (bool, int, float, str, Enum)


def _resolve_dotted_attr(root: object, path: str) -> tuple[object, str, object]:
    parts = path.split(".")
    if not path or any(not part for part in parts):
        raise ValueError(
            f"model_extra_tensor_attrs contains invalid dotted path {path!r}"
        )

    parent = root
    for part in parts[:-1]:
        try:
            parent = getattr(parent, part)
        except AttributeError as error:
            raise AttributeError(
                f"model_extra_tensor_attrs path {path!r} has no component {part!r}"
            ) from error
    attr_name = parts[-1]
    try:
        value = getattr(parent, attr_name)
    except AttributeError as error:
        raise AttributeError(
            f"model_extra_tensor_attrs path {path!r} has no attribute {attr_name!r}"
        ) from error
    return parent, attr_name, value


class KVPool(Protocol):
    """Expose mutable KV-cache tensors for direct compilation.

    ``get_state`` returns every Tensor read through the pool. ``set_state``
    installs a matching list. The order and length must remain fixed.
    """

    def get_state(self) -> list[torch.Tensor]: ...

    def set_state(self, state: list[torch.Tensor]) -> None: ...


# These objects cross the compiled decoder boundary. Registering them lets JAX
# flatten their tensor fields and reconstruct the same objects for tracing.
tree_util.register_dataclass(ForwardBatch)
tree_util.register_dataclass(PallasForwardMetadata)
tree_util.register_dataclass(FlywheelForwardMetadata)
tree_util.register_dataclass(LogitsProcessorOutput)
# Pipeline stages exchange PPProxyTensors as the compiled input and output.
register_pp_proxy_pytree(tree_util)
# EAGLE3 targets return their aux hidden states as this list subclass, which
# tree_util would otherwise treat as one opaque leaf.
tree_util.register_pytree_node(
    AuxHiddenStateList,
    lambda states: (list(states), None),
    lambda _, children: AuxHiddenStateList(children),
)


def direct_compile(
    fn: Callable[..., Any],
    *,
    specialization_key: SpecializationKey,
    lift_rank: bool = False,
    name: str | None = None,
    spmd_safe: bool = False,
    model: torch.nn.Module | None = None,
    model_extra_tensor_attrs: Sequence[str] = (),
    kv_pool: KVPool | None = None,
    ignored_argnames: tuple[str, ...] = (),
    prune_unused_inputs: bool = False,
    uses_rng: bool = False,
    bake_constants: baked_constants.BakeConstants | None = None,
) -> CompiledFunction:
    """Compile and dispatch ``fn`` directly, without torch.compile's
    Dynamo or AOTAutograd.

    The programming model is similar to JAX tracing:
    `direct_compile` traces out one straightline graph of Tensor operations.
    Any non-Tensor values are baked directly into the graph; all Tensor
    values are graph inputs.
    Then, it lowers it to MLIR and then compiles it with XLA/PJRT.
    ``lift_rank`` also passes the logical distributed rank as a tensor input,
    so rank-local operations can select their data without specializing the graph.

    ``name`` identifies the compilation boundary independently of rank, such as
    ``"target/model.forward"``. It is required with ``spmd_safe=True`` and combines
    with the complete ``specialization_key`` to identify a graph across ranks.
    ``spmd_safe`` declares eligibility; it neither verifies nor enables sharing.
    Enable coordination with ``--use-spmd-compile`` and add a recipe test using
    ``sglang_tpu.testing.spmd_safe`` to validate identical graphs and input layouts
    on every rank. ``VERIFY_SPMD_SAFE=1`` runs that verification without execution.

    ``name`` also opts the function into the warmup queue's lowered-graph
    store (``lowered_graph_cache``), so it must name the traced function
    stably across processes. In a warmup with a store, a stored executable
    replaces tracing and compiling, and freshly compiled executables are
    offered to the store. Under shared SPMD compilation only a graph's owner
    consults the store, and consumers bind its executable as usual. Reusing a
    graph assumes tracing has no Python side effects other than inserted
    callbacks, which a stored graph rebinds through their factories
    (``insert_callback``); graphs whose callbacks the store cannot encode, and
    functions with ``uses_rng``, are always traced.

    ``CompiledFunction.warmup_async`` submits native asynchronous compilation.
    Its returned ``PendingCall`` executes the warmup when ``wait`` is called.
    ``CompiledFunction.precompile`` only compiles; waiting on its result never
    executes the graph or retains its example runtime inputs.

    This API is specialized for SGLang inference. A more general API adds
    complexity and can be added when needed.

    `specialization_key` is called with `fn`'s args and kwargs and determines
    whether `direct_compile` can reuse an existing artifact. Unlike `jax.jit`,
    the caller supplies this key because computing a generic key can be
    expensive. Use `torch.compile` if you want automatic specialization.

    Caveat: like `jax.jit`, `direct_compile` does not normalize inputs. Calling
    `fn` with an equivalent but differently structured `(args, kwargs)` creates
    a different specialization. Model warmup, where compilation occurs, must
    therefore call `fn` exactly as model serving does.

    `ignored_argnames` names arguments that are not captured as graph inputs.
    This is useful for unused Tensors whose shapes would otherwise cause
    unexpected specializations.

    In SGLang, `fn` is commonly a model forward function that captures Tensors
    that are not explicitly inputs to the function. The only two allowed
    sources are `model` and `kv_pool`; passing them through `direct_compile`
    lifts all of their Tensors into graph inputs.

    `direct_compile` needs to know where all the Tensors in `model` are in
    order to make all of them inputs to the captured graph.
    It knows how to find Tensors that are registered parameters and buffers.
    Please pass paths to non-param non-buffer Tensor attributes via
    `model_extra_tensor_attrs` to tell `direct_compile` where to find those.
    `direct_compile` assumes that the values of Tensors on the model do not
    change during inference.

    `prune_unused_inputs` excludes model tensors unused by a specialization
    from its executable and runtime arguments. It defaults to False, which
    retains all model tensors and skips pruning's MLIR inspection and extra
    lowerings. This option is fixed when constructing the compiled function; explicit
    function inputs and KV-pool state are never pruned.

    ``uses_rng`` lifts the default TPU generator state into an input/output pair.
    Tracing leaves the serving generator unchanged; execution advances it.

    ``bake_constants`` (``baked_constants.BakeConstants``) builds the model
    tensors it selects into each graph as compile-time constants, copied from
    their values at trace time, so executables stop binding them. It requires
    ``prune_unused_inputs``.

    `kv_pool` exposes every KV-cache Tensor through `get_state`; all of
    them are assumed to be mutated during inference. They are donated, and
    after execution each live tensor is rebound to its output, which reuses
    the donated HBM, so no copy or device op runs. Explicit function inputs
    must be immutable.

    Common problems/assumptions:

    * Every Tensor reachable from model execution must be an explicit function
      input, model parameter/buffer, `model_extra_tensor_attrs` entry, or
      KV-pool state.
    * Registered aliases are supported, including a parameter also registered
      as a non-persistent buffer. Aliases share one graph input and remain tied
      while tracing.
    * A plain helper object owned by a module is not traversed by
      ``named_parameters``/``named_buffers``. Please list all Tensor attributes
      via `model_extra_tensor_attrs`.
    * ``build_mlir`` reporting ``identified an argument that was not provided:
      DeviceBufferRef`` means tracing captured such an unregistered Tensor.
      The reported shape and dtype are usually the fastest way to find the
      offending model/helper attribute.
    * ``Unsupported direct_compile input type ...; register structured inputs
      as JAX pytrees`` means an input container must be registered before its
      Tensor fields can become graph inputs.
    * A compiled artifact requires the same input pytree at warmup and runtime,
      including which fields are Tensors versus ``None``. Either exclude
      host-only or preprocessing-only fields with ``ignored_argnames``, or use
      pytree tricks to hide them; only pytree leaves become graph inputs.

    """
    compiled = CompiledFunction(
        fn,
        specialization_key=specialization_key,
        lift_rank=lift_rank,
        name=name,
        spmd_safe=spmd_safe,
        model=model,
        model_extra_tensor_attrs=model_extra_tensor_attrs,
        kv_pool=kv_pool,
        ignored_argnames=ignored_argnames,
        prune_unused_inputs=prune_unused_inputs,
        uses_rng=uses_rng,
        bake_constants=bake_constants,
    )
    return functools.update_wrapper(compiled, fn)


_CACHE_GENERATIONS = itertools.count(1)


class _ArtifactCache(dict):
    """CompiledFunction.cache: a dict that counts its mutations (``generation``),
    so a call fast path holding artifacts (compiled_op's,
    sglang_tpu/compilation/compiled_op_fast_call.py) sees any store, replacement
    or removal. Lookups are plain dict lookups. Each mutation sets the count
    before and after it, so a reader that snapshots the count mid-mutation is
    invalidated by the second one. The values come from one process-wide
    itertools.count (next() is atomic under the GIL): never reused, so concurrent
    mutators cannot move a cache's count back to a value a reader saw. Unbound
    ``dict`` methods called on it (``dict.update(cache, ...)``) bypass the count:
    do not mutate it that way."""

    generation = 0

    def _mutate(self, method, *args, **kwargs):
        self.generation = next(_CACHE_GENERATIONS)
        try:
            return method(self, *args, **kwargs)
        finally:
            self.generation = next(_CACHE_GENERATIONS)

    def __init__(self, *args, **kwargs):
        self._mutate(dict.__init__, *args, **kwargs)

    def __setitem__(self, key, value):
        self._mutate(dict.__setitem__, key, value)

    def __delitem__(self, key):
        self._mutate(dict.__delitem__, key)

    def __ior__(self, other):
        return self._mutate(dict.__ior__, other)

    def pop(self, *args):
        return self._mutate(dict.pop, *args)

    def popitem(self):
        return self._mutate(dict.popitem)

    def clear(self):
        self._mutate(dict.clear)

    def update(self, *args, **kwargs):
        self._mutate(dict.update, *args, **kwargs)

    def setdefault(self, key, default=None):
        return self._mutate(dict.setdefault, key, default)


def _input_spec(tensor: torch.Tensor) -> tuple:
    """(shape, dtype, device, device layout) a compiled executable binds."""
    layout = (
        torch.tpu.get_device_layout_if_materialized(tensor)
        if tensor.device.type == "tpu"
        else None
    )
    return (tuple(tensor.shape), tensor.dtype, tensor.device, layout)


class CompiledFunction:
    """A CompiledFunction is a collection of 0+ CompiledArtifacts.

    It uses specialization_key to determine if it can reuse an existing
    CompiledArtifact.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        specialization_key: SpecializationKey,
        lift_rank: bool = False,
        name: str | None = None,
        spmd_safe: bool = False,
        model: torch.nn.Module | None = None,
        model_extra_tensor_attrs: Sequence[str] = (),
        kv_pool: KVPool | None = None,
        ignored_argnames: tuple[str, ...] = (),
        prune_unused_inputs: bool = False,
        uses_rng: bool = False,
        bake_constants: baked_constants.BakeConstants | None = None,
    ) -> None:
        self.fn = fn
        self.specialization_key = specialization_key
        self.cache: dict[Hashable, _CompiledArtifact] = _ArtifactCache()
        self._signature = inspect.signature(fn)
        self._model = model
        self._model_extra_tensor_attrs = tuple(model_extra_tensor_attrs)
        if self._model is None and self._model_extra_tensor_attrs:
            raise ValueError("model_extra_tensor_attrs requires model")
        if len(set(self._model_extra_tensor_attrs)) != len(
            self._model_extra_tensor_attrs
        ):
            raise ValueError("model_extra_tensor_attrs contains duplicate paths")
        if self._model_extra_tensor_attrs:
            err = getattr(self._model, "_derived_weight_cache_error", None)
            if not err:
                # Compiled artifacts retain load-time extra tensors; load_weights
                # rebinds plain attributes to new tensors, leaving graphs stale.
                self._model._derived_weight_cache_error = (
                    "Online weight updates are not supported with "
                    "--tpu-compile-tracer direct when model_extra_tensor_attrs "
                    "are bound at compile time. Restart the server or use "
                    "--tpu-compile-tracer dynamo to update weights online."
                )
        self._kv_pool = kv_pool
        self._ignored_argnames = ignored_argnames
        self._prune_unused_inputs = prune_unused_inputs
        self._uses_rng = uses_rng
        if bake_constants is not None and (model is None or not prune_unused_inputs):
            raise ValueError("bake_constants requires model and prune_unused_inputs")
        self._bake_constants = bake_constants
        self._logged_bake = False
        # release_model_inputs ran and refresh_model_inputs has not: the model
        # tensors may be freed or placeholders, so nothing may be baked.
        self._model_inputs_released = False
        if spmd_safe and name is None:
            raise ValueError("spmd_safe=True requires passing name= to direct_compile")
        self._name = name
        # Launch-census label: the caller's name, else the traced function's
        # qualified name (most callers pass no name=, which printed graph=None).
        self._label_name = name or _fn_label(fn, model)
        self._spmd_safe = spmd_safe
        self._lift_rank = lift_rank
        self._rank_input: torch.Tensor | None = None
        # Explicit tensor inputs the traced fn writes in place (e.g. a capture
        # buffer the forward fills). Learned on first trace; traced on clones and
        # copied back after each execute, like KV state.
        self._mutated_input_paths: set[tree_util.KeyPath] = set()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        router = _CALL_ROUTER[0]
        if router is not None:
            routed = router(self, "call", args, kwargs)
            if routed is not NOT_ROUTED:
                return routed
        artifact = self._get_artifact(args, kwargs)
        return artifact((args, kwargs))

    def warmup_async(self, *args: Any, **kwargs: Any) -> PendingCall:
        router = _CALL_ROUTER[0]
        if router is not None:
            routed = router(self, "warmup_async", args, kwargs)
            if routed is not NOT_ROUTED:
                return routed
        queue = current_warmup_queue()
        if queue is not None and queue.verify and not self._spmd_safe:
            # Verification compares shared model graphs and never runs these helpers.
            return PendingCall(lambda: None)
        if self._spmd_safe and queue is not None and queue.spmd_compiler is not None:
            # Snapshot reused containers while retaining their local tensor buffers.
            args, kwargs = tree_util.tree_map(lambda value: value, (args, kwargs))
        artifact = self._get_artifact(args, kwargs, async_compile=True)
        return PendingCall(lambda: artifact((args, kwargs)))

    def precompile(
        self, *args: Any, async_compile: bool = False, **kwargs: Any
    ) -> PendingCall:
        """Compile without executing; shared input binding completes at queue join."""
        queue = current_warmup_queue()
        if queue is not None and queue.verify and not self._spmd_safe:
            return PendingCall(lambda: None)
        shared = (
            self._spmd_safe and queue is not None and queue.spmd_compiler is not None
        )
        # Shared compilation validates real input layouts on every rank.
        if async_compile and not shared:
            tensors = [
                value
                for value in tree_util.tree_leaves((args, kwargs))
                if _is_tpu_tensor(value)
            ]
            if tensors:
                # Submit eager input preparation without waiting for buffers.
                # Symbolic arguments keep layout queries from blocking compilation.
                synchronize(tensors, wait=False)
                args, placeholders = tree_util.tree_map(
                    lambda value: (
                        tpu_torch_compile.placeholder_like(value)
                        if _is_tpu_tensor(value)
                        else value
                    ),
                    (args, kwargs),
                )
                # tree_map sorts dict keys; keep the caller's keyword order.
                kwargs = {name: placeholders[name] for name in kwargs}
        artifact = self._get_artifact(args, kwargs, async_compile=async_compile)
        return PendingCall(artifact.wait_for_compile)

    def release_model_inputs(self) -> None:
        """Drop every artifact's references to its model-input tensors, keeping
        their shape, dtype, device and device layout, so the caller can free and
        rebuild the parameters; refresh_model_inputs re-attaches them. "keep"
        inputs (the lifted rank) stay attached."""
        self._refuse_if_baked("release_model_inputs")
        self._model_inputs_released = True
        for artifact in self.cache.values():
            if (
                artifact is None
                or artifact.released_input_specs is not None
                or not artifact.model_input_sources
            ):
                continue
            specs, kept = [], []
            for tensor, source in zip(
                artifact.model_inputs, artifact.model_input_sources, strict=True
            ):
                specs.append(_input_spec(tensor))
                kept.append(tensor if source[0] == "keep" else None)
            artifact.released_input_specs = tuple(specs)
            artifact.model_inputs = tuple(kept)
            if artifact.unbound_inputs is not None:
                full, flat = artifact.unbound_inputs
                for index, tensor in enumerate(kept):
                    full[index] = tensor
                    flat[index] = tensor

    def refresh_model_inputs(self) -> int:
        """Re-resolve every compiled artifact's model inputs from the model.

        For callers that rebind parameters after compiling (e.g. load the real
        weights while the compile runs): each input is looked up again by the
        name or attribute it was traced from, and must keep the shape, dtype,
        device and device layout it was traced with. Returns the number of
        inputs that changed."""
        if self._model is None:
            return 0
        self._refuse_if_baked("refresh_model_inputs")
        self._model_inputs_released = False
        changed = 0
        for artifact in self.cache.values():
            if artifact is None or not artifact.model_input_sources:
                continue
            specs = artifact.released_input_specs
            fresh = []
            for position, (old, source) in enumerate(
                zip(artifact.model_inputs, artifact.model_input_sources, strict=True)
            ):
                if source[0] == "module":
                    try:
                        new = self._model.get_parameter(source[1])
                    except AttributeError:
                        new = self._model.get_buffer(source[1])
                elif source[0] == "attr":
                    new = getattr(source[1], source[2])
                else:
                    new = old
                want = specs[position] if specs is not None else _input_spec(old)
                got = _input_spec(new)
                if got != want:
                    raise ValueError(
                        f"refresh_model_inputs: {source[1:]} was traced as {want}, "
                        f"now {got}"
                    )
                if new is not old:
                    changed += 1
                fresh.append(new)
            artifact.model_inputs = tuple(fresh)
            artifact.released_input_specs = None
            if artifact.unbound_inputs is not None:
                full, flat = artifact.unbound_inputs
                for index, tensor in enumerate(fresh):
                    full[index] = tensor
                    flat[index] = tensor
        return changed

    def _refuse_if_baked(self, operation: str) -> None:
        """Baked executables hold their tensors' trace-time values: rebinding or
        freeing the tensors would leave them serving stale constants."""
        baked = sum(
            len(artifact.baked_inputs)
            for artifact in self.cache.values()
            if artifact is not None
        )
        if baked:
            raise RuntimeError(
                f"{operation}: {self._label_name} has executables holding {baked} "
                f"baked model tensors as constants ({self._bake_constants.flag}), "
                "which would keep serving the old values. Restart without "
                f"{self._bake_constants.flag} to rebind model inputs."
            )

    def _get_artifact(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        async_compile: bool = False,
    ) -> _CompiledArtifact:
        key = self.specialization_key(*args, **kwargs)
        queue = current_warmup_queue() if async_compile and self._spmd_safe else None
        spmd_compiler = queue.spmd_compiler if queue is not None else None
        graph = graph_name(self._name, key) if spmd_compiler is not None else None
        artifact = self.cache.get(key)
        if spmd_compiler is not None:
            pending = (
                spmd_compiler
                if spmd_compiler.verify_spmd_safe
                else spmd_compiler.submissions.get(graph)
            )
            if (
                pending is None
                or artifact is None
                or artifact.pending_compile is not pending
            ):
                # Each queue must cover every key even if local caches differ across ranks.
                artifact = None
        if artifact is None:
            # set_stance has no public getter and replaces eval_frame._stance.
            if (
                spmd_compiler is None
                and self.cache
                and eval_frame._stance.stance == "fail_on_recompile"
            ):
                raise RuntimeError(
                    "Detected recompile when torch.compile stance is "
                    "'fail_on_recompile'. direct_compile specialization key: "
                    f"{key!r}"
                )
            logger.info(
                "[direct_compile] new specialization %r (async=%s)", key, async_compile
            )
            store = self._lowered_graph_store(spmd_compiler)
            if spmd_compiler is not None:
                spmd_compiler.enqueue(graph)
            elif store is not None:
                graph = self._store_identity(key)
                if graph is None:
                    store = None
            trace_start = time.perf_counter()
            artifact = self._compile(
                args,
                kwargs,
                async_compile=async_compile,
                spmd_compiler=spmd_compiler,
                graph=graph,
                store=store,
            )
            if (
                spmd_compiler is not None
                and not spmd_compiler.verify_spmd_safe
                and spmd_compiler.submissions[graph].owner == spmd_compiler.rank
            ):
                spmd_compiler.record_trace(graph, time.perf_counter() - trace_start)
            artifact.launch_label = f"{self._label_name} {key!r}"[:_LAUNCH_LABEL_CHARS]
            self.cache[key] = artifact
        return artifact

    def _compile(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        async_compile: bool = False,
        spmd_compiler: SPMDCompiler | None = None,
        graph: str | None = None,
        store: FileLoweredGraphStore | None = None,
    ) -> _CompiledArtifact:
        """Compile one specialization into a PJRT executable; ``store`` (with
        ``graph`` as its identity) reuses and records lowered graphs."""

        # Step 1: Figure out a flat list of Tensor inputs.
        if spmd_compiler is not None and self._uses_rng:
            raise ValueError("Shared TPU compilation requires explicit RNG inputs")
        shared = spmd_compiler is not None and not spmd_compiler.verify_spmd_safe
        call = (args, kwargs)
        # Yes, use jax's tree_util API. jax is required for pallas anyways
        # and their tree_util API is pretty nice.
        path_leaves, input_treespec = tree_util.tree_flatten_with_path(call)
        ignored_paths = tuple(
            _selector_path(self._signature, args, kwargs, selector)
            for selector in self._ignored_argnames
        )
        registered_model_inputs: list[tuple[str, int]] = []
        extra_model_inputs: list[tuple[object, str, int]] = []
        model_inputs: list[torch.Tensor] = []
        # Where each model input comes from, aligned with model_inputs, so a
        # compiled artifact can re-resolve them (refresh_model_inputs).
        model_input_sources: list[tuple] = []
        # Every registered name, aliases included (registered_model_inputs
        # keeps only each tensor's first): bake_constants selects and checks
        # a tensor under all of them.
        registered_aliases: list[tuple[str, int]] = []
        if self._model is not None:
            all_names_and_tensors = [
                *self._model.named_parameters(remove_duplicate=False),
                *self._model.named_buffers(remove_duplicate=False),
            ]
            registered_names = {name for name, _ in all_names_and_tensors}
            tensor_indices: dict[int, int] = {}
            for name, tensor in all_names_and_tensors:
                tensor_id = id(tensor)
                if tensor_id in tensor_indices:
                    registered_aliases.append((name, tensor_indices[tensor_id]))
                    continue
                registered_aliases.append((name, len(model_inputs)))
                tensor_index = len(model_inputs)
                tensor_indices[tensor_id] = tensor_index
                model_inputs.append(tensor)
                model_input_sources.append(("module", name))
                registered_model_inputs.append((name, tensor_index))

            for path in self._model_extra_tensor_attrs:
                if path in registered_names:
                    raise ValueError(
                        f"model_extra_tensor_attrs path {path!r} is already a "
                        "registered parameter or buffer"
                    )
                parent, attr_name, tensor = _resolve_dotted_attr(self._model, path)
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"model_extra_tensor_attrs path {path!r} resolved to "
                        f"{type(tensor).__name__}, not Tensor"
                    )
                tensor_id = id(tensor)
                tensor_index = tensor_indices.get(tensor_id)
                if tensor_index is None:
                    tensor_index = len(model_inputs)
                    tensor_indices[tensor_id] = tensor_index
                    model_inputs.append(tensor)
                    model_input_sources.append(("attr", parent, attr_name))
                extra_model_inputs.append((parent, attr_name, tensor_index))

        rank_input_index = None
        if self._lift_rank:
            if self._rank_input is None:
                self._rank_input = torch.tensor(
                    [torch.distributed.get_rank()], dtype=torch.int32, device="tpu"
                )
                # Resolve the rank buffer's physical layout before tracing it.
                self._rank_input.cpu()
            rank_input_index = len(model_inputs)
            model_inputs.append(self._rank_input)
            model_input_sources.append(("keep",))

        baked = (
            self._select_baked(
                registered_aliases,
                extra_model_inputs,
                model_inputs,
            )
            if self._bake_constants is not None
            else ()
        )
        baked_indices = frozenset(item.index for item in baked)

        kv_pool_inputs = self._kv_pool.get_state() if self._kv_pool is not None else []

        tensor_leaf_indices: list[int] = []
        tensor_inputs_key_paths: list[tree_util.KeyPath] = []
        tensor_leaves: list[torch.Tensor] = []
        static_leaves: list[tuple[tree_util.KeyPath, Any]] = []
        for leaf_index, (path, leaf) in enumerate(path_leaves):
            # We need to subtract out the ignored_argnames.
            if any(path[: len(prefix)] == prefix for prefix in ignored_paths):
                continue
            if _is_tpu_tensor(leaf):
                tensor_leaf_indices.append(leaf_index)
                tensor_inputs_key_paths.append(path)
                tensor_leaves.append(leaf)
            elif isinstance(leaf, _STATIC_INPUT_TYPES):
                static_leaves.append((path, leaf))
            else:
                raise TypeError(
                    f"Unsupported direct_compile input type "
                    f"{type(leaf).__name__} at {tree_util.keystr(path)}; register structured "
                    "inputs as JAX pytrees"
                )

        model_input_count = len(model_inputs)
        kv_pool_input_start = model_input_count
        kv_pool_input_stop = kv_pool_input_start + len(kv_pool_inputs)
        flat_inputs = [*model_inputs, *kv_pool_inputs, *tensor_leaves]
        # Launch census: traced inputs before prune_unused_inputs.
        traced_input_count = len(flat_inputs)
        if spmd_compiler is not None:
            sync.synchronize(flat_inputs)
        bindings = _InputBindings(
            registered_model_inputs=registered_model_inputs,
            extra_model_inputs=extra_model_inputs,
            model_inputs=model_inputs,
            kv_pool_inputs=kv_pool_inputs,
            tensor_paths=tensor_inputs_key_paths,
            tensor_inputs=tensor_leaves,
            static_leaves=static_leaves,
            flat_inputs=flat_inputs,
            rank_input_index=rank_input_index,
            model_input_sources=model_input_sources,
            baked=baked,
        )
        tensor_inputs_traced_shapes = tuple(tuple(t.shape) for t in tensor_leaves)

        binding_input_digest = None
        interface = None
        if store is not None or shared:
            # The digest checks that every rank, and every stored graph,
            # assembles inputs in the same order.
            binding_input_digest = digest(
                dict(
                    model=registered_model_inputs,
                    extras=[
                        (path, item[2])
                        for path, item in zip(
                            self._model_extra_tensor_attrs,
                            extra_model_inputs,
                            strict=True,
                        )
                    ],
                    rank_input=rank_input_index,
                    model_count=model_input_count,
                    kv_count=len(kv_pool_inputs),
                    tensor_paths=[
                        tree_util.keystr(path) for path in tensor_inputs_key_paths
                    ],
                    # This rank's baked values: a shared executable holds its
                    # owner's, so every rank must hold the same ones.
                    **(
                        {"baked": baked_constants.constants_digest(baked)}
                        if baked
                        else {}
                    ),
                )
            )
        if shared:
            submission = spmd_compiler.submissions[graph]
            if submission.owner != spmd_compiler.rank:
                artifact = _CompiledArtifact(
                    executable=None,
                    model_inputs=tuple(model_inputs),
                    kv_pool=self._kv_pool,
                    tensor_inputs_key_paths=tuple(tensor_inputs_key_paths),
                    tensor_inputs_traced_shapes=tensor_inputs_traced_shapes,
                    output_treespec=None,
                    output_count=0,
                    pending_compile=submission,
                    model_input_sources=tuple(model_input_sources),
                    # bind() narrows these lists to the owner's live inputs; until
                    # then release/refresh update them in place.
                    unbound_inputs=(model_inputs, flat_inputs),
                    baked_inputs=baked,
                )

                def bind(owner_interface: ExecutableInterface) -> None:
                    mismatch = _interface_mismatch(
                        owner_interface,
                        "owner",
                        input_digest=binding_input_digest,
                        model_inputs=model_inputs,
                        other_inputs=flat_inputs[model_input_count:],
                        prune_unused_inputs=self._prune_unused_inputs,
                    )
                    if mismatch is not None:
                        hint = (
                            f" (the binding digest covers the {len(baked)} model "
                            f"tensors {self._bake_constants.flag} bakes: this rank's "
                            "values may differ from the owner's)"
                            if baked
                            else ""
                        )
                        raise ValueError(
                            f"Shared TPU {mismatch}: graph={graph}, "
                            f"owner={submission.owner}, rank={spmd_compiler.rank}"
                            f"{hint}"
                        )
                    artifact.model_inputs = tuple(
                        model_inputs[index] for index in owner_interface.model_indices
                    )
                    artifact.unbound_inputs = None
                    artifact.model_input_sources = tuple(
                        model_input_sources[index]
                        for index in owner_interface.model_indices
                    )
                    artifact.output_treespec = owner_interface.output_treespec
                    artifact.output_count = owner_interface.output_treespec.num_leaves
                    artifact.callbacks = tuple(
                        factory(self._model)
                        for factory in pickle.loads(owner_interface.callback_factories)
                    )
                    trace_notes.replay(owner_interface.trace_notes)

                submission.bind = bind
                artifact.traced_input_count = traced_input_count
                return artifact

        # Reuse a stored executable instead of tracing (only the owner of a
        # shared graph gets here).
        if store is not None:
            request = self._lowered_graph_request(graph, input_treespec, bindings)
            artifact = self._artifact_from_store(
                store,
                request,
                bindings,
                tensor_inputs_traced_shapes,
                spmd_compiler=spmd_compiler,
                input_digest=binding_input_digest,
            )
            if artifact is not None:
                artifact.traced_input_count = traced_input_count
                return artifact

        # Step 2: We've figured out all of our args. Now, we can create
        # placeholders for them. These will all be inputs to the MLIR graph.
        graph_inputs = [tpu_torch_compile.placeholder_like(t) for t in flat_inputs]
        # Baked model tensors trace as constants built from their host copies
        # (outside the trace); their placeholders go unused and are pruned.
        model_trace_values = list(graph_inputs[:model_input_count])
        for item in baked:
            model_trace_values[item.index] = tpu_torch_compile.make_constant_tensor(
                item.host
            )
        trace_inputs = list(graph_inputs)
        trace_leaves = [leaf for _, leaf in path_leaves]

        # Clone mutated KV inputs; XLA will optimize these away. At runtime the
        # donated inputs come back as outputs in the same HBM, and rebind_tensor
        # points each live tensor at its output (the KV pool buffers are base
        # tensors of their storage dtype; see kv_pool._zeros_kv_buffer).
        for input_index in range(kv_pool_input_start, kv_pool_input_stop):
            trace_inputs[input_index] = graph_inputs[input_index].clone()
        kv_pool_trace_inputs = trace_inputs[kv_pool_input_start:kv_pool_input_stop]
        mutated_leaf_positions: set[int] = set()
        for position, (input_index, leaf_index) in enumerate(
            zip(
                range(
                    kv_pool_input_stop, kv_pool_input_stop + len(tensor_leaf_indices)
                ),
                tensor_leaf_indices,
            )
        ):
            if tensor_inputs_key_paths[position] in self._mutated_input_paths:
                # Trace in-place writes on a clone: a mutated placeholder would
                # carry deferred ops into argument binding.
                trace_inputs[input_index] = graph_inputs[input_index].clone()
                mutated_leaf_positions.add(position)
            trace_leaves[leaf_index] = trace_inputs[input_index]
        explicit_trace_inputs = trace_inputs[
            kv_pool_input_stop : kv_pool_input_stop + len(tensor_leaf_indices)
        ]
        explicit_versions = [_tensor_version(t) for t in explicit_trace_inputs]

        rng_device = flat_inputs[0].device if self._uses_rng else None
        rng_output = None

        # Step 3: Lower to MLIR via literally running the function against the
        # placeholders. The goal is to get a flat list of output Tensors.
        with (
            dynamo_timed("direct_compile_trace"),
            execution_mode.set_eager_mode(
                execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH
            ),
            ExitStack() as stack,
        ):
            if rng_device is not None:
                generator = torch.tpu.default_generators[rng_device.index or 0]
                trace_generator = tpu_torch_compile.make_export_mode_device_generator(
                    generator
                )
                tpu_torch_compile.set_export_mode_default_device_generator(
                    trace_generator
                )
                stack.callback(
                    tpu_torch_compile.clear_export_mode_default_device_generators
                )
                graph_inputs.append(
                    tpu_torch_compile.get_device_state_tensor(trace_generator)
                )

            # Respect torch.compiler.is_compiling() during tracing by returning True.
            previous_is_compiling = torch.compiler._is_compiling_flag
            torch.compiler._is_compiling_flag = True
            stack.callback(
                setattr,
                torch.compiler,
                "_is_compiling_flag",
                previous_is_compiling,
            )
            if rank_input_index is not None:
                stack.enter_context(trace_rank(graph_inputs[rank_input_index]))
            if self._model is not None:
                parameters_and_buffers = {
                    name: model_trace_values[input_index]
                    for name, input_index in registered_model_inputs
                }
                # tie_weights re-ties aliases to their first name's value;
                # name every alias of a baked tensor explicitly as well.
                parameters_and_buffers.update(
                    (name, model_trace_values[input_index])
                    for name, input_index in registered_aliases
                    if input_index in baked_indices
                )
                # Need to temporarily yeet the placeholder params/buffers onto
                # the nn.Modules
                # Restore in LIFO order so shared module aliases do not retain
                # placeholders.
                stack.enter_context(
                    _reparametrize_module(
                        self._model,
                        parameters_and_buffers,
                        tie_weights=True,
                        stack_weights=True,
                    )
                )
                # We can't pass these directly to _reparametrize_module because
                # it requires every intermediate dotted-path component to be an
                # nn.Module. Explicit extras may live on ordinary helper objects,
                # so swap those attributes directly and restore them before
                # registered model state.
                for parent, attr_name, input_index in extra_model_inputs:
                    previous_value = getattr(parent, attr_name)
                    setattr(parent, attr_name, model_trace_values[input_index])
                    stack.callback(setattr, parent, attr_name, previous_value)
            if self._kv_pool is not None:
                previous_state = self._kv_pool.get_state()
                self._kv_pool.set_state(kv_pool_trace_inputs)
                stack.callback(self._kv_pool.set_state, previous_state)
            trace_arguments = tree_util.tree_unflatten(input_treespec, trace_leaves)
            stack.enter_context(_trace_forward_context(call, trace_arguments))
            with (
                _collect_callbacks() as inserted_callbacks,
                trace_notes.collect() as notes,
            ):
                outputs = self.fn(*trace_arguments[0], **trace_arguments[1])
            if rng_device is not None:
                rng_output = tpu_torch_compile.get_device_state_tensor(trace_generator)

        newly_mutated = {
            tensor_inputs_key_paths[position]
            for position, (tensor, version) in enumerate(
                zip(explicit_trace_inputs, explicit_versions, strict=True)
            )
            if position not in mutated_leaf_positions
            and version is not None
            and _tensor_version(tensor) != version
        }
        if newly_mutated:
            if spmd_compiler is not None:
                raise NotImplementedError(
                    "Shared TPU compilation does not support in-place writes to "
                    f"explicit inputs: {[tree_util.keystr(p) for p in newly_mutated]}"
                )
            logger.info(
                "[direct_compile] retracing: fn writes explicit inputs in place: %s",
                [tree_util.keystr(p) for p in newly_mutated],
            )
            self._mutated_input_paths |= newly_mutated
            return self._compile(
                args,
                kwargs,
                async_compile=async_compile,
                spmd_compiler=spmd_compiler,
                graph=graph,
                store=store,
            )
        # Paths and graph outputs must line up; keep them in input order.
        ordered_mutated_positions = sorted(mutated_leaf_positions)
        mutated_input_paths = tuple(
            tensor_inputs_key_paths[position] for position in ordered_mutated_positions
        )
        mutated_trace_inputs = [
            explicit_trace_inputs[position] for position in ordered_mutated_positions
        ]

        output_leaves, output_treespec = tree_util.tree_flatten(outputs)
        if not all(_is_tpu_tensor(leaf) for leaf in output_leaves):
            raise TypeError("All direct_compile output leaves must be TPU tensors")
        result_tensors = output_leaves + kv_pool_trace_inputs + mutated_trace_inputs
        # Forward hooks see Torch tensors here, not JAX values, and JAX export
        # cannot serialize host callbacks. Preserve callback values as extra
        # executable outputs, then invoke their Python callbacks after execute.
        result_tensors.extend(entry.tensor for entry in inserted_callbacks)
        if rng_output is not None:
            result_tensors.append(rng_output)
        # A mutation-only fn (the DFlash draft KV appender) returns None and has
        # no output leaves; the KV-pool copy-back is then the graph's only effect.
        if not result_tensors:
            raise TypeError(
                "direct_compile requires TPU tensor outputs or KV-pool mutations"
            )

        live_model_indices = tuple(range(model_input_count))
        if self._prune_unused_inputs:
            # Only immutable model state can be dropped. Keep every explicit input
            # (and its runtime shape check), KV input/output, and callback output.
            # Compute liveness after collecting all three kinds of graph roots.
            with dynamo_timed("direct_compile_prune_model_inputs"):
                live_model_indices = _live_model_input_indices(
                    result_tensors,
                    graph_inputs,
                    model_input_count,
                    device_resident=tuple(
                        index
                        for index, tensor in enumerate(model_inputs[:model_input_count])
                        if not _host_resident(tensor) and index not in baked_indices
                    ),
                )
            still_read = [
                item.name for item in baked if item.index in live_model_indices
            ]
            if still_read and len(live_model_indices) == model_input_count:
                # _retain_on_missing_input's last resort keeps every input,
                # unused baked placeholders included: retry without those.
                candidate = tuple(
                    index for index in live_model_indices if index not in baked_indices
                )
                try:
                    lowered = tpu_torch_compile.build_mlir(
                        result_tensors,
                        [graph_inputs[index] for index in candidate]
                        + graph_inputs[model_input_count:],
                    )
                except RuntimeError as error:
                    if "identified an argument that was not provided" not in str(error):
                        raise
                else:
                    del lowered
                    live_model_indices, still_read = candidate, []
            if still_read:
                # Something reached the tensor without going through the model
                # (the trace swapped every registered name and extra path).
                raise RuntimeError(
                    f"{self._bake_constants.flag}: the graph still reads baked "
                    f"model tensors through their inputs: {still_read[:8]}"
                )
            retained_indices = (
                *live_model_indices,
                *range(model_input_count, len(graph_inputs)),
            )
            model_inputs = [model_inputs[index] for index in live_model_indices]
            model_input_sources = [
                model_input_sources[index] for index in live_model_indices
            ]
            graph_inputs = [graph_inputs[index] for index in retained_indices]
            flat_inputs = [
                flat_inputs[index]
                for index in retained_indices
                if index < len(flat_inputs)
            ]
            logger.info(
                "[direct_compile] retained %d/%d model inputs",
                len(model_inputs),
                model_input_count,
            )

        # Step 4: Finish lowering to MLIR, then compile it.
        logger.info(
            "[direct_compile] lowering %d inputs, %d outputs, %d mutations, "
            "and %d callbacks",
            len(graph_inputs),
            len(output_leaves),
            len(kv_pool_inputs) + len(mutated_trace_inputs),
            len(inserted_callbacks),
        )
        argument_layouts = _argument_layouts(flat_inputs)
        if rng_device is not None:
            argument_layouts.append([])
        callbacks = tuple(entry.callback for entry in inserted_callbacks)
        callback_factories = NO_CALLBACKS
        factories = tuple(entry.callback_factory for entry in inserted_callbacks)
        if shared:
            if any(factory is None for factory in factories):
                raise ValueError(
                    "Shared TPU callbacks require a callback_factory for local binding"
                )
            # Fail during tracing, before interface collectives, if a factory
            # accidentally captures an unpicklable recorder or local closure.
            callback_factories = pickle.dumps(factories)
            callbacks = tuple(factory(self._model) for factory in factories)
        if binding_input_digest is not None:
            # Published to shared-compile consumers, and stored with the
            # factories (the store keeps them as references, not this pickle).
            interface = ExecutableInterface(
                input_digest=binding_input_digest,
                input_specs=_tensor_specs(flat_inputs),
                argument_layouts=argument_layouts,
                model_indices=live_model_indices,
                output_treespec=output_treespec,
                callback_factories=callback_factories,
                trace_notes=tuple(notes),
            )
        record = None
        if store is not None and any(factory is None for factory in factories):
            logger.info(
                "[direct_compile] %s inserts a callback without a "
                "callback_factory; not storing it",
                graph,
            )
        elif store is not None:
            record = functools.partial(
                _record_lowered_graph,
                store,
                request,
                interface,
                tuple(ordered_mutated_positions),
                factories,
            )
        pending_compile = None
        executable = None
        donated_inputs = list(
            range(len(model_inputs), len(model_inputs) + len(kv_pool_inputs))
        )
        start = time.perf_counter()
        if async_compile:
            with dynamo_timed("direct_compile_async_submit"):
                if spmd_compiler is None:
                    pending_compile = tpu_torch_compile.async_traverse_and_compile(
                        result_tensors,
                        graph_inputs,
                        argument_layouts=argument_layouts,
                        donated_inputs=donated_inputs,
                    )
                else:
                    pending_compile = spmd_compiler.compile(
                        result_tensors,
                        graph_inputs,
                        argument_layouts=argument_layouts,
                        interface=interface,
                        graph=graph,
                        donated_inputs=donated_inputs,
                    )
            logger.info(
                "[direct_compile] native async submission %.3fs",
                time.perf_counter() - start,
            )
            if record is not None and spmd_compiler is None:
                pending_compile = _RecordingPendingCompile(pending_compile, record)
            elif record is not None:
                # The owner records with the bytes it serializes for distribution.
                pending_compile.record = record
        else:
            with dynamo_timed("direct_compile_traverse_and_compile"):
                compile_result = tpu_torch_compile.traverse_and_compile(
                    result_tensors,
                    graph_inputs,
                    argument_layouts=argument_layouts,
                    donated_inputs=donated_inputs,
                )
            executable = compile_result.executable
            logger.info(
                "[direct_compile] synchronous compilation %.3fs",
                time.perf_counter() - start,
            )
            if record is not None:
                record(executable)
        return _CompiledArtifact(
            executable=executable,
            model_inputs=tuple(model_inputs),
            model_input_sources=tuple(model_input_sources),
            kv_pool=self._kv_pool,
            tensor_inputs_key_paths=tuple(tensor_inputs_key_paths),
            tensor_inputs_traced_shapes=tensor_inputs_traced_shapes,
            output_treespec=output_treespec,
            output_count=len(output_leaves),
            mutated_input_paths=mutated_input_paths,
            callbacks=callbacks,
            pending_compile=pending_compile,
            rng_device=rng_device,
            traced_input_count=traced_input_count,
            baked_inputs=baked,
        )

    def _select_baked(
        self,
        registered_model_inputs: list[tuple[str, int]],
        extra_model_inputs: list[tuple[object, str, int]],
        model_inputs: list[torch.Tensor],
    ) -> tuple[baked_constants.BakedInput, ...]:
        """The model inputs this specialization holds as constants, in input
        order. A tensor is selected by all of its names (every registered alias
        and extra path), and copied to the host here, from its live value."""
        policy = self._bake_constants
        reason = (
            "release_model_inputs ran without refresh_model_inputs"
            if self._model_inputs_released
            else policy.ready()
        )
        if reason is not None:
            raise RuntimeError(
                f"{policy.flag}: refusing to bake the model tensors of "
                f"{self._label_name}: {reason}"
            )
        names: dict[int, list[str]] = {}
        sources: dict[int, list[tuple]] = {}
        for name, index in registered_model_inputs:
            names.setdefault(index, []).append(name)
            sources.setdefault(index, []).append(("module", self._model, name))
        for path, (parent, attr_name, index) in zip(
            self._model_extra_tensor_attrs, extra_model_inputs, strict=True
        ):
            names.setdefault(index, []).append(path)
            sources.setdefault(index, []).append(("attr", parent, attr_name))
        baked = []
        for index in sorted(names):
            rule = policy.select(tuple(names[index]), model_inputs[index])
            if rule is not None:
                baked.append(
                    baked_constants.bake(
                        index,
                        names[index][0],
                        rule,
                        model_inputs[index],
                        tuple(sources[index]),
                        policy.flag,
                    )
                )
        baked = tuple(baked)
        if not self._logged_bake:
            self._logged_bake = True
            rules: dict[str, int] = {}
            for item in baked:
                rules[item.rule] = rules.get(item.rule, 0) + 1
            logger.info(
                "[direct_compile] baked constants %s: count=%d bytes=%d digest=%s "
                "rules=%s",
                self._label_name,
                len(baked),
                sum(item.nbytes for item in baked),
                baked_constants.constants_digest(baked)[:16],
                rules,
            )
        return baked

    def _store_identity(self, key: Hashable) -> str | None:
        """The identity the store keys a graph compiled without shared
        compilation by, or None when the key can't be encoded (the graph is
        then traced and not stored)."""
        try:
            return graph_name(self._name, key)
        except (TypeError, ValueError):
            logger.warning(
                "[direct_compile] %s: specialization key without a stable "
                "identity; not using the lowered-graph store",
                self._name,
                exc_info=True,
            )
            return None

    def _lowered_graph_store(
        self, spmd_compiler: SPMDCompiler | None
    ) -> FileLoweredGraphStore | None:
        """The warmup queue's store, if this function is named and its graphs
        can be stored.

        Stored graphs have no generator-state input or output, so a uses_rng
        function is always traced; SPMD verification always traces.
        """
        if self._name is None or self._uses_rng:
            return None
        if spmd_compiler is not None and spmd_compiler.verify_spmd_safe:
            return None
        return current_lowered_graph_store()

    def _lowered_graph_request(
        self, graph: str, input_treespec: Any, bindings: _InputBindings
    ) -> LoweredGraphRequest:
        """Describe this specialization's inputs without tracing it."""
        first_names: dict[int, str] = {}
        for name, index in bindings.registered_model_inputs:
            first_names.setdefault(index, name)
        model_input_names = list(bindings.registered_model_inputs)
        for path, (_, _, index) in zip(
            self._model_extra_tensor_attrs, bindings.extra_model_inputs, strict=True
        ):
            first_names.setdefault(index, path)
            model_input_names.append((path, index))
        if bindings.rank_input_index is not None:
            first_names[bindings.rank_input_index] = "<rank>"
        # Baked model tensors are graph constants too: their values (name,
        # dtype, shape, bytes) key the stored executable.
        baked_inputs = (
            (
                (
                    "<baked-constants>",
                    "sha256",
                    baked_constants.constants_digest(bindings.baked),
                ),
            )
            if bindings.baked
            else ()
        )
        return LoweredGraphRequest(
            name=self._name,
            graph=graph,
            input_treedef=str(input_treespec),
            input_tensors=tuple(
                zip(
                    [tree_util.keystr(path) for path in bindings.tensor_paths],
                    _tensor_specs(bindings.tensor_inputs),
                    strict=True,
                )
            ),
            # Static leaves are baked into the graph, so their values are part
            # of the request even when the caller's specialization key omits
            # them.
            static_inputs=tuple(
                (tree_util.keystr(path), type(leaf).__qualname__, repr(leaf))
                for path, leaf in bindings.static_leaves
            )
            + baked_inputs,
            model_inputs=tuple(
                zip(
                    [first_names[i] for i in range(len(bindings.model_inputs))],
                    _tensor_specs(bindings.model_inputs),
                    strict=True,
                )
            ),
            model_input_names=tuple(model_input_names),
            kv_inputs=_tensor_specs(bindings.kv_pool_inputs),
            argument_layouts=tuple(
                repr(_keyed_layout(tensor)) for tensor in bindings.flat_inputs
            ),
            prune_unused_inputs=self._prune_unused_inputs,
        )

    def _artifact_from_store(
        self,
        store: FileLoweredGraphStore,
        request: LoweredGraphRequest,
        bindings: _InputBindings,
        tensor_inputs_traced_shapes: tuple[tuple[int, ...], ...],
        *,
        spmd_compiler: SPMDCompiler | None,
        input_digest: str,
    ) -> _CompiledArtifact | None:
        """Rebuild an artifact from a stored graph, or return None to trace.

        A stored graph that cannot be used here is logged as an error naming
        the graph and the reason; the graph is then traced and compiled.
        """
        try:
            stored = store.lookup(request)
        except Exception:
            logger.error(
                "[direct_compile] lowered-graph lookup failed for %s; tracing",
                request.graph,
                exc_info=True,
            )
            return None
        if stored is None:
            return None
        model_inputs = bindings.model_inputs
        interface = stored.interface
        # The check a shared-compile consumer applies to its owner's interface.
        mismatch = _interface_mismatch(
            interface,
            "stored",
            input_digest=input_digest,
            model_inputs=model_inputs,
            other_inputs=bindings.flat_inputs[len(model_inputs) :],
            prune_unused_inputs=self._prune_unused_inputs,
        )
        mutated = stored.mutated_inputs
        tensor_paths = bindings.tensor_paths
        if mismatch is None and (
            list(mutated) != sorted(set(mutated))
            or any(index < 0 or index >= len(tensor_paths) for index in mutated)
        ):
            mismatch = f"writes inputs {mutated} of {len(tensor_paths)}"
        if mismatch is None and mutated and spmd_compiler is not None:
            # Shared compilation can't write explicit inputs; tracing says so.
            mismatch = "writes explicit inputs under shared compilation"
        if mismatch is None and (
            missing := trace_notes.missing_handlers(interface.trace_notes)
        ):
            mismatch = f"no trace-note handler for {', '.join(missing)}"
        if mismatch is not None:
            logger.error(
                "[direct_compile] stored graph for %s does not fit its inputs "
                "(%s); tracing",
                request.graph,
                mismatch,
            )
            return None
        mutated_input_paths = tuple(tensor_paths[index] for index in mutated)
        retained = interface.model_indices
        try:
            # Bound as a shared-compile consumer binds its owner's factories.
            callbacks = tuple(
                factory(self._model) for factory in stored.callback_factories
            )
        except Exception:
            logger.error(
                "[direct_compile] binding the stored callbacks of %s failed; tracing",
                request.graph,
                exc_info=True,
            )
            return None
        start = time.perf_counter()
        try:
            with dynamo_timed("direct_compile_lowered_graph_load"):
                executable = load_serialized_executable(
                    stored.executable, stored.subslice_origin
                )
            fingerprint = executable.fingerprint_executable()
        except Exception:
            logger.error(
                "[direct_compile] loading the stored executable for %s failed; tracing",
                request.graph,
                exc_info=True,
            )
            return None
        if fingerprint != stored.fingerprint:
            logger.error(
                "[direct_compile] stored executable for %s loaded with "
                "fingerprint %s, expected %s; tracing",
                request.graph,
                fingerprint,
                stored.fingerprint,
            )
            return None
        logger.info(
            "[direct_compile] reused stored executable %s (%d bytes) in %.3fs",
            request.graph,
            len(stored.executable),
            time.perf_counter() - start,
        )
        trace_notes.replay(interface.trace_notes)
        pending_compile = None
        if spmd_compiler is not None:
            # Distribute the stored executable exactly like a compiled one;
            # consumers bind the factories this owner bound.
            interface = replace(
                interface,
                callback_factories=(
                    pickle.dumps(stored.callback_factories)
                    if stored.callback_factories
                    else NO_CALLBACKS
                ),
            )
            pending_compile = spmd_compiler.provide(
                request.graph, interface=interface, executable=executable
            )
            executable = None
        # Later traces of this function then clone these inputs up front.
        self._mutated_input_paths |= set(mutated_input_paths)
        return _CompiledArtifact(
            executable=executable,
            model_inputs=tuple(model_inputs[index] for index in retained),
            model_input_sources=tuple(
                bindings.model_input_sources[index] for index in retained
            ),
            kv_pool=self._kv_pool,
            tensor_inputs_key_paths=tuple(tensor_paths),
            tensor_inputs_traced_shapes=tensor_inputs_traced_shapes,
            output_treespec=interface.output_treespec,
            output_count=interface.output_treespec.num_leaves,
            mutated_input_paths=mutated_input_paths,
            callbacks=callbacks,
            pending_compile=pending_compile,
            baked_inputs=bindings.baked,
        )


class _InputBindings(NamedTuple):
    """One call's inputs as the graph binds them, collected once in
    ``_compile`` for the lowered-graph store."""

    registered_model_inputs: list[tuple[str, int]]
    extra_model_inputs: list[tuple[object, str, int]]
    model_inputs: list[torch.Tensor]
    kv_pool_inputs: list[torch.Tensor]
    tensor_paths: list[tree_util.KeyPath]
    tensor_inputs: list[torch.Tensor]
    static_leaves: list[tuple[tree_util.KeyPath, Any]]
    flat_inputs: list[torch.Tensor]
    rank_input_index: int | None
    model_input_sources: list[tuple]
    # Model inputs held as constants (bake_constants), in input order.
    baked: tuple = ()


class _RecordingPendingCompile:
    """A pending compile that offers its executable to the store when
    retrieved; ``_CompiledArtifact.wait_for_compile`` retrieves it once."""

    def __init__(self, pending: Any, record: Callable[[Any], None]) -> None:
        self._pending = pending
        self._record = record

    def get(self) -> Any:
        executable = self._pending.get()
        self._record(executable)
        return executable


def _record_lowered_graph(
    store: FileLoweredGraphStore,
    request: LoweredGraphRequest,
    interface: ExecutableInterface,
    mutated_inputs: tuple[int, ...],
    callback_factories: tuple[CallbackFactory, ...],
    executable: Any,
    serialized: bytes | None = None,
) -> None:
    """Offer a freshly traced and compiled executable to the store, reusing
    ``serialized`` if shared compilation already serialized it."""
    try:
        if not store.wants_record():
            return
        with dynamo_timed("direct_compile_lowered_graph_record"):
            if serialized is None:
                serialized = serialize_executable(executable)
            fingerprint = executable.fingerprint_executable()
        store.record(
            request,
            LoweredGraph(
                interface=interface,
                executable=serialized,
                fingerprint=fingerprint,
                subslice_origin=executable.subslice_origin(),
                mutated_inputs=mutated_inputs,
                callback_factories=callback_factories,
            ),
        )
    except Exception:
        logger.warning(
            "[direct_compile] recording the executable for %s failed",
            request.graph,
            exc_info=True,
        )


def _device_layout(tensor: torch.Tensor) -> Any:
    if tensor.device.type != "tpu":
        return None
    return torch.tpu.get_device_layout_if_materialized(tensor)


def _keyed_layout(tensor: torch.Tensor) -> Any:
    """The layout an executable is compiled for, whether or not it is materialized.

    An unmaterialized buffer compiles with the default layout (``[]``), so it
    keys like a materialized buffer that has the default layout. Otherwise the
    key would depend on whether eager work reached the buffer before tracing.
    """
    layout = _device_layout(tensor)
    if layout is None and tensor.device.type == "tpu":
        layout = tpu_torch_compile.get_default_layout(tensor.dtype, tensor.shape)
    return layout


def _argument_layouts(tensors: Sequence[torch.Tensor]) -> list[list[int]]:
    """Physical layouts in executable input order; placeholders do not retain them."""
    layouts = []
    for tensor in tensors:
        layout = _device_layout(tensor)
        layouts.append(layout[0] if layout is not None else [])
    return layouts


def _layouts_match(
    expected: Sequence[Sequence[int]], tensors: Sequence[torch.Tensor]
) -> bool:
    """Whether ``tensors`` have the layouts an executable was compiled for.

    ``[]`` compiles to the default layout, so it matches a buffer that has the
    default layout, as in ``_keyed_layout``.
    """
    if len(expected) != len(tensors):
        return False
    for layout, tensor, actual in zip(expected, tensors, _argument_layouts(tensors)):
        layout = list(layout)
        if layout == actual:
            continue
        if tensor.device.type != "tpu":
            return False
        default = list(
            tpu_torch_compile.get_default_layout(tensor.dtype, tensor.shape)[0]
        )
        if (layout or default) != (actual or default):
            return False
    return True


def _interface_mismatch(
    interface: ExecutableInterface,
    source: str,
    *,
    input_digest: str,
    model_inputs: Sequence[torch.Tensor],
    other_inputs: Sequence[torch.Tensor],
    prune_unused_inputs: bool,
) -> str | None:
    """Why an executable this process did not trace (a shared-compile
    owner's, or a stored one) cannot run on these inputs, or None.

    The inputs must be assembled in the same order (``input_digest``), the
    retained model indices must select local model inputs, and the selected
    inputs (retained model inputs, then ``other_inputs``) must have the same
    logical views and physical layouts. The reason names what changed and both
    values, labelled ``<source>_`` for the interface (``owner`` or ``stored``)
    and ``local_`` for these inputs; callers add their graph and rank context.
    """

    def changed(kind: str, field: str, expected: Any, local: Any) -> str:
        return (
            f"input {kind} changed: {source}_{field}={expected}, local_{field}={local}"
        )

    if interface.input_digest != input_digest:
        return changed("binding", "digest", interface.input_digest, input_digest)
    retained = interface.model_indices
    count = len(model_inputs)
    if (
        list(retained) != sorted(set(retained))
        or any(index < 0 or index >= count for index in retained)
        or (not prune_unused_inputs and retained != tuple(range(count)))
    ):
        return changed("selection", "model_indices", retained, f"range({count})")
    selected = [*(model_inputs[index] for index in retained), *other_inputs]
    specs = _tensor_specs(selected)
    if specs != tuple(interface.input_specs):
        return changed("views", "specs", interface.input_specs, specs)
    if not _layouts_match(interface.argument_layouts, selected):
        return changed(
            "layouts",
            "layouts",
            interface.argument_layouts,
            _argument_layouts(selected),
        )
    return None


@contextmanager
def _trace_forward_context(call: Any, trace_call: Any) -> Iterator[None]:
    """Point the published MoE padded-row bound at the traced ForwardBatch.

    The serving forward context binds ``moe_num_token_non_padded`` to the live
    batch, whose tensors are runtime values, not graph inputs. Tracing through
    that getter would capture the live tensor as an argument the executable is
    never given. Rebind it to the reconstructed batch, so the bound comes from
    the same placeholder leaf that serving later feeds from its own batch.
    """
    from sglang.srt.model_executor.forward_context import (
        forward_context,
        get_forward_context,
        has_forward_context,
    )

    getter = (
        get_forward_context().moe_num_token_non_padded
        if has_forward_context()
        else None
    )
    owner = getattr(getter, "__self__", None)
    if not isinstance(owner, ForwardBatch):
        yield
        return

    def is_batch(value: Any) -> bool:
        return isinstance(value, ForwardBatch)

    live = tree_util.tree_leaves(call, is_leaf=is_batch)
    traced = tree_util.tree_leaves(trace_call, is_leaf=is_batch)
    pairs = [(a, b) for a, b in zip(live, traced, strict=True) if is_batch(a)]
    match = [b for a, b in pairs if a is owner]
    if not match and len(pairs) == 1:
        # precompile/warmup_async may hand _compile a tree_map copy of the batch.
        match = [pairs[0][1]]
    if not match:
        # Otherwise leave it; tracing then fails loudly on the captured tensor
        # rather than masking with another batch's bound.
        yield
        return
    ctx = replace(
        get_forward_context(),
        moe_num_token_non_padded=types.MethodType(getter.__func__, match[0]),
    )
    with forward_context(ctx):
        yield


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """The in-place version counter, or None when the tensor has none."""
    try:
        return tensor._version
    except RuntimeError:  # Inference tensors carry no version counter.
        return None


def _tensor_specs(tensors: Sequence[torch.Tensor]) -> tuple[InputSpec, ...]:
    """The logical views of ``tensors``, as an ``ExecutableInterface`` records them."""
    return tuple(
        InputSpec(
            tuple(tensor.shape),
            str(tensor.dtype),
            tuple(tensor.stride()),
            tensor.storage_offset(),
        )
        for tensor in tensors
    )


def _kv_swap_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_SWAP.get()


def _fast_runner_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER.get()


# One engagement line per process and outcome.
_LOGGED_FAST_RUNNER: set = set()


def _prefix_cache_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE.get()


def _launch_inputs_fast_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST.get()


def _step_getter(key: Any) -> tuple[tuple, Callable[[Any], Any]] | None:
    """One key path step as (its identity, its getter), the getter as _leaf_getter
    builds it; None for a step _leaf_getter leaves to _get_path. The identity
    carries the key type: SequenceKey(0) and DictKey(0) are different reads."""
    if isinstance(key, tree_util.SequenceKey):
        return ("seq", key.idx), operator.itemgetter(key.idx)
    if isinstance(key, tree_util.DictKey):
        return ("dict", key.key), operator.itemgetter(key.key)
    if isinstance(key, tree_util.GetAttrKey) and "." not in key.name:
        return ("attr", key.name), operator.attrgetter(key.name)
    return None


def _shared_prefix_program(
    paths: Sequence[tree_util.KeyPath],
) -> tuple[tuple, tuple]:
    """SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST: the leaves' getters as one program that
    reads each distinct key path prefix once per call. Returns ``(steps, leaf
    slots)``: step ``i`` fills slot ``i + 1`` with ``getter(slots[source])``, slot
    0 is the call, and leaf ``j`` is ``slots[leaf_slots[j]]``. The same reads as
    the per-leaf getters, minus the repeats (a shared prefix such as the attention
    metadata, or its packed_bases property, is read once instead of per leaf)."""
    slot_of: dict[tuple, int] = {(): 0}
    steps: list[tuple[int, Callable[[Any], Any]]] = []
    leaf_slots: list[int] = []
    for path in paths:
        reads = [_step_getter(key) for key in path]
        if any(read is None for read in reads):
            # A dotted attribute name: _get_path from the call, as _leaf_getter.
            steps.append((0, functools.partial(_get_path, path=path)))
            leaf_slots.append(len(steps))
            continue
        prefix: tuple = ()
        slot = 0
        for step_id, getter in reads:
            prefix = (*prefix, step_id)
            known = slot_of.get(prefix)
            if known is None:
                steps.append((slot, getter))
                known = slot_of[prefix] = len(steps)
            slot = known
        leaf_slots.append(slot)
    return tuple(steps), tuple(leaf_slots)


def _leaf_getter(path: tree_util.KeyPath) -> Callable[[Any], Any]:
    """_get_path(value, path) as one prebuilt callable: the same subscripts and
    attribute reads, without re-dispatching on the key types every call."""
    steps: list[Callable[[Any], Any]] = []
    for key in path:
        if isinstance(key, tree_util.SequenceKey):
            steps.append(operator.itemgetter(key.idx))
        elif isinstance(key, tree_util.DictKey):
            steps.append(operator.itemgetter(key.key))
        elif isinstance(key, tree_util.GetAttrKey) and "." not in key.name:
            # attrgetter would split a dotted name into nested reads.
            steps.append(operator.attrgetter(key.name))
        else:
            return functools.partial(_get_path, path=path)
    if len(steps) == 1:
        return steps[0]
    chain = tuple(steps)

    def get(value: Any) -> Any:
        for step in chain:
            value = step(value)
        return value

    return get


_LAUNCH_LABEL_CHARS = 240
# Zero-element input/output names logged per executable (launch census).
_EMPTY_NAMES_LOGGED = 16


def _fn_label(fn: Callable[..., Any], model: torch.nn.Module | None) -> str:
    """A readable label for a direct_compile function passed without name=:
    the model class (when bound) plus the function's qualified name."""
    target = fn
    while isinstance(target, functools.partial):
        target = target.func
    target = getattr(target, "__func__", target)
    qual = getattr(target, "__qualname__", None) or type(target).__name__
    owner = type(model).__name__ if model is not None else None
    if owner and qual != owner and not qual.startswith(owner + "."):
        return f"{owner}.{qual}"
    return qual


@dataclass
class _CompiledArtifact:
    """Wrap a TorchTPU PJRT executable with input/output/mutation handling."""

    executable: Any
    model_inputs: tuple[torch.Tensor, ...]
    kv_pool: KVPool | None
    tensor_inputs_key_paths: tuple[tree_util.KeyPath, ...]
    tensor_inputs_traced_shapes: tuple[tuple[int, ...], ...]
    output_treespec: Any
    output_count: int
    mutated_input_paths: tuple[tree_util.KeyPath, ...] = ()
    callbacks: tuple[Callable[[torch.Tensor], None], ...] = ()
    pending_compile: Any | None = None
    rng_device: torch.device | None = None
    # Aligned with model_inputs: ("module", name) | ("attr", owner, name) | ("keep",).
    model_input_sources: tuple = ()
    # (shape, dtype, device, layout) per model input while released.
    released_input_specs: tuple | None = None
    # SPMD consumer before bind(): (model_inputs, flat_inputs) lists its bind
    # closure reads; their model-input entries are released/refreshed in place.
    unbound_inputs: tuple | None = None
    # SGLANG_TPU_DIRECT_COMPILE_KV_SWAP: hand KV outputs back by swapping the
    # pool's references when nothing else holds the old tensors (kv_handback.py).
    kv_handback: Any | None = None
    # Launch census, logged once at first execute (see _log_launch_inputs).
    launch_label: str = ""
    traced_input_count: int | None = None
    logged_launch: bool = False
    # Pre-bound C++ runner (SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER) and the
    # executable it was built for: async and shared compiles resolve it late.
    use_fast_runner: bool = field(default_factory=_fast_runner_enabled)
    fast_runner: Any | None = None
    fast_runner_executable: Any | None = None
    # SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE: (model_inputs, tensor_inputs_key_paths,
    # ((leaf getter, traced shape), ...)), rebuilt whenever either tuple is
    # replaced (release/refresh_model_inputs, SPMD bind); outcomes logged once.
    use_prefix_cache: bool = field(default_factory=_prefix_cache_enabled)
    # SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST: the plan's leaves resolved through
    # _shared_prefix_program (only with the prefix cache).
    use_shared_prefixes: bool = field(default_factory=_launch_inputs_fast_enabled)
    launch_plan: tuple | None = None
    logged_prefix: set = field(default_factory=set)
    # bake_constants: the model inputs this executable holds as constants.
    baked_inputs: tuple = ()

    def __post_init__(self) -> None:
        if (
            self.kv_handback is None
            and _kv_swap_enabled()
            and KVHandback.supported(self.kv_pool)
        ):
            self.kv_handback = KVHandback(self.kv_pool)

    def wait_for_compile(self) -> None:
        if self.pending_compile is not None:
            start = time.perf_counter()
            self.executable = self.pending_compile.get()
            self.pending_compile = None
            logger.info(
                "[direct_compile] native async resolution %.3fs",
                time.perf_counter() - start,
            )

    def _fast_runner(self) -> Any | None:
        """The pre-bound runner for the current executable, built on first use; None
        when the executable is not a LoadedExecutableWithMetadata (execute then)."""
        if self.fast_runner_executable is not self.executable:
            executable = self.executable
            used = isinstance(
                executable, tpu_torch_compile.LoadedExecutableWithMetadata
            )
            self.fast_runner = (
                tpu_torch_compile.make_compiled_runner(executable, (), None, False)
                if used
                else None
            )
            self.fast_runner_executable = executable
            if used not in _LOGGED_FAST_RUNNER:
                _LOGGED_FAST_RUNNER.add(used)
                logger.info(
                    "[direct_compile] site=fast_runner executable=%s used=%s",
                    type(executable).__name__,
                    used,
                )
        return self.fast_runner

    def _log_launch_inputs(self, bound: int, kv: int) -> None:
        """Once per executable: how many inputs each launch binds. flat counts
        the traced inputs (model + KV pool + tensor leaves) before
        prune_unused_inputs; bound is what execute() receives (RNG state
        excluded); dead = flat - bound = model inputs pruned as unused."""
        self.logged_launch = True
        flat = self.traced_input_count
        logger.info(
            "[direct_compile] launch inputs graph=%s flat=%s model=%d kv=%d "
            "tensors=%d bound=%d dead=%s (dead = pruned unused model inputs)",
            self.launch_label or "?",
            "unknown" if flat is None else flat,
            len(self.model_inputs),
            kv,
            len(self.tensor_inputs_key_paths),
            bound,
            "unknown" if flat is None else flat - bound,
        )

    def _log_baked(self, bound: int) -> None:
        """Once per executable: the model inputs it holds as constants."""
        baked = len(self.baked_inputs)
        logger.info(
            "[dsv41] site=bake_small_constants used=True baked=%d bytes=%d "
            "inputs=%d/%d graph=%s",
            baked,
            sum(item.nbytes for item in self.baked_inputs),
            bound,
            bound + baked,
            self.launch_label or "?",
        )

    def _input_names(
        self, inputs: Sequence[torch.Tensor], kv_pool_inputs: Sequence[torch.Tensor]
    ) -> list[str]:
        """A label per bound input: model source name, kv[i], or the leaf path."""
        names: list[str] = []
        for index in range(len(self.model_inputs)):
            source = (
                self.model_input_sources[index]
                if index < len(self.model_input_sources)
                else ()
            )
            if source[:1] == ("module",):
                names.append(f"model:{source[1]}")
            elif source[:1] == ("attr",):
                names.append(f"attr:{type(source[1]).__name__}.{source[2]}")
            else:
                names.append(f"model[{index}]")
        names.extend(f"kv[{index}]" for index in range(len(kv_pool_inputs)))
        names.extend(
            "leaf:" + tree_util.keystr(path) for path in self.tensor_inputs_key_paths
        )
        names.extend(f"extra[{index}]" for index in range(len(inputs) - len(names)))
        return names

    def _log_empty_tensors(
        self,
        kind: str,
        tensors: Sequence[Any],
        names_fn: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        """Once per executable: the zero-element tensors a launch binds or
        returns, by dtype, with the first names. Each one the runner wraps is a
        per-launch eager view; this names which ones they are."""
        empty = [
            (index, tensor)
            for index, tensor in enumerate(tensors)
            if isinstance(tensor, torch.Tensor) and tensor.numel() == 0
        ]
        if not empty:
            return
        by_dtype: dict[str, int] = {}
        for _, tensor in empty:
            key = str(tensor.dtype).removeprefix("torch.")
            by_dtype[key] = by_dtype.get(key, 0) + 1
        names = names_fn() if names_fn is not None else ()
        labels = [
            names[index] if index < len(names) else f"#{index}"
            for index, _ in empty[:_EMPTY_NAMES_LOGGED]
        ]
        logger.info(
            "[direct_compile] empty %s graph=%s count=%d/%d dtypes=%s first=%s",
            kind,
            self.launch_label or "?",
            len(empty),
            len(tensors),
            by_dtype,
            labels,
        )

    def _prefix_skip_reason(self, model_inputs: Any) -> str | None:
        """Why this launch cannot use the static prefix (None: it can)."""
        if self.rng_device is not None:
            return "rng_graph"
        if self.released_input_specs is not None:
            return "model_inputs_released"
        if type(model_inputs) is not tuple:
            return "model_inputs_not_tuple"
        return None

    def _launch_plan(self) -> tuple:
        # Keyed on the leaf paths and traced shapes only. It holds no model
        # input, so release/refresh never leave old weights pinned here.
        plan = self.launch_plan
        if (
            plan is None
            or plan[0] is not self.tensor_inputs_key_paths
            or plan[1] is not self.tensor_inputs_traced_shapes
        ):
            leaves = tuple(
                zip(
                    map(_leaf_getter, self.tensor_inputs_key_paths),
                    self.tensor_inputs_traced_shapes,
                )
            )
            shared = (
                _shared_prefix_program(self.tensor_inputs_key_paths)
                + (self.tensor_inputs_traced_shapes,)
                if self.use_shared_prefixes
                else None
            )
            plan = (
                self.tensor_inputs_key_paths,
                self.tensor_inputs_traced_shapes,
                leaves,
                shared,
            )
            self.launch_plan = plan
        return plan

    @staticmethod
    def _planned_tensor_inputs(call: Any, leaves: tuple) -> list | None:
        """The per-call tensor leaves through prebuilt getters, with the same
        type and shape checks as _append_tensor_inputs; None when any leaf
        fails (that walk then raises its precise error)."""
        values = []
        for getter, traced_shape in leaves:
            try:
                value = getter(call)
            except Exception:
                return None
            # torch.Size compares element-wise with the traced tuple.
            if not _is_tpu_tensor(value) or value.shape != traced_shape:
                return None
            values.append(value)
        return values

    @staticmethod
    def _shared_tensor_inputs(call: Any, program: tuple) -> list | None:
        """_planned_tensor_inputs through a _shared_prefix_program: the same leaves
        and checks; None when any read or check fails (the walk then raises)."""
        steps, leaf_slots, traced_shapes = program
        slots = [call]
        append = slots.append
        try:
            for source, getter in steps:
                append(getter(slots[source]))
        except Exception:
            return None
        values = []
        for slot, traced_shape in zip(leaf_slots, traced_shapes):
            value = slots[slot]
            if not _is_tpu_tensor(value) or value.shape != traced_shape:
                return None
            values.append(value)
        return values

    def _log_prefix(self, why: str | None, static: int, total: int) -> None:
        outcome = (why is None, why)
        if outcome in self.logged_prefix:
            return
        self.logged_prefix.add(outcome)
        logger.info(
            "[dsv41] site=direct_prefix_cache used=%s why=%s inputs=%d/%d graph=%s",
            why is None,
            why or "static_prefix_and_leaf_getters",
            static,
            total,
            self.launch_label or "?",
        )

    def _append_tensor_inputs(self, call: Any, inputs: list) -> None:
        # Resolve explicit inputs by path, similar to Dynamo sources.
        for path, traced_shape in zip(
            self.tensor_inputs_key_paths, self.tensor_inputs_traced_shapes
        ):
            try:
                value = _get_path(call, path)
            except (IndexError, KeyError, AttributeError) as exc:
                # The raw error names only the failing subscript, not which
                # input it belongs to, and the traceback stops inside the
                # generic walker. A caller that reshapes the call between
                # tracing and replay cannot act on that.
                raise ValueError(
                    "A direct_compile tensor input disappeared at runtime: "
                    f"{tree_util.keystr(path)}, traced as {traced_shape}, is no "
                    f"longer reachable ({type(exc).__name__}: {exc}). Runtime "
                    f"call: {len(call[0])} positional, kwargs {sorted(call[1])}. "
                    "Traced tensor inputs: "
                    f"{[tree_util.keystr(p) for p in self.tensor_inputs_key_paths]}"
                ) from exc
            if not _is_tpu_tensor(value):
                raise TypeError(
                    "A direct_compile tensor input changed type at runtime: "
                    f"{tree_util.keystr(path)} was traced as a TPU tensor but is "
                    f"now {type(value).__name__}"
                )
            if tuple(value.shape) != traced_shape:
                # A mismatched buffer corrupts the launch (XLA e0102): the
                # specialization key failed to distinguish this call.
                raise ValueError(
                    "A direct_compile tensor input changed shape at runtime: "
                    f"{tree_util.keystr(path)} was traced as {traced_shape} but "
                    f"is now {tuple(value.shape)} ({value.dtype}). The "
                    "specialization key does not cover whatever varies here."
                )
            inputs.append(value)

    def __call__(
        self,
        call: tuple[tuple[Any, ...], dict[str, Any]] | None,
        leaves: Sequence[torch.Tensor] | None = None,
    ) -> Any:
        """Launch on ``call``'s tensor leaves, or on ``leaves`` already bound in
        tensor_inputs_key_paths order (SGLANG_TPU_DSV41_LEAN_VERIFY; ``call``
        None): the same inputs list either way."""
        self.wait_for_compile()
        given = leaves
        kv_pool_inputs = self.kv_pool.get_state() if self.kv_pool is not None else []
        # One snapshot of the model inputs per launch, as the list path takes.
        model_inputs = self.model_inputs
        why = self._prefix_skip_reason(model_inputs) if self.use_prefix_cache else None
        if self.use_prefix_cache and why is None:
            # The model-input tuple is the static prefix as is; only the KV state
            # (re-read above) and the per-call leaves are new each launch.
            if given is None:
                _, _, planned, shared = self._launch_plan()
                leaves = (
                    self._planned_tensor_inputs(call, planned)
                    if shared is None
                    else self._shared_tensor_inputs(call, shared)
                )
                if leaves is None:
                    leaves = []
                    self._append_tensor_inputs(call, leaves)
            from sglang_tpu.envs import host3_fast_enabled

            if host3_fast_enabled():
                inputs = (*model_inputs, *kv_pool_inputs, *leaves)
            else:
                inputs = model_inputs + tuple(kv_pool_inputs) + tuple(leaves)
            del leaves
            self._log_prefix(None, len(model_inputs), len(inputs))
        else:
            inputs = [*model_inputs, *kv_pool_inputs]
            if given is None:
                self._append_tensor_inputs(call, inputs)
            else:
                inputs.extend(given)
            if self.use_prefix_cache:
                self._log_prefix(why, len(model_inputs), len(inputs))

        log_census = not self.logged_launch
        if log_census:
            self._log_launch_inputs(len(inputs), len(kv_pool_inputs))
            if self.baked_inputs:
                self._log_baked(len(inputs))
            self._log_empty_tensors(
                "inputs", inputs, lambda: self._input_names(inputs, kv_pool_inputs)
            )

        if self.rng_device is None:
            runner = self._fast_runner() if self.use_fast_runner else None
            if runner is not None:
                # The argument form torch_tpu's own wrapper passes (a tuple).
                outputs = runner(inputs if type(inputs) is tuple else tuple(inputs))
            else:
                outputs = tpu_torch_compile.execute(
                    self.executable, inputs if type(inputs) is list else list(inputs)
                )
        else:
            generator = torch.tpu.default_generators[self.rng_device.index or 0]
            with tpu_torch_compile.MultiGeneratorLocker([generator]):
                inputs.append(tpu_torch_compile.get_device_state_tensor(generator))
                outputs = tpu_torch_compile.execute(self.executable, inputs)
                tpu_torch_compile.set_device_state_tensor(generator, outputs[-1])
                outputs = outputs[:-1]

        if log_census:
            self._log_empty_tensors("outputs", outputs)
        # A short output list would otherwise skip KV rebinds silently; the
        # executable may come from a store rather than this trace.
        expected = (
            self.output_count
            + len(kv_pool_inputs)
            + len(self.mutated_input_paths)
            + len(self.callbacks)
        )
        if len(outputs) != expected:
            raise RuntimeError(
                "direct_compile executable output count changed: "
                f"expected={expected} (outputs={self.output_count}, "
                f"kv={len(kv_pool_inputs)}, "
                f"mutated={len(self.mutated_input_paths)}, "
                f"callbacks={len(self.callbacks)}) actual={len(outputs)}"
            )
        # Hand the updated KV state back to the live pool tensors.
        if not torch.is_grad_enabled():
            kv_outputs = outputs[self.output_count :]
            if self.kv_handback is not None:
                # The handback reads reference counts: drop this call's own
                # second list of the pool tensors first.
                del inputs
                self.kv_handback(kv_pool_inputs, kv_outputs[: len(kv_pool_inputs)])
            else:
                for tensor, replacement in zip(kv_pool_inputs, kv_outputs):
                    rebind_tensor(tensor, replacement)
            mutated_start = self.output_count + len(kv_pool_inputs)
            for path, replacement in zip(
                self.mutated_input_paths,
                outputs[mutated_start : mutated_start + len(self.mutated_input_paths)],
                strict=True,
            ):
                target = (
                    _get_path(call, path)
                    if given is None
                    else given[self.tensor_inputs_key_paths.index(path)]
                )
                target.copy_(replacement)
        else:
            with torch.no_grad():
                kv_outputs = outputs[self.output_count :]
                if self.kv_handback is not None:
                    # The handback reads reference counts: drop this call's own
                    # second list of the pool tensors first.
                    del inputs
                    self.kv_handback(kv_pool_inputs, kv_outputs[: len(kv_pool_inputs)])
                else:
                    for tensor, replacement in zip(kv_pool_inputs, kv_outputs):
                        rebind_tensor(tensor, replacement)
                mutated_start = self.output_count + len(kv_pool_inputs)
                for path, replacement in zip(
                    self.mutated_input_paths,
                    outputs[
                        mutated_start : mutated_start + len(self.mutated_input_paths)
                    ],
                    strict=True,
                ):
                    target = (
                        _get_path(call, path)
                        if given is None
                        else given[self.tensor_inputs_key_paths.index(path)]
                    )
                    target.copy_(replacement)

        callback_outputs = outputs[
            self.output_count + len(kv_pool_inputs) + len(self.mutated_input_paths) :
        ]
        for callback, tensor in zip(self.callbacks, callback_outputs):
            callback(tensor)

        return tree_util.tree_unflatten(
            self.output_treespec, outputs[: self.output_count]
        )


def _host_resident(tensor: Any) -> bool:
    """A registered tensor that lives in host memory (e.g. the DSV4.1 host Engram tables, ~92 GB each): no device
    graph can read it, and lifting it as a graph argument makes XLA place it in HBM."""
    device = getattr(tensor, "device", None)
    return device is not None and device.type == "cpu"


def _live_model_input_indices(
    result_tensors: list[torch.Tensor],
    graph_inputs: list[torch.Tensor],
    model_input_count: int,
    device_resident: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Find model arguments used by the deferred graph, once per specialization.

    TorchTPU's traversal accepts a superset of the graph's inputs, retaining
    unused model weights/buffers as executable arguments. Its MLIR exporter
    preserves that argument order, so argument uses identify pruning candidates.
    Validate those candidates against the original deferred graph: lowering can
    discard operands that traversal still requires. Recompile through the normal
    compile cache; neither the model computation nor the MLIR is rewritten.
    """
    if model_input_count == 0:
        return ()

    from jax._src.interpreters import mlir
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import stablehlo

    lowered = tpu_torch_compile.build_mlir(result_tensors, graph_inputs)
    # TorchTPU and JAXlib can embed different MLIR/CHLO versions. Native
    # bytecode is not a portable interchange format (e.g. top_k's is_stable
    # property changed its encoding). TorchTPU's versioned export legalizes
    # CHLO before serializing; deserialize it into JAXlib's own dialect version.
    bytecode = tpu_torch_compile.serialize_mlir_portable_artifact(lowered)
    del lowered
    with mlir.make_ir_context() as context:
        module = stablehlo.deserialize_portable_artifact(context, bytecode)
        entry = ir.SymbolTable(module.operation)["main"]
        arguments = entry.regions[0].blocks[0].arguments
        if len(arguments) != len(graph_inputs):
            raise RuntimeError(
                "TorchTPU MLIR input count changed during model-input pruning: "
                f"expected {len(graph_inputs)}, got {len(arguments)}"
            )
        live_model_indices = tuple(
            index for index in range(model_input_count) if any(arguments[index].uses)
        )

    if len(live_model_indices) == model_input_count:
        return live_model_indices

    compact_inputs = [graph_inputs[index] for index in live_model_indices]
    compact_inputs.extend(graph_inputs[model_input_count:])
    try:
        # For example, integer isnan lowers to a constant but its deferred node
        # still references the integer input. Validate before traverse_and_compile,
        # whose argument validation can abort the process on a missing dependency.
        lowered = tpu_torch_compile.build_mlir(result_tensors, compact_inputs)
    except RuntimeError as error:
        if "identified an argument that was not provided" not in str(error):
            raise
        return _retain_on_missing_input(
            result_tensors,
            graph_inputs,
            model_input_count,
            live_model_indices,
            device_resident,
            error,
        )
    del lowered
    return live_model_indices


def _retain_on_missing_input(
    result_tensors: list[torch.Tensor],
    graph_inputs: list[torch.Tensor],
    model_input_count: int,
    live_model_indices: tuple[int, ...],
    device_resident: tuple[int, ...] | None,
    error: Exception,
) -> tuple[int, ...]:
    """The model inputs to retain when the live-only input list fails validation.

    Deferred traversal needs an input that lowering discarded. Before retaining
    every model input, retain every DEVICE-resident one and drop only the
    host-resident tensors: retaining those put the DSV4.1 host Engram tables
    (2 x 91.6 GB) into an in-graph decode program, which then fails with
    CompileTimeHbmOom (hundreds of GB of HLO temporaries).
    """
    reason = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
    if device_resident is not None and len(device_resident) < model_input_count:
        keep = tuple(sorted(set(live_model_indices) | set(device_resident)))
        compact_inputs = [graph_inputs[index] for index in keep]
        compact_inputs.extend(graph_inputs[model_input_count:])
        try:
            lowered = tpu_torch_compile.build_mlir(result_tensors, compact_inputs)
        except RuntimeError as retry_error:
            if "identified an argument that was not provided" not in str(retry_error):
                raise
        else:
            del lowered
            logger.info(
                "[direct_compile] retaining %d/%d model inputs: deferred traversal requires "
                "an input discarded by MLIR lowering (%s); every device-resident input kept, "
                "%d host-resident dropped",
                len(keep),
                model_input_count,
                reason,
                model_input_count - len(device_resident),
            )
            return keep
    host = 0 if device_resident is None else model_input_count - len(device_resident)
    logger.warning(
        "[direct_compile] retaining all %d model inputs: deferred traversal "
        "requires an input discarded by MLIR lowering (%s)%s",
        model_input_count,
        reason,
        f"; {host} of them are host-resident" if host else "",
    )
    return tuple(range(model_input_count))


def _get_path(value: Any, path: tree_util.KeyPath) -> Any:
    """Resolve a JAX key path."""
    for key in path:
        if isinstance(key, tree_util.SequenceKey):
            value = value[key.idx]
        elif isinstance(key, tree_util.DictKey):
            value = value[key.key]
        elif isinstance(key, tree_util.GetAttrKey):
            value = getattr(value, key.name)
        else:
            raise TypeError(f"Unsupported JAX key type: {type(key).__name__}")
    return value


def _selector_path(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    selector: str,
) -> tree_util.KeyPath:
    """Map an ignored or mutated selector to a path through ``(args, kwargs)``.

    For ``fn(value, batch)``, ``batch.seq_lens_cpu`` resolves to
    ``(args, kwargs)[0][1].seq_lens_cpu`` when positional, or
    ``(args, kwargs)[1]["batch"].seq_lens_cpu`` when passed by keyword.
    """
    root, *attributes = selector.split(".")
    positional_names = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if root in kwargs:
        path = (tree_util.SequenceKey(1), tree_util.DictKey(root))
    elif root in positional_names and positional_names.index(root) < len(args):
        path = (
            tree_util.SequenceKey(0),
            tree_util.SequenceKey(positional_names.index(root)),
        )
    else:
        raise ValueError(f"Argument selector {selector!r} is not explicitly supplied")
    return (*path, *(tree_util.GetAttrKey(name) for name in attributes))


def _is_tpu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "tpu"


def _register_hidden_states_pytree(cls: type) -> None:
    """Only expose hidden_states for draft model compilation.

    All other fields are unused by the compiled draft model forward.
    """
    field_names = tuple(field.name for field in fields(cls))
    tree_util.register_dataclass(
        cls,
        data_fields=("hidden_states",),
        meta_fields=(),
        drop_fields=tuple(name for name in field_names if name != "hidden_states"),
    )


_register_hidden_states_pytree(EagleDraftInput)
_register_hidden_states_pytree(EagleDraftExtendInput)
_register_hidden_states_pytree(DFlashDraftInputV2)
tree_util.register_dataclass(DFlashVerifyInput)
