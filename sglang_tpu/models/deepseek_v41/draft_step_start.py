# SPDX-License-Identifier: Apache-2.0
"""Step start in draft (SGLANG_TPU_DSV41_STEP_START_IN_DRAFT): the busy step's step-start op
inside the draft program.

Without the flag, a busy decode step launches the step-start op (block_spec_worker
``_select_busy_step_start_rows``: the held relay, ``select_step_rows_packed`` and
the draft / verify row fields, ``spec_ops.step_start_fields_op``) as its own
program before the draft program. With the flag, the draft program carries the
step-start's inputs (``StepStartCarry``, on the attention metadata) and runs the
same bodies in its trace (``expand``) before the model: the held relay's
``decode_relay_step``, ``select_step_rows_packed`` and the draft's row fields
(``_row_fields_tensors``) on the draft block's positions / slots. The draft
program returns the relayed history / buffers and the ``StepStartRows``
(verify rows, ring rows) for the verify and commit; the verify forward expands
its own row fields inside its own program.

The bodies are the separate op's functions on the same values, so every output
is bitwise the separate op's. What is static in the trace (the relay's commit
op and pad shift, the arguments' non-tensor values, the draft layout) is the
carry's pytree context and enters the draft's specialization key (``key``), so
two carries that trace differently never share a compiled program.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import torch
from torch.utils import _pytree as pytree


class _Split(NamedTuple):
    """A pytree split into its tensor leaves and a hashable static rest."""

    tensors: tuple
    static: tuple


def _split(value: Any) -> _Split:
    # JAX's tree utilities: a hashable treedef (the static part is pytree aux data
    # and a specialization-key part); torch tensors are leaves to it.
    from jax import tree_util

    leaves, spec = tree_util.tree_flatten(value)
    tensors = tuple(leaf for leaf in leaves if isinstance(leaf, torch.Tensor))
    rest = tuple(None if isinstance(leaf, torch.Tensor) else leaf for leaf in leaves)
    return _Split(tensors, (spec, rest))


def _join(tensors: tuple, static: tuple) -> Any:
    from jax import tree_util

    spec, rest = static
    it = iter(tensors)
    leaves = [next(it) if leaf is None else leaf for leaf in rest]
    return tree_util.tree_unflatten(spec, leaves)


class StepStartCarry:
    """The step-start op's inputs for the draft program to expand in its trace.

    Tensors (pytree children): the held relay's remaining arguments, the
    step-start arguments, the draft forward's row-field buffers. Static (pytree
    context): the relay's (commit, mm_pad_shift) or None, the relay / step-start
    share spec, both argument lists' non-tensor values, the draft layout."""

    __slots__ = ("relay", "step", "draft_buffers", "relay_key", "shares", "layout")

    def __init__(
        self,
        *,
        relay_args: Optional[tuple],
        relay_key: Optional[tuple],
        shares: str,
        step_args: tuple,
        draft_buffers: tuple,
        draft_layout: str,
    ):
        if (relay_args is None) != (relay_key is None):
            raise ValueError("relay_args and relay_key come together")
        self.relay = None if relay_args is None else _split(tuple(relay_args))
        self.step = _split(tuple(step_args))
        self.draft_buffers = tuple(draft_buffers)
        if not all(isinstance(t, torch.Tensor) for t in self.draft_buffers):
            raise TypeError("draft row-field buffers must be tensors")
        self.relay_key = relay_key
        self.shares = shares
        self.layout = draft_layout

    @property
    def held(self) -> bool:
        return self.relay is not None

    # The JAX keyed pytree's child names (direct_compile resolves each leaf of a
    # call through its key path with getattr, so these must exist).
    @property
    def relay_tensors(self) -> tuple:
        return () if self.relay is None else self.relay.tensors

    @property
    def step_tensors(self) -> tuple:
        return self.step.tensors

    def static(self) -> tuple:
        return (
            self.relay_key,
            None if self.relay is None else self.relay.static,
            self.shares,
            self.step.static,
            self.layout,
        )

    def tensors(self) -> tuple:
        return (
            () if self.relay is None else self.relay.tensors,
            self.step.tensors,
            self.draft_buffers,
        )

    def relay_args(self) -> Optional[tuple]:
        return None if self.relay is None else _join(*self.relay)

    def step_args(self) -> tuple:
        return _join(*self.step)


def _flatten(carry: StepStartCarry):
    return list(carry.tensors()), carry.static()


def _unflatten(children, context) -> StepStartCarry:
    relay_tensors, step_tensors, draft_buffers = children
    relay_key, relay_static, shares, step_static, layout = context
    carry = object.__new__(StepStartCarry)
    carry.relay = (
        None if relay_static is None else _Split(tuple(relay_tensors), relay_static)
    )
    carry.step = _Split(tuple(step_tensors), step_static)
    carry.draft_buffers = tuple(draft_buffers)
    carry.relay_key = relay_key
    carry.shares = shares
    carry.layout = layout
    return carry


pytree.register_pytree_node(StepStartCarry, _flatten, _unflatten)


def _register_jax_pytree() -> None:
    """The metadata pytree (attention_backend) is flattened with JAX's tree
    utilities and direct_compile resolves leaves by GetAttr / Sequence keys."""
    try:
        from jax import tree_util
    except ModuleNotFoundError:  # CPU unit tests without JAX
        return

    def flatten(carry):
        relay, step, buffers = carry.tensors()
        return (
            (
                (tree_util.GetAttrKey("relay_tensors"), relay),
                (tree_util.GetAttrKey("step_tensors"), step),
                (tree_util.GetAttrKey("draft_buffers"), buffers),
            ),
            carry.static(),
        )

    def unflatten(static, children):
        return _unflatten(list(children), static)

    tree_util.register_pytree_with_keys(StepStartCarry, flatten, unflatten)


_register_jax_pytree()


def _signature(tensors) -> tuple:
    return tuple((tuple(t.shape), str(t.dtype)) for t in pytree.tree_leaves(tensors))


def key(carry: Optional[StepStartCarry]) -> tuple:
    """Specialization key for the fused draft step-start inputs: everything the
    trace bakes in (the static context) plus every carried tensor's shape and
    dtype. ``(None,)`` for a draft without a carry."""
    if carry is None:
        return (None,)
    relay_key = carry.relay_key
    if relay_key is not None:
        commit, mm_pad_shift = relay_key
        # The commit op is a module-level compiled op: name it, do not hash it.
        relay_key = (getattr(commit, "__qualname__", repr(commit)), mm_pad_shift)
    spec_free = (
        relay_key,
        None if carry.relay is None else carry.relay.static[1],
        carry.shares,
        carry.step.static[1],
        carry.layout,
    )
    return ("step_start_in_draft", spec_free, _signature(carry.tensors()))


class Expanded(NamedTuple):
    """The step-start op's outputs, computed in the draft trace."""

    relayed: Any  # (history, seq_buf, tok_buf) of decode_relay_step, or None
    start: Any  # spec_types.StepStartRows
    draft_fields: Any  # _row_fields_tensors on the draft block


def expand(carry: StepStartCarry, row_fields_fn) -> Expanded:
    """The step-start op's bodies on the carry, in order: the held relay
    (decode_relay_step), select_step_rows_packed, the draft row fields. The
    functions are the separate ops' own (``__wrapped__``), so each value is that
    op's bitwise."""
    from sglang_tpu.experimental.speculative import relay_pad, spec_ops

    relayed = None
    if carry.held:
        commit, mm_pad_shift = carry.relay_key
        relay_fn = relay_pad.decode_relay_op(commit, mm_pad_shift).__wrapped__
        step_args = carry.step_args()
        relayed = relay_fn(
            *relay_pad.unshare_step_args(carry.relay_args(), carry.shares, step_args)
        )
    start = spec_ops.select_step_rows_packed.__wrapped__(*carry.step_args())
    block = start.draft_inputs
    draft_fields = row_fields_fn(
        block.positions, block.cache_locs, carry.draft_buffers, carry.layout
    )
    return Expanded(relayed=relayed, start=start, draft_fields=draft_fields)


class RowsInTrace:
    """A forward's row op inputs (_row_fields_tensors: positions, slots, layout
    buffers, layout string) for its own program to expand in its trace: the
    verify forward's rows under SGLANG_TPU_DSV41_STEP_START_IN_DRAFT, whose
    positions / slots are the draft program's StepStartRows outputs. Tensors are
    the pytree leaves, the layout string the static context."""

    __slots__ = ("positions", "out_cache_loc", "buffers", "layout")

    def __init__(self, positions, out_cache_loc, buffers: tuple, layout: str):
        self.positions = positions
        self.out_cache_loc = out_cache_loc
        self.buffers = tuple(buffers)
        self.layout = layout

    def expand(self, row_fields_fn):
        return row_fields_fn(
            self.positions, self.out_cache_loc, self.buffers, self.layout
        )


def rows_key(rows: Optional[RowsInTrace]) -> tuple:
    if rows is None:
        return (None,)
    return (
        "rows_in_trace",
        rows.layout,
        _signature((rows.positions, rows.out_cache_loc, rows.buffers)),
    )


def _rows_flatten(rows: RowsInTrace):
    return [rows.positions, rows.out_cache_loc, rows.buffers], rows.layout


def _rows_unflatten(children, layout) -> RowsInTrace:
    positions, out_cache_loc, buffers = children
    return RowsInTrace(positions, out_cache_loc, tuple(buffers), layout)


pytree.register_pytree_node(RowsInTrace, _rows_flatten, _rows_unflatten)


def _register_rows_jax_pytree() -> None:
    try:
        from jax import tree_util
    except ModuleNotFoundError:
        return

    def flatten(rows):
        return (
            (
                (tree_util.GetAttrKey("positions"), rows.positions),
                (tree_util.GetAttrKey("out_cache_loc"), rows.out_cache_loc),
                (tree_util.GetAttrKey("buffers"), rows.buffers),
            ),
            rows.layout,
        )

    def unflatten(layout, children):
        return _rows_unflatten(list(children), layout)

    tree_util.register_pytree_with_keys(RowsInTrace, flatten, unflatten)


_register_rows_jax_pytree()


# Non-field ForwardBatch attributes STEP_START_IN_DRAFT sets before a forward (the draft's
# carry, block_spec_worker / draft_forward; the verify's in-trace rows mark,
# base_spec_worker) and the attention backend reads after EagerRunner.load_batch,
# which hands the model a dataclasses.replace copy holding dataclass fields only.
CARRIED_ATTRS = ("tpu_step_start", "tpu_rows_in_trace")


def carry_batch_attrs(result, runner, forward_batch, *args, **kwargs):
    """AFTER EagerRunner.load_batch: carry STEP_START_IN_DRAFT's attributes onto the copy the
    model runs. Without it the draft's metadata has no carry (the plain draft
    program runs on placeholders and returns no step-start outputs) and the
    verify builds no in-trace rows. A batch without them
    (every other forward) is returned untouched."""
    if result is None or result is forward_batch:
        return result
    for name in CARRIED_ATTRS:
        value = getattr(forward_batch, name, None)
        if value is not None:
            setattr(result, name, value)
    return result
