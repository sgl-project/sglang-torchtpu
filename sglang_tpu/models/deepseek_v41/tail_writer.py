# SPDX-License-Identifier: Apache-2.0
"""Writer in tail (SGLANG_TPU_DSV41_WRITER_IN_TAIL): a busy decode step's draft KV
writer at the end of the target verify program.

Without the flag, a busy decode step with a fused accept (ACCEPT_IN_WRITER) launches
the verify program (with the split cut, its tail), then commit's draft KV writer
program: the fused accept, the draft KV write and the packed result
(block_draft_worker ``_write_draft_kv_eager``). With the flag, the verify program carries the writer's
inputs (``TailWriterCarry``, on the attention metadata) and runs the same body
after the model's forward, on the forward's own hidden states and accept target
(top-k ids or logits); commit takes the writer's outputs from the verify's
LogitsProcessorOutput instead of launching the writer.

The body is the writer's own function on the same values, so every output is
bitwise the writer program's. What is static in the trace (the accept variant,
which target field it reads, whether the 2-D cache rows are present, the arguments' non-tensor values) is the carry's pytree context and enters
the verify's specialization key, so two carries that trace differently never share
a compiled program.
"""

from __future__ import annotations

import contextlib
from typing import Any, Optional

import torch
from torch.utils import _pytree as pytree

from sglang_tpu.models.deepseek_v41.draft_step_start import _join, _split, _Split

# The verify output field the fused accept reads, per variant suffix.
_TARGET_FIELDS = {
    "_top_k": "next_token_global_top_k_token_ids",
    "_logits": "next_token_logits",
}


def target_field(variant: str) -> str:
    """The LogitsProcessorOutput field the ``variant`` fused accept reads first."""
    for suffix, field in _TARGET_FIELDS.items():
        if variant.endswith(suffix):
            return field
    raise ValueError(f"no verify output field for fused accept variant {variant!r}")


class TailWriterCarry:
    """The draft KV writer's inputs for the verify program to run in its trace.

    Tensors (pytree children): the fused accept's inputs after its target (the
    PendingAccept inputs without the verify output: draft tokens, the simulated
    sampler's forced draw, the verify draft counts, seq lens, live mask), the
    writer's rows (positions, cache locs, optional 2-D cache locs). Static (pytree context): the accept variant and the arguments'
    non-tensor structure."""

    __slots__ = ("variant", "args")

    def __init__(
        self,
        *,
        variant: str,
        accept_rest: tuple,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor],
    ):
        target_field(variant)  # refuses an unknown variant here, not in the trace
        self.variant = variant
        self.args = _split((tuple(accept_rest), positions, cache_loc, cache_loc_2d))

    def unpack(self) -> tuple:
        """(accept_rest, positions, cache_loc, cache_loc_2d)."""
        return _join(*self.args)

    def tensors(self) -> tuple:
        return self.args.tensors

    # The JAX keyed pytree's child name: direct_compile resolves each leaf of a
    # call through its key path with getattr, so it must be an attribute holding
    # the tuple (not the tensors() method).
    @property
    def leaves(self) -> tuple:
        return self.args.tensors

    def static(self) -> tuple:
        return (self.variant, self.args.static)

    def key(self) -> tuple:
        """The carry's part of the verify's specialization key: everything that
        traces differently (tensor shapes / dtypes enter through the inputs): the
        variant, the argument structure and its non-tensor values."""
        return ("tail_writer", self.variant, self.args.static)


def _flatten(carry: TailWriterCarry):
    return [carry.tensors()], carry.static()


def _unflatten(children, context) -> TailWriterCarry:
    (tensors,) = children
    variant, static = context
    carry = object.__new__(TailWriterCarry)
    carry.variant = variant
    carry.args = _Split(tuple(tensors), static)
    return carry


pytree.register_pytree_node(TailWriterCarry, _flatten, _unflatten)


def _register_jax_pytree() -> None:
    """The metadata pytree (attention_backend) is flattened with JAX's tree
    utilities and direct_compile resolves leaves by GetAttr / Sequence keys."""
    try:
        from jax import tree_util
    except ModuleNotFoundError:  # CPU unit tests without JAX
        return

    def flatten(carry):
        return (
            ((tree_util.GetAttrKey("leaves"), carry.leaves),),
            carry.static(),
        )

    def unflatten(static, children):
        return _unflatten(list(children), static)

    tree_util.register_pytree_with_keys(TailWriterCarry, flatten, unflatten)


_register_jax_pytree()


def run_writer(draft_worker: Any, out: Any, carry: TailWriterCarry) -> tuple:
    """The writer body on the verify output ``out``: block_draft_worker
    ``_write_draft_kv_eager`` with the accept's target and the writer's hidden
    states taken from ``out``. Returns that function's tuple (packed result,
    AcceptResult fields 0-6, last_steps)."""
    accept_rest, positions, cache_loc, cache_loc_2d = carry.unpack()
    target = getattr(out, target_field(carry.variant))
    if target is None or out.hidden_states is None:
        raise RuntimeError(
            "WRITER_IN_TAIL: the verify output lacks the writer's inputs "
            f"({target_field(carry.variant)} / hidden_states)"
        )
    # Under the draft's scopes, as commit's separate writer runs (draft_context).
    context = getattr(draft_worker, "draft_context", None)
    with contextlib.nullcontext() if context is None else context():
        result = draft_worker._write_draft_kv_eager(
            target_hidden=out.hidden_states,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            accept_variant=carry.variant,
            accept_inputs=(target, *accept_rest),
        )
    if not isinstance(result, tuple):
        raise RuntimeError("WRITER_IN_TAIL: the fused writer returned no accept")
    return result


def _verify_output_cls():
    """TailWriterVerifyOutput, built on first use: LogitsProcessorOutput's module
    imports the serving stack, which unit tests of the carry need not load."""
    global _VERIFY_OUTPUT_CLS
    if _VERIFY_OUTPUT_CLS is None:
        import dataclasses

        from jax import tree_util

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        @dataclasses.dataclass
        class TailWriterVerifyOutput(LogitsProcessorOutput):
            """A verify output also carrying the in-tail writer's outputs: the tuple
            ``_write_draft_kv_eager`` returns (packed result, AcceptResult fields
            0-6, last_steps)."""

            dsv41_tail_writer: Optional[tuple] = None

        # A module-level name: the shared SPMD compile pickles each graph's output
        # interface to the other ranks (spmd_compiler._distribute ->
        # all_gather_object), and pickle resolves a class by module + qualname. The
        # module __getattr__ below builds it on a rank that has not yet.
        TailWriterVerifyOutput.__qualname__ = "TailWriterVerifyOutput"
        TailWriterVerifyOutput.__module__ = __name__
        # As direct_compile registers LogitsProcessorOutput (and draft_verify_tokens
        # its DSparkDraftOutput): the field becomes a graph output.
        tree_util.register_dataclass(TailWriterVerifyOutput)
        _VERIFY_OUTPUT_CLS = TailWriterVerifyOutput
    return _VERIFY_OUTPUT_CLS


_VERIFY_OUTPUT_CLS = None


def __getattr__(name: str):
    """``TailWriterVerifyOutput`` by name (pickle's lookup on another rank),
    built and pytree-registered on first use."""
    if name == "TailWriterVerifyOutput":
        return _verify_output_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def with_writer(out: Any, result: tuple) -> Any:
    """``out`` (the verify's LogitsProcessorOutput) also returning the writer's
    ``result``. Called only inside a carried verify trace."""
    import dataclasses

    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    if type(out) is not LogitsProcessorOutput:
        raise TypeError(f"carried verify output is a {type(out).__name__}")
    fields = {f.name: getattr(out, f.name) for f in dataclasses.fields(out) if f.init}
    return _verify_output_cls()(**fields, dsv41_tail_writer=tuple(result))


def writer_of(logits_output: Any) -> Optional[tuple]:
    """The writer outputs a carried verify returned, or None."""
    return getattr(logits_output, "dsv41_tail_writer", None)


# The carry of the verify about to launch: set by the spec worker right before
# its target verify forward, taken by the target compile policy's call (scheduler
# thread, one verify in flight at a time). The spec worker clears it in a finally,
# so a failed launch never leaves a carry for a later forward.
_PENDING: list = [None]


def set_pending(carry: Optional[TailWriterCarry]) -> None:
    if carry is not None and _PENDING[0] is not None:
        raise RuntimeError("WRITER_IN_TAIL: a writer carry is already pending")
    _PENDING[0] = carry


def take_pending() -> Optional[TailWriterCarry]:
    carry, _PENDING[0] = _PENDING[0], None
    return carry


def has_pending() -> bool:
    return _PENDING[0] is not None


def attach(target_runner: Any, draft_worker: Any) -> None:
    """Called by the DSpark spec worker at init, before the target's compile policy
    is installed (init_cuda_graphs): the target verify policy then builds its
    tail+writer program with ``draft_worker``'s writer body."""
    target_runner._tail_writer_draft = draft_worker


def attached(target_runner: Any) -> bool:
    return getattr(target_runner, "_tail_writer_draft", None) is not None


def ready(target_runner: Any) -> bool:
    """Whether the target verify policy built its tail+writer program (only with the
    split cut engaged): the spec worker's per-step gate."""
    return getattr(target_runner, "_tail_writer_ready", False) is True


class TailWriterAccept:
    """verify()'s accept for a step whose verify program ran the writer
    (WRITER_IN_TAIL): commit() realises it from the verify output (writer_of)
    instead of launching the writer. Carries what the writer program does not
    return: the bucket's live mask (re-attached as _write_draft_kv_accept does)."""

    __slots__ = ("variant", "live_mask")

    def __init__(self, *, variant: str, live_mask: torch.Tensor):
        self.variant = variant
        self.live_mask = live_mask
