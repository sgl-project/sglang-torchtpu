# SPDX-License-Identifier: Apache-2.0
"""Pin Pallas operands to HBM.

A Pallas TPU kernel that declares an operand HBM (or ANY) and DMAs it as HBM
still lets XLA's memory-space assignment place that operand in VMEM unless the
value is constrained to HBM. The kernel then issues an HBM-typed DMA on a VMEM
address: with bounds checks on the core halts (BoundsCheck on dma.hbm_to_vmem,
Perf Lab LF-0022); with them off it reads or writes a wrong address silently
(perf-kb F-0242).

A constrained value may only reach the Pallas call, inside a traced function:
under any other primitive, or in an eager shard_map, its HBM aval is refused
("unknown memory_space type"). call_pinned keeps the constraints and the call in
one jit, which inlines into a traced caller.
"""

import functools

import jax
from jax.experimental.pallas import tpu as pltpu


def pin_hbm(a):
    """`a` constrained to HBM; give it to a Pallas call only (see call_pinned)."""
    return pltpu.with_memory_space_constraint(a, pltpu.HBM)


@functools.partial(jax.jit, static_argnames=("call", "pinned"))
def call_pinned(*args, call, pinned):
    """call(*args) with every array of args[i], i in `pinned`, pinned to HBM.

    `call` is the pallas_call (or pl.kernel) object; `pinned` a tuple of
    positional indices, negative ones counted from the end. An argument may be
    a pytree (its leaves are pinned) or None."""
    keep = {i % len(args) for i in pinned}
    return call(
        *(jax.tree.map(pin_hbm, a) if i in keep else a for i, a in enumerate(args))
    )


def with_hbm_pins(call, pinned):
    """`call` (a pallas_call or pl.kernel object) taking args[i], i in `pinned`
    (negative counts from the end), pinned to HBM: the HBM- / ANY-spec operands
    it DMAs as HBM. Scalar-prefetch and VMEM-spec operands stay unpinned."""
    return functools.partial(call_pinned, call=call, pinned=tuple(pinned))
