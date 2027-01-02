# SPDX-License-Identifier: Apache-2.0
"""Branch trees and selects over traced indices."""

import functools

import jax
import jax.numpy as jnp


def _branch(idx, fns, lo=0):
    """Run ``fns[idx - lo]`` for a traced ``idx`` through a balanced tree of two-way branches.

    ``lax.switch`` over ~60 layers costs time linear in the branch count; a tree
    costs log2(n)
    compares.
    """
    if len(fns) == 1:
        fns[0]()
        return
    mid = len(fns) // 2
    jax.lax.cond(
        idx < lo + mid,
        lambda: _branch(idx, fns[:mid], lo),
        lambda: _branch(idx, fns[mid:], lo + mid),
    )


def _select(idx, keys, fn):
    """Run ``fn(k)`` for the ``k`` in sorted ``keys`` equal to ``idx`` (a traced index must be

    one of them) through a balanced compare tree.
    """
    if isinstance(idx, int):
        fn(idx)
        return
    if len(keys) == 1:
        fn(keys[0])
        return
    mid = len(keys) // 2
    jax.lax.cond(
        idx < keys[mid],
        lambda: _select(idx, keys[:mid], fn),
        lambda: _select(idx, keys[mid:], fn),
    )


def for_layer_experts(l, kind, layer_ex, kind_layers, group_lo, fn):
    """fn(refs, off) on layer l's expert refs: one branch-tree walk over stacked groups (off:
    the layer's index in the group) or single layers (off None)."""
    if isinstance(l, int):
        fn(*layer_ex[l])
        return
    keys = sorted(
        {
            li if layer_ex[li][1] is None else li - layer_ex[li][1]
            for li in kind_layers[kind]
        }
    )

    def leaf(k):
        refs, _ = layer_ex[k]
        fn(refs, l - k if k in group_lo else None)

    _select(l, keys, leaf)


def for_layer_experts_flat(l, kind, layer_ex, kind_layers, group_lo, pred, fn):
    """Run ``fn(refs, off)`` on layer ``l``'s expert refs via flat 1-level ``pl.when`` guards.

    Nested ``lax.cond`` trees (``_select``) combined with inner bounds checks exceed the
    compiler's if-conversion depth and emit ``sbr.rel`` basic-block branches that block
    instruction scheduling across the DMA issue site. Emitting one flat ``pl.when`` per
    stacked layer group lets pure ``dma.hbm_to_vmem`` leaves if-convert into predicated
    SALU instructions inside the caller's compute basic block.

    Args:
        l: Static ``int`` layer index or traced scalar layer index.
        kind: Expert precision group key (``"fp4"`` or ``"fp8"``).
        layer_ex: Mapping ``layer_idx -> (refs, group_offset_or_None)``.
        kind_layers: Mapping ``kind -> sequence of layer indices``.
        group_lo: Set of base layer indices for stacked multi-layer weight groups.
        pred: Boolean or traced scalar predicate guarding whether the expert DMA fires.
        fn: Callback ``fn(refs, off)`` issuing async slab copies for one group.
    """
    from jax.experimental import pallas as pl

    if isinstance(l, int):
        refs, off = layer_ex[l]
        if pred is True:
            fn(refs, off)
        else:
            pl.when(pred)(lambda: fn(refs, off))
        return
    keys = sorted(
        {
            li if layer_ex[li][1] is None else li - layer_ex[li][1]
            for li in kind_layers[kind]
        }
    )
    for idx_k, k in enumerate(keys):
        refs, _ = layer_ex[k]
        off = l - k if k in group_lo else None
        if len(keys) == 1:
            in_k = True
        elif idx_k == 0:
            in_k = l < keys[1]
        elif idx_k == len(keys) - 1:
            in_k = l >= k
        else:
            in_k = (l >= k) & (l < keys[idx_k + 1])
        cond_k = in_k if pred is True else (pred if in_k is True else (pred & in_k))
        if cond_k is True:
            fn(refs, off)
        else:
            pl.when(cond_k)(lambda r=refs, o=off: fn(r, o))


def _dispatch(idx, refs, fn, only=None):
    """Run ``fn(ref)`` on ``refs[idx]``; a traced index goes through ``_branch``.

    ``only``: the sorted indices ``idx`` can take, so the tree has a leaf per
    index rather than per ref.
    """
    if isinstance(idx, int):
        fn(refs[idx])
        return
    if only is None:
        _branch(idx, [functools.partial(fn, r) for r in refs])
        return
    _select(idx, list(only), lambda k: fn(refs[k]))


def _sel(flag, a, b):
    """``where(flag, a, b)``, resolved at trace time for a Python-bool flag."""
    if isinstance(flag, bool):
        return a if flag else b
    return jnp.where(flag, a, b)


def _in_window(is_global, cond):
    """``is_global or cond``; None when every key is in range."""
    if isinstance(is_global, bool):
        return None if is_global else cond
    return jnp.logical_or(is_global, cond)
