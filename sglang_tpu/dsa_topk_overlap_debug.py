# SPDX-License-Identifier: Apache-2.0
"""Debug only: how much the DSA top-k rows of neighbouring queries overlap.

SGLANG_TPU_DEBUG_DSA_TOPK_OVERLAP makes the sparse MLA backend hand every
prefill-sized indexer result to one custom op that writes, per layer, the size
of the union of the selections of each block of 16 .. 2048 consecutive query
rows (distinct key rows, and distinct 128-key pages) into a small device buffer, and logs the buffer before the next
forward. Not for serving: an XLA scatter per layer and a device read per step.
"""

# No `from __future__ import annotations`: the op wrapper's jax.Array annotations
# are read as objects.
import logging

import torch

from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

logger = logging.getLogger(__name__)

BLOCKS = (16, 64, 256, 1024, 2048)
PAGE = 128
MAX_LAYERS = 128
# valid picks per row (mean), then per block size: mean / min / max union rows
# and mean / max union pages.
STATS = 1 + 5 * len(BLOCKS)
_OP = None


def overlap_stats_jax(rows, positions: int):
    """rows i32[T, K] (-1 padded picks) -> i32[STATS]."""
    import jax.numpy as jnp

    num_rows, topk = rows.shape
    valid = rows >= 0
    out = [jnp.sum(valid, dtype=jnp.int32) // num_rows]
    for block in BLOCKS:
        blocks = max(1, num_rows // block)
        idx = jnp.where(valid, rows, positions)[: blocks * block]
        idx = idx.reshape(blocks, -1)
        hits = jnp.zeros((blocks, positions + 1), jnp.int32)
        hits = hits.at[jnp.arange(blocks)[:, None], idx].add(1)
        live = hits[:, :positions] > 0
        union = jnp.sum(live, axis=1, dtype=jnp.int32)
        pages = jnp.sum(
            jnp.any(live.reshape(blocks, positions // PAGE, PAGE), axis=2),
            axis=1,
            dtype=jnp.int32,
        )
        out += [jnp.sum(union) // blocks, jnp.min(union), jnp.max(union)]
        out += [jnp.sum(pages) // blocks, jnp.max(pages)]
    return jnp.stack(out).astype(jnp.int32)


def build_overlap_op():
    global _OP
    if _OP is not None:
        return _OP
    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    op_name = "sglang_tpu_pallas::dsa_topk_overlap_debug"

    def _wrapped(
        rows: jax.Array, buffer: jax.Array, layer_id: int, positions: int
    ) -> jax.Array:
        return buffer.at[layer_id].set(overlap_stats_jax(rows, positions))

    (buffer_argnum,) = argnums(_wrapped, "buffer")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "layer_id", "positions"),
        donate_argnums=(buffer_argnum,),
        input_output_aliases={buffer_argnum: 0},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("buffer",), device_types=["tpu"])
    def custom_op(
        rows: torch.Tensor, buffer: torch.Tensor, layer_id: int, positions: int
    ) -> None:
        with tpu_info_for_cpu_export():
            jax_kernel(rows, buffer, layer_id, positions)

    _OP = custom_op
    return _OP


def log_and_clear(buffer: torch.Tensor, tag: str) -> None:
    """Eager, between forwards: print the layers written since the last call."""
    try:
        stats = buffer.cpu()
    except RuntimeError:
        # Precompile warmups leave the buffer behind a program that never ran.
        return
    layers = torch.nonzero(stats[:, 0]).flatten().tolist()
    if not layers:
        return
    for layer in layers:
        per_block = stats[layer, 1:].reshape(len(BLOCKS), 5).tolist()
        logger.info(
            "[dsa-topk-overlap] %s layer %d picks %d %s",
            tag,
            layer,
            int(stats[layer, 0]),
            " ".join(
                f"union{b} rows {r[:3]} pages {r[3:]}"
                for b, r in zip(BLOCKS, per_block)
            ),
        )
    buffer.zero_()
