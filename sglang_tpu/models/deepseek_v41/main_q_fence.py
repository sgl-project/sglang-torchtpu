# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 index layers at verify sizes: the main q projection reads its q_lora
through an XLA optimization barrier (SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE).

The layer's main wq_b and its indexer's wq_b quantize the same q_lora; XLA merges the
two quantizations and fuses both dequantizations into one op, so the main projection
(its 5.2 MB weight stream, dot and dequant) runs before the indexer's scorer, although
only the attention after the SparseCore top-k and record gather reads it (Perf Lab
T-301: ~2.5 us at the head of every MK hand-off window, waiting on both weight DMAs).
Through the barrier the main chain shares no value with the indexer's, so the
scheduler may place it in those waits. Values pass through untouched: the q is
bitwise the same wherever it runs.
"""

# PEP 563 must stay off here: cpu_export_jax_op reads the wrapper's jax.Array
# annotations.

import logging

import torch

logger = logging.getLogger(__name__)

# Verify buckets of the TP8 layout (6 rows per request, up to 4 requests).
MAX_ROWS = 24
_OP = None
_LOGGED: set = set()


def _fence_op():
    global _OP
    if _OP is None:
        import jax

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _fence(x: jax.Array) -> jax.Array:
            return jax.lax.optimization_barrier(x)

        _OP = cpu_export_jax_op("sglang_tpu_pallas::dsv41_main_q_fence", _fence)
    return _OP


def fence(x: torch.Tensor) -> torch.Tensor:
    """``x`` through the barrier on TPU; unchanged elsewhere (CPU has no fusion)."""
    if x.device.type != "tpu":
        return x
    return _fence_op()(x)


def main_q_input(layer, q_lora: torch.Tensor) -> torch.Tensor:
    """The q_lora the main wq_b reads: fenced at an index layer of at most MAX_ROWS
    rows with the flag on, else ``q_lora`` itself. Logged once per (layer, rows)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE.get():
        return q_lora
    # The direct tracer only: under Dynamo the lazy op registration (a lock) and the
    # log line would break fullgraph capture.
    if torch.compiler.is_dynamo_compiling():
        return q_lora
    from sglang.srt.models.deepseek_v4_dspark import DSparkAttention

    rows = int(q_lora.shape[0])
    if isinstance(layer, DSparkAttention):
        # The DSpark draft's attention runs this path too and has no indexer field
        # (Perf Lab T-316): its q_lora, as with the flag off.
        _log_draft(layer, rows)
        return q_lora
    if layer.indexer is None:
        used, why = False, "no_indexer"
    elif not 0 < rows <= MAX_ROWS:
        used, why = False, "rows"
    else:
        used, why = True, "index_layer"
    key = (int(layer.layer_id), rows)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=idx_main_q_fence layer=%d rows=%d used=%s why=%s",
            key[0],
            rows,
            used,
            why,
        )
    return fence(q_lora) if used else q_lora


def _log_draft(layer, rows: int) -> None:
    # The draft's stage ids restart at 0: its own key, so the target's lines stay.
    key = ("draft", int(layer.layer_id), rows)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=idx_main_q_fence draft_stage=%d rows=%d used=False why=draft",
        key[1],
        rows,
    )
