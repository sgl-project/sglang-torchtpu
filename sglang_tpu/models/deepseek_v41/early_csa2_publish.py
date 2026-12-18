# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 dense-index layers at verify sizes: publish compressed main KV
ahead of ``write_index_k`` and fence ``(q, new_scales)`` before ``select``
(``SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH``).

Without the fence, ``csa2_publish_words_scales`` has no data edge into
``fp8_paged_mqa_logits_dense`` or ``block_topk`` (only into the later
``csa2_banked_word_scale_gather``), so XLA's latency-hiding scheduler delays it
until after ``dense_logits`` to overlap with ``block_topk``. Because
``csa2_publish_words_scales`` uses both SparseCores (all 32 subcores), it
cannot execute while ``block_topk`` holds a SparseCore and instead stalls the
TensorCore behind ``block_topk`` across all four compressor layers (L2, L8,
L14, L20; also delaying L20's candidate metadata and main-KV gather on SC0).

With the flag on, ``_compress_and_publish`` issues ``publish_main`` before
``write_index_k`` (using the same pre-RoPE ``latent`` for index keys and
post-RoPE ``latent`` for main KV — disjoint buffers, identical values), and
``_select`` passes ``(q, new_scales)`` through an XLA ``optimization_barrier``
before ``indexer_ops.select`` (then commits ``scales.copy_(new_scales)``). The
``~5.6-7.0 us`` of ``wk + k_norm + write_index_k + idx_q + weights_proj`` TC
work hides ``csa2_publish_words_scales`` (~2.55 us on idle SparseCores) before
``dense_logits`` starts, removing all post-``block_topk`` publish stalls. Both
tensors pass through untouched: 100% bitwise identical.
"""

# PEP 563 must stay off here: cpu_export_jax_op reads the wrapper's jax.Array
# annotations.

import logging

import torch

logger = logging.getLogger(__name__)

SITE = "early_csa2_publish"
# Decode / verify row buckets; prefill chunks keep the default schedule.
MAX_ROWS = 64
_OP = None
_LOGGED: set = set()


def _fence_op():
    global _OP
    if _OP is None:
        import jax

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _fence(
            q: jax.Array, scales: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return jax.lax.optimization_barrier((q, scales))

        op = cpu_export_jax_op(
            "sglang_tpu_pallas::dsv41_early_csa2_publish_fence", _fence
        )
        op.register_fake(
            lambda q, scales: (torch.empty_like(q), torch.empty_like(scales))
        )
        _OP = op
    return _OP


def fence(
    q: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass ``(q, scales)`` through an optimization barrier on TPU; identity
    elsewhere (CPU has no XLA latency-hiding scheduler)."""
    if q.device.type != "tpu":
        return q, scales
    return _fence_op()(q, scales)


def applies(layer, rows: int) -> bool:
    """Whether ``layer`` at ``rows`` rows takes early main-KV publish + fence.
    Logged once per ``(layer_id, rows)`` when the flag is on."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH.get():
        return False
    # Direct tracer only: under Dynamo lazy op registration / logging breaks
    # fullgraph capture.
    if torch.compiler.is_dynamo_compiling():
        return False
    if getattr(layer, "compressor", None) is None:
        used, why = False, "no_compressor"
    elif getattr(layer, "indexer", None) is None:
        used, why = False, "no_indexer"
    elif not 0 < rows <= MAX_ROWS:
        used, why = False, "rows"
    else:
        used, why = True, "dense_index_source"
    key = (int(layer.layer_id), rows)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s layer=%d rows=%d used=%s why=%s",
            SITE,
            key[0],
            rows,
            used,
            why,
        )
    return used
