# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_EMBED_ROWS: token embeddings inside the compiled forward.

Under attention DP the token embedding runs as its own eager program before
every target and draft forward (``compile_policy._embed_outside_graph``),
because XLA's BF16 gather of the unsharded table inside the TP1/DP8 compiled
graph returned wrong rows. With this flag the shared ``embed_tokens`` module
instead gathers its rows with ``kernels.embed_rows`` (one HBM-to-HBM DMA per
row, no arithmetic: bitwise equal to the eager gather), so the lookup and its
id clamp join the compiled target / draft graphs and the two eager programs
per step disappear.
"""

# PEP 563 must stay off: cpu_export_jax_op (torch_tpu _verify_signature) needs real
# jax.Array annotations on _gather, not strings.

import logging
from threading import Lock

import torch

_OP_NAME = "sglang_tpu_pallas::dsv41_embed_rows"
_op = None
_lock = Lock()
logger = logging.getLogger(__name__)


def _make_gather():
    import jax

    def _gather(table: jax.Array, ids: jax.Array) -> jax.Array:
        from sglang_tpu.models.deepseek_v41.kernels.embed_rows import embed_rows

        return embed_rows(table, ids)

    return _gather


def embed_rows_op():
    global _op
    if _op is None:
        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        _gather = _make_gather()
        with _lock:
            if _op is None:
                op = cpu_export_jax_op(_OP_NAME, _gather)

                @op.register_fake
                def _(table, ids):
                    return table.new_empty((ids.shape[0], table.shape[1]))

                _op = op
    return _op


def safe_ids(
    ids: torch.Tensor, fallback_id: int, sentinel_from: int, vocab: int
) -> torch.Tensor:
    """Negative / multimodal-sentinel ids -> ``fallback_id`` (the eager path's
    clamp in compile_policy._embed_outside_graph), then ids past the table ->
    its last row (what XLA's gather does with them), as INT32."""
    bad = (ids < 0) | (ids >= sentinel_from)
    safe = torch.where(bad, fallback_id, ids)
    return torch.clamp(safe, 0, vocab - 1).to(torch.int32)


def install(embedding: torch.nn.Module, fallback_id: int, sentinel_from: int) -> bool:
    """Route ``embedding``'s forward through the row-gather op for TPU ids.

    Idempotent (the DSpark draft shares the target's module). Only an
    unsharded table (tp_size 1, as under attention DP) is supported.
    """
    if embedding is None or not hasattr(embedding, "weight"):
        # A DSpark draft before the target's embed_tokens is bound to it.
        logger.info("[dsv41] site=embed_rows used=False reason=no embedding module")
        return False
    if getattr(embedding, "_dsv41_embed_rows", False):
        return True
    if getattr(embedding, "tp_size", 1) != 1:
        logger.info("[dsv41] site=embed_rows used=False reason=tp_size>1")
        return False
    original = embedding.forward
    op = embed_rows_op()

    def forward(input_):
        # Inside compiled graphs only: eager callers (extends' outside-graph
        # lookup, CPU ids) keep the original gather.
        if (
            not torch.compiler.is_compiling()
            or not isinstance(input_, torch.Tensor)
            or input_.device.type == "cpu"
        ):
            return original(input_)
        vocab = embedding.weight.shape[0]
        rows = safe_ids(input_.reshape(-1), fallback_id, sentinel_from, vocab)
        out = op(embedding.weight.detach(), rows)
        return out.reshape(*input_.shape, out.shape[-1])

    embedding.forward = forward
    embedding._dsv41_embed_rows = True
    logger.info(
        "[dsv41] site=embed_rows used=True vocab=%d dim=%d",
        embedding.weight.shape[0],
        embedding.weight.shape[1],
    )
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_EMBED_ROWS_CHECK.get():
        self_check(embedding)
    return True


_LOGGED_IN_GRAPH = set()


def log_in_graph(tokens: int) -> None:
    """Engagement, once per token count, logged by the policy outside any graph
    (logging inside Dynamo capture breaks fullgraph compilation)."""
    if tokens not in _LOGGED_IN_GRAPH:
        _LOGGED_IN_GRAPH.add(tokens)
        logger.info("[dsv41] site=embed_rows in_graph=True tokens=%d", tokens)


def self_check(embedding: torch.nn.Module, samples: int = 256) -> int:
    """Rows of the real table through the kernel vs an eager gather on this
    rank's device (SGLANG_TPU_DSV41_EMBED_ROWS_CHECK, validation runs only).
    Returns and logs the number of mismatching rows (bit patterns)."""
    weight = embedding.weight.detach()
    if weight.device.type == "cpu" or weight.device.type == "meta":
        logger.info(
            "[dsv41] site=embed_rows_check skipped=True device=%s", weight.device
        )
        return 0
    vocab = weight.shape[0]
    gen = torch.Generator().manual_seed(0)
    edges = torch.tensor([0, 1, 2, 15, 16, 17, vocab // 2, vocab - 2, vocab - 1])
    ids = torch.cat([edges, torch.randint(0, vocab, (samples,), generator=gen)])
    ids = ids.to(torch.int32).to(weight.device)
    with torch.no_grad():
        got = embed_rows_op()(weight, ids).cpu()
        want = weight[ids.long()].cpu()
    bad = int((got.view(torch.int16) != want.view(torch.int16)).any(dim=1).sum())
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    logger.info(
        "[dsv41] site=embed_rows_check rank=%d rows=%d mismatched_rows=%d",
        rank,
        ids.shape[0],
        bad,
    )
    if bad:
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_EMBED_ROWS_CHECK: {bad} of {ids.shape[0]} rows differ "
            f"from the eager gather on rank {rank}"
        )
    return bad
