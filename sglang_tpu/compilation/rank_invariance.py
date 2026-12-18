"""Cross-rank check that every TP rank traced the same Dynamo graphs.

Each rank of a one-process-per-chip deployment traces and compiles its own
copy of every graph. A rank-dependent Python value that Dynamo bakes into a
graph (a vocab shard bound, a ``blocks[rank]`` index) makes the boundary ranks'
graphs differ, XLA then lays out their preallocated temp differently, and a
Pallas remote DMA (which writes the peer's buffer at the sender's own offset)
lands at the wrong address: silent corruption, no error. The ranks' graphs
must be identical, and this module checks that they are.

The TPU compile backend is wrapped to record a digest of every FX graph it
compiles (its code and its inputs' shapes and dtypes; rank constants appear in
the code as literals). After each warmup round the TP ranks compare their
digests; on a mismatch every line that differs is logged and startup fails.

``SGLANG_TPU_CHECK_RANK_INVARIANCE``: ``error`` (default) fails startup,
``warn`` logs only, ``off`` disables the check and the recording.
"""

from __future__ import annotations

import difflib
import hashlib
import threading
from collections import Counter
from typing import Any

import torch
import torch.distributed as dist

from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs

logger = get_logger(__name__)

_LOCK = threading.Lock()
_RECORDS: list[tuple[str, str]] = []  # (digest, graph code + input signature)
_CHECKED = [0]  # records already compared across ranks
_BACKENDS: dict[str, Any] = {}


def lift_ranks(model: torch.nn.Module) -> None:
    """Give the model's vocab-parallel embeddings a rank buffer input."""
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if not envs.SGLANG_TPU_ENABLE_RANK_INVARIANT_GRAPHS.get():
        return
    for module in model.modules():
        if isinstance(module, VocabParallelEmbedding):
            module.lift_rank_to_input()


def lifted_attn_tp_rank(
    *, parts: int, rank: int, device: torch.device
) -> torch.Tensor | None:
    """The attention-TP rank as a tensor graph input, for a ``parts``-way split at ``rank``.

    None outside a Dynamo trace (eager code builds no graph), when lifting is off,
    or when the split is not over the attention-TP group.
    """
    from sglang.srt.layers import dp_attention
    from sglang.srt.runtime_context import get_parallel

    if (
        not torch.compiler.is_dynamo_compiling()
        or not envs.SGLANG_TPU_ENABLE_RANK_INVARIANT_GRAPHS.get()
    ):
        return None
    parallel = get_parallel()
    if parts != parallel.attn_tp_size or rank != parallel.attn_tp_rank:
        return None
    return dp_attention._rank_tensor("attn_tp", device)


def slice_chunk(
    tensor: torch.Tensor, *, dim: int, parts: int, rank: int
) -> torch.Tensor | None:
    """Chunk ``rank`` of ``parts`` along ``dim``, selected by the lifted rank."""
    rank_t = lifted_attn_tp_rank(parts=parts, rank=rank, device=tensor.device)
    if rank_t is None:
        return None
    dim = dim % tensor.dim()
    chunks = tensor.unflatten(dim, (parts, tensor.shape[dim] // parts))
    return chunks.index_select(dim, rank_t.reshape(1)).squeeze(dim)


def mode() -> str:
    value = envs.SGLANG_TPU_CHECK_RANK_INVARIANCE.get().lower()
    if value not in ("error", "warn", "off"):
        raise ValueError(
            f"SGLANG_TPU_CHECK_RANK_INVARIANCE={value!r}: use error, warn or off"
        )
    return value


def _signature(graph_module: torch.fx.GraphModule, example_inputs: list[Any]) -> str:
    inputs = [
        f"{tuple(x.shape)}:{x.dtype}" if isinstance(x, torch.Tensor) else repr(type(x))
        for x in example_inputs
    ]
    return graph_module.code + "\n# inputs: " + ", ".join(inputs)


def recording_backend(name: str = "tpu") -> Any:
    """The named Dynamo backend, wrapped to record each compiled graph's digest."""
    if mode() == "off":
        return name
    backend = _BACKENDS.get(name)
    if backend is None:

        def backend(graph_module, example_inputs, **kwargs):
            from torch._dynamo.backends.registry import lookup_backend

            text = _signature(graph_module, example_inputs)
            with _LOCK:
                _RECORDS.append((hashlib.sha256(text.encode()).hexdigest(), text))
            # Looked up per compile: this wrapper is built at import time,
            # possibly before the inner backend is registered.
            return lookup_backend(name)(graph_module, example_inputs, **kwargs)

        backend.__name__ = f"rank_invariance_{name}"
        _BACKENDS[name] = backend
    return backend


def check(group: dist.ProcessGroup | None) -> None:
    """Compare the graphs recorded since the last check across ``group``'s ranks."""
    if mode() == "off" or group is None or not dist.is_initialized():
        return
    world = dist.get_world_size(group)
    if world <= 1:
        return
    with _LOCK:
        start = _CHECKED[0]
        records = list(_RECORDS[start:])
    # Warmups may trace on background threads, so compare as multisets.
    digests = sorted(d for d, _ in records)
    gathered: list[list[str] | None] = [None] * world
    dist.all_gather_object(gathered, digests, group=group)
    bad = [r for r, peer in enumerate(gathered) if peer != gathered[0]]
    if bad:
        _report(group=group, records=records, gathered=gathered, bad=bad)
    elif digests:
        logger.info(
            "Rank invariance: %d graphs identical on all %d TP ranks",
            len(digests),
            world,
        )
    with _LOCK:
        _CHECKED[0] = start + len(records)
        # The texts are only needed for a diff; drop the checked ones.
        for i in range(start, _CHECKED[0]):
            _RECORDS[i] = (_RECORDS[i][0], "")


def _report(
    *,
    group: dist.ProcessGroup,
    records: list[tuple[str, str]],
    gathered: list[list[str]],
    bad: list[int],
) -> None:
    """List every graph line that only rank 0 or only the first bad rank traced."""
    rank = dist.get_rank(group)
    peer = bad[0]
    reference_only = Counter(gathered[0]) - Counter(gathered[peer])
    peer_only = Counter(gathered[peer]) - Counter(gathered[0])
    unmatched = reference_only if rank == 0 else peer_only
    texts = [t for d, t in records if d in unmatched]
    # Every rank joins this gather; only rank 0's and the peer's texts are used.
    everyone: list[list[str] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(everyone, texts, group=group)
    reference_lines = Counter(
        line.strip() for t in everyone[0] or () for line in t.splitlines()
    )
    peer_lines = Counter(
        line.strip() for t in everyone[peer] or () for line in t.splitlines()
    )
    first = difflib.unified_diff(
        ((everyone[0] or [""])[0]).splitlines(),
        ((everyone[peer] or [""])[0]).splitlines(),
        "rank 0 graph",
        f"rank {peer} graph",
        n=1,
        lineterm="",
    )
    message = (
        f"TP ranks traced different graphs: ranks {bad} differ from rank 0 "
        f"({sum(reference_only.values())} graphs only on rank 0, "
        f"{sum(peer_only.values())} only on rank {peer}). A rank-dependent "
        "Python value reached a graph, so the ranks' XLA buffer layouts can "
        "differ and Pallas remote DMAs land at the wrong offsets.\n"
        "First diff:\n"
        + "\n".join(list(first)[:40])
        + f"\nAll lines only on rank 0 (vs rank {peer}):\n"
        + "\n".join(f"- {line}" for line in sorted(reference_lines - peer_lines)[:100])
        + f"\nAll lines only on rank {peer}:\n"
        + "\n".join(f"+ {line}" for line in sorted(peer_lines - reference_lines)[:100])
    )
    if mode() == "error":
        raise RuntimeError(message)
    logger.warning("%s", message)
