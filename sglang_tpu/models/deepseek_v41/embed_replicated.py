# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_EMBED_REPLICATED: the whole token embedding on every rank of a
vocab-parallel layout (Layout 2, attention TP 8), so compiled forwards drop the
embedding all-reduce.

Sharded by vocabulary, each rank gathers its own rows, zeroes the others and the
forward all-reduces the sum: one two-shot all-reduce in every target verify and
one in every DSpark draft, which shares the target's module (Perf Lab T-373: 9.15
and 9.55 us at 12 / 10 rows). With the flag, the AFTER-postprocess hook gathers
the shards into one [V, D] table on every rank, held as a non-persistent buffer
(the direct tracer lifts it as an input; the KV pool is sized after it), and the
module's forward inside compiled graphs of at most EMBED_ROWS_MAX_TOKENS tokens
reads rows with the EMBED_ROWS DMA kernel (XLA's BF16 gather of the whole table
returned wrong rows under attention DP, see embed_rows_in_graph). Larger graphs
and eager calls keep the sharded path.

Bitwise: the all-reduce adds one rank's row to seven zero rows in f32, so ids
outside [0, org_vocab) give zero rows and a -0.0 element becomes +0.0; the forward
reproduces both, and every normal value passes through exactly. A subnormal BF16
element would depend on the add flushing it (XLA CPU does), and a NaN on payload
propagation, so a table holding either is refused at load (counted on its bits).
"""

# PEP 563 must stay off: embed_rows_in_graph's op reads real jax.Array annotations.

import logging

import torch

logger = logging.getLogger(__name__)

SITE = "embed_replicated"
TABLE = "_dsv41_replicated_table"
_LOGGED: set = set()


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_EMBED_REPLICATED.get())


def prepare(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: the target's table, before the
    KV pool is sized. The DSpark draft binds the target's module later and shares
    the table and the forward."""
    if target_device.type != "tpu" or type(model).__name__ != "DeepseekV4ForCausalLM":
        return result
    install(model.model.embed_tokens)
    return result


def refuse_reason(embedding) -> str | None:
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if not isinstance(embedding, VocabParallelEmbedding):
        return "not_vocab_parallel"
    if embedding.tp_size == 1:
        return "tp_size=1"
    if embedding.use_attn_tp_group:
        return "attn_tp_group"
    if embedding.num_embeddings != embedding.org_vocab_size:
        return "added_vocab"
    if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
        return "quantized"
    if embedding.weight.dtype != torch.bfloat16 or embedding.output_dtype is not None:
        return "dtype"
    per_rank = embedding.num_embeddings_per_partition
    if embedding.shard_indices.org_vocab_start_index != embedding.tp_rank * per_rank:
        return "shard_layout"
    return None


def install(embedding) -> bool:
    """Gather the table and route ``embedding``'s compiled forward through it.
    Idempotent; logs the engagement line once."""
    if isinstance(embedding, torch.nn.Module) and TABLE in embedding._buffers:
        return True
    why = refuse_reason(embedding)
    if why is not None:
        logger.info("[dsv41] site=%s used=False why=%s", SITE, why)
        return False
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    # Rank r holds global rows [r * per_rank, (r + 1) * per_rank): the
    # concatenation is the table, row = token id (its padding rows are never read).
    shard = embedding.weight.detach().contiguous()
    table = tensor_model_parallel_all_gather(shard, 0)
    _check_own_rows(table, shard, embedding.tp_rank)
    # Same table on every rank, so every rank takes the same decision.
    counts = element_counts(table)
    if counts["subnormal"] or counts["nonfinite"]:
        logger.info(
            "[dsv41] site=%s used=False why=table subnormal=%d nonfinite=%d",
            SITE,
            counts["subnormal"],
            counts["nonfinite"],
        )
        return False
    embedding.register_buffer(TABLE, table, persistent=False)
    original = embedding.forward
    embedding.forward = _replicated_forward(embedding, original)
    logger.info(
        "[dsv41] site=%s used=True vocab=%d rows=%d dim=%d tp=%d table_gib=%.3f "
        "neg_zero=%d",
        SITE,
        embedding.org_vocab_size,
        table.shape[0],
        table.shape[1],
        embedding.tp_size,
        table.numel() * table.element_size() / 2**30,
        counts["neg_zero"],
    )
    return True


def _check_own_rows(table: torch.Tensor, shard: torch.Tensor, rank: int) -> None:
    """This rank's rows of the gathered table, bit for bit. A wrong gather fails
    the boot: falling back on one rank only would leave it in an all-reduce the
    others skip."""
    rows = shard.shape[0]
    own = table[rank * rows : (rank + 1) * rows]
    if table.shape[1:] != shard.shape[1:] or not torch.equal(
        own.view(torch.int16), shard.view(torch.int16)
    ):
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_EMBED_REPLICATED: the all-gathered table "
            f"{tuple(table.shape)} does not hold rank {rank}'s shard at its rows"
        )


def element_counts(table: torch.Tensor, chunks: int = 8) -> dict:
    """BF16 elements by bit class: integer tests, which no flush-to-zero touches."""
    counts = dict(subnormal=0, nonfinite=0, neg_zero=0)
    for part in table.chunk(chunks):
        bits = part.view(torch.int16).to(torch.int32) & 0xFFFF
        exponent, mantissa = bits & 0x7F80, bits & 0x007F
        counts["subnormal"] += int(((exponent == 0) & (mantissa != 0)).sum())
        counts["nonfinite"] += int((exponent == 0x7F80).sum())
        counts["neg_zero"] += int((bits == 0x8000).sum())
    return counts


def lookup(table: torch.Tensor, ids: torch.Tensor, vocab: int, gather) -> torch.Tensor:
    """``[T, D]`` rows of ``table`` for ``[T]`` ids as the vocab-parallel all-reduce
    returns them; ``gather(table, int32 ids)`` is the row kernel."""
    valid = (ids >= 0) & (ids < vocab)
    rows = gather(table, torch.where(valid, ids, 0).to(torch.int32))
    return torch.where(valid[:, None] & (rows != 0), rows, 0)


def _replicated_forward(embedding, original):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph

    max_tokens = tpu_envs.SGLANG_TPU_DSV41_EMBED_ROWS_MAX_TOKENS.get()
    op = embed_rows_in_graph.embed_rows_op()
    vocab = embedding.org_vocab_size

    def forward(input_):
        tokens = input_.numel()
        if (
            not torch.compiler.is_compiling()
            or input_.device.type == "cpu"
            or tokens > max_tokens
        ):
            return original(input_)
        _log_rows(tokens)
        out = lookup(embedding.get_buffer(TABLE), input_.reshape(-1), vocab, op)
        return out.reshape(*input_.shape, out.shape[-1])

    return forward


def _log_rows(tokens: int) -> None:
    # The direct tracer only: under Dynamo a log line breaks fullgraph capture.
    if torch.compiler.is_dynamo_compiling() or tokens in _LOGGED:
        return
    _LOGGED.add(tokens)
    logger.info("[dsv41] site=%s in_graph=True rows=%d", SITE, tokens)


def hook_specs() -> list:
    """Only with the flag on; otherwise nothing is registered."""
    from sglang.srt.plugins.hook_registry import HookType

    if not enabled():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare,
            HookType.AFTER,
        )
    ]
