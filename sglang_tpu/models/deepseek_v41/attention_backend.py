# SPDX-License-Identifier: Apache-2.0
"""TPU attention backend for DeepSeek-V4.1 (compress ratios 0, 1 and 2).

Core ``MQALayer`` drives each layer; on a non-CUDA platform it calls:

- ``prepare_mqa_qkv``: q_norm, wq_b and RoPE on q; kv_norm and RoPE on kv.
- ``forward_low_ratio_sources`` (ratio 1/2 kv_source and index_source layers):
  compress, publish main KV and index keys, run the indexer selection.
- ``forward``: SWA write of this step's kv, then CSA2 over the SWA window plus the
  selected compressed records of the layer's kv_source. CSA2 inverse-rotates its
  output, so ``apply_mqa_inv_rope`` is the identity.

The control plane is sglang's: per-token request rows, ``out_cache_loc``, the full
page table ``req_to_token[req, ::256] // 256``, the SWA page table through
``full_to_swa_index_mapping`` at 64-token pages, ``c1/c2_out_loc = full_loc // r``
on group-completing tokens (core ``_low_ratio_compression_metadata``) and the
indexer page table from core ``expand_index_page_table``. The ratio-2 compressor
ports core ``_low_ratio_pair_partners`` on the pool's request-scoped pair state,
with the ring write through the donated ``csa2_ops.write_rows``.

Padding tokens (``out_cache_loc == 0`` or past the batch's real tokens) never write
a cache (record -1) and produce zeros.

Under ``--enable-encoder-swa-bounded-replay`` the pool keeps SWA in a request window
(``request_window.py``) and core folds each prefix hit's last <=128 cached tokens in
front of its extend (``encoder_swa_replay.fold_encoder_swa_replay``). Those replay
rows rebuild the window: they write SWA and attend from the hit's replay start
(``encoder_swa_row_floor``), but publish no compressed record and touch no pair
state, since the cache hit already holds both (``encoder_swa_compress_rows``).

Kernels come from ``ops/csa2.py`` and ``ops/indexer.py``; tests replace them
through ``csa2_ops`` / ``indexer_ops``.

IMPORTANT: Do NOT add ``from __future__ import annotations``; see
``sglang_tpu/dsv4/dsv4_attention_backend.py``.
"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional, Sequence, Tuple

import msgspec
import torch
import torch.nn.functional as F
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.dp_attention import set_dp_buffer_len_from_batch
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    get_server_return_hidden_states_mode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_tpu.compilation.compiled_forward_shim import _REAL_B_KEY
from sglang_tpu.models.deepseek_v41.decoder_replay import (
    DecoderReplayPlan,
    decoder_prompt_bounds,
    plan_decoder_replay,
)

# The pool owns the page layout the kernels read; the backend only indexes it.
from sglang_tpu.models.deepseek_v41.memory_pool import (
    FULL_PAGE_TOKENS,
    INDEX_PAGE_SIZE,
    LOW_RATIOS,
    SWA_PAGE_TOKENS,
)
from sglang_tpu.models.deepseek_v41.request_window import (
    WINDOW_TOKENS,
    DSV41TPURequestWindow,
    WindowPlan,
    decode_window_pages,
    extend_window_pages,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


# =============================================================================
# RoPE
# =============================================================================


def rope_table(freqs: torch.Tensor) -> torch.Tensor:
    """fp32 ``[max_pos, rope_dim]`` ``[cos | sin]`` table of a layer's ``freqs_cis``
    (complex, or already converted by ``_prewarm_model_caches``)."""
    if freqs.is_complex():
        from sglang_tpu.dsv4.dsv4_memory_pool import get_or_build_cos_sin_cache

        return get_or_build_cos_sin_cache(freqs)
    return freqs


def rope_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Core ``rope_tail`` numerics on a ``[cos | sin]`` table: rotate the last
    ``rope_dim`` features as interleaved (even, odd) complex pairs, in fp32."""
    rope_dim = table.shape[-1]
    half = rope_dim // 2
    rows = table[positions].float()
    cos, sin = rows[:, :half], rows[:, half:]
    if inverse:
        sin = -sin
    shape = (x.shape[0], *([1] * (x.ndim - 2)), half)
    cos, sin = cos.view(shape), sin.view(shape)
    tail = x[..., -rope_dim:].float().unflatten(-1, (half, 2))
    even, odd = tail[..., 0], tail[..., 1]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
    return torch.cat((x[..., :-rope_dim], rotated.flatten(-2).to(x.dtype)), -1)


def apply_rope(
    x: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    """The V4 Pallas RoPE on TPU (same pairing and table), ``rope_reference`` elsewhere."""
    table = rope_table(freqs)
    if x.device.type == "tpu":
        from sglang_tpu.dsv4.dsv4_attention_backend import apply_tpu_dsv4_rope

        return apply_tpu_dsv4_rope(x, positions, table)
    return rope_reference(x, positions, table)


# =============================================================================
# Per-step metadata
# =============================================================================


class LowRatioMetadata(NamedTuple):
    # [T] int32 compressed write record: full_loc // r on group-completing real
    # tokens, else -1.
    out_loc: torch.Tensor
    # [T] int32 visible compressed records (pos + 1) // r; 0 on padding.
    lengths: torch.Tensor
    # [B, C * 256 / r / 128] int32 indexer page table.
    index_pages: torch.Tensor


class DecoderTail(msgspec.Struct, frozen=True):
    """Fixed TPU decoder layout, with valid rows followed by masked padding."""

    token_indices: torch.Tensor
    output_indices: torch.Tensor
    positions: torch.Tensor
    num_real_rows: torch.Tensor
    extend_seq_lens_cpu: tuple[int, ...]
    skip_decoder: bool

    def rows(self, value: torch.Tensor) -> torch.Tensor:
        return value.index_select(0, self.token_indices)

    def restore_rows(self, value: torch.Tensor) -> torch.Tensor:
        # Padded positions all gather the final zero row. This avoids many
        # padded rows scattering to the same destination.
        zero = value.new_zeros((1, *value.shape[1:]))
        return torch.cat((value, zero), dim=0).index_select(0, self.output_indices)


# A dataclass like DSV4TPUForwardMetadata: layers set fields on it inside the
# compiled forward, where msgspec.Struct mutation is untested.
@dataclass
class DSV41TPUForwardMetadata:
    """Built on the host once per forward; shared by every layer of the step."""

    # [T] int32 token positions (padding rows as the batch padded them).
    positions: torch.Tensor
    # [B + 1] int32 request row boundaries; each request's rows are contiguous.
    query_start_loc: torch.Tensor
    # [T] int32 batch row of each token, -1 for padding; the indexer's requests.
    token_rows: torch.Tensor
    # [T] int32 req_pool_idx of each token (core token_req_indices), 0 for padding.
    token_req_pool: torch.Tensor
    # [T] bool: a real token with a cache slot.
    valid: torch.Tensor
    # [T] bool: a valid token that compresses (not a folded replay row).
    compress_valid: torch.Tensor
    # [T] int32 scheduler full_loc; TPU lowering rejects 64-bit integer vectors.
    out_cache_loc: torch.Tensor
    # [B, C] int32 full page ids, C = ceil(context_len / 256); also main KV pages.
    full_pages: torch.Tensor
    # [B, 4C] int32 SWA 64-token page ids; 0 is the null page (evicted or unmapped).
    swa_pages: torch.Tensor
    # [B] int32 earliest visible SWA position: a folded hit's replay start, else 0.
    swa_minimum: torch.Tensor
    low_ratio: Dict[int, LowRatioMetadata]
    # Direct tracer only: (local row ids, staged rows) of the host-staged Engram
    # lookup (engram_host), carried here as graph inputs because the tracer
    # rebuilds ForwardBatch from its dataclass fields only. None otherwise.
    engram: Optional[tuple] = None
    # Request-window row moves of an extend forward (history in, window out).
    swa_window_plan: Optional[WindowPlan] = None
    late_layer_tail: Optional[DecoderTail] = None
    decoder_metadata: Optional["DSV41TPUForwardMetadata"] = None
    is_decoder_tail: bool = False

    # Filled lazily during the forward.
    swa_meta: Optional[torch.Tensor] = None
    swa_bounds: Optional[torch.Tensor] = None
    swa_write_records: Optional[torch.Tensor] = None
    # Latest index_source selection per ratio, read by every later layer of that
    # ratio (core sparse_page_indices(ratio)); [T, 512] int32, valid prefix.
    selected: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Candidate blocks published by config.candidate_source_layer_id.
    candidates: Optional[torch.Tensor] = None
    # (ratio, index source layer) -> indexer_ops.prepare_candidates result,
    # gathered once and read by every candidate consumer of that source.
    prepared_candidates: Dict[tuple, tuple] = field(default_factory=dict)
    # Gather group's first layer -> its gathered main KV (csa2_ops.attention with
    # keep_gathered), read by the group's later layers and dropped at its last.
    gathered_main: Dict[int, tuple] = field(default_factory=dict)


# Host-built fields: the direct tracer's graph inputs. The rest is per-forward
# scratch the layers fill, so it is left out of the pytree and every unflatten
# starts it empty: warmup and serving then flatten to the same structure.
_METADATA_INPUT_FIELDS = (
    "positions",
    "query_start_loc",
    "token_rows",
    "token_req_pool",
    "valid",
    "compress_valid",
    "out_cache_loc",
    "full_pages",
    "swa_pages",
    "swa_minimum",
    "low_ratio",
    "engram",
    "swa_window_plan",
    "late_layer_tail",
    "decoder_metadata",
)


def _register_metadata_pytree() -> None:
    try:
        from jax import tree_util
    except ModuleNotFoundError:  # CPU unit tests without JAX
        return
    tail_tensors = ("token_indices", "output_indices", "positions", "num_real_rows")
    tree_util.register_pytree_with_keys(
        DecoderTail,
        lambda t: (
            tuple((tree_util.GetAttrKey(k), getattr(t, k)) for k in tail_tensors),
            t.skip_decoder,
        ),
        # Direct tracing reads only tensors and the globally agreed skip decision.
        lambda skip, children: DecoderTail(*children, (), skip),
    )
    # Keyed by attribute: direct_compile resolves every leaf of a deferred call
    # through its key path and accepts only GetAttr / Dict / Sequence keys.
    tree_util.register_pytree_with_keys(
        DSV41TPUForwardMetadata,
        lambda m: (
            tuple(
                (tree_util.GetAttrKey(f), getattr(m, f)) for f in _METADATA_INPUT_FIELDS
            ),
            m.is_decoder_tail,
        ),
        lambda decoder_tail, children: DSV41TPUForwardMetadata(
            **dict(zip(_METADATA_INPUT_FIELDS, children)), is_decoder_tail=decoder_tail
        ),
    )


_register_metadata_pytree()


def _as_cpu_int64(values, length: int) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        out = values.detach().to(device="cpu", dtype=torch.int64)
    else:
        out = torch.tensor(list(values), dtype=torch.int64)
    out = out[:length]
    if out.shape[0] < length:
        out = F.pad(out, (0, length - out.shape[0]))
    return out


def _request_token_counts(forward_batch: ForwardBatch, bs: int) -> torch.Tensor:
    """[B] int64 query rows of each batch row; bucket-padding rows get 0."""
    mode = forward_batch.forward_mode
    real_bs = min(bs, int(getattr(forward_batch, _REAL_B_KEY, bs)))
    counts = torch.zeros(bs, dtype=torch.int64)
    if mode.is_idle():
        return counts
    if mode.is_decode():
        counts[:real_bs] = 1
        return counts
    if mode.is_target_verify():
        # extend_seq_lens is not set on verify batches; every request has the same width.
        spec_info = forward_batch.spec_info
        assert spec_info is not None, "a verify batch carries spec_info"
        counts[:real_bs] = int(spec_info.draft_token_num)
        return counts
    if mode.is_extend():
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens
        assert lens is not None, "an extend batch carries extend_seq_lens"
        counts[:real_bs] = _as_cpu_int64(lens, bs)[:real_bs]
        return counts
    raise NotImplementedError(
        f"DeepSeek-V4.1 TPU attention serves extend, decode and target verify, not {mode.name}"
    )


def _full_page_table(
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, columns: int
) -> torch.Tensor:
    """[B, columns] int64: page p of a request is req_to_token[req, 256 p] // 256."""
    starts = req_to_token[req_pool_indices.to(req_to_token.device), ::FULL_PAGE_TOKENS]
    starts = starts[:, :columns].to("cpu", torch.int64)
    if starts.shape[1] < columns:
        starts = F.pad(starts, (0, columns - starts.shape[1]))
    return starts // FULL_PAGE_TOKENS


def _swa_page_table(
    full_pages: torch.Tensor, full_to_swa_index_mapping: Optional[torch.Tensor]
) -> torch.Tensor:
    """[B, 4C] int64: each logical page's SWA start split into 64-token pages.

    A page whose SWA peer is gone (mapping 0) maps to the null page 0."""
    if full_to_swa_index_mapping is None:
        swa_starts = full_pages * FULL_PAGE_TOKENS
    else:
        mapping = full_to_swa_index_mapping
        lookup = (full_pages * FULL_PAGE_TOKENS).clamp(0, mapping.shape[0] - 1)
        swa_starts = mapping[lookup.to(mapping.device)].to("cpu", torch.int64)
    sub_pages = FULL_PAGE_TOKENS // SWA_PAGE_TOKENS
    pages = swa_starts[..., None] // SWA_PAGE_TOKENS + torch.arange(sub_pages)
    pages = torch.where((swa_starts > 0)[..., None], pages, 0)
    return pages.reshape(full_pages.shape[0], -1)


def _low_ratio_metadata(
    *,
    ratio: int,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
    full_pages: torch.Tensor,
) -> LowRatioMetadata:
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        _low_ratio_compression_metadata,
    )
    from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table

    seq_lens_casual = positions + 1
    out_loc, _ = _low_ratio_compression_metadata(ratio, seq_lens_casual, out_cache_loc)
    return LowRatioMetadata(
        out_loc=out_loc.masked_fill(~compress_valid, -1).to(torch.int32),
        lengths=torch.where(valid, seq_lens_casual // ratio, 0).to(torch.int32),
        index_pages=expand_index_page_table(
            full_pages.to(torch.int32),
            full_page_size=FULL_PAGE_TOKENS,
            compress_ratio=ratio,
            index_page_size=INDEX_PAGE_SIZE,
        ).to(torch.int32),
    )


def _fold_masks(
    forward_batch: ForwardBatch,
    *,
    num_tokens: int,
    query_start_loc: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """([B] int64 SWA floor, [T] compress mask) of a folded extend; padding rows,
    past the folded rows, have floor 0."""
    bs = query_start_loc.shape[0] - 1
    row_floor = forward_batch.encoder_swa_row_floor
    if row_floor is None:
        return torch.zeros(bs, dtype=torch.int64), valid
    floor_rows = _as_cpu_int64(row_floor, num_tokens)
    first_rows = query_start_loc[:-1].clamp(max=max(num_tokens - 1, 0))
    counts = query_start_loc[1:] - query_start_loc[:-1]
    floor = torch.where(counts > 0, floor_rows[first_rows], 0)
    compress = torch.zeros(num_tokens, dtype=torch.bool)
    keep = forward_batch.encoder_swa_compress_rows.detach().to("cpu", torch.int64)
    compress[keep] = True
    return floor, valid & compress


def _window_swa_table(
    *,
    forward_batch: ForwardBatch,
    window: DSV41TPURequestWindow,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
    minimum: torch.Tensor,
    columns: int,
) -> Tuple[torch.Tensor, Optional[WindowPlan]]:
    """[B, columns] int64 SWA table of a request-window forward and its row moves."""
    if not forward_batch.forward_mode.is_extend():
        return decode_window_pages(req_pool_indices, columns), None
    counts = query_start_loc[1:] - query_start_loc[:-1]
    last = max(positions.shape[0] - 1, 0)
    first = torch.where(counts > 0, positions[query_start_loc[:-1].clamp(max=last)], 0)
    return extend_window_pages(
        slots=req_pool_indices,
        first=first,
        counts=counts,
        minimum=minimum,
        columns=columns,
        base_page=window.workspace_first_page,
        capacity_pages=window.workspace_pages,
    )


def build_forward_metadata(
    forward_batch: ForwardBatch,
    *,
    req_to_token: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    max_context_len: int,
    low_ratios: Sequence[int],
    device: torch.device,
    decoder_plan: Optional[DecoderReplayPlan] = None,
    decoder_rows: int = 0,
) -> DSV41TPUForwardMetadata:
    """Host-side metadata from the sglang batch, moved to ``device`` once."""
    bs = int(forward_batch.batch_size)
    positions = forward_batch.positions.detach().to("cpu", torch.int64)
    num_tokens = positions.shape[0]
    out_cache_loc = _as_cpu_int64(forward_batch.out_cache_loc, num_tokens)

    counts = _request_token_counts(forward_batch, bs)
    query_start_loc = F.pad(torch.cumsum(counts, 0), (1, 0))
    real_tokens = int(query_start_loc[-1])
    assert real_tokens <= num_tokens, f"{real_tokens=} > {num_tokens=}"
    token_rows = torch.full((num_tokens,), -1, dtype=torch.int64)
    token_rows[:real_tokens] = torch.repeat_interleave(torch.arange(bs), counts)
    valid = (token_rows >= 0) & (out_cache_loc > 0)
    token_rows = token_rows.masked_fill(~valid, -1)
    req_pool_indices = _as_cpu_int64(forward_batch.req_pool_indices, bs)
    token_req_pool = req_pool_indices[token_rows.clamp_min(0)].masked_fill(~valid, 0)

    swa_minimum, compress_valid = _fold_masks(
        forward_batch,
        num_tokens=num_tokens,
        query_start_loc=query_start_loc,
        valid=valid,
    )

    if decoder_plan is not None:
        kept = torch.tensor(decoder_plan.row_indices, dtype=torch.int64)
        pad = decoder_rows - len(decoder_plan.row_indices)
        positions = F.pad(positions[kept], (0, pad))
        out_cache_loc = F.pad(out_cache_loc[kept], (0, pad))
        token_rows = F.pad(token_rows[kept], (0, pad), value=-1)
        token_req_pool = F.pad(token_req_pool[kept], (0, pad))
        valid = F.pad(valid[kept], (0, pad))
        compress_valid = F.pad(compress_valid[kept], (0, pad))
        counts = torch.tensor(decoder_plan.lengths, dtype=torch.int64)
        query_start_loc = F.pad(torch.cumsum(counts, 0), (1, 0))
        swa_minimum = torch.maximum(swa_minimum, torch.tensor(decoder_plan.swa_floors))

    columns = max(1, -(-int(max_context_len) // FULL_PAGE_TOKENS))
    full_pages = _full_page_table(req_to_token, req_pool_indices, columns)
    window_plan = None
    if swa_ring_valid_from is not None:
        # DSpark draft ring: every logical page is the slot's ring; rows before
        # valid_from belong to the slot's previous owner.
        swa_pages = decode_window_pages(
            req_pool_indices, columns * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS)
        )
        swa_minimum = torch.maximum(swa_minimum, swa_ring_valid_from[req_pool_indices])
    elif request_window is None:
        swa_pages = _swa_page_table(full_pages, full_to_swa_index_mapping)
    else:
        swa_pages, window_plan = _window_swa_table(
            forward_batch=forward_batch,
            window=request_window,
            positions=positions,
            query_start_loc=query_start_loc,
            req_pool_indices=req_pool_indices,
            minimum=swa_minimum,
            columns=columns * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS),
        )
    low_ratio = {
        ratio: _low_ratio_metadata(
            ratio=ratio,
            positions=positions,
            out_cache_loc=out_cache_loc,
            valid=valid,
            compress_valid=compress_valid,
            full_pages=full_pages,
        )
        for ratio in low_ratios
    }

    def put(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=device, non_blocking=True)

    return DSV41TPUForwardMetadata(
        positions=put(positions.to(torch.int32)),
        query_start_loc=put(query_start_loc.to(torch.int32)),
        token_rows=put(token_rows.to(torch.int32)),
        token_req_pool=put(token_req_pool.to(torch.int32)),
        valid=put(valid),
        compress_valid=put(compress_valid),
        out_cache_loc=put(out_cache_loc.to(torch.int32)),
        full_pages=put(full_pages.to(torch.int32)),
        swa_pages=put(swa_pages.to(torch.int32)),
        swa_minimum=put(swa_minimum.to(torch.int32)),
        low_ratio={
            ratio: LowRatioMetadata(*(put(t) for t in meta))
            for ratio, meta in low_ratio.items()
        },
        swa_window_plan=(
            None if window_plan is None else WindowPlan(*(put(t) for t in window_plan))
        ),
        is_decoder_tail=decoder_plan is not None,
    )


# =============================================================================
# Backend
# =============================================================================


_MAX_BLOCK_ROWS = 64


def _check_supported(config) -> None:
    from sglang.srt.runtime_context import get_parallel, get_spec

    parallel = get_parallel()
    for name in ("pp_size", "attn_cp_size", "attn_dcp_size", "attn_tp_size"):
        if getattr(parallel, name) != 1:
            raise NotImplementedError(
                f"DeepSeek-V4.1 TPU attention needs {name} == 1 "
                "(attention TP1 per DP rank)"
            )
    spec = get_spec()
    algorithm = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    if not (algorithm.is_none() or algorithm.is_dspark()):
        raise NotImplementedError(
            f"DeepSeek-V4.1 TPU attention serves DSPARK speculation only, not {algorithm}"
        )
    # CSA2 serves non-causal requests of at most 64 queries; the draft block and
    # the verify window are gamma + 1 rows.
    rows = spec.speculative_num_draft_tokens
    if algorithm.is_dspark() and rows is not None and rows > _MAX_BLOCK_ROWS:
        raise ValueError(
            f"DSpark verify of {rows} rows exceeds "
            f"the {_MAX_BLOCK_ROWS} non-causal CSA2 queries"
        )
    if set(config.compress_ratios) - {0, *LOW_RATIOS}:
        raise ValueError(
            "DeepSeek-V4.1 TPU attention serves ratios 0/1/2, got "
            f"{sorted(set(config.compress_ratios))}"
        )
    if int(config.sliding_window) != 128 or int(config.head_dim) != 512:
        raise ValueError("CSA2 requires sliding_window 128 and head_dim 512")
    _check_index_sources(config)


def _check_index_sources(config) -> None:
    """Every ratio 1/2 layer attends with the selection of the latest preceding
    index_source of its ratio (core reads sparse_page_indices(ratio))."""
    ratios = list(config.compress_ratios)
    for layer_id, ratio in enumerate(ratios):
        if ratio in LOW_RATIOS and not any(
            s <= layer_id and ratios[s] == ratio for s in config.index_source_layer_ids
        ):
            raise ValueError(f"layer {layer_id} has no ratio-{ratio} index source")


def main_gather_groups(
    *,
    compress_ratios: Sequence[int],
    index_source_layer_ids: Sequence[int],
    source_layer_of,
    layer_ids: Sequence[int],
) -> Dict[int, Tuple[int, int]]:
    """layer_id -> (first, last) layer of its main-KV gather group.

    Ratio 1/2 layers that read one main KV source with one selection gather the
    same records: only kv_source layers publish main KV and only index_source
    layers select, both before their own attention, so a group's first layer
    is the one that changes either.
    """
    members: Dict[Tuple[int, int], list] = {}
    for layer_id in layer_ids:
        ratio = compress_ratios[layer_id]
        if ratio not in LOW_RATIOS:
            continue
        selector = max(
            s
            for s in index_source_layer_ids
            if s <= layer_id and compress_ratios[s] == ratio
        )
        key = (source_layer_of(layer_id), selector)
        members.setdefault(key, []).append(layer_id)
    return {
        layer_id: (layers[0], layers[-1])
        for layers in members.values()
        for layer_id in layers
    }


class DSV41TPUAttnBackend(AttentionBackend):
    """DeepSeek-V4.1 CSA2 attention on sglang request/page metadata."""

    # Encoder replay rows run inside the extend forward (see the module docstring).
    folds_encoder_swa_replay: bool = True

    @property
    def tail_forward_metadata(self):
        metadata = self.forward_metadata
        return (
            metadata
            if metadata is not None and metadata.late_layer_tail is not None
            else None
        )

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__()
        model_config = model_runner.model_config
        config = model_config.hf_text_config
        _check_supported(config)
        self.model_runner = model_runner
        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.request_window = self.token_to_kv_pool.request_window
        self.max_context_len = int(model_config.context_len)
        self.page_size = FULL_PAGE_TOKENS
        self.index_topk = int(config.index_topk)
        self.forward_metadata: Optional[DSV41TPUForwardMetadata] = None
        from sglang.srt.runtime_context import get_exec

        self.decoder_replay_enabled = (
            get_exec().features.enable_decoder_swa_bounded_replay
            and not model_runner.is_draft_worker
        )
        if self.decoder_replay_enabled and self.request_window is None:
            raise ValueError(
                "TPU decoder replay requires an encoder SWA request window"
            )
        self._decoder_prompt_bounds = None
        self.decoder_warmup_rows = None
        self._last_kv_source = max(config.kv_source_layer_ids, default=-1)
        # The DSpark draft runs TARGET_VERIFY as one non-causal block per request.
        self.is_dspark_draft = (
            model_runner.is_draft_worker and model_runner.spec_algorithm.is_dspark()
        )
        # The draft carries the target config, but its stages are all ratio 0.
        self.low_ratios = (
            ()
            if self.is_dspark_draft
            else tuple(r for r in LOW_RATIOS if r in config.compress_ratios)
        )
        # The draft has no index layers, hence no candidate consumers.
        self.last_candidate_consumer = (
            {} if self.is_dspark_draft else self._last_candidate_consumers(config)
        )
        if self.last_candidate_consumer and config.candidate_topk_blocks > 0:
            from sglang_tpu.models.deepseek_v41.kernels.index_candidates.candidates import (
                validate_candidate_block_size,
            )

            validate_candidate_block_size(config.candidate_block_size)
        # layer_id -> (group's first layer, group's last layer) of main-KV gathers.
        self.gather_groups = (
            {}
            if self.is_dspark_draft
            else main_gather_groups(
                compress_ratios=config.compress_ratios,
                index_source_layer_ids=config.index_source_layer_ids,
                source_layer_of=self.token_to_kv_pool.source_layer_of,
                layer_ids=[
                    i
                    for i, item in enumerate(self.token_to_kv_pool.layer_mapping)
                    if item is not None
                ],
            )
        )
        # layer_id -> fp32 [cos | sin] table; forward only sees the RadixAttention.
        # Attention layer id -> the module owning that layer's freqs_cis buffer.
        # The table is read through the owner at call time, so the direct tracer
        # sees the buffer it lifted, not a tensor captured at init.
        self.rope_owners: Dict[int, torch.nn.Module] = {}
        self.csa2_ops, self.indexer_ops = self._register_ops()
        # CSA2's fast main-record path reads exactly this many selected ids.
        self.selection_width = self.csa2_ops.MAX_SELECTED
        if self.index_topk > self.selection_width:
            raise ValueError(
                f"CSA2 attends at most {self.selection_width} compressed records, "
                f"got index_topk={self.index_topk}"
            )
        self._prewarm_model_caches()
        # The DSpark draft has no inner .model, Engram layers or image-token mask.
        if not self.is_dspark_draft:
            self._drop_text_only_image_mask(model_runner)

    @staticmethod
    def _drop_text_only_image_mask(model_runner) -> None:
        """Without multimodal serving no prompt holds image tokens, so the forward's
        image-token torch.where after each Engram layer is the identity.

        The vision tower, MoE correction bias and hasher read vision_n_layers at
        construction, already done; only that where reads it in the forward, and
        its fused select has no valid TPU window ("Cannot find a valid window").
        """
        model = model_runner.model
        if model is None or model_runner.model_config.is_multimodal:
            return
        config = model.model.config
        if config.vision_n_layers > 0:
            config.vision_n_layers = 0

    @staticmethod
    def _register_ops():
        # Registration must precede torch.compile tracing.
        from sglang_tpu.dsv4.dsv4_attention_backend import _register_rope_op
        from sglang_tpu.models.deepseek_v41.ops import csa2, indexer

        _register_rope_op()  # apply_rope's Pallas RoPE op
        csa2.register_csa2_ops()
        indexer.register_indexer_ops()
        return csa2, indexer

    def _prewarm_model_caches(self) -> None:
        """Convert complex freqs_cis to [cos | sin] tables outside any trace and
        record each attention layer's table by layer id."""
        model = self.model_runner.model
        if model is None:
            return
        for module in model.modules():
            freqs = module._buffers.get("freqs_cis")
            if freqs is None:
                continue
            table = rope_table(freqs)
            if freqs.is_complex():
                module.register_buffer("freqs_cis", table, persistent=False)
            attn = module._modules.get("attn_mqa")
            if attn is not None:
                self.rope_owners[attn.layer_id] = module

    # ------------------------------------------------------------------ #
    # Runtime hooks (mirror DSV4TPUAttnBackend)
    # ------------------------------------------------------------------ #

    def support_triton(self) -> bool:
        return False

    def get_or_create_metadata(
        self, forward_batch: ForwardBatch
    ) -> DSV41TPUForwardMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        return self.forward_metadata

    @contextmanager
    def decoder_schedule(self, batch):
        previous = self._decoder_prompt_bounds
        self._decoder_prompt_bounds = decoder_prompt_bounds(
            batch, keep_hidden=get_server_return_hidden_states_mode().is_full()
        )
        try:
            yield
        finally:
            self._decoder_prompt_bounds = previous

    def _build_metadata(self, forward_batch, **kwargs):
        return build_forward_metadata(
            forward_batch,
            req_to_token=self.req_to_token,
            full_to_swa_index_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
            request_window=self.request_window,
            swa_ring_valid_from=self.token_to_kv_pool.swa_valid_from,
            max_context_len=self.max_context_len,
            low_ratios=self.low_ratios,
            device=self.device,
            **kwargs,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        metadata = self._build_metadata(forward_batch)
        self.forward_metadata = metadata
        warmup_rows = self.decoder_warmup_rows
        if not forward_batch.forward_mode.is_extend_without_speculative() or (
            self._decoder_prompt_bounds is None and warmup_rows is None
        ):
            return

        prefixes = tuple(forward_batch.extend_prefix_lens_cpu or ())
        counts = tuple(forward_batch.extend_seq_lens_cpu or ())
        bs = forward_batch.batch_size
        if warmup_rows is None:
            prompt_ends, whole_extend = self._decoder_prompt_bounds
        else:
            # Every rank compiles the same variant, including when just one rank
            # traces it for SPMD. No host collective runs during warmup.
            remaining = warmup_rows
            ends = []
            for prefix, count in zip(prefixes, counts, strict=True):
                keep = min(remaining, count)
                ends.append(prefix + count - keep + WINDOW_TOKENS)
                remaining -= keep
            prompt_ends, whole_extend = tuple(ends), (False,) * len(ends)
        missing = bs - len(prompt_ends)
        prefixes = prefixes[: len(prompt_ends)]
        counts = counts[: len(prompt_ends)]
        plan = plan_decoder_replay(
            prefix_lengths=prefixes + (0,) * missing,
            extend_lengths=counts + (0,) * missing,
            prompt_ends=prompt_ends + (0,) * missing,
            whole_extend=whole_extend + (False,) * missing,
            window=WINDOW_TOKENS,
        )
        count = len(plan.row_indices)
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        max_rows = count
        if warmup_rows is not None:
            max_rows = warmup_rows
        elif parallel.attn_dp_size > 1:
            peer_max = torch.tensor(count, dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(
                peer_max,
                op=torch.distributed.ReduceOp.MAX,
                group=parallel.tp_group.cpu_group,
            )
            max_rows = int(peer_max)
        encoder_rows = sum(counts)
        encoder_bucket = forward_batch.positions.shape[0]
        if not max_rows:
            if envs.SGLANG_LOG_FORWARD_ITERS.get():
                logger.info(
                    "DSV4.1 CED encoder_rows=%d encoder_bucket=%d decoder_rows=0 decoder_bucket=0",
                    encoder_rows,
                    encoder_bucket,
                )
            empty = metadata.positions.new_empty((0,))
            metadata.late_layer_tail = DecoderTail(
                empty, empty, empty, empty, plan.lengths, True
            )
            return

        # Use the primary prefill token grid and the same bucket on all peers.
        bucketer = self.model_runner.compile_policy.t_bucketer
        rows = min(bucketer.next_bucket(max_rows), encoder_bucket)
        if envs.SGLANG_LOG_FORWARD_ITERS.get():
            logger.info(
                "DSV4.1 CED encoder_rows=%d encoder_bucket=%d decoder_rows=%d decoder_bucket=%d",
                encoder_rows,
                encoder_bucket,
                count,
                rows,
            )
        metadata.decoder_metadata = tail = self._build_metadata(
            forward_batch, decoder_plan=plan, decoder_rows=rows
        )
        padded = rows - count
        indices = torch.tensor(plan.row_indices, dtype=torch.int32)
        output_indices = torch.full((encoder_bucket,), rows, dtype=torch.int32)
        output_indices[indices.long()] = torch.arange(count, dtype=torch.int32)
        metadata.late_layer_tail = DecoderTail(
            F.pad(indices, (0, padded)).to(self.device, non_blocking=True),
            output_indices.to(self.device),
            tail.positions,
            torch.tensor(count, dtype=torch.int32).to(self.device, non_blocking=True),
            plan.lengths,
            False,
        )

    def write_tail_source_kv(self, *, layer, x, positions, forward_batch):
        self.forward_low_ratio_sources(
            layer=layer,
            x=x,
            q_lora=None,
            positions=positions,
            forward_batch=forward_batch,
            run_indexer=False,
        )

    def enter_late_layer_tail(self, forward_batch):
        from sglang.srt.runtime_context import get_parallel

        metadata = self.forward_metadata
        tail = metadata.late_layer_tail
        self.forward_metadata = metadata.decoder_metadata
        fb = forward_batch
        saved = (
            metadata,
            fb.global_num_tokens_cpu,
            fb.global_num_tokens_gpu,
            fb.global_num_tokens_padded_cpu,
            fb.global_dp_buffer_len,
            fb.dp_local_start_pos,
            fb.dp_local_num_tokens,
            fb.global_num_token_non_padded,
            fb.num_token_non_padded,
        )
        fb.global_num_token_non_padded = fb.num_token_non_padded = tail.num_real_rows
        if fb.global_num_tokens_cpu is not None:
            rows = tail.positions.shape[0]
            dp = get_parallel().attn_dp_size
            fb.global_num_tokens_cpu = fb.global_num_tokens_padded_cpu = [rows] * dp
            fb.global_num_tokens_gpu = torch.full_like(fb.global_num_tokens_gpu, rows)
            fb.global_dp_buffer_len = rows * dp
            fb.dp_local_start_pos = fb.dp_local_num_tokens = None
            set_dp_buffer_len_from_batch(fb)
        return saved

    def exit_late_layer_tail(self, saved, forward_batch):
        fb = forward_batch
        (
            self.forward_metadata,
            fb.global_num_tokens_cpu,
            fb.global_num_tokens_gpu,
            fb.global_num_tokens_padded_cpu,
            fb.global_dp_buffer_len,
            fb.dp_local_start_pos,
            fb.dp_local_num_tokens,
            fb.global_num_token_non_padded,
            fb.num_token_non_padded,
        ) = saved
        if fb.global_num_tokens_cpu is not None:
            set_dp_buffer_len_from_batch(fb)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        self.init_forward_metadata(forward_batch)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        pass

    def init_forward_metadata_replay_cuda_graph(
        self, *args, forward_batch: Optional[ForwardBatch] = None, **kwargs
    ):
        if forward_batch is not None:
            self.init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def store_cache(self, layer_id: int, swa_k=None, forward_batch=None, **kwargs):
        # forward writes the SWA pages right before CSA2 reads them.
        pass

    # ------------------------------------------------------------------ #
    # MQALayer hooks
    # ------------------------------------------------------------------ #

    def prepare_mqa_qkv(
        self,
        layer,
        x_linear: torch.Tensor,
        q_lora: torch.Tensor,
        qkv_a: Optional[torch.Tensor],
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ):
        """Returns (normalized q_lora, RoPE'd q [T, H, 512], normed RoPE'd kv [T, 512])."""
        assert not layer.q_head_norm, "DeepSeek-V4.1 has no per-head q norm"
        # A module reference, never a tensor: safe to keep across traces.
        self.rope_owners.setdefault(layer.layer_id, layer)
        q_lora = layer.q_norm(q_lora)
        q, _ = layer.wq_b(q_lora)
        q = apply_rope(
            q.view(-1, layer.n_local_heads, layer.head_dim), positions, layer.freqs_cis
        )
        if qkv_a is not None:
            kv = qkv_a[..., layer.q_lora_rank :]
        else:
            kv, _ = layer.wkv(x_linear)
        kv = apply_rope(layer.kv_norm(kv), positions, layer.freqs_cis)
        if q_out is not None:
            q_out.copy_(q)
            q = q_out
        return q_lora, q, kv

    def apply_mqa_inv_rope(self, layer, o: torch.Tensor, positions: torch.Tensor):
        # CSA2 applies the inverse RoPE to its output.
        return o

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        run_compressor: bool = True,
        run_indexer: bool = True,
    ) -> None:
        """Ratio 1/2 kv_source and index_source work, before the layer's attention."""
        if forward_batch.forward_mode.is_idle() or not x.shape[0]:
            return
        metadata = self.get_or_create_metadata(forward_batch)
        assert x.shape[0] == metadata.positions.shape[0], (
            f"{x.shape[0]} rows, metadata for {metadata.positions.shape[0]}"
        )
        if (
            run_compressor
            and layer.compressor is not None
            and not (
                metadata.is_decoder_tail and layer.layer_id == self._last_kv_source
            )
        ):
            self._compress_and_publish(layer=layer, x=x, metadata=metadata)
        if run_indexer and layer.indexer is not None:
            self._select(layer=layer, x=x, q_lora=q_lora, metadata=metadata)

    def _compress_and_publish(self, *, layer, x, metadata) -> None:
        """Core _low_ratio_compress_torch + _low_ratio_write_group, publishing
        through the CSA2 and indexer ops."""
        pool = self.token_to_kv_pool
        ratio = layer.compress_ratio
        compressor = layer.compressor
        records = metadata.low_ratio[ratio].out_loc
        if ratio == 1:
            # Core's ratio-1 projection is the BF16 nn.Linear; accumulate in FP32
            # as the vllm-torchtpu compressor does (torch.mm on FP32 operands).
            kv = torch.mm(x.float(), compressor.wkv.weight.float().t())
            pooled, group_pos = kv, metadata.positions
        else:
            kv, score = compressor.project(x)  # FP32 (linear_bf16_fp32)
            pooled, group_pos = self._pool_pairs(
                layer=layer, kv=kv, score=score, metadata=metadata
            )
        # Core finish() rounds to BF16 before RMSNorm; keep FP32 through the norm
        # and round once afterwards, like vllm-torchtpu save_compress_norm.
        latent = compressor.norm(pooled.float()).to(torch.bfloat16)

        # Index keys come from the pre-RoPE latent.
        indexer = layer.indexer
        if indexer is not None and indexer.owns_k:
            keys = apply_rope(
                indexer.k_norm(indexer.wk(latent)), group_pos, layer.freqs_cis
            )
            index_k = pool.get_index_k_root(layer.layer_id)
            index_k.copy_(
                self.indexer_ops.write_index_k(
                    index_k,
                    records,
                    keys,
                    page_stride=pool.index_k_page_stride(layer.layer_id),
                )
            )
            # Candidate K gathered before this write is stale.
            metadata.prepared_candidates.pop(pool.index_source(layer.layer_id), None)

        latent = apply_rope(latent, group_pos, layer.freqs_cis)
        words, scales = pool.get_main_kv_roots(layer.layer_id)
        new_words, new_scales = self.csa2_ops.publish_main(
            words, scales, records, latent
        )
        words.copy_(new_words)
        scales.copy_(new_scales)

    def _pool_pairs(self, *, layer, kv, score, metadata):
        """Each odd token pools with its even partner, read from this batch or from
        the request's pair-state ring; the group position is the even token."""
        pos = metadata.positions
        partner_kv, partner_score = self._pair_partners(
            layer_id=layer.layer_id,
            kv=kv,
            score=score,
            req=metadata.token_req_pool,
            pos=pos,
            # Folded replay rows keep the cached pair state of their hit.
            pad=~metadata.compress_valid,
        )
        pooled = layer.compressor.pool_pairs(
            torch.stack([partner_kv, kv], dim=1),
            torch.stack([partner_score, score], dim=1),
        )
        return pooled, torch.where(pos % 2 == 1, pos - 1, pos)

    def _pair_partners(self, *, layer_id, kv, score, req, pos, pad):
        """Core ``_low_ratio_pair_partners``, writing the ring through the
        donated ``write_rows`` op after every read of the old ring.

        Core's in-place ``kv_score_buffer[state_loc] = value`` is not written
        back in the compiled TPU graph (84c46f2eaf)."""
        state = self.token_to_kv_pool.get_attention_compress_states(layer_id)
        ring = state.ring_size
        num_tokens = pos.shape[0]
        if not num_tokens:
            return kv, score

        # Even and padded positions never publish a ratio-2 pair; route their
        # carried lookup to the read-only -1 sentinel so reused slots never
        # leak stale state even without eager HBM clears.
        read_pos = (pos - 1).masked_fill(pad | ((pos % 2) == 0), -1)
        carried = state.get_state_by_state_loc(
            state.translate_from_req_position_to_state_loc(req, read_pos)
        )
        in_batch = torch.zeros_like(pad)
        in_batch[1:] = (
            (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
        )
        partner_kv = torch.where(in_batch[:, None], torch.roll(kv, 1, 0), carried.kv)
        partner_score = torch.where(
            in_batch[:, None], torch.roll(score, 1, 0), carried.score
        )

        # Keep only a request's last ring_size rows so each write hits a distinct
        # live slot; dropped and padding rows skip the write.
        keep = ~pad
        if num_tokens > ring:
            keep[:-ring] &= (req[:-ring] != req[ring:]) | pad[ring:]
        write_pos = pos.masked_fill(~keep, -1)
        slots = state.translate_from_req_position_to_state_loc(req, write_pos)
        buffer = (
            state.state_buffer
            if hasattr(state, "state_buffer")
            else state.kv_score_buffer.kv_score
        )
        values = torch.cat([kv, score], dim=-1)
        buffer.copy_(self.csa2_ops.write_rows(buffer, slots, values, carried.kv_score))
        return partner_kv, partner_score

    def _select(self, *, layer, x, q_lora, metadata) -> None:
        """Indexer query (core wq_b, head weights; RoPE on the last 64 dims), then
        the FP8 top-k over the layer's source index keys."""
        pool = self.token_to_kv_pool
        indexer = layer.indexer
        ratio = layer.compress_ratio
        low = metadata.low_ratio[ratio]
        num_tokens = x.shape[0]
        q, _ = indexer.wq_b(q_lora)
        q = q.view(num_tokens, indexer.n_heads, indexer.index_head_dim)
        q = apply_rope(q, metadata.positions, layer.freqs_cis)
        weights = indexer.head_weights_raw(x).float() * indexer.head_weight_scale
        has_candidates = indexer.candidate_topk_blocks > 0
        publish = has_candidates and indexer.is_candidate_source
        consume = has_candidates and indexer.uses_candidates
        if consume:
            if metadata.candidates is None:
                raise RuntimeError(
                    f"layer {layer.layer_id} consumes candidates before their source"
                )
            candidates = metadata.candidates
        else:
            # A source publishes into this buffer's width; other layers ignore it.
            width = indexer.candidate_topk_blocks if publish else 1
            candidates = torch.full(
                (num_tokens, width),
                -1,
                dtype=torch.int32,
                device=x.device,
            )
        block_size = max(1, indexer.candidate_block_size)
        width = low.index_pages.shape[1] * INDEX_PAGE_SIZE
        if consume and candidates.shape[1] * block_size < width:
            selected = self._select_prepared(
                layer=layer,
                q=q,
                weights=weights,
                candidates=candidates,
                metadata=metadata,
                block_size=block_size,
                width=width,
            )
            blocks = candidates
        else:
            selected, blocks = self.indexer_ops.select(
                q,
                weights,
                pool.get_index_k(layer.layer_id),
                low.index_pages,
                metadata.token_rows,
                low.lengths,
                candidates,
                topk=self.index_topk,
                block_size=block_size,
                publish=publish,
                page_stride=pool.index_k_page_stride(layer.layer_id),
            )
        if publish:
            metadata.candidates = blocks
        if selected.shape[1] < self.selection_width:
            selected = F.pad(
                selected, (0, self.selection_width - selected.shape[1]), value=-1
            )
        metadata.selected[ratio] = selected

    def _select_prepared(
        self, *, layer, q, weights, candidates, metadata, block_size, width
    ) -> torch.Tensor:
        """Candidate-consumer top-k; the candidate K gather runs once per source
        and batch and lives until its last consumer, as the epic's stage cache."""
        pool = self.token_to_kv_pool
        low = metadata.low_ratio[layer.compress_ratio]
        key = pool.index_source(layer.layer_id)
        prepared = metadata.prepared_candidates.get(key)
        if prepared is None:
            prepared = self.indexer_ops.prepare_candidates(
                pool.get_index_k(layer.layer_id),
                low.index_pages,
                candidates,
                metadata.token_rows,
                block_size=block_size,
                page_stride=pool.index_k_page_stride(layer.layer_id),
            )
            metadata.prepared_candidates[key] = prepared
        selected = self.indexer_ops.select_prepared(
            q,
            weights,
            low.lengths,
            prepared,
            width=width,
            topk=self.index_topk,
            block_size=block_size,
        )
        # Drop the gathered K after its last reader, as the epic's per-stage
        # scope does; kept on the metadata it outlives the forward (8.86 GB at
        # 2048 tokens) and the next program fails to load.
        if layer.layer_id >= self.last_candidate_consumer.get(key, -1):
            metadata.prepared_candidates.pop(key, None)
        return selected

    def _last_candidate_consumers(self, config) -> Dict[tuple, int]:
        """(ratio, index source) -> last index layer reading its candidates."""
        last: Dict[tuple, int] = {}
        source = config.candidate_source_layer_id
        for layer_id in sorted(config.index_source_layer_ids):
            if (
                0 <= source < layer_id
                and config.compress_ratios[layer_id] in LOW_RATIOS
            ):
                last[self.token_to_kv_pool.index_source(layer_id)] = layer_id
        return last

    # ------------------------------------------------------------------ #
    # Attention
    # ------------------------------------------------------------------ #

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return q.new_zeros(q.shape[0], q.shape[1], layer.v_head_dim)
        return self._attention(
            q=q, k=k, layer=layer, forward_batch=forward_batch, **kwargs
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kw):
        return self._attention(q=q, k=k, layer=layer, forward_batch=forward_batch, **kw)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kw):
        return self._attention(q=q, k=k, layer=layer, forward_batch=forward_batch, **kw)

    def _swa_metadata(self, metadata: DSV41TPUForwardMetadata) -> None:
        if metadata.swa_meta is not None:
            return
        meta, bounds, records = self.csa2_ops.swa_metadata(
            metadata.swa_pages,
            metadata.query_start_loc,
            metadata.positions,
            metadata.swa_minimum,
            non_causal=self.is_dspark_draft,
        )
        # Bounds are passed to attention only for the non-causal draft block.
        metadata.swa_meta = meta
        metadata.swa_bounds = bounds if self.is_dspark_draft else None
        metadata.swa_write_records = records.masked_fill(~metadata.valid, -1)

    def _attention(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: ForwardBatch,
        compress_ratio: int = 0,
        attn_sink: Optional[torch.Tensor] = None,
        **_,
    ) -> torch.Tensor:
        """SWA write of this step's kv (normed + RoPE'd), then CSA2 over SWA and the
        source layer's selected main records; the output is inverse-rotated.

        Core passes save_kv_cache=False with k = kv because prepare_mqa_qkv
        returned kv; this backend always owns the SWA write."""
        if not q.shape[0]:
            return q.new_empty(q.shape[0], q.shape[1], layer.v_head_dim)
        metadata = self.get_or_create_metadata(forward_batch)
        pool = self.token_to_kv_pool
        layer_id = layer.layer_id
        self._swa_metadata(metadata)

        swa_root = pool.get_swa_root(layer_id)
        kv = k.reshape(k.shape[0], -1).contiguous()
        records = metadata.swa_write_records
        plan = metadata.swa_window_plan
        if plan is not None:
            # One publish also copies ring history into the workspace pages the
            # chunk attends and the chunk's last window back into the ring.
            history = swa_root.reshape(-1, kv.shape[1])[plan.history_src]
            kv = torch.cat((kv, history, kv[plan.commit_token]))
            records = torch.cat((records, plan.history_dst, plan.commit_dst))
        swa_root.copy_(self.csa2_ops.publish_swa(swa_root, records, kv))
        swa = swa_root.view(-1, SWA_PAGE_TOKENS, swa_root.shape[-1])

        if attn_sink is None:
            sink = torch.zeros(q.shape[1], dtype=torch.float32, device=q.device)
        else:
            sink = attn_sink[: q.shape[1]].float().contiguous()
        cos_sin = rope_table(self.rope_owners[layer_id].freqs_cis)
        if compress_ratio:
            out = self._attend_main(
                q=q.contiguous(),
                swa=swa,
                sink=sink,
                cos_sin=cos_sin,
                layer=layer,
                compress_ratio=compress_ratio,
                metadata=metadata,
            )
        else:
            out = self.csa2_ops.attention(
                q.contiguous(),
                swa,
                metadata.swa_meta,
                metadata.swa_bounds,
                metadata.query_start_loc,
                metadata.positions,
                sink,
                cos_sin,
                0,
                float(layer.scaling),
            )
        return out.masked_fill(~metadata.valid[:, None, None], 0)

    def _attend_main(
        self, *, q, swa, sink, cos_sin, layer, compress_ratio, metadata
    ) -> torch.Tensor:
        """Main-KV attention; a gather group's first layer gathers the selected
        records and keeps them for the group's later layers."""
        layer_id = layer.layer_id
        first, last = self.gather_groups.get(layer_id, (layer_id, layer_id))
        common = dict(
            swa_pages=swa,
            swa_meta=metadata.swa_meta,
            query_start_loc=metadata.query_start_loc,
            positions=metadata.positions,
            sink=sink,
            cos_sin=cos_sin,
            compress_ratio=compress_ratio,
            scale=float(layer.scaling),
        )
        if layer_id != first:
            gathered = metadata.gathered_main.get(first)
            if gathered is None:
                raise RuntimeError(
                    f"layer {layer_id} reuses the main KV of layer {first}, "
                    "which did not gather it"
                )
            if layer_id >= last:
                # Released after its last reader; kept, it outlives the forward.
                metadata.gathered_main.pop(first)
            return self.csa2_ops.attention_gathered(q, gathered, **common)

        selected = metadata.selected.get(compress_ratio)
        if selected is None:
            raise RuntimeError(
                f"layer {layer_id} (ratio {compress_ratio}) attends before its "
                "index source selected"
            )
        pool = self.token_to_kv_pool
        words, scales = pool.get_main_kv(layer_id)
        main = (
            words,
            scales,
            selected,
            metadata.full_pages,
            pool.main_page_records(layer_id),
        )
        keep = last > layer_id
        result = self.csa2_ops.attention(
            q,
            common["swa_pages"],
            common["swa_meta"],
            None,
            common["query_start_loc"],
            common["positions"],
            sink,
            cos_sin,
            compress_ratio,
            common["scale"],
            main=main,
            keep_gathered=keep,
        )
        if not keep:
            return result
        out, gathered = result
        metadata.gathered_main[first] = gathered
        return out
