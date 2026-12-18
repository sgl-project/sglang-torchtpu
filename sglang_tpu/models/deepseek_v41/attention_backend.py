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

import collections
import contextlib
import functools
import logging
import operator
import os
import threading
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import msgspec
import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.compilation import host_input_mirror, slot_metadata
from sglang_tpu.compilation.compiled_forward_shim import _REAL_B_KEY
from sglang_tpu.experimental.speculative import extend_host_cuts as _extend_host_cuts
from sglang_tpu.experimental.speculative.idle_step import in_idle_step
from sglang_tpu.fused_eager import fused_eager_ops, submit
from sglang_tpu.models.deepseek_v41 import draft_fb_memo
from sglang_tpu.models.deepseek_v41 import extend_host_rows as _ext
from sglang_tpu.models.deepseek_v41 import publish_defer, topk_fill
from sglang_tpu.models.deepseek_v41.attention_tp import check_local_heads
from sglang_tpu.models.deepseek_v41.decoder_replay import (
    DecoderTail,
    TailView,
    tail_gather_scatter_enabled,
    tail_inverse_rows,
)

# The pool owns the page layout the kernels read; the backend only indexes it.
from sglang_tpu.models.deepseek_v41.memory_pool import (
    FULL_PAGE_TOKENS,
    LOW_RATIOS,
    PAGE_RECORDS,
    SWA_PAGE_TOKENS,
)
from sglang_tpu.models.deepseek_v41.metadata_pack import (
    lift_bases,
    lift_views,
    pack_upload,
    restore_views,
)
from sglang_tpu.models.deepseek_v41.ops.qb_rope import (
    register_qb_rope_head_op,
    register_qb_rope_op,
    supports_qb_rope,
)
from sglang_tpu.models.deepseek_v41.qa_chain_op import take_precomputed
from sglang_tpu.models.deepseek_v41.request_window import (
    WINDOW_TOKENS,
    DSV41TPURequestWindow,
    WindowPageMoves,
    WindowPlan,
    decode_window_pages,
    extend_window_pages,
    page_moves_enabled,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


# =============================================================================
# RoPE
# =============================================================================


def rope_table(freqs: torch.Tensor) -> torch.Tensor:
    """Lane-packed fp32 ``[ceil(max_pos / 2), 128]`` ``[cos | sin]`` table of a
    layer's ``freqs_cis`` (complex, or already converted by
    ``_prewarm_model_caches``); see ``get_or_build_rope_lane_table``."""
    if freqs.is_complex():
        from sglang_tpu.dsv4.dsv4_memory_pool import get_or_build_rope_lane_table

        return get_or_build_rope_lane_table(freqs)
    return freqs


def rope_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Core ``rope_tail`` numerics on a plain or lane-packed ``[cos | sin]``
    table: rotate the last ``rope_dim`` features as interleaved (even, odd)
    complex pairs, in fp32."""
    from sglang_tpu.dsv4.dsv4_memory_pool import lookup_cos_sin

    rows = lookup_cos_sin(table, positions).float()
    rope_dim = rows.shape[-1]
    half = rope_dim // 2
    cos, sin = rows[:, :half], rows[:, half:]
    if inverse:
        sin = -sin
    shape = (x.shape[0], *([1] * (x.ndim - 2)), half)
    cos, sin = cos.view(shape), sin.view(shape)
    tail = x[..., -rope_dim:].float().unflatten(-1, (half, 2))
    even, odd = tail[..., 0], tail[..., 1]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
    return torch.cat((x[..., :-rope_dim], rotated.flatten(-2).to(x.dtype)), -1)


def _backend_rope(backend, x, positions, freqs, rows=None) -> torch.Tensor:
    """``apply_rope(x, positions, freqs)``. SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: on the
    forward's shared rows (``rows``, or the backend's own when ``positions`` is
    ``metadata.positions``), the Pallas RoPE op on them instead (bitwise)."""
    if rows is None and (
        getattr(backend, "_shared_rope_rows_on", False)
        or getattr(backend, "_verify_rope_dedup_on", False)
    ):
        metadata = getattr(backend, "forward_metadata", None)
        if (
            x.device.type == "tpu"
            and metadata is not None
            and positions is metadata.positions
        ):
            rows = backend._shared_rope_rows(rope_table(freqs), metadata)
    if rows is None:
        return apply_rope(x, positions, freqs)
    from sglang_tpu.dsv4.dsv4_attention_backend import apply_tpu_dsv4_rope_rows

    return apply_tpu_dsv4_rope_rows(x, rows)


_SHARED_ROPE_ROWS_LOGGED: set = set()


def _log_shared_rope_rows(tokens: int, table_shape: tuple) -> None:
    # Once per traced row count and table: SGLANG_TPU_DSV41_SHARED_ROPE_ROWS engaged.
    # Not under Dynamo: a logger call breaks fullgraph tracing and the mutable set
    # becomes a guard (recompiles); direct_compile runs this as Python.
    if torch.compiler.is_dynamo_compiling():
        return
    key = (tokens, table_shape)
    if key not in _SHARED_ROPE_ROWS_LOGGED:
        _SHARED_ROPE_ROWS_LOGGED.add(key)
        logger.info(
            "[dsv41] site=shared_rope_rows used=True tokens=%d table=%s",
            tokens,
            "x".join(map(str, table_shape)),
        )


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
    # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT (draft_step_start.StepStartCarry): the
    # busy step-start op's inputs, expanded inside the draft program's trace into
    # this metadata's row fields (left None by the host build). A graph input only
    # with the flag (_METADATA_INPUT_FIELDS); None otherwise.
    step_start: Optional[Any] = None
    # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT (draft_step_start.RowsInTrace): the verify
    # forward's row op inputs, expanded inside its own program (bind_forward_metadata)
    # into the row fields; a graph input only with the flag.
    rows_in_trace: Optional[Any] = None
    # SGLANG_TPU_DSV41_WRITER_IN_TAIL (tail_writer.TailWriterCarry): the busy step's
    # draft KV writer inputs, run at the end of the verify program's trace. A graph
    # input only with the flag (_METADATA_INPUT_FIELDS); None otherwise.
    tail_writer: Optional[Any] = None
    # Request-window row moves of an extend forward (history in, window out), or
    # the same moves as whole pages under SGLANG_TPU_DSV41_SWA_PAGE_MOVES.
    swa_window_plan: Optional[Union[WindowPlan, WindowPageMoves]] = None
    # Decoder SWA bounded replay (decoder_replay.py): the decoder rows' own
    # metadata, and [D] int32 full-batch rows to gather them from (padding rows:
    # a row the decoder does not keep). None outside a decoder-replay extend.
    tail: Optional["DSV41TPUForwardMetadata"] = None
    tail_gather: Optional[torch.Tensor] = None
    # [T] int32: the decoder row each full-batch row comes back from, or -1 (a row
    # the decoder skipped), so the decoder rows come back by a gather instead of
    # a scatter. None with SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER=0.
    tail_inverse: Optional[torch.Tensor] = None
    # The decoder row bucket. Static pytree aux data, so the traced structure
    # carries it.
    tail_rows: Optional[int] = None

    # Filled lazily during the forward.
    swa_meta: Optional[torch.Tensor] = None
    swa_bounds: Optional[torch.Tensor] = None
    swa_write_records: Optional[torch.Tensor] = None
    # csa2.swa_plan of this forward's SWA publish records and the pages shape it
    # was built for; every layer writes the same records into same-shaped pages.
    swa_publish_plan: Optional[tuple] = None
    swa_publish_plan_shape: Optional[tuple] = None
    # Latest index_source selection per ratio, read by every later layer of that
    # ratio (core sparse_page_indices(ratio)); [T, 512] int32, valid prefix.
    selected: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Candidate blocks published by config.candidate_source_layer_id.
    candidates: Optional[torch.Tensor] = None
    # (ratio, index source layer) -> indexer_ops.prepare_candidates result,
    # gathered once and read by every candidate consumer of that source.
    prepared_candidates: Dict[tuple, tuple] = field(default_factory=dict)
    # The attention ops' [T, 2, 128] inverse-RoPE rotation per RoPE table,
    # built once per forward.
    inverse_rope: Dict[int, torch.Tensor] = field(default_factory=dict)
    # SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the [T, 64] FP32 cos/sin rows at this
    # forward's positions per lane-packed RoPE table, gathered once per forward.
    rope_rows: Dict[int, torch.Tensor] = field(default_factory=dict)
    # SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP: per-table derived RoPE views from the
    # single gather (even-position rows for ratio-2 compressor, [g, 64] padded
    # rows for MK prepare_step, and [g, 2, 128] padded inverse rotations).
    rope_rows_even: Dict[int, torch.Tensor] = field(default_factory=dict)
    rope_rows_padded: Dict[int, torch.Tensor] = field(default_factory=dict)
    inverse_rope_padded: Dict[int, torch.Tensor] = field(default_factory=dict)
    # Gather group's first layer -> its gathered main KV (csa2_ops.attention with
    # keep_gathered), read by the group's later layers and dropped at its last.
    gathered_main: Dict[int, tuple] = field(default_factory=dict)

    @property
    def packed_bases(self) -> tuple:
        """The upload buffers the packed input fields view (see ``lift_views``)."""
        if LAUNCH_INPUTS_FAST:
            return _lifted_bases(self)
        return _lifted_inputs(self)[1]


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
    "tail",
    "tail_gather",
    "tail_inverse",
)


def _step_start_in_draft_env() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.get())


# The carry is a graph input only with the flag, read once at import: flag off,
# the metadata pytree (and every program's inputs) is exactly as before.
STEP_START_FIELDS_ON = _step_start_in_draft_env()
if STEP_START_FIELDS_ON:
    _METADATA_INPUT_FIELDS = _METADATA_INPUT_FIELDS + ("step_start", "rows_in_trace")


def _shared_rope_rows_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.get())


def _verify_rope_dedup_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    return mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP)


def _verify_meta_prep_fused_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    return mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED)


def _writer_in_tail_env() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_WRITER_IN_TAIL.get())


# Same rule as the step-start carry: a graph input only with the flag, read once
# at import, so flag off the metadata pytree is exactly as before.
TAIL_WRITER_FIELDS_ON = _writer_in_tail_env()
if TAIL_WRITER_FIELDS_ON:
    _METADATA_INPUT_FIELDS = _METADATA_INPUT_FIELDS + ("tail_writer",)


def _fused_ep_enabled() -> bool:
    from sglang_tpu.models.deepseek_v41.fused_ep_op import is_dsv41_fused_ep_enabled

    return is_dsv41_fused_ep_enabled()


def _lifted_inputs(m: "DSV41TPUForwardMetadata") -> tuple:
    """``lift_views`` of the input fields (``tail`` keeps its own), cached per
    field identity: the reader of a replay resolves ``packed_bases`` by path."""
    values = tuple(getattr(m, f) for f in _METADATA_INPUT_FIELDS if f != "tail")
    key = tuple(map(id, values))
    cached = m.__dict__.get("_lifted")
    if cached is not None and cached[0] == key:
        return cached[1]
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.get():
        lifted = lift_views(values)
    else:
        lifted = (list(values), (), ())
    m.__dict__["_lifted"] = (key, lifted)
    return lifted


def _launch_inputs_fast_env() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST.get())


# SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST, read once at import (a launch reads
# packed_bases once per base, so a per-read env lookup would cost more than it saves).
LAUNCH_INPUTS_FAST = _launch_inputs_fast_env()
_LIFTED_FIELDS_GET = operator.attrgetter(
    *(f for f in _METADATA_INPUT_FIELDS if f != "tail")
)


def _lifted_bases(m: "DSV41TPUForwardMetadata") -> tuple:
    """``_lifted_inputs(m)[1]`` through ``lift_bases``: the same bases, cached per
    field identity like ``_lifted_inputs`` (the cache pins the field values, so
    their ids cannot be reused while it holds them)."""
    values = _LIFTED_FIELDS_GET(m)
    key = tuple(map(id, values))
    cached = m.__dict__.get("_lifted")
    if cached is not None and cached[0] == key:
        return cached[1][1]
    cached = m.__dict__.get("_lifted_bases")
    if cached is not None and cached[0] == key:
        return cached[2]
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.get():
        bases = lift_bases(values)
    else:
        bases = ()
    m.__dict__["_lifted_bases"] = (key, values, bases)
    return bases


def _register_metadata_pytree() -> None:
    try:
        from jax import tree_util
    except ModuleNotFoundError:  # CPU unit tests without JAX
        return
    lifted_fields = tuple(f for f in _METADATA_INPUT_FIELDS if f != "tail")

    def flatten(m):
        values, bases, specs = _lifted_inputs(m)
        children = [(tree_util.GetAttrKey(f), v) for f, v in zip(lifted_fields, values)]
        children.append((tree_util.GetAttrKey("tail"), m.tail))
        children.append((tree_util.GetAttrKey("packed_bases"), bases))
        return tuple(children), (m.tail_rows, specs)

    def unflatten(aux, children):
        tail_rows, specs = aux
        *values, tail, bases = children
        values = restore_views(values, bases, specs)
        return DSV41TPUForwardMetadata(
            **dict(zip(lifted_fields, values)), tail=tail, tail_rows=tail_rows
        )

    # Keyed by attribute: direct_compile resolves every leaf of a deferred call
    # through its key path and accepts only GetAttr / Dict / Sequence keys.
    tree_util.register_pytree_with_keys(DSV41TPUForwardMetadata, flatten, unflatten)


_register_metadata_pytree()


def _host_int64(values: torch.Tensor) -> torch.Tensor:
    """``values`` as int64 on the host, copied first and cast there.

    ``.to("cpu", torch.int64)`` on a device tensor of another dtype casts on
    the device before the copy: a program per shape, so a compile per batch
    size or token count at serving time.
    """
    return values.detach().to("cpu").to(torch.int64)


def _host_extend_positions(
    forward_batch: ForwardBatch, num_tokens: int
) -> Optional[torch.Tensor]:
    """[num_tokens] int64 positions of a pure extend, from its host extend lists.

    Core computes them on the device at the live token count, so reading them
    back (an int64 copy to the host) is a program per prompt length under
    decoder replay. They are prefix + arange(extend) per request, then zeros in
    the padding rows. None when the host lists cannot reproduce them.
    """
    if forward_batch.forward_mode != ForwardMode.EXTEND:
        return None
    # Explicit positions (spec inputs) are not prefix + arange.
    if (
        getattr(getattr(forward_batch, "spec_info", None), "positions", None)
        is not None
    ):
        return None
    prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    extend = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if prefix is None or extend is None or len(prefix) != len(extend):
        return None
    if sum(int(n) for n in extend) > num_tokens:
        return None
    positions = torch.zeros(num_tokens, dtype=torch.int64)
    offset = 0
    for start, count in zip(prefix, extend):
        start, count = int(start), int(count)
        positions[offset : offset + count] = torch.arange(start, start + count)
        offset += count
    return positions


def _extend_positions(forward_batch: ForwardBatch, num_tokens: int) -> torch.Tensor:
    # The compile policy's host mirror is the exact uploaded tensor: prefer it.
    # Positions derived from the extend length lists serve only batches it did
    # not mirror, as those lists can be stale where the mirror is not.
    host = host_input_mirror.host_copy(forward_batch, "positions")
    if host is not None:
        if forward_batch.forward_mode == ForwardMode.EXTEND:
            # SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS:
            # the spec worker's draft-KV write reuses these (a no-op unless it
            # asked for this forward's positions).
            _extend_host_cuts.offer_extend_positions(forward_batch, host)
        return _host_or_read(forward_batch, "positions", num_tokens)
    positions = _host_extend_positions(forward_batch, num_tokens)
    if positions is None:
        return _as_cpu_int64(forward_batch.positions, num_tokens)
    return positions


def _as_cpu_int64(values, length: int) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        out = _host_int64(values)
    else:
        out = torch.tensor(list(values), dtype=torch.int64)
    out = out[:length]
    if out.shape[0] < length:
        out = F.pad(out, (0, length - out.shape[0]))
    return out


def _host_or_read(forward_batch: ForwardBatch, name: str, length: int) -> torch.Tensor:
    """[length] int64 host value of ``forward_batch.<name>``.

    The compile policy keeps the host tensor it uploaded at the bucket shape
    (``host_input_mirror``); that copy replaces the blocking device read. Fields it
    did not upload, or that changed since, are read from the device as before.
    """
    device_value = getattr(forward_batch, name)
    host_value = host_input_mirror.host_copy(forward_batch, name)
    if host_value is None:
        return _as_cpu_int64(device_value, length)
    return _as_cpu_int64(host_value, length)


def _request_token_counts(
    forward_batch: ForwardBatch, req_pool_indices: torch.Tensor
) -> torch.Tensor:
    """Host query counts. The worker pads the end of the batch with pool slot 0."""
    bs = req_pool_indices.numel()
    mode = forward_batch.forward_mode
    real_bs = min(bs, int(getattr(forward_batch, _REAL_B_KEY, bs)))
    counts = torch.zeros(bs, dtype=torch.int64)
    if mode.is_idle():
        return counts
    if mode.is_decode():
        counts[:real_bs] = 1
    elif mode.is_target_verify():
        # extend_seq_lens is not set on verify batches; every request has the same width.
        spec_info = forward_batch.spec_info
        assert spec_info is not None, "a verify batch carries spec_info"
        counts[:real_bs] = int(spec_info.draft_token_num)
    elif mode.is_extend():
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens
        assert lens is not None, "an extend batch carries extend_seq_lens"
        counts[:real_bs] = _as_cpu_int64(lens, bs)[:real_bs]
    else:
        raise NotImplementedError(
            f"DeepSeek-V4.1 TPU attention serves extend, decode and target verify, not {mode.name}"
        )
    # DSpark constructs draft and target forwards at the physical DP bucket.
    # The shim can therefore regard even the reserved padding slots as real.
    return counts.masked_fill_(req_pool_indices == 0, 0)


def _unique_rows(req_pool_indices: torch.Tensor):
    """(unique slots, inverse) when padding repeats a slot (an extend's batch cap
    pads with slot 0), so row-wise tables are built once per distinct slot and
    expanded: exact, as each row depends on its slot only. None if all distinct."""
    if _distinct_host_slots(req_pool_indices):
        _SLOT_TABLE_CACHE_STATS["unique_skipped"] += 1
        return None
    unique, inverse = torch.unique(req_pool_indices, return_inverse=True)
    if unique.numel() == req_pool_indices.numel():
        return None
    return unique, inverse


def _full_page_table(
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, columns: int
) -> torch.Tensor:
    """[B, columns] int64: page p of a request is req_to_token[req, 256 p] // 256."""
    rows = _unique_rows(req_pool_indices)
    if rows is not None:
        unique, inverse = rows
        return _full_page_table(req_to_token, unique, columns)[inverse]
    starts = req_to_token[
        req_pool_indices.to(req_to_token.device),
        : columns * FULL_PAGE_TOKENS : FULL_PAGE_TOKENS,
    ]
    starts = _host_int64(starts)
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
        swa_starts = _host_int64(mapping[lookup.to(mapping.device)])
    sub_pages = FULL_PAGE_TOKENS // SWA_PAGE_TOKENS
    pages = swa_starts[..., None] // SWA_PAGE_TOKENS + torch.arange(sub_pages)
    pages = torch.where((swa_starts > 0)[..., None], pages, 0)
    return pages.reshape(full_pages.shape[0], -1)


def _low_ratio_rows(
    *,
    ratio: int,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(out_loc, lengths) of LowRatioMetadata: the row-dependent part."""
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        _low_ratio_compression_metadata,
    )

    seq_lens_casual = positions + 1
    out_loc, _ = _low_ratio_compression_metadata(ratio, seq_lens_casual, out_cache_loc)
    return (
        out_loc.masked_fill(~compress_valid, -1),
        torch.where(valid, seq_lens_casual // ratio, 0),
    )


def _index_pages(full_pages: torch.Tensor, ratio: int) -> torch.Tensor:
    """[B, C * 256 / r / 128] indexer page table of LowRatioMetadata."""
    from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table

    return expand_index_page_table(
        full_pages.to(torch.int32),
        full_page_size=FULL_PAGE_TOKENS,
        compress_ratio=ratio,
        index_page_size=PAGE_RECORDS,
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
    keep = _host_int64(forward_batch.encoder_swa_compress_rows)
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
    # A row past the table would alias the ring page of an earlier position;
    # the workspace build raises on it instead.
    attends = _attends_ring(forward_batch)
    ring = attends and int(positions.max()) < columns * SWA_PAGE_TOKENS
    if ring:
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
        requests=getattr(window, "plan_requests", None),
    )


_LOGGED_PAGE_MOVES = set()


def _log_page_moves(rows: int, moves: int) -> None:
    """Once per traced bucket: the engagement proof of SGLANG_TPU_DSV41_SWA_PAGE_MOVES."""
    if (rows, moves) in _LOGGED_PAGE_MOVES:
        return
    _LOGGED_PAGE_MOVES.add((rows, moves))
    logger.info(
        "[swa_page_moves] used=True rows=%d page_moves=%d (window records removed "
        "from the SWA publish: %d)",
        rows,
        moves,
        2 * moves // 3 * WINDOW_TOKENS,
    )


def _attends_ring(forward_batch: ForwardBatch) -> bool:
    """Whether a request-window forward reads and writes the slot rings directly.

    Decode does. A verify does too under SGLANG_TPU_DSV41_VERIFY_SWA_RING: its
    rows sit at most gamma + 1 past the window and the ring holds 256 positions,
    so it needs no workspace copy of the history."""
    from sglang_tpu.envs import envs as tpu_envs

    mode = forward_batch.forward_mode
    if not mode.is_extend():
        return True
    return mode.is_target_verify() and tpu_envs.SGLANG_TPU_DSV41_VERIFY_SWA_RING.get()


def _device_ring_table() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_DEVICE_RING_TABLE.get()


def _bounded_slot_tables() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES.get()


def _forward_kv_len_bound(
    forward_batch: ForwardBatch,
    slot_tables: Optional["SlotTables"],
    positions: Optional[torch.Tensor] = None,
) -> Optional[int]:
    """Host upper bound on the forward's KV lengths after its rows, needed only to
    check bounded slot tables; None when there is none."""
    if slot_tables is None or slot_tables.bound_tokens is None:
        return None
    bound = forward_batch.seq_lens_cpu
    if not isinstance(bound, torch.Tensor) or bound.numel() == 0:
        return None
    if positions is not None and positions.numel():
        return max(int(bound.max()), int(positions.max()) + 1)
    return int(bound.max())


class SlotTables(msgspec.Struct, frozen=True):
    """Metadata of a forward that depends on its request slots, not its rows.

    Built and uploaded ahead of the rows (``build_slot_tables``) while the device
    still runs the previous forward; the row metadata needs the device lengths.
    """

    # [B] int64 host slots the tables were built for.
    req_pool_indices: torch.Tensor
    # [B, C] int64 host full page ids, and their upload.
    full_pages: torch.Tensor
    full_pages_device: torch.Tensor
    # Uploaded SWA page table; None when the row metadata builds it (request
    # window, or a device full_to_swa mapping).
    swa_pages: Optional[torch.Tensor]
    # Uploaded LowRatioMetadata.index_pages per ratio.
    index_pages: Dict[int, torch.Tensor]
    # Positions the page columns were gathered for (SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES);
    # columns past it hold the null page 0. None: every column.
    bound_tokens: Optional[int] = None
    # Host indexer page tables per ratio when the slot-row cache built them
    # (SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE); the tail reuses them. None otherwise.
    index_host: Optional[Dict[int, torch.Tensor]] = None


def build_slot_tables(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    max_context_len: int,
    low_ratios: Sequence[int],
    device: torch.device,
    kv_len_bound: Optional[int] = None,
    row_cache: bool = False,
) -> SlotTables:
    """The slot-only tables of a forward over host ``req_pool_indices``; reads no device.

    ``row_cache`` (SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE, extend forwards): the
    full and indexer page rows from the per-slot row cache (extend_host_rows),
    bitwise the tables built here otherwise. Off the scheduler's thread the
    cache is not used (the plain build).

    ``kv_len_bound``: with SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES, an upper bound on
    every row's KV length; only the page columns below it (plus one page) are
    gathered, the rest stay the null page. The table shape is unchanged."""
    columns, gathered, bound_tokens = _slot_table_columns(max_context_len, kv_len_bound)
    cached = (
        _cached_page_rows(req_to_token, req_pool_indices, gathered, columns, low_ratios)
        if row_cache
        else None
    )
    index_host = None
    if cached is not None:
        full_pages, index_host = cached
    else:
        full_pages = _full_page_table(req_to_token, req_pool_indices, gathered)
        if gathered < columns:
            full_pages = F.pad(full_pages, (0, columns - gathered))
    tables = _slot_tables(
        req_pool_indices=req_pool_indices,
        full_pages=full_pages,
        full_pages_device=None,
        uses_window=request_window is not None,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        ring=swa_ring_valid_from is not None,
        low_ratios=low_ratios,
        device=device,
        index_host=index_host,
    )
    if index_host is not None:
        tables = msgspec.structs.replace(tables, index_host=index_host)
    if bound_tokens is None:
        return tables
    return msgspec.structs.replace(tables, bound_tokens=bound_tokens)


def _cached_page_rows(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    gathered: int,
    columns: int,
    low_ratios: Sequence[int],
) -> Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
    """(full_pages, {ratio: index_pages}) host tables from the slot-row cache,
    or None (a device or non-integer page table: the plain build)."""
    table = _ext.table_view(req_to_token)
    if table is None or req_pool_indices.device.type != "cpu":
        return None
    out = _ext.slot_page_rows(
        table,
        req_to_token,
        req_pool_indices.tolist(),
        gathered=gathered,
        columns=columns,
        ratios=tuple(low_ratios),
        page_records=PAGE_RECORDS,
    )
    return out


def _slot_table_columns(
    max_context_len: int, kv_len_bound: Optional[int]
) -> Tuple[int, int, Optional[int]]:
    """(table columns, gathered columns, bound_tokens) of build_slot_tables."""
    columns = _full_page_columns(max_context_len)
    bound_tokens = None
    gathered = columns
    if kv_len_bound is not None and _bounded_slot_tables():
        gathered = min(columns, _full_page_columns(kv_len_bound) + 1)
        # Every column gathered: the table is the full one and carries no bound.
        bound_tokens = gathered * FULL_PAGE_TOKENS if gathered < columns else None
    return columns, gathered, bound_tokens


def _full_page_columns(max_context_len: int) -> int:
    return max(1, -(-int(max_context_len) // FULL_PAGE_TOKENS))


def _slot_tables(
    *,
    req_pool_indices: torch.Tensor,
    full_pages: torch.Tensor,
    full_pages_device: Optional[torch.Tensor],
    uses_window: bool,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    ring: bool,
    low_ratios: Sequence[int],
    device: torch.device,
    index_host: Optional[Dict[int, torch.Tensor]] = None,
    full_upload: Optional[torch.Tensor] = None,
    ring_host: Optional[torch.Tensor] = None,
    ring_device: Optional[torch.Tensor] = None,
) -> SlotTables:
    """``full_pages_device``: an upload of ``full_pages`` to share, or None.
    ``index_host``: the indexer page tables, already built (the slot-row cache).
    ``full_upload`` / ``ring_host`` (the slot-table mirrors): ``full_pages`` and
    the draft ring's SWA table already as the int32 _upload_metadata casts them to.
    ``ring_device`` (SLOT_TABLE_DRAFT_LEAN): the draft ring's SWA table already
    uploaded on its own (an individual upload: the pack is the same without it)."""
    host: Dict[str, torch.Tensor] = {}
    if full_pages_device is None:
        host["full_pages"] = full_pages if full_upload is None else full_upload
    swa_columns = full_pages.shape[1] * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS)
    if ring and ring_device is not None:
        pass  # uploaded already, on its own
    elif ring:
        # DSpark draft ring: every logical page is the slot's ring.
        host["swa_pages"] = (
            decode_window_pages(req_pool_indices, swa_columns)
            if ring_host is None
            else ring_host
        )
    elif not uses_window and full_to_swa_index_mapping is None:
        host["swa_pages"] = _swa_page_table(full_pages, None)
    if index_host is None:
        index_host = _index_tables(full_pages, req_pool_indices, low_ratios)
    for ratio in low_ratios:
        host[f"index_pages.{ratio}"] = index_host[ratio]
    dev = _upload_metadata(host, device=device)
    return SlotTables(
        req_pool_indices=req_pool_indices,
        full_pages=full_pages,
        full_pages_device=dev.get("full_pages", full_pages_device),
        swa_pages=dev.get("swa_pages") if ring_device is None else ring_device,
        index_pages={ratio: dev[f"index_pages.{ratio}"] for ratio in low_ratios},
    )


def _index_tables(
    full_pages: torch.Tensor,
    req_pool_indices: torch.Tensor,
    low_ratios: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """{ratio: host indexer page table} of ``full_pages``, built once per
    distinct slot when padding repeats slots."""
    rows = _unique_rows(req_pool_indices)
    out = {}
    for ratio in low_ratios:
        if rows is None:
            out[ratio] = _index_pages(full_pages, ratio)
        else:
            # Row-wise in full_pages, whose rows repeat with the slots.
            unique, inverse = rows
            first = torch.zeros(unique.numel(), dtype=torch.int64)
            first.scatter_(
                0, inverse.flip(0), torch.arange(inverse.numel() - 1, -1, -1)
            )
            out[ratio] = _index_pages(full_pages[first], ratio)[inverse]
    return out


def _matching_slot_tables(
    slot_tables: Optional[SlotTables],
    *,
    req_pool_indices: torch.Tensor,
    columns: int,
    low_ratios: Sequence[int],
    kv_len_bound: Optional[int] = None,
) -> Optional[SlotTables]:
    """``slot_tables`` if built for these slots and this table shape, else None.

    Tables gathered for fewer positions than the forward's ``kv_len_bound`` (or
    with no bound to compare) are rebuilt in full."""
    if slot_tables is None:
        return None
    ok = (
        slot_tables.full_pages.shape[1] == columns
        and tuple(slot_tables.index_pages) == tuple(low_ratios)
        and torch.equal(slot_tables.req_pool_indices, req_pool_indices)
    )
    bound = slot_tables.bound_tokens
    if ok and bound is not None and (kv_len_bound is None or kv_len_bound > bound):
        _SLOT_TABLE_USE["short"] += 1
        ok = False
    _SLOT_TABLE_USE["hit" if ok else "miss"] += 1
    total = _SLOT_TABLE_USE["hit"] + _SLOT_TABLE_USE["miss"]
    if total == 1 or total % 1000 == 0 or (not ok and _SLOT_TABLE_USE["miss"] == 1):
        logger.info("DSV4.1 prebuilt slot tables: %s", _SLOT_TABLE_USE)
    return slot_tables if ok else None


# Prebuilt slot tables used / rebuilt (slots changed between prebuild and forward).
_SLOT_TABLE_USE: Dict[str, int] = {"hit": 0, "miss": 0, "short": 0}


# Host slot vectors up to this length are checked for repeats in Python.
_DISTINCT_CHECK_MAX = 64


def _distinct_host_slots(req_pool_indices: torch.Tensor) -> bool:
    """Whether the slots are provably all distinct, from a host check (no
    torch.unique). False when unsure: a device or long vector."""
    n = req_pool_indices.numel()
    if n <= 1:
        return True
    if (
        n > _DISTINCT_CHECK_MAX
        or req_pool_indices.dim() != 1
        or req_pool_indices.device.type != "cpu"
    ):
        return False
    return len(set(req_pool_indices.tolist())) == n


class _SlotTableEntry(NamedTuple):
    # [B, gathered] raw host page starts (req_to_token[slots, ::256]) the tables
    # were built from: with the key, every value build_slot_tables reads.
    starts: torch.Tensor
    tables: SlotTables
    # _version of every tensor in ``tables`` when cached (in-place write guard).
    versions: tuple
    # ``starts`` as (NumPy dtype, one bytes string per
    # row), or None (the check then takes the torch gather).
    starts_rows: Optional[tuple] = None
    # SLOT_TABLE_DRAFT_LEAN: the draft ring SWA table's provenance, when it was
    # uploaded on its own (not a view of a pack): (slots, table columns, device,
    # int32 host table, its upload, the upload's _version). None otherwise.
    ring: Optional[tuple] = None
    # Cut #2 (page_write_gen): (req_to_token.data_ptr(), page_write_gen) when
    # ``starts`` was last verified against ``req_to_token``, or None.
    page_gen: Optional[tuple[int, int]] = None


class _PageWriteTracker:
    """Monotonic page-start write generation tracker for one host req_to_token.

    Coupled with ``req_to_token._version`` so EVERY PyTorch write is observed:
    non-page-crossing decode slot writes reported via ``note_req_to_token_write``
    advance ``version`` without bumping ``page_write_gen``; any page-crossing
    write or any untracked write (extend, eviction, HiCache load-back, direct
    tensor mutation) bumps ``page_write_gen`` and forces full revalidation.
    """

    __slots__ = ("data_ptr", "shape", "stride", "dtype", "version", "page_write_gen")

    def __init__(
        self,
        data_ptr: int,
        shape: tuple,
        stride: tuple,
        dtype: torch.dtype,
        version: int,
        page_write_gen: int,
    ):
        self.data_ptr = data_ptr
        self.shape = shape
        self.stride = stride
        self.dtype = dtype
        self.version = version
        self.page_write_gen = page_write_gen


_PAGE_WRITE_TRACKERS: Dict[int, _PageWriteTracker] = {}
_PAGE_WRITE_GEN_SEQ: list[int] = [0]
_PAGE_WRITE_TRACKERS_MAX = 16


def _slot_carry_cut_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host_ceiling_cut_flag

    return host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY)


def _next_page_write_gen() -> int:
    _PAGE_WRITE_GEN_SEQ[0] += 1
    return _PAGE_WRITE_GEN_SEQ[0]


def note_req_to_token_write(
    req_to_token: torch.Tensor,
    v_before: int,
    v_after: int,
    *,
    crosses_page_start: bool,
) -> None:
    """Record a host ``req_to_token`` write transitioning ``v_before -> v_after``.

    Only a contiguous non-page-start write whose ``v_before`` matches the
    tracker's last observed ``version`` keeps ``page_write_gen`` unchanged; any
    page-start write or unobserved intervening write bumps ``page_write_gen``.
    """
    if req_to_token.device.type != "cpu" or req_to_token.is_inference():
        return
    tid = id(req_to_token)
    data_ptr = req_to_token.data_ptr()
    shape = tuple(req_to_token.shape)
    stride = req_to_token.stride()
    dtype = req_to_token.dtype
    tracker = _PAGE_WRITE_TRACKERS.get(tid)
    if (
        tracker is not None
        and tracker.data_ptr == data_ptr
        and tracker.shape == shape
        and tracker.stride == stride
        and tracker.dtype == dtype
        and tracker.version == v_before
        and not crosses_page_start
    ):
        tracker.version = v_after
        return
    gen = _next_page_write_gen()
    if tracker is None and len(_PAGE_WRITE_TRACKERS) >= _PAGE_WRITE_TRACKERS_MAX:
        _PAGE_WRITE_TRACKERS.clear()
    _PAGE_WRITE_TRACKERS[tid] = _PageWriteTracker(
        data_ptr, shape, stride, dtype, v_after, gen
    )


def _current_page_write_gen(req_to_token: torch.Tensor) -> Optional[tuple[int, int]]:
    """Return ``(data_ptr, page_write_gen)`` for ``req_to_token``, bumping
    ``page_write_gen`` if ``req_to_token._version`` moved via any untracked
    write. Returns None for tensors without version tracking."""
    if req_to_token.device.type != "cpu" or req_to_token.is_inference():
        return None
    cur_ver = req_to_token._version
    tid = id(req_to_token)
    data_ptr = req_to_token.data_ptr()
    shape = tuple(req_to_token.shape)
    stride = req_to_token.stride()
    dtype = req_to_token.dtype
    tracker = _PAGE_WRITE_TRACKERS.get(tid)
    if (
        tracker is not None
        and tracker.data_ptr == data_ptr
        and tracker.shape == shape
        and tracker.stride == stride
        and tracker.dtype == dtype
        and tracker.version == cur_ver
    ):
        return (data_ptr, tracker.page_write_gen)
    gen = _next_page_write_gen()
    if tracker is None and len(_PAGE_WRITE_TRACKERS) >= _PAGE_WRITE_TRACKERS_MAX:
        _PAGE_WRITE_TRACKERS.clear()
    _PAGE_WRITE_TRACKERS[tid] = _PageWriteTracker(
        data_ptr, shape, stride, dtype, cur_ver, gen
    )
    return (data_ptr, gen)


def _host_starts_equal(
    req_to_token: torch.Tensor,
    slots: tuple,
    gathered: int,
    entry: _SlotTableEntry,
) -> Optional[bool]:
    """``torch.equal(entry.starts, req_to_token[slots, :gathered*256:256])``,
    read through NumPy views of the same host memory (no torch op dispatch,
    which releases the GIL per op), or None when that cannot be shown to read
    the same values: the caller then runs the torch check.

    Each row's view ``table[slot, :stop:256]`` holds exactly the elements the
    advanced-indexing gather copies for that row. With the cached starts' own
    integer dtype, two rows' bytes are equal exactly when their lengths and
    values are, so equal bytes on every row is the torch.equal of the stacked
    [B, gathered] copy."""
    cached = entry.starts_rows
    # An empty batch compares no rows (torch.equal still checks the column
    # count), and only a host table is read here: both go to the torch check.
    if (
        cached is None
        or not slots
        or len(cached[1]) != len(slots)
        or req_to_token.device.type != "cpu"
    ):
        return None
    dtype, rows_bytes = cached
    try:
        # A view of the tensor's current storage; refused (RuntimeError /
        # TypeError) for a tensor NumPy cannot alias (grad, subclass, ...).
        table = req_to_token.numpy()
    except (RuntimeError, TypeError):
        return None
    if table.ndim != 2 or table.dtype != dtype or dtype.kind not in "iu":
        return None
    rows = table.shape[0]
    stop = gathered * FULL_PAGE_TOKENS
    for slot, row_bytes in zip(slots, rows_bytes):
        # Python ints from tolist(); the torch gather wraps negatives and raises
        # out of range: leave both to the torch check.
        if not 0 <= slot < rows:
            return None
        if table[slot, :stop:FULL_PAGE_TOKENS].tobytes() != row_bytes:
            return False
    return True


def _slot_table_tensors(tables: SlotTables) -> tuple:
    out = [tables.req_pool_indices, tables.full_pages, tables.full_pages_device]
    if tables.swa_pages is not None:
        out.append(tables.swa_pages)
    out.extend(tables.index_pages.values())
    return tuple(out)


def _slot_table_versions(tables: SlotTables) -> tuple:
    return tuple(t._version for t in _slot_table_tensors(tables))


# The slot-table cache: entries per backend (LRU), and counters for the
# engagement line. stale: same key, page starts changed (a page was added);
# written: a cached tensor was written in place (never expected; rebuilt).
_SLOT_TABLE_CACHE_CAPACITY = 8
_SLOT_TABLE_CACHE_STATS: Dict[str, int] = {
    "hit": 0,
    "miss": 0,
    "stale": 0,
    "written": 0,
    "bypass": 0,
    "unique_skipped": 0,
    # Lookups the NumPy view check decided, and lookups it
    # handed to the torch gather check.
    "host_checked": 0,
    "host_fallback": 0,
    # Lookups decided in O(1) by page_write_gen (Cut #2).
    "gen_hit": 0,
}


def _log_slot_table_cache() -> None:
    s = _SLOT_TABLE_CACHE_STATS
    total = s["hit"] + s["miss"]
    if total == 1 or total % 1000 == 0:
        logger.info(
            "[dsv41] site=slot_table_cache used=%s hits=%d misses=%d stale=%d "
            "written=%d bypass=%d unique_skipped=%d",
            s["hit"] > 0,
            s["hit"],
            s["miss"],
            s["stale"],
            s["written"],
            s["bypass"],
            s["unique_skipped"],
        )
        if s["host_checked"] or s["host_fallback"]:
            logger.info(
                "[dsv41] site=slot_table_host_check used=%s checked=%d fallback=%d",
                s["host_checked"] > 0,
                s["host_checked"],
                s["host_fallback"],
            )


def _cached_slot_tables(
    cache: "collections.OrderedDict[tuple, _SlotTableEntry]",
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    max_context_len: int,
    low_ratios: Sequence[int],
    device: torch.device,
    kv_len_bound: Optional[int] = None,
) -> SlotTables:
    """build_slot_tables, reused from ``cache`` while every value it reads repeats.

    The tables are a function of the slots, the page starts gathered for them
    (req_to_token[slot, 256 p] for p below the gathered columns), the gathered and
    table widths, and which branches apply (request window, draft ring, ratios,
    device): the request window and the ring floors are read for their presence
    only, never their values. A forward with a full_to_swa mapping bypasses. The key holds all but the starts, which
    are gathered again (host) and compared by value; the cached SlotTables, with
    the same upload, is returned on a match. Nothing writes these tensors (the
    forwards only read them); a moved _version still rebuilds."""
    build = dict(
        req_to_token=req_to_token,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        request_window=request_window,
        swa_ring_valid_from=swa_ring_valid_from,
        max_context_len=max_context_len,
        low_ratios=low_ratios,
        device=device,
        kv_len_bound=kv_len_bound,
    )
    if (
        req_to_token.device.type != "cpu"
        or req_pool_indices.device.type != "cpu"
        or full_to_swa_index_mapping is not None
    ):
        # A device page table would make the value check a device read. A
        # full_to_swa mapping is never cached: today the slot tables only branch on
        # its presence (the row metadata reads it), but the cache value-checks the
        # page starts alone, so a table built from mapped values could go stale.
        # (DSV4.1's pool keeps it None: SWA rings.)
        _SLOT_TABLE_CACHE_STATS["bypass"] += 1
        return build_slot_tables(req_pool_indices=req_pool_indices, **build)
    columns, gathered, _ = _slot_table_columns(max_context_len, kv_len_bound)
    slots = tuple(req_pool_indices.tolist())
    key = (
        slots,
        columns,
        gathered,
        tuple(low_ratios),
        request_window is not None,
        full_to_swa_index_mapping is None,
        swa_ring_valid_from is not None,
        str(device),
    )
    starts = None
    entry = cache.get(key)
    use_page_gen = _slot_carry_cut_enabled()
    cur_page_gen = _current_page_write_gen(req_to_token) if use_page_gen else None
    if (
        use_page_gen
        and entry is not None
        and cur_page_gen is not None
        and entry.page_gen == cur_page_gen
        and _slot_table_versions(entry.tables) == entry.versions
    ):
        cache.move_to_end(key)
        _SLOT_TABLE_CACHE_STATS["hit"] += 1
        _SLOT_TABLE_CACHE_STATS["gen_hit"] += 1
        _log_slot_table_cache()
        return entry.tables
    # SLOT_TABLE_REVALIDATE_MEMO: the page starts this step's earlier prepare
    # read for the same slots and width (nothing wrote req_to_token since).
    memo = slot_metadata.validation_scope()
    memo_key = None if memo is None else _memo_key(req_to_token, slots, gathered)
    if memo_key is None:
        # No scope, or a table the memo cannot key (each lookup checks alone).
        memo = None
    # (starts, starts_rows) the scope read for memo_key, or None.
    seen = None if memo is None else memo.get(memo_key)
    # SLOT_TABLE_DRAFT_LEAN: one NumPy read of the slots' page starts (the
    # step's first prepare, i.e. the draft's, or any prepare outside a scope)
    # decides a hit and is a miss's cached starts. None: the plain reads.
    lean = _ext.slot_draft_lean_on()
    read = (
        _lean_read_starts(req_to_token, req_pool_indices, slots, gathered)
        if lean and seen is None
        else None
    )
    old = entry
    if entry is not None:
        cached = None if read is None else _starts_array(entry.starts)
        read_np = None if read is None else read.numpy()
        memo_hit = (
            seen is not None
            and entry.starts_rows is not None
            # Same snapshot dtype (bytes compare values only then); an entry
            # from an older table dtype takes the normal check.
            and entry.starts_rows[0] == seen[1][0]
        )
        if memo_hit:
            # Equal bytes per row with the same dtype: _host_starts_equal's
            # decision, against the values the scope already read.
            same = entry.starts_rows == seen[1]
            _ext.STATS["memo_skips"] += 1
        elif cached is not None and cached.dtype == read_np.dtype:
            # torch.equal(entry.starts, the gather): one dtype, so equal shapes
            # and values (array_equal is False on a shape mismatch).
            same = bool(np.array_equal(cached, read_np))
            _ext.STATS["lean_checks"] += 1
        else:
            # Compare the cached page starts with NumPy views of the host
            # req_to_token rows (no copy, no torch dispatch); anything NumPy
            # cannot alias takes the torch gather + torch.equal (same decisions).
            same = _host_starts_equal(req_to_token, slots, gathered, entry)
        if same is None:
            _SLOT_TABLE_CACHE_STATS["host_fallback"] += 1
            starts = _gather_starts(req_to_token, req_pool_indices, gathered)
            same = torch.equal(entry.starts, starts)
        else:
            _SLOT_TABLE_CACHE_STATS["host_checked"] += 1
        if not same:
            _SLOT_TABLE_CACHE_STATS["stale"] += 1
        elif _slot_table_versions(entry.tables) != entry.versions:
            _SLOT_TABLE_CACHE_STATS["written"] += 1
            logger.error(
                "[dsv41] site=slot_table_cache: a cached slot table was written in "
                "place; rebuilt"
            )
        else:
            if use_page_gen and cur_page_gen is not None and entry.page_gen != cur_page_gen:
                cache[key] = entry._replace(page_gen=cur_page_gen)
            cache.move_to_end(key)
            _SLOT_TABLE_CACHE_STATS["hit"] += 1
            if memo is not None:
                # Only a snapshot of the current table dtype: memo_key holds it,
                # and an entry from an older dtype can still hit (torch.equal
                # compares values across dtypes).
                if entry.starts.dtype == req_to_token.dtype:
                    _memo_put(memo, memo_key, entry.starts, entry.starts_rows)
                elif starts is not None:
                    # host_fallback's gather of the current table.
                    _memo_put(memo, memo_key, starts, _starts_rows(starts))
            _log_slot_table_cache()
            return entry.tables
        del cache[key]
    _SLOT_TABLE_CACHE_STATS["miss"] += 1
    if starts is None:
        if seen is not None:
            # The same gather this scope already made (entries never write it).
            starts = seen[0]
        elif read is not None:
            # A fresh array no one else holds (as the gather's copy).
            starts = read
        else:
            starts = _gather_starts(req_to_token, req_pool_indices, gathered)
    # The caller's slot vector may be reused in place: the cached tables keep a copy.
    slots_copy = req_pool_indices.clone()
    tables = None
    ring = None
    if _ext.slot_mirror_on():
        reuse = None
        if lean and swa_ring_valid_from is not None:
            reuse = _reusable_ring(old, cache, slots, columns, str(device))
        made: list = []
        tables = _mirror_slot_tables(
            req_pool_indices=slots_copy,
            starts=starts,
            ring_reuse=reuse,
            ring_made=made,
            **build,
        )
        if tables is not None and lean and swa_ring_valid_from is not None:
            ring = _ring_provenance(tables, reuse, made, slots, columns, str(device))
    if tables is None:
        tables = build_slot_tables(req_pool_indices=slots_copy, **build)
    entry = _SlotTableEntry(
        starts,
        tables,
        _slot_table_versions(tables),
        _starts_rows(starts),
        ring,
        cur_page_gen if use_page_gen else None,
    )
    cache[key] = entry
    if memo is not None:
        _memo_put(memo, memo_key, entry.starts, entry.starts_rows)
    if len(cache) > _SLOT_TABLE_CACHE_CAPACITY:
        cache.popitem(last=False)
    _log_slot_table_cache()
    return tables


def _memo_key(req_to_token: torch.Tensor, slots: tuple, gathered: int):
    """SLOT_TABLE_REVALIDATE_MEMO's key for a lookup, or None (no memo) for a
    table NumPy cannot alias: device, meta or FakeTensor (data_ptr() raises or
    is 0 there), grad, subclass. Checked before data_ptr() is read."""
    if _ext.table_view(req_to_token) is None:
        return None
    return (
        str(req_to_token.device),
        req_to_token.data_ptr(),
        tuple(req_to_token.shape),
        req_to_token.stride(),
        req_to_token.dtype,
        slots,
        gathered,
    )


def _memo_put(memo: dict, memo_key: tuple, starts: torch.Tensor, rows) -> None:
    """Record the scope's read of memo_key's starts: a host snapshot of the
    table's own dtype (memo_key[4]) only."""
    if rows is not None and starts.dtype == memo_key[4]:
        memo[memo_key] = (starts, rows)


def _mirror_slot_tables(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    max_context_len: int,
    low_ratios: Sequence[int],
    device: torch.device,
    kv_len_bound: Optional[int] = None,
    starts: Optional[torch.Tensor] = None,
    ring_reuse: Optional[tuple] = None,
    ring_made: Optional[list] = None,
    kind: str = "spec",
    index_out: Optional[dict] = None,
) -> Optional[SlotTables]:
    """build_slot_tables (row_cache off) from the slot-table mirrors
    (SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR), or None for the plain build: the same
    host tables (values, dtypes, shapes, strides, fresh storage), the same upload
    dict (keys, order, int32 fields as _upload_metadata casts them), so the same
    packed / individual uploads and the same SlotTables fields.

    ``ring_reuse`` (SLOT_TABLE_DRAFT_LEAN): a cached entry's ring provenance for
    these slots and width (_reusable_ring): its upload is the draft ring table,
    neither built nor uploaded again. ``ring_made``: receives the int32 host
    ring table built here, if any. ``kind``: the mirror set (see
    slot_mirror_tables); "extend" never uses a validation scope.
    ``index_out``: receives the host index tables handed to the upload."""
    ring = swa_ring_valid_from is not None
    uses_window = request_window is not None
    if full_to_swa_index_mapping is not None or not (ring or uses_window):
        # A paged SWA table is derived from full_pages: the plain build.
        return None
    columns, gathered, bound_tokens = _slot_table_columns(max_context_len, kv_len_bound)
    swa_columns = columns * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS)
    out = _ext.slot_mirror_tables(
        req_to_token,
        req_pool_indices.tolist(),
        gathered=gathered,
        columns=columns,
        ratios=tuple(low_ratios),
        page_records=PAGE_RECORDS,
        ring_columns=swa_columns if ring and ring_reuse is None else None,
        scope=slot_metadata.validation_scope() if kind == "spec" else None,
        starts=_starts_array(starts),
        share=kind == "spec" and _ext.slot_draft_lean_on(),
        kind=kind,
    )
    if out is None:
        return None
    full64, full32, index, ring_host = out
    if ring_reuse is None and ring_made is not None and ring_host is not None:
        ring_made.append(ring_host)
    if index_out is not None:
        index_out.update(index)
    tables = _slot_tables(
        req_pool_indices=req_pool_indices,
        full_pages=full64,
        full_pages_device=None,
        uses_window=uses_window,
        full_to_swa_index_mapping=None,
        ring=ring,
        low_ratios=low_ratios,
        device=device,
        index_host=index,
        full_upload=full32,
        ring_host=ring_host,
        ring_device=None if ring_reuse is None else ring_reuse[4],
    )
    if bound_tokens is None:
        return tables
    return msgspec.structs.replace(tables, bound_tokens=bound_tokens)


def _starts_array(starts: Optional[torch.Tensor]):
    """A NumPy view of host starts from _gather_starts, else None."""
    if starts is None or starts.device.type != "cpu":
        return None
    try:
        return starts.numpy()
    except (RuntimeError, TypeError):
        return None


def _extend_mirror_tables(*, row_cache: bool, **build) -> Optional[SlotTables]:
    """build_slot_tables(row_cache=row_cache, **build) of an extend / mixed
    forward (all page columns) from the extend mirrors
    (SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR), or None for that build: the same host
    tables and uploads as the plain build, and ``index_host`` set as the slot-row
    cache sets it (its index tables) when ``row_cache``."""
    if not _ext.extend_slot_mirror_on():
        return None
    if (
        build["req_to_token"].device.type != "cpu"
        or build["req_pool_indices"].device.type != "cpu"
    ):
        _ext.STATS["extend_mirror_fallback"] += 1
        return None
    index: Dict[int, torch.Tensor] = {}
    tables = _mirror_slot_tables(kind="extend", index_out=index, **build)
    if tables is None:
        _ext.STATS["extend_mirror_fallback"] += 1
        return None
    _ext.STATS["extend_mirror_builds"] += 1
    _ext._engaged("extend_slot_mirror", total=_ext.STATS["extend_mirror_builds"])
    if row_cache:
        # build_slot_tables keeps the slot-row cache's host index tables (the
        # very tensors it uploads) for the decoder tail.
        tables = msgspec.structs.replace(tables, index_host=index)
    return tables


def _lean_read_starts(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    slots: tuple,
    gathered: int,
) -> Optional[torch.Tensor]:
    """_gather_starts as one NumPy fancy-index read of the host table (no torch
    dispatch, no per-row bytes): a fresh [B, gathered] tensor of the table's
    dtype, the same values and form; None (the plain reads) for anything NumPy
    cannot alias, or a slot the torch gather would wrap / reject."""
    table = _ext.table_view(req_to_token)
    if not slots or table is None or not all(0 <= s < table.shape[0] for s in slots):
        _ext.STATS["lean_fallback"] += 1
        return None
    _ext.STATS["lean_reads"] += 1
    idx = np.fromiter(slots, dtype=np.intp, count=len(slots))
    read = _ext._t(table[idx, : gathered * FULL_PAGE_TOKENS : FULL_PAGE_TOKENS])
    _ext._engaged("slot_table_draft_lean", total=_ext.STATS["lean_reads"])
    return read


def _ring_uploads_alone(numel: int) -> bool:
    """Whether _upload_metadata uploads a field of ``numel`` elements on its own
    (not as a view of the pack)."""
    from sglang_tpu.envs import envs as tpu_envs

    return (
        not tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get() or numel > _PACK_MAX_NUMEL
    )


def _reusable_ring(old, cache, slots: tuple, columns: int, device: str):
    """A cached entry's draft ring provenance (_SlotTableEntry.ring) for the
    same slots, table width and device whose upload is still a standalone,
    unwritten tensor that would be uploaded on its own today, or None.

    The ring table is RESERVED_PAGES + slot * RING_PAGES + column % RING_PAGES:
    a function of the slots and the width only, so that upload holds exactly
    what a rebuild would upload (a cache hit hands out the same upload too).
    ``old``: the entry this miss replaces (stale), already out of ``cache``."""
    for e in (old, *cache.values()):
        ring = None if e is None else e.ring
        if ring is None:
            continue
        r_slots, r_columns, r_device, _, dev, version = ring
        if (
            r_slots == slots
            and r_columns == columns
            and r_device == device
            and dev._version == version
            and dev._base is None
            and _ring_uploads_alone(dev.numel())
        ):
            return ring
    return None


def _ring_provenance(tables, reuse, made, slots, columns, device):
    """The new entry's ring provenance (see _SlotTableEntry.ring), or None."""
    dev = tables.swa_pages
    if dev is None:
        return None
    if reuse is not None and dev is reuse[4]:
        _ext.STATS["lean_ring_reused"] += 1
        return reuse
    _ext.STATS["lean_ring_built"] += 1
    if not made or dev._base is not None or not _ring_uploads_alone(dev.numel()):
        return None
    return (slots, columns, device, made[0], dev, dev._version)


def _gather_starts(
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, gathered: int
) -> torch.Tensor:
    # The slice _full_page_table reads; advanced indexing returns a fresh copy.
    return req_to_token[
        req_pool_indices, : gathered * FULL_PAGE_TOKENS : FULL_PAGE_TOKENS
    ]


def _starts_rows(starts: torch.Tensor) -> Optional[tuple]:
    """(NumPy dtype, bytes of each row) of the [B, gathered] cached starts, for
    _host_starts_equal; None when NumPy cannot alias them."""
    if starts.device.type != "cpu":
        return None
    try:
        array = starts.numpy()
    except (RuntimeError, TypeError):
        return None
    if array.ndim != 2 or array.dtype.kind not in "iu":
        return None
    return array.dtype, tuple(row.tobytes() for row in array)


def _device_rows_req_pool(
    forward_batch: ForwardBatch, bs: int
) -> Optional[torch.Tensor]:
    """[B] host slots of a spec forward that may build its rows on the device, else None.

    Only with SGLANG_TPU_SPEC_DEVICE_ROWS, for a TARGET_VERIFY forward (spec draft
    or verify) whose rows were not mirrored to the host, that folds nothing.
    """
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get():
        return None
    if not forward_batch.forward_mode.is_target_verify():
        return None
    if host_input_mirror.host_copy(forward_batch, "positions") is not None:
        return None
    if forward_batch.encoder_swa_row_floor is not None:
        return None
    slots = forward_batch.req_pool_indices_cpu
    if not isinstance(slots, torch.Tensor) or slots.device.type != "cpu":
        return None
    if slots.shape[0] != bs:
        return None
    return slots.to(torch.int64)


def _device_row_metadata(
    forward_batch: ForwardBatch,
    *,
    req_pool_indices: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    device: torch.device,
    plan_sink: Optional[dict] = None,
) -> Optional[DSV41TPUForwardMetadata]:
    """Metadata of a spec forward whose position-dependent rows are built on the
    device from its device positions and cache slots (no read back); the layout
    fields come from the host. None where the SWA table needs host rows.

    ``plan_sink`` (the device-row plan memo): filled with the compiled build's
    plan when it serves this forward."""
    if _carried_step_start(forward_batch) is not None:
        # STEP_START_IN_DRAFT: the carried draft must take the compiled rows path
        # (its program expands them); any other build is a wiring error, never a
        # per-rank fallback around the draft's collectives.
        def _fallback(why):
            raise RuntimeError(
                f"STEP_START_IN_DRAFT: carried draft forward cannot {why}"
            )

    else:

        def _fallback(why):
            return None

    if tables.swa_pages is None and request_window is None:
        return _fallback("use a device full_to_swa SWA table")
    # The step-varying gates first (cached layout or not): a forward that falls back
    # to the host build builds and uploads nothing here.
    columns = tables.full_pages.shape[1] * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS)
    # Host query counts, computed once: the window gate and the layout build share
    # them (they were computed twice on window forwards).
    counts = None
    if tables.swa_pages is None and _attends_ring(forward_batch):
        bound = forward_batch.seq_lens_cpu
        if bound is None or int(bound.max()) > columns * SWA_PAGE_TOKENS:
            return _fallback("pass the SWA table (host build)")
    elif tables.swa_pages is None:
        counts = _request_token_counts(forward_batch, req_pool_indices)
        if not _window_fits(
            counts,
            kv_lens_bound=forward_batch.seq_lens_cpu,
            capacity_pages=request_window.workspace_pages,
            table_tokens=columns * SWA_PAGE_TOKENS,
        ):
            return _fallback("fit the request window")
    host_input_mirror.release(forward_batch)
    layout = _cached_row_layout(
        forward_batch,
        req_pool_indices=req_pool_indices,
        tables=tables,
        request_window=request_window,
        swa_ring_valid_from=swa_ring_valid_from,
        device=device,
        counts=counts,
    )
    window, ring_columns = layout.window, layout.ring_columns
    dev = layout.dev
    if plan_sink is not None:
        plan_sink.update(
            layout=layout,
            layout_cached=dev is not None,
            ring_gate_tokens=(
                columns * SWA_PAGE_TOKENS
                if tables.swa_pages is None and _attends_ring(forward_batch)
                else None
            ),
        )
    if dev is None:
        dev = _upload_metadata(layout.host, device=device)

    if (
        # The startup precompile warms draft-block and target-verify forwards only.
        forward_batch.forward_mode.is_target_verify()
        and _compiled_rows_device(forward_batch)
    ):
        if window:
            _log_compiled_rows_window()
        else:
            metadata = _compiled_row_metadata(
                forward_batch,
                dev=dev,
                tables=tables,
                ring_columns=ring_columns,
                plan_sink=plan_sink,
            )
            if metadata is not None:
                return metadata
    if _carried_step_start(forward_batch) is not None:
        _fallback("take the compiled rows path (window / device rows off)")
    # One program, not ~60: past PJRT's 32 in-flight executions each small op
    # would block dispatch until the running forward ends (fused_eager.py).
    with fused_eager_ops(forward_batch.positions.device.type == "tpu") as fused:
        # The uploaded fields (_upload_metadata) stay graph inputs of their own, as
        # the host build (idle ranks) gives them, and the copies join this program.
        dev = {k: v.clone() for k, v in dev.items()}
        fields = _device_row_fields(
            forward_batch,
            dev=dev,
            tables=tables,
            window=window,
            columns=columns if window else 0,
            base_page=request_window.workspace_first_page if window else 0,
            plan_requests=(
                getattr(request_window, "plan_requests", None) if window else None
            ),
            ring_columns=ring_columns,
        )
    if fused:
        submit([*_metadata_leaves(fields), dev["query_start_loc"], dev["swa_minimum"]])
    return DSV41TPUForwardMetadata(
        query_start_loc=dev["query_start_loc"],
        full_pages=tables.full_pages_device,
        swa_minimum=dev["swa_minimum"],
        **fields,
    )


class _RowLayout(NamedTuple):
    """The host-only part of a spec forward's device-row metadata: a function of the
    batch layout (slots, widths, branch), not of the step's positions."""

    counts: torch.Tensor
    host: Dict[str, torch.Tensor]
    window: bool  # request-window build (after the ring choice)
    ring: bool  # the ring branch, whose seq_lens bound is checked per forward
    columns: int
    ring_columns: int
    # Uploaded host fields (the row-layout cache's packed upload).
    dev: Optional[Dict[str, torch.Tensor]]


def _build_row_layout(
    forward_batch: ForwardBatch,
    *,
    req_pool_indices: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    counts: Optional[torch.Tensor] = None,
) -> _RowLayout:
    from sglang_tpu.models.deepseek_v41 import device_rows

    bs = int(forward_batch.batch_size)
    num_tokens = forward_batch.positions.shape[0]
    if counts is None:
        counts = _request_token_counts(forward_batch, req_pool_indices)
    query_start_loc = F.pad(torch.cumsum(counts, 0), (1, 0))
    host_rows = torch.full((num_tokens,), -1, dtype=torch.int64)
    host_rows[: int(query_start_loc[-1])] = torch.repeat_interleave(
        torch.arange(bs), counts
    )
    swa_minimum = torch.zeros(bs, dtype=torch.int64)
    if swa_ring_valid_from is not None:
        # Ring rows before valid_from belong to the slot's previous owner.
        swa_minimum = torch.maximum(swa_minimum, swa_ring_valid_from[req_pool_indices])
    host = {
        "query_start_loc": query_start_loc,
        "swa_minimum": swa_minimum,
        "host_rows": host_rows,
        "req_pool_indices": req_pool_indices,
    }
    window = tables.swa_pages is None
    columns = tables.full_pages.shape[1] * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS)
    ring_columns = 0
    ring = window and _attends_ring(forward_batch)
    if ring:
        if _device_ring_table():
            ring_columns = columns
        else:
            host["swa_pages"] = decode_window_pages(req_pool_indices, columns)
        window = False
    if window:
        host["counts"] = counts
        host["live"] = device_rows.window_live(req_pool_indices, counts)
        host["first_row"] = query_start_loc[:-1].clamp(max=max(num_tokens - 1, 0))
    return _RowLayout(counts, host, window, ring, columns, ring_columns, None)


def _row_layout_key(
    forward_batch: ForwardBatch,
    *,
    req_pool_indices: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    device: torch.device,
) -> tuple:
    """Every value _build_row_layout (and _request_token_counts) reads, plus the
    upload's device and packing: two forwards with equal keys get equal layouts."""
    from sglang_tpu.envs import envs as tpu_envs

    mode = forward_batch.forward_mode
    bs = int(forward_batch.batch_size)
    if mode.is_target_verify():
        width = int(forward_batch.spec_info.draft_token_num)
    elif mode.is_extend():
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens
        width = tuple(_as_cpu_int64(lens, bs).tolist())
    else:
        width = None
    return (
        str(device),
        bs,
        int(forward_batch.positions.shape[0]),
        mode.name,
        int(getattr(forward_batch, _REAL_B_KEY, bs)),
        width,
        tuple(req_pool_indices.tolist()),
        None
        if swa_ring_valid_from is None
        else tuple(swa_ring_valid_from[req_pool_indices].tolist()),
        tables.swa_pages is None,
        int(tables.full_pages.shape[1]),
        _attends_ring(forward_batch),
        _device_ring_table(),
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get(),
    )


# Row-layout cache: key -> _RowLayout with its packed upload; bounded.
_ROW_LAYOUTS: "collections.OrderedDict[tuple, _RowLayout]" = collections.OrderedDict()
_ROW_LAYOUT_CAPACITY = 16
# [hits, misses] for the engagement line; hits since the last check (_CHECK_EVERY).
_ROW_LAYOUT_STATS = [0, 0]


def _cached_row_layout(
    forward_batch: ForwardBatch,
    *,
    req_pool_indices: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    swa_ring_valid_from: Optional[torch.Tensor],
    device: torch.device,
    counts: Optional[torch.Tensor] = None,
) -> _RowLayout:
    """The forward's _RowLayout with its host fields uploaded (_upload_metadata:
    small fields packed per dtype under SGLANG_TPU_DSV41_PACKED_METADATA, large
    ones uploaded on their own), reused while the layout inputs repeat (steady
    decode). The uploaded views are cloned per forward (_device_row_metadata), so each
    forward still gets graph inputs of its own; the cached ones are only read."""
    args = dict(
        req_pool_indices=req_pool_indices,
        tables=tables,
        request_window=request_window,
        swa_ring_valid_from=swa_ring_valid_from,
    )
    key = _row_layout_key(forward_batch, device=device, **args)
    layout = _ROW_LAYOUTS.get(key)
    if layout is not None:
        _ROW_LAYOUTS.move_to_end(key)
        _ROW_LAYOUT_STATS[0] += 1
        _log_row_layout_cache()
        return layout
    _ROW_LAYOUT_STATS[1] += 1
    built = _build_row_layout(forward_batch, counts=counts, **args)
    # The caller's slots may be reused in place: keep a copy of its own.
    host = dict(built.host, req_pool_indices=built.host["req_pool_indices"].clone())
    layout = built._replace(
        host=host,
        dev=_upload_metadata(host, device=device, pack=True),
    )
    _ROW_LAYOUTS[key] = layout
    if len(_ROW_LAYOUTS) > _ROW_LAYOUT_CAPACITY:
        _ROW_LAYOUTS.popitem(last=False)
    _log_row_layout_cache()
    return layout


def _log_row_layout_cache() -> None:
    hits, misses = _ROW_LAYOUT_STATS
    if hits + misses == 1 or (hits + misses) % 1000 == 0:
        logger.info(
            "[dsv41] site=row_layout_cache hits=%d misses=%d used=%s",
            hits,
            misses,
            hits > 0,
        )


def _device_row_fields(
    forward_batch: ForwardBatch,
    *,
    dev: Dict[str, torch.Tensor],
    tables: SlotTables,
    window: bool,
    columns: int,
    base_page: int,
    plan_requests: Optional[int] = None,
    ring_columns: int = 0,
) -> Dict[str, object]:
    """The position-dependent metadata fields, as device ops only (no upload,
    no read), each a tensor of its own like the host build's. ``ring_columns``:
    build the verify ring SWA table of that width on the device."""
    from sglang_tpu.models.deepseek_v41 import device_rows

    # Copies: the host build's fields are graph inputs of their own, not the
    # batch's positions / cache slots.
    positions = forward_batch.positions.to(torch.int32, copy=True)
    out_cache_loc = forward_batch.out_cache_loc.to(torch.int32, copy=True)
    token_rows, valid, token_req_pool = device_rows.token_rows(
        host_rows=dev["host_rows"],
        out_cache_loc=out_cache_loc,
        req_pool_indices=dev["req_pool_indices"],
    )
    swa_pages, window_plan = dev.get("swa_pages", tables.swa_pages), None
    if ring_columns:
        swa_pages = device_rows.ring_window_pages(dev["req_pool_indices"], ring_columns)
    if window:
        swa_pages, window_plan = device_rows.window_pages(
            first=positions.index_select(0, dev["first_row"]),
            counts=dev["counts"],
            live=dev["live"],
            slots=dev["req_pool_indices"],
            minimum=dev["swa_minimum"],
            columns=columns,
            base_page=base_page,
            requests=plan_requests,
        )
        swa_pages = swa_pages.to(torch.int32)
    low_ratio = {}
    for ratio, index_pages in tables.index_pages.items():
        out_loc, lengths = device_rows.low_ratio_rows(
            ratio=ratio,
            positions=positions,
            out_cache_loc=out_cache_loc,
            valid=valid,
            compress_valid=valid,
        )
        low_ratio[ratio] = LowRatioMetadata(
            out_loc=out_loc, lengths=lengths, index_pages=index_pages
        )
    return dict(
        positions=positions,
        token_rows=token_rows,
        token_req_pool=token_req_pool,
        valid=valid,
        # No fold in a spec forward: every valid row compresses. A copy, as the
        # host build's two masks are two graph inputs.
        compress_valid=valid.clone(),
        out_cache_loc=out_cache_loc,
        swa_pages=swa_pages,
        low_ratio=low_ratio,
        swa_window_plan=window_plan,
    )


def _compiled_rows_device(forward_batch: ForwardBatch) -> bool:
    """The compiled field op serves TPU forwards under torch compile with the
    direct tracer: the warmed-key set models direct_compile's specialization, not
    Dynamo's extra guards (CPU tests patch this)."""
    if forward_batch.positions.device.type != "tpu":
        return False
    from sglang.srt.runtime_context import get_exec

    graph = get_exec().graph
    return bool(graph.enable_torch_compile) and graph.tpu_compile_tracer == "direct"


# Layout fields the compiled op reads, in this order (window fields excluded).
_COMPILED_ROW_LAYOUT_FIELDS = (
    "query_start_loc",
    "swa_minimum",
    "host_rows",
    "req_pool_indices",
    "swa_pages",
)


def _lift_layout(
    dev: Dict[str, torch.Tensor], *, ring_columns: int, ratios: tuple
) -> Tuple[tuple, str]:
    """(buffers, layout) of the compiled row op's inputs.

    A layout field that is a contiguous view of a 1-D upload (the packed upload)
    goes in as that upload plus a static (buffer, offset, shape): the compiled-op
    wrapper would otherwise copy every offset view outside the op (an eager
    program each), and the pack offsets are a function of the bucket shapes only.
    Any other field goes in as itself. ``layout`` is one string with every static
    value (ring width, ratios, the field specs): a single specialization-key leaf,
    as a nested tuple costs the wrapper a pytree walk per call."""
    buffers: list = []
    index: Dict[int, int] = {}
    parts = [f"ring={int(ring_columns)}", "ratios=" + ",".join(map(str, ratios))]
    for name in _COMPILED_ROW_LAYOUT_FIELDS:
        t = dev.get(name)
        if t is None:
            continue
        base = t._base
        if (
            base is None
            or base.dim() != 1
            or base.storage_offset() != 0
            or not base.is_contiguous()
            or not t.is_contiguous()
            or base.dtype != t.dtype
        ):
            base, offset = t, 0
        else:
            offset = t.storage_offset()
        bi = index.get(id(base))
        if bi is None:
            bi = index[id(base)] = len(buffers)
            buffers.append(base)
        shape = "x".join(map(str, t.shape))
        parts.append(f"{name}@{bi}+{offset}:{shape}")
    return tuple(buffers), ";".join(parts)


@functools.lru_cache(maxsize=256)
def _parse_layout(layout: str) -> Tuple[int, tuple, tuple]:
    """(ring_columns, ratios, ((name, buffer, offset, numel, shape), ...))."""
    ring, ratios, *fields = layout.split(";")
    specs = []
    for field_spec in fields:
        name, rest = field_spec.split("@")
        where, shape_text = rest.split(":")
        bi, offset = where.split("+")
        shape = tuple(int(n) for n in shape_text.split("x")) if shape_text else ()
        numel = 1
        for n in shape:
            numel *= n
        specs.append((name, int(bi), int(offset), numel, shape))
    ratio_text = ratios.split("=")[1]
    return (
        int(ring.split("=")[1]),
        tuple(int(r) for r in ratio_text.split(",")) if ratio_text else (),
        tuple(specs),
    )


def _row_fields_tensors(
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    buffers: tuple,
    layout: str,
):
    """_device_row_fields' ops (non-window) on plain tensors, as one compiled op.

    Every output is a fresh tensor, as the traced packed path's clones give: the
    layout fields come back as copies, the host-built ring SWA table (packed
    upload) too; the slot tables' own fields are not inputs (the caller passes
    them through as the traced path does)."""
    from sglang_tpu.models.deepseek_v41 import device_rows

    ring_columns, ratios, specs = _parse_layout(layout)
    dev = {
        name: buffers[bi].reshape(-1)[offset : offset + numel].view(shape)
        for name, bi, offset, numel, shape in specs
    }
    positions = positions.to(torch.int32, copy=True)
    out_cache_loc = out_cache_loc.to(torch.int32, copy=True)
    token_rows, valid, token_req_pool = device_rows.token_rows(
        host_rows=dev["host_rows"],
        out_cache_loc=out_cache_loc,
        req_pool_indices=dev["req_pool_indices"],
    )
    swa_pages = None
    if ring_columns:
        swa_pages = device_rows.ring_window_pages(dev["req_pool_indices"], ring_columns)
    elif "swa_pages" in dev:
        swa_pages = dev["swa_pages"].clone()
    low = tuple(
        device_rows.low_ratio_rows(
            ratio=ratio,
            positions=positions,
            out_cache_loc=out_cache_loc,
            valid=valid,
            compress_valid=valid,
        )
        for ratio in ratios
    )
    return (
        positions,
        token_rows,
        token_req_pool,
        valid,
        valid.clone(),
        out_cache_loc,
        swa_pages,
        low,
        dev["query_start_loc"].clone(),
        dev["swa_minimum"].clone(),
    )


_ROW_FIELDS_OP = None


def _row_fields_op():
    global _ROW_FIELDS_OP
    if _ROW_FIELDS_OP is None:
        from sglang.srt.compilation.compiled_op import compiled_op

        _ROW_FIELDS_OP = compiled_op()(_row_fields_tensors)
    return _ROW_FIELDS_OP


# --- SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS -----------------------------------------
#
# The spec worker's step-start op may also compute this step's draft and verify
# row fields (_row_fields_tensors on its own positions / cache slots and a
# predicted layout: the backend's last served buffers and layout string) and
# offer them here. A forward takes an offer only for the very same input tensors
# (positions, out_cache_loc and every buffer the same objects, buffers unwritten
# since, the same layout string): then the offer IS the op's output on the same
# inputs. Anything else launches the op as before (the fallback). Per backend:
# the last served (buffers, versions, layout) and the forms served or warmed,
# keyed by the positions' row count.

# The backend whose forward metadata is being built (set only with the flag).
_ROW_FIELDS_OWNER: list = [None]


def _step_start_row_fields() -> bool:
    """The flag with what it needs (STEP_START_ROWS computes the fields that
    replace the compiled row op's): without it no step makes offers, so the
    backend records nothing."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(
        tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS.get()
        and tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROWS.get()
    )


def _buffer_versions(tensors: tuple) -> Optional[tuple]:
    """Every tensor's _version, or None if any is an inference tensor (made
    under torch.inference_mode: it has no version counter, so nothing about it
    can be guarded and no offer involving it is made or taken).

    Precondition of the guard: these tensors are written only through ops that
    bump _version (no .data writes, no custom op writing an input it does not
    declare, no compiled-op donation). The layout buffers are pack_upload /
    _upload_metadata uploads that are only read afterwards (cloned or gathered,
    never written); positions / out_cache_loc are the step-start op's fresh
    outputs, read by the forward."""
    if any(t.is_inference() for t in tensors):
        return None
    return tuple(t._version for t in tensors)


def _row_fields(positions, out_cache_loc, buffers: tuple, layout: str):
    """The compiled row op's output for these inputs: the step-start offer made
    for these very tensors when it matches (STEP_START_ROW_FIELDS), else the op.
    Records the call as the owner's last served layout for its row count."""
    owner = _ROW_FIELDS_OWNER[0]
    if owner is None:
        return _row_fields_op()(positions, out_cache_loc, buffers, layout)
    out = _take_row_fields_offer(owner, positions, out_cache_loc, buffers, layout)
    if out is None:
        out = _row_fields_op()(positions, out_cache_loc, buffers, layout)
    if in_idle_step():
        # An idle rank's first build per bucket: not a busy step's layout.
        return out
    rows = int(positions.shape[0])
    state = owner.__dict__.setdefault("_row_fields_state", {"served": {}, "forms": {}})
    versions = _buffer_versions(buffers)
    if versions is None:
        state["served"].pop(rows, None)  # unguardable buffers: never predicted
    else:
        state["served"][rows] = (buffers, versions, layout)
    state["forms"].setdefault(rows, {})[
        (tuple((tuple(b.shape), b.dtype, b.device) for b in buffers), layout)
    ] = None
    return out


def _take_row_fields_offer(owner, positions, out_cache_loc, buffers, layout):
    """The owner's pending offer if made for exactly these inputs, else None; any
    pending offer is consumed (single use)."""
    offer = owner.__dict__.pop("_row_fields_offer", None)
    if offer is None:
        return None
    o_pos, o_loc, o_inputs, o_buffers, o_versions, o_layout, out = offer
    same = (
        o_pos is positions
        and o_loc is out_cache_loc
        and o_layout == layout
        and len(o_buffers) == len(buffers)
        and all(a is b for a, b in zip(o_buffers, buffers))
        and _buffer_versions((positions, out_cache_loc)) == o_inputs
        and _buffer_versions(buffers) == o_versions
    )
    _log_step_start_row_fields(same)
    return out if same else None


def predict_row_fields(backend, rows: int) -> Optional[Tuple[tuple, str]]:
    """(buffers, layout) the backend last served a forward of ``rows`` position
    rows with, if its buffers are unwritten since; else None."""
    state = backend.__dict__.get("_row_fields_state")
    served = None if state is None else state["served"].get(int(rows))
    if served is None:
        return None
    buffers, versions, layout = served
    if _buffer_versions(buffers) != versions:
        return None
    return buffers, layout


def row_fields_forms(backend, rows: int) -> list:
    """Every (buffer forms, layout) the backend served or warmed at ``rows``
    position rows; a buffer form is (shape, dtype, device)."""
    state = backend.__dict__.get("_row_fields_state")
    return [] if state is None else list(state["forms"].get(int(rows), {}))


def offer_row_fields(backend, positions, out_cache_loc, buffers, layout, out) -> bool:
    """Offer ``out`` (_row_fields_tensors on these inputs) to the backend's next
    row op call; it is taken only for these very inputs, all unwritten since.
    Returns False (no offer: the forward launches its row op) when an input is
    an inference tensor, whose writes cannot be detected."""
    inputs = _buffer_versions((positions, out_cache_loc))
    versions = _buffer_versions(tuple(buffers))
    if inputs is None or versions is None:
        backend.__dict__.pop("_row_fields_offer", None)
        _log_step_start_row_fields(False)
        return False
    backend.__dict__["_row_fields_offer"] = (
        positions,
        out_cache_loc,
        inputs,
        tuple(buffers),
        versions,
        layout,
        out,
    )
    return True


_STEP_START_ROW_FIELDS_LOGGED: set = set()


def _log_step_start_row_fields(taken: bool) -> None:
    if taken not in _STEP_START_ROW_FIELDS_LOGGED:
        _STEP_START_ROW_FIELDS_LOGGED.add(taken)
        logger.info(
            "[dsv41] site=step_start_row_fields offer_taken=%s%s",
            taken,
            "" if taken else " (the forward launched its row op)",
        )


# Engagement: one line per compiled specialization seen (rows, bs, ring, ratios,
# layout specs), and one for the request-window forwards that keep the traced path.
_COMPILED_ROWS_LOGGED: set = set()
# Specialization keys the op has taken (each one compiled when first seen); after
# freeze_compiled_rows (warmup complete) an unseen key takes the traced build
# instead of compiling at serving time. [frozen, unwarmed fallbacks].
_COMPILED_ROWS_WARM: set = set()
_COMPILED_ROWS_STATE = [False, 0]


def freeze_compiled_rows() -> None:
    """Startup compilation is complete: from now on the compiled row op only
    serves the specializations already compiled. Called by TpuBlockSpecWorker at
    the end of its startup warmups (before it serves), and again (a no-op) by
    TpuPlatform.on_warmup_complete for any other worker."""
    if _COMPILED_ROWS_STATE[0]:
        return
    _COMPILED_ROWS_STATE[0] = True
    logger.info(
        "[dsv41] site=device_rows_compiled frozen warmed=%d",
        len(_COMPILED_ROWS_WARM),
    )


def _tensor_sig(t: torch.Tensor) -> tuple:
    # str(device), as compiled_op's key: tpu:0 and tpu:1 are two specializations.
    return (tuple(t.shape), str(t.dtype), str(t.device))


def _compiled_rows_key(positions, out_cache_loc, buffers: tuple, layout: str) -> tuple:
    """The op's specialization: every tensor argument's shape, dtype and device
    (compiled_op's key; its canonical copies keep shape and dtype) and the layout."""
    return (
        _tensor_sig(positions),
        _tensor_sig(out_cache_loc),
        tuple(_tensor_sig(b) for b in buffers),
        layout,
    )


def _log_compiled_rows_window() -> None:
    if "window" not in _COMPILED_ROWS_LOGGED:
        _COMPILED_ROWS_LOGGED.add("window")
        logger.info(
            "[dsv41] site=device_rows_compiled used=False reason=request_window "
            "(window forwards keep the traced build)"
        )


def _compiled_row_metadata(
    forward_batch: ForwardBatch,
    *,
    dev: Dict[str, torch.Tensor],
    tables: SlotTables,
    ring_columns: int,
    plan_sink: Optional[dict] = None,
) -> Optional[DSV41TPUForwardMetadata]:
    """_device_row_metadata's non-window build as one compiled op (instead of ~60
    deferred eager ops), keyed by the shapes, the layout's pack specs and the
    static branch values (ring width, ratios). Every output field is a tensor of
    its own like the traced build's; the slot tables' fields pass through. None
    (the caller traces) for a specialization first seen after warmup."""
    ratios = tuple(tables.index_pages)
    buffers, layout = _lift_layout(dev, ring_columns=ring_columns, ratios=ratios)
    key = _compiled_rows_key(
        forward_batch.positions, forward_batch.out_cache_loc, buffers, layout
    )
    if _carried_step_start(forward_batch) is not None:
        # The draft program computes these rows in its trace (no row op here).
        if plan_sink is not None:
            plan_sink.update(
                compiled=True, buffers=buffers, layout_str=layout, rows_key=key
            )
        return _deferred_rows_metadata(forward_batch, tables, ratios, buffers, layout)
    if _rows_in_trace(forward_batch):
        if plan_sink is not None:
            plan_sink.update(
                compiled=True, buffers=buffers, layout_str=layout, rows_key=key
            )
        return _in_trace_rows_metadata(forward_batch, tables, ratios, buffers, layout)
    if _COMPILED_ROWS_STATE[0] and key not in _COMPILED_ROWS_WARM:
        # Not compiled at startup: the traced build instead of a new compiled
        # specialization (its fused program may still compile once, as with the
        # env off; the warning makes it visible).
        _COMPILED_ROWS_STATE[1] += 1
        if ("unwarmed", key) not in _COMPILED_ROWS_LOGGED:
            _COMPILED_ROWS_LOGGED.add(("unwarmed", key))
            logger.warning(
                "[dsv41] site=device_rows_compiled used=False reason=unwarmed "
                "fallbacks=%d key=%s",
                _COMPILED_ROWS_STATE[1],
                key,
            )
        return None
    out = (_row_fields if _ROW_FIELDS_OWNER[0] is not None else _row_fields_op())(
        forward_batch.positions,
        forward_batch.out_cache_loc,
        buffers,
        layout,
    )
    if key not in _COMPILED_ROWS_WARM:
        # Warm once the op has run (compiled) with it, not before.
        _COMPILED_ROWS_WARM.add(key)
        logger.info(
            "[dsv41] site=device_rows_compiled used=True positions=%s "
            "out_cache_loc=%s buffers=%s layout=%s",
            *key,
        )
    if plan_sink is not None:
        plan_sink.update(
            compiled=True, buffers=buffers, layout_str=layout, rows_key=key
        )
    return _compiled_rows_metadata(tables, ratios, out)


def _compiled_rows_metadata(
    tables: SlotTables, ratios: tuple, out: tuple
) -> DSV41TPUForwardMetadata:
    """A fresh metadata object of the compiled row op's outputs ``out`` over
    ``tables`` (layers fill per-forward scratch fields on it)."""
    (
        positions,
        token_rows,
        token_req_pool,
        valid,
        compress_valid,
        out_cache_loc,
        swa_pages,
        low,
        query_start_loc,
        swa_minimum,
    ) = out
    return DSV41TPUForwardMetadata(
        positions=positions,
        query_start_loc=query_start_loc,
        token_rows=token_rows,
        token_req_pool=token_req_pool,
        valid=valid,
        compress_valid=compress_valid,
        out_cache_loc=out_cache_loc,
        full_pages=tables.full_pages_device,
        swa_pages=tables.swa_pages if swa_pages is None else swa_pages,
        swa_minimum=swa_minimum,
        low_ratio={
            r: LowRatioMetadata(out_loc=o, lengths=n, index_pages=tables.index_pages[r])
            for r, (o, n) in zip(ratios, low)
        },
        swa_window_plan=None,
    )


def _carried_step_start(forward_batch):
    """SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the draft batch's partial step-start
    carry (relay args, relay key, shares, step args; block_spec_worker), or None."""
    return getattr(forward_batch, "tpu_step_start", None)


def _deferred_rows_metadata(
    forward_batch, tables: SlotTables, ratios: tuple, buffers: tuple, layout: str
) -> DSV41TPUForwardMetadata:
    """The draft forward's metadata with its row fields left for its trace: the
    carry (the step-start op's inputs + this forward's own layout buffers and
    string, the exact row op inputs) goes on ``step_start``; compile_policy's
    draft wrapper expands it before the model runs (draft_step_start.expand) and
    fills these fields as _compiled_rows_metadata maps the row op's outputs. The
    slot tables' fields pass through, as there."""
    from sglang_tpu.models.deepseek_v41 import draft_step_start

    # A plain carry tuple builds the StepStartCarry here; a StepCarry
    # (SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO) reuses its step-start splits.
    carry = draft_step_start.draft_carry(
        _carried_step_start(forward_batch), buffers, layout
    )
    metadata = _compiled_rows_metadata(
        tables, ratios, _DEFERRED_ROW_FIELDS(len(ratios))
    )
    metadata.step_start = carry
    return metadata


def _rows_in_trace(forward_batch) -> bool:
    """SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the verify batch builds its rows in its
    own program (block_spec_worker marks it)."""
    return bool(getattr(forward_batch, "tpu_rows_in_trace", False))


def _in_trace_rows_metadata(
    forward_batch, tables: SlotTables, ratios: tuple, buffers: tuple, layout: str
) -> DSV41TPUForwardMetadata:
    """The verify forward's metadata with its row op inputs on ``rows_in_trace``
    (expanded by bind_forward_metadata inside the verify program) and its row
    fields left None: no row op and no offer here."""
    from sglang_tpu.models.deepseek_v41 import draft_step_start

    metadata = _compiled_rows_metadata(
        tables, ratios, _DEFERRED_ROW_FIELDS(len(ratios))
    )
    metadata.rows_in_trace = draft_step_start.RowsInTrace(
        forward_batch.positions, forward_batch.out_cache_loc, buffers, layout
    )
    return metadata


def _DEFERRED_ROW_FIELDS(n_ratios: int) -> tuple:
    """_row_fields_tensors' output shape with every tensor deferred (None)."""
    return (None,) * 7 + (((None, None),) * n_ratios,) + (None, None)


def fill_row_fields(metadata: DSV41TPUForwardMetadata, out: tuple) -> None:
    """In the draft trace: set ``metadata``'s row fields from the row op's
    outputs ``out`` (_row_fields_tensors), as _compiled_rows_metadata maps them;
    the slot tables' fields (full pages, index pages, and swa_pages when the row
    op gives none) stay."""
    (
        positions,
        token_rows,
        token_req_pool,
        valid,
        compress_valid,
        out_cache_loc,
        swa_pages,
        low,
        query_start_loc,
        swa_minimum,
    ) = out
    metadata.positions = positions
    metadata.token_rows = token_rows
    metadata.token_req_pool = token_req_pool
    metadata.valid = valid
    metadata.compress_valid = compress_valid
    metadata.out_cache_loc = out_cache_loc
    if swa_pages is not None:
        metadata.swa_pages = swa_pages
    if len(low) != len(metadata.low_ratio):
        raise RuntimeError("deferred row fields: ratio count mismatch")
    metadata.low_ratio = {
        r: LowRatioMetadata(out_loc=o, lengths=n, index_pages=meta.index_pages)
        for (r, meta), (o, n) in zip(metadata.low_ratio.items(), low)
    }
    metadata.query_start_loc = query_start_loc
    metadata.swa_minimum = swa_minimum


def _metadata_leaves(fields: Dict[str, object]):
    """Every tensor in ``fields`` (through LowRatioMetadata / WindowPlan)."""
    for value in fields.values():
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for meta in value.values():
                yield from meta
        elif isinstance(value, (WindowPlan, WindowPageMoves)):
            yield from value


def _window_fits(
    counts: torch.Tensor,
    *,
    kv_lens_bound: Optional[torch.Tensor],
    capacity_pages: int,
    table_tokens: int,
) -> bool:
    """Whether the device window build may run: the host builder's two checks
    (workspace capacity, rows inside the SWA table), from host upper bounds. The
    device build cannot raise, and a row past the table would alias the last page.

    ``kv_lens_bound``: [B] host bound on each request's KV length after its rows
    (the spec batch's seq_lens_cpu: committed length + rows + slack)."""
    if kv_lens_bound is None or int(kv_lens_bound.max()) > table_tokens:
        return False
    rows = counts[counts > 0]
    bound = (WINDOW_TOKENS + rows + SWA_PAGE_TOKENS - 1) // SWA_PAGE_TOKENS + 1
    return int(bound.sum()) <= capacity_pages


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
    decoder_replay: bool = False,
    decoder_low_ratios: Sequence[int] = (),
    slot_tables: Optional[SlotTables] = None,
    plan_sink: Optional[dict] = None,
    idle_leaves: bool = True,
) -> DSV41TPUForwardMetadata:
    """Host-side metadata from the sglang batch, moved to ``device`` once.

    ``idle_leaves`` (internal): may serve an all-padding extend from the
    SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES memo (False: the build that fills it).

    ``decoder_replay``: also build the decoder rows' metadata (``tail``).
    ``slot_tables``: tables prebuilt by ``build_slot_tables``, used if they match.
    ``plan_sink``: filled with the compiled device-row build's plan (the device-row plan memo)."""

    bs = int(forward_batch.batch_size)
    device_slots = None if decoder_replay else _device_rows_req_pool(forward_batch, bs)
    if device_slots is None and _carried_step_start(forward_batch) is not None:
        raise RuntimeError(
            "STEP_START_IN_DRAFT: carried draft forward has no device-row slots "
            "(SPEC_DEVICE_ROWS path not taken)"
        )
    if device_slots is not None:
        tables = _matching_slot_tables(
            slot_tables,
            req_pool_indices=device_slots,
            columns=_full_page_columns(max_context_len),
            low_ratios=low_ratios,
            kv_len_bound=_forward_kv_len_bound(forward_batch, slot_tables),
        ) or build_slot_tables(
            req_to_token=req_to_token,
            req_pool_indices=device_slots,
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            request_window=request_window,
            swa_ring_valid_from=swa_ring_valid_from,
            max_context_len=max_context_len,
            low_ratios=low_ratios,
            device=device,
        )
        if plan_sink is not None:
            plan_sink["tables"] = tables
        metadata = _device_row_metadata(
            forward_batch,
            req_pool_indices=device_slots,
            tables=tables,
            request_window=request_window,
            swa_ring_valid_from=swa_ring_valid_from,
            device=device,
            plan_sink=plan_sink,
        )
        if metadata is not None:
            return metadata
    num_tokens = forward_batch.positions.shape[0]
    # Order-free host reads (none depends on another); positions come after the
    # all-padding leaves memo's decision, which builds them its own way.
    out_cache_loc = _host_or_read(forward_batch, "out_cache_loc", num_tokens)

    req_pool_indices = _host_or_read(forward_batch, "req_pool_indices", bs)
    counts = _request_token_counts(forward_batch, req_pool_indices)
    query_start_loc = F.pad(torch.cumsum(counts, 0), (1, 0))
    real_tokens = int(query_start_loc[-1])
    assert real_tokens <= num_tokens, f"{real_tokens=} > {num_tokens=}"
    leaves_key = (
        _idle_leaves_key(
            forward_batch,
            num_tokens=num_tokens,
            out_cache_loc=out_cache_loc,
            req_pool_indices=req_pool_indices,
            real_tokens=real_tokens,
            req_to_token=req_to_token,
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            request_window=request_window,
            swa_ring_valid_from=swa_ring_valid_from,
            max_context_len=max_context_len,
            low_ratios=low_ratios,
            device=device,
            decoder_replay=decoder_replay,
            decoder_low_ratios=decoder_low_ratios,
            slot_tables=slot_tables,
        )
        if idle_leaves
        else None
    )
    if leaves_key is not None:
        rows = _ext.slot_start_bytes(
            _ext.table_view(req_to_token), req_pool_indices, max_context_len
        )
        served = _ext.idle_leaves_get(leaves_key, rows, _leaves_versions)
        if served is not None:
            positions = _leaves_positions(forward_batch, num_tokens)
            metadata = _replay_idle_leaves(served, positions, device)
            host_input_mirror.release(forward_batch)
            return metadata
        capture: Dict[str, object] = {"num_tokens": int(num_tokens)}
        _IDLE_CAPTURE[0] = capture
        try:
            metadata = build_forward_metadata(
                forward_batch,
                req_to_token=req_to_token,
                full_to_swa_index_mapping=full_to_swa_index_mapping,
                request_window=request_window,
                swa_ring_valid_from=swa_ring_valid_from,
                max_context_len=max_context_len,
                low_ratios=low_ratios,
                device=device,
                decoder_replay=decoder_replay,
                decoder_low_ratios=decoder_low_ratios,
                idle_leaves=False,
            )
        finally:
            _IDLE_CAPTURE[0] = None
        if "out" in capture and capture["out"]["positions"] is metadata.positions:
            # A template of its own: the forward's object gets fields set later
            # (the Engram stage's ``engram``, layer scratch), never the memo's.
            served = (_remap_metadata(metadata, {}), capture)
            _ext.idle_leaves_put(leaves_key, rows, served, _leaves_versions(served))
        return metadata
    positions = _extend_positions(forward_batch, num_tokens)
    host_input_mirror.release(forward_batch)
    # SGLANG_TPU_DSV41_EXTEND_HOST_ROWS / _SLOT_ROW_CACHE: a pure extend's rows
    # and page tables from extend_host_rows (bitwise the builds below).
    pure_extend = forward_batch.forward_mode == ForwardMode.EXTEND
    host_rows = pure_extend and _ext.host_rows_on()
    token_rows, valid, token_req_pool = _token_rows(
        counts, out_cache_loc, req_pool_indices, num_tokens, host_rows=host_rows
    )

    swa_minimum, compress_valid = _fold_masks(
        forward_batch,
        num_tokens=num_tokens,
        query_start_loc=query_start_loc,
        valid=valid,
    )

    tables = _matching_slot_tables(
        slot_tables,
        req_pool_indices=req_pool_indices,
        columns=_full_page_columns(max_context_len),
        low_ratios=low_ratios,
        kv_len_bound=_forward_kv_len_bound(forward_batch, slot_tables, positions),
    )
    if tables is None:
        build = dict(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            request_window=request_window,
            swa_ring_valid_from=swa_ring_valid_from,
            max_context_len=max_context_len,
            low_ratios=low_ratios,
            device=device,
            row_cache=pure_extend and _ext.slot_row_cache_on(),
        )
        tables = _extend_mirror_tables(**build) or build_slot_tables(**build)
    main_minimum = swa_minimum
    if swa_ring_valid_from is not None:
        # Ring rows before valid_from belong to the slot's previous owner.
        main_minimum = torch.maximum(swa_minimum, swa_ring_valid_from[req_pool_indices])
    metadata = _assemble_metadata(
        forward_batch=forward_batch,
        positions=positions,
        query_start_loc=query_start_loc,
        token_rows=token_rows,
        token_req_pool=token_req_pool,
        valid=valid,
        compress_valid=compress_valid,
        out_cache_loc=out_cache_loc,
        swa_minimum=main_minimum,
        tables=tables,
        request_window=request_window,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        device=device,
        host_rows=host_rows,
    )
    if not decoder_replay:
        return metadata
    _attach_tail_metadata(
        metadata,
        forward_batch=forward_batch,
        positions=positions,
        out_cache_loc=out_cache_loc,
        query_start_loc=query_start_loc,
        valid=valid,
        swa_minimum=swa_minimum,
        tables=tables,
        request_window=request_window,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        decoder_low_ratios=decoder_low_ratios,
        device=device,
        host_rows=host_rows,
    )
    return metadata


def _attach_tail_metadata(
    metadata: DSV41TPUForwardMetadata,
    *,
    forward_batch: ForwardBatch,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    query_start_loc: torch.Tensor,
    valid: torch.Tensor,
    swa_minimum: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    full_to_swa_index_mapping: Optional[torch.Tensor],
    decoder_low_ratios: Sequence[int],
    device: torch.device,
    host_rows: bool = False,
    tail_memo: bool = True,
) -> None:
    """Set the decoder rows' metadata (``tail``) and their row maps on ``metadata``.
    ``tail_memo`` (internal): may serve a zero-row tail from its memo."""
    from sglang_tpu.models.deepseek_v41.decoder_replay import plan_tail_rows

    if getattr(forward_batch, "decoder_rows_bucket", None) == 0:
        # No rank keeps a decoder row: the model skips the decoder layers.
        metadata.tail_rows = 0
        return
    plan = plan_tail_rows(
        fill_lens=getattr(forward_batch, "decoder_fill_lens", None),
        query_start_loc=query_start_loc,
        positions=positions,
        valid=valid,
        floors=swa_minimum,
        bucket=getattr(forward_batch, "decoder_rows_bucket", None),
        warmup=getattr(forward_batch, "decoder_replay_warmup", False),
    )
    reuse = _tail_reuses_index_pages(tables, decoder_low_ratios)
    tail_key = (
        None
        if not tail_memo
        else _zero_tail_key(
            forward_batch,
            host_rows=host_rows,
            plan=plan,
            positions=positions,
            tables=tables,
            decoder_low_ratios=decoder_low_ratios,
            reuse=reuse,
            request_window=request_window,
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            device=device,
        )
    )
    if tail_key is not None:
        served = _ext.tail_get(tail_key, _tail_versions)
        if served is not None:
            _serve_zero_tail(
                metadata,
                served,
                tables=tables,
                decoder_low_ratios=decoder_low_ratios,
                request_window=request_window,
                full_to_swa_index_mapping=full_to_swa_index_mapping,
                device=device,
            )
            return
    req_pool_indices = tables.req_pool_indices
    tail_positions = positions[plan.gather]
    tail_qsl = F.pad(torch.cumsum(plan.counts, 0), (1, 0))
    real = torch.arange(plan.gather.shape[0]) < plan.num_real
    tail_loc = torch.where(real, out_cache_loc[plan.gather], 0)
    tail_token_rows, tail_valid, tail_req_pool = _token_rows(
        plan.counts,
        tail_loc,
        req_pool_indices,
        plan.gather.shape[0],
        host_rows=host_rows,
    )
    # The decoder rows share the full page table but take their own low ratios
    # and no draft ring.
    tail_tables = _tail_slot_tables(
        tables,
        reuse=reuse,
        decoder_low_ratios=decoder_low_ratios,
        request_window=request_window,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        device=device,
    )
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    # _tail_slot_tables already took the main index pages; TAIL_TABLES_ONE_REPLACE
    # skips this second, equal replacement.
    if reuse and not extend_host_fast_flag(
        tpu_envs.SGLANG_TPU_DSV41_TAIL_TABLES_ONE_REPLACE
    ):
        # The same full pages and ratio give the main tables' index pages (read-only forward inputs, as full_pages).
        tail_tables = msgspec.structs.replace(
            tail_tables,
            index_pages={r: tables.index_pages[r] for r in decoder_low_ratios},
        )
    # A tail that keeps no row: its request-window SWA table and page moves are
    # constants of the shape, served from a per-shape upload cache.
    zero_rows = plan.num_real == 0
    if zero_rows and (
        getattr(forward_batch, "decoder_replay_warmup", False)
        or not _COMPILED_ROWS_STATE[0]
    ):
        # Startup (precompile, dummy and warmup batches) builds without the
        # cache: it fills from serving forwards only. _COMPILED_ROWS_STATE[0]
        # is set by freeze_compiled_rows, which the scheduler's
        # on_warmup_complete calls once every warmup has run.
        zero_rows = False
        _count_tail_lean("warmup")
    metadata.tail_rows = int(plan.gather.shape[0])
    metadata.tail = _assemble_metadata(
        forward_batch=forward_batch,
        positions=torch.where(real, tail_positions, 0),
        query_start_loc=tail_qsl,
        token_rows=tail_token_rows,
        token_req_pool=tail_req_pool,
        valid=tail_valid,
        # The decoder layers own no compressor.
        compress_valid=torch.zeros_like(tail_valid),
        out_cache_loc=tail_loc,
        swa_minimum=plan.replay_starts,
        tables=tail_tables,
        request_window=request_window,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        device=device,
        zero_rows=zero_rows,
        host_rows=host_rows,
    )
    # After the window build, so the first counters line shows its miss.
    _count_tail_lean("tail_tables_reused" if reuse else "tail_tables_rebuilt")
    put = {"tail_gather": plan.gather}
    if tail_gather_scatter_enabled():
        put["tail_inverse"] = tail_inverse_rows(
            plan.gather, plan.num_real, int(positions.shape[0])
        )
    for name, t in _upload_metadata(put, device=device).items():
        setattr(metadata, name, t)
    if tail_key is not None:
        # The template keeps no reference to this forward's page tables (the
        # main full pages, and the indexer pages, shared or rebuilt): they are
        # filled in per forward, so evicting an entry frees all it holds.
        drop = {id(metadata.tail.full_pages)}
        drop |= {id(metadata.tail.low_ratio[r].index_pages) for r in decoder_low_ratios}
        served = (
            _remap_metadata(metadata.tail, {}, drop=drop),
            metadata.tail_rows,
            metadata.tail_gather,
            metadata.tail_inverse,
            reuse,
        )
        _ext.tail_put(tail_key, served, _tail_versions(served))


def _tail_slot_tables(
    tables: SlotTables,
    *,
    reuse: bool,
    decoder_low_ratios: Sequence[int],
    request_window,
    full_to_swa_index_mapping,
    device: torch.device,
) -> SlotTables:
    """The decoder rows' slot tables: the main full pages, their own indexer
    tables (the main tables' when they may be shared). With the slot-row cache's
    host indexer tables at hand, copies of them are uploaded instead of a
    rebuild (the same values: one function of the same full pages)."""
    if reuse and request_window is not None:
        from sglang_tpu.envs import extend_host_fast_enabled

        if extend_host_fast_enabled():
            return SlotTables(
                req_pool_indices=tables.req_pool_indices,
                full_pages=tables.full_pages,
                full_pages_device=tables.full_pages_device,
                swa_pages=None,
                index_pages={r: tables.index_pages[r] for r in decoder_low_ratios},
            )
    index_host = None
    if (
        not reuse
        and tables.index_host is not None
        and all(r in tables.index_host for r in decoder_low_ratios)
    ):
        index_host = {r: tables.index_host[r].clone() for r in decoder_low_ratios}
    tail_tables = _slot_tables(
        req_pool_indices=tables.req_pool_indices,
        full_pages=tables.full_pages,
        full_pages_device=tables.full_pages_device,
        uses_window=request_window is not None,
        full_to_swa_index_mapping=full_to_swa_index_mapping,
        ring=False,
        low_ratios=() if reuse else decoder_low_ratios,
        device=device,
        index_host=index_host,
    )
    if reuse:
        # The same full pages and ratio give the main tables' index pages
        # (read-only forward inputs, as full_pages).
        tail_tables = msgspec.structs.replace(
            tail_tables,
            index_pages={r: tables.index_pages[r] for r in decoder_low_ratios},
        )
    return tail_tables


def _zero_tail_key(
    forward_batch: ForwardBatch,
    *,
    host_rows: bool,
    plan,
    positions: torch.Tensor,
    tables: SlotTables,
    decoder_low_ratios: Sequence[int],
    reuse: bool,
    request_window,
    full_to_swa_index_mapping,
    device: torch.device,
) -> Optional[tuple]:
    """SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES: the memo key of a serving extend's
    decoder tail that keeps no row, else None.

    Why exact: with no real tail row the tail's positions, cache slots and row
    fields are constants (zeros / -1), and its window, moves and compressor rows
    are functions of the key (plan rows and floors, slots, shapes, window
    constants, switches). The leaves that are not: the main tables' device full
    pages (and indexer pages when shared), swapped for this forward's, and the
    tail's own indexer pages, rebuilt from this forward's full pages."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        not _ext.zero_tail_on()
        # The scheduler's thread only: the memo is unlocked module state.
        or threading.current_thread() is not threading.main_thread()
        or plan.num_real != 0
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or not _COMPILED_ROWS_STATE[0]
        or getattr(forward_batch, "decoder_replay_warmup", False)
        or full_to_swa_index_mapping is not None
        or tables.swa_pages is not None
    ):
        return None
    window = request_window
    return (
        str(device),
        int(positions.shape[0]),
        str(positions.dtype),
        int(plan.num_real),
        tuple(plan.gather.tolist()),
        str(plan.gather.dtype),
        tuple(plan.counts.tolist()),
        str(plan.counts.dtype),
        tuple(plan.replay_starts.tolist()),
        str(plan.replay_starts.dtype),
        tuple(tables.req_pool_indices.tolist()),
        str(tables.req_pool_indices.dtype),
        int(tables.full_pages.shape[1]),
        tuple(tables.index_pages),
        tuple(decoder_low_ratios),
        bool(reuse),
        None
        if window is None
        else (
            id(window),
            int(window.workspace_first_page),
            int(window.workspace_pages),
            getattr(window, "plan_requests", None),
        ),
        page_moves_enabled(),
        bool(tpu_envs.SGLANG_TPU_DSV41_SWA_PLAN_TRIM.get()),
        bool(tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get()),
        bool(tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get()),
        bool(tail_gather_scatter_enabled()),
        _packs_rows(forward_batch),
        bool(host_rows),
        _ext.idle_extend_on(),
    )


def _serve_zero_tail(
    metadata: DSV41TPUForwardMetadata,
    served,
    *,
    tables: SlotTables,
    decoder_low_ratios: Sequence[int],
    request_window,
    full_to_swa_index_mapping,
    device: torch.device,
) -> None:
    """The memoised zero-row tail over this forward's main tables."""
    tail, tail_rows, gather, inverse, reuse = served
    if reuse:
        index = {r: tables.index_pages[r] for r in decoder_low_ratios}
    else:
        index = _tail_slot_tables(
            tables,
            reuse=False,
            decoder_low_ratios=decoder_low_ratios,
            request_window=request_window,
            full_to_swa_index_mapping=full_to_swa_index_mapping,
            device=device,
        ).index_pages
    fresh = _remap_metadata(tail, {})
    fresh.full_pages = tables.full_pages_device
    fresh.low_ratio = {
        r: m._replace(index_pages=index[r]) if r in index else m
        for r, m in fresh.low_ratio.items()
    }
    metadata.tail = fresh
    metadata.tail_rows = tail_rows
    metadata.tail_gather = gather
    metadata.tail_inverse = inverse


def _tail_versions(served) -> tuple:
    tail, _rows, gather, inverse, _reuse = served
    tensors = [t for _n, t in _metadata_leaf_list(tail) if t is not None]
    tensors += [t for t in (gather, inverse) if t is not None]
    return tuple(_tensor_version(t) for t in tensors)


def _token_rows(
    counts: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
    num_tokens: int,
    host_rows: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """([T] batch row or -1, [T] valid, [T] req_pool_idx or 0) of request-
    contiguous rows; rows past the counts and rows without a slot are invalid.

    ``host_rows``: the NumPy twin (SGLANG_TPU_DSV41_EXTEND_HOST_ROWS)."""
    if host_rows:
        return _ext.token_rows(counts, out_cache_loc, req_pool_indices, num_tokens)
    bs = counts.shape[0]
    real_tokens = int(counts.sum())
    token_rows = torch.full((num_tokens,), -1, dtype=torch.int64)
    token_rows[:real_tokens] = torch.repeat_interleave(torch.arange(bs), counts)
    valid = (token_rows >= 0) & (out_cache_loc > 0)
    token_rows = token_rows.masked_fill(~valid, -1)
    token_req_pool = req_pool_indices[token_rows.clamp_min(0)].masked_fill(~valid, 0)
    return token_rows, valid, token_req_pool


def _window_table(window_args: dict, *, host_rows: bool):
    """_window_swa_table, or its NumPy twin for a pure extend (which never
    attends the ring) under SGLANG_TPU_DSV41_EXTEND_HOST_ROWS."""
    if not host_rows or window_args["forward_batch"].forward_mode != ForwardMode.EXTEND:
        return _window_swa_table(**window_args)
    fast = _ext.window_swa_table(
        positions=window_args["positions"],
        query_start_loc=window_args["query_start_loc"],
        req_pool_indices=window_args["req_pool_indices"],
        minimum=window_args["minimum"],
        columns=int(window_args["columns"]),
        window=window_args["window"],
        page_moves=page_moves_enabled(),
    )
    return fast


def _idle_memo_key(
    *,
    forward_batch: ForwardBatch,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
    out_cache_loc: torch.Tensor,
    swa_minimum: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    device: torch.device,
    zero_rows: bool = False,
) -> Optional[tuple]:
    """SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA: the zero-row memo key of a serving
    pure-extend row set that keeps no row (an all-padding DP peer, a zero-row
    decoder tail), else None.

    Why exact: with no valid or compressing row, no request rows and all-zero
    cache slots, the request-window table (no live request: no workspace page)
    and moves (all unused), and the compressor rows (out_loc -1, lengths 0) are
    functions of the key alone: shapes, dtypes, slots, floors, the window
    constants and the switches the builds read. Positions only feed rows that
    are invalid; the positions field itself stays this forward's own."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        forward_batch.forward_mode != ForwardMode.EXTEND
        or not _ext.idle_extend_on()
        or not _COMPILED_ROWS_STATE[0]
        or getattr(forward_batch, "decoder_replay_warmup", False)
        # The scheduler's thread only: the idle memo is unlocked module state.
        or threading.current_thread() is not threading.main_thread()
    ):
        return None
    if not _ext.zero_rows(
        valid=valid,
        compress_valid=compress_valid,
        query_start_loc=query_start_loc,
        out_cache_loc=out_cache_loc,
    ):
        # Not a padding row set (an extending rank's own rows): expected.
        _ext.count_idle("bypass_rows")
        return None
    window = request_window
    return (
        str(device),
        int(positions.shape[0]),
        str(positions.dtype),
        str(out_cache_loc.dtype),
        int(query_start_loc.shape[0]),
        tuple(tables.req_pool_indices.tolist()),
        str(tables.req_pool_indices.dtype),
        tuple(swa_minimum.tolist()),
        str(swa_minimum.dtype),
        int(tables.full_pages.shape[1]),
        tuple(tables.index_pages),
        tables.swa_pages is None,
        None
        if window is None
        else (
            int(window.workspace_first_page),
            int(window.workspace_pages),
            getattr(window, "plan_requests", None),
        ),
        page_moves_enabled(),
        bool(tpu_envs.SGLANG_TPU_DSV41_SWA_PLAN_TRIM.get()),
        # Under zero_rows the window may come from _zero_row_window instead (the
        # entry then holds none); keyed apart so it never shadows a window entry.
        bool(zero_rows),
    )


def _assemble_metadata(
    *,
    forward_batch: ForwardBatch,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    token_rows: torch.Tensor,
    token_req_pool: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
    out_cache_loc: torch.Tensor,
    swa_minimum: torch.Tensor,
    tables: SlotTables,
    request_window: Optional[DSV41TPURequestWindow],
    full_to_swa_index_mapping: Optional[torch.Tensor],
    device: torch.device,
    zero_rows: bool = False,
    host_rows: bool = False,
) -> DSV41TPUForwardMetadata:
    """Row metadata of one row set over its slot tables, uploaded.

    ``zero_rows``: the row set keeps no
    row, so its request-window SWA table and moves are constants of the shape,
    served from _zero_row_window.
    ``host_rows``: window and compressor rows from the NumPy twins
    (SGLANG_TPU_DSV41_EXTEND_HOST_ROWS). Under SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA
    a serving extend row set with no row takes them from the zero-row memo."""
    host = {
        "positions": positions,
        "query_start_loc": query_start_loc,
        "token_rows": token_rows,
        "token_req_pool": token_req_pool,
        "valid": valid,
        "compress_valid": compress_valid,
        "out_cache_loc": out_cache_loc,
        "swa_minimum": swa_minimum,
    }
    window_plan = None
    cached_window = None
    memo_key = _idle_memo_key(
        forward_batch=forward_batch,
        positions=positions,
        query_start_loc=query_start_loc,
        valid=valid,
        compress_valid=compress_valid,
        out_cache_loc=out_cache_loc,
        swa_minimum=swa_minimum,
        tables=tables,
        request_window=request_window,
        device=device,
        zero_rows=zero_rows,
    )
    memo = None if memo_key is None else _ext.idle_get(memo_key)
    fresh: Dict[str, object] = {"window": None, "low": {}}
    if tables.swa_pages is None and request_window is None:
        host["swa_pages"] = _swa_page_table(
            tables.full_pages, full_to_swa_index_mapping
        )
    elif tables.swa_pages is None:
        window_args = dict(
            forward_batch=forward_batch,
            window=request_window,
            positions=positions,
            query_start_loc=query_start_loc,
            req_pool_indices=tables.req_pool_indices,
            minimum=swa_minimum,
            columns=tables.full_pages.shape[1] * (FULL_PAGE_TOKENS // SWA_PAGE_TOKENS),
        )
        if zero_rows:
            cached_window = _zero_row_window(
                window_args,
                counts=query_start_loc[1:] - query_start_loc[:-1],
                device=device,
                pack=_packs_rows(forward_batch),
            )
        if cached_window is None:
            if memo is not None and memo["window"] is not None:
                host["swa_pages"], window_plan = memo["window"]
            else:
                host["swa_pages"], window_plan = _window_table(
                    window_args, host_rows=host_rows
                )
                fresh["window"] = (host["swa_pages"], window_plan)
    for ratio in tables.index_pages:
        if memo is not None and ratio in memo["low"]:
            out_loc, lengths = memo["low"][ratio]
        else:
            rows_args = dict(
                ratio=ratio,
                positions=positions,
                out_cache_loc=out_cache_loc,
                valid=valid,
                compress_valid=compress_valid,
            )
            if host_rows:
                out_loc, lengths = _ext.low_ratio_rows(**rows_args)
            else:
                out_loc, lengths = _low_ratio_rows(**rows_args)
            fresh["low"][ratio] = (out_loc, lengths)
        host[f"low_ratio.{ratio}.out_loc"] = out_loc
        host[f"low_ratio.{ratio}.lengths"] = lengths
    if memo_key is not None and (
        memo is None or (memo["window"] is None and fresh["window"] is not None)
    ):
        # A first entry, or one that held no window (it came from
        # _zero_row_window then) gaining the window built now.
        _ext.idle_put(
            memo_key, fresh if memo is None else {**memo, **{"window": fresh["window"]}}
        )
    dev = _upload_metadata(host, device=device, pack=_packs_rows(forward_batch))
    return DSV41TPUForwardMetadata(
        positions=dev["positions"],
        query_start_loc=dev["query_start_loc"],
        token_rows=dev["token_rows"],
        token_req_pool=dev["token_req_pool"],
        valid=dev["valid"],
        compress_valid=dev["compress_valid"],
        out_cache_loc=dev["out_cache_loc"],
        full_pages=tables.full_pages_device,
        swa_pages=(
            cached_window[0]
            if cached_window is not None
            else dev.get("swa_pages", tables.swa_pages)
        ),
        swa_minimum=dev["swa_minimum"],
        low_ratio={
            ratio: LowRatioMetadata(
                out_loc=dev[f"low_ratio.{ratio}.out_loc"],
                lengths=dev[f"low_ratio.{ratio}.lengths"],
                index_pages=index_pages,
            )
            for ratio, index_pages in tables.index_pages.items()
        },
        swa_window_plan=(
            cached_window[1]
            if cached_window is not None
            else None
            if window_plan is None
            else _upload_window_plan(window_plan, device)
        ),
    )


# =============================================================================
# Lean decoder-replay tail metadata
# =============================================================================

_TAIL_LEAN_STATS: Dict[str, int] = {
    "tail_tables_reused": 0,
    "tail_tables_rebuilt": 0,
    "peer_zero_row_cache_hits": 0,
    "misses": 0,
    "stale": 0,
    "bypass": 0,
    "warmup": 0,
}
_TAIL_LEAN_LOG_EVERY = 1 << 12
# key -> (device swa_pages, device window plan, _version of each tensor).
_ZERO_ROW_WINDOWS: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_ZERO_ROW_WINDOW_CAPACITY = 8


def _reset_tail_metadata_lean() -> None:
    """Tests: clear the cache and the counters."""
    _ZERO_ROW_WINDOWS.clear()
    for k in _TAIL_LEAN_STATS:
        _TAIL_LEAN_STATS[k] = 0


def _count_tail_lean(event: str) -> None:
    _TAIL_LEAN_STATS[event] += 1
    total = (
        _TAIL_LEAN_STATS["tail_tables_reused"] + _TAIL_LEAN_STATS["tail_tables_rebuilt"]
    )
    if event.startswith("tail_tables") and (
        total == 1 or total % _TAIL_LEAN_LOG_EVERY == 0
    ):
        logger.info(
            "[dsv41] site=tail_metadata_lean used=True tail_tables_reused=%d "
            "tail_tables_rebuilt=%d peer_zero_row_cache_hits=%d misses=%d "
            "stale=%d bypass=%d warmup=%d",
            *(_TAIL_LEAN_STATS[k] for k in _TAIL_LEAN_STATS),
        )


def _tail_reuses_index_pages(tables: SlotTables, decoder_low_ratios) -> bool:
    """Whether the tail may take the main tables' index pages (built from the same
    full pages the tail shares): the main tables hold every decoder ratio, and
    each table uploads on its own rather than as a view of a packed upload, so
    the tail's packed buffers and view offsets (lift_views) stay as built."""
    from sglang_tpu.envs import envs as tpu_envs

    packs = tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get()
    for r in decoder_low_ratios:
        t = tables.index_pages.get(r)
        if t is None or (packs and t.numel() <= _PACK_MAX_NUMEL):
            return False
    return True


def _zero_row_window(
    window_args: dict, *, counts: torch.Tensor, device: torch.device, pack: bool
) -> Optional[tuple]:
    """(device swa_pages, device window plan) of a request-window row set that
    keeps no row, from a per-shape upload cache; None when the table would be a
    view of the packed upload (small tables: the pack layout must not change) or
    the rows are not all empty.

    With no row, extend_window_pages assigns no workspace page (an all-zero
    table) and no request moves a row (every move unused), whatever the slots,
    first positions and floors: the result is a function of the key. The
    cached tensors are forward inputs only read; a moved _version rebuilds."""
    from sglang_tpu.envs import envs as tpu_envs

    if bool((counts != 0).any()):
        _count_tail_lean("bypass")
        return None
    forward_batch = window_args["forward_batch"]
    window = window_args["window"]
    columns = int(window_args["columns"])
    bs = int(window_args["req_pool_indices"].shape[0])
    if (
        not forward_batch.forward_mode.is_extend()
        or _attends_ring(forward_batch)
        or (
            pack
            and tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get()
            and bs * columns <= _PACK_MAX_NUMEL
        )
    ):
        _count_tail_lean("bypass")
        return None
    key = (
        str(device),
        bs,
        columns,
        int(window.workspace_first_page),
        int(window.workspace_pages),
        getattr(window, "plan_requests", None),
        page_moves_enabled(),
        bool(tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get()),
    )
    entry = _ZERO_ROW_WINDOWS.get(key)
    if entry is not None:
        pages, plan, versions = entry
        if _zero_row_versions(pages, plan) == versions:
            _ZERO_ROW_WINDOWS.move_to_end(key)
            _count_tail_lean("peer_zero_row_cache_hits")
            return pages, plan
        _count_tail_lean("stale")
        del _ZERO_ROW_WINDOWS[key]
    _count_tail_lean("misses")
    host_pages, host_plan = _window_swa_table(**window_args)
    pages = host_pages.to(torch.int32).to(device=device, non_blocking=True)
    plan = None if host_plan is None else _upload_window_plan(host_plan, device)
    _ZERO_ROW_WINDOWS[key] = (pages, plan, _zero_row_versions(pages, plan))
    if len(_ZERO_ROW_WINDOWS) > _ZERO_ROW_WINDOW_CAPACITY:
        _ZERO_ROW_WINDOWS.popitem(last=False)
    return pages, plan


def _zero_row_versions(pages: torch.Tensor, plan) -> tuple:
    if plan is None:
        return (pages._version,)
    return (pages._version, *(t._version for t in plan))


def _upload_window_plan(plan, device: torch.device):
    """The host plan on ``device``: as built (int64 source rows), or all int32 with
    SGLANG_TPU_SPEC_DEVICE_ROWS, matching the device-built plan's graph inputs.
    WindowPageMoves are int32 already."""
    from sglang_tpu.envs import envs as tpu_envs

    kind = type(plan)
    if kind is WindowPlan and tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get():
        plan = WindowPlan(*(t.to(torch.int32) for t in plan))
    return kind(*(t.to(device=device, non_blocking=True) for t in plan))


def _packs_rows(forward_batch: ForwardBatch) -> bool:
    """Whether a forward's row fields may be views of one packed upload.

    Not a spec forward under SGLANG_TPU_SPEC_DEVICE_ROWS: the device-built rows
    are separate tensors, and TorchTPU compiles a view input as its whole base
    buffer, so an idle rank's host-built rows must be separate tensors too."""
    from sglang_tpu.envs import envs as tpu_envs

    return not (
        tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get()
        and forward_batch.forward_mode.is_target_verify()
    )


def _upload_metadata(
    host: Dict[str, torch.Tensor], *, device: torch.device, pack: bool = True
) -> Dict[str, torch.Tensor]:
    """Host metadata fields on ``device``: bool fields stay bool, the rest int32.

    SGLANG_TPU_DSV41_PACKED_METADATA (and ``pack``): one upload per dtype, fields
    as views."""
    from sglang_tpu.envs import envs as tpu_envs

    host = {
        k: t if t.dtype == torch.bool else t.to(torch.int32) for k, t in host.items()
    }
    if not pack or not tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get():
        out = {k: t.to(device=device, non_blocking=True) for k, t in host.items()}
        _capture_upload(host, out, [])
        return out
    # Pack the small fields only: a multi-MB table (an extend's [B, 4 * max_context
    # / 256] SWA table) costs more to copy into the pack than its own upload saves.
    small = [k for k, t in host.items() if t.numel() <= _PACK_MAX_NUMEL]
    out = dict(zip(small, pack_upload([host[k] for k in small], device=device)))
    for k, t in host.items():
        if k not in out:
            out[k] = t.to(device=device, non_blocking=True)
    out = {k: out[k] for k in host}
    _capture_upload(host, out, small)
    return out


# Fields above this many elements upload on their own (_upload_metadata).
_PACK_MAX_NUMEL = 1 << 16


# =============================================================================
# All-padding extend leaves (SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES)
# =============================================================================

# The build that fills the memo records its main row set's upload here.
_IDLE_CAPTURE: list = [None]


def _capture_upload(host: dict, out: dict, small: list) -> None:
    """In a memo-filling build, record the main row set's upload (the first
    upload with positions): its int32 host fields as packed and the views. The
    capture belongs to the scheduler's thread: other threads leave it alone."""
    if threading.current_thread() is not threading.main_thread():
        return
    capture = _IDLE_CAPTURE[0]
    if capture is None or "out" in capture or "positions" not in host:
        return
    if host["positions"].shape[0] != capture.get("num_tokens"):
        return  # not the main row set (a tail's positions are [decoder rows])
    pos = out["positions"]
    if "positions" in small:
        group = [k for k in small if host[k].dtype == host["positions"].dtype]
        offset = 0
        for k in group:
            if k == "positions":
                break
            offset += host[k].numel()
        capture["cat"] = torch.cat([host[k].reshape(-1) for k in group]).clone()
        capture["pos_offset"] = offset
        capture["base"] = pos._base
    capture["out"] = out
    # The positions the uploaded leaves hold (a hit with equal ones reuses them).
    capture["last"] = (host["positions"].clone(), {}, ())


_LEAVES_KEY_ENVS = (
    "SGLANG_TPU_DSV41_SWA_PAGE_MOVES",
    "SGLANG_TPU_DSV41_SWA_PLAN_TRIM",
    "SGLANG_TPU_DSV41_PACKED_METADATA",
    "SGLANG_TPU_SPEC_DEVICE_ROWS",
    "SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES",
    "SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS",
    "SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER",
    "SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE",
    "SGLANG_TPU_DSV41_EXTEND_HOST_ROWS",
    "SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA",
    "SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES",
    "SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS",
    "SGLANG_TPU_DSV41_DECODER_TAIL_CAP",
)


def _idle_leaves_key(
    forward_batch: ForwardBatch,
    *,
    num_tokens: int,
    out_cache_loc: torch.Tensor,
    req_pool_indices: torch.Tensor,
    real_tokens: int,
    req_to_token: torch.Tensor,
    full_to_swa_index_mapping: Optional[torch.Tensor],
    request_window,
    swa_ring_valid_from: Optional[torch.Tensor],
    max_context_len: int,
    low_ratios: Sequence[int],
    device: torch.device,
    decoder_replay: bool,
    decoder_low_ratios: Sequence[int],
    slot_tables: Optional[SlotTables],
) -> Optional[tuple]:
    """SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES: the memo key of a serving extend with
    no row (a DP peer's materialized dummy extend), else None.

    Why exact: with no request rows, no cache slot and no fold, every metadata
    leaf except ``positions`` is a function of the key and of the slots' page
    starts in req_to_token (compared by value on every hit): the rows are all
    invalid, so positions reach no other leaf (the window, compressor and tail
    builds mask them off). ``positions`` is uploaded fresh in the same form."""
    if (
        not _ext.idle_leaves_on()
        # The scheduler's thread only: the memo and _IDLE_CAPTURE are unlocked
        # module state.
        or threading.current_thread() is not threading.main_thread()
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or not _COMPILED_ROWS_STATE[0]
        or getattr(forward_batch, "decoder_replay_warmup", False)
        or slot_tables is not None
        or full_to_swa_index_mapping is not None
        or forward_batch.encoder_swa_row_floor is not None
    ):
        return None
    if real_tokens != 0 or bool(out_cache_loc.any()):
        _ext.count_idle("leaves_rows")
        return None
    if _ext.table_view(req_to_token) is None or req_pool_indices.device.type != "cpu":
        _ext.count_idle("leaves_table")
        return None
    fill = getattr(forward_batch, "decoder_fill_lens", None)
    window = request_window
    return (
        str(device),
        int(forward_batch.batch_size),
        int(num_tokens),  # host positions are int64 in every branch
        str(out_cache_loc.dtype),
        tuple(req_pool_indices.tolist()),
        str(req_pool_indices.dtype),
        bool(decoder_replay),
        getattr(forward_batch, "decoder_rows_bucket", None),
        None if fill is None else tuple(int(x) for x in fill),
        tuple(low_ratios),
        tuple(decoder_low_ratios),
        int(max_context_len),
        req_to_token.data_ptr(),
        tuple(req_to_token.shape),
        str(req_to_token.dtype),
        None
        if window is None
        else (
            id(window),
            int(window.workspace_first_page),
            int(window.workspace_pages),
            getattr(window, "plan_requests", None),
        ),
        None
        if swa_ring_valid_from is None
        else tuple(swa_ring_valid_from[req_pool_indices].tolist()),
        # The switches the build reads, as their raw environment values: each
        # parsed switch is a function of its raw value (one dict lookup each
        # instead of a parse; _packs_rows is a function of SPEC_DEVICE_ROWS and
        # the mode, both keyed).
        tuple(map(os.environ.get, _LEAVES_KEY_ENVS)),
    )


def _replay_idle_leaves(served, positions: torch.Tensor, device: torch.device):
    """A fresh metadata object over the memo's leaves, with this forward's
    positions uploaded in the memoised form (into a fresh copy of the packed
    buffer, its other fields' views rebuilt over it, as the plain upload gives)."""
    template, capture = served
    out = capture["out"]
    old = out["positions"]
    pos32 = positions.to(torch.int32)
    last_pos, last_mapping, last_versions = capture["last"]
    if (
        last_pos.shape == pos32.shape
        and torch.equal(last_pos, pos32)
        and tuple(_tensor_version(t) for t in last_mapping.values()) == last_versions
    ):
        # The same positions as the last served (or the filling) forward: its
        # uploaded leaves hold exactly these values; reuse them, no upload.
        _ext.STATS["leaves_same_positions"] += 1
        spec = capture.get("last_spec")
        if spec is None:
            spec = capture["last_spec"] = _metadata_fields(template, last_mapping)
        return _fresh_metadata(spec)
    mapping: Dict[int, torch.Tensor] = {}
    base = capture.get("base")
    if base is not None:
        host = capture["cat"].clone()
        offset = capture["pos_offset"]
        host[offset : offset + pos32.numel()].copy_(pos32.reshape(-1))
        buffer = host.to(device=device, non_blocking=True)
        # Every memoised leaf over the captured buffer (the upload's fields and
        # any view taken of them) is rebuilt over the new one, same offset/shape.
        for t in _leaves_tensors(served):
            if t._base is base and id(t) not in mapping:
                start = t.storage_offset() - base.storage_offset()
                mapping[id(t)] = buffer[start : start + t.numel()].view(t.shape)
    else:
        mapping[id(old)] = pos32.to(device=device, non_blocking=True)
    capture["last"] = (
        pos32,
        mapping,
        tuple(_tensor_version(t) for t in mapping.values()),
    )
    spec = capture["last_spec"] = _metadata_fields(template, mapping)
    return _fresh_metadata(spec)


def _leaves_tensors(served) -> list:
    template, capture = served
    tensors = capture.get("leaf_tensors")
    if tensors is None:
        tensors = capture["leaf_tensors"] = [
            t for _n, t in _metadata_leaf_list(template) if t is not None
        ]
    return tensors


def _leaves_versions(served) -> tuple:
    """The _version of every memoised template leaf: an in-place write to one
    makes the entry a miss. (A reused positions upload is checked on its own,
    _replay_idle_leaves.)"""
    return tuple(_tensor_version(t) for t in _leaves_tensors(served))


def _tensor_version(t: torch.Tensor):
    try:
        return t._version
    except RuntimeError:  # inference tensors carry no version counter
        return None


def _leaves_positions(forward_batch: ForwardBatch, num_tokens: int) -> torch.Tensor:
    """_extend_positions, without its per-request torch ops for a batch of host
    lists: prefix + arange(count) per request with rows, zeros elsewhere (the
    same int64 values). Any other case takes _extend_positions itself."""
    if (
        host_input_mirror.host_copy(forward_batch, "positions") is not None
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or getattr(getattr(forward_batch, "spec_info", None), "positions", None)
        is not None
    ):
        return _extend_positions(forward_batch, num_tokens)
    prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    extend = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if prefix is None or extend is None or len(prefix) != len(extend):
        return _extend_positions(forward_batch, num_tokens)
    pairs = [(int(a), int(n)) for a, n in zip(prefix, extend)]
    if sum(n for _a, n in pairs) > num_tokens or any(n < 0 for _a, n in pairs):
        return _extend_positions(forward_batch, num_tokens)
    out = np.zeros(num_tokens, dtype=np.int64)
    offset = 0
    for start, count in pairs:
        if count:
            out[offset : offset + count] = np.arange(start, start + count)
            offset += count
    return torch.from_numpy(out)


def _metadata_leaf_list(meta, prefix: str = "") -> list:
    out = []
    for name in _METADATA_INPUT_FIELDS:
        x = getattr(meta, name, None)
        if isinstance(x, torch.Tensor):
            out.append((prefix + name, x))
        elif isinstance(x, dict):
            for r, v in x.items():
                for fn, t in zip(v._fields, v):
                    out.append((f"{prefix}{name}.{r}.{fn}", t))
        elif isinstance(x, (WindowPlan, WindowPageMoves)):
            out.append((f"{prefix}{name}:{type(x).__name__}", None))
            for fn, t in zip(x._fields, x):
                out.append((f"{prefix}{name}.{fn}", t))
        elif isinstance(x, DSV41TPUForwardMetadata):
            out += _metadata_leaf_list(x, prefix + name + ".")
        elif x is not None:
            out.append((f"{prefix}{name}={x!r}", None))
    out.append((f"{prefix}tail_rows={meta.tail_rows!r}", None))
    return out


def _remap_metadata(meta, mapping: Dict[int, torch.Tensor], drop=frozenset()):
    """A fresh metadata object over ``meta``'s input leaves, each swapped per
    ``mapping`` (by identity), or None where its id is in ``drop``."""
    return _fresh_metadata(_metadata_fields(meta, mapping, drop))


def _metadata_fields(meta, mapping: Dict[int, torch.Tensor], drop=frozenset()):
    """(input fields, tail_rows) of _remap_metadata, a nested tail as its own
    (fields, tail_rows): reusable to make fresh objects cheaply."""

    def remap(x):
        if isinstance(x, torch.Tensor):
            return None if id(x) in drop else mapping.get(id(x), x)
        if isinstance(x, dict):
            return {
                k: LowRatioMetadata(*(remap(t) for t in v))
                if isinstance(v, LowRatioMetadata)
                else remap(v)
                for k, v in x.items()
            }
        if isinstance(x, (WindowPlan, WindowPageMoves)):
            return type(x)(*(remap(t) for t in x))
        if isinstance(x, DSV41TPUForwardMetadata):
            return _metadata_fields(x, mapping, drop)
        return x

    fields = {name: remap(getattr(meta, name)) for name in _METADATA_INPUT_FIELDS}
    return fields, meta.tail_rows


def _fresh_metadata(spec) -> DSV41TPUForwardMetadata:
    """A new metadata object (fresh scratch fields) from _metadata_fields."""
    fields, tail_rows = spec
    fields = dict(fields)
    if isinstance(fields.get("low_ratio"), dict):
        fields["low_ratio"] = dict(fields["low_ratio"])
    if isinstance(fields.get("tail"), tuple):
        fields["tail"] = _fresh_metadata(fields["tail"])
    fresh = DSV41TPUForwardMetadata(**fields)
    fresh.tail_rows = tail_rows
    return fresh


# =============================================================================
# Device-row plan memo: a spec draft / verify forward's device-row plan, reused
# =============================================================================


class _RowPlan(NamedTuple):
    """What the compiled device-row build of one forward decided, apart from its
    positions and cache slots: reused while every input it was decided from
    repeats (DSV41TPUAttnBackend._memo_forward_metadata)."""

    # The prebuilt slot tables the build matched, and their tensors' _version.
    tables: SlotTables
    table_versions: tuple
    # The cached row layout (its packed upload holds the op's layout inputs).
    layout: _RowLayout
    # The row op's lifted layout buffers and their _version, layout string and
    # specialization key (_compiled_row_metadata).
    buffers: tuple
    buffer_versions: tuple
    layout_str: str
    rows_key: tuple
    ratios: tuple
    # The ring gate's table width in tokens (max seq_lens_cpu must not pass it),
    # or None when the forward has no ring gate.
    ring_gate_tokens: Optional[int]
    # The pool's ring floors tensor (or None), its _version and the slots' values
    # the row layout read (swa_minimum).
    swa: Optional[torch.Tensor]
    swa_version: int
    swa_values: Optional[tuple]


# Plans per backend (LRU): a rank holding a few requests needs one plan per slot set
# and bucket.
_ROW_PLAN_MEMO_CAPACITY = 8
_ROW_PLAN_MEMO_STATS: Dict[str, object] = {
    "hit": 0,
    "miss": 0,
    # Forwards the memo does not apply to (not a spec draft / verify on prebuilt
    # slot tables, or a check mode).
    "bypass": 0,
    "logged_hit": False,
    # Reason of the most recent miss (the line reports it; it is not this event's).
    "last_miss": "",
}


def _log_row_plan_memo(used: bool, why: str) -> None:
    """Cumulative engagement line: used=True once any forward was served from the
    memo, the running hit rate, and the latest miss reason. It is printed on the
    first forward, the first hit and every 1000th forward; it no longer stamps the
    outcome of whichever forward happens to trigger it (a sampled miss read as
    "used=False" while most forwards hit)."""
    s = _ROW_PLAN_MEMO_STATS
    if not used:
        s["last_miss"] = why
    total = s["hit"] + s["miss"]
    first_hit = used and not s["logged_hit"]
    if total == 1 or first_hit or total % 1000 == 0:
        s["logged_hit"] = s["logged_hit"] or used
        logger.info(
            "[dsv41] site=stageb_memo used=%s hit=%d miss=%d hit_rate=%.3f "
            "last_miss=%s",
            s["hit"] > 0,
            s["hit"],
            s["miss"],
            s["hit"] / total if total else 0.0,
            s["last_miss"] or "-",
        )


def _row_plan_flags() -> tuple:
    """The switches the compiled device-row build branches on (its plan is only
    reused under the same ones)."""
    from sglang_tpu.envs import envs as tpu_envs

    return (
        tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get(),
        tpu_envs.SGLANG_TPU_DSV41_DEVICE_RING_TABLE.get(),
        tpu_envs.SGLANG_TPU_DSV41_VERIFY_SWA_RING.get(),
        tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.get(),
        tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.get(),
    )


def _row_plan_key(
    forward_batch: ForwardBatch,
    slot_tables: Optional[SlotTables],
    decoder_replay: bool,
) -> Tuple[Optional[tuple], Optional[tuple], str]:
    """(memo key, host slots, why-not) of a forward: every value besides the
    plan's guarded objects that the device-row build reads up to the row op,
    except the KV-length bound (checked per forward). (None, None, why) for a
    forward the memo leaves to the full build."""

    if slot_tables is None:
        return None, None, "no_slot_tables"
    mode = forward_batch.forward_mode
    if decoder_replay or not mode.is_target_verify():
        return None, None, "mode"
    bs = int(forward_batch.batch_size)
    slots = forward_batch.req_pool_indices_cpu
    if (
        not isinstance(slots, torch.Tensor)
        or slots.device.type != "cpu"
        or slots.dim() != 1
        or slots.shape[0] != bs
    ):
        return None, None, "slots"
    if (
        forward_batch.encoder_swa_row_floor is not None
        or host_input_mirror.host_copy(forward_batch, "positions") is not None
    ):
        return None, None, "host_rows"
    if getattr(forward_batch, "spec_info", None) is None:
        return None, None, "no_spec_info"
    positions, loc = forward_batch.positions, forward_batch.out_cache_loc
    host_slots = tuple(slots.tolist())
    key = (
        mode,
        bs,
        int(getattr(forward_batch, _REAL_B_KEY, bs)),
        int(forward_batch.spec_info.draft_token_num),
        host_slots,
        tuple(positions.shape),
        positions.dtype,
        positions.device,
        tuple(loc.shape),
        loc.dtype,
        loc.device,
        _row_plan_flags(),
    )
    return key, host_slots, ""


def _swa_slot_values(swa: Optional[torch.Tensor], slots: tuple) -> Optional[tuple]:
    if swa is None:
        return None
    values = swa.tolist()
    return tuple(values[s] for s in slots)


def _slot_table_versions_match(tables: SlotTables, expected: tuple) -> bool:
    tensors = _slot_table_tensors(tables)
    if len(tensors) != len(expected):
        return False
    for t, v in zip(tensors, expected):
        if t._version != v:
            return False
    return True


def _buffer_versions_match(buffers: tuple, expected: tuple) -> bool:
    if len(buffers) != len(expected):
        return False
    for t, v in zip(buffers, expected):
        if t._version != v:
            return False
    return True


def _row_plan_stale(
    plan: _RowPlan,
    forward_batch: ForwardBatch,
    slot_tables: SlotTables,
    swa: Optional[torch.Tensor],
    slots: tuple,
    *,
    allow_new_tables: bool = False,
    longest_kv: Optional[int] = None,
) -> Tuple[Optional[str], _RowPlan]:
    """(why the plan cannot serve this forward or None, the plan to keep)."""
    if plan.tables is not slot_tables:
        if not allow_new_tables:
            # 3a gives a new object for any change of slots, page starts or gathered
            # width (page boundary, retraction, slot reuse onto other pages).
            return "tables", plan
        # Structural check: _row_layout_key depends only on slots, swa_pages
        # presence, full_pages width and indexer ratios, so plan.buffers and
        # plan.layout_str stay invariant across page crossings when the caller
        # binds the new slot_tables' tensors per step.
        if (
            slot_tables is None
            or tuple(slot_tables.req_pool_indices.tolist()) != slots
            or (slot_tables.swa_pages is None) != (plan.tables.swa_pages is None)
            or slot_tables.full_pages.shape != plan.tables.full_pages.shape
            or tuple(slot_tables.index_pages) != plan.ratios
        ):
            return "tables", plan
    elif not _slot_table_versions_match(slot_tables, plan.table_versions):
        return "written", plan
    if not _buffer_versions_match(plan.buffers, plan.buffer_versions):
        return "written", plan
    if swa is not plan.swa:
        return "valid_from", plan
    if swa is not None and swa._version != plan.swa_version:
        # A slot got a new owner (set_swa_valid_from): reuse only if this plan's
        # slots kept their floors.
        if _swa_slot_values(swa, slots) != plan.swa_values:
            return "valid_from", plan
        plan = plan._replace(swa_version=swa._version)
    bound = slot_tables.bound_tokens
    gate = plan.ring_gate_tokens
    if bound is not None or gate is not None:
        if longest_kv is not None:
            longest = longest_kv
        else:
            seq = forward_batch.seq_lens_cpu
            if not isinstance(seq, torch.Tensor) or seq.numel() == 0 or seq.dim() != 1:
                return "kv_bound", plan
            longest = max(seq.tolist())
        if (bound is not None and longest > bound) or (
            gate is not None and longest > gate
        ):
            return "kv_bound", plan
    return None, plan


def row_plan_memo_counts() -> tuple:
    """(hits, misses) of the device-row plan memo so far, all backends."""
    s = _ROW_PLAN_MEMO_STATS
    return s["hit"], s["miss"]


def row_plan(backend, row_key: tuple) -> Optional[_RowPlan]:
    """``backend``'s kept plan for ``row_key``, or None; read only."""
    memo = backend.__dict__.get("_row_plan_memo")
    return None if memo is None else memo.get(row_key)


class _LeanRowFields(NamedTuple):
    """The batch fields _row_plan_stale and _row_plan_servable read."""

    seq_lens_cpu: Optional[torch.Tensor]
    positions: Optional[torch.Tensor]


def lean_row_plan(
    backend,
    *,
    row_key: tuple,
    slots: tuple,
    seq_lens_cpu: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    allow_new_tables: bool = False,
    longest_kv: Optional[int] = None,
) -> Tuple[Optional[str], Optional[_RowPlan]]:
    """SGLANG_TPU_DSV41_LEAN_VERIFY: (why not, None) or (None, the plan) that a
    verify forward's _row_plan_metadata would serve from on the slot tables
    slot_metadata.prepare left on ``backend``: the same staleness and servable
    checks on the batch's host KV lengths and positions; nothing is built or
    kept."""
    plan = row_plan(backend, row_key)
    if plan is None:
        return "row_plan", None
    fields = _LeanRowFields(seq_lens_cpu, positions)
    why, plan = _row_plan_stale(
        plan,
        fields,
        backend._slot_tables,
        backend.token_to_kv_pool.swa_valid_from,
        slots,
        allow_new_tables=allow_new_tables,
        longest_kv=longest_kv,
    )
    if why is None and positions is not None and not _row_plan_servable(plan, fields):
        why = "unwarmed"
    return (why, None) if why is not None else (None, plan)


def lean_skip_metadata(
    backend, *, row_key: tuple, plan: _RowPlan, dp_rows_uniform: bool
) -> None:
    """What a verify forward's init_forward_metadata leaves on ``backend`` after a
    row-plan hit besides its metadata object (lean_row_plan's plan): the plan kept
    as most recent, the prepared slot tables taken, a row-field offer dropped and
    the per-forward fields reset."""
    backend.dp_rows_uniform = dp_rows_uniform
    backend.tail_source_kv_layer_id = None
    backend.final_hc_state = None
    backend.decoder_stop_layer = None
    backend._slot_tables = None
    memo = backend._row_plan_memo
    memo[row_key] = plan
    memo.move_to_end(row_key)
    backend.__dict__.pop("_row_fields_offer", None)


def _recorded_row_plan(
    sink: dict,
    slot_tables: SlotTables,
    swa: Optional[torch.Tensor],
    slots: tuple,
) -> Tuple[Optional[_RowPlan], str]:
    """The plan a full build recorded in ``sink``, if reusable, else (None, why)."""
    if not sink.get("compiled"):
        return None, "not_compiled"
    tables = sink["tables"]
    if tables is not slot_tables:
        return None, "tables_rebuilt"
    if not sink.get("layout_cached"):
        return None, "layout_uncached"
    buffers = sink["buffers"]
    return (
        _RowPlan(
            tables=tables,
            table_versions=_slot_table_versions(tables),
            layout=sink["layout"],
            buffers=buffers,
            buffer_versions=tuple(t._version for t in buffers),
            layout_str=sink["layout_str"],
            rows_key=sink["rows_key"],
            ratios=tuple(tables.index_pages),
            ring_gate_tokens=sink["ring_gate_tokens"],
            swa=swa,
            swa_version=0 if swa is None else swa._version,
            swa_values=_swa_slot_values(swa, slots),
        ),
        "",
    )


def _row_plan_servable(plan: _RowPlan, forward_batch: ForwardBatch) -> bool:
    """Whether the compiled row op may serve this forward with ``plan``: a device
    forward, and (after the startup freeze) a warmed specialization."""
    if not _compiled_rows_device(forward_batch):
        return False
    return not (_COMPILED_ROWS_STATE[0] and plan.rows_key not in _COMPILED_ROWS_WARM)


def _row_plan_run(
    plan: _RowPlan, forward_batch: ForwardBatch
) -> Optional[DSV41TPUForwardMetadata]:
    """The forward's metadata from ``plan``: the row op on its positions and cache
    slots, as _compiled_row_metadata calls it; None if the op may not serve it."""
    if _carried_step_start(forward_batch) is not None:
        host_input_mirror.release(forward_batch)
        return _deferred_rows_metadata(
            forward_batch, plan.tables, plan.ratios, plan.buffers, plan.layout_str
        )
    if _rows_in_trace(forward_batch):
        host_input_mirror.release(forward_batch)
        return _in_trace_rows_metadata(
            forward_batch, plan.tables, plan.ratios, plan.buffers, plan.layout_str
        )
    if not _row_plan_servable(plan, forward_batch):
        return None
    host_input_mirror.release(forward_batch)
    out = (_row_fields if _ROW_FIELDS_OWNER[0] is not None else _row_fields_op())(
        forward_batch.positions,
        forward_batch.out_cache_loc,
        plan.buffers,
        plan.layout_str,
    )
    return _compiled_rows_metadata(plan.tables, plan.ratios, out)


# =============================================================================
# Backend
# =============================================================================


_MAX_BLOCK_ROWS = 64


def _check_supported(config) -> None:
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    parallel = get_parallel()
    for name in ("pp_size", "attn_cp_size", "attn_dcp_size"):
        if getattr(parallel, name) != 1:
            raise NotImplementedError(f"DeepSeek-V4.1 TPU attention needs {name} == 1")
    spec = get_spec()
    algorithm = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    from sglang_tpu.models.deepseek_v41.attention_tp import check_attention_tp

    check_attention_tp(config, parallel, dspark=algorithm.is_dspark())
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
    if get_exec().features.enable_decoder_swa_bounded_replay:
        _check_decoder_replay(config)
    if set(config.compress_ratios) - {0, *LOW_RATIOS}:
        raise ValueError(
            "DeepSeek-V4.1 TPU attention serves ratios 0/1/2, got "
            f"{sorted(set(config.compress_ratios))}"
        )
    if int(config.sliding_window) != 128 or int(config.head_dim) != 512:
        raise ValueError("CSA2 requires sliding_window 128 and head_dim 512")
    _check_index_sources(config)


def _decoder_tail_sets(
    *,
    low_ratios,
    compress_ratios,
    num_hidden_layers,
    gather_groups,
    late,
    decoder_replay,
):
    """(decoder_low_ratios, gather_groups) for a decoder tail starting at ``late``
    (the model's late_layer_start: decoder_replay.decoder_tail_start)."""
    decoder_low_ratios = tuple(
        r for r in low_ratios if r in compress_ratios[late:num_hidden_layers]
    )
    if decoder_replay:
        # Decoder-replay tails gather per layer (_attend_main), so no gather
        # group may carry an encoder layer's gather into the decoder layers.
        gather_groups = {
            layer_id: (first, min(last, late - 1))
            for layer_id, (first, last) in gather_groups.items()
            if layer_id < late
        }
    return decoder_low_ratios, gather_groups


def _check_decoder_replay(config) -> None:
    """The decoder layers (past the last kv_source layer) may own no compressor,
    index keys or Engram: the decoder rows read only the sources' records. Under
    SGLANG_TPU_DSV41_TAIL_AT_SOURCE the tail starts at the last kv_source layer,
    whose records write_tail_source_kv writes for every row before the tail."""
    from sglang_tpu.models.deepseek_v41.decoder_replay import decoder_tail_start

    late = decoder_tail_start(config)
    source = max(config.kv_source_layer_ids)
    owners = [
        layer_id
        for layer_id in config.kv_source_layer_ids
        if layer_id >= late and layer_id != source
    ] + [
        layer_id
        for layer_id in (getattr(config, "engram_layer_ids", None) or ())
        if layer_id >= late
    ]
    if owners or set(config.compress_ratios[late : config.num_hidden_layers]) - {0, 1}:
        raise ValueError(
            "decoder SWA bounded replay needs stateless decoder layers; "
            f"layers {owners} past {late - 1} own state"
        )
    candidate = getattr(config, "candidate_source_layer_id", -1)
    if candidate >= late and candidate != source:
        raise ValueError(
            f"the candidate source layer {candidate} is a decoder layer (>= {late})"
        )
    if late == source:
        _check_tail_source_publishes(config, source)


def _check_tail_source_publishes(config, source: int) -> None:
    """SGLANG_TPU_DSV41_TAIL_AT_SOURCE: the first tail layer selects and publishes
    on the tail rows, so enter_late_layer_tail carries no earlier selection or
    candidates in. That holds only while it is the candidate source and, for each
    decoder ratio, the latest index source at or before it."""
    candidate = getattr(config, "candidate_source_layer_id", -1)
    if candidate not in (-1, source):
        raise ValueError(
            f"SGLANG_TPU_DSV41_TAIL_AT_SOURCE needs the candidate source ({candidate}) "
            f"to be the first tail layer {source}"
        )
    ratios = config.compress_ratios
    index_sources = list(getattr(config, "index_source_layer_ids", None) or ())
    for ratio in sorted(set(ratios[source : config.num_hidden_layers]) - {0}):
        earlier = [i for i in index_sources if i <= source and ratios[i] == ratio]
        if not earlier or max(earlier) != source:
            raise ValueError(
                f"SGLANG_TPU_DSV41_TAIL_AT_SOURCE: ratio-{ratio} decoder layers would "
                f"read index source {max(earlier, default=None)}'s selection, which the tail does "
                f"not carry in (first tail layer {source})"
            )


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
    # Set by decoder_replay.clear_full_layout_head around the model forward.
    in_model_forward: bool = False

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__()
        # A new backend warms before it serves: compiled device rows reopen until
        # the next startup freeze (the warmed keys stay, as the op's cache does).
        _COMPILED_ROWS_STATE[0] = False
        model_config = model_runner.model_config
        config = model_config.hf_text_config
        _check_supported(config)
        self.model_runner = model_runner
        # Index K width per row (write_index_k reshapes keys to [-1, 128]).
        self.index_key_dim = int(getattr(config, "index_head_dim", 0))
        # build_forward_metadata reads the host copies the forwards record.
        from sglang_tpu.compilation import host_input_mirror

        host_input_mirror.register_consumer()
        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.request_window = self.token_to_kv_pool.request_window
        self.max_context_len = int(model_config.context_len)
        self.page_size = FULL_PAGE_TOKENS
        self.index_topk = int(config.index_topk)
        self.forward_metadata: Optional[DSV41TPUForwardMetadata] = None
        # Set by prepare_slot_tables, consumed by the next metadata build.
        self._slot_tables: Optional[SlotTables] = None
        # (forward mode, batch rows, token rows) -> an idle step's metadata inputs.
        self._idle_metadata_inputs: Dict[tuple, Dict[str, object]] = {}
        # The DSpark draft runs TARGET_VERIFY as one non-causal block per request.
        self.is_dspark_draft = (
            model_runner.is_draft_worker and model_runner.spec_algorithm.is_dspark()
        )
        # Any draft model's backend (metadata phase stamps keep its rows apart).
        self.is_draft_worker = bool(model_runner.is_draft_worker)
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
        # (candidate blocks, block size) every consumer layer's indexer reads.
        self.candidate_shape = (
            getattr(config, "candidate_topk_blocks", 0),
            max(1, getattr(config, "candidate_block_size", 1)),
        )
        # layer_id -> (group's first layer, group's last layer) of main-KV gathers,
        # for every forward but a decoder-replay extend (gather_groups_for).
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
        from sglang.srt.runtime_context import get_exec

        # Decoder SWA bounded replay (decoder_replay.py): target extends only.
        self.decoder_replay = (
            get_exec().features.enable_decoder_swa_bounded_replay
            and not self.is_dspark_draft
        )
        from sglang_tpu.models.deepseek_v41.decoder_replay import decoder_tail_start

        # First decoder-tail layer, as the model's late_layer_start. The split
        # groups serve every forward, or with GATHER_GROUPS_PER_FORWARD only
        # decoder-replay extends (gather_groups_for).
        self.decoder_low_ratios, self.replay_gather_groups = _decoder_tail_sets(
            low_ratios=self.low_ratios,
            compress_ratios=config.compress_ratios,
            num_hidden_layers=config.num_hidden_layers,
            gather_groups=self.gather_groups,
            late=decoder_tail_start(config),
            decoder_replay=self.decoder_replay,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import mega_v4_bitwise_flag

        self.gather_groups_per_forward = bool(
            mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD)
        )
        # layer_id -> fp32 [cos | sin] table; forward only sees the RadixAttention.
        # Attention layer id -> the module owning that layer's freqs_cis buffer.
        # The table is read through the owner at call time, so the direct tracer
        # sees the buffer it lifted, not a tensor captured at init.
        self.rope_owners: Dict[int, torch.nn.Module] = {}
        # SGLANG_TPU_DSV41_SHARED_ROPE_ROWS, read once; its ops register here, before
        # any trace.
        self._shared_rope_rows_on = _shared_rope_rows_enabled()
        self._verify_rope_dedup_on = _verify_rope_dedup_enabled()
        self._verify_meta_prep_fused_on = _verify_meta_prep_fused_enabled()
        self.csa2_ops, self.indexer_ops = self._register_ops(
            self._shared_rope_rows_on or self._verify_rope_dedup_on
        )
        # The TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT), read once: the per-call
        # local-heads checks stay plain attributes.
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
        from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

        self._attn_tp8 = dsv41_tp8_layout_enabled()
        self.qb_rope_op = (
            register_qb_rope_op()
            if torch.device(self.device).type == "tpu"
            and get_pallas_tpu_device_kind() == "TPU7x"
            else None
        )
        # The per-rank op with the resident head (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD).
        self.qb_rope_head_op = (
            register_qb_rope_head_op() if self.qb_rope_op is not None else None
        )
        # Their SGLANG_TPU_DSV41_SHARED_ROPE_ROWS variants on the shared rows.
        shared = self._shared_rope_rows_on and self.qb_rope_op is not None
        self.qb_rope_rows_op = register_qb_rope_op(from_rows=True) if shared else None
        self.qb_rope_head_rows_op = (
            register_qb_rope_head_op(from_rows=True) if shared else None
        )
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
        image-token torch.where in each Engram gate is the identity.

        The vision tower, MoE correction bias and hasher read vision_n_layers at
        construction, already done; the forward reads it, and each Engram layer
        its image_token_id, only for that where, whose fused select has no valid
        TPU window ("Cannot find a valid window").
        """
        model = model_runner.model
        if model is None or model_runner.model_config.is_multimodal:
            return
        config = model.model.config
        if config.vision_n_layers > 0:
            config.vision_n_layers = 0
        for layer in model.model.layers:
            if layer.engram is not None:
                layer.engram.image_token_id = None

    @staticmethod
    def _register_ops(shared_rope_rows: bool = False):
        # Registration must precede torch.compile tracing.
        from sglang_tpu.dsv4.dsv4_attention_backend import (
            _register_rope_op,
            _register_rope_rows_op,
        )
        from sglang_tpu.models.deepseek_v41.ops import csa2, indexer

        _register_rope_op()  # apply_rope's Pallas RoPE op
        csa2.register_csa2_ops()
        if shared_rope_rows:
            _register_rope_rows_op()
            csa2.register_shared_rope_rows_ops()
        indexer.register_indexer_ops()
        from sglang_tpu.models.deepseek_v41.qa_chain_op import register_boundary_qa_op

        register_boundary_qa_op()
        return csa2, indexer

    def _prewarm_model_caches(self) -> None:
        """Convert complex freqs_cis to lane-packed [cos | sin] tables outside any
        trace and record each attention layer's table owner by layer id."""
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
        # Attention TP: the per-rank sink slices as buffers, before the direct
        # tracer discovers the model's inputs (a no-op off the TP8 layout).
        from sglang_tpu.models.deepseek_v41.attention_tp import bind_local_attn_sinks

        bind_local_attn_sinks(model)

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

    def prepare_slot_tables(
        self,
        req_pool_indices: torch.Tensor,
        *,
        reuse: bool = False,
        kv_len_bound: Optional[int] = None,
    ) -> None:
        """Build the next forward's slot tables now, ahead of its rows.

        ``reuse``: keep tables already held for the same slots (built earlier in
        the same step); the page table may have grown since an older build."""
        if in_idle_step():
            # An idle step's metadata is reused or built whole (init_forward_metadata).
            return
        req_pool_indices = req_pool_indices.to(torch.int64)
        held = self._slot_tables
        if (
            reuse
            and held is not None
            and torch.equal(held.req_pool_indices, req_pool_indices)
            and (
                held.bound_tokens is None
                or (kv_len_bound is not None and kv_len_bound <= held.bound_tokens)
            )
        ):
            return
        cache = getattr(self, "_slot_table_cache", None)
        if cache is None:
            # Per backend: the draft's and the target's forwards keep their own.
            cache = self._slot_table_cache = collections.OrderedDict()
        self._slot_tables = _cached_slot_tables(
            cache,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            full_to_swa_index_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
            request_window=self.request_window,
            swa_ring_valid_from=self.token_to_kv_pool.swa_valid_from,
            max_context_len=self.max_context_len,
            low_ratios=self.low_ratios,
            device=self.device,
            kv_len_bound=kv_len_bound,
        )

    @contextlib.contextmanager
    def bind_forward_metadata(self, metadata, forward_mode: ForwardMode):
        """The base binding; a verify carrying its Engram stage inputs
        (SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY) has them hashed here, inside
        the verify forward's trace, into the staged words its layers read."""
        with super().bind_forward_metadata(metadata, forward_mode):
            rows = getattr(metadata, "rows_in_trace", None)
            if rows is not None:
                # STEP_START_IN_DRAFT: the verify's row fields, in its own program.
                from sglang_tpu.models.deepseek_v41.compile_policy import (
                    _log_traced_step_start,
                )

                _log_traced_step_start("verify", False, rows.layout)
                fused_done = (
                    self._try_fused_verify_prel01(metadata, rows)
                    if getattr(self, "_verify_meta_prep_fused_on", False)
                    else False
                )
                if not fused_done:
                    fill_row_fields(metadata, rows.expand(_row_fields_tensors))
                metadata.rows_in_trace = None
            if getattr(metadata, "engram", None) is None:
                yield
                return
            from sglang_tpu.models.deepseek_v41.engram_device_history import (
                expand_carried_stage,
            )

            with expand_carried_stage(metadata):
                yield

    def _try_fused_verify_prel01(self, metadata, rows) -> bool:
        """SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED: fuse verify row fields,
        closed-form ring SWA metadata, and (when ``_verify_rope_dedup_on`` and
        two unique lane-packed RoPE tables are bound) both RoPE tables' HBM
        gathers + inverse rotations into one TensorCore Pallas prologue call.

        Returns ``True`` when the fused prologue populated ``metadata``.
        Never skips any SWA write; sets exact ``swa_meta`` and ``swa_write_records``.
        """
        from sglang_tpu.dsv4.verify_prel01_prep import (
            can_use_meta_pallas,
            can_use_rope_pallas,
            torch_verify_meta_and_rope_prep,
            torch_verify_meta_prep,
        )

        ring_columns, ratios, specs = _parse_layout(rows.layout)
        if ring_columns <= 0 or len(ratios) != len(metadata.low_ratio):
            return False
        dev = {
            name: rows.buffers[bi].reshape(-1)[offset : offset + numel].view(shape)
            for name, bi, offset, numel, shape in specs
        }
        if not {
            "host_rows",
            "req_pool_indices",
            "query_start_loc",
            "swa_minimum",
        } <= set(dev):
            return False
        positions = rows.positions.to(torch.int32, copy=True)
        out_cache_loc = rows.out_cache_loc.to(torch.int32, copy=True)
        tokens = int(positions.shape[0])
        requests = int(dev["req_pool_indices"].shape[0])
        if not can_use_meta_pallas(tokens, requests, ring_columns, ratios):
            return False

        tables = (
            self._unique_lane_rope_tables()
            if getattr(self, "_verify_rope_dedup_on", False)
            else []
        )
        query_start_loc = dev["query_start_loc"].clone()
        swa_minimum = dev["swa_minimum"].clone()
        if (
            len(tables) == 2
            and can_use_rope_pallas(tables[0], tokens)
            and can_use_rope_pallas(tables[1], tokens)
        ):
            meta_out, r0, rc = torch_verify_meta_and_rope_prep(
                positions,
                out_cache_loc,
                dev["host_rows"],
                dev["req_pool_indices"],
                query_start_loc,
                swa_minimum,
                tables[0],
                tables[1],
                ring_columns=ring_columns,
                ratios=ratios,
                non_causal=self.is_dspark_draft,
            )
            (
                token_rows,
                token_req_pool,
                valid,
                low,
                swa_meta,
                swa_bounds,
                swa_recs,
            ) = meta_out
            self._store_rope_bundle(metadata, tables[0], r0)
            self._store_rope_bundle(metadata, tables[1], rc)
        else:
            (
                token_rows,
                token_req_pool,
                valid,
                low,
                swa_meta,
                swa_bounds,
                swa_recs,
            ) = torch_verify_meta_prep(
                positions,
                out_cache_loc,
                dev["host_rows"],
                dev["req_pool_indices"],
                query_start_loc,
                swa_minimum,
                ring_columns=ring_columns,
                ratios=ratios,
                non_causal=self.is_dspark_draft,
            )
        fill_row_fields(
            metadata,
            (
                positions,
                token_rows,
                token_req_pool,
                valid,
                valid.clone(),
                out_cache_loc,
                None,
                low,
                query_start_loc,
                swa_minimum,
            ),
        )
        metadata.swa_meta = swa_meta
        metadata.swa_bounds = swa_bounds if self.is_dspark_draft else None
        metadata.swa_write_records = swa_recs
        return True

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._init_forward_metadata(forward_batch)

    def _init_forward_metadata(self, forward_batch: ForwardBatch) -> bool:
        """init_forward_metadata's body."""
        from sglang_tpu.models.deepseek_v41.output_projection import dp_rows_uniform

        # Chip-pair ops (SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT) run only when every
        # rank has this forward's row count, decided from rank-global info.
        self.dp_rows_uniform = dp_rows_uniform(forward_batch)
        self.tail_source_kv_layer_id = None
        self.final_hc_state = None
        self.decoder_stop_layer = None
        slot_tables, self._slot_tables = self._slot_tables, None
        mode = forward_batch.forward_mode
        if in_idle_step() and (mode.is_target_verify() or mode.is_decode()):
            self.forward_metadata = self._idle_forward_metadata(forward_batch)
            return
        self.forward_metadata = self._build_forward_metadata(
            forward_batch, slot_tables=slot_tables
        )

    def _idle_forward_metadata(
        self, forward_batch: ForwardBatch
    ) -> DSV41TPUForwardMetadata:
        """An idle DP rank's all-padding rows (slot 0, length 0) give the same
        metadata at one shape every step: reuse its host-built input leaves in a
        fresh object, since layers fill per-forward scratch fields on it."""
        key = (
            forward_batch.forward_mode,
            int(forward_batch.batch_size),
            int(forward_batch.positions.shape[0]),
        )
        inputs = self._idle_metadata_inputs.get(key)
        if inputs is not None:
            host_input_mirror.release(forward_batch)
            return DSV41TPUForwardMetadata(**inputs)
        metadata = self._build_forward_metadata(forward_batch, slot_tables=None)
        # Only metadata that is complete when built is reused: row fields that a
        # later bind fills from rows_in_trace are not.
        if (
            metadata.tail is None
            and metadata.swa_window_plan is None
            and metadata.engram is None
            and getattr(metadata, "rows_in_trace", None) is None
        ):
            self._idle_metadata_inputs[key] = {
                name: getattr(metadata, name) for name in _METADATA_INPUT_FIELDS
            }
        return metadata

    def _build_forward_metadata(
        self, forward_batch: ForwardBatch, *, slot_tables: Optional[SlotTables]
    ) -> DSV41TPUForwardMetadata:
        # SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS, read on this backend's first
        # build (process configuration).
        on = self.__dict__.get("_row_fields_on")
        if on is None:
            on = self.__dict__["_row_fields_on"] = _step_start_row_fields()
        if on:
            return self._owned_build_forward_metadata(
                forward_batch, slot_tables=slot_tables
            )
        # The plain build, inline (as _build_forward_metadata_inner) so the
        # flag-off path makes no extra call.
        decoder_replay = self._uses_decoder_replay(forward_batch)
        return self._memo_forward_metadata(
            forward_batch, slot_tables=slot_tables, decoder_replay=decoder_replay
        )

    def _owned_build_forward_metadata(
        self, forward_batch: ForwardBatch, *, slot_tables: Optional[SlotTables]
    ) -> DSV41TPUForwardMetadata:
        """SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS: the build with this backend
        owning its row op calls (offers taken, served layouts recorded)."""
        prior, _ROW_FIELDS_OWNER[0] = _ROW_FIELDS_OWNER[0], self
        try:
            return self._build_forward_metadata_inner(
                forward_batch, slot_tables=slot_tables
            )
        finally:
            _ROW_FIELDS_OWNER[0] = prior
            # An offer this forward did not take is never taken later.
            self.__dict__.pop("_row_fields_offer", None)

    def _build_forward_metadata_inner(
        self, forward_batch: ForwardBatch, *, slot_tables: Optional[SlotTables]
    ) -> DSV41TPUForwardMetadata:
        decoder_replay = self._uses_decoder_replay(forward_batch)
        return self._memo_forward_metadata(
            forward_batch, slot_tables=slot_tables, decoder_replay=decoder_replay
        )

    def _full_forward_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        slot_tables: Optional[SlotTables],
        decoder_replay: bool,
        plan_sink: Optional[dict] = None,
    ) -> DSV41TPUForwardMetadata:
        return build_forward_metadata(
            forward_batch,
            req_to_token=self.req_to_token,
            full_to_swa_index_mapping=self.token_to_kv_pool.full_to_swa_index_mapping,
            request_window=self.request_window,
            swa_ring_valid_from=self.token_to_kv_pool.swa_valid_from,
            max_context_len=self.max_context_len,
            low_ratios=self.low_ratios,
            device=self.device,
            decoder_replay=decoder_replay,
            decoder_low_ratios=self.decoder_low_ratios,
            slot_tables=slot_tables,
            plan_sink=plan_sink,
        )

    def _memo_forward_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        slot_tables: Optional[SlotTables],
        decoder_replay: bool,
    ) -> DSV41TPUForwardMetadata:
        """The device-row plan memo: a spec draft / verify forward's metadata
        from this backend's plan for its slots and bucket when every input the plan
        was decided from repeats, else the full build (recording its plan).

        Why reuse is exact: the full build up to the row op is a function of the
        memo key (mode, bucket rows, real rows, width, host slots, the batch
        tensors' shapes / dtypes / devices, the switches), the prebuilt slot
        tables (the same object: the slot-table cache returns a new one whenever the
        slots, page starts or gathered width change), the pool's ring floors of
        these slots (identity, _version, values) and the KV-length bound (checked
        here per forward against the tables' bound and the ring gate); the plan's
        uploads are only read (their _version is checked). Positions and cache
        slots go through the same row op call with the same layout inputs.

        A batch of SGLANG_TPU_DSV41_DRAFT_FB_MEMO or _VERIFY_FB_MEMO hands its
        recorded key (a hit) or has the key recorded (draft_fb_memo.planned)."""
        fb_memo = forward_batch.__dict__.pop(draft_fb_memo.MARK, None)
        hit = None if fb_memo is None else draft_fb_memo.row_plan_key(fb_memo)
        if hit is None:
            key, slots, why = _row_plan_key(forward_batch, slot_tables, decoder_replay)
        else:
            key, slots, why = hit
        metadata = self._row_plan_metadata(
            forward_batch,
            key=key,
            slots=slots,
            why=why,
            slot_tables=slot_tables,
            decoder_replay=decoder_replay,
        )
        if fb_memo is not None:
            draft_fb_memo.planned(
                fb_memo,
                plans=self._row_plan_memo,
                key=key,
                slots=slots,
                slot_tables=slot_tables,
            )
        return metadata

    def _row_plan_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        key: Optional[tuple],
        slots: Optional[tuple],
        why: str,
        slot_tables: Optional[SlotTables],
        decoder_replay: bool,
    ) -> DSV41TPUForwardMetadata:
        memo = self.__dict__.get("_row_plan_memo")
        if memo is None:
            memo = self._row_plan_memo = collections.OrderedDict()
        stats = _ROW_PLAN_MEMO_STATS
        if key is None:
            stats["bypass"] += 1
            return self._full_forward_metadata(
                forward_batch, slot_tables=slot_tables, decoder_replay=decoder_replay
            )
        swa = self.token_to_kv_pool.swa_valid_from
        plan = memo.get(key)
        if plan is None:
            why = "first"
        else:
            why, plan = _row_plan_stale(plan, forward_batch, slot_tables, swa, slots)
            if why is None and not _row_plan_servable(plan, forward_batch):
                # The full build then takes (and logs) the traced path.
                why = "unwarmed"
            if why is None:
                metadata = _row_plan_run(plan, forward_batch)
                if metadata is not None:
                    memo[key] = plan
                    memo.move_to_end(key)
                    stats["hit"] += 1
                    _log_row_plan_memo(True, "hit")
                    return metadata
                why = "unwarmed"
            del memo[key]
        sink: dict = {}
        metadata = self._full_forward_metadata(
            forward_batch,
            slot_tables=slot_tables,
            decoder_replay=decoder_replay,
            plan_sink=sink,
        )
        fresh, not_kept = _recorded_row_plan(sink, slot_tables, swa, slots)
        if fresh is not None:
            memo[key] = fresh
            if len(memo) > _ROW_PLAN_MEMO_CAPACITY:
                memo.popitem(last=False)
        else:
            why = f"{why}+{not_kept}"
        stats["miss"] += 1
        _log_row_plan_memo(False, why)
        return metadata

    def scheduled_decoder_rows(self, batch, *, folds: bool) -> int:
        """This rank's MLP-sync decoder row count (core dp_attn asks a backend
        with ``decoder_replay``)."""
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            scheduled_decoder_rows,
        )

        return scheduled_decoder_rows(batch, folds=folds)

    def gather_groups_for(
        self, metadata: DSV41TPUForwardMetadata
    ) -> Dict[int, Tuple[int, int]]:
        """The main-KV gather groups of ``metadata``'s forward: the split groups
        (split at the decoder tail start), or with GATHER_GROUPS_PER_FORWARD the
        split groups for a decoder-replay extend and the full groups for every
        other forward (verify, decode), whose layers past the tail start run on the
        same rows."""
        if not getattr(self, "gather_groups_per_forward", False):
            return self.replay_gather_groups
        # Only a decoder-replay build sets tail_rows (0 for bucket 0); it is static
        # pytree aux data, so a traced forward picks the same map as its build.
        if metadata.tail_rows is not None:
            return self.replay_gather_groups
        return self.gather_groups

    def _uses_decoder_replay(self, forward_batch: ForwardBatch) -> bool:
        # MIXED (prefill + decode rows) is not served (validated at startup).
        return (
            self.decoder_replay
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and not getattr(forward_batch, "encoder_swa_replay", False)
        )

    # ------------------------------------------------------------------ #
    # Decoder SWA bounded replay (core late-layer tail interface)
    # ------------------------------------------------------------------ #

    # Set by decoder_replay.scatter_dspark_capture for the causal-LM head of the
    # same forward: the rows are back in the full layout.
    head_full_layout: Optional[ForwardBatch] = None

    # The forward whose decoder rows the model is on (DecoderTail.rows re-gathers
    # the DP-wide ids of those rows with it).
    tail_forward_batch: Optional[ForwardBatch] = None
    # The decoder rows' metadata while the model is on them.
    _decoder_tail: Optional[DSV41TPUForwardMetadata] = None
    # SGLANG_TPU_DSV41_TAIL_AT_SOURCE: the layer write_tail_source_kv wrote for
    # every row; its tail pass skips its compressor. Reset per forward.
    tail_source_kv_layer_id: Optional[int] = None
    # TAIL_AT_SOURCE bucket-0 fast path: the slot decoder_replay arms around its
    # truncated layer loop for the final HcState (record_final_hc_state).
    final_hc_state: Optional[list] = None
    # Bucket-0 fast path: the layer the truncated loop stops before; the last
    # boundary's gates for that layer's attention are never read.
    decoder_stop_layer: Optional[int] = None

    @property
    def skips_decoder(self) -> bool:
        """No DP rank keeps a decoder row in this forward (bucket 0)."""
        metadata = self.forward_metadata
        return metadata is not None and metadata.tail_rows == 0

    @property
    def tail_forward_metadata(self) -> Optional[TailView]:
        """Core's model reads ``.late_layer_tail`` during the forward. After it,
        TpModelWorker's encoder-replay fold drop reads ``None`` as no compact
        tail: every row is back in the full layout before the head."""
        if not self.in_model_forward:
            return None
        if self.head_full_layout is not None:
            from sglang_tpu.models.deepseek_v41.decoder_replay import FullLayoutTail

            return TailView(late_layer_tail=FullLayoutTail(self.head_full_layout))
        metadata = self.forward_metadata
        if metadata is None or metadata.tail is None:
            return TailView(late_layer_tail=None)
        return TailView(
            late_layer_tail=DecoderTail(
                gather=metadata.tail_gather,
                positions=metadata.tail.positions,
                num_tokens=metadata.positions.shape[0],
                backend=self,
                inverse=metadata.tail_inverse,
            )
        )

    def enter_late_layer_tail(self, forward_batch: ForwardBatch) -> tuple:
        """Switch the decoder layers onto the decoder rows' metadata, carrying the
        candidate source's selection and candidates to those rows."""
        from sglang.srt.layers import dp_attention
        from sglang.srt.layers.dp_attention import (
            get_dp_global_num_tokens,
            get_global_dp_buffer_len,
            get_local_dp_buffer_len,
            is_dp_attention_enabled,
            set_dp_buffer_len,
        )

        full = self.forward_metadata
        tail = full.tail
        saved = (full, None)
        self.tail_forward_batch = forward_batch
        gather = full.tail_gather.to(torch.int64)
        keep = tail.valid[:, None]
        if getattr(self, "tail_source_kv_layer_id", None) is None:
            for ratio, selected in full.selected.items():
                if ratio in self.decoder_low_ratios:
                    tail.selected[ratio] = torch.where(
                        keep, selected.index_select(0, gather), -1
                    )
            if full.candidates is not None:
                tail.candidates = torch.where(
                    keep, full.candidates.index_select(0, gather), -1
                )
        # Else (TAIL_AT_SOURCE) the candidate and index source is the first tail
        # layer: it selects on the tail rows and publishes the candidates there,
        # over the index K write_tail_source_kv wrote for every row.
        self.forward_metadata = tail
        self._decoder_tail = tail
        if is_dp_attention_enabled():
            rows = int(gather.shape[0])
            from sglang.srt.runtime_context import get_parallel

            dp_size = get_parallel().attn_dp_size
            saved = (
                full,
                (
                    # The DP gather sizes as published for the whole forward,
                    # restored exactly on exit (padded counts, padding mode and
                    # the device counts included).
                    (
                        get_global_dp_buffer_len(),
                        get_local_dp_buffer_len(),
                        dp_attention.is_dp_max_padding(),
                        get_dp_global_num_tokens(),
                        dp_attention._DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
                    ),
                    forward_batch.global_num_tokens_cpu,
                    forward_batch.global_num_tokens_gpu,
                    forward_batch.global_dp_buffer_len,
                ),
            )
            counts = [rows] * dp_size
            # Fused EP masks MoE padding rows by num_token_non_padded (this
            # rank's real rows at the head of its hidden states). The tail
            # keeps its real rows first (plan_tail_rows), so its count is the
            # number of valid tail rows; restored on exit.
            saved_non_padded = getattr(forward_batch, "num_token_non_padded", None)
            if saved_non_padded is not None and _fused_ep_enabled():
                forward_batch.num_token_non_padded = (
                    tail.valid.sum()
                    .to(saved_non_padded.dtype)
                    .reshape(saved_non_padded.shape)
                )
            saved = (saved[0], saved[1] + (saved_non_padded,))
            forward_batch.global_num_tokens_cpu = counts
            forward_batch.global_num_tokens_gpu = torch.full(
                (dp_size,), rows, dtype=torch.int64, device=gather.device
            )
            forward_batch.global_dp_buffer_len = rows * dp_size
            forward_batch.dp_local_start_pos = None
            forward_batch.dp_local_num_tokens = None
            set_dp_buffer_len(
                rows * dp_size,
                rows,
                True,
                counts,
                forward_batch.global_num_tokens_gpu,
            )
        return saved

    def exit_late_layer_tail(self, saved: tuple, forward_batch: ForwardBatch) -> None:
        from sglang.srt.layers.dp_attention import set_dp_buffer_len

        full, dp = saved
        self.forward_metadata = full
        self._decoder_tail = None
        self.tail_forward_batch = None
        self.tail_source_kv_layer_id = None
        if dp is None:
            return
        published, counts, counts_gpu, buffer_len, non_padded = dp
        if non_padded is not None:
            forward_batch.num_token_non_padded = non_padded
        forward_batch.global_num_tokens_cpu = counts
        forward_batch.global_num_tokens_gpu = counts_gpu
        forward_batch.global_dp_buffer_len = buffer_len
        forward_batch.dp_local_start_pos = None
        forward_batch.dp_local_num_tokens = None
        set_dp_buffer_len(*published)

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
        # G-B-lite: the mHC boundary already ran this layer's wqkv_a and norms.
        precomputed = take_precomputed(x_linear, with_rope=True)
        kv_roped = False
        if precomputed is not None:
            q_lora, kv, kv_roped = precomputed
        else:
            q_lora = layer.q_norm(q_lora)
        table = rope_table(layer.freqs_cis)
        # SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the model's positions are the
        # forward's (metadata.positions, built from them; the decoder tail's are
        # the tail metadata's own), so q and kv take the forward's shared rows.
        shared_rows = None
        if getattr(self, "_shared_rope_rows_on", False) and q_lora.device.type == "tpu":
            metadata = getattr(self, "forward_metadata", None)
            if metadata is not None and tuple(positions.shape) == tuple(
                metadata.positions.shape
            ):
                shared_rows = self._shared_rope_rows(table, metadata)
        if (
            self.qb_rope_op is not None
            and q_lora.device.type == "tpu"
            and supports_qb_rope(layer, q_lora, positions, table)
        ):
            from sglang_tpu.models.deepseek_v41 import qb_rope_head, qb_rope_pair

            positions32 = positions.to(torch.int32)
            q = qb_rope_pair.maybe_project(
                layer,
                q_lora,
                layer.wq_b.weight,
                layer.wq_b.weight_scale,
                positions32,
                table,
                getattr(self, "dp_rows_uniform", False),
                **({} if shared_rows is None else {"rope_rows": shared_rows}),
            )
            head = getattr(layer, qb_rope_head.HEAD_ATTR, None)
            rows_op = getattr(self, "qb_rope_rows_op", None)
            head_rows_op = getattr(self, "qb_rope_head_rows_op", None)
            if q is None and head is not None and self.qb_rope_head_op is not None:
                if shared_rows is not None and head_rows_op is not None:
                    q = head_rows_op(
                        q_lora,
                        layer.wq_b.weight,
                        layer.wq_b.weight_scale,
                        shared_rows,
                        head,
                    )
                else:
                    q = self.qb_rope_head_op(
                        q_lora,
                        layer.wq_b.weight,
                        layer.wq_b.weight_scale,
                        positions32,
                        table,
                        head,
                    )
            if q is None:
                if shared_rows is not None and rows_op is not None:
                    q = rows_op(
                        q_lora, layer.wq_b.weight, layer.wq_b.weight_scale, shared_rows
                    )
                else:
                    q = self.qb_rope_op(
                        q_lora,
                        layer.wq_b.weight,
                        layer.wq_b.weight_scale,
                        positions32,
                        table,
                    )
        else:
            from sglang_tpu.models.deepseek_v41.main_q_fence import main_q_input

            q, _ = layer.wq_b(main_q_input(layer, q_lora))
            q = _backend_rope(
                self,
                q.view(-1, layer.n_local_heads, layer.head_dim),
                positions,
                table,
                shared_rows,
            )
        if precomputed is None:
            if qkv_a is not None:
                kv = qkv_a[..., layer.q_lora_rank :]
            else:
                kv, _ = layer.wkv(x_linear)
            kv = layer.kv_norm(kv)
        if not kv_roped:
            kv = _backend_rope(self, kv, positions, layer.freqs_cis, shared_rows)
        if getattr(self, "_attn_tp8", False):
            check_local_heads(q.shape[1], layer.n_local_heads, "prepare_mqa_qkv")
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
        if layer.layer_id == getattr(self, "tail_source_kv_layer_id", None):
            # write_tail_source_kv already wrote this layer's main KV and index K
            # (both in the compressor) for every row; the tail pass only selects.
            run_compressor = False
        if forward_batch.forward_mode.is_idle() or not x.shape[0]:
            return
        metadata = self.get_or_create_metadata(forward_batch)
        assert x.shape[0] == metadata.positions.shape[0], (
            f"{x.shape[0]} rows, metadata for {metadata.positions.shape[0]}"
        )
        early_publish = None
        if run_compressor and layer.compressor is not None:
            early_publish = self._compress_and_publish(
                layer=layer,
                x=x,
                metadata=metadata,
                defer_scale_copy=bool(run_indexer and layer.indexer is not None),
            )
        if run_indexer and layer.indexer is not None:
            self._select(
                layer=layer,
                x=x,
                q_lora=q_lora,
                metadata=metadata,
                early_publish=early_publish,
            )

    def write_tail_source_kv(
        self, *, layer, x, positions, forward_batch: ForwardBatch
    ) -> None:
        """SGLANG_TPU_DSV41_TAIL_AT_SOURCE: write the last kv_source layer's
        compressed main KV and index K for every row, before enter_late_layer_tail
        (core calls it there; the bucket-0 fast path in decoder_replay too). No
        selection or attention: the layer's own tail pass selects on the tail rows
        and skips its compressor, also on a rank with no rows to write."""
        if x.shape[0] > 0:
            self.forward_low_ratio_sources(
                layer=layer,
                x=x,
                q_lora=None,
                positions=positions,
                forward_batch=forward_batch,
                run_indexer=False,
            )
        self.tail_source_kv_layer_id = layer.layer_id

    def _compress_and_publish(
        self, *, layer, x, metadata, defer_scale_copy: bool = False
    ):
        """Core _low_ratio_compress_torch + _low_ratio_write_group, publishing
        through the CSA2 and indexer ops."""
        from sglang_tpu.models.deepseek_v41 import early_csa2_publish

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

        comp_rope_rows = (
            self._shared_rope_rows_even(rope_table(layer.freqs_cis), metadata)
            if ratio == 2 and getattr(self, "_verify_rope_dedup_on", False)
            else None
        )
        early = defer_scale_copy and early_csa2_publish.applies(
            layer, int(x.shape[0])
        )
        early_publish = None
        if early:
            latent_roped = _backend_rope(
                self, latent, group_pos, layer.freqs_cis, comp_rope_rows
            )
            words, scales = pool.get_main_kv(layer.layer_id)
            new_words, new_scales = self.csa2_ops.publish_main(
                words, scales, records, latent_roped
            )
            words.copy_(new_words)
            early_publish = (scales, new_scales)

        # Index keys come from the pre-RoPE latent.
        indexer = layer.indexer
        if indexer is not None and indexer.owns_k:
            keys = _backend_rope(
                self,
                indexer.k_norm(indexer.wk(latent)),
                group_pos,
                layer.freqs_cis,
                comp_rope_rows,
            )
            index_k = pool.get_index_k(layer.layer_id)
            index_k.copy_(
                self.indexer_ops.write_index_k(
                    index_k, records, keys, pool.index_k_layout(layer.layer_id)
                )
            )
            # Candidate K gathered before this write is stale.
            metadata.prepared_candidates.pop(pool.index_source(layer.layer_id), None)

        if early:
            return early_publish

        latent = _backend_rope(self, latent, group_pos, layer.freqs_cis, comp_rope_rows)
        words, scales = pool.get_main_kv(layer.layer_id)
        new_words, new_scales = self.csa2_ops.publish_main(
            words, scales, records, latent
        )
        words.copy_(new_words)
        scales.copy_(new_scales)
        return None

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

        read_pos = (pos - 1).masked_fill(pad, -1)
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
        buffer = state.kv_score_buffer.kv_score
        values = torch.cat([kv, score], dim=-1)
        buffer.copy_(self.csa2_ops.write_rows(buffer, slots, values, carried.kv_score))
        return partner_kv, partner_score

    def _select(
        self, *, layer, x, q_lora, metadata, early_publish=None
    ) -> None:
        """Indexer query (core wq_b, head weights; RoPE on the last 64 dims), then
        the FP8 top-k over the layer's source index keys."""
        pool = self.token_to_kv_pool
        indexer = layer.indexer
        ratio = layer.compress_ratio
        low = metadata.low_ratio[ratio]
        num_tokens = x.shape[0]
        q, _ = indexer.wq_b(q_lora)
        q = q.view(num_tokens, indexer.n_heads, indexer.index_head_dim)
        q = _backend_rope(self, q, metadata.positions, layer.freqs_cis)
        weights = indexer.head_weights_raw(x).float() * indexer.head_weight_scale
        if early_publish is not None:
            from sglang_tpu.models.deepseek_v41 import early_csa2_publish

            scales, new_scales = early_publish
            q, new_scales = early_csa2_publish.fence(q, new_scales)
            scales.copy_(new_scales)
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
        width = low.index_pages.shape[1] * pool.index_k_layout(layer.layer_id)[3]
        if consume and self.indexer_ops.uses_prepared_candidates(
            count=candidates.shape[1], block_size=block_size, width=width
        ):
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
        elif publish and (pending := publish_defer.take()) is not None:
            selected, blocks = self._select_deferred(
                pending,
                layer=layer,
                q=q,
                weights=weights,
                candidates=candidates,
                metadata=metadata,
                block_size=block_size,
                width=width,
            )
        else:
            selected, blocks = self.indexer_ops.select(
                q,
                weights,
                pool.get_index_k(layer.layer_id),
                low.index_pages,
                metadata.token_rows,
                low.lengths,
                candidates,
                pool.index_k_layout(layer.layer_id),
                topk=self.index_topk,
                block_size=block_size,
                publish=publish,
                consume=consume,
            )
        if publish:
            # None while a deferred publication waits for publish_defer.finish.
            metadata.candidates = blocks
        if selected.shape[1] < self.selection_width:
            selected = F.pad(
                selected, (0, self.selection_width - selected.shape[1]), value=-1
            )
        metadata.selected[ratio] = selected

    def _select_deferred(
        self, pending, *, layer, q, weights, candidates, metadata, block_size, width
    ) -> tuple:
        """The candidate source's select with its publication top-k left to
        ``pending.finish`` (SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER): (selected, None),
        or (selected, published blocks) where this path published itself."""
        pool = self.token_to_kv_pool
        low = metadata.low_ratio[layer.compress_ratio]
        selected, blocks, block_scores, block_lengths = (
            self.indexer_ops.select_deferred(
                q,
                weights,
                pool.get_index_k(layer.layer_id),
                low.index_pages,
                metadata.token_rows,
                low.lengths,
                candidates,
                pool.index_k_layout(layer.layer_id),
                topk=self.index_topk,
                block_size=block_size,
            )
        )
        if block_scores.shape[1] == 0:
            pending.why = "path"
            return selected, blocks
        requests, lengths = metadata.token_rows, low.lengths
        rows, count = low.index_pages.shape[0], candidates.shape[1]

        def finish(fence):
            metadata.candidates = self.indexer_ops.publish_deferred(
                block_scores,
                block_lengths,
                requests,
                lengths,
                fence,
                rows=rows,
                width=width,
                topk=self.index_topk,
                block_size=block_size,
                count=count,
            )
            return metadata.candidates

        pending.finish = finish
        return selected, None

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
            # Deferred blocks: their metadata and gather after this layer's input.
            candidates = publish_defer.after(candidates, weights)
            prepared = self.indexer_ops.prepare_candidates(
                pool.get_index_k(layer.layer_id),
                low.index_pages,
                candidates,
                metadata.token_rows,
                pool.index_k_layout(layer.layer_id),
                block_size=block_size,
            )
            metadata.prepared_candidates[key] = prepared
        from sglang_tpu.envs import envs as tpu_envs

        fill = topk_fill.take()
        if (
            fill is not None
            and not tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL.get()
            and self.indexer_ops.fused_topk_reason(
                rows=q.shape[0],
                count=prepared[1].shape[1],
                block_size=block_size,
                width=width,
                topk=self.index_topk,
            )
            is None
        ):
            fill.refuse("fused_topk")
            fill = None
        if fill is not None:
            # The deferred SWA writer's pending calls, under this top-k's wait.
            selected = fill.run(
                lambda fence: self.indexer_ops.select_prepared_fenced(
                    q,
                    weights,
                    low.lengths,
                    prepared,
                    fence,
                    width=width,
                    topk=self.index_topk,
                    block_size=block_size,
                )
            )
        else:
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

    def _unique_lane_rope_tables(self) -> list[torch.Tensor]:
        """Distinct lane-packed FP32 RoPE tables owned by this backend, in layer-id order."""
        from sglang_tpu.dsv4.dsv4_memory_pool import ROPE_LANES

        seen: set[int] = set()
        tables: list[torch.Tensor] = []
        owners = getattr(self, "rope_owners", None) or {}
        for lid in sorted(owners):
            mod = owners[lid]
            freqs = getattr(mod, "freqs_cis", None)
            if freqs is None:
                continue
            tbl = rope_table(freqs)
            if tbl.dim() == 2 and tbl.shape[-1] == ROPE_LANES and id(tbl) not in seen:
                seen.add(id(tbl))
                tables.append(tbl)
        return tables

    @staticmethod
    def _store_rope_bundle(
        metadata: DSV41TPUForwardMetadata, table: torch.Tensor, bundle: tuple
    ) -> None:
        key = id(table)
        r_rows, r_even, r_pad, inv, inv_pad = bundle
        metadata.rope_rows[key] = r_rows
        metadata.rope_rows_even[key] = r_even
        metadata.rope_rows_padded[key] = r_pad
        metadata.inverse_rope[key] = inv
        metadata.inverse_rope_padded[key] = inv_pad

    def _ensure_verify_rope_bundle(
        self, table: torch.Tensor, metadata: Optional[DSV41TPUForwardMetadata]
    ) -> bool:
        """SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP: gather ``table`` (or both unique
        model RoPE tables together) once per verify forward into all 5 views."""
        from sglang_tpu.dsv4.dsv4_memory_pool import ROPE_LANES
        from sglang_tpu.dsv4.verify_prel01_prep import (
            VERIFY_PREP_MAX_TOKENS,
            torch_verify_rope_prep,
            torch_verify_rope_prep_pair,
        )

        if (
            not getattr(self, "_verify_rope_dedup_on", False)
            or metadata is None
            or table.dim() != 2
            or table.shape[-1] != ROPE_LANES
            or metadata.positions.shape[0] == 0
            or metadata.positions.shape[0] > VERIFY_PREP_MAX_TOKENS
        ):
            return False
        key = id(table)
        if key in metadata.rope_rows_padded:
            return True
        tables = self._unique_lane_rope_tables()
        if len(tables) == 2 and any(id(t) == key for t in tables):
            t0, tc = tables
            if id(t0) not in metadata.rope_rows_padded and id(tc) not in metadata.rope_rows_padded:
                b0, bc = torch_verify_rope_prep_pair(t0, tc, metadata.positions)
                self._store_rope_bundle(metadata, t0, b0)
                self._store_rope_bundle(metadata, tc, bc)
                return True
        bundle = torch_verify_rope_prep(table, metadata.positions)
        self._store_rope_bundle(metadata, table, bundle)
        return True

    def _shared_rope_rows_even(
        self, table: torch.Tensor, metadata: Optional[DSV41TPUForwardMetadata]
    ) -> Optional[torch.Tensor]:
        """SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP: ``cos_sin_rows(table, group_pos)``
        for ratio-2 ``group_pos = pos - (pos & 1)`` from the already-gathered
        lane-packed rows (zero extra HBM reads)."""
        if not self._ensure_verify_rope_bundle(table, metadata):
            return None
        return metadata.rope_rows_even.get(id(table))

    def _shared_rope_rows_padded(
        self, table: torch.Tensor, metadata: Optional[DSV41TPUForwardMetadata]
    ) -> Optional[torch.Tensor]:
        """SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP: ``[g, 64]`` FP32 cos/sin rows
        (rows >= T filled with position 0) for segment MK ``prepare_step``."""
        if not self._ensure_verify_rope_bundle(table, metadata):
            return None
        return metadata.rope_rows_padded.get(id(table))

    def _attention_cos_sin_padded(
        self, table: torch.Tensor, metadata: Optional[DSV41TPUForwardMetadata]
    ) -> Optional[torch.Tensor]:
        """SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP: ``[g, 2, 128]`` FP32 zero-padded
        inverse-RoPE rotation for segment MK ``prepare_step``."""
        if not self._ensure_verify_rope_bundle(table, metadata):
            return None
        return metadata.inverse_rope_padded.get(id(table))

    def _attention_cos_sin(
        self, table: torch.Tensor, metadata: DSV41TPUForwardMetadata
    ) -> torch.Tensor:
        """The attention ops' ``cos_sin``: the RoPE table's inverse rotation at
        this forward's positions, gathered once per table instead of in every
        op. Same values: the ops build exactly this from the table."""
        key = id(table)
        rows = metadata.inverse_rope.get(key)
        if rows is None:
            if getattr(self, "_verify_rope_dedup_on", False) and self._ensure_verify_rope_bundle(table, metadata):
                return metadata.inverse_rope[key]
            shared = (
                self._shared_rope_rows(table, metadata)
                if getattr(self, "_shared_rope_rows_on", False)
                else None
            )
            if shared is None:
                rows = self.csa2_ops.inverse_rope(table, metadata.positions)
            else:
                rows = self.csa2_ops.inverse_rope_rows(shared)
            metadata.inverse_rope[key] = rows
        return rows

    def _shared_rope_rows(
        self, table: torch.Tensor, metadata: Optional[DSV41TPUForwardMetadata]
    ) -> Optional[torch.Tensor]:
        """SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: ``cos_sin_rows(table,
        metadata.positions)`` ([T, 64] FP32), gathered once per forward metadata
        and lane-packed table, or None (flag off, no metadata, a plain table, or
        off TPU, or no rows). For a lane table every consumer gathers exactly these rows: the
        RoPE kernel's and qb_rope's ``cos_sin_rows`` clip to the table, as CSA2's
        ``_inverse_rope`` does. The caller passes rows only where its positions are
        the forward's positions."""
        from sglang_tpu.dsv4.dsv4_memory_pool import ROPE_LANES

        if (
            not (
                getattr(self, "_shared_rope_rows_on", False)
                or getattr(self, "_verify_rope_dedup_on", False)
            )
            or metadata is None
            or table.dim() != 2
            or table.shape[-1] != ROPE_LANES
            or table.device.type != "tpu"
            or metadata.positions.shape[0] == 0
        ):
            return None
        key = id(table)
        rows = metadata.rope_rows.get(key)
        if rows is None:
            if getattr(self, "_verify_rope_dedup_on", False) and self._ensure_verify_rope_bundle(table, metadata):
                _log_shared_rope_rows(int(metadata.positions.shape[0]), tuple(table.shape))
                return metadata.rope_rows[key]
            rows = self.csa2_ops.rope_rows(table, metadata.positions)
            metadata.rope_rows[key] = rows
            _log_shared_rope_rows(int(metadata.positions.shape[0]), tuple(table.shape))
        return rows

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

    def _publish_swa(self, metadata, swa, records, kv):
        """csa2 publish_swa; under SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN the records'
        sort and pairing are planned by the forward's first layer and reused. A
        fused sort + pack bucket keeps csa2 publish_swa (its sort-pack), unless
        SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS sends it to the planned SC pack."""
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            sc_pack_takes_bucket,
            swa_pack_tokens,
        )

        rows = int(records.shape[0])
        if not tpu_envs.SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN.get() or (
            rows in swa_pack_tokens() and not sc_pack_takes_bucket(rows)
        ):
            return self.csa2_ops.publish_swa(swa, records, kv)
        shape = tuple(swa.shape)
        if metadata.swa_publish_plan_shape != shape:
            metadata.swa_publish_plan = self.csa2_ops.swa_plan(swa, records)
            metadata.swa_publish_plan_shape = shape
        return self.csa2_ops.publish_swa_planned(swa, metadata.swa_publish_plan, kv)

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
        if getattr(self, "_attn_tp8", False):
            check_local_heads(q.shape[1], layer.tp_q_head_num, "CSA2 attention")
        metadata = self.get_or_create_metadata(forward_batch)
        pool = self.token_to_kv_pool
        layer_id = layer.layer_id
        self._swa_metadata(metadata)

        swa = pool.get_swa_pages(layer_id)
        kv = k.reshape(k.shape[0], -1).contiguous()
        records = metadata.swa_write_records
        plan = metadata.swa_window_plan
        if isinstance(plan, WindowPageMoves):
            # Ring history pages into the workspace, the chunk's rows, then the
            # pages of the chunk's last window back into the ring.
            _log_page_moves(records.shape[0], plan.history_src.shape[0])
            swa.copy_(
                self.csa2_ops.copy_swa_pages(swa, plan.history_src, plan.history_dst)
            )
            swa.copy_(self._publish_swa(metadata, swa, records, kv))
            swa.copy_(
                self.csa2_ops.copy_swa_pages(swa, plan.commit_src, plan.commit_dst)
            )
        else:
            if plan is not None:
                # One publish also copies ring history into the workspace pages
                # the chunk attends and the chunk's last window back into the ring.
                history = swa.reshape(-1, kv.shape[1])[plan.history_src]
                kv = torch.cat((kv, history, kv[plan.commit_token]))
                records = torch.cat((records, plan.history_dst, plan.commit_dst))
            swa.copy_(self._publish_swa(metadata, swa, records, kv))

        from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW

        row = getattr(layer, SINK_ROW, None)
        if attn_sink is None:
            sink = torch.zeros(q.shape[1], dtype=torch.float32, device=q.device)
        elif row is not None and row.shape[-1] == q.shape[1]:
            # SGLANG_TPU_DSV41_ATTN_SINK_ROW: the bound (1, heads) local sink.
            sink = row
        else:
            sink = attn_sink[: q.shape[1]].float().contiguous()
        cos_sin = self._attention_cos_sin(
            rope_table(self.rope_owners[layer_id].freqs_cis), metadata
        )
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
        from sglang_tpu.models.deepseek_v41.output_projection import (
            DEFER_ROW_MASK_ATTR,
        )

        if getattr(layer, DEFER_ROW_MASK_ATTR, False):
            # output_projection masks the padded rows after the projection.
            return out
        return out.masked_fill(~metadata.valid[:, None, None], 0)

    def _attend_main(
        self, *, q, swa, sink, cos_sin, layer, compress_ratio, metadata
    ) -> torch.Tensor:
        """Main-KV attention; a gather group's first layer gathers the selected
        records and keeps them for the group's later layers."""
        layer_id = layer.layer_id
        first, last = self.gather_groups_for(metadata).get(
            layer_id, (layer_id, layer_id)
        )
        # Decoder-replay tails take the extend tiling (ops.csa2.attention), which
        # keeps no gathered KV, so each tail layer gathers its own records.
        extend_tiling = metadata is self._decoder_tail
        if extend_tiling:
            first = last = layer_id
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
            extend_tiling=extend_tiling,
        )
        if not keep:
            return result
        out, gathered = result
        metadata.gathered_main[first] = gathered
        return out

    def gather_main_group(self, *, layer_id: int, compress_ratio: int, forward_batch):
        """``_attend_main``'s gather at its group's first layer ``layer_id``,
        without the attention, kept for the group's readers: the L2 verify
        megakernel (SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX) attends the index layer
        itself. Valid once its selection ran (forward_low_ratio_sources)."""
        metadata = self.get_or_create_metadata(forward_batch)
        if self.gather_groups_for(metadata).get(layer_id, (None,))[0] != layer_id:
            raise RuntimeError(f"layer {layer_id} does not lead a main-KV gather group")
        selected = metadata.selected.get(compress_ratio)
        if selected is None:
            raise RuntimeError(
                f"layer {layer_id} (ratio {compress_ratio}) gathers before its "
                "index source selected"
            )
        pool = self.token_to_kv_pool
        words, scales = pool.get_main_kv(layer_id)
        metadata.gathered_main[layer_id] = self.csa2_ops.gather_main(
            words,
            scales,
            selected,
            metadata.full_pages,
            metadata.query_start_loc,
            metadata.positions,
            pool.main_page_records(layer_id),
            compress_ratio,
        )


slot_metadata.register(DSV41TPUAttnBackend, DSV41TPUAttnBackend.prepare_slot_tables)
