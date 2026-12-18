# SPDX-License-Identifier: Apache-2.0
"""Torch ops over the DeepSeek-V4.1 CSA2 JAX kernels (SWA, main KV, attention).

Single bank, one device per process (no mesh). Each op is a
``cpu_export_jax_op``: the JAX function is exported for TPU on the CPU and
called through TorchTPU. Pool-updating ops donate the pool and return its new
value; the caller writes it back with ``pool.copy_(result)``.

Layouts (``memory_pool.DSV41TPUTokenToKVPool``):

- SWA pages: BF16 ``[pages, 64, 512]``, page 0 null. The SWA table
  ``[B, C]`` holds, in column ``j``, the 64-token SWA page of request
  positions ``[64 j, 64 j + 64)`` (``swa_loc // 64``).
- Main KV: INT32 words ``[R, 128]`` (packed FP8, byte ``g`` of lane ``l`` is
  feature ``128 g + l``) plus FP32 per-record scales ``[R]``. Record
  ``full_loc // r``; one main page is ``256 // r`` records and its id is the
  full page id.
- ``cos_sin``: the layer's FP32 ``[cos | sin]`` table from
  ``sglang_tpu.dsv4.dsv4_memory_pool``: plain ``[max_position, 64]``
  (``get_or_build_cos_sin_cache``) or lane-packed
  ``[ceil(max_position / 2), 128]`` (``get_or_build_rope_lane_table``). Pass
  the attention layer's own table: compressed layers
  use the compressed YaRN RoPE, ratio-0 layers the main RoPE. RoPE pairs are
  interleaved (``2 i``, ``2 i + 1``) over the last 64 of the 512 features.

The main-KV path takes logical compressed ids per token, resolves them to
records with ``prepare_main_records`` and runs ``csa2_pipeline``. The vllm
envs flags of the epic bridge keep their defaults: one-hot request lookup on,
blocked RoPE gather off (a plain gather), deep SparseCore gather on.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

from threading import Lock

import jax
import jax.numpy as jnp
import torch

from sglang_tpu.dsv4.rope import cos_sin_positions, cos_sin_rows
from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
    encode_csa2_kv,
    gather_csa2_kv_sc,
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from sglang_tpu.models.deepseek_v41.kernels.csa2.csa2 import csa2
from sglang_tpu.models.deepseek_v41.kernels.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)
from sglang_tpu.models.deepseek_v41.kernels.paged_swa import (
    swa_publish_plan as _jax_swa_publish_plan,
)
from sglang_tpu.models.deepseek_v41.kernels.paged_swa import (
    write_swa_pages,
)
from sglang_tpu.models.deepseek_v41.kernels.swa_page_copy import (
    copy_swa_pages as _jax_copy_swa_pages,
)
from sglang_tpu.models.deepseek_v41.kernels.swa_page_copy import (
    copy_swa_pages_vmem as _jax_copy_swa_pages_vmem,
)
from sglang_tpu.models.deepseek_v41.memory_pool import SWA_PAGE_TOKENS as SWA_PAGE_SIZE

SWA_WINDOW = 128
HEAD_DIM = 512
ROPE_DIM = 64
MAX_SELECTED = 512

_OP_PREFIX = "sglang_tpu_pallas::dsv41_csa2_"
_OPS: dict = {}
_OPS_LOCK = Lock()


# =============================================================================
# JAX bridges (traced by cpu_export_jax_op; non-array arguments are static)
# =============================================================================


def _swa_metadata_for(
    table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum: jax.Array,
    *,
    non_causal: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return prepare_swa_metadata(
        table,
        starts,
        positions,
        minimum,
        page_size=SWA_PAGE_SIZE,
        page_stride=SWA_PAGE_SIZE,
        row_offset=0,
        non_causal=non_causal,
        onehot_requests=True,
        onehot_current=_onehot_swa_records(),
        dma_blocks=_dma_swa_blocks(),
    )


def _onehot_swa_records() -> bool:
    """SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS, read when the bridge traces."""
    from sglang_tpu.envs import envs

    return bool(envs.SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS.get())


def _dma_swa_blocks() -> bool:
    """SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS, read when the bridge traces."""
    from sglang_tpu.envs import envs

    return bool(envs.SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS.get())


def _swa_metadata(
    table: jax.Array, starts: jax.Array, positions: jax.Array, minimum: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _swa_metadata_for(table, starts, positions, minimum, non_causal=False)


def _swa_metadata_non_causal(
    table: jax.Array, starts: jax.Array, positions: jax.Array, minimum: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _swa_metadata_for(table, starts, positions, minimum, non_causal=True)


def _publish_swa(pages: jax.Array, records: jax.Array, kv: jax.Array) -> jax.Array:
    return write_swa_pages(pages, records, kv)


def _swa_plan(
    pages: jax.Array, records: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    (plan,) = _jax_swa_publish_plan(pages, records)
    return plan


def _copy_swa_pages(pages: jax.Array, src: jax.Array, dst: jax.Array) -> jax.Array:
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM.get():
        return _jax_copy_swa_pages_vmem(pages, src, dst)
    return _jax_copy_swa_pages(pages, src, dst)


def _publish_swa_planned(
    pages: jax.Array,
    kv: jax.Array,
    order: jax.Array,
    even: jax.Array,
    has_odd: jax.Array,
    destinations: jax.Array,
    masks: jax.Array,
) -> jax.Array:
    return write_swa_pages(
        pages,
        jnp.zeros(order.shape, jnp.int32),
        kv,
        plan=((order, even, has_odd, destinations, masks),),
    )


def _publish_main(
    words: jax.Array, scales: jax.Array, records: jax.Array, latent: jax.Array
) -> tuple[jax.Array, jax.Array]:
    from sglang_tpu.envs import envs as tpu_envs

    encoded, encoded_scales = encode_csa2_kv(latent)
    if tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA.get():
        return publish_csa2_kv(
            words,
            scales,
            records,
            encoded,
            encoded_scales,
            tc_dma=True,
            tc_dma_max_rows=int(
                tpu_envs.SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA_MAX_ROWS.get()
            ),
        )
    return publish_csa2_kv(words, scales, records, encoded, encoded_scales)


def _write_rows(
    rows: jax.Array, slots: jax.Array, values: jax.Array, after: jax.Array
) -> jax.Array:
    # Finish reading the old rows first; otherwise XLA copies the whole buffer.
    rows, _ = jax.lax.optimization_barrier((rows, after))
    slots = jnp.where(slots >= 0, slots, rows.shape[0])
    return rows.at[slots].set(values.astype(rows.dtype), mode="drop")


def _inverse_rope(cos_sin: jax.Array, positions: jax.Array) -> jax.Array:
    """CSA2's ``[T, 2, 128]`` rotation of the output's last 128 features.

    Q and K carry RoPE; out = conj(e^{i theta}) * o on each interleaved pair
    of the last 64 features. The first 64 of the 128 pass through.
    A ``[T, 2, 128]`` ``cos_sin`` is this rotation already (``inverse_rope``,
    which the backend builds once per forward).
    """
    if cos_sin.ndim == 3:
        return cos_sin.astype(jnp.float32)
    clipped = jnp.clip(positions, 0, cos_sin_positions(cos_sin) - 1)
    rows = cos_sin_rows(cos_sin, clipped).astype(jnp.float32)
    return _rotation(rows)


def _rotation(rows: jax.Array) -> jax.Array:
    """``_inverse_rope``'s ``[T, 2, 128]`` rotation from the ``[T, 64]`` FP32
    ``[cos | sin]`` rows."""
    half = ROPE_DIM // 2
    tokens = rows.shape[0]
    cos = jnp.concatenate(
        (jnp.ones((tokens, 128 - ROPE_DIM)), jnp.repeat(rows[:, :half], 2, axis=1)),
        axis=1,
    )
    # Kernel: out[l] = o[l] * cos[l] + o[l ^ 1] * sin[l]; inverse rotation is
    # (re, im) -> (re c + im s, im c - re s).
    sin = jnp.repeat(rows[:, half:], 2, axis=1)
    sin *= jnp.where(jnp.arange(ROPE_DIM) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate((jnp.zeros((tokens, 128 - ROPE_DIM)), sin), axis=1)
    return jnp.stack((cos, sin), axis=1).astype(jnp.float32)


def _rope_rows(cos_sin: jax.Array, positions: jax.Array) -> jax.Array:
    """``[T, 64]`` ``cos_sin_rows`` of a lane-packed table, gathered once per
    forward and table (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS). The same rows the RoPE,
    qb_rope and ``_inverse_rope`` calls gather: a lane table's ``cos_sin_rows``
    clips to the table as ``_inverse_rope`` does."""
    # FP32 as the fake declares (lane tables are FP32 already: a no-op there).
    return cos_sin_rows(cos_sin, positions).astype(jnp.float32)


def _inverse_rope_rows(rows: jax.Array) -> jax.Array:
    """``_inverse_rope(table, positions)`` from ``_rope_rows(table, positions)``."""
    return _rotation(rows.astype(jnp.float32))


def _bq(tokens: int) -> int:
    return 6 if tokens <= 384 else 16


_PACKED_LOGGED: set = set()
# Under attention TP2 (32 local heads) the kernel's query block is 16 rows, not 8
# (csa2: bq <= 128 // (4 * ceil(heads / 16))), which doubles its per-token scratch
# ([4, bq, 512, 128] main KV words, [bq, 512, 512] FP8 KV). The packed form also
# stages the RoPE rows and main scales ([T, 2, 128] + [T, 1, 512] FP32) in that
# scratch, so a full-T call above this many rows exceeds the 32 MiB scoped VMEM
# (attend_gathered: 32.07 MiB at 1024 rows, 33.27 MiB at 2048).
# 64 heads (attention TP1) keep the packed form at every row count.
_PACKED_MAX_ROWS_FEW_HEADS = 512


def _packed_operands(call: str, rows: int, heads: int | None = None) -> bool:
    """SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS, read when the bridges trace the kernel;
    logs site=csa2_packed_operands once per (call, rows, used). ``heads``: a
    full-T call with fewer than 64 heads above _PACKED_MAX_ROWS_FEW_HEADS rows
    takes the unpacked form (bitwise the same result)."""
    from sglang_tpu._logging import get_logger
    from sglang_tpu.envs import envs

    used = bool(envs.SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS.get())
    if used and heads is not None and heads < 64 and rows > _PACKED_MAX_ROWS_FEW_HEADS:
        used = False
    key = (call, int(rows), used)
    if key not in _PACKED_LOGGED:
        _PACKED_LOGGED.add(key)
        get_logger(__name__).info(
            "[dsv41] site=csa2_packed_operands call=%s rows=%d used=%s", *key
        )
    return used


_STREAM_LOGGED: set = set()


def _stream_metadata(call: str, rows: int) -> bool:
    """SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS, read when attend_gathered traces
    the kernel: stream the metadata of launches above that many rows. Only that
    launch needs it (SWA-only and 128-row pipeline chunks fit at 4096 rows).
    Logs site=csa2_stream_metadata once per (call, rows, used)."""
    from sglang_tpu._logging import get_logger
    from sglang_tpu.envs import envs

    limit = int(envs.SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS.get())
    used = 0 < limit < rows
    key = (call, int(rows), used)
    if key not in _STREAM_LOGGED:
        _STREAM_LOGGED.add(key)
        get_logger(__name__).info(
            "[dsv41] site=csa2_stream_metadata call=%s rows=%d used=%s", *key
        )
    return used


def _attend_swa(
    q: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    scale: float,
) -> jax.Array:
    """Ratio-0 layers: attention over the SWA window alone."""
    return csa2(
        q,
        None,
        None,
        swa,
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        swa_metadata=metadata,
        scale=scale,
        bq=_bq(q.shape[0]),
        packed_operands=_packed_operands("swa", q.shape[0]),
    )


def _attend_swa_non_causal(
    q: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    scale: float,
) -> jax.Array:
    """Ratio-0 block layers: every query of a request sees [bounds[r, 0], bounds[r, 1])."""
    return csa2(
        q,
        None,
        None,
        swa,
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        swa_metadata=metadata,
        swa_bounds=bounds,
        scale=scale,
        bq=_bq(q.shape[0]),
        packed_operands=_packed_operands("swa_non_causal", q.shape[0]),
    )


_RECORDS_LOGGED: set = set()


def _main_records(
    selected, main_pages, starts, positions, main_page_records, compress_ratio
):
    """(records [T, 512], counts [T]) of the selections below each token's compressed
    length; one fused call under SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED at its
    buckets, else the length mask and ``prepare_main_records``."""
    if _small_records_fused(selected.shape[0], main_pages.shape):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import mega_v4_bitwise_flag
        from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

        pipelined = mega_v4_bitwise_flag(
            tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED
        )
        call = prep.main_records_masked_call(
            (selected, positions, main_pages, starts),
            page_size=main_page_records,
            compress_ratio=compress_ratio,
            pipelined=pipelined,
        )
        return call(selected, positions, main_pages, starts)
    lengths = (positions + 1) // compress_ratio
    selected = jnp.where(selected < lengths[:, None], selected, -1)
    return prepare_main_records(
        selected,
        main_pages,
        starts,
        page_size=main_page_records,
        onehot_requests=True,
    )


def _small_records_fused(tokens: int, pages_shape) -> bool:
    """SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED at one of its (tokens, requests)
    buckets and page-table widths, on TPU; logged once per shape."""
    from sglang_tpu._logging import get_logger
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED.get():
        return False
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

    requests, columns = pages_shape
    if jax.default_backend() != "tpu":
        used, why = False, "backend"
    elif (tokens, requests) not in prep.SMALL_MAIN_RECORD_BATCHES:
        used, why = False, "bucket"
    elif columns > prep.SMALL_MAIN_RECORD_MAX_COLUMNS:
        used, why = False, "columns"
    else:
        used, why = True, "on"
    key = (tokens, requests, columns, used)
    if key not in _RECORDS_LOGGED:
        _RECORDS_LOGGED.add(key)
        get_logger(__name__).info(
            "[dsv41] site=main_records_small rows=%d requests=%d columns=%d "
            "used=%s why=%s",
            tokens,
            requests,
            columns,
            used,
            why,
        )
    return used


def _gather_attend_main(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    selected: jax.Array,
    main_pages: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    main_page_records: int,
    compress_ratio: int,
    scale: float,
    extend_tiling: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``_attend_main`` that also returns the gathered (words, scales, counts).

    ``extend_tiling``: the extend configuration (query block 16, one SparseCore
    gather chunk up to 512 rows) at any row count. Decoder-replay tails (128 /
    256 rows) take it: the verify-tuned configuration below 385 rows (query
    block 6, 96-row gather chunks) halted the chip under prefill tails."""
    # As the epic caller: ids at or past the token's compressed length are
    # invalid. Selections must still form a valid prefix per row.
    records, counts = _main_records(
        selected, main_pages, starts, positions, main_page_records, compress_ratio
    )
    output, gathered_words, gathered_scales = csa2_pipeline(
        q,
        words,
        scales,
        records,
        swa,
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        metadata,
        None,
        counts,
        chunk_size=(
            q.shape[0]
            if extend_tiling and q.shape[0] <= 512
            else csa2_gather_chunk_size(q.shape[0], q.shape[1])
        ),
        bq=16 if extend_tiling else _bq(q.shape[0]),
        scale=scale,
        compress_ratio=compress_ratio,
        deep_gather=True,
        packed_operands=_packed_operands("gather_main", q.shape[0]),
    )
    return output, gathered_words, gathered_scales, counts


def _gather_main(
    words: jax.Array,
    scales: jax.Array,
    selected: jax.Array,
    main_pages: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    main_page_records: int,
    compress_ratio: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``_gather_attend_main``'s gathered (words, scales, counts) without its
    attention: the same records and SparseCore gather (a copy: the same bits
    whether ``csa2_pipeline`` gathers in one chunk or several)."""
    from sglang_tpu.envs import envs as tpu_envs

    records, counts = _main_records(
        selected, main_pages, starts, positions, main_page_records, compress_ratio
    )
    gathered_words, gathered_scales = gather_csa2_kv_sc(
        words,
        scales,
        records,
        deep=True,
        exact_rows=tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS.get(),
        live_rows=True,
        dual_sc=tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC.get(),
    )
    return gathered_words, gathered_scales, counts


def _attend_gathered(
    q: jax.Array,
    gathered_words: jax.Array,
    gathered_scales: jax.Array,
    counts: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    compress_ratio: int,
    scale: float,
) -> jax.Array:
    """Main attention over KV a group's first layer already gathered."""
    return csa2(
        q,
        gathered_words,
        gathered_scales,
        swa,
        starts,
        positions,
        sink.astype(jnp.float32),
        _inverse_rope(cos_sin, positions),
        swa_metadata=metadata,
        main_lengths=counts,
        scale=scale,
        compress_ratio=compress_ratio,
        bq=_bq(q.shape[0]),
        packed_operands=_packed_operands("gathered", q.shape[0], q.shape[1]),
        stream_metadata=_stream_metadata("gathered", q.shape[0]),
    )


def _attend_main(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    selected: jax.Array,
    main_pages: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    main_page_records: int,
    compress_ratio: int,
    scale: float,
) -> jax.Array:
    """SWA window plus the selected compressed records of each token."""
    return _gather_attend_main(
        q,
        words,
        scales,
        selected,
        main_pages,
        swa,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
        main_page_records,
        compress_ratio,
        scale,
    )[0]


def _attend_main_extend(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    selected: jax.Array,
    main_pages: jax.Array,
    swa: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    metadata: jax.Array,
    main_page_records: int,
    compress_ratio: int,
    scale: float,
) -> jax.Array:
    """``_attend_main`` with the extend tiling (decoder-replay tails)."""
    return _gather_attend_main(
        q,
        words,
        scales,
        selected,
        main_pages,
        swa,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
        main_page_records,
        compress_ratio,
        scale,
        extend_tiling=True,
    )[0]


# =============================================================================
# Fakes (shape functions for torch.compile / FakeTensorMode)
# =============================================================================


def swa_metadata_columns(tokens: int) -> int:
    """Physical-page columns of ``prepare_swa_metadata`` for ``tokens`` rows."""
    return (tokens + SWA_WINDOW + SWA_PAGE_SIZE - 1) // SWA_PAGE_SIZE + 1


def _fake_swa_metadata(table, starts, positions, minimum):
    batch = table.shape[0]
    return (
        table.new_empty((batch, 2 + swa_metadata_columns(positions.shape[0]))),
        table.new_empty((batch, 2)),
        positions.new_empty(positions.shape),
    )


def _fake_publish_swa(pages, records, kv):
    return torch.empty_like(pages)


def _fake_swa_plan(pages, records):
    n = records.shape[0]
    return (
        records.new_empty((n,)),
        records.new_empty((n,), dtype=torch.bool),
        records.new_empty((n,), dtype=torch.bool),
        records.new_empty((n,)),
        records.new_empty((n,)),
    )


def _fake_copy_swa_pages(pages, src, dst):
    return torch.empty_like(pages)


def _fake_publish_swa_planned(pages, *args):
    return torch.empty_like(pages)


def _fake_publish_main(words, scales, records, latent):
    return torch.empty_like(words), torch.empty_like(scales)


def _fake_write_rows(rows, *args):
    return torch.empty_like(rows)


def _fake_inverse_rope(cos_sin, positions):
    return cos_sin.new_empty((positions.shape[0], 2, 128), dtype=torch.float32)


def _fake_rope_rows(cos_sin, positions):
    return cos_sin.new_empty((positions.shape[0], ROPE_DIM), dtype=torch.float32)


def _fake_inverse_rope_rows(rows):
    return rows.new_empty((rows.shape[0], 2, 128), dtype=torch.float32)


def _fake_attend(q, *args):
    return torch.empty_like(q)


def _fake_gather_attend(q, *args):
    tokens = q.shape[0]
    return (
        torch.empty_like(q),
        q.new_empty((tokens, MAX_SELECTED, 128), dtype=torch.int32),
        q.new_empty((tokens, MAX_SELECTED), dtype=torch.float32),
        q.new_empty((tokens,), dtype=torch.int32),
    )


def _fake_gather_main(words, scales, selected, *args):
    tokens = selected.shape[0]
    return (
        words.new_empty((tokens, MAX_SELECTED, 128)),
        scales.new_empty((tokens, MAX_SELECTED)),
        selected.new_empty((tokens,), dtype=torch.int32),
    )


# name -> (JAX function, fake, donated argument positions)
_DEFINITIONS = {
    "swa_metadata": (_swa_metadata, _fake_swa_metadata, ()),
    "swa_metadata_non_causal": (_swa_metadata_non_causal, _fake_swa_metadata, ()),
    "publish_swa": (_publish_swa, _fake_publish_swa, (0,)),
    "swa_plan": (_swa_plan, _fake_swa_plan, ()),
    "publish_swa_planned": (_publish_swa_planned, _fake_publish_swa_planned, (0,)),
    "copy_swa_pages": (_copy_swa_pages, _fake_copy_swa_pages, (0,)),
    "publish_main": (_publish_main, _fake_publish_main, (0, 1)),
    "write_rows": (_write_rows, _fake_write_rows, (0,)),
    "attend_swa": (_attend_swa, _fake_attend, ()),
    "attend_swa_non_causal": (_attend_swa_non_causal, _fake_attend, ()),
    "inverse_rope": (_inverse_rope, _fake_inverse_rope, ()),
    "attend_main": (_attend_main, _fake_attend, ()),
    "attend_main_extend": (_attend_main_extend, _fake_attend, ()),
    "gather_attend_main": (_gather_attend_main, _fake_gather_attend, ()),
    "gather_main": (_gather_main, _fake_gather_main, ()),
    "attend_gathered": (_attend_gathered, _fake_attend, ()),
}
# SGLANG_TPU_DSV41_SHARED_ROPE_ROWS only (register_shared_rope_rows_ops).
_ROWS_DEFINITIONS = {
    "rope_rows": (_rope_rows, _fake_rope_rows, ()),
    "inverse_rope_rows": (_inverse_rope_rows, _fake_inverse_rope_rows, ()),
}


def _op(name: str):
    op = _OPS.get(name)
    if op is not None:
        return op
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    with _OPS_LOCK:
        op = _OPS.get(name)
        if op is None:
            function, fake, donated = (_DEFINITIONS | _ROWS_DEFINITIONS)[name]
            # Donation carries pool ownership through the Torch boundary;
            # without it publication copies the whole pool.
            op = cpu_export_jax_op(_OP_PREFIX + name, function, donate_argnums=donated)
            op.register_fake(fake)
            _OPS[name] = op
    return op


def register_csa2_ops() -> None:
    """Register every op; call before torch.compile traces the model."""
    for name in _DEFINITIONS:
        _op(name)


def register_shared_rope_rows_ops() -> None:
    """Register the SGLANG_TPU_DSV41_SHARED_ROPE_ROWS ops, before tracing."""
    for name in _ROWS_DEFINITIONS:
        _op(name)


# =============================================================================
# Public interface
# =============================================================================


def _i32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.int32 else x.to(torch.int32)


def swa_metadata(
    swa_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    minimum: torch.Tensor,
    non_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-step SWA metadata, shared by every layer.

    ``swa_table`` [B, C] i32 (64-token SWA page ids), ``query_start_loc``
    [B+1] i32, ``positions`` [T] i32 (T >= query_start_loc[-1], rows past it
    are padding), ``minimum`` [B] i32 first visible position (0 unless
    replay/window state says otherwise).

    Returns ``meta`` [B, 2 + swa_metadata_columns(T)] i32, ``bounds`` [B, 2]
    i32 and ``swa_write_records`` [T] i32 (``swa_loc`` of each token; -1 on
    padding rows). ``bounds`` is meaningful only with ``non_causal``: the
    block [first - 128, first + count) of each request, with at most 64
    queries per request.
    """
    op = _op("swa_metadata_non_causal" if non_causal else "swa_metadata")
    return op(_i32(swa_table), _i32(query_start_loc), _i32(positions), _i32(minimum))


def publish_swa(
    pages: torch.Tensor, records: torch.Tensor, kv: torch.Tensor
) -> torch.Tensor:
    """Write normed, RoPE'd BF16 ``kv`` [T, 512] at ``records`` [T] i32.

    Records < 64 (null page 0, padding -1) are dropped; valid records must be
    unique. Returns the new ``pages``; the caller does ``pages.copy_(...)``.
    """
    return _op("publish_swa")(pages, _i32(records), kv.reshape(-1, HEAD_DIM))


def swa_plan(pages: torch.Tensor, records: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The value-independent part of ``publish_swa(pages, records, ...)``.

    Only ``pages``' shape is read. Valid for every same-shaped pages buffer the
    same ``records`` are published into (the layers of one forward)."""
    return tuple(_op("swa_plan")(pages, _i32(records)))


def publish_swa_planned(
    pages: torch.Tensor, plan: tuple[torch.Tensor, ...], kv: torch.Tensor
) -> torch.Tensor:
    """``publish_swa`` with the records' ``swa_plan``; writes the same pool."""
    return _op("publish_swa_planned")(pages, kv.reshape(-1, HEAD_DIM), *plan)


def copy_swa_pages(
    pages: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    """``pages[dst[i]] = pages[src[i]]`` for ``src[i] >= 0``, whole 64-token pages
    (request-window page moves). Valid sources and destinations are disjoint.
    Returns the new ``pages``; the caller does ``pages.copy_(...)``."""
    return _op("copy_swa_pages")(pages, _i32(src), _i32(dst))


def publish_main(
    words: torch.Tensor,
    scales: torch.Tensor,
    records: torch.Tensor,
    latent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode post-RoPE BF16 ``latent`` [N, 512] to FP8 and publish it.

    ``records`` [N] i32 is ``full_loc // r`` per compressed record, -1 skips;
    valid records must be unique. Returns the new ``(words, scales)``.
    """
    return _op("publish_main")(words, scales, _i32(records), latent)


def write_rows(
    rows: torch.Tensor, slots: torch.Tensor, values: torch.Tensor, after: torch.Tensor
) -> torch.Tensor:
    """Write ``values`` [N, D] at row ``slots`` [N] of ``rows`` [R, D]; -1 skips.

    ``after`` holds rows already read from ``rows``; those reads finish first.
    Returns the new ``rows``; the caller does ``rows.copy_(...)``.
    """
    return _op("write_rows")(rows, _i32(slots), values, after)


def inverse_rope(cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """CSA2's ``[T, 2, 128]`` inverse-RoPE rotation at ``positions``; passed as
    ``cos_sin`` to the attention ops, which then use it as is."""
    return _op("inverse_rope")(cos_sin, _i32(positions))


def rope_rows(cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``[T, 64]`` FP32 ``[cos | sin]`` rows of a lane-packed table at
    ``positions`` (clipped to the table), as every RoPE consumer gathers them."""
    return _op("rope_rows")(cos_sin, _i32(positions))


def inverse_rope_rows(rows: torch.Tensor) -> torch.Tensor:
    """``inverse_rope(table, positions)`` from ``rope_rows(table, positions)``."""
    return _op("inverse_rope_rows")(rows)


def attention(
    q: torch.Tensor,
    swa_pages: torch.Tensor,
    swa_meta: torch.Tensor,
    swa_bounds: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    cos_sin: torch.Tensor,
    compress_ratio: int,
    scale: float,
    main: (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None
    ) = None,
    keep_gathered: bool = False,
    extend_tiling: bool = False,
):
    """CSA2 attention; returns ``[T, H, 512]`` BF16 with inverse RoPE applied.

    ``q`` [T, H, 512] BF16 RoPE'd (H a multiple of 8 in [8, 128]); ``sink``
    [H] FP32; ``cos_sin`` see the module docstring. Visibility is causal: the
    last 128 positions of the request (from ``swa_meta``'s minimum) plus, with
    ``main``, the selected compressed records. With ``swa_bounds`` ([B, 2] i32
    from ``swa_metadata(non_causal=True)``) every query of a request instead
    sees its whole block window; this is ratio 0 only (no ``main``). Padding
    rows return zeros.

    ``main`` = ``(words, scales, selected, main_pages, main_page_records)``:
    ``selected`` [T, <=512] i32 logical compressed ids, -1 padded, valid
    prefix, ids < (position + 1) // compress_ratio; ``main_pages`` [B, C'] i32
    full page ids; ``main_page_records`` = 256 // compress_ratio. ``None``
    (ratio 0) attends the SWA window alone.

    ``keep_gathered`` (with ``main``) returns ``(out, (words, scales, counts))``,
    the gathered main KV that ``attention_gathered`` reuses.

    ``extend_tiling`` (with ``main``) runs the extend tiling at any row count
    (decoder-replay tails); see ``_gather_attend_main``.
    """
    if not q.shape[0]:
        return torch.empty_like(q)
    table = cos_sin.dim() == 2 and cos_sin.shape[1] in (ROPE_DIM, 2 * ROPE_DIM)
    # The backend passes ``inverse_rope``'s rotation at these positions; other
    # callers may pass the table.
    rotation = tuple(cos_sin.shape) == (positions.shape[0], 2, 128)
    if not (table or rotation):
        raise ValueError(
            f"cos_sin must be [max_position, {ROPE_DIM}], lane-packed "
            f"[ceil(max_position / 2), {2 * ROPE_DIM}], or inverse_rope's "
            f"[{positions.shape[0]}, 2, 128] at these positions; got "
            f"{tuple(cos_sin.shape)}"
        )
    if swa_bounds is not None and main is not None:
        raise ValueError("non-causal SWA bounds serve ratio-0 layers without main KV")
    if keep_gathered and main is None:
        raise ValueError("keep_gathered needs main KV")
    if keep_gathered and extend_tiling:
        raise ValueError("keep_gathered runs the default tiling only")
    cos_sin = cos_sin.float()
    common = (_i32(query_start_loc), _i32(positions), sink.float(), cos_sin)
    if swa_bounds is not None:
        return _op("attend_swa_non_causal")(
            q, swa_pages, *common, _i32(swa_meta), _i32(swa_bounds), float(scale)
        )
    if main is None:
        return _op("attend_swa")(q, swa_pages, *common, _i32(swa_meta), float(scale))
    if not compress_ratio:
        raise ValueError("main KV requires a positive compress_ratio")
    words, scales, selected, main_pages, main_page_records = main
    if selected.shape[1] > MAX_SELECTED:
        raise ValueError(f"CSA2 attends at most {MAX_SELECTED} compressed records")
    args = (
        q,
        words,
        scales,
        _i32(selected),
        _i32(main_pages),
        swa_pages,
        *common,
        _i32(swa_meta),
        int(main_page_records),
        int(compress_ratio),
        float(scale),
    )
    if not keep_gathered:
        return _op("attend_main_extend" if extend_tiling else "attend_main")(*args)
    out, gathered_words, gathered_scales, counts = _op("gather_attend_main")(*args)
    return out, (gathered_words, gathered_scales, counts)


def gather_main(
    words: torch.Tensor,
    scales: torch.Tensor,
    selected: torch.Tensor,
    main_pages: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    main_page_records: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ``(words, scales, counts)`` that ``attention(main=(words, scales,
    selected, main_pages, main_page_records), keep_gathered=True)`` keeps, without
    the attention: for a caller that attends them itself (the L2 verify
    megakernel at an index layer). Same arguments as ``main``'s."""
    if selected.shape[1] > MAX_SELECTED:
        raise ValueError(f"CSA2 attends at most {MAX_SELECTED} compressed records")
    if not compress_ratio:
        raise ValueError("main KV requires a positive compress_ratio")
    out = _op("gather_main")(
        words,
        scales,
        _i32(selected),
        _i32(main_pages),
        _i32(query_start_loc),
        _i32(positions),
        int(main_page_records),
        int(compress_ratio),
    )
    return tuple(out)


def attention_gathered(
    q: torch.Tensor,
    gathered: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    swa_pages: torch.Tensor,
    swa_meta: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    sink: torch.Tensor,
    cos_sin: torch.Tensor,
    compress_ratio: int,
    scale: float,
) -> torch.Tensor:
    """``attention`` with ``main`` over ``gathered`` = (words [T, 512, 128] i32,
    scales [T, 512] FP32, counts [T] i32) from ``attention(keep_gathered=True)``.

    Valid only while the main KV source and the selection that produced
    ``gathered`` are unchanged; the result then equals ``attention``'s.
    """
    if not q.shape[0]:
        return torch.empty_like(q)
    if not compress_ratio:
        raise ValueError("gathered main KV requires a positive compress_ratio")
    words, scales, counts = gathered
    return _op("attend_gathered")(
        q,
        words,
        scales,
        _i32(counts),
        swa_pages,
        _i32(query_start_loc),
        _i32(positions),
        sink.float(),
        cos_sin.float(),
        _i32(swa_meta),
        int(compress_ratio),
        float(scale),
    )
