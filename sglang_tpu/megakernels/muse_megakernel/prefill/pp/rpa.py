# SPDX-License-Identifier: Apache-2.0
"""Batched RPA of one KV head group of the PP prefill stage, in place on the serving KV pool.

The stage runs the kernel once per group of KV heads (all 16 at once overflow VMEM); each call
reads and writes its own rows of the layer's one SEQ_ALONG_LANE pool via a dynamic scalar row
offset so all 8 KV head groups share a single compiled Mosaic kernel and hoisted schedule."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import configs, kernel, schedule
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa

# Muse PP prefill RPA block schedules (bq, bkv) for Hkv=2, G=8, head_dim=64,
# page_size=256, n_buffer=3 on TPU7x (64 MiB VMEM):
#   Fixed non-KV VMEM: q_vref (3x4 MiB = 12.0), o_vref (2x4 MiB = 8.0),
#     qt_scratch (2.0), acc_scratch (5.0), m_scratch (0.0625), tok_scratch (0.25)
#     = 27.3125 MiB.
#   Per-bkv KV + temp VMEM (kv_in_vref x3 + loaded K/V + vt_scratch + s/p chunk):
#     bkv=1024 (kc=1024): 1.125 + 0.25  + 0      + 1.50 = 2.875  -> 30.19 MiB (33.81 MiB headroom)
#     bkv=1536 (kc=1536): 1.500 + 0.375 + 0      + 2.25 = 4.125  -> 31.44 MiB (32.56 MiB headroom)
#     bkv=2048 (kc=1024): 1.875 + 0.50  + 0.3125 + 1.50 = 4.1875 -> 31.50 MiB (32.50 MiB headroom)
#     bkv=4096 (kc=1024): 3.375 + 1.00  + 0.625  + 1.50 = 6.500  -> 33.81 MiB (30.19 MiB headroom)
# All four choices keep >= 30 MiB VMEM headroom and <= 4 tri_offsets.
GLOBAL_BQ = 1024
DEFAULT_GLOBAL_BKV = 1024
VALID_GLOBAL_BKV = (1024, 1536, 2048, 4096)
SWA_BLOCKS = (512, 1024)
# Query skip granularity in tokens for partial query blocks in packed batches:
# 64 tokens (2 compute blocks of bq_c_sz=32) enables skip_pad_q on SWA
# (512 / 64 = 8 >= SKIP_PAD_Q_MIN_GROUPS=4; disabled at the 256 default) and
# eliminates 4x query padding on 64-token packed global requests.
DEFAULT_SKIP_PAD_Q_GROUP = 64
DEFAULT_VALU_EXP2_EVERY = 3
DEFAULT_STREAM_PIECE = 32
VALID_STREAM_PIECES = (32, 64)


def global_blocks() -> tuple[int, int]:
    """Return global-layer prefill ``(bq, bkv)`` blocks from ``SGLANG_TPU_PP_RPA_GLOBAL_BKV``."""
    bkv = tpu_envs.SGLANG_TPU_PP_RPA_GLOBAL_BKV.get()
    if bkv is None:
        bkv = DEFAULT_GLOBAL_BKV
    if bkv not in VALID_GLOBAL_BKV:
        raise ValueError(
            f"SGLANG_TPU_PP_RPA_GLOBAL_BKV={bkv} must be one of {VALID_GLOBAL_BKV}."
        )
    return (GLOBAL_BQ, int(bkv))


def streams_fused_options() -> tuple[bool, int, int]:
    """Return ``(enabled, valu_exp2_every, stream_piece)`` for global PP RPA tiles.

    Controlled by ``SGLANG_TPU_PP_RPA_STREAMS_FUSED`` (default False),
    ``SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY`` (default 3), and
    ``SGLANG_TPU_PP_RPA_STREAM_PIECE`` (default 32).
    """
    enabled = bool(tpu_envs.SGLANG_TPU_PP_RPA_STREAMS_FUSED.get())
    if not enabled:
        return (False, 0, DEFAULT_STREAM_PIECE)
    valu_every = tpu_envs.SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY.get()
    if valu_every is None:
        valu_every = DEFAULT_VALU_EXP2_EVERY
    valu_every = int(valu_every)
    if valu_every < 0:
        raise ValueError(
            f"SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY={valu_every} must be >= 0."
        )
    piece = tpu_envs.SGLANG_TPU_PP_RPA_STREAM_PIECE.get()
    if piece is None:
        piece = DEFAULT_STREAM_PIECE
    piece = int(piece)
    if piece not in VALID_STREAM_PIECES:
        raise ValueError(
            f"SGLANG_TPU_PP_RPA_STREAM_PIECE={piece} must be one of"
            f" {VALID_STREAM_PIECES}."
        )
    return (True, valu_every, piece)


def pp_rpa_configs(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    total_q_tokens: int,
    num_seqs: int,
    num_page_indices: int,
    dtype_q,
    dtype_kv,
    page_size: int,
    sm_scale: float,
    sliding_window: int | None,
    vmem_limit_bytes: int,
    blocks: tuple[int, int],
    skip_zero_roll_stitch: bool = True,
    out_head_norm_eps: float | None = None,
    streams_fused: bool = False,
    valu_exp2_every: int = 0,
    stream_piece: int = DEFAULT_STREAM_PIECE,
) -> configs.RpaConfigs:
    """Build the MIXED-pass ``RpaConfigs`` for one Muse PP prefill KV head group.

    Args:
        num_q_heads: Query heads in this group (``Hkv * G``, 16 for Muse Spark).
        num_kv_heads: KV heads in this group (``KV_GROUP = 2`` for Muse Spark).
        head_dim: Per-head dimension (64 for Muse Spark).
        total_q_tokens: Padded extend chunk token count (multiple of 1024).
        num_seqs: Static padded sequence slots in ``kv_lens``.
        num_page_indices: Flattened page table length (``num_seqs * pages_per_seq``).
        dtype_q: Query/output dtype (bf16).
        dtype_kv: KV pool dtype (fp8 e4m3fn).
        page_size: Tokens per KV cache page (256).
        sm_scale: Attention logit scale (``head_dim ** -0.5``).
        sliding_window: Sliding window size in tokens, or None for global layers.
        vmem_limit_bytes: Target TPU VMEM capacity in bytes.
        blocks: Static ``(bq_sz, bkv_sz)`` tile dimensions in tokens.
        skip_zero_roll_stitch: Skip zero-roll new-KV stitch on page-aligned blocks.
        out_head_norm_eps: Optional weightless per-head output RMSNorm epsilon.
        streams_fused: Enable dual-MXU fused streaming + rolled KV-head loop on
            global unmasked tiles (ignored when ``sliding_window`` is set).
        valu_exp2_every: VALU BF16 exp2 offload cadence when ``streams_fused`` is True.
        stream_piece: Keys per interleaved MXU piece (32 or 64) when ``streams_fused``
            is True.

    Returns:
        Configured ``RpaConfigs`` with ``dynamic_kv_cache_row0=True`` so all KV head
        groups share one compiled Mosaic kernel and schedule.
    """
    cfgs = sprpa.rpa_configs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        total_q_tokens=total_q_tokens,
        num_seqs=num_seqs,
        num_page_indices=num_page_indices,
        dtype_q=jnp.dtype(dtype_q),
        dtype_kv=jnp.dtype(dtype_kv),
        page_size=page_size,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        vmem_limit_bytes=vmem_limit_bytes,
        blocks=blocks,
    )
    use_streams = streams_fused and sliding_window is None
    return dataclasses.replace(
        cfgs,
        serve=dataclasses.replace(
            cfgs.serve,
            dynamic_kv_cache_row0=True,
            skip_zero_roll_stitch=skip_zero_roll_stitch,
            out_head_norm_eps=out_head_norm_eps,
            skip_pad_q_group=DEFAULT_SKIP_PAD_Q_GROUP,
            transposed_kv_loop=use_streams,
            transposed_streams_fused=use_streams,
            transposed_valu_exp2_every=valu_exp2_every if use_streams else 0,
            transposed_stream_piece=(
                stream_piece if use_streams else DEFAULT_STREAM_PIECE
            ),
        ),
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "total_q_tokens",
        "num_page_indices",
        "dtype_q",
        "dtype_kv",
        "page_size",
        "sm_scale",
        "sliding_window",
        "blocks",
        "skip_zero_roll_stitch",
        "out_head_norm_eps",
        "streams_fused",
        "valu_exp2_every",
        "stream_piece",
    ),
)
def rpa_schedule(
    kv_lens: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    total_q_tokens: int,
    num_page_indices: int,
    dtype_q,
    dtype_kv,
    page_size: int,
    sm_scale: float,
    sliding_window: int | None,
    blocks: tuple[int, int],
    skip_zero_roll_stitch: bool = True,
    out_head_norm_eps: float | None = None,
    streams_fused: bool = False,
    valu_exp2_every: int = 0,
    stream_piece: int = DEFAULT_STREAM_PIECE,
) -> schedule.RpaSchedule:
    """Build the hoisted RPA schedule shared across all layers and KV groups of one type.

    A PP stage has at most two schedule geometries per step (global and SWA); computing
    each once avoids 64 redundant ``generate_rpa_metadata`` launches per stage forward.
    """
    cfgs = pp_rpa_configs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        total_q_tokens=total_q_tokens,
        num_seqs=kv_lens.shape[0],
        num_page_indices=num_page_indices,
        dtype_q=jnp.dtype(dtype_q),
        dtype_kv=jnp.dtype(dtype_kv),
        page_size=page_size,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        blocks=blocks,
        skip_zero_roll_stitch=skip_zero_roll_stitch,
        out_head_norm_eps=out_head_norm_eps,
        streams_fused=streams_fused,
        valu_exp2_every=valu_exp2_every,
        stream_piece=stream_piece,
    )
    distribution = sprpa.extend_distribution(distribution)
    return schedule.generate_rpa_metadata(
        cu_q_lens,
        kv_lens,
        distribution,
        cfgs=cfgs,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_q_heads",
        "sm_scale",
        "sliding_window",
        "blocks",
        "skip_zero_roll_stitch",
        "out_head_norm_eps",
        "streams_fused",
        "valu_exp2_every",
        "stream_piece",
    ),
)
def _rpa_group(
    q: jax.Array,
    kvn: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    head0_arr: jax.Array,
    sched: schedule.RpaSchedule | None,
    *,
    num_q_heads: int,
    sm_scale: float,
    sliding_window: int | None,
    blocks: tuple[int, int],
    skip_zero_roll_stitch: bool,
    out_head_norm_eps: float | None = None,
    streams_fused: bool = False,
    valu_exp2_every: int = 0,
    stream_piece: int = DEFAULT_STREAM_PIECE,
) -> tuple[jax.Array, jax.Array]:
    hkv, t = q.shape[0], q.shape[1]
    head_dim = kv_cache.shape[2] * kv_cache.shape[3]
    if kvn.shape != (2 * hkv, *kv_cache.shape[2:4], t):
        raise ValueError(
            f"Expected {kvn.shape=} == {(2 * hkv, *kv_cache.shape[2:4], t)}."
        )
    cfgs = pp_rpa_configs(
        num_q_heads=num_q_heads,
        num_kv_heads=hkv,
        head_dim=head_dim,
        total_q_tokens=t,
        num_seqs=kv_lens.shape[0],
        num_page_indices=page_indices.shape[0],
        dtype_q=q.dtype,
        dtype_kv=kv_cache.dtype,
        page_size=kv_cache.shape[4],
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        blocks=blocks,
        skip_zero_roll_stitch=skip_zero_roll_stitch,
        out_head_norm_eps=out_head_norm_eps,
        streams_fused=streams_fused,
        valu_exp2_every=valu_exp2_every,
        stream_piece=stream_piece,
    )
    distribution = sprpa.extend_distribution(distribution)
    kv = jax.ShapeDtypeStruct((t, hkv, head_dim), kv_cache.dtype)
    cfgs.validate_inputs(
        q=jax.ShapeDtypeStruct((t, num_q_heads, head_dim), q.dtype),
        k=kv,
        v=kv,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        kv_cache_row0=head0_arr,
    )
    if sched is None:
        sched = schedule.generate_rpa_metadata(
            cu_q_lens,
            kv_lens,
            distribution,
            cfgs=cfgs,
            skip_kv_update=False,
            cp_rank=None,
            kv_lens_global=None,
        )
    o, kv_cache, _ = kernel.rpa_kernel(
        cu_q_lens,
        kv_lens,
        page_indices,
        sched,
        q,
        kvn,
        kv_cache,
        None,
        cfgs=cfgs,
        lse_hbm=None,
        cp_rank=None,
        kv_lens_global=None,
        kv_cache_row0=head0_arr,
    )
    return o, kv_cache


def rpa_group(
    q: jax.Array,
    kvn: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    head0: int | jax.Array,
    num_q_heads: int,
    sm_scale: float,
    sliding_window: int | None,
    blocks: tuple[int, int],
    skip_zero_roll_stitch: bool,
    out_head_norm_eps: float | None = None,
    sched: schedule.RpaSchedule | None = None,
    streams_fused: bool = False,
    valu_exp2_every: int = 0,
    stream_piece: int = DEFAULT_STREAM_PIECE,
) -> tuple[jax.Array, jax.Array]:
    """Causal prefill attention of the KV heads in kv cache rows [head0, head0 + 2 * Hkv).

    Args:
      q: [Hkv, T, G / pack, pack, D128] bf16 in the kernel's layout (pad lanes zero).
      kvn: [2 * Hkv, D / kv_pack, kv_pack, Tp] new K / V (sptp rpa.new_kv's layout).
      kv_cache: the layer's whole pool [pages, 2 * num_kv_heads, D / kv_pack, kv_pack, page].
      head0: first kv cache row (axis 1) of the group, 2 * its first KV head (passed as a
        dynamic int32[1] scalar so all 8 groups share one compiled Mosaic kernel).
      num_q_heads: q heads of this group (Hkv * G).
      blocks: prefill (bq, bkv).
      skip_zero_roll_stitch: skip the new-KV stitch of blocks whose roll is 0 (exact).
      out_head_norm_eps: when set, each head's output is RMS-normalized (weightless, this eps).
      sched: optional hoisted ``RpaSchedule`` from ``rpa_schedule``; generated inline if None.
      streams_fused: enable dual-MXU fused streaming + rolled KV-head loop on global tiles.
      valu_exp2_every: VALU BF16 exp2 offload cadence when ``streams_fused`` is True.
      stream_piece: keys per interleaved MXU piece (32 or 64) when ``streams_fused`` is True.

    Returns:
      (o in q's layout, o[0] token major; the updated whole pool).
    """
    head0_arr = jnp.reshape(jnp.asarray(head0, dtype=jnp.int32), (1,))
    return _rpa_group(
        q,
        kvn,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        head0_arr,
        sched,
        num_q_heads=num_q_heads,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        blocks=blocks,
        skip_zero_roll_stitch=skip_zero_roll_stitch,
        out_head_norm_eps=out_head_norm_eps,
        streams_fused=streams_fused,
        valu_exp2_every=valu_exp2_every,
        stream_piece=stream_piece,
    )
