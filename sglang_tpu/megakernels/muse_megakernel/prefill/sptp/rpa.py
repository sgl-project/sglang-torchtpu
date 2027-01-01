# SPDX-License-Identifier: Apache-2.0
"""Batched RPA for the SP + TP prefill with q already in the kernel's layout and the raw output.

batched_rpa.wrapper.ragged_paged_attention relayouts q [T, H, D] to [Hkv, T, G / pack, pack, D128]
and the output back, about 3 ms per chunk of XLA copies for Muse; the sptp qkvg card writes that
layout itself. This mirrors the wrapper's prefill path for this one case (SEQ_ALONG_LANE KV, no
sink, no lse, no context parallel, causal) by its helpers; it duplicates the wrapper's config
assembly, so a shared seam would replace it if the layout is adopted."""

import dataclasses
import functools
import math
import os

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import configs, kernel, schedule, utils
from sglang_tpu.attention.pallas.batched_rpa.wrapper import calculate_block_sizes
from sglang_tpu.envs import envs as tpu_envs


def new_kv(k, v, page_size: int):
    """wrapper.prepare_inputs' SEQ_ALONG_LANE new-KV operand of fp8 k, v [T, Hkv, D]."""
    t, hkv, d = k.shape
    pack = utils.get_dtype_packing(k.dtype)
    lanes = pltpu.get_tpu_info().num_lanes
    sub = pltpu.get_tpu_info().num_sublanes
    dk = utils.align_to(d, sub * pack)
    tp = utils.align_to(t, max(lanes, page_size))
    kv = jnp.pad(
        jnp.concatenate([k, v], axis=-1).reshape(t, 2 * hkv, d),
        ((0, tp - t), (0, 0), (0, dk - d)),
    )
    return kv.reshape(tp, 2 * hkv, dk // pack, pack).transpose(1, 2, 3, 0)


# Prefill blocks (bq:bkv) of global / sliding-window layers.
# Global uses bkv=2048 (halving KV-loop iterations and doubling PV contraction depth)
# paired with rolled KV-head unmasked execution to stay under TPU7x's ~48.5K IMEM cliff.
# SWA uses bkv=1024 with per-sequence SWA page-phase alignment (schedule.use_swa_page_phase)
# and skip_pad_q_group=64 so packed multi-request batches skip padded query rows cleanly.
_GLOBAL_BLOCKS = (1024, 2048)
_SWA_BLOCKS = (512, 1024)
_DEFAULT_SKIP_PAD_Q_GROUP = 64


def _resolve_blocks(
    sliding_window: int | None, blocks: tuple[int, int] | None
) -> tuple[int, int]:
    """Resolve ``(bq, bkv)`` prefill blocks from explicit arg, env override, or defaults."""
    if blocks is not None:
        return blocks
    env_var = (
        tpu_envs.SGLANG_TPU_RPA_PREFILL_BLOCKS
        if sliding_window is None
        else tpu_envs.SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS
    )
    override = env_var.get()
    if override:
        bq_s, bkv_s = (int(x) for x in override.split(":"))
        return (bq_s, bkv_s)
    return _GLOBAL_BLOCKS if sliding_window is None else _SWA_BLOCKS


def _rpa_env_key() -> tuple[tuple[str, str], ...]:
    """Cache key over all ``SGLANG_TPU_RPA_*`` env vars read by the shared kernel."""
    return tuple(
        sorted((k, v) for k, v in os.environ.items() if k.startswith("SGLANG_TPU_RPA_"))
    )


def extend_distribution(distribution: jax.Array) -> jax.Array:
    """Every sequence in the MIXED range: [n, n, n] for n = distribution[2] sequences.

    prefill/sptp runs pure extend batches through the MIXED pass alone, and batched RPA's
    MIXED range is [0, distribution[0]); the submission's kernel ordered the ranges the other
    way round ([0, 0, n] for an extend batch), which here would run no sequence at all."""
    return jnp.full((3,), distribution[2], jnp.int32)


def rpa_configs(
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
    blocks: tuple[int, int] | None = None,
    skip_zero_roll_stitch: bool = True,
    out_head_norm_eps: float | None = None,
    streams_fused: bool = False,
) -> configs.RpaConfigs:
    """The MIXED-pass configs of one sptp attention call (SEQ_ALONG_LANE, causal).

    Args:
        num_q_heads: Query heads on this rank (16 for Muse Spark TP8).
        num_kv_heads: KV heads on this rank (2 for Muse Spark TP8).
        head_dim: Per-head dimension (64).
        total_q_tokens: Padded extend chunk token count.
        num_seqs: Static padded sequence slots in ``kv_lens``.
        num_page_indices: Flattened page table length.
        dtype_q: Query/output dtype (bf16).
        dtype_kv: KV pool dtype (fp8 e4m3fn).
        page_size: Tokens per KV cache page (256).
        sm_scale: Attention logit scale.
        sliding_window: Sliding window size in tokens, or None for global layers.
        vmem_limit_bytes: Target TPU VMEM capacity in bytes.
        blocks: Optional ``(bq_sz, bkv_sz)`` override.
        skip_zero_roll_stitch: Skip zero-roll new-KV stitch on page-aligned blocks.
        out_head_norm_eps: Optional weightless per-head output RMSNorm epsilon fused
            into ``transposed.store_tile``.
        streams_fused: Enable explicit dual-MXU fused streaming on global layers
            (default False; Mosaic dot_general dual-MXU scheduling is faster on TPU7x).
    """
    bq_sz, bkv_sz = _resolve_blocks(sliding_window, blocks)
    use_streams = bool(streams_fused) and sliding_window is None
    valu_every = tpu_envs.SGLANG_TPU_RPA_VALU_EXP2_EVERY.get()
    if valu_every is None:
        valu_every = 3
    stream_piece = tpu_envs.SGLANG_TPU_RPA_STREAM_PIECE.get()
    if stream_piece is None:
        stream_piece = 32
    model_cfgs = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        soft_cap=None,
        mask_value=jnp.finfo(dtype_q).min,
        has_attention_sink=False,
    )
    serve_cfgs = configs.ServingConfigs(
        num_seqs=num_seqs,
        num_page_indices=num_page_indices,
        total_q_tokens=total_q_tokens,
        dtype_q=dtype_q,
        dtype_kv=dtype_kv,
        dtype_out=dtype_q,
        page_size=page_size,
        scale_q=None,
        scale_k=1.0,
        scale_v=1.0,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        cache_only=False,
        skip_kv_write=False,
        return_lse=False,
        cp_group_size=None,
        skip_full_tile_mask=True,
        transposed=True,
        no_max=True,
        skip_pad_q=True,
        skip_pad_q_group=_DEFAULT_SKIP_PAD_Q_GROUP,
        transposed_tri=True,
        transposed_out_tok=True,
        transposed_kv_loop=use_streams,
        transposed_streams_fused=use_streams,
        transposed_valu_exp2_every=int(valu_every) if use_streams else 0,
        transposed_valu_exp2_unmasked=bool(
            tpu_envs.SGLANG_TPU_RPA_VALU_EXP2_UNMASKED.get()
        ),
        transposed_stream_piece=int(stream_piece) if use_streams else 32,
        guard_new_kv=True,
        skip_zero_roll_stitch=skip_zero_roll_stitch,
        out_head_norm_eps=out_head_norm_eps,
    )
    _, default_prefill = calculate_block_sizes(model_cfgs, serve_cfgs, vmem_limit_bytes)
    prefill_blocks = dataclasses.replace(
        default_prefill,
        bq_sz=bq_sz,
        bq_c_sz=math.gcd(bq_sz, default_prefill.bq_c_sz),
        bkv_sz=bkv_sz,
    )
    return configs.RpaConfigs(
        block=prefill_blocks,
        model=model_cfgs,
        serve=serve_cfgs,
        vmem_limit_bytes=vmem_limit_bytes,
        mode=configs.RpaCase.MIXED,
    )


def rpa_schedule(*args, **kw):
    """Build a hoisted RPA schedule keyed on ``SGLANG_TPU_RPA_*`` env vars."""
    return _rpa_schedule(*args, env=_rpa_env_key(), **kw)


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
        "out_head_norm_eps",
        "env",
    ),
)
def _rpa_schedule(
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
    out_head_norm_eps: float | None = None,
    env: tuple = (),
) -> schedule.RpaSchedule:
    """Compute one global or SWA schedule shared across all layers of that type."""
    del env  # cache key only
    cfgs = rpa_configs(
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
        out_head_norm_eps=out_head_norm_eps,
    )
    distribution = extend_distribution(distribution)
    return schedule.generate_rpa_metadata(
        cu_q_lens,
        kv_lens,
        distribution,
        cfgs=cfgs,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )


# jitted like the wrapper: one lowered computation per (heads, window) instead of a Mosaic
# compile per layer (inlined: ~530 s vs ~140 s for the 62-layer program)
def rpa_prepared(*args, **kw):
    """_rpa_prepared keyed on the SGLANG_TPU_RPA_* env the shared kernel reads, so a jit cache
    entry never outlives an env change (warm benchmark workers)."""
    return _rpa_prepared(*args, env=_rpa_env_key(), **kw)


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_q_heads",
        "sm_scale",
        "sliding_window",
        "out_head_norm_eps",
        "env",
    ),
)
def _rpa_prepared(
    q_hbm,
    k,
    v,
    kv_cache,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    num_q_heads: int,
    sm_scale: float,
    sliding_window: int | None,
    out_head_norm_eps: float | None = None,
    sched: schedule.RpaSchedule | None = None,
    env: tuple = (),
):
    """q_hbm [Hkv, T, G / pack, pack, D128] bf16 (pad lanes zero), fp8 k / v [T, Hkv, D] ->
    (o [Hkv, T, G / pack, pack, D128] bf16, kv_cache); o[0] holds the output token major."""
    del env  # cache key only
    t, hkv, d = k.shape
    queries = jax.ShapeDtypeStruct((t, num_q_heads, d), q_hbm.dtype)
    cfgs = rpa_configs(
        num_q_heads=num_q_heads,
        num_kv_heads=hkv,
        head_dim=d,
        total_q_tokens=t,
        num_seqs=kv_lens.shape[0],
        num_page_indices=page_indices.shape[0],
        dtype_q=q_hbm.dtype,
        dtype_kv=kv_cache.dtype,
        page_size=kv_cache.shape[4],
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        out_head_norm_eps=out_head_norm_eps,
    )
    distribution = extend_distribution(distribution)
    cfgs.validate_inputs(
        q=queries,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        cp_rank=None,
        kv_lens_global=None,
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
        q_hbm,
        new_kv(k, v, cfgs.serve.page_size),
        kv_cache,
        None,
        cfgs=cfgs,
        lse_hbm=None,
        cp_rank=None,
        kv_lens_global=None,
    )
    return o, kv_cache
