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
_GLOBAL_BLOCKS = (1024, 1024)
_SWA_BLOCKS = (512, 512)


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
) -> configs.RpaConfigs:
    """The MIXED-pass configs of one sptp attention call (SEQ_ALONG_LANE, causal).

    blocks: prefill (bq, bkv); None takes _GLOBAL_BLOCKS / _SWA_BLOCKS by sliding_window."""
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
        transposed_tri=True,
        transposed_out_tok=True,
        guard_new_kv=True,
    )
    _, default_prefill = calculate_block_sizes(model_cfgs, serve_cfgs, vmem_limit_bytes)
    if blocks is None:
        blocks = _GLOBAL_BLOCKS if sliding_window is None else _SWA_BLOCKS
    bq_sz, bkv_sz = blocks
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


# jitted like the wrapper: one lowered computation per (heads, window) instead of a Mosaic
# compile per layer (inlined: ~530 s vs ~140 s for the 62-layer program)
def rpa_prepared(*args, **kw):
    """_rpa_prepared keyed on the SGLANG_TPU_RPA_* env the shared kernel reads, so a jit cache
    entry never outlives an env change (warm benchmark workers)."""
    env = tuple(
        sorted((k, v) for k, v in os.environ.items() if k.startswith("SGLANG_TPU_RPA_"))
    )
    return _rpa_prepared(*args, env=env, **kw)


@functools.partial(
    jax.jit,
    static_argnames=("num_q_heads", "sm_scale", "sliding_window", "env"),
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
    env: tuple,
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
