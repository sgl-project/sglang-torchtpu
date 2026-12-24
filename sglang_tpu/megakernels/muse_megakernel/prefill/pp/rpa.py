# SPDX-License-Identifier: Apache-2.0
"""Batched RPA of one KV head group of the PP prefill stage, in place on the serving KV pool.

The stage runs the kernel once per group of KV heads (all 16 at once overflow VMEM); each call
reads and writes its own rows of the layer's one SEQ_ALONG_LANE pool, never a copy of it."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import kernel, schedule
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa


@functools.partial(
    jax.jit,
    static_argnames=(
        "num_q_heads",
        "sm_scale",
        "sliding_window",
        "blocks",
        "skip_zero_roll_stitch",
        "out_head_norm_eps",
    ),
)
def rpa_group(
    q: jax.Array,
    kvn: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    head0: jax.Array,
    *,
    num_q_heads: int,
    sm_scale: float,
    sliding_window: int | None,
    blocks: tuple[int, int],
    skip_zero_roll_stitch: bool,
    out_head_norm_eps: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Causal prefill attention of the KV heads in kv cache rows [head0, head0 + 2 * Hkv).

    Args:
      q: [Hkv, T, G / pack, pack, D128] bf16 in the kernel's layout (pad lanes zero).
      kvn: u32 [groups, 2 * Hkv, D / kv_pack, Tp] new K / V of every group as 32-bit
        words (kv_pack fp8 head lanes of one token per word: the bytes of sptp
        rpa.new_kv's layout). The kernel reads group head0 // (2 * Hkv).
      kv_cache: the layer's whole pool [pages, 2 * num_kv_heads, D / kv_pack, kv_pack, page].
      head0: first kv cache row (axis 1) of the group, 2 * its first KV head. A run-time
        scalar, so the groups of a layer share one kernel.
      num_q_heads: q heads of this group (Hkv * G).
      blocks: prefill (bq, bkv).
      skip_zero_roll_stitch: skip the new-KV stitch of blocks whose roll is 0 (exact).
      out_head_norm_eps: when set, each head's output is RMS-normalized (weightless, this eps).

    Returns:
      (o in q's layout, o[0] token major; the updated whole pool).
    """
    hkv, t = q.shape[0], q.shape[1]
    head_dim = kv_cache.shape[2] * kv_cache.shape[3]
    if kvn.dtype != jnp.uint32 or kvn.shape[1:] != (2 * hkv, kv_cache.shape[2], t):
        raise ValueError(
            f"Expected u32 {kvn.shape=} == {('groups', 2 * hkv, kv_cache.shape[2], t)}."
        )
    cfgs = sprpa.rpa_configs(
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
    )
    cfgs = dataclasses.replace(
        cfgs,
        serve=dataclasses.replace(
            cfgs.serve,
            kv_cache_row_dynamic=True,
            new_kv_words=True,
            skip_zero_roll_stitch=skip_zero_roll_stitch,
            out_head_norm_eps=out_head_norm_eps,
        ),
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
        q,
        kvn,
        kv_cache,
        None,
        cfgs=cfgs,
        lse_hbm=None,
        cp_rank=None,
        kv_lens_global=None,
        kv_cache_row0=head0,
    )
    return o, kv_cache
