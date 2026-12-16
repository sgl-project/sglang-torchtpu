# SPDX-License-Identifier: Apache-2.0
"""In-place Pallas DMA scatter for K3 megakernel paged MLA KV cache.

Writes ``new_kv`` ``[T, 640]`` bf16 into ``mla_cache`` ``[num_pages, 64, 2, 640]`` bf16
in place (aliased HBM buffer, preserving the native ``T(2, 128)`` layout without
re-tiling or copying the full KV pool). Skips all unowned DCP tokens (``p_slot >= dummy``)
in SMEM so only owned pages (~1 page per 4096-token chunk under DCP32) touch HBM.
"""

from __future__ import annotations

import torch

_OP_NAME = "sglang_tpu_k3mk::mla_cache_scatter"
_OP = None


def _mla_scatter_kernel(
    p_pair_ref,       # [N_pairs] i32 (SMEM): local page slot for each aligned pair
    r_pair_ref,       # [N_pairs] i32 (SMEM): mla_row (0..63) for each aligned pair
    mask_pair_ref,    # [N_pairs] i32 (SMEM): bit0 = slot0 valid, bit1 = slot1 valid (0..3)
    dummy_ref,        # [1] i32 (SMEM): _dummy_local_slot (skip if p >= dummy)
    src_ref,          # [N_pairs, 2, 640] bf16 (HBM)
    kv_in_ref,        # [num_pages * 64, 2, 640] bf16 (HBM, aliased to kv_out_ref)
    kv_out_ref,       # [num_pages * 64, 2, 640] bf16 (HBM)
    pair_buf,         # VMEM((1, 2, 640), bf16)
    old_buf,          # VMEM((1, 2, 640), bf16)
    sem,              # SemaphoreType.DMA((2,))
):
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    del kv_in_ref
    dummy = dummy_ref[0]
    n_pairs = p_pair_ref.shape[0]
    slot_idx = jnp.arange(2, dtype=jnp.int32)[None, :, None]  # (1, 2, 1)

    @pl.loop(0, n_pairs)
    def _step(i):
        p = p_pair_ref[i]
        m = mask_pair_ref[i]

        @pl.when((p < dummy) & (m > 0))
        def _write():
            flat_r = p * 64 + r_pair_ref[i]
            rd_src = pltpu.make_async_copy(
                src_ref=src_ref.at[pl.ds(i, 1)],
                dst_ref=pair_buf,
                sem=sem.at[0],
            )
            rd_src.start()
            rd_src.wait()

            @pl.when(m < 3)
            def _partial():
                rd_old = pltpu.make_async_copy(
                    src_ref=kv_out_ref.at[pl.ds(flat_r, 1)],
                    dst_ref=old_buf,
                    sem=sem.at[1],
                )
                rd_old.start()
                rd_old.wait()
                # bit0 -> slot 0, bit1 -> slot 1
                keep_new = ((m >> slot_idx) & 1) != 0
                pair_buf[...] = jnp.where(keep_new, pair_buf[...], old_buf[...])

            wr = pltpu.make_async_copy(
                src_ref=pair_buf,
                dst_ref=kv_out_ref.at[pl.ds(flat_r, 1)],
                sem=sem.at[0],
            )
            wr.start()
            wr.wait()


def mla_cache_scatter_jax(
    mla_cache,
    new_kv_640,
    p_slot,
    mla_row,
    mla_slot,
    dummy_slot,
):
    """In-place scatter ``new_kv_640`` ``[T, 640]`` into ``mla_cache`` ``[P, 64, 2, 640]``."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    T = new_kv_640.shape[0]
    # Shift by 1 if token 0 lands in slot 1 (odd prefix) so every (2k, 2k+1) pair
    # aligns to (slot 0, slot 1) of the same (page, row).
    shift = mla_slot[0] & 1  # 0 or 1
    dummy = dummy_slot[0]
    # Build padded arrays of length T + 2 -> N_pairs = T // 2 + 1 aligned pairs.
    n_pad = T + 2
    n_pairs = n_pad // 2
    idx_out = jnp.arange(n_pad, dtype=jnp.int32) - shift
    in_bounds = (idx_out >= 0) & (idx_out < T)
    safe_idx = jnp.clip(idx_out, 0, T - 1)

    p_al = jnp.where(in_bounds, p_slot[safe_idx], dummy)
    r_al = jnp.where(in_bounds, mla_row[safe_idx], jnp.int32(0))
    # src_al: [N_pairs, 2, 640] bf16 (only 5 MB for T=4096)
    src_al = new_kv_640[safe_idx].reshape(n_pairs, 2, 640)

    p0 = p_al[0::2]
    p1 = p_al[1::2]
    r0 = r_al[0::2]
    r1 = r_al[1::2]
    v0 = p0 < dummy
    v1 = p1 < dummy
    p_pair = jnp.where(v0, p0, p1)
    r_pair = jnp.where(v0, r0, r1)
    mask_pair = v0.astype(jnp.int32) | (v1.astype(jnp.int32) << 1)

    flat = mla_cache.reshape((-1, 2, 640))
    out = pl.pallas_call(
        _mla_scatter_kernel,
        out_shape=jax.ShapeDtypeStruct(flat.shape, flat.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ),
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            scratch_shapes=(
                pltpu.VMEM((1, 2, 640), jnp.bfloat16),
                pltpu.VMEM((1, 2, 640), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            grid=(1,),
        ),
        input_output_aliases={5: 0},
        name="k3_mla_cache_scatter",
    )(p_pair, r_pair, mask_pair, dummy_slot, src_al, flat)
    return out.reshape(mla_cache.shape)


def get_mla_cache_scatter_op():
    """Torch custom op mutating ``mla_cache`` in place."""
    global _OP
    if _OP is not None:
        return _OP

    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    jax_kernel = _torch_pallas.custom_jax_kernel(
        mla_cache_scatter_jax,
        name="jax_k3_mla_cache_scatter",
        donate_argnums=(0,),
        input_output_aliases={0: 0},
        warn_deprecated=False,
    )

    @torch.library.custom_op(_OP_NAME, mutates_args=("mla_cache",), device_types=["tpu"])
    def mla_cache_scatter(
        mla_cache: torch.Tensor,
        new_kv_640: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        dummy_slot: torch.Tensor,
    ) -> None:
        with tpu_info_for_cpu_export():
            jax_kernel(mla_cache, new_kv_640, p_slot, mla_row, mla_slot, dummy_slot)

    @mla_cache_scatter.register_fake
    def _(
        mla_cache: torch.Tensor,
        new_kv_640: torch.Tensor,
        p_slot: torch.Tensor,
        mla_row: torch.Tensor,
        mla_slot: torch.Tensor,
        dummy_slot: torch.Tensor,
    ) -> None:
        return None

    _OP = mla_cache_scatter
    return _OP
