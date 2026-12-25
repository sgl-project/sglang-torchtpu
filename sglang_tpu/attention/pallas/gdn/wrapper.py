# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/gdn/v3/wrapper.py
# SGLang changes: packed SMEM metadata and packed KDA weights operands, the
# plain-decode compact path (no f32 copy, no row padding), and the batch
# padding to lcm(packing, INVERT_BLOCK).
# Synced with vllm-project/vllm-torchtpu#1927 (split state in/out windows)
# and #1999 (VMEM-sized decode and prefill tiles for GDN and KDA).

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.gdn import (
    compute_conv1d,
    compute_gdn,
    compute_kda,
    config,
    memory_ref,
    metadata,
    tiling,
    vmem_ldst,
)
from sglang_tpu.kda_layout import kda_packed_weights_shape


def _read_2d_bf16_row(qkv_slot_ref: jax.Ref, row_idx: jax.Array) -> jax.Array:
    """Reads one `[1, D]` fp32 row from `[1, vmem_rows, D]` bf16 VMEM ref."""
    sub_align = pltpu.get_tpu_info().num_sublanes * 2
    block_start = pl.multiple_of((row_idx // sub_align) * sub_align, sub_align)
    in_block = row_idx - block_start
    tile = qkv_slot_ref[0, pl.ds(block_start, sub_align), :].astype(jnp.float32)
    return vmem_ldst.shift_rows_up(tile, in_block)[:1]


def _update_per_seq_conv_state_2d_bf16(
    real_size: jax.Array,
    head_pad: jax.Array,
    prev_conv: jax.Array,  # [1, K_prev, 1, D]
    qkv_slot_ref: jax.Ref,  # [1, vmem_rows, D] bf16
    conv_state_out_slot_ref: jax.Ref,  # [1, 1, K_prev, 1, D] f32
    carry_conv_scratch_ref: jax.Ref | None,  # [1, K_prev, 1, D] f32
    cfg: config.GDNConfig,
) -> None:
    """Updates PER_SEQ conv state from 2D bf16 VMEM without compact [C+K, D]."""
    prev_k = cfg.prev_kernel_size
    if prev_k == 0:
        return

    def _read_prev_row(prev_idx: jax.Array) -> jax.Array:
        row = prev_conv[0, 0]
        for p_i in range(1, prev_k):
            row = jnp.where(prev_idx == p_i, prev_conv[0, p_i], row)
        return row

    def _read_qkv_row(qkv_idx: jax.Array) -> jax.Array:
        return _read_2d_bf16_row(qkv_slot_ref, head_pad + qkv_idx)

    def _partial_chunk() -> jax.Array:
        rows = []
        for k_idx in range(prev_k):
            src = real_size + k_idx
            from_prev = src < prev_k
            prev_idx = jnp.minimum(src, prev_k - 1)
            qkv_idx = jnp.maximum(src - prev_k, 0)
            rows.append(
                jax.lax.cond(
                    from_prev,
                    functools.partial(_read_prev_row, prev_idx),
                    functools.partial(_read_qkv_row, qkv_idx),
                )
            )
        return jnp.stack(rows, axis=0)[None, None, ...]

    def _full_chunk() -> jax.Array:
        rows = [
            _read_2d_bf16_row(
                qkv_slot_ref, head_pad + (cfg.chunk_size - prev_k + k_idx)
            )
            for k_idx in range(prev_k)
        ]
        return jnp.stack(rows, axis=0)[None, None, ...]

    new_conv_state = jax.lax.cond(
        real_size == cfg.chunk_size,
        _full_chunk,
        _partial_chunk,
    )
    # Write unconditionally: radix snapshots copy out conv_state_out_slot_ref
    # on intermediate tiles too (StateOutBufferedRef.copy_out).
    conv_state_out_slot_ref[...] = new_conv_state
    if carry_conv_scratch_ref is not None:
        carry_conv_scratch_ref[...] = new_conv_state[:, -1]


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Array,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Array,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Array,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Array,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Array,  # [seq, 1, num_v_heads, kq_head, v_head]
    # Outputs.
    out_slot_ref: jax.Array,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Array,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Array,  # [seq, window, num_v_heads, kq, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
    g_slot_ref: jax.Array | None = None,
):
    """Orchestrates computation of Conv1D and GDN for a single tile.

    This kernel acts as a facade adhering to strict separation of concerns. It
    operates VMEM reference without knowledge on DMA logic. Furthermore, the
    kernel invokes vmem_ldst to pre-processes data needed for compute and
    invokes compute_conv1d and compute_gdn for actual compute.

    Args:
        qkv_slot_ref: qkv VMEM ref that stores data loaded from HBM.
        b_slot_ref: b VMEM ref that stores data loaded from HBM.
        a_slot_ref: a VMEM ref that stores data loaded from HBM.
        conv_state_in_slot_ref: Convolution state VMEM ref loaded from HBM.
        recurrent_in_slot_ref: Recurrent state VMEM ref loaded from HBM.
        out_slot_ref: Output VMEM ref that will be used for VMEM to HBM write.
        conv_state_out_slot_ref: Convolution state VMEM ref written to HBM.
        recurrent_out_slot_ref: Recurrent state VMEM ref written to HBM.
        metadata_ref: Metadata reference containing grid and sequence mappings.
        weights_ref: Weight references for Conv1D and GDN in VMEM.
        carry_conv_scratch_ref: Optional VMEM scratch reference for inter-tile
            convolution carry.
        carry_recurrent_scratch_ref: Optional VMEM scratch reference for inter-tile
            recurrent state carry.
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
    """

    if p_id is None:
        p_id = pl.program_id(0)
    if cfg.packed_weights:
        weights_ref = memory_ref.unpack_kda_weights(weights_ref, cfg)

    is_2d_bf16_ref = qkv_slot_ref.ndim == 3 and qkv_slot_ref.dtype == jnp.bfloat16
    head_pad = None
    if is_2d_bf16_ref:
        # 2D bf16 prefill path: inputs stream directly from HBM in native
        # T(8,128)(2,1) layout without an f32 upcast or [T, 1, D] relayout.
        # Tighten VMEM live ranges:
        # 1) Load only prev_conv first (defer 4 MiB prev_recurrent until
        #    chunked_fn),
        # 2) Update conv state before loading/convolving qkv strips,
        # 3) Fuse 2D bf16 strip load + Conv1D + SiLU head-by-head so raw
        #    strips never overlap q_large/k_large/v_large.
        assert not cfg.use_recurrent and cfg.seq_tile_size == 1
        assert cfg.state_plan is None
        real_sizes, prev_conv, _ = vmem_ldst.load_and_select_states(
            metadata_ref=metadata_ref,
            p_id=p_id,
            conv_state_in_slot_ref=conv_state_in_slot_ref,
            recurrent_in_slot_ref=None,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            carry_recurrent_scratch_ref=None,
            cfg=cfg,
        )
        sub_align = pltpu.get_tpu_info().num_sublanes * 2
        head_pad = metadata_ref.p_id_to_r_base[p_id, 0] % sub_align

        _update_per_seq_conv_state_2d_bf16(
            real_size=real_sizes[0],
            head_pad=head_pad,
            prev_conv=prev_conv,
            qkv_slot_ref=qkv_slot_ref,
            conv_state_out_slot_ref=conv_state_out_slot_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            cfg=cfg,
        )

        conv_bias = None
        if weights_ref.conv.bias is not None:
            conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

        # Load each tap row directly from VMEM as [1, dim] f32 so Mosaic gives
        # it a sublane-replicated layout for direct broadcast against [C, D].
        conv_weight_taps = [
            (
                weights_ref.conv.weight[k : k + 1, :]
                if weights_ref.conv.weight.ndim == 2
                else weights_ref.conv.weight[k, :, :]
            ).astype(jnp.float32)
            for k in range(cfg.kernel_size)
        ]

        def _conv_silu_2d_heads(
            num_heads: int, head_dim: int, col_base: int, *, aligned: bool
        ) -> jax.Array:
            qkv_slot = qkv_slot_ref.at[0]
            out_heads = []
            for h in range(num_heads):
                col_start = col_base + h * head_dim
                col_end = col_start + head_dim
                raw_strip = vmem_ldst.load_2d_bf16_strip(
                    qkv_slot,
                    head_pad,
                    cfg.chunk_size,
                    col_start,
                    col_end,
                    aligned=aligned,
                )
                weight_taps = [w[:, col_start:col_end] for w in conv_weight_taps]
                bias_strip = (
                    conv_bias[col_start:col_end] if conv_bias is not None else None
                )
                out_heads.append(
                    compute_conv1d.causal_conv1d_2d_silu_strip(
                        qkv_strip_2d=raw_strip,
                        prev_conv_strip=prev_conv[0, :, :, col_start:col_end],
                        weight_taps=weight_taps,
                        bias_strip=bias_strip,
                        cfg=cfg,
                        roll_fn=pltpu.roll,
                    )
                )
            return jnp.stack(out_heads, axis=0)[None, ...]

        def _load_2d_activations(aligned: bool):
            q_large = _conv_silu_2d_heads(
                cfg.num_kq_heads, cfg.kq_head_dim, 0, aligned=aligned
            )
            k_large = _conv_silu_2d_heads(
                cfg.num_kq_heads, cfg.kq_head_dim, cfg.kq_dim_size, aligned=aligned
            )
            v_large = _conv_silu_2d_heads(
                cfg.num_v_heads, cfg.v_head_dim, 2 * cfg.kq_dim_size, aligned=aligned
            )
            b_large, a_large = vmem_ldst.load_ba_2d_bf16(
                b_slot_ref, a_slot_ref, head_pad, cfg, aligned=aligned
            )
            return q_large, k_large, v_large, b_large, a_large

        q_large, k_large, v_large, b_large, a_large = jax.lax.cond(
            head_pad == 0,
            lambda: _load_2d_activations(aligned=True),
            lambda: _load_2d_activations(aligned=False),
        )

        # Prepare gdn weights and recurrent state right before chunked compute.
        if cfg.is_kda:
            a_log = weights_ref.gdn.a_log[...]
            dt_bias = weights_ref.gdn.dt_bias[...]
        else:
            padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
            a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
            dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

        prev_recurrent = vmem_ldst.load_and_select_recurrent_state(
            metadata_ref=metadata_ref,
            p_id=p_id,
            recurrent_in_slot_ref=recurrent_in_slot_ref,
            carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
            cfg=cfg,
        )

        chunked_fn = compute_kda.chunked_kda if cfg.is_kda else compute_gdn.chunked_gdn
        out, new_recurrent_state = chunked_fn(
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )
    else:
        # Prepare states.
        real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
            metadata_ref=metadata_ref,
            p_id=p_id,
            conv_state_in_slot_ref=conv_state_in_slot_ref,
            recurrent_in_slot_ref=recurrent_in_slot_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
            cfg=cfg,
        )

        # Step 1: Conv1D.
        # NOTE: Conv1D requires performing sliding window where inputs are slided
        # across rows. If typical 2D layout was used, multiple rows are stored in a
        # single register which necessitate costly shuffling for every sliding.
        # Therefore, it is extremely important to leverage compact layout that
        # ensures 1 register only stores data from 1 row.
        qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
        qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)

        # Prepare conv1d weights.
        conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
        conv_bias = None
        if weights_ref.conv.bias is not None:
            conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

        qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
            real_sizes=real_sizes,
            lhs=qkv_in_compact,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=cfg,
        )

        if cfg.state_plan is None:
            conv_state_out_slot_ref[...] = new_conv_state
        else:
            # External source tiles: encode each window position's checkpoint
            # through the region's typed view; copy_out pushes the raw bytes
            # of the valid checkpoints back to the source.
            for idx in range(cfg.seq_tile_size):
                for t in range(cfg.window_size):
                    args = (
                        conv_state_out_slot_ref.at[idx, t],
                        cfg.state_plan.conv,
                        new_conv_state[idx, t],
                    )
                    if carry_conv_scratch_ref is None:
                        vmem_ldst.store_state_region(*args)
                    else:
                        # copy_out only DMAs the tile that ends a sequence.
                        pl.when(metadata_ref.p_id_is_last_tile[p_id, idx])(
                            functools.partial(vmem_ldst.store_state_region, *args)
                        )
        if carry_conv_scratch_ref is not None:
            # The next tile resumes from the state after this tile's last token,
            # which is the final checkpoint.
            carry_conv_scratch_ref[...] = new_conv_state[:, -1]

        # Apply activation function.
        qkv_out_compact = jax.nn.silu(qkv_out_compact)
        if cfg.is_kda and cfg.window_size > 1:
            # The one-token K3 decode kernel stores the post-SiLU activation in
            # the model activation dtype before promoting it for the recurrent
            # math. Preserve that numerical contract for a fused verify window;
            # otherwise its target logits can drift solely because the KDA window
            # keeps this intermediate in fp32.
            qkv_out_compact = qkv_out_compact.astype(cfg.dtypes.act_out).astype(
                jnp.float32
            )

        # Step 2: GDN.

        # Prepare gdn weights.
        if cfg.is_kda:
            # KDA reshapes these per (head, channel) rather than padding out to
            # a lane multiple over heads.
            a_log = weights_ref.gdn.a_log[...]
            dt_bias = weights_ref.gdn.dt_bias[...]
        else:
            padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
            a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
            dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

        # NOTE: Ideally, we want to move this branching logic into gdn.py. However,
        # load_activation_as_compact and load_activation_as_large leverages vmem ldst.
        # Passing refs into gdn.py breaks strict separation of concerns.
        if cfg.use_recurrent:
            q_compact, k_compact, v_compact, b_compact, a_compact = (
                vmem_ldst.load_activation_as_compact(
                    qkv_vreg=qkv_out_compact,
                    qkv_vmem_ref=qkv_slot_ref,
                    b_vmem_ref=b_slot_ref,
                    a_vmem_ref=a_slot_ref,
                    cfgs=cfg,
                )
            )

            if (
                cfg.is_kda
                and cfg.state_plan is None
                and carry_recurrent_scratch_ref is None
            ):
                # Stream each verify checkpoint directly into
                # recurrent_out_slot_ref inside the batched token loop so earlier
                # checkpoints die immediately and no recurrent state stays live
                # across o_norm.
                out, new_recurrent_state = compute_kda.recurrent_kda(
                    q_compact=q_compact,
                    k_compact=k_compact,
                    v_compact=v_compact,
                    b_compact=b_compact,
                    a_compact=a_compact,
                    state_prev=prev_recurrent,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    cfg=cfg,
                    real_sizes=real_sizes,
                    state_out_ref=recurrent_out_slot_ref,
                )
            else:
                recurrent_fn = (
                    compute_kda.recurrent_kda
                    if cfg.is_kda
                    else compute_gdn.recurrent_gdn
                )
                out, new_recurrent_state = recurrent_fn(
                    q_compact=q_compact,
                    k_compact=k_compact,
                    v_compact=v_compact,
                    b_compact=b_compact,
                    a_compact=a_compact,
                    state_prev=prev_recurrent,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    cfg=cfg,
                    real_sizes=real_sizes,
                )

        else:
            chunked_fn = (
                compute_kda.chunked_kda if cfg.is_kda else compute_gdn.chunked_gdn
            )
            q_large, k_large, v_large, b_large, a_large = (
                vmem_ldst.load_activation_as_large(
                    qkv_vreg=qkv_out_compact,
                    qkv_vmem_ref=qkv_slot_ref,
                    b_vmem_ref=b_slot_ref,
                    a_vmem_ref=a_slot_ref,
                    cfgs=cfg,
                )
            )

            out, new_recurrent_state = chunked_fn(
                q_large=q_large,
                k_large=k_large,
                v_large=v_large,
                b_large=b_large,
                a_large=a_large,
                state_prev=prev_recurrent,
                a_log=a_log,
                dt_bias=dt_bias,
                cfg=cfg,
                real_sizes=real_sizes,
            )

    # Store recurrent state first so its live range ends before loading
    # g_slot_ref and running the fused o_norm output epilogue. When the KDA
    # recurrence streamed its checkpoints directly into recurrent_out_slot_ref,
    # new_recurrent_state is None and there is nothing left to store.
    if new_recurrent_state is not None:
        if cfg.state_plan is None:
            recurrent_out_slot_ref[...] = new_recurrent_state.astype(
                recurrent_out_slot_ref.dtype
            )
        else:
            for idx in range(cfg.seq_tile_size):
                for t in range(cfg.window_size):
                    args = (
                        recurrent_out_slot_ref.at[idx, t],
                        cfg.state_plan.recurrent,
                        new_recurrent_state[idx, t],
                    )
                    if carry_recurrent_scratch_ref is None:
                        vmem_ldst.store_state_region(*args)
                    else:
                        pl.when(metadata_ref.p_id_is_last_tile[p_id, idx])(
                            functools.partial(
                                vmem_ldst.store_state_region, *args
                            )
                        )

        if carry_recurrent_scratch_ref is not None:
            carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]

    # Store output to vmem (with optional fused sigmoid-gated RMSNorm).
    if cfg.onorm_eps is not None and g_slot_ref is not None:
        # Preserve FusedRMSNormGated.forward_native (activation="sigmoid")
        # rounding contract: round attention output to act_out dtype before
        # promoting to fp32 for RMSNorm + sigmoid gating.
        y = out.astype(out_slot_ref.dtype).astype(jnp.float32)
        rstd = jax.lax.rsqrt(
            jnp.mean(y * y, axis=-1, keepdims=True) + cfg.onorm_eps
        )
        onorm_w = weights_ref.gdn.onorm_w[...].astype(jnp.float32)[
            None, None, :, :
        ]
        if g_slot_ref.ndim == 3 and g_slot_ref.dtype == jnp.bfloat16:
            assert head_pad is not None
            g = jax.lax.cond(
                head_pad == 0,
                lambda: vmem_ldst.load_onorm_gate_2d_bf16(
                    g_slot_ref, head_pad, cfg, aligned=True
                ),
                lambda: vmem_ldst.load_onorm_gate_2d_bf16(
                    g_slot_ref, head_pad, cfg, aligned=False
                ),
            )
        else:
            g = g_slot_ref[...].astype(jnp.float32)
        out = y * rstd * onorm_w * jax.nn.sigmoid(g)
    out_slot_ref[...] = out.astype(out_slot_ref.dtype)


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    _: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    onorm_gate_ref: jax.Array | None,
    # Outputs.
    out_ref: jax.Array,
    conv_state_out_ref: jax.Array,
    recurrent_state_out_ref: jax.Array,
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    *,
    cfg: config.GDNConfig,
    metadata_layout: tuple | None = None,
):
    """Setup memory allocations and emit pipeline for running inner_kernel."""
    if metadata_layout is not None:
        metadata_ref = memory_ref.unpack_metadata(metadata_ref, metadata_layout)

    if cfg.state_plan is not None:
        # Both state regions stream from/to the single external source ref,
        # which rides the conv-state input/output slots.
        recurrent_state_ref = conv_state_ref
        recurrent_state_out_ref = conv_state_out_ref

    (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    ) = memory_ref.create_allocs(
        metadata_ref=metadata_ref,
        qkv_ref=qkv_ref,
        b_ref=b_ref,
        a_ref=a_ref,
        out_ref=out_ref,
        conv_state_ref=conv_state_ref,
        recurrent_state_ref=recurrent_state_ref,
        cfg=cfg,
    )

    num_tiles = metadata_ref.num_tiles[...]

    in_allocs = [qkv_alloc, b_alloc, a_alloc, conv_in_alloc, recurrent_in_alloc]
    in_refs = [qkv_ref, b_ref, a_ref, conv_state_ref, recurrent_state_ref]
    if onorm_gate_ref is not None:
        g_alloc = memory_ref.create_onorm_gate_alloc(
            metadata_ref=metadata_ref,
            onorm_gate_ref=onorm_gate_ref,
            cfg=cfg,
        )
        in_allocs.append(g_alloc)
        in_refs.append(onorm_gate_ref)

        def _body(
            qkv_slot_ref,
            b_slot_ref,
            a_slot_ref,
            conv_state_in_slot_ref,
            recurrent_in_slot_ref,
            g_slot_ref,
            out_slot_ref,
            conv_state_out_slot_ref,
            recurrent_out_slot_ref,
            metadata_ref,
            weights_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
        ):
            return inner_kernel(
                qkv_slot_ref,
                b_slot_ref,
                a_slot_ref,
                conv_state_in_slot_ref,
                recurrent_in_slot_ref,
                out_slot_ref,
                conv_state_out_slot_ref,
                recurrent_out_slot_ref,
                metadata_ref,
                weights_ref,
                carry_conv_scratch_ref,
                carry_recurrent_scratch_ref,
                cfg=cfg,
                g_slot_ref=g_slot_ref,
            )
    else:
        _body = functools.partial(inner_kernel, cfg=cfg)

    allocs = (*in_allocs, out_alloc, conv_out_alloc, recurrent_out_alloc)

    pipeline_func = pltpu.emit_pipeline(
        body=_body,
        grid=(num_tiles,),
        in_specs=tuple(a.spec for a in in_allocs),
        out_specs=(
            out_alloc.spec,
            conv_out_alloc.spec,
            recurrent_out_alloc.spec,
        ),
    )

    @pl.with_scoped(allocations=allocs)
    def _run(allocations):
        pipeline_func(
            *in_refs,
            out_ref,
            conv_state_out_ref,
            recurrent_state_out_ref,
            scratches=(
                metadata_ref,
                weights_ref,
                carry_conv_scratch_ref,
                carry_recurrent_scratch_ref,
            ),
            allocations=allocations,
        )

    _run()


@jax.jit(
    donate_argnames=("conv_state", "recurrent_state", "state_source"),
    static_argnames=(
        "n_kq",
        "n_v",
        "d_k",
        "d_v",
        "kernel_size",
        "num_spec_tokens",
        "decode_tile_size",
        "mixed_tile_size",
        "max_mixed_tile_size",
        "batched_only",
        "prefill_only",
        "recurrent_scan",
        "zero_initialize_out",
        "compute_precision",
        "state_plan",
        "attention_mode",
        "gate_lower_bound",
        "onorm_eps",
    ),
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    conv_state: jax.Array | None,  # [num_seqs + 1, kernel_size - 1, (1,) dim_size]
    recurrent_state: jax.Array | None,  # [num_seqs + 1, nv, dk, dv]
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    state_source: jax.Array | None = None,
    state_plan: config.StateSourcePlan | None = None,
    num_spec_tokens: int = 0,
    batched_only: bool = False,
    prefill_only: bool = False,
    recurrent_scan: bool = False,
    track_indices: jax.Array | None = None,
    track_end: jax.Array | None = None,
    zero_initialize_out: bool = True,
    packed_weights: jax.Array | None = None,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    max_mixed_tile_size: int | None = None,
    onorm_gate: jax.Array | None = None,
    onorm_eps: float | None = None,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array] | tuple[jax.Array, jax.Array]:
    """Perform conv1d and gdn in a single fused kernel.

    Args:
        qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
            where `dim_size = n_kq * d_k * 2 + n_v * d_v`. `qkv`, `b` and `a`
            may differ in dtype: they are upcast to f32 up front, except on a
            plain decode (`batched_only`, no spec tokens, dense states) with
            one shared dtype, whose compact load path upcasts in-kernel.
        b: b tensor (for beta) of shape [batch_size, n_v].
        a: a tensor (for g) of shape [batch_size, n_v].
        conv_state: Convolution state cache tensor of shape [num_seqs + 1,
            kernel_size - 1, dim_size], or the kernel-native rank-4 [num_seqs + 1,
            kernel_size - 1, 1, dim_size] that skips a pool relayout, containing
            the last (kernel_size - 1) tokens from the last sequence invocation.
            The first slot is a null block used for padded or invalid tokens. It
            may contain garbage data if it is a first invocation of a sequence.
            None when `state_source` carries the states.
        recurrent_state: Recurrent state cache tensor of shape [num_seqs + 1, n_v,
            d_k, d_v]. The first slot is a null block used for padded or invalid
            tokens. It may contain garbage data if it is a first invocation of a
            sequence. None when `state_source` carries the states.
        conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
        conv_bias: Optional convolution bias tensor of shape [dim_size].
        a_log: a_log tensor of shape [n_v].
        dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose
            gate is per-channel. Kept 2D rather than flattened because the
            KDA path reshapes it to broadcast over (head, channel), and
            Mosaic rejects that shape cast from a flat vector
            ("infer-vector-layout: unsupported shape cast").
        query_start_loc: Start locations of sequences of shape [num_seqs + 1].
        state_indices: Indices mapping sequences to state cache slots of shape
            [num_seqs]. With speculative decoding these are the *base* slots
            of per-request groups of `num_spec_tokens + 1` consecutive slots.
        distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
            mixed_end]. With `num_spec_tokens > 0`, the first segment holds
            speculative verify windows of up to `num_spec_tokens + 1` tokens
            rather than 1-token decodes.
        seq_lens: Sequence lengths for each sequence of shape [num_seqs].
        read_offsets: Optional [num_seqs] int32 — per-sequence state read
            offset (num_accepted - 1 from the last verify step). Windowed
            sequences read their initial state from
            `state_indices[s] + read_offsets[s]` and write one checkpoint
            per window position to `state_indices[s] + t`. Required when
            `num_spec_tokens > 0`.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Key/query dimension.
        d_v: Value dimension.
        kernel_size: Convolution kernel size.
        attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
            per-channel one. Selects which compute path runs.
        gate_lower_bound: KDA only, and must be negative. `None` gives the
            unbounded gate `-exp(A_log) * softplus(g + dt_bias)`
            (Kimi-Linear-48B); a float gives the bounded
            `gate_lower_bound * sigmoid(exp(A_log) * (g + dt_bias))` (every K3
            variant, at -5.0). Different functions of the same weights, so a
            mismatch with the model's KDA config silently changes the decay.
        state_source: Optional indexed external state source (e.g. the unified
            KV pool) replacing the dense state tensors: both state regions are
            streamed between it and the kernel pipeline per `state_plan`, with
            `state_indices` addressing source block windows. Donated and
            returned in place of the dense states.
        state_plan: Static copy-plan describing the source's state regions.
            Must be set iff `state_source` is set.
        num_spec_tokens: Number of speculative draft tokens (0 gives the
            plain 1-token-per-sequence decode path).
        batched_only: Run only the leading decode/verify segment.
        prefill_only: Run only PER_SEQ, leaving decode/verify checkpoints
            untouched. Mutually exclusive with batched_only.
        recurrent_scan: Run the token-recurrent scan on every tile instead of
            the chunked solve.
        packed_weights: KDA only, no conv bias: conv weight, dt_bias and a_log
            packed into one f32 array (kda_layout.kda_packed_weights_shape),
            used instead of `conv_weight` / `dt_bias` / `a_log`.
        track_indices: Optional int32 tensor of shape [num_seqs], in the same
            sequence order as state_indices. Each entry is a physical slot in
            both dense state caches for a radix-cache snapshot, separate from
            the request's active state slot. Supply together with track_end;
            unsupported with state_source or speculative decoding. Disabled
            rows must still use an in-bounds slot; null slot 0 serves padding.
        track_end: Optional int32 tensor of shape [num_seqs]. Each entry is the
            exclusive token offset in the packed qkv input at which to save
            both convolution and recurrent state into track_indices. Use -1
            to disable a row. An enabled boundary must coincide with the end
            of a nonempty kernel tile; it may precede the end of the prefill.
        zero_initialize_out: Whether to zero-initialize the output buffer before
            executing non-batched sequences.
        compute_precision: Computation precision dtype.
        decode_tile_size: Optional tile size override along the sequence
            dimension for decode/verify sequences. When None, sized dynamically
            by `tiling.get_tile_sizes`.
        mixed_tile_size: Optional tile size override along the token/chunk
            dimension for prefill/mixed sequences. When None, sized dynamically
            by `tiling.get_tile_sizes`.

    Returns:
        (new_conv_state, new_recurrent_state): Updated convolution state cache and
            recurrent state cache tensors. With a state source: the updated
            source (aliased in place) instead of the state pair.
        out: Fused output tensor.
    """
    # TODO(kyuyeunk): Support bf16
    act_out_dtype = qkv.dtype
    pooled = state_plan is not None
    if pooled:
        assert conv_state is None and recurrent_state is None
        assert state_source is not None
        # Checkpoints are individually addressable source blocks; without
        # the index array they would all alias onto the slot's own block.
        assert num_spec_tokens == 0 or ckpt_indices is not None, (
            "num_spec_tokens > 0 requires ckpt_indices"
        )
    else:
        assert state_source is None
        conv_out_dtype = conv_state.dtype
        recurrent_out_dtype = recurrent_state.dtype
        conv_state = conv_state.astype(jnp.float32)

    # Plain decode only reads activations on the compact path, which upcasts
    # on load; skipping the f32 copy (for one shared input dtype) and the row
    # padding is bit-identical. Pure prefill on dense bf16 states can likewise
    # keep 2D bf16 inputs in HBM (native T(8,128)(2,1)) and upcast in-kernel
    # once mixed_tile_size is checked below. The output zero fill stays: the
    # kernel writes only the first distribution[0] rows, and padding rows (even
    # the only row, e.g. an idle DP-attention rank run as a one-row decode) feed
    # residual / MoE / collectives downstream, so they must be finite.
    decode_only = batched_only and num_spec_tokens == 0 and not pooled
    keep_decode_dtype = decode_only and qkv.dtype == b.dtype == a.dtype
    prefill_bf16_candidate = (
        prefill_only
        and not pooled
        and not recurrent_scan
        and qkv.dtype == jnp.bfloat16
        and b.dtype == jnp.bfloat16
        and a.dtype == jnp.bfloat16
    )
    if not keep_decode_dtype and not prefill_bf16_candidate:
        qkv = qkv.astype(jnp.float32)
        b = b.astype(jnp.float32)
        a = a.astype(jnp.float32)

    # Step 1: Validate inputs.
    is_kda = attention_mode == config.AttentionMode.KDA
    if gate_lower_bound is not None:
        if not is_kda:
            raise ValueError(
                "gate_lower_bound only applies to KDA; got "
                f"attention_mode={attention_mode}."
            )
        # The chunked solve needs every causal exponent g_r - g_t to stay
        # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
        # for a negative bound.
        if gate_lower_bound >= 0:
            raise ValueError(
                "gate_lower_bound must be negative (it bounds a log-decay); "
                f"got {gate_lower_bound}. A non-negative bound makes the gate "
                "increase along the chunk, which this kernel does not "
                "support."
            )

    if (track_indices is None) != (track_end is None):
        raise ValueError("track_indices and track_end must be supplied together")
    if (onorm_gate is None) != (onorm_eps is None):
        raise ValueError("onorm_gate and onorm_eps must be supplied together")
    if onorm_eps is not None and (not is_kda or packed_weights is None):
        raise ValueError("Fused o_norm requires KDA with packed_weights")
    if track_indices is not None and (state_source is not None or num_spec_tokens):
        raise ValueError("Radix snapshots require dense, non-speculative states")
    num_seqs = state_indices.size
    batch_size, dim = qkv.shape
    assert conv_weight.shape == (dim, 1, kernel_size)
    if conv_bias is not None:
        assert conv_bias.shape == (dim,)
    assert query_start_loc.shape == (num_seqs + 1,)
    assert state_indices.shape == (num_seqs,)
    assert distribution.shape == (3,)
    if num_spec_tokens > 0:
        assert read_offsets is not None, (
            "read_offsets is required when num_spec_tokens > 0"
        )
    if read_offsets is None:
        read_offsets = jnp.zeros((num_seqs,), dtype=jnp.int32)
    assert read_offsets.shape == (num_seqs,)
    read_offsets = read_offsets.astype(jnp.int32)
    if ckpt_indices is not None:
        # One source block per checkpoint (vLLM's ssm_state_indices scheme):
        # checkpoint t of sequence s lives at block ckpt_indices[s, t], so
        # the pool block only ever has to hold a single state.
        assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1), (
            ckpt_indices.shape,
            num_seqs,
            num_spec_tokens,
        )
        ckpt_indices = ckpt_indices.astype(jnp.int32)
    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    sub_align = num_sublanes * 2
    packing = 4 // qkv.dtype.itemsize
    # Preserve SGLang's ragged-prefill fix: the triangular inverse operates
    # on whole blocks. Packing alignment alone truncates a 40-token chunk.
    batch_align = (
        1
        if decode_only
        else math.lcm(
            sub_align if prefill_bf16_candidate else packing,
            compute_gdn.INVERT_BLOCK,
        )
    )
    padded_batch_size = pl.cdiv(batch_size, batch_align) * batch_align
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1
    decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

    decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
        batch_size=batch_size,
        num_seqs=num_seqs,
        padded_batch_size=padded_batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        conv_state_dim_size=dim if conv_state is None else conv_state.shape[-1],
        act_out_dtype=act_out_dtype,
        recurrent_state_dtype=(
            jnp.float32 if recurrent_state is None else recurrent_state.dtype
        ),
        num_lanes=num_lanes,
        decode_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(
            window_size
        ),
        mixed_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(),
        window_size=window_size,
        decode_tile_size=decode_tile_size,
        mixed_tile_size=mixed_tile_size,
        attention_mode=attention_mode,
        max_mixed_tile_size=max_mixed_tile_size,
        num_sublanes=num_sublanes,
    )
    decode_state_out_buffers = 2
    if not pooled:
        decode_state_out_buffers = tiling.calculate_decode_state_out_buffers(
            tile_b=decode_tile_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_state.shape[-1],
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state.dtype,
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=decode_vmem_limit_bytes,
            kernel_size=kernel_size,
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )

    use_2d_bf16 = (
        prefill_bf16_candidate
        and batch_size >= sub_align
        and dim % num_lanes == 0
        and d_k % num_lanes == 0
        and d_v % num_lanes == 0
        and mixed_tile_size >= max(sub_align, kernel_size)
        and mixed_tile_size % sub_align == 0
    )
    if prefill_bf16_candidate and not use_2d_bf16:
        qkv = qkv.astype(jnp.float32)
        b = b.astype(jnp.float32)
        a = a.astype(jnp.float32)

    act_in_dtype = qkv.dtype
    assert a.dtype == b.dtype == qkv.dtype == act_in_dtype

    batch_padding_size = padded_batch_size - batch_size
    num_v_padding_size = aligned_num_v_heads - n_v
    # KDA's gate carries d_k channels per value head, so it pads out to a
    # lane multiple of n_v * d_k rather than of n_v.
    gate_dim = n_v * d_k if is_kda else n_v
    gate_padding_size = (pl.cdiv(gate_dim, num_lanes) * num_lanes) - gate_dim
    if use_2d_bf16:
        if batch_padding_size > 0:
            qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
        if batch_padding_size > 0 or num_v_padding_size > 0:
            b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
        if batch_padding_size > 0 or gate_padding_size > 0:
            a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))
    else:
        qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
        b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
        a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))

        qkv = qkv.reshape(padded_batch_size, 1, -1)
        b = b.reshape(padded_batch_size, 1, -1)
        a = a.reshape(padded_batch_size, 1, -1)
    if onorm_gate is not None:
        assert onorm_gate.shape[0] == batch_size, (onorm_gate.shape, batch_size)
        if use_2d_bf16:
            onorm_gate = onorm_gate.reshape(batch_size, n_v * d_v)
            if onorm_gate.dtype != act_out_dtype:
                onorm_gate = onorm_gate.astype(act_out_dtype)
            if batch_padding_size > 0:
                onorm_gate = jnp.pad(
                    onorm_gate, ((0, batch_padding_size), (0, 0))
                )
        else:
            onorm_gate = onorm_gate.reshape(batch_size, n_v, d_v)
            if onorm_gate.dtype != act_out_dtype:
                onorm_gate = onorm_gate.astype(act_out_dtype)
            if batch_padding_size > 0:
                onorm_gate = jnp.pad(
                    onorm_gate, ((0, batch_padding_size), (0, 0), (0, 0))
                )

    # Step 3: States and weights pre-processing.
    # TODO(kyuyeunk): To eliminate runtime cost, move this logic into model
    # loading stage.
    if not pooled:
        conv_state_shape = conv_state.shape
        conv_state = conv_state.reshape(-1, kernel_size - 1, 1, dim)
    conv_weight = conv_weight.swapaxes(0, 2).astype(jnp.float32)
    conv_bias = conv_bias.astype(jnp.float32) if conv_bias is not None else None

    # Step 4: Wrap inputs for the kernel.
    if packed_weights is not None:
        # One operand instead of three: XLA stages each small operand separately.
        assert is_kda and conv_bias is None
        expected_shapes = (
            (kda_packed_weights_shape(kernel_size, dim, n_v, d_k, has_onorm=True),)
            if onorm_eps is not None
            else (
                kda_packed_weights_shape(kernel_size, dim, n_v, d_k),
                kda_packed_weights_shape(kernel_size, dim, n_v, d_k, has_onorm=True),
            )
        )
        assert packed_weights.shape in expected_shapes, packed_weights.shape
        weights = packed_weights.astype(jnp.float32)
    else:
        conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
        gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
        weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

    # Step 5: Create specs.
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

    def call_kernel(
        in_conv_state: jax.Array,
        in_recurrent_state: jax.Array | None,
        in_act: jax.Array | None,
        mode: config.GDNMode,
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        # With a state source, it rides the conv-state slot and the dense
        # recurrent-state input is absent.
        if mode == config.GDNMode.PER_SEQ:
            tile_size = mixed_tile_size
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
            state_out_buffers = 2
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1
            state_out_buffers = decode_state_out_buffers

        cfg = config.GDNConfig(
            mode=mode,
            batch_size=padded_batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            window_size=window_size,
            recurrent_scan=recurrent_scan,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            attention_mode=attention_mode,
            gate_lower_bound=gate_lower_bound,
            dtypes=config.Dtypes(
                act_in=act_in_dtype,
                act_out=act_out_dtype,
                compute=compute_precision,
                recurrent_state=(
                    jnp.float32.dtype if pooled else in_recurrent_state.dtype
                ),
                conv_state=(jnp.float32.dtype if pooled else in_conv_state.dtype),
            ),
            state_plan=state_plan,
            packed_weights=packed_weights is not None,
            onorm_eps=onorm_eps,
            state_out_buffers=state_out_buffers,
        )

        # Step 6: Metadata preprocessing. Will be executed multiple times per-layer
        # but will be CSEed by compiler.
        if mode != config.GDNMode.PER_SEQ:
            metadata_obj = metadata.compute_batched_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                end_seq=distribution[0],
                ckpt_indices=ckpt_indices,
            )
        else:
            metadata_obj = metadata.compute_per_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                start_seq=distribution[0],
                end_seq=distribution[-1],
                ckpt_indices=ckpt_indices,
            )

        if track_indices is not None:
            # PER_SEQ rotates sequences past the batched segment; keep the
            # snapshot routing in exactly the same sequence order.
            shift = -distribution[0] if mode == config.GDNMode.PER_SEQ else 0
            metadata_obj = dataclasses.replace(
                metadata_obj,
                s_idx_to_track_indices=jnp.roll(track_indices, shift),
                s_idx_to_track_end=jnp.roll(track_end, shift),
            )
        # One SMEM operand instead of one per field (each staged by XLA with
        # its own copy), on the only call SGLang makes: dense states, no
        # checkpoints. The pooled and checkpoint paths keep one operand per
        # field, as upstream.
        metadata_layout = None
        if not pooled and metadata_obj.s_idx_to_ckpt_indices is None:
            metadata_obj, metadata_layout = memory_ref.pack_metadata(metadata_obj)
        metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)
        num_metadata = len(jax.tree_util.tree_leaves(metadata_obj))

        # Step 7: Handle case where write needs to be done in existing out.
        # Flat aliasing indices account for the absent recurrent-state
        # input in source mode (None contributes no leaves).
        in_out_spec = None
        num_state_inputs = 1 if pooled else 2
        input_output_aliases = {num_metadata + 3: 1}
        if not pooled:
            input_output_aliases[num_metadata + 4] = 2
        out_shape = cfg.get_out_shape()

        if in_act is None and zero_initialize_out:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[num_metadata + 3 + num_state_inputs] = 0

        # Right-size scoped VMEM on dense decode/verify calls so XLA's MSA can
        # keep weight prefetches resident across the 34 KDA layers. Prefill
        # (PER_SEQ) keeps the flat chip ceiling where right-sizing gave no MSA
        # prefetch gain and added minor Mosaic compile/schedule overhead.
        if not pooled and mode != config.GDNMode.PER_SEQ:
            estimated_vmem_bytes = tiling.get_vmem_estimate_bytes(
                tile_b=cfg.seq_tile_size,
                chunk_sz=cfg.chunk_size,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                act_out_bytes=jnp.dtype(act_out_dtype).itemsize,
                rec_state_bytes=jnp.dtype(cfg.dtypes.recurrent_state).itemsize,
                num_lanes=num_lanes,
                conv_state_dim_size=in_conv_state.shape[-1],
                is_decode=True,
                window_size=window_size,
                attention_mode=attention_mode,
                state_out_buffers=state_out_buffers,
                num_sublanes=num_sublanes,
            )
            if onorm_gate is not None:
                # Account for double-buffered onorm_gate tile [seq, chunk, n_v, d_v].
                estimated_vmem_bytes += (
                    2
                    * cfg.seq_tile_size
                    * cfg.chunk_size
                    * tiling.align_to(n_v * d_v, num_lanes)
                    * jnp.dtype(act_out_dtype).itemsize
                )
            if packed_weights is not None:
                # Packed KDA weights live in one 2D f32 VMEM buffer [rows, width],
                # which can be ~6.75 MiB for TP=1 (n_v=64 on PP8) vs ~192 KiB for TP=8.
                estimated_vmem_bytes += max(
                    0,
                    packed_weights.size * 4
                    - (kernel_size + 1) * tiling.align_to(dim, num_lanes) * 4,
                )
            vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(
                window_size,
                estimated_bytes=estimated_vmem_bytes,
            )
        else:
            vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

        return pl.pallas_call(
            functools.partial(outer_kernel, cfg=cfg, metadata_layout=metadata_layout),
            out_shape=(out_shape, in_conv_state, in_recurrent_state),
            in_specs=(
                metadata_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                None if pooled else hbm_spec,
                in_out_spec,
                weights_spec,
                None if onorm_gate is None else hbm_spec,
            ),
            out_specs=(hbm_spec, hbm_spec, None if pooled else hbm_spec),
            scratch_shapes=cfg.get_scratch_shape_dict(),
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            name=cfg.get_kernel_name(),
            metadata=cfg.get_metadata(),
        )(
            metadata_obj,
            qkv,
            b,
            a,
            in_conv_state,
            in_recurrent_state,
            in_act,
            weights,
            onorm_gate,
        )

    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")

    if pooled:
        out_act, out_source = None, state_source
        if not prefill_only:
            out_act, out_source, _ = call_kernel(
                state_source, None, None, config.GDNMode.BATCHED
            )
        if not batched_only:
            out_act, out_source, _ = call_kernel(
                out_source, None, out_act, config.GDNMode.PER_SEQ
            )
        out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
        return out_source, out_act

    # The first segment holds verify windows of up to `num_spec_tokens + 1`
    # tokens, or plain 1-token decodes without speculative decoding.
    out_act, out_conv_state, out_recurrent_state = None, conv_state, recurrent_state
    if not prefill_only:
        out_act, out_conv_state, out_recurrent_state = call_kernel(
            conv_state, recurrent_state, None, config.GDNMode.BATCHED
        )
    if not batched_only:
        out_act, out_conv_state, out_recurrent_state = call_kernel(
            out_conv_state, out_recurrent_state, out_act, config.GDNMode.PER_SEQ
        )

    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    out_conv_state = out_conv_state.astype(conv_out_dtype)
    out_conv_state = out_conv_state.reshape(conv_state_shape)
    out_recurrent_state = out_recurrent_state.astype(recurrent_out_dtype)

    return (out_conv_state, out_recurrent_state), out_act
