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
# Source: src/vllm_torchtpu/kernels/gdn/v3/tiling.py

"""Dynamic tiling heuristics and VMEM memory estimation for Fused Conv1D-GDN."""

import jax.numpy as jnp
from jax.experimental import pallas as pl

from sglang_tpu.attention.pallas.gdn import config

GDNConfig = config.GDNConfig
# Default TPU sublane count (8 on TPU v6e/v7x) for callers that omit num_sublanes.
_DEFAULT_NUM_SUBLANES = 8


def decode_tile_target(
    num_seqs: int,
    n_v: int,
    tile_sizes: tuple[int, ...] = GDNConfig.DECODE_TILE_SIZES,
    step_cost_in_head_transfers: int = 16,
    window_size: int = 1,
) -> int:
    """Returns the largest candidate T balancing step overhead and state DMA, else 1.

    Each grid step pays a fixed pipeline overhead across (num_seqs / T) steps,
    while the unoverlapped first state fetch (1 checkpoint) and last write-back
    (window_size checkpoints) grow with window_size. At window_size=1 this
    reduces to T^2 * n_v <= K * num_seqs, where K (step_cost_in_head_transfers)
    is the step overhead in per-head state transfers. For multi-checkpoint
    verify windows (window_size > 1), scaling the head-transfer term by
    (5 + window_size) / 6 (= 1.5x at window_size=4) via exact integer
    arithmetic and capping T <= 4 keeps verify DMA-pipelined without hitting
    high-tile VMEM cliffs.

    Args:
      num_seqs: Upper bound on active sequences in the decode batch.
      n_v: Number of value heads per device.
      tile_sizes: Candidate sequence tile sizes in descending order.
      step_cost_in_head_transfers: Per-step pipeline overhead in per-head state
        transfers (K).
      window_size: Number of state checkpoints written per sequence in decode
        (1 for plain decode, num_spec_tokens + 1 for speculative verify).

    Returns:
      Target decode sequence tile size T.
    """
    budget = step_cost_in_head_transfers * num_seqs
    return next(
        (
            t
            for t in tile_sizes
            if (window_size == 1 or t <= 4)
            and t * t * n_v * (5 + window_size) <= 6 * budget
        ),
        1,
    )


def align_to(x: int, alignment: int) -> int:
    """Aligns an integer upward to the nearest multiple of alignment."""
    return pl.cdiv(x, alignment) * alignment


def get_vmem_declared_bytes(
    tile_b: int,
    chunk_sz: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    act_out_bytes: int,
    rec_state_bytes: int,
    num_lanes: int,
    conv_state_dim_size: int,
    is_decode: bool = False,
    carry_scratch_bytes: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    state_out_buffers: int = 2,
) -> int:
    """Declared on-chip VMEM footprint in bytes (create_allocs + scratch shapes)."""
    aligned_num_v_heads = align_to(n_v, num_lanes)
    dim_size = align_to(2 * n_kq * d_k + n_v * d_v, num_lanes)
    aligned_out_dim = align_to(n_v * d_v, num_lanes)
    is_kda = attention_mode == config.AttentionMode.KDA
    aligned_gate_dim = align_to(n_v * d_k if is_kda else n_v, num_lanes)

    # 1. Double-buffered input activation buffers (QKV, A, B), upcast to float32.
    qkv_bytes = 2 * (tile_b * chunk_sz * dim_size * carry_scratch_bytes)
    b_bytes = 2 * (tile_b * chunk_sz * aligned_num_v_heads * carry_scratch_bytes)
    a_bytes = 2 * (tile_b * chunk_sz * aligned_gate_dim * carry_scratch_bytes)

    # 2. State cache buffers (convolution and recurrent states). The input
    # window holds 1 state per sequence and is double-buffered; the output
    # window holds `window_size` checkpoints per sequence in
    # `state_out_buffers` buffers.
    state_slots_per_seq = 2 + state_out_buffers * window_size
    conv_state_buffer_bytes = (
        tile_b
        * state_slots_per_seq
        * max(0, kernel_size - 1)
        * conv_state_dim_size
        * carry_scratch_bytes
    )
    recurrent_state_buffer_bytes = (
        tile_b * state_slots_per_seq * n_v * d_v * d_k * rec_state_bytes
    )

    # 3. Double-buffered output activation buffer.
    out_bytes = 2 * (tile_b * chunk_sz * aligned_out_dim * act_out_bytes)

    # 4. Working state. Prefill keeps f32 copies of convolution and recurrent
    # carries for inter-tile chunking; decode mode is batched with no carries.
    if is_decode:
        scratch_conv_bytes = 0
        scratch_recurrent_bytes = 0
    else:
        scratch_conv_bytes = (
            tile_b * max(0, kernel_size - 1) * dim_size * carry_scratch_bytes
        )
        scratch_recurrent_bytes = tile_b * n_v * d_v * d_k * carry_scratch_bytes

    # 5. Static weight cache references in on-chip memory.
    # Conv weight [K, dim] plus conv bias [dim] in f32; a_log and dt_bias.
    weights_bytes = (kernel_size + 1) * dim_size * carry_scratch_bytes + (
        aligned_num_v_heads + aligned_gate_dim
    ) * carry_scratch_bytes

    return (
        qkv_bytes
        + b_bytes
        + a_bytes
        + conv_state_buffer_bytes
        + recurrent_state_buffer_bytes
        + out_bytes
        + scratch_conv_bytes
        + scratch_recurrent_bytes
        + weights_bytes
    )


def get_vmem_estimate_bytes(
    tile_b: int,
    chunk_sz: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    act_out_bytes: int,
    rec_state_bytes: int,
    num_lanes: int,
    conv_state_dim_size: int,
    is_decode: bool = False,
    carry_scratch_bytes: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    state_out_buffers: int = 2,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> int:
    """Estimates total on-chip VMEM footprint in bytes for a GDN tile."""
    aligned_d_k = align_to(d_k, num_lanes)
    aligned_d_v = align_to(d_v, num_lanes)
    declared_bytes = get_vmem_declared_bytes(
        tile_b=tile_b,
        chunk_sz=chunk_sz,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        act_out_bytes=act_out_bytes,
        rec_state_bytes=rec_state_bytes,
        num_lanes=num_lanes,
        conv_state_dim_size=conv_state_dim_size,
        is_decode=is_decode,
        carry_scratch_bytes=carry_scratch_bytes,
        window_size=window_size,
        attention_mode=attention_mode,
        state_out_buffers=state_out_buffers,
    )

    # Working state during decode: one f32 copy of the recurrent state per
    # sequence, plus window_size - 1 more for a KDA verify window. Measured on
    # tpu7x (KDA, 64 heads, tile 1, window 4): 60.98M scoped vs 43.94M
    # declared; GDN is unmeasured. Re-measure if the recurrence changes.
    state_bytes = n_v * d_v * d_k * carry_scratch_bytes
    is_kda = attention_mode == config.AttentionMode.KDA
    working_states = tile_b + (window_size - 1 if is_kda else 0)
    decode_working_recurrent_bytes = working_states * state_bytes if is_decode else 0

    # 6. Working memory for intra-chunk recurrence and per-head projections
    # (chunk_sz is the verify window in decode) plus per-slot vector
    # temporaries.
    kda_decay_elems = (
        3 * chunk_sz * aligned_d_k if attention_mode == config.AttentionMode.KDA else 0
    )
    intermediate_bytes = (
        tile_b
        * (
            n_v
            * (
                5 * chunk_sz * chunk_sz
                + 3 * chunk_sz * (aligned_d_v + aligned_d_k)
                + kda_decay_elems
            )
            + num_sublanes * num_sublanes * num_lanes
        )
        * carry_scratch_bytes
    )

    return declared_bytes + decode_working_recurrent_bytes + intermediate_bytes


def calculate_decode_tile_size(
    batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    window_size: int = 1,
    tile_sizes: tuple[int, ...] = GDNConfig.DECODE_TILE_SIZES,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> int:
    """Largest decode tile whose VMEM estimate fits the limit.

    The speed optimum is decode_tile_target; this is the feasibility ceiling.

    Args:
      batch_size: Total batch size of the active decode sequence.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
      kernel_size: 1D convolution kernel window size.
      window_size: Number of state checkpoints per sequence in decode.
      tile_sizes: Candidate sequence tile sizes in descending order.
      attention_mode: Attention mode (GDN or KDA).

    Returns:
      Derived batch tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid tile size of 1 for empty or zero-length batches.
    if batch_size <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

    # Search descending power-of-2 tile candidates (up to 16) bounded by
    # batch size.
    decode_candidates = [c for c in tile_sizes if c <= batch_size]
    decode_tile_size = decode_candidates[-1]

    for cand in decode_candidates:
        vmem_est = get_vmem_estimate_bytes(
            tile_b=cand,
            chunk_sz=window_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=act_out_bytes,
            rec_state_bytes=rec_state_bytes,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=True,
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        if vmem_est <= vmem_capacity_limit_bytes:
            return cand

    return decode_tile_size


def calculate_decode_state_out_buffers(
    tile_b: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    window_size: int = 1,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> int:
    """2, or 1 when double-buffered state output windows do not fit the limit.

    Single buffering only triggers once the tile cannot shrink further, e.g. an
    attention-DP rank verifying a window with every KDA head. It gives up the
    overlap of one tile's state write-back with the next tile's compute.
    """
    for buffers in (2, 1):
        vmem_est = get_vmem_estimate_bytes(
            tile_b=tile_b,
            chunk_sz=window_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=jnp.dtype(act_out_dtype).itemsize,
            rec_state_bytes=jnp.dtype(recurrent_state_dtype).itemsize,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=True,
            window_size=window_size,
            attention_mode=attention_mode,
            state_out_buffers=buffers,
            num_sublanes=num_sublanes,
        )
        if vmem_est <= vmem_capacity_limit_bytes:
            return buffers
    return 1


def calculate_mixed_tile_size(
    seq_len: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    vmem_capacity_limit_bytes: int,
    kernel_size: int = 4,
    tile_sizes: tuple[int, ...] = GDNConfig.MIXED_TILE_SIZES,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    max_tile_size: int | None = None,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> int:
    """Largest prefill chunk whose VMEM estimate fits the limit.

    Searches candidate tile sizes within maximum VMEM capacity limits.

    Args:
      seq_len: Upper bound on the longest prefill sequence, in tokens.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      vmem_capacity_limit_bytes: Maximum allowed VMEM capacity in bytes.
      kernel_size: 1D convolution kernel window size.
      tile_sizes: Candidate chunk tile sizes in descending order.
      attention_mode: Attention mode (GDN or KDA).
      max_tile_size: Optional chunk cap enforced when radix caching is active.

    Returns:
      Derived chunk tile size fitting within VMEM capacity limits.
    """
    # Return a minimum valid chunk size of 1 for empty or zero-length sequences.
    if seq_len <= 0:
        return 1

    act_out_bytes = jnp.dtype(act_out_dtype).itemsize
    rec_state_bytes = jnp.dtype(recurrent_state_dtype).itemsize

    # Keep the prefill chunk fixed at the largest candidate (up to 128 tokens,
    # or max_tile_size when radix caching is active) and shrink only for VMEM.
    # In KDA, once n_v >= HEADS_PER_GROUP fills a full sublane group,
    # MAX_KDA_FULL_GROUP_CHUNK saturates the intra-chunk pipeline while C=128
    # doubles per-token off-diagonal work.
    is_kda_full_group = (
        attention_mode == config.AttentionMode.KDA and n_v >= GDNConfig.HEADS_PER_GROUP
    )
    prefill_candidates = [
        c
        for c in tile_sizes
        if (max_tile_size is None or max_tile_size <= 0 or c <= max_tile_size)
        and (not is_kda_full_group or c <= GDNConfig.MAX_KDA_FULL_GROUP_CHUNK)
    ]
    if not prefill_candidates:
        prefill_candidates = [tile_sizes[-1]]
    mixed_tile_size = prefill_candidates[-1]
    for candidate in prefill_candidates:
        vmem_est = get_vmem_estimate_bytes(
            tile_b=1,
            chunk_sz=candidate,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            act_out_bytes=act_out_bytes,
            rec_state_bytes=rec_state_bytes,
            num_lanes=num_lanes,
            conv_state_dim_size=conv_state_dim_size,
            is_decode=False,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        if vmem_est <= vmem_capacity_limit_bytes:
            return candidate

    return mixed_tile_size


def clip_mixed_tile_size(
    mixed_tile_size: int,
    batch_size: int,
    *,
    align: int | None = None,
) -> int:
    """Clips `mixed_tile_size` to `batch_size`, preserving solver divisibility.

    When `align` is given and divides the clipped size (for example, SGLang's
    16-aligned `padded_batch_size`, which is divisible by every power-of-two
    `GDNConfig.triangular_block_size` <= 16), keeps the clipped size so short
    prefills remain single-tile. Otherwise rounds down to a power of two so
    `GDNConfig.triangular_block_size` divides the chunk even for small
    non-power-of-two token buckets or explicit tile overrides.
    """
    clipped = max(1, min(mixed_tile_size, batch_size))
    if align is not None and align > 0 and clipped % align == 0:
        return clipped
    return 1 << (clipped.bit_length() - 1)


def get_tile_sizes(
    batch_size: int,
    num_seqs: int,
    padded_batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    conv_state_dim_size: int,
    act_out_dtype: jnp.dtype,
    recurrent_state_dtype: jnp.dtype,
    num_lanes: int,
    decode_vmem_limit_bytes: int,
    mixed_vmem_limit_bytes: int,
    window_size: int = 1,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    max_mixed_tile_size: int | None = None,
    num_sublanes: int = _DEFAULT_NUM_SUBLANES,
) -> tuple[int, int]:
    """Derives decode and mixed tile sizes within each kernel's VMEM limit.

    The decode kernel holds window_size (num_spec_tokens + 1) state checkpoints
    per slot and compiles with decode_vmem_limit_bytes; the prefill/mixed kernel
    compiles with window_size = 1 under mixed_vmem_limit_bytes.

    Args:
      batch_size: Total unpadded token count in the batch.
      num_seqs: Total number of sequence slots.
      padded_batch_size: Padded token count in the batch.
      n_kq: Number of key/query heads.
      n_v: Number of value heads.
      d_k: Key head dimension.
      d_v: Value head dimension.
      kernel_size: 1D convolution kernel window size.
      conv_state_dim_size: Feature dimension size for conv state.
      act_out_dtype: Data type for output activations.
      recurrent_state_dtype: Data type for recurrent state matrix.
      num_lanes: Number of lanes for TPU vector layout alignment.
      decode_vmem_limit_bytes: Maximum VMEM capacity in bytes for decode.
      mixed_vmem_limit_bytes: Maximum VMEM capacity in bytes for prefill/mixed.
      window_size: Number of state checkpoints per sequence in decode.
      decode_tile_size: Explicit decode sequence tile size override, if provided.
      mixed_tile_size: Explicit prefill/mixed chunk size override, if provided.
      attention_mode: Attention mode (GDN or KDA).
      max_mixed_tile_size: Optional chunk cap passed to calculate_mixed_tile_size.

    Returns:
      Tuple of (decode_tile_size, mixed_tile_size).
    """
    # A batch of padded_batch_size tokens spans at most padded_batch_size
    # active sequences even when num_seqs reflects a larger static slot table.
    active_num_seqs = max(1, min(padded_batch_size, num_seqs))
    if decode_tile_size is None or decode_tile_size <= 0:
        vmem_fit = calculate_decode_tile_size(
            batch_size=active_num_seqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_state_dim_size,
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=decode_vmem_limit_bytes,
            kernel_size=kernel_size,
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        decode_tile_size = min(
            decode_tile_target(active_num_seqs, n_v, window_size=window_size),
            vmem_fit,
        )

    if mixed_tile_size is None or mixed_tile_size <= 0:
        # Keep the VMEM-fitted prefill chunk invariant across token buckets and
        # clamp only to padded_batch_size below so prefix-cache resumes cut at
        # identical chunk boundaries.
        mixed_tile_size = calculate_mixed_tile_size(
            seq_len=batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            conv_state_dim_size=conv_state_dim_size,
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            num_lanes=num_lanes,
            vmem_capacity_limit_bytes=mixed_vmem_limit_bytes,
            kernel_size=kernel_size,
            attention_mode=attention_mode,
            max_tile_size=max_mixed_tile_size,
            num_sublanes=num_sublanes,
        )

    # Guarantee strictly positive tile sizes (>= 1) for Pallas grid compilation,
    # keeping mixed_tile_size divisible by every triangular_block_size (<= 16).
    decode_tile_size = max(1, min(decode_tile_size, padded_batch_size))
    mixed_tile_size = clip_mixed_tile_size(
        mixed_tile_size,
        padded_batch_size,
        align=GDNConfig.MAX_TRIANGULAR_BLOCK_SIZE,
    )
    return decode_tile_size, mixed_tile_size
