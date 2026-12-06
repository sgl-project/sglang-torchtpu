# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/kernels/prefill_moe/layer.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The 8K window's route overflow: the fused MoE's prepared routes through
the indexed gate/up and the compact or streamed down projection.

The 8K metadata fast path fits local routes into 256 KiB of SMEM. Overflow
streams bounded metadata tiles instead, with a uniform decision on all ranks.
"""

import jax.numpy as jnp

from ..prefill_megakernel import expert_family_slot
from .indexed_ragged_gmm import indexed_gate_up
from .moe_down_valu import down_valu_compact


def routed_experts_prepared(
    latent,
    sorted_tokens,
    sorted_probs,
    counts,
    expert_gate_up,
    expert_gate_up_scales,
    expert_down,
    expert_down_scales,
    *,
    reduce_tables,
    expert_layer,
    global_route_max,
):
    """Consume prepared expert-major metadata with the existing GU/down path."""
    expert_layer = expert_family_slot(expert_gate_up.shape[0], expert_layer)
    # The E8M0 exponent bytes go to the GMM as they are (it converts each
    # tile in VMEM): an FP32 [E, blocks, 1, N] copy pads 8x in HBM.
    gu_scale = expert_gate_up_scales.astype(jnp.uint8)
    down_scale = expert_down_scales.astype(jnp.uint8)
    # gmm_v2 splits [gate, up] and interleaves lanes for the fused SiTU
    # activation (expert_activation).
    middle = indexed_gate_up(
        latent, sorted_tokens, expert_gate_up, counts, gu_scale, expert_layer
    )
    return down_valu_compact(
        middle,
        expert_down,
        down_scale,
        counts,
        sorted_tokens,
        sorted_probs,
        reduce_tables,
        expert_layer,
        global_route_max,
    )
