# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/config.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Megakernel engine configuration.

:class:`MegakernelEngineConfig` is what the server's configuration fixes for a
program, as plain values (``sglang_config.engine_config``). No torch imports.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class MegakernelEngineConfig:
    """What the server's configuration fixes for a program, as plain values
    (the same on every rank)."""

    role: str  # "prefill" or "decode"
    tensor_parallel_size: int
    decode_context_parallel_size: int
    block_size: int
    max_num_seqs: int
    max_model_len: int
    max_num_batched_tokens: int
    num_speculative_tokens: int = 0
    # vLLM's per-batch-size draft count: (min_batch, max_batch, drafts)
    # ranges (None: num_speculative_tokens at every batch size)
    num_speculative_tokens_per_batch_size: tuple[tuple[int, int, int], ...] | None = (
        None
    )
    synthetic_acceptance_rates: tuple[float, ...] | None = None
    # (draft width, rates) pairs: each width's own synthetic rates (None:
    # every width takes the leading synthetic_acceptance_rates)
    synthetic_acceptance_rates_by_width: (
        tuple[tuple[int, tuple[float, ...]], ...] | None
    ) = None
    kv_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    cp_kv_cache_interleave_size: int | None = None
