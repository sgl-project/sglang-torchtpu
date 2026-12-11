# SPDX-License-Identifier: Apache-2.0
"""QSA sparse-attention layers served by dense attention on TPU.

The QSA indexer keeps the top ``budget`` tokens of each query's context, so
while a context holds at most ``budget`` tokens it keeps all of them and dense
attention over the context is exact. TPU has no QSA indexer or sparse kernel
yet: ``hooks/qsa_dense.py`` routes QSA models to the dense pool, backend and
layers, and this module refuses any context the dense path would get wrong.
It also stores FP4-round-tripped K/V in bf16, which the RPA fp8 default
would round again (and at one KV head per rank pads to bf16 bytes anyway).
"""

import inspect
from typing import Any, Optional

from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES, Qwen4ExpTextConfig
from sglang.srt.layers.attention.qsa import config as qsa_config
from sglang.srt.layers.attention.qsa.config import QSAProfile

_SOURCE = "tpu.qsa_dense"


def checkpoint_qsa_profile(hf_config: Any) -> Optional[QSAProfile]:
    """The checkpoint's QSA profile, past the TPU hook that hides it."""
    return inspect.unwrap(qsa_config.parse_qsa_profile)(hf_config)


def check_dense_qsa_context(*, context_length: int, budget: int) -> None:
    """Refuse a context the dense path cannot serve exactly."""
    if context_length <= budget:
        return
    raise ValueError(
        "QSA sparse attention runs as dense attention on TPU, which matches "
        f"the indexer only while it keeps every token: --context-length must "
        f"be at most the indexer budget {budget}, got {context_length}."
    )


def round_trips_kv_through_fp4(text_config: Any) -> bool:
    """Whether the model rounds K/V through FP4 before the cache write."""
    return (
        isinstance(text_config, Qwen4ExpTextConfig)
        and text_config.source_model_type in QWEN4_MODEL_TYPES
    )


def apply_dense_qsa_policy(server_args: Any, hf_config: Any) -> None:
    """Cap the context for dense QSA; store FP4-round-tripped K/V in bf16."""
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
    from sglang.srt.hf_transformers.common import get_context_length

    profile = checkpoint_qsa_profile(hf_config)
    text_config = getattr(hf_config, "text_config", hf_config)  # as core QSA parsing
    fp4_kv = round_trips_kv_through_fp4(text_config)
    if profile is None and not fp4_kv:
        return
    cfg = resolving_view(server_args)
    if profile is not None:
        context_length = cfg.context_length or get_context_length(text_config)
        check_dense_qsa_context(context_length=context_length, budget=profile.budget)
    # bf16 holds FP4 x E4M3-scale values exactly; fp8 would round them again.
    if cfg.kv_cache_dtype == "auto" and fp4_kv:
        declare_resolution(server_args, _SOURCE, kv_cache_dtype="bfloat16")
