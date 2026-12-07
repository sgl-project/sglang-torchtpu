# SPDX-License-Identifier: Apache-2.0
"""QSA sparse-attention layers served by dense attention on TPU.

The QSA indexer keeps the top ``budget`` tokens of each query's context, so
while a context holds at most ``budget`` tokens it keeps all of them and dense
attention over the context is exact. TPU has no QSA indexer or sparse kernel
yet: ``hooks/qsa_dense.py`` routes QSA models to the dense pool, backend and
layers, and this module refuses any context the dense path would get wrong.
"""

import inspect
from typing import Any, Optional

from sglang.srt.layers.attention.qsa import config as qsa_config
from sglang.srt.layers.attention.qsa.config import QSAProfile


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


def apply_dense_qsa_policy(server_args: Any, hf_config: Any) -> None:
    """Cap the context at the indexer budget while QSA runs dense."""
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.hf_transformers.common import get_context_length

    profile = checkpoint_qsa_profile(hf_config)
    if profile is None:
        return
    cfg = resolving_view(server_args)
    context_length = cfg.context_length or get_context_length(
        hf_config.get_text_config()
    )
    check_dense_qsa_context(context_length=context_length, budget=profile.budget)
