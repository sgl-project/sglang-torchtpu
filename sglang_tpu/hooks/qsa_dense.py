# SPDX-License-Identifier: Apache-2.0
"""Serve QSA sparse-attention layers with the TPU dense attention path.

Why: a QSA profile makes core build the CUDA-only QwenSparseAttnBackend, the
     QSA KV pool and the per-layer indexer; TPU has none of their kernels.
How: AROUND parse_qsa_profile: still validate the QSA fields, then report no
     profile, so the layers, KV pool and backend registry take the dense
     full-attention path (RPA). Exact only up to the indexer budget;
     sglang_tpu/qsa_dense.py caps the context at startup.
Upstream seam issue: not filed (local prototype).
Remove when: a TPU QSA backend serves the sparse selection.
"""

from typing import Any, Callable


def serve_qsa_dense(original: Callable[[Any], Any], config: Any) -> None:
    """AROUND parse_qsa_profile."""
    original(config)
    return None


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.layers.attention.qsa.config.parse_qsa_profile",
            serve_qsa_dense,
            HookType.AROUND,
        ),
    ]
