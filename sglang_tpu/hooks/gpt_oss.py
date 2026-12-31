# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS activation name adaptation for TPU MoE runners.

Why: HF ``GptOssConfig`` sets ``hidden_act="silu"`` with ``swiglu_limit`` /
     ``gemm1_alpha``, whereas TPU MoE runners dispatch OAI SwiGLU on
     ``activation == "swigluoai"``.
How: BEFORE ``sglang.srt.models.gpt_oss.GptOssModel.__init__`` sets
     ``config.hidden_act = "swigluoai"`` before decoder layers are built.
Upstream PR or issue: not filed.
Remove when: ``sglang_tpu`` MoE runners infer OAI SwiGLU from ``gemm1_alpha``.
"""

from __future__ import annotations


def set_gpt_oss_tpu_hidden_act(self, config=None, *args, **kwargs) -> None:
    if config is not None:
        config.hidden_act = "swigluoai"
