# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp N-gram context shift without a 64-bit scan.

Why: _shift_right_ignore_eos finds each token's EOS segment with torch.cummax,
     whose int64 indices abort libtpu codegen while env_override.py sets
     --xla_tpu_use_associative_scan_emitter=false.
How: REPLACE Qwen4ExpNGramEmbedding._shift_right_ignore_eos: a token takes its
     n-th predecessor when none of the n tokens before it is EOS, else EOS.
     n < ngram_size, so n gathers replace the scan; same values as core.
Upstream seam issue: not filed (local prototype).
Remove when: 64-bit scans lower on TPU under the platform's XLA flags.
"""

import torch


def shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
    """REPLACE for Qwen4ExpNGramEmbedding._shift_right_ignore_eos."""
    if n == 0:
        return tensor
    batch_size, seq_len = tensor.shape
    idx = torch.arange(seq_len, device=tensor.device)
    valid = (idx >= n).unsqueeze(0).expand(batch_size, -1)
    for k in range(1, n + 1):
        prev = tensor.gather(1, (idx - k).clamp(min=0).expand(batch_size, -1))
        valid = valid & (prev != self.eos_token_id)
    shifted = tensor.gather(1, (idx - n).clamp(min=0).expand(batch_size, -1))
    return torch.where(valid, shifted, tensor.new_full((), self.eos_token_id))


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpNGramEmbedding._shift_right_ignore_eos",
            shift_right_ignore_eos,
            HookType.REPLACE,
        ),
    ]
