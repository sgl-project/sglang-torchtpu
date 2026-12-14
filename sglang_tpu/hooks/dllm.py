# SPDX-License-Identifier: Apache-2.0
"""TPU-side dLLM denoising step hooks.

low_confidence_step / joint_threshold_step:
  Why: Under TPU ``torch.compile`` with host padding, ``full_logits`` stays
       padded at ``[pad_b * block_size, vocab_size]`` on TPU while
       ``forward_batch.input_ids`` and ``dllm_prompt_mask`` stay on CPU; in
       addition, ``JointThreshold``'s default per-row path uses data-dependent
       branches and boolean indexing on TPU tensors that trigger serving-time
       XLA compiles.
  How: AROUND ``LowConfidence.step`` and ``JointThreshold.step``: reduce padded
       TPU logits to ``(argmax, max_prob)`` via a single precompiled fused TPU
       program per batch-size bucket (``sglang_tpu/dllm_step.py``) and run the
       small ``[real_b, block_size]`` unmasking/editing update on host.
  Upstream PR or issue: none (TPU dLLM serving integration).
  Remove when: upstream ``DllmAlgorithm`` supports backend-provided padded
       argmax/confidence reduction and host-staged ``input_ids``.
"""

from __future__ import annotations


def low_confidence_step(original, algo, forward_batch, full_logits, states):
    if full_logits.device.type != "tpu":
        return original(algo, forward_batch, full_logits, states)
    from sglang_tpu.dllm_step import step_low_confidence_tpu

    return step_low_confidence_tpu(algo, forward_batch, full_logits, states)


def joint_threshold_step(original, algo, forward_batch, full_logits, states):
    if full_logits.device.type != "tpu":
        return original(algo, forward_batch, full_logits, states)
    from sglang_tpu.dllm_step import step_joint_threshold_tpu

    return step_joint_threshold_tpu(algo, forward_batch, full_logits, states)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.dllm.algorithm.low_confidence.LowConfidence.step",
            low_confidence_step,
            HookType.AROUND,
        ),
        (
            "sglang.srt.dllm.algorithm.joint_threshold.JointThreshold.step",
            joint_threshold_step,
            HookType.AROUND,
        ),
    ]
