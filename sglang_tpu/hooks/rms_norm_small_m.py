# SPDX-License-Identifier: Apache-2.0
"""RMSNorm of decode-sized batches as one Pallas op (opt-in).

rms_norm_forward_native
  Why: XLA runs RMSNorm.forward_native at a few rows as 2-4 tiny ops (variance
       reduce, rsqrt multiply, weight multiply and cast, plus the residual add),
       each a launch of under a microsecond of work, four norms per decoder layer.
  How: AROUND sglang.srt.layers.layernorm.RMSNorm.forward_native; bf16 [M, H]
       calls of at most SGLANG_TPU_RMSNORM_SMALL_M_MAX_ROWS rows without a
       variance override, dtype override, fp32 residual or post-residual addition
       go to sglang_tpu.rms_norm_small_m; with SGLANG_TPU_ADD_RMSNORM_FP8_MIN_TOKENS,
       larger calls with a residual go to sglang_tpu.add_rmsnorm_fp8; everything
       else calls the original.
  Upstream PR or issue: none (TPU kernel choice behind a core method).
  Remove when: RMSNorm dispatches a TPU small-batch kernel itself.
"""

from sglang_tpu.rms_norm_small_m import (
    rms_norm_forward_native_around as rms_norm_forward_native,
)

__all__ = ["rms_norm_forward_native"]
