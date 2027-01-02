# SPDX-License-Identifier: Apache-2.0
"""Why: the Muse EP megakernel's online EPLB (megakernels/muse_megakernel/common/eplb.py) re-places
experts between steps, outside the compiled forward, at the same forward on every TP rank.
How: AFTER hook on ModelRunner.forward; counts the target model's decode / verify forwards.
Upstream: none (sglang's EPLB manager drives the CUDA expert-location updater, which the
megakernel's own weight layout does not use).
Remove when: ModelRunner exposes a per-forward model callback.
"""

from sglang_tpu.megakernels.muse_megakernel.common import eplb


def run_muse_eplb(result, model_runner, forward_batch, *args, **kwargs):
    if eplb.ACTIVE and not model_runner.is_draft_worker:
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            eplb.after_forward()
    return result
