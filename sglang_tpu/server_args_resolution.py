# SPDX-License-Identifier: Apache-2.0
"""TPU server-argument decisions, made by wrapping core resolution steps.

Each wrapper is a `register_resolution_hook` on the step that used to make the
decision inline, so the core `arg_groups` handlers carry no TPU branch. The
wrappers register when this module is imported; `tpu_platform` imports it.
"""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

# The hooks import lazily: `tpu_platform` imports this module during platform
# discovery, before the resolving view's platform registry is usable.


@register_resolution_hook("apply_kimi_k3_spec_backend_defaults")
def _handle_tpu_kimi_kda_spec_defaults(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    """Own both the TPU KDA spec rejection and the experimental block-spec skip.

    Runs at the Kimi defaults call site inside ``handle_model_specific_adjustments``
    (preserving core validation order and avoiding a duplicated architecture list),
    and registers at ``tpu_platform`` import time (before ``load_plugins()``).
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.runtime_context import get_platform
    from sglang_tpu.experimental import experimental_spec_enabled

    cfg = resolving_view(server_args)
    if not get_platform().is_tpu or cfg.speculative_algorithm is None:
        previous(server_args)
        return
    # TpuBlockSpecWorker verifies DSPARK/DFLASH on the TPU KDA checkpoint path;
    # skipping `previous` in this same handler keeps the exemption and the GPU
    # verify-backend pin skip atomic.
    if (
        cfg.speculative_algorithm in ("DSPARK", "DFLASH")
        and experimental_spec_enabled()
    ):
        return
    # No KDA target-verify path on TPU to populate intermediate_ssm.
    raise ValueError(
        "Speculative decoding is not supported for Kimi hybrid (KDA) models "
        "on TPU yet; drop --speculative-algorithm."
    )
