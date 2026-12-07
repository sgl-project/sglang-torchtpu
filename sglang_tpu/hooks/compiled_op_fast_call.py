# SPDX-License-Identifier: Apache-2.0
"""compiled_op serving-call fast path (SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL).

Why: every serving call of a compiled_op helper binds the signature,
     canonicalises each tensor leaf, builds the direct_compile specialization key
     and looks the artifact up: ≈70–110 µs of host Python per call, ≈6 calls per
     busy decode cycle on every rank (h6 SET12-HOST item #1, cop_bench).
How: REPLACE on sglang.srt.compilation.compiled_op.compiled_op_fast_call, the
     core seam the compiled_op wrapper consults on serving calls of the direct
     tracer; registered only with the env set (off: the seam returns None).
     sglang_tpu/compilation/compiled_op_fast_call.py maps a one-pass fingerprint
     of the raw arguments to the binding plan and artifact the generic path
     produced for it, and calls that artifact with the same arguments. No key,
     artifact, launch or compile changes; any fingerprint miss takes the generic
     path.
     A hook alone cannot do it: the bind and canonicalisation run inside the
     wrapper closure that ``@compiled_op`` builds at import time, before any
     hookable call; hence the seam.
Upstream PR or issue: not filed.
Remove when: compiled_op keys calls by a cheap fingerprint upstream.
"""

from __future__ import annotations

import logging

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)


def hook_specs() -> list[tuple]:
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL.get():
        return []
    from sglang_tpu.compilation.compiled_op_fast_call import installed_fast_call

    logger.info("[dsv41] site=compiled_op_fast_call used=True why=installed")
    return [
        (
            "sglang.srt.compilation.compiled_op.compiled_op_fast_call",
            installed_fast_call,
            HookType.REPLACE,
        )
    ]
