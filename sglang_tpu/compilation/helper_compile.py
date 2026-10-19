# SPDX-License-Identifier: Apache-2.0
"""TPU helper compilation: every helper stays eager."""

from __future__ import annotations

from sglang.srt.compilation.helper_compile import HelperCompilePolicy


class TpuHelperCompilePolicy(HelperCompilePolicy):
    def compile_helper(self, fn, *, dynamic, backend, options):
        # Every helper, whatever ``dynamic`` says: each site this serves was
        # @torch.compile(dynamic=True, disable=... _is_tpu), torch_tpu has no
        # dynamic-shape compile, and inside a compiled model graph the helper
        # is traced inline anyway.
        return fn


TPU_HELPER_COMPILE_POLICY = TpuHelperCompilePolicy()
