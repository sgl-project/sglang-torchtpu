"""The offline wire-table derivation (sglang_tpu/tools/derive_pp_wire_tiles.py)
on optimized-HLO snippets shaped like the ones libtpu emits for a stage forward."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

from parameterized import parameterized  # noqa: E402

from sglang_tpu import pp_wire  # noqa: E402
from sglang_tpu.tools import derive_pp_wire_tiles as derive  # noqa: E402
from sglang_tpu.tools.derive_pp_wire_tiles import (  # noqa: E402
    ModuleReading,
    Reading,
)

WIDTH = 8192
COL, ROW = pp_wire.COL, pp_wire.ROW

# 8192 rows: the forward holds the activation token-minor. The received hidden
# state and residual go through SparseCore data-format calls ({1,0} -> {0,1}),
# and the output comes back through one ({0,1} -> {1,0}).
HLO_8192 = """\
HloModule jit_forward, entry_computation_layout={(f32[8192,8192]{1,0}, f32[8192,8192]{1,0})->(f32[8192,8192]{1,0}, f32[8192,8192]{1,0}, s8[24592,8448,128]{2,1,0})}

%fused_computation.175 (param_0.1: f32[8192,8192]) -> f32[8192,8192] {
  %param_0.1 = f32[8192,8192]{0,1:T(8,128)} parameter(0)
  ROOT %add.1 = f32[8192,8192]{0,1:T(8,128)} add(%param_0.1, %param_0.1)
}

%called_computation.19 (param.9: f32[8192,8192]) -> f32[8192,8192] {
  %param.9 = f32[8192,8192]{1,0:T(8,128)} parameter(0)
  ROOT %custom-call.9 = f32[8192,8192]{0,1:T(8,128)} custom-call(%param.9), custom_call_target="tpu_custom_call", backend_config={"custom_call_config":{
"body":"TUzvUgFNTElS"
}
}
}, execution_thread="sparsecore"

ENTRY %main.102 (Arg_137.1: s64[], Arg_138.1: f32[8192,8192], Arg_139.1: f32[8192,8192]) -> (f32[8192,8192], f32[8192,8192], s8[24592,8448,128]) {
  %Arg_139.1 = f32[8192,8192]{1,0:T(8,128)} parameter(139), backend_config={"flag_configs":[],"scoped_memory_configs":[{"memory_space":"1","offset":"0","size":"0"}],"used_scoped_memory_configs":[]}
  %Arg_138.1 = f32[8192,8192]{1,0:T(8,128)} parameter(138), backend_config={"flag_configs":[],"scoped_memory_configs":[{"memory_space":"1","offset":"0","size":"0"}],"used_scoped_memory_configs":[]}
  %sparse-core-data-format-call.19.cloned.1.call-start = ((), (), (s32[1]{0:T(128)S(2)})) call-start(), async_execution_thread="sparsecore", to_apply=%called_computation.19, backend_config={"flag_configs":[],"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING","core_type":"CORE_TYPE_SC"}}
  %sparse-core-data-format-call.19.cloned.1.call-update = ((f32[8192,8192]{1,0:T(8,128)}), f32[8192,8192]{0,1:T(8,128)}) call-update(%sparse-core-data-format-call.19.cloned.1.call-start, %Arg_139.1), backend_config={"flag_configs":[],"scoped_memory_configs":[{"memory_space":"1","offset":"0","size":"33554432"}]}
  %sparse-core-data-format-call.19.cloned.1.call-done = f32[8192,8192]{0,1:T(8,128)} call-done(%sparse-core-data-format-call.19.cloned.1.call-update)
  %sparse-core-data-format-call.20.cloned.1.call-start = ((), (), (s32[1]{0:T(128)S(2)})) call-start(), async_execution_thread="sparsecore", to_apply=%called_computation.20, backend_config={"flag_configs":[],"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING","core_type":"CORE_TYPE_SC"}}
  %sparse-core-data-format-call.20.cloned.1.call-update = ((f32[8192,8192]{1,0:T(8,128)}), f32[8192,8192]{0,1:T(8,128)}) call-update(%sparse-core-data-format-call.20.cloned.1.call-start, %Arg_138.1)
  %sparse-core-data-format-call.20.cloned.1.call-done = f32[8192,8192]{0,1:T(8,128)} call-done(%sparse-core-data-format-call.20.cloned.1.call-update)
  %multiply_reduce_fusion.7 = (f32[8192]{0:T(1024)S(1)}, f32[8192,8192]{0,1:T(8,128)}) fusion(%sparse-core-data-format-call.20.cloned.1.call-done, %sparse-core-data-format-call.19.cloned.1.call-done), kind=kLoop, calls=%fused_computation.194, metadata={source_file="-" source_line=89}
  %get-tuple-element.515 = f32[8192,8192]{0,1:T(8,128)} get-tuple-element(%multiply_reduce_fusion.7), index=1
  %multiply_add_fusion = f32[8192,8192]{0,1:T(8,128)} fusion(%get-tuple-element.515, %add_rsqrt_fusion, /*index=2*/%bitcast.587), kind=kLoop, calls=%fused_computation.175, backend_config={"flag_configs":[],"custom_call_config":{"body":"TUzvUgFNTElS"
}}, metadata={source_file="-" source_line=1963}
  %sparse-core-data-format-call.cloned.1.call-start = ((), (), (s32[1]{0:T(128)S(2)})) call-start(), async_execution_thread="sparsecore", to_apply=%called_computation, backend_config={"flag_configs":[],"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING","core_type":"CORE_TYPE_SC"}}
  %sparse-core-data-format-call.cloned.1.call-update = ((f32[8192,8192]{0,1:T(8,128)}), f32[8192,8192]{1,0:T(8,128)}) call-update(%sparse-core-data-format-call.cloned.1.call-start, %multiply_add_fusion), backend_config={"flag_configs":[]}
  %sparse-core-data-format-call.cloned.1.call-done = f32[8192,8192]{1,0:T(8,128)} call-done(%sparse-core-data-format-call.cloned.1.call-update), backend_config={"flag_configs":[]}
  %broadcast.311 = f32[8192,8192]{1,0:T(8,128)} broadcast(%constant.2), dimensions={}
  ROOT %tuple.202 = (f32[8192,8192]{1,0:T(8,128)}, f32[8192,8192]{1,0:T(8,128)}, s8[24592,8448,128]{2,1,0:T(32,128)(4,1)}) tuple(%sparse-core-data-format-call.cloned.1.call-done, %broadcast.311, /*index=2*/%get-tuple-element.788)
}
"""

# Another libtpu release runs the same data-format calls as custom-call
# start/update/done pairs whose update carries a scratch tuple.
HLO_8192_CUSTOM_CALL = HLO_8192.replace(" call-", " custom-call-").replace(
    "f32[8192,8192]{0,1:T(8,128)}) custom-call-update",
    "f32[8192,8192]{0,1:T(8,128)}, (s32[16384]{0:T(1024)})) custom-call-update",
)

# 4096 rows: the forward holds the activation row-major. The received tensors
# feed a fusion directly and a fusion writes the output; an internal transpose
# elsewhere is not the boundary.
HLO_4096 = """\
HloModule jit_forward

ENTRY %main.102 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %multiply_reduce_fusion.7 = (f32[4096]{0:T(1024)S(1)}, f32[4096,8192]{1,0:T(8,128)}) fusion(%Arg_138.1, %Arg_139.1), kind=kLoop, calls=%fused_computation.194
  %copy.3 = f32[4096,8192]{0,1:T(8,128)} copy(%get-tuple-element.9)
  %reduce_fusion.4 = f32[4096]{0} fusion(%copy.3), kind=kLoop, calls=%fused_computation.4
  %multiply_add_fusion = f32[4096,8192]{1,0:T(8,128)} fusion(%get-tuple-element.479, %reduce_fusion.4), kind=kLoop, calls=%fused_computation.175
  ROOT %tuple.202 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%multiply_add_fusion, %broadcast.311)
}
"""

# 512 rows: row-major, with memory-space copies (same {1,0} layout, another
# memory) on a received tensor and on the output.
HLO_512 = """\
HloModule jit_forward

ENTRY %main.102 (Arg_138.1: f32[512,8192], Arg_139.1: f32[512,8192]) -> (f32[512,8192], f32[512,8192]) {
  %Arg_138.1 = f32[512,8192]{1,0:T(8,128)} parameter(138)
  %copy-start.18 = (f32[512,8192]{1,0:T(8,128)S(1)}, f32[512,8192]{1,0:T(8,128)}, u32[]{:S(2)}) copy-start(%Arg_138.1), backend_config={"dma_priority":5}
  %Arg_139.1 = f32[512,8192]{1,0:T(8,128)} parameter(139)
  %copy-done.18 = f32[512,8192]{1,0:T(8,128)S(1)} copy-done(%copy-start.18)
  %multiply_reduce_fusion.11 = (f32[512]{0:T(512)S(1)}, f32[512,8192]{1,0:T(8,128)S(1)}) fusion(%copy-done.18, %Arg_139.1), kind=kLoop, calls=%fused_computation.92
  %multiply_add_fusion = f32[512,8192]{1,0:T(8,128)S(1)} fusion(%multiply_reduce_fusion.11), kind=kLoop, calls=%fused_computation.73
  %copy-start.20 = (f32[512,8192]{1,0:T(8,128)}, f32[512,8192]{1,0:T(8,128)S(1)}, u32[]{:S(2)}) copy-start(%multiply_add_fusion)
  %copy-done.20 = f32[512,8192]{1,0:T(8,128)} copy-done(%copy-start.20)
  ROOT %tuple.9 = (f32[512,8192]{1,0:T(8,128)}, f32[512,8192]{1,0:T(8,128)}) tuple(%copy-done.20, %broadcast.3)
}
"""


# 4096 rows, relayouts the op names do not show: the received hidden state
# moves to another memory space and is relaid out there (138), the residual
# feeds a fusion whose root is a transpose (139), and the output comes from a
# fusion whose root transposes a [width, rows] value.
HLO_RELAYOUT_BY_LAYOUT = """\
HloModule jit_forward

%fused_transpose (param_0.1: f32[8192,4096]) -> f32[4096,8192] {
  %param_0.1 = f32[8192,4096]{1,0:T(8,128)} parameter(0)
  ROOT %transpose.1 = f32[4096,8192]{1,0:T(8,128)} transpose(%param_0.1), dimensions={1,0}
}

%fused_receive (param_0.2: f32[4096,8192]) -> f32[8192,4096] {
  %param_0.2 = f32[4096,8192]{1,0:T(8,128)S(1)} parameter(0)
  %transpose.2 = f32[8192,4096]{1,0:T(8,128)S(1)} transpose(%param_0.2), dimensions={1,0}
  ROOT %bitcast.2 = f32[8192,4096]{1,0:T(8,128)S(1)} bitcast(%transpose.2)
}

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %copy-start.4 = (f32[4096,8192]{1,0:T(8,128)S(1)}, f32[4096,8192]{1,0:T(8,128)}, u32[]{:S(2)}) copy-start(%Arg_138.1)
  %copy-done.4 = f32[4096,8192]{1,0:T(8,128)S(1)} copy-done(%copy-start.4)
  %copy.7 = f32[4096,8192]{0,1:T(8,128)S(1)} copy(%copy-done.4)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %fusion.5 = f32[8192,4096]{1,0:T(8,128)S(1)} fusion(%Arg_139.1), kind=kLoop, calls=%fused_receive
  %fusion.6 = f32[8192,4096]{1,0:T(8,128)} fusion(%copy.7, %fusion.5), kind=kLoop, calls=%fused_compute
  %fusion.8 = f32[4096,8192]{1,0:T(8,128)} fusion(%fusion.6), kind=kLoop, calls=%fused_transpose
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.8, %broadcast.3)
}
"""

# Square projection (rows == width == 8192): a token-minor weight and a dot
# that writes its result token-minor are other values, not the activation; the
# activation itself is consumed and produced row-major.
HLO_SQUARE_PROJECTION = """\
HloModule jit_forward

ENTRY %main.9 (Arg_5.1: f32[8192,8192], Arg_138.1: f32[8192,8192], Arg_139.1: f32[8192,8192]) -> (f32[8192,8192], f32[8192,8192]) {
  %Arg_5.1 = f32[8192,8192]{0,1:T(8,128)} parameter(5)
  %Arg_138.1 = f32[8192,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[8192,8192]{1,0:T(8,128)} parameter(139)
  %dot.1 = f32[8192,8192]{0,1:T(8,128)} dot(%Arg_138.1, %Arg_5.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %dot.2 = f32[8192,8192]{0,1:T(8,128)} dot(%Arg_139.1, %Arg_5.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %add.3 = f32[8192,8192]{0,1:T(8,128)} add(%dot.1, %dot.2)
  %dot.4 = f32[8192,8192]{1,0:T(8,128)} dot(%add.3, %Arg_5.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT %tuple.5 = (f32[8192,8192]{1,0:T(8,128)}, f32[8192,8192]{1,0:T(8,128)}) tuple(%dot.4, %broadcast.3)
}
"""

# 4096 rows, relaid out through a bitcast and a copy: the received tensors
# bitcast to [width, rows] {0,1} (the same bytes) and copy to [width, rows]
# {1,0}, a physical transpose; the output comes back the mirror way, through
# a 3-D bitcast as well.
HLO_BITCAST_THEN_COPY = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %bitcast.21 = f32[8192,4096]{0,1:T(8,128)} bitcast(%Arg_138.1)
  %copy.22 = f32[8192,4096]{1,0:T(8,128)} copy(%bitcast.21)
  %bitcast.23 = f32[8192,4096]{0,1:T(8,128)} bitcast(%Arg_139.1)
  %copy.24 = f32[8192,4096]{1,0:T(8,128)} copy(%bitcast.23)
  %fusion.25 = f32[8192,4096]{1,0:T(8,128)} fusion(%copy.22, %copy.24), kind=kLoop, calls=%fused_compute
  %copy.26 = f32[8192,4096]{0,1:T(8,128)} copy(%fusion.25)
  %bitcast.28 = f32[4096,2,4096]{2,1,0:T(8,128)} bitcast(%copy.26)
  %bitcast.27 = f32[4096,8192]{1,0:T(8,128)} bitcast(%bitcast.28)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%bitcast.27, %broadcast.3)
}
"""

# 512 rows, row-major, with fusions whose root copies a parameter to another
# memory space in the same {1,0} order: a move, not a relayout.
HLO_SAME_ORDER_COPY_FUSION = """\
HloModule jit_forward

%fused_copy (param_0.1: f32[512,8192]) -> f32[512,8192] {
  %param_0.1 = f32[512,8192]{1,0:T(8,128)} parameter(0)
  ROOT %copy.1 = f32[512,8192]{1,0:T(8,128)S(1)} copy(%param_0.1)
}

%fused_copy_back (param_0.2: f32[512,8192]) -> f32[512,8192] {
  %param_0.2 = f32[512,8192]{1,0:T(8,128)S(1)} parameter(0)
  ROOT %copy.2 = f32[512,8192]{1,0:T(8,128)} copy(%param_0.2)
}

ENTRY %main.7 (Arg_138.1: f32[512,8192], Arg_139.1: f32[512,8192]) -> (f32[512,8192], f32[512,8192]) {
  %Arg_138.1 = f32[512,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[512,8192]{1,0:T(8,128)} parameter(139)
  %fusion.31 = f32[512,8192]{1,0:T(8,128)S(1)} fusion(%Arg_138.1), kind=kLoop, calls=%fused_copy
  %fusion.32 = f32[512,8192]{1,0:T(8,128)S(1)} fusion(%Arg_139.1), kind=kLoop, calls=%fused_copy
  %multiply_add_fusion = f32[512,8192]{1,0:T(8,128)S(1)} fusion(%fusion.31, %fusion.32), kind=kLoop, calls=%fused_compute
  %fusion.33 = f32[512,8192]{1,0:T(8,128)} fusion(%multiply_add_fusion), kind=kLoop, calls=%fused_copy_back
  ROOT %tuple.9 = (f32[512,8192]{1,0:T(8,128)}, f32[512,8192]{1,0:T(8,128)}) tuple(%fusion.33, %broadcast.3)
}
"""

# 4096 rows: a plain transpose is a relayout whatever shape it leaves (138
# and output 0), while a data-format call into or out of a 4-D layout leaves a
# value the readers cannot follow (139 and output 1).
HLO_TRANSPOSE_AND_4D = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %transpose.41 = f32[8192,4096]{1,0:T(8,128)} transpose(%Arg_138.1), dimensions={1,0}
  %sparse-core-data-format-call.42.call-start = ((), (), (s32[1]{0:T(128)S(2)})) call-start(), async_execution_thread="sparsecore", to_apply=%called_computation.42, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.42.call-update = ((f32[4096,8192]{1,0:T(8,128)}), f32[32,128,64,128]{3,2,1,0}) call-update(%sparse-core-data-format-call.42.call-start, %Arg_139.1)
  %sparse-core-data-format-call.42.call-done = f32[32,128,64,128]{3,2,1,0} call-done(%sparse-core-data-format-call.42.call-update)
  %fusion.43 = f32[8192,4096]{1,0:T(8,128)} fusion(%transpose.41, %sparse-core-data-format-call.42.call-done), kind=kLoop, calls=%fused_compute
  %transpose.44 = f32[4096,8192]{1,0:T(8,128)} transpose(%fusion.43), dimensions={1,0}
  %fusion.45 = f32[32,128,64,128]{3,2,1,0} fusion(%fusion.43), kind=kLoop, calls=%fused_compute_4d
  %sparse-core-data-format-call.46.call-start = ((), (), (s32[1]{0:T(128)S(2)})) call-start(), async_execution_thread="sparsecore", to_apply=%called_computation.46, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.46.call-update = ((f32[32,128,64,128]{3,2,1,0}), f32[4096,8192]{1,0:T(8,128)}) call-update(%sparse-core-data-format-call.46.call-start, %fusion.45)
  %sparse-core-data-format-call.46.call-done = f32[4096,8192]{1,0:T(8,128)} call-done(%sparse-core-data-format-call.46.call-update)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%transpose.44, %sparse-core-data-format-call.46.call-done)
}
"""

# Relayouts after a bitcast to another shape that do not make the 2-D
# activation token-minor. 128 rows, width 256: the activation viewed as
# [128, 2, 128] and copied to {1,2,0}, which keeps the tokens most-major.
HLO_TOKENS_STAY_MAJOR = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[128,256]) -> (f32[128,256]) {
  %Arg_138.1 = f32[128,256]{1,0:T(8,128)} parameter(138)
  %bitcast.51 = f32[128,2,128]{2,1,0:T(8,128)} bitcast(%Arg_138.1)
  %copy.52 = f32[128,2,128]{1,2,0:T(8,128)} copy(%bitcast.51)
  %fusion.53 = f32[128,2,128]{1,2,0:T(8,128)} fusion(%copy.52), kind=kLoop, calls=%fused_compute
  %copy.54 = f32[128,2,128]{2,1,0:T(8,128)} copy(%fusion.53)
  %bitcast.55 = f32[128,256]{1,0:T(8,128)} bitcast(%copy.54)
  ROOT %tuple.9 = (f32[128,256]{1,0:T(8,128)}) tuple(%bitcast.55)
}
"""

# 4096 rows: the activation viewed as [4096, 4, 2048] and transposed to
# [4, 4096, 2048]; the tokens move, but not to the minor dimension.
HLO_TRANSPOSE_OF_A_VIEW = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %bitcast.61 = f32[4096,4,2048]{2,1,0:T(8,128)} bitcast(%Arg_138.1)
  %transpose.62 = f32[4,4096,2048]{2,1,0:T(8,128)} transpose(%bitcast.61), dimensions={1,0,2}
  %fusion.63 = f32[4,4096,2048]{2,1,0:T(8,128)} fusion(%transpose.62), kind=kLoop, calls=%fused_compute
  %transpose.64 = f32[4096,4,2048]{2,1,0:T(8,128)} transpose(%fusion.63), dimensions={1,0,2}
  %bitcast.65 = f32[4096,8192]{1,0:T(8,128)} bitcast(%transpose.64)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%bitcast.65)
}
"""

# 4096 rows: an async copy relays the received tensors out to {0,1} (its
# start is a tuple, its destination the first element), and one relays the
# token-minor result back to {1,0} for the output.
HLO_ASYNC_COPY_RELAYOUT = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %copy-start.71 = (f32[4096,8192]{0,1:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}, u32[]{:S(2)}) copy-start(%Arg_138.1)
  %copy-done.71 = f32[4096,8192]{0,1:T(8,128)} copy-done(%copy-start.71)
  %copy-start.72 = (f32[4096,8192]{0,1:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}, u32[]{:S(2)}) copy-start(%Arg_139.1)
  %copy-done.72 = f32[4096,8192]{0,1:T(8,128)} copy-done(%copy-start.72)
  %fusion.73 = f32[4096,8192]{0,1:T(8,128)} fusion(%copy-done.71, %copy-done.72), kind=kLoop, calls=%fused_compute
  %copy-start.74 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{0,1:T(8,128)}, u32[]{:S(2)}) copy-start(%fusion.73)
  %copy-done.74 = f32[4096,8192]{1,0:T(8,128)} copy-done(%copy-start.74)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%copy-done.74, %broadcast.3)
}
"""

# 4096 rows: data-format calls whose start takes the data and whose update
# takes only the start.
HLO_DATA_FORMAT_START_TAKES_THE_DATA = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192], f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %sparse-core-data-format-call.81.call-start = ((f32[4096,8192]{1,0:T(8,128)}), f32[4096,8192]{0,1:T(8,128)}, u32[]) call-start(%Arg_138.1), async_execution_thread="sparsecore", to_apply=%called_computation.81, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.81.call-update = ((f32[4096,8192]{1,0:T(8,128)}), f32[4096,8192]{0,1:T(8,128)}, u32[]) call-update(%sparse-core-data-format-call.81.call-start)
  %sparse-core-data-format-call.81.call-done = f32[4096,8192]{0,1:T(8,128)} call-done(%sparse-core-data-format-call.81.call-update)
  %sparse-core-data-format-call.82.call-start = ((f32[4096,8192]{1,0:T(8,128)}), f32[4096,8192]{0,1:T(8,128)}, u32[]) call-start(%Arg_139.1), async_execution_thread="sparsecore", to_apply=%called_computation.82, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.82.call-update = ((f32[4096,8192]{1,0:T(8,128)}), f32[4096,8192]{0,1:T(8,128)}, u32[]) call-update(%sparse-core-data-format-call.82.call-start)
  %sparse-core-data-format-call.82.call-done = f32[4096,8192]{0,1:T(8,128)} call-done(%sparse-core-data-format-call.82.call-update)
  %fusion.83 = f32[4096,8192]{0,1:T(8,128)} fusion(%sparse-core-data-format-call.81.call-done, %sparse-core-data-format-call.82.call-done), kind=kLoop, calls=%fused_compute
  %sparse-core-data-format-call.85.call-start = ((f32[4096,8192]{0,1:T(8,128)}), f32[4096,8192]{1,0:T(8,128)}, u32[]) call-start(%fusion.83), async_execution_thread="sparsecore", to_apply=%called_computation.85, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.85.call-update = ((f32[4096,8192]{0,1:T(8,128)}), f32[4096,8192]{1,0:T(8,128)}, u32[]) call-update(%sparse-core-data-format-call.85.call-start)
  %sparse-core-data-format-call.85.call-done = f32[4096,8192]{1,0:T(8,128)} call-done(%sparse-core-data-format-call.85.call-update)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{1,0:T(8,128)}) tuple(%sparse-core-data-format-call.85.call-done, %broadcast.3)
}
"""

# Past a couple of thousand arguments the compiler passes them as one tuple
# parameter; the activation arrives through a get-tuple-element (4096 rows,
# relaid out token-minor, so col).
HLO_TUPLED_PARAMETERS = """\
HloModule jit_forward

ENTRY %main.7 (param.1: (f32[4096,8192], f32[4096,8192])) -> (f32[4096,8192]) {
  %param.1 = (f32[4096,8192]{1,0:T(8,128)}, f32[4096,8192]{0,1:T(8,128)}) parameter(0)
  %get-tuple-element.138 = f32[4096,8192]{1,0:T(8,128)} get-tuple-element(%param.1), index=138
  %get-tuple-element.5 = f32[4096,8192]{0,1:T(8,128)} get-tuple-element(%param.1), index=5
  %copy.91 = f32[4096,8192]{0,1:T(8,128)} copy(%get-tuple-element.138)
  %fusion.92 = f32[4096,8192]{1,0:T(8,128)} fusion(%copy.91, %get-tuple-element.5), kind=kLoop, calls=%fused_compute
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.92)
}
"""

# 4096 rows: the received tensor is relaid out token-minor, then one branch
# computes on it while another copies it back to row-major for its consumer.
HLO_TOKEN_MINOR_BRANCH_BACK = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %copy.101 = f32[4096,8192]{0,1:T(8,128)} copy(%Arg_138.1)
  %fusion.102 = f32[4096,8192]{0,1:T(8,128)} fusion(%copy.101), kind=kLoop, calls=%fused_compute
  %copy.103 = f32[4096,8192]{1,0:T(8,128)} copy(%copy.101)
  %fusion.104 = f32[4096,8192]{1,0:T(8,128)} fusion(%copy.103, %fusion.102), kind=kLoop, calls=%fused_compute
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.104)
}
"""

# 4096 rows: relaid out token-minor, then a data-format call turns the value
# back to row-major before the only op that computes on it.
HLO_TOKEN_MINOR_FORMATTED_BACK = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %copy.111 = f32[4096,8192]{0,1:T(8,128)} copy(%Arg_138.1)
  %sparse-core-data-format-call.112.call-start = ((f32[4096,8192]{0,1:T(8,128)}), f32[4096,8192]{1,0:T(8,128)}, u32[]) call-start(%copy.111), async_execution_thread="sparsecore", to_apply=%called_computation.112, backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %sparse-core-data-format-call.112.call-update = ((f32[4096,8192]{0,1:T(8,128)}), f32[4096,8192]{1,0:T(8,128)}, u32[]) call-update(%sparse-core-data-format-call.112.call-start)
  %sparse-core-data-format-call.112.call-done = f32[4096,8192]{1,0:T(8,128)} call-done(%sparse-core-data-format-call.112.call-update)
  %fusion.113 = f32[4096,8192]{1,0:T(8,128)} fusion(%sparse-core-data-format-call.112.call-done), kind=kLoop, calls=%fused_compute
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.113)
}
"""

# 4096 rows: fusions that view the activation in 3-D, copy it to another
# layout there and view the result as 2-D again. The 2-D results happen to be
# token-minor (receive) and row-major (send), but each relayout acts on a 3-D
# view, which an unfused chain reads unknown; so must the fused one.
HLO_FUSED_VIEW_RELAYOUT = """\
HloModule jit_forward

%fused_view_in (param_0.1: f32[4096,8192]) -> f32[8192,4096] {
  %param_0.1 = f32[4096,8192]{1,0:T(8,128)} parameter(0)
  %bitcast.1 = f32[4096,4,2048]{2,1,0:T(8,128)} bitcast(%param_0.1)
  %copy.1 = f32[4096,4,2048]{0,2,1:T(8,128)} copy(%bitcast.1)
  ROOT %bitcast.2 = f32[8192,4096]{1,0:T(8,128)} bitcast(%copy.1)
}

%fused_view_out (param_0.2: f32[8192,4096]) -> f32[4096,8192] {
  %param_0.2 = f32[8192,4096]{1,0:T(8,128)} parameter(0)
  %bitcast.3 = f32[4,2048,4096]{2,1,0:T(8,128)} bitcast(%param_0.2)
  %copy.3 = f32[4,2048,4096]{1,0,2:T(8,128)} copy(%bitcast.3)
  ROOT %bitcast.4 = f32[4096,8192]{1,0:T(8,128)} bitcast(%copy.3)
}

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %fusion.121 = f32[8192,4096]{1,0:T(8,128)} fusion(%Arg_138.1), kind=kLoop, calls=%fused_view_in
  %fusion.122 = f32[8192,4096]{1,0:T(8,128)} fusion(%fusion.121), kind=kLoop, calls=%fused_compute
  %fusion.123 = f32[4096,8192]{1,0:T(8,128)} fusion(%fusion.122), kind=kLoop, calls=%fused_view_out
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.123)
}
"""

# 4096 rows: the producer emits token-minor (4, 128) tiles, a copy retiles
# them to (8, 128), and a final copy relays the value out row-major.
HLO_RETILED_BEFORE_TOKEN_MINOR = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %fusion.151 = f32[4096,8192]{0,1:T(4,128)} fusion(%Arg_138.1), kind=kLoop, calls=%fused_compute
  %copy.152 = f32[4096,8192]{0,1:T(8,128)} copy(%fusion.151)
  %copy.153 = f32[4096,8192]{1,0:T(8,128)} copy(%copy.152)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%copy.153)
}
"""

# 4096 rows: one data-format call takes both received tensors, so neither
# has one op it carries on through.
HLO_DATA_FORMAT_TWO_OPERANDS = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192], Arg_139.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)
  %sparse-core-data-format-call.161 = f32[4096,8192]{0,1:T(8,128)} custom-call(%Arg_138.1, %Arg_139.1), custom_call_target="tpu_custom_call", backend_config={"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}
  %fusion.162 = f32[4096,8192]{1,0:T(8,128)} fusion(%sparse-core-data-format-call.161), kind=kLoop, calls=%fused_compute
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%fusion.162)
}
"""

# 4096 rows: the producer's token-minor value bounces through two data-format
# calls (to row-major and back) before a copy relays it out.
_DATA_FORMAT = (
    'custom_call_target="tpu_custom_call", backend_config={"sparse_core_config":'
    '{"offload":"OFFLOAD_DATA_FORMATTING"}}'
)
HLO_DATA_FORMAT_BOUNCE = f"""\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {{
  %Arg_138.1 = f32[4096,8192]{{1,0:T(8,128)}} parameter(138)
  %fusion.171 = f32[4096,8192]{{0,1:T(8,128)}} fusion(%Arg_138.1), kind=kLoop, calls=%fused_compute
  %sparse-core-data-format-call.172 = f32[4096,8192]{{1,0:T(8,128)}} custom-call(%fusion.171), {_DATA_FORMAT}
  %sparse-core-data-format-call.173 = f32[4096,8192]{{0,1:T(8,128)}} custom-call(%sparse-core-data-format-call.172), {_DATA_FORMAT}
  %copy.174 = f32[4096,8192]{{1,0:T(8,128)}} copy(%sparse-core-data-format-call.173)
  ROOT %tuple.9 = (f32[4096,8192]{{1,0:T(8,128)}}) tuple(%copy.174)
}}
"""

# 4096 rows: the received tensor bounces through data-format calls (to
# token-minor, back to row-major, to token-minor again) before the compute.
HLO_RECEIVE_DATA_FORMAT_BOUNCE = f"""\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {{
  %Arg_138.1 = f32[4096,8192]{{1,0:T(8,128)}} parameter(138)
  %sparse-core-data-format-call.191 = f32[4096,8192]{{0,1:T(8,128)}} custom-call(%Arg_138.1), {_DATA_FORMAT}
  %sparse-core-data-format-call.192 = f32[4096,8192]{{1,0:T(8,128)}} custom-call(%sparse-core-data-format-call.191), {_DATA_FORMAT}
  %sparse-core-data-format-call.193 = f32[4096,8192]{{0,1:T(8,128)}} custom-call(%sparse-core-data-format-call.192), {_DATA_FORMAT}
  %fusion.194 = f32[4096,8192]{{1,0:T(8,128)}} fusion(%sparse-core-data-format-call.193), kind=kLoop, calls=%fused_compute
  ROOT %tuple.9 = (f32[4096,8192]{{1,0:T(8,128)}}) tuple(%fusion.194)
}}
"""

# 4096 rows: a reshape (not a bitcast) between the received tensor and the
# compute, and between the compute and the output.
HLO_RESHAPE = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %reshape.181 = f32[8192,4096]{1,0:T(8,128)} reshape(%Arg_138.1)
  %fusion.182 = f32[8192,4096]{1,0:T(8,128)} fusion(%reshape.181), kind=kLoop, calls=%fused_compute
  %reshape.183 = f32[4096,8192]{1,0:T(8,128)} reshape(%fusion.182)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%reshape.183)
}
"""

# 4096 rows: copies that keep the {1,0} order but change the tiles, into and
# out of the compute: a relayout no wire order removes.
HLO_RETILE = """\
HloModule jit_forward

ENTRY %main.7 (Arg_138.1: f32[4096,8192]) -> (f32[4096,8192]) {
  %Arg_138.1 = f32[4096,8192]{1,0:T(8,128)} parameter(138)
  %copy.131 = f32[4096,8192]{1,0:T(8,128)(2,1)} copy(%Arg_138.1)
  %fusion.132 = f32[4096,8192]{1,0:T(8,128)(2,1)} fusion(%copy.131), kind=kLoop, calls=%fused_compute
  %copy.133 = f32[4096,8192]{1,0:T(8,128)} copy(%fusion.132)
  ROOT %tuple.9 = (f32[4096,8192]{1,0:T(8,128)}) tuple(%copy.133)
}
"""


def _entry(hlo):
    return derive.parse_module(hlo)


SNIPPETS = [
    ("8192_data_format_call", HLO_8192, 8192, COL),
    ("8192_data_format_custom_call", HLO_8192_CUSTOM_CALL, 8192, COL),
    ("4096_fusion", HLO_4096, 4096, ROW),
    ("512_memory_space_copy", HLO_512, 512, ROW),
    ("4096_relayout_by_layout", HLO_RELAYOUT_BY_LAYOUT, 4096, COL),
    ("8192_square_projection", HLO_SQUARE_PROJECTION, 8192, ROW),
    ("4096_bitcast_then_copy", HLO_BITCAST_THEN_COPY, 4096, COL),
    ("512_same_order_copy_fusion", HLO_SAME_ORDER_COPY_FUSION, 512, ROW),
    ("4096_async_copy_relayout", HLO_ASYNC_COPY_RELAYOUT, 4096, COL),
    (
        "4096_data_format_start_takes_the_data",
        HLO_DATA_FORMAT_START_TAKES_THE_DATA,
        4096,
        COL,
    ),
]


class TestBoundaryReaders(unittest.TestCase):
    @parameterized.expand(SNIPPETS)
    def test_send_reads_the_producer_of_the_output(self, _, hlo, rows, want):
        reading = derive.read_send(_entry(hlo), output_index=0, rows=rows, width=WIDTH)
        self.assertEqual(reading.order, want, reading.evidence)

    @parameterized.expand(
        [
            (f"{name}_{index}", hlo, rows, want, index)
            for name, hlo, rows, want in SNIPPETS
            for index in (138, 139)
        ]
    )
    def test_receive_reads_the_consumers_of_the_parameter(
        self, _, hlo, rows, want, index
    ):
        reading = derive.read_receive(
            _entry(hlo), input_index=index, rows=rows, width=WIDTH
        )
        self.assertEqual(reading.order, want, reading.evidence)

    def test_a_transpose_relays_out_and_a_4d_value_reads_unknown(self):
        module = _entry(HLO_TRANSPOSE_AND_4D)
        rows = {"rows": 4096, "width": WIDTH}
        orders = (
            derive.read_receive(module, input_index=138, **rows),
            derive.read_receive(module, input_index=139, **rows),
            derive.read_send(module, output_index=0, **rows),
            derive.read_send(module, output_index=1, **rows),
        )
        self.assertEqual(
            [reading.order for reading in orders], [COL, None, COL, None], orders
        )

    @parameterized.expand(
        [
            ("tokens_stay_major", HLO_TOKENS_STAY_MAJOR, 128, 256),
            ("transpose_of_a_view", HLO_TRANSPOSE_OF_A_VIEW, 4096, 8192),
        ]
    )
    def test_a_relayout_that_keeps_the_tokens_off_minor_reads_unknown(
        self, _, hlo, rows, width
    ):
        module = _entry(hlo)
        receive = derive.read_receive(module, input_index=138, rows=rows, width=width)
        send = derive.read_send(module, output_index=0, rows=rows, width=width)
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIsNone(send.order, send.evidence)

    def test_a_token_minor_value_copied_back_on_one_branch_reads_unknown(self):
        module = _entry(HLO_TOKEN_MINOR_BRANCH_BACK)
        reading = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("fusion.102: col", reading.evidence)
        # Without the branch back, the same value reads col.
        alone = HLO_TOKEN_MINOR_BRANCH_BACK.replace(
            "fusion(%copy.103, %fusion.102)", "fusion(%fusion.102)"
        ).replace("  %copy.103 = f32[4096,8192]{1,0:T(8,128)} copy(%copy.101)\n", "")
        self.assertEqual(
            derive.read_receive(
                _entry(alone), input_index=138, rows=4096, width=WIDTH
            ).order,
            COL,
        )

    def test_a_token_minor_value_formatted_back_to_row_major_reads_unknown(self):
        module = _entry(HLO_TOKEN_MINOR_FORMATTED_BACK)
        reading = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn(
            "sparse-core-data-format-call.112.call-done: None", reading.evidence
        )

    def test_a_fusion_whose_relayout_leaves_a_view_reads_unknown(self):
        module = _entry(HLO_FUSED_VIEW_RELAYOUT)
        receive = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        send = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIsNone(send.order, send.evidence)

    def test_a_retiling_copy_is_evidence_for_neither_order(self):
        module = _entry(HLO_RETILE)
        receive = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        send = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        # The only evidence: the count stays off.
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIsNone(send.order, send.evidence)
        self.assertIn("changes the tiling", send.evidence)
        # Next to other evidence it votes unknown, so the count stays off.
        both = HLO_RETILE.replace("fusion(%copy.131)", "fusion(%copy.131, %Arg_138.1)")
        reading = derive.read_receive(
            _entry(both), input_index=138, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("copy.131: None", reading.evidence)
        # A copy that only changes memory space is not a retiling.
        moved = HLO_RETILE.replace("{1,0:T(8,128)(2,1)}", "{1,0:T(8,128)S(1)}")
        self.assertEqual(
            derive.read_receive(
                _entry(moved), input_index=138, rows=4096, width=WIDTH
            ).order,
            ROW,
        )

    @parameterized.expand(
        [
            # Receive relays {1,0} out to token-minor, send relays it back.
            (f"{side}_{name}", side, tiles)
            for side in ("receive", "send")
            for name, tiles in (("4_128", "T(4,128)"), ("8_128_2_1", "T(8,128)(2,1)"))
        ]
    )
    def test_a_relayout_that_also_retiles_reads_unknown(self, _, side, tiles):
        hlo = HLO_ASYNC_COPY_RELAYOUT.replace("{0,1:T(8,128)}", "{0,1:" + tiles + "}")
        module = _entry(hlo)
        if side == "receive":
            reading = derive.read_receive(
                module, input_index=138, rows=4096, width=WIDTH
            )
        else:
            reading = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        # In the wire's tiles, the same chains read col.
        self.assertEqual(
            derive.read_receive(
                _entry(HLO_ASYNC_COPY_RELAYOUT), input_index=138, rows=4096, width=WIDTH
            ).order,
            COL,
        )
        self.assertEqual(
            derive.read_send(
                _entry(HLO_ASYNC_COPY_RELAYOUT), output_index=0, rows=4096, width=WIDTH
            ).order,
            COL,
        )

    def test_a_token_minor_activation_in_other_tiles_reads_unknown(self):
        # Every step keeps the (4, 128) tiles, which the col order does not list.
        module = _entry(HLO_ASYNC_COPY_RELAYOUT.replace("T(8,128)", "T(4,128)"))
        receive = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        send = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIsNone(send.order, send.evidence)

    @parameterized.expand(
        [
            ("4_128", "{1,0:T(4,128)}"),
            ("8_128_2_1", "{1,0:T(8,128)(2,1)}"),
            ("untiled", "{1,0}"),
        ]
    )
    def test_a_row_major_activation_in_other_tiles_reads_unknown(self, _, layout):
        # The row order lists (8, 128) tiles too; every step keeps these.
        module = _entry(HLO_4096.replace("{1,0:T(8,128)}", layout))
        receive = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        send = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIsNone(send.order, send.evidence)

    def test_send_walks_past_the_token_minor_value_to_the_producer(self):
        module = _entry(HLO_RETILED_BEFORE_TOKEN_MINOR)
        reading = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("changes the tiling", reading.evidence)
        # Produced in the wire's tiles, the same chain reads col.
        produced = HLO_RETILED_BEFORE_TOKEN_MINOR.replace(
            "{0,1:T(4,128)}", "{0,1:T(8,128)}"
        )
        reading = derive.read_send(
            _entry(produced), output_index=0, rows=4096, width=WIDTH
        )
        self.assertEqual(reading.order, COL, reading.evidence)
        self.assertIn(
            "fusion.151 (fusion): token-minor from copy.152", reading.evidence
        )
        # A second relayout before the token-minor value reads unknown.
        relaid = produced.replace(
            "%fusion.151 = f32[4096,8192]{0,1:T(8,128)}",
            "%fusion.151 = f32[4096,8192]{1,0:T(8,128)}",
        )
        reading = derive.read_send(
            _entry(relaid), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        # The same through data-format calls, which reorder without a copy:
        # the retile behind a formatted-out value ...
        formatted = HLO_RETILED_BEFORE_TOKEN_MINOR.replace(
            "%copy.153 = f32[4096,8192]{1,0:T(8,128)} copy(%copy.152)",
            "%sparse-core-data-format-call.153 = f32[4096,8192]{1,0:T(8,128)} "
            'custom-call(%copy.152), custom_call_target="tpu_custom_call", '
            'backend_config={"sparse_core_config":{"offload":'
            '"OFFLOAD_DATA_FORMATTING"}}',
        ).replace("tuple(%copy.153)", "tuple(%sparse-core-data-format-call.153)")
        reading = derive.read_send(
            _entry(formatted), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        # ... and a row-major producer formatted to token-minor first.
        formatted_in = relaid.replace(
            "%copy.152 = f32[4096,8192]{0,1:T(8,128)} copy(%fusion.151)",
            "%copy.152 = f32[4096,8192]{0,1:T(8,128)} custom-call(%fusion.151), "
            'custom_call_target="tpu_custom_call", backend_config={'
            '"sparse_core_config":{"offload":"OFFLOAD_DATA_FORMATTING"}}',
        )
        reading = derive.read_send(
            _entry(formatted_in), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)

    def test_a_token_minor_value_bouncing_through_data_format_reads_unknown(self):
        module = _entry(HLO_DATA_FORMAT_BOUNCE)
        reading = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("change more than once", reading.evidence)
        # Three data-format calls and no copy.
        formatted = HLO_DATA_FORMAT_BOUNCE.replace(
            "%copy.174 = f32[4096,8192]{1,0:T(8,128)} copy(",
            "%copy.174 = f32[4096,8192]{1,0:T(8,128)} custom-call(",
        ).replace(
            "custom-call(%sparse-core-data-format-call.173)",
            f"custom-call(%sparse-core-data-format-call.173), {_DATA_FORMAT}",
        )
        self.assertIn("custom-call(%sparse-core-data-format-call.173), ", formatted)
        reading = derive.read_send(
            _entry(formatted), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        # Without the bounce the chain reads col.
        direct = HLO_DATA_FORMAT_BOUNCE.replace(
            "copy(%sparse-core-data-format-call.173)", "copy(%fusion.171)"
        )
        reading = derive.read_send(
            _entry(direct), output_index=0, rows=4096, width=WIDTH
        )
        self.assertEqual(reading.order, COL, reading.evidence)

    def test_send_needs_a_token_minor_relayout_input_and_a_2d_producer(self):
        # A transpose pair that keeps the tokens major: each relayout's input
        # is not a 2-D token-minor activation.
        transposed = (
            HLO_RESHAPE.replace(
                "%reshape.181 = f32[8192,4096]{1,0:T(8,128)} reshape(%Arg_138.1)",
                "%reshape.181 = f32[8192,4096]{0,1:T(8,128)} transpose(%Arg_138.1), "
                "dimensions={1,0}",
            )
            .replace(
                "%fusion.182 = f32[8192,4096]{1,0:T(8,128)} fusion(%reshape.181)",
                "%fusion.182 = f32[8192,4096]{0,1:T(8,128)} fusion(%reshape.181)",
            )
            .replace(
                "%reshape.183 = f32[4096,8192]{1,0:T(8,128)} reshape(%fusion.182)",
                "%reshape.183 = f32[4096,8192]{1,0:T(8,128)} transpose(%fusion.182), "
                "dimensions={1,0}",
            )
        )
        reading = derive.read_send(
            _entry(transposed), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("not a 2-D token-minor activation", reading.evidence)
        # The output is a view of a 3-D value the producer computes.
        viewed = HLO_RESHAPE.replace(
            "%fusion.182 = f32[8192,4096]{1,0:T(8,128)} fusion(%reshape.181)",
            "%fusion.182 = f32[4096,4,2048]{2,1,0:T(8,128)} fusion(%Arg_138.1)",
        ).replace(
            "%reshape.183 = f32[4096,8192]{1,0:T(8,128)} reshape(%fusion.182)",
            "%reshape.183 = f32[4096,8192]{1,0:T(8,128)} bitcast(%fusion.182)",
        )
        reading = derive.read_send(
            _entry(viewed), output_index=0, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("computes f32[4096,4,2048]", reading.evidence)

    def test_a_received_value_bouncing_through_data_format_votes_unknown(self):
        module = _entry(HLO_RECEIVE_DATA_FORMAT_BOUNCE)
        reading = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("sparse-core-data-format-call.192: None", reading.evidence)
        # One call to token-minor before the compute reads col.
        direct = "\n".join(
            line
            for line in HLO_RECEIVE_DATA_FORMAT_BOUNCE.replace(
                "fusion(%sparse-core-data-format-call.193)",
                "fusion(%sparse-core-data-format-call.191)",
            ).splitlines()
            if ".192 =" not in line and ".193 =" not in line
        )
        reading = derive.read_receive(
            _entry(direct), input_index=138, rows=4096, width=WIDTH
        )
        self.assertEqual(reading.order, COL, reading.evidence)

    def test_an_untracked_reshape_reads_unknown(self):
        module = _entry(HLO_RESHAPE)
        receive = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        self.assertIsNone(receive.order, receive.evidence)
        self.assertIn("reshape.181: None", receive.evidence)
        send = derive.read_send(module, output_index=0, rows=4096, width=WIDTH)
        self.assertIsNone(send.order, send.evidence)
        self.assertIn("an untracked reshape", send.evidence)

    @parameterized.expand([("arg_138", 138), ("arg_139", 139)])
    def test_an_op_with_no_one_carried_operand_votes_unknown(self, _, index):
        module = _entry(HLO_DATA_FORMAT_TWO_OPERANDS)
        reading = derive.read_receive(module, input_index=index, rows=4096, width=WIDTH)
        self.assertIsNone(reading.order, reading.evidence)
        self.assertIn("sparse-core-data-format-call.161: None", reading.evidence)

    def test_a_fused_retile_viewed_back_reads_unknown(self):
        # Inside the fusions a copy retiles and a bitcast views the result in
        # the wire's tiles again; the bytes are not where either order puts them.
        hlo = HLO_SAME_ORDER_COPY_FUSION.replace(
            "  ROOT %copy.1 = f32[512,8192]{1,0:T(8,128)S(1)} copy(%param_0.1)",
            "  %copy.1 = f32[512,8192]{1,0:T(8,128)(2,1)} copy(%param_0.1)\n"
            "  ROOT %bitcast.1 = f32[512,8192]{1,0:T(8,128)S(1)} bitcast(%copy.1)",
        ).replace(
            "  ROOT %copy.2 = f32[512,8192]{1,0:T(8,128)} copy(%param_0.2)",
            "  %copy.2 = f32[512,8192]{1,0:T(8,128)(2,1)} copy(%param_0.2)\n"
            "  ROOT %bitcast.2 = f32[512,8192]{1,0:T(8,128)} bitcast(%copy.2)",
        )
        module = _entry(hlo)
        for index in (138, 139):
            receive = derive.read_receive(
                module, input_index=index, rows=512, width=WIDTH
            )
            self.assertIsNone(receive.order, receive.evidence)
        send = derive.read_send(module, output_index=0, rows=512, width=WIDTH)
        self.assertIsNone(send.order, send.evidence)
        self.assertIn("changes the tiling", send.evidence)

    def test_a_bitcast_to_other_tiles_reads_unknown(self):
        # The bitcast keeps the bytes, but the 2-D activation it leaves is not
        # in the tiles the row order lists.
        hlo = HLO_4096.replace(
            "fusion(%Arg_138.1, %Arg_139.1)", "fusion(%bitcast.5, %Arg_139.1)"
        ).replace(
            "  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)\n",
            "  %Arg_139.1 = f32[4096,8192]{1,0:T(8,128)} parameter(139)\n"
            "  %bitcast.5 = f32[4096,8192]{1,0:T(4,128)} bitcast(%Arg_138.1)\n",
        )
        reading = derive.read_receive(
            _entry(hlo), input_index=138, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)

    @parameterized.expand(
        [
            ("call", HLO_8192),
            ("custom_call", HLO_8192_CUSTOM_CALL),
        ]
    )
    def test_a_data_format_call_that_only_retiles_reads_unknown(self, _, hlo):
        # The data-format calls keep their order and change the tiles only.
        retiled = hlo.replace("{0,1:T(8,128)}", "{1,0:T(8,128)(2,1)}")
        module = _entry(retiled)
        send = derive.read_send(module, output_index=0, rows=8192, width=WIDTH)
        self.assertIsNone(send.order, send.evidence)
        self.assertIn("changes the tiling", send.evidence)
        for index in (138, 139):
            receive = derive.read_receive(
                module, input_index=index, rows=8192, width=WIDTH
            )
            self.assertIsNone(receive.order, receive.evidence)
        # Changing memory space only keeps the reading.
        moved = hlo.replace("{0,1:T(8,128)}", "{0,1:T(8,128)S(1)}")
        self.assertEqual(
            derive.read_send(
                _entry(moved), output_index=0, rows=8192, width=WIDTH
            ).order,
            COL,
        )

    def test_tupled_parameters_resolve_through_their_tuple_element(self):
        module = _entry(HLO_TUPLED_PARAMETERS)
        reading = derive.read_receive(module, input_index=138, rows=4096, width=WIDTH)
        self.assertEqual(reading.order, COL, reading.evidence)
        self.assertEqual(derive.entry_parameter(module, 5).name, "get-tuple-element.5")
        # The layout check reads the tuple element serving bound in {0,1}.
        self.assertIsNone(derive._replay_error(module, [[]] * 5 + [[0, 1]]))
        self.assertIn(
            "parameter(138)", derive._replay_error(module, [[]] * 138 + [[0, 1]])
        )

    def test_a_bitcast_to_another_shape_then_computed_on_reads_unknown(self):
        # Argument 139 viewed as [4096, 2, 4096] (the same bytes) and computed
        # on in that shape.
        hlo = HLO_BITCAST_THEN_COPY.replace(
            "%bitcast.23 = f32[8192,4096]{0,1:T(8,128)} bitcast(%Arg_139.1)",
            "%bitcast.23 = f32[4096,2,4096]{2,1,0:T(8,128)} bitcast(%Arg_139.1)",
        ).replace("fusion(%copy.22, %copy.24)", "fusion(%copy.22, %bitcast.23)")
        reading = derive.read_receive(
            _entry(hlo), input_index=139, rows=4096, width=WIDTH
        )
        self.assertIsNone(reading.order, reading.evidence)

    def test_parse_follows_wrapped_instructions_and_computation_footers(self):
        module = derive.parse_module(HLO_8192)
        body = module.computations["called_computation.19"]["custom-call.9"]
        self.assertEqual(body.opcode, "custom-call")
        self.assertIn('"body":"TUzvUgFNTElS"', body.attributes)
        # The ENTRY computation after the footer parses whole.
        self.assertTrue(module.entry["tuple.202"].root)

    def test_consumers_that_disagree_read_unknown(self):
        hlo = HLO_8192.replace(
            "  %broadcast.311",
            "  %fusion.9 = f32[8192]{0} fusion(%Arg_139.1), kind=kLoop, "
            "calls=%fused_computation.9\n  %broadcast.311",
        )
        reading = derive.read_receive(
            _entry(hlo), input_index=139, rows=8192, width=WIDTH
        )
        self.assertIsNone(reading.order)
        self.assertIn("fusion.9", reading.evidence)


def _reading(stage, rows, send=None, receive=None, error=None):
    return ModuleReading(
        stage,
        rows,
        f"stage{stage}/rows{rows}.mlir",
        None if send is None else Reading(send, ""),
        None if receive is None else Reading(receive, ""),
        error,
    )


def _pipeline(rows, orders):
    """Three stages at ``rows``: stage 0 sends, 1 receives and sends, 2 receives;
    ``orders`` are the four boundary readings in that order."""
    s0, r1, s1, r2 = orders
    return [
        _reading(0, rows, send=s0),
        _reading(1, rows, send=s1, receive=r1),
        _reading(2, rows, receive=r2),
    ]


class TestResolve(unittest.TestCase):
    def resolve(self, readings, dtype="float32"):
        return derive.resolve(readings, pp_size=3, width=WIDTH, dtype=dtype)

    def test_a_count_takes_the_order_every_boundary_reads(self):
        readings = _pipeline(8192, (COL,) * 4) + _pipeline(4096, (ROW,) * 4)
        resolved = self.resolve(readings)
        self.assertEqual(resolved[8192][0], COL)
        self.assertEqual(resolved[4096][0], ROW)

    @parameterized.expand(
        [
            ("boundary_disagrees", _pipeline(8192, (COL, COL, COL, ROW))),
            ("reading_unknown", _pipeline(8192, (COL, COL, None, COL))),
            ("stage_not_captured", _pipeline(8192, (COL,) * 4)[:2]),
            (
                "module_failed",
                _pipeline(8192, (COL,) * 4)[:2]
                + [_reading(2, 8192, error="compile failed")],
            ),
            # Two modules of one stage at a count (batch-size buckets) both vote.
            (
                "second_module_disagrees",
                _pipeline(8192, (COL,) * 4) + [_reading(1, 8192, ROW, ROW)],
            ),
            # 1000 rows are not a multiple of the 128-token col tile.
            ("count_does_not_tile", _pipeline(1000, (COL,) * 4)),
        ]
    )
    def test_any_doubt_leaves_the_count_off(self, _, readings):
        ((order, reason),) = self.resolve(readings).values()
        self.assertIsNone(order, reason)

    def test_a_16_bit_transfer_is_off(self):
        resolved = self.resolve(_pipeline(4096, (ROW,) * 4), dtype="bfloat16")
        self.assertIsNone(resolved[4096][0])

    def test_table_carries_the_compiler_and_parses(self):
        table = derive.emit_table({4096: ROW, 8192: COL, 2048: None}, "0123456789ab")
        self.assertEqual(table, "compiler=0123456789ab;8192:col,4096:row")
        self.assertEqual(
            pp_wire._parse_table(table),
            ({"compiler": "0123456789ab"}, {8192: COL, 4096: ROW}, None),
        )


FINGERPRINT = "0123456789ab"
# The capture writer of the test launch (pp_wire.capture_writer).
WRITER = "a1b2c3d4e5f6"
LIBTPU_SHA256 = "0123456789ab" + "0" * 52
FLAGS = {"LIBTPU_INIT_ARGS": "--xla_tpu_example=true", "XLA_FLAGS": ""}


def _tag(
    flags=FLAGS,
    xla_options="",
    chip="TPU7x",
    torch_tpu=derive.SERVING_COMPILER_OPTIONS_TORCH_TPU,
):
    """The compiler tag serving computes for the test libtpu, chip, torch_tpu
    release and flags."""
    env = {**flags, pp_wire.XLA_OPTIONS_ENV_VAR: xla_options}
    return pp_wire.compiler_tag(LIBTPU_SHA256, env, chip=chip, torch_tpu=torch_tpu)


def _sidecar(stage, rows, text, **overrides):
    """A capture sidecar of a three-stage run, as pp_wire.WireCapture writes it."""
    return {
        "config_digest": "0a0b0c0d0e0f",
        "stage": stage,
        "pp_size": 3,
        "tp_size": 1,
        "layers": [stage * 4, stage * 4 + 4],
        "width": WIDTH,
        "pp_wire_tiles": True,
        "libtpu": FINGERPRINT,
        "compiler_flags": FLAGS,
        "xla_options": "",
        "chip": "TPU7x",
        "handoff": "buffered",
        "torch_tpu": derive.SERVING_COMPILER_OPTIONS_TORCH_TPU,
        "num_partitions": 1,
        "rows": rows,
        "dtype": "float32",
        "hidden_input": None if stage == 0 else 139,
        "hidden_output": None if stage == 2 else 0,
        "stream_inputs": [] if stage == 0 else [138, 139],
        "argument_layouts": [[]] * 140,
        "donated_inputs": [],
        "passthrough_results": [],
        "residual_output": None,
        "module_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "writer": WRITER,
        **overrides,
    }


# Module bodies for the partition check: a replicated sharding, which leaves
# each partition the whole array, a maximal one, and one that splits it.
PLAIN_PARTITION_BODY = (
    '%0 = stablehlo.add %a, %a {mhlo.sharding = "{replicated}"} : tensor<8xf32>'
)
MAXIMAL_BODY = (
    '%1 = stablehlo.add %a, %a {mhlo.sharding = "{maximal device=0}"} : tensor<8xf32>'
)
SHARDED_BODY = (
    '%0 = stablehlo.add %a, %a {mhlo.sharding = "{devices=[2,1]0,1}"} : tensor<8x8xf32>'
)


class TestCaptureToTable(unittest.TestCase):
    """Capture directory to table, with the deviceless compile stubbed: each
    module's text names the HLO snippet it compiles to."""

    SNIPPETS = {"m8192": HLO_8192, "m4096": HLO_4096}

    def derive(
        self,
        overrides=lambda stage, rows: {},
        failing=(),
        stages=range(3),
        device_kind="TPU7x",
        flags=FLAGS,
        accept_torch_tpu=None,
        body=lambda stage, rows: "",
        on_topology=lambda: None,
        launch=lambda stage: {"launch": WRITER, "writers": [WRITER]},
        returned=lambda stage, rows: "%0",
        layout_mode=lambda index, layout: "default",
        snippets=None,
    ):
        compiled = []
        snippets = snippets or self.SNIPPETS

        def topology_device_kind(topology):
            on_topology()
            return device_kind

        self.interfaces = []

        def compile_deviceless(text, topology, **interface):
            compiled.append(text)
            self.interfaces.append(interface)
            name = text.split("@")[1].split()[0]
            if name in failing:
                raise RuntimeError(f"cannot compile {name}")
            # The layout mode each argument compiled in, as XLA records it.
            layouts = interface["argument_layouts"]
            modes = ";".join(
                layout_mode(index, layout) if not layout else "{}"
                for index, layout in enumerate(layouts)
            )
            return snippets[name].replace(
                "HloModule jit_forward",
                f'HloModule jit_forward, frontend_attributes={{arg_layout_modes="{modes}"}}',
                1,
            )

        with tempfile.TemporaryDirectory() as tmp:
            for stage in stages:
                for rows, name in ((8192, "m8192"), (4096, "m4096")):
                    text = (
                        f"module @{name} {{\n  func.func public @main(%arg0: "
                        f"tensor<8xf32>) -> (tensor<8xf32>) {{\n"
                        f"{body(stage, rows)}\n    return {returned(stage, rows)} "
                        ": tensor<8xf32>\n  }}\n}}"
                    )
                    directory = Path(tmp, f"stage{stage}")
                    directory.mkdir(exist_ok=True)
                    (directory / f"rows{rows}-x.mlir").write_text(text)
                    sidecar = _sidecar(
                        stage,
                        rows,
                        text,
                        **{"compiler_flags": flags, **overrides(stage, rows)},
                    )
                    (directory / f"rows{rows}-x.json").write_text(json.dumps(sidecar))
                record = launch(stage)
                if record is not None:
                    (directory / pp_wire.LAUNCH_RECORD).write_text(json.dumps(record))
            with (
                patch.dict(os.environ, flags),
                patch.object(derive, "compile_deviceless", compile_deviceless),
                patch.object(
                    derive,
                    "_this_libtpu_fingerprint",
                    return_value=(FINGERPRINT, "/lib/libtpu.so"),
                ),
                patch.object(pp_wire, "libtpu_digest", return_value=LIBTPU_SHA256),
                patch.object(derive, "topology_device_kind", topology_device_kind),
            ):
                report = derive.derive(
                    Path(tmp), topology="tpu7x:2x2x1", accept_torch_tpu=accept_torch_tpu
                )
                return report, compiled

    def test_a_capture_derives_its_table(self):
        report, compiled = self.derive()
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")
        # Stages with the same module text and interface compile once.
        self.assertEqual(len(compiled), 2)
        self.assertEqual(len(report["modules"]), 6)

    def test_a_model_that_does_not_opt_in_gets_a_diagnostic_report(self):
        report, _ = self.derive(lambda stage, rows: {"pp_wire_tiles": stage != 1})
        self.assertIsNone(report["table"])
        self.assertEqual(report["notes"], [derive.DIAGNOSTIC_ONLY])
        self.assertEqual(report["rows"]["8192"]["order"], COL)

    @parameterized.expand(
        [
            ("config_digest", {"config_digest": "ffffffffffff"}, "mixes runs"),
            ("libtpu", {"libtpu": "ffffffffffff"}, "TPU_LIBRARY_PATH"),
            ("compiler_flags", {"compiler_flags": {**FLAGS, "XLA_FLAGS": "--x"}}, ""),
        ]
    )
    def test_a_capture_another_compile_wrote_is_refused(self, _, override, words):
        # One stage from another run, or a capture this process can't replay.
        if _ == "config_digest":
            overrides = lambda stage, rows: override if stage == 2 else {}
        else:
            overrides = lambda stage, rows: override
        with self.assertRaisesRegex(ValueError, words):
            self.derive(overrides)

    @parameterized.expand(
        [
            ("overlap", 1, None, [2, 8], "overlap or leave a gap"),
            ("gap", 2, None, [9, 12], "overlap or leave a gap"),
            ("not_from_layer_0", 0, None, [1, 4], "overlap or leave a gap"),
            ("two_ranges", 1, 4096, [4, 9], "several layer ranges"),
        ]
    )
    def test_stages_that_do_not_partition_the_layers_are_refused(
        self, _, bad_stage, bad_rows, layers, words
    ):
        def overrides(stage, rows):
            hit = stage == bad_stage and bad_rows in (None, rows)
            return {"layers": layers} if hit else {}

        with self.assertRaisesRegex(ValueError, words):
            self.derive(overrides)

    def test_tensor_parallel_capture_gives_a_report_without_a_table(self):
        report, _ = self.derive(lambda stage, rows: {"tp_size": 2}, failing={"m8192"})
        self.assertIsNone(report["table"])
        self.assertEqual(report["notes"], [derive.TP_REPLAY_UNSUPPORTED])
        self.assertIn("TP > 1 replay unsupported", report["notes"][0])
        # The readings stay in the report; a count that fails to compile is
        # off with the error, without a crash.
        self.assertEqual(report["rows"]["4096"]["order"], ROW)
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("cannot compile m8192", report["rows"]["8192"]["reason"])
        (single, _) = self.derive()
        self.assertEqual(single["notes"], [])

    def test_serving_xla_options_give_a_report_without_a_table(self):
        report, _ = self.derive(lambda stage, rows: {"xla_options": "--xla_x=1"})
        self.assertIsNone(report["table"])
        self.assertEqual(report["notes"], [derive.XLA_OPTIONS_NOT_REPLAYED])
        self.assertIn("serving XLA options not replayed", report["notes"][0])
        self.assertEqual(report["rows"]["8192"]["order"], COL)

    def test_another_chip_kind_gives_a_report_without_a_table(self):
        report, _ = self.derive(device_kind="TPU v6 lite")
        self.assertIsNone(report["table"])
        (note,) = report["notes"]
        self.assertIn("'TPU7x'", note)
        self.assertIn("'TPU v6 lite'", note)
        self.assertEqual(report["rows"]["8192"]["order"], COL)

    def test_a_width_serving_refuses_gives_a_report_without_a_table(self):
        report, _ = self.derive(lambda stage, rows: {"width": 128})
        self.assertIsNone(report["table"])
        (note,) = report["notes"]
        self.assertIn("serving refuses the width", note)
        self.assertIn(pp_wire.wire_width_refusal(128), note)

    def test_a_lockstep_capture_gives_a_report_without_a_table(self):
        report, _ = self.derive(lambda stage, rows: {"handoff": "lockstep"})
        self.assertIsNone(report["table"])
        self.assertEqual(report["notes"], [derive.LOCKSTEP_HANDOFF])
        self.assertEqual(report["rows"]["8192"]["order"], COL)

    def test_the_report_lists_the_replayed_compile_options(self):
        report, _ = self.derive()
        self.assertEqual(
            report["compiler_options"]["replayed"],
            dict(derive.SERVING_COMPILER_OPTIONS),
        )
        self.assertEqual(
            self.interfaces[0]["compiler_options"],
            dict(derive.SERVING_COMPILER_OPTIONS),
        )
        # XLA_FLAGS that name excess precision decide it, as in torch_tpu.
        flags = {**FLAGS, "XLA_FLAGS": "--xla_allow_excess_precision=true"}
        report, _ = self.derive(flags=flags)
        self.assertEqual(
            report["compiler_options"]["set_by_xla_flags"],
            ["xla_allow_excess_precision"],
        )
        self.assertNotIn(
            "xla_allow_excess_precision", self.interfaces[0]["compiler_options"]
        )
        self.assertIsNotNone(report["table"])
        # An option JAX cannot carry: listed, and a report only.
        options = {**derive.SERVING_COMPILER_OPTIONS, "xla_optimization_level": "O1"}
        with patch.object(derive, "SERVING_COMPILER_OPTIONS", options):
            report, _ = self.derive()
        self.assertIsNone(report["table"])
        self.assertEqual(
            report["compiler_options"]["not_replayed"], ["xla_optimization_level"]
        )
        (note,) = report["notes"]
        self.assertIn("xla_optimization_level", note)

    def test_another_torch_tpu_release_gives_a_report_without_a_table(self):
        report, _ = self.derive(lambda stage, rows: {"torch_tpu": "0.2.2"})
        self.assertIsNone(report["table"])
        (note,) = report["notes"]
        self.assertIn(
            f"compile options mirrored from torch_tpu "
            f"{derive.SERVING_COMPILER_OPTIONS_TORCH_TPU}, capture used 0.2.2",
            note,
        )

    def test_a_module_that_is_not_its_sidecars_reads_as_an_error(self):
        # Stage 1's 8192-row module was overwritten after its sidecar.
        report, _ = self.derive(
            lambda stage, rows: (
                {"module_sha256": "0" * 64} if (stage, rows) == (1, 8192) else {}
            )
        )
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("sidecar records", report["rows"]["8192"]["reason"])
        self.assertEqual(report["rows"]["4096"]["order"], ROW)

    def test_an_accepted_torch_tpu_release_emits_the_table_with_a_header(self):
        report, _ = self.derive(
            lambda stage, rows: {"torch_tpu": "0.2.2"}, accept_torch_tpu="0.2.2"
        )
        # Tagged with the release serving runs, not the mirrored one.
        self.assertEqual(
            report["table"], f"compiler={_tag(torch_tpu='0.2.2')};8192:col,4096:row"
        )
        self.assertEqual(report["notes"], [])
        (override,) = report["overrides"]
        self.assertIn("capture used 0.2.2", override)
        self.assertIn("--accept-torch-tpu 0.2.2", override)
        # Another accepted value leaves the gate in place.
        other, _ = self.derive(
            lambda stage, rows: {"torch_tpu": "0.2.2"}, accept_torch_tpu="0.2.3"
        )
        self.assertIsNone(other["table"])
        # The CLI prints the override as a comment line above the table.
        out = io.StringIO()
        with (
            patch.object(derive, "derive", return_value=report),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            derive.main(
                ["dir", "--topology", "tpu7x:2x2x1", "--accept-torch-tpu", "0.2.2"]
            )
        self.assertEqual(
            out.getvalue().splitlines(), [f"# {override}", report["table"]]
        )

    def test_a_capture_without_a_torch_tpu_release_needs_an_explicit_accept(self):
        report, _ = self.derive(lambda stage, rows: {"torch_tpu": None})
        self.assertIsNone(report["table"])
        self.assertEqual(report["overrides"], [])
        (note,) = report["notes"]
        self.assertIn("capture used None", note)

    def test_unset_and_empty_compiler_flags_match(self):
        # The capture had XLA_FLAGS unset; this process exports it empty.
        report, _ = self.derive(
            lambda stage, rows: {"compiler_flags": {**FLAGS, "XLA_FLAGS": None}}
        )
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")

    def test_stages_differing_only_by_unset_and_empty_flags_are_one_run(self):
        # A multi-host capture: one host had XLA_FLAGS unset, the others empty.
        report, _ = self.derive(
            lambda stage, rows: (
                {"compiler_flags": {**FLAGS, "XLA_FLAGS": None}} if stage == 1 else {}
            )
        )
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")

    def test_flags_jax_appends_at_init_are_compared(self):
        # On a TPU VM, importing JAX appends a flag to LIBTPU_INIT_ARGS; the
        # replay would run with it, so the capture's flags no longer match.
        def jax_init():
            os.environ["LIBTPU_INIT_ARGS"] += " --xla_tpu_example_barrier=true"

        with self.assertRaisesRegex(ValueError, "the capture ran with") as caught:
            self.derive(on_topology=jax_init)
        # The values to export, as the capture recorded them.
        self.assertIn(
            "export LIBTPU_INIT_ARGS=--xla_tpu_example=true XLA_FLAGS=''",
            str(caught.exception),
        )

    def test_the_flag_jax_appends_on_a_chip_host_gets_its_own_advice(self):
        def jax_init():
            os.environ["LIBTPU_INIT_ARGS"] += (
                " --xla_tpu_use_enhanced_launch_barrier=true"
            )

        with self.assertRaisesRegex(ValueError, "importing JAX appended"):
            self.derive(on_topology=jax_init)

    def test_a_flag_serving_had_differing_in_whitespace_is_a_plain_mismatch(self):
        # Serving ran with the flag; here only the whitespace differs. The tag
        # hashes the raw string, so it is a mismatch, but not JAX's doing.
        flags = {
            **FLAGS,
            "LIBTPU_INIT_ARGS": "--xla_tpu_use_enhanced_launch_barrier=true",
        }

        def respace():
            os.environ["LIBTPU_INIT_ARGS"] = " " + os.environ["LIBTPU_INIT_ARGS"]

        with self.assertRaisesRegex(ValueError, "the capture ran with"):
            self.derive(flags=flags, on_topology=respace)

        # Serving had the flag, so JAX did not append it a second time.
        def again():
            os.environ["LIBTPU_INIT_ARGS"] += (
                " --xla_tpu_use_enhanced_launch_barrier=true"
            )

        with self.assertRaisesRegex(ValueError, "the capture ran with"):
            self.derive(flags=flags, on_topology=again)

    def test_a_torch_tpu_chip_spelling_matches_its_topology(self):
        report, _ = self.derive(
            lambda stage, rows: {"chip": "TPU v5e"}, device_kind="TPU v5 lite"
        )
        self.assertEqual(report["notes"], [])
        self.assertEqual(
            report["table"], f"compiler={_tag(chip='TPU v5e')};8192:col,4096:row"
        )

    @parameterized.expand(
        [
            ("v5e", "TPU v5e", "TPU v5 lite", True),
            ("v5p", "TPU v5p", "TPU v5", True),
            ("v6e", "TPU v6 lite", "TPU v6 lite", True),
            ("7x", "TPU7x", "TPU7x", True),
            ("v5e_on_v5p", "TPU v5e", "TPU v5", False),
            # A spelling the table does not know passes through, failing closed.
            ("unknown_spelling", "TPU v8", "TPU7x", False),
            ("unknown", None, "TPU7x", False),
        ]
    )
    def test_same_chip(self, _, captured, topology_kind, want):
        self.assertEqual(derive.same_chip(captured, topology_kind), want)

    def test_a_capture_mixing_launches_is_refused(self):
        # Launch 1 wrote stage 0 and died; launch 2 wrote stages 1 and 2.
        with self.assertRaisesRegex(ValueError, "is missing"):
            self.derive(
                lambda stage, rows: {"writer": "0" * 12} if stage == 0 else {},
                launch=lambda stage: (
                    None if stage == 0 else {"launch": WRITER, "writers": [WRITER]}
                ),
            )
        # Every stage has a record, but stage 0's modules are another writer's.
        with self.assertRaisesRegex(ValueError, "mixes launches"):
            self.derive(lambda stage, rows: {"writer": "0" * 12} if stage == 0 else {})
        # Records of two launches.
        with self.assertRaisesRegex(ValueError, "mixes launches"):
            self.derive(
                launch=lambda stage: {
                    "launch": WRITER if stage else "0" * 12,
                    "writers": [WRITER],
                }
            )
        # A lockstep capture gives a report only and has no records.
        report, _ = self.derive(
            lambda stage, rows: {"handoff": "lockstep"}, launch=lambda stage: None
        )
        self.assertIsNone(report["table"])

    def test_a_module_returning_an_undonated_argument_is_not_replayed(self):
        # What the trace's identity check misses (an alias of a placeholder)
        # still shows in the module: @main returns its argument.
        report, _ = self.derive(
            returned=lambda stage, rows: "%arg0" if (stage, rows) == (1, 8192) else "%0"
        )
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("returns arguments [0]", report["rows"]["8192"]["reason"])
        self.assertEqual(report["table"], f"compiler={_tag()};4096:row")
        # Donated, it aliases its layout through donation.
        report, _ = self.derive(
            lambda stage, rows: {"donated_inputs": [0]},
            returned=lambda stage, rows: "%arg0",
        )
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")

    def test_returned_arguments_reads_only_mains_return(self):
        text = (
            "module @m {\n"
            "  func.func private @helper(%arg0: tensor<8xf32>) -> tensor<8xf32> {\n"
            "    return %arg0 : tensor<8xf32>\n  }\n"
            "  func.func public @main(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>, "
            '%arg2: tensor<8xf32>) -> (tensor<8xf32> {jax.result_info = "r"}, '
            "tensor<8xf32>, tensor<8xf32>) {\n"
            "    %0 = stablehlo.case(%c) ({\n      stablehlo.return %arg0 : "
            "tensor<8xf32>\n    })\n"
            "    return %0, %arg1, %arg2 : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>\n"
            "  }\n}"
        )
        self.assertEqual(derive.returned_arguments(text, donated=[2]), [1])

    def test_an_argument_off_the_default_layout_is_not_replayed(self):
        report, _ = self.derive(
            layout_mode=lambda index, layout: "auto" if index == 7 else "default"
        )
        for rows in ("8192", "4096"):
            self.assertIsNone(report["rows"][rows]["order"])
            self.assertIn(
                "argument 7 compiled in layout mode 'auto'",
                report["rows"][rows]["reason"],
            )

    def test_the_send_order_needs_the_residual_output_to_agree(self):
        residual = lambda stage, rows: {"residual_output": None if stage == 2 else 1}
        # Output 1 is a broadcast of a scalar: any layout.
        hlo_4096 = HLO_4096.replace(
            "  ROOT %tuple.202",
            "  %broadcast.311 = f32[4096,8192]{1,0:T(8,128)} broadcast(%constant.2), "
            "dimensions={}\n  ROOT %tuple.202",
        )
        report, _ = self.derive(
            residual, snippets={"m8192": HLO_8192, "m4096": hlo_4096}
        )
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")
        # A computed row-major residual next to a token-minor hidden state.
        computed = HLO_8192.replace(
            "broadcast(%constant.2), dimensions={}",
            "fusion(%Arg_138.1), kind=kLoop, calls=%fused_compute",
        )
        report, _ = self.derive(
            residual, snippets={"m8192": computed, "m4096": hlo_4096}
        )
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("the residual output reads row", json.dumps(report["modules"]))
        self.assertEqual(report["table"], f"compiler={_tag()};4096:row")

    @parameterized.expand(
        [
            (
                "function_attributes",
                '(tensor<8xf32>) attributes {mhlo.frontend_attributes = {a = "{"}}',
            ),
            ("result_attributes", 'tensor<8xf32> {jax.result_info = "r"}'),
            (
                "both",
                '(tensor<8xf32> {jax.result_info = "r"}) attributes {x = 1 : i32}',
            ),
        ]
    )
    def test_returned_arguments_skips_attribute_dicts_before_the_body(
        self, _, signature
    ):
        body = " {\n    return %arg0 : tensor<8xf32>\n  }\n}"
        head = "module @m {\n  func.func public @main(%arg0: tensor<8xf32>) -> "
        self.assertEqual(
            derive.returned_arguments(head + signature + body, donated=[]), [0]
        )

    def test_a_main_without_a_top_level_return_is_refused(self):
        text = (
            "module @m {\n  func.func public @main(%arg0: tensor<8xf32>) -> "
            '(tensor<8xf32>) {\n    "func.return"(%arg0) : (tensor<8xf32>) -> ()\n'
            "  }\n}"
        )
        with self.assertRaisesRegex(ValueError, "no top-level return"):
            derive.returned_arguments(text, donated=[])

    def test_a_module_passing_an_argument_through_is_not_replayed(self):
        report, _ = self.derive(
            lambda stage, rows: (
                {"passthrough_results": [1]} if (stage, rows) == (1, 8192) else {}
            )
        )
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("pass an argument through", report["rows"]["8192"]["reason"])
        self.assertEqual(report["table"], f"compiler={_tag()};4096:row")

    def test_the_tag_binds_the_capture_chip_and_torch_tpu(self):
        tags = {
            _tag(),
            _tag(chip="TPU v6 lite"),
            _tag(torch_tpu="0.2.2"),
        }
        self.assertEqual(len(tags), 3)

    def test_several_partitions_without_sharding_or_collectives_keep_the_table(self):
        # As the PP16 capture: TP 1, replicated shardings only.
        report, _ = self.derive(
            lambda stage, rows: {"num_partitions": 16},
            body=lambda stage, rows: PLAIN_PARTITION_BODY,
        )
        self.assertEqual(report["table"], f"compiler={_tag()};8192:col,4096:row")
        self.assertEqual(report["notes"], [])
        # One partition: a maximal sharding places on the only device.
        single, _ = self.derive(body=lambda stage, rows: MAXIMAL_BODY)
        self.assertEqual(single["table"], f"compiler={_tag()};8192:col,4096:row")

    @parameterized.expand(
        [
            ("collective", {}, "stablehlo.all_reduce", "collective all_reduce"),
            ("sharding", {}, SHARDED_BODY, "sharding {devices=[2,1]0,1}"),
            ("maximal", {}, MAXIMAL_BODY, "sharding {maximal device=0}"),
            (
                "partition_id",
                {},
                "%0 = stablehlo.partition_id : tensor<ui32>",
                "per-partition value partition_id",
            ),
            ("tp", {"tp_size": 2}, "", "tp > 1"),
        ]
    )
    def test_several_partitions_that_could_differ_give_a_report(
        self, _, extra, body, words
    ):
        report, _ = self.derive(
            lambda stage, rows: {"num_partitions": 16, **extra},
            body=lambda stage, rows: body if stage == 1 else "",
        )
        self.assertIsNone(report["table"])
        note = report["notes"][-1]
        self.assertIn("16 partitions", note)
        self.assertIn(words, note)

    def test_a_sidecar_without_a_field_is_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp, "stage0")
            directory.mkdir()
            sidecar = _sidecar(0, 4096, "module @m4096 {}")
            del sidecar["torch_tpu"]
            (directory / "rows4096-x.json").write_text(json.dumps(sidecar))
            with self.assertRaisesRegex(ValueError, r"lacks \['torch_tpu'\]"):
                derive._load_capture(Path(tmp))

    def test_a_missing_middle_stage_is_named(self):
        with self.assertRaisesRegex(ValueError, "stage 1 not captured"):
            self.derive(stages=(0, 2))

    def test_a_module_that_cannot_be_read_leaves_only_its_count_off(self):
        real_read_text = Path.read_text

        def read_text(path, *args, **kwargs):
            if path.suffix == ".mlir" and path.name.startswith("rows8192"):
                raise OSError("unreadable")
            return real_read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", read_text):
            report, _ = self.derive()
        self.assertEqual(report["table"], f"compiler={_tag()};4096:row")
        self.assertIn("unreadable", report["rows"]["8192"]["reason"])
        calls = {m["module"]: m["custom_calls"] for m in report["modules"]}
        self.assertEqual(calls["stage0/rows8192-x.mlir"], [])

    def test_a_stream_argument_in_a_non_default_layout_is_off(self):
        layouts = [[]] * 138 + [[0, 1], []]
        report, _ = self.derive(
            lambda stage, rows: {"argument_layouts": layouts} if rows == 8192 else {}
        )
        self.assertIsNone(report["rows"]["8192"]["order"])
        self.assertIn("stream argument 138", report["rows"]["8192"]["reason"])
        self.assertEqual(report["table"], f"compiler={_tag()};4096:row")


class TestPartitionBlockers(unittest.TestCase):
    def test_replicated_shardings_are_no_blockers(self):
        self.assertEqual(derive.partition_blockers(PLAIN_PARTITION_BODY), ())
        # A kernel named after a collective is not one.
        self.assertEqual(
            derive.partition_blockers("stablehlo.custom_call @all_gather_kernel(%a)"),
            (),
        )

    @parameterized.expand(
        [
            ("split_sharding", SHARDED_BODY, "sharding {devices=[2,1]0,1}"),
            # One-device placement: SPMD may broadcast it across partitions.
            ("maximal", MAXIMAL_BODY, "sharding {maximal device=0}"),
            (
                "sdy_maximal",
                "%0 = stablehlo.add %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh_0, []>]>}",
                "Shardy sdy.sharding",
            ),
            (
                "sdy_split",
                '%0 = stablehlo.add %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}',
                "Shardy sdy.sharding",
            ),
            # Even a replicated Shardy sharding: the reader does not tell.
            (
                "sdy_replicated",
                "%2 = stablehlo.add %0, %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}",
                "Shardy sdy.sharding",
            ),
            # A maximal mesh by its device ids, named at module level ...
            (
                "sdy_mesh_symbol_device_ids",
                "sdy.mesh @mesh_0 = <[], device_ids=[0]>\n"
                "%0 = stablehlo.add %a, %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh_0, []>]>}",
                "a mesh with device_ids",
            ),
            # ... or inline.
            (
                "sdy_inline_device_ids",
                "%0 = stablehlo.add %a, %a {sdy.sharding = #sdy.sharding_per_value<[<mesh<[], device_ids=[0]>, []>]>}",
                "a mesh with device_ids",
            ),
            (
                "sdy_sharding_constraint",
                "%1 = sdy.sharding_constraint %0 <@mesh, [{}]> : tensor<8xf32>",
                "Shardy sdy.sharding_constraint",
            ),
            (
                "sdy_reshard",
                "%1 = sdy.reshard %0 <@mesh, [{}]> : tensor<8xf32>",
                "Shardy sdy.reshard",
            ),
            (
                "sdy_manual_computation",
                "%1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{}]>]",
                "Shardy sdy.manual_computation",
            ),
            (
                "sdy_all_gather",
                "%1 = sdy.all_gather [{}] %0 out_sharding=<@mesh, [{}]>",
                "Shardy sdy.all_gather",
            ),
            (
                "stablehlo_partition_id",
                "%0 = stablehlo.partition_id : tensor<ui32>",
                "per-partition value partition_id",
            ),
            (
                "stablehlo_replica_id",
                '%0 = "stablehlo.replica_id"() : () -> tensor<ui32>',
                "per-partition value replica_id",
            ),
            (
                "hlo_partition_id",
                "  %pid = u32[] partition-id()",
                "per-partition value partition-id",
            ),
            (
                "stablehlo_all_gather",
                '%0 = "stablehlo.all_gather"(%a)',
                "collective all_gather",
            ),
            (
                "hlo_all_reduce_start",
                "  %ars = f32[8] all-reduce-start(f32[8] %a), to_apply=%sum",
                "collective all-reduce",
            ),
            (
                "hlo_collective_permute_done",
                "  %cpd = f32[8] collective-permute-done(f32[8] %cps)",
                "collective collective-permute",
            ),
        ]
    )
    def test_splitting_shardings_and_collectives_are_blockers(self, _, text, words):
        blockers = derive.partition_blockers(text)
        self.assertTrue(any(words in blocker for blocker in blockers), blockers)


class TestServingInterface(unittest.TestCase):
    TEXT = (
        "module @m {\n  func.func @main(%arg0: tensor<8x128xf32>, "
        "%arg1: tensor<64x128xi8> {jax.buffer_donor = true}, "
        "%arg2: tensor<64x128xi8>, %arg3: tensor<128xf32>) -> "
        "(tensor<8x128xf32>) {\n"
    )

    def test_donation_and_layouts_reach_the_module_arguments(self):
        text = derive.apply_serving_interface(
            self.TEXT,
            argument_layouts=[[0, 1], [], [1, 0], [0]],
            donated_inputs=[1, 2],
        )
        self.assertIn('%arg0: tensor<8x128xf32> {mhlo.layout_mode = "{0,1}"}', text)
        # Already donated; [] is the client's default layout.
        self.assertIn(
            '%arg1: tensor<64x128xi8> {jax.buffer_donor = true, mhlo.layout_mode = "default"},',
            text,
        )
        # An explicit row-major layout is a constraint too.
        self.assertIn(
            '%arg2: tensor<64x128xi8> {jax.buffer_donor = true, mhlo.layout_mode = "{1,0}"}',
            text,
        )
        self.assertIn('%arg3: tensor<128xf32> {mhlo.layout_mode = "{0}"})', text)

    def test_a_compiled_parameter_without_serving_layout_is_an_error(self):
        hlo = HLO_4096.replace(
            "  %Arg_139.1",
            "  %Arg_7.1 = bf16[64,128]{1,0:T(8,128)} parameter(7)\n  %Arg_139.1",
        )
        module = derive.parse_module(hlo)
        layouts = [[]] * 7 + [[0, 1]]
        self.assertIn("parameter(7)", derive._replay_error(module, layouts))
        self.assertIsNone(derive._replay_error(module, layouts[:7] + [[1, 0]]))
        # An explicit row-major layout is checked as well.
        column = hlo.replace("bf16[64,128]{1,0:T(8,128)}", "bf16[64,128]{0,1:T(8,128)}")
        self.assertIn(
            "parameter(7)",
            derive._replay_error(derive.parse_module(column), layouts[:7] + [[1, 0]]),
        )

    def test_torch_tpu_compile_options_reach_the_compile(self):
        seen = []

        class Lowered:
            def compile(self, compiler_options=None):
                seen.append(compiler_options)
                return SimpleNamespace(as_text=lambda: "HloModule m")

        self.assertEqual(derive.compile_lowered(Lowered()), "HloModule m")
        # As torch_tpu's default compile mode sets them.
        self.assertEqual(
            seen.pop(),
            {
                "xla_allow_excess_precision": False,
                "xla_tpu_vmem_scavenging_mode": "SAFE_IFF_KERNEL_REQUIRED",
            },
        )
        # An option JAX cannot carry is never passed.
        options = {**derive.SERVING_COMPILER_OPTIONS, "xla_optimization_level": "O1"}
        derive.compile_lowered(Lowered(), options)
        self.assertNotIn("xla_optimization_level", seen.pop())

    def test_xla_flags_decide_excess_precision_when_they_name_it(self):
        default = derive.serving_compiler_options("")
        self.assertIs(default.replayed["xla_allow_excess_precision"], False)
        named = derive.serving_compiler_options("--xla_allow_excess_precision=true")
        self.assertNotIn("xla_allow_excess_precision", named.replayed)
        self.assertEqual(named.set_by_xla_flags, ["xla_allow_excess_precision"])


class TestModuleImport(unittest.TestCase):
    def test_only_empty_result_tilings_are_stripped(self):
        text = (
            '%0 = stablehlo.custom_call @tpu_custom_call(%a) {backend_config = "x", '
            'result_tilings = [[]], xla_shape = "f32[8]"}\n'
            '%1 = stablehlo.custom_call @tpu_custom_call(%b) {backend_config = "y", '
            'result_tilings = [[], []], xla_shape = "(f32[8], f32[8])"}\n'
        )
        self.assertEqual(
            derive.strip_empty_result_tilings(text),
            text.replace(", result_tilings = [[]]", "").replace(
                ", result_tilings = [[], []]", ""
            ),
        )
        with self.assertRaisesRegex(ValueError, "non-empty result_tilings"):
            derive.strip_empty_result_tilings(
                text.replace("[[], []]", "[[8, 128], []]")
            )

    def test_main_signature_lists_argument_and_result_types(self):
        text = (
            "module @m {\n  func.func @main(%arg0: tensor<8192xbf16>, "
            "%arg1: tensor<256x4096x8192xf4E2M1FN> {tf.aliasing_output = 1 : i32}, "
            "%arg2: tensor<i64>) -> (tensor<8192x8192xf32>, tensor<5185x512xi8>) {\n"
        )
        self.assertEqual(
            derive.main_signature(text),
            (
                [((8192,), "bf16"), ((256, 4096, 8192), "f4E2M1FN"), ((), "i64")],
                [((8192, 8192), "f32"), ((5185, 512), "i8")],
            ),
        )


if __name__ == "__main__":
    unittest.main()
