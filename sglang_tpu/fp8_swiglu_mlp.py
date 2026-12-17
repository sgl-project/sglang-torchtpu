# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/quantized_matmul/shared_expert.py, with
# xla_quantized_matmul from util.py and SHARED_EXPERT_TUNING from
# tuned_block_sizes.py in the same directory.
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-channel FP8 SwiGLU MLP (gate/up, clamped SiLU-and-mul, down) as one kernel.

Computes what the XLA path computes op for op: ``xla_quantized_matmul`` for
both projections (full-row FP32 activation quantization, f32 accumulation,
row scale then column scale, bf16 output) and ``SiluAndMulWithClamp`` as torch
lowers it (bf16 clamps, f32 ``1 / (1 + exp(-x))`` rounded to bf16, bf16
products). Both weights stream through VMEM in column windows; the
intermediate never leaves VMEM.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.pallas_export import get_tpu_generation

_FP8_MAX = 448.0

# (tpu_version, tokens, hidden, intermediate) -> (gate/up window, down window,
# stream depth, DMAs per window, quant rows, vmem bytes). From vLLM-TorchTPU's
# kernels/quantized_matmul/tuned_block_sizes.py; every other shape runs the
# unfused ops.
SHARED_EXPERT_TUNING = {
    (7, 288, 5120, 2304): (256, 1024, 3, 2, 32, 56 * 1024**2),
}


def _get_max_min(target_dtype):
    if jnp.issubdtype(target_dtype, jnp.floating):
        return jnp.finfo(target_dtype).max.astype(jnp.float32), jnp.finfo(
            target_dtype
        ).min.astype(jnp.float32)
    else:
        return jnp.iinfo(target_dtype).max, jnp.iinfo(target_dtype).min


def _quantize_block(data, axis, target_dtype, scale_floor=None, abs_max=None):
    """Calculates scale and quantizes a block of data. With `scale_floor` the
    scale is max(amax / dtype_max, scale_floor), the serving dense FP8 linear's
    per-row activation scale (fp8_linear._quantize_activation_per_row).
    `abs_max`: max(|data|) along `axis` (keepdims), if the caller has it."""
    if abs_max is None:
        # The one reduction a caller holding these same row maxima skips.
        abs_max = jnp.max(jnp.abs(data), axis=axis, keepdims=True)

    dtype_max, dtype_min = _get_max_min(target_dtype)
    scale = abs_max / dtype_max
    if scale_floor is None:
        scale = jnp.where(scale == 0, 1.0, scale)
    else:
        scale = jnp.maximum(scale, jnp.float32(scale_floor))

    if jnp.issubdtype(target_dtype, jnp.floating):
        data_q = (data / scale).clip(dtype_min, dtype_max).astype(target_dtype)
    else:
        data_q = jnp.round(data / scale).astype(target_dtype)
    return data_q, scale


def xla_quantized_matmul(
    x: jax.Array, w_q: jax.Array, w_scale: jax.Array, scale_floor=None, x_absmax=None
):
    """The unfused reference: full-row activation quantization to w_q's dtype,
    an (m, k) @ (k, n) contraction, then the row and column scales.

    vLLM-TorchTPU's kernels/quantized_matmul/util.xla_quantized_matmul with
    quantize_activation=True, the only form this module uses.
    """
    acc_dtype = jnp.float32
    if jnp.issubdtype(w_q.dtype, jnp.integer):
        acc_dtype = jnp.int32
    x_q, x_scale = _quantize_block(
        x, axis=-1, target_dtype=w_q.dtype, scale_floor=scale_floor, abs_max=x_absmax
    )
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=acc_dtype,
    ).astype(jnp.float32)
    out *= x_scale.astype(jnp.float32)
    out *= jnp.expand_dims(w_scale, 0)
    return out.astype(x.dtype)


def is_supported(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
) -> bool:
    """Whether concrete lowering inputs match a measured specialization."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    t, k = x.shape
    inter = w2.shape[0]
    return (
        w13.shape == (k, 2 * inter)
        and w2.shape[1] == k
        and s13.shape == (2 * inter,)
        and s2.shape == (k,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == jnp.float8_e4m3fn
        and w2.dtype == jnp.float8_e4m3fn
        and s13.dtype == jnp.float32
        and s2.dtype == jnp.float32
        and (get_tpu_generation(), t, k, inter) in SHARED_EXPERT_TUNING
    )


def _row_scale(maximum, scale_floor=None):
    if scale_floor is not None:
        # The serving dense FP8 linear's scale: amax / 448, floored.
        return jnp.maximum(maximum / jnp.float32(_FP8_MAX), jnp.float32(scale_floor))
    s = maximum * jnp.float32(1.0 / _FP8_MAX)
    return jnp.where(s == 0, 1.0, s)


def _quantize_rows(x, q, scale, *, rows, scale_floor=None):
    def block(start, size):
        a = x[pl.ds(start, size), :].astype(jnp.float32)
        s = _row_scale(jnp.max(jnp.abs(a), axis=1, keepdims=True), scale_floor)
        q[pl.ds(start, size), :] = jnp.clip(a / s, -_FP8_MAX, _FP8_MAX).astype(q.dtype)
        scale[pl.ds(start, size), :] = s

    @pl.loop(0, x.shape[0] // rows, unroll=False)
    def body(i):
        block(i * rows, rows)

    if x.shape[0] % rows:
        block(x.shape[0] // rows * rows, x.shape[0] % rows)


def silu_and_mul_with_clamp(gate, up, limit):
    """vLLM's SiluAndMulWithClamp (alpha 1, beta 0) in torch's lowered op order."""
    gate = jnp.minimum(gate, jnp.asarray(limit, gate.dtype))
    up = jnp.clip(up, jnp.asarray(-limit, up.dtype), jnp.asarray(limit, up.dtype))
    sig = 1.0 / (jnp.exp(-gate.astype(jnp.float32)) + 1.0)
    return (gate * sig.astype(gate.dtype)) * up


def _kernel(
    x,
    w13,
    s13,
    w2,
    s2,
    out,
    xb,
    q,
    xs,
    h,
    hmax,
    hq,
    hs,
    gb,
    ub,
    s13b,
    w2b,
    s2b,
    ob,
    zb,
    zd,
    xsem,
    ssem,
    gsem,
    usem,
    w2sem,
    osem,
    *,
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
    scale_floor=None,
):
    inter = w2.shape[0]
    n_up = inter // width
    n_down = w2.shape[1] // down_width
    n_stream = n_up + n_down

    # One weight stream, gate/up windows then down windows, `depth` deep; each
    # window moves as `split` row-chunk DMAs so more descriptors are in flight.
    def chunks(src, dst, sem):
        rows = src.shape[0] // split
        return tuple(
            pltpu.make_async_copy(
                src.at[pl.ds(c * rows, rows)], dst.at[pl.ds(c * rows, rows)], sem
            )
            for c in range(split)
        )

    def stream(i):
        if i < n_up:
            slot = i % depth
            return chunks(
                w13.at[:, pl.ds(i * width, width)], gb.at[slot], gsem.at[slot]
            ) + chunks(
                w13.at[:, pl.ds(inter + i * width, width)], ub.at[slot], usem.at[slot]
            )
        j = i - n_up
        slot = j % depth
        return chunks(
            w2.at[:, pl.ds(j * down_width, down_width)], w2b.at[slot], w2sem.at[slot]
        )

    def start(i):
        if i < n_stream:
            for c in stream(i):
                c.start()

    def wait(i):
        for c in stream(i):
            c.wait()

    def output(j):
        return pltpu.make_async_copy(
            ob.at[j % 2], out.at[:, pl.ds(j * down_width, down_width)], osem.at[j % 2]
        )

    scales = (
        pltpu.make_async_copy(s13, s13b, ssem.at[0]),
        pltpu.make_async_copy(s2, s2b, ssem.at[1]),
    )
    with jax.named_scope("se_input_issue"):
        pltpu.make_async_copy(x, xb, xsem).start()
        for i in range(depth):
            start(i)
        for c in scales:
            c.start()
    with jax.named_scope("se_input_wait"):
        pltpu.make_async_copy(x, xb, xsem).wait()
    with jax.named_scope("se_quant_x"):
        _quantize_rows(xb, q, xs, rows=quant_rows, scale_floor=scale_floor)
    for c in scales:
        c.wait()

    def dot(a, b):
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    # Software-pipelined: window i + 1's matmuls are issued before window i's
    # epilogue, in one basic block, so the scheduler overlaps MXU and VPU work.
    # The raw f32 products park in VMEM between the two (exact).
    def gate_up_dots(i):
        wait(i)
        zb[i % 2, 0] = dot(q[...], gb[i % depth])
        zb[i % 2, 1] = dot(q[...], ub[i % depth])
        start(i + depth)

    def gate_up_epilogue(i):
        zs = [
            ((zb[i % 2, c] * xs[...]) * s13b[pl.ds(col, width)][None, :]).astype(
                x.dtype
            )
            for c, col in enumerate((i * width, inter + i * width))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[:, pl.ds(i * width, width)] = a
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        hmax[...] = m if i == 0 else jnp.maximum(hmax[...], m)

    def down_dot(j):
        wait(n_up + j)
        zd[j % 2] = dot(hq[...], w2b[j % depth])
        start(n_up + j + depth)

    def down_epilogue(j):
        if j >= 2:
            output(j - 2).wait()
        z = (zd[j % 2] * hs[...]) * s2b[pl.ds(j * down_width, down_width)][None, :]
        ob[j % 2] = z.astype(out.dtype)
        output(j).start()

    with jax.named_scope("se_gate_up"):
        gate_up_dots(0)
        for i in range(n_up):
            if i + 1 < n_up:
                gate_up_dots(i + 1)
            gate_up_epilogue(i)

    with jax.named_scope("se_quant_h"):
        s = _row_scale(hmax[...], scale_floor)
        hs[...] = s
        hq[...] = jnp.clip(h[...].astype(jnp.float32) / s, -_FP8_MAX, _FP8_MAX).astype(
            hq.dtype
        )

    with jax.named_scope("se_down"):
        down_dot(0)
        for j in range(n_down):
            if j + 1 < n_down:
                down_dot(j + 1)
            down_epilogue(j)

    with jax.named_scope("se_drain"):
        for j in range(max(n_down - 2, 0), n_down):
            output(j).wait()


def fused_shared_expert(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    tuning: tuple[int, int, int, int, int, int] | None = None,
    scale_floor: float | None = None,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))`` for per-channel FP8 weights.

    `scale_floor` (default None: today's program) switches both activation
    quantizations to the serving dense FP8 linear's scale,
    max(amax / 448, scale_floor).

    `w13` is the merged gate/up weight `[k, 2 * inter]` (gate columns first),
    `w2` the down weight `[inter, k]`, both (k, n) with per-output-channel f32
    scales. `tuning` = (width, down_width, depth, split, quant_rows,
    vmem_bytes) overrides the table (for measurement only).
    """
    if not is_supported(x, w13, s13, w2, s2):
        raise ValueError("Fused shared expert requires qualified v7 decode inputs")
    t, k = x.shape
    inter = w2.shape[0]
    if tuning is None:
        tuning = SHARED_EXPERT_TUNING[(get_tpu_generation(), t, k, inter)]
    width, down_width, depth, split, quant_rows, vmem_budget = tuning
    if inter % width or k % down_width or inter % split or k % split:
        raise ValueError(f"{tuning=} does not tile {inter=} / {k=}")
    # The activations are read with one DMA into VMEM, which works from
    # either memory, so they are taken wherever XLA left them: forcing them
    # to HBM cost a 2.9 MB copy before every call at DP16 C768 (~2.1 us).
    w13, s13, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w13, s13, w2, s2)
    )
    return pl.pallas_call(
        functools.partial(
            _kernel,
            width=width,
            down_width=down_width,
            depth=depth,
            split=split,
            quant_rows=quant_rows,
            limit=limit,
            **({} if scale_floor is None else {"scale_floor": scale_floor}),
        ),
        out_shape=jax.ShapeDtypeStruct((t, k), x.dtype),
        in_specs=(pl.BlockSpec(memory_space=pl.ANY),)
        + (pl.BlockSpec(memory_space=pltpu.HBM),) * 4,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((t, k), x.dtype),  # xb
            pltpu.VMEM((t, k), w13.dtype),  # q
            pltpu.VMEM((t, 1), jnp.float32),  # xs
            pltpu.VMEM((t, inter), x.dtype),  # h
            pltpu.VMEM((t, 1), jnp.float32),  # hmax
            pltpu.VMEM((t, inter), w2.dtype),  # hq
            pltpu.VMEM((t, 1), jnp.float32),  # hs
            pltpu.VMEM((depth, k, width), w13.dtype),  # gb
            pltpu.VMEM((depth, k, width), w13.dtype),  # ub
            pltpu.VMEM((2 * inter,), jnp.float32),  # s13b
            pltpu.VMEM((depth, inter, down_width), w2.dtype),  # w2b
            pltpu.VMEM((k,), jnp.float32),  # s2b
            pltpu.VMEM((2, t, down_width), x.dtype),  # ob
            pltpu.VMEM((2, 2, t, width), jnp.float32),  # zb
            pltpu.VMEM((2, t, down_width), jnp.float32),  # zd
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_budget),
        # Without a cost the scheduler treats the call as free and placed it
        # after the routed expert kernel (DP16 C768, ledger ag5xm86g-53),
        # where nothing overlaps it, instead of under the SparseCore pre-push
        # the XLA gate/up matmul it replaces used to cover.
        cost_estimate=pl.CostEstimate(
            flops=2 * t * (k * 2 * inter + inter * k),
            transcendentals=t * inter,
            bytes_accessed=(
                w13.size * w13.dtype.itemsize
                + w2.size * w2.dtype.itemsize
                + 2 * t * k * x.dtype.itemsize
                + 4 * (s13.size + s2.size)
            ),
        ),
        name="fused_shared_expert_fp8" + ("" if scale_floor is None else "_sf"),
    )(x, w13, s13, w2, s2)


def fp8_swiglu_mlp(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    scale_floor: float | None = None,
    x_absmax: jax.Array | None = None,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))``; one kernel when qualified.
    `scale_floor`: see fused_shared_expert. `x_absmax`: see fp8_swiglu_gate_up;
    only the unfused form reads it (the one kernel reduces its own rows).

    The token count is concrete only during JAX lowering, so the shape
    dispatch lives here; other shapes run the same ops unfused.
    """
    if is_supported(x, w13, s13, w2, s2):
        return fused_shared_expert(
            x, w13, s13, w2, s2, limit=limit, scale_floor=scale_floor
        )
    return fp8_swiglu_down(
        fp8_swiglu_gate_up(
            x, w13, s13, limit=limit, scale_floor=scale_floor, x_absmax=x_absmax
        ),
        w2,
        s2,
        scale_floor=scale_floor,
    )


def fp8_swiglu_gate_up(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    *,
    limit: float,
    scale_floor: float | None = None,
    x_absmax: jax.Array | None = None,
) -> jax.Array:
    """The first half of fp8_swiglu_mlp's unfused form: the activated
    gate_up projection, for callers that run work between the halves.

    `x_absmax`: ``jnp.max(jnp.abs(x), axis=-1, keepdims=True)`` in x's dtype,
    when the caller already reduced it. The x quant then skips that reduction
    and keeps its own scale math, so the output is bitwise the same."""
    if x_absmax is not None and (
        x_absmax.shape != x.shape[:-1] + (1,) or x_absmax.dtype != x.dtype
    ):
        raise ValueError(
            f"x_absmax must be {jnp.dtype(x.dtype).name}{x.shape[:-1] + (1,)}; "
            f"got {jnp.dtype(x_absmax.dtype).name}{tuple(x_absmax.shape)}"
        )
    gate, up = jnp.split(
        xla_quantized_matmul(x, w13, s13, scale_floor=scale_floor, x_absmax=x_absmax),
        2,
        axis=-1,
    )
    return silu_and_mul_with_clamp(gate, up, limit)


def fp8_swiglu_down(
    h: jax.Array, w2: jax.Array, s2: jax.Array, *, scale_floor: float | None = None
) -> jax.Array:
    """The second half of fp8_swiglu_mlp's unfused form."""
    return xla_quantized_matmul(h, w2, s2, scale_floor=scale_floor)


def _bf16_round(x):
    """x rounded to BF16 values, as f32 (lax.reduce_precision, which XLA keeps
    where excess precision lets it drop a BF16 convert)."""
    return jax.lax.reduce_precision(
        x.astype(jnp.float32), exponent_bits=8, mantissa_bits=7
    )


def silu_and_mul_with_clamp_torch_tpu(gate, up, limit):
    """The TP-sharded shared MLP's activation on TPU (deepseek_v2.DeepseekV2MLP):
    BF16 gate and up clamped in BF16, torch_tpu's SiLU of the gate (computed in
    f32 as gate / (1 + exp(-gate)), the result rounded to BF16), times the BF16
    up in BF16. (silu_and_mul_with_clamp above rounds after the sigmoid instead.)
    Every BF16 rounding is explicit; returns BF16."""
    gate = jnp.minimum(_bf16_round(gate), jnp.float32(limit))
    up = jnp.clip(_bf16_round(up), jnp.float32(-limit), jnp.float32(limit))
    silu = _bf16_round(gate / (1.0 + jnp.exp(-gate)))
    return _bf16_round(silu * up).astype(jnp.bfloat16)


def fp8_swiglu_mlp_k_shards(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    scale_floor: float | None = None,
    x_absmax: jax.Array | None = None,
) -> jax.Array:
    """The shared expert as the default TP-sharded layer computes it, on
    replicated rows. The gate_up half is column parallel under TP, so its per-row
    activation and per-output-channel weight scales are the replicated ones; its
    activation is the TPU module's (silu_and_mul_with_clamp_torch_tpu). w2 [I, H]
    fp8 holds tp = s2.shape[0] K shards of I / tp rows, each quantized with its
    own per-output-channel scale s2[r] [H]. Each shard's activation is quantized
    per row on its own, its BF16 partial is formed as fp8_swiglu_down's, and the
    partials are summed in f32 in shard order and cast to BF16. Each BF16
    rounding of the default path (the gate_up output, the activation, each shard
    partial, the sum) is explicit (_bf16_round)."""
    if x_absmax is not None and (
        x_absmax.shape != x.shape[:-1] + (1,) or x_absmax.dtype != x.dtype
    ):
        raise ValueError(
            f"x_absmax must be {jnp.dtype(x.dtype).name}{x.shape[:-1] + (1,)}; "
            f"got {jnp.dtype(x_absmax.dtype).name}{tuple(x_absmax.shape)}"
        )
    gate_up = _bf16_round(
        xla_quantized_matmul(x, w13, s13, scale_floor=scale_floor, x_absmax=x_absmax)
    )
    gate, up = jnp.split(gate_up, 2, axis=-1)
    h = silu_and_mul_with_clamp_torch_tpu(gate, up, limit)
    tp = s2.shape[0]
    shard = w2.shape[0] // tp
    total = None
    for r in range(tp):
        part = _bf16_round(
            xla_quantized_matmul(
                h[:, r * shard : (r + 1) * shard],
                w2[r * shard : (r + 1) * shard],
                s2[r],
                scale_floor=scale_floor,
            )
        )
        total = part if total is None else total + part
    return _bf16_round(total).astype(h.dtype)
