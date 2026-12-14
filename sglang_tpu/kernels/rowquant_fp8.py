# SPDX-License-Identifier: Apache-2.0
"""One-pass per-row FP8 activation quantization for extend-sized inputs
(SGLANG_TPU_DSV41_ROWQUANT_PALLAS).

XLA runs fp8_linear._quantize_activation_per_row as two passes over the bf16
activation (an amax reduction, then the divide-and-convert); at T4096 extend
sizes each pass streams the whole input. This kernel reads each row tile once and
writes the FP8 rows and their scales in the reference op order:

    scale = max(amax(|x|).f32 * f32(1/448), 1e-12);  q = (x.f32 / scale).fp8

torch_tpu lowers the scale's division by the Python constant 448 as a multiply by
the f32 reciprocal 0.00223214296 (served HLO, fp8_linear.py:250 -> div/div =
multiply), and the quotient as a true divide; this kernel does the same, so the
outputs are the same bits (checked on TPU7x at K 5120 / 1280).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8_MAX = 448.0
_INV_FP8_MAX = 1.0 / FP8_MAX  # rounded to f32 where used, as torch_tpu's constant
ROW_TILES = (512, 256, 128)


def _kernel(x_ref, q_ref, s_ref):
    x = x_ref[...]
    amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
    scale = jnp.maximum(amax * jnp.float32(_INV_FP8_MAX), jnp.float32(1e-12))
    q_ref[...] = (x.astype(jnp.float32) / scale).astype(q_ref.dtype)
    s_ref[...] = scale


# VMEM: besides the double-buffered bf16 input / fp8 output / f32 scale windows, the
# kernel body holds f32 temporaries of the whole tile (x.f32 and the quotient), so the
# tile is bounded by its element count, not only by the DMA windows. 512 x 5120
# compiles and runs inside the 32 MiB limit on TPU7x; 256 x 15360 does not
# (CompileTimeScopedVmemOom).
_VMEM_LIMIT = 32 * 2**20
_MAX_TILE_ELEMENTS = 512 * 5120


def row_tile(rows: int, width: int) -> int:
    """The largest supported row tile dividing ``rows`` within the tile element
    budget, or 0 (the caller keeps its XLA quant)."""
    if rows <= 0 or width <= 0 or width % 128:
        return 0
    return next(
        (tm for tm in ROW_TILES if rows % tm == 0 and tm * width <= _MAX_TILE_ELEMENTS),
        0,
    )


def quantize_linear(x):
    """x bf16 [T, K] -> (fp8 [T, K], f32 [T, 1])."""
    rows, width = x.shape
    tm = row_tile(rows, width)
    if not tm or x.dtype != jnp.bfloat16:
        raise ValueError(f"rowquant: unsupported input {x.dtype}{list(x.shape)}")
    q, s = pl.pallas_call(
        _kernel,
        grid=(rows // tm,),
        in_specs=[pl.BlockSpec((tm, width), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((tm, width), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, width), jnp.float8_e4m3fn),
            # [T, 1] like the stock quant's scale: a lane-padded [T, 128] output kept
            # live until each GEMM's rescale grows a large-T program's HLO temp.
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=_VMEM_LIMIT
        ),
        name=f"rowquant_fp8_linear_k{width}",
    )(x)
    return q, s
