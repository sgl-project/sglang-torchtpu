"""Weight-only fp8 LM head for TPU.

An e4m3 copy of the vocab-parallel head with one scale per vocab row, stored in contiguous
3D tile-major layout ``[Vp // _TN, H, _TN]`` and streamed by a Pallas kernel: bf16 activations,
f32 accumulation, f32 logits. Installed as ``lm_head.quant_method``, so the logits processor
and the DFLASH candidate projection both use it; the bf16 weight stays for other readers.
"""

import threading
from typing import Optional

import torch
import torch.nn.functional as F

# vocab columns per streamed tile: [hidden, 1024] fp8 is 4 MiB at hidden 4096 (matching the
# original 4 MiB tile budget at hidden 8192) and stored contiguously as [Vp // _TN, H, _TN]
# so every grid step issues a single contiguous 4 MiB HBM burst instead of strided 2D strips.
_TN = 1024
# Decode-sized calls only: the kernel holds all rows of x in VMEM. 192 covers every MTP
# verify bucket up to bs=48 at nextn=3 (rows = bs * 4): at hidden 4096 that is 1.5 MiB of x,
# 8 MiB of double-buffered weight tiles and 1.5 MiB of double-buffered f32 output tiles.
_MAX_ROWS = 192
# vocab rows quantized per step at load, bounding the f32 temporary
_QUANT_ROWS = 4096
_OP = None
_OP_LOCK = threading.Lock()


def _build_op():
    """Register the Pallas op; jax and torch_tpu load here, so importing this module stays cheap."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def logits_kernel(x_ref, w_ref, s_ref, o_ref):
        o_ref[...] = (
            jnp.dot(x_ref[...], w_ref[0], preferred_element_type=jnp.float32)
            * s_ref[0]
        )

    def fp8_head_jax(x: jax.Array, w8k: jax.Array, scale: jax.Array) -> jax.Array:
        """``x [M, H]``, ``w8k [Vp // _TN, H, _TN]`` fp8, ``scale [Vp // _TN, 1, _TN]`` f32 -> f32 ``[M, Vp]``."""
        m, h = x.shape
        num_tiles = w8k.shape[0]
        vp = num_tiles * _TN
        return pl.pallas_call(
            logits_kernel,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((m, h), lambda j: (0, 0)),
                pl.BlockSpec((1, h, _TN), lambda j: (j, 0, 0)),
                pl.BlockSpec((1, 1, _TN), lambda j: (j, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m, _TN), lambda j: (0, j)),
            out_shape=jax.ShapeDtypeStruct((m, vp), jnp.float32),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=(20 if m > 128 else 16) * 2**20,
                disable_bounds_checks=True,
            ),
        )(x.astype(jnp.bfloat16), w8k, scale)

    op = torch.tpu.pallas.jax_op("sglang_tpu_pallas::fp8_lm_head", fp8_head_jax)

    def _fake(x: torch.Tensor, w8k: torch.Tensor, scale: torch.Tensor):
        del scale
        return torch.empty(
            x.shape[0],
            w8k.shape[0] * w8k.shape[2],
            dtype=torch.float32,
            device=x.device,
        )

    op.register_fake(_fake)
    return op


def _get_op():
    global _OP
    with _OP_LOCK:
        if _OP is None:
            _OP = _build_op()
    return _OP


def _quantize_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[V, H]`` -> fp8 contiguous 3D ``[Vp // _TN, H, _TN]`` and f32 ``[Vp // _TN, 1, _TN]``; padded columns have scale 0.

    Re-homed through the host: on torch_tpu 0.2, device-built tensors (views, clones, or
    concatenations) bound into a compiled graph are re-materialized by an eager
    ``execute_as_strided`` program every step.
    """
    v, h = weight.shape
    vp = -(-v // _TN) * _TN
    num_tiles = vp // _TN
    wk = weight.detach().t().contiguous().clone()  # [H, V] bf16
    cols, scales = [], []
    for v0 in range(0, v, _QUANT_ROWS):
        w = wk[:, v0 : v0 + _QUANT_ROWS].float()
        s = (w.abs().amax(dim=0) / 448.0).clamp_min(1e-12)
        cols.append((w / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
        scales.append(s)
    if vp > v:
        cols.append(
            torch.zeros(h, vp - v, dtype=torch.float8_e4m3fn, device=weight.device)
        )
        scales.append(torch.zeros(vp - v, dtype=torch.float32, device=weight.device))
    w8k = (
        torch.cat(cols, dim=1)
        .cpu()
        .contiguous()
        .view(torch.uint8)
        .reshape(h, num_tiles, _TN)
        .permute(1, 0, 2)
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(weight.device)
    )
    scale = (
        torch.cat(scales, dim=0)
        .cpu()
        .reshape(num_tiles, 1, _TN)
        .contiguous()
        .to(weight.device)
    )
    return w8k, scale


class TpuFp8LmHeadMethod:
    """``lm_head.quant_method``: fp8 e4m3 weights with per-row scales, f32 logits."""

    def __init__(self, layer: torch.nn.Module) -> None:
        self.vocab_rows = int(layer.weight.shape[0])
        w8k, scale = _quantize_rows(layer.weight)
        # Buffers on the layer so --tpu-compile-tracer direct lifts them as graph inputs.
        layer.register_buffer("fp8_w8k", w8k, persistent=False)
        layer.register_buffer("fp8_scale", scale, persistent=False)
        self._op = _get_op()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        del layer

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] == 0 or x2.shape[0] > _MAX_ROWS:
            return F.linear(x.to(layer.weight.dtype), layer.weight, bias)
        logits = self._op(x2, layer.fp8_w8k, layer.fp8_scale)[:, : self.vocab_rows]
        if bias is not None:
            logits = logits + bias
        return logits.reshape(*x.shape[:-1], self.vocab_rows)
