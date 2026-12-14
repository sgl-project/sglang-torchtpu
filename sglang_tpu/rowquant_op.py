# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_ROWQUANT_PALLAS: fp8_linear's per-row activation quant of
extend-sized inputs (at least SGLANG_TPU_DSV41_ROWQUANT_PALLAS_MIN_ROWS rows) as
one Pallas pass (kernels/rowquant_fp8.py) instead of XLA's amax + convert passes.
Same bits. The default MIN_ROWS (4096) keeps it to 4096-row extends; at smaller
row counts XLA's two passes are faster.
"""

# PEP 563 must stay off: cpu_export_jax_op needs real jax.Array annotations.

import logging
from functools import cache
from threading import Lock

import jax
import torch

logger = logging.getLogger(__name__)
_op = None
_lock = Lock()


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS.get())


def applies(x: torch.Tensor, target_dtype: torch.dtype) -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    # The direct tracer only: under Dynamo the lazy registration (a lock) and the
    # engagement log would break fullgraph capture, so Dynamo keeps the torch ops.
    if (
        not enabled()
        or torch.compiler.is_dynamo_compiling()
        or x.ndim != 2
        or x.device.type != "tpu"
    ):
        return False
    from sglang_tpu.kernels.rowquant_fp8 import row_tile

    rows, width = x.shape
    return (
        rows >= int(tpu_envs.SGLANG_TPU_DSV41_ROWQUANT_PALLAS_MIN_ROWS.get())
        and x.dtype == torch.bfloat16
        and target_dtype == torch.float8_e4m3fn
        and bool(row_tile(rows, width))
    )


def _quant(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    from sglang_tpu.kernels.rowquant_fp8 import quantize_linear

    return quantize_linear(x)


def _get_op():
    global _op
    if _op is None:
        with _lock:
            if _op is None:
                from sglang_tpu.pallas_jax_op import cpu_export_jax_op

                op = cpu_export_jax_op("sglang_tpu_pallas::dsv41_rowquant_fp8", _quant)

                @op.register_fake
                def _(x):
                    return (
                        x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
                        x.new_empty((x.shape[0], 1), dtype=torch.float32),
                    )

                _op = op
    return _op


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _log(int(x.shape[0]), int(x.shape[1]))
    return _get_op()(x.contiguous())


@cache
def _log(rows: int, width: int) -> None:
    logger.info("[dsv41] site=rowquant_pallas rows=%d width=%d used=True", rows, width)
