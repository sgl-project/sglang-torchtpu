# SPDX-License-Identifier: Apache-2.0
"""TPU ModelOpt MIXED_PRECISION quantization config."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod
from sglang.srt.layers.quantization.modelopt_quant import (
    _BLOCK_FP8_ALGOS,
    ModelOptFp8KVCacheMethod,
    ModelOptMixedPrecisionConfig,
    TpuModelOptCompatibleFp4Config,
    TpuModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention

_SCALE_DTYPE_ALIASES = {
    "fp32": "float32",
    "bf16": "bfloat16",
    "fp8": "float8_e4m3fn",
}


def _normalize_scale_dtype(value: Any) -> Any:
    if isinstance(value, str):
        key = value.strip().lower()
        return _SCALE_DTYPE_ALIASES.get(key, key)
    return value


class TpuModelOptMixedPrecisionConfig(ModelOptMixedPrecisionConfig):
    """TPU ModelOpt MIXED_PRECISION config (NVFP4 MoE + FP8 dense + BF16 holdouts)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fp8_linear_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="static",
            weight_block_size=None,
            packed_modules_mapping=self.packed_modules_mapping,
            kv_cache_quant_algo=self.kv_cache_quant_algo,
        )

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> TpuModelOptMixedPrecisionConfig:
        inst = super().from_config(config)
        section = (
            config["quantization"]
            if isinstance(config.get("quantization"), dict)
            else config
        )
        default_global_scale = section.get("global_scale", True)
        default_scale_dtype = section.get("scale_dtype")

        unique_specs: list[tuple[int, type, Any, Any]] = []
        for info in inst.quantized_layers.values():
            if info.get("quant_algo", "").upper() not in ("NVFP4", "W4A16_NVFP4"):
                continue
            raw_group = info.get("group_size", 16)
            group_size = 16 if raw_group is None else int(raw_group)
            global_scale = info.get("global_scale", default_global_scale)
            scale_dtype = _normalize_scale_dtype(
                info.get("scale_dtype", default_scale_dtype)
            )
            spec = (group_size, type(global_scale), global_scale, scale_dtype)
            if spec not in unique_specs:
                unique_specs.append(spec)

        if len(unique_specs) > 1:
            got = [(gsz, gsc, sdt) for gsz, _, gsc, sdt in unique_specs]
            raise ValueError(
                "TPU ModelOpt MIXED_PRECISION requires all NVFP4 layers to share "
                f"(group_size, global_scale, scale_dtype), got {got}."
            )
        if unique_specs:
            group_size, _, global_scale, scale_dtype = unique_specs[0]
        else:
            group_size = inst.nvfp4_config.group_size
            global_scale = default_global_scale
            scale_dtype = default_scale_dtype

        tpu_nvfp4_config = TpuModelOptCompatibleFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=inst.kv_cache_quant_algo,
            group_size=group_size,
            exclude_modules=[],
            packed_modules_mapping=inst.packed_modules_mapping,
            global_scale=global_scale,
            scale_dtype=scale_dtype,
        )
        inst.nvfp4_config = tpu_nvfp4_config
        inst.nvfp4a16_config = tpu_nvfp4_config
        return inst

    def _is_skipped_or_excluded(self, prefix: str) -> bool:
        return is_layer_skipped(
            prefix, self.exclude_modules, self.packed_modules_mapping or {}
        ) or self.is_layer_excluded(prefix)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        quant_algo = self._resolve_quant_algo(prefix)

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if self._is_skipped_or_excluded(prefix):
                return UnquantizedLinearMethod()
            if quant_algo == "FP8":
                return Fp8LinearMethod(self.fp8_linear_config)
            if quant_algo in _BLOCK_FP8_ALGOS:
                return Fp8LinearMethod(self.fp8_block_config)
            if quant_algo is None:
                return UnquantizedLinearMethod()
            raise NotImplementedError(
                f"TPU ModelOpt MIXED_PRECISION does not support {quant_algo!r} "
                f"dense linear layer {prefix!r}."
            )

        if isinstance(layer, VocabParallelEmbedding):
            if quant_algo is None or self._is_skipped_or_excluded(prefix):
                return None
            raise NotImplementedError(
                f"TPU ModelOpt MIXED_PRECISION does not support {quant_algo!r} "
                f"embedding layer {prefix!r}."
            )

        if self.kv_cache_quant_algo and isinstance(layer, RadixAttention):
            kv_algo = (
                self.kv_cache_quant_algo.strip().upper()
                if isinstance(self.kv_cache_quant_algo, str)
                else None
            )
            if kv_algo in ("FP8", "FLOAT8"):
                return ModelOptFp8KVCacheMethod(self.fp8_config)
            if kv_algo in ("AUTO", "NONE", ""):
                return None
            raise NotImplementedError(
                "TPU ModelOpt MIXED_PRECISION does not support "
                f"{self.kv_cache_quant_algo!r} KV cache."
            )

        if isinstance(layer, FusedMoE):
            if quant_algo is None or self.is_layer_excluded(prefix):
                return None
            if quant_algo in ("NVFP4", "W4A16_NVFP4"):
                return TpuModelOptNvFp4FusedMoEMethod(
                    self.nvfp4_config, auto_requant=True
                )
            if quant_algo in _BLOCK_FP8_ALGOS:
                return Fp8MoEMethod(self.fp8_block_config)
            raise NotImplementedError(
                f"TPU ModelOpt MIXED_PRECISION does not support {quant_algo!r} "
                f"MoE layer {prefix!r}."
            )

        return None
