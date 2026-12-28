"""Config-time override declarations for bailing_moe_v3."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for(
    "BailingMoeV3ForCausalLM",
    "BailingMoeV3VLForConditionalGeneration",
)
def _bailing_moe_v3_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if (
        cfg.moe_runner_backend != "auto"
        or cfg.device != "cuda"
        or cfg.moe_a2a_backend != "none"
        or get_platform().is_hip
    ):
        return {}
    if not (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    ):
        return {}

    model_config = model_config_of(server_args)
    if model_config.quantization != "fp8" or not model_config.is_fp4_experts:
        return {}

    model_arch = hf_config.architectures[0]
    logger.info(
        "Bailing V3 mixed FP8/MXFP4 checkpoint: "
        "moe_runner_backend=flashinfer_mxfp4 for %s.",
        model_arch,
    )
    return {"moe_runner_backend": "flashinfer_mxfp4"}


# (server arg, value that leaves the feature off, feature). Each needs its own
# handling of the open index block, the up to three tokens past the last pooled
# key of a request, that Ling CSA does not implement.
_LING_CSA_UNSUPPORTED = (
    ("pp_size", 1, "pipeline parallelism"),
    ("dcp_size", 1, "decode context parallelism"),
    ("attn_cp_size", 1, "attention context parallelism"),
    ("enable_prefill_cp", False, "prefill context parallelism"),
    ("disaggregation_mode", "null", "prefill/decode disaggregation"),
    ("enable_hierarchical_cache", False, "HiCache"),
    ("enable_unified_cache_external_linker", False, "an external cache linker"),
    ("enable_lmcache", False, "LMCache"),
    ("enable_hisparse", False, "HiSparse"),
    ("enable_kv_cache_sharding", False, "KV cache sharding"),
    ("enable_unified_memory", False, "a unified KV and state pool"),
    ("enable_mixed_chunk", False, "mixed prefill/decode batches"),
)


@_register_for(
    "BailingMoeV3ForCausalLM",
    "BailingMoeV3VLForConditionalGeneration",
)
def _ling_csa_overrides(server_args: Any, hf_config: Any) -> dict:
    """Refuse at startup what Ling-3.3's pooled sparse attention does not serve."""
    from sglang.srt.configs.ling import ling_sparse_config_of

    model_config = model_config_of(server_args)
    sparse = ling_sparse_config_of(model_config)
    if sparse is None:
        return {}
    cfg = resolving_view(server_args)
    sparse.validate_model_dtype(model_config.dtype)
    for name, off, feature in _LING_CSA_UNSUPPORTED:
        if getattr(cfg, name) not in (off, None):
            raise ValueError(
                f"Ling CSA does not support {feature} ({name}={getattr(cfg, name)!r})"
            )
    if cfg.enable_lora or cfg.lora_paths:
        raise ValueError("Ling CSA does not support LoRA")
    if cfg.kv_cache_dtype == "mxint8":
        raise ValueError("Ling CSA does not support MXINT8 KV")
    if cfg.speculative_algorithm and cfg.speculative_algorithm.upper() != "DSPARK":
        raise ValueError("Ling CSA speculative decoding requires DSPARK")
    return {}
