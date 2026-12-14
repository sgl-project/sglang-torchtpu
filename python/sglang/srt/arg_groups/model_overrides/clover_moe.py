"""Config-time override declarations for Clover."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("CloverMoeModelLM")
def _clover_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    # Causal decoding of a block-diffusion checkpoint returns garbage.
    if cfg.dllm_algorithm is None:
        raise ValueError(
            "CloverMoeModelLM requires --dllm-algorithm CloverLowConfidence"
        )
    return _clover_dllm_overrides(cfg)


def _clover_dllm_overrides(cfg: Any) -> dict:
    if cfg.pp_size != 1:
        raise ValueError("Clover requires pipeline parallel size 1")
    if cfg.dcp_size != 1 or cfg.attn_cp_size != 1:
        raise ValueError(
            "Clover with DCP or attention CP greater than 1 is unvalidated"
        )
    return {}
