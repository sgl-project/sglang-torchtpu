# SPDX-License-Identifier: Apache-2.0
"""TPU server-argument decisions, made by wrapping core resolution steps.

Each wrapper is a `register_resolution_hook` on the step that used to make the
decision inline, so the core `arg_groups` handlers carry no TPU branch. The
wrappers register when this module is imported; `tpu_platform` imports it.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# The hooks import lazily: `tpu_platform` imports this module during platform
# discovery, before the resolving view's platform registry is usable.

# The architectures `handle_model_specific_adjustments` gives the Kimi hybrid
# (KDA) speculative defaults (`apply_kimi_k3_spec_backend_defaults`).
_KIMI_HYBRID_ARCHITECTURES = frozenset(
    {
        "KimiLinearForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    }
)


@register_resolution_hook("handle_model_specific_adjustments")
def _reject_kda_speculative_decoding(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    # Before the step, so it does not pin GPU verify backends first.
    _check_kda_speculative_decoding(server_args)
    previous(server_args)


def _check_kda_speculative_decoding(server_args: Any) -> None:
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )
    from sglang.srt.connector import ConnectorType
    from sglang.srt.runtime_context import get_platform
    from sglang.srt.utils.common import parse_connector_type
    from sglang_tpu.experimental import experimental_spec_enabled

    cfg = resolving_view(server_args)
    if not get_platform().is_tpu or cfg.speculative_algorithm is None:
        return
    # The experimental worker verifies these on the TPU KDA checkpoint path,
    # once load_plugins() has installed the registry hook that skips the GPU
    # verify pins (sglang_tpu.hooks.experimental_spec.kimi_spec_defaults).
    if (
        cfg.speculative_algorithm in ("DSPARK", "DFLASH")
        and experimental_spec_enabled()
        and _spec_defaults_are_hooked()
    ):
        return
    # The step builds no model config for an instance connector.
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    architecture = model_config_of(server_args).hf_config.architectures[0]
    if architecture not in _KIMI_HYBRID_ARCHITECTURES:
        return
    # No KDA target-verify path on TPU to populate intermediate_ssm.
    raise ValueError(
        "Speculative decoding is not supported for Kimi hybrid (KDA) models "
        "on TPU yet; drop --speculative-algorithm."
    )


def _spec_defaults_are_hooked() -> bool:
    # Entry points that resolve before load_plugins() (bench_offline_throughput,
    # bench_one_batch) run the unhooked step, which would pin GPU backends.
    from sglang.srt.arg_groups import kimi_k3_hook

    step = kimi_k3_hook.apply_kimi_k3_spec_backend_defaults
    return inspect.unwrap(step) is not step


@register_resolution_hook("resolve_layout_io_compatibility")
def _check_tpu_hicache_io_backend(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    # Before the step: core ran this check first in it, before its own
    # layout/io rewrites.
    _check_tpu_layout_io(server_args)
    previous(server_args)


@register_resolution_hook("handle_cache_compatibility")
def _check_tpu_host_pool_retraction(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    # After the step, which declares none of the fields read here: a config
    # with two errors may report the step's error first.
    previous(server_args)
    _check_host_pool_retraction_io(server_args)


@register_resolution_hook("handle_gpu_memory_settings")
def _reconcile_batch_limits(server_args: Any, previous: Callable[[Any], None]) -> None:
    # After the step: the rest of it declares none of the three fields, and
    # its one reader (the max_running_requests term of the mem_fraction_static
    # estimate) does not run on TPU, which declares mem_fraction_static first.
    previous(server_args)
    _declare_reconciled_batch_limits(server_args)


def _check_tpu_layout_io(server_args: Any) -> None:
    from sglang.srt.arg_groups.model_override_base import (
        attention_backends_of,
        model_config_of,
        resolving_view,
        use_mla_backend,
    )
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang_tpu.tpu_dma_hicache import is_tpu_dma_hicache_backend

    cfg = resolving_view(server_args)
    tpu_dma = is_tpu_dma_hicache_backend(cfg.hicache_io_backend)
    if cfg.hicache_io_backend == "torch_tpu" or tpu_dma:
        # The TPU fused host pool (torch_tpu) and raiden both mirror the fused
        # device pool, which only supports the "page_first_fused" layout.
        if cfg.hicache_mem_layout != "page_first_fused":
            raise ValueError(
                f"{cfg.hicache_io_backend} io backend requires "
                "--hicache-mem-layout page_first_fused, but got "
                f"{cfg.hicache_mem_layout!r}. "
                "Re-run with --hicache-mem-layout page_first_fused."
            )

        # Offload copies the device KV pool, so the pool and every attention
        # backend reading it must support this io backend. Read through the
        # module: plugins patch its helpers to register backends and pools.
        from sglang_tpu import tpu_platform

        tpu_platform.validate_kv_offload_pools(
            io_backend=cfg.hicache_io_backend,
            attention_backend=cfg.attention_backend,
            attention_backends=attention_backends_of(cfg),
            use_mla=use_mla_backend(server_args),
            hybrid_linear=mambaish_config(model_config_of(server_args)) is not None,
        )

        if (
            cfg.hicache_io_backend == "torch_tpu"
            and model_config_of(server_args).is_hybrid_swa
        ):
            raise ValueError(
                "torch_tpu KV offloading does not support hybrid "
                "sliding-window models: its host pool mirrors only the "
                "full-attention pool, and the SWA sub-pool has its own "
                "page-id space with no host storage. Re-run with "
                "--hicache-io-backend raiden (one host pool per sub-pool), "
                "with --disable-hybrid-swa-memory (sliding layers then "
                "share the full-size pool), or without "
                "--enable-hierarchical-cache."
            )

    if tpu_dma and cfg.hicache_storage_backend is not None:
        raise ValueError(
            f"{cfg.hicache_io_backend} io backend supports only L2 (TPU<->host) "
            "offload and has no L3 storage path. Remove --hicache-storage-backend "
            f"({cfg.hicache_storage_backend!r}) or choose a different "
            "--hicache-io-backend."
        )


def _check_host_pool_retraction_io(server_args: Any) -> None:
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang_tpu.tpu_dma_hicache import is_tpu_dma_hicache_backend

    cfg = resolving_view(server_args)
    if (
        cfg.disaggregation_decode_retraction_backup == "host_pool"
        and cfg.device == "tpu"
        and (
            (
                cfg.hicache_io_backend != "torch_tpu"
                and not is_tpu_dma_hicache_backend(cfg.hicache_io_backend)
            )
            or cfg.hicache_mem_layout != "page_first_fused"
        )
    ):
        raise ValueError(
            "--disaggregation-decode-retraction-backup=host_pool on TPU "
            "builds the TPU host pool, which requires --hicache-mem-layout "
            "page_first_fused and a TPU --hicache-io-backend (e.g. torch_tpu or "
            "raiden); "
            f"got layout {cfg.hicache_mem_layout!r} and io backend "
            f"{cfg.hicache_io_backend!r}."
        )


def _declare_reconciled_batch_limits(server_args: Any) -> None:
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.runtime_context import attn_dp_enabled_of, attn_tp_size_of
    from sglang_tpu.compilation.compiled_forward_shim import (
        reconcile_tpu_batch_limits,
    )

    cfg = resolving_view(server_args)
    if cfg.device != "tpu":
        return
    # Couple the compile-bucket max (torch_compile_max_bs) with the
    # scheduler (max_running_requests) so a decode batch can never fall
    # outside the compiled buckets.
    torch_compile_max_bs, tpu_compile_bs, max_running_requests = (
        reconcile_tpu_batch_limits(
            cfg.torch_compile_max_bs,
            cfg.tpu_compile_bs,
            cfg.max_running_requests,
            # `--dp-size N --enable-dp-attention` has already resolved to
            # attn_dp_size=N, dp_size=1 (handle_deprecated_dp_attention).
            attn_dp_size=cfg.attn_dp_size,
            attn_tp_size=attn_tp_size_of(cfg) if attn_dp_enabled_of(cfg) else 1,
        )
    )
    declare_resolution(
        server_args,
        "_handle_gpu_memory_settings",
        torch_compile_max_bs=torch_compile_max_bs,
        tpu_compile_bs=tpu_compile_bs,
        max_running_requests=max_running_requests,
    )
    logger.info(
        "TPU batch limits after reconciliation: "
        "torch_compile_max_bs=%d, tpu_compile_bs=%s, "
        "max_running_requests=%d",
        torch_compile_max_bs,
        tpu_compile_bs,
        max_running_requests,
    )
