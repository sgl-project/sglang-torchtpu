# SPDX-License-Identifier: Apache-2.0
"""TPU server-argument decisions, made by wrapping core resolution steps.

Each wrapper is a `register_resolution_hook` on the step that used to make the
decision inline, so the core `arg_groups` handlers carry no TPU branch. The
wrappers register when this module is imported; `tpu_platform` imports it.
"""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# The hooks import lazily: `tpu_platform` imports this module during platform
# discovery, before the resolving view's platform registry is usable.


@register_resolution_hook("apply_kimi_k3_spec_backend_defaults")
def _handle_tpu_kimi_kda_spec_defaults(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    """Own both the TPU KDA spec rejection and the experimental block-spec skip.

    Runs at the Kimi defaults call site inside ``handle_model_specific_adjustments``
    (preserving core validation order and avoiding a duplicated architecture list),
    and registers at ``tpu_platform`` import time (before ``load_plugins()``).
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.runtime_context import get_platform

    cfg = resolving_view(server_args)
    if not get_platform().is_tpu or cfg.speculative_algorithm is None:
        previous(server_args)
        return
    # TpuBlockSpecWorker verifies DSPARK/DFLASH on the TPU KDA checkpoint path;
    # skipping `previous` in this same handler keeps the exemption and the GPU
    # verify-backend pin skip atomic.
    if cfg.speculative_algorithm in ("DSPARK", "DFLASH"):
        return
    # No KDA target-verify path on TPU to populate intermediate_ssm.
    raise ValueError(
        "Speculative decoding is not supported for Kimi hybrid (KDA) models "
        "on TPU yet; drop --speculative-algorithm."
    )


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


@register_resolution_hook("handle_pd_disaggregation")
def _default_tpu_decode_retraction_backup(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    """Default TPU PD decode retraction backup to per-request CPU tensors.

    TPU host pools need page_first_fused + a TPU IO backend and reserve a
    device-pool-sized host slab per rank. Run after core's step so explicit
    ``host_pool`` and ``disaggregation_decode_host_receive_threshold < 1`` keep
    ``host_pool``.
    """
    previous(server_args)
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if (
        cfg.device == "tpu"
        and cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_retraction_backup is None
    ):
        declare_resolution(
            server_args,
            "_default_tpu_decode_retraction_backup",
            disaggregation_decode_retraction_backup="cpu_tensor",
        )


@register_resolution_hook("handle_moe_kernel_config")
def _default_tpu_spec_moe_runner_backend(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    """Fallback TPU speculative MoE runner from auto to pallas_tpu.

    Runs before core's step so post-process constraints and validations see
    ``pallas_tpu``. TODO(sglang-torchtpu#308): Remove once fused-RS supports
    speculative decoding.
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if (
        cfg.device == "tpu"
        and cfg.moe_runner_backend == "auto"
        and getattr(cfg, "speculative_algorithm", None) is not None
    ):
        declare_resolution(
            server_args,
            "_default_tpu_spec_moe_runner_backend",
            moe_runner_backend="pallas_tpu",
        )
        logger.info("Speculative decoding on TPU: moe_runner_backend=pallas_tpu.")
    previous(server_args)


@register_resolution_hook("handle_speculative_decoding")
def _validate_tpu_speculative_args_hook(
    server_args: Any, previous: Callable[[Any], None]
) -> None:
    """Validate TPU-specific constraints for EAGLE/STANDALONE speculation.

    Resolves uppercase and Gemma4 draft aliases before pre-checking explicit
    flags so Gemma4 EAGLE/NEXTN still promote to FROZEN_KV_MTP while invalid
    TPU EAGLE/NEXTN/STANDALONE flags report TPU's error before core's generic
    page-tree or rejection-sampling checks can mask it. Re-checks after core
    resolves auto-chosen defaults.
    """
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.speculative_hook import (
        _resolve_speculative_algorithm_alias,
    )
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    def _validate(cfg, algorithm: str | None, *, require_topk_set: bool) -> None:
        if cfg.device != "tpu" or algorithm is None:
            return
        algo = SpeculativeAlgorithm.from_string(algorithm)
        # Match SpeculativeAlgorithm.handle_server_args: FROZEN_KV_MTP reports
        # is_eagle() == True but dispatches to _handle_frozen_kv_mtp instead of
        # _handle_eagle_family.
        if algo.is_frozen_kv_mtp() or not (algo.is_eagle() or algo.is_standalone()):
            return
        if (
            cfg.speculative_eagle_topk is not None or require_topk_set
        ) and cfg.speculative_eagle_topk != 1:
            raise ValueError(
                "TPU speculative decoding requires --speculative-eagle-topk=1."
            )
        if cfg.speculative_use_rejection_sampling:
            raise ValueError(
                "TPU speculative decoding does not support rejection sampling."
            )
        if cfg.kv_canary != "none":
            raise ValueError("TPU speculative decoding does not support KV canary.")

    pre_cfg = resolving_view(server_args)
    if pre_cfg.device == "tpu" and pre_cfg.speculative_algorithm is not None:
        raw_algo = pre_cfg.speculative_algorithm.upper()
        if raw_algo in ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE"):
            alias_kwargs = {}
            override_config_file = pre_cfg.decrypted_draft_config_file
            if override_config_file and override_config_file.strip():
                alias_kwargs["_configuration_file"] = override_config_file.strip()
            resolved_algo = _resolve_speculative_algorithm_alias(
                raw_algo,
                pre_cfg.speculative_draft_model_path,
                trust_remote_code=pre_cfg.trust_remote_code,
                kwargs=alias_kwargs,
            )
            _validate(pre_cfg, resolved_algo, require_topk_set=False)

    previous(server_args)
    post_cfg = resolving_view(server_args)
    _validate(post_cfg, post_cfg.speculative_algorithm, require_topk_set=True)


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
        # The TPU fused host pool (torch_tpu) and tpu-sync (Raiden) both mirror the
        # fused device pool, which only supports the "page_first_fused" layout.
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
                "--hicache-io-backend tpu-sync (one host pool per sub-pool), "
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
            "page_first_fused and a TPU --hicache-io-backend (e.g. tpu-sync or "
            "torch_tpu); "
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
