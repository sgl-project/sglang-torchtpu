# SPDX-License-Identifier: Apache-2.0
"""TPU platform backend for SGLang SRT using torch_tpu.

Implements the SRTPlatform interface so that SGLang can run inference
on Google Cloud TPUs via the torch_tpu (PyTorch privateuse1) backend.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import AbstractContextManager, contextmanager, nullcontext
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Callable, Optional, Type

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang.srt.environ import envs
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

# By module: importing dp_replicas first runs platform discovery from its own
# sglang import, which loads this module before dp_replicas defines its names.
from sglang_tpu import dp_replicas, shared_slice
from sglang_tpu._logging import get_logger
from sglang_tpu.tpu_dma_hicache import (
    TPU_HICACHE_IO_BACKEND,
    canonical_tpu_dma_hicache_backend,
    is_tpu_dma_hicache_backend,
    tpu_dma_hicache_backends,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.server_args import ServerArgs

logger = get_logger(__name__)


def _isinstance_loaded(obj: object, module_name: str, class_name: str) -> bool:
    """Check ``isinstance(obj, cls)`` without cold-importing unrelated model modules."""
    mod = sys.modules.get(module_name)
    if mod is None:
        return False
    cls = getattr(mod, class_name, None)
    return isinstance(cls, type) and isinstance(obj, cls)


def _bind_bailing_moe_v3_kda_weights(model: torch.nn.Module) -> None:
    """Rebind Bailing-MoE-V3 KDA parameters after TPU weight materialization.

    Post-load, never inside the compiled forward: TPU weight materialization
    re-creates these parameters after ``__init__`` bound them onto
    ``RadixLinearAttention``, so Dynamo/AOT would otherwise lift stale storages.
    """
    from sglang.srt.models.kimi_linear import KimiDeltaAttention

    for layer in model.model.layers:
        attention = getattr(layer, "attention", None)
        if not isinstance(attention, KimiDeltaAttention):
            continue
        # Kernel contract is the squeezed [dim, K] view kimi_linear.__init__ binds.
        attention.attn.conv_weights = attention.qkv_conv1d.weight.squeeze(1)
        attention.attn.bias = attention.qkv_conv1d.bias
        attention.attn.A_log = attention.A_log
        attention.attn.dt_bias = attention.dt_bias


def get_shared_slice_bootstrap() -> Any | None:
    """Return the installed shared-slice bootstrap plugin, if any."""
    eps = list(entry_points(group="sglang_tpu.shared_slice_bootstrap"))
    if not eps:
        return None
    if len(eps) > 1:
        names = [ep.name for ep in eps]
        raise RuntimeError(
            f"Multiple 'sglang_tpu.shared_slice_bootstrap' plugins installed: {names}"
        )
    return eps[0].load()()


def _discover_weight_update_handlers() -> dict:
    handlers: dict[str, Callable[..., Any]] = {}
    for ep in entry_points(group="sglang_tpu.weight_update_handlers"):
        provided = ep.load()()
        overlap = set(handlers).intersection(provided)
        if overlap:
            raise RuntimeError(
                f"Duplicate weight-update handlers from entry point {ep.name!r}: {sorted(overlap)}"
            )
        handlers.update(provided)
    return handlers


def _discover_weight_update_receiver(backend: str, *, tp_rank: int):
    for ep in entry_points(group="sglang_tpu.weight_update_receivers"):
        receiver = ep.load()(backend, tp_rank=tp_rank)
        if receiver is not None:
            return receiver
    return None


# Platform discovery runs before worker bootstrap configures torch_tpu.
rank_slice = LazyImport("sglang_tpu.rank_local", "rank_slice")
traced_rank = LazyImport("sglang_tpu.rank_local", "traced_rank")
_ReplicaGroupCoordinator = LazyImport(
    "sglang_tpu.replica_group", "ReplicaGroupCoordinator"
)
# The resolving view imports the platform registry, which is still discovering us.
_resolving_view = LazyImport("sglang.srt.arg_groups.overrides", "resolving_view")
# The published device bag, read by the launch hooks after publish.
_launch_device = LazyImport("sglang.srt.runtime_context", "get_device")

_TPU_DISAGG_BACKEND_RESOLUTION_SOURCE = "tpu.disaggregation_transfer_backend"
_TPU_HICACHE_IO_BACKEND_RESOLUTION_SOURCE = "tpu.hicache_io_backend"


def _resolve_tpu_disagg_transfer_backend(server_args: ServerArgs) -> None:
    """Resolve ``disaggregation_transfer_backend`` on TPU.

    - ``tpu-sync`` runs silently.
    - ``raiden`` is a deprecated alias that warns and maps to ``tpu-sync``.
    - ``tpu`` (retired ZMQ connector) raises ``ValueError``.
    - Under ``--disaggregation-mode prefill|decode``, SGLang's global
      ``mooncake`` default (when the flag is omitted) warns and defaults to
      ``tpu-sync``; ``fake`` stays ``fake`` with a one-time warning for
      synthetic decode benchmarks.
    - Any other explicit or custom transfer backend is preserved untouched.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )
    from sglang_tpu.disaggregation import TPU_DISAGG_TRANSFER_BACKEND

    cfg = resolving_view(server_args)
    backend = cfg.disaggregation_transfer_backend
    if backend == TPU_DISAGG_TRANSFER_BACKEND:
        return
    if backend == "raiden":
        logger.warning(
            "--disaggregation-transfer-backend 'raiden' is deprecated; "
            "use '--disaggregation-transfer-backend %s' instead.",
            TPU_DISAGG_TRANSFER_BACKEND,
        )
        declare_resolution(
            server_args,
            _TPU_DISAGG_BACKEND_RESOLUTION_SOURCE,
            disaggregation_transfer_backend=TPU_DISAGG_TRANSFER_BACKEND,
        )
        return
    if backend == "tpu":
        raise ValueError(
            "--disaggregation-transfer-backend 'tpu' (ZMQ) has been retired; "
            f"use '--disaggregation-transfer-backend {TPU_DISAGG_TRANSFER_BACKEND}'."
        )
    if cfg.disaggregation_mode == "null":
        return
    if backend == "fake":
        already_resolved = any(
            src == _TPU_DISAGG_BACKEND_RESOLUTION_SOURCE
            for src, _ in (getattr(server_args, "_resolved_overrides", None) or ())
        )
        if not already_resolved:
            logger.warning(
                "--disaggregation-transfer-backend 'fake' is configured on "
                "TPU; use '--disaggregation-transfer-backend %s' for real "
                "P/D transfers.",
                TPU_DISAGG_TRANSFER_BACKEND,
            )
            declare_resolution(
                server_args,
                _TPU_DISAGG_BACKEND_RESOLUTION_SOURCE,
                disaggregation_transfer_backend="fake",
            )
        return
    if backend == "mooncake":
        logger.warning(
            "--disaggregation-transfer-backend %r is not supported on TPU; "
            "defaulting to '%s'. Pass '--disaggregation-transfer-backend %s' "
            "explicitly.",
            backend,
            TPU_DISAGG_TRANSFER_BACKEND,
            TPU_DISAGG_TRANSFER_BACKEND,
        )
        declare_resolution(
            server_args,
            _TPU_DISAGG_BACKEND_RESOLUTION_SOURCE,
            disaggregation_transfer_backend=TPU_DISAGG_TRANSFER_BACKEND,
        )


@register_resolution_hook("handle_pd_disaggregation")
def _resolve_tpu_pd_transfer_backend_hook(server_args, previous):
    cfg = _resolving_view(server_args)
    if cfg.device == "tpu":
        _resolve_tpu_disagg_transfer_backend(server_args)
    previous(server_args)


def _resolve_tpu_hicache_io_backend(server_args: ServerArgs) -> None:
    """Resolve ``hicache_io_backend`` to ``tpu-sync`` on TPU.

    - ``tpu-sync``, ``torch_tpu``, and custom registered TPU DMA backends run
      without a warning.
    - ``raiden`` is a deprecated alias that warns and maps to ``tpu-sync``.
    - ``tpu`` is not a valid TPU HiCache IO backend and raises ``ValueError``.
    - When HiCache or a TPU host pool is active, SGLang's global ``kernel``
      default (when the flag is omitted) logs a warning and defaults to
      ``tpu-sync``.
    - Any other explicit or custom backend is preserved untouched.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    cfg = resolving_view(server_args)
    backend = cfg.hicache_io_backend
    if backend == TPU_HICACHE_IO_BACKEND:
        return
    if backend == "raiden":
        logger.warning(
            "--hicache-io-backend 'raiden' is deprecated; use "
            "'--hicache-io-backend %s' instead.",
            TPU_HICACHE_IO_BACKEND,
        )
        declare_resolution(
            server_args,
            _TPU_HICACHE_IO_BACKEND_RESOLUTION_SOURCE,
            hicache_io_backend=TPU_HICACHE_IO_BACKEND,
        )
        return
    if backend == "tpu":
        raise ValueError(
            "--hicache-io-backend 'tpu' is not supported on TPU; use "
            f"'--hicache-io-backend {TPU_HICACHE_IO_BACKEND}' or 'torch_tpu'."
        )
    if backend == "torch_tpu" or is_tpu_dma_hicache_backend(backend):
        return
    hicache_active = (
        getattr(cfg, "enable_hierarchical_cache", False)
        or getattr(cfg, "disaggregation_decode_enable_offload_kvcache", False)
        or getattr(cfg, "disaggregation_decode_retraction_backup", None) == "host_pool"
    )
    if not hicache_active or backend != "kernel":
        return
    logger.warning(
        "--hicache-io-backend %r is not supported on TPU; defaulting to '%s'. "
        "Pass '--hicache-io-backend %s' explicitly.",
        backend,
        TPU_HICACHE_IO_BACKEND,
        TPU_HICACHE_IO_BACKEND,
    )
    declare_resolution(
        server_args,
        _TPU_HICACHE_IO_BACKEND_RESOLUTION_SOURCE,
        hicache_io_backend=TPU_HICACHE_IO_BACKEND,
    )


@register_resolution_hook("handle_hicache")
def _resolve_tpu_hicache_io_backend_hook(server_args, previous):
    cfg = _resolving_view(server_args)
    if cfg.device == "tpu":
        _resolve_tpu_hicache_io_backend(server_args)
    previous(server_args)


@register_resolution_hook("handle_other_validations")
def _validate_startup_cleanup_control(server_args, previous):
    previous(server_args)
    cfg = _resolving_view(server_args)
    if cfg.device != "tpu" or cfg.dwdp_size > 1:
        return
    local_control = (
        cfg.attn_dp_size > 1 and cfg.enable_dp_attention_local_control_broadcast
    )
    if cfg.ep_join_mode == "scale" or (cfg.ep_join_mode is not None and local_control):
        raise ValueError(
            "TPU startup cleanup does not support elastic EP joiners "
            "(--elastic-ep-join-mode scale, or recover with attention DP and "
            "local control broadcast): their world group includes ranks that "
            "are already serving."
        )
    # Only Rust has a listener per group. Python Engine.collective_rpc sends
    # to one leader, but handle_rpc_request waits at a full TP barrier.
    if local_control and not envs.SGLANG_RUST_SERVER.get():
        raise ValueError(
            "TPU Python frontend requires global control broadcasts with attention DP. "
            "Disable --enable-dp-attention-local-control-broadcast."
        )


@register_resolution_hook("handle_pd_disaggregation")
def _default_free_swa_slots_on_tpu(server_args, previous):
    """Keep out-of-window SWA slot freeing on for TPU.

    Why: upstream muse_spark_hook sets FREE_OUT_OF_WINDOW_SLOTS=False when unset;
    on TPU, long chunked prefills then hold out-of-window SWA slots until the next
    stride checkpoint and stall tight --swa-full-tokens-ratio budgets.
    How: handle_pd_disaggregation runs directly before apply_muse_spark_env_defaults,
    which only writes unset fields; setting True here keeps the EnvBool(True)
    default for TPU without affecting non-Muse readers or explicit overrides.
    Remove when: upstream scopes that Muse Spark default by platform.
    """
    previous(server_args)
    field = envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS
    if _resolving_view(server_args).device == "tpu" and not field.is_set():
        field.set(True)


# Default size for libtpu's premapped (pinned, DMA-mapped) host staging pool.
_DEFAULT_TPU_PREMAPPED_BUFFER_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
# Flush torch_tpu's lazy host->device weight-copy graph once this much work accumulates,
# so it materializes in chunks rather than all at once, which may cause HBM OOMs.
LOAD_WEIGHT_SYNC_BYTES = 2 << 30  # 2 GiB
LOAD_WEIGHT_SYNC_TENSORS = 64


class WeightSyncBudget:
    """Calls ``sync_func`` once ``max_bytes`` or ``max_tensors`` of copies
    have been issued since the last call."""

    def __init__(
        self,
        sync_func: Callable[[], None],
        max_bytes: int = LOAD_WEIGHT_SYNC_BYTES,
        max_tensors: int = LOAD_WEIGHT_SYNC_TENSORS,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_tensors = max_tensors
        self.sync_func = sync_func
        self._bytes = self._tensors = 0

    def add(self, nbytes: int) -> None:
        self._bytes += nbytes
        self._tensors += 1
        if self._bytes >= self.max_bytes or self._tensors >= self.max_tensors:
            self.flush()

    def flush(self) -> None:
        if self._tensors:
            self.sync_func()
            self._bytes = self._tensors = 0


def _sync_weight_stream(weights):
    """Yield weights and periodically drain torch_tpu pending work.

    ``torch.accelerator.synchronize()`` blocks until async device work and deferred
    operations on the TPU have completed, which lets transient buffers be freed.
    This bounds HBM peak usage only when the loader copies parameters while
    iterating.

    Warning: when ``weights`` is a one-pass iterator/generator, some loaders call
    ``list(weights)`` before loading parameters. That consumes the entire stream
    before any real parameter copy happens, so the periodic syncs cannot bound the
    HBM peak.
    """
    budget = WeightSyncBudget(torch.accelerator.synchronize)
    for name, tensor in weights:
        yield name, tensor
        budget.add(tensor.numel() * tensor.element_size())


# Page size used when the user does not pick one and the attention backend has
# no floor of its own. Token-granular pages (SGLang's global default of 1) turn
# each KV fetch into many tiny DMAs, which is fine for GPU kernels and wasteful
# here.
_DEFAULT_PAGE_SIZE = 64


def _rpa_kernel_spec(backend: str | None):
    """``backend``'s ``RpaKernelSpec``, or None if it is not an RPA backend.

    The Pallas RPA backends share one kernel shell, so what the platform needs
    to know about them -- the page-size floor, whether they read fp8 KV -- is
    declared on the spec rather than restated here.
    """
    if backend == "pallas_tpu_rpa_batched":
        from sglang_tpu.attention_pallas_rpa_batched import RPA_BATCHED_SPEC as spec
    elif backend == "pallas_tpu_rpa_v3":
        from sglang_tpu.attention_pallas_rpa_v3 import RPA_V3_SPEC as spec
    elif backend == "flywheel":
        from sglang_tpu.attention_flywheel import FLYWHEEL_SPEC as spec
    else:
        return None
    return spec


def _uses_block_major_kv() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_USE_BLOCK_MAJOR_KV.get()


def _check_block_major_supported(server_args) -> None:
    """Refuses configurations whose consumers read the KV pool layer by layer."""
    from sglang.srt.arg_groups.overrides import (
        attention_backends_of,
        model_config_of,
        resolving_view,
    )
    from sglang.srt.configs.hybrid_arch import mambaish_config

    cfg = resolving_view(server_args)
    # Prefill and decode context parallelism also write the per-layer tensor;
    # both run on pallas_tpu_rpa_batched only, so this check excludes them too.
    for backend in (cfg.attention_backend, *attention_backends_of(cfg)):
        if backend != "pallas_tpu_rpa_v3":
            raise ValueError(
                "SGLANG_TPU_USE_BLOCK_MAJOR_KV requires the pallas_tpu_rpa_v3 "
                f"attention backend for prefill and decode; got {backend!r}."
            )
    if cfg.speculative_algorithm is not None:
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV does not support speculative "
            f"decoding; got --speculative-algorithm "
            f"{cfg.speculative_algorithm!r}."
        )
    if cfg.disaggregation_mode != "null":
        _check_block_major_disaggregation(cfg)
    if cfg.enable_hierarchical_cache and cfg.hicache_io_backend == "torch_tpu":
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV supports KV offload over the tpu-sync "
            "HiCache backend only; got --hicache-io-backend "
            f"{cfg.hicache_io_backend!r}."
        )
    if cfg.enable_unified_memory:
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV does not support --enable-unified-memory."
        )
    if mambaish_config(model_config_of(server_args)) is not None:
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV does not support hybrid "
            "linear-attention models."
        )


def _check_block_major_disaggregation(cfg) -> None:
    from sglang_tpu.disaggregation import is_tpu_sync_transfer_backend
    from sglang_tpu.envs import envs as tpu_envs

    if not is_tpu_sync_transfer_backend(cfg.disaggregation_transfer_backend):
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV supports P/D over the tpu-sync "
            "transfer backend only; got --disaggregation-transfer-backend "
            f"{cfg.disaggregation_transfer_backend!r}."
        )
    # A pipeline stage registers one bundle over its own layers, so only a
    # decode pipeline with the same stage layout holds a matching bundle.
    if (
        cfg.disaggregation_mode == "decode"
        and cfg.pp_size == 1
        and tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get()
    ):
        raise ValueError(
            "SGLANG_TPU_USE_BLOCK_MAJOR_KV pairs a pipeline prefill only with a "
            "decode pipeline of the same stage layout; unset "
            "SGLANG_RAIDEN_PIPELINE_TRANSFER or SGLANG_TPU_USE_BLOCK_MAJOR_KV."
        )


def _uses_true_on_policy() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get()


def _check_true_on_policy_supported(server_args) -> None:
    """Refuses configurations the batch-invariant kernels do not cover."""
    from sglang.srt.arg_groups.overrides import attention_backends_of, resolving_view

    cfg = resolving_view(server_args)
    # Only batched RPA takes the pinned KV block (rl/true_on_policy/hooks.py pin_kv_block).
    for backend in (cfg.attention_backend, *attention_backends_of(cfg)):
        if backend != "pallas_tpu_rpa_batched":
            raise ValueError(
                "SGLANG_TPU_ENABLE_TRUE_ON_POLICY requires the pallas_tpu_rpa_batched "
                f"attention backend for prefill and decode; got {backend!r}."
            )
    if cfg.tp_size != 1:
        raise ValueError(
            "SGLANG_TPU_ENABLE_TRUE_ON_POLICY serves --tp-size 1 only; got "
            f"--tp-size {cfg.tp_size}."
        )


def _uses_seq_along_lane_kv() -> bool:
    """Ask the backend, so the pool cannot disagree with the kernel."""
    from sglang_tpu.attention_pallas_rpa_batched import (
        uses_seq_along_lane_kv,
    )

    return uses_seq_along_lane_kv()


# Text-only decoders with softmax attention in every layer and no tensor-parallel
# shared expert: the layer types the context-parallel path covers.
_PREFILL_CP_ARCHITECTURES = ("Qwen3MoeForCausalLM", "GptOssForCausalLM")


def _validate_prefill_context_parallel(server_args: ServerArgs) -> None:
    """Reject configurations the TPU prefill context-parallel path cannot run.

    The path shards extend batches by zigzag blocks over the attention
    context-parallel group (= the TP group), all-gathers K/V per layer into
    every rank's own batched RPA pool and reduces the last-token rows before
    the logits step; it exists only inside the compiled forward.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    cfg = resolving_view(server_args)
    attn_cp_size = cfg.attn_cp_size
    if attn_cp_size <= 1:
        if TpuSRTPlatform.pcp_ring_enabled():
            raise NotImplementedError(
                "SGLANG_TPU_PCP_MODE=ring needs prefill context parallelism "
                "(--attn-cp-size > 1 --enable-prefill-cp)."
            )
        return
    feature = f"Prefill context parallelism on TPU (--attn-cp-size {attn_cp_size})"
    if not cfg.enable_prefill_cp:
        raise NotImplementedError(f"{feature} requires --enable-prefill-cp.")
    if cfg.cp_strategy != "zigzag":
        raise NotImplementedError(
            f"{feature} requires --cp-strategy zigzag, got {cfg.cp_strategy!r}."
        )
    from sglang.srt.hf_transformers.config import get_config

    hf_config = get_config(
        cfg.model_path, trust_remote_code=cfg.trust_remote_code, revision=cfg.revision
    )
    architectures = list(hf_config.architectures or [])
    if not set(architectures) & set(_PREFILL_CP_ARCHITECTURES):
        raise NotImplementedError(
            f"{feature} supports {' and '.join(_PREFILL_CP_ARCHITECTURES)} models, "
            f"got {architectures}: multimodal, M-RoPE, linear-attention and "
            "state-space models, and MoE layers with a tensor-parallel shared "
            "expert, do not run on the context-parallel path."
        )
    # TODO(yinlin09): lift once gpt-oss with a bf16 KV cache gets through warmup
    # above attention CP 2; on libtpu 0.0.47 a core halts at CP 4 and the first
    # extend stalls at CP 8 (CP 2 and the fp8 cache run).
    if (
        "GptOssForCausalLM" in architectures
        and cfg.kv_cache_dtype in ("bf16", "bfloat16")
        and attn_cp_size > 2
    ):
        raise NotImplementedError(
            f"{feature} with a bf16 KV cache fails in warmup for gpt-oss above "
            "--attn-cp-size 2; keep the default fp8 KV cache or lower the CP size."
        )
    backend = cfg.attention_backend
    if backend is None:
        declare_resolution(
            server_args,
            "tpu.apply_server_args_defaults",
            attention_backend="pallas_tpu_rpa_batched",
        )
    elif backend != "pallas_tpu_rpa_batched":
        raise NotImplementedError(
            f"{feature} requires --attention-backend pallas_tpu_rpa_batched, "
            f"got {backend!r}."
        )
    if _uses_seq_along_lane_kv():
        raise NotImplementedError(
            f"{feature} writes K/V in the token-major fused layout; unset "
            "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV."
        )
    if cfg.speculative_algorithm is not None:
        raise NotImplementedError(f"{feature} does not support speculative decoding.")
    if cfg.attn_dp_size > 1:
        raise NotImplementedError(f"{feature} does not support DP attention.")
    # MoE DP 1: experts sharded over all ranks, run on the CP group's gathered tokens.
    if cfg.moe_dp_size not in (1, attn_cp_size):
        raise NotImplementedError(
            f"{feature} requires --moe-dp-size {attn_cp_size} or 1, got "
            f"{cfg.moe_dp_size}."
        )
    if not cfg.enable_torch_compile:
        raise NotImplementedError(f"{feature} requires --enable-torch-compile.")
    if cfg.tpu_compile_tracer != "dynamo":
        raise NotImplementedError(
            f"{feature} requires --tpu-compile-tracer dynamo, got "
            f"{cfg.tpu_compile_tracer!r}."
        )
    if cfg.sampling_backend is None:
        declare_resolution(
            server_args, "tpu.apply_server_args_defaults", sampling_backend="pytorch"
        )
    elif cfg.sampling_backend != "pytorch":
        raise NotImplementedError(
            f"{feature} requires --sampling-backend pytorch (the logits step runs on "
            f"the reduced last-token rows), got {cfg.sampling_backend!r}."
        )
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_ENABLE_PROMPT_LOGPROB.get():
        raise NotImplementedError(
            f"{feature} does not support input (prompt) logprobs; unset "
            "SGLANG_TPU_ENABLE_PROMPT_LOGPROB."
        )
    # The layout and the KV slot table are built from the host req_to_token.
    _pin_req_to_token_on_host("prefill context parallelism")
    if TpuSRTPlatform.pcp_ring_enabled():
        _validate_prefill_context_parallel_ring(server_args, architectures)


# The ring kernel has no attention sink and no sliding window, which gpt-oss
# needs; Qwen3-MoE is the architecture it is validated for.
_PREFILL_CP_RING_ARCHITECTURES = ("Qwen3MoeForCausalLM",)


def _validate_prefill_context_parallel_ring(
    server_args: ServerArgs, architectures: list[str]
) -> None:
    """Extra checks for ``SGLANG_TPU_PCP_MODE=ring`` on top of the prefill-CP
    ones.

    Ring mode stripes the KV cache across the CP ranks by page, like decode
    context parallelism, so it sets ``--dcp-size`` to ``--attn-cp-size`` and
    inherits the DCP checks (``_validate_decode_context_parallel``). Attention
    TP may exceed 1. ``--dp-size`` replicas are already refused with any CP
    by ``validate_dp_replicas``.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    cfg = resolving_view(server_args)
    cp = cfg.attn_cp_size
    feature = (
        f"Ring-mode prefill context parallelism on TPU (SGLANG_TPU_PCP_MODE=ring, "
        f"--attn-cp-size {cp})"
    )
    if not set(architectures) & set(_PREFILL_CP_RING_ARCHITECTURES):
        raise NotImplementedError(
            f"{feature} supports {' and '.join(_PREFILL_CP_RING_ARCHITECTURES)} "
            f"models, got {architectures}: the ring kernel has no attention sink "
            "and no sliding window (gpt-oss); use SGLANG_TPU_PCP_MODE=gather."
        )
    if cp & (cp - 1):
        raise NotImplementedError(
            f"{feature} requires a power-of-two --attn-cp-size (2, 4 or 8): the "
            "ring's schedule ends on a rotation boundary only then."
        )
    if cfg.nnodes > 1:
        raise NotImplementedError(
            f"{feature} runs on one host (got --nnodes {cfg.nnodes})."
        )
    if cfg.enable_mixed_chunk:
        raise NotImplementedError(
            f"{feature} does not support --enable-mixed-chunk: a mixed batch "
            "runs neither the zigzag ring program nor a warmed striped one."
        )
    if cfg.dcp_replicate_q_proj:
        raise NotImplementedError(
            f"{feature} does not take --dcp-replicate-q-proj: every rank of an "
            "attention-CP group already projects the same query heads."
        )
    if cfg.dcp_size == 1:
        logger.info(
            "%s stripes the KV cache like decode context parallelism; setting "
            "--dcp-size %d.",
            feature,
            cp,
        )
        declare_resolution(server_args, "tpu.apply_server_args_defaults", dcp_size=cp)
    elif cfg.dcp_size != cp:
        raise NotImplementedError(
            f"{feature} requires --dcp-size {cp} (or unset): decode runs the "
            "decode-context-parallel path over the same page stripes, got "
            f"--dcp-size {cfg.dcp_size}."
        )


def _pin_req_to_token_on_host(reason: str) -> None:
    """Force SGLANG_TPU_REQ_TO_TOKEN_ON_HOST on, warning if it was turned off."""
    if not envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.get():
        logger.warning(
            "Overriding SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=0 -> 1: "
            f"{reason} requires host-resident req_to_token."
        )
    envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.set(True)


def _pin_moe_gather_permute_for_static_fp8(parts: frozenset[str]) -> None:
    """Kimi-K3 static fp8 moe_front / latent_up: keep the fused MoE's permute off
    the one-hot matmul where the combine runs on the SparseCore. That pairing
    gave wrong tokens there (DSpark verifying four requests, 32 tokens), while
    either path end to end was right."""
    from sglang_tpu.envs import envs as tpu_envs

    if parts & {"moe_front", "latent_up"}:
        tpu_envs.SGLANG_TPU_FORCE_MOE_GATHER_PERMUTE_WITH_SC_COMBINE.set(True)


def _mha_kv_pool_cls(backend: str | None) -> type:
    """The MHA KV pool class ``backend`` allocates.

    A function of the backend name alone, so server-args validation can ask
    before the runtime context exists; ``get_mha_kv_pool_cls`` delegates here
    so the two cannot disagree. A plugin that routes its backend to its own
    pool patches this function.
    """
    if _uses_block_major_kv():
        # _check_block_major_supported ensured the backend is rpa_v3.
        from sglang_tpu.kv_pool import TpuBlockMajorMHATokenToKVPool

        return TpuBlockMajorMHATokenToKVPool
    if backend == "pallas_tpu_rpa_batched" and _uses_seq_along_lane_kv():
        # SEQ_ALONG_LANE puts the token index on the lane axis, so the
        # buffer shape differs from the fused one the other backends read.
        from sglang_tpu.kv_pool import TpuSeqAlongLaneKVPool

        return TpuSeqAlongLaneKVPool

    if backend == "flywheel":
        from sglang_tpu.kv_pool import TpuFlywheelKVPool

        return TpuFlywheelKVPool

    # RPA v3 and batched use the fused 5D KV layout; pallas_tpu_flash and
    # torch_native read the generic MHA pool.
    if backend in ("pallas_tpu_rpa_v3", "pallas_tpu_rpa_batched"):
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

        return TpuFusedMHATokenToKVPool

    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    return MHATokenToKVPool


# The MLA backend whose (split, page-major) pool a DMA engine copies page by page;
# only the hybrid linear-attention host stack (TpuDmaMambaStrategy) builds its host pool.
_KV_OFFLOAD_MLA_BACKEND = "pallas_tpu_mla_sparse"


def validate_kv_offload_pools(
    *,
    io_backend: str,
    attention_backend: str | None,
    attention_backends: tuple,
    use_mla: bool,
    hybrid_linear: bool,
) -> None:
    """Reject KV offload when the device pool or a backend reading it cannot
    take ``io_backend``'s reloads."""
    backends = tuple(dict.fromkeys((attention_backend, *attention_backends)))
    if use_mla:
        if (
            hybrid_linear
            and is_tpu_dma_hicache_backend(io_backend)
            and backends == (_KV_OFFLOAD_MLA_BACKEND,)
        ):
            return
        raise ValueError(
            f"{io_backend} KV offloading supports only dense MHA models and "
            f"hybrid linear-attention models on {_KV_OFFLOAD_MLA_BACKEND} with a "
            "DMA io backend; this MLA model has no TPU host pool. Disable "
            "--enable-hierarchical-cache, or serve without the TPU KV-offload "
            "io backend."
        )

    pool_cls = _mha_kv_pool_cls(attention_backend)
    pool_io_backends = {
        canonical_tpu_dma_hicache_backend(b)
        for b in getattr(pool_cls, "kv_offload_io_backends", ())
    }
    if canonical_tpu_dma_hicache_backend(io_backend) not in pool_io_backends:
        raise ValueError(
            f"{io_backend} KV offloading does not support the "
            f"{pool_cls.__name__} KV pool of attention backend "
            f"{attention_backend!r}: the pool does not list this io "
            "backend in kv_offload_io_backends. Re-run with an attention "
            "backend whose pool does (in-tree: pallas_tpu_rpa_v3 or "
            "pallas_tpu_rpa_batched), or disable KV offload."
        )

    # Reloaded KV lands through the reload-commit hook in the shared RPA
    # backend base, so every backend that reads the pool must be an RPA
    # backend. It must also read the pool's layout: the pool is built for
    # the base backend only, and split prefill/decode backends share it.
    for backend in backends:
        if _rpa_kernel_spec(backend) is None:
            raise ValueError(
                f"{io_backend} KV offloading does not support "
                f"attention backend {backend!r}: it is not a Pallas RPA "
                "backend, so it never runs the HiCache reload-commit hook. "
                "Re-run with RPA attention backends, or disable KV offload."
            )
        backend_pool_cls = _mha_kv_pool_cls(backend)
        if backend_pool_cls is not pool_cls:
            raise ValueError(
                f"{io_backend} KV offloading does not support "
                f"attention backend {backend!r} with --attention-backend "
                f"{attention_backend!r}: it reads "
                f"{backend_pool_cls.__name__}, but "
                f"the shared KV pool is {pool_cls.__name__}. Re-run with "
                "backends that use the same KV pool, or disable KV offload."
            )


def _validate_pipeline_parallel_args(server_args: ServerArgs) -> None:
    """Reject server configurations pipeline parallelism on TPU cannot run,
    and pin the scheduler order the stage hand-off needs.

    Every device is one process, and a stage is one device, a tensor-parallel
    pair or quad (--tp-size 2 or 4 with --attn-cp-size 1) or one prefill
    context-parallel group (--tp-size equal to --attn-cp-size). Only the pair
    has run on TPU; the quad is admitted on the same terms. Activations move over
    ICI as one collective-permute launched by every stage in lockstep, so a
    stage's forward waits on launches the other stages issue at the top of
    their next iteration. The scheduler must therefore receive and forward
    the last stage's outputs before it launches a forward, not after: that is
    the async-batch-depth 1 order (depth 0 does the ring exchange after the
    forward and the two waits form a cycle). The buffered hand-off
    (SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF) pairs no launches and takes any
    depth of at least 1, defaulting to 1 as well. A stage of several devices runs
    its own collectives over the stage's devices (this needs a torch_tpu that
    compiles a collective for its device group only), while the hand-off
    stays the one collective every stage launches.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    cfg = resolving_view(server_args)
    pp = cfg.pp_size
    from sglang_tpu.envs import envs as tpu_envs

    if pp > 1 and tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get():
        # The buffered hand-off pairs no launches, so any depth of at least 1
        # works; it runs at depth 1 like the wave unless asked. Deeper
        # scheduler loops (vllm-torchtpu #2527 keeps stages // 2 extra steps)
        # measured 2-6% slower on GPT-OSS-120B PP8 prefill.
        if cfg.pp_async_batch_depth < 1:
            logger.info(
                "Pipeline parallelism on TPU with the buffered hand-off runs "
                "with --pp-async-batch-depth 1 (got %d); set it higher to keep "
                "more micro-batches in flight.",
                cfg.pp_async_batch_depth,
            )
            declare_resolution(
                server_args, "tpu.apply_server_args_defaults", pp_async_batch_depth=1
            )
    elif cfg.pp_async_batch_depth > 1:
        raise NotImplementedError(
            "Pipeline parallelism on TPU requires --pp-async-batch-depth 1 "
            "so output delivery and activation hand-offs keep the same pace."
        )
    elif cfg.pp_async_batch_depth < 1:
        logger.info(
            "Pipeline parallelism on TPU runs with --pp-async-batch-depth 1 "
            "(got %d): the ICI hand-off needs the last stage's outputs "
            "received before each forward.",
            cfg.pp_async_batch_depth,
        )
        declare_resolution(
            server_args, "tpu.apply_server_args_defaults", pp_async_batch_depth=1
        )
    stage_is_tp_group = (
        cfg.tp_size in (2, 4)
        and cfg.attn_cp_size == 1
        and cfg.attn_dp_size == 1
        and cfg.ep_size in (1, cfg.tp_size)
    )
    if cfg.tp_size > 1 and cfg.attn_cp_size != cfg.tp_size and not stage_is_tp_group:
        raise NotImplementedError(
            "Pipeline parallelism on TPU requires --tp-size 1, a tensor-parallel "
            "pair or quad (--tp-size 2 or 4 with --attn-cp-size 1, --ep-size 1 "
            "or equal to --tp-size, no DP attention) or --attn-cp-size equal to "
            f"--tp-size (got --tp-size {cfg.tp_size} with --attn-cp-size "
            f"{cfg.attn_cp_size}, --ep-size {cfg.ep_size} and --pp-size {pp})."
        )
    if cfg.dcp_size > 1:
        raise NotImplementedError(
            f"Decode context parallelism (--dcp-size {cfg.dcp_size}) is not "
            f"supported with pipeline parallelism on TPU (--pp-size {pp})."
        )
    if cfg.attn_cp_size > 1:
        if cfg.nnodes > 1:
            # Only because no multi-host run has validated it with standalone
            # stage groups; no technical limit is known.
            raise NotImplementedError(
                "Pipeline stages made of a context-parallel group run on one host "
                f"(got --nnodes {cfg.nnodes})."
            )
        if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
            raise NotImplementedError(
                "Pipeline stages made of a context-parallel group support only a "
                "bf16 KV cache (--kv-cache-dtype auto, bf16 or bfloat16): with an "
                "fp8 KV cache, Qwen3 served wrong tokens that changed from run to "
                f"run. Got --kv-cache-dtype {cfg.kv_cache_dtype}."
            )
        if cfg.kv_cache_dtype == "auto":
            logger.info(
                "Pipeline stages made of a context-parallel group run with "
                "--kv-cache-dtype bfloat16."
            )
            declare_resolution(
                server_args, "tpu.apply_server_args_defaults", kv_cache_dtype="bfloat16"
            )
    # PD prefill only exports the target's hidden states for the decode node;
    # the draft loop itself never runs here, so the stage relay stays spec-free.
    if cfg.speculative_algorithm is not None and cfg.disaggregation_mode != "prefill":
        raise NotImplementedError(
            "Speculative decoding "
            f"(--speculative-algorithm {cfg.speculative_algorithm}) "
            f"is not supported with pipeline parallelism on TPU (--pp-size {pp}) "
            "outside --disaggregation-mode prefill."
        )
    if cfg.enable_dynamic_chunking:
        raise NotImplementedError(
            "--enable-dynamic-chunking is not supported with pipeline "
            f"parallelism on TPU (--pp-size {pp}): its chunk-latency profiling "
            "relies on a device synchronize that does not wait for TPU "
            "execution."
        )
    if not cfg.enable_torch_compile:
        raise NotImplementedError(
            "Pipeline parallelism on TPU requires --enable-torch-compile "
            f"(--pp-size {pp}): only the compiled forward trims the received "
            "activations to the batch's padded token count."
        )


def _validate_pd_queue_limit(
    *, disaggregation_mode: str, max_queued_requests: int | None
) -> None:
    """Fail the server when a queue length limit is set and PD is enabled."""
    if disaggregation_mode == "null" or max_queued_requests is None:
        return
    raise ValueError(
        "--max-queued-requests is not supported with --disaggregation-mode "
        f"{disaggregation_mode}: the prefill and the decode admit requests "
        "independently, so a queue cap on one side cannot be enforced "
        "consistently (a decode-side refusal would discard a finished "
        "prefill). Remove the flag and shed load at the router."
    )


def _validate_raiden_optimistic_prefill(
    *,
    disaggregation_mode: str,
    transfer_backend: str,
    optimistic_prefill_attempts: int,
) -> None:
    from sglang_tpu.disaggregation import is_tpu_sync_transfer_backend

    if (
        disaggregation_mode == "null"
        or not is_tpu_sync_transfer_backend(transfer_backend)
        or optimistic_prefill_attempts == 0
    ):
        return
    raise ValueError(
        "--optimistic-prefill-attempts must be 0 with "
        "--disaggregation-transfer-backend tpu-sync "
        f"(got {optimistic_prefill_attempts}). A tpu-sync prefill must not compute "
        "a request before its decode has reserved the KV pages for it. "
        "Optimistic prefill computes it earlier and parks its KV, which under "
        "load fills the prefill pool with requests the decodes have no pages "
        "for and deadlocks prefill and decode."
    )


def _validate_kv_checksum(enable_kv_checksum: bool) -> None:
    if not enable_kv_checksum:
        return
    raise ValueError(
        "--disaggregation-enable-kv-checksum is not supported on TPU: the KV "
        "checksum has only a CUDA implementation. On TPU the server would pass "
        "its health checks and then fail every rank on the first real request. "
        "Remove the flag from both the prefill and the decode engines."
    )


def _apply_page_size_default(server_args) -> None:
    """Resolve ``page_size`` against the attention backend's declared floor.

    A backend whose kernel cannot address small pages -- the SEQ_ALONG_LANE
    path tiles the page axis onto lanes and needs a multiple of the 128-lane
    width -- must not silently receive the generic default, or it fails deep
    inside the Pallas trace with a shape error that reads like a kernel bug.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    # The backend may be a declaration (record left pristine); read it back through the stash.
    cfg = resolving_view(server_args)
    spec = _rpa_kernel_spec(cfg.attention_backend)
    floor = spec.min_page_size if spec is not None else None
    if cfg.page_size is None:
        default = max(_DEFAULT_PAGE_SIZE, floor or 0)
        declare_resolution(
            server_args, "tpu.apply_server_args_defaults", page_size=default
        )
        return
    if floor is not None and cfg.page_size < floor:
        raise ValueError(
            f"--attention-backend {cfg.attention_backend} needs "
            f"--page-size >= {floor}, got {cfg.page_size}."
        )


def _apply_kv_cache_dtype_default(server_args) -> None:
    """Default the KV cache to fp8 for the Pallas RPA/DSA backends.

    Those kernels dequantize KV on read, and at the head counts TPU serving
    runs (tensor parallel leaves one KV head per rank) fp8 halves KV bytes per
    token. That doubles the context or the batch that fits in HBM, which is the
    binding constraint at long context -- decode there is bound by streaming
    KV, not by arithmetic. "auto" (model dtype) is the generic SGLang default
    and gives up both.

    Only those backends: ``pallas_tpu_mla`` accepts fp8 KV but stays opt-in
    until its accuracy is validated, and ``pallas_tpu_flash`` has no
    dequantization scale, so defaulting it to fp8 silently degrades it.
    """
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        resolving_view,
    )

    # Same as above: the RPA default backend is a declaration, not a field.
    cfg = resolving_view(server_args)
    if cfg.kv_cache_dtype != "auto":
        return
    if (
        _rpa_kernel_spec(cfg.attention_backend) is None
        and cfg.attention_backend != "pallas_tpu_mla_sparse"
    ):
        return
    declare_resolution(
        server_args, "tpu.apply_server_args_defaults", kv_cache_dtype="fp8_e4m3"
    )


def _resolve_unified_kv_pool(server_args) -> None:
    """Resolve ``--enable-unified-memory`` on TPU without enabling CUDA unified memory."""
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
    from sglang_tpu.unified_kv_pool import UNIFIED_KV_POOL_RESOLUTION_SOURCE

    if not resolving_view(server_args).enable_unified_memory:
        return
    declare_resolution(
        server_args,
        UNIFIED_KV_POOL_RESOLUTION_SOURCE,
        enable_unified_memory=False,
    )


def _load_hf_config(cfg):
    """The model's HF config, or None when it cannot be loaded here."""
    from sglang.srt.hf_transformers.config import get_config

    try:
        return get_config(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.revision,
            model_override_args=json.loads(cfg.json_model_override_args or "{}"),
        )
    except Exception:
        # A model that cannot be loaded here fails later with its real error.
        return None


def _validate_dsa(server_args, hf_config) -> None:
    """Reject the sparse-attention (DSA) setups that TPU cannot serve correctly."""
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if hf_config is None:
        return
    cfg = resolving_view(server_args)
    _validate_mtp_index_share(cfg, hf_config)
    if not is_deepseek_dsa(hf_config):
        return
    if cfg.attention_backend != "pallas_tpu_mla_sparse":
        raise ValueError(
            "Sparse attention (DSA) on TPU needs --attention-backend "
            f"pallas_tpu_mla_sparse, got {cfg.attention_backend!r}."
        )
    # With these two settings the GPU indexer always keeps the first
    # index_init_tokens and the last index_local_tokens positions. The TPU
    # top-k kernel cannot do that yet, and ignoring them would change the
    # selection without any error.
    # TODO(sglang-torchtpu#1072): support them on TPU.
    init_tokens = getattr(hf_config, "index_init_tokens", 0)
    local_tokens = getattr(hf_config, "index_local_tokens", 0)
    if init_tokens or local_tokens:
        raise ValueError(
            "DSA on TPU does not support index_init_tokens or index_local_tokens "
            f"yet; the checkpoint sets them to {init_tokens} and {local_tokens}."
        )
    _validate_kpool_raw_ring(cfg)


def _validate_kpool_raw_ring(cfg) -> None:
    """The pooled indexer's raw ring (SGLANG_TPU_DSA_KPOOL_RAW_RING) keeps raw
    rows by request slot, not by page, so nothing that moves pages can carry an
    open pool's raw rows, and an unchunked prefill would overrun the ring."""
    from sglang_tpu.disaggregation import is_tpu_sync_transfer_backend
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSA_KPOOL_RAW_RING.get():
        return
    # The Raiden pool transfer lands a decode request's open pool in its ring
    # (pool_spans.last_page_spans); other transfers move pages only.
    if cfg.disaggregation_mode != "null" and not (
        cfg.disaggregation_mode == "decode"
        and is_tpu_sync_transfer_backend(cfg.disaggregation_transfer_backend)
        and tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get()
    ):
        raise ValueError(
            "SGLANG_TPU_DSA_KPOOL_RAW_RING does not support --disaggregation-mode "
            f"{cfg.disaggregation_mode!r} except a decode with "
            "SGLANG_RAIDEN_PIPELINE_TRANSFER: a P/D transfer moves pages, and "
            "the ring's raw rows are not paged."
        )
    if cfg.enable_prefill_cp:
        raise ValueError(
            "SGLANG_TPU_DSA_KPOOL_RAW_RING does not support --enable-prefill-cp."
        )
    if cfg.chunked_prefill_size is None or cfg.chunked_prefill_size <= 0:
        raise ValueError(
            "SGLANG_TPU_DSA_KPOOL_RAW_RING needs chunked prefill: the ring is sized "
            "for one chunk per request per step."
        )


def _validate_mtp_index_share(cfg, hf_config) -> None:
    """Reject the MTP index-sharing setups no TPU spec worker serves."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    # The raw flag: platform defaults run before NEXTN resolves to EAGLE.
    if cfg.speculative_algorithm not in ("EAGLE", "NEXTN"):
        return
    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return
    opt_out = (
        "or keep a per-step indexer with --json-model-override-args "
        "index_share_for_mtp_iteration=false"
    )
    if not is_deepseek_dsa(hf_config):
        raise ValueError(
            f"TPU shares the MTP draft's indexer top-k for DSA models only; {opt_out}."
        )


def _register_attention_backends() -> None:
    """Add the attention backends that only this package knows to the registry."""
    from sglang.srt.layers.attention.attention_registry import (
        register_attention_backend,
        register_draft_attention_backend,
    )
    from sglang_tpu.attention_pallas_rpa_base import (
        TpuPallasRpaMultiStepDraftBackend,
    )

    @register_draft_attention_backend("pallas_tpu_rpa_v3")
    def create_pallas_tpu_rpa_v3_draft_backend(runner, topk, speculative_num_steps):
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend

        return TpuPallasRpaMultiStepDraftBackend(
            runner, topk, speculative_num_steps, TpuPallasRpaV3AttnBackend
        )

    @register_draft_attention_backend("pallas_tpu_rpa_batched")
    def create_pallas_tpu_rpa_batched_draft_backend(
        runner, topk, speculative_num_steps
    ):
        from sglang_tpu.attention_pallas_rpa_batched import (
            TpuPallasRpaBatchedAttnBackend,
        )

        return TpuPallasRpaMultiStepDraftBackend(
            runner, topk, speculative_num_steps, TpuPallasRpaBatchedAttnBackend
        )

    @register_draft_attention_backend("pallas_tpu_mla")
    def create_pallas_tpu_mla_draft_backend(runner, topk, speculative_num_steps):
        from sglang_tpu.attention_pallas_mla import TpuPallasMlaAttnBackend

        return TpuPallasRpaMultiStepDraftBackend(
            runner, topk, speculative_num_steps, TpuPallasMlaAttnBackend
        )

    @register_draft_attention_backend("pallas_tpu_mla_sparse")
    def create_pallas_tpu_mla_sparse_draft_backend(runner, topk, speculative_num_steps):
        from sglang_tpu.attention_pallas_mla_sparse import (
            TpuPallasSparseMlaAttnBackend,
        )

        return TpuPallasRpaMultiStepDraftBackend(
            runner, topk, speculative_num_steps, TpuPallasSparseMlaAttnBackend
        )

    @register_attention_backend("pallas_tpu_flash")
    def create_pallas_tpu_flash_backend(runner):
        from sglang_tpu.attention_pallas import TpuPallasAttnBackend

        return TpuPallasAttnBackend(runner)

    @register_attention_backend("pallas_tpu_rpa_v3")
    def create_pallas_tpu_rpa_v3_backend(runner):
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend

        return TpuPallasRpaV3AttnBackend(runner)

    @register_attention_backend("pallas_tpu_rpa_batched")
    def create_pallas_tpu_rpa_batched_backend(runner):
        from sglang_tpu.attention_pallas_rpa_batched import (
            TpuPallasRpaBatchedAttnBackend,
        )

        return TpuPallasRpaBatchedAttnBackend(runner)

    @register_attention_backend("pallas_tpu_mla")
    def create_pallas_tpu_mla_backend(runner):
        from sglang_tpu.attention_pallas_mla import TpuPallasMlaAttnBackend

        return TpuPallasMlaAttnBackend(runner)

    @register_attention_backend("pallas_tpu_mla_sparse")
    def create_pallas_tpu_mla_sparse_backend(runner):
        from sglang_tpu.attention_pallas_mla_sparse import (
            TpuPallasSparseMlaAttnBackend,
        )

        return TpuPallasSparseMlaAttnBackend(runner)

    @register_attention_backend("dsv4")
    def create_tpu_dsv4_backend(runner):
        from sglang_tpu.models.deepseek_v41.memory_pool import uses_dsv41_pool

        if uses_dsv41_pool(runner.model_config.compress_ratios):
            from sglang_tpu.models.deepseek_v41.attention_backend import (
                DSV41TPUAttnBackend,
            )

            return DSV41TPUAttnBackend(runner)
        from sglang_tpu.dsv4 import DSV4TPUAttnBackend

        return DSV4TPUAttnBackend(runner)

    @register_attention_backend("flywheel")
    def create_flywheel_backend(runner):
        if runner.use_mla_backend:
            from sglang_tpu.attention_flywheel import check_flywheel_model
            from sglang_tpu.attention_flywheel_mla import TpuFlywheelMlaAttnBackend

            check_flywheel_model(runner)
            return TpuFlywheelMlaAttnBackend(runner)

        from sglang_tpu.attention_flywheel import TpuFlywheelAttnBackend

        return TpuFlywheelAttnBackend(runner)

    # Vision: the "tpu" backend is the segment-id flash op, or block-skipping
    # splash when opted in.
    from sglang.srt.layers.attention.vision import register_vision_attention_backend
    from sglang_tpu.attention.vision import VisionTpuAttention
    from sglang_tpu.envs import envs as tpu_envs

    vision_attention_cls = VisionTpuAttention
    if tpu_envs.SGLANG_TPU_ENABLE_VISION_SPLASH_ATTENTION.get():
        from sglang_tpu.attention.vision_splash import VisionTpuSplashAttention

        vision_attention_cls = VisionTpuSplashAttention
    register_vision_attention_backend("tpu", vision_attention_cls)

    # Linear attention: the Pallas GDN and KDA backends replace core's classes
    # (keyed by their qualified names) for hybrid GDN and KDA models.
    from sglang.srt.layers.attention.attention_registry import (
        register_oot_linear_attention_backend,
    )

    def create_tpu_gdn_backend(runner):
        from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend

        return TpuGDNAttnBackend(runner)

    def create_tpu_kda_backend(runner):
        from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend

        return TpuKDAAttnBackend(runner)

    register_oot_linear_attention_backend(
        "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend",
        create_tpu_gdn_backend,
        "tpu",
    )
    register_oot_linear_attention_backend(
        "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend",
        create_tpu_kda_backend,
        "tpu",
    )


def _register_models() -> None:
    """Register this package's models over core's same-named ones (e.g. Muse Spark)."""
    from sglang.srt.models.registry import ModelRegistry, import_model_classes

    # Same precedence as SGLANG_EXTERNAL_MODEL_PACKAGE: wins the resolve fast path
    # and the default-catalog merge, without importing the core catalog.
    ModelRegistry.models.update(import_model_classes("sglang_tpu.models", strict=True))


def _resolve_num_hidden_layers(server_args) -> int:
    """Layer count from the model's HF config (lru-cached load), 0 when
    unresolvable — an unloadable model fails later with its real error, and
    the prefetch containment stays off rather than guessing."""
    try:
        from sglang.srt.hf_transformers.config import get_config

        hf_config = get_config(
            server_args.model_path,
            trust_remote_code=server_args.trust_remote_code,
            revision=server_args.revision,
        )
        return int(getattr(hf_config, "num_hidden_layers", 0))
    except Exception:
        return 0


# The attention backend TPU decode context parallelism defaults to, and the
# backends that implement it (the sparse MLA one for DSA models).
_DCP_ATTENTION_BACKEND = "pallas_tpu_rpa_batched"
_DCP_SPARSE_MLA_BACKEND = "pallas_tpu_mla_sparse"
_DCP_ATTENTION_BACKENDS = (_DCP_ATTENTION_BACKEND, _DCP_SPARSE_MLA_BACKEND)

# The chunk handle_gpu_memory_settings declares later for an unset
# --chunked-prefill-size on TPU, whose device memory capacity it does not know.
_UNSET_CHUNKED_PREFILL_SIZE = 4096


def _dcp_hicache_supported(cfg) -> bool:
    """HiCache under DCP: TpuDMAHostKVPool pages the sparse MLA target per
    widened page and an unsharded MTP draft per dcp_size token pages."""
    return getattr(cfg, "attention_backend", None) == _DCP_SPARSE_MLA_BACKEND


def _validate_decode_context_parallel(server_args) -> None:
    """Refuse the server-arg combinations TPU decode context parallelism does
    not implement.

    DCP shards each request's KV by absolute token position across a slice of
    the TP group and merges the per-rank partial attention by log-sum-exp. It
    runs on the batched RPA backend with a host-resident ``req_to_token`` and a
    KV cache no other component reads -- every other attention backend,
    parallelism mode and KV consumer is refused.
    """
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.environ import envs

    cfg = resolving_view(server_args)
    dcp_size = cfg.dcp_size
    if dcp_size <= 1:
        return

    if cfg.attention_backend not in _DCP_ATTENTION_BACKENDS:
        raise ValueError(
            "--decode-context-parallel-size > 1 on TPU requires "
            f"--attention-backend {' or '.join(_DCP_ATTENTION_BACKENDS)}, got "
            f"{cfg.attention_backend!r}."
        )
    if cfg.attention_backend == _DCP_SPARSE_MLA_BACKEND:
        _validate_sparse_mla_decode_context_parallel(cfg)
    if cfg.tp_size % dcp_size != 0:
        raise ValueError(
            f"--tensor-parallel-size ({cfg.tp_size}) must be divisible by "
            f"--decode-context-parallel-size ({dcp_size})."
        )
    if cfg.pp_size > 1:
        raise ValueError(
            "--pipeline-parallel-size > 1 is not supported with "
            f"--decode-context-parallel-size > 1 on TPU (got pp_size={cfg.pp_size})."
        )
    if cfg.speculative_algorithm is not None:
        _validate_speculative_decode_context_parallel(cfg)
    if cfg.attn_dp_size > 1:
        raise ValueError(
            "DP attention (--attn-dp-size > 1) is not supported with "
            "--decode-context-parallel-size > 1 on TPU."
        )
    # Ring-mode prefill context parallelism is the one prefill-CP configuration
    # that runs with DCP: it stripes the KV cache the same way and decodes on
    # this path (see _validate_prefill_context_parallel_ring).
    # _validate_prefill_context_parallel ran first: in ring mode prefill CP is
    # on and --dcp-size == --attn-cp-size.
    pcp_ring = TpuSRTPlatform.pcp_ring_enabled()
    if cfg.attn_cp_size > 1 and not pcp_ring:
        raise ValueError(
            "--attention-context-parallel-size > 1 is not supported with "
            "--decode-context-parallel-size > 1 on TPU (got "
            f"attn_cp_size={cfg.attn_cp_size}), except as ring-mode prefill "
            "context parallelism (SGLANG_TPU_PCP_MODE=ring with --dcp-size == "
            "--attn-cp-size)."
        )
    if cfg.enable_prefill_cp and not pcp_ring:
        raise ValueError(
            "--enable-prefill-cp is not supported with "
            "--decode-context-parallel-size > 1 on TPU, except as ring-mode "
            "prefill context parallelism (SGLANG_TPU_PCP_MODE=ring with "
            "--dcp-size == --attn-cp-size)."
        )
    if cfg.disaggregation_mode != "null":
        from sglang_tpu.envs import envs as tpu_envs

        sharded_index_pd = (
            cfg.disaggregation_mode == "decode"
            and cfg.attention_backend == _DCP_SPARSE_MLA_BACKEND
            and cfg.disaggregation_transfer_backend == "raiden"
            and tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get()
            and tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.get()
        )
        if not sharded_index_pd:
            raise ValueError(
                "--disaggregation-mode with --decode-context-parallel-size > 1 "
                "on TPU requires --disaggregation-mode decode, "
                f"--attention-backend {_DCP_SPARSE_MLA_BACKEND}, "
                "--disaggregation-transfer-backend raiden, "
                "SGLANG_RAIDEN_PIPELINE_TRANSFER=1, and "
                "SGLANG_TPU_DCP_SHARDED_INDEX=1 "
                f"(got mode={cfg.disaggregation_mode!r}, "
                f"backend={cfg.attention_backend!r}, "
                f"transfer={cfg.disaggregation_transfer_backend!r})."
            )
        if cfg.speculative_algorithm:
            from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

            algo = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
            if algo.is_dflash():
                raise ValueError(
                    "--disaggregation-mode decode with "
                    "--decode-context-parallel-size > 1 does not support DFLASH on "
                    "TPU: DFLASH keeps an unsharded draft KV pool whose block count "
                    "differs from the DCP-sharded target pool."
                )
            if not tpu_envs.SGLANG_TPU_DCP_SHARD_DRAFT.get():
                raise ValueError(
                    "--disaggregation-mode decode with "
                    "--decode-context-parallel-size > 1 and speculative decoding on "
                    "TPU requires SGLANG_TPU_DCP_SHARD_DRAFT=1 so target and draft "
                    "KV pools share the same widened block layout."
                )
    if cfg.enable_hierarchical_cache and not _dcp_hicache_supported(cfg):
        raise ValueError(
            "--enable-hierarchical-cache with --decode-context-parallel-size > 1 "
            f"on TPU needs --attention-backend {_DCP_SPARSE_MLA_BACKEND}, got "
            f"{getattr(cfg, 'attention_backend', None)!r}."
        )
    if cfg.dcp_comm_backend != "ag_rs":
        raise ValueError(
            "--dcp-comm-backend must be 'ag_rs' with "
            "--decode-context-parallel-size > 1 on TPU: the merge gathers the "
            "LSEs and sums the outputs with zero-padded all-reduces, got "
            f"{cfg.dcp_comm_backend!r}."
        )
    if not cfg.enable_torch_compile:
        raise ValueError(
            "--enable-torch-compile is required with "
            "--decode-context-parallel-size > 1 on TPU."
        )
    allowed_tracers = (
        ("dynamo", "direct")
        if cfg.attention_backend == _DCP_SPARSE_MLA_BACKEND
        else ("dynamo",)
    )
    if cfg.tpu_compile_tracer not in allowed_tracers:
        raise ValueError(
            "--tpu-compile-tracer must be "
            f"{' or '.join(repr(t) for t in allowed_tracers)} with "
            "--decode-context-parallel-size > 1 on TPU "
            f"(backend={cfg.attention_backend!r}, got {cfg.tpu_compile_tracer!r})."
        )
    if not envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.get():
        raise ValueError(
            "SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=0 is not supported with "
            "--decode-context-parallel-size > 1 on TPU: the DCP attention "
            "metadata is built from a host-resident req_to_token."
        )
    if cfg.kv_cache_dtype not in (
        "auto",
        "bf16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ):
        raise ValueError(
            "--decode-context-parallel-size > 1 on TPU supports only a bf16 or fp8 "
            f"KV cache (--kv-cache-dtype bfloat16, fp8_e4m3, or fp8_e5m2), got --kv-cache-dtype {cfg.kv_cache_dtype}."
        )
    chunk = cfg.chunked_prefill_size
    if chunk is None:
        chunk = _UNSET_CHUNKED_PREFILL_SIZE
    if 0 < chunk < cfg.page_size * dcp_size:
        raise ValueError(
            f"--chunked-prefill-size ({chunk}) must be at least --page-size x "
            f"--decode-context-parallel-size ({cfg.page_size} x {dcp_size} = "
            f"{cfg.page_size * dcp_size}) on TPU: the DCP allocator hands out "
            "pages of that many tokens and the scheduler cuts prefill chunks at "
            "page boundaries, so a smaller chunk is never scheduled."
        )
    # TODO(yinlin09): lift once DCP4/DCP8 pass the e2e gate on the pinned stack;
    # DCP8 served on torch_tpu 0.1.1.dev20260914 with libtpu 0.0.47.
    if dcp_size > 8:
        raise ValueError(
            "--decode-context-parallel-size must be 1, 2, 4 or 8 on TPU, got "
            f"{dcp_size}: with more ranks the forward stalls in warmup with the "
            "SparseCore gather offloads off and returns wrong first tokens with "
            "them on."
        )


def _validate_sparse_mla_decode_context_parallel(cfg) -> None:
    """The sparse MLA backend's DCP path (attention_pallas_mla_sparse_dcp)
    stripes the latent cache by page and keeps the indexer replicated (or
    striped too, with SGLANG_TPU_DCP_SHARDED_INDEX); refuse what it does not
    implement on top of the checks shared with batched RPA."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_GLM_FLASH_MEGAKERNEL.get():
        raise ValueError(
            "SGLANG_TPU_GLM_FLASH_MEGAKERNEL is not supported with "
            "--decode-context-parallel-size > 1: the decode megakernel reads an "
            "unsharded latent cache."
        )
    if tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.get():
        raise ValueError(
            "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT is not supported with "
            "--decode-context-parallel-size > 1: each rank holds a different "
            "stripe of the latent cache."
        )
    if cfg.enable_mixed_chunk:
        raise ValueError(
            "--enable-mixed-chunk is not supported with "
            "--decode-context-parallel-size > 1 and pallas_tpu_mla_sparse."
        )
    if cfg.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
        raise ValueError(
            "pallas_tpu_mla_sparse needs --kv-cache-dtype fp8_e4m3 with "
            f"--decode-context-parallel-size > 1, got {cfg.kv_cache_dtype!r}."
        )


def _validate_speculative_decode_context_parallel(cfg) -> None:
    """Speculative decoding under DCP: DFLASH and NEXTN/EAGLE (MTP) on the
    experimental spec worker over the sparse MLA backend, behind
    SGLANG_TPU_DCP_SPEC_VERIFY. Target verify runs on the sparse MLA DCP
    forward; the draft runs without DCP."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        cfg.attention_backend == _DCP_SPARSE_MLA_BACKEND
        and cfg.speculative_algorithm in ("DFLASH", "NEXTN", "EAGLE")
        and tpu_envs.SGLANG_TPU_DCP_SPEC_VERIFY.get()
    ):
        return
    raise ValueError(
        "--speculative-algorithm is not supported with "
        "--decode-context-parallel-size > 1 on TPU (got "
        f"{cfg.speculative_algorithm!r}), except DFLASH / NEXTN / EAGLE on "
        f"--attention-backend {_DCP_SPARSE_MLA_BACKEND} with "
        "SGLANG_TPU_DCP_SPEC_VERIFY=1."
    )


class TpuSRTPlatform(SRTPlatform):
    """SGLang SRT platform for Google Cloud TPUs via torch_tpu."""

    _enum = PlatformEnum.TPU
    device_name: str = "tpu"
    device_type: str = "tpu"

    supported_quantization: list[str] = []
    # The upstream fields (Triton, graph capture, HiCache kernels, PyNccl) stay False.
    capabilities = PlatformCapabilities(
        uniform_dp_padding=True,
        rank_uniform_graphs=True,
        device_p2p=False,
        all_reduce_via_registered_op=True,
        # Every maybe_compile site was @torch.compile(dynamic=True,
        # disable=... _is_tpu): torch_tpu has no dynamic-shape compile, and
        # inside a compiled model graph a helper is traced inline anyway.
        eager_helpers=True,
    )

    def get_traced_rank(
        self, rank: int, *, group_size: int | None = None
    ) -> torch.Tensor | None:
        return traced_rank(rank, group_size=group_size)

    def slice_tensor_for_rank(
        self, tensor: torch.Tensor, dim: int, parts: int, rank: int
    ) -> torch.Tensor:
        return rank_slice(tensor, dim, parts, rank)

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def may_reassign_node_rank(self, server_args: ServerArgs) -> bool:
        if server_args.nnodes <= 1:
            return False
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang_tpu.node_normalization import rewrites_host_order

        return rewrites_host_order(resolving_view(server_args))

    # Launch hooks: each keeps the resolved --device gate core applied before
    # the seam, so a launch whose device is not "tpu" gets the core defaults.

    def prepare_launch(self, server_args: ServerArgs) -> None:
        if _resolving_view(server_args).device != "tpu":
            return super().prepare_launch(server_args)
        from sglang_tpu.node_normalization import prepare_tpu_environment

        prepare_tpu_environment(server_args)

    def get_follower_serving_context(
        self, server_args: ServerArgs, *, reserved_metrics_socket=None
    ) -> AbstractContextManager[bool]:
        if _launch_device().device != "tpu":
            return super().get_follower_serving_context(
                server_args, reserved_metrics_socket=reserved_metrics_socket
            )
        from sglang_tpu.leader_forwarding import forward_normalized_leader

        return forward_normalized_leader(
            server_args, reserved_metrics_socket=reserved_metrics_socket
        )

    def get_ray_device_key(self) -> str:
        if _launch_device().device != "tpu":
            return super().get_ray_device_key()
        # Ray advertises TPU hosts as the custom resource "TPU" (and 0 GPU).
        return "TPU"

    def get_ray_actor_options(self, server_args: ServerArgs) -> dict[str, Any]:
        if _launch_device().device != "tpu":
            return super().get_ray_actor_options(server_args)
        from sglang_tpu.ray_utils import tpu_actor_runtime_env

        return tpu_actor_runtime_env(server_args)

    def prepare_ray_launch(
        self, server_args: ServerArgs, *, nnodes: int
    ) -> tuple[ServerArgs, int]:
        device = _launch_device()
        if not (device.use_ray and device.device == "tpu"):
            return super().prepare_ray_launch(server_args, nnodes=nnodes)
        from sglang_tpu.ray_utils import prepare_tpu_ray_launch

        return prepare_tpu_ray_launch(server_args, nnodes)

    def get_ray_bundle_order(
        self, placement_group, nnodes: int
    ) -> Optional[tuple[list[int], str]]:
        device = _launch_device()
        if not (device.use_ray and device.device == "tpu" and nnodes > 1):
            return super().get_ray_bundle_order(placement_group, nnodes)
        # Slicebuilder endpoints and MASTER_ADDR follow physical TPU_WORKER_ID
        # order, which Ray bundle indices do not; probe and order by it.
        from sglang_tpu.ray_utils import order_tpu_bundles_by_worker_id

        return order_tpu_bundles_by_worker_id(placement_group, nnodes)

    def apply_server_args_defaults(self, server_args: ServerArgs) -> None:
        # Pre-publish resolution declares rather than writes, so every read below goes
        # through the live declaration view, this hook's own declarations included.
        from sglang.srt.arg_groups.overrides import (
            declare_resolution,
            resolving_view,
        )
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            with_phase,
        )
        from sglang_tpu.hooks.dsv4 import register_tpu_dsv4_resolution_hooks
        from sglang_tpu.kimi_k3 import static_fp8_parts
        from sglang_tpu.moe.fused_ep import check_fused_ep_env
        from sglang_tpu.patches import _prepare_tpu_env
        from sglang_tpu.qsa_dense import apply_dense_qsa_policy

        register_tpu_dsv4_resolution_hooks()

        # Fail on a mistyped SGLANG_TPU_K3_STATIC_FP8 now, not after the
        # weights have loaded (its binder runs post-load).
        _pin_moe_gather_permute_for_static_fp8(static_fp8_parts())
        check_fused_ep_env()
        cfg = resolving_view(server_args)
        if cfg.enable_page_major_kv_layout:
            raise ValueError(
                "--enable-page-major-kv-layout is a CUDA-only layout flag and is "
                "not supported on TPU."
            )
        shared_slice.validate_multi_engine_launch(cfg)
        if cfg.pp_size > 1:
            _validate_pipeline_parallel_args(server_args)
        _resolve_tpu_disagg_transfer_backend(server_args)
        _validate_raiden_optimistic_prefill(
            disaggregation_mode=cfg.disaggregation_mode,
            transfer_backend=cfg.disaggregation_transfer_backend,
            optimistic_prefill_attempts=cfg.optimistic_prefill_attempts,
        )
        _validate_pd_queue_limit(
            disaggregation_mode=cfg.disaggregation_mode,
            max_queued_requests=cfg.max_queued_requests,
        )
        _validate_kv_checksum(cfg.disaggregation_enable_kv_checksum)

        # Under Ray the slicebuilder/topology env is built per-rank after the
        # cluster's real node IPs are discovered (multihost: per-actor from Ray
        # IPs in _prepare_tpu_env; single-host: seeded once in
        # RayEngine._launch_scheduler_processes). Building it here -- in the
        # orchestrator, before discovery -- would emit a bogus single-host
        # (localhost) env that never applies to the actual ranks. Still apply
        # the libtpu/env overrides now so actors inherit them before importing
        # torch_tpu.
        # One device per scheduler process across all pipeline stages.
        if cfg.dp_size > 1:
            dp_replicas.validate_dp_replicas(cfg)
            dp_replicas.prepare_host_session(
                cfg.dp_size,
                cfg.tp_size,
                cfg.dist_init_addr if cfg.nnodes > 1 else None,
                cfg.pp_size,
            )
        _prepare_tpu_env(
            cfg.dp_size * cfg.tp_size * cfg.pp_size,
            setup_slicebuilder=not cfg.use_ray,
        )

        from sglang_tpu.env_override import (
            apply_decode_cp_sparse_core_override,
            apply_prefill_cp_sparse_core_override,
            apply_small_kv_pool_vmem_prefetch_override,
        )

        apply_small_kv_pool_vmem_prefetch_override(
            max_total_tokens=cfg.max_total_tokens,
            num_hidden_layers=_resolve_num_hidden_layers(cfg),
        )
        apply_decode_cp_sparse_core_override(
            dcp_size=cfg.dcp_size,
            use_spmd_compile=bool(getattr(cfg, "use_spmd_compile", False)),
        )

        if cfg.dtype is None or cfg.dtype == "auto":
            declare_resolution(
                server_args, "tpu.apply_server_args_defaults", dtype="bfloat16"
            )

        _validate_prefill_context_parallel(server_args)
        apply_prefill_cp_sparse_core_override(attn_cp_size=cfg.attn_cp_size)
        hf_config = _load_hf_config(cfg)
        # Before the default backend below, so the error names what was passed.
        _validate_dsa(server_args, hf_config)
        if hf_config is not None:
            # Before the KV dtype default below: it pins bf16 for its models.
            apply_dense_qsa_policy(server_args, hf_config)

        # Decode context parallelism runs on one backend only, so an unset
        # backend resolves to it instead of the platform default.
        if cfg.attention_backend is None and cfg.dcp_size > 1:
            declare_resolution(
                server_args,
                "tpu.apply_server_args_defaults",
                attention_backend=_DCP_ATTENTION_BACKEND,
            )
        # Decode context parallelism supports only a bf16 KV cache, so an unset
        # KV dtype resolves to it instead of the RPA backends' fp8 default.
        # Ring-mode prefill CP keeps the RPA backends' fp8 default: its chunk
        # K/V are gathered in bf16 and quantized afterwards, as in gather mode.
        if (
            cfg.dcp_size > 1
            and cfg.kv_cache_dtype == "auto"
            and not TpuSRTPlatform.pcp_ring_enabled()
        ):
            declare_resolution(
                server_args,
                "tpu.apply_server_args_defaults",
                kv_cache_dtype="bfloat16",
            )
        if cfg.attention_backend is None:
            declare_resolution(
                server_args,
                "tpu.apply_server_args_defaults",
                attention_backend=self.get_default_attention_backend(),
            )

        if cfg.sampling_backend is None:
            declare_resolution(
                server_args,
                "tpu.apply_server_args_defaults",
                sampling_backend="tpu",
            )

        # Graph configuration is resolved before platform defaults. Updating the
        # legacy flag alone cannot disable the already-resolved phase runners.
        graph_config = cfg.cuda_graph_config
        for phase in Phase.ALL:
            graph_config = with_phase(graph_config, phase, backend=Backend.DISABLED)
        declare_resolution(
            server_args,
            "tpu.apply_server_args_defaults",
            disable_cuda_graph=True,
            cuda_graph_config=graph_config,
        )
        # ``enable_torch_compile`` is honored on TPU and wired up by
        # ``TpuGraphRunner`` (see ``ModelRunner.init_device_graphs``). Off by
        # default (the SGLang-wide default); opt in with ``--enable-torch-compile``.
        # TPU runs SGLang's regular event-based overlap scheduling, minus the
        # CUDA-style forward/copy/schedule streams: torch_tpu serialises on a
        # single PJRT queue so cross-stream ordering is a no-op (see
        # ``Scheduler.init_overlap``'s ``use_overlap_streams``). Overlap comes
        # from PJRT's async dispatch and a scoped ``torch.tpu.Event`` D2H fence.
        # Leave it enabled by default; users can opt out via
        # ``--disable-overlap-schedule``.

        if cfg.mem_fraction_static is None:
            declare_resolution(
                server_args, "tpu.apply_server_args_defaults", mem_fraction_static=0.40
            )

        # Resolve --hicache-io-backend before pinning req_to_token on host so
        # defaulted or aliased TPU HiCache configs still pin it.
        _resolve_tpu_hicache_io_backend(server_args)
        # A TPU DMA backend's load-back keeps the reloaded prefix's slot indices
        # on CPU (TpuDMAHiCacheController.load), so req_to_token must stay
        # host-resident: a device-resident req_to_token would put the other
        # nodes' prefix indices on device and mix devices in the prefix cat. Pin
        # SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=1 for every engine.
        if is_tpu_dma_hicache_backend(cfg.hicache_io_backend):
            _pin_req_to_token_on_host(f"--hicache-io-backend {cfg.hicache_io_backend}")

        # There is no CUDA coredump on TPU: on a crash the handler would trigger
        # a no-op dump, then sleep SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS
        # (60 s) with the dead server still up. An explicit setting still wins.
        os.environ.setdefault("SGLANG_CUDA_COREDUMP_BEFORE_CRASH", "0")

        # The default TPU backend (Pallas RPA v3) expects a paged KV cache where
        # page_size is the HBM<->VMEM DMA chunk and the fused KV buffer's page
        # axis. SGLang's global page_size=1 default is valid for token-granular
        # GPU kernels, but is inefficient here: it makes page_indices
        # token-granular and turns KV fetches into many tiny DMAs.
        # Builtin TPU speculative decoding supports linear EAGLE/MTP and DFLASH.
        # Registered algorithms own their validation and backend integration.
        spec_algo = cfg.speculative_algorithm
        if spec_algo is not None:
            if spec_algo in ("EAGLE", "EAGLE3", "NEXTN", "DFLASH", "DSPARK"):
                from sglang_tpu.experimental import experimental_spec_enabled

                experimental_spec_enabled()
            if spec_algo in ("EAGLE", "EAGLE3", "NEXTN"):
                if cfg.speculative_use_rejection_sampling:
                    raise NotImplementedError(
                        "EAGLE-family rejection sampling is not supported on TPU yet."
                    )
                if (cfg.speculative_eagle_topk or 1) > 1:
                    raise NotImplementedError(
                        "EAGLE-family topk > 1 is not supported on TPU yet."
                    )
            elif spec_algo in ("DFLASH", "DSPARK"):
                # Served by sglang_tpu.experimental.TpuBlockSpecWorker.
                pass
            else:
                from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

                # Unknown names may be registered by a plugin after platform
                # defaults run. The shared speculative registry validates them
                # later; only reject builtins the TPU backend knows it cannot run.
                if spec_algo.upper() in SpeculativeAlgorithm.__members__:
                    raise NotImplementedError(
                        f"Speculative algorithm {spec_algo!r} is not supported on TPU "
                        "yet (only EAGLE, EAGLE3, NEXTN, DFLASH and DSPARK among "
                        "builtin algorithms)."
                    )

        # Platform defaults run after handle_deprecated_dp_attention, so the
        # deprecated --dp-size N --enable-dp-attention spelling has already
        # resolved to attn_dp_size=N here.
        attn_dp_size = cfg.attn_dp_size
        if attn_dp_size > 1:
            attn_tp_size = cfg.tp_size // attn_dp_size
            if attn_tp_size > 1 and not cfg.enable_dp_lm_head:
                raise ValueError(
                    f"When attention TP > 1 under DP attention on TPU (attn_tp_size={attn_tp_size} "
                    f"from tp_size={cfg.tp_size} and attn_dp_size={attn_dp_size}), "
                    "--enable-dp-lm-head must be enabled."
                )
            if not cfg.enable_dp_lm_head and spec_algo in (
                "EAGLE",
                "NEXTN",
                "DFLASH",
                "DSPARK",
            ):
                # These drafts share the target lm_head but run in the attention-TP
                # group; a head sharded over the full TP group would draft from one shard.
                raise ValueError(
                    f"The experimental TPU spec worker serves {spec_algo} under DP "
                    "attention only with --enable-dp-lm-head, which shards the shared "
                    "lm_head over the draft's attention-TP group."
                )

        _apply_page_size_default(server_args)
        # After the page-size default: the DCP chunk check reads the page size.
        _validate_decode_context_parallel(server_args)
        _apply_kv_cache_dtype_default(server_args)
        if cfg.attention_backend == "flywheel":
            from sglang_tpu.attention_flywheel import validate_flywheel_server_args

            validate_flywheel_server_args(cfg)
            # The host plans each step's KV writes from the page table.
            _pin_req_to_token_on_host("--attention-backend flywheel")
        if _uses_block_major_kv():
            _check_block_major_supported(server_args)
        if _uses_true_on_policy():
            _check_true_on_policy_supported(server_args)
        _resolve_unified_kv_pool(server_args)

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        # Three Pallas backends are registered for TPU:
        #   - "pallas_tpu_rpa_v3" (default): ragged_paged_attention v3 kernel
        #     in `pallas/ragged_paged_attention_v3.py`. Single unified kernel
        #     for prefill + decode, fused KV cache (interleaved K/V, packed),
        #     decode-native batched call.
        #   - "pallas_tpu_rpa_batched": the batched RPA kernel in
        #     `pallas/batched_rpa`, a thin subclass of the same shared base as
        #     v3 (see `attention_pallas_rpa_base`). Same fused KV cache, batches
        #     sequences for higher throughput. Supports EAGLE3 speculative
        #     decoding through the shared RPA draft-backend implementation.
        #   - "pallas_tpu_flash": flash_attention for prefill/extend +
        #     `jax.experimental.pallas.ops.tpu.paged_attention` for decode.
        #     Original implementation from PR #5, works against the flat
        #     `MHATokenToKVPool` layout (no fused-pool swap required).
        # All are listed in `server_args.ATTENTION_BACKEND_CHOICES` and
        # registered by `_register_attention_backends()` from `init_backend()`.
        # Override to the reference path with `--attention-backend torch_native`.
        return "pallas_tpu_rpa_v3"

    def get_default_vision_attention_backend(self) -> str:
        # Registered by _register_attention_backends().
        return "tpu"

    def get_scheduler_extension_cls(self) -> type:
        from sglang_tpu.scheduler_extension import TpuSchedulerExtension

        return TpuSchedulerExtension

    def get_mm_embed_policy_cls(self, *, default: type) -> type:
        from sglang_tpu.mm_embed_policy import TpuMultimodalEmbedPolicy

        return TpuMultimodalEmbedPolicy

    def get_graph_runner_cls(self) -> type:
        from sglang_tpu.graph_runner.tpu_graph_runner import TpuGraphRunner

        return TpuGraphRunner

    def get_speculative_worker_cls(self, algorithm: str) -> Optional[type]:
        # Lazy: the selection imports spec_info, which loads after the platform.
        from sglang_tpu.experimental.speculative import worker_selection

        return worker_selection.select_spec_worker_cls(algorithm)

    def get_quantization_config(
        self, quantization: str
    ) -> Optional[Type[QuantizationConfig]]:
        if quantization == "compressed-tensors":
            from sglang_tpu.quantization.moe import TpuCompressedTensorsConfig

            return TpuCompressedTensorsConfig
        if quantization == "modelopt_fp4":
            from sglang_tpu.quantization.modelopt_fp4 import (
                TpuModelOptCompatibleFp4Config,
            )

            return TpuModelOptCompatibleFp4Config
        if quantization == "modelopt_mixed":
            from sglang_tpu.quantization.modelopt_fp4 import (
                TpuModelOptMixedPrecisionConfig,
            )

            return TpuModelOptMixedPrecisionConfig
        if quantization == "inkling2":
            from sglang_tpu.models.inkling2_small.quant import TpuInkling2QuantConfig

            return TpuInkling2QuantConfig
        return None

    def get_mha_kv_pool_cls(self) -> type:
        # Pick per the resolved backend: the raw field is None when --attention-backend is omitted.
        from sglang.srt.runtime_context import get_exec

        return _mha_kv_pool_cls(get_exec().kernel.attention_backend)

    def get_mha_kv_bytes_per_token(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        kv_cache_dtype: torch.dtype,
    ) -> Optional[int]:
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

        pool_cls = self.get_mha_kv_pool_cls()
        if not issubclass(pool_cls, TpuFusedMHATokenToKVPool):
            return None
        return pool_cls.kv_bytes_per_token_per_layer(
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            store_dtype=kv_cache_dtype,
        )

    # In-tree (SGLANG_PLATFORM=tpu) answer; the method is the tpu_oot answer.
    supports_mamba_extra_buffer = True

    def support_mamba_cache_extra_buffer(self) -> bool:
        return True

    def supports_mamba_prefix_cache(self, model_config) -> bool:
        from sglang.srt.configs.hybrid_arch import hybrid_gdn_config, hybrid_kda_config
        from sglang_tpu.models.inkling2_small.hooks import is_inkling2

        # GDN and KDA run the same kernel and pass it the same snapshot plan.
        # So does the Inkling2 sconv backend (conv-only state).
        return (
            hybrid_gdn_config(model_config) is not None
            or hybrid_kda_config(model_config) is not None
            or is_inkling2(model_config.hf_config)
        )

    def validate_mamba_prefix_cache(self, view, hf_config=None) -> None:
        # Mixed-batch merging drops the tracking plan while requests retain
        # checkpoint depths, so the radix tree could cache unwritten states.
        if view.enable_mixed_chunk and not view.disable_radix_cache:
            raise ValueError(
                "TPU GDN/KDA prefix caching does not support --enable-mixed-chunk. "
                "Remove --enable-mixed-chunk or use --disable-radix-cache."
            )
        # Lazy slot allocation/release has not been validated with TPU snapshots.
        if view.mamba_radix_cache_strategy == "extra_buffer_lazy":
            raise ValueError(
                "extra_buffer_lazy is not supported for TPU GDN/KDA prefix caching. "
                "Use --mamba-radix-cache-strategy extra_buffer."
            )
        # The torch-copy host and int8 stores expect stacked GPU-layout states;
        # TPU owns per-layer kernel-layout tensors, which only a DMA engine moves.
        if view.enable_hierarchical_cache and not is_tpu_dma_hicache_backend(
            view.hicache_io_backend
        ):
            raise ValueError(
                "TPU GDN/KDA prefix caching offloads states to host only with a "
                f"DMA --hicache-io-backend ({', '.join(tpu_dma_hicache_backends())})."
            )
        if view.enable_int8_mamba_checkpoint:
            raise ValueError(
                "--enable-int8-mamba-checkpoint is not supported for TPU GDN/KDA prefix caching. "
                "Use device-resident, uncompressed Mamba states."
            )
        if hf_config is not None:
            text_config = getattr(hf_config, "text_config", hf_config)
            assert getattr(text_config, "mamba_chunk_size", 64) == 64, (
                "TPU GDN/KDA prefix caching requires mamba_chunk_size=64."
            )

    def get_weight_update_handlers(self) -> dict:
        return _discover_weight_update_handlers()

    def create_weight_update_receiver(self, backend: str, *, tp_rank: int):
        return _discover_weight_update_receiver(backend, tp_rank=tp_rank)

    def get_mamba_pool_cls(self) -> type:
        # Hybrid GDN models (Qwen3.5 / Qwen3-Next) store their recurrent state
        # in a TPU-native, Pallas-kernel-layout pool.
        from sglang_tpu.mamba_pool import TpuMambaPool

        return TpuMambaPool

    def get_hicache_explicit_size_context(self) -> AbstractContextManager[None]:
        from sglang.srt.mem_cache.pool_host.base import (
            host_memory_budget_plain_hugetlb,
            host_memory_budget_scope,
        )
        from sglang.srt.runtime_context import get_memory

        if not is_tpu_dma_hicache_backend(get_memory().hicache_io_backend):
            return super().get_hicache_explicit_size_context()
        # Full, SWA, and draft pools must fit within one combined RAM budget.
        return host_memory_budget_scope(host_memory_budget_plain_hugetlb())

    def get_mha_kv_pool_host_cls(self, device_pool) -> type:
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
        from sglang.srt.runtime_context import get_memory
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool
        from sglang_tpu.kv_pool_host import (
            TpuFusedMHATokenToKVPoolHost,
            tpu_dma_host_kv_pool_cls,
        )

        # TPU DMA backends offload through their own host memory instead of the
        # torch-copy fused host pool; native (torch_tpu) keeps the fused pool.
        io_backend = get_memory().hicache_io_backend
        if is_tpu_dma_hicache_backend(io_backend):
            return tpu_dma_host_kv_pool_cls(io_backend)

        if isinstance(device_pool, TpuFusedMHATokenToKVPool):
            return TpuFusedMHATokenToKVPoolHost
        return MHATokenToKVPoolHost

    def get_device_pool_kv_host_cls(self, device_pool) -> Optional[type]:
        # The TPU host pools mirror the device pool's fused pages, which no
        # buffer info describes, so they build from the device pool. MLA pools
        # keep the upstream MLA host pool.
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang_tpu.kv_pool_host import (
            TpuDMAHostKVPool,
            TpuFusedMHATokenToKVPoolHost,
        )

        if isinstance(device_pool, MLATokenToKVPool):
            return None
        host_cls = self.get_mha_kv_pool_host_cls(device_pool)
        if issubclass(host_cls, (TpuDMAHostKVPool, TpuFusedMHATokenToKVPoolHost)):
            return host_cls
        return None

    def get_hicache_controller_cls(
        self, io_backend: str, *, default: type
    ) -> Optional[type]:
        # torch_tpu and the TPU DMA backends have no per-layer device streams;
        # their controllers gate the whole forward on one reload event.
        if io_backend == "torch_tpu":
            from sglang_tpu.tpu_cache_controller import TpuHiCacheController

            return TpuHiCacheController
        if is_tpu_dma_hicache_backend(io_backend):
            from sglang_tpu.tpu_dma_cache_controller import TpuDMAHiCacheController

            return TpuDMAHiCacheController
        return None

    def get_hicache_radix_cache_factory(self, ctx):
        # torch_tpu's HiCache data plane (TpuHiCacheController) lives on
        # HiRadixCache; the unified tree's HybridCacheController has a TPU
        # variant for raiden only.
        from sglang.srt.runtime_context import get_memory

        if get_memory().hicache_io_backend != "torch_tpu" or (
            ctx.is_hybrid_ssm or ctx.is_hybrid_swa or ctx.is_dsa
        ):
            return None
        from sglang_tpu.hiradix_cache import create_hiradix_cache

        return create_hiradix_cache

    def get_hybrid_cache_controller_cls(self, io_backend: str) -> Optional[type]:
        # A TPU DMA backend has no device streams and drives per-pool
        # all-layer DMAs, so it needs its own hybrid controller.
        if not is_tpu_dma_hicache_backend(io_backend):
            return None
        from sglang_tpu.tpu_dma_hybrid_cache_controller import (
            TpuDMAHybridCacheController,
        )

        return TpuDMAHybridCacheController

    def get_mla_kv_pool_cls(self) -> type:
        # pallas_tpu_mla uses the paged fused latent layout the MLA v2 kernel
        # addresses; other backends (torch_native reference) keep the flat
        # upstream pool.
        from sglang.srt.runtime_context import get_exec

        # flywheel's MLA kernels address the same layout.
        if get_exec().kernel.attention_backend in ("pallas_tpu_mla", "flywheel"):
            from sglang_tpu.kv_pool import (
                TpuFusedMLATokenToKVPool,
            )

            return TpuFusedMLATokenToKVPool

        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        return MLATokenToKVPool

    def get_dsa_kv_pool_cls(self) -> type:
        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.kv_pool import (
            TpuDcpSplitMLATokenToKVPool,
            TpuSplitMLATokenToKVPool,
        )

        if get_parallel().attn_dcp_size > 1:
            return TpuDcpSplitMLATokenToKVPool
        return TpuSplitMLATokenToKVPool

    def get_kv_pool_cls(self, *, kind):
        if kind == "mha":
            return self.get_mha_kv_pool_cls()
        if kind == "mla":
            return self.get_mla_kv_pool_cls()
        # The TPU DSA pool is an MLA pool plus index-key caches, not a
        # DSATokenToKVPool; the TPU DSA builder asks get_dsa_kv_pool_cls().
        return None

    def get_zigzag_cp_strategy_cls(self) -> type:
        from sglang_tpu.cp_strategy import TpuZigzagCPStrategy

        return TpuZigzagCPStrategy

    def runs_eager_extend_cp(self) -> bool:
        # The compiled forward shards the context-parallel extend.
        return False

    def get_paged_allocator_cls(self) -> type:
        from sglang_tpu.allocator_tpu import (
            TpuPagedTokenToKVPoolAllocator,
        )

        return TpuPagedTokenToKVPoolAllocator

    def unified_kv_pool_enabled(self, kvc) -> bool:
        from sglang_tpu.unified_kv_pool import unified_kv_pool_enabled

        return unified_kv_pool_enabled(kvc)

    def create_memory_pool_configurator(self, kvc):
        from sglang_tpu.unified_kv_pool import maybe_create_unified_pool_configurator

        return maybe_create_unified_pool_configurator(kvc)

    def get_pool_configurator_cls(self, kvc, *, default):
        # The in-tree configurators price MXINT8 KV through this platform.
        from sglang_tpu.mxint8_pool_configurator import (
            mxint8_pool_configurator_cls,
            uses_mxint8_kv,
        )

        return mxint8_pool_configurator_cls(default) if uses_mxint8_kv(kvc) else None

    def build_swa_kv_pool(
        self,
        kvc,
        *,
        full_max_total_num_tokens: int | None,
        swa_max_total_num_tokens: int | None,
    ):
        from sglang_tpu.unified_kv_pool import maybe_build_unified_kv_pool

        return maybe_build_unified_kv_pool(
            kvc,
            full_max_total_num_tokens=full_max_total_num_tokens,
            swa_max_total_num_tokens=swa_max_total_num_tokens,
        )

    def build_swa_kv_pool_allocator(
        self,
        kvc,
        *,
        sizes,
        token_to_kv_pool,
        req_to_token_pool,
        need_sort: bool,
    ):
        from sglang_tpu.unified_kv_pool import maybe_build_unified_kv_pool_allocator

        return maybe_build_unified_kv_pool_allocator(
            kvc,
            sizes=sizes,
            token_to_kv_pool=token_to_kv_pool,
            req_to_token_pool=req_to_token_pool,
            need_sort=need_sort,
        )

    def get_compile_backend(self, mode: str | None = None) -> str:
        return "tpu"

    def get_batch_input_device(self, batch) -> str | None:
        """Keep eligible prefill inputs on CPU until backend padding."""
        from sglang.srt.layers.cp.base import get_cp_strategy
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.utils.log_utils import print_warning_once
        from sglang_tpu.allocator_tpu import host_return_allocators
        from sglang_tpu.host_padding import _can_stage_forward_metadata

        # TBO, hisparse and beam search have no TPU path, so they need no opt-out.
        allocator = batch.token_to_kv_pool_allocator
        # Pipeline stages, DCP and DP attention pad prefill to the same buckets, so
        # host-pad it too. A PD decode server's prebuilt first token keeps the
        # device placement.
        staged = _can_stage_forward_metadata(batch) or (
            _can_stage_forward_metadata(batch, prefill_placement=True)
            and batch.forward_mode == ForwardMode.EXTEND
        )
        checks = (
            ("forward metadata is not staged", staged),
            ("context parallelism is on", get_cp_strategy() is None),
            ("the allocator returns device indices", host_return_allocators(allocator)),
            # Page size 1 uses alloc(), which has no host-return contract.
            ("page size is 1", allocator.page_size > 1),
            (
                "req_to_token is on the device",
                batch.req_to_token_pool.req_to_token.device.type == "cpu",
            ),
        )
        for reason, ok in checks:
            if not ok:
                print_warning_once(
                    "Prefill inputs upload at the live length instead of host-padded "
                    f"because {reason}. This may compile a program "
                    "per prompt length."
                )
                return None
        return "cpu"

    def supports_torch_compile(self) -> bool:
        return True

    def narrows_padded_extend_attention(self) -> bool:
        # The compiled forward runs the bucket-padded batch whole; narrowing
        # would trace data_ptr() and bake each real-row count into a shape.
        return False

    def get_piecewise_backend_cls(self) -> type:
        raise NotImplementedError("TPU piecewise backend not yet implemented.")

    # ------------------------------------------------------------------
    # Capability flags
    # ------------------------------------------------------------------

    def supports_fp8(self) -> bool:
        return False

    def uses_gpu_deepseek_dsa_defaults(self) -> bool:
        # TPU resolves DeepSeek DSA in apply_server_args_defaults.
        return False

    def supports_speculative_dp_attention(self, algorithm: str) -> bool:
        # Every experimental TpuSpecWorker serves DP attention; core's DFlash worker does not.
        # Lazy: sglang_tpu.experimental imports spec_info, which loads after the platform.
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.experimental import is_experimental_spec

        return is_experimental_spec(SpeculativeAlgorithm.from_string(algorithm))

    def is_pin_memory_available(self, device=None) -> bool:
        return False

    def supports_async_h2d_without_pinned_memory(self) -> bool:
        # torch_tpu copies a non-blocking upload's host bytes during the call
        # (test_host_upload.py::test_upload_copies_host_bytes_at_call_time),
        # while a blocking one waits for every program already queued.
        return True

    def supports_async_d2h_without_pinned_memory(self) -> bool:
        # torch_tpu as pinned in python/pyproject_tpu.toml keeps an async D2H
        # copy's source and destination alive until the copy completes.
        return True

    def supports_decode_context_parallel(self) -> bool:
        return True

    def dcp_shards_every_kv_pool(self) -> bool:
        # The batched RPA DCP path addresses every pool through the widened
        # location space and replicates K/V heads within a DCP group.
        return True

    def dcp_draft_pool_uses_token_pages(self) -> bool:
        # The DFlash draft KV writer holds a whole pool page in VMEM; at
        # page_size * dcp_size it exceeds the 64 MiB scoped limit.
        return True

    def dcp_shards_dsa_draft(self) -> bool:
        # Specific to DSA drafts (is_deepseek_dsa, e.g. GLM/DeepSeek NEXTN):
        # pallas_tpu_mla_sparse is the only TPU backend supporting DCP draft
        # attention; non-DSA and DFlash drafts remain unsharded.
        from sglang_tpu.envs import envs as tpu_envs

        return tpu_envs.SGLANG_TPU_DCP_SHARD_DRAFT.get()

    def dcp_replicates_q_heads(self) -> bool:
        return True

    @staticmethod
    def pcp_ring_enabled() -> bool:
        # Validation refuses ring mode without prefill context parallelism.
        from sglang_tpu.envs import envs as tpu_envs

        return tpu_envs.SGLANG_TPU_PCP_MODE.get().lower() == "ring"

    def runs_mla_dcp_in_model(self) -> bool:
        # The sparse MLA backend gathers the group's query heads, attends its
        # own KV shard and merges by LSE itself; the core path's Triton merge
        # and compiled cross-chip all_gather do not run on TPU.
        return False

    def supports_moe_dp_pipeline_stages(self) -> bool:
        return True

    def keeps_swa_index_mapping_on_host(self) -> bool:
        # SWATokenToKVPoolAllocator keeps the mapping on the host, and the
        # host-resident req_to_token table hands its segment frees host indices.
        return True

    def swa_pool_page_multiple(self) -> int:
        # torch.compile decode needs the SWA pool's page count to be a multiple
        # of the sublane tiling factor; KVCacheConfigurator floors the pool to it.
        return 8

    def supports_overlap_streams(self) -> bool:
        # torch_tpu serialises all device work on a single implicit PJRT queue:
        # cross-stream ordering (wait_stream / wait_event) is a no-op and a
        # non-default stream only relabels async-copy fences. Overlap comes from
        # async PJRT dispatch + a scoped torch.tpu.Event D2H fence instead. Flip
        # to True once torch_tpu exposes real multi-stream execution.
        return False

    def process_model_after_loading(self, model: torch.nn.Module) -> None:
        if _isinstance_loaded(
            model, "sglang.srt.models.bailing_moe_v3", "BailingMoeV3ForCausalLM"
        ):
            _bind_bailing_moe_v3_kda_weights(model)
            return

        if not _isinstance_loaded(
            model, "sglang.srt.models.kimi_k3", "KimiK3LinearForCausalLM"
        ):
            return
        from sglang_tpu.hooks.attn_residual import prepare_attn_residual_kernel
        from sglang_tpu.kimi_k3.kda_weights import bind_packed_kda_weights
        from sglang_tpu.kimi_k3.logits_gather import (
            bind_logits_allreduce_gather,
            bind_logits_oneshot_gather,
        )
        from sglang_tpu.kimi_k3.oproj_row import bind_oproj_row
        from sglang_tpu.kimi_k3.param_layout import store_decode_params
        from sglang_tpu.kimi_k3.static_fp8 import bind_static_fp8

        bind_packed_kda_weights(model)
        prepare_attn_residual_kernel(model)
        bind_static_fp8(model)
        bind_oproj_row(model)
        # The one-shot gather wraps the all-reduce one: bs1 decode takes the
        # one-shot kernel, every other gather the all-reduce.
        bind_logits_allreduce_gather(model)
        bind_logits_oneshot_gather(model)
        store_decode_params(model)

    def post_load_model(self, model: torch.nn.Module) -> None:
        # VL wrappers whose compiled TPU boundary is the language model opt in
        # to embedding decode/verify input_ids in-graph here rather than at
        # class definition time.
        qwen3_vl_mod = sys.modules.get("sglang.srt.models.qwen3_vl")
        qwen3_vl_cls = (
            getattr(qwen3_vl_mod, "Qwen3VLForConditionalGeneration", None)
            if qwen3_vl_mod is not None
            else None
        )
        if isinstance(qwen3_vl_cls, type) and isinstance(model, qwen3_vl_cls):
            # Respect subclasses that explicitly opt out (e.g.
            # Qwen4ExpForConditionalGeneration keeps decode on the embed
            # routine for PLE prefetch / pinned-host n-gram embedding).
            explicit_opt_out = any(
                "decode_embeds_in_language_model" in base.__dict__
                and not base.__dict__["decode_embeds_in_language_model"]
                for base in type(model).__mro__
                if base is not qwen3_vl_cls
            )
            if not explicit_opt_out:
                model.decode_embeds_in_language_model = True
        elif _isinstance_loaded(
            model,
            "sglang.srt.models.bailing_mm_v3",
            "BailingMoeV3VLForConditionalGeneration",
        ):
            model.decode_embeds_in_language_model = True
        elif _isinstance_loaded(
            model, "sglang.srt.models.kimi_k25", "KimiK25ForConditionalGeneration"
        ):
            model.decode_embeds_in_language_model = True
            model.text_prefill_in_language_model = True
            model.serves_dp_attention = True

        # TPU MoE runners do not apply routed_scaling_factor internally; enable
        # model-layer scaling on BailingMoE standard paths.
        bailing_mod = sys.modules.get("sglang.srt.models.bailing_moe_v3")
        bailing_moe_cls = (
            getattr(bailing_mod, "BailingMoE", None)
            if bailing_mod is not None
            else None
        )
        # Guard _modules because unit tests may pass bare object.__new__(cls)
        # stand-ins that skipped nn.Module.__init__.
        if (
            isinstance(bailing_moe_cls, type)
            and hasattr(model, "modules")
            and "_modules" in getattr(model, "__dict__", ())
        ):
            for module in model.modules():
                if isinstance(module, bailing_moe_cls):
                    module._scale_routed_output_on_standard_path = (
                        not module._enable_a2a_moe
                        and module.routed_scaling_factor is not None
                        and module.routed_scaling_factor != 1.0
                    )

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    _dp_replica_session: Optional[dp_replicas.ReplicaSession] = None

    def prepare_worker(
        self, server_args, tp_rank: int, pp_rank: int, dp_rank: Optional[int]
    ) -> None:
        """Bootstrap TorchTPU in this worker: its engine DP replica session, then
        the per-rank environment PJRT reads, then the backend."""
        cfg = _resolving_view(server_args)
        if cfg.device != "tpu":
            return
        from sglang_tpu.worker_env import (
            monkey_patch_torch_tpu_env,
            scope_aot_cache_by_dp_rank,
        )

        # The replica session drops the engine-local device binding the
        # environment would otherwise set.
        self._prepare_dp_replica_session(cfg, tp_rank, pp_rank, dp_rank)
        monkey_patch_torch_tpu_env(server_args, tp_rank, pp_rank, dp_rank=dp_rank)
        self.init_backend()
        scope_aot_cache_by_dp_rank()

    def _prepare_dp_replica_session(
        self, cfg, tp_rank: int, pp_rank: int, dp_rank: Optional[int]
    ) -> None:
        if cfg.dp_size <= 1:
            return
        dp_replicas.validate_dp_replicas(cfg)
        if dp_rank is None or not 0 <= dp_rank < cfg.dp_size:
            raise ValueError(f"Invalid TPU engine DP rank: {dp_rank}")
        self._dp_replica_session = dp_replicas.ReplicaSession(
            dp_rank,
            cfg.dp_size,
            cfg.tp_size,
            cfg.ep_size,
            (dp_rank * cfg.pp_size + pp_rank) * cfg.tp_size + tp_rank,
            cfg.dist_timeout or 7200,
            cfg.dcp_size,
            cfg.pp_size,
        )
        # The session rank chooses the physical device. Engine-local co-location
        # binding would put every replica on the first engine's devices.
        os.environ.pop("SGLANG_TPU_PD_COLOCATED", None)
        os.environ.pop("TPU_VISIBLE_DEVICES", None)

    def get_group_coordinator_cls(self) -> Type[GroupCoordinator]:
        if shared_slice.get_engine_session() is not None:
            return _ReplicaGroupCoordinator._load()
        return super().get_group_coordinator_cls()

    def get_group_coordinator_device(self, local_rank: int) -> torch.device:
        # Collectives run over the tpu_dist backend, not a device module the
        # coordinator binds; keep the CPU binding the TPU path has always had.
        return torch.device("cpu")

    def get_moe_expert_executor_cls(self, context) -> Optional[type]:
        # TPU serves MoE through the built-in FusedMoE with TPU quant methods,
        # so no executor replaces it.
        return None

    def init_backend(self) -> None:
        if getattr(self, "_backend_initialized", False):
            return

        session = self._dp_replica_session
        context = session.initialize() if session is not None else nullcontext()
        with context:
            world_size = os.environ.get("WORLD_SIZE")
            if world_size is None:
                raise RuntimeError(
                    "TorchTPU backend initialization requires worker WORLD_SIZE. "
                    "Initialize it from the scheduler worker bootstrap."
                )
            from sglang_tpu.envs import envs as tpu_envs

            multi_engine = tpu_envs.SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE.get()
            if multi_engine:
                self._shared_slice_bootstrap = None
                slice_owner = shared_slice
            else:
                slice_owner = get_shared_slice_bootstrap()
                self._shared_slice_bootstrap = slice_owner
                if slice_owner is None and os.environ.get("SGLANG_TPU_SHARED_SLICE"):
                    raise RuntimeError(
                        "SGLANG_TPU_SHARED_SLICE is set, but no "
                        "'sglang_tpu.shared_slice_bootstrap' plugin is installed."
                    )
            shared = slice_owner.spec() if slice_owner is not None else None
            if shared is not None:
                if session is not None:
                    raise ValueError(
                        "TPU engine DP cannot share a slice with a trainer"
                    )
                # libtpu builds the whole slice, trainer included, from these
                job = slice_owner.enter_slice_env(shared)
                world_size = os.environ["WORLD_SIZE"]

            # Keep c10d_functional collectives inside the compiled graph. torch_tpu
            # defaults to materializing collective tensors by forcing graph breaks, which
            # crashes under torch.compile(fullgraph=True) at TP>1. Setting this to 0/false
            # disables that guardrail for SPMD TP graphs.
            os.environ.setdefault(
                "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "false"
            )
            # Allow legacy torch.tpu device APIs (e.g. set_device, is_available,
            # synchronize) called by SGLang's generic runtime bootstrap.
            os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")

            # Size libtpu's premapped (pinned, DMA-mapped) host staging pool. This is
            # read by libtpu at init, so it MUST be set before `import torch_tpu`.
            os.environ.setdefault(
                "TPU_PREMAPPED_BUFFER_SIZE", str(_DEFAULT_TPU_PREMAPPED_BUFFER_SIZE)
            )
            premapped_bytes = int(os.environ["TPU_PREMAPPED_BUFFER_SIZE"])
            # Log the effective size so it's in hand when debugging KV-offload OOMs.
            logger.info(
                "libtpu premapped host staging pool: %.2f GiB "
                "(TPU_PREMAPPED_BUFFER_SIZE=%d); raise it if KV-offload H2D OOMs.",
                premapped_bytes / (1024 * 1024 * 1024),
                premapped_bytes,
            )

            from sglang_tpu.patches import (
                _prepare_tpu_env,
                apply_tpu_patches,
            )

            # WORLD_SIZE is authoritative only inside a scheduler worker. Validate
            # the inherited launch environment here; any TorchTPU-dependent
            # topology discovery is therefore confined to the worker.
            _prepare_tpu_env(int(world_size), resolve_single_host_topology=True)

            from sglang_tpu.compile_cache import (
                add_tpu_kernel_inputs_to_compile_cache_key,
            )

            # After _prepare_tpu_env: the key must see the final LIBTPU_INIT_ARGS.
            add_tpu_kernel_inputs_to_compile_cache_key()

            import torch_tpu  # noqa: F401

            apply_tpu_patches()
            # Resolve after worker setup, before Dynamo can trace either helper.
            rank_slice._load()
            traced_rank._load()
            _register_attention_backends()
            from sglang_tpu.disaggregation import register_tpu_transfer_backend

            register_tpu_transfer_backend()
            from sglang_tpu.graph_runner.vision_graph_runners import (
                register_vision_graph_runners,
            )

            register_vision_graph_runners()
            from sglang_tpu.quantization.dense_fp8 import register_dense_fp8_methods

            register_dense_fp8_methods()
            from sglang_tpu.envs import envs as tpu_envs

            if tpu_envs.SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL.get():
                from sglang_tpu.fp8_linear import register_fp8_linear_small_m_op

                register_fp8_linear_small_m_op()
            if shared is not None:
                slice_owner.join(shared, job)
            # Set before registering: importing the model registry imports model_runner,
            # which calls init_backend again on the OOT path.
            self._backend_initialized = True
            _register_models()
            # After the model registry has imported the core models: their own
            # subclasses of the replaced MoE methods get replacements too.
            from sglang_tpu.quantization.moe import register_moe_quantization_methods

            register_moe_quantization_methods()
            from sglang_tpu.moe.pallas.fused_moe_decode.fused_moe_decode_op import (
                register_fused_moe_decode,
            )

            register_fused_moe_decode()
        self._dp_replica_session = None

    def on_warmup_complete(self) -> None:
        """Freeze torch.compile so serving-time recompiles raise."""
        from sglang.srt.runtime_context import get_exec, get_spec
        from sglang_tpu.compilation.recompilation_checker import (
            arm_recompilation_checker,
            maybe_enable_site_tracing,
        )
        from sglang_tpu.envs import envs as tpu_envs

        if get_exec().graph.enable_torch_compile:
            arm_recompilation_checker(reset_counters=False, overwrite_baseline=False)
        # Dispatch modes are thread-local; this runs on the scheduler thread.
        maybe_enable_site_tracing()
        if not get_exec().graph.enable_torch_compile:
            return
        if (
            get_spec().speculative_algorithm is not None
            and tpu_envs.SGLANG_TPU_ALLOW_SPEC_RECOMPILE.get()
        ):
            logger.info(
                "[tpu] Warmup complete; leaving torch.compile recompiles enabled "
                "for speculative decoding because "
                "SGLANG_TPU_ALLOW_SPEC_RECOMPILE is enabled."
            )
            return
        torch.compiler.set_stance("fail_on_recompile")
        logger.info(
            "[tpu] Warmup complete; froze torch.compile via "
            "set_stance('fail_on_recompile')."
        )

    def get_compilation_cache_misses(self) -> Optional[int]:
        """Return tier-1 misses, including compiles and persistent-cache loads."""
        get_cache_misses = getattr(
            getattr(torch, "tpu", None), "_get_cache_misses", None
        )
        return None if get_cache_misses is None else int(get_cache_misses())

    def get_recompilation_counters(self) -> dict[str, Any]:
        from sglang_tpu.compilation.recompilation_checker import (
            get_recompilation_counters,
        )

        # Always flush when /get_internal_state is queried so post-forward eager
        # ops (e.g. TpuSampler, FutureMap) after the final forward step are captured.
        return get_recompilation_counters(flush=True)

    def prepare_model_parallel_groups(self) -> None:
        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.pp_stage_chips import (
            validate_chips_for_pp,
        )

        validate_chips_for_pp(get_parallel())
        # Before the first collective and before torch.compile traces the model.
        from sglang_tpu.twolevel_allreduce import register_from_parallel_state

        register_from_parallel_state()

    # ------------------------------------------------------------------
    # MultiPlatformOp integration
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        return "tpu"

    # ------------------------------------------------------------------
    # Device identity & operations (DeviceMixin)
    # ------------------------------------------------------------------

    def get_device_total_memory(self, device_id: int = 0) -> int:
        # Per-process HBM limit. Each worker is pinned to one core
        # (TPU_VISIBLE_CHIPS=local_rank), so this already reflects v7 megacore
        # sharing (2 cores split a chip's HBM) — no cores-per-chip math needed.
        # Guard against premature PjRt initialization in the parent/tokenizer
        # process before init_backend() runs in worker subprocesses.
        if not getattr(self, "_backend_initialized", False):
            return 0
        # The worker rank is a label; PJRT exposes its bound chiplet at index 0.
        _, limit = torch.accelerator.get_memory_info(self.get_device(0))
        return int(limit)

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        if not getattr(self, "_backend_initialized", False):
            return 0.0
        free, total = torch.accelerator.get_memory_info(self.get_device(0))
        return float(total - free)

    def get_device(self, device_id: int = 0) -> torch.device:
        # a worker on a shared slice sees only its own device, at index 0; joining
        # started PJRT, so torch_tpu checks the index against that one device
        bootstrap = getattr(self, "_shared_slice_bootstrap", None)
        if (bootstrap is not None and bootstrap.joined()) or shared_slice.joined():
            return torch.device("tpu", 0)
        return torch.device("tpu", device_id)

    def set_device(self, device: torch.device) -> None:
        # The PJRT bootstrap binds each worker to one chiplet at local index 0
        # and torch_tpu cannot switch it, so sglang's gpu_id is only a label.
        torch.accelerator.set_device_index(0)

    def get_device_name(self, device_id: int = 0) -> str:
        try:
            import torch_tpu  # noqa: F401

            return torch.tpu.get_device_properties().name
        except Exception:
            return "tpu"

    def get_device_uuid(self, device_id: int = 0) -> str:
        return f"tpu:{device_id}"

    def get_device_capability(self, device_id: int = 0):
        return None

    def synchronize(self) -> None:
        torch.accelerator.synchronize()

    @contextmanager
    def weight_loading_context(self, weights):
        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.expert_loading import (
            expert_loading_context,
        )

        if get_parallel().pp_size > 1:
            with expert_loading_context():
                yield _sync_weight_stream(weights)
            return

        # No eager drain at load exit: torch.accelerator.synchronize() here deadlocks
        # EAGLE3 draft init under TP>1 -- rank 0 blocks on an async buffer while
        # peers reach the post-load barrier. Let it resolve at the first aligned
        # sync instead. Periodic syncs in _sync_weight_stream still bound HBM
        # during large loads.
        yield _sync_weight_stream(weights)

    def empty_cache(self) -> None:
        pass

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        total = self.get_device_total_memory(device_id)
        used = int(self.get_current_memory_usage())
        return (total - used, total)

    def get_torch_distributed_backend_str(self) -> str:
        return "tpu_dist"

    @classmethod
    def inference_mode(cls):
        return torch.no_grad()

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            import random

            import numpy as np

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.tpu.manual_seed_all(seed)

    def get_lm_head_row_bucket_fn(self):
        # Eager TPU ops compile per shape: power-of-two LM-head rows.
        from sglang_tpu.row_pad import row_bucket

        return row_bucket

    def get_w8a8_block_fp8_linear_fn(self, *, weight_block_size, act_scale_ue8m0):
        from sglang_tpu.fp8_linear import (
            register_tpu_block_fp8_linear,
            tpu_w8a8_block_fp8_linear,
        )

        if weight_block_size is not None:
            # Before torch.compile traces a layer that calls it.
            register_tpu_block_fp8_linear()
        return tpu_w8a8_block_fp8_linear

    def get_vendor_profiler(self, activity: str, context):
        if activity == "TPU":
            from sglang_tpu.profiler import TpuXprofProfiler

            return TpuXprofProfiler(context)
        return super().get_vendor_profiler(activity, context)

    def supports_async_weight_loading(self) -> bool:
        # Threaded host->device parameter copies race torch_tpu's enqueue path.
        return False

    def after_module_weights_processed(self, module: torch.nn.Module) -> None:
        # torch_tpu frees lazily, so each module's post-processing transients
        # (e.g. prepare_tpu_fp8_moe_weights' float32 dequant) would pile up and OOM.
        self.synchronize()

    def after_model_weights_processed(
        self, model: torch.nn.Module, target_device: torch.device
    ) -> None:
        if target_device.type != "tpu":
            return
        from sglang_tpu.moe.pallas.fused_moe_decode.fused_moe_decode_op import (
            prepare_model_for_fused_moe_decode,
        )

        prepare_model_for_fused_moe_decode(model)

    def get_local_expert_reader_factory(self, model: torch.nn.Module):
        from sglang_tpu.ep_local_expert_reader import (
            EpLocalExpertReader,
            tpu_local_routed_expert_range,
        )

        local_expert_range = tpu_local_routed_expert_range(model)
        if local_expert_range is None:
            return None

        def _create_reader(hf_weights_files: list[str], *, disable_mmap: bool):
            return EpLocalExpertReader.maybe_create(
                hf_weights_files, local_expert_range, disable_mmap=disable_mmap
            )

        return _create_reader


# Imported for their side effects: register TPU server-argument resolution hooks
# and the lazy TPU disaggregation transfer backend before load_plugins() runs.
import sglang_tpu.server_args_resolution  # noqa: E402, F401
from sglang_tpu.disaggregation import register_tpu_transfer_backend  # noqa: E402

register_tpu_transfer_backend()
