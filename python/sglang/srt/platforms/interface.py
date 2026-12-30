"""
SGLang SRT Hardware Platform Abstraction.

Defines SRTPlatform — the base class for SRT (LLM inference) platform
backends.  SRTPlatform inherits DeviceMixin for shared device operations
and adds SRT-specific subsystem factory methods, a capability declaration,
and configuration lifecycle hooks.

Out-of-tree platforms register via setuptools entry_points under the
"sglang.srt.platforms" group and should subclass SRTPlatform.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Type

import msgspec

from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum

if TYPE_CHECKING:
    import torch

    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.managers.io_struct import ProfileReq
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.registry import RadixCacheFactory, TreeCacheBuildContext
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfigurator
    from sglang.srt.observability.profiling_session import VendorProfileContext

# Re-export for convenience
__all__ = [
    "KVPoolKind",
    "PlatformCapabilities",
    "SRTPlatform",
    "PlatformEnum",
    "require_out_of_tree_impl",
    "reject_out_of_tree_path",
]

logger = logging.getLogger(__name__)

KVPoolKind = Literal["mha", "mla", "dsa"]

_LEGACY_KV_POOL_HOOKS: dict[str, str] = {
    "mha": "get_mha_kv_pool_cls",
    "mla": "get_mla_kv_pool_cls",
    "dsa": "get_dsa_kv_pool_cls",
}
_warned_legacy_kv_pool_hooks: set[tuple[type, str]] = set()


class PlatformCapabilities(msgspec.Struct, frozen=True, kw_only=True):
    """What the platform can do.

    Core reads these before it constructs anything and picks a code path
    the platform can serve, instead of announcing a decision and asking the
    platform to honor it. Every field defaults to the conservative answer.

    ``supports_triton``: Triton kernels can launch on this device. When
    False, core uses the torch-native allocator and req-to-token writers.
    ``graph_capture``: the decode graph runner (``get_graph_runner_cls``)
    runs. ``piecewise_graph``: the prefill piecewise compilation backend
    runs.
    ``hicache_device_kernels``: the sgl_kernel HiCache transfer / write-back
    kernels are available; otherwise the host pools skip their staging
    buffers.
    ``supports_pynccl``: model-parallel groups create a PyNccl communicator
    when the caller does not choose. Read for out-of-tree platforms; in-tree
    devices decide in ``parallel_state``.
    """

    supports_triton: bool = False
    graph_capture: bool = False
    piecewise_graph: bool = False
    hicache_device_kernels: bool = False
    supports_pynccl: bool = False
    # Fork-local fields below; each default is today's non-TPU behaviour, so
    # unlike the upstream fields some default to True.
    # DP gather/scatter supports only equal per-rank blocks (DpPaddingMode.MAX_LEN).
    uniform_dp_padding: bool = False
    # Compiled programs must be identical on every rank; no rank-dependent branches.
    # Requires uniform_dp_padding: rank-uniform gather/scatter use equal slots.
    rank_uniform_graphs: bool = False
    # Device tensors can be sent point-to-point without a host copy.
    device_p2p: bool = True
    # all_reduce goes straight to the registered in-place custom op, ahead of
    # every device communicator and fast path: Dynamo cannot trace a raw
    # torch.distributed (c10d functional) all-reduce on the device (e.g. TPU).
    all_reduce_via_registered_op: bool = False
    # maybe_compile leaves free-standing tensor helpers eager instead of
    # torch.compile-ing them.
    eager_helpers: bool = False

    def __post_init__(self):
        if self.rank_uniform_graphs and not self.uniform_dp_padding:
            raise ValueError("rank_uniform_graphs requires uniform_dp_padding")


class WeightUpdateReceiver:
    """Receives online weight updates over a platform transport instead of a torch.distributed broadcast."""

    def receive(
        self,
        names: list[str],
        dtypes: list[str | torch.dtype],
        shapes: list[list[int]],
        device: torch.device | str,
    ) -> list[tuple[str, torch.Tensor]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SRTPlatform(DeviceMixin):
    """
    Base class for SRT hardware platform backends.

    Inherits device identity queries and operations from DeviceMixin.
    Adds SRT-specific factory methods, a capability declaration, and
    lifecycle hooks.

    OOT platforms subclass SRTPlatform and override the methods relevant to
    their hardware.
    """

    # SRT-specific class-level attributes
    supported_quantization: list[str] = []
    capabilities: PlatformCapabilities = PlatformCapabilities()

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply platform-specific default values to server arguments.

        Called after ServerArgs is parsed.
        """
        pass

    def may_reassign_node_rank(self, server_args) -> bool:
        """Whether launch-time topology normalization may reassign node_rank."""
        return False

    # ------------------------------------------------------------------
    # Launch (the launching process on each node, or the Ray driver)
    # ------------------------------------------------------------------

    def prepare_launch(self, server_args) -> None:
        """Prepare this node's launch before any worker process starts.

        Called once per node by the process that launches the workers, after
        the server args are resolved and checked and before they are
        published. Unlike ``apply_server_args_defaults``, which runs whenever
        a ServerArgs is resolved, this runs only for a real launch, so it may
        talk to the other nodes (e.g. a topology rendezvous that reassigns
        ``node_rank``; see ``may_reassign_node_rank``) and export environment
        the workers inherit. Record changed fields with ``declare_resolution``.
        """
        pass

    def get_follower_serving_context(
        self, server_args, *, reserved_metrics_socket=None
    ) -> AbstractContextManager[bool]:
        """Context held on a ``node_rank >= 1`` node while its schedulers run.

        Entered unless a node-local Rust listener owns the node's serving
        port. Yields True when the platform serves that port itself (e.g. it
        forwards it to the node that ``prepare_launch`` made rank 0); core then
        binds no dummy health server. A platform yielding True also serves
        the dedicated metrics port, adopting the pre-bound socket if supplied.
        Otherwise leave it open for core. Exit releases all adopted listeners.
        """
        return nullcontext(False)

    def get_ray_device_key(self) -> str:
        """Ray resource that holds one accelerator of this platform.

        ``"GPU"`` is Ray's built-in resource (``num_gpus``); any other name is
        requested as a custom resource in the placement-group bundles and the
        scheduler actors' ``resources``.
        """
        return "GPU"

    def get_ray_actor_options(self, server_args) -> dict[str, Any]:
        """Extra ``.options()`` kwargs for every Ray scheduler actor.

        Ray actors do not inherit the driver's environment, so a platform
        delivers what its workers need here, e.g.
        ``{"runtime_env": {"env_vars": {...}}}``. The accelerator reservation
        comes from ``get_ray_device_key``.
        """
        return {}

    def prepare_ray_launch(self, server_args, *, nnodes: int) -> tuple[Any, int]:
        """Called on the Ray driver before the placement group is laid out.

        May inspect the live cluster, e.g. to resolve ``nnodes`` (0 asks for
        auto-detection) or to stash values the actors need on a replaced
        record (``ServerArgs.replace_resolved``); the driver's published config
        is not updated. Returns the server args the actors receive and the
        number of nodes to lay out.
        """
        return server_args, nnodes

    def get_ray_bundle_order(
        self, placement_group, nnodes: int
    ) -> Optional[tuple[list[int], str]]:
        """Map node ranks to placement-group bundles for a Ray launch.

        Returns ``(bundle_for_node, rank0_node_ip)``: ``bundle_for_node[k]`` is
        the bundle that hosts node rank ``k``, and ``rank0_node_ip`` is the IP
        of node rank 0, which must be the Engine's node. None keeps the
        default: the Engine's bundle is node 0, then the other bundles in
        index order.
        """
        return None

    supports_mamba_extra_buffer: bool = False

    def supports_mamba_prefix_cache(self, model_config) -> bool:
        """Whether this model's recurrent backend can reuse prefix checkpoints.

        Called for models with recurrent state. Preserve the shared cache
        behavior by default; plugins may restrict their supported backends.
        """
        return True

    def validate_mamba_prefix_cache(self, view, hf_config=None) -> None:
        """Validate platform-specific recurrent prefix-cache constraints.

        ``hf_config`` is provided for extra-buffer strategies. The default
        adds no restrictions to the shared backend validation.
        """
        pass

    def apply_profile_request_defaults(self, req: ProfileReq) -> None:
        """Fill platform defaults for fields a profile request leaves unset.

        Called in the tokenizer process at the start of ``start_profile``,
        before core fills unset ``with_stack`` and ``record_shapes`` from
        ``SGLANG_PROFILE_WITH_STACK`` and ``SGLANG_PROFILE_RECORD_SHAPES``.
        Mutate ``req`` in place and leave explicitly set fields unchanged.
        """
        pass

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    def get_vendor_profiler(self, activity: str, context: VendorProfileContext):
        """Build an optional vendor profiler, with no work until start().

        The profiler owns its artifacts and implements stop(export=...) so
        rollback can release vendor resources without exporting a trace.
        Set `replaces_torch_profiler = True` on the returned profiler when it
        must run in place of the Torch collector.
        """
        return None

    def get_default_attention_backend(self) -> str:
        """Return the default attention backend name for this platform."""
        raise NotImplementedError

    def get_default_speculative_draft_attention_backend(self, algorithm: str) -> str:
        """Return the default draft attention backend for an algorithm."""
        raise NotImplementedError

    def get_default_vision_attention_backend(self) -> Optional[str]:
        """Default multimodal (ViT) attention backend; None keeps the built-in
        per-device choice in ``VisionAttention._determine_attention_backend``."""
        return None

    def get_mm_embed_policy_cls(self, *, default: type) -> type:
        """Class of the multimodal embed policy (``MultimodalEmbedPolicy``):
        how prefill encodes multimodal items and places their embeddings.
        ``default`` is the in-tree policy; a platform may return a subclass."""
        return default

    def get_scheduler_extension_cls(self) -> type:
        """Class of the per-scheduler backend collaborators (SchedulerExtension)."""
        from sglang.srt.managers.scheduler_components.backend_extension import (
            SchedulerExtension,
        )

        return SchedulerExtension

    def get_graph_runner_cls(self) -> Optional[type]:
        """Return the graph runner class, or None for the in-tree default.

        ``None`` means "no platform opinion": the caller falls back to the
        in-tree device-keyed selection. Adaptive speculative decoding also
        builds one target verify runner per step count from this class, passing
        ``attn_backend``, ``speculative_num_steps`` and
        ``speculative_num_draft_tokens`` as keyword arguments.
        """
        return None

    def get_full_graph_backend_cls(self) -> type[Any]:
        """Return the full device-graph backend class for this platform."""
        return None

    def get_moe_expert_executor_cls(
        self, context: MoeExpertExecutorContext
    ) -> Optional[type[torch.nn.Module]]:
        """Return a platform-specific MoE expert executor class.

        Returning ``None`` keeps SGLang's built-in MoE implementation. The
        returned class must accept the model's standard expert constructor
        arguments, expose a ``runner_backend`` attribute compatible with
        ``MoeRunnerBackendLike`` (or ``None``), and support the
        ``forward(hidden_states, topk_output)`` call. The model binds that
        backend to its ``TopK`` instance and remains responsible for producing
        ``topk_output``. Existing model loaders remain responsible for
        checkpoint loading, so the class must preserve the ``FusedMoE`` expert
        parameter ABI (``w13_*``/``w2_*`` names and their ``weight_loader``
        callbacks).

        Models opt into this hook individually; Gemma4 is currently the only
        caller that supplies ``MoeExpertExecutorContext``.
        """
        return None

    def get_weight_update_handlers(self) -> dict[str, Callable[..., Any]]:
        """Weight transports this platform serves through /plugin_weight_update, by name.

        A handler is the receive half of a weight update, like
        ``receive_weights_from_distributed``: ``handler(context=PluginWeightUpdateContext,
        payload=dict)`` runs on every TP rank inside a begin/end_weight_update session and
        returns the ``(name, tensor)`` pairs it received. The core loads them into the
        selected runners exactly as /update_weights_from_distributed does. A handler that
        writes parameters itself (through ``context.runners``) returns ``[]``, so
        end_weight_update runs post_load_weights, as after peer (p2p) writes. An exception
        on any rank fails the request on all ranks, after the ranks that succeeded have
        loaded their share, so the caller redoes the bucket or retires the engine; the
        transport owns its timeouts.
        """
        return {}

    def get_kv_pool_cls(self, *, kind: KVPoolKind) -> Optional[type]:
        """Return this platform's KV pool class for ``kind``, or None.

        The class must subclass the in-tree pool for that kind
        (``MHATokenToKVPool`` / ``MLATokenToKVPool`` / ``DSATokenToKVPool``)
        and is constructed by the configurator with exactly the keyword
        arguments the in-tree class receives, at every site the in-tree
        class is built (standalone, the SWA composite, the hybrid-linear
        full-attention leaf). Override ``_create_buffers`` to change how the
        backing storage is carved; the rest of the pool (addressing, index
        translation, PD registration) stays core's. ``None`` (the default)
        means the in-tree class, which allocates on ``device`` and is
        correct for any torch device.

        A platform that still overrides the removed
        ``get_{mha,mla,dsa}_kv_pool_cls`` hooks is served from them, with a
        deprecation warning.
        """
        hook = _LEGACY_KV_POOL_HOOKS[kind]
        legacy = getattr(self, hook, None)
        if legacy is None:
            return None
        key = (type(self), hook)
        if key not in _warned_legacy_kv_pool_hooks:
            _warned_legacy_kv_pool_hooks.add(key)
            logger.warning(
                "%s.%s() is deprecated and will be removed; override "
                "get_kv_pool_cls(kind=%r) instead.",
                type(self).__name__,
                hook,
                kind,
            )
        return legacy()

    def get_mha_kv_bytes_per_token(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        kv_cache_dtype: torch.dtype,
    ) -> Optional[int]:
        """Per-token, per-layer bytes of this platform's MHA pool; ``None`` means
        the generic ``num_kv_heads * (head_dim + v_head_dim) * itemsize``."""
        del num_kv_heads, head_dim, v_head_dim, kv_cache_dtype
        return None

    def get_mha_kv_pool_host_cls(self, device_pool) -> type:
        """Return the host (L2) MHA KV pool class matching ``device_pool``.

        Default: delegate to ``get_mha_host_pool_cls``, which picks the host
        pool class from the device pool's K/V dims (e.g. asymmetric vs. default
        layout). Platforms override this to return a device-specific host pool
        (e.g. TPU's fused host pool).
        """
        from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls

        buffer_info = device_pool.get_device_pool_infos()[0].buffer_info
        return get_mha_host_pool_cls(buffer_info)

    def get_device_pool_kv_host_cls(self, device_pool) -> Optional[type]:
        """Return a host (L2) KV pool class built from ``device_pool`` itself,
        for a device layout no buffer info describes; None builds the host
        pool from the device pool's buffer info."""
        return None

    def get_hicache_controller_cls(
        self, io_backend: str, *, default: type
    ) -> Optional[type]:
        """Return the HiCache controller class for ``io_backend``, or None for
        ``default``, the class ``create_for_backend`` was called on. A backend
        that needs its own controller (e.g. one with no device streams)
        returns a subclass of ``HiCacheController``."""
        return None

    def get_hicache_radix_cache_factory(
        self, ctx: TreeCacheBuildContext
    ) -> Optional[RadixCacheFactory]:
        """Return a factory for this platform's own HiCache prefix cache, or
        None for the built-in selection (``UnifiedRadixCache`` with HiCache).

        For an io backend whose host transfers need another tree. Asked by
        ``default_radix_cache_factory`` when hierarchical caching is on, after
        the LMCache, external-linker, pure-SWA, and FlexKV caches. The factory is
        called with ``ctx``, like one given to ``register_radix_cache_backend``,
        and registers the cache's layer transfer counter with
        ``ctx.tp_worker`` as the built-in path does.
        """
        return None

    def get_hybrid_cache_controller_cls(self, io_backend: str) -> Optional[type]:
        """Return the hybrid HiCache controller class for ``io_backend`` when
        it needs its own (e.g. a backend with no device streams); None uses the
        in-tree ``HybridCacheController``."""
        return None

    def get_hicache_explicit_size_context(self) -> AbstractContextManager[None]:
        """Scope host-pool construction for an explicit HiCache ratio or size.

        The context covers target and draft pools. By default, each host pool
        performs its own admission check; platforms may share a budget instead.
        Automatic sizing manages its own budget and does not call this hook.
        """
        return nullcontext()

    def get_mamba_pool_cls(self) -> type:
        """Return the recurrent (GDN / mamba) state pool class for this platform."""
        from sglang.srt.mem_cache.memory_pool import MambaPool

        return MambaPool

    def create_weight_update_receiver(
        self, backend: str, *, tp_rank: int
    ) -> Optional[WeightUpdateReceiver]:
        """A receiver for weight-update groups of this ``backend``; None means a torch.distributed group."""
        return None

    def get_paged_allocator_cls(self) -> Optional[type]:
        """Return the paged allocator class, or None for the in-tree default.

        Honored at every paged-allocator construction site, including
        inside ``SWATokenToKVPoolAllocator``. The in-tree allocator already
        falls back to torch-native kernels when ``capabilities.supports_triton``
        is False, so most platforms need no override.
        """
        return None

    def get_pool_configurator_cls(
        self,
        kvc: KVCacheConfigurator,
        *,
        default: type[MemoryPoolConfigurator],
    ) -> Optional[type[MemoryPoolConfigurator]]:
        """Return the pool configurator class for ``kvc``, or None for ``default``.

        The configurator turns the profiled KV budget into pool sizes: what a
        token costs in each pool and what comes off the budget first.
        ``default`` is the in-tree class chosen for ``kvc``
        (``DefaultPoolConfigurator``, ``HybridSWAPoolConfigurator``, ...). A
        platform whose KV pool (``get_kv_pool_cls``) stores a token in a
        different number of bytes, or keeps fixed buffers beside it, returns a
        subclass, usually of ``default``. ``None`` (the default) keeps
        ``default``.

        The class is constructed as ``cls(kvc)`` where a configurator sizes
        the KV pools: the split of the profiled budget, its re-derivation
        under a token cap, the ``max_running_requests`` finalization, and the
        KV estimate of paged-experts auto sizing. Sizing that does not use a
        configurator, such as the unified-memory storage plan or the replay of
        a recorded pool configuration, does not consult it. A subclass
        keeps the base contract: ``calculate_pool_sizes_from_max_tokens``
        returns at most the tokens it is given, and
        ``finalize_with_max_running_requests`` returns the final config.
        """
        return None

    def unified_kv_pool_enabled(self, kvc) -> bool:
        """Whether ``kvc`` builds this platform's unified KV pool, whose
        full-attention and sliding-window layers share pages."""
        return False

    def create_memory_pool_configurator(self, kvc):
        """Return a platform-specific ``MemoryPoolConfigurator`` for ``kvc``, or ``None``."""
        return None

    def build_swa_kv_pool(
        self,
        kvc,
        *,
        full_max_total_num_tokens: int | None,
        swa_max_total_num_tokens: int | None,
    ):
        """Build a platform-specific hybrid SWA KV pool for ``kvc``, or ``None``."""
        return None

    def build_swa_kv_pool_allocator(
        self,
        kvc,
        *,
        sizes,
        token_to_kv_pool,
        req_to_token_pool,
        need_sort: bool,
    ):
        """Build a platform-specific hybrid SWA KV pool allocator for ``kvc``, or ``None``."""
        return None

    def get_zigzag_cp_strategy_cls(self) -> type:
        """Return the zigzag prefill context-parallel strategy class."""
        from sglang.srt.layers.cp.zigzag import ZigzagCPStrategy

        return ZigzagCPStrategy

    def runs_eager_extend_cp(self) -> bool:
        """Whether the eager runner shards a context-parallel extend itself."""
        return True

    def get_compile_backend(self, mode: str | None = None) -> str:
        """Return the compilation backend identifier.

        ``mode`` is an optional hint for the platform (e.g. "npugraph_ex").
        """
        return "inductor"

    def get_batch_input_device(self, batch) -> Optional[str]:
        """Placement of host-created forward inputs before backend preparation.

        None preserves each caller's normal device. Scheduler state and
        device-produced tokens keep their own devices.
        """
        return None

    def supports_torch_compile(self) -> bool:
        """Whether this platform consumes annotation-driven compile policies."""
        return False

    def narrows_padded_extend_attention(self) -> bool:
        """Whether attention runs on only the real rows of an extend batch MLP
        sync padded. False for a platform that compiles the padded batch whole
        with attention metadata covering the padded rows."""
        return True

    def get_traced_rank(
        self, rank: int, *, group_size: int | None = None
    ) -> torch.Tensor | None:
        """Return the traced rank, optionally within a contiguous parallel group."""
        return None

    def slice_tensor_for_rank(
        self, tensor: torch.Tensor, dim: int, parts: int, rank: int
    ) -> torch.Tensor:
        """Select one evenly divided tensor shard for this rank."""
        assert tensor.shape[dim] % parts == 0
        return tensor.split(tensor.shape[dim] // parts, dim=dim)[rank].contiguous()

    def get_piecewise_backend_cls(self) -> Optional[type]:
        """Return the piecewise compilation backend class, or None for the
        in-tree device-keyed default."""
        return None

    def get_speculative_cache_locs_fn(
        self,
    ) -> Optional[Callable[..., torch.Tensor]]:
        """Return a platform implementation for speculative KV-cache locations."""
        return None

    def get_speculative_worker_cls(self, algorithm: str) -> Optional[type]:
        """Return a worker class replacing the built-in one, or None to keep it.

        Consulted for every speculative algorithm on out-of-tree platforms. The
        class is constructed with the built-in worker's keyword arguments, must
        expose the same scheduler-facing interface, and must reject flags it
        cannot serve (for example multi-layer EAGLE).
        """
        return None

    def get_speculative_graph_runner_cls(
        self, algorithm: str, phase: str
    ) -> Optional[type]:
        """Return the EAGLE draft graph runner for ``phase``; None runs it eagerly.

        ``phase`` is ``"draft_decode"`` or ``"draft_extend"``; the class is
        constructed like the built-in runner for that phase. Not consulted when
        ``capabilities.graph_capture`` is False.
        """
        return None

    def get_quantization_config(
        self, quantization: str
    ) -> Optional[Type[QuantizationConfig]]:
        """Return hardware-specific quantization config for the specific
        quantization scheme, raise an error if not supported or return None
        to use the default config."""
        return None

    def get_lm_head_row_bucket_fn(self) -> Optional[Callable[[int], int]]:
        """Return the row count an eager LM head runs ``rows`` rows at, or None.

        For platforms whose eager ops compile one program per input shape:
        ``LogitsProcessor`` zero-pads the LM-head rows to ``fn(rows)`` outside
        ``torch.compile`` and slices the logits back to ``rows``, so a batch
        that drains one request at a time compiles a few programs, not one per
        size. Read once per ``LogitsProcessor``; None keeps every row count.
        """
        return None

    def get_w8a8_block_fp8_linear_fn(
        self, *, weight_block_size: Optional[list[int]], act_scale_ue8m0: bool
    ) -> Optional[Callable[..., torch.Tensor]]:
        """Return this platform's W8A8 block-FP8 dense linear, or None to keep
        the built-in choice.

        Asked by ``dispatch_w8a8_block_fp8_linear`` once per quantization
        method, before ``--fp8-gemm-backend`` is read. The function takes the
        built-in kernels' arguments ``(input, weight, block_size, weight_scale,
        input_scale=None, bias=None)``. ``weight_block_size`` is None when the
        caller does not know the layout yet.
        """
        return None

    # ------------------------------------------------------------------
    # Speculative decoding support (safe conservative defaults)
    # ------------------------------------------------------------------

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        """Whether this platform supports the named speculative algorithm."""
        return False

    def supports_speculative_draft_attention_backend(
        self, algorithm: str, backend: str
    ) -> bool:
        """Whether this platform supports a draft backend for an algorithm."""
        return False

    def supports_speculative_dp_attention(self, algorithm: str) -> bool:
        """Whether this platform serves the named speculative algorithm under DP attention.

        Consulted only where core rejects an algorithm with DP attention by default.
        """
        return False

    def support_mamba_cache_extra_buffer(self) -> bool:
        """Whether this out-of-tree platform supports Mamba cache snapshots."""
        return False

    def supports_kv_cache_dtype(self, kv_cache_dtype: str) -> bool:
        """Whether this out-of-tree platform serves a platform-registered KV
        cache dtype.

        Consulted only for ``--kv-cache-dtype`` values added with
        ``register_kv_cache_dtype`` and only on out-of-tree platforms; in-tree
        platforms always reject those values, and built-in dtypes are validated
        as before. Return True only if the pools this platform returns from
        ``get_kv_pool_cls`` store the format and its own attention backend reads
        it: in-tree pools and attention backends have no path for it. The pool
        is constructed with the registered storage dtype and reads the format
        from the ``kv_cache_dtype`` server argument. Core rejects a model that
        builds a pool kind this platform does not provide (a hybrid DSA model
        with sliding-window layers builds both ``dsa`` and ``mla`` pools), and PD
        disaggregation, hierarchical cache, LMCache and
        ``--prefill-only-disable-kv-cache``. The platform must reject any pool
        kind it provides but cannot serve with the format, which core cannot
        detect, and any head size or feature it cannot serve.
        """
        return False

    def supports_spec_mixed_verify_dp(self, algorithm: str) -> bool:
        """Whether this platform's spec worker runs mixed prefill + verify steps
        under DP attention (sglang.srt.speculative.mixed_verify) for the algorithm
        when --enable-mixed-chunk is set."""
        return False

    def extend_host_fast_enabled(self) -> bool:
        """Whether host-only extend chunk prep and long-prompt admission fast
        paths are active for this platform."""
        return False

    # ------------------------------------------------------------------
    # Distributed
    # ------------------------------------------------------------------

    def get_group_coordinator_device(self, local_rank: int) -> torch.device:
        """Return the device a ``GroupCoordinator`` binds to on this rank.

        Consulted only for out-of-tree platforms; in-tree devices are resolved
        in ``parallel_state``. The default is CPU, which is what an unknown
        device got before this hook existed.
        """
        import torch

        return torch.device("cpu")

    def supports_decode_context_parallel(self) -> bool:
        """Whether this platform runs decode context parallelism; CUDA, HIP and
        NPU are accepted by initialize_model_parallel directly."""
        return False

    def dcp_shards_every_kv_pool(self) -> bool:
        """Whether decode context parallelism widens every KV allocator (SWA
        included) by attn_dcp_size and shards every layer's K/V heads across
        attn_tp_size // attn_dcp_size, not only the full-attention paged pool."""
        return False

    def pcp_ring_enabled(self) -> bool:
        """Whether prefill context parallelism runs in ring mode: the KV cache
        is striped like DCP over the attention cp group."""
        return False

    def dcp_draft_pool_uses_token_pages(self) -> bool:
        """Whether a speculative draft's KV pool, which is unsharded and spans
        the allocator's widened locs under decode context parallelism, pages
        that space at ``page_size`` rather than ``page_size * attn_dcp_size``.
        The pool then pads ``attn_dcp_size - 1`` extra pages for the allocator's
        reserved widened page 0 (KVCacheConfigurator.pool_pad_tokens)."""
        return False

    def dcp_shards_dsa_draft(self) -> bool:
        """Whether a DSA EAGLE/NEXTN draft shards its KV like the DCP target."""
        return False

    def dcp_replicates_q_heads(self) -> bool:
        """Whether ``--dcp-replicate-q-proj`` applies to GQA/MHA attention."""
        return False

    def runs_mla_dcp_in_model(self) -> bool:
        """Whether the MLA model forward runs decode context parallelism itself
        (query all-gather, extend KV gather, log-sum-exp merge). False when the
        attention backend does all three inside its own forward."""
        return True

    def uses_gpu_deepseek_dsa_defaults(self) -> bool:
        """Whether DeepSeek DSA argument resolution applies CUDA/ROCm GPU defaults.

        Platforms that resolve DeepSeek DSA in their own platform hook (e.g. TPU)
        override this to False.
        """
        return True

    # TODO(yinlin09): needs an upstream seam issue; carry it as a sglang_tpu/hooks/
    # entry until the seam PR merges upstream.
    def supports_moe_dp_pipeline_stages(self) -> bool:
        """Whether a pipeline stage may replicate its experts over its own
        devices (--moe-dp-size > 1 with --pp-size > 1)."""
        return False

    def keeps_swa_index_mapping_on_host(self) -> bool:
        """Whether the SWA allocator's full-to-SWA index mapping is host-resident,
        so SWA segment frees require host indices."""
        return False

    def swa_pool_page_multiple(self) -> int:
        """The page count a hybrid-SWA window pool must be a multiple of: a
        request-cap pool rounds up to it, a ratio-sized pool rounds down."""
        return 1

    def swa_window_page_size(
        self, *, attention_backends: tuple, full_page_size: int
    ) -> int:
        """The hybrid-SWA window sub-allocator's page, in allocator locations.

        Return a page finer than ``full_page_size`` (it must divide it) only when
        every backend in ``attention_backends`` (the prefill, decode pair) looks up
        each window page through its own ``full_to_swa_index_mapping`` slot. A
        backend that reads one slot per full page serves wrong window KV under a
        finer page. The pair is the target's; a finer page refuses speculative
        decoding at startup.
        """
        return full_page_size

    def swa_window_page_pd_transfer(self, *, transfer_backend: str) -> bool:
        """Whether P/D over ``transfer_backend`` serves the finer window page
        that ``swa_window_page_size`` returns: transfers, decode preallocation
        and accounting at that page. The in-tree transfer backends stride the
        window buffer at the full page, so a finer page refuses P/D unless the
        platform waives it here. The in-tree decode queue still charges window
        preallocations at the full page, which over-reserves but stays safe.
        """
        return False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """One-time backend initialization.  Called in each worker."""
        pass

    def process_model_after_loading(self, model: torch.nn.Module) -> None:
        """Called at the end of a model's ``post_load_weights``, after its own
        post-load fixups and before graph capture or torch.compile. Platforms
        bind kernel-specific weights here. It can run more than once per model
        (from ``load_weights``, a multimodal wrapper or a weight update), so
        implementations must be idempotent."""
        pass

    def get_group_coordinator_cls(self) -> Type[GroupCoordinator]:
        """Coordinator used for WORLD and model-parallel groups."""
        # parallel_state imports the platform registry during initialization.
        from sglang.srt.distributed.parallel_state import GroupCoordinator

        return GroupCoordinator

    def prepare_worker(
        self, server_args, tp_rank: int, pp_rank: int, dp_rank: Optional[int]
    ) -> None:
        """Bootstrap the backend in a scheduler worker process (its coordinates,
        per-rank environment and runtime), before distributed initialization and
        plugin loading. Every platform's worker calls it."""
        pass

    def on_warmup_complete(self) -> None:
        """Called once on the scheduler thread, the first time it goes idle after
        a forward (the server warmup request has drained). Platforms that
        compile ahead of serving freeze or monitor compilation here."""
        pass

    def get_compilation_cache_misses(self) -> Optional[int]:
        """Return a monotonic platform compilation-cache miss counter.

        A platform may return ``None`` when its runtime exposes no such
        counter. Implementations should not synchronize device execution.
        """
        return None

    def get_recompilation_counters(self) -> dict[str, Any]:
        """Return platform-specific serving-time compilation counters for internal state readback."""
        return {}

    # TODO(yinlin09): needs an upstream seam issue; carry it as a sglang_tpu/hooks/
    # entry until the seam PR merges upstream.
    def prepare_model_parallel_groups(self) -> None:
        """Called on every rank once the model-parallel groups are built,
        before their first collective."""
        pass

    def post_load_model(self, model: torch.nn.Module) -> None:
        """Called once after the model's weights are loaded, in the worker.

        The place to relocate parameters, swap quant methods, or install
        forward hooks on an in-tree model class; mutate ``model`` in place.
        """
        pass

    # ------------------------------------------------------------------
    # BaseFusedOp integration
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        """Return the dispatch key name for BaseFusedOp
        (``sglang.kernels.fused_op``).

        Determines which ``forward_<key>()`` method is selected on an
        out-of-tree platform. E.g. "cuda", "npu", "hip", "xpu", "cpu".
        Forwards registered via ``BaseFusedOp.register_oot_forward`` with
        this key take precedence over the method lookup.
        """
        return "native"


def require_out_of_tree_impl(
    platform: SRTPlatform, *, hook: str, subsystem: str
) -> None:
    """Reject "no platform opinion" from an out-of-tree platform; no-op in-tree."""
    if not platform.is_out_of_tree():
        return
    raise NotImplementedError(
        f"Out-of-tree platform {type(platform).__name__} (device "
        f"{platform.device_name!r}) provides no {subsystem}. Override "
        f"{hook} on your SRTPlatform subclass: the in-tree fallback is "
        f"device-keyed and would hand this device the CUDA implementation."
    )


def reject_out_of_tree_path(platform: SRTPlatform, *, subsystem: str) -> None:
    """Reject an in-tree-only path that has no platform seam; no-op in-tree."""
    if not platform.is_out_of_tree():
        return
    raise NotImplementedError(
        f"Out-of-tree platform {type(platform).__name__} (device "
        f"{platform.device_name!r}) reached {subsystem}, which has no platform "
        f"seam yet and would otherwise build in-tree classes that assume CUDA."
    )
