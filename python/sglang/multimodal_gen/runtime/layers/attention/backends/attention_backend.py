# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/attention/backends/abstract.py

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Generic, Literal, Self, TypeVar

import torch

from sglang.kernels.kernel_api_logging import wrap_method_with_debug_kernel_once
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


@dataclass(frozen=True)
class AttentionRequirements:
    """Semantic attention operations required by a caller."""

    packed_varlen: bool = False


def trailing_padding_used_len(
    total_tokens: int,
    max_seqlen: int,
    bounds: tuple[int, ...],
) -> int | None:
    """Return the live prefix length for a packed, padded single sequence."""
    if len(bounds) != 3:
        return None
    start, used, total = bounds
    if start != 0 or used >= total or total != total_tokens or used != max_seqlen:
        return None
    return used


class AttentionBackend(ABC):
    """Abstract class for attention backends."""

    @staticmethod
    @abstractmethod
    def get_enum() -> AttentionBackendEnum:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImpl"]:
        raise NotImplementedError

    @classmethod
    def supports_packed_varlen(cls) -> bool:
        return cls.get_impl_cls().forward_varlen is not AttentionImpl.forward_varlen

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        """Whether this backend can serve as the ring-attention kernel; the
        per-hop online-softmax merge needs the kernel's softmax LSE."""
        return False

    @classmethod
    def unsupported_requirements(
        cls, requirements: AttentionRequirements
    ) -> tuple[str, ...]:
        if requirements.packed_varlen and not cls.supports_packed_varlen():
            return ("packed varlen attention",)
        return ()

    @staticmethod
    @abstractmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return None


@dataclass
class AttentionMetadata:
    """Attention metadata for prefill and decode batched together."""

    # Current step of diffusion process
    current_timestep: int


T = TypeVar("T", bound=AttentionMetadata)


class AttentionMetadataBuilder(ABC, Generic[T]):
    """Abstract class for attention metadata builders."""

    @abstractmethod
    def build(
        self,
        **kwargs: dict[str, Any],
    ) -> AttentionMetadata:
        """Build attention metadata with on-device tensors."""
        raise NotImplementedError


QKWeights = tuple[torch.Tensor, ...]
RoPEStyle = Literal["neox", "interleaved"]


class AttentionImpl(ABC, Generic[T]):
    supports_qk_norm_config = False

    # forward_varlen reads a packed [0, used, total] layout's live length from
    # cu_seqlens on device, so callers may pass no host bounds.
    trailing_padding_on_device: bool = False

    @abstractmethod
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        raise NotImplementedError

    @classmethod
    def configure_qk_norm(
        cls,
        *,
        layers: list[tuple[Self, QKWeights, QKWeights]],
        rope_dim: int,
        rope_style: RoPEStyle,
    ) -> None:
        """Specialize a group of (implementation, Q weights, K weights) before first use."""

    def validate_weight_update(self) -> None:
        """Reject replacement if this implementation requires static weights."""

    def preprocess_qkv(self, qkv: torch.Tensor, attn_metadata: T) -> torch.Tensor:
        """Preprocess QKV tensor before performing attention operation.

        Default implementation returns the tensor unchanged.
        Subclasses can override this to implement custom preprocessing
        like reshaping, tiling, scaling, or other transformations.

        Called AFTER all_to_all for distributed attention

        """
        return qkv

    def postprocess_output(
        self,
        output: torch.Tensor,
        attn_metadata: T,
    ) -> torch.Tensor:
        """Postprocess the output tensor after the attention operation.

        Default implementation returns the tensor unchanged.
        Subclasses can override this to implement custom postprocessing
        like untiling, scaling, or other transformations.

        Called BEFORE all_to_all for distributed attention

        """

        return output

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: T,
    ) -> bool:
        """Write what ``forward`` returns into ``out`` (any token stride), or with
        ``out=None`` only answer; False, having written nothing, when this
        backend cannot serve these inputs that way."""
        return False

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement packed varlen attention"
        )

    def forward_ring_kv_chunk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend local queries to one rotated KV chunk for ring merging.

        Inputs use packed ``[T, H, D]`` layout. The returned attention output
        has the query shape and softmax LSE uses ``[H, Tq]`` layout.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement ring KV-chunk attention"
        )

    def forward_ring_resume(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_info: torch.Tensor,
        carry: Any = None,
    ) -> tuple[torch.Tensor, Any]:
        """Attend to one shard of all-gathered K/V, resuming the softmax.

        ``query`` is heads-major ``[B, H, S, D]``; ``key``/``value`` stack the
        gathered shards ``[N, H_kv, S_kv, D]``. ``kv_info`` is a device int32
        ``[row offset, real keys]``: the shard's rows of the batch-flattened
        stack, and how many of its leading keys are real. ``carry`` is the
        previous step's second return value; the returned output is attention
        over every shard visited so far. Rank-dependent choices travel in
        ``kv_info``, so every rank runs the same program.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement all-gather ring attention"
        )

    @classmethod
    def supports_ring_resume(cls) -> bool:
        return cls.forward_ring_resume is not AttentionImpl.forward_ring_resume


class QKNormBatch:
    """Collect loaded per-head RMSNorm multipliers for one initialization pass."""

    def __init__(self) -> None:
        self._groups: defaultdict[
            tuple[type[AttentionImpl], int, RoPEStyle],
            list[tuple[AttentionImpl, QKWeights, QKWeights]],
        ] = defaultdict(list)

    def add(
        self,
        impl: AttentionImpl,
        *,
        q_weights: QKWeights,
        k_weights: QKWeights,
        rope_dim: int,
        rope_style: RoPEStyle,
    ) -> None:
        """Include every stream's effective multipliers before norm-preserving RoPE."""
        if impl.supports_qk_norm_config:
            self._groups[type(impl), rope_dim, rope_style].append(
                (impl, q_weights, k_weights)
            )

    def configure(self) -> None:
        for (backend, dim, style), layers in self._groups.items():
            backend.configure_qk_norm(layers=layers, rope_dim=dim, rope_style=style)
        self._groups.clear()


def wrap_attention_impl_forward(attn_impl: AttentionImpl) -> AttentionImpl:
    return wrap_method_with_debug_kernel_once(
        attn_impl,
        "forward",
        op_name=f"diffusion.attn_impl.{attn_impl.__class__.__name__}.forward",
    )
