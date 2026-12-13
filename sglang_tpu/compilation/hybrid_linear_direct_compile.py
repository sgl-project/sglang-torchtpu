"""direct_compile inputs for hybrid full + linear attention (GDN/KDA) models.

HybridLinearAttnBackend has no forward_metadata of its own and the linear state
lives outside the KV pool, so both children's metadata and the TpuMambaPool
tensors are lifted here as graph inputs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    KVCache,
    ReqToTokenPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang_tpu.attention_gdn_pallas import GdnTracedMetadata, TpuGDNAttnBackend
from sglang_tpu.mamba_pool import TpuMambaPool

# PLE side-state pools of the request table and their tensor attributes.
_PLE_STATE_ATTRS = (
    ("short_conv_pool", ("conv_state", "intermediate_conv_state")),
    ("ngram_pool", ("context", "intermediate_context")),
)


def _ple_state_slots(
    req_to_token_pool: HybridReqToTokenPool,
) -> tuple[tuple[Any, str], ...]:
    """(pool, attribute) of each allocated PLE side-state tensor; none without PLE."""
    slots = []
    for pool_name, attrs in _PLE_STATE_ATTRS:
        pool = getattr(req_to_token_pool, pool_name)
        if pool is None:
            continue
        slots += [(pool, attr) for attr in attrs if getattr(pool, attr) is not None]
    return tuple(slots)


class HybridLinearKVPoolState:
    """KVPool over the full-attention KV buffers, the linear-attention state and
    the PLE side states (short conv, N-gram context) the forward reads and writes."""

    def __init__(
        self,
        *,
        full_kv_pool: KVCache,
        mamba_pool: TpuMambaPool,
        ple_state_slots: tuple[tuple[Any, str], ...] = (),
    ) -> None:
        self._full_kv_pool = full_kv_pool
        self._mamba_pool = mamba_pool
        self._ple_state_slots = ple_state_slots

    def get_state(self) -> list[torch.Tensor]:
        return [
            *self._full_kv_pool.get_state(),
            *self._mamba_pool.get_state(),
            *(getattr(pool, attr) for pool, attr in self._ple_state_slots),
        ]

    def set_state(self, state: list[torch.Tensor]) -> None:
        num_full = len(self._full_kv_pool.get_state())
        num_ple = len(self._ple_state_slots)
        num_linear = len(state) - num_full - num_ple
        self._full_kv_pool.set_state(state[:num_full])
        self._mamba_pool.set_state(state[num_full : num_full + num_linear])
        for (pool, attr), tensor in zip(
            self._ple_state_slots, state[num_full + num_linear :], strict=True
        ):
            setattr(pool, attr, tensor)


def hybrid_linear_kv_pool_state(
    *, full_kv_pool: KVCache, req_to_token_pool: ReqToTokenPool
) -> HybridLinearKVPoolState:
    # The GDN layers read state through the request pool, so lift that one.
    assert isinstance(req_to_token_pool, HybridReqToTokenPool)
    mamba_pool = req_to_token_pool.mamba_pool
    assert isinstance(mamba_pool, TpuMambaPool), type(mamba_pool)
    # MHA, a hybrid SWA pool, or the split MLA pool of a hybrid DSA model (GLM-5.3-Flash).
    assert isinstance(full_kv_pool, KVCache), type(full_kv_pool)
    return HybridLinearKVPoolState(
        full_kv_pool=full_kv_pool,
        mamba_pool=mamba_pool,
        ple_state_slots=_ple_state_slots(req_to_token_pool),
    )


def linear_attention_extra_tensor_attrs(model: nn.Module) -> tuple[str, ...]:
    """Paths of the non-parameter tensors linear-attention layers read.

    The TPU KDA binding (hooks/kda_weights.py, kimi_k3) attaches a packed
    kernel operand to each layer as a plain attribute, so direct_compile must
    be told to lift it.
    """
    return tuple(
        f"{name}.packed_kernel_weights"
        for name, module in model.named_modules()
        if isinstance(module, RadixLinearAttention)
        and isinstance(getattr(module, "packed_kernel_weights", None), torch.Tensor)
    )


class ConvStateModule(nn.Module):
    """A module that mutates TpuMambaPool conv state without a RadixLinearAttention."""


def has_linear_attention(model: nn.Module) -> bool:
    return any(
        isinstance(module, (RadixLinearAttention, ConvStateModule))
        for module in model.modules()
    )


_CONV_SUBMODULE_NAMES = ("conv1d", "qkv_conv1d")


def _conv_weight_owners(
    model: nn.Module,
) -> list[tuple[RadixLinearAttention, nn.Module]]:
    """Each RadixLinearAttention with the conv1d module its conv_weights views."""
    modules = dict(model.named_modules())
    owners = []
    for name, module in modules.items():
        if not isinstance(module, RadixLinearAttention):
            continue
        if "conv_weights" in module._parameters:
            # The TPU KDA binding (hooks/kda_weights.py) assigns the conv
            # parameter itself, which registers it as an alias that
            # direct_compile already reparametrizes; nothing to re-derive.
            continue
        parent = modules[name.rpartition(".")[0]]
        # GDN layers call it conv1d; KDA layers fuse q/k/v into qkv_conv1d.
        conv_name = next((n for n in _CONV_SUBMODULE_NAMES if hasattr(parent, n)), None)
        if conv_name is None:
            raise NotImplementedError(
                f"direct_compile found none of {_CONV_SUBMODULE_NAMES} next to {name}."
            )
        conv1d = parent.get_submodule(conv_name)
        # conv1d.weight is already the trace placeholder here, so match by size.
        if (
            not isinstance(module.conv_weights, torch.Tensor)
            or module.conv_weights._base is None
            or module.conv_weights.numel() != conv1d.weight.numel()
        ):
            raise NotImplementedError(
                f"direct_compile expects {name}.conv_weights to view conv1d.weight."
            )
        owners.append((module, conv1d))
    return owners


@contextmanager
def bind_traced_conv_weights(model: nn.Module) -> Iterator[None]:
    """Re-derive conv_weights from the traced conv1d weight, so no view enters the graph."""
    owners = _conv_weight_owners(model)
    eager_views = [attn.conv_weights for attn, _ in owners]
    for attn, conv1d in owners:
        attn.conv_weights = conv1d.weight.view(attn.conv_weights.shape)
    try:
        yield
    finally:
        for (attn, _), view in zip(owners, eager_views):
            attn.conv_weights = view


def _linear_backend(backend: HybridLinearAttnBackend) -> TpuGDNAttnBackend:
    linear = backend.linear_attn_backend
    assert isinstance(linear, TpuGDNAttnBackend), type(linear)
    return linear


def traced_attention_metadata(backend: AttentionBackend) -> Any:
    """The attention metadata direct_compile passes as graph inputs."""
    if isinstance(backend, HybridLinearAttnBackend):
        return (
            backend.full_attn_backend.forward_metadata,
            _linear_backend(backend).traced_metadata(),
        )
    return backend.forward_metadata


@contextmanager
def bind_traced_attention_metadata(
    backend: AttentionBackend, metadata: Any, forward_mode: ForwardMode
) -> Iterator[None]:
    """Install traced_attention_metadata's graph inputs while tracing."""
    if not isinstance(backend, HybridLinearAttnBackend):
        with backend.bind_forward_metadata(metadata, forward_mode):
            yield
        return
    full_metadata, linear_metadata = metadata
    assert isinstance(linear_metadata, GdnTracedMetadata)
    with (
        backend.full_attn_backend.bind_forward_metadata(full_metadata, forward_mode),
        _linear_backend(backend).bind_traced_metadata(linear_metadata),
    ):
        yield
