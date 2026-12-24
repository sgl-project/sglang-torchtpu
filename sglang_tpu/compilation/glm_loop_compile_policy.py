# SPDX-License-Identifier: Apache-2.0
"""TPU compile policy for GLM LoopLM (``GlmLoopForConditionalGeneration``).

The whole model forward is one compiled boundary, as the generic fallback
compiles it. Under ``--tpu-compile-tracer direct`` every Tensor the forward
reads must be a graph input; this model also reads Tensors held as plain
attributes (MLA's absorbed ``w_kc``/``w_vc``, the router's correction-bias
references, quantization scales set after loading), so the policy lists them.

A server that builds the vision tower (no ``--language-model-only``) embeds
every EXTEND batch outside the graph, in ``prepare_forward_batch``: core's
multimodal routine merges the image / video rows (the tower runs on its own
per-bucket programs, ``glm5_next_vit_tpu_compile_runner``) and the boundary
takes the result as ``input_embeds``. Text-only prefills take the same path,
so the extend graphs stay one family; decode and MTP verify keep token ids.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from typing import Any, Optional

import msgspec
import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded

_MODULE_REGISTRIES = frozenset(("_parameters", "_buffers", "_modules"))
# Extend warmup variant whose input_embeds prepare_forward_batch builds.
_MM_EMBEDS = "mm_embeds"
_EMBEDDED_MODES = (ForwardMode.EXTEND, ForwardMode.MIXED)
# Image rows of the warmup prefill; arbitrary, the placement ops are shaped by
# the token bucket, not by the image size.
_WARMUP_IMAGE_TOKENS = 64


def _is_device_tensor(value) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "tpu"


def _is_config_container(value) -> bool:
    return (
        dataclasses.is_dataclass(value) and not isinstance(value, type)
    ) or isinstance(value, msgspec.Struct)


def _fields(value):
    if isinstance(value, msgspec.Struct):
        return ((name, getattr(value, name)) for name in value.__struct_fields__)
    return ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))


def plain_tensor_attr_paths(root: nn.Module) -> tuple[str, ...]:
    """Dotted paths, relative to ``root``, of TPU Tensors held as plain attributes.

    Covers module attributes and the fields of config containers (dataclasses
    and msgspec Structs, e.g. a TopK config) one level below a module; live
    runtime objects a module may reference are not scanned. A Tensor reachable
    twice is listed once per (holder, attribute) so tracing swaps every reference.
    """
    paths, seen = [], set()

    def add(holder, attr, path):
        if (id(holder), attr) not in seen:
            seen.add((id(holder), attr))
            paths.append(path)

    for module_name, module in root.named_modules(remove_duplicate=False):
        prefix = f"{module_name}." if module_name else ""
        for attr, value in vars(module).items():
            if attr in _MODULE_REGISTRIES or isinstance(value, nn.Module):
                continue
            if _is_device_tensor(value):
                add(module, attr, prefix + attr)
            elif _is_config_container(value):
                for inner, inner_value in _fields(value):
                    if _is_device_tensor(inner_value):
                        add(value, inner, f"{prefix}{attr}.{inner}")
    return tuple(paths)


class GlmLoopDecoderTpuCompilePolicy(DecoderTpuCompilePolicy):
    """Whole-model GLM LoopLM decoder policy.

    ``spmd_safe`` declares the traced graphs identical across the TP ranks of
    the tp8 single-host recipe, so ``--use-spmd-compile`` compiles each warmup
    once; ``VERIFY_SPMD_SAFE=1`` checks that before the recipe enables it.
    """

    spmd_safe = True
    direct_compile_prune_unused_inputs = (
        os.environ.get("SGLANG_TPU_GLM_LOOP_PRUNE_UNUSED_INPUTS", "0") == "1"
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        runner = self.model_runner
        # The target of a server that runs the vision tower; the MTP draft
        # (no tower) takes the target's merged rows instead.
        self._embeds_extend_outside_graph = (
            runner is not None
            and not runner.is_draft_worker
            and runner.model.visual is not None
        )

    def get_model_extra_tensor_attrs(self) -> tuple[str, ...]:
        return plain_tensor_attr_paths(self.model_runner.model)

    def _extend_input_variants(self) -> tuple[str, ...]:
        if self._embeds_extend_outside_graph:
            return (_MM_EMBEDS,)
        return super()._extend_input_variants()

    def _make_warmup_inputs(self, *, variant: str = "plain", **kwargs: Any):
        # prepare_forward_batch embeds the warmup batch as it embeds serving ones.
        if variant == _MM_EMBEDS:
            variant = "plain"
        return super()._make_warmup_inputs(variant=variant, **kwargs)

    def prepare_forward_batch(self, forward_batch: ForwardBatch) -> None:
        super().prepare_forward_batch(forward_batch)
        if self._embeds_extend_outside_graph:
            embed_extend_outside_graph(self.model_runner.model, forward_batch)

    def keeps_padded_mm_embeds(self, batch: ForwardBatch) -> bool:
        # The MTP draft reads them beside the target hidden, which a HOST_PADDED
        # extend keeps at the token bucket (finalize_forward_batch).
        info = batch.sampling_info
        return (
            info is not None
            and is_host_padded(info)
            and not batch.forward_mode.is_target_verify()
        )

    def precompile(self) -> list[PendingCall]:
        pending = super().precompile()
        if self._embeds_extend_outside_graph:
            pending.append(PendingCall(self._warmup_mm_embed_ops))
            pending.append(PendingCall(self._warmup_rpa_distributions))
        return pending

    def _warmup_rpa_distributions(self) -> None:
        """Upload the RPA ``distribution`` of every live row count at boot.

        Serving creates one per new (is_decode, live count) key, an eager H2D
        that torch_tpu fuses with whatever eager ops are pending. After an
        image prefill those differ from a text server's, and one such first
        upload (TARGET_VERIFY, 8 live rows, mixed image + text) compiled at
        serving time.
        """
        from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend

        runner = self.model_runner
        assert self.b_bucketer is not None
        max_live = min(runner.max_running_requests, self.b_bucketer.max_val)
        device = torch.empty(0, device=runner.device).device
        backends = (
            runner.attn_backend,
            runner.decode_attn_backend,
            *(runner.decode_attn_backend_group or ()),
        )
        for backend in {id(b): b for b in backends}.values():
            if not isinstance(backend, BaseTpuPallasRpaAttnBackend):
                continue
            for is_decode in (False, True):
                for live in range(1, max_live + 1):
                    backend._get_cached_rpa_distribution(is_decode, live, device)
        torch.accelerator.synchronize()

    def _warmup_mm_embed_ops(self) -> None:
        """An image prefill's eager ops at each extend token bucket, through the
        serving routine (the ViT has its own warmed programs, so it is stubbed)."""
        assert self.t_bucketer is not None
        cap = self._extend_compile_cap()
        with _boot_mm_embedding_cache(), torch.no_grad():
            for num_tokens in self.t_bucketer.buckets:
                if num_tokens < cap:
                    continue
                batch = self._make_dummy_forward_batch(
                    num_tokens=num_tokens, bs=cap, mode=ForwardMode.EXTEND
                )
                warm_image_prefill(self.model_runner.model, batch)
                # Serving hands these to the compiled forward, which runs them first.
                torch.accelerator.synchronize()


@contextlib.contextmanager
def _boot_mm_embedding_cache():
    """The multimodal embedding cache for a warmup that runs at boot.

    Warmups run in Scheduler.init_model_worker, before build_kv_cache creates
    the serving cache: lend an empty one of the serving size (an image's
    miss -> encode -> set path, as a first request takes it), then leave the
    global unset for build_kv_cache.
    """
    if mm_schedule.embedding_cache is not None:
        yield
        return
    mm_schedule.init_mm_embedding_cache(envs.SGLANG_VLM_CACHE_SIZE_MB.get() << 20)
    try:
        yield
    finally:
        mm_schedule.embedding_cache = None


class _EmbeddingsOnly:
    """A stand-in language model for general_mm_embed_routine: returns the
    merged input embeds instead of running the decoder on them."""

    def __init__(self, embed_tokens: nn.Module) -> None:
        self._embed_tokens = embed_tokens

    def get_input_embeddings(self) -> nn.Module:
        return self._embed_tokens

    def __call__(self, *, input_embeds: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return input_embeds


def embed_extend_outside_graph(
    model: nn.Module,
    forward_batch: ForwardBatch,
    *,
    data_embedding_funcs: Optional[dict] = None,
) -> None:
    """Set an EXTEND batch's ``input_embeds``: token embeddings with its image and
    video rows merged, through core's multimodal routine (which also clears
    ``mm_inputs`` and keeps ``mm_input_embeds`` for the MTP draft)."""
    if (
        forward_batch.forward_mode not in _EMBEDDED_MODES
        or forward_batch.input_embeds is not None
    ):
        return
    with torch.no_grad():
        forward_batch.input_embeds = general_mm_embed_routine(
            input_ids=forward_batch.input_ids,
            forward_batch=forward_batch,
            language_model=_EmbeddingsOnly(model.get_input_embeddings()),
            multimodal_model=model,
            data_embedding_funcs=data_embedding_funcs,
        )


def warm_image_prefill(model: nn.Module, forward_batch: ForwardBatch) -> None:
    """Embed a dummy EXTEND batch as an image prefill: its first request opens
    with one image whose features come from the host, as the ViT runner returns
    them. Same routine, op order and dtypes as serving."""
    embed_tokens = model.get_input_embeddings()
    num_image_tokens = min(_WARMUP_IMAGE_TOKENS, forward_batch.extend_seq_lens_cpu[0])
    # Out of vocabulary like a real placeholder; one per bucket keeps the
    # embedding cache from answering a later bucket's warmup.
    pad_value = embed_tokens.num_embeddings + forward_batch.input_ids.shape[0]
    ids = forward_batch.input_ids.cpu()
    ids[:num_image_tokens] = pad_value
    forward_batch.input_ids = ids.to(forward_batch.input_ids.device)
    start = forward_batch.extend_prefix_lens_cpu[0]
    image = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=pad_value,
        pad_value=pad_value,
        offsets=[(start, start + num_image_tokens - 1)],
    )
    num_requests = len(forward_batch.extend_seq_lens_cpu)
    forward_batch.mm_inputs = [MultimodalInputs(mm_items=[image])] + [None] * (
        num_requests - 1
    )

    def host_features(items):
        return torch.zeros(
            (num_image_tokens, embed_tokens.embedding_dim),
            dtype=embed_tokens.weight.dtype,
        )

    embed_extend_outside_graph(
        model, forward_batch, data_embedding_funcs={Modality.IMAGE: host_features}
    )
