"""TPU multimodal embed policy: encoder calls within the precompiled patch
budget, and embeddings placed on the host."""

from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.multimodal.embed_policy import MultimodalEmbedPolicy


def _masked_scatter_mm_embedding(
    dest: torch.Tensor, mask: torch.Tensor, src: torch.Tensor
) -> None:
    # On-device TPU placement uses masked_scatter_ instead of core's
    # cumsum/scatter_ index path.
    dest.masked_scatter_(
        mask.to(dest.device).expand_as(dest),
        src.to(dest.device, dest.dtype),
    )


def _place_embeddings_on_device(
    input_embeds: torch.Tensor,
    *,
    deepstack_shape,
    modalities,
    embeddings,
    masks,
    deepstack_embeddings,
    use_deepstack,
):
    input_deepstack_embeds = None
    if use_deepstack:
        input_deepstack_embeds = torch.zeros(
            deepstack_shape,
            device=input_embeds.device,
            dtype=input_embeds.dtype,
        )
    for i, modality, embedding, mask in zip(
        range(len(embeddings)), modalities, embeddings, masks
    ):
        if embedding is None or mask is None:
            continue
        _masked_scatter_mm_embedding(dest=input_embeds, mask=mask, src=embedding)
        if use_deepstack.get(modality, None):
            _masked_scatter_mm_embedding(
                dest=input_deepstack_embeds, mask=mask, src=deepstack_embeddings[i]
            )
    return input_embeds, input_deepstack_embeds


class TpuMultimodalEmbedPolicy(MultimodalEmbedPolicy):
    # The implementations are imported per call: they import core's
    # mm_schedule, which resolves this policy while it is imported.

    def encode_items(self, data_embedding_func, items):
        from sglang_tpu.mm_schedule_tpu import encode_vision_items

        return encode_vision_items(data_embedding_func, items)

    def place_embeddings(self, input_embeds, **kwargs):
        # https://github.com/sgl-project/sglang-torchtpu/issues/741
        if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
            return _place_embeddings_on_device(input_embeds, **kwargs)
        from sglang_tpu.mm_embed_tpu import embed_mm_on_host

        return embed_mm_on_host(input_embeds=input_embeds, **kwargs)
