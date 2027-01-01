"""TPU multimodal embed policy: encoder calls within the precompiled patch
budget, and embeddings placed on the host."""

from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.multimodal.embed_policy import MultimodalEmbedPolicy


class TpuMultimodalEmbedPolicy(MultimodalEmbedPolicy):
    # The implementations are imported per call: they import core's
    # mm_schedule, which resolves this policy while it is imported.

    def encode_items(self, data_embedding_func, items):
        from sglang_tpu.mm_schedule_tpu import encode_vision_items

        if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
            return encode_vision_items(data_embedding_func, items)

        def encode_and_stage(group):
            # Stage each patch bucket before concatenation and caching. Lists
            # and structured results keep their own placement semantics.
            features = data_embedding_func(group)
            return (
                features.to("cpu") if isinstance(features, torch.Tensor) else features
            )

        return encode_vision_items(encode_and_stage, items)

    def place_embeddings(self, input_embeds, **kwargs):
        # https://github.com/sgl-project/sglang-torchtpu/issues/741
        if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
            return None
        from sglang_tpu.mm_embed_tpu import embed_mm_on_host

        return embed_mm_on_host(input_embeds=input_embeds, **kwargs)
