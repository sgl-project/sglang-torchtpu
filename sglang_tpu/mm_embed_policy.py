"""TPU multimodal embed policy: encoder calls within the precompiled patch
budget, and embeddings placed on the host."""

from __future__ import annotations

from sglang.srt.environ import envs
from sglang.srt.multimodal.embed_policy import MultimodalEmbedPolicy


class TpuMultimodalEmbedPolicy(MultimodalEmbedPolicy):
    # The implementations are imported per call: they import core's
    # mm_schedule, which resolves this policy while it is imported.

    def encode_items(self, data_embedding_func, items):
        from sglang_tpu.mm_schedule_tpu import encode_vision_items

        return encode_vision_items(data_embedding_func, items)

    def place_embeddings(self, input_embeds, **kwargs):
        # https://github.com/sgl-project/sglang-torchtpu/issues/741
        if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
            return None
        from sglang_tpu.mm_embed_tpu import embed_mm_on_host

        return embed_mm_on_host(input_embeds=input_embeds, **kwargs)
