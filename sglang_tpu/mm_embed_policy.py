"""TPU multimodal embed policy: encoder calls within the precompiled patch
budget, and embeddings placed on the host."""

from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.multimodal.embed_policy import MultimodalEmbedPolicy


def stage_mm_embeddings_on_host(result):
    """Move plain tensor encoder outputs to CPU unless on-device MM embedding is enabled.

    ``PaddedEmbedding`` and ``EVSEmbeddingResult`` manage their own buffers and pass
    through untouched. Tensors already on CPU are returned as-is.
    """
    if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
        return result
    if isinstance(result, torch.Tensor):
        return result.to("cpu") if result.device.type != "cpu" else result
    if isinstance(result, list):
        return [
            (
                item.to("cpu")
                if isinstance(item, torch.Tensor) and item.device.type != "cpu"
                else item
            )
            for item in result
        ]
    return result


class TpuMultimodalEmbedPolicy(MultimodalEmbedPolicy):
    # The implementations are imported per call: they import core's
    # mm_schedule, which resolves this policy while it is imported.

    def encode_items(self, data_embedding_func, items):
        from sglang_tpu.mm_schedule_tpu import encode_vision_items

        # Stage each encoder group on host before encode_vision_items concatenates
        # groups so multi-group batches avoid dynamic-shape TPU cat and HBM spikes.
        def _encode_and_stage(batch):
            return stage_mm_embeddings_on_host(data_embedding_func(batch))

        # Multi-offset items (e.g., EVS or multi-span videos on the full path)
        # must stay in one encoder call rather than splitting across groups.
        if any(len(item.offsets) != 1 for item in items):
            return _encode_and_stage(items)
        return encode_vision_items(_encode_and_stage, items)

    def place_embeddings(self, input_embeds, **kwargs):
        # https://github.com/sgl-project/sglang-torchtpu/issues/741
        if envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.get():
            return None
        from sglang_tpu.mm_embed_tpu import embed_mm_on_host

        return embed_mm_on_host(input_embeds=input_embeds, **kwargs)
