"""How a platform encodes multimodal items and places their embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.modality import Modality


class MultimodalEmbedPolicy:
    """Where and how a prefill batch's multimodal embeddings are computed and
    placed among its token embeddings.

    This base class is the in-tree path: one encoder call per batch, and core's
    scatter into the token embeddings on their device. A platform returns a
    subclass from ``SRTPlatform.get_mm_embed_policy_cls``. Core resolves it once,
    when ``managers.mm_schedule`` is imported.
    """

    def encode_items(
        self,
        data_embedding_func: Callable[[List[MultimodalDataItem]], Any],
        items: List[MultimodalDataItem],
    ) -> Any:
        """Encode ``items``, the cache misses of one modality in one batch, and
        return what ``data_embedding_func`` returns for all of them."""
        return data_embedding_func(items)

    def place_embeddings(
        self,
        input_embeds: torch.Tensor,
        *,
        deepstack_shape: Optional[torch.Size],
        modalities: List[Modality],
        embeddings: List[Optional[torch.Tensor]],
        masks: List[Optional[torch.Tensor]],
        deepstack_embeddings: List[Optional[torch.Tensor]],
        use_deepstack: Dict[Modality, bool],
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Place each modality's ``embeddings`` at its ``masks`` rows of the
        token embeddings, and its deepstack embeddings at the same rows of a
        ``deepstack_shape`` grid (None: the model has no deepstack).

        Return ``(input_embeds, deepstack_embeds or None)`` to replace core's
        scatter, or None to keep it, as this base class does.
        """
        return None


def resolve_mm_embed_policy() -> MultimodalEmbedPolicy:
    """The current platform's multimodal embed policy."""
    from sglang.srt.platforms import current_platform

    return current_platform.get_mm_embed_policy_cls(default=MultimodalEmbedPolicy)()
