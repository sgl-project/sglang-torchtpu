# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The GLM LoopLM MTP/NextN draft head.

The checkpoint stores the draft at the physical layer after the loop region,
while the target's layers were expanded into effective slots. The draft is one
plain DSA layer outside the loop: its own KV cache layer and indexer, no damp
gate, no later-cycle dual bank, and it never reads the target's slots.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch

from sglang.srt.configs.glm_loop import GlmLoopLayout, resolve_glm_loop_layout
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.glm_loop import iter_glm_loop_nextn_weights
from sglang.srt.models.utils import WeightsMapper


class GlmLoopForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        """Module-name rules for the draft, keyed on the physical MTP layer.

        Maps the quantization exclusions, which keep the checkpoint's physical
        id; weight tensors take the arithmetic remap in ``load_weights``.
        """
        physical = _require_layout(config).physical_layers
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (
            f"model.language_model.layers.{physical}",
            f"model.layers.{physical}",
        ):
            # eh_proj/enorm/hnorm sit beside the block under `model`.
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            draft_rules[ckpt_prefix] = "model.decoder"
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        # The parent filters on the expanded num_hidden_layers and fuses q_a/kv_a.
        layout = _require_layout(self.config)
        return super().load_weights(iter_glm_loop_nextn_weights(weights, layout))


def _require_layout(config) -> GlmLoopLayout:
    layout = resolve_glm_loop_layout(config)
    if layout is None:
        raise ValueError(
            "GlmLoopForConditionalGenerationNextN requires the loop_* layout "
            "fields in the checkpoint config"
        )
    return layout


EntryClass = [GlmLoopForConditionalGenerationNextN]
