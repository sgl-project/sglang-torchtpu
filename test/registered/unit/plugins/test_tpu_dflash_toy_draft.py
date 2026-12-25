"""sglang_tpu.testing.dflash_toy_draft writes a DFlash2 draft the TPU draft path
accepts: the config parses, TpuDflashDraftWorker's checks pass, and
load_weights under the TPU hooks fills every parameter. With a constant token,
the target LM head picks that token from every mask row's final hidden state."""

import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDecoderLayer
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    _check_supported,
    _resolve_mask_token_id,
)
from sglang_tpu.models.dflash_mla import DFlashMLAAttention
from sglang_tpu.testing.dflash_toy_draft import write_draft

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HIDDEN, _VOCAB, _MASK, _TOKEN = 64, 512, 500, 7
# A narrow MLA geometry; the generator's defaults are the Preview's.
_TINY = dict(num_attention_heads=2, num_key_value_heads=2, q_lora_rank=16)
_TINY |= dict(kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8)
_TINY |= dict(qk_head_dim=16, head_dim=8, intermediate_size=32)
_TINY["dflash_config"] = {
    "mask_token_id": _MASK,
    "selector_rank": 4,
    "selector_top_k": 4,
}
_EMBED = "language_model.model.embed_tokens.weight"
_HEAD = "language_model.lm_head.weight"


class TestDflashToyDraft(CustomTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        text = {"hidden_size": _HIDDEN, "vocab_size": _VOCAB, "num_hidden_layers": 4}
        (self.root / "config.json").write_text(json.dumps({"text_config": text}))
        generator = torch.Generator().manual_seed(1)
        target = {
            name: torch.randn(_VOCAB, _HIDDEN, generator=generator).bfloat16()
            for name in (_EMBED, _HEAD)
        }
        save_file(target, self.root / "model.safetensors")
        self.target, self.draft = load_file(self.root / "model.safetensors"), None

    def _write(self, **kwargs):
        self.draft = str(self.root / "draft")
        return write_draft(str(self.root), self.draft, **_TINY, **kwargs)

    def test_tpu_draft_path_loads_every_weight(self):
        self._write()
        self.enterContext(
            get_context().override_server_args(speculative_draft_model_path=self.draft)
        )
        self.enterContext(get_parallel().override(tp_size=1, tp_rank=0, tp_group=None))
        # Native yarn rope on the CPU.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        self.enterContext(
            patch(
                "sglang.srt.layers.rotary_embedding.rope_variant.get_device",
                return_value="cpu",
            )
        )
        self.enterContext(patch.object(HookRegistry, "_hooks", defaultdict(list)))
        self.enterContext(patch.object(HookRegistry, "_patched", set()))
        self.enterContext(
            patch.object(DFlashDecoderLayer, "__init__", DFlashDecoderLayer.__init__)
        )
        for target, hook, hook_type in hooks.HOOKS:
            if target.startswith("sglang.srt.models.dflash."):
                HookRegistry.register(target, hook, hook_type)
        HookRegistry.apply_hooks()

        config = get_config(self.draft, trust_remote_code=True)
        model = DFlash2DraftModel(config)
        self.assertIsInstance(model.layers[1].self_attn, DFlashMLAAttention)
        for param in model.parameters():
            param.data.fill_(float("nan"))
        model.load_weights(load_file(f"{self.draft}/model.safetensors").items())
        unloaded = [n for n, p in model.named_parameters() if p.isnan().any()]
        self.assertEqual(unloaded, [])

        draft_config = parse_dflash_draft_config(draft_hf_config=config)
        self.assertEqual(draft_config.target_layer_ids, [1, 3])
        self.assertTrue(draft_config.is_mla)
        _check_supported(draft_model=model, draft_config=draft_config)
        mask = _resolve_mask_token_id(
            draft_config=draft_config, target_vocab_size=_VOCAB
        )
        self.assertEqual(mask, _MASK)

    def test_constant_token_leads_from_every_mask_row(self):
        lead = self._write(constant_token=_TOKEN)
        draft = load_file(f"{self.draft}/model.safetensors")
        for name, tensor in draft.items():
            if name.endswith(("o_proj.weight", "down_proj.weight")) or name.startswith(
                "candidate_selector."
            ):
                self.assertFalse(tensor.any(), name)
        # With both sublayers' outputs zero, a mask row leaves the last layer as
        # its embedding; the final norm then feeds the LM head.
        embedding = self.target[_EMBED][_MASK].float()
        hidden = embedding * torch.rsqrt(embedding.pow(2).mean() + 1e-5)
        logits = self.target[_HEAD].float() @ (hidden * draft["norm.weight"].float())
        top = logits.topk(2)
        self.assertEqual(top.indices[0].item(), _TOKEN)
        self.assertAlmostEqual(lead, (top.values[0] - top.values[1]).item(), 3)
        self.assertGreater(lead, 0)


if __name__ == "__main__":
    unittest.main()
