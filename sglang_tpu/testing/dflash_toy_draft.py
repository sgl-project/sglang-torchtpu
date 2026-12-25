# SPDX-License-Identifier: Apache-2.0
"""Write a small DFlash2 draft with random weights for a Kimi-K3.1 checkpoint.

It has RadixArk/Kimi-K3.1-Dflash2-Preview's architecture (MLA attention, served
as MHA on TPU, grouped convs, the candidate selector, a 1024-token window) with
fewer, narrower layers, and taps layers the target has (e.g. the four-layer cut).

With constant_token=T every proposal is T: o_proj and down_proj are zero, so a
mask row's final hidden state is RMSNorm(mask token embedding) times the final
norm weight, which is set to make it the target LM head's row T; T's logit then
leads, and the zero selector tables leave the walk on the LM head's argmax.

    python -m sglang_tpu.testing.dflash_toy_draft <target dir> <out dir> \\
        [--constant-token T]
"""

import argparse
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREVIEW = """{
 "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "dtype": "bfloat16",
 "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
 "num_attention_heads": 96, "num_key_value_heads": 96, "head_dim": 64,
 "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
 "qk_rope_head_dim": 64, "qk_head_dim": 192, "v_head_dim": 128, "mla_use_nope": false,
 "rms_norm_eps": 1e-05, "rope_interleave": true, "rope_theta": 50000.0,
 "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 32.0, "mscale": 1.0,
  "mscale_all_dim": 1.0, "original_max_position_embeddings": 32768, "rope_type": "yarn"},
 "max_position_embeddings": 1048576, "sliding_window": 1024, "use_sliding_window": true,
 "block_size": 5, "dflash_config": {"attention_mode": "mla", "block_size": 5,
  "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 163824,
  "selector_rank": 256, "selector_top_k": 32}
}"""


def draft_config(target: str, num_layers: int, intermediate_size: int, **overrides):
    """The Preview config at the target's width, with fewer and narrower layers."""
    with open(os.path.join(target, "config.json")) as f:
        text = json.load(f)
    text = text.get("text_config", text)
    config = json.loads(PREVIEW)
    config["dflash_config"].update(overrides.pop("dflash_config", {}))
    config.update(
        hidden_size=text["hidden_size"],
        vocab_size=text["vocab_size"],
        num_target_layers=text["num_hidden_layers"],
        num_hidden_layers=num_layers,
        layer_types=["sliding_attention"] * num_layers,
        max_window_layers=num_layers,
        intermediate_size=intermediate_size,
        **overrides,
    )
    config["rope_parameters"] = {**config["rope_scaling"], "rope_theta": 50000.0}
    return config


def draft_weights(config: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """bf16 tensors named as DFlash2DraftModel.load_weights reads them."""
    c, dc = config, config["dflash_config"]
    h, heads, rank = c["hidden_size"], c["num_attention_heads"], dc["selector_rank"]
    nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    q_lora, kv_lora, inter = c["q_lora_rank"], c["kv_lora_rank"], c["intermediate_size"]
    taps = dc["conv_kernel_size"]
    shapes = {
        "fc.weight": (h, len(dc["target_layer_ids"]) * h),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.predecessor_codebook": (c["vocab_size"], rank),
        "candidate_selector.successor_codebook": (c["vocab_size"], rank),
        "candidate_selector.hidden_projection.weight": (rank, h),
    }
    layer = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_a_proj.weight": (q_lora, h),
        "self_attn.q_a_layernorm.weight": (q_lora,),
        "self_attn.q_b_proj.weight": (heads * (nope + rope), q_lora),
        "self_attn.kv_a_proj_with_mqa.weight": (kv_lora + rope, h),
        "self_attn.kv_a_layernorm.weight": (kv_lora,),
        "self_attn.kv_b_proj.weight": (heads * (nope + v), kv_lora),
        "self_attn.o_proj.weight": (h, heads * v),
        "mlp.gate_proj.weight": (inter, h),
        "mlp.up_proj.weight": (inter, h),
        "mlp.down_proj.weight": (h, inter),
    }
    for conv in ("attention_conv", "mlp_conv"):
        layer[f"{conv}.base_kernel"] = (2, taps, h)
        layer[f"{conv}.kernel_projection.weight"] = (
            2 * taps * (h // dc["conv_group_size"]),
            h,
        )
    for i in range(c["num_hidden_layers"]):
        shapes.update({f"layers.{i}.{name}": shape for name, shape in layer.items()})
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, shape in shapes.items():
        if name.endswith("norm.weight"):
            tensor = torch.ones(shape)
        elif name.endswith("base_kernel"):
            # The identity convolution, as DFlashGroupedConv initializes it.
            tensor = torch.zeros(shape)
            tensor[:, 0] = 1.0
        else:
            tensor = torch.randn(shape, generator=generator) * 0.02
        tensors[name] = tensor.to(torch.bfloat16)
    return tensors


def _target_tensor(target: str, suffix: str):
    """(file, name) of the target tensor whose name ends with suffix."""
    index = os.path.join(target, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            files = json.load(f)["weight_map"]
    else:
        with safe_open(os.path.join(target, "model.safetensors"), "pt") as f:
            files = dict.fromkeys(f.keys(), "model.safetensors")
    name = next(n for n in files if n.endswith(suffix) and "vision" not in n)
    return os.path.join(target, files[name]), name


def steer_to_token(tensors: dict, config: dict, target: str, token: int) -> float:
    """Make every proposal `token` (see the module docstring); return its logit lead."""
    for name, tensor in tensors.items():
        if name.endswith(("o_proj.weight", "down_proj.weight")) or name.startswith(
            "candidate_selector."
        ):
            tensor.zero_()
    path, name = _target_tensor(target, "embed_tokens.weight")
    mask = config["dflash_config"]["mask_token_id"]
    with safe_open(path, "pt") as f:
        embedding = f.get_slice(name)[mask : mask + 1][0].float()
    unit = embedding * torch.rsqrt(embedding.pow(2).mean() + config["rms_norm_eps"])
    path, name = _target_tensor(target, "lm_head.weight")
    with safe_open(path, "pt") as f:
        head = f.get_slice(name)
        row = head[token : token + 1][0].float()
        small = unit.abs() < 1e-6
        weight = torch.where(small, 0.0, row / torch.where(small, 1.0, unit))
        tensors["norm.weight"] = weight.to(torch.bfloat16)
        hidden = unit * tensors["norm.weight"].float()
        # The head's fp32 logits for that hidden state, 16K rows at a time.
        chunks = range(0, head.get_shape()[0], 16384)
        top = torch.cat([head[i : i + 16384].float() @ hidden for i in chunks]).topk(2)
    if top.indices[0] != token:
        raise ValueError(f"token {token} cannot lead: the head picks {top.indices[0]}")
    return float(top.values[0] - top.values[1])


def write_draft(
    target: str,
    out: str,
    *,
    constant_token: int | None = None,
    num_layers: int = 2,
    intermediate_size: int = 1024,
    target_layer_ids=(1, 3),
    seed: int = 0,
    **overrides,
) -> float | None:
    """Write config.json and model.safetensors to out; return the constant
    token's logit lead over the runner-up, or None for a random draft."""
    overrides.setdefault("dflash_config", {})["target_layer_ids"] = list(
        target_layer_ids
    )
    config = draft_config(target, num_layers, intermediate_size, **overrides)
    tensors = draft_weights(config, seed)
    lead = None
    if constant_token is not None:
        lead = steer_to_token(tensors, config, target, constant_token)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    save_file(tensors, os.path.join(out, "model.safetensors"), {"format": "pt"})
    return lead


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Target checkpoint directory")
    parser.add_argument("out", help="Draft directory to write")
    parser.add_argument("--constant-token", type=int)
    args = parser.parse_args()
    lead = write_draft(args.target, args.out, constant_token=args.constant_token)
    print(f"wrote {args.out}; constant token logit lead: {lead}")
