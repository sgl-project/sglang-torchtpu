"""A tiny dummy-weight Kimi-K3.1 on one 2x2x1 tpu7x host (tp8/ep8), for end-to-end checks.

The model is the Kimi-K3 0.40B checkpoint's config (eight layers: MLA layers 4
and 8, KDA layers 1-3 and 5-7) with Kimi-K3.1's MLA head dims, its DSA indexer
on both MLA layers and, at tp8, the MLA and KDA heads a rank holds in the
16-chip recipe (three each). prepare_model() writes its config, tokenizer and
remote code into a directory, and KIMI_K31_TINY_MODEL points the recipe at it:

    python3 -c "from benchmark.tpu.recipe.configs.kimi_k3_1.tiny import prepare_model; prepare_model('/tmp/kimi_k31_tiny')"
    KIMI_K31_TINY_MODEL=/tmp/kimi_k31_tiny python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/tiny.py

It serves on server.py's path: the sparse-MLA/DSA backend, fp8 MLA KV and the
radix cache, sized for a few requests of up to 16K tokens. The DSA top-k (2048)
lies below the longer prompts, so their decode attends a selected subset of the
context.
"""

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from benchmark.tpu.recipe.configs.base import _FP8_BASE_CONFIG

MODEL_ENV = "KIMI_K31_TINY_MODEL"
DEFAULT_MODEL_PATH = "/tmp/kimi_k31_tiny"
SOURCE_MODEL = "inference-optimization/Kimi-K3-0.40B"
SOURCE_REVISION = "d853649387ffe8f48ce0198a29ac1a44205031f7"
# The tiny repo ships no image processor config; the full model's applies.
PROCESSOR_SOURCE = "moonshotai/Kimi-K3"
PROCESSOR_SOURCE_REVISION = "f831ab66814297da540d832a5235f8e904f29d06"

MLA_LAYERS = [4, 8]
KDA_LAYERS = [1, 2, 3, 5, 6, 7]
CONTEXT_LENGTH = 16384
PREFILL_TOKENS = 4096
CONCURRENCY = 4

# The text-config fields set over the Kimi-K3 0.40B config.
TEXT_CONFIG = {
    # The Kimi-K3.1-Pro text config's architecture. The decoder layers read
    # the text config, and this architecture with dsa_config gives each MLA
    # layer its DSA indexer.
    "architectures": ["KimiLinearForCausalLM"],
    # Kimi-K3.1's MLA head dims: the sparse-MLA pool keeps a 512-byte NoPE
    # latent and a 64-dim RoPE key per token.
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    # Three MLA and three KDA heads a rank at tp8, as in the 16-chip recipe.
    "num_attention_heads": 24,
    "num_key_value_heads": 24,
    # Two experts a rank at ep8.
    "num_experts": 16,
    "max_position_embeddings": 2 * CONTEXT_LENGTH,
    "linear_attn_config": {
        "full_attn_layers": MLA_LAYERS,
        "kda_layers": KDA_LAYERS,
        # The Pallas KDA kernel takes head_dim 128.
        "head_dim": 128,
        "num_heads": 24,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    },
    # Kimi-K3.1-Pro's indexer, on both MLA layers.
    "dsa_config": {
        "dsa_layers": MLA_LAYERS,
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    },
}


def k31_config(config: dict[str, Any]) -> dict[str, Any]:
    """The Kimi-K3 0.40B config.json as the tiny Kimi-K3.1's."""
    config = deepcopy(config)
    config["architectures"] = ["KimiK31ForConditionalGeneration"]
    config["model_type"] = "kimi_k31"
    config["text_config"].update(deepcopy(TEXT_CONFIG))
    return config


def prepare_model(root: str) -> str:
    """Write the tiny Kimi-K3.1's config, tokenizer and remote code into root."""
    from huggingface_hub import hf_hub_download, snapshot_download

    # Config, tokenizer and remote code only: the weights are dummy.
    snapshot_download(
        SOURCE_MODEL,
        revision=SOURCE_REVISION,
        local_dir=root,
        allow_patterns=["*.json", "*.py", "*.model"],
        ignore_patterns=["checkpoint-*"],
    )
    hf_hub_download(
        PROCESSOR_SOURCE,
        "preprocessor_config.json",
        revision=PROCESSOR_SOURCE_REVISION,
        local_dir=root,
    )
    path = Path(root) / "config.json"
    config = k31_config(json.loads(path.read_text()))
    # Replace the file rather than write through a link into the hub cache.
    path.unlink()
    path.write_text(json.dumps(config, indent=2))
    return root


CONFIG = deepcopy(_FP8_BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "model_path": os.environ.get(MODEL_ENV) or DEFAULT_MODEL_PATH,
        "load_format": "dummy",
        "trust_remote_code": True,
        "tp_size": 8,
        "ep_size": 8,
        # bf16 dummy weights: the config carries no quantization.
        "quantization": None,
        # server.py's attention backend, KV layout and prefix cache.
        "attention_backend": "pallas_tpu_mla_sparse",
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 128,
        "mamba_ssm_dtype": "bfloat16",
        "disable_radix_cache": False,
        "context_length": CONTEXT_LENGTH,
        "max_total_tokens": 8 * CONTEXT_LENGTH,
        "max_running_requests": CONCURRENCY,
        "torch_compile_max_bs": CONCURRENCY,
        # One decode graph: a request's tokens do not depend on how many
        # requests share its step.
        "tpu_compile_bs": [CONCURRENCY],
        "chunked_prefill_size": PREFILL_TOKENS,
        "max_prefill_tokens": PREFILL_TOKENS,
        "tpu_compile_tokens": [PREFILL_TOKENS],
        "mem_fraction_static": 0.5,
        # The sampler the P/D roles pin, so a colocated engine serves the same
        # greedy path.
        "sampling_backend": "pytorch",
        "skip_server_warmup": True,
        "watchdog_timeout": 3600,
    }
)
CONFIG["runtime_env"].update(
    {
        # As in server.py: compile only the token-id EXTEND graphs.
        "SGLANG_TPU_VL_TEXT_ONLY_EXTEND": "1",
        # KIMI_K31_TINY_MODEL takes precedence over the generic MODEL override.
        "MODEL": None,
    }
)
