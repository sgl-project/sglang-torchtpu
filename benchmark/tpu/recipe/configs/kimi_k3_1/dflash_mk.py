"""Kimi-K3.1-Pro + DFlash2 with the batched decode megakernel and K3LayerPrefill,
four tpu7x hosts (16 chips, tp32, EP16/TP2, DCP8).

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/dflash_mk.py

This recipe runs real DFlash2 speculative decoding (W=4, up to 12 running
requests, compiled verify buckets [2, 4, 6, 8, 10, 12]) with radix prefix
caching (2.5M KV tokens, hybrid_cache_checkpoints_level=3), batched layer
prefill (prefill_max_requests=4, 16K chunk), and 48-row one-shot Pallas logits
all-gather. It requires the k3_megakernel PR stack (#2934-#2938).
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.server import CONFIG as BASE_CONFIG
from benchmark.tpu.recipe.configs.kimi_k3.server_mk import PER_OP_ONLY_ENV

CONFIG = deepcopy(BASE_CONFIG)
CONFIG["server_args"].update(
    {
        "max_running_requests": 12,
        "torch_compile_max_bs": 12,
        "tpu_compile_bs": [2, 4, 6, 8, 10, 12],
        "prefill_max_requests": 4,
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
        "tpu_compile_tokens": [512, 1024, 2048, 4096, 8192, 16384],
        "context_length": 139264,
        "max_total_tokens": 2621440,
        "max_mamba_cache_size": 384,
        "mem_fraction_static": 0.96,
        "disable_radix_cache": False,
        "mamba_radix_cache_strategy": "extra_buffer",
        "hybrid_cache_checkpoints_level": 3,
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": "RadixArk/Kimi-K3.1-Dflash2-Preview",
        "speculative_num_draft_tokens": 4,
        "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
        "speculative_draft_kv_cache_dtype": "bf16",
    }
)
for key in PER_OP_ONLY_ENV:
    CONFIG["runtime_env"].pop(key, None)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL": "1",
        "SGLANG_TPU_K3_MEGAKERNEL_PREFILL": "layer",
        "SGLANG_TPU_K3_MEGAKERNEL_VERIFY": "rows",
        "SGLANG_TPU_OPT_K3_MEGAKERNEL_RELAX": (
            "dense_fp8,bf16_transport,gu_fp4,gu_qblock=256,down_qblock=128,expert_ep=16"
        ),
        "SGLANG_TPU_K3_MEGAKERNEL_KERNEL_OPTS": (
            "dcp_lanes=8;moe_down_dequant=True;dsa_sel_bits=5;kda_mxu=True;gather_bf16=True"
        ),
        "SGLANG_TPU_K3_MEGAKERNEL_EXPERT_LOAD_PROCS": "8",
        "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
        "SGLANG_RAGGED_VERIFY_MODE": "static",
        "SGLANG_SPEC_TP_SYNC": "rng",
        "SGLANG_DFLASH_COLUMN_PARALLEL_FC": "1",
        "SGLANG_TPU_DFLASH_FP8_DRAFT": "0",
        "SGLANG_TPU_LOGITS_ONESHOT_GATHER": "1",
        "SGLANG_TPU_K3_MK_PREFILL_SP": "1",
        "SGLANG_TPU_K3_MK_PREFILL_LAT_AG_FP8": "1",
        "SGLANG_TPU_K3_MK_PREFILL_FUSED_MOE": "1",
        "SGLANG_TPU_K3_MK_PREFILL_FUSED_KDA": "1",
        "SGLANG_TPU_K3_MK_DCP_LANE_ALIGNED": "8",
    }
)
