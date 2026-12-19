"""Muse Spark P/D prefill throughput: single-host PP8 prefill + TP8 decode, no spec.

The 8k-in / 1-out random-ids bench: prefill runs PP=8, TP=1, EP=1 (server_pp8.py),
decode runs TP=8, EP=1 (server.py) and pulls the layer pools over Raiden pipeline
transfer. One 8192-token prompt fills one prefill chunk.
"""

import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.muse_spark.server import CONFIG as TP8_CONFIG
from benchmark.tpu.recipe.configs.muse_spark.server_pp8 import CONFIG as PP8_CONFIG

GROUP = {"hosts": 2, "prefill_engines": 1, "decode_engines": 1}

MODEL_PATH = os.environ.get(
    "MUSE_SPARK_MODEL", "/weights/Muse-Spark-Open-816B-A42B-NVFP4"
)
CHUNK = int(os.environ.get("PREFILL_CHUNK", "8192"))

_COMMON_ARGS = {
    "model_path": MODEL_PATH,
    "served_model_name": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
    "host": "0.0.0.0",
    "context_length": 16384,
    "disaggregation_transfer_backend": "raiden",
    "enable_metrics": True,
    "skip_server_warmup": True,
    "sampling_backend": "pytorch",
    "dist_timeout": 3600,
    "disable_radix_cache": True,
}

_COMMON_ENVS = {
    "FORCE_SINGLE_HOST": None,
    "ENABLE_COMPILE_CACHE": "0",
    "LB_PORT": os.environ.get("LB_PORT", "8000"),
    "HEALTH_TIMEOUT": os.environ.get("WAIT_SECS", "3600"),
    "SGLANG_RAIDEN_KV_PORT": os.environ.get("SGLANG_RAIDEN_KV_PORT", "31000"),
}

PREFILL_CONFIG = deepcopy(PP8_CONFIG)
PREFILL_CONFIG["server_args"].update(
    **_COMMON_ARGS,
    port=int(os.environ.get("PREFILL_PORT", "30000")),
    disaggregation_mode="prefill",
    disaggregation_bootstrap_port=int(os.environ.get("BOOTSTRAP_PORT", "8998")),
    chunked_prefill_size=CHUNK,
    max_prefill_tokens=CHUNK,
    tpu_compile_tokens=sorted({1024, 2048, 4096, CHUNK}),
    # in-flight chunks feeding the 8-stage pipeline: server.py's 8 leaves it bubble-bound
    max_running_requests=int(
        os.environ.get("PREFILL_MAX_RUNNING", "32" if CHUNK >= 8192 else "64")
    ),
)
PREFILL_CONFIG["runtime_env"].update(_COMMON_ENVS)

DECODE_CONFIG = deepcopy(TP8_CONFIG)
DECODE_CONFIG["server_args"].update(
    **_COMMON_ARGS,
    port=int(os.environ.get("DECODE_PORT", "30000")),
    disaggregation_mode="decode",
    max_running_requests=64,
    torch_compile_max_bs=64,
    tpu_compile_bs=[1, 2, 4, 8, 16, 32, 64],
)
DECODE_CONFIG["runtime_env"].update(
    **_COMMON_ENVS,
    # A non-PP decode must name its layer pools to pull from a PP producer.
    SGLANG_RAIDEN_PIPELINE_TRANSFER="1",
)

# MUSE_PD_SAL=1: fp8 SEQ_ALONG_LANE KV (page 256, batched RPA) on both engines, which Raiden
# moves PP -> TP. MUSE_PP_KERNEL=1 (implies it): each prefill stage runs its extend steps as
# one JAX stage program (sglang_tpu/megakernels/muse_megakernel/prefill/pp/).
PP_KERNEL = os.environ.get("MUSE_PP_KERNEL", "0") == "1"
SAL = PP_KERNEL or os.environ.get("MUSE_PD_SAL", "0") == "1"
if SAL:
    for _cfg in (PREFILL_CONFIG, DECODE_CONFIG):
        _cfg["server_args"].update(
            attention_backend="pallas_tpu_rpa_batched",
            page_size=256,
            kv_cache_dtype="fp8_e4m3",
        )
        _cfg["runtime_env"]["SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"] = "1"
if PP_KERNEL:
    PREFILL_CONFIG["runtime_env"].update(
        {
            "SGLANG_TPU_MUSE_PP_PREFILL": "1",
            # the stage's batched RPA as tuned: head-normed output (the stage's o-gate has
            # no head norm), no running max (QK-normed scores), padded-query skip
            "SGLANG_TPU_RPA_OUT_HEAD_NORM_EPS": "1e-05",
            "SGLANG_TPU_RPA_NO_MAX": "1",
            "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
            "SGLANG_TPU_RPA_SKIP_PAD_Q": "1",
            "SGLANG_TPU_RPA_SKIP_PAD_Q_GROUP": "256",
            "SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS": "512:512",
            "SGLANG_TPU_RPA_TRANSPOSED": "1",
        }
    )
