"""AgentX v3 (2026-12-16): the shared pieces of the deepseek_v41_flash_agx_v3_c<N> reproduction recipes.

v3 is v2 (deepseek_v41_flash_agx_v2_common) with FP8 Engram tables at every concurrency, on the v14 merged base
(4ab73fc910). Each v3 recipe is a measured Perf Lab trial as one launcher config: the base recipe
deepseek_v41_flash_dspark_c<N>, the kit's settings (v2's KIT_SERVER_ARGS, KIT_ENV, SIM_ACCEPTANCE_ENV and the c4 pool
pin), and the trial's runtime env and SERVER_ARGS_PATCH. agentx-v3.md has the results, and agentx_v3_check.py shows
that each recipe renders to its trial's config.
"""

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_agx_v2_common import (  # noqa: F401
    EXPECT_NONE_ENV,
    R11X_ENV,
    SIM_ACCEPTANCE_ENV,
    build,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_fp8_engram import (
    FP8_ENGRAM_RUNTIME_ENV,
    LAYOUT2_FP8_ENV,
    apply_fp8_engram,
)
from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
    V2_LOGIC_ENV,
)

# The r15n-m keys on top of R11X_ENV (the v2 c4 default, deepseek_v41_flash_agx_v2_c4_r15n_m): R4 expert replicas,
# commit-in-verify, the FP8 Markov head, TROW operands, top-k fill and the replicated embedding. The B5 trials run
# them at every concurrency. Each is default off, and not bitwise where an expert moves or a draft near-tie flips.
R15N_M_ENV: dict = {
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY": "1",
    "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS": "2,4",
    "SGLANG_TPU_DSV41_EMBED_REPLICATED": "1",
    "SGLANG_TPU_DSV41_L2_MK_REPLICAS": "dsv41_flash_ep4_c4_replicas_r4.json",
    "SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL": "36",
    "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD": "1",
}

# FP8 Engram, both layers in HBM (deepseek_v41_flash_fp8_engram): the FP8 word path and its host-side load, the
# decoder-tail cap, and Layout 2's SparseCore gather and spread pad. The empty table dir makes the server read the
# checkpoint's own FP8 tables even where the host exports an MXFP4 table dir (the Perf Lab pods do; the trial's
# empty value overrode it).
FP8_ENV: dict = {
    **FP8_ENGRAM_RUNTIME_ENV,
    **LAYOUT2_FP8_ENV,
    "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": "",
}
FP8_MEM_FRACTION_STATIC = 0.87  # the HBM the decoder-tail cap gives back (T-491)
FP8_PREFILL_MAX_REQUESTS = 4  # the decoder-tail cap's precondition

# Host-only memo of a request's tokenized segments between turns (bitwise; default off).
SEGMENT_TOKEN_CACHE_ENV: dict = {"SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE": "1"}

# The env every v3 trial ran: r15n-m (R11X_ENV + R15N_M_ENV), the tree-logic switches (V2_LOGIC_ENV, which the B5
# trials name as trial keys) and FP8 Engram.
V3_ENV: dict = {**R11X_ENV, **R15N_M_ENV, **V2_LOGIC_ENV, **FP8_ENV}

KIT_SETTINGS: dict = {"CPU_PIN": "main-isolate", "DURATION": 3600}


def fp8_server_args(base: dict) -> dict:
    """The server args apply_fp8_engram changes on `base` (an MXFP4-Engram recipe CONFIG): the model override
    without engram_embed_quant, mem_fraction_static 0.87 and prefill_max_requests 4."""
    fp8 = apply_fp8_engram(
        base,
        mem_fraction_static=FP8_MEM_FRACTION_STATIC,
        prefill_max_requests=FP8_PREFILL_MAX_REQUESTS,
    )["server_args"]
    return {
        key: fp8[key]
        for key in (
            "json_model_override_args",
            "mem_fraction_static",
            "prefill_max_requests",
        )
    }


def server_args(base: dict, *, pdi: int, **extra) -> dict:
    """A v3 trial's SERVER_ARGS_PATCH: the kit's two settings, FP8 Engram's three, pdi, then `extra`."""
    return {
        "decode_log_interval": 40,
        "enable_metrics": False,
        **fp8_server_args(base),
        "prefill_decode_interval": pdi,
        **extra,
    }


# c16: the batch buckets without the base recipe's 6 (T-408 died on host memory with it), as in v2.
C16_SERVER_ARGS: dict = {
    "max_running_requests": 16,
    "tpu_compile_bs": [1, 2, 4, 8, 16],
    "torch_compile_max_bs": 16,
}
