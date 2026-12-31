"""AgentX v2 (2026-12-15): the shared pieces of the deepseek_v41_flash_agx_v2_c<N> reproduction recipes.

Each v2 recipe is the measured Perf Lab trial as one launcher config: the trial's base recipe
(deepseek_v41_flash_dspark_c<N> on the trial's tree), the trial's runtime env and SERVER_ARGS_PATCH, and the
settings the Perf Lab DSv4.1 kit (dev pod-r30, tpuq pod-t7) adds to every AgentX boot (KIT_SERVER_ARGS, KIT_ENV,
SIM_ACCEPTANCE_ENV, and at c4 the pool pin C4_KIT_SERVER_ARGS). agentx-v2.md has the results, and
agentx_v2_check.py shows that each recipe renders to its trial's config.

Simulated acceptance: every measured point ran SGLANG_SIMULATE_ACC_LEN=3.51 (the InferenceX golden accept length of
V4.1 DSpark, 5 drafts, thinking on). For real acceptance or an accuracy run, drop the three SIM_ACCEPTANCE_ENV keys
from the recipe's runtime_env.
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.deepseek_v41_flash_agx.deepseek_v41_flash_layout2_wide_env import (
    V2_LOGIC_ENV,
)

# The c4 r11x set (Perf Lab AD-14 = trial T-364 on tree b4-mk2-cov-r11): the Layout-2 verify megakernel with its
# serving knobs, the index / Engram / Markov TP8 paths and the host cuts. Every v2 recipe runs it. Each key's code is
# default off, so the recipe must set it.
R11X_ENV: dict = {
    "SGLANG_TPU_CHECK_RECOMPILATION": "0",
    "SGLANG_TPU_CHECK_RECOMPILATION_SITES": "0",
    "SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST": "1",
    "SGLANG_TPU_DSV41_DRAFT_FB_MEMO": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM": "all",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP": "1",
    "SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS": "1",
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": "6",
    "SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE": "1",
    "SGLANG_TPU_DSV41_IDX_SCORER_V382": "1",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK": "segment",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT": "0",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX": "split",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS": (
        "mk_layer_loop=0,mk_rec_bufs=12,mk_shared_after_dedup=1,mk_router_dots=1,mk_dedup_vec=1,mk_combine1=1,"
        "mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1"
    ),
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS": (
        "3:mk_layer_loop=0,mk_rec_bufs=6,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,mk_shared_after_dedup=1,"
        "mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1;"
        "4:mk_layer_loop=0,mk_rec_bufs=12,mk_combine1=1,mk_dedup_vec=1,mk_router_dots=1,mk_shared_after_dedup=1,"
        "mk_entry_prefetch=0,mk_gates_late=3,mk_att_pipe=1,mk_no_bounds=1,mk_stage_par=1"
    ),
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS": "2-7,8-13,14-19,20-23,24-27,28-31,32-35,36-39",
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER": "pallas_rmw_once",
    "SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST": "1",
    "SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED": "1",
    "SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE": "1",
    "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1",
    "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE": "1",
    "SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO": "1",
    "SGLANG_TPU_DSV41_STEP_START_IN_DRAFT": "1",
    "SGLANG_TPU_DSV41_VERIFY_FB_MEMO": "1",
    "SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE": "1",
    "SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE": "1",
}

# A decode bucket with more verify rows than SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS (24 by default: 4 requests) runs
# every megakernel segment unfused by design, so the megakernel's expected-engagement boot check must expect none: v2
# c8, c16 and c32 (default limit), v3 c16 (limit 48, 96 rows at 16 requests). v3 c8 (48 rows) keeps the check.
EXPECT_NONE_ENV: dict = {"SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT": "none"}

# What the kit's render_config.py sets on every AgentX boot.
KIT_SERVER_ARGS: dict = {"enable_metrics": False, "decode_log_interval": 40}
KIT_ENV: dict = {
    "SGLANG_LOG_MS": "1",
    "SGLANG_LOG_FORWARD_ITERS": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
SIM_ACCEPTANCE_ENV: dict = {
    "SGLANG_SIMULATE_ACC_LEN": "3.51",
    "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
}
# The kit pins the KV pool of a c4 boot (pod-r30 DSV41_PIN_MAX_TOTAL_TOKENS, 42,188 pages of 256): the pool is
# otherwise sized from free HBM and moves by a few pages between boots, and each size is a new set of programs. Every
# c4 tree's own pool is larger (MK trees 10,807,808+ tokens), so the pin binds. c8 and above run unpinned.
C4_KIT_SERVER_ARGS: dict = {"max_total_tokens": 10800128}


def build(base: dict, env: dict, server_args: dict, *, c4: bool = False) -> dict:
    """The launcher config a trial booted: its base recipe, the kit's settings, then the trial's own on top.

    V2_LOGIC_ENV switches on the logic the trial's tree ran unconditionally."""
    config = deepcopy(base)
    config["server_args"].update(KIT_SERVER_ARGS)
    config["runtime_env"].update(KIT_ENV)
    config["runtime_env"].update(V2_LOGIC_ENV)
    config["runtime_env"].update(SIM_ACCEPTANCE_ENV)
    config["runtime_env"].update(env)
    config["server_args"].update(server_args)
    if c4:
        config["server_args"].update(C4_KIT_SERVER_ARGS)
    return config
