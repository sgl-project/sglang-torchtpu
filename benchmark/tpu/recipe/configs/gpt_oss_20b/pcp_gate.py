"""GPT-OSS-20B PCP8 warmup for the PR gate's needle probe."""

from copy import deepcopy

from benchmark.tpu.recipe.configs.gpt_oss_20b import pcp

CONFIG = deepcopy(pcp.CONFIG)
# PCP8 splits long prompts across eight ranks. Even a full 8192-token chunk
# fits the 2048-row bucket per rank. Only short probes bypass PCP here.
# Skip warming the 8192-row plain and PCP graphs used by the general recipe.
CONFIG["server_args"]["tpu_compile_tokens"].remove(pcp.PREFILL_TOKENS)
