"""four_layer_long.py with decode context parallelism over the host's eight ranks.

Each rank keeps one eighth of every request's MLA pages and DSA index keys, so a
host's KV pool holds eight times the tokens of the replicated cache (Kimi-K3.1-Pro
on 16 chips holds about 532K replicated tokens, under its 1M context). Prefill and
decode attend each rank's stripe and merge the partial results by log-sum-exp.
The DSA attention token split (each rank attends its own indexer rows over the
whole cache) needs the whole cache on every rank and is off.

    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/four_layer_long_dcp.py
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.kimi_k3_1.four_layer_long import (
    CONFIG as FOUR_LAYER_LONG,
)

DCP_SIZE = 8

CONFIG = deepcopy(FOUR_LAYER_LONG)
CONFIG["server_args"].update(
    {
        "dcp_size": DCP_SIZE,
        # The TPU merge all-gathers the log-sum-exps and reduces the outputs.
        "dcp_comm_backend": "ag_rs",
    }
)
CONFIG["runtime_env"].update(
    {
        "SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT": "0",
        # The index keys striped like the MLA pages (replicated otherwise).
        "SGLANG_TPU_DCP_SHARDED_INDEX": "1",
    }
)
