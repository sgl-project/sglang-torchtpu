"""The tiny Kimi-K3.1 of tiny.py as a Raiden P/D pair: one 2x2x1 tpu7x host (tp8/ep8) per engine.

The roles are pd.py's over tiny.py: the prefill keeps the prefix cache, and the
decode keeps none and holds a retracted request in host tensors. With
KIMI_K31_TINY_MODEL set on both hosts (tiny.prepare_model), run the prefill and
the router on one host and the decode on the other:

    SGLANG_LAUNCHER_HOSTNAMES=<prefill host>,<decode host> SGLANG_LAUNCHER_RANK=0 \\
        python3 -m benchmark.tpu.launch_server --config recipe/configs/kimi_k3_1/pd_tiny.py
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/kimi_k3_1/pd_tiny.py:DECODE_CONFIG
"""

from copy import deepcopy

from benchmark.tpu.recipe.configs.base import PD_SINGLEHOST_GROUP
from benchmark.tpu.recipe.configs.kimi_k3_1.pd import roles
from benchmark.tpu.recipe.configs.kimi_k3_1.tiny import CONFIG

GROUP = deepcopy(PD_SINGLEHOST_GROUP)
PREFILL_CONFIG, DECODE_CONFIG = roles(CONFIG)
