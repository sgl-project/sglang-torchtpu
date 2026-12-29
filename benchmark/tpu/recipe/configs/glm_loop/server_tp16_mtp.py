"""GLM LoopLM tp16 (server_tp16.py) with its MTP head as a linear NEXTN draft.

Run the same command on both hosts:

    MODEL_PATH=<checkpoint> python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/glm_loop/server_tp16_mtp.py

The draft is one plain DSA layer with its own KV layer and indexer; the
checkpoint sets no index_share_for_mtp_iteration, so every draft step runs the
indexer. GLM_LOOP_MTP_INDEX_SHARE=1 reuses the committed row's top-k instead.

Batches of more than GLM_LOOP_MTP_MAX_BS requests (by batch bucket) verify only
the bonus row, without drafts: core's --speculative-adaptive config, routed by
batch size. GLM_LOOP_MTP_MAX_BS=0 drafts at every batch size.

GLM_LOOP_REQUEST_FEATURES=1 serves structured output, tool_choice, logprobs,
penalties and logit_bias under MTP (SGLANG_TPU_SPEC_REQUEST_FEATURES, xgrammar
backend); off by default, those requests are refused.
"""

import json
import os
import tempfile
from copy import deepcopy

from benchmark.tpu.recipe.configs.glm_loop.server_tp16 import CONFIG as _TP16_CONFIG

# GLM-5.2 decode reference: 5 steps, topk 1, 6 draft tokens.
NUM_STEPS = int(os.environ.get("GLM_LOOP_MTP_STEPS", "5"))
# Drafts per step by batch bucket, "min_bs:steps,...", e.g. "1:5,3:2,5:1,33:0"; overrides
# NUM_STEPS / MAX_BS. Each slot covers buckets from its min_bs up to the next slot.
STEPS_BY_BS = {
    int(bs): int(steps)
    for bs, steps in (
        item.split(":")
        for item in os.environ.get("GLM_LOOP_MTP_STEPS_BY_BS", "").split(",")
        if item
    )
}
if STEPS_BY_BS:
    NUM_STEPS = max(STEPS_BY_BS.values())
INDEX_SHARE = os.environ.get("GLM_LOOP_MTP_INDEX_SHARE", "0") == "1"
# Aligned decode90k (wave 6): MTP 5/1/6 beat plain decode at 1 and 4 requests,
# lost from 8 (24.1 vs 21.2 ms TPOT); buckets 5-8 pad to 8.
MAX_BS = int(os.environ.get("GLM_LOOP_MTP_MAX_BS", "4"))
# Request features under MTP (SGLANG_TPU_SPEC_REQUEST_FEATURES) and the xgrammar
# backend. Opt-in until TPU shows text-only TPOT unchanged with them on.
REQUEST_FEATURES = os.environ.get("GLM_LOOP_REQUEST_FEATURES", "0") == "1"


def _adaptive_config(num_steps: int, max_bs: int) -> str:
    """Path of core's adaptive config: num_steps drafts up to max_bs requests, none above
    (or STEPS_BY_BS's slots)."""
    slots = STEPS_BY_BS or {1: num_steps, max_bs + 1: 0}
    config = {
        str(bs): {"candidate_steps": [steps]} for bs, steps in sorted(slots.items())
    }
    tag = (
        "_".join(f"{bs}-{steps}" for bs, steps in sorted(slots.items()))
        if STEPS_BY_BS
        else f"s{num_steps}_b{max_bs}"
    )
    path = os.path.join(tempfile.gettempdir(), f"glm_loop_mtp_adaptive_{tag}.json")
    with open(path, "w") as f:
        json.dump(config, f)
    return path


def with_mtp(base: dict) -> dict:
    """``base`` serving the checkpoint's MTP head as a NEXTN draft."""
    config = deepcopy(base)
    args = config["server_args"]
    if INDEX_SHARE:
        share = {"index_share_for_mtp_iteration": True}
        overrides = json.loads(args.get("json_model_override_args") or "{}")
        overrides.update(share)
        overrides["text_config"] = {**overrides.get("text_config", {}), **share}
        args["json_model_override_args"] = json.dumps(overrides)
    args.update(
        {
            "speculative_algorithm": "NEXTN",
            "speculative_draft_model_path": args["model_path"],
            "speculative_eagle_topk": 1,
            "speculative_num_steps": NUM_STEPS,
            "speculative_num_draft_tokens": NUM_STEPS + 1,
            "speculative_adaptive": MAX_BS > 0 or bool(STEPS_BY_BS),
            "speculative_adaptive_config": (
                _adaptive_config(NUM_STEPS, MAX_BS)
                if MAX_BS > 0 or STEPS_BY_BS
                else None
            ),
            # Young-generation GC ~70x rarer: a collection on one TP rank stalls
            # every rank at the next all-reduce.
            "gc_threshold": [50000, 100, 100],
        }
    )
    if REQUEST_FEATURES:
        # Structured output and named / required tool_choice need a backend.
        args["grammar_backend"] = "xgrammar"
    config["runtime_env"].update(
        {
            # MTP runs on the experimental chain spec worker (TpuChainSpecWorker).
            "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
            # Grammar, logprobs, penalties and logit_bias under MTP.
            "SGLANG_TPU_SPEC_REQUEST_FEATURES": "1" if REQUEST_FEATURES else "0",
            # Greedy draft and accept agree across ranks; sync only random draws.
            "SGLANG_SPEC_TP_SYNC": "rng",
            # One scheduler per TP rank on its own NUMA-local cores.
            "SGLANG_SET_CPU_AFFINITY": os.environ.get("GLM_LOOP_CPU_AFFINITY", "1"),
            # Steps without drafts at batch buckets >= this skip the draft commit
            # (0: never; 8 = every no-draft bucket here: -0.5 / -1.1 ms per step at
            # cc8 / cc64 at ctx 101,376).
            # Requests that draft again afterwards accept 5-12% less for ~64 tokens;
            # a radix hit on generated tokens drafts over a draft-KV hole. Opt-in.
            "SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS": os.environ.get(
                "GLM_LOOP_MTP_SKIP_COMMIT_MIN_BS", "0"
            ),
        }
    )
    return config


CONFIG = with_mtp(_TP16_CONFIG)
# Fixed pool: 5 requests of 90,000 + 1,024 (712 pages each). mem 0.9's pool (562,048)
# left too little HBM: libtpu evicted and reloaded the 4096-token prefill program each chunk.
CONFIG["server_args"]["max_total_tokens"] = int(
    os.environ.get("GLM_LOOP_MAX_TOTAL_TOKENS", str(5 * 712 * 128))
)
