"""Kimi-K3.1-Pro's settings on the K3_PROGRAM colocated recipe
(:func:`colocated_defaults`): its model, its DSpark draft at a pinned revision,
its pre-shard, the kernel settings and the AgentX serving settings.

The decode verifies its drafts unless K3_PROGRAM_SIMULATE_ACC_LENGTHS asks for
simulated acceptance: "curve" simulates the draft's InferenceX AgentX curve
(ACC_LENGTHS; infx/golden_al_distribution, drafts sampled probabilistically,
block verification), and "drafts:length,..." gives mean acceptance lengths per
draft width (bonus token included). Each verify then accepts a drawn number of
drafts without checking them and takes the target's greedy token after them,
whatever the request's sampling parameters, and the worker logs a warning with
the rates.
"""

import os

MODEL = "moonshotai/Kimi-K3.1-Pro"
# Inferact/Kimi-K3.1-Pro-DSpark, a Qwen3-style speculator (GQA, 2048-token
# sliding window) drafting from a ring, which shares the target's embedding and
# LM head. Pinned (id@revision; the worker loads it from the Hugging Face cache
# and logs the revision it loaded) at the revision of InferenceX's Kimi-K3.1
# curve (InferenceX #5102), and that curve per draft width. Its pre-shard reads
# the shared weights from the target checkpoint (preshard dspark --draft DIR
# --checkpoint DIR).
DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark@e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f"
ACC_LENGTHS = "7:4.16,3:3.08,1:1.86"
# The TensorCore's highest DVFS clock (p-state 7): the MXU, vector and scalar
# work runs faster; the interconnect is unchanged.
LIBTPU_EXTRA = "--xla_tpu_dvfs_p_state=7"


def colocated_defaults(config: dict) -> dict:
    """Kimi-K3.1-Pro on the K3_PROGRAM recipe ``config``: its model, DRAFT, the
    pre-shard, the host-side bookkeeping, the tokenizer's segment
    cache and token-id array, the radix tree's byte keys, a prefill wait of 150
    rounds, LIBTPU_EXTRA, Prometheus metrics and no reasoning or tool-call
    parser. Each environment setting follows its variable when set
    (K3_PROGRAM_LIBTPU_EXTRA="" drops the clock flag)."""
    args, env = config["server_args"], config["runtime_env"]
    args["model_path"] = MODEL
    env["SGLANG_TPU_K3_PROGRAM_DRAFT"] = DRAFT
    lengths = os.environ.get("K3_PROGRAM_SIMULATE_ACC_LENGTHS", "")
    env["SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS"] = (
        ACC_LENGTHS if lengths == "curve" else lengths
    )
    env["SGLANG_TPU_K3_PROGRAM_PRESHARDED"] = os.environ.get(
        "SGLANG_TPU_K3_PROGRAM_PRESHARDED", "/presharded-k31"
    )
    for name, default in (
        ("SGLANG_TPU_K3_PROGRAM_OPT_HOST_BOOKKEEPING", "1"),
        # A session's next turn encodes only the messages it adds.
        ("SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS", "8000000"),
        # The chat's token ids travel as one int64 array, checked against the
        # vocabulary as an array; the radix tree keys pages by their bytes.
        ("SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY", "1"),
        ("SGLANG_TPU_KIMI_TOKENIZER_OPT_ARRAY_VOCAB_CHECK", "1"),
        ("SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS", "1"),
    ):
        env[name] = os.environ.get(name, default)
    env["SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS"] = os.environ.get(
        "K3_PROGRAM_PREFILL_WAIT", "150"
    )
    add_libtpu_flags(env, os.environ.get("K3_PROGRAM_LIBTPU_EXTRA", LIBTPU_EXTRA))
    # AgentX's client scrapes the server's Prometheus metrics.
    args["enable_metrics"] = True
    # Replies stream the model's text as content, without reasoning_content or
    # tool_calls (reasoning_parser and tool_call_parser kimi_k3 split them out).
    # InferenceX takes Kimi's parsers out of its synthetic-acceptance runs
    # (they stop streaming on unverified draft tokens).
    for key in ("reasoning_parser", "tool_call_parser"):
        args.pop(key, None)
    return config


def add_libtpu_flags(env: dict, flags: str) -> None:
    """Set libtpu ``flags`` (space- or comma-separated) on top of ``env``'s
    LIBTPU_INIT_ARGS, replacing a flag of the same name. runtime_env replaces
    the inherited environment, so an exported LIBTPU_INIT_ARGS has no effect:
    K3_PROGRAM_LIBTPU_EXTRA carries extra flags instead."""
    extra = flags.replace(",", " ").split()
    if not extra:
        return
    names = {flag.split("=", 1)[0] for flag in extra}
    kept = [
        flag
        for flag in (env.get("LIBTPU_INIT_ARGS") or "").split()
        if flag.split("=", 1)[0] not in names
    ]
    env["LIBTPU_INIT_ARGS"] = " ".join(kept + extra)
