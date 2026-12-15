"""Muse Spark AgentX on one tpu7x host (tp8, 4 chips) at the model's native 1M context.

The per-concurrency server configs of the Dec 2 AgentX sweep at concurrency
1, 4, 8, 16, 22 and 32, as one profile table on top of agentx_base.py.
agentx_c<N>.py is the config of one swept point; README.md shows how to boot a
point and replay the AgentX traces against it.

    python3 -m benchmark.tpu.launch_server \
        --config recipe/configs/muse_spark/agentx_c22.py

Every point runs fp8 KV in the SEQ_ALONG_LANE layout (batched RPA prefill,
megakernel decode, 256-token pages) with host KV offload through HiCache over
raiden, FCFS admission, and DFlash on the experimental spec worker verifying a
fixed 8 tokens at conc 1 and 4 tokens from conc 4. The draft is served through
a windowed copy of its config (windowed_draft.py), so its KV lives in the
target's sliding-window slots. Acceptance is pinned to the AgentX golden
acceptance length (pass --eval to verify for real).

Print any profile, swept or not, as a launcher JSON config:

    python3 -m benchmark.tpu.recipe.configs.muse_spark.agentx --conc 22

MOE_MODE=ep: the same profile on the EP megakernel (PR #2231): EP8 experts,
extend on prefill/spep, decode and verify on decode/spep, 8-token verify.
EP_ARM picks gather / a2a / mixed (default mixed).

    MOE_MODE=ep python3 -m benchmark.tpu.recipe.configs.muse_spark.agentx --conc 22

The megakernel prefill program and block-256 experts are on by default, as the
Dec 2 AgentX curve ran them; --no-mk-prefill / --mk-qblock 0 turn them off.
"""

import argparse
import json
import os
from copy import deepcopy

from benchmark.tpu.recipe.configs.muse_spark.agentx_base import CONFIG as AGENTIC_CONFIG
from benchmark.tpu.recipe.configs.muse_spark.windowed_draft import default_dir

SWEPT = (1, 4, 8, 16, 22, 32)

# conc: (running requests, verify tokens, decode steps between prefill batches).
PROFILES = {
    # Dec 2 swept points (musespark-fp4-tpuv7-sglang-agentic-dflash.yaml).
    # conc 1 runs 2 running requests so a session's subagent turns run beside it;
    # 8-token verify (golden AL 4.05) wins at 1-2 active requests, 4-token (3.06) above.
    1: (2, 8, 128),
    4: (1, 4, 128),
    8: (2, 4, 128),
    16: (16, 4, 256),
    22: (16, 4, 256),
    # 20 running requests x 4 verify tokens = 80 verify rows.
    32: (20, 4, 64),
    # Additional non-swept points kept for reruns.
    7: (3, 8, 128),
    9: (4, 4, 128),
    10: (8, 4, 64),
    26: (19, 4, 64),
}
DEFAULT_PROFILE = (16, 4, 64)

# conc: host pool GB per rank (None: hicache_ratio), for points served by the
# experimental spec worker (fixed verify width).
EXP_WORKER_HICACHE_GB = {
    1: None,
    4: None,
    7: None,
    8: None,
    9: None,
    10: None,
    16: 72,
    22: 72,
    26: 72,
    32: 72,
}

# AgentX golden acceptance length of Muse Spark's DFlash2 draft (thinking on),
# by draft tokens per verify (verify width minus the current token).
GOLDEN_AL = {
    1: "1.85",
    2: "2.54",
    3: "3.06",
    4: "3.44",
    5: "3.70",
    6: "3.93",
    7: "4.05",
}

# --mk-decode: decode megakernel Waves 1-4 and stacked expert grouping.
MK_DECODE_ENV = {
    "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "15",
    "SGLANG_TPU_MUSE_MK_OPT": "1",
}

# --draft-mk: the DFlash2 draft step and the verify-path draft KV write each run as
# one program around a Pallas kernel (megakernels/dflash_megakernel).
DRAFT_MK_ENV = {
    "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL": "1",
    "SGLANG_TPU_DFLASH_FUSED_KV_WRITER": "1",
    "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK": "1",
}

# --mk-prefill: extend steps run the megakernel's prefill program (prefill/sptp),
# with the decode Waves 1-4 and stacked expert grouping.
MK_PREFILL_ENV = {
    "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "15",
    "SGLANG_TPU_MUSE_MK_OPT": "1",
    "SGLANG_TPU_MK_SAL_FP8_DOT": "2",
    "SGLANG_TPU_MUSE_MK_PREFILL": "1",
    "SGLANG_TPU_RPA_TRANSPOSED": "1",
}

# MOE_MODE=ep: the env _validate_ep_serving requires (PR #2231).
EP_ENV = {
    "SGLANG_TPU_MUSE_MOE_MODE": "ep",
    "SGLANG_TPU_MUSE_MK_QBLOCK": "256",
    "SGLANG_TPU_MUSE_MK_PREFILL": "1",
    "SGLANG_TPU_MUSE_MK_PREFILL_SP": "1",
    "SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT": "1",
}
EP_DROPPED_ENV = ("SGLANG_TPU_MUSE_MK_KPERM",)
EP_VERIFY = 8


def apply_ep(config, *, running, simulate_acceptance, ep_arm):
    """Adapt a profile to the EP megakernel (EP8 experts, 8-token verify)."""
    args, env = config["server_args"], config["runtime_env"]
    args["ep_size"] = 8
    # Replicated wo (64 MiB/layer/rank) eats the 0.95 headroom at extend precompile.
    args["mem_fraction_static"] = 0.93
    args["speculative_num_draft_tokens"] = EP_VERIFY
    for name in EP_DROPPED_ENV:
        env.pop(name, None)
    env.update(EP_ENV)
    env["SGLANG_TPU_MUSE_MK_EP_ARM"] = ep_arm
    env["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = str(-(-running * EP_VERIFY // 16) * 16)
    if simulate_acceptance:
        env["SGLANG_SIMULATE_ACC_LEN"] = GOLDEN_AL[EP_VERIFY - 1]
    return config


def compile_bs(running, verify):
    """Batch buckets: 1, the request cap, and every count whose verify step fills
    the megakernel's 8-row tiles (above 8 requests, 9-12 kept for q4); other counts
    pad up to the next bucket."""
    if running == 20 and verify == 4:
        # c32: a program for every request count, so no step pads a request.
        return list(range(1, running + 1))
    if running in (16, 19) and verify == 4:
        # 9-11 decoding requests get their own programs instead of padding to 12.
        return sorted({*range(1, 13), 16, running})
    if verify == 4 and running <= 12:
        return list(range(1, running + 1))
    buckets = [1] + [
        b for b in range(2, running) if b * verify % 8 == 0 and (b <= 8 or b % 4 == 0)
    ]
    return buckets + [running] if running > 1 else buckets


def megakernel_rows(running, verify):
    """Largest verify step (requests x width, padded to 8 rows)."""
    rows = running * verify
    return -(-rows // 8) * 8


def config_for(
    conc,
    *,
    draft_model_path=None,
    simulate_acceptance=True,
    mk_prefill=True,
    mk_decode=False,
    draft_mk=False,
    mk_qblock=256,
    moe_mode="tp",
    ep_arm="mixed",
):
    """Build the server config for one AgentX concurrency.

    simulate_acceptance=False verifies for real (evals); throughput runs commit
    drafts at the golden acceptance length regardless of the target logits.
    """
    running, verify, interval = PROFILES.get(conc, DEFAULT_PROFILE)
    # From conc 16: 72 GB write-through host pool per rank, 30% SWA share,
    # sessions, and 8192-token prefill chunks under the megakernel prefill program.
    large = conc >= 16
    config = deepcopy(AGENTIC_CONFIG)
    args, env = config["server_args"], config["runtime_env"]
    # Pool follows the HBM budget; agentx_base.py pins a smaller token cap.
    args.pop("max_total_tokens")
    args.update(
        {
            "served_model_name": args["model_path"],
            # The 1M AgentX corpus replays prompts up to ~990K tokens: keep the
            # model's native context.
            "context_length": None,
            "max_running_requests": running,
            "torch_compile_max_bs": running,
            "tpu_compile_bs": compile_bs(running, verify),
            # Each prefill graph at 1M context holds its own page-table-sized
            # metadata in host RAM: three fit beside the ratio-2.0 host pool, so
            # a typical turn runs a smaller graph than a padded 4096 one.
            "tpu_compile_tokens": [4096] if large else [1024, 2048, 4096],
            "speculative_draft_model_path": draft_model_path or default_dir(),
            "speculative_num_draft_tokens": verify,
            "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
            "schedule_policy": "fcfs",
            "prefill_decode_interval": interval,
            # Short turns share prefill batches with a long cold prompt (>= 1024 tokens each).
            "prefill_chunk_share_min_tokens": 1024,
            "page_size": 256,
            "kv_cache_dtype": "fp8_e4m3",
            "attention_backend": "pallas_tpu_rpa_batched",
            # The windowed draft frees its full-context KV for the target's pool.
            "mem_fraction_static": 0.95,
            "swa_full_tokens_ratio": 0.0625,
            "enable_hierarchical_cache": True,
            "hicache_io_backend": "raiden",
            "hicache_mem_layout": "page_first_fused",
            # Host pool = ratio x device pool per rank; an explicit size (GB per
            # rank) overrides the ratio.
            "hicache_ratio": 3.0 if large else 2.0,
            "hicache_size": (EXP_WORKER_HICACHE_GB.get(conc) or 56) if large else None,
            # Write-through copies KV to the host once cached, so a device
            # eviction never waits for a write-back.
            "hicache_write_policy": "write_through" if large else "write_back",
        }
    )
    if large:
        # The client's X-Correlation-ID (one per conversation and per subagent)
        # keys one radix session per conversation. A session covers the prompt
        # end of its latest turn; covered KV leaves the host pools last, while
        # device eviction stays LRU.
        args.update(
            {
                "hicache_swa_fraction": 0.3,
                "enable_session_radix_cache": True,
                "session_id_header": "X-Correlation-ID",
                "session_leaf_at_prompt_end": True,
                "session_coverage_host_only": True,
            }
        )
    if running >= 16 and conc > 16:
        # While fewer than 6 requests decode and prefill waits, end the interval
        # after 8 decode steps so admission refills the decode batch.
        args.update(
            {
                "prefill_decode_interval_min_bs": 6,
                "prefill_decode_interval_below_min_bs": 8,
            }
        )
    env.update(
        {
            # Reserve each request's full max_new_tokens at admission: long
            # requests queue instead of retracting.
            "SGLANG_INIT_NEW_TOKEN_RATIO": "1.0",
            "SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR": "1.0",
            "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
            # Radix-tree checkpoints of a long prefill: every 16K tokens from
            # conc 16 keeps a sliding window close below where a resumed turn
            # leaves the cached prompt.
            "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": "16384"
            if large
            else "131072",
            # Megakernel decode attention over the fp8 SEQ_ALONG_LANE pool:
            # 512-token chunks on sliding-window layers, scale folded into q, fp8 MXU dots.
            "SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS": "512",
            "SGLANG_TPU_MK_FOLD_ATTN_SCALE": "1",
            "SGLANG_TPU_MK_SAL_FP8_DOT": "2",
            # Batched-RPA prefill tiles (SEQ_ALONG_LANE).
            "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
            "SGLANG_TPU_RPA_ONES_V": "1",
            "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
            "SGLANG_TPU_RPA_TRANSPOSED": "1",
            # Back off the per-step TP HiCache ack reduce while no rank has a ready ack.
            "SGLANG_HICACHE_QUIET_SYNC_EVERY": "50",
            "TPU_PREMAPPED_BUFFER_SIZE": "4294967296",
            # Outlast AIPerf's pooled keep-alive connections (300 s).
            "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
        }
    )
    rows = megakernel_rows(running, verify)
    if rows > 32:
        # The megakernel takes steps of up to 32 rows by default.
        env["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = str(rows)
    if conc in EXP_WORKER_HICACHE_GB:
        env.update(
            {
                "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
                # Host launch path at low batch: Dynamo guards only the forward
                # inputs, and since the worker never compiles after warmup, the
                # frozen draft/verify forwards evaluate only the guards that pick
                # a precompiled graph.
                "SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER": "1",
                "SGLANG_TPU_ALLOW_SPEC_RECOMPILE": "0",
                "SGLANG_TPU_DECODE_SKIP_GUARD_EVAL": "1",
            }
        )
    if simulate_acceptance:
        env.update(
            {
                "SGLANG_SIMULATE_ACC_LEN": GOLDEN_AL[verify - 1],
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                # Real draft tokens, as InferenceX's driver sets: fixed ones never close <think>.
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            }
        )
    if mk_decode:
        env.update(MK_DECODE_ENV)
    if draft_mk:
        env.update(DRAFT_MK_ENV)
    if mk_prefill:
        env.update(MK_PREFILL_ENV)
        if large:
            # prefill/sptp (TP experts): an 8192-token chunk costs 30.0 us/token
            # vs 33.2 at 4096 (62 layers, device time); shorter turns keep 4096.
            args.update(
                chunked_prefill_size=8192,
                max_prefill_tokens=8192,
                tpu_compile_tokens=[4096, 8192],
            )
    if mk_qblock:
        # Block-256 requantized fp4 experts (#2131) and the key-column mask.
        env["SGLANG_TPU_MUSE_MK_QBLOCK"] = str(mk_qblock)
        env["SGLANG_TPU_MUSE_MK_ATTN_COL_MASK"] = "1"
    if moe_mode == "ep":
        apply_ep(
            config,
            running=running,
            simulate_acceptance=simulate_acceptance,
            ep_arm=ep_arm,
        )
    elif moe_mode != "tp":
        raise ValueError(f"MOE_MODE={moe_mode!r}: tp or ep")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conc", type=int, required=True)
    parser.add_argument(
        "--draft-model-path", help="default: windowed_draft.py's directory"
    )
    parser.add_argument(
        "--eval", action="store_true", help="verify for real (no simulated acceptance)"
    )
    parser.add_argument(
        "--mk-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="megakernel prefill program and its settings (MK_PREFILL_ENV; default on)",
    )
    parser.add_argument(
        "--mk-decode",
        action="store_true",
        help="decode megakernel Waves 1-4 and expert grouping only (MK_DECODE_ENV)",
    )
    parser.add_argument(
        "--draft-mk",
        action="store_true",
        help="DFlash2 draft megakernel and fused draft KV writer (DRAFT_MK_ENV)",
    )
    parser.add_argument(
        "--mk-qblock",
        type=int,
        default=256,
        help="fp4 experts requantized to one scale per this many K rows (default 256, 0 off)",
    )
    args = parser.parse_args(argv)
    config = config_for(
        args.conc,
        draft_model_path=args.draft_model_path,
        simulate_acceptance=not args.eval,
        mk_prefill=args.mk_prefill,
        mk_decode=args.mk_decode,
        draft_mk=args.draft_mk,
        mk_qblock=args.mk_qblock,
        moe_mode=os.environ.get("MOE_MODE", "tp"),
        ep_arm=os.environ.get("EP_ARM", "mixed"),
    )
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
