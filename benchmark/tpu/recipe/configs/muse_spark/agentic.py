"""Muse Spark AgentX on tpu7x 2x2x1 hosts (4 chips), one engine per host and client concurrency.

Every concurrency starts from _BASE (decode megakernel, 8-token DFlash, HiCache) and
applies its _Patch: KV layout (bf16 at c4/c8, fp8 1M-context elsewhere), running
requests, prefill/decode interval and megakernel row cap. The mode picks the engine:

- mixed: one TP8 server, prefill and decode together.
- prefill / decode: one Raiden P/D engine each, a PP2 x TP4 prefill host feeding a TP8
  megakernel decode host.

Every mode serves DFlash on the experimental spec worker, the only one that runs it on
a PP prefill.

The fp8 pool assumes a windowed draft: a DFlash2 config declaring is_hybrid_swa and
an all-SWA hybrid_layer_pattern keeps the draft's KV in the target's SWA slots;
main() writes it next to the checkpoint.

    bash benchmark/tpu/recipe/muse_spark_agentx_launcher.sh <mixed|prefill|decode> 16
    bash benchmark/tpu/recipe/muse_spark_agentx_launcher.sh mixed 16 --mk-prefill
    python3 -m benchmark.tpu.launch_server \\
        --config recipe/configs/muse_spark/agentic.py --concurrency 16   # mixed only

A P/D pair still needs its router, e.g. on the prefill host:

    python3 -m sglang_router.launch_router --pd-disaggregation --mini-lb \\
        --prefill http://<prefill>:30000 8998 --decode http://<decode>:30000 \\
        --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

from benchmark.tpu.recipe.configs.muse_spark.server import CONFIG as SERVER_CONFIG

# 7 proposals + the anchor; SIMULATED_ACC_LEN is InferenceX's reference for 8-token verify.
DRAFT_TOKENS = 8
SIMULATED_ACC_LEN = 4.05

# AgentX golden acceptance length of the DFlash2 draft by verify width (anchor included).
GOLDEN_AL = {8: str(SIMULATED_ACC_LEN), 4: "3.06"}

# Local weights main() serves; MODEL_ROOT holds both checkpoints.
MODEL_ROOT = Path("/models")
MODEL = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
DRAFT = "RadixArk/Muse-Spark-Open-DFlash2"
PORT = 8000
MODES = ("mixed", "prefill", "decode")

_BASE = deepcopy(SERVER_CONFIG)
_BASE["server_args"].update(
    {
        "context_length": 1048576,
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": "RadixArk/Muse-Spark-Open-DFlash2",
        "speculative_num_draft_tokens": DRAFT_TOKENS,
        "scheduler_recv_interval": 8,
        # Short turns share prefill batches with a long cold prompt, which keeps >= 1024 tokens of each.
        "prefill_chunk_share_min_tokens": 1024,
        "enable_cache_report": True,
        "enable_metrics": True,
        # HiCache: host pool = 2x device pool, written back on eviction over raiden.
        "enable_hierarchical_cache": True,
        "hicache_ratio": 2.0,
        "hicache_io_backend": "raiden",
        "hicache_mem_layout": "page_first_fused",
        "hicache_write_policy": "write_back",
    }
)
_BASE["runtime_env"].update(
    {
        # Acceptance is simulated so the curve compares speed, not draft quality.
        "SGLANG_SIMULATE_ACC_LEN": str(SIMULATED_ACC_LEN),
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        # The experimental spec worker only simulates acceptance with fixed draft tokens.
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "fixed",
        "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1",
        "SGLANG_SPEC_TP_SYNC": "rng",
        "SGLANG_TPU_ALLOW_SPEC_RECOMPILE": "1",
        "SGLANG_TPU_HOST_PADDING_NO_D2H": "0",
        # Packed KV heads halve the per-token KV bytes.
        "SGLANG_TPU_KV_PACK_HEADS": "1",
        # Decode megakernel (whole decoder in one Pallas kernel) and its attention tuning.
        "SGLANG_TPU_MUSE_MEGAKERNEL": "1",
        "SGLANG_TPU_MUSE_MK_ATTN_COL_MASK": "1",
        "SGLANG_TPU_MK_FOLD_ATTN_SCALE": "1",
        # DFlash2 draft: TP-sharded context projection, matmul conv, fp8 weight-only linears.
        "SGLANG_DFLASH_ROW_PARALLEL_FC": "1",
        "SGLANG_DFLASH_CONV_MATMUL_EXPAND": "1",
        "SGLANG_TPU_DFLASH_FP8_DRAFT": "1",
        # Checkpoint a long prefill into the radix tree every 128K tokens, not every chunk.
        "SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE": "131072",
        # Reserve each request's full max_new_tokens at admission: queue, never retract.
        "SGLANG_INIT_NEW_TOKEN_RATIO": "1.0",
        "SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR": "1.0",
    }
)


# bf16 token-major KV under the fixed token cap the agentic runs were tuned with.
_BF16_KV: dict[str, dict] = {
    "server_args": {"kv_cache_dtype": "bfloat16", "max_total_tokens": 917504},
    "runtime_env": {},
}

# fp8 sequence-along-lane KV (256 B/token), pool sized by HBM, batched RPA prefill.
_FP8_1M_KV: dict[str, dict] = {
    "server_args": {
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        "attention_backend": "pallas_tpu_rpa_batched",
        "speculative_draft_attention_backend": "pallas_tpu_rpa_v3",
        "schedule_policy": "fcfs",
        "tpu_compile_tokens": [1024, 2048, 4096],
        # The windowed draft frees its full-context KV for the target's pool.
        "mem_fraction_static": 0.95,
        "swa_full_tokens_ratio": 0.0625,
    },
    "runtime_env": {
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
        # Megakernel attention over SEQ_ALONG_LANE pools.
        "SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS": "512",
        "SGLANG_TPU_MK_SAL_FP8_DOT": "1",
        # Batched RPA prefill attention (SEQ_ALONG_LANE only).
        "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
        "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
        "SGLANG_TPU_RPA_ONES_V": "1",
        "SGLANG_TPU_RPA_TRANSPOSED": "1",
        "TPU_PREMAPPED_BUFFER_SIZE": "4294967296",
    },
}


def _patch(
    max_running_requests: int,
    kv: dict[str, dict] = _FP8_1M_KV,
    # Decode rounds between prefill batches: protects ITL, costs TTFT.
    prefill_decode_interval: int = 128,
    # A step is max_running_requests x DRAFT_TOKENS rows; past 32 the megakernel needs
    # its large-step program, and larger steps run the slow native decoder.
    mk_max_rows: int = 32,
) -> dict[str, dict]:
    rows = max_running_requests * DRAFT_TOKENS
    if rows > mk_max_rows:
        raise ValueError(f"{rows} rows per step > mk_max_rows {mk_max_rows}")
    return {
        "server_args": {
            **kv["server_args"],
            "max_running_requests": max_running_requests,
            "torch_compile_max_bs": max_running_requests,
            "tpu_compile_bs": list(range(1, max_running_requests + 1)),
            "prefill_decode_interval": prefill_decode_interval,
        },
        "runtime_env": {
            **kv["runtime_env"],
            "SGLANG_TPU_MUSE_MK_MAX_ROWS": str(mk_max_rows),
        },
    }


# Haolin's per-concurrency settings. Admission stays far below the concurrency because
# the megakernel caps a step at 48 rows (6 requests); the rest queue.
_PATCHES_BY_CONCURRENCY: dict[int, dict[str, dict]] = {
    1: _patch(2),
    4: _patch(1, kv=_BF16_KV),
    8: _patch(2, kv=_BF16_KV),
    16: _patch(2),
    24: _patch(6, mk_max_rows=48),
    28: _patch(6, mk_max_rows=48),
    32: _patch(6, prefill_decode_interval=16, mk_max_rows=48),
}


# --mk-prefill (mixed only): extend steps run the megakernel's prefill program, its expert
# input and post-expert projection gathered in e4m3. Needs the fp8 SEQ_ALONG_LANE pool.
MK_PREFILL_ENV = {
    "SGLANG_TPU_MUSE_MK_PREFILL": "1",
    "SGLANG_TPU_MUSE_MK_PREFILL_FP8_GATHER": "1",
}


def _apply(patch: dict[str, dict]) -> dict:
    config = deepcopy(_BASE)
    for section, overrides in patch.items():
        config[section].update(deepcopy(overrides))
    return config


# Both P/D engines.
_PD: dict[str, dict] = {
    "server_args": {
        "disaggregation_transfer_backend": "raiden",
        "host": "0.0.0.0",
        "watchdog_timeout": 3600,
        "dist_timeout": 3600,
    },
    "runtime_env": {
        "SGLANG_WARMUP_TIMEOUT": "3600",
        # These JobSet variables describe the public router, not its engines.
        "HOST": None,
        "PORT": None,
        # Each engine is rank 0 of its own one-host group, whatever TPU_WORKER_ID its pod has.
        "SGLANG_LAUNCHER_RANK": "0",
    },
}

_ROLES: dict[str, dict[str, dict]] = {
    "prefill": {
        "server_args": {
            "disaggregation_mode": "prefill",
            # Raiden's pipeline producer needs attention TP=1 (DP attention), while NVFP4
            # MoE needs fused-RS expert TP > 1; PP rejects the overlap schedule.
            "tp_size": 4,
            "dp_size": 4,
            "enable_dp_attention": True,
            # The DFlash draft shares the target head, sharded over attention TP under DP.
            "enable_dp_lm_head": True,
            "ep_size": 1,
            "pp_size": 2,
            "disable_overlap_schedule": True,
        },
        # The megakernel runs the whole decoder in one kernel, so it cannot be staged.
        "runtime_env": {"SGLANG_TPU_MUSE_MEGAKERNEL": "0"},
    },
    "decode": {
        "server_args": {
            "disaggregation_mode": "decode",
            # The decode HiCache (pd_decode_swa_hicache) rejects host_pool retraction.
            "disaggregation_decode_retraction_backup": "cpu_tensor",
        },
        # A non-PP decode names its layer pools to pull from the PP producer.
        "runtime_env": {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"},
    },
}


# P/D with a megakernel engine on both hosts (MUSE_PD_PREFILL_TP8=1): a TP8 prefill engine
# running the megakernel's prefill program feeds a TP8 megakernel decode over plain Raiden,
# with no pipeline producer on either side. Switched by environment so the launcher command
# stays `muse_spark_agentx_launcher.sh <prefill|decode> <concurrency>`:
#   MUSE_PD_PROFILE="running:verify:interval"  both engines' profile (default 16:4:64)
#   MUSE_PD_PREFILL=spep|sptp                  the prefill program (default spep)
#   MUSE_PD_ARGS_JSON / MUSE_PD_ENV_JSON       JSON merged over the rendered config by
#                                              main(); null drops a key
_PD_MK_PREFILL_PROGRAMS = ("spep", "sptp")


def _megakernel_pd_config(mode: str) -> dict:
    running, verify, interval = (
        int(x) for x in (os.environ.get("MUSE_PD_PROFILE") or "16:4:64").split(":")
    )
    if verify not in GOLDEN_AL:
        raise ValueError(f"no golden acceptance length for {verify}-token verify")
    program = os.environ.get("MUSE_PD_PREFILL") or "spep"
    if program not in _PD_MK_PREFILL_PROGRAMS:
        raise ValueError(f"MUSE_PD_PREFILL {program!r} is not one of {_PD_MK_PREFILL_PROGRAMS}")
    # The c16 patch carries the fp8 SEQ_ALONG_LANE pool both megakernel programs need.
    config = _apply(_PATCHES_BY_CONCURRENCY[16])
    args, env = config["server_args"], config["runtime_env"]
    rows = running * verify
    args.update(
        max_running_requests=running,
        torch_compile_max_bs=running,
        # Every count up to 12 and the cap: 13 to 15 requests pad to the cap's program.
        tpu_compile_bs=sorted({*range(1, min(running, 12) + 1), running}),
        prefill_decode_interval=interval,
        speculative_num_draft_tokens=verify,
    )
    env.update(
        {
            "SGLANG_SIMULATE_ACC_LEN": GOLDEN_AL[verify],
            "SGLANG_TPU_MUSE_MK_MAX_ROWS": str(max(32, -(-rows // 16) * 16)),
            # The tuned decode plan (4-token verify: ops._q4_tuned) needs both.
            "SGLANG_TPU_MUSE_MK_OPT": "1",
            "SGLANG_TPU_MUSE_MK_QBLOCK": "256",
            "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "15",
            "SGLANG_TPU_MK_SAL_FP8_DOT": "2",
        }
    )
    for section, overrides in _PD.items():
        config[section].update(deepcopy(overrides))
    if mode == "prefill":
        args.update(
            disaggregation_mode="prefill",
            # 8,192-token chunks and their two graphs.
            chunked_prefill_size=8192,
            max_prefill_tokens=8192,
            tpu_compile_tokens=[4096, 8192],
        )
        env.update(MK_PREFILL_ENV)
        env["SGLANG_TPU_MUSE_MK_PREFILL_SP"] = "1"
        if program == "spep":
            # prefill/spep on the EP weight layout: whole experts per rank.
            args["ep_size"] = 8
            env.pop("SGLANG_TPU_MUSE_MK_PREFILL_FP8_GATHER", None)
            env.update(
                {
                    "SGLANG_TPU_MUSE_MOE_MODE": "ep",
                    "SGLANG_TPU_MUSE_MK_EXPERT_GROUP": "0",
                    "SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT": "1",
                    "SGLANG_TPU_MUSE_MK_EP_ARM": "mixed",
                }
            )
    else:
        args.update(deepcopy(_ROLES["decode"]["server_args"]))
        # HiCache needs the radix tree, which a decode only keeps when asked.
        args["disaggregation_decode_enable_radix_cache"] = True
    config["group"] = {"hosts": 1}
    return config


def get_config(concurrency: int, mode: str = "mixed", mk_prefill: bool = False) -> dict:
    if mode != "mixed" and os.environ.get("MUSE_PD_PREFILL_TP8") == "1":
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} is not one of {MODES}")
        return _megakernel_pd_config(mode)
    if concurrency not in _PATCHES_BY_CONCURRENCY:
        raise ValueError(
            f"no patch for concurrency {concurrency}; defined: {sorted(_PATCHES_BY_CONCURRENCY)}"
        )
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    config = _apply(_PATCHES_BY_CONCURRENCY[concurrency])
    if mode != "mixed":
        for patch in (_PD, _ROLES[mode]):
            for section, overrides in patch.items():
                config[section].update(deepcopy(overrides))
        # One engine on this host; launch_server starts no router for it.
        config["group"] = {"hosts": 1}
    if mk_prefill:
        if mode != "mixed":
            raise ValueError(
                f"--mk-prefill runs extend steps on the megakernel: mixed only, not {mode}"
            )
        if config["runtime_env"].get("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV") != "1":
            raise ValueError(
                f"--mk-prefill needs the fp8 SEQ_ALONG_LANE pool; concurrency {concurrency} "
                "serves bf16 token-major KV"
            )
        config["runtime_env"].update(MK_PREFILL_ENV)
    return config


def _write_swa_draft(model_root: Path) -> Path:
    """The windowed draft: DFLASH weights linked under a config declaring every layer SWA."""
    source, target = model_root / DRAFT, model_root / f"{DRAFT}-swa"
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name == "config.json":
            continue
        link = target / path.name
        if link.is_symlink():
            link.unlink()
        if not link.exists():
            link.symlink_to(path)
    draft_config = json.loads((source / "config.json").read_text())
    draft_config["is_hybrid_swa"] = True
    draft_config["hybrid_layer_pattern"] = [1] * draft_config["num_hidden_layers"]
    (target / "config.json").write_text(json.dumps(draft_config, indent=2))
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve one Muse Spark AgentX engine.")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("concurrency", type=int)
    parser.add_argument("--dry-run", action="store_true", help="print the config only")
    parser.add_argument(
        "--mk-prefill",
        action="store_true",
        help="run extend steps on the megakernel's prefill program (MK_PREFILL_ENV)",
    )
    args = parser.parse_args(argv)
    config = get_config(args.concurrency, mode=args.mode, mk_prefill=args.mk_prefill)
    config["server_args"].update(
        model_path=str(MODEL_ROOT / MODEL),
        served_model_name=MODEL,
        speculative_draft_model_path=str(MODEL_ROOT / f"{DRAFT}-swa"),
    )
    if args.mode == "mixed":
        config["server_args"].update(host="0.0.0.0", port=PORT)
    # Tuning hook: JSON objects merged over the rendered config; null drops a key.
    for section, var in (
        ("server_args", "MUSE_PD_ARGS_JSON"),
        ("runtime_env", "MUSE_PD_ENV_JSON"),
    ):
        for key, value in json.loads(os.environ.get(var) or "{}").items():
            if value is None:
                config[section].pop(key, None)
            else:
                config[section][key] = value
    print(json.dumps(config, indent=1))
    if args.dry_run:
        return 0
    _write_swa_draft(MODEL_ROOT)
    path = Path(f"/tmp/muse_agentx_{args.mode}_c{args.concurrency}.json")
    path.write_text(json.dumps(config))
    from benchmark.tpu.launch_server import main as launch

    return launch(["--config", f"@{path}"])


if __name__ == "__main__":
    raise SystemExit(main())
