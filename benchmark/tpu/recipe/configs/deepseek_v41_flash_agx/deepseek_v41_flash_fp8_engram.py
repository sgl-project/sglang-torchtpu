"""FP8 Engram variant of the DSV4.1 AgentX DP8 recipes (both Engram layers in HBM at FP8).

The shipped per-c recipes serve the Engram tables as MXFP4 (requantized from the
checkpoint's FP8 tables while loading, `engram_embed_quant: mxfp4`). This variant
keeps the checkpoint's FP8 rows instead:

- `engram_embed_quant` dropped from json_model_override_args, so the tables stay FP8;
- SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS: FP8 shards as int32 words on the word lookup path;
- SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE: one host-assembled transfer per array;
- SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES: free the host copies after the upload;
- SGLANG_TPU_DSV41_DECODER_TAIL_CAP: skip the never-used decoder-tail programs (needs
  prefill_max_requests <= 4 and decode rows <= 512; the boot check refuses otherwise).

FP8 tables take more HBM per rank than MXFP4, so the KV pool is smaller. The shipped dspark_c* recipes are unchanged;
these variants are separate configs.
"""

import json
from copy import deepcopy

FP8_ENGRAM_RUNTIME_ENV: dict[str, str] = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES": "1",
    "SGLANG_TPU_DSV41_DECODER_TAIL_CAP": "1",
}


# Layout 2 (TP8): the Engram SparseCore gather and spread pad keep the FP8 words
# packed; without them the unpacked words do not fit at compile time.
LAYOUT2_FP8_ENV = {
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER": "1",
    "SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD": "1",
}


def apply_fp8_engram(
    config: dict,
    mem_fraction_static: float | None = None,
    prefill_max_requests: int | None = None,
) -> dict:
    """A copy of an AgentX recipe CONFIG serving FP8 Engram tables in HBM.

    ``prefill_max_requests`` sets the DECODER_TAIL_CAP precondition on a recipe
    that leaves it unset (the layout-2 recipes)."""
    out = deepcopy(config)
    server_args = out["server_args"]
    overrides = json.loads(server_args["json_model_override_args"])
    quant = overrides["quantization_config"]
    if quant.pop("engram_embed_quant", None) != "mxfp4":
        raise ValueError("expected an MXFP4-Engram recipe (engram_embed_quant: mxfp4)")
    server_args["json_model_override_args"] = json.dumps(overrides)
    if prefill_max_requests is not None:
        server_args["prefill_max_requests"] = prefill_max_requests
    pmr = server_args.get("prefill_max_requests")
    if pmr is None or int(pmr) > 4:
        raise ValueError("DECODER_TAIL_CAP needs prefill_max_requests set and <= 4")
    # Mirrors decoder_replay.check_decoder_tail_cap: a decode batch a peer's extend
    # turns into an extend keeps one decoder row per request, at most the largest
    # batch bucket, which must stay <= 512 (the largest decoder row bucket).
    batch_buckets = server_args.get("tpu_compile_bs") or []
    if batch_buckets and max(batch_buckets) > 512:
        raise ValueError("DECODER_TAIL_CAP needs the largest batch bucket <= 512")
    if mem_fraction_static is not None:
        server_args["mem_fraction_static"] = mem_fraction_static
    out["runtime_env"].update(FP8_ENGRAM_RUNTIME_ENV)
    return out
