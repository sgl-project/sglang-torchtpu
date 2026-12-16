# DeepSeek-V4.1-Flash AgentX recipes

`deepseek_v41_flash_dspark_c<N>.py` is the AgentX serving recipe for concurrency N
(c1 … c256) on one tpu7x 2x2x1 host with DSpark. Two layouts:

- c1, c4, c8, c16, c32: attention TP8 with EP4 local MoE (layout 2,
  `deepseek_v41_flash_layout2_*.py`). Few requests run at once, so every chip
  works on every request. c16 and c32 add the layout-2 env above c8
  (`deepseek_v41_flash_layout2_wide_env.py`).
- c64 … c256: attention DP8 / EP8. Each builds on
  `deepseek_v41_flash_dspark_agentx.py` (AgentX sizing),
  `deepseek_v41_flash_dspark.py` (DSpark on `deepseek_v41_flash.py`) and the
  shared env set in `deepseek_v41_flash_dspark_universal.py`, and overrides only
  what its concurrency needs.

`*_c4_dp8.py`, `*_c8_dp8.py`, `*_c16_dp8.py` and `*_c32_dp8.py` keep the earlier DP8
recipes at those points.

`deepseek_v41_flash_agx_v2_c<N>*.py` reproduce the AgentX v2 points (the best measured c4-c32 Perf Lab
trials, with the kit's benchmark settings); see `agentx-v2.md`.

`deepseek_v41_flash_agx_v3_c<N>*.py` reproduce the AgentX v3 points (FP8 Engram at c4-c16 on the v14 base, plus
opt-in variants); see `agentx-v3.md`.

    python3 -m benchmark.tpu.launch_server \
        --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_c64.py

## Rust TreeCore

Every recipe requires the Rust radix TreeCore
(`SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED=1`): startup fails instead of falling
back to the Python TreeCore, and each rank logs `Tree Core: RustTpuTreeCore`.
The release TPU image (`docker/tpu.Dockerfile`) builds the extension from
`rust/sglang-radix-tree` against its own torch. A custom image must build it
the same way, from an SGLang checkout with that image's torch installed and the
Rust toolchain pinned in `rust/rust-toolchain.toml` on `PATH`:

    python3 scripts/tpu/build_rust_tree_core.py

This writes the module into the installed `sglang.srt.mem_cache.rust_tree_core`
package.

## Session affinity (`affinity_proxy.py`)

With attention DP every rank keeps its own radix cache, so an agentic session must
reach the same rank turn after turn to hit its prefix. `affinity_proxy.py` sits in
front of the server and pins each conversation (and its subagents) to one DP rank
through the `X-Data-Parallel-Rank` header, using the Dynamo session headers AIPerf
sends.

    # server on :30000 (one of the recipes above), proxy on :30001
    python3 benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/affinity_proxy.py \
        --port 30001 --upstream-port 30000 --dp 8 \
        --log proxy.jsonl --summary proxy_summary.json

    # client: point AIPerf at the proxy and have it send the session headers
    AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true \
        aiperf profile --url http://localhost:30001 ...

`--dp` must match the server's attention DP size. Requests without a session header
are forwarded unpinned (the server's DP dispatcher places them).
