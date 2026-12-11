# DeepSeek-V4.1-Flash AgentX recipes

`deepseek_v41_flash_dspark_c<N>.py` is the AgentX serving recipe for concurrency N
(c1 … c256) on one tpu7x 2x2x1 host with DSpark. Two layouts:

- c1, c4, c8: attention TP8 with EP4 local MoE (layout 2,
  `deepseek_v41_flash_layout2_*.py`). Few requests run at once, so every chip
  works on every request.
- c16 … c256: attention DP8 / EP8. Each builds on
  `deepseek_v41_flash_dspark_agentx.py` (AgentX sizing),
  `deepseek_v41_flash_dspark.py` (DSpark on `deepseek_v41_flash.py`) and the
  shared env set in `deepseek_v41_flash_dspark_universal.py`, and overrides only
  what its concurrency needs.

`*_c4_dp8.py` and `*_c8_dp8.py` keep the earlier DP8 recipes at those points.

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

## c256 with shared host FP8 Engram tables

The `deepseek_v41_flash_dspark_host_fp8_c256.py` recipe keeps the Layer 1 and
Layer 14 checkpoint FP8 weights and scales in shared host RAM. Target verify
prefetches the requested rows inside its existing compiled forward. The recipe
uses the same four-chip topology as c256 and sets the KV pool to 14,068,992
tokens per rank. Allow about 189 GiB of host RAM for the two shared mappings
in addition to the rest of the serving process.

Start from a working v12 TPU environment with the Rust TreeCore described
above. Install the plugin from this checkout into that environment and launch
from the repository root:

```bash
python3 -m pip install --no-deps -e .
export MODEL=/path/to/DeepSeek-V4.1-Flash
python3 -m benchmark.tpu.launch_server \
    --config recipe/configs/deepseek_v41_flash_agx/deepseek_v41_flash_dspark_host_fp8_c256.py
```

On first use, the plugin runs `c++` to build the two packaged C++ sources into
`~/.cache/sglang_tpu/engram/worker_<source-hash>.so`. Provide a Linux C++17
compiler on `PATH`, standard headers, pthread and libdl development files, and
a writable cache directory for the serving user. Subsequent launches reuse the
cached library. No separate PJRT build or binary download is required.

The runtime must provide `tpu_sync.api.torch.raw_transfer`. The plugin uses
`PinnedHostView` when available. The fallback resolves private symbols in the
installed TorchTPU wheel and is gated to PyTorch `2.11.0` and
`torch-tpu==0.2.1.dev20261028201649`. For a different wheel, use a compatible
runtime exposing `PinnedHostView`. Both paths use the same native row worker.

To exercise the native worker and verify packed rows on a TPU, run
`python3 -m pytest -q test/manual/tpu/test_dsv41_engram_host_signal.py`.
For a control run with the same host tables and KV pool, append
`--runtime-envs '{"SGLANG_TPU_DSV41_ENGRAM_HOST_SIGNAL":"0"}'` to the launch command.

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
