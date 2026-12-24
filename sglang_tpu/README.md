# sglang_tpu: SGLang's TPU backend as an out-of-tree plugin

All TPU-only code of `sglang-torchtpu` lives in this package (dist `sglang-tpu`).
The sglang fork in `python/` shrinks toward a pinned upstream commit as its TPU
edits move here or go upstream as seams. This file is the operational summary.

## Install

Both distributions install editable, side by side:

```bash
pip install -e python/            # the sglang fork (dist "sglang")
pip install --no-deps -e .        # this plugin (dist "sglang-tpu")
```

`--no-deps` keeps pip from re-resolving the fork's dependency tree; the editable
fork already satisfies the plugin's `sglang` requirement.

Both TPU platform entry points live in this distribution, so a TPU host needs
it installed for either mode. Entry points are read from the install metadata:
after pulling a change to them, re-run both commands above.

## Two platform identities, one code base

| Mode | Select with | Platform class | `is_out_of_tree()` | Status |
|---|---|---|---|---|
| B (default) | `SGLANG_PLATFORM=tpu_oot` or unset | `sglang_tpu.platform.TpuOOTPlatform` (`PlatformEnum.OOT`, `is_tpu()` True) | True | default path and what all TPU CI lanes run |
| A (fallback) | `SGLANG_PLATFORM=tpu` | `sglang_tpu.tpu_platform.TpuSRTPlatform` (`PlatformEnum.TPU`) | False | opt-in legacy fallback while mode B bakes |

Both identities are entry points of this distribution (`pyproject.toml`):
`tpu_oot = sglang_tpu:activate` and `tpu = sglang_tpu:activate_intree`.
`tpu` only activates when named: with `SGLANG_PLATFORM` unset the loader
calls every installed `activate()` and errors when two answer.

## Mode-B divergences (gates that take a different arm under OOT)

Measured against the fork at the wave-0 move; re-audit after every sync.

Closed: hybrid-SWA MHA models (the OOT pool and allocator arms mirror the TPU
arms); the import-time `init_backend()` call (`TpuOOTPlatform.init_backend`
defers to the worker bootstrap); MLA and sparse attention (DSA) pool
construction (`TpuOOTPlatform` inherits `TpuSRTPlatform`'s pool builders);
`get_device_memory_capacity`, which reports nothing for TPU in both modes.

Open: none.

Different arm, same outcome for every configuration that runs:

- Speculative worker selection: core's `get_platform_worker_cls` asks
  `get_speculative_worker_cls` itself in mode B; in mode A the AFTER hook in
  `hooks/spec_worker.py` asks it. Same worker, same adaptive answer.
- `--prefill-only-disable-kv-cache`: the pool-family check refuses OOT pools,
  but argument resolution already rejects the flag on TPU in both modes (it
  needs the fa3/fa4 prefill backend).
- DFLASH draft backend: mode B falls back to `pallas_tpu_rpa_v3` for a backend
  `speculative/draft_utils.py` cannot build on TPU; mode A fails at construction.
- `SGLANG_PROFILE_V2=1` with the `"TPU"` activity: mode B records a torch
  `PrivateUse1` trace (which reaches xprof through torch_tpu's Kineto plugin
  on torch >= 2.12), while mode A records none.

## Layout

```
sglang_tpu/
  __init__.py            activate_intree() / activate() for the tpu / tpu_oot entry points
  platform.py            TpuOOTPlatform (identity + the gate-required methods)
  tpu_platform.py        TpuSRTPlatform, the in-tree identity (moved here as-is)
  envs.py  hooks/  compat/
  attention/pallas/      Pallas attention kernels (was layers/attention/pallas)
  moe/pallas/            Pallas MoE kernels (was layers/moe/pallas)
  disaggregation/{tpu,raiden}/
  graph_runner/          decode graph runner + ViT compile runners
  <everything else>      was python/sglang/srt/hardware_backend/tpu/
```

The old paths under `python/sglang/srt/` are one-file re-export shims so
in-flight branches keep importing; they are deleted once the open-PR backlog
drains. Do not add code to them.

`tools/plugin/inventory.py` lists every hook and runtime patch with the core
attributes it replaces; `tools/plugin/scoreboard.py` prints every debt counter
of the migration. The TPU Plugin Scoreboard workflow publishes both daily.

## Rules for new TPU code

1. New TPU-only modules go here, never under `python/sglang/srt/`.
2. Core never imports this package at module scope. A function-scope import
   inside an `is_tpu()` guard is tolerated during the migration and counted by
   the ratchet lint (`tools/plugin/check_tpu_branches.py`); the baseline may
   only go down.
3. Prefer, in order: an existing platform method or capability flag; a registry
   populated from `init_backend()` (`register_attention_backend`,
   `BaseFusedOp.register_oot_forward`); a resolution hook; subclass-and-override
   through a factory; a seam PR upstream carried as a `hooks/` entry until it
   merges. A new `is_tpu()` branch in core needs a linked upstream seam issue.
4. Env vars: declare new TPU-only variables in `sglang_tpu/envs.py`. The
   existing `SGLANG_TPU_*` entries stay in `sglang.srt.environ` until their
   core readers move; never declare one name in both registries.

## Hooks

`core_hooks.register` is the `tpu_oot_hooks` entry point of this distribution.
The loader skips the general plugins of a platform distribution only when it
provides none of the selected platform, so the hooks load with `SGLANG_PLATFORM`
set to `tpu`, set to `tpu_oot`, or unset. Deployments that restrict general
plugins with `SGLANG_PLUGINS` must list `tpu_oot_hooks` rather than the retired
`tpu_hooks` name (including in mode A with `SGLANG_PLATFORM=tpu`). `register()`
runs once per process and only on TPU, since every host installs the plugin.

## Tests

`test/registered/tpu/**` and `test/registered/unit/hardware_backend/tpu/**`
stay where they are (`test/run_suite.py` only collects `test/registered/**`).
The e2e smoke suites honour an inherited `SGLANG_PLATFORM`, so mode B is
`SGLANG_PLATFORM=tpu_oot python test/registered/tpu/e2e/<file>.py`.
CI picks the mode per lane (`render_jobset.py --platform`, the `platform`
input of `_tpu-test.yml` and `_external-tpu-test.yml`). Every TPU CI lane
(PR gate, single-host and multi-host nightlies, P/D, accuracy, perf, combo,
release, and external) defaults to mode B (`tpu_oot`); mode A (`tpu`) remains
selectable via `--platform tpu` or `SGLANG_PLATFORM=tpu`.

## P/D KV offload from prefill DRAM to decode DRAM

Prefill stays the primary prefix cache. Before host pressure discards a cold
cached branch, prefill pushes its full-attention KV from its own DRAM into the
DRAM of the decode that served the branch. When the branch returns and misses
on prefill, prefill recalls it from decode DRAM into its own DRAM, and normal
admission loads it into HBM. No HBM page and no staging slot is used on either
role, and both HiCache write policies are supported. The decode keeps pushed
branches only; it does not cache its own generation requests.

Enable HiCache on both roles with `--enable-hierarchical-cache
--hicache-io-backend tpu-sync` and decode radix caching with
`--disaggregation-decode-enable-radix-cache`, then set one switch on both
roles:

```bash
SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1
```

Unsupported settings are refused, never run without the offload. An engine
stops at start, naming the setting, with: a GDN/Mamba model, the unified KV
pool, pipeline parallelism (`--pp-size` above 1) or the Raiden pipeline
transfer, context or data parallelism,
speculative decoding, `--sleep-on-idle`, a transfer or HiCache I/O backend
other than `tpu-sync`, an
L3 storage backend, HiCache or the radix cache off, the Rust radix tree, or a
tpu-sync build without the host-to-host read API
([google/tpu-sync@32568d35](https://github.com/google/tpu-sync/commit/32568d35)
or later). A pair fails its requests with the reason when the switch is on for
one role only or when the roles differ in attention-TP size (resharding).

On a hybrid sliding-window model (GPT-OSS) the offload also moves the last
sliding window of each branch, through an SWA host pool on both roles. The
pool is sized as upstream sizes a hybrid host stack, by `--hicache-ratio` or
a `--hicache-size` split by device bytes, and the model needs `--page-size`
above 1. Such a model resumes at a length only with the window
that ends there, and a branch carries one window, at its end: a prompt that
extends an offloaded branch recalls it, a prompt that shares only its beginning
does not. Under `write_back` a branch is offloaded once, whole, so requests
that share a prefix and then diverge get no recall from decode DRAM; the
prefill's own host tier still serves them while it holds the prefix, since it
keeps upstream's window of every evicted node. Under `write_through` a growing
branch is offloaded at successive lengths and they recall from decode DRAM too.

A decode whose DRAM is full declines a push; that is back-pressure, counted in
the `[victim-push]` log line. A prefill starts pushes only while it has a
request queued or running, so an engine left alone settles its transfers (a
declined or unanswered push within 60 s) and goes idle. A cache flush is
refused while transfers are in flight and can be retried. The Raiden socket I/O
timeouts default to disabled and the native session deadline does not interrupt
a blocked TCP operation: without them, a peer host that vanishes mid-transfer
without closing its connections keeps this engine's pages pinned and the engine
non-idle. Set them on both roles (either role sends KV):

```bash
export TPU_RAIDEN_PREFILL_{HANDSHAKE_ACK_READ,FINAL_ACK_READ,PAYLOAD_READ,HANDSHAKE_WRITE,PAYLOAD_WRITE}_TIMEOUT_S=60
export TPU_RAIDEN_DECODE_{HANDSHAKE_READ,PAYLOAD_READ,ACK_WRITE,PAYLOAD_WRITE}_TIMEOUT_S=60
```

## Prefill L2 extension into decode DRAM

An alternative to the offload above, with its own switch (the two cannot be
on together). Each prefill's HiCache host (L2) tier spills its coldest pages
into host RAM lent by the decodes and reads them back when a prompt returns. The tier is
exclusive: a page lives in the prefill's own host pool or in decode RAM, so
the prefill's effective L2 is its own pool plus its share of every decode's
slab. The prefill owns all metadata (which page is where); a decode only
lends RAM, with no tree, no index and no scheduler involvement, and its own
prefix cache is a separate choice.

- A decode rank builds a standalone raiden host pool, the slab, split into
  equal shares, one per prefill. One agent thread per rank serves the peer
  prefill ranks: it grants shares, reads spilled pages into them and
  registers them for fills.
- The prefill keeps the coldest `SGLANG_L2_EXT_SPILL_AHEAD_TOKENS` of its host
  leaves already spilled, so eviction never waits for a copy: a spilled leaf
  is evicted first and stays reachable through the prefill's index. A run
  goes to the decode that served the session while it has room. Which runs
  are spilled is set by `SGLANG_L2_EXT_SPILL_POLICY`: `all`, `static` (a
  conversation that has returned), or `adaptive` (also the classes of runs
  that came back after being evicted unspilled).
- When a prompt resumes at least `SGLANG_L2_EXT_FILL_MIN_PAGES` pages deeper
  from decode RAM than from the prefill's own cache, the request waits in
  bootstrap while the prefill reads those pages into its host pool, then is
  admitted normally. A fill that does not finish within
  `SGLANG_L2_EXT_FILL_TIMEOUT_S` (half the bootstrap timeout by default) is
  given up and the prompt is computed.
- Spills yield to P/D transfers: a decode rank starts a spill read only while
  it has at most `SGLANG_L2_EXT_SPILL_PD_QUEUE_MAX` P/D receives in flight and
  under `SGLANG_L2_EXT_SPILL_RX_LIMIT_MBPS` per host, and a prefill rank starts
  spills only while its own P/D sends are within the same bound. Fills read in
  the direction P/D leaves idle.

Enable HiCache on the prefill with `--enable-hierarchical-cache
--hicache-io-backend raiden`, then set the switch on both roles and size the
decode slab:

```bash
# Both roles.
SGLANG_ENABLE_PREFILL_L2_EXTENSION=1
# Decode: slab RAM per rank, in decimal GB, and the number of prefills.
SGLANG_L2_EXT_DECODE_SIZE_GB=48
SGLANG_L2_EXT_DECODE_SHARES=3
```

Unsupported settings are refused, never run without the extension. An engine
stops at start, naming the setting, with: a GDN/Mamba model or a hybrid
sliding-window model with compressed window state, the unified KV pool,
pipeline parallelism or (on the decode) the Raiden pipeline transfer, context
or data parallelism, a transfer backend other than raiden, a tpu-sync build
without the host-to-host read API
([google/tpu-sync@32568d35](https://github.com/google/tpu-sync/commit/32568d35)
or later), the offload above switched on too, and on the decode a slab size
of 0. The prefill also refuses
speculative decoding whose drafter keeps KV of its own (a target-verified
drafter that reads the target's pages is fine),
`--sleep-on-idle`, optimistic prefill, a HiCache I/O
backend other than raiden, write-back HiCache, an L3 storage backend, HiCache
or the radix cache off, and a radix tree core whose host tier the extension
cannot read. It reads the Python core's nodes, and a native core that
implements `NativeHostTierCore` (`l2_extension/host_tier.py`); this repo's
Rust core does not. A pair fails its requests with the reason when
the switch is on for one role only or when the roles differ in attention-TP
size (resharding).

On a hybrid sliding-window model (GPT-OSS) a spilled run carries the window
that ends at its end, when the prefill's SWA host pool still holds it; a run
spilled without one is no resume point (counted as `spilled_no_window`). Such
a model needs `--page-size` above 1.

Every grant is bound to the model path and revision and to the page layout,
so a decode serving another model refuses it. A decode restart or a lapsed
share only costs misses: the prefill drops what it stored there. The
counters (spill coverage of host evictions, fills, ghost hits, remote use)
are in the periodic `[l2-ext]` log lines of both roles.

The Raiden socket I/O timeouts default to disabled, and the native session
deadline does not interrupt a blocked TCP operation: without them, a peer
host that vanishes mid-transfer without closing its connections keeps this
engine's pages pinned and the engine non-idle. Set them on both roles:

```bash
export TPU_RAIDEN_PREFILL_{HANDSHAKE_ACK_READ,FINAL_ACK_READ,PAYLOAD_READ,HANDSHAKE_WRITE,PAYLOAD_WRITE}_TIMEOUT_S=60
export TPU_RAIDEN_DECODE_{HANDSHAKE_READ,PAYLOAD_READ,ACK_WRITE,PAYLOAD_WRITE}_TIMEOUT_S=60
```

## Muse Spark multimodal

`models/muse_spark.py` is the text decoder; `models/muse_spark_omni.py` adds the
NaViT vision tower (adapted from upstream SGLang PR
[#44666](https://github.com/sgl-project/sglang/pull/44666), commit
`26305be7f410`) and is the registered `MuseSparkForConditionalGeneration`.
Image and video serving needs `--enable-multimodal`,
`SGLANG_EXTERNAL_MM_MODEL_ARCH=MuseSparkForConditionalGeneration` and
`SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=sglang_tpu.multimodal`.

The vision encoder is replicated and complete images are distributed across
attention-TP ranks; CPU features stay on the host until their encoder rank
prepares patches. Live check:
[`test_tpu_muse_spark_mm_pd_multihost.py`](../test/registered/tpu/e2e/test_tpu_muse_spark_mm_pd_multihost.py)
(images and video over P/D), with `SGLANG_TPU_USE_LIVE_SERVER=1` and
`BASE_URL` pointing at the router.

## Startup cleanup

Before the scheduler-ready handshake, all ranks join pending compilation saves
and release startup file-cache pages. This also covers direct `Engine` and Rust
launches without a `/freeze_gc` request. Each host scans its files once per cleanup
pass; all ranks finish before the handshake returns.

The existing `/freeze_gc` request repeats compiler-artifact cleanup to cover files
used or created by subsequent warmup, then clears export records and JAX caches,
collects garbage, freezes GC and trims freed host heap pages. Checkpoint eviction
is completed by scheduler readiness and is not repeated during this pass. Python
HTTP startup waits for this second pass before reporting readiness. Direct
`Engine` callers can also call `freeze_gc()` after their own warmup. Keeping cleanup
in this lifecycle ensures temporary objects are collected before `gc.freeze()`
retains the remaining objects. Explicit `/freeze_gc` calls also run the cleanup
hooks. Under PP the stages dispatch the freeze in different loop iterations, so
each rank cleans up without a world barrier: only the lock-guarded native compiler
cache is removed, and the reply does not wait for the other stages.

Attention DP with shared MLP scheduling requires global control broadcasts:
`--enable-dp-attention-local-control-broadcast` and elastic EP scaling are rejected
because independently received freeze requests can deadlock with scheduling
collectives. DWDP's independent scheduling is exempt from this check.

`SGLANG_TPU_RELEASE_CHECKPOINT_PAGE_CACHE=0` keeps target and draft checkpoint
shards cached. `SGLANG_TPU_RELEASE_COMPILE_ARTIFACTS=0` keeps the native compiler
cache pages. Both releases default on. The compiler cache namespace comes from
`TORCH_TPU_TIER2_COMPILATION_CACHE`; empty or unset selects `default`,
and `disabled` skips it. Other namespaces are untouched. Disk-backed files are
advised with `POSIX_FADV_DONTNEED` and remain on disk. Disposable native, AOT and
JAX compiler files on tmpfs/ramfs are removed; lock files and directories remain.
Advice is not a measurement of resident memory freed.

After serial weight loading, checkpoint eviction runs in the background during
graph warmup and is joined before scheduler readiness. Overlapped weight loading
uses synchronous eviction at readiness, after all readers finish. Reusing files
after cleanup can require storage reads. After freeze cleanup, one rank per host
logs cgroup `memory.current` in bytes; this diagnostic does not gate readiness.

JAX cache clearing leaves loaded serving executables alive, but new shapes may
need retracing. `SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED=0` skips export-record
clearing, JAX cache clearing, CPU-backend release, garbage collection before
freezing and startup heap trimming. File-cache release retains its separate
opt-outs.

## Pipeline stage hand-off

Pipeline stages hand activations on in lockstep by default (`pp_wave.py`): one
collective-permute that every device launches in the same order, so each round
lasts as long as the slowest forward in flight and the pipeline drains with
zero launches.

- `SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1` selects the buffered hand-off
  (`pp_buffered.py`). Each stage sends a forward's output to the same column of
  the next stage with a point-to-point send as soon as the forward is launched,
  so a stage waits only for its own input. The scheduler loop keeps
  `--pp-async-batch-depth 1` unless set; any depth of at least 1 is accepted.
- `SGLANG_TPU_PP_BUFFERED_SEND_DEPTH` (default `2`) caps the forwards a stage
  queues for sending before it blocks.
- Needs torch_tpu 0.2.0 and libtpu 0.0.50 or later; a start-up self-test checks
  the routing and the bytes and fails fast otherwise.
- HBM: a device holds up to `8 + SGLANG_TPU_PP_BUFFERED_SEND_DEPTH` hand-off
  buffers of the largest token bucket x hidden size (plus the aux capture slots
  under Eagle3 or DFlash) in the model dtype, about 94 MiB each for GPT-OSS-120B
  at 16384 rows, and one zero residual per bucket. The KV budget reserves this
  worst case, and each stage checks at start-up that it fits next to the KV
  cache, failing with the size it needs if not.
- Not supported with DP attention or prefill context parallelism.

## Fixed-cohort benchmark gate

- Enable with `SGLANG_TPU_BENCHMARK_BATCH_SIZE=N` (default: `0`, disabled).
- Send a native batch with base request ID `hourly-batch:<unique-cohort>`;
  normalization appends `_0` through `_N-1`. Use `x-rid` if the router overrides
  request IDs. Untagged requests bypass the gate.
- Unified and P/D emit first tokens as ready. Decode waits for all first tokens
  and, for P/D, KV transfers. Unified disables decode mixing during prefill.
- Decode timing runs from the first decode forward to the last request completion.
  Token counts exclude the prefill token and clip SBD output at the stop boundary.
- `/server_info` exposes `benchmark_batch_gate`: cohort ID, decode duration,
  decode output tokens, gate wait duration, and TPOT.
- Requires DP1/attention-DP1/CP1/PP1, device-resident decoder KV, and capacity for
  the full batch. Mixed cohorts, retraction, invalid completion, or timeout fail
  the benchmark. `SGLANG_TPU_BENCHMARK_TIMEOUT_SEC` defaults to `600`.

## Diffusion (multimodal_gen)

`multimodal_gen/` holds the diffusion TPU code. The `tpu_oot` entry point of
`sglang.multimodal_gen.platforms` selects `multimodal_gen.platform.TpuOOTPlatform`
whenever `torch.tpu` is registered; `SGLANG_DIFFUSION_PLATFORM_OVERRIDE=tpu_oot`
names it explicitly. Core has no built-in TPU diffusion platform.
`TpuOOTPlatform` is a `PlatformEnum.OOT` platform that keeps `is_tpu()` true and
adds:

- `--attention-backend tpu_splash_attn`, the `AttentionBackendEnum.OOT` backend.
- The slice layout (`adjust_server_args`): unset `--nnodes`, `--node-rank` and
  `--dist-init-addr` come from GKE's `TPU_WORKER_HOSTNAMES` and `TPU_WORKER_ID`,
  and the launcher picks the single-host slicebuilder ports once for its workers.
- torch.compile with the `tpu` backend and static shapes; compile-cache tags for
  the rank assignment and the kernel inputs; TeaCache dropped and VAEs left out
  of the pipeline's compile (the MiniMax-H3 video VAE compiles its ViT blocks
  itself with `SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE`, below);
  `--offload-during-compile` off.
- Regional-compile regions of a model marked SPMD-safe (Wan, Z-Image) keep their
  collectives in one program (torch_tpu's `spmd_safe`, with its own cache tag);
  `fusion_barrier` is XLA's optimization barrier; every rank drains its device
  queue at the end of each request.
- `--attention-backend hybrid_window_attn_h3` for VDN-H3 (`minimax_h3/vdn.py`):
  the window softmax as resumed ring-step kernel calls and the Ulysses
  exchanges compiled per DiT block and video size, the Video DeltaNet branch
  between them, one graph per stage (torch_tpu miscompiles it whole);
  Newton-Schulz inverts the delta rule's I + A (`{"vdn_spd_inverse":
  "cholesky"}` keeps the Cholesky chain).
- Checkpoints read on the host, then moved (safetensors cannot open `tpu:N`);
  the Ulysses output all-to-all exchanges heads-major outputs in head slabs.
- `--ring-degree` (non-causal, by K/V all-gather) on the splash backend, its
  default under ring; an automatic selection may give it to any layer that takes
  `torch_sdpa`.
- Subgroup collectives need every rank (`supports_rank_subset_collectives`), so
  LTX-2's two-stage refinement runs on every CFG rank. A subset of ranks hangs
  with CFG-parallel and Ulysses on the two-stage pipeline.
- `qwen_image21_vae.py`, installed on the loaded Qwen-Image 2.1 VAE by
  `TpuOOTPlatform.optimize_vae`: the up blocks' DupUp3D shortcut for one latent
  frame as a strided channel slice plus a nearest 2x upsample, bit-identical,
  instead of an 8-D permute whose layout conversion is slow at unaligned latent
  sizes.
- Runtime patches applied at worker init (`multimodal_gen/worker.py`), each with
  the debt header: `rope.py` (RoPE without stride-2 lane access), `noise.py`
  (bfloat16/float16 `torch.randn` on TPU devices drawn in float32 and rounded),
  `tpu_splash_attn.py` (unmasked `USPAttention` ring calls routed to
  `TpuSplashAttentionImpl.forward_ring` for the Pallas ring kernels, falling
  back to K/V all-gather; off with `SGLANG_TPU_ENABLE_DIFFUSION_RING_KERNEL=0`),
  `qwen_image21.py` (Qwen-Image 2.1 prefix padded to 512 rows with its real
  length and image rows on device, prefix-then-target resumable attention,
  pair-swap RoPE, prompt tokens padded to 256, spmd-safe regional blocks; the
  target attention runs on `qwen_image21_lazy_attention.py`'s kernels, which
  round differently from the splash backend's ring steps:
  `SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX=0` goes back to those; under
  Ulysses 8, `qwen_image21_ulysses_attention.py` runs them and the block's four
  all-to-alls as one kernel, off with
  `SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION=0`),
  `wan_animate_2.py` (Wan-Animate-2's flex in-context attention as flash-kernel
  calls, one compiled graph for every block), `qwen_image.py` (Qwen-Image
  prompt rows padded to 512 with real key counts on device, host-built RoPE,
  prompt tokens padded to 256, spmd-safe blocks, serial CFG),
  `lingbot_video_moe.py` (LingBot-Video-MoE: experts on the Pallas fused MoE, a
  joint sequence in 512-token buckets sharded across Ulysses ranks, the
  requested frame count, serial CFG; the server process takes the last two for
  LingBot-Video-MoE configs) and the MiniMax-H3 package `minimax_h3/`:
  - `patches.py`: packed sequences padded to a multiple of 512 rows, only the
    50 DiT blocks compiled, the breakable-CUDA-graph break point skipped,
    regionally compiled blocks marked spmd-safe, the embedding built with
    shapes that do not move with the prompt length;
  - `image.py`: MiniMax-H3-Image takes the splash backend as its dense
    attention (default and accepted; the server process installs this part
    too), and its packed sequence pads through the same 512-row buckets, or
    to the DiT megakernel's rows when `SGLANG_TPU_ENABLE_H3_MEGAKERNEL` packs
    its blocks (the video blocks; at Ulysses 8 set
    `SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=640` for images, not the video recipe's rows);
  - `kernels/qk_norm_rope.py`: QK RMSNorm + partial RoPE as one Pallas kernel
    on eligible TPU calls;
  - `decode.py` and `vae_opt.py`, installed on the video VAE by
    `TpuOOTPlatform.optimize_vae`: with 2 or more decode ranks, the tiled
    decode's (clip, tile) units dealt over the ranks as one list and gathered in
    waves of about a clip, with bit-identical frames; and, off by default, the
    VAE fast path of requests at quality "lossless" or "high" ("exact" requests
    keep the stock bits): `SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS`
    (x_embedder and proj_out in fp32), `SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS`
    (each ViT block as five Pallas calls),
    `SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE` (each ViT block torch.compiled)
    and `SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=N` (in the flat decode, a rank's
    units of a wave in decoder calls of up to N);
  - `image_vae.py`, installed on the MiniMax-H3-Image VAE by
    `TpuOOTPlatform.optimize_vae`: on requests at quality "lossless", each
    decode rank decodes its round-robin share of the 256-pixel tiles and the
    tiles are all-gathered once (the CUDA path's split), then assembled a tile
    row at a time with the stock blend (bit-identical to the per-tile loop);
    "exact" requests keep the stock decode;
  - `ulysses_overlap.py`: the two Ulysses all-to-alls per block pipelined per
    head group behind attention, with `kernels/ulysses_pack.py` writing
    QK-norm + RoPE into the exchange buffers; on when the worker set the async
    all-to-all libtpu flags, which it does only for an H3 or Qwen-Image 2.1
    pipeline with Ulysses > 1 and no ring (Qwen-Image 2.1 runs its serial
    exchanges asynchronously with them). To turn them off, put
    `--xla_tpu_enable_async_all_to_all=false` in `LIBTPU_INIT_ARGS`: the
    worker appends neither flag when the launcher turned either off.

  Worker init also registers srt's ATen fallbacks
  (`sglang_tpu.patches._register_aten_fallbacks`, e.g. `logaddexp`).
- `multimodal_gen/wan_vae.py`, installed on each loaded Wan VAE by
  `TpuOOTPlatform.optimize_vae` (with the debt header): the mid-block attention
  over the whole gathered frame under a spatial-parallel decode; opt-in, the
  last convolution at a zero-padded width and XLA options for the decode only.

Gates that take the OOT arm:

- `CustomOp` dispatch: the dispatch key is `tpu`, so ops reach `forward_tpu`
  where they define it and `forward_native` otherwise.
- `get_torch_library_dispatch_key()`: `PrivateUse1` instead of `CUDA`; its only
  caller registers the CUDA flash-attention op, which TPU never selects.
- `get_all_to_all_communicator_cls()`: answered explicitly with the base
  communicator.
- `build_torch_compile_kwargs()`: compiles with `get_compile_backend()` (`tpu`)
  and drops the mode. Worker init turns off dynamo's automatic dynamic shapes,
  as `dynamic=False` would.
