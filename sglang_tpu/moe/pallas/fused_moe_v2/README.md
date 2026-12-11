# Fused EP MoE v2: model integration

This package ports the common MoE kernels from vllm-torchtpu `epic/dsv41`
at `ef2599d3d4342f41d2ad223b266e126299862b53`, including the shared-expert
kernel and related tests. File headers retain their upstream source paths.
Models, including the separate DeepSeek V4.1 package, call one entry point:

```python
from sglang_tpu.moe.pallas.fused_moe_v2 import WeightFormat, fused_ep_moe_v2

routed, next_load = fused_ep_moe_v2(
    x, w1, w2, w1_scale, w2_scale, gating,
    topk=6, renormalize=True, mesh=ep_mesh, capacity=128,
    weight_format=WeightFormat.FP4, rhs_qb=512,
    scoring_fn="sqrtsoftplus", score_bias=score_bias,
    hash_topk_ids=hash_topk_ids,  # None on ordinary top-k layers
    expert_slot=expert_slot, expert_load=load,
    dispatch="all_gather",  # Or "push", with explicit push_options.
)
```

This is a kernel contract, not a serving-backend registration or a model
weight loader. The caller owns the EP mesh, weight conversion, layout and
accumulator lifetime. TPU execution and model integration must be validated
separately from CPU table tests and TPU-target export.

## Static placement and load accounting

- `gating` and `score_bias` use **logical expert** order. `hash_topk_ids`, when
  present, also contains logical IDs; it changes selection, not score weights.
  Do not remap those IDs to physical slots before calling this kernel.
- Weights, weight scales and expert biases use **physical slot** order, with
  the same expert axis on every operand. Every replica must hold the same
  logical expert's weights. The physical slot count is divisible by EP size.
- `expert_slot` is replicated `int32[E_logical, R]`. Each row contains at least
  one valid physical slot followed by `-1` padding. The model's loader must
  validate slot bounds, ownership and replica contents before device upload;
  the hot path does not copy this table back to the host to validate it.
- Replica selection is `(global token row) % replica_count`. It preserves the
  selected logical experts, top-k ordering and weights. `mesh_ep_ranks` maps
  mesh order to EP-rank order when those differ; both slot IDs and returned
  load counts use EP-rank order.
- `expert_load` is replicated `int32[E_physical]`. Passing it returns
  `(routed, old_load + step_counts)`; it does not mutate the input. Retain the
  returned accumulator for the next call and reset it at the model's chosen
  collection boundary. Omitting it returns only `routed`.
- Mask padding with non-finite gate rows (normally all `-inf`); zero logits
  describe a live row and will count as routed traffic. Internal token-replica
  padding is already masked. Input rows must divide evenly over the EP mesh.
- Static placement works in both dispatch modes. `expert_load` requires
  `stage="fused"`. The package does not implement a layout optimizer, dynamic
  weight movement or SGLang's EPLB recorder/control plane.

### Static expert placement in DeepSeek-V4.1

A V4.1 server with fused EP turns static placement on with
`--init-expert-location <file>` (the file holds `physical_to_logical_map`, one
row of physical-slot -> logical-expert ids per layer) and, for replica slots,
`--ep-num-redundant-experts N`. SGLang's stock loader stores each target layer's
experts in slot order, and the V4.1 provider cuts the op's `expert_slot` table
from the same expert location metadata, so weights and table cannot disagree.
Runtime EPLB and `--ep-dispatch-algorithm fake` are refused, as is a file without
a row for every fused layer. The DSpark draft layers are not placed.

### Building a layout from recorded load in DeepSeek-V4.1

SGLang's recorder flow works with fused EP, and the counts are the kernel's.
With `--expert-distribution-recorder-mode stat` every placed layer's op also
returns `expert_load` (the rows routed to each physical slot), and a
direct-compile callback adds this rank's slots to the recorder while it is
recording. Without the flag the op has no such output.

1. Start with the default layout and the recorder:
   `--expert-distribution-recorder-mode stat
   --expert-distribution-recorder-buffer-size 4096 --admin-api-key <key>`.
   The buffer keeps the last N forward passes (40 layers x 384 slots of int32:
   61 KB a pass on every rank). The unbounded buffer (`-1`) is refused: it
   compiles one program a pass on TPU.
2. Record a window of the phase you will serve: prefill-only or decode-only
   traffic. One window mixes whatever ran while it was recording.

   ```bash
   H="Authorization: Bearer <key>"
   curl -X POST -H "$H" localhost:30000/start_expert_distribution_record
   # ... traffic ...
   curl -X POST -H "$H" localhost:30000/stop_expert_distribution_record
   curl -X POST -H "$H" localhost:30000/dump_expert_distribution_record
   ```

   Rank 0 writes `expert_distribution_recorder_<time>.pt` under
   `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` (default `/tmp`).
3. Restart without the recorder and with `--init-expert-location <that file>`.
   SGLang's `--eplb-algorithm` computes the layout from the counts at start-up:
   it reorders the experts over the ranks and, with the optional
   `--ep-num-redundant-experts N`, gives N replica slots to the most loaded
   experts. The default algorithm balances the window's totals and may put a
   replica on a rank that already holds that expert; that slot then adds no
   balance.
4. Compare the two servers on traffic the counts did not come from: the tokens
   of fixed prompts sent to the same DP ranks (a placement moves an expert, it
   does not change what the expert computes), `max_total_num_tokens` in the
   server log (replica slots take HBM from the KV cache), and throughput and
   latency under the same load. Bracket the layout server with default-layout
   servers: two servers with the same settings differ by a few percent, more
   while the compile cache is still filling.

The counts are the rows the kernel routed, real rows only: the layer masks
padding rows before the kernel. Prefill and plain decode use
`num_token_non_padded`; a DSpark target-verify batch, which is built at its
batch bucket, uses its live requests (pool row not 0) times the rows each
verifies.

## Dispatch and optional fusion

`all_gather` remains the default. `push` sends routed activations directly to
their destination slots and accepts only the fused stage. The names in
`push_fused_moe.PUSH_OPTIONS` are passed through `push_options`; defaults are the kernel
function's defaults, not vLLM's environment defaults. In particular, enabling
`exchange_row_gather` requires `tc_exchange`. Model configuration should choose
the options explicitly after measuring its shapes. No environment variables
are read by this package.

**Push requires two XLA flags.** Its SparseCore pre-push and in-kernel remote
DMAs need both of these in `LIBTPU_INIT_ARGS` when libtpu starts, before the
JAX client is created (`test_fused_ep_moe_push.py` sets the same):

```
--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0
--xla_mosaic_unsafe_allow_multicore_remote_dma=true
```

`shared_expert=(w13, s13, w2, s2)` with `shared_limit` is push-only and requires
replicated per-channel FP8 weights. It returns the shared result separately:
`(routed, shared)` or `(routed, next_load, shared)`. The model combines the
shared and routed outputs; the kernel does not add them together.

The normalized Top6 router and fused shared expert use measured shape tables.
Push's fused routing metadata additionally requires
`(topk, E_physical, EP, tile_m) == (6, 384, 16, 128)` and a measured token
bucket. Adding replica slots changes `E_physical`, so that metadata fusion
falls back while static placement and push dispatch remain available.
Set `push_options={"fuse_metadata": False}` to use native routing tables even
inside the measured envelope. The default is `True`.
`preprocess_topology` is opt-in, applies only to all-gather, and describes the
validated single-host eight-rank topology.

Hardware gates read the **Pallas lowering target**, including
`tpu_info_for_cpu_export()`, rather than the JAX tracing host. Untargeted CPU
runs and unmeasured targets/shapes retain the general implementations.

## Module boundaries

`push_fused_moe/host.py` builds dispatch segments and sorted rows; `plan_kernel.py`
optionally fuses table construction; `sc_dispatch.py` performs SparseCore
pre-push; `tc_exchange.py` performs the optional TensorCore routing exchange.
These implement different communication steps and are not copies of v2's
activation all-gather. `push_fused_moe/kernel.py` and `push_fused_moe/layer.py` retain push's
distinct buffer lifetime and scheduling logic, while reusing v2's FFN math,
wire epilogue, payload format, slot mapping and combine builder.

`push_fused_moe/routing.py` and its small `fusion.py` helpers isolate the measured
metadata fusion without importing a V4.1 model module. The upstream unused
`presort.py` is intentionally not ported. The dense shared-expert kernel lives
in `sglang_tpu/fp8_swiglu_mlp.py` so it can also be used outside MoE.

## Four-chip kernel validation

The registered `test_fused_ep_moe_push.py` includes full expert sets on one
v7x 2x2x1 host (four physical chips, eight EP ranks):

| Bucket | Rows per rank | Logical / physical experts | Top-k |
|---|---:|---:|---:|
| Verify | 288 | 384 / 392 | 6 |
| Draft | 240 | 128 / 136 | 3 |
| Prefill | 2048 | 384 / 392 | 6 |

These cases use hidden size 5120, logical intermediate size 2304 padded to
2560, and FP4 block-512 weights. They cover static replica placement and flat
scale layout, exact load accumulation, uneven padding including an idle rank,
all-gather, topology preprocessing, push scheduling options and an optional
FP8 shared expert. An independent FP32 reference checks sampled output rows.
Cross-dispatch accuracy is numerical because the measured all-gather router
and generic push router use different lowerings; scheduling-only push options
retain bitwise checks.

Run the nightly kernel suite in the checkout's declared dependency environment:

```bash
python test/registered/tpu/kernels/moe/test_fused_ep_moe_push.py
```

Verify the actual Python executable, imported JAX/JAXLIB versions and loaded
libtpu before testing. The script supplies the upstream DP8 remote-DMA startup
flags before creating a JAX client; a launcher that initializes JAX earlier
must supply those flags itself. This coverage uses synthetic weights and does
not establish checkpoint loading, model E2E accuracy or multi-host support.

## Test cadence

Kernel checks live under `test/registered/tpu/kernels/moe/`; the standalone
shared-expert check lives under `test/registered/tpu/kernels/gemm/`. Router,
routing-table, TP-token and weight-slot checks run in `stage-a-test-tpu-unit`.
Full MoE and shared-expert numerical checks run in `nightly-tpu-4-v7`.
Registrations carry explicit chip requirements and `infra` labels.
The checks use synthetic weights and do not claim model accuracy coverage.
The push suite keeps one FP8 parity case, the public dispatch entry point,
and the full-expert V4.1 verify/draft/prefill cases; broader tuning sweeps are
outside this basic-function suite.
