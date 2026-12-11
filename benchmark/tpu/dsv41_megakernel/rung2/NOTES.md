# Megakernel rungs 1 and 2: DSv4.1-Flash Layout 2, tpu7x, Perf Lab options for K-25

Rungs 1 and 2 of the CAM-2 ladder (planner report `~/.perf-lab/agents/A-333/report.md` §3-5), built by composing the
drafted rungs 1a (`../1a`, collective id 19) and 1b (`../1b`, id 20) with the layer's K-9 seam, qb and attention.
Written 2026-12-11. CPU-only: nothing here ran on a TPU; `~/.perf-lab` was only read; no lab record changed; not pushed.

| File | What |
|---|---|
| `kernel_rung1.py` | Option, rung 1: every plain layer of the case is ONE `pallas_call` per device (`dsv41_l2_mk_segment_L1_t<rows>`, collective id 21). |
| `kernel_rung2.py` | Option, rung 2: the case's layers in ONE call (or `mk_segment` layers per call). Same kernel. |
| `make_options.py` | Writes both options from the tree file (the segment core between the markers is the tree copy byte for byte; `--check` verifies). |
| `check_cpu.py`, `results.md` (`summarize.py` of `results_lower.json` / `results_numerics.json`), `check_*.log` | CPU checks (§5). `smoke_lower.py`, `debug_taps.py`, `debug_rows.py`: lowering smoke test and the two debug aids used in §5. |
| `pack/` | Unmodified copy of `~/.perf-lab/imports/I-29/{pack.toml,spec.py}` (the checks import it). |
| worktree `~/work/sglang-torchtpu-mk-rung2`, branch `mk/dsv41-l2-rung2` (from `c0573d5a94` + merges of `mk/dsv41-l2-rung1a` / `-rung1b`; not pushed) | `sglang_tpu/models/deepseek_v41/kernels/l2_mk_segment.py` (the kernel and `segment_call`), collective id 21 added to the id list in `sglang_tpu/k3_megakernel/config.py`, the checks under `benchmark/tpu/dsv41_megakernel/rung2/`. Commits: `3189fc19d8` contract, `6ecc520071` body, `91649dad91` integration requests + VMEM, `9b1f09378b` SWA-overlay fix, `28d91d9d71` stacked-table stride (options generated from it). |

## 1. What one call does, and the contract

`segment_call(y, residual, post, comb, pre, positions, rope_table, inv_rope, starts, swa_meta, main_words, main_scales,
main_counts, layers, experts, rank, *, ...)` runs L plain layers. Per layer, per device (rank r; chip r // 2 = EP rank):

| phase | what | replaces (unfused, per layer) |
|---|---|---|
| K-9 | MoE->attention mHC seam: `R' = post*y + sum_i comb[i,j] R_i`, collapse with the incoming pre, norms, wqkv_a W8A8 + q/kv RMSNorm + kv RoPE, mix projection + Sinkhorn gates (rung 1b's `_seam`) | `_boundary_qa_rope` + `_pre_gates` |
| qb | wq_b with fp8_linear's per-row FP8 activations (bf16(fp8) x fp8 dots), V4 RoPE on each head's last 64 lanes | XLA FP8 linear + Pallas `rope` |
| attention | csa2's arithmetic on the high-level MXU API (§2.3) | Pallas `csa2` |
| 1a | wo_a -> wo_b by owner chunk -> column-streamed reduce-scatter -> all-gather folded into the K-10 seam + gates + norm (rung 1a) | XLA wo_a / wo_b + two-shot AR + `_shifted_jax` + `_pre_gates` |
| 1b | router + top-6 (production `_topk_kernel` body) + TP8 shared expert + the production expert loop body with owner-block sends + tail flush + pair-route all-gather (rung 1b, no seam) | XLA router + `router_topk` + XLA shared expert + `local_expert_loop` + two-shot AR |

State across a segment boundary is the pack's `(y, residual, post, comb, pre)`: the mHC seams are shifted (K-9 of layer
l folds layer l-1's MoE output in). Outputs: that state after the last layer, plus `kv [L, T, 512]` (each layer's new
SWA row) for a local pool writer after the call: the call reads the pools and aliases nothing (F-0134, F-0022).
`swa_overlay=True` (serving) overlays this step's kv rows on each layer's SWA window in VMEM, as if published first;
the Perf Lab options use False because the pack's unfused chain publishes nothing.

Integration requests (orchestrator, from `../integration/NOTES.md` §4), all three done, current positional signature
unchanged (keywords only):
1. **`enter="residual"`**: the first layer enters after its K-9 seam. Pass the residual after the seam, the triplet the
   seam produced (what `_boundary_qa_rope` returns as post / comb / pre) and its qa outputs `q_lora=[T,1280]`,
   `kv=[T,512]`; `y=None`. The kernel runs no K-9 for that layer (no wqkv_a / K-9 mix DMAs; wo_a / wo_b / K-10 mix
   start at entry) and returns `kv[0]` = the given kv. Removes the identity seam (~8.7 µs per segment, F-0187).
   `enter="pending_y"` (default) is the original contract.
2. **Serving's weight forms as they are**: `gate_w` [384, 5120] (nn.Linear) or [5120, 384] (one form per call; the
   [384, 5120] form is 3 DMAs and 3 lane-aligned x.W^T dots, cheaper than the other); per-channel scales [N] or
   [N, 1] (they go into the small slab either way). No transposes around the call.
3. **`n_live`**: rows >= n_live route no expert (LOCAL_EXPERT_LIVE_ROWS). Default `starts[-1]`, csa2's padding
   convention (attention already returns zero rows from there).
Also for serving, to keep per-call XLA glue out: `prepare_step(...)` once per forward (`step=`), `small_slab(layers)`
once at load (`slab=`, `slab_offset=`), gates passed raw between calls (`gl_in=`, `raw_out=`), per-segment stacked
expert tables (`experts_stacked=True`). The options use all of these except stacking (the pack shares one table).

Rows: whole 6-row requests (DSpark verify), T in {6, 12, 18, 24, 30}; padding requests only after the real ones.

## 2. Design (per device)

### 2.1 Layers and calls
- One entry barrier per call: signal the 7 peers at entry, wait just before layer 0's first remote write (the first
  wo_b partial, after K-9, qb, attention and wo_a): arrival skew hides under a layer's local work (F-0188). Later
  layers need no barrier: rank p can only reach layer l+1's first send after every rank finished layer l's last
  receive (each layer's all-gathers need every rank's partials), so no pad or receive semaphore is reused early.
- Layers run in a traced loop (`mk_layer_loop=1`): code size is one layer body whatever L is (F-0008 / F-0317: all
  state lives in VMEM refs, nothing is carried across the loop but the index). Per-layer weights stay separate HBM
  operands (never stacked or copied); each DMA picks its source with a `pl.when(l == li)` chain.
- Collective id 21. Semaphores: 1a's and 1b's per-kind send / receive semaphores, reused per layer; ~164 DMA
  semaphores (+ the barrier), far below the 4,013 sync flags.

### 2.2 VMEM by phase (u32 views of the expert ring, as 1b's seam weights)
| region | K-9 | qb / attention | 1a | shared / router | expert loop |
|---|---|---|---|---|---|
| ring slot 0 A [640, 2560] u32 | wqkv_a K-half 0 | wo_a (8 K tiles) lands | wo_a | | experts |
| ring slot 1 A | wqkv_a K-half 1 | wo_b (8 owner chunks) lands | wo_b | | experts |
| ring slot 2 A | | wq_b; then shared w13 lands | | shared w13 | experts |
| ring slots 0/1 B [144, 5120] u32 | router weight lands | | | router | experts |
| ring slot 2 B | shared w2 lands | | | shared w2 | experts |
| `mixb` 5 MiB | K-9 mix weight | K-10 mix weight lands | K-10 mix | | next layer's K-9 mix (prefetch) |

The shared expert runs before the router so slot 2 is free when the dedup starts the first slabs. The "first column"
(wqkv_a, K-9 mix, wq_b, shared w2, router) of layer l+1 is issued right after layer l's expert loop, in the order it is
consumed, under the y all-gather and the next K-9's VPU work (`mk_prefetch=2`, default; `1` issues each slot's share
inside the loop as it frees; `0` loads every layer cold at its start, = rung 1 inside a segment). The rest of a layer's
weights (wo_a, wo_b, K-10 mix, shared w13) are issued as soon as K-9 / qb consume their slots, so they land under qb /
attention. K-10's rmix runs under the wo_b reduce-scatter round, the next K-9's under the first expert slabs.

### 2.3 Attention (csa2's math on `jnp.dot`)
csa2 drives the MXU with low-level ops (`matmul_push_rhs` / `matmul_acc_lhs`, ACC accumulators); one Mosaic kernel
cannot mix them with the high-level dots the rest of the layer uses (F-0183), so the attention is a port of csa2's
arithmetic, not its code. One fori_loop step per request (6-row tile): the 4-page SWA window from the layer's pool
(masked to [left, right); this step's kv rows overlaid from VMEM by an exact one-hot matmul when `swa_overlay`), one
[48, 512] x [256, 512]^T QK; per row: the gathered records (3 rows in flight, 256 KiB each) unpacked exactly as csa2's
`main_unpack`, QK and PV against [512, 512] fp8 (q padded to 16 rows as csa2's mxu_heads), the sink softmax in exp2
units with csa2's rounding points (bf16(e * scale) main weights, bf16(e) SWA weights), SWA PV per request, inverse
RoPE on the last 128 lanes; rows past starts[-1] zero. The attention output overwrites q in place (tile k's q is read
before its outputs are written). Heads move between token-major ([8t + h, 512]) and head-major with strided
loads / stores (`mk_strided=0`: row copies).

## 3. Budgets per device

| rows | declared VMEM (MiB) | of which ring + mix buffer | other scratch | VMEM operands | scoped limit asked | SMEM |
|---|---|---|---|---|---|---|
| 6 | 40.5 | 33.1 | 6.3 | 1.1 | 52.5 MiB | 12 KiB |
| 12 | 41.4 | 33.1 | 7.2 | 1.1 | 53.4 MiB | 23 KiB |
| 18 / 24 | 46.3 (L1) / 46.5 (L5) | 33.1 | 12.0 | 1.2-1.4 | 58.3-58.5 MiB | 34 KiB |
| 30 | 47.2-47.4 | 33.1 | 12.9 | 1.3 | 59.2-59.4 MiB | 45 KiB |

Largest at 24 rows: ring w1r 18.75 + w2r 8.44 + scales 0.94, mix buffer 5.0, rmix (f32 [4, 32, 5120]) 2.5, residual
1.25, records 0.75, y 0.62, staging 0.62, q / attention output 0.5, SWA windows 0.5. Limit = declared + 12 MiB (cap
62) for Mosaic temporaries (Muse measured 10.5-11.5 MiB). Declared stays under the <=48-52 MiB rule (PB-megakernel)
at every bucket; `expert_loop_depth=4` adds a 4th slot (55.8 MiB at 24 rows, limit capped at 62: likely too big).
SMEM: the per-step scalars (~100 i32), 1b's routing tables; far below the ~600 KiB cliff (F-0007).

**IMEM (F-0008)**: not measurable without the Mosaic compile. Proxy, serialized Mosaic body bytes at 24 rows: traced
layer loop L1 599 KB, L3 707 KB, L5 777 KB, L8 885 KB (~36-55 KB per added layer: the per-layer DMA-source branches,
never executed for other layers); unrolled L5 (`mk_layer_loop=0`) 2,736 KB (4.6x L1). Executed code per layer is the
same at any L with the traced loop; the hot expert-loop body carries no DMA-selection code with the default
`mk_prefetch=2` (`1` puts slots x L DMA branches inside it: 813 vs 777 KB at L5, and F-0004 measured ~0.3 µs per
expert iteration for a never-taken branch's spills).

## 4. Expected saving (model, not measured) and basis

Per plain layer. In-situ unfused at 24 rows (T-122, F-0187; anatomy §2.1): 103 µs (ratio-2) / 112 µs (ratio-1); the
pack's chain has no SWA publish (2.8) nor the ring copy (1.0): ~99 µs. Round cost ~2.2 µs + bytes / 82 GB/s (F-0013);
HBM 3.34 TB/s (F-0003); B = 7 x T x 640 x 2 B / 82 GB/s = 2.6 / 1.3 / 0.66 µs at 24 / 12 / 6 rows.

**Rung 1 vs unfused** (one call per layer, every layer cold at its start):

| part | unfused @24 | rung 1 @24 (est.) | Δ @24 | Δ @6 (est.; no 6-row profile) |
|---|---|---|---|---|
| call boundary (launch, entry DMAs, barrier signal; the wait sits behind ~15 µs of local work) | — | ~2 | +2 | +2 |
| K-9 + gates | 8.7 | weights cold, issued first: 14.4 MB = 4.3 µs + ~1 µs tail | −3 .. −4 | −3 .. −4 |
| qb | ~1.0 | wq_b lands ~6 µs after entry, under K-9's tail | −0.5 | −0.5 |
| attention | 6.9 | same math, high-level dots, records re-streamed per layer (6.3 MB, 1.9 µs DMA) | 0 .. +3 (risk) | 0 .. +2 |
| wo_a / wo_b / AR / K-10 / gates + glue | ~20 | rung 1a's fused span minus its exposed barrier: ~11 | −9 | −7.5 |
| router / top-k / shared expert + glue | ~5.2 | ~2 (weights landed under attention) | −3 | −2.5 |
| expert loop | 39.9 | same slab bytes, no call prologue | −1 | −1 |
| MoE AR | 18.9 (11.4 + 7.5 skew) | owner-block sends + own sum + 1 cross-chip hop + D2D forward ~3-3.5, skew stays | −8 | −4 .. −5 |
| XLA ops between the 10 Pallas calls | ~3-5 | ~8 small XLA ops per layer outside the call (rung 1 option) | −3 .. −4 | −3 |
| **per layer** | **~99** | **~73-80** | **≈ −20 to −29** | **≈ −16 to −23** |

Gate (A-333 §3): >= 25 µs/layer at 24 rows, >= 20 at 6. **At risk at both**: midpoints ~−24.5 / ~−19.5. The biggest
unknowns: the high-level-dot attention vs production csa2 (6.9 µs, hand-scheduled on both MXUs), the 6/12-row unfused
slope (unprofiled), how much of the cold K-9 weight stream hides.

**Rung 2 vs rung 1** (one call for L layers):
- the first column (25 MB: wqkv_a 9.18, K-9 mix 5.24, wq_b 5.26, router 3.93, shared w2 1.47 = 7.5 µs of DMA) of layer
  l+1 streams under layer l's MoE tail and K-9's VPU work: K-9 becomes compute-bound (~2-3 µs instead of ~5-6), and the
  attention's records no longer queue behind it: −4 .. −5 µs;
- the call boundary (launch, entry / exit DMAs of y and the residual, barrier) paid once per L: −(1 − 1/L) x ~2-3 µs
  (F-0133: ~1.8 µs empty boundary on one device; its 19-30 µs in situ included a TP16 barrier + ring restart, which
  here is the first bullet): −1.6 .. −2.4 at L = 5, −1.3 .. −2 at L = 3;
- cost: the prefetch competes with the slowest chip's MoE tail and the last slabs: +0 .. +1.5.
- **Net ≈ −4 to −7.5 µs/layer at L = 5, −3.5 to −7 at L = 3. Gate >= 8 µs/layer: at risk**; the skew is paid in
  every layer's MoE all-gather in both rungs (not once per call), so the single barrier buys little here. What would
  move rung 2 past the gate is out of scope of the composition: the records kept resident across the segment's layers
  (one gather group: 6.3 MB re-streamed per layer at 24 rows, ~1.9 µs; VMEM-limited at 24 rows), a column-sharded
  residual (mix weight read 1/8, F-0192), chip-skew balance.

Percent of the pack's per-layer slope at 24 rows: rung 1 ~20-29%, rung 2 ~25-35% (both models).

## 5. Verification (CPU) and what is not verified

Run: `check_cpu.py` (header), jax 0.11.2 env `~/work/tmp/cpuenv-torchtpu`, 8 host devices,
`--xla_allow_excess_precision=false` (F-0137). Tables: `results.md` (from `results_lower.json` /
`results_numerics.json`, `summarize.py`).

**Lowering for tpu7x** (Pallas -> Mosaic MLIR on the Mac, the lab's own `bench_runner.py --stage export`): both
options at rows 6 / 12 / 24 x L = 1 / 2 / 3 / 5, rung 2 also at L = 8 (ratio 1), L = 4 (uniform), every knob
(`mk_prefetch` 0 / 1 / 2, `mk_layer_loop` 0, `mk_strided` 0, `expert_loop_depth` 2 / 4, `mk_segment` 5): all ok.
One Mosaic call per layer (rung 1) / per case (rung 2) vs the baseline's 10 / 26 at L = 1 / 3; collective id 21;
scoped VMEM 52.5 / 53.4 / 58.3-58.5 MiB at 6 / 12 / 24 rows. The rung-1 program has ~8 StableHLO ops per layer
outside the call (baseline: 162 and 8 Mosaic calls). The serving modes (`enter="residual"`, `gate_w` [384, 5120],
`n_live`, `swa_overlay`) lower too (`smoke_lower.py`).

**The csa2 model** used in the reference chain (production csa2 cannot run on the Mac: Pallas interpret mode has no
rule for its low-level MXU ops) against the repository's dense float64 reference (test_dsv41_csa2_ops.py's
semantics): rel L2 2.3e-3 / 2.4e-3 at 6 / 24 rows (bf16 rounding of weights and output); with the SWA window and sink
only (main counts 0) 1.8e-3, and the same model with a deliberate error is caught: sink dropped 1.0e-2, window shifted
one position 8.3e-2, minimum visible row moved 2.5e-1.

**Numerics in Pallas TPU interpret mode** (8 CPU devices, remote DMAs and semaphores simulated; 12 experts per device
instead of 96; routing pinned uniform / skewed / one EP rank empty):
Full table: `results.md`. Summary (rel L2 vs the reference / elements outside 5e-2):

| cases | q_lora, q | attention | K-10 residual, x | y | residual / gates / kv out | ranks | rung 2 == rung 1 |
|---|---|---|---|---|---|---|---|
| one layer, rows 6 / 12 / 24 x uniform / skewed / EP rank 3 empty (9) | bit-identical in 7 of 9; else <= 4e-4 / 2e-3 | 7e-6 .. 4e-5 (3e-3 where q differs) | 5e-4 .. 4e-3, 0-16 outside | 1.0e-2 .. 2.3e-2, 52-1,629 outside | <= 4e-3 / <= 1e-3 / <= 5e-4, residual 0-8 outside | identical | – |
| one layer, layer kind ratio 1 / ratio 2, counts derived from positions (context 700) | as above | 1.8e-3 | 3.4e-3 / 4.1e-3 | 1.7e-2 / 2.3e-2 | 0 outside | identical | – |
| one layer, SWA overlay vs a chain that publishes kv first (rows 12 / 24) | as above | 1.6e-3 / 1.5e-5 | 4.0e-3 / 4.2e-4 | 2.1e-2 / 9.6e-3 | 0 outside | identical | – |
| one layer, enter="residual" (production K-9 outside), gate_w [384, 5120], a padding request (n_live) | bit-identical | 5e-5 / 2e-5 / 3e-5 | <= 1.4e-3 | 1.4e-2 .. 1.6e-2 | 0 outside | identical | – |
| L = 3 / 5 at rows 6 / 12 / 24 (ratio 1 derived counts, ratio 2), EP rank empty, overlay, mixed-kind table, residual entry + serving router, stacked per-layer expert tables (11 cases) | – | – | – | 6.4e-2 .. 1.2e-1 | residual 2.5e-2 .. 7.0e-2, kv 1.6e-2 .. 5.0e-2, gates <= 2e-2 | identical | **bit-identical, all 11** |

How to read it. The chain is extremely sensitive to rounding: every activation is requantized to FP8 per row (wq_b's
input, wo_a, wo_b, the shared expert, the expert FFN), so one bf16 ulp anywhere flips FP8 codes downstream. Control:
the REFERENCE chain run again with one bf16 ulp added to ONE input element moves y by 3.4e-3 in one layer (r6) and, after
3 layers, y / residual / kv of that row by 1.1e-1 / 6.3e-2 / 3.9e-2 (2,514 / 7,097 / 102 elements outside 5e-2;
`debug_rows.py 6 3 uniform`). So:
- one layer, stage by stage: q_lora and q are bit-identical in most cases (where K-9 rounds one element differently,
  e.g. r12-skewed, they differ by ~1e-4 / ~1e-3 and everything downstream follows); attention agrees to 1e-5..3e-5 given
  the same q; the K-10 residual and x by ~5e-4..4e-3 (1-ulp misses: the residual update on the VPU vs the reference's
  3-part MXU dot, 1a's known effect; plus rows whose wo_a output moved one bf16 step and changed the row's FP8 scale for
  wo_b, 1a NOTES §6); y by 1-2e-2 from there. The MoE alone, fed the kernel's own x, matches the reference MoE to
  1.05e-5 (`debug_taps.py 6 skewed`).
- several layers: every output drifts to the control's level (y ~1e-1); the reference comparison then says only that
  nothing is grossly wrong. What checks the segment machinery (traced layer loop, prefetch across layers, pads and
  semaphores reused without a barrier, state kept in VMEM) is **rung 2 == rung 1 bit for bit**: the same per-layer
  arithmetic in one call vs L calls.
- all 8 ranks' replicated outputs are bit-identical in every case (fixed-order f32 sums).
- schedule independence (bit-identical to the default on segment r6-L3, ratio 1): `mk_prefetch` 0 and 1, `mk_layer_loop` 0, `mk_strided` 0,
  `expert_loop_depth` 2 and 4, and the options' hoisted form (prepare_step / small_slab / raw gates) at 3 layers per
  call and at 1: all bit-identical.
- race detector (`InterpretParams(detect_races=True, dma_execution_mode="eager")`) on a 2-layer (rows 12, skewed) and a 3-layer (rows 6, EP
  rank empty) segment: no race; its control kernel (a read
  before the DMA wait) is flagged, a clean one is not.
- the SWA overlay is checked against a chain that publishes this step's kv rows into the pool first (what serving's
  writer does before attention today). This check found a bug (window row vs absolute position in the one-hot), fixed
  in `9b1f09378b`; the overlay rows of the table are from the fixed kernel.

**Not verified on the Mac** (needs the lab's compile / run stages or a TPU):
- Mosaic compile: layouts, VMEM allocation and temporaries, the new dot forms, strided accesses, the traced layer loop,
  IMEM (F-0008), the HBM ref bitcasts (interpret mode cannot bitcast a ref inside a DMA: the checks hand the kernel
  pre-bitcast u32 tables, the export exercises the bitcast path).
- Any timing, overlap, DMA queueing / priority, die-to-die vs ICI rates, chip skew.
- TPU numerics: interpret mode multiplies fp8 exactly; on tpu7x the baseline's XLA fp8 x fp8 linears round (F-0135), so
  fused-vs-unfused differences there will exceed the CPU ones.
- Production csa2 itself (only its arithmetic, through the model above), the real 96-expert tables, real routing.
- Real ICI hazards: interpret mode keeps every device's memory alive, so it cannot show a remote write landing before
  a peer entered the kernel (the entry barrier rules this out by construction) nor relaxed DMA ordering.

## 6. Risks and fallbacks

**Correctness gate of the pack (decision needed before the lab runs these).** The pack compares every output
elementwise at rtol = atol = 5e-2 against the baseline's outputs. The fused rungs are not bit-exact (f32 association;
bf16(fp8) x fp8 dots where XLA's fp8 x fp8 linears round differently on TPU, F-0135), and FP8 activation
requantization (wq_b, wo_b, the shared expert, the expert FFN) turns a one-ulp difference into an FP8 code flip.
On CPU the one-layer cases put 0.2-5% of y's elements outside 5e-2 and, after 3-5 layers, a large share of y and the
residual; the reference chain itself does the same to a ONE-ulp change of one input element (§5 control). On TPU the
baseline's own fp8 x fp8 rounding adds to it. The lab will most likely mark both options incorrect. Options for the
user / planner: give K-25 `TOLERANCE = {"rel_l2": ...}` (the runner supports it, "fits fp8 math better"), or accept
the timing with the correctness flag down and gate accuracy end to end (GSM8K-1319 paired, >= 3 boots per arm, F-0115 /
F-0159, as A-333 §5 requires anyway). The options do not override TOLERANCE themselves.

**Mosaic compile (not run on the Mac).** Patterns that only lowering has seen, with the fallback each has:
- strided sublane loads / stores (stride 8, f32) moving heads between token-major and head-major: `mk_strided=0`
  (row copies; bit-identical on CPU). Also used for 1b's y unpack (1b's risk 3).
- traced layer loop around the tile / expert fori_loops and the close while_loops (F-0317: spill slots for values live
  across a loop body grow with rows; nothing but the index is carried here): `mk_layer_loop=0` (unrolled, 3.6x the
  code at L5, bit-identical on CPU).
- VMEM: 46.5 MiB declared at 24 rows, limit 58.5 (declared + 12): if Mosaic's temporaries need more,
  `mk_vmem_mib=62`. Code fallbacks, none a knob: rec buffers 3 -> 2 (-0.25 MiB), y kept bf16 (-0.31), the
  staging buffers single (-0.31).
- dot forms new to these kernels: transposed-RHS bf16 x fp8 [16, 512] x [512, 512]^T (attention QK), bf16 [48, 512] x
  [256, 512]^T (SWA QK), x . W^T for the [384, 5120] router; mixed bf16 x fp8 PV. No knob: if one fails, transpose the
  operand on the XLU first (code change).
- HBM ref bitcasts fp8 / bf16 -> u32 for every streamed weight (1b's risk 1, now also wq_b, wo_a, wo_b, shared w13 /
  w2, router): no fallback without dedicated VMEM (which does not fit).
- 1b's own: unaligned 288-lane slices / K = 288 in the shared expert (no `mk_shared=0` here: there is no XLA outside
  the call to take it), `log1p`, masked lane sums.

**Performance.**
- The attention on high-level dots vs production csa2 (6.9 µs at 24 rows, hand-scheduled on both MXUs with RHS
  staging): the largest unknown of rung 1 (+0..+3 µs/layer assumed). No in-kernel fallback (F-0183); the out-of-kernel
  one is a split layer (production csa2 between two calls), not built.
- The records are re-streamed every layer (6.3 MB at 24 rows) although all layers of a segment share them: keep them
  resident where VMEM allows (6 / 12 rows: 1.5 / 3 MiB).
- Up to ~60 weight DMAs queued at a cold layer start (no issue window): fine if the DMA engines keep FIFO-ish
  priority; F-0131 says depth / priority stop mattering at DMA rate.
- `mk_prefetch=1` (in-loop) puts slots x L DMA branches in the expert loop body (F-0004: ~0.3 µs per iteration for a
  never-taken branch's spills); the default 2 keeps the loop body as in rung 1b.
- F-0184: 58.5 MiB scoped VMEM vs the unfused chain's K-9 50 MiB / expert loop 53.5 MiB; the call replaces those
  neighbours, so fewer XLA buffers to evict.

**Protocol.** No barrier between layers (dependency argument, §2.1; the race detector ran 2- and 3-layer segments).
Interpret mode keeps every device's memory alive, so it cannot show a remote write arriving before a peer entered the
kernel (the entry barrier rules that out by construction) or relaxed DMA ordering on the ICI.

**Serving.** `swa_overlay` is checked against a chain that publishes kv first; the integration's writer (bit-exact vs
the unfused publish on CPU, `../integration/NOTES.md`) then writes the same rows. Requests must be whole 6-row requests
with padding requests last. Expert tables per layer must be stacked once per segment at load (`experts_stacked=True`).
Engram layers ([0-1]) and index layers stay outside.

## 7. How the planner should add them

After the user accepts K-25 (draft I-29), on K-25's optimization (create one if needed: `perflab opt new
sglang-dsv41-l2-layer-unfused "megakernel ladder"`). Base version: the pack's formal version without code layers
(`build` replaces `spec.build` whole). Settle the correctness gate first (§6).

```bash
perflab option add OPT-n "rung 1: one plain layer per pallas_call (K-9 + wq_b/RoPE + csa2 math on jnp.dot + rung 1a + rung 1b, collective id 21)" \
  --kind code --code ~/work/perflab-data/mk-rungs/2/kernel_rung1.py --cfg '{}' --effort L --by agent --expected 24 \
  --hypothesis "One call per layer instead of 10 Pallas calls + ~150 XLA ops: both all-reduces become in-kernel rounds behind one entry barrier (hidden under a layer of local work), the seams' and router's weight streams overlap compute, the MoE AR's base becomes owner-block sends during the loop. Expert bytes and chip skew stay. Model: -20..-29 us/layer at 24 rows, -16..-23 at 6 (gate 25 / 20: at risk); biggest unknown the high-level-dot attention vs csa2's 6.9 us"

perflab option add OPT-n "rung 2: the case's layers as ONE pallas_call, next layer's K-9/qb/router/shared-w2 weights streamed after each expert loop" \
  --kind code --code ~/work/perflab-data/mk-rungs/2/kernel_rung2.py --cfg '{}' --effort L --by agent --expected 28 \
  --hypothesis "Rung 1 plus: the next layer's first 25 MB of weights stream under the MoE tail, so K-9 is compute-bound; one call boundary per segment. Model: -4..-7.5 us/layer vs rung 1 at L=5, -3.5..-7 at L=3 (gate 8: at risk)"

# isolating / fallback variants of rung 2 (same code, knobs)
perflab option add OPT-n "rung 2 without cross-layer prefetch (call boundary only)" --kind code --code ~/work/perflab-data/mk-rungs/2/kernel_rung2.py --cfg '{"mk_prefetch": 0}' --effort S --by agent
perflab option add OPT-n "rung 2, prefetch per freed ring slot inside the expert loop" --kind code --code ~/work/perflab-data/mk-rungs/2/kernel_rung2.py --cfg '{"mk_prefetch": 1}' --effort S --by agent
perflab option add OPT-n "rung 2, unrolled layers (IMEM A/B vs the traced loop)" --kind code --code ~/work/perflab-data/mk-rungs/2/kernel_rung2.py --cfg '{"mk_layer_loop": 0}' --effort S --by agent
# compile fallbacks if the compile stage rejects a construct: {"mk_strided": 0}, {"mk_layer_loop": 0}, {"mk_vmem_mib": 62}
```

Measure: the pack sweep (rows 6 / 12 / 24 x L = 1 / 2 / 4 / 8, ratio 2 and 1, routing random and uniform) for rung 1,
per-layer least-squares slope vs the baseline's (P-16 method), gate >= 25 µs/layer at 24 rows and >= 20 at 6; rung 2
the same sweep (one call per case) plus the L = 3 / 5 edge cases (`mk_segment` splits L = 8 into 5 + 3 if wanted),
gate slope(rung 1) − slope(rung 2) >= 8 µs/layer. Read the compile stage first: declared VMEM (40.5 / 41.4 / 46.3-46.5
MiB at 6 / 12 / 24 rows), no operand-sized temp (nothing aliased), one `dsv41_l2_mk_segment_L*_t*` call per layer
(rung 1) / per case (rung 2). Then a per-op profile at L = 4 (`perflab_profile`): the call's attention phase vs csa2's
6.9 µs, and K-9's DMA wait in rung 1 vs rung 2.
