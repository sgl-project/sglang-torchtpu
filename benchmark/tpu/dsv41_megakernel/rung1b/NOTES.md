# Rung 1b: MoE span + next layer's K-9 seam in one pallas_call (DeepSeek-V4.1-Flash Layout 2, tpu7x)

Code option for the Perf Lab pack `sglang-dsv41-l2-layer-unfused` (K-25, draft I-29), CAM-2 megakernel ladder
(planner report A-333 §3, rung 1b). Base B4 `c0573d5a94`. Files here:

| file | what |
|---|---|
| `kernel.py` | the option: `build(case, cfg, mesh)` = `spec.build` with the span swapped for `moe_seam_fused`; the kernel itself (`build_call`) is free of Perf Lab imports |
| `check_cpu.py` | CPU checks: the lab's own export stage (TPU lowering) and 8-device Pallas-interpret numerics vs the unfused span |
| `results.md` / `results.json` | output of `check_cpu.py` (jax 0.11.2) |
| `pack/` | unmodified copy of `~/.perf-lab/imports/I-29/{pack.toml,spec.py}` (the checks import it; the lab's ~/.perf-lab is never written) |

Committed on branch `mk/dsv41-l2-rung1b` of `~/work/sglang-torchtpu-mk-rung1b` under `benchmark/tpu/dsv41_megakernel/rung1b/` (not pushed).

## 1. What it replaces

Per plain layer the unfused chain (spec.build) runs, after K-10:

| step | unfused (B-22 / T-122, 24 rows, rank-0 mean) | rung 1b |
|---|---|---|
| router logits (XLA dot, gate_w prefetched by XLA) | 1.0 µs | in the kernel |
| sqrtsoftplus + choice top-6 + renorm + local-id mask | `router_topk_6_of_384_choice` 1.35 µs | in the kernel (production `_topk_kernel` body) |
| shared expert w13 + SwiGLU, quantization | 0.8 + 0.7 µs | in the kernel (`mk_shared=1`) |
| expert loop `dsv41_local_expert_loop_t*_g96_i1152_d3` | 39.9 µs (21.7-58.0) | the production loop body, same slab stream |
| shared w2 + add | 0.3 µs | in the kernel |
| MoE two-shot all-reduce (barrier at entry) | 18.9 µs (≈ 11.4 base + 7.5 waiting for the slowest chip, F-0188) | owner-block sends during the loop + pair-route all-gather |
| next layer's K-9 `_boundary_qa_rope` + `_pre_gates` | 8.2 + 0.52 µs | in the kernel, weights prefetched into freed ring slots |
| **span** | **≈ 71.7 µs** | **one call** |

Same inputs (K-10's x, residual, post/comb/pre; this layer's router and shared weights; the expert tables; the next
layer's mix/norm/wqkv_a weights; positions + RoPE table) and the same outputs (residual, post, comb, pre, q_lora, kv for
the next layer; y for the last layer). The first layer's K-9 stays unfused (its y is the case input) and the last
layer's MoE runs the same kernel without the seam (`with_seam=False`, outputs y), so the variant returns exactly the
pack's five outputs and the per-layer slope over L = 1/2/4/8 measures the fused span.

## 2. Design (per device; rank r, chip c = r // 2 = EP rank, chip-mate r ^ 1 = the moe-TP2 partner)

1. **Entry.** Start DMAs: router weight in 4 K-row chunks into the last expert ring slot (u32 view, the slot's first
   expert is only issued after the router), shared w13 in 4 chunks + w2, residual. Signal the barrier to the 7 peers
   (wait only before the first remote write: one barrier per call, F-0188).
2. **Router.** Split-K bf16 dot as the chunks land, `sqrt(softplus)`, + bias + per-row choice bias, the production
   `router_topk._topk_kernel` body (choice mode), renorm × 1.5, local ids of EP rank c, rows ≥ T invalid; ids/weights
   VMEM → SMEM (one DMA each).
3. **Dedup in owner-block order.** Rows are split into 8 owner blocks of Rc = Tp/8 rows (Tp = T rounded up to 8: Rc =
   1/2/3 at T = 6/12/24). Rank r scans blocks in the close order below; a distinct expert gets the index of its first
   use, `blk_end[j]` = distinct experts after block j; the first `depth` slabs start on pick (production).
4. **Shared expert + seam prep under the first slab DMAs.** FP8 per-row activations (amax/448, floor 1e-12) as
   `fp8_linear`, bf16(fp8) × fp8 dots (exact, F-0135), clamped SwiGLU, bf16-rounded like the unfused partial.
   `rmix_j = Σ_i comb[i,j] · residual_i` (f32) for the seam, so only `post_j · y + rmix_j` is left once y lands.
5. **Expert loop** = the production body (`expert_ffn_blockscale`, MXFP4 block-512, ring of `depth` ≥ 3 slots).
   After each expert, every block whose last expert just finished is closed (F-0014). Close order of rank r:

   | position | owner | action when closed |
   |---|---|---|
   | 0-2 | mate-core rank on chips c+1, c+2, c+3 | pack P = bf16(bf16(routed) + shared) rows → mate (die-to-die) |
   | 3 | the chip-mate | same |
   | 4-6 | own-core rank on chips c+1, c+2, c+3 | wait the mate's P of that block, chip sum C = P + P_mate (f32) → owner (cross-chip) |
   | 7 | r itself | after the loop |

   The mate's positions 0-2 are exactly my positions 4-6 (same chip rotation), so a partner's partial is sent early in
   its loop and is waiting when I need it. Cross-chip bytes are half a flat reduce-scatter's (F-0025, F-0026).
   **Tail flush** (F-0236): after the loop, every block not yet closed is closed (n_u = 0, NaN routes, blocks with
   no expert of this rank); blocks whose blk_end is 0 are closed before the loop.
6. **Own block.** C_own = P + P_mate; final = C_0 + C_1 + C_2 + C_3 in f32, fixed chip order (each block has one owner,
   so every rank ends with identical y; checked: cross-rank spread 0) → bf16 → all-gather on the pair route: to the
   mate and the 3 same-core ranks of other chips; each rank forwards the 3 cross-chip blocks it receives to its mate.
   Blocks are row-packed ([Rc·40, 128] per owner: DMA-able for any Rc) and unpacked with 40 strided loads.
7. **Seam weights into freed ring slots.** When no later expert lands in a slot (or the slot was never used), the next
   layer's wqkv_a K-halves go to slots 0/1 and the mHC mix weight to slot 2 (u32 views of fp8/bf16 HBM refs, 14 / 16
   chunk DMAs). They stream under the last experts' compute and the all-gather instead of after it (K-9 streams them
   cold today).
8. **Seam** (production math): `bf16(post_j·y + rmix_j)`, collapse with the incoming pre, square sums, RMSNorm,
   wqkv_a W8A8 (split K over the two halves) + q/kv RMSNorm + kv RoPE (`qa_chain._finish`), 3-part mix projection
   (16 split-K dots), the `_pre_gates` gate-kernel body (sigmoid, softmax, 20 Sinkhorn rounds). Residual out by DMA.

Rows: 1..32 (base-program regime); the c4 buckets 6/12/24 (and 18) are checked. Ts (seam rows) = T rounded to 16, as the
production seam's single tile.

Considered and not taken:
- Column owner blocks (the two-shot's split): every expert touches every column, so no block is final before the
  last expert and nothing overlaps the loop.
- Row blocks padded to 8 sublanes (DMA-aligned without packing): 8/Rc times the ICI bytes (Rc = 1-3).
- Dedicated VMEM for the router, wqkv_a and mix weights: +18 MB, 56-61 MiB declared; the ring-slot overlay costs none.
- Splitting the seam by owner rows and all-gathering its outputs: the residual is 4x y's bytes and the seam's cost is
  its replicated weight stream, which a row split does not shrink.
- A flat 7-peer all-gather: twice the cross-chip bytes of the pair route on the critical tail.

## 3. Collective protocol

- **collective_id 20** (rung 1a took 19; ≥ 19 per the megakernel-build skill and F-0119; unused at c0573d5a94; the
  layer's attention all-reduce keeps 7). Rank is a scalar input (never `axis_index`).
- One entry barrier. Every receive buffer slot is written by exactly one remote DMA per call and has its own DMA
  semaphore: rxA[4 chips] (rA), rxB[4 chips] (rB), agb[8 owners] (rC). Sends: sA[4], sB[3], sC[4], sF[3].
  Receivers wait with a same-shape descriptor (`wait_recv`); every started send is `wait_send`-ed before exit.
- Sends depend on routing only through *when* they happen; *whether* they happen depends only on `live(o) = o·Rc < T`
  (static T), the same predicate on every rank (F-0139, F-0322). With the flush, every rank always sends its 7 blocks.
- No operand is aliased (F-0134): the residual leaves as a fresh HBM output.
- Rounds after the slowest chip's last expert: its own-block sum (the 3 other chips' sums arrived during their loops),
  one cross-chip send + one die-to-die forward; the 2-round two-shot with its barrier is gone.

## 4. VMEM / SMEM budget (declared, tile-padded; `kernel.vmem_budget`)

| rows | seam, shared in kernel | seam, `mk_shared=0` | last layer (no seam) | limit asked (default) | SMEM |
|---|---|---|---|---|---|
| 6 | 37.7 MiB | 33.1 | 34.6 | 53.7 MiB | 12 KiB |
| 12 | 38.6 | 34.0 | 35.5 | 54.6 | 23 KiB |
| 24 | 43.1 | 38.7 | 37.2 | 59.1 | 34 KiB |

24 rows: expert ring 3 × 9.4 MiB = 28.1 MiB (also holds the router weight before the loop and wqkv_a + mix weight
after it, so those 18.3 MB cost no VMEM), shared weights 4.5 MiB, rmix 2.5, residual in/out 2.5, y / partial / exchange
buffers ~3.5, the rest < 1 MiB. Under the ≤ 48-52 MiB declared rule; the limit is declared + 16 MiB (cap 62) for
Mosaic temporaries (production's expert loop alone asks declared + 24 MiB = 53.5 MiB; K-9 asks 50 MiB), knob
`mk_vmem_mib`. SMEM is far below the ~600 KiB cliff (F-0007).

## 5. Expected saving and its basis

Per plain layer, rank-0 view, 24 rows (anatomy table of `reports/dsv41-layout2-step-anatomy.md` §2, B-22; F-0187,
F-0188, F-0189, F-0013, F-0026):

| part | unfused | rung 1b (estimate) | Δ |
|---|---|---|---|
| router + shared expert + glue before the loop | 3.85 µs of XLA ops + the loop call's own dedup | ~3.5 µs before the first expert DMA (router weight 3.93 MB in 4 DMAs ~1.2-1.5 µs, router + top-k ~1, SMEM copy ~0.7, dedup); shared expert and rmix under the first slab DMA | −0.5 to −1.5 |
| expert loop | 39.9 | same slab bytes; loop call launch/prologue gone | −1 |
| MoE AR | 18.9 = ~11.4 base + ~7.5 skew | skew stays (slowest chip's extra experts) + own-block sum + 1 cross-chip hop + 1 D2D forward ≈ 2.2 + 0.84 + 0.4 µs bytes ≈ 3-3.5 | −8 |
| K-9 + gates | 8.7 | weights already in VMEM; compute ~1.5-2.5 (residual update 1 FMA/element thanks to rmix, norms, 7+16 small dots, 20 Sinkhorn rounds) | −6 to −7 |
| **span** | **≈ 71.7** | **≈ 55-58** | **≈ −14 to −17 µs/layer** |

At 12 and 6 rows (no Layout-2 profile exists, F-0187): AR base modelled 7.0 / 5.7 µs (F-0189 model × 1.19, the
24-row o-proj measured/model ratio → ~8.3 / ~6.8 µs), K-9 is fixed-cost (~8.7 µs, F-0187), so the estimate is
≈ −14 µs at 12 rows and ≈ −12 µs at 6 rows. **The ≥ 10 µs/layer gate looks reachable at all three rows, with the
least margin at 6 rows (~2 µs, inside the estimate's error).**

Not addressed by this rung: the chip skew (~7.5 µs at 24 rows; needs EP balance), the expert bytes themselves.
Main risks to the estimate: (a) on the slowest chip the seam weights (14.4 MB = 4.3 µs at 3.34 TB/s) only partly hide
under its last experts and the all-gather (worst case +2-4 µs); (b) in-kernel scalar work (dedup, block packing,
1 µs-scale) shows if the loop is not fully DMA-bound; (c) F-0184 if the 54-59 MiB scope evicts more XLA neighbours
than the unfused loop's 53.5 MiB did.

## 6. Risks (what only a TPU compile / run can show) and fallbacks

Mosaic backend (the Mac lowers Pallas → Mosaic MLIR only; Mosaic's layout passes and the VMEM allocator run at the
lab's compile stage):
1. HBM ref bitcasts fp8 [5120,1792] → u32 and bf16 [20480,128] / [5120,384] → u32 (production only does fp4 → u32;
   needs a tiling-compatible HBM layout). Fallback: give the seam its own fp8/bf16 VMEM buffers (+18 MiB; would need
   `mk_shared=0` and a smaller limit elsewhere) — code change.
2. Shared expert: unaligned lane slices `gu[:, :288]`, `gu[:, 288:576]` and a K = 288 dot. Fallback knob
   **`mk_shared=0`** (the baseline's XLA shared expert feeds the kernel; checked on CPU).
3. Strided loads `yst[pl.ds(c, T, stride=40)]` for the y unpack. Fallback knob **`mk_strided=0`** (single-row copies;
   checked on CPU).
4. Mosaic temporaries beyond the 16 MiB headroom (the expert FFN body's widened blocks): VMEM overflow at compile.
   Fallbacks: `mk_vmem_mib=62`, `mk_shared=0` (−4.5 MiB).
5. `log1p` in the router's softplus; masked lane sums for the gate columns; `[ts,128].T` and `reshape(4,4,128)` as in
   production's seam.

Runtime: deadlock-freedom rests on the acyclic wait graph (A-sends never wait; B-sends wait only on A; finals on B;
forwards on finals) and the unconditional flush; interpret mode ran 18 cases incl. a rank with no expert and a race
detector pass. Hardware timing (relaxed DMA ordering, D2D vs ICI rates) is not modelled by interpret mode.

Accuracy: not bit-exact (association changes listed in the kernel docstring; on CPU y and the residual differ from the
unfused reference by a bf16 ulp in a small fraction of elements, rel L2 ≤ ~2e-4). Before serving: paired GSM8K-1319 over ≥ 3 boots per arm (F-0115, F-0159) and the
real-acceptance AL run (planner report §5).

## 7. What the CPU checks verified (and did not)

Verified on this Mac (jax 0.11.2, `results.md`):
- **Lowering for tpu7x** through the lab's own `bench_runner.py --stage export` (variant and baseline) for rows
  6/12/24 × L 1/2, the variant also at L 4/5/8 with ratio 1 and 2, and `mk_shared=0`, `mk_strided=0`, depth 4 and 2 at
  24 rows; the in-process export confirms one rung-1b call per layer (`dsv41_l2_moe_seam_mk_t{6,12,24}_d3[_noseam]`),
  collective id 20 and the scoped VMEM asked (50.6-59.1 MiB). Variant programs hold 8 / 12 Mosaic calls at L 1 / 2
  vs the baseline's 10 / 18.
- **Numerics in Pallas TPU interpret mode, 8 CPU devices**, fused span vs the unfused production span (router_topk,
  local_expert_loop, two-shot all-reduce, `_boundary_qa_rope`, all in interpret mode): rows 6/12/24 × uniform /
  skewed / empty-rank routing (EP rank 3 gets no expert: n_u = 0 on ranks 6-7, only the flush sends), a "few experts"
  case (most blocks close before the loop), the last-layer form, the knob variants, 18 rows, depth 2 and 4. Every
  output within the pack's TOLERANCE (rtol = atol = 5e-2) with large margin (rel L2 ≤ ~3e-3 on q_lora/kv, ≤ ~2e-4
  elsewhere); all 8 ranks produce identical outputs.
- **Interpret mode models** remote DMAs, DMA/barrier semaphores and their byte counts, SMEM, uninitialized VMEM as NaN,
  out-of-bounds reads (raise), and races (`detect_races=True`, `dma_execution_mode="eager"`: no race in the kernel; a
  deliberately racy control kernel is flagged).
- **Not verified:** Mosaic compile (layouts, VMEM fit, IMEM), any timing, die-to-die vs ICI behaviour, relaxed DMA
  ordering on hardware, Pallas fp8 × fp8 MXU rounding (F-0135: exact on CPU only; the expert body's fp8 × fp8 dots are
  production's), the real 96-expert tables (12 experts per device here; the kernel indexes them the same way), the
  HBM ref bitcasts themselves (interpret mode can't take a bitcast inside a DMA, so the check hands both kernels u32
  tables made with `pltpu.bitcast`; the export does exercise the bitcast path).

## 8. How the planner should add it

After the user accepts K-25 (I-29), on K-25's optimization (create one if needed: `perflab opt new
sglang-dsv41-l2-layer-unfused "megakernel ladder"`):

```bash
perflab option add OPT-n "rung 1b: router + EP4 expert loop + TP8 shared + owner-block RS / pair AG + next K-9 seam in one call" \
  --kind code --code ~/work/perflab-data/mk-rungs/1b/kernel.py --cfg '{}' --effort L --by agent --expected 10 \
  --hypothesis "removes the MoE AR's ~8 us base (owner-block sends during the loop, F-0014; chip-pair sums, F-0025/F-0026), K-9's ~7 us (weights prefetched into freed expert-ring slots) and ~1-2 us of router/shared glue: >= 10 us/layer slope at rows 6/12/24"
# fallbacks if the compile stage rejects a construct (same code, knobs):
perflab option add OPT-n "rung 1b, XLA shared expert" --kind code --code .../kernel.py --cfg '{"mk_shared": 0}' --by agent
perflab option add OPT-n "rung 1b, row-copy y unpack" --kind code --code .../kernel.py --cfg '{"mk_strided": 0}' --by agent
```

- Measure the per-layer slope: cases rows 6/12/24 × layers 1/2/4/8 (the pack's sweep), ratio 2, routing random and
  uniform; gate = slope(baseline) − slope(rung 1b) ≥ 10 µs/layer at each row count, against the unfused pack's slope
  and the 24-row in-situ references (103/112 µs per layer, F-0187).
- Read the compile stage first: VMEM breakdown, and that the timed loop holds one `dsv41_l2_moe_seam_mk_*` call per
  layer. The lab checks outputs against the baseline at the pack TOLERANCE.
- The pack's `libtpu_init_args` already carry `--xla_mosaic_unsafe_allow_multicore_remote_dma=true`.
- Rung 1 (one plain layer) then combines this with rung 1a (collective id 19): both kernels already sit in the same
  layer program with distinct ids.
