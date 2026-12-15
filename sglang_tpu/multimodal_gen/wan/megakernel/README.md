# Wan2.2-A14B megakernel (tpu7x)

All 40 transformer blocks of a Wan2.2-T2V-A14B forward run as one Pallas call per
denoising step and CFG branch. The Ulysses exchange happens inside the kernel by
remote DMA, so a step has no XLA collectives between blocks.

## Layout options

`Tiling` carries six layout options. Each changes only the compiled code, never a value:
the kernel's output is the same bits with or without it.

| Option | What it changes |
| --- | --- |
| `pipelined_epilogues` | Each phase C projection tile's epilogue, and each MLP up tile's GELU, runs in the next tile's step, under its matmul. |
| `up_chunks` | With `pipelined_epilogues`, each MLP up-projection step runs its matmul as this many row chunks, the previous tile's GELU in chunks between them. |
| `mask_scores` | On the fixed path, the key tile holding the last real row subtracts a per-key column (0 or +inf) instead of selecting its scores. |
| `zero_ahead` | Each attention item's sum and output are zeroed in the item before's epilogue. |
| `dma_bounds_checks=False` | Compiled without Mosaic's DMA bounds checks. |
| `semaphore_checks=False` | Compiled without Mosaic's semaphore checks. |

The measurements below set all six, with `up_chunks` 8 at 1,024-row tiles. Each has its
`SGLANG_TPU_OPT_WAN_MEGAKERNEL_*` switch (`sglang_tpu/envs.py`); the recipe
`benchmark/tpu/diffusion/wan22_a14b_megakernel.sh` sets them.

## Layout

| File | Contents |
| --- | --- |
| `reference.py` | The specification in plain JAX. It follows diffusers' bf16 rounding points (`mode="bf16"`), with an f32 (`"f32"`) variant. |
| `kernel.py` | The megakernel, with four phases per layer. |
| `tiling.py` | Tile sizes. `for_tokens` picks a request's rows per device (padding) and attention tiles. |
| `pack.py`, `op.py` | Packing from sglang's modules, and the torch op (`cpu_export_jax_op` over a `("cfg", "sp")` mesh). |
| `hook.py` | The sglang integration, on with `SGLANG_TPU_ENABLE_WAN_MEGAKERNEL=1`: the support check at load, packing, the forward around one op call a sample, and the refusals of weight updates, LoRA and step caching. A shape's op compiles at its first forward, with no torch fallback: `--warmup-resolutions` makes a compile failure stop startup. |

The four phases of a layer in `kernel.py`:

- **A** — LayerNorm and modulation, QKV, q/k RMSNorm and RoPE. The RMSNorm and RoPE of q's heads run under the k tiles' matmuls and those of k's heads under the v tiles'. Head rows go to their owners after each matmul.
- **B** — Self-attention with transposed scores. The softmax offset comes from |q|·max|k| bounds: a fixed offset when every score fits, a per-query offset otherwise, and online softmax when a row would underflow. The row-sum check sits at the end of the fixed branch, and the per-query-offset path and the online rerun sit in one branch the fixed path skips, so the fixed path (about 98% of items) runs one span of code. QK^T contracts head_dim 128 over the 256-deep MXU, so in bf16 it holds the MXU at half rate and attention is MXU-bound.
- **C** — The output projection, cross-attention over the prompt's distinct text keys, and its projection. Each projection's first weight tile loads during the work before it (a LayerNorm, the cross-attention or the previous row tile's end). A row tile's attention rows and x load during the previous row tile, and its write-backs finish during the next one.
- **C2** — The MLP in two passes: up-projection and GELU into a row tile, then the down-projection in output-column tiles. The next row tile's input loads during the down-projection.

The LayerNorms of A and C take each row's mean and mean square in one sweep (variance E[x²] − mean²); `reference` keeps the two-pass form.

## Cross-attention keys

sglang zero-pads the T5 prompt embedding to 512 rows, and Wan's cross-attention has no
mask, so every padding row has the same K/V. `pack.cross_keys` finds where that repeated
row starts (comparing K/V exactly, on the device), and the kernel attends to the first
64, 128 or 256 text rows (`Tiling.cross_keys`, the smallest count above the prompt's
distinct rows): the prompt's tokens and copies of the padding row, whose softmax weights
add up to the number of padding rows. When there are enough copies, they take that
number's binary digits; each weighted term then rounds to bf16 exactly as the unweighted
one, so the output differs from the all-rows softmax only by the f32 rounding of its
sums. Otherwise the copies share the weight equally. Prompts of 256 tokens or more
attend to all 512 rows.

Each count has its own cross-attention loop in the one compiled kernel. Each device picks
its loop at run time, so the two CFG branches attend to different counts in the same
call. The loops take a group's eight heads in steps of four (`Tiling.cross_step`), which
keeps phase C's row-tile loop, all four loops included, within one instruction overlay
(about 30K bundles). A prompt of 38-54 T5 tokens and an empty negative prompt attend to
64 keys; sglang's default Wan2.2 negative prompt (126 tokens) attends to 128.

## Measurements

Wan2.2-T2V-A14B on tpu7x 2x2x1 (8 cores), 81 frames, CFG 2 × Ulysses 4. Kernel time per
layer, with cross-attention over 64 text keys (a 38-54 token prompt and an empty negative
prompt), relative to 832x480:

| Request | Kernel time per layer | Rows a device |
| --- | --- | --- |
| 832x480 | 1.00x | 8192 (32760 tokens, 8 padding rows) |
| 1280x720 | 4.08x | 19456 (75600 tokens, 2.9% padding) |

Attention is about 58% of a 480p layer and 76% of a 720p layer, and it runs at its MXU
floor. On real activations, about 98% of attention tiles take the fixed-offset softmax.

On identical inputs, the step-0 output matches the torch blocks to the following rel. L2
errors:

| Request | rel. L2 |
| --- | --- |
| 832x480, 81 frames | 8.6e-3 |
| 832x480, 17 frames | 5e-3–7e-3 |
| 1280x720, 81 frames | 1.0e-2–1.1e-2 |

## Tests

`test/registered/tpu/unit/test_diffusion_tpu_wan_megakernel.py` runs the kernel in Pallas TPU
interpret mode on CPU (DMAs, semaphores and remote copies simulated, races detected, and a
semaphore left non-zero at kernel exit fails the test) against `reference` and against
itself:

- `reference`, `pack` and the kernel are checked against sglang's own `WanTransformerBlock`s
  (a tiny model on CPU) within 1.5x the bf16 rounding floor, both GELUs against torch's tanh
  GELU, and `pack.cross_kv`'s stacking and `pack.modulation` bit for bit against the blocks.
- One, two and four devices (bit for bit against one device), and a 2 x 2 `("cfg", "sp")`
  mesh through `op.sharded_stack` (each CFG group against its own two-device run); every
  softmax variant and the row-sum floor's reruns; each layout option against the default layout bit for bit, alone and together,
  on one and two devices; padding of 0, 6 and more than a key tile; real rows independent of
  the padding rows' contents under each softmax variant.
- Cross-attention over a padded prompt's distinct keys (64 to 256 keys of 512, a different
  count on each device), `pack.cross_keys`' counts and weights, `pack` against the reference
  layout, the tilings `for_tokens` picks, and the op's name and partition specs.
- The two check flags reach the lowered kernel's compiler parameters.
