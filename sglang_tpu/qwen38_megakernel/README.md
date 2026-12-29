# Qwen3.8 megakernels

JAX/Pallas programs for Qwen3.8-Flash-Next (qwen4_exp) on one tpu7x 2x2x1 host (4 chips, 8
TensorCores). They take every setting as an argument and import no torch; [ops.py](ops.py) is the
kernel-level entry point. Nothing here is wired into the sglang model runner yet.

## Prefill (prefill/spep)

One chunk of one request (8k tokens served), all 48 layers, one shard_map.

```
embed + PLE -> 48 layers (rolled loop, period = 3 GDN + 1 QSA) -> final mixer
  residual (HC 4 streams x 2560)  SP: tokens/8 per device, all HC math local
        |
  HC input mix -> RMSNorm -> x (T/8, 2560)
        |
  mixer:
    GDN : context-parallel; the state of each head group passes device to device
          in a wavefront (gdn_cp_wave)
    QSA : sequence-parallel, all 24 q heads on each device's tokens, replicated KV /
          indexer caches; SC top-512 over two group halves -> keep-list merge -> SC
          selection bitset -> gated attention: the block-sparse tile kernel, or the
          gathered-KV compact kernel when selections scatter over most tiles
        |
  HC inject
        |
  MoE, EP8: 64 experts per device; tokens SP -> route -> dispatch -> fp8 expert
  kernel -> combine; shared expert SP-local, overlapped with dispatch
```

## Files

| module | what it does | started from |
|---|---|---|
| prefill/spep/program.py | the sharded chunk forward (prefill, dcp_mesh) | new |
| common/config.py, layout.py | geometry; weight / state shapes and shardings on the 1-D mesh | new |
| common/numerics.py | rounding-exact jnp primitives shared with the validation reference | new |
| common/hc.py | fused hyper-connection combine + mix | new |
| common/ple.py | fused PLE layer | new |
| common/qsa_proj.py | QSA projections with the Gemma RMSNorm + RoPE epilogue | new |
| common/stacked_mm.py | x @ w[li] on layer-stacked weights with a traced layer | new |
| common/moe/ | fused EP MoE: fp8 row all-gather, grouped expert FFN, results pushed to token owners; route / dispatch / combine kernels | experimental/adaptive_fused_moe (vLLM TPU) |
| common/qsa_select/ | StreamIndex indexer scoring, SparseCore top-k, DCP keep-list merge, SC selection bitsets | deepseek_v4 streamindex_topk / sparsecore_topk (vLLM TPU) |
| common/qsa_attention/ | gated block-sparse GQA prefill over paired fp8 KV pages; compact gathered-KV attention | qwen4_exp development kernels |
| common/tpu_info.py | TPU device record that also works on CPU compile hosts | new |

Ported from vllm-torchtpu's kernels/qwen38 as a pure move (only imports changed). Numerics against a
plain-JAX reference are checked by the anvil recipes, kept out of tree.

## Serving wiring (not done)

- A model runner hook that owns the weights in weight_specs' layout (experts placed by
  layout.place_moe) and the QSA / GDN / PLE state in state_specs' layout.
- A torch op around the jitted prefill (state donated), like muse_megakernel/ops.py, and the PLE
  table lookup on the host.
- Chunk scheduling at token_align() granularity, with the request's context as c0.
