# Fused EP MoE v3: Muse SP prefill

The MoE of Muse Spark's sequence-parallel prefill program on its fp4 layers
(`SGLANG_TPU_MUSE_MK_SP_FUSED_MOE=1`, which needs
`SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT=1`). It runs inside the program's own
`shard_map` over the expert axis:

```python
from sglang_tpu.moe.pallas import fused_moe_v3

fn = fused_moe_v3.shard_moe_fn(
    tokens_per_shard=ts, num_shards=tp, hidden=h, inter=i,
    experts_per_shard=e_local, top_k=k, tile_rows=256, axis=axis,
    ep_chunk=i // tp, weight_block=256,
    config=fused_moe_v3.Config(activation_block=2048),
    expert_offset=layer_in_group * e_local,
)
words = fn(x_e4m3, ids, w13, w2, s13, s2, shard_index, row_scales=row_scales)
```

The result holds every (token, slot) pair's unweighted expert row, slot-major,
as int32 words of bf16 pairs. The caller applies the routing weights and sums
the slots, because Muse puts a norm after the experts.

## Data flow

1. Each shard all-gathers its e4m3 token rows, their row scales and a routing
   message with XLA collectives. The message carries the pair lists sorted by
   sender (`srclist_kernel`).
2. The receiver builds its routing tables (`routing_tables_kernel`) and fills
   its row tables from the pair lists.
3. The FFN kernel streams each local expert's weights once and runs w13, the
   activation and w2 on the expert's rows. The intermediate is rounded to fp8
   per activation block, and the partial sums accumulate in bf16.
4. Result tiles go to the shard that owns the token. The own shard writes
   straight into its arrival buffer. A sparse-core gather then returns the pair
   rows.

The experts are read in place in decode EP's layout (`muse_megakernel.common.
ep_layout`): u32 words of e2m1 codes along the contraction, w13's columns per
chunk [gate | up], bf16 block scales. Prefill therefore holds no second copy
of the expert weights.

## Provenance

The kernels derive from vllm-project/vllm-torchtpu
`src/vllm_torchtpu/kernels/fused_moe/v3` (Apache-2.0), first written in
commit `53d27c28f0`. This package started from snapshot `6055553101`. Files
adapted from it keep an "Adapted from" header with their source path.

Added here:

- the XLA all-gather transport, which needs no semaphores;
- the sender-sorted pair lists (`srclist_kernel.py`);
- reading decode EP's weight layout in place, with stacked expert groups
  (`expert_offset`);
- bf16 word-row results and the own-shard direct write;
- a unified streamed expert group, and half-tile tail sizes;
- bf16 accumulation of the w2 partial sums.

Removed from the upstream snapshot: the Pallas ring and all-to-all transports,
whole-expert and sorted-row kernels, the combine kernel, the generic layer
entry point and its debug switches.
