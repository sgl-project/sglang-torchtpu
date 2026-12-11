"""DeepSeek-V4.1-Flash Layout-2 decode / verify megakernel: one segment of plain layers in ONE pallas_call per device.

Rungs 1 and 2 of the CAM-2 ladder (planner report A-333 §3-5). A segment is the run of plain (non-index) layers between
two index layers: [3-7], [9-13], [15-19] (ratio-2 consumers) or [21-23], [25-27], [29-31], [33-35], [37-39] (ratio-1
consumers). Rung 1 is a segment of one layer, rung 2 a segment of 3 or 5. Every layer of the segment runs, per device
(rank r of the TP8 ("model",) mesh; chip = r // 2 = EP rank):

  K-9   MoE->attention mHC seam (shifted_post_pre_rms + _pre_gates) with the wqkv_a W8A8 + q/kv RMSNorm + kv RoPE epilogue
  qb    TP8 wq_b (FP8 per-row activations, the 8 local heads) + RoPE on each head's last 64 lanes
  csa2  attention over the layer's SWA window (pool pages, read only) and the main KV records the preceding index layer
        selected and gathered (query-local packed FP8 [T, 512, 128] + f32 scales + counts), sink, inverse RoPE
  1a    wo_a (TP8) -> wo_b (row-parallel) -> column-streamed reduce-scatter + all-gather folded into the K-10
        attention->MoE seam (+ gates, value RMSNorm)
  1b    router (sqrtsoftplus, choice top-6) -> TP8 shared expert + the local EP4 expert loop (MXFP4 slab ring)
        -> owner-block reduce-scatter during the loop + pair-route all-gather -> y

The mHC seams are shifted (K-9 of layer l folds layer l-1's MoE output y into the residual), so the state that crosses a
segment boundary is (y, residual, post, comb, pre): the preceding index layer's MoE output and the gates its K-10
produced. The segment returns the same state after its last layer, plus the new SWA KV row of every layer for a separate
local pool writer (the call reads the pools and aliases nothing: XLA copies any operand a remote-DMA kernel aliases,
F-0134). Collective id 21 (19 = rung 1a, 20 = rung 1b; none in use elsewhere at c0573d5a94 / main 18c0e66d2d).

Contract for the serving integration (A-333 §5; flag proposal SGLANG_TPU_DSV41_L2_VERIFY_MK = off | layer | segment):
see `segment_call`. Everything is per device inside one shard_map over the TP8 mesh; the call is traceable into the
serving graph (rank is an input, never lax.axis_index).
"""

from __future__ import annotations

from typing import Mapping, NamedTuple, Sequence

import jax

COLLECTIVE_ID = 21
WORLD = 8
HIDDEN = 5120
MULT = 4
WIDTH = MULT * HIDDEN
HEADS_LOCAL = 8
HEAD_DIM = 512
Q_RANK = 1280
KV_DIM = 512
MAX_SELECTED = 512
MAX_ROWS = 32  # base-program regime: residual, pads and expert outputs live in VMEM

# Per-layer weights `segment_call` reads from each entry of `layers` (the Perf Lab pack's names, local shards):
LAYER_WEIGHTS = (
    "attn_mix",  # [20480, 128] bf16  K-9 mix weight (shifted_post_pre_rms.pack_mix_weight of hc_attn_fn)
    "attn_scale",  # [3] f32
    "attn_base",  # [24] f32
    "attn_norm",  # [5120] bf16       attention input RMSNorm
    "qa_w",  # [5120, 1792] fp8     wqkv_a (replicated), [K, N]
    "qa_s",  # [1792] f32
    "q_norm",  # [1280] bf16
    "kv_norm",  # [512] bf16
    "wq_b",  # [1280, 4096] fp8     this rank's 8 heads (column-parallel)
    "wq_b_s",  # [4096] f32
    "sink",  # [1, 8] f32           attention sink row (SGLANG_TPU_DSV41_ATTN_SINK_ROW)
    "swa",  # [pages, 64, 512] bf16 this layer's SWA pool, READ ONLY (the writer publishes `kv` after the call)
    "wo_a",  # [4096, 1024] fp8     this rank's o-group
    "wo_a_s",  # [1024] f32
    "wo_b",  # [1024, 5120] fp8     row-parallel shard
    "wo_b_s",  # [5120] f32
    "ffn_mix",  # [20480, 128] bf16  K-10 mix weight
    "ffn_scale",  # [3] f32
    "ffn_base",  # [24] f32
    "ffn_norm",  # [5120] bf16
    "gate_w",  # [5120, 384] bf16    router
    "gate_bias",  # [384] f32
    "sh_w13",  # [5120, 576] fp8     TP8 shared expert, [gate_r | up_r]
    "sh_s13",  # [576] f32
    "sh_w2",  # [288, 5120] fp8
    "sh_s2",  # [5120] f32
)
# Routed-expert tables of one layer, this device's EP shard (local_expert_loop / fused_moe_v2 MXFP4 layout):
EXPERT_TABLES = ("w1", "w2", "s1", "s2")  # [96, 5120, 3072] fp4, [96, 1536, 5120] fp4, [96*16, 3072] f32, [96*8, 5120] f32


class SegmentOut(NamedTuple):
    y: jax.Array  # [T, 5120] bf16   the last layer's MoE output (after its all-reduce), pending for the next K-9
    residual: jax.Array  # [T, 20480] bf16
    post: jax.Array  # [T, 4] f32
    comb: jax.Array  # [T, 4, 4] f32
    pre: jax.Array  # [T, 4] f32
    kv: jax.Array  # [L, T, 512] bf16  each layer's new SWA row (kv_norm + RoPE), for the local pool writer


def segment_call(
    y: jax.Array,
    residual: jax.Array,
    post: jax.Array,
    comb: jax.Array,
    pre: jax.Array,
    positions: jax.Array,
    rope_table: jax.Array,
    inv_rope: jax.Array,
    starts: jax.Array,
    swa_meta: jax.Array,
    main_words: jax.Array,
    main_scales: jax.Array,
    main_counts: jax.Array | None,
    layers: Sequence[Mapping[str, jax.Array]],
    experts: Sequence[Sequence[jax.Array]],
    rank: jax.Array,
    *,
    layer_kinds: Sequence[int] | None = None,
    route_bias: jax.Array | None = None,
    swa_overlay: bool = True,
    sm_scale: float = 512**-0.5,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    sinkhorn: int = 20,
    norm_eps: float = 1e-6,
    qa_eps: float = 1e-6,
    cfg: Mapping | None = None,
    interpret=None,
) -> SegmentOut:
    """Run L = len(layers) consecutive plain DSv4.1 layers as ONE pallas_call on this device.

    Call it per device inside a shard_map over the TP8 ("model",) mesh (check_vma=False), as spec.build / the decoder
    hook do. T = verify rows of the step: 1..32 (the c4 buckets 6 / 12 / 18 / 24); B = requests.

    Inputs (local shards):
      y           [T, 5120] bf16    the preceding layer's MoE output after its all-reduce (not yet in the residual)
      residual    [T, 20480] bf16   the 4-stream mHC residual
      post        [T, 4] f32        \
      comb        [T, 4, 4] f32      > the gates the preceding layer's K-10 produced (HcState)
      pre         [T, 4] f32        /
      positions   [T] i32
      rope_table  [P, 128] f32      lane-packed [cos | sin] table (get_or_build_rope_lane_table) or plain [P, 64]
      inv_rope    [T, 2, 128] f32   CSA2's inverse-RoPE rows (ops/csa2._inverse_rope(cos_sin, positions))
      starts      [B + 1] i32       query_start_loc (CSA2 tiles; requests of up to 6 rows)
      swa_meta    [B, 2 + C] i32    SWA window metadata + page table (ops/csa2.swa_metadata, 64-token pages)
      main_words  [T, 512, 128] i32 \
      main_scales [T, 512] f32       > the top-512 main KV records the preceding index layer selected and gathered
      main_counts [T] i32 | None    /  (its csa2_ops.attention(keep_gathered=True) result); shared by every layer of
                                       the segment (one gather group). None: min((positions + 1) // ratio, 512) per
                                       layer kind, as csa2(main_lengths=None)
      layers      L mappings name -> array with the names in LAYER_WEIGHTS (each layer's own weights; nothing is
                  stacked or copied: every weight is a separate HBM operand the kernel streams). `swa` is read only.
      experts     L sequences (w1, w2, s1, s2) of the layer's local routed-expert tables, or ONE sequence shared by
                  every layer (the Perf Lab pack shares one set)
      rank        [1] i32           this device's position in the mesh (never lax.axis_index)

    Keyword arguments:
      layer_kinds  compress ratio (1 or 2) per layer, default 2; only read when main_counts is None. Segments are
                   homogeneous in serving; the kernel holds them in an SMEM layer table.
      route_bias   [T, 384] f32 added to the router's choice scores (the Perf Lab pack pins its routing with it);
                   None in serving.
      swa_overlay  True (serving): each layer's attention sees this step's kv rows from VMEM in its SWA window, as if
                   the writer had published them first. False: the window is read from the pool as is (the Perf Lab
                   pack, whose unfused chain publishes nothing).
      sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps: the model constants (layer.scaling, config.rms_norm_eps,
                   hc eps, sinkhorn rounds, norm eps, q/kv norm eps).
      cfg          knobs (all optional): expert_loop_depth (2-4, default 3), mk_prefetch (1: stream layer l+1's
                   K-9 / qb / router / shared-w2 weights into expert-ring slots as layer l's loop frees them; 0: every
                   layer loads its weights at its own start), mk_vmem_mib (scoped VMEM limit).

    Returns SegmentOut(y, residual, post, comb, pre, kv), kv [L, T, 512] bf16: the SWA row of every layer of the
    segment (kv_norm + RoPE, what ops/csa2.publish_swa writes), for a local writer that aliases the pools AFTER the
    call. Not bit-exact vs the unfused chain (f32 association; see the kernel docstring): gate with GSM8K before serving.

    Engages only for attn_tp = 8, attn_dp = 1, the local EP4 loop active and T <= 32. Env flags read inside must be in
    the compile-cache key (F-0086).
    """
    raise NotImplementedError("rung-2 segment kernel: implementation follows in the next commit")
