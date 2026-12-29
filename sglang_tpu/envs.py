# SPDX-License-Identifier: Apache-2.0
"""Environment variables owned by the TPU plugin.

Declare new TPU-only variables here with the descriptor types from
`sglang.srt.environ`. Existing ``SGLANG_TPU_*`` entries stay in core until their
core readers move; never declare one name in both registries.
"""

from __future__ import annotations

from sglang.srt.environ import (
    EnvBool,
    EnvBoolWithAlias,
    EnvField,
    EnvFloat,
    EnvFloatWithAlias,
    EnvInt,
    EnvStr,
    EnvTuple,
)

__all__ = ["TpuEnvs", "envs"]

# Core closes EnvField.__set_name__ after its own Envs, reopen it for this class.
EnvField._allow_set_name = True


class TpuEnvs:
    # Parent-selected rendezvous port for the host-wide DP replica process group.
    SGLANG_TPU_DP_SESSION_PORT = EnvInt(None)
    # Chip box (XxYxZ) of each --dp-size replica of a multi-host launch, e.g. 2x2x4 for
    # one replica per z column of a 4x4x4 (node_normalization.order_hosts_by_replica).
    SGLANG_TPU_DP_REPLICA_SHAPE = EnvStr(None)
    # Opt-in, request-tagged benchmark admission (benchmark_batch_gate.py).
    # Zero preserves ordinary scheduling, including continuous batching.
    SGLANG_TPU_BENCHMARK_BATCH_SIZE = EnvInt(0)
    SGLANG_TPU_BENCHMARK_TIMEOUT_SEC = EnvFloat(600.0)
    SGLANG_TPU_RELEASE_CHECKPOINT_PAGE_CACHE = EnvBool(True)
    SGLANG_TPU_RELEASE_COMPILE_ARTIFACTS = EnvBool(True)
    # Host heap (see host_heap_trim.py)
    SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED = EnvBool(True)
    # Seconds between periodic trims. 0 turns the periodic trim off.
    SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC = EnvFloat(0.0)
    # Warn once per cpu_export_jax_op op when one input shape exports more than
    # this many static-arg variants (for example one per layer). 0 disables.
    # Diagnostic only (see pallas_export_stats.py).
    SGLANG_TPU_PALLAS_EXPORT_STATIC_VARIANT_THRESHOLD = EnvInt(16)
    # Kimi-K3: run these RMSNorm-fed dense decode GEMVs as fp8 W8A8 with a static
    # input scale (see kimi_k3/static_fp8.py). Comma-separated subset of
    # moe_front, latent_up, kda_qkvg, mla_qkv_a, or "all" (every validated part:
    # all but mla_qkv_a). Empty keeps bf16.
    SGLANG_TPU_K3_STATIC_FP8 = EnvTuple(())
    # Run those static fp8 GEMVs as one Pallas kernel for decode-sized batches
    # (kernels/static_fp8_gemv.py); False keeps the XLA fp8 dot for every batch.
    SGLANG_TPU_ENABLE_K3_STATIC_FP8_PALLAS_GEMV = EnvBool(True)
    # Kimi-K3: gather the TP-sharded logits by an all-reduce of a zero-padded
    # buffer instead of XLA's all-gather (kimi_k3/logits_gather.py); bit-identical.
    # XLA's all-gather returned wrong logits in the batched-prefill graph of
    # Kimi-K3.1 at TP32 (wrong first tokens), so this is on by default.
    SGLANG_TPU_LOGITS_GATHER_ALLREDUCE = EnvBool(True)
    # Kimi-K3 KDA decode: fence the static fp8 [q, k, v, g] GEMV behind the
    # b_proj / f_a / f_b GEMVs (an XLA optimization barrier, same values) so
    # they run while its weight prefetch is in flight (kimi_k3/order_op.py).
    SGLANG_TPU_K3_KDA_GATES_FIRST = EnvBool(True)
    # Single-token o_proj input fenced as a [1, K] row (kimi_k3/oproj_row.py).
    SGLANG_TPU_K3_OPROJ_ROW = EnvBool(False)
    # Single-token decode logits all-gathered by the one-shot Pallas kernel
    # instead of XLA's all-gather (kimi_k3/logits_gather.py); bit-identical.
    SGLANG_TPU_LOGITS_ONESHOT_GATHER = EnvBool(False)
    # Kimi-K3 single-token decode: split the replicated latent down / up-proj
    # and router gate GEMVs by output columns across the ranks of a host and
    # exchange the columns inside the host (host_split_gemv.py). Needs
    # SGLANG_TPU_K3_STATIC_FP8 moe_front and latent_up (checked at startup).
    SGLANG_TPU_ENABLE_K3_HOST_SPLIT_GEMV = EnvBool(False)
    # Kimi-K3 single-token decode with the host split: the latent up-proj
    # kernel (end of layer i's MoE) also copies layer i+1's KDA [q, k, v, g]
    # fp8 weight HBM -> VMEM during its host exchange, so the qkvg GEMV reads it
    # from VMEM instead of waiting for XLA's late prefetch (TP32: 4.2 us per
    # KDA layer). Same arithmetic (bit-identical). Weights larger than
    # SGLANG_TPU_K3_QKVG_PREFETCH_MAX_KIB are not prefetched.
    SGLANG_TPU_K3_QKVG_PREFETCH = EnvBool(False)
    SGLANG_TPU_K3_QKVG_PREFETCH_MAX_KIB = EnvInt(16384)
    # Kimi-K3 single-token decode: the host-split latent up-proj kernel also
    # does the MoE tail add (up + shared) + prefix and the next layer's
    # attention-side attention-residual aggregation (latent_up_tail.py). Same
    # ops, same order. Needs the host split and the attention-residual kernel.
    SGLANG_TPU_K3_LATENT_UP_ATTN_RES = EnvBool(False)
    # Decode Pallas kernels (static fp8 GEMV, host-split GEMV, single-token
    # MoE) request their computed working set as scoped VMEM instead of a
    # fixed 40-48 MiB, leaving XLA room to prefetch weights across them
    # (sglang_tpu/kernels/vmem_limit.py). Same kernel source, but a smaller
    # limit can change Mosaic's tiling of the single-token MoE kernel and with
    # it the f32 summation order (13L Kimi-K3 greedy differs; Kimi-K3.1 is
    # bit-identical), so it is off by default and set by the Kimi-K3.1 recipe.
    SGLANG_TPU_PALLAS_VMEM_RIGHTSIZE = EnvBool(False)
    # MoE: one fused kernel for single-token packed-MXFP4 decode
    # (moe/pallas/single_token_moe.py); False keeps the gmm_v2 path.
    SGLANG_TPU_ENABLE_SINGLE_TOKEN_MOE_KERNEL = EnvBool(True)
    # MoE: the same fused packed-MXFP4 kernel for 2..N tokens (speculative verify),
    # one step per distinct local hit expert over every row
    # (single_token_moe.few_token_moe); 0 keeps the gmm_v2 path. At most 32
    # (FEW_TOKENS_MAX; larger batches take gmm_v2, which is faster at 64).
    SGLANG_TPU_FEW_TOKEN_MOE_MAX_TOKENS = EnvInt(0)
    # MoE: one kernel streaming the selected FP8 experts' weights for small batches
    # (moe/pallas/moe_stream.py); False keeps the gmm_v2 path.
    SGLANG_TPU_ENABLE_STREAMING_MOE_KERNEL = EnvBool(False)
    # Largest token count for the streaming MoE kernel; 8 is the verify-window bound.
    # Measured 1.8x over gmm_v2 at 16 tokens (256 experts x 6144 x 256/rank, top-8).
    SGLANG_TPU_STREAMING_MOE_MAX_TOKENS = EnvInt(8)
    # Streaming MoE through moe_stream_ring: one kernel walks the distinct selected
    # experts once with several experts' weight DMAs in flight, instead of
    # moe_stream_bs1 / moe_stream_few_tokens. Bit-identical; 1.4-2.7x faster per layer
    # at 1-64 tokens, measured only at 256 experts x 6144 x 256 per rank (GLM LoopLM TP16).
    SGLANG_TPU_ENABLE_STREAMING_MOE_RING = EnvBool(False)
    # FP8 linear: one W8A8 kernel for decode-sized batches (kernels/fp8_linear_small_m.py);
    # False keeps the XLA path.
    SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL = EnvBool(False)
    # Most rows that take that kernel; wider batches keep the XLA path.
    SGLANG_TPU_FP8_LINEAR_SMALL_M_MAX_TOKENS = EnvInt(16)
    # FP8 linear: inputs of at least this many rows are quantized by one Pallas pass
    # (kernels/fp8_quantize_rows.py) instead of XLA's amax + divide passes; 0 = off.
    # An input XLA lays out transposed (a bmm output) costs a relayout copy.
    SGLANG_TPU_FP8_LINEAR_PALLAS_QUANT_MIN_TOKENS = EnvInt(0)
    # Absorbed MLA with an unsharded FP8 o_proj: batches of at least this many tokens
    # run the w_vc bmm and o_proj's input quantize as one Pallas op (one scale per
    # token and 8-head group), then o_proj as a Pallas FP8 GEMM; 0 = off.
    SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS = EnvInt(0)
    # Dense FP8 linears of at least this many rows whose (K, N) has a measured tile
    # in kernels/mla_vc_o_proj.py run as that Pallas GEMM, not XLA's dot; 0 = off.
    SGLANG_TPU_FP8_LINEAR_PALLAS_GEMM_MIN_TOKENS = EnvInt(0)
    # RMSNorm.forward_native calls of at most this many bf16 rows run as one Pallas
    # op (kernels/rms_norm_small_m.py) instead of XLA's 2-4 tiny ops; 0 = off.
    SGLANG_TPU_RMSNORM_SMALL_M_MAX_ROWS = EnvInt(0)
    # RMSNorm.forward_native with a residual, at least this many rows: the add, the
    # norm and the per-row FP8 quantize of its output in one Pallas pass
    # (kernels/add_rmsnorm_fp8.py); a dense FP8 linear on that output reuses the
    # quantized rows. 0 = off.
    SGLANG_TPU_ADD_RMSNORM_FP8_MIN_TOKENS = EnvInt(0)
    # RMSNorm.forward_native with a residual, at least this many rows (0 = off):
    # normalize the bf16 residual it returns, not the f32 sum (one XLA read pass).
    SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_MIN_TOKENS = EnvInt(0)
    # With that: the norm also forms its output's per-row FP8 quantize for dense FP8
    # linears that read it (fp8_linear's stash) instead of their Pallas quantize.
    SGLANG_TPU_RMSNORM_ROUNDED_RESIDUAL_FP8 = EnvBool(False)
    # Under DP attention, build the speculative draft with the target's placement
    # (MoE over the target's EP group) instead of inside one attention-TP group.
    SGLANG_TPU_DRAFT_TARGET_PLACEMENT = EnvBool(False)
    # Under DP attention (attention TP 1), DP-MoE combines of at most this many rows
    # per rank run as a one-shot all-to-all + f32 sum instead of XLA's bf16
    # reduce-scatter; 0 = off. Measured on tpu7x 2x2x1 at 12 rows: 18.6 vs 45.5 us.
    SGLANG_TPU_DP_ONESHOT_REDUCE_SCATTER_MAX_ROWS = EnvInt(0)
    # Same conditions: DP-MoE dispatch all-gathers of at most this many rows per rank
    # run as the one-shot Pallas all-gather instead of XLA's; 0 = off.
    SGLANG_TPU_DP_ONESHOT_ALL_GATHER_MAX_ROWS = EnvInt(0)
    # Sparse MLA: DSA extend batches of 512+ tokens (prefill, no speculative
    # decoding) through a query-blocked kernel, which fetches a block of queries'
    # pages once and masks each query's selection, instead of gathering every
    # query's rows: pooled DSA (GLM-5.3-Flash) attention/pallas/mla_sparse_qblock.py,
    # plain DSA (Kimi-K3.1) attention/pallas/mla_sparse_qblock_tokens.py. The
    # flag thus also switches every plain-DSA (index kpool == 1) model's prefill,
    # not only pooled DSA. Not bit-exact with the per-query kernel (summation
    # order); False keeps it.
    SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL = EnvBool(False)
    # Attention DP: the dummy request an idle rank runs while a peer prefills gets
    # spread token ids (not all 0, which sends every row to the same experts), and
    # its per-token tensors are built on host (no eager program per chunk length).
    # Outputs of those rows are discarded either way.
    SGLANG_TPU_DP_IDLE_EXTEND_SPREAD_IDS = EnvBool(False)
    # KV offload (--enable-hierarchical-cache with a DMA io backend) for a plain
    # sparse-MLA model: its split pool's page buffers move through the engine as
    # raw bytes (split_mla_hicache.py). False keeps the startup rejection.
    SGLANG_TPU_SPLIT_MLA_KV_OFFLOAD = EnvBool(False)
    # Plain-DSA q-block prefill past its 256-page table cut (32k context at page
    # 128): a batch whose longest request holds at most this many pages still
    # takes it, a run-time switch with the per-query kernel; its bitmaps and page
    # rows are sized by this bound. 0 keeps the per-query kernel past the cut.
    SGLANG_TPU_QBLOCK_SPARSE_MLA_PREFILL_LIVE_PAGES = EnvInt(0)
    # DSA indexer token split, always on with attention TP > 1: prefill
    # (EXTEND / MIXED) batches of at least this many tokens (and at least 32
    # rows per rank) have every attention-TP rank store the index keys of all
    # tokens but score and top-k-select only its contiguous slice of
    # ceil(T / attn_tp) query rows (rounded up to 8); an int32 all-reduce over
    # the attention-TP group puts the [T, topk] rows together
    # (attention_pallas_mla_sparse.py). Same rows bit for bit; attention is
    # unchanged. The pooled (kpool) indexer (GLM-5.3-Flash) splits the same
    # way, and the ranks exchange their rows' picked pools ([T, topk // kpool])
    # and expand them to tokens afterwards. No cap on the rows per rank (the
    # all-reduce buffer, [attn_tp, rows, topk] int32 per DSA layer, grows with
    # the chunk); decode and verify keep the replicated path.
    SGLANG_TPU_DSA_INDEXER_TOKEN_SPLIT_MIN_TOKENS = EnvInt(1024)
    # Sparse MLA, on top of the indexer token split: each rank attends only the
    # rows it selected, with every head, so each selected cache row is gathered
    # by one rank instead of all; a Pallas all-to-all (kernels/oneshot_all_to_all.py)
    # moves queries and outputs, and the rows' all-reduce is skipped. Plain DSA
    # prefill batches the q-block kernel does not take for every context (GLM
    # LoopLM later cycles too); attention TP must span the world.
    SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT = EnvBool(False)
    # With the attention token split: move queries and outputs with one XLA
    # all-to-all each whose split / concat axes do the window <-> head relayout
    # ([T, heads, 576] -> [rows, world * heads, 576] and back), instead of the
    # one-shot Pallas all-to-all plus view / transpose copies. Same bits. Measured
    # only at TP16 on a 2x2x2 slice (GLM LoopLM: -4.7% uncached prefill time).
    SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A = EnvBool(False)
    # With the XLA all-to-all and page-sharded latent caches: build the query
    # ([q_nope @ w_kc, rope(q_pe)] zero-padded to 640 lanes per head) in one Pallas
    # kernel straight in the all-to-all's layout, instead of XLA's rope / W_UK /
    # concat plus relayout copies and the 640 pad after the exchange. Same bits.
    # Measured only on GLM LoopLM at 2x2x2 (-32 ms per uncached 8192-token chunk at
    # TP16 and EP16), where its recipe turns it on.
    SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY = EnvBool(False)
    # Unsharded sparse MLA (attention DP): batches of at least this many tokens build
    # the absorbed, roped, padded query in one kernel instead of XLA's bmm, rope,
    # concat and pad (0: off).
    SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS = EnvInt(0)
    # With either fused query: run the kernel over a few heads and up to 2,048 tokens
    # per grid step instead of all heads and 64 tokens. Same bits. Off by default.
    SGLANG_TPU_DSA_QUERY_PREP_HEAD_MAJOR = EnvBool(False)
    # With it: the kernel writes [T, heads, padded] tiles itself (in-VMEM transpose)
    # instead of leaving XLA a relayout copy. Same bits. Off by default.
    SGLANG_TPU_DSA_QUERY_PREP_TOKEN_MAJOR_OUT = EnvBool(False)
    # The padded-query kernel also ropes the latent key's rope part (k_pe), in place
    # of the model's separate key rope. Same math.
    SGLANG_TPU_DSA_QUERY_PREP_KEY_ROPE = EnvBool(False)
    # With KEY_ROPE, head-major query: the key is roped by its own small kernel before
    # the query kernel, so the KV store need not wait for the query. Same bits.
    SGLANG_TPU_DSA_QUERY_PREP_KEY_FIRST = EnvBool(False)
    # Fused-query batches whose o_proj takes SGLANG_TPU_MLA_FUSED_VC_O_PROJ_MIN_TOKENS'
    # path keep the query and the attention output head-major, [heads, T, d], from
    # the query kernel to mla_vc_quant: no token-major transposes. Same bits.
    SGLANG_TPU_DSA_HEAD_MAJOR_ATTN = EnvBool(False)
    # Unsharded sparse MLA: batches of at least this many tokens gather each 16-query
    # block's union of selected rows once and score it under a membership mask
    # (mla_sparse/block_union.py; 0: off). Not bit-equal: within 2 bf16 ulp.
    SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS = EnvInt(0)
    # With that path: score two union pieces per grid step, each piece's softmax
    # update in order, so one piece's matmuls overlap the other's vector work.
    # Same bits. Off by default.
    SGLANG_TPU_DSA_BLOCK_UNION_PAIRED_PIECES = EnvBool(False)
    # With that path: two pieces per step and each step's rows in two halves, the next
    # half's QK issued ahead of this half's softmax. Same bits. Off by default.
    SGLANG_TPU_DSA_BLOCK_UNION_ROW_HALVES = EnvBool(False)
    # With that path: FP8 operands in its scoring (implies row halves; softmax and
    # accumulation stay f32). 1 = QK and PV (each (query, head) row scaled to FP8 once
    # per block, P to the FP8 range), 2 = PV only (BF16 query against the FP8 keys),
    # 3 = as 1 with scores, mask, max and exp2 in BF16, one softmax frame and one PV
    # matmul per two pieces, and a block's last piece scored over 256-key multiples
    # (needs heads % 16 == 0, else 1). Needs heads % 4 == 0, else BF16. Not bit-equal.
    # 0 = off (default).
    SGLANG_TPU_DSA_BLOCK_UNION_FP8 = EnvInt(0)
    # With paired pieces, row halves or FP8: size the scoring grid to the batch's live
    # steps instead of the packed buffer's capacity. Same bits. Off by default.
    SGLANG_TPU_DSA_BLOCK_UNION_LIVE_GRID = EnvBool(False)
    # With that path: packed union pieces per 16-query block on average; a batch that
    # needs more takes the per-query kernel. Same bits for batches that fit. 0 = 8.
    SGLANG_TPU_DSA_BLOCK_UNION_MEAN_PIECES = EnvInt(0)
    # With paired pieces, row halves or FP8: comma-separated fractions of a batch's
    # union pieces (e.g. "0.08,0.31") cutting its blocks into ranges, each range's
    # SparseCore key gather running under the previous range's scoring. Same bits and
    # the same batches on the union path. Empty = off.
    SGLANG_TPU_DSA_BLOCK_UNION_SPLIT = EnvStr("")
    # With SPLIT: build every range's gather operands before the first gather, so no
    # range's SparseCore gather waits on operands XLA schedules late. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_EARLY = EnvBool(False)
    # Union scoring kernels: build the FP8 [keys, 512] nope from the gathered words (a
    # key's 4 chunks per word; FP8 tiles pack 4 keys per word) with a 4x4 byte
    # transpose on the VPU instead of Mosaic's u8 reshape. Same bits. Off by default.
    SGLANG_TPU_DSA_BLOCK_UNION_KEY_TRANSPOSE = EnvBool(False)
    # FP8 mode 3 union scoring: four pieces per grid step instead of two (one softmax
    # frame and one PV matmul over up to 4096 keys), amortizing each step's fixed MXU
    # and pipeline cost. Not bit-equal. Off by default.
    SGLANG_TPU_DSA_BLOCK_UNION_QUAD_PIECES = EnvBool(False)
    # FP8 mode 3 union scoring: one DMA per key operand (nope, rope, membership words)
    # per grid step over the step's adjacent pieces, not one per piece. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_MERGED_FETCH = EnvBool(False)
    SGLANG_TPU_DSA_BLOCK_UNION_SPLIT_SLOT = EnvBool(False)
    # Sparse MLA TensorCore rope cache: store whole 4-token word rows with the
    # SparseCore writer, only a request's partial head/tail groups by XLA scatter.
    # Same bits. Off by default.
    SGLANG_TPU_DSA_ROPE_GROUP_STORE = EnvBool(False)
    # Block-union plan kernel: walk only the bit planes below each block's largest
    # pick and write only its live pieces of the union lists. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_TRIM = EnvBool(False)
    # Block-union plan kernel: bit-transpose each block's 16 row bitmaps once, so
    # the emit loop reads one word per (plane, vector), not 16. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_EMIT_TRANSPOSE = EnvBool(False)
    # GLM LoopLM later cycles attend both banks with the sparse MLA kernel and
    # merge by LSE; False keeps the torch gather path (glm_loop_attention).
    SGLANG_TPU_GLM_LOOP_PALLAS_DUAL_BANK = EnvBool(True)
    # That merge: both banks' (out, lse) behind a barrier and the per-(token, head)
    # weights computed once on lane-dense [T, H]; not bit-equal. Off by default.
    SGLANG_TPU_DSA_MERGE_BANKS_LANE_DENSE = EnvBool(False)
    # Dual bank's window bank (each query's last `window` positions of its own cache)
    # as band attention: one contiguous key band per 64-token block, read by TensorCore
    # DMAs instead of a per-query gather. Not bit-equal. Off by default.
    SGLANG_TPU_DSA_WINDOW_BAND = EnvBool(False)
    # With SGLANG_TPU_DSA_WINDOW_BAND: the band kernel merges the prefix bank's
    # (out, lse) in, instead of a separate merge over both banks' outputs.
    SGLANG_TPU_DSA_WINDOW_BAND_MERGE = EnvBool(False)
    # Block-union split ranges (range tables, row slices) built from the plan outside
    # each layer's union/per-query cond: layers sharing a plan build them once.
    SGLANG_TPU_DSA_BLOCK_UNION_PLAN_RANGES = EnvBool(False)
    # With PLAN_RANGES: the first split range's gather runs before the union/per-query
    # cond, so it can start under the query kernel. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_GATHER_FIRST = EnvBool(False)
    # Block-union kernels write lse lane-dense, f32[T, heads], not [T, heads, 1],
    # whose minor dim pads every value to 128 lanes in HBM. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_LSE_DENSE = EnvBool(False)
    # The union plan keeps the SparseCore kernel's membership words 1D at a
    # piece-aligned block stride, as the scoring kernels read them, instead of an
    # XLA [blocks, UNION_CAP] slice copy. Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_MEM_STRIDED = EnvBool(False)
    # The union plan kernel reads the top-k rows in their TensorCore tile order (a
    # row is 8-row tiles' strided 128-word chunks), not as an XLA linear copy.
    # Same bits.
    SGLANG_TPU_DSA_BLOCK_UNION_TILE_ROWS = EnvBool(False)
    # TC-tiled sparse-MLA cache stores (nope tokens, ROPE_GROUP_STORE's rope groups)
    # hand the SparseCore i32 word rows packed in XLA, not u8 rows that need a
    # relayout copy. Same bits.
    SGLANG_TPU_DSA_STORE_WORD_ROWS = EnvBool(False)
    # DSA indexer, prefill: store the index keys as 4-token word rows on the
    # SparseCore (XLA only for a request's partial first/last row), not the XLA
    # gather / merge / whole-row scatter. Same bits.
    SGLANG_TPU_DSA_INDEX_KEY_GROUP_STORE = EnvBool(False)
    # DSA indexer layers, prefill: the q_b projection and the head-major sparse-MLA
    # query with its roped key (SGLANG_TPU_DSA_HEAD_MAJOR_ATTN, ..._QUERY_PREP_KEY_ROPE,
    # fp8_linear's Pallas q_b) run inside the top-k op, under its last top-k's
    # SparseCore wait (hooks/dsa_tail_query.py). Same kernels. Off by default.
    SGLANG_TPU_DSA_INDEX_TAIL_QUERY = EnvBool(False)
    # GLM LoopLM, token split on page-sharded latent caches: per-rank cap (MiB) on the
    # cycle-0 gathered Top-K rows later loop cycles reuse, which stay alive in the
    # extend program's HBM temp (rows / rank x Top-K x 640 B per slot: 640 MiB per
    # slot, 17.5 GiB for 28 slots at 8192 tokens, TP16). Loop slots past the cap
    # rebuild the paired scratch and gather again at their own step instead. Rows per
    # slot are static per compiled batch, so a cap sized for the largest batch leaves
    # smaller ones untouched. -1 = no cap; 0 = every slot rebuilds. Same bits either way.
    SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB = EnvInt(-1)
    # GLM LoopLM sequence-parallel prefill (glm_loop_prefill_sp.py): EXTEND batches of at
    # least this many padded tokens, a multiple of TP x 128, keep the residual stream
    # token-sharded over the TP group and complete the o_proj and FFN sums with
    # reduce-scatters. Not bit-exact with the all-reduce path. 0 = off. The XLA
    # reduce-scatter is SparseCore-offloaded only without the recipe flag
    # --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false.
    SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS = EnvInt(0)
    # Experimental, under that SP prefill at EP == TP: MoE slots of batches of at least
    # this many padded tokens run the fused EP MoE kernel (moe/pallas/fused_moe_v2) on
    # the token shard, which returns this rank's rows of the routed sum, so the slot needs
    # no output reduce-scatter. Not bit-exact (fp8 combine wire). 0 = off.
    SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_MIN_TOKENS = EnvInt(0)
    # The shared expert next to that kernel: "tp" keeps the TP-sharded weights, runs them
    # on the kernel's gathered fp8 rows and reduce-scatters the partial; "replicated"
    # loads the whole shared expert on every rank (+37.7 MB per MoE layer) and runs it on
    # the rank's own rows, with no collective.
    SGLANG_TPU_GLM_LOOP_PREFILL_FUSED_MOE_SHARED = EnvStr("tp")
    # Experimental, under attention DP over the whole TP group with EP == TP: MoE
    # slots of EXTEND batches of at least this many padded tokens per rank run that
    # fused EP MoE kernel on the rank's own tokens, with no MoE-input all-gather and
    # no routed-output reduce-scatter. Shared expert as the flag above. Not bit-exact
    # (fp8 wire). 0 = off.
    SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_MIN_TOKENS = EnvInt(0)
    # With that route and the replicated shared expert: add the shared expert's
    # output inside the fused MoE op, tied to its row all-gather, so the shared
    # expert runs while the rows are on the wire. Same bits. Off by default.
    SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_SHARED_IN_OP = EnvBool(False)
    # With that route: the combine kernel looks up the result rows' scales and
    # forms the router-weight coefficients itself, as the push dispatch's does (no
    # XLA gather of the scale mirror). Same bits. Off by default.
    SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_COMBINE_SCALES = EnvBool(False)
    # With that route: all-gather the token rows in device-id order rather than
    # the rank map's order (faster when the rank map is permuted). Same bits.
    SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_GATHER_DEVICE_ORDER = EnvBool(False)
    # Fused EP MoE: lay contrib out expert-major so each tile commits with one DMA.
    SGLANG_TPU_FUSED_EP_MOE_ONE_COMMIT = EnvBool(False)
    # Fused EP MoE, single-weight-slot FP8 builds: gate/up halves in a three-slot ring
    # plus one w2 slot, each refilled for the next expert after its last read.
    SGLANG_TPU_FUSED_EP_MOE_WEIGHT_RING = EnvBool(False)
    # Fused EP MoE: the number of hosts, as contiguous blocks of device ids (only 2
    # applies; 0 = off). Rows bound for half the other host's ranks go int4 (lossy).
    SGLANG_TPU_FUSED_EP_MOE_XHOST_FP4 = EnvInt(0)
    # Fused EP MoE: each shard pushes an expert's runs starting at the next shard
    # (own shard last) rather than at shard 0, spreading the links' load.
    SGLANG_TPU_FUSED_EP_MOE_PUSH_ROTATE = EnvBool(False)
    # Fused EP MoE (with ONE_COMMIT): push each (expert, dest) run as soon as the
    # tile holding its last row has committed, not after the expert's last tile.
    SGLANG_TPU_FUSED_EP_MOE_EARLY_PUSH = EnvBool(False)
    # Fused EP MoE fed FP8 rows: fence them, so XLA materializes their producer once
    # for every reader instead of recomputing it into the wire layout.
    SGLANG_TPU_FUSED_EP_MOE_FENCE_QUANTIZED_INPUT = EnvBool(False)
    # With that route and the shared expert in the op: ship the stashed FP8 rows and
    # scales of the MoE input (fused norm or FP8_LINEAR_STASH_OWN_QUANT), not a re-quantize.
    SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_PREQUANT_ROWS = EnvBool(False)
    # Dense FP8 linears offer the per-row FP8 rows they quantize to later readers of
    # the same input (fp8_linear's stash), e.g. the fused EP MoE's PREQUANT_ROWS.
    SGLANG_TPU_FP8_LINEAR_STASH_OWN_QUANT = EnvBool(False)
    SGLANG_TPU_FUSED_EP_MOE_DISPATCH_INT4 = EnvInt(0)
    # Experimental: shard the sparse-MLA latent cache by page across groups of this
    # many attention-TP ranks (page g on rank g % shards, at page g // shards); each
    # rank attends its own pages and the group merges partials. 1 = replicated.
    SGLANG_TPU_DSA_MLA_KV_SHARDS = EnvInt(1)
    # With SGLANG_TPU_DSA_MLA_KV_SHARDS: the DSA index-key caches are sharded the same
    # way. Decode-sized batches score each rank's own pages and merge the group's top-k
    # by a score threshold; prefill-sized batches gather the live index pages first.
    SGLANG_TPU_DSA_INDEX_KEY_SHARDS = EnvBool(False)
    # Candidates per rank and row in that threshold merge; the index top-k (2048) is
    # exact, less is exact while no rank holds more than this many of a row's top-k.
    SGLANG_TPU_DSA_INDEX_SHARD_TOPK = EnvInt(1024)
    # SGLANG_TPU_DSA_MLA_KV_SHARDS: merge the group's partials with one one-shot
    # all-to-all of bf16 partial + f32 lse (and a one-shot query all-gather) for small
    # batches, instead of an lse all-gather + f32 reduce-scatter.
    SGLANG_TPU_DSA_MLA_KV_SHARD_A2A_MERGE = EnvBool(False)
    # SGLANG_TPU_DSA_MLA_KV_SHARDS: decode-sized batches (<= 64 rows) gather and attend
    # only each row's own candidates, in blocks of this many slots (a divisor of the row
    # width; mla_sparse/ragged.py), instead of every slot of the row. 0 = off. One bank
    # is bit-exact; two banks (GLM LoopLM later cycles) are within ~1 bf16 ulp.
    SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK = EnvInt(0)
    # Largest batch (rows) that path takes; wider MTP verify batches keep the per-query
    # kernel. Its packed gather buffer holds every slot: rows x row width x 576 B per bank.
    SGLANG_TPU_DSA_KV_SHARD_RAGGED_MAX_ROWS = EnvInt(64)
    # SGLANG_TPU_DSA_MLA_KV_SHARDS + A2A merge: decode-sized batches of at least this
    # many rows all-gather the q_b output (256 lanes per head) and absorb W_UK for every
    # group head locally, instead of gathering the absorbed 576-lane query. 0 = off.
    # Holds the group's W_UK per layer (64 heads: 12.6 MB bf16 per layer and rank).
    SGLANG_TPU_DSA_KV_SHARD_RAW_Q_MIN_ROWS = EnvInt(0)
    # Sparse MLA per-query kernel: native FP8 QK and PV (Q quantized per query row in
    # VMEM, P scaled to the FP8 range; softmax and accumulation stay FP32). Calls with
    # fewer than 32 heads keep the BF16 path. Not bit-exact with it.
    SGLANG_TPU_DSA_FP8_QK_PV = EnvBool(False)
    # Sparse MLA per-query kernel: chunk i + 1's SparseCore gather must finish before
    # chunk i's attention starts, so the gather overlaps chunk i - 1's attention.
    SGLANG_TPU_DSA_GATHER_AHEAD = EnvBool(False)
    # Debug only, not for serving: log per layer the union (rows, pages) of the DSA
    # top-k picks of each 16 .. 2048-row query block (dsa_topk_overlap_debug.py).
    SGLANG_TPU_DEBUG_DSA_TOPK_OVERLAP = EnvBool(False)
    # Debug only, not for serving: count the prefill batches whose block-union plan
    # falls back to the per-query kernel, logged per rank (dsa_union_fallback_debug.py).
    SGLANG_TPU_DEBUG_DSA_UNION_FALLBACK = EnvBool(False)
    # Vision: run single-sequence "tpu" vision attention through block-skipping splash
    # (attention/vision_splash.py); False keeps the segment-id flash op.
    SGLANG_TPU_ENABLE_VISION_SPLASH_ATTENTION = EnvBool(False)
    # Wan VAE decode: output channels the decoder's last convolution (96 -> 3)
    # computes, with zero-padded weights; the real channels are kept, each the
    # same sum of products. tpu7x ran the 3-channel convolution ~9x slower per
    # pixel than the 96-channel ones beside it. Unset: the stock convolution.
    SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS = EnvInt(None)
    # Wan VAE decode (multimodal_gen/wan_vae.py): XLA compiler options for the
    # decode's programs only, comma-separated "name=value"
    # (torch.tpu.compiler.custom_compiler_options), e.g.
    # "xla_tpu_enable_offloading_copy_to_sparsecore=false": the relayout copies
    # around each convolution on the TensorCores (bitwise, faster). Unset: none.
    SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS = EnvStr(None)
    # MiniMax-H3 (multimodal_gen/minimax_h3/patches.py): each sequence-parallel rank
    # embeds only its own video and audio rows on each DiT forward, the stock
    # _embed, instead of projecting every row into one padded-length buffer.
    # The full-row form keeps prompt lengths on shared compiled shapes; for a
    # deployment that compiles its prompt lengths at startup, the per-shard
    # form runs requests faster, and the server takes longer to start.
    SGLANG_TPU_OPT_H3_SHARD_EMBEDDING = EnvBool(False)
    # MiniMax-H3 (multimodal_gen): replace the 6 per-block AdaLN index_select
    # gathers with fused Pallas modulation ops at quality "lossless" / "high"
    # ("exact" keeps index_select). Set to 0 to revert to index_select for
    # regression bisecting.
    SGLANG_TPU_OPT_H3_INDEXED_ADALN = EnvBool(True)
    # MiniMax-H3 (multimodal_gen): every DiT block of a denoise step as one
    # Pallas megakernel call over the Ulysses group (multimodal_gen/minimax_h3/megakernel/).
    # Needs TPU, Ulysses over the whole world, ring 1, TP 1 and resident bf16
    # blocks (no FSDP, DiT offload, LoRA, Cache-DiT, Spectrum, AdaLN cache or
    # torch.compile); otherwise sglang's blocks run. The kernel takes over the
    # blocks' projection weights at load. On tpu7x: 1, 2 and 4 chips (Ulysses
    # 2, 4 and 8) split the 56 heads; 8 chips (Ulysses 16, a 2x2x2 slice over
    # two hosts) run them padded to 64 with zero-weight heads
    # (minimax_h3/megakernel/pack.py padded_heads); sglang's blocks cannot
    # split them 16 ways, so there a refused kernel fails startup. The launch
    # recipe with each layout's options: benchmark/tpu/diffusion/minimax_h3.sh.
    # MiniMax-H3-Image runs the same blocks. At Ulysses 8 give it
    # SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=640, never the video recipe's rows: it
    # fits 1K/2K text-to-image up to about 1,000 prompt tokens (padded_rows
    # alone gives 768). Larger requests (expanded prompts, references, 4K) pad
    # by padded_rows; each new row count compiles at its first request.
    SGLANG_TPU_ENABLE_H3_MEGAKERNEL = EnvBool(False)
    # H3 megakernel: rows a device the packed sequence pads to, one count or
    # several separated by commas (multiples of 128), e.g. "4224,4864": a
    # request pads to the fewest listed rows it fits, one program each, so a
    # smaller canvas does not run a larger one's padding. A request no count
    # holds pads by the kernel's padded_rows rule; unset: that rule for all.
    # With SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE, 19200 at 2 devices
    # runs the 4 x 9,600 query and phase tiles with 2 x 19,456's key tiles
    # (minimax_h3/megakernel/op.py STRUCTURED_TILINGS).
    SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS = EnvTuple(())
    # H3 megakernel: shape the kernel's loops from each request's live length
    # on the host (kernel.stack static_structure): the narrowed last query tile
    # and cut key tile, and with no query tile of padding the dense walk. One
    # program serves every live length of a loop structure, at the row counts
    # it was timed at (minimax_h3/megakernel/op.py structured_tiling); other row
    # counts keep the generic walk. Also pads to 19,456 rows a device at 2 devices where
    # padded_rows gives 18,944 (512-row query tiles) and drops the phase C
    # down-weight prefetch at 4 devices (VMEM headroom at 9,600 rows). Unset:
    # a traced live length takes the generic walk.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE = EnvBool(False)
    # H3 megakernel: from a request's second denoise step on, also run at a
    # fixed max the heads of the layers the norm weights leave online whose
    # q/k peaks in that request's previous step clear the fixed-max bound by a
    # margin of 1.1 (minimax_h3/megakernel/hook.py VOUCH_MARGIN). The op checks each
    # step's own peaks on device and recomputes a step whose tried heads exceed
    # the bound with the proven layers only, so every step's result is the
    # fixed-max softmax inside its bound or the proven-only one. The heads are
    # kept per request only; a request's first step runs the proven layers.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH = EnvBool(False)
    # H3 megakernel: each rank keeps the AdaLN projections (adaln_proj) of a
    # contiguous ceil(blocks / ranks) of the blocks and frees the other blocks'
    # at load. Each step a rank projects its own blocks' tables exactly as the
    # replicated path does, and one all-gather over the sequence-parallel
    # group (every rank) puts all of them in block order: the same tables, bit
    # for bit, as every rank computes the same AdaLN input (each rank checks
    # the all-gather on the device at startup). On by default; off keeps every
    # block's projections on every rank. Every rank must agree (on some ranks
    # only, the kernel stays off).
    SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN = EnvBool(True)
    # H3 megakernel: the static-structure calls (with
    # SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE) always take the kernel
    # levers that keep the bits (minimax_h3/megakernel/hook.py DEFAULT_LEVERS),
    # each where minimax_h3/megakernel/op.py lever_applies to the call. The key
    # grouping goes with the tiling, so it is a choice: at most one of
    # WIDE_KV: phase B moves and walks the keys two 2,048-key tiles at a time
    # (4,096-key DMAs and key steps, each run as the same 2,048- and 1,024-key
    # sub-blocks) at 16 x 2,432, 8 x 4,864, 2 x 19,456 and 2 x 19,200 rows:
    # half the key steps, the same bits.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV = EnvBool(False)
    # WIDE_KV_ONLINE: the same for the online softmax only, also at 4 x 9,600
    # rows.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE = EnvBool(False)
    # SUM_VOUCH (with SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH): the vouched op
    # certifies each head it tries at a fixed max by that head's own softmax
    # row sums, exp2(s - 17) summed over the keys, each real row's in
    # [2^-60, 2^104] (no weight can overflow; weights that flush to zero move a
    # row by under 2^-50 of its sum), instead of by its q/k norm peaks, and
    # tries next the heads whose sums stay 2^8 inside that; phase A then
    # computes no peaks. Heads the norm bound leaves out can run at a fixed
    # max: rounding moves with them (a failed step still recomputes with the
    # proven layers only). Without SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH: a no-op.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH = EnvBool(False)
    # H3 megakernel, MiniMax-H3-Image servers only (a video server warns and
    # ignores it): phase B query tiles of 2, 4 or 8 devices' rows when a
    # request's rows a device are few (1K and 2K: 2,560 for 640 a device; 4K's
    # 2,304 stay one device's). Changes rounding, and so the image of a seed.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES = EnvBool(False)
    # H3 megakernel tiling of the static-structure calls (with
    # SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE): Tiling bounds over each
    # call's own tiling (minimax_h3/megakernel/op.py structured_tiling), name=value
    # pairs separated by commas, spaces or "+", e.g. "block_q=4864+
    # block_kv_compute=1024+block_kv_compute_online=512". Fields in op.py
    # TILING_FIELDS. Bounds that change the key sub-blocks or the query tiles
    # change rounding. Row counts where they change the timed query tiles or
    # would be over VMEM keep their own tiling (op.py structured_tiling; the
    # startup line lists them). Unset: none.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING = EnvStr(None)
    # Wan2.2-A14B: every transformer block of a DiT forward in one Pallas kernel
    # (multimodal_gen/wan/megakernel); False keeps sglang's blocks.
    SGLANG_TPU_ENABLE_WAN_MEGAKERNEL = EnvBool(False)
    # Wan megakernel code layout, each the same bits (wan/megakernel/tiling.py):
    # PIPELINED_EPILOGUES runs each phase C projection tile's and MLP up tile's
    # epilogue in the next tile's step; SKIP_BOUNDS_CHECKS and
    # SKIP_SEMAPHORE_CHECKS compile without Mosaic's DMA bounds and semaphore
    # checks; MASK_SCORES has the key tile holding the last real row subtract a
    # per-key column (0 or +inf) on the fixed path instead of selecting its
    # scores; ZERO_AHEAD zeroes each attention item's sum and output in the item
    # before's epilogue; UP_ROW_CHUNKS (with PIPELINED_EPILOGUES, else the kernel
    # is refused at startup) runs each MLP up-projection step's matmul as that
    # many row chunks (8 at 832x480's 1,024-row tiles).
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_PIPELINED_EPILOGUES = EnvBool(False)
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_BOUNDS_CHECKS = EnvBool(False)
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_SEMAPHORE_CHECKS = EnvBool(False)
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES = EnvBool(False)
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_ZERO_AHEAD = EnvBool(False)
    SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS = EnvInt(1)
    # Launch-time xprof capture (see profile_auto.py): each stage once, without
    # /start_profile. Keep the step count small: each chip's trace is hundreds
    # of MB.
    SGLANG_TPU_ENABLE_PROFILE_AUTO = EnvBool(False)
    SGLANG_TPU_PROFILE_AUTO_STEPS = EnvInt(5)
    # Custom and advanced TPU profiler options as "key:value;key:value": tracer
    # levels (e.g. "host_tracer_level:3") and libtpu experimental options (e.g.
    # "tpu_trace_mode:TRACE_COMPUTE;tpu_perf_counters:true").
    SGLANG_TPU_PROFILE_OPTIONS = EnvStr("")
    # MiniMax-H3 video VAE decode on TPU (multimodal_gen/minimax_h3/vae_opt.py),
    # off by default; taken by requests whose quality tier allows the VAE fast
    # path ("lossless", the default, and "high"; "exact" keeps the module
    # path). Each moves rounding, at least as precise as the path it replaces.
    # The ViT decoder's x_embedder and proj_out in fp32 outside autocast, as
    # the released decoder runs them.
    SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS = EnvBool(False)
    # Each ViT decoder block as five Pallas calls (minimax_h3/kernels/vae_fused.py
    # and the flash kernel of minimax_h3/kernels/vae_attention.py), f32 inside
    # with one fp16 rounding where the stock block has 13; holds int16 (and,
    # where memory allows, exact bf16 hi + lo) copies of the block weights.
    SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS = EnvBool(False)
    # torch.compile each ViT decoder block (static shapes, one graph; eager
    # again if a compiled call raises).
    SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE = EnvBool(False)
    # Units (a latent tile of a clip) a rank decodes in one decoder call: its
    # units of a gather wave (minimax_h3/decode.py) in near-equal calls of at
    # most this many, as far as free device memory covers; a call that raises,
    # or whose output raises when waited on, is redone unit by unit and ends
    # batching for the process. 0 or 1: one unit a call.
    SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH = EnvInt(0)
    # Qwen-Image 2.1: the target attention's prefix and target steps on kernels
    # with a lazily moved softmax offset (multimodal_gen/qwen_image21_lazy_attention.py).
    # Not bit-identical to the running-max ring steps of tpu_splash_attn.py
    # (other rounding); False keeps those.
    SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX = EnvBool(True)
    # Qwen-Image 2.1 under Ulysses 8: one kernel exchanges q, k, v and the output
    # by remote DMA and attends with those same steps meanwhile
    # (multimodal_gen/qwen_image21_ulysses_attention.py). Its query blocks are
    # whole ranks' rows, so a few rows can round differently; False keeps the
    # all-to-alls and the two steps, as does
    # SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX=0.
    SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION = EnvBool(True)
    # MiniMax-H3: prompt token counts whose length-shaped programs every rank
    # compiles at startup (multimodal_gen/minimax_h3/text_warmup.py), e.g.
    # "24-64" or "36-47,64": one synthetic t2va warmup request a length (a
    # generated prompt of that many tokens, the synthetic-warmup canvas, the
    # stages before decoding, one denoise step), results dropped. Unset: off.
    SGLANG_TPU_OPT_H3_TEXT_WARMUP_LENGTHS = EnvStr(None)
    # Kimi-K3: run attention-residual aggregation for decode-sized batches as
    # one Pallas kernel (pending add + mix + out norm) instead of the torch
    # reference (see kimi_attn_residual.py and hooks/attn_residual.py). Not
    # bit-exact with it: the kernel scores in f32, the torch path in bf16.
    SGLANG_TPU_ENABLE_K3_ATTN_RES_KERNEL = EnvBool(False)
    # GLM-5.3-Flash: one fused Pallas kernel per mHC site instead of the torch
    # hc_pre / hc_post (see mhc.py and hooks/mhc.py).
    SGLANG_TPU_ENABLE_GLM5_NEXT_FUSED_MHC = EnvBool(False)
    # Drop Dynamo guards on nn.Module state (attributes, submodules, parameters)
    # for the decoder graph; input and global guards stay (see
    # decoder_compile_policy._guard_filter_options). Assumes module state is
    # fixed after warmup.
    SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER = EnvBool(False)
    # Serving-time decode and target-verify forwards of a dynamo-compiled
    # decoder run only Dynamo's differentiating guards (tensor shapes/dtypes
    # and every guard that failed during warmup) instead of the full guard set,
    # once warmup froze compilation with fail_on_recompile. Picks the same
    # precompiled graph; saves ~0.1-0.3 ms of host time per forward.
    SGLANG_TPU_DECODE_SKIP_GUARD_EVAL = EnvBool(False)
    # Compiled (dynamo + AOTAutograd) inference graphs whose input mutations
    # are plain data mutations (KV / recurrent state) use a lean AOTAutograd
    # runtime wrapper that copies all updated inputs back with one
    # torch._foreach_copy_ instead of torch's per-input epilogue
    # (aot_fast_runtime_wrapper.py). Same copies, so identical results.
    SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER = EnvBool(False)
    # torch_tpu split executables with a single partition (no graph-splitting
    # collectives) call their compiled executable directly instead of through
    # the split FX GraphModule's Python forward (aot_fast_runtime_wrapper.py).
    SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL = EnvBool(False)
    # 1: Dynamo installs nn.Module parameters / buffers as graph attributes
    # (install_free_tensors, narrowed to _parameters/_buffers); 2: every tensor
    # reached through an nn.Module (e.g. static-fp8 packed weights held as plain
    # attributes), still not globals / nonlocals / forward inputs. AOTAutograd
    # lifts them once instead of Dynamo's bytecode re-reading ~3000 attribute
    # chains per decode call (aot_fast_runtime_wrapper.py). A parameter object
    # replaced after compile is not noticed (in-place updates are).
    SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS = EnvInt(0)
    # TpuPagedTokenToKVPoolAllocator.alloc_decode: when no request crosses a
    # page boundary, out_cache_loc = last_loc + 1 without the full host formula.
    SGLANG_TPU_ALLOC_DECODE_FAST_PATH = EnvBool(False)
    # TpuPagedTokenToKVPoolAllocator: two-ended contiguous page allocation
    # (>=4-page allocs prefer contiguous runs from the low end; smaller allocs
    # and decode pop from the high end). False restores legacy front-pop.
    SGLANG_TPU_CONTIGUOUS_ALLOC = EnvBool(True)
    # Two-level one-shot Pallas all-reduce for single-token TP decode tensors
    # (twolevel_allreduce.py): host-local exchange, then cross-host. Applies
    # when TP spans the whole world; everything else keeps XLA's all-reduce.
    SGLANG_TPU_ENABLE_TWOLEVEL_ALLREDUCE = EnvBool(False)
    # That all-reduce: the most rows it takes; larger batches keep XLA's all-reduce.
    SGLANG_TPU_TWOLEVEL_ALLREDUCE_MAX_ROWS = EnvInt(1)
    # With the two-level all-reduce on: TP all-reduces of more rows than it takes,
    # up to this many, run the flat two-shot Pallas all-reduce
    # (kernels/twoshot_all_reduce.py: column reduce-scatter + all-gather by remote
    # DMA, f32 sums); 0 keeps XLA's. Payloads above 1 MiB per rank keep XLA's too.
    # Not bit-exact with XLA's all-reduce (sum order); the two-shot sum is correctly
    # rounded.
    SGLANG_TPU_TWOSHOT_ALLREDUCE_MAX_ROWS = EnvInt(0)
    # That all-reduce: the in-host phase waits only for the host's peers; the
    # cross-host barrier is checked just before the cross-host phase, so its
    # latency overlaps the in-host exchange (twolevel_allreduce._kernel). Same
    # sums. Only changes anything with more than one host.
    SGLANG_TPU_TWOLEVEL_ALLREDUCE_SPLIT_BARRIER = EnvBool(False)
    # That all-reduce: Kimi-K3's merged MoE reduce also applies the routed
    # latent RMSNorm in the kernel (one op instead of the reduce + two norm
    # fusions). The norm runs on the [1, H] row, which reproduces XLA's f32
    # summation order (bit-identical).
    SGLANG_TPU_TWOLEVEL_ALLREDUCE_FUSE_LATENT_NORM = EnvBool(True)
    # That all-reduce: the attention o_proj reduce of a Kimi-K3 attention-residual
    # layer also runs the MLP-side aggregation (kimi_attn_res_decode with the
    # pending add) in the same kernel. Same ops in the same order (exact).
    SGLANG_TPU_TWOLEVEL_ALLREDUCE_FUSE_ATTN_RES = EnvBool(True)
    # MoE router: one Pallas kernel for the biased sigmoid top-k at every batch
    # size (kernels/router_topk.py); False keeps the generic top-k.
    SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL = EnvBool(True)
    # GLM-5.3-Flash: target steps (the MTP verify, or decode without speculation)
    # as one Pallas call per device (glm_flash_megakernel/); other steps run the
    # model as usual. ..._MAX_LEN caps the request length the kernel takes
    # (default: the context length); ..._MAX_ROWS the rows (requests x draft
    # tokens) of one step; a larger step runs as several calls of at most
    # ..._CALL_ROWS rows each. With the context-parallel DSA, 16 rows is the largest
    # bucket that fits tpu7x's 64 MiB VMEM with 256-column dense tiles; steps with more
    # requests run on the model path (measured 2026-11-12).
    SGLANG_TPU_GLM_FLASH_MEGAKERNEL = EnvBool(False)
    SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_LEN = EnvInt(None)
    SGLANG_TPU_GLM_FLASH_MEGAKERNEL_MAX_ROWS = EnvInt(16)
    SGLANG_TPU_GLM_FLASH_MEGAKERNEL_CALL_ROWS = EnvInt(32)
    # Experimental: the kpool indexer's StreamIndex page table stays in HBM with
    # one row per sequence in SMEM, so a context past ~262k fits the 1 MiB SMEM.
    SGLANG_TPU_GLM_FLASH_PAGE_TABLE_HBM = EnvBool(False)
    # Pooled DSA indexer: keep each request's raw key|gate rows in a ring of pages per
    # request slot instead of one row per pool token; only the open pool is read back.
    SGLANG_TPU_DSA_KPOOL_RAW_RING = EnvBool(False)
    # Wire dtype for DCP LSE-weighted attention reduce-scatter ("bf16" or "fp32").
    # LSE all-gather and weighting always stay in fp32.
    SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE = EnvStr("bf16")
    # Pin each scheduler's main thread to one CPU of its rank's set and keep its
    # other threads off that physical core (hooks/cpu_pinning.py).
    SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING = EnvBool(False)
    # Kimi-K3: run decode steps and prefill chunks as one Pallas megakernel per step
    # (k3_megakernel); the kernel owns the weights, so this replaces sglang's path.
    SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL = EnvBool(False)
    # Kimi-K3 megakernel numeric relaxations (comma list, see k3_megakernel/config.py Relax);
    # empty = none: BF16 weights and f32 reduction wires (the default kernel options still
    # reorder some f32 sums). Each relaxation must pass the GSM8K / GPQA gates before use.
    SGLANG_TPU_OPT_K3_MEGAKERNEL_RELAX = EnvTuple(())
    # Kimi-K3 megakernel StackKernel options, "key=value;..." (values as Python literals, e.g.
    # "moe_ring=6;wire_relax=bf16_transport"); empty = the kernel defaults. Serving accepts only
    # k3_megakernel/ops.py SERVING_KERNEL_OPTIONS. wire_relax adds the wire relaxations
    # (bf16_transport, host_bf16, oproj_flat) without touching the weight layout.
    SGLANG_TPU_K3_MEGAKERNEL_KERNEL_OPTS = EnvStr("")
    # Kimi-K3 megakernel prefill kernel: "auto" (rows blocks when --chunked-prefill-size is a
    # multiple of the block, else one stack pass per token), "rows" or "loop".
    SGLANG_TPU_K3_MEGAKERNEL_PREFILL = EnvStr("auto")
    # Tokens per rows-mode prefill block, a multiple of 8. Each block streams every layer's
    # weights once, so a larger block amortizes that over more tokens; VMEM bounds it (93L TP32
    # fits 32, 13L TP8 fits 16). 8 is the previous behaviour.
    SGLANG_TPU_K3_MEGAKERNEL_PREFILL_BLOCK = EnvInt(8)
    # Kimi-K3 megakernel verify kernel (speculative serving): "rows" or "loop" (one stack pass per
    # row, bit-identical to decode steps; parity checks).
    SGLANG_TPU_K3_MEGAKERNEL_VERIFY = EnvStr("rows")
    # Kimi-K3 megakernel expert loading: reader processes per rank, and ranks of a host that may
    # hold their expert set in host memory at once (lower it when host RAM peaks during load).
    SGLANG_TPU_K3_MEGAKERNEL_EXPERT_LOAD_PROCS = EnvInt(8)
    SGLANG_TPU_K3_MEGAKERNEL_EXPERT_LOAD_SLOTS = EnvInt(4)
    # "layer": copy each MoE layer's experts into a preallocated device array (host peak ~2 layers
    # per rank); "whole": build the rank's whole expert set in host memory, upload once.
    SGLANG_TPU_K3_MEGAKERNEL_EXPERT_UPLOAD = EnvStr("layer")
    # Dev only: with the megakernel on, keep sglang's decoder layers (and its prefill path) for
    # A/B comparisons; the default lets the kernel own the decoder weights.
    SGLANG_TPU_K3_MEGAKERNEL_KEEP_SGLANG_WEIGHTS = EnvBool(False)

    # Host padding is unconditional; this routes speculative batches to the
    # experimental spec worker, which keeps their metadata on the host as well.
    SGLANG_TPU_HOST_PADDING_NO_D2H = EnvBool(True)
    # Extend positions from the scheduler's host length lists; reading back the uploaded lengths
    # waits for the forward in flight and serializes the overlap scheduler (attention DP).
    SGLANG_TPU_HOST_EXTEND_POSITIONS = EnvBool(False)
    # HiCache load-back keeps the allocator's host-built device indices instead of uploading and reading them back
    # (that read waits for the forward in flight). Same index values.
    SGLANG_TPU_HICACHE_HOST_LOAD_INDICES = EnvBool(False)

    # Speculative decoding
    # Route DFLASH/DSPARK to sglang_tpu.experimental.TpuBlockSpecWorker and MTP
    # and EAGLE3 to TpuChainSpecWorker; SGLANG_TPU_HOST_PADDING_NO_D2H also does.
    SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER = EnvBool(True)
    # Every N verify steps, TP ranks compare a digest of their committed tokens and
    # raise on mismatch: hash_uniforms replaces the accept broadcast. 0 disables.
    # Steps, not seconds, so every rank joins the same all-gather; ~1 min at bs 1.
    SGLANG_TPU_SPEC_RANK_CHECK_INTERVAL = EnvInt(8192)
    # TpuBlockSpecWorker's candidate acceptance by block verification (Sun et al.
    # 2024, Algorithm 2) instead of token-wise rejection; lossless either way.
    SGLANG_TPU_SPEC_BLOCK_VERIFICATION = EnvBool(False)
    # TpuChainSpecWorker draft steps by running requests, "R:K,..." (from R running
    # draft K; e.g. "1:7,5:3"); launch speculative_num_steps = largest K. Unset: fixed.
    SGLANG_TPU_SPEC_STEPS_BY_RUNNING = EnvStr(None)
    # SGLANG_SIMULATE_ACC_LEN per draft-step count of that schedule, "K:AL,...".
    SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS = EnvStr(None)
    # TpuChainSpecWorker under --speculative-adaptive: steps without drafts at batch
    # buckets >= this skip commit's draft forward (and its draft KV write and carry
    # update); 0 never skips. Such a step then runs only the target forward, as plain
    # decode does. A request that drafts again after skipped steps (its batch shrank
    # into a drafting bucket) drafts from a stale carry over a draft KV with a hole
    # at the skipped positions: verification stays lossless, acceptance drops.
    SGLANG_TPU_CHAIN_SPEC_SKIP_COMMIT_MIN_BS = EnvInt(0)
    # Chain spec worker: log per-position draft acceptance every this many verify
    # steps (accept_hist.py; host-side counts, no device sync). 0 = off.
    SGLANG_TPU_SPEC_ACCEPT_HIST_INTERVAL = EnvInt(0)
    # Attention DP with a replicated LM head: greedy draft tokens come from a
    # vocab-sharded head argmax across the DP ranks (dp_greedy_argmax.py).
    SGLANG_TPU_DP_GREEDY_LM_HEAD = EnvBool(False)
    # TpuChainSpecWorker (MTP, EAGLE3) serves request features in its shared verify
    # and prefill sampling, at the batch bucket through warmed programs: logit_bias,
    # frequency/presence/repetition penalties (penalizer state on the host),
    # grammar masks (structured output, tool_choice) and output logprobs with
    # top_logprobs. Off: those requests are refused, as before; startup warms
    # nothing extra.
    SGLANG_TPU_SPEC_REQUEST_FEATURES = EnvBool(False)
    # PD on the experimental spec worker: the prefill ships the target's draft-input
    # hidden states (pd_hidden_pool.py) and the decode builds the draft KV and carry,
    # instead of the prefill running the draft over the prompt.
    SGLANG_TPU_PD_DECODE_DRAFT_PREFILL = EnvBool(False)
    # DFLASH draft linears, including the DFlash2 conv kernel projections, as fp8
    # weight-only (fp8_weight_linear.py) for decode-sized calls; prefill-sized calls
    # keep the bf16 weights. Changes the draft's proposals, not verification.
    SGLANG_TPU_DFLASH_FP8_DRAFT = EnvBool(False)
    # A DFlash draft whose layers all use a sliding window keeps its KV in a
    # per-request ring instead of one slot per target token.
    SGLANG_TPU_DFLASH_DRAFT_KV_RING = EnvBool(False)
    # DFLASH under decode context parallelism (pallas_tpu_mla_sparse, the
    # experimental spec worker): target verify runs on the sparse MLA DCP
    # path, and the draft runs without DCP over an unsharded KV pool. Off
    # refuses the combination at startup.
    SGLANG_TPU_DCP_SPEC_VERIFY = EnvBool(False)
    # pallas_tpu_mla_sparse under decode context parallelism: shard the DSA
    # index keys like the latents (each rank stores the keys of the positions
    # it owns) instead of replicating them on every DCP rank.
    SGLANG_TPU_DCP_SHARDED_INDEX = EnvBool(True)
    # Upstream only shards draft KV for ROCm for unclear reason, so we're
    # conservative here and introduce an env flag so each model can A/B test
    # easily. Default enable DCP sharding on draft model (DSA NEXTN).
    SGLANG_TPU_DCP_SHARD_DRAFT = EnvBool(True)
    # Multiplier applied to max_running_requests * sliding_window when sizing the
    # compact SWA draft KV pool on TpuUnifiedSWAKVPool under hierarchical cache.
    SGLANG_TPU_SPEC_DRAFT_SWA_WINDOW_MULTIPLIER = EnvFloat(4.0)

    # Muse Spark: whole-decoder Pallas megakernel for decode and DFlash target-verify
    # steps, with fp8 dense weight copies and an fp8 weight-only LM head.
    SGLANG_TPU_MUSE_MEGAKERNEL = EnvBool(False)
    # Muse NVFP4: keep the BF16 experts of the first and last layers BF16, on fused-RS
    # or gmm_v2. By default they are quantized to FP8 on host at load, as are all
    # experts of a BF16 checkpoint. The Muse megakernel reads only fp4 or fp8 experts,
    # so it cannot be combined with this.
    SGLANG_TPU_ENABLE_MUSE_BF16_FIRST_LAST_LAYER_EXPERTS = EnvBool(False)
    # Fused KV pool stores a rank's heads side by side in one 128-lane row when they
    # fit exactly (e.g. 2 x head_dim 64): half the bytes of a zero-padded row per head.
    SGLANG_TPU_KV_PACK_HEADS = EnvBool(False)
    # Allocates RPA v3 MHA KV as [num_blocks, layer_num, page_size, ...],
    # so all layers for a page form one row for single-DMA Raiden P/D transfers.
    # Both P/D servers must agree; tpu_platform refuses the configurations that
    # read layer by layer.
    SGLANG_TPU_USE_BLOCK_MAJOR_KV = EnvBool(False)
    # Vision encoder flash attention: q tile (0 = the kernel's default blocks).
    # The kernel keeps a single k step (block_k = kv_len, softmax over the whole
    # row); 256 is bit-exact with the default tile on tpu7x, 512+ differ at bf16
    # rounding level. Applied only while kv_len <=
    # SGLANG_TPU_VISION_FLASH_BLOCK_Q_MAX_SEQ: a 256-row q tile at the 8K-16K
    # image buckets halted the TPU during warmup.
    SGLANG_TPU_VISION_FLASH_BLOCK_Q = EnvInt(0)
    SGLANG_TPU_VISION_FLASH_BLOCK_Q_MAX_SEQ = EnvInt(4096)
    # Vision encoder flash attention: compute only the key chunks whose segments
    # meet each query block (band-skip kernel). Byte-identical to the dense
    # kernel at the shapes it covers (kv_len 3072-12288 at a 256-row q tile,
    # 16384 at the default 128); other shapes keep the dense kernel.
    SGLANG_TPU_VISION_FLASH_BAND_SKIP = EnvBool(False)

    # Largest decode batch (tokens) that `--moe-runner-backend pallas_tpu_fused_decode`
    # runs with the fused MoE decode kernel (`sglang_tpu/moe/pallas/fused_moe_decode`);
    # larger batches use gmm_v2.
    SGLANG_TPU_FUSED_MOE_DECODE_MAX_TOKENS = EnvInt(256)

    # DSA indexer, decode-sized batches: quantize and store the index keys with
    # one Pallas kernel (attention/pallas/dsa_key_store.py, same bytes as the
    # XLA path); False keeps the XLA whole-row scatter for every batch.
    SGLANG_TPU_DSA_PALLAS_KEY_STORE = EnvBool(True)
    # SparseCore top-k (dsv4/sparsecore_topk.py): when every row's valid prefix fits
    # one slice, run a single pass over the narrowest 4096-wide bucket instead of the
    # partitioned top-k; long-context pools pad rows to the max context. Selects the
    # same set of indices, but their order (and so the sparse-MLA summation order
    # downstream) can differ from the partitioned path.
    SGLANG_TPU_SCTOPK_SHORT_ROWS = EnvBool(True)
    # SparseCore top-k: rows longer than one slice scan the narrowest long-row
    # bucket that holds the longest row, not the full padded width. Same selection.
    SGLANG_TPU_SCTOPK_LONG_ROWS = EnvBool(True)
    # Expert-TP fused-RS as a two-level reduce-scatter: the two cores of a chip add their
    # partials on-chip, then send one chip sum per row to another chip's owner, halving
    # off-chip bytes (one extra bf16 rounding).
    SGLANG_TPU_ENABLE_FUSED_RS_ETP_TWOLEVEL = EnvBool(False)
    # SparseCore top-k: bound the k-th largest from below by the k-th largest of
    # the 16-key block maxima, copy each slice's keys above it (and their columns)
    # aside, and run the radix select and the emit on those. Same indices in the
    # same order. Partitioned rows only. Off by default.
    SGLANG_TPU_SCTOPK_COMPACT = EnvBool(False)
    # DSA indexer: hand the score table to the partitioned SparseCore top-k as the
    # flat words the scoring kernel wrote ([T, lanes / 128, 128] i32), not as a 2-D
    # [T, lanes] view that costs three layout conversions of the table. Same kernel,
    # same rows in the same order. Off by default.
    SGLANG_TPU_SCTOPK_FLAT_SCORES = EnvBool(False)
    # DSA indexer, EXTEND batches with rows past one SparseCore slice (32K keys),
    # with SGLANG_TPU_SCTOPK_FLAT_SCORES: score the rows in chunks of this many
    # tokens and run each chunk's SparseCore top-k under the next chunk's scoring.
    # Same rows in the same order. 0 = off.
    SGLANG_TPU_DSA_INDEX_TOPK_CHUNK_TOKENS = EnvInt(0)
    # DSA indexer: KV pages per block of the StreamIndex mixed (extend) pass. The
    # kernel's per-block cost (page DMAs, strided score-row writes) dominates at the
    # default 2; 16 measured 4.20 -> 2.11 ms per layer at 2,048 tokens on 90K. Same
    # scores. 0 = default.
    SGLANG_TPU_DSA_INDEX_MIXED_KV_PAGES = EnvInt(0)
    # DSA indexer: queries per block of the StreamIndex mixed (extend) pass; each
    # (query block, KV block) step pays its page DMAs and matmul fill and drain
    # once, so 256 halves those for 256-token chunks. Same scores. 0 = default (128).
    SGLANG_TPU_DSA_INDEX_MIXED_QUERIES = EnvInt(0)
    # DSA indexer: the StreamIndex mixed pass reads the keys' scale bytes into
    # lanes with a one-row FP8 matmul, not a transpose; the transpose's result pops
    # share the MXU's pop slots, so it and every scale multiply and score store
    # behind it ran after the block's last matmul. Same scores.
    SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES = EnvBool(False)
    # DSA indexer, long-row chunks on the compact SparseCore top-k: the scoring
    # kernel also writes lane-wise maxima of every 16 score rows, so the top-k's
    # candidate bound skips its own max pass over the scores. Same rows.
    SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA = EnvBool(False)
    # DSA indexer: rope the query and key and FP8-quantize the query in one Pallas
    # kernel (attention/pallas/dsa_index_query.py) instead of the torch rope and the
    # top-k op's XLA quantize. Same bits.
    SGLANG_TPU_DSA_INDEX_QUERY_PREP = EnvBool(False)

    # Raiden PD disaggregation
    # Base control port. Each local rank reserves consecutive control/data
    # ports for full KV, SWA KV, and recurrent state.
    SGLANG_RAIDEN_KV_PORT = EnvInt(31000)
    # TCP connections per rank pair for raiden KV reads and resharding pushes,
    # not the pipeline path. Set the same value on prefill and decode. More can
    # raise throughput but opens more connections, and above 4 is unlikely to
    # help much. Benchmark first; in a large prefill-decode mesh, consider 1 or 2.
    SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM = EnvInt(4)
    # Threads pushing resharded KV off the listener thread.
    SGLANG_RAIDEN_PUSH_WORKERS = EnvInt(1)

    # Host staging budget per node, split across local ranks.
    SGLANG_RAIDEN_HOST_POOL_GB = EnvFloat(64.0)
    # Host layer buffers across full-attention and SWA engines, split by layer
    # count with at least one each. 0 keeps full mirrors.
    # More buffers, or 0, make each slot larger. Raise SGLANG_RAIDEN_HOST_POOL_GB
    # with it to keep the slot count and concurrent transfers.
    SGLANG_TPU_RAIDEN_STAGING_LAYERS = EnvInt(8)
    # Maximum pages per request. 0 derives the limit from the context/window.
    SGLANG_RAIDEN_MAX_BLOCKS = EnvInt(0)
    SGLANG_RAIDEN_SWA_MAX_BLOCKS = EnvInt(0)
    # Context length fallback when --context-length is unset.
    SGLANG_RAIDEN_MAX_MODEL_LEN = EnvInt(8192)
    # Pinned-host budget for retraction backup. 0 keeps the row-copy path.
    SGLANG_RAIDEN_RETRACT_HOST_GB = EnvFloat(0.0)

    # Raiden: a DP or TP decode receives KV from a pipeline-parallel prefill;
    # on both engines, a tensor-parallel prefill feeds an attention-DP decode.
    SGLANG_RAIDEN_PIPELINE_TRANSFER = EnvBool(False)
    # Raiden: stage each transfer (and reshard plan) in its own host-pool pages
    # instead of fixed max-length slots; asymmetric attention TP needs it.
    SGLANG_RAIDEN_DYNAMIC_HOST_STAGING = EnvBoolWithAlias(
        True, deprecated_name="TPU_RAIDEN_DYNAMIC_HOST_STAGING"
    )
    # Raiden: a decode starts a room's next read as soon as the prefill
    # announces it; 0 starts reads only on the next scheduler poll.
    SGLANG_RAIDEN_LISTENER_START_READ = EnvBool(True)
    # Raiden: seconds between the decode listener's sweeps, which settle reads
    # and start queued chunks while the scheduler is not draining. Must be
    # > 0 and below SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.
    SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S = EnvFloat(1.0)
    # Raiden: deadline of each KV chunk transfer, not of the whole request; the
    # closing read counts as a chunk, and a non-chunked transfer is one chunk.
    # Counted from registration on the prefill and from start_read on the
    # decode. Set the same on both.
    SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S = EnvFloatWithAlias(
        60.0, deprecated_name="SGLANG_RAIDEN_TIMEOUT_S"
    )
    # Pipeline prefill: move pages final before the prefill ends (cached prefix,
    # finished chunks) as early transfers of at least PART_PAGES pages each.
    SGLANG_RAIDEN_PIPELINE_EARLY_PARTS = EnvBool(False)
    SGLANG_RAIDEN_PIPELINE_PART_PAGES = EnvInt(16)
    # Pipeline prefill: each group of STAGE_GROUP consecutive stages moves its
    # layers once its forwards of the final chunk complete, before sampling.
    SGLANG_RAIDEN_PIPELINE_STAGE_PARTS = EnvBool(False)
    SGLANG_RAIDEN_PIPELINE_STAGE_GROUP = EnvInt(1)
    # Decode: threads coordinating pipeline transfers, one client each.
    SGLANG_RAIDEN_PIPELINE_COORD_WORKERS = EnvInt(1)
    # Pipeline prefill: each stage registers its share of the closing transfer
    # at the final chunk's launch, the last stage once its tokens are copied.
    SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE = EnvBool(False)

    # Pipeline parallelism: hand activations between stages point to point
    # (isend/irecv, pp_buffered.py) instead of the lockstep collective-permute wave.
    SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF = EnvBool(False)
    # Buffered hand-off: forwards a stage may queue for sending before it blocks.
    SGLANG_TPU_PP_BUFFERED_SEND_DEPTH = EnvInt(2)
    # Buffered hand-off: per padded row count, the tile order the activation
    # travels in ("8192:col,*:row"; empty = the plain wire); see pp_wire.py.
    SGLANG_TPU_PP_WIRE_TILES = EnvStr("")

    # raiden KV-offload backend
    # Seconds a raiden DMA may stay pending, from each blocking wait or, when
    # polled, from issue. Past it the scheduler exits with TimeoutError, so keep
    # it far above a healthy transfer.
    SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S = EnvFloat(60.0)

    # HiCache write_back on raiden (see hicache_write_back_copy_ahead.py): tokens
    # of the next eviction victims kept copied to host. Unset: four chunked-prefill
    # chunks. 0: evictions back up their victims synchronously, as upstream does.
    SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS = EnvInt(None)
    # Separate copy-ahead token budget for the SWA eviction order under write_back
    # (independent of the Full leaf window when set). Unset: 131072 on the unified
    # KV pool, else 1/4 of SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.
    SGLANG_TPU_HICACHE_WRITE_BACK_SWA_COPY_AHEAD_TOKENS = EnvInt(None)
    # Back off TP async HiCache ready-count reduces to once every N steps
    # after a quiet (0, 0) reduce (0/1 polls every step; ignored in buffer_only).
    SGLANG_HICACHE_QUIET_SYNC_EVERY = EnvInt(0)

    # Multi-host node normalization (node_normalization.py)
    # Discovery store port; unset uses the --dist-init-addr port plus one.
    SGLANG_TPU_TOPOLOGY_BOOTSTRAP_PORT = EnvInt(None)

    # Pipeline-parallel prefill chunking
    SGLANG_TPU_PP_DYNAMIC_CHUNKS = EnvBool(True)
    SGLANG_TPU_PP_CHUNK_SLACK = EnvFloat(0.1)
    # Divisor multiplier for the per-step prefill share while the pending work is under
    # one full step per stage; 1 spreads it over one step per stage, 2 over two.
    SGLANG_TPU_PP_CHUNK_SPREAD = EnvFloat(2.0)
    # A fixed step target in ms, raised to the prefix-free top-bucket step when
    # that is slower; unset sizes it from the top bucket plus the slack. A fixed
    # target also makes the quarter-step chunk floor count the tokens already in
    # the step.
    SGLANG_TPU_PP_CHUNK_TARGET_MS = EnvFloat(None)

    # Compilation, kernels, sampling and profiling
    SGLANG_TPU_CHECK_RECOMPILATION = EnvBool(False)
    # Also attribute eager compiles to sglang source lines. ~9 us per eager op.
    SGLANG_TPU_CHECK_RECOMPILATION_SITES = EnvBool(False)
    # Also check at named points inside a step (recompilation_point), so a compile
    # is attributed to the stretch of code it ran in, not to the next forward.
    # Debugging only: a point that sees a new miss synchronizes the device.
    SGLANG_TPU_CHECK_RECOMPILATION_POINTS = EnvBool(False)
    SGLANG_TPU_ALLOW_SPEC_RECOMPILE = EnvBool(False)
    # Serve input (prompt) logprobs on the compiled backend. Opt-in because it
    # is not free for anyone else: the compiled extend must return every prefill
    # row (CaptureHiddenMode.FULL), and capture_hidden_mode is part of the
    # graph's guard, so the mode is a property of the warmed variant rather than
    # of the request. Off keeps the extend graph and the serving path exactly as
    # they are today, and a request asking for prompt logprobs is rejected.
    SGLANG_TPU_ENABLE_PROMPT_LOGPROB = EnvBool(False)
    # Cut the eager input-logprob chunks of a forward holding one request at every
    # multiple of this many rows from the request's first row (hooks/logprob_grid.py),
    # so a prefill chunk larger than the grid hands the epilogue the same row sets as
    # grid-sized chunks. 0 registers no hook.
    SGLANG_TPU_LOGPROB_GRID_ROWS = EnvInt(0)
    # True on-policy RL: serve with the batch-invariant kernels (rl/true_on_policy/hooks.py).
    SGLANG_TPU_ENABLE_TRUE_ON_POLICY = EnvBool(False)
    # Put each request's logit row on ForwardBatch.logit_rows before every plain
    # EXTEND forward (compilation/logit_rows.py), for models that run their last
    # layer on those rows only. Off leaves the field None.
    SGLANG_TPU_FOUR_STAGE_LOGIT_ROWS = EnvBool(False)
    # Preserve FP32 expert scales and apply GMM partial scales in FP32.
    SGLANG_TPU_FP8_MOE_FP32_SCALES = EnvBool(False)
    # Load-time block -> channelwise FP8 MoE requant: per-chunk scratch is free HBM
    # divided by this, within [256 MiB, 2 GiB]; larger = smaller chunks, slower load.
    SGLANG_TPU_FP8_MOE_REQUANT_FREE_DIVISOR = EnvInt(4)
    # Store INT4 MoE group scales as f32 instead of bf16 (66 MB per layer per
    # device on Kimi-K2.6). vmem-fp8 always uses f32.
    SGLANG_TPU_INT4_MOE_FP32_SCALES = EnvBool(False)
    # Store NVFP4 MoE group scales as f32 instead of bf16 on the non-fused-RS
    # gmm_v2 path (e.g. PP with TP=1) so gmm_v2 uses Mosaic 32-bit zero-stride
    # scale loads instead of VPU broadcast expansion.
    SGLANG_TPU_NVFP4_MOE_FP32_SCALES = EnvBool(False)
    SGLANG_TPU_FP8_MOE_COMPACT_SCALES = EnvBool(False)
    SGLANG_TPU_FP8_MOE_COMPACT_W1_SCALES = EnvBool(False)
    SGLANG_TPU_FP8_MOE_COMPACT_W2_SCALES = EnvBool(False)
    # Reuse uploaded attention metadata across forwards; applies to all TPU batches.
    SGLANG_TPU_ENABLE_ATTN_METADATA_CACHE = EnvBool(True)
    # Read extend query lengths from a complete host mirror instead of the device.
    SGLANG_TPU_ENABLE_HOST_QUERY_LENS = EnvBool(True)
    # Opt-in runtime KV-tile promotion for compatible prefill backends.
    # Backends snapshot this flag at initialization; tile hints are tensor inputs.
    SGLANG_TPU_WORKLOAD_AWARE_KV_TILES = EnvBool(False)
    SGLANG_TPU_EAGER_MODE = EnvStr("DEFER_NEVER")
    # Physical TPU v7 TP8 measurements favor distributed TopK from batch 64.
    # Deployments can override this cutoff after measuring their topology.
    SGLANG_TPU_DISTRIBUTED_TOP_K_MIN_BATCH_SIZE = EnvInt(64)
    # Filter top-k/top-p/min-p with the sort-free binary-search cutoff instead
    # of the full-vocabulary torch sort. Disable to A/B the sampled
    # distribution against the reference path.
    SGLANG_TPU_ENABLE_BSEARCH_SAMPLING = EnvBool(True)
    # Vision-encoder precompile ladder. Unset uses the computed square-grid
    # ladder (Kimi-K3 with vision splash attention defaults to a ladder up to
    # 66564); set-but-empty disables precompile entirely.
    SGLANG_TPU_VIT_PRECOMPILE_SIZES = EnvTuple(tuple())
    SGLANG_TPU_VIT_MAX_PRECOMPILE_PATCHES = EnvInt(4900)
    # Override the computed ladder's rung count, trading compiles against
    # padding waste. Unset leaves each encoder on the count it picked.
    SGLANG_TPU_VIT_NUM_PRECOMPILE_BUCKETS = EnvInt(None)
    # Text-only serving of a VL decoder: warm only the token-id ("text_ids") EXTEND graphs, not
    # the input_embeds ones. Each variant is a separate large graph (Kimi-K3.1 93L TP32: about
    # 100 GB of host RAM per host to compile them). Compilation is frozen after warmup, so
    # scheduler intake rejects multimodal requests with a 400 (sglang_tpu/patches.py).
    SGLANG_TPU_VL_TEXT_ONLY_EXTEND = EnvBool(False)
    # Prefill context parallelism mode (TpuSRTPlatform.pcp_ring_enabled): "gather" replicates the
    # KV pool on every CP rank; "ring" page-stripes it like decode context
    # parallelism and prefills through the fused ring kernel (needs
    # --dcp-size == --attn-cp-size; validation sets an unset --dcp-size).
    SGLANG_TPU_PCP_MODE = EnvStr("gather")
    # MoE: offload the gather in permute and unpermute to SparseCore.
    SGLANG_TPU_FUSED_MOE_SC_GATHER = EnvBool(True)
    # MoE: gather on the TensorCore below this many routed rows (tokens x topk);
    # 0 = SparseCore always. Measured crossover is 1024 (Kimi, R1, Qwen3-480B).
    SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS = EnvInt(0)
    # MoE under EP, off the dense permute, with the SparseCore gather and combine:
    # route on local expert ids (counting sort) and gather only this rank's rows.
    SGLANG_TPU_FUSED_MOE_EP_COUNTING_ROUTE = EnvBool(True)
    # EP counting route, combine: when a rank owns at least this many routed rows
    # per token under uniform routing (topk * local / global experts), each
    # SparseCore subcore accumulates its token blocks' owned rows in VMEM and
    # writes bf16 itself (sparse_core.owned_gather_reduce) instead of
    # ragged_gather_reduce_v2's per-row f32 scatter, validity sort and TensorCore
    # mask + cast. Same bits. It writes every output row (fixed ~0.25 ms at 8192 x
    # 6144) for 0.020 vs 0.031 ms per 1K owned rows, so it pays from about one row
    # per token: GLM LoopLM top-8 EP4 / EP8 -0.11 / -0.02 ms per combine, EP16
    # (0.5) +0.06. A large value turns it off.
    SGLANG_TPU_FUSED_MOE_EP_OWNED_COMBINE_MIN_ROWS_PER_TOKEN = EnvFloat(1.0)
    # EP counting route with SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH: pre-quantize
    # (fp8 ragged row gather of the owned rows) when a rank owns at least this many
    # routed rows per token under uniform routing (topk * local / global experts).
    # The prequant pass is per token, the fp8 gather saves per owned row. GLM LoopLM
    # top-8 at 8192 tokens: EP2 / EP4 (8 / 2 rows per token) -0.37 / -0.10 ms per
    # layer, EP8 (1) neutral, EP16 (0.5) +0.03 ms; 2.0 takes EP <= 4.
    SGLANG_TPU_FUSED_MOE_EP_PREQUANT_MIN_ROWS_PER_TOKEN = EnvFloat(2.0)
    # MoE on the SparseCore gather with fp8 experts (per-channel or 512-multiple block
    # scales): quantize the activations once per token (gmm_v2.prequantize_lhs_fp8, the
    # GMM's own quantizer) and gather the fp8 rows by pure DMA (sparse_core.row_gather)
    # instead of gathering bf16 rows and quantizing every routed row in GMM1. Same bits.
    # Measured only at GLM LoopLM TP16 shapes (256 experts x 6144 x 256 per rank), so
    # off by default; the glm_loop TP16 recipe turns it on.
    SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH = EnvBool(False)
    # MoE: use onehot dense matmul for small permute and unpermute/combine
    # paths instead of gather. When set to 0, this is disabled. When set
    # to a positive integer, the permute is dense below this many tokens per
    # rank and the combine below this many routed rows (tokens x topk).
    # Suggest to start with 1024 or 2048 and tune from there. Below it,
    # batches of up to 2048 routed rows also take the sort-free dense rank
    # route, and one-token batches the route-meta kernel.
    SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD = EnvInt(0)
    # MoE, multi-token dense route with the one-hot combine and fp8 experts: GMM1
    # DMA-gathers its rows from the pre-quantized tokens and GMM2 adds its weighted rows
    # into an f32 per-token accumulator (gmm_v2 lhs_gather_rows / combine_rows), in
    # place of the one-hot permute and combine matmuls. Same expert outputs; the f32
    # sum over a token's slots runs in slot order. Off by default.
    SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_IN_GMM = EnvBool(False)
    # MoE dense route inside gmm_v2: build its routing tables from [tokens, local
    # experts] tables (one [rows, tokens] compare) in place of the rank route's
    # [rows, rows] compares. Same tables on the owned rows. Off by default.
    SGLANG_TPU_FUSED_MOE_DENSE_ROUTE_TOKEN_TABLES = EnvBool(False)
    # MoE: largest routed-row count (tokens x topk) for the sort-free rank route. Its
    # [rows, rows] compares grow quadratically (4 MiB of bools each at 2048 rows). On
    # tpu7x under EP it beat the sort route at every measured shape up to 2048 rows
    # (Kimi-K3, Qwen3-Coder, Qwen3.5) and by only ~10 us at 4096.
    SGLANG_TPU_FUSED_MOE_RANK_ROUTE_MAX_ROWS = EnvInt(2048)
    # MoE: where the permute is dense and the combine is the SparseCore gather
    # (threshold / topk <= tokens < threshold), permute with the gather too.
    # Set at startup by SGLANG_TPU_K3_STATIC_FP8 moe_front or latent_up: there a
    # one-hot permute feeding the SparseCore combine gave wrong tokens.
    SGLANG_TPU_FORCE_MOE_GATHER_PERMUTE_WITH_SC_COMBINE = EnvBool(False)
    # Turn off EP-local expert reads (models that opt in read only their EP
    # rank's routed experts with --weight-loader-disable-mmap or Run:AI).
    SGLANG_TPU_DISABLE_EP_LOCAL_EXPERT_READS = EnvBool(False)
    # xprof scope per task. Values <= 0 trace all chips or SparseCores.
    SGLANG_TPU_PROFILE_NUM_CHIPS = EnvInt(1)
    SGLANG_TPU_PROFILE_NUM_SPARSE_CORES = EnvInt(1)
    # xprof python tracer. Off by default: it dominates host busy time.
    SGLANG_TPU_PROFILE_PYTHON_TRACER = EnvBool(False)
    # Read the RPA KV cache in the SEQ_ALONG_LANE layout (token index on the
    # lane axis) instead of the token-major fused one. num_kv_heads*2 is
    # unpadded there, so at one KV head per rank and fp8 KV it is 256 bytes per
    # token against 512, which is what lets long context and large batches fit.
    # Opt-in: it changes the KV pool's buffer shape.
    SGLANG_TPU_USE_SEQ_ALONG_LANE_KV = EnvBool(False)
    # Pin the RPA prefill/MIXED k-block instead of deriving it from the VMEM
    # budget. Escape hatch for a shape or a chip where that derivation is
    # wrong: too large and the kernel fails to allocate at startup, too small
    # and the step runs more blocks than it needs. Rounded up to a page
    # multiple. Unset (None) means the wrapper's own search decides.
    SGLANG_TPU_FORCE_RPA_PREFILL_BKV = EnvInt(None)
    # RPA v3: sum the softmax row on the MXU through a ones column in V's last
    # padding lane instead of on the vector ALU. Only applies when head_dim is
    # not a multiple of 128 (e.g. 64).
    SGLANG_TPU_ENABLE_RPA_PAD_LANE_ROWSUM = EnvBool(False)
    # Hack to workaround libtpu bug in 0.0.46 and 0.0.47 causing performance
    # regression in fused MoE with reduce scatter.
    # TODO: Remove once the issue gets resolved in libtpu version > 0.0.47
    # (likely 0.0.48).
    SGLANG_TPU_LIBTPU_WORKAROUND_FOR_ONLINE_QUANT_SCALE = EnvBool(True)
    # Share one page pool between full-attention and sliding-window KV on TPU
    # (equivalent to --enable-unified-memory; see unified_kv_pool.py).
    SGLANG_TPU_UNIFIED_KV_POOL = EnvBool(False)
    # Cap SWA resident host usage at this share of the TPU unified HiCache host
    # arena and reclaim Full KV before SWA below the cap (<= 0 disables the
    # policy and restores request-order reclaim; >= 1 disables the cap while
    # keeping Full-first reclaim). Unset, the share keeps the device's
    # window-to-full token ratio r (--swa-full-tokens-ratio), as the split
    # native host pools do: g * r / (1 + g * r) for g SWA groups. A host hit
    # needs the window at its match point, so a smaller share caps reuse.
    SGLANG_TPU_UNIFIED_HICACHE_SWA_SHARE = EnvFloat(None)

    # Sampling
    # Keep the repetition-penalty state padded to the power-of-two logits row
    # bucket and run the scaling penalty and greedy argmax on the padded logits
    # (sampling/padded_logits.py). Same per-row ops, so the same tokens. Opt-in:
    # speculative decoding expands the penalties per request.
    SGLANG_TPU_PADDED_LOGITS_SAMPLING = EnvBool(False)
    # Attention DP: after each warmup forward, run the eager sampler on its logits at
    # every live row count (the host-padding warmup is off under attention DP). Opt-in.
    SGLANG_TPU_DP_ATTN_SAMPLING_WARMUP = EnvBool(False)
    # Shared compilation (--use-spmd-compile): a trace-cost profile JSON that
    # assigns each shared graph to the least-loaded rank (shared_compile_cost.py).
    # Empty: round-robin owners.
    SGLANG_TPU_SHARED_COMPILE_COST_PROFILE = EnvStr("")
    # Use the decode's DRAM as the KV offload tier below the prefill's own RAM,
    # one switch on both roles: the prefill pushes cold cached branches into
    # the decode's host pool and recalls them when they return. Settings the
    # offload does not support are refused at startup
    # (disaggregation/decode_dram_offload/startup_validation.py).
    SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM = EnvBool(False)
    # Muse expert layout for the megakernel: tp | ep | auto
    # (auto: ep when the server's EP size > 1). muse_megakernel/common/moe_mode.py.
    SGLANG_TPU_MUSE_MOE_MODE = EnvStr("auto")
    # Largest megakernel step in rows (running requests x verify tokens, padded to the
    # TP size); larger steps run the native decoder. Steps above 32 rows run the
    # megakernel's row-tiled program (ops.BASE_STEP_MAX_ROWS) and pad to 16 rows.
    SGLANG_TPU_MUSE_MK_MAX_ROWS = EnvInt(32)
    # Muse megakernel: stack the NVFP4 expert slabs of this many consecutive layers into one
    # operand per slab (0 = one operand per layer); the layer params become views into it.
    # 15 measured 3-4% faster decode / verify steps (cc = 1, q = 1 and 8, 128k-512k).
    SGLANG_TPU_MUSE_MK_EXPERT_GROUP = EnvInt(0)
    # > 0: megakernel sliding-window layers on SEQ_ALONG_LANE pools use KV chunks of this many
    # tokens (a divisor of the 2 * inter_local-token chunk); their 2048-token window gains nothing.
    SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS = EnvInt(0)
    # Megakernel attention: with SWA chunks set, a full-attention layer's last chunk is
    # masked by key column only (MKConfig.attn_col_mask).
    SGLANG_TPU_MUSE_MK_ATTN_COL_MASK = EnvBool(False)
    # pages_swa windows DMA'd into SMEM instead of the whole table: "auto" (when the two page
    # tables exceed the SMEM budget), "1" or "0" (forced, e.g. to A/B the two paths)
    SGLANG_TPU_MUSE_MK_SWA_WINDOW_TABLE = EnvStr("auto")
    # Megakernel attention on fp8 SEQ_ALONG_LANE pools: feed K (and V) to the MXU as fp8
    # instead of widening each chunk to bf16 on the VPU first. 0 = off, 1 = K only, 2 = K and V
    # (exact). With the 2026-10-27 megakernel, 2 saves 0.09 / 0.20 / 0.40 ms per q = 1 step at
    # 128k / 256k / 512k and nothing at q = 8.
    SGLANG_TPU_MK_SAL_FP8_DOT = EnvInt(0)
    # Profiling only: name the megakernel's in-kernel regions for xprof (needs libtpu
    # --xla_enable_custom_call_region_trace=true and a device tracer level above 1): 1 per
    # phase; 2 also per chunk / expert, which distorts the timing they show. The H3
    # megakernel (multimodal_gen/minimax_h3/megakernel, kernel.stack trace) takes the same levels: 1
    # per layer phase and its waits, 2 per row tile and stream, 3 phase C's stream leads.
    SGLANG_TPU_MK_TRACE_REGIONS = EnvInt(0)
    # Megakernel attention: fold a power-of-two attn_scale into the bf16 queries instead of
    # scaling every score (exact).
    SGLANG_TPU_MK_FOLD_ATTN_SCALE = EnvBool(False)
    # Muse megakernel: fold the f / o all-gathers into the next qkvg and the pool + router
    # matvecs (not bit-exact: the matvec input rounding moves; verify steps only).
    SGLANG_TPU_MUSE_MK_FOLD = EnvBool(True)
    # Muse megakernel Wave 1-4 optimizations (hoisted SAL refill, stack2 QK/PV, all-VMEM
    # collective/expert scratch on row-tiled steps, pair-route collectives, vectorized routing).
    SGLANG_TPU_MUSE_MK_OPT = EnvBool(True)
    # Muse megakernels (decode, prefill): fp4 experts requantized at load to one bf16 scale per
    # this many K rows (0 off, 256), shared with the native fused-RS MoE (W4A16); the expert
    # dots push raw e2m1 codes to the MXU (MKConfig.qblock).
    SGLANG_TPU_MUSE_MK_QBLOCK = EnvInt(0)
    # Muse megakernel: extend and mixed steps run the prefill program (muse_megakernel/prefill/)
    # on the kernel's weights. Needs TP 8, fp8 SEQ_ALONG_LANE pools, pallas_tpu_rpa_batched
    # and tpu_compile_tokens in multiples of 128: the model load refuses anything else (the
    # pool dtype on the first extend step).
    SGLANG_TPU_MUSE_MK_PREFILL = EnvBool(False)
    # Prefill program: the expert-input and post-expert-projection all-gathers in e4m3, one
    # scale per block: half their ICI bytes, ~2^-4 relative error per element.
    SGLANG_TPU_MUSE_MK_PREFILL_FP8_GATHER = EnvBool(False)
    # Prefill program in the sequence-parallel layout (prefill/spep): each rank owns rows / tp of
    # the chunk between layers, instead of every rank holding every row (prefill/tp).
    SGLANG_TPU_MUSE_MK_PREFILL_SP = EnvBool(False)
    # SP program reads decode EP's weight layout, so prefill SP and decode EP share one copy of
    # the weights (w13 then runs unfused: silu * up after the gmm).
    SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT = EnvBool(False)
    # Kernel-level weight layouts (anvil / numerics only); serving raises on them.
    SGLANG_TPU_MUSE_MK_KPERM = EnvBool(False)
    SGLANG_TPU_NVFP4_E4M3_SCALES = EnvBool(False)
    # Batched RPA prefill tiles (P/D prefill; the Muse Spark recipe sets all four).
    # Softmax exp2 with log2e folded into the q scale, one VALU op per score fewer.
    # Off with an attention sink or an LSE output, which would see base-2 m and l;
    # the folded scale rounds q in bf16, so the output is not bit-identical.
    SGLANG_TPU_RPA_EXP2_SOFTMAX = EnvBool(False)
    # Row sums from the PV matmul: V tiles get ones rows in the lanes head_dim 64
    # leaves idle on the MXU, so the accumulator carries l and the vector row-sum
    # reduce and the separate l rescale go away. SEQ_ALONG_LANE, head_dim <= 64.
    SGLANG_TPU_RPA_ONES_V = EnvBool(False)
    # Tiles whose keys all precede their queries skip the causal (and sliding-window)
    # mask, and a power-of-two sm_scale is folded into q. Exact.
    SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK = EnvBool(False)
    # Prefill attention tiles with transposed scores (keys along sublanes) and
    # fp8 q; not bit-exact with the default tile. Mixed/prefill, SEQ_ALONG_LANE,
    # head_dim <= 64, no sink / LSE / soft cap / q scale / DCP attention scopes.
    SGLANG_TPU_RPA_TRANSPOSED = EnvBool(False)
    # Kernel-sweep knobs (anvil --env), read here so the compile cache keys them; unset = the
    # tuned default (dev_int). Muse megakernel tile / plan knobs (ops.py).
    SGLANG_TPU_MUSE_MK_DEV_ROW_TILE = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_TILED_PAIR_Y = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_EXPERT_CHUNK = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_TILE_LOOPS_BUDGET_MIB = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_YSEND_PLAN = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_TILED_VY_MIN_SLOTS = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_TILED_VY_MIN_DEPTH = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_BASE_STEP_MAX_ROWS = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_Y_QUANT = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_PAIR_AG = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_PAIR_O_RS = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_Y_SEND_GROUP_END = EnvInt(None)
    # Expert loop knobs; unset = ops._q4_tuned (on for q4 decode/tp) else off / the base plan.
    SGLANG_TPU_MUSE_MK_DEV_EX_PAIR = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_EX_PAIR_ODD = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_OPT_BASE_BUDGET_MIB = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_OPT_VMEM_LIMIT_KIB = EnvInt(None)
    # Profiling only: fp4 expert arms skip their dots (wrong output), HBM-only expert loop.
    SGLANG_TPU_MUSE_MK_DEV_EX_NOCOMP = EnvInt(None)
    # Global-layer attention of the stack2 loop; unset = on for q4 decode/tp (ops._q4_tuned):
    # fp8 x fp8 QK with per-row Q scales; the pipelined loop also takes the last chunks, masked.
    SGLANG_TPU_MUSE_MK_DEV_ATTN_FP8_QK = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_ATTN_TAIL = EnvInt(None)
    # EP decode paradigm: gather (EP, rows replicated) | a2a (SP + EP, rows sharded) |
    # mixed (gather up to 128 rows, a2a above).
    SGLANG_TPU_MUSE_MK_EP_ARM = EnvStr("gather")
    # a2a arm: up to this many rows, pool / unpool read a 1/tp column slice of the weights for
    # every row (8 instead of 64 MiB per layer); above it, gathering every row costs more. 0: off.
    SGLANG_TPU_MUSE_MK_EP_COL_POOL_MAX_ROWS = EnvInt(16)
    # Decode megakernels (TP and EP): rows up to which global-layer chunk loops are hoisted
    # per global layer. 0 (default): one shared loop with tree-walk KV refill, which keeps
    # the loops in IMEM overlays (q8 32k: TP -3 to -6.5%); 64 restores the previous hoisting.
    SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS = EnvInt(0)
    # Fused expert-parallel MoE (sglang_tpu/moe/fused_ep.py) for the MoE layers a
    # model provider admits (attention DP == EP == world): unset keeps every layer
    # on its --moe-runner-backend; v2 runs fused_ep_moe_v2 with all-gather
    # dispatch; push runs it with dispatch="push"; auto runs push up to 1024 rows
    # per EP rank and all-gather above (per compiled bucket shape). Needs
    # SGLANG_SHARED_EXPERT_TP1=1 (checked at startup). push and auto also need
    # two XLA flags in LIBTPU_INIT_ARGS:
    # --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 and
    # --xla_mosaic_unsafe_allow_multicore_remote_dma=true (push_fused_moe).
    # Read when the plugin hooks are built.
    SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL = EnvStr(None)
    # Push-dispatch knobs (fused_ep.PUSH_OPTIONS), forwarded under
    # SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=push or auto. Unset keeps
    # fused_ep.PUSH_DEFAULTS (all push optimizations enabled, including
    # sc_prepush=2, tc_exchange=True).
    SGLANG_TPU_MOE_FUSED_EP_PUSH_SC_PREPUSH = EnvInt(None)
    SGLANG_TPU_MOE_FUSED_EP_PUSH_TC_EXCHANGE = EnvBool(None)
    # INT4 MoE kernel mode (moe/int4_mode.py). Unset: W4A16 group dots.
    # "vmem-bf16": dequantize in VMEM, one bf16 dot per tile. "vmem-fp8": fp8
    # weight tiles and activations.
    SGLANG_TPU_INT4_MOE_MODE = EnvStr(None)

    # Diffusion ring attention
    # Run ring attention on the Pallas paths (ICI-DMA kernel, short-shard 2D ring);
    # off keeps the K/V all-gather ring (multimodal_gen/tpu_splash_attn.py).
    SGLANG_TPU_ENABLE_DIFFUSION_RING_KERNEL = EnvBool(True)
    # Use the fixed-m softmax on heads whose logit bound allows it,
    # the online one elsewhere (multimodal_gen/diffusion_ring_attention.py).
    SGLANG_TPU_ENABLE_DIFFUSION_RING_FIXED_M = EnvBool(True)

    # DeepSeek-V4.1 request window: run SWA page moves through VMEM
    # (HBM -> VMEM -> HBM) instead of HBM -> HBM DMAs. Bitwise.
    SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM = EnvBool(False)

    @classmethod
    def names(cls) -> list[str]:
        return sorted(
            name for name, field in vars(cls).items() if isinstance(field, EnvField)
        )


envs = TpuEnvs()
EnvField._allow_set_name = False


def dev_int(field: EnvInt, default: int) -> int:
    """A kernel-sweep knob: its value if set, else the tuned default."""
    value = field.get()
    return default if value is None else value
