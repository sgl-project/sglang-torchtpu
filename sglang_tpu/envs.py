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
    # MoE: one kernel streaming the selected FP8 experts' weights for 1..8 tokens
    # (moe/pallas/moe_stream.py); False keeps the gmm_v2 path.
    SGLANG_TPU_ENABLE_STREAMING_MOE_KERNEL = EnvBool(False)
    # FP8 linear: one W8A8 kernel for decode-sized batches (kernels/fp8_linear_small_m.py);
    # False keeps the XLA path.
    SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL = EnvBool(False)
    # Sparse MLA: DSA extend batches of 512+ tokens (prefill, no speculative
    # decoding) through a query-blocked kernel, which fetches a block of queries'
    # pages once and masks each query's selection, instead of gathering every
    # query's rows: pooled DSA (GLM-5.3-Flash) attention/pallas/mla_sparse_qblock.py,
    # plain DSA (Kimi-K3.1) attention/pallas/mla_sparse_qblock_tokens.py. The
    # flag thus also switches every plain-DSA (index kpool == 1) model's prefill,
    # not only pooled DSA. Not bit-exact with the per-query kernel (summation
    # order); False keeps it.
    SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL = EnvBool(False)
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
    # prefill batches of the per-query kernel; attention TP must span the world.
    SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT = EnvBool(False)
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
    # DFlash2: fuse target verify lm_head, lossless verification, context KV commit,
    # 5-layer DFlash2 draft backbone, and CandidateSelector lattice walk into one
    # Pallas TPU megakernel (megakernels/dflash2_megakernel/). Requires TP=8, PP=1,
    # non-DP, non-PD, and DFlash2DraftModel.
    SGLANG_TPU_DFLASH2_MEGAKERNEL = EnvBool(False)
    # Weight dtype for DFlash2 megakernel draft projections: "fp8" (default, per-col
    # E4M3FN) or "nvfp4" (E2M1FN, qblock=256).
    SGLANG_TPU_DFLASH2_MK_WEIGHT_DTYPE = EnvStr("fp8")
    # Weight dtype for the fused target verify lm_head inside the DFlash2 megakernel:
    # "fp8" (default, reuses TpuFp8LmHeadMethod buffers when present) or "bf16".
    SGLANG_TPU_DFLASH2_MK_TARGET_LM_DTYPE = EnvStr("fp8")
    # Weight dtype for the fused Stage-4 draft lm_head inside the DFlash2 megakernel:
    # "fp8" (default, reuses Stage-1 lm_fp8) or "nvfp4" (E2M1FN, qblock=256; halves
    # Stage-4 LM head HBM traffic while keeping Stage-1 target verify strictly lossless).
    SGLANG_TPU_DFLASH2_MK_DRAFT_LM_DTYPE = EnvStr("fp8")
    # Profiling only: emit jax.named_scope per-stage spans inside the DFlash2 megakernel
    # (visible in XProf with LIBTPU_INIT_ARGS=--xla_enable_custom_call_region_trace=true).
    SGLANG_TPU_DFLASH2_MK_TRACE = EnvBool(False)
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
    # Pipeline prefill: max full-attention pages per closing transfer part
    # (0 = auto copy-plan cap). Values > 0 cut long non-prefix transfers into
    # sequential parts via _cap_closing() to bound per-burst TPU H2D DMA time.
    SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES = EnvInt(0)
    # Pipeline decode (rank 0): max concurrent in-flight Raiden H2D pulls
    # admitted at once (0 = staging capacity only). Values > 0 serialize bounded
    # chunks so H2D KV waves cannot head-of-line block Decode result D2H copies.
    SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS = EnvInt(0)
    # Pipeline decode (rank 0): pull scheduling policy across ready rooms when
    # concurrent pulls are capped ("fifo" = legacy admission latch, "wspt" =
    # Smith's rule p0_held_pages / remaining_pull_cost with aging promotion).
    SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE = EnvStr("fifo")
    # Pipeline decode (rank 0): dedicated single-writer pull pump interval in
    # milliseconds while any pipeline pull is in flight (0 disables the pump
    # thread and dispatches on PIPELINE_READY / scheduler poll ticks).
    SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS = EnvFloat(0.0)
    # Pipeline decode (rank 0, wspt): fixed controller-RPC cost per transfer
    # part expressed in equivalent full-attention pages for Smith's rule.
    SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES = EnvInt(64)
    # Pipeline decode (rank 0, wspt): aging multiplier for anti-starvation; a
    # room waiting past max(PULL_MIN_AGING_WAIT_S, aging_factor * est_pull_s)
    # promotes to the aged tier.
    SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR = EnvFloat(4.0)
    # Pipeline decode (rank 0, wspt): minimum wait floor in seconds before a
    # room can age-promote ahead of higher-WSPT rooms (guards small 1-part rooms
    # against burst-induced FIFO collapse).
    SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S = EnvFloat(1.5)
    # Pipeline prefill: each stage registers its share of the closing transfer
    # at the final chunk's launch, the last stage once its tokens are copied.
    SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE = EnvBool(False)

    # Pipeline parallelism: hand activations between stages point to point
    # (isend/irecv, pp_buffered.py) instead of the lockstep collective-permute wave.
    SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF = EnvBool(False)
    # Buffered hand-off: forwards a stage may queue for sending before it blocks.
    SGLANG_TPU_PP_BUFFERED_SEND_DEPTH = EnvInt(2)
    # Buffered hand-off: max outstanding posted receives per stage (1..7,
    # bounded by the 8 hardware receive flags minus one spare). Also sets the
    # KV-budget receive reservation floor (SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES).
    SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES = EnvInt(7)
    # Buffered hand-off: optional runtime cap (1..MAX_RECEIVES) on
    # simultaneously live posted receives per receiving stage, decoupled from
    # SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES so dynamic HBM pressure can be bounded
    # without shrinking the KV reservation floor. Unset: uses MAX_RECEIVES.
    SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES = EnvInt(None)
    # Buffered hand-off: optional runtime live-receive cap (1..MAX_RECEIVES)
    # specifically for the last PP stage, which carries lm_head / draft KV /
    # draft programs and has no outgoing send-queue backpressure when pure
    # chunks skip output comm. Unset: falls back to LIVE_RECEIVES or MAX_RECEIVES.
    SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES = EnvInt(None)
    # Buffered hand-off on disaggregated PP prefill: milliseconds PP0 paces each
    # empty micro-batch slot while an earlier forward is still in flight, so PP0
    # stays responsive to new arrivals instead of spinning straight into the
    # output-collection barrier. Wakes immediately when new requests, bootstrap
    # completions, PP7 outputs, or transfer-release consensus arrive. 0 disables.
    SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS = EnvInt(200)
    # Disaggregated PP prefill: poll Raiden KV sender completion for eligible
    # final-chunk microbatches already in flight (age >= pp_async_batch_depth)
    # under SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE=1, publishing stage votes into
    # PPConsensusStore ahead of result processing while keeping PP0 release
    # consensus strictly gated on disagg_prefill_transfer_queue (iteration >=
    # m + pp_loop_size). Eliminates ~pp_size - 1 iterations of extra KV hold.
    SGLANG_TPU_PP_EARLY_TRANSFER_POLL = EnvBool(False)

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
    # Deterministically start async HiCache H2D load-back for the waiting_queue
    # head right after get_new_batch_prefill so the next batch's host-hit copy
    # overlaps the current batch's forward (and earlier PP stages). Off by
    # default for safe A/B rollout.
    SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK = EnvBool(False)
    # Number of prefill microbatch chunks ahead that lookahead H2D load-back
    # may pack per scheduler tick (1 = one chunk ahead; > 1 lets deep pipelines
    # such as PP8 hide multi-hundred-ms host reloads across overlapping steps).
    SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS = EnvInt(1)
    # Fraction [0.0, 1.0] of excess evictable HBM (evictable minus resident
    # waiting_queue prefixes) that PD prefill bootstrap-queue lookahead may
    # reclaim (0.0 disables live-HBM eviction for bootstrap lookahead).
    SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION = EnvFloat(0.0)
    # Per-tick cap on cumulative host_hit tokens queued by HiCache lookahead
    # load-back when packing multiple requests (0 disables). Always admits at
    # least one lookahead request per tick so a single long prompt still
    # overlaps H2D while preventing LOOKAHEAD_MAX_CHUNKS > 1 from flooding the
    # PCIe bus with multi-hundred-k token bursts in one tick.
    SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS = EnvInt(0)
    # Cap concurrent in-flight HiCache load-back acks before lookahead starts
    # another speculative load (0 = leave one BatchGateCounter slot free, or
    # default to 1 when SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK=1).
    SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_INFLIGHT = EnvInt(0)
    # Cap lookahead request packing to max(1, free_running_slots + headroom) so
    # single-host serving does not prefetch requests dozens of ticks before a
    # running slot opens and ping-pong evict them (0 disables).
    SGLANG_TPU_HICACHE_LOOKAHEAD_SLOT_HEADROOM = EnvInt(0)
    # Trigger bounded async HiCache lookahead load-back on deferred decode ticks
    # (when Scheduler._should_defer_prefill returns True, e.g. during
    # prefill-decode-interval windows) whenever lockstep queue/ack/batch state
    # changes, so waiting or arriving requests overlap H2D with decode steps.
    SGLANG_TPU_HICACHE_LOOKAHEAD_ON_DEFER_TICK = EnvBool(False)
    # Align HiCache lookahead candidate ranking and per-request new-token
    # budget charging with single-host Iso admission: rank projected post-drain
    # winners ahead of rejected aged requests, mirror chunked co-pack filtering,
    # and cap per-request new-token budget charges at one prefill chunk so a
    # single multi-chunk resident prompt does not trip token_budget before an
    # L2-hit co-pack partner is prefetched.
    SGLANG_TPU_HICACHE_LOOKAHEAD_ISO_EXACT = EnvBool(True)
    # Phase-1 chunked_req co-pack lookahead before Phase-2 scan (host-only, default False).
    SGLANG_TPU_HICACHE_LOOKAHEAD_COPACK_FIRST = EnvBool(False)
    # Late-debt lookahead trigger window (ms) under Strategy Z fixed-duty
    # pacing: when > 0.0 and Strategy Z is active, defer both post-build and
    # defer-tick lookahead until remaining Strategy Z decode debt is at or
    # below this threshold (avoiding stale early picks and removing synchronous
    # post-build radix scans from the pre-prefill critical path). 0.0 = off.
    SGLANG_TPU_HICACHE_LOOKAHEAD_LATE_DEBT_MS = EnvFloat(300.0)
    # Deterministically defer admitting a waiting prefill request whose host
    # KV load-back is still in flight (or start its async load-back and defer),
    # letting single-host decode steps continue while H2D lands in TP lockstep.
    # Off by default for safe A/B rollout.
    SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK = EnvBool(False)
    # Zero-reordering whole-batch park-and-decode for single-host Iso pacing:
    # when SGLANG_TPU_HICACHE_DEFER_UNREADY_LOAD_BACK=1 and any Iso-selected
    # request in the upcoming prefill batch (including co-packers alongside an
    # active chunked_req) requires a Host-L2 load or overlaps an in-flight H2D
    # ack, start merged async load_back(req=None) and park the entire prefill
    # pass (keeping chunked_req and waiting_queue order untouched) so TPU
    # decode steps continue overlapping H2D until ready.
    SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH = EnvBool(True)
    # Hard scheduler-iteration cap on how many steps a waiting request may be
    # deferred for an unready HiCache load-back before falling back to normal
    # synchronous admission (guarded by BatchGateCounter watermark wait).
    SGLANG_TPU_HICACHE_DEFER_MAX_STEPS = EnvInt(128)
    # Minimum active running decode batch size required to defer an unready
    # prefill request; below this floor, admit immediately to keep decode fed.
    SGLANG_TPU_HICACHE_DEFER_MIN_RUNNING_BS = EnvInt(6)
    # Enable lossless host KV compression for the TPU DMA (Raiden) HiCache pool
    # (5-bit (Sign, Exp) canonical Huffman + 3-bit packed mantissas, with
    # per-page raw fallback for 100% bit-exact storage on any byte pattern).
    SGLANG_TPU_HICACHE_COMPRESS = EnvBool(False)
    # Target effective host bytes per raw byte when SGLANG_TPU_HICACHE_COMPRESS
    # is enabled (e.g. 0.795 yields ~1.258x more logical host pages inside the
    # same --hicache-size physical RAM budget). Must lie in (0.0, 1.0].
    SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO = EnvFloat(0.795)
    # Number of Raiden DMA-pinned staging blocks per host KV pool when
    # SGLANG_TPU_HICACHE_COMPRESS is enabled (capped to num_host_pages).
    SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES = EnvInt(256)
    # Number of CPU codec worker threads per rank for parallel page compression
    # and decompression (e.g. 8 threads/rank * 8 ranks = 64 threads on 224 vCPUs).
    SGLANG_TPU_HICACHE_COMPRESS_THREADS = EnvInt(8)
    # Keep compressed-Raiden staging slots ordered (preferring contiguous runs)
    # and pair device-sorted pages with sorted staging slots so Raiden coalesces
    # contiguous (staging_slot, device_page) bulk DMAs instead of scattered pages.
    SGLANG_TPU_HICACHE_COMPRESS_ORDERED_SLOTS = EnvBool(False)
    # Override max pages per compressed-Raiden D2H/H2D pipeline wave (0 keeps
    # default staging_pages // 2; e.g. 64 halves first-wave serial decompress
    # latency and allows 4-way wave pipelining inside a 256-page staging ring).
    SGLANG_TPU_HICACHE_COMPRESS_MAX_WAVE = EnvInt(0)
    # Per-microbatch cap on cumulative HiCache host-load-back tokens once the
    # microbatch already has pending host-load-back work in
    # TpuPipelinePrefillAdder (0 disables). Never blocks the first host-hit
    # request in a microbatch (solo or alongside host_hit=0 requests / a
    # continuing chunked_req) so huge prompts cannot starve or force a
    # chunked_req solo-crawl; prevents stacking multiple multi-hundred-k H2D
    # loads on one PCIe bus and stalling PP0..PP4 with multi-second drain bubbles.
    SGLANG_TPU_PREFILL_MAX_BATCH_HOST_HIT_TOKENS = EnvInt(0)
    # Deterministic head-of-line (HOL) bypass for waiting_queue on PD prefill:
    # when waiting_queue[0] does not fit the stage-agreed KV memory budget,
    # promote a smaller fitting request ahead of it at most MAX_SKIPS times
    # (0 disables the hook completely).
    SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS = EnvInt(0)
    # Maximum cumulative new-KV token demand of requests promoted ahead of one
    # blocked head request, expressed as a fraction of the head's own new-KV
    # demand (prevents bypassing requests from thrashing HBM and delaying head).
    SGLANG_TPU_PREFILL_HOL_BYPASS_HEAD_RATIO = EnvFloat(0.25)
    # Maximum number of waiting_queue entries after head scanned per step for a
    # fitting HOL bypass candidate (bounds prefix-match work deterministically).
    SGLANG_TPU_PREFILL_HOL_BYPASS_SCAN_LIMIT = EnvInt(16)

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
    # Damping factor in [0.0, 1.0] for wave_step_target_ms() lockstep-wave shadow
    # packing; negative (default -1.0) keeps _WAVE_TARGET_DECAY (0.90) verbatim,
    # while 0.0 disables wave-target inflation (e.g. under PPBufferedHandoff).
    SGLANG_TPU_PP_WAVE_TARGET_DECAY = EnvFloat(-1.0)

    # Compilation, kernels, sampling and profiling
    SGLANG_TPU_CHECK_RECOMPILATION = EnvBool(False)
    # Also attribute eager compiles to sglang source lines. ~9 us per eager op.
    SGLANG_TPU_CHECK_RECOMPILATION_SITES = EnvBool(False)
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
    # MoE: use onehot dense matmul for small permute and unpermute/combine
    # paths instead of gather. When set to 0, this is disabled. When set
    # to a positive integer, the permute is dense below this many tokens per
    # rank and the combine below this many routed rows (tokens x topk).
    # Suggest to start with 1024 or 2048 and tune from there. Below it,
    # batches of up to 2048 routed rows also take the sort-free dense rank
    # route, and one-token batches the route-meta kernel.
    SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD = EnvInt(0)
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
    # Peer pipeline stage count for a TP decode backing a PP prefill's DRAM
    # offload (0 = infer from SGLANG_PP_LAYER_PARTITION when pipeline transfer
    # is enabled, else 1; >1 = build opaque per-stage host backing pools sized
    # to the paired PP stage's layers and full KV heads).
    SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE = EnvInt(0)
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
    # Muse PP prefill (tp 1 per stage, pp > 1): extend steps run each stage's layers as one JAX
    # program (muse_megakernel/prefill/pp/). Needs fp8 SEQ_ALONG_LANE pools,
    # pallas_tpu_rpa_batched and tpu_compile_tokens in multiples of 1024.
    SGLANG_TPU_MUSE_PP_PREFILL = EnvBool(False)
    # Global-layer key block size (bkv) for Muse PP prefill batched RPA (bq=1024,
    # Hkv=2, G=8, head_dim=64, page_size=256). Valid values: 1024, 1536, 2048, 4096.
    # Default 1024 keeps V^T in VREGs (use_vt_scratch=False, fastest on TPU7x);
    # 1536/2048/4096 remain selectable for A/B experiments (all retain >= 30 MiB
    # VMEM headroom out of 64 MiB).
    SGLANG_TPU_PP_RPA_GLOBAL_BKV = EnvInt(1024)
    # Global-layer unmasked transposed RPA tiles (no_max) for Muse PP prefill:
    # enable dual-MXU interleaved QK/PV streaming, rolled KV-head loop
    # (transposed_kv_loop), and VALU BF16 exp2 offload (transposed_streams.py).
    # Off by default for TPU7x A/B validation; SWA layers always stay on Phase 1.
    SGLANG_TPU_PP_RPA_STREAMS_FUSED = EnvBool(False)
    # With SGLANG_TPU_PP_RPA_STREAMS_FUSED=1, offload every N-th score piece's
    # exp2 from EUP to VALU using a 1-ULP BF16 cubic (0 disables VALU offload;
    # 3 offloads 1/3 of pieces).
    SGLANG_TPU_PP_RPA_VALU_EXP2_EVERY = EnvInt(3)
    # With SGLANG_TPU_PP_RPA_STREAMS_FUSED=1, keys per interleaved MXU piece
    # (32 or 64; 32 reserves 92/128 ACC entries per MXU, 64 reserves 100/128).
    SGLANG_TPU_PP_RPA_STREAM_PIECE = EnvInt(32)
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
    # Softmax without the running row max (no sink / LSE); transposed tiles stream key
    # chunks with no alpha rescale. Only for bounded scores: Muse's weightless per-head
    # RMS-normed q and k keep |s| small enough that exp(s) cannot overflow.
    SGLANG_TPU_RPA_NO_MAX = EnvBool(False)
    # With RPA_NO_MAX, transposed tiles skip a partial q block's padded queries by a loop
    # over groups of SKIP_PAD_Q_GROUP tokens, taken only when a whole group is padding. Exact.
    SGLANG_TPU_RPA_SKIP_PAD_Q = EnvBool(False)
    SGLANG_TPU_RPA_SKIP_PAD_Q_GROUP = EnvInt(256)
    # "bq:bkv" batched-RPA prefill q / k blocks for full-attention and sliding-window
    # layers, overriding the search (a q block dividing the chunk leaves no padding).
    SGLANG_TPU_RPA_PREFILL_BLOCKS = EnvStr(None)
    SGLANG_TPU_RPA_SWA_PREFILL_BLOCKS = EnvStr(None)
    # Batched RPA backend returns each head's output RMS-normalized (weightless, this
    # eps); Muse Spark's attention then skips its own output head norm.
    SGLANG_TPU_RPA_OUT_HEAD_NORM_EPS = EnvFloat(None)
    # With dual-MXU fused streaming enabled on global no_max transposed tiles, offload
    # every N-th score piece's exp2 from EUP to VALU (0 disables VALU offload; default 3).
    SGLANG_TPU_RPA_VALU_EXP2_EVERY = EnvInt(3)
    # Keys per interleaved MXU piece for dual-MXU fused streaming (32 or 64; default 32).
    SGLANG_TPU_RPA_STREAM_PIECE = EnvInt(32)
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
    SGLANG_TPU_MUSE_MK_DEV_PAIR_AG_RELAY = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_ALIAS_U_PADU = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_PAIR_O_RS = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_Y_SEND_GROUP_END = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_EX_PAIR16 = EnvInt(None)
    SGLANG_TPU_MUSE_MK_DEV_RING4 = EnvInt(None)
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
    # Global-layer shallow Depth-2 BF16-Q/BF16-P attention pipeline override:
    # 0 forces the non-shallow stack2 global loop, unset keeps the heuristic default.
    SGLANG_TPU_MUSE_MK_DEV_GLOBAL_SHALLOW = EnvInt(None)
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

    # Diagnostic: log a warning whenever a disaggregated decode scheduler phase
    # or offload/Raiden/copy sub-phase exceeds this wall-clock duration in ms.
    # 0 (default) disables registration of the timing hooks (zero overhead).
    SGLANG_TPU_DECODE_STALL_LOG_MS = EnvInt(0)

    # Cap how many ready prebuilt requests disaggregated Decode admits in one
    # scheduler step, smoothing p90 interactivity against multi-request bursts.
    # 0 (default) disables admission pacing (upstream behavior).
    SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP = EnvInt(0)

    # Cap in-flight preallocated requests (transfer_queue + waiting_queue) on
    # disaggregated Decode so transfer backlogs do not exhaust HBM radix cache.
    # 0 (default) disables the prealloc in-flight cap (upstream behavior).
    SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC = EnvInt(0)

    # Reorder DecodePreallocQueue after TP-synced handshake polling so warm
    # follow-up turns (seen session_id or short <=16k prompts) preallocate ahead
    # of heavy cold starts, preventing FIFO prealloc HoL blocking of P0's
    # shortest-prefill-first scheduler.
    SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST = EnvBool(False)

    # Cap simultaneous heavy cold requests (>16k tokens, unseen session_id or
    # >16k uncached prompt delta / compaction reset) in Decode's transfer_queue
    # so cold-start bursts cannot pin Decode HBM and starve warm follow-up turns.
    # Implies warm-first ordering when > 0.
    SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC = EnvInt(0)

    # Cap simultaneous Tier-1 DRAM-warm requests (evicted from Decode HBM but
    # matched in Decode's opaque offload DRAM or known incremental session_id)
    # in Decode's transfer_queue + waiting_queue. When > 0, activates 3-tier
    # prealloc pacing separating Tier-0 HBM-warm, Tier-1 DRAM-warm, and Tier-2
    # true-cold starts so returning sessions evicted from Decode HBM are not
    # throttled behind the heavy-cold cap.
    SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC = EnvInt(0)

    # Cap how many requests DecodePreallocQueue.move_preallocated may preallocate
    # in a single scheduler step, breaking multi-request prealloc bursts and
    # downstream Raiden H2D transfer waves that cause p90 tail-latency stalls.
    # 0 (default) disables per-step prealloc pacing.
    SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP = EnvInt(0)

    # Cap how many heavy Lane-C (Tier-1 DRAM-warm / Tier-2 true-cold / aged)
    # requests DecodePreallocQueue.move_preallocated may preallocate in a single
    # step while running_batch is active, preventing two large pre_alloc +
    # radix_evict + offer_host_prefix calls from stacking into a single-step
    # stall while keeping Tier-0 bypass, aged slot-1 sharing, and empty-batch
    # startup drain uncapped. 0 (default) disables.
    SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP = EnvInt(0)

    # Phase-stagger Decode's process_decode_queue so move_transferred always
    # runs ahead of _preallocate_new_requests, and defer _preallocate_new_requests
    # by one non-polling step when polling_interval > 1 and running_batch is
    # active. Eliminates stacked move_transferred + move_preallocated + offload
    # control-plane collisions without changing kv_free_fence or run_batch
    # ordering. False (default) preserves upstream order.
    SGLANG_TPU_DECODE_STAGGER_PREALLOC = EnvBool(False)

    # Defer Decode's _preallocate_new_requests() until right after run_batch()
    # on single-stage overlap disaggregated Decode via core's native
    # process_decode_queue(defer_prealloc=True) seam. Keeps move_transferred
    # ahead of batch formation while overlapping move_preallocated (handshake
    # drain, Gloo all_reduce, radix match/evict, pre_alloc, offer_host_prefix)
    # with the launched TPU forward instead of stalling TPU launch. Mutually
    # exclusive with SGLANG_TPU_DECODE_STAGGER_PREALLOC. False (default)
    # preserves baseline order.
    SGLANG_TPU_DECODE_DEFER_PREALLOC = EnvBool(False)

    # Cap private HBM KV tokens reserved by in-flight transfers on Decode as a
    # fraction of scheduler.max_total_num_tokens (e.g. 0.50 = 50% HBM) so cold
    # or evicted-session bursts cannot wipe out Decode's warm HBM radix cache.
    # Never blocks when transfer_queue is empty, so a single large prompt
    # cannot deadlock. 0.0 (default) disables the HBM ratio cap.
    SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO = EnvFloat(0.0)

    # Pause Tier-1/Tier-2 heavy preallocations while Decode's active KV usage
    # (max of full_token_usage and SWA window usage, excluding evictable radix
    # cache) is at or above this fraction (e.g. 0.85), preventing HBM eviction
    # storms while still letting Tier-0 HBM-warm / short turns proceed. Never
    # blocks when transfer_queue is empty. 0.0 (default) disables.
    SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE = EnvFloat(0.0)

    # Reserve this many Tier-0 (HBM-warm or short <=16k) bypass slots on
    # disaggregated Decode so warm follow-up turns are never locked out when
    # Lane C (DRAM-warm / heavy cold) hits MAX_INFLIGHT_PREALLOC or its HBM
    # hard cap while active Decode full_token_usage stays below 0.90.
    # 0 (default) preserves single-lane prealloc behavior.
    SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS = EnvInt(0)

    # Cap summed sequence length (tokens: sum(len(origin_input_ids) + len(output_ids)))
    # across Decode's running batch when admitting new prebuilt requests, keeping
    # step time flat across short and long contexts so p50-vs-p90 interactivity gap
    # stays tight even at higher max_running_requests (e.g. 16). Also enables a
    # companion prealloc pipeline hysteresis gate (pause Tier-1/2 at 1.4x budget,
    # resume at 1.25x, hard pause all tiers at 1.6x). 0 (default) disables.
    SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ = EnvInt(0)

    # Maximum bounded FIFO backfill admissions allowed to bypass a non-fitting
    # waiting_queue head under SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ before
    # reserving freed budget for the head so long sessions never starve.
    # 0 enforces strict FIFO without backfill.
    SGLANG_TPU_DECODE_SIGMA_SEQ_BACKFILL_SKIPS = EnvInt(8)

    # Single-host TPU7x P90-P50 interactivity gap Band-Pass controller
    # (all opt-in / off by default so baseline behavior is byte-for-byte
    # unchanged unless explicitly enabled).

    # Stage 0 shadow telemetry: emit periodic TP0-only structured logs of bs,
    # running sigma_ctx, predicted T_hat_dec, queue depth, deterministic
    # decode-step age distribution, and defer/admit counters with zero impact
    # on scheduling decisions.
    SGLANG_TPU_SINGLEHOST_P90_SHADOW = EnvBool(False)

    # Deterministic scheduler-step cadence between TP0-only Stage 0 shadow
    # telemetry log lines (never uses wall-clock time).
    SGLANG_TPU_SINGLEHOST_SHADOW_LOG_EVERY_STEPS = EnvInt(200)

    # Stage 1 Iso-Step-Time Band-Pass upper predicted decode step-time ceiling
    # T_hi (ms), e.g. 15.0 for Stage 1 or 14.5 for Stage 2. 0.0 (default)
    # disables Iso-Step-Time admission gating.
    SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS = EnvFloat(0.0)

    # Soft Band-Pass center T_mid (ms) used for context-complementary candidate
    # scoring (pairs short contexts with heavy batches and longer contexts with
    # light batches). <= 0.0 defaults to max(1.0, T_hi - 0.8).
    SGLANG_TPU_SINGLEHOST_ISO_T_MID_MS = EnvFloat(0.0)

    # Hard upper predicted decode step-time ceiling T_hard (ms) bounding both
    # queue-adapted T_eff and aged override admissions while running_bs > 0.
    # <= 0.0 defaults to T_hi + 1.5.
    SGLANG_TPU_SINGLEHOST_ISO_T_HARD_MS = EnvFloat(0.0)

    # Deterministic decode-step aging horizon (~42-45s at 15-16 ms/step) before
    # a waiting request qualifies for bounded aged override admission. Zero
    # wall-clock calls so all TP ranks agree identically.
    SGLANG_TPU_SINGLEHOST_ISO_MAX_WAIT_STEPS = EnvInt(2800)

    # Anti-cliff aged admission cadence: permit at most 1 over-T_eff aged
    # admission per this many decode steps so saturated queues cannot trigger
    # synchronized burst admissions.
    SGLANG_TPU_SINGLEHOST_ISO_AGED_CADENCE_STEPS = EnvInt(12)

    # Queue-adaptive ceiling relaxation slope in ms per waiting request
    # (T_eff = min(T_hard, T_hi + slope * len(waiting_queue)); 0.025 = +0.1 ms
    # per 4 queued requests).
    SGLANG_TPU_SINGLEHOST_ISO_QUEUE_SLOPE_MS = EnvFloat(0.025)

    # Weight alpha on step-time deviation in the continuous candidate slack
    # score (age_steps / max_wait_steps - alpha * step_time_cost_ms).
    SGLANG_TPU_SINGLEHOST_ISO_SLACK_ALPHA = EnvFloat(0.15)

    # Weight on deterministic SRPT (Shortest-Remaining-Prefill-Time) term
    # ``srpt_weight / (1 + uncached_tokens / srpt_ref_tokens)`` in Iso
    # candidate scoring. Prioritizes warm short-extend continuations ahead of
    # cold multi-chunk prompts while ``iso_max_wait_steps`` bounds tail TTFT.
    # 0.0 (default) disables cache-aware SRPT scoring.
    SGLANG_TPU_SINGLEHOST_ISO_SRPT_WEIGHT = EnvFloat(0.0)

    # Reference prefill chunk size (tokens) normalizing ``uncached_tokens`` in
    # the SRPT scoring term (default 8192 = chunked_prefill_size).
    SGLANG_TPU_SINGLEHOST_ISO_SRPT_REF_TOKENS = EnvInt(8192)

    # Additive priority bonus for waiting candidates whose matched prefix is
    # already resident in HBM L1 (``device_hit > 0`` and zero Host L2 load),
    # preventing HBM L1 LRU eviction and eliminating synchronous H2D stalls.
    # 0.0 (default) disables the HBM residency bonus.
    SGLANG_TPU_SINGLEHOST_ISO_HBM_BONUS = EnvFloat(0.0)

    # Additive priority bonus scaled by matched prefix hit ratio in ``[0, 1]``
    # (``(device_hit + host_hit) / seq_len``), keeping deep multi-turn
    # conversations cycling ahead of cold 0%-hit prompts. 0.0 (default) off.
    SGLANG_TPU_SINGLEHOST_ISO_CACHE_RATIO_BONUS = EnvFloat(0.0)

    # Opt-in co-pack filter on continuing ``chunked_req`` passes: when enabled,
    # splits unready Host-L2 co-packers into lookahead priority and scopes
    # ``PrefillChunkSharer.continuing_chunk_limit`` to Iso-approved ready
    # candidates. False (default) preserves v4 co-packing behavior unchanged.
    SGLANG_TPU_SINGLEHOST_ISO_COPACK_FILTER = EnvBool(False)

    # Scope ``PrefillChunkSharer.continuing_chunk_limit`` on continuing
    # ``chunked_req`` passes to Iso-approved co-pack candidates (probes +
    # chosen) without enabling co-pack splitting/reordering. Off by default
    # after Exos A/B (arm3) showed scoping regressed throughput; opt-in only.
    SGLANG_TPU_SINGLEHOST_SCOPE_CHUNK_SHARER = EnvBool(False)

    # Stage 2 Strategy Z deterministic prefill duty ratio u in (0, 0.85]
    # (e.g. 0.20 arms decode debt = T_hat_pre * (1 - u) / u using purely
    # deterministic analytical T_hat_pre and T_hat_dec). 0.0 (default) keeps
    # native prefill_decode_interval.
    SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U = EnvFloat(0.0)

    # Band-Pass lower batch-size refill floor B_lo for Strategy Z: when
    # running_bs < B_lo and accumulated predicted decode time reaches
    # REFILL_MIN_MS, clear prefill debt early so decode never drains into the
    # steep bs=1..4 region (preventing p50 runaway).
    SGLANG_TPU_SINGLEHOST_STRATZ_MIN_BS = EnvInt(6)

    # Minimum accumulated predicted decode time (ms) before Strategy Z permits
    # an early B_lo refill, preventing back-to-back pdi=0 prefill bursts.
    SGLANG_TPU_SINGLEHOST_STRATZ_REFILL_MIN_MS = EnvFloat(180.0)

    # Smooth capped high-duty fast-step threshold for Strategy Z (0.0 = off):
    # when running_bs >= STRATZ_MIN_BS and predicted decode step time step_ms <
    # FAST_CEIL_MS, locally raise effective prefill duty to
    # u_eff = min(FAST_DUTY_U, 1 - step_ms / FAST_CEIL_MS) (only clearing early
    # when a non-aged admissible prefill or continuing chunked_req exists,
    # without mutating armed debt). Compresses fast p50 steps without slowing
    # heavy tail_p90 steps.
    SGLANG_TPU_SINGLEHOST_STRATZ_FAST_DUTY_U = EnvFloat(0.0)
    SGLANG_TPU_SINGLEHOST_STRATZ_FAST_CEIL_MS = EnvFloat(0.0)

    # Fraction in [0.0, 1.0] of deterministic predicted decode time executed
    # while whole-batch parked (SGLANG_TPU_HICACHE_DEFER_WHOLE_BATCH=1) to
    # credit into the next Strategy Z decode debt upon prefill arm (capped to
    # leave at least STRATZ_REFILL_MIN_MS of decode debt so p90 stays guarded).
    # 0.0 (default) disables park debt credit.
    SGLANG_TPU_SINGLEHOST_STRATZ_PARK_CREDIT_FRAC = EnvFloat(0.0)

    # Passive TP0-only prefill CPU stage timing profiler (logs periodic
    # exclusive ms breakdowns of hicache_events, calc_priority, chunk_sharer,
    # load_back, ready_to_load, prepare_for_extend, post_build_lookahead, and
    # defer_tick_lookahead with zero effect on scheduling).
    SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG = EnvBool(False)

    # Gate HiCache H2D issue during active decode steps (defer L3 storage
    # prefetch retries in _process_hicache_events, suppress speculative
    # lookahead load_back(req=None) while decoding, and fence in-flight overlap
    # decode forwards before ready_to_load_host_cache submits H2D DMAs).
    SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE = EnvBool(False)

    # Startup env kill switch disabling all single-host P90 Band-Pass hooks
    # and reverting to unmodified baseline scheduling.
    SGLANG_TPU_SINGLEHOST_KILL_SWITCH = EnvBool(False)

    # Analytical decode/prefill step-time model calibration overrides (default
    # uses TPU7x 1.58 GHz Muse Spark v12.14 Decode MK + SPTP Wave 1c Prefill):
    # - DEC_KV_MS_PER_MTOK (> 0): override decode KV HBM slope (default 1.65 ms/1M tok).
    # - DEC_SCALE: multiplicative scale on T_hat_dec (default 1.0).
    # - DEC_LINEAR_COEFFS: optional CSV "a,b,c" (ms, ms/req, ms/1M tok) to use
    #   a Stage-0 fitted linear T_hat_dec = a + b*bs + c*(sigma_ctx/1e6) instead
    #   of the piecewise-linear v12.14 table.
    # - PRE_SCALE: multiplicative scale on T_hat_pre (default 1.0).
    # - PRE_ATTN_MS_PER_PAIR (> 0): override prefill attention slope (default 0.85e-7).
    SGLANG_TPU_SINGLEHOST_DEC_KV_MS_PER_MTOK = EnvFloat(0.0)
    SGLANG_TPU_SINGLEHOST_DEC_SCALE = EnvFloat(1.0)
    SGLANG_TPU_SINGLEHOST_DEC_LINEAR_COEFFS = EnvStr("")
    SGLANG_TPU_SINGLEHOST_PRE_SCALE = EnvFloat(1.0)
    SGLANG_TPU_SINGLEHOST_PRE_ATTN_MS_PER_PAIR = EnvFloat(0.0)

    # Decode scheduler iterations between Gloo settle polls in
    # DecodeDramPrefixOfferer.settle_offers() while closed offers remain pending.
    # The first check runs immediately on departure; subsequent checks wait this
    # many decode steps to avoid per-step TP8 Gloo barriers.
    SGLANG_TPU_DECODE_OFFER_UNPIN_CADENCE = EnvInt(16)

    # Prefill-to-decode DRAM victim offload tuning (unset uses module defaults:
    # 65536 Full free tokens, 0 SWA free windows, 4 max inflight pushes, 64
    # decode iterations per landing agreement round). Raising watermarks starts
    # proactive async pushes before synchronous host eviction drops cold branches.
    SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS = EnvInt(None)
    SGLANG_TPU_DRAM_OFFLOAD_PUSH_SWA_FREE_WINDOWS = EnvInt(None)
    SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT = EnvInt(None)
    SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE = EnvInt(None)
    # Parallelism for host-to-host Raiden DRAM offload transfers; falls back to
    # SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM when unset.
    SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM = EnvInt(None)

    # Emit HTTP 200 headers immediately (via a standard SSE comment frame) on
    # disaggregated Prefill streaming /v1/chat/completions requests instead of
    # blocking headers behind prefill completion. Prevents routers awaiting both
    # upstream headers (e.g. MiniLB) from buffering early Decode tokens under
    # EARLY_CLOSE=1.
    SGLANG_TPU_PREFILL_EARLY_STREAM_HEADERS = EnvBool(False)

    # PP>1 disaggregated Prefill-only DFlash/DFlash2 HBM optimization: drop
    # references to draft submodules never executed during prefill extend KV
    # materialization (layer MLPs, attention o_proj, grouped convs, candidate
    # selector) at the end of TpuDflashDraftWorker.__init__ before KV pool
    # sizing, leaving qkv_proj intact and never mutating storage in place.
    # Unreferences ~7.70 GiB on Muse Spark PP7 (reclaimed by core's post-load
    # GC/drain) so balanced 7,8,8,8,8,8,8,7 PP8 partitioning gains min-stage KV
    # HBM instead of losing it. Restricted to restart-only PP>1 prefill;
    # automatically skipped on pp_size==1, non-prefill roles, PD role switch,
    # MLA/DSpark, DFlash2 megakernel, FP8 draft rewrite, and
    # SGLANG_TPU_PD_DECODE_DRAFT_PREFILL=1.
    SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS = EnvBool(False)

    # Comma-separated intermediate token buckets to omit from the PP dynamic
    # chunk ladder (e.g. "7168" to avoid a non-monotone SparseCore/MoE gather
    # cliff on Muse Spark PP8 where 7168 costs ~89.2 ms vs 8192's ~88.8 ms).
    # Empty (default) preserves every granularity-aligned bucket. Must match
    # across all PP ranks and cannot remove the minimum granule or top bucket.
    SGLANG_TPU_PP_SKIP_BUCKETS = EnvStr("")

    # Adaptive Hybrid PD on disaggregated Decode (Stateful-Helper P0 + Decode
    # local small-prefill). All knobs default OFF / Phase-1 simple thresholds
    # so baseline PD Decode is byte-identical when disabled.
    # Master switch: allow a disaggregated Decode worker to evaluate direct
    # local EXTEND requests (bootstrap_room is None) via
    # decide_hybrid_prefill_route() and reject with HTTP 409 +
    # X-Sglang-Offload-Prefill: 1 (zero TPU forward) on offload.
    SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL = EnvBool(False)
    # Max uncached suffix tokens for a warm local prefill when Decode is below
    # B_BUSY_GUARD (tokens).
    SGLANG_TPU_HYBRID_DECODE_T_LOCAL_MAX = EnvInt(4096)
    # Active decode batch size at or above which warm local prefill delta
    # tightens to T_BUSY_MAX to protect p90 interactivity (0 disables).
    SGLANG_TPU_HYBRID_DECODE_B_BUSY_GUARD = EnvInt(4)
    # Max uncached suffix tokens for a warm local prefill while
    # running_decode_bs >= B_BUSY_GUARD (tokens).
    SGLANG_TPU_HYBRID_DECODE_T_BUSY_MAX = EnvInt(2048)
    # Max already-queued local prefill tokens on Decode before new arrivals
    # offload to P0 (tokens).
    SGLANG_TPU_HYBRID_DECODE_Q_LOCAL_MAX = EnvInt(4096)
    # Minimum in-flight requests on P0 required before an idle Decode
    # (running_decode_bs == 0) absorbs a cold Turn-0 prompt locally.
    SGLANG_TPU_HYBRID_DECODE_P0_SPILL_INFLIGHT = EnvInt(4)
    # Max prompt length (tokens) an idle Decode may absorb on cold Turn-0 spill.
    SGLANG_TPU_HYBRID_DECODE_T_COLD_MAX = EnvInt(32768)
    # TP0-only periodic telemetry log cadence (evaluated requests; 0 disables).
    SGLANG_TPU_HYBRID_DECODE_LOG_EVERY = EnvInt(50)
    # Lossless host-side radix prefix-match accelerator: zero-copy read-only
    # prompt views, SIMD/memoryview RadixKey.match_at, and path-verified
    # O(depth) match_prefix caching with full component validator + LRU replay.
    SGLANG_TPU_FAST_RADIX_MATCH = EnvBool(True)
    # Fused single-pass (FULL, SWA) verified path replay inside fast_radix_match
    # (host-only, default False).
    SGLANG_TPU_FAST_RADIX_MATCH_V3 = EnvBool(False)

    # Host-only extend KV allocation fast path (hooks/fast_alloc_extend.py):
    # when ScheduleBatch metadata and ReqToTokenPool are both CPU-resident,
    # eliminates unused prefix_lens/extend_lens PJRT .to("tpu") uploads inside
    # alloc_for_extend and skips redundant req_to_token prefix self-copies for
    # continuing chunked_req rows. Off by default.
    SGLANG_TPU_FAST_ALLOC_EXTEND = EnvBool(False)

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
