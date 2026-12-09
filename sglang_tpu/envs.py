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
    # direct_compile: after a call, point each live KV-pool tensor at its donated
    # output (`.data`, compilation/tensor_rebind.py) instead of copy_ into it.
    # Same values; saves the per-tensor copy_ dispatch on the host.
    SGLANG_TPU_DIRECT_COMPILE_REBIND_KV = EnvBool(False)
    # direct_compile: launch through torch_tpu's pre-bound C++ runner
    # (tpu_torch_compile.make_compiled_runner, built once per executable) instead
    # of tpu_torch_compile.execute. Same executable and outputs; skips the per-call
    # pybind dispatch. RNG-updating graphs keep execute.
    SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER = EnvBool(False)
    # direct_compile: hand KV outputs back by replacing the pool's references
    # (set_state) for every tensor nothing but the pool holds; others still take
    # the REBIND_KV / copy_ path. Same pool contents; no per-tensor TPU dispatch.
    SGLANG_TPU_DIRECT_COMPILE_KV_SWAP = EnvBool(False)
    # With SGLANG_TPU_DIRECT_COMPILE_KV_SWAP: a leaner per-call handback (one timing
    # pair per call, weak references without callbacks) and, for pools that support
    # it, a cached list of state slots instead of rebuilding it in every
    # get_state/set_state. Same swap decisions and pool contents.
    SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN = EnvBool(False)
    # Debug: once per direct_compile executable, log the bound inputs that are
    # views, non-contiguous or offset (name, shape, stride, offset, is-view): each
    # can cost an eager as_strided before the launch. Log only.
    SGLANG_TPU_DIRECT_COMPILE_LOG_VIEW_INPUTS = EnvBool(False)
    # direct_compile launch plan (the DSV4.1 c4 verify binds 1309 inputs): use the
    # artifact's model-input tuple as the launch's static prefix instead of copying
    # it into a fresh list each call, and resolve the per-call tensor leaves with
    # getters prebuilt from their key paths (same type and shape checks). Keyed on
    # the identity of that tuple, which release/refresh/bind replace. KV state is
    # re-read from the pool every call. The same tensors reach the executable in
    # the same order; RNG-updating graphs keep the list path.
    SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE = EnvBool(False)
    # DSV4.1 direct tracer: bake the allow-listed small (< 64 KB) static model
    # tensors (mHC base/scale, norm weights, attention sinks, per-channel scales,
    # router bias) into every compiled graph as constants, so launches stop
    # binding them (bake_small_constants.py). Refuses online weight updates.
    SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS = EnvBool(False)
    # DFlash draft KV appender (direct tracer): drop draft-model tensors the
    # appender's graph never reads from its launch inputs. It lifts the whole
    # draft model but reads only the KV projections; released weight
    # placeholders (0-size) otherwise cost an eager view per launch.
    SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS = EnvBool(False)
    # Host heap (see host_heap_trim.py)
    SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED = EnvBool(True)
    # Seconds between periodic trims. 0 turns the periodic trim off.
    SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC = EnvFloat(0.0)
    # After the scheduler's post-warmup freeze (handle_freeze_gc), serve EnvField
    # reads of every plugin field and the hot compiled-op core fields from a memo
    # validated against the os.environ value object on each read; any Python
    # write to os.environ re-parses (env_freeze.py). Same values; read once.
    SGLANG_TPU_DSV41_FREEZE_ENV_READS = EnvBool(False)
    # DSV4.1 host Engram: gathers of at least MIN_ROWS table rows (extend-size
    # chunks) run torch.index_select on this many intra-op threads, capped at the
    # rank's CPU affinity set (engram_host.pack_rows). 0 keeps single-threaded NumPy.
    SGLANG_TPU_DSV41_ENGRAM_PACK_THREADS = EnvInt(0)
    # DeepSeek-V4.1: read the Engram tables from this directory (local or gs://)
    # instead of the checkpoint, each from the file of its checkpoint shard's name
    # (engram_mxfp4_convert --layout engram-only output); "" = the checkpoint.
    SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR = EnvStr("")
    SGLANG_TPU_DSV41_ENGRAM_PACK_THREADS_MIN_ROWS = EnvInt(8192)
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
    # Pallas lowering: a dynamic-bound fori_loop with unroll=1 lowers without
    # its zero-trip remainder scf.for, a second copy of the loop body that JAX
    # 0.11 emits next to a main loop that already covers every trip
    # (env_override.apply_pallas_fori_no_remainder). Same results bit for bit;
    # smaller kernels (MoE push decode -1.1 % per call on anvil). Kernels
    # recompile once since their Mosaic bodies change.
    SGLANG_TPU_PALLAS_FORI_NO_REMAINDER = EnvBool(False)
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
    # blocks' projection weights at load.
    SGLANG_TPU_ENABLE_H3_MEGAKERNEL = EnvBool(False)
    # H3 megakernel: rows a device the packed sequence pads to when a request
    # fits them (a multiple of 128). Unset: the kernel's padded_rows rule. With
    # SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE, 19200 at 2 devices runs
    # the 4 x 9,600 query and phase tiles with 2 x 19,456's key tiles
    # (minimax_h3/megakernel/op.py STRUCTURED_TILINGS).
    SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS = EnvInt(None)
    # H3 megakernel: shape the kernel's loops from each request's live length
    # on the host (kernel.stack static_structure): the narrowed last query tile
    # and cut key tile, and with no query tile of padding the dense walk. One
    # program serves every live length of a loop structure, at the row counts
    # it was checked at (minimax_h3/megakernel/op.py STRUCTURED_SHAPES); other row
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
    # levers that keep the bits, each at the row counts minimax_h3/megakernel/op.py
    # LEVER_SHAPES lists (minimax_h3/megakernel/hook.py DEFAULT_LEVERS). The key
    # grouping goes with the tiling, so it is a choice: at most one of
    # WIDE_KV: phase B moves and walks the keys two 2,048-key tiles at a time
    # (4,096-key DMAs and key steps, each run as the same 2,048- and 1,024-key
    # sub-blocks) at 8 x 4,864, 2 x 19,456 and 2 x 19,200 rows: half the key
    # steps, the same bits.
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
    # H3 megakernel tiling of the static-structure calls (with
    # SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE): Tiling bounds over each
    # call's own tiling (minimax_h3/megakernel/op.py structured_tiling), name=value
    # pairs separated by commas, spaces or "+", e.g. "block_q=4864+
    # block_kv_compute=1024+block_kv_compute_online=512". Fields in op.py
    # TILING_FIELDS. Bounds that change the key sub-blocks or the query tiles
    # change rounding; a tiling over VMEM fails at compile. Unset: none.
    SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING = EnvStr(None)
    # Launch-time xprof capture (see profile_auto.py): each stage once, without
    # /start_profile. Keep the step count small: each chip's trace is hundreds
    # of MB.
    SGLANG_TPU_ENABLE_PROFILE_AUTO = EnvBool(False)
    SGLANG_TPU_PROFILE_AUTO_STEPS = EnvInt(5)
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
    # Serving-time decode forwards of a dynamo-compiled decoder run only
    # Dynamo's differentiating guards (tensor shapes/dtypes and every guard
    # that failed during warmup) instead of the full guard set, once warmup
    # froze compilation with fail_on_recompile. Picks the same precompiled
    # graph; saves ~0.1-0.3 ms of host time per decode step.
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

    # DeepSeek-V4.1 under attention DP at attention TP 1: split the LM head over
    # the vocab across the ranks (models/deepseek_v41/vocab_parallel_head.py),
    # equal up to BF16 rounding; setups it cannot serve keep the whole head.
    SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD = EnvBool(False)
    # With the vocab-parallel head: hold the slice also in FP8 e4m3 with one FP32
    # scale per vocab row (quantized at load) and score per-row FP8-quantized head
    # rows against it (target verify + DSpark draft heads; the Markov head keeps
    # the BF16 slice). Halves the slice's streamed bytes. Numerics change (FP8):
    # GSM8K-gated.
    SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8 = EnvBool(False)

    # Speculative decoding
    # Route DFLASH/DSPARK to sglang_tpu.experimental.TpuBlockSpecWorker and MTP
    # and EAGLE3 to TpuChainSpecWorker; SGLANG_TPU_HOST_PADDING_NO_D2H also does.
    SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER = EnvBool(True)
    # Mixed prefill + verify DP steps (--enable-mixed-chunk + DSpark + attention DP):
    # one fused forward per step instead of a verify forward then an extend forward.
    SGLANG_TPU_MIXED_VERIFY_FUSED = EnvBool(False)
    # Fused mixed steps may also use the next token bucket when it is at most
    # 128 rows above the prompt's (e.g. 1152 over 1024; needs it in
    # --tpu-compile-tokens); otherwise verify rows mix only into slack.
    SGLANG_TPU_MIXED_VERIFY_FINE_BUCKET = EnvBool(False)
    # Every N verify steps, TP ranks compare a digest of their committed tokens and
    # raise on mismatch: hash_uniforms replaces the accept broadcast. 0 disables.
    # Steps, not seconds, so every rank joins the same all-gather; ~1 min at bs 1.
    SGLANG_TPU_SPEC_RANK_CHECK_INTERVAL = EnvInt(8192)
    # TpuBlockSpecWorker's candidate acceptance by block verification (Sun et al.
    # 2024, Algorithm 2) instead of token-wise rejection; lossless either way.
    SGLANG_TPU_SPEC_BLOCK_VERIFICATION = EnvBool(False)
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
    # Pipeline prefill: each stage registers its share of the closing transfer
    # at the final chunk's launch, the last stage once its tokens are copied.
    SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE = EnvBool(False)

    # Pipeline parallelism: hand activations between stages point to point
    # (isend/irecv, pp_buffered.py) instead of the lockstep collective-permute wave.
    SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF = EnvBool(False)
    # Buffered hand-off: forwards a stage may queue for sending before it blocks.
    SGLANG_TPU_PP_BUFFERED_SEND_DEPTH = EnvInt(2)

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

    # TPU PD KV transfer (disaggregation/tpu/conn.py)
    # Transfers between logged latency summaries; 0 disables.
    SGLANG_DEBUG_TPU_KV_STATS_EVERY = EnvInt(100)
    # Issue the prefill D2H asynchronously; 0 keeps the synchronous batched D2H.
    SGLANG_TPU_KV_ASYNC = EnvBool(True)
    # Parallel PUSH streams per transfer on each TP rank; values below 1 mean 1.
    SGLANG_TPU_KV_CHANNELS = EnvInt(2)

    # Multi-host node normalization (node_normalization.py)
    # Discovery store port; unset uses the --dist-init-addr port plus one.
    SGLANG_TPU_TOPOLOGY_BOOTSTRAP_PORT = EnvInt(None)

    # Pipeline-parallel prefill chunking
    SGLANG_TPU_PP_DYNAMIC_CHUNKS = EnvBool(True)
    SGLANG_TPU_PP_CHUNK_SLACK = EnvFloat(0.1)
    # A fixed step target in ms, raised to the prefix-free top-bucket step when
    # that is slower; unset sizes it from the top bucket plus the slack.
    SGLANG_TPU_PP_CHUNK_TARGET_MS = EnvFloat(None)

    # PD disaggregation tracing
    SGLANG_TPU_ENABLE_DISAGGREGATION_PERFETTO_TRACING = EnvBoolWithAlias(
        False, deprecated_name="SGLANG_ENABLE_PERFETTO_TRACING"
    )

    # Compilation, kernels, sampling and profiling
    SGLANG_TPU_CHECK_RECOMPILATION = EnvBool(False)
    # Also attribute eager compiles to sglang source lines. ~9 us per eager op.
    SGLANG_TPU_CHECK_RECOMPILATION_SITES = EnvBool(False)
    # DeepSeek-V4.1 attention metadata: also read the device positions / request
    # rows the host mirrors replace and raise if they differ (debug; adds the reads back).
    SGLANG_TPU_DSV41_CHECK_HOST_METADATA = EnvBool(False)
    # Debug: also read DSV4.1 extend positions back from the device and raise if
    # the host-built positions differ.
    SGLANG_TPU_DSV41_CHECK_HOST_POSITIONS = EnvBool(False)
    # Upload the DSV4.1 per-forward attention metadata as one buffer per dtype
    # (fields become device views) instead of one copy per field.
    SGLANG_TPU_DSV41_PACKED_METADATA = EnvBool(False)
    # Pass the packed metadata buffers to the compiled forward as plain arguments
    # and slice the fields inside the graph: TorchTPU re-materializes each view
    # argument on every call.
    SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS = EnvBool(False)
    # Under a server-wide deferring eager mode (DEFER_AND_FUSE), launch a forward's
    # prep (local non-padded count, padding, DP counts, id clamp, embedding) as one
    # program at the end of prepare_forward_batch (only its still-deferred outputs),
    # instead of whatever else is pending at the forward's execute. Graph precompile
    # replays it: it launches its dummy batch's source fields (serving's are
    # buffers, not folded constants), then derives the rest in serving's order, so
    # startup compiles the prep programs serving runs.
    SGLANG_TPU_DSV41_LAUNCH_PREP_CUT = EnvBool(False)
    # A HOST_PADDED (spec worker) extend keeps its prompt tokens on the host and
    # pads its per-request rows from their host mirrors (orig_seq_lens, which
    # direct compile ignores, is dropped), so the device sees bucket shapes only,
    # not programs keyed by the prompt length or request count. Graph precompile
    # takes the same host path for its extend dummies.
    SGLANG_TPU_DSV41_HOST_PAD_PREP = EnvBool(False)
    # On top of LAUNCH_PREP_CUT + HOST_PAD_PREP (refused otherwise), each its own
    # item: EXTEND_SAMPLE_CUT launches an unseeded temperature-only extend's folded
    # hidden gather and temperature softmax as bucket-keyed programs warmup builds
    # (a numerics item: it splits the softmax from the draw's fusion);
    # EXTEND_STAGE_CUT launches an extend's Engram hash and history commit right
    # after the stage (bitwise).
    SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT = EnvBool(False)
    # The DSpark spec worker relays its FutureMap rows (new seq lens, bonus tokens)
    # at the batch bucket, padded rows in private scratch rows, instead of at the
    # live request count, and launches the relay, its bucket-state gather, the
    # Engram commit and the live mask as their own programs warmup builds per bucket
    # (experimental/speculative/relay_pad.py). Refused outside the DSpark DP8 deployment.
    SGLANG_TPU_DSV41_RELAY_PAD = EnvBool(False)
    SGLANG_TPU_DSV41_EXTEND_STAGE_CUT = EnvBool(False)
    # A DSpark verify reads and writes the request-window SWA rings directly, as
    # decode does, instead of copying history into extend workspace pages.
    SGLANG_TPU_DSV41_VERIFY_SWA_RING = EnvBool(False)
    # DeepSeek-V4.1 SWA publish: sort and pair a forward's write records once,
    # in its first layer, instead of in every layer.
    SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN = EnvBool(False)
    # With SWA_PUBLISH_PLAN: the SparseCore writer gathers each token pair's two
    # value rows and packs them itself (paged_swa._write_planned_sc), so a
    # layer's publish runs one TensorCore widen instead of the pad / gather /
    # pack / mask broadcast. Same words in the same rows (bitwise).
    SGLANG_TPU_DSV41_SWA_SC_PACK = EnvBool(False)
    # DeepSeek-V4.1 request window: size an extend's SWA row moves to the rank's
    # request slots instead of the fixed extend batch (torch_compile_max_bs).
    SGLANG_TPU_DSV41_SWA_PLAN_TRIM = EnvBool(False)
    # DeepSeek-V4.1 request window: move an extend's SWA window (ring history in,
    # chunk tail out) as whole 64-token page copies instead of per-row records in
    # every layer's SWA publish.
    SGLANG_TPU_DSV41_SWA_PAGE_MOVES = EnvBool(False)
    # DeepSeek-V4.1 G-B-lite (SGLANG_TPU_DSV41_MHC_QA_EPILOGUE): apply the kv RoPE in
    # the boundary's qa_chain epilogue instead of a separate RoPE call per layer.
    SGLANG_TPU_DSV41_QA_KV_ROPE = EnvBool(False)
    # DeepSeek-V4.1 G-B-lite boundary kernel: issue the qa weight after the input
    # copies, run the qa epilogue (all chunk waits, then its dots) before the gate
    # projection. Bitwise identical; kernel A/B -1.5..-4.4 us/call at 6..96 rows.
    SGLANG_TPU_DSV41_MHC_QA_OVERLAP = EnvBool(False)
    # DeepSeek-V4.1 fused Q-B projection + RoPE (qb_rope): also admit the 6- and
    # 12-row verify buckets (bitwise equal to the unfused XLA wq_b + RoPE path).
    SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS = EnvBool(False)
    # With the fused qb_rope path: in forwards of at most 16 rows per rank, the two
    # ranks on a chip each run Q-B + RoPE for half the heads over both cores' rows
    # and swap results (models/deepseek_v41/qb_rope_pair.py, kernels/chip_pair.py).
    # Bitwise equal to qb_rope. Needs attention DP over the world at attention TP 1,
    # two ranks per chip; the 6/12-row buckets also need
    # SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS (they must take the fused path first).
    # Compiled forwards only. False builds nothing.
    SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT = EnvBool(False)
    # With the fused qb_rope path: keep a load-time copy of each layer's first 4 wq_b
    # head pairs ([1280, 4096] FP8, +0.21 GB per rank) that XLA stages into VMEM
    # ahead of a decode call (<= 64 rows, one tile), so the kernel does not wait on
    # their weight DMAs. In chip-pair mode the copy is this rank's half's first
    # pairs and only the pair op reads it.
    # The 6/12-row verify buckets also need SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.
    # Same values; models/deepseek_v41/qb_rope_head.py.
    SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD = EnvBool(False)
    # DSV4.1 CSA2: one packed scalar-prefetch operand; sink, RoPE rows and main
    # scales stay in HBM for the kernel to DMA (bitwise identical).
    SGLANG_TPU_DSV41_CSA2_PACKED_OPERANDS = EnvBool(False)
    # DSV4.1 spec device rows: one host-to-device copy per metadata build.
    SGLANG_TPU_DSV41_PACKED_ROW_UPLOAD = EnvBool(False)
    # DSV4.1 spec device rows (packed upload): reuse a forward's host row layout and its
    # upload while the batch layout repeats (steady decode). _CHECK_EVERY > 0 rebuilds
    # every Nth hit and raises if the cached layout differs (debug).
    SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE = EnvBool(False)
    SGLANG_TPU_DSV41_ROW_LAYOUT_CACHE_CHECK_EVERY = EnvInt(0)
    # DSV4.1 spec device rows: build the position-dependent metadata fields of a
    # draft / verify forward (_device_row_fields; not request-window forwards) as one
    # compiled op per bucket instead of ~60 deferred eager ops. Same ops, bitwise.
    # For the block spec worker (DSpark / DFlash) with the startup precompile and
    # the direct tracer: it freezes the warmed keys before serving; later keys
    # take the traced build.
    SGLANG_TPU_DSV41_DEVICE_ROWS_COMPILED = EnvBool(False)
    # DSV4.1: the upstream Rust radix TreeCore with its native core on the host
    # (sglang_tpu/rust_tree_core.py) instead of the Python TreeCore.
    SGLANG_TPU_DSV41_RUST_TREE_CORE = EnvBool(False)
    # A prebuilt mem_cache extension file (for the image's Python and torch) to import
    # as the Rust TreeCore module; TPU images carry no Rust toolchain to build it.
    SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION = EnvStr(None)
    # Refuse the prebuilt extension unless its sha256 matches (pin the staged file).
    # Required whenever _EXTENSION is set: an unpinned extension is refused.
    SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256 = EnvStr(None)
    # The Rust TreeCore must serve (implies the gate): where it cannot (missing or
    # mismatched extension, an incompatible cache, or a non-rust backend selection),
    # startup fails instead of falling back to the Python TreeCore.
    # For benchmark recipes that measure Rust.
    SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED = EnvBool(False)
    # Rust TreeCore: a waiting request's SchedulePolicy.calc_priority match is
    # reused in the next pass while no tree change since can alter it; the native
    # core applies only the match's side effects (sglang_tpu/calc_priority_held_match.py).
    # Exact. Needs an extension with touch_match_path (else inactive, logged).
    SGLANG_TPU_CALC_PRIORITY_HELD_MATCH = EnvBool(False)
    # Debug: check every held reuse against a read-only native walk; raise on a mismatch.
    SGLANG_TPU_CALC_PRIORITY_HELD_MATCH_VERIFY = EnvBool(False)
    # DSV4.1 spec device rows: build the verify SWA ring table on the device
    # instead of on the host plus an upload ([B, context / 64] int32).
    SGLANG_TPU_DSV41_DEVICE_RING_TABLE = EnvBool(False)
    # DSV4.1 attention DP: run the id clamp of a decode / spec forward's outside-graph
    # embedding as one program, not 5, so the eager programs between the verify and
    # the drafter stay under PJRT's 32 in flight. The embedding gather stays apart.
    SGLANG_TPU_DSV41_FUSED_ID_CLAMP = EnvBool(False)
    # DSV4.1 DSpark greedy draft: the compiled draft block program also returns the
    # verify tokens [r, d_1..d_N] (its input row 0 is r), so the spec worker skips
    # the separate build_verify_tokens launch (draft_verify_tokens.py).
    SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS = EnvBool(False)
    # DSV4.1 spec slot tables: gather page columns only up to the batch's KV-length
    # bound (plus a page); the rest stay the null page. _CHECK raises instead of
    # rebuilding when a forward needs more positions than were gathered.
    SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES = EnvBool(False)
    SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES_CHECK = EnvBool(False)
    # DSV4.1 spec slot tables (prebuilt by slot_metadata.prepare): reuse a backend's
    # host + uploaded tables across steps while their inputs (slots, gathered page
    # starts, table shape) hold the same values; rebuild otherwise. Also skips
    # torch.unique in the table build when the host slots are distinct.
    SGLANG_TPU_DSV41_SLOT_TABLE_CACHE = EnvBool(False)
    # With SLOT_TABLE_CACHE: decide a cached entry's hit / stale by comparing its
    # page starts with NumPy views of the host req_to_token rows instead of a
    # torch gather + torch.equal (no copy, no torch op dispatch). Same values
    # compared, same decisions; anything NumPy cannot alias takes the torch check.
    SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK = EnvBool(False)
    # DSV4.1 spec draft / verify metadata (init_forward_metadata, "Stage B"): when a
    # forward takes the compiled device-row build on a cached row layout and its
    # prebuilt slot tables, keep that per-request plan (the matched tables, the row
    # layout and its upload, the row op's lifted inputs, layout string and
    # specialization) per backend; the next forward with the same slots, bucket,
    # tables object and unchanged guarded inputs only calls the row op on its
    # positions / cache slots. Host only, same values and launches; any other
    # forward takes the full build (DSV41TPUAttnBackend._memo_forward_metadata).
    SGLANG_TPU_DSV41_STAGEB_MEMO = EnvBool(False)
    # Debug: every N memo hits also run the full build and raise if its plan differs.
    SGLANG_TPU_DSV41_STAGEB_MEMO_CHECK_EVERY = EnvInt(0)
    # Spec step: build the slot-only attention metadata of the draft and verify
    # forwards before the blocking length read / draft-token read (slot_metadata.py).
    SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA = EnvBool(False)
    # SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token: run the simulated accept (the
    # target's token per verify row from its full-vocab logits or top-k ids, forced
    # accept length, bonus, finalize) as one compiled program warmed per bucket, instead
    # of eager ops that compile per shape on first use. Same ops, bitwise-identical results.
    SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED = EnvBool(False)
    # DIAGNOSTIC only (never a served recipe): with SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed,
    # the committed simulated tokens follow this comma list of token ids, cycled by
    # (row, commit position) across each bucket's draft and bonus slots (e.g.
    # "0,0,0,0,0,0,0,5,5,5" mimics a MASK-heavy placeholder stream). Empty = the
    # constant id 100 (today's behaviour). The tensors are uploaded data, never baked.
    SGLANG_TPU_DSV41_SIM_FIXED_TOKEN_IDS = EnvStr("")
    # DSpark: apply the queued Engram verify commits right after the spec step's
    # sequence-length read, when the host has already waited for the previous verify.
    SGLANG_TPU_DSV41_FLUSH_ENGRAM_AT_LENGTH_READ = EnvBool(False)
    # Host Engram flush: read the 64-bit commit and draft-token tensors in one
    # device-to-host transfer too, not one transfer each.
    SGLANG_TPU_DSV41_ENGRAM_BATCH_INT64 = EnvBool(False)
    # Engram layers looked up from a table split over the attention-DP ranks in HBM
    # (models/deepseek_v41/engram_hbm.py) instead of host-packed rows: "off",
    # "first" for the first Engram layer, or "all" for every Engram layer (needs
    # SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH; a verify then reads nothing from the
    # host, and the KV pool gets the HBM left after both tables). Needs attention
    # TP1 with DP = EP = world.
    SGLANG_TPU_DSV41_ENGRAM_HBM = EnvStr("off")
    # Largest padded token bucket an HBM Engram layer serves from HBM; bigger
    # (extend / mixed) steps keep the host pack, which overlaps prefill. 64 is the
    # largest c4..c16 verify bucket per rank.
    SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS = EnvInt(64)
    # With SGLANG_TPU_DSV41_ENGRAM_HBM=first or all: hash a verify's HBM-layer ids on
    # the device from a device copy of the Engram history (engram_mirror.py),
    # without reading the draft tokens back for those layers.
    SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH = EnvBool(False)
    # With SGLANG_TPU_DSV41_ENGRAM_HBM=all: keep the Engram n-gram history on the
    # device as its only copy (engram_device_history.py); decode, extend and
    # verify hash and commit there, with no host history, flush or upload. Needs
    # SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS at or above the largest token bucket.
    SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY = EnvBool(False)
    # With ENGRAM_HBM_DEVICE_HISTORY: serve the fused mixed prefill + verify forward
    # (SGLANG_TPU_MIXED_VERIFY_FUSED) from the device history. Prompt rows hash from
    # their host token windows and commit their tails; verify rows hash against the
    # unchanged history and commit only their accepted tokens (commit_verify), as
    # the host stage_mixed does. Same hash ids and history as the host path.
    SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED = EnvBool(False)
    # With the device Engram history: upload host inputs of a staged forward (an
    # extend's scheduler rows) without waiting for the queued programs; the
    # blocking copy held the extend's launch behind the in-flight verify. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD = EnvBool(False)
    # DSV4.1 CSA2 SparseCore KV gather: subcores past the last real query row
    # skip their gathers and writes, and the gathered words / scales are exactly
    # T x 512 rows instead of padded to a whole subcore wave (16,384 ids: 81 %
    # padding at T=6). Same real rows; less SparseCore DMA and HBM writes.
    SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS = EnvBool(False)
    # DSV4.1 fused Q-B + RoPE: write exactly the real token rows for any token
    # count (the ragged last tile copies its whole 8-row tiles, then the rest),
    # not only multiples of 8, so T=6/12 skip the [32] -> [T] slice of Q.
    SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS = EnvBool(False)
    # DSV4.1 CSA2 kernel: queue the first tiles' DMAs in the order they are
    # waited for (tile 0's query, SWA pages and metadata, its KV, then tile 1's
    # SWA pages ahead of tile 1's query and KV), and wait tile 0's KV only before
    # its unpack (no KV owner). Same outputs, shorter decode-call prologue.
    SGLANG_TPU_DSV41_CSA2_ORDERED_PROLOGUE = EnvBool(False)
    # DeepSeek-V4.1 CSA2 attention: padding rows (past the last request) get no
    # query tile; the kernel zeroes them in the attention output by DMA and leaves
    # them unspecified in the KV owner. Request rows run the
    # same tiles, so outputs are bitwise unchanged. Read at trace time.
    SGLANG_TPU_DSV41_CSA2_PADDING_DMA = EnvBool(False)
    # DeepSeek-V4.1 under attention DP: gather token embeddings inside the compiled
    # target and draft forwards with an exact row-DMA kernel instead of an eager
    # embedding program before each forward. Bitwise. Read at policy init.
    SGLANG_TPU_DSV41_EMBED_ROWS = EnvBool(False)
    # Validation: at install, compare the row-gather kernel with an eager gather on
    # the real table on every rank and log mismatching rows.
    SGLANG_TPU_DSV41_EMBED_ROWS_CHECK = EnvBool(False)
    # EMBED_ROWS applies to graphs of at most this many (padded) tokens: decode /
    # verify buckets; larger extends keep the eager lookup.
    SGLANG_TPU_DSV41_EMBED_ROWS_MAX_TOKENS = EnvInt(384)
    # DSV4.1 CSA2 attention ops: take the inverse-RoPE rotation built once per
    # forward and RoPE table instead of gathering the table rows in every op.
    # Same values.
    SGLANG_TPU_DSV41_CSA2_SHARED_ROPE_ROWS = EnvBool(False)
    # With the device Engram history: cast a forward's device-resident request
    # slots, token ids and positions to int32 as one fused program
    # (fused_eager_ops) instead of one program per cast. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS = EnvBool(False)
    # With the device Engram history: a TARGET_VERIFY's Engram stage (the int32
    # casts of its request slots, token ids and positions, then the hash op) runs
    # as one compiled program per verify bucket, compiled by the TARGET_VERIFY
    # warmup, instead of four eager casts and an eager custom-op call. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED = EnvBool(False)
    # With ENGRAM_STAGE_COMPILED: the program returns each Engram layer's staged
    # words as its own output buffer instead of one [L, T * C] output unbound
    # into views after it, which the verify launch materialized with an eager
    # as_strided program. Same words.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_LAYER_OUTPUTS = EnvBool(False)
    # Needs ENGRAM_STAGE_COMPILED: a TARGET_VERIFY's compiled stage is traced into
    # the verify forward's own program (one launch fewer per verify, every rank)
    # instead of running as a program before it; the forward carries the stage
    # inputs on its attention metadata. Chosen once per process and by mode and
    # bucket, never per call; decode, extend, mixed and declined processes keep
    # the separate stage (which ENGRAM_STAGE_LAYER_OUTPUTS still shapes). Same ids.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY = EnvBool(False)
    # With MXFP4 HBM Engram: gather the (packed) shard rows on the SparseCore
    # (ragged_gather_v2) instead of an XLA gather, which the serving flag
    # --xla_tpu_offload_gather_to_sparsecore=false keeps on the TensorCore.
    # Implies the packed layout. Same outputs.
    SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER = EnvBool(False)
    # SC_GATHER only for lookups of at least this many hash rows per rank (a
    # program's static token count): below it the SparseCore's fixed cost loses.
    SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS = EnvInt(256)
    # Spec step: skip the step's sequence-length read; the DSV4.1 draft and verify
    # metadata build their position-dependent rows on the device (device_rows.py).
    SGLANG_TPU_SPEC_DEVICE_ROWS = EnvBool(False)
    # Verify-row selection guards for a multi-cycle device-resident chain:
    # a row whose offset into its candidate window is negative or would pass the
    # window end gets cache_loc 0 (a dead write) instead of being clamped onto an
    # earlier slot, the clamp bound is the window minus the block (not half the
    # window), and select_verify_rows zeroes the cache_locs of rows a live_mask
    # marks dead. Identical results whenever every live row is inside its window,
    # which today's one-commit lag guarantees.
    SGLANG_TPU_SPEC_ROW_GUARDS = EnvBool(False)
    # DSpark with a per-request draft SWA ring (DeepSeek-V4.1): commit's draft SWA
    # write rows come from the verify rows' device positions (ring_rows(slot,
    # position), one compiled op) instead of a host [bs, 2 * cap] ring window built
    # from seq_lens_cpu and uploaded every cycle. Same rows.
    SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS = EnvBool(False)
    # Spec decode: keep the spec worker's device integer tensors int32 (verify
    # window, carried seq lens and bonus tokens, draft and accept tokens, relay
    # buffers and indices, embedding ids), not int64. XLA on TPU splits every s64
    # program input into two 32-bit halves and recombines every s64 output, a
    # custom call each (about 70 us per c4 cycle on the owner rank). Same values;
    # the worker checks at init that the KV pool and context fit int32.
    SGLANG_TPU_DSV41_EAGER_INT32_INPUTS = EnvBool(False)
    # Reuse an idle DP rank's all-padding spec step inputs per batch bucket
    # instead of rebuilding and uploading them every step (base_spec_worker.py).
    SGLANG_TPU_SPEC_IDLE_INPUT_CACHE = EnvBool(False)
    # DSpark block spec worker (DeepSeek-V4.1): upload the verify window and the
    # committed base as one [pbs, 2 * cap + 1] int64 tensor (the base as its last
    # column) instead of two, and split it inside the compiled verify-row select
    # (select_verify_rows_packed). One padded H2D fewer per busy step; same rows.
    # Other spec workers fall back (logged once).
    SGLANG_TPU_DSV41_VERIFY_INPUT_PACK = EnvBool(False)
    # DSpark block spec worker with VERIFY_INPUT_PACK (DeepSeek-V4.1): one compiled
    # op at step start (select_step_rows_packed) returns the verify rows, the draft
    # block inputs and, with SPEC_DEVICE_DRAFT_RING_ROWS, commit's draft ring rows,
    # instead of three programs (select_verify_rows_packed, build_draft_block_inputs,
    # draft_ring_rows). The idle step builds them once per cached bucket. Same
    # values; other workers keep the three ops (a block-worker subclass that does
    # not opt in, or VERIFY_INPUT_PACK off, logs why once).
    SGLANG_TPU_DSV41_STEP_START_ROWS = EnvBool(False)
    # DSpark block spec worker (DeepSeek-V4.1): commit's compiled draft KV writer
    # also returns the accepted tokens and accept lengths packed into one int64
    # tensor (the step's kv_fence_tail), and the result-copy worker issues that
    # one D2H instead of one per field plus the tail, then splits host views
    # (experimental/speculative/packed_result.py). Same host values. Other
    # workers, non-DSpark and no async copy worker fall back (logged once).
    SGLANG_TPU_DSV41_PACKED_RESULT_D2H = EnvBool(False)
    # Copy the KV-fence draft tail to host synchronously on the result-copy thread
    # instead of non_blocking. A failed non_blocking D2H is only logged by torch_tpu
    # and does not fail the copy event, so copy_done could cover a draft KV write that
    # never confirmed and the KV free fence could free its pages. The tail is a few
    # int64s and the copy runs off the scheduler thread. Default off until measured.
    SGLANG_TPU_SYNC_DRAFT_TAIL_D2H = EnvBool(False)
    # Spec step: read the verify input's host lengths once per step and answer the
    # KV length bounds / sums / prefix lists from those ints (fresh tensors per
    # call), and reuse the sampled-row filter flags while the host sampling params
    # are unchanged (experimental/speculative/host_input_memo.py). Host only.
    SGLANG_TPU_SPEC_HOST_INPUT_MEMO = EnvBool(False)
    # Cache hybrid_arch.mambaish_config per model config instead of re-probing the
    # hybrid configs on every forward (hooks/config_probe_cache.py).
    SGLANG_TPU_MAMBAISH_CONFIG_CACHE = EnvBool(False)
    # Spec step: run the post-verify tail's eager glue as bucket-keyed compiled programs
    # (compiled-tail regions; the DSV4.1 device-owned Engram commit inputs first).
    SGLANG_TPU_SPEC_COMPILED_TAIL = EnvBool(False)
    # Keep one device copy per DP token-count row of the bucket-padded spec
    # forwards instead of uploading two per forward (decoder_compile_policy.py).
    SGLANG_TPU_DP_COUNT_CACHE = EnvBool(False)
    # Build the attention-DP device token counts of a bucket-padded decode / spec
    # forward inside its padding program (compiled_forward_shim), not as two more.
    SGLANG_TPU_FUSED_DP_COUNTS = EnvBool(False)
    # DSV4.1 spec forwards: skip prepare_mlp_sync_batch's two DP-count uploads into
    # the DP_COUNT_CACHE tensors, which already hold those values; a host check falls
    # back to the upload on any difference (hooks/skip_dead_dp_uploads.py).
    SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS = EnvBool(False)
    # Spec verify forward: skip init_new's two dead DP-count uploads and reuse the
    # host sources of prepare_mlp_sync_batch's count copies (hooks/mlp_sync_cache.py).
    SGLANG_TPU_NATIVE_MLP_SYNC_CACHE = EnvBool(False)
    # With the above: one device copy per verify bucket's global
    # num_token_non_padded instead of an upload per verify (hooks/mlp_sync_cache.py).
    SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE = EnvBool(False)
    # Debug: also build each device-row forward's metadata on the host from read-back
    # rows and raise if any field differs (adds the reads back).
    SGLANG_TPU_SPEC_DEVICE_ROWS_CHECK = EnvBool(False)
    SGLANG_TPU_ALLOW_SPEC_RECOMPILE = EnvBool(False)
    # Serve input (prompt) logprobs on the compiled backend. Opt-in because it
    # is not free for anyone else: the compiled extend must return every prefill
    # row (CaptureHiddenMode.FULL), and capture_hidden_mode is part of the
    # graph's guard, so the mode is a property of the warmed variant rather than
    # of the request. Off keeps the extend graph and the serving path exactly as
    # they are today, and a request asking for prompt logprobs is rejected.
    SGLANG_TPU_ENABLE_PROMPT_LOGPROB = EnvBool(False)
    # Decoder SWA bounded replay row rule (models/deepseek_v41/decoder_replay.py):
    # "chunk" (default: each extend's last window, core late_layer_tail_layout,
    # as GPU SGLang) or "prompt" (each prompt's last window; vLLM-TorchTPU CED).
    SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS = EnvStr("chunk")
    # Decoder SWA bounded replay: bring the decoder rows back to the full layout
    # by a gather over a host-built inverse map (default) rather than a scatter.
    # 0 keeps the scatter (for A/B only).
    SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER = EnvBool(True)
    # G-B-lite (models/deepseek_v41/qa_chain_op.py): MoE -> attention mHC seams of
    # single-tile batches (<= 128 rows) also run the next layer's wqkv_a + q/kv
    # RMSNorm in the boundary kernel; the mHC dispatch calls it before #2411's
    # shifted boundary. Off keeps the dispatch on #2411 / the original path.
    SGLANG_TPU_DSV41_MHC_QA_EPILOGUE = EnvBool(False)
    # mHC boundary dispatch: rows up to this go to the G-B-lite chain (when it
    # applies), larger rows to the shifted mHC kernel (96..8192), else the original.
    SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS = EnvInt(128)
    # Shifted mHC boundary kernel (ops/mhc.py) for 96..8192-row seams, target and
    # DSpark draft. On by default; a recipe can turn it off per concurrency. The
    # packed mix weight is still built at load (the G-B-lite chain reads it).
    SGLANG_TPU_DSV41_SHIFTED_MHC = EnvBool(True)
    # Smallest seam the shifted mHC boundary takes. 96 is upstream's measured floor
    # (#2411/#2475). A lower floor is opt-in: seams under 96 rows are then padded
    # to a multiple of 16 inside the op; seams of 96+ rows must be multiples of 16.
    SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS = EnvInt(96)
    # Shifted mHC seams of even, non-16-multiple rows up to one 128-row tile
    # (c4 verify: 6/12/18/24) run unpadded: the kernel stages the rows in VMEM
    # instead of wrapper row pads, 128-lane gate pads and output slices.
    SGLANG_TPU_DSV41_MHC_SIX_ROWS = EnvBool(False)
    # The TPU mhc_combine (hc_mult 4, BF16 streams) sums the four D-wide column
    # slices in XLA's reduce order instead of reducing an FP32 [T,4,D] view, which
    # costs a relayout of the whole residual.
    SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE = EnvBool(False)
    # DSpark greedy Markov drafts with the head, w1 and w2 split over the vocab
    # across the attention-DP ranks (models/deepseek_v41/markov_shard.py): each
    # rank reads 1/W of the tables per step instead of all of them. Needs the
    # vocab-parallel LM head.
    SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD = EnvBool(False)
    # With MARKOV_SHARD: fewer collectives per draft step, bitwise identical drafts. The latent
    # row comes from the replicated w1 the head already holds (a local gather replaces the
    # one-owner psum), and the step's (max, argmax) exchange is one all-to-all, not two.
    SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES = EnvBool(False)
    # With FEWER_COLLECTIVES, do not pass the Markov op the w1 slice it never reads
    # (markov_shard._drop_w1_slice): the slice operand made every DSpark draft block
    # compile take direct_compile's retain-on-missing-input fallback.
    SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE = EnvBool(False)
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
    # Precompile the exponential-race draw at every extend sampling bucket (full
    # vocabulary and gathered top-k width) ahead of the spec worker's sampler
    # warmup, so those draws run the compiled program instead of compiling the
    # eager one at serving time. Same per-row distribution; different draws.
    SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS = EnvBool(False)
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
    # keeping Full-first reclaim).
    SGLANG_TPU_UNIFIED_HICACHE_SWA_SHARE = EnvFloat(0.3)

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
    # Megakernel attention: a softmax stream past the request's last chunk skips its iteration
    # (MKConfig.attn_skip_idle_streams); and, with SWA chunks set, a full-attention layer's last
    # chunk is masked by key column only (MKConfig.attn_col_mask).
    SGLANG_TPU_MUSE_MK_ATTN_SKIP_IDLE = EnvBool(False)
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
    # EP decode paradigm: gather (EP, rows replicated) | a2a (SP + EP, rows sharded) |
    # mixed (gather up to 128 rows, a2a above).
    SGLANG_TPU_MUSE_MK_EP_ARM = EnvStr("gather")
    # a2a arm: up to this many rows, pool / unpool read a 1/tp column slice of the weights for
    # every row (8 instead of 64 MiB per layer); above it, gathering every row costs more. 0: off.
    SGLANG_TPU_MUSE_MK_EP_COL_POOL_MAX_ROWS = EnvInt(16)
    # EP megakernel without Pallas bounds checks.
    SGLANG_TPU_EP_NO_BOUNDS = EnvBool(False)
    # Decode megakernels (TP and EP): rows up to which global-layer chunk loops are hoisted
    # per global layer. 0 (default): one shared loop with tree-walk KV refill, which keeps
    # the loops in IMEM overlays (q8 32k: TP -3 to -6.5%); 64 restores the previous hoisting.
    SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS = EnvInt(0)
    # DeepSeek-V4.1 Flash (text, attention DP == EP == world, FP4 experts): run
    # the routed experts of every top-k MoE layer through fused_ep_moe_v2 on
    # this rank's own rows, without the DP gather/scatter and post-experts
    # all-reduce (models/deepseek_v41/fused_ep_op.py). Needs
    # SGLANG_SHARED_EXPERT_TP1=1 (checked at startup). Read when the plugin
    # hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_FUSED_EP = EnvBool(False)
    # Indexer candidate publication: the Pallas block-max kernel reads each row tile's
    # scores only up to its longest row (outputs unchanged) and serves the verify
    # publishing tiles at the 1M width (PUBLISH_BLOCK_MAX_CLAMPED_CONFIG).
    SGLANG_TPU_DSV41_PUBLISH_CLAMP = EnvBool(False)
    # With PUBLISH_CLAMP: also clamp the prefill publishing tiles (the full clamp).
    SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL = EnvBool(False)
    # Decode indexer: compact selected ids inside select_fp8_indexer_jax, skipping
    # the sort where block top-k already returns ascending -1-padded ids (bitwise).
    SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT = EnvBool(False)
    # With IDX_BLOCK_COMPACT: the pipelined streaming top-k path (prefill) also skips the
    # compact_ids sort. streaming_topk(unordered) already returns a valid prefix (winners,
    # then -1), the same set as the sorted ids but in scan order, so CSA2 accumulates in a
    # different order: same-set exact, not bitwise (needs the GSM8K gate). Default off.
    SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT = EnvBool(False)
    # DSV4.1 indexer decode: the dense scorer also reduces block maxima, which
    # the maxima-based block top-k consumes (and folds for the 1M publishing layer).
    SGLANG_TPU_DSV41_IDX_MAXIMA = EnvBool(False)
    # Which IDX_MAXIMA sites engage: "all", "block_topk" (512K plain decode layers)
    # or "folded_1m" (the 1M publishing layer), for per-site attribution.
    SGLANG_TPU_DSV41_IDX_MAXIMA_SITES = EnvStr("all")
    # IDX_MAXIMA engages only for programs of at most this many rows (verify
    # buckets); extend programs keep the default selection.
    SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS = EnvInt(384)
    # DeepSeek-V4.1 indexer: a decode/verify program whose rows exceed the untiled
    # score cap (2^27 elements / width: 128 rows at the 1M publisher, 256 at 512K) keeps
    # the pipelined (maxima / block top-k) path: rows become the largest divisor of T
    # that fits the cap and is a multiple of the query chunk, instead of a ragged split
    # that falls back to the serial (sorting, streaming top-k) path.
    SGLANG_TPU_DSV41_IDX_EVEN_ROWS = EnvBool(False)
    # DSV4.1 indexer select (plain and candidate-publishing layers): keep the
    # short-batch lax.cond off the SparseCore top-k calls, so their waits can
    # overlap independent TensorCore work (bitwise-identical selections). A
    # short-batch rank runs the scorer and top-k on zero visible keys instead.
    SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND = EnvBool(False)
    # With INDEXER_SC_OUTSIDE_COND: drop its long-ungrouped fallback lax.cond, so the
    # select of plain and publishing layers has no conditional at all. Requires
    # grouped rows (each request contiguous, ascending; padding -1 trailing), which
    # decode verify batches satisfy; ungrouped rows would select from the wrong
    # boundaries. Bitwise-identical selections for grouped rows.
    SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE = EnvBool(False)
    # DSV4.1 indexer candidate-consumer layers (prepared candidates): select with no
    # lax.cond: score an all-zero-length view on short batches and pick
    # where(short, visible ids, scored). Each conditional costs a code-overlay switch
    # (~7 us inside, ~15.6 us to reload the main program after it, c4 XProf).
    # Bitwise-identical selections.
    SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE_CONSUMERS = EnvBool(False)
    # Index-K writer: merge packed FP8 pages per run of consecutive slots
    # (bitwise) instead of one masked page select per record.
    SGLANG_TPU_DSV41_IDX_KWRITE_RUNS = EnvBool(False)
    # Decoder SWA bounded replay: start the decoder tail at the last kv_source layer
    # (core's boundary) instead of after it. That layer's compressed KV
    # and index K are written for every row first (write_tail_source_kv); its
    # attention, selection, MoE and mHC then run on the tail rows only. Read at
    # plugin load (it registers the HcState.materialized hook) and at model init;
    # set it before the plugin loads (model init refuses it otherwise).
    SGLANG_TPU_DSV41_TAIL_AT_SOURCE = EnvBool(False)
    # Fused EP MoE v2: build the routing plan in one Pallas kernel
    # (moe/pallas/fused_moe_v2/plan_kernel.py) instead of the XLA plan, where the
    # shape fits it (decode/verify buckets with the sharded plan).
    SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL = EnvBool(False)
    # With the plan kernel on: its tables-only build (routing tables and per-pair
    # slab rows, slab scatters left to XLA) for shapes past the full build.
    SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL_TABLES = EnvBool(False)
    # Fused EP MoE v2 combine kernel (t_local >= COMBINE_MIN_TOKENS): form each
    # slot's arrival scale * router weight in SMEM from the scale mirror instead
    # of an XLA row-scale lookup ahead of it.
    SGLANG_TPU_FUSED_EP_V2_COMBINE_FUSE_SCALES = EnvBool(False)
    # Fused EP push fs combine: scalar-memory budget (bytes) above which the call
    # takes the pre-gathered-scale build (bitwise; the whole scale mirror leaves
    # scalar prefetch). tpu7x cliff ~616-633 KB; 0 disables the guard.
    SGLANG_TPU_FUSED_EP_COMBINE_SMEM_BUDGET = EnvInt(512 * 1024)
    # Push fused EP MoE (K512): combine steps of 64 < t_local < 256 tokens a shard
    # (the c256 verify step's 96 rows) in the one-pass decode combine run over
    # 32-token chunks, instead of v2's XLA gather epilogue.
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED = EnvBool(False)
    # With COMBINE_DECODE_CHUNKED: only steps of at least this many rows a shard
    # take the chunked combine (TPU microbenchmark: slower than the XLA epilogue at 96 rows,
    # faster at 128 and 240).
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS = EnvInt(128)
    # SparseCore ragged_gather_reduce (the TP fused_moe_op combine, e.g. the DSpark
    # draft MoE): inputs with size(x)*bytes*2 below this many bytes take the
    # TensorCore XLA fallback, the rest the SparseCore kernel. Unset keeps the
    # built-in rule (below 0.6 x VMEM capacity), which also sends 1920-row draft
    # combines (39 MB) to the fallback, an HBM-bound gather with an f32 intermediate.
    SGLANG_TPU_RAGGED_GATHER_REDUCE_TC_MAX_BYTES = EnvInt(None)
    # Packed-FP4 MoE GMM2 (down projection, gmm_v2): take gmm_v2's VMEM-budgeted
    # calculate_tiling instead of the tuned-table lookup, which has no float4 entry and
    # falls back to tk512/tn1280. Same outputs; one K x N step per expert at V4.1's shapes.
    SGLANG_TPU_FP4_GMM2_CALC_TILING = EnvBool(False)
    # /metrics renders in a helper process, off the serving event loop
    # (sglang_tpu/hooks/metrics_offloop.py). A render slower than this is answered
    # 503 and the helper restarted.
    SGLANG_TPU_METRICS_RENDER_TIMEOUT_S = EnvFloat(10.0)
    # DeepSeek-V4.1: split each Engram wkv projection's columns between the ranks
    # that share a chip in forwards of at most 32 rows per rank; the cores exchange
    # their FP8 rows on the chip (models/deepseek_v41/engram_columns.py). Each rank keeps a copy of its column slice (+78.6 MB per Engram
    # layer). Needs attention DP over the world at attention TP 1. Read when the
    # plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL = EnvBool(False)
    # DeepSeek-V4.1: the target's attention output projection (wo_a, then wo_b)
    # as one Pallas call (models/deepseek_v41/output_projection.py). wo_a is
    # requantized to per-channel FP8 at load and its BF16 copy released. Read
    # when the plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_FUSED_OPROJ = EnvBool(False)
    # Layer ids that use it, "3", "0,5" or "0-3,10"; empty means all eligible.
    SGLANG_TPU_DSV41_FUSED_OPROJ_LAYERS = EnvStr("")
    # Forwards with fewer rows keep the default wo_a/wo_b (e.g. 416: extend chunks
    # only); a positive value keeps the BF16 wo_a for them. 0: every forward.
    SGLANG_TPU_DSV41_FUSED_OPROJ_MIN_TOKENS = EnvInt(0)
    # With SGLANG_TPU_DSV41_FUSED_OPROJ: zero the padded rows on the [T, 5120] output
    # projection result instead of the [T, 64, 512] attention output (6.4x fewer
    # bytes; bitwise, since every projection row is computed independently).
    SGLANG_TPU_DSV41_OPROJ_ROW_MASK = EnvBool(False)
    # With SGLANG_TPU_DSV41_FUSED_OPROJ: in forwards of at most 64 rows per rank, the
    # two ranks on a chip split the fused output projection (each streams half of
    # wo_a's groups and half of wo_b's columns for both cores' rows;
    # kernels/dsv41_output_projection_pair.py). Rows pad to a
    # multiple of 16. Bitwise equal to the fused kernel. Needs attention DP over the
    # world at attention TP 1, two ranks per chip. False builds nothing.
    SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT = EnvBool(False)
    # With it: the pair kernel takes the unpadded rows (copies the real rows, zeroes
    # its padding rows in VMEM) instead of an XLA pad of x [T, 64, 512] to 16 rows
    # before the call (2.1 us standalone in serving). Bitwise.
    SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD = EnvBool(False)
    # With it: the most rows per rank the chip pair runs at (a multiple of 16, up
    # to 112, the most whose kernel fits the 48 MiB decode VMEM limit). Unset =
    # 64. c256 decode runs T96: 28.7 -> 20.5 us per call (anvil). Bitwise. Startup
    # configuration: programs already compiled keep the cap they were traced with.
    SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS = EnvInt(None)
    # DeepSeek-V4.1 DSpark draft: its three stages' attention output projection
    # runs the fused kernel above (wo_a requantized to per-channel FP8 at load, as
    # the target's; not bitwise against the BF16 einsum), independently of
    # SGLANG_TPU_DSV41_FUSED_OPROJ. With SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT it also
    # takes the chip-pair op when every rank runs the same rows. Read when the
    # plugin hooks are built; False leaves the draft unchanged.
    SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ = EnvBool(False)
    # Decode-size VMEM seam (the two parts pay only together): a single fused output projection tile of <= 64 rows claims
    # 48 MiB of scoped VMEM instead of 64, and mHC seams of <= 64 (padded) rows take
    # x as memory space ANY instead of pinning it to HBM, so XLA can keep the small
    # live values in VMEM across the o-proj and hand x over without an eviction.
    # Placement only (bitwise). Off leaves both programs unchanged.
    SGLANG_TPU_DSV41_DECODE_VMEM_SEAM = EnvBool(False)
    # K512 push dispatch knobs (moe/pallas/fused_moe_v2/push_fused_moe), read once
    # per op build for the shapes that push (SGLANG_TPU_DSV41_FUSED_EP_DISPATCH
    # push, or auto's push shapes); K32Z builds ignore them. Defaults are the
    # measured DSV4.1 serving configuration (TC exchange on). The in-op shared expert
    # and the split exchange around it are not offered: the shared expert runs
    # outside the op.
    # Destination visit positions the SparseCore pushes before the expert kernel.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SC_PREPUSH = EnvInt(2)
    # Routing exchange as a TensorCore remote-DMA kernel, not XLA's all-gather.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TC_EXCHANGE = EnvBool(True)
    # Keep the expert kernel's closing all-pairs barrier.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TAIL_BARRIER = EnvBool(False)
    # Map selected experts to replica slots with a one-hot matmul (placed layers).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_ONEHOT_SLOTS = EnvBool(True)
    # Ship result tiles through the HBM contribution slab instead of from VMEM.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING = EnvBool(True)
    # With HBM staging on: stage result tiles only in push buckets of at least this
    # many rows per rank; smaller buckets push straight from VMEM. 0 = every bucket.
    # 33 = decode buckets (<= 32 rows): anvil -0.7..-0.8 us per push at T6, bitwise;
    # it regressed at 96 rows, so keep larger buckets staged.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS = EnvInt(0)
    # Visit positions the kernel's own dispatch pushes run ahead of its compute.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_DISPATCH_AHEAD = EnvInt(25)
    # Per-pair scale-slab row scales by one-hot matmul instead of jnp.repeat.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT = EnvBool(True)
    # With TC_EXCHANGE: the exchange kernel also copies the expert-sorted rows.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER = EnvBool(True)
    # Expert-sorted token order from two single-pass bf16 matmuls.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_BF16_SORT_COUNTS = EnvBool(True)
    # Keep the run tables out of the barrier ordering the SparseCore pre-push.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER = EnvBool(True)
    # Pre-push counts and remote-row count built with the dispatch segments.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_FUSED_DISPATCH_META = EnvBool(True)
    # Dispatch and shard tables in one TensorCore kernel (push plan_kernel.py).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLE_KERNEL = EnvBool(True)
    # With TABLE_KERNEL and EXCHANGE_ROW_GATHER: build them inside the exchange.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_EXCHANGE_TABLES = EnvBool(True)
    # With TABLE_KERNEL: the routing plan's small tables come from that kernel.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_KERNEL_PLAN_TABLES = EnvBool(True)
    # 0, 1 or 2: the SparseCore pre-push takes the lightest experts (>= 16 slots).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_LIGHT_PREPUSH = EnvInt(2)
    # One all-pairs barrier phase opening the expert kernel and exchange, not two.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SINGLE_BARRIER = EnvBool(True)
    # 0, 1 or 2: how early the scale-slab scatter may run (2: not behind the
    # SparseCore pre-push either).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_EARLY_SCALE_SCATTER = EnvInt(2)
    # Decode-sized steps (<= 4096 routed pairs) build the scale slab on the
    # TensorCore with a one-hot matmul instead of a SparseCore scatter.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_ONEHOT_SCALE_SLAB = EnvBool(True)
    # With EXCHANGE_TABLES and KERNEL_PLAN_TABLES: one kernel builds the per-pair
    # tables and scale slab of a step with t_local * topk <= 128 (top-6: <= 21).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAIR_KERNEL = EnvBool(True)
    # With EXCHANGE_TABLES and KERNEL_PLAN_TABLES: two kernels build a prefill
    # step's per-pair tables and local sort (t_local * topk a multiple of 1024).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAIR_KERNEL = EnvBool(True)
    # One-pass decode combine for t_local <= 64 and a multiple of 16.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_COMBINE = EnvBool(True)
    # K512 push steps with at least this many rows per rank take upstream's K32Z
    # 1024-row kernel schedule (push layer_k512.LARGE_SCHEDULE; bit-exact). 0: off.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS = EnvInt(0)
    # K512 push with the in-op shared expert on its unfused path: run the shared
    # gate_up while the routing exchange's rows are in flight (bit-exact).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SPLIT_EXCHANGE = EnvBool(False)
    # Router top-k: run a 1024-row push step in one row tile (bitwise).
    SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE = EnvBool(False)
    # K512 push: the table kernels write the dispatch segment table flat
    # (3 * g_local * ep words) instead of [3, g_local, ep] plus an XLA relayout
    # reshape after the call (plan_kernel_k512; bitwise, same words).
    SGLANG_TPU_DSV41_PLAN_FLAT_SEG = EnvBool(False)
    # K512 push only: comma-separated local row buckets (e.g. "16,32,48"). A layer
    # whose t_local is below the largest bucket and not in the set runs the push op
    # on the smallest bucket >= t_local; the extra rows get -inf logits (routed
    # nowhere, zero output) and are sliced off. Empty keeps today's shapes.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS = EnvStr("")
    # K512 push decode trims (bit-exact): at PAD_ROWS buckets the one-pass decode combine skips
    # unrouted rows; it folds the in-op shared add; the local sort's segment ends
    # are one masked sum; the split exchange copies the pair kernel's payload rows.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS = EnvBool(False)
    # K512 push only: run the replicated shared expert inside the push op (FP8
    # per-channel gate/up and down, the SwiGLU clamp) and fold the shared add
    # into the combine, instead of adding the TP1
    # shared expert outside the op. Needs SGLANG_TPU_DSV41_FUSED_EP_DISPATCH=push.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP = EnvBool(False)
    # K512 push with the in-op shared expert on its unfused path: its x quant
    # takes the routed rowquant's bf16 row absmax of the same rows instead of
    # reducing x again (push option shared_absmax_reuse; bit-exact).
    SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE = EnvBool(False)
    # Fused EP TARGET_VERIFY: route only the live requests' verify rows (an idle
    # DP rank routes none). set_live_verify_rows runs before ModelRunner.forward
    # derives the local num_token_non_padded, so without this the count stays at
    # every bucket row and the padding rows are routed. On: the live count is kept
    # on the batch and applied to the local count once it is derived; the global
    # count and every other reader are untouched.
    SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS = EnvBool(False)
    # Fused EP for the DSpark drafter's routed MoE too (its NextN stages, under the
    # drafter's TARGET_LAYOUT), instead of gmm_v2 on DP-gathered rows plus a TP
    # all-reduce. Needs SGLANG_TPU_DSV41_FUSED_EP=1 and
    # SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS=1 (checked at startup).
    SGLANG_TPU_DSV41_DRAFT_FUSED_EP = EnvBool(False)
    # Static expert placement for fused EP: path of a per-layer permutation JSON
    # (models/deepseek_v41/expert_layout.py). Unset keeps the contiguous order.
    SGLANG_TPU_DSV41_FUSED_EP_LAYOUT = EnvStr(None)
    # How a placed layer reaches its physical slots: "slot" passes the kernel
    # its expert_slot table (logical routing, unfused finalize); "gate" permutes
    # the router weight rows and score bias to slot order at load (the kernel
    # sees physical ids, default route; same experts except on exact score ties).
    SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING = EnvStr("slot")
    # A replica layout (a FUSED_EP_LAYOUT shard listing more than experts / EP):
    # push buckets with at least this many rows a rank route over every copy,
    # smaller ones over home copies only (a split decode expert costs both
    # owners a visit). 0: home copies everywhere. No replicas without such a file.
    SGLANG_TPU_DSV41_FUSED_EP_REPLICA_MIN_ROWS = EnvInt(1024)
    # DeepSeek-V4.1 fused EP expert format: "k512" (default) requantizes the
    # checkpoint's block-32 MXFP4 experts to block 512 (dsv4_mxfp4_moe.py);
    # "k32z" converts them losslessly to K32Z operands (dsv4_mxfp4_k32z.py) in
    # the fused EP preparation. k32z needs SGLANG_TPU_DSV41_FUSED_EP=1 (checked
    # at startup); layers that keep gmm_v2 (hash-routed, NextN) still get k512.
    SGLANG_TPU_DSV41_EXPERT_FORMAT = EnvStr("k512")
    # DeepSeek-V4.1 fused EP token dispatch: "all_gather" (default), "push"
    # (fused_moe_v2's push dispatch, fused_ep.tuned_push_options) or "auto",
    # which pushes a compiled token bucket of at most fused_ep.PUSH_MAX_ROWS
    # rows per EP rank and all-gathers a larger one. Needs
    # SGLANG_TPU_DSV41_FUSED_EP=1 (checked at startup).
    SGLANG_TPU_DSV41_FUSED_EP_DISPATCH = EnvStr("all_gather")
    # DeepSeek-V4.1 fused mHC post-pre: one Pallas call per sublayer boundary
    # (post, collapse, next input norm, next coefficients) on batches
    # of at least SGLANG_TPU_DSV41_FUSED_MHC_MIN_TOKENS rows; smaller batches
    # keep the torch path (models/deepseek_v41/fused_mhc.py). Read when the
    # plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_FUSED_MHC = EnvBool(False)
    SGLANG_TPU_DSV41_FUSED_MHC_MIN_TOKENS = EnvInt(1)

    # DP routing by pending uncached prompt tokens (dp_prompt_backlog.py,
    # hooks/dp_prompt_backlog.py). 0 disables. m > 0: leave the stock rank when its
    # backlog exceeds the least backlogged rank's by more than m x the prompt.
    SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN = EnvFloat(0.0)
    # Skip TokenizerManager's per-id vocabulary walk for prompt ids the chat server
    # rendered itself (hooks/server_prompt_ids.py); client-supplied ids are still checked.
    SGLANG_TPU_SKIP_SERVER_PROMPT_VOCAB_CHECK = EnvBool(False)
    # Treat routed_dp_rank (X-Data-Parallel-Rank) as an affinity hint: prompts no
    # rank holds may go to a less backlogged rank, continuations follow the rank
    # holding them. False keeps it a hard route.
    SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED = EnvBool(False)
    # > 0 also moves continuations of routed requests when the backlog gap exceeds
    # this x the prompt (they then recompute it elsewhere). 0 = never.
    SGLANG_TPU_DP_PROMPT_BACKLOG_CONTINUATION_MARGIN = EnvFloat(0.0)
    # Exchange the per-step DP MLP-sync rows through shared memory instead of
    # gloo when every DP rank runs on one x86 host (dp_sync_shm.py).
    SGLANG_TPU_DP_SYNC_SHM = EnvBool(False)
    # With SGLANG_TPU_DP_SYNC_SHM: build, exchange and read the scheduler's MLP-sync
    # rows as Python ints instead of torch tensors (hooks/mlp_sync_pyints.py). The
    # gathered values and the exchanges are the same; only the host glue changes.
    SGLANG_TPU_DSV41_MLP_SYNC_PYINTS = EnvBool(False)
    # compiled_op serving calls: a learned fingerprint of the raw arguments skips
    # the bind / canonicalise / specialization-key / cache lookup and calls the
    # same artifact with the same arguments (hooks/compiled_op_fast_call.py).
    # Same artifacts, keys, launches and compile counts; read once at plugin load.
    SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL = EnvBool(False)
    # TpuSpecWorker decode prep (HostPaddedDraftInput.prepare_for_decode): the
    # length sums and the KV-window assert from Python ints, and the verify
    # candidate window from one req_to_token row slice per request instead of an
    # advanced-index gather. Same tensors and values; host glue only.
    SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE = EnvBool(False)
    # Scheduler ingress under DP attention (hooks/ingress_shm.py): the control-request
    # broadcast's empty/non-empty handshake through shared memory (same tp_group, src and
    # result; NOT dp_attention_local_control_broadcast) and a one-poll idle check before
    # TP0's zmq drain.
    SGLANG_TPU_INGRESS_SHM = EnvBool(False)
    # In-process Python stack sampler of the scheduler thread inside run_batch
    # (hooks/pysample.py); diagnostic. 0 off (nothing registered); else samples per second.
    SGLANG_TPU_DSV41_PYSAMPLE_HZ = EnvInt(0)
    # "on_s,off_s": sample only in on phases (measures the sampler's own cost); "0,0" always.
    SGLANG_TPU_DSV41_PYSAMPLE_DUTY = EnvStr("0,0")
    # Output directory for pysample-<pid>.jsonl; default $CDK_OUTPUT_DIR/pysample.
    SGLANG_TPU_DSV41_PYSAMPLE_OUT = EnvStr(None)
    # With HZ > 0: also sample the rest of the scheduler loop (ingest_requests 60+L,
    # get_next_batch_to_run 40+L, glue 80+L, exchange_sync_rows records 100+L; see
    # hooks/pysample.py). Off: unchanged.
    SGLANG_TPU_DSV41_PYSAMPLE_LOOP = EnvBool(False)

    # Prefill attention-work cap per DP rank (attn_work_cap.py,
    # hooks/attn_work_cap.py), in token pairs: while any DP rank decodes, a
    # rank's prefill chunks keep sum n * (ctx + n / 2) <= W. 0 disables.
    SGLANG_DP_ATTN_WORK_CAP = EnvInt(0)
    # Turn --schedule-policy fcfs into shortest-prefill-first (fewest uncached
    # prompt tokens first, ties by arrival). Other policies are left alone.
    SGLANG_PREFILL_SPF = EnvBool(False)
    # Keep core's shortest-prefill-first hold-back of a resumed chunked request
    # but leave out a waiting request whose hold was wasted (the chunk ran
    # shortened, the request was not admitted) MAX_IDLE_PASSES passes in a
    # row, and hold nothing after 2 x MAX_IDLE_PASSES wasted passes in a row,
    # each for 16 productive passes doubling per repeat up to 256
    # (spf_holdback.py). Off: core's hold-back. MAX_IDLE_PASSES 4 bounds the
    # waste at about 4 x 0.4 s on an idle DP rank per window while a request
    # refused for a passing reason (memory, a load-back) still gets retries;
    # 0 turns the fix off.
    SGLANG_TPU_SPF_HOLDBACK_FIX = EnvBool(False)
    SGLANG_TPU_SPF_HOLDBACK_MAX_IDLE_PASSES = EnvInt(4)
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
    # Count why prefill passes end with chunk rows unused while requests wait: the
    # admission rule that refused the pass's last candidate, split by whether the
    # pass resumed a chunked request (hooks/prefill_refusal_counter.py). Read-only.
    SGLANG_TPU_PREFILL_REFUSAL_COUNTER = EnvBool(False)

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
