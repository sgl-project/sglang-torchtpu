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


class _MegaV4BundledEnvBool(EnvBool):
    """EnvBool that falls back to SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE when unset.

    Explicitly setting the individual env var to 0 or 1 always takes precedence.
    """

    def get(self) -> bool:
        if super().get():
            return True
        if self.is_set():
            return False
        return bool(envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.get())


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
    # direct_compile: launch through torch_tpu's pre-bound C++ runner
    # (tpu_torch_compile.make_compiled_runner, built once per executable) instead
    # of tpu_torch_compile.execute. Same executable and outputs; skips the per-call
    # pybind dispatch. RNG-updating graphs keep execute.
    SGLANG_TPU_DIRECT_COMPILE_USE_FAST_RUNNER = EnvBool(False)
    # direct_compile: hand KV outputs back by replacing the pool's references
    # (set_state) for every tensor nothing but the pool holds; others still take
    # the copy_ path. Same pool contents; no per-tensor TPU dispatch.
    SGLANG_TPU_DIRECT_COMPILE_KV_SWAP = EnvBool(False)
    # With SGLANG_TPU_DIRECT_COMPILE_KV_SWAP: a leaner per-call handback (one timing
    # pair per call, weak references without callbacks) and, for pools that support
    # it, a cached list of state slots instead of rebuilding it in every
    # get_state/set_state. Same swap decisions and pool contents.
    SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN = EnvBool(False)
    # With SGLANG_TPU_DIRECT_COMPILE_KV_SWAP: keep the pool tensors a handback
    # swaps out alive until the next handback on the same pool, so they are not
    # freed while the launch worker still holds them as donated inputs. Same swap
    # decisions and pool contents; only when the old tensor objects die moves.
    SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP = EnvBool(False)
    # With SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP: a handback adds the
    # tensors it swaps out to its pool's kept ones instead of dropping the kept
    # ones, and the TPU spec worker drops every pool's kept tensors at the start
    # of each batch, when none of its launches is in flight (at most 4 handbacks'
    # worth per pool otherwise). Same swap decisions and pool contents; only when
    # the old tensor objects die moves. Changes no program.
    SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START = EnvBool(False)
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
    # SchedulePolicy's in-batch prefix check (inbatch_prefix_trim.py): 1 times it
    # (a per-scheduler log line), 2 also cuts its keys to the deprioritize
    # threshold (same deprioritized set, O(threshold) instead of O(prompt)).
    # 0 is off.
    SGLANG_TPU_INBATCH_PREFIX_TRIM = EnvInt(0)
    # Host heap (see host_heap_trim.py)
    SGLANG_TPU_MALLOC_TRIM_AFTER_WARMUP_ENABLED = EnvBool(True)
    # Seconds between periodic trims. 0 turns the periodic trim off.
    SGLANG_TPU_MALLOC_TRIM_INTERVAL_SEC = EnvFloat(0.0)
    # After the scheduler's post-warmup freeze (handle_freeze_gc), serve EnvField
    # reads of every plugin field and the hot compiled-op core fields from a memo
    # validated against the os.environ value object on each read; any Python
    # write to os.environ re-parses (env_freeze.py). Same values; read once.
    SGLANG_TPU_DSV41_FREEZE_ENV_READS = EnvBool(False)
    # DeepSeek-V4.1: read the Engram tables from this directory (local or gs://)
    # instead of the checkpoint, each from the file of its checkpoint shard's name
    # (engram_mxfp4_convert output, already MXFP4). "" = the checkpoint: with
    # engram_embed_quant = "mxfp4" its FP8 tables are requantized while loading.
    SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR = EnvStr("")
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
    # smaller kernels. Kernels
    # recompile once since their Mosaic bodies change.
    SGLANG_TPU_PALLAS_FORI_NO_REMAINDER = EnvBool(False)
    # MoE: one fused kernel for single-token packed-MXFP4 decode
    # (moe/pallas/single_token_moe.py); False keeps the gmm_v2 path.
    SGLANG_TPU_ENABLE_SINGLE_TOKEN_MOE_KERNEL = EnvBool(True)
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
    # Launch-time xprof capture (see profile_auto.py): each stage once, without
    # /start_profile. Keep the step count small: each chip's trace is hundreds
    # of MB.
    SGLANG_TPU_ENABLE_PROFILE_AUTO = EnvBool(False)
    SGLANG_TPU_PROFILE_AUTO_STEPS = EnvInt(5)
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
    # MoE router: one Pallas kernel for the biased sigmoid top-k of decode-sized
    # batches (kernels/router_topk.py); False keeps the generic top-k.
    SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL = EnvBool(True)
    # DeepSeek-V4.1 router (384 experts, sqrtsoftplus) on that kernel: torch computes
    # the sqrtsoftplus scores as the generic top-k does, the kernel takes them as is
    # (biased choice, argmax rounds, gather, renorm) instead of XLA's sort.
    # DeepSeek-V4.1 itself routes through vl_routing.vision_topk (its gate has a vision
    # bias): there the kernel ranks torch's per-row biased choice and returns the ids
    # only. Default off.
    SGLANG_TPU_DSV41_ROUTER_TOPK_384 = EnvBool(False)
    # With ROUTER_TOPK_384, on vl_routing.vision_topk: the kernel ranks the caller's
    # f32 choice (scores + per-row bias) and returns the scores at the picked ids,
    # instead of the ids alone and an XLA gather of the scores after it. Bitwise
    # (each weight is one score plus exact zeros); one op fewer per MoE layer.
    SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE = EnvBool(False)
    # DeepSeek-V4.1 prefill router top-k (rows > 64, 384 experts, sqrtsoftplus):
    # replace XLA's full sort + 2D row gather (gather_fusion f32[T*k], ~1.63 ms
    # across 20 encoder layers at 2048 rows) with k argmax-and-mask rounds and a
    # bit-exact int32 one-hot score select (sglang_tpu/moe/router_topk_tpu.py).
    # Decode/verify (rows <= 64) is untouched. Bitwise on finite distinct
    # choices (exact ties pick the lowest expert id); default off.
    SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER = EnvBool(False)
    # Minimum row count (>= 1) at which the bit-exact no-gather argmax router
    # engages on sqrtsoftplus 384-expert forwards (both verify and extend) in
    # sglang_tpu/moe/router_topk_tpu.py. 0 (default) = off unless
    # SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER=1 (equivalent to 65).
    SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS = EnvInt(0)
    # DSV4.1 TP8 layout: each rank's one-group wo_a as an FP8 GEMV (requantized at load,
    # BF16 copy released) instead of the BF16 einsum (models/deepseek_v41/tp8_wo_a.py).
    # Not bitwise to the einsum (FP8 activations); default off.
    SGLANG_TPU_DSV41_TP8_WO_A_FP8 = EnvBool(False)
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
    # needs an accuracy check.
    # Under the TP8 layout the FP8 head scores the TP group's first rank's rows, as
    # the BF16 head does.
    SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8 = EnvBool(False)
    # With VOCAB_PARALLEL_FP8, eligible greedy target verifies (real serving and
    # simulated acceptance alike; all requests greedy with no logprobs, penalties,
    # logit_bias, custom logit processors, or grammar) return only each row's
    # top-1 token. Non-greedy or ineligible batches fall back to full logits.
    # False disables the top-1 verify op altogether.
    SGLANG_TPU_DSV41_VERIFY_TOP1 = EnvBool(True)
    # With VERIFY_TOP1: True takes the top-1 verify in real serving as well, for
    # eligible greedy batches only, with the attention-DP vote on whether any rank
    # samples and the width-1 greedy accept warmup. False (default) keeps the
    # top-1 verify to simulated real-draft-token acceptance, where every verify
    # of the width-1 head reads only the top-1.
    SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION = EnvBool(False)
    # The DSpark draft's base logits (compute_base_logits) score against the LM head's
    # BF16 vocab slice even when VOCAB_PARALLEL_FP8 gives the target the FP8 copy.
    SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS = EnvBool(False)
    # DSV4.1 FP8 vocab-parallel head: score each row group with one 3-D
    # dot_general straight into [groups, rows, V/W] instead of a 2-D dot plus a
    # reshape, whose vocab-major output XLA copies. Same contraction and scale
    # order (bitwise). Read at trace time.
    SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT = EnvBool(False)
    # With VOCAB_PARALLEL_FP8 under the TP8 layout (one attention-TP group over the
    # world), the verify's top-1 head scores this rank's own FP8 head rows instead
    # of all-to-alling every rank's rows and scales to keep rank 0's copy. Bitwise
    # equal while every rank holds the same head rows (the TP8 residual is
    # replicated); other layouts ignore it. Read at load; the op name carries it.
    SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS = EnvBool(False)
    # With VOCAB_PARALLEL_FP8 + VERIFY_TOP1 + HEAD_TOP1_LOCAL_ROWS under TP8 (tp == world):
    # run the fused Pallas FP8 LM head with online (max, argmax) reduction in Vregs
    # (zero HBM logit write) and 96B in-kernel remote DMA exchange across the 8 TP8 ranks.
    # Default off; inert unless HEAD_TOP1_LOCAL_ROWS is active.
    SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS = EnvBool(False)

    # Speculative decoding
    # Route DFLASH/DSPARK to sglang_tpu.experimental.TpuBlockSpecWorker and MTP
    # and EAGLE3 to TpuChainSpecWorker; SGLANG_TPU_HOST_PADDING_NO_D2H also does.
    SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER = EnvBool(True)
    # Every N verify steps, TP ranks compare a digest of their committed tokens and
    # raise on mismatch: hash_uniforms replaces the accept broadcast. 0 disables.
    # Steps, not seconds, so every rank joins the same all-gather; ~1 min at bs 1.
    SGLANG_TPU_SPEC_RANK_CHECK_INTERVAL = EnvInt(8192)
    # DSV4.1 TP8 layout: the prompt's first token (extend / mixed-prompt sampling)
    # is drawn from hash-based uniforms keyed by a per-worker extend counter and the
    # DP group (every rank of the TP group holds both), instead of each rank's
    # device RNG, so the group agrees without the SPEC_TARGET broadcast, which is
    # then skipped on every rank (default off; the rank check still detects a
    # divergence).
    SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC = EnvBool(False)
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
    # SparseCore top-k with the short-rows path: when every row longer than the
    # widest single-subcore slice lies within this many consecutive rows, rank that
    # window apart (partitioned, full width) and the rest unpartitioned at that
    # slice, instead of every row at the full width whenever one row is long. Same
    # selected set per row (order may differ).
    # 0 = off. Read at trace time.
    SGLANG_TPU_SCTOPK_ROW_GROUPS = EnvInt(0)
    # SparseCore top-k (dsv4/sparsecore_topk.py): when b * p fits on one SparseCore
    # (<= 16 subcores, e.g. verify buckets b=6/12 at p=1), run on num_cores=1 instead
    # of claiming both SparseCores. Bitwise identical (rows 0..b-1 already ran on
    # core 0) and leaves the second SparseCore free for concurrent 1-core SC calls
    # (e.g. L20 block_topk alongside PUBLISH_TOPK_SLICE k2048). Read at trace time.
    SGLANG_TPU_SCTOPK_SINGLE_CORE = EnvBool(False)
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

    # Raiden: a DP or TP decode receives KV from a pipeline-parallel prefill.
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

    # PD disaggregation tracing
    SGLANG_TPU_ENABLE_DISAGGREGATION_PERFETTO_TRACING = EnvBoolWithAlias(
        False, deprecated_name="SGLANG_ENABLE_PERFETTO_TRACING"
    )

    # Compilation, kernels, sampling and profiling
    SGLANG_TPU_CHECK_RECOMPILATION = EnvBool(False)
    # Also attribute eager compiles to sglang source lines. ~9 us per eager op.
    SGLANG_TPU_CHECK_RECOMPILATION_SITES = EnvBool(False)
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
    # (experimental/speculative/relay_pad.py). Served on the DSpark DP8 deployment and
    # on the TP8 layout with the Engram device history (SGLANG_TPU_DSV41_ENGRAM_HBM
    # and SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY); refused elsewhere.
    SGLANG_TPU_DSV41_RELAY_PAD = EnvBool(False)
    # With RELAY_PAD: the relay pad also serves a mixed prefill + verify server
    # (enable_mixed_chunk + spec + DP attention). A MIXED step relays its verify
    # half as a decode step and its prompt half as a plain extend (disjoint request
    # rows); a held relay (RELAY_AT_STEP_START) lands before the prompt half reads
    # the Engram history. Off: mixed chunk keeps refusing the relay pad.
    SGLANG_TPU_DSV41_RELAY_PAD_MIXED = EnvBool(False)
    # TpuSpecWorker without the relay pad: a busy decode (or mixed verify) step
    # hands the FutureMap's publish / stash its [bs] new seq lens and bonus tokens
    # as fresh outputs of the live result rows op (live_relay_rows, the same one
    # program as before) instead of [:bs] views of the [padded_bs] step state. A
    # view reaching the eager index_copy_ store can be materialized on its own (a
    # (bucket, bs) tt_jit_index_copy_as_strided program); warmup builds that form
    # only at the rank's own bucket, so attention DP would compile it while serving at
    # peer-enlarged buckets. Same values; no added launch. Ignored with the relay pad.
    # Covers bonus_tokens and seq_lens (DSV4.1's draft_carry is empty); a worker whose
    # draft_carry reaches the FutureMap would still store [:bs] views of it.
    SGLANG_TPU_SPEC_FRESH_RELAY_ROWS = EnvBool(False)
    # With RELAY_PAD + STEP_START_ROWS (refused otherwise, logged once): a busy
    # decode step's relay (decode_relay_step: the Engram commit and the FutureMap
    # scatter) is held until the next busy step and runs inside its step-start
    # op (relay_pad.relay_step_rows_op): one launch fewer per steady busy step.
    # Any other reader or writer of the relay buffers or the device Engram
    # history first runs the held relay on its own, so every value is the
    # separate ops'. Unwarmed specializations keep the two programs.
    SGLANG_TPU_DSV41_RELAY_AT_STEP_START = EnvBool(False)
    # With RELAY_AT_STEP_START (ignored without it): a MIXED step's rank with a
    # verify part (mixed_parts: both halves or verify-only) leaves the held relay
    # held at the step's entry, so its verify half's step-start op takes it as a
    # busy decode does, instead of landing it on its own first. Idle-verify MIXED
    # ranks keep landing it; unwarmed keys keep the two programs. Counted in
    # [dsv41] site=mixed_relay_at_step_start (merged / fallback / eager / early).
    SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START = EnvBool(False)
    # With STEP_START_ROWS: the busy step-start op also
    # computes the step's draft and verify row fields (_row_fields_tensors) on a
    # layout predicted from each backend's last served one, and offers them; a
    # forward takes the offer only for the very same inputs (same tensors,
    # buffers unwritten, same layout), else launches its row op as before. Two
    # launches fewer per steady busy step; the verify / draft programs and their
    # inputs are unchanged. Unwarmed specializations keep the separate ops.
    SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS = EnvBool(False)
    # TP8 layout: with STEP_START_ROWS + STEP_START_ROW_FIELDS +
    # SPEC_DEVICE_ROWS and the direct tracer, the busy step's
    # step-start op (held relay + select_step_rows_packed + the draft row fields)
    # runs inside the draft program instead of as its own program, and the verify
    # forward expands its row fields inside its own program (no layout prediction,
    # no offer). One launch fewer per busy step; the same integer bodies, so the
    # results are bitwise. Specializations are fixed at startup on every rank; an
    # unwarmed one raises (no per-rank fallback around the draft's collectives).
    SGLANG_TPU_DSV41_STEP_START_IN_DRAFT = EnvBool(False)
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
    # With SWA_SC_PACK: the SparseCore writer runs its per-lane read / masked update /
    # write in rolled loops instead of 16 unrolled copies, so the SC program is small
    # and launches faster. Same rows written (bitwise): the
    # plan gives every pair row to one slot, so the per-lane write order can't matter.
    SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED = EnvBool(False)
    # With SWA_SC_PACK + SWA_SC_PACK_ROLLED: extend-sized planned SWA publishes (up to
    # 4096 rows) also pack on the SparseCore, in the rolled body at any pipeline grid,
    # instead of the TensorCore gather / pack. Same words in the same rows.
    SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND = EnvBool(False)
    # The DSpark draft-KV write (write_target_hidden_kv) plans its SWA publish once
    # for all draft stages and publishes each stage through the planned path, so
    # the SparseCore packs its rows as in the forwards (same words in the same
    # rows). Engages only with SWA_SC_PACK (the gain) and for decode-sized
    # publishes (<= SC_PACK_MAX_ROWS, outside the fused swa_pack buckets).
    SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN = EnvBool(False)
    # DeepSeek-V4.1 request window: size an extend's SWA row moves to the rank's
    # request slots instead of the fixed extend batch (torch_compile_max_bs).
    SGLANG_TPU_DSV41_SWA_PLAN_TRIM = EnvBool(False)
    # DeepSeek-V4.1 request window: move an extend's SWA window (ring history in,
    # chunk tail out) as whole 64-token page copies instead of per-row records in
    # every layer's SWA publish.
    SGLANG_TPU_DSV41_SWA_PAGE_MOVES = EnvBool(False)
    # DeepSeek-V4.1 request window: run SWA_PAGE_MOVES' page copies through VMEM
    # (HBM -> VMEM -> HBM) instead of HBM -> HBM DMAs. Bitwise.
    SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM = EnvBool(False)
    # DeepSeek-V4.1 extend host metadata (models/deepseek_v41/extend_host_rows.py),
    # each bitwise the plain build: an extend's full / indexer page rows from a
    # per-slot row cache checked against req_to_token on every lookup (A); its
    # token, request-window and compressor rows as NumPy twins (B); a serving
    # extend row set with no row (DP peer dummy, zero-row tail) from a memo (C).
    SGLANG_TPU_DSV41_EXTEND_SLOT_ROW_CACHE = EnvBool(False)
    SGLANG_TPU_DSV41_EXTEND_HOST_ROWS = EnvBool(False)
    SGLANG_TPU_DSV41_IDLE_EXTEND_METADATA = EnvBool(False)
    # DeepSeek-V4.1: a serving extend with no row (a DP peer's dummy extend)
    # reuses the memoised metadata leaves of its key, uploading only its
    # positions afresh (in the same packed form); bitwise the plain build.
    SGLANG_TPU_DSV41_IDLE_EXTEND_LEAVES = EnvBool(False)
    # DeepSeek-V4.1: an extend's decoder-replay tail that keeps no row (a
    # mid-prompt chunk while a DP peer keeps decoder rows) reuses its memoised
    # leaves, over this forward's main page tables; bitwise the plain build.
    SGLANG_TPU_DSV41_ZERO_TAIL_LEAVES = EnvBool(False)
    # ScheduleBatch.prepare_for_extend: slice each request's extend tokens straight
    # out of full_untruncated_fill_ids instead of copying its whole fill
    # (get_fill_ids) and slicing that copy; the same array either way
    # (hooks/extend_fill_slice.py).
    SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE = EnvBool(False)
    # Block-spec extend host cuts (experimental/speculative/extend_host_cuts.py),
    # each default off. MID_PROMPT_SAMPLE_SKIP: an extend of only the chunked
    # request (its token is discarded) runs just the sampler's draw on zero
    # probabilities, so the TPU generator advances as it does with the flag off.
    # SHARED_EXTEND_POSITIONS: its host positions (ring rows, replay mask, pad)
    # are the target forward's uploaded host positions, not rebuilt.
    SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP = EnvBool(False)
    SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS = EnvBool(False)
    # DeepSeek-V4.1 G-B-lite (SGLANG_TPU_DSV41_MHC_QA_EPILOGUE): apply the kv RoPE in
    # the boundary's qa_chain epilogue instead of a separate RoPE call per layer.
    SGLANG_TPU_DSV41_QA_KV_ROPE = EnvBool(False)
    # DeepSeek-V4.1: gather a forward's [T, 64] RoPE cos/sin rows once per
    # lane-packed table (on the forward metadata) and pass them to the CSA2 inverse
    # RoPE, the Pallas kv / indexer / ratio-1 compressor RoPE, qb_rope (per-rank,
    # resident head, chip pair) and the qa-chain epilogue kv RoPE, instead of each
    # gathering its own rows. Same rows, so bitwise; read once at backend init.
    SGLANG_TPU_DSV41_SHARED_ROPE_ROWS = EnvBool(False)
    # DeepSeek-V4.1 H1 Pre-L01 RoPE dedup: gather each distinct lane-packed RoPE
    # table once per verify step via a single Pallas DMA kernel, deriving exact
    # [T, 64] rows, ratio-2 even-position rows (group_pos = pos - (pos & 1)),
    # [g, 64] padded MK prepare_step rows, and [g, 2, 128] inverse rotations
    # without redundant HBM gathers (100% bitwise; default off).
    SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP = EnvBool(False)
    # DeepSeek-V4.1 H1 Pre-L01 verify metadata prep: fuse verify row fields,
    # closed-form ring SWA metadata (no [B, ring_columns] table materialization
    # or window-block DMA launch), and Engram device-history verify hashing into
    # one TensorCore Pallas prologue kernel (100% bitwise; default off).
    SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED = EnvBool(False)
    # DeepSeek-V4.1 CSA2 SWA write records: take each token's block from the
    # request's window pages (one-hot matmul + select) instead of a per-token
    # block-table gather, latency-bound on XLA:TPU (bitwise; read at trace).
    SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS = EnvBool(False)
    # DeepSeek-V4.1 csa2 SWA metadata: each request's window of block-table
    # columns read with one DMA per request (Pallas) instead of the [R, columns]
    # XLA gather, which runs per element from HBM at the 16384-page served table
    # (bitwise; read at trace).
    SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS = EnvBool(False)
    # DeepSeek-V4.1 fused Q-B projection + RoPE (qb_rope): also admit the 6- and
    # 12-row verify buckets (bitwise equal to the unfused XLA wq_b + RoPE path).
    SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS = EnvBool(False)
    # DeepSeek-V4.1 fused qb_rope: also admit the 144- and 240-row decode buckets.
    # Bitwise equal to the unfused wq_b + RoPE path there (test_dsv41_qb_rope).
    # Logs one engagement line per traced bucket (site=qb_rope_mid_rows).
    SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT = EnvBool(False)
    # DeepSeek-V4.1 fused qb_rope: also admit the 4096-row extend chunk (c256
    # prefill), which otherwise takes the unfused wq_b + RoPE path. Same block sizes
    # as 2048 in one VMEM segment; bitwise equal to the unfused path (test_dsv41_qb_rope).
    SGLANG_TPU_DSV41_QB_ROPE_ROWS_4096 = EnvBool(False)
    # DeepSeek-V4.1 c256 144-row (bs 24) decode bucket: also admit 144 rows for the
    # indexer's fused sorted FP8 K write and (144 tokens, 24 requests) for the fused
    # CSA2 main-record resolution. Bitwise equal to the native paths there.
    SGLANG_TPU_DSV41_B24_FUSED_PATHS = EnvBool(False)
    # DeepSeek-V4.1: the indexer's fused sorted FP8 K write also admits the served
    # one-bank index cache (ops/indexer.py), else only two banks. Bitwise equal to
    # the native writer (test_dsv41_b24_fused_paths).
    SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK = EnvBool(False)
    # DeepSeek-V4.1: CSA2 main-record resolution takes the fused kernel at every
    # decode-sized call (<= 384 tokens, any request count) with page tables up to
    # 4096 columns, building the one-hot window one 128-page chunk at a time up to
    # the largest selected page (decode_preparation.main_records_wide_call).
    # Without it, served 4096-column tables exceed the 772-column cap of the
    # MAIN_RECORD_BATCHES path and every decode bucket falls back. Bitwise equal.
    SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE = EnvBool(False)
    # DeepSeek-V4.1: also admit the c256 144-row (bs 24) decode bucket to the fused
    # SWA sort + pack (decode_preparation.swa_pack), which otherwise runs the native
    # prepare per layer. Bitwise equal to it (test_dsv41_swa_pack_144).
    SGLANG_TPU_DSV41_SWA_PACK_144 = EnvBool(False)
    # DeepSeek-V4.1: a decode publish at a fused sort + pack bucket (96 / 192 / 288,
    # 144 with SWA_PACK_144) takes the planned SparseCore pack instead, wherever the
    # SC pack takes that count (SWA_SC_PACK on, <= SC_PACK_MAX_ROWS, or <= 4096 with
    # SWA_SC_PACK_EXTEND): the verify's per-layer publish (attention_backend
    # _publish_swa, needs SWA_PUBLISH_PLAN) and the draft-KV write
    # (dspark._draft_kv_swa_plan). Bitwise.
    SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS = EnvBool(False)
    # DeepSeek-V4.1 fused qb_rope: also admit the 48-row decode bucket. NOT bitwise:
    # the unfused FP8 GEMM lowers differently at 48 rows, so query values move at
    # rounding level. With QB_ROPE_RESIDENT_HEAD the 48-row bucket takes the head op
    # (bitwise equal to project_q at 48 rows, test_resident_head_is_bitwise). Same
    # engagement line (site=qb_rope_mid_rows).
    SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48 = EnvBool(False)
    # With the fused qb_rope path: in forwards of at most 16 rows per rank, the two
    # ranks on a chip each run Q-B + RoPE for half the heads over both cores' rows
    # and swap results (models/deepseek_v41/qb_rope_pair.py, kernels/chip_pair.py).
    # Bitwise equal to qb_rope. Needs attention DP over the world at attention TP 1,
    # two ranks per chip; the 6/12-row buckets also need
    # SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS (they must take the fused path first).
    # Compiled forwards only. False builds nothing.
    SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT = EnvBool(False)
    # With it: one qb_rope call per core exchanges the chip-mates' rows (remote DMA)
    # and writes each head pair's real rows straight to their owner, replacing the
    # chip_pair gather_rows and swap_columns kernels and the outside row slice.
    # Bitwise the same. Takes the resident head (QB_ROPE_RESIDENT_HEAD) as the
    # unfused chip pair does.
    SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED = EnvBool(False)
    # With it: the fused pair runs as one grid-less kernel whose branch-free loop
    # issues each head pair's dot products beside the previous pair's epilogue.
    # Bitwise.
    SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT = EnvBool(False)
    # With QB_ROPE_PAIR_FUSED: the largest rows per rank the fused chip pair takes,
    # padded to the next multiple of 16 (16..112: the pair tile is twice that, one
    # token tile in VMEM). Above 16 the forward exchanges up to 112 rows per core
    # with its chip-mate instead of each rank streaming the whole wq_b. Bitwise the
    # same as the per-rank op. The unfused chip pair stays at 16 rows.
    SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS = EnvInt(16)
    # DeepSeek-V4.1 DSpark draft stages: their 5- and 10-row block forwards run the
    # Q-B + RoPE through the qb_rope chip pair (each core streams half the heads).
    # Needs SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT and a chip-pair topology: draft rows
    # are admitted only on layers prepared for the pair (qb_rope_pair.prepare_model),
    # since the per-rank fused op alone is slower than the draft's unfused path; use
    # SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED for the v3 pair. Draft layers only; other
    # draft row counts keep their path. Bitwise equal to the unfused wq_b + RoPE
    # (test_dsv41_qb_rope). Engagement: site=qb_rope_draft_rows (gate) and the pair's
    # own line (the pair ran).
    SGLANG_TPU_DSV41_DRAFT_QB_ROPE = EnvBool(False)
    # With SGLANG_TPU_DSV41_DRAFT_QB_ROPE and QB_ROPE_PAIR_FUSED: the draft's 20-, 40-
    # and 80-row block forwards (4 / 8 / 16 requests x the 5-token block per rank)
    # pair too, through the fused chip pair only, each one at most
    # QB_ROPE_PAIR_MAX_ROWS (48: 20 / 40; 80: all three). Off: the draft pairs at
    # 5 / 10 rows.
    SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS = EnvBool(False)
    # With QB_ROPE_CHIP_SPLIT + DRAFT_QB_ROPE: only the DSpark draft stages pair;
    # target MQALayers keep the per-rank qb_rope op and its resident head.
    SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY = EnvBool(False)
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
    # DSV4.1 main-KV gather groups: split at the decoder tail start only for
    # decoder-replay extends; verify and decode forwards keep the full groups (one
    # gather per group past the tail start instead of one per layer). Same
    # records. Off: every forward uses the split groups.
    SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD = EnvBool(False)
    # With CSA2_PACKED_OPERANDS: the sink rides in the packed SMEM operand as
    # int32 bits instead of its own HBM operand and DMA (bitwise). Off: the sink
    # stays in HBM. Enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM = _MegaV4BundledEnvBool(False)
    # DSV4.1 FP8 gathered scorer: compute both rows' masked scores, then store row
    # 0 and row 1 (the fused top-k's order); off: mask and store row 1 first.
    # Same stored values. Enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE = _MegaV4BundledEnvBool(False)
    # Two-shot all-reduce kernel: start each peer's reduce-scatter DMA as soon as
    # that peer signals it is resident (one bit per peer on the barrier semaphore)
    # instead of after a full barrier. Same sums. Off: the full barrier.
    # Enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_TWOSHOT_PER_PEER_READY = _MegaV4BundledEnvBool(False)
    # DSV4.1 dense indexer scorer: trace the prefetch's live-page bound only when
    # page skipping is on (it is unused otherwise). Same scores. Off: traced always.
    # Enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP = _MegaV4BundledEnvBool(False)
    # DSV4.1 decoder-replay tail tables with index-page reuse: one replacement of
    # the tail tables' index pages instead of two equal ones (same tables).
    SGLANG_TPU_DSV41_TAIL_TABLES_ONE_REPLACE = EnvBool(False)
    # DSV4.1 CSA2: attend_gathered launches (gathered main KV, one launch over all
    # rows) with more query rows than this stream their RoPE rows and main scales
    # per tile instead of keeping them in VMEM (3 KiB a row); at 4096 rows they
    # otherwise overflow scoped VMEM. 0 keeps the kernel's own budget. Bitwise
    # identical.
    SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS = EnvInt(0)
    # DSV4.1 host KV tier (sglang_tpu/models/deepseek_v41/hicache.py): turns on
    # --enable-hierarchical-cache with the raiden engine over the kv_source FULL
    # pages (main KV words, scales, index K). Off: no hook, strategy or arg change.
    SGLANG_TPU_DSV41_HICACHE = EnvBool(False)
    # Host pool size per rank in tokens (whole 256-token pages); 0 sizes it from
    # --hicache-size (GB) or --hicache-ratio x the FULL pool.
    SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS = EnvInt(0)
    # The --hicache-write-policy the tier resolves.
    SGLANG_TPU_DSV41_HICACHE_WRITE_POLICY = EnvStr("write_through")
    # Wait for in-flight forwards before a load-back's host-to-device copy, so the
    # copy cannot race a forward's KV hand-back into the same buffers. One device
    # sync per load round (a prefix hit on the host), not per step.
    SGLANG_TPU_DSV41_HICACHE_LOAD_SYNC = EnvBool(True)
    # Seconds between write-backs whose host rows are compared with what torch
    # reads on the device (raiden keeps the HBM addresses it registered, which the
    # pool keeps only while every program writing it donates it); a mismatch
    # raises. The first write-backs are always checked; 0 checks every one, < 0
    # turns the check off.
    SGLANG_TPU_DSV41_HICACHE_ROW_CHECK_S = EnvFloat(60.0)
    # Poll the HiCache ready counts (the per-step TP reduce in
    # check_hicache_events) on every N-th step while no transfer is outstanding;
    # a step whose poll agreed one was, or a step following a rank-agreed
    # submission, polls immediately. 1 = every step, as without the flag.
    # See sglang_tpu/hicache_poll_stride.py.
    SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE = EnvInt(1)
    # DSV4.1: the upstream Rust radix TreeCore with its native core on the host
    # (sglang_tpu/rust_tree_core.py) instead of the Python TreeCore.
    SGLANG_TPU_DSV41_RUST_TREE_CORE = EnvBool(False)
    # Optional: a prebuilt mem_cache extension file (for the image's Python and torch)
    # to import as the Rust TreeCore module instead of the one the image built.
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
    # Early admission (sglang_tpu/early_admit.py): in the scheduler's
    # idle result wait after a launch, take the radix walks the next prefill pass
    # will need (calc_priority's and the admission loop's) through the held
    # matches above, so the pass reuses them. Needs the held matches; the pass's
    # decisions are unchanged (exact). Default off.
    SGLANG_TPU_EARLY_ADMIT_PREMATCH = EnvBool(False)
    # Prime only when the prefill-decode countdown is below this many rounds
    # (the next prefill pass is that close); 0 primes every round.
    SGLANG_TPU_EARLY_ADMIT_SLOTS = EnvInt(3)
    # Time budget of a priming slot: stop before a walk that would likely end past
    # this fraction of the recent slot lengths' q25 (0 = stop only when the result is
    # ready).
    SGLANG_TPU_EARLY_ADMIT_BUDGET_FRAC = EnvFloat(0.75)
    # DSV4.1 spec device rows: build the verify SWA ring table on the device
    # instead of on the host plus an upload ([B, context / 64] int32).
    SGLANG_TPU_DSV41_DEVICE_RING_TABLE = EnvBool(False)
    # DSV4.1 attention DP: run the id clamp of a decode / spec forward's outside-graph
    # embedding as one program, not 5, so the eager programs between the verify and
    # the drafter stay under PJRT's 32 in flight. The embedding gather stays apart.
    SGLANG_TPU_DSV41_FUSED_ID_CLAMP = EnvBool(False)
    # With FUSED_ID_CLAMP: an extend's (or MIXED step's) id clamp runs as one
    # program too, when its ids are already a padded buffer (per-op mode: the
    # padding launched), so the program is keyed by the token bucket, not the
    # prompt length. Each bucket is compiled by the EXTEND warmup; after warmup
    # only warmed buckets fuse. Same ids. Read at policy init.
    SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND = EnvBool(False)
    # DSV4.1 DSpark greedy draft: the compiled draft block program also returns the
    # verify tokens [r, d_1..d_N] (its input row 0 is r), so the spec worker skips
    # the separate build_verify_tokens launch (draft_verify_tokens.py).
    SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS = EnvBool(False)
    # DSV4.1 spec slot tables: gather page columns only up to the batch's KV-length
    # bound (plus a page); the rest stay the null page. A forward that needs more
    # positions than were gathered rebuilds the tables in full.
    SGLANG_TPU_DSV41_BOUNDED_SLOT_TABLES = EnvBool(False)
    # DSV4.1 spec slot tables, on a slot-table cache miss: the host tables from
    # per-slot mirrors (extend_host_rows.py D) that recompute only the page
    # columns whose req_to_token start changed (or that the gathered width
    # added / dropped), shared by the draft and target backends, instead of the
    # whole-batch build; bitwise the plain build (same uploads).
    SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR = EnvBool(False)
    # DSV4.1 spec slot tables: the draft and target prepares of one spec step
    # (back to back, nothing writes req_to_token between them) validate the
    # slots' page starts once; the second compares the cached starts with the
    # first's instead of re-reading req_to_token. Bitwise.
    SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO = EnvBool(False)
    # DSV4.1 spec slot tables, the first (draft) prepare of a step: one NumPy
    # read of the slots' page starts serves the cache's hit check, the cached
    # starts and the mirror's compare (instead of the per-row bytes check plus a
    # torch gather); with SLOT_TABLE_MIRROR, a miss with the same slots and ring
    # width as a cached entry reuses that entry's uploaded draft ring SWA table
    # (a pure function of the slots, never written; individually uploaded
    # tables only) instead of building and uploading it again. Bitwise.
    SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN = EnvBool(False)
    # DSV4.1 extend / mixed forwards: the forward's own slot-table build
    # (build_forward_metadata, all page columns) from per-slot mirrors of
    # their own (extend_host_rows.py D, kind "extend": the spec mirrors keep
    # their gathered width) instead of the slot-row cache / plain build:
    # vectorized takes, int32 upload sources, a NumPy ring table. Bitwise the
    # plain build (same uploads; index_host as the slot-row cache sets it).
    SGLANG_TPU_DSV41_EXTEND_SLOT_MIRROR = EnvBool(False)
    # Spec step: build the slot-only attention metadata of the draft and verify
    # forwards before the blocking length read / draft-token read (slot_metadata.py).
    SGLANG_TPU_SPEC_PREBUILD_SLOT_METADATA = EnvBool(False)
    # With SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token: run the simulated accept (the
    # target's token per verify row from its full-vocab logits or top-k ids, forced
    # accept length, bonus, finalize) as one compiled program warmed per bucket, instead
    # of eager ops that compile per shape on first use. Same ops, bitwise-identical
    # results.
    SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED = EnvBool(False)
    # Engram layers looked up from a table split over the attention-DP ranks in HBM
    # (models/deepseek_v41/engram_hbm.py) instead of host-packed rows: "off",
    # "first" for the first Engram layer, or "all" for every Engram layer (needs
    # SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH; a verify then reads nothing from the
    # host, and the KV pool gets the HBM left after both tables). Needs attention
    # TP1 with DP = EP = world, or the TP8 layout (attention TP = world, attention
    # DP 1).
    SGLANG_TPU_DSV41_ENGRAM_HBM = EnvStr("off")
    # Largest padded token bucket an HBM Engram layer serves from HBM; bigger
    # (extend / mixed) steps keep the host pack, which overlaps prefill. 64 covers
    # the small-batch verify buckets per rank.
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
    # With the device Engram history: upload host inputs of a staged forward (an
    # extend's scheduler rows) without waiting for the queued programs; the
    # blocking copy held the extend's launch behind the in-flight verify. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD = EnvBool(False)
    # DSV4.1 CSA2 SparseCore KV gather: subcores past the last real query row
    # skip their gathers and writes, and the gathered words / scales are exactly
    # T x 512 rows instead of padded to a whole subcore wave (16,384 ids: 81 %
    # padding at T=6). Same real rows; less SparseCore DMA and HBM writes.
    SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS = EnvBool(False)
    # DSV4.1 CSA2 SparseCore KV gather: gated to rows <= 16 (split > 1 on
    # TPU7x); split each 512-id query row across 2 or 4 subcores, interleave
    # workers across both SparseCores (SC0 + SC1) instead of packing units
    # 0..15 onto SC0 alone, and elide the wave-padding copy when exact_rows is
    # on. Rows > 16 (r24+) keep the unchanged baseline path. Bitwise identical.
    SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC = EnvBool(False)
    # DSV4.1 CSA2 main KV publish: replace the SparseCore scatter (which pads
    # small verify batches to 512 rows) with a single TensorCore tile-RMW DMA
    # kernel for batches up to SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA_MAX_ROWS
    # rows (keeping prefill/extend on SparseCore). Runs concurrently with
    # SparseCore top-k and preserves the exact KV pool layout bitwise.
    SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA = EnvBool(False)
    # Row cap for SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA (larger extend/prefill
    # publishes stay on the SparseCore scatter).
    SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA_MAX_ROWS = EnvInt(64)
    # DSV4.1 fused Q-B + RoPE: write exactly the real token rows for any token
    # count (the ragged last tile copies its whole 8-row tiles, then the rest),
    # not only multiples of 8, so T=6/12 skip the [32] -> [T] slice of Q.
    SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS = EnvBool(False)
    # DSV4.1 fused Q-B + RoPE: a one-tile call whose rows are 16-row aligned but not
    # tile-aligned (T144 -> a 160-row tile) zero-pads its rows in VMEM, as the
    # resident-head call does, instead of two XLA pads of qr and the rope rows.
    # Same values (zeros either way).
    SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD = EnvBool(False)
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
    # DeepSeek-V4.1 CSA2 record preparation: the page-id gather (sparse_mla.
    # gather_page_ids) visits only the 128-page table chunks up to each token
    # block's largest logical page instead of all of them (short and padded rows
    # skip most; same output, bitwise). Read at trace time.
    SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED = EnvBool(False)
    # With GATHER_PAGE_IDS_BOUNDED: take the bounded gather only for calls of at
    # least this many rows (unset = every call). At decode sizes (<= 384 rows) the
    # unbounded form has few grid steps and its unrolled chunk loop is faster at
    # served context lengths; extend calls (>= 512 rows) keep the bounded gather.
    # Bitwise either way.
    SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS = EnvInt(None)
    # DeepSeek-V4.1 CSA2 SWA-only bodies (extend window attention): each query
    # tile's row maxima are taken with the keys on sublanes (fold halves,
    # transpose, elementwise max) instead of one lane reduction per row, the
    # body's critical path. A max is order-free, so outputs are bitwise.
    # Read at trace time.
    SGLANG_TPU_DSV41_CSA2_SWA_TILE_MAX = EnvBool(False)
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
    # DSV4.1 dense indexer logits: each key tile loads (and waits for) only the
    # pages its query group's longest row reaches, instead of the whole tile.
    # Same scores bitwise (the skipped columns are past every row, masked to -inf
    # either way); fewer K page DMAs for short rows. Ignored with reuse_keys.
    SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES = EnvBool(False)
    # With IDX_SKIP_PAST_PAGES: apply the skip only to indexer calls of at most this
    # many rows (e.g. 384: decode / verify / decoder-tail buckets, where it never
    # loses; the 2048-row extend's sign depends on the key distribution). Unset:
    # every row count (the plain IDX_SKIP_PAST_PAGES behaviour).
    SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS = EnvInt(None)
    # DeepSeek-V4.1 with a vocab-parallel embedding (attention TP > 1): keep the
    # whole table on every rank (+1.32 GB HBM, gathered at load before the KV pool
    # is sized) and gather rows inside compiled graphs with the EMBED_ROWS kernel,
    # so the target and the shared DSpark draft drop the embedding all-reduce.
    # Bitwise: ids outside the vocab give zero rows and -0.0 becomes +0.0, as the
    # all-reduce returns them. Logs site=embed_replicated.
    SGLANG_TPU_DSV41_EMBED_REPLICATED = EnvBool(False)
    # With the device Engram history: cast a forward's device-resident request
    # slots, token ids and positions to int32 as one fused program
    # (fused_eager_ops) instead of one program per cast. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS = EnvBool(False)
    # With the device Engram history: a TARGET_VERIFY's Engram stage (the int32
    # casts of its request slots, token ids and positions, then the hash op) runs
    # as one compiled program per verify bucket, compiled by the TARGET_VERIFY
    # warmup, instead of four eager casts and an eager custom-op call. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED = EnvBool(False)
    # With ENGRAM_STAGE_COMPILED: the compiled verify stage returns each Engram
    # layer's staged ids as its own program output instead of one joint [L, T * C]
    # array that stage() unbinds into views. Views of one buffer cost an eager
    # program wherever they are read as a whole tensor: the split cut's host copy
    # of the cut layer's ids and the next compiled program's inputs. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_PER_LAYER = EnvBool(False)
    # Needs ENGRAM_STAGE_COMPILED: a TARGET_VERIFY's compiled stage is traced into
    # the verify forward's own program (one launch fewer per verify, every rank)
    # instead of running as a program before it; the forward carries the stage
    # inputs on its attention metadata. Chosen once per process and by mode and
    # bucket, never per call; decode, extend, mixed and declined processes keep
    # the separate stage. Same ids.
    SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY = EnvBool(False)
    # With the device Engram history: an extend's hash + commit op builds each
    # token's n-gram window from n shifted slices of the ids plus a scatter of
    # the first n - 1 tokens of each run from its history row, and looks
    # token_map up once per token, instead of T * n-index gathers over the padded
    # token bucket. Same op inputs and output shapes (one form per extend
    # bucket, as before), bitwise the same ids and history. Read once per
    # process; decode, verify and the in-verify stage are unchanged.
    SGLANG_TPU_DSV41_ENGRAM_EXTEND_SLICED_WINDOWS = EnvBool(False)
    # With MXFP4 HBM Engram: gather the (packed) shard rows on the SparseCore
    # (ragged_gather_v2) instead of an XLA gather, which the serving flag
    # --xla_tpu_offload_gather_to_sparsecore=false keeps on the TensorCore.
    # Implies the packed layout. Same outputs.
    SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER = EnvBool(False)
    # With ENGRAM_GLUE_FUSE under the TP8 layout (every rank stages the same hash
    # ids): each owner takes its own columns locally and gathers them once, then
    # sends one copy to every rank; no ids all-to-all and 1/W of the gathered rows.
    # Same rows. Read at load; the op name carries it.
    SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP = EnvBool(False)
    # With packed HBM Engram word shards (MXFP4 or FP8 words): for small verify
    # buckets (T <= 24, below SC_MIN_TOKENS), replace XLA gather_packed (2x
    # gather_fusion + 64-way one-hot sum) with a single 4 MiB VMEM Pallas
    # aligned 8-row async-DMA gather + 128-lane VPU shuffle (bit-exact, V-847).
    # Default off; enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1 = EnvBool(False)
    # SC_GATHER only for lookups of at least this many hash rows per rank (a
    # program's static token count): below it the SparseCore's fixed cost loses.
    SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS = EnvInt(256)
    # With MXFP4 HBM Engram: point the lookup gather's invalid rows (an idle
    # rank's -1 hash rows, unused column slots) at distinct table rows instead of
    # all at row 0, whose repeated reads serialize the gather on the SparseCore
    # kernel, XLA's SparseCore offload and the TensorCore alike. The invalid rows
    # stay masked. Same outputs.
    SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD = EnvBool(False)
    # FP8 HBM Engram shards as int32 words (a column's 256 payload bytes and 8
    # scale bytes are 64 + 2 words) looked up on the MXFP4 word path: one merged
    # return exchange at every token count, and the packed layout, SparseCore
    # gather, spread pad and glue fuse become available to FP8. Same bytes out.
    SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS = EnvBool(False)
    # Build each HBM Engram shard on the host and move each array to the device in
    # one transfer, instead of chunked copies into slices of a device table (TorchTPU
    # lowers each slice copy as a full-size as_strided_inverse, so the upload peaks at
    # about twice the shard and allocates and frees shard-sized blocks before the KV
    # pool is sized). Same shard contents.
    SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE = EnvBool(False)
    # With every Engram layer in HBM and the n-gram history on the device, no host
    # row is read after the boot self-test: free the shared host tables' pages
    # once every rank has uploaded its shards. Weight reload and export are refused
    # afterwards.
    SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES = EnvBool(False)
    # Compile the target forward as two programs cut before the last Engram layer
    # (model layer 14): head = embed .. the layer before, tail = that layer ..
    # logits, so a late-bound input (the host-staged layer-14 Engram rows) can be
    # bound to the tail only. Same outputs.
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT = EnvBool(False)
    # The split's failure guard (engram_split_guard, v1): a staging
    # failure on a rank binds null rows so program B still runs on every rank,
    # aborts that rank's step requests with an explicit error (no token, no
    # radix insertion, the in-flight next step dropped), and after
    # ..._PERSISTENT_AFTER consecutive failing steps stops every DP rank at one
    # step boundary. ..._DEADLINE_S > 0 bounds each step's staged rows. Off:
    # a staging failure raises on that rank (attention TP 1 only when on).
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD = EnvBool(False)
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_PERSISTENT_AFTER = EnvInt(3)
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_DEADLINE_S = EnvFloat(0.0)
    # Host-side gather concurrency for the split's host-staged layer (the caller
    # thread plus this many minus one pool workers).
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_THREADS = EnvInt(4)
    # SPLIT_CUT staging: gather the cut layer's rows on a worker as soon as its ids
    # land, so the gather leaves the scheduler thread (SplitStaging early=True).
    SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY = EnvBool(False)
    # Engram glue: identity column tables as reshapes, the per-rank row range as
    # a lookup operand, and the gate's q * k weight product kept as a load-time
    # buffer. Same outputs.
    SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE = EnvBool(False)
    # fp8_linear's per-row activation quant of inputs with at least
    # ROWQUANT_PALLAS_MIN_ROWS rows as one Pallas pass (rowquant_op.py) instead of
    # XLA's amax + convert passes over the activation. Same bits. The one pass pays
    # off only for large extends, so the default threshold is 4096 rows.
    SGLANG_TPU_DSV41_ROWQUANT_PALLAS = EnvBool(False)
    SGLANG_TPU_DSV41_ROWQUANT_PALLAS_MIN_ROWS = EnvInt(4096)
    # Spec step: skip the step's sequence-length read; the DSV4.1 draft and verify
    # metadata build their position-dependent rows on the device (device_rows.py).
    SGLANG_TPU_SPEC_DEVICE_ROWS = EnvBool(False)
    # DSpark with a per-request draft SWA ring (DeepSeek-V4.1): commit's draft SWA
    # write rows come from the verify rows' device positions (ring_rows(slot,
    # position), one compiled op) instead of a host [bs, 2 * cap] ring window built
    # from seq_lens_cpu and uploaded every cycle. Same rows.
    SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS = EnvBool(False)
    # Spec decode: keep the spec worker's device integer tensors int32 (verify
    # window, carried seq lens and bonus tokens, draft and accept tokens, relay
    # buffers and indices, embedding ids), not int64. XLA on TPU splits every s64
    # program input into two 32-bit halves and recombines every s64 output, a
    # custom call each, on every busy cycle of the owner rank. Same values;
    # the worker checks at init that the KV pool and context fit int32.
    SGLANG_TPU_DSV41_EAGER_INT32_INPUTS = EnvBool(False)
    # With EAGER_INT32_INPUTS and without SGLANG_TPU_DSV41_RELAY_PAD: the scheduler's
    # spec FutureMap keeps its relay buffers (new seq lens, bonus tokens) int32
    # (experimental/speculative/int32_future_map.py), so a decode's publish / stash
    # store the worker's int32 rows without an eager cast each, and the resolve
    # gathers hand pad_state_rows int32 rows. An extend casts its int64 rows at
    # the store instead (warmed). Same values. EAGER_INT32_INPUTS without the relay
    # pad is refused unless this is set; refused with SGLANG_OPT_DSV41_DSPARK_POST_FOLD.
    SGLANG_TPU_DSV41_INT32_FUTURE_MAP = EnvBool(False)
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
    # Under simulated acceptance (SGLANG_SIMULATE_ACC_LEN > 0) with
    # SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token, the TPU spec worker skips the
    # sampled accept and commits the real draft tokens plus the target's greedy bonus;
    # eligible greedy verifies return only each verify row's top-1
    # (SGLANG_TPU_DSV41_VERIFY_TOP1), while non-greedy batches keep full logits.
    # On eligible DSpark steps (compiled simulation,
    # packed results) ACCEPT_IN_WRITER fuses this accept into the draft KV writer, and
    # WRITER_IN_TAIL runs that writer in the verify tail. Without simulation only
    # greedy accepts fuse; sampled accepts keep their own op.
    #
    # DSpark block spec worker, with SGLANG_TPU_DSV41_PACKED_RESULT_D2H: a busy
    # decode step's deterministic accept (compiled real-draft-token simulation,
    # or greedy acceptance; logits or top-k verify) runs inside commit's compiled
    # draft KV writer instead of its own program: one program per busy cycle
    # fewer. The same op bodies, so the same values and dtypes; +1 writer form
    # per (variant, bucket) at boot. Off: no change (call structure, keys,
    # warmups). Sampled accepts, fixed-token simulation, idle steps, the rank
    # check and linear attention keep the accept op (logged once).
    SGLANG_TPU_DSV41_ACCEPT_IN_WRITER = EnvBool(False)
    # With ACCEPT_IN_WRITER (DSpark, DSV4.1 direct tracer, no relay pad): a busy
    # decode step's draft KV writer (fused accept, KV write, packed result) runs
    # at the end of the target verify program (the split cut's tail) instead of
    # as its own program: one program boundary per busy step fewer. The same op
    # bodies on the same values, so the same results; one more verify form per
    # (variant, bucket) at boot. Rank-check steps, unfusable accepts and idle
    # steps keep the separate writer. Off: no change (call structure, keys,
    # warmups, metadata pytree).
    SGLANG_TPU_DSV41_WRITER_IN_TAIL = EnvBool(False)
    # A folded encoder-SWA replay extend (hooks.drop_tpu_dsv41_folded_rows) hands
    # the DSpark draft KV writer its host-built row index instead of gathering the
    # [token bucket, F] target hidden by it in a program of its own: the compiled
    # writer gathers as its first
    # op. Same rows, so the same draft KV bitwise; +1 writer form per extend token
    # bucket at boot (warmed by TpuBlockSpecWorker._warmup_folded_drop_draft_kv,
    # which also turns the hook's deferral on). A PD prefill shipping hidden and
    # last_hidden_states keep the gather. Off: no change (call structure, keys,
    # warmups).
    SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER = EnvBool(False)
    # TpuSampler: an all-stochastic, temperature-only full-vocabulary sample (no
    # filter, seed, logprob, mask capture, penalty, bias, processor, grammar or
    # TP-deterministic draw) runs the temperature softmax and the exponential race
    # as one compiled program instead of the eager divide / softmax / copy into the
    # [cap, V] logits plus the compiled race. Needs
    # SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS (the compiled race it
    # replaces): warmed per extend row bucket by warmup_sample_draw_rows; other
    # forms keep the existing path. Token ids are bitwise flag off's on CPU; on TPU
    # the fused softmax may reduce in another order. The
    # probabilities are no longer written back into the logits (nothing reads
    # them in this case). Off: no change.
    SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW = EnvBool(False)
    # With SGLANG_TPU_DSV41_ACCEPT_IN_WRITER and compiled real-draft-token
    # simulation (SGLANG_SIMULATE_ACC_METHOD=match-expected): the fused writer
    # draws each request's simulated accept length on device, from a hash of
    # its row, length and first draft token, instead of the host drawing one
    # length per step with torch's CPU RNG. Same per-request distribution
    # (floor / ceil of SGLANG_SIMULATE_ACC_LEN); different draws. Simulation only.
    SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE = EnvBool(False)
    # With SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: a busy step whose accept fuses into
    # commit's draft KV writer launches the target verify and that writer as one
    # compiled program, at the verify's call (models/deepseek_v41/commit_in_verify.py):
    # one launch per cycle fewer, the verify launched no later, the writer earlier.
    # Each part traced as its own program is, so the outputs are the two programs'
    # (bitwise; checked at boot). "1" on; "check" also reruns the separate
    # programs after each fused program's first launches and raises unless every
    # output is bitwise equal, and raises once fallbacks pass 5% of busy steps.
    # "" (default) is off. Logs site=commit_in_verify.
    SGLANG_TPU_DSV41_COMMIT_IN_VERIFY = EnvStr("")
    # With SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: the decode buckets (requests) whose
    # fused programs compile at startup, e.g. "2,4"; "" takes the buckets up to 4
    # requests and logs the ones it leaves out. Larger ones are opt-in: name them.
    # Each is a verify-sized compile; other buckets keep the separate launches.
    SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS = EnvStr("")
    # With SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: a busy step in a bucket the flag did
    # not select runs no verify-to-commit window (only its count), and the call
    # router is installed only while a window or a warmup recorder is open, not
    # for every compiled call. Same programs and launches. Host-side only (not in
    # the lowered-graph key). Default off.
    SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED = EnvBool(False)
    # Lean verify replay: a busy verify (standalone or inside COMMIT_IN_VERIFY's
    # armed windows) whose ForwardBatch (SGLANG_TPU_DSV41_VERIFY_FB_MEMO) and row
    # plan would both be reused launches the executable on a record of its bound
    # inputs (this step's tensors where the recorded verify bound step tensors,
    # the recorded ones elsewhere) and skips the per-forward host chain. "1" on;
    # "check" also runs the full chain on each executable's first lean steps and
    # raises unless it binds the same inputs and returns the same output; ""
    # (default) off.
    # Host-side only (not in the lowered-graph key). Logs site=lean_verify.
    SGLANG_TPU_DSV41_LEAN_VERIFY = EnvStr("")
    # With SGLANG_TPU_DSV41_LEAN_VERIFY: include prepared backend._slot_tables
    # device tensors (and their packed upload bases under LIFT_PACKED_VIEWS) as
    # per-step sources so lean verify replays across KV page-boundary slot-table
    # refreshes instead of falling back to the full chain (full:tables).
    # Same executable and bound inputs (bitwise); host-side only. Default off.
    SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES = EnvBool(False)
    # Standalone lean draft replay: skip the carried draft's host chain on steps
    # DRAFT_FB_MEMO and the row-plan memo would serve, launching the draft's own
    # executable directly on recorded bound inputs.
    # Retains the draft host cut on buckets where COMMIT_IN_VERIFY owns verify.
    # "1" on; "check" compares the first lean steps per draft program against the
    # full chain and raises on mismatch; "" (default) is off.
    SGLANG_TPU_DSV41_LEAN_DRAFT = EnvStr("")
    # Copy the KV-fence draft tail to host synchronously on the result-copy thread
    # instead of non_blocking. A failed non_blocking D2H is only logged by torch_tpu
    # and does not fail the copy event, so copy_done could cover a draft KV write that
    # never confirmed and the KV free fence could free its pages. The tail is a few
    # int64s and the copy runs off the scheduler thread. Default off until measured.
    SGLANG_TPU_SYNC_DRAFT_TAIL_D2H = EnvBool(False)
    # With SGLANG_TPU_DSV41_PACKED_RESULT_D2H: the scheduler thread reads a packed
    # DSpark result itself, so it never waits for the result-copy thread to take
    # the GIL back after its D2H (result_copy_worker.MainThreadRead). "sync": a
    # blocking D2H when the result is processed. "early": a non_blocking D2H
    # issued after the next step's draft launch (else before the next result's
    # copy, else when processed), waited on through copy_done. "check": "early",
    # plus a blocking D2H when processed that must equal it bitwise (logged).
    # Same tensor, same bytes; results the pack does not cover keep the thread.
    # Under SGLANG_TPU_SYNC_DRAFT_TAIL_D2H every mode reads as "sync". "" = off.
    SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN = EnvStr("")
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
    # The attention-DP device token counts of a bucket-padded forward
    # (_dp_attn_device_counts: [dp] int64 filled with the padded count, a
    # function of the bucket only) are uploaded once per (field, count, dp,
    # device) and reused, instead of a device fill per forward: a spec step's
    # draft and verify then launch no padding program at all (the fills were
    # the program's only ops at the bucket shape). A cached tensor written in
    # place (its _version moved) is replaced. Same values.
    SGLANG_TPU_DP_DEVICE_COUNTS_CACHE = EnvBool(False)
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
    # With SGLANG_TPU_NATIVE_MLP_SYNC_CACHE: a MIXED step's verify half takes the same
    # path as a plain verify (no dead DP-count uploads; the cached bucket scalar with
    # the scalar cache) instead of skipping it (hooks/mlp_sync_cache.py).
    SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED = EnvBool(False)
    # The same per-bucket device copy of the verify's global num_token_non_padded
    # without attention DP (TP8 layout), where the scalar cache above never engages
    # (hooks/verify_scalar_cache.py). Same values.
    SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE = EnvBool(False)
    # The packed verify window's pinned staging filled through NumPy (range check,
    # int32 cast and padding) instead of torch.aminmax / .to / slice assigns per
    # step (spec_utils.padded_h2d_with_column). Same bytes, same upload.
    SGLANG_TPU_DSV41_VERIFY_WINDOW_NUMPY_STAGE = EnvBool(False)
    # The draft scope's pp override (pp_size, pp_rank, pp_group only) skips the full
    # topology check while the rest of the topology is unchanged since it last
    # passed (runtime_context.set_pp_override_fast_path). Same parallel state.
    SGLANG_TPU_DSV41_DRAFT_CONTEXT_PP_FAST = EnvBool(False)
    # With SGLANG_TPU_DSV41_STEP_START_IN_DRAFT, the draft forward's ForwardBatch,
    # its loaded copy and its row-plan key are reused while the bucket, live count,
    # slots and slot tables repeat (models/deepseek_v41/draft_fb_memo.py): only the
    # host lengths, slot tensors and step-start carry are set per step, and the
    # compile policy's prepare is skipped. Same batches and metadata.
    SGLANG_TPU_DSV41_DRAFT_FB_MEMO = EnvBool(False)
    # The target verify's ForwardBatch, its loaded copy and its row-plan key, reused
    # while the bucket, live count, slots, requests and slot tables repeat
    # (models/deepseek_v41/verify_fb_memo.py): the draft tokens, positions, cache
    # slots, lengths and spec_info are set per verify, prepare is skipped except
    # the per-step uploads and the launch-prep cut. Same batches and metadata.
    SGLANG_TPU_DSV41_VERIFY_FB_MEMO = EnvBool(False)
    # With SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: split the busy step's carried
    # step-start arguments once (draft_step_start.step_carry) and reuse the splits
    # in the draft metadata's carry, and the relay + step tensor signature in the
    # draft's specialization key (kept on the carry); the verify's in-trace rows
    # key skips its pytree walk. Same carries, same keys (equal tuples).
    SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO = EnvBool(False)
    # Launch input assembly: packed_bases from the fields' leaves alone (no lifted
    # values or view specs, which only a flatten reads), and with
    # SGLANG_TPU_DSV41_DIRECT_PREFIX_CACHE each shared key path prefix of the
    # launch's tensor leaves read once per call. The same tensors in the same order.
    SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST = EnvBool(False)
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
    # as GPU SGLang) or "prompt" (each prompt's last window, as in CED prefill).
    SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS = EnvStr("chunk")
    # Decoder SWA bounded replay: bring the decoder rows back to the full layout
    # by a gather over a host-built inverse map (default) rather than a scatter.
    # 0 keeps the scatter (for A/B only).
    SGLANG_TPU_DSV41_TAIL_GATHER_SCATTER = EnvBool(True)
    # Decoder SWA bounded replay: above 512 tokens the decoder row bucket is
    # never the token bucket (no "decT" program). The decoder layers' gathered
    # candidate K grows ~4.33 MB per decoder row; decT at 4096 tokens is 17.7 GB,
    # over the SparseCore 16 GiB per-tensor cap. Such buckets use 128/256/512
    # only and raise above 512 rows; boot requires --prefill-max-requests <= 4
    # (<= 128 decoder rows per request).
    SGLANG_TPU_DSV41_DECODER_TAIL_CAP = EnvBool(False)
    # G-B-lite (models/deepseek_v41/qa_chain_op.py): MoE -> attention mHC seams of
    # single-tile batches (<= 128 rows) also run the next layer's wqkv_a + q/kv
    # RMSNorm in the boundary kernel; the mHC dispatch calls it before #2411's
    # shifted boundary. Off keeps the dispatch on #2411 / the original path.
    SGLANG_TPU_DSV41_MHC_QA_EPILOGUE = EnvBool(False)
    # mHC boundary dispatch: rows up to this go to the G-B-lite chain (when it
    # applies), larger rows to the shifted mHC kernel (96..8192), else the original.
    SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS = EnvInt(128)
    # Past 128 rows: these padded row counts (e.g. 144,192; c256 decode
    # buckets) also run the boundary + qa chain, as ONE wide boundary token tile
    # (qa_chain_op.wide_rows). Same numerics as the 128-row tile; empty = off.
    SGLANG_TPU_DSV41_MHC_QA_WIDE_ROWS = EnvTuple(())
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
    # With MHC_SIX_ROWS: also serve the 10-row DSpark bs=2 draft seams unpadded.
    # Enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_MHC_SIX_ROWS_10 = _MegaV4BundledEnvBool(False)
    # With MHC_SIX_ROWS: also serve the 40-row DSpark draft seams unpadded.
    SGLANG_TPU_DSV41_MHC_SIX_ROWS_40 = EnvBool(False)
    # The TPU mhc_combine (hc_mult 4, BF16 streams) sums the four D-wide column
    # slices in XLA's reduce order instead of reducing an FP32 [T,4,D] view, which
    # costs a relayout of the whole residual. Not bitwise vs the view combine: the
    # view path rounds each weighted product to BF16 before the FP32 sum.
    SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE = EnvBool(False)
    # With MHC_FLAT_COLLAPSE: round each slice's pre * x product to BF16 before the
    # f32 sum, as the view does; bitwise vs the view.
    SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16 = EnvBool(False)
    # DSpark greedy Markov drafts with the head, w1 and w2 split over the vocab
    # across the attention-DP ranks (models/deepseek_v41/markov_shard.py): each
    # rank reads 1/W of the tables per step instead of all of them. Needs the
    # vocab-parallel LM head. With a finite BF16 w1 each step reads the latent row
    # from the replicated w1 (no one-owner psum) and packs its (max, argmax) exchange
    # into one all-to-all; the drafts are bitwise those of the psum path.
    SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD = EnvBool(False)
    # With VOCAB_PARALLEL_FP8, the DSpark Markov head scores its gathered rows against
    # the target's FP8 vocab slice (per-row scales, as make_head_fp8) instead of the
    # BF16 slice: half the head bytes per verify cycle; drafts may change at near-ties.
    SGLANG_TPU_DSV41_MARKOV_FP8_HEAD = EnvBool(False)
    # With MARKOV_SHARD: score the gathered draft rows in (step, row) order, so each draft
    # step reads a contiguous block of scores instead of a strided slice that XLA
    # relayouts at the 16-request bucket. Same per-row dot products: drafts bitwise
    # equal on CPU (every form) and on TPU (buckets 8 and 16); as for the sharded head
    # itself, a TPU near-tie is not guaranteed.
    SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR = EnvBool(False)
    # Sharded DSpark Markov drafts at per-rank buckets >= 16: when the DP-global live
    # rows fit in half the gathered rows, score only those (live first, then distinct
    # pad rows) and scatter the drafts back; otherwise the full path. Both branches are
    # in the one program (lax.cond on the replicated live count), so no new program.
    # Live drafts bitwise equal on CPU and on TPU at 64-request bucket shapes (a TPU near-tie
    # is not guaranteed); liveness = the block draft's extend_seq_lens > 0.
    SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS = EnvBool(False)
    # With MARKOV_FP8_HEAD: each rank quantizes its own draft rows to FP8 (+ per-row
    # FP32 scale) before the row gather instead of after it, halving the gathered
    # bytes. Same per-row quantization, so the drafts are bitwise unchanged.
    SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER = EnvBool(False)
    # The Markov row gather as one tiled all_gather instead of W broadcast copies
    # through an all_to_all (one copy per rank on the wire; same rows, same order).
    SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER = EnvBool(False)
    # With MARKOV_SHARD, a leaner Markov draft tail with bitwise-identical drafts:
    # _ANCHORS sends each rank's anchor ids as one extra row of the plain BF16 row
    # gather (int32 bits as two u16 halves; the rows travel as u16 bit patterns) instead
    # of a separate all-to-all (falls back under FP8_PRE_GATHER / ROW_ALL_GATHER);
    # _PICK picks each step's global winner with one reduce carrying the vocab id
    # under argmax's own comparator, instead of argmax + take_along_axis. The two
    # sub-switches (default on) apply only with the main flag.
    SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN = EnvBool(False)
    SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_ANCHORS = EnvBool(True)
    SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_PICK = EnvBool(True)
    # With MARKOV_SHARD under the TP8 layout (every rank holds every row): each rank
    # scores its own rows against its vocab slice instead of gathering the W identical
    # copies (no row or anchor all-to-all; 1/W of the scorer rows and of the per-step
    # argmax). Each step's (max, id) exchange and pick are unchanged, so the drafts are
    # those of the gathered path; inert (used=False) outside the TP8 layout.
    SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS = EnvBool(False)
    # CSA2 main-KV gather (gather_main and the gather-and-attend leader): at the verify
    # buckets of 1-4 requests x 6 rows (page tables up to 4096 columns), the callers'
    # compressed-length mask, the page lookup, the records and the valid counts as one
    # Pallas call (decode_preparation.main_records_masked_call) instead of ~6 XLA ops
    # and the page-id custom call. Integer ops only: bitwise.
    # Logs site=main_records_small.
    SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED = EnvBool(False)
    # With MAIN_RECORDS_SMALL_FUSED: run the low-VMEM (2 MiB) pipelined variant of
    # dsv41_main_records_masked (HBM-pinned page-table async DMA overlapped with
    # preamble, direct VPU row select, precomputed page_hi/page_lo lookup, 2-block
    # early stop) to eliminate XLA MSA copy-done stalls and 32 MiB VMEM evictions.
    # Bit-exact.
    SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED = EnvBool(False)
    # Index layers at verify sizes (<= 24 rows): the main wq_b reads q_lora through an
    # XLA optimization barrier (models/deepseek_v41/main_q_fence.py), so XLA no longer
    # merges its quantization and dequantization with the indexer's wq_b and may run
    # the main q projection inside the SparseCore top-k / gather waits. Same values;
    # logs site=idx_main_q_fence per layer and rows.
    SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE = EnvBool(False)
    # Dense-index compressor layers (L2, L8, L14, L20) at verify sizes (<= 64
    # rows): issue csa2_publish_words_scales before write_index_k and fence
    # (q, new_scales) through an XLA optimization barrier before
    # indexer_ops.select (models/deepseek_v41/early_csa2_publish.py). Prevents
    # XLA from delaying the 2-core SparseCore publish behind block_topk.
    # Bitwise identical; logs site=early_csa2_publish per layer and rows.
    SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH = EnvBool(False)
    # With VOCAB_PARALLEL_FP8 and MARKOV_FP8_HEAD, free the LM head's BF16 vocab slice
    # (no reader left; ~165 MB per rank at V/W 16160 x 5120) before the KV pool is sized.
    SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16 = EnvBool(False)
    # Free the generic RoPE wrappers every MQALayer builds (two shared instances,
    # 0.5 GiB per rank at a 1M context) after load, before the KV pool is sized. No
    # TPU reader at compress ratios 0 / 1 / 2: attention reads freqs_cis. Layers keep
    # a stand-in that raises if called (sglang_tpu.models.deepseek_v41.generic_rope).
    SGLANG_TPU_DSV41_DROP_GENERIC_ROPE = EnvBool(False)
    # dsv4 rope / rope_quant / qnorm_rope Pallas calls: size the scoped VMEM limit to
    # the call's double-buffered blocks (floor 16 MiB) instead of the 100 MiB default
    # (clamped to all 64 MiB of VMEM). A full-VMEM reservation blocks XLA's weight
    # prefetches from starting before the call: in the TP8 layout's verify the
    # standalone q rope sits between wq_b and csa2, so wo_a / wo_b then prefetch only
    # under csa2 (profiled: wo_b read from HBM in 31 of 40 layers). Same results (an
    # allocation limit only); default off.
    SGLANG_TPU_DSV4_ROPE_VMEM_SIZED = EnvBool(False)
    # Cut the eager input-logprob chunks of a forward holding one request at every
    # multiple of this many rows from the request's first row (hooks/logprob_grid.py),
    # so a prefill chunk larger than the grid hands the epilogue the same row sets as
    # grid-sized chunks. 0 registers no hook.
    SGLANG_TPU_LOGPROB_GRID_ROWS = EnvInt(0)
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
    # DeepSeek-V4.1 verify SparseCore wait fills (sc_wait_fills.py): hide L14
    # Engram HBM lookup inside L2's block_topk wait, L14 Engram wkv inside L8's
    # block_topk wait, and COMMIT_IN_VERIFY's target-independent commit_front
    # prefix inside L14's block_topk wait via optimization barriers. Bit-exact.
    SGLANG_TPU_DSV41_SC_WAIT_FILLS = EnvBool(False)
    # DeepSeek-V4.1 L20 folded index selection (dual_sc_topk.py): run SC0
    # folded 16-key block_topk (k=512) and SC1 8-key candidate publication
    # (k=2048, with in-VMEM newest_block_forced) concurrently in one 2-core
    # SparseCore Pallas kernel for rows <= 16 (6r/12r). Bit-exact; >262K uses
    # outer lax.cond fallback.
    SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK = EnvBool(False)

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
    # phase; 2 also per chunk / expert, which distorts the timing they show.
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
    # Kernel-level weight layouts (microbenchmarks / numerics only); serving raises on them.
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
    # Kernel-sweep knobs (set per microbenchmark run), read here so the compile cache keys them; unset = the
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
    # Indexer candidate publication: the block-max kernel always stops each row
    # tile's score reads at its longest row on the verify tiles (bitwise); this
    # also clamps the prefill publishing tiles.
    SGLANG_TPU_DSV41_PUBLISH_CLAMP_PREFILL = EnvBool(False)
    # Indexer candidate publication on the SparseCore top-k path: pass the block
    # maxima with only the newest visible block forced to +inf, instead of a
    # full-width visibility mask; the kernel excludes columns at or past each row's
    # block length from histogramming and selection (bitwise). The lax.top_k
    # fallback keeps the full mask.
    SGLANG_TPU_DSV41_PUBLISH_MASK_IN_CONSUMER = EnvBool(False)
    # Decode indexer: compact selected ids inside select_fp8_indexer_jax, skipping
    # the sort where block top-k already returns ascending -1-padded ids (bitwise).
    SGLANG_TPU_DSV41_IDX_BLOCK_COMPACT = EnvBool(False)
    # With IDX_BLOCK_COMPACT: the pipelined streaming top-k path (prefill) also skips the
    # compact_ids sort. streaming_topk(unordered) already returns a valid prefix (winners,
    # then -1), the same set as the sorted ids but in scan order, so CSA2 accumulates in a
    # different order: same-set exact, not bitwise (needs an accuracy check). Default off.
    SGLANG_TPU_DSV41_IDX_STREAM_NO_COMPACT = EnvBool(False)
    # DSV4.1 candidate-consumer layers (24/28/32/36): programs of at most this many
    # rows select with the TensorCore top-k fused into the gathered scorer
    # (fp8_gathered_mqa_topk: no score buffer, SparseCore top-k or sort; Perf Lab
    # V-307). Same IDs as the SparseCore path: ties at the k-th score are taken in
    # streaming_topk's scan order, as it takes them. 0 = off; logs site=idx_fused_topk.
    SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS = EnvInt(0)
    # Fast TensorCore top-k epilogue for fp8_gathered_mqa_topk (Perf Lab OPT-119
    # V-612): batched 4-row cross-lane counts over a straight 32-step bisection,
    # lane-aligned [8, 128] sublane-packed MXU prefix (dropping the ones dots),
    # and batched first+total counts. Bit-exact to V-324 and SparseCore top-k.
    SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST = EnvBool(False)
    # Interleaved and accelerated fused TensorCore top-k epilogue for
    # fp8_gathered_mqa_topk (Perf Lab P-210 Lever #3 / V-566 on top of V-612):
    # overlaps the previous group's masking/order_keys (and bisection steps)
    # with the next group's QK MXU pipeline, skips dead pairs on the final group,
    # and accelerates post-bisection compaction/merge. Bit-exact to V-612 and
    # SparseCore streaming_topk (LF-0066 scan-order ties); L36 still yields to SC
    # under SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL=1.
    SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE = EnvBool(False)
    # When SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL arms a consumer layer (e.g. L36
    # hiding the SWA writer under SC streaming_topk), yield that layer back to
    # select_prepared_fenced instead of refusing the fill, while other consumers
    # (L24/28/32) keep fused TC top-k. Bit-exact.
    SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL = EnvBool(False)
    # DSV4.1 indexer decode: the dense scorer also reduces block maxima, which
    # the maxima-based block top-k consumes (and folds for the 1M publishing layer).
    SGLANG_TPU_DSV41_IDX_MAXIMA = EnvBool(False)
    # Cooperative multi-subcore partitioning (p=2/p=4) for block_topk_maxima on
    # small verify batches (<= 16 rows): splits Stage-1 block-maxima DMA/radix
    # and Stage-2 block fetch/selection across p subcores per row via VMEM_SHARED.
    # Bit-exact to p=1 (preserving newest_block_forced and ascending tie order).
    SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR = EnvBool(False)
    # Which IDX_MAXIMA sites engage: "all", "block_topk" (512K plain decode layers)
    # or "folded_1m" (the 1M publishing layer), for per-site attribution.
    SGLANG_TPU_DSV41_IDX_MAXIMA_SITES = EnvStr("all")
    # IDX_MAXIMA engages only for programs of at most this many rows (verify
    # buckets); extend programs keep the default selection.
    SGLANG_TPU_DSV41_IDX_MAXIMA_MAX_ROWS = EnvInt(384)
    # DSV4.1 candidate publication (the 1M source layer's top-2048 over block
    # scores), programs of at most IDX_MAXIMA_MAX_ROWS rows: run the SparseCore
    # top-k on the widest single-subcore slice (32768 blocks, p=1) outside any
    # conditional, so XLA can overlap it with the next calls, instead of inside
    # SCTOPK_SHORT_ROWS' lax.switch, which blocks the TensorCore (Perf Lab
    # LF-0094). Rows past the slice take the partitioned call in a lax.cond.
    # Same IDs and order; logs site=sctopk_publish_slice.
    SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE = EnvBool(False)
    # With PUBLISH_TOPK_SLICE, L2 verify MK (INDEX post / split): the source
    # layer's selection returns the publication top-2048's operands and the MK
    # hook issues it after the layer's record gather; the first candidate consumer
    # reads the candidates through a barrier with its own head weights. The
    # SparseCore call then runs under the next MK call instead of queueing ahead
    # of the source's own top-512, and its consumers stop waiting on it before
    # that call (Perf Lab A-1217). Same IDs; logs site=publish_topk_defer.
    SGLANG_TPU_DSV41_PUBLISH_TOPK_DEFER = EnvBool(False)
    # DSV4.1 dense index scorer (fp8_paged_mqa_logits; Perf Lab K-8 V-382), on
    # verify calls (block maxima) of at most 24 rows: 32768-key tiles, 6 K buffers,
    # issue depth 12 and block maxima folded in registers, with each fragment's
    # head-sum path keyed to today's 65536-key tile. Same scores and maxima
    # bitwise. Prefill, resident-K and other calls keep today's kernel. Read at
    # trace time.
    SGLANG_TPU_DSV41_IDX_SCORER_V382 = EnvBool(False)
    # DeepSeek-V4.1 indexer: a decode/verify program whose rows exceed the untiled
    # score cap (2^27 elements / width: 128 rows at the 1M publisher, 256 at 512K) keeps
    # the pipelined (maxima / block top-k) path: rows become the largest divisor of T
    # that fits the cap and is a multiple of the query chunk, instead of a ragged split
    # that falls back to the serial (sorting, streaming top-k) path.
    SGLANG_TPU_DSV41_IDX_EVEN_ROWS = EnvBool(False)
    # DSV4.1 indexer select (plain and candidate-publishing layers of decode /
    # verify programs): no conditional at all, so the SparseCore top-k waits can
    # overlap independent TensorCore work. A short-batch rank runs the scorer and
    # top-k on zero visible keys instead. Requires grouped rows (each request
    # contiguous, ascending; padding -1 trailing), which decode verify batches
    # satisfy; ungrouped rows would select from the wrong boundaries.
    # Bitwise-identical selections for grouped rows.
    SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE = EnvBool(False)
    # DeepSeek-V4.1 indexer: score chunked (prefill-sized) steps with 8-query tiles
    # instead of the decode tile of 6, filling the MXU. Scores can
    # differ in the last BF16 bit (head-sum grouping follows the tile). Read at
    # trace time.
    SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8 = EnvBool(False)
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
    # With the pre-gathered-scale build (above): place its scales[scl] XLA gather on
    # the SparseCore for that op only (jax compute_on), instead of the TensorCore
    # where --xla_tpu_offload_gather_to_sparsecore=false keeps every gather
    # at large extends. Same gather, same values.
    SGLANG_TPU_FUSED_EP_COMBINE_SC_PREGATHER = EnvBool(False)
    # Push fused EP MoE (K512): combine steps of 64 < t_local < 256 tokens a shard
    # (the c256 verify step's 96 rows) in the one-pass decode combine run over
    # 32-token chunks, instead of v2's XLA gather epilogue.
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED = EnvBool(False)
    # With COMBINE_DECODE_CHUNKED: only steps of at least this many rows a shard
    # take the chunked combine (TPU microbenchmark: slower than the XLA epilogue at 96 rows,
    # faster at 128 and 240).
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS = EnvInt(128)
    # With COMBINE_DECODE_CHUNKED: an unrouted (padding) row's slots read distinct
    # arrival and scale rows instead of the one row they share, so its row DMAs do
    # not queue on one address.
    # Such rows are zeroed after the combine, so the output is bitwise unchanged.
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_SPREAD = EnvBool(False)
    # Push fused EP MoE (K512): at the decode buckets kernel.DECODE_VMEM_TOKENS (48, 64),
    # without the unrouted-row skip, the one-pass decode combine stages the whole
    # receive buffer and the scale mirror in VMEM and reads rows from there. Same
    # coefficient and k-ordered sum, bit for bit.
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM = EnvBool(False)
    # At the decode buckets in kernel.DECODE_VMEM_FOLD_TOKENS (96), where the combine
    # falls through to the XLA epilogue + _fold, the staging combine also applies the
    # fold in its epilogue, rounded where the served XLA program rounds (the sum kept
    # f32, the scaled product rounded, then the add). Bitwise vs that program.
    SGLANG_TPU_FUSED_EP_COMBINE_DECODE_VMEM_FOLD = EnvBool(False)
    # Push fused EP MoE (K512) with precomputed hash_topk_weights (e.g., Layout-2
    # local_expert_moe): replace the per-row jnp.take_along_axis gather +
    # jnp.argmax in _nowhere_slots_read_a_routed_row (2 kCustom gather_fusion ops
    # per layer = 40 calls / ~440 us on 20-layer 2048-row prefill) with a pure-VPU
    # backwards select chain (0 stablehlo.gather, 0 stablehlo.reduce). Bit-exact
    # across all 2^k routing masks and int32 arrival rows; excluded from
    # MEGA_V4_BITWISE_BUNDLE; default off.
    SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER = EnvBool(False)
    # Push fused EP MoE (K512) routing metadata prologue (V-874): fuse
    # _to_slots (128-lane VPERM), topk_weights renormalization, per-block
    # histogram / counts[E], and exchange payload packing into one VMEM Pallas
    # call when per-rank rows >= SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS
    # (default 192). Bit-exact on int32 pairs/counts/block_hist/packed; <=2 ULP
    # on f32 topk_weights. Default off.
    SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS = EnvBool(False)
    SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS = EnvInt(192)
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
    # DeepSeek-V4.1 TP8 layout: each rank keeps one dim / 8 column slice of every block of
    # the Engram wkv ([key x hc | value]; models/deepseek_v41/engram_tp8_split.py, +19.7 MB
    # per Engram layer). Decode forwards (<= 64 rows) stream only that slice, compute the
    # gate's two reductions over dim on it, and exchange partial sums + value slices
    # in one all-to-all; every rank finishes the gate for whole rows. Not bitwise (the
    # gate's sums are split over ranks). Prefill and other layouts keep the replicated
    # wkv. Read when the plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT = EnvBool(False)
    # DeepSeek-V4.1 TP8 layout: column-shard DSpark stage-0 main_proj
    # (15360 -> 5120, 78.64 MB -> 9.83 MB/rank in FP8) across the 8 TP ranks
    # (models/deepseek_v41/dspark_main_proj_tp8.py, +9.83 MB/rank). Decode /
    # verify / commit forwards (<= 64 rows) project only the local 640 columns
    # and gather across ranks via one all-to-all of copies (bit-identical to
    # the replicated projection). Prefill and other layouts keep the replicated
    # main_proj. Read when plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8 = EnvBool(False)
    # DeepSeek-V4.1 Engram gate for prefill rows as one Pallas pass
    # (models/deepseek_v41/engram_prefill_gate.py): forwards of at least
    # ..._MIN_ROWS rows (a multiple of 32) read x / kv once and write the gated rows
    # once, instead of the stock gate's materialized F32 copy of x. Not bitwise
    # (the two reductions over dim run in the kernel's order). Read when the plugin
    # hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE = EnvBool(False)
    SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE_MIN_ROWS = EnvInt(1024)
    # DeepSeek-V4.1 Engram prefill gate (above) without its layout copies (default
    # off): the op returns the kernel's [T, hc * dim] rows and the hook views them
    # as [T, hc, dim] in torch, so XLA does not relay the rows out into a 3-D
    # layout (models/deepseek_v41/engram_prefill_gate.py). The gate's rows are the
    # same bits; at 4096 rows every output is bitwise, at 1024 / 2048 rows the next
    # combine's RMSNorm differs by 1 BF16 ulp on ~1e-6 of elements (the flag-off
    # program reduces it on the relayout). Read in the forward and at load.
    SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT = EnvBool(False)
    # DeepSeek-V4.1 TP8 layout, attention side (default off): attention
    # TP8 over the whole host with no DP attention (tp 8, dp 1, attn_tp 8). Admits
    # attn_tp 8 at the DSV4.1 attention backend, binds the 8-head sink slices,
    # makes the vocab-parallel head (SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD)
    # score rank 0's rows for every rank, and compiles per rank (the rank-int
    # audit does not cover the attention-TP forward). Inert in any other layout.
    SGLANG_TPU_DSV41_TP8_LAYOUT = EnvBool(False)
    # DeepSeek-V4.1 TP8 layout, MoE side (default off): each rank's routed
    # experts (EP4 x TP2 half slices) run as one fused EP push call at ep 1 on a
    # one-rank mesh instead of gmm_v2; the partial and its all-reduce are
    # unchanged (models/deepseek_v41/local_expert_moe.py). Raises at load if a
    # layer cannot run it.
    SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE = EnvBool(False)
    # The TP8 layout's local MoE at decode: batches of at most this many rows run as
    # one expert loop (models/deepseek_v41/local_expert_loop.py: SMEM dedup, a VMEM
    # weight ring over the distinct local experts, no dispatch tables) instead of
    # the push op; larger batches keep the push op. 0: off.
    SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS = EnvInt(0)
    # The TP8 layout's local MoE routes only real rows: a TARGET_VERIFY batch's real rows
    # are its live requests' verify rows (set_live_verify_rows, as
    # SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS does for fused EP), and rows past the
    # forward's MoE padded-row bound pick no expert. Needed because the TPU router
    # fast path ignores that bound. Live rows are bitwise unchanged.
    SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS = EnvBool(False)
    # DeepSeek-V4.1 Layout 2: run a verify's plain layers (the runs between index
    # layers) through the Layout-2 verify megakernel (models/deepseek_v41/
    # l2_verify_mk.py): "off", "layer" (one call per plain layer) or "segment" (one
    # call per run of plain layers). Engages only with attention TP 8, attention
    # DP 1, the local EP4 expert loop and verify rows 6/12/18/24; logs
    # site=l2_verify_mk used=... at boot. "off" registers no hook.
    SGLANG_TPU_DSV41_L2_VERIFY_MK = EnvStr("off")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: the most verify rows a call takes. 48 adds
    # the buckets of 6 and 8 requests (36 / 48 rows), whose calls keep 3 record
    # buffers and declare 52 to 55 of the 62 MiB VMEM limit (expert_loop_depth 4 does
    # not fit); layers 0 + 1 stay at 24.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS = EnvInt(24)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: only these segments, by first-last layer
    # ("3-7,21-23"); empty = every segment the kernel accepts.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS = EnvStr("")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: run the unfused-chain stub
    # (kernels/l2_mk_unfused.py) instead of kernels/l2_mk_segment.py. Integration
    # checks only: the stub copies each layer's SWA pool for its attention.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB = EnvBool(False)
    # The local writer of the segment's new SWA rows (after the call, same program):
    # "xla" (an XLA scatter into the donated pools) or "sparsecore" (the unfused
    # path's write_swa_pages with one publish plan for the segment) or
    # "pallas_rmw" (one local Pallas call per segment that reads, merges and
    # writes back each touched 16-slot tile of every layer's pool) or
    # "pallas_rmw_once" (the same writer once per verify, after the layer stack,
    # over every engaged call's layers; the calls donate no pool; Perf Lab A-812).
    SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER = EnvStr("xla")
    # With the "pallas_rmw_once" writer: a call led by a candidate consumer (24,
    # 28, 32, 36) whose selection runs the SparseCore top-k flushes the calls
    # before it there, the first new pool and the raw top-k IDs through one
    # optimization barrier, so XLA runs the flush inside the top-k wait (Perf Lab
    # LF-0094; models/deepseek_v41/topk_fill.py). Later calls flush after the
    # layer stack. "" = off; "all" = every consumer; else the consumers' layer
    # ids ("36": one flush of 2-35 there; each flush call costs ~2.6 us fixed,
    # LF-0063). Same values; logs site=l2_verify_mk_topk_fill.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL = EnvStr("")
    # The segment kernel's knobs (kernels/l2_mk_segment.DEFAULT_CFG) as
    # "name=int,...", e.g. "mk_strided=0,mk_vmem_mib=62": the Mosaic-compile
    # fallbacks (mk_strided=0 row copies, mk_layer_loop=0 unrolled layers,
    # mk_vmem_mib scoped VMEM limit) and the prefetch / ring-depth variants;
    # the K-25 cuts mk_rec_bufs (record rows in flight, default 3),
    # mk_shared_after_dedup, mk_router_dots, mk_dedup_vec and mk_combine1
    # (each default 0). Empty = the kernel's defaults. Not read by the stub.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS = EnvStr("")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: knob sets per call length, as
    # "layers:name=int,...;layers:..." (e.g. "3:mk_rec_bufs=6,mk_combine1=1"). A
    # call of that many layers runs its set instead of _KNOBS (no merge); other
    # lengths keep _KNOBS. Empty = _KNOBS for every call.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS = EnvStr("")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: the index layers around the calls (Perf
    # Lab A-622 design B). "off": they stay unfused between the calls. "post": an
    # index layer runs its own pre-attention path (q, kv, compressor, index K,
    # indexer, SparseCore top-k) and record gather in XLA, then its attention
    # onward is the first layer of the next call (segments 2-7, 8-13, ..., 36-39).
    # "split": also, a call followed by an index layer without Engram runs that
    # layer's K-9 seam and qa epilogue (the boundary into it) before it returns.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX = EnvStr("off")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX=split: a call followed by an index
    # layer WITH Engram (8-13 > 14) also takes that exit, at verify rows <= 12: the
    # call applies the layer's Engram gate inside its K-9 (kv = the layer's lookup
    # and wkv, gathered over TP8 when split) and the model loop skips that layer's
    # Engram. 18 / 24 rows keep the plain exit. Not bitwise (the gate's f32 sums).
    SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX=split: fuse an Engram exit layer
    # (e.g. L14 in 8-13 > 14) inside the segment megakernel using in-kernel
    # 4-slab FP8 (or 8-slab MXFP4) decode, o-proj RS-hidden piece-streamed wkv
    # GEMV, and in-kernel TP8 remote-DMA AG, eliminating Seam 1/2 XLA unpack,
    # wkv scaled_mm, and all-to-all. Independent of L2_VERIFY_MK_ENGRAM_EXIT
    # (which stays 0); non-bitwise (same FP8 Engram family as L01); default off.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: every l2_mk_segment call takes its entry q / kv
    # at the verify rows and the record scales as [T * 4, 128] (kernel knob mk_trow_in),
    # so XLA runs no pad per call in the index hand-off windows. Bitwise; logs
    # site=l2_mk_trow_operands per call.
    SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: expert replicas in every l2_mk_segment call
    # (kernel knob mk_replicas; models/deepseek_v41/l2_mk_replicas.py). The value
    # names a hot-set file (a path, or the file name of one packaged in
    # models/deepseek_v41/expert_layouts): each EP rank's R flexible experts per
    # layer, also held by the next EP rank, and per layer the kernel picks the
    # copy that evens the ranks' expert counts. +R * 0.46 GB per device. Not
    # bitwise where an expert moves (bf16 partials). Empty = off.
    SGLANG_TPU_DSV41_L2_MK_REPLICAS = EnvStr("")
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: layers 0 and 1 of a verify (6 / 12 / 18 / 24 rows)
    # as one l2_mk_segment call (Perf Lab K-25 v24 OPT-101 V-534): layer 0 enters from
    # the embedding rows, both run ratio-0 (SWA-only) attention, and layer 1's Engram
    # (MXFP4 decode, the TP8 split wkv GEMV under layer 0's o-proj reduce-scatter, the
    # split gate) runs in the kernel; the call hands layer 1's MoE output to layer 2's
    # serving front as the unfused layer does, and its SWA rows go to the call writer.
    # Needs the Engram TP8 split and HBM rows; +19.7 MB per device (layer 1's wkv
    # slice in the kernel's layout). Not bitwise (fused f32 sums). Logs
    # site=l2_mk_l01 at boot and per rows bucket.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_L01 = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: bring the L0 + L1 megakernel call to
    # V-619 + V-631 bitwise knob parity (slab_split, ar1_topo, c1_bf16, trow_out,
    # drop_shw13t, hide_cmeta, hoist_cs, att_flat_u32; att_pipe=0 freeing dead
    # dec2 VMEM to restore stage_par at 12 rows; inherits mk_trow_in when
    # L2_MK_TROW_OPERANDS is on) and, with L2_VERIFY_MK_INDEX=split, run layer 2's
    # K-9 seam + qa epilogue as its exit (exit_mode="index_pre"). 100% bitwise vs
    # L2_VERIFY_MK_L01=1 alone; default off.
    SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_VERIFY_MK: the segments the boot must engage, else it
    # fails (at load for the boot plan, after warmup for every verify rows bucket,
    # naming each missing segment and its why). Empty = the _SEGMENTS list, or
    # without one every segment of the plan whose layers the kernel covers;
    # "2-7,8-13" = those; "N" = at least N per rows bucket; "none" = no check.
    # Host-side only (not in the compile-cache key).
    SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT = EnvStr("")
    # DeepSeek-V4.1 Layout 2: sequence-parallel prefill (models/deepseek_v41/
    # sp_prefill.py). A pure extend of the 2048-row bucket runs the encoder layers
    # [0, late_layer_start) with 256 rows per rank between layers: attention on the
    # local rows with every head (each rank's TP8 wq_b / wo_a / wo_b shards gathered
    # at load, +117 MB per layer per rank), the new KV rows all-gathered and
    # published by every rank, the MoE on all-gathered rows with a ring
    # reduce-scatter instead of its all-reduce. Not bitwise. Logs
    # site=l2_sp_prefill used=... at boot and per traced extend; off registers no hook.
    SGLANG_TPU_DSV41_L2_SP_PREFILL = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: run each encoder MoE layer's router
    # (gate linear + top-k) on this rank's 256 local rows instead of replicating
    # the 2048-row router on every rank, then all-gather the packed
    # (topk_weights, topk_ids) pair ([256, 2*k] -> [2048, 2*k], ~98 KB) before
    # the routed experts. Bitwise to the 2048-row router (row-independent ops and
    # local-clamped padding bound); decode/verify untouched; default off.
    SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: run each encoder kv_source layer's
    # KV compressor projection on this rank's 256 local rows instead of
    # all-gathering x (bf16[2048, 5120], 20 MB) and projecting all 2048 rows on
    # every rank. Ratio-2 layers (L2/8/14) project local (kv, score) and
    # all-gather packed f32[256, 1024] -> f32[2048, 1024] (8 MB) before
    # _pool_pairs; ratio-1 layers compute local wkv/norm/wk/k_norm/rope and
    # all-gather packed bf16[256, 640] (2.5 MB). Bitwise to L2_SP_PREFILL=1;
    # decode/verify untouched; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: keep the mHC residual narrowed at
    # 256 local rows across encoder Engram layers (L1/L14, unless also a DSpark
    # capture layer), eliminating both [2048, 4, 5120] residual all-gathers,
    # slicing the Engram lookup's packed rows to this rank's 256 local rows
    # before unpack_rows, and running unpack_rows, wkv, and engram_gate on 256
    # local rows instead of 2048. Bitwise to L2_SP_PREFILL=1; decode/verify
    # untouched; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: eliminate the redundant second
    # [256, 64, 512] row-validity mask in _project_output and defer the single
    # mask from [256, 64, 512] in _attend to [256, 5120] (6.4x fewer bytes)
    # after _project_output. Bitwise to L2_SP_PREFILL=1; decode/verify
    # untouched; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: replace the 7-hop ppermute ring
    # reduce-scatter on the 20 encoder MoE layers (bf16[2048, 5120] -> [256, 5120])
    # with a 2-level pure-JAX ppermute reduce-scatter over TPU7x 2x2x1 whole chips:
    # Stage 1 intra-chip die-to-die pair swap ([1024, 5120]) + Stage 2 2-step 2D
    # orthogonal 1-hop ICI butterfly ([512, 5120] -> [256, 5120], 3 collective
    # permutes vs 7, 0 new Pallas kernels). Non-bitwise balanced binary-tree bf16
    # reduction order (closer to f32 than the 7-hop ring); decode/verify untouched;
    # excluded from MEGA_V4_BITWISE_BUNDLE; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1 and SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER=1:
    # row-quantize each rank's 256 local MoE input rows to FP8 (matching the
    # push MoE kernel's rowquant_fp8) before the encoder MoE all-gather,
    # all-gather (f8e4m3fn[256, 5120], f32[256, 1]) instead of bf16[256, 5120]
    # (halving MoE AG ICI bytes and cutting activation quant work 16x), and
    # feed the pre-quantized (x_q, x_scale) directly to both local_expert_moe
    # (0.0 bitwise to post-AG rowquant_fp8) and the shared expert's FP8
    # gate_up_proj (approximate: bf16 reciprocal scale vs f32 divide).
    # Decode/verify untouched; excluded from MEGA_V4_BITWISE_BUNDLE; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_SP_PREFILL=1: run each encoder layer's 256-row
    # attention output projection (wo_a + wo_b across all 64 heads) through the
    # existing single-core fused Pallas kernel (dsv41_output_projection, 1 tile
    # of 256 <= MAX_TILE=320) instead of the 8-group XLA FP8 linear loop, packing
    # the load-time SP wo_a/wo_b copies into [4096, 8192] / [8192, 5120] with one
    # global per-channel wo_b scale (0 B extra HBM, -140 KiB/layer). Non-bitwise
    # to the 8-group loop (joint 8192-wide vs 8x1024-wide wo_b activation quant,
    # matching DP8's FUSED_OPROJ=1); decode/verify untouched; excluded from
    # MEGA_V4_BITWISE_BUNDLE; default off.
    SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ = EnvBool(False)
    # DeepSeek-V4.1 DSpark with per-request draft SWA ring and decoder SWA bounded
    # replay: skip launching _write_deepseek_v4_draft_kv on extend chunks where
    # every token falls outside the draft SWA window (scheduled_decoder_plan has
    # num_rows == 0, or an idle extend with no requests), where every row is
    # already masked to -1 / < page_size and writes zero bytes to the draft ring.
    # Preserves host swa_valid_from resets for newly placed requests, drops any
    # offered extend positions record, and returns a base target-step tensor as
    # kv_fence_tail. Bit-exact on draft KV across multi-turn prefix reuse, Radix,
    # HiCache, mixed-request chunks, and retraction; excluded from
    # MEGA_V4_BITWISE_BUNDLE; default off.
    SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD = EnvBool(False)
    # DeepSeek-V4.1 Layout 2: single-call whole-draft megakernel (models/deepseek_v41/
    # l2_draft_mk.py, kernels/l2_mk_draft.py): fuses entry embedding expand, all 3
    # DSpark MoE stages (ratio-0 non-causal SWA-128 attention, BF16 wo_a in 2 halves,
    # FP8 wo_b + 1a RS+AG, K-10, 128-expert top-3 router + EP4xTP2 local expert loop
    # + 1b mk_combine1), final mHC exit + norm, FP8 LM head GEMM, and 5-step greedy
    # Markov walk into one remote-DMA Pallas call + local SWA pool writer for
    # bs in {1, 2, 3, 4, 6, 8} (T=5, 10, 15, 20, 30, 40). Default off (registers no
    # hook).
    SGLANG_TPU_DSV41_L2_DRAFT_MK = EnvBool(False)
    # With SGLANG_TPU_DSV41_L2_DRAFT_MK: local writer for the 3 stages' new SWA rows
    # after the remote-DMA call (F-0134): "pallas_rmw" (default), "xla", or "sparsecore".
    SGLANG_TPU_DSV41_L2_DRAFT_MK_WRITER = EnvStr("pallas_rmw")
    # With SGLANG_TPU_DSV41_L2_DRAFT_MK: force the BF16 LM-head vocab slice inside
    # the whole-draft megakernel (also auto-selected whenever MARKOV_FP8_HEAD=0).
    SGLANG_TPU_DSV41_L2_DRAFT_MK_BF16_HEAD = EnvBool(False)
    # Under the TP8 layout: bind each attention layer's local sink
    # also as an f32 (1, heads) row buffer, which csa2 takes as is and turns into its
    # (heads, 1) column inside the kernel, instead of slicing the padded per-rank sink
    # and reshaping it to a column in every layer (two small copies per layer: the
    # per-rank sink is a graph input, never a baked constant). A bound column was
    # tried first and kept one copy: XLA laid the [H, 1] parameter out {0,1} and
    # relaid it per call. Same values (bitwise); default off.
    SGLANG_TPU_DSV41_ATTN_SINK_ROW = EnvBool(False)
    # DeepSeek-V4.1: the target's attention output projection (wo_a, then wo_b)
    # as one Pallas call (models/deepseek_v41/output_projection.py). wo_a is
    # requantized to per-channel FP8 at load and its BF16 copy released. Read
    # when the plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_FUSED_OPROJ = EnvBool(False)
    # With SGLANG_TPU_DSV41_FUSED_OPROJ: the fused kernel's epilogue stores zeros
    # for the padded rows (a row-validity input) instead of a masked_fill pass over
    # the [T, 5120] projection result (bitwise). The chip-pair op does the
    # same: each core sends its row validity with its rows to the chip-mate.
    SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL = EnvBool(False)
    # With OPROJ_ROW_MASK_IN_KERNEL: a one-row (T == 1) projection runs the
    # unmasked kernel and zeroes its row outside it (the [1, 1] int32 validity
    # operand can collide with TPU7x HBM memory-space constraints). Same values.
    # Read at trace time.
    SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD = EnvBool(False)
    # With OPROJ_ROW_MASK_IN_KERNEL and OPROJ_CHIP_SPLIT: the chip-pair op takes the
    # row mask in its epilogue too (each core sends its rows' validity); off, the
    # pair op's output is masked after it.
    SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK = EnvBool(False)
    # With SGLANG_TPU_DSV41_FUSED_OPROJ: inputs of at least TWO_TILE_MIN rows (extends)
    # are cut into tiles of up to 352 rows instead of 320, the largest QUANT_ROWS
    # multiple that fits v7's 64 MiB VMEM, so a T1024 / T2048 chunk reads the
    # weights one tile fewer. Same per-row quantization and matmuls (bitwise).
    SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352 = EnvBool(False)
    # DSV4.1 fused output projection past the chain (>= 416 rows): the wo_b
    # output ping-pong reuses y's dead columns instead of its own 1.5 MiB, so
    # the tile cap rises to 384 rows (fewer tiles, fewer full weight reads at
    # T2176 / T4096-T4352). Same operations into the same output (bitwise).
    # Read at trace time; supersedes OPROJ_EXTEND_TILE_352 when both are on.
    SGLANG_TPU_DSV41_OPROJ_TILE_384 = EnvBool(False)
    # With OPROJ_TILE_384: apply the 384-row cap to every input above MAX_TILE
    # (320 rows) where it saves a tile, e.g. T=384 as one tile, instead of only
    # past the chain (>= TWO_TILE_MIN rows). Read at trace time.
    SGLANG_TPU_DSV41_OPROJ_TILE_384_UNLOCK = EnvBool(False)
    # DeepSeek-V4.1 mHC seam (shifted_post_pre_rms) calls of at least 2048 rows
    # (extend chunks) skip early gate preparation, which only pays at short inputs.
    # Same results (prep order only).
    SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE = EnvBool(False)
    # DeepSeek-V4.1 mHC post with no seam (before an Engram layer, the last layer):
    # a VPU Pallas kernel (kernels/mhc/exact_post.py) instead of TorchTPU's XLA
    # lowering of the torch post, at the row counts whose XLA sum order was
    # measured (the post's output matches it bitwise; other row counts keep the
    # torch post). Not end-to-end bitwise: reductions XLA fuses with the torch post
    # (the next layer's mix_stats) shift by a few f32 ulp.
    SGLANG_TPU_DSV41_MHC_EXACT_POST = EnvBool(False)
    # With SGLANG_TPU_DSV41_MHC_EXACT_POST: the fewest rows the exact post engages at
    # (unset = ops/mhc_exact_post.MIN_ROWS, 96). Below the Engram prefill-gate floor
    # (1024) the next consumer is the XLA Engram gate, which relayouts the kernel's
    # flat output, so recipes set 1024.
    # Fewer engagements only: bitwise to the torch post at the dropped rows.
    SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS = EnvInt(None)
    # DeepSeek-V4.1 mHC boundary into an Engram layer (L1, L14), which the shifted
    # seam declines: one seam call (kernels/mhc/shifted_post_pre_rms.py, EngramPhase)
    # runs the Engram gate on the updated residual, then the collapse, RMSNorm and
    # next gates; with the post when it is in the same program, else (the c256
    # ENGRAM_SPLIT_CUT tail) from the residual. Same seam row range. Not bitwise
    # (gate, collapse and mix sum orders). False registers nothing.
    SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM = EnvBool(False)
    # With it: seam calls of at most this many rows (decode and the extend
    # chunks: c256 4096, the carved 2112 / 2176 / 4352). Larger calls take the
    # stock chain.
    SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_MAX_ROWS = EnvInt(4352)
    # DeepSeek-V4.1 decoder tail (DecoderTail.rows): gather the rows of a 3-D
    # tensor (the [T, 4, D] residual) on its flat [T, 4 * D] view, then view the
    # result as [rows, 4, D]. The residual is a 3-D view of a 2-D buffer; gathering
    # the 3-D view makes TorchTPU copy the whole residual into a 3-D layout first
    # A row gather: bitwise.
    SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT = EnvBool(False)
    # DeepSeek-V4.1 DSpark capture (mhc_stream_mean, BF16 [T, 4, D]): the mean of the
    # four D-wide column slices of the flat [T, 4 * D] view, in FP32 and in the
    # order XLA reduces the view's stream axis, instead of x.mean(dim=1), which
    # relayouts the residual to 3-D before the reduce. Bitwise to the view mean.
    SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT = EnvBool(False)
    # With SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM: the carried form (identity post, post 0)
    # passes y as zeros instead of materialising residual stream 0 (a strided
    # copy). post is 0, so outputs equal the flag-off ones up to the
    # sign of zero. Read at trace time.
    SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y = EnvBool(False)
    # With SGLANG_TPU_DSV41_FUSED_OPROJ: in forwards of at most 64 rows per rank, the
    # two ranks on a chip split the fused output projection (each streams half of
    # wo_a's groups and half of wo_b's columns for both cores' rows;
    # kernels/dsv41_output_projection_pair.py). Rows pad to a
    # multiple of 16. Bitwise equal to the fused kernel. Needs attention DP over the
    # world at attention TP 1, two ranks per chip. False builds nothing.
    SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT = EnvBool(False)
    # With it: the pair kernel takes the unpadded rows (copies the real rows, zeroes
    # its padding rows in VMEM) instead of an XLA pad of x [T, 64, 512] to 16 rows
    # before the call (a separate XLA op per call). Bitwise.
    SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD = EnvBool(False)
    # With it: the most rows per rank the chip pair runs at (a multiple of 16, up
    # to 144; past 112 the kernel takes a 56 MiB VMEM limit instead of the 48 MiB
    # decode one: c256 T144). Unset = 64. Bitwise. Startup
    # configuration: programs already compiled keep the cap they were traced with.
    SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS = EnvInt(None)
    # With the chip pair: stream each wo_b window as this many K-row chunks (2, 4
    # or 8) and wait for each just before its matmul, at <= 48 rows per rank only.
    # Unset = one copy per window. Bitwise.
    SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS = EnvInt(None)
    # Two-shot TP all-reduce (twoshot_all_reduce.py): the kernel takes each rank's
    # mesh position as an input (a per-rank [1] int32) instead of lax.axis_index,
    # for exports that refuse partition ids (TP8 layout). Same exchange and sums,
    # bitwise. Startup configuration (read when the op is built).
    SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT = EnvBool(False)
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
    # V4.1 mHC kernel, decode shapes (rows <= VMEM_SEAM_MAX_ROWS): alias the updated
    # residual onto the incoming residual's HBM buffer, so no separate VMEM -> HBM
    # eviction copy follows the call. Bitwise.
    SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS = EnvBool(False)
    # K512 push dispatch knobs (moe/pallas/fused_moe_v2/push_fused_moe), read once
    # per op build for the shapes that push (SGLANG_TPU_DSV41_FUSED_EP_DISPATCH
    # push, or auto's push shapes; K32Z builds run K512's push path). Defaults are the
    # DSV4.1 serving configuration (TC exchange on); the fixed options
    # are fused_ep.K512_PUSH_OPTIONS.
    # Routing exchange as a TensorCore remote-DMA kernel, not XLA's all-gather.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TC_EXCHANGE = EnvBool(True)
    # Keep the expert kernel's closing all-pairs barrier.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TAIL_BARRIER = EnvBool(False)
    # HBM staging (on for K512 push): stage result tiles only in push buckets of at least this
    # many rows per rank; smaller buckets push straight from VMEM. 0 = every bucket.
    # 33 = decode buckets (<= 32 rows) push from VMEM, bitwise; larger buckets stay
    # staged.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS = EnvInt(0)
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
    # Dispatch and shard tables in one TensorCore kernel (push plan_kernel_k512.py).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLE_KERNEL = EnvBool(True)
    # With TABLE_KERNEL and EXCHANGE_ROW_GATHER: build them inside the exchange.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_EXCHANGE_TABLES = EnvBool(True)
    # With TABLE_KERNEL: the routing plan's small tables come from that kernel.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_KERNEL_PLAN_TABLES = EnvBool(True)
    # K512 push decode steps (at most 64 rows per rank): emit one more tile height
    # of this many rows below the ladder (64, 128), so a visit of a few rows runs
    # a short tile (bit-exact; one more tile height to compile per push program). 0: off.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG = EnvInt(0)
    # With SMALL_RUNG: the largest push step (rows per rank) that takes the rung.
    # 64 keeps the decode-only gate; larger values extend it to larger decode
    # buckets (e.g. 96 / 192 rows).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG_MAX_ROWS = EnvInt(64)
    # K512 push (K32Z included): hand the kernel its five per-(expert, destination)
    # transport tables [ep, g_local] instead of [g_local, ep]. A scalar-prefetched
    # table pads every SMEM row to a full 128-lane tile, so the long axis on the
    # lanes cuts the kernel's entry DMA. Same values, same reads, bitwise. Default
    # off.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR = EnvBool(False)
    # Comma-separated push buckets (rows per rank) whose routed pairs are more
    # than the pair kernel takes and not a whole number of 1024-pair tiles
    # (e.g. 80, 96, 144) that build their per-pair tables in the wide-path
    # kernels on pairs padded with routed-nowhere pairs, instead of the XLA
    # routing glue (bitwise; the exchange payload grows to the padded count).
    # Empty: off (default).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD = EnvStr("")
    # One all-pairs barrier phase opening the expert kernel and exchange, not two.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SINGLE_BARRIER = EnvBool(True)
    # 0, 1 or 2: how early the scale-slab scatter may run (2: not behind the
    # SparseCore pre-push either).
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_EARLY_SCALE_SCATTER = EnvInt(2)
    # The pair kernel (on for K512 push) with pairs on lanes and every
    # reduction over sublanes (bitwise; the default pair kernel's lane reductions
    # form one serial XLU chain). Engaged builds log "site=pair_tables_v2 used=True".
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAIR_TABLES_V2 = EnvBool(False)
    # Fused EP push steps (either expert format) with at least this many rows per rank take upstream's K32Z
    # 1024-row kernel schedule (push layer_k512.LARGE_SCHEDULE; bit-exact). 0: off.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS = EnvInt(0)
    # Router top-k: run a 1024-row push step in one row tile (bitwise).
    SGLANG_TPU_DSV41_ROUTER_1024_ROW_TILE = EnvBool(False)
    # K512 push, FP4 experts with a logical intermediate size below the padded
    # one (DeepSeek-V4.1: 2304 of 2560): stream only the logical gate/up columns
    # of each expert's w1 slab (1.31 MB less per visit; push kernel _w1_slab_copy;
    # bit-exact, the padded columns are never read).
    SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM = EnvBool(False)
    # DSV4.1 Pallas mesh check (fused_ep_mesh_check; every get_pallas_mesh builder): 0 off,
    # 1 log, 2 raise when the mesh is not rank-aligned (a device listed twice, mesh
    # position i not the runtime's device for rank i, not world-sized) or a chip-grouped
    # site's mesh splits a chip. A non-ascending placement is valid and only logged.
    SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK = EnvInt(0)
    # Fused EP push (either expert format): comma-separated local row buckets (e.g. "16,32,48"). A layer
    # whose t_local is below the largest bucket and not in the set runs the push op
    # on the smallest bucket >= t_local; the extra rows get -inf logits (routed
    # nowhere, zero output) and are sliced off. Empty keeps the unbucketed shapes.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS = EnvStr("")
    # Fused EP push (either expert format): run the replicated shared expert inside the push op (FP8
    # per-channel gate/up and down, the SwiGLU clamp) and fold the shared add
    # into the combine, instead of adding the TP1
    # shared expert outside the op. Needs SGLANG_TPU_DSV41_FUSED_EP_DISPATCH=push.
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP = EnvBool(False)
    # Fused EP push with the in-op shared expert on its unfused path: its x quant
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
    # The DSpark draft's routed MoE keeps the default gmm_v2 path (K512 experts, FP8
    # activations with one scale per 512 columns) when SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE
    # converts the target's layers to the local expert loop, which quantizes whole
    # rows. Target layers are unchanged (models/deepseek_v41/draft_default_paths.py).
    SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE = EnvBool(False)
    # The DSpark draft's shared experts are built TP-sharded, as core does by
    # default, while SGLANG_SHARED_EXPERT_TP1=1 keeps the target's replicated for the
    # fused EP kernel. Refused with SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1.
    SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP = EnvBool(False)
    # Precision-matched fused EP for the DSpark draft's MoE layers: with
    # SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 (push dispatch), each draft layer keeps the
    # fused routing, dispatch and combine but computes every (row, expert) as the
    # default gmm_v2 path does: K512 experts (also under a K32Z target), BF16 rows
    # on the dispatch quantized to FP8 per row and per 512 columns at the expert,
    # BF16 block sums, BF16 expert outputs on the combine, BF16-rounded router
    # weights; its in-op shared expert quantizes the down projection per K shard
    # as the default TP-sharded layer does. Target layers are unchanged
    # (models/deepseek_v41/draft_fused_ep_matched.py).
    SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED = EnvBool(False)
    # A check of the matched draft MoE's k tiles, as "k1,k2" (e.g. "5120,512"): the
    # tiles are always resolved at load from gmm_v2's own tiling for the draft's
    # shapes, and a set value that differs from them refuses the load. Empty: no
    # check.
    SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K = EnvStr("")
    # Dev / parity runs: for the first N calls of each matched draft MoE layer
    # (per rank), compare the matched op's routing (ids, padding masks, BF16
    # weights) with the default router run on the same logits in the served
    # draft forward, and log exact / tie / mismatch counts
    # (models/deepseek_v41/draft_router_check.py). 0 = off. Needs
    # SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1.
    SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK = EnvInt(0)
    # Static expert placement for fused EP, or for the TP8 layout's local MoE
    # (SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE: a permutation with "gate" routing only): path
    # of a per-layer permutation JSON (models/deepseek_v41/expert_layout.py).
    # Unset keeps the contiguous order.
    SGLANG_TPU_DSV41_FUSED_EP_LAYOUT = EnvStr(None)
    # How a placed layer reaches its physical slots: "slot" passes the kernel
    # its expert_slot table (logical routing, unfused finalize); "gate" permutes
    # the router weight rows and score bias to slot order at load (the kernel
    # sees physical ids, default route; same experts except on exact score ties).
    SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING = EnvStr("slot")
    # DeepSeek-V4.1 fused EP expert format: "k512" (default) requantizes the
    # checkpoint's block-32 MXFP4 experts to block 512 (dsv4_mxfp4_moe.py);
    # "k32z" converts them losslessly to K32Z operands (dsv4_mxfp4_k32z.py) in
    # the fused EP preparation. k32z needs SGLANG_TPU_DSV41_FUSED_EP=1 (checked
    # at startup); layers that keep gmm_v2 (hash-routed, NextN) still get k512.
    SGLANG_TPU_DSV41_EXPERT_FORMAT = EnvStr("k512")
    # The DSpark draft's expert format: "" follows EXPERT_FORMAT; "k32z" converts the
    # draft's fused-EP experts to K32Z while the target keeps EXPERT_FORMAT. Needs
    # SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 (checked at startup).
    SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT = EnvStr("")
    # DeepSeek-V4.1 fused EP token dispatch: "all_gather" (default), "push"
    # (fused_moe_v2's push dispatch, fused_ep.tuned_push_options) or "auto",
    # which pushes a compiled token bucket of at most fused_ep.PUSH_MAX_ROWS
    # rows per EP rank and all-gathers a larger one. Needs
    # SGLANG_TPU_DSV41_FUSED_EP=1 (checked at startup).
    SGLANG_TPU_DSV41_FUSED_EP_DISPATCH = EnvStr("all_gather")

    # DP routing by pending uncached prompt tokens (dp_prompt_backlog.py,
    # hooks/dp_prompt_backlog.py). 0 disables. m > 0: leave the stock rank when its
    # backlog exceeds the least backlogged rank's by more than m x the prompt.
    SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN = EnvFloat(0.0)
    # DeepSeek-V4.1 chat prompts: token ids of each text segment between recipe's
    # special tokens come from a bounded LRU keyed by the exact segment text, so a
    # multi-turn request tokenizes only its new text (bitwise-identical ids;
    # models/deepseek_v41/segment_token_cache.py). Read when the plugin hooks are
    # built; False registers nothing. A startup self-check or the version gate
    # can still turn it off (logged as site=segment_token_cache used=False).
    SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE = EnvBool(False)
    # Cache budgets: cached token ids, and segment text (key) bytes. An entry above
    # 1/8 of either budget is encoded but never cached.
    SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_TOKENS = EnvInt(8 * 1024 * 1024)
    SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_KEY_BYTES = EnvInt(64 * 1024 * 1024)
    # Keep the cache on with a `tokenizers` / deepseek-recipe version (or without
    # Tokenizer.encode_batch_fast) the exactness suite was not run on.
    SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED = EnvBool(False)
    # DeepSeek-V4.1 chat prompts: encode each long text segment as pieces cut where
    # the pre-tokenizer provably splits (a newline followed by an ASCII letter), all
    # pieces in one encode_batch_fast call, so one long prompt encodes on several
    # cores instead of one (bitwise-identical ids; parallel_prompt_encode.py). A
    # version gate and a startup self-check can still turn it off (logged as
    # site=parallel_prompt_encode used=False). With SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE
    # it runs inside the segment cache's proxy (segment_token_cache.py). Read when
    # the plugin hooks are built; False registers nothing.
    SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE = EnvBool(False)
    # Target piece size in characters: a piece ends at the first safe cut at or
    # after this many characters (a segment with no such cut stays whole).
    SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE_CHUNK_CHARS = EnvInt(8192)
    # Treat routed_dp_rank (X-Data-Parallel-Rank) as an affinity hint: prompts no
    # rank holds may go to a less backlogged rank, continuations follow the rank
    # holding them. False keeps it a hard route.
    SGLANG_TPU_DP_PROMPT_BACKLOG_ROUTED = EnvBool(False)
    # > 0 also moves continuations of routed requests when the backlog gap exceeds
    # this x the prompt (they then recompute it elsewhere). 0 = never.
    SGLANG_TPU_DP_PROMPT_BACKLOG_CONTINUATION_MARGIN = EnvFloat(0.0)
    # Unrouted prompts of >= one radix page (and >= 256 tokens) take the routed
    # continuation rules, hinted at the rank with the fewest requests in flight
    # (prefix affinity without X-Data-Parallel-Rank). Needs MARGIN > 0. False
    # keeps the existing unrouted rule (stock rank plus the backlog move).
    SGLANG_TPU_DP_PROMPT_BACKLOG_UNROUTED = EnvBool(False)
    # pdi keyed on the global live decoder count (hooks/pdi_by_live.py): after an
    # extend, re-arm SGLANG_TPU_PDI_LIVE_HIGH decode-only rounds when the last decode
    # step's global live count >= THRESHOLD, else SGLANG_TPU_PDI_LIVE_LOW (0 keeps
    # --prefill-decode-interval). THRESHOLD 0 = off (hook not registered).
    SGLANG_TPU_PDI_LIVE_THRESHOLD = EnvInt(0)
    SGLANG_TPU_PDI_LIVE_HIGH = EnvInt(0)
    SGLANG_TPU_PDI_LIVE_LOW = EnvInt(0)
    # Hysteresis: once HIGH, stay HIGH until the live count drops below THRESHOLD - H
    # (switch up at >= THRESHOLD). 0 = a plain threshold.
    SGLANG_TPU_PDI_LIVE_HYSTERESIS = EnvInt(0)
    # With PDI_LIVE (LOW state only): pick the decode-only rounds by the expected
    # next-pass cost, from the synced prompt-rank count of the last two extend
    # passes: HEAVY_ROUNDS after two passes with >= HEAVY_RANKS prompt ranks,
    # LIGHT_ROUNDS after two with <= LIGHT_RANKS while fewer than LIGHT_LIVE
    # decode, else LOW. HIGH and the hysteresis are unchanged. Off by default.
    SGLANG_TPU_PDI_COST_AWARE = EnvBool(False)
    SGLANG_TPU_PDI_COST_HEAVY_RANKS = EnvInt(6)
    SGLANG_TPU_PDI_COST_LIGHT_RANKS = EnvInt(3)
    SGLANG_TPU_PDI_COST_LIGHT_LIVE = EnvInt(30)
    SGLANG_TPU_PDI_COST_HEAVY_ROUNDS = EnvInt(16)
    SGLANG_TPU_PDI_COST_LIGHT_ROUNDS = EnvInt(13)
    # Backlog router's routed-prompt index per rank, in multiples of the rank's
    # KV pool (it records dispatches, not cache contents; larger keeps stale
    # holders longer).
    SGLANG_TPU_DP_PROMPT_BACKLOG_INDEX_POOL_MULT = EnvFloat(4.0)
    # Cold placement (dp_prompt_backlog.py; needs MARGIN > 0): a new prompt with no
    # cache on its hint moves off a rank scoring >= this many live requests
    # (running + min(2, pending)) to one at least 1 lower. 0 disables.
    SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_LIVE = EnvInt(0)
    # Cold placement: a target's backlog may exceed the chosen rank's by at most
    # this many uncached prompt tokens.
    SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_SLACK_TOKENS = EnvInt(1024)
    # Cold placement: at most this many pending prompts (waiting + sends since the
    # snapshot) count toward a rank's live score; -1 counts them all.
    SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_PENDING_CAP = EnvInt(2)
    # Cold placement: move only to a rank with no more pending prompts than the
    # chosen rank (keeps short new prompts off deeper queues).
    SGLANG_TPU_DP_PROMPT_BACKLOG_COLD_QUEUE_GUARD = EnvBool(False)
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
    # With LEAN_PREPARE_DECODE: a one-request verify window is one [1, W] table slice
    # cast into a fresh int64 tensor instead of a 1-element row list + torch.stack.
    # Same values, dtype, shape and ownership; host glue only. Read once.
    SGLANG_TPU_DSV41_LEAN_VERIFY_WINDOW = EnvBool(False)
    # TpuSpecWorker decode prep (HostPaddedDraftInput.prepare_for_decode): when
    # reserving new KV pages for a host-resident req_to_token pool, keep the
    # allocated token indices on host (return_host=True, skipping the unused H2D
    # upload) and write contiguous CPU row slices into req_to_token. Same pool
    # writes and allocator state (bitwise); host-side only. Default off.
    SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY = EnvBool(False)
    # Defer automatic CPython cyclic GC out of the decode critical path after
    # post-warmup handle_freeze_gc (defer_decode_gc.py): disable automatic GC
    # once warmed up, run deterministic lockstep collections at the start of
    # process_batch_result (overlapping device execution) and full collections
    # on scheduler on_idle, and re-enable on shutdown. Bitwise identical;
    # host-side only. Default off.
    SGLANG_TPU_DEFER_DECODE_GC = EnvBool(False)
    # Scheduler._forward_isolation from a per-class attrgetter: one shared field
    # snapshot (also the overlap record) and on exit only fields that no longer
    # hold their snapshot object are set back. Same state and record buffer;
    # scheduler-thread Python only (hooks/lean_forward_isolation.py).
    SGLANG_TPU_LEAN_FORWARD_ISOLATION = EnvBool(False)
    # ScheduleBatch.copy (the result-queue snapshot) without the 101-field __init__:
    # defaults plus the same 51 copied fields set directly; same values, identities
    # and __dict__ order (hooks/lean_batch_copy.py).
    SGLANG_TPU_LEAN_BATCH_COPY = EnvBool(False)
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
    # With HZ > 0: sample ONLY inside ScheduleBatch.prepare_for_extend (tag 120 +
    # requests in the batch, capped at 8); run_batch / loop phases are not wrapped and
    # LOOP is forced off. Not with other gc.callbacks users (pysample refuses).
    SGLANG_TPU_DSV41_PYSAMPLE_PREPARE_ONLY = EnvBool(False)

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
    # Price shortest-prefill-first's hold-back as admission will: each reserved
    # waiting request also costs the encoder-SWA replay rows it pays when
    # admitted, and at most prefill_max_requests - 1 requests reserve (the
    # chunk takes one slot). With the hold-back fix above also set, the fix
    # backs off from this pricing (spf_admission_reserve.py).
    SGLANG_TPU_SPF_ADMISSION_RESERVE = EnvBool(False)
    # Age promotion for shortest-prefill-first (spf_age_guard.py): a waiting
    # request older than this many seconds moves to the front of the queue,
    # oldest first (conditional progress, not a hard wall-clock bound). A safety
    # guard for aging 0, not a tuning lever. 0 disables; inert with
    # SGLANG_TPU_SRPT_PREFILL (own age guard) and when ranks share a queue.
    SGLANG_TPU_SPF_AGE_GUARD_S = EnvFloat(0.0)
    # With SGLANG_TPU_SPF_AGE_GUARD_S on: a waiting request with at least
    # SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS uncached prompt tokens is promoted
    # already after this many seconds (a giant prompt waits behind every shorter
    # one, then still pays its own long prefill). Same promotion, earlier
    # deadline; all promoted requests stay oldest first. 0 disables.
    SGLANG_TPU_SPF_AGE_GUARD_BIG_S = EnvFloat(0.0)
    SGLANG_TPU_SPF_AGE_GUARD_BIG_TOKENS = EnvInt(150_000)
    # Shortest-remaining-first prefill (srpt_prefill.py, hooks/srpt_prefill.py):
    # each pass orders the waiting prompts and the chunked one by uncached
    # tokens left; shorter whole-fit prompts run before the chunked request,
    # whose chunk may drop to 0 (it waits, keeping its KV), and a shorter
    # prompt that does not fit whole takes the chunk slot: the chunked request
    # returns to the queue with its prefix locked in the tree. Needs
    # SGLANG_PREFILL_SPF=1; replaces the SPF hold-back (and the two knobs above).
    SGLANG_TPU_SRPT_PREFILL = EnvBool(False)
    # Displace the chunked request only for a prompt shorter than this
    # fraction of its remaining tokens (each displacement replays its encoder
    # tail on resume). 1.0: any shorter prompt.
    SGLANG_TPU_SRPT_PREFILL_DISPLACE_MAX_FRAC = EnvFloat(0.5)
    # A partially prefilled request that made no progress this many passes in
    # a row runs first (its slot back). 0 disables.
    SGLANG_TPU_SRPT_PREFILL_GUARD_PASSES = EnvInt(8)
    # ... or that was held out this many seconds in total. 0 disables.
    SGLANG_TPU_SRPT_PREFILL_DISPLACE_CAP_S = EnvFloat(30.0)
    # Any waiting request this many seconds past arrival runs first (when no
    # partial is overdue). 0 disables.
    SGLANG_TPU_SRPT_PREFILL_AGE_GUARD_S = EnvFloat(0.0)
    # Prefix tokens requeued requests may keep locked per rank; at the bound
    # no further displacement (the chunk is only shortened). 0: no bound.
    SGLANG_TPU_SRPT_PREFILL_RETAIN_MAX_TOKENS = EnvInt(0)
    # When to return a displaced chunked request: "auto" in the same pass if
    # no launched step carries it, else park it one pass first; "two_pass"
    # always parks one pass (a TTFT-for-interactivity trade, like a longer
    # prefill-decode interval).
    SGLANG_TPU_SRPT_PREFILL_RELEASE_MODE = EnvStr("auto")
    # Rank by remaining tokens / (1 + wait / tau), so a waiting prompt gradually
    # overtakes fresh, slightly shorter ones (tau in seconds). 0: plain remaining.
    SGLANG_TPU_SRPT_PREFILL_AGED_KEY_TAU_S = EnvFloat(0.0)
    # Bill every prefill admission's compute budget (the per-rank chunk budget) by
    # the raw rows it runs and admit a request whole when its raw extend fits,
    # not only encoder-replay hits (hooks/replay_chunk_fit.py). KV reservations
    # stay page-ceiled and chunk cuts stay on the cut grid (SGLANG_TPU_CHUNK_GRID).
    SGLANG_TPU_RAW_CHUNK_BILLING = EnvBool(False)
    # Grid (tokens) that chunked-prefill cuts land on: 0 = the KV page (core).
    # An even divisor of the page (e.g. 128) recovers the sub-page cut floor; the
    # next chunk then resumes mid-page in its own KV page (sglang_tpu/chunk_grid.py).
    SGLANG_TPU_CHUNK_GRID = EnvInt(0)
    # Preset enabling the verified bitwise mega-v4/v5 kernel wins in one env var:
    # SGLANG_TPU_DSV41_SC_WAIT_FILLS, SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK,
    # SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS, SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED,
    # SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP, SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED,
    # SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR,
    # SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE,
    # SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY,
    # SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD,
    # SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1,
    # SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM,
    # SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE,
    # SGLANG_TPU_TWOSHOT_PER_PEER_READY,
    # SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP, and
    # SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.
    # Individual flags explicitly set to 0 or 1 take precedence over the bundle.
    # Does NOT enable HOST_CEILING_CUT or INGEST_STRIDE. Keyed in compile_cache
    # and lowered_graph_cache (changes compiled kernels). Default off.
    SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE = EnvBool(False)
    # Preset enabling the 3 winning bitwise host-tail switches in one env var:
    # SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES,
    # SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY, and SGLANG_TPU_DEFER_DECODE_GC.
    # Leaves the 3 older SLOT_TABLE_* flags OFF. Individual flags explicitly set
    # to 0 or 1 take precedence over the bundle. Host-side only; default off.
    SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE = EnvBool(False)
    # Master toggle for the 3 bitwise steady-decode host-ceiling cuts:
    # SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO, SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY,
    # and SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK. Explicit per-cut overrides win.
    # Host-side only; default off. Does NOT enable INGEST_STRIDE (> 1) and is
    # NOT silently enabled by MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_HOST_CEILING_CUT = EnvBool(False)
    # Cut #1: memoize COMMIT_IN_VERIFY fused-program binding on steady decode.
    SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO = EnvBool(False)
    # Cut #2: carry pre-extracted tensor tuples on StepCarry and cache
    # _slot_table_sources + distinct-source alias fast check.
    SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY = EnvBool(False)
    # Cut #3a: hoist steady-decode scheduler packing / on_publish partial /
    # NOOP_EVENT on sync main-thread packed reads.
    SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK = EnvBool(False)
    # Cut #3b (explicit opt-in): steady-decode ingest_requests() poll stride.
    # Values < 2 (default 1) poll every step. Never implicitly enabled by
    # HOST_CEILING_CUT or MEGA_V4_BITWISE_BUNDLE.
    SGLANG_TPU_DSV41_INGEST_STRIDE = EnvInt(1)
    # Bitwise host-only steady-decode fast path + cross-rank NUMA/thread
    # affinity fix (direct_compile, kv_handback, slot_metadata, base_spec_worker,
    # lean_verify, lean_draft, cpu_pinning, lean_forward_isolation). Default off.
    SGLANG_TPU_DSV41_HOST3_FAST = EnvBool(False)
    # Bitwise host-only extend chunk prep & long-prompt admission fast path
    # (default off; host-only Python/NumPy, unkeyed in compile_cache and
    # lowered_graph_cache; zero compiled-graph or Pallas changes).
    # Enables the existing bitwise extend metadata cuts (EXTEND_SLOT_MIRROR,
    # EXTEND_SLOT_ROW_CACHE, EXTEND_HOST_ROWS, IDLE_EXTEND_METADATA,
    # ZERO_TAIL_LEAVES, SHARED_EXTEND_POSITIONS, TAIL_TABLES_ONE_REPLACE,
    # PREPARE_EXTEND_FILL_SLICE) unless overridden individually, plus:
    # - O(1) holds_kv prefix skip in alloc_for_extend / write_cache_indices;
    # - zero-copy NumPy SIMD RadixKey.match_at & HiRadixCache offset walk;
    # - vectorized single-pass HiCache Raiden page-segment coalescing;
    # - fast NumPy plan_tail_rows, slot-mirror validation, window pages, and
    #   single-request mid-prompt draft-KV ring row skip.
    SGLANG_TPU_DSV41_EXTEND_HOST_FAST = EnvBool(False)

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


def mega_v4_bitwise_flag(field: EnvBool) -> bool:
    """Resolve one of the verified bitwise kernel switches, falling back to
    ``SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE`` when the individual flag is
    unset.

    Explicitly setting the individual flag (``=1`` or ``=0``) always wins.
    """
    if field.get():
        return True
    if field.is_set():
        return False
    return bool(envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.get())


def c4_host_tail_flag(field: EnvBool) -> bool:
    """Resolve one of the three winning bitwise host-tail flags, falling back to
    ``SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE`` when the individual flag is unset.

    Explicitly setting the individual flag (``=1`` or ``=0``) always wins.
    """
    if field.get():
        return True
    if field.is_set():
        return False
    return bool(envs.SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE.get())


def host3_fast_enabled() -> bool:
    """Whether ``SGLANG_TPU_DSV41_HOST3_FAST`` (bitwise host-only steady-decode
    fast path + cross-rank NUMA/thread affinity fix) is active. Default off."""
    return bool(envs.SGLANG_TPU_DSV41_HOST3_FAST.get())


def extend_host_fast_enabled() -> bool:
    """Whether ``SGLANG_TPU_DSV41_EXTEND_HOST_FAST`` (bitwise host-only extend
    chunk prep & long-prompt admission fast path) is active. Default off."""
    return bool(envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.get())


def extend_host_fast_flag(field: EnvBool) -> bool:
    """Resolve one of the bitwise extend-host switches, falling back to
    ``SGLANG_TPU_DSV41_EXTEND_HOST_FAST`` when the individual flag is unset.

    Explicitly setting the individual flag (``=1`` or ``=0``) always wins.
    """
    if field.get():
        return True
    if field.is_set():
        return False
    return extend_host_fast_enabled()


def host_ceiling_cut_enabled() -> bool:
    """Whether ``SGLANG_TPU_DSV41_HOST_CEILING_CUT`` is active.

    Explicitly opt-in (NOT implicitly enabled by ``MEGA_V4_BITWISE_BUNDLE``).
    """
    return bool(envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.get())


def host_ceiling_cut_flag(field: EnvBool) -> bool:
    """Resolve one of the three bitwise host-ceiling cut flags, falling back to
    ``host_ceiling_cut_enabled()`` when the per-cut flag is unset.

    Explicitly setting the per-cut flag (``=1`` or ``=0``) always wins.
    """
    if field.get():
        return True
    if field.is_set():
        return False
    return host_ceiling_cut_enabled()


def host_ceiling_ingest_stride() -> int:
    """Effective steady-decode ``ingest_requests`` stride (>= 1).

    Always defaults to 1 (disabled) unless ``SGLANG_TPU_DSV41_INGEST_STRIDE``
    is explicitly set to an integer >= 2. Never implicitly enabled by
    ``HOST_CEILING_CUT`` or ``MEGA_V4_BITWISE_BUNDLE``.
    """
    if envs.SGLANG_TPU_DSV41_INGEST_STRIDE.is_set():
        val = int(envs.SGLANG_TPU_DSV41_INGEST_STRIDE.get() or 0)
        return val if val >= 2 else 1
    return 1
