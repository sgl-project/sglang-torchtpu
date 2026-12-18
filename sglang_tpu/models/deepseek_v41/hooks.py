# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 TPU runtime hooks (compress ratios 0/1/2).

Every hook here passes V4 (no ratio-1/2 layers, no Engram, no vision layers)
through to ``original``. They are appended after sglang_tpu/hooks/dsv4.py so
that, on shared targets, they are the outer wrapper.

build_tpu_dsv41_kv_pool, get_tpu_dsv41_bytes_per_swa_token,
get_tpu_dsv41_bytes_per_full_token
  Why: KVCacheConfigurator._build_dsv4_kv_pool hardcodes DeepSeekV4TokenToKVPool
       and the V4 TPU hook rebinds it to DSV4TPUTokenToKVPool, which rejects
       ratios 1/2; DSV4PoolConfigurator budgets FlashMLA bytes per token.
  How: AROUND the three targets, bodies in
       sglang_tpu.models.deepseek_v41.memory_pool (owned by the pool module).
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: KVCacheConfigurator and DSV4PoolConfigurator query
       current_platform for the DSV4 pool class and its byte sizing.

select_tpu_dsv41_loader
  Why: each ~100 GB Engram table is one tensor, far above a per-rank Run:AI
       buffer, and every rank keeps only its TP row range of it.
  How: AFTER get_model_loader swaps in DSV41RunaiModelStreamerLoader for a
       target model with Engram layers. Routed experts take the generic
       EP-local Run:AI read (sglang_tpu.ep_weight_shard); Engram tables leave
       the stream and are read as this rank's row range.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: EngramEmbedding loads a pre-sliced row range from a
       model-owned checkpoint tensor filter.

load_tpu_dsv41_engram_rows
  Why: EngramEmbedding._load_rows slices its TP row range out of the full
       ~100 GB table, so the loader must hand it the whole table. The V4.1
       loader reads only this rank's rows (one contiguous range, concurrent
       pread), which the original would slice a second time.
  How: AROUND EngramEmbedding._load_rows; tensors tagged with ROW_START_ATTR
       are copied as-is after a row-range check, others take the original path.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: EngramEmbedding accepts a pre-sliced row range.
trace_tpu_platform_fact
  Why: the V4.1 shifted-mHC loop in DeepseekV4Model reads
       get_platform().is_blackwell inside the compiled forward;
       PlatformContext.__getattr__ uses object.__getattribute__, which Dynamo
       cannot trace, so torch.compile fails during TPU warmup.
  How: AROUND PlatformContext.__getattr__ resolves the fact through a
       torch._dynamo.assume_constant_result helper; facts are fixed once the
       process starts, before any model is traced.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: PlatformContext is Dynamo-traceable or V4.1 forward reads
       platform facts outside the compiled region.
tpu_dsv41_hc_combine
  Why: the shifted-mHC forward (DeepseekV4DecoderLayer._hc_combine and the
       model's final hc_head) calls the Triton hc_combine with no device
       guard; Dynamo cannot trace a Triton launch on TPU.
  How: AROUND sglang.kernels.ops.layernorm.mhc.mhc_combine computes the same
       fp32 weighted sum of the hc_mult copies in torch for non-CUDA tensors;
       under SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE it sums the column slices in
       XLA's reduce order instead of reducing a [T,4,D] fp32 view (not bitwise:
       the view path rounds each weighted product to bf16 before the sum; with
       _FLAT_COLLAPSE_BF16 each product is rounded to bf16 first, bitwise vs the
       view).
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: hc_combine dispatches on device like the other mHC kernels.
tpu_dsv41_mhc_stream_mean
  Why: off CUDA the DSpark capture mean (mhc_stream_mean) is x.mean(dim=1) on
       the [T,4,D] residual, a 3-D view of a 2-D buffer; TorchTPU relayouts the
       whole residual to 3-D before the reduce.
  How: AROUND sglang.kernels.ops.layernorm.mhc.mhc_stream_mean, under
       SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT, sums the four D-wide column
       slices of the flat view in FP32 in the view reduce's order and divides
       by 4 (bitwise); otherwise the original.
  Upstream PR or issue: not filed (TPU layout workaround).
  Remove when: TorchTPU bitcasts 3-D views of 2-D buffers without a relayout.

tpu_dsv41_prepare_shifted_mhc, tpu_dsv41_prepare_dspark_shifted_mhc
  Why: the fused shifted mHC boundary needs a device-resident packed mix weight.
  How: AFTER DeepseekV4ForCausalLM.post_load_weights, pack the loaded mix
       weights into nonpersistent buffers while preserving the FP32 parameters.
       Refresh initialized buffers only for the names affected by a partial load.
       Apply the same hook to DeepseekV4ForCausalLMDSpark.post_load_weights
       for draft stages. The startup-only seam misses online model loads.
  Upstream PR or issue: https://github.com/sgl-project/sglang-torchtpu/pull/2383
  Remove when: the model exposes a backend-specific post-load weight preparation
       entry point for startup and online loads.

tpu_dsv41_refresh_shifted_mhc_after_direct_update
  Why: the raw weight-update endpoint bypasses model.post_load_weights.
  How: AFTER _model_load_weights_direct, refresh any packed mix weight whose
       FP32 parameter the update wrote.
  Upstream PR or issue: https://github.com/sgl-project/sglang-torchtpu/pull/2383
  Remove when: raw weight updates notify the same weight preparation entry
       point as model.post_load_weights.

tpu_dsv41_guard_shifted_mhc_custom_loader,
tpu_dsv41_exclude_packed_mhc_from_weight_checks,
tpu_dsv41_refresh_shifted_mhc_after_weight_reset
  Why: custom loaders can bypass repacking, and weight checks must expose
       checkpoint tensors while keeping the derived copies coherent on reset.
  How: AROUND WeightUpdater.update_weights_from_tensor rejects custom loaders
       on models with packed mHC. AROUND WeightChecker._model_state omits packed
       buffers from all actions. AFTER _reset_tensors rebuilds them in place.
  Upstream PR or issue: https://github.com/sgl-project/sglang-torchtpu/pull/2411
  Remove when: derived buffers can declare update and weight-check behavior
       through a shared API.

tpu_dsv41_shifted_mhc, tpu_dsv41_shifted_draft_forward
  Why: the TPU kernel completes both sides of an mHC boundary and carries
       the next sublayer's gates and normalized input in HcState.
  How: AROUND deepseek_v4_mhc._post_fusion for target and
       DeepseekV4ForCausalLMDSpark._forward_impl for draft. The TPU draft
       path reuses the model's embedding methods and the existing mHC head
       operation. Unsupported shapes and configurations call original.
  Upstream PR or issue: https://github.com/sgl-project/sglang-torchtpu/pull/2411
  Remove when: the target boundary and draft stage runner dispatch through
       upstream platform interfaces.

register_after_load, tpu_dsv41_mhc_exact_post
  (registered only with SGLANG_TPU_DSV41_MHC_EXACT_POST=1, see exact_post_hook_specs)
  Why: mHC boundaries with no next sublayer to fuse (before an Engram layer,
       the last layer) run the torch post, which TorchTPU lowers to two XLA
       fusions with an FP32 [T, 4, 5120] intermediate in HBM.
  How: AFTER post_load_weights (target and DSpark) binds the op on TPU7x; AROUND
       deepseek_v4_mhc.post runs kernels/mhc/exact_post.py at the row counts
       whose XLA sum order it reproduces bitwise, else original. Bodies in
       sglang_tpu.models.deepseek_v41.ops.mhc_exact_post.
  Upstream PR or issue: not filed.
  Remove when: core's TPU post dispatches through a platform op.

prepare_after_load, tpu_dsv41_engram_seam_forward,
tpu_dsv41_engram_seam_with_residual
  (registered only with SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM=1, see engram_seam_hook_specs)
  Why: the boundary into an Engram layer has no next sublayer for the shifted
       seam, so the post, the Engram gate, the next combine + RMSNorm and the
       next mix_stats run as separate XLA / Pallas passes over the residual.
  How: AFTER post_load_weights marks the boundaries and binds the ops on TPU7x.
       tpu_dsv41_shifted_mhc records the marked post; AROUND
       DeepseekV4Model._forward_layers_hc_pre_from_prev scopes the record and
       the deferred gate to one layer loop; AROUND Engram.forward lets
       tpu_dsv41_engram_gate defer its gate; AROUND HcState.with_residual runs
       it as one seam call (post included when recorded) and returns the next
       input and gates. Bodies in sglang_tpu.models.deepseek_v41.ops.mhc_engram_seam.
  Upstream PR or issue: not filed.
  Remove when: core's layer loop hands the Engram gate to the boundary.
embed_replicated.prepare
  (registered only with SGLANG_TPU_DSV41_EMBED_REPLICATED=1, see
  _embed_replicated_hook_specs)
  Why: under a vocab-parallel layout every compiled target and draft forward
       all-reduces the token embedding; core builds the sharded table and has
       no seam to hold a replicated copy next to it.
  How: AFTER DefaultModelLoader.postprocess_weights (target only) all-gathers
       the shards into a non-persistent buffer on embed_tokens and wraps its
       forward: compiled graphs of at most EMBED_ROWS_MAX_TOKENS tokens read
       rows with the EMBED_ROWS kernel and no all-reduce (bitwise); eager and
       larger calls keep the original.
  Upstream PR or issue: not filed (core's SGLANG_ENABLE_EMBED_REPLICATION covers
       only the DeepSeek-V2 family's loader).
  Remove when: DeepseekV4Model builds its embedding through
       get_embedding_tp_kwargs and the TPU gather of the whole table is exact.

l2_verify_mk.prepare, l2_verify_mk.forward_layer
  (registered only with SGLANG_TPU_DSV41_L2_VERIFY_MK != off, see
  _l2_verify_mk_hook_specs)
  Why: the Layout-2 verify megakernel replaces a run of plain decoder layers;
       core's layer loop calls each layer's forward_hc_pre_from_prev and has no
       seam to run several layers as one call.
  How: AFTER DefaultModelLoader.postprocess_weights (registered last, after
       the hooks that rewrite weights there) checks the boot gate, registers
       the op, binds the attention-TP sink rows (the backend binds them again,
       in place, at its init) and builds the load-time slab / stacked expert
       tables;
       AROUND NonCudaDecoderMixin.forward_hc_pre_from_prev runs the segment at
       its first layer (entering after the boundary's qa epilogue when it
       ran), passes a stand-in state through its later layers and closes it
       with core's run_moe_post at the last; AFTER post_load_weights /
       _model_load_weights_direct / WeightChecker._reset_tensors rewrites the
       slab. Every other call keeps the original.
  Upstream PR or issue: not filed (TPU-only kernel integration).
  Remove when: the decoder loop dispatches layer ranges through a platform
       interface, or the megakernel ladder is dropped.

tpu_dsv41_engram_gate
  Why: the torch fallback of sglang.srt.layers.engram.engram_gate uses
       torch.copysign, which TorchTPU does not implement (aten::copysign.out).
  How: AROUND engram_gate keeps the original on CUDA; elsewhere computes the
       same gate via engram_host.signed_sqrt (int32 sign-bit check so -0.0
       preserves its sign, matching copysign), then the core's image-token mask.
       With SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE it reads the q * k product from
       the owning module's load-time buffer (engram_glue); the post-load,
       direct-update, custom-loader and weight-reset hooks above refresh it.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: TorchTPU implements aten::copysign or engram_gate avoids it.

tpu_dsv41_engram_worker_forward
  Why: hashing on CPU from device input_ids/positions stalls every decode step
       on D2H copies and oversubscribes PyTorch's intra-op thread pool across
       8 scheduler processes. Core TpModelWorker.forward_batch_generation has
       no host-input preparation seam before ForwardBatch construction.
  How: AROUND TpModelWorker.forward_batch_generation captures the scheduled
       batch's host Engram windows (including folded encoder SWA replay prefixes
       and speculative extends) without waiting for step N-1's sampled token
       (overlap holes are resolved right before the compiled forward), records
       PendingTokens after non-speculative sampling, and clears per-step state
       in finally. Unsupported modes (warmup, non-folded two-pass SWA replay
       hits, beam search, PP/CP/DCP > 1) fall back cleanly.
  Upstream PR or issue: not filed (ported from sgl-project/sglang-torchtpu#2092).
  Remove when: upstream exposes a worker-level host-input preparation seam.

tpu_dsv41_engram_embed_init, tpu_dsv41_engram_embed_forward,
tpu_dsv41_hasher_forward
  Why: TPU serves Engram only from one host table per node shared by the DP
       ranks (SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1, layout "shared"); the
       in-graph lookup of HBM tables returned wrong outputs under attention DP
       and its offloaded gather halted a SparseCore. _HostTable pins its
       mapping with cudaHostRegister, EngramEmbedding queries the current CUDA
       device for its host read order, and the core lookup reads the table
       from a GPU.
  How: AROUND EngramEmbedding.__init__ rejects any other placement on TPU and
       builds the table with cudaHostRegister and the CUDA device query
       stubbed out. The V4 compile policy and its forward shim
       (deepseek_v41/compile_policy.py) hash on the host and stage packed rows
       via double-buffered async raw DMA; inside the graph
       EngramHasher.forward returns the staged row ids and
       EngramEmbedding.forward unpacks and dequantizes the staged rows.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: the device can read host tables, or the in-graph HBM lookup
       is correct under attention DP.

allow_tpu_dsv41_encoder_replay
  Why: validate_deepseek_v41_features rejects --enable-encoder-swa-bounded-replay
       on hardware other than CUDA and gfx950 with one inline check, so the TPU
       request window and folded replay rows cannot be enabled. Every other check
       (prefill graphs, CP, ROCm DP, PD, mixed chunk, LoRA, radix sessions) must
       still apply, except mixed chunk for mixed prefill + verify DP steps,
       which fold replay into their prompt part, a plain extend.
  How: AROUND the validator; for a V4.1 model on TPU with the flag it runs the
       original with the module's get_platform reporting CUDA and not ROCm, the
       only two platform facts the validator reads. An unset
       --enable-decoder-swa-bounded-replay is first resolved off, since the
       validator defaults it on for CUDA and TPU attention has no decoder replay.
       With mixed prefill + verify DP steps selected it hides enable_mixed_chunk
       from the validator's view.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR3).
  Remove when: the validator asks current_platform whether it folds encoder
       SWA replay.

fold_tpu_dsv41_encoder_replay
  Why: encoder_swa_replay._fold_batch concatenates each hit's replay rows with
       the scheduled rows assuming one device and int64 slots: replay token ids
       go to runner.device and replay slots are read from req_to_token. On TPU
       req_to_token is host-resident (SGLANG_TPU_REQ_TO_TOKEN_ON_HOST), the
       DSpark spec worker stages input_ids and out_cache_loc on the host, and the
       compiled extend graph rejects an int64 out_cache_loc (it is int32).
  How: AROUND _fold_batch for the V4.1 TPU pool: runs the original against a
       runner view whose device is input_ids' device and whose req_to_token
       returns int64 slots on out_cache_loc's device, with out_cache_loc cast to
       int64 once up front and the slots read from req_pool_indices_cpu; then
       casts the folded out_cache_loc back to the scheduled dtype and moves
       scheduled_row to the runner's device, where the original places it. The
       Engram predecessor rows stay on the host when the Engram device history
       consumes them (or with host padding): it pads host rows to the request
       bucket and uploads them, as the unfolded rows; device rows at the live
       request count would compile a pad program per count while serving.
       keep_rows and row_floor stay on the host: the
       attention metadata reads them there, and a device copy at the live row
       count would cost a readback per extend.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR3).
  Remove when: _fold_batch builds the replay rows on the scheduled tensors'
       devices and keeps out_cache_loc's dtype.

drop_tpu_dsv41_folded_rows
  Why: encoder_swa_replay.drop_folded_rows gathers the scheduled rows of a
       folded extend's hidden at their live count. On TPU that gather, and the
       draft KV writer's re-pad of its result, compile a program per extend
       length; the spec workers read the hidden at the token bucket.
  How: AROUND drop_folded_rows for host keep_rows (fold_tpu_dsv41_encoder_replay):
       gathers with a host-built index of the hidden's own row count whose head
       is keep_rows; the tail rows repeat the last row, and the spec workers write
       rows past the live tokens to slot 0, as for the target's padding rows.
       SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER (once the block spec worker warmed
       the writer's forms): stores the index as hidden_states_row_index instead,
       and the compiled draft KV writer gathers by it as its first op.
  Upstream PR or issue: not filed (V4.1 TPU bring-up).
  Remove when: drop_folded_rows keeps the hidden's row count.

check_tpu_dsv41_decoder_replay (in allow_tpu_dsv41_encoder_replay)
  Why: validate_deepseek_v41_features rejects --enable-decoder-swa-bounded-replay
       under attention DP (input_ids_global is a DP-wide gather), but the TPU
       backend gives every DP rank the same padded decoder row bucket and
       re-gathers the decoder rows' DP-wide ids (decoder_replay.py); TPU plans
       pure extends only and needs encoder SWA replay under the radix cache.
  How: the validator wrapper runs the TPU rules (prefill graphs, mixed chunk,
       radix cache), then the original with a resolving view that reports the
       flag off, so every other check still applies.
  Upstream PR or issue: not filed (decoder CED prefill on TPU).
  Remove when: the core validator asks the platform about DP decoder tails.

decoder_replay_sync.hook_specs (decoder SWA bounded replay scheduler state;
WRITER_IN_TAIL's sampled column)
  Why: the TPU backend needs each extend request's full fill length (the
       "prompt" row rule) and every DP rank's decoder row count (the shared
       decoder row bucket); core's ScheduleBatch, ForwardBatch and MLP sync
       carry neither. SGLANG_TPU_DSV41_WRITER_IN_TAIL needs whether any DP
       rank's batch samples (every rank must pick the same verify program).
  How: AFTER prepare_for_extend / convert_decode_to_extend / copy keep
       ScheduleBatch.decoder_fill_lens; AFTER ForwardBatch.init_new copies it
       and global_decoder_rows, and AFTER EagerRunner.load_batch carries them
       to the ForwardBatch it rebuilds from dataclass fields; while prepare_mlp_sync_batch_raw runs with a
       decoder-replay backend, the MLP-sync info tensors carry one more column
       (this rank's rows; idle slots 0), read back after all_gather /
       finalize_local and set on the synced batch by _update_gather_batch.
       AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev stops the
       layer loop at the first decoder layer when no DP rank keeps a decoder
       row (bucket 0; every row is mid-prompt and unread), on every rank
       together, with zero DSpark aux rows for skipped capture layers.
       AROUND DeepseekV4Model.forward puts the DSpark capture (hidden,
       pre-head, aux rows; core leaves them in the tail layout) back in the
       full layout, and the causal-LM head of that forward reads an identity
       tail (AROUND DeepseekV4ForCausalLM.forward clears it).
       AROUND deepseek_v4._scatter_tail_rows zero-initializes the full layout
       for the TPU tail (core leaves rows outside the tail unset, but under the
       "prompt" rule the logits processor reads the last row of a chunk that
       kept no decoder rows); other tails go to core unchanged.
  Upstream PR or issue: not filed (decoder CED prefill on TPU).
  Remove when: core carries per-rank decoder rows in the MLP sync.

init_tpu_dsv41_pool_configurator
  Why: DSV4PoolConfigurator.__init__ counts the DSpark draft layers kept in a
       per-request SWA ring as a local; get_tpu_dsv41_swa_fixed_bytes prices those
       ring pages in the TPU layout and needs the count.
  How: AROUND __init__: after the original, set draft_ring_layers by core's rule
       and assert it agrees with the paged_draft_layers core kept.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR4).
  Remove when: the configurator exposes the draft ring layer count.

derive_tpu_dsv41_pool_sizes, build_tpu_dsv41_allocator, get_tpu_dsv41_swa_fixed_bytes
  Why: under --enable-encoder-swa-bounded-replay the core sizes the paged SWA pool
       at 0 tokens (SWA lives in the request window), which the TPU 8-page SWA
       floor in _derive_pool_sizes refuses; the allocator builder then takes the
       core PagedTokenToKVPoolAllocator, whose alloc paths launch Triton; and the
       configurator prices core's FlashMLA-packed window instead of the TPU
       window's bf16 pages.
  How: AROUND each target, bodies in sglang_tpu.models.deepseek_v41.memory_pool:
       skip the floor for a 0-token SWA size only, bind the module's
       PagedTokenToKVPoolAllocator to the TPU paged allocator, and swap the
       window bytes. Every other case calls the original unchanged.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR3).
  Remove when: the SWA floor skips pools without a paged SWA allocator, that
       allocator arm asks current_platform for its class, and the configurator
       asks the pool for its window bytes.

trace_tpu_env_default
  Why: EnvField._resolve_default calls callable(self.default) for lazily
       computed defaults (e.g. SGLANG_DP_USE_REDUCE_SCATTER = EnvBool(_default_hip)),
       which Dynamo cannot trace; the V4.1 MoE DP path reads it in the forward.
  How: AROUND EnvField._resolve_default resolves the default through a
       torch._dynamo.assume_constant_result helper keyed by the env name;
       defaults depend only on the platform, fixed before any model is traced.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR1).
  Remove when: callable env defaults are resolved at import or are traceable.

tpu_dsv41_dspark_attention, tpu_dsv41_dspark_forward,
tpu_dsv41_dspark_write_target_hidden_kv
  Why: DSparkAttention.forward and write_target_hidden_kv write the draft KV
       with the CUDA FlashMLA writer, and the attention inverse-rotates its
       output, which CSA2 already does; the draft forward returns no
       next_draft_tokens, which TpuBlockSpecWorker reads for greedy drafts.
  How: AROUND each when the draft runs on the CSA2 backend (dspark.py):
       attention goes through the backend's prepare_mqa_qkv and non-causal
       forward, then wo_a / wo_b; the KV write publishes into the CSA2 SWA
       pages; the forward appends the greedy Markov chain in-graph, as
       vllm-torchtpu models/vllm/deepseek_v41/v2/dspark.py does.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR2).
  Remove when: the V4 draft reads its KV write and inverse RoPE from the
       attention backend and returns draft tokens.

tpu_dsv41_dspark_compute_base_logits
  Why: under attention DP each rank's lm_head holds the full vocab
       (tp_size 1), but gather_and_crop_vocab gathers over the full TP group
       and keeps TP rank 0's rows, so every rank drafted rank 0's tokens.
  How: AROUND compute_base_logits projects this rank's rows without a gather
       when the head is unsharded.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR2).
  Remove when: compute_base_logits gathers over the lm_head's own group.

tpu_dsv41_vocab_parallel_load_weights, tpu_dsv41_vocab_parallel_lm_head
  Why: under attention DP at attention TP 1 every rank holds the whole LM head
       and reads all 1.32 GB of it at every target verify and DSpark draft call
       to score its own few rows; core has no head split over the DP ranks that
       keeps each rank's own rows (--enable-tp-lm-head-all-to-all shards over
       the TP group, which DSpark under DP rejects).
  How: with SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD, AROUND
       DeepseekV4ForCausalLM.load_weights keeps only this rank's vocab slice of
       a V4.1 target's head (vocab_parallel_head.shard_lm_head), and AROUND
       LogitsProcessor._compute_lm_head_rows scores a split head through the
       vocab-parallel op; the DSpark draft's tpu_compute_base_logits shares it.
  Upstream PR or issue: not filed (V4.1 TPU serving).
  Remove when: core shards the LM head over the vocab across the DP ranks
       with each rank's logits rows returned to it.

tpu_dsv41_vocab_parallel_top1
  Why: under simulated real-draft-token acceptance the accept reads only each
       verify row's top-1 token, but the split head returns [T, V] logits through
       a full-vocab all-to-all; core's distributed top-k needs a TP gather the
       DP-attention head does not use.
  How: under simulated real-draft-token acceptance with the FP8 head, AROUND
       LogitsProcessor._get_distributed_top_k scores a split head through its
       top-1 op (vocab_parallel_head.vocab_parallel_top1), which exchanges one
       (value, id) pair per row and shard.
  Upstream PR or issue: not filed (V4.1 TPU benchmark simulation).
  Remove when: core's distributed top-k serves a vocab-parallel head under DP
       attention.

tpu_dsv41_carry_mirrored_padding
  Why: host_input_mirror hands build_forward_metadata the host copies of a
       batch's positions, out_cache_loc and req_pool_indices only while the
       batch holds the exact device tensors they describe, and
       ForwardBatch._pad_inputs_to_size (DP MLP sync) rebuilds all three with
       torch.cat, a new tensor even at an unchanged size; every record a spec
       worker made before the runner fell back to a blocking device read.
  How: AROUND _pad_inputs_to_size moves each record to the padded tensor and
       zero-pads its host copy the same way (host_input_mirror.carry_padding).
  Upstream PR or issue: not filed (V4.1 TPU serving).
  Remove when: the padding returns a field unchanged when it has nothing to
       append, and records follow the fields they describe.

tpu_dsv41_carry_mirror_to_loaded_batch
  Why: host_input_mirror ties its records to the ForwardBatch object, and on
       TPU EagerRunner.load_batch hands the forward a dataclasses.replace copy;
       build_forward_metadata then finds no record and reads positions,
       out_cache_loc and req_pool_indices back from the device, blocking on
       the previous forward (three reads before every draft and verify).
  How: AROUND EagerRunner.load_batch moves the record to the returned copy
       (host_input_mirror.carry_batch); the copy holds the same tensors.
  Upstream PR or issue: not filed (V4.1 TPU serving).
  Remove when: records follow the fields they describe across batch copies.

tpu_dsv41_defer_engram_commit, tpu_dsv41_flush_engram_before_prebuilt
  Why: the target's Engram history lives on the host (engram_host), so
       committing a verify reads its outputs back and blocks the host for the
       whole verify; core commit_after_verify also writes padded rows into
       req slot 0.
  How: AROUND NgramEmbeddingManager.update_after_verify queues the commit;
       the next host Engram staging (compile_policy) applies the queue, and a
       PD prebuilt batch, which writes history rows in _prepare_engram_history
       without staging, applies it first. With the device Engram hash
       (engram_mirror) the queued commit also applies to the device history
       mirror at once, and the prebuilt write re-uploads the mirror. With the
       device-owned history (engram_device_history) nothing queues: the commit
       applies on the device only, and _prepare_engram_history runs against a
       host stand-in hasher so its rows stay on the host and enter the device
       history as inputs.
  Upstream PR or issue: not filed (V4.1 TPU bring-up, PR2).
  Remove when: the Engram history lives on the device and commits in-graph.

tpu_dsv41_dspark_prepare_markov_after_load (markov_shard.py)
  (registered only with SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD=1)
  Why: the TPU greedy Markov drafts read both ~66 MB Markov tables at every
       draft step (one-hot w1 lookup over the whole vocab, full w2 bias),
       a full-table stream on every cycle; core's TP-sharded path assumes
       TP rows and NCCL, not attention DP with a vocab-parallel head.
  How: AFTER the draft's post_load_weights: slice this rank's vocab rows of
       w1/w2 into buffers and build the SPMD op greedy_markov_drafts calls.
       AFTER _model_load_weights_direct (tpu_dsv41_dspark_refresh_markov_after_
       direct_update): the raw update API bypasses post_load_weights, so copy
       the updated rows into the same buffers in place.
  Upstream PR or issue: not filed.
  Remove when: core shards the Markov drafts under attention DP.

engram_hbm.release_hook_specs (engram_hbm.py)
  (registered only with SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES=1)
  Why: after the host Engram tables are released no weight write can be
       undone, and the update preflight scans only the selected model (a draft
       selector misses the target's released embeddings it shares).
  How: AROUND weight_updater._unsupported_derived_weight_cache_error returns the
       release error for any model once this process released its tables;
       BEFORE weight_updater._model_load_weights_direct and
       WeightChecker._reset_tensors (writers that skip the preflight) raise it.
  Upstream PR or issue: not filed (DSV4.1 TPU Engram HBM host release).
  Remove when: the preflight accepts a process-wide refusal and both writers
       check it.

tpu_dsv41_prepare_engram_hbm_after_load (engram_hbm.py)
  (registered only with SGLANG_TPU_DSV41_ENGRAM_HBM other than "off")
  Why: the host Engram path packs every layer's rows on the host each step; a
       layer whose table is split over the attention-DP ranks' HBM stages only
       its hash ids. The shared host table is complete only after
       load_weights' finish_load barrier (post_load_weights runs before it).
  How: AFTER DeepseekV4ForCausalLM.load_weights (inside load_model, before
       the KV pool is sized from free HBM) uploads this rank's shard of each
       HBM layer ("first": one, "all": every Engram layer) and builds the SPMD
       lookup op that engram_host.staged_lookup calls.
  Upstream PR or issue: not filed.
  Remove when: the Engram lookup has a device path that works under attention DP.

prepare_tpu_dsv41_fused_ep
  (registered only with SGLANG_TPU_DSV41_FUSED_EP=1, see fused_ep_hook_specs)
  Why: the fused EP kernel (fused_ep_moe_v2) needs its own expert layout,
       converted from the gmm_v2 FP4 expert tensors, which exist only after the
       quant methods' process_weights_after_loading. The platform's
       process_model_after_loading is only called from a model's
       post_load_weights (Kimi-K3 today), which runs inside load_weights,
       before DefaultModelLoader.postprocess_weights: too early.
  How: AFTER DefaultModelLoader.postprocess_weights (after
       prepare_model_for_fused_moe_decode, before precompile) converts the
       eligible layers' experts, builds the op and sets mlp.dp_local_forward,
       which NonCudaDecoderMixin._run_moe_ffn_dp_sync (deepseek_v4_platform_stage)
       calls with this rank's rows. Bodies in
       sglang_tpu.models.deepseek_v41.fused_ep_op.
  Upstream PR or issue: not filed.
  Remove when: the loader offers a platform step after quant-method weight
       processing.
prepare_tpu_dsv41_engram_columns
  (registered only with SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL=1, see
  engram_columns_hook_specs)
  Why: in a decode step every attention-DP rank streams the whole FP8 Engram
       wkv weight for a few rows; the chip's two cores can split its columns.
       The per-channel FP8 weight exists only after the quant methods' weight
       processing (same timing problem as the fused EP layout).
  How: AFTER DefaultModelLoader.postprocess_weights copies this rank's column
       slice of each Engram wkv into buffers and re-classes the layer as
       ColumnSplitWkv, whose forward runs the chip-pair op for at most 32 rows
       per rank. Bodies in sglang_tpu.models.deepseek_v41.engram_columns.
  Upstream PR or issue: not filed.
  Remove when: core grows a column-parallel seam for replicated linears.

draft_default_paths.init_draft_moe
  (registered only with SGLANG_TPU_DSV41_DRAFT_DEFAULT_MOE=1,
  SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP=1 or
  SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1, see draft_default_paths.hook_specs)
  Why: the target's local expert loop (LOCAL_EXPERT_MOE) and replicated shared
       experts (SGLANG_SHARED_EXPERT_TP1) also reach the DSpark draft, whose MoE
       layers are the same DeepseekV2MoE class; both quantize the draft more
       coarsely than the default gmm_v2 path and TP-sharded shared experts.
  How: AROUND DeepseekV2MoE.__init__ marks a draft (is_nextn) layer's experts, so
       the TPU MoE preparation keeps them on gmm_v2, and builds its shared experts
       with SGLANG_SHARED_EXPERT_TP1 overridden off; with the matched draft MoE,
       has its replicated shared down projection also keep its weight quantized
       per K shard (fp8_linear.K_SHARDS_ATTR). Bodies in
       sglang_tpu.models.deepseek_v41.draft_default_paths.
  Upstream PR or issue: not filed.
  Remove when: the target settings stop applying to NextN layers.

hicache.no_draft_host_copy (hicache.py; registered only with
  SGLANG_TPU_DSV41_HICACHE=1, see hicache_hook_specs)
  Why: with --enable-hierarchical-cache, BaseSpecWorker._build_hicache_draft_plan
       makes the DSpark draft pool a host sidecar, but that pool is a per-request
       ring with no kv_source page, rebuilt on any prefix hit like an HBM hit.
  How: AROUND it returns the empty plan (no draft offload) for a V4.1 target.
  Upstream PR or issue: not filed.
  Remove when: the spec worker asks the draft pool whether it holds prefix pages.

drop_tpu_dsv41_generic_rope
  (registered only with SGLANG_TPU_DSV41_DROP_GENERIC_ROPE=1, see generic_rope_hook_specs)
  Why: every MQALayer builds a generic RoPE wrapper whose cos/sin tables (0.5 GiB
       per rank at a 1M context) only the ratio-4/128 compressor and indexer and
       the NPU path read; TPU attention reads the layer's freqs_cis.
  How: AFTER DefaultModelLoader.postprocess_weights swaps each wrapper for a
       stand-in that raises if called, drops the factory cache entries, and fails
       if any wrapper or table is still referenced. Bodies in
       sglang_tpu.models.deepseek_v41.generic_rope.
  Upstream PR or issue: not filed.
  Remove when: core builds the wrapper only for the layers that read it.

prepare_tpu_dsv41_fused_oproj, MQALayer._project_wo_a / _project_wo_b
  (registered only with SGLANG_TPU_DSV41_FUSED_OPROJ=1, see fused_oproj_hook_specs;
  SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ=1 alone registers only the prepare hook, which
  then prepares the DSpark draft's stages for dspark_attention_forward)
  Why: the attention output projection runs wo_a (BF16 einsum) and wo_b (FP8
       linear) as two programs with the wo_a result round-tripping HBM. The
       fused kernel does both in one Pallas call and needs
       wo_a as per-channel FP8, which exists only after the quant methods'
       weight processing (same timing problem as the fused EP layout).
  How: AFTER DefaultModelLoader.postprocess_weights requantizes each eligible
       target layer's wo_a and releases the BF16 copy. AROUND _project_wo_a
       applies the inverse RoPE and hands the attention output on; AROUND
       _project_wo_b runs the kernel for every token count. Bodies in
       sglang_tpu.models.deepseek_v41.output_projection.
  Upstream PR or issue: not filed.
  Remove when: core grows an output-projection seam for fused kernels.

prepare_tpu_dsv41_tp8_wo_a, MQALayer._project_wo_a
  (registered only with SGLANG_TPU_DSV41_TP8_WO_A_FP8=1, see tp8_wo_a_hook_specs)
  Why: under the DSV4.1 TP8 layout each rank's one-group wo_a runs as a BF16 einsum
       (8.4 MB per layer); the fused
       o-proj kernel needs 8 groups per call.
  How: AFTER DefaultModelLoader.postprocess_weights requantizes the TP8 target
       layers' wo_a to per-channel FP8 and releases the BF16 copy; AROUND
       _project_wo_a applies the inverse RoPE and runs the TPU dense FP8 linear.
       Bodies in sglang_tpu.models.deepseek_v41.tp8_wo_a.
  Upstream PR or issue: not filed (DSV4.1 TP8 layout).
  Remove when: core runs an FP8 wo_a on TPU, or the fused o-proj admits one group.

mark_weights_loaded, refuse_direct_load, refuse_weight_reset
  (registered only with SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS=1, see
  bake_small_constants_hook_specs)
  Why: baked graphs hold small model tensors' trace-time values, so baking must
       wait for the real weights, and the writes that skip the
       _derived_weight_cache_error check must be refused.
  How: AFTER ModelRunner.load_model marks the model loaded; BEFORE
       weight_updater._model_load_weights_direct and
       WeightChecker._reset_tensors raise for a model with baked tensors.
       Bodies in sglang_tpu.models.deepseek_v41.bake_small_constants.
  Upstream PR or issue: not filed (DSV4.1 TPU launch-arity work, L2).
  Remove when: ModelRunner exposes a weights-loaded state and both writers
       check _unsupported_derived_weight_cache_error.

sp_prefill.prepare, sp_prefill.forward_layers, sp_prefill.forward_layer,
sp_prefill.attention_forward, sp_prefill.moe_forward
  (registered only with SGLANG_TPU_DSV41_L2_SP_PREFILL=1, see _sp_prefill_hook_specs)
  Why: the Layout-2 prefill repeats every row's work on all eight ranks; core's
       layer loop has no seam to run its encoder layers sequence-parallel (rows
       split across the attention-TP ranks between layers).
  How: AFTER DefaultModelLoader.postprocess_weights checks the boot gate and
       copies every rank's wq_b / wo_a / wo_b shard onto each rank (after the TP8
       FP8 wo_a requantization); AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev
       marks a 2048-row pure extend as SP; AROUND
       NonCudaDecoderMixin.forward_hc_pre_from_prev narrows an encoder layer's
       mHC state to this rank's rows and gathers it back before the layers the
       loop reads at full rows (Engram, DSpark capture, late_layer_start);
       AROUND MQALayer.forward and NonCudaDecoderMixin._run_moe_ffn_dp_sync run
       those layers' attention and MoE on the local rows. Every other call keeps
       the original. Bodies in sglang_tpu.models.deepseek_v41.sp_prefill.
  Upstream PR or issue: not filed (TPU-only layout).
  Remove when: the decoder loop exposes a sequence-parallel layer seam, or the
       SP prefill is dropped.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def build_tpu_dsv41_kv_pool(original, kvc, *args, **kwargs):
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        build_tpu_dsv41_kv_pool as _impl,
    )

    return _impl(original, kvc, *args, **kwargs)


def get_tpu_dsv41_bytes_per_swa_token(original, configurator) -> float:
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        get_tpu_dsv41_bytes_per_swa_token as _impl,
    )

    return _impl(original, configurator)


def get_tpu_dsv41_bytes_per_full_token(original, configurator) -> float:
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        get_tpu_dsv41_bytes_per_full_token as _impl,
    )

    return _impl(original, configurator)


def allow_tpu_dsv41_encoder_replay(original, server_args):
    import contextlib
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.arg_groups import deepseek_v4_hook as validator
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.runtime_context import get_platform

    cfg = validator.resolving_view(server_args)
    if (
        not get_platform().is_tpu
        or validator.model_config_of(server_args).hf_config.model_type != "deepseek_v41"
    ):
        return original(server_args)
    if cfg.enable_decoder_swa_bounded_replay is None:
        # Under the CUDA spoof below the validator defaults decoder replay on;
        # TPU serves it only when asked for.
        declare_resolution(
            server_args,
            "allow_tpu_dsv41_encoder_replay",
            enable_decoder_swa_bounded_replay=False,
        )
    with contextlib.ExitStack() as stack:
        if cfg.enable_decoder_swa_bounded_replay:
            check_tpu_dsv41_decoder_replay(cfg)
            # Core's decoder-replay checks (DP attention, prefill graphs) are
            # replaced by the TPU rules above.
            view = validator.resolving_view
            stack.enter_context(
                patch.object(
                    validator,
                    "resolving_view",
                    lambda args: _WithoutDecoderReplay(view(args)),
                )
            )
        if cfg.enable_encoder_swa_bounded_replay:
            cuda = SimpleNamespace(is_cuda=True, is_hip=False)
            stack.enter_context(patch.object(validator, "get_platform", lambda: cuda))
            if _mixed_verify_config(cfg):
                # A mixed prefill + verify step folds replay into its prompt
                # part, a plain extend; the verify rows replay nothing. Core
                # rejects mixed chunks for the 1-token-decode mixing it does.
                mixed_view = validator.resolving_view
                stack.enter_context(
                    patch.object(
                        validator,
                        "resolving_view",
                        lambda args: _MixedChunkHidden(mixed_view(args)),
                    )
                )
        return original(server_args)


class _WithoutDecoderReplay:
    """A resolving view that reports --enable-decoder-swa-bounded-replay off."""

    def __init__(self, cfg):
        object.__setattr__(self, "_cfg", cfg)

    def __getattr__(self, name):
        if name == "enable_decoder_swa_bounded_replay":
            return False
        return getattr(object.__getattribute__(self, "_cfg"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_cfg"), name, value)


class _MixedChunkHidden:
    """A resolving view that reports --enable-mixed-chunk off."""

    def __init__(self, cfg):
        object.__setattr__(self, "_cfg", cfg)

    def __getattr__(self, name):
        if name == "enable_mixed_chunk":
            return False
        return getattr(object.__getattribute__(self, "_cfg"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_cfg"), name, value)


def check_tpu_dsv41_decoder_replay(cfg) -> None:
    """TPU rules of --enable-decoder-swa-bounded-replay beyond core's.

    The backend plans decoder rows for pure extends only, so mixed chunks are out,
    except mixed prefill + verify steps under DSpark and attention DP
    (sglang.srt.speculative.mixed_verify), which run a TARGET_VERIFY then a pure
    extend (decoder replay applies to the pure extend only). The radix
    cache would hand a hit decoder SWA rows that were never computed (only each
    earlier request's tail ran the decoder), so it needs encoder SWA replay, which
    keeps no SWA in the cache and rebuilds the window.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend

    if cfg.cuda_graph_config.prefill.backend != Backend.DISABLED:
        raise ValueError(
            "--enable-decoder-swa-bounded-replay cannot be combined with the "
            "prefill CUDA graph"
        )
    if cfg.enable_mixed_chunk and not _mixed_verify_config(cfg):
        raise ValueError(
            "--enable-decoder-swa-bounded-replay on TPU cannot be combined with "
            "--enable-mixed-chunk"
        )
    if not cfg.disable_radix_cache and not cfg.enable_encoder_swa_bounded_replay:
        raise ValueError(
            "--enable-decoder-swa-bounded-replay with the radix cache requires "
            "--enable-encoder-swa-bounded-replay on TPU"
        )


def _mixed_verify_config(cfg) -> bool:
    """The mixed prefill + verify server configuration (mixed_verify_enabled
    reads the published runtime context, which the validator runs before)."""
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import attn_dp_enabled_of

    algorithm = cfg.speculative_algorithm
    return (
        bool(cfg.enable_mixed_chunk)
        and algorithm is not None
        and attn_dp_enabled_of(cfg)
        # DSpark on the experimental spec worker, as mixed_verify_enabled.
        and current_platform.supports_spec_mixed_verify_dp(str(algorithm))
    )


class _SlotsOnDevice:
    """req_to_token view: each indexed slice as int64 on ``device``."""

    def __init__(self, table: torch.Tensor, device: torch.device):
        self._table = table
        self._device = device

    def __getitem__(self, key) -> torch.Tensor:
        # Cast where the table lives, then copy: a cast on the device after the
        # copy is a program per replay length.
        return self._table[key].to(torch.int64).to(self._device)


def _host_pads_rows(batch) -> bool:
    """SGLANG_TPU_DSV41_HOST_PAD_PREP with the prompt on the host: the folded
    predecessor rows stay there too, as the unfolded rows do (the host-rows
    hasher), and the device history pads them on the host to the bucket
    (engram_device_history._extend_rows) instead of on the device per request
    count."""
    from sglang_tpu.envs import envs as tpu_envs

    return (
        tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.get()
        and batch.input_ids.device.type == "cpu"
    )


def _device_history_owns_rows(runner) -> bool:
    """Whether the Engram device history (engram_device_history) consumes this
    runner's extend predecessor rows. Its stage pads host rows to the extend's
    request bucket on the host and uploads them (_extend_rows), as the unfolded
    rows arrive (the host-rows hasher); rows already on the device are padded
    there, at the live request count: a new_zeros + cat program per request
    count and a clamp_max at the bucket, compiled while serving (one set per
    folded extend of 1..4 requests)."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    model = getattr(runner.model, "model", None)
    hasher = getattr(model, "engram_hasher", None)
    return hasher is not None and engram_host.device_history(hasher) is not None


def fold_tpu_dsv41_encoder_replay(original, *, batch, runner, rows):
    """AROUND encoder_swa_replay._fold_batch: fold on the scheduled tensors'
    devices and keep out_cache_loc's dtype."""
    from copy import copy
    from types import SimpleNamespace

    import msgspec

    from sglang.srt.runtime_context import get_platform
    from sglang_tpu.models.deepseek_v41.memory_pool import DSV41TPUTokenToKVPool

    if not get_platform().is_tpu or not isinstance(
        runner.token_to_kv_pool, DSV41TPUTokenToKVPool
    ):
        return original(batch=batch, runner=runner, rows=rows)
    loc = batch.out_cache_loc
    scheduled = copy(batch)
    # One cast here makes the original's per-request .long() calls no-ops.
    scheduled.out_cache_loc = loc.to(torch.int64)
    slots_cpu = batch.req_pool_indices_cpu
    if slots_cpu is not None:
        # The original indexes the host req_to_token by each request's slot; a
        # device slot would be read back (and flush the device queue) per hit.
        scheduled.req_pool_indices = slots_cpu
    # The original reads only these three runner fields.
    view = SimpleNamespace(
        device=batch.input_ids.device,
        model=runner.model,
        req_to_token_pool=SimpleNamespace(
            req_to_token=_SlotsOnDevice(
                runner.req_to_token_pool.req_to_token, loc.device
            )
        ),
    )
    host_rows = batch.engram_history is not None and (
        _host_pads_rows(batch) or _device_history_owns_rows(runner)
    )
    if host_rows:
        # Built on the host below instead of uploaded at the live request count.
        scheduled.engram_history = None
    folded = original(batch=scheduled, runner=view, rows=rows)
    folded.batch.out_cache_loc = folded.batch.out_cache_loc.to(loc.dtype)
    folded.batch.req_pool_indices = batch.req_pool_indices
    if host_rows:
        from sglang.srt.model_executor import encoder_swa_replay

        # The original's rows (each request's n - 1 tokens before its folded
        # start), on the host: the device history pads them to the bucket there.
        folded.batch.engram_history = encoder_swa_replay._engram_history(
            reqs=batch.reqs,
            starts=folded.batch.prefix_lens,
            runner=SimpleNamespace(model=runner.model, device=torch.device("cpu")),
        )
    elif folded.batch.engram_history is not None:
        folded.batch.engram_history = folded.batch.engram_history.to(
            runner.device, non_blocking=True
        )

    # keep_rows and row_floor stay where the fold built them (the host, with the
    # spec worker's host-staged input_ids): the metadata reads them on the host and
    # drop_tpu_dsv41_folded_rows builds its gather index from keep_rows there.
    return msgspec.structs.replace(
        folded,
        scheduled_row=folded.scheduled_row.to(runner.device, non_blocking=True),
    )


def skip_tpu_noop_pad(original, forward_batch, tensor, size, *, value=0):
    """AROUND ForwardBatch._pad_tensor_to_size: on the V4.1 TPU pool, return a
    tensor already at ``size`` as is. The original concatenates a zero-row
    tensor, and on TPU that no-op cat is a program per row count, compiled at
    serving time on the DP rank whose batch sets the padded size. No V4.1 path
    modifies these batch fields in place, so dropping the copy is safe there;
    other models keep the original."""
    from sglang_tpu.models.deepseek_v41.memory_pool import dsv41_pool_active

    if tensor.shape[0] == size and dsv41_pool_active():
        return tensor
    return original(forward_batch, tensor, size, value=value)


# SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER, per process: set by the block spec
# worker once it warmed the draft KV writer's row-index forms
# (TpuBlockSpecWorker._warmup_folded_drop_draft_kv); off otherwise.
_FOLDED_ROWS_IN_WRITER = False


def enable_folded_rows_in_writer() -> None:
    """The draft KV writer takes the folded-row index (hidden_states_row_index)
    from now on, in this process."""
    global _FOLDED_ROWS_IN_WRITER
    _FOLDED_ROWS_IN_WRITER = True


def drop_tpu_dsv41_folded_rows(original, *, logits_output, folded, tail_lens=None):
    """AROUND encoder_swa_replay.drop_folded_rows: keep the hidden's row count.

    Decoder-SWA tail rows (``tail_lens``, passed by cores with decoder replay)
    take the original path; the argument is only forwarded when given."""
    hidden = logits_output.hidden_states
    keep_rows = folded.keep_rows
    if (
        hidden is None
        or tail_lens is not None
        or logits_output.hidden_states_token_indices is not None
        or keep_rows.device.type != "cpu"
        or hidden.shape[0] < folded.num_rows
    ):
        if tail_lens is not None:
            return original(
                logits_output=logits_output, folded=folded, tail_lens=tail_lens
            )
        return original(logits_output=logits_output, folded=folded)
    rows = hidden.shape[0]
    # The tail repeats the last row: those rows are past the live tokens, whose
    # draft KV rows the spec workers send to slot 0.
    index = torch.full((rows,), rows - 1, dtype=torch.int64)
    index[: keep_rows.shape[0]] = keep_rows
    index = index.to(hidden.device, non_blocking=True)
    if _FOLDED_ROWS_IN_WRITER:
        # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: the draft KV writer (the only
        # reader of this hidden) gathers by the index as its first op; the hidden
        # stays the forward's own buffer.
        logits_output.hidden_states_row_index = index
    else:
        logits_output.hidden_states = hidden[index]
    # Core drops the same rows from last_hidden_states (aux hidden capture).
    # It may still be bucket-padded when the hidden was trimmed to the live
    # folded rows; the index only reads rows both hold.
    last = getattr(logits_output, "last_hidden_states", None)
    if last is not None and last.shape[0] >= rows:
        logits_output.last_hidden_states = last[index]


def derive_tpu_dsv41_pool_sizes(original, kvc, *, config):
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        derive_tpu_dsv41_pool_sizes as _impl,
    )

    return _impl(original, kvc, config=config)


def build_tpu_dsv41_allocator(original, kvc, **kwargs):
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        build_tpu_dsv41_allocator as _impl,
    )

    return _impl(original, kvc, **kwargs)


def init_tpu_dsv41_pool_configurator(original, configurator, kvc) -> None:
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        init_tpu_dsv41_pool_configurator as _impl,
    )

    _impl(original, configurator, kvc)


def get_tpu_dsv41_swa_fixed_bytes(original, configurator) -> float:
    from sglang_tpu.models.deepseek_v41.memory_pool import (
        get_tpu_dsv41_swa_fixed_bytes as _impl,
    )

    return _impl(original, configurator)


def select_tpu_dsv41_loader(result, load_config, model_config=None):
    from sglang.srt.model_loader.loader import RunaiModelStreamerLoader
    from sglang_tpu.ep_weight_shard import EPLocalRunaiModelStreamerLoader

    # The generic EP-local Run:AI hook may already have wrapped the stock loader.
    if (
        type(result) not in (RunaiModelStreamerLoader, EPLocalRunaiModelStreamerLoader)
        or model_config is None
        or load_config.draft_model_idx is not None
    ):
        return result
    from sglang_tpu.models.deepseek_v41.loader import (
        DSV41RunaiModelStreamerLoader,
        is_bundled_dspark_draft,
    )

    # Without Engram tables the generic EP-local loader does everything; a
    # bundled DSpark draft comes here to stream only its mtp.* tensors.
    if not (model_config.use_engram or is_bundled_dspark_draft(model_config)):
        return result

    return DSV41RunaiModelStreamerLoader(load_config)


def load_tpu_dsv41_engram_rows(original, embedding, param, loaded_weight):
    from sglang_tpu.models.deepseek_v41.engram_row_reader import load_local_rows

    return load_local_rows(original, embedding, param, loaded_weight)


_ORIGINAL_PLATFORM_GETATTR = None


@torch._dynamo.assume_constant_result
def _resolve_platform_fact(name: str):
    from sglang.srt.runtime_context import get_platform

    return _ORIGINAL_PLATFORM_GETATTR(get_platform(), name)


def trace_tpu_platform_fact(original, platform, name):
    """AROUND PlatformContext.__getattr__: facts are fixed per process, so
    Dynamo bakes them into the graph instead of tracing the override dict."""
    global _ORIGINAL_PLATFORM_GETATTR
    _ORIGINAL_PLATFORM_GETATTR = original
    return _resolve_platform_fact(name)


@torch._dynamo.assume_constant_result
def _resolve_env_default(name: str):
    from sglang.srt.environ import envs
    from sglang_tpu.envs import envs as tpu_envs

    # Class-level lookup: Envs instances refuse bare field access, and an
    # EnvField refuses bool(), so test membership explicitly.
    for owner in (type(envs), type(tpu_envs)):
        for cls in owner.__mro__:
            if name in vars(cls):
                default = vars(cls)[name].default
                return default() if callable(default) else default
    raise AttributeError(f"unknown env field {name}")


def trace_tpu_env_default(original, field):
    """AROUND EnvField._resolve_default: env defaults are fixed per process, so
    under Dynamo they are baked into the graph instead of tracing
    callable(default); eager reads take the original path."""
    if not torch.compiler.is_compiling():
        return original(field)
    return _resolve_env_default(field.name)


_FLAT_BF16_LOGGED: set = set()


def _log_flat_collapse_bf16(rows: int) -> None:
    """One engagement line per row count. Under torch.compile (Dynamo) a logger
    call breaks the graph, so skip only there; the direct tracer reports
    is_compiling() but runs Python and still logs (engram_glue.log_part)."""
    if torch.compiler.is_dynamo_compiling():
        return
    if rows not in _FLAT_BF16_LOGGED:
        _FLAT_BF16_LOGGED.add(rows)
        logger.info("[dsv41] site=mhc_flat_collapse_bf16 used=True rows=%d", rows)


def tpu_dsv41_hc_combine(original, x_flat, pre, hc, out_dtype):
    """y[m, h] = sum_k pre[m, k] * x_flat[m, k*H + h], accumulated in fp32."""
    if x_flat.is_cuda:
        return original(x_flat, pre, hc, out_dtype)
    from sglang_tpu.envs import envs

    m = x_flat.shape[0]
    if (
        hc == 4
        and x_flat.dtype == torch.bfloat16
        and envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.get()
    ):
        # Slices in the view reduce's order, (s0 + s2) + (s1 + s3): no relayout.
        d = x_flat.shape[1] // hc
        weights = pre.float()
        t = [
            weights[:, k : k + 1] * x_flat[:, k * d : (k + 1) * d].float()
            for k in range(4)
        ]
        if envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.get():
            # The view's rounding: torch_tpu forms its products in BF16.
            _log_flat_collapse_bf16(m)
            t = [p.to(torch.bfloat16).float() for p in t]
        return ((t[0] + t[2]) + (t[1] + t[3])).to(out_dtype)
    copies = x_flat.reshape(m, hc, -1).float()
    return (pre.float().unsqueeze(-1) * copies).sum(1).to(out_dtype)


_STREAM_MEAN_LOGGED: set = set()


def _log_stream_mean_flat(rows: int) -> None:
    """One engagement line per row count, skipped under Dynamo (as
    _log_flat_collapse_bf16)."""
    if torch.compiler.is_dynamo_compiling():
        return
    if rows not in _STREAM_MEAN_LOGGED:
        _STREAM_MEAN_LOGGED.add(rows)
        logger.info("[dsv41] site=mhc_stream_mean_flat used=True rows=%d", rows)


def tpu_dsv41_mhc_stream_mean(original, x, out=None):
    """AROUND mhc_stream_mean (DSpark capture, y = x.mean(dim=1)): under
    SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT, the mean of the four D-wide column
    slices of the flat view in XLA's stream-reduce order, (s0 + s2) + (s1 + s3)
    in FP32 (as MHC_FLAT_COLLAPSE): the view's reduce relayouts the residual."""
    from sglang_tpu.envs import envs

    if (
        x.is_cuda
        or x.dim() != 3
        or x.shape[1] != 4
        or x.dtype != torch.bfloat16
        or not envs.SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT.get()
    ):
        return original(x, out=out)
    m, hc, d = x.shape
    _log_stream_mean_flat(m)
    flat = x.flatten(1)
    s = [flat[:, k * d : (k + 1) * d].float() for k in range(hc)]
    y = (((s[0] + s[2]) + (s[1] + s[3])) / hc).to(x.dtype)
    return y if out is None else out.copy_(y)


def tpu_dsv41_prepare_shifted_mhc(result, model, is_nextn=False, weight_names=None):
    from sglang_tpu.models.deepseek_v41.engram_glue import prepare_gate_weights

    prepare_gate_weights(model)  # SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE
    if not is_nextn:
        from sglang_tpu.models.deepseek_v41.ops.mhc import prepare_shifted_mhc

        prepare_shifted_mhc(model.model.layers, weight_names=weight_names)


def tpu_dsv41_prepare_dspark_shifted_mhc(
    result, model, is_nextn=False, weight_names=None
):
    from sglang_tpu.models.deepseek_v41.engram_glue import prepare_gate_weights
    from sglang_tpu.models.deepseek_v41.ops.mhc import prepare_shifted_mhc

    prepare_gate_weights(model)  # SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE
    prepare_shifted_mhc(model.stages, draft=True, weight_names=weight_names)


def tpu_dsv41_refresh_shifted_mhc_after_direct_update(result, model, named_tensors):
    from sglang_tpu.models.deepseek_v41.engram_glue import refresh_gate_weights
    from sglang_tpu.models.deepseek_v41.ops.mhc import (
        refresh_shifted_mhc_after_direct_update,
    )

    refresh_shifted_mhc_after_direct_update(model, named_tensors)
    refresh_gate_weights(model)  # gate product buffers, if any


def tpu_dsv41_guard_shifted_mhc_custom_loader(
    original, updater, named_tensors, load_format=None
):
    if (
        load_format not in (None, "direct", "flattened_bucket")
        and load_format in updater.custom_weight_loaders
    ):
        from sglang_tpu.models.deepseek_v41.ops.mhc import packed_mhc_sublayers

        if next(packed_mhc_sublayers(updater.get_model()), None) is not None:
            return (
                False,
                "Custom weight loaders cannot refresh TPU shifted mHC weights.",
            )
        result = original(updater, named_tensors, load_format)
        from sglang_tpu.models.deepseek_v41.engram_glue import refresh_gate_weights

        # Gate product buffers are refused when a custom loader is configured
        # at load; refresh any that exist anyway.
        refresh_gate_weights(updater.get_model())
        return result
    return original(updater, named_tensors, load_format)


def tpu_dsv41_exclude_packed_mhc_from_weight_checks(original, checker):
    from sglang_tpu.models.deepseek_v41.engram_glue import GATE_WEIGHT
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    for name, tensor in original(checker):
        if name.rsplit(".", 1)[-1] not in (_PACKED, GATE_WEIGHT):
            yield name, tensor


def tpu_dsv41_refresh_shifted_mhc_after_weight_reset(result, checker, *args, **kwargs):
    from sglang_tpu.models.deepseek_v41.engram_glue import refresh_gate_weights
    from sglang_tpu.models.deepseek_v41.ops.mhc import (
        _refresh_packed_buffer,
        packed_mhc_sublayers,
    )

    for hc in packed_mhc_sublayers(checker._get_model()):
        _refresh_packed_buffer(hc)
    refresh_gate_weights(checker._get_model())


def tpu_dsv41_shifted_mhc(original, hc, y, residual, coefficients, next):
    """One dispatch on the mHC boundary seams: the G-B-lite boundary + next
    attention chain for small single-tile rows (opt-in), the shifted mHC kernel
    for its row range, else the original."""
    if next is not None and y.device.type == "tpu":
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.qa_chain_op import padded_rows, wide_rows

        rows = int(y.shape[0])
        if (
            rows <= tpu_envs.SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS.get()
            or padded_rows(rows) in wide_rows()
        ):
            from sglang_tpu.models.deepseek_v41.qa_chain_op import try_boundary_qa

            state = try_boundary_qa(hc, y, residual, coefficients, next)
            if state is not None:
                return state
        from sglang_tpu.models.deepseek_v41.ops.mhc import fused_target_boundary

        state = fused_target_boundary(hc, y, residual, coefficients, next)
        if state is not None:
            return state
    if next is None and getattr(
        getattr(hc, "norm", None), "_tpu_engram_seam_feeds", False
    ):
        # SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM: the next layer's Engram may take
        # this post into its seam call.
        from sglang_tpu.models.deepseek_v41.ops.mhc_engram_seam import note_post

        state = original(hc, y, residual, coefficients, next)
        note_post(hc, y, residual, coefficients, state)
        return state
    return original(hc, y, residual, coefficients, next)


def tpu_dsv41_shifted_draft_forward(
    original, model, input_ids, positions, forward_batch, input_embeds
):
    rows = input_ids if input_embeds is None else input_embeds
    if rows.device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.ops.mhc import can_run_draft

        if can_run_draft(model, rows, has_input_embeds=input_embeds is not None):
            from sglang_tpu.models.deepseek_v41.dspark import shifted_draft_forward

            return shifted_draft_forward(
                model, input_ids, positions, forward_batch, input_embeds
            )
    return original(model, input_ids, positions, forward_batch, input_embeds)


def _fused_engram_gate(x, kv, q_weight, k_weight, eps, clamp_value, weight):
    """The TP8 split gate, else the fused prefill gate, when its hooks are on and
    it admits this call; None otherwise (before the image-token mask)."""
    out = None
    if _ENGRAM_TP8_SPLIT[0]:
        from sglang_tpu.models.deepseek_v41 import engram_tp8_split

        # A kv of an eighth of the width is a TP8 split wkv's column slice.
        out = engram_tp8_split.gate(
            x, kv, q_weight, k_weight, eps, clamp_value, weight=weight
        )
    if out is None and _ENGRAM_PREFILL_GATE[0]:
        from sglang_tpu.models.deepseek_v41 import engram_prefill_gate

        if not engram_prefill_gate._DISABLED[0]:
            out = engram_prefill_gate.gate(x, kv, weight, eps, clamp_value)
    return out


def tpu_dsv41_engram_gate(
    original,
    x,
    kv,
    q_weight,
    k_weight,
    eps,
    clamp_value,
    input_ids=None,
    image_token_id=None,
):
    """engram_gate without torch.copysign (no TorchTPU kernel)."""
    if x.is_cuda:
        return original(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )
    from sglang_tpu.models.deepseek_v41.engram_host import signed_sqrt

    hc_mult, dim = x.shape[-2:]
    weight = None
    from sglang_tpu.models.deepseek_v41 import engram_glue

    if engram_glue.enabled():
        # The module's load-time gate product buffer (same f32 product).
        weight = engram_glue.gate_weight_for(q_weight, k_weight)
        engram_glue.log_part(
            "gate_product",
            weight is not None,
            "buffer" if weight is not None else "no_buffer",
        )
    if weight is None:
        weight = q_weight.float() * k_weight.float()
    if _ENGRAM_SEAM[0]:
        from sglang_tpu.models.deepseek_v41.ops.mhc_engram_seam import defer_gate

        # SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM: the gate runs in the next seam call.
        if defer_gate(x, kv, weight, eps, clamp_value, input_ids, image_token_id):
            return x
    out = _fused_engram_gate(x, kv, q_weight, k_weight, eps, clamp_value, weight)
    if out is not None:
        if input_ids is not None:
            out = torch.where((input_ids == image_token_id)[:, None, None], x, out)
        return out
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(signed_sqrt(dot, clamp_value))
    out = (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
    if input_ids is not None:
        out = torch.where((input_ids == image_token_id)[:, None, None], x, out)
    return out


_SPEC_CONTEXT_LOGGED = [False]


def tpu_dsv41_spec_context_headroom(original, worker, *args, **kwargs):
    """TpModelWorker.get_worker_info with max_req_len lowered by core's speculative
    headroom, so a request finishes ("length") before its next verify block can run
    past the V4.1 backend's page tables, which are sized from the model context.
    Other backends keep their limits."""
    info = original(worker, *args, **kwargs)
    from sglang.srt.mem_cache.allocation_sizing import (
        get_req_to_token_extra_context_len,
    )
    from sglang.srt.runtime_context import get_spec
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    if get_spec().speculative_algorithm is None or not isinstance(
        worker.model_runner.attn_backend, DSV41TPUAttnBackend
    ):
        return info
    # get_worker_info's tuple: [4] max_req_len, [5] max_req_input_len (= max_req_len - 5).
    headroom = get_req_to_token_extra_context_len()
    cap = int(worker.model_config.context_len) - 1 - headroom
    if info[4] <= cap:
        return info
    out = list(info)
    out[5] -= out[4] - cap
    out[4] = cap
    if not _SPEC_CONTEXT_LOGGED[0]:
        _SPEC_CONTEXT_LOGGED[0] = True
        logger.info(
            "[dsv41] max_req_len %d -> %d: speculative headroom %d tokens below the "
            "%d-token context, so the last verify step stays inside the page tables",
            info[4],
            cap,
            headroom,
            worker.model_config.context_len,
        )
    return tuple(out)


def tpu_dsv41_engram_worker_forward(original, worker, batch, *args, **kwargs):
    """AROUND TpModelWorker.forward_batch_generation: capture host Engram inputs."""
    runner = worker.model_runner
    if not runner.model_config.use_engram or runner.is_draft_worker:
        return original(worker, batch, *args, **kwargs)
    model = runner.model
    hasher = model.model.engram_hasher
    if hasher is None:
        return original(worker, batch, *args, **kwargs)
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang_tpu.models.deepseek_v41 import engram_host

    coordinator = engram_host.get_or_create_coordinator(model, hasher, runner.device)
    if coordinator is None or engram_host.device_history(hasher) is not None:
        # The device-owned history hashes on the device; nothing to capture.
        return original(worker, batch, *args, **kwargs)
    is_verify = bool(kwargs.get("is_verify", False))
    spec_active = (
        batch is not None
        and batch.spec_algorithm is not None
        and not batch.spec_algorithm.is_none()
    )
    is_dllm_fn = getattr(worker, "is_dllm", None)
    is_dllm = bool(is_dllm_fn()) if callable(is_dllm_fn) else False
    attn_backend = getattr(runner, "attn_backend", None)
    kv_pool = getattr(runner, "token_to_kv_pool", None)
    prepared = (
        None
        if is_verify
        else coordinator.prepare_if_supported(
            batch,
            parallel=get_parallel(),
            enable_encoder_swa_bounded_replay=bool(
                get_exec().features.enable_encoder_swa_bounded_replay
            ),
            folds_encoder_swa_replay=bool(
                getattr(attn_backend, "folds_encoder_swa_replay", False)
            ),
            has_request_window=getattr(kv_pool, "request_window", None) is not None,
            is_dllm=is_dllm,
        )
    )
    try:
        result = original(worker, batch, *args, **kwargs)
        if prepared is not None and not spec_active:
            requests, positions = prepared
            coordinator.remember(requests, positions, result)
        elif is_verify or spec_active:
            coordinator.pending = None
        else:
            coordinator.remember_fallback_if_applicable(batch, result)
        return result
    finally:
        coordinator.clear_step()


def tpu_dsv41_hasher_forward(original, hasher, input_ids, forward_batch):
    """AROUND EngramHasher.forward: in the TPU graph, the host-staged row ids."""
    if input_ids.device.type == "cpu":
        # The V4 compile policy hashing on the host (engram_host.host_hash_ids):
        # the metadata may still carry the previous forward's staged ids.
        return original(hasher, input_ids, forward_batch)
    from sglang_tpu.models.deepseek_v41.engram_host import staged_inputs

    local_ids, _ = staged_inputs(forward_batch)
    if local_ids is not None:
        return local_ids
    return original(hasher, input_ids, forward_batch)


def tpu_dsv41_engram_embed_init(original, embedding, *args, **kwargs):
    """AROUND EngramEmbedding.__init__: build host tables without the CUDA pin."""
    if torch.cuda.is_available():
        return original(embedding, *args, **kwargs)
    from sglang.srt.environ import envs

    if not (
        envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get()
        and envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.get() == "shared"
    ):
        raise ValueError(
            "DeepSeek-V4.1 Engram on TPU needs the shared host table: set "
            "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 and "
            "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared"
        )
    from sglang_tpu.models.deepseek_v41.engram_host import host_table_without_cuda

    with host_table_without_cuda():
        return original(embedding, *args, **kwargs)


def tpu_dsv41_engram_embed_forward(
    original, embedding, indices, forward_batch=None, **kwargs
):
    """AROUND EngramEmbedding.forward: dequantize the host-staged rows."""
    if indices.is_cuda or embedding.host_table is None:
        return original(embedding, indices, forward_batch, **kwargs)
    from sglang_tpu.models.deepseek_v41.engram_host import staged_inputs, staged_lookup

    # The core host-table lookup reads a raw host pointer from the device.
    _, staged = staged_inputs(forward_batch)
    if staged is None:
        raise RuntimeError(
            "DeepSeek-V4.1 Engram on TPU reads rows staged by the V4 compile "
            "policy; this forward did not stage them"
        )
    return staged_lookup(embedding, indices, staged)


def tpu_dsv41_dspark_attention(original, attn, positions, hidden_states, forward_batch):
    """AROUND DSparkAttention.forward: the draft on the CSA2 backend."""
    from sglang_tpu.models.deepseek_v41.dspark import (
        dspark_attention_forward,
        serves_dspark_draft,
    )

    if hidden_states.is_cuda or not serves_dspark_draft():
        return original(attn, positions, hidden_states, forward_batch)
    return dspark_attention_forward(attn, positions, hidden_states, forward_batch)


def tpu_dsv41_dspark_forward(original, model, input_ids, positions, *args, **kwargs):
    """AROUND DeepseekV4ForCausalLMDSpark.forward: add the greedy drafts."""
    from sglang_tpu.models.deepseek_v41.dspark import (
        dspark_forward,
        serves_dspark_draft,
    )

    if input_ids.is_cuda or not serves_dspark_draft():
        return original(model, input_ids, positions, *args, **kwargs)
    return dspark_forward(original, model, input_ids, positions, *args, **kwargs)


def tpu_dsv41_dspark_write_target_hidden_kv(original, model, **kwargs):
    """AROUND DeepseekV4ForCausalLMDSpark.write_target_hidden_kv: CSA2 SWA pages."""
    from sglang_tpu.models.deepseek_v41.dspark import write_target_hidden_kv

    if kwargs["main_hidden"].is_cuda:
        return original(model, **kwargs)
    return write_target_hidden_kv(model, **kwargs)


def tpu_dsv41_dspark_compute_base_logits(original, model, x):
    """AROUND DeepseekV4ForCausalLMDSpark.compute_base_logits: no gather of an
    unsharded head."""
    from sglang_tpu.models.deepseek_v41.dspark import tpu_compute_base_logits

    if x.is_cuda or model.lm_head is None or model.lm_head.tp_size != 1:
        return original(model, x)
    return tpu_compute_base_logits(model, x)


def tpu_dsv41_vocab_parallel_load_weights(original, model, weights, *args, **kwargs):
    """AROUND DeepseekV4ForCausalLM.load_weights: split a V4.1 target's LM head."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import (
        VocabParallelLMHead,
        shard_lm_head,
    )

    if isinstance(model.lm_head, VocabParallelLMHead):
        raise RuntimeError(
            "Cannot reload weights: the LM head is vocab-parallel and holds only "
            "this rank's vocab rows"
        )
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    result = original(model, weights, *args, **kwargs)
    is_nextn = kwargs.get("is_nextn", args[0] if args else False)
    if (
        torch.cuda.is_available()
        or is_nextn
        or model.config.model_type != "deepseek_v41"
    ):
        return result
    # The TP8 layout: the head arrives split over the full TP group.
    tp8 = dsv41_tp8_layout_enabled()
    split_on = tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.get()
    if tp8 and not split_on:
        # Fail closed: without the split the head stays 8-way sharded and core's
        # logits gather would hand every rank one vocab shard's logits.
        raise RuntimeError(
            "DeepSeek-V4.1 attention TP needs the vocab-parallel LM head: set "
            "SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD=1"
        )
    if split_on and not shard_lm_head(model) and tp8:
        raise RuntimeError(
            "DeepSeek-V4.1 attention TP needs the vocab-parallel LM head, and the "
            "head could not be split (see the 'LM head kept whole' log line)"
        )
    return result


def tpu_dsv41_vocab_parallel_lm_head(
    original, processor, hidden_states, lm_head, embedding_bias=None, *, out=None
):
    """AROUND LogitsProcessor._compute_lm_head_rows: score a split head.

    ``out`` is core's optional logits buffer; the split head returns its own tensor.
    """
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import (
        VocabParallelLMHead,
        vocab_parallel_logits,
    )

    if not isinstance(lm_head, VocabParallelLMHead):
        return original(processor, hidden_states, lm_head, embedding_bias, out=out)
    assert embedding_bias is None, "the vocab-parallel head has no bias"
    return vocab_parallel_logits(lm_head, hidden_states)


def tpu_dsv41_vocab_parallel_top1(original, processor, hidden_states, lm_head, top_k):
    """AROUND LogitsProcessor._get_distributed_top_k: a split head's top-1.

    Greedy target verify negotiates width 1 for the split FP8 head;
    the head reduces each row before its last all-to-all (vocab_parallel_top1).
    """
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import (
        VocabParallelLMHead,
        vocab_parallel_top1,
    )

    if not isinstance(lm_head, VocabParallelLMHead):
        return original(processor, hidden_states, lm_head, top_k)
    if top_k != 1:
        raise RuntimeError(f"the vocab-parallel head reduces to top-1, not {top_k}")
    if processor.logit_scale is not None or processor.final_logit_softcapping:
        raise RuntimeError(
            "The vocab-parallel top-1 head applies no logit scale or softcapping"
        )
    return vocab_parallel_top1(lm_head, hidden_states)


def tpu_dsv41_carry_mirrored_padding(original, forward_batch, *args, **kwargs):
    """AROUND ForwardBatch._pad_inputs_to_size: keep host_input_mirror records valid."""
    from sglang_tpu.compilation import host_input_mirror

    before = {
        name: getattr(forward_batch, name) for name in host_input_mirror.MIRRORED_FIELDS
    }
    result = original(forward_batch, *args, **kwargs)
    for name, old in before.items():
        host_input_mirror.carry_padding(forward_batch, name, old)
    return result


def tpu_dsv41_carry_mirror_to_loaded_batch(
    original, runner, forward_batch, *args, **kwargs
):
    """AROUND EagerRunner.load_batch: keep host_input_mirror records on the copy.
    A draft batch of SGLANG_TPU_DSV41_DRAFT_FB_MEMO gets its copy from the memo."""
    from sglang_tpu.compilation import host_input_mirror
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    loaded = draft_fb_memo.load_batch(original, runner, forward_batch, *args, **kwargs)
    host_input_mirror.carry_batch(forward_batch, loaded)
    return loaded


def tpu_dsv41_defer_engram_commit(
    original, manager, *, verify_ids_2d, req_pool_indices, commit_lens
):
    """AROUND NgramEmbeddingManager.update_after_verify: queue the host commit."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    hasher = manager.engram_hasher
    if hasher is None or verify_ids_2d.is_cuda:
        return original(
            manager,
            verify_ids_2d=verify_ids_2d,
            req_pool_indices=req_pool_indices,
            commit_lens=commit_lens,
        )
    engram_host.defer_engram_commit(
        hasher,
        verify_ids_2d=verify_ids_2d,
        req_pool_indices=req_pool_indices,
        commit_lens=commit_lens,
    )


def tpu_dsv41_flush_engram_before_prebuilt(original, manager, batch):
    """AROUND NgramEmbeddingManager._prepare_engram_history: a PD prebuilt batch
    writes history rows directly, so queued verify commits land first, and the
    device history mirror (if any) takes the written rows after."""
    from types import SimpleNamespace

    from sglang_tpu.models.deepseek_v41 import engram_host

    hasher = manager.engram_hasher
    prebuilt = batch.forward_mode.is_prebuilt()
    owner = engram_host.device_history(hasher)
    if owner is not None:
        # Core builds the rows on the history's device; on the host stand-in they
        # stay on the host and reach the device history at the bucket shape (an
        # extend's as its window rows, a prebuilt batch's as one row write).
        host = SimpleNamespace(engram_hasher=owner.host_rows_hasher)
        result = original(host, batch)
        if prebuilt:
            slots = [req.kv.req_pool_idx for req in batch.reqs]
            owner.write_rows(slots, owner.host_rows_hasher.history[slots])
        return result
    if prebuilt and engram_host.has_pending_engram_commits(hasher):
        engram_host.flush_engram_commits(hasher)
    result = original(manager, batch)
    if prebuilt:
        engram_host.refresh_history_mirror(hasher)
    return result


def prepare_tpu_dsv41_fused_ep(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: convert the eligible V4.1
    MoE layers' experts to the fused EP operands and set their
    ``dp_local_forward``."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.fused_ep_op import (
            prepare_model_for_dsv41_fused_ep,
        )

        prepare_model_for_dsv41_fused_ep(model)
    return result


def fused_ep_hook_specs():
    """The fused EP hook, only when SGLANG_TPU_DSV41_FUSED_EP=1. Otherwise nothing
    is registered and the default path is untouched."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.get():
        return []
    # Never raise here: load_plugins logs a plugin import error and drops all TPU
    # hooks. check_dsv41_fused_ep_env rejects a missing SGLANG_SHARED_EXPERT_TP1.
    specs = [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_fused_ep,
            HookType.AFTER,
        ),
    ]
    if tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.get():
        from sglang_tpu.models.deepseek_v41.expert_layout import place_expert_ids

        specs.append(
            (
                "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE."
                "_weight_loader_expert_ids",
                place_expert_ids,
                HookType.AROUND,
            )
        )
    return specs


def permute_tpu_dsv41_local_expert_routers(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: under the TP8 layout's expert
    placement, the placed layers' router columns in physical-slot order."""
    from sglang_tpu.models.deepseek_v41 import expert_layout

    expert_layout.permute_local_expert_routers(model)
    return result


def local_expert_layout_hook_specs():
    """The TP8 layout's static expert placement (SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE with
    SGLANG_TPU_DSV41_FUSED_EP_LAYOUT, fused EP off): the loader stores each
    rank's layout experts in slot order and the routers are permuted after."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41.expert_layout import (
        local_expert_placement,
        place_expert_ids,
    )

    if not local_expert_placement():
        return []
    return [
        (
            "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE."
            "_weight_loader_expert_ids",
            place_expert_ids,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            permute_tpu_dsv41_local_expert_routers,
            HookType.AFTER,
        ),
    ]


def prepare_tpu_dsv41_fused_oproj(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: requantize the eligible V4.1
    attention layers' wo_a for the fused output-projection kernel."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.output_projection import prepare_model

        prepare_model(model)
    return result


def tpu_dsv41_fused_oproj_wo_a(original, attn, o, **kwargs):
    from sglang_tpu.models.deepseek_v41.output_projection import project_wo_a

    return project_wo_a(original, attn, o, **kwargs)


def tpu_dsv41_fused_oproj_wo_b(original, attn, o, defer_all_reduce: bool = False):
    from sglang_tpu.models.deepseek_v41.output_projection import project_wo_b

    return project_wo_b(original, attn, o, defer_all_reduce)


def _engram_release_hook_specs():
    from sglang_tpu.models.deepseek_v41.engram_hbm import release_hook_specs

    return release_hook_specs()


def _layer_split_hook_specs():
    from sglang_tpu.models.deepseek_v41.layer_split import hook_specs

    return hook_specs()


def _embed_replicated_hook_specs():
    from sglang_tpu.models.deepseek_v41.embed_replicated import hook_specs

    return hook_specs()


def _l2_verify_mk_hook_specs():
    from sglang_tpu.models.deepseek_v41.l2_verify_mk import hook_specs

    return hook_specs()


def _sp_prefill_hook_specs():
    from sglang_tpu.envs import envs as tpu_envs

    # Flag off: the module is not even imported.
    if not tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.get():
        return []
    from sglang_tpu.models.deepseek_v41.sp_prefill import hook_specs

    return hook_specs()


def _l2_draft_mk_hook_specs():
    from sglang_tpu.models.deepseek_v41.l2_draft_mk import hook_specs

    return hook_specs()



def fused_oproj_hook_specs():
    """The fused output projection, only when SGLANG_TPU_DSV41_FUSED_OPROJ=1 (target)
    or SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ=1 (DSpark draft, prepared at load and
    routed by dspark_attention_forward). Otherwise nothing is registered."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    target = tpu_envs.SGLANG_TPU_DSV41_FUSED_OPROJ.get()
    if not target and not tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ.get():
        return []
    prepare = (
        "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
        prepare_tpu_dsv41_fused_oproj,
        HookType.AFTER,
    )
    if not target:
        return [prepare]
    mqa = "sglang.srt.models.deepseek_v4.MQALayer"
    return [
        prepare,
        (f"{mqa}._project_wo_a", tpu_dsv41_fused_oproj_wo_a, HookType.AROUND),
        (f"{mqa}._project_wo_b", tpu_dsv41_fused_oproj_wo_b, HookType.AROUND),
    ]


def prepare_tpu_dsv41_tp8_wo_a(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: requantize the TP8 layout's
    wo_a to FP8 (SGLANG_TPU_DSV41_TP8_WO_A_FP8)."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.tp8_wo_a import prepare_model

        prepare_model(model)
    return result


def tpu_dsv41_tp8_wo_a(original, attn, o, **kwargs):
    from sglang_tpu.models.deepseek_v41.tp8_wo_a import project_wo_a

    return project_wo_a(original, attn, o, **kwargs)


def _draft_default_paths_hook_specs():
    from sglang_tpu.models.deepseek_v41.draft_default_paths import hook_specs

    return hook_specs()


def _draft_router_check_hook_specs():
    from sglang_tpu.models.deepseek_v41.draft_router_check import hook_specs

    return hook_specs()


def drop_tpu_dsv41_generic_rope(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: free the target's generic RoPE
    wrappers (SGLANG_TPU_DSV41_DROP_GENERIC_ROPE)."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.generic_rope import drop_generic_rope

        drop_generic_rope(model)
    return result


def generic_rope_hook_specs():
    """The generic RoPE release, only when SGLANG_TPU_DSV41_DROP_GENERIC_ROPE=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41.generic_rope import enabled

    if not enabled():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            drop_tpu_dsv41_generic_rope,
            HookType.AFTER,
        )
    ]


def tp8_wo_a_hook_specs():
    """The TP8 FP8 wo_a, only when SGLANG_TPU_DSV41_TP8_WO_A_FP8=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_TP8_WO_A_FP8.get():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_tp8_wo_a,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4.MQALayer._project_wo_a",
            tpu_dsv41_tp8_wo_a,
            HookType.AROUND,
        ),
    ]


# SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT, read once when the hooks are built (plain list:
# the gate hook's check is a Python constant under the tracers).
_ENGRAM_TP8_SPLIT = [False]


def prepare_tpu_dsv41_engram_tp8_split(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: give the TP8 layout's Engram wkv
    projections their per-block column slices and build the split gate op."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.engram_tp8_split import prepare_model

        prepare_model(model)
    return result


def engram_tp8_split_hook_specs():
    """The TP8 layout's Engram wkv split, only with SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT.get():
        return []
    _ENGRAM_TP8_SPLIT[0] = True
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_engram_tp8_split,
            HookType.AFTER,
        ),
    ]


def prepare_tpu_dsv41_dspark_main_proj_tp8(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: column-shard DSpark
    stage-0 main_proj across the TP8 layout and build its gather op."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.dspark_main_proj_tp8 import prepare_model

        prepare_model(model)
    return result


def dspark_main_proj_tp8_hook_specs():
    """The TP8 layout's DSpark main_proj split, only with
    SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8.get():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_dspark_main_proj_tp8,
            HookType.AFTER,
        ),
    ]


# SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE, read once when the hooks are built.
_ENGRAM_PREFILL_GATE = [False]


def prepare_tpu_dsv41_engram_prefill_gate(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: build the fused prefill gate
    op for the model's Engram constants."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.engram_prefill_gate import prepare_model

        prepare_model(model)
    return result


def engram_prefill_gate_hook_specs():
    """The fused Engram prefill gate, only with SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE.get():
        return []
    _ENGRAM_PREFILL_GATE[0] = True
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_engram_prefill_gate,
            HookType.AFTER,
        ),
    ]


def prepare_tpu_dsv41_engram_columns(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: give the eligible Engram
    wkv projections their per-chip column slices."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.engram_columns import prepare_model

        prepare_model(model)
    return result


def prepare_tpu_dsv41_qb_rope_pair(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: the qb_rope chip-pair op and
    the target layers' pair ids."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.qb_rope_pair import prepare_model

        prepare_model(model)
    return result


def qb_rope_pair_hook_specs():
    """The qb_rope chip-pair split, only with SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.get():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_qb_rope_pair,
            HookType.AFTER,
        ),
    ]


def prepare_tpu_dsv41_qb_rope_head(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights, after the qb_rope pair
    prepare: the target layers' wq_b resident-head copies."""
    if target_device.type == "tpu":
        from sglang_tpu.models.deepseek_v41.qb_rope_head import prepare_model

        prepare_model(model)
    return result


def qb_rope_head_hook_specs():
    """The qb_rope resident head, only with SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD=1;
    listed after ``qb_rope_pair_hook_specs`` (it reads the pair ids)."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.get():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_qb_rope_head,
            HookType.AFTER,
        ),
    ]


def engram_columns_hook_specs():
    """The chip-pair Engram wkv split, only with
    SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL.get():
        return []
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare_tpu_dsv41_engram_columns,
            HookType.AFTER,
        ),
    ]


def dspark_markov_shard_hook_specs():
    """The vocab-split Markov drafts, only with SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD=1."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD.get():
        return []
    from sglang_tpu.models.deepseek_v41.markov_shard import (
        tpu_dsv41_dspark_prepare_markov_after_load,
        tpu_dsv41_dspark_refresh_markov_after_direct_update,
    )

    return [
        (
            "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark."
            "post_load_weights",
            tpu_dsv41_dspark_prepare_markov_after_load,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.model_runner_components.weight_updater."
            "_model_load_weights_direct",
            tpu_dsv41_dspark_refresh_markov_after_direct_update,
            HookType.AFTER,
        ),
    ]


def bake_small_constants_hook_specs():
    """SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS: the weights-loaded mark and the
    refusals of the writes that bypass the online-update check."""
    from sglang_tpu.models.deepseek_v41 import bake_small_constants

    return bake_small_constants.hook_specs()


def exact_post_hook_specs():
    """The exact mHC post, only with SGLANG_TPU_DSV41_MHC_EXACT_POST."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MHC_EXACT_POST.get():
        return []
    from sglang_tpu.models.deepseek_v41.ops.mhc_exact_post import (
        register_after_load,
        tpu_dsv41_mhc_exact_post,
    )

    models = (
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM",
        "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark",
    )
    return [
        *(
            (f"{m}.post_load_weights", register_after_load, HookType.AFTER)
            for m in models
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.post",
            tpu_dsv41_mhc_exact_post,
            HookType.AROUND,
        ),
    ]


# Set by engram_seam_hook_specs when SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM is on.
_ENGRAM_SEAM = [False]


def engram_seam_hook_specs():
    """The Engram-aware mHC seam, only with SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM.get():
        return []
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam

    _ENGRAM_SEAM[0] = True
    return mhc_engram_seam.hook_specs()


def hicache_hook_specs():
    """The host KV tier's draft plan, only with SGLANG_TPU_DSV41_HICACHE."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_HICACHE.get():
        return []
    from sglang_tpu.models.deepseek_v41 import hicache

    return hicache.hook_specs()


def engram_hbm_hook_specs():
    """The HBM Engram layers, only with SGLANG_TPU_DSV41_ENGRAM_HBM other than "off"."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get() == "off":
        return []
    from sglang_tpu.models.deepseek_v41.engram_hbm import (
        tpu_dsv41_prepare_engram_hbm_after_load,
    )

    return [
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.load_weights",
            tpu_dsv41_prepare_engram_hbm_after_load,
            HookType.AFTER,
        ),
    ]


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    # Declares the ForwardBatch fields the Engram hooks read.
    from sglang_tpu.models.deepseek_v41 import engram_host  # noqa: F401
    from sglang_tpu.models.deepseek_v41 import attention_tp, decoder_replay_sync

    kvc = "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator"
    cfg = "sglang.srt.model_executor.pool_configurator.DSV4PoolConfigurator"
    dspark = "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark"
    ngram = (
        "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager"
        ".NgramEmbeddingManager"
    )
    return [
        (f"{kvc}._build_dsv4_kv_pool", build_tpu_dsv41_kv_pool, HookType.AROUND),
        (
            f"{cfg}._get_bytes_per_swa_token",
            get_tpu_dsv41_bytes_per_swa_token,
            HookType.AROUND,
        ),
        (
            f"{cfg}._get_bytes_per_full_token",
            get_tpu_dsv41_bytes_per_full_token,
            HookType.AROUND,
        ),
        (
            f"{cfg}._get_swa_fixed_bytes",
            get_tpu_dsv41_swa_fixed_bytes,
            HookType.AROUND,
        ),
        (f"{cfg}.__init__", init_tpu_dsv41_pool_configurator, HookType.AROUND),
        (f"{kvc}._derive_pool_sizes", derive_tpu_dsv41_pool_sizes, HookType.AROUND),
        (
            f"{kvc}._build_token_to_kv_pool_allocator",
            build_tpu_dsv41_allocator,
            HookType.AROUND,
        ),
        (
            "sglang.srt.arg_groups.deepseek_v4_hook.validate_deepseek_v41_features",
            allow_tpu_dsv41_encoder_replay,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.encoder_swa_replay._fold_batch",
            fold_tpu_dsv41_encoder_replay,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.encoder_swa_replay.drop_folded_rows",
            drop_tpu_dsv41_folded_rows,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch."
            "_pad_tensor_to_size",
            skip_tpu_noop_pad,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_loader.loader.get_model_loader",
            select_tpu_dsv41_loader,
            HookType.AFTER,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding._load_rows",
            load_tpu_dsv41_engram_rows,
            HookType.AROUND,
        ),
        (
            "sglang.srt.runtime_context.PlatformContext.__getattr__",
            trace_tpu_platform_fact,
            HookType.AROUND,
        ),
        (
            "sglang.srt.environ.EnvField._resolve_default",
            trace_tpu_env_default,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.layernorm.mhc.mhc_combine",
            tpu_dsv41_hc_combine,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.layernorm.mhc.mhc_stream_mean",
            tpu_dsv41_mhc_stream_mean,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.engram_gate",
            tpu_dsv41_engram_gate,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights",
            tpu_dsv41_prepare_shifted_mhc,
            HookType.AFTER,
        ),
        (
            f"{dspark}.post_load_weights",
            tpu_dsv41_prepare_dspark_shifted_mhc,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.model_runner_components.weight_updater._model_load_weights_direct",
            tpu_dsv41_refresh_shifted_mhc_after_direct_update,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater.update_weights_from_tensor",
            tpu_dsv41_guard_shifted_mhc_custom_loader,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.weight_checker.WeightChecker._model_state",
            tpu_dsv41_exclude_packed_mhc_from_weight_checks,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
            tpu_dsv41_refresh_shifted_mhc_after_weight_reset,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc._post_fusion",
            tpu_dsv41_shifted_mhc,
            HookType.AROUND,
        ),
        (
            f"{dspark}._forward_impl",
            tpu_dsv41_shifted_draft_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
            tpu_dsv41_engram_worker_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.tp_worker.TpModelWorker.get_worker_info",
            tpu_dsv41_spec_context_headroom,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramHasher.forward",
            tpu_dsv41_hasher_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding.__init__",
            tpu_dsv41_engram_embed_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.EngramEmbedding.forward",
            tpu_dsv41_engram_embed_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_dspark.DSparkAttention.forward",
            tpu_dsv41_dspark_attention,
            HookType.AROUND,
        ),
        (
            f"{dspark}.forward",
            tpu_dsv41_dspark_forward,
            HookType.AROUND,
        ),
        (
            f"{dspark}.write_target_hidden_kv",
            tpu_dsv41_dspark_write_target_hidden_kv,
            HookType.AROUND,
        ),
        (
            f"{dspark}.compute_base_logits",
            tpu_dsv41_dspark_compute_base_logits,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.load_weights",
            tpu_dsv41_vocab_parallel_load_weights,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head_rows",
            tpu_dsv41_vocab_parallel_lm_head,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.logits_processor.LogitsProcessor._get_distributed_top_k",
            tpu_dsv41_vocab_parallel_top1,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch._pad_inputs_to_size",
            tpu_dsv41_carry_mirrored_padding,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
            tpu_dsv41_carry_mirror_to_loaded_batch,
            HookType.AROUND,
        ),
        (
            f"{ngram}.update_after_verify",
            tpu_dsv41_defer_engram_commit,
            HookType.AROUND,
        ),
        (
            f"{ngram}._prepare_engram_history",
            tpu_dsv41_flush_engram_before_prebuilt,
            HookType.AROUND,
        ),
        *decoder_replay_sync.hook_specs(),
        *fused_oproj_hook_specs(),
        *tp8_wo_a_hook_specs(),
        *_draft_default_paths_hook_specs(),
        *_draft_router_check_hook_specs(),
        *generic_rope_hook_specs(),
        *_engram_release_hook_specs(),
        *_layer_split_hook_specs(),
        *engram_columns_hook_specs(),
        *engram_tp8_split_hook_specs(),
        *dspark_main_proj_tp8_hook_specs(),
        *engram_prefill_gate_hook_specs(),
        *qb_rope_pair_hook_specs(),
        *qb_rope_head_hook_specs(),
        *dspark_markov_shard_hook_specs(),
        *engram_hbm_hook_specs(),
        *hicache_hook_specs(),
        *exact_post_hook_specs(),
        *engram_seam_hook_specs(),
        *bake_small_constants_hook_specs(),
        *attention_tp.hook_specs(),
        *fused_ep_hook_specs(),
        *local_expert_layout_hook_specs(),
        *_embed_replicated_hook_specs(),
        # After the TP8 FP8 wo_a requantization: its prepare copies that wo_a.
        *_sp_prefill_hook_specs(),
        # Last: AFTER hooks run in registration order, and its prepare copies
        # weights (router bias, sink rows, scales) that the hooks above rewrite
        # after postprocess_weights (the expert-layout router permutation).
        *_l2_verify_mk_hook_specs(),
        *_l2_draft_mk_hook_specs(),
    ]
