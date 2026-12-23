# SPDX-License-Identifier: Apache-2.0
"""HookRegistry entries (``sglang.srt.plugins`` entry point). TPU worker initialization hooks.

Every hook is tracked debt and carries a header: Why / How (hook type and
target) / Upstream PR or issue / Remove when. A REPLACE on a method longer than
~30 lines means "write the seam instead".
"""

from __future__ import annotations

import logging

from sglang.srt.arg_groups.choices import add_attention_backend_choices
from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs
from sglang_tpu.hooks.all_gather_via_all_reduce import (
    gather_and_crop_vocab,
    gather_attn_tp_logits,
    wrap_logits_gatherer,
)
from sglang_tpu.hooks.attn_residual import register_attn_residual_ops
from sglang_tpu.hooks.attn_tp import device_supports_input_scattered
from sglang_tpu.hooks.attn_work_cap import hook_specs as attn_work_cap_hooks
from sglang_tpu.hooks.chunk_grid import hook_specs as chunk_grid_hooks
from sglang_tpu.hooks.compile_boundaries import hook_specs as compile_boundary_hooks
from sglang_tpu.hooks.compiled_op_fast_call import (
    hook_specs as compiled_op_fast_call_hooks,
)
from sglang_tpu.hooks.config_probe_cache import hook_specs as config_probe_cache_hooks
from sglang_tpu.hooks.cpu_pinning import bind_rank_cpu_set, pin_scheduler_main_thread
from sglang_tpu.hooks.dflash_draft_tokens import hook_specs as dflash_draft_tokens_hooks
from sglang_tpu.hooks.dflash_mla import (
    dflash_mla_head_dims,
    select_dflash_mla_attention,
)
from sglang_tpu.hooks.dp_prompt_backlog import hook_specs as dp_prompt_backlog_hooks
from sglang_tpu.hooks.dp_sync_shm import hook_specs as dp_sync_shm_hooks
from sglang_tpu.hooks.draft_kv_pool import (
    attach_unified_draft_kv_pool,
    bind_unified_swa_draft_host_pool,
    build_unified_hicache_draft_plan,
    derive_unified_draft_pool_sizes,
    draft_cell_size_per_token,
    draft_mha_pool_class,
    price_unified_hicache_draft_bytes,
)
from sglang_tpu.hooks.dsa_kv_pool import size_tpu_dsa_kv_pool
from sglang_tpu.hooks.dsv4 import hook_specs as dsv4_hooks
from sglang_tpu.hooks.dsv4 import (
    register_tpu_dsv4_resolution_hooks,
)
from sglang_tpu.hooks.early_admit import hook_specs as early_admit_hooks
from sglang_tpu.hooks.early_send_load_back import (
    hook_specs as early_send_load_back_hooks,
)
from sglang_tpu.hooks.early_send_loaded_prefix import (
    hook_specs as early_send_loaded_prefix_hooks,
)
from sglang_tpu.hooks.encoder import (
    bootstrap_encoder_worker,
    encode_indices_within_patch_budget,
    install_encoder_vision_compile,
    reject_encoder_dp,
)
from sglang_tpu.hooks.experimental_spec import hook_specs
from sglang_tpu.hooks.expert_location import hook_specs as expert_location_hooks
from sglang_tpu.hooks.extend_fill_slice import hook_specs as extend_fill_slice_hooks
from sglang_tpu.hooks.fp4_kv_exact import hook_specs as fp4_kv_exact_hooks
from sglang_tpu.hooks.glm5_next_vision import (
    attach_glm5_next_nextn_multimodal_forward,
    attach_glm5_next_vision_runner,
    compile_glm5_next_decoder_only,
    defer_host_staged_mm_feature_move,
    encode_glm5_next_vision_on_host,
    encode_with_glm5_next_vision_runner,
    forward_glm5_next_multimodal,
)
from sglang_tpu.hooks.glm_flash_megakernel import route_glm_flash_megakernel
from sglang_tpu.hooks.hicache_swa_metrics import hook_specs as hicache_swa_metrics_hooks
from sglang_tpu.hooks.host_padding import hook_specs as host_padding_hooks
from sglang_tpu.hooks.hyperconnection import eager_gated_residual
from sglang_tpu.hooks.ingress_shm import hook_specs as ingress_shm_hooks
from sglang_tpu.hooks.k3_megakernel import (
    attach_k3_megakernel,
    k3_megakernel_forward,
    load_k3_non_layer_weights,
    prepare_k3_capture_kernels,
    skip_k3_decoder_layers,
    skip_k31_indexer_load_check,
)
from sglang_tpu.hooks.kda_weights import (
    bind_glm5_next_kda_weights,
    rehome_kimi_k3_kda_weights,
)
from sglang_tpu.hooks.kimi_k3_latent_up import kimi_k3_latent_up_tail_add3
from sglang_tpu.hooks.kimi_k3_vision import (
    attach_k3_vision_runner,
    bind_k3_vision_runner,
    encode_with_k3_vision_runner,
    pass_through_projected_features,
)
from sglang_tpu.hooks.lean_batch_copy import hook_specs as lean_batch_copy_hooks
from sglang_tpu.hooks.lean_forward_isolation import (
    hook_specs as lean_forward_isolation_hooks,
)
from sglang_tpu.hooks.logprob_grid import hook_specs as logprob_grid_hooks
from sglang_tpu.hooks.metrics_offloop import hook_specs as metrics_offloop_hooks
from sglang_tpu.hooks.mhc import (
    hc_ffn_post_pre,
    hc_post,
    hc_pre,
    register_mhc_ops,
    wire_hc_ffn_post_pre,
)
from sglang_tpu.hooks.mlp_sync_cache import hook_specs as mlp_sync_cache_hooks
from sglang_tpu.hooks.mlp_sync_pyints import hook_specs as mlp_sync_pyints_hooks
from sglang_tpu.hooks.moe_fused_ep import hook_specs as moe_fused_ep_hooks
from sglang_tpu.hooks.moe_topk import (
    biased_grouped_topk,
    biased_topk,
    register_router_topk,
)
from sglang_tpu.hooks.mtp_fusion_proj import shard_nextn_eh_proj
from sglang_tpu.hooks.padded_logits_sampling import (
    hook_specs as padded_logits_sampling_hooks,
)
from sglang_tpu.hooks.pdi_by_live import hook_specs as pdi_by_live_hooks
from sglang_tpu.hooks.pipeline_parallel import check_pipeline_parallel_compat
from sglang_tpu.hooks.pp_buffered_kv_budget import reserve_pp_buffered_handoff
from sglang_tpu.hooks.pp_output_copy import (
    copy_outputs_at_launch,
    send_copied_outputs,
    send_copied_prefill_outputs,
)
from sglang_tpu.hooks.profiler_options import (
    init_tpu_profile_options,
    start_tpu_profile_with_options,
    stash_profiler_kwargs,
)
from sglang_tpu.hooks.qsa_dense import hook_specs as qsa_dense_hooks
from sglang_tpu.hooks.qwen3_5 import hook_specs as qwen3_5_hooks
from sglang_tpu.hooks.qwen3_moe_qk_norm_rope import (
    hook_specs as qwen3_moe_qk_norm_rope_hooks,
)
from sglang_tpu.hooks.qwen4_ngram_shift import hook_specs as qwen4_ngram_shift_hooks
from sglang_tpu.hooks.qwen4_ple_batch import hook_specs as qwen4_ple_batch_hooks
from sglang_tpu.hooks.raiden_trace_request_ids import (
    hook_specs as raiden_trace_request_ids_hooks,
)
from sglang_tpu.hooks.replay_chunk_fit import hook_specs as replay_chunk_fit_hooks
from sglang_tpu.hooks.routed_experts_capture import (
    device_cache_on_every_rank,
    skip_readback_without_host_cache,
)
from sglang_tpu.hooks.row_select import concat_rows as concat_merged_rows
from sglang_tpu.hooks.row_select import select_rows as select_kept_rows
from sglang_tpu.hooks.skip_dead_dp_uploads import (
    hook_specs as skip_dead_dp_uploads_hooks,
)
from sglang_tpu.hooks.spec_tp_sync import broadcast_undeferred, sampler_sync_undeferred
from sglang_tpu.hooks.spec_worker import consult_in_tree_platform_worker
from sglang_tpu.hooks.spf_age_guard import hook_specs as spf_age_guard_hooks
from sglang_tpu.hooks.srpt_prefill import hook_specs as srpt_prefill_hooks
from sglang_tpu.hooks.step_span_batch_stats import append_batch_stats_to_step_span
from sglang_tpu.hooks.step_span_request_ids import append_request_ids_to_step_span
from sglang_tpu.hooks.swa_miss_metrics import hook_specs as swa_miss_metrics_hooks
from sglang_tpu.hooks.twolevel_allreduce import all_reduce as twolevel_all_reduce
from sglang_tpu.hooks.twolevel_allreduce import (
    merged_moe_all_reduce as twolevel_merged_moe_all_reduce,
)
from sglang_tpu.hooks.twolevel_allreduce import (
    row_parallel_linear_forward as twolevel_row_parallel_linear_forward,
)
from sglang_tpu.hooks.verify_scalar_cache import (
    hook_specs as verify_scalar_cache_hooks,
)
from sglang_tpu.kv_pool_host import register_unified_hicache_strategy
from sglang_tpu.models.deepseek_v41.hooks import hook_specs as dsv41_hooks
from sglang_tpu.models.deepseek_v41.parallel_prompt_encode import (
    hook_specs as dsv41_parallel_prompt_encode_hooks,
)
from sglang_tpu.models.inkling2_small.hooks import (
    inkling2_attn_backend,
    inkling2_swa_kv_pool,
)
from sglang_tpu.rl.fp8_reload import hook_specs as fp8_reload_hooks
from sglang_tpu.rl.gpt_oss_bf16_ep import hook_specs as gpt_oss_bf16_ep_hooks
from sglang_tpu.rust_tree_core import hook_specs as rust_tree_core_hooks
from sglang_tpu.rust_tree_core import register_rust_tpu_tree_cores

logger = logging.getLogger(__name__)


def _select_tpu_ep_local_runai_loader(result, load_config, model_config=None):
    # The model-loader module is heavy; keep it out of plugin startup.
    from sglang_tpu.ep_weight_shard import select_tpu_ep_local_runai_loader

    return select_tpu_ep_local_runai_loader(result, load_config, model_config)


# (target, hook, hook_type) triples.

HOOKS: list[tuple] = [
    (
        "sglang.srt.state_capturer.base.BaseTopkCapturer.__init__",
        device_cache_on_every_rank,
        HookType.BEFORE,
    ),
    (
        "sglang.srt.state_capturer.routed_experts.RoutedExpertsCapturer.on_forward_end",
        skip_readback_without_host_cache,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.attention.attention_registry.attn_backend_wrapper",
        inkling2_attn_backend,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_swa_kv_pool",
        inkling2_swa_kv_pool,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.hyperconnection.GatedResidual.__init__",
        eager_gated_residual,
        HookType.AFTER,
    ),
    (
        "sglang.srt.utils.process.set_gpu_proc_affinity",
        bind_rank_cpu_set,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler.Scheduler.run_event_loop",
        pin_scheduler_main_thread,
        HookType.BEFORE,
    ),
    (
        "sglang.srt.disaggregation.encoder.server.MMEncoder.__init__",
        bootstrap_encoder_worker,
        HookType.BEFORE,
    ),
    (
        "sglang.srt.disaggregation.encoder.server.MMEncoder.__init__",
        install_encoder_vision_compile,
        HookType.AFTER,
    ),
    (
        "sglang.srt.disaggregation.encoder.server.MMEncoder.encode_indices",
        encode_indices_within_patch_budget,
        HookType.AROUND,
    ),
    (
        "sglang.srt.disaggregation.encoder.runtime.launch_dp_runtime",
        reject_encoder_dp,
        HookType.BEFORE,
    ),
    (
        "sglang.srt.arg_groups.validation_hook.check_pipeline_parallel_compat",
        check_pipeline_parallel_compat,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler.Scheduler._pp_launch_batch",
        copy_outputs_at_launch,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler.Scheduler._pp_send_output_to_next_stage",
        send_copied_outputs,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler.Scheduler._pp_pd_send_deferred_output",
        send_copied_prefill_outputs,
        HookType.AROUND,
    ),
    (
        "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.get_platform_worker_cls",
        consult_in_tree_platform_worker,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.deepseek_nextn.DeepseekModelNextN.__init__",
        shard_nextn_eh_proj,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm4_moe_nextn.Glm4MoeModelNextN.__init__",
        shard_nextn_eh_proj,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm4_moe_lite_nextn.Glm4MoeLiteModelNextN.__init__",
        shard_nextn_eh_proj,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearModel.__init__",
        register_attn_residual_ops,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3.make_pp_layers",
        skip_k3_decoder_layers,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.load_weights",
        load_k3_non_layer_weights,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.load_weights",
        load_k3_non_layer_weights,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.post_load_weights",
        attach_k3_megakernel,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM._check_dsa_indexer_loaded",
        skip_k31_indexer_load_check,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearModel.forward",
        k3_megakernel_forward,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.set_dspark_layers_to_capture",
        prepare_k3_capture_kernels,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3_vl.MoonViT3dEncoder.__init__",
        attach_k3_vision_runner,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration.__init__",
        bind_k3_vision_runner,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3_vl.KimiK3VisionTower._forward_eager",
        encode_with_k3_vision_runner,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3_vl.KimiK3MultiModalProjector.forward",
        pass_through_projected_features,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.__init__",
        register_mhc_ops,
        HookType.AFTER,
    ),
    (
        "sglang.srt.layers.layer_boundary.residual.mhc.MHCState.__init__",
        wire_hc_ffn_post_pre,
        HookType.BEFORE,
    ),
    (
        "sglang.srt.layers.layer_boundary.adapters.attention."
        "_device_supports_input_scattered",
        device_supports_input_scattered,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextVisionModel.__init__",
        attach_glm5_next_vision_runner,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextVisionModel.forward",
        encode_with_glm5_next_vision_runner,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.__init__",
        compile_glm5_next_decoder_only,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.forward",
        forward_glm5_next_multimodal,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.get_image_feature",
        encode_glm5_next_vision_on_host,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.get_video_feature",
        encode_glm5_next_vision_on_host,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.mm_schedule._can_skip_pre_embed_feature_move",
        defer_host_staged_mm_feature_move,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.load_weights",
        bind_glm5_next_kda_weights,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm5_next_nextn.Glm5NextForConditionalGenerationNextN.__init__",
        attach_glm5_next_nextn_multimodal_forward,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.post_load_weights",
        rehome_kimi_k3_kda_weights,
        HookType.AFTER,
    ),
    (
        "sglang_tpu.graph_runner.tpu_graph_runner.TpuGraphRunner.__init__",
        route_glm_flash_megakernel,
        HookType.AFTER,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer._hc_pre",
        hc_pre,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.hc_ffn_post_pre",
        hc_ffn_post_pre,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.hc_post",
        hc_post,
        HookType.AROUND,
    ),
    (
        "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
        twolevel_all_reduce,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.logits_processor.LogitsProcessor.__init__",
        wrap_logits_gatherer,
        HookType.AFTER,
    ),
    (
        "sglang.srt.layers.logits_processor.LogitsProcessor._gather_attn_tp_logits",
        gather_attn_tp_logits,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.dspark.gather_and_crop_vocab",
        gather_and_crop_vocab,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3.merged_moe_all_reduce",
        twolevel_merged_moe_all_reduce,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.kimi_k3._add3",
        kimi_k3_latent_up_tail_add3,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.linear.RowParallelLinear.forward",
        twolevel_row_parallel_linear_forward,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.moe.topk.TopK.__init__",
        register_router_topk,
        HookType.AFTER,
    ),
    (
        "sglang.srt.layers.moe.topk.biased_topk_impl",
        biased_topk,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.moe.topk.biased_grouped_topk_impl",
        biased_grouped_topk,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._tpu_mha_pool_class",
        draft_mha_pool_class,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._profile_available_bytes",
        reserve_pp_buffered_handoff,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._derive_pool_sizes",
        derive_unified_draft_pool_sizes,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_token_to_kv_pool_allocator",
        attach_unified_draft_kv_pool,
        HookType.AROUND,
    ),
    (
        "sglang.srt.speculative.base_spec_worker.BaseSpecWorker._build_hicache_draft_plan",
        build_unified_hicache_draft_plan,
        HookType.AROUND,
    ),
    (
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.build_swa_draft_pools",
        bind_unified_swa_draft_host_pool,
        HookType.AFTER,
    ),
    (
        "sglang.srt.mem_cache.hicache_auto_size._draft_bytes",
        price_unified_hicache_draft_bytes,
        HookType.AROUND,
    ),
    (
        "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator.__init__",
        size_tpu_dsa_kv_pool,
        HookType.AFTER,
    ),
    (
        "sglang.srt.speculative.dflash_utils.dflash_draft_cell_size_per_token",
        draft_cell_size_per_token,
        HookType.AROUND,
    ),
    (
        "sglang.srt.models.dflash.DFlashDecoderLayer.__init__",
        select_dflash_mla_attention,
        HookType.AROUND,
    ),
    (
        "sglang.srt.configs.model_config.ModelConfig._derive_model_shapes",
        dflash_mla_head_dims,
        HookType.AFTER,
    ),
    (
        "sglang.srt.speculative.spec_tp_sync.SpecTpSync.sync",
        broadcast_undeferred,
        HookType.AROUND,
    ),
    (
        "sglang.srt.layers.sampler.Sampler._sync_token_ids_across_tp",
        sampler_sync_undeferred,
        HookType.AROUND,
    ),
    (
        "sglang.srt.model_loader.loader.get_model_loader",
        _select_tpu_ep_local_runai_loader,
        HookType.AFTER,
    ),
    (
        "sglang.srt.managers.row_select.select_rows",
        select_kept_rows,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.row_select.concat_rows",
        concat_merged_rows,
        HookType.AROUND,
    ),
    (
        "sglang.srt.observability.profile_utils.build_step_span_name",
        append_request_ids_to_step_span,
        HookType.AFTER,
    ),
    (
        "sglang.srt.managers.scheduler_components.profiler_manager.SchedulerProfilerManager._profile",
        stash_profiler_kwargs,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler_components.profiler_manager.SchedulerProfilerManager._init_profile",
        init_tpu_profile_options,
        HookType.AROUND,
    ),
    (
        "sglang.srt.managers.scheduler_components.profiler_manager.SchedulerProfilerManager._start_profile",
        start_tpu_profile_with_options,
        HookType.AROUND,
    ),
    (
        "sglang.srt.observability.profile_utils.build_step_span_name",
        append_batch_stats_to_step_span,
        HookType.AFTER,
    ),
]

HOOKS.extend(dsv4_hooks())

# Cheaper ScheduleBatch.copy snapshot (opt-in SGLANG_TPU_LEAN_BATCH_COPY). Registered
# before every other ScheduleBatch.copy hook (host_padding, dsv41 decoder fields: AFTER),
# so it wraps the bare upstream copy and their callbacks still run on its result.
HOOKS.extend(lean_batch_copy_hooks())
HOOKS.extend(host_padding_hooks())
# prepare_for_extend input ids as one slice of the fill (only with
# SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE).
HOOKS.extend(extend_fill_slice_hooks())

HOOKS.extend(qsa_dense_hooks())

HOOKS.extend(fp4_kv_exact_hooks())

HOOKS.extend(qwen4_ngram_shift_hooks())

HOOKS.extend(qwen4_ple_batch_hooks())

HOOKS.extend(hicache_swa_metrics_hooks())

HOOKS.extend(early_send_load_back_hooks())

HOOKS.extend(early_send_loaded_prefix_hooks())

HOOKS.extend(swa_miss_metrics_hooks())

HOOKS.extend(metrics_offloop_hooks())

HOOKS.extend(hook_specs())

HOOKS.extend(padded_logits_sampling_hooks())

HOOKS.extend(logprob_grid_hooks())

HOOKS.extend(replay_chunk_fit_hooks())
# Chunk cuts on SGLANG_TPU_CHUNK_GRID instead of the page (no hooks when unset).
HOOKS.extend(chunk_grid_hooks())
# DP routing by pending uncached prompt tokens (pass-through unless
# SGLANG_TPU_DP_PROMPT_BACKLOG_MARGIN > 0).
HOOKS.extend(dp_prompt_backlog_hooks())
# DSV4.1 chat prompts: parallel prompt encode (only with
# SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE).
HOOKS.extend(dsv41_parallel_prompt_encode_hooks())
# Prefill attention-work cap while any DP rank decodes, and shortest-prefill-first
# (pass-through unless SGLANG_DP_ATTN_WORK_CAP > 0 / SGLANG_PREFILL_SPF=1).
HOOKS.extend(attn_work_cap_hooks())
# Shortest-remaining-first prefill (pass-through unless SGLANG_TPU_SRPT_PREFILL):
# outer to attn_work_cap on the SPF chunk limit, so it replaces the hold-back
# hooks above.
HOOKS.extend(srpt_prefill_hooks())
# SPF age promotion (pass-through unless SGLANG_TPU_SPF_AGE_GUARD_S > 0 and SRPT off).
HOOKS.extend(spf_age_guard_hooks())
HOOKS.extend(pdi_by_live_hooks())
# Shared-memory DP MLP-sync exchange (pass-through unless SGLANG_TPU_DP_SYNC_SHM).
HOOKS.extend(dp_sync_shm_hooks())
# Scheduler ingress: control-broadcast handshake via shm + one-poll idle drain check
# (pass-through unless SGLANG_TPU_INGRESS_SHM).
HOOKS.extend(ingress_shm_hooks())
# Spec verify MLP-sync prep without redundant uploads (only with
# SGLANG_TPU_NATIVE_MLP_SYNC_CACHE).
HOOKS.extend(mlp_sync_cache_hooks())
# The same verify count scalar without attention DP (only with
# SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE).
HOOKS.extend(verify_scalar_cache_hooks())
# DSV4.1 spec forwards: skip the same-value DP-count uploads of prepare_mlp_sync_batch
# (only with SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS).
HOOKS.extend(skip_dead_dp_uploads_hooks())
# compiled_op serving-call fast path (only with SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL).
HOOKS.extend(compiled_op_fast_call_hooks())
# hybrid_arch.mambaish_config cached per model config (only with SGLANG_TPU_MAMBAISH_CONFIG_CACHE).
HOOKS.extend(config_probe_cache_hooks())

HOOKS.extend(fp8_reload_hooks())


HOOKS.extend(raiden_trace_request_ids_hooks())

if envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get():
    # Imported only with the mode on: the package registers its Pallas kernels at import.
    from sglang_tpu.rl.true_on_policy.hooks import hook_specs as true_on_policy_hooks

    HOOKS.extend(true_on_policy_hooks())

# After dsv4_hooks: the V4.1 pool hooks must be the outer wrapper.
HOOKS.extend(dsv41_hooks())
# MLP-sync rows on Python ints (only with SGLANG_TPU_DSV41_MLP_SYNC_PYINTS). After
# dsv41_hooks: it wraps decoder_replay_sync's AFTER hook on all_gather and sets
# that hook's field itself.
HOOKS.extend(mlp_sync_pyints_hooks())
# DSV4.1 Rust TreeCore on the host (pass-through unless
# SGLANG_TPU_DSV41_RUST_TREE_CORE).
HOOKS.extend(rust_tree_core_hooks())
# Cheaper Scheduler._forward_isolation (opt-in SGLANG_TPU_LEAN_FORWARD_ISOLATION).
HOOKS.extend(lean_forward_isolation_hooks())
# Early admission: prime the next prefill pass's radix walks in the result
# wait (opt-in SGLANG_TPU_EARLY_ADMIT_PREMATCH, needs the held matches).
HOOKS.extend(early_admit_hooks())

HOOKS.extend(moe_fused_ep_hooks())

HOOKS.extend(expert_location_hooks())

HOOKS.extend(qwen3_5_hooks())
HOOKS.extend(gpt_oss_bf16_ep_hooks())

HOOKS.extend(compile_boundary_hooks())

HOOKS.extend(qwen3_moe_qk_norm_rope_hooks())

HOOKS.extend(dflash_draft_tokens_hooks())

_registered = False


def register() -> None:
    # One entry point (tpu_oot_hooks) serves both TPU identities; the guard keeps a
    # repeated call in one process a no-op.
    global _registered
    if _registered:
        return
    _registered = True

    if not HOOKS:
        logger.debug("sglang_tpu: no hooks registered.")
        return

    from sglang.srt.platforms import current_platform

    # Every host installs the plugin, so the entry points also run off TPU.
    if not current_platform.is_tpu():
        return

    # Register the tokenizer adapter before tokenizer and worker processor loading.
    from sglang_tpu.models.muse_spark_hf_processor import (
        register_muse_spark_processor,
    )

    register_muse_spark_processor()
    # Before the launcher parses --attention-backend; the backend itself is
    # registered with the worker's init_backend.
    add_attention_backend_choices(["flywheel"])
    register_tpu_dsv4_resolution_hooks()
    register_unified_hicache_strategy()
    register_rust_tpu_tree_cores()

    from sglang.srt.plugins.hook_registry import HookRegistry

    for target, hook, hook_type in HOOKS:
        HookRegistry.register(target, hook, hook_type)
    logger.info("sglang_tpu: registered %d hook(s).", len(HOOKS))
