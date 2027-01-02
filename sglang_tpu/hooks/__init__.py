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
from sglang_tpu.hooks.cpu_pinning import bind_rank_cpu_set, pin_scheduler_main_thread
from sglang_tpu.hooks.dflash_mla import (
    dflash_mla_head_dims,
    select_dflash_mla_attention,
)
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
from sglang_tpu.hooks.hicache_dma_ordering import (
    hook_specs as hicache_dma_ordering_hooks,
)
from sglang_tpu.hooks.hicache_lookahead_load_back import (
    hook_specs as hicache_lookahead_load_back_hooks,
)
from sglang_tpu.hooks.hicache_swa_metrics import hook_specs as hicache_swa_metrics_hooks
from sglang_tpu.hooks.host_padding import hook_specs as host_padding_hooks
from sglang_tpu.hooks.hyperconnection import eager_gated_residual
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
from sglang_tpu.hooks.logprob_grid import hook_specs as logprob_grid_hooks
from sglang_tpu.hooks.mhc import (
    hc_ffn_post_pre,
    hc_post,
    hc_pre,
    register_mhc_ops,
    wire_hc_ffn_post_pre,
)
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
from sglang_tpu.hooks.pipeline_parallel import check_pipeline_parallel_compat
from sglang_tpu.hooks.pp_buffered_kv_budget import reserve_pp_buffered_handoff
from sglang_tpu.hooks.pp_buffered_pacing import hook_specs as pp_buffered_pacing_hooks
from sglang_tpu.hooks.pp_output_copy import (
    copy_outputs_at_launch,
    send_copied_outputs,
    send_copied_prefill_outputs,
)
from sglang_tpu.hooks.pp_prefill_skip_future_map import (
    hook_specs as pp_prefill_skip_future_map_hooks,
)
from sglang_tpu.hooks.profiler_options import (
    init_tpu_profile_options,
    start_tpu_profile_with_options,
    stash_profiler_kwargs,
)
from sglang_tpu.hooks.qsa_dense import hook_specs as qsa_dense_hooks
from sglang_tpu.hooks.qwen3_5 import hook_specs as qwen3_5_hooks
from sglang_tpu.hooks.qwen4_ngram_shift import hook_specs as qwen4_ngram_shift_hooks
from sglang_tpu.hooks.qwen4_ple_batch import hook_specs as qwen4_ple_batch_hooks
from sglang_tpu.hooks.raiden_batch_drain import hook_specs as raiden_batch_drain_hooks
from sglang_tpu.hooks.raiden_trace_request_ids import (
    hook_specs as raiden_trace_request_ids_hooks,
)
from sglang_tpu.hooks.routed_experts_capture import (
    device_cache_on_every_rank,
    skip_readback_without_host_cache,
)
from sglang_tpu.hooks.row_select import concat_rows as concat_merged_rows
from sglang_tpu.hooks.row_select import select_rows as select_kept_rows
from sglang_tpu.hooks.session_defer_chunk_checkpoint import (
    hook_specs as session_defer_chunk_checkpoint_hooks,
)
from sglang_tpu.hooks.spec_tp_sync import broadcast_undeferred, sampler_sync_undeferred
from sglang_tpu.hooks.spec_worker import consult_in_tree_platform_worker
from sglang_tpu.hooks.step_span_request_ids import append_request_ids_to_step_span
from sglang_tpu.hooks.swa_host_stale_demotion import (
    hook_specs as swa_host_stale_demotion_hooks,
)
from sglang_tpu.hooks.swa_miss_metrics import hook_specs as swa_miss_metrics_hooks
from sglang_tpu.hooks.twolevel_allreduce import all_reduce as twolevel_all_reduce
from sglang_tpu.hooks.twolevel_allreduce import (
    merged_moe_all_reduce as twolevel_merged_moe_all_reduce,
)
from sglang_tpu.hooks.twolevel_allreduce import (
    row_parallel_linear_forward as twolevel_row_parallel_linear_forward,
)
from sglang_tpu.kv_pool_host import register_unified_hicache_strategy
from sglang_tpu.models.deepseek_v41.hooks import hook_specs as dsv41_hooks
from sglang_tpu.models.inkling2_small.hooks import (
    inkling2_attn_backend,
    inkling2_swa_kv_pool,
)
from sglang_tpu.rl.fp8_reload import hook_specs as fp8_reload_hooks
from sglang_tpu.rl.gpt_oss_bf16_ep import hook_specs as gpt_oss_bf16_ep_hooks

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
]

HOOKS.extend(dsv4_hooks())

HOOKS.extend(host_padding_hooks())

HOOKS.extend(qsa_dense_hooks())

HOOKS.extend(fp4_kv_exact_hooks())

HOOKS.extend(qwen4_ngram_shift_hooks())

HOOKS.extend(qwen4_ple_batch_hooks())

HOOKS.extend(hicache_swa_metrics_hooks())

# Before hicache_dma_ordering_hooks: lookahead must queue H2D inside
# get_new_batch_prefill before hicache_dma_ordering flushes deferred D2H.
HOOKS.extend(hicache_lookahead_load_back_hooks())

HOOKS.extend(hicache_dma_ordering_hooks())

HOOKS.extend(early_send_load_back_hooks())

HOOKS.extend(early_send_loaded_prefix_hooks())

HOOKS.extend(swa_miss_metrics_hooks())
HOOKS.extend(swa_host_stale_demotion_hooks())

HOOKS.extend(hook_specs())

HOOKS.extend(padded_logits_sampling_hooks())

HOOKS.extend(logprob_grid_hooks())

HOOKS.extend(fp8_reload_hooks())


HOOKS.extend(raiden_batch_drain_hooks())
HOOKS.extend(raiden_trace_request_ids_hooks())
HOOKS.extend(pp_buffered_pacing_hooks())
HOOKS.extend(pp_prefill_skip_future_map_hooks())
HOOKS.extend(session_defer_chunk_checkpoint_hooks())

if envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get():
    # Imported only with the mode on: the package registers its Pallas kernels at import.
    from sglang_tpu.rl.true_on_policy.hooks import hook_specs as true_on_policy_hooks

    HOOKS.extend(true_on_policy_hooks())

# After dsv4_hooks: the V4.1 pool hooks must be the outer wrapper.
HOOKS.extend(dsv41_hooks())

HOOKS.extend(moe_fused_ep_hooks())

HOOKS.extend(expert_location_hooks())

HOOKS.extend(qwen3_5_hooks())
HOOKS.extend(gpt_oss_bf16_ep_hooks())

_registered = False


def _chain_around(inner_hook, outer_hook):
    """Compose two HookType.AROUND hooks so ``outer_hook`` wraps ``inner_hook``."""

    def _composed(original_fn, *args, **kwargs):
        def _call_inner(*inner_args, **inner_kwargs):
            return inner_hook(original_fn, *inner_args, **inner_kwargs)

        return outer_hook(_call_inner, *args, **kwargs)

    inner_name = getattr(inner_hook, "__name__", repr(inner_hook))
    outer_name = getattr(outer_hook, "__name__", repr(outer_hook))
    _composed.__name__ = f"{outer_name}_around_{inner_name}"
    return _composed


def _compose_around_hooks(
    hooks: list[tuple[str, object, HookType]],
) -> list[tuple[str, object, HookType]]:
    """Collapse adjacent same-target AROUND hooks into one ordered wrapper
    (first registered = innermost, last registered = outermost).

    Only merges AROUND hooks that are consecutive for a given target (with no
    intervening BEFORE/AFTER/REPLACE hook on that same target), preserving
    exact registration order while avoiding duplicate-AROUND registration
    warnings in ``HookRegistry``.
    """
    composed: list[tuple[str, object, HookType]] = []
    last_idx_for_target: dict[str, int] = {}
    for target, hook, hook_type in hooks:
        if hook_type == HookType.AROUND and target in last_idx_for_target:
            prev_idx = last_idx_for_target[target]
            _, prev_hook, prev_type = composed[prev_idx]
            if prev_type == HookType.AROUND:
                composed[prev_idx] = (
                    target,
                    _chain_around(prev_hook, hook),
                    HookType.AROUND,
                )
                continue
        last_idx_for_target[target] = len(composed)
        composed.append((target, hook, hook_type))
    return composed


def _collect_runtime_hooks() -> list[tuple[str, object, HookType]]:
    """Assemble and compose all enabled TPU hooks in deterministic order.

    ``decode_stall_profiler`` is appended last so its AROUND timers always wrap
    OUTSIDE functional hooks (such as ``decode_admission_pacing`` and
    ``raiden_batch_drain``), timing pacing overhead and remaining active even
    when an inner hook short-circuits.
    """
    hooks: list[tuple[str, object, HookType]] = []
    # Before HOOKS (specifically hicache_lookahead_load_back's AFTER hook on
    # Scheduler._should_defer_prefill): Strategy Z's AROUND wrapper short-
    # circuits native PDI without invoking original_fn, so lookahead's AFTER
    # wrapper must sit outside it to trigger ON_DEFER_TICK H2D lookahead during
    # Strategy Z decode-debt windows and fastpath-defer unready loads when debt
    # expires.
    if (
        envs.SGLANG_TPU_SINGLEHOST_P90_SHADOW.get()
        or envs.SGLANG_TPU_SINGLEHOST_ISO_T_HI_MS.get() > 0.0
        or envs.SGLANG_TPU_SINGLEHOST_STRATZ_DUTY_U.get() > 0.0
        or envs.SGLANG_TPU_SINGLEHOST_DEFER_H2D_DURING_DECODE.get()
    ) and not envs.SGLANG_TPU_SINGLEHOST_KILL_SWITCH.get():
        from sglang_tpu.hooks.singlehost_p90_pacing import (
            hook_specs as singlehost_p90_pacing_hooks,
        )

        hooks.extend(singlehost_p90_pacing_hooks())

    hooks.extend(HOOKS)
    if (
        envs.SGLANG_TPU_DECODE_MAX_ADMIT_PER_STEP.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC.get() > 0
        or envs.SGLANG_TPU_DECODE_PREALLOC_WARM_FIRST.get()
        or envs.SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_PREALLOC_PER_STEP.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_HEAVY_PREALLOC_PER_STEP.get() > 0
        or envs.SGLANG_TPU_DECODE_MAX_PREALLOC_HBM_RATIO.get() > 0.0
        or envs.SGLANG_TPU_DECODE_PREALLOC_MAX_FULL_USAGE.get() > 0.0
        or envs.SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS.get() > 0
        or envs.SGLANG_TPU_DECODE_STAGGER_PREALLOC.get()
        or envs.SGLANG_TPU_DECODE_DEFER_PREALLOC.get()
    ):
        from sglang_tpu.hooks.decode_admission_pacing import (
            hook_specs as decode_admission_pacing_hooks,
        )

        hooks.extend(decode_admission_pacing_hooks())

    if envs.SGLANG_TPU_PREFILL_EARLY_STREAM_HEADERS.get():
        from sglang_tpu.hooks.prefill_streaming_headers import (
            hook_specs as prefill_streaming_headers_hooks,
        )

        hooks.extend(prefill_streaming_headers_hooks())

    if envs.SGLANG_TPU_PREFILL_HOL_BYPASS_MAX_SKIPS.get() > 0:
        from sglang_tpu.hooks.prefill_hol_bypass import (
            hook_specs as prefill_hol_bypass_hooks,
        )

        hooks.extend(prefill_hol_bypass_hooks())

    if envs.SGLANG_TPU_PP_EARLY_TRANSFER_POLL.get():
        from sglang_tpu.hooks.pp_early_transfer_poll import (
            hook_specs as pp_early_transfer_poll_hooks,
        )

        hooks.extend(pp_early_transfer_poll_hooks())

    if envs.SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL.get():
        from sglang_tpu.hooks.hybrid_pd_decode import (
            hook_specs as hybrid_pd_decode_hooks,
        )

        hooks.extend(hybrid_pd_decode_hooks())

    if envs.SGLANG_TPU_DECODE_STALL_LOG_MS.get() > 0:
        from sglang_tpu.hooks.decode_stall_profiler import (
            hook_specs as decode_stall_profiler_hooks,
        )

        hooks.extend(decode_stall_profiler_hooks())

    if envs.SGLANG_TPU_FAST_RADIX_MATCH.get():
        from sglang_tpu.hooks.fast_radix_match import (
            hook_specs as fast_radix_match_hooks,
        )

        hooks.extend(fast_radix_match_hooks())

    if envs.SGLANG_TPU_FAST_ALLOC_EXTEND.get():
        from sglang_tpu.hooks.fast_alloc_extend import (
            hook_specs as fast_alloc_extend_hooks,
        )

        hooks.extend(fast_alloc_extend_hooks())

    if envs.SGLANG_TPU_SINGLEHOST_PREFILL_TIMING_LOG.get():
        from sglang_tpu.hooks.singlehost_prefill_profiler import (
            hook_specs as singlehost_prefill_profiler_hooks,
        )

        hooks.extend(singlehost_prefill_profiler_hooks())

    return _compose_around_hooks(hooks)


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

    from sglang.srt.plugins.hook_registry import HookRegistry

    hooks = _collect_runtime_hooks()
    for target, hook, hook_type in hooks:
        HookRegistry.register(target, hook, hook_type)
    logger.info("sglang_tpu: registered %d hook(s).", len(hooks))
