# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 megakernel programs (``--speculative-algorithm K3_PROGRAM``).

allow_k3_program_spec
  Why: core rejects every speculative algorithm for Kimi-K3 on TPU (no KDA
       target-verify path); K3_PROGRAM verifies DSpark drafts inside the decode
       program and never runs sglang's KDA verify.
  How: AROUND sglang.srt.arg_groups.kimi_k3_hook.apply_kimi_k3_spec_backend_defaults
       returns without the check under K3_PROGRAM; any other algorithm keeps it.
  Upstream PR or issue: <to be filed> (a platform seam for which speculative
       algorithms a hybrid model supports).
  Remove when: that seam exists.

attach_k3_program
  Why: the program owns the decoder weights (pre-sharded, read at load) and
       must be resident before sglang sizes the KV pools from free HBM; the
       model has no seam for a whole-model replacement.
  How: AFTER KimiK3LinearForCausalLM.post_load_weights builds both programs
       and loads their weights (sglang_program). The decoder layers are never
       built: hooks/k3_megakernel's weight ownership covers K3_PROGRAM
       (skip_k3_decoder_layers, load_k3_non_layer_weights).
  Upstream PR or issue: <to be filed> (a model-level seam to replace a decoder
       stack's layers and forward).
  Remove when: that seam exists.

size_k3_program_pools
  Why: DefaultPoolConfigurator sizes the full-attention pool from the MLA
       latent's bytes per token on every rank (about 27.6 KB for Kimi-K3.1);
       the unified pools and the DSA index-key pools hold a rank's share of
       each logical block (1259 bytes a token in bf16), so sized from free
       memory the pool would come out about 22 times too small.
  How: AFTER DefaultPoolConfigurator.__init__ sets the cell size from
       K3UnifiedKVPool.bytes_per_token under K3_PROGRAM (the state slots are
       costed through K3StatePool.cache_bytes_per_request), and refuses a
       model without Kimi-K3.1's DSA indexer.
  Upstream PR or issue: sgl-project/sglang-torchtpu#1072 (the configurator
       asking the platform pool for its bytes per token).
  Remove when: that lands.

k3_program_no_spec_state_reserve
  Why: with a speculative algorithm the KV cache configurator reserves, ahead
       of the KV pool, sglang's intermediate SSM state for each capped running
       request times the draft tokens (its own KDA target-verify scratch);
       K3_PROGRAM verifies inside the decode program and never allocates it.
       On hardware the reserve took ~5 GB a rank on colocated engines at
       AgentX concurrency 8.
  How: AROUND sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator
       ._handle_max_mamba_cache sizes the state pool as without speculation
       under K3_PROGRAM (the configurator's spec_algorithm reads NONE for the
       call).
  Upstream PR or issue: <to be filed> (a speculative worker's say in the
       state scratch it needs).
  Remove when: that seam exists.

k3_program_pool_class
  Why: KVCacheConfigurator resolves every KV pool kind up front and requires a
       platform's class to subclass the kind's in-tree pool; under K3_PROGRAM
       the TPU platform's MLA (and DSA) class is K3UnifiedKVPool, the unified
       pools that stand in for an MLA pool without being one (subclassing it
       would switch on isinstance-gated MLA paths elsewhere).
  How: AROUND sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator
       ._resolve_kv_pool_class returns K3UnifiedKVPool unchecked when the
       platform names it for the kind under K3_PROGRAM (as the configurator
       took the platform's class before the check existed); every other
       class, kind and algorithm goes through the check.
  Upstream PR or issue: <to be filed> (a platform's say in which pool stands
       in for a kind).
  Remove when: that seam exists.

reject_unsupported_k3_requests
  Why: the programs return tokens only and keep each request's next input on
       the device, so a request asking for logprobs, hidden states or
       structured output cannot be served; raised inside the step it would
       stop the scheduler.
  How: AROUND sglang.srt.managers.scheduler.Scheduler._add_request_to_queue
       finishes such a request with an abort (an error to its client) under
       K3_PROGRAM before it is queued, as the scheduler does for requests
       DFlash cannot serve.
  Upstream PR or issue: <to be filed> (a speculative algorithm's request
       validation seam).
  Remove when: that seam exists.

k3_program_prefill_wait
  Why: a colocated engine's prefill batch stops every decoding request while
       it runs, and that time lands in those requests' inter-token latency.
       Holding a new prefill while requests decode trades the waiting
       request's time to first token for the decoding requests' inter-token
       latency.
  How: AROUND sglang.srt.managers.scheduler.Scheduler._should_defer_prefill
       defers a new prefill while requests decode for up to W =
       SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS scheduler rounds in a row
       (rounds, not seconds: every TP rank must take the same branch); the
       round after, the scheduler's own check decides, and the count starts
       again. The rounds the wait defers do not count down
       --prefill-decode-interval: once a prefill batch has armed its N rounds,
       a prefill that waits while requests keep decoding is held for up to
       (W + 1) * (N + 1) - 1 rounds; it runs as soon as nothing decodes.
  Upstream PR or issue: <to be filed> (a scheduling policy seam for
       prefill/decode priority).
  Remove when: that seam exists.

skip_k3_program_backends, skip_k3_program_graphs
  Why: the program runs the whole model, so sglang's forward never runs, but
       the model runner still builds the KDA/MLA attention backends over the
       unified pools (which are not TpuMambaPool or MLA token pools) and
       captures graphs whose warmup runs that forward.
  How: AROUND sglang.srt.model_executor.model_runner.ModelRunner
       .init_attention_backends and .init_cuda_graphs return without building
       under K3_PROGRAM, leaving no backends or graph runners (the compile
       policy stays the runner's no-op one).
  Upstream PR or issue: <to be filed> (a model-runner seam for a worker that
       owns the forward).
  Remove when: that seam exists.
"""

from __future__ import annotations

from typing import Any


def k3_program_selected(server_args: Any) -> bool:
    from sglang.srt.arg_groups.overrides import resolving_view

    algorithm = resolving_view(server_args).speculative_algorithm
    return str(algorithm or "").upper() == "K3_PROGRAM"


def allow_k3_program_spec(original, server_args: Any, *args, **kwargs) -> None:
    """AROUND apply_kimi_k3_spec_backend_defaults."""
    if k3_program_selected(server_args):
        return None
    return original(server_args, *args, **kwargs)


def k3_program_active() -> bool:
    """Whether this server runs K3_PROGRAM (from the runtime context; no
    published configuration, as before server arguments resolve: no)."""
    from sglang.srt.runtime_context import get_context, get_spec

    if not get_context().is_config_namespace_published("spec"):
        return False
    return str(get_spec().speculative_algorithm or "").upper() == "K3_PROGRAM"


def attach_k3_program(result: None, causal_lm: Any, *args, **kwargs) -> None:
    """AFTER KimiK3LinearForCausalLM.post_load_weights."""
    if not k3_program_active():
        return
    from sglang_tpu.k3_programs.sglang_program import build_from_server

    causal_lm.model._k3_program = build_from_server()
    causal_lm.model._derived_weight_cache_error = (
        "Online weight updates are not supported with K3_PROGRAM: the program "
        "reads pre-sharded weights at load time. Restart the server to change "
        "weights."
    )


def size_k3_program_pools(result: None, configurator, kvc, *args, **kwargs) -> None:
    """AFTER DefaultPoolConfigurator.__init__."""
    if not k3_program_active():
        return result
    from sglang.srt.runtime_context import get_model
    from sglang_tpu.k3_programs.sglang_pools import K3UnifiedKVPool, is_k31

    if not is_k31(getattr(getattr(kvc, "model_config", None), "hf_config", None)):
        raise ValueError("--speculative-algorithm K3_PROGRAM serves Kimi-K3.1")
    configurator._cell_size = K3UnifiedKVPool.bytes_per_token(
        get_model().kv_cache_dtype
    )
    return result


def k3_program_pool_class(original, configurator: Any, *args, **kwargs) -> type:
    """AROUND KVCacheConfigurator._resolve_kv_pool_class."""
    if k3_program_active():
        from sglang.srt.mem_cache import kv_cache_configurator
        from sglang_tpu.k3_programs.sglang_pools import K3UnifiedKVPool

        platform = kv_cache_configurator.current_platform
        if platform.get_kv_pool_cls(kind=kwargs.get("kind")) is K3UnifiedKVPool:
            return K3UnifiedKVPool
    return original(configurator, *args, **kwargs)


def k3_program_unsupported(req: Any) -> str | None:
    """Why K3_PROGRAM cannot serve ``req``, or None."""
    if getattr(req, "return_logprob", False):
        return "logprobs"
    if getattr(req, "return_hidden_states", False):
        return "hidden states"
    params = getattr(req, "sampling_params", None)
    if params is not None and any(
        getattr(params, name, None)
        for name in ("json_schema", "regex", "ebnf", "structural_tag")
    ):
        return "structured output"
    return None


def reject_unsupported_k3_requests(
    original, scheduler: Any, req: Any, *args, **kwargs
) -> None:
    """AROUND Scheduler._add_request_to_queue."""
    if k3_program_active() and getattr(req, "finished_reason", None) is None:
        reason = k3_program_unsupported(req)
        if reason is not None:
            req.set_finish_with_abort(
                f"--speculative-algorithm K3_PROGRAM serves without {reason}"
            )
    return original(scheduler, req, *args, **kwargs)


def k3_program_no_spec_state_reserve(original, configurator: Any, *args, **kwargs):
    """AROUND KVCacheConfigurator._handle_max_mamba_cache."""
    if not k3_program_active():
        return original(configurator, *args, **kwargs)
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algorithm = configurator.spec_algorithm
    configurator.spec_algorithm = SpeculativeAlgorithm.NONE
    try:
        return original(configurator, *args, **kwargs)
    finally:
        configurator.spec_algorithm = algorithm


def prefill_wait_defers(scheduler: Any, rounds: int) -> bool:
    """Whether a colocated engine holds its next prefill back: requests are
    decoding and requests wait, for at most ``rounds`` scheduler rounds in a
    row. Counted in rounds, not seconds: every TP rank must take the same
    branch (a rank prefilling while another decodes mismatches their
    collectives and hangs the slice), and the ranks see the same queues each
    round but not the same clocks."""
    running = scheduler.running_batch
    decoding = not (running is None or running.is_empty() or running.is_prefill_only)
    waiting = bool(scheduler.waiting_queue) or scheduler.chunked_req is not None
    held = getattr(scheduler, "_k3_prefill_wait_rounds", 0)
    if decoding and waiting and held < rounds:
        scheduler._k3_prefill_wait_rounds = held + 1
        return True
    scheduler._k3_prefill_wait_rounds = 0
    return False


def k3_program_prefill_wait(original, scheduler: Any, *args, **kwargs) -> bool:
    """AROUND Scheduler._should_defer_prefill."""
    from sglang_tpu.envs import envs as tpu_envs

    rounds = tpu_envs.SGLANG_TPU_K3_PROGRAM_PREFILL_WAIT_ROUNDS.get()
    if rounds > 0 and k3_program_active() and prefill_wait_defers(scheduler, rounds):
        return True
    return original(scheduler, *args, **kwargs)


def skip_k3_program_backends(original, model_runner: Any, *args, **kwargs) -> None:
    """AROUND ModelRunner.init_attention_backends."""
    if not k3_program_active():
        return original(model_runner, *args, **kwargs)
    model_runner.attn_backend = None
    model_runner.decode_attn_backend = None
    model_runner.decode_attn_backend_group = []
    return None


def skip_k3_program_graphs(original, model_runner: Any, *args, **kwargs) -> None:
    """AROUND ModelRunner.init_cuda_graphs."""
    if not k3_program_active():
        return original(model_runner, *args, **kwargs)
    model_runner.eager_runner = None
    model_runner.prefill_cuda_graph_runner = None
    model_runner.decode_cuda_graph_runner = None
    return None


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.arg_groups.kimi_k3_hook.apply_kimi_k3_spec_backend_defaults",
            allow_k3_program_spec,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.post_load_weights",
            attach_k3_program,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator.__init__",
            size_k3_program_pools,
            HookType.AFTER,
        ),
        (
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._resolve_kv_pool_class",
            k3_program_pool_class,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._add_request_to_queue",
            reject_unsupported_k3_requests,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._handle_max_mamba_cache",
            k3_program_no_spec_state_reserve,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill",
            k3_program_prefill_wait,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.init_attention_backends",
            skip_k3_program_backends,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs",
            skip_k3_program_graphs,
            HookType.AROUND,
        ),
    ]
