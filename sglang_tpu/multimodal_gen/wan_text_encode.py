# SPDX-License-Identifier: Apache-2.0
"""Opt-in TPU Wan2.2 UMT5 text-encoding optimizations.

Runtime patch, tracked debt:
- Why: stock Wan2.2 text encoding folds UMT5 across the full cross-CFG replica
  group, encodes both positive and negative prompts sequentially on every rank,
  runs the 24-layer UMT5 encoder eagerly with per-layer ``compute_bias``
  (including a 32x64 ``VocabParallelEmbedding`` all-reduce per layer), and
  forces blocking device-to-host syncs in ``t5_postprocess_text``
  (``isnan().sum() == 0`` and ``seq_lens.tolist()``) and
  ``transformers.masking_utils._ignore_bidirectional_mask_sdpa``
  (``padding_mask.all()``).
- How: gated by ``SGLANG_TPU_OPT_WAN_TEXT_ENCODE=1`` (default ``False``):
  (1) Narrow Wan T5 encoder folding from ``replica``/``world`` to ``sp`` under
      2-way CFG parallelism (when ``sp_degree > 1``) so each CFG branch owns an
      independent TP shard with no cross-CFG collectives;
  (2) Run CFG-split branch-only encoding in ``TextEncodingStage.forward``
      (CFG rank 0 encodes only positive; CFG rank 1 encodes only negative)
      when shapes and TP groups are safe for lockstep TPU execution;
  (3) Precompute mask metadata (``seq_lens``, ``all_ones``, right-padded check)
      on CPU before upload so ``_ignore_bidirectional_mask_sdpa`` and
      ``t5_postprocess_text`` issue zero D2H syncs;
  (4) Replace UMT5 per-layer ``compute_bias`` with a cached one-hot matmul over
      one-time gathered local-head weights and compile ``UMT5EncoderModel``'s
      24-layer encoder under ``torch.compile(backend="tpu", dynamic=False)``
      inside ``spmd_safe`` when TP > 1.
- Upstream PR or issue: none.
- Remove when: multimodal_gen supports CFG-branch text encoding, host-derived
  mask metadata, cached T5 relative biases, and compiled UMT5 on TPU natively.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
from typing import Any

import torch
import torch.nn.functional as F

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

_INSTALLED = False
_PATCHED_ATTR = "_sgl_tpu_wan_text_patched"
_MASK_TAG_ATTR = "_sgl_tpu_mask_all_ones"
_LOCAL_BIAS_KEY_ATTR = "_sgl_tpu_local_rel_bias_key"
_LOCAL_BIAS_WEIGHT_ATTR = "_sgl_tpu_local_rel_bias"
_COMPILED_UMT5_ATTR = "_sgl_tpu_compiled_encoder"

_MASK_META_CTX = threading.local()
_TEXT_ENC_CTX = threading.local()

_ONEHOT_LOCK = threading.Lock()
_ONEHOT_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_ONEHOT_MAX_ENTRIES = 8


def enabled() -> bool:
    return bool(envs.SGLANG_TPU_OPT_WAN_TEXT_ENCODE.get())


def _is_opt_device(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def _is_right_padded_mask(mask_cpu: torch.Tensor) -> bool:
    """Return True iff every row of a 2-D CPU mask is contiguous 1s then 0s."""
    if mask_cpu.ndim != 2:
        return False
    nz = mask_cpu.gt(0)
    if nz.shape[1] <= 1:
        return True
    # A 0 -> 1 transition anywhere means padding is not strictly on the right.
    return not bool((~nz[:, :-1] & nz[:, 1:]).any().item())


def _mask_metadata_from_cpu(
    mask_cpu: torch.Tensor,
) -> tuple[tuple[int, ...], list[int], bool, bool]:
    """Compute (shape, seq_lens, all_ones, is_right_padded) on CPU."""
    nz = mask_cpu.gt(0)
    seq_lens = [int(x) for x in nz.sum(dim=1).tolist()]
    all_ones = bool(nz.all().item())
    right_padded = all_ones or _is_right_padded_mask(mask_cpu)
    return tuple(mask_cpu.shape), seq_lens, all_ones, right_padded


def _fast_t5_postprocess_text(outputs, _text_inputs):
    """D2H-sync-free equivalent of ``wan.t5_postprocess_text`` on TPU."""
    from sglang.multimodal_gen.configs.pipeline_configs.base import (
        TextConditioningOutput,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.wan import t5_postprocess_text

    hidden_state: torch.Tensor = outputs.last_hidden_state
    mask: torch.Tensor | None = getattr(outputs, "attention_mask", None)
    meta = getattr(_TEXT_ENC_CTX, "mask_meta", None)
    if (
        not enabled()
        or mask is None
        or not _is_opt_device(hidden_state)
        or hidden_state.ndim != 3
        or meta is None
    ):
        return t5_postprocess_text(outputs, _text_inputs)

    shape, seq_lens, _all_ones, right_padded = meta
    seq_len = int(hidden_state.shape[1])
    if (
        not right_padded
        or tuple(mask.shape) != shape
        or mask.ndim != 2
        or seq_len > 512
        or int(hidden_state.shape[0]) != len(seq_lens)
    ):
        return t5_postprocess_text(outputs, _text_inputs)

    mask_bool = mask.gt(0)
    masked = torch.where(
        mask_bool.unsqueeze(-1),
        hidden_state,
        hidden_state.new_zeros(()),
    )
    if seq_len < 512:
        pad = 512 - seq_len
        masked = F.pad(masked, (0, 0, 0, pad))
        mask_512 = F.pad(mask_bool, (0, pad), value=False)
    else:
        mask_512 = mask_bool
    return TextConditioningOutput(masked, mask_512, list(seq_lens))


def _get_onehot_t(
    attn_cls: Any,
    query_length: int,
    key_length: int,
    bidirectional: bool,
    num_buckets: int,
    max_distance: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cached ``[num_buckets, query_length * key_length]`` one-hot bucket matrix."""
    key = (
        query_length,
        key_length,
        bidirectional,
        num_buckets,
        max_distance,
        str(device),
        dtype,
    )
    with _ONEHOT_LOCK:
        cached = _ONEHOT_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.no_grad():
        context_pos = torch.arange(query_length, dtype=torch.long)[:, None]
        memory_pos = torch.arange(key_length, dtype=torch.long)[None, :]
        buckets = attn_cls._relative_position_bucket(
            memory_pos - context_pos,
            bidirectional=bidirectional,
            num_buckets=num_buckets,
            max_distance=max_distance,
        )
        oh_cpu = (
            F.one_hot(buckets.reshape(-1), num_classes=num_buckets)
            .to(dtype=dtype)
            .t()
            .contiguous()
        )
        oh_dev = oh_cpu.to(device=device)

    with _ONEHOT_LOCK:
        existing = _ONEHOT_CACHE.get(key)
        if existing is not None:
            return existing
        if len(_ONEHOT_CACHE) >= _ONEHOT_MAX_ENTRIES:
            _ONEHOT_CACHE.pop(next(iter(_ONEHOT_CACHE)))
        _ONEHOT_CACHE[key] = oh_dev
    return oh_dev


def _prepare_local_rel_bias_weight(attn: Any) -> torch.Tensor | None:
    """Gather the tiny ``[num_buckets, n_heads]`` bias slice once per layer."""
    from sglang.multimodal_gen.runtime.layers.utils import get_group_rank

    if not getattr(attn, "has_relative_attention_bias", False):
        return None
    bias_mod = getattr(attn, "relative_attention_bias", None)
    weight = getattr(bias_mod, "weight", None)
    if weight is None or weight.ndim != 2:
        return None
    num_buckets = int(attn.relative_attention_num_buckets)
    tp_world_size = int(getattr(attn, "tp_world_size", 1))
    if num_buckets % tp_world_size != 0:
        return None
    if weight.shape[0] != num_buckets // tp_world_size:
        return None

    cache_key = (
        int(weight._version),
        int(weight.data_ptr()),
        weight.dtype,
        str(weight.device),
        tp_world_size,
    )
    cached_key = getattr(attn, _LOCAL_BIAS_KEY_ATTR, None)
    cached_weight = getattr(attn, _LOCAL_BIAS_WEIGHT_ATTR, None)
    if cached_key == cache_key and cached_weight is not None:
        return cached_weight

    with torch.no_grad():
        if tp_world_size > 1:
            tp_group = attn.tp_group
            full_w = tp_group.all_gather(weight.detach().contiguous(), dim=0)
            full_w = full_w[:num_buckets]
            rank = get_group_rank(tp_group)
            n_heads = int(attn.n_heads)
            w_local = full_w[:, rank * n_heads : (rank + 1) * n_heads].contiguous()
        else:
            w_local = weight.detach()[:num_buckets].contiguous()

    setattr(attn, _LOCAL_BIAS_KEY_ATTR, cache_key)
    setattr(attn, _LOCAL_BIAS_WEIGHT_ATTR, w_local)
    return w_local


def _can_compile_umt5(model: Any, input_ids: torch.Tensor) -> bool:
    if not enabled() or not _is_opt_device(input_ids):
        return False
    encoder = getattr(model, "encoder", None)
    blocks = getattr(encoder, "block", None)
    if not blocks:
        return False
    for blk in blocks:
        sa = getattr(blk.layer[0], "SelfAttention", None)
        if sa is None or not getattr(sa, "has_relative_attention_bias", False):
            return False
        if getattr(sa, "is_decoder", False):
            return False
    return True


def _get_compiled_umt5_runner(model: Any):
    """Build a compiled pure-tensor runner for ``UMT5EncoderModel.encoder``."""
    cached = getattr(model, _COMPILED_UMT5_ATTR, None)
    if cached is not None:
        return cached

    encoder = model.encoder
    first_sa = encoder.block[0].layer[0].SelfAttention
    tp_world_size = int(getattr(first_sa, "tp_world_size", 1))
    spmd_wrapper = None
    if tp_world_size > 1:
        tpu_dist = getattr(getattr(torch, "tpu", None), "distributed", None)
        spmd_wrapper = getattr(tpu_dist, "spmd_safe", None)

    def _run_encoder(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        oh_t: torch.Tensor,
    ) -> torch.Tensor:
        # Pass oh_t through attn_metadata (which T5Stack/T5Block forward verbatim
        # to T5Attention) so the compiled graph mutates no thread-local state.
        return encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            attn_metadata=oh_t,
        )

    if spmd_wrapper is not None:
        _run_encoder = spmd_wrapper(_run_encoder)

    # Allow CPU tests to substitute a no-op compiler via _compile_umt5_fn.
    compiled = _compile_umt5_fn(_run_encoder)
    setattr(model, _COMPILED_UMT5_ATTR, compiled)
    return compiled


def _compile_umt5_fn(fn):
    return torch.compile(fn, backend="tpu", dynamic=False)


def _can_split_cfg_text_encode(stage: Any, batch: Any, server_args: Any) -> bool:
    """Return True when CFG rank 0/1 can safely encode only pos/neg branches."""
    from sglang.multimodal_gen import envs as gen_envs
    from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_classifier_free_guidance_world_size,
        get_sp_group,
        model_parallel_is_initialized,
    )

    if not enabled():
        return False
    if not batch.do_classifier_free_guidance:
        return False
    if batch.prompt is None or not isinstance(batch.negative_prompt, str):
        return False
    if not getattr(server_args, "enable_cfg_parallel", False):
        return False
    if not isinstance(server_args.pipeline_config, WanT2V480PConfig):
        return False
    if len(getattr(stage, "text_encoders", ())) != 1:
        return False
    cfg_policy = getattr(server_args.pipeline_config, "cfg_policy", None)
    if getattr(cfg_policy, "parallel_uses_serial_arithmetic", False):
        return False
    if not model_parallel_is_initialized():
        return False
    if get_classifier_free_guidance_world_size() != 2:
        return False

    # Keep both CFG ranks on identical shapes (1, 512) so any SP-group TP
    # collectives run in lockstep across the whole slice.
    prompt_batch = 1 if isinstance(batch.prompt, str) else len(batch.prompt)
    if prompt_batch != 1:
        return False
    if gen_envs.SGLANG_DIFFUSION_WAN_TEXT_PADDING != "max":
        return False

    te = stage.text_encoders[0]
    tp_group = getattr(te, "_encoder_tp_group", None)
    tp_size = int(getattr(tp_group, "world_size", 1)) if tp_group is not None else 1
    if tp_size > 1:
        # Never split across CFG when the encoder's TP group crosses CFG ranks.
        sp_group = get_sp_group()
        if sp_group is None:
            return False
        tp_ranks = set(getattr(tp_group, "ranks", ()))
        sp_ranks = set(getattr(sp_group, "ranks", ()))
        if not tp_ranks or not tp_ranks.issubset(sp_ranks):
            return False
        # Avoid subgroup collective hang if one CFG branch hits the conditioning
        # cache while the other misses.
        if not getattr(server_args, "disable_conditioning_cache", False):
            return False

    return True


def _patch_transformers_masking_utils() -> bool:
    """Eliminate ``padding_mask.all()`` D2H sync in transformers SDPA masking."""
    try:
        from transformers import masking_utils
    except ImportError:
        return False

    orig = getattr(masking_utils, "_ignore_bidirectional_mask_sdpa", None)
    if orig is None or getattr(orig, _PATCHED_ATTR, False):
        return orig is not None

    @functools.wraps(orig)
    def _tpu_ignore_bidirectional_mask_sdpa(
        padding_mask: torch.Tensor | None,
        kv_length: int,
        local_attention_size: int | None = None,
    ) -> bool:
        if enabled() and padding_mask is not None:
            cached_all_ones = getattr(padding_mask, _MASK_TAG_ATTR, None)
            if cached_all_ones is None:
                active = getattr(_MASK_META_CTX, "active_mask", None)
                if active is not None and tuple(padding_mask.shape) == active[0]:
                    cached_all_ones = active[1]
            if cached_all_ones is not None:
                if not cached_all_ones:
                    return False
                return local_attention_size is None or kv_length < local_attention_size
        return orig(padding_mask, kv_length, local_attention_size)

    setattr(_tpu_ignore_bidirectional_mask_sdpa, _PATCHED_ATTR, True)
    masking_utils._ignore_bidirectional_mask_sdpa = _tpu_ignore_bidirectional_mask_sdpa
    return True


def _patch_encoder_folding() -> bool:
    """Narrow Wan UMT5 folding from replica/world to SP under 2-way CFG."""
    from sglang.multimodal_gen.configs.models.encoders import T5Config
    from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
    from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
        TextEncoderLoader,
    )

    orig = TextEncoderLoader.build_model_config
    if getattr(orig, _PATCHED_ATTR, False):
        return True

    @functools.wraps(orig)
    def _cfg_sp_build_model_config(
        self,
        component_model_path: str,
        model_config: dict,
        server_args,
        component_name: str,
    ):
        encoder_config = orig(
            self, component_model_path, model_config, server_args, component_name
        )
        if (
            enabled()
            and isinstance(encoder_config, T5Config)
            and isinstance(server_args.pipeline_config, WanT2V480PConfig)
            and getattr(server_args, "enable_cfg_parallel", False)
            and (getattr(server_args, "cfg_parallel_degree", None) or 1) == 2
            and (getattr(server_args, "sp_degree", None) or 1) > 1
            and encoder_config.parallel_folding_mode in ("replica", "world")
        ):
            encoder_config.parallel_folding_mode = "sp"
            logger.info(
                "Wan text encode opt: narrowed %s parallel_folding_mode to 'sp' "
                "for CFG-split branch-only UMT5 encoding.",
                component_name,
            )
        return encoder_config

    setattr(_cfg_sp_build_model_config, _PATCHED_ATTR, True)
    TextEncoderLoader.build_model_config = _cfg_sp_build_model_config
    return True


def _patch_umt5_encoder() -> bool:
    """Patch UMT5 attention bias + compiled forward for TPU."""
    from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
    from sglang.multimodal_gen.runtime.models.encoders.t5 import (
        T5Attention,
        UMT5EncoderModel,
    )

    orig_attn_fwd = T5Attention.forward
    if not getattr(orig_attn_fwd, _PATCHED_ATTR, False):

        @functools.wraps(orig_attn_fwd)
        def _fast_t5_attn_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor,
            attn_metadata=None,
        ) -> torch.Tensor:
            if not isinstance(attn_metadata, torch.Tensor):
                return orig_attn_fwd(
                    self,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    attn_metadata=attn_metadata,
                )
            w_local = getattr(self, _LOCAL_BIAS_WEIGHT_ATTR, None)
            if w_local is None:
                return orig_attn_fwd(
                    self,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    attn_metadata=attn_metadata,
                )

            oh_t = attn_metadata
            bs, seq_len, _ = hidden_states.shape
            n, c = self.n_heads, self.key_value_proj_dim
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split(self.inner_dim, dim=-1)
            q = q.reshape(bs, seq_len, n, c)
            k = k.reshape(bs, seq_len, n, c)
            v = v.reshape(bs, seq_len, n, c)

            attn_bias = (
                torch.matmul(w_local.t(), oh_t)
                .view(1, n, seq_len, seq_len)
                .expand(bs, n, seq_len, seq_len)
            )
            if attention_mask is not None:
                mask_4d = (
                    attention_mask.view(bs, 1, 1, -1)
                    if attention_mask.ndim == 2
                    else attention_mask.unsqueeze(1)
                )
                mask_val = torch.finfo(q.dtype).min
                attn_bias = torch.where(
                    mask_4d == 0,
                    attn_bias.new_full((), mask_val),
                    attn_bias,
                )

            attn_output = self.attn(q, k, v, attn_bias)
            output, _ = self.o(attn_output)
            return output

        setattr(_fast_t5_attn_forward, _PATCHED_ATTR, True)
        T5Attention.forward = _fast_t5_attn_forward

    orig_umt5_fwd = UMT5EncoderModel.forward
    if not getattr(orig_umt5_fwd, _PATCHED_ATTR, False):

        @functools.wraps(orig_umt5_fwd)
        def _fast_umt5_forward(
            self,
            input_ids: torch.Tensor | None,
            position_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            output_hidden_states: bool | None = None,
            **kwargs,
        ) -> BaseEncoderOutput:
            if (
                input_ids is None
                or inputs_embeds is not None
                or not _can_compile_umt5(self, input_ids)
            ):
                return orig_umt5_fwd(
                    self,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    inputs_embeds=inputs_embeds,
                    output_hidden_states=output_hidden_states,
                    **kwargs,
                )

            # One-time gather of tiny [32, n_heads] bias tables outside compile.
            bias_ready = True
            for blk in self.encoder.block:
                if _prepare_local_rel_bias_weight(blk.layer[0].SelfAttention) is None:
                    bias_ready = False
                    break
            if not bias_ready:
                return orig_umt5_fwd(
                    self,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    inputs_embeds=inputs_embeds,
                    output_hidden_states=output_hidden_states,
                    **kwargs,
                )

            first_sa = self.encoder.block[0].layer[0].SelfAttention
            seq_len = int(input_ids.shape[1])
            oh_t = _get_onehot_t(
                T5Attention,
                seq_len,
                seq_len,
                bidirectional=True,
                num_buckets=int(first_sa.relative_attention_num_buckets),
                max_distance=int(first_sa.relative_attention_max_distance),
                device=first_sa.relative_attention_bias.weight.device,
                dtype=first_sa.relative_attention_bias.weight.dtype,
            )
            runner = _get_compiled_umt5_runner(self)
            hidden_states = runner(input_ids, attention_mask, oh_t)
            return BaseEncoderOutput(
                last_hidden_state=hidden_states,
                attention_mask=attention_mask,
            )

        setattr(_fast_umt5_forward, _PATCHED_ATTR, True)
        UMT5EncoderModel.forward = _fast_umt5_forward

    return True


def _patch_text_encoding_stage() -> bool:
    """Add CFG-split branch-only encoding and CPU mask metadata to TextEncodingStage."""
    from sglang.multimodal_gen.configs.pipeline_configs import wan as wan_cfg
    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
        TextEncodingStage,
    )

    orig_encode_text = TextEncodingStage.encode_text
    if not getattr(orig_encode_text, _PATCHED_ATTR, False):

        @functools.wraps(orig_encode_text)
        def _opt_encode_text(self, text, server_args, *args, **kwargs):
            if not enabled():
                return orig_encode_text(self, text, server_args, *args, **kwargs)

            pconfig = server_args.pipeline_config
            orig_funcs = pconfig.postprocess_text_funcs
            has_t5_post = any(f is wan_cfg.t5_postprocess_text for f in orig_funcs)
            orig_tokenize = pconfig.tokenize_prompt

            def _recording_tokenize(prompts, tokenizer, tok_kwargs):
                out = orig_tokenize(prompts, tokenizer, tok_kwargs)
                attn_mask = (
                    out.get("attention_mask")
                    if hasattr(out, "get")
                    else getattr(out, "attention_mask", None)
                )
                if (
                    isinstance(attn_mask, torch.Tensor)
                    and attn_mask.device.type == "cpu"
                ):
                    meta = _mask_metadata_from_cpu(attn_mask)
                    _TEXT_ENC_CTX.mask_meta = meta
                    _MASK_META_CTX.active_mask = (meta[0], meta[2])
                else:
                    _TEXT_ENC_CTX.mask_meta = None
                    _MASK_META_CTX.active_mask = None
                return out

            prev_meta = getattr(_TEXT_ENC_CTX, "mask_meta", None)
            prev_active = getattr(_MASK_META_CTX, "active_mask", None)
            had_inst_tok = "tokenize_prompt" in pconfig.__dict__
            prev_inst_tok = pconfig.__dict__.get("tokenize_prompt")
            try:
                pconfig.tokenize_prompt = _recording_tokenize
                if has_t5_post:
                    pconfig.postprocess_text_funcs = tuple(
                        (
                            _fast_t5_postprocess_text
                            if f is wan_cfg.t5_postprocess_text
                            else f
                        )
                        for f in orig_funcs
                    )
                return orig_encode_text(self, text, server_args, *args, **kwargs)
            finally:
                if has_t5_post:
                    pconfig.postprocess_text_funcs = orig_funcs
                if had_inst_tok:
                    pconfig.tokenize_prompt = prev_inst_tok
                else:
                    with contextlib.suppress(KeyError):
                        del pconfig.__dict__["tokenize_prompt"]
                _TEXT_ENC_CTX.mask_meta = prev_meta
                _MASK_META_CTX.active_mask = prev_active

        setattr(_opt_encode_text, _PATCHED_ATTR, True)
        TextEncodingStage.encode_text = _opt_encode_text

    orig_fwd_te = TextEncodingStage._forward_text_encoder
    if not getattr(orig_fwd_te, _PATCHED_ATTR, False):

        @functools.wraps(orig_fwd_te)
        def _tagging_forward_text_encoder(self, text_encoder, encoder_forward_kwargs):
            if enabled():
                input_ids = encoder_forward_kwargs.get("input_ids")
                attn_mask = encoder_forward_kwargs.get("attention_mask")
                active = getattr(_MASK_META_CTX, "active_mask", None)
                # Avoid attaching dynamic Python attributes to tensors entering the
                # compiled UMT5 path (which would introduce Dynamo guards).
                is_compiled_umt5 = isinstance(
                    input_ids, torch.Tensor
                ) and _can_compile_umt5(text_encoder, input_ids)
                if (
                    not is_compiled_umt5
                    and isinstance(attn_mask, torch.Tensor)
                    and active is not None
                    and tuple(attn_mask.shape) == active[0]
                ):
                    with contextlib.suppress(Exception):
                        setattr(attn_mask, _MASK_TAG_ATTR, active[1])
            return orig_fwd_te(self, text_encoder, encoder_forward_kwargs)

        setattr(_tagging_forward_text_encoder, _PATCHED_ATTR, True)
        TextEncodingStage._forward_text_encoder = _tagging_forward_text_encoder

    orig_stage_fwd = TextEncodingStage.forward
    if not getattr(orig_stage_fwd, _PATCHED_ATTR, False):

        @functools.wraps(orig_stage_fwd)
        def _cfg_split_stage_forward(self, batch, server_args):
            if not _can_split_cfg_text_encode(self, batch, server_args):
                return orig_stage_fwd(self, batch, server_args)

            all_indices = list(range(len(self.text_encoders)))
            cfg_rank = int(parallel_state.get_classifier_free_guidance_rank())
            if cfg_rank == 0:
                res = self.encode_text(
                    batch.prompt,
                    server_args,
                    encoder_index=all_indices,
                    return_attention_mask=True,
                    max_length=batch.max_sequence_length,
                )
                self._append_positive_text_outputs(batch, *res)
                self._append_negative_text_outputs(batch, res[0], *res)
                return batch
            if cfg_rank == 1:
                res = self.get_or_compute_negative_text_embedding(
                    batch, server_args, all_indices
                )
                self._append_positive_text_outputs(batch, *res)
                self._append_negative_text_outputs(batch, res[0], *res)
                return batch
            return orig_stage_fwd(self, batch, server_args)

        setattr(_cfg_split_stage_forward, _PATCHED_ATTR, True)
        TextEncodingStage.forward = _cfg_split_stage_forward

    return True


def install() -> None:
    """Install the opt-in Wan2.2 UMT5 text-encoding patches (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_transformers_masking_utils()
    _patch_encoder_folding()
    _patch_umt5_encoder()
    _patch_text_encoding_stage()
    _INSTALLED = True
    if enabled():
        logger.info(
            "Wan text encode: CFG-split branch-only UMT5, zero-D2H mask/postprocess, "
            "cached one-hot relative bias, and compiled encoder enabled."
        )
