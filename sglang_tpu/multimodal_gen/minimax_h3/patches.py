# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 on TPU workers: one compiled shape per video size.

Runtime patch, tracked debt:
- Why: torch_tpu compiles static shapes, and a 50-block H3 stack takes
  minutes per new shape. H3 packs ``[text | cond | audio | video]`` into one
  attention segment padded to 64 rows, so every prompt length is a new
  shape. The token refiner's blocks also match the regional-compile
  condition and run at the prompt length. Separately, the breakable-CUDA-graph
  break point around H3's attention splits every compiled block into two
  graphs; BCG is CUDA-only.
- How: :func:`install` (1) has ``packed_sequence.minimax_h3_padded_seq_len``,
  the one padding function of the packed-sequence builders and the ComfyUI
  layout, round to 512 rows (padding rows are tagged padding, carry zero RoPE
  positions and stay in ``cu_seqlens``' trailing segment),
  (2) compiles only the 50 DiT blocks: the refiner runs once per request,
  eager, and (3) rebinds ``_minimax_h3_attention_core_bcg`` to the undecorated
  core. The attention backend reads the live length
  on device (``trailing_padding_on_device``), so the blocks take no host
  bounds and compile once per padded length.
- Each SP rank embeds its own row shard, and how many video and audio rows
  fall in a shard moves with the prompt length. Those eager ops compiled again
  for every new prompt length: 6 s of a Pika-H3-Flex request. (4) The serving
  ``_embed`` projects only this rank's fixed-length ``[row_start:row_stop]``
  slice and overwrites audio, bucketed text and trailing padding rows with
  device-side masks (``refiner_cu_seqlens[1]``), so every op shape is
  independent of the prompt length without projecting all ranks' rows.
- (5) Text-only ``MiniMaxH3Qwen3VLEncoder.encode_ids`` right-pads prompts to
  ``TEXT_ENCODER_BUCKETS`` (128, 256, 512, then multiples of 512); Qwen3-VL
  text attention is strictly causal, so the leading ``text_len`` hidden states
  are invariant to trailing padding. (6) ``MiniMaxH3DiTModel.refine_prompt_embeds``
  pads to a multiple of ``REFINER_BUCKET_ALIGNMENT`` (512) and passes
  ``cu_seqlens = [0, text_len, bucket]`` with ``cu_seqlens_host=None`` when the
  refiner's attention backend supports ``trailing_padding_on_device``, so the
  encoder, refiner and ``_embed`` compile once per bucket instead of once per
  prompt length. A weak-reference side table hands the already-padded backing
  tensor from ``encode_ids`` to ``refine_prompt_embeds`` and ``_embed`` while
  still returning ``[:text_len]`` views to upstream shape checks; entries are
  removed automatically as soon as the request's view is garbage-collected.
  The padded rows change the shapes of the encoder's attention, the refiner
  and ``video_patch_proj``, so a prompt whose length is not a bucket gets
  conditioning that can round differently from the exact-length path.
  ``SGLANG_TPU_DISABLE_H3_TEXT_BUCKETS`` keeps the stock (4)-(6), the text
  path at each exact prompt length, for deployments that compile every exact
  prompt length at startup.
- Upstream PR or issue: https://github.com/sgl-project/sglang/pull/54700
  (``minimax_h3_padded_seq_len``, the padding function the install wraps).
- Remove when: the H3 packed builder takes a platform-provided alignment, the
  encoder and refiner pad to buckets natively, the embedding takes
  shard-independent shapes, and the attention break point is skipped where BCG
  cannot run.
"""

from __future__ import annotations

import functools
import weakref

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.envs import envs as tpu_envs

logger = init_logger(__name__)

# Most prompt lengths of one video size share a 512 bucket; the padding costs
# at most 511 extra rows next to ~32k packed rows at 1344x768x4s.
TPU_PACKED_SEQUENCE_ALIGNMENT = 512
# Text-only Qwen3-VL encoder buckets; lengths above the largest round up to
# REFINER_BUCKET_ALIGNMENT.
TEXT_ENCODER_BUCKETS = (128, 256, 512)
# Minimum and stride for token-refiner bucketing: TpuSplashAttentionImpl's
# device live-length kernel requires at least 512 rows.
REFINER_BUCKET_ALIGNMENT = 512
_EMBED_CHUNK_ROWS = 8192

# Transient mapping from id(sliced_view) -> (weakref(sliced_view), padded) so
# bucketed stages avoid materializing text_len-shaped slice/pad ops on device.
# Entries are dropped when the view is collected; nothing persists across
# requests.
_PADDED_TEXT_VIEWS: dict[int, tuple[weakref.ref, torch.Tensor]] = {}


def text_encoder_bucket(length: int) -> int:
    """Smallest static text-encoder bucket holding ``length`` tokens."""
    if length <= 0:
        raise ValueError(f"text length must be positive, got {length}")
    for bucket in TEXT_ENCODER_BUCKETS:
        if length <= bucket:
            return bucket
    return -(-length // REFINER_BUCKET_ALIGNMENT) * REFINER_BUCKET_ALIGNMENT


def refiner_bucket(length: int) -> int:
    """Smallest static token-refiner bucket holding ``length`` tokens."""
    if length <= 0:
        raise ValueError(f"text length must be positive, got {length}")
    return max(
        REFINER_BUCKET_ALIGNMENT,
        -(-length // REFINER_BUCKET_ALIGNMENT) * REFINER_BUCKET_ALIGNMENT,
    )


def _remember_padded(view: torch.Tensor, padded: torch.Tensor) -> None:
    key = id(view)

    def _drop(ref: weakref.ref, _key: int = key) -> None:
        entry = _PADDED_TEXT_VIEWS.get(_key)
        if entry is not None and entry[0] is ref:
            _PADDED_TEXT_VIEWS.pop(_key, None)

    _PADDED_TEXT_VIEWS[key] = (weakref.ref(view, _drop), padded)


def _lookup_padded(tensor: torch.Tensor) -> torch.Tensor | None:
    entry = _PADDED_TEXT_VIEWS.get(id(tensor))
    if entry is None:
        return None
    ref, padded = entry
    return padded if ref() is tensor else None


def _pad_text_rows(
    tensor: torch.Tensor,
    text_len: int,
    bucket: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a ``[bucket, width]`` tensor whose first ``text_len`` rows match
    ``tensor[:text_len]``, reusing a bucketed backing tensor when available."""
    src = _lookup_padded(tensor)
    if src is None or int(src.shape[0]) < text_len or src.shape[1:] != tensor.shape[1:]:
        # A [text_len, width] slice: ops of this prompt length's own shape.
        logger.debug(
            "MiniMax H3 text path: no padded tensor behind the %d-row text "
            "input; padding %d rows to %d",
            int(tensor.shape[0]),
            text_len,
            bucket,
        )
        src = tensor[:text_len]
    rows = src.to(device=device, dtype=dtype)
    if int(rows.shape[0]) < bucket:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, bucket - int(rows.shape[0])))
    elif int(rows.shape[0]) > bucket:
        rows = rows[:bucket]
    return rows


def _bucket_encode_ids(encode_ids):
    """Right-pad text-only Qwen3-VL calls to a static bucket length."""

    @functools.wraps(encode_ids)
    def encode_bucketed(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            input_ids.dim() != 1
            or int(input_ids.shape[0]) == 0
            or pixel_values is not None
            or image_grid_thw is not None
            or pixel_values_videos is not None
            or video_grid_thw is not None
            or position_ids is not None
        ):
            return encode_ids(
                self,
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                position_ids=position_ids,
            )
        text_len = int(input_ids.shape[0])
        bucket = text_encoder_bucket(text_len)
        if bucket == text_len:
            return encode_ids(self, input_ids)
        # Qwen3-VL text self-attention is strictly causal, so trailing pad
        # tokens cannot affect hidden states at positions [0, text_len).
        padded_ids = torch.nn.functional.pad(input_ids, (0, bucket - text_len), value=0)
        hidden = encode_ids(self, padded_ids)
        view = hidden[:text_len]
        _remember_padded(view, hidden)
        return view

    encode_bucketed.__wrapped_by_sglang_tpu__ = True
    return encode_bucketed


def _refiner_reads_live_length(model, device: torch.device) -> bool:
    """Whether every token-refiner block reads ``cu_seqlens[1]`` on device."""
    blocks = getattr(getattr(model, "token_refiner", None), "blocks", None)
    if not blocks:
        return False
    for block in blocks:
        attn = getattr(block, "attn", None)
        impl = getattr(attn, "_attention_impl", None)
        if impl is None or not getattr(impl, "trailing_padding_on_device", False):
            return False
        if type(impl).__name__ == "TpuSplashAttentionImpl" and (
            device.type != "tpu" or not _live_length_kernel_takes(attn, impl)
        ):
            return False
    return True


def _live_length_kernel_takes(attn, impl) -> bool:
    """Whether ``TpuSplashAttentionImpl.forward_varlen`` runs the refiner's
    bucket on its live-length kernel: without host bounds it raises, with no
    SDPA fallback, on a causal call or q, k and v the kernel cannot take."""
    from sglang_tpu.multimodal_gen.tpu_splash_attn import (
        _kernel_input_fallback_reason,
    )

    if impl.causal:
        return False
    # The refiner's q, k and v in the kernel's [B, H, S, D] terms: bf16 (its
    # projections' dtype), the attention's heads, a 512-row bucket.
    qkv = torch.empty(
        (1, attn.num_heads, REFINER_BUCKET_ALIGNMENT, attn.head_dim),
        dtype=torch.bfloat16,
        device="meta",
    )
    return _kernel_input_fallback_reason(qkv, qkv, qkv) is None


def _bucket_refine_prompt_embeds(refine):
    """Run ``condition_proj`` and ``token_refiner`` at a static bucket length
    when the refiner's attention backend masks trailing padding on device."""

    @functools.wraps(refine)
    def refine_bucketed(
        self,
        prompt_embeds: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        text_len = int(refiner_cu_seqlens[1].item())
        if text_len <= 0 or text_len > int(prompt_embeds.shape[0]):
            raise ValueError(
                "refiner cu_seqlens live text length must be in "
                f"[1, {int(prompt_embeds.shape[0])}], got {text_len}"
            )
        resolve = getattr(self, "_resolve_attention_backend_once", None)
        if callable(resolve):
            resolve()
        if not _refiner_reads_live_length(self, device):
            return refine(self, prompt_embeds, refiner_cu_seqlens, device=device)
        bucket = refiner_bucket(text_len)
        self.materialize_mps_non_layer_weights(
            "condition_proj", "token_refiner.final_norm"
        )
        try:
            text_rows = _pad_text_rows(
                prompt_embeds,
                text_len,
                bucket,
                device=device,
                dtype=torch.bfloat16,
            )
            cu_dev = refiner_cu_seqlens.to(device=device, dtype=torch.int32)
            bucket_cu = torch.stack(
                (cu_dev[0], cu_dev[1], torch.full_like(cu_dev[0], bucket))
            )
            text_embed, _ = self.condition_proj(text_rows)
            refined = self.token_refiner(
                text_embed,
                cu_seqlens=bucket_cu,
                cu_seqlens_host=None,
                max_seqlen=bucket,
            )
        finally:
            self.release_mps_non_layer_weights(
                "condition_proj", "token_refiner.final_norm"
            )
        if bucket == text_len:
            return refined
        view = refined[:text_len]
        _remember_padded(view, refined)
        return view

    refine_bucketed.__wrapped_by_sglang_tpu__ = True
    return refine_bucketed


def _embed_static_shard(embed):
    """The serving ``_embed`` restricted to this rank's shard, with shapes that
    do not move with the prompt length."""

    @functools.wraps(embed)
    def embed_rows(self, **kwargs):
        text_len = kwargs.get("refined_prompt_embeds_length")
        local_layout = kwargs.get("local_embedding_layout")
        if (
            kwargs.get("out") is not None
            or local_layout is None
            or not isinstance(text_len, int)
            or text_len <= 0
        ):
            return embed(self, **kwargs)
        text_selected = kwargs["text_embeddings_selected"]
        if int(text_selected.shape[-1]) != self.hidden_size:
            return embed(self, **kwargs)
        row_start, row_stop = kwargs["row_start"], kwargs["row_stop"]
        local_seq_len = row_stop - row_start
        img_pos, audio_pos = kwargs["img_pos"], kwargs["audio_pos"]
        audio_row_ids = local_layout["audio_row_ids"]
        # Fall back when text overflows rank 0 or audio straddles a shard edge,
        # which would otherwise make the local audio slice length vary.
        if text_len > local_seq_len or audio_row_ids.numel() not in (
            0,
            audio_pos.numel(),
        ):
            return embed(self, **kwargs)
        device = kwargs["device"]
        x, audio_x = kwargs["x"], kwargs["audio_x"]
        if img_pos.numel():
            local_x = x.view(-1, x.shape[-1])[row_start:row_stop]
            if local_seq_len <= _EMBED_CHUNK_ROWS:
                projected, _ = self.video_patch_proj(local_x.to(torch.float32))
                embeddings = projected.to(torch.bfloat16)
            else:
                embeddings = torch.empty(
                    (local_seq_len, self.hidden_size),
                    device=device,
                    dtype=torch.bfloat16,
                )
                for start in range(0, local_seq_len, _EMBED_CHUNK_ROWS):
                    stop = min(start + _EMBED_CHUNK_ROWS, local_seq_len)
                    projected, _ = self.video_patch_proj(
                        local_x[start:stop].to(torch.float32)
                    )
                    embeddings[start:stop].copy_(projected.to(torch.bfloat16))
        else:
            embeddings = torch.zeros(
                (local_seq_len, self.hidden_size),
                device=device,
                dtype=torch.bfloat16,
            )
        if audio_row_ids.numel():
            audio_global_ids = local_layout["audio_global_ids"]
            audio_rows = (
                audio_x.view(-1, audio_x.shape[-1])
                .index_select(0, audio_global_ids)
                .to(torch.float32)
            )
            audio_embed, _ = self.audio_patch_proj(audio_rows)
            embeddings.index_copy_(0, audio_row_ids, audio_embed.to(torch.bfloat16))
        n_media = int(img_pos.numel()) + int(audio_pos.numel())
        if row_start == 0 or row_stop > n_media:
            text_len_dev = kwargs["refiner_cu_seqlens"][1].to(device=device)
        if row_start == 0:
            text_bucket = min(refiner_bucket(text_len), local_seq_len)
            text_padded = _pad_text_rows(
                text_selected,
                text_len,
                text_bucket,
                device=device,
                dtype=torch.bfloat16,
            )
            text_mask = (
                torch.arange(text_bucket, device=device, dtype=text_len_dev.dtype)
                < text_len_dev
            )
            head = torch.where(
                text_mask.unsqueeze(1), text_padded, embeddings[:text_bucket]
            )
            if text_bucket == local_seq_len:
                embeddings = head
            else:
                embeddings[:text_bucket].copy_(head)
        if row_stop > n_media:
            local_live = (text_len_dev + (n_media - row_start)).clamp(
                min=0, max=local_seq_len
            )
            live_mask = (
                torch.arange(local_seq_len, device=device, dtype=text_len_dev.dtype)
                < local_live
            )
            embeddings = torch.where(
                live_mask.unsqueeze(1), embeddings, embeddings.new_zeros(())
            )
        return embeddings, self._time_embedding(kwargs["unique_timesteps"])

    embed_rows.__wrapped_by_sglang_tpu__ = True
    return embed_rows


def _padded_to_tpu_alignment(padded_seq_len):
    """``padded_seq_len`` (the packed builders' padding) at the TPU alignment.

    It wraps the function the module holds when installed, so a platform hook
    applied around it before (HookRegistry) still runs.
    """

    @functools.wraps(padded_seq_len)
    def padded(used: int, alignment: int = TPU_PACKED_SEQUENCE_ALIGNMENT) -> int:
        return padded_seq_len(used, alignment)

    padded.__wrapped_by_sglang_tpu__ = True
    return padded


def _is_dit_block(name: str, module: object) -> bool:
    from sglang.multimodal_gen.configs.models.fsdp import is_block

    return is_block(name, module) and not name.startswith("token_refiner.")


def install() -> None:
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
        MiniMaxH3Qwen3VLEncoder,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        packed_sequence,
    )

    # Every builder pads through packed_sequence.minimax_h3_padded_seq_len,
    # looked up on the module when called. Reading the core alignment first
    # raises on a rename; a multiple of it keeps the row count a multiple of
    # every SP size the DiT admits (its admission checks the core alignment).
    if (
        TPU_PACKED_SEQUENCE_ALIGNMENT
        % packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    ):
        raise ValueError(
            f"{TPU_PACKED_SEQUENCE_ALIGNMENT} rows is not a multiple of "
            "packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT"
        )
    if not getattr(
        packed_sequence.minimax_h3_padded_seq_len, "__wrapped_by_sglang_tpu__", False
    ):
        packed_sequence.minimax_h3_padded_seq_len = _padded_to_tpu_alignment(
            packed_sequence.minimax_h3_padded_seq_len
        )
    dit.MiniMaxH3DiTModel._compile_conditions = [_is_dit_block]
    dit._minimax_h3_attention_core_bcg = dit._minimax_h3_attention_core_impl
    if tpu_envs.SGLANG_TPU_DISABLE_H3_TEXT_BUCKETS.get():
        return
    # (4)-(6) on or off together: the refiner and _embed read the padded
    # tensors the stage before them leaves (_PADDED_TEXT_VIEWS).
    for owner, name, bucketed in (
        (dit.MiniMaxH3DiTModel, "_embed", _embed_static_shard),
        (dit.MiniMaxH3DiTModel, "refine_prompt_embeds", _bucket_refine_prompt_embeds),
        (MiniMaxH3Qwen3VLEncoder, "encode_ids", _bucket_encode_ids),
    ):
        method = getattr(owner, name)
        if not getattr(method, "__wrapped_by_sglang_tpu__", False):
            setattr(owner, name, bucketed(method))
