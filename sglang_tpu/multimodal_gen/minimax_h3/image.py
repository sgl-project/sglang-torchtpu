# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image (t2i / edit) on TPU: the splash backend and 512-row buckets.

Runtime patch, tracked debt:
- Why: (1) ``MiniMaxH3ImagePipelineConfig.validate_server_args`` admits only
  the platform's dense packed-varlen attention, which
  ``_dense_attention_backend`` names as FA everywhere but ROCm, and without an
  explicit backend writes that name into the transformer's component
  backend. The TPU platform serves no FA, so the server refused to start
  with ``--attention-backend tpu_splash_attn`` (the config rejects it) and
  without it (the platform rejects FA). The H3 DiT is the video one, which
  runs its packed attention on the splash backend's live-length kernel.
  (2) The image denoise stage pads its packed sequence with its own
  ``_image_packed_seq_len`` (used rows rounded up to 16, plus 16) instead of
  ``packed_sequence.minimax_h3_padded_seq_len``, so the 512-row buckets of
  ``patches.py`` never reach it: every 16 prompt tokens were a new DiT block
  shape (a compile per shape, past dynamo's recompile limit in serving), and
  rows a Ulysses-8 rank were not always a multiple of 16, which the head-group
  exchange pipeline (``ulysses_overlap.py``) requires.
- How: :func:`install_config` (``TpuOOTPlatform.apply_server_args_defaults``,
  in the server process, and every worker) rebinds the config module's
  ``_dense_attention_backend`` to answer ``AttentionBackendEnum.OOT``
  (``tpu_splash_attn``) on ``TpuOOTPlatform``, so the stock checks
  accept that backend and, without a flag, select it for the transformer. It
  also wraps ``validate_server_args``: on ``TpuOOTPlatform`` another attention
  backend and ring parallelism (H3's ring exchange is FA-only) are refused
  with what TPU takes instead, as the stock messages ask for FlashAttention
  and offer ``--tp-size``. Every other check, and other platforms, stay.
  :func:`install` (worker init) also wraps the denoise stage's
  ``_image_packed_seq_len``: the stock length (which keeps at least 16 padding
  rows) is passed through ``packed_sequence.minimax_h3_padded_seq_len``, looked
  up at each call, as every other H3 builder pads: 512-row buckets
  (``patches.py``), or the megakernel's row count when its hook wraps that
  function. Padding rows carry no live keys, so the live rows' attention is
  unchanged.
- Upstream PR or issue: none.
- Remove when: the H3-Image config asks the platform for its dense packed
  attention backend, and the image stage pads through
  ``minimax_h3_padded_seq_len``.
"""

from __future__ import annotations

import functools

_STOCK: dict[str, object] = {}


def _dense_attention_backend():
    """The config's ``_dense_attention_backend`` with the TPU splash backend."""
    from sglang.multimodal_gen.configs.pipeline_configs import (
        minimax_h3_image as config,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

    # The config module's own platform, as the stock function reads it.
    if isinstance(config.current_platform, TpuOOTPlatform):
        return AttentionBackendEnum.OOT
    return _STOCK["_dense_attention_backend"]()


_dense_attention_backend.__wrapped_by_sglang_tpu__ = True


def _refused_with_tpu_advice(validate_server_args):
    """``validate_server_args`` with TPU's own refusal of the attention backend
    and of ring parallelism; the stock checks run after it."""

    @functools.wraps(validate_server_args)
    def validate(self, server_args) -> None:
        from sglang.multimodal_gen.configs.pipeline_configs import (
            minimax_h3_image as config,
        )
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        if isinstance(config.current_platform, TpuOOTPlatform):
            backend = self.resolve_transformer_attention_backend(server_args)
            if backend not in (None, AttentionBackendEnum.OOT):
                raise ValueError(
                    "MiniMax H3 image on TPU takes only --attention-backend "
                    "tpu_splash_attn, which is also the default; got "
                    f"{backend.name.lower()}"
                )
            if server_args.ring_degree > 1:
                raise ValueError(
                    "MiniMax H3 image has no ring parallelism on TPU; use "
                    "--ulysses-degree"
                )
        validate_server_args(self, server_args)

    validate.__wrapped_by_sglang_tpu__ = True
    return validate


def _padded_through_builders(image_packed_seq_len):
    """``_image_packed_seq_len`` padded as the other packed builders pad."""

    @functools.wraps(image_packed_seq_len)
    def padded(used_rows: int) -> int:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
            packed_sequence,
        )

        return packed_sequence.minimax_h3_padded_seq_len(
            image_packed_seq_len(used_rows)
        )

    padded.__wrapped_by_sglang_tpu__ = True
    return padded


def install_config() -> None:
    """The config patch; the server process validates with it too."""
    from sglang.multimodal_gen.configs.pipeline_configs import (
        minimax_h3_image as config,
    )

    if config._dense_attention_backend is not _dense_attention_backend:
        _STOCK["_dense_attention_backend"] = config._dense_attention_backend
        config._dense_attention_backend = _dense_attention_backend
    cls = config.MiniMaxH3ImagePipelineConfig
    if not getattr(cls.validate_server_args, "__wrapped_by_sglang_tpu__", False):
        cls.validate_server_args = _refused_with_tpu_advice(cls.validate_server_args)


def install() -> None:
    """Worker init: the config patch and the image stage's padding."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
        denoising,
    )

    install_config()
    if not getattr(denoising._image_packed_seq_len, "__wrapped_by_sglang_tpu__", False):
        denoising._image_packed_seq_len = _padded_through_builders(
            denoising._image_packed_seq_len
        )
