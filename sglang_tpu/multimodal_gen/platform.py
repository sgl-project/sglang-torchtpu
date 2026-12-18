# SPDX-License-Identifier: Apache-2.0
"""multimodal_gen's TPU platform as an out-of-tree plugin.

The ``tpu_oot`` entry point of ``sglang.multimodal_gen.platforms`` selects
:class:`TpuOOTPlatform` on TPU hosts (see :func:`sglang_tpu.multimodal_gen.activate`).
It is the in-tree ``TpuPlatform`` with ``PlatformEnum.OOT`` plus the plugin's
TPU behavior. ``is_tpu()`` stays true, so core TPU paths keep applying.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import torch

from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    Platform,
    PlatformEnum,
)
from sglang.multimodal_gen.runtime.platforms.tpu import TpuPlatform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.compile_cache import append_compile_cache_key_tag
from sglang_tpu.multimodal_gen import worker

logger = init_logger(__name__)

# The --attention-backend name of the Pallas backend (AttentionBackendEnum.OOT).
SPLASH_ATTN_BACKEND_NAME = "tpu_splash_attn"
_SPLASH_ATTN_BACKEND_CLS = (
    "sglang_tpu.multimodal_gen.tpu_splash_attn.TpuSplashAttentionBackend"
)
_HYBRID_WINDOW_ATTN_H3_BACKEND_CLS = (
    "sglang_tpu.multimodal_gen.minimax_h3.vdn.TpuHybridWindowAttentionH3Backend"
)


class TpuOOTPlatform(TpuPlatform):
    _enum = PlatformEnum.OOT

    def is_tpu(self) -> bool:
        # Kernel fallbacks, CustomOp.forward_tpu and the TPU argument checks
        # key on is_tpu().
        return True

    def get_dispatch_key_name(self) -> str:
        # CustomOp dispatch takes forward_tpu where an op defines it, as in-tree.
        return "tpu"

    @classmethod
    def get_all_to_all_communicator_cls(cls) -> str:
        # The base communicator's all-to-all, as the in-tree TPU platform uses.
        return Platform.get_device_communicator_cls()

    @classmethod
    def get_oot_attn_backend_name(cls) -> str | None:
        return SPLASH_ATTN_BACKEND_NAME

    @classmethod
    def oot_attn_backend_serves(
        cls, supported_attention_backends: set[AttentionBackendEnum]
    ) -> bool:
        # A ring launch selects the splash backend globally, so every layer
        # that takes TORCH_SDPA (DiT and text encoder alike) runs it, as with
        # an explicit --attention-backend tpu_splash_attn, which the recipes
        # pass. Shapes its kernels do not cover, such as prompts up to 512
        # tokens and ragged causal attention, run SDPA.
        return AttentionBackendEnum.TORCH_SDPA in supported_attention_backends

    @classmethod
    def get_ring_capable_attention_backends(cls) -> tuple[str, ...]:
        # Rings by K/V all-gather; TPU has no p2p for the core ring backends.
        return (SPLASH_ATTN_BACKEND_NAME,)

    @classmethod
    def supports_safetensors_device_load(cls) -> bool:
        # safetensors rejects 'tpu:N'.
        return False

    @classmethod
    def prefers_head_slab_output_exchange(cls) -> bool:
        # torch_tpu relayouts a sequence-major staging copy around the
        # collective; dense head slabs keep (8, 128) tiles unpadded.
        return True

    @classmethod
    def supports_rank_subset_collectives(cls) -> bool:
        # torch_tpu launches a subgroup's collectives on every device of the
        # slice, so every rank has to issue them together.
        return False

    @classmethod
    def get_attn_backend_cls_str(
        cls,
        selected_backend: AttentionBackendEnum | None,
        head_size: int,
        dtype: torch.dtype,
    ) -> str:
        if selected_backend is AttentionBackendEnum.OOT:
            logger.info(
                "Using TPU Pallas splash attention backend (falls back to SDPA "
                "per shape, or entirely off TPU v7x)."
            )
            return _SPLASH_ATTN_BACKEND_CLS
        if selected_backend is AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3:
            # VDN-H3: the window softmax on the splash kernels, compiled per block.
            return _HYBRID_WINDOW_ATTN_H3_BACKEND_CLS
        return super().get_attn_backend_cls_str(selected_backend, head_size, dtype)

    def init_backend(self) -> None:
        super().init_backend()
        # Diffusion models build srt's MoE layers too (HunyuanImage-3's AR
        # backbone), and a diffusion worker never runs the srt platform's
        # init_backend: register the TPU MoE methods here as well.
        from sglang_tpu.quantization.moe import register_moe_quantization_methods

        register_moe_quantization_methods()

    @classmethod
    def _init_worker_process(cls) -> None:
        # Before the base class initializes the device, when libtpu reads
        # LIBTPU_INIT_ARGS (its env dump lists these flags).
        worker.apply_libtpu_flags()
        super()._init_worker_process()
        # The torch_tpu backend compiles static shapes only. The out-of-tree
        # compile path leaves dynamic=None, so keep a recompile for a new shape
        # static too.
        import torch._dynamo

        torch._dynamo.config.automatic_dynamic_shapes = False
        worker.install_runtime_patches()

    def configure_compile_cache(self) -> None:
        # torch_tpu persists XLA executables in AOTAutogradCache, whose key sees
        # neither the device assignment behind collectives, opaque Pallas kernel
        # sources nor the XLA flags: a stale hit can hang or ignore new flags.
        worker.configure_compile_cache()

    def get_compile_backend(self, mode: str | None = None) -> str:
        if mode is not None:
            logger.info_once(
                "torch.compile mode=%s is ignored by the torch_tpu backend.", mode
            )
        return super().get_compile_backend(mode)

    def prepare_spmd_region_wrapper(self) -> Callable | None:
        # torch_tpu splits a compiled graph at every collective and re-lays out
        # tensors at each split. Marking a region SPMD-safe keeps its
        # collectives in one program. A whole-DiT program needs too much
        # scratch, so only regions. The ranks must run identical programs: the
        # fused collectives otherwise hang or exchange the wrong data.
        tpu_dist = getattr(getattr(torch, "tpu", None), "distributed", None)
        spmd_safe = getattr(tpu_dist, "spmd_safe", None)
        if spmd_safe is None:
            # Older torch_tpu without spmd_safe: regions keep split collectives.
            logger.warning_once(
                "torch.tpu.distributed has no spmd_safe; regional-compile "
                "programs keep their collectives split."
            )
            return None

        # The region annotation is not part of the compile cache key; keep
        # persisted executables of the two region policies apart.
        append_compile_cache_key_tag("spmd-safe-regions-v1")
        return spmd_safe

    def apply_server_args_defaults(self, server_args) -> None:
        # Pipeline configs validate the parallel layout here, in the launcher,
        # before any worker installs its runtime patches.
        from sglang_tpu.multimodal_gen import wan_animate_2
        from sglang_tpu.multimodal_gen.minimax_h3 import image as minimax_h3_image

        wan_animate_2.install_config()
        minimax_h3_image.install_config()
        # The compile warmup layerwise-offloads the DiT, which TPU cannot run.
        if (
            server_args.is_arg_explicitly_set("offload_during_compile")
            and server_args.offload_during_compile
        ):
            logger.warning(
                "--offload-during-compile is not supported on TPU (the compile "
                "warmup cannot layerwise-offload the DiT); disabling it."
            )
        server_args.offload_during_compile = False
        # This process sizes requests and the warmup, and runs no worker init.
        from sglang.multimodal_gen.configs.pipeline_configs.lingbot_video_moe import (
            LingBotVideoMoEPipelineConfig,
        )

        if isinstance(server_args.pipeline_config, LingBotVideoMoEPipelineConfig):
            from sglang_tpu.multimodal_gen import lingbot_video_moe

            lingbot_video_moe.install_server_patches()

    def supports_teacache_with_torch_compile(self) -> bool:
        # Every TeaCache state update is a full XLA recompile under the
        # torch_tpu backend, up to the recompile limit.
        return False

    @classmethod
    def supports_vae_torch_compile(cls) -> bool:
        # Off for every VAE: the torch_tpu backend fails to compile the diffusers
        # AutoencoderKL decoder (torch_tpu 0.2.0rc4, libtpu 0.0.50: view() cannot
        # turn a channels-last [1, 512, 128, 128] activation into [1, 32, 262144]),
        # and the other VAEs are untested under it.
        return False

    @classmethod
    def supports_host_video_encoder(cls) -> bool:
        # A host copy of a TPU tensor waits for the ops that produce it.
        return True

    @classmethod
    def optimize_vae(cls, vae: torch.nn.Module) -> torch.nn.Module:
        vae = super().optimize_vae(vae)
        # The MiniMax-H3 video VAE's decode schedule (minimax_h3/decode.py) and
        # its quality-gated fast path (minimax_h3/vae_opt.py). Looked up only if
        # its module is loaded: other models never import it.
        h3 = sys.modules.get("sglang.multimodal_gen.runtime.models.vaes.minimax_h3")
        if h3 is not None and type(vae) is h3.MiniMaxH3VideoVAE:
            from sglang_tpu.multimodal_gen.minimax_h3 import decode as minimax_h3_decode
            from sglang_tpu.multimodal_gen.minimax_h3 import (
                vae_opt as minimax_h3_vae_opt,
            )

            minimax_h3_decode.install(vae)
            minimax_h3_vae_opt.install(vae)
        elif h3 is not None and type(vae) is h3.MiniMaxH3ImageVAE:
            # The image VAE's tile split and row-batched tile assembly.
            from sglang_tpu.multimodal_gen.minimax_h3 import (
                image_vae as minimax_h3_image_vae,
            )

            minimax_h3_image_vae.install(vae)
        # The Wan VAE's full-frame mid-block attention and opt-in decode options
        # (wan_vae.py), as the CUDA platform's maybe_optimize_wan_vae selects it.
        wan = sys.modules.get("sglang.multimodal_gen.runtime.models.vaes.wanvae")
        if wan is not None and isinstance(vae, wan.AutoencoderKLWan):
            from sglang_tpu.multimodal_gen import wan_vae

            wan_vae.install(vae)
        # The Qwen-Image 2.1 VAE's DupUp3D shortcuts (qwen_image21/vae.py).
        qwen21 = sys.modules.get(
            "sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage21"
        )
        if qwen21 is not None and isinstance(vae, qwen21.AutoencoderKLQwenImage21):
            from sglang_tpu.multimodal_gen.qwen_image21 import vae as qwen_image21_vae

            qwen_image21_vae.install(vae)
        return vae

    @classmethod
    def runs_dit_attention_eager_under_compile(cls) -> bool:
        # The TPU attention path traces, and a compiled DiT block must stay
        # one program (#1886); an eager attention island splits it.
        return False

    @classmethod
    def drain_device_queue_after_request(cls) -> bool:
        # Workaround for torch_tpu 0.2.0rc4 and 0.2.0: seeding torch.Generator("tpu")
        # does a blocking host-to-device copy that waits behind queued collectives.
        # Wan2.2-A14B's second warmup request hung with 7 of 8 ranks in that copy
        # while the 8th waited in a host all_reduce (4 of 4 runs; warm latency is
        # unchanged). test_diffusion_wan22_ti2v_5b.py seeds on the CPU for the same
        # copy; remove both once a TPU Generator seeds without blocking.
        return True

    @classmethod
    def fusion_barrier(cls, x: torch.Tensor) -> torch.Tensor:
        # Only a compiled XLA program fuses; in eager the barrier would copy x.
        if x.device.type != "tpu" or not torch.compiler.is_compiling():
            return x
        return torch.tpu.ops.optimization_barrier([x])[0]
