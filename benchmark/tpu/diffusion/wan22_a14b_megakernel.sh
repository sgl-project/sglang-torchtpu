#!/usr/bin/env bash
# Wan2.2-T2V-A14B / I2V-A14B with the 40 DiT blocks of a forward run as one Pallas megakernel
# call (sglang_tpu/multimodal_gen/wan/megakernel) on tpu7x: CFG 2 x Ulysses (cores / 2), both
# experts resident, and the 1280x720, 81-frame, 40-step request warmed up at startup.
#   ./wan22_a14b_megakernel.sh                                          # 8 cores, CFG 2 x Ulysses 4
#   NUM_GPUS=4 ./wan22_a14b_megakernel.sh                               # CFG 2 x Ulysses 2 (2: CFG 2)
#   MODEL=Wan-AI/Wan2.2-I2V-A14B-Diffusers ./wan22_a14b_megakernel.sh   # I2V
#   NUM_GPUS=16 ./wan22_a14b_megakernel.sh --nnodes 2 --node-rank R --dist-init-addr HOST0:PORT
set -euo pipefail
export MODEL="${MODEL:-Wan-AI/Wan2.2-T2V-A14B-Diffusers}"
export NUM_GPUS="${NUM_GPUS:-8}"
export PARALLEL_ARGS="${PARALLEL_ARGS---cfg-parallel-size 2 --ulysses-degree $((NUM_GPUS / 2))}"
resident="--regional-compile --dit-layerwise-offload false --dit-cpu-offload false"
warmup="--disable-conditioning-cache --warmup-resolutions 1280x720 --warmup-num-frames 81 --warmup-steps 40"
export MODEL_ARGS="${MODEL_ARGS-${resident} ${warmup}}"
export SGLANG_TPU_ENABLE_WAN_MEGAKERNEL=1
# Kernel code layouts, each with the same output bits (sglang_tpu/envs.py); 0 drops one
# (UP_ROW_CHUNKS: 1, and it needs PIPELINED_EPILOGUES).
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_PIPELINED_EPILOGUES="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_PIPELINED_EPILOGUES:-1}"
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS:-8}"
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES:-1}"
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_ZERO_AHEAD="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_ZERO_AHEAD:-1}"
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_BOUNDS_CHECKS="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_BOUNDS_CHECKS:-1}"
export SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_SEMAPHORE_CHECKS="${SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_SEMAPHORE_CHECKS:-1}"
# XLA's relayout copies stay on the TensorCores (data movement only); launch.sh adds the clock
# and scoped-VMEM flags.
case " ${LIBTPU_INIT_ARGS:-} " in
  *" --xla_tpu_enable_offloading_copy_to_sparsecore="*) ;;
  *) LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+${LIBTPU_INIT_ARGS} }--xla_tpu_enable_offloading_copy_to_sparsecore=false" ;;
esac
export LIBTPU_INIT_ARGS
# On one chip (2 cores) the text encoder's weights stay in host memory and move to the TPU for
# each use, which leaves HBM for the 1280x720 VAE decode.
text_encoder_offload=false
case "${NUM_GPUS}" in 2) text_encoder_offload=true ;; esac
exec bash "$(dirname "$0")/launch.sh" --text-encoder-cpu-offload "${text_encoder_offload}" "$@"
