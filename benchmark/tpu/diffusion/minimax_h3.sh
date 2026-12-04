#!/usr/bin/env bash
# MiniMax-H3 (FL2VA: text- and first/last-frame-to-video with audio) on tpu7x with the DiT megakernel: each
# denoise step's 50 blocks as one Pallas call over Ulysses (sglang_tpu/multimodal_gen/minimax_h3/megakernel/),
# the blocks resident in bf16. NUM_GPUS counts TensorCores, two a chip:
#   ./minimax_h3.sh                  # 4 chips (one 2x2x1 host), Ulysses 8
#   NUM_GPUS=4 ./minimax_h3.sh       # 2 chips, Ulysses 4
#   NUM_GPUS=2 ./minimax_h3.sh       # 1 chip, Ulysses 2
# 8 chips are a 2x2x2 slice over two hosts: Ulysses 16 runs the 56 heads padded to 64, the added heads with zero
# weights. Start the recipe on both hosts with host 0's address; host 0 serves the HTTP API:
#   NUM_GPUS=16 NODE_RANK=0 DIST_INIT_ADDR=<host 0>:20000 ./minimax_h3.sh
#   NUM_GPUS=16 NODE_RANK=1 DIST_INIT_ADDR=<host 0>:20000 ./minimax_h3.sh
set -euo pipefail
export MODEL="${MODEL:-MiniMaxAI/MiniMax-H3}"
export NUM_GPUS="${NUM_GPUS:-8}"
export PARALLEL_ARGS="${PARALLEL_ARGS---ulysses-degree ${NUM_GPUS} --tp-size 1}"
export MODEL_ARGS="${MODEL_ARGS---model-variant fl2va --dit-cpu-offload false --dit-layerwise-offload false --use-fsdp-inference false --vae-cpu-offload false --performance-mode speed --warmup-mode off --disable-conditioning-cache}"
# Each layout's rows a device (the packed sequence's padding), tiling bounds and key grouping.
nnodes=1
node_args=()
case "${NUM_GPUS}" in
  2) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=19200 SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=key_tile=0+block_q=3840
       SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE=1) ;;
  4) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=block_q=3840+split_q_tiles=1 SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE=1) ;;
  8) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=4864 SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV=1) ;;
  16)
    layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=2432 SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV=1)
    nnodes=2
    node_args=(--nnodes 2 --node-rank "${NODE_RANK:?set NODE_RANK to 0 or 1}"
      --dist-init-addr "${DIST_INIT_ADDR:?set DIST_INIT_ADDR to host 0 address:port}") ;;
  *) echo "minimax_h3.sh: NUM_GPUS is 2, 4, 8 or 16 (1, 2, 4 or 8 chips)" >&2; exit 1 ;;
esac
# Each kept when already set:
# - STATIC_STRUCTURE: the kernel's loops shaped from each request's live length, with the levers that keep the bits;
# - VOUCH: from a request's second step, heads whose previous-step q/k peaks bound their scores also run at a fixed
#   max; each step checks its own peaks on the device and recomputes with the proven layers if a head is out;
# - TEXT_WARMUP_LENGTHS: startup compiles every prompt length of 1-128 tokens at the 1344x768, 5 s canvas;
#   SHARD_EMBEDDING: each rank then embeds only its own rows;
# - TORCH_TPU_DEVICES_PER_HOST: the TensorCores each host runs ranks on;
# - IMAGEIO_FFMPEG_NO_PREVENT_SIGINT: imageio spawns ffmpeg without forking the multi-GB worker.
for knob in SGLANG_TPU_ENABLE_H3_MEGAKERNEL=1 SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE=1 \
    SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH=1 "${layout[@]}" SGLANG_TPU_OPT_H3_TEXT_WARMUP_LENGTHS=1-128 \
    SGLANG_TPU_OPT_H3_SHARD_EMBEDDING=1 TORCH_TPU_DEVICES_PER_HOST=$((NUM_GPUS / nnodes)) \
    IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1; do
  [[ -v "${knob%%=*}" ]] || export "${knob}"
done
# torch.compile off (after launch.sh's --enable-torch-compile): the kernel replaces the blocks it compiles.
exec bash "$(dirname "$0")/launch.sh" --enable-torch-compile false ${node_args[@]+"${node_args[@]}"} "$@"
