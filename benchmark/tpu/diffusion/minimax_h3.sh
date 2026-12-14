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
# Each layout's rows a device (the packed sequence's padding), tiling bounds and key grouping. At 1, 2 and 4 chips:
# SUM_VOUCH (the tried heads certified by their own softmax row sums), 160-row epilogue passes at 1 and 2 chips,
# whole-device query tiles over 1,024-key sub-blocks at 4 chips; at 1 and 2 chips the VAE decodes up to 4 units a call.
# At 4 chips a 5 s clip pads to the fewest rows that hold it: 2,048 a device at 864x480, 4,352 at 1280x704, 4,864 at
# 1344x768. The other counts (the generic walk) hold the lengths between: padded to one of those three they would leave
# a whole query tile of padding, up to 3x slower a step.
nnodes=1
node_args=()
case "${NUM_GPUS}" in
  2) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=19200
       SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=key_tile=4096+block_q=3840+block_kv_compute=1024+block_kv_compute_online=512+epilogue_rows=160+qkv_rows=480+mlp_rows=480
       SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE=1 SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH=1
       SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=4) ;;
  4) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=block_q=3840+key_tile=4096+block_kv_compute=1024+block_kv_compute_online=512+split_q_tiles=1+epilogue_rows=160+qkv_rows=480+mlp_rows=480
       SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE=1 SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH=1
       SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH=4) ;;
  8) layout=(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=1792,2048,2304,2560,3072,3584,3840,4352,4864
       SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=block_q=4864+key_tile=4608+block_kv_compute=512+block_kv_compute_online=512
       SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH=1) ;;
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
# - TEXT_WARMUP_LENGTHS: with padded text-path bucketing (patches.py), startup compiles one prompt per
#   text-encoder bucket (128, 256, 512), the 512-row token-refiner bucket, and every 128-row static_structure
#   bin for 1-434 tokens at the 1344x768, 5 s canvas (including singleton bins 50 at 2/4 TCs and 178 at 8 TCs);
#   each rank embeds only its own fixed-shape row shard (patches._embed_static_shard);
# - the video VAE's TPU decode (multimodal_gen/minimax_h3/vae_opt.py): x_embedder and proj_out in fp32, each ViT
#   block as five Pallas calls, each block torch.compiled;
# - TORCH_TPU_DEVICES_PER_HOST: the TensorCores each host runs ranks on;
# - IMAGEIO_FFMPEG_NO_PREVENT_SIGINT: imageio spawns ffmpeg without forking the multi-GB worker.
for knob in SGLANG_TPU_ENABLE_H3_MEGAKERNEL=1 SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE=1 \
    SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH=1 "${layout[@]}" \
    SGLANG_TPU_OPT_H3_TEXT_WARMUP_LENGTHS=49,50,128,178,256,384 \
    SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS=1 \
    SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS=1 SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE=1 \
    TORCH_TPU_DEVICES_PER_HOST=$((NUM_GPUS / nnodes)) IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1; do
  [[ -v "${knob%%=*}" ]] || export "${knob}"
done
# Enable per-entry MRB ready-cadence latency arcs and disable HLO call
# deduplication on the 2-, 4-, and 8-core layouts (pure scheduling and
# overlay-size accuracy, zero math change; single line so recipe parsers
# can eval it).
case "${NUM_GPUS:-}" in 2|4|8) export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+${LIBTPU_INIT_ARGS} }--xla_tpu_mrb_entry_ready_cadence_latency=true --xla_tpu_enable_deduplicated_calls=false" ;; esac
# torch.compile off (after launch.sh's --enable-torch-compile): the kernel replaces the blocks it compiles.
exec bash "$(dirname "$0")/launch.sh" --enable-torch-compile false ${node_args[@]+"${node_args[@]}"} "$@"
