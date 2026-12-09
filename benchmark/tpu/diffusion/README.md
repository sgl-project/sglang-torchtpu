# Diffusion recipes on Cloud TPU (`torch_tpu`)

Launch recipes for `sglang.multimodal_gen` on one tpu7x 2x2x1 host (8 TensorCores, `--num-gpus` counts cores).
All recipes use the Pallas splash attention backend, torch.compile with the `tpu` backend, a TP-folded resident
text encoder, the highest TPU clock and a 65536 KiB scoped-VMEM limit for XLA fusions (`LIBTPU_INIT_ARGS`), the full
64 MiB of per-core VMEM on tpu7x (3% faster denoise on Z-Image-Turbo than without it); see `launch.sh`. The Wan2.2
recipe compiles per transformer block (`--regional-compile`), which keeps each block's collectives inside its program,
and runs Ulysses across the two cores of a chip with a K/V all-gather ring across chips. The MiniMax-H3 recipe runs each
denoise step's DiT blocks as one Pallas megakernel call instead of compiled blocks, on 1, 2 or 4 chips of a host or on
8 chips of a 2x2x2 slice over two hosts.

| Recipe | Model | Cores | Parallelism |
| :--- | :--- | :---: | :--- |
| `flux2_klein_4b.sh` | `black-forest-labs/FLUX.2-klein-4B` | 1 or 4 | Ulysses = cores (24 heads) |
| `flux2_dev.sh` | `black-forest-labs/FLUX.2-dev` | 8 | Ulysses = cores (48 heads) |
| `zimage_turbo.sh` | `Tongyi-MAI/Z-Image-Turbo` | 8 or 1 | Ulysses = cores (30 heads, padded to 32) |
| `wan22_a14b.sh` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | 8 | CFG 2 x Ulysses 2 x ring 2 |
| `ltx2.sh` | `Lightricks/LTX-2` | 8 | Ulysses 8 (32 heads) |
| `pika_h3_flex.sh` | `Pika-Labs/Pika-H3-Flex` | 8 | Ulysses 8, LoRA adapters unmerged |
| `qwen_image.sh` | `Qwen/Qwen-Image`, `Qwen/Qwen-Image-Edit-2511`, `FireRedTeam/FireRed-Image-Edit-1.1` | 1 or 8 | Ulysses = cores (24 heads) |
| `lingbot_video_moe.sh` | `robbyant/lingbot-video-moe-30b-a3b` | 8 | Ulysses 8, serial CFG |
| `wan_animate_2.sh` | `Wan-AI/Wan2.2-Animate-2-14B-Diffusers`, `Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers` | 8 | Ulysses 8 (base: CFG branches serial) |
| `qwen_image21.sh` | `Qwen/Qwen-Image-2.1` | 1 or 8 | Ulysses = cores (32 heads) |
| `vdn_h3.sh` | `OpenVDN/vdn-minimax-h3` | 8 | Ulysses 8 (`hybrid_window_attn_h3`) |
| `minimax_h3.sh` | `MiniMaxAI/MiniMax-H3` | 2, 4, 8 or 16 (two hosts) | Ulysses = cores, DiT megakernel (56 heads, padded to 64 at 16) |
| `joy_echo.sh` | `jdopensource/JoyAI-Echo` | 8 | Ulysses 8 (unguided, 32 heads) |
| `ltx23.sh` | `Lightricks/LTX-2.3` | 8 | Ulysses 8 (32 heads) |
| `ltx25.sh` | `Lightricks/LTX-2.5-Diffusers` | 8 | Ulysses 8 (unguided, 32 heads) |
| `hunyuan_image3.sh` | `tencent/HunyuanImage-3.0-Instruct` | 8 | TP 8 |
| `ideogram4.sh` | `ideogram-ai/ideogram-4-fp8` | 8 | Ulysses 8 (18 heads, padded to 24), per-block compile; conditional and unconditional DiTs in turn |

Override `NUM_GPUS`, `PARALLEL_ARGS`, `MODEL_ARGS`, `HOST` (default `127.0.0.1`) or `PORT` from the environment
(an empty `PARALLEL_ARGS`/`MODEL_ARGS` drops the recipe's flags). Flags in `LIBTPU_INIT_ARGS` are kept; the clock and
scoped-VMEM defaults are benchmark settings, added unless it sets them. Extra arguments are passed to the server,
e.g. `./ltx2.sh --warmup-resolutions 1280x704`. `SGLANG_DIFFUSION_WAN_VAE_DECODE_CHUNK_FRAMES=5 ./wan22_a14b.sh` decodes
the Wan VAE five latent frames per decoder call after the first frame, instead of one.

## Performance

tpu7x 2x2x1, torch_tpu 0.2.0 (rows marked † use 0.2.1.dev20261028201649, main's pin), libtpu 0.0.50, steady-state request (the first two requests compile and warm up), seed 42. E2E and peak HBM come from a default run;
denoise step and VAE decode from a run with `SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=1`, which synchronizes the device at
stage boundaries (otherwise queued denoising work is counted in the decode stage).

| Model | Request | Cores | E2E | Denoise step | VAE decode | Peak HBM / core |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| FLUX.2-klein-4B | T2I 1024x1024, 4 steps | 1 | 0.43 s | 0.075 s | 0.10 s | 24.8 GB |
| FLUX.2-klein-4B | T2I 1024x1024, 4 steps | 4 | 0.32 s | 0.047 s | 0.10 s | 19.2 GB |
| FLUX.2-dev | T2I 1024x1024, 50 steps | 8 | 6.0 s | 0.113 s | 0.09 s | 78.3 GB |
| FLUX.2-dev | T2I 2048x2048, 50 steps (tiled VAE decode) | 8 | 21.1 s | 0.390 s | 1.0 s | 81.7 GB |
| Z-Image-Turbo | T2I 1024x1024, 9 steps | 1 | 0.97 s | 0.094 s | 0.10 s | 29.2 GB |
| Z-Image-Turbo | T2I 1024x1024, 9 steps | 8 | 0.36 s | 0.026 s | 0.10 s | 22.4 GB |
| Wan2.2-T2V-A14B | T2V 1280x720, 81 frames, 20 steps | 8 | 60.3 s | 2.77 s | 4.0 s | 68.8 GB |
| Wan2.2-T2V-A14B | T2V 1280x720, 81 frames, 40 steps | 8 | 115.6 s | 2.77 s | 4.0 s | 68.8 GB |
| Wan2.2-I2V-A14B | I2V 624x624, 81 frames, 20 steps | 8 | 18.4 s | 0.730 s | 1.9 s | 64.3 GB |
| LTX-2 † | T2V+audio 1280x704, 121 frames, 40 steps, one-stage | 8 | 31.1 s | 0.489 s | 8.5 s | 63.1 GB |
| Pika-H3-Flex | T2VA 1344x768, 5 s, 6 steps | 8 | 11.2 s | 1.14 s | 3.2 s | 83.4 GiB |
| Pika-H3-Flex | FL2VA 1344x768 (first frame), 5 s, 6 steps | 8 | 12.0 s | 1.29 s | 3.2 s | 84.1 GiB |
| Pika-H3-Flex | Ref2VA 1344x768 (2 images, video with audio), 5 s, 6 steps | 8 | 57.5 s | 5.65 s | 3.2 s | 93.0 GiB |
| Qwen-Image | T2I 1328x1328, 50 steps | 1 | 29.0 s | | | 70.1 GB |
| Qwen-Image | T2I 1328x1328, 50 steps | 8 | 8.9 s | 0.172 s | 0.22 s | 70.1 GB |
| Qwen-Image-Edit-2511 | Edit 1024x1024, 40 steps | 8 | 8.2 s | | | 64.8 GB |
| LingBot-Video-MoE 30B-A3B | T2V 480x480, 81 frames, 40 steps, CFG 6 | 8 | 12.0 s | 0.266 s | 0.88 s | 61.0 GB |
| Wan2.2-Animate-2-14B | 576x1024 budget, 24 driving frames (one clip), 40 steps | 8 | 23.6 s | 0.524 s | in loop | 43.0 GB |
| Wan2.2-Animate-2-14B | 640x800 budget, 64 driving frames (two clips), 40 steps | 8 | 55.9 s | | in loop | 42.9 GB |
| Wan2.2-Animate-2-14B | 720x1280 budget, 24 driving frames (one clip), 40 steps | 8 | 49.3 s | | in loop | 46.0 GB |
| Wan2.2-Animate-2-14B-Distilled | 576x1024 budget, 24 driving frames (one clip), 10 steps | 8 | 5.4 s | 0.27 s | in loop | 43.0 GB |
| Wan2.2-Animate-2-14B-Distilled | 640x800 budget, 64 driving frames (two clips), 10 steps | 8 | 11.1 s | | in loop | 42.9 GB |
| Wan2.2-Animate-2-14B-Distilled | 720x1280 budget, 64 driving frames at 24 fps (96 frames, two clips of 81), 10 steps | 8 | 37.6 s | | in loop | 56.8 GB |
| Qwen-Image-2.1 | T2I 1024x1024, 40 steps | 8 | 1.31 s | 0.026 s | 0.16 s | 35.7 GB |
| Qwen-Image-2.1 | T2I 2048x2048, 40 steps | 1 | 24.2 s | | | 93.6 GB |
| Qwen-Image-2.1 | T2I 2048x2048, 40 steps | 8 | 5.19 s | 0.103 s | 0.59 s | 86.0 GB |
| Qwen-Image-2.1 | Edit 1024x1024, 40 steps | 8 | 1.79 s | 0.034 s | 0.16 s | 41.8 GB |
| VDN-H3 | T2VA 1344x768, 4 s, 8 NFE | 8 | 24.3 s | 1.20 s | 2.7 s | 82.3 GB |
| VDN-H3 | T2VA 1344x768, 14 s, 8 NFE | 8 | 54.5 s | 4.01 s | 9.0 s | 89.2 GB |
| JoyAI-Echo † | T2V+audio 832x480, 89 frames, 8 steps | 8 | 4.7 s | 0.172 s | 1.3 s | 59.1 GB |
| JoyAI-Echo † | T2V+audio 1280x704, 121 frames, 8 steps | 8 | 10.3 s | 0.301 s | 4.8 s | 65.4 GB |
| LTX-2.3 † | T2V+audio 1280x704, 121 frames, 30 steps, one-stage | 8 | 35.6 s | 0.975 s | 3.9 s | 66.0 GB |
| LTX-2.5 † | T2V+audio 960x544, 121 frames, 8 steps | 8 | 6.3 s | 0.186 s | 2.7 s | 83.2 GB |
| LTX-2.5 † | T2V+audio 1280x704, 121 frames, 8 steps | 8 | 9.8 s | 0.248 s | 3.9 s | 84.7 GB |
| LTX-2.5 † | T2V+audio 1920x1088, 121 frames, 8 steps | 8 | 22.0 s | 0.563 s | 12.0 s | 87.4 GB |
| HunyuanImage-3.0-Instruct | T2I 1024x1024, 50 steps | 8 | 33.8 s | 0.665 s | 1.5 s | 57.7 GB |
| HunyuanImage-3.0-Instruct | Edit 1024x1024 (one reference image), 50 steps | 8 | 37.4 s | 0.738 s | 1.5 s | 57.7 GB |
| Ideogram 4 (FP8) | T2I 1024x1024, 20 steps, guidance 7 | 8 | 1.7 s | 0.074 s | 0.09 s | 49.7 GB |
| Ideogram 4 (FP8) | T2I 1536x1024, 20 steps, guidance 7 | 8 | 2.3 s | 0.100 s | 0.14 s | 55.7 GB |
| Ideogram 4 (FP8) | T2I 2048x2048, 20 steps, guidance 7 | 8 | 6.2 s | 0.279 s | 0.36 s | 84.9 GB |

Wan-Animate-2 rows use the CI inputs of `wan2_2_animate_2_14b_ref2v` (a 9:16 reference image and a 480x832 driving
video at 16 fps, clip_len 37); the 64-frame video is that video looped. Each clip is VAE-decoded inside the denoising
stage. The base checkpoint's denoise step (both CFG branches) is the difference of a synced 8-step and 40-step
request; the distilled one is its 10-step request less the same per-request work (VAE, CLIP, reference pass).


## Example requests

`/v1/images/generations` returns the image; `size`, `num_inference_steps` and `guidance_scale` set the request.

```bash
curl -s -X POST http://localhost:30000/v1/images/generations -H "Content-Type: application/json" -d '{
  "prompt": "A cinematic portrait of a red panda astronaut floating in space, highly detailed",
  "size": "1024x1024", "num_inference_steps": 9, "guidance_scale": 0.0, "seed": 42, "response_format": "b64_json"
}' | python3 -c 'import base64, json, sys; open("out.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

HunyuanImage-3.0-Instruct (`hunyuan_image3.sh`) also edits: `/v1/images/edits` takes the reference images as
`image[]` parts (repeat it for several) and the defaults are 50 steps at guidance 2.5.

```bash
curl -s http://localhost:30000/v1/images/edits -F model=tencent/HunyuanImage-3.0-Instruct \
  -F 'prompt=Change the background to a quiet seaside town; preserve the subject.' \
  -F 'image[]=@reference.png' -F size=1024x1024 -F seed=42 -F response_format=b64_json \
  | python3 -c 'import base64, json, sys; open("out.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

Ideogram 4 (`ideogram4.sh`) takes its prompt as a structured JSON caption, the format of Ideogram's prompting guide:

```bash
curl -s -X POST http://localhost:30000/v1/images/generations -H "Content-Type: application/json" -d '{
  "prompt": "{\"high_level_description\":\"A hand-painted wooden sign outside a small coffee shop that reads \\\"OPEN 7AM - 3PM, FRESH CROISSANTS\\\" in soft morning light.\",\"style_description\":{\"aesthetics\":\"warm, inviting, rustic\",\"lighting\":\"soft golden morning sunlight from the left\",\"photo\":\"eye-level, 50mm lens, shallow depth of field\",\"medium\":\"photograph\",\"color_palette\":[\"#8B5A2B\",\"#F5E6C8\",\"#B5523B\",\"#4F7942\",\"#2F2F2F\"]},\"compositional_deconstruction\":{\"background\":\"A red brick wall of a small cafe with a window, potted plants on the sidewalk.\",\"elements\":[{\"type\":\"obj\",\"bbox\":[150,200,850,800],\"desc\":\"A hand-painted wooden sign hanging from a black iron bracket.\"},{\"type\":\"text\",\"bbox\":[300,260,480,740],\"text\":\"OPEN 7AM - 3PM\",\"desc\":\"Cream hand-painted serif lettering on the sign.\"},{\"type\":\"text\",\"bbox\":[520,260,700,740],\"text\":\"FRESH CROISSANTS\",\"desc\":\"Smaller cream hand-painted lettering below.\"},{\"type\":\"obj\",\"bbox\":[700,50,1000,300],\"desc\":\"Terracotta pots with green plants on the pavement.\"}]}}",
  "size": "1024x1024", "seed": 42, "response_format": "b64_json"
}' | python3 -c 'import base64, json, sys; open("out.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

Prompts take up to 2048 tokens. The DiT's packed rows (prompt plus image tokens) pad to a multiple of 512, so an image
size has up to four prompt buckets: the first prompt of a new bucket compiles the blocks for it once (13 to 15 s at
1024x1024), and a new prompt length inside a bucket served before adds about 3 s once.

`/v1/videos` queues a job and returns its `id`; poll `GET /v1/videos/{id}` until `status` is `completed`, then
download `GET /v1/videos/{id}/content`. Image-to-video requests (Wan2.2-I2V-A14B) add
`"input_reference": "<path or URL>"`.

LTX-2 (`ltx2.sh`):

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A street musician with a beard strums an acoustic guitar and sings a cheerful folk song on a busy city sidewalk at dusk, people walking past, his fingers moving on the strings, warm streetlights, clear vocals and guitar.",
  "size": "1280x704", "num_frames": 121, "num_inference_steps": 40, "guidance_scale": 4.0, "seed": 42
}'
```

Pika-H3-Flex (`pika_h3_flex.sh`) takes MiniMax-H3's video request with its six steps (the default); `fl2va` adds
a `keyframe` image condition, and `ref2va` needs `--model-variant ref2va` and `reference` conditions:

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A street musician plays an acoustic guitar on a busy sidewalk at dusk, people walking past under warm city lights",
  "task": "t2va", "conditions": [], "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
  "num_inference_steps": 6, "seed": 42
}'
```

LingBot-Video-MoE (`lingbot_video_moe.sh`) takes the structured JSON caption of
[docs/cookbook/diffusion/LingBot-Video](../../../docs/cookbook/diffusion/LingBot-Video/LingBot-Video-MoE.mdx)
as the `prompt`, with `"size": "480x480", "num_frames": 81, "fps": 16`.

VDN-H3 (`vdn_h3.sh`) takes MiniMax-H3's video request at its eight DiT forwards:

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A skateboarder does a kickflip down a set of concrete stairs in a sunny city plaza, the camera tracks alongside him",
  "task": "t2va", "conditions": [], "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 4},
  "num_inference_steps": 8, "quality": "lossless", "seed": 42
}'
```

Wan2.2-T2V-A14B (`wan22_a14b.sh`):

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A skateboarder in a red hoodie carves down a sunlit concrete bowl, kicks off the coping into a high air, grabs the board and lands smoothly as dust swirls; tracking camera, golden hour, with the clack of the board and wind.",
  "size": "1280x720", "num_frames": 81, "num_inference_steps": 40, "guidance_scale": 4.0, "seed": 42
}'
```

Wan2.2-Animate-2-14B (`wan_animate_2.sh`; `input_reference` is the image to animate, `video_path` the motion video
the server reads, and `size` a pixel-area budget the output fits at the image's aspect ratio):

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "a person dancing", "input_reference": "/path/to/reference.png", "video_path": "/path/to/motion.mp4",
  "size": "640x800", "clip_len": 37, "fps": 16, "seed": 42
}'
```
