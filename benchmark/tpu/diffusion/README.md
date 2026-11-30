# Diffusion recipes on Cloud TPU (`torch_tpu`)

Launch recipes for `sglang.multimodal_gen` on one tpu7x 2x2x1 host (8 TensorCores, `--num-gpus` counts cores).
All recipes use the Pallas splash attention backend, torch.compile with the `tpu` backend, a TP-folded resident
text encoder, the highest TPU clock and a 65536 KiB scoped-VMEM limit for XLA fusions (`LIBTPU_INIT_ARGS`), the full
64 MiB of per-core VMEM on tpu7x (3% faster denoise on Z-Image-Turbo than without it); see `launch.sh`. The Wan
recipes compile per transformer block (`--regional-compile`), which keeps each block's collectives inside its program,
and run Ulysses across the two cores of a chip with a K/V all-gather ring across chips.

| Recipe | Model | Cores | Parallelism |
| :--- | :--- | :---: | :--- |
| `flux2_klein_4b.sh` | `black-forest-labs/FLUX.2-klein-4B` | 1 or 4 | Ulysses = cores (24 heads) |
| `flux2_dev.sh` | `black-forest-labs/FLUX.2-dev` | 8 | Ulysses = cores (48 heads) |
| `zimage_turbo.sh` | `Tongyi-MAI/Z-Image-Turbo` | 8 or 1 | Ulysses = cores (30 heads, padded to 32) |
| `wan22_ti2v_5b.sh` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | 8 | CFG 2 x Ulysses 2 x ring 2 |
| `wan22_a14b.sh` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | 8 | CFG 2 x Ulysses 2 x ring 2 |
| `ltx2.sh` | `Lightricks/LTX-2` | 8 | CFG 2 x Ulysses 4 |
| `pika_h3_flex.sh` | `Pika-Labs/Pika-H3-Flex` | 8 | Ulysses 8, LoRA adapters unmerged |
| `qwen_image21.sh` | `Qwen/Qwen-Image-2.1` | 1 or 8 | Ulysses = cores (32 heads) |
| `ltx25.sh` | `Lightricks/LTX-2.5-Diffusers` | 8 | Ulysses 8 (unguided, 32 heads) |

Override `NUM_GPUS`, `PARALLEL_ARGS`, `MODEL_ARGS`, `HOST` (default `127.0.0.1`) or `PORT` from the environment
(an empty `PARALLEL_ARGS`/`MODEL_ARGS` drops the recipe's flags). Flags in `LIBTPU_INIT_ARGS` are kept; the clock and
scoped-VMEM defaults are benchmark settings, added unless it sets them. Extra arguments are passed to the server,
e.g. `./ltx2.sh --warmup-resolutions 1280x720`.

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
| Wan2.2-TI2V-5B | T2V 1280x704, 121 frames, 20 steps | 8 | 10.1 s | 0.251 s | 3.9 s | 30.1 GB |
| Wan2.2-TI2V-5B | I2V 960x928 (from a square image), 121 frames, 20 steps | 8 | 11.8 s | 0.316 s | 4.1 s | 64.3 GB |
| Wan2.2-T2V-A14B | T2V 1280x720, 81 frames, 20 steps | 8 | 60.3 s | 2.77 s | 4.0 s | 68.8 GB |
| Wan2.2-T2V-A14B | T2V 1280x720, 81 frames, 40 steps | 8 | 115.6 s | 2.77 s | 4.0 s | 68.8 GB |
| Wan2.2-I2V-A14B | I2V 624x624, 81 frames, 20 steps | 8 | 18.4 s | 0.730 s | 1.9 s | 64.3 GB |
| LTX-2 | T2V+audio 1280x720, 121 frames, 40 steps | 8 | 27.2 s | 0.431 s | 7.4 s | 60.8 GB |
| Pika-H3-Flex | T2VA 1344x768, 5 s, 6 steps | 8 | 11.2 s | 1.14 s | 3.2 s | 83.4 GiB |
| Pika-H3-Flex | FL2VA 1344x768 (first frame), 5 s, 6 steps | 8 | 12.0 s | 1.29 s | 3.2 s | 84.1 GiB |
| Pika-H3-Flex | Ref2VA 1344x768 (2 images, video with audio), 5 s, 6 steps | 8 | 57.5 s | 5.65 s | 3.2 s | 93.0 GiB |
| Qwen-Image-2.1 | T2I 1024x1024, 40 steps | 8 | 1.31 s | 0.026 s | 0.16 s | 35.7 GB |
| Qwen-Image-2.1 | T2I 2048x2048, 40 steps | 1 | 24.2 s | | | 93.6 GB |
| Qwen-Image-2.1 | T2I 2048x2048, 40 steps | 8 | 5.19 s | 0.103 s | 0.59 s | 86.0 GB |
| Qwen-Image-2.1 | Edit 1024x1024, 40 steps | 8 | 1.79 s | 0.034 s | 0.16 s | 41.8 GB |
| LTX-2.5 † | T2V+audio 960x544, 121 frames, 8 steps | 8 | 6.3 s | 0.186 s | 2.7 s | 83.2 GB |
| LTX-2.5 † | T2V+audio 1280x704, 121 frames, 8 steps | 8 | 9.8 s | 0.248 s | 3.9 s | 84.7 GB |
| LTX-2.5 † | T2V+audio 1920x1088, 121 frames, 8 steps | 8 | 22.0 s | 0.563 s | 12.0 s | 87.4 GB |


## Example requests

`/v1/images/generations` returns the image; `size`, `num_inference_steps` and `guidance_scale` set the request.

```bash
curl -s -X POST http://localhost:30000/v1/images/generations -H "Content-Type: application/json" -d '{
  "prompt": "A cinematic portrait of a red panda astronaut floating in space, highly detailed",
  "size": "1024x1024", "num_inference_steps": 9, "guidance_scale": 0.0, "seed": 42, "response_format": "b64_json"
}' | python3 -c 'import base64, json, sys; open("out.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

`/v1/videos` queues a job and returns its `id`; poll `GET /v1/videos/{id}` until `status` is `completed`, then
download `GET /v1/videos/{id}/content`. Image-to-video requests (Wan2.2-I2V-A14B, Wan2.2-TI2V-5B) add
`"input_reference": "<path or URL>"`.

LTX-2 (`ltx2.sh`):

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A fluffy golden dog sits centered in frame against a soft pastel background, looking into the camera",
  "size": "1280x720", "num_frames": 121, "num_inference_steps": 40, "guidance_scale": 4.0, "seed": 42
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

Wan2.2-TI2V-5B (`wan22_ti2v_5b.sh`):

```bash
curl -s -X POST http://localhost:30000/v1/videos -H "Content-Type: application/json" -d '{
  "prompt": "A fluffy golden dog sits centered in frame against a soft pastel background, looking into the camera",
  "size": "1280x704", "num_frames": 121, "num_inference_steps": 20, "seed": 42
}'
```
