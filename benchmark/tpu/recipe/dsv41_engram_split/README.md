# DeepSeek-V4.1 FP8 Engram: target forward split at the host Engram layer

Development branch `agentx/dsv41-fp8-engram-mixed`, on `agentx/dsv41-flash-v12`
(rebased on `fc573bc5d2`; TPU-validated at `684a2c24cb`, on `876d1037b1`).

## What it does

Recipe B (`deepseek_v41_flash_dspark_fp8_engram_mixed_c256`) keeps the FP8 Engram
table of Layer 1 in HBM and the one of Layer 14 in host RAM. Layer 14 is hashed
and packed on the host and uploaded every step, and a single compiled forward
cannot start until that upload lands.

`SGLANG_TPU_DSV41_ENGRAM_SPLIT=1` runs the target forward as two compiled
programs:

- **head**: embedding, mHC broadcast and layers `[0, 14)` (the HBM Engram layer).
  Returns the mHC carry `(residual (T,4,5120) bf16, pre (T,4) fp32)`.
- **tail**: layers `[14, 40)`, the final mHC head, norm and logits, resumed from
  the carry.

The shim dispatches the head, stages Layer 14 on the host while the head runs,
then dispatches the tail. Every forward mode (EXTEND, DECODE, TARGET_VERIFY,
IDLE) takes both programs over the same bucket set, so the split adds no
serving-time compiles.

For TARGET_VERIFY the draft tokens and the queued history commits are read
back with a non-blocking copy submitted *before* the head is queued
(`engram_host.stage_verify`), so the read waits only for the previous step and
the host hash, pack and upload overlap the head.

## Code map

| File | Role |
|---|---|
| `python/sglang/srt/models/deepseek_v4.py` | `_forward_layers_hc_pre_from_prev(initial_state=)`: resume the layer loop from an mHC state (default `None` is the old path). |
| `sglang_tpu/envs.py` | `SGLANG_TPU_DSV41_ENGRAM_SPLIT` (default off). |
| `sglang_tpu/models/deepseek_v41/engram_split.py` | Split plan and the configurations it refuses. |
| `sglang_tpu/models/deepseek_v41/engram_split_forward.py` | The traced head and tail. |
| `sglang_tpu/models/deepseek_v41/compile_policy.py` | `_forward_split`: head, deferred staging, tail; head/tail direct compile keys. |
| `sglang_tpu/models/deepseek_v41/engram_host.py` | Deferred staging of the split layer (`defer=`, `finish_deferred`, `discard_deferred`), early verify read. |
| `sglang_tpu/models/deepseek_v41/decoder_replay.py` | Passes `initial_state` through the decoder-replay wrapper. |
| `benchmark/tpu/recipe/configs/deepseek_v41_flash_agx/*engram_split_c256.py`, `*engram_mixed_083_c256.py` | Split on / off at `mem_fraction_static` 0.83. |

Supported only with `SGLANG_TPU_DSV41_ENGRAM_HBM=first`, no device history, no PP,
CP or two-batch overlap, DSpark capture layers and any decoder replay tail at or
after the split layer. Anything else is refused at startup with the reason.

## Results (v7x 2x2x1, 8 devices, DP8, same session `exp-9265iv98sh`)

c256, random 2048 in / 1024 out, 512 prompts, seed 1, both at 0.83:

| | split off | split on | change |
|---|---|---|---|
| Output tok/s | 15,177 | 17,304 | +14.0% |
| P90 ITL (ms) | 15.03 | 13.59 | −9.6% |
| Median ITL (ms) | 5.17 | 4.41 | −14.7% |
| Mean ITL (ms) | 8.68 | 7.56 | −12.9% |
| Accept length | 5.03 | 4.97 | |
| P90 TTFT (ms) | 10,620 | 11,186 | +5.3% |
| Warmup (374 calls) | 812 s | 963 s | +151 s |

- Greedy outputs of 4 fixed-token prompts × 64 tokens are identical, with the
  same acceptance. Smoke is correct.
- No new specialization after ready, split on or off.
- Decode trace (TP0, 6 steps): split off ≈28.5 ms per step with 3–4 ms device
  idle before the forward; split on ≈19.9 ms per step (head 6.5 ms, tail
  11.6 ms), head-to-tail gap ≈10 µs.
- KV pool: 0.83 gives `main_records[1]` 13,048,832 per DP rank, 8.8% below B at
  0.85 (14,304,512). The split itself does not change the pool. At 0.85 the
  unsplit B ran out of HBM in warmup, so 0.83 is the setting for both arms.
- One run per arm. Two split runs on another machine differed by 1.7%.

## Reproduce

```sh
falcon workflow exp submit -f benchmark/tpu/recipe/dsv41_engram_split/falcon_session.yaml
# when running: copy this directory to the pod, e.g. /tmp/engram_split, then
setsid nohup bash /tmp/engram_split/drive.sh > /tmp/drive.out 2>&1 < /dev/null &
# results in /tmp/tpu_logs/engram_split/run_{split,base}_prof/:
#   bench.txt, fixed_tokens.json, smoke.json, capture.status, xprof_cap/
python3 /tmp/engram_split/xplane_timeline.py <run>/xprof_cap/*TP-0-*/plugins/profile/*/*.xplane.pb
```

Copy the results out (e.g. to `$ARTIFACT_LOCAL_DIR`) before releasing the
session. One A/B takes about 1.5 h (weight load ≈21–24 min, warmup 13–16 min
per arm).

## Not done yet

- IDLE and DECODE forwards are covered by CPU tests only. On TPU only EXTEND
  and TARGET_VERIFY have been traced; check a run with an IDLE DP rank.
- The tail re-runs the prologue, so the DP-global id gather runs twice
  (`TODO(engram-split)` in `engram_split_forward.py`).
- The carry is not donated, so it holds extra HBM until the tail ends.
- `head_forward` takes only `input_embeds` and `pp_proxy_tensors`.
- P90 TTFT is 5% higher with the split; not analysed.
- One decode step in the split-on trace has a 10 ms gap after the head (first
  step of the capture); not explained.
