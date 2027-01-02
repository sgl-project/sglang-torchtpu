# Muse Spark on TPU v7 with PP8 prefill and two TP8 decoders

Use three workers in one low-latency cluster, each on its own TPU v7 host with
eight logical devices (four chips). Run the client and MiniLB on the same host
as each other. MiniLB is an experimental debugging frontend. Keep the worker
ports on a trusted network. Both worker commands use the TPU platform
clock settings.

## Prepare each worker

Use the Muse PP8 and TPU Raiden worker image on the three TPU hosts. Start
each process in a clean Bash environment from this directory. The client
host needs the MiniLB from this revision of the gateway. Check that
`python3 -m sglang_router.launch_router --help` lists both
`--mini-lb-policy` and `session_affinity`. The PyPI `sglang-router==0.3.2`
wheel in the stock TPU image lacks this option. The in-tree gateway uses
the same version string, so check the command line as well as the version.

- Set `MODEL_PATH` to the local `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`
  snapshot and `DRAFT_PATH` to the corresponding [windowed draft](../windowed_draft.py)
  for `RadixArk/Muse-Spark-Open-DFlash2`. Keep all workers on the same revisions.
- Set `SGLANG_HOST_IP` to this worker's routable IP. Allow the client to reach
  HTTP ports 30001 on prefill and 30002 on decode. The workers need prefill
  bootstrap port 8998 and inter-worker Raiden ports 31000 through 31047.
- Check host RAM before starting. HiCache requests 80 GiB per prefill rank
  and 100 GiB per decode rank. Raiden staging budgets are 128 GiB on the
  prefill host and 40 GiB per decode host. Allow space for loading weights.

## Serve and check real output

Run one command per worker in a fresh process.

```bash
# Prefill host
bash run.sh serve prefill
```

```bash
# Each decode host
bash run.sh serve decode
```

Wait for all workers to pass health checks. On the client host, set
`PREFILL_URL`, `DECODE_A_URL` and `DECODE_B_URL` to their HTTP origins with
ports. Use distinct decode origins and omit trailing slashes.

```bash
bash run.sh serve router
```

For a containerized router, build `docker/gateway.Dockerfile` from the same
repository revision. Its entry point runs the router directly. The following
command mirrors the base [router arguments](router.sh) on a Linux client
host. Set `ROUTER_IMAGE` to the built image digest and export the three URLs.

```bash
docker run --rm --network host \
  -e SGLANG_MINI_LB_DECODE_SESSION_AFFINITY=1 \
  -e SGLANG_MINI_LB_DECODE_LOAD_METRIC=decode_resident_kv \
  -e SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER=1.25 \
  -e SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS=60 \
  -e SGLANG_MINI_LB_LOAD_POLL_INTERVAL_SECS=0.5 \
  -e SGLANG_TIMEOUT_KEEP_ALIVE=900 \
  "$ROUTER_IMAGE" --pd-disaggregation --mini-lb \
  --mini-lb-policy session_affinity --request-timeout-secs 1800 \
  --prefill "$PREFILL_URL" 8998 --decode "$DECODE_A_URL" \
  --decode "$DECODE_B_URL" --host 127.0.0.1 --port 30000
```

Send requests to `http://127.0.0.1:30000/v1/chat/completions`. Pass a stable
`X-Correlation-ID` for each conversation. Give separate conversations their
own IDs. Omit `X-Routing-Key` when using the correlation ID for affinity.
MiniLB polls every 0.5 seconds and uses resident KV load on decode.

The [shared settings](common.sh) keep the draft weights in BF16 and leave
draft KV at the engine default, which follows the FP8 E4M3 target KV dtype.
[Prefill](prefill.sh) uses 8,192-token chunks with asynchronous depth five.
[Decode](decode.sh) uses four running requests per host. Changing the stage
partition on one side requires the same update on the other side.

## Run the AgentX performance workload

Use fresh workers for synthetic acceptance. On the prefill host run
`bash run.sh agentx prefill` and on each decode host run
`bash run.sh agentx decode`. Keep the [router](router.sh) command unchanged.
Use the AgentX harness with thinking enabled and standard verification. Width
eight includes the bonus token, so the [golden acceptance curve](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/golden_al_distribution/muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default.yaml#L9-L18)
uses seven proposals and an expected acceptance length of 4.05. Reserve
`serve` mode for model evaluation and ordinary requests.

## Compare scheduling policies

The default uses FCFS and immediate rejection when the pool is overloaded.
For an image that also contains [LPF](https://github.com/sgl-project/sglang-torchtpu/pull/3156)
and [bounded prefill admission](https://github.com/sgl-project/sglang-torchtpu/pull/3280),
pass `--tuned` immediately after `run.sh` on all four processes, for example
`bash run.sh --tuned serve router`. This changes worker scheduling to LPF
and lets up to 100 requests wait up to 1,200 seconds for a new prefill load
sample. A comparison of the two modes measures both changes together.

Run `python3 -B -m unittest -v test_recipe.py` here for a local command
check. This test records arguments in a temporary directory and uses no TPU.
