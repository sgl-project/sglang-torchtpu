# Raiden TPU disaggregation backend

`--disaggregation-transfer-backend tpu-sync` (the default on TPU; `raiden` is a
deprecated alias that resolves to `tpu-sync` with a warning) moves KV pages
between TPU prefill and decode hosts with the
[tpu-sync](https://github.com/google/tpu-sync) DMA engine — the TPU analogue of
the CUDA mooncake/nixl backends.

## How it works

Raiden is **consumer-pull**: decode reads KV from prefill (reverse of the
push-based RDMA backends). SGLang only does rendezvous over the existing ZMQ
rank sockets + HTTP bootstrap server; raiden owns the network transport, host
staging, D2H/H2D DMA, and completion tracking.

Per request (keyed by `bootstrap_room`): prefill `register_read`s its page
block-ids; decode pushes a pull request with its rank endpoint; prefill replies
with its block-ids + raiden endpoint + aux blob; decode issues `start_read`.
The decode sends the pull request only after it reserved the request's KV
pages, and the prefill holds the request in its bootstrap queue until that
request (or a reshard or pipeline request) arrives, so prefill KV is never
computed for a decode that has no pages for it.
Both sides bound that wait with `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`, each
counted from when it received the request: the prefill fails a room the decode
has not asked for, and the decode fails a room still waiting for the handshake
or for KV pages. Set it the same on both. A prefill that receives a pull,
reshard, or pipeline request for a room it has already failed answers with
`RAIDEN_ROOM_FAILED`, and the decode fails the room at once instead of holding
its pages until `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`.
Both sides drain `poll_stats_with_details()` in `poll()` — prefill frees on
`sent`, decode runs on `received`. Each settled transfer carries raiden's finish
time; on TPU the prefill's `prefill_transfer_kv_cache` stage ends there, not at
the later poll (`hardware_backend/tpu/patches.py`).
Cross-rank status first reduces to the minimum
over the complete attention-TP/CP group. If any rank fails, every Raiden poller
tombstones the room before a second reduction confirms that accepted native
I/O has drained on every rank; only then can the framework release KV pages.
Page ids come from `kv_to_page_indices` in token order and are raiden block ids
directly.

KV moves chunk by chunk: as each chunked-prefill step commits its pages the
prefill announces them, and the decode pulls each piece as soon as the host
staging pool can seat it, so only the last chunk's transfer is left after the prefill. The
closing message carries the aux blob and the remaining pages. A request keeps
one chunk in flight at a time, and pages the decode already holds from its own
prefix cache are never announced; a decode that already holds every page settles
the request on the closing message alone. A hybrid model's sliding-window pages
ride on the closing read, since the window is only settled when the prefill ends.

## Asymmetric attention TP (strided push-resharding)

When decode TP < prefill TP (e.g. 8TP (P) -> 4TP2DP (D)), a decode rank
holds a wider kv-head slice than any single prefill rank, so the whole-block pull
cannot place it. That case uses raiden's push-resharding, engaged per request
when a decode rank is fed by several prefill ranks: decode rank `r` is fed by prefill ranks
`r*ratio`(`ratio = src_tp // dst_tp`). The strided interleave lands on the decode
receiver, which then auto-H2Ds the assembled host staging into HBM.

Handshake (decode-initiated, data flows prefill→decode): `RESHARD_REQ` (decode
endpoint + blocks + tp) → `RESHARD_BLOCKS` (prefill blocks) → decode registers its
receiver plan → `RESHARD_READY` → prefill `d2h`-stages and `push_registered_plan`.
Schedules are built in `reshard_schedule.py` (unit-tested in
`test/manual/kv_transfer/test_reshard_schedule.py`). Requires `ratio` to divide
the total kv-head count evenly; the byte granule is one kv-head's contiguous K+V.

DP-attention replicas that co-locate on a decode host get distinct raiden control
ports via `base + 6*node_worker_rank`, where the node worker rank counts the
attention-TP ranks of every context-parallel, attention-DP, and system-DP
replica on the node (reduces to `base + 6*attn_tp_rank` for a single replica);
each rank owns 6 ports —
full-engine control/data, SWA-engine control/data, then GDN-state-engine
control/data.

## Hybrid sliding-window models

Hybrid-SWA models (e.g. gpt-oss) keep two KV pools with distinct page-id
spaces: full-attention layers in a full-size pool, sliding-window layers in a
smaller pool that only retains the attention window. One raiden transfer
applies a single block-id list to every tensor it wraps, so each rank runs a
second engine over the SWA sub-pool's layers. The full engine pulls the whole
sequence's pages; the SWA engine pulls just the window's pages, using the
per-side SWA page ids both schedulers already derive for `StateType.SWA`
(`_swa_payload` in prefill.py/decode.py). The extra block list and endpoint
ride in the existing `BLOCKS` reply.

Push-resharding runs the same two-engine split. `RESHARD_REQ` carries the
decode's SWA pages and its SWA transfer address alongside the full ones, and
`RESHARD_BLOCKS` carries the prefill's; each side then builds a second plan
over the SWA sub-pool with `_make_geometry(..., swa=True)`, which takes the
head-pair granule from the SWA tensor so the two pools may differ in dtype or
head_dim. The window is **never chunked** — it is settled only when the prefill
ends — so it always travels on the closing push, even when chunks already cover
every full-attention page. Completion is unchanged: `is_send_done` /
`is_recv_done` already require `swa:<room>` whenever a second engine exists.

## Hybrid linear-attention (GDN) models

`HybridLinearKVPool` registers only its full-attention layers on the full
engine; the `TpuMambaPool` conv and recurrent tensors (one row per state slot)
go on a third engine with `max_blocks=1`. Each side maps its request's
`StateType.MAMBA` slot through `TpuMambaPool.committed_row`, so prefill and
decode may use different checkpoint widths. The state row rides the `BLOCKS`
reply and is read as `state:<room>` alongside the whole read (or the closing
read of a chunked transfer); a full prefix hit still moves it, since state
cannot be rebuilt from cached KV. Push-resharding raises `NotImplementedError`
for these models; the pipeline transfer moves their state from a
tensor-parallel prefill (see "Tensor-parallel prefill to attention-DP
decode").

## Scope (v1)

Fused TPU KV pool (`pallas_tpu_rpa_v3`), MHA models (incl. hybrid
sliding-window at symmetric TP and under push-resharding, and hybrid GDN at
symmetric TP), MLA with KDA state (Kimi-K3) at symmetric TP, decode in
chunk-cache mode.
Symmetric attn TP uses the pull path; `dst_tp < src_tp` uses the
push-resharding path above. Needs `tpu_sync` built against the same `torch_tpu`
as this fork (tpu-sync `build.sh`). Not covered: MLA under push-resharding,
NSA, Mamba/GDN/KDA under push-resharding or between pipeline stages, speculative
draft KV, decode prefix-cache reuse, `dst_tp > src_tp` (the pipeline transfer
serves it from a tensor-parallel prefill; see "Tensor-parallel prefill of
per-head KV").

## Tunables (env)

| Env | Default | Meaning |
|-----|---------|---------|
| `SGLANG_RAIDEN_PIPELINE_TRANSFER` | `0` | named layer pools for a PP producer and a DP, TP, or matching-PP consumer; set to `1` on a decode that is not itself a pipeline. Set to `1` on both a tensor-parallel prefill and its attention-DP decode to move a split sparse-MLA pool and KDA state between them, or on both a tensor-parallel or attention-DP prefill of per-head KV and its decode of any attention TP |
| `SGLANG_RAIDEN_KV_PORT` | `31000` | base control port, kept clear of the default serving ports; local rank uses `base + 6*node_worker_rank` over every PP/CP/DP replica's TP ranks (data = `+1`, SWA engine control/data = `+2`/`+3`, GDN state engine control/data = `+4`/`+5`) |
| `SGLANG_RAIDEN_HOST_POOL_GB` | `64` | host staging budget in GiB per node, split across local ranks. Each rank sizes all of its engines together (see below). Each engine gets at least one slot; when one max-length transfer does not fit, it still gets one slot, over the budget, and logs a warning with both sizes |
| `SGLANG_TPU_RAIDEN_STAGING_LAYERS` | `8` | host layer buffers across the full-attention and SWA engines, split by their layer counts with at least one each (`8` gives Muse Spark 2 + 6). `0` keeps full mirrors, which asymmetric TP needs on prefill and decode |
| `SGLANG_RAIDEN_MAX_BLOCKS` | `0` (auto) | full-attention max pages/request; auto = `ceil(context_len/page_size)` |
| `SGLANG_RAIDEN_SWA_MAX_BLOCKS` | `0` (auto) | SWA max pages/request; auto includes one page for an unaligned window start |
| `SGLANG_RAIDEN_MAX_MODEL_LEN` | `8192` | fallback when `--context-length` is unset |
| `SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S` | `60` | raiden deadline of each KV chunk transfer (the closing read counts as a chunk; not the whole request; `SGLANG_RAIDEN_TIMEOUT_S` is a deprecated alias), set the same on prefill and decode: the prefill keeps a read registered for this long after announcing it and then releases its pages; a decode read that waited longer than this for a staging slot is failed instead of pulled |
| `SGLANG_RAIDEN_LISTENER_START_READ` | `1` | decode only: the listener thread starts a request's next read as soon as the prefill announces it, instead of waiting for the next scheduler poll; `0` starts reads only on the poll. Admission is unchanged and completion is still detected by the poll. Pipeline and resharded transfers are unaffected |
| `SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S` | `1` | decode only, with `SGLANG_RAIDEN_LISTENER_START_READ`: seconds between listener sweeps that settle finished reads and start queued chunks once the scheduler has gone that long without draining, so a stalled scheduler does not let queued chunks outwait the transfer deadline. Must be > 0 and below `SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S` |
| `SGLANG_RAIDEN_DYNAMIC_HOST_STAGING` | `1` | raiden seats each transfer in its own pages of the pool pinned at startup; resharding stages each plan in its own host blocks instead of shadowing the device KV pool. Setting `0` keeps fixed slots, where every transfer takes a whole max-length slot, and rejects asymmetric resharding, which needs per-transfer staging. Passed to raiden as `TPU_RAIDEN_DYNAMIC_HOST_STAGING`; that old name still works but is deprecated |
| `TPU_PREMAPPED_BUFFER_SIZE` | `4 GiB` (set by the TPU platform) | libtpu's premapped DMA buffer. Raiden builds that stage through libtpu's host allocator (full-mirror staging; tpu-sync before [49d29c0f](https://github.com/google/tpu-sync/commit/49d29c0fc07046bcda8640c3841c579665e93e24), including builds with PP pool resharding) carve each rank's host staging out of it, and staging past the buffer is DMA-mapped as each copy lands, which stalls the decode steps. Set it per rank above the rank's staging (`mirror_peak_bytes` in the `Raiden pipeline ready` line, about the rank's share of `SGLANG_RAIDEN_HOST_POOL_GB`; the pipeline warns when the buffer is smaller). Builds from 49d29c0f on DMA-map their staging when allocating it and do not draw on this buffer |

Each rank's budget sizes all of its engines together:

- The full-attention and SWA engines reuse the configured number of host layer
  buffers, so each engine's share of the budget follows its full-mirror size.
  GDN state engines keep full mirrors.
- Fixed slots (`SGLANG_RAIDEN_DYNAMIC_HOST_STAGING=0`, both matched-TP roles)
  take a whole slot in every engine, so the engines share one slot count.
- Dynamic staging lets shorter transfers share full-attention pages, while
  each still fills a whole window. SWA and state engines get eight slots per
  full-attention slot.
- No engine gets more slots than running requests plus
  `--disaggregation-decode-extra-slots`, since a rank cannot claim more, so
  staging RAM can stay below the budget.
- The `host staging` log line reports the plan, for example
  `slots=[24, 192] layers=[2, 6] of [16, 46]` for Muse Spark at TP16 on two
  hosts with the 64 GiB default budget, 8 layers, and at least 192 requests.

Pipeline and block-major transfers and `SGLANG_TPU_RAIDEN_STAGING_LAYERS=0`
keep full mirrors under the same 64 GiB default, so they get far fewer slots;
raise `SGLANG_RAIDEN_HOST_POOL_GB` for more concurrent transfers. Asymmetric TP
requires dynamic staging and `SGLANG_TPU_RAIDEN_STAGING_LAYERS=0` on prefill and
decode. The prefill learns the decode's TP only from its first request, so with
staging layers every such request fails with this instruction.

A decode rank issues a pull only while its host staging pool has the pages for it; requests past that stay in the transfer queue, in order, and are retried as pages free, so the pool does not have to hold a max-length transfer per running request. A pull that does not fit waits at the head of the queue, so smaller pulls cannot starve it. A request that waits in that queue for longer than `SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S` fails with that reason: its KV is gone from the prefill by then, so the pull is never sent.

The decode's `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` restarts at each chunk or closing announcement of a request, so it bounds how long the prefill goes quiet, not how long the whole transfer takes. A request with nothing announced yet still fails that long after the decode asked the prefill for its KV, and resharded and pipeline transfers always count it from then.

## Launch (one host each, equal TP)

```bash
# prefill
python -m sglang.launch_server --model-path <model> \
  --attention-backend pallas_tpu_rpa_v3 --page-size 64 \
  --disaggregation-mode prefill --disaggregation-transfer-backend tpu-sync \
  --host 0.0.0.0 --port 30001 --disaggregation-bootstrap-port 8998
# decode (points at prefill's bootstrap via the PD router)
python -m sglang.launch_server --model-path <model> \
  --attention-backend pallas_tpu_rpa_v3 --page-size 64 \
  --disaggregation-mode decode --disaggregation-transfer-backend tpu-sync \
  --host 0.0.0.0 --port 30002
```

Drive both through the standard SGLang PD router, same as mooncake.

## Testing

- Wire format / page mapping (host-only):
  `python -m pytest test/manual/kv_transfer/test_raiden_serde.py`
- Resharding schedule byte-math (host-only, proto mocked):
  `python -m pytest test/manual/kv_transfer/test_reshard_schedule.py`
- End-to-end correctness + throughput: TPU VM only;
  compare decode output token-for-token against a single-instance run.

## Pipeline-parallel prefill

A PP prefill transfers KV to an attention-DP decode, a tensor-parallel decode,
or a decode pipeline with the same stage count; set
`SGLANG_RAIDEN_PIPELINE_TRANSFER=1` on the decode when it is not itself a
pipeline. The producer uses attention TP=1 and
CP=1 (`--pp-size 8 --tp-size 1`); an eight-way attention-DP consumer uses
`--tp-size 8 --dp-size 8 --enable-dp-attention`, a tensor-parallel consumer
uses `--tp-size 8`, and a matching pipeline consumer uses
`--pp-size 8 --tp-size 1`.

A tensor-parallel consumer receives every source page split by kv-head:
each rank's engine lands its own head slice of every token, and rank 0
plans the one transfer that fills all ranks. A slice must be whole 32-bit
packs of the fused page, so BF16 KV takes any head count per rank and FP8
KV needs an even head count per rank. The rank-4 RPA-seq pool
(`[blocks, 2 * kv_heads, head_dim, page]`) keeps a head's K and V rows
adjacent, so each rank's slice is one contiguous run per page.

This path requires a tpu-sync with PP pool resharding: per-layer pool
pairing, sender-local pool indices on the wire, registered transfer ranks,
shared claims across destination pipeline stages, and per-destination strided
byte spans (one strided entry per page and destination rank). The strided
spans a tensor-parallel consumer needs are on tpu-sync main from
[120bab96](https://github.com/google/tpu-sync/commit/120bab966c3a6c360abc752cf55357ebeddb5b41);
with an older build each such transfer fails at planning. For
full throughput the controller also needs its own thread pool for worker
RPCs ([tpu-sync main 6b3e8206](https://github.com/google/tpu-sync/commit/6b3e8206f5a0f4ad7bf4717790bff4c8eb7e1c1c)):
a transfer coordinates every source stage, and on asyncio's default
executor concurrent transfers queue behind each other.
Each worker registers the full-attention and sliding-window layers it owns
as `fa.lN` and `swa.lN`. tpu-sync requires every layer of one engine to hold
the same number of blocks, so a worker with hybrid SWA memory wraps its
sliding-window layers in a second engine (control port `+2`, as on the TP
path) registered with a second controller on stage zero. The window pages of
the closing transfer and of each stage group move as a twin native transfer
`swa:<id>` on that engine, announced in the same READY, and a transfer settles
only once its twin has. By default the closing transfer and its twin move after
the prefill finishes. Full-attention and window page lists remain independent,
and a cached decode prefix is clipped from each layer's transfer.

### Tensor-parallel prefill to attention-DP decode

The same transfer serves a tensor-parallel prefill of a model whose KV pages
have no kv-head axis, so that every attention-TP rank holds each page whole:
the split sparse-MLA pool of GLM-5.3-Flash (`TpuSplitMLATokenToKVPool`), with
its KDA state. Set `SGLANG_RAIDEN_PIPELINE_TRANSFER=1` on both engines; the
prefill uses `--tp-size 8` and the decode
`--tp-size 8 --dp-size 8 --enable-dp-attention --enable-dp-lm-head`. Without
the variable a tensor-parallel prefill keeps the pull and push paths above.

- Pools are named by what the pool calls its buffers and by model layer:
  `mla.nope.lN`, `mla.rope.lN`, `dsa.idx.lN`, `dsa.raw.lN`, and `draft.` before
  those of a separate draft pool. Pages move whole. The prefill's ranks stripe
  them: page `i` of a request moves from rank `i % tp`, so the ranks' spans
  cover each page once and a decode worker receives one transfer from all of
  them. A rank with no page of a short request registers nothing in the store
  and settles with its state.
- The KDA state tensors go on the second engine as `gdn.conv.lN` and
  `gdn.ssm.lN` (control port `+4`, as on the pull path) and move as the twin
  transfer `state:<id>`. A prefill rank holds its heads' share of a request's
  state row and the decode worker the full-width row, so each rank's spans
  place its share of each independently sharded sub-block (query, key and
  value of a conv row, repeated per tap; the heads of a recurrent row) where
  `compute_mamba_state_slice_blocks` puts it. The bytes move by offset between
  tensors of different widths, so a worker refuses at startup a state tensor
  whose device layout does not keep a row's bytes in row-major order.
- The prefill also feeds a decode of its attention TP (`--tp-size 8`), with
  decode context parallelism (`--dcp-size 8`, `SGLANG_TPU_DCP_SHARDED_INDEX=1`)
  or without. A DCP decode holds the pages round robin, global page `g` on rank
  `g % 8` at its stripe page `g // 8`, so prefill rank `r` sends its pages to
  decode rank `r`; without DCP it sends them to every decode rank. The last
  page's raw rows go to every decode rank, and each prefill rank's share of
  the state row goes to the decode rank that holds the same heads.
- A DFlash draft (`draft.fa.lN`, per-head KV) moves with it, each prefill rank's
  heads of every page whole to the decode rank of its index. A DCP decode keeps
  the draft whole on every rank and paged at `page_size`, eight pages per
  widened target page, a block count of its own, so its draft pools go on the
  third engine (`pool_ring_engine.py`, which a raw ring would also take). The
  closing transfer's ring half `ring:<id>` then carries the draft's every page
  of the request, page `g` landing on the draft's page
  `full[g // 8] * 8 + g % 8`, and no other transfer carries the draft.
- The three overlap modes below are refused at startup. A decode that already
  holds every page of a request (a prefix cache) fails the request, since the
  state does not move without the pages.

### Tensor-parallel prefill of per-head KV

A tensor-parallel prefill of an MHA/GQA model (per-head `fa` pools, and their
`draft.`/`pdhid.` pools) feeds a decode of any attention TP: fan-in
(`--tp-size 8` into TP4 or attention DP), equal, or fan-out (TP4 into TP8).
Set `SGLANG_RAIDEN_PIPELINE_TRANSFER=1` on both engines. Every decode rank
bootstraps every prefill rank, and decode rank 0 coordinates one transfer from
all of them into every decode rank.

- Each prefill rank holds its heads' share of every page and sends its heads
  of every page to the decode ranks that hold them: one strided span per page
  and run of consecutive heads, in the request-global destination bytes.
- With fewer kv-heads than prefill ranks a head lives on several ranks. The
  k-th decode rank holding a head takes it from the (k mod replicas)-th
  prefill rank holding it, so every decode byte has one writer, as the
  controller requires, and the copies spread over the replicas. A prefill rank
  dealt no head (TP8 with two kv-heads into TP2) registers nothing.
- fp8 pages pack two heads into each 32-bit word, whose bytes interleave, so
  every rank's heads must be whole packs; a prefill rank holding half a pack
  (two kv-heads at TP8) is refused at startup, so serve such a model with a
  bf16 KV cache. A prefill whose pools mix per-head pages with pages every
  rank holds whole, per-head KV on pipeline stages of several ranks, a second
  engine for sliding-window layers, block-major bundles and the overlap modes
  are refused at startup.

### Attention-DP prefill

An attention-DP prefill (`--tp-size 8 --dp-size 8 --enable-dp-attention`,
`--dp-size 2` for attention TP 4, or a prefill of attention TP 1) feeds a
decode of any attention TP: TP8, TP4, or attention DP. Set
`SGLANG_RAIDEN_PIPELINE_TRANSFER=1` on both engines.

- Each DP rank serves its own requests and is a producer of its own, with its
  own controller (hosted by its attention-TP rank 0). A DP rank of attention
  TP 1 holds its requests' KV whole: it sends every head of every page to the
  decode ranks that hold them, its window pages on the second engine with
  hybrid SWA memory, and its full-width state rows cut into the decode ranks'
  shares. A DP rank of attention TP > 1 sends as a tensor-parallel prefill
  does (above), with the same limits.
- For each request a decode rank bootstraps only the DP rank that served it
  (by the request's prefill DP rank, as on the pull path), and decode rank 0
  coordinates the transfer at that rank's controller.
- A pipeline-parallel prefill with attention DP is refused at startup.

With `SGLANG_TPU_USE_BLOCK_MAJOR_KV=1` a worker holds one bundle per attention
group, every layer of a page in one row, and registers it as a single pool
`fa.l<first>+<count>` (`swa.l<first>+<count>`) so a page moves as one row. Such
a pipeline pairs only with a decode pipeline of the same stage layout; a DP or
TP decode of a pipeline prefill needs per-layer pools and refuses the flag at
startup, and a peer in the other layout fails every transfer on the layout
fingerprint. On the pull path every `CHUNK` and `BLOCKS` carries the prefill's
layout, and a decode in the other layout fails the room with that reason.
Push resharding (`dst_tp < src_tp`) slices per-layer heads and refuses a bundle.

Three opt-in modes overlap the hand-off with the prefill; all are set on the
prefill (`SGLANG_RAIDEN_PIPELINE_COORD_WORKERS` on the decode):

| Env var | Default | Meaning |
|---|---|---|
| `SGLANG_RAIDEN_PIPELINE_EARLY_PARTS` | `0` | full-attention pages final before the prefill ends (a cached prefix, finished chunks) move as their own transfers (`<room>.p<i>`) while the pipeline computes |
| `SGLANG_RAIDEN_PIPELINE_PART_PAGES` | `16` | minimum pages per early part; fewer ride the closing transfer |
| `SGLANG_RAIDEN_PIPELINE_STAGE_PARTS` | `0` | each group of stages moves its layers (`<room>.s<g>`) once its forwards of the final chunk complete, instead of after the last stage samples; the first token follows from the last stage |
| `SGLANG_RAIDEN_PIPELINE_STAGE_GROUP` | `1` | consecutive stages per group transfer |
| `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE` | `0` | each stage registers its share of the closing transfer when it launches the final chunk, the last stage once the PP loop has copied that forward's sampled tokens, so no stage waits for its result; the first token comes with the last stage's share; not with stage groups |
| `SGLANG_RAIDEN_PIPELINE_COORD_WORKERS` | `1` | decode threads coordinating transfers, one controller client each |

A stage group is fenced on a host copy of one element of its forward's
output: torch_tpu reports a tensor materialized once its buffer exists, before
the execution that writes the KV completes. Stage groups other than the first
name non-contiguous source ranks, which needs a tpu-sync planner that accepts
any subset of a controller's registered transfer ranks. Each early part and
stage group holds its own decode staging reservation.

With early close, the decode starts the transfer only once the last stage has
announced its share, after its forward, which needs every earlier stage's. A
request returning logprobs or a sampling mask, using a grammar or a KV
checksum, or still bootstrapping gets its first token at the result point.

Each worker owns one Raiden engine, and with hybrid SWA memory a second one for
its sliding-window layers. Pipeline stages share stage zero's controller for
each kind of engine; independent attention-DP workers each host their own.
Pool geometry and materialized TPU layouts must match between peers, and
prefill and decode must both use hybrid SWA memory or both run with
`--disable-hybrid-swa-memory`. Every pipeline stage needs at least one
full-attention layer and, with hybrid SWA memory, at least one sliding-window
layer. Speculative decoding is supported only on the decode, and only when its
draft has no separate KV pool and takes no draft hidden states from the
prefill.
Host staging uses bounded leases when the installed Raiden supports per-pool
staging, which hybrid SWA memory requires. Older PP-capable wheels use full
host mirrors; startup measures their
materialized block-major page layouts and bounds their
peak allocation, including a temporary replacement buffer, against each
rank's share of `SGLANG_RAIDEN_HOST_POOL_GB`. Over-budget mirrors are rejected;
reduce `--max-total-tokens` or increase the host budget to fit them. Shared-memory
mirrors (`RAIDEN_SHM_KEY`) are unsupported. Both modes limit concurrent
transfers before calling the coordinator.
A failed or aborted request retains its pages until native transfer completion
or atomic cancellation of an unclaimed source registration. A transfer the
controller rejects fails its request only, and the decode keeps that request's
pages until its engine settles the transfer or the native deadline passes. A stage whose
entire decode prefix is cached releases only its matching source stage after
the shared request has been claimed. If every stage hits its full prefix,
source pages remain reserved until the unclaimed registration expires
(`SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S`, 60 seconds by default).

The pipeline unit tests are in
`test/registered/unit/hardware_backend/tpu/test_raiden_pipeline.py`,
`test_raiden_pipeline_overlap.py`, `test_raiden_pipeline_rank4.py` and
`test_raiden_pipeline_swa.py`.
