# GCS HiCache on TPU

HiCache first looks for a cached prompt prefix in TPU memory and host RAM.
It then checks whether Google Cloud Storage (GCS) has more pages that
extend that prefix. HiCache loads matching pages into host RAM for the TPU
to reuse. Prefill servers with the same model and cache layout can share
these pages across hosts and restarts.

## Before you start

Build the experimental [Rust extension](../../rust/gcs/README.md) for the
[TPU plugin](../../README.md#gcs-hicache). GCS HiCache does not support
decode servers, pipeline parallelism (`pp_size > 1`), the unified storage key
scheme or MLA sidecar pools.

Grant permission to create, get, delete and list objects. At startup, HiCache
writes a temporary object, checks its metadata, reads it back and deletes it.
The probe skips listing, so startup can succeed even if garbage collection
(GC) lacks permission to list objects.

## Settings

Pass these options in `--hicache-storage-backend-extra-config`.

| Key | Default | Meaning |
|---|---|---|
| `gcs_uri` | Required | Dedicated deployment prefix such as `gs://BUCKET/kv/NAMESPACE/HASH`. Bucket roots and rank placeholders are rejected. |
| `gcs_max_gb` | Required | Target size for the shared namespace in GiB. Use a positive integer. |
| `gcs_num_shards` | `16` | Integer from 1 to 100. All servers sharing a prefix must use the same count. |
| `gcs_gc_interval_sec` | `900` | Length of each access log and GC window in seconds. Use a positive integer. |

Give each deployment its own prefix. If you reuse a prefix after changing
model weights, HiCache can return stale KV pages without warning. Have your
launch script compute `HASH` from the checkpoint revision, load format,
adapter, positional encoding, KV dtype and scales, page size, pool layout,
parallelism and shard count.

Servers that share a prefix must use the same values, capacity target and
GC interval. If you change the shard layout, switch to a new prefix.
Existing objects stay under the old one.

## Launch a server

This example uses Muse NVFP4 on one TP8 host.

    export SGLANG_PLATFORM=tpu
    export SGLANG_TPU_UNIFIED_KV_POOL=0           # L3 needs the separate SWA pool; the unified SWA pool is not supported
    export SGLANG_TPU_KV_PACK_HEADS=1             # the layout measured with GCS L3

Add these flags to your model and parallelism settings with `--page-size 256`.

    --enable-hierarchical-cache --hicache-storage-backend gcs --hicache-io-backend raiden --hicache-mem-layout page_first_fused \
    --hicache-write-policy write_through --hicache-storage-prefetch-policy wait_complete \
    --hicache-ratio 2 --swa-full-tokens-ratio 0.125 \
    --enable-cache-report --hicache-storage-backend-extra-config \
    '{"gcs_uri": "gs://BUCKET/kv/NAMESPACE/HASH", "gcs_max_gb": 512}'

By default, HiCache saves only the last window of sliding-window attention
(SWA) pages for each node it backs up to GCS. Set
`SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP` to `0` to save every SWA page
or `1` to save only the tail. An explicit setting stays in effect if you
switch backends.

## Verify a restore

1. Check the startup log for `HiCache GCS transport: gs://BUCKET/...`. If the
   Raiden layout is unavailable, reads use a temporary buffer and a host copy.
2. Choose a multiple of 256 for N. Send N+1 token IDs to `/generate` with
   `{"input_ids": IDS, "sampling_params": {"max_new_tokens": 32, "temperature": 0}}`.
   Save `output_ids` and wait for the object count to stabilize.
3. Run `curl -X POST localhost:30000/flush_cache` to clear TPU and host memory.
   Repeat the request. Expect `meta_info.cached_tokens_details.storage == N`,
   no device or host hits, and the same `output_ids`.
4. Repeat on a second server with the same settings and `gcs_uri` to verify
   that both servers can reuse the prefix.

## Restore performance

While a request waits in the queue, HiCache can check which pages exist in
GCS. With compatible host buffers, the native client reads full-attention
(FULL) pages and the SWA tail in one batch. The first missing FULL page
ends the usable prefix. If the FULL restore is incomplete, HiCache discards
the SWA result. Use `wait_complete` because HiCache reports progress only
after the batch finishes.

Enable `--enable-metrics` and collect data from `/metrics`. This query gives
payload throughput per host in decimal GB/s. Replace `instance` with your
host label.

```promql
sum by (instance) (rate(sglang:hicache_gcs_read_bytes_total[1m])) / 1e9
```

Compare `sglang:hicache_gcs_prefetch_queue_duration_seconds` (time waiting
in the queue) with `sglang:hicache_gcs_read_duration_seconds` (native I/O,
including network time and retries). Check both host and bucket metrics
before attributing a slowdown to GCS.

The `sglang:hicache_gcs_restore_duration_seconds` histogram stops at the
final host acknowledgement, before TPU DMA. Check FULL and SWA hits
separately because a request may need only a few SWA pages.

## Storage and garbage collection

    gs://<bucket>/<namespace>/        the deployment namespace (the `gcs_uri` prefix)
      <shard>/                        two-digit decimal shard ID (00 through 15 by default)
        kv/<key>.bin                  one object per page, pool and distinct rank suffix
        access/<window>/<server_uuid>-<upload_uuid>  page hashes and pool masks
        gc/claim/<window>             one claim per shard and window
        gc/claim/<window>.active      temporary marker while the winner is working
      _probe/<uuid>.bin               Temporary startup read/write/delete validation object

TP rank 0 logs which pages each server uses. GC estimates usage from these
logs without listing KV objects. It divides the capacity target equally
among shards. Each window, at most one worker per shard claims the sweep
and evicts the oldest windows first.

Treat `gcs_max_gb` as a soft target. For example, with 15-minute windows,
servers have until 10:30 to upload logs for 10:00 to 10:15. GC starts
counting that window at 10:30. Leave room for pending uploads, late logs
and any space that bucket versioning or soft delete policies consume.

GC evicts whole windows. If one window exceeds the target, GC can empty
the cache after traffic stops. Allow enough space for more than one
window's working set or shorten `gcs_gc_interval_sec`.

The GC logs report the cutoff time (`evict_before_utc`) and estimated space
freed (`estimated_deleted_gb`). The estimate includes objects that were
already missing. If a server crashes before uploading its log, GC can lose
track of pages. A write that races with deletion can cause a later miss.

Writers use V2 logs. Readers also accept V1 logs and count both pools for
each V1 hash. Upgrade all readers before any server starts writing V2 logs.

To start with an empty cache, switch to a new prefix. The shared clear
endpoint can report success even when GCS rejects a manual purge. Delete
the old prefix only after every server has stopped using it.

## Development checks

    cargo fmt --check --manifest-path sglang_tpu/rust/gcs/Cargo.toml
    cargo clippy --all-targets --locked --manifest-path sglang_tpu/rust/gcs/Cargo.toml
    cargo test --locked --manifest-path sglang_tpu/rust/gcs/Cargo.toml
    SGLANG_PLATFORM=tpu PYTHONPATH=.:python python -m pytest -q -p no:cacheprovider -o addopts= \
      test/registered/unit/mem_cache/test_gcs_backend.py   # then each test_gcs_*.py, one file per process
