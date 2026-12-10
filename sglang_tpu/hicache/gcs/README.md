# TorchTPU GCS HiCache storage

The TorchTPU plugin loads `HiCacheGCS` as the HiCache storage backend `gcs`. It stores KV pages in GCS as a next-level cache (L3) below host memory. The native GCS client is experimental. Nothing publishes or releases it, so you build it by hand (see How to enable). Its Rust source and wheel manifest are in `sglang_tpu/rust/gcs/`.

![Where a KV page lives and how it moves](../../../assets/hicache_gcs/design.svg)

## Settings

- Pass `--hicache-storage-backend gcs` with `--enable-hierarchical-cache` on a prefill server. It is a plugin backend that core lists by name.
- Decode servers do not use GCS L3, because prefill sends the full KV. A decode server started with `--hicache-storage-backend gcs` is rejected at startup, and so is a runtime attach.
- Give the cache prefix as `gcs_uri` (`gs://BUCKET/PREFIX`) in `--hicache-storage-backend-extra-config`.
- To keep the cache across restarts, start with the same `gcs_uri`. The prefix is the namespace: every server, rank and restart that uses it reads and writes the same pages, and a different prefix is a separate cache.
  - Give each independent deployment its own prefix. Otherwise one deployment is served the other's pages.
  - Use a new prefix whenever anything that affects the stored KV changes: the checkpoint, the KV dtype and quantization scales, the sharding (TP, PP and CP sizes), the page size and memory layout, adapter identity and positional encoding. The page key already carries the model name, the TP/PP/CP ranks and sizes, and the pool's storage format tag, but do not rely on that. Nothing else checks it, and a reused prefix serves stale KV with no error.
  - Build the prefix as a namespace plus a hash of those factors, for example `gs://BUCKET/kv/NAMESPACE/<hash>`. Compute the hash in your launch script from the checkpoint ID, KV dtype, parallelism and page size, so a change in any of them gives a new prefix on its own.
  - Do not update weights in place under a reused prefix. Stored pages are not invalidated.

## Object layout and capacity

Objects live at `gs://BUCKET/PREFIX/<shard>/<hour>/<page>.bin`. `<shard>` is `00` to `09`, taken from a hash of the page key, so writes spread over several key ranges. `<hour>` is the write time in UTC (`mmddhh`, no year). `time_bucket_secs` (default 3600, a multiple of 3600) sets the bucket width.

- A write always goes to the current bucket.
- A lookup probes the newest `lookup_recent_hours` (default 3) in parallel. A key that is not found there is searched in the older hours, up to `lookup_lookback_hours` (default 48). Both are rounded up to whole buckets. The read goes to the hour that holds the object.
- A restore that races the deletion of its hour reads a missing object and recomputes those pages.
- Pages written before this layout sit outside the hour directories. They are not read and not reclaimed.

Use a prefix that only this deployment writes. The reaper treats every hour directory under `PREFIX` as its own, whoever wrote it. Servers need synchronized clocks (NTP). A server whose clock runs ahead across an hour boundary writes pages that other servers find only after their own hour changes.

The reaper is built in. `SGLANG_TPU_HICACHE_GCS_MAX_GB` sets its limit: the total capacity in GiB of everything stored under `gcs_uri`, across all ranks and all servers that use it. With `{tp_rank}` in `gcs_uri`, each rank's reaper enforces its share, the limit divided by `tp_size`. Servers with different `gcs_uri` prefixes are separate caches, and each gets the full limit. It has no default, because the capacity is a quota of the project and zone that is shared by all zonal buckets (1 TB by default, raisable), so a server with GCS enabled and the variable unset fails at startup. Set it to `0` for no limit: the reaper is off and nothing is deleted. The reaper needs the wheel built from this change.

- One daemon thread per server runs it. That is tp rank 0, or every rank when `gcs_uri` holds `{tp_rank}`.
- The thread wakes about every 5 minutes and claims the interval by creating the empty object `PREFIX/_reaper/<slot>` (create if absent). Servers that lose the race skip the cycle, and so does a server whose claim fails.
- It then sums the sizes of the hour directories in the 10 shards under `PREFIX`. Above 80% of the limit, it deletes whole hours from every shard, oldest first, until usage is below 80%.
- It never deletes the current hour or anything outside the hour directories. If usage is still above 80% after the sweep (for example, only the current hour is left), it logs a warning.

## Storage extra config

The writer and the reader store one object per page. `"gcs_overlap_swa_reads": true` overlaps the SWA read with the FULL read. Both peers must use compatible layouts.

The tree writes FULL pages for every page. Enabling GCS sets `SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP=1` unless it is already set, so only the SWA window that ends at each tree node is stored.

- This stores about 37% fewer bytes at 32K tokens.
- A hit then ends at a node end. A prefix that stops inside a node is recomputed.
- Set the variable to `0` to store the SWA pages of every page. That is about 3x the bytes of FULL for a model with a 3:1 SWA:full layer ratio. A restore reads only the last window either way.
- Readers need no setting.

The adapter supplies ordered per-page results. It owns the object namespace and reads and writes bytes through the Rust client. A read lands straight in the raiden host pages when the pool layout allows it. Otherwise it lands in temporary CPU pages, and the TPU controller copies them into the host pool.

## How to enable and use

Build the native client (Rust 1.92, pinned by `sglang_tpu/rust/gcs/rust-toolchain.toml`):

    pip install "maturin>=1.7,<2"
    cd sglang_tpu/rust/gcs && maturin build --release --locked --out dist --interpreter python3.10
    pip install dist/sglang_gcs_client-*.whl

To test a bare build, skip the wheel and set `SGLANG_TPU_HICACHE_GCS_LIB_PATH=/path/to/sglang_gcs_client.so`.

Environment (single-host TP8, Muse NVFP4 as measured):

    export SGLANG_PLATFORM=tpu
    export SGLANG_TPU_HICACHE_GCS_MAX_GB=12       # required: total capacity in GiB, 0 = no limit
    export SGLANG_TPU_UNIFIED_KV_POOL=0           # the unified SWA pool does not support L3
    export SGLANG_TPU_KV_PACK_HEADS=1
    export SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP=1   # default under GCS; 0 stores every SWA page

Credentials come from the GCE metadata server (GKE pods and TPU VMs), else `gcloud auth print-access-token`. The bucket must be a Rapid (zonal) bucket in the VM's zone. The client uses DirectPath when it finds DirectPath endpoints and TLS otherwise (the startup log prints `directpath=`).

Server flags (add them to the usual model, parallelism and `--page-size 256` flags):

    --enable-hierarchical-cache --hicache-storage-backend gcs --hicache-io-backend raiden --hicache-mem-layout page_first_fused \
    --hicache-write-policy write_through --hicache-storage-prefetch-policy wait_complete \
    --hicache-ratio 2 --swa-full-tokens-ratio 0.125 \
    --enable-cache-report --hicache-storage-backend-extra-config \
    '{"gcs_uri": "gs://BUCKET/kv/NAMESPACE/HASH", "gcs_overlap_swa_reads": true}'

`HASH` covers the weights, KV dtype, sharding and layout (see Settings). The same path after a restart restores the earlier pages.

Whole-object reads always verify the CRC32C that the server sends. These settings are fixed in the client, as measured on single-host TP8: 32 reads in flight, 32 gRPC channels, tail hedge on, direct host read when the layout probe passes, and FULL reads in chunks of 32 pages.

A bucket that stops answering costs a request a bounded wait, then the prompt is recomputed. A batch of page reads or writes ends after 30 seconds, a batch of existence probes after 10, and one lookup stops probing after 10 seconds. The server waits 60 seconds for the storage threads on a cache flush, so these stay below it.

Smoke test. N is a multiple of 256, and each prompt has N+1 tokens so that the last token is computed.

1. Start server A with the flags above. In its log, look for `HiCache GCS transport: gs://BUCKET/...` and `Initialized sglang_gcs_client client ... directpath=`.
2. Send a cold prompt of N+1 token ids to `/generate` with `{"input_ids": IDS, "sampling_params": {"max_new_tokens": 32, "temperature": 0}}` and keep `output_ids`. Wait until the object count under the `gcs_uri` prefix stops growing.
3. Run `curl -X POST localhost:30000/flush_cache` (it drops the device and host tiers), then send the same request. Expect `meta_info.cached_tokens_details.storage == N` with `device` and `host` empty, and `output_ids` equal to step 2. The first restore logs `Raiden host page layout for direct reads: N tensors x M pages` (`unavailable` means the staged copy is in use). Measured restore TTFT on single-host TP8 Muse: 302 / 452 / 793 ms at 32K / 64K / 128K tokens.
4. Start server B with the same flags and `gcs_uri`, and send the same request. Expect `storage == N` and the same `output_ids`, so a restart restores the first server's prefix.

Tests:

    cd sglang_tpu/rust/gcs && cargo fmt --check && cargo clippy --all-targets --locked && cargo test --locked
    SGLANG_PLATFORM=tpu PYTHONPATH=.:python python -m pytest -q -p no:cacheprovider -o addopts= \
      test/registered/unit/mem_cache/test_gcs_storage_backend.py   # then each test_gcs_*.py, one file per process

Limits:

- The direct read depends on private raiden attributes. It falls back to the staged copy when any of them is missing.
- Chunked FULL reads and the SWA overlap apply to the hybrid (SWA) pool only.
