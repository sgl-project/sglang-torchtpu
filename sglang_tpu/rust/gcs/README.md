# SGLang GCS Client

`sglang_gcs_client` is a native client for the GCS v2 API. It uses `BidiReadObject` and `BidiWriteObject` over DirectPath ALTS or TLS. The HiCache L3 KV storage backend uses it (`sglang_tpu/hicache/gcs/` documents the serving configuration). The client moves KV pages between host buffers that the caller owns and GCS objects. PyO3 0.22 exposes it to Python as the module `sglang_gcs_client`.

The crate is standalone and sits outside the repository Rust workspace. `Cargo.lock` pins its dependencies.

## Build and install

From the repository root:

```bash
cargo test --locked --manifest-path sglang_tpu/rust/gcs/Cargo.toml
python -m pip install 'maturin>=1.7,<2'
python -m maturin build --locked --release \
  --manifest-path sglang_tpu/rust/gcs/Cargo.toml
python -m pip install sglang_tpu/rust/gcs/target/wheels/sglang_gcs_client-*.whl
```

The wheel uses the CPython stable ABI, so it works on Python 3.10 and later. Build it on a host that is compatible with the deployment hosts. To skip the wheel, run `cargo build --locked --release --features python --lib` and point `SGLANG_TPU_HICACHE_GCS_LIB_PATH` at `libsglang_gcs_client.so`.

## Host pointer contract

The pointer APIs take raw addresses, so the caller has to follow these rules.

- Pass CPU host addresses only, never TPU or CUDA device addresses.
- Keep each allocation alive until the synchronous call returns, including when it fails. A read needs an exclusive, writable buffer. A write needs a readable buffer that nobody modifies. The methods release the Python GIL, so the GIL does not synchronize access to the buffers.
- The range checks reject a null non-empty range, integer overflow, and a length above `isize::MAX`. They cannot prove that an address points to an allocation of the stated size. Destination ranges in one batch must not overlap.
- Keys, pointers and sizes of a batch must have the same length. If they do not, every key gets `False` and no I/O starts.
- A successful read fills exactly the requested size. A short, overlapping, out-of-order or excess response fails. A failed read may have changed part of its destination, so discard those bytes and publish to the KV cache only buffers whose result was successful.
- The async Rust pointer calls need the same guarantees until their future completes or is dropped. The synchronous batch calls wait for all the pointer I/O tasks they spawned before they return.

Whole-page batch reads always check the exact object size and the CRC32C that the server sends. This includes retries after a redirect that is bound to the object generation. There is no switch to turn the check off. Writes always encode a CRC32C for each chunk and for the whole object. The write path keeps an encoded copy of the complete object for each request in flight, so batch concurrency and object size both add to host memory use.

## Credentials

The client takes its token from the GCE metadata server (GKE pods and TPU VMs), then falls back to `gcloud auth print-access-token`. On GCE, DirectPath is preferred when it is available, and TLS is the fallback.

The unit tests use a local gRPC server that mimics GCS, so they need no cloud credentials. Real GCS access, cache sharing across hosts, and TPU model correctness still need integration testing.

## Metadata hints

The client keeps hints about object metadata, both positive and negative, up to 16,384 entries per client. The hints are cleared before an insert when the cache is full and the key is new, and on the first insert after 30 seconds have passed since the last clear. An ordinary miss asks GCS for the metadata again. Clearing the hints never deletes a stored object and never changes a generation check.

`delete` and batch delete remove the current object by name.

Deadlines:

- A batch of page reads or writes has 30 seconds from the call to its return. That covers every object in the batch, the wait for a slot, retries and hedges. An object that is not done by then gets a false flag.
- A batch of existence probes has 10 seconds. A probe that is not answered by then is a miss.
- A list, delete or create call has 120 seconds. List and delete calls count channel readiness and authentication toward it, and a paginated listing has one deadline for all its pages.

The batch deadlines are short on purpose. A healthy batch takes well under a second, and the HiCache controller waits only 60 seconds for its storage threads when it stops them (a cache flush does this). A batch that could outlast that wait would turn a stalled bucket into a failed flush.

## DirectPath

DirectPath endpoints come from a scan of at most 1 MiB of `/proc/net/tcp`. It uses at most 128 unique established connections in the existing FastPusher inventory (`34.126.14.*` and `34.126.16.*`, ports 1000 to 19999). The scan is local and IPv4 only, so it can be incomplete or stale. If it finds no compatible endpoint, the client falls back to TLS. The client has no xDS route lookup, because connecting directly to the xDS routing frontends as FastPushers caused repeated redirects and failed writes.

Every channel advertises an 8 MiB HTTP/2 receive window per stream and a 16 MiB window per connection. That covers the measured 2 MiB full pages and 5.75 MiB SWA pages, and it bounds the flow-control credit across concurrent streams. It applies to DirectPath and TLS. The adaptive window starts at 65,535 bytes and grows with observed traffic, which is slower for page restores.

## Page read concurrency

The client allows a fixed number of page reads in flight, 32. Every concurrent read call (the FULL read, the SWA read, the pipelined chunks) draws from this one budget, so their reads do not add up. On single-host TP8 restores, 32 measured better than 128. The limit covers page reads only. The channel count, the Tokio workers and the number of keys queued in a storage batch are separate settings.

## Read scheduling

Page reads and writes start on the channel with the fewest active streams, not in round robin. Round robin stacks streams on one channel by chance. A stream open that queues behind another stream on its channel is what makes the slowest read of a restore slow. Existence checks, deletes and listings are not counted. The channel count is the constructor argument, and `HiCacheGCS` passes 32.

Tail hedging starts a second copy of a slow read. The copy is a new stream on the channel with the fewest active streams. The stalled read still counts as active, so that is usually a different channel. A read gets a copy once it has run for twice the median latency of the reads in its batch that have already finished. The timer starts after 90% of the batch has finished, and at most 10% of the batch (at least two reads) is copied, so the extra GCS egress stays near that share. A copy also needs a free slot in the read budget, so hedging never exceeds the concurrency limit. While the budget is full, the read keeps running and its timer is checked again. The copy reads into a private buffer, and the first read to succeed wins, so the destination has one writer at a time. `hedges_fired` and `hedges_won` in `stats()` count the copies and the wins.

The hybrid TPU controller reads FULL pages in chunks of 32 pages on 4 reader threads. The host copy of a finished chunk then overlaps the later reads.

## Reading pages into the host pool

`batch_read_into_pages(keys, page_ids, bases, sizes, num_blocks)` reads each object straight into page `page_ids[i]` of a page-major host pool. Layer `l` of page `p` is the `sizes[l]` bytes at `bases[l] + p * sizes[l]`, and an object is the blocks of all layers in layer order. It takes raw addresses, so the caller guarantees two things:

- Each `bases[l]` is a live allocation of at least `num_blocks * sizes[l]` writable bytes until the call returns.
- The caller owns the listed pages exclusively for the call and has not published them.

The client checks that the layers do not overlap, that the page ids are distinct and below `num_blocks`, and that every object has exactly the page size. If an argument is bad, every key fails before anything is written.

A false flag means the page must not be used, because it may be partly written. A true flag means the whole object arrived, its size equals the page size, and every chunk that carried a CRC32C matched it. Callers publish only the leading run of true flags.

The Python side uses this call for raiden host pools whose layout it can verify. Every other pool keeps the staged copy.
