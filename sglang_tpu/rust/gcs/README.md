# Native GCS client for TPU HiCache

The `sglang_gcs_client` Python extension transfers KV pages between host
memory and GCS. The [HiCache startup probe](../../hicache/gcs/README.md)
tries a create-only write first. If that fails, it tries an appendable write.

| Bucket | Read RPC | Write RPC |
|---|---|---|
| Regional | `ReadObject` | `BidiWriteObject` with create-only writes |
| Rapid | `BidiReadObject` | `BidiWriteObject` with appendable writes |

## Build and install

Build the wheel from the repository root on a host compatible with your
deployment. It supports CPython 3.10 and later. The Rust tests run against
a local gRPC server, so you can run them without cloud credentials.

```bash
cargo test --locked --manifest-path sglang_tpu/rust/gcs/Cargo.toml
python -m pip install 'maturin>=1.7,<2'
python -m maturin build --locked --release \
  --manifest-path sglang_tpu/rust/gcs/Cargo.toml
python -m pip install sglang_tpu/rust/gcs/target/wheels/sglang_gcs_client-*.whl
```

For a local build without a wheel, run
`cargo build --locked --release --features python --lib --manifest-path sglang_tpu/rust/gcs/Cargo.toml`
and set `SGLANG_TPU_HICACHE_GCS_LIB_PATH` to
`sglang_tpu/rust/gcs/target/release/libsglang_gcs_client.so`.
If your extension returns four fields per listing entry, rebuild it when
you upgrade the plugin.

## Connections and retries

The [transport](src/transport/mod.rs) requests credentials from the GCE
metadata server. If that fails, it runs `gcloud auth print-access-token`.

Reads and writes use [DirectPath](src/transport/directpath/mod.rs) with
[ALTS](src/transport/alts/mod.rs) when available and fall back to TLS.
The ALTS handshaker connects to the VM's metadata hostname,
`metadata.google.internal.`, on port 8080. GCS metadata calls use TLS.

Each [client](src/client/mod.rs) can read up to 64 pages concurrently
across all restores. A page read or existence check has 10 seconds,
including retries. The entire read batch has 30 seconds, including time
in the queue.

Each object write or delete has 120 seconds. A full listing shares one
120-second deadline across all pages. If you call `list_objects_page`
yourself, each call gets its own deadline.

Use `stats()` to check available channels, TLS fallbacks, quota retries
and operation failures.

## Host buffer safety

The [Python bindings](src/py_bindings.rs) release the GIL during I/O.
Pass only CPU addresses and keep the buffers alive until the call returns,
even if it fails. For async Rust calls, keep the buffers alive until the
future completes or you drop it.

- Give reads exclusive, writable, nonoverlapping destinations. Keep write
  sources readable and unchanged. The client cannot verify allocation sizes.
- Match the number of keys, pointers and sizes. For page reads, each layer
  needs at least `num_blocks * sizes[l]` bytes at `bases[l]`. Use distinct
  page IDs within each pool.
- Results follow key order. Discard failed pages even if some bytes arrived.
  Publish only the successful contiguous prefix. Reads verify size and CRC32C
  and pin the generation across streaming retries.

## Object operations

`batch_exists` returns `True` for a hit, `False` for a miss and `None` on
failure. Rapid objects count as hits only after finalization. For regional
create-only writes, an existing object of the expected size counts as success.

`list_objects_page(prefix, page_token=None)` returns `(objects, next_token)`.
Each entry contains `(name, size, create_time_us)`. Keep the prefix fixed
and pass each token back unchanged. Stop only when the token is `None`.
An empty page can still have a continuation token.

Use `batch_delete(keys)` only for immutable names or disposable cache entries.
It deletes the live object at each name and treats a missing object as a
successful deletion. If another writer replaces an object before a retry,
the retry can delete the replacement.
