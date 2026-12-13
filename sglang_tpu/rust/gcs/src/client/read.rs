//! Read whole objects with ReadObject for regional buckets and BidiReadObject
//! for appendable buckets. Both paths share retry and metadata checks and
//! write to the same kinds of destinations.

use bytes::Bytes;
use http::uri::PathAndQuery;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::client::Grpc;
use tonic::transport::Channel;

use super::read_target::ReadTarget;
use super::retry::{RetryAction, STREAM_ATTEMPTS};
use super::{concurrency, GcsClient, GcsClientState, READ_CONCURRENCY};
use crate::messages::{
    decode_bidi_read_response, decode_read_object_response, encode_bidi_read_request,
    encode_read_object_request, read_rpc_path, ObjectMeta,
};
use crate::transport::{DataChannel, Operation};
use crate::wire::RawBytesCodec;

/// Every attempt starts at offset zero. The first valid metadata pins the
/// generation for all retries, including streams reopened with a read handle.
struct WholeObjectRead<'a> {
    key: &'a str,
    dst: &'a ReadTarget,
    size: usize,
    generation: Option<i64>,
    routing_token: Option<String>,
    read_handle: Vec<u8>,
    copied: usize,
}

/// The sender keeps the bidi request open until the last range arrives.
struct ReadStream {
    responses: tonic::Streaming<Bytes>,
    _sender: Option<mpsc::Sender<Bytes>>,
}

impl WholeObjectRead<'_> {
    async fn open(
        &self,
        state: &GcsClientState,
        channel: &DataChannel<'_>,
        mut grpc: Grpc<Channel>,
        token: &str,
    ) -> Result<ReadStream, tonic::Status> {
        let path = PathAndQuery::from_static(read_rpc_path(state.appendable));
        let mut sender = None;
        let response = if state.appendable {
            let body = encode_bidi_read_request(
                &state.canonical_bucket,
                self.key,
                self.generation,
                &self.read_handle,
                self.routing_token.as_deref(),
                self.size as u64,
            );
            let (tx, rx) = mpsc::channel(1);
            tx.try_send(body).expect("new request queue is empty");
            sender = Some(tx);
            let mut req = tonic::Request::new(ReceiverStream::new(rx));
            state
                .attach_headers(&mut req, token, false, self.routing_token.as_deref())
                .map_err(tonic::Status::invalid_argument)?;
            channel.apply_metadata(&mut req);
            grpc.streaming(req, path, RawBytesCodec).await?
        } else {
            let mut req = tonic::Request::new(encode_read_object_request(
                &state.canonical_bucket,
                self.key,
                self.generation,
            ));
            state
                .attach_headers(&mut req, token, false, None)
                .map_err(tonic::Status::invalid_argument)?;
            channel.apply_metadata(&mut req);
            grpc.server_streaming(req, path, RawBytesCodec).await?
        };
        Ok(ReadStream {
            responses: response.into_inner(),
            _sender: sender,
        })
    }

    fn process_response(&mut self, msg: &[u8], bidi: bool) -> Result<bool, String> {
        if bidi {
            return self.process_bidi_response(msg);
        }
        let decoded = decode_read_object_response(msg)?;
        self.check_metadata(decoded.metadata)?;
        self.copy_chunk(decoded.content)?;
        Ok(false)
    }

    fn check_metadata(&mut self, metadata: Option<ObjectMeta>) -> Result<(), String> {
        let Some(meta) = metadata else { return Ok(()) };
        if meta.size != self.size as u64 {
            return Err(format!(
                "Object size mismatch: expected {}, got {}",
                self.size, meta.size
            ));
        }
        let name_mismatch = !meta.name.is_empty() && meta.name != self.key;
        if meta.generation <= 0
            || self.generation.is_some_and(|g| g != meta.generation)
            || name_mismatch
        {
            return Err(format!(
                "Incompatible object metadata during read retry: pinned generation {:?}, \
                 received generation {}, name mismatch={name_mismatch}",
                self.generation, meta.generation
            ));
        }
        self.generation = Some(meta.generation);
        Ok(())
    }

    fn copy_chunk(&mut self, content: &[u8]) -> Result<(), String> {
        if content.len() > self.size - self.copied {
            return Err(format!(
                "Read overran the object size {} at offset {} with {} bytes",
                self.size,
                self.copied,
                content.len()
            ));
        }
        if !content.is_empty() {
            // SAFETY: the destination was validated before opening the stream.
            // The check above keeps the entire chunk inside this object.
            unsafe { self.dst.write(self.copied, content) };
            self.copied += content.len();
        }
        Ok(())
    }

    fn process_bidi_response(&mut self, msg: &[u8]) -> Result<bool, String> {
        let decoded = decode_bidi_read_response(msg)?;
        if let Some(next_handle) = decoded.read_handle {
            self.read_handle = next_handle;
        }
        self.check_metadata(decoded.metadata)?;
        let mut done = false;
        for range in decoded.ranges {
            if !range.content.is_empty()
                && (range.read_id != 1 || range.read_offset != self.copied as u64)
            {
                return Err(format!(
                    "Unexpected read range: id={}, offset={}, length={}, expected id=1 at offset {}",
                    range.read_id, range.read_offset, range.content.len(), self.copied
                ));
            }
            self.copy_chunk(range.content)?;
            done |= range.range_end;
        }
        Ok(done)
    }

    fn finish(&self) -> Result<usize, String> {
        if self.generation.is_none() {
            return Err("Whole-object read is missing object metadata".to_string());
        }
        if self.copied != self.size {
            return Err(format!(
                "Short read: expected {}, got {}",
                self.size, self.copied
            ));
        }
        Ok(self.copied)
    }
}

impl GcsClient {
    /// The deadline covers every attempt. Dropping the future stops all pointer
    /// access on this task. Transport tasks only hold owned bytes.
    pub(super) async fn read_with_timeout(
        &self,
        key: &str,
        dst: &ReadTarget,
        size: usize,
    ) -> Result<usize, String> {
        tokio::time::timeout(
            self.state.read_timeout,
            self.read_object_into(key, dst, size),
        )
        .await
        .map_err(|_| "GCS read operation deadline exceeded".to_string())?
    }

    async fn read_object_into(
        &self,
        key: &str,
        dst: &ReadTarget,
        size: usize,
    ) -> Result<usize, String> {
        dst.validate(size)?;
        let clean_key = Self::normalize_key(key);
        if size == 0 {
            return Ok(0);
        }

        let mut read = WholeObjectRead {
            key: clean_key,
            dst,
            size,
            generation: None,
            routing_token: None,
            read_handle: Vec::new(),
            copied: 0,
        };
        let bidi = self.state.appendable;
        let path = read_rpc_path(bidi);
        let method = path.rsplit('/').next().unwrap_or(path);
        let token = self.state.transport.get_token().await?;
        let mut prefer_tls = false;

        for attempt in 0..STREAM_ATTEMPTS {
            read.copied = 0;
            // A handle received before metadata cannot be bound to a known generation.
            if read.generation.is_none() {
                read.read_handle.clear();
            }
            let Some((channel, grpc)) = self
                .ready_stream(Operation::Read, attempt, &mut prefer_tls)
                .await?
            else {
                continue;
            };
            let open = read.open(&self.state, &channel, grpc, &token);
            let Some(opened) = channel.open_read(open).await else {
                prefer_tls = true;
                continue;
            };

            let (status, stage) = match opened {
                Err(status) => (status, "failed"),
                Ok(mut stream) => loop {
                    match stream.responses.message().await {
                        Ok(Some(msg)) => {
                            if read.process_response(&msg, bidi)? {
                                return read.finish();
                            }
                        }
                        Ok(None) => return read.finish(),
                        Err(status) => break (status, "stream error"),
                    }
                },
            };
            match self
                .retry_stream(&status, attempt, channel, &mut prefer_tls)
                .await
            {
                RetryAction::Redirect(redirect) if bidi => {
                    redirect.apply(&mut read.routing_token, &mut read.read_handle)
                }
                RetryAction::Redirect(_) | RetryAction::Retry => continue,
                RetryAction::GiveUp => {
                    return Err(format!(
                        "{method} {stage} ({}): {}",
                        status.code(),
                        status.message()
                    ))
                }
            }
        }
        Err(format!("{method} exhausted retries for {clean_key}"))
    }

    /// Reads one object per key into caller-owned host buffers, one flag per key. A false key
    /// may leave its buffer partly written.
    ///
    /// # Safety
    /// Every `dst_ptrs[i]` must point to `sizes[i]` writable bytes that stay allocated until
    /// this call returns, and nothing else may read or write them meanwhile. Overlapping
    /// buffers, null and wrapping ranges are rejected, but a dangling address cannot be detected.
    pub unsafe fn batch_read_into_ptrs(
        &self,
        keys: Vec<String>,
        dst_ptrs: Vec<usize>,
        sizes: Vec<usize>,
    ) -> Vec<bool> {
        let Some(reads) = ReadTarget::pointers(dst_ptrs, sizes, keys.len()) else {
            return vec![false; keys.len()];
        };
        self.read_batch(keys, reads)
    }

    /// Reads one object per key straight into page `page_ids[i]` of a page-major host pool,
    /// one flag per key: layer `l` of page `p` is the `sizes[l]` bytes at
    /// `bases[l] + p * sizes[l]`, and an object is the layers' blocks in layer order.
    ///
    /// # Safety
    /// Contract with the caller, which Rust cannot check:
    /// - `bases[l]` is the start of a live allocation of at least `num_blocks * sizes[l]`
    ///   writable bytes, valid until this call returns;
    /// - the caller owns the listed pages exclusively for the call: nothing else reads or
    ///   writes them, and they are not published to any other reader.
    ///
    /// Checked here: the layers do not overlap, the page ids are distinct and below
    /// `num_blocks`, and every object has exactly the page size. A bad argument fails every
    /// key before any I/O or write.
    ///
    /// A false flag means the page must not be used: it may be partly written.
    /// A successful read has the expected size and a verified CRC32C on every nonempty chunk.
    pub unsafe fn batch_read_into_pages(
        &self,
        keys: Vec<String>,
        page_ids: Vec<usize>,
        bases: Vec<usize>,
        sizes: Vec<usize>,
        num_blocks: usize,
    ) -> Vec<bool> {
        // SAFETY: this single group borrows the same pages for the same duration.
        unsafe {
            self.batch_read_into_page_groups(keys, vec![(page_ids, bases, sizes, num_blocks)])
        }
    }

    /// Read all pools under one deadline and return flags in flattened key order.
    ///
    /// # Safety
    /// Each group must satisfy the allocation and exclusive ownership contract
    /// of batch_read_into_pages until the entire batch returns.
    pub unsafe fn batch_read_into_page_groups(
        &self,
        keys: Vec<String>,
        groups: Vec<super::PageGroup>,
    ) -> Vec<bool> {
        let Some(reads) = ReadTarget::pages(groups, keys.len()) else {
            return vec![false; keys.len()];
        };
        self.read_batch(keys, reads)
    }

    /// Reads whole objects concurrently under the client's shared in-flight budget.
    /// Destinations must already be validated and non-overlapping.
    fn read_batch(&self, keys: Vec<String>, reads: Vec<(ReadTarget, usize)>) -> Vec<bool> {
        if keys.is_empty() {
            return Vec::new();
        }
        let deadline = tokio::time::Instant::now() + self.state.read_batch_timeout;
        let jobs = keys.into_iter().zip(reads).map(|(key, (dst, size))| {
            let client = self.clone();
            async move {
                // Queueing for the client-wide budget counts against the batch deadline.
                tokio::time::timeout_at(deadline, async {
                    let _permit = client.state.read_budget.acquire().await.unwrap();
                    client.read_with_timeout(&key, &dst, size).await
                })
                .await
                .map_err(|_| "GCS batch read deadline exceeded".to_string())
                .and_then(|result| result)
                .map(|_| ())
                .map_err(|error| format!("{key}: {error}"))
            }
        });
        let result = self
            .runtime
            .block_on(concurrency::run_concurrently(READ_CONCURRENCY, jobs));
        result.success_mask("read", &self.state.telemetry.read_failures)
    }
}
