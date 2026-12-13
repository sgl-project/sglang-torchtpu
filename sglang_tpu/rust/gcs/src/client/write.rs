//! Write KV pages and create empty claim objects.

use bytes::Bytes;
use http::uri::PathAndQuery;
use tonic::client::Grpc;
use tonic::transport::Channel;

use super::read_target::validate_ptr_range;
use super::retry::{RetryAction, STREAM_ATTEMPTS};
use super::{concurrency, GcsClient};
use crate::messages::{
    decode_write_resource, encode_bidi_write_request, encode_page_write, FirstWriteSpec,
    BIDI_WRITE_OBJECT_PATH, MAX_WRITE_CHUNK_BYTES,
};
use crate::transport::{DataChannel, Operation};
use crate::wire::RawBytesCodec;

/// Concurrent writes per batch. Each holds an encoded copy of its object.
const WRITE_CONCURRENCY: usize = 128;

impl GcsClient {
    /// Send one complete upload, including the empty object used to claim a GC shard.
    /// Drain the stream so an error in the final trailers still fails the operation.
    async fn send_write(
        &self,
        channel: &DataChannel<'_>,
        mut grpc: Grpc<Channel>,
        token: &str,
        routing_token: Option<&str>,
        messages: Vec<Bytes>,
        size: usize,
    ) -> Result<(), tonic::Status> {
        let appendable = self.state.appendable;
        let mut req = tonic::Request::new(tokio_stream::iter(messages));
        self.state
            .attach_headers(&mut req, token, appendable, routing_token)
            .map_err(tonic::Status::invalid_argument)?;
        channel.apply_metadata(&mut req);
        let path = PathAndQuery::from_static(BIDI_WRITE_OBJECT_PATH);
        let mut stream = grpc.streaming(req, path, RawBytesCodec).await?.into_inner();
        let mut complete = false;
        while let Some(bytes) = stream.message().await? {
            if let Some(meta) = decode_write_resource(&bytes).map_err(tonic::Status::data_loss)? {
                complete =
                    meta.is_complete(appendable) && meta.size == size as u64 && meta.generation > 0;
            }
        }
        if !complete {
            return Err(tonic::Status::internal(format!(
                "Missing finalized object of {size} bytes"
            )));
        }
        Ok(())
    }

    pub fn create_if_absent(&self, key: &str) -> Result<bool, String> {
        self.runtime.block_on(self.create_if_absent_async(key))
    }

    /// Creates an empty object only if none exists: Ok(true) when this call created it,
    /// Ok(false) when it already existed, Err for any other failure. One attempt, no retry. Rapid buckets
    /// accept only appendable objects.
    pub async fn create_if_absent_async(&self, key: &str) -> Result<bool, String> {
        let clean_key = Self::normalize_key(key);
        // Authentication and channel readiness count toward the deadline, as for list/delete.
        let attempt = async {
            let token = self.state.transport.get_token().await?;
            let channel = self.state.transport.data_channel(Operation::Write, false);
            let grpc = channel.ready().await?;
            let msg = encode_bidi_write_request(
                Some(FirstWriteSpec {
                    bucket: &self.state.canonical_bucket,
                    object: clean_key,
                    create_only: true,
                }),
                0,
                &[],
                true,
                Some(0),
                self.state.appendable,
            );
            Ok::<_, String>(
                self.send_write(&channel, grpc, &token, None, vec![msg], 0)
                    .await,
            )
        };
        let outcome = tokio::time::timeout(self.state.operation_timeout, attempt)
            .await
            .map_err(|_| "GCS create operation deadline exceeded".to_string())??;
        match outcome {
            Ok(()) => Ok(true),
            Err(s)
                if matches!(
                    s.code(),
                    tonic::Code::FailedPrecondition | tonic::Code::AlreadyExists
                ) =>
            {
                Ok(false)
            }
            Err(s) => Err(format!(
                "create of {clean_key} failed ({}): {}",
                s.code(),
                s.message()
            )),
        }
    }

    /// Writes from a caller-owned, readable host buffer. Keep the allocation alive
    /// and unmodified until this future completes or is dropped, including retries.
    /// Requests own their encoded payloads; transport tasks never borrow the buffer.
    pub(super) async fn write_from_ptr_with_timeout(
        &self,
        key: &str,
        src_ptr: usize,
        size: usize,
    ) -> Result<(), String> {
        tokio::time::timeout(
            self.state.operation_timeout,
            self.write_object_from_ptr(key, src_ptr, size),
        )
        .await
        .map_err(|_| "GCS write operation deadline exceeded".to_string())?
    }

    async fn write_object_from_ptr(
        &self,
        key: &str,
        src_ptr: usize,
        size: usize,
    ) -> Result<(), String> {
        validate_ptr_range(src_ptr, size)?;
        if size == 0 {
            // Pages are never empty; the only empty object is the claim of `create_if_absent`.
            return Err("Empty object writes are not supported".to_string());
        }
        let clean_key = Self::normalize_key(key);
        // SAFETY: `validate_ptr_range` rejected null and wrapping ranges above; the caller
        // of the batch API keeps `size` readable bytes at `src_ptr` alive and unmodified
        // until the call returns, and every write future is joined before it does.
        let full_slice: &[u8] = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, size) };
        // A one-chunk object's CRC is its chunk CRC, which the encoder computes anyway.
        let full_crc = (size > MAX_WRITE_CHUNK_BYTES).then(|| crc32c::crc32c(full_slice));

        let token = self.state.transport.get_token().await?;
        let mut routing_token: Option<String> = None;
        let mut prefer_tls = false;
        let appendable = self.state.appendable;
        let spec = FirstWriteSpec {
            bucket: &self.state.canonical_bucket,
            object: clean_key,
            create_only: !appendable,
        };

        for attempt in 0..STREAM_ATTEMPTS {
            let Some((channel, grpc)) = self
                .ready_stream(Operation::Write, attempt, &mut prefer_tls)
                .await?
            else {
                continue;
            };
            let messages = encode_page_write(spec, full_slice, full_crc, appendable);
            let Err(status) = self
                .send_write(
                    &channel,
                    grpc,
                    &token,
                    routing_token.as_deref(),
                    messages,
                    size,
                )
                .await
            else {
                return Ok(());
            };

            if !appendable
                && matches!(
                    status.code(),
                    tonic::Code::FailedPrecondition | tonic::Code::AlreadyExists
                )
            {
                // Another writer, or an earlier attempt whose reply was lost, stored it. A
                // precondition failure can also mean the bucket refused the write itself,
                // so it counts as written only when an object of the page size is there.
                drop(channel);
                return match self.get_object_metadata(clean_key).await? {
                    Some(meta) if meta.size == size as u64 => Ok(()),
                    _ => Err(format!(
                        "BidiWriteObject refused ({}) and no object of {size} bytes exists: {}",
                        status.code(),
                        status.message()
                    )),
                };
            }
            match self
                .retry_stream(&status, attempt, channel, &mut prefer_tls)
                .await
            {
                RetryAction::Redirect(redirect) => {
                    if redirect.routing_token.is_some() {
                        routing_token = redirect.routing_token;
                    }
                    continue;
                }
                RetryAction::Retry => continue,
                RetryAction::GiveUp => {}
            }
            return Err(format!(
                "BidiWriteObject stream error ({}): {}",
                status.code(),
                status.message()
            ));
        }

        Err(format!("BidiWriteObject exhausted retries for {clean_key}"))
    }

    /// Writes one object per key from caller-owned host buffers, one flag per key.
    ///
    /// # Safety
    /// Every `src_ptrs[i]` must point to `sizes[i]` readable bytes that stay allocated and
    /// unmodified until this call returns. Null, wrapping and oversized ranges are rejected,
    /// but a dangling address cannot be detected.
    pub unsafe fn batch_write_from_ptrs(
        &self,
        keys: Vec<String>,
        src_ptrs: Vec<usize>,
        sizes: Vec<usize>,
    ) -> Vec<bool> {
        let n = keys.len();
        if src_ptrs.len() != n || sizes.len() != n {
            return vec![false; n];
        }
        if n == 0 {
            return Vec::new();
        }
        let jobs =
            keys.into_iter()
                .zip(src_ptrs.into_iter().zip(sizes))
                .map(|(key, (ptr, size))| {
                    let client = self.clone();
                    async move {
                        client
                            .write_from_ptr_with_timeout(&key, ptr, size)
                            .await
                            .map_err(|error| format!("{key}: {error}"))
                    }
                });
        let result = self
            .runtime
            .block_on(concurrency::run_concurrently(WRITE_CONCURRENCY, jobs));
        result.success_mask("write", &self.state.telemetry.write_failures)
    }
}
